/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <superdex_lab/env.h>
#include <superdex_lab/run_config.h>
#include <superdex_lab/task_env_config.h>

#include <mochi_core/utils/error.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

struct CollectorPolicy;
class LabKinds;
struct EpisodeRecord;
struct LabConfig;

/// Sets `policy`'s acting policy from the file `path`, by its kind: a .superdex_policy file is an
/// MLP (`mlp`), any other a scripted policy file of a type of `kinds` (`scripted`, see
/// LoadScriptedPolicy). Sets `error` when the file does not load.
void LoadPolicyFile(
    std::string const& path,
    LabKinds const& kinds,
    CollectorPolicy& policy,
    mochi::Error& error);

/// superdex_eval's flags: the episodes [first, first + episodes) of the lab file `lab`'s
/// `variant`, driven by the policy file `policy` (see LoadPolicyFile), deterministically.
struct EvalOptions {
  std::string lab{};
  std::string variant = "train";
  /// The values the globals start at, "eval" or "default" (see ApplyGlobals).
  std::string globals{kGlobalsEval};
  std::string policy{};
  int64_t episodes = 0;
  int64_t first = 0;
  /// Worker threads; 0 for one per hardware thread.
  int threads = 0;
  /// The env's episode seed (LabConfig::seed), which draws each episode's goals, placements and DR,
  /// and the collector's draws for its envs (see Collector::Create); unset keeps the lab file's.
  std::optional<uint64_t> seed;
  /// The std of Gaussian noise added to each value of the policy's action before the env takes it
  /// (CollectorPolicy::actionStd, drawn by the collector), in the env's action units; 0 for none.
  double actionStd = 0.0;
  /// The JSONL file of per-episode rows.
  std::string out{};
  /// A robotics DREpisodeList file of the episodes' DR values (see LabConfig::drValues); empty to
  /// draw them.
  std::string drValues{};
  /// With drValues: episode e takes the values of the entry of index e mod the list's size and
  /// keeps its own seed (LabConfig::drValuesCycle).
  bool drValuesCycle = false;
  /// A pose-reaching lab's held-out tasks (PolicyIK's single-attempt protocol): a `.pose_pool` of
  /// rows [start joints, goal pose (7), goal joints]. Episode e starts at row e's joints through
  /// the lab's joint_pool_reset event, holds row e's goal through its pose_command (never redrawn)
  /// and runs 160 / 30 s (PolicyIK's 160 decisions at 30 Hz). --episodes defaults to the file's
  /// rows. Without it, a lab whose pose_command names a goal bank (goalBank, goalBanks) runs that
  /// bank's eval tasks (see GoalBankTasks).
  std::string tasks;
  /// Without `tasks`: the bank of the lab's goal bank file (its pose_command's goalBanks) whose
  /// eval tasks run, in place of the pose_command's goalBank. Empty keeps the lab's bank.
  std::string goalBank;
  /// "explicit" runs every actuator with an explicit law and no QP (SlotBot::explicitActuators);
  /// "robot" runs each slot's robot as the robot runs it (SlotBot::actuatorMode "explicit": an
  /// inverse_dynamics arm on its JSC_V3 with the QP); "lab" keeps the lab's.
  std::string actuators = "lab";
  /// The physics rate (Hz) and Mochi integrator in place of the lab variant's; 0 and empty keep
  /// them.
  int physicsHz = 0;
  std::string integrator;
  /// A joint group whose drive metrics the eval appends to the lab's; empty for none.
  /// `drive/tracking_rms` and `drive/tracking_max`: the RMS (mean over the episode) and largest
  /// magnitude of its target_offset (rad or m); `drive/effort_ratio_max`: the largest |effort| /
  /// limit, and `drive/saturated_share`: the share of decisions with a joint at or above 0.98 of
  /// its limit, both of each decision's last physics substep; `drive/joint_speed_max`: its fastest
  /// joint (rad/s or m/s). With `velocityLimits` (one per joint of the group, e.g. the arm spec's
  /// velocity_limits), also `drive/over_velocity_share`: the share of decisions with a joint at or
  /// above its limit.
  std::string driveGroup;
  std::vector<double> velocityLimits;
  /// Which drive metrics `driveGroup` gets: "basic" (the default), the five above, each of
  /// whose features the group must have; or "extended", each of these whose feature the group has
  /// (the others are left out): the basic ones, and `drive/reference_tracking_rms` and
  /// `drive/reference_tracking_max` (the arm filter's joint reference minus the measured joints,
  /// `<group>.reference_offset`: an idc_jsc arm's tracking), `drive/clip_ratio_max` and
  /// `drive/clip_saturated_share` (|effort| over the controller's own clip, `<group>.clip_ratio`:
  /// a JSC_V3's or OSC_V3's spec effort limit times its effort_limit_scale, else the actuator's;
  /// saturated at 0.98), `drive/effort_vs_rating_max` (|effort| over the rated limit,
  /// `<group>.effort_vs_rating`), and `drive/pose_position_error_max` and
  /// `drive/pose_rotation_error_max` (a pose controller's tool pose from its pose input,
  /// `<group>.pose_tracking_error.position` and `.rotation`; an OSC's, not a diff_ik arm's).
  std::string driveMetrics = "basic";
  /// A transfer test's rows (see ParseTransferRows); empty for a plain eval.
  std::string transfer;
  /// The revision the program was built from, as its caller gives it (e.g. a launcher's commit),
  /// for the run file; empty writes null.
  std::string revision;
  /// The command line, for the run file.
  std::vector<std::string> argv;
  /// Where RunEval writes the config it runs and its run file (see WriteRunConfig); empty for
  /// none. superdex_eval writes them beside --out, as `<out stem>.resolved.superdex_lab` and
  /// `<out stem>.run.json`.
  std::string runStem;
};

/// Parses `--lab [--variant] [--globals] --policy --episodes --first --threads --seed --out
/// [--dr-values] [--tasks] [--actuators --physics-hz --integrator --drive-group --drive-metrics
/// --velocity-limits --transfer] [--revision]` and keeps the command line,
/// each followed by its value, --velocity-limits a comma-separated list. --transfer sets
/// --drive-group to "arm" unless given. Returns false for an unknown flag, a flag without a value,
/// a number that does not parse whole, a negative --first, --threads or --physics-hz, no --lab,
/// --policy, --out or positive --episodes (which --tasks may leave out), --globals other than eval
/// or default, --drive-metrics other than basic or extended, --actuators other than lab, explicit
/// or robot, or --transfer rows that do not parse.
[[nodiscard]] bool ParseEvalOptions(int argc, char const* const* argv, EvalOptions& options);

/// One finished episode of an eval.
struct EvalEpisode {
  int64_t episode = -1;
  TaskOutcome outcome = TaskOutcome::Running;
  /// The failure criterion that ended a failed episode.
  std::string failure{};
  /// For a non_finite episode, which value was not finite (TaskEpisodeResult::nonFinite).
  std::string nonFinite;
  int64_t decisions = 0;
  /// Its solver stats (TaskEpisodeResult::solver).
  SolverEpisodeStats solver;
  /// The env's episode seed it ran with; unset for an episode made without it.
  std::optional<uint64_t> envSeed;
  /// The reset depenetration row (TaskEpisodeResult::reset); unset without the block.
  std::optional<TaskEpisodeResult::ResetRow> reset;
  /// Each metric of the lab over the episode, reduced by its reduce as the learner reduces it, in
  /// the lab's order; empty for an env without metrics.
  std::vector<std::pair<std::string, double>> metrics;
};

struct EvalResult {
  /// Sorted by id.
  std::vector<EvalEpisode> episodes{};
  /// The lab's LabConfig::successMetric; empty for the Success outcome.
  std::string successMetric{};
  /// Loading the files and building the collector; then running the episodes.
  double initSeconds = 0.0;
  double steadySeconds = 0.0;
};

/// Runs the eval's episodes on a collector whose envs and teacher take their kinds from `kinds`;
/// every global takes the lab file's eval value. Sets `error` when a file does not load, an
/// episode's given DR values do not fit its env (see LabConfig::drValues), the
/// collector refuses the env or policy, or it does not complete the episodes. `onRecord`,
/// when set, sees each episode's record on the calling thread as it arrives.
[[nodiscard]] EvalResult RunEval(
    EvalOptions const& options,
    LabKinds const& kinds,
    mochi::Error& error,
    std::function<void(EpisodeRecord const&)> const& onRecord = {});

/// `episode` as a JSON object on one line, with keys episode, outcome, failure and decisions,
/// nonFinite for a non_finite episode, and envSeed when set, and metrics when the env has any.
[[nodiscard]] std::string EvalRow(EvalEpisode const& episode);

/// The lab file `lab`'s policy interface as a JSON object on one line: "observation", "action"
/// and "critic" (EnvSpec::critic, empty when the lab declares no critic group), each a list of
/// {"name", "width"} features in order, with a "signature" too for a feature that has one
/// (Features::signatures), and "images" (EnvSpec::images: {"name", "camera", "width", "height",
/// "history"} in order, empty for none). Sets `error` when the lab does not load or build from
/// `kinds`.
[[nodiscard]] std::string
DescribeLab(std::string const& lab, LabKinds const& kinds, mochi::Error& error);

/// One row of a transfer test: the actuators ("lab", "explicit" or "robot", see
/// EvalOptions::actuators) and physics rate (0 for the lab's) it runs, by its label.
struct TransferRow {
  std::string label;
  std::string actuators;
  int physicsHz = 0;
};

/// Parses comma-separated rows, each "lab", "explicit" or "robot" with an optional
/// "@<physics Hz>", e.g. "lab,explicit@1000,robot". Returns false for an empty list or a row
/// that does not parse.
[[nodiscard]] bool ParseTransferRows(std::string const& text, std::vector<TransferRow>& rows);

/// A transfer test's results as a Markdown table, one line per row: its episodes, those that ended
/// in success, non-finite or failure, each lab metric's mean over the episodes (e.g. Reach's
/// episode success, as Reach episodes end at their time limit), and the drive metrics (see
/// EvalOptions::driveGroup): tracking RMS mean, tracking max p95 and max, peak effort ratio,
/// saturated share mean, joint speed max median and max, and with velocity limits the share of
/// decisions over them.
[[nodiscard]] std::string TransferTable(
    std::vector<std::pair<TransferRow, EvalResult>> const& results);

/// The 95% Wilson score interval of `successes` out of `count` > 0 trials.
[[nodiscard]] std::pair<double, double> Wilson95(int64_t successes, int64_t count);

/// The eval tasks of the goal bank `config`'s pose_command names (goalBank of the bank file
/// goalBanks, relative to the lab file), or of the bank `name` of that file when not empty, in
/// `tasks`, the file's FNV-1a hash checked; `tasks` stays empty for a lab without goalBanks. False
/// with `error` set for an unknown bank, a bad file, or a `name` on a lab without goalBanks.
[[nodiscard]] bool GoalBankTasks(
    LabConfig const& config,
    std::string const& name,
    std::string& tasks,
    std::string& error);

/// Points `config`'s joint_pool_reset event and pose_command at the eval tasks `tasks` (see
/// EvalOptions::tasks), as superdex_eval --tasks does; their row count in `rows`. False with
/// `error` set when the lab lacks either or the file does not load.
[[nodiscard]] bool
UseEvalTasks(LabConfig& config, std::string const& tasks, int64_t& rows, std::string& error);

/// Whether `episode` succeeded: its `successMetric` (LabConfig::successMetric) above 0.5, or, with
/// none, its Success outcome.
[[nodiscard]] bool EpisodeSucceeded(EvalEpisode const& episode, std::string_view successMetric);

/// A warning when every one of `episodes` ended at its time limit and success is the Success
/// outcome (no `successMetric`), so a success rate of 0 says nothing about the task; else empty.
[[nodiscard]] std::string TimeLimitSuccessWarning(
    std::vector<TaskOutcome> const& episodes,
    std::string_view successMetric);

/// The metrics' T x M `values` of an episode (T decisions, M = `specs`), each reduced over the T
/// decisions by its reduce, as EvalEpisode::metrics holds them; empty for no metrics or decisions.
[[nodiscard]] std::vector<std::pair<std::string, double>> ReduceMetrics(
    std::vector<TermSpec> const& specs,
    std::vector<float> const& values);

/// The result's summary as a JSON object on one line: episodes, successRate (EpisodeSucceeded),
/// successSource ("metric:" and the successMetric, only when the lab names one), successWilson95,
/// initSeconds and steadySeconds, solver/cappedEpisodes and solver/severeEpisodes (the episodes
/// with a capped or severe step, see SolverEpisodeStats), and each metric's mean and median over
/// the episodes. A result of no episodes has success rate 0 and interval [0, 1].
[[nodiscard]] std::string EvalSummary(EvalResult const& result);

/// `solver` as a JSON object of its fields (an eval row's "solver"; see SolverEpisodeStats).
[[nodiscard]] std::string SolverStatsJson(SolverEpisodeStats const& solver);

} // namespace superdex::lab
