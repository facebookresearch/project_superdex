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

// superdex_eval --lab LAB.superdex_lab [--variant train] [--globals eval|default] --policy POLICY
//     --episodes N [--first E] [--threads T] [--seed S] [--action-std S] --out ROWS.jsonl
//     [--dr-values DR.json [--dr-values-cycle 1]]
//     [--tasks TASKS.pose_pool | --goal-bank BANK]
//     [--actuators lab|explicit|robot] [--physics-hz HZ] [--integrator bdf2|backward_euler]
//     [--drive-group GROUP] [--drive-metrics basic|extended] [--velocity-limits L1,L2,...]
//     [--transfer ROWS]
// superdex_eval --describe --lab LAB.superdex_lab
// superdex_eval --list-kinds
//   Prints the registered kind names as JSON, without loading a lab.
//
// Runs episodes [E, E + N) through the collector, on the same drain the learner reads, writes one
// JSON row per episode to ROWS.jsonl and logs the summary: the success rate with its 95% Wilson
// interval, and the init and steady seconds. POLICY is a .superdex_policy file (an MLP, acting
// deterministically) or a scripted policy file. --seed sets the env's episode seed (the lab's
// `seed`: goals, placements, DR, and the collector's draws for its envs); each row records the env
// seed it ran with (envSeed). --action-std S adds Gaussian noise of std S to each value of the
// policy's action before the env takes it, drawn by the collector. The globals start at the lab's
// eval values, or with --globals default at their defaults, where training starts (see
// ApplyGlobals); the log and the run file ("globalsFrom") say which. DR.json, a
// robotics DREpisodeList (a Python sampler's), gives each episode's DR values in place of drawing
// them; it must hold an entry for every episode, with exactly the lab's keys. With
// --dr-values-cycle 1, episode e takes the values of entry e mod the list's size and keeps its own
// seed (LabConfig::drValuesCycle). With --describe
// it prints the lab's policy interface (its observation and action features and widths) as one
// JSON line instead. With --tasks, a pose-reaching lab runs its held-out tasks, one per episode
// (see EvalOptions::tasks), and --episodes defaults to all of them; --goal-bank BANK runs the eval
// tasks of the bank BANK of the lab's goal bank file instead of its own bank's (see
// EvalOptions::goalBank). --actuators explicit runs every
// actuator with an explicit law and no QP (SlotBot::explicitActuators), --actuators robot each
// robot as the robot runs it (SlotBot::actuatorMode "explicit": an inverse_dynamics arm on its
// JSC_V3 with the QP), and --physics-hz and
// --integrator replace the variant's physics rate and integrator; --drive-group adds a joint
// group's drive metrics: tracking, torque saturation and joint speed, and with --velocity-limits
// (one per joint of the group) the share of decisions over them (see EvalOptions::driveGroup);
// --drive-metrics extended adds the reference tracking, clip and rating ratios and pose tracking
// errors, each where the group has its feature (see EvalOptions::driveMetrics).
// --transfer ROWS, e.g. lab,explicit@1000,robot, runs the same episodes once per row (each
// "lab", "explicit" or "robot" actuators, at the lab's physics rate or "@HZ"), with the
// drive metrics of
// --drive-group (default arm), writes row r's episodes to OUT.r.jsonl (OUT being --out without its
// extension, '@' in r written '_') and the table to OUT.md, and logs the table. A NaN or infinite
// metric is written as null and counted (the row's and the summary's nonFiniteMetrics). Exits 0 on
// success, 1 when the eval fails, 2 for bad flags and 3 when every row was written but some metric
// was not finite.

#include <superdex_lab/eval_runner.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/standard_kinds.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

// The number of NaN or infinite metric values over `result`'s episodes (written as null).
int64_t NonFiniteMetricCount(EvalResult const& result) {
  int64_t count = 0;
  for (EvalEpisode const& episode : result.episodes) {
    for (auto const& [name, value] : episode.metrics) {
      count += std::isfinite(value) ? 0 : 1;
    }
  }
  return count;
}

/* Runs the eval, writes its rows to options.out, the config it runs and its run file beside them
   (`<out stem>.resolved.superdex_lab`, `<out stem>.run.json`), and logs its summary; nullopt after
   failing. */
std::optional<EvalResult> Run(EvalOptions const& options, LabKinds const& kinds) {
  std::ofstream out{options.out, std::ios::binary};
  if (!out) {
    MOCHI_LOG_ERROR("superdex_eval: cannot open %s", options.out.c_str());
    return std::nullopt;
  }
  EvalOptions run = options;
  run.runStem = std::filesystem::path{options.out}.replace_extension().string();
  mochi::Error error;
  EvalResult result = RunEval(run, kinds, error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("superdex_eval: %s", error.ToString().c_str());
    return std::nullopt;
  }
  for (EvalEpisode const& episode : result.episodes) {
    out << EvalRow(episode) << '\n';
  }
  if (!out.flush()) {
    MOCHI_LOG_ERROR("superdex_eval: cannot write %s", options.out.c_str());
    return std::nullopt;
  }
  MOCHI_LOG("%s", EvalSummary(result).c_str());
  if (int64_t const nonFinite = NonFiniteMetricCount(result); nonFinite > 0) {
    MOCHI_LOG_ERROR(
        "superdex_eval: %lld non-finite metric values, written as null in %s",
        static_cast<long long>(nonFinite),
        options.out.c_str());
  }
  return result;
}

constexpr int kNonFiniteMetricsExit = 3;

} // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view{argv[1]} == "--list-kinds") {
    mochi::SetLogCallback(
        [](mochi::LogChannel /*channel*/, char const* message, char const* file, int line) {
          std::fprintf(stderr, "%s(%d): %s\n", file, line, message);
        });
    LabKinds kinds;
    RegisterStandardKinds(kinds);
    std::printf("%s\n", KindNamesText(kinds).c_str());
    return 0;
  }
  LabKinds kinds;
  RegisterStandardKinds(kinds);
  if (argc == 4 && std::string_view{argv[1]} == "--describe" &&
      std::string_view{argv[2]} == "--lab") {
    // Building the env logs; stdout carries the description alone.
    mochi::SetLogCallback(
        [](mochi::LogChannel /*channel*/, char const* message, char const* file, int line) {
          std::fprintf(stderr, "%s(%d): %s\n", file, line, message);
        });
    mochi::Error error;
    std::string const description = DescribeLab(argv[3], kinds, error);
    if (!error.IsOK()) {
      MOCHI_LOG_ERROR("superdex_eval: %s", error.ToString().c_str());
      return 1;
    }
    std::printf("%s\n", description.c_str());
    return 0;
  }
  EvalOptions options;
  if (!ParseEvalOptions(argc, argv, options)) {
    MOCHI_LOG_ERROR(
        "usage: superdex_eval --lab LAB.superdex_lab [--variant train] [--globals eval|default]\n"
        "    --policy (POLICY.superdex_policy | SCRIPTED.json)\n"
        "    --episodes N [--first E] [--threads T] [--seed S] [--action-std S] --out ROWS.jsonl\n"
        "    [--dr-values DR.json [--dr-values-cycle 1]] [--tasks TASKS.pose_pool | --goal-bank BANK]\n"
        "    [--actuators lab|explicit|robot] [--physics-hz HZ]\n"
        "    [--integrator bdf2|backward_euler]\n"
        "    [--drive-group GROUP] [--drive-metrics basic|extended] [--velocity-limits L1,L2,...]\n"
        "    [--transfer ROWS, e.g. lab,explicit@1000,robot] [--revision REV]\n"
        "   or: superdex_eval --describe --lab LAB.superdex_lab\n"
        "   or: superdex_eval --list-kinds");
    return 2;
  }
  std::error_code ignored;
  std::filesystem::create_directories(
      std::filesystem::absolute(options.out).parent_path(), ignored);
  if (options.transfer.empty()) {
    std::optional<EvalResult> const result = Run(options, kinds);
    if (!result) {
      return 1;
    }
    return NonFiniteMetricCount(*result) > 0 ? kNonFiniteMetricsExit : 0;
  }
  std::vector<TransferRow> rows;
  if (!ParseTransferRows(options.transfer, rows)) {
    return 2;
  }
  std::filesystem::path stem{options.out};
  stem.replace_extension();
  std::vector<std::pair<TransferRow, EvalResult>> results;
  for (TransferRow const& row : rows) {
    EvalOptions rowOptions = options;
    rowOptions.actuators = row.actuators;
    rowOptions.physicsHz = row.physicsHz;
    std::string label = row.label;
    std::replace(label.begin(), label.end(), '@', '_');
    rowOptions.out = stem.string() + "." + label + ".jsonl";
    MOCHI_LOG("superdex_eval: transfer row %s", row.label.c_str());
    std::optional<EvalResult> result = Run(rowOptions, kinds);
    if (!result) {
      return 1;
    }
    results.emplace_back(row, std::move(*result));
  }
  std::string const table = TransferTable(results);
  std::string const tablePath = stem.string() + ".md";
  std::ofstream out{tablePath, std::ios::binary};
  out << table;
  if (!out.flush()) {
    MOCHI_LOG_ERROR("superdex_eval: cannot write %s", tablePath.c_str());
    return 1;
  }
  MOCHI_LOG("%s", table.c_str());
  bool const nonFinite = std::ranges::any_of(
      results, [](auto const& row) { return NonFiniteMetricCount(row.second) > 0; });
  return nonFinite ? kNonFiniteMetricsExit : 0;
}
