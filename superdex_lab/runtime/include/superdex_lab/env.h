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

#include <superdex_lab/policy/mlp_policy.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace mochi {
class Context;
} // namespace mochi

namespace superdex::lab {

enum class TaskOutcome : uint8_t { Running, Success, TimeLimit, NonFinite, Failure };

/// A capped step's residual at or above this is severe (SolverEpisodeStats::severeSteps), in the
/// units of Mochi's SolverStats::residualNorm. Provisional: calibrated on one episode (FID-4).
inline constexpr double kSevereResidual = 10.0;

/// The edges of SolverEpisodeStats::cappedByResidualDecade, in the units of Mochi's
/// SolverStats::residualNorm: bucket 0 holds residuals below the first edge, bucket i (1..10) those
/// from edge i-1 (inclusive) to edge i, the last those from 1e3 up.
inline constexpr std::array<double, 10>
    kCappedResidualEdges{1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0};

/// Mochi's nonlinear solver over an episode's physics steps, read after each step
/// (Scene::GetSolverStats). Mochi merges every awake island and integration stage of a step into
/// one record: the most Newton iterations, the worst status, and residualNorm, the combined RMS
/// over islands of each island's mean squared stage residual, not any one island's. A step is
/// capped when its status is Stopped and its iterations reach the scene's Newton cap
/// (nonLinearSolver.maxIter), or when it is Diverged. With several islands or stages that reads
/// "some island or stage stopped and some island or stage used the cap", not necessarily the same
/// one. Metrics only.
struct SolverEpisodeStats {
  /// The physics steps of the episode's decisions; the reset's settle steps are not counted here.
  int physicsSteps = 0;
  int cappedSteps = 0;
  /// Capped steps whose residual is kSevereResidual or more or not finite, and Diverged steps.
  int severeSteps = 0;
  int divergedSteps = 0;
  /// Steps that stopped below the cap (benign early stops, e.g. on the relative step tolerance).
  int uncappedStoppedSteps = 0;
  /// Capped steps among the reset's settle steps (resetSettleSteps).
  int settleCappedSteps = 0;
  /// The largest finite residual of a capped step; 0 without one.
  double maxCappedResidual = 0.0;
  /// Whether a capped step's residual was not finite.
  bool nonFiniteResidual = false;
  /// The episode's physics step (from 0) of its first capped step; -1 without one.
  int firstCappedStep = -1;
  int maxNewtonIters = 0;
  int maxLineSearchIters = 0;
  /// The capped steps (as cappedSteps: Stopped at the Newton cap, or Diverged) by residual decade
  /// (see kCappedResidualEdges); a capped step whose residual is not finite counts in
  /// cappedResidualNonFinite instead. They sum to cappedSteps.
  std::array<int, kCappedResidualEdges.size() + 1> cappedByResidualDecade{};
  int cappedResidualNonFinite = 0;
};

struct TaskEpisodeResult {
  int64_t episode = -1;
  TaskOutcome outcome = TaskOutcome::Running;
  int steps = 0;
  /// The physics time the episode's decisions advanced (s): a non-finite action's decision, which
  /// does not step, and the reset add none.
  double advancedSeconds = 0.0;
  /// For a failure, the first of the task's failure criteria that holds at the end of the step,
  /// as text. For a time limit a time-out termination ended (TerminationSpec::timeOut), its name;
  /// empty for the episode's own limit. For a success a success termination ended
  /// (TerminationSpec::success), its name; empty for the task's success criteria. For a NonFinite
  /// end, what was not finite: "action", "targets", "effect" (a component effect refused for a
  /// non-finite value), "state" or "termination" (a termination's feature).
  std::string failure{};
  /// For a non-finite ending, the first value that was not finite, as text: `action[i]`,
  /// `targets: <controller>[i] (<joint>)`, `state: <actor> <part>` (e.g.
  /// `state: fr3_v2_dg5f_right joint fr3_joint4 velocity`) or, for a component effect refused for
  /// a non-finite value, `effect: <component> <effect>`; empty for a termination's feature.
  std::string nonFinite;
  SolverEpisodeStats solver;
  /// With LabConfig::resetDepenetration, what its reset did (the row's "reset"); unset without.
  struct ResetRow {
    int draws = 0;
    int bodyRedraws = 0;
    int selfRedraws = 0;
    /// The kept draw's body draw index and self attempt (0 = the first hand draw).
    int bodyDraw = 0;
    int selfAttempt = 0;
    /// The kept draw's projection, summed over its bodies (world, m).
    std::array<double, 3> shift{};
    bool exhausted = false;
    std::string pair;
    double depth = 0.0;
  };
  std::optional<ResetRow> reset;
};

/// Named features in order; a feature of width w is w consecutive values.
struct Features {
  std::vector<std::string> names;
  std::vector<int> widths;
  /// Per feature, the entry options that change what it reads under its name, e.g.
  /// "normalizedLimits=hard,normalizedClip=false" (FeatureSpec::normalizedLimits and
  /// normalizedClip); empty for none, as for a feature past the list's end. A policy's input
  /// carries its feature's as `signature` (see CheckPolicy).
  std::vector<std::string> signatures;
  /// What each feature reads; empty when the env does not say (see CheckPolicy).
  std::vector<FeatureReading> readings{};
  [[nodiscard]] int Dim() const {
    return std::accumulate(widths.begin(), widths.end(), 0);
  }
  /// Feature `i`'s signature, empty past the list's end.
  [[nodiscard]] std::string Signature(std::size_t i) const {
    return i < signatures.size() ? signatures[i] : std::string{};
  }
};

/// A camera image the lab defines for camera policies (LabConfig::images): its name, by which a
/// learner's observation groups read it, its camera, its size after the image transform [px], and
/// its frame history (CameraImageSpec::history).
struct ImageSpec {
  std::string name;
  std::string camera;
  int width = 0;
  int height = 0;
  int history = 1;
};

/// What an env's policy and records see, fixed for the env's life.
struct EnvSpec {
  Features observation{};
  Features action{};
  Features record{};
  /// The critic observation group: privileged inputs that value functions read in training. Every
  /// critic or value head reads this one group; deployed policies never do. Empty for none.
  Features critic{};
  /// The lab's camera images in its order (LabConfig::images); empty for none. The env renders
  /// nothing: a camera policy renders them.
  std::vector<ImageSpec> images{};
  /// The physics time of one decision (s), the physics rate (Hz) and the decisions an episode may
  /// take.
  double controlDt = 0.0;
  int physicsHz = 0;
  int maxSteps = 0;
  /// Whether an episode also depends on the env's earlier episodes: randomization drawn once per
  /// env, a random initial step in the env's first episode, or a curriculum the env adapts from its
  /// episodes' outcomes. Training windows give each env a fixed sequence of episodes, so this
  /// changes no training record; an evaluation builds a fresh env for each episode of such envs.
  bool carriesEpisodeState = false;
  /// The globals the env reads (see Env::SetGlobals) and the values training starts from.
  std::vector<std::string> globalNames{};
  std::vector<float> globalDefaults{};
  /// The env's reward terms, metric terms and curricula by name, in the order WriteTerms writes
  /// them; empty for an env without terms.
  std::vector<std::string> rewards{};
  std::vector<std::string> metrics{};
  std::vector<std::string> curricula{};
};

/// Provenance of the action executed by the most recent Env::Step().
struct StepAppliedAction {
  /// Pre-clip action override when the env replaced the caller's action (Spec().action.Dim()
  /// values); empty when the caller's action ran unmodified. Valid until the next Step or Reset.
  mochi::Span<float const> action{};
  /// True when the env replayed a taped action (sets Driver::Replay in Collector).
  bool replayed = false;
};

/// What the Collector drives: an env stepped one decision at a time. It is created, stepped and
/// destroyed on one worker thread, with its Mochi context bound there.
///
/// Reset starts episode `episode`; its randomness is keyed by the env's seed and `episode` (and,
/// with EnvSpec::carriesEpisodeState, the env's earlier episodes). Step takes one decision of
/// Spec().action.Dim() values; a non-finite action, target or physics state ends the episode
/// (TaskOutcome::NonFinite, with TaskEpisodeResult::nonFinite saying which value) without an
/// error, and the next Reset starts a new episode as after any other ending. The episode ends when
/// Done(): Result() then holds its outcome. Every fallible call does nothing when `error` is
/// already set; after an error from a reset or a step, the env refuses to step until a reset
/// succeeds.
class Env {
 public:
  virtual ~Env() = default;
  virtual void Reset(int64_t episode, mochi::Error& error) = 0;
  virtual void Step(mochi::Span<float const> action, mochi::Error& error) = 0;
  /// Pre-clip action override from the last Step(). Default: empty (caller's action stands).
  [[nodiscard]] virtual StepAppliedAction LastAppliedAction() const {
    return {};
  }
  /// Writes the observation (Spec().observation.Dim() values) or the record features
  /// (Spec().record.Dim() values).
  virtual void WriteObservation(mochi::Span<float> out, mochi::Error& error) const = 0;
  virtual void WriteRecord(mochi::Span<float> out, mochi::Error& error) const = 0;
  /// Writes the critic's observation (Spec().critic.Dim() values); envs without one write none.
  virtual void WriteCritic(mochi::Span<float> /*out*/, mochi::Error& /*error*/) const {}
  /// Writes the last decision's reward of each reward term (Spec().rewards: weight × value × dt)
  /// and value of each metric term (Spec().metrics), zeros after a reset or a decision that did
  /// not step; and, once the episode is done, each curriculum's contribution (Spec().curricula),
  /// zeros before. Envs without terms write none.
  virtual void WriteTerms(
      mochi::Span<float> /*rewards*/,
      mochi::Span<float> /*metrics*/,
      mochi::Span<float> /*curricula*/,
      mochi::Error& /*error*/) const {}
  /// Sets the globals' values, one per Spec().globalNames name, at once, mid-episode too; until the
  /// first call the env uses its own (evaluation) values. Envs without globals ignore it.
  virtual void SetGlobals(mochi::Span<float const> /*values*/, mochi::Error& /*error*/) {}
  [[nodiscard]] virtual bool Done() const = 0;
  [[nodiscard]] virtual TaskEpisodeResult const& Result() const = 0;
  [[nodiscard]] virtual EnvSpec const& Spec() const = 0;
};

/// Builds an env on the calling thread, with `context` bound there. One factory serves every
/// worker, so calls may be concurrent. Returns null and sets `error` when the env cannot be built.
using EnvFactory =
    std::function<std::unique_ptr<Env>(mochi::Context* context, mochi::Error& error)>;

[[nodiscard]] char const* ToString(TaskOutcome outcome);

} // namespace superdex::lab
