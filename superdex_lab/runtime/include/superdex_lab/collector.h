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
#include <superdex_lab/task_env_config.h>

#include <mochi_core/utils/error.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace superdex::lab {

class BatchedPolicy;
class LabKinds;
struct TerminationSpec;
class MlpPolicy;
class ScriptedPolicyFactory;
struct WindowProgress;

enum class Driver : uint8_t { Policy, Expert, Scripted, Replay };
enum class CollectorStatus : uint8_t { Complete, Cancelled, Failed };

/// One episode portion within an operation. Lease migration never ends a portion.
struct EpisodeRecord {
  int64_t episode = -1;
  int64_t operation = -1;
  int64_t policyVersion = -1;
  int64_t window = -1;
  TaskOutcome outcome = TaskOutcome::Running;
  std::string failure;
  /// For a NonFinite outcome, which value was not finite (TaskEpisodeResult::nonFinite).
  std::string nonFinite;
  /// For an ended episode, its solver stats (TaskEpisodeResult::solver); zero before the end.
  SolverEpisodeStats solver;
  /// The episode's reset depenetration row (TaskEpisodeResult::reset); unset without the block.
  std::optional<TaskEpisodeResult::ResetRow> reset;
  int t0 = 0;
  int steps = 0;
  /// T+1 genuine states, including the final pre-reset successor.
  std::vector<float> observation;
  std::vector<float> record;
  /// T+1 rows of the critic observation group (EnvSpec::critic), like observation; empty
  /// without one.
  std::vector<float> critic;
  /// T physical actions, deterministic policy outputs and optional teacher labels.
  std::vector<float> action;
  std::vector<float> policyMean;
  std::vector<float> expert;
  std::vector<Driver> driver;
  std::vector<uint8_t> actionValid;
  std::vector<uint8_t> stateValid;
  std::vector<uint8_t> transitionValid;
  /// Actual physics duration per decision [s], excluding resets and invalid nonstepped actions.
  std::vector<double> advanceSeconds;
  double advancedSeconds = 0.0;
  /// T rewards (each the sum of the reward terms'), T x K reward terms and T x M metric values
  /// (see Env::WriteTerms), and the C curriculum contributions of an episode that ended (zeros
  /// for a running one); empty for envs without terms.
  std::vector<float> reward;
  std::vector<float> rewardTerms;
  std::vector<float> metrics;
  std::vector<float> curriculum;
  /// Each buffer holds T rows of state, one before and one after each decision.
  /// A width of zero means the policy has no state.
  int memoryDim = 0;
  std::vector<float> memoryPrev{};
  std::vector<float> memoryNext{};
  /// One weight generation per decision when a batched policy supplies it. Empty otherwise.
  std::vector<int64_t> parameterGeneration{};
  /// Collector stream slot that executed this episode piece (-1 if unset).
  int slot = -1;
};

struct CollectorPolicy {
  /// At most one acting artifact, or none to let the explicit teacher drive. A batched policy acts
  /// on its own threads while its envs are parked (see BatchedPolicy); its action is the policy
  /// mean, like an MLP's without `sample`.
  std::shared_ptr<MlpPolicy const> mlp{};
  std::shared_ptr<ScriptedPolicyFactory const> scripted{};
  std::shared_ptr<BatchedPolicy> batched{};
  /// Optional teacher labels/fallback. Binding and episode state are local to each Env.
  std::shared_ptr<ScriptedPolicyFactory const> teacher{};
  bool sample = false;
  /// Gaussian stds in physical action units, except on Policy rows when `tanhScale` is set.
  /// Expert mixing and Scripted rows use additive noise in physical units. Their means are not
  /// `policyMean`; PPO must refuse mixing. Whole teacher episodes receive no noise.
  std::vector<float> actionStd{};
  double expertFraction = 0.0;
  /// The share of training episodes the teacher drives end to end, drawn once per episode at its
  /// reset: their decisions are Expert rows with the teacher's action and no action noise. A
  /// batched policy still sees, and records, every decision.
  double teacherEpisodeFraction = 0.0;
  /// For Policy rows with means `tanhScale * tanh(u) + tanhOffset`, adds `actionStd` (or a batched
  /// policy's `ActionStd` when `sample` is true) in u's units. Empty: add noise in action units.
  /// Must be empty when `sample` is true with `mlp`.
  std::vector<float> tanhScale{};
  int64_t version = 0;
  static constexpr int kMaxNoiseHold = 1 << 16;
  /// Max steps to hold one noise draw per env slot (1 gives per-step i.i.d. noise; upper-bounded
  /// by `kMaxNoiseHold`). When > 1, each draw picks hold length k in [1, noiseHoldMax] with
  /// P(k) ~ k^(-noiseHoldZeta). Resets on episode reset or noise-hold config change; survives
  /// weight updates with unchanged settings.
  int noiseHoldMax = 1;
  float noiseHoldZeta = 2.0f;
  /// Optional offset paired with `tanhScale` (empty means 0). Needs non-empty `tanhScale`,
  /// `actionDim` length, and finite values.
  std::vector<float> tanhOffset{};
};

/// Exact delivered counts. A cancelled/failed operation is never a learning window.
struct CollectorComplete {
  int64_t operation = -1;
  int64_t window = -1;
  int64_t policyVersion = -1;
  CollectorStatus status = CollectorStatus::Complete;
  int64_t admittedDecisions = 0;
  int64_t admittedEpisodes = 0;
  int64_t segments = 0;
  int64_t decisions = 0;
  int64_t episodes = 0;
  std::array<int64_t, 5> outcomeCounts{};
  static_assert(static_cast<std::size_t>(TaskOutcome::Failure) + 1 == 5);
  double advancedSeconds = 0.0;
  /// Training IDs actually allocated, including live episodes not ended or delivered yet.
  int64_t allocatedTrainingEpisodeHighwater = -1;
  std::string failure;
};

/// How workers take ready envs; records never depend on it.
struct CollectorScheduling {
  /// The most decisions in a row a worker takes on one env of an inline policy before it puts the
  /// env back on the ready queue, so that the env's scene stays in one core's caches; on a batched
  /// policy's env it takes one.
  int consecutiveDecisions = 8;
};

/// Globally ordered FIFO: exactly one member is present, Complete follows all data and leases.
struct CollectorEvent {
  std::unique_ptr<EpisodeRecord> record;
  std::optional<CollectorComplete> complete;
};

/// TaskEnv configs that one Collector shares out by training stream index or evaluation episode
/// ID, modulo the pool size. Every lab's envs must have the same spec.
struct LabPool {
  std::vector<LabConfig> labs;
};

/// Global training episode IDs assigned to this collector. `stride` is the distance between IDs
/// on the same rank. With `logicalStreams` set, episode E uses the startup baseline of logical
/// stream E % logicalStreams regardless of the env slot that runs it. For a lab pool, a positive
/// logical stream count must be at least the pool size.
struct TrainingEpisodes {
  int64_t stride = 1;
  int logicalStreams = 0;
};

/// What a Collector builds its envs from: a TaskEnv config, a pool of them, or a factory for any
/// other Env. Scripted and teacher policies bind to TaskEnvs alone.
using EnvSource = std::variant<LabConfig, EnvFactory, LabPool>;

/// One live engine per process; no independent live Mochi context may coexist with it.
/// Workers take ready envs in FIFO order, each for a run of consecutive decisions (see
/// CollectorScheduling), so that an env's scene stays in one core's caches; which worker steps an
/// env never changes its records. An env driven by a batched policy is parked between its decisions
/// while the policy computes its action, and its worker takes another env meanwhile (see
/// BatchedPolicy). Worker0 owns the zero-worker context. Peers bind before work and unbind before
/// teardown. Owner methods only access cached data; Close joins and drains the batched policies,
/// never calls live physics objects.
class Collector {
 public:
  /// `seed` is the run's: training TaskEnvs draw with Derive(LabConfig::seed, "run", seed), and
  /// evaluation envs keep the lab file's seed, so every run evaluates the same episodes. The
  /// Collector's own draws (action noise, the driver) use the seed of the envs they drive (`seed`
  /// for an env factory), so an evaluation's are the same for every run too.
  /// TaskEnvs bind their components and terms from `kinds`, which the collector copies.
  [[nodiscard]] static std::unique_ptr<Collector>
  Create(EnvSource source, LabKinds const& kinds, int threads, uint64_t seed, mochi::Error& error);
  ~Collector();
  Collector(Collector const&) = delete;
  Collector& operator=(Collector const&) = delete;
  Collector(Collector&&) = delete;
  Collector& operator=(Collector&&) = delete;

  void Close();
  [[nodiscard]] bool Closed() const;
  /// Diagnostic only: Complete must still be received to end Busy.
  [[nodiscard]] bool ProducersQuiescent() const;
  /// Sets `error` when the policy's features are not the env's (see CheckPolicy), the policy is
  /// scripted or has a teacher and the envs are not TaskEnvs, or a batched policy's Bind fails.
  void SetPolicy(CollectorPolicy policy, mochi::Error& error);
  /// Sets how workers take ready envs, between operations. Sets `error`, changing nothing, for
  /// fewer than one consecutive decision or while an operation is open.
  void SetScheduling(CollectorScheduling scheduling, mochi::Error& error);
  /// Sets globals by name (see EnvSpec::globalNames) for the training windows that follow; names
  /// left out keep their values, which start at the lab file's defaults. Each stream takes the new
  /// values at its first decision of the window, before any reset it starts, mid-episode too; a
  /// continued piece's first row, sampled before, keeps the old values. Evaluations use the lab
  /// file's eval values. Sets `error`, changing nothing, for a name the envs do not declare, or
  /// while an operation is open.
  void SetGlobals(std::map<std::string, float, std::less<>> const& values, mochi::Error& error);
  /// Lazily constructed training envs; s allocates first+s, first+s+envs, ... .
  void OpenStream(int64_t first, int envs, mochi::Error& error);
  /// The layout-stable form allocates first+(s+k*envs)*stride for physical slot s and
  /// selects startup DR and lab from the logical stream rather than that slot.
  void OpenStream(int64_t first, int envs, TrainingEpisodes episodes, mochi::Error& error);
  /// Sets the maximum number of evaluation envs, before binding a batched policy and between
  /// operations. Zero uses the worker count; -1 disables evaluation. Only batched policies can
  /// use more envs than workers.
  void SetEvaluationEnvs(int envs, mochi::Error& error);
  /// Isolated finite evaluation of exactly [first, first+count), between windows only.
  void Start(int64_t first, int64_t count, mochi::Error& error);
  [[nodiscard]] int64_t StartWindow(int stepsPerEnv, mochi::Error& error);
  /// StartWindow that keeps the streams level past `balanceFrom` decisions each (0: no balance
  /// point): a lease stops when its stream reaches it, and past it takes one decision, so that a
  /// StopWindow there finds every stream within about one decision of the others. Nothing waits:
  /// streams past it keep stepping while a worker is still in a lease below it.
  [[nodiscard]] int64_t StartWindow(int stepsPerEnv, int balanceFrom, mochi::Error& error);
  /// Ends the open window early, ragged: every stream ends after the decision it is
  /// taking, if any, without catching up to the others. A lease ends at that decision, and every
  /// piece then ends, a live episode's as Running, to continue in the next window. A parked env's
  /// decision is dropped when its action returns, to be taken again in the next window, unless it
  /// began an episode (its reset cannot be undone): that one finishes. Complete then
  /// reports admittedDecisions = decisions = the streams' decisions at the stop. Where streams stop
  /// depends on timing, so a stopped window's length is not reproducible; its records per decision
  /// are. Returns false, changing nothing, when no window is open, its Complete is already queued,
  /// it was already stopped, Close has begun, or a worker has failed. Sets `error` for an
  /// evaluation.
  bool StopWindow(mochi::Error& error);
  /// The decisions taken so far in the open window or evaluation; any thread, without waiting.
  [[nodiscard]] int64_t WindowDecisions() const;
  /// Null is a timeout, not completion, or Close once the queue is drained. Busy clears when
  /// Complete is received.
  [[nodiscard]] std::unique_ptr<CollectorEvent> Pop(
      std::chrono::microseconds timeout,
      mochi::Error& error);

  /// The effective evaluation configs, in pool order; empty for a custom env factory.
  [[nodiscard]] std::span<LabConfig const> EvaluationLabs() const;
  /// The effective config used by an evaluation episode (nonnegative ID), or null for a factory.
  [[nodiscard]] LabConfig const* EvaluationLabConfig(int64_t episode) const;

  /// The evaluation envs' spec (see Env); a training env's may also carry episode state (a random
  /// initial step). The accessors below read it.
  [[nodiscard]] EnvSpec const& Spec() const;
  [[nodiscard]] int PhysicsHz() const;
  [[nodiscard]] int MaxSteps() const;
  [[nodiscard]] std::vector<std::string> const& ObservationNames() const;
  [[nodiscard]] std::vector<int> const& ObservationWidths() const;
  /// Each observation feature's signature (Features::signatures), empty for none; one per name.
  [[nodiscard]] std::vector<std::string> ObservationSignatures() const;
  [[nodiscard]] std::vector<std::string> const& RecordNames() const;
  [[nodiscard]] std::vector<int> const& RecordWidths() const;
  [[nodiscard]] std::vector<std::string> const& CriticNames() const;
  [[nodiscard]] std::vector<int> const& CriticWidths() const;
  [[nodiscard]] std::vector<std::string> const& ActionNames() const;
  [[nodiscard]] std::vector<int> const& ActionWidths() const;
  [[nodiscard]] std::vector<std::string> const& GlobalNames() const;
  /// The evaluation env's TaskEnv::ImplicitTerminations and TaskEnv::AppliedDefaults, which a
  /// run's resolved lab lists (WithImplicitBinds); empty when the envs are not TaskEnvs.
  [[nodiscard]] std::vector<TerminationSpec> const& ImplicitTerminations() const;
  [[nodiscard]] std::vector<std::string> const& AppliedDefaults() const;
  /// Pools the TaskEnvs' curricula after a window (see Curriculum, PoolCurricula): `values` (one
  /// per Spec().curricula, updated in place), `stepSums` [steps, curricula] row-major. Sets `error`
  /// for sizes that do not fit or envs that are not TaskEnvs with curricula.
  void PoolCurricula(
      std::span<double> values,
      std::span<double const> stepSums,
      WindowProgress const& progress,
      mochi::Error& error) const;

 private:
  struct Impl;
  explicit Collector(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::lab
