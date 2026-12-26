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

#include <superdex_lab/collector.h>

#include "feature_reading.h"
#include "terms.h"

#include <superdex_lab/batched_policy.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/policy_check.h>
#include <superdex_lab/reset_sampler.h>
#include <superdex_lab/scripted_policy.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/term.h>

#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/domain_randomization/random.h>

#include <mochi_core/utils/guarded.h>
#include <mochi_physics/mochi_physics.h>

#include <superdex_profiler/scope.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>

#if defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>
#endif

namespace superdex::lab {
namespace {

std::atomic<bool> gLiveEngine{false};
// Training envs' seeds: Derive(lab seed, kRunKey, run seed).
constexpr std::string_view kRunKey = "run";
// The Collector's draws: Derive(EpisodeSeed(its envs' seed, episode), key, step).
constexpr std::string_view kNoiseKey = "collector/noise";
constexpr std::string_view kNoiseHoldKey = "collector/noise_hold";
constexpr std::string_view kDriverKey = "collector/driver";
constexpr std::string_view kTeacherEpisodeKey = "collector/teacher_episode";
/* atanh's argument stays inside (-1, 1) for a mean on the tanh's bound. */
constexpr double kMaxTanh = 1.0 - 1e-6;

std::vector<double> BuildNoiseHoldCdf(int maxHold, float zeta) {
  if (maxHold <= 1) {
    return {};
  }
  std::vector<double> cdf(static_cast<std::size_t>(maxHold), 0.0);
  double total = 0.0;
  for (int k = 1; k <= maxHold; ++k) {
    total += std::pow(static_cast<double>(k), -static_cast<double>(zeta));
    cdf[static_cast<std::size_t>(k - 1)] = total;
  }
  for (double& v : cdf) {
    v /= total;
  }
  cdf.back() = 1.0;
  return cdf;
}

bool Finite(std::span<float const> values) {
  return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
}

void Require(mochi::Error const& error) {
  if (!error.IsOK()) {
    throw std::runtime_error(error.GetDescription());
  }
}

/* Names the calling worker lab-worker-N for per-thread tools (top -H, perf). Linux names hold 15
   characters. */
void NameWorkerThread([[maybe_unused]] int worker) {
#if defined(__linux__) && !defined(__ANDROID__)
  std::string const name = "lab-worker-" + std::to_string(worker);
  pthread_setname_np(pthread_self(), name.c_str());
#endif
}

LabConfig const* LabAt(EnvSource const& source, std::size_t index) {
  if (auto const* pool = std::get_if<LabPool>(&source)) {
    return &pool->labs[index % pool->labs.size()];
  }
  return std::get_if<LabConfig>(&source);
}

/* Builds an env in the selected lab; a TaskEnv draws its startup DR for `startupEpisode`. */
std::unique_ptr<Env> MakeEnv(
    EnvSource const& source,
    LabKinds const& kinds,
    mochi::Context* context,
    int64_t startupEpisode,
    std::size_t labIndex,
    mochi::Error& error,
    bool allowRandomInitialStep = true) {
  MOCHI_ERROR_RETURN(error, nullptr);
  LabConfig const* config = LabAt(source, labIndex);
  if (config == nullptr) {
    return std::get<EnvFactory>(source)(context, error);
  }
  if (allowRandomInitialStep || !config->randomInitialStep) {
    return TaskEnv::Create(context, *config, kinds, startupEpisode, error);
  }
  LabConfig next = *config;
  next.randomInitialStep = false;
  return TaskEnv::Create(context, next, kinds, startupEpisode, error);
}

bool SameFeatures(Features const& a, Features const& b) {
  if (a.names != b.names || a.widths != b.widths ||
      !std::ranges::equal(a.readings, b.readings, &SameNumbers)) {
    return false;
  }
  for (std::size_t i = 0; i < a.names.size(); ++i) {
    if (a.Signature(i) != b.Signature(i)) {
      return false;
    }
  }
  return true;
}

/* Whether envs of specs `a` and `b` can share a Collector: the same features, rates, step limit,
 * globals and terms. */
bool SameSpec(EnvSpec const& a, EnvSpec const& b) {
  return SameFeatures(a.observation, b.observation) && SameFeatures(a.action, b.action) &&
      SameFeatures(a.record, b.record) && SameFeatures(a.critic, b.critic) &&
      a.controlDt == b.controlDt && a.physicsHz == b.physicsHz && a.maxSteps == b.maxSteps &&
      a.globalNames == b.globalNames && a.rewards == b.rewards && a.metrics == b.metrics &&
      a.curricula == b.curricula;
}

struct Stream {
  int index = 0;
  /// The env's slot in a batched policy (see BatchedPolicy).
  int slot = 0;
  std::size_t evalLab = 0;
  std::unique_ptr<Env> env;
  /// The env as a TaskEnv, when the source is a TaskEnv config.
  TaskEnv* task = nullptr;
  std::shared_ptr<ScriptedPolicyFactory const> actingFactory;
  std::shared_ptr<ScriptedPolicyFactory const> teacherFactory;
  std::unique_ptr<ScriptedPolicy> acting;
  std::unique_ptr<ScriptedPolicy> teacher;
  /// The teacher's label for the env's current step, when `labeled`. A decision that a stop drops
  /// keeps it, so that the teacher acts once per decision.
  std::vector<float> label;
  bool labeled = false;
  /// The globals last pushed into the env.
  std::shared_ptr<std::vector<float> const> boundGlobals;
  int64_t preparedOperation = -1;
  int64_t started = 0;
  int64_t episode = -1;
  int startupStream = -1;
  bool reset = true;
  std::unique_ptr<EpisodeRecord> piece;
  int64_t remaining = 0;
  bool leased = false;
  /// Set when the env must be built afresh before its next decision (see
  /// EnvSpec::carriesEpisodeState).
  bool rebuild = false;
  /// Decisions the stream has taken in the current operation.
  int64_t taken = 0;
  /// A decision prepared for the batched policy (labelled, captured and submitted) whose action is
  /// not applied yet, and whether it began the episode: a stop cannot drop that one, since its
  /// reset cannot be undone.
  bool pending = false;
  bool beganEpisode = false;
  /// Whether the teacher drives the current episode end to end (CollectorPolicy::
  /// teacherEpisodeFraction).
  bool teacherEpisode = false;
  /// Held noise state per env slot (cleared only on episode reset or noise-config change).
  std::vector<double> heldNoise;
  int noiseHoldRemaining = 0;
  int noiseHoldMax = 1;
  float noiseHoldZeta = 2.0f;
};

/* Forgets the stream's prepared decision. */
void ClearDecision(Stream& stream) {
  stream.pending = false;
  stream.beganEpisode = false;
}

struct WorkerScratch {
  explicit WorkerScratch(int actions)
      : mean(actions),
        sample(actions),
        scripted(actions),
        action(actions),
        noise(actions),
        noiseDouble(actions) {}
  std::vector<float> inference;
  std::vector<float> mean;
  std::vector<float> sample;
  std::vector<float> scripted;
  std::vector<float> action;
  std::vector<float> noise;
  std::vector<double> noiseDouble;
};

/* A pool member owns a strided slice of the finite episode range. Prefer a stream's resident
 * slice, otherwise take one from the next nonempty member. A stream can switch members once
 * its own slice has no unassigned IDs, so no worker waits for a slow member's in-flight work. */
class EvaluationSchedule {
 public:
  EvaluationSchedule(int64_t first, int64_t count, std::size_t labs)
      : _next(first), _end(first + count), _firstLab(first % labs), _stride(labs) {
    if (labs == 1) {
      return;
    }
    auto const lanes = static_cast<std::size_t>(std::min<uint64_t>(count, labs));
    _nextByLab.reserve(lanes);
    _available.reserve(lanes);
    for (std::size_t offset = 0; offset < lanes; ++offset) {
      _nextByLab.push_back(first + static_cast<int64_t>(offset));
      _available.push_back(offset);
    }
  }

  [[nodiscard]] std::optional<int64_t> Take(std::optional<std::size_t> resident, bool admitting) {
    if (_nextByLab.empty()) {
      return _next < _end ? std::optional{_next++} : std::nullopt;
    }
    if (resident) {
      std::size_t const offset =
          *resident >= _firstLab ? *resident - _firstLab : _stride - (_firstLab - *resident);
      if (offset < _nextByLab.size() && _nextByLab[offset] < _end) {
        return TakeLab(offset);
      }
    }
    if (admitting) {
      while (_firstUnused < _nextByLab.size()) {
        std::size_t const offset = _firstUnused++;
        if (_nextByLab[offset] == _next + static_cast<int64_t>(offset)) {
          return TakeLab(offset);
        }
      }
    }
    // Exhausted resident lanes are removed the next time the fallback reaches them.
    while (!_available.empty()) {
      std::size_t const offset = _available[_fallback];
      if (_nextByLab[offset] == _end) {
        DropFallback();
        continue;
      }
      int64_t const episode = TakeLab(offset);
      if (_nextByLab[offset] == _end) {
        DropFallback();
      } else {
        _fallback = (_fallback + 1) % _available.size();
      }
      return episode;
    }
    return std::nullopt;
  }

 private:
  void DropFallback() {
    _available[_fallback] = _available.back();
    _available.pop_back();
    if (_fallback == _available.size()) {
      _fallback = 0;
    }
  }

  int64_t TakeLab(std::size_t offset) {
    int64_t const episode = _nextByLab[offset];
    _nextByLab[offset] = _stride < static_cast<uint64_t>(_end - episode)
        ? episode + static_cast<int64_t>(_stride)
        : _end;
    return episode;
  }

  int64_t _next;
  int64_t _end;
  std::size_t _firstLab;
  std::size_t _stride;
  std::vector<int64_t> _nextByLab;
  std::vector<std::size_t> _available;
  std::size_t _fallback = 0;
  std::size_t _firstUnused = 0;
};

struct Operation {
  [[nodiscard]] bool Training() const {
    return counts.window >= 0;
  }
  CollectorPolicy policy;
  std::shared_ptr<std::vector<double> const> noiseHoldCdf;
  std::shared_ptr<std::vector<float> const> globals;
  CollectorComplete counts;
  std::optional<EvaluationSchedule> eval;
  int leases = 0;
  /// Streams submitted to the batched policy and not returned yet.
  int parked = 0;
  bool published = false;
  /// Set by StopWindow (under the shared lock); a lease checks it before each decision.
  std::atomic<bool> stopRequested{false};
  /// Decisions per stream after which a lease takes one decision (StartWindow); 0 for none.
  int64_t balanceFrom = 0;
  /// The most decisions a lease of an inline policy takes (CollectorScheduling).
  int leaseDecisions = 1;
};

/// What a worker waiting for a lease does next.
enum class LeaseWait : uint8_t { Stop, Open, Bind, Submit, Lease };

void Count(CollectorComplete& counts, EpisodeRecord const& r) {
  ++counts.segments;
  counts.decisions += r.steps;
  counts.advancedSeconds += r.advancedSeconds;
  if (r.outcome != TaskOutcome::Running) {
    ++counts.episodes;
    ++counts.outcomeCounts[static_cast<std::size_t>(r.outcome)];
  }
}

} // namespace

struct Collector::Impl {
  EnvSource source;
  /// The source of evaluation envs: `source` with the lab file's seed and without a random initial
  /// step (RSL-RL's training desync), so their episodes start at step zero.
  EnvSource evaluationSource;
  LabKinds kinds;
  int threads = 0;
  // The seeds of the training and the evaluation envs (the run seed for an env factory), which
  // key the Collector's own draws too.
  uint64_t trainingSeed = 0;
  uint64_t evaluationSeed = 0;
  mochi::Context* context = nullptr;
  std::vector<std::unique_ptr<Stream>> training;
  std::vector<std::unique_ptr<Stream>> evaluation;
  std::unique_ptr<Env> evaluationPrototype;
  std::vector<std::thread> workers;
  /// The evaluation envs' spec, which the Collector reports.
  EnvSpec spec;
  /// Set once `spec` is: a pool's later envs must have it.
  bool specKnown = false;
  std::vector<TerminationSpec> implicitTerminations;
  std::vector<std::string> appliedDefaults;
  int observationDim = 0;
  int recordDim = 0;
  int criticDim = 0;
  int actionDim = 0;
  int maxSteps = 0;

  // What the workers, the caller and the batched policy's ready callback share. Its lock also
  // guards each stream's `leased`, `started` and `slot`, and the operation's counts,
  // leases, parked streams and evaluation range. While a stream is leased, the lease holder alone
  // owns its `remaining`, `reset`, `rebuild`, `piece`, `episode`, `taken`, `label` and `pending`;
  // while it is parked, nobody touches them; otherwise the lock guards them.
  struct Shared {
    bool contextPublished = false;
    bool launchDone = false;
    int peersExited = 0;
    int peersReady = 0;
    bool startupDone = false;
    bool creatorReady = false;
    bool built = false;
    bool closed = false;
    mochi::Error buildError;
    // OpenStream and the Bind of SetPolicy are worker0-only maintenance, never concurrent with an
    // operation.
    bool opening = false;
    int openingEnvs = 0;
    int64_t streamFirst = 0;
    TrainingEpisodes trainingEpisodes;
    mochi::Error openError;
    std::shared_ptr<BatchedPolicy> binding;
    mochi::Error bindError;
    int64_t windows = 0;
    int64_t operations = 0;
    int64_t trainingHighwater = -1;
    CollectorPolicy policy;
    std::shared_ptr<std::vector<double> const> noiseHoldCdf;
    CollectorScheduling scheduling;
    /// The globals' values in EnvSpec::globalNames order.
    std::shared_ptr<std::vector<float> const> globals;
    std::shared_ptr<Operation> operation;
    std::deque<Stream*> ready;
    /// Workers waiting for a ready stream, the latest last, and whether each one waits; `waking`
    /// counts those woken that have not looked for one yet.
    std::vector<int> idle;
    std::vector<uint8_t> waiting;
    int waking = 0;
    /// Training stream s is slot s and evaluation env i slot trainingSlots + i: trainingSlots is
    /// the most streams opened so far.
    int trainingSlots = 0;
    int evalEnvs = 0;
    /// Each slot's stream while parked, else null.
    std::vector<Stream*> parked;
    /// The batched policies bound so far, with their slot counts.
    std::vector<std::pair<std::shared_ptr<BatchedPolicy>, int>> bound;
    std::deque<std::unique_ptr<CollectorEvent>> events;
  };
  mochi::Guarded<Shared> shared;
  // Every condition variable waits on the shared lock: `wake` for the context, `changed` for
  // startup and maintenance, `data` for events, and each worker's for a ready stream.
  std::condition_variable wake;
  std::condition_variable changed;
  std::condition_variable data;
  std::vector<std::condition_variable> workerWake;
  // Close's shutdown ran: the workers are joined.
  mochi::Guarded<bool> workersJoined{false};
  std::atomic<bool> stop{false};
  std::atomic<int64_t> windowDecisions{0};
  std::atomic<bool> failed{false};

  void Guard(Shared const& g, mochi::Error& error) const {
    MOCHI_ERROR_IF(stop || g.closed, error, "Collector is closed.");
    MOCHI_ERROR_IF(failed, error, "Collector failed; close before creating another engine.");
    MOCHI_ERROR_IF(
        g.operation || g.opening || g.binding,
        error,
        "Collector is Busy until Complete is received.");
  }

  void RuntimeFailure(char const* detail) {
    MOCHI_LOG_ERROR("Collector worker failed: %s", detail);
    shared.Mutate([&](Shared& g) {
      failed = true;
      if (g.operation) {
        if (g.operation->counts.status != CollectorStatus::Failed) {
          g.operation->counts.status = CollectorStatus::Failed;
          g.operation->counts.failure = detail;
        }
      } else if (!g.built) {
        MOCHI_ERROR_SET(g.buildError, "Collector startup failed; see log.");
      } else if (g.opening) {
        MOCHI_ERROR_SET(g.openError, "Collector stream construction failed; see log.");
      } else if (g.binding) {
        MOCHI_ERROR_SET(g.bindError, "Collector policy binding failed; see log.");
      }
      ClearReadyLocked(g, false);
      FinishLocked(g);
      changed.notify_all();
      wake.notify_all();
    });
  }

  bool TaskEnvs() const {
    return !std::holds_alternative<EnvFactory>(source);
  }

  [[nodiscard]] std::size_t EvaluationLabCount() const {
    auto const* pool = std::get_if<LabPool>(&evaluationSource);
    return pool ? pool->labs.size() : 1;
  }

  std::size_t EvaluationLab(int64_t episode) const {
    return static_cast<uint64_t>(episode) % EvaluationLabCount();
  }

  bool AssignEvaluation(Stream& stream, Operation& op, bool admitting = false) const {
    auto const episode =
        op.eval->Take(stream.env ? std::optional{stream.evalLab} : std::nullopt, admitting);
    if (!episode) {
      return false;
    }
    stream.episode = *episode;
    stream.reset = true;
    stream.rebuild = stream.evalLab != EvaluationLab(*episode) ||
        (stream.env && stream.env->Spec().carriesEpisodeState);
    stream.remaining = maxSteps;
    return true;
  }

  /* Builds the stream's env from `from` for `startupEpisode`, its next episode. */
  void BuildEnv(
      Stream& stream,
      EnvSource const& from,
      int64_t startupEpisode,
      mochi::Error& error,
      int startupStream = -1,
      bool allowRandomInitialStep = true) const {
    // Scripted policies bind to one env, so they go with it.
    stream.acting.reset();
    stream.teacher.reset();
    stream.actingFactory.reset();
    stream.teacherFactory.reset();
    stream.labeled = false;
    stream.env.reset();
    bool const evaluating = &from == &evaluationSource;
    auto const labIndex = evaluating
        ? EvaluationLab(startupEpisode)
        : static_cast<std::size_t>(startupStream >= 0 ? startupStream : stream.index);
    stream.env =
        MakeEnv(from, kinds, context, startupEpisode, labIndex, error, allowRandomInitialStep);
    stream.startupStream = startupStream;
    if (evaluating) {
      stream.evalLab = labIndex;
    }
    stream.task = TaskEnvs() ? static_cast<TaskEnv*>(stream.env.get()) : nullptr;
    stream.boundGlobals.reset();
    stream.rebuild = false;
    MOCHI_ERROR_IF(!stream.env, error, "Collector env cannot be built.");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        specKnown && std::holds_alternative<LabPool>(from) && !SameSpec(stream.env->Spec(), spec),
        error,
        "A pool's labs give envs of different specs (features, what they read or their soft "
        "limits, rates, step limits, globals or terms).");
  }

  void Startup() {
    context = mochi::CreateContext(0);
    if (!context) {
      throw std::runtime_error("Mochi context creation returned null.");
    }
    context->EnableFileCache(true);
    shared.Mutate([](Shared& g) { g.contextPublished = true; });
    wake.notify_all();
    mochi::Error error;
    auto stream = std::make_unique<Stream>();
    BuildEnv(*stream, evaluationSource, 0, error);
    if (stream->env) {
      spec = stream->env->Spec();
      specKnown = true;
      if (stream->task != nullptr) {
        implicitTerminations = stream->task->ImplicitTerminations();
        appliedDefaults = stream->task->AppliedDefaults();
        for (TerminationSpec const& t : implicitTerminations) {
          MOCHI_LOG(
              "Collector: %s binds termination %s on %s",
              t.autoBound.c_str(),
              t.name.c_str(),
              t.feature.c_str());
        }
        for (std::string const& applied : appliedDefaults) {
          MOCHI_LOG("Collector: applies the default %s", applied.c_str());
        }
      }
      MOCHI_ERROR_IF(
          spec.maxSteps < 1 || spec.globalDefaults.size() != spec.globalNames.size(),
          error,
          "Collector env spec needs a positive step limit and one default per global.");
      shared.Mutate([this](Shared& g) {
        g.globals = std::make_shared<std::vector<float> const>(spec.globalDefaults);
      });
      observationDim = spec.observation.Dim();
      recordDim = spec.record.Dim();
      criticDim = spec.critic.Dim();
      actionDim = spec.action.Dim();
      maxSteps = spec.maxSteps;
      evaluation.push_back(std::move(stream));
    }
    shared.Mutate([&](Shared& g) {
      if (g.buildError.IsOK()) {
        g.buildError = std::move(error);
      }
      g.startupDone = true;
    });
    changed.notify_all();
  }

  void Open() {
    std::vector<std::unique_ptr<Stream>> old = std::move(training);
    auto const [envs, episodes, first] = shared.Read([](Shared const& g) {
      return std::tuple{g.openingEnvs, g.trainingEpisodes, g.streamFirst};
    });
    for (int index = 0; index < envs && !stop; ++index) {
      auto stream = std::make_unique<Stream>();
      stream->index = index;
      stream->slot = index;
      if (index < static_cast<int>(old.size()) && old[index]->env &&
          !old[index]->env->Spec().carriesEpisodeState) {
        bool const stable = episodes.logicalStreams > 0;
        // A stable env may have been built with desynchronization disabled. Never reuse it for
        // a legacy stream or for a new logical stream's first (potentially desynchronized) IDs.
        if (stable == (old[index]->startupStream >= 0) &&
            (!stable || first >= episodes.logicalStreams)) {
          stream->env = std::move(old[index]->env);
          stream->task = old[index]->task;
          stream->startupStream = old[index]->startupStream;
        }
      }
      training.push_back(std::move(stream));
    }
    // A stopped rebuild may be partial; stop is terminal and Close owns its destruction.
    // Dropped environments are destroyed by the bound creator; new ones are lazy lease work.
    old.clear();
    // More streams move the evaluation slots up, and the batched policy learns the new count.
    std::shared_ptr<BatchedPolicy> rebind;
    int const slots = shared.Mutate([&](Shared& g) {
      g.trainingSlots = std::max(g.trainingSlots, static_cast<int>(training.size()));
      for (std::size_t i = 0; i < evaluation.size(); ++i) {
        evaluation[i]->slot = g.trainingSlots + static_cast<int>(i);
      }
      if (g.policy.batched && BoundSlotsLocked(g, *g.policy.batched) < SlotsLocked(g)) {
        rebind = g.policy.batched;
      }
      return SlotsLocked(g);
    });
    mochi::Error error;
    if (rebind && !stop) {
      BindPolicy(rebind, slots, error);
    }
    shared.Mutate([&](Shared& g) {
      if (g.openError.IsOK()) {
        g.openError = std::move(error);
      }
      g.opening = false;
    });
    changed.notify_all();
  }

  /* SetPolicy's Bind, on worker0. */
  void Bind() {
    auto const [policy, slots] =
        shared.Read([this](Shared const& g) { return std::pair{g.binding, SlotsLocked(g)}; });
    mochi::Error error;
    BindPolicy(policy, slots, error);
    shared.Mutate([&](Shared& g) {
      g.bindError = std::move(error);
      g.binding.reset();
    });
    changed.notify_all();
  }

  /* Binds `policy` for `slots` slots, with the startup env as its prototype, and records it. */
  void BindPolicy(std::shared_ptr<BatchedPolicy> const& policy, int slots, mochi::Error& error) {
    Env const* prototype = evaluation.empty() ? nullptr : evaluation[0]->env.get();
    // A pool's first slot can move to another lab. Keep its binding prototype on lab zero.
    if (EvaluationLabCount() > 1) {
      if (!evaluationPrototype) {
        Stream canonical;
        BuildEnv(canonical, evaluationSource, 0, error);
        MOCHI_ERROR_RETURN(error);
        evaluationPrototype = std::move(canonical.env);
      }
      prototype = evaluationPrototype.get();
    }
    MOCHI_ERROR_IF(prototype == nullptr, error, "Collector has no env to bind its policy to.");
    MOCHI_ERROR_RETURN(error);
    policy->Bind(slots, *prototype, [this](int slot) { Returned(slot); }, error);
    MOCHI_ERROR_RETURN(error);
    shared.Mutate([&](Shared& g) {
      auto const found = std::find_if(
          g.bound.begin(), g.bound.end(), [&](auto const& b) { return b.first == policy; });
      if (found == g.bound.end()) {
        g.bound.emplace_back(policy, slots);
      } else {
        found->second = slots;
      }
      g.parked.resize(std::max(g.parked.size(), static_cast<std::size_t>(slots)), nullptr);
    });
  }

  [[nodiscard]] int EffectiveEvaluationEnvs(int envs) const {
    return envs == 0 ? threads : std::max(envs, 0);
  }

  [[nodiscard]] int SlotsLocked(Shared const& g) const {
    return g.trainingSlots + EffectiveEvaluationEnvs(g.evalEnvs);
  }

  /* The slots `policy` was bound for; 0 if never. */
  static int BoundSlotsLocked(Shared const& g, BatchedPolicy const& policy) {
    for (auto const& [p, slots] : g.bound) {
      if (p.get() == &policy) {
        return slots;
      }
    }
    return 0;
  }

  /* Drains every bound policy and unparks the streams it dropped: Close's last step before the
     envs are destroyed. */
  void DrainPolicies() {
    auto const bound = shared.Read([](Shared const& g) { return g.bound; });
    for (auto const& [policy, slots] : bound) {
      policy->Drain();
    }
    shared.Mutate([&](Shared& g) {
      for (Stream*& stream : g.parked) {
        if (stream != nullptr) {
          ClearDecision(*stream);
          stream = nullptr;
          --g.operation->parked;
        }
      }
      FinishLocked(g);
    });
  }

  /* Whether `stream`'s prepared decision is dropped: always on Close or failure, on a stop unless
     it began an episode (its reset cannot be undone). */
  [[nodiscard]] bool DropsDecision(Stream const& stream, Operation const& op) const {
    return stop || failed || (op.stopRequested && !stream.beganEpisode);
  }

  /* The batched policy's ready callback: slot's action is written. */
  void Returned(int slot) {
    int awoken = -1;
    shared.Mutate([&](Shared& g) {
      Stream* const stream =
          slot >= 0 && slot < static_cast<int>(g.parked.size()) ? g.parked[slot] : nullptr;
      if (stream == nullptr) {
        MOCHI_LOG_ERROR(
            "Collector: the batched policy returned slot %d, which is not parked", slot);
        return;
      }
      g.parked[slot] = nullptr;
      Operation& op = *g.operation;
      --op.parked;
      if (DropsDecision(*stream, op)) {
        // FinishLocked ends the stream's piece.
        ClearDecision(*stream);
        FinishLocked(g);
        return;
      }
      g.ready.push_back(stream);
      // Woken workers wake more (see Run): the policy's thread wakes one at most, so that
      // returning a batch costs it little.
      if (g.waking == 0) {
        awoken = WakeLocked(g);
      }
    });
    Wake(awoken);
  }

  /* Empties the ready queue, dropping the prepared decisions it holds; with `keepResets`, keeps
     the streams whose pending decision began an episode, which a stop cannot drop. */
  static void ClearReadyLocked(Shared& g, bool keepResets) {
    std::erase_if(g.ready, [keepResets](Stream* stream) {
      if (keepResets && stream->pending && stream->beganEpisode) {
        return false;
      }
      ClearDecision(*stream);
      return true;
    });
  }

  /* Takes the latest waiting worker to wake; -1 when none waits. */
  static int WakeLocked(Shared& g) {
    if (g.idle.empty()) {
      return -1;
    }
    int const worker = g.idle.back();
    g.idle.pop_back();
    g.waiting[worker] = 0;
    ++g.waking;
    return worker;
  }

  void WakeAllLocked(Shared& g) {
    while (!g.idle.empty()) {
      workerWake[WakeLocked(g)].notify_one();
    }
  }

  void Wake(int worker) {
    if (worker >= 0) {
      workerWake[worker].notify_one();
    }
  }

  void Run(int worker) noexcept {
    bool bound = false;
    bool arrived = false;
    Stream* lease = nullptr;
    try {
      if (worker == 0) {
        Startup();
      } else {
        bool const published =
            shared.MutateWithLock([this](std::unique_lock<std::mutex>& lock, Shared& g) {
              wake.wait(lock, [this, &g] { return g.contextPublished || stop || failed; });
              return g.contextPublished;
            });
        if (published) {
          bound = true;
          context->BindThisThread();
        }
      }
      shared.MutateWithLock([this](std::unique_lock<std::mutex>& lock, Shared& g) {
        changed.wait(lock, [&g] { return g.startupDone; });
      });
      WorkerScratch scratch{actionDim};
      shared.Mutate([&](Shared& g) {
        if (worker == 0) {
          g.creatorReady = true;
        } else {
          ++g.peersReady;
          arrived = true;
        }
      });
      changed.notify_all();
      std::shared_ptr<Operation> op;
      for (;;) {
        // One lock both ends the last lease and takes the next. A prepared decision is submitted
        // once the lock is released, before the worker waits.
        bool const ended = lease != nullptr && lease->env && lease->env->Done();
        std::shared_ptr<BatchedPolicy> submit;
        int submitSlot = -1;
        std::array<int, 2> awoken{-1, -1};
        LeaseWait const next =
            shared.MutateWithLock([&](std::unique_lock<std::mutex>& lock, Shared& g) {
              if (lease != nullptr) {
                if (ReleaseLocked(g, *lease, *op, ended)) {
                  submit = op->policy.batched;
                  submitSlot = lease->slot;
                }
                lease = nullptr;
              }
              for (;;) {
                if (stop) {
                  return LeaseWait::Stop;
                }
                if (worker == 0 && g.opening) {
                  return LeaseWait::Open;
                }
                if (worker == 0 && g.binding) {
                  return LeaseWait::Bind;
                }
                if (!failed && !g.ready.empty()) {
                  lease = g.ready.front();
                  g.ready.pop_front();
                  MOCHI_ASSERT_VERBOSE(!lease->leased, "A stream has two leases");
                  lease->leased = true;
                  op = g.operation;
                  ++op->leases;
                  // While more streams are ready than workers are waking, each worker that takes
                  // one wakes up to two more, so that many ready streams wake many workers fast.
                  for (int& other : awoken) {
                    if (static_cast<int>(g.ready.size()) > g.waking && !g.idle.empty()) {
                      other = WakeLocked(g);
                    }
                  }
                  return LeaseWait::Lease;
                }
                if (submit) {
                  return LeaseWait::Submit;
                }
                g.waiting[worker] = 1;
                g.idle.push_back(worker);
                workerWake[worker].wait(lock, [this, worker, &g] {
                  return !g.waiting[worker] || stop || (worker == 0 && (g.opening || g.binding));
                });
                if (g.waiting[worker]) {
                  g.idle.erase(std::find(g.idle.begin(), g.idle.end(), worker));
                  g.waiting[worker] = 0;
                } else {
                  --g.waking;
                }
              }
            });
        Wake(awoken[0]);
        Wake(awoken[1]);
        if (submit) {
          submit->Submit(submitSlot);
        }
        if (next == LeaseWait::Stop) {
          break;
        }
        if (next == LeaseWait::Open) {
          Open();
          continue;
        }
        if (next == LeaseWait::Bind) {
          Bind();
          continue;
        }
        if (next == LeaseWait::Submit) {
          continue;
        }
        if (op->policy.batched) {
          BatchedLease(*lease, *op, scratch);
          continue;
        }
        SUPERDEX_PROFILER_SCOPE_ARG("lab/lease", lease->taken); // arg: decisions before it
        for (int k = 0; k < op->leaseDecisions; ++k) {
          // A lease stops at the window's balance point; past it, a lease is one decision.
          if (k > 0 && op->balanceFrom > 0 && lease->taken >= op->balanceFrom) {
            break;
          }
          if (op->stopRequested) {
            break;
          }
          Decision(*lease, *op, scratch);
          if (stop || failed || lease->env->Done() || lease->remaining == 0) {
            break;
          }
        }
      }
    } catch (std::exception const& e) {
      RuntimeFailure(e.what());
      if (lease) {
        DropLease(*lease);
      }
    } catch (...) {
      RuntimeFailure("Unknown worker exception.");
      if (lease) {
        DropLease(*lease);
      }
    }
    if (worker != 0) {
      if (bound) {
        context->UnbindThisThread();
      }
      shared.Mutate([&](Shared& g) {
        if (!arrived) {
          ++g.peersReady;
        }
        ++g.peersExited;
      });
      changed.notify_all();
      return;
    }
    shared.MutateWithLock([this](std::unique_lock<std::mutex>& lock, Shared& g) {
      g.startupDone = true;
      g.creatorReady = true;
      changed.notify_all();
      changed.wait(lock, [this, &g] {
        return g.launchDone && g.peersExited == static_cast<int>(workers.size()) - 1;
      });
    });
    // The batched policies stop calling back before the envs go.
    DrainPolicies();
    // Creator remains bound until every context-dependent object has been destroyed.
    training.clear();
    evaluation.clear();
    evaluationPrototype.reset();
    if (context) {
      mochi::DestroyContext(context);
      context = nullptr;
    }
    gLiveEngine.store(false);
  }

  /* Returns a failed worker's lease, if it still holds it. */
  void DropLease(Stream& lease) {
    shared.Mutate([&](Shared& g) {
      if (lease.leased) {
        lease.leased = false;
        ClearDecision(lease);
        --g.operation->leases;
      }
      FinishLocked(g);
    });
  }

  /* The next episode of training stream `stream`: s allocates first+s, first+s+envs, ... . */
  int64_t NextTrainingEpisode(Shared const& g, Stream const& stream) const {
    auto const stride = static_cast<int64_t>(training.size());
    int64_t const capacity =
        (std::numeric_limits<int64_t>::max() - g.streamFirst) / g.trainingEpisodes.stride;
    if (stream.started > (capacity - stream.index) / stride) {
      throw std::overflow_error("Training episode ID overflow.");
    }
    return g.streamFirst + (stream.index + stream.started * stride) * g.trainingEpisodes.stride;
  }

  [[nodiscard]] uint64_t DrawSeed(Operation const& op, Stream const& stream) const {
    if (op.Training()) {
      return trainingSeed;
    }
    if (auto const* pool = std::get_if<LabPool>(&evaluationSource)) {
      return pool->labs[stream.evalLab].seed;
    }
    return evaluationSeed;
  }

  void Reset(Stream& stream, Operation const& op) {
    SUPERDEX_PROFILER_SCOPE("lab/reset");
    mochi::Error error;
    if (op.Training()) {
      shared.Mutate([&](Shared& g) {
        stream.episode = NextTrainingEpisode(g, stream);
        ++stream.started;
        g.trainingHighwater = std::max(g.trainingHighwater, stream.episode);
      });
    }
    stream.env->Reset(stream.episode, error);
    Require(error);
    stream.reset = false;
  }

  void State(EpisodeRecord& piece, Env const& env) const {
    std::size_t const obsAt = piece.observation.size();
    std::size_t const recAt = piece.record.size();
    std::size_t const criticAt = piece.critic.size();
    piece.observation.resize(obsAt + observationDim);
    piece.record.resize(recAt + recordDim);
    piece.critic.resize(criticAt + criticDim);
    mochi::Error error;
    float* const observation = observationDim > 0 ? piece.observation.data() + obsAt : nullptr;
    float* const record = recordDim > 0 ? piece.record.data() + recAt : nullptr;
    float* const critic = criticDim > 0 ? piece.critic.data() + criticAt : nullptr;
    env.WriteObservation({observation, static_cast<std::size_t>(observationDim)}, error);
    env.WriteRecord({record, static_cast<std::size_t>(recordDim)}, error);
    env.WriteCritic({critic, static_cast<std::size_t>(criticDim)}, error);
    Require(error);
    bool const valid = Finite(std::span<float const>{piece.observation}.subspan(obsAt)) &&
        Finite(std::span<float const>{piece.record}.subspan(recAt)) &&
        Finite(std::span<float const>{piece.critic}.subspan(criticAt));
    piece.stateValid.push_back(valid ? 1 : 0);
  }

  /* The piece's newest observation row. */
  [[nodiscard]] std::span<float const> LastObservation(EpisodeRecord const& piece) const {
    return {
        piece.observation.data() + piece.observation.size() - observationDim,
        static_cast<std::size_t>(observationDim)};
  }

  /* Draws or reuses per-env noise. With noiseHoldMax == 1, matches baseline i.i.d. draws. */
  [[nodiscard]] std::span<double const>
  DrawNoise(Stream& stream, Operation const& op, WorkerScratch& scratch, int64_t step) const {
    if (op.policy.noiseHoldMax <= 1) {
      uint64_t rng = robotics::Derive(
          EpisodeSeed(DrawSeed(op, stream), stream.episode),
          kNoiseKey,
          static_cast<uint64_t>(step));
      for (double& n : scratch.noiseDouble) {
        n = robotics::Normal(rng);
      }
      return scratch.noiseDouble;
    }
    if (stream.noiseHoldRemaining <= 0 || static_cast<int>(stream.heldNoise.size()) != actionDim) {
      stream.heldNoise.resize(static_cast<std::size_t>(actionDim));
      uint64_t rng = robotics::Derive(
          EpisodeSeed(DrawSeed(op, stream), stream.episode),
          kNoiseKey,
          static_cast<uint64_t>(step));
      for (double& n : stream.heldNoise) {
        n = robotics::Normal(rng);
      }
      uint64_t holdRng = robotics::Derive(
          EpisodeSeed(DrawSeed(op, stream), stream.episode),
          kNoiseHoldKey,
          static_cast<uint64_t>(step));
      double const u = robotics::Uniform(holdRng, 0.0, 1.0);
      int hold = 1;
      if (op.noiseHoldCdf && !op.noiseHoldCdf->empty()) {
        auto const& cdf = *op.noiseHoldCdf;
        auto const it = std::upper_bound(cdf.begin(), cdf.end(), u);
        hold = std::min(static_cast<int>(it - cdf.begin()) + 1, op.policy.noiseHoldMax);
      }
      stream.noiseHoldRemaining = hold;
    }
    --stream.noiseHoldRemaining;
    return stream.heldNoise;
  }

  /* Appends the decision's reward terms, reward and metrics, and the contributions so far. */
  void CaptureTerms(EpisodeRecord& piece, Env const& env) const {
    std::size_t const rewards = spec.rewards.size();
    std::size_t const metrics = spec.metrics.size();
    std::size_t const rewardAt = piece.rewardTerms.size();
    std::size_t const metricAt = piece.metrics.size();
    piece.rewardTerms.resize(rewardAt + rewards);
    piece.metrics.resize(metricAt + metrics);
    mochi::Error error;
    env.WriteTerms(
        {rewards > 0 ? piece.rewardTerms.data() + rewardAt : nullptr, rewards},
        {metrics > 0 ? piece.metrics.data() + metricAt : nullptr, metrics},
        {piece.curriculum.empty() ? nullptr : piece.curriculum.data(), piece.curriculum.size()},
        error);
    Require(error);
    double total = 0.0;
    for (std::size_t k = 0; k < rewards; ++k) {
      total += piece.rewardTerms[rewardAt + k];
    }
    piece.reward.push_back(static_cast<float>(total));
  }

  void BeginPiece(Stream& stream, Operation const& op) const {
    auto piece = std::make_unique<EpisodeRecord>();
    piece->episode = stream.episode;
    piece->operation = op.counts.operation;
    piece->window = op.counts.window;
    piece->policyVersion = op.policy.version;
    piece->slot = stream.slot;
    piece->t0 = stream.env->Result().steps;
    int64_t const decisions = std::min<int64_t>(stream.remaining, maxSteps - piece->t0);
    auto const rows = static_cast<std::size_t>(decisions + 1);
    piece->observation.reserve(rows * observationDim);
    piece->record.reserve(rows * recordDim);
    piece->critic.reserve(rows * criticDim);
    piece->action.reserve(static_cast<std::size_t>(decisions) * actionDim);
    piece->driver.reserve(static_cast<std::size_t>(decisions));
    piece->actionValid.reserve(static_cast<std::size_t>(decisions));
    piece->transitionValid.reserve(static_cast<std::size_t>(decisions));
    piece->advanceSeconds.reserve(static_cast<std::size_t>(decisions));
    piece->stateValid.reserve(rows);
    piece->reward.reserve(static_cast<std::size_t>(decisions));
    piece->rewardTerms.reserve(static_cast<std::size_t>(decisions) * spec.rewards.size());
    piece->metrics.reserve(static_cast<std::size_t>(decisions) * spec.metrics.size());
    piece->curriculum.assign(spec.curricula.size(), 0.0f);
    if (op.policy.mlp || op.policy.batched) {
      piece->policyMean.reserve(static_cast<std::size_t>(decisions) * actionDim);
    }
    if (op.policy.teacher) {
      piece->expert.reserve(static_cast<std::size_t>(decisions) * actionDim);
    }
    State(*piece, *stream.env);
    stream.piece = std::move(piece);
  }

  static void PreparePolicies(Stream& stream, Operation const& op, bool episodeReset) {
    if (!episodeReset && stream.preparedOperation == op.counts.operation) {
      return;
    }
    mochi::Error error;
    // Returns whether the instance was bound or reset afresh.
    auto prepare = [&](std::shared_ptr<ScriptedPolicyFactory const> const& requested,
                       std::shared_ptr<ScriptedPolicyFactory const>& bound,
                       std::unique_ptr<ScriptedPolicy>& instance) {
      bool const needsBind = requested != bound;
      if (needsBind) {
        MOCHI_ASSERT_VERBOSE(
            !requested || stream.task != nullptr, "Scripted policies bind to TaskEnvs alone");
        auto boundPolicy = requested ? requested->Bind(*stream.task, error) : nullptr;
        MOCHI_ERROR_IF(
            requested && !boundPolicy, error, "Scripted policy did not bind an instance.");
        Require(error);
        instance = std::move(boundPolicy);
        bound = requested;
      }
      if (instance && (episodeReset || needsBind)) {
        instance->Reset(*stream.task, error);
        Require(error);
      }
      return episodeReset || needsBind;
    };
    prepare(op.policy.scripted, stream.actingFactory, stream.acting);
    if (prepare(op.policy.teacher, stream.teacherFactory, stream.teacher)) {
      stream.labeled = false;
    }
    stream.preparedOperation = op.counts.operation;
  }

  /* Readies the stream for its next decision: builds its env when due, sets the window's globals,
     resets the env when due, prepares its scripted policies and begins its piece. False when the
     Collector stops meanwhile. */
  bool Begin(Stream& stream, Operation const& op) {
    bool const isTraining = op.Training();
    int64_t startupEpisode = stream.episode;
    int startupStream = -1;
    bool allowRandomInitialStep = true;
    if (isTraining && stream.reset) {
      auto const [episode, logicalStreams] = shared.Read([&](Shared const& g) {
        return std::pair{NextTrainingEpisode(g, stream), g.trainingEpisodes.logicalStreams};
      });
      startupEpisode = episode;
      if (logicalStreams > 0) {
        startupStream = static_cast<int>(episode % logicalStreams);
        auto const* lab = LabAt(source, startupStream);
        bool const replay = lab != nullptr && lab->drValues;
        // Sampled startup follows the logical stream; recorded startup follows the episode ID.
        startupEpisode = replay ? episode : startupStream;
        allowRandomInitialStep = episode < logicalStreams;
        if (stream.env) {
          bool const carriesState = stream.env->Spec().carriesEpisodeState;
          bool const changedLab = std::holds_alternative<LabPool>(source) &&
              (stream.startupStream < 0 || LabAt(source, stream.startupStream) != lab);
          bool const needsStartupEnv = carriesState
              ? replay || stream.startupStream != startupStream
              : changedLab || (lab && lab->randomInitialStep && allowRandomInitialStep);
          stream.rebuild = stream.rebuild || needsStartupEnv;
        }
      }
    }
    if (!stream.env || stream.rebuild) {
      mochi::Error error;
      BuildEnv(
          stream,
          isTraining ? source : evaluationSource,
          startupEpisode,
          error,
          startupStream,
          allowRandomInitialStep);
      if (!error.IsOK()) {
        throw std::runtime_error(error.GetDescription());
      }
    }
    if (stop || failed) {
      return false;
    }
    if (op.Training() && stream.boundGlobals != op.globals) {
      // A window's globals apply at each stream's first decision, before any reset it starts.
      mochi::Error error;
      stream.env->SetGlobals(*op.globals, error);
      Require(error);
      stream.boundGlobals = op.globals;
    }
    bool const episodeReset = stream.reset;
    if (episodeReset) {
      Reset(stream, op);
      stream.heldNoise.clear();
      stream.noiseHoldRemaining = 0;
      stream.noiseHoldMax = op.policy.noiseHoldMax;
      stream.noiseHoldZeta = op.policy.noiseHoldZeta;
      double const share = op.policy.teacherEpisodeFraction;
      uint64_t rng = robotics::Derive(
          EpisodeSeed(DrawSeed(op, stream), stream.episode), kTeacherEpisodeKey, uint64_t{0});
      stream.teacherEpisode =
          op.Training() && share > 0.0 && robotics::Uniform(rng, 0.0, 1.0) < share;
    } else if (
        stream.noiseHoldMax != op.policy.noiseHoldMax ||
        stream.noiseHoldZeta != op.policy.noiseHoldZeta) {
      stream.heldNoise.clear();
      stream.noiseHoldRemaining = 0;
      stream.noiseHoldMax = op.policy.noiseHoldMax;
      stream.noiseHoldZeta = op.policy.noiseHoldZeta;
    }
    PreparePolicies(stream, op, episodeReset);
    if (!stream.piece) {
      BeginPiece(stream, op);
    }
    if (stream.env->Done()) {
      throw std::runtime_error("Reset ended an episode without an admitted decision.");
    }
    return true;
  }

  /* The teacher's label for the env's current step, unless a dropped decision left it. */
  void Label(Stream& stream) const {
    if (!stream.teacher || stream.labeled) {
      return;
    }
    stream.label.resize(actionDim);
    mochi::Error error;
    stream.teacher->Act(*stream.task, {stream.label.data(), stream.label.size()}, error);
    Require(error);
    stream.labeled = true;
  }

  /* One decision of an inline policy. */
  void Decision(Stream& stream, Operation const& op, WorkerScratch& scratch) {
    if (!Begin(stream, op)) {
      return;
    }
    Label(stream);
    EpisodeRecord& r = *stream.piece;
    CollectorPolicy const& driving = op.policy;
    std::span<float const> const obs = LastObservation(r);
    mochi::Error error;
    if (stream.acting) {
      stream.acting->Act(*stream.task, {scratch.scripted.data(), scratch.scripted.size()}, error);
      Require(error);
    }
    if (driving.mlp) {
      if (driving.sample) {
        std::span<double const> const drawn =
            DrawNoise(stream, op, scratch, stream.env->Result().steps);
        for (int i = 0; i < actionDim; ++i) {
          scratch.noise[i] = static_cast<float>(drawn[i]);
        }
        driving.mlp->Sample(
            {obs.data(), obs.size()},
            {scratch.noise.data(), scratch.noise.size()},
            {scratch.mean.data(), scratch.mean.size()},
            {scratch.sample.data(), scratch.sample.size()},
            scratch.inference,
            error);
      } else {
        driving.mlp->Infer(
            {obs.data(), obs.size()},
            {scratch.mean.data(), scratch.mean.size()},
            scratch.inference,
            error);
      }
      Require(error);
      r.policyMean.insert(r.policyMean.end(), scratch.mean.begin(), scratch.mean.end());
    }
    Driver const driver = stream.acting ? Driver::Scripted
        : driving.mlp                   ? Driver::Policy
                                        : Driver::Expert;
    std::vector<float> const& acted = driver == Driver::Scripted ? scratch.scripted
        : driving.sample                                         ? scratch.sample
                                                                 : scratch.mean;
    Advance(stream, op, scratch, driver, acted);
  }

  /* A batched policy's lease: applies the returned action of decision t, then prepares decision
     t+1 unless the stream ends here; the release submits it. */
  void BatchedLease(Stream& stream, Operation const& op, WorkerScratch& scratch) {
    SUPERDEX_PROFILER_SCOPE_ARG("lab/lease", stream.taken); // arg: decisions before it
    if (stream.pending) {
      if (DropsDecision(stream, op)) {
        // Its label stays for the stream's next decision.
        ClearDecision(stream);
        return;
      }
      Finish(stream, op, scratch);
    }
    bool const ended = stream.env && stream.env->Done() && !stream.reset;
    if (stop || failed || op.stopRequested || stream.remaining == 0 || ended) {
      return;
    }
    bool const began = stream.reset;
    if (!Begin(stream, op)) {
      return;
    }
    Label(stream);
    mochi::Error error;
    op.policy.batched->Capture(stream.slot, *stream.env, LastObservation(*stream.piece), error);
    Require(error);
    stream.pending = true;
    stream.beganEpisode = began;
  }

  /* Applies the batched policy's action to the stream's pending decision. */
  void Finish(Stream& stream, Operation const& op, WorkerScratch& scratch) {
    std::span<float const> const mean = op.policy.batched->Action(stream.slot);
    if (mean.size() != static_cast<std::size_t>(actionDim)) {
      throw std::runtime_error("The batched policy returned an action of another size.");
    }
    std::span<float const> const policyStd = op.policy.batched->ActionStd(stream.slot);
    if (!policyStd.empty() && policyStd.size() != static_cast<std::size_t>(actionDim)) {
      throw std::runtime_error("The batched policy returned action_std of another size.");
    }
    std::span<float const> const memPrev = op.policy.batched->MemoryPrev(stream.slot);
    std::span<float const> const memNext = op.policy.batched->MemoryNext(stream.slot);
    if (memPrev.size() != memNext.size()) {
      throw std::runtime_error(
          "The batched policy returned mismatched memory_prev and memory_next sizes.");
    }
    std::optional<int64_t> const paramGen = op.policy.batched->ParameterGeneration(stream.slot);
    EpisodeRecord& r = *stream.piece;
    if (paramGen.has_value()) {
      if (r.steps > 0 && r.parameterGeneration.empty()) {
        throw std::runtime_error(
            "The batched policy started emitting parameter_generation mid-piece.");
      }
    } else if (!r.parameterGeneration.empty()) {
      throw std::runtime_error(
          "The batched policy stopped emitting parameter_generation mid-piece.");
    }
    if (!memPrev.empty()) {
      if (!Finite(memPrev) || !Finite(memNext)) {
        throw std::runtime_error("The batched policy returned non-finite memory.");
      }
      int const dim = static_cast<int>(memPrev.size());
      if (r.steps == 0) {
        r.memoryDim = dim;
      } else if (r.memoryDim != dim) {
        throw std::runtime_error("The batched policy changed memory width mid-piece.");
      }
      r.memoryPrev.insert(r.memoryPrev.end(), memPrev.begin(), memPrev.end());
      r.memoryNext.insert(r.memoryNext.end(), memNext.begin(), memNext.end());
    } else if (r.memoryDim > 0) {
      throw std::runtime_error("The batched policy stopped emitting memory mid-piece.");
    }
    ClearDecision(stream);
    if (paramGen.has_value()) {
      r.parameterGeneration.push_back(*paramGen);
    }
    r.policyMean.insert(r.policyMean.end(), mean.begin(), mean.end());
    Advance(stream, op, scratch, Driver::Policy, mean, policyStd);
  }

  /* Takes the stream's decision: `proposed` drives with `acted` unless the mixing draw picks the
     teacher; then the action noise, the step, its terms and the next state. */
  void Advance(
      Stream& stream,
      Operation const& op,
      WorkerScratch& scratch,
      Driver proposed,
      std::span<float const> acted,
      std::span<float const> policyActionStd = {}) {
    Env& env = *stream.env;
    EpisodeRecord& r = *stream.piece;
    CollectorPolicy const& driving = op.policy;
    int64_t const step = env.Result().steps;
    if (stream.teacher) {
      r.expert.insert(r.expert.end(), stream.label.begin(), stream.label.end());
    }
    stream.labeled = false;
    Driver driver = proposed;
    bool const teacherEpisode =
        stream.teacherEpisode && op.Training() && driving.teacherEpisodeFraction > 0.0;
    if (teacherEpisode) {
      driver = Driver::Expert;
    } else if (driver != Driver::Expert) {
      uint64_t rng = robotics::Derive(
          EpisodeSeed(DrawSeed(op, stream), stream.episode),
          kDriverKey,
          static_cast<uint64_t>(step));
      if (driving.expertFraction > 0.0 &&
          robotics::Uniform(rng, 0.0, 1.0) < driving.expertFraction) {
        driver = Driver::Expert;
      }
    }
    if (driver == Driver::Expert) {
      MOCHI_ASSERT_VERBOSE(
          stream.teacher != nullptr, "Expert driver requires an explicit bound teacher");
    }
    std::span<float const> action =
        driver == Driver::Expert ? std::span<float const>{stream.label} : acted;
    bool const batchedSample =
        driving.sample && driving.batched != nullptr && driver == Driver::Policy;
    std::span<float const> activeStd = driving.actionStd;
    if (batchedSample && !teacherEpisode) {
      if (policyActionStd.empty()) {
        throw std::runtime_error(
            "Collector sample=true with a batched policy requires per-step action_std.");
      }
      if (!std::all_of(policyActionStd.begin(), policyActionStd.end(), [](float x) {
            return std::isfinite(x) && x >= 0.0f;
          })) {
        throw std::runtime_error(
            "The batched policy returned non-finite or negative per-step action_std.");
      }
      activeStd = policyActionStd;
    }
    if (!activeStd.empty() && !teacherEpisode) {
      scratch.action.assign(action.begin(), action.end());
      std::span<double const> const drawn = DrawNoise(stream, op, scratch, step);
      bool const beforeTanh = !driving.tanhScale.empty() && driver == Driver::Policy;
      bool const hasTanhOffset = !driving.tanhOffset.empty();
      for (int i = 0; i < actionDim; ++i) {
        double const noise = activeStd[i] * drawn[i];
        if (beforeTanh) {
          double const scale = driving.tanhScale[i];
          if (hasTanhOffset) {
            double const offset = driving.tanhOffset[i];
            double const unit =
                std::clamp((scratch.action[i] - offset) / scale, -kMaxTanh, kMaxTanh);
            scratch.action[i] =
                static_cast<float>(scale * std::tanh(std::atanh(unit) + noise) + offset);
          } else {
            double const unit = std::clamp(scratch.action[i] / scale, -kMaxTanh, kMaxTanh);
            scratch.action[i] = static_cast<float>(scale * std::tanh(std::atanh(unit) + noise));
          }
        } else {
          scratch.action[i] += static_cast<float>(noise);
        }
      }
      action = scratch.action;
    }
    double const before = env.Result().advancedSeconds;
    mochi::Error error;
    env.Step({action.data(), action.size()}, error);
    Require(error);
    StepAppliedAction const applied = env.LastAppliedAction();
    std::span<float const> appliedAction = action;
    Driver actualDriver = driver;
    if (applied.replayed && applied.action.empty()) {
      throw std::runtime_error("The env reported a replayed step without an applied action.");
    }
    if (!applied.action.empty()) {
      if (applied.action.size() != static_cast<std::size_t>(actionDim)) {
        throw std::runtime_error("The env reported an applied action of another size.");
      }
      appliedAction = {applied.action.data(), applied.action.size()};
    }
    if (applied.replayed) {
      actualDriver = Driver::Replay;
    }
    bool const actionValid = Finite(appliedAction);
    r.action.insert(r.action.end(), appliedAction.begin(), appliedAction.end());
    r.driver.push_back(actualDriver);
    r.actionValid.push_back(actionValid ? 1 : 0);
    CaptureTerms(r, env);
    double const after = env.Result().advancedSeconds;
    double const advanced = after - before;
    if (!std::isfinite(before) || !std::isfinite(after) || after < before ||
        env.Result().steps != step + 1 || (!actionValid && advanced != 0.0)) {
      throw std::runtime_error("Invalid control-decision clock or count.");
    }
    r.advanceSeconds.push_back(advanced);
    r.advancedSeconds += advanced;
    ++r.steps;
    --stream.remaining;
    ++stream.taken;
    windowDecisions.fetch_add(1, std::memory_order_relaxed);
    State(r, env);
    r.transitionValid.push_back(
        actionValid && r.stateValid[r.steps - 1] && r.stateValid[r.steps] &&
                env.Result().outcome != TaskOutcome::NonFinite
            ? 1
            : 0);
    if (stream.remaining == 0 && env.Result().outcome == TaskOutcome::Running && !op.Training()) {
      throw std::runtime_error(
          "Evaluation exhausted its finite decision allowance without an outcome.");
    }
    r.outcome = env.Result().outcome;
    if (r.outcome != TaskOutcome::Running) {
      r.failure = env.Result().failure;
      r.nonFinite = env.Result().nonFinite;
      r.solver = env.Result().solver;
      r.reset = env.Result().reset;
    }
  }

  bool RecordFits(EpisodeRecord const& r) const {
    if (r.steps < 0 || r.t0 < 0 || r.steps > maxSteps || r.t0 > maxSteps - r.steps) {
      return false;
    }
    auto const steps = static_cast<std::size_t>(r.steps);
    std::size_t const actions = steps * static_cast<std::size_t>(actionDim);
    return r.observation.size() == (steps + 1) * static_cast<std::size_t>(observationDim) &&
        r.record.size() == (steps + 1) * static_cast<std::size_t>(recordDim) &&
        r.critic.size() == (steps + 1) * static_cast<std::size_t>(criticDim) &&
        r.action.size() == actions && (r.policyMean.empty() || r.policyMean.size() == actions) &&
        (r.expert.empty() || r.expert.size() == actions) && r.driver.size() == steps &&
        r.actionValid.size() == steps && r.transitionValid.size() == steps &&
        r.stateValid.size() == steps + 1 && r.advanceSeconds.size() == steps &&
        r.reward.size() == steps && r.rewardTerms.size() == steps * spec.rewards.size() &&
        r.metrics.size() == steps * spec.metrics.size() &&
        r.curriculum.size() == spec.curricula.size() && r.memoryDim >= 0 &&
        r.memoryPrev.size() == steps * static_cast<std::size_t>(r.memoryDim) &&
        r.memoryNext.size() == steps * static_cast<std::size_t>(r.memoryDim) &&
        (r.parameterGeneration.empty() || r.parameterGeneration.size() == steps);
  }

  void EmitLocked(Shared& g, Stream& stream) {
    if (!stream.piece) {
      return;
    }
    // A piece whose first decision was dropped (a stop or Close while it was prepared) ends
    // without one; the stream begins it again.
    if (stream.piece->steps == 0) {
      stream.piece.reset();
      return;
    }
    if (!RecordFits(*stream.piece)) {
      failed = true;
      if (g.operation->counts.status != CollectorStatus::Failed) {
        g.operation->counts.status = CollectorStatus::Failed;
        g.operation->counts.failure = "Incomplete collector record was discarded.";
      }
      stream.piece.reset();
      ClearReadyLocked(g, false);
      return;
    }
    auto event = std::make_unique<CollectorEvent>();
    event->record = std::move(stream.piece);
    g.events.push_back(std::move(event));
    Count(g.operation->counts, *g.events.back()->record);
    data.notify_all();
  }

  void FinishLocked(Shared& g) {
    if (!g.operation || g.operation->published || !g.ready.empty() || g.operation->leases != 0 ||
        g.operation->parked != 0) {
      return;
    }
    Operation& op = *g.operation;
    if (stop && op.counts.status != CollectorStatus::Failed) {
      op.counts.status = CollectorStatus::Cancelled;
      op.counts.failure = "Collector closed before the operation completed.";
    }
    // Every piece ends before Complete: here those of a stopped, cancelled or failed operation.
    for (auto& stream : op.Training() ? training : evaluation) {
      EmitLocked(g, *stream);
    }
    if (op.stopRequested) {
      op.counts.admittedDecisions = op.counts.decisions;
    }
    if (op.counts.status == CollectorStatus::Complete &&
        (op.Training() ? op.counts.decisions != op.counts.admittedDecisions
                       : op.counts.episodes != op.counts.admittedEpisodes)) {
      failed = true;
      op.counts.status = CollectorStatus::Failed;
      op.counts.failure = "Collector delivered other than it admitted.";
    }
    op.counts.allocatedTrainingEpisodeHighwater = g.trainingHighwater;
    auto event = std::make_unique<CollectorEvent>();
    event->complete = op.counts;
    g.events.push_back(std::move(event));
    op.published = true;
    data.notify_all();
  }

  /* Ends `stream`'s lease. Returns whether to submit its prepared decision, which parks it. */
  bool ReleaseLocked(Shared& g, Stream& stream, Operation& op, bool ended) {
    stream.leased = false;
    --op.leases;
    if (stream.pending) {
      if (!DropsDecision(stream, op)) {
        g.parked[stream.slot] = &stream;
        ++op.parked;
        return true;
      }
      ClearDecision(stream);
    }
    if (op.stopRequested) {
      stream.remaining = 0;
    }
    // A lease a stop ended before its first decision keeps its pending reset.
    stream.reset = stream.reset || ended;
    if (ended || stream.remaining == 0 || stop || failed) {
      EmitLocked(g, stream);
    }
    if (!stop && !failed) {
      bool const ready =
          !op.Training() && ended ? AssignEvaluation(stream, op) : stream.remaining > 0;
      if (ready) {
        g.ready.push_back(&stream);
      }
    }
    if (stop || failed) {
      ClearReadyLocked(g, false);
    }
    FinishLocked(g);
    return false;
  }

  int64_t BeginWindow(Shared& g, int stepsPerEnv, int balanceFrom, mochi::Error& error) {
    Guard(g, error);
    MOCHI_ERROR_RETURN(error, -1);
    MOCHI_ERROR_IF(stepsPerEnv < 1, error, "Collector window needs positive decisions per stream.");
    MOCHI_ERROR_IF(balanceFrom < 0, error, "Collector balance point must not be negative.");
    MOCHI_ERROR_IF(training.empty(), error, "Open a stream before starting a Collector window.");
    MOCHI_ERROR_IF(
        !g.policy.mlp && !g.policy.scripted && !g.policy.batched && !g.policy.teacher,
        error,
        "Set a policy before starting Collector work.");
    MOCHI_ERROR_IF(
        g.policy.batched && BoundSlotsLocked(g, *g.policy.batched) < SlotsLocked(g),
        error,
        "The batched policy is not bound for every slot; set it again.");
    MOCHI_ERROR_RETURN(error, -1);
    try {
      auto op = SnapshotOperation(g);
      op->counts.window = g.windows + 1;
      op->balanceFrom = balanceFrom;
      op->counts.admittedDecisions = static_cast<int64_t>(training.size()) * stepsPerEnv;
      std::deque<Stream*> ready;
      for (auto const& stream : training) {
        stream->remaining = stepsPerEnv;
        ready.push_back(stream.get());
      }
      if (op->policy.batched) {
        op->policy.batched->SetActiveSlots(0, static_cast<int>(training.size()));
      }
      CommitOperation(g, op, ready);
      return op->counts.window;
    } catch (std::exception const& detail) {
      MOCHI_LOG_ERROR("Collector window admission: %s", detail.what());
      MOCHI_ERROR_SET(error, "Collector window cannot be admitted; see log.");
      return -1;
    }
  }

  void CommitOperation(
      Shared& g,
      std::shared_ptr<Operation> const& op,
      std::deque<Stream*>& ready) noexcept {
    MOCHI_ASSERT_VERBOSE(
        std::none_of(ready.begin(), ready.end(), [](Stream* stream) { return stream->pending; }),
        "A decision outlived its operation");
    g.ready.swap(ready);
    for (auto const& stream : op->Training() ? training : evaluation) {
      stream->taken = 0;
    }
    windowDecisions = 0;
    g.operation = op;
    g.operations = op->counts.operation;
    if (op->Training()) {
      g.windows = op->counts.window;
    }
    WakeAllLocked(g);
  }

  static std::shared_ptr<Operation> SnapshotOperation(Shared const& g) {
    auto op = std::make_shared<Operation>();
    op->policy = g.policy;
    op->noiseHoldCdf = g.noiseHoldCdf;
    op->globals = g.globals;
    op->leaseDecisions = g.scheduling.consecutiveDecisions;
    if (g.operations == std::numeric_limits<int64_t>::max() ||
        g.windows == std::numeric_limits<int64_t>::max()) {
      throw std::overflow_error("Collector operation ID overflow.");
    }
    op->counts.operation = g.operations + 1;
    op->counts.policyVersion = op->policy.version;
    return op;
  }
};

std::unique_ptr<Collector> Collector::Create(
    EnvSource source,
    LabKinds const& kinds,
    int threads,
    uint64_t seed,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(threads <= 0, error, "Collector needs at least one worker.");
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(
      std::holds_alternative<EnvFactory>(source) && !std::get<EnvFactory>(source),
      error,
      "Collector needs an env factory.");
  MOCHI_ERROR_IF(
      std::holds_alternative<LabPool>(source) && std::get<LabPool>(source).labs.empty(),
      error,
      "Collector needs a lab in its pool.");
  MOCHI_ERROR_RETURN(error, nullptr);
  auto impl = std::make_unique<Impl>();
  impl->source = std::move(source);
  impl->evaluationSource = impl->source;
  impl->trainingSeed = seed;
  impl->evaluationSeed = seed;
  if (auto* config = std::get_if<LabConfig>(&impl->evaluationSource)) {
    config->randomInitialStep = false;
    impl->evaluationSeed = config->seed;
  }
  if (auto* config = std::get_if<LabConfig>(&impl->source)) {
    config->seed = robotics::Derive(config->seed, kRunKey, seed);
    impl->trainingSeed = config->seed;
  }
  // A pool's envs draw like a lab's, each keyed by its own lab's seed; the Collector's own draws
  // take the first lab's.
  if (auto* pool = std::get_if<LabPool>(&impl->evaluationSource)) {
    for (LabConfig& config : pool->labs) {
      config.randomInitialStep = false;
    }
    impl->evaluationSeed = pool->labs.front().seed;
  }
  if (auto* pool = std::get_if<LabPool>(&impl->source)) {
    for (LabConfig& config : pool->labs) {
      config.seed = robotics::Derive(config.seed, kRunKey, seed);
    }
    impl->trainingSeed = pool->labs.front().seed;
  }
  impl->kinds = kinds;
  impl->threads = threads;
  impl->workerWake = std::vector<std::condition_variable>(threads);
  impl->shared.Mutate([threads](Impl::Shared& g) { g.waiting.assign(threads, 0); });
  bool expected = false;
  MOCHI_ERROR_IF(
      !gLiveEngine.compare_exchange_strong(expected, true),
      error,
      "Only one live Collector/context is allowed per process.");
  MOCHI_ERROR_RETURN(error, nullptr);
  auto collector = std::unique_ptr<Collector>{new Collector{std::move(impl)}};
  Impl& s = *collector->_impl;
  try {
    s.workers.reserve(threads);
    for (int t = 0; t < threads; ++t) {
      s.workers.emplace_back([&s, t] {
        NameWorkerThread(t);
        s.Run(t);
      });
    }
  } catch (std::exception const& e) {
    MOCHI_LOG_ERROR("Collector thread creation: %s", e.what());
    MOCHI_ERROR_SET(error, "Collector workers cannot be started; see log.");
  }
  s.shared.Mutate([&](Impl::Shared& g) {
    g.launchDone = true;
    if (!error.IsOK()) {
      s.stop = true;
    }
  });
  s.wake.notify_all();
  s.changed.notify_all();
  for (int w = 0; w < threads; ++w) {
    s.workerWake[w].notify_all();
  }
  if (s.workers.empty()) {
    gLiveEngine.store(false);
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  s.shared.MutateWithLock([&](std::unique_lock<std::mutex>& lock, Impl::Shared& g) {
    s.changed.wait(lock, [&s, &g] {
      return g.creatorReady && g.peersReady == static_cast<int>(s.workers.size()) - 1;
    });
    error = g.buildError.Copy();
    MOCHI_ERROR_IF(s.failed, error, "Collector startup failed; see log.");
    g.built = error.IsOK();
  });
  MOCHI_ERROR_RETURN(error, nullptr);
  return collector;
}

Collector::Collector(std::unique_ptr<Impl> impl) : _impl(std::move(impl)) {}
Collector::~Collector() {
  Close();
}

void Collector::Close() {
  Impl& s = *_impl;
  s.workersJoined.Mutate([&](bool& joined) {
    if (joined) {
      return;
    }
    s.shared.Mutate([&](Impl::Shared& g) {
      s.stop = true;
      Impl::ClearReadyLocked(g, false);
      s.FinishLocked(g);
    });
    s.wake.notify_all();
    s.changed.notify_all();
    for (int w = 0; w < s.threads; ++w) {
      s.workerWake[w].notify_all();
    }
    for (std::thread& worker : s.workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
    s.shared.Mutate([](Impl::Shared& g) { g.closed = true; });
    s.data.notify_all();
    joined = true;
  });
}

bool Collector::Closed() const {
  return _impl->shared.Read([](Impl::Shared const& g) { return g.closed; });
}

bool Collector::ProducersQuiescent() const {
  return _impl->shared.Read(
      [](Impl::Shared const& g) { return !g.operation || g.operation->published; });
}

void Collector::SetPolicy(CollectorPolicy policy, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  s.shared.MutateWithLock([&](std::unique_lock<std::mutex>& lock, Impl::Shared& g) {
    s.Guard(g, error);
    MOCHI_ERROR_RETURN(error);
    int const acting = (policy.mlp ? 1 : 0) + (policy.scripted ? 1 : 0) + (policy.batched ? 1 : 0);
    MOCHI_ERROR_IF(acting > 1, error, "Collector accepts exactly one acting artifact.");
    MOCHI_ERROR_IF(
        acting == 0 && !policy.teacher,
        error,
        "Collector needs an acting artifact or an explicit teacher.");
    MOCHI_ERROR_IF(
        !(std::isfinite(policy.expertFraction) && policy.expertFraction >= 0.0 &&
          policy.expertFraction <= 1.0 && std::isfinite(policy.teacherEpisodeFraction) &&
          policy.teacherEpisodeFraction >= 0.0 && policy.teacherEpisodeFraction <= 1.0),
        error,
        "Collector probabilities must be finite within [0,1].");
    MOCHI_ERROR_IF(
        policy.teacherEpisodeFraction > 0.0 && !policy.teacher,
        error,
        "Teacher episodes need an explicit teacher.");
    MOCHI_ERROR_IF(
        policy.sample && !policy.tanhScale.empty() && !policy.batched,
        error,
        "Collector noise before the tanh cannot be combined with policy sampling.");
    MOCHI_ERROR_IF(
        !policy.tanhScale.empty() &&
            (policy.tanhScale.size() != static_cast<std::size_t>(s.actionDim) ||
             !std::all_of(
                 policy.tanhScale.begin(),
                 policy.tanhScale.end(),
                 [](float x) { return std::isfinite(x) && x > 0.0f; })),
        error,
        "Noise before the tanh needs a positive finite scale per action.");
    MOCHI_ERROR_IF(
        !policy.tanhOffset.empty() && policy.tanhScale.empty(),
        error,
        "Collector tanhOffset requires non-empty tanhScale.");
    MOCHI_ERROR_IF(
        !policy.tanhOffset.empty() &&
            (policy.tanhOffset.size() != static_cast<std::size_t>(s.actionDim) ||
             !std::all_of(
                 policy.tanhOffset.begin(),
                 policy.tanhOffset.end(),
                 [](float x) { return std::isfinite(x); })),
        error,
        "Collector tanhOffset needs a finite offset per action.");
    MOCHI_ERROR_IF(
        (policy.scripted || policy.teacher) && !s.TaskEnvs(),
        error,
        "Scripted and teacher policies need TaskEnvs; this env is not one.");
    MOCHI_ERROR_IF(
        policy.expertFraction > 0.0 && !policy.teacher,
        error,
        "Collector mixing requires an explicit teacher.");
    MOCHI_ERROR_IF(
        !policy.actionStd.empty() &&
            (policy.actionStd.size() != static_cast<std::size_t>(s.actionDim) ||
             !std::all_of(
                 policy.actionStd.begin(),
                 policy.actionStd.end(),
                 [](float x) { return std::isfinite(x) && x >= 0.0f; })),
        error,
        "Collector Gaussian sampling needs finite nonnegative action stds.");
    bool const validSamplePolicy =
        (policy.mlp && policy.mlp->IsStochastic()) || static_cast<bool>(policy.batched);
    MOCHI_ERROR_IF(
        policy.sample && (!validSamplePolicy || !policy.actionStd.empty()),
        error,
        "Collector tanh sampling needs a stochastic policy and no added action noise.");
    MOCHI_ERROR_IF(policy.noiseHoldMax < 1, error, "Collector noise hold max must be at least 1.");
    MOCHI_ERROR_IF(
        policy.noiseHoldMax > CollectorPolicy::kMaxNoiseHold,
        error,
        "Collector noise hold max is too large.");
    MOCHI_ERROR_IF(
        !std::isfinite(policy.noiseHoldZeta) || policy.noiseHoldZeta < 0.0f,
        error,
        "Collector noise hold zeta must be finite and nonnegative.");
    if (policy.mlp) {
      CheckPolicy(*policy.mlp, s.spec.observation, s.spec.action, error);
    }
    MOCHI_ERROR_RETURN(error);
    // Worker0 binds a batched policy for the Collector's slots (see BatchedPolicy::Bind).
    if (policy.batched && Impl::BoundSlotsLocked(g, *policy.batched) < s.SlotsLocked(g)) {
      g.binding = policy.batched;
      g.bindError = {};
      s.workerWake[0].notify_all();
      s.changed.wait(lock, [&s, &g] { return !g.binding || s.stop || s.failed; });
      error = g.bindError.Copy();
      MOCHI_ERROR_IF(
          s.stop || s.failed, error, "Collector closed or failed while binding its policy.");
      MOCHI_ERROR_RETURN(error);
    }
    bool const noiseConfigChanged = policy.noiseHoldMax != g.policy.noiseHoldMax ||
        policy.noiseHoldZeta != g.policy.noiseHoldZeta;
    if (noiseConfigChanged) {
      g.noiseHoldCdf = policy.noiseHoldMax > 1
          ? std::make_shared<std::vector<double> const>(
                BuildNoiseHoldCdf(policy.noiseHoldMax, policy.noiseHoldZeta))
          : nullptr;
    }
    g.policy = std::move(policy);
  });
}

void Collector::SetScheduling(CollectorScheduling scheduling, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  s.shared.Mutate([&](Impl::Shared& g) {
    s.Guard(g, error);
    MOCHI_ERROR_IF(
        scheduling.consecutiveDecisions < 1,
        error,
        "Collector workers take at least one consecutive decision.");
    MOCHI_ERROR_RETURN(error);
    g.scheduling = scheduling;
  });
}

void Collector::SetGlobals(
    std::map<std::string, float, std::less<>> const& values,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  s.shared.Mutate([&](Impl::Shared& g) {
    s.Guard(g, error);
    MOCHI_ERROR_RETURN(error);
    std::vector<float> next = *g.globals;
    std::vector<std::string> const& names = s.spec.globalNames;
    for (auto const& [name, value] : values) {
      auto const found = std::find(names.begin(), names.end(), name);
      if (found == names.end()) {
        MOCHI_LOG_ERROR("Collector: the envs declare no global '%s'", name.c_str());
        MOCHI_ERROR_SET(error, "Collector globals name one the envs do not declare.");
        return;
      }
      next[found - names.begin()] = value;
    }
    g.globals = std::make_shared<std::vector<float> const>(std::move(next));
  });
}

std::vector<std::string> const& Collector::GlobalNames() const {
  return _impl->spec.globalNames;
}

std::vector<TerminationSpec> const& Collector::ImplicitTerminations() const {
  return _impl->implicitTerminations;
}

std::vector<std::string> const& Collector::AppliedDefaults() const {
  return _impl->appliedDefaults;
}

void Collector::PoolCurricula(
    std::span<double> values,
    std::span<double const> stepSums,
    WindowProgress const& progress,
    mochi::Error& error) const {
  MOCHI_ERROR_RETURN(error);
  LabConfig const* config = std::get_if<LabConfig>(&_impl->source);
  if (LabPool const* pool = std::get_if<LabPool>(&_impl->source)) {
    config = &pool->labs.front();
  }
  MOCHI_ERROR_IF(config == nullptr, error, "Only TaskEnvs have curricula.");
  MOCHI_ERROR_RETURN(error);
  std::string detail;
  if (!lab::PoolCurricula(config->curricula, _impl->kinds, values, stepSums, progress, detail)) {
    MOCHI_LOG_ERROR("Collector: %s", detail.c_str());
    MOCHI_ERROR_SET(error, "the curricula cannot pool these values");
  }
}

void Collector::OpenStream(int64_t first, int envs, mochi::Error& error) {
  OpenStream(first, envs, {}, error);
}

void Collector::OpenStream(
    int64_t first,
    int envs,
    TrainingEpisodes episodes,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  s.shared.MutateWithLock([&](std::unique_lock<std::mutex>& lock, Impl::Shared& g) {
    s.Guard(g, error);
    MOCHI_ERROR_IF(
        first < 0 || envs < 1 || episodes.stride < 1 || episodes.logicalStreams < 0 ||
            (std::numeric_limits<int64_t>::max() - first) / episodes.stride < envs - 1,
        error,
        "Collector stream IDs or count are invalid.");
    auto const* pool = std::get_if<LabPool>(&s.source);
    MOCHI_ERROR_IF(
        pool && episodes.logicalStreams > 0 &&
            static_cast<std::size_t>(episodes.logicalStreams) < pool->labs.size(),
        error,
        "Collector logical training streams must cover every lab in the pool.");
    MOCHI_ERROR_IF(
        std::max(envs, g.trainingSlots) >
            std::numeric_limits<int>::max() - s.EffectiveEvaluationEnvs(g.evalEnvs),
        error,
        "Collector combined training and evaluation slot count exceeds the int limit.");
    MOCHI_ERROR_IF(
        first <= g.trainingHighwater,
        error,
        "Collector stream IDs must exceed the allocated training episode high-water.");
    MOCHI_ERROR_RETURN(error);
    g.streamFirst = first;
    g.trainingEpisodes = episodes;
    g.openingEnvs = envs;
    g.openError = {};
    g.opening = true;
    s.workerWake[0].notify_all();
    s.changed.wait(lock, [&s, &g] { return !g.opening || s.stop || s.failed; });
    error = g.openError.Copy();
    MOCHI_ERROR_IF(s.stop || s.failed, error, "Collector closed or failed while opening streams.");
  });
}

void Collector::SetEvaluationEnvs(int envs, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  s.shared.Mutate([&](Impl::Shared& g) {
    s.Guard(g, error);
    MOCHI_ERROR_IF(envs < -1, error, "Collector evaluation env count must be at least -1.");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        g.trainingSlots > std::numeric_limits<int>::max() - s.EffectiveEvaluationEnvs(envs),
        error,
        "Collector combined training and evaluation slot count exceeds the int limit.");
    MOCHI_ERROR_IF(!g.bound.empty(), error, "Set evaluation envs before binding a batched policy.");
    MOCHI_ERROR_RETURN(error);
    g.evalEnvs = envs;
  });
}

void Collector::Start(int64_t first, int64_t count, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  s.shared.Mutate([&](Impl::Shared& g) {
    s.Guard(g, error);
    MOCHI_ERROR_IF(
        first < 0 || count < 0 || first > std::numeric_limits<int64_t>::max() - count,
        error,
        "Collector evaluation IDs or count are invalid.");
    MOCHI_ERROR_IF(
        !g.policy.mlp && !g.policy.scripted && !g.policy.batched && !g.policy.teacher,
        error,
        "Set a policy before starting Collector work.");
    MOCHI_ERROR_IF(
        g.policy.batched && Impl::BoundSlotsLocked(g, *g.policy.batched) < s.SlotsLocked(g),
        error,
        "The batched policy is not bound for every slot; set it again.");
    MOCHI_ERROR_IF(
        count > std::numeric_limits<int64_t>::max() / s.maxSteps,
        error,
        "Collector evaluation decision bound overflows.");
    MOCHI_ERROR_RETURN(error);
    try {
      auto op = Impl::SnapshotOperation(g);
      op->counts.admittedEpisodes = count;
      int const cap = s.EffectiveEvaluationEnvs(g.evalEnvs);
      MOCHI_ERROR_IF(count > 0 && cap == 0, error, "Collector evaluation is disabled.");
      MOCHI_ERROR_RETURN(error);
      int const active = g.policy.batched ? cap : std::min(cap, s.threads);
      int const envs = static_cast<int>(std::min<int64_t>(count, active));
      op->eval.emplace(first, count, s.EvaluationLabCount());
      while (static_cast<int>(s.evaluation.size()) < envs) {
        s.evaluation.push_back(std::make_unique<Stream>());
        s.evaluation.back()->index = static_cast<int>(s.evaluation.size()) - 1;
      }
      std::deque<Stream*> ready;
      for (int i = 0; i < envs; ++i) {
        Stream& stream = *s.evaluation[i];
        stream.slot = g.trainingSlots + i;
        if (!s.AssignEvaluation(stream, *op, /*admitting=*/true)) {
          throw std::logic_error("Collector evaluation schedule exhausted at admission.");
        }
        ready.push_back(&stream);
      }
      if (op->policy.batched && envs > 0) {
        op->policy.batched->SetActiveSlots(g.trainingSlots, envs);
      }
      s.CommitOperation(g, op, ready);
      // An empty evaluation completes at once.
      s.FinishLocked(g);
    } catch (std::exception const& detail) {
      MOCHI_LOG_ERROR("Collector evaluation admission: %s", detail.what());
      MOCHI_ERROR_SET(error, "Collector evaluation cannot be admitted; see log.");
    }
  });
}

int64_t Collector::StartWindow(int stepsPerEnv, mochi::Error& error) {
  return StartWindow(stepsPerEnv, 0, error);
}

int64_t Collector::StartWindow(int stepsPerEnv, int balanceFrom, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, -1);
  Impl& s = *_impl;
  return s.shared.Mutate(
      [&](Impl::Shared& g) { return s.BeginWindow(g, stepsPerEnv, balanceFrom, error); });
}

bool Collector::StopWindow(mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, false);
  Impl& s = *_impl;
  return s.shared.Mutate([&](Impl::Shared& g) {
    if (!g.operation || g.operation->published || g.operation->stopRequested || s.failed ||
        s.stop) {
      return false;
    }
    Operation& op = *g.operation;
    MOCHI_ERROR_IF(!op.Training(), error, "Only a window can be stopped, not an evaluation.");
    MOCHI_ERROR_RETURN(error, false);
    // A leased stream ends after its decision in flight, and a parked one drops its decision,
    // unless that decision began an episode; FinishLocked then ends every piece.
    op.stopRequested = true;
    Impl::ClearReadyLocked(g, true);
    s.FinishLocked(g);
    return true;
  });
}

int64_t Collector::WindowDecisions() const {
  return _impl->windowDecisions.load(std::memory_order_relaxed);
}

std::unique_ptr<CollectorEvent> Collector::Pop(
    std::chrono::microseconds timeout,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(timeout.count() < 0, error, "Collector timeout must be nonnegative.");
  MOCHI_ERROR_RETURN(error, nullptr);
  Impl& s = *_impl;
  return s.shared.MutateWithLock(
      [&](std::unique_lock<std::mutex>& lock, Impl::Shared& g) -> std::unique_ptr<CollectorEvent> {
        s.data.wait_for(lock, timeout, [&g] { return !g.events.empty() || g.closed; });
        if (g.events.empty()) {
          return nullptr;
        }
        auto event = std::move(g.events.front());
        g.events.pop_front();
        if (event->complete) {
          g.operation.reset();
        }
        return event;
      });
}

std::span<LabConfig const> Collector::EvaluationLabs() const {
  EnvSource const& source = _impl->evaluationSource;
  if (auto const* pool = std::get_if<LabPool>(&source)) {
    return pool->labs;
  }
  if (auto const* config = std::get_if<LabConfig>(&source)) {
    return {config, 1};
  }
  return {};
}

LabConfig const* Collector::EvaluationLabConfig(int64_t episode) const {
  return LabAt(_impl->evaluationSource, _impl->EvaluationLab(episode));
}

EnvSpec const& Collector::Spec() const {
  return _impl->spec;
}
int Collector::PhysicsHz() const {
  return _impl->spec.physicsHz;
}
int Collector::MaxSteps() const {
  return _impl->spec.maxSteps;
}
std::vector<std::string> const& Collector::ObservationNames() const {
  return _impl->spec.observation.names;
}
std::vector<int> const& Collector::ObservationWidths() const {
  return _impl->spec.observation.widths;
}
std::vector<std::string> Collector::ObservationSignatures() const {
  Features const& observation = _impl->spec.observation;
  std::vector<std::string> signatures;
  signatures.reserve(observation.names.size());
  for (std::size_t i = 0; i < observation.names.size(); ++i) {
    signatures.push_back(observation.Signature(i));
  }
  return signatures;
}
std::vector<std::string> const& Collector::RecordNames() const {
  return _impl->spec.record.names;
}
std::vector<int> const& Collector::RecordWidths() const {
  return _impl->spec.record.widths;
}
std::vector<std::string> const& Collector::CriticNames() const {
  return _impl->spec.critic.names;
}
std::vector<int> const& Collector::CriticWidths() const {
  return _impl->spec.critic.widths;
}
std::vector<std::string> const& Collector::ActionNames() const {
  return _impl->spec.action.names;
}
std::vector<int> const& Collector::ActionWidths() const {
  return _impl->spec.action.widths;
}
} // namespace superdex::lab
