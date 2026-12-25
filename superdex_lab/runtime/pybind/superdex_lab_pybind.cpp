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
#include <superdex_lab/engine_settings.h>
#include <superdex_lab/eval_runner.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/log_repeats.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/run_config.h>
#include <superdex_lab/scripted_policy.h>
#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/tasks/pose_pools_cli.h>

#include <superdex_robotics/domain_randomization/domain_randomization_episode.h>

#include "lab_error.h"
#if MOCHI_INTERNAL
#include "internal/internal_bindings.h"
#include "internal/py_batched_policy.h"
#endif // MOCHI_INTERNAL

#include <mochi_physics/mochi_physics.h>

#include <mochi_core/utils/guarded.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace superdex::lab;
#if MOCHI_INTERNAL
using superdex::lab::py::PyBatchedPolicy;
#endif

namespace {

/* The kinds lab and policy files may name (RegisterStandardKinds), registered once. */
LabKinds const& Kinds() {
  static LabKinds const kinds = [] {
    LabKinds all;
    RegisterStandardKinds(all);
    return all;
  }();
  return kinds;
}

/* A metric's reduce as Python names it. */
std::string ReduceName(TermReduce reduce) {
  constexpr std::array<char const*, 5> kNames{"mean", "last", "max", "sum", "min"};
  return kNames[static_cast<std::size_t>(reduce)];
}

void Check(mochi::Error const& error) {
  if (!error.IsOK()) {
    throw LabError(error.GetDescription());
  }
}

/* The engine values of `variant` of the lab file `labPath`, as superdex_lab_cli engine-defaults
   writes them: one env, built with its DR at nominal, destroyed before returning. */
std::string EngineDefaults(std::string const& labPath, std::string const& variant) {
  LabConfig config;
  std::string detail;
  if (!LoadLabFile(labPath, variant, config, detail)) {
    throw LabError(detail);
  }
  config = NominalConfig(std::move(config));
  std::unique_ptr<mochi::Context, void (*)(mochi::Context*)> const context{
      mochi::CreateContext(0), &mochi::DestroyContext};
  mochi::Error error;
  std::unique_ptr<TaskEnv> const env = TaskEnv::Create(context.get(), config, Kinds(), error);
  Check(error);
  return EngineSettingsText(EngineSettings(*env, config));
}

char const* StatusName(CollectorStatus status) {
  switch (status) {
    case CollectorStatus::Complete:
      return "complete";
    case CollectorStatus::Cancelled:
      return "cancelled";
    case CollectorStatus::Failed:
      return "failed";
  }
  return "unknown";
}

using NamedWidths = std::vector<std::pair<std::string, int>>;
using WeightMatrix = nb::ndarray<float const, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

/* An MLP policy made from arrays, as the policy file of the same contents would load. */
class PyMlpPolicy {
 public:
  static PyMlpPolicy Make(
      NamedWidths const& inputs,
      NamedWidths const& outputs,
      std::vector<std::tuple<WeightMatrix, std::vector<float>, std::string>> const& layers,
      std::vector<float> obsMean,
      std::vector<float> obsStd,
      std::vector<float> scale,
      std::vector<float> offset,
      std::string squash,
      std::optional<std::tuple<std::string, float, float>> const& deviation,
      std::vector<std::string> const& inputSignatures,
      float obsClip) {
    if (inputSignatures.size() > inputs.size()) {
      throw LabError(
          "MlpPolicy: " + std::to_string(inputSignatures.size()) + " input signatures for " +
          std::to_string(inputs.size()) + " inputs");
    }
    PolicyFile file{
        .inputs = Features(inputs, inputSignatures),
        .outputs = Features(outputs, {}),
        .obsNorm = {.mean = std::move(obsMean), .deviation = std::move(obsStd), .clip = obsClip},
        .action =
            {.scale = std::move(scale), .offset = std::move(offset), .squash = std::move(squash)},
    };
    for (auto const& [weight, bias, activation] : layers) {
      Layer& layer = file.layers.emplace_back();
      for (std::size_t row = 0; row < weight.shape(0); ++row) {
        float const* const values = weight.data() + row * weight.shape(1);
        layer.weight.emplace_back(values, values + weight.shape(1));
      }
      layer.bias = bias;
      layer.activation = activation;
    }
    if (deviation) {
      auto const& [kind, min, max] = *deviation;
      file.deviation = StdSpec{.kind = kind, .min = min, .max = max};
    }
    std::string error;
    std::shared_ptr<MlpPolicy const> policy = MlpPolicy::Make(std::move(file), error);
    if (!policy) {
      throw LabError(error);
    }
    return PyMlpPolicy(std::move(policy));
  }

  std::shared_ptr<MlpPolicy const> const& Get() const {
    return _policy;
  }

 private:
  explicit PyMlpPolicy(std::shared_ptr<MlpPolicy const> policy) : _policy{std::move(policy)} {}

  /* The i-th feature carries signatures[i]; past the end of `signatures`, none. */
  static std::vector<PolicyFeature> Features(
      NamedWidths const& features,
      std::vector<std::string> const& signatures) {
    std::vector<PolicyFeature> out;
    for (std::size_t i = 0; i < features.size(); ++i) {
      auto const& [name, width] = features[i];
      out.push_back(
          {.name = name,
           .width = width,
           .signature = i < signatures.size() ? signatures[i] : std::string{}});
    }
    return out;
  }

  std::shared_ptr<MlpPolicy const> _policy;
};

constexpr std::string_view kLabPoolSuffix = ".superdex_labs";

/* The labs a .superdex_labs pool file names, one .superdex_lab path per line, each relative to
   the pool file unless absolute (blank lines and lines starting with '#' skipped); `path` itself
   for any other file. */
std::vector<std::string> LabPaths(std::string const& path) {
  if (!path.ends_with(kLabPoolSuffix)) {
    return {path};
  }
  std::ifstream in{path};
  if (!in) {
    throw LabError("the lab pool " + path + " cannot be read");
  }
  std::filesystem::path const directory = std::filesystem::path{path}.parent_path();
  std::vector<std::string> paths;
  std::string line;
  while (std::getline(in, line)) {
    std::size_t const first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') {
      continue;
    }
    std::size_t const last = line.find_last_not_of(" \t\r");
    paths.push_back((directory / line.substr(first, last - first + 1)).lexically_normal().string());
  }
  if (paths.empty()) {
    throw LabError("the lab pool " + path + " names no lab");
  }
  return paths;
}

bool SameScoring(LabConfig const& a, LabConfig const& b) {
  auto const scoring = [](TermSpec const& metric) {
    return std::tie(metric.name, metric.kind, metric.params, metric.reduce);
  };
  return a.successMetric == b.successMetric &&
      std::equal(
             a.metrics.begin(),
             a.metrics.end(),
             b.metrics.begin(),
             b.metrics.end(),
             [&](TermSpec const& x, TermSpec const& y) { return scoring(x) == scoring(y); });
}

nb::tuple FloatTuple(std::vector<float> const& values) {
  nb::list out;
  for (float v : values) {
    out.append(v);
  }
  return nb::tuple(out);
}

struct PyExplorationConfig {
  bool sample = false;
  std::vector<float> actionStd{};
  std::vector<float> tanhScale{};
  std::vector<float> tanhOffset{};
  int noiseHoldMax = 1;
  float noiseHoldZeta = 2.0f;
};

struct PyTeacherConfig {
  std::optional<std::string> policyPath;
  double expertFraction = 0.0;
  double episodeFraction = 0.0;
};

struct PyCollectorPolicySpec {
  std::optional<std::string> policyPath;
  std::optional<PyMlpPolicy> mlp;
#if MOCHI_INTERNAL
  std::shared_ptr<BatchedPolicy> batched;
#endif
  PyExplorationConfig exploration{};
  PyTeacherConfig teacher{};
};

struct PyCollectorPolicy {
  PyCollectorPolicySpec spec{};
#if MOCHI_INTERNAL
  nb::object batchedObj = nb::none();
#endif
};

class PyCollector {
 public:
  PyCollector(
      std::string const& labPath,
      int threads,
      uint64_t seed,
      std::optional<std::vector<std::string>> const& record,
      std::string const& variant,
      bool cameras,
      std::string const& drValues,
      bool drValuesCycle) {
    // A .superdex_labs pool spreads the collector's envs over its labs (see LabPool).
    std::vector<LabConfig> configs;
    std::string detail;
    // The episodes' DR values in place of drawing them (LabConfig::drValues), read once.
    std::shared_ptr<superdex::robotics::DREpisodeList const> given;
    if (!drValues.empty()) {
      mochi::Error loadError;
      auto list = superdex::robotics::LoadDREpisodeListFromFile(drValues, loadError);
      Check(loadError);
      given = std::make_shared<superdex::robotics::DREpisodeList const>(std::move(list));
    } else if (drValuesCycle) {
      throw LabError("dr_values_cycle needs dr_values");
    }
    for (std::string const& path : LabPaths(labPath)) {
      LabConfig& config = configs.emplace_back();
      if (!LoadLabFile(path, variant, config, detail)) {
        throw LabError(detail);
      }
      config.cameras = cameras;
      config.drValues = given;
      config.drValuesCycle = drValuesCycle;
      if (record) {
        config.record.assign(record->begin(), record->end());
      }
    }
    LabConfig config = configs.front();
    EnvSource source = labPath.ends_with(kLabPoolSuffix)
        ? EnvSource{LabPool{.labs = std::move(configs)}}
        : EnvSource{std::move(configs.front())};
    mochi::Error error;
    _collector = Collector::Create(std::move(source), Kinds(), threads, seed, error);
    Check(error);
    for (LabConfig const& member : _collector->EvaluationLabs()) {
      LabConfig identity = member;
      identity.metadata = {};
      identity.appliedDefaults.clear();
      for (GlobalSpec& global : identity.globals) {
        // Evaluation starts from evalValue, not the training default.
        global.defaultValue = 0.0f;
      }
      _evaluationContext.push_back(
          std::string{member.cameras ? R"({"cameras":true,"lab":)" : R"({"cameras":false,"lab":)"} +
          DumpLabConfig(identity) + '}');
    }
    _observationDim = Sum(_collector->ObservationWidths());
    _recordDim = Sum(_collector->RecordWidths());
    _criticDim = Sum(_collector->CriticWidths());
    _actionDim = Sum(_collector->ActionWidths());
    _envResetSeed = config.seed;
    for (TermSpec const& metric : config.metrics) {
      _metricReduce.push_back(ReduceName(metric.reduce));
    }
    for (TermSpec const& curriculum : config.curricula) {
      _curriculumGlobals.push_back(curriculum.global);
    }
    _physicsHz = _collector->PhysicsHz();
    _controlHz = static_cast<int>(std::lround(1.0 / _collector->Spec().controlDt));
    _bot = config.slots.begin()->second.bot;
    _config = std::move(config);
  }

  ~PyCollector() {
    if (_collector && !_collector->Closed()) {
      // nanobind destroys a collector only when its Python object is deallocated, which holds the
      // GIL.
      nb::gil_scoped_release release;
      _collector->Close();
    }
  }
  PyCollector(PyCollector const&) = delete;
  PyCollector& operator=(PyCollector const&) = delete;
  PyCollector(PyCollector&&) = delete;
  PyCollector& operator=(PyCollector&&) = delete;

  void SetCollectorPolicy(PyCollectorPolicy const& policy, int64_t version) {
    PyCollectorPolicySpec const spec = policy.spec;
    nb::gil_scoped_release const release;
    ApplyPolicy(spec, version);
  }

  void SetPolicy(
      std::optional<std::string> const& policyPath,
      std::vector<float> actionStd,
      double expertFraction,
      int64_t version,
      bool sample,
      std::optional<std::string> const& teacherPolicy,
      PyMlpPolicy const* mlp,
#if MOCHI_INTERNAL
      nb::object batchedObj,
#endif
      double teacherEpisodeFraction,
      std::vector<float> tanhScale) {
    PyCollectorPolicySpec spec;
    spec.policyPath = policyPath;
    if (mlp != nullptr) {
      spec.mlp = *mlp;
    }
#if MOCHI_INTERNAL
    if (!batchedObj.is_none()) {
      if (!nb::isinstance<PyBatchedPolicy>(batchedObj)) {
        throw nb::type_error("batched must be a BatchedPolicy or None");
      }
      spec.batched = nb::cast<PyBatchedPolicy const&>(batchedObj).Policy();
    }
#endif
    spec.exploration.sample = sample;
    spec.exploration.actionStd = std::move(actionStd);
    spec.exploration.tanhScale = std::move(tanhScale);
    spec.teacher.policyPath = teacherPolicy;
    spec.teacher.expertFraction = expertFraction;
    spec.teacher.episodeFraction = teacherEpisodeFraction;
    nb::gil_scoped_release const release;
    ApplyPolicy(spec, version);
  }

  void ApplyPolicy(PyCollectorPolicySpec const& spec, int64_t version) {
    bool const hasPolicyPath = spec.policyPath && !spec.policyPath->empty();
    if (hasPolicyPath && spec.mlp.has_value()) {
      throw LabError("Give a policy path or an MLP policy, not both.");
    }
    _scripts.Mutate([&](Scripts& scripts) {
      CollectorPolicy policy;
      if (spec.mlp.has_value()) {
        policy.mlp = spec.mlp->Get();
      }
#if MOCHI_INTERNAL
      if (spec.batched) {
        policy.batched = spec.batched;
      }
#endif
      if (hasPolicyPath) {
        std::string const& path = *spec.policyPath;
        std::string bytes = ReadArtifact(path);
        bool const scripted = std::filesystem::path{path}.extension() != ".superdex_policy";
        if (scripted) {
          policy.scripted = LoadScript(path, scripts.acting, std::move(bytes));
        } else {
          std::string detail;
          auto parsed = MlpPolicy::Parse(bytes, detail);
          if (!parsed) {
            throw LabError(detail);
          }
          policy.mlp = std::move(parsed);
        }
      }
      if (spec.teacher.policyPath && !spec.teacher.policyPath->empty()) {
        std::string const& teacherPath = *spec.teacher.policyPath;
        std::string bytes = ReadArtifact(teacherPath);
        if (std::filesystem::path{teacherPath}.extension() == ".superdex_policy") {
          std::string detail;
          std::shared_ptr<MlpPolicy const> teacherMlp = MlpPolicy::Parse(bytes, detail);
          if (!teacherMlp) {
            throw LabError(detail);
          }
          policy.teacher = MlpScriptedPolicy(std::move(teacherMlp));
        } else {
          policy.teacher = LoadScript(teacherPath, scripts.teacher, std::move(bytes));
        }
      }
      policy.sample = spec.exploration.sample;
      policy.actionStd = spec.exploration.actionStd;
      policy.tanhScale = spec.exploration.tanhScale;
      policy.tanhOffset = spec.exploration.tanhOffset;
      policy.noiseHoldMax = spec.exploration.noiseHoldMax;
      policy.noiseHoldZeta = spec.exploration.noiseHoldZeta;
      policy.expertFraction = spec.teacher.expertFraction;
      policy.teacherEpisodeFraction = spec.teacher.episodeFraction;
      policy.version = version;
      mochi::Error error;
      _collector->SetPolicy(std::move(policy), error);
      Check(error);
    });
  }

  void SetGlobals(std::map<std::string, float> const& values) {
    mochi::Error error;
    _collector->SetGlobals({values.begin(), values.end()}, error);
    Check(error);
  }

  void OpenStream(int64_t first, int envs, int64_t episodeStride, int logicalStreams) {
    mochi::Error error;
    _evaluating = false;
    _collector->OpenStream(
        first, envs, {.stride = episodeStride, .logicalStreams = logicalStreams}, error);
    Check(error);
  }

  int64_t StartWindow(int stepsPerEnv, int balanceFrom) {
    mochi::Error error;
    _evaluating = false;
    int64_t const window = _collector->StartWindow(stepsPerEnv, balanceFrom, error);
    Check(error);
    return window;
  }

  bool StopWindow() {
    mochi::Error error;
    bool const stopped = _collector->StopWindow(error);
    Check(error);
    return stopped;
  }

  int64_t WindowDecisions() const {
    return _collector->WindowDecisions();
  }

  void SetEvaluationEnvs(int envs) {
    mochi::Error error;
    _collector->SetEvaluationEnvs(envs, error);
    Check(error);
  }

  void Start(int64_t first, int64_t count) {
    mochi::Error error;
    _collector->Start(first, count, error);
    Check(error);
    _evaluating = true;
    _evalEpisodes.clear();
  }

  void ValidateEvalScoring(int64_t first, int64_t count) const {
    if (first < 0 || count < 0 || first > std::numeric_limits<int64_t>::max() - count) {
      throw LabError("Collector evaluation IDs or count are invalid.");
    }
    auto const labs = _collector->EvaluationLabs();
    auto const members = std::min<uint64_t>(count, labs.size());
    if (members < 2) {
      return;
    }
    std::size_t const initial = static_cast<uint64_t>(first) % labs.size();
    for (std::size_t i = 1; i < members; ++i) {
      if (!SameScoring(labs[initial], labs[(initial + i) % labs.size()])) {
        throw LabError("Cannot summarize a lab pool with incompatible evaluation scoring rules.");
      }
    }
  }

  /* superdex_eval's summary and rows (EvalSummary, EvalRow) of the last evaluation's episodes
   * popped so far: each an EvalEpisode as RunEval makes it from its record. */
  std::pair<std::string, std::vector<std::string>> EvalScores() const {
    LabConfig const& scoring = _evalEpisodes.empty()
        ? _collector->EvaluationLabs().front()
        : *_collector->EvaluationLabConfig(_evalEpisodes.front().episode);
    EvalResult result{.episodes = _evalEpisodes, .successMetric = scoring.successMetric};
    std::sort(
        result.episodes.begin(),
        result.episodes.end(),
        [](EvalEpisode const& a, EvalEpisode const& b) { return a.episode < b.episode; });
    std::vector<std::string> rows;
    rows.reserve(result.episodes.size());
    for (EvalEpisode const& episode : result.episodes) {
      LabConfig const& member = *_collector->EvaluationLabConfig(episode.episode);
      if (&member != &scoring && !SameScoring(member, scoring)) {
        throw LabError("Cannot summarize a lab pool with incompatible evaluation scoring rules.");
      }
      rows.push_back(EvalRow(episode));
    }
    return {EvalSummary(result), std::move(rows)};
  }

  void Close() {
    _collector->Close();
  }
  /// Each metric's reduce ("mean", "last", "max", "min" or "sum") and the global each curriculum
  /// sets (empty for none).
  std::vector<std::string> const& MetricReduce() const {
    return _metricReduce;
  }
  std::vector<std::string> const& CurriculumGlobals() const {
    return _curriculumGlobals;
  }

  Collector const& Get() const {
    return *_collector;
  }

  uint64_t EnvResetSeed() const {
    return _envResetSeed;
  }
  int PhysicsHz() const {
    return _physicsHz;
  }
  int ControlHz() const {
    return _controlHz;
  }
  std::vector<std::string> const& EvaluationContext() const {
    return _evaluationContext;
  }
  std::string ResolvedLab() const {
    return DumpLabConfig(Ran());
  }

  void WriteRun(std::string const& stem, std::string const& provenance) const {
    mochi::Error error;
    WriteRunConfig(stem, Ran(), provenance, error);
    Check(error);
  }

  LabConfig Ran() const {
    return WithImplicitBinds(
        _config, _collector->ImplicitTerminations(), _collector->AppliedDefaults());
  }

  std::string const& Bot() const {
    return _bot;
  }

  nb::object PopEvent(double timeout) {
    if (!std::isfinite(timeout) || timeout < 0.0) {
      throw LabError("Timeout must be a finite nonnegative number of seconds.");
    }
    using Clock = std::chrono::steady_clock;
    auto const deadline = Clock::now() +
        std::chrono::duration_cast<Clock::duration>(
                              std::chrono::duration<double>{std::min(timeout, 1e6)});
    try {
      std::unique_ptr<CollectorEvent> event;
      do {
        if (PyErr_CheckSignals() != 0) {
          throw nb::python_error();
        }
        mochi::Error error;
        {
          nb::gil_scoped_release release;
          auto const wait = std::clamp<std::chrono::microseconds>(
              std::chrono::duration_cast<std::chrono::microseconds>(deadline - Clock::now()),
              std::chrono::microseconds{0},
              std::chrono::milliseconds{100});
          event = _collector->Pop(wait, error);
        }
        Check(error);
        if (event) {
          if (event->record && _evaluating) {
            EpisodeRecord const& r = *event->record;
            LabConfig const& member = *_collector->EvaluationLabConfig(r.episode);
            _evalEpisodes.push_back(
                {.episode = r.episode,
                 .outcome = r.outcome,
                 .failure = r.failure,
                 .nonFinite = r.nonFinite,
                 .decisions = r.steps,
                 .solver = r.solver,
                 .envSeed = member.seed,
                 .metrics = ReduceMetrics(member.metrics, r.metrics)});
          }
          nb::object result =
              event->record ? ToDict(std::move(event->record)) : CompleteDict(*event->complete);
          if (PyErr_CheckSignals() != 0) {
            throw nb::python_error();
          }
          return result;
        }
      } while (Clock::now() < deadline && !_collector->Closed());
      return nb::none();
    } catch (...) {
      // A transport failure must never make a partially delivered operation reusable.
      nb::gil_scoped_release release;
      _collector->Close();
      throw;
    }
  }

 private:
  struct ScriptSnapshot {
    std::string path;
    std::string bytes;
    std::shared_ptr<ScriptedPolicyFactory const> factory;
  };

  static std::string ReadArtifact(std::string const& path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
      throw LabError("Policy artifact cannot be read.");
    }
    std::string bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    if (file.bad()) {
      throw LabError("Policy artifact read failed.");
    }
    return bytes;
  }

  static std::shared_ptr<ScriptedPolicyFactory const>
  LoadScript(std::string const& path, ScriptSnapshot& cache, std::string bytes) {
    if (cache.factory && cache.path == path && cache.bytes == bytes) {
      return cache.factory;
    }
    mochi::Error error;
    auto factory = LoadScriptedPolicy(path, Kinds(), error);
    Check(error);
    // Artifacts are immutable; this re-read detects ordinary edits, not adversarial A/B/A swaps.
    if (ReadArtifact(path) != bytes) {
      throw LabError("Scripted policy artifact changed while loading.");
    }
    cache = {.path = path, .bytes = std::move(bytes), .factory = factory};
    return factory;
  }

  static int Sum(std::vector<int> const& widths) {
    return std::accumulate(widths.begin(), widths.end(), 0);
  }

  static nb::dict CompleteDict(CollectorComplete const& complete) {
    nb::dict d;
    d["kind"] = "complete";
    d["operation"] = complete.operation;
    d["window"] = complete.window;
    d["policy_version"] = complete.policyVersion;
    d["status"] = StatusName(complete.status);
    d["admitted_decisions"] = complete.admittedDecisions;
    d["admitted_episodes"] = complete.admittedEpisodes;
    d["segments"] = complete.segments;
    d["decisions"] = complete.decisions;
    d["episodes"] = complete.episodes;
    // Ordered by the module's RUNNING, SUCCESS, TIME_LIMIT, NONFINITE, FAILURE constants.
    nb::list outcomes;
    for (int64_t count : complete.outcomeCounts) {
      outcomes.append(count);
    }
    d["outcome_counts"] = outcomes;
    d["advanced_seconds"] = complete.advancedSeconds;
    d["allocated_training_episode_highwater"] = complete.allocatedTrainingEpisodeHighwater;
    d["failure"] = complete.failure;
    return d;
  }

  nb::dict ToDict(std::unique_ptr<EpisodeRecord> episode) const {
    EpisodeRecord* const r = episode.get();
    nb::capsule const owner(r, [](void* p) noexcept { delete static_cast<EpisodeRecord*>(p); });
    episode.release();
    static float const emptyFloat = 0.0f;
    static uint8_t const emptyByte = 0;
    static double const emptyDouble = 0.0;
    auto const rows =
        [&owner](std::vector<float> const& values, std::size_t n, int width) -> nb::object {
      if (width < 0 || (width != 0 && n > std::numeric_limits<std::size_t>::max() / width) ||
          n * static_cast<std::size_t>(width) > values.size()) {
        throw LabError("Collector array shape exceeds its owned buffer.");
      }
      float const* data = values.empty() ? &emptyFloat : values.data();
      return nb::cast(
          nb::ndarray<nb::numpy, float const, nb::ndim<2>>(
              data, {n, static_cast<std::size_t>(width)}, owner));
    };
    auto const mask = [&owner](std::vector<uint8_t> const& values) -> nb::object {
      return nb::cast(
          nb::ndarray<nb::numpy, uint8_t const, nb::ndim<1>>(
              values.empty() ? &emptyByte : values.data(), {values.size()}, owner));
    };
    auto const steps = static_cast<std::size_t>(r->steps);
    nb::dict d;
    d["kind"] = "record";
    d["episode"] = r->episode;
    d["operation"] = r->operation;
    d["policy_version"] = r->policyVersion;
    d["outcome"] = static_cast<int>(r->outcome);
    d["failure"] = r->failure;
    d["non_finite"] = r->nonFinite;
    nb::dict solver;
    solver["physics_steps"] = r->solver.physicsSteps;
    solver["capped_steps"] = r->solver.cappedSteps;
    solver["severe_steps"] = r->solver.severeSteps;
    solver["diverged_steps"] = r->solver.divergedSteps;
    solver["uncapped_stopped_steps"] = r->solver.uncappedStoppedSteps;
    solver["settle_capped_steps"] = r->solver.settleCappedSteps;
    solver["max_capped_residual"] = r->solver.maxCappedResidual;
    solver["non_finite_residual"] = r->solver.nonFiniteResidual;
    solver["first_capped_step"] = r->solver.firstCappedStep;
    solver["max_newton_iters"] = r->solver.maxNewtonIters;
    solver["max_line_search_iters"] = r->solver.maxLineSearchIters;
    nb::list decades;
    for (int const count : r->solver.cappedByResidualDecade) {
      decades.append(count);
    }
    solver["capped_by_residual_decade"] = decades;
    solver["capped_residual_non_finite"] = r->solver.cappedResidualNonFinite;
    d["solver"] = solver;
    d["window"] = r->window;
    d["slot"] = r->slot;
    d["t0"] = r->t0;
    d["steps"] = r->steps;
    d["observation"] = rows(r->observation, steps + 1, _observationDim);
    d["record"] = rows(r->record, steps + 1, _recordDim);
    d["critic"] = rows(r->critic, steps + 1, _criticDim);
    d["action"] = rows(r->action, steps, _actionDim);
    d["policy_mean"] = r->policyMean.empty() ? nb::none() : rows(r->policyMean, steps, _actionDim);
    d["expert"] = r->expert.empty() ? nb::none() : rows(r->expert, steps, _actionDim);
    d["driver"] = nb::cast(
        nb::ndarray<nb::numpy, uint8_t const, nb::ndim<1>>(
            r->driver.empty() ? &emptyByte : reinterpret_cast<uint8_t const*>(r->driver.data()),
            {r->driver.size()},
            owner));
    d["action_valid"] = mask(r->actionValid);
    d["state_valid"] = mask(r->stateValid);
    d["transition_valid"] = mask(r->transitionValid);
    d["advance_seconds"] = nb::cast(
        nb::ndarray<nb::numpy, double const, nb::ndim<1>>(
            r->advanceSeconds.empty() ? &emptyDouble : r->advanceSeconds.data(),
            {r->advanceSeconds.size()},
            owner));
    d["advanced_seconds"] = r->advancedSeconds;
    EnvSpec const& spec = _collector->Spec();
    auto const vector = [&owner](std::vector<float> const& values) -> nb::object {
      return nb::cast(
          nb::ndarray<nb::numpy, float const, nb::ndim<1>>(
              values.empty() ? &emptyFloat : values.data(), {values.size()}, owner));
    };
    d["reward"] = vector(r->reward);
    d["reward_terms"] = rows(r->rewardTerms, steps, static_cast<int>(spec.rewards.size()));
    d["metrics"] = rows(r->metrics, steps, static_cast<int>(spec.metrics.size()));
    d["curriculum"] = vector(r->curriculum);
    d["memory_prev"] =
        r->memoryPrev.empty() ? nb::none() : rows(r->memoryPrev, steps, r->memoryDim);
    d["memory_next"] =
        r->memoryNext.empty() ? nb::none() : rows(r->memoryNext, steps, r->memoryDim);
    d["parameter_generation"] = r->parameterGeneration.empty()
        ? nb::none()
        : nb::cast(
              nb::ndarray<nb::numpy, int64_t const, nb::ndim<1>>(
                  r->parameterGeneration.data(), {r->parameterGeneration.size()}, owner));
    return d;
  }

  struct Scripts {
    ScriptSnapshot acting;
    ScriptSnapshot teacher;
  };
  mochi::Guarded<Scripts> _scripts;
  std::unique_ptr<Collector> _collector;
  std::vector<std::string> _metricReduce;
  std::vector<std::string> _curriculumGlobals;
  std::vector<std::string> _evaluationContext;
  int _observationDim = 0;
  int _recordDim = 0;
  int _criticDim = 0;
  int _actionDim = 0;
  uint64_t _envResetSeed = 0;
  int _physicsHz = 0;
  int _controlHz = 0;
  std::string _bot;
  /* The config the collector was built from. */
  LabConfig _config;
  /* Between Start and the next window or stream: the evaluation's episodes popped so far. */
  bool _evaluating = false;
  std::vector<EvalEpisode> _evalEpisodes;
};

} // namespace

NB_MODULE(superdex_lab_py, m) {
  nb::exception<LabError> const labError(m, "Error", PyExc_RuntimeError);
  m.def(
      "list_kinds",
      [] { return KindNamesText(Kinds()); },
      "Registered native kinds as JSON; loads no lab, scene or engine.");
  m.def(
      "engine_defaults",
      &EngineDefaults,
      nb::arg("lab_path"),
      nb::arg("variant") = kTrainVariant,
      nb::call_guard<nb::gil_scoped_release>());
  m.attr("RUNNING") = static_cast<int>(TaskOutcome::Running);
  m.attr("SUCCESS") = static_cast<int>(TaskOutcome::Success);
  m.attr("TIME_LIMIT") = static_cast<int>(TaskOutcome::TimeLimit);
  m.attr("NONFINITE") = static_cast<int>(TaskOutcome::NonFinite);
  m.attr("FAILURE") = static_cast<int>(TaskOutcome::Failure);
  m.attr("DRIVER_POLICY") = static_cast<int>(Driver::Policy);
  {
    nb::list edges;
    for (double const edge : kCappedResidualEdges) {
      edges.append(edge);
    }
    m.attr("CAPPED_RESIDUAL_EDGES") = nb::tuple(edges);
  }
  m.attr("DRIVER_EXPERT") = static_cast<int>(Driver::Expert);
  m.attr("DRIVER_SCRIPTED") = static_cast<int>(Driver::Scripted);
  m.attr("DRIVER_REPLAY") = static_cast<int>(Driver::Replay);
#if MOCHI_INTERNAL
  BindInternal(m);
#endif // MOCHI_INTERNAL
  m.def("limit_log_repeats", &LimitLogRepeats, nb::arg("repeats"));
  m.def("take_suppressed_logs", [] {
    std::vector<std::tuple<std::string, int, int64_t, std::string>> taken;
    for (SuppressedLogs& site : TakeSuppressedLogs()) {
      taken.emplace_back(std::move(site.file), site.line, site.count, std::move(site.message));
    }
    return taken;
  });
  m.def(
      "pose_pools",
      [](std::optional<std::vector<std::string>> argv) {
        if (!argv) {
          argv = nb::cast<std::vector<std::string>>(nb::module_::import_("sys").attr("argv"));
        }
        std::vector<char const*> args;
        for (std::string const& arg : *argv) {
          args.push_back(arg.c_str());
        }
        nb::gil_scoped_release const release;
        // On a thread of its own: superdex_pose_pools binds its thread to the Mochi context it
        // creates, and this one may already be bound to another.
        int code = 1;
        std::exception_ptr failure;
        std::thread{[&] {
          try {
            code = RunPosePools(static_cast<int>(args.size()), args.data());
          } catch (...) {
            failure = std::current_exception();
          }
        }}.join();
        if (failure) {
          std::rethrow_exception(failure);
        }
        return code;
      },
      nb::arg("argv") = nb::none());

  nb::class_<PyMlpPolicy>(m, "MlpPolicy")
      .def(
          nb::new_(&PyMlpPolicy::Make),
          nb::arg("inputs"),
          nb::arg("outputs"),
          nb::arg("layers"),
          nb::arg("obs_mean") = std::vector<float>{},
          nb::arg("obs_std") = std::vector<float>{},
          nb::arg("scale") = std::vector<float>{},
          nb::arg("offset") = std::vector<float>{},
          nb::arg("squash") = "none",
          nb::arg("std") = nb::none(),
          nb::arg("input_signatures") = std::vector<std::string>{},
          nb::arg("obs_clip") = 0.0f,
          "An MLP policy from its arrays, as a .superdex_policy of the same contents loads, for "
          "set_policy without a file: (name, width) inputs and outputs, (weight [out, in] float32, "
          "bias, activation) layers, optional obs_mean/obs_std and obs_clip (> 0 clamps normalized "
          "observations to [-obs_clip, +obs_clip]), std as (kind, min, max), and each input's "
          "signature (Collector.observation_signatures; none past the list's end), which the "
          "policy check matches as a file input's.");

  nb::class_<PyExplorationConfig>(
      m, "ExplorationConfig", "Action exploration and sampling settings for a Collector policy.")
      .def_ro_static("MAX_NOISE_HOLD", &CollectorPolicy::kMaxNoiseHold)
      .def(
          "__init__",
          [](PyExplorationConfig* self,
             bool sample,
             std::vector<float> actionStd,
             std::vector<float> tanhScale,
             std::vector<float> tanhOffset,
             int noiseHoldMax,
             float noiseHoldZeta) {
            new (self) PyExplorationConfig{
                .sample = sample,
                .actionStd = std::move(actionStd),
                .tanhScale = std::move(tanhScale),
                .tanhOffset = std::move(tanhOffset),
                .noiseHoldMax = noiseHoldMax,
                .noiseHoldZeta = noiseHoldZeta,
            };
          },
          nb::kw_only(),
          nb::arg("sample") = false,
          nb::arg("action_std") = std::vector<float>{},
          nb::arg("tanh_scale") = std::vector<float>{},
          nb::arg("tanh_offset") = std::vector<float>{},
          nb::arg("noise_hold_max") = 1,
          nb::arg("noise_hold_zeta") = 2.0f)
      .def_ro("sample", &PyExplorationConfig::sample)
      .def_prop_ro(
          "action_std", [](PyExplorationConfig const& self) { return FloatTuple(self.actionStd); })
      .def_prop_ro(
          "tanh_scale", [](PyExplorationConfig const& self) { return FloatTuple(self.tanhScale); })
      .def_prop_ro(
          "tanh_offset",
          [](PyExplorationConfig const& self) { return FloatTuple(self.tanhOffset); })
      .def_ro("noise_hold_max", &PyExplorationConfig::noiseHoldMax)
      .def_ro("noise_hold_zeta", &PyExplorationConfig::noiseHoldZeta);

  nb::class_<PyTeacherConfig>(
      m, "TeacherConfig", "Teacher labeling and mixing settings for a Collector policy.")
      .def(
          "__init__",
          [](PyTeacherConfig* self,
             std::optional<std::string> policyPath,
             double expertFraction,
             double episodeFraction) {
            new (self) PyTeacherConfig{
                .policyPath = std::move(policyPath),
                .expertFraction = expertFraction,
                .episodeFraction = episodeFraction,
            };
          },
          nb::arg("policy_path") = nb::none(),
          nb::kw_only(),
          nb::arg("expert_fraction") = 0.0,
          nb::arg("episode_fraction") = 0.0)
      .def_ro("policy_path", &PyTeacherConfig::policyPath)
      .def_ro("expert_fraction", &PyTeacherConfig::expertFraction)
      .def_ro("episode_fraction", &PyTeacherConfig::episodeFraction);

  nb::class_<PyCollectorPolicy>(
      m,
      "CollectorPolicy",
      "Typed policy specification for `Collector.set_policy(policy, *, version=0)`.")
      .def(
          "__init__",
          [](PyCollectorPolicy* self,
             std::optional<std::string> policyPath,
             std::optional<PyMlpPolicy> mlp,
#if MOCHI_INTERNAL
             nb::object batchedObj,
#endif
             std::optional<PyExplorationConfig> exploration,
             std::optional<PyTeacherConfig> teacher) {
            PyCollectorPolicy out;
            out.spec.policyPath = std::move(policyPath);
            out.spec.mlp = std::move(mlp);
#if MOCHI_INTERNAL
            if (!batchedObj.is_none()) {
              if (!nb::isinstance<PyBatchedPolicy>(batchedObj)) {
                throw nb::type_error("batched must be a BatchedPolicy or None");
              }
              out.spec.batched = nb::cast<PyBatchedPolicy const&>(batchedObj).Policy();
              out.batchedObj = std::move(batchedObj);
            }
#endif
            if (exploration) {
              out.spec.exploration = std::move(*exploration);
            }
            if (teacher) {
              out.spec.teacher = std::move(*teacher);
            }
            new (self) PyCollectorPolicy(std::move(out));
          },
          nb::arg("policy_path") = nb::none(),
          nb::kw_only(),
          nb::arg("mlp") = nb::none(),
#if MOCHI_INTERNAL
          nb::arg("batched").none() = nb::none(),
#endif
          nb::arg("exploration") = nb::none(),
          nb::arg("teacher") = nb::none())
      .def_prop_rw(
          "policy_path",
          [](PyCollectorPolicy const& self) { return self.spec.policyPath; },
          [](PyCollectorPolicy& self, std::optional<std::string> path) {
            self.spec.policyPath = std::move(path);
          })
      .def_prop_rw(
          "mlp",
          [](PyCollectorPolicy const& self) { return self.spec.mlp; },
          [](PyCollectorPolicy& self, std::optional<PyMlpPolicy> mlp) {
            self.spec.mlp = std::move(mlp);
          })
#if MOCHI_INTERNAL
      .def_prop_rw(
          "batched",
          [](PyCollectorPolicy const& self) -> nb::object { return self.batchedObj; },
          [](PyCollectorPolicy& self, std::optional<nb::object> obj) {
            if (!obj || obj->is_none()) {
              self.spec.batched.reset();
              self.batchedObj = nb::none();
              return;
            }
            if (!nb::isinstance<PyBatchedPolicy>(*obj)) {
              throw nb::type_error("batched must be a BatchedPolicy or None");
            }
            self.spec.batched = nb::cast<PyBatchedPolicy const&>(*obj).Policy();
            self.batchedObj = std::move(*obj);
          })
#endif
      .def_prop_rw(
          "exploration",
          [](PyCollectorPolicy const& self) -> PyExplorationConfig {
            return self.spec.exploration;
          },
          [](PyCollectorPolicy& self, PyExplorationConfig cfg) {
            self.spec.exploration = std::move(cfg);
          },
          nb::rv_policy::copy)
      .def_prop_rw(
          "teacher",
          [](PyCollectorPolicy const& self) -> PyTeacherConfig { return self.spec.teacher; },
          [](PyCollectorPolicy& self, PyTeacherConfig cfg) { self.spec.teacher = std::move(cfg); },
          nb::rv_policy::copy);

  nb::class_<PyCollector>(m, "Collector")
      .def(
          nb::init<
              std::string const&,
              int,
              uint64_t,
              std::optional<std::vector<std::string>> const&,
              std::string const&,
              bool,
              std::string const&,
              bool>(),
          nb::arg("lab_path"),
          nb::arg("threads"),
          nb::arg("seed") = 0,
          nb::arg("record") = nb::none(),
          nb::kw_only(),
          nb::arg("variant") = kTrainVariant,
          nb::arg("cameras") = false,
          nb::arg("dr_values") = "",
          nb::arg("dr_values_cycle") = false,
          nb::call_guard<nb::gil_scoped_release>(),
          "Collect episodes from the envs of the lab file `lab_path`.\n\n"
          "`cameras` (default False): also run the bot scene's cameras that have a capture clock "
          "(a delay line setting when each image is captured; see `LabConfig::cameras`).\n"
          "`dr_values` (default none): a robotics DREpisodeList file whose entries give each "
          "episode's DR values in place of drawing them, startup values included (an env is built "
          "for each episode that needs other startup values; training needs logical training "
          "streams); `dr_values_cycle` (default False): episode e takes the entry of index e mod "
          "the list's size (see `LabConfig::drValues`, `LabConfig::drValuesCycle`).")
      .def(
          "set_policy",
          &PyCollector::SetCollectorPolicy,
          nb::arg("policy"),
          nb::kw_only(),
          nb::arg("version") = 0,
          "Set the policy the envs act with from a typed `CollectorPolicy` specification.")
      .def(
          "set_policy",
          &PyCollector::SetPolicy,
          nb::arg("policy_path") = nb::none(),
          nb::arg("action_std") = std::vector<float>{},
          nb::arg("expert_fraction") = 0.0,
          nb::arg("version") = 0,
          nb::arg("sample") = false,
          nb::arg("teacher_policy") = nb::none(),
          nb::arg("mlp").none() = nb::none(),
#if MOCHI_INTERNAL
          nb::arg("batched").none() = nb::none(),
#endif
          nb::arg("teacher_episode_fraction") = 0.0,
          nb::arg("tanh_scale") = std::vector<float>{},
          "Set the policy the envs act with:\n"
          "- a policy file `policy_path` (`.superdex_policy` or scripted);\n"
          "- an in-memory MLP `mlp`;\n"
#if MOCHI_INTERNAL
          "- a `BatchedPolicy` `batched`.\n"
#endif
          "Giving a file and `mlp` raises. `action_std` is noise on the policy's action means, in "
          "physical action units, except for policy-driven decisions with `tanh_scale` (one per "
          "action, for a policy whose means are `tanh_scale * tanh(u)`), where it is in pre-tanh "
          "units. Mixed expert and scripted actions still get additive physical noise; whole "
          "teacher episodes (`teacher_episode_fraction`: the share of training episodes "
          "`teacher_policy`, which takes the same file types, drives end to end) get none. "
          "`sample=True` uses the MLP's own distribution and requires empty `action_std` and "
          "`tanh_scale`.")
      .def(
          "set_eval_envs",
          &PyCollector::SetEvaluationEnvs,
          nb::arg("envs"),
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "start",
          &PyCollector::Start,
          nb::arg("first_episode"),
          nb::arg("count"),
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "validate_eval_scoring",
          &PyCollector::ValidateEvalScoring,
          nb::arg("first_episode"),
          nb::arg("count"),
          "Check detailed scoring compatibility for these episode IDs before starting.")
      .def(
          "eval_summary",
          &PyCollector::EvalScores,
          "Score the episodes of the last `start` popped so far with superdex_eval's rules "
          "(eval_runner.h), as superdex_eval writes them: (summary, rows), JSON objects. The "
          "summary has episodes, successRate (the lab's successMetric above 0.5, else the "
          "Success outcome) with successWilson95, solver/cappedEpisodes and "
          "solver/severeEpisodes, and each metric's mean and median; one row per episode, by "
          "episode id, has its outcome, failure, decisions, solver stats, the selected lab's "
          "seed, and each metric reduced over its decisions as that lab reduces it. Raises "
          "when scored pool members have incompatible scoring rules.")
      .def(
          "set_globals",
          &PyCollector::SetGlobals,
          nb::arg("values"),
          nb::call_guard<nb::gil_scoped_release>(),
          "Set globals by name for the training windows that follow: each stream takes them at its first decision of the next window, mid-episode too; evaluations use the lab file's eval values. Refused while an operation is open.")
      .def(
          "global_names",
          [](PyCollector const& c) { return c.Get().GlobalNames(); },
          "The globals the envs read, in env-file order.")
      .def(
          "pool_curricula",
          [](PyCollector const& c,
             std::vector<double> values,
             std::vector<double> const& stepSums,
             int64_t commonStep,
             int64_t envs,
             int64_t previousCommonStep) {
            mochi::Error error;
            c.Get().PoolCurricula(values, stepSums, {previousCommonStep, commonStep, envs}, error);
            Check(error);
            return values;
          },
          nb::arg("values"),
          nb::arg("step_sums"),
          nb::arg("common_step"),
          nb::arg("envs"),
          nb::arg("previous_common_step"),
          "The curricula's pooled values (curriculum_names order) after a window from `values`: "
          "`step_sums` is [steps, curricula] row-major, each row the sum over all envs (all ranks) of "
          "the contributions of the episodes that ended at that step of the window. "
          "`previous_common_step` and `common_step` are decisions per env before and after collection.")
      .def(
          "open_stream",
          &PyCollector::OpenStream,
          nb::arg("first_episode"),
          nb::arg("envs"),
          nb::kw_only(),
          nb::arg("episode_stride") = 1,
          nb::arg("logical_streams") = 0,
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "start_window",
          &PyCollector::StartWindow,
          nb::arg("steps_per_env"),
          nb::arg("balance_from") = 0,
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "stop_window",
          &PyCollector::StopWindow,
          nb::call_guard<nb::gil_scoped_release>(),
          "End the open training window ragged: every stream ends after the decision it is taking, without catching up to the others; Complete reports admitted_decisions = decisions = the streams' decisions at the stop. False when no window is open, its Complete is queued, or it was already stopped.")
      .def(
          "window_decisions",
          &PyCollector::WindowDecisions,
          "Decisions taken so far in the open window or evaluation, without waiting.")
      .def(
          "pop_event",
          &PyCollector::PopEvent,
          nb::arg("timeout") = 600.0,
          "Return one record/Complete event or None on timeout. A signal or conversion failure closes the engine; incomplete operations must not be learned.")
      .def("close", &PyCollector::Close, nb::call_guard<nb::gil_scoped_release>())
      .def(
          "__enter__",
          [](PyCollector& c) -> PyCollector& { return c; },
          nb::rv_policy::reference_internal)
      .def(
          "__exit__",
          [](PyCollector& c, nb::handle, nb::handle, nb::handle) {
            nb::gil_scoped_release release;
            c.Close();
          },
          nb::arg("exc_type").none(),
          nb::arg("exc_value").none(),
          nb::arg("traceback").none())
      .def_prop_ro("env_reset_seed", &PyCollector::EnvResetSeed)
      .def_prop_ro("bot", &PyCollector::Bot)
      .def_prop_ro("evaluation_context", &PyCollector::EvaluationContext)
      .def_prop_ro("resolved_lab", &PyCollector::ResolvedLab)
      .def(
          "write_run_config",
          &PyCollector::WriteRun,
          nb::arg("stem"),
          nb::arg("provenance") = "{}",
          nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("physics_hz", &PyCollector::PhysicsHz)
      .def_prop_ro("control_hz", &PyCollector::ControlHz)
      .def_prop_ro("max_steps", [](PyCollector const& c) { return c.Get().MaxSteps(); })
      .def_prop_ro("closed", [](PyCollector const& c) { return c.Get().Closed(); })
      .def_prop_ro(
          "observation_names", [](PyCollector const& c) { return c.Get().ObservationNames(); })
      .def_prop_ro(
          "observation_widths", [](PyCollector const& c) { return c.Get().ObservationWidths(); })
      .def_prop_ro(
          "observation_signatures",
          [](PyCollector const& c) { return c.Get().ObservationSignatures(); })
      .def_prop_ro("record_names", [](PyCollector const& c) { return c.Get().RecordNames(); })
      .def_prop_ro("record_widths", [](PyCollector const& c) { return c.Get().RecordWidths(); })
      .def_prop_ro("critic_names", [](PyCollector const& c) { return c.Get().CriticNames(); })
      .def_prop_ro("critic_widths", [](PyCollector const& c) { return c.Get().CriticWidths(); })
      .def_prop_ro("action_names", [](PyCollector const& c) { return c.Get().ActionNames(); })
      .def_prop_ro("action_widths", [](PyCollector const& c) { return c.Get().ActionWidths(); })
      .def_prop_ro("reward_names", [](PyCollector const& c) { return c.Get().Spec().rewards; })
      .def_prop_ro("metric_names", [](PyCollector const& c) { return c.Get().Spec().metrics; })
      .def_prop_ro(
          "images",
          [](PyCollector const& c) {
            nb::list images;
            for (ImageSpec const& image : c.Get().Spec().images) {
              nb::dict entry;
              entry["name"] = image.name;
              entry["camera"] = image.camera;
              entry["width"] = image.width;
              entry["height"] = image.height;
              entry["history"] = image.history;
              images.append(entry);
            }
            return images;
          },
          "The lab's camera images in its order (EnvSpec::images), each a dict of its name (a "
          "learner's observation group), camera, width and height after the image transform, and "
          "frame history; empty for a lab without images.")
      .def_prop_ro(
          "curriculum_names", [](PyCollector const& c) { return c.Get().Spec().curricula; })
      .def_prop_ro("metric_reduce", &PyCollector::MetricReduce)
      .def_prop_ro("curriculum_globals", &PyCollector::CurriculumGlobals)
      .def_prop_ro(
          "global_defaults", [](PyCollector const& c) { return c.Get().Spec().globalDefaults; });
}
