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

// Drives a lab file's envs in C++ alone, without Python or torch: the inner loop for C++ component
// work. superdex_eval scores a policy; superdex_record_episodes records episodes to view as .rrd.
//
// superdex_lab_cli collect --lab LAB.superdex_lab [--variant train] [--threads 8] [--envs 64]
// [--steps-per-env 24]
//     [--windows 5] [--policy random|zero|POLICY.superdex_policy] [--action-std S] [--seed 1]
//     [--consecutive-decisions 8]
//   Runs collector windows in which every env takes --steps-per-env decisions, on --threads
//   threads, and prints a JSON line per window: its wall seconds, decisions, env steps per second,
//   simulated seconds, the real-time multiple (simulated seconds summed over all envs per wall
//   second; also per thread) and the outcomes of the episodes that ended in it. The first window
//   also builds the envs, so a last line sums the windows after it. --consecutive-decisions sets
//   the most decisions a worker takes in a row on one env (CollectorScheduling).
// superdex_lab_cli step --lab LAB.superdex_lab [--variant train] [--episode 0] [--steps K]
// [--policy ...] [--actions ACTIONS.f32|-]
//     [--action-std S] [--seed 1] [--features NAME,...] [--bank BANK.superdex_framebank
//     [--bank-episode E] [--frame F]] [--dr-values DR.json]
//   --seed seeds only the noise step adds to the policy's actions (--action-std, or --policy
//   random), and step warns when it is given with no noise; the episode's own draws come from
//   --episode and the lab's seed (superdex_eval's --seed sets that).
//   Runs episode --episode in one env for up to K decisions (default: until it ends) and prints a
//   JSON line after the reset and after each decision with the chosen observation or record
//   features (default: all of them), then one with the episode's outcome. With --bank the episode
//   resumes from frame F (default 0) of bank episode E (default 0) of the frame bank instead (see
//   TaskEnv::Reset), and a first JSON line gives the frame and the largest differences between the
//   restored state and the recorded one. The resume binds the bank without skipPoseDr, so
//   the lab's pose DR (e.g. joint offsets) is applied after it and shows in the differences. With
//   --dr-values the episode takes its DR values from DR.json, a robotics DREpisodeList (see
//   LabConfig::drValues), instead of drawing them. --actions - reads the action rows from stdin,
//   one JSON array per line, and prints each step as it is taken, for a driver that closes the
//   loop.
// superdex_lab_cli frames --lab LAB.superdex_lab [--variant train] --bank BANK.superdex_framebank
// --bank-episode E
//     --out ROWS.f32
//   Resumes episode 0 from each frame of bank episode E in turn, without stepping, and writes a
//   row per frame: the observation then the record features (raw float32), e.g. the observations
//   of demo states for BC. Prints one JSON line: {"observation": [{"name": name, "width": width},
//   ...], "action": [...], "record": [...], "rows": N}; a feature that reads entry options other
//   than the defaults also has its "signature" (Features::signatures).
// superdex_lab_cli dump --lab LAB.superdex_lab [--variant train]
//   Prints the variant's resolved config (DumpLabConfig): a lab file of every field, defaults
//   included, with the variant applied and its paths absolute, which loads back as `train`.
// superdex_lab_cli files --lab LAB.superdex_lab [--variant train]
//   Builds one env of the variant and prints the files it read, one absolute path a line
//   (TaskEnv::InputFiles): what a copy of the lab elsewhere needs, at the same relative paths.
// superdex_lab_cli resets --lab LAB.superdex_lab [--variant train] [--episode 0] [--count 1]
//     [--rebuild-every K] [--out quiet]
//   Runs only the resets of episodes episode..episode+count-1, building the env again every K
//   episodes (its startup DR drawn for that chunk's first episode), and prints a JSON row per
//   reset, then a summary row: the draws histogram and tail, exhausts, the redraw causes, resets
//   with a projected draw, kept projections under 2 mm, and the projection shift. With --out (any
//   value) only the rows of changed resets (a redraw, a projection or an exhaust) are printed.
// superdex_lab_cli engine-defaults --lab LAB.superdex_lab [--variant train] [--out FILE.json]
//   Builds one env of the variant with its DR at nominal (NominalConfig) and prints, or writes to
//   FILE.json, its engine values as a flat JSON table sorted by key, each with its value, source
//   and the lab field or randomize_field family that sets it (EngineSettings). Run it on a run's
//   resolved.superdex_lab for the engine values its files give.
//
// superdex_lab_cli --list-kinds
//   Prints the registered kind names as JSON, without loading a lab.
//
// --policy: `random` (the default) and `zero` act with zero actions, POLICY.superdex_policy with
// that policy's deterministic actions. --action-std adds Gaussian noise of that physical standard
// deviation to every action value: 1 by default for `random`, 0 otherwise.
//
// --globals eval|default (every command): the globals start at the lab's eval values (the default),
// or at their defaults, where training starts (see ApplyGlobals); `collect`'s training windows
// start them at their defaults either way. Every command prints its lab, variant and globals to
// stderr.
//
// Mochi's log (the setup's lines, such as each slot's built controllers) goes to stderr, so stdout
// holds only the commands' output.
//
// Exits 0 on success, 1 on failure and 2 for bad flags.

#include <superdex_lab/collector.h>
#include <superdex_lab/engine_settings.h>
#include <superdex_lab/env.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/policy_check.h>
#include <superdex_lab/reset_sampler.h>
#include <superdex_lab/run_config.h>
#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include "util/flags.h"

#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/domain_randomization/random.h>

#include <superdex_recorder/episode_restorer.h>
#include <superdex_recorder/frame_bank.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

using Clock = std::chrono::steady_clock;

// The action noise of `step`: Derive(EpisodeSeed(seed, episode), key, step).
constexpr std::string_view kStepNoiseKey = "cli/step_noise";

struct Options {
  std::string lab;
  std::string variant = kTrainVariant;
  std::string globals = kGlobalsEval;
  int threads = 8;
  int envs = 64;
  int stepsPerEnv = 24;
  int windows = 5;
  std::string policy = "random";
  std::optional<double> actionStd;
  uint64_t seed = 1;
  bool seedGiven = false;
  int64_t episode = 0;
  std::optional<int> steps;
  std::vector<std::string> features;
  std::string out;
  std::string bank;
  int64_t frame = 0;
  int64_t bankEpisode = 0;
  std::string drValues;
  // step: actions to take, float32 rows of the action width (`-`: JSON rows from stdin), instead
  // of the policy's.
  std::string actions;
  /// `resets`: how many episodes' resets to run, and how often to build the env again (its startup
  /// DR drawn for the chunk's first episode), so the sample spans the startup draws too.
  int resetCount = 1;
  int rebuildEvery = 1000000000;
  int consecutiveDecisions = 8;
  std::string format = "table";
};

double Since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Sets the option of `flag`; false for a value that does not parse or is out of range.
bool SetOption(std::string_view flag, std::string const& value, Options& options) {
  char const* const end = value.data() + value.size();
  auto const whole = [&](auto& out) {
    auto const [at, error] = std::from_chars(value.data(), end, out);
    return error == std::errc{} && at == end;
  };
  int64_t number = 0;
  auto const count = [&](int& out, int min) {
    if (!whole(number) || number < min || number > 1'000'000'000) {
      return false;
    }
    out = static_cast<int>(number);
    return true;
  };
  if (flag == "--lab") {
    options.lab = value;
  } else if (flag == "--variant") {
    options.variant = value;
  } else if (flag == "--globals") {
    options.globals = value;
    return value == kGlobalsEval || value == kGlobalsDefault;
  } else if (flag == "--threads") {
    return count(options.threads, 1);
  } else if (flag == "--envs") {
    return count(options.envs, 1);
  } else if (flag == "--steps-per-env") {
    return count(options.stepsPerEnv, 1);
  } else if (flag == "--windows") {
    return count(options.windows, 1);
  } else if (flag == "--consecutive-decisions") {
    return count(options.consecutiveDecisions, 1);
  } else if (flag == "--steps") {
    return count(options.steps.emplace(), 0);
  } else if (flag == "--count") {
    return count(options.resetCount, 1);
  } else if (flag == "--rebuild-every") {
    return count(options.rebuildEvery, 1);
  } else if (flag == "--policy") {
    options.policy = value;
  } else if (flag == "--action-std") {
    char* parsed = nullptr;
    double const noiseStd = std::strtod(value.c_str(), &parsed);
    if (value.empty() || parsed != end || !(noiseStd >= 0.0) || !(noiseStd < 1e30)) {
      return false;
    }
    options.actionStd = noiseStd;
  } else if (flag == "--seed") {
    options.seedGiven = true;
    return whole(options.seed);
  } else if (flag == "--episode") {
    return whole(options.episode) && options.episode >= 0;
  } else if (flag == "--features") {
    std::stringstream names{value};
    for (std::string name; std::getline(names, name, ',');) {
      options.features.push_back(name);
    }
  } else if (flag == "--bank") {
    options.bank = value;
  } else if (flag == "--format") {
    options.format = value;
    return value == "table" || value == "json";
  } else if (flag == "--frame") {
    return whole(options.frame) && options.frame >= 0;
  } else if (flag == "--bank-episode") {
    return whole(options.bankEpisode) && options.bankEpisode >= 0;
  } else if (flag == "--out") {
    options.out = value;
  } else if (flag == "--actions") {
    options.actions = value;
  } else if (flag == "--dr-values") {
    options.drValues = value;
  }
  return true;
}

bool Load(Options const& options, LabConfig& config) {
  std::string detail;
  if (!LoadLabFile(options.lab, options.variant, config, detail)) {
    MOCHI_LOG_ERROR("superdex_lab_cli: %s", detail.c_str());
    return false;
  }
  if (!ApplyGlobals(options.globals, config)) {
    MOCHI_LOG_ERROR("superdex_lab_cli: --globals is neither eval nor default");
    return false;
  }
  std::fprintf(
      stderr,
      "superdex_lab_cli: %s, variant %s, globals at their %s values\n",
      options.lab.c_str(),
      options.variant.c_str(),
      options.globals.c_str());
  mochi::Error error;
  LoadDrValues(options.drValues, config, error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("superdex_lab_cli: %s", error.ToString().c_str());
    return false;
  }
  return true;
}

picojson::value Describe(Features const& features) {
  picojson::array out;
  for (std::size_t i = 0; i < features.names.size(); ++i) {
    picojson::object feature{
        {"name", picojson::value{features.names[i]}},
        {"width", picojson::value{static_cast<double>(features.widths[i])}}};
    if (std::string const signature = features.Signature(i); !signature.empty()) {
      feature.emplace("signature", picojson::value{signature});
    }
    out.emplace_back(std::move(feature));
  }
  return picojson::value{out};
}

// A policy of `spec`'s features whose one layer outputs zeros.
std::unique_ptr<MlpPolicy> ZeroPolicy(EnvSpec const& spec, std::string& error) {
  picojson::array const row(spec.observation.Dim(), picojson::value{0.0});
  picojson::object const policy{
      {"inputs", Describe(spec.observation)},
      {"outputs", Describe(spec.action)},
      {"layers",
       picojson::value{picojson::array{picojson::value{picojson::object{
           {"weight", picojson::value{picojson::array(spec.action.Dim(), picojson::value{row})}},
           {"bias",
            picojson::value{picojson::array(spec.action.Dim(), picojson::value{0.0})}}}}}}}};
  return MlpPolicy::Parse(picojson::value{policy}.serialize(), error);
}

// The acting policy for `spec`, checked against its features; null after logging why.
std::shared_ptr<MlpPolicy const> LoadPolicy(Options const& options, EnvSpec const& spec) {
  std::string detail;
  std::unique_ptr<MlpPolicy> policy = options.policy == "random" || options.policy == "zero"
      ? ZeroPolicy(spec, detail)
      : MlpPolicy::Load(options.policy, detail);
  mochi::Error error;
  if (policy != nullptr) {
    CheckPolicy(*policy, spec.observation, spec.action, error);
  }
  if (policy == nullptr || !error.IsOK()) {
    MOCHI_LOG_ERROR(
        "superdex_lab_cli: policy %s: %s%s",
        options.policy.c_str(),
        detail.c_str(),
        error.ToString().c_str());
    return nullptr;
  }
  return policy;
}

double ActionStd(Options const& options) {
  return options.actionStd.value_or(options.policy == "random" ? 1.0 : 0.0);
}

/* The next row of `--actions -`: one JSON array of finite numbers per stdin line, nothing but
   whitespace after it; false at the end of input or for an empty or malformed row (logged). */
bool ReadStdinAction(int width, std::size_t index, std::vector<float>& action) {
  std::string line;
  if (!std::getline(std::cin, line)) {
    return false;
  }
  if (line.empty()) {
    MOCHI_LOG_ERROR("superdex_lab_cli: --actions row %zu is an empty line", index);
    return false;
  }
  picojson::value row;
  std::istringstream stream{line};
  if (!picojson::parse(row, stream).empty() || !row.is<picojson::array>() ||
      std::cmp_not_equal(row.get<picojson::array>().size(), width)) {
    MOCHI_LOG_ERROR("superdex_lab_cli: --actions row %zu needs %d values", index, width);
    return false;
  }
  stream >> std::ws;
  if (stream.peek() != std::char_traits<char>::eof()) {
    MOCHI_LOG_ERROR("superdex_lab_cli: --actions row %zu has text after its JSON array", index);
    return false;
  }
  action.clear();
  for (picojson::value const& element : row.get<picojson::array>()) {
    if (!element.is<double>() || !std::isfinite(static_cast<float>(element.get<double>()))) {
      MOCHI_LOG_ERROR("superdex_lab_cli: --actions row %zu needs finite numbers", index);
      return false;
    }
    action.push_back(static_cast<float>(element.get<double>()));
  }
  return true;
}

std::string Outcomes(std::span<int64_t const> counts) {
  std::string out = "{";
  for (std::size_t outcome = 1; outcome < counts.size(); ++outcome) {
    out += (outcome > 1 ? ", \"" : "\"") +
        std::string{ToString(static_cast<TaskOutcome>(outcome))} +
        "\": " + std::to_string(counts[outcome]);
  }
  return out + "}";
}

int Collect(Options const& options, LabKinds const& kinds) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
  Clock::time_point const start = Clock::now();
  mochi::Error error;
  std::unique_ptr<Collector> const collector =
      Collector::Create(std::move(config), kinds, options.threads, options.seed, error);
  if (collector == nullptr) {
    MOCHI_LOG_ERROR("superdex_lab_cli: %s", error.ToString().c_str());
    return 1;
  }
  std::shared_ptr<MlpPolicy const> policy = LoadPolicy(options, collector->Spec());
  if (policy == nullptr) {
    return 1;
  }
  double const noiseStd = ActionStd(options);
  collector->SetScheduling({.consecutiveDecisions = options.consecutiveDecisions}, error);
  collector->OpenStream(0, options.envs, error);
  collector->SetPolicy(
      {.mlp = std::move(policy),
       .actionStd = noiseStd > 0.0 ? std::vector<float>(collector->Spec().action.Dim(), noiseStd)
                                   : std::vector<float>{}},
      error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("superdex_lab_cli: %s", error.ToString().c_str());
    return 1;
  }
  std::printf("{\"startupSeconds\": %.4f}\n", Since(start));
  double steadySeconds = 0.0;
  double steadySimSeconds = 0.0;
  int64_t steadyDecisions = 0;
  std::array<int64_t, 5> steadyOutcomes{};
  for (int window = 0; window < options.windows && error.IsOK(); ++window) {
    Clock::time_point const begin = Clock::now();
    (void)collector->StartWindow(options.stepsPerEnv, error);
    std::optional<CollectorComplete> complete;
    while (error.IsOK() && !complete) {
      std::unique_ptr<CollectorEvent> const event = collector->Pop(std::chrono::seconds{1}, error);
      if (event != nullptr && event->complete) {
        complete = event->complete;
      }
    }
    if (!error.IsOK() || complete->status != CollectorStatus::Complete) {
      MOCHI_LOG_ERROR(
          "superdex_lab_cli: window %d did not complete: %s%s",
          window,
          error.ToString().c_str(),
          complete ? complete->failure.c_str() : "");
      return 1;
    }
    double const seconds = Since(begin);
    double const realTime = complete->advancedSeconds / seconds;
    std::printf(
        "{\"window\": %d, \"threads\": %d, \"envs\": %d, \"seconds\": %.4f, \"decisions\": %lld, "
        "\"envStepsPerSecond\": %.1f, \"simSeconds\": %.3f, \"realTimeMultiple\": %.2f, "
        "\"realTimeMultiplePerThread\": %.2f, \"outcomes\": %s}\n",
        window,
        options.threads,
        options.envs,
        seconds,
        static_cast<long long>(complete->decisions),
        static_cast<double>(complete->decisions) / seconds,
        complete->advancedSeconds,
        realTime,
        realTime / options.threads,
        Outcomes(complete->outcomeCounts).c_str());
    std::fflush(stdout);
    if (window > 0) {
      steadySeconds += seconds;
      steadySimSeconds += complete->advancedSeconds;
      steadyDecisions += complete->decisions;
      std::transform(
          steadyOutcomes.begin(),
          steadyOutcomes.end(),
          complete->outcomeCounts.begin(),
          steadyOutcomes.begin(),
          std::plus{});
    }
  }
  if (options.windows > 1) {
    std::printf(
        "{\"steadyWindows\": %d, \"threads\": %d, \"envs\": %d, \"seconds\": %.4f, "
        "\"decisions\": %lld, \"envStepsPerSecond\": %.1f, \"envStepsPerSecondPerThread\": %.1f, "
        "\"simSeconds\": %.3f, \"realTimeMultiple\": %.2f, \"outcomes\": %s}\n",
        options.windows - 1,
        options.threads,
        options.envs,
        steadySeconds,
        static_cast<long long>(steadyDecisions),
        static_cast<double>(steadyDecisions) / steadySeconds,
        static_cast<double>(steadyDecisions) / steadySeconds / options.threads,
        steadySimSeconds,
        steadySimSeconds / steadySeconds,
        Outcomes(steadyOutcomes).c_str());
  }
  return 0;
}

// A feature `step` prints: its values' offset in the observation or the record row.
struct Column {
  std::string name;
  bool record = false;
  int offset = 0;
  int width = 0;
};

std::optional<Column> FindColumn(EnvSpec const& spec, std::string const& name) {
  for (bool const record : {false, true}) {
    Features const& features = record ? spec.record : spec.observation;
    int offset = 0;
    for (std::size_t i = 0; i < features.names.size(); ++i) {
      if (features.names[i] == name) {
        return Column{
            .name = name, .record = record, .offset = offset, .width = features.widths[i]};
      }
      offset += features.widths[i];
    }
  }
  return std::nullopt;
}

// The values of `values`, a Mochi vector or quaternion or a vector of reals, as doubles.
template <typename Values>
std::vector<double> Doubles(Values const& values) {
  return {std::begin(values), std::end(values)};
}

// Resumes episode `options.episode` of `env` from frame `options.frame` of the bank
// `options.bank`, and prints the frame with the largest differences between the env's restored
// state and the recorded one.
void ResumeFromBank(Options const& options, TaskEnv& env, mochi::Error& error) {
  std::shared_ptr<superdex::recorder::FrameBank const> const bank =
      superdex::recorder::LoadFrameBank(options.bank, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      std::cmp_greater_equal(options.bankEpisode, bank->episodes.size()) ||
          std::cmp_greater_equal(options.frame, bank->episodes[options.bankEpisode].frames.size()),
      error,
      "the bank has no such frame");
  MOCHI_ERROR_RETURN(error);
  env.Reset(options.episode, *bank, options.bankEpisode, options.frame, error);
  // Binds the bank as the env does, to find each bank actor's scene actor.
  auto const restorer =
      superdex::recorder::EpisodeRestorer::Create(env.PhysicsScene(), bank, error);
  MOCHI_ERROR_RETURN(error);
  std::vector<superdex::recorder::RecordedActor> const& bound = restorer->GetActors();
  superdex::recorder::BankEpisode const& episode = bank->episodes[options.bankEpisode];
  // Largest absolute difference between `now` and row `row` of `recorded`, as wide as `now`.
  // Quaternions compare up to sign.
  auto const largest = [](std::vector<double> const& now,
                          mochi::DynamicArray<mochi::real> const& recorded,
                          int64_t row,
                          bool quaternion,
                          double& out) {
    std::size_t const width = now.size();
    if (width == 0 || recorded.size() < width * static_cast<std::size_t>(row + 1)) {
      return;
    }
    mochi::real const* const r = recorded.data() + width * row;
    double same = 0.0;
    double flipped = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
      same = std::max(same, std::abs(now[i] - r[i]));
      flipped = std::max(flipped, std::abs(now[i] + r[i]));
    }
    out = std::max(out, quaternion ? std::min(same, flipped) : same);
  };
  double position = 0.0, rotation = 0.0, joint = 0.0, velocity = 0.0;
  for (std::size_t a = 0; a < bound.size(); ++a) {
    superdex::recorder::BankActor const& recorded = episode.actors[a];
    mochi::Actor const* const actor = env.PhysicsScene().GetActor(bound[a].handle);
    auto const row = static_cast<int64_t>(
        superdex::recorder::GetBankRow(recorded, static_cast<std::size_t>(options.frame)));
    mochi::TransformRT const root = actor->GetRootTransform();
    largest(Doubles(root.GetRotation().ToReal4()), recorded.rootRotations, row, true, rotation);
    if (recorded.isStatic || bound[a].type != mochi::ActorType::Rigid) {
      largest(Doubles(root.GetTranslation()), recorded.rootTranslations, row, false, position);
    } else {
      largest(
          Doubles(actor->GetCenterOfMassTransform(error).GetTranslation()),
          recorded.comTranslations,
          row,
          false,
          position);
      largest(
          Doubles(actor->GetLinearVelocity(error)),
          recorded.linearVelocities,
          row,
          false,
          velocity);
      largest(
          Doubles(actor->GetAngularVelocity(error)),
          recorded.angularVelocities,
          row,
          false,
          velocity);
    }
    if (!recorded.isStatic && bound[a].type == mochi::ActorType::Articulated) {
      std::vector<mochi::real> values(static_cast<std::size_t>(actor->GetNumDofs()));
      actor->GetArticulatedPose(mochi::Span<mochi::real>{values.data(), values.size()}, error);
      largest(Doubles(values), recorded.jointPositions, row, false, joint);
      actor->GetArticulatedJointVelocities(
          mochi::Span<mochi::real>{values.data(), values.size()}, error);
      largest(Doubles(values), recorded.jointVelocities, row, false, velocity);
    }
  }
  MOCHI_ERROR_RETURN(error);
  picojson::object const resumed{
      {"episode", picojson::value{options.bankEpisode}},
      {"frame", picojson::value{options.frame}},
      {"episode_frames", picojson::value{static_cast<int64_t>(episode.frames.size())}},
      {"max_position_error", picojson::value{position}},
      {"max_rotation_error", picojson::value{rotation}},
      {"max_joint_error", picojson::value{joint}},
      {"max_velocity_error", picojson::value{velocity}}};
  std::printf(
      "%s\n",
      picojson::value{picojson::object{{"resume", picojson::value{resumed}}}}.serialize().c_str());
}

/* A name -> count map as a JSON object. */
picojson::object CountsJson(std::map<std::string, int64_t> const& counts) {
  picojson::object o;
  for (auto const& [name, count] : counts) {
    o[name] = picojson::value{count};
  }
  return o;
}

/* Each reset depenetration task-object body's world position after the reset [mm]. */
picojson::value BodyPositionsJson(TaskEnv const& env, LabConfig const& config) {
  picojson::object o;
  if (!config.resetDepenetration || !config.resetDepenetration->bodies) {
    return picojson::value{o};
  }
  for (std::string const& name : *config.resetDepenetration->bodies) {
    mochi::Error error;
    mochi::Actor const* const actor = name == "robot" ? nullptr : env.FindActor(name, error);
    if (actor == nullptr || !error.IsOK()) {
      continue;
    }
    mochi::Real3 const p = actor->GetRootTransform().GetTranslation();
    o[name] = picojson::value{picojson::array{
        picojson::value{1000.0 * p[0]},
        picojson::value{1000.0 * p[1]},
        picojson::value{1000.0 * p[2]}}};
  }
  return picojson::value{o};
}

/* The reset depenetration's counters as JSON (TaskEnv::Depenetration). */
picojson::value DepenetrationJson(ResetDepenetrationStats const& d) {
  auto const mm = [](double m) {
    return std::isfinite(m) ? picojson::value{1000.0 * m} : picojson::value{};
  };
  picojson::object o{
      {"draws", picojson::value{static_cast<int64_t>(d.draws)}},
      {"bodyRedraws", picojson::value{static_cast<int64_t>(d.bodyRedraws)}},
      {"selfRedraws", picojson::value{static_cast<int64_t>(d.selfRedraws)}},
      {"projectedDraws", picojson::value{static_cast<int64_t>(d.projectedDraws)}},
      {"iterations", picojson::value{static_cast<int64_t>(d.iterations)}},
      {"shiftMm", mm(d.shift)},
      {"exhausted", picojson::value{d.exhausted}},
      {"bodyMinMm", mm(d.bodyMin)},
      {"selfMinMm", mm(d.selfMin)},
      {"selfAfterProjection", picojson::value{static_cast<int64_t>(d.selfAfterProjection)}},
      {"pushThroughStops", picojson::value{static_cast<int64_t>(d.pushThroughStops)}},
      {"uncertainSideStops", picojson::value{static_cast<int64_t>(d.uncertainSideStops)}},
      {"maxDepthStops", picojson::value{static_cast<int64_t>(d.maxDepthStops)}},
      {"pinchStops", picojson::value{static_cast<int64_t>(d.pinchStops)}},
      {"maxShiftStops", picojson::value{static_cast<int64_t>(d.maxShiftStops)}},
      {"boxStops", picojson::value{static_cast<int64_t>(d.boxStops)}},
      {"selfMeshStops", picojson::value{static_cast<int64_t>(d.selfMeshStops)}},
      {"minSideCosine",
       std::isfinite(d.minSideCosine) ? picojson::value{d.minSideCosine} : picojson::value{}},
      {"bodyDraw", picojson::value{static_cast<int64_t>(d.bodyDraw)}},
      {"selfAttempt", picojson::value{static_cast<int64_t>(d.selfAttempt)}},
      {"shiftVectorMm",
       picojson::value{picojson::array{
           picojson::value{1000.0 * d.shiftVector[0]},
           picojson::value{1000.0 * d.shiftVector[1]},
           picojson::value{1000.0 * d.shiftVector[2]}}}}};
  if (d.exhausted) {
    o["pair"] = picojson::value{d.pair};
    o["depthMm"] = mm(d.depth);
  }
  o["counterpartActed"] = picojson::value{d.counterpartActed};
  o["bodyMinBeforeMm"] = mm(d.bodyMinBefore);
  if (d.pairs > 0) {
    o["pairs"] = picojson::value{static_cast<int64_t>(d.pairs)};
    o["pairActed"] = picojson::value{d.pairActed};
    o["pairMinBeforeMm"] = mm(d.pairMinBefore);
    o["pairMinMm"] = mm(d.pairMin);
  }
  return picojson::value{o};
}

int RunStep(
    Options const& options,
    LabKinds const& kinds,
    LabConfig const& config,
    mochi::Context* context) {
  mochi::Error error;
  std::unique_ptr<Env> const env = TaskEnv::Create(context, config, kinds, options.episode, error);
  if (env == nullptr) {
    MOCHI_LOG_ERROR("superdex_lab_cli: %s", error.ToString().c_str());
    return 1;
  }
  EnvSpec const& spec = env->Spec();
  std::vector<std::string> names = options.features;
  if (names.empty()) {
    names = spec.observation.names;
    names.insert(names.end(), spec.record.names.begin(), spec.record.names.end());
  }
  std::vector<Column> columns;
  for (std::string const& name : names) {
    std::optional<Column> column = FindColumn(spec, name);
    if (!column) {
      MOCHI_LOG_ERROR(
          "superdex_lab_cli: %s is neither an observation nor a record feature", name.c_str());
      return 1;
    }
    columns.push_back(*column);
  }
  // Replayed and streamed rows act without a policy, so a lab whose policies read only camera
  // images (no observation features) can take them.
  std::shared_ptr<MlpPolicy const> policy;
  if (options.actions.empty()) {
    policy = LoadPolicy(options, spec);
    if (policy == nullptr) {
      return 1;
    }
  }
  double const noiseStd = ActionStd(options);
  if (std::string const warning =
          StepSeedWarning(options.seedGiven, noiseStd, !options.actions.empty());
      !warning.empty()) {
    MOCHI_LOG_WARNING("superdex_lab_cli: %s", warning.c_str());
  }
  bool const interactive = options.actions == "-";
  std::vector<float> rows;
  if (!options.actions.empty() && !interactive) {
    std::ifstream in{options.actions, std::ios::binary};
    in.seekg(0, std::ios::end);
    std::streamsize const bytes = in.tellg();
    in.seekg(0);
    // No policy is loaded for replayed rows, so a file without a row has nothing to act on.
    if (!in || bytes <= 0) {
      MOCHI_LOG_ERROR(
          "superdex_lab_cli: --actions %s is missing or holds no action rows",
          options.actions.c_str());
      return 1;
    }
    rows.resize(static_cast<std::size_t>(bytes) / sizeof(float));
    in.read(reinterpret_cast<char*>(rows.data()), bytes);
    if (!in || rows.size() % spec.action.Dim() != 0) {
      MOCHI_LOG_ERROR(
          "superdex_lab_cli: --actions %s is not rows of the action width",
          options.actions.c_str());
      return 1;
    }
  }
  std::vector<float> observation(spec.observation.Dim());
  std::vector<float> record(spec.record.Dim());
  std::vector<float> action(spec.action.Dim());
  std::vector<float> scratch;
  auto const print = [&](int step) {
    env->WriteObservation({observation.data(), observation.size()}, error);
    env->WriteRecord({record.data(), record.size()}, error);
    std::string line = "{\"step\": " + std::to_string(step);
    std::array<char, 32> number{};
    for (Column const& column : columns) {
      line += ", \"" + column.name + "\": [";
      float const* const values = (column.record ? record : observation).data() + column.offset;
      for (int i = 0; i < column.width; ++i) {
        // Stdin streaming prints float32 precision for its driver; file and policy runs keep
        // the six digits step comparisons expect.
        if (interactive) {
          std::snprintf(number.data(), number.size(), "%s%.9g", i > 0 ? ", " : "", values[i]);
        } else {
          std::snprintf(number.data(), number.size(), "%s%.6g", i > 0 ? ", " : "", values[i]);
        }
        line += number.data();
      }
      line += "]";
    }
    std::printf("%s}\n", line.c_str());
    std::fflush(stdout);
  };
  if (options.bank.empty()) {
    env->Reset(options.episode, error);
  } else {
    ResumeFromBank(options, static_cast<TaskEnv&>(*env), error);
  }
  if (error.IsOK()) {
    print(0);
  }
  for (int step = 0; error.IsOK() && !env->Done() && (!options.steps || step < *options.steps);
       ++step) {
    if (interactive) {
      if (std::cin.peek() == std::char_traits<char>::eof()) {
        break;
      }
      if (!ReadStdinAction(spec.action.Dim(), static_cast<std::size_t>(step), action)) {
        return 1;
      }
    } else if (!options.actions.empty()) {
      std::size_t const at = static_cast<std::size_t>(step) * action.size();
      if (at >= rows.size()) {
        break;
      }
      std::copy_n(rows.begin() + static_cast<std::ptrdiff_t>(at), action.size(), action.begin());
    } else {
      policy->Infer(
          {observation.data(), observation.size()}, {action.data(), action.size()}, scratch, error);
      uint64_t rng = superdex::robotics::Derive(
          EpisodeSeed(options.seed, options.episode), kStepNoiseKey, static_cast<uint64_t>(step));
      for (float& value : action) {
        value += static_cast<float>(noiseStd * superdex::robotics::Normal(rng));
      }
    }
    env->Step({action.data(), action.size()}, error);
    if (error.IsOK()) {
      print(step + 1);
    }
  }
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("superdex_lab_cli: step failed: %s", error.ToString().c_str());
    return 1;
  }
  TaskEpisodeResult const& result = env->Result();
  picojson::object const outcome{
      {"episode", picojson::value{options.episode}},
      {"outcome", picojson::value{env->Done() ? ToString(result.outcome) : "running"}},
      {"failure", picojson::value{result.failure}},
      {"steps", picojson::value{static_cast<int64_t>(result.steps)}}};
  picojson::object line = outcome;
  if (auto const depen = static_cast<TaskEnv&>(*env).Depenetration()) {
    line["resetDepenetration"] = DepenetrationJson(*depen);
  }
  std::printf("%s\n", picojson::value{line}.serialize().c_str());
  return 0;
}

/* `resets`: runs the resets of episodes [episode, episode + count) with no step, and prints one
   JSON line per episode with the reset depenetration's counters, then a summary line: draws
   histogram, exhausts and the time per reset. */
int Resets(Options const& options, LabKinds const& kinds) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
  mochi::Context* const context = mochi::CreateContext(0);
  int status = 0;
  {
    mochi::Error error;
    std::unique_ptr<Env> env = TaskEnv::Create(context, config, kinds, options.episode, error);
    if (env == nullptr) {
      MOCHI_LOG_ERROR("superdex_lab_cli: %s", error.ToString().c_str());
      status = 1;
    } else {
      int64_t builds = 1;
      std::map<int, int64_t> draws;
      std::map<std::string, int64_t> exhaustPairs;
      int64_t canary = 0;
      std::map<std::string, int64_t> causes;
      int64_t changed = 0;
      int64_t exhausted = 0;
      int64_t projected = 0;
      int64_t counterpartActed = 0;
      int64_t pairActed = 0;
      bool pairsListed = false;
      double seconds = 0.0;
      double shiftMax = 0.0;
      double shiftSum = 0.0;
      for (int64_t e = options.episode; status == 0 && e < options.episode + options.resetCount;
           ++e) {
        if (e > options.episode && (e - options.episode) % options.rebuildEvery == 0) {
          env.reset();
          env = TaskEnv::Create(context, config, kinds, e, error);
          ++builds;
          if (env == nullptr) {
            MOCHI_LOG_ERROR("superdex_lab_cli: %s", error.ToString().c_str());
            status = 1;
            break;
          }
        }
        auto const start = Clock::now();
        env->Reset(e, error);
        double const elapsed = Since(start);
        if (!error.IsOK()) {
          MOCHI_LOG_ERROR(
              "superdex_lab_cli: reset of episode %lld failed: %s",
              static_cast<long long>(e),
              error.ToString().c_str());
          status = 1;
          break;
        }
        seconds += elapsed;
        std::optional<ResetDepenetrationStats> const depen =
            static_cast<TaskEnv&>(*env).Depenetration();
        int const n = depen ? depen->draws : static_cast<TaskEnv&>(*env).ResetDraws();
        ++draws[n];
        picojson::object row{
            {"episode", picojson::value{e}}, {"draws", picojson::value{static_cast<int64_t>(n)}}};
        if (depen) {
          row["resetDepenetration"] = DepenetrationJson(*depen);
          exhausted += depen->exhausted ? 1 : 0;
          if (depen->exhausted) {
            ++exhaustPairs[depen->pair];
          }
          canary += depen->selfAfterProjection;
          causes["pushThrough"] += depen->pushThroughStops;
          causes["uncertainSide"] += depen->uncertainSideStops;
          causes["maxDepth"] += depen->maxDepthStops;
          causes["pinch"] += depen->pinchStops;
          causes["maxShift"] += depen->maxShiftStops;
          causes["boxStops"] += depen->boxStops;
          causes["selfMeshStops"] += depen->selfMeshStops;
          causes["projectedUnder2mm"] += depen->shift > 0.0 && depen->shift < 0.002 ? 1 : 0;
          causes["selfRedraws"] += depen->selfRedraws;
          causes["bodyRedraws"] += depen->bodyRedraws;
          changed += (depen->draws > 1 || depen->shift > 0 || depen->exhausted) ? 1 : 0;
          projected += depen->projectedDraws > 0 ? 1 : 0;
          counterpartActed += depen->counterpartActed ? 1 : 0;
          pairActed += depen->pairActed ? 1 : 0;
          pairsListed = pairsListed || depen->pairs > 0;
          row["bodyPositionsMm"] = BodyPositionsJson(static_cast<TaskEnv&>(*env), config);
          shiftMax = std::max(shiftMax, depen->shift);
          shiftSum += depen->shift;
        }
        if (options.out.empty() || (depen && (depen->exhausted || n > 1 || depen->shift > 0))) {
          std::printf("%s\n", picojson::value{row}.serialize().c_str());
        }
      }
      picojson::object histogram;
      for (auto const& [n, count] : draws) {
        histogram[std::to_string(n)] = picojson::value{count};
      }
      // The resets that completed (all requested ones unless a build or reset failed).
      int64_t total = 0;
      for (auto const& [n, count] : draws) {
        total += count;
      }
      // The draws' tail: the smallest n with at least q of the resets at or under it.
      auto const quantile = [&draws, total](double q) {
        int64_t seen = 0;
        for (auto const& [n, count] : draws) {
          seen += count;
          if (static_cast<double>(seen) >= q * static_cast<double>(total)) {
            return static_cast<int64_t>(n);
          }
        }
        return draws.empty() ? int64_t{0} : static_cast<int64_t>(draws.rbegin()->first);
      };
      picojson::object pairs;
      for (auto const& [pair, count] : exhaustPairs) {
        pairs[pair] = picojson::value{count};
      }
      picojson::object summary{
          {"summary", picojson::value{true}},
          {"envBuilds", picojson::value{builds}},
          {"requested", picojson::value{static_cast<int64_t>(options.resetCount)}},
          {"resets", picojson::value{total}},
          {"drawsHistogram", picojson::value{histogram}},
          {"exhausted", picojson::value{exhausted}},
          {"exhaustPairs", picojson::value{pairs}},
          {"drawsP99", picojson::value{quantile(0.99)}},
          {"drawsP999", picojson::value{quantile(0.999)}},
          {"drawsMax",
           picojson::value{
               draws.empty() ? int64_t{0} : static_cast<int64_t>(draws.rbegin()->first)}},
          {"selfAfterProjection", picojson::value{canary}},
          {"redrawCauses", picojson::value{CountsJson(causes)}},
          {"changedResets", picojson::value{changed}},
          {"shiftMeanOverProjectedMm",
           picojson::value{
               projected > 0 ? 1000.0 * shiftSum / static_cast<double>(projected) : 0.0}},
          {"projectedResets", picojson::value{projected}},
          {"shiftMeanMm",
           picojson::value{total > 0 ? 1000.0 * shiftSum / static_cast<double>(total) : 0.0}},
          {"shiftMaxMm", picojson::value{1000.0 * shiftMax}},
          {"secondsPerReset",
           picojson::value{total > 0 ? seconds / static_cast<double>(total) : 0.0}},
          {"counterpartActedResets", picojson::value{counterpartActed}}};
      if (pairsListed) {
        summary["pairActedResets"] = picojson::value{pairActed};
      }
      std::printf("%s\n", picojson::value{summary}.serialize().c_str());
    }
  }
  mochi::DestroyContext(context);
  return status;
}

int Step(Options const& options, LabKinds const& kinds) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
#if MOCHI_INTERNAL
  // A demo_start event would resume a frame of its own draw, not the one asked for.
  if (!options.bank.empty() &&
      std::any_of(config.events.begin(), config.events.end(), [](EventSpec const& event) {
        return event.kind == "demo_start";
      })) {
    MOCHI_LOG_ERROR(
        "superdex_lab_cli: --bank needs a lab without a demo_start event, which would restore a "
        "frame of its own choosing over the one asked for");
    return 1;
  }
#endif // MOCHI_INTERNAL
  mochi::Context* const context = mochi::CreateContext(0);
  int const status = RunStep(options, kinds, config, context);
  mochi::DestroyContext(context);
  return status;
}

int Dump(Options const& options, LabKinds const& /*kinds*/) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
  std::fputs(DumpLabConfig(config).c_str(), stdout);
  return 0;
}

int EpisodeSpec(Options const& options, LabKinds const& /*kinds*/) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
  std::string json;
  std::string error;
  if (!DumpCanonicalEpisodeSpec(config, json, error)) {
    MOCHI_LOG_ERROR("%s: %s", options.lab.c_str(), error.c_str());
    return 1;
  }
  std::fputs(json.c_str(), stdout);
  return 0;
}

int Files(Options const& options, LabKinds const& kinds) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
  mochi::Context* const context = mochi::CreateContext(0);
  mochi::Error error;
  std::vector<std::string> files;
  {
    std::unique_ptr<TaskEnv> const env = TaskEnv::Create(context, config, kinds, error);
    if (error.IsOK()) {
      files = env->InputFiles(error);
    }
  }
  mochi::DestroyContext(context);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("superdex_lab_cli: %s", error.ToString().c_str());
    return 1;
  }
  for (std::string const& file : files) {
    std::printf("%s\n", file.c_str());
  }
  return 0;
}

int Status(Options const& options, LabKinds const& /*kinds*/) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
  LabVerificationReport const report = EvaluateLabVerification(config);
  if (options.format == "json") {
    std::printf(
        "%s\n", FormatVerificationJson(report, options.lab, /*includeValues=*/true).c_str());
  } else {
    std::fputs(FormatVerificationTable(report, options.lab).c_str(), stdout);
  }
  return 0;
}

int EngineDefaults(Options const& options, LabKinds const& kinds) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
  config = NominalConfig(std::move(config));
  mochi::Context* const context = mochi::CreateContext(0);
  std::string text;
  {
    mochi::Error error;
    std::unique_ptr<TaskEnv> const env = TaskEnv::Create(context, config, kinds, error);
    if (error.IsOK()) {
      text = EngineSettingsText(EngineSettings(*env, config));
    } else {
      MOCHI_LOG_ERROR("superdex_lab_cli: %s", error.ToString().c_str());
    }
  }
  mochi::DestroyContext(context);
  if (text.empty()) {
    return 1;
  }
  if (options.out.empty()) {
    std::fputs(text.c_str(), stdout);
    return 0;
  }
  std::ofstream out{options.out, std::ios::binary};
  out << text;
  if (!out.flush()) {
    MOCHI_LOG_ERROR("superdex_lab_cli: cannot write %s", options.out.c_str());
    return 1;
  }
  return 0;
}

int Frames(Options const& options, LabKinds const& kinds) {
  LabConfig config;
  if (!Load(options, config)) {
    return 1;
  }
  mochi::Context* const context = mochi::CreateContext(0);
  mochi::Error error;
  std::unique_ptr<Env> env = TaskEnv::Create(context, config, kinds, error);
  std::shared_ptr<superdex::recorder::FrameBank const> const bank =
      superdex::recorder::LoadFrameBank(options.bank, error);
  MOCHI_ERROR_IF(
      error.IsOK() && std::cmp_greater_equal(options.bankEpisode, bank->episodes.size()),
      error,
      "the bank has no such episode");
  std::ofstream out{options.out, std::ios::binary};
  MOCHI_ERROR_IF_NOT(out, error, "cannot open the output file");
  int64_t rows = 0;
  if (error.IsOK()) {
    auto& task = static_cast<TaskEnv&>(*env);
    EnvSpec const& spec = env->Spec();
    std::vector<float> row(spec.observation.Dim() + spec.record.Dim());
    auto const frames = static_cast<int64_t>(bank->episodes[options.bankEpisode].frames.size());
    for (int64_t frame = 0; frame < frames && error.IsOK(); ++frame) {
      task.Reset(0, *bank, options.bankEpisode, frame, error);
      env->WriteObservation({row.data(), static_cast<std::size_t>(spec.observation.Dim())}, error);
      env->WriteRecord(
          {row.data() + spec.observation.Dim(), static_cast<std::size_t>(spec.record.Dim())},
          error);
      out.write(reinterpret_cast<char const*>(row.data()), row.size() * sizeof(float));
      ++rows;
    }
    MOCHI_ERROR_IF_NOT(out.flush(), error, "cannot write the output file");
  }
  if (error.IsOK()) {
    EnvSpec const& spec = env->Spec();
    picojson::object const description{
        {"observation", Describe(spec.observation)},
        {"action", Describe(spec.action)},
        {"record", Describe(spec.record)},
        {"rows", picojson::value{rows}}};
    std::printf("%s\n", picojson::value{description}.serialize().c_str());
  }
  env.reset();
  mochi::DestroyContext(context);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("superdex_lab_cli: frames failed: %s", error.ToString().c_str());
    return 1;
  }
  return 0;
}

struct Mode {
  std::string_view name;
  std::vector<std::string_view> required;
  std::vector<std::string_view> optional;
  int (*run)(Options const&, LabKinds const&) = nullptr;
};

// Parses the `--flag value` pairs after the mode: each of the mode's flags at most once, and every
// required one.
bool ParseFlags(Mode const& mode, int argc, char** argv, Options& options) {
  if (argc % 2 != 0) {
    return false;
  }
  auto const count = [](std::vector<std::string_view> const& flags, std::string_view flag) {
    return std::count(flags.begin(), flags.end(), flag);
  };
  std::vector<std::string_view> given;
  for (int i = 2; i + 1 < argc; i += 2) {
    std::string_view const flag = argv[i];
    bool const known = count(mode.required, flag) + count(mode.optional, flag) == 1;
    if (!known || count(given, flag) > 0 || !SetOption(flag, argv[i + 1], options)) {
      return false;
    }
    given.push_back(flag);
  }
  return std::all_of(mode.required.begin(), mode.required.end(), [&](std::string_view flag) {
    return count(given, flag) == 1;
  });
}

} // namespace

int main(int argc, char** argv) {
  // Mochi's log (e.g. the setup's built controllers) goes to stderr: stdout is the JSON output.
  mochi::SetLogCallback(
      [](mochi::LogChannel channel, char const* message, char const* file, int line) {
        char const* const level = channel == mochi::LogChannel::Error ? "[ERROR] "
            : channel == mochi::LogChannel::Warning                   ? "[WARNING] "
                                                                      : "";
        std::fprintf(stderr, "%s(%d): [Mochi] %s%s\n", file, line, level, message);
      });
  if (argc == 2 && std::string_view{argv[1]} == "--list-kinds") {
    LabKinds kinds;
    RegisterStandardKinds(kinds);
    std::printf("%s\n", KindNamesText(kinds).c_str());
    return 0;
  }
  std::vector<Mode> const modes{
      {"collect",
       {"--lab"},
       {"--variant",
        "--globals",
        "--threads",
        "--envs",
        "--steps-per-env",
        "--windows",
        "--policy",
        "--action-std",
        "--seed",
        "--consecutive-decisions"},
       &Collect},
      {"step",
       {"--lab"},
       {"--variant",
        "--globals",
        "--episode",
        "--steps",
        "--policy",
        "--action-std",
        "--seed",
        "--features",
        "--bank",
        "--bank-episode",
        "--frame",
        "--dr-values",
        "--actions"},
       &Step},
      {"frames",
       {"--lab", "--bank", "--bank-episode", "--out"},
       {"--variant", "--globals"},
       &Frames},
      {"dump", {"--lab"}, {"--variant", "--globals"}, &Dump},
      {"episode-spec", {"--lab"}, {"--variant", "--globals"}, &EpisodeSpec},
      {"files", {"--lab"}, {"--variant", "--globals"}, &Files},
      {"status", {"--lab"}, {"--variant", "--globals", "--format"}, &Status},
      {"resets",
       {"--lab"},
       {"--variant", "--globals", "--episode", "--count", "--rebuild-every", "--out"},
       &Resets},
      {"engine-defaults", {"--lab"}, {"--variant", "--globals", "--out"}, &EngineDefaults},
  };
  auto const mode = std::find_if(modes.begin(), modes.end(), [&](Mode const& m) {
    return argc > 1 && std::string_view{argv[1]} == m.name;
  });
  Options options;
  if (mode != modes.end() && ParseFlags(*mode, argc, argv, options)) {
    LabKinds kinds;
    RegisterStandardKinds(kinds);
    return mode->run(options, kinds);
  }
  MOCHI_LOG_ERROR(
      "every command also takes [--globals eval|default]\n"
      "usage: superdex_lab_cli collect --lab LAB.superdex_lab [--variant train] [--threads 8] [--envs 64]\n"
      "           [--steps-per-env 24] [--windows 5] [--policy random|zero|POLICY.superdex_policy]\n"
      "           [--action-std S] [--seed 1] [--consecutive-decisions 8]\n"
      "   or: superdex_lab_cli step --lab LAB.superdex_lab [--variant train] [--episode 0] [--steps K]\n"
      "           [--policy random|zero|POLICY.superdex_policy] [--action-std S] [--seed 1]\n"
      "           [--features NAME,...] [--bank BANK.superdex_framebank [--bank-episode E] [--frame F]]\n"
      "           [--dr-values DR.json] [--actions ACTIONS.f32|-]\n"
      "           (step's --seed seeds only its action noise)\n"
      "   or: superdex_lab_cli frames --lab LAB.superdex_lab [--variant train] --bank BANK.superdex_framebank --bank-episode E\n"
      "           --out ROWS.f32\n"
      "   or: superdex_lab_cli dump --lab LAB.superdex_lab [--variant train]\n"
      "   or: superdex_lab_cli files --lab LAB.superdex_lab [--variant train]\n"
      "   or: superdex_lab_cli status --lab LAB.superdex_lab [--variant train] [--format table|json]\n"
      "   or: superdex_lab_cli resets --lab LAB.superdex_lab [--variant train] [--episode 0] [--count 1]\n"
      "           [--rebuild-every K] [--out quiet]\n"
      "   or: superdex_lab_cli engine-defaults --lab LAB.superdex_lab [--variant train] [--out FILE.json]\n"
      "   or: superdex_lab_cli --list-kinds");
  return 2;
}
