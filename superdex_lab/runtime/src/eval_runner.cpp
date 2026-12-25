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

#include <superdex_lab/eval_runner.h>

#include <superdex_lab/collector.h>
#include <superdex_lab/engine_settings.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/run_config.h>
#include <superdex_lab/scripted_policy.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include "util/flags.h"

#include <mochi_core/utils/log.h>
#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

namespace superdex::lab {

namespace {

constexpr std::string_view kMlpPolicyExtension = ".superdex_policy";

using Clock = std::chrono::steady_clock;

/* The metrics' T x M values of an episode, each reduced over its T decisions by its reduce. */
std::vector<std::pair<std::string, double>> Reduced(
    std::vector<TermSpec> const& specs,
    std::vector<float> const& values) {
  std::vector<std::pair<std::string, double>> reduced;
  std::size_t const m = specs.size();
  if (m == 0 || values.empty()) {
    return reduced;
  }
  std::size_t const steps = values.size() / m;
  for (std::size_t k = 0; k < m; ++k) {
    double sum = 0.0;
    double max = -std::numeric_limits<double>::infinity();
    double min = std::numeric_limits<double>::infinity();
    for (std::size_t t = 0; t < steps; ++t) {
      sum += values[t * m + k];
      max = std::max(max, static_cast<double>(values[t * m + k]));
      min = std::min(min, static_cast<double>(values[t * m + k]));
    }
    TermReduce const reduce = specs[k].reduce;
    double const value = reduce == TermReduce::Last ? values[(steps - 1) * m + k]
        : reduce == TermReduce::Max                 ? max
        : reduce == TermReduce::Min                 ? min
        : reduce == TermReduce::Sum                 ? sum
                                                    : sum / static_cast<double>(steps);
    reduced.emplace_back(specs[k].name, value);
  }
  return reduced;
}

double Seconds(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double>(to - from).count();
}

picojson::value Describe(Features const& features) {
  picojson::array list;
  for (std::size_t i = 0; i < features.names.size(); ++i) {
    picojson::object feature{
        {"name", picojson::value{features.names[i]}},
        {"width", picojson::value{static_cast<double>(features.widths[i])}}};
    if (std::string const signature = features.Signature(i); !signature.empty()) {
      feature.emplace("signature", picojson::value{signature});
    }
    list.emplace_back(std::move(feature));
  }
  return picojson::value{list};
}

/* `params` (a JSON object) with `values` set over its own and its pool's hash dropped; false when
   it is not an object. */
bool SetParams(std::string& params, picojson::object const& values) {
  picojson::value parsed;
  std::string error;
  picojson::parse(parsed, params.begin(), params.end(), &error);
  if (!error.empty() || !parsed.is<picojson::object>()) {
    return false;
  }
  for (auto const& [key, value] : values) {
    parsed.get<picojson::object>()[key] = value;
  }
  // The eval's tasks are the goals as given: a train goal filter does not apply to them.
  for (char const* key :
       {"poolFnv1a64",
        "goalJoints",
        "goalJointsFnv1a64",
        "goalJointMargin",
        "goalBank",
        "goalBanks"}) {
    parsed.get<picojson::object>().erase(key);
  }
  params = parsed.serialize();
  return true;
}

/* A `.pose_pool` file's columns and rows, from its header line; false with `error` set when it
   does not read. */
bool PoolShape(std::string const& path, int64_t& columns, int64_t& rows, std::string& error) {
  std::ifstream file{path, std::ios::binary};
  std::string line;
  picojson::value header;
  std::string parseError;
  if (file && std::getline(file, line)) {
    picojson::parse(header, line.begin(), line.end(), &parseError);
  }
  picojson::object const* const object = parseError.empty() && header.is<picojson::object>()
      ? &header.get<picojson::object>()
      : nullptr;
  auto const number = [object](char const* key) -> std::optional<double> {
    auto const found = object != nullptr ? object->find(key) : picojson::object::const_iterator{};
    if (object == nullptr || found == object->end() || !found->second.is<double>()) {
      return std::nullopt;
    }
    return found->second.get<double>();
  };
  std::optional<double> const c = number("columns");
  std::optional<double> const r = number("rows");
  if (!c || !r) {
    error = "cannot read the pose pool header of " + path;
    return false;
  }
  columns = static_cast<int64_t>(*c);
  rows = static_cast<int64_t>(*r);
  return true;
}

} // namespace

bool GoalBankTasks(
    LabConfig const& config,
    std::string const& name,
    std::string& tasks,
    std::string& error) {
  tasks.clear();
  auto const command =
      std::find_if(config.commands.begin(), config.commands.end(), [](CommandSpec const& c) {
        return c.kind == "pose_command";
      });
  picojson::value params;
  if (command != config.commands.end()) {
    picojson::parse(params, command->params.begin(), command->params.end(), &error);
  }
  if (!error.empty()) {
    return false;
  }
  auto const text = [](picojson::value const& object, char const* key) {
    if (!object.is<picojson::object>()) {
      return std::string{};
    }
    auto const it = object.get<picojson::object>().find(key);
    return it != object.get<picojson::object>().end() && it->second.is<std::string>()
        ? it->second.get<std::string>()
        : std::string{};
  };
  std::filesystem::path file{text(params, "goalBanks")};
  if (file.empty()) {
    if (!name.empty()) {
      error = "--goal-bank needs a lab whose pose_command has goalBanks";
    }
    return name.empty();
  }
  if (file.is_relative()) {
    file = std::filesystem::path{LabDirectory(config)} / file;
  }
  std::string const bankName = name.empty() ? text(params, "goalBank") : name;
  std::ifstream in{file, std::ios::binary};
  std::string const json{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
  picojson::value parsed;
  std::string parseError;
  picojson::parse(parsed, json.begin(), json.end(), &parseError);
  picojson::value bank;
  if (in && parseError.empty() && parsed.is<picojson::object>()) {
    auto const banks = parsed.get<picojson::object>().find("banks");
    if (banks != parsed.get<picojson::object>().end() && banks->second.is<picojson::object>()) {
      auto const found = banks->second.get<picojson::object>().find(bankName);
      if (found != banks->second.get<picojson::object>().end()) {
        bank = found->second;
      }
    }
  }
  std::string const evalTasks = text(bank, "evalTasks");
  std::string const hash = text(bank, "evalTasksFnv1a64");
  if (evalTasks.empty() || hash.empty()) {
    error = "goal bank file " + file.string() + " has no bank '" + bankName +
        "' with evalTasks and evalTasksFnv1a64";
    return false;
  }
  std::filesystem::path const path = file.parent_path() / evalTasks;
  std::ifstream pool{path, std::ios::binary};
  uint64_t fnv = 14695981039346656037ull;
  for (std::istreambuf_iterator<char> it{pool}, end; it != end; ++it) {
    fnv = (fnv ^ static_cast<unsigned char>(*it)) * 1099511628211ull;
  }
  char hex[17];
  std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv));
  if (!pool.is_open() || hash != hex) {
    error = "goal bank '" + bankName + "': " + path.string() +
        " is missing or not the file of hash " + hash;
    return false;
  }
  tasks = path.string();
  return true;
}

bool UseEvalTasks(LabConfig& config, std::string const& tasks, int64_t& rows, std::string& error) {
  int64_t columns = 0;
  if (!PoolShape(tasks, columns, rows, error)) {
    return false;
  }
  std::string const path = std::filesystem::absolute(tasks).string();
  auto const event = std::find_if(config.events.begin(), config.events.end(), [](auto const& e) {
    return e.kind == "joint_pool_reset";
  });
  auto const command =
      std::find_if(config.commands.begin(), config.commands.end(), [](auto const& c) {
        return c.kind == "pose_command";
      });
  if (event == config.events.end() || command == config.commands.end()) {
    error = "eval tasks need a lab with a joint_pool_reset event and a pose_command";
    return false;
  }
  int64_t const jointCount = (columns - 7) / 2;
  auto const joints = static_cast<double>(jointCount);
  picojson::value const hold{1e9};
  if (!SetParams(
          event->params,
          {{"pool", picojson::value{path}},
           {"order", picojson::value{"episode"}},
           {"firstColumn", picojson::value{0.0}}}) ||
      !SetParams(
          command->params,
          {{"pool", picojson::value{path}},
           {"order", picojson::value{"episode"}},
           {"firstColumn", picojson::value{joints}},
           {"periodS", picojson::value{picojson::array{hold, hold}}}})) {
    error = "the lab's pose params are not JSON objects";
    return false;
  }
  config.episodeS = 160.0 / 30.0;
  config.maxSteps = 0;
  config.randomInitialStep = false;
  return true;
}

namespace {

/* Appends the drive metrics of joint group `group` (see EvalOptions::driveGroup). */
void AddDriveMetrics(
    std::string const& group,
    std::vector<double> const& velocityLimits,
    std::vector<TermSpec>& metrics) {
  auto const add = [&](char const* name,
                       char const* kind,
                       std::string const& feature,
                       TermReduce reduce,
                       std::string const& extra = "") {
    metrics.push_back(
        {.name = std::string{"drive/"} + name,
         .kind = kind,
         .params = R"({"feature": ")" + group + "." + feature + "\"" + extra + "}",
         .reduce = reduce});
  };
  add("tracking_rms", "feature_rms", "target_offset", TermReduce::Mean);
  add("tracking_max", "feature_abs_max", "target_offset", TermReduce::Max);
  add("effort_ratio_max", "feature_abs_max", "effort_ratio", TermReduce::Max);
  add("saturated_share",
      "feature_any_above",
      "effort_ratio",
      TermReduce::Mean,
      R"(, "threshold": 0.98)");
  add("joint_speed_max", "feature_abs_max", "joint_velocities", TermReduce::Max);
  if (!velocityLimits.empty()) {
    picojson::array limits;
    for (double const limit : velocityLimits) {
      limits.emplace_back(limit);
    }
    add("over_velocity_share",
        "feature_any_above",
        "joint_velocities",
        TermReduce::Mean,
        R"(, "thresholds": )" + picojson::value{limits}.serialize());
  }
}

/* Appends the extended drive metrics of joint group `group` (see EvalOptions::driveMetrics) to
   `config`'s metrics: each whose feature an env of `config` at nominal can read. */
void AddExtendedDriveMetrics(
    std::string const& group,
    std::vector<double> const& velocityLimits,
    LabKinds const& kinds,
    LabConfig& config,
    mochi::Error& error) {
  std::vector<TermSpec> candidates;
  AddDriveMetrics(group, velocityLimits, candidates);
  auto const add = [&](char const* name,
                       char const* kind,
                       std::string_view feature,
                       TermReduce reduce,
                       std::string const& extra = "") {
    candidates.push_back(
        {.name = std::string{"drive/"} + name,
         .kind = kind,
         .params = R"({"feature": ")" + group + "." + std::string{feature} + "\"" + extra + "}",
         .reduce = reduce});
  };
  add("reference_tracking_rms", "feature_rms", names::kReferenceOffset, TermReduce::Mean);
  add("reference_tracking_max", "feature_abs_max", names::kReferenceOffset, TermReduce::Max);
  add("clip_ratio_max", "feature_abs_max", names::kClipRatio, TermReduce::Max);
  add("clip_saturated_share",
      "feature_any_above",
      names::kClipRatio,
      TermReduce::Mean,
      R"(, "threshold": 0.98)");
  add("effort_vs_rating_max", "feature_abs_max", names::kEffortVsRating, TermReduce::Max);
  std::string const position = std::string{names::kPoseTrackingError} + ".position";
  std::string const rotation = std::string{names::kPoseTrackingError} + ".rotation";
  add("pose_position_error_max", "feature_abs_max", position, TermReduce::Max);
  add("pose_rotation_error_max", "feature_abs_max", rotation, TermReduce::Max);
  mochi::Context* const context = mochi::CreateContext(0);
  {
    std::unique_ptr<TaskEnv> const env =
        TaskEnv::Create(context, NominalConfig(config), kinds, error);
    if (env != nullptr) {
      for (TermSpec& term : candidates) {
        picojson::value params;
        std::string ignored;
        picojson::parse(params, term.params.begin(), term.params.end(), &ignored);
        std::string const feature = params.get<picojson::object>().at("feature").get<std::string>();
        if (env->HasFeature(feature, true)) {
          config.metrics.push_back(std::move(term));
        } else {
          MOCHI_LOG(
              "superdex_eval: --drive-metrics extended leaves out %s: no %s",
              term.name.c_str(),
              feature.c_str());
        }
      }
    }
  }
  mochi::DestroyContext(context);
}

/* Episode metric `name`'s values over the result's episodes; empty when it has none. */
std::vector<double> MetricValues(EvalResult const& result, std::string_view name) {
  std::vector<double> values;
  for (EvalEpisode const& episode : result.episodes) {
    for (auto const& [metric, value] : episode.metrics) {
      if (metric == name) {
        values.push_back(value);
      }
    }
  }
  return values;
}

/* The eval's run file fields (see RunProvenance); under --actuators robot also
   "armEffortLimitScale", each slot's arm's effort scale as the engine settings list it (on an arm
   without a JSC_V3, the joint_qp filter's effort rows' alone)
   (ArmEffortSettings, in an env of `config` at nominal). */
std::string EvalProvenance(
    EvalOptions const& options,
    LabConfig const& config,
    LabKinds const& kinds,
    mochi::Error& error) {
  std::string run = RunProvenance(
      {.program = "superdex_eval",
       .argv = options.argv,
       .variant = options.variant,
       .policy = options.policy,
       .first = options.first,
       .episodes = options.episodes,
       .revision = options.revision,
       .drValues = options.drValues,
       .globalsFrom = options.globals},
      config,
      false,
      error);
  if (options.actuators != "robot" || !error.IsOK()) {
    return run;
  }
  mochi::Context* const context = mochi::CreateContext(0);
  std::string arms;
  {
    std::unique_ptr<TaskEnv> const env =
        TaskEnv::Create(context, NominalConfig(config), kinds, error);
    if (env != nullptr) {
      arms = EngineSettingsText(ArmEffortSettings(*env));
    }
  }
  mochi::DestroyContext(context);
  MOCHI_ERROR_RETURN(error, run);
  picojson::value fields;
  picojson::value scales;
  std::string ignored;
  picojson::parse(fields, run.begin(), run.end(), &ignored);
  picojson::parse(scales, arms.begin(), arms.end(), &ignored);
  fields.get<picojson::object>()["armEffortLimitScale"] = scales;
  return fields.serialize();
}

} // namespace

void LoadPolicyFile(
    std::string const& path,
    LabKinds const& kinds,
    CollectorPolicy& policy,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (std::filesystem::path{path}.extension() != kMlpPolicyExtension) {
    policy.scripted = LoadScriptedPolicy(path, kinds, error);
    return;
  }
  std::string loadError;
  policy.mlp = MlpPolicy::Load(path, loadError);
  if (policy.mlp == nullptr) {
    MOCHI_LOG_ERROR("Cannot load the policy %s: %s", path.c_str(), loadError.c_str());
    MOCHI_ERROR_SET(error, "Cannot load the policy file.");
  }
}

bool ParseTransferRows(std::string const& text, std::vector<TransferRow>& rows) {
  rows.clear();
  std::string_view rest{text};
  while (!rest.empty()) {
    std::size_t const comma = rest.find(',');
    std::string_view const row = rest.substr(0, comma);
    rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
    std::size_t const at = row.find('@');
    std::string_view const actuators = row.substr(0, at);
    int physicsHz = 0;
    if (at != std::string_view::npos) {
      std::string_view const hz = row.substr(at + 1);
      auto const [end, parsed] = std::from_chars(hz.data(), hz.data() + hz.size(), physicsHz);
      if (parsed != std::errc{} || end != hz.data() + hz.size() || physicsHz <= 0) {
        return false;
      }
    }
    if (actuators != "lab" && actuators != "explicit" && actuators != "robot") {
      return false;
    }
    rows.push_back({std::string{row}, std::string{actuators}, physicsHz});
  }
  return !rows.empty();
}

bool ParseEvalOptions(int argc, char const* const* argv, EvalOptions& options) {
  options.argv.assign(argv, argv + argc);
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string_view const flag{argv[i]};
    std::string_view const value{argv[i + 1]};
    char const* const end = value.data() + value.size();
    auto const whole = [&](auto& out) {
      auto const [at, error] = std::from_chars(value.data(), end, out);
      return error == std::errc{} && at == end;
    };
    bool parsed = true;
    if (flag == "--lab") {
      options.lab = value;
    } else if (flag == "--variant") {
      options.variant = value;
    } else if (flag == "--globals") {
      options.globals = value;
    } else if (flag == "--policy") {
      options.policy = value;
    } else if (flag == "--episodes") {
      parsed = whole(options.episodes);
    } else if (flag == "--first") {
      parsed = whole(options.first) && options.first >= 0;
    } else if (flag == "--threads") {
      parsed = whole(options.threads) && options.threads >= 0;
    } else if (flag == "--seed") {
      uint64_t seed = 0;
      parsed = whole(seed);
      options.seed = seed;
    } else if (flag == "--action-std") {
      std::string const number{value};
      char* numberEnd = nullptr;
      options.actionStd = std::strtod(number.c_str(), &numberEnd);
      parsed = !number.empty() && numberEnd == number.c_str() + number.size() &&
          options.actionStd >= 0.0 && options.actionStd <= std::numeric_limits<float>::max();
    } else if (flag == "--out") {
      options.out = value;
    } else if (flag == "--dr-values") {
      options.drValues = value;
    } else if (flag == "--dr-values-cycle") {
      parsed = value == "0" || value == "1" || value == "false" || value == "true";
      options.drValuesCycle = value == "1" || value == "true";
    } else if (flag == "--tasks") {
      options.tasks = value;
    } else if (flag == "--goal-bank") {
      options.goalBank = value;
    } else if (flag == "--actuators") {
      options.actuators = value;
    } else if (flag == "--physics-hz") {
      parsed = whole(options.physicsHz) && options.physicsHz >= 0;
    } else if (flag == "--integrator") {
      options.integrator = value;
    } else if (flag == "--drive-group") {
      options.driveGroup = value;
    } else if (flag == "--drive-metrics") {
      options.driveMetrics = value;
    } else if (flag == "--velocity-limits") {
      std::string_view rest{value};
      while (!rest.empty()) {
        std::size_t const comma = rest.find(',');
        std::string const number{rest.substr(0, comma)};
        char* numberEnd = nullptr;
        double const limit = std::strtod(number.c_str(), &numberEnd);
        if (number.empty() || numberEnd != number.c_str() + number.size() || !(limit > 0.0)) {
          return false;
        }
        options.velocityLimits.push_back(limit);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
      }
    } else if (flag == "--transfer") {
      options.transfer = value;
    } else if (flag == "--revision") {
      options.revision = value;
    } else {
      return false;
    }
    if (!parsed) {
      return false;
    }
  }
  std::vector<TransferRow> rows;
  if (!options.transfer.empty() && options.driveGroup.empty()) {
    options.driveGroup = "arm";
  }
  return argc % 2 == 1 && (options.globals == kGlobalsEval || options.globals == kGlobalsDefault) &&
      (options.driveMetrics == "basic" || options.driveMetrics == "extended") &&
      (options.actuators == "lab" || options.actuators == "explicit" ||
       options.actuators == "robot") &&
      (options.transfer.empty() || ParseTransferRows(options.transfer, rows)) &&
      !options.lab.empty() && !options.policy.empty() && !options.out.empty() &&
      (options.episodes > 0 ||
       ((!options.tasks.empty() || !options.goalBank.empty()) && options.episodes == 0)) &&
      (options.tasks.empty() || options.goalBank.empty());
}

std::string DescribeLab(std::string const& lab, LabKinds const& kinds, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  LabConfig config;
  std::string loadError;
  if (!LoadLabFile(lab, config, loadError)) {
    MOCHI_LOG_ERROR("Cannot load the lab: %s", loadError.c_str());
    MOCHI_ERROR_SET(error, "Cannot load the lab to describe.");
    return {};
  }
  mochi::Context* const context = mochi::CreateContext(0);
  std::unique_ptr<Env> taskEnv = TaskEnv::Create(context, config, kinds, error);
  picojson::object description;
  if (taskEnv != nullptr) {
    description["observation"] = Describe(taskEnv->Spec().observation);
    description["action"] = Describe(taskEnv->Spec().action);
    description["critic"] = Describe(taskEnv->Spec().critic);
    picojson::array images;
    for (ImageSpec const& image : taskEnv->Spec().images) {
      images.emplace_back(
          picojson::object{
              {"name", picojson::value{image.name}},
              {"camera", picojson::value{image.camera}},
              {"width", picojson::value{static_cast<double>(image.width)}},
              {"height", picojson::value{static_cast<double>(image.height)}},
              {"history", picojson::value{static_cast<double>(image.history)}}});
    }
    description["images"] = picojson::value{images};
    picojson::value statusVal;
    std::string const statusJson = FormatVerificationJson(EvaluateLabVerification(config), lab);
    std::string statusErr;
    picojson::parse(statusVal, statusJson.begin(), statusJson.end(), &statusErr);
    if (statusErr.empty()) {
      description["valueStatus"] = statusVal;
    }
  }
  // The env lives in the context.
  taskEnv.reset();
  mochi::DestroyContext(context);
  MOCHI_ERROR_RETURN(error, {});
  return picojson::value{description}.serialize();
}

EvalResult RunEval(
    EvalOptions const& options,
    LabKinds const& kinds,
    mochi::Error& error,
    std::function<void(EpisodeRecord const&)> const& onRecord) {
  EvalResult result;
  MOCHI_ERROR_RETURN(error, result);
  Clock::time_point const start = Clock::now();
  LabConfig config;
  std::string loadError;
  if (!LoadLabFile(options.lab, options.variant, config, loadError)) {
    MOCHI_LOG_ERROR("Cannot load the lab: %s", loadError.c_str());
    MOCHI_ERROR_SET(error, "Cannot load the eval's lab.");
    return result;
  }
  if (!ApplyGlobals(options.globals, config)) {
    MOCHI_ERROR_SET(error, "The eval's --globals is neither eval nor default.");
    return result;
  }
  MOCHI_LOG(
      "superdex_eval: %s, variant %s, globals at their %s values",
      options.lab.c_str(),
      options.variant.c_str(),
      options.globals.c_str());
  if (options.seed) {
    config.seed = *options.seed;
  }
  if (options.actuators == "robot") {
    for (auto& [slot, bot] : config.slots) {
      bot.actuatorMode = "explicit";
    }
  } else if (options.actuators == "explicit") {
    for (auto& [slot, bot] : config.slots) {
      bot.explicitActuators = true;
    }
  }
  if (options.physicsHz > 0) {
    config.physicsHz = options.physicsHz;
  }
  if (!options.integrator.empty()) {
    if (!config.physicsProfile.empty()) {
      MOCHI_LOG_ERROR(
          "--integrator under physicsProfile '%s' would keep the profile's other settings with "
          "another integrator",
          config.physicsProfile.c_str());
      MOCHI_ERROR_SET(error, "The eval's integrator conflicts with the lab's physics profile.");
      return result;
    }
    config.integrationMethod = options.integrator;
  }
  if (!options.driveGroup.empty() && options.driveMetrics == "extended") {
    AddExtendedDriveMetrics(options.driveGroup, options.velocityLimits, kinds, config, error);
    MOCHI_ERROR_RETURN(error, result);
  } else if (!options.driveGroup.empty()) {
    AddDriveMetrics(options.driveGroup, options.velocityLimits, config.metrics);
  }
  int64_t episodes = options.episodes;
  std::string tasks = options.tasks;
  if (tasks.empty() && !GoalBankTasks(config, options.goalBank, tasks, loadError)) {
    MOCHI_LOG_ERROR("Cannot use the goal bank's eval tasks: %s", loadError.c_str());
    MOCHI_ERROR_SET(error, "Cannot use the goal bank's eval tasks.");
    return result;
  }
  if (!tasks.empty()) {
    int64_t rows = 0;
    if (!UseEvalTasks(config, tasks, rows, loadError)) {
      MOCHI_LOG_ERROR("Cannot use the eval tasks: %s", loadError.c_str());
      MOCHI_ERROR_SET(error, "Cannot use the eval's tasks.");
      return result;
    }
    episodes = episodes > 0 ? episodes : rows;
  }
  LoadDrValues(options.drValues, config, error);
  MOCHI_ERROR_RETURN(error, result);
  MOCHI_ERROR_IF(
      options.drValuesCycle && !config.drValues, error, "--dr-values-cycle needs --dr-values");
  MOCHI_ERROR_RETURN(error, result);
  config.drValuesCycle = options.drValuesCycle;
  CollectorPolicy policy;
  LoadPolicyFile(options.policy, kinds, policy, error);
  MOCHI_ERROR_RETURN(error, result);
  int const threads = options.threads > 0
      ? options.threads
      : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  std::unique_ptr<Collector> const collector = Collector::Create(config, kinds, threads, 0, error);
  MOCHI_ERROR_RETURN(error, result);
  if (!options.runStem.empty()) {
    WriteRunConfig(
        options.runStem,
        WithImplicitBinds(config, collector->ImplicitTerminations(), collector->AppliedDefaults()),
        EvalProvenance(options, config, kinds, error),
        error);
    MOCHI_ERROR_RETURN(error, result);
  }
  if (options.actionStd > 0.0) {
    policy.actionStd.assign(
        static_cast<std::size_t>(collector->Spec().action.Dim()),
        static_cast<float>(options.actionStd));
  }
  collector->SetPolicy(std::move(policy), error);

  Clock::time_point const steady = Clock::now();
  result.initSeconds = Seconds(start, steady);
  collector->Start(options.first, episodes, error);
  std::optional<CollectorComplete> complete;
  while (error.IsOK() && !complete) {
    std::unique_ptr<CollectorEvent> const event = collector->Pop(std::chrono::seconds{1}, error);
    if (event == nullptr) {
      continue;
    }
    if (EpisodeRecord const* const record = event->record.get()) {
      result.episodes.push_back(
          {.episode = record->episode,
           .outcome = record->outcome,
           .failure = record->failure,
           .nonFinite = record->nonFinite,
           .decisions = record->steps,
           .solver = record->solver,
           .envSeed = config.seed,
           .reset = record->reset,
           .metrics = Reduced(config.metrics, record->metrics)});
      if (onRecord) {
        onRecord(*record);
      }
    } else {
      complete = event->complete;
    }
  }
  result.steadySeconds = Seconds(steady, Clock::now());
  MOCHI_ERROR_RETURN(error, result);
  if (complete->status != CollectorStatus::Complete) {
    MOCHI_LOG_ERROR("The eval did not complete: %s", complete->failure.c_str());
    MOCHI_ERROR_SET(error, "The collector did not complete the eval.");
  }
  std::sort(
      result.episodes.begin(),
      result.episodes.end(),
      [](EvalEpisode const& a, EvalEpisode const& b) { return a.episode < b.episode; });
  result.successMetric = config.successMetric;
  std::vector<TaskOutcome> outcomes;
  for (EvalEpisode const& episode : result.episodes) {
    outcomes.push_back(episode.outcome);
  }
  if (std::string const warning = TimeLimitSuccessWarning(outcomes, config.successMetric);
      !warning.empty()) {
    MOCHI_LOG_WARNING("superdex_eval: %s", warning.c_str());
  }
  return result;
}

namespace {

picojson::object SolverStatsObject(SolverEpisodeStats const& solver) {
  auto const number = [](int value) { return picojson::value{static_cast<int64_t>(value)}; };
  return picojson::object{
      {"physicsSteps", number(solver.physicsSteps)},
      {"cappedSteps", number(solver.cappedSteps)},
      {"severeSteps", number(solver.severeSteps)},
      {"divergedSteps", number(solver.divergedSteps)},
      {"uncappedStoppedSteps", number(solver.uncappedStoppedSteps)},
      {"settleCappedSteps", number(solver.settleCappedSteps)},
      {"maxCappedResidual", picojson::value{solver.maxCappedResidual}},
      {"nonFiniteResidual", picojson::value{solver.nonFiniteResidual}},
      {"firstCappedStep", number(solver.firstCappedStep)},
      {"maxNewtonIters", number(solver.maxNewtonIters)},
      {"maxLineSearchIters", number(solver.maxLineSearchIters)},
      {"cappedByResidualDecade", picojson::value{[&solver, &number] {
         picojson::array counts;
         for (int const count : solver.cappedByResidualDecade) {
           counts.push_back(number(count));
         }
         return counts;
       }()}},
      {"cappedResidualEdges", picojson::value{[] {
         picojson::array edges;
         for (double const edge : kCappedResidualEdges) {
           edges.emplace_back(edge);
         }
         return edges;
       }()}},
      {"cappedResidualNonFinite", number(solver.cappedResidualNonFinite)}};
}

} // namespace

std::string SolverStatsJson(SolverEpisodeStats const& solver) {
  return picojson::value{SolverStatsObject(solver)}.serialize();
}

namespace {

// picojson refuses to hold a NaN or an infinity (its constructor throws), so those are null.
picojson::value FiniteOrNull(double value) {
  return std::isfinite(value) ? picojson::value{value} : picojson::value{};
}

// The number of NaN or infinite metric values over `result`'s episodes.
int64_t NonFiniteMetricCount(EvalResult const& result) {
  int64_t count = 0;
  for (EvalEpisode const& episode : result.episodes) {
    for (auto const& [name, value] : episode.metrics) {
      count += std::isfinite(value) ? 0 : 1;
    }
  }
  return count;
}

} // namespace

// A NaN or infinite metric is written as null (picojson cannot hold one), and nonFiniteMetrics
// counts those metrics; the key is absent at 0.
std::string EvalRow(EvalEpisode const& episode) {
  picojson::object row{
      {"episode", picojson::value{episode.episode}},
      {"outcome", picojson::value{ToString(episode.outcome)}},
      {"failure", picojson::value{episode.failure}},
      {"decisions", picojson::value{episode.decisions}},
      {"solver", picojson::value{SolverStatsObject(episode.solver)}}};
  if (!episode.nonFinite.empty()) {
    row["nonFinite"] = picojson::value{episode.nonFinite};
  }
  if (episode.reset) {
    TaskEpisodeResult::ResetRow const& r = *episode.reset;
    picojson::object reset{
        {"draws", picojson::value{static_cast<int64_t>(r.draws)}},
        {"bodyRedraws", picojson::value{static_cast<int64_t>(r.bodyRedraws)}},
        {"selfRedraws", picojson::value{static_cast<int64_t>(r.selfRedraws)}},
        {"bodyDraw", picojson::value{static_cast<int64_t>(r.bodyDraw)}},
        {"selfAttempt", picojson::value{static_cast<int64_t>(r.selfAttempt)}},
        {"shift",
         picojson::value{picojson::array{
             picojson::value{r.shift[0]},
             picojson::value{r.shift[1]},
             picojson::value{r.shift[2]}}}},
        {"exhausted", picojson::value{static_cast<int64_t>(r.exhausted ? 1 : 0)}}};
    if (r.exhausted) {
      reset["pair"] = picojson::value{r.pair};
      reset["depth"] = picojson::value{r.depth};
    }
    row["reset"] = picojson::value{reset};
  }
  if (!episode.metrics.empty()) {
    picojson::object metrics;
    int64_t nonFinite = 0;
    for (auto const& [name, value] : episode.metrics) {
      metrics[name] = FiniteOrNull(value);
      nonFinite += std::isfinite(value) ? 0 : 1;
    }
    row["metrics"] = picojson::value{metrics};
    if (nonFinite > 0) {
      row["nonFiniteMetrics"] = picojson::value{nonFinite};
    }
  }
  std::string json = picojson::value{row}.serialize();
  if (episode.envSeed) {
    // picojson has no unsigned integer type. Keep the seed a JSON integer, without rounding.
    json.pop_back();
    json += ",\"envSeed\":" + std::to_string(*episode.envSeed) + '}';
  }
  return json;
}

std::pair<double, double> Wilson95(int64_t successes, int64_t count) {
  constexpr double z = 1.959963984540054;
  auto const n = static_cast<double>(count);
  double const p = static_cast<double>(successes) / n;
  double const denominator = 1.0 + z * z / n;
  double const center = (p + z * z / (2.0 * n)) / denominator;
  double const half = z * std::sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator;
  return {std::max(0.0, center - half), std::min(1.0, center + half)};
}

std::vector<std::pair<std::string, double>> ReduceMetrics(
    std::vector<TermSpec> const& specs,
    std::vector<float> const& values) {
  return Reduced(specs, values);
}

bool EpisodeSucceeded(EvalEpisode const& episode, std::string_view successMetric) {
  if (successMetric.empty()) {
    return episode.outcome == TaskOutcome::Success;
  }
  auto const metric = std::find_if(
      episode.metrics.begin(), episode.metrics.end(), [successMetric](auto const& named) {
        return named.first == successMetric;
      });
  return metric != episode.metrics.end() && metric->second > 0.5;
}

std::string TimeLimitSuccessWarning(
    std::vector<TaskOutcome> const& episodes,
    std::string_view successMetric) {
  if (!successMetric.empty() || episodes.empty() ||
      !std::all_of(episodes.begin(), episodes.end(), [](TaskOutcome outcome) {
        return outcome == TaskOutcome::TimeLimit;
      })) {
    return {};
  }
  return "all " + std::to_string(episodes.size()) +
      " episodes ended at their time limit, and success counts the Success outcome, which they "
      "never reach: a task scored at its time limit needs the lab's successMetric";
}

// A metric with a NaN or infinite value in any episode has a null mean and median, and
// nonFiniteMetrics counts the non-finite values; the key is absent at 0.
std::string EvalSummary(EvalResult const& result) {
  auto const count = static_cast<int64_t>(result.episodes.size());
  auto const successes = static_cast<int64_t>(std::count_if(
      result.episodes.begin(), result.episodes.end(), [&result](EvalEpisode const& episode) {
        return EpisodeSucceeded(episode, result.successMetric);
      }));
  auto const [low, high] = count > 0 ? Wilson95(successes, count) : std::pair{0.0, 1.0};
  double const rate = count > 0 ? static_cast<double>(successes) / count : 0.0;
  picojson::object summary{
      {"episodes", picojson::value{count}},
      {"successRate", picojson::value{rate}},
      {"successWilson95",
       picojson::value{picojson::array{picojson::value{low}, picojson::value{high}}}},
      {"initSeconds", picojson::value{result.initSeconds}},
      {"steadySeconds", picojson::value{result.steadySeconds}}};
  if (!result.successMetric.empty()) {
    summary["successSource"] = picojson::value{"metric:" + result.successMetric};
  }
  auto const episodesWith = [&result](auto const& counts) {
    return static_cast<int64_t>(std::count_if(
        result.episodes.begin(), result.episodes.end(), [&counts](EvalEpisode const& episode) {
          return counts(episode.solver) > 0;
        }));
  };
  summary["solver/cappedEpisodes"] =
      picojson::value{episodesWith([](SolverEpisodeStats const& s) { return s.cappedSteps; })};
  summary["solver/severeEpisodes"] =
      picojson::value{episodesWith([](SolverEpisodeStats const& s) { return s.severeSteps; })};
  if (count > 0 && !result.episodes.front().metrics.empty()) {
    picojson::object means;
    picojson::object medians;
    for (std::size_t k = 0; k < result.episodes.front().metrics.size(); ++k) {
      std::vector<double> values;
      for (EvalEpisode const& episode : result.episodes) {
        values.push_back(episode.metrics[k].second);
      }
      std::string const& name = result.episodes.front().metrics[k].first;
      if (!std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); })) {
        means[name] = picojson::value{};
        medians[name] = picojson::value{};
        continue;
      }
      means[name] = FiniteOrNull(
          std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(count));
      std::sort(values.begin(), values.end());
      std::size_t const half = values.size() / 2;
      medians[name] = FiniteOrNull(
          values.size() % 2 == 1 ? values[half] : 0.5 * (values[half - 1] + values[half]));
    }
    summary["metrics"] = picojson::value{means};
    summary["metricMedians"] = picojson::value{medians};
  }
  if (int64_t const nonFinite = NonFiniteMetricCount(result); nonFinite > 0) {
    summary["nonFiniteMetrics"] = picojson::value{nonFinite};
  }
  return picojson::value{summary}.serialize();
}

std::string TransferTable(std::vector<std::pair<TransferRow, EvalResult>> const& results) {
  // Finite values only; a non-finite episode is counted on its own.
  auto const stats = [](EvalResult const& result, std::string_view name) {
    std::vector<double> values = MetricValues(result, name);
    std::erase_if(values, [](double v) { return !std::isfinite(v); });
    std::sort(values.begin(), values.end());
    struct {
      double mean = std::nan("");
      double median = std::nan("");
      double p95 = std::nan("");
      double max = std::nan("");
    } out;
    if (!values.empty()) {
      auto const at = [&](double q) {
        return values[static_cast<std::size_t>(q * static_cast<double>(values.size() - 1))];
      };
      out.mean =
          std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
      out.median = at(0.5);
      out.p95 = at(0.95);
      out.max = values.back();
    }
    return out;
  };
  auto const format = [](char const* pattern, auto... values) {
    std::array<char, 128> text{};
    std::snprintf(text.data(), text.size(), pattern, values...);
    return std::string{text.data()};
  };
  // The lab's own metrics, e.g. a Reach episode's success, which ends at its time limit.
  std::vector<std::string> labMetrics;
  if (!results.empty() && !results.front().second.episodes.empty()) {
    for (auto const& [name, value] : results.front().second.episodes.front().metrics) {
      if (!name.starts_with("drive/")) {
        labMetrics.push_back(name);
      }
    }
  }
  std::string table = "| row | episodes | success outcome | non-finite | failed |";
  for (std::string const& name : labMetrics) {
    table += " " + name + " mean |";
  }
  bool const velocityLimited = std::ranges::any_of(results, [](auto const& row) {
    return !MetricValues(row.second, "drive/over_velocity_share").empty();
  });
  table +=
      " tracking RMS mean | tracking max p95 / max | peak effort/limit | saturated decisions | "
      "peak joint speed median / max |";
  table += velocityLimited ? " decisions over the velocity limit |\n|" : "\n|";
  for (std::size_t c = 0; c < 10 + labMetrics.size() + (velocityLimited ? 1 : 0); ++c) {
    table += "---|";
  }
  table += "\n";
  for (auto const& [row, result] : results) {
    auto const outcomes = [&](TaskOutcome outcome) {
      return static_cast<int64_t>(std::count_if(
          result.episodes.begin(), result.episodes.end(), [&](EvalEpisode const& episode) {
            return episode.outcome == outcome;
          }));
    };
    auto const tracking = stats(result, "drive/tracking_max");
    auto const speed = stats(result, "drive/joint_speed_max");
    table += "| " + row.label + " | " + std::to_string(result.episodes.size()) + " | " +
        std::to_string(outcomes(TaskOutcome::Success)) + " | " +
        std::to_string(outcomes(TaskOutcome::NonFinite)) + " | " +
        std::to_string(outcomes(TaskOutcome::Failure)) + " |";
    for (std::string const& name : labMetrics) {
      table += format(" %.4g |", stats(result, name).mean);
    }
    table += format(" %.4g |", stats(result, "drive/tracking_rms").mean) +
        format(" %.4g / %.4g |", tracking.p95, tracking.max) +
        format(" %.3f |", stats(result, "drive/effort_ratio_max").max) +
        format(" %.2f%% |", 100.0 * stats(result, "drive/saturated_share").mean) +
        format(" %.3g / %.3g |", speed.median, speed.max);
    if (velocityLimited) {
      table += format(" %.2f%% |", 100.0 * stats(result, "drive/over_velocity_share").mean);
    }
    table += "\n";
  }
  return table;
}

} // namespace superdex::lab
