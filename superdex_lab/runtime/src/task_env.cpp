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

#include <superdex_lab/task_env.h>
#include "task_env_impl.h"

#include <superdex_lab/run_config.h>

#if MOCHI_INTERNAL
#include "internal/controllers_internal.h"
#endif // MOCHI_INTERNAL

#include <superdex_lab/controllers/inverse_dynamics_joint_actuator.h>
#include <superdex_robotics/utils/archive_utils.h>

#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/archive_utils.h>

#include <atomic>

namespace superdex::lab {

using robotics::BotEntry;
using robotics::BotJointPrefab;
using robotics::BotPrefab;
using robotics::BotSceneComposeResults;
using robotics::CheckSpawnable;
using robotics::CollectBotFiles;
using robotics::CollectBotSceneFiles;
using robotics::CollectRootMarkers;
using robotics::ComposeBot;
using robotics::ComposeBotResults;
using robotics::ComposeBotScenePrefab;
using robotics::ControllerEntry;
using robotics::CreateRoboticsContext;
using robotics::DiffPrefab;
using robotics::DREpisodeEntry;
using robotics::FileBotLoader;
using robotics::GetBotSceneBaseRoot;
using robotics::IsBotArchivePath;
using robotics::IsBotPath;
using robotics::IsInlineJson;
using robotics::LoadBotPrefabFromFile;
using robotics::LoadBotScenePrefabFromFile;
using robotics::LoadBotTaskPrefabFromFile;
using robotics::NormalizeBotPath;
using robotics::ResolvedSpawn;
using robotics::SlotEntry;
using robotics::SpawnEntry;
using robotics::SpawnPoseDRKey;
using robotics::SpawnPrefabEdit;

uint64_t task_env_internal::NextSerial() {
  static std::atomic<uint64_t> last{0};
  return ++last;
}

bool WriteRoleTarget(
    std::string& target,
    std::vector<RobotUnit*> const& units,
    std::string& error) {
  if (target.starts_with("pair/")) {
    std::size_t const bar = target.find('|', 5);
    if (bar != std::string::npos) {
      std::string left = target.substr(5, bar - 5);
      std::string right = target.substr(bar + 1);
      if (!WriteRoleTarget(left, units, error) || !WriteRoleTarget(right, units, error)) {
        return false;
      }
      target = "pair/" + left + "|" + right;
      return true;
    }
  }
  auto const rewriteUnitRole = [&](RobotUnit const& u,
                                   std::string_view rest,
                                   std::string const& ownerLabel) -> std::optional<bool> {
    if (rest == "end_effector/joints") {
      target = "bot/" + u.robotChoice.bot + "/joints/" +
          (u.effectorJointNames.empty() ? "*" : Alternatives(u.effectorJointNames));
      return true;
    }
    if (rest.starts_with("groups/") || rest.starts_with("fingers/")) {
      std::string set{rest};
      std::replace(set.begin(), set.end(), '/', '.');
      auto const members = u.linkSets.find(set);
      if (members == u.linkSets.end()) {
        error = "dr: " + ownerLabel + " has no link set " + set + " (a target " + target + ")";
        return false;
      }
      target = "bot/" + u.robotChoice.bot + "/links/" + Alternatives(members->second);
      return true;
    }
    if (rest.starts_with("links/") || rest.starts_with("joints/")) {
      target = "bot/" + u.robotChoice.bot + "/" + std::string{rest};
      return true;
    }
    return std::nullopt;
  };
  for (RobotUnit const* u : units) {
    if (u == nullptr || u->slot.empty()) {
      continue;
    }
    for (std::string const kind : {"actuator/", "controller/"}) {
      std::string const role = "slot/" + kind + u->slot + "/";
      if (target.starts_with(role)) {
        target = kind + u->robotChoice.bot + "/" + target.substr(role.size());
        return true;
      }
    }
    if (target.size() > u->slot.size() && target.starts_with(u->slot) &&
        target[u->slot.size()] == '/') {
      if (std::optional<bool> const res = rewriteUnitRole(
              *u, std::string_view{target}.substr(u->slot.size() + 1), "slot '" + u->slot + "'")) {
        return *res;
      }
    }
  }
  if (units.size() == 1 && units.front() != nullptr) {
    RobotUnit const& u = *units.front();
    for (std::string_view const kind : {"actuator", "controller"}) {
      std::string const role = std::string{kind} + "/robot/";
      if (target.starts_with(role)) {
        target = std::string{kind} + "/" + u.robotChoice.bot + "/" + target.substr(role.size());
        return true;
      }
    }
    if (target.starts_with("robot/")) {
      if (std::optional<bool> const res = rewriteUnitRole(
              u, std::string_view{target}.substr(std::string_view{"robot/"}.size()), "the robot")) {
        return *res;
      }
    }
  }
  return true;
}

namespace {

// The draws of observation and critic feature noise (see AddChain).
constexpr std::string_view kObservationNoiseKey = "noise/";

constexpr std::string_view kCriticNoiseKey = "noise/critic/";

// The DR key of the joints' encoder offsets (see JointEncoderOffset).
constexpr std::string_view kJointEncoderOffsetKey = "dr/robot/joint_encoder_offset";

// Whether `config` draws encoder offsets: a DR entry or event names them.
bool DrawsEncoderOffsets(LabConfig const& config) {
  auto const names = [](std::string_view text) {
    return text.find(kJointEncoderOffsetKey) != std::string_view::npos ||
        text.find("encoder.offset") != std::string_view::npos;
  };
  return names(config.dr) ||
      std::any_of(config.events.begin(), config.events.end(), [&names](EventSpec const& event) {
           return names(event.params);
         });
}

// An action feature is "<controller>.<input>", with "_delta" for a slice of deltas: learners read
// the closure's [0, 1] range from it.
constexpr std::string_view kJointPositionsAction = "joint_positions";

constexpr std::string_view kPoseAction = "pose";

constexpr std::string_view kClosureAction = "closure";

constexpr std::string_view kDeltaActionSuffix = "_delta";

// A command slice's action feature, "<controller>.joint_velocity" or "<controller>.joint_effort".
constexpr std::string_view kJointVelocityAction = "joint_velocity";

constexpr std::string_view kJointEffortAction = "joint_effort";

// A posture slice's action feature, "<controller>.posture_delta".
constexpr std::string_view kPostureDeltaAction = "posture_delta";

constexpr std::string_view kEndEffectorController = "end_effector";

// The physics scene's name when the bot scene names none.
constexpr char const* kDefaultSceneName = "bot_scene";

// What was not finite, or past the lab's stateBounds ("bounds"), when an episode ended as
// NonFinite (TaskEpisodeResult::failure).
constexpr std::string_view kNonFiniteAction = "action";

constexpr std::string_view kNonFiniteTargets = "targets";

constexpr std::string_view kNonFiniteEffect = "effect";

constexpr std::string_view kNonFiniteState = "state";

constexpr std::string_view kNonFiniteTermination = "termination";

constexpr std::string_view kNonFiniteBounds = "bounds";

/* A problem with how `config` ends an episode on a joint_qp filter's fault, or empty. A filter with
   solveFailure, obstacleInfeasible, effortInfeasible or startInsideSafety "fault" needs a
   termination on its `<controller>.filter.fault` that is neither a time-out nor a success
   and that ends the episode when the feature reads 1 and not while it reads 0: Above a threshold in
   [0, 1) or AtLeast one in (0, 1] (the first of its thresholds when it has them). faultPolicy
   covers only controller faults. */
std::string CheckJointQpFaultTerminations(LabConfig const& config) {
  for (std::size_t i = 0; i < config.actionFilters.size(); ++i) {
    ActionFilterSpec const& f = config.actionFilters[i];
    char const* const key = f.solveFailure == "fault" ? "solveFailure"
        : f.obstacleInfeasible == "fault"             ? "obstacleInfeasible"
        : f.effortInfeasible == "fault"               ? "effortInfeasible"
        : f.startInsideSafety == "fault"              ? "startInsideSafety"
                                                      : nullptr;
    if (f.kind != "joint_qp" || key == nullptr) {
      continue;
    }
    std::string const feature = f.controller + ".filter.fault";
    auto const endsOnFault = [&feature](TerminationSpec const& t) {
      if (!t.thresholdScaleFeature.empty()) {
        return false;
      }
      float const threshold = t.thresholds.empty() ? t.threshold : t.thresholds.front();
      bool const fires =
          (t.compare == TerminationCompare::Above && threshold >= 0.0f && threshold < 1.0f) ||
          (t.compare == TerminationCompare::AtLeast && threshold > 0.0f && threshold <= 1.0f);
      return t.feature == feature && !t.timeOut && !t.success && fires;
    };
    if (std::none_of(config.terminations.begin(), config.terminations.end(), endsOnFault)) {
      return "actionFilters[" + std::to_string(i) + "]: joint_qp " + key +
          R"( "fault" needs a termination on )" + feature +
          " that ends the episode when it reads 1 (Above a threshold in [0, 1) or AtLeast one in "
          "(0, 1]) and is neither a time-out nor a success";
    }
  }
  return {};
}

/* Clips the efforts of the arm of `controllers` to `factor` of its controller's maximum effort on
   each DOF (SlotBot::armEffortLimitFactor); false with `error` set otherwise. */
bool ClipArmEfforts(RobotControllers& controllers, real factor, std::string& error) {
  int const arm = controllers.Find(kArmController);
  if (arm < 0) {
    return Refuse(error, "armEffortLimitFactor needs a controller named \"arm\"");
  }
  RobotControllers::Controller const& bound =
      controllers.Controllers()[static_cast<std::size_t>(arm)];
#if MOCHI_INTERNAL
  DynamicArray<real> const* const tauMax = internal::ArmEffortLimits(*bound.controller, error);
#else
  DynamicArray<real> const* const tauMax = nullptr;
  error = "armEffortLimitFactor needs an arm controller with fixed maximum efforts, which a " +
      std::string{bound.controller->GetTypeName()} +
      " is not (armEffortLimitScale scales JSC_V3's)";
#endif // MOCHI_INTERNAL
  if (tauMax == nullptr) {
    return false;
  }
  if (tauMax->size() != bound.dofs.size()) {
    return Refuse(
        error, "armEffortLimitFactor: the arm's tauMax is not one value per DOF it drives");
  }
  std::vector<real> limits;
  for (real const limit : *tauMax) {
    limits.push_back(factor * limit);
  }
  controllers.ClipEfforts(arm, std::move(limits));
  return true;
}

/* Whether every action gain names a pose_command, one with "error" and "rotation_error" outputs,
   and every stream a pose_trajectory, one with a "stream" output (a posture slice's one with a
   "posture_stream" too); else sets `error`. */
bool CheckGainCommands(LabConfig const& config, Outputs const& outputs, std::string& error) {
  for (ActionFilterSpec const& f : config.actionFilters) {
    if (!f.seedCommand.empty() && outputs.Find(f.seedCommand + ".reset_seed") < 0) {
      return Refuse(
          error, "diff_ik's seedCommand '" + f.seedCommand + "' has no reset seed in its segments");
    }
  }
  for (ActionSpec const& a : config.actions) {
    if (!a.stream.empty() && outputs.Find(a.stream + ".stream") < 0) {
      return Refuse(
          error,
          "the stream of controller " + a.controller + ": '" + a.stream +
              "' is not a pose_trajectory");
    }
    if (!a.posture.empty() && !a.stream.empty() && outputs.Find(a.stream + ".posture_stream") < 0) {
      return Refuse(
          error,
          "the posture slice of controller " + a.controller + ": '" + a.stream +
              "' has no posture target in its samples");
    }
    if (!a.gainCommand.empty() &&
        (outputs.Find(a.gainCommand + ".error") < 0 ||
         outputs.Find(a.gainCommand + ".rotation_error") < 0)) {
      return Refuse(
          error,
          "the action slice of controller " + a.controller + ": gainCommand '" + a.gainCommand +
              "' is not a pose_command");
    }
  }
  return true;
}

/* An action slice whose offset is a component output (ActionSpec::offset): its controller, the
   output and the slice's input width. */
struct OffsetOutput {
  std::string controller;
  std::string output;
  int width = 0;
};

/* Whether each slice's offset output is a component's output as wide as its input and not a pose;
   else sets `error`. */
bool CheckOffsetOutputs(
    std::vector<OffsetOutput> const& slices,
    Outputs const& outputs,
    std::string& error) {
  for (OffsetOutput const& slice : slices) {
    std::string const at =
        "the action slice of controller " + slice.controller + ": offset '" + slice.output + "' ";
    int const slot = outputs.Find(slice.output);
    if (slot < 0) {
      return Refuse(error, at + "is not a component output");
    }
    if (outputs.IsPose(slot)) {
      return Refuse(error, at + "is a pose output, which an offset cannot be");
    }
    if (std::size_t const width = outputs.Read(slot).size();
        std::cmp_not_equal(width, slice.width)) {
      return Refuse(
          error,
          at + "holds " + std::to_string(width) + " values, not the slice's input width " +
              std::to_string(slice.width));
    }
  }
  return true;
}

void AddFingerGroup(
    LinkSets& sets,
    std::string const& finger,
    std::string const& group,
    std::vector<std::string> const& links) {
  sets["fingers." + finger + ".groups." + group] = links;
  std::vector<std::string>& every = sets["fingers.*.groups." + group];
  every.insert(every.end(), links.begin(), links.end());
}

LinkSets RoleLinkSets(RobotRoles const& roles) {
  LinkSets sets;
  for (auto const& [group, links] : roles.linkGroups) {
    sets["groups." + group] = links;
  }
  for (RobotFinger const& finger : roles.fingers) {
    for (auto const& [group, links] : finger.linkGroups) {
      AddFingerGroup(sets, finger.name, group, links);
    }
    AddFingerGroup(sets, finger.name, "tipLink", {finger.tip});
  }
  return sets;
}

/* The link sets a lab gives its robot without a registry (SlotBot::linkGroups); false with `error`
   set when the JSON does not fit. */
bool LabLinkSets(std::string const& text, LinkSets& sets, std::string& error) {
  if (text.empty()) {
    return true;
  }
  picojson::value root;
  picojson::parse(root, text.begin(), text.end(), &error);
  auto const links = [](picojson::value const& v, std::vector<std::string>& out) {
    if (!v.is<picojson::array>() || v.get<picojson::array>().empty()) {
      return false;
    }
    for (picojson::value const& link : v.get<picojson::array>()) {
      if (!link.is<std::string>()) {
        return false;
      }
      out.push_back(link.get<std::string>());
    }
    return true;
  };
  char const* const misfit =
      "linkGroups: {\"<group>\": [link, ...], \"fingers\": {\"<finger>\": {\"<group>\": "
      "[link, ...]}}}";
  if (!error.empty() || !root.is<picojson::object>()) {
    error = misfit;
    return false;
  }
  for (auto const& [group, value] : root.get<picojson::object>()) {
    if (group != "fingers") {
      if (!links(value, sets["groups." + group])) {
        error = misfit;
        return false;
      }
      continue;
    }
    if (!value.is<picojson::object>()) {
      error = misfit;
      return false;
    }
    for (auto const& [finger, groups] : value.get<picojson::object>()) {
      if (!groups.is<picojson::object>()) {
        error = misfit;
        return false;
      }
      for (auto const& [fingerGroup, members] : groups.get<picojson::object>()) {
        std::vector<std::string> list;
        if (!links(members, list)) {
          error = misfit;
          return false;
        }
        AddFingerGroup(sets, finger, fingerGroup, list);
      }
    }
  }
  return true;
}

/* The plane shapes of the base scene's rigid actors with colliderType "Plane", by actor name, read
   from their shape files (mochi::Plane: normal and distance; "./" paths from the scene file's
   directory, others from `root`). A plane whose shape file cannot be read, whose actor transforms
   its shape (shapeRotation, shapeTranslation or shapeScale other than identity), or whose name
   another plane shares, maps to nullopt. */
std::map<std::string, std::optional<depen_geometry::PlaneShape>> ScenePlanes(
    std::string const& sceneFile,
    std::string const& root) {
  std::map<std::string, std::optional<depen_geometry::PlaneShape>> planes;
  auto const read = [](std::string const& path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return in ? text.str() : std::string{};
  };
  picojson::value scene;
  std::string const sceneText = sceneFile.empty() ? std::string{} : read(sceneFile);
  std::string parseError;
  picojson::parse(scene, sceneText.begin(), sceneText.end(), &parseError);
  if (sceneText.empty() || !parseError.empty() || !scene.is<picojson::object>()) {
    return planes;
  }
  picojson::object const& top = scene.get<picojson::object>();
  auto const actors = top.find("actors");
  if (actors == top.end() || !actors->second.is<picojson::object>()) {
    return planes;
  }
  auto const rigid = actors->second.get<picojson::object>().find("rigid");
  if (rigid == actors->second.get<picojson::object>().end() ||
      !rigid->second.is<picojson::array>()) {
    return planes;
  }
  std::string const dir = std::filesystem::path(sceneFile).parent_path().string();
  for (picojson::value const& a : rigid->second.get<picojson::array>()) {
    if (!a.is<picojson::object>()) {
      continue;
    }
    picojson::object const& o = a.get<picojson::object>();
    auto const text = [&o](char const* key) {
      auto const it = o.find(key);
      return it != o.end() && it->second.is<std::string>() ? it->second.get<std::string>()
                                                           : std::string{};
    };
    if (text("colliderType") != "Plane") {
      continue;
    }
    std::optional<depen_geometry::PlaneShape> plane;
    std::string const shape = text("shape");
    if (!shape.empty()) {
      std::filesystem::path const shapePath{shape};
      std::string const path = shape.starts_with("./")
          ? (std::filesystem::path{dir} / shape.substr(2)).string()
          : shapePath.is_absolute() ? shape
                                    : (std::filesystem::path{root} / shapePath).string();
      plane = depen_geometry::ParsePlaneShape(read(path));
    }
    auto const isIdentity = [&o](char const* key, std::vector<std::vector<double>> const& ok) {
      auto const it = o.find(key);
      if (it == o.end()) {
        return true;
      }
      if (!it->second.is<picojson::array>()) {
        return false;
      }
      std::vector<double> v;
      for (picojson::value const& c : it->second.get<picojson::array>()) {
        v.push_back(c.is<double>() ? c.get<double>() : 1e9);
      }
      return std::find(ok.begin(), ok.end(), v) != ok.end();
    };
    // Mochi bakes the shape's rotation (X, Y, Z, W), translation and scale into the shape; only
    // the identity is read.
    if (!isIdentity("shapeRotation", {{0.0, 0.0, 0.0, 1.0}, {0.0, 0.0, 0.0, -1.0}}) ||
        !isIdentity("shapeTranslation", {{0.0, 0.0, 0.0}}) ||
        !isIdentity("shapeScale", {{1.0, 1.0, 1.0}})) {
      plane.reset();
    }
    std::string const name = text("name");
    if (planes.contains(name)) {
      plane.reset(); // two planes of one name: which is which cannot be told
    }
    planes[name] = plane;
  }
  return planes;
}

/* `overrides`, the specOverrides of the diff_ik filter on controller `controller`, with the startup
   `filter.spec` draws of `entries` targeting it merged in, each from its value in the spec at
   `specPath` patched with `overrides`. False with `error` set when a draw has no numbers at its
   path. */
bool WriteFilterDraws(
    Span<dr::Entry const> entries,
    DREpisode const& startup,
    std::string const& controller,
    std::string const& specPath,
    std::string& overrides,
    std::string& error) {
  std::string text;
  for (dr::Entry const& entry : entries) {
    std::string_view const field{entry.field.c_str()};
    if (!field.starts_with("filter.spec.") ||
        std::string_view{entry.target.c_str()} != "filter/" + controller) {
      continue;
    }
    if (text.empty()) {
      std::ifstream file{specPath};
      std::stringstream read;
      read << file.rdbuf();
      text = read.str();
    }
    std::string_view const path = field.substr(std::string_view{"filter.spec."}.size());
    std::optional<std::string> const spec = control::MergeControllerSpec(text, overrides, error);
    mochi::DynamicArray<real> nominal;
    bool array = false;
    if (!spec || !dr::ReadJsonNumbers(*spec, path, nominal, array)) {
      error = "events: " + std::string{entry.key.c_str()} + ": " + specPath +
          " has no number or array of numbers at " + std::string{path};
      return false;
    }
    auto const drawn = std::find_if(
        startup.values.begin(), startup.values.end(), [&entry](DREpisodeEntry const& value) {
          return std::string_view{value.key.c_str()} == dr::NameOf(entry);
        });
    mochi::DynamicArray<real> values(nominal.size());
    superdex::Error status;
    if (drawn != startup.values.end()) {
      dr::FieldValue(
          entry,
          static_cast<int32_t>(nominal.size()),
          {nominal.data(), nominal.size()},
          {drawn->value.data(), drawn->value.size()},
          {values.data(), values.size()},
          status);
    }
    if (drawn == startup.values.end() || !status.IsOK()) {
      error = "events: " + std::string{entry.key.c_str()} + ": its startup draw does not fit " +
          std::string{path};
      return false;
    }
    overrides = dr::WithJsonNumbers(overrides, path, {values.data(), values.size()}, array);
  }
  return true;
}

/* `dr` (TaskEnvConfig::dr) with its role targets written out (see WriteRoleTarget). In a lab of
   several slots, where bare `robot/...` names no one robot, every target after slot-role expansion
   names a bot (`bot/<bot>/...`), sensor, actuator, controller, pair, task object (`spawn/...`), or
   the scene; false with `error` set for another. */
bool IsExplicitMultiSlotTarget(std::string_view t, bool allowFilter) {
  auto const hasBarePairRobot = [](std::string_view pairTarget) {
    if (!pairTarget.starts_with("pair/")) {
      return false;
    }
    std::string_view const rest = pairTarget.substr(5);
    std::size_t const bar = rest.find('|');
    if (bar == std::string_view::npos) {
      return rest.starts_with("robot/");
    }
    return rest.substr(0, bar).starts_with("robot/") || rest.substr(bar + 1).starts_with("robot/");
  };
  return t == "scene" || t.starts_with("scene/") || t.starts_with("spawn/") ||
      t.starts_with("bot/") || t.starts_with("sensor/") ||
      (allowFilter && t.starts_with("filter/")) ||
      (t.starts_with("pair/") && !hasBarePairRobot(t)) ||
      (t.starts_with("actuator/") && !t.starts_with("actuator/robot/")) ||
      (t.starts_with("controller/") && !t.starts_with("controller/robot/"));
}

bool WriteRoleTargets(std::string& dr, std::vector<RobotUnit*> const& units, std::string& error) {
  if (dr.empty()) {
    return true;
  }
  picojson::value root;
  picojson::parse(root, dr.begin(), dr.end(), &error);
  if (!error.empty() || !root.is<picojson::array>()) {
    error.clear();
    return true;
  }
  bool const several = units.size() > 1;
  bool changed = false;
  for (picojson::value& entry : root.get<picojson::array>()) {
    if (!entry.is<picojson::object>()) {
      continue;
    }
    picojson::object& fields = entry.get<picojson::object>();
    auto const found = fields.find("target");
    if (found == fields.end() || !found->second.is<std::string>()) {
      continue;
    }
    std::string written = found->second.get<std::string>();
    if (!WriteRoleTarget(written, units, error)) {
      return false;
    }
    if (several && !IsExplicitMultiSlotTarget(written, /*allowFilter=*/false)) {
      error =
          "dr: a lab of several slots names bots (bot/<bot>/..., <slot>/groups/..., "
          "actuator/<bot>/..., controller/<bot>/..., slot/actuator/<slot>/..., "
          "slot/controller/<slot>/...), sensors (sensor/...), task objects "
          "(spawn/...) or the scene, not " +
          written;
      return false;
    }
    if (written != found->second.get<std::string>()) {
      fields["target"] = picojson::value{written};
      changed = true;
    }
  }
  if (changed) {
    dr = root.serialize();
  }
  return true;
}

bool EndsWith(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

/* Names of `names`, comma-separated. */
template <typename Names>
std::string Listed(Names const& names) {
  std::string list;
  for (auto const& name : names) {
    list += (list.empty() ? "" : ", ") + std::string{View(name)};
  }
  return list;
}

/* The bots of `prefab` the env builds, in its order: the bots in no slot, and the bot each slot of
   `slots` chooses. A slot the lab does not choose builds none of its bots. Refuses a slot the bot
   scene lacks, or a bot its slot does not offer. */
bool ChooseBots(
    BotScenePrefab const& prefab,
    std::unordered_map<std::string, SlotBot> const& slots,
    std::vector<std::string> const& heldBots,
    std::vector<std::string_view>& bots,
    std::string& error) {
  std::set<std::string_view> slotted;
  std::set<std::string_view> chosen;
  std::set<std::string_view> held(heldBots.begin(), heldBots.end());
  for (SlotEntry const& slot : prefab.slots) {
    for (DynamicString const& bot : slot.controlledBots) {
      slotted.insert(View(bot));
    }
  }
  for (auto const& [name, choice] : slots) {
    auto const* const slot =
        std::find_if(prefab.slots.begin(), prefab.slots.end(), [&](SlotEntry const& s) {
          return View(s.name) == name;
        });
    if (slot == prefab.slots.end()) {
      std::vector<DynamicString> declared;
      for (SlotEntry const& s : prefab.slots) {
        declared.push_back(s.name);
      }
      return Refuse(
          error,
          "slots: the bot scene has no slot '" + name + "' (it has " +
              (declared.empty() ? "none" : Listed(declared)) + ")");
    }
    if (std::none_of(
            slot->controlledBots.begin(),
            slot->controlledBots.end(),
            [&](DynamicString const& bot) { return View(bot) == choice.bot; })) {
      return Refuse(
          error,
          "slots." + name + ": the slot offers " + Listed(slot->controlledBots) + ", not '" +
              choice.bot + "'");
    }
    chosen.insert(choice.bot);
  }
  bots.clear();
  for (BotEntry const& entry : prefab.bots) {
    std::string_view const name = View(entry.name);
    if (!slotted.contains(name) || chosen.contains(name) || held.contains(name)) {
      bots.push_back(name);
    }
  }
  return true;
}

/* The JSON text of the file at `path`; empty when there is none or it cannot be read. */
std::string JsonText(std::string const& path) {
  if (path.empty()) {
    return {};
  }
  Error error;
  std::string text = ReadFileString(path, error);
  return error.IsOK() ? text : std::string{};
}

/* The collision_geometry a superdex::control spec or a merge patch on one, as JSON text, names;
   empty for none. */
std::string CollisionGeometryOf(std::string const& json) {
  picojson::value value;
  std::string error;
  picojson::parse(value, json.begin(), json.end(), &error);
  if (!error.empty() || !value.is<picojson::object>()) {
    return {};
  }
  picojson::object const& fields = value.get<picojson::object>();
  auto const found = fields.find("collision_geometry");
  return found != fields.end() && found->second.is<std::string>() ? found->second.get<std::string>()
                                                                  : std::string{};
}

/* The first problem `check` finds with a controller entry of the bots `bots` of `prefab`, naming
   the controller; empty for none. */
template <typename Check>
std::string ControllerProblem(
    BotScenePrefab const& prefab,
    std::vector<std::string_view> const& bots,
    Check const& check) {
  for (BotEntry const& bot : prefab.bots) {
    if (std::find(bots.begin(), bots.end(), View(bot.name)) == bots.end()) {
      continue;
    }
    for (ControllerEntry const& controller : bot.controllers) {
      if (std::string const problem = check(controller); !problem.empty()) {
        return "controller " + std::string{View(controller.name)} + " of bot " +
            std::string{View(bot.name)} + ": " + problem;
      }
    }
  }
  return {};
}

/* The first unknown key (see UnknownName) in a LAB_JOINT_PD's init args or params, naming the
   field and the file; empty for none or another type. */
std::string UnknownJointPdKey(ControllerEntry const& controller) {
  if (View(controller.type) != LabJointPd::TypeName()) {
    return {};
  }
  auto const check = [](char const* field,
                        std::string const& pathOrJson,
                        SReflect::TypeInfo const& type) -> std::string {
    bool const inlined = IsInlineJson(pathOrJson);
    std::string const unknown = UnknownName(type, inlined ? pathOrJson : JsonText(pathOrJson));
    return unknown.empty()
        ? std::string{}
        : std::string{field} + (inlined ? "" : " " + pathOrJson) + ": " + unknown;
  };
  std::string const problem = check(
      "initArgs",
      std::string{View(controller.initArgs)},
      SReflect::GetTypeInfo<LabJointPdInitArgs>());
  return problem.empty() ? check(
                               "params",
                               std::string{View(controller.params)},
                               SReflect::GetTypeInfo<LabJointPdParams>())
                         : problem;
}

/* `choice`'s armSpecOverrides, with its armEffortLimitScale, when set, as the spec's
   effort_limit_scale (see SlotBot::armEffortLimitScale). */
std::string ArmSpecOverrides(SlotBot const& choice) {
  bool const feedForwardOff = choice.armFeedForward == "off";
  if (!choice.armEffortLimitScale && !feedForwardOff) {
    return choice.armSpecOverrides;
  }
  picojson::value patch{picojson::object{}};
  if (!choice.armSpecOverrides.empty()) {
    std::string parseError;
    picojson::parse(
        patch, choice.armSpecOverrides.begin(), choice.armSpecOverrides.end(), &parseError);
  }
  picojson::object& fields = patch.get<picojson::object>();
  if (choice.armEffortLimitScale) {
    fields["effort_limit_scale"] = picojson::value{*choice.armEffortLimitScale};
  }
  if (feedForwardOff) {
    // The jsc law's feed-forward flags, which an idc_jsc actuator also takes by default.
    picojson::object jsc = fields.contains("jsc") && fields["jsc"].is<picojson::object>()
        ? fields["jsc"].get<picojson::object>()
        : picojson::object{};
    jsc["velocity_feed_forward"] = picojson::value{false};
    jsc["acceleration_feed_forward"] = picojson::value{false};
    fields["jsc"] = picojson::value{jsc};
  }
  return patch.serialize();
}

/* Whether `json`, a JSON object's text, has the key `key`. */
bool HasKey(std::string const& json, std::string const& key) {
  picojson::value value;
  std::string parseError;
  picojson::parse(value, json.begin(), json.end(), &parseError);
  return value.is<picojson::object>() && value.get<picojson::object>().contains(key);
}

/* The effort_limit_scale of the spec of the controller whose setup is `setupJson` (see
   control::SerializeControllerSetup), or nothing when it does not parse. */
std::optional<double> SetupEffortLimitScale(std::string_view setupJson) {
  std::string error;
  std::optional<control::ControllerSetup> const setup =
      control::ParseControllerSetup(setupJson, error);
  if (!setup) {
    MOCHI_LOG_ERROR("TaskEnv: a controller's setup does not parse: %s", error.c_str());
    return std::nullopt;
  }
  return std::visit(
      [](auto const& config) { return config.base.effortLimitScale; }, setup->spec.controller);
}

/* What on slot `choice`'s arm takes the effort scale of `robot`'s arm JSC spec: its JSC_V3
   (`binding`, empty without one), a joint_qp filter on it (`jointQp`) or an actuator entry on its
   arm joints of `prefab` (ActuatorsArmSpecEffortScale, with the arm's `armSpecOverrides`); nothing
   when none does. */
std::optional<ArmEffortTaker> ArmEffortTakerOf(
    SlotBot const& choice,
    RobotRoles const& robot,
    BotPrefab const& prefab,
    std::string const& armSpecOverrides,
    ArmJscV3Binding const& binding,
    bool jointQp) {
  bool const jscV3 = !binding.specPath.empty();
  std::optional<double> const entries = jscV3 || jointQp
      ? std::nullopt
      : ActuatorsArmSpecEffortScale(robot, armSpecOverrides, choice.actuators, prefab);
  if (!jscV3 && !jointQp && !entries) {
    return std::nullopt;
  }
  // As CheckLabConfig refuses armEffortLimitScale beside another key that sets the scale.
  std::vector<RobotActuator> actuators;
  std::string unparsed;
  ParseActuators(choice.actuators, actuators, unparsed);
  bool const motorScale =
      std::any_of(actuators.begin(), actuators.end(), [](RobotActuator const& a) {
        return a.params.type == robotics::JointActuatorType::Motor &&
            (!a.effortScale.empty() || a.effortScaleFromSpec);
      });
  bool const patched = HasKey(choice.armSpecOverrides, "effort_limit_scale");
  ArmEffortTaker taker{.settable = !motorScale && !patched, .entryScale = entries};
  auto const arm = choice.controllers.find(std::string{kArmController});
  if (choice.armEffortLimitScale) {
    taker.source = "lab";
  } else if (patched) {
    taker.source = "lab: armSpecOverrides";
  } else if (jscV3 && HasKey(binding.specPatch, "effort_limit_scale")) {
    taker.source = "lab: the actuators' effortScale";
  } else if (
      jscV3 &&
      (arm == choice.controllers.end() || (arm->second != "jsc_v3" && arm->second != "osc_v3"))) {
    taker.source = "spec (explicit mode)";
  } else {
    taker.source = "spec";
  }
  if (jointQp && !jscV3) {
    taker.source += "; joint_qp effort rows only";
    taker.jointQpOnly = true;
  }
  return taker;
}

/* Warns, once per process for each lab and slot, that slot `slot`'s armEffortLimitScale in lab
   `lab` changes nothing in this actuator mode: nothing on the arm takes the arm spec's effort scale
   (see ArmEffortTakerOf), so its actuators clip at their own effortScale. Log only. */
void WarnArmEffortScaleUntaken(std::string const& lab, std::string const& slot) {
  static std::mutex mutex;
  static std::set<std::pair<std::string, std::string>> warned;
  std::scoped_lock const lock{mutex};
  if (warned.emplace(lab, slot).second) {
    MOCHI_LOG_WARNING(
        "TaskEnv: %s: slots.%s.armEffortLimitScale has no taker in this actuator mode: nothing on "
        "the slot's arm takes the arm spec's effort scale (a JSC_V3 arm, a joint_qp filter, actuator "
        "entries with effortScale \"spec\", or actuatorMode explicit), so its actuators clip at "
        "their own effortScale",
        lab.c_str(),
        slot.c_str());
  }
}

/* The name of the joint that owns `robot`'s DOF `dof`, or "dof <dof>" when Mochi cannot say. */
/* Pins `robot`'s arm to `choice`'s armature and friction sets, or the arm's defaults (see
   PinArmature, PinFriction): on `prefab`'s arm joints and the arm's registry actuators, and for a
   set the lab names, as the armature of each spec override in `patches`. */
bool PinArmSets(
    RobotRoles& robot,
    SlotBot const& choice,
    BotPrefab& prefab,
    std::vector<std::string*> const& patches,
    std::string& error) {
  std::string const& armature = choice.armature.empty() ? robot.armature : choice.armature;
  std::string const& friction = choice.friction.empty() ? robot.friction : choice.friction;
  return (armature.empty() ||
          PinArmature(robot, armature, !choice.armature.empty(), prefab, patches, error)) &&
      (friction.empty() || PinFriction(robot, friction, prefab, error));
}

/* The index of `prefab`'s link `name`, or -1. */
int LinkIndex(BotPrefab const& prefab, std::string_view name) {
  for (std::size_t l = 0; l < prefab.links.size(); ++l) {
    if (View(prefab.links[l].name) == name) {
      return static_cast<int>(l);
    }
  }
  return -1;
}

/* Whether `prefab`'s link `link` hangs below its link `ancestor` (never for -1). */
bool HangsBelow(BotPrefab const& prefab, int link, int ancestor) {
  for (int l = prefab.links[link].parentLink; ancestor >= 0 && l >= 0;
       l = prefab.links[l].parentLink) {
    if (l == ancestor) {
      return true;
    }
  }
  return false;
}

/* The controllers `unit`'s robot runs, as TaskEnv::BuiltControllers lists them. */
std::vector<TaskEnv::BuiltController> BuiltControllersOf(RobotUnit const& unit) {
  std::vector<TaskEnv::BuiltController> out;
  if (!unit.controllers) {
    return out;
  }
  std::vector<RobotControllers::Controller> const& bound = unit.controllers->Controllers();
  for (std::size_t c = 0; c < bound.size(); ++c) {
    auto const source = unit.controllerSources.find(bound[c].name);
    RobotControllers::Gains gains = unit.controllers->GainsOf(static_cast<int>(c));
    out.push_back(
        {.slot = unit.slot,
         .name = bound[c].name,
         .type = bound[c].type,
         .source = source != unit.controllerSources.end() ? source->second : "scene",
         .joints = std::move(gains.joints),
         .stiffness = std::move(gains.stiffness),
         .damping = std::move(gains.damping),
         .effortLimit = std::move(gains.effortLimit),
         .params = unit.controllers->ParamsJsonOf(static_cast<int>(c))});
  }
  return out;
}

/* Logs `line` the first time this process logs it. */
void LogOncePerProcess(std::string const& line, bool warning = false) {
  static std::mutex mutex;
  static std::set<std::string, std::less<>> logged;
  std::scoped_lock const lock{mutex};
  if (logged.insert(line).second) {
    if (warning) {
      MOCHI_LOG_WARNING("%s", line.c_str());
    } else {
      MOCHI_LOG("%s", line.c_str());
    }
  }
}

/* A key an action slice takes without effect (see TaskEnv::InertKeys): the ActionSpec field, when
   it is inert for a slice of input kind `kind`, and why. */
struct SliceInertKey {
  std::string_view key;
  bool (*inert)(ActionSpec const& actionSpec, std::string_view kind);
  std::string_view reason;
};

constexpr std::array kSliceInertKeys{
    SliceInertKey{
        .key = "clampToLimits",
        .inert =
            [](ActionSpec const& actionSpec, std::string_view kind) {
              return actionSpec.clampToLimits && !actionSpec.clampToSoftLimits &&
                  (kind == kJointPositions || kind == kJointReference) &&
                  SliceFrom(actionSpec) == ActionSlice::From::Nothing;
            },
        .reason = "the deprecated clampToLimits builds no clamp on an absolute joint slice (no "
                  "deltaFrom), so its targets may leave the joint range; jointTargetClamp "
                  "\"limits\" clamps any joint slice"},
};

/* Warns, once per process for each lab and key, that lab `lab` sets `key`, which has no effect.
   Log only. */
void WarnInertKey(std::string const& lab, TaskEnv::InertKey const& key) {
  static std::mutex mutex;
  static std::set<std::pair<std::string, std::string>> warned;
  std::scoped_lock const lock{mutex};
  if (warned.emplace(lab, key.key).second) {
    MOCHI_LOG_WARNING(
        "TaskEnv: %s: %s has no effect: %s", lab.c_str(), key.key.c_str(), key.reason.c_str());
  }
}

} // namespace

/* The DR keys lab files may draw: the built-in ones and the joints' encoder offsets. */
Span<dr::KeyAlias const> task_env_internal::LabDrKeys() {
  static std::vector<dr::KeyAlias> const keys = [] {
    Span<dr::KeyAlias const> const builtins = dr::BuiltinKeys();
    std::vector<dr::KeyAlias> all(builtins.begin(), builtins.end());
    all.push_back({kJointEncoderOffsetKey, "encoder.offset"});
    return all;
  }();
  return {keys.data(), keys.size()};
}

Actor* TaskEnv::Impl::FindActor(std::string_view suffix, std::string& error) const {
  Actor* found = nullptr;
  scene->ForEachActor([&](Actor* actor) {
    std::string_view const name = actor->GetName();
    if (found == nullptr && (name == suffix || EndsWith(name, "/" + std::string{suffix}))) {
      found = actor;
    }
  });
  if (found == nullptr) {
    std::string names;
    scene->ForEachActor([&](Actor* actor) { names += std::string{"\n  "} + actor->GetName(); });
    error = "no actor named '" + std::string{suffix} + "'; the scene's actors:" + names;
  }
  return found;
}

TaskEnv::Impl::TaskObject const* TaskEnv::Impl::Object(std::string_view name, Error& error) const {
  MOCHI_ERROR_RETURN(error, nullptr);
  for (TaskObject const& object : objects) {
    if (object.name == name) {
      return &object;
    }
  }
  MOCHI_LOG_ERROR("TaskEnv: the task has no object '%s'", std::string{name}.c_str());
  MOCHI_ERROR_SET(error, "the task has no such object");
  return nullptr;
}

Actor const* TaskEnv::Impl::FrameActor(TaskObject const& object) {
  return object.links.empty() ? object.actors.front() : object.links.front();
}

void TaskEnv::Impl::SignAsBanked(
    TaskObject& object,
    recorder::BankEpisode const& episode,
    std::size_t frame) {
  if (object.actors.empty()) {
    return;
  }
  std::string_view const name = object.actors.front()->GetName();
  for (recorder::BankActor const& banked : episode.actors) {
    if (banked.runtimeName.c_str() != name || banked.rootRotations.size() < 4 * (frame + 1)) {
      continue;
    }
    real const* const q = banked.rootRotations.data() + 4 * frame;
    Quaternion const bankedObject =
        (TransformRT{Quaternion{q[0], q[1], q[2], q[3]}, Real3{0_r, 0_r, 0_r}} *
         TransformRT{object.actorFromObject.GetRotation(), Real3{0_r, 0_r, 0_r}})
            .GetRotation();
    Quaternion const reset = object.resetWorld.GetRotation();
    real dot = 0_r;
    for (int i = 0; i < 4; ++i) {
      dot += reset.data[i] * bankedObject.data[i];
    }
    if (dot < 0_r) {
      object.resetWorld.SetRotation(
          Quaternion{-reset.data[0], -reset.data[1], -reset.data[2], -reset.data[3]});
    }
    return;
  }
}

TransformRT TaskEnv::Impl::WorldFromObject(TaskObject const& object) {
  return FrameActor(object)->GetRootTransform() * object.actorFromObject;
}

std::vector<Actor const*> TaskEnv::Impl::ObjectBodies(TaskObject const& object) const {
  std::vector<Actor const*> bodies;
  for (Actor* actor : object.actors) {
    if (actor->IsStatic()) {
      continue;
    }
    if (actor->GetType() == ActorType::Rigid) {
      bodies.push_back(actor);
    } else if (actor->GetType() == ActorType::Articulated) {
      Error status;
      for (ActorHandle const handle : actor->GetNestedLinkActors(status)) {
        if (Actor const* const link = scene->GetActor(handle); !link->IsStatic()) {
          bodies.push_back(link);
        }
      }
    }
  }
  return bodies;
}

TransformRT TaskEnv::Impl::ObjectAt(TaskObject const& object, TransformRT const& worldFromSpawn) {
  return worldFromSpawn * object.spawnFromActor.front() * object.actorFromObject;
}

TransformRT TaskEnv::Impl::SpawnAt(TaskObject const& object, TransformRT const& worldFromObject) {
  return worldFromObject * Invert(object.actorFromObject) * Invert(object.spawnFromActor.front());
}

void TaskEnv::Impl::TrackActors() {
  scene->ForEachActor([this](Actor* actor) {
    ActorType const type = actor->GetType();
    if (!actor->IsNestedLinkActor() &&
        (type == ActorType::Rigid || type == ActorType::Articulated)) {
      trackedActors.push_back(actor);
    }
  });
}

bool TaskEnv::Impl::SetContactPairs(std::string& error) {
  // dr::ResolvePairs expands all pooled candidates on both sides directly without mutating aliases.
  for (ContactPairSpec const& pairs : config.contactPairs) {
    std::string pair = pairs.pair;
    if (!WriteRoleTarget(pair, units, error)) {
      return Refuse(error, "contactPairs: " + pairs.pair + ": " + error);
    }
    std::set<std::pair<ActorHandle::ValueType, ActorHandle::ValueType>> applied;
    superdex::Error status;
    for (auto const& [a, b] : dr::ResolvePairs(pair, *botScene, status)) {
      auto const lo = std::min(a->GetHandle().value, b->GetHandle().value);
      auto const hi = std::max(a->GetHandle().value, b->GetHandle().value);
      if (!applied.emplace(lo, hi).second) {
        continue;
      }
      ContactPairParamsOverride params =
          scene->HasContactPairParamsOverride(a->GetHandle(), b->GetHandle(), status)
          ? scene->GetContactPairParamsOverride(a->GetHandle(), b->GetHandle(), status)
          : ContactPairParamsOverride{};
      Overlay(pairs.params, params);
      scene->SetContactPairParamsOverride(a->GetHandle(), b->GetHandle(), params, status);
    }
    if (!status.IsOK()) {
      return Refuse(error, "contactPairs: " + pairs.pair + ": " + status.GetDescription());
    }
  }
  return true;
}

namespace {

// At scene build time an omitted field and an explicit Mochi default are indistinguishable.
// Match the legacy width, not ContactParams{}, so a future narrower default stays intact.
SmoothingOverride ApplyLabSmoothing(ContactParams& params, LabContactDefaults const& defaults) {
  if (params.penaltySmoothingHalfDistance != 0.005_r) {
    return SmoothingOverride::None;
  }
  params.penaltySmoothingHalfDistance = defaults.penaltySmoothingHalfDistance;
  if (params.penaltyThresholdDefault == 0.001_r) {
    params.penaltyThresholdDefault = defaults.penaltyThresholdDefault;
    return SmoothingOverride::WidthAndThreshold;
  }
  return SmoothingOverride::Width;
}

} // namespace

bool TaskEnv::Impl::SetContactDefaults(PhysicsProfileSettings const& physics, std::string& error) {
  auto const damping = physics.contactDamping;
  std::string problem;
  scene->ForEachActor([&](Actor* actor) {
    if (!problem.empty()) {
      return;
    }
    Error status;
    ContactParams params = actor->GetContactParams(status);
    if (!status.IsOK()) {
      // Smoothing only replaces an existing value. Require contact parameters on every
      // collider only when the lab explicitly requests a friction or damping override.
      if ((config.elastoPlasticFriction || damping) &&
          actor->GetColliderType() != ColliderType::None) {
        problem = std::string{actor->GetName()} + ": " + status.GetDescription();
      }
      return;
    }
    // A skin already received its base settings before startup randomization.
    auto const fields = smoothedActors.contains(actor) ? SmoothingOverride::None
                                                       : ApplyLabSmoothing(params, physics.contact);
    if (fields != SmoothingOverride::None) {
      smoothedActors.emplace(actor, fields);
    } else if (!config.elastoPlasticFriction && !damping) {
      return;
    }
    if (config.elastoPlasticFriction) {
      params.preferElastoPlasticFriction = *config.elastoPlasticFriction;
    }
    if (damping && params.normalViscousDampingCoefficient == 0) {
      params.normalViscousDampingCoefficient = *damping;
      dampedActors.emplace(actor->GetName());
    }
    actor->SetContactParams(params, status);
    if (!status.IsOK()) {
      problem = std::string{actor->GetName()} + ": " + status.GetDescription();
    }
  });
  return problem.empty() || Refuse(error, "contact defaults: " + problem);
}

constexpr std::string_view kParkedContactLayer = "__superdex_parked__";

namespace {

void PinActorAtCurrentPose(Actor* actor, Error& error) {
  if (actor->GetType() == ActorType::Rigid) {
    actor->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
    MOCHI_ERROR_RETURN(error);
    Real3 const comWorld = actor->GetCenterOfMassTransform(error).GetTranslation();
    MOCHI_ERROR_RETURN(error);
    std::array<int, 6> const dofs{0, 1, 2, 3, 4, 5};
    std::array<real, 6> const vals{comWorld[0], comWorld[1], comWorld[2], 0_r, 0_r, 0_r};
    actor->AddBoundaryConditionDofsWorld(dofs, vals, error);
    MOCHI_ERROR_RETURN(error);
  } else if (actor->GetType() == ActorType::Articulated) {
    int const numDofs = actor->GetNumDofs();
    if (numDofs > 0) {
      std::vector<real> zeros(static_cast<std::size_t>(numDofs), 0_r);
      actor->SetArticulatedJointVelocities({zeros.data(), zeros.size()}, error);
      MOCHI_ERROR_RETURN(error);
      std::vector<real> pose(static_cast<std::size_t>(numDofs), 0_r);
      actor->GetArticulatedPose({pose.data(), pose.size()}, error);
      MOCHI_ERROR_RETURN(error);
      std::vector<int> dofs(static_cast<std::size_t>(numDofs));
      for (int d = 0; d < numDofs; ++d) {
        dofs[static_cast<std::size_t>(d)] = d;
      }
      actor->AddBoundaryConditionDofsWorld(
          {dofs.data(), dofs.size()}, {pose.data(), pose.size()}, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
}

} // namespace

void TaskEnv::Impl::SetParkedBoundaryConditions(bool pinned, Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (TaskObject& object : objects) {
    for (std::size_t k = 0; k < object.pool.size(); ++k) {
      if (k == object.activeIndex) {
        continue;
      }
      for (Actor* const actor : object.pool[k].actors) {
        if (actor->IsStatic()) {
          continue;
        }
        actor->ClearBoundaryConditions();
        if (pinned) {
          PinActorAtCurrentPose(actor, error);
          MOCHI_ERROR_RETURN(error);
        }
      }
    }
  }
}

void TaskEnv::Impl::ParkPooledCandidate(
    TaskObject::PooledCandidate& candidate,
    int parkSlot,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  TransformRT const parkPose{
      Quaternion::Identity(), Real3{0_r, 0_r, static_cast<real>(-100 - 2 * parkSlot)}};
  std::size_t layerIdx = 0;
  for (std::size_t a = 0; a < candidate.actors.size(); ++a) {
    Actor* const actor = candidate.actors[a];
    if (layerIdx < candidate.contactLayers.size() && !candidate.contactLayers[layerIdx].empty()) {
      actor->SetContactLayer(kParkedContactLayer);
    }
    ++layerIdx;
    if (a < candidate.startupContacts.size()) {
      ActorHandle const self = actor->GetHandle();
      for (auto const& [other, dirs] : candidate.startupContacts[a]) {
        if (dirs.first) {
          scene->EnableActorContactAsymmetric(self, other, false, IncludeNestedActors::Yes, error);
          MOCHI_ERROR_RETURN(error);
        }
        if (dirs.second) {
          scene->EnableActorContactAsymmetric(other, self, false, IncludeNestedActors::Yes, error);
          MOCHI_ERROR_RETURN(error);
        }
      }
    }
    if (actor->IsStatic()) {
      continue;
    }
    actor->ClearBoundaryConditions();
    actor->SetRootTransform(parkPose * candidate.spawnFromActor[a], error);
    MOCHI_ERROR_RETURN(error);
    PinActorAtCurrentPose(actor, error);
    MOCHI_ERROR_RETURN(error);
  }
  for (Actor* const link : candidate.links) {
    if (layerIdx < candidate.contactLayers.size() && !candidate.contactLayers[layerIdx].empty()) {
      link->SetContactLayer(kParkedContactLayer);
    }
    ++layerIdx;
  }
  botScene->SetPrefabInstanceHidden(candidate.instanceName, true);
}

void TaskEnv::Impl::ActivatePooledCandidate(
    TaskObject& object,
    std::size_t activeIdx,
    TransformRT const& worldFromSpawn,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      activeIdx >= object.pool.size(), error, "TaskEnv: pooled candidate index out of range");
  MOCHI_ERROR_RETURN(error);
  // Restore the active candidate first, then park all inactive candidates so every inactive
  // candidate's contacts with the active candidate (and the rest of the scene) stay disabled.
  // Skip re-enabling contacts against any currently inactive candidate of another pooled object.
  auto const isInactivePooled = [&](ActorHandle other) {
    for (TaskObject const& obj : objects) {
      for (std::size_t k = 0; k < obj.pool.size(); ++k) {
        if (k == obj.activeIndex) {
          continue;
        }
        for (Actor const* const parked : obj.pool[k].actors) {
          if (parked->GetHandle().value == other.value) {
            return true;
          }
        }
      }
    }
    return false;
  };
  object.activeIndex = activeIdx;
  TaskObject::PooledCandidate& active = object.pool[activeIdx];
  std::size_t layerIdx = 0;
  for (std::size_t a = 0; a < active.actors.size(); ++a) {
    Actor* const actor = active.actors[a];
    if (layerIdx < active.contactLayers.size() && !active.contactLayers[layerIdx].empty()) {
      actor->SetContactLayer(active.contactLayers[layerIdx]);
    }
    ++layerIdx;
    if (a < active.startupContacts.size()) {
      ActorHandle const self = actor->GetHandle();
      for (auto const& [other, dirs] : active.startupContacts[a]) {
        if (isInactivePooled(other)) {
          continue;
        }
        if (dirs.first) {
          scene->EnableActorContactAsymmetric(self, other, true, IncludeNestedActors::Yes, error);
          MOCHI_ERROR_RETURN(error);
        }
        if (dirs.second) {
          scene->EnableActorContactAsymmetric(other, self, true, IncludeNestedActors::Yes, error);
          MOCHI_ERROR_RETURN(error);
        }
      }
    }
    if (!actor->IsStatic()) {
      actor->ClearBoundaryConditions();
      actor->SetRootTransform(worldFromSpawn * active.spawnFromActor[a], error);
      MOCHI_ERROR_RETURN(error);
      if (actor->GetType() == ActorType::Rigid) {
        actor->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
        MOCHI_ERROR_RETURN(error);
      } else if (actor->GetType() == ActorType::Articulated) {
        if (a < active.initialArticulatedPoses.size() &&
            !active.initialArticulatedPoses[a].empty()) {
          actor->SetArticulatedPoseFromJoints(
              {active.initialArticulatedPoses[a].data(), active.initialArticulatedPoses[a].size()},
              error);
          MOCHI_ERROR_RETURN(error);
        }
        int const numDofs = actor->GetNumDofs();
        if (numDofs > 0) {
          std::vector<real> zeros(static_cast<std::size_t>(numDofs), 0_r);
          actor->SetArticulatedJointVelocities({zeros.data(), zeros.size()}, error);
          MOCHI_ERROR_RETURN(error);
        }
      }
    }
  }
  for (Actor* const link : active.links) {
    if (layerIdx < active.contactLayers.size() && !active.contactLayers[layerIdx].empty()) {
      link->SetContactLayer(active.contactLayers[layerIdx]);
    }
    ++layerIdx;
  }
  int parkSlot = 0;
  for (std::size_t k = 0; k < object.pool.size(); ++k) {
    if (k == activeIdx) {
      continue;
    }
    ParkPooledCandidate(object.pool[k], parkSlot++, error);
    MOCHI_ERROR_RETURN(error);
  }
  botScene->SetPrefabInstanceHidden(active.instanceName, false);
  botScene->SetPrefabInstanceAlias(object.name, active.instanceName);
  object.activePrefab = active.prefabName;
  object.actors = active.actors;
  object.links = active.links;
  object.spawnFromActor = active.spawnFromActor;
  object.actorFromObject = active.actorFromObject;
  object.derivedMass = active.derivedMass;
  object.derivedBboxExtents = active.derivedBboxExtents;
  object.resetWorld = ObjectAt(object, worldFromSpawn);
  if (!active.editJson.empty()) {
    objectEdits[object.name] = active.editJson;
  } else {
    objectEdits.erase(object.name);
  }
}

namespace {

struct ObjectIntrinsicMetrics {
  float mass = 0.0f;
  std::array<float, 3> bboxExtents{};
};

std::vector<Actor const*> CollectIntrinsicParts(
    Scene const* scene,
    std::vector<Actor*> const& actors,
    std::vector<Actor*> const& links,
    bool& readFailed) {
  std::vector<Actor const*> parts;
  parts.reserve(links.size() + actors.size());
  for (Actor const* const link : links) {
    parts.push_back(link);
  }
  bool skipFirstArticulated = !links.empty();
  for (Actor const* const actor : actors) {
    if (actor->GetType() != ActorType::Articulated) {
      parts.push_back(actor);
    } else if (skipFirstArticulated) {
      skipFirstArticulated = false;
    } else if (scene != nullptr) {
      Error nestedErr;
      auto const nested = actor->GetNestedLinkActors(nestedErr);
      if (nestedErr.IsOK()) {
        for (ActorHandle const h : nested) {
          if (Actor const* const nestedLink = scene->GetActor(h); nestedLink != nullptr) {
            parts.push_back(nestedLink);
          }
        }
      } else {
        readFailed = true;
        MOCHI_LOG_WARNING(
            "TaskEnv: failed to read nested links for actor '%s': %s",
            actor->GetName(),
            nestedErr.GetDescription());
      }
    }
  }
  return parts;
}

float ReadObjectMassFromParts(std::vector<Actor const*> const& parts, bool partsFailed) {
  float mass = 0.0f;
  bool anyDynamic = false;
  bool massFailed = partsFailed;
  for (Actor const* const part : parts) {
    if (part->IsStatic()) {
      continue;
    }
    anyDynamic = true;
    Error massErr;
    real const m = part->GetMass(massErr);
    if (massErr.IsOK() && std::isfinite(m)) {
      mass += static_cast<float>(m);
    } else {
      massFailed = true;
      MOCHI_LOG_WARNING(
          "TaskEnv: failed to read mass for actor '%s': %s",
          part->GetName(),
          massErr.GetDescription());
    }
  }
  return (partsFailed || (anyDynamic && massFailed)) ? std::numeric_limits<float>::quiet_NaN()
                                                     : mass;
}

float ReadObjectMass(
    Scene const* scene,
    std::vector<Actor*> const& actors,
    std::vector<Actor*> const& links) {
  bool partsFailed = false;
  std::vector<Actor const*> const parts = CollectIntrinsicParts(scene, actors, links, partsFailed);
  return ReadObjectMassFromParts(parts, partsFailed);
}

ObjectIntrinsicMetrics ReadObjectIntrinsicMetrics(
    Scene const* scene,
    std::vector<Actor*> const& actors,
    std::vector<Actor*> const& links) {
  ObjectIntrinsicMetrics metrics;
  bool partsFailed = false;
  std::vector<Actor const*> const parts = CollectIntrinsicParts(scene, actors, links, partsFailed);
  metrics.mass = ReadObjectMassFromParts(parts, partsFailed);
  if (parts.empty() && !partsFailed) {
    return metrics;
  }
  TransformRT const rootFromWorld =
      parts.empty() ? TransformRT{} : Invert(parts.front()->GetRootTransform());
  bool anyBox = false;
  bool boxFailed = partsFailed;
  std::array<double, 3> lo{};
  std::array<double, 3> hi{};
  for (Actor const* const part : parts) {
    Error boxErr;
    mochi::Aabb const aabb = part->GetAabbLocal(boxErr);
    if (!boxErr.IsOK()) {
      boxFailed = true;
      MOCHI_LOG_WARNING(
          "TaskEnv: failed to read local AABB for actor '%s': %s",
          part->GetName(),
          boxErr.GetDescription());
      continue;
    }
    TransformRT const rootFromPart = rootFromWorld * part->GetRootTransform();
    Real3 const mn = aabb.GetMin();
    Real3 const mx = aabb.GetMax();
    for (int c = 0; c < 8; ++c) {
      Real3 const corner{(c & 1) ? mx[0] : mn[0], (c & 2) ? mx[1] : mn[1], (c & 4) ? mx[2] : mn[2]};
      Real3 const p = rootFromPart.TransformPoint(corner);
      for (int k = 0; k < 3; ++k) {
        auto const v = static_cast<double>(p[k]);
        if (!anyBox) {
          lo[k] = v;
          hi[k] = v;
        } else {
          lo[k] = std::min(lo[k], v);
          hi[k] = std::max(hi[k], v);
        }
      }
      anyBox = true;
    }
  }
  if (boxFailed) {
    float const nan = std::numeric_limits<float>::quiet_NaN();
    metrics.bboxExtents = {nan, nan, nan};
  } else if (anyBox) {
    for (int k = 0; k < 3; ++k) {
      metrics.bboxExtents[k] = static_cast<float>(hi[k] - lo[k]);
    }
  }
  return metrics;
}

} // namespace

void TaskEnv::Impl::RefreshObjectMassMetrics() {
  for (TaskObject& object : objects) {
    if (!object.pool.empty()) {
      for (TaskObject::PooledCandidate& cand : object.pool) {
        cand.derivedMass = ReadObjectMass(scene, cand.actors, cand.links);
      }
      object.derivedMass = object.pool[object.activeIndex].derivedMass;
    } else {
      object.derivedMass = ReadObjectMass(scene, object.actors, object.links);
    }
  }
}

bool TaskEnv::Impl::SpawnTaskObjects(
    DREpisode const& startup,
    int64_t startupEpisode,
    std::string& error) {
  superdex::Error expandStatus;
  robotics::ExpandPrefabCandidateSets(task, botScene->GetBotScenePrefab(), expandStatus);
  if (!expandStatus.IsOK()) {
    return Refuse(error, expandStatus.GetDescription());
  }
  std::set<std::string> knownPrefabs;
  for (robotics::PrefabEntry const& entry : botScene->GetBotScenePrefab().scene.spawnablePrefabs) {
    knownPrefabs.emplace(entry.name.c_str(), entry.name.size());
  }
  DREpisode const* const givenStartup = config.drValues
      ? GivenValues(*config.drValues, startupEpisode, config.drValuesCycle)
      : nullptr;
  uint64_t const startupSeed = EpisodeSeed(config.seed, startupEpisode);

  startupPrefabEntries.clear();
  prefabDraws.clear();
  hasRandomStartupPrefab = false;

  // Track per-candidate objectFrame and poseClass metadata declared on PrefabSelection::candidates.
  std::unordered_map<std::string, std::unordered_map<std::string, robotics::PrefabCandidate>>
      candidatesByObject;
  auto const addPoseDrawUnique = [&](std::string const& objName, std::string const& poseCls) {
    if (poseCls.empty()) {
      return;
    }
    for (PoseDraw const& existing : draws) {
      if (existing.object == objName && existing.poseClass == poseCls) {
        return;
      }
    }
    draws.push_back({objName, poseCls});
  };

  std::unordered_map<std::string, std::size_t> startupSelectedIndex;
  for (SpawnEntry const& entry : task.resetState) {
    DynamicArray<DynamicString> const selection = GetPrefabSelection(entry);
    if (!selection.empty()) {
      auto const typedCandidates = robotics::GetPrefabSelectionCandidates(entry);
      for (robotics::PrefabCandidate const& cand : typedCandidates) {
        std::string const objName = entry.name.c_str();
        std::string const pName = cand.prefabName.c_str();
        candidatesByObject[objName][pName] = cand;
        if (!cand.poseClass.empty()) {
          addPoseDrawUnique(objName, cand.poseClass.c_str());
        }
      }
      PrefabDraw pd;
      pd.object = entry.name.c_str();
      pd.mode = robotics::GetPrefabSelectionMode(entry);
      for (DynamicString const& p : selection) {
        std::string pname{p.c_str(), p.size()};
        if (!knownPrefabs.contains(pname)) {
          return Refuse(
              error,
              "task object " + pd.object + " PrefabSelection names unknown spawnable prefab '" +
                  pname + "'");
        }
        pd.prefabs.push_back(std::move(pname));
      }
      if (pd.mode == robotics::PrefabSelectionMode::PerEnv) {
        DynamicString const key = robotics::SpawnPrefabDRKey(pd.object);
        std::size_t idx = 0;
        bool fromGiven = false;
        if (givenStartup != nullptr) {
          for (DREpisodeEntry const& g : givenStartup->values) {
            if (View(g.key) == View(key)) {
              if (g.value.size() != 1 || g.value[0] < 0.0_r ||
                  std::floor(g.value[0]) != g.value[0] ||
                  g.value[0] >= static_cast<real>(pd.prefabs.size())) {
                return Refuse(
                    error,
                    "drValues entry '" + std::string{View(key)} +
                        "' is not a valid index into PrefabSelection");
              }
              idx = static_cast<std::size_t>(g.value[0]);
              fromGiven = true;
              break;
            }
          }
        }
        if (pd.prefabs.size() > 1) {
          hasRandomStartupPrefab = true;
          if (!fromGiven) {
            uint64_t rng = robotics::Derive(startupSeed, View(key));
            idx = std::min(
                static_cast<std::size_t>(
                    robotics::Uniform(rng, 0.0, static_cast<double>(pd.prefabs.size()))),
                pd.prefabs.size() - 1);
          }
        }
        DREpisodeEntry drawEntry;
        drawEntry.key = key;
        drawEntry.scalar = true;
        drawEntry.value.push_back(static_cast<real>(idx));
        startupPrefabEntries.push_back(std::move(drawEntry));
        startupSelectedIndex[pd.object] = idx;
      }
      prefabDraws.push_back(std::move(pd));
    }
    DynamicString const poseClass = GetPoseRandomizationClass(entry);
    if (!poseClass.empty()) {
      addPoseDrawUnique(entry.name.c_str(), poseClass.c_str());
    }
  }

  superdex::Error status;
  DynamicArray<ResolvedSpawn> const resolved =
      ResolveObjects(startupPrefabEntries, worldFromTask, status);
  if (!status.IsOK()) {
    return Refuse(error, status.GetDescription());
  }

  auto const findPrefabDraw = [&](std::string_view name) -> PrefabDraw const* {
    for (PrefabDraw const& pd : prefabDraws) {
      if (pd.object == name) {
        return &pd;
      }
    }
    return nullptr;
  };

  auto const candidateObjectFrame = [&](std::string const& objName,
                                        std::string const& prefabName) -> TransformRT {
    TransformRT frame{};
    if (auto const objIt = candidatesByObject.find(objName); objIt != candidatesByObject.end()) {
      if (auto const cIt = objIt->second.find(prefabName);
          cIt != objIt->second.end() && cIt->second.objectFrame.has_value()) {
        frame.SetTranslation(*cIt->second.objectFrame);
        return frame;
      }
    }
    if (auto const f = config.objectFrames.find(objName); f != config.objectFrames.end()) {
      std::array<double, 3> const& t = f->second.translation;
      frame.SetTranslation(
          Real3{static_cast<real>(t[0]), static_cast<real>(t[1]), static_cast<real>(t[2])});
    }
    return frame;
  };

  bool anyPooled = false;
  for (ResolvedSpawn const& spawn : resolved) {
    PrefabDraw const* const pd = findPrefabDraw(View(spawn.name));
    if (pd != nullptr && pd->mode == robotics::PrefabSelectionMode::PerEpisode) {
      anyPooled = true;
      TaskObject object{
          .name = spawn.name.c_str(),
          .activePrefab = pd->prefabs.front(),
          .activeIndex = 0,
          .candidateCount = pd->prefabs.size(),
          .selectionMode = robotics::PrefabSelectionMode::PerEpisode,
          .actors = {},
          .links = {},
          .spawnFromActor = {},
          .actorFromObject = {},
          .resetWorld = {}};
      TransformRT const spawnFromWorld = Invert(spawn.worldFromSpawn);
      for (std::size_t k = 0; k < pd->prefabs.size(); ++k) {
        std::string const& candPrefab = pd->prefabs[k];
        std::string const poolName = object.name + "__pool_" + std::to_string(k);
        std::string candEditJson;
        SpawnPrefabEdit edit;
        if (randomizer->EditsObject(View(spawn.name))) {
          edit = [&](mochi::prefab::ScenePrefab& prefab, superdex::Error& editError) {
            mochi::prefab::ScenePrefab const original = prefab;
            randomizer->EditObjectPrefab(startup, View(spawn.name), prefab, editError);
            candEditJson = DiffPrefab(original, prefab);
          };
        }
        Span<ActorHandle const> const handles = botScene->SpawnEditedPrefabInstance(
            poolName, candPrefab, spawn.worldFromSpawn, edit, status);
        if (!status.IsOK() || handles.empty()) {
          return Refuse(
              error,
              "cannot spawn pooled candidate " + poolName + " from prefab " + candPrefab + ": " +
                  status.GetDescription());
        }
        TaskObject::PooledCandidate cand;
        cand.prefabName = candPrefab;
        cand.instanceName = poolName;
        cand.editJson = std::move(candEditJson);
        cand.actorFromObject = candidateObjectFrame(object.name, candPrefab);
        for (ActorHandle const handle : handles) {
          Actor* const actor = scene->GetActor(handle);
          if (actor->IsStatic()) {
            return Refuse(
                error,
                "task object " + object.name + " PerEpisode PrefabSelection candidate '" +
                    candPrefab + "' has static actors, which cannot be pooled");
          }
          cand.actors.push_back(actor);
          cand.spawnFromActor.push_back(spawnFromWorld * actor->GetRootTransform());
          std::vector<real> initPose;
          if (actor->GetType() == ActorType::Articulated) {
            int const numDofs = actor->GetNumDofs();
            if (numDofs > 0) {
              initPose.resize(static_cast<std::size_t>(numDofs), 0_r);
              actor->GetArticulatedPose({initPose.data(), initPose.size()}, status);
              if (!status.IsOK()) {
                return Refuse(error, status.GetDescription());
              }
            }
          }
          cand.initialArticulatedPoses.push_back(std::move(initPose));
          cand.contactLayers.emplace_back(actor->GetContactLayer());
        }
        if (cand.actors.front()->GetType() == ActorType::Articulated) {
          auto const nested = cand.actors.front()->GetNestedLinkActors(status);
          if (!status.IsOK() || nested.empty()) {
            return Refuse(
                error,
                "task object " + object.name + " pooled candidate '" + candPrefab +
                    "' is an articulated actor without links: " + status.GetDescription());
          }
          for (ActorHandle const linkHandle : nested) {
            Actor* const link = scene->GetActor(linkHandle);
            cand.links.push_back(link);
            cand.contactLayers.emplace_back(link->GetContactLayer());
          }
        }
        ObjectIntrinsicMetrics const metrics =
            ReadObjectIntrinsicMetrics(scene, cand.actors, cand.links);
        cand.derivedMass = metrics.mass;
        cand.derivedBboxExtents = metrics.bboxExtents;
        object.pool.push_back(std::move(cand));
      }
      objects.push_back(std::move(object));
      continue;
    }

    // Standard single-prefab or Mode A (PerEnv) spawn: zero extra actors, zero reset cost.
    SpawnPrefabEdit edit;
    if (randomizer->EditsObject(View(spawn.name))) {
      edit = [&](mochi::prefab::ScenePrefab& prefab, superdex::Error& editError) {
        mochi::prefab::ScenePrefab const original = prefab;
        randomizer->EditObjectPrefab(startup, View(spawn.name), prefab, editError);
        if (DynamicString const changed = DiffPrefab(original, prefab); !changed.empty()) {
          objectEdits[spawn.name.c_str()] = changed;
        }
      };
    }
    Span<ActorHandle const> const handles = botScene->SpawnEditedPrefabInstance(
        spawn.name, spawn.prefabName, spawn.worldFromSpawn, edit, status);
    if (!status.IsOK() || handles.empty()) {
      return Refuse(
          error,
          "cannot spawn " + std::string{spawn.name.c_str()} + " from prefab " +
              spawn.prefabName.c_str() + ": " + status.GetDescription());
    }
    TaskObject object{
        .name = spawn.name.c_str(),
        .activePrefab = spawn.prefabName.c_str(),
        .activeIndex = startupSelectedIndex.contains(spawn.name.c_str())
            ? startupSelectedIndex.at(spawn.name.c_str())
            : 0,
        .candidateCount = pd != nullptr ? pd->prefabs.size() : 1,
        .selectionMode = robotics::PrefabSelectionMode::PerEnv,
        .actors = {},
        .spawnFromActor = {},
        .actorFromObject = {},
        .resetWorld = {}};
    TransformRT const spawnFromWorld = Invert(spawn.worldFromSpawn);
    for (ActorHandle const handle : handles) {
      Actor* const actor = scene->GetActor(handle);
      object.actors.push_back(actor);
      object.spawnFromActor.push_back(spawnFromWorld * actor->GetRootTransform());
    }
    if (object.actors.front()->GetType() == ActorType::Articulated) {
      auto const nested = object.actors.front()->GetNestedLinkActors(status);
      if (!status.IsOK() || nested.empty()) {
        return Refuse(
            error,
            "task object " + object.name +
                " is an articulated actor without links: " + status.GetDescription());
      }
      for (ActorHandle const link : nested) {
        object.links.push_back(scene->GetActor(link));
      }
    }
    object.actorFromObject = candidateObjectFrame(object.name, object.activePrefab);
    ObjectIntrinsicMetrics const metrics =
        ReadObjectIntrinsicMetrics(scene, object.actors, object.links);
    object.derivedMass = metrics.mass;
    object.derivedBboxExtents = metrics.bboxExtents;
    object.resetWorld = ObjectAt(object, spawn.worldFromSpawn);
    objects.push_back(std::move(object));
  }

  if (anyPooled) {
    // Snapshot startup actor-level contacts for every pooled actor before parking so parking
    // disables contact symmetrically even for actors on Mochi's empty default contact layer, and
    // activation restores only the contacts that were enabled at startup.
    std::vector<ActorHandle> sceneActors;
    scene->ForEachActor([&sceneActors](Actor* a) {
      if (a != nullptr && !a->IsNestedLinkActor()) {
        sceneActors.push_back(a->GetHandle());
      }
    });
    for (TaskObject& object : objects) {
      for (TaskObject::PooledCandidate& cand : object.pool) {
        cand.startupContacts.resize(cand.actors.size());
        for (std::size_t a = 0; a < cand.actors.size(); ++a) {
          ActorHandle const self = cand.actors[a]->GetHandle();
          for (ActorHandle const other : sceneActors) {
            if (other.value == self.value) {
              continue;
            }
            bool const fwd = scene->IsContactEnabled(self, other, status);
            bool const rev = scene->IsContactEnabled(other, self, status);
            if (!status.IsOK()) {
              return Refuse(error, status.GetDescription());
            }
            if (fwd || rev) {
              cand.startupContacts[a].emplace_back(other, std::pair{fwd, rev});
            }
          }
        }
      }
    }
    // Isolate the parked contact layer from every existing named contact layer and itself.
    std::vector<std::string> layers;
    scene->EnumerateContactLayerNames(
        [&layers](std::string_view layer) { layers.emplace_back(layer); });
    layers.emplace_back(kParkedContactLayer);
    for (std::string const& layer : layers) {
      if (layer.empty()) {
        continue;
      }
      scene->EnableLayerContactSymmetric(kParkedContactLayer, layer, false, status);
      if (!status.IsOK()) {
        return Refuse(error, std::string{"parked contact layer: "} + status.GetDescription());
      }
    }
    // Activate candidate 0 and park all remaining candidates before criteria/contact/settle setup.
    for (ResolvedSpawn const& spawn : resolved) {
      for (TaskObject& object : objects) {
        if (object.name == spawn.name.c_str() && !object.pool.empty()) {
          ActivatePooledCandidate(object, 0, spawn.worldFromSpawn, status);
          if (!status.IsOK()) {
            return Refuse(error, status.GetDescription());
          }
        }
      }
    }
  }

  for (auto const& [name, frame] : config.objectFrames) {
    if (std::none_of(objects.begin(), objects.end(), [&name](TaskObject const& object) {
          return object.name == name;
        })) {
      return Refuse(error, "objectFrames names " + name + ", which the task does not spawn");
    }
  }
  // A reset cannot move static actors, so their objects cannot be randomized.
  for (PoseDraw const& draw : draws) {
    Error missing;
    TaskObject const* const drawn = Object(draw.object, missing);
    if (drawn == nullptr) {
      return Refuse(
          error, "a pose class draws task object " + draw.object + ", which is not spawned");
    }
    for (Actor const* actor : drawn->actors) {
      if (actor->IsStatic()) {
        return Refuse(error, "task object " + draw.object + " has a pose class but static actors");
      }
    }
  }
  return true;
}

bool TaskEnv::Impl::BindStation(std::string& error) {
  StationSpec const& station = config.station;
  if (station.alpha.empty()) {
    return true;
  }
  for (std::size_t i = 0; i < stationBounds.size(); ++i) {
    if (hasPostResetMassDr && station.alpha[i].ends_with(".mass")) {
      return Refuse(
          error,
          "station: alpha feature '" + station.alpha[i] +
              "' cannot depend on randomized reset/interval object mass (applied after station "
              "draw)");
    }
    stationBounds[i] = ReaderOf(station.alpha[i], FeatureOptions{}, error);
    if (!stationBounds[i]) {
      return Refuse(error, "station: " + error);
    }
    if (stationBounds[i].width != 1) {
      return Refuse(error, "station: alpha's features are one value each");
    }
  }
  std::array<double, 4> const& q = station.rotation;
  stationAtZero = TransformRT{
      Normalize(Quaternion(
          static_cast<real>(q[0]),
          static_cast<real>(q[1]),
          static_cast<real>(q[2]),
          static_cast<real>(q[3]))),
      Real3{
          static_cast<real>(station.translation[0]),
          static_cast<real>(station.translation[1]),
          static_cast<real>(station.translation[2])}};
  return true;
}

bool TaskEnv::Impl::BindBasePose(std::string& error) {
  BasePoseSpec const& base = config.basePose;
  if (base.radius[1] <= 0.0 && base.rotation[1] <= 0.0) {
    return true;
  }
  if (!base.scale.empty()) {
    if (hasPostResetMassDr && base.scale.ends_with(".mass")) {
      return Refuse(
          error,
          "basePose: scale feature '" + base.scale +
              "' cannot depend on randomized reset/interval object mass (applied after basePose "
              "draw)");
    }
    basePoseScale = ReaderOf(base.scale, FeatureOptions{}, error);
    if (!basePoseScale) {
      return Refuse(error, "basePose: " + error);
    }
    if (basePoseScale.width != 1) {
      return Refuse(error, "basePose: scale is one value");
    }
  }
  for (RobotUnit* unit : units) {
    mounts.emplace_back(unit->robot, unit->robot->GetRootTransform());
  }
  for (HeldBot& bot : held) {
    Actor* const robot = bot.controllers->Robot();
    mounts.emplace_back(robot, robot->GetRootTransform());
  }
  return true;
}

TransformRT TaskEnv::Impl::EpisodeWorldFromTask() const {
  return stationBounds[0] ? StationTaskRoot(stationAlpha) : worldFromTask;
}

TransformRT TaskEnv::Impl::ObjectFromBase(TaskObject const& object) const {
  return TaskFrameUnit()->FromFrame(WorldFromObject(object));
}

int TaskEnv::Impl::RunControlStep(bool sample, std::optional<int> reapply, Error& error) {
  MOCHI_ERROR_RETURN(error, 0);
  terminations.BeginStep();
  for (std::unique_ptr<Peak> const& p : peaks) {
    p->step = -1;
  }
  ClearSubsteps();
  ClearLimits(error);
  for (int i = 0; i < substeps; ++i) {
    if (sample &&
        !(CaptureStates({trackedActors.data(), trackedActors.size()}, stateSnapshot) &&
          StatesFinite({stateSnapshot.data(), stateSnapshot.size()}))) {
      result.nonFinite = NonFiniteState();
      return i;
    }
    if (reapply && i > 0) {
      ReapplyEachSubstep(*reapply, i);
    }
    ApplyControl(error);
    for (RobotUnit* unit : units) {
      unit->controllers->UpdateLimits(error);
    }
    MOCHI_ERROR_RETURN(error, i);
    scene->Step(physicsDt);
    solved = true;
    ++step;
    CountSolverStep();
    if (sample) {
      for (std::unique_ptr<Peak> const& p : peaks) {
        p->reader.read({p->values.data(), p->values.size()});
        if (p->above) {
          float const hit = SubstepHit(p->values, *p->above);
          p->peak[0] = p->step < 0 ? hit : p->peak[0] + hit;
          p->step = step;
          continue;
        }
        for (std::size_t k = 0; k < p->values.size(); ++k) {
          float const value = p->values[k];
          if (p->step < 0 || std::isnan(value) || value > p->peak[k]) {
            p->peak[k] = value;
          }
        }
        p->step = step;
      }
      for (std::unique_ptr<Substeps> const& f : substepFeatures) {
        auto const width = static_cast<std::size_t>(f->reader.width);
        f->reader.read(
            Span<float>{f->values.data(), f->values.size()}.subspan(
                static_cast<std::size_t>(i) * width, width));
        f->step = step;
        f->count = i + 1;
      }
      terminations.SampleSubstep();
    }
  }
  return substeps;
}

void TaskEnv::Impl::ClearSubsteps() {
  for (std::unique_ptr<Substeps> const& f : substepFeatures) {
    f->step = -1;
    f->count = 0;
  }
}

void TaskEnv::Impl::Decide(Span<float const> action, Error& error) {
  MOCHI_ERROR_RETURN(error);
  lastStepReplayed = false;
  // A reset event's replayed actions (StepContext::ReplayActions) replace the policy's first.
  if (std::size_t const width = lastAction.size();
      width > 0 && (replayNext + 1) * width <= replayActions.size()) {
    action = Span<float const>{replayActions.data() + replayNext * width, width};
    ++replayNext;
    lastStepReplayed = true;
  }
  std::swap(previousAction, lastAction);
  std::copy(action.begin(), action.end(), lastAction.begin());
  // A decision that ends before its physics (a rejected effect, a non-finite action or targets)
  // has no substep samples of its own.
  ClearSubsteps();
  if (!rejectedEffect.empty()) {
    ++result.steps;
    EndNonFinite(kNonFiniteEffect, rejectedEffect);
    return;
  }
  if (auto const* const bad =
          std::find_if(action.begin(), action.end(), [](float v) { return !std::isfinite(v); });
      bad != action.end()) {
    ++result.steps;
    EndNonFinite(
        kNonFiniteAction, "action[" + std::to_string(std::distance(action.begin(), bad)) + "]");
    return;
  }
  if (config.clipActions) {
    auto const clip = static_cast<float>(*config.clipActions);
    for (float& v : lastAction) {
      v = std::clamp(v, -clip, clip);
    }
  }
  ProcessAction({lastAction.data(), lastAction.size()});
  if (!TargetsAreFinite()) {
    ++result.steps;
    EndNonFinite(kNonFiniteTargets, NonFiniteTarget());
    return;
  }
  int const stepped = RunControlStep(/*sample*/ true, result.steps, error);
  ++result.steps;
  result.advancedSeconds += physicsDt * stepped;
  botScene->CheckSensorGraph(error);
  MOCHI_ERROR_RETURN(error);
  if (!result.nonFinite.empty()) {
    EndNonFinite(kNonFiniteState, result.nonFinite);
    return;
  }
  if (!CaptureStates({trackedActors.data(), trackedActors.size()}, stateSnapshot) ||
      !StatesFinite({stateSnapshot.data(), stateSnapshot.size()})) {
    EndNonFinite(kNonFiniteState, NonFiniteState());
    return;
  }
  if (StateBoundsOn() && !WithinStateBounds()) {
    EndNonFinite(kNonFiniteBounds);
    return;
  }
  if (senseLive) {
    components->Sense(error);
    MOCHI_ERROR_RETURN(error);
  }
  ReadRecords();
  if (!terminations.Sample()) {
    EndNonFinite(kNonFiniteTermination);
    return;
  }
  EvaluateCriteriaAtDecision();
  Conclude(error);
}

bool TaskEnv::Impl::StateBoundsOn() const {
  return config.stateBounds.maxDisplacement > 0.0 || config.stateBounds.maxSpeed > 0.0;
}

DREpisode TaskEnv::Impl::DrawReset(int64_t episode) const {
  return randomizer->Draw(dr::Temporal::Reset, episode, EpisodeSeed(config.seed, episode));
}

TaskObjectPoseLookup TaskEnv::Impl::PoseLookup() const {
  return [this](std::string_view ref) { return botScene->ResolveTaskObjectPose(ref); };
}

void TaskEnv::Impl::CountSolverStep() {
  SolverStats const stats = scene->GetSolverStats();
  SolverEpisodeStats& s = result.solver;
  bool const diverged = stats.convergenceStatus == ConvergenceStatus::Diverged;
  bool const stopped = stats.convergenceStatus == ConvergenceStatus::Stopped;
  bool const atCap = newtonMaxIter > 0 && stats.maxNonLinearIters >= newtonMaxIter;
  bool const capped = diverged || (stopped && atCap);
  if (resetSettling) {
    s.settleCappedSteps += capped ? 1 : 0;
    return;
  }
  int const index = s.physicsSteps++;
  s.maxNewtonIters = std::max(s.maxNewtonIters, stats.maxNonLinearIters);
  s.maxLineSearchIters = std::max(s.maxLineSearchIters, stats.maxLineSearchIters);
  s.uncappedStoppedSteps += stopped && !atCap ? 1 : 0;
  if (!capped) {
    return;
  }
  ++s.cappedSteps;
  s.divergedSteps += diverged ? 1 : 0;
  if (s.firstCappedStep < 0) {
    s.firstCappedStep = index;
  }
  double const residual = stats.residualNorm;
  bool const finite = std::isfinite(residual);
  if (finite) {
    s.maxCappedResidual = std::max(s.maxCappedResidual, residual);
    // The decade whose lower edge is the largest at or below the residual.
    auto const decade =
        std::upper_bound(kCappedResidualEdges.begin(), kCappedResidualEdges.end(), residual) -
        kCappedResidualEdges.begin();
    ++s.cappedByResidualDecade[static_cast<std::size_t>(decade)];
  } else {
    s.nonFiniteResidual = true;
    ++s.cappedResidualNonFinite;
  }
  s.severeSteps += diverged || !finite || residual >= kSevereResidual ? 1 : 0;
}

TerminationOutcome TaskEnv::Impl::CriteriaOutcome() const {
  return criteriaAtDecisions ? decisionOutcome : botScene->GetTerminationOutcome();
}

namespace {

bool SyncComposedV3SpecOverridesFromFile(
    std::string const& existingOverrides,
    std::string const& specPath,
    std::string const& userArmSpecOverrides,
    control::RobotModel const& sharedModel,
    std::string& out,
    std::string& error) {
  std::string baseSpecText;
  if (!specPath.empty()) {
    std::ifstream specFile{specPath};
    if (!specFile) {
      return Refuse(error, specPath + ": cannot open V3 controller spec file");
    }
    std::stringstream specStream;
    specStream << specFile.rdbuf();
    baseSpecText = specStream.str();
  }
  // Do not inject position_lower/position_upper from sharedModel here: both keys are optional in
  // ControllerSpec, SetParamsWithModel reads them from sharedModel->Limits(), and injecting
  // float32-promoted-to-double mechanical limits before LoadBotScene fails SetParams's strict
  // `override <= urdf_limit` check whenever SaveToUrdfString's %g formatting rounds a float32
  // limit inward (e.g. FR3 fr3_joint1: 2.7437f = 2.7437000274658203 > 2.7437).
  return SyncSpecPatchWithSharedModel(
      existingOverrides,
      userArmSpecOverrides,
      baseSpecText,
      MakeSharedModelSpecSync(sharedModel),
      /*includePositionLimits=*/false,
      /*includeCouplings=*/false,
      out,
      error);
}

} // namespace

TaskEnv::TaskEnv() : _impl(std::make_unique<Impl>()) {}

std::unique_ptr<TaskEnv>
TaskEnv::Create(Context* context, LabConfig const& config, LabKinds const& kinds, Error& error) {
  return Create(context, config, kinds, 0, error);
}

std::unique_ptr<TaskEnv> TaskEnv::Create(
    Context* context,
    LabConfig const& config,
    LabKinds const& kinds,
    int64_t startupEpisode,
    Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  std::unique_ptr<TaskEnv> env{new TaskEnv()};
  std::string detail;
  if (!env->Build(context, config, kinds, startupEpisode, detail)) {
    if (!config.source.empty()) {
      detail += " (" + config.source + ")";
    }
    MOCHI_LOG_ERROR("TaskEnv: %s", detail.c_str());
    MOCHI_ERROR_SET(error, "the env config does not fit its files");
    return nullptr;
  }
  Impl& s = *env->_impl;
  s.spec.controlDt = s.ControlDt();
  s.spec.physicsHz = s.physicsHz;
  s.spec.maxSteps = s.maxSteps;
  s.spec.carriesEpisodeState =
      config.randomInitialStep || s.randomizer->HasRandomStartup() || s.hasRandomStartupPrefab;
  for (GlobalSpec const& global : config.globals) {
    s.spec.globalNames.push_back(global.name);
    s.spec.globalDefaults.push_back(global.defaultValue);
  }
  for (auto [specs, names] :
       {std::pair{&config.rewards, &s.spec.rewards},
        std::pair{&config.metrics, &s.spec.metrics},
        std::pair{&config.curricula, &s.spec.curricula}}) {
    for (TermSpec const& term : *specs) {
      names->push_back(term.name);
    }
  }
  return env;
}

bool TaskEnv::Build(
    Context* context,
    LabConfig const& labConfig,
    LabKinds const& kinds,
    int64_t startupEpisode,
    std::string& error) {
  Impl& s = *_impl;
  s.config = labConfig;
  if (std::string problem = CheckLabConfig(s.config); !problem.empty()) {
    return Refuse(error, std::move(problem));
  }
  LabConfig const& config = s.config;
  PhysicsProfileSettings const physics = ResolvePhysicsProfile(config);
  // A camera policy's actor may observe nothing but its cameras' images.
  if ((config.observation.empty() && config.images.empty()) || config.actions.empty()) {
    return Refuse(error, "the env needs action slices, and observation features or camera images");
  }
  s.robotics = CreateRoboticsContext();
  for (LabKinds::ControllerRegistrar const registrar : kinds.ControllerRegistrars()) {
    registrar(*s.robotics);
  }
  superdex::Error status;
  bool const composedLab = IsComposedLab(s.config);
  BotScenePrefab scenePrefab;
  if (composedLab) {
    if (!ResolveComposedLab(s.config, s.composed, error)) {
      return false;
    }
    scenePrefab = s.composed.scenePrefab;
  } else {
    BotSceneComposeResults sceneComposeRes;
    scenePrefab = ComposeBotScenePrefab(config.botScene, &sceneComposeRes, status);
    if (!status.IsOK()) {
      return Refuse(error, "cannot load " + config.botScene + ": " + status.GetDescription());
    }
    superdex::Error spawnErr;
    std::string spawnDetail;
    CheckSpawnable(sceneComposeRes, spawnDetail, spawnErr);
    if (!spawnErr.IsOK()) {
      return Refuse(
          error,
          "cannot spawn " + config.botScene + ": " +
              (spawnDetail.empty() ? std::string(spawnErr.GetDescription()) : spawnDetail));
    }
  }
  LogVerificationOnce(s.config);
  auto const isComposedSlot = [](SlotBot const& choice) {
    return choice.controllerModelSource == "golden_ir" ||
        choice.controllerModelSource == "golden_bundle";
  };
  auto const loadBotPrefab = [&s, &config](
                                 BotEntry const& entry, superdex::Error& loadStatus) -> BotPrefab {
    if (s.composed.isComposed && !s.composed.isBundleReload) {
      if (BotPrefab const* found = s.composed.BotLookup()(View(entry.path))) {
        return *found;
      }
    }
    robotics::FileBotLoader const botLoader;
    robotics::ComposeBotResults botRes;
    BotPrefab composed = robotics::ComposeBotEntry(
        entry, config.botScene, botLoader, /*validate=*/true, &botRes, loadStatus);
    if (!loadStatus.IsOK()) {
      return {};
    }
    std::string spawnDetail;
    robotics::CheckSpawnable(botRes, spawnDetail, loadStatus);
    if (!loadStatus.IsOK()) {
      MOCHI_LOG_ERROR(
          "TaskEnv: bot '%s' is not spawnable: %s", entry.name.c_str(), spawnDetail.c_str());
      return {};
    }
    return composed;
  };
  auto const inferRobot = [&s](
                              RobotRegistry const& reg,
                              BotEntry const& entry,
                              SlotBot const& choice,
                              std::string& inferErr) -> RobotRoles const* {
    if (s.composed.isComposed && !choice.robot.empty()) {
      RobotRoles const* const named = reg.Find(choice.robot);
      if (named == nullptr) {
        inferErr = "robot '" + choice.robot + "' is not in " + reg.source;
      }
      return named;
    }
    return InferRobot(reg, entry.path.c_str(), choice.robot, inferErr);
  };
  std::string const sceneLabel = !config.botScene.empty() ? config.botScene
      : !config.source.empty()                            ? config.source
                                                          : std::string{"composed scene"};
  std::string const sceneRoot = s.composed.isBundleReload && !s.composed.botsRoot.empty()
      ? s.composed.botsRoot
      : GetBotSceneBaseRoot(config.botScene, View(scenePrefab.scene.baseScene));
  std::vector<std::string_view> bots;
  if (!ChooseBots(scenePrefab, config.slots, config.heldBots, bots, error)) {
    return false;
  }
  if (!composedLab) {
    FileBotLoader botLoader;
    for (BotEntry const& entry : scenePrefab.bots) {
      std::string_view const name = View(entry.name);
      if (std::find(bots.begin(), bots.end(), name) == bots.end()) {
        continue;
      }
      std::string_view const botPath = View(entry.path);
      if (botPath.empty()) {
        continue;
      }
      ComposeBotResults botRes;
      superdex::Error botErr;
      if (IsBotArchivePath(botPath)) {
        auto extracted = robotics::ExtractBotArchiveToCache(botPath, botErr);
        if (botErr.IsOK()) {
          auto target = robotics::GetExtractedBotArchiveTarget(extracted, botErr);
          if (botErr.IsOK()) {
            BotEntry extractedEntry = entry;
            extractedEntry.path = target;
            (void)robotics::ComposeBotEntry(
                extractedEntry, config.botScene, botLoader, /*validate=*/false, &botRes, botErr);
          }
        }
      } else {
        (void)robotics::ComposeBotEntry(
            entry, config.botScene, botLoader, /*validate=*/false, &botRes, botErr);
      }
      if (!botErr.IsOK()) {
        return Refuse(
            error, "cannot compose bot '" + std::string(name) + "': " + botErr.GetDescription());
      }
      superdex::Error spawnErr;
      std::string spawnDetail;
      CheckSpawnable(botRes, spawnDetail, spawnErr);
      if (!spawnErr.IsOK()) {
        return Refuse(
            error,
            "cannot spawn bot '" + std::string(name) + "': " +
                (spawnDetail.empty() ? std::string(spawnErr.GetDescription()) : spawnDetail));
      }
    }
  }
  s.loadedBots.assign(bots.begin(), bots.end());
  // The bot scene skips a controller of a type it does not know.
  std::string const unknownType =
      ControllerProblem(scenePrefab, bots, [&s](ControllerEntry const& controller) {
        return s.robotics->IsControllerTypeRegistered(View(controller.type))
            ? std::string{}
            : "unknown type '" + std::string{View(controller.type)} + "'";
      });
  if (!unknownType.empty()) {
    return Refuse(error, sceneLabel + ": " + unknownType);
  }
  if (!s.SetUpUnits(scenePrefab, error)) {
    return false;
  }
  for (RobotUnit const* unit : s.units) {
    if (unit->robotChoice.actuatorMode == "explicit" && config.physicsHz <= 0) {
      return Refuse(
          error,
          "actuatorMode explicit needs physicsHz, the rate the robot's controller runs at, from "
          "the lab, a variant or superdex_eval --physics-hz");
    }
  }
  std::set<std::string, std::less<>> gravityCompensated;
  for (auto const& [slot, choice] : config.slots) {
    if (choice.gravityCompensated) {
      gravityCompensated.insert(choice.bot);
    }
  }
  std::optional<RobotRegistry> registry;
  for (RobotUnit const* unit : s.units) {
    if (config.robots.empty() && !unit->robotChoice.actuators.empty() &&
        unit->robotChoice.controllers.empty()) {
      return Refuse(
          error,
          "robot actuators need a robots registry or a scene actuator part (controllers {\"<scene "
          "controller>\": \"actuator\"})");
    }
  }
  if (!config.robots.empty()) {
    registry.emplace();
    if (!LoadRobotRegistry(config.robots, *registry, error)) {
      return false;
    }
  }
  // The robot's link sets and end-effector joints, which features and DR targets name by role: the
  // registry robot's that the robot's bot scene entry simulates (whose inference, if it fails, is
  // reported below), or the lab's.
  for (RobotUnit* unit : s.units) {
    if (!registry) {
      if (!LabLinkSets(unit->robotChoice.linkGroups, unit->linkSets, error)) {
        return Refuse(error, "slots." + unit->slot + "." + error);
      }
      continue;
    }
    for (BotEntry const& entry : scenePrefab.bots) {
      std::string inferError;
      RobotRoles const* const inferred = View(entry.name) == unit->robotChoice.bot
          ? inferRobot(*registry, entry, unit->robotChoice, inferError)
          : nullptr;
      if (inferred != nullptr) {
        unit->linkSets = RoleLinkSets(*inferred);
        unit->effectorJointNames = inferred->EndEffectorJoints();
      }
    }
  }
  s.scenePlanes = ScenePlanes(std::string{View(scenePrefab.scene.baseScene)}, sceneRoot);
  if (!WriteRoleTargets(s.config.dr, s.units, error)) {
    return false;
  }
  std::string drDetail;
  mochi::DynamicArray<dr::Entry> entries =
      dr::ParseEntries(s.config.dr.empty() ? "[]" : s.config.dr, status, &drDetail);
  std::vector<bool> runs(entries.size(), true);
  for (EventSpec const& event : config.events) {
    if (event.kind != kRandomizeField) {
      continue;
    }
    std::string problem;
    dr::Entry entry = RandomizeFieldEntry(event, problem);
    std::string target{entry.target.c_str()};
    if (!problem.empty() || !WriteRoleTarget(target, s.units, problem)) {
      return Refuse(error, "events: " + event.name + ": " + problem);
    }
    if (s.units.size() > 1 && !IsExplicitMultiSlotTarget(target, /*allowFilter=*/true)) {
      return Refuse(
          error,
          "events: " + event.name +
              ": a lab of several slots names bots, sensors, controllers, actuators, filters, "
              "task objects or the scene, not " +
              target);
    }
    entry.target = DynamicString(target);
    s.drawsGravity = s.drawsGravity ||
        (event.enabled && std::string_view{entry.field.c_str()} == "scene.gravity");
    bool const filtered = std::any_of(
        config.actionFilters.begin(), config.actionFilters.end(), [&target](auto const& filter) {
          return filter.kind == "diff_ik" && target == "filter/" + filter.controller;
        });
    if (target.starts_with("filter/") && (!filtered || config.robots.empty())) {
      return Refuse(
          error,
          "events: " + event.name + ": " + target + " names no diff_ik filter of a registry robot");
    }
    entries.push_back(std::move(entry));
    runs.push_back(event.enabled);
  }
  dr::NameEntries({entries.data(), entries.size()});
  for (dr::Entry const& entry : entries) {
    s.drKeys.emplace_back(dr::NameOf(entry));
    s.drWidths.emplace(dr::NameOf(entry), entry.distribution.Width());
  }
  // A disabled event never runs (LabVariant::dropEvents); its key stays, as a dropped startup
  // entry's does.
  mochi::DynamicArray<dr::Entry> running;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    if (runs[i]) {
      running.push_back(std::move(entries[i]));
    }
  }
  entries = std::move(running);
  if (config.dropStartupDr) {
    entries.erase(
        std::remove_if(
            entries.begin(),
            entries.end(),
            [](dr::Entry const& entry) { return entry.temporal == dr::Temporal::Startup; }),
        entries.end());
  }
  for (dr::Entry const& entry : entries) {
    if (entry.temporal != dr::Temporal::Startup) {
      std::string_view const fld{entry.field.c_str(), entry.field.size()};
      std::string_view const key{entry.key.c_str(), entry.key.size()};
      if (fld == "body.mass" || fld == "body.density" || fld == "body.mass_com" ||
          key == "dr/task/object_mass_com") {
        s.hasPostResetMassDr = true;
      }
    }
  }
  s.randomizer = dr::Randomizer::Create(
      {entries.data(), entries.size()}, LabDrKeys(), status, &drDetail, LabFields());
  if (!status.IsOK()) {
    return Refuse(error, "dr: " + (drDetail.empty() ? status.GetDescription() : drDetail));
  }
  DREpisode startup = s.randomizer->Draw(
      dr::Temporal::Startup,
      static_cast<int32_t>(startupEpisode),
      EpisodeSeed(config.seed, startupEpisode));
  // The given startup values of the episode the env is built for, if any; a reset refuses an
  // episode whose startup values differ.
  if (DREpisode const* const given = config.drValues
          ? GivenValues(*config.drValues, startupEpisode, config.drValuesCycle)
          : nullptr) {
    for (DREpisodeEntry& value : startup.values) {
      for (DREpisodeEntry const& entry : given->values) {
        if (entry.key == value.key) {
          value = entry;
        }
      }
    }
  }
  // A gravity-compensated robot's links carry no gravity, as the FR3's firmware compensates it;
  // every other body in the scene still falls. Startup DR may then edit any bot. A registry robot
  // takes the prefab changes its controllers need (see EditRegistryPrefab).
  // Per robot: its registry robot.
  std::vector<std::optional<RobotRoles>> unitRoles(s.units.size());
  std::vector<SlotBot> choices;
  for (RobotUnit const* unit : s.units) {
    choices.push_back(unit->robotChoice);
  }
  auto const editPrefab = [context,
                           randomizer = s.randomizer.get(),
                           startup,
                           gravityCompensated,
                           choices,
                           isComposedSlot,
                           elastoPlasticFriction = config.elastoPlasticFriction,
                           contact = physics.contact,
                           damping = physics.contactDamping,
                           smoothedSkins = &s.smoothedSkins,
                           dampedActors = &s.dampedActors](
                              BotEntry const& entry,
                              BotPrefab& prefab,
                              RobotRoles const* roles,
                              superdex::Error& editError) {
    // Mochi builds a skin's contacts from the prefab (see EditSkinContact).
    if (prefab.skin) {
      smoothedSkins->emplace(entry.name.c_str(), ApplyLabSmoothing(prefab.skin->contact, contact));
      if (elastoPlasticFriction) {
        prefab.skin->contact.preferElastoPlasticFriction = *elastoPlasticFriction;
      }
    }
    auto const choice = std::find_if(choices.begin(), choices.end(), [&entry](SlotBot const& c) {
      return View(entry.name) == c.bot;
    });
    if (choice != choices.end() && choice->pinnedRoot && !prefab.joints.empty()) {
      prefab.joints.front().type = ArticulatedJointType::Hard;
    }
    if (gravityCompensated.contains(View(entry.name))) {
      int const tool = roles != nullptr && choice != choices.end() && choice->endEffectorGravity
          ? LinkIndex(prefab, roles->toolLink)
          : -1;
      for (std::size_t l = 0; l < prefab.links.size(); ++l) {
        if (!HangsBelow(prefab, static_cast<int>(l), tool)) {
          prefab.links[l].hasGravity = false;
        }
      }
    }
    randomizer->EditBotPrefab(startup, View(entry.name), prefab, *context, editError);
    if (!editError.IsOK()) {
      MOCHI_LOG_ERROR("TaskEnv: startup DR cannot edit bot %s", entry.name.c_str());
      return;
    }
    // After startup DR, so a skin damping DR gives counts as the skin's own.
    if (damping && prefab.skin && prefab.skin->contact.normalViscousDampingCoefficient == 0) {
      prefab.skin->contact.normalViscousDampingCoefficient = *damping;
      dampedActors->emplace(prefab.name.c_str());
    }
    std::string problem;
    bool const skipPlantWrites = choice != choices.end() && isComposedSlot(*choice);
    RobotRoles pinned = roles != nullptr ? *roles : RobotRoles{};
    if (!skipPlantWrites && roles != nullptr && choice != choices.end() &&
        !PinArmSets(pinned, *choice, prefab, {}, problem)) {
      MOCHI_LOG_ERROR("TaskEnv: %s", problem.c_str());
      MOCHI_ERROR_SET(editError, "the registry robot's armature or friction set fails");
    } else if (
        !skipPlantWrites && roles != nullptr && choice != choices.end() &&
        !EditRegistryPrefab(
            *roles,
            choice->controllers,
            ArmSpecOverrides(*choice),
            choice->actuators,
            choice->endEffectorJoints == "bot",
            prefab,
            problem)) {
      MOCHI_LOG_ERROR("TaskEnv: %s", problem.c_str());
      MOCHI_ERROR_SET(editError, "the registry robot's prefab changes fail");
    } else if (
        !skipPlantWrites && roles == nullptr && choice != choices.end() &&
        !choice->actuators.empty() && !EditScenePrefab(choice->actuators, prefab, problem)) {
      MOCHI_LOG_ERROR("TaskEnv: %s", problem.c_str());
      MOCHI_ERROR_SET(editError, "the robot actuators' prefab changes fail");
    }
  };
  // A registry robot's controllers are written into its scene entry before its bot is created,
  // from its bot's nominal prefab: the registry's changes without startup DR, so a model-based
  // controller's model stays nominal under mass and inertia DR.
  bool const multiSlotCrossArm = s.units.size() > 1 && s.composed.collisionPolicy.has_value() &&
      std::ranges::find(s.composed.collisionPolicy->include, "cross_arm") !=
          s.composed.collisionPolicy->include.end();
  struct PendingCrossArmDiffIk {
    std::size_t unitIndex = 0;
    std::string overrides;
  };
  std::vector<PendingCrossArmDiffIk> pendingCrossArmDiffIks;
  for (std::size_t k = 0; registry && k < s.units.size(); ++k) {
    RobotUnit& u = *s.units[k];
    std::optional<RobotRoles>& roles = unitRoles[k];
    auto const entry =
        std::find_if(scenePrefab.bots.begin(), scenePrefab.bots.end(), [&](BotEntry const& e) {
          return View(e.name) == u.robotChoice.bot;
        });
    if (entry == scenePrefab.bots.end()) {
      return Refuse(error, sceneLabel + " has no bot '" + u.robotChoice.bot + "'");
    }
    RobotRoles const* const inferred = inferRobot(*registry, *entry, u.robotChoice, error);
    if (inferred == nullptr) {
      return Refuse(error, sceneLabel + ": " + error);
    }
    BotPrefab prefab = loadBotPrefab(*entry, status);
    if (!status.IsOK()) {
      return Refuse(error, "cannot load " + std::string{entry->path.c_str()});
    }
    prefab.worldFromRoot = entry->parentFromBot;
    if (!entry->initialPose.empty()) {
      prefab.defaultPose = entry->initialPose;
    }
    if (!CheckRobotRoles(*inferred, prefab, error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    if (std::vector<std::string> const missing =
            MissingCapabilities(*inferred, u.robotChoice.required);
        !missing.empty()) {
      return Refuse(
          error,
          config.botScene + ": robot " + inferred->name + " lacks " + missing.front() +
              ", which the task needs");
    }
    roles = *inferred;
    auto const slotModelIt = s.composed.slotModels.find(u.slot);
    ComposedSlotModel const* const slotModel =
        (slotModelIt != s.composed.slotModels.end() && slotModelIt->second.model != nullptr)
        ? &slotModelIt->second
        : nullptr;
    if (isComposedSlot(u.robotChoice)) {
      // Composed slots derive their controller model strictly from RobotDescription /
      // golden_bundle, never from an external registry URDF file.
      roles->controllerModel.clear();
    } else if (!u.robotChoice.controllerModel.empty()) {
      roles->controllerModel = u.robotChoice.controllerModel;
    }
    for (auto const* specs : {&roles->armControllers, &roles->endEffectorControllers}) {
      for (auto const& [kind, spec] : *specs) {
        s.robotSpecs.insert(spec);
      }
    }
    if (!roles->controllerModel.empty()) {
      s.controllerModels.insert(roles->controllerModel);
    }
    if (u.robotChoice.tcpFrame == "flange") {
      if (roles->toolLink.empty()) {
        return Refuse(
            error,
            config.botScene + ": robot " + roles->name + " has no arm flange for tcpFrame flange");
      }
      roles->tcp = RobotFrame{.link = roles->toolLink};
    }
    if (u.robotChoice.endEffectorGravity && roles->toolLink.empty()) {
      return Refuse(
          error,
          config.botScene + ": robot " + roles->name +
              " has no arm to keep weightless under endEffectorGravity");
    }
    // The arm's armature and friction sets (the lab's choice, else the arm's default): on the
    // nominal prefab here, which the controllers' models take, and on the plant in editPrefab. A
    // set the lab names also patches the arm's spec overrides and diff_ik's IK model.
    std::string armSpecOverrides = ArmSpecOverrides(u.robotChoice);
    std::vector<std::string> filterOverrides;
    std::vector<std::string*> patches{&armSpecOverrides};
    filterOverrides.reserve(config.actionFilters.size());
    for (ActionFilterSpec const& filter : config.actionFilters) {
      filterOverrides.push_back(
          filter.kind == "diff_ik"
              ? IkTargetFilterOverrides(filter.specOverrides, filter.targetFilter)
              : std::string{});
      if (filter.kind == "diff_ik") {
        patches.push_back(&filterOverrides.back());
      }
    }
    if (!isComposedSlot(u.robotChoice)) {
      if (!PinArmSets(*roles, u.robotChoice, prefab, patches, error)) {
        return Refuse(error, sceneLabel + ": " + error);
      }
      if (!EditRegistryPrefab(
              *roles,
              u.robotChoice.controllers,
              armSpecOverrides,
              u.robotChoice.actuators,
              u.robotChoice.endEffectorJoints == "bot",
              prefab,
              error)) {
        return Refuse(error, sceneLabel + ": " + error);
      }
    }
    // An action filter on a JSC_V3 arm takes the place of its spec's filter: the arm runs in
    // setpoint mode and tracks the filter's reference.
    auto const armController = u.robotChoice.controllers.find(std::string{kArmController});
    std::string const armFilterName = u.prefix + std::string{kArmController};
    auto const stripUnitPrefix = [&u](std::string const& name) -> std::optional<std::string> {
      if (u.prefix.empty()) {
        return name;
      }
      return name.starts_with(u.prefix) ? std::optional<std::string>{name.substr(u.prefix.size())}
                                        : std::nullopt;
    };
    bool const explicitMode = u.robotChoice.actuatorMode == "explicit";
    u.armStreams =
        ((armController != u.robotChoice.controllers.end() && armController->second == "jsc_v3") ||
         ExplicitJscV3Arm(
             u.robotChoice.controllers, u.robotChoice.actuatorMode, u.robotChoice.actuators)) &&
        std::any_of(
            config.actionFilters.begin(),
            config.actionFilters.end(),
            [&armFilterName](ActionFilterSpec const& f) { return f.controller == armFilterName; });
    for (ActionFilterSpec const& filter : config.actionFilters) {
      if ((filter.kind == "ruckig" || filter.kind == "joint_qp") &&
          filter.controller == armFilterName && filter.maxVelocity.empty() &&
          filter.maxAcceleration.empty() && filter.maxJerk.empty()) {
        control::JointTrajectoryFilterConfig limits;
        if (!ArmJointFilter(*roles, armSpecOverrides, limits, error)) {
          return Refuse(error, config.botScene + ": " + error);
        }
        s.armJointFilter = limits;
      }
    }
    // A part a joint command or an action filter drives takes the reference input (see
    // LabJointActuators; a JSC_V3 arm's streams the filter's reference).
    std::set<std::string> referenceParts;
    for (ActionSpec const& actionSpec : config.actions) {
      if (!actionSpec.command.empty()) {
        if (std::optional<std::string> const part = stripUnitPrefix(actionSpec.controller)) {
          referenceParts.insert(*part);
        }
      }
    }
    for (ActionFilterSpec const& filterSpec : config.actionFilters) {
      std::optional<std::string> const part = stripUnitPrefix(filterSpec.controller);
      if (!part) {
        continue;
      }
      std::string const arm =
          armController != u.robotChoice.controllers.end() ? armController->second : std::string{};
      if (*part != kArmController || u.armStreams || arm == "actuator" || arm == "idc_jsc") {
        referenceParts.insert(*part);
      }
    }
    if (slotModel == nullptr && u.robotChoice.driver.gravity != "none" &&
        !NominalModel(&*roles, prefab, u.driverModel, error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    bool const hasEncoderOffsets = DrawsEncoderOffsets(config) ||
        s.composed.botNominalEncoderOffsets.contains(u.robotChoice.bot);
    if (hasEncoderOffsets &&
        std::any_of(
            config.actionFilters.begin(),
            config.actionFilters.end(),
            [](ActionFilterSpec const& filter) {
              return filter.kind == "diff_ik" && filter.solver == names::kDiffIkMjlabSolver;
            })) {
      return Refuse(
          error,
          "encoder offsets need the controllers' own model of the arm, and the mjlab diff_ik "
          "filter reads the simulator's kinematics: use the diff_ik filter's model (solver "
          "\"spec\"), or keep the mjlab filter in a parity variant without encoder offsets");
    }
    if (slotModel == nullptr && u.robotChoice.gravityCompensated &&
        u.robotChoice.driver.gravity == "none" && hasEncoderOffsets &&
        !NominalModel(&*roles, prefab, u.firmwareModel, error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    std::string const driverMarker =
        (slotModel != nullptr && u.robotChoice.driver.gravity != "none")
        ? std::string{"__shared_driver__"}
        : u.driverModel;
    bool const deferSharedModel = slotModel != nullptr && slotModel->model != nullptr;
    ArmJscV3Binding armBinding;
    if (!SetUpRegistryControllers(
            *roles,
            u.robotChoice.controllers,
            u.armStreams ? std::string{"none"} : u.robotChoice.armFilter,
            armSpecOverrides,
            u.robotChoice.actuators,
            referenceParts,
            u.robotChoice.endEffectorJoints == "bot",
            u.robotChoice.explicitActuators || explicitMode,
            explicitMode,
            driverMarker,
            prefab,
            *entry,
            u.actuatorLimits,
            armBinding,
            error,
            /*skipSharedArmActuators=*/isComposedSlot(u.robotChoice),
            deferSharedModel)) {
      return Refuse(error, sceneLabel + ": " + error);
    }
    u.armV3Binding = armBinding;
    // On composed slots, strip plant armature/friction writes from LAB_JOINT_ACTUATORS specs so
    // JointActuator construction never overwrites the composed Fitted plant dynamics on the actor,
    // and populate gains-only JSC_V3/OSC_V3 specOverrides from sharedModel before LoadBotScene.
    if (isComposedSlot(u.robotChoice)) {
      for (ControllerEntry& controller : entry->controllers) {
        if (View(controller.type) == kActuatorPartType) {
          picojson::value initVal;
          std::string const initText{controller.initArgs.c_str(), controller.initArgs.size()};
          std::string parseErr;
          picojson::parse(initVal, initText.begin(), initText.end(), &parseErr);
          if (parseErr.empty() && initVal.is<picojson::object>() &&
              initVal.get<picojson::object>().contains("actuators") &&
              initVal.get<picojson::object>().at("actuators").is<picojson::array>()) {
            for (picojson::value& actVal :
                 initVal.get<picojson::object>().at("actuators").get<picojson::array>()) {
              if (actVal.is<picojson::object>()) {
                picojson::object& actObj = actVal.get<picojson::object>();
                actObj.erase("armature");
                actObj.erase("frictionloss");
                actObj.erase("viscousDamping");
              }
            }
            controller.initArgs = DynamicString{initVal.serialize().c_str()};
          }
        } else if (
            slotModel != nullptr && slotModel->model != nullptr &&
            (View(controller.type) == kJscV3Type || View(controller.type) == kOscV3Type)) {
          picojson::value paramsVal;
          std::string const paramsText{controller.params.c_str(), controller.params.size()};
          std::string parseErr;
          picojson::parse(paramsVal, paramsText.begin(), paramsText.end(), &parseErr);
          if (parseErr.empty() && paramsVal.is<picojson::object>()) {
            picojson::object& paramsObj = paramsVal.get<picojson::object>();
            std::string const existingOv = paramsObj.contains("specOverrides") &&
                    paramsObj.at("specOverrides").is<std::string>()
                ? paramsObj.at("specOverrides").get<std::string>()
                : std::string{};
            std::string const specPathStr =
                paramsObj.contains("specPath") && paramsObj.at("specPath").is<std::string>()
                ? paramsObj.at("specPath").get<std::string>()
                : std::string{};
            std::string synced;
            if (!SyncComposedV3SpecOverridesFromFile(
                    existingOv,
                    specPathStr,
                    u.robotChoice.armSpecOverrides,
                    *slotModel->model,
                    synced,
                    error)) {
              return Refuse(error, sceneLabel + ": " + error);
            }
            paramsObj["specOverrides"] = picojson::value{synced};
            controller.params = DynamicString{paramsVal.serialize().c_str()};
          }
        }
      }
    }
    u.controllerSources = RegistryControllerSources(*roles, u.robotChoice.controllers);
    // The lab's action filters shape the first unit's controllers (AddFilter).
    u.armEffort = ArmEffortTakerOf(
        u.robotChoice,
        *roles,
        prefab,
        armSpecOverrides,
        armBinding,
        k == 0 &&
            std::any_of(
                config.actionFilters.begin(),
                config.actionFilters.end(),
                [](ActionFilterSpec const& f) { return f.kind == "joint_qp"; }));
    if (!u.armEffort && slotModel != nullptr && u.robotChoice.armEffortLimitScale.has_value() &&
        armController != u.robotChoice.controllers.end() && armController->second == "idc_jsc") {
      u.armEffort = ArmEffortTaker{
          .source = "lab", .settable = true, .entryScale = u.robotChoice.armEffortLimitScale};
    }
    if (u.robotChoice.armEffortLimitScale && !u.armEffort) {
      WarnArmEffortScaleUntaken(config.source.empty() ? config.botScene : config.source, u.slot);
    }
    // On a robot whose links carry no gravity (gravityCompensated), a JSC_V3 / OSC_V3 arm commands
    // none, as on a robot whose firmware compensates all of it; otherwise it commands all modeled
    // gravity.
    if (u.robotChoice.gravityCompensated) {
      for (ControllerEntry& controller : entry->controllers) {
        if ((std::string_view{controller.type.c_str()} != kJscV3Type &&
             std::string_view{controller.type.c_str()} != kOscV3Type) ||
            controller.params.empty()) {
          continue;
        }
        picojson::value params;
        std::string const text{controller.params.c_str()};
        std::string problem;
        picojson::parse(params, text.begin(), text.end(), &problem);
        if (!problem.empty() || !params.is<picojson::object>()) {
          return Refuse(error, "a registry JSC_V3/OSC_V3's params do not parse: " + problem);
        }
        params.get<picojson::object>()["gravityCompensation"] = picojson::value{"none"};
        controller.params = DynamicString{params.serialize().c_str()};
      }
    }
    std::vector<RobotActuator> listed;
    std::string unlisted;
    if (u.robotChoice.gravityCompensated &&
        ((armController != u.robotChoice.controllers.end() && armController->second == "idc_jsc") ||
         (ParseActuators(u.robotChoice.actuators, listed, unlisted) &&
          std::any_of(listed.begin(), listed.end(), [](RobotActuator const& a) {
            return a.inverseDynamics.has_value();
          })))) {
      return Refuse(
          error,
          "idc_jsc and pd_gravity_comp compensate the robot's gravity themselves; set "
          "gravityCompensated false");
    }
    std::shared_ptr<control::RobotModel const> const slotSharedModel =
        slotModel != nullptr ? slotModel->model : nullptr;
    control::CollisionGeometry const* const slotComposedCollision =
        (slotModel != nullptr && slotModel->collisionGeometry.has_value())
        ? &*slotModel->collisionGeometry
        : nullptr;
    bool const slotRowPerLinkPair =
        slotModel != nullptr ? slotModel->collisionRowPerLinkPair : true;
    bool const slotCullByLinkSpheres =
        slotModel != nullptr ? slotModel->collisionCullByLinkSpheres : true;
    if (std::any_of(
            config.actionFilters.begin(),
            config.actionFilters.end(),
            [&armFilterName](ActionFilterSpec const& f) {
              return f.kind == "joint_qp" && f.controller == armFilterName;
            }) &&
        !CreateArmJointQp(
            *roles, prefab, armSpecOverrides, armBinding, s.armJointQp, error, slotSharedModel)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    for (std::size_t f = 0; f < config.actionFilters.size(); ++f) {
      ActionFilterSpec const& filter = config.actionFilters[f];
      if (filter.kind != "diff_ik" || filter.controller != armFilterName) {
        continue;
      }
      std::string overrides = filterOverrides[f];
      auto const spec = roles->armControllers.find("ik_jsc");
      if (spec != roles->armControllers.end() &&
          !WriteFilterDraws(
              {entries.data(), entries.size()},
              startup,
              filter.controller,
              spec->second,
              overrides,
              error)) {
        return Refuse(error, config.botScene + ": " + error);
      }
      if (multiSlotCrossArm) {
        pendingCrossArmDiffIks.push_back(
            PendingCrossArmDiffIk{.unitIndex = k, .overrides = std::move(overrides)});
      } else if (!CreateArmIk(
                     *roles,
                     prefab,
                     overrides,
                     config.physicsHz,
                     u.armIk,
                     error,
                     slotSharedModel,
                     slotComposedCollision,
                     slotRowPerLinkPair,
                     slotCullByLinkSpheres)) {
        return Refuse(error, config.botScene + ": " + error);
      }
    }
    MOCHI_LOG(
        "TaskEnv: %s simulates registry robot %s from %s",
        entry->name.c_str(),
        roles->name.c_str(),
        entry->path.c_str());
    std::string inertia;
    std::string friction;
    for (std::string const& name : roles->armJoints) {
      for (BotJointPrefab const& joint : prefab.joints) {
        if (name == joint.name.c_str()) {
          inertia += (inertia.empty() ? "" : " ") +
              (joint.inertia ? std::to_string(static_cast<double>(*joint.inertia)) : "unset");
          friction += (friction.empty() ? "" : " ") +
              std::to_string(static_cast<double>(joint.friction.coulomb)) + "/" +
              std::to_string(static_cast<double>(joint.friction.viscous));
        }
      }
    }
    MOCHI_LOG(
        "TaskEnv: %s arm rotor inertia %s, friction %s",
        entry->name.c_str(),
        inertia.c_str(),
        friction.c_str());
    u.robotChoice.baseLink = roles->baseLink;
    u.registryTcp = roles->tcp.value_or(RobotFrame{.link = roles->toolLink});
    u.collisionLinks = roles->collisionLinks;
  }
  if (!pendingCrossArmDiffIks.empty()) {
    if (!s.composed.sharedDescription.has_value()) {
      return Refuse(
          error, "diff_ik cross_arm: missing pre-merged composed multi-slot sharedDescription");
    }
    if (!s.composed.sharedCollisionGeometry.has_value()) {
      return Refuse(
          error, "diff_ik cross_arm: missing composed multi-slot sharedCollisionGeometry");
    }
    std::vector<MultiSlotArmIkSlot> ikSlots;
    for (std::size_t k = 0; k < s.units.size(); ++k) {
      RobotUnit const& u = *s.units[k];
      auto const smIt = s.composed.slotModels.find(u.slot);
      if (!unitRoles[k] || !u.registryTcp || smIt == s.composed.slotModels.end() ||
          smIt->second.model == nullptr) {
        return Refuse(
            error,
            "diff_ik cross_arm: slot '" + u.slot +
                "' lacks a composed slot model or registry role");
      }
      ikSlots.push_back(
          MultiSlotArmIkSlot{
              .prefix = u.slot + "_real_",
              .roles = &*unitRoles[k],
              .tcp = *u.registryTcp,
              .model = smIt->second.model});
    }
    for (PendingCrossArmDiffIk const& pending : pendingCrossArmDiffIks) {
      if (!CreateMultiSlotArmIk(
              *s.composed.sharedDescription,
              ikSlots,
              pending.unitIndex,
              pending.overrides,
              config.physicsHz,
              *s.composed.sharedCollisionGeometry,
              s.composed.sharedCollisionRowPerLinkPair,
              s.composed.sharedCollisionCullByLinkSpheres,
              s.units[pending.unitIndex]->armIk,
              error)) {
        return Refuse(error, sceneLabel + ": " + error);
      }
    }
  }
  // Without a registry, a scene joint controller the slot types "actuator" becomes an actuator part
  // on the slot's actuators (see SetUpSceneActuatorParts).
  for (RobotUnit* unit : s.units) {
    SlotBot const& choice = unit->robotChoice;
    if (registry || choice.controllers.empty()) {
      continue;
    }
    auto const entry =
        std::find_if(scenePrefab.bots.begin(), scenePrefab.bots.end(), [&](BotEntry const& e) {
          return View(e.name) == choice.bot;
        });
    if (entry == scenePrefab.bots.end()) {
      return Refuse(error, sceneLabel + " has no bot '" + choice.bot + "'");
    }
    BotPrefab const prefab = loadBotPrefab(*entry, status);
    if (!status.IsOK()) {
      return Refuse(error, "cannot load " + std::string{entry->path.c_str()});
    }
    std::set<std::string> referenceParts;
    auto const addPart = [&referenceParts, unit](std::string const& controller) {
      if (controller.starts_with(unit->prefix)) {
        referenceParts.insert(controller.substr(unit->prefix.size()));
      }
    };
    for (ActionSpec const& actionSpec : config.actions) {
      if (!actionSpec.command.empty()) {
        addPart(actionSpec.controller);
      }
    }
    for (ActionFilterSpec const& filterSpec : config.actionFilters) {
      addPart(filterSpec.controller);
    }
    if (!SetUpSceneActuatorParts(
            choice.controllers,
            choice.actuators,
            referenceParts,
            choice.explicitActuators || choice.actuatorMode == "explicit",
            prefab,
            *entry,
            unit->actuatorLimits,
            error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
  }
#if MOCHI_INTERNAL
  // A controller that reads its model from the bot file gets the nominal robot, whatever the edit
  // below writes into the bot's prefab (startup mass and inertia DR).
  for (BotEntry& entry : scenePrefab.bots) {
    if (s.composed.isComposed && !s.composed.isBundleReload &&
        s.composed.BotLookup()(View(entry.path)) != nullptr) {
      continue;
    }
    if (std::find(bots.begin(), bots.end(), View(entry.name)) != bots.end() &&
        !internal::SetUpControllerModels(
            entry, std::filesystem::path{config.botScene}.parent_path().string(), error)) {
      return Refuse(error, sceneLabel + ": " + error);
    }
  }
#endif // MOCHI_INTERNAL
  // The bot scene keeps the edit, so it holds nothing of this call's but the env's record of the
  // edits.
  std::vector<std::string> robotBots;
  for (RobotUnit const* unit : s.units) {
    robotBots.push_back(unit->robotChoice.bot);
  }
  auto const edit = [editPrefab, unitRoles, robotBots, botEdits = &s.botEdits](
                        BotEntry const& entry, BotPrefab& prefab, superdex::Error& editError) {
    BotPrefab const original = prefab;
    std::size_t const k = static_cast<std::size_t>(
        std::find(robotBots.begin(), robotBots.end(), View(entry.name)) - robotBots.begin());
    editPrefab(
        entry, prefab, k < unitRoles.size() && unitRoles[k] ? &*unitRoles[k] : nullptr, editError);
    if (DynamicString const changed = DiffPrefab(original, prefab); !changed.empty()) {
      (*botEdits)[entry.name.c_str()] = changed;
    }
  };
  std::string const sceneName{View(scenePrefab.metadata.name)};
  s.scene = context->CreateScene(sceneName.empty() ? kDefaultSceneName : sceneName);
  BotScene loaded = s.composed.isComposed && !s.composed.isBundleReload
      ? LoadBotScene(
            s.scene,
            scenePrefab,
            sceneRoot,
            {bots.data(), bots.size()},
            s.composed.BotLookup(),
            edit,
            context,
            s.robotics,
            status)
      : LoadBotScene(
            s.scene,
            scenePrefab,
            sceneRoot,
            {bots.data(), bots.size()},
            edit,
            context,
            s.robotics,
            status);
  if (!status.IsOK()) {
    std::string const unknown = ControllerProblem(scenePrefab, bots, &UnknownJointPdKey);
    return Refuse(
        error,
        "cannot build the bots of " + sceneLabel + ": " + status.GetDescription() +
            (unknown.empty() ? "" : " (" + unknown + ")"));
  }
  s.botScene.emplace(std::move(loaded));
  for (auto const& [instance, fields] : s.smoothedSkins) {
    if (auto const* bot = s.botScene->GetBot(instance)) {
      s.smoothedActors.emplace(bot->GetArticulatedActor(), fields);
    }
  }
  s.smoothedSkins.clear();
  for (RobotUnit* unit : s.units) {
    unit->scene = s.scene;
  }
  {
    SolverParams solver = s.scene->GetSolverParams();
    bool const backwardEuler = physics.integrationMethod != names::kBdf2;
    solver.integrationMethod =
        backwardEuler ? IntegrationMethod::BackwardEuler : IntegrationMethod::BDF2;
    if (physics.implicitNormalForceForDissipation) {
      solver.experimentalEval.implicitNormalForceForDissipation =
          *physics.implicitNormalForceForDissipation;
    }
    if (physics.fittedContactFrictionHessian) {
      solver.experimentalEval.fittedSaturationHessian.contactFriction =
          *physics.fittedContactFrictionHessian;
    }
    if (physics.newtonRelStepTol) {
      solver.nonLinearSolver.relStepTol = *physics.newtonRelStepTol;
    } else if (
        physics.baseRelStepTolReplacesScene ||
        solver.nonLinearSolver.relStepTol == mochi::kDefaultRelStepTol) {
      solver.nonLinearSolver.relStepTol = physics.baseRelStepTol;
    }
    s.scene->SetSolverParams(solver, status);
    if (!status.IsOK()) {
      return Refuse(error, status.GetDescription());
    }
  }
  if (config.lineSearchType || config.lineSearchMaxIter || config.newtonMaxIter) {
    SolverParams solver = s.scene->GetSolverParams();
    solver.nonLinearSolver.maxIter = config.newtonMaxIter.value_or(solver.nonLinearSolver.maxIter);
    solver.nonLinearSolver.lineSearchType =
        config.lineSearchType.value_or(solver.nonLinearSolver.lineSearchType);
    solver.nonLinearSolver.lineSearchMaxIter =
        config.lineSearchMaxIter.value_or(solver.nonLinearSolver.lineSearchMaxIter);
    s.scene->SetSolverParams(solver, status);
    if (!status.IsOK()) {
      return Refuse(error, status.GetDescription());
    }
  }
  double episodeS = 0.0;
  std::string taskErr;
  if (!ResolveLabTaskSpec(config, s.task, s.physicsHz, episodeS, taskErr)) {
    return Refuse(error, taskErr);
  }
  s.criteriaAtDecisions = TaskCriteriaAt(config) == names::kTaskCriteriaAtDecision;
  s.senseLive = config.senseTiming != names::kSenseTimingPrevious;
  s.worldFromTask = ComputeWorldFromTask(scenePrefab.scene, s.task);
  if (config.task.empty() && !s.BindLinkParents(error)) { // a task file's parents are objects
    return false;
  }
  s.maxSteps = config.maxSteps > 0 ? config.maxSteps
                                   : static_cast<int>(std::lround(episodeS * config.controlHz));
  if (s.maxSteps <= 0) {
    return Refuse(error, "episodeS/maxSteps must yield at least one control step");
  }
  if (!s.SpawnTaskObjects(startup, startupEpisode, error) || !s.CheckCriteria(error) ||
      !s.SetContactPairs(error) || !s.SetContactDefaults(physics, error)) {
    return false;
  }
  for (dr::Entry const& entry : entries) {
    if (entry.temporal == dr::Temporal::Reset) {
      s.episodeKeys.emplace(View(entry.key));
    }
  }
  for (PoseDraw const& draw : s.draws) {
    s.episodeKeys.emplace(View(SpawnPoseDRKey(draw.object, draw.poseClass)));
  }
  for (Impl::PrefabDraw const& pd : s.prefabDraws) {
    if (pd.mode == robotics::PrefabSelectionMode::PerEpisode) {
      s.episodeKeys.emplace(View(robotics::SpawnPrefabDRKey(pd.object)));
    }
  }
  if (!s.CheckResetDraws(error)) {
    return false;
  }

  for (std::size_t k = 0; k < s.units.size(); ++k) {
    RobotUnit& u = *s.units[k];
    std::optional<RobotRoles> const& roles = unitRoles[k];
    // On composed slots, inject the immutable shared RobotModel (from DescribeForControl or
    // golden_bundle + ControllerInertialCalibration + ControllerLimits) into every JSC_V3/OSC_V3
    // and InverseDynamicsJointActuator before binding so RobotControllers sees the exact model.
    auto const slotModelIt = s.composed.slotModels.find(u.slot);
    std::optional<TransformRT> nominalWorldFromRoot;
    if (slotModelIt != s.composed.slotModels.end() && slotModelIt->second.model != nullptr) {
      nominalWorldFromRoot = slotModelIt->second.nominalWorldFromRoot;
      std::shared_ptr<control::RobotModel const> const& sharedModel = slotModelIt->second.model;
      robotics::Bot* const bot = s.botScene->GetBot(u.robotChoice.bot);
      Actor* const actor = bot != nullptr ? bot->GetArticulatedActor() : nullptr;
      if (actor == nullptr) {
        return Refuse(
            error,
            "slots." + u.slot + ": composed bot '" + u.robotChoice.bot +
                "' has no articulated actor");
      }
      if (!ResolvePassiveDofs(*actor, *sharedModel, u.passiveDofs, error)) {
        return Refuse(error, "slots." + u.slot + ": " + error);
      }
      auto const armCtrlIt = u.robotChoice.controllers.find(std::string{kArmController});
      bool const expectsIdcJscArm =
          armCtrlIt != u.robotChoice.controllers.end() && armCtrlIt->second == "idc_jsc" &&
          !ExplicitJscV3Arm(
              u.robotChoice.controllers, u.robotChoice.actuatorMode, u.robotChoice.actuators);
      bool boundArmActuator = false;
      for (robotics::ControllerHandle const handle : bot->GetControllerHandles()) {
        robotics::ControllerBase* const ctrl = s.robotics->GetController(handle);
        if (auto* const v3 = dynamic_cast<robotics::ControllerOscV3*>(ctrl)) {
          robotics::ControllerOscV3::Params params = v3->GetParams();
          if (!u.armV3Binding.deferredParamsJson.empty() && v3->GetName() == kArmController) {
            params = robotics::LoadParamsFromPathOrJson<robotics::ControllerOscV3::Params>(
                u.armV3Binding.deferredParamsJson, status, /*allowPartial=*/false);
            if (!status.IsOK()) {
              return Refuse(
                  error,
                  "slots." + u.slot + ": failed to parse deferred V3 params on '" +
                      std::string{v3->GetName()} + "': " + status.GetDescription());
            }
          }
          params.worldGravity = s.scene->GetGravity();
          params.gravityCompensation =
              sharedModel->GetGravityCompensation() == control::GravityCompensation::None
              ? DynamicString{"none"}
              : DynamicString{"full"};
          std::string synced;
          if (!SyncComposedV3SpecOverridesFromFile(
                  std::string{params.specOverrides.c_str(), params.specOverrides.size()},
                  std::string{params.specPath.c_str(), params.specPath.size()},
                  u.robotChoice.armSpecOverrides,
                  *sharedModel,
                  synced,
                  error)) {
            return Refuse(error, "slots." + u.slot + ": " + error);
          }
          params.specOverrides = DynamicString{synced.c_str(), synced.size()};
          v3->SetParamsWithModel(params, sharedModel, status);
          if (!status.IsOK()) {
            return Refuse(
                error,
                "slots." + u.slot + ": SetParamsWithModel failed on '" +
                    std::string{v3->GetName()} + "': " + status.GetDescription());
          }
        }
        if (auto* const actuators = dynamic_cast<LabJointActuators*>(ctrl)) {
          std::vector<std::string> const& modelJoints = sharedModel->ControlledJointNames();
          std::set<std::string> const modelJointSet(modelJoints.begin(), modelJoints.end());
          real const effortScale =
              static_cast<real>(u.robotChoice.armEffortLimitScale.value_or(1.0));
          for (std::unique_ptr<robotics::InverseDynamicsJointActuator> const& idAct :
               actuators->InverseDynamicsActuators()) {
            Span<DynamicString const> const actJoints = idAct->GetJointNames();
            std::set<std::string> actJointSet;
            for (DynamicString const& j : actJoints) {
              actJointSet.emplace(j.c_str(), j.size());
            }
            if (actJoints.size() != modelJoints.size() || actJointSet != modelJointSet) {
              if (!idAct->IsModelBound()) {
                return Refuse(
                    error,
                    "slots." + u.slot +
                        ": inverse-dynamics actuator joints do not match the composed slot's "
                        "shared RobotModel and remained unbound");
              }
              continue;
            }
            bool exactOrder = true;
            for (std::size_t i = 0; i < modelJoints.size(); ++i) {
              if (std::string_view{actJoints[i].c_str(), actJoints[i].size()} != modelJoints[i]) {
                exactOrder = false;
                break;
              }
            }
            if (!exactOrder) {
              return Refuse(
                  error,
                  "slots." + u.slot +
                      ": idc_jsc InverseDynamicsJointActuator controls the same joint set as the "
                      "shared RobotModel in a different order");
            }
            idAct->SetSharedModel(sharedModel, u.passiveDofs, status, effortScale);
            if (!status.IsOK()) {
              return Refuse(
                  error,
                  "slots." + u.slot + ": SetSharedModel failed on InverseDynamicsJointActuator: " +
                      status.GetDescription());
            }
            idAct->SetNominalWorldFromRoot(nominalWorldFromRoot);
            boundArmActuator = true;
          }
        }
      }
      if (expectsIdcJscArm && !boundArmActuator) {
        return Refuse(
            error, "slots." + u.slot + ": idc_jsc arm actuator did not bind the shared RobotModel");
      }
    }
    // Unconditional invariant: no InverseDynamicsJointActuator on any slot bot may remain unbound
    // after TaskEnv::Create (whether or not the slot had a shared RobotModel).
    if (robotics::Bot const* const slotBot = s.botScene->GetBot(u.robotChoice.bot)) {
      for (robotics::ControllerHandle const handle : slotBot->GetControllerHandles()) {
        if (auto* const actuators =
                dynamic_cast<LabJointActuators*>(s.robotics->GetController(handle))) {
          for (std::unique_ptr<robotics::InverseDynamicsJointActuator> const& idAct :
               actuators->InverseDynamicsActuators()) {
            if (!idAct->IsModelBound()) {
              return Refuse(
                  error,
                  "slots." + u.slot +
                      ": inverse-dynamics actuator remained unbound at TaskEnv::Create");
            }
          }
        }
      }
    }
    u.controllers = RobotControllers::Bind(
        *s.botScene, *s.robotics, s.botScene->GetBotScenePrefab(), u.robotChoice.bot, error);
    if (!u.controllers) {
      return false;
    }
    if (slotModelIt != s.composed.slotModels.end() && slotModelIt->second.model != nullptr) {
      u.controllers->SetSharedModel(slotModelIt->second.model);
      u.controllers->SetNominalWorldFromRoot(nominalWorldFromRoot);
    }
    for (TaskEnv::BuiltController const& built : BuiltControllersOf(u)) {
      LogOncePerProcess("TaskEnv: built controller " + BuiltControllerLine(built));
    }
    u.controllers->SetActuatorLimits(u.actuatorLimits);
    if (u.robotChoice.driver.gravity != "none") {
      std::vector<std::string> const joints =
          roles ? roles->armJoints : u.controllers->PoseArmJoints();
      if (joints.empty()) {
        return Refuse(
            error,
            "slot " + u.robotChoice.bot +
                ": driver.gravity needs a registry robot's arm or an operational-space arm");
      }
      if (slotModelIt != s.composed.slotModels.end() &&
          slotModelIt->second.gravityModel != nullptr) {
        if (!u.controllers->SetDriver(
                slotModelIt->second.gravityModel,
                joints,
                {u.robotChoice.driver.totalLimit.begin(), u.robotChoice.driver.totalLimit.end()},
                error)) {
          return false;
        }
      } else {
        if (!registry) {
          auto const* const entry = std::find_if(
              scenePrefab.bots.begin(), scenePrefab.bots.end(), [&u](BotEntry const& e) {
                return View(e.name) == u.robotChoice.bot;
              });
          BotPrefab const nominal =
              entry == scenePrefab.bots.end() ? BotPrefab{} : loadBotPrefab(*entry, status);
          if (entry == scenePrefab.bots.end() || !status.IsOK() ||
              !NominalModel(nullptr, nominal, u.driverModel, error)) {
            return Refuse(error, "slot " + u.robotChoice.bot + ": the driver has no nominal model");
          }
        }
        if (!u.controllers->SetDriver(
                u.driverModel,
                joints,
                {u.robotChoice.driver.totalLimit.begin(), u.robotChoice.driver.totalLimit.end()},
                error)) {
          return false;
        }
      }
    }
    if (slotModelIt != s.composed.slotModels.end() && slotModelIt->second.gravityModel != nullptr) {
      if (roles && u.robotChoice.gravityCompensated && u.robotChoice.driver.gravity == "none" &&
          !u.controllers->SetFirmwareGravity(
              slotModelIt->second.gravityModel, roles->armJoints, error)) {
        return false;
      }
    } else if (
        !u.firmwareModel.empty() &&
        !u.controllers->SetFirmwareGravity(u.firmwareModel, roles->armJoints, error)) {
      return false;
    }
    u.robot = u.controllers->Robot();
    u.bot = s.botScene->GetBot(u.robotChoice.bot);
    if (roles) {
      u.targetConstraints = roles->targetConstraints;
      u.mountLink = roles->mountLink.empty() ? roles->toolLink : roles->mountLink;
    }
    for (RobotControllers::Controller const& controller : u.controllers->Controllers()) {
      u.initialInputs.push_back(controller.initialInput);
      u.inputs.push_back(controller.initialInput);
      u.inputKinds.push_back(controller.kind);
      if (!controller.dofs.empty()) {
        u.groups[controller.name] = controller.dofs;
      }
    }
    if (std::optional<real> const factor = u.robotChoice.armEffortLimitFactor;
        factor && !ClipArmEfforts(*u.controllers, *factor, error)) {
      return false;
    }
    // A registry gripper's end-effector joints are its actuated joints
    // (RobotRoles::EndEffectorJoints); its width controller also holds the passive ones.
    if (auto const group = u.groups.find(kEndEffectorController);
        roles && roles->width && group != u.groups.end()) {
      Error shapeStatus;
      ArticulatedShapeInfo const shape = u.robot->GetArticulatedShapeInfo(shapeStatus);
      if (!shapeStatus.IsOK()) {
        return Refuse(
            error,
            std::string{"the robot's joints cannot be read: "} + shapeStatus.GetDescription());
      }
      std::vector<std::string> const& actuated = roles->EndEffectorJoints();
      std::vector<int> dofs;
      for (int const d : group->second) {
        for (std::size_t j = 0; j < shape.dofInfo.size(); ++j) {
          ArticulatedDofInfo const& info = shape.dofInfo[j];
          if (d >= info.offset && d < info.offset + info.GetSize() &&
              std::find(actuated.begin(), actuated.end(), std::string_view{shape.jointNames[j]}) !=
                  actuated.end()) {
            dofs.push_back(d);
          }
        }
      }
      group->second = std::move(dofs);
    }
    // A gripper holds the closure nearest its start.
    if (int const effector = u.controllers->Find(kEndEffectorController);
        roles && roles->width && effector >= 0) {
      RobotControllers::Controller const& bound = u.controllers->Controllers()[effector];
      std::vector<real>& start = u.initialInputs[effector];
      if (bound.kind == kClosure) {
        u.controllers->CurrentInput(effector, start, ErrorAssert{});
        for (real& value : start) {
          value = std::clamp(value, 0_r, 1_r);
        }
      } else if (bound.type == kActuatorPartType) {
        // A reference input's positions.
        auto const positions = start.begin() + static_cast<std::ptrdiff_t>(bound.dofs.size());
        std::vector<double> const targets =
            roles->width->Targets(roles->width->Closure({start.begin(), positions}));
        std::copy(targets.begin(), targets.end(), start.begin());
      }
      u.inputs[effector] = start;
    }
    std::string const baseLink =
        u.robotChoice.baseLink.empty() ? u.controllers->RootLink() : u.robotChoice.baseLink;
    u.baseLinkName = baseLink;
    u.baseIsRoot = baseLink == u.controllers->RootLink();
    u.baseLink = u.FindRobotLink(baseLink, error);
    if (u.baseLink == nullptr) {
      return false;
    }
    u.frameLink = u.robotChoice.taskFrame.empty() ? u.baseLink
                                                  : u.FindRobotLink(u.robotChoice.taskFrame, error);
    if (u.frameLink == nullptr) {
      return false;
    }
    Quaternion const turn = Normalize(u.robotChoice.taskFrameRotation);
    u.frameTurned =
        turn.data[0] != 0 || turn.data[1] != 0 || turn.data[2] != 0 || turn.data[3] != 1;
    u.frameRotation = turn;
  }

  for (std::string const& name : config.heldBots) {
    if (std::any_of(s.units.begin(), s.units.end(), [&name](RobotUnit const* u) {
          return u->robotChoice.bot == name;
        })) {
      error = "heldBots: " + name + " is a robot the env drives";
      return false;
    }
    Impl::HeldBot bot{.name = name, .controllers = nullptr, .inputs = {}};
    bot.controllers = RobotControllers::Bind(
        *s.botScene, *s.robotics, s.botScene->GetBotScenePrefab(), name, error);
    if (!bot.controllers) {
      error = "heldBots: " + error;
      return false;
    }
    for (RobotControllers::Controller const& controller : bot.controllers->Controllers()) {
      bot.inputs.push_back(controller.initialInput);
    }
    s.held.push_back(std::move(bot));
  }
  s.substeps = s.physicsHz / config.controlHz;
  s.physicsDt = 1.0 / s.physicsHz;
  if (!config.sharedIk.spec.empty() && !s.BindSharedIk(scenePrefab, error)) {
    return false;
  }
  // A Desk load needs endEffectorGravity, which needs a registry robot with an arm.
  if (config.deskLoad.mass != 0.0) {
    if (unitRoles.empty() || !unitRoles.front().has_value()) {
      return Refuse(error, "deskLoad requires a registered robot role on the primary slot");
    }
    if (!s.BindDeskLoad(*unitRoles.front(), error)) {
      return false;
    }
  }
  RobotUnit::ObjectPoses objectPoses;
  if (std::ranges::any_of(config.actionFilters, [](ActionFilterSpec const& filterSpec) {
        return !filterSpec.collisionObjects.empty();
      })) {
    for (std::size_t i = 0; i < s.objects.size(); ++i) {
      objectPoses.emplace_back(
          s.objects[i].name, [impl = &s, i] { return Impl::WorldFromObject(impl->objects[i]); });
    }
  }
  if (std::string const problem = CheckJointQpFaultTerminations(config); !problem.empty()) {
    return Refuse(error, problem);
  }
  for (ActionFilterSpec const& filterSpec : config.actionFilters) {
    if (!s.AddFilter(filterSpec, objectPoses, error)) {
      return Refuse(error, error);
    }
  }
  if (!s.BindEntities(error)) {
    return false;
  }
  s.features = s.Features();
  if (!s.entityClash.empty()) {
    return Refuse(error, "entities: '" + s.entityClash + "' already names a pose or a joint group");
  }
  if (!(config.stateBounds.maxDisplacement >= 0.0) || !(config.stateBounds.maxSpeed >= 0.0)) {
    return Refuse(error, "stateBounds: maxDisplacement and maxSpeed must not be negative");
  }
  if (!s.BindResetValidity(error) || !s.BindResetDepenetration(error) ||
      !s.BindJointGroups(error) || !s.BindMeasurements(error)) {
    return false;
  }
  Features& actions = s.spec.action;
  std::size_t lastUnit = 0;
  std::vector<OffsetOutput> offsetOutputs;
  for (ActionSpec const& actionSpec : config.actions) {
    std::string_view controllerName;
    RobotUnit* const unit = s.UnitOf(actionSpec.controller, controllerName);
    std::size_t const k =
        static_cast<std::size_t>(std::find(s.units.begin(), s.units.end(), unit) - s.units.begin());
    if (unit == nullptr || k < lastUnit) {
      return Refuse(
          error,
          "an action slice drives '" + actionSpec.controller +
              "': each drives a slot's robot's controller (\"<slot>.<controller>\" in a lab of "
              "several slots), the robots' slices in the bot scene's slot order");
    }
    if (k != lastUnit) {
      unit->actionOffset = actions.Dim();
    }
    lastUnit = k;
    if (s.units.size() == 1 && !unit->prefix.empty() &&
        unit->controllers->Find(actionSpec.controller) >= 0) {
      return Refuse(
          error,
          "'" + actionSpec.controller + "' is a controller's own name and names slot '" +
              unit->slot + "' too; rename the controller");
    }
    int const c = unit->controllers->Find(controllerName);
    if (c < 0) {
      return Refuse(
          error,
          "an action slice drives controller '" + actionSpec.controller +
              "', which the robot lacks");
    }
    RobotControllers::Controller const& controller = unit->controllers->Controllers()[c];
    if (!actionSpec.stream.empty() || !actionSpec.posture.empty()) {
      ActionFilter const* const filter = unit->actionManager.FilterOf(c);
      if (c != unit->ikArm || filter == nullptr || !filter->Conditioning()) {
        return Refuse(
            error,
            "a stream or posture slice drives a diff_ik arm (the spec solver's), not controller " +
                controller.name);
      }
      if (actionSpec.posture.empty()) {
        unit->actionManager.AddStream(
            c,
            s.ComponentOutput(actionSpec.stream + ".stream"),
            [unit](TransformRT const& fromBase) {
              return unit->baseIsRoot ? fromBase
                                      : RelativePose(
                                            unit->robot->GetRootTransform(),
                                            unit->baseLink->GetRootTransform() * fromBase);
            },
            s.physicsDt);
        continue;
      }
      std::size_t const width = controller.dofs.size();
      if (actionSpec.scale.size() != 1 && actionSpec.scale.size() != width) {
        return Refuse(
            error,
            "the posture slice of controller " + controller.name + " needs 1 or " +
                std::to_string(width) + " scales");
      }
      actions.names.push_back(names::FeatureOf(actionSpec.controller, kPostureDeltaAction));
      actions.widths.push_back(static_cast<int>(width));
      unit->actionWidth += static_cast<int>(width);
      unit->actionManager.AddPosture(
          c,
          actionSpec.scale.size() == 1 ? std::vector<real>(width, actionSpec.scale[0])
                                       : actionSpec.scale,
          actionSpec.posture == "absolute",
          s.ComponentOutput(actionSpec.stream + ".posture_stream"),
          s.physicsDt);
      continue;
    }
    if (!actionSpec.command.empty()) {
      if (!s.TakesJointCommands(controller) || unit->inputKinds[c] != kJointReference) {
        return Refuse(
            error,
            "a " + actionSpec.command +
                " command drives an actuator part whose joints have pd or ideal_pd actuators, "
                "not controller " +
                controller.name);
      }
      std::size_t const width = controller.dofs.size();
      if (actionSpec.scale.size() != 1 && actionSpec.scale.size() != width) {
        return Refuse(
            error,
            "the " + actionSpec.command + " command of controller " + controller.name +
                " needs 1 or " + std::to_string(width) + " scales");
      }
      if (!actionSpec.clipEach.empty() && actionSpec.clipEach.size() != width) {
        return Refuse(
            error,
            "the " + actionSpec.command + " command of controller " + controller.name +
                ": clipEach takes " + std::to_string(width) + " values, one per action value");
      }
      bool const velocity = actionSpec.command == names::kCommandVelocity;
      actions.names.push_back(
          names::FeatureOf(
              actionSpec.controller, velocity ? kJointVelocityAction : kJointEffortAction));
      actions.widths.push_back(static_cast<int>(width));
      unit->actionWidth += static_cast<int>(width);
      unit->actionManager.AddJointCommand(
          {.target = velocity ? ActionManager::JointCommand::Target::Velocity
                              : ActionManager::JointCommand::Target::Effort,
           .controller = c,
           .dofs = static_cast<int>(width),
           .scale = actionSpec.scale.size() == 1 ? std::vector<real>(width, actionSpec.scale[0])
                                                 : actionSpec.scale,
           .clip = actionSpec.clip,
           .clipEach = actionSpec.clipEach});
      continue;
    }
    std::optional<ActionSlice> slice = s.MakeSlice(*unit, actionSpec, c, error);
    if (!slice) {
      return false;
    }
    if (std::string_view const output = OffsetOutputOf(actionSpec); !output.empty()) {
      offsetOutputs.push_back(
          {.controller = actionSpec.controller,
           .output = std::string{output},
           .width = slice->Width()});
    }
    std::string_view const kind = unit->inputKinds[c];
    for (SliceInertKey const& rule : kSliceInertKeys) {
      if (rule.inert(actionSpec, kind)) {
        s.inertKeys.push_back(
            {.key = "actions[" + std::to_string(&actionSpec - config.actions.data()) + "]." +
                 std::string{rule.key},
             .reason = "controller " + actionSpec.controller + ": " + std::string{rule.reason}});
        WarnInertKey(config.source.empty() ? config.botScene : config.source, s.inertKeys.back());
      }
    }
    if (slice->Shaped() &&
        ((kind != kPose && !actionSpec.maxLead.empty()) || actionSpec.actionMap == "square")) {
      return Refuse(
          error,
          "the action slice of controller " + actionSpec.controller +
              ": the legacy action path (noiseStd, targetConstraints or a pose's ema) takes no "
              "joint maxLead or actionMap \"square\"");
    }
    std::string name = names::FeatureOf(
        actionSpec.controller,
        kind == kPose          ? kPoseAction
            : kind == kClosure ? kClosureAction
                               : kJointPositionsAction);
    if (!actionSpec.deltaFrom.empty()) {
      name += kDeltaActionSuffix;
    }
    actions.names.push_back(std::move(name));
    actions.widths.push_back(slice->Width());
    unit->actionWidth += slice->Width();
    unit->actionManager.AddSlice(
        std::move(*slice),
        c,
        actionSpec.substeps,
        actionSpec.deltaFrom == names::kDeltaFromFilter     ? DeltaAnchor::Filter
            : actionSpec.deltaFrom == names::kDeltaFromStop ? DeltaAnchor::Stop
                                                            : DeltaAnchor::Held);
  }
  for (RobotUnit* unit : s.units) {
    unit->actionManager.SetRandomness(s.episodeSeed, unit->prefix, config.actionHoldProbability);
  }
  s.ResetActions();
  s.lastAction.assign(actions.Dim(), 0.0f);
  s.previousAction = s.lastAction;
  s.gravity = s.scene->GetGravity();
  for (GlobalSpec const& global : config.globals) {
    s.globalNames.push_back(global.name);
    s.globals.push_back(*global.evalValue);
    s.globalsRead.push_back(false);
  }
  s.components = std::make_unique<ComponentRunner>(s);
  std::vector<EventSpec> componentEvents;
  std::copy_if(
      config.events.begin(),
      config.events.end(),
      std::back_inserter(componentEvents),
      [](EventSpec const& event) { return event.kind != kRandomizeField; });
  if (!s.components->Bind(componentEvents, config.commands, kinds, error) ||
      !CheckGainCommands(config, s.components->Values(), error) ||
      !CheckOffsetOutputs(offsetOutputs, s.components->Values(), error) || !s.BindStation(error) ||
      !s.BindBasePose(error) || !s.BindTerms(kinds, error) || !s.BindTerminations(error) ||
      !s.AddFeatures(
          config.observation,
          /*isRecord*/ false,
          "observation",
          kObservationNoiseKey,
          s.observation,
          s.spec.observation,
          error) ||
      !s.AddFeatures(
          config.critic,
          /*isRecord*/ false,
          "critic",
          kCriticNoiseKey,
          s.critic,
          s.spec.critic,
          error) ||
      !s.AddFeatures(
          config.record,
          /*isRecord*/ true,
          {},
          {},
          s.record,
          s.spec.record,
          error) ||
      !s.CheckGlobalsRead(error)) {
    return false;
  }
  s.observationGraph.Build({}, status);
  if (!status.IsOK()) {
    return Refuse(error, std::string{"feature sensors: "} + status.GetDescription());
  }
  s.recordStage.resize(s.spec.record.Dim());
  s.recordRow.resize(s.spec.record.Dim());
  s.TrackActors();

  for (RobotUnit* unit : s.units) {
    unit->FindEffectors();
  }
  if (!s.ApplyNominalEncoderOffsets(error)) {
    return false;
  }

  s.randomizer->Bind(*s.botScene, status, &drDetail, [&s](std::string_view selector) {
    return s.DelayTarget(selector);
  });
  s.SetParkedBoundaryConditions(false, status);
  if (status.IsOK()) {
    s.randomizer->ApplyStartup(startup, status);
  }
  if (status.IsOK()) {
    s.SetParkedBoundaryConditions(true, status);
  }
  if (!status.IsOK()) {
    return Refuse(error, "dr: " + (drDetail.empty() ? status.GetDescription() : drDetail));
  }
  s.SnapshotContactPairs(status);
  if (!status.IsOK()) {
    return Refuse(error, std::string{"contact pairs: "} + status.GetDescription());
  }
  for (auto& [mountActor, scenePose] : s.mounts) {
    scenePose = mountActor->GetRootTransform();
  }
  // Startup DR may rotate a robot's mount or change gravity; keep controller gravity in the
  // nominal parentFromBot frame before settle steps run.
  for (RobotUnit* unit : s.units) {
    unit->controllers->RefreshGravity();
  }
  // The startup values, which `dr.<key>` reads from the first reset's events on.
  s.SetDrValues(DREpisode{});

  s.BindCameras(status);
  if (!status.IsOK()) {
    return Refuse(error, std::string{"cameras: "} + status.GetDescription());
  }
  if (!s.ResolveImages(error)) {
    return false;
  }
  // Let the objects come to rest and the robot settle before the baseline.
  s.SetInitialInputs();
  Error settle;
  for (int i = 0; i < config.settleSteps && settle.IsOK(); ++i) {
    s.RunControlStep(/*sample*/ false, /*reapply*/ std::nullopt, settle);
  }
  StateHandle const baseline = s.scene->CaptureState(settle);
  if (!settle.IsOK()) {
    return Refuse(error, std::string{"the scene does not settle: "} + settle.GetDescription());
  }
  s.baseline = baseline;
  return true;
}

TaskEnv::~TaskEnv() {
  Impl& s = *_impl;
  if (s.botScene) {
    s.botScene->StopTermination();
  }
  if (s.baseline) {
    s.scene->ReleaseState(*s.baseline);
  }
  // Before the bot scene, whose controllers are its arms.
  s.sharedIk.reset();
  s.botScene.reset();
  if (s.scene != nullptr) {
    s.scene->GetContext()->DestroyScene(s.scene);
  }
  DestroyRoboticsContext(s.robotics);
}

void TaskEnv::Reset(int64_t episode, Error& error) {
  MOCHI_ERROR_RETURN(error);
  _impl->resetSerial = NextSerial();
  _impl->ResetEpisode(episode, nullptr, 0, 0, error);
}

void TaskEnv::Reset(
    int64_t episode,
    superdex::recorder::FrameBank const& bank,
    int64_t bankEpisode,
    int64_t frame,
    Error& error) {
  Reset(episode, bank, bankEpisode, frame, /*expectDifferentDr*/ false, error);
}

void TaskEnv::Reset(
    int64_t episode,
    superdex::recorder::FrameBank const& bank,
    int64_t bankEpisode,
    int64_t frame,
    bool expectDifferentDr,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  s.ready = false;
  s.resetSerial = NextSerial();
  std::string detail;
  // Bound for this reset alone, so not owned; only its frame is checked.
  bool const hasFrame = bankEpisode >= 0 && std::cmp_less(bankEpisode, bank.episodes.size()) &&
      frame >= 0 && std::cmp_less(frame, bank.episodes[bankEpisode].frames.size());
  std::optional<Impl::BoundFrames> bound = s.BindBank(
      std::shared_ptr<superdex::recorder::FrameBank const>{std::shared_ptr<void>{}, &bank},
      std::pair{hasFrame ? bankEpisode : 0, hasFrame ? frame : 0},
      detail);
  if (!bound) {
    MOCHI_LOG_ERROR("TaskEnv: %s", detail.c_str());
    MOCHI_ERROR_SET(error, "the frame bank does not fit the env");
    return;
  }
  bound->expectDifferentDr = expectDifferentDr;
  s.ResetEpisode(episode, &*bound, bankEpisode, frame, error);
}

void TaskEnv::WriteObservation(Span<float> out, Error& error) const {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      out.size() != static_cast<std::size_t>(_impl->spec.observation.Dim()),
      error,
      "the observation buffer is not Spec().observation.Dim() long");
  MOCHI_ERROR_IF(!_impl->ready, error, "the env has no state to read before a successful reset");
  MOCHI_ERROR_RETURN(error);
  Impl::Write(_impl->observation, out.data());
}

void TaskEnv::WriteCritic(Span<float> out, Error& error) const {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      out.size() != static_cast<std::size_t>(_impl->spec.critic.Dim()),
      error,
      "the critic buffer is not Spec().critic.Dim() long");
  MOCHI_ERROR_IF(!_impl->ready, error, "the env has no state to read before a successful reset");
  MOCHI_ERROR_RETURN(error);
  Impl::Write(_impl->critic, out.data());
}

void TaskEnv::SetGlobals(Span<float const> values, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      values.size() != _impl->globals.size(), error, "the globals are not one value per global");
  MOCHI_ERROR_RETURN(error);
  _impl->globals.assign(values.begin(), values.end());
}

Outputs const& TaskEnv::ComponentOutputs() const {
  return _impl->components->Values();
}

TransformRT TaskEnv::WorldFromBase() const {
  return _impl->TaskFrameUnit()->WorldFromFrame();
}

TransformRT TaskEnv::WorldFromBase(std::string_view slot, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  for (RobotUnit const* unit : _impl->units) {
    if (unit->slot == slot) {
      return unit->WorldFromFrame();
    }
  }
  MOCHI_ERROR_SET(error, "the lab chooses no such slot");
  return {};
}

void TaskEnv::WriteRecord(Span<float> out, Error& error) const {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      out.size() != static_cast<std::size_t>(_impl->spec.record.Dim()),
      error,
      "the record buffer is not Spec().record.Dim() long");
  MOCHI_ERROR_IF(!_impl->ready, error, "the env has no state to read before a successful reset");
  MOCHI_ERROR_RETURN(error);
  std::copy(_impl->recordRow.begin(), _impl->recordRow.end(), out.begin());
}

void TaskEnv::WriteTerms(
    Span<float> rewards,
    Span<float> metrics,
    Span<float> curricula,
    Error& error) const {
  MOCHI_ERROR_RETURN(error);
  Terms const& terms = *_impl->terms;
  MOCHI_ERROR_IF(
      rewards.size() != terms.Rewards().size() || metrics.size() != terms.Metrics().size() ||
          curricula.size() != terms.Contributions().size(),
      error,
      "the term buffers do not fit Spec().rewards, metrics and curricula");
  MOCHI_ERROR_RETURN(error);
  // A decision that did not step evaluated no terms.
  bool const stepped = _impl->result.outcome != TaskOutcome::NonFinite;
  auto const write = [stepped](std::vector<float> const& values, Span<float> out) {
    if (stepped) {
      std::copy(values.begin(), values.end(), out.begin());
    } else {
      std::fill(out.begin(), out.end(), 0.0f);
    }
  };
  write(terms.Rewards(), rewards);
  write(terms.Metrics(), metrics);
  std::copy(terms.Contributions().begin(), terms.Contributions().end(), curricula.begin());
}

void TaskEnv::Step(Span<float const> action, Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  MOCHI_ERROR_IF(
      action.size() != static_cast<std::size_t>(s.spec.action.Dim()),
      error,
      "the action is not Spec().action.Dim() long");
  MOCHI_ERROR_IF(!s.ready, error, "the env steps only after a successful reset");
  MOCHI_ERROR_IF(Done(), error, "the episode is already done");
  s.Decide(action, error);
  if (!error.IsOK()) {
    s.ready = false;
    return;
  }
  if (Done()) {
    s.terms->End(s.result.steps, s.result.outcome);
  }
}

StepAppliedAction TaskEnv::LastAppliedAction() const {
  // Return the raw pre-clip tape row on replay steps (matching policy steps, which log raw
  // proposals before config.clipActions).
  if (!_impl->lastStepReplayed) {
    return {};
  }
  std::size_t const width = _impl->lastAction.size();
  return {
      .action = {_impl->replayActions.data() + (_impl->replayNext - 1) * width, width},
      .replayed = true,
  };
}

std::vector<real> const& TaskEnv::InitialInput(std::string_view controller, Error& error) const {
  static std::vector<real> const kNone;
  MOCHI_ERROR_RETURN(error, kNone);
  std::string_view name;
  RobotUnit const* const unit = _impl->UnitOf(controller, name);
  int const c = unit != nullptr ? unit->controllers->Find(name) : -1;
  MOCHI_ERROR_IF(c < 0, error, "the robot has no such controller");
  MOCHI_ERROR_RETURN(error, kNone);
  return unit->initialInputs[c];
}

std::vector<real> TaskEnv::CurrentInput(std::string_view controller, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  std::string_view name;
  RobotUnit const* const unit = _impl->UnitOf(controller, name);
  int const c = unit != nullptr ? unit->controllers->Find(name) : -1;
  MOCHI_ERROR_IF(c < 0, error, "the robot has no such controller");
  MOCHI_ERROR_RETURN(error, {});
  std::vector<real> input;
  unit->CurrentInput(c, input);
  return input;
}

EnvSpec const& TaskEnv::Spec() const {
  return _impl->spec;
}

bool TaskEnv::Done() const {
  return _impl->result.outcome != TaskOutcome::Running;
}

TaskEpisodeResult const& TaskEnv::Result() const {
  return _impl->result;
}

TransformRT TaskEnv::PoseFromBase(std::string_view object, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  Impl const& s = *_impl;
  if (auto const pose = s.features.poses.find(object); pose != s.features.poses.end()) {
    return pose->second();
  }
  Impl::TaskObject const* const found = s.Object(object, error);
  return found != nullptr ? s.ObjectFromBase(*found) : TransformRT{};
}

bool TaskEnv::HasFeature(std::string_view name, bool record) const {
  FeatureOptions options;
  options.record = record;
  std::string error;
  return static_cast<bool>(_impl->ReaderOf(name, options, error));
}

std::vector<std::string> TaskEnv::PoseNames() const {
  Impl const& s = *_impl;
  std::vector<std::string> names;
  names.reserve(s.features.poses.size() + s.objects.size());
  for (auto const& [name, pose] : s.features.poses) {
    names.push_back(name);
  }
  for (Impl::TaskObject const& object : s.objects) {
    names.push_back(object.name);
  }
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  return names;
}

TransformRT TaskEnv::ResetPoseFromBase(std::string_view object, Error& error) const {
  Impl const& s = *_impl;
  Impl::TaskObject const* const found = s.Object(object, error);
  return found != nullptr ? s.TaskFrameUnit()->FromFrame(found->resetWorld) : TransformRT{};
}

void TaskEnv::SetJoints(std::string_view controller, Span<real const> positions, Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::string message;
  auto const [unit, c] = _impl->JointController(controller, message);
  if (unit == nullptr) {
    MOCHI_LOG_ERROR("TaskEnv: %s", message.c_str());
    MOCHI_ERROR_SET(error, "the robot has no such joint controller");
    return;
  }
  _impl->SetJoints(*unit, c, positions, error);
}

void TaskEnv::PoseJoints(std::string_view controller, Span<real const> positions, Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::string message;
  auto const [unit, c] = _impl->JointController(controller, message);
  if (unit == nullptr) {
    MOCHI_LOG_ERROR("TaskEnv: %s", message.c_str());
    MOCHI_ERROR_SET(error, "the robot has no such joint controller");
    return;
  }
  std::vector<int> const& dofs = unit->controllers->Controllers()[c].dofs;
  MOCHI_ERROR_IF(positions.size() != dofs.size(), error, "the joints do not fit the group");
  MOCHI_ERROR_RETURN(error);
  std::vector<real> pose(static_cast<std::size_t>(unit->robot->GetNumDofs()));
  unit->robot->GetArticulatedPose(Span<real>{pose.data(), pose.size()}, error);
  for (std::size_t i = 0; i < dofs.size(); ++i) {
    pose[dofs[i]] = positions[i];
  }
  unit->robot->SetArticulatedPoseFromJoints(Span<real const>{pose.data(), pose.size()}, error);
}

std::vector<std::array<double, 2>> TaskEnv::JointLimits(std::string_view controller, Error& error)
    const {
  MOCHI_ERROR_RETURN(error, {});
  std::string message;
  auto const [unit, c] = _impl->JointController(controller, message);
  if (unit == nullptr) {
    MOCHI_LOG_ERROR("TaskEnv: %s", message.c_str());
    MOCHI_ERROR_SET(error, "the robot has no such joint controller");
    return {};
  }
  std::vector<Real2> all(unit->robot->GetNumDofs());
  unit->robot->GetArticulatedDofLimits(Span<Real2>{all.data(), all.size()}, error);
  std::vector<std::array<double, 2>> limits;
  for (int const dof : unit->controllers->Controllers()[c].dofs) {
    limits.push_back({all[dof][0], all[dof][1]});
  }
  return limits;
}

RobotInterpenetrations TaskEnv::Interpenetrations(double depth, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  Impl& s = *_impl;
  std::vector<ActorHandle> links;
  for (RobotUnit const* unit : s.units) {
    Span<ActorHandle const> const own = unit->robot->GetNestedLinkActors(error);
    links.insert(links.end(), own.begin(), own.end());
  }
  auto const isLink = [&links](ActorHandle handle) {
    return std::find(links.begin(), links.end(), handle) != links.end();
  };
  // A contact is found from the side with sample points (some links have none), so every actor
  // that has them asks.
  std::vector<std::pair<Actor*, QueryHandle>> queries;
  s.scene->ForEachActor([&queries](Actor* actor) {
    Error noSamples;
    QueryHandle const query = actor->RegisterQuery(QueryType::ContactPoints, noSamples);
    if (noSamples.IsOK()) {
      queries.emplace_back(actor, query);
    }
  });
  s.scene->UpdateQueries(error);
  RobotInterpenetrations found;
  // Each pair once, named when first seen: deep contacts come by the hundred.
  std::vector<std::pair<ActorHandle, ActorHandle>> seen;
  for (auto const& [actor, query] : queries) {
    for (ContactPoint const& point : actor->GetContactPointsWorld(error)) {
      if (!isLink(point.actorA) && !isLink(point.actorB)) {
        continue;
      }
      double const penetration = -static_cast<double>(point.distance);
      if (!(penetration > depth)) {
        continue;
      }
      bool const self = isLink(point.actorA) && isLink(point.actorB);
      double& deepest = self ? found.deepestSelf : found.deepestScene;
      deepest = std::max(deepest, penetration);
      std::pair<ActorHandle, ActorHandle> const handles{point.actorA, point.actorB};
      if (std::find(seen.begin(), seen.end(), handles) != seen.end()) {
        continue;
      }
      seen.push_back(handles);
      Actor const* const a = s.scene->GetActor(point.actorA);
      Actor const* const b = s.scene->GetActor(point.actorB);
      std::string const pair = std::string{a->GetName()} + "|" + b->GetName();
      std::vector<std::string>& pairs = self ? found.self : found.scene;
      if (std::find(pairs.begin(), pairs.end(), pair) == pairs.end()) {
        pairs.push_back(pair);
      }
    }
  }
  for (auto const& [actor, query] : queries) {
    actor->CancelQuery(query);
  }
  return found;
}

std::vector<real> TaskEnv::Joints(std::string_view group, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  std::string_view name;
  RobotUnit const* const unit = _impl->UnitOf(group, name);
  auto const found = unit != nullptr ? unit->groups.find(name) : decltype(unit->groups.end()){};
  MOCHI_ERROR_IF(
      unit == nullptr || found == unit->groups.end(), error, "the env has no such joint group");
  MOCHI_ERROR_RETURN(error, {});
  return RobotUnit::GroupJoints(unit->RobotPose(), found->second);
}

std::vector<real> TaskEnv::Anchor(std::string_view controller, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  std::string_view name;
  RobotUnit const* const unit = _impl->UnitOf(controller, name);
  int const c = unit != nullptr ? unit->controllers->Find(name) : -1;
  MOCHI_ERROR_IF(c < 0, error, "the robot has no such controller");
  MOCHI_ERROR_RETURN(error, {});
  std::vector<real> anchor;
  unit->actionManager.Anchor(c, {unit->inputs.data(), unit->inputs.size()}, anchor);
  return anchor;
}

std::vector<real> const& TaskEnv::Input(std::string_view controller, Error& error) const {
  static std::vector<real> const kNone;
  MOCHI_ERROR_RETURN(error, kNone);
  std::string_view name;
  RobotUnit const* const unit = _impl->UnitOf(controller, name);
  int const c = unit != nullptr ? unit->controllers->Find(name) : -1;
  MOCHI_ERROR_IF(c < 0, error, "the robot has no such controller");
  MOCHI_ERROR_RETURN(error, kNone);
  return unit->inputs[c];
}

std::string const& TaskEnv::BaseLink() const {
  return _impl->baseLinkName;
}

std::string const& TaskEnv::TcpLink() const {
  static std::string const kNone;
  return _impl->registryTcp ? _impl->registryTcp->link : kNone;
}

std::string const& TaskEnv::BaseLink(std::string_view slot) const {
  static std::string const kNone;
  for (RobotUnit const* unit : _impl->units) {
    if (unit->slot == slot) {
      return unit->baseLinkName;
    }
  }
  return kNone;
}

std::string const& TaskEnv::TcpLink(std::string_view slot) const {
  static std::string const kNone;
  for (RobotUnit const* unit : _impl->units) {
    if (unit->slot == slot) {
      return unit->registryTcp ? unit->registryTcp->link : kNone;
    }
  }
  return kNone;
}

LabConfig const& TaskEnv::Config() const {
  return _impl->config;
}

std::vector<std::string> TaskEnv::InputFiles(mochi::Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  Impl const& s = *_impl;
  LabConfig const& config = s.config;
  std::set<std::filesystem::path> files;
  auto const add = [&files, &error](std::string const& path) {
    if (IsBotPath(path)) {
      // A controller model given as a bot, which the env makes a URDF from.
      files.merge(CollectBotFiles(path, error));
    } else if (!path.empty()) {
      files.insert(NormalizeBotPath(path));
    }
  };
  for (std::string const* path :
       {&config.source,
        &config.baseSource,
        &config.sharedBaseSource,
        &config.embodimentBaseSource,
        &config.controlBaseSource,
        &config.task,
        &config.robots,
        &config.sharedIk.spec}) {
    add(*path);
  }
  for (ActionFilterSpec const& filter : config.actionFilters) {
    add(filter.collisionGeometry);
  }
  for (auto const& path : config.linkGroupSources) {
    add(path);
  }
  for (std::set<std::string> const* paths : {&s.controllerModels, &s.components->LabFiles()}) {
    for (std::string const& path : *paths) {
      add(path);
    }
  }
  // The registry may give a robot specs its controllers do not read, which need not exist.
  std::set<std::string> specs{config.sharedIk.spec};
  for (std::string const& spec : s.robotSpecs) {
    if (std::filesystem::is_regular_file(spec)) {
      add(spec);
      specs.insert(spec);
    }
  }
  // A spec's collision geometry, which the spec or a patch the lab makes to it names, resolves
  // from the spec's folder (control::LoadSpecCollisionGeometry).
  std::vector<std::string> patched{CollisionGeometryOf(config.sharedIk.specOverrides)};
  for (auto const& [name, slot] : config.slots) {
    patched.push_back(CollisionGeometryOf(slot.armSpecOverrides));
  }
  for (ActionFilterSpec const& filter : config.actionFilters) {
    patched.push_back(CollisionGeometryOf(filter.specOverrides));
  }
  for (std::string const& spec : specs) {
    std::vector<std::string> names = patched;
    names.push_back(CollisionGeometryOf(JsonText(spec)));
    for (std::string const& name : names) {
      std::filesystem::path const geometry = std::filesystem::path{spec}.parent_path() / name;
      if (!spec.empty() && !name.empty() && std::filesystem::is_regular_file(geometry)) {
        add(geometry.string());
      }
    }
  }
  if (s.composed.isComposed) {
    for (std::string const& path : s.composed.inputFiles) {
      add(path);
    }
    for (auto const& sp : s.composed.scenePrefab.scene.spawnablePrefabs) {
      std::string const spPath{sp.path.c_str(), sp.path.size()};
      if (IsBotPath(spPath)) {
        files.merge(CollectBotFiles(spPath, error));
      } else if (!spPath.empty() && std::filesystem::is_regular_file(spPath)) {
        files.merge(robotics::CollectPrefabFiles(spPath, error));
      }
    }
    for (auto const& [_, composedBot] : s.composed.composedBots) {
      // Collect final resolved FilePath values directly from each effective composed BotPrefab
      // (already anchored against the declaring lab/bot file), never raw override strings.
      robotics::BotPrefab botCopy = composedBot;
      robotics::ForEachFilePath(
          botCopy, [&](mochi::DynamicString& fp, SReflect::FieldTypeInfo const&, void const*) {
            if (!fp.empty()) {
              std::string const resolved{fp.c_str(), fp.size()};
              if (std::filesystem::is_regular_file(resolved)) {
                add(resolved);
              }
            }
          });
    }
  }
  {
    std::vector<std::string_view> const bots(s.loadedBots.begin(), s.loadedBots.end());
    files.merge(CollectBotSceneFiles(config.botScene, {bots.data(), bots.size()}, error));
  }
  files.merge(CollectRootMarkers(files, error));
  MOCHI_ERROR_RETURN(error, {});
  std::vector<std::string> paths;
  paths.reserve(files.size());
  for (std::filesystem::path const& file : files) {
    paths.push_back(file.string());
  }
  std::sort(paths.begin(), paths.end());
  return paths;
}

std::vector<TerminationSpec> const& TaskEnv::ImplicitTerminations() const {
  return _impl->implicitTerminations;
}

std::vector<std::string> const& TaskEnv::AppliedDefaults() const {
  return _impl->appliedDefaults;
}

robotics::SensorCamera const* TaskEnv::Camera(std::string_view name) const {
  for (robotics::SensorCamera const* camera : _impl->cameras) {
    if (camera->GetName() == name) {
      return camera;
    }
  }
  return nullptr;
}

robotics::BotScene const& TaskEnv::Bots() const {
  return *_impl->botScene;
}

Actor* TaskEnv::FindActor(std::string_view name, mochi::Error& error) const {
  MOCHI_ERROR_RETURN(error, nullptr);
  std::string detail;
  Actor* const actor = _impl->FindActor(name, detail);
  if (actor == nullptr) {
    MOCHI_LOG_ERROR("%s", detail.c_str());
    MOCHI_ERROR_SET(error, "the env's scene has no such actor");
  }
  return actor;
}

Scene& TaskEnv::PhysicsScene() {
  return *_impl->scene;
}

robotics::Bot& TaskEnv::Robot() {
  return *_impl->botScene->GetBot(_impl->robotChoice.bot);
}

control::JointQp* TaskEnv::ArmJointQp() {
  for (RobotUnit* const unit : _impl->units) {
    if (control::JointQp* const qp = unit->actionManager.ArmJointQp()) {
      return qp;
    }
  }
  return nullptr;
}

control::IkReferenceGenerator const* TaskEnv::ArmDiffIk(std::string_view slot) const {
  for (RobotUnit const* const unit : _impl->units) {
    if ((slot.empty() || unit->slot == slot) && unit->diffIk != nullptr) {
      return unit->diffIk;
    }
  }
  return nullptr;
}

mochi::Actor* TaskEnv::HeldRobot(std::string_view bot) const {
  for (Impl::HeldBot const& held : _impl->held) {
    if (held.name == bot) {
      return held.controllers->Robot();
    }
  }
  return nullptr;
}

std::map<std::string, std::string> const& TaskEnv::BotEdits() const {
  return _impl->botEdits;
}

std::set<std::string> const& TaskEnv::DampedActors() const {
  return _impl->dampedActors;
}

TaskEnv::SmoothingSources TaskEnv::ContactSmoothingSources(Actor const& actor) const {
  SmoothingSources sources;
  auto const applied = _impl->smoothedActors.find(&actor);
  if (applied != _impl->smoothedActors.end() && applied->second != SmoothingOverride::None) {
    sources.width = ContactSource::LabDefault;
    if (applied->second == SmoothingOverride::WidthAndThreshold) {
      sources.threshold = ContactSource::LabDefault;
    }
  }
  if (_impl->randomizer->WroteContact(&actor, "penaltySmoothingHalfDistance")) {
    sources.width = ContactSource::Randomized;
  }
  if (_impl->randomizer->WroteContact(&actor, "penaltyThresholdDefault")) {
    sources.threshold = ContactSource::Randomized;
  }
  return sources;
}

std::map<std::string, std::string> const& TaskEnv::ObjectEdits() const {
  return _impl->objectEdits;
}

std::string TaskEnv::EncoderOffsetsJson() const {
  Impl const& s = *_impl;
  Error status;
  ArticulatedShapeInfo const shape = s.robot->GetArticulatedShapeInfo(status);
  picojson::object joints;
  std::size_t const count = std::min(shape.jointNames.size(), shape.dofInfo.size());
  for (std::size_t j = 0; status.IsOK() && j < count; ++j) {
    ArticulatedDofInfo const& info = shape.dofInfo[j];
    if (info.GetSize() == 0) {
      continue;
    }
    picojson::array values;
    for (int i = 0; i < info.GetSize(); ++i) {
      values.emplace_back(static_cast<double>(s.controllers->MeasurementOffset(info.offset + i)));
    }
    joints[std::string{std::string_view{shape.jointNames[j]}}] = picojson::value{values};
  }
  return picojson::value{joints}.serialize();
}

std::vector<TaskEnv::ArmEffortScale> TaskEnv::ArmEffortScales() const {
  Impl const& s = *_impl;
  std::vector<ArmEffortScale> out;
  for (RobotUnit const* unit : s.units) {
    int const c = unit->controllers ? unit->controllers->Find(kArmController) : -1;
    robotics::ControllerBase const* const arm =
        c < 0 ? nullptr : unit->controllers->Controllers()[static_cast<std::size_t>(c)].controller;
    if (s.sharedIk != nullptr && dynamic_cast<LabSharedIkArm const*>(arm) != nullptr) {
      if (std::optional<double> const scale =
              SetupEffortLimitScale(s.sharedIk->Controller().GetSetupJson().c_str())) {
        out.push_back(
            {.slot = unit->slot,
             .scale = *scale,
             .source = HasKey(s.config.sharedIk.specOverrides, "effort_limit_scale")
                 ? "lab: sharedIk.specOverrides"
                 : "spec (shared IK)"});
      }
      continue;
    }
    if (!unit->armEffort) {
      continue;
    }
    std::optional<double> scale = unit->armEffort->entryScale;
    if (auto const* const jsc = dynamic_cast<robotics::ControllerJscV3 const*>(arm)) {
      scale = SetupEffortLimitScale(jsc->GetSetupJson().c_str());
    } else if (unit == s.units.front() && s.armJointQp.model != nullptr) {
      scale = std::visit(
          [](auto const& config) { return config.base.effortLimitScale; },
          s.armJointQp.spec.controller);
    }
    if (scale) {
      ArmEffortScale entry{
          .slot = unit->slot,
          .scale = *scale,
          .source = unit->armEffort->source,
          .settable = unit->armEffort->settable};
      if (unit->armEffort->jointQpOnly && c >= 0) {
        for (int const dof : unit->controllers->Controllers()[static_cast<std::size_t>(c)].dofs) {
          entry.servoEffortLimits.push_back(unit->controllers->EffortLimit(dof));
        }
      }
      out.push_back(std::move(entry));
    }
  }
  return out;
}

std::vector<TaskEnv::BuiltController> TaskEnv::BuiltControllers() const {
  std::vector<BuiltController> out;
  for (RobotUnit const* unit : _impl->units) {
    std::vector<BuiltController> built = BuiltControllersOf(*unit);
    std::move(built.begin(), built.end(), std::back_inserter(out));
  }
  return out;
}

std::vector<TaskEnv::InertKey> const& TaskEnv::InertKeys() const {
  return _impl->inertKeys;
}

std::string TaskEnv::SharedIkSetupJson() const {
  return _impl->sharedIk ? std::string{_impl->sharedIk->Controller().GetSetupJson().c_str()}
                         : std::string{};
}

int TaskEnv::ResetDraws() const {
  return _impl->resetDraws;
}

bool TaskEnv::ResetOverlaps() const {
  return _impl->Overlapping();
}

std::vector<std::string> TaskEnv::DepenetrationHandKeys() const {
  return {_impl->depen.handKeys.begin(), _impl->depen.handKeys.end()};
}

std::optional<ResetDepenetrationStats> TaskEnv::Depenetration() const {
  if (!_impl->depen.on) {
    return std::nullopt;
  }
  return _impl->depen.stats;
}

std::optional<double> TaskEnv::DepenetrationMaxDepth(std::string_view counterpart) const {
  Impl const& s = *_impl;
  if (!s.depen.on) {
    return std::nullopt;
  }
  for (ActorHandle const handle : s.depen.counterparts) {
    std::string const name{s.scene->GetActor(handle)->GetName()};
    if (name.substr(name.find_last_of('/') + 1) == counterpart) {
      return s.DepenMaxDepth(handle);
    }
  }
  return std::nullopt;
}

std::optional<std::array<double, 3>> TaskEnv::DepenetrationAwayFrom(
    std::string_view counterpart) const {
  Impl const& s = *_impl;
  if (!s.depen.on || s.depen.bodies.empty()) {
    return std::nullopt;
  }
  for (ActorHandle const handle : s.depen.counterparts) {
    std::string const name{s.scene->GetActor(handle)->GetName()};
    if (name.substr(name.find_last_of('/') + 1) == counterpart) {
      return s.DepenAwayFrom(handle, s.depen.bodies.front());
    }
  }
  return std::nullopt;
}

std::optional<double> TaskEnv::DepenetrationExactBoxDepth(Error& error) {
  MOCHI_ERROR_RETURN(error, std::nullopt);
  if (!_impl->depen.on) {
    return std::nullopt;
  }
  return _impl->ExactBoxDepth();
}

std::optional<double> TaskEnv::DepenetrationExactSelfDepth(Error& error) {
  MOCHI_ERROR_RETURN(error, std::nullopt);
  if (!_impl->depen.on) {
    return std::nullopt;
  }
  return _impl->ExactSelfDepth(error);
}

std::vector<DepenetrationContactView> TaskEnv::DepenetrationBodyContacts(Error& error) {
  if (!_impl->depen.on) {
    return {};
  }
  return _impl->DepenetrationBodyContacts(error);
}

std::optional<double> TaskEnv::DepenetrationBodyMin(Error& error) {
  if (!_impl->depen.on) {
    return std::nullopt;
  }
  double bodyMin = 0.0;
  double selfMin = 0.0;
  double pairMin = 0.0;
  _impl->DepenetrationMinima(bodyMin, selfMin, pairMin, error);
  return bodyMin;
}

DREpisode const& TaskEnv::DrValues() const {
  return _impl->episodeValues;
}

uint64_t TaskEnv::Serial() const {
  return _impl->serial;
}

uint64_t TaskEnv::ResetSerial() const {
  return _impl->resetSerial;
}

std::vector<std::pair<ActorHandle, std::string>> TaskEnv::TaskObjectActors() const {
  std::vector<std::pair<ActorHandle, std::string>> actors;
  for (Impl::TaskObject const& object : _impl->objects) {
    for (Actor const* actor : object.actors) {
      actors.emplace_back(actor->GetHandle(), object.name);
    }
  }
  return actors;
}

std::vector<ActorHandle> TaskEnv::InactiveTaskObjectActors() const {
  std::vector<ActorHandle> inactive;
  for (Impl::TaskObject const& object : _impl->objects) {
    for (std::size_t k = 0; k < object.pool.size(); ++k) {
      if (k == object.activeIndex) {
        continue;
      }
      for (Actor const* actor : object.pool[k].actors) {
        inactive.push_back(actor->GetHandle());
      }
    }
  }
  return inactive;
}

std::map<std::string, std::string> TaskEnv::ActiveObjectPrefabs() const {
  std::map<std::string, std::string> prefabs;
  for (Impl::TaskObject const& object : _impl->objects) {
    if (!object.activePrefab.empty()) {
      prefabs.emplace(object.name, object.activePrefab);
    }
  }
  return prefabs;
}

std::string BuiltControllerLine(TaskEnv::BuiltController const& controller) {
  auto const number = [](double value) {
    std::array<char, 32> text{};
    std::snprintf(text.data(), text.size(), "%g", value);
    return std::string{text.data()};
  };
  std::string line = controller.slot + " " + controller.name + ": " + controller.type + " (" +
      controller.source + ")";
  for (std::size_t j = 0; j < controller.joints.size(); ++j) {
    line += (j == 0 ? "; " : ", ") + controller.joints[j] + " kp " +
        number(controller.stiffness[j]) + " kd " + number(controller.damping[j]) + " effort " +
        (controller.effortLimit[j] < 0.0 ? std::string{"none"} : number(controller.effortLimit[j]));
  }
  if (!controller.params.empty()) {
    line += "; " + controller.params;
  }
  return line;
}

char const* ToString(TaskOutcome outcome) {
  switch (outcome) {
    case TaskOutcome::Running:
      return "running";
    case TaskOutcome::Success:
      return "success";
    case TaskOutcome::TimeLimit:
      return "time_limit";
    case TaskOutcome::NonFinite:
      return "non_finite";
    case TaskOutcome::Failure:
      return "failure";
  }
  return "unknown";
}

} // namespace superdex::lab
