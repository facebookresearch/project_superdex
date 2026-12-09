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

#include "action_manager.h"
#include "actions/action_slice.h"
#include "actions/pose_input.h"
#include "component_runner.h"
#include "depen_geometry.h"
#include "dr/apply.h"
#include "finite_state.h"
#include "pose_features.h"
#include "robot_control.h"
#include "robot_setup.h"
#include "shared_arm_ik.h"
#include "task_features.h"
#include "terminations.h"
#include "terms.h"
#if MOCHI_INTERNAL
#include "internal/controllers_internal.h"
#endif // MOCHI_INTERNAL

#include <superdex_lab/component.h>
#include <superdex_lab/controllers/lab_joint_actuators.h>
#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/params.h>
#include <superdex_lab/reset_sampler.h>
#include <superdex_lab/robots.h>
#include <superdex_lab/task_env_config.h>

#include <superdex/control/collision_geometry.h>
#include <superdex/control/controller_setup.h>
#include <superdex/control/joint_qp.h>
#include <superdex_robotics/controllers/controller_basic_jsc_pd.h>
#include <superdex_robotics/controllers/controller_osc_v3.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/domain_randomization/random.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/scene/bot_task.h>
#include <superdex_robotics/sensors/sensor_camera.h>
#include <superdex_robotics/sensors/sensor_delay_line.h>
#include <superdex_robotics/sensors/sensor_function.h>
#include <superdex_robotics/sensors/sensor_gaussian_noise.h>
#include <superdex_robotics/sensors/sensor_graph.h>
#include <superdex_robotics/sensors/sensor_joint_encoder.h>
#include <superdex_robotics/sensors/sensor_outlier_injection.h>
#include <superdex_robotics/sensors/sensor_temporal_window.h>
#include <superdex_robotics/sensors/sensor_uniform_noise.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <superdex_recorder/episode_restorer.h>
#include <superdex_recorder/frame_bank.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/guarded.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <simple_reflection/simple_reflection.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace superdex::lab {

namespace {

/* The next of the process's env and reset serials (see TaskEnv::Serial). */
uint64_t NextSerial() {
  static std::atomic<uint64_t> last{0};
  return ++last;
}

using namespace mochi;
using namespace superdex::robotics;

// The task's record features (see LabConfig::record).
constexpr std::string_view kTaskOutcome = "task.outcome";
/// A free-root articulated object's anchor pose feature: "<object>.anchor".
constexpr std::string_view kTaskSuccessCriteria = "task.success.criteria";
constexpr std::string_view kTaskFailureCriteria = "task.failure.criteria";
// The draw of the step an env's first episode starts at (see RandomInitialStep).
constexpr std::string_view kInitialStepKey = "initial_step";
constexpr std::string_view kStationKey = "station";
constexpr std::string_view kBasePoseKey = "base_pose";

/* A direction uniform on the unit sphere. */
Real3 RandomDirection(uint64_t& rng) {
  for (;;) {
    double const x = Normal(rng);
    double const y = Normal(rng);
    double const z = Normal(rng);
    double const n = std::sqrt(x * x + y * y + z * z);
    if (n > 1e-9) {
      return Real3{static_cast<real>(x / n), static_cast<real>(y / n), static_cast<real>(z / n)};
    }
  }
}
// The draws of observation and critic feature noise (see AddChain).
constexpr std::string_view kObservationNoiseKey = "noise/";
constexpr std::string_view kCriticNoiseKey = "noise/critic/";
// Prefixes a noise key for the draws of the feature's outliers.
constexpr std::string_view kOutlierKeyPrefix = "outliers/";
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
// A controller's failed-update feature, "<controller>.fault" (see RobotControllers::Faulted).
constexpr std::string_view kFaultSuffix = ".fault";
// Its first failed update's status and IK status, "<controller>.fault_status" and
// "<controller>.fault_ik_status" (see RobotControllers::FaultStatus).
constexpr std::array<std::string_view, 2> kFaultStatusSuffixes{".fault_status", ".fault_ik_status"};
// A spec-solver diff_ik arm's IK solves since the episode's start that its limits left no
// admissible jerk, each a stop and not a fault: "<controller>.ik_infeasible_solves"
// (DiffIkDiagnostics::infeasibleSolves; zero outside the jerk formulation; mjlab arms have none).
constexpr std::string_view kIkInfeasibleSuffix = ".ik_infeasible_solves";
// The shared IK's diagnostics (LabConfig::sharedIk): "shared_ik.<value>".
constexpr std::string_view kSharedIkPrefix = "shared_ik.";
// A registry robot's collision links as a link set: "collision_links.<link feature>".
constexpr std::string_view kCollisionLinks = "collision_links.";
// In a lab of several slots, "<slot>.collision_links." + this + "<other slot>.collision_links": the
// contact forces on a robot's collision links from another's.
constexpr std::string_view kContactForcePrefix = "contact_force.";
// The registry robot's arm and end-effector controllers (see SetUpRegistryControllers).
constexpr std::string_view kArmController = "arm";
// The registry TCP feature beside a pose controller's tool (see AddToolFeatures).
constexpr std::string_view kRegistryTcp = "registry_tcp";
constexpr std::string_view kEndEffectorController = "end_effector";
// An actuator part's lab controller (see SetUpRegistryControllers).
constexpr std::string_view kActuatorPartType = "LAB_JOINT_ACTUATORS";
// A joint PD part's controller type (see robot_setup.h).
constexpr std::string_view kJointPdType = "LAB_JOINT_PD";
// The gap a joint_qp filter keeps between each pair of its collision geometry [m].
constexpr double kSafetyDistance = kJointQpSafetyDistance;
// Each control::Status's name in snake_case, by its value, for a joint_qp filter's
// `.filter.failed_solves_<status>`. It mirrors control::SnakeName and moves to it once both stacks
// land.
constexpr std::array<std::string_view, control::kJointQpStatusCount> kStatusSnakeNames{
    "ok",
    "invalid_config",
    "invalid_state",
    "invalid_goal",
    "model_failure",
    "planning_failed",
    "infeasible",
    "solver_failed",
    "limit_violation",
    "fault_latched"};
static_assert(!kStatusSnakeNames.back().empty(), "one name per control::Status");
// The suffix before a status's name in a joint_qp filter's failed-solve counts.
constexpr std::string_view kFailedSolvesSuffix = ".filter.failed_solves_";
// A JSC_V3 arm's controller type (see robot_setup.h).
constexpr std::string_view kJscV3Type = robotics::ControllerJscV3::TypeName();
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
// How far beyond a DOF's limits a restored joint position may lie (rad or m), for contact.
constexpr double kJointLimitSlack = 0.02;
// The recorded controller targets a frame bank restore holds (see BindContext::Frames).
constexpr std::string_view kJointPositionTargetField = "joint_position_target";
constexpr std::string_view kTargetTranslationField = "target_translation_xyz";
constexpr std::string_view kTargetQuaternionField = "target_quaternion_xyzw";
constexpr std::string_view kClosureTargetField = "closure_target";

static_assert(names::kTaskRoot == kTaskRootParentName);

/* Writes the fields `over` sets into `params`, keeping its others. */
void Overlay(ContactPairParamsOverride const& over, ContactPairParamsOverride& params) {
  auto const take = [](auto const& from, auto& to) {
    if (from) {
      to = from;
    }
  };
  take(over.penaltyCoefficient, params.penaltyCoefficient);
  take(over.preferElastoPlasticFriction, params.preferElastoPlasticFriction);
  take(over.frictionFalloffVel, params.frictionFalloffVel);
  take(over.preslidingDisplacement, params.preslidingDisplacement);
  take(over.viscousFrictionCoefficient, params.viscousFrictionCoefficient);
  take(over.coulombFrictionCoefficient, params.coulombFrictionCoefficient);
  take(over.normalViscousDampingCoefficient, params.normalViscousDampingCoefficient);
}

/* Sets `error` and returns false, for a build step the config stops. */
bool Refuse(std::string& error, std::string message) {
  error = std::move(message);
  return false;
}

/* A problem with how `config` ends an episode on a joint_qp filter's fault, or empty. A filter with
   solveFailure, obstacleInfeasible, effortInfeasible or startInsideSafety "fault" needs a
   termination on its `<prefix><controller>.filter.fault` that is not a time-out and that ends the
   episode when the feature reads 1 and not while it reads 0: Above a threshold in [0, 1) or AtLeast
   one in (0, 1] (the first of its thresholds when it has them). faultPolicy covers only controller
   faults. `prefix` is the feature prefix of the unit whose controllers the filters shape. */
std::string CheckJointQpFaultTerminations(LabConfig const& config, std::string const& prefix) {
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
    std::string const feature = prefix + f.controller + ".filter.fault";
    auto const endsOnFault = [&feature](TerminationSpec const& t) {
      float const threshold = t.thresholds.empty() ? t.threshold : t.thresholds.front();
      bool const fires =
          (t.compare == TerminationCompare::Above && threshold >= 0.0f && threshold < 1.0f) ||
          (t.compare == TerminationCompare::AtLeast && threshold > 0.0f && threshold <= 1.0f);
      return t.feature == feature && !t.timeOut && fires;
    };
    if (std::none_of(config.terminations.begin(), config.terminations.end(), endsOnFault)) {
      return "actionFilters[" + std::to_string(i) + "]: joint_qp " + key +
          R"( "fault" needs a termination on )" + feature +
          " that ends the episode when it reads 1 (Above a threshold in [0, 1) or AtLeast one in "
          "(0, 1]) and is not a time-out";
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

/* The robot's named link sets by the name features read them by (see SlotBot::linkGroups):
   "groups.<group>", "fingers.<finger>.groups.<group>" and "fingers.*.groups.<group>" (every
   finger's together). A registry finger's tip link is its group "tipLink". */
using LinkSets = std::map<std::string, std::vector<std::string>>;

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

/* `names` as a glob that matches exactly them: "{a,b,...}". */
std::string Alternatives(std::vector<std::string> const& names) {
  std::string glob = "{";
  for (std::string const& name : names) {
    glob += (glob.size() > 1 ? "," : "") + name;
  }
  return glob + "}";
}

/* An axis-aligned box in an actor's frame: the reset rule's object bounds (see ResetValidity). */
struct Bounds {
  std::array<double, 3> lo{};
  std::array<double, 3> hi{};
  bool empty = true;

  /* Grows the box to hold `surface`'s vertices, placed by `frameFromSurface`. */
  void Add(Span<real const> surface, TransformRT const& frameFromSurface) {
    for (std::size_t n = 0; n + 2 < surface.size(); n += 3) {
      Real3 const p =
          frameFromSurface.TransformPoint(Real3{surface[n], surface[n + 1], surface[n + 2]});
      for (std::size_t k = 0; k < 3; ++k) {
        lo[k] = empty ? p[k] : std::min<double>(lo[k], p[k]);
        hi[k] = empty ? p[k] : std::max<double>(hi[k], p[k]);
      }
      empty = false;
    }
  }
};

/* The reset rule's bounds of an object in its first actor's frame: its surface's, or an
   articulated object's links' surfaces' as they lie now (see ResetValidity). */
Bounds ObjectBounds(Actor const& object, std::vector<Actor*> const& links) {
  Bounds bounds;
  if (links.empty()) {
    bounds.Add(object.GetSurfaceMesh().coordinates, TransformRT{});
    return bounds;
  }
  TransformRT const objectFromWorld = Invert(object.GetRootTransform());
  for (Actor const* link : links) {
    bounds.Add(link->GetSurfaceMesh().coordinates, objectFromWorld * link->GetRootTransform());
  }
  return bounds;
}

/* Whether a vertex of a link's surface lies deeper than `depth` inside `bounds`, an object's box in
   its frame (see ResetValidity). */
bool Overlaps(
    Actor const& object,
    Bounds const& bounds,
    std::vector<Actor const*> const& links,
    double depth) {
  if (bounds.empty) {
    return false;
  }
  std::array<double, 3> center{};
  std::array<double, 3> inner{};
  for (std::size_t k = 0; k < 3; ++k) {
    center[k] = 0.5 * (bounds.lo[k] + bounds.hi[k]);
    inner[k] = 0.5 * (bounds.hi[k] - bounds.lo[k]) - depth;
    if (inner[k] <= 0.0) {
      return false;
    }
  }
  TransformRT const objectFromWorld = Invert(object.GetRootTransform());
  for (Actor const* link : links) {
    TransformRT const objectFromLink = objectFromWorld * link->GetRootTransform();
    Span<real const> const surface = link->GetSurfaceMesh().coordinates;
    for (std::size_t n = 0; n + 2 < surface.size(); n += 3) {
      Real3 const p =
          objectFromLink.TransformPoint(Real3{surface[n], surface[n + 1], surface[n + 2]});
      if (std::abs(p[0] - center[0]) < inner[0] && std::abs(p[1] - center[1]) < inner[1] &&
          std::abs(p[2] - center[2]) < inner[2]) {
        return true;
      }
    }
  }
  return false;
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
      std::string const path = shape.starts_with("./") ? dir + "/" + shape.substr(2)
          : shape.starts_with("/")                     ? shape
                                                       : root + "/" + shape;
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

/* An actor's surface mesh as triangles in the frame `frameFromWorld` (positions from Mochi, then
   double; polygons fanned), for the exact checks (bodyExact, selfExact). */
depen_geometry::Mesh AuditMesh(Actor const& actor, TransformRT const& frameFromWorld) {
  depen_geometry::Mesh out;
  MeshDataView const m = actor.GetSurfaceMesh();
  TransformRT const frameFromActor = frameFromWorld * actor.GetRootTransform();
  for (std::size_t n = 0; n + 2 < m.coordinates.size(); n += 3) {
    Real3 const p = frameFromActor.TransformPoint(
        Real3{m.coordinates[n], m.coordinates[n + 1], m.coordinates[n + 2]});
    out.v.push_back({p[0], p[1], p[2]});
  }
  int const per = m.nodesPerElement;
  int const nodes = static_cast<int>(out.v.size());
  for (std::size_t e = 0; per >= 3 && e + per <= m.connectivity.size(); e += per) {
    for (int k = 1; k + 1 < per; ++k) {
      std::array<int, 3> const t{
          static_cast<int>(m.connectivity[e]),
          static_cast<int>(m.connectivity[e + k]),
          static_cast<int>(m.connectivity[e + k + 1])};
      if (t[0] < nodes && t[1] < nodes && t[2] < nodes) {
        out.t.push_back(t);
      }
    }
  }
  return out;
}

/* DR target `target` written out for the robot's bot `bot` if it is a role target:
   `robot/links/...` and `robot/joints/...` as `bot/<bot>/...`, `robot/groups/<group>` and
   `robot/fingers/<finger>/groups/<group>` as the set's links, `robot/end_effector/joints` as the
   end effector's joints (`effectorJoints`; every joint for a robot without a registry, which is its
   end effector), `actuator/robot/<part>` as `actuator/<bot>/<part>`, `controller/robot/<name>` as
   `controller/<bot>/<name>`. False with `error` set for a role target the robot lacks. */
bool WriteRoleTarget(
    std::string& target,
    std::string const& bot,
    LinkSets const& sets,
    std::vector<std::string> const& effectorJoints,
    std::string& error) {
  for (std::string_view const kind : {"actuator", "controller"}) {
    std::string const role = std::string{kind} + "/robot/";
    if (target.starts_with(role)) {
      target = std::string{kind} + "/" + bot + "/" + target.substr(role.size());
      return true;
    }
  }
  if (target == "robot/end_effector/joints") {
    target =
        "bot/" + bot + "/joints/" + (effectorJoints.empty() ? "*" : Alternatives(effectorJoints));
  } else if (target.starts_with("robot/groups/") || target.starts_with("robot/fingers/")) {
    std::string set = target.substr(std::string_view{"robot/"}.size());
    std::replace(set.begin(), set.end(), '/', '.');
    auto const members = sets.find(set);
    if (members == sets.end()) {
      error = "dr: the robot has no link set " + set + " (a target " + target + ")";
      return false;
    }
    target = "bot/" + bot + "/links/" + Alternatives(members->second);
  } else if (target.starts_with("robot/links/") || target.starts_with("robot/joints/")) {
    target = "bot/" + bot + target.substr(std::string_view{"robot"}.size());
  }
  return true;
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
   several slots (`several`), where a role names no one robot, every target names a bot
   (`bot/<bot>/...`), task objects (`spawn/...`) or the scene; false with `error` set for another.
 */
bool WriteRoleTargets(
    std::string& dr,
    std::string const& bot,
    LinkSets const& sets,
    std::vector<std::string> const& effectorJoints,
    bool several,
    std::string& error) {
  if (dr.empty()) {
    return true;
  }
  picojson::value root;
  picojson::parse(root, dr.begin(), dr.end(), &error);
  if (!error.empty() || !root.is<picojson::array>()) {
    error.clear();
    return true;
  }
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
    if (several && written != "scene" && !written.starts_with("scene/") &&
        !written.starts_with("spawn/") && !written.starts_with("bot/")) {
      error =
          "dr: a lab of several slots names bots (bot/<bot>/...), task objects (spawn/...) or "
          "the scene, not " +
          written;
      return false;
    }
    if (!WriteRoleTarget(written, bot, sets, effectorJoints, error)) {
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

std::string_view View(DynamicString const& text) {
  return {text.c_str(), text.size()};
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
    std::vector<std::string_view>& bots,
    std::string& error) {
  std::set<std::string_view> slotted;
  std::set<std::string_view> chosen;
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
    if (!slotted.contains(View(entry.name)) || chosen.contains(View(entry.name))) {
      bots.push_back(View(entry.name));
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

/* The task-object references a leaf criterion makes. */
std::vector<std::string> LeafReferences(LeafCriterion const& criterion) {
  return std::visit(
      [](auto const& c) -> std::vector<std::string> {
        using T = std::decay_t<decltype(c)>;
        if constexpr (std::is_same_v<T, RelativeBounds>) {
          return {std::string{View(c.targetTaskObject)}, std::string{View(c.taskObject)}};
        } else if constexpr (std::is_same_v<T, RingAround>) {
          std::vector<std::string> out{std::string{View(c.ringTaskObject)}};
          for (DynamicString const& member : c.memberTaskObjects) {
            out.emplace_back(View(member));
          }
          if (c.minMemberHeightM > 0.0_r) {
            out.emplace_back(View(c.heightReferenceTaskObject));
          }
          return out;
        } else {
          return {std::string{View(c.taskObjectA)}, std::string{View(c.taskObjectB)}};
        }
      },
      criterion);
}

/* The task-object references a criterion makes (a group's: its leaves'). */
std::vector<std::string> References(TerminationCriterion const& criterion) {
  return std::visit(
      [](auto const& c) -> std::vector<std::string> {
        if constexpr (std::is_same_v<std::decay_t<decltype(c)>, Group>) {
          std::vector<std::string> out;
          for (LeafCriterion const& leaf : c.criteria) {
            std::ranges::move(LeafReferences(leaf), std::back_inserter(out));
          }
          return out;
        } else {
          return LeafReferences(c);
        }
      },
      criterion);
}

std::string Range(char axis, Real2 const& range) {
  std::array<char, 64> text{};
  std::snprintf(text.data(), text.size(), " %c [%g, %g]", axis, range[0], range[1]);
  return text.data();
}

std::string DescribeLeaf(LeafCriterion const& criterion) {
  return std::visit(
      [](auto const& c) -> std::string {
        using T = std::decay_t<decltype(c)>;
        if constexpr (std::is_same_v<T, RelativeBounds>) {
          return std::string{c.taskObject.c_str()} +
              (c.comparator == BoundsComparator::Inside ? " inside" : " outside") +
              Range('x', c.xRangeM) + Range('y', c.yRangeM) + Range('z', c.zRangeM) +
              (c.useTargetBounds ? " of the bounds of " : " of ") + c.targetTaskObject.c_str();
        } else if constexpr (std::is_same_v<T, SphericalProximity>) {
          return std::string{"distance from "} + c.taskObjectA.c_str() + " to " +
              c.taskObjectB.c_str();
        } else if constexpr (std::is_same_v<T, RingAround>) {
          std::string out = std::string{c.ringTaskObject.c_str()} +
              (c.comparator == BoundsComparator::Inside ? " around all of" : " around none of");
          for (DynamicString const& member : c.memberTaskObjects) {
            out += std::string{" "} + member.c_str();
          }
          return out;
        } else {
          return std::string{"alignment of "} + c.taskObjectA.c_str() + " with " +
              c.taskObjectB.c_str();
        }
      },
      criterion);
}

std::string Describe(TerminationCriterion const& criterion) {
  return std::visit(
      [](auto const& c) -> std::string {
        if constexpr (std::is_same_v<std::decay_t<decltype(c)>, Group>) {
          std::string out = c.combinator == CriteriaCombinator::Any ? "any of (" : "all of (";
          for (size_t i = 0; i < c.criteria.size(); ++i) {
            out += (i == 0 ? "" : "; ") + DescribeLeaf(c.criteria[i]);
          }
          return out + ")";
        } else {
          return DescribeLeaf(c);
        }
      },
      criterion);
}

/* The entry of `values` for episode `episode` (its index), or null. */
DREpisode const* GivenValues(DREpisodeList const& values, int64_t episode) {
  for (DREpisode const& entry : values.episodes) {
    if (entry.index == episode) {
      return &entry;
    }
  }
  return nullptr;
}

/* The step an env's first episode starts at under randomInitialStep, as RSL-RL's
   `init_at_random_ep_len`: uniform in [0, maxSteps), drawn from the episode's seed. */
int RandomInitialStep(uint64_t episodeSeed, int maxSteps) {
  uint64_t rng = Derive(episodeSeed, kInitialStepKey);
  return std::min(static_cast<int>(Uniform(rng, 0.0, maxSteps)), maxSteps - 1);
}

/* Whether the bot scene declares the sensor `handle` with graph inputs, as a camera behind a
   capture clock. */
bool HasInputs(BotScene const& botScene, SensorHandle handle, SensorBase const& sensor) {
  std::string_view const name = sensor.GetName();
  if (Bot const* const bot = sensor.GetOwningBot()) {
    char const* const linkName = bot->GetSensorLinkName(handle, ErrorAssert{});
    for (BotLinkPrefab const& link : bot->GetBotPrefab().links) {
      if (linkName == nullptr || link.name != linkName) {
        continue;
      }
      for (BotSensorPrefab const& entry : link.sensors) {
        if (std::string_view{entry.name.c_str(), entry.name.size()} == name) {
          return !entry.inputs.empty();
        }
      }
    }
    return false;
  }
  for (SceneSensorEntry const& entry : botScene.GetBotScenePrefab().sensors) {
    if (std::string_view{entry.name.c_str(), entry.name.size()} == name) {
      return !entry.inputs.empty();
    }
  }
  return false;
}

/* The joints' encoder offsets: each joint encoder of the target's bot in the measurement graph
   (SENSOR_JOINT_ENCODER) reads each target joint with its offset, and so does each LAB_JOINT_PD,
   LAB_JOINT_ACTUATORS, LAB_SHARED_IK_ARM or other robotics::JointMeasurementOffsets (JSC_V3,
   OSC_V3) that drives a target DOF (see their SetMeasurementOffsets), so that measured features
   and controllers see the same reading; the robot driver's gravity and the shared IK read each
   joint with its driving controller's offset (see RobotControllers::MeasurementOffset). Other
   controllers read the true positions; an encoder's other joints keep their offsets. */
class JointEncoderOffset final : public dr::Applier {
 public:
  /* A LAB_JOINT_PD, a LAB_JOINT_ACTUATORS, a LAB_SHARED_IK_ARM or another
     robotics::JointMeasurementOffsets (e.g. JSC_V3 or OSC_V3; exactly one set) and the target DOFs
     it drives, with their indices among the target's. */
  struct Driven {
    LabJointPd* controller = nullptr;
    LabJointActuators* actuators = nullptr;
    LabSharedIkArm* sharedArm = nullptr;
    robotics::JointMeasurementOffsets* osc = nullptr;
    ControllerBase const* base = nullptr;
    std::vector<int> dofs;
    std::vector<std::size_t> values;
  };
  /* A joint encoder, the number of joints it reads, and the target's joints among them: their
     indices in its output and their DOFs' indices among the target's. */
  struct Encoder {
    SensorJointEncoder* sensor = nullptr;
    std::size_t joints = 0;
    std::vector<int32_t> outputs;
    std::vector<std::size_t> values;
  };

  JointEncoderOffset(std::vector<Driven> driven, std::vector<Encoder> encoders)
      : _driven{std::move(driven)}, _encoders{std::move(encoders)} {
    for (Driven const& d : _driven) {
      for (int const dof : d.dofs) {
        _writes.push_back({.object = d.base, .name = "measurement_offset", .index = dof});
      }
    }
    for (Encoder const& e : _encoders) {
      for (int32_t const k : e.outputs) {
        _writes.push_back({.object = e.sensor, .name = "offset", .index = k});
      }
    }
  }

  void Apply(Span<real const> value, superdex::Error& error) override {
    for (Driven const& d : _driven) {
      _offsets.clear();
      for (std::size_t const i : d.values) {
        _offsets.push_back(value[value.size() == 1 ? 0 : i]);
      }
      Span<int const> const dofs{d.dofs.data(), d.dofs.size()};
      Span<real const> const offsets{_offsets.data(), _offsets.size()};
      if (d.controller != nullptr) {
        d.controller->SetMeasurementOffsets(dofs, offsets, error);
      } else if (d.actuators != nullptr) {
        d.actuators->SetMeasurementOffsets(dofs, offsets, error);
      } else if (d.sharedArm != nullptr) {
        d.sharedArm->SetMeasurementOffsets(dofs, offsets, error);
      } else {
        d.osc->SetMeasurementOffsets(dofs, offsets, error);
      }
    }
    for (Encoder const& e : _encoders) {
      SensorJointEncoder::Params params = e.sensor->GetParams();
      // Empty offsets are zeros.
      params.offset.resize(e.joints, 0_r);
      for (std::size_t j = 0; j < e.outputs.size(); ++j) {
        params.offset[static_cast<std::size_t>(e.outputs[j])] =
            value[value.size() == 1 ? 0 : e.values[j]];
      }
      e.sensor->SetParams(params, error);
    }
  }

 private:
  std::vector<Driven> const _driven;
  std::vector<Encoder> const _encoders;
  std::vector<real> _offsets;
};

/* Why DOF `dof` cannot take an encoder offset: the type of the controller among `controllers` that
   drives it, which has no model of the arm to read the offset with. */
std::string RefusedEncoderOffset(Span<ControllerBase* const> controllers, int dof) {
  for (ControllerBase const* const base : controllers) {
    Span<int const> const owned = base->GetControlledDofs();
    if (std::find(owned.begin(), owned.end(), dof) == owned.end()) {
      continue;
    }
    return "DOF " + std::to_string(dof) + "'s controller " + std::string{base->GetTypeName()} +
        " reads the simulator's kinematics and has no model to read an offset with; use a "
        "controller with a model of the arm";
  }
  return "DOF " + std::to_string(dof) + " has no controller";
}

std::unique_ptr<dr::Applier>
MakeJointEncoderOffset(dr::Entry const& entry, dr::Target const& target, superdex::Error& error) {
  int32_t const width = entry.distribution.Width();
  MOCHI_ERROR_IF(
      target.dofs.empty() || (width != 1 && width != static_cast<int32_t>(target.dofs.size())),
      error,
      "DR: encoder.offset needs joints or DOFs, and one value or one per DOF");
  MOCHI_ERROR_RETURN(error, nullptr);
  std::vector<JointEncoderOffset::Driven> driven;
  std::vector<bool> reached(target.dofs.size(), false);
  for (ControllerBase* const base : target.controllers) {
    auto* const controller = dynamic_cast<LabJointPd*>(base);
    auto* const actuators = dynamic_cast<LabJointActuators*>(base);
    auto* const sharedArm = dynamic_cast<LabSharedIkArm*>(base);
    // The measurement-offset readers outside the lab's own, e.g. ControllerOscV3 (JSC_V3, OSC_V3).
    auto* const osc = dynamic_cast<robotics::JointMeasurementOffsets*>(base);
    if (controller == nullptr && actuators == nullptr && sharedArm == nullptr && osc == nullptr) {
      continue;
    }
    JointEncoderOffset::Driven d{
        .controller = controller,
        .actuators = actuators,
        .sharedArm = sharedArm,
        .osc = osc,
        .base = base,
        .dofs = {},
        .values = {}};
    Span<int const> const owned = base->GetControlledDofs();
    for (std::size_t i = 0; i < target.dofs.size(); ++i) {
      if (std::find(owned.begin(), owned.end(), target.dofs[i]) != owned.end()) {
        d.dofs.push_back(target.dofs[i]);
        d.values.push_back(i);
        reached[i] = true;
      }
    }
    if (!d.dofs.empty()) {
      driven.push_back(std::move(d));
    }
  }
  if (auto const unreached = std::find(reached.begin(), reached.end(), false);
      unreached != reached.end()) {
    int const dof = target.dofs[static_cast<std::size_t>(unreached - reached.begin())];
    MOCHI_LOG_ERROR(
        "DR: encoder.offset: %s", RefusedEncoderOffset(target.controllers, dof).c_str());
    MOCHI_ERROR_SET(
        error,
        "DR: encoder.offset needs a LAB_JOINT_PD, LAB_JOINT_ACTUATORS, LAB_SHARED_IK_ARM or "
        "another controller that reads measurement offsets (JSC_V3, OSC_V3) driving every "
        "target DOF");
    return nullptr;
  }
  // The bot's encoders the measurement graph runs that read a target joint; an encoder it does not
  // run has no joints yet.
  std::vector<JointEncoderOffset::Encoder> encoders;
  ArticulatedShapeInfo const shape = target.articulated->GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<SensorHandle> const sensors =
      target.bot != nullptr ? target.bot->GetSensorHandles() : DynamicArray<SensorHandle>{};
  for (SensorHandle const handle : sensors) {
    SensorBase* const sensor = target.bot->GetSensor(handle, error);
    if (sensor == nullptr || sensor->GetTypeName() != SensorJointEncoder::TypeName() ||
        MeasuredJoints(sensor->GetFormat()).empty()) {
      continue;
    }
    Span<DynamicString const> const labels = MeasuredJoints(sensor->GetFormat());
    JointEncoderOffset::Encoder encoder{
        .sensor = static_cast<SensorJointEncoder*>(sensor), .joints = labels.size()};
    for (std::size_t k = 0; k < labels.size(); ++k) {
      auto const* const name =
          std::find(shape.jointNames.begin(), shape.jointNames.end(), labels[k]);
      if (name == shape.jointNames.end()) {
        continue;
      }
      int const dof = shape.dofInfo[name - shape.jointNames.begin()].offset;
      auto const* const at = std::find(target.dofs.begin(), target.dofs.end(), dof);
      if (at != target.dofs.end()) {
        encoder.outputs.push_back(static_cast<int32_t>(k));
        encoder.values.push_back(static_cast<std::size_t>(at - target.dofs.begin()));
      }
    }
    if (!encoder.outputs.empty()) {
      encoders.push_back(std::move(encoder));
    }
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<JointEncoderOffset>(std::move(driven), std::move(encoders));
}

/* The delay the robots' controller inputs take (`action.delay`), in physics steps. */
struct ActionDelay {
  int steps = 0;
  int substeps = 1;
};

/* The largest delayMs and jitterMs a delay line can take: its own values, and what the DR entries
   on it can write. */
struct DelayBounds {
  double delayMs = 0.0;
  double jitterMs = 0.0;
};

/* The measurement graph's delay lines a `sensor/<glob>` selector names (see
   TaskEnv::Impl::DelayTarget), and the bounds every selector of the env shares. */
struct SensorDelays {
  std::vector<SensorDelayLine*> lines;
  std::vector<std::string> nodes;
  std::map<SensorDelayLine const*, DelayBounds>* bounds = nullptr;
};

/* A delay of `value` in units of `unit` physics steps, in physics steps. */
int DelaySteps(real value, int unit, superdex::Error& error) {
  MOCHI_ERROR_IF(!(value >= 0_r), error, "DR: a delay is negative");
  return static_cast<int>(std::lround(value)) * unit;
}

std::string CheckAction(std::string_view path, dr::Temporal /*temporal*/) {
  return path == "delay" || path == "delay_decisions"
      ? std::string{}
      : "action has delay (physics steps) and delay_decisions, not '" + std::string{path} + "'";
}

std::string CheckSensor(std::string_view path, dr::Temporal temporal) {
  if (path != "delayMs" && path != "jitterMs") {
    return "sensor has delayMs and jitterMs, not '" + std::string{path} + "'";
  }
  return temporal == dr::Temporal::Interval
      ? "sensor." + std::string{path} + " draws at startup or reset"
      : std::string{};
}

std::string CheckEncoder(std::string_view path, dr::Temporal temporal) {
  if (path != "offset") {
    return "encoder has offset, not '" + std::string{path} + "'";
  }
  // Measured joints would show an interval draw a decision late.
  return temporal == dr::Temporal::Interval ? "encoder.offset draws at startup or reset"
                                            : std::string{};
}

/* `action.delay` on `robot`: every robot's controller inputs reach its controllers that many
   physics steps late (decisions with `delay_decisions`). */
std::unique_ptr<dr::Applier> MakeAction(
    dr::Entry const& entry,
    std::string_view path,
    dr::Target const& target,
    superdex::Error& error) {
  MOCHI_ERROR_IF(
      target.kind != dr::Target::Kind::Host || target.selector != "robot" ||
          entry.distribution.Width() != 1,
      error,
      "DR: action.delay targets robot, with one value");
  MOCHI_ERROR_RETURN(error, nullptr);
  auto* const delay = static_cast<ActionDelay*>(target.host);
  int const unit = path == "delay_decisions" ? delay->substeps : 1;
  return dr::MakeFieldApplier(
      entry,
      1,
      {0_r},
      [delay, unit](Span<real const> values, superdex::Error& status) {
        delay->steps = DelaySteps(values[0], unit, status);
      },
      {{.object = delay, .name = "action.delay"}});
}

/* `sensor.delayMs` and `sensor.jitterMs` on `sensor/<glob>`: the latency and the jitter (ms) of the
   measurement graph's delay lines whose node names match, one value or one per line. Refused when
   the largest delayMs + jitterMs the entries can write into a line exceeds its bufferMs. */
std::unique_ptr<dr::Applier> MakeSensor(
    dr::Entry const& entry,
    std::string_view path,
    dr::Target const& target,
    superdex::Error& error) {
  MOCHI_ERROR_IF(
      target.kind != dr::Target::Kind::Host || !target.selector.starts_with("sensor/"),
      error,
      "DR: sensor.delayMs and sensor.jitterMs target sensor/<glob>");
  MOCHI_ERROR_RETURN(error, nullptr);
  SensorDelays const& delays = *static_cast<SensorDelays*>(target.host);
  std::vector<SensorDelayLine*> const& lines = delays.lines;
  int32_t const width = entry.distribution.Width();
  MOCHI_ERROR_IF(lines.empty(), error, "DR: sensor/<glob> selects no delay line");
  for (std::size_t k = 0; k < lines.size(); ++k) {
    // No active-node query exists: the graph formats only the nodes the mapped measurements need.
    if (lines[k]->GetFormat().shape.empty()) {
      MOCHI_LOG_ERROR(
          "DR: %s selects %s, which no mapped measurement runs",
          std::string{target.selector}.c_str(),
          delays.nodes[k].c_str());
      MOCHI_ERROR_SET(error, "DR: sensor/<glob> selects a delay line no mapped measurement runs");
    }
  }
  MOCHI_ERROR_IF(
      width != 1 && width != static_cast<int32_t>(lines.size()),
      error,
      "DR: the draw width is neither 1 nor the number of delay lines");
  MOCHI_ERROR_RETURN(error, nullptr);
  bool const jitter = path == "jitterMs";
  DynamicArray<real> nominal;
  DynamicArray<dr::Field> writes;
  for (std::size_t k = 0; k < lines.size(); ++k) {
    SensorDelayLine::Params const params = lines[k]->GetParams();
    double const own = jitter ? params.jitterMs : params.delayMs;
    nominal.push_back(static_cast<real>(own));
    writes.push_back({.object = lines[k], .name = jitter ? "jitterMs" : "delayMs"});
    double const drawn = entry.distribution.Largest(width == 1 ? 0 : static_cast<int32_t>(k));
    double const largest = entry.operation == dr::Operation::Abs ? drawn
        : entry.operation == dr::Operation::Add                  ? own + drawn
                                                                 : own * drawn;
    DelayBounds& bound =
        delays.bounds->try_emplace(lines[k], DelayBounds{params.delayMs, params.jitterMs})
            .first->second;
    double& field = jitter ? bound.jitterMs : bound.delayMs;
    field = std::max(field, largest);
    if (!(bound.delayMs + bound.jitterMs <= params.bufferMs)) {
      MOCHI_LOG_ERROR(
          "DR: %s can give %s delayMs + jitterMs of %g ms, beyond its bufferMs of %g ms",
          std::string{target.selector}.c_str(),
          delays.nodes[k].c_str(),
          bound.delayMs + bound.jitterMs,
          params.bufferMs);
      MOCHI_ERROR_SET(error, "DR: sensor.delayMs + sensor.jitterMs can exceed a line's bufferMs");
    }
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return dr::MakeFieldApplier(
      entry,
      1,
      std::move(nominal),
      [lines, jitter](Span<real const> values, superdex::Error& status) {
        for (std::size_t k = 0; k < lines.size(); ++k) {
          SensorDelayLine::Params params = lines[k]->GetParams();
          (jitter ? params.jitterMs : params.delayMs) = static_cast<double>(values[k]);
          lines[k]->SetParams(params, status);
        }
      },
      std::move(writes));
}

/* `encoder.offset` on joints: the joints' encoder offsets, one per DOF or one for all (see
   JointEncoderOffset). */
std::unique_ptr<dr::Applier> MakeEncoder(
    dr::Entry const& entry,
    std::string_view /*path*/,
    dr::Target const& target,
    superdex::Error& error) {
  MOCHI_ERROR_IF(
      entry.operation != dr::Operation::Abs,
      error,
      "DR: encoder.offset targets joints, with one value or one per DOF, abs");
  MOCHI_ERROR_RETURN(error, nullptr);
  return MakeJointEncoderOffset(entry, target, error);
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

/* `overrides`, a merge patch on an IK-JSC spec, with targetFilter "none" removing the spec's
   jsc.ik.target_filter (a null in the patch), so that the IK takes each pose input as a step goal;
   `overrides` as it is for "spec". */
std::string IkTargetFilterOverrides(std::string const& overrides, std::string const& targetFilter) {
  if (targetFilter != "none") {
    return overrides;
  }
  picojson::value patch{picojson::object{}};
  if (!overrides.empty()) {
    std::string parseError;
    picojson::parse(patch, overrides.begin(), overrides.end(), &parseError);
  }
  picojson::object& fields = patch.get<picojson::object>();
  picojson::object jsc = fields.contains("jsc") && fields["jsc"].is<picojson::object>()
      ? fields["jsc"].get<picojson::object>()
      : picojson::object{};
  picojson::object ik = jsc.contains("ik") && jsc["ik"].is<picojson::object>()
      ? jsc["ik"].get<picojson::object>()
      : picojson::object{};
  ik["target_filter"] = picojson::value{};
  jsc["ik"] = picojson::value{ik};
  fields["jsc"] = picojson::value{jsc};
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

/* Where a slot's arm takes the effort scale of its JSC spec, as the env's setup finds it (see
   TaskEnv::ArmEffortScales): the source, whether the slot's armEffortLimitScale may set it, and,
   on an arm with neither a JSC_V3 nor a joint_qp filter (whose built controllers
   TaskEnv::ArmEffortScales reads), the scale its actuator entries take. */
struct ArmEffortTaker {
  std::string source;
  bool settable = false;
  std::optional<double> entryScale;
  /// Whether only a joint_qp filter's effort rows take it, the arm's actuators clipping at their
  /// own effort limits (an arm without a JSC_V3).
  bool jointQpOnly = false;
};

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
  } else if (jscV3 && (arm == choice.controllers.end() || arm->second != "jsc_v3")) {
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

std::string JointOfDof(Actor const& robot, std::size_t dof) {
  Error status;
  ArticulatedShapeInfo const shape = robot.GetArticulatedShapeInfo(status);
  std::size_t const joints = std::min(shape.jointNames.size(), shape.dofInfo.size());
  for (std::size_t j = 0; status.IsOK() && j < joints; ++j) {
    ArticulatedDofInfo const& info = shape.dofInfo[j];
    auto const first = static_cast<std::size_t>(info.offset);
    if (dof >= first && dof < first + static_cast<std::size_t>(info.GetSize())) {
      return std::string{std::string_view{shape.jointNames[j]}};
    }
  }
  return "dof " + std::to_string(dof);
}

/* The DR keys lab files may draw: the built-in ones and the joints' encoder offsets. */
Span<dr::KeyAlias const> Keys() {
  static std::vector<dr::KeyAlias> const keys = [] {
    Span<dr::KeyAlias const> const builtins = dr::BuiltinKeys();
    std::vector<dr::KeyAlias> all(builtins.begin(), builtins.end());
    all.push_back({kJointEncoderOffsetKey, "encoder.offset"});
    return all;
  }();
  return {keys.data(), keys.size()};
}

/* The frame banks whose frames an env checked (see TaskEnv::Impl::BindBank), so that the envs of a
   process that share a bank check its frames once. */
mochi::Guarded<std::vector<std::weak_ptr<superdex::recorder::FrameBank const>>>& CheckedBanks() {
  static mochi::Guarded<std::vector<std::weak_ptr<superdex::recorder::FrameBank const>>> checked;
  return checked;
}

/* A frame bank a restore warned of (see TaskEnv::Impl::WarnOfOtherStartupDr). A bank given to
   TaskEnv::Reset by reference has no owner and is known by its address alone. */
struct WarnedBank {
  superdex::recorder::FrameBank const* bank = nullptr;
  std::weak_ptr<superdex::recorder::FrameBank const> owner;
  bool owned = false;
};

/* The frame banks restores warned of, so that a process warns once per bank. */
mochi::Guarded<std::vector<WarnedBank>>& WarnedBanks() {
  static mochi::Guarded<std::vector<WarnedBank>> warned;
  return warned;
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

pinocchio::SE3 PinocchioPose(TransformRT const& pose) {
  Real3 const p = pose.GetTranslation();
  Real4 const q = pose.GetRotation().ToReal4();
  return {
      Eigen::Quaterniond{q[3], q[0], q[1], q[2]}.normalized().toRotationMatrix(),
      Eigen::Vector3d{p[0], p[1], p[2]}};
}

} // namespace

Span<dr::FieldFamily const> LabFields() {
  static std::vector<dr::FieldFamily> const families = [] {
    Span<dr::FieldFamily const> const builtins = dr::BuiltinFields();
    std::vector<dr::FieldFamily> all(builtins.begin(), builtins.end());
    all.push_back({.name = "action", .check = &CheckAction, .make = &MakeAction});
    all.push_back({.name = "encoder", .check = &CheckEncoder, .make = &MakeEncoder});
    all.push_back({.name = "sensor", .check = &CheckSensor, .make = &MakeSensor});
    return all;
  }();
  return {families.data(), families.size()};
}

/* A robot the env drives: the robot of a lab's only slot, or one slot's of a lab of several
   (LabConfig::slots). Its feature, controller and action names start with `prefix`. */
struct RobotUnit {
  /// The task objects by name, each with its pose in the world now.
  using ObjectPoses = std::vector<std::pair<std::string, std::function<TransformRT()>>>;

  /// The slot's name and choice, and "<slot>." in a lab of several slots, else empty.
  std::string slot;
  SlotBot robotChoice;
  std::string prefix;
  Scene* scene = nullptr;
  /// The robot's controllers, each one's held input, and its input at each episode's start: the
  /// binder's (see RobotControllers::Controller::initialInput), or a registry gripper's closure
  /// nearest its start pose.
  std::unique_ptr<RobotControllers> controllers;
  /// Its actuators' limits as the setup resolved them, for the controllers' limit tracking.
  std::vector<ActuatorLimits> actuatorLimits;
  /// The URDF of its nominal model under a robot driver's gravity (see NominalModel), else empty.
  std::string driverModel;
  /// The URDF of its nominal model for its firmware's gravity under encoder offsets (a
  /// gravity-compensated registry robot in a lab that draws them, see
  /// RobotControllers::SetFirmwareGravity), else empty.
  std::string firmwareModel;
  /// What on its registry arm takes the effort scale of the arm's JSC spec, where anything does
  /// (see TaskEnv::ArmEffortScales).
  std::optional<ArmEffortTaker> armEffort;
  /// Where a registry robot's controllers come from, by name (RegistryControllerSources); empty
  /// for a scene bot, whose controllers are its scene entry's.
  std::map<std::string, std::string> controllerSources;
  std::vector<std::vector<real>> inputs;
  std::vector<std::vector<real>> initialInputs;
  /// The delay its controller inputs take (`action.delay`), and the inputs of the last physics
  /// steps while it is not 0, oldest first.
  ActionDelay const* delay = nullptr;
  std::deque<std::vector<std::vector<real>>> delayed;
  /// A registry hand's joint target couplings (RobotRoles::targetConstraints).
  std::vector<JointTargetFloor> targetConstraints;
  /// Whether the inputs are a decision's not yet applied, and that flag for each of `delayed`, so
  /// action filters see a decision when its inputs reach them.
  bool decided = false;
  std::deque<bool> delayedDecisions;
  /// The controlled robot's articulation.
  Actor* robot = nullptr;
  Actor* baseLink = nullptr;
  /// The task's frame (SlotBot::taskFrame): the base link unless the lab names another.
  Actor* frameLink = nullptr;
  std::string baseLinkName;
  /// Whether the base link is the articulation's root, the frame of pose inputs.
  bool baseIsRoot = false;
  /// A registry robot's tool center point, and its collision links (the `collision_links` link
  /// set); none and empty without a registry.
  std::optional<RobotFrame> registryTcp;
  std::vector<std::string> collisionLinks;
  /// The robot's named link sets (`end_effector.<set>.<rest>` features).
  LinkSets linkSets;
  /// Whether the slot's taskFrameRotation turns the task frame from its link's, and that
  /// rotation, normalized.
  bool frameTurned = false;
  Quaternion frameRotation{};
  /// Each joint group's DOFs, by name: each controller's.
  std::map<std::string, std::vector<int>, std::less<>> groups;
  /// The action slices and joint commands, in the action's order.
  ActionManager actionManager;
  /// Each joint_qp filter's position margins (rad), one per joint, by its controller.
  std::map<int, std::vector<double>> filterMargins;
  /// Where the robot's slice of the env's action starts, and its width.
  int actionOffset = 0;
  int actionWidth = 0;
  /// Each controller's input kind as the action slices see it: its own, except that a diff_ik
  /// filter's arm takes a Pose.
  std::vector<std::string> inputKinds;
  /// The arm a diff_ik filter drives, or -1, and the link its TCP pose input is on.
  int ikArm = -1;
  /// Each diff_ik filter's controller and the component output it restarts from (its
  /// seedCommand's "reset_seed").
  std::vector<std::pair<int, std::string>> filterSeeds;
  Actor const* ikTcpLink = nullptr;
  /// The joints by DOF, read at each physics step when an action filter needs them.
  std::vector<real> jointPositions;
  std::vector<real> jointVelocities;

  /* The controlled robot's link `link`, through the articulation's own link actors, so another
     instance of the same robot never matches; null with `error` set when there is none. */
  [[nodiscard]] Actor* FindRobotLink(std::string const& link, std::string& error) const {
    Error status;
    ArticulatedShapeInfo const shape = robot->GetArticulatedShapeInfo(status);
    Span<ActorHandle const> const links = robot->GetNestedLinkActors(status);
    for (std::size_t l = 0; status.IsOK() && l < links.size() && l < shape.linkNames.size(); ++l) {
      if (std::string_view{shape.linkNames[l]} == link) {
        return scene->GetActor(links[l]);
      }
    }
    error = "the robot has no link '" + link + "'";
    return nullptr;
  }

  std::vector<real> RobotPose() const {
    std::vector<real> pose(robot->GetNumDofs());
    robot->GetArticulatedPose(Span<real>{pose.data(), pose.size()}, ErrorAssert{});
    return pose;
  }

  /* A pose in the articulation root frame (a pose input) in the base link's frame. */
  TransformRT FromRootToBase(TransformRT const& pose) const {
    return baseIsRoot
        ? pose
        : RelativePose(baseLink->GetRootTransform(), robot->GetRootTransform() * pose);
  }

  /* Controller `c`'s current input; a diff_ik arm's, its live TCP pose in the articulation root
     frame. */
  void CurrentInput(int c, std::vector<real>& input) const {
    if (c != ikArm) {
      controllers->CurrentInput(c, input, ErrorAssert{});
      return;
    }
    input.resize(7);
    // Under a nonzero encoder offset, the diff_ik filter's model's tool pose at the reading.
    std::vector<int> const& dofs = controllers->Controllers()[c].dofs;
    if (ActionFilter const* const filter = actionManager.FilterOf(c);
        filter != nullptr && std::any_of(dofs.begin(), dofs.end(), [this](int dof) {
          return controllers->MeasurementOffset(dof) != 0_r;
        })) {
      std::vector<real> reading(static_cast<std::size_t>(robot->GetNumDofs()));
      robot->GetArticulatedPose(Span<real>{reading.data(), reading.size()}, ErrorAssert{});
      for (std::size_t dof = 0; dof < reading.size(); ++dof) {
        reading[dof] += controllers->MeasurementOffset(static_cast<int>(dof));
      }
      if (filter->ToolPose({{reading.data(), reading.size()}, {}}, {input.data(), input.size()})) {
        return;
      }
    }
    TransformRT const linkFromTcp{registryTcp->rotation, registryTcp->offset};
    WritePoseInput(
        RelativePose(robot->GetRootTransform(), ikTcpLink->GetRootTransform() * linkFromTcp),
        {input.data(), input.size()});
  }

  /* Controller `c`'s live tool pose (its current input), in the base link's frame. */
  TransformRT ToolFromBase(int c) const {
    std::vector<real> current;
    CurrentInput(c, current);
    return FromRootToBase(PoseFromInput({current.data(), current.size()}));
  }

  /* The task frame's pose in the world: its link's, turned by the slot's taskFrameRotation. */
  TransformRT WorldFromFrame() const {
    TransformRT const link = frameLink->GetRootTransform();
    return frameTurned ? link * TransformRT(frameRotation) : link;
  }

  /* A world pose in the task frame. */
  TransformRT FromFrame(TransformRT const& world) const {
    return RelativePose(WorldFromFrame(), world);
  }

  /* A pose in the base link's frame in the task frame. */
  TransformRT BaseToFrame(TransformRT const& fromBase) const {
    return frameLink == baseLink && !frameTurned
        ? fromBase
        : FromFrame(baseLink->GetRootTransform() * fromBase);
  }

  static std::vector<real> GroupJoints(
      std::vector<real> const& pose,
      std::vector<int> const& dofs) {
    std::vector<real> joints;
    joints.reserve(dofs.size());
    for (int const dof : dofs) {
      joints.push_back(pose[dof]);
    }
    return joints;
  }

  /* Sets each controller's input to its initial input, a pose input to the live tool pose, and a
     joint-position input to the live joints under SlotBot::jointInputsAtReset "measured". */
  void SetInitialInputs() {
    bool const measuredJoints = robotChoice.jointInputsAtReset == "measured";
    for (std::size_t c = 0; c < inputs.size(); ++c) {
      if (inputKinds[c] == kPose || (measuredJoints && inputKinds[c] == kJointPositions)) {
        CurrentInput(static_cast<int>(c), inputs[c]);
      } else {
        inputs[c] = initialInputs[c];
      }
    }
    ResetActions();
  }

  /* Zeroes the joints' velocity and effort targets and holds the action filters and the delayed
     inputs at the current inputs. */
  void ResetActions() {
    delayed.assign(1, inputs);
    delayedDecisions.assign(1, false);
    decided = false;
    actionManager.Reset({inputs.data(), inputs.size()}, ReadJoints());
  }

  /* The velocity of `actor`'s point `pointLocal` in the task frame's axes (not relative to a
     moving frame). */
  Twist TwistFromBase(Actor const* actor, Real3 const& pointLocal) const {
    Twist const world = ReadWorldTwist(actor, pointLocal);
    TransformRT const worldFromFrame = WorldFromFrame();
    return {
        .linear = worldFromFrame.TransformDirectionInverse(world.linear),
        .angular = worldFromFrame.TransformDirectionInverse(world.angular)};
  }

  /* The joints now as the encoders read them (each position plus its driving controller's
     measurement offset), when there are action filters, which read them; empty otherwise. */
  JointState ReadJoints() {
    if (!actionManager.Filters()) {
      return {};
    }
    std::size_t const dofs = static_cast<std::size_t>(robot->GetNumDofs());
    jointPositions.resize(dofs);
    jointVelocities.resize(dofs);
    robot->GetArticulatedPose(Span<real>{jointPositions.data(), dofs}, ErrorAssert{});
    robot->GetArticulatedJointVelocities(Span<real>{jointVelocities.data(), dofs}, ErrorAssert{});
    for (std::size_t dof = 0; dof < dofs; ++dof) {
      // A zero offset leaves the reading bit-identical.
      if (real const offset = controllers->MeasurementOffset(static_cast<int>(dof));
          offset != 0_r) {
        jointPositions[dof] += offset;
      }
    }
    return {{jointPositions.data(), dofs}, {jointVelocities.data(), dofs}};
  }

  /* The bones along every finger, from the fingers' common base link to each tip link (the
     robot's "fingers.*.groups.tipLink" set): each a link and one of its children, by link actor
     (see FeatureScene::skinBones). None without tip links. */
  std::vector<std::pair<Actor const*, Actor const*>> FingerBones(
      ArticulatedShapeInfo const& shape,
      Span<ActorHandle const> links) const {
    auto const tips = linkSets.find("fingers.*.groups.tipLink");
    if (tips == linkSets.end()) {
      return {};
    }
    std::vector<std::vector<int>> chains;
    for (std::string const& tip : tips->second) {
      std::vector<int> chain;
      for (std::size_t l = 0; l < shape.linkNames.size(); ++l) {
        if (std::string_view{shape.linkNames[l]} == tip) {
          for (int at = static_cast<int>(l); at >= 0; at = shape.parents[at]) {
            chain.insert(chain.begin(), at);
          }
        }
      }
      if (!chain.empty()) {
        chains.push_back(std::move(chain));
      }
    }
    if (chains.empty()) {
      return {};
    }
    // The chains run from the root; they share the links up to the fingers' common base.
    std::size_t base = 0;
    while (std::all_of(chains.begin(), chains.end(), [&](std::vector<int> const& c) {
      return base + 1 < c.size() && c[base + 1] == chains.front()[base + 1];
    })) {
      ++base;
    }
    std::vector<std::pair<Actor const*, Actor const*>> bones;
    for (std::vector<int> const& chain : chains) {
      for (std::size_t i = base; i + 1 < chain.size(); ++i) {
        bones.emplace_back(scene->GetActor(links[chain[i]]), scene->GetActor(links[chain[i + 1]]));
      }
    }
    return bones;
  }

  /* With skinContactBones: the bones the skin's points go to (FingerBones, else every link to each
     child, then a bone beyond each link with no child that isn't welded to its parent, counted in
     `leaves`; see FeatureScene::skinBones) in `bones`, and per bone the links its points count
     for: the bone's link (a bone beyond a leaf: the leaf) and every link welded to it (Hard joints,
     either way). */
  std::vector<std::vector<Actor const*>> SkinBoneLinks(
      ArticulatedShapeInfo const& shape,
      Span<ActorHandle const> links,
      std::vector<std::pair<Actor const*, Actor const*>>& bones,
      std::size_t& leaves) const {
    bool const everyLink = bones.empty();
    std::size_t const count = std::min(links.size(), shape.parents.size());
    if (bones.empty()) {
      for (std::size_t l = 0; l < count; ++l) {
        int const parent = shape.parents[l];
        if (parent >= 0 && parent < static_cast<int>(l)) {
          bones.emplace_back(scene->GetActor(links[parent]), scene->GetActor(links[l]));
        }
      }
    }
    // Each link's weld group by its topmost link reached through Hard joints. Mochi's
    // ArticulatedShapeInfo puts a parent before its child (parents[l] < l) and link l's own joint
    // at jointTypes[l] (cycle joints come after the links'); a link that breaks either is left
    // unwelded.
    std::vector<std::size_t> group(count);
    for (std::size_t l = 0; l < count; ++l) {
      int const parent = shape.parents[l];
      bool const welded = parent >= 0 && parent < static_cast<int>(l) &&
          l < shape.jointTypes.size() && shape.jointTypes[l] == ArticulatedJointType::Hard;
      group[l] = welded ? group[parent] : l;
    }
    std::vector<std::vector<Actor const*>> boneLinks;
    for (auto const& bone : bones) {
      std::vector<Actor const*>& counted = boneLinks.emplace_back();
      for (std::size_t l = 0; l < count; ++l) {
        if (scene->GetActor(links[l]) != bone.first) {
          continue;
        }
        for (std::size_t m = 0; m < count; ++m) {
          if (group[m] == group[l]) {
            counted.push_back(scene->GetActor(links[m]));
          }
        }
      }
    }
    leaves = 0;
    if (everyLink) {
      std::vector<bool> hasChild(count);
      for (std::size_t l = 0; l < count; ++l) {
        int const parent = shape.parents[l];
        if (parent >= 0 && static_cast<std::size_t>(parent) < l) {
          hasChild[parent] = true;
        }
      }
      // A leaf not welded to its parent is a weld group of its own, credited by its own bone.
      for (std::size_t l = 0; l < count; ++l) {
        int const parent = shape.parents[l];
        if (!hasChild[l] && parent >= 0 && static_cast<std::size_t>(parent) < l && group[l] == l) {
          bones.emplace_back(scene->GetActor(links[parent]), scene->GetActor(links[l]));
          boneLinks.push_back({scene->GetActor(links[l])});
          ++leaves;
        }
      }
    }
    return boneLinks;
  }

  /* Steps the robot's controllers toward their inputs and applies their efforts for the next
     physics step, `physicsDt` long. */
  void StepControl(double physicsDt, Error& error) {
    controllers->Step(ControlInputs(physicsDt), physicsDt, error);
  }

  /* The controllers' inputs for the next physics step, `physicsDt` long, through the action
     filters; valid until the next call. */
  Span<std::vector<real> const> ControlInputs(double physicsDt) {
    std::vector<std::vector<real>> const& delayedInputs = DelayedInputs();
    bool const decision = DelayedDecision();
    return actionManager.ControllerInputs(
        {delayedInputs.data(), delayedInputs.size()}, ReadJoints(), physicsDt, decision);
  }

  /* The inputs the controllers take at this physics step: the actions' own, or those `delay`
     physics steps ago (the inputs at the episode start, early in an episode). */
  std::vector<std::vector<real>> const& DelayedInputs() {
    if (delay == nullptr || delay->steps == 0) {
      delayed.clear();
      delayedDecisions.clear();
      return inputs;
    }
    delayed.push_back(inputs);
    delayedDecisions.push_back(decided);
    while (delayed.size() > static_cast<std::size_t>(delay->steps) + 1) {
      delayed.pop_front();
      delayedDecisions.pop_front();
    }
    return delayed.front();
  }

  /* Whether the inputs DelayedInputs last gave are a new decision's; a decision counts once. */
  bool DelayedDecision() {
    bool const decision = delayedDecisions.empty() ? decided : delayedDecisions.front();
    if (!delayedDecisions.empty()) {
      delayedDecisions.front() = false;
    }
    decided = false;
    return decision;
  }

  [[nodiscard]] bool TargetsAreFinite() const {
    return std::all_of(inputs.begin(), inputs.end(), [](std::vector<real> const& t) {
      return std::all_of(t.begin(), t.end(), [](real v) { return std::isfinite(v); });
    });
  }

  /* The first of its controllers' inputs that is not finite, as `targets: <controller>[i]`, with
     the joint for a joint input; empty when all are finite. */
  [[nodiscard]] std::string NonFiniteTarget() const {
    for (std::size_t c = 0; c < inputs.size(); ++c) {
      for (std::size_t i = 0; i < inputs[c].size(); ++i) {
        if (std::isfinite(inputs[c][i])) {
          continue;
        }
        RobotControllers::Controller const& bound = controllers->Controllers()[c];
        std::string text = "targets: " + prefix + bound.name + "[" + std::to_string(i) + "]";
        if ((bound.kind == kJointPositions || bound.kind == kJointReference) &&
            i < bound.dofs.size()) {
          text += " (" + JointOfDof(*robot, static_cast<std::size_t>(bound.dofs[i])) + ")";
        }
        return text;
      }
    }
    return {};
  }

  /* Turns the robot's slice of decision `step`'s action into the controllers' inputs, each slice
     its part of it. */
  void ProcessAction(Span<float const> action, int step) {
    actionManager.Process(
        action,
        step,
        [this](int c, std::vector<real>& input) { CurrentInput(c, input); },
        {inputs.data(), inputs.size()});
    decided = true;
  }

  /* Applies the robot's slice of decision `step`'s action again for the slices that take it at
     every physics step, from the controllers' inputs measured now, and the streams, before the
     decision's physics step `substep`. */
  void ReapplyEachSubstep(Span<float const> action, int step, int substep) {
    actionManager.Substep(
        action,
        step,
        [this](int c, std::vector<real>& input) { CurrentInput(c, input); },
        {inputs.data(), inputs.size()},
        substep);
  }

  /* `action`'s slice that is the robot's. */
  [[nodiscard]] Span<float const> ActionOf(Span<float const> action) const {
    return action.subspan(
        static_cast<std::size_t>(actionOffset), static_cast<std::size_t>(actionWidth));
  }
};

namespace {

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

/* What an action slice's values are relative to (ActionSlice::Params::from), from its deltaFrom. */
ActionSlice::From SliceFrom(ActionSpec const& actionSpec) {
  if (actionSpec.deltaFrom == names::kDeltaFromTarget ||
      actionSpec.deltaFrom == names::kDeltaFromFilter ||
      actionSpec.deltaFrom == names::kDeltaFromStop) {
    return ActionSlice::From::Target;
  }
  return actionSpec.deltaFrom == names::kDeltaFromMeasured ? ActionSlice::From::Measured
                                                           : ActionSlice::From::Nothing;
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

struct TaskEnv::Impl final : ComponentHost, RobotUnit {
  struct TaskObject {
    std::string name;
    std::vector<Actor*> actors;
    /// An articulated object's link actors (its first actor's), the root link first; empty for a
    /// rigid object.
    std::vector<Actor*> links;
    /// Each actor's pose in the spawn's frame, which stays fixed as the spawn moves.
    std::vector<TransformRT> spawnFromActor;
    /// The object's frame in its first actor's frame (LabConfig::objectFrames); identity when the
    /// lab names none.
    TransformRT actorFromObject{};
    TransformRT resetWorld{};
    /// Whether a support force (the Support effect) acts on the object.
    bool supported = false;
    /// The constraints between two of its actors or links and their stiffness, both read at the
    /// first ScaleConstraints (the scene owns the constraints for the env's life).
    std::optional<std::vector<std::pair<Constraint*, real>>> constraints;
  };

  LabConfig config;
  RoboticsContext* robotics = nullptr;
  /// The bot scene's chosen bots, in a physics scene the env owns.
  std::optional<BotScene> botScene;
  /// The names of the bots botScene loads.
  std::vector<std::string> loadedBots;
  /// The controller specs the registry gives the robots the env runs, and their controller models.
  std::set<std::string> robotSpecs;
  std::set<std::string> controllerModels;
  BotTaskPrefab task;
  /// Where the task's root-level spawns go: the bot scene's task root composed with the task's
  /// offset (ComputeWorldFromTask), the identity for a scene without one.
  TransformRT worldFromTask{};
  /// The station randomization's features of α's bounds, empty without one (LabConfig::station);
  /// its pose at α = 0 in the task frame; and the episode's α, 1 without one.
  std::array<FeatureReader, 2> stationBounds;
  TransformRT stationAtZero{};
  float stationAlpha = 1.0f;
  /* The mounts the base-pose randomization moves (LabConfig::basePose), each robot's root with its
     pose in the bot scene, empty when it is off; its scale feature, or none for 1; and the current
     episode's offset of the first mount (translation, rotation vector). */
  std::vector<std::pair<Actor*, TransformRT>> mounts;
  FeatureReader basePoseScale;
  std::array<float, 6> basePoseOffset{};
  std::vector<TaskObject> objects;
  std::vector<PoseDraw> draws;
  /// Every robot the env drives: this unit first, then the further slots' robots (owned by
  /// `slotUnits`), in the bot scene's slot order.
  std::vector<RobotUnit*> units;
  /// The primary robot's end-effector joints by name (empty: every joint), as role targets write
  /// them.
  std::vector<std::string> effectorJointNames;
  /// The base scene's collision planes by actor name (ScenePlanes); nullopt for one not readable.
  std::map<std::string, std::optional<depen_geometry::PlaneShape>> scenePlanes;
  std::vector<std::unique_ptr<RobotUnit>> slotUnits;
  /// The slots' arms' shared IK (LabConfig::sharedIk), or null; its arms are units' controllers.
  std::unique_ptr<SharedArmIk> sharedIk;
  /// Each unit's controller inputs for the coming physics step, while a shared IK steps.
  std::vector<Span<std::vector<real> const>> stepInputs;
  /// A bot whose controllers hold their inputs (LabConfig::heldBots).
  struct HeldBot {
    std::string name;
    std::unique_ptr<RobotControllers> controllers;
    std::vector<std::vector<real>> inputs;
  };
  std::vector<HeldBot> held;
  std::optional<StateHandle> baseline;

  EnvSpec spec;
  /// The diff_ik filter's arm IK until the filter takes it.
  ArmIk armIk;
  /// The arm's joint trajectory filter limits, which a ruckig or joint_qp filter on the arm
  /// defaults to; and whether the arm is a JSC_V3 the env put in setpoint mode for an action filter
  /// to stream its reference into.
  std::optional<control::JointTrajectoryFilterConfig> armJointFilter;
  bool armStreams = false;
  /// The arm's nominal model and spec for a joint_qp filter on it.
  lab::ArmJointQp armJointQp;
  /// The last decision's action and the one before it, zeros after a reset (the `action` and
  /// `action.previous` features).
  std::vector<float> lastAction;
  std::vector<float> previousAction;
  /// A feature as written: `history` frames one control step apart, each value multiplied by its
  /// scale.
  struct Feature {
    /// An observation or critic feature's last sensor of its chain (see AddChain), whose latest
    /// sample holds its frames; null for a record or a feature with no values.
    SensorBase const* output = nullptr;
    /// A record's reader (see ReadRecords).
    FeatureReader reader;
    int history = 1;
    std::vector<float> scale;
    float clipLow = -std::numeric_limits<float>::infinity();
    float clipHigh = std::numeric_limits<float>::infinity();
    bool tanh = false;
  };
  std::vector<Feature> observation;
  std::vector<Feature> critic;
  std::vector<Feature> record;
  /// The values drawn for each DR key this episode (see SetDrValues).
  std::map<std::string, std::vector<float>, std::less<>> drValues;
  /// Every DR key the lab declares, startup keys a variant drops included.
  std::vector<std::string> drKeys;
  /// The record row read after the last decision's physics or at the last reset (see
  /// ReadRecords), and the one snapshotted at the last reset or step, before the components'
  /// Advance.
  std::vector<float> recordStage;
  std::vector<float> recordRow;
  FeatureScene features;
  std::unique_ptr<ComponentRunner> components;
  /// The lab file's terminations, their features read live.
  Terminations terminations;
  /// The terminations BindTerminations added to the lab's (TaskEnv::ImplicitTerminations).
  std::vector<TerminationSpec> implicitTerminations;
  /// TaskEnv::AppliedDefaults.
  std::vector<std::string> appliedDefaults;
  /// The `peak:<feature>` features (see PeakReader), each with the reader of its feature (read live
  /// after every substep, as a termination checked at every substep reads it), the largest of each
  /// value over the last control step's substeps (NaN if any was NaN), and the physics step it was
  /// taken at (-1 before).
  struct Peak {
    FeatureReader reader;
    std::vector<float> values;
    std::vector<float> peak;
    int64_t step = -1;
    /// For `substeps_above:<threshold>:<feature>`, the threshold: then `peak` is one value, the
    /// count of the control step's substeps at which any value exceeded it (NaN if any was NaN).
    std::optional<float> above;
  };
  mutable std::vector<std::unique_ptr<Peak>> peaks;
  /// The lab file's reward, metric and curriculum terms.
  std::unique_ptr<Terms> terms;
  /// The globals' names and values, the eval values until SetGlobals.
  std::vector<std::string> globalNames;
  std::vector<float> globals;
  /// Whether a feature reads each global, set as they are bound (see CheckGlobalsRead).
  mutable std::vector<bool> globalsRead;
  std::unique_ptr<dr::Randomizer> randomizer;
  /// The current episode's DR values (see TaskEnv::DrValues).
  DREpisode episodeValues;
  /// The keys of the values drawn for each episode: the reset entries' and the pose draws'.
  std::set<std::string, std::less<>> episodeKeys;
  /// The fields the build changed in each edited bot and task object prefab, as JSON.
  std::map<std::string, std::string> botEdits;
  /// The actors and skinned bots whose contact damping the env wrote (see TaskEnv::DampedActors).
  std::set<std::string> dampedActors;
  std::map<std::string, std::string> objectEdits;
  /// Whether a field entry draws the scene's gravity, which then is the episode's own (see
  /// ApplyDR).
  bool drawsGravity = false;
  /// The `action.delay` entries' target and the `sensor.*` entries' delay lines.
  ActionDelay actionDelay;
  std::deque<SensorDelays> sensorDelays;
  std::map<SensorDelayLine const*, DelayBounds> delayBounds;
  uint64_t episodeSeed = 0;
  Real3 gravity{};
  bool gravityChanged = false;

  int64_t step = 0;
  /// Whether an episode has begun, so that only the first may start at a random step.
  bool started = false;
  /// The scene's Newton cap (nonLinearSolver.maxIter), read at each reset, and whether the reset's
  /// settle steps are running (see CountSolverStep).
  int newtonMaxIter = 0;
  bool resetSettling = false;
  /// Whether a frame restore set the inputs during this reset.
  bool inputsRestored = false;
  /// Whether this reset restored a frame from a bank (StepContext::Restore or a bank reset).
  bool bankRestored = false;
  /// The restored bank episode's recorded gravity (world axes, names::kGravityProperty), if it has
  /// one; empty without a restore.
  std::optional<Real3> restoredGravity;
  /// Whether this reset restored a frame from a bank bound with skipPoseDr.
  bool restoredSkipPoseDr = false;
  /// Whether the last reset succeeded and no step failed since, so the env may step.
  /// The reset rule's object, its bounds and the links (see ResetValidity); no object without a
  /// rule.
  Actor const* validityObject = nullptr;
  Bounds validityBounds;
  std::vector<Actor const*> validityLinks;
  /// The pose-class draws the last reset took (see TaskEnv::ResetDraws).
  int resetDraws = 0;
  /// The bound reset depenetration (LabConfig::resetDepenetration); `on` false without the block.
  struct Depenetration {
    bool on = false;
    ResetDepenetration rule;
    /// A body to move: its name, the actor moved (an object's actor or the robot's root actor)
    /// and every actor whose contacts are the body's (the object's actor, or the robot's links).
    struct Body {
      std::string name;
      Actor* moved = nullptr;
      std::vector<ActorHandle> own;
    };
    std::vector<Body> bodies;
    std::vector<ActorHandle> counterparts;
    std::vector<ActorHandle> selfLinks;
    /// selfExact "mesh": the selfLinks index pairs the scene lets collide (bound once).
    std::vector<std::pair<int, int>> selfMeshPairs;
    /// The actors with sample points, which register the contact query.
    std::vector<ActorHandle> sampled;
    /// The reset DR keys of the hand-joint draw (targets on joints), redrawn after a self overlap.
    std::set<std::string> handKeys;
    /// Set by ResetEpisode around its draws; read by BeginEpisode.
    bool active = false;
    int handDraw = 0;
    /// The current draw's verdict after BeginEpisode: 0 clear, 1 self overlap, 2 body overlap.
    int verdict = 0;
    std::string failPair;
    double failDepth = 0.0;
    double drawShift = 0.0;
    std::array<double, 3> drawShiftVector{};
    int drawIterations = 0;
    ResetDepenetrationStats stats;
  } depen;
  /// See TaskEnv::InertKeys.
  std::vector<TaskEnv::InertKey> inertKeys;
  bool ready = false;
  /// See TaskEnv::Serial and TaskEnv::ResetSerial.
  uint64_t serial = NextSerial();
  uint64_t resetSerial = 0;
  // The tracked actors' states, read by the finite check each control step.
  std::vector<ActorStateSnapshot> stateSnapshot;
  // The task objects' positions when the episode started and now, for the lab's stateBounds.
  std::vector<Real3> objectStarts;
  std::vector<Real3> objectPositions;
  /// A frame bank bound to the scene, for restores.
  struct BoundFrames {
    std::shared_ptr<superdex::recorder::FrameBank const> bank;
    std::unique_ptr<superdex::recorder::EpisodeRestorer> restorer;
    /// The robot's index among the bank's actors, whose controllers' targets a restore holds.
    int32_t robotActor = -1;
    /// Each held bot's index among the bank's actors, or -1 when the bank does not restore it.
    std::vector<int32_t> heldActors;
    /// Whether frames recorded with other startup DR values than the env's restore silently.
    bool expectDifferentDr = false;
    /// Whether a reset that restores one of its frames keeps the frame's placement over the lab's
    /// reset DR of the pose fields (kPoseFields).
    bool skipPoseDr = false;
  };
  /// The banks components bound (see BindContext::Frames).
  std::vector<BoundFrames> frameBanks;
  /// The joint controllers components set (ComponentHost::JointGroup), by id: robot and controller.
  std::vector<std::pair<RobotUnit*, int>> settableGroups;
  /// The first component effect refused since the reset for a value that was not finite, as
  /// `effect: <component> <effect>`; the next decision ends the episode as non-finite with it.
  std::string rejectedEffect;
  int physicsHz = 0;
  int maxSteps = 0;
  int substeps = 1;
  double physicsDt = 0.0;
  /// The link that carries LabConfig::deskLoad, the arm's tool link, or null; the load's force in
  /// world axes and its point in the link's frame; the robot's DOFs and their efforts with the
  /// load.
  Actor* deskLoadLink = nullptr;
  Real3 deskLoadForce{};
  Real3 deskLoadPoint{};
  std::vector<int> deskLoadDofs;
  std::vector<real> deskLoadEfforts;
  /// The observation and critic features' sensors (see AddChain), declared before the graph that
  /// borrows them.
  std::vector<std::unique_ptr<SensorFunction>> featureSources;
  std::vector<std::unique_ptr<SensorUniformNoise>> uniformNoises;
  std::vector<std::unique_ptr<SensorGaussianNoise>> gaussianNoises;
  std::vector<std::unique_ptr<SensorOutlierInjection>> outlierInjections;
  std::vector<std::unique_ptr<SensorTemporalWindow>> featureWindows;
  /// The observation graph: each observation and critic feature's chain, stepped after the
  /// components changed the world for the next decision and at a reset, on the clock of the bot
  /// scene's measurement graph (see SampleObservations).
  SensorGraph observationGraph;
  /// With config.cameras, the bot scene's cameras behind a capture clock, outputs of its sensor
  /// graph (see TaskEnv::Camera).
  std::vector<SensorCamera const*> cameras;
  TaskEpisodeResult result;
  // The top-level rigid and articulated actors, whose states the finite check reads.
  std::vector<Actor*> trackedActors;
  /// The diff_ik filter's IK, which the filter owns; null without one.
  control::IkReferenceGenerator const* diffIk = nullptr;
  /// LabConfig::entities' actors by role.
  std::vector<std::pair<std::string, Actor const*>> entityActors;
  /// A pose a `displacement` feature measures and the pose at the end of the episode's reset.
  struct StartPose {
    std::function<TransformRT()> pose;
    TransformRT value;
  };
  std::vector<std::unique_ptr<StartPose>> startPoses;
  /// An entity role that already named a pose or a joint group of the features; empty for none.
  std::string entityClash;
  /// Whether the task's criteria are checked here once per decision (LabConfig::taskCriteriaAt
  /// "decision") rather than in the bot scene after every physics step.
  bool criteriaAtDecisions = false;
  /// Whether the components' Sense runs before the decision's records and terminations are read
  /// (LabConfig::senseTiming "live", the default).
  bool senseLive = true;
  /// Checked once per decision: the episode's criteria, none when the task has none, and their
  /// outcome, sticky as the bot scene's.
  std::optional<TerminationMonitor> decisionCriteria;
  TerminationOutcome decisionOutcome;

  /* The actor named `suffix` or ending in "/suffix"; null with `error` set when there is none. */
  [[nodiscard]] Actor* FindActor(std::string_view suffix, std::string& error) const {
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

  /* Task object `name`, or null with `error` set when the task has none. */
  TaskObject const* Object(std::string_view name, Error& error) const {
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

  /* The actor that carries a task object's frame: its first actor, or an articulated object's root
     link (an articulated actor's own root transform stays where it was placed while its links
     move). */
  static Actor const* FrameActor(TaskObject const& object) {
    return object.links.empty() ? object.actors.front() : object.links.front();
  }

  /* A task object's pose in the world: its frame on its first actor (see
     TaskObject::actorFromObject). */
  /* Gives `object`'s reset pose the sign of its restored frame's rotation in `episode`: Mochi may
     hold a restored articulation's root rotation with the other sign, and a bank's rotations keep
     the sign of the demos' turning (an object turning many times, such as a screw). */
  static void
  SignAsBanked(TaskObject& object, recorder::BankEpisode const& episode, std::size_t frame) {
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

  static TransformRT WorldFromObject(TaskObject const& object) {
    return FrameActor(object)->GetRootTransform() * object.actorFromObject;
  }

  /* The bodies a dynamic task object moves: its dynamic
     rigid actors, or a free-root articulated object's links, root first (a tool's handle, whose
     local z is its shaft); none for a static object. */
  std::vector<Actor const*> ObjectBodies(TaskObject const& object) const {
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

  /* The object's pose in the world with its spawn at `worldFromSpawn`, and back. */
  static TransformRT ObjectAt(TaskObject const& object, TransformRT const& worldFromSpawn) {
    return worldFromSpawn * object.spawnFromActor.front() * object.actorFromObject;
  }
  static TransformRT SpawnAt(TaskObject const& object, TransformRT const& worldFromObject) {
    return worldFromObject * Invert(object.actorFromObject) * Invert(object.spawnFromActor.front());
  }

  /* Lists the scene's top-level rigid and articulated actors for the finite check. */
  void TrackActors() {
    scene->ForEachActor([this](Actor* actor) {
      ActorType const type = actor->GetType();
      if (!actor->IsNestedLinkActor() &&
          (type == ActorType::Rigid || type == ActorType::Articulated)) {
        trackedActors.push_back(actor);
      }
    });
  }

  /* Sets the lab's contact pair overrides (LabConfig::contactPairs) over the pairs' own. */
  [[nodiscard]] bool SetContactPairs(std::string& error) {
    for (ContactPairSpec const& pairs : config.contactPairs) {
      superdex::Error status;
      for (auto const& [a, b] : dr::ResolvePairs(pairs.pair, *botScene, status)) {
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

  /* Writes LabConfig::elastoPlasticFriction, when set, to every actor with contact parameters, and
     `damping` (LabConfig::contactDamping or its physics profile's), when set, to every such actor
     whose damping is 0 (a skinned bot's skin included, which the bot's prefab edit also set before
     the skin was built). An actor with a collider but no contact parameters refuses the env. */
  [[nodiscard]] bool SetContactDefaults(std::optional<real> damping, std::string& error) {
    if (!config.elastoPlasticFriction && !damping) {
      return true;
    }
    std::string problem;
    scene->ForEachActor([&](Actor* actor) {
      if (!problem.empty()) {
        return;
      }
      Error status;
      ContactParams params = actor->GetContactParams(status);
      if (!status.IsOK()) {
        // Mochi's only failure here is a missing ContactParams component, which only actors without
        // a collider lack (shapeless links, an unskinned articulated root).
        if (actor->GetColliderType() != ColliderType::None) {
          problem = std::string{actor->GetName()} + ": " + status.GetDescription();
        }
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

  /* Spawns every reset-state object at its declared pose, from its prefab as startup DR edits it.
   */
  [[nodiscard]] bool SpawnTaskObjects(DREpisode const& startup, std::string& error) {
    for (SpawnEntry const& entry : task.resetState) {
      if (!GetPrefabSelection(entry).empty()) {
        return Refuse(
            error,
            "task object " + std::string{entry.name.c_str()} +
                " chooses among prefabs, which is not supported yet");
      }
      DynamicString const poseClass = GetPoseRandomizationClass(entry);
      if (!poseClass.empty()) {
        draws.push_back({entry.name.c_str(), poseClass.c_str()});
      }
    }
    superdex::Error status;
    DynamicArray<ResolvedSpawn> const resolved = ResolveResetState(task, {}, worldFromTask, status);
    if (!status.IsOK()) {
      return Refuse(error, status.GetDescription());
    }
    for (ResolvedSpawn const& spawn : resolved) {
      // Only an object startup DR edits takes an edit: a bot-file object takes none.
      SpawnPrefabEdit edit;
      if (randomizer->EditsObject(View(spawn.name))) {
        edit = [&](mochi::prefab::ScenePrefab& prefab, superdex::Error& editError) {
          mochi::prefab::ScenePrefab const original = prefab;
          randomizer->EditObjectPrefab(startup, View(spawn.name), prefab, editError);
          objectEdits[spawn.name.c_str()] = DiffPrefab(original, prefab);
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
      if (Actor const* const first = object.actors.front();
          first->GetType() == ActorType::Articulated) {
        for (ActorHandle const link : first->GetNestedLinkActors(status)) {
          object.links.push_back(scene->GetActor(link));
        }
        if (!status.IsOK() || object.links.empty()) {
          return Refuse(
              error,
              "task object " + object.name +
                  " is an articulated actor without links: " + status.GetDescription());
        }
      }
      if (auto const frame = config.objectFrames.find(object.name);
          frame != config.objectFrames.end()) {
        std::array<double, 3> const& t = frame->second.translation;
        object.actorFromObject.SetTranslation(
            Real3{static_cast<real>(t[0]), static_cast<real>(t[1]), static_cast<real>(t[2])});
      }
      object.resetWorld = ObjectAt(object, spawn.worldFromSpawn);
      objects.push_back(std::move(object));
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
          return Refuse(
              error, "task object " + draw.object + " has a pose class but static actors");
        }
      }
    }
    return true;
  }

  /* Binds the station randomization's features (LabConfig::station), or returns false with `error`
     set. */
  [[nodiscard]] bool BindStation(std::string& error) {
    StationSpec const& station = config.station;
    if (station.alpha.empty()) {
      return true;
    }
    for (std::size_t i = 0; i < stationBounds.size(); ++i) {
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

  /* Binds the base-pose randomization (LabConfig::basePose): its scale feature and the robots'
     mounts, or returns false with `error` set. */
  [[nodiscard]] bool BindBasePose(std::string& error) {
    BasePoseSpec const& base = config.basePose;
    if (base.radius[1] <= 0.0 && base.rotation[1] <= 0.0) {
      return true;
    }
    if (!base.scale.empty()) {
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

  /* Moves the robots' mounts by the episode's offsets, each from its own draw. */
  void MoveMounts(uint64_t seed, Error& error) {
    MOCHI_ERROR_RETURN(error);
    basePoseOffset = {};
    if (mounts.empty()) {
      return;
    }
    float scale = 1.0f;
    if (basePoseScale) {
      basePoseScale.read({&scale, 1});
    }
    BasePoseSpec const& base = config.basePose;
    for (std::size_t m = 0; m < mounts.size(); ++m) {
      uint64_t rng = Derive(seed, kBasePoseKey, static_cast<uint64_t>(m));
      auto const length = static_cast<real>(scale * Uniform(rng, base.radius[0], base.radius[1]));
      Real3 const direction = RandomDirection(rng);
      auto const angle =
          static_cast<real>(scale * Uniform(rng, base.rotation[0], base.rotation[1]));
      Real3 const axis = RandomDirection(rng);
      Real3 offset{};
      Real3 turn{};
      for (int i = 0; i < 3; ++i) {
        offset[i] = direction[i] * length;
        turn[i] = axis[i] * angle;
      }
      auto const& [robot, scenePose] = mounts[m];
      robot->SetRootTransform(
          TransformRT{
              Quaternion::FromRotationVector(turn) * scenePose.GetRotation(),
              scenePose.GetTranslation() + offset},
          error);
      if (m == 0) {
        for (int i = 0; i < 3; ++i) {
          basePoseOffset[i] = static_cast<float>(offset[i]);
          basePoseOffset[3 + i] = static_cast<float>(turn[i]);
        }
      }
    }
  }

  /* An episode's station α: uniform between its features' values, 1 without a station. */
  [[nodiscard]] float DrawStationAlpha(uint64_t seed) const {
    if (!stationBounds[0]) {
      return 1.0f;
    }
    std::array<float, 2> bounds{};
    stationBounds[0].read({&bounds[0], 1});
    stationBounds[1].read({&bounds[1], 1});
    uint64_t rng = Derive(seed, kStationKey);
    return static_cast<float>(
        Uniform(rng, std::min(bounds[0], bounds[1]), std::max(bounds[0], bounds[1])));
  }

  /* The current episode's task root: the station's (StationTaskRoot) with one, else the scene's. */
  [[nodiscard]] TransformRT EpisodeWorldFromTask() const {
    return stationBounds[0] ? StationTaskRoot(stationAlpha) : worldFromTask;
  }

  /* The task root of an episode with station α: moved 1 − α of the way to the station's pose at
     α = 0, along the line and the shortest arc. */
  [[nodiscard]] TransformRT StationTaskRoot(float alpha) const {
    real const away = 1 - static_cast<real>(alpha);
    Real3 translation = stationAtZero.GetTranslation();
    Real3 turn = stationAtZero.GetRotation().ToRotationVector();
    for (int i = 0; i < 3; ++i) {
      translation[i] *= away;
      turn[i] *= away;
    }
    return worldFromTask * TransformRT{Quaternion::FromRotationVector(turn), translation};
  }

  /* Refuses a declared global that nothing reads, which would change nothing; run once every
     reader is bound. */
  [[nodiscard]] bool CheckGlobalsRead(std::string& error) const {
    for (std::size_t g = 0; g < globalNames.size(); ++g) {
      if (!globalsRead[g]) {
        return Refuse(
            error,
            "the lab declares global '" + globalNames[g] + "', which nothing reads as \"" +
                std::string{kGlobalPrefix} + globalNames[g] + "\"");
      }
    }
    return true;
  }

  /* Checks that resets can draw the episodes' values: every pose class they name is defined. */
  [[nodiscard]] bool CheckResetDraws(std::string& error) const {
    DynamicArray<DREpisodeEntry> values;
    return SampleResetValues(EpisodeSeed(config.seed, 0), draws, config.poseClasses, values, error);
  }

  /* Checks that every criterion's references resolve, so a typo cannot silently never decide. */
  [[nodiscard]] bool CheckCriteria(std::string& error) const {
    for (CriteriaGroup const* group :
         {&task.terminationCriteria.success, &task.terminationCriteria.failure}) {
      for (TerminationCriterion const& criterion : group->criteria) {
        for (std::string const& ref : References(criterion)) {
          if (!botScene->ResolveTaskObjectPose(ref)) {
            return Refuse(
                error, "a termination criterion names '" + ref + "', which is not in the scene");
          }
        }
      }
    }
    return true;
  }

  TransformRT ObjectFromBase(TaskObject const& object) const {
    return FromFrame(WorldFromObject(object));
  }

  void ResetControllers() {
    for (RobotUnit* unit : units) {
      unit->controllers->Reset();
    }
    for (HeldBot& bot : held) {
      bot.controllers->Reset();
    }
  }

  /* What the env's feature names refer to (see FeatureScene), before any component's poses. */
  FeatureScene Features() {
    FeatureScene featureScene;
    for (RobotUnit const* unit : units) {
      AddToolFeatures(*unit, featureScene);
    }
    for (TaskObject const& object : objects) {
      featureScene.poses[object.name] = [this, &object] { return ObjectFromBase(object); };
      if (std::vector<Actor const*> bodies = ObjectBodies(object); !bodies.empty()) {
        featureScene.kineticEnergies[object.name] = [bodies = std::move(bodies)] {
          return ReadKineticEnergy({bodies.data(), bodies.size()});
        };
      }
      Actor const* const first = object.actors.front();
      Actor const* const actor = FrameActor(object);
      if ((first->GetType() == ActorType::Rigid || !object.links.empty()) && !first->IsStatic()) {
        featureScene.velocities[object.name] =
            [this, actor, point = object.actorFromObject.GetTranslation()] {
              return TwistFromBase(actor, point);
            };
      }
    }
    // The task root is the world.
    featureScene.poses.emplace(
        std::string{names::kTaskRoot}, [this] { return FromFrame(TransformRT{}); });
    for (RobotUnit const* unit : units) {
      AddLinkFeatures(*unit, featureScene);
    }
    // A task object's contact features are its first actor's (e.g. cube.contact_force.<actor>),
    // an articulated object's its links'.
    for (TaskObject const& object : objects) {
      if (object.actors.front()->GetType() == ActorType::Rigid || !object.links.empty()) {
        featureScene.objects.emplace_back(object.name, object.actors.front());
      }
      if (!object.links.empty()) {
        featureScene.objectLinks.emplace(object.actors.front(), object.links);
      }
    }
    for (HeldBot const& bot : held) {
      Actor* const heldRobot = bot.controllers->Robot();
      featureScene.heldLinks.emplace_back(bot.name + "/articulation", heldRobot);
      Error status;
      ArticulatedShapeInfo const shape = heldRobot->GetArticulatedShapeInfo(status);
      Span<ActorHandle const> const heldLinks = heldRobot->GetNestedLinkActors(status);
      for (std::size_t l = 0; status.IsOK() && l < heldLinks.size() && l < shape.linkNames.size();
           ++l) {
        featureScene.heldLinks.emplace_back(
            bot.name + "/" + std::string{std::string_view{shape.linkNames[l]}},
            scene->GetActor(heldLinks[l]));
      }
    }
    // A contact feature's actor: an articulated task object by its name, else a scene actor.
    featureScene.actor = [this](std::string_view name) -> Actor const* {
      for (TaskObject const& object : objects) {
        if (!object.links.empty() && object.name == name) {
          return object.actors.front();
        }
      }
      std::string unused;
      return FindActor(name, unused);
    };
    featureScene.action = &lastAction;
    featureScene.previousAction = &previousAction;
    featureScene.worldFromBase = [this] { return WorldFromFrame(); };
    featureScene.progress = [this] { return static_cast<double>(result.steps) / maxSteps; };
    featureScene.steps = [this] { return result.steps; };
    featureScene.gravity = [this] {
      return WorldFromFrame().TransformDirectionInverse(scene->GetGravity());
    };
    featureScene.drKeys = drKeys;
    featureScene.drValues = [this](std::string_view key) -> Span<float const> {
      auto const found = drValues.find(key);
      return found != drValues.end() ? Span<float const>{found->second.data(), found->second.size()}
                                     : Span<float const>{};
    };
    for (RobotUnit const* unit : units) {
      AddJointGroups(*unit, featureScene);
    }
    for (auto const& [role, actor] : entityActors) {
      if (featureScene.jointGroups.contains(role) ||
          !featureScene.poses
               .emplace(role, [this, a = actor] { return FromFrame(a->GetRootTransform()); })
               .second) {
        entityClash = role;
      }
    }
    featureScene.atEpisodeStart = [this](std::function<TransformRT()> pose) {
      startPoses.push_back(
          std::make_unique<StartPose>(StartPose{.pose = std::move(pose), .value = {}}));
      return std::function<TransformRT()>{
          [start = startPoses.back().get()] { return start->value; }};
    };
    featureScene.entity = [this](std::string_view role) -> Actor const* {
      for (auto const& [name, actor] : entityActors) {
        if (name == role) {
          return actor;
        }
      }
      return nullptr;
    };
    return featureScene;
  }

  /* Binds LabConfig::entities to their scene actors, before Features() makes them poses. */
  [[nodiscard]] bool BindEntities(std::string& error) {
    std::vector<std::string> roles;
    for (auto const& [role, name] : config.entities) {
      roles.push_back(role);
    }
    std::sort(roles.begin(), roles.end());
    for (std::string const& role : roles) {
      std::string problem;
      Actor const* const actor = FindActor(config.entities.at(role), problem);
      if (role.empty() || actor == nullptr) {
        return Refuse(
            error, "entities: '" + role + "': " + (role.empty() ? "a role needs a name" : problem));
      }
      entityActors.emplace_back(role, actor);
    }
    return true;
  }

  /* `unit`'s live tool pose and held input of each pose input, and a registry robot's tool center
     point on its arm controller when that takes no pose input, in its own task frame. */
  static void AddToolFeatures(RobotUnit const& unit, FeatureScene& featureScene) {
    RobotUnit const* const u = &unit;
    for (std::size_t c = 0; c < u->inputs.size(); ++c) {
      RobotControllers::Controller const& controller = u->controllers->Controllers()[c];
      if (u->inputKinds[c] != kPose) {
        continue;
      }
      int const index = static_cast<int>(c);
      featureScene.poses[u->prefix + names::FeatureOf(controller.name, names::kTcp)] = [u, index] {
        return u->BaseToFrame(u->ToolFromBase(index));
      };
      featureScene.poses[u->prefix + names::FeatureOf(controller.name, names::kTcpTarget)] =
          [u, index] {
            return u->BaseToFrame(u->FromRootToBase(
                PoseFromInput({u->inputs[index].data(), u->inputs[index].size()})));
          };
    }
    if (u->registryTcp) {
      int const arm = u->controllers->Find(kArmController);
      std::string const tcp = u->prefix + names::FeatureOf(kArmController, names::kTcp);
      std::string unused;
      if (Actor const* const link =
              arm >= 0 ? u->FindRobotLink(u->registryTcp->link, unused) : nullptr;
          link != nullptr && !featureScene.poses.contains(tcp)) {
        TransformRT const linkFromTcp{u->registryTcp->rotation, u->registryTcp->offset};
        featureScene.poses[tcp] = [u, link, linkFromTcp] {
          return u->FromFrame(link->GetRootTransform() * linkFromTcp);
        };
      }
      // Where a pose controller's tool is `arm.tcp` (measured: the model's at the measured joints),
      // the registry's TCP on the simulated links as `arm.registry_tcp`.
      if (Actor const* const link =
              arm >= 0 ? u->FindRobotLink(u->registryTcp->link, unused) : nullptr;
          link != nullptr && featureScene.poses.contains(tcp) &&
          u->inputKinds[static_cast<std::size_t>(arm)] == kPose) {
        TransformRT const linkFromTcp{u->registryTcp->rotation, u->registryTcp->offset};
        featureScene.poses[u->prefix + names::FeatureOf(kArmController, kRegistryTcp)] =
            [u, link, linkFromTcp] { return u->FromFrame(link->GetRootTransform() * linkFromTcp); };
      }
      // The registry TCP's velocity on the simulated links, as `arm.tcp`'s and
      // `arm.registry_tcp`'s, also where `arm.tcp`'s pose is a model's.
      if (Actor const* const link =
              arm >= 0 ? u->FindRobotLink(u->registryTcp->link, unused) : nullptr;
          link != nullptr) {
        auto const twist = [u, link, point = u->registryTcp->offset] {
          return u->TwistFromBase(link, point);
        };
        featureScene.velocities.emplace(tcp, twist);
        std::string const registry = u->prefix + names::FeatureOf(kArmController, kRegistryTcp);
        if (featureScene.poses.contains(registry)) {
          featureScene.velocities.emplace(registry, twist);
        }
      }
    }
  }

  /* `unit`'s links, for link poses, link sets and contact features, and the first robot's skin. */
  void AddLinkFeatures(RobotUnit const& unit, FeatureScene& featureScene) const {
    RobotUnit const* const u = &unit;
    Error status;
    ArticulatedShapeInfo const shape = u->robot->GetArticulatedShapeInfo(status);
    Span<ActorHandle const> const links = u->robot->GetNestedLinkActors(status);
    for (std::size_t l = 0; status.IsOK() && l < links.size() && l < shape.linkNames.size(); ++l) {
      Actor* const link = scene->GetActor(links[l]);
      std::string const name = u->prefix + std::string{std::string_view{shape.linkNames[l]}};
      featureScene.links.emplace_back(name, link);
      featureScene.poses.emplace(
          name, [u, link] { return u->FromFrame(link->GetRootTransform()); });
      featureScene.velocities.emplace(name, [u, link] { return u->TwistFromBase(link, {}); });
    }
    // Skin features read the first robot's skin.
    if (Bot const* const bot = botScene->GetBot(u->robotChoice.bot); status.IsOK() &&
        u == static_cast<RobotUnit const*>(this) && bot != nullptr && bot->GetBotPrefab().skin) {
      featureScene.skin = u->robot;
      featureScene.skinBones = u->FingerBones(shape, links);
      if (u->robotChoice.skinContactBones) {
        featureScene.skinBoneLinks =
            u->SkinBoneLinks(shape, links, featureScene.skinBones, featureScene.skinBoneLeaves);
      }
    }
  }

  /* `unit`'s joint groups: each controller's, and the whole robot by its bot name. */
  /* A diff_ik filter's conditioning features, `<group>.ik.*` (see IkConditioning). */
  static void AddConditioning(
      std::string const& group,
      ActionFilter const& filter,
      FeatureScene& featureScene) {
    using Part = Span<double const> IkConditioning::*;
    std::optional<IkConditioning> const now = filter.Conditioning();
    for (auto const& [suffix, part] :
         {std::pair<char const*, Part>{"sigma", &IkConditioning::sigma},
          {"null_speed", &IkConditioning::nullSpeed},
          {"self_motion", &IkConditioning::selfMotion},
          {"velocity", &IkConditioning::velocity},
          {"posture_offset", &IkConditioning::postureOffset},
          {"limit_margin", &IkConditioning::margin}}) {
      featureScene.vectors[group + ".ik." + suffix] = {
          static_cast<int>(((*now).*part).size()), [&filter, part](Span<float> out) {
            std::optional<IkConditioning> const values = filter.Conditioning();
            Span<double const> const v = (*values).*part;
            std::transform(
                v.begin(), v.end(), out.begin(), [](double x) { return static_cast<float>(x); });
          }};
    }
  }

  /* A diff_ik filter's Cartesian reference features, `<group>.filter.tcp_pose`, `.tcp_twist` and
     `.tcp_acceleration` (see TcpReference), in the frame and axes of `<group>.tcp`'s pose. */
  static void AddTcpReference(
      RobotUnit const& unit,
      std::string const& group,
      ActionFilter const& filter,
      FeatureScene& featureScene) {
    RobotUnit const* const u = &unit;
    ActionFilter const* const f = &filter;
    featureScene.vectors[group + ".filter.tcp_pose"] = {
        7, [u, f](Span<float> out) {
          std::optional<TcpReference> const reference = f->CartesianReference();
          std::array<real, 7> pose{};
          if (reference) {
            std::copy(reference->pose.begin(), reference->pose.end(), pose.begin());
          } else {
            pose[6] = 1;
          }
          TransformRT const inFrame =
              u->BaseToFrame(u->FromRootToBase(PoseFromInput({pose.data(), pose.size()})));
          WritePoseInput(inFrame, pose);
          std::copy(pose.begin(), pose.end(), out.begin());
        }};
    using Part = std::array<double, 6> TcpReference::*;
    for (auto const& [suffix, part] :
         {std::pair<char const*, Part>{".filter.tcp_twist", &TcpReference::twist},
          {".filter.tcp_acceleration", &TcpReference::acceleration}}) {
      featureScene.vectors[group + suffix] = {
          6, [u, f, part](Span<float> out) {
            std::optional<TcpReference> const reference = f->CartesianReference();
            TransformRT const frameFromRoot = u->BaseToFrame(u->FromRootToBase(TransformRT{}));
            for (int k = 0; k < 2; ++k) {
              Real3 v{0_r, 0_r, 0_r};
              for (int i = 0; reference && i < 3; ++i) {
                v[i] = static_cast<real>(((*reference).*part)[3 * k + i]);
              }
              Real3 const turned = frameFromRoot.TransformDirection(v);
              for (int i = 0; i < 3; ++i) {
                out[3 * k + i] = static_cast<float>(turned[i]);
              }
            }
          }};
    }
  }

  static void AddJointGroups(RobotUnit const& unit, FeatureScene& featureScene) {
    RobotUnit const* const u = &unit;
    std::vector<real> const initial = u->RobotPose();
    for (auto const& [name, dofs] : u->groups) {
      std::vector<real> const groupInitial = GroupJoints(initial, dofs);
      // Only a joint-position input holds its joints' targets.
      int const c = u->controllers->Find(name);
      std::string_view const kind = u->inputKinds[c];
      bool const joints = kind == kJointPositions || kind == kJointReference;
      featureScene.jointGroups[u->prefix + name] = {
          .actor = u->robot,
          .dofs = dofs,
          .targets = joints ? &u->inputs[c] : nullptr,
          .initial = groupInitial,
          .efforts = [u, c] { return u->controllers->NetEfforts(c); },
          .effortLimit = [u](int dof) { return u->controllers->EffortLimit(dof); },
          .effortClip = [u](int dof) { return u->controllers->EffortClip(dof); },
          .effortRating = [u](int dof) { return u->controllers->EffortRating(dof); }};
      // A joint arm behind diff_ik takes a pose input too, but its controller reads joints.
      if (kind == kPose && u->controllers->Controllers()[c].kind == kPose) {
        featureScene.jointGroups[u->prefix + name].poseError = [u, c] {
          std::vector<real> const& target = u->inputs[c];
          return u->controllers->PoseTrackingError(c, {target.data(), target.size()});
        };
      }
      ActionFilter const* const filter = u->actionManager.FilterOf(c);
      if (filter != nullptr) {
        featureScene.jointGroups[u->prefix + name].reference = [u, c] {
          return u->actionManager.FilteredReference(c);
        };
      }
      if (filter != nullptr && filter->Conditioning()) {
        AddConditioning(u->prefix + name, *filter, featureScene);
      }
      if (filter != nullptr && !filter->State().positions.empty()) {
        featureScene.jointGroups[u->prefix + name].filter = [filter] {
          ActionFilterState const state = filter->State();
          return std::array{state.positions, state.velocities, state.accelerations, state.stop};
        };
      }
      if (filter != nullptr && filter->CartesianReference()) {
        AddTcpReference(*u, u->prefix + name, *filter, featureScene);
      }
    }
    // The whole robot, by its bot name: every joint of it (mjlab's entity-wide joint features).
    std::string const whole = u->prefix + u->robotChoice.bot;
    if (!featureScene.jointGroups.contains(whole) && !featureScene.poses.contains(whole)) {
      std::vector<int> all(initial.size());
      std::iota(all.begin(), all.end(), 0);
      featureScene.jointGroups[whole] = {
          .actor = u->robot,
          .dofs = std::move(all),
          .targets = nullptr,
          .initial = initial,
          .efforts = {}};
    }
  }

  /* The action slice `actionSpec` drives controller `c` of `unit` with, or nothing with `error`
     set. */
  std::optional<ActionSlice>
  MakeSlice(RobotUnit const& unit, ActionSpec const& actionSpec, int c, std::string& error) const {
    RobotControllers::Controller const& controller = unit.controllers->Controllers()[c];
    std::string const& kind = unit.inputKinds[c];
    std::string const at =
        "the action slice of controller " + controller.name + " (" + kind + " input): ";
    bool const pose = kind == kPose;
    bool const joints = kind == kJointPositions || kind == kJointReference;
    bool const closure = kind == kClosure;
    if (!pose && !joints && !closure) {
      error = at + "the lab drives JointPositions, Pose and Closure inputs";
      return std::nullopt;
    }
    bool const measuredPose = pose && actionSpec.deltaFrom == names::kDeltaFromMeasured;
    std::string_view const clamp = JointTargetClampOf(actionSpec);
    // The deprecated clampToLimits, which every slice of an old resolved dump sets, stays inert
    // off joint deltas.
    bool const clamps = clamp == names::kJointTargetClampSoftLimits ||
        (clamp == names::kJointTargetClampLimits && !actionSpec.clampToLimits);
    if ((!joints && (clamps || (actionSpec.ema && !measuredPose) || actionSpec.warmupS != 0.0)) ||
        (!pose && !actionSpec.maxStep.empty()) || (closure && !actionSpec.maxLead.empty()) ||
        (pose && actionSpec.offset != names::kOffsetInitial)) {
      error = at +
          "jointTargetClamp, ema and warmupS are for joint inputs (ema also for pose deltas from "
          "measured), maxStep for pose inputs, maxLead for pose and joint inputs, offset for joint "
          "and closure inputs";
      return std::nullopt;
    }
    if (actionSpec.noiseStd != 0 && !joints && !measuredPose &&
        !(pose && actionSpec.deltaFrom == names::kDeltaFromTarget)) {
      error = at + "noiseStd is for joint inputs and pose deltas";
      return std::nullopt;
    }
    if (measuredPose && actionSpec.ema && !config.legacyParity) {
      error = at + "a pose delta's ema is for legacyParity labs only";
      return std::nullopt;
    }
    ActionSlice::Params params;
    params.pose = pose;
    // A reference input's slice writes its positions.
    params.inputWidth = pose ? 7
        : joints             ? static_cast<int>(controller.dofs.size())
                             : controller.width;
    bool const anchored = actionSpec.deltaFrom == names::kDeltaFromFilter ||
        actionSpec.deltaFrom == names::kDeltaFromStop;
    if (anchored) {
      ActionFilter const* const filter = unit.actionManager.FilterOf(c);
      if (!joints || filter == nullptr || !filter->Ruckig()) {
        error = at + "deltaFrom \"" + actionSpec.deltaFrom +
            "\" is for joint inputs with a ruckig filter on the controller";
        return std::nullopt;
      }
    }
    params.from = SliceFrom(actionSpec);
    if (actionSpec.translationOnly && !pose) {
      error = at + "translationOnly is for pose inputs";
      return std::nullopt;
    }
    params.translationOnly = actionSpec.translationOnly;
    params.square = actionSpec.actionMap == "square";
    params.clip = actionSpec.clip;
    params.ema = actionSpec.ema;
    params.noiseStd = actionSpec.noiseStd;
    params.warmupSteps = static_cast<int>(std::ceil(actionSpec.warmupS * config.controlHz - 1e-9));
    if (!actionSpec.maxStep.empty()) {
      params.maxStepTranslation = actionSpec.maxStep[0];
      params.maxStepRotation = actionSpec.maxStep[1];
    }
    std::size_t const leads = actionSpec.maxLead.size();
    if (leads != 0 &&
        (pose ? leads != 2 : leads != 1 && std::cmp_not_equal(leads, params.inputWidth))) {
      error = at +
          (pose ? std::string{"maxLead is [translation, rotation]"}
                : "maxLead takes 1 or " + std::to_string(params.inputWidth) + " values");
      return std::nullopt;
    }
    if (pose && leads != 0) {
      params.maxLeadTranslation = actionSpec.maxLead[0];
      params.maxLeadRotation = actionSpec.maxLead[1];
    }
    if (joints && leads != 0) {
      for (int i = 0; i < params.inputWidth; ++i) {
        params.maxLead.push_back(actionSpec.maxLead[leads == 1 ? 0 : i]);
      }
    }
    if (!actionSpec.frame.empty() || !actionSpec.workspace.empty() || actionSpec.maxTilt) {
      if (!pose || params.from != ActionSlice::From::Target || actionSpec.translationOnly ||
          !actionSpec.maxStep.empty() || !actionSpec.maxLead.empty()) {
        error = at +
            "frame, workspace and maxTilt are for pose deltas from the target, without "
            "translationOnly, maxStep or maxLead";
        return std::nullopt;
      }
      // The world's axes in the pose input's frame (the articulation root's, which stays put).
      params.anchored = true;
      params.inputFromFrame = actionSpec.frame == names::kWorldFrame
          ? unit.robot->GetRootTransform().GetRotation().GetConjugate()
          : Quaternion{};
      constexpr real kUnbounded = std::numeric_limits<real>::max();
      for (int i = 0; i < 3; ++i) {
        params.workspace[i] = actionSpec.workspace.empty()
            ? kUnbounded
            : actionSpec.workspace[actionSpec.workspace.size() == 1 ? 0 : i];
      }
      params.maxTilt = actionSpec.maxTilt.value_or(kUnbounded);
    }
    if (actionSpec.offset == names::kOffsetInitial) {
      // A reference input's positions; a pose input's is empty.
      std::vector<real> const& initial = unit.initialInputs[c];
      params.offset.assign(
          initial.begin(),
          initial.begin() + std::min<std::ptrdiff_t>(std::ssize(initial), params.inputWidth));
    } else if (actionSpec.offset == names::kOffsetMidRange) {
      if (!joints) {
        error = at + "offset \"mid_range\" is for joint inputs";
        return std::nullopt;
      }
      std::vector<Real2> limits(unit.robot->GetNumDofs());
      unit.robot->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
      params.offset.clear();
      params.offset.reserve(controller.dofs.size());
      for (int const d : controller.dofs) {
        if (!std::isfinite(limits[d][0]) || !std::isfinite(limits[d][1])) {
          error = at + "offset \"mid_range\" needs finite joint limits, which " +
              JointOfDof(*unit.robot, static_cast<std::size_t>(d)) + " lacks";
          return std::nullopt;
        }
        params.offset.push_back(0.5_r * (limits[d][0] + limits[d][1]));
      }
    } else {
      params.offset.assign(params.inputWidth, 0_r);
    }
    if (closure) {
      params.lower.assign(controller.width, 0_r);
      params.upper.assign(controller.width, 1_r);
    }
    if (!actionSpec.closureMode.empty()) {
      if (!closure) {
        error = at + "closureMode is for closure inputs";
        return std::nullopt;
      }
      params.closureMode = actionSpec.closureMode == names::kClosureBinary
          ? ActionSlice::ClosureMode::Binary
          : ActionSlice::ClosureMode::Signed;
      params.closureCenter = actionSpec.closureCenter.value_or(params.closureCenter);
    }
    if (!actionSpec.gainCommand.empty()) {
      if (!joints) {
        error = at + "gainCommand is for joint inputs";
        return std::nullopt;
      }
      // The command's errors at the decision: the observation's. CheckGainCommands checks the
      // outputs once the components, bound after the actions, are.
      params.gain = [this,
                     command = actionSpec.gainCommand,
                     min = actionSpec.gainMin,
                     position = actionSpec.gainPositionRamp,
                     rotation = actionSpec.gainRotationRampDeg] {
        Outputs const& outputs = components->Values();
        auto const ramp = [min](double e, double lo, double hi) {
          return min + (1.0 - min) * std::clamp((e - lo) / (hi - lo), 0.0, 1.0);
        };
        double const ep = outputs.Read(outputs.Find(command + ".error"))[0];
        double const er =
            outputs.Read(outputs.Find(command + ".rotation_error"))[0] * 180.0 / std::numbers::pi;
        return std::max(ramp(ep, position[0], position[1]), ramp(er, rotation[0], rotation[1]));
      };
    }
    if (joints && clamp != names::kJointTargetClampNone) {
      std::vector<Real2> limits(unit.robot->GetNumDofs());
      unit.robot->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
      real const factor = static_cast<real>(unit.robotChoice.softLimitFactor);
      for (int const d : controller.dofs) {
        if (clamp == names::kJointTargetClampSoftLimits) {
          real const center = 0.5_r * (limits[d][0] + limits[d][1]);
          real const half = factor * 0.5_r * (limits[d][1] - limits[d][0]);
          params.lower.push_back(center - half);
          params.upper.push_back(center + half);
        } else {
          params.lower.push_back(limits[d][0]);
          params.upper.push_back(limits[d][1]);
        }
      }
    }
    if (actionSpec.targetConstraints &&
        (!joints || unit.targetConstraints.empty() ||
         !TargetFloors(unit, controller, params.floors, error))) {
      if (error.empty()) {
        error =
            "targetConstraints is for the joint inputs of a registry hand with target couplings";
      }
      error = at + error;
      return std::nullopt;
    }
    auto const width = static_cast<std::size_t>(ActionSlice::Width(params));
    if (actionSpec.scale.size() != 1 && actionSpec.scale.size() != width) {
      error = at + "needs 1 or " + std::to_string(width) + " scales";
      return std::nullopt;
    }
    params.scale = actionSpec.scale.size() == 1 ? std::vector<real>(width, actionSpec.scale[0])
                                                : actionSpec.scale;
    return ActionSlice{std::move(params)};
  }

  /* `unit`'s hand target couplings as floors on `controller`'s joint input values; false with
     `error` set when the controller does not drive both joints of each. */
  static bool TargetFloors(
      RobotUnit const& unit,
      RobotControllers::Controller const& controller,
      std::vector<ActionSlice::Params::Floor>& floors,
      std::string& error) {
    Error status;
    ArticulatedShapeInfo const shape = unit.robot->GetArticulatedShapeInfo(status);
    if (!status.IsOK()) {
      error = std::string{"the robot's joints cannot be read: "} + status.GetDescription();
      return false;
    }
    auto const valueOf = [&](std::string const& joint) {
      for (std::size_t j = 0; j < shape.dofInfo.size(); ++j) {
        if (std::string_view{shape.jointNames[j]} == joint) {
          auto const found =
              std::find(controller.dofs.begin(), controller.dofs.end(), shape.dofInfo[j].offset);
          return found == controller.dofs.end() ? -1
                                                : static_cast<int>(found - controller.dofs.begin());
        }
      }
      return -1;
    };
    for (JointTargetFloor const& coupling : unit.targetConstraints) {
      int const joint = valueOf(coupling.joint);
      int const reference = valueOf(coupling.reference);
      if (joint < 0 || reference < 0) {
        error = "targetConstraints couples " + coupling.joint + " and " + coupling.reference +
            ", which controller " + controller.name + " does not both drive";
        return false;
      }
      floors.push_back(
          {.joint = joint,
           .reference = reference,
           .slope = static_cast<real>(coupling.slope),
           .offset = static_cast<real>(coupling.offset)});
    }
    return true;
  }

  /* Whether `controller` takes velocity and effort targets: an actuator part with the reference
     input whose actuators are all pd or ideal_pd. */
  static bool TakesJointCommands(RobotControllers::Controller const& controller) {
    auto const* const part = dynamic_cast<LabJointActuators const*>(controller.controller);
    if (part == nullptr || controller.kind != kJointReference) {
      return false;
    }
    return std::all_of(
        part->Actuators().begin(),
        part->Actuators().end(),
        [](std::unique_ptr<robotics::JointActuator> const& actuator) {
          return actuator->GetType() == robotics::JointActuatorType::Pd ||
              actuator->GetType() == robotics::JointActuatorType::IdealPd;
        });
  }

  /* The filter `spec` shapes its controller's input with, added to the action manager; false with
     `error` set. A diff_ik filter gives its arm a Pose input; a filtered JSC_V3 streams the
     filter's reference. */
  bool AddFilter(
      ActionFilterSpec const& filterSpec,
      ObjectPoses const& objectPoses,
      std::string& error) {
    int const c = controllers->Find(filterSpec.controller);
    if (c < 0) {
      error = "an action filter shapes controller '" + filterSpec.controller +
          "', which the robot lacks";
      return false;
    }
    RobotControllers::Controller const& controller = controllers->Controllers()[c];
    if (controller.type == kJscV3Type && !(armStreams && filterSpec.controller == kArmController)) {
      error =
          "an action filter streams into a JSC_V3 only on a registry robot's arm (\"arm\": "
          "\"jsc_v3\"), which the env then runs in setpoint mode";
      return false;
    }
    std::unique_ptr<ActionFilter> filter = filterSpec.kind == "diff_ik"
        ? DiffIkFilter(filterSpec, c, error)
        : filterSpec.kind == "joint_qp"
        ? JointQpFilter(filterSpec, c, filterMargins[c], objectPoses, error)
        : RuckigFilter(filterSpec, c, error);
    if (!filter) {
      return false;
    }
    int const dofs = static_cast<int>(controller.dofs.size());
    actionManager.AddFilter(
        c, filterSpec.kind == "diff_ik" ? 7 : dofs, dofs, controller.width, std::move(filter));
    std::vector<Real2> limits(robot->GetNumDofs());
    robot->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
    std::vector<std::array<double, 2>> positionLimits;
    for (int const dof : controller.dofs) {
      Real2 const& limit = limits[static_cast<std::size_t>(dof)];
      positionLimits.push_back({static_cast<double>(limit[0]), static_cast<double>(limit[1])});
    }
    actionManager.SetPositionLimits(c, controller.dofs, std::move(positionLimits));
    if (!filterSpec.seedCommand.empty()) {
      filterSeeds.emplace_back(c, filterSpec.seedCommand + ".reset_seed");
    }
    return true;
  }

  /* A Ruckig filter on controller `c`, or null with `error` set. */
  std::unique_ptr<ActionFilter>
  RuckigFilter(ActionFilterSpec const& filterSpec, int c, std::string& error) const {
    RobotControllers::Controller const& controller = controllers->Controllers()[c];
    control::JointTrajectoryFilterConfig limits;
    if (!FilterLimits(filterSpec, controller, limits, error)) {
      return nullptr;
    }
    if ((controller.kind != kJointPositions && controller.kind != kJointReference) ||
        (controller.type != kActuatorPartType && controller.type != kJointPdType &&
         controller.type != kJscV3Type)) {
      error =
          "a ruckig filter shapes the joint positions of a LAB_JOINT_PD, a JSC_V3 or an "
          "actuator part, not " +
          controller.name + ", a " + controller.type + " with a " + controller.kind + " input";
      return nullptr;
    }
    std::unique_ptr<control::JointTrajectoryFilter> filter =
        control::JointTrajectoryFilter::Create(limits);
    if (!filter) {
      error = "the action filter on " + controller.name + " needs finite, positive limits";
      return nullptr;
    }
    return MakeRuckigFilter(std::move(filter), controller.dofs);
  }

  /* A ruckig or joint_qp filter's limits on `controller` into `limits`: its own, else the arm
     spec's; false with `error` set. */
  bool FilterLimits(
      ActionFilterSpec const& filterSpec,
      RobotControllers::Controller const& controller,
      control::JointTrajectoryFilterConfig& limits,
      std::string& error) const {
    std::size_t const width = controller.dofs.size();
    bool const defaulted = filterSpec.maxVelocity.empty() && filterSpec.maxAcceleration.empty() &&
        filterSpec.maxJerk.empty();
    if (defaulted && !(filterSpec.controller == kArmController && armJointFilter)) {
      error = "the " + filterSpec.kind + " filter on " + controller.name +
          " needs limits; only a registry robot's arm defaults to its spec's";
      return false;
    }
    if (defaulted) {
      limits = *armJointFilter;
    }
    using Limit = std::pair<std::vector<real> const*, Eigen::VectorXd*>;
    for (auto [values, out] : defaulted
             ? std::vector<Limit>{}
             : std::vector<Limit>{
                   {&filterSpec.maxVelocity, &limits.maxVelocity},
                   {&filterSpec.maxAcceleration, &limits.maxAcceleration},
                   {&filterSpec.maxJerk, &limits.maxJerk}}) {
      if (values->size() != 1 && values->size() != width) {
        error = "the action filter on " + controller.name + " needs 1 or " + std::to_string(width) +
            " values per limit";
        return false;
      }
      out->resize(static_cast<Eigen::Index>(width));
      for (std::size_t i = 0; i < width; ++i) {
        (*out)[static_cast<Eigen::Index>(i)] = (*values)[values->size() == 1 ? 0 : i];
      }
    }
    return true;
  }

  /* The joint_qp filter on the arm, controller `c`, or null with `error` set: control::JointQp on
     the arm's nominal model (see CreateArmJointQp), solved every physics step, with the filter's
     limits (FilterLimits), its position margins or the arm's JSC_V3 QP's (into `margins`, one per
     joint), effort rows at the spec's effort limits times its effort_limit_scale, and collision
     rows from its collisionGeometry, whose "world" is the arm's base, each pair kept
     kSafetyDistance apart, and its collisionObjects' bodies placed at each reset by their objects
     of `objectPoses`; with faultOnPredictedOverlap, a solve that predicts an overlap faults it
     and holds the arm (MakeJointQpFilter); with obstacleInfeasible "brake", rows that never relax
     and brake steps that play back the certified tail (control::JointQpCollisionInfeasible),
     obstacleMaxBrakes of them in a row faulting it; with obstacleInfeasible "fault", rows that
     never relax and an infeasible solve where relax mode would relax or brake a pair
     (control::JointQpCollisionInfeasible::Fault); with solveFailure "fault", a failed solve faults
     it and holds the arm at once, without braking (control::JointQpSolveFailure); with
     effortInfeasible "fault", effort rows that never drop (control::JointQpEffortInfeasible); with
     startInsideSafety "fault", an infeasible first solve after a reset that finds a pair inside the
     safety distance (control::JointQpStartInsideSafety). */
  std::unique_ptr<ActionFilter> JointQpFilter(
      ActionFilterSpec const& filterSpec,
      int c,
      std::vector<double>& margins,
      ObjectPoses const& objectPoses,
      std::string& error) const {
    RobotControllers::Controller const& controller = controllers->Controllers()[c];
    lab::ArmJointQp const& arm = armJointQp;
    auto const width = static_cast<Eigen::Index>(controller.dofs.size());
    if ((controller.kind != kJointPositions && controller.kind != kJointReference) ||
        (controller.type != kActuatorPartType && controller.type != kJscV3Type) ||
        arm.model == nullptr || arm.model->ControlledCount() != width) {
      error =
          "joint_qp drives a registry robot's arm, an actuator part or a JSC_V3 (\"arm\": "
          "\"idc_jsc\", \"actuator\" or \"jsc_v3\")";
      return nullptr;
    }
    control::JointTrajectoryFilterConfig limits;
    if (!FilterLimits(filterSpec, controller, limits, error)) {
      return nullptr;
    }
    control::JointQpConfig qpConfig;
    qpConfig.solveRate = static_cast<double>(physicsHz);
    qpConfig.maxVelocity = limits.maxVelocity;
    qpConfig.maxAcceleration = limits.maxAcceleration;
    qpConfig.maxJerk = limits.maxJerk;
    auto const* jsc = std::get_if<control::JointSpaceControllerConfig>(&arm.spec.controller);
    if (filterSpec.positionMargin.empty() && (jsc == nullptr || !jsc->qp)) {
      error = "joint_qp needs a positionMargin, or a JSC_V3 QP on the arm to take its margin";
      return nullptr;
    }
    if (filterSpec.positionMargin.empty()) {
      qpConfig.positionMargin = jsc->qp->positionMargin;
    } else if (
        filterSpec.positionMargin.size() == 1 || std::ssize(filterSpec.positionMargin) == width) {
      qpConfig.positionMargin.resize(width);
      for (Eigen::Index i = 0; i < width; ++i) {
        qpConfig.positionMargin[i] = filterSpec.positionMargin[static_cast<std::size_t>(
            filterSpec.positionMargin.size() == 1 ? 0 : i)];
      }
    } else {
      error = "joint_qp's positionMargin needs 1 or " + std::to_string(width) + " values";
      return nullptr;
    }
    double const scale = std::visit(
        [](auto const& value) { return value.base.effortLimitScale; }, arm.spec.controller);
    Eigen::VectorXd const bound = scale * arm.spec.limits.effort;
    qpConfig.effort.lower = -bound;
    qpConfig.effort.upper = bound;
    if (!filterSpec.effortInfeasible.empty() && bound.size() == 0) {
      error =
          "joint_qp's effortInfeasible needs effort rows, and the arm spec has no effort limits";
      return nullptr;
    }
    qpConfig.effortInfeasible = filterSpec.effortInfeasible == "fault"
        ? control::JointQpEffortInfeasible::Fault
        : control::JointQpEffortInfeasible::Drop;
    if (!filterSpec.collisionGeometry.empty()) {
      std::ifstream file{filterSpec.collisionGeometry};
      if (!file) {
        error = filterSpec.collisionGeometry + ": joint_qp cannot open its collision geometry";
        return nullptr;
      }
      std::stringstream text;
      text << file.rdbuf();
      std::string geometryError;
      std::optional<control::CollisionGeometry> geometry =
          control::ParseCollisionGeometry(text.str(), geometryError);
      if (!geometry) {
        error = filterSpec.collisionGeometry + ": " + geometryError;
        return nullptr;
      }
      if (!arm.rootFromBase.isApprox(pinocchio::SE3::Identity(), 1e-9)) {
        error =
            "joint_qp's collision geometry puts \"world\" at the arm's base, which must be "
            "its model's root";
        return nullptr;
      }
      control::DiffIkCollisionConfig& collision = qpConfig.collision;
      collision.mode = control::DiffIkCollisionMode::Damper;
      collision.safetyDistance = kSafetyDistance;
      collision.influenceDistance = kSafetyDistance + 0.1;
      collision.maxActivePairs = static_cast<int>(geometry->pairs.size());
      collision.geometry = *std::move(geometry);
      qpConfig.collisionRelaxation = filterSpec.collisionRelaxation == "minimum_violation"
          ? control::JointQpCollisionRelaxation::MinimumViolation
          : control::JointQpCollisionRelaxation::BrakeEveryJoint;
      if (filterSpec.obstacleInfeasible == "brake") {
        qpConfig.collisionInfeasible = control::JointQpCollisionInfeasible::Brake;
        // The lab requires both keys with "brake" (CheckActionFilters).
        qpConfig.maxConsecutiveBrakes = filterSpec.obstacleMaxBrakes.value_or(0);
        qpConfig.tailFloorSlack = filterSpec.obstacleFloorSlackM.value_or(0.0);
      } else if (filterSpec.obstacleInfeasible == "fault") {
        qpConfig.collisionInfeasible = control::JointQpCollisionInfeasible::Fault;
      }
      qpConfig.startInsideSafety = filterSpec.startInsideSafety == "fault"
          ? control::JointQpStartInsideSafety::Fault
          : control::JointQpStartInsideSafety::HoldGap;
    }
    if (filterSpec.collisionRelaxation == "brake") {
      MOCHI_LOG_WARNING_ONCE(
          R"(TaskEnv: joint_qp collisionRelaxation "brake" is renamed "brake_every_joint", the same BrakeEveryJoint)");
    }
    qpConfig.solveFailure = filterSpec.solveFailure == "fault"
        ? control::JointQpSolveFailure::Fault
        : control::JointQpSolveFailure::BrakeAndFault;
    std::string qpError;
    std::unique_ptr<control::JointQp> qp = control::JointQp::Create(arm.model, qpConfig, qpError);
    if (!qp) {
      error = "joint_qp on " + controller.name + ": " + qpError;
      return nullptr;
    }
    std::vector<JointQpBody> bodies;
    for (auto const& entry : filterSpec.collisionObjects) {
      std::string const& bodyName = entry.first;
      std::string const& objectName = entry.second;
      std::optional<int32_t> const body = qp->FindCollisionBody(bodyName);
      if (!body) {
        error = "joint_qp's collisionObjects names body '" + bodyName +
            "', which is no body on \"world\" of its collision geometry";
        return nullptr;
      }
      auto const object = std::find_if(objectPoses.begin(), objectPoses.end(), [&](auto const& o) {
        return o.first == objectName;
      });
      if (object == objectPoses.end()) {
        error = "joint_qp's collisionObjects names object '" + objectName +
            "', which is no task object";
        return nullptr;
      }
      bodies.push_back(
          JointQpBody{.body = *body, .pose = [base = baseLink, world = object->second] {
                        return PinocchioPose(RelativePose(base->GetRootTransform(), world()));
                      }});
    }
    margins.assign(
        qpConfig.positionMargin.data(),
        qpConfig.positionMargin.data() + qpConfig.positionMargin.size());
    return MakeJointQpFilter(
        std::move(qp), controller.dofs, std::move(bodies), filterSpec.faultOnPredictedOverlap);
  }

  /* The diff_ik filter on the arm `c`, whose input becomes the TCP pose, or null with `error`
     set. */
  std::unique_ptr<ActionFilter>
  DiffIkFilter(ActionFilterSpec const& filterSpec, int c, std::string& error) {
    RobotControllers::Controller const& controller = controllers->Controllers()[c];
    std::string unused;
    Actor const* const tcpLink = registryTcp ? FindRobotLink(registryTcp->link, unused) : nullptr;
    bool const mjlab = filterSpec.solver == names::kDiffIkMjlabSolver;
    if ((controller.type != kActuatorPartType && controller.type != kJscV3Type) ||
        (!mjlab && !armIk.ik) || tcpLink == nullptr) {
      error =
          "diff_ik drives a registry robot's arm, an actuator part or a JSC_V3 (\"arm\": "
          "\"actuator\" or \"jsc_v3\")";
      return nullptr;
    }
    if (mjlab) {
      ikArm = c;
      ikTcpLink = tcpLink;
      inputKinds[c] = std::string{kPose};
      inputs[c] = {0, 0, 0, 0, 0, 0, 1};
      return MjlabDiffIk(filterSpec, controller.dofs);
    }
    double const solveRate = armIk.ik->Config().ik.solveRate;
    double const solves = static_cast<double>(physicsHz) / solveRate;
    if (!(solves >= 1.0) || std::abs(solves - std::round(solves)) > 1e-9) {
      error = "diff_ik solves at " + std::to_string(solveRate) +
          " Hz, which the physics rate must be a multiple of";
      return nullptr;
    }
    ikArm = c;
    ikTcpLink = tcpLink;
    inputKinds[c] = std::string{kPose};
    inputs[c] = {0, 0, 0, 0, 0, 0, 1};
    // The input is in the articulation root frame, the IK's goal in its model's root frame.
    TransformRT const baseFromRoot =
        RelativePose(baseLink->GetRootTransform(), robot->GetRootTransform());
    Real3 const p = baseFromRoot.GetTranslation();
    Real4 const q = baseFromRoot.GetRotation().ToReal4();
    pinocchio::SE3 const baseFromRootSe3{
        Eigen::Quaterniond{q[3], q[0], q[1], q[2]}.normalized().toRotationMatrix(),
        Eigen::Vector3d{p[0], p[1], p[2]}};
    diffIk = armIk.ik.get();
    return MakeDiffIkFilter(
        std::move(armIk.ik),
        armIk.rootFromBase * baseFromRootSe3,
        controller.dofs,
        armIk.model,
        armIk.tcpFrame);
  }

  /* The mjlab diff_ik filter on the joints `dofs`: the TCP's position and its position Jacobian
     in the articulation root frame (the pose input's) from the live robot, and the joints' soft
     limits. */
  std::unique_ptr<ActionFilter> MjlabDiffIk(
      ActionFilterSpec const& filterSpec,
      std::vector<int> dofs) {
    std::vector<Real2> limits(robot->GetNumDofs());
    robot->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
    std::vector<double> lower;
    std::vector<double> upper;
    double const factor = robotChoice.softLimitFactor;
    for (int const dof : dofs) {
      double const middle = 0.5 * (limits[dof][0] + limits[dof][1]);
      double const half = 0.5 * factor * (limits[dof][1] - limits[dof][0]);
      lower.push_back(middle - half);
      upper.push_back(middle + half);
    }
    TcpKinematics kinematics = [this, dofs](Eigen::Vector3d& tcp, Eigen::Matrix3Xd& jacobian) {
      TransformRT const worldFromRoot = robot->GetRootTransform();
      TransformRT const worldFromLink = ikTcpLink->GetRootTransform();
      TransformRT const worldFromTcp =
          worldFromLink * TransformRT{registryTcp->rotation, registryTcp->offset};
      Real3 const tcpWorld = worldFromTcp.GetTranslation();
      Real3 const linkWorld = worldFromLink.GetTranslation();
      Real3 const tcpRoot = RelativePose(worldFromRoot, worldFromTcp).GetTranslation();
      tcp = {tcpRoot[0], tcpRoot[1], tcpRoot[2]};
      // Rows: linear velocity of the link's center of mass, then angular velocity, in world axes.
      Span<real const> const j = ikTcpLink->GetArticulatedJacobian(ErrorAssert{});
      std::size_t const width = j.size() / 6;
      Real3 const lever{
          tcpWorld[0] - linkWorld[0], tcpWorld[1] - linkWorld[1], tcpWorld[2] - linkWorld[2]};
      for (std::size_t k = 0; k < dofs.size(); ++k) {
        auto const at = [&](int row) { return j[row * width + dofs[k]]; };
        Real3 const w{at(3), at(4), at(5)};
        Real3 const world{
            at(0) + w[1] * lever[2] - w[2] * lever[1],
            at(1) + w[2] * lever[0] - w[0] * lever[2],
            at(2) + w[0] * lever[1] - w[1] * lever[0]};
        Real3 const root = worldFromRoot.TransformDirectionInverse(world);
        jacobian.col(static_cast<Eigen::Index>(k)) = Eigen::Vector3d{root[0], root[1], root[2]};
      }
    };
    return MakeMjlabDiffIkFilter(
        std::move(kinematics),
        std::move(dofs),
        std::move(lower),
        std::move(upper),
        filterSpec.damping,
        filterSpec.maxDq,
        filterSpec.jointLimitWeight);
  }

  /* Steps each robot's controllers toward their inputs, with the joints' velocity and effort
     targets, and applies their efforts for the next physics step. */
  void ApplyControl(Error& error) {
    if (sharedIk) {
      StepSharedIk(error);
      MOCHI_ERROR_RETURN(error);
    } else {
      for (RobotUnit* unit : units) {
        unit->StepControl(physicsDt, error);
        MOCHI_ERROR_RETURN(error);
      }
    }
    if (deskLoadLink != nullptr) {
      CarryDeskLoad(error);
    }
  }

  /* Under a shared IK: every unit's controller inputs first, then the shared IK's solve on the
     arms' pose inputs, which sets their efforts, then each unit's controllers step on its inputs.
   */
  void StepSharedIk(Error& error) {
    stepInputs.clear();
    std::vector<Span<real const>> poses;
    for (RobotUnit* unit : units) {
      Span<std::vector<real> const> const in = unit->ControlInputs(physicsDt);
      std::vector<real> const& pose =
          in[static_cast<std::size_t>(unit->controllers->Find(kArmController))];
      stepInputs.push_back(in);
      poses.emplace_back(pose.data(), pose.size());
    }
    sharedIk->Step({poses.data(), poses.size()}, error);
    MOCHI_ERROR_RETURN(error);
    for (std::size_t u = 0; u < units.size(); ++u) {
      units[u]->controllers->Step(stepInputs[u], physicsDt, error);
      MOCHI_ERROR_RETURN(error);
    }
    for (HeldBot& bot : held) {
      bot.controllers->Step({bot.inputs.data(), bot.inputs.size()}, physicsDt, error);
      MOCHI_ERROR_RETURN(error);
    }
  }

  /* Builds the shared IK (LabConfig::sharedIk) over every unit's arm, a LAB_SHARED_IK_ARM: the
     units' bots of `scenePrefab` exported as one URDF rooted at the world, each unit's slot naming
     its bot's links and joints; each arm's joints controlled, its robot's other movable joints
     passive, and one IK task per arm on its registry TCP. False with `error` set. */
  bool BindSharedIk(BotScenePrefab const& scenePrefab, std::string& error) {
    BotScenePrefab model = scenePrefab;
    model.bots.clear();
    model.slots.clear();
    for (RobotUnit const* unit : units) {
      auto const* const entry =
          std::find_if(scenePrefab.bots.begin(), scenePrefab.bots.end(), [unit](BotEntry const& e) {
            return View(e.name) == unit->robotChoice.bot;
          });
      if (entry == scenePrefab.bots.end() || !unit->registryTcp) {
        return Refuse(error, "sharedIk: slot " + unit->slot + " needs a registry robot");
      }
      model.bots.push_back(*entry);
      SlotEntry slot;
      slot.name = DynamicString{unit->slot.c_str()};
      slot.controlledBots.push_back(entry->name);
      model.slots.push_back(std::move(slot));
    }
    std::string modelPath;
    if (!SharedIkModel(
            model,
            std::filesystem::path{config.botScene}.parent_path().string(),
            modelPath,
            error)) {
      return false;
    }
    std::ifstream file{modelPath};
    std::string const urdf{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    robotics::JointSpaceIkControllerParams params;
    params.modelPath = DynamicString{modelPath.c_str()};
    params.specPath = DynamicString{config.sharedIk.spec.c_str()};
    params.specOverrides = DynamicString{
        IkTargetFilterOverrides(config.sharedIk.specOverrides, config.sharedIk.targetFilter)
            .c_str()};
    params.gravityCompensation = DynamicString{config.sharedIk.gravityCompensation.c_str()};
    params.worldGravity = scene->GetGravity();
    params.controlDt = static_cast<real>(physicsDt);
    params.faultPolicy = DynamicString{"hold_position"};
    std::vector<SharedArmIkArm> arms;
    for (RobotUnit* unit : units) {
      std::string const prefix = unit->slot + "_real_";
      int const c = unit->controllers->Find(kArmController);
      auto* const arm = c < 0
          ? nullptr
          : dynamic_cast<LabSharedIkArm*>(unit->controllers->Controllers()[c].controller);
      if (arm == nullptr) {
        return Refuse(error, "sharedIk: slot " + unit->slot + "'s arm is not shared_ik");
      }
      std::string unused;
      SharedArmIkArm bound{
          .controller = arm,
          .robot = unit->robot,
          .tcpLink = unit->FindRobotLink(unit->registryTcp->link, unused),
          .linkFromTcp = TransformRT{unit->registryTcp->rotation, unit->registryTcp->offset},
          .controllers = unit->controllers.get()};
      Error status;
      ArticulatedShapeInfo const shape = unit->robot->GetArticulatedShapeInfo(status);
      if (!status.IsOK()) {
        return Refuse(error, std::string{"sharedIk: "} + status.GetDescription());
      }
      Span<int const> const armDofs = arm->GetControlledDofs();
      for (std::size_t j = 0; j < shape.dofInfo.size(); ++j) {
        ArticulatedDofInfo const& info = shape.dofInfo[j];
        if (info.GetSize() == 0) {
          continue;
        }
        std::string const name = prefix + std::string{View(shape.jointNames[j])};
        bool const controlled =
            std::find(armDofs.begin(), armDofs.end(), info.offset) != armDofs.end();
        bool const inModel = urdf.find("<joint name=\"" + name + "\"") != std::string::npos;
        if (info.GetSize() != 1 || (controlled && !inModel)) {
          return Refuse(
              error, "sharedIk: joint " + name + " is not a one-DOF joint of the shared model");
        }
        if (controlled) {
          bound.controlledDofs.push_back(info.offset);
          params.controlledJoints.push_back(DynamicString{name.c_str()});
        } else if (inModel) {
          bound.passiveDofs.push_back(info.offset);
          params.passiveJoints.push_back(DynamicString{name.c_str()});
        }
      }
      params.taskFrames.push_back(DynamicString{(prefix + unit->registryTcp->link).c_str()});
      arms.push_back(std::move(bound));
    }
    sharedIk = SharedArmIk::Create(params, std::move(arms), error);
    return sharedIk != nullptr;
  }

  /* Binds LabConfig::deskLoad to the arm's tool link of the env's robot, whose roles `roles` are;
     false with `error` set. */
  bool BindDeskLoad(RobotRoles const& roles, std::string& error) {
    deskLoadLink = FindRobotLink(roles.toolLink, error);
    Real3 const g = scene->GetGravity();
    auto const mass = static_cast<real>(config.deskLoad.mass);
    std::array<double, 3> const& center = config.deskLoad.center;
    deskLoadForce = Real3{-mass * g[0], -mass * g[1], -mass * g[2]};
    deskLoadPoint = Real3{
        static_cast<real>(center[0]), static_cast<real>(center[1]), static_cast<real>(center[2])};
    deskLoadDofs.resize(static_cast<std::size_t>(robot->GetNumDofs()));
    std::iota(deskLoadDofs.begin(), deskLoadDofs.end(), 0);
    deskLoadEfforts.resize(deskLoadDofs.size());
    return deskLoadLink != nullptr;
  }

  /* Adds LabConfig::deskLoad's joint torques to the efforts the controllers set anew for the next
     physics step (RobotControllers::Step sets every DOF's). */
  void CarryDeskLoad(Error& error) {
    Real3 const point = deskLoadLink->GetRootTransform().TransformPoint(deskLoadPoint);
    Real3 const com = deskLoadLink->GetCenterOfMassTransform(error).GetTranslation();
    Span<real const> const jacobian = deskLoadLink->GetArticulatedJacobian(error);
    Span<real> const efforts{deskLoadEfforts.data(), deskLoadEfforts.size()};
    robot->GetExternalForces(efforts, error);
    MOCHI_ERROR_RETURN(error);
    AddPointForceTorques(jacobian, com, point, deskLoadForce, efforts);
    robot->SetExternalForcesOnDofs(
        {deskLoadDofs.data(), deskLoadDofs.size()}, {efforts.data(), efforts.size()}, error);
  }

  /* Restarts the robots' tracked limits (see RobotControllers::TrackLimits) from their state now.
   */
  void ClearLimits(Error& error) {
    for (RobotUnit* unit : units) {
      unit->controllers->ClearLimits(error);
    }
  }

  [[nodiscard]] bool TargetsAreFinite() const {
    return std::all_of(
        units.begin(), units.end(), [](RobotUnit const* u) { return u->TargetsAreFinite(); });
  }

  /* The first robot target that is not finite, as text (see RobotUnit::NonFiniteTarget). */
  [[nodiscard]] std::string NonFiniteTarget() const {
    for (RobotUnit const* unit : units) {
      if (std::string text = unit->NonFiniteTarget(); !text.empty()) {
        return text;
      }
    }
    return {};
  }

  /* Sets each robot's controllers' inputs to their initial inputs (see RobotUnit). */
  void SetInitialInputs() {
    for (RobotUnit* unit : units) {
      unit->SetInitialInputs();
    }
    // A held bot holds where the reset or restore left it.
    for (HeldBot& bot : held) {
      for (std::size_t c = 0; c < bot.inputs.size(); ++c) {
        bot.controllers->CurrentInput(static_cast<int>(c), bot.inputs[c], ErrorAssert{});
      }
    }
  }

  void ResetActions() {
    for (RobotUnit* unit : units) {
      SeedFilters(*unit);
      unit->ResetActions();
    }
  }

  /* Hands `unit`'s seeded diff_ik filters their seedCommand's "reset_seed" for the next reset, its
     TCP reference moved from the base link's frame into the articulation root's (the input's). */
  void SeedFilters(RobotUnit& unit) const {
    if (components == nullptr) {
      return;
    }
    Outputs const& outputs = components->Values();
    for (auto const& [controller, name] : unit.filterSeeds) {
      int const slot = outputs.Find(name);
      Span<float const> const base = slot < 0 ? Span<float const>{} : outputs.Read(slot);
      std::size_t const n = unit.controllers->Controllers()[controller].dofs.size();
      if (base.size() != n + 19 || unit.baseIsRoot) {
        unit.actionManager.SetResetSeed(controller, base);
        continue;
      }
      std::vector<float> seed(base.begin(), base.end());
      TransformRT const rootFromBase =
          RelativePose(unit.robot->GetRootTransform(), unit.baseLink->GetRootTransform());
      std::array<real, 7> pose{};
      std::copy(base.begin() + n, base.begin() + n + 7, pose.begin());
      std::array<real, 7> input{};
      WritePoseInput(rootFromBase * PoseFromInput({pose.data(), pose.size()}), {input.data(), 7});
      std::copy(input.begin(), input.end(), seed.begin() + n);
      for (std::size_t v = n + 7; v + 3 <= seed.size(); v += 3) {
        Real3 const turned =
            rootFromBase.TransformDirection(Real3{base[v], base[v + 1], base[v + 2]});
        for (std::size_t i = 0; i < 3; ++i) {
          seed[v + i] = static_cast<float>(turned[static_cast<int>(i)]);
        }
      }
      unit.actionManager.SetResetSeed(controller, {seed.data(), seed.size()});
    }
  }

  /* One robot per slot the lab chooses, in the bot scene's slot order; the first is the env
     itself. In a lab of several slots each robot's names start with "<slot>.", and the lab may not
     filter actions, randomize fields by event, redraw resets or turn a robot's task frame; its DR
     names bots and task objects, not roles (see WriteRoleTargets). */
  bool SetUpUnits(BotScenePrefab const& scenePrefab, std::string& error) {
    units.clear();
    slotUnits.clear();
    bool const several = config.slots.size() > 1;
    for (SlotEntry const& entry : scenePrefab.slots) {
      auto const choice = config.slots.find(std::string{View(entry.name)});
      if (choice == config.slots.end()) {
        continue;
      }
      RobotUnit* unit = this;
      if (!units.empty()) {
        slotUnits.push_back(std::make_unique<RobotUnit>());
        unit = slotUnits.back().get();
      }
      unit->slot = choice->first;
      unit->prefix = several ? choice->first + "." : "";
      unit->robotChoice = choice->second;
      if (several &&
          (!unit->robotChoice.taskFrame.empty() ||
           unit->robotChoice.taskFrameRotation != Quaternion{})) {
        return Refuse(
            error,
            "slots." + unit->slot + ": a lab of several slots keeps each robot's base frame");
      }
      unit->delay = &actionDelay;
      units.push_back(unit);
    }
    if (several) {
      bool const fieldEvents =
          std::any_of(config.events.begin(), config.events.end(), [](EventSpec const& e) {
            return e.kind == kRandomizeField;
          });
      char const* const unsupported = !config.actionFilters.empty() ? "actionFilters"
          : fieldEvents                                             ? "randomize_field events"
          : !config.resetValidity.object.empty()                    ? "resetValidity"
                                                                    : nullptr;
      if (unsupported != nullptr) {
        return Refuse(
            error, std::string{"a lab of several slots takes no "} + unsupported + " yet");
      }
    }
    return true;
  }

  /* The robot whose names `name` starts with, and the rest of the name in `rest`: in a lab of one
     slot, its only robot and all of `name`; else the slot's robot `name` starts with, or null. */
  RobotUnit* UnitOf(std::string_view name, std::string_view& rest) const {
    for (RobotUnit* unit : units) {
      if (name.starts_with(unit->prefix)) {
        rest = name.substr(unit->prefix.size());
        return unit;
      }
    }
    return nullptr;
  }

  /* Runs the control step's physics substeps, stopping at the first that fails. Returns how many
     stepped. With `sample`, it first checks the bound actors' states before every substep and
     stops at one that is not finite, recording which value in result.nonFinite: neither the
     controllers nor Mochi's step, which asserts on a non-finite body, may read it. A component,
     event or the last decision's physics can leave it there. With `reapply`, the slices that take
     the action at every physics step apply the last action again before each substep after the
     first, as at decision (or settle step) `*reapply`. */
  int RunControlStep(bool sample, std::optional<int> reapply, Error& error) {
    MOCHI_ERROR_RETURN(error, 0);
    terminations.BeginStep();
    for (std::unique_ptr<Peak> const& p : peaks) {
      p->step = -1;
    }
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
      ++step;
      CountSolverStep();
      if (sample) {
        terminations.SampleSubstep();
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
      }
    }
    return substeps;
  }

  /* Takes one decision: a non-finite action, one whose targets are not finite, or a component
     effect refused since the last decision for a non-finite value, ends the episode without
     stepping; any other is applied for one control step, whose physics time the episode
     advances, also when a substep fails. A non-finite state, one past the lab's stateBounds or a
     termination's NaN feature ends the episode before its logic. */
  void Decide(Span<float const> action, Error& error) {
    MOCHI_ERROR_RETURN(error);
    std::swap(previousAction, lastAction);
    std::copy(action.begin(), action.end(), lastAction.begin());
    if (!rejectedEffect.empty()) {
      ++result.steps;
      EndNonFinite(kNonFiniteEffect, rejectedEffect);
      return;
    }
    if (auto const bad =
            std::find_if(action.begin(), action.end(), [](float v) { return !std::isfinite(v); });
        bad != action.end()) {
      ++result.steps;
      EndNonFinite(
          kNonFiniteAction, "action[" + std::to_string(std::distance(action.begin(), bad)) + "]");
      return;
    }
    if (config.clipActions) {
      float const clip = static_cast<float>(*config.clipActions);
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

  /* Ends the decision's episode as NonFinite: `cause` the kind of value (result.failure), `what`
     the value itself (result.nonFinite). */
  void EndNonFinite(std::string_view cause, std::string what = {}) {
    result.outcome = TaskOutcome::NonFinite;
    result.failure = cause;
    result.nonFinite = std::move(what);
  }

  [[nodiscard]] bool StateBoundsOn() const {
    return config.stateBounds.maxDisplacement > 0.0 || config.stateBounds.maxSpeed > 0.0;
  }

  /* The task objects' positions (a free-root articulated object's root link's). */
  void ObjectPositions(std::vector<Real3>& positions) const {
    positions.resize(objects.size());
    for (std::size_t i = 0; i < objects.size(); ++i) {
      positions[i] = WorldFromObject(objects[i]).GetTranslation();
    }
  }

  /* Whether the last control step's state is within the lab's stateBounds: every task object
     within maxDisplacement of where it started the episode, every tracked actor's speed within
     maxSpeed. */
  [[nodiscard]] bool WithinStateBounds() {
    StateBounds const& bounds = config.stateBounds;
    if (bounds.maxSpeed > 0.0 &&
        !SpeedsWithin({stateSnapshot.data(), stateSnapshot.size()}, bounds.maxSpeed)) {
      return false;
    }
    if (bounds.maxDisplacement <= 0.0) {
      return true;
    }
    ObjectPositions(objectPositions);
    return PositionsWithin(
        {objectPositions.data(), objectPositions.size()},
        {objectStarts.data(), objectStarts.size()},
        bounds.maxDisplacement);
  }

  /* A decision's logic after its physics (see TaskEnv): the components' Sense first (unless
     senseLive ran it before the records and terminations were read), so the terms read the state
     they derive from this step's physics. */
  void Conclude(Error& error) {
    if (!senseLive) {
      components->Sense(error);
      MOCHI_ERROR_RETURN(error);
    }
    Judge();
    terms->Evaluate(result.steps, result.outcome);
    SnapshotRecord();
    AdvanceDR(error);
    MOCHI_ERROR_RETURN(error);
    components->Advance(error);
    MOCHI_ERROR_RETURN(error);
    components->Update(physicsDt * substeps, error);
    MOCHI_ERROR_RETURN(error);
    SampleObservations(error);
  }

  /* What an `action.delay` or `sensor.*` selector names: the robots' input delay for `robot`, the
     measurement graph's delay lines whose node names `sensor/<glob>` matches; null for any other
     selector. */
  void* DelayTarget(std::string_view selector) {
    if (selector == "robot") {
      actionDelay.substeps = substeps;
      return &actionDelay;
    }
    if (!selector.starts_with("sensor/")) {
      return nullptr;
    }
    std::string_view const glob = selector.substr(std::string_view{"sensor/"}.size());
    SensorDelays delays{.bounds = &delayBounds};
    SensorGraph const& graph = *botScene->GetSensorGraph();
    for (std::string_view const node : graph.GetNodeNames()) {
      SensorBase* const sensor = graph.Find(node);
      if (sensor != nullptr && sensor->GetTypeName() == SensorDelayLine::TypeName() &&
          dr::GlobMatch(glob, node)) {
        delays.lines.push_back(static_cast<SensorDelayLine*>(sensor));
        delays.nodes.emplace_back(node);
      }
    }
    sensorDelays.push_back(std::move(delays));
    return &sensorDelays.back();
  }

  /* The interval DR entries' step, with the interval events: features read what they draw, and the
     controllers the gravity they may change. */
  void AdvanceDR(Error& error) {
    DynamicArray<DREpisodeEntry> const drawn = randomizer->Advance(physicsDt * substeps, error);
    MOCHI_ERROR_RETURN(error);
    for (DREpisodeEntry const& entry : drawn) {
      drValues[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
    }
    if (!drawn.empty()) {
      for (RobotUnit* unit : units) {
        unit->controllers->RefreshGravity();
      }
    }
  }

  /* Writes `values` clipped, then scaled, as mjlab's observation terms, then soft-saturated with
     the feature's tanh. */
  static float* Scaled(Span<float const> values, Feature const& feature, float* out) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      float const v = std::clamp(values[i], feature.clipLow, feature.clipHigh);
      float const scaled =
          feature.scale.empty() ? v : v * feature.scale[feature.scale.size() == 1 ? 0 : i];
      *out++ = feature.tanh ? std::tanh(scaled) : scaled;
    }
    return out;
  }

  /* Writes `written`, each feature's frames oldest first, one control step apart. */
  static void Write(std::vector<Feature> const& written, float* out) {
    for (Feature const& feature : written) {
      if (feature.output == nullptr) {
        continue;
      }
      Span<float const> const frames = feature.output->Latest().Floats();
      std::size_t const width = frames.size() / static_cast<std::size_t>(feature.history);
      for (int h = 0; h < feature.history; ++h) {
        out = Scaled(frames.subspan(static_cast<std::size_t>(h) * width, width), feature, out);
      }
    }
  }

  /* Reads the record features into recordStage, as SnapshotRecord writes them. */
  void ReadRecords() {
    float* out = recordStage.data();
    for (Feature const& feature : record) {
      // A feature with no values reads nothing.
      if (feature.reader.width == 0) {
        continue;
      }
      Span<float> const values{out, static_cast<std::size_t>(feature.reader.width)};
      feature.reader.read(values);
      out = Scaled(values, feature, out);
    }
  }

  /* Steps the observation graph at the measurement graph's last step, the current physics step, so
     that the two graphs' capture steps agree: its features sample now. */
  void SampleObservations(Error& error) {
    MOCHI_ERROR_RETURN(error);
    std::optional<StepTime> const now = botScene->GetSensorGraph()->LastStep();
    if (!now || now->step != step) {
      MOCHI_LOG_ERROR(
          "TaskEnv: the measurement graph is at physics step %s, the env at %lld",
          now ? std::to_string(now->step).c_str() : "none",
          static_cast<long long>(step));
      MOCHI_ERROR_SET(error, "the measurement graph is not at the current physics step");
      return;
    }
    std::optional<StepTime> const last = observationGraph.LastStep();
    observationGraph.Step(
        {.t = now->t, .dt = last ? now->t - last->t : 0.0, .step = now->step}, error);
  }

  /* Starts the bot scene's measurement graph, its sensors from the scene and bot files, which
     BotScene steps after every physics step: its random nodes draw from the episode's seed, and it
     samples the scene as it is at time zero. An error it raised since, in the reset's settle steps
     included, fails this reset and every later one: the env must be recreated. */
  void StartMeasurements(Error& error) {
    botScene->CheckSensorGraph(error);
    MOCHI_ERROR_RETURN(error);
    botScene->GetSensorGraph()->SetEpisodeSeed(episodeSeed);
    botScene->ResetSensors(error);
    botScene->GetSensorGraph()->Step({.t = 0.0, .dt = 0.0, .step = 0}, error);
  }

  /* Keeps the startup values and `values` for `dr` features. */
  void SetDrValues(DREpisode const& values) {
    drValues.clear();
    for (DREpisode const* drawn : {&randomizer->Startup(), &values}) {
      for (DREpisodeEntry const& entry : drawn->values) {
        drValues[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
      }
    }
  }

  void SnapshotRecord() {
    recordRow = recordStage;
  }

  /* The reset DR entries' values for episode `episode`. */
  DREpisode DrawReset(int64_t episode) const {
    return randomizer->Draw(dr::Temporal::Reset, episode, EpisodeSeed(config.seed, episode));
  }

  /* Writes every DR entry, `values` holding the reset entries', and keeps the values for features,
     with any other values given (the objects' pose offsets). */
  void ApplyDR(DREpisode const& values, Error& error) {
    if (restoredSkipPoseDr) {
      randomizer->ApplyResetKeeping(values, {kPoseFields.data(), kPoseFields.size()}, error);
    } else {
      randomizer->ApplyReset(values, error);
    }
    MOCHI_ERROR_RETURN(error);
    if (drawsGravity) {
      // The drawn gravity is the episode's own, which a reset event's gravity replaces until the
      // next reset.
      gravity = scene->GetGravity();
      gravityChanged = false;
    }
    SetDrValues(values);
  }

  /* A reader of global `name`'s value, or an empty one with `error` set. */
  FeatureReader GlobalReader(std::string_view name, std::string& error) const {
    auto const found = std::find(globalNames.begin(), globalNames.end(), name);
    if (found == globalNames.end()) {
      error = "the lab declares no global '" + std::string{name} + "'";
      return {};
    }
    int const id = static_cast<int>(found - globalNames.begin());
    globalsRead[id] = true;
    return {1, [this, id](Span<float> out) { out[0] = globals[id]; }};
  }

  /* A reader of feature "<term>.state": a term's state (see Term) as it is when sampled, so a
     termination reads what the terms left last step; empty for any other name. */
  FeatureReader TermStateReader(std::string_view name) const {
    if (!terms || !name.ends_with(kTermStateSuffix) ||
        !terms->Has(name.substr(0, name.size() - kTermStateSuffix.size()))) {
      return {};
    }
    Span<float const> const state =
        terms->State(name.substr(0, name.size() - kTermStateSuffix.size()));
    return {static_cast<int>(state.size()), [state](Span<float> out) {
              std::copy(state.begin(), state.end(), out.begin());
            }};
  }

  /* The reader of feature `name`: a component's output, one of the task's features or a feature
     of the grammar; empty with `error` set when there is none. */
  FeatureReader ReaderOf(std::string_view name, FeatureOptions const& options, std::string& error)
      const {
    if (name.starts_with(kGlobalPrefix)) {
      return GlobalReader(name.substr(kGlobalPrefix.size()), error);
    }
    if (constexpr std::string_view kPeak = "peak:"; name.starts_with(kPeak)) {
      return PeakReader(name.substr(kPeak.size()), options, error);
    }
    if (constexpr std::string_view kAbove = "substeps_above:"; name.starts_with(kAbove)) {
      return SubstepsAboveReader(name, name.substr(kAbove.size()), options, error);
    }
    if (name == names::kStationAlpha && stationBounds[0]) {
      return {1, [this](Span<float> out) { out[0] = stationAlpha; }};
    }
    if (name == names::kBasePoseOffset && !mounts.empty()) {
      return {6, [this](Span<float> out) {
                std::copy(basePoseOffset.begin(), basePoseOffset.end(), out.begin());
              }};
    }
    if (FeatureReader reader = TermStateReader(name)) {
      return reader;
    }
    int const slot = components->Values().Find(name);
    if (slot >= 0) {
      Outputs const* const outputs = &components->Values();
      return {static_cast<int>(outputs->Read(slot).size()), [outputs, slot](Span<float> out) {
                Span<float const> const values = outputs->Read(slot);
                std::copy(values.begin(), values.end(), out.begin());
              }};
    }
    std::string_view controller;
    if (RobotUnit const* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(".bound_targets")) {
      int const c = unit->controllers->Find(
          controller.substr(0, controller.size() - std::string_view{".bound_targets"}.size()));
      if (c >= 0 && unit->actionManager.HasShapedSlice(c)) {
        error = std::string{name} +
            ": the legacy action path (a slice with noiseStd, targetConstraints or a pose's ema) "
            "counts no bound targets";
        return {};
      }
    }
    if (FeatureReader reader = TaskReader(name)) {
      return reader;
    }
    std::string_view rest;
    if (RobotUnit const* const unit = UnitOf(name, rest)) {
      std::string problem;
      if (FeatureReader reader = RobotReader(*unit, name, rest, options, problem)) {
        return reader;
      }
      if (!problem.empty()) {
        error = problem;
        return {};
      }
    }
    return MakeFeatureReader(name, features, options, error);
  }

  /* The reader of `peak:<name>`: the largest of each value of feature `name` over the last control
     step's physics substeps, each read right after its substep (e.g. a contact force's peak, which
     the step's last substep alone may miss), or NaN if any was NaN; before the episode's first
     step, the feature now. */
  FeatureReader PeakReader(std::string_view name, FeatureOptions const& options, std::string& error)
      const {
    FeatureReader reader = ReaderOf(name, options, error);
    if (!reader) {
      return {};
    }
    auto const width = static_cast<std::size_t>(reader.width);
    auto peak = std::make_unique<Peak>();
    peak->reader = std::move(reader);
    peak->values.resize(width);
    peak->peak.resize(width);
    Peak const* const p = peak.get();
    int64_t const* const now = &step;
    peaks.push_back(std::move(peak));
    return {static_cast<int>(width), [p, now](Span<float> out) {
              if (p->step != *now) {
                p->reader.read(out);
                return;
              }
              std::copy(p->peak.begin(), p->peak.end(), out.begin());
            }};
  }

  /* 1 if any of `values` exceeds `threshold`, NaN if any is NaN, else 0. */
  static float SubstepHit(std::vector<float> const& values, float threshold) {
    float hit = 0.0f;
    for (float const value : values) {
      if (std::isnan(value)) {
        return value;
      }
      if (value > threshold) {
        hit = 1.0f;
      }
    }
    return hit;
  }

  /* The reader of `substeps_above:<threshold>:<name>` (`rest` after the prefix): how many of the
     last control step's physics substeps had any value of feature `name` above `threshold`, each
     read right after its substep (mjlab's self_collision_cost on a contact sensor's force
     history), or NaN if any was NaN; before the episode's first step, whether one is now. */
  FeatureReader SubstepsAboveReader(
      std::string_view full,
      std::string_view rest,
      FeatureOptions const& options,
      std::string& error) const {
    std::size_t const colon = rest.find(':');
    float threshold = 0.0f;
    if (colon == std::string_view::npos || !ParseFloat(rest.substr(0, colon), threshold) ||
        !std::isfinite(threshold)) {
      error = "'" + std::string{full} +
          "': takes substeps_above:<threshold>:<feature>, a finite threshold";
      return {};
    }
    FeatureReader reader = ReaderOf(rest.substr(colon + 1), options, error);
    if (!reader) {
      return {};
    }
    auto counter = std::make_unique<Peak>();
    counter->reader = std::move(reader);
    counter->values.resize(static_cast<std::size_t>(counter->reader.width));
    counter->peak.resize(1);
    counter->above = threshold;
    Peak const* const p = counter.get();
    int64_t const* const now = &step;
    peaks.push_back(std::move(counter));
    return {1, [p, now](Span<float> out) {
              if (p->step != *now) {
                std::vector<float> values(p->values.size());
                p->reader.read({values.data(), values.size()});
                out[0] = SubstepHit(values, *p->above);
                return;
              }
              out[0] = p->peak[0];
            }};
  }

  /* A reader for `unit`'s feature `name`, `rest` without the robot's prefix, that names its action
     slice, its collision links or its link sets; empty, with `error` set if it names a link set the
     robot lacks, for any other. */
  FeatureReader RobotReader(
      RobotUnit const& unit,
      std::string_view name,
      std::string_view rest,
      FeatureOptions const& options,
      std::string& error) const {
    if (!unit.prefix.empty() && rest == names::kAction) {
      auto const* const action = &lastAction;
      std::size_t const offset = static_cast<std::size_t>(unit.actionOffset);
      std::size_t const width = static_cast<std::size_t>(unit.actionWidth);
      return {static_cast<int>(width), [action, offset, width](Span<float> out) {
                std::copy_n(
                    action->begin() + static_cast<std::ptrdiff_t>(offset), width, out.begin());
              }};
    }
    // A registry robot's collision links are the link set `collision_links`.
    if (rest.starts_with(kCollisionLinks) && !unit.collisionLinks.empty()) {
      std::string_view const feature = rest.substr(kCollisionLinks.size());
      for (RobotUnit const* other : units) {
        if (other != &unit &&
            feature == std::string{kContactForcePrefix} + other->prefix + "collision_links") {
          return CrossContactReader(unit, *other, name, options, error);
        }
      }
      return MakeFeatureReader(
          std::string{names::kLinksPrefix} +
              Alternatives(Prefixed(unit.prefix, unit.collisionLinks)) + "." + std::string{feature},
          features,
          options,
          error);
    }
    if (rest.starts_with("end_effector.groups.") || rest.starts_with("end_effector.fingers.")) {
      std::string_view const member = rest.substr(std::string_view{"end_effector."}.size());
      for (auto const& [set, links] : unit.linkSets) {
        if (member.size() > set.size() && member.starts_with(set) && member[set.size()] == '.') {
          return MakeFeatureReader(
              std::string{names::kLinksPrefix} + Alternatives(Prefixed(unit.prefix, links)) +
                  std::string{member.substr(set.size())},
              features,
              options,
              error);
        }
      }
      error = "the robot has no link set for feature '" + std::string{name} + "'";
      return {};
    }
    return {};
  }

  /* `names`, each with `prefix` first. */
  static std::vector<std::string> Prefixed(
      std::string const& prefix,
      std::vector<std::string> const& names) {
    std::vector<std::string> out;
    out.reserve(names.size());
    for (std::string const& name : names) {
      out.push_back(prefix + name);
    }
    return out;
  }

  /* The reader of "<slot>.collision_links.contact_force.<other slot>.collision_links": for each of
     `unit`'s collision links, the summed norms of the contact forces on it from `other`'s (N), as
     the last physics solve found them; record phase only. Empty with `error` set otherwise. */
  static FeatureReader CrossContactReader(
      RobotUnit const& unit,
      RobotUnit const& other,
      std::string_view name,
      FeatureOptions const& options,
      std::string& error) {
    if (!options.record) {
      error = "'" + std::string{name} + "' is a record feature";
      return {};
    }
    std::vector<Actor*> links;
    std::vector<Actor const*> touching;
    for (std::string const& link : unit.collisionLinks) {
      links.push_back(unit.FindRobotLink(link, error));
    }
    for (std::string const& link : other.collisionLinks) {
      touching.push_back(other.FindRobotLink(link, error));
    }
    if (!error.empty()) {
      return {};
    }
    Error status;
    for (Actor* link : links) {
      link->RegisterQuery(QueryType::TotalContactForce, status);
    }
    if (!status.IsOK()) {
      error = "'" + std::string{name} + "': " + status.GetDescription();
      return {};
    }
    // Zero until a step since the scene's state was captured or restored has solved.
    return {static_cast<int>(links.size()), [links, touching](Span<float> out) {
              for (std::size_t i = 0; i < links.size(); ++i) {
                float sum = 0.0f;
                for (Actor const* actor : touching) {
                  Error unsolved;
                  Real3 const force = links[i]->GetContactForceFromActorWorld(actor, unsolved);
                  sum += unsolved.IsOK() ? static_cast<float>(Norm(force)) : 0.0f;
                }
                out[i] = sum;
              }
            }};
  }

  /* Adds an observation or critic feature's chain of sensors to observationGraph, named
     `<chain>/<name>` and then that with a suffix, and points `feature` at it: a source reading
     `reader`, its noise keyed `noiseKey` + its name, its outliers keyed kOutlierKeyPrefix + that
     key, and its history window. */
  void AddChain(
      std::string_view chain,
      FeatureSpec const& entry,
      FeatureReader reader,
      std::string_view noiseKey,
      Feature& feature,
      Error& error) {
    std::string const node = std::string{chain} + "/" + entry.name;
    featureSources.push_back(
        std::make_unique<SensorFunction>(
            SensorFunction::ValuesFormat(reader.width),
            [read = std::move(reader.read)](Span<float> out) -> std::optional<SensorSample> {
              read(out);
              return std::nullopt;
            },
            error));
    observationGraph.Add(node, featureSources.back().get(), error);
    SensorBase const* last = featureSources.back().get();
    std::string name = node;
    // Appends `sensor` to the chain: it reads the chain's last sensor and becomes it.
    auto const append = [&](SensorBase* sensor, std::string_view suffix) {
      DynamicArray<DynamicString> const upstream{DynamicString{name}};
      name = node + std::string{suffix};
      observationGraph.Add(name, sensor, MakeConstSpan(upstream), error);
      last = sensor;
    };
    std::string const key = std::string{noiseKey} + entry.name;
    if (entry.noise == FeatureSpec::Noise::Uniform) {
      uniformNoises.push_back(
          std::make_unique<SensorUniformNoise>(
              SensorUniformNoise::Params{
                  .low = entry.noiseLow,
                  .high = entry.noiseHigh,
                  .random = {.processKey = DynamicString{key}}},
              error));
      append(uniformNoises.back().get(), "/noise");
    } else if (entry.noise == FeatureSpec::Noise::Gaussian) {
      gaussianNoises.push_back(
          std::make_unique<SensorGaussianNoise>(
              SensorGaussianNoise::Params{
                  .std = {static_cast<real>(entry.noiseStd)},
                  .random = {.processKey = DynamicString{key}}},
              error));
      append(gaussianNoises.back().get(), "/noise");
    }
    if (entry.noiseInjectProb > 0.0) {
      outlierInjections.push_back(
          std::make_unique<SensorOutlierInjection>(
              SensorOutlierInjection::Params{
                  .probability = entry.noiseInjectProb,
                  .range = entry.noiseInjectUniform,
                  .rotation = entry.noiseInjectSo3,
                  .random = {.processKey = DynamicString{std::string{kOutlierKeyPrefix} + key}}},
              error));
      append(outlierInjections.back().get(), "/outliers");
    }
    if (entry.history > 1) {
      featureWindows.push_back(
          std::make_unique<SensorTemporalWindow>(
              SensorTemporalWindow::Params{.historyLength = entry.history, .padWithFirst = true},
              error));
      append(featureWindows.back().get(), "/history");
    }
    observationGraph.SetOutputEnabled(name, true, error);
    feature.output = last;
  }

  /* Adds a group's features, records when `isRecord`, and lists them in `written`, with their
     names and widths in `group`: a record keeps its reader (see ReadRecords), an observation or
     critic feature becomes a chain of sensors in observationGraph (see AddChain). A mapped group's
     joint positions read its measurement (see LabConfig::measurements). */
  bool AddFeatures(
      std::vector<FeatureSpec> const& specs,
      bool isRecord,
      std::string_view chain,
      std::string_view noiseKey,
      std::vector<Feature>& written,
      lab::Features& group,
      std::string& error) {
    for (FeatureSpec const& entry : specs) {
      Feature feature{
          .history = entry.history,
          .scale = entry.scale,
          .clipLow = entry.clip ? static_cast<float>((*entry.clip)[0])
                                : -std::numeric_limits<float>::infinity(),
          .clipHigh = entry.clip ? static_cast<float>((*entry.clip)[1])
                                 : std::numeric_limits<float>::infinity(),
          .tanh = entry.tanh};
      FeatureReader reader = ReaderOf(
          entry.feature,
          {.record = isRecord,
           .softLimitFactor = robotChoice.softLimitFactor,
           .measured = true,
           .keys = entry.keys,
           .normalizedClip = entry.normalizedClip,
           .normalizedHardLimits = entry.normalizedLimits == names::kHardLimits},
          error);
      if (!reader) {
        return Refuse(
            error,
            std::string{isRecord ? "record" : "observation"} + " feature '" + entry.feature +
                "': " + error);
      }
      int const width = reader.width;
      if (entry.noiseInjectSo3 && width != 6) {
        return Refuse(error, "feature " + entry.name + " injects rotations but is not 6 wide");
      }
      Error status;
      // A feature with no values has no sensors and writes nothing.
      if (isRecord) {
        feature.reader = std::move(reader);
      } else if (width > 0) {
        AddChain(chain, entry, std::move(reader), noiseKey, feature, status);
      }
      if (!status.IsOK()) {
        return Refuse(error, "feature " + entry.name + ": " + status.GetDescription());
      }
      if (entry.scale.size() > 1 && static_cast<int>(entry.scale.size()) != width) {
        return Refuse(
            error, "feature " + entry.name + " has " + std::to_string(width) + " values to scale");
      }
      group.names.push_back(entry.name);
      group.widths.push_back(width * feature.history);
      group.signatures.resize(group.names.size() - 1);
      group.signatures.push_back(FeatureSignature(entry));
      written.push_back(std::move(feature));
    }
    return true;
  }

  /* The options of feature entry `entry` that change what it reads under its name, for
     Features::signatures: empty at the defaults. */
  static std::string FeatureSignature(FeatureSpec const& entry) {
    std::string signature;
    if (entry.normalizedLimits != names::kSoftLimits) {
      signature = "normalizedLimits=" + entry.normalizedLimits;
    }
    if (!entry.normalizedClip) {
      signature += std::string{signature.empty() ? "" : ","} + "normalizedClip=false";
    }
    return signature;
  }

  /* Turns the decision's action into the controllers' inputs, each robot its slice of it. */
  void ProcessAction(Span<float const> action) {
    for (RobotUnit* unit : units) {
      unit->ProcessAction(unit->ActionOf(action), result.steps);
    }
  }

  /* Applies the last action again, as at decision (or settle step) `decision`, before its physics
     step `substep`, for the slices that take it at every physics step. */
  void ReapplyEachSubstep(int decision, int substep) {
    for (RobotUnit* unit : units) {
      unit->ReapplyEachSubstep(
          unit->ActionOf({lastAction.data(), lastAction.size()}), decision, substep);
    }
  }

  TaskObjectPoseLookup PoseLookup() const {
    return [this](std::string_view ref) { return botScene->ResolveTaskObjectPose(ref); };
  }

  /* A reader for one of the task's record features, or an empty one for any other name. */
  FeatureReader TaskReader(std::string_view name) const {
    std::string_view controller;
    if (RobotUnit const* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(kFaultSuffix)) {
      RobotControllers const* const controllers = unit->controllers.get();
      int const c =
          controllers->Find(controller.substr(0, controller.size() - kFaultSuffix.size()));
      if (c >= 0) {
        return {1, [controllers, c](mochi::Span<float> out) {
                  out[0] = controllers->Faulted(c) ? 1.0f : 0.0f;
                }};
      }
    }
    for (std::size_t k = 0; k < kFaultStatusSuffixes.size(); ++k) {
      std::string_view const suffix = kFaultStatusSuffixes[k];
      if (RobotUnit const* const unit = UnitOf(name, controller);
          unit != nullptr && name.ends_with(suffix)) {
        RobotControllers const* const controllers = unit->controllers.get();
        int const c = controllers->Find(controller.substr(0, controller.size() - suffix.size()));
        if (c >= 0 && controllers->CanFault(c)) {
          return {1, [controllers, c, k](mochi::Span<float> out) {
                    out[0] = static_cast<float>(controllers->FaultStatus(c)[k]);
                  }};
        }
      }
    }
    // Only the env's own robot takes action filters.
    if (diffIk != nullptr && name.ends_with(kIkInfeasibleSuffix) &&
        UnitOf(name, controller) == this &&
        controllers->Find(controller.substr(0, controller.size() - kIkInfeasibleSuffix.size())) ==
            ikArm) {
      control::IkReferenceGenerator const* const ik = diffIk;
      return {1, [ik](mochi::Span<float> out) {
                out[0] = static_cast<float>(ik->Ik().Diagnostics().infeasibleSolves);
              }};
    }
    // The shared IK's last solve (robotics::JointSpaceIkDiagnostics): the smallest gap over its
    // collision pairs (m), its collision rows in use, and 1 when a gap was under the safety
    // distance.
    if (sharedIk != nullptr && name.starts_with(kSharedIkPrefix)) {
      std::string const value{name.substr(kSharedIkPrefix.size())};
      robotics::JointSpaceIkController const* const ik = &sharedIk->Controller();
      if (value == "min_collision_distance") {
        return {1, [ik](mochi::Span<float> out) {
                  out[0] = static_cast<float>(ik->GetIkDiagnostics().minCollisionDistance);
                }};
      }
      if (value == "active_pairs") {
        return {1, [ik](mochi::Span<float> out) {
                  out[0] = static_cast<float>(ik->GetIkDiagnostics().activePairs);
                }};
      }
      if (value == "margin_violated") {
        return {1, [ik](mochi::Span<float> out) {
                  out[0] = ik->GetIkDiagnostics().collisionMarginViolated ? 1.0f : 0.0f;
                }};
      }
    }
    // The robot driver's gravity, load and capacity fault (see RobotControllers::DriverGravity,
    // DriverLoad).
    if (RobotUnit const* const unit = UnitOf(name, controller); unit != nullptr &&
        (controller == "arm.driver_gravity" || controller == "arm.driver_load" ||
         controller == "arm.driver_fault")) {
      RobotControllers const* const controllers = unit->controllers.get();
      std::size_t const joints = controllers->DriverGravity().size();
      if (joints == 0) {
        return {};
      }
      if (controller == "arm.driver_gravity") {
        return {static_cast<int>(joints), [controllers](mochi::Span<float> out) {
                  Span<float const> const gravity = controllers->DriverGravity();
                  std::copy(gravity.begin(), gravity.end(), out.begin());
                }};
      }
      bool const fault = controller == "arm.driver_fault";
      return {fault ? 1 : static_cast<int>(joints), [controllers, fault](mochi::Span<float> out) {
                Span<float const> const load = controllers->DriverLoad();
                if (fault) {
                  out[0] = load.back();
                } else {
                  std::copy(load.begin(), load.end() - 1, out.begin());
                }
              }};
    }
    // One kind of an actuator's violation, as a termination reads it alone.
    constexpr std::array<std::string_view, 4> kViolationKinds{
        ".constraint_violation.position",
        ".constraint_violation.velocity",
        ".constraint_violation.effort",
        ".constraint_violation.fault"};
    for (std::size_t k = 0; k < kViolationKinds.size(); ++k) {
      std::string_view const suffix = kViolationKinds[k];
      RobotUnit const* const unit = UnitOf(name, controller);
      if (unit == nullptr || !name.ends_with(suffix)) {
        continue;
      }
      RobotControllers* const controllers = unit->controllers.get();
      int const t =
          controllers->TrackLimits(controller.substr(0, controller.size() - suffix.size()));
      if (t < 0) {
        return {};
      }
      return {1, [controllers, t, k](mochi::Span<float> out) {
                out[0] = controllers->Violation(t)[k];
              }};
    }
    for (std::string_view const suffix :
         {".constraint_violation", ".constraint_margins", ".qp_limits"}) {
      RobotUnit const* const unit = UnitOf(name, controller);
      if (unit == nullptr || !name.ends_with(suffix)) {
        continue;
      }
      RobotControllers* const controllers = unit->controllers.get();
      std::string_view const part = controller.substr(0, controller.size() - suffix.size());
      bool const margins = suffix == ".constraint_margins";
      int const t = suffix == ".qp_limits" ? controllers->TrackQpLimits(part)
                                           : controllers->TrackLimits(part);
      if (t < 0) {
        return {};
      }
      Span<float const> const values =
          margins ? controllers->Margins(t) : controllers->Violation(t);
      return {static_cast<int>(values.size()), [controllers, t, margins](mochi::Span<float> out) {
                Span<float const> const values =
                    margins ? controllers->Margins(t) : controllers->Violation(t);
                std::copy(values.begin(), values.end(), out.begin());
              }};
    }
    // Whether a filter found no admissible reference since the reset (ActionFilter::Failed).
    if (RobotUnit const* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(".filter.fault")) {
      int const c = unit->controllers->Find(
          controller.substr(0, controller.size() - std::string_view{".filter.fault"}.size()));
      ActionFilter const* const filter = c >= 0 ? unit->actionManager.FilterOf(c) : nullptr;
      if (filter != nullptr) {
        return {1, [filter](mochi::Span<float> out) { out[0] = filter->Failed() ? 1.0f : 0.0f; }};
      }
    }
    // A filter's fallback solves since the reset (ActionFilter::Fallbacks), and the
    // share of the decision's solves that fell back or braked (ActionFilter::DecisionFallbacks; 0
    // before the decision's first solve); its brake steps since the reset, those in a row up to its
    // last solve, and its brake steps that predicted an overlap; its infeasible solves with
    // obstacleInfeasible "fault", by cause; its solves whose effort rows were dropped, and those
    // that faulted on them with effortInfeasible "fault"; and its solves that found a pair inside
    // the safety distance at the reset.
    struct FallbackFeature {
      std::string_view suffix;
      uint64_t ActionFilterFallbacks::* count;
      bool share = false;
    };
    for (FallbackFeature const feature :
         {FallbackFeature{".filter.unsafe_pairs", &ActionFilterFallbacks::unsafePairs},
          FallbackFeature{".filter.relaxed", &ActionFilterFallbacks::relaxed},
          FallbackFeature{
              ".filter.relaxation_fallbacks", &ActionFilterFallbacks::relaxationFallbacks},
          FallbackFeature{".filter.unsafe_pair_share", &ActionFilterFallbacks::unsafePairs, true},
          FallbackFeature{".filter.relaxed_share", &ActionFilterFallbacks::relaxed, true},
          FallbackFeature{".filter.brake_share", &ActionFilterFallbacks::brakes, true},
          FallbackFeature{".filter.brakes", &ActionFilterFallbacks::brakes},
          FallbackFeature{".filter.consecutive_brakes", &ActionFilterFallbacks::consecutiveBrakes},
          FallbackFeature{".filter.brake_overlaps", &ActionFilterFallbacks::brakeOverlaps},
          FallbackFeature{".filter.unsafe_pair_faults", &ActionFilterFallbacks::unsafePairFaults},
          FallbackFeature{".filter.conflict_faults", &ActionFilterFallbacks::conflictFaults},
          FallbackFeature{".filter.effort_dropped", &ActionFilterFallbacks::effortDropped},
          FallbackFeature{".filter.effort_faults", &ActionFilterFallbacks::effortFaults},
          FallbackFeature{
              ".filter.start_inside_safety", &ActionFilterFallbacks::startInsideSafety}}) {
      RobotUnit const* const unit = UnitOf(name, controller);
      if (unit == nullptr || !name.ends_with(feature.suffix)) {
        continue;
      }
      int const c =
          unit->controllers->Find(controller.substr(0, controller.size() - feature.suffix.size()));
      ActionFilter const* const filter = c >= 0 ? unit->actionManager.FilterOf(c) : nullptr;
      if (filter != nullptr) {
        return {1, [filter, count = feature.count, share = feature.share](mochi::Span<float> out) {
                  if (!share) {
                    out[0] = static_cast<float>(filter->Fallbacks().*count);
                    return;
                  }
                  ActionFilterFallbacks const decision = filter->DecisionFallbacks();
                  out[0] = decision.solves == 0 ? 0.0f
                                                : static_cast<float>(
                                                      static_cast<double>(decision.*count) /
                                                      static_cast<double>(decision.solves));
                }};
      }
    }
    // A joint_qp filter's failed solves since the reset with one status other than Ok
    // (ActionFilterFallbacks::failedSolves): `<controller>.filter.failed_solves_<status>`.
    if (RobotUnit const* const unit = UnitOf(name, controller); unit != nullptr) {
      std::size_t const at = controller.rfind(kFailedSolvesSuffix);
      // 0, Ok's, for none: Ok is no failure.
      std::size_t status = 0;
      if (at != std::string_view::npos) {
        auto const named = std::ranges::find(
            kStatusSnakeNames, controller.substr(at + kFailedSolvesSuffix.size()));
        if (named != kStatusSnakeNames.end()) {
          status = static_cast<std::size_t>(named - kStatusSnakeNames.begin());
        }
      }
      int const c = status > 0 ? unit->controllers->Find(controller.substr(0, at)) : -1;
      ActionFilter const* const filter = c >= 0 ? unit->actionManager.FilterOf(c) : nullptr;
      if (filter != nullptr) {
        return {1, [filter, status](mochi::Span<float> out) {
                  out[0] = static_cast<float>(filter->Fallbacks().failedSolves[status]);
                }};
      }
    }
    // How many of a controller's targets the decision's actions moved onto a bound
    // (ActionManager::BoundTargets).
    if (RobotUnit const* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(".bound_targets")) {
      int const c = unit->controllers->Find(
          controller.substr(0, controller.size() - std::string_view{".bound_targets"}.size()));
      if (c >= 0) {
        ActionManager const* const actions = &unit->actionManager;
        return {1, [actions, c](mochi::Span<float> out) {
                  out[0] = static_cast<float>(actions->BoundTargets(c));
                }};
      }
    }
    // A filtered reference's largest |jerk| per DOF over the decision (ActionManager::FilterJerk).
    if (RobotUnit const* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(".filter.jerk")) {
      int const c = unit->controllers->Find(
          controller.substr(0, controller.size() - std::string_view{".filter.jerk"}.size()));
      ActionManager const* const actions = &unit->actionManager;
      if (c >= 0 && actions->FilterOf(c) != nullptr) {
        return {
            static_cast<int>(actions->FilterJerk(c).size()), [actions, c](mochi::Span<float> out) {
              Span<double const> const jerk = actions->FilterJerk(c);
              std::transform(jerk.begin(), jerk.end(), out.begin(), [](double value) {
                return static_cast<float>(value);
              });
            }};
      }
    }
    // A filtered controller's joints' largest excess past their position limits over the decision
    // (ActionManager::FilterLimitExcess).
    if (RobotUnit const* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(".filter.limit_excess")) {
      int const c = unit->controllers->Find(controller.substr(
          0, controller.size() - std::string_view{".filter.limit_excess"}.size()));
      ActionManager const* const actions = &unit->actionManager;
      if (c >= 0 && actions->FilterOf(c) != nullptr) {
        return {
            static_cast<int>(actions->FilterLimitExcess(c).size()),
            [actions, c](mochi::Span<float> out) {
              Span<double const> const excess = actions->FilterLimitExcess(c);
              std::transform(excess.begin(), excess.end(), out.begin(), [](double value) {
                return static_cast<float>(value);
              });
            }};
      }
    }
    // A joint_qp filter's smallest collision-pair distance at the measured joints over the
    // decision (ActionManager::FilterMinDistance); binding the feature turns the measurement on.
    if (RobotUnit* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(".filter.min_distance")) {
      int const c = unit->controllers->Find(controller.substr(
          0, controller.size() - std::string_view{".filter.min_distance"}.size()));
      ActionManager* const actions = &unit->actionManager;
      if (c >= 0 && actions->TrackMinDistance(c)) {
        return {1, [actions, c](mochi::Span<float> out) {
                  out[0] = static_cast<float>(actions->FilterMinDistance(c));
                }};
      }
    }
    // The same one solve period after each of the decision's solves
    // (ActionManager::FilterPredictedMinDistance); binding the feature turns the prediction on.
    if (RobotUnit* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(".filter.predicted_min_distance")) {
      int const c = unit->controllers->Find(controller.substr(
          0, controller.size() - std::string_view{".filter.predicted_min_distance"}.size()));
      ActionManager* const actions = &unit->actionManager;
      if (c >= 0 && actions->TrackPredictedMinDistance(c)) {
        return {1, [actions, c](mochi::Span<float> out) {
                  out[0] = static_cast<float>(actions->FilterPredictedMinDistance(c));
                }};
      }
    }
    if (name == kTaskOutcome) {
      return {2, [this](mochi::Span<float> out) {
                TerminationOutcome const outcome = CriteriaOutcome();
                out[0] = outcome.successAuthored && outcome.success ? 1.0f : 0.0f;
                out[1] = outcome.failureAuthored && outcome.failure ? 1.0f : 0.0f;
              }};
    }
    CriteriaGroup const* group = nullptr;
    if (name == kTaskSuccessCriteria) {
      group = &task.terminationCriteria.success;
    } else if (name == kTaskFailureCriteria) {
      group = &task.terminationCriteria.failure;
    } else {
      return {};
    }
    return {static_cast<int>(group->criteria.size()), [this, group](mochi::Span<float> out) {
              TaskObjectPoseLookup const lookup = PoseLookup();
              for (std::size_t i = 0; i < group->criteria.size(); ++i) {
                out[i] = EvaluateTerminationCriterion(group->criteria[i], lookup) ? 1.0f : 0.0f;
              }
            }};
  }

  /* The first failure criterion that holds now, as text. */
  std::string FailureReason() const {
    TaskObjectPoseLookup const lookup = PoseLookup();
    for (TerminationCriterion const& criterion : task.terminationCriteria.failure.criteria) {
      if (EvaluateTerminationCriterion(criterion, lookup)) {
        return Describe(criterion);
      }
    }
    return "failure criteria met";
  }

  /* Whether `values` hold the env's startup values: the values of the keys not drawn for each
     episode are its startup values, key for key. */
  bool SameStartup(DREpisode const& values) const {
    std::map<std::string, std::vector<real>, std::less<>> theirs;
    for (DREpisodeEntry const& entry : values.values) {
      if (!episodeKeys.contains(View(entry.key))) {
        theirs[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
      }
    }
    std::map<std::string, std::vector<real>, std::less<>> ours;
    for (DREpisodeEntry const& entry : randomizer->Startup().values) {
      ours[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
    }
    return theirs == ours;
  }

  /* Episode `episode`'s DR values (see TaskEnv::DrValues): drawn, its pose-class offsets (and with
     `redrawResetDr` its reset entries) those of the reset rule's redraw `draw` when above 0 (see
     ResetValidity), or given
     (LabConfig::drValues). Sets `error` for given values that are missing, hold other keys than the
     env draws, or other startup values than the env's. */
  DREpisode EpisodeValues(int64_t episode, Error& error, int draw = 0, int handDraw = 0) const {
    DREpisode drawn = DrawReset(episode);
    DynamicArray<DREpisodeEntry> offsets;
    std::string detail;
    uint64_t const seed = EpisodeSeed(config.seed, episode);
    bool const redrawReset =
        depen.on ? depen.rule.redrawResetDr.value_or(false) : config.resetValidity.redrawResetDr;
    if (draw > 0 && redrawReset) {
      // The episode keeps its seed; only the reset entries' values are drawn again.
      drawn.values = randomizer
                         ->Draw(
                             dr::Temporal::Reset,
                             episode,
                             Derive(seed, "reset_validity_dr", static_cast<uint64_t>(draw)))
                         .values;
    }
    if (handDraw > 0) {
      // Reset depenetration's self redraw: only the hand-joint entries are drawn again.
      DREpisode const hand = randomizer->Draw(
          dr::Temporal::Reset,
          episode,
          Derive(seed, "reset_depenetration_hand", static_cast<uint64_t>(handDraw)));
      for (DREpisodeEntry& entry : drawn.values) {
        if (!depen.handKeys.contains(std::string{View(entry.key)})) {
          continue;
        }
        for (DREpisodeEntry const& fresh : hand.values) {
          if (View(fresh.key) == View(entry.key)) {
            entry = fresh;
          }
        }
      }
    }
    if (!SampleResetValues(
            draw == 0 ? seed : Derive(seed, "reset_validity", static_cast<uint64_t>(draw)),
            draws,
            config.poseClasses,
            offsets,
            detail)) {
      MOCHI_LOG_ERROR("TaskEnv: %s", detail.c_str());
      MOCHI_ERROR_SET(error, "the episode's reset values cannot be drawn");
      return {};
    }
    DynamicArray<DREpisodeEntry> values = randomizer->Startup().values;
    for (DynamicArray<DREpisodeEntry> const* more : {&drawn.values, &offsets}) {
      for (DREpisodeEntry const& entry : *more) {
        values.push_back(entry);
      }
    }
    drawn.values = std::move(values);
    if (!config.drValues) {
      return drawn;
    }
    DREpisode const* const given = GivenValues(*config.drValues, episode);
    if (given == nullptr) {
      MOCHI_LOG_ERROR(
          "TaskEnv: the DR values have no episode %lld", static_cast<long long>(episode));
      MOCHI_ERROR_SET(error, "the given DR values have no entry for the episode");
      return {};
    }
    std::set<std::string_view> ours;
    for (DREpisodeEntry const& entry : drawn.values) {
      ours.insert(View(entry.key));
    }
    std::set<std::string_view> theirs;
    for (DREpisodeEntry const& entry : given->values) {
      theirs.insert(View(entry.key));
    }
    if (theirs != ours) {
      std::vector<std::string_view> extra;
      std::set_symmetric_difference(
          theirs.begin(), theirs.end(), ours.begin(), ours.end(), std::back_inserter(extra));
      MOCHI_LOG_ERROR(
          "TaskEnv: episode %lld's DR values %s key %s",
          static_cast<long long>(episode),
          theirs.contains(extra.front()) ? "hold the undeclared" : "lack the",
          std::string{extra.front()}.c_str());
      MOCHI_ERROR_SET(error, "the given DR values do not hold exactly the env's keys");
      return {};
    }
    if (!SameStartup(*given)) {
      MOCHI_LOG_ERROR(
          "TaskEnv: episode %lld's startup DR values are not the env's",
          static_cast<long long>(episode));
      MOCHI_ERROR_SET(error, "the given startup DR values are not the env's");
      return {};
    }
    return *given;
  }

  /* Starts episode `episode` from the task's reset, `restore` frame `frame` of bank episode
     `bankEpisode` when given, as a reset event that comes first would (see TaskEnv::Reset). */
  void ResetEpisode(
      int64_t episode,
      BoundFrames const* restore,
      int64_t bankEpisode,
      int64_t frame,
      Error& error) {
    MOCHI_ERROR_RETURN(error);
    if (depen.on && restore == nullptr && !config.drValues) {
      ResetEpisodeDepenetrated(episode, error);
      return;
    }
    // The reset rule redraws only drawn starts; each draw starts the episode as the first did, its
    // random initial step included.
    int const retries = validityObject != nullptr && restore == nullptr && !config.drValues
        ? config.resetValidity.retries
        : 0;
    bool const wasStarted = started;
    for (int draw = 0; draw <= retries; ++draw) {
      started = wasStarted;
      ResetDraw(episode, draw, restore, bankEpisode, frame, error);
      MOCHI_ERROR_RETURN(error);
      resetDraws = draw + 1;
      if (!Overlapping()) {
        break;
      }
    }
    StartEpisode(error);
    if (!error.IsOK()) {
      ready = false;
    }
  }

  /* ResetEpisode under LabConfig::resetDepenetration: draws until a draw clears, in the fixed order
     hand draw, self check, projection, full check (see ResetDepenetration); self and body redraws
     share the one retries cap. On exhaust the last draw stands, flagged ("count"), or the reset
     fails ("error"). */
  void ResetEpisodeDepenetrated(int64_t episode, Error& error) {
    ResetDepenetration const& rule = depen.rule;
    int const retries = *rule.retries;
    bool const wasStarted = started;
    depen.stats = {};
    depen.stats.minSideCosine = std::numeric_limits<double>::infinity();
    int bodyDraw = 0;
    depen.handDraw = 0;
    depen.active = true;
    for (int attempt = 0; attempt <= retries; ++attempt) {
      started = wasStarted;
      ResetDraw(episode, bodyDraw, nullptr, 0, 0, error);
      if (!error.IsOK()) {
        depen.active = false;
        return;
      }
      depen.stats.draws = attempt + 1;
      depen.stats.iterations += depen.drawIterations;
      depen.stats.projectedDraws += depen.drawIterations > 0 ? 1 : 0;
      if (depen.verdict == 0) {
        break;
      }
      if (attempt == retries) {
        depen.stats.exhausted = true;
        depen.stats.pair = depen.failPair;
        depen.stats.depth = depen.failDepth;
        break;
      }
      if (depen.verdict == 1) {
        ++depen.stats.selfRedraws;
        // A unique index per attempt, so a new body draw never retries the same hand candidates.
        depen.handDraw = attempt + 1;
      } else {
        ++depen.stats.bodyRedraws;
        ++bodyDraw;
        depen.handDraw = 0;
      }
    }
    depen.active = false;
    resetDraws = depen.stats.draws;
    depen.stats.shift = depen.drawShift;
    depen.stats.shiftVector = depen.drawShiftVector;
    depen.stats.bodyDraw = bodyDraw;
    depen.stats.selfAttempt = depen.handDraw;
    DepenetrationMinima(depen.stats.bodyMin, depen.stats.selfMin, error);
    MOCHI_ERROR_RETURN(error);
    if (depen.stats.exhausted && *rule.onExhaust == "error") {
      std::string const message = "reset depenetration exhausted " + std::to_string(retries) +
          " retries: lab '" + std::string{config.metadata.name.c_str()} + "', env seed " +
          std::to_string(config.seed) + ", episode " + std::to_string(episode) + ", pair " +
          depen.stats.pair + ", depth " + std::to_string(depen.stats.depth * 1000.0) + " mm";
      MOCHI_LOG_ERROR("TaskEnv: %s", message.c_str());
      MOCHI_ERROR_SET(error, "reset depenetration exhausted its retries");
      ready = false;
      return;
    }
    StartEpisode(error);
    if (!error.IsOK()) {
      ready = false;
      return;
    }
    ResetDepenetrationStats const& d = depen.stats;
    result.reset = TaskEpisodeResult::ResetRow{
        .draws = d.draws,
        .bodyRedraws = d.bodyRedraws,
        .selfRedraws = d.selfRedraws,
        .bodyDraw = d.bodyDraw,
        .selfAttempt = d.selfAttempt,
        .shift = d.shiftVector,
        .exhausted = d.exhausted,
        .pair = d.pair,
        .depth = d.depth};
  }

  /* For tests (TaskEnv::DepenetrationExactBoxDepth): the exact box test's geometry on the current
     state, at any depth: the deepest counterpart triangle or collision plane inside a box-shaped
     task-object body's box [m], 0 when none. */
  double ExactBoxDepth() const {
    namespace g = depen_geometry;
    double deepest = 0.0;
    for (Depenetration::Body const& body : depen.bodies) {
      if (body.name == "robot" || body.moved->GetType() != ActorType::Rigid) {
        continue;
      }
      Bounds const box = ObjectBounds(*body.moved, {});
      g::V3 center;
      g::V3 half;
      for (int k = 0; k < 3; ++k) {
        center[k] = 0.5 * (box.lo[k] + box.hi[k]);
        half[k] = 0.5 * (box.hi[k] - box.lo[k]);
      }
      TransformRT const bodyFromWorld = Invert(body.moved->GetRootTransform());
      for (ActorHandle const counterpart : depen.counterparts) {
        Actor const* const actor = scene->GetActor(counterpart);
        if (actor->GetSurfaceMesh().coordinates.size() < 3) {
          if (auto const plane = PlaneInFrame(*actor, bodyFromWorld)) {
            deepest =
                std::max(deepest, g::PlaneBoxDepth(center, half, plane->first, plane->second));
          }
          continue;
        }
        g::Mesh const m = AuditMesh(*actor, bodyFromWorld);
        for (auto const& t : m.t) {
          double const depth =
              g::BoxDepth(center, half, m.v[t[0]], m.v[t[1]], m.v[t[2]], 0.0, 1e-6);
          deepest = std::max(deepest, depth);
        }
      }
    }
    return deepest;
  }

  /* For tests (TaskEnv::DepenetrationExactSelfDepth): the exact self test's geometry on the current
     state: the deepest selfLinks pair the scene lets collide [m], 0 when none. */
  double ExactSelfDepth(Error& error) const {
    TransformRT const identity{};
    std::vector<depen_geometry::Mesh> meshes;
    meshes.reserve(depen.selfLinks.size());
    for (ActorHandle const link : depen.selfLinks) {
      meshes.push_back(AuditMesh(*scene->GetActor(link), identity));
    }
    double deepest = 0.0;
    for (std::size_t i = 0; i < depen.selfLinks.size(); ++i) {
      for (std::size_t j = i + 1; j < depen.selfLinks.size(); ++j) {
        bool const enabled =
            scene->IsContactEnabled(depen.selfLinks[i], depen.selfLinks[j], error) ||
            scene->IsContactEnabled(depen.selfLinks[j], depen.selfLinks[i], error);
        MOCHI_ERROR_RETURN(error, 0.0);
        if (!enabled || meshes[i].t.empty() || meshes[j].t.empty()) {
          continue;
        }
        depen_geometry::PairDepth const pd =
            depen_geometry::MeshPairDepth(meshes[i], meshes[j], 5e-5);
        deepest = std::max(deepest, pd.depth);
      }
    }
    return deepest;
  }

  /* A static collision plane counterpart in a frame: a point on it and its unit outward normal,
     from its Mochi plane shape (ScenePlanes) and its root transform; nullopt when the actor is not
     a readable base-scene collision plane. */
  [[nodiscard]] std::optional<std::pair<depen_geometry::V3, depen_geometry::V3>> PlaneInFrame(
      Actor const& actor,
      TransformRT const& frameFromWorld) const {
    if (!actor.IsStatic() || actor.GetColliderType() != ColliderType::Plane) {
      return std::nullopt;
    }
    std::string const name{actor.GetName()};
    auto const it = scenePlanes.find(name.substr(name.find_last_of('/') + 1));
    if (it == scenePlanes.end() || !it->second) {
      return std::nullopt;
    }
    depen_geometry::PlaneShape const& plane = *it->second;
    TransformRT const frameFromActor = frameFromWorld * actor.GetRootTransform();
    auto const at = [&frameFromActor](depen_geometry::V3 const& p) {
      Real3 const q = frameFromActor.TransformPoint(
          Real3{static_cast<real>(p[0]), static_cast<real>(p[1]), static_cast<real>(p[2])});
      return depen_geometry::V3{q[0], q[1], q[2]};
    };
    depen_geometry::V3 const onPlane = depen_geometry::Scale(plane.normal, plane.distance);
    depen_geometry::V3 const point = at(onPlane);
    depen_geometry::V3 const tip = at(depen_geometry::Add(onPlane, plane.normal));
    return std::pair{point, depen_geometry::Sub(tip, point)};
  }

  /* One contact point the depenetration reads: a body against a counterpart, or a self pair. */
  struct DepenContact {
    /// -1 for a self pair, else the body's index.
    int body = -1;
    ActorHandle counterpart{};
    /// Whether the sample point is on the counterpart (actorA = counterpart, actorB = body).
    bool counterpartSide = false;
    double distance = 0.0;
    Real3 normal{};
    double weight = 0.0;
    int sample = 0;
    std::string pair;
  };

  /// The push-through check's threshold on the cosine between a counterpart's mean push and the
  /// direction from it toward the body.

  [[nodiscard]] static bool Among(std::vector<ActorHandle> const& handles, ActorHandle handle) {
    return std::find(handles.begin(), handles.end(), handle) != handles.end();
  }

  /* The depenetration's contact points now, from Mochi's contact query without a step. */
  std::vector<DepenContact> DepenetrationContacts(Error& error) {
    std::vector<std::pair<Actor*, QueryHandle>> queries;
    for (ActorHandle const handle : depen.sampled) {
      Actor* const actor = scene->GetActor(handle);
      Error noSamples;
      QueryHandle const query = actor->RegisterQuery(QueryType::ContactPoints, noSamples);
      if (noSamples.IsOK()) {
        queries.emplace_back(actor, query);
      }
    }
    scene->UpdateQueries(error);
    std::vector<DepenContact> found;
    auto const name = [this](ActorHandle h) { return std::string{scene->GetActor(h)->GetName()}; };
    auto const bodyOf = [this](ActorHandle h) {
      for (std::size_t b = 0; b < depen.bodies.size(); ++b) {
        if (Among(depen.bodies[b].own, h)) {
          return static_cast<int>(b);
        }
      }
      return -1;
    };
    for (auto const& [actor, query] : queries) {
      ActorHandle const own = actor->GetHandle();
      for (ContactPoint const& point : actor->GetContactPointsWorld(error)) {
        if (point.actorA != own) {
          continue; // each point once, from its sampling side
        }
        DepenContact c;
        c.distance = point.distance;
        c.normal = point.normal;
        c.weight = point.intWeight;
        c.sample = point.sampleIndex;
        c.pair = name(point.actorA) + " x " + name(point.actorB);
        int const bodyA = bodyOf(point.actorA);
        int const bodyB = bodyOf(point.actorB);
        if (bodyA >= 0 && Among(depen.counterparts, point.actorB)) {
          c.body = bodyA;
          c.counterpart = point.actorB;
          c.counterpartSide = false;
        } else if (bodyB >= 0 && Among(depen.counterparts, point.actorA)) {
          c.body = bodyB;
          c.counterpart = point.actorA;
          c.counterpartSide = true;
        } else if (
            Among(depen.selfLinks, point.actorA) && Among(depen.selfLinks, point.actorB) &&
            point.actorA != point.actorB) {
          c.body = -1;
        } else {
          continue;
        }
        found.push_back(std::move(c));
      }
    }
    for (auto const& [actor, query] : queries) {
      actor->CancelQuery(query);
    }
    return found;
  }

  /* For tests: the body contacts now, each with its pair, sample index, distance and the direction
     that moves the body out of it. */
  std::vector<DepenetrationContactView> DepenetrationBodyContacts(Error& error) {
    std::vector<DepenetrationContactView> out;
    for (DepenContact const& c : DepenetrationContacts(error)) {
      if (c.body < 0) {
        continue;
      }
      double const sign = c.counterpartSide ? -1.0 : 1.0;
      out.push_back(
          {.pair = c.pair,
           .sample = c.sample,
           .distance = c.distance,
           .out = {sign * c.normal[0], sign * c.normal[1], sign * c.normal[2]}});
    }
    return out;
  }

  /* The deepest body pair and self pair now (+inf without contact). */
  void DepenetrationMinima(double& bodyMin, double& selfMin, Error& error) {
    bodyMin = std::numeric_limits<double>::infinity();
    selfMin = std::numeric_limits<double>::infinity();
    for (DepenContact const& c : DepenetrationContacts(error)) {
      (c.body < 0 ? selfMin : bodyMin) = std::min(c.body < 0 ? selfMin : bodyMin, c.distance);
    }
  }

  /* Whether a counterpart has no surface mesh (an analytic shape such as a plane): its distance
     field is exact at any depth, so body-side samples against it are trusted. */
  [[nodiscard]] bool DepenAnalytic(ActorHandle counterpart) const {
    return scene->GetActor(counterpart)->GetSurfaceMesh().coordinates.size() < 3;
  }

  /* The direction from a counterpart toward a body, for the push-through check: from the
     counterpart's collision-mesh centroid to the body's (its root for the robot), or a collision
     plane's outward normal from its Mochi plane shape. */
  [[nodiscard]] std::array<double, 3> DepenAwayFrom(
      ActorHandle counterpart,
      Depenetration::Body const& body) const {
    Actor const* const actor = scene->GetActor(counterpart);
    auto const centroid = [](Actor const* a) {
      Span<real const> const v = a->GetSurfaceMesh().coordinates;
      Real3 local{0_r, 0_r, 0_r};
      std::size_t const n = v.size() / 3;
      for (std::size_t i = 0; i + 2 < v.size(); i += 3) {
        for (int k = 0; k < 3; ++k) {
          local[k] += v[i + k] / static_cast<real>(n);
        }
      }
      return a->GetRootTransform().TransformPoint(local);
    };
    if (DepenAnalytic(counterpart)) {
      // A collision plane's outward normal, from its Mochi plane shape (bind refuses any other
      // analytic counterpart).
      if (auto const plane = PlaneInFrame(*actor, TransformRT{})) {
        return plane->second;
      }
      return {0.0, 0.0, 0.0};
    }
    Real3 const from = centroid(actor);
    Real3 const to = body.name == "robot" || body.moved->GetSurfaceMesh().coordinates.size() < 3
        ? body.moved->GetRootTransform().GetTranslation()
        : centroid(body.moved);
    return {to[0] - from[0], to[1] - from[1], to[2] - from[2]};
  }

  /* The maxDepth of a counterpart seen only from the body's side: the smallest depth over every
     glob that matches its name or its last path component (independent of the map's order), 0
     without a matching glob. */
  [[nodiscard]] double DepenMaxDepth(ActorHandle counterpart) const {
    std::string const name{scene->GetActor(counterpart)->GetName()};
    std::string const leaf = name.substr(name.find_last_of('/') + 1);
    std::optional<double> smallest;
    for (auto const& [glob, depth] : *depen.rule.maxDepth) {
      if (dr::GlobMatch(glob, name) || dr::GlobMatch(glob, leaf)) {
        smallest = smallest ? std::min(*smallest, depth) : depth;
      }
    }
    return smallest.value_or(0.0);
  }

  /* The depenetration's part of BeginEpisode, after the reset DR: the self check, the projection,
     the full check; sets depen.verdict. */
  void DepenetrateAfterDR(Error& error) {
    ResetDepenetration const& rule = depen.rule;
    double const trigger = *rule.trigger;
    double const margin = *rule.margin;
    double const tolerance = margin - trigger;
    depen.verdict = 0;
    depen.failPair.clear();
    depen.failDepth = 0.0;
    depen.drawShift = 0.0;
    depen.drawShiftVector = {0.0, 0.0, 0.0};
    depen.drawIterations = 0;
    auto const fail = [this](int verdict, DepenContact const& c) {
      depen.verdict = verdict;
      depen.failPair = c.pair;
      depen.failDepth = c.distance;
    };
    // A projection stop always fails the draw, naming its deepest pair or, failing that, the body.
    auto const stop =
        [this, &fail](
            std::optional<DepenContact> const& worst, std::string const& body, int& counter) {
          ++counter;
          if (worst) {
            fail(2, *worst);
          } else {
            depen.verdict = 2;
            depen.failPair = body + " (projection stopped)";
            depen.failDepth = 0.0;
          }
        };
    // Self check: a self pair below the margin redraws the hand draw.
    std::vector<DepenContact> contacts = DepenetrationContacts(error);
    MOCHI_ERROR_RETURN(error);
    for (DepenContact const& c : contacts) {
      if (c.body < 0 && c.distance < tolerance &&
          (depen.verdict == 0 || c.distance < depen.failDepth)) {
        fail(1, c);
      }
    }
    // Exact self check (selfExact "mesh"): a filter-allowed selfLinks pair deeper than the trigger
    // (triangle-triangle, then the depth inside the other closed mesh) redraws the hand draw. The
    // projection moves bodies rigidly, not the hand's links, so this is also the full check's
    // answer for these pairs.
    if (depen.verdict == 0 && *rule.selfExact == "mesh") {
      TransformRT const identity{};
      std::vector<std::optional<depen_geometry::Mesh>> meshes(depen.selfLinks.size());
      auto const mesh = [&](int i) -> depen_geometry::Mesh const& {
        if (!meshes[i]) {
          meshes[i] = AuditMesh(*scene->GetActor(depen.selfLinks[i]), identity);
        }
        return *meshes[i];
      };
      for (auto const& [i, j] : depen.selfMeshPairs) {
        depen_geometry::PairDepth const pd = depen_geometry::MeshPairDepth(mesh(i), mesh(j), 5e-5);
        if (pd.intersects && pd.depth > trigger) {
          ++depen.stats.selfMeshStops;
          depen.verdict = 1;
          depen.failPair = std::string{scene->GetActor(depen.selfLinks[i])->GetName()} + "|" +
              std::string{scene->GetActor(depen.selfLinks[j])->GetName()} + " (exact mesh)";
          depen.failDepth = -pd.depth;
          break;
        }
      }
    }
    if (depen.verdict != 0) {
      return;
    }
    // Projection, body by body.
    std::vector<double> shift(depen.bodies.size(), 0.0);
    // The projection's bookkeeping, on every way out once a body may have moved: the draw's
    // shift is what was applied, and a moved task object's reset pose is where the projection
    // left it (ResetPoseFromBase, the displacement features), so a stopped draw kept on exhaust
    // starts from a consistent pose.
    auto const settle = [this, &shift]() {
      for (double const s : shift) {
        depen.drawShift += s;
      }
      if (depen.drawShift > 0.0) {
        for (TaskObject& object : objects) {
          for (Depenetration::Body const& body : depen.bodies) {
            if (!object.actors.empty() && object.actors.front() == body.moved) {
              object.resetWorld = WorldFromObject(object);
            }
          }
        }
      }
    };
    for (int iteration = 0; iteration < *rule.maxIterations; ++iteration) {
      bool moved = false;
      for (std::size_t b = 0; b < depen.bodies.size(); ++b) {
        Depenetration::Body const& body = depen.bodies[b];
        // Per counterpart: counterpart-side samples give the push; body-side samples only when the
        // counterpart has none, within its maxDepth.
        std::map<ActorHandle, bool> hasCounterpartSide;
        double deepest = std::numeric_limits<double>::infinity();
        for (DepenContact const& c : contacts) {
          if (c.body != static_cast<int>(b)) {
            continue;
          }
          deepest = std::min(deepest, c.distance);
          hasCounterpartSide[c.counterpart] =
              hasCounterpartSide[c.counterpart] || c.counterpartSide;
        }
        // Every iteration: act only on an overlap deeper than the tolerance (margin - trigger), so
        // resting contact a hair below the margin is never micro-moved.
        if (!(deepest < tolerance)) {
          continue;
        }
        std::array<double, 3> sum{0.0, 0.0, 0.0};
        double weights = 0.0;
        double deepestResidual = 0.0;
        std::array<double, 3> deepestDirection{0.0, 0.0, 0.0};
        std::map<ActorHandle, std::array<double, 3>> pushes;
        bool untrusted = false;
        std::optional<DepenContact> worst;
        // Sample areas as weights, or uniform weights for the body if any sample has none (no
        // mixing of units).
        bool uniform = false;
        for (DepenContact const& c : contacts) {
          if (c.body == static_cast<int>(b) && c.distance < margin && !(c.weight > 0.0)) {
            uniform = true;
          }
        }
        for (DepenContact const& c : contacts) {
          if (c.body != static_cast<int>(b) || !(c.distance < margin)) {
            continue;
          }
          if (c.counterpartSide != hasCounterpartSide[c.counterpart]) {
            continue;
          }
          if (!c.counterpartSide && !DepenAnalytic(c.counterpart) &&
              -c.distance > DepenMaxDepth(c.counterpart)) {
            untrusted = true;
            worst = c;
          }
          double const residual = margin - c.distance;
          double const w = uniform ? 1.0 : c.weight;
          double const sideSign = c.counterpartSide ? -1.0 : 1.0;
          std::array<double, 3> const u{
              sideSign * c.normal[0], sideSign * c.normal[1], sideSign * c.normal[2]};
          for (int k = 0; k < 3; ++k) {
            sum[k] += w * residual * u[k];
            pushes[c.counterpart][k] += w * u[k];
          }
          weights += w;
          if (residual > deepestResidual) {
            deepestResidual = residual;
            deepestDirection = u;
            if (!untrusted) {
              worst = c;
            }
          }
        }
        if (untrusted) {
          stop(worst, body.name, depen.stats.maxDepthStops);
          settle();
          return;
        }
        if (weights == 0.0 || deepestResidual <= 0.0) {
          continue;
        }
        std::array<double, 3> move{sum[0] / weights, sum[1] / weights, sum[2] / weights};
        double const along = move[0] * deepestDirection[0] + move[1] * deepestDirection[1] +
            move[2] * deepestDirection[2];
        double const length = std::sqrt(move[0] * move[0] + move[1] * move[1] + move[2] * move[2]);
        double meanResidual = 0.0;
        for (DepenContact const& c : contacts) {
          if (c.body == static_cast<int>(b) && c.distance < margin &&
              c.counterpartSide == hasCounterpartSide[c.counterpart]) {
            meanResidual += (uniform ? 1.0 : c.weight) * (margin - c.distance);
          }
        }
        meanResidual /= weights;
        // Pinch: the pushes cancel (the mean push is under a tenth of the mean residual), or the
        // mean push does not move the deepest sample out.
        if (!(along > 1e-9) || length < 0.1 * meanResidual) {
          stop(worst, body.name, depen.stats.pinchStops);
          settle();
          return;
        }
        double const alpha = deepestResidual / along;
        for (double& v : move) {
          v *= alpha;
        }
        double const moveLength = alpha * length;
        // Counted in shift[b] only once applied (after the push-through check).
        double const shifted = shift[b] + moveLength;
        if (shifted > *rule.maxShift) {
          stop(worst, body.name, depen.stats.maxShiftStops);
          settle();
          return;
        }
        // Push-through check, from the first iteration on: each contacted counterpart's mean push
        // points from the counterpart toward the body (centroid to centroid), or along an analytic
        // counterpart's (plane's) normal.
        TransformRT const root = body.moved->GetRootTransform();
        for (auto const& [counterpart, push] : pushes) {
          std::array<double, 3> const toward = DepenAwayFrom(counterpart, body);
          double const side = push[0] * toward[0] + push[1] * toward[1] + push[2] * toward[2];
          double const norms =
              std::sqrt(push[0] * push[0] + push[1] * push[1] + push[2] * push[2]) *
              std::sqrt(toward[0] * toward[0] + toward[1] * toward[1] + toward[2] * toward[2]);
          double const cosine = norms > 0.0 ? side / norms : 0.0;
          // Clearly toward the body passes; clearly away is a push-through; near zero is uncertain.
          // Both of the latter redraw, counted apart; neither ever passes.
          double const tau = *rule.tau;
          depen.stats.minSideCosine = std::min(depen.stats.minSideCosine, cosine);
          if (!(cosine > tau)) {
            stop(
                worst,
                body.name,
                cosine < -tau ? depen.stats.pushThroughStops : depen.stats.uncertainSideStops);
            settle();
            return;
          }
        }
        Real3 position = root.GetTranslation();
        for (int k = 0; k < 3; ++k) {
          position[k] += static_cast<real>(move[k]);
          depen.drawShiftVector[k] += move[k];
        }
        body.moved->SetRootTransform(TransformRT{root.GetRotation(), position}, error);
        if (body.moved->GetType() == ActorType::Rigid) {
          body.moved->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
        }
        MOCHI_ERROR_RETURN(error);
        shift[b] = shifted;
        moved = true;
      }
      if (!moved) {
        break;
      }
      ++depen.drawIterations;
      contacts = DepenetrationContacts(error);
      MOCHI_ERROR_RETURN(error);
    }
    settle();
    // Full check: every body and self pair within the tolerance; counterpart-side samples at the
    // margin.
    for (DepenContact const& c : contacts) {
      bool const bad = c.distance < tolerance;
      if (bad && (depen.verdict == 0 || c.distance < depen.failDepth)) {
        fail(c.body < 0 ? 1 : 2, c);
      }
    }
    // Exact triangle test (bodyExact "box"): any counterpart triangle meeting a box body's exact
    // box shrunk by the trigger fails the draw; it sees thin unsampled parts and edges poking
    // between the body's samples, which the contacts miss.
    if (depen.verdict == 0 && *rule.bodyExact == "box") {
      namespace g = depen_geometry;
      for (Depenetration::Body const& body : depen.bodies) {
        Bounds const box = ObjectBounds(*body.moved, {});
        g::V3 center;
        g::V3 half;
        g::V3 shrunk;
        for (int k = 0; k < 3; ++k) {
          center[k] = 0.5 * (box.lo[k] + box.hi[k]);
          half[k] = 0.5 * (box.hi[k] - box.lo[k]);
          shrunk[k] = half[k] - trigger;
        }
        TransformRT const bodyFromWorld = Invert(body.moved->GetRootTransform());
        double deepest = -1.0;
        std::string deepestName;
        for (ActorHandle const counterpart : depen.counterparts) {
          Actor const* const actor = scene->GetActor(counterpart);
          if (actor->GetSurfaceMesh().coordinates.size() < 3) {
            if (actor->GetColliderType() == ColliderType::None) {
              continue; // a frame link: no collision geometry
            }
            // A collision plane (bind refuses any other meshless collider under box): the deepest
            // box corner below it, from its Mochi plane shape.
            if (auto const plane = PlaneInFrame(*actor, bodyFromWorld)) {
              double const below = g::PlaneBoxDepth(center, half, plane->first, plane->second);
              if (below > trigger && below > deepest) {
                deepest = below;
                deepestName = std::string{actor->GetName()};
              }
            }
            continue;
          }
          g::Mesh const m = AuditMesh(*actor, bodyFromWorld);
          for (auto const& t : m.t) {
            g::V3 const& a = m.v[t[0]];
            g::V3 const& b = m.v[t[1]];
            g::V3 const& c = m.v[t[2]];
            bool outside = false;
            for (int k = 0; k < 3 && !outside; ++k) {
              double const lo = std::min({a[k], b[k], c[k]}) - center[k];
              double const hi = std::max({a[k], b[k], c[k]}) - center[k];
              outside = lo > shrunk[k] || hi < -shrunk[k];
            }
            if (outside || !g::TriBoxOverlap(center, shrunk, a, b, c)) {
              continue;
            }
            double const depth = g::BoxDepth(center, half, a, b, c, trigger, 1e-5);
            if (depth > deepest) {
              deepest = depth;
              deepestName = std::string{actor->GetName()};
            }
          }
        }
        if (deepest >= 0.0) {
          ++depen.stats.boxStops;
          depen.verdict = 2;
          depen.failPair = deepestName + " inside " + body.name + " (exact)";
          depen.failDepth = -deepest;
          break;
        }
      }
    }
    // A self pair found only after the projection still redraws the bodies (the order is fixed).
    // The projection moves bodies rigidly, so this should never happen: counted as a canary for a
    // stale query.
    if (depen.verdict == 1) {
      depen.verdict = 2;
      ++depen.stats.selfAfterProjection;
    }
  }

  /* Whether the reset rule refuses the robot's and the object's poses now (see ResetValidity). */
  [[nodiscard]] bool Overlapping() const {
    return validityObject != nullptr &&
        Overlaps(*validityObject, validityBounds, validityLinks, config.resetValidity.depth);
  }

  /* One draw of ResetEpisode: the episode's values with draw `draw`'s pose-class offsets. */
  void ResetDraw(
      int64_t episode,
      int draw,
      BoundFrames const* restore,
      int64_t bankEpisode,
      int64_t frame,
      Error& error) {
    ready = false;
    DREpisode values = EpisodeValues(episode, error, draw, depen.active ? depen.handDraw : 0);
    uint64_t const seed = ParseSeed(View(values.episodeSeed), error);
    MOCHI_ERROR_RETURN(error);
    stationAlpha = DrawStationAlpha(seed);
    DynamicArray<ResolvedSpawn> const resolved =
        ResolveResetState(task, values.values, EpisodeWorldFromTask(), error);
    MOCHI_ERROR_RETURN(error);
    scene->RestoreState(*baseline, /*releaseImmediately*/ false, error);
    MOCHI_ERROR_RETURN(error);
    MoveMounts(seed, error);
    MOCHI_ERROR_RETURN(error);
    ResetControllers();
    for (ResolvedSpawn const& spawn : resolved) {
      for (TaskObject& object : objects) {
        if (object.name != spawn.name.c_str()) {
          continue;
        }
        object.resetWorld = ObjectAt(object, spawn.worldFromSpawn);
        for (std::size_t a = 0; a < object.actors.size(); ++a) {
          Actor* const actor = object.actors[a];
          if (actor->IsStatic()) {
            if (stationBounds[0]) {
              // A moved static actor gets there during the next step: without velocity.
              actor->SetRootTransform(spawn.worldFromSpawn * object.spawnFromActor[a], error);
              actor->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
            }
            continue;
          }
          actor->SetRootTransform(spawn.worldFromSpawn * object.spawnFromActor[a], error);
          // The baseline holds whatever velocity the construction settle left the object with.
          if (actor->GetType() == ActorType::Rigid) {
            actor->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
          }
        }
      }
    }
    MOCHI_ERROR_RETURN(error);
    BeginEpisode(episode, seed, values, restore, bankEpisode, frame, error);
    MOCHI_ERROR_RETURN(error);
    episodeValues = std::move(values);
    ready = true;
  }

  /* Binds `bank` to the scene for restores (see BindContext::Frames), or returns nothing with
     `error` set. Checks every frame's joint positions once in a process, or with `frame` (bank
     episode, frame) only that frame's. */
  std::optional<BoundFrames> BindBank(
      std::shared_ptr<superdex::recorder::FrameBank const> bank,
      std::optional<std::pair<int64_t, int64_t>> frame,
      std::string& error) const {
    if (units.size() > 1) {
      error = "a lab of several slots restores no frame banks yet";
      return std::nullopt;
    }
    Error status;
    std::unique_ptr<superdex::recorder::EpisodeRestorer> restorer =
        superdex::recorder::EpisodeRestorer::Create(*scene, bank, status);
    if (!status.IsOK()) {
      error = std::string{"the frame bank does not fit the scene: "} + status.GetDescription();
      return std::nullopt;
    }
    std::vector<superdex::recorder::RecordedActor> const& bound = restorer->GetActors();
    auto const boundIndex = [&bound](Actor const* actor) {
      auto const found = std::find_if(bound.begin(), bound.end(), [actor](auto const& recorded) {
        return recorded.handle == actor->GetHandle();
      });
      return found == bound.end() ? -1 : static_cast<int32_t>(found - bound.begin());
    };
    for (Actor const* actor : RequiredActors()) {
      if (boundIndex(actor) < 0) {
        error = std::string{"the frame bank does not restore "} + actor->GetName();
        return std::nullopt;
      }
    }
    int32_t const robotActor = boundIndex(robot);
    std::vector<real> target;
    for (superdex::recorder::BankEpisode const& episode : bank->episodes) {
      for (std::size_t c = 0; c < controllers->Controllers().size(); ++c) {
        if (!ReadTarget(episode, robotActor, c, 0, target)) {
          error = "the frame bank records no target of the kind controller " +
              controllers->Controllers()[c].name + " takes";
          return std::nullopt;
        }
      }
    }
    if (frame) {
      if (!CheckJoints(*bank, bound, frame->first, frame->second, error)) {
        return std::nullopt;
      }
    } else {
      bool const checked = CheckedBanks().Mutate([&bank](auto& banks) {
        std::erase_if(banks, [](auto const& b) { return b.expired(); });
        return std::any_of(
            banks.begin(), banks.end(), [&bank](auto const& b) { return b.lock() == bank; });
      });
      if (!checked) {
        if (!CheckJoints(*bank, bound, -1, -1, error)) {
          return std::nullopt;
        }
        CheckedBanks().Mutate([&bank](auto& banks) { banks.push_back(bank); });
      }
    }
    std::vector<int32_t> heldActors;
    for (HeldBot const& bot : held) {
      heldActors.push_back(boundIndex(bot.controllers->Robot()));
    }
    return BoundFrames{
        .bank = std::move(bank),
        .restorer = std::move(restorer),
        .robotActor = robotActor,
        .heldActors = std::move(heldActors)};
  }

  /* Writes controller `c`'s recorded target at frame `frame` of bank episode `episode` into
     `target` as its input (a pose with w >= 0): the target fields of its input's kind (see
     BindContext::Frames) of the bank controller of its name on robot actor `robotActor`. False
     when the episode holds no such fields. */
  bool ReadTarget(
      superdex::recorder::BankEpisode const& episode,
      int32_t robotActor,
      std::size_t c,
      std::size_t frame,
      std::vector<real>& target) const {
    // A diff_ik filter's arm takes the recorded pose target of its TCP.
    return ReadTarget(
        *controllers,
        episode,
        robotActor,
        c,
        frame,
        target,
        static_cast<int>(c) == ikArm ? kPose : std::string_view{});
  }

  /* ReadTarget for controller `c` of `from`, a held bot's controllers or the robot's, read as
     input kind `kind` (default: the controller's own). */
  static bool ReadTarget(
      RobotControllers const& from,
      superdex::recorder::BankEpisode const& episode,
      int32_t robotActor,
      std::size_t c,
      std::size_t frame,
      std::vector<real>& target,
      std::string_view kind = {}) {
    RobotControllers::Controller const& controller = from.Controllers()[c];
    std::string_view const inputKind = kind.empty() ? std::string_view{controller.kind} : kind;
    auto const* const recorded = std::find_if(
        episode.controllers.begin(), episode.controllers.end(), [&](auto const& candidate) {
          return candidate.robotActor == robotActor &&
              std::string_view{candidate.id} == controller.name;
        });
    std::size_t const frames = episode.frames.size();
    // Appends field `name` at `frame`, at `dofs` or whole; false unless it is `width` wide.
    auto const append =
        [&](std::string_view name, std::size_t width, std::vector<int> const* dofs) {
          if (recorded == episode.controllers.end()) {
            return false;
          }
          auto const* const field = std::find_if(
              recorded->targets.begin(), recorded->targets.end(), [name](auto const& candidate) {
                return std::string_view{candidate.name} == name;
              });
          auto const fieldWidth =
              static_cast<std::size_t>(field == recorded->targets.end() ? 0 : field->width);
          if (fieldWidth != width || field->values.size() != width * frames) {
            return false;
          }
          real const* const values = field->values.data() + frame * fieldWidth;
          if (dofs == nullptr) {
            target.insert(target.end(), values, values + width);
          } else {
            for (int const dof : *dofs) {
              target.push_back(values[dof]);
            }
          }
          return true;
        };
    target.clear();
    if (inputKind == kPose) {
      if (!append(kTargetTranslationField, 3, nullptr) ||
          !append(kTargetQuaternionField, 4, nullptr)) {
        return false;
      }
      if (target[6] < 0) {
        std::transform(target.begin() + 3, target.end(), target.begin() + 3, std::negate<>{});
      }
      return true;
    }
    if (inputKind == kClosure) {
      return append(kClosureTargetField, 1, nullptr);
    }
    // Recorded for every robot DOF, as BASIC_JSC_PD records it; a reference input's rates and
    // efforts are zero.
    if (!append(
            kJointPositionTargetField,
            static_cast<std::size_t>(from.Robot()->GetNumDofs()),
            &controller.dofs)) {
      return false;
    }
    target.resize(controller.width, 0_r);
    return true;
  }

  /* The actors every frame bank must restore: the robot and the dynamic task objects'. */
  std::vector<Actor const*> RequiredActors() const {
    std::vector<Actor const*> required{robot};
    for (TaskObject const& object : objects) {
      for (Actor const* actor : object.actors) {
        if (!actor->IsStatic()) {
          required.push_back(actor);
        }
      }
    }
    return required;
  }

  /* Checks that each joint position `bank` records lies within its DOF's limits, kJointLimitSlack
     beyond them: at frame `frame` of episode `episode`, or every frame when `episode` is -1. */
  bool CheckJoints(
      superdex::recorder::FrameBank const& bank,
      std::vector<superdex::recorder::RecordedActor> const& bound,
      int64_t episode,
      int64_t frame,
      std::string& error) const {
    for (std::size_t a = 0; a < bound.size(); ++a) {
      Actor const* const actor = scene->GetActor(bound[a].handle);
      if (bound[a].type != ActorType::Articulated || bound[a].isStatic) {
        continue;
      }
      auto const dofs = static_cast<std::size_t>(actor->GetNumDofs());
      std::vector<Real2> limits(dofs);
      actor->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
      std::size_t const firstEpisode = episode < 0 ? 0 : static_cast<std::size_t>(episode);
      std::size_t const endEpisode = episode < 0 ? bank.episodes.size() : firstEpisode + 1;
      for (std::size_t e = firstEpisode; e < endEpisode; ++e) {
        auto const& joints = bank.episodes[e].actors[a].jointPositions;
        std::size_t const first = episode < 0 ? 0 : static_cast<std::size_t>(frame) * dofs;
        std::size_t const end = episode < 0 ? joints.size() : first + dofs;
        for (std::size_t i = first; i < end; ++i) {
          Real2 const& limit = limits[i % dofs];
          double const q = joints[i];
          if (limit[0] <= limit[1] &&
              (q < limit[0] - kJointLimitSlack || q > limit[1] + kJointLimitSlack)) {
            std::array<char, 160> text{};
            std::snprintf(
                text.data(),
                text.size(),
                " DOF %zu at bank episode %zu, frame %zu is %g, beyond [%g, %g]",
                i % dofs,
                e,
                i / dofs,
                q,
                static_cast<double>(limit[0]),
                static_cast<double>(limit[1]));
            error = std::string{"the frame bank's "} + actor->GetName() + text.data();
            return false;
          }
        }
      }
    }
    return true;
  }

  /* Warns, once per bank in a process, when episode `episode` of `bank` was recorded with other
     startup DR values than the env's (its names::kDrValuesProperty), or with values it cannot
     read. */
  void WarnOfOtherStartupDr(
      std::shared_ptr<superdex::recorder::FrameBank const> const& bank,
      int64_t episode) {
    auto const warned = [&bank](std::vector<WarnedBank>& banks) {
      std::erase_if(banks, [](WarnedBank const& b) { return b.owned && b.owner.expired(); });
      return std::any_of(banks.begin(), banks.end(), [&bank](WarnedBank const& b) {
        return b.bank == bank.get();
      });
    };
    if (WarnedBanks().Mutate(warned)) {
      return;
    }
    auto const& properties = bank->episodes[episode].properties;
    auto const* const found =
        std::find_if(properties.begin(), properties.end(), [](auto const& property) {
          return std::string_view{property.key} == names::kDrValuesProperty;
        });
    if (found == properties.end()) {
      return;
    }
    DREpisode recorded;
    bool const readable = SReflect::FromJsonString(recorded, std::string{found->value});
    if (readable && SameStartup(recorded)) {
      return;
    }
    bool const first = WarnedBanks().Mutate([&](std::vector<WarnedBank>& banks) {
      if (warned(banks)) {
        return false;
      }
      banks.push_back({bank.get(), bank, bank.use_count() > 0});
      return true;
    });
    if (first && readable) {
      MOCHI_LOG_WARNING(
          "TaskEnv: frame bank episode %lld was recorded with other startup DR values than this "
          "env's (expectDifferentDr silences this)",
          static_cast<long long>(episode));
    } else if (first) {
      MOCHI_LOG_WARNING(
          "TaskEnv: frame bank episode %lld has DR values this env cannot read",
          static_cast<long long>(episode));
    }
  }

  /* Puts the scene in frame `frame` of bank episode `episode` of a bound bank (see
     StepContext::Restore). */
  void RestoreFrame(BoundFrames const& bound, int64_t episode, int64_t frame, Error& error) {
    MOCHI_ERROR_RETURN(error);
    auto const& episodes = bound.bank->episodes;
    if (episode < 0 || std::cmp_greater_equal(episode, episodes.size()) || frame < 0 ||
        std::cmp_greater_equal(frame, episodes[episode].frames.size())) {
      MOCHI_LOG_ERROR(
          "TaskEnv: episode %lld, frame %lld is not one of the bank's",
          static_cast<long long>(episode),
          static_cast<long long>(frame));
      MOCHI_ERROR_SET(error, "the frame is not in the bank");
      return;
    }
    if (!bound.expectDifferentDr) {
      WarnOfOtherStartupDr(bound.bank, episode);
    }
    auto const e = static_cast<std::size_t>(episode);
    auto const f = static_cast<std::size_t>(frame);
    bound.restorer->RestoreFrame(e, f, error);
    MOCHI_ERROR_RETURN(error);
    for (TaskObject& object : objects) {
      object.resetWorld = WorldFromObject(object);
      SignAsBanked(object, bound.bank->episodes[e], f);
    }
    RestartCriteriaProgress();
    ResetControllers();
    SetInitialInputs();
    // Nothing steps: the next decision's control applies the inputs, as after any reset.
    std::vector<real> target;
    std::vector<real> const recordedOffsets = RecordedOffsets(episodes[e]);
    for (std::size_t c = 0; c < inputs.size(); ++c) {
      if (ReadTarget(episodes[e], bound.robotActor, c, f, target) &&
          std::all_of(target.begin(), target.end(), [](real v) { return std::isfinite(v); })) {
        ShiftRecordedTarget(c, recordedOffsets, target);
        inputs[c] = target;
      }
    }
    // A held bot the bank restores holds its recorded targets; else where the restore left it.
    for (std::size_t h = 0; h < held.size(); ++h) {
      HeldBot& bot = held[h];
      for (std::size_t c = 0; c < bot.inputs.size() && bound.heldActors[h] >= 0; ++c) {
        if (ReadTarget(*bot.controllers, episodes[e], bound.heldActors[h], c, f, target) &&
            std::all_of(target.begin(), target.end(), [](real v) { return std::isfinite(v); })) {
          bot.inputs[c] = target;
        }
      }
    }
    inputsRestored = true;
    bankRestored = true;
    restoredGravity = RecordedGravity(episodes[e]);
    restoredSkipPoseDr = bound.skipPoseDr;
    ResetActions();
  }

  /* `episode`'s recorded encoder offsets (names::kEncoderOffsetsProperty) by robot DOF, NaN for a
     DOF whose joint it does not name; empty when it has none or cannot be read. */
  std::vector<real> RecordedOffsets(superdex::recorder::BankEpisode const& episode) const {
    for (superdex::recorder::BankProperty const& property : episode.properties) {
      if (std::string_view{property.key} != names::kEncoderOffsetsProperty) {
        continue;
      }
      picojson::value json;
      std::string const text{property.value};
      std::string parsed;
      picojson::parse(json, text.begin(), text.end(), &parsed);
      if (!parsed.empty() || !json.is<picojson::object>()) {
        return {};
      }
      auto const& joints = json.get<picojson::object>();
      Error status;
      ArticulatedShapeInfo const shape = robot->GetArticulatedShapeInfo(status);
      std::vector<real> offsets(
          static_cast<std::size_t>(robot->GetNumDofs()), std::numeric_limits<real>::quiet_NaN());
      std::size_t const count = std::min(shape.jointNames.size(), shape.dofInfo.size());
      for (std::size_t j = 0; status.IsOK() && j < count; ++j) {
        auto const found = joints.find(std::string{std::string_view{shape.jointNames[j]}});
        if (found == joints.end() || !found->second.is<picojson::array>()) {
          continue;
        }
        auto const& values = found->second.get<picojson::array>();
        ArticulatedDofInfo const& info = shape.dofInfo[j];
        for (int i = 0; i < info.GetSize() && std::cmp_less(i, values.size()); ++i) {
          if (values[i].is<double>()) {
            offsets[static_cast<std::size_t>(info.offset) + static_cast<std::size_t>(i)] =
                static_cast<real>(values[i].get<double>());
          }
        }
      }
      return offsets;
    }
    return {};
  }

  /* Shifts controller `c`'s recorded joint target by this episode's encoder offsets less the
     recording's (`recorded`, see RecordedOffsets; empty for none): the recorded target was in the
     recording's measured frame, so the same physical target reads that much more now. A pose
     input's target stays as recorded. */
  void ShiftRecordedTarget(
      std::size_t c,
      std::vector<real> const& recorded,
      std::vector<real>& target) const {
    if (recorded.empty()) {
      return;
    }
    RobotControllers::Controller const& controller = controllers->Controllers()[c];
    bool const joints = controller.kind == kJointPositions || controller.kind == kJointReference;
    for (std::size_t i = 0; i < controller.dofs.size(); ++i) {
      auto const dof = static_cast<std::size_t>(controller.dofs[i]);
      real const delta = dof < recorded.size() && !std::isnan(recorded[dof])
          ? controllers->MeasurementOffset(controller.dofs[i]) - recorded[dof]
          : 0_r;
      if (delta == 0_r) {
        continue;
      }
      if (!joints) {
        MOCHI_LOG_WARNING_ONCE(
            "TaskEnv: a frame bank restore keeps a pose input's recorded target although its "
            "encoder offsets differ from the recording's");
        return;
      }
      if (i < target.size()) {
        target[i] += delta;
      }
    }
  }

  /* `episode`'s recorded gravity (names::kGravityProperty), or empty when it has none. */
  static std::optional<Real3> RecordedGravity(superdex::recorder::BankEpisode const& episode) {
    for (superdex::recorder::BankProperty const& property : episode.properties) {
      if (std::string_view{property.key} != names::kGravityProperty) {
        continue;
      }
      picojson::value json;
      std::string const text{property.value};
      std::string parsed;
      picojson::parse(json, text.begin(), text.end(), &parsed);
      if (!parsed.empty() || !json.is<picojson::array>() ||
          json.get<picojson::array>().size() != 3) {
        return std::nullopt;
      }
      Real3 gravity{};
      for (int i = 0; i < 3; ++i) {
        picojson::value const& v = json.get<picojson::array>()[i];
        if (!v.is<double>() || !std::isfinite(v.get<double>())) {
          return std::nullopt;
        }
        gravity[i] = static_cast<real>(v.get<double>());
      }
      return gravity;
    }
    return std::nullopt;
  }

  /* Starts episode `episode`, whose draws follow `seed`, from the scene's current state, the tail
     of every reset (see TaskEnv): the reset events (after `restore` frame `frame` of a bank, when
     given), the reset DR `values`, the controllers' initial inputs unless a restore set them, then
     the commands. */
  void BeginEpisode(
      int64_t episode,
      uint64_t seed,
      DREpisode const& values,
      BoundFrames const* restore,
      int64_t bankEpisode,
      int64_t frame,
      Error& error) {
    for (TaskObject& object : objects) {
      if (object.supported) {
        object.actors.front()->ClearExternalForces();
        object.supported = false;
      }
    }
    result = {};
    newtonMaxIter = scene->GetSolverParams().nonLinearSolver.maxIter;
    rejectedEffect.clear();
    result.episode = episode;
    episodeSeed = seed;
    result.steps =
        started || !config.randomInitialStep ? 0 : RandomInitialStep(episodeSeed, maxSteps);
    started = true;
    inputsRestored = false;
    bankRestored = false;
    restoredGravity.reset();
    restoredSkipPoseDr = false;
    std::fill(lastAction.begin(), lastAction.end(), 0.0f);
    std::fill(previousAction.begin(), previousAction.end(), 0.0f);
    step = 0;
    if (gravityChanged) {
      scene->SetGravity(gravity);
      gravityChanged = false;
    }
    StartCriteria();
    // The episode's encoder offsets before anything reads the joints: a restore and the reset
    // events reset the controllers and take their inputs from the readings.
    randomizer->ApplyResetOf(values, {kMeasurementFields.data(), kMeasurementFields.size()}, error);
    MOCHI_ERROR_RETURN(error);
    if (restore != nullptr) {
      RestoreFrame(*restore, bankEpisode, frame, error);
    }
    components->ResetEvents(error);
    MOCHI_ERROR_RETURN(error);
    // After the custom resets, so every reset path writes the same physics.
    ApplyDR(values, error);
    MOCHI_ERROR_RETURN(error);
    // Reset depenetration: after the reset DR (the hand's start joints are final), before anything
    // takes the start state (see ResetDepenetration).
    if (depen.active) {
      DepenetrateAfterDR(error);
      MOCHI_ERROR_RETURN(error);
    }
    // After the reset events and DR, so a pose input holds the tool where the reset left it.
    if (!inputsRestored) {
      SetInitialInputs();
    }
    components->ResetCommands(error);
    MOCHI_ERROR_RETURN(error);
    // A reset event may set the gravity (palm_tilt), after the controllers' Reset read it.
    for (RobotUnit* unit : units) {
      unit->controllers->RefreshGravity();
    }
    terms->Reset();
    // As mjlab after a reset: the commands' compute once, advancing no time.
    components->Update(0.0, error);
    MOCHI_ERROR_RETURN(error);
    ResetActions();
  }

  /* Ends a reset after its last draw: settles the scene (see SettleAfterReset), then takes the
     episode's start poses, starts the measurement graph and samples its first observation and
     record. */
  void StartEpisode(Error& error) {
    SettleAfterReset(error);
    MOCHI_ERROR_RETURN(error);
    StartMeasurements(error);
    MOCHI_ERROR_RETURN(error);
    for (std::unique_ptr<StartPose> const& start : startPoses) {
      start->value = start->pose();
    }
    ClearLimits(error);
    MOCHI_ERROR_RETURN(error);
    ReadRecords();
    observationGraph.SetEpisodeSeed(episodeSeed);
    observationGraph.Reset(error);
    SampleObservations(error);
    MOCHI_ERROR_RETURN(error);
    SnapshotRecord();
    if (StateBoundsOn()) {
      ObjectPositions(objectStarts);
    }
  }

  /* Unless the reset restored a frame, runs LabConfig::resetSettleSteps control steps of zero
     action through the action path, each settle step drawing as its own, then starts the
     controllers, their inputs, the action filters and the task's criteria again from the settled
     scene, and runs the components' Settled. */
  /* Counts the last physics step's solve in the episode's SolverEpisodeStats. */
  void CountSolverStep() {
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

  void SettleAfterReset(Error& error) {
    if (config.resetSettleSteps == 0 || inputsRestored) {
      return;
    }
    // A reset zeroes the last action.
    Span<float const> const zero{lastAction.data(), lastAction.size()};
    for (RobotUnit* unit : units) {
      unit->actionManager.SetSettling(true);
    }
    resetSettling = true;
    for (int i = 0; i < config.resetSettleSteps && error.IsOK(); ++i) {
      for (RobotUnit* unit : units) {
        unit->ProcessAction(unit->ActionOf(zero), i);
      }
      RunControlStep(/*sample*/ false, /*reapply*/ i, error);
    }
    resetSettling = false;
    for (RobotUnit* unit : units) {
      unit->actionManager.SetSettling(false);
      unit->controllers->Reset();
    }
    MOCHI_ERROR_RETURN(error);
    step = 0;
    StartCriteria();
    SetInitialInputs();
    components->Settled(error);
  }

  /* Begins deciding the task's criteria from episode time zero: in the bot scene, after every
     physics step, or here, once per decision, under taskCriteriaAt "decision". */
  void StartCriteria() {
    if (!criteriaAtDecisions) {
      botScene->StartTermination(task);
      return;
    }
    TerminationCriteria const& criteria = task.terminationCriteria;
    decisionOutcome = {};
    decisionOutcome.successAuthored = !criteria.success.criteria.empty();
    decisionOutcome.failureAuthored = !criteria.failure.criteria.empty();
    decisionCriteria.reset();
    if (decisionOutcome.successAuthored || decisionOutcome.failureAuthored) {
      decisionCriteria.emplace(criteria);
    }
  }

  /* Clears the progress toward the task's criteria (held results, latches, dwell) for task
     objects just re-placed, keeping the episode's clock. */
  void RestartCriteriaProgress() {
    botScene->RestartTerminationProgress();
    if (decisionCriteria) {
      decisionCriteria->Reset();
    }
  }

  /* Under taskCriteriaAt "decision", after a decision's physics substeps: evaluates the task's
     criteria at the episode's physics time, unless an outcome already holds. */
  void EvaluateCriteriaAtDecision() {
    if (!decisionCriteria || decisionOutcome.success || decisionOutcome.failure) {
      return;
    }
    TerminationOutcome const now =
        decisionCriteria->Update(PoseLookup(), static_cast<real>(result.advancedSeconds));
    decisionOutcome.success = now.success;
    decisionOutcome.failure = now.failure;
  }

  /* The task's criteria's outcome, wherever they are checked. */
  [[nodiscard]] TerminationOutcome CriteriaOutcome() const {
    return criteriaAtDecisions ? decisionOutcome : botScene->GetTerminationOutcome();
  }

  /* The first bound actor state value that is not finite in stateSnapshot, as
     `state: <actor> <part>`: its root pose or velocity component, or its joint's position or
     velocity. */
  [[nodiscard]] std::string NonFiniteState() const {
    std::optional<NonFiniteValue> const bad =
        FirstNonFinite({stateSnapshot.data(), stateSnapshot.size()});
    if (!bad) {
      return "state: unreadable";
    }
    Actor const& actor = *trackedActors[bad->actor];
    std::string text = "state: " + std::string{actor.GetName()} + " ";
    switch (bad->part) {
      case NonFiniteValue::Part::Root:
        return text + "root pose[" + std::to_string(bad->index) + "]";
      case NonFiniteValue::Part::Velocity:
        return text + "velocity[" + std::to_string(bad->index) + "]";
      case NonFiniteValue::Part::JointPosition:
        return text + "joint " + JointOfDof(actor, bad->index) + " position";
      case NonFiniteValue::Part::JointVelocity:
        return text + "joint " + JointOfDof(actor, bad->index) + " velocity";
    }
    return text + "state";
  }

  /* Decides the episode after a finite step: a termination or a failure of the task's criteria,
     then a success of its criteria, then a time-out termination or the time limit. */
  void Judge() {
    TerminationOutcome const outcome = CriteriaOutcome();
    if (std::string const* const termination = terminations.Held()) {
      result.outcome = TaskOutcome::Failure;
      result.failure = *termination;
    } else if (outcome.failureAuthored && outcome.failure) {
      result.outcome = TaskOutcome::Failure;
      result.failure = FailureReason();
    } else if (outcome.successAuthored && outcome.success) {
      result.outcome = TaskOutcome::Success;
    } else if (std::string const* const timeOut = terminations.HeldTimeOut()) {
      result.outcome = TaskOutcome::TimeLimit;
      result.failure = *timeOut;
    } else if (result.steps >= maxSteps) {
      result.outcome = TaskOutcome::TimeLimit;
    }
  }

  /* The reader of feature `name` read live, with the robot's soft limits; empty with `error` set.
     Record-phase features only for records, terms and terminations. It takes no entry options, so
     a `.joints.normalized` or `.target_error.normalized` that a term, a termination or a feature
     metric reads is the default map, from the soft limits and clamped (normalizedClip and
     normalizedLimits are an observation, critic or record entry's). */
  FeatureReader Resolve(std::string_view name, bool isRecord, std::string& error) const {
    return ReaderOf(
        name, {.record = isRecord, .softLimitFactor = robotChoice.softLimitFactor}, error);
  }

  /* Binds the lab file's terminations, after the components whose outputs they may read. */
  /* Binds the lab's reset rule (LabConfig::resetValidity) to its object's actor and the robot's
     links it names that have a surface. */
  [[nodiscard]] bool BindResetValidity(std::string& error) {
    ResetValidity const& rule = config.resetValidity;
    if (rule.object.empty()) {
      return true;
    }
    if (!(rule.depth >= 0.0) || rule.retries < 0) {
      return Refuse(error, "resetValidity: depth and retries must not be negative");
    }
    for (TaskObject const& object : objects) {
      if (object.name == rule.object &&
          (object.actors.front()->GetType() == ActorType::Rigid || !object.links.empty())) {
        validityObject = FrameActor(object);
        validityBounds = ObjectBounds(*validityObject, object.links);
      }
    }
    if (validityObject == nullptr) {
      return Refuse(
          error, "resetValidity: '" + rule.object + "' is not a rigid or articulated task object");
    }
    std::string glob = rule.links;
    if (constexpr std::string_view kSet = "end_effector."; rule.links.starts_with(kSet)) {
      auto const set = linkSets.find(rule.links.substr(kSet.size()));
      if (set == linkSets.end()) {
        return Refuse(error, "resetValidity: the robot has no link set '" + rule.links + "'");
      }
      glob = Alternatives(set->second);
    }
    for (auto const& [name, link] : features.links) {
      if (dr::GlobMatch(glob, name) && link->GetSurfaceMesh().coordinates.size() >= 3) {
        validityLinks.push_back(link);
      }
    }
    if (validityLinks.empty()) {
      return Refuse(error, "resetValidity: '" + rule.links + "' matches no link with a surface");
    }
    return true;
  }

  /* Resolves a link glob or "end_effector.<link set>" to the robot's link actors; false with
     `error` set for an unknown set. */
  [[nodiscard]] bool
  DepenLinks(std::string const& linkSpec, std::vector<ActorHandle>& out, std::string& error) {
    if (linkSpec.empty()) {
      return true;
    }
    std::string glob = linkSpec;
    if (constexpr std::string_view kSet = "end_effector."; linkSpec.starts_with(kSet)) {
      auto const set = linkSets.find(linkSpec.substr(kSet.size()));
      if (set == linkSets.end()) {
        return Refuse(error, "resetDepenetration: the robot has no link set '" + linkSpec + "'");
      }
      glob = Alternatives(set->second);
    }
    for (auto const& [name, link] : features.links) {
      if (dr::GlobMatch(glob, name)) {
        out.push_back(link->GetHandle());
      }
    }
    if (out.empty()) {
      return Refuse(error, "resetDepenetration: '" + linkSpec + "' matches no link");
    }
    return true;
  }

  /* Binds LabConfig::resetDepenetration (see ResetDepenetration); refuses a lab that also sets
     resetValidity's object, a missing key, a multi-slot lab, an unaudited reset event kind, an
     unknown body, link or actor, and pairs that nobody samples. */
  [[nodiscard]] bool BindResetDepenetration(std::string& error) {
    if (!config.resetDepenetration) {
      return true;
    }
    ResetDepenetration const& rule = *config.resetDepenetration;
    if (!config.resetValidity.object.empty()) {
      return Refuse(
          error,
          "resetDepenetration: the lab also sets resetValidity's object; one block owns the reset "
          "loop");
    }
    std::vector<std::string> missing;
    for (auto const& [present, key] : std::initializer_list<std::pair<bool, char const*>>{
             {rule.bodies.has_value(), "bodies"},
             {rule.against.has_value(), "against"},
             {rule.actors.has_value(), "actors"},
             {rule.selfLinks.has_value(), "selfLinks"},
             {rule.trigger.has_value(), "trigger"},
             {rule.margin.has_value(), "margin"},
             {rule.maxIterations.has_value(), "maxIterations"},
             {rule.maxShift.has_value(), "maxShift"},
             {rule.tau.has_value(), "tau"},
             {rule.maxDepth.has_value(), "maxDepth"},
             {rule.retries.has_value(), "retries"},
             {rule.redrawResetDr.has_value(), "redrawResetDr"},
             {rule.onExhaust.has_value(), "onExhaust"},
             {rule.bodyExact.has_value(), "bodyExact"},
             {rule.selfExact.has_value(), "selfExact"}}) {
      if (!present) {
        missing.emplace_back(key);
      }
    }
    if (!missing.empty()) {
      std::string list;
      for (std::string const& key : missing) {
        list += (list.empty() ? "" : ", ") + key;
      }
      return Refuse(error, "resetDepenetration: every key is required; missing " + list);
    }
    if (*rule.bodyExact != "box" && *rule.bodyExact != "none") {
      return Refuse(error, R"(resetDepenetration: bodyExact is "box" or "none")");
    }
    if (*rule.selfExact != "mesh" && *rule.selfExact != "none") {
      return Refuse(error, R"(resetDepenetration: selfExact is "mesh" or "none")");
    }
    if (*rule.onExhaust != "count" && *rule.onExhaust != "error") {
      return Refuse(error, R"(resetDepenetration: onExhaust is "count" or "error")");
    }
    if (!(*rule.trigger >= 0.0) || !(*rule.margin >= 0.0) || *rule.maxIterations < 0 ||
        !(*rule.maxShift > 0.0) || *rule.retries < 0 || !(*rule.tau >= 0.0 && *rule.tau < 1.0)) {
      return Refuse(
          error,
          "resetDepenetration: trigger and margin must be >= 0, maxShift > 0, maxIterations and "
          "retries >= 0");
    }
    if (config.slots.size() > 1) {
      return Refuse(error, "resetDepenetration: not for a multi-slot lab");
    }
    if (config.drValues) {
      return Refuse(
          error,
          "resetDepenetration: given DR values cannot replay a depenetrated start (the projection and "
          "the redraws are not in them); replay from (seed, episode)");
    }
    // The reset event kinds checked to stay valid after a projection that follows the reset DR.
    static constexpr std::array<std::string_view, 7> kAudited = {
        "pose_from_start",
        "object_support_fadeout",
        "interval_push",
        "push_robot",
        "palm_tilt",
        "constraint_scale",
        "randomize_field"};
    for (EventSpec const& event : config.events) {
      if (std::find(kAudited.begin(), kAudited.end(), event.kind) == kAudited.end()) {
        return Refuse(
            error,
            "resetDepenetration: event '" + event.name + "' of kind '" + event.kind +
                "' is not audited against the projection");
      }
    }
    depen = {};
    depen.rule = rule;
    for (std::string const& name : *rule.bodies) {
      Depenetration::Body body;
      body.name = name;
      if (name == "robot") {
        if (units.size() != 1) {
          return Refuse(error, "resetDepenetration: body 'robot' needs exactly one robot");
        }
        Actor* const robot = units.front()->robot;
        Error linksError;
        Span<ActorHandle const> const links = robot->GetNestedLinkActors(linksError);
        if (!linksError.IsOK()) {
          return Refuse(
              error,
              "resetDepenetration: body 'robot': the robot's links cannot be read: " +
                  linksError.ToString());
        }
        body.own.assign(links.begin(), links.end());
        body.own.push_back(robot->GetHandle());
        body.moved = robot;
      } else {
        for (TaskObject const& object : objects) {
          if (object.name == name && object.actors.size() == 1 && object.links.empty() &&
              object.actors.front()->GetType() == ActorType::Rigid) {
            body.moved = object.actors.front();
            body.own.push_back(body.moved->GetHandle());
          }
        }
        if (body.moved == nullptr) {
          return Refuse(
              error,
              "resetDepenetration: body '" + name + "' is not a one-actor rigid task object");
        }
      }
      depen.bodies.push_back(std::move(body));
    }
    if (!DepenLinks(*rule.against, depen.counterparts, error) ||
        !DepenLinks(*rule.selfLinks, depen.selfLinks, error)) {
      return false;
    }
    for (std::string const& name : *rule.actors) {
      bool found = false;
      int matches = 0;
      scene->ForEachActor([&](Actor* actor) {
        std::string const full{actor->GetName()};
        if (full == name || full.substr(full.find_last_of('/') + 1) == name) {
          ++matches;
          if (!found) {
            depen.counterparts.push_back(actor->GetHandle());
            found = true;
          }
        }
      });
      if (matches > 1) {
        return Refuse(
            error, "resetDepenetration: actor name '" + name + "' matches more than one actor");
      }
      if (!found) {
        std::string names;
        scene->ForEachActor([&](Actor* actor) {
          if (actor->IsStatic()) {
            names += (names.empty() ? "" : ", ") + std::string{actor->GetName()};
          }
        });
        return Refuse(
            error,
            "resetDepenetration: the scene has no actor '" + name + "' (static actors: " + names +
                ")");
      }
    }
    for (Depenetration::Body const& body : depen.bodies) {
      for (ActorHandle const counterpart : depen.counterparts) {
        if (Among(body.own, counterpart)) {
          return Refuse(
              error,
              "resetDepenetration: counterpart '" +
                  std::string{scene->GetActor(counterpart)->GetName()} + "' is part of body '" +
                  body.name + "', which would be pushed against itself");
        }
      }
    }
    // A counterpart that collides without a mesh must be a base-scene collision plane whose shape
    // is read: the projection's push-through direction and the exact test use that plane.
    for (ActorHandle const counterpart : depen.counterparts) {
      Actor const* const actor = scene->GetActor(counterpart);
      if (actor->GetSurfaceMesh().coordinates.size() < 3 &&
          actor->GetColliderType() != ColliderType::None && !PlaneInFrame(*actor, TransformRT{})) {
        return Refuse(
            error,
            "resetDepenetration: counterpart '" + std::string{actor->GetName()} +
                "' collides without a mesh and is not a base-scene collision plane whose shape "
                "could be read");
      }
    }
    if (*rule.bodyExact == "box") {
      for (Depenetration::Body const& body : depen.bodies) {
        if (body.name == "robot" || body.moved->GetType() != ActorType::Rigid) {
          return Refuse(
              error,
              "resetDepenetration: bodyExact box needs rigid task-object bodies; '" + body.name +
                  "' is not one");
        }
        Bounds const box = ObjectBounds(*body.moved, {});
        Span<real const> const v = body.moved->GetSurfaceMesh().coordinates;
        double const extent =
            std::max({box.hi[0] - box.lo[0], box.hi[1] - box.lo[1], box.hi[2] - box.lo[2]});
        double const tolerance = 1e-3 * extent;
        // An extruded shape (a cylinder, a prism) also has every vertex on its bounding box's
        // faces; a box fills its bounding box, so its closed surface encloses the box's volume.
        double const boxVolume =
            (box.hi[0] - box.lo[0]) * (box.hi[1] - box.lo[1]) * (box.hi[2] - box.lo[2]);
        double const volume = std::abs(
            depen_geometry::MeshVolume(
                AuditMesh(*body.moved, Invert(body.moved->GetRootTransform()))));
        if (!(std::abs(volume - boxVolume) <= 1e-3 * boxVolume)) {
          return Refuse(
              error,
              "resetDepenetration: bodyExact box: body '" + body.name +
                  "' is not a box (its surface does not enclose its bounding box's volume)");
        }
        for (std::size_t n = 0; n + 2 < v.size(); n += 3) {
          double nearest = std::numeric_limits<double>::infinity();
          for (std::size_t k = 0; k < 3; ++k) {
            nearest = std::min(
                nearest, std::min(std::abs(v[n + k] - box.lo[k]), std::abs(box.hi[k] - v[n + k])));
          }
          if (nearest > tolerance) {
            return Refuse(
                error,
                "resetDepenetration: bodyExact box: body '" + body.name +
                    "' is not a box (a surface vertex lies inside its bounding box)");
          }
        }
      }
    }
    // Which actors have sample points: a ContactPoints query registers only on those.
    std::vector<ActorHandle> all = depen.counterparts;
    all.insert(all.end(), depen.selfLinks.begin(), depen.selfLinks.end());
    for (Depenetration::Body const& body : depen.bodies) {
      all.insert(all.end(), body.own.begin(), body.own.end());
    }
    for (ActorHandle const handle : all) {
      if (Among(depen.sampled, handle)) {
        continue;
      }
      Actor* const actor = scene->GetActor(handle);
      Error noSamples;
      QueryHandle const query = actor->RegisterQuery(QueryType::ContactPoints, noSamples);
      if (noSamples.IsOK()) {
        actor->CancelQuery(query);
        depen.sampled.push_back(handle);
      }
    }
    auto const sampled = [this](ActorHandle h) { return Among(depen.sampled, h); };
    for (Depenetration::Body const& body : depen.bodies) {
      bool const bodySampled = std::any_of(body.own.begin(), body.own.end(), sampled);
      for (ActorHandle const counterpart : depen.counterparts) {
        if (!bodySampled && !sampled(counterpart)) {
          return Refuse(
              error,
              "resetDepenetration: neither body '" + body.name + "' nor '" +
                  std::string{scene->GetActor(counterpart)->GetName()} +
                  "' has sample points, so their contact is never seen");
        }
      }
    }
    // A counterpart without sample points is seen only through its distance field from the body's
    // samples; a hollow (non-watertight) shell hides a corner in its cavity as d > 0, so such a
    // counterpart must be a closed solid. Every counterpart's status is logged.
    for (ActorHandle const counterpart : depen.counterparts) {
      Actor const* const actor = scene->GetActor(counterpart);
      MeshDataView const mesh = actor->GetSurfaceMesh();
      if (mesh.coordinates.size() < 3) {
        continue; // analytic (a plane)
      }
      std::map<std::pair<int, int>, int> edges;
      int const per = mesh.nodesPerElement;
      for (std::size_t e = 0; per >= 3 && e + per <= mesh.connectivity.size(); e += per) {
        for (int k = 0; k < per; ++k) {
          int const a = mesh.connectivity[e + k];
          int const b = mesh.connectivity[e + (k + 1) % per];
          ++edges[{std::min(a, b), std::max(a, b)}];
        }
      }
      bool const watertight = per >= 3 && !edges.empty() &&
          std::all_of(edges.begin(), edges.end(), [](auto const& kv) { return kv.second == 2; });
      std::string const name{actor->GetName()};
      MOCHI_LOG_WARNING(
          "TaskEnv: resetDepenetration: counterpart %s: %s, %s",
          name.c_str(),
          watertight ? "watertight" : "NOT watertight",
          sampled(counterpart) ? "sampled" : "unsampled");
      if (!watertight && !sampled(counterpart)) {
        return Refuse(
            error,
            "resetDepenetration: counterpart '" + name +
                "' has no sample points and its collision mesh is not a closed solid, so a body "
                "corner inside it would read as clear");
      }
    }
    std::string unsampledSelf;
    for (ActorHandle const link : depen.selfLinks) {
      if (!sampled(link)) {
        unsampledSelf +=
            (unsampledSelf.empty() ? "" : ", ") + std::string{scene->GetActor(link)->GetName()};
      }
    }
    if (!unsampledSelf.empty()) {
      // Their pairs with each other are never seen (nor does Mochi find contact there); their pairs
      // with sampled links are seen from the sampled side.
      MOCHI_LOG_WARNING(
          "TaskEnv: resetDepenetration: selfLinks without sample points (their pairs with each other "
          "are not checked): %s",
          unsampledSelf.c_str());
    }
    // The hand-joint draw: the reset DR entries, and the reset randomize_field
    // events, whose resolved field is joint.position (through the key alias table or an explicit
    // field) and whose target, role targets written out, selects only the end effector's joints of
    // the robot's bot.
    {
      Error jointsStatus;
      ArticulatedShapeInfo const shape = robot->GetArticulatedShapeInfo(jointsStatus);
      if (!jointsStatus.IsOK()) {
        return Refuse(
            error,
            std::string{"resetDepenetration: the robot's joints cannot be read: "} +
                jointsStatus.GetDescription());
      }
      std::string const prefix = "bot/" + robotChoice.bot + "/joints/";
      auto const handJoints = [&](std::string const& target) {
        if (!target.starts_with(prefix)) {
          return false;
        }
        std::string const selector = target.substr(prefix.size());
        int matched = 0;
        for (DynamicString const& joint : shape.jointNames) {
          std::string const name{joint.c_str()};
          if (!dr::GlobMatch(selector, name)) {
            continue;
          }
          if (!effectorJointNames.empty() &&
              std::find(effectorJointNames.begin(), effectorJointNames.end(), name) ==
                  effectorJointNames.end()) {
            return false; // selects a joint outside the end effector
          }
          ++matched;
        }
        return matched > 0;
      };
      auto const consider = [&](dr::Entry const& entry, std::string target) {
        std::string problem;
        if (!WriteRoleTarget(target, robotChoice.bot, linkSets, effectorJointNames, problem)) {
          return;
        }
        // The entry's field: its own, or its key's alias (dr::BuiltinKeys, as the randomizer
        // resolves it).
        std::string field{entry.field.c_str()};
        if (field.empty()) {
          for (dr::KeyAlias const& alias : Keys()) {
            if (dr::GlobMatch(alias.keyPattern, entry.key.c_str())) {
              field = std::string{alias.field};
              break;
            }
          }
        }
        if (entry.temporal == dr::Temporal::Reset && field == "joint.position" &&
            handJoints(target)) {
          depen.handKeys.insert(std::string{entry.key.c_str()});
        }
      };
      Error parseStatus;
      mochi::DynamicArray<dr::Entry> const entries =
          dr::ParseEntries(config.dr.empty() ? "[]" : config.dr, parseStatus);
      if (parseStatus.IsOK()) {
        for (dr::Entry const& entry : entries) {
          consider(entry, std::string{entry.target.c_str()});
        }
      }
      for (EventSpec const& event : config.events) {
        if (event.kind != kRandomizeField || !event.enabled) {
          continue; // a disabled event draws nothing
        }
        std::string problem;
        dr::Entry const entry = RandomizeFieldEntry(event, problem);
        if (problem.empty()) {
          consider(entry, std::string{entry.target.c_str()});
        }
      }
    }
    std::string keys;
    for (std::string const& key : depen.handKeys) {
      keys += (keys.empty() ? "" : ", ") + key;
    }
    MOCHI_LOG_WARNING(
        "TaskEnv: resetDepenetration: hand-joint draw keys: %s",
        keys.empty() ? "(none)" : keys.c_str());
    if (*rule.selfExact == "mesh") {
      if (depen.selfLinks.empty()) {
        return Refuse(error, "resetDepenetration: selfExact mesh needs selfLinks");
      }
      for (std::size_t i = 0; i < depen.selfLinks.size(); ++i) {
        for (std::size_t j = i + 1; j < depen.selfLinks.size(); ++j) {
          Error filterError;
          bool const enabled =
              scene->IsContactEnabled(depen.selfLinks[i], depen.selfLinks[j], filterError) ||
              scene->IsContactEnabled(depen.selfLinks[j], depen.selfLinks[i], filterError);
          if (!filterError.IsOK()) {
            return Refuse(error, "resetDepenetration: selfExact mesh: " + filterError.ToString());
          }
          if (enabled &&
              scene->GetActor(depen.selfLinks[i])->GetSurfaceMesh().coordinates.size() >= 3 &&
              scene->GetActor(depen.selfLinks[j])->GetSurfaceMesh().coordinates.size() >= 3) {
            depen.selfMeshPairs.emplace_back(static_cast<int>(i), static_cast<int>(j));
          }
        }
      }
      MOCHI_LOG_WARNING(
          "TaskEnv: resetDepenetration: selfExact mesh tests %zu selfLinks pairs",
          depen.selfMeshPairs.size());
    }
    if (!depen.selfLinks.empty() && depen.handKeys.empty()) {
      return Refuse(
          error,
          "resetDepenetration: selfLinks is set, but no reset DR entry writes the end effector's joint "
          "positions, so a self overlap could never be redrawn");
    }
    depen.on = true;
    return true;
  }

  /* Adds LabConfig::jointGroups: each a copy of a controller's or robot's joint group under another
     name, which reads the simulation unless LabConfig::measurements maps that name too. */
  [[nodiscard]] bool BindJointGroups(std::string& error) {
    for (auto const& [name, group] : config.jointGroups) {
      auto const source = features.jointGroups.find(group);
      if (source == features.jointGroups.end() || config.jointGroups.contains(group)) {
        return Refuse(
            error,
            "jointGroups: '" + name + "' copies '" + group +
                "', which is no controller's or robot's joint group");
      }
      if (features.jointGroups.contains(name) || features.poses.contains(name)) {
        return Refuse(error, "jointGroups: '" + name + "' already names a joint group or a pose");
      }
      FeatureScene::JointGroup copy = source->second;
      features.jointGroups.emplace(name, std::move(copy));
    }
    return true;
  }

  /* Binds LabConfig::measurements: each mapped joint group's measurement is the sensor of that name
     among its robot's bot's sensors, an output of the measurement graph from now on, whose samples
     are joint states ({2, joints}) and whose last axis names the group's joints. */
  [[nodiscard]] bool BindMeasurements(std::string& error) {
    for (auto const& [name, sensorName] : config.measurements) {
      auto const group = features.jointGroups.find(name);
      if (group == features.jointGroups.end()) {
        return Refuse(error, "measurements: the lab has no joint group '" + name + "'");
      }
      FeatureScene::JointGroup& g = group->second;
      auto const unit = std::find_if(
          units.begin(), units.end(), [&g](RobotUnit const* u) { return u->robot == g.actor; });
      if (unit == units.end() || botScene->GetBot((*unit)->robotChoice.bot) == nullptr) {
        return Refuse(error, "measurements: joint group '" + name + "' belongs to no bot");
      }
      std::string const& entry = (*unit)->robotChoice.bot;
      Bot const& bot = *botScene->GetBot(entry);
      Error status;
      SensorBase const* sensor = nullptr;
      for (SensorHandle const handle : bot.GetSensorHandles()) {
        SensorBase const* const own = bot.GetSensor(handle, status);
        if (own == nullptr || own->GetName() != sensorName) {
          continue;
        }
        if (sensor != nullptr) {
          return Refuse(
              error, "measurements: bot " + entry + " has two sensors named '" + sensorName + "'");
        }
        sensor = own;
      }
      if (sensor == nullptr) {
        return Refuse(error, "measurements: bot " + entry + " has no sensor '" + sensorName + "'");
      }
      SensorGraph const& graph = *botScene->GetSensorGraph();
      DynamicString output;
      for (std::string_view const node : graph.GetNodeNames()) {
        if (graph.Find(node) == sensor) {
          output = DynamicString{node};
        }
      }
      botScene->AddSensorOutputs({&output, 1}, status);
      if (!status.IsOK()) {
        return Refuse(error, "measurements: " + sensorName + ": " + status.GetDescription());
      }
      SensorFormat const& format = sensor->GetFormat();
      Span<DynamicString const> const labels = MeasuredJoints(format);
      if (format.shape.size() != 2 || format.shape[0] != 2 ||
          std::cmp_not_equal(format.shape[1], labels.size())) {
        return Refuse(
            error,
            "measurements: " + sensorName +
                " publishes no joint states: its samples must be {2, joints}, positions then "
                "velocities");
      }
      g.measurement = sensor;
      for (int const dof : g.dofs) {
        std::string const joint = JointOfDof(*g.actor, dof);
        auto const* const at =
            std::find_if(labels.begin(), labels.end(), [&joint](auto const& label) {
              return View(label) == joint;
            });
        if (at == labels.end()) {
          return Refuse(
              error,
              "measurements: " + sensorName + " measures no joint " + joint + " of group '" + name +
                  "'");
        }
        g.measuredIndices.push_back(static_cast<int>(at - labels.begin()));
      }
    }
    return true;
  }

  /* With config.cameras, makes the bot scene's cameras behind a capture clock outputs of its sensor
     graph, from the next reset on. */
  void BindCameras(Error& error) {
    if (!config.cameras) {
      return;
    }
    RoboticsContext const* const context = botScene->GetRoboticsContext();
    for (SensorHandle const handle : botScene->FindSensorsByType(SensorCamera::TypeName())) {
      auto const* const camera = static_cast<SensorCamera const*>(context->GetSensor(handle));
      if (HasInputs(*botScene, handle, *camera)) {
        botScene->GetSensorGraph()->SetOutputEnabled(handle, true, error);
        cameras.push_back(camera);
      }
    }
  }

  /* Resolves each `images` entry for its camera into spec.images; refuses an entry for a camera
     the bot scene lacks or whose transform does not fit the camera's frame. */
  [[nodiscard]] bool ResolveImages(std::string& error) {
    RoboticsContext const* const context = botScene->GetRoboticsContext();
    std::map<std::string, SensorCamera const*, std::less<>> cameraByName;
    for (SensorHandle const handle : botScene->FindSensorsByType(SensorCamera::TypeName())) {
      auto const* const camera = static_cast<SensorCamera const*>(context->GetSensor(handle));
      cameraByName.emplace(std::string{camera->GetName()}, camera);
    }
    for (CameraImageSpec const& image : config.images) {
      auto const found = cameraByName.find(image.camera);
      if (found == cameraByName.end()) {
        return Refuse(error, "images: the bot scene has no camera '" + image.camera + "'");
      }
      SensorCameraParams const& params = found->second->GetParams();
      superdex::Error status;
      robotics::ImageTransformGeometry const geometry =
          robotics::ResolveImageTransform(image, params.width, params.height, status);
      if (!status.IsOK()) {
        return Refuse(error, "images: " + image.name + ": " + status.GetDescription());
      }
      spec.images.push_back(
          {.name = image.name,
           .camera = image.camera,
           .width = geometry.outputWidth,
           .height = geometry.outputHeight,
           .history = image.history});
    }
    return true;
  }

  /* Binds the lab's terminations and, under LabConfig::faultPolicy "end_episode", one on the
     `<slot>.arm.fault` of each arm that can fail an update (RobotControllers::CanFault) and that
     none of them reads, named after the feature ("arm_fault"). Under "end_episode" a lab
     termination on that feature may not be a time-out, which would make the fault a truncation. */
  [[nodiscard]] bool BindTerminations(std::string& error) {
    std::vector<TerminationSpec> specs = config.terminations;
    if (config.faultPolicy == names::kFaultEndEpisode) {
      for (RobotUnit const* unit : units) {
        int const arm = unit->controllers->Find(kArmController);
        if (arm < 0 || !unit->controllers->CanFault(arm)) {
          continue;
        }
        std::string const feature =
            unit->prefix + std::string{kArmController} + std::string{kFaultSuffix};
        bool read = false;
        for (TerminationSpec const& t : config.terminations) {
          if (t.feature == feature && t.timeOut) {
            error = "termination " + t.name + " on " + feature +
                " is a time-out, but faultPolicy \"end_episode\" ends a fault as a failure";
            return false;
          }
          read = read || t.feature == feature;
        }
        if (!read) {
          std::string name = feature;
          std::replace(name.begin(), name.end(), '.', '_');
          specs.push_back(
              {.name = name,
               .feature = feature,
               .threshold = 0.5f,
               .autoBound = "faultPolicy=" + std::string{names::kFaultEndEpisode}});
          implicitTerminations.push_back(specs.back());
        }
      }
    }
    return terminations.Bind(
        specs,
        [this](std::string_view name, std::string& failure) {
          return Resolve(name, /*isRecord*/ true, failure);
        },
        error);
  }

  /* Binds the lab file's terms, after the components whose outputs they may read. */
  [[nodiscard]] bool BindTerms(LabKinds const& kinds, std::string& error) {
    terms = Terms::Bind(
        config.rewards,
        config.metrics,
        config.curricula,
        kinds,
        [this](std::string_view name, std::string& failure) {
          return Resolve(name, /*isRecord*/ true, failure);
        },
        physicsDt * substeps,
        error);
    return terms != nullptr;
  }

  // ComponentHost
  void RejectNonFinite(std::string what) override {
    if (rejectedEffect.empty()) {
      rejectedEffect = std::move(what);
    }
  }

  int ObjectId(std::string_view name, std::string& error) override {
    for (std::size_t i = 0; i < objects.size(); ++i) {
      if (objects[i].name == name) {
        return static_cast<int>(i);
      }
    }
    error = "the task has no object '" + std::string{name} + "'";
    return -1;
  }
  bool HasPoseClass(int object, std::string_view name, std::string& error) const override {
    Error status;
    (void)SamplePoseClass(object, name, 0, status);
    if (!status.IsOK()) {
      error =
          "cannot place " + objects[object].name + " from pose class '" + std::string{name} + "'";
    }
    return status.IsOK();
  }
  FeatureReader LiveFeature(std::string_view feature, std::string& error) const override {
    return Resolve(feature, /*isRecord*/ false, error);
  }
  FeatureReader SenseFeature(std::string_view feature, std::string& error) const override {
    return Resolve(feature, /*isRecord*/ true, error);
  }
  void AddPose(int slot) override {
    Outputs const* const outputs = &components->Values();
    features.poses[outputs->Name(slot)] = [outputs, slot] {
      Span<float const> const v = outputs->Read(slot);
      auto const r = [&v](int i) { return static_cast<real>(v[i]); };
      return TransformRT(Normalize(Quaternion(r(3), r(4), r(5), r(6))), Real3{r(0), r(1), r(2)});
    };
  }
  double ControlDt() const override {
    return physicsDt * substeps;
  }
  std::string LabDirectory() const override {
    return lab::LabDirectory(config);
  }
  int64_t CurrentEpisode() const override {
    return result.episode;
  }
  uint64_t CurrentEpisodeSeed() const override {
    return episodeSeed;
  }
  void Place(int object, TransformRT const& fromBase, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    TaskObject& o = objects[object];
    TransformRT const worldFromObject = WorldFromFrame() * fromBase;
    TransformRT const worldFromSpawn = SpawnAt(o, worldFromObject);
    for (std::size_t a = 0; a < o.actors.size(); ++a) {
      o.actors[a]->SetRootTransform(worldFromSpawn * o.spawnFromActor[a], error);
      if (o.actors[a]->IsStatic() && o.actors[a]->GetType() != ActorType::Articulated) {
        continue;
      }
      if (o.actors[a]->GetType() == ActorType::Articulated) {
        std::vector<real> const rest(static_cast<std::size_t>(o.actors[a]->GetNumDofs()), 0_r);
        o.actors[a]->SetArticulatedJointVelocities(
            Span<real const>{rest.data(), rest.size()}, error);
      } else {
        o.actors[a]->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
      }
      // A free-root articulated object sits at its root: its joints, the free root's included,
      // at zero and at rest.
      if (o.actors[a]->GetType() == ActorType::Articulated && !o.actors[a]->IsStatic()) {
        std::vector<real> const zeros(static_cast<std::size_t>(o.actors[a]->GetNumDofs()), 0_r);
        o.actors[a]->SetArticulatedPoseFromJoints({zeros.data(), zeros.size()}, error);
        o.actors[a]->SetArticulatedJointVelocities({zeros.data(), zeros.size()}, error);
      }
    }
    o.resetWorld = worldFromObject;
    RestartCriteriaProgress();
  }
  void Place(int object, std::string_view poseClass, uint64_t random, Error& error) override {
    TransformRT const pose = SamplePoseClass(object, poseClass, random, error);
    Place(object, pose, error);
  }
  void Raise(int object, double dz, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    TaskObject& o = objects[object];
    for (Actor* const actor : o.actors) {
      TransformRT pose = actor->GetRootTransform();
      Real3 translation = pose.GetTranslation();
      translation[2] += static_cast<real>(dz);
      pose.SetTranslation(translation);
      actor->SetRootTransform(pose, error);
    }
    // The reset rotation keeps its sign (see ResetRotation).
    Quaternion const rotation = o.resetWorld.GetRotation();
    o.resetWorld = WorldFromObject(o);
    o.resetWorld.SetRotation(rotation);
    botScene->RestartTerminationProgress();
  }
  [[nodiscard]] Quaternion ResetRotation(int object) const override {
    return objects[object].resetWorld.GetRotation();
  }
  [[nodiscard]] TransformRT StationMove() const override {
    return EpisodeWorldFromTask() * Invert(worldFromTask);
  }
  void Push(int object, Real3 const& velocityChange, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    Actor* const actor = objects[object].actors.front();
    TransformRT const worldFromFrame = WorldFromFrame();
    if (actor->GetType() == ActorType::Articulated) {
      // A free root's first three DOF velocities are its center of mass's, in world axes.
      std::vector<real> velocities(static_cast<std::size_t>(actor->GetNumDofs()));
      actor->GetArticulatedJointVelocities(Span<real>{velocities.data(), velocities.size()}, error);
      Real3 const change = worldFromFrame.TransformDirection(velocityChange);
      MOCHI_ERROR_IF(
          velocities.size() < 3, error, "an articulated object needs a free root to be pushed");
      MOCHI_ERROR_RETURN(error);
      for (int i = 0; i < 3; ++i) {
        velocities[i] += change[i];
      }
      actor->SetArticulatedJointVelocities(
          Span<real const>{velocities.data(), velocities.size()}, error);
      return;
    }
    Real3 const linear =
        worldFromFrame.TransformDirectionInverse(actor->GetLinearVelocity(error)) + velocityChange;
    actor->SetVelocity(
        worldFromFrame.TransformDirection(linear), actor->GetAngularVelocity(error), error);
  }
  void PushRobot(Real3 const& linear, Real3 const& angular, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(units.size() != 1, error, "push_robot needs a lab of one robot");
    MOCHI_ERROR_RETURN(error);
    Actor* const robot = units.front()->robot;
    ArticulatedShapeInfo const shape = robot->GetArticulatedShapeInfo(error);
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        shape.dofInfo.empty() || shape.dofInfo[0].offset != 0 || shape.dofInfo[0].GetSize() != 6,
        error,
        "only a robot with a free root can be pushed");
    MOCHI_ERROR_RETURN(error);
    // A free root's DOF velocities (linear, then angular) are in its joint's parent frame: the
    // actor's placement times the joint's frame, not the root link's current axes.
    TransformRT const jointFrame = shape.parentLinkFromJoint.empty()
        ? robot->GetRootTransform()
        : robot->GetRootTransform() * shape.parentLinkFromJoint[0];
    std::vector<real> velocities(static_cast<std::size_t>(robot->GetNumDofs()));
    robot->GetArticulatedJointVelocities(Span<real>{velocities.data(), velocities.size()}, error);
    MOCHI_ERROR_RETURN(error);
    Real3 const linearInJoint = jointFrame.TransformDirectionInverse(linear);
    Real3 const angularInJoint = jointFrame.TransformDirectionInverse(angular);
    for (int i = 0; i < 3; ++i) {
      velocities[i] += linearInJoint[i];
      velocities[i + 3] += angularInJoint[i];
    }
    robot->SetArticulatedJointVelocities(
        Span<real const>{velocities.data(), velocities.size()}, error);
  }
  void Support(int object, double fraction, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    TaskObject& o = objects[object];
    Actor* const actor = o.actors.front();
    MOCHI_ERROR_IF(
        actor->GetType() != ActorType::Rigid || actor->IsStatic(),
        error,
        "only a dynamic rigid object can be supported");
    MOCHI_ERROR_RETURN(error);
    if (fraction <= 0.0) {
      if (o.supported) {
        actor->ClearExternalForces();
        o.supported = false;
      }
      return;
    }
    Real3 const g = scene->GetGravity();
    real const weight = actor->GetMass(error) * static_cast<real>(fraction);
    std::array<int, 3> constexpr kTranslation{0, 1, 2};
    std::array<real, 3> const force{-g[0] * weight, -g[1] * weight, -g[2] * weight};
    actor->SetExternalForcesOnDofs(
        {kTranslation.data(), kTranslation.size()}, {force.data(), force.size()}, error);
    o.supported = true;
  }
  void ScaleConstraints(int object, double scale, Error& error) override {
    MOCHI_ERROR_IF(
        !(scale > 0.0 && std::isfinite(scale)), error, "a constraint scale must be positive");
    MOCHI_ERROR_RETURN(error);
    TaskObject& o = objects[object];
    if (!o.constraints) {
      auto const owns = [&o](Actor const* actor) {
        return std::ranges::find(o.actors, actor) != o.actors.end() ||
            std::ranges::find(o.links, actor) != o.links.end();
      };
      o.constraints.emplace();
      scene->ForEachConstraint([&](Constraint* c) {
        if (c->GetNumActors() == 2 && owns(c->GetActor(0)) && owns(c->GetActor(1))) {
          o.constraints->emplace_back(c, c->GetStiffness());
        }
      });
    }
    MOCHI_ERROR_IF(o.constraints->empty(), error, "the task object has no constraints to scale");
    for (auto const& [c, built] : *o.constraints) {
      c->SetStiffness(built * static_cast<real>(scale), error);
    }
  }
  std::vector<std::string> Links(int object, std::string& error) override {
    Actor* const actor = objects[object].actors.front();
    if (objects[object].links.empty()) {
      error = "task object " + objects[object].name + " is not articulated";
      return {};
    }
    Error status;
    ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(status);
    if (!status.IsOK()) {
      error = status.GetDescription();
      return {};
    }
    return {shape.linkNames.begin(), shape.linkNames.end()};
  }
  std::vector<TransformRT> LinkTransforms(int object, Error& error) override {
    MOCHI_ERROR_RETURN(error, {});
    TaskObject const& o = objects[object];
    MOCHI_ERROR_IF(o.links.empty(), error, "the task object is not articulated");
    MOCHI_ERROR_RETURN(error, {});
    std::vector<TransformRT> out(o.links.size());
    o.actors.front()->GetArticulatedLinkTransforms(
        Span<TransformRT>{out.data(), out.size()}, error);
    return out;
  }
  void SetLinkTransforms(int object, Span<TransformRT const> worldFromLinks, Error& error)
      override {
    MOCHI_ERROR_RETURN(error);
    TaskObject const& o = objects[object];
    MOCHI_ERROR_IF(
        o.links.empty() || worldFromLinks.size() != o.links.size(),
        error,
        "set_link_transforms needs an articulated object and one transform per link");
    MOCHI_ERROR_RETURN(error);
    Actor* const actor = o.actors.front();
    actor->SetArticulatedPoseFromLinks(worldFromLinks, error);
    std::vector<real> const rest(static_cast<std::size_t>(actor->GetNumDofs()), 0_r);
    actor->SetArticulatedJointVelocities(Span<real const>{rest.data(), rest.size()}, error);
  }
  void SetGravity(Real3 const& fromBase, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    scene->SetGravity(WorldFromFrame().TransformDirection(fromBase));
    gravityChanged = true;
  }
  int BindFrames(
      std::shared_ptr<superdex::recorder::FrameBank const> bank,
      bool expectDifferentDr,
      bool skipPoseDr,
      std::string& error) override {
    std::optional<BoundFrames> bound = BindBank(std::move(bank), std::nullopt, error);
    if (!bound) {
      return -1;
    }
    bound->expectDifferentDr = expectDifferentDr;
    bound->skipPoseDr = skipPoseDr;
    frameBanks.push_back(std::move(*bound));
    return static_cast<int>(frameBanks.size()) - 1;
  }
  void Restore(int bank, int64_t episode, int64_t frame, Error& error) override {
    RestoreFrame(frameBanks[bank], episode, frame, error);
  }
  bool Restored() const override {
    return bankRestored;
  }
  std::optional<Real3> RestoredGravity() const override {
    if (!restoredGravity) {
      return std::nullopt;
    }
    return WorldFromFrame().TransformDirectionInverse(*restoredGravity);
  }
  int JointGroup(std::string_view name, int& width, std::string& error) override {
    auto const [unit, c] = JointController(name, error, /*ikArm*/ true);
    width = unit != nullptr ? static_cast<int>(unit->controllers->Controllers()[c].dofs.size()) : 0;
    if (unit == nullptr) {
      return -1;
    }
    settableGroups.emplace_back(unit, c);
    return static_cast<int>(settableGroups.size()) - 1;
  }
  std::vector<std::array<double, 2>> JointLimits(int group, std::string& error) override {
    auto const [unit, c] = settableGroups[group];
    std::vector<Real2> all(unit->robot->GetNumDofs());
    Error status;
    unit->robot->GetArticulatedDofLimits(Span<Real2>{all.data(), all.size()}, status);
    if (!status.IsOK()) {
      error = "cannot read the joint limits of the robot";
      return {};
    }
    std::vector<std::array<double, 2>> limits;
    for (int const dof : unit->controllers->Controllers()[c].dofs) {
      limits.push_back({all[dof][0], all[dof][1]});
    }
    return limits;
  }
  std::vector<double> FilterMargins(int group, std::string& /*error*/) override {
    auto const [unit, c] = settableGroups[group];
    auto const margins = unit->filterMargins.find(c);
    return margins != unit->filterMargins.end()
        ? margins->second
        : std::vector<double>(unit->controllers->Controllers()[c].dofs.size(), 0.0);
  }
  void SetJoints(int group, Span<real const> positions, Span<real const> velocities, Error& error)
      override {
    auto const [unit, c] = settableGroups[group];
    SetJoints(*unit, c, positions, error, velocities);
  }

  /* Joint controller `name`'s unit and index, one taking joint position targets (a joint
     reference's positions are its first values), or with `ikArm` also a diff_ik arm; a null unit
     with `error` set when there is none. */
  std::pair<RobotUnit*, int>
  JointController(std::string_view name, std::string& error, bool ikArm = false) const {
    std::string_view controller;
    RobotUnit* const unit = UnitOf(name, controller);
    int const c = unit != nullptr ? unit->controllers->Find(controller) : -1;
    if (c < 0 ||
        (unit->inputKinds[c] != kJointPositions && unit->inputKinds[c] != kJointReference &&
         !(ikArm && c == unit->ikArm))) {
      error = "the robot has no joint controller " + std::string{name} +
          " (one taking joint position targets)";
      return {nullptr, -1};
    }
    return {unit, c};
  }

  /* Puts controller `c`'s joints at `positions`, at rest or at `jointVelocities` (one per joint)
     when given, as its input (a diff_ik arm's: the TCP's pose there), as a frame restore does. */
  void SetJoints(
      RobotUnit& unit,
      int c,
      Span<real const> positions,
      Error& error,
      Span<real const> jointVelocities = {}) {
    MOCHI_ERROR_RETURN(error);
    std::vector<int> const& dofs = unit.controllers->Controllers()[c].dofs;
    MOCHI_ERROR_IF(
        positions.size() != dofs.size() ||
            (!jointVelocities.empty() && jointVelocities.size() != dofs.size()),
        error,
        "the joints do not fit the group");
    MOCHI_ERROR_RETURN(error);
    std::size_t const n = static_cast<std::size_t>(unit.robot->GetNumDofs());
    std::vector<real> pose(n);
    std::vector<real> velocities(n);
    unit.robot->GetArticulatedPose(Span<real>{pose.data(), n}, error);
    unit.robot->GetArticulatedJointVelocities(Span<real>{velocities.data(), n}, error);
    for (std::size_t i = 0; i < dofs.size(); ++i) {
      pose[dofs[i]] = positions[i];
      velocities[dofs[i]] = jointVelocities.empty() ? 0_r : jointVelocities[i];
    }
    unit.robot->SetArticulatedPoseFromJoints(Span<real const>{pose.data(), n}, error);
    unit.robot->SetArticulatedJointVelocities(Span<real const>{velocities.data(), n}, error);
    MOCHI_ERROR_RETURN(error);
    // As a frame restore: the controllers reset, the inputs start as after a reset (unless a
    // restore set them already) with this group's at the new positions, and the filters restart
    // there; the next decision's control applies them.
    unit.controllers->Reset();
    if (!inputsRestored) {
      SetInitialInputs();
      inputsRestored = true;
    }
    SeedFilters(unit);
    if (c == unit.ikArm) {
      unit.CurrentInput(c, unit.inputs[c]);
    } else {
      // The controller's reading there, so that it holds the joints at `positions`.
      Span<real const> const offsets = unit.controllers->MeasurementOffsets(c);
      for (std::size_t i = 0; i < dofs.size(); ++i) {
        real const offset = offsets.empty() ? 0_r : offsets[static_cast<std::size_t>(dofs[i])];
        unit.inputs[c][i] = offset != 0_r ? positions[i] + offset : positions[i];
      }
    }
    unit.ResetActions();
  }

  /* A pose for task object `object` drawn from pose class `poseClass` as a reset draws one, from
     random state `stream`: the class's offset applied to the object's declared pose, in its
     parent's frame, the parent placed as declared. */
  TransformRT SamplePoseClass(int object, std::string_view poseClass, uint64_t stream, Error& error)
      const {
    TaskObject const& o = objects[object];
    PoseDraw const draw{.object = o.name, .poseClass = std::string{poseClass}};
    DynamicArray<DREpisodeEntry> offsets;
    std::string detail;
    if (!SampleResetValues(stream, {&draw, 1}, config.poseClasses, offsets, detail)) {
      MOCHI_LOG_ERROR("TaskEnv: %s", detail.c_str());
      MOCHI_ERROR_SET(error, "the pose class is not defined");
      return {};
    }
    // At the episode's task root, where its reset placed the task.
    DynamicArray<ResolvedSpawn> const declared =
        ResolveResetState(task, {}, EpisodeWorldFromTask(), error);
    MOCHI_ERROR_RETURN(error, {});
    auto const* const spawn =
        std::find_if(declared.begin(), declared.end(), [&o](auto const& entry) {
          return o.name == entry.name.c_str();
        });
    auto const& v = offsets.front().value;
    // As ResolveResetState applies an offset: translation added, rotation pre-multiplied.
    TransformRT const parentFromSpawn{
        Quaternion(v[3], v[4], v[5], v[6]) * spawn->parentFromSpawn.GetRotation(),
        spawn->parentFromSpawn.GetTranslation() + Real3{v[0], v[1], v[2]}};
    TransformRT const worldFromParent = spawn->worldFromSpawn * Invert(spawn->parentFromSpawn);
    return FromFrame(ObjectAt(o, worldFromParent * parentFromSpawn));
  }
};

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
  s.spec.carriesEpisodeState = config.randomInitialStep || s.randomizer->HasStartup();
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
  BotScenePrefab scenePrefab = LoadBotScenePrefabFromFile(config.botScene, status);
  if (!status.IsOK()) {
    return Refuse(error, "cannot load " + config.botScene + ": " + status.GetDescription());
  }
  std::vector<std::string_view> bots;
  if (!ChooseBots(scenePrefab, config.slots, bots, error)) {
    return false;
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
    return Refuse(error, config.botScene + ": " + unknownType);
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
  std::vector<std::string> effectorJoints;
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
          ? InferRobot(*registry, entry.path.c_str(), unit->robotChoice.robot, inferError)
          : nullptr;
      if (inferred != nullptr) {
        unit->linkSets = RoleLinkSets(*inferred);
        if (unit == &s) {
          effectorJoints = inferred->EndEffectorJoints();
        }
      }
    }
  }
  s.effectorJointNames = effectorJoints;
  s.scenePlanes = ScenePlanes(
      std::string{View(scenePrefab.scene.baseScene)},
      GetBotSceneBaseRoot(config.botScene, View(scenePrefab.scene.baseScene)));
  if (!WriteRoleTargets(
          s.config.dr, s.robotChoice.bot, s.linkSets, effectorJoints, s.units.size() > 1, error)) {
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
    if (!problem.empty() ||
        !WriteRoleTarget(target, s.robotChoice.bot, s.linkSets, effectorJoints, problem)) {
      return Refuse(error, "events: " + event.name + ": " + problem);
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
  s.randomizer = dr::Randomizer::Create(
      {entries.data(), entries.size()}, Keys(), status, &drDetail, LabFields());
  if (!status.IsOK()) {
    return Refuse(error, "dr: " + (drDetail.empty() ? status.GetDescription() : drDetail));
  }
  DREpisode startup = s.randomizer->Draw(
      dr::Temporal::Startup,
      static_cast<int32_t>(startupEpisode),
      EpisodeSeed(config.seed, startupEpisode));
  // The given startup values of the episode the env is built for, if any; a reset refuses an
  // episode whose startup values differ.
  if (DREpisode const* const given =
          config.drValues ? GivenValues(*config.drValues, startupEpisode) : nullptr) {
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
                           elastoPlasticFriction = config.elastoPlasticFriction,
                           damping = physics.contactDamping,
                           dampedActors = &s.dampedActors](
                              BotEntry const& entry,
                              BotPrefab& prefab,
                              RobotRoles const* roles,
                              superdex::Error& editError) {
    // Mochi builds a skin's contacts from the prefab (see EditSkinContact).
    if (elastoPlasticFriction && prefab.skin) {
      prefab.skin->contact.preferElastoPlasticFriction = *elastoPlasticFriction;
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
    RobotRoles pinned = roles != nullptr ? *roles : RobotRoles{};
    if (roles != nullptr && choice != choices.end() &&
        !PinArmSets(pinned, *choice, prefab, {}, problem)) {
      MOCHI_LOG_ERROR("TaskEnv: %s", problem.c_str());
      MOCHI_ERROR_SET(editError, "the registry robot's armature or friction set fails");
    } else if (
        roles != nullptr && choice != choices.end() &&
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
        roles == nullptr && choice != choices.end() && !choice->actuators.empty() &&
        !EditScenePrefab(choice->actuators, prefab, problem)) {
      MOCHI_LOG_ERROR("TaskEnv: %s", problem.c_str());
      MOCHI_ERROR_SET(editError, "the robot actuators' prefab changes fail");
    }
  };
  // A registry robot's controllers are written into its scene entry before its bot is created,
  // from its bot's nominal prefab: the registry's changes without startup DR, so a model-based
  // controller's model stays nominal under mass and inertia DR.
  for (std::size_t k = 0; registry && k < s.units.size(); ++k) {
    RobotUnit& u = *s.units[k];
    std::optional<RobotRoles>& roles = unitRoles[k];
    auto const entry =
        std::find_if(scenePrefab.bots.begin(), scenePrefab.bots.end(), [&](BotEntry const& e) {
          return View(e.name) == u.robotChoice.bot;
        });
    if (entry == scenePrefab.bots.end()) {
      return Refuse(error, config.botScene + " has no bot '" + u.robotChoice.bot + "'");
    }
    RobotRoles const* const inferred =
        InferRobot(*registry, entry->path.c_str(), u.robotChoice.robot, error);
    if (inferred == nullptr) {
      return Refuse(error, config.botScene + ": " + error);
    }
    BotPrefab prefab = LoadBotPrefabFromFile(View(entry->path), status);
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
    if (!u.robotChoice.controllerModel.empty()) {
      roles->controllerModel = u.robotChoice.controllerModel;
    }
    for (auto const* specs : {&roles->armControllers, &roles->endEffectorControllers}) {
      for (auto const& [kind, spec] : *specs) {
        s.robotSpecs.insert(spec);
      }
    }
    s.controllerModels.insert(roles->controllerModel);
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
    if (!PinArmSets(*roles, u.robotChoice, prefab, patches, error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    if (!EditRegistryPrefab(
            *roles,
            u.robotChoice.controllers,
            armSpecOverrides,
            u.robotChoice.actuators,
            u.robotChoice.endEffectorJoints == "bot",
            prefab,
            error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    // An action filter on a JSC_V3 arm takes the place of its spec's filter: the arm runs in
    // setpoint mode and tracks the filter's reference.
    auto const armController = u.robotChoice.controllers.find(std::string{kArmController});
    bool const explicitMode = u.robotChoice.actuatorMode == "explicit";
    s.armStreams =
        ((armController != u.robotChoice.controllers.end() && armController->second == "jsc_v3") ||
         ExplicitJscV3Arm(
             u.robotChoice.controllers, u.robotChoice.actuatorMode, u.robotChoice.actuators)) &&
        std::any_of(
            config.actionFilters.begin(),
            config.actionFilters.end(),
            [](ActionFilterSpec const& f) { return f.controller == kArmController; });
    for (ActionFilterSpec const& filter : config.actionFilters) {
      if ((filter.kind == "ruckig" || filter.kind == "joint_qp") &&
          filter.controller == kArmController && filter.maxVelocity.empty() &&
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
        referenceParts.insert(actionSpec.controller);
      }
    }
    for (ActionFilterSpec const& filterSpec : config.actionFilters) {
      std::string const& arm = u.robotChoice.controllers[std::string{kArmController}];
      if (filterSpec.controller != kArmController || s.armStreams || arm == "actuator" ||
          arm == "idc_jsc") {
        referenceParts.insert(filterSpec.controller);
      }
    }
    if (u.robotChoice.driver.gravity != "none" &&
        !NominalModel(&*roles, prefab, u.driverModel, error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    if (DrawsEncoderOffsets(config) &&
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
    if (u.robotChoice.gravityCompensated && u.robotChoice.driver.gravity == "none" &&
        DrawsEncoderOffsets(config) && !NominalModel(&*roles, prefab, u.firmwareModel, error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    ArmJscV3Binding armBinding;
    if (!SetUpRegistryControllers(
            *roles,
            u.robotChoice.controllers,
            s.armStreams ? std::string{"none"} : u.robotChoice.armFilter,
            armSpecOverrides,
            u.robotChoice.actuators,
            referenceParts,
            u.robotChoice.endEffectorJoints == "bot",
            u.robotChoice.explicitActuators || explicitMode,
            explicitMode,
            u.driverModel,
            prefab,
            *entry,
            u.actuatorLimits,
            armBinding,
            error)) {
      return Refuse(error, config.botScene + ": " + error);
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
    if (u.robotChoice.armEffortLimitScale && !u.armEffort) {
      WarnArmEffortScaleUntaken(config.source.empty() ? config.botScene : config.source, u.slot);
    }
    // On a robot whose links carry no gravity (gravityCompensated), a JSC_V3 arm commands none, as
    // on a robot whose firmware compensates all of it; otherwise it commands all modeled gravity.
    if (u.robotChoice.gravityCompensated) {
      for (ControllerEntry& controller : entry->controllers) {
        if (std::string_view{controller.type.c_str()} != kJscV3Type) {
          continue;
        }
        picojson::value params;
        std::string const text{controller.params.c_str()};
        std::string problem;
        picojson::parse(params, text.begin(), text.end(), &problem);
        if (!problem.empty() || !params.is<picojson::object>()) {
          return Refuse(error, "a registry JSC_V3's params do not parse: " + problem);
        }
        params.get<picojson::object>()["gravityCompensation"] = picojson::value{"none"};
        controller.params = DynamicString{params.serialize().c_str()};
      }
    }
    std::vector<RobotActuator> listed;
    std::string unlisted;
    if (u.robotChoice.gravityCompensated &&
        (u.robotChoice.controllers[std::string{kArmController}] == "idc_jsc" ||
         (ParseActuators(u.robotChoice.actuators, listed, unlisted) &&
          std::any_of(listed.begin(), listed.end(), [](RobotActuator const& a) {
            return a.inverseDynamics.has_value();
          })))) {
      return Refuse(
          error,
          "idc_jsc and pd_gravity_comp compensate the robot's gravity themselves; set "
          "gravityCompensated false");
    }
    if (std::any_of(
            config.actionFilters.begin(),
            config.actionFilters.end(),
            [](ActionFilterSpec const& f) { return f.kind == "joint_qp"; }) &&
        !CreateArmJointQp(*roles, prefab, armSpecOverrides, armBinding, s.armJointQp, error)) {
      return Refuse(error, config.botScene + ": " + error);
    }
    for (std::size_t f = 0; f < config.actionFilters.size(); ++f) {
      ActionFilterSpec const& filter = config.actionFilters[f];
      if (filter.kind != "diff_ik") {
        continue;
      }
      std::string overrides = filterOverrides[f];
      auto const spec = roles->armControllers.find("ik_jsc");
      if ((spec != roles->armControllers.end() &&
           !WriteFilterDraws(
               {entries.data(), entries.size()},
               startup,
               filter.controller,
               spec->second,
               overrides,
               error)) ||
          !CreateArmIk(*roles, prefab, overrides, config.physicsHz, s.armIk, error)) {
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
      return Refuse(error, config.botScene + " has no bot '" + choice.bot + "'");
    }
    BotPrefab const prefab = LoadBotPrefabFromFile(View(entry->path), status);
    if (!status.IsOK()) {
      return Refuse(error, "cannot load " + std::string{entry->path.c_str()});
    }
    std::set<std::string> referenceParts;
    for (ActionSpec const& actionSpec : config.actions) {
      if (!actionSpec.command.empty()) {
        referenceParts.insert(actionSpec.controller);
      }
    }
    for (ActionFilterSpec const& filterSpec : config.actionFilters) {
      referenceParts.insert(filterSpec.controller);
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
    if (std::find(bots.begin(), bots.end(), View(entry.name)) != bots.end() &&
        !internal::SetUpControllerModels(
            entry, std::filesystem::path{config.botScene}.parent_path().string(), error)) {
      return Refuse(error, config.botScene + ": " + error);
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
  BotScene loaded = LoadBotScene(
      s.scene,
      scenePrefab,
      GetBotSceneBaseRoot(config.botScene, View(scenePrefab.scene.baseScene)),
      {bots.data(), bots.size()},
      edit,
      context,
      s.robotics,
      status);
  if (!status.IsOK()) {
    std::string const unknown = ControllerProblem(scenePrefab, bots, &UnknownJointPdKey);
    return Refuse(
        error,
        "cannot build the bots of " + config.botScene + ": " + status.GetDescription() +
            (unknown.empty() ? "" : " (" + unknown + ")"));
  }
  s.botScene.emplace(std::move(loaded));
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
    } else if (backwardEuler) {
      solver.nonLinearSolver.relStepTol = kBackwardEulerRelStepTol;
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
  s.task = LoadBotTaskPrefabFromFile(config.task, status);
  if (!status.IsOK()) {
    return Refuse(error, status.GetDescription());
  }
  s.criteriaAtDecisions = TaskCriteriaAt(config) == names::kTaskCriteriaAtDecision;
  s.senseLive = config.senseTiming != names::kSenseTimingPrevious;
  s.worldFromTask = ComputeWorldFromTask(scenePrefab.scene, s.task);
  s.physicsHz = config.physicsHz > 0 ? config.physicsHz : s.task.physicsHz;
  if (config.physicsHz > 0 && s.task.physicsHz > 0 && config.physicsHz != s.task.physicsHz) {
    LogOncePerProcess(
        "TaskEnv: physicsHz " + std::to_string(config.physicsHz) +
            " (the lab's, a variant's or a tool's) replaces " + config.task + "'s " +
            std::to_string(s.task.physicsHz),
        /*warning=*/true);
  }
  if (s.physicsHz <= 0 || s.physicsHz % config.controlHz != 0) {
    return Refuse(
        error,
        (config.physicsHz > 0 ? "the env's" : config.task + ":") +
            std::string{" physicsHz must be a positive multiple of controlHz"});
  }
  double const episodeS = config.episodeS > 0.0 ? config.episodeS : s.task.timeLimitS;
  s.maxSteps = config.maxSteps > 0 ? config.maxSteps
                                   : static_cast<int>(std::lround(episodeS * config.controlHz));
  if (s.maxSteps <= 0) {
    return Refuse(error, config.task + ": the task sets no timeLimitS");
  }
  if (!s.SpawnTaskObjects(startup, error) || !s.CheckCriteria(error) || !s.SetContactPairs(error) ||
      !s.SetContactDefaults(physics.contactDamping, error)) {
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
  if (!s.CheckResetDraws(error)) {
    return false;
  }

  for (std::size_t k = 0; k < s.units.size(); ++k) {
    RobotUnit& u = *s.units[k];
    std::optional<RobotRoles> const& roles = unitRoles[k];
    u.controllers = RobotControllers::Bind(
        *s.botScene, *s.robotics, s.botScene->GetBotScenePrefab(), u.robotChoice.bot, error);
    if (!u.controllers) {
      return false;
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
      if (!registry) {
        auto const entry =
            std::find_if(scenePrefab.bots.begin(), scenePrefab.bots.end(), [&u](BotEntry const& e) {
              return View(e.name) == u.robotChoice.bot;
            });
        BotPrefab const nominal = entry == scenePrefab.bots.end()
            ? BotPrefab{}
            : LoadBotPrefabFromFile(View(entry->path), status);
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
    if (!u.firmwareModel.empty() &&
        !u.controllers->SetFirmwareGravity(u.firmwareModel, roles->armJoints, error)) {
      return false;
    }
    u.robot = u.controllers->Robot();
    if (roles) {
      u.targetConstraints = roles->targetConstraints;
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
  if (config.deskLoad.mass != 0.0 && !s.BindDeskLoad(*unitRoles.front(), error)) {
    return false;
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
  if (std::string const problem = CheckJointQpFaultTerminations(config, s.prefix);
      !problem.empty()) {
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
      // A command's output, bound after the actions (CheckGainCommands checks it).
      auto const output = [&s](std::string name) {
        return [&s, name = std::move(name), slot = -1]() mutable {
          Outputs const& outputs = s.components->Values();
          if (slot < 0) {
            slot = outputs.Find(name);
          }
          return slot < 0 ? Span<float const>{} : outputs.Read(slot);
        };
      };
      if (actionSpec.posture.empty()) {
        unit->actionManager.AddStream(
            c,
            output(actionSpec.stream + ".stream"),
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
          output(actionSpec.stream + ".posture_stream"),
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
           .clip = actionSpec.clip});
      continue;
    }
    std::optional<ActionSlice> slice = s.MakeSlice(*unit, actionSpec, c, error);
    if (!slice) {
      return false;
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
      !CheckGainCommands(config, s.components->Values(), error) || !s.BindStation(error) ||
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

  s.randomizer->Bind(*s.botScene, status, &drDetail, [&s](std::string_view selector) {
    return s.DelayTarget(selector);
  });
  s.randomizer->ApplyStartup(startup, status);
  if (!status.IsOK()) {
    return Refuse(error, "dr: " + (drDetail.empty() ? status.GetDescription() : drDetail));
  }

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
  return _impl->WorldFromFrame();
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
  return found != nullptr ? s.FromFrame(found->resetWorld) : TransformRT{};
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
       {&config.source, &config.baseSource, &config.task, &config.robots, &config.sharedIk.spec}) {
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
  std::vector<std::string_view> const bots(s.loadedBots.begin(), s.loadedBots.end());
  files.merge(CollectBotSceneFiles(config.botScene, {bots.data(), bots.size()}, error));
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

bool TaskEnv::HasCameraClock(std::string_view name) const {
  BotScene const& bots = *_impl->botScene;
  RoboticsContext const* const context = bots.GetRoboticsContext();
  for (SensorHandle const handle : bots.FindSensorsByType(SensorCamera::TypeName())) {
    auto const* const camera = static_cast<SensorCamera const*>(context->GetSensor(handle));
    if (camera->GetName() == name) {
      return HasInputs(bots, handle, *camera);
    }
  }
  return false;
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
  _impl->DepenetrationMinima(bodyMin, selfMin, error);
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
