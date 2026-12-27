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

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/guarded.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <picojson/picojson.h>
#include <simple_reflection/simple_reflection.h>
#include <superdex/control/collision_geometry.h>
#include <superdex/control/controller_setup.h>
#include <superdex/control/joint_qp.h>
#include <superdex_lab/component.h>
#include <superdex_lab/composed_lab.h>
#include <superdex_lab/controllers/lab_joint_actuators.h>
#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/params.h>
#include <superdex_lab/reset_sampler.h>
#include <superdex_lab/robots.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_recorder/episode_restorer.h>
#include <superdex_recorder/frame_bank.h>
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
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>
#include <algorithm>
#include <array>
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

namespace superdex::lab {

using mochi::Actor;
using mochi::ActorHandle;
using mochi::ArticulatedDofInfo;
using mochi::ArticulatedShapeInfo;
using mochi::Context;
using mochi::DynamicString;
using mochi::Error;
using mochi::ErrorAssert;
using mochi::Quaternion;
using mochi::real;
using mochi::Real3;
using mochi::Scene;
using mochi::Span;
using mochi::TransformRT;

using robotics::BotScene;
using robotics::BotScenePrefab;
using robotics::BotTaskPrefab;
using robotics::DREpisode;
using robotics::DREpisodeList;
using robotics::RoboticsContext;
using robotics::SensorBase;
using robotics::SensorCamera;
using robotics::SensorDelayLine;
using robotics::SensorFunction;
using robotics::SensorGaussianNoise;
using robotics::SensorGraph;
using robotics::SensorOutlierInjection;
using robotics::SensorTemporalWindow;
using robotics::SensorUniformNoise;
using robotics::TaskObjectPoseLookup;
using robotics::TerminationMonitor;
using robotics::TerminationOutcome;

// The env's internals, shared by task_env.cpp and the task_env_*.cpp files that implement its
// managers.
namespace task_env_internal {

/* The next of the process's env and reset serials (see TaskEnv::Serial). */
uint64_t NextSerial();

/* The DR key aliases recognized by lab config resolution. */
Span<dr::KeyAlias const> LabDrKeys();

// A controller's failed-update feature, "<controller>.fault" (see RobotControllers::Faulted).
inline constexpr std::string_view kFaultSuffix = ".fault";

// The registry robot's arm and end-effector controllers (see SetUpRegistryControllers).
inline constexpr std::string_view kArmController = "arm";

// An actuator part's lab controller (see SetUpRegistryControllers).
inline constexpr std::string_view kActuatorPartType = "LAB_JOINT_ACTUATORS";

// A JSC_V3 / OSC_V3 arm's controller types (see robot_setup.h).
inline constexpr std::string_view kJscV3Type = robotics::ControllerJscV3::TypeName();
inline constexpr std::string_view kOscV3Type = robotics::ControllerOscV3::TypeName();

/* Sets `error` and returns false, for a build step the config stops. */
inline bool Refuse(std::string& error, std::string message) {
  error = std::move(message);
  return false;
}

/* The robot's named link sets by the name features read them by (see SlotBot::linkGroups):
   "groups.<group>", "fingers.<finger>.groups.<group>" and "fingers.*.groups.<group>" (every
   finger's together). A registry finger's tip link is its group "tipLink". */
using LinkSets = std::map<std::string, std::vector<std::string>>;

/* `names` as a glob that matches exactly them: "{a,b,...}". */
inline std::string Alternatives(std::vector<std::string> const& names) {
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

inline std::string_view View(DynamicString const& text) {
  return {text.c_str(), text.size()};
}

/* The entry of `values` for episode `episode` (its index; with `cycle`, episode mod the list's
   size: LabConfig::drValuesCycle), or null. */
inline DREpisode const* GivenValues(DREpisodeList const& values, int64_t episode, bool cycle) {
  int64_t const size = static_cast<int64_t>(values.episodes.size());
  int64_t const index = cycle && size > 0 ? ((episode % size) + size) % size : episode;
  for (DREpisode const& entry : values.episodes) {
    if (entry.index == index) {
      return &entry;
    }
  }
  return nullptr;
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

/* The measurement graph's delay lines and live sensors a `sensor/<glob>` or
   `bot/<bot>/sensor/<glob>` selector names (see TaskEnv::Impl::DelayTarget), and the delay bounds
   every selector of the env shares. */
struct SensorDelays {
  std::vector<SensorDelayLine*> lines;
  std::vector<std::string> nodes;
  std::vector<SensorBase*> sensors;
  std::map<SensorDelayLine const*, DelayBounds>* bounds = nullptr;
};

/* `overrides`, a merge patch on an IK-JSC spec, with targetFilter "none" removing the spec's
   jsc.ik.target_filter (a null in the patch), so that the IK takes each pose input as a step goal;
   `overrides` as it is for "spec". */
inline std::string IkTargetFilterOverrides(
    std::string const& overrides,
    std::string const& targetFilter) {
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

/* Writes the fields `over` sets into `params`, keeping its others. */
inline void Overlay(
    mochi::ContactPairParamsOverride const& over,
    mochi::ContactPairParamsOverride& params) {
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

inline std::string JointOfDof(Actor const& robot, std::size_t dof) {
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

} // namespace task_env_internal

using task_env_internal::ActionDelay;
using task_env_internal::Alternatives;
using task_env_internal::ArmEffortTaker;
using task_env_internal::Bounds;
using task_env_internal::DelayBounds;
using task_env_internal::GivenValues;
using task_env_internal::IkTargetFilterOverrides;
using task_env_internal::JointOfDof;
using task_env_internal::kActuatorPartType;
using task_env_internal::kArmController;
using task_env_internal::kFaultSuffix;
using task_env_internal::kJscV3Type;
using task_env_internal::kOscV3Type;
using task_env_internal::LabDrKeys;
using task_env_internal::LinkSets;
using task_env_internal::NextSerial;
using task_env_internal::Overlay;
using task_env_internal::Refuse;
using task_env_internal::SensorDelays;
using task_env_internal::View;

/* A robot the env drives: the robot of a lab's only slot, or one slot's of a lab of several
   (LabConfig::slots). Its feature, controller and action names start with `prefix`. */
struct RobotUnit {
  /// The task objects by name, each with its pose in the world now.
  using ObjectPoses = std::vector<std::pair<std::string, std::function<TransformRT()>>>;

  /// The slot's name and choice, and "<slot>." when the lab's names start with it (NamesSlots).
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
  bool keepsPlan = false; // TaskEnv::KeepPlan
  bool hasPlan = false; // a plan kept since the last reset
  /// The plan's inputs of the same steps, while the action manager keeps one.
  std::deque<std::vector<std::vector<real>>> delayedPlan;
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
  /// The robot's named link sets (`end_effector.<set>.<rest>` features and `<slot>/groups/<g>`
  /// role targets) and end-effector joints by name (empty: every joint).
  LinkSets linkSets;
  std::vector<std::string> effectorJointNames;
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
  /// Deferred arm V3 params when SetUpRegistryControllers skips URDF export on composed slots.
  ArmJscV3Binding armV3Binding;
  /// Passive DOF indices in `robot` matching the composed slot model's passive joints, resolved
  /// once per slot and shared by idc_jsc, JointQP, DiffIK, and SharedIK.
  std::vector<int> passiveDofs;
  /// The robot's bot, whose prefab has its links' kinematics.
  robotics::Bot const* bot = nullptr;
  /// The link that the robots registry mounts on its arm, by name; empty without a registry.
  std::string mountLink;
  /// Its end effectors (see TaskEnv::CommandedEndEffectors): each one's links and their parents, by
  /// index in the bot, first the link its arm carries; and the controller whose tool pose places
  /// that link, with the link's pose in the tool, or -1 where joint inputs place it.
  struct Effector {
    std::vector<int> links;
    std::vector<int> parents;
    int poseController = -1;
    TransformRT toolFromFirst{};
  };
  std::vector<Effector> effectors;
  /// The diff_ik filter's arm IK until the filter takes it, and non-owning pointer after binding.
  ArmIk armIk;
  bool armStreams = false;
  control::IkReferenceGenerator const* diffIk = nullptr;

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
     joint-position input to the live encoder reading under SlotBot::jointInputsAtReset "measured";
     an uncommanded held joint controller (no driving action term) shifts its held home target into
     encoder space (q_home + offset) so encoder DR produces zero reset jump. */
  void SetInitialInputs() {
    bool const measuredJoints = robotChoice.jointInputsAtReset == "measured";
    for (std::size_t c = 0; c < inputs.size(); ++c) {
      if (inputKinds[c] == kPose || (measuredJoints && inputKinds[c] == kJointPositions)) {
        CurrentInput(static_cast<int>(c), inputs[c]);
      } else {
        inputs[c] = initialInputs[c];
        bool const isJoint = inputKinds[c] == kJointPositions || inputKinds[c] == kJointReference;
        if (isJoint && !actionManager.Drives(static_cast<int>(c))) {
          std::vector<int> const& dofs = controllers->Controllers()[c].dofs;
          for (std::size_t i = 0; i < dofs.size() && i < inputs[c].size(); ++i) {
            if (real const offset = controllers->MeasurementOffset(dofs[i]); offset != 0_r) {
              inputs[c][i] += offset;
            }
          }
        }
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
    delayedPlan.clear();
    hasPlan = actionManager.KeepsPlan();
    if (hasPlan) {
      delayedPlan.push_back(inputs);
    }
    for (int c = 0; keepsPlan && c < isize(inputs); ++c) {
      hasPlan = hasPlan || controllers->SourceOf(c) != nullptr;
    }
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
     measurement offset), unconditionally (used by ReadJoints and partner slices of bimanual
     cross_arm diff_ik). */
  JointState ReadJointsUnconditional() {
    auto const dofs = static_cast<std::size_t>(robot->GetNumDofs());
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

  /* The joints now as the encoders read them, when there are action filters, which read them;
     empty otherwise. */
  JointState ReadJoints() {
    return actionManager.Filters() ? ReadJointsUnconditional() : JointState{};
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
      std::size_t& leaves) const;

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
      delayedPlan.clear();
      return inputs;
    }
    if (actionManager.KeepsPlan()) {
      delayedPlan.push_back(PlannedInputs());
      while (delayedPlan.size() > static_cast<std::size_t>(delay->steps) + 1) {
        delayedPlan.pop_front();
      }
    }
    delayed.push_back(inputs);
    delayedDecisions.push_back(decided);
    while (delayed.size() > static_cast<std::size_t>(delay->steps) + 1) {
      delayed.pop_front();
      delayedDecisions.pop_front();
    }
    return delayed.front();
  }

  /* The inputs DelayedInputs last gave: the ones the controllers took at the last physics step. */
  [[nodiscard]] std::vector<std::vector<real>> const& InputsInForce() const {
    return delayed.empty() ? inputs : delayed.front();
  }

  /* The plan's inputs of the same moment: the held ones, with those that correct a plan as the
     plan has them (ActionManager::KeepPlan). */
  [[nodiscard]] std::vector<std::vector<real>> PlanInForce() const {
    if (!actionManager.KeepsPlan()) {
      return InputsInForce(); // a TargetSource's plan alone
    }
    return delayedPlan.empty() ? PlannedInputs() : delayedPlan.front();
  }
  [[nodiscard]] std::vector<std::vector<real>> PlannedInputs() const {
    std::vector<std::vector<real>> planned = inputs;
    for (std::size_t c = 0; c < planned.size(); ++c) {
      if (std::vector<real> const* const plan = actionManager.Plan(static_cast<int>(c))) {
        planned[c] = *plan;
      }
    }
    return planned;
  }
  /* Fills `effectors`, with the robot as built, before any encoder offset. */
  void FindEffectors();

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

namespace task_env_internal {

/* What an action slice's values are relative to (ActionSlice::Params::from), from its deltaFrom. */
inline ActionSlice::From SliceFrom(ActionSpec const& actionSpec) {
  if (actionSpec.deltaFrom == names::kDeltaFromTarget ||
      actionSpec.deltaFrom == names::kDeltaFromFilter ||
      actionSpec.deltaFrom == names::kDeltaFromStop) {
    return ActionSlice::From::Target;
  }
  return actionSpec.deltaFrom == names::kDeltaFromMeasured ? ActionSlice::From::Measured
                                                           : ActionSlice::From::Nothing;
}

} // namespace task_env_internal

using task_env_internal::SliceFrom;

enum class SmoothingOverride { None, Width, WidthAndThreshold };

struct TaskEnv::Impl final : ComponentHost, RobotUnit {
  struct TaskObject {
    struct PooledCandidate {
      std::string prefabName;
      std::string instanceName;
      std::vector<Actor*> actors;
      std::vector<Actor*> links;
      std::vector<TransformRT> spawnFromActor;
      /// Initial articulated joint poses saved at spawn for clean episode reactivation.
      std::vector<std::vector<real>> initialArticulatedPoses;
      /// Original contact layers saved at spawn: actors in order, followed by links in order.
      std::vector<std::string> contactLayers;
      /// Other scene actors that had contact enabled with actors[a] at startup (for exact
      /// disable/restore across parking, including actors with an empty default contact layer).
      std::vector<std::vector<std::pair<ActorHandle, std::pair<bool, bool>>>> startupContacts;
      /// Per-candidate startup DR prefab diff (empty when startup DR did not edit this object).
      std::string editJson;
      /// Constraints between two of this candidate's actors or links and their built stiffness,
      /// cached on first ScaleConstraints while active.
      std::optional<std::vector<std::pair<Constraint*, real>>> constraints;
      /// Canonical objectFrame override for this candidate (else LabConfig::objectFrames /
      /// identity).
      TransformRT actorFromObject{};
      /// Mochi-derived intrinsic properties (read from Actor::GetMass / Actor::GetAabbLocal at
      /// build).
      float derivedMass = 0.0f;
      std::array<float, 3> derivedBboxExtents{};
    };

    std::string name;
    std::string activePrefab;
    std::size_t activeIndex = 0;
    std::size_t candidateCount = 1;
    robotics::PrefabSelectionMode selectionMode = robotics::PrefabSelectionMode::PerEnv;
    std::vector<Actor*> actors;
    /// An articulated object's link actors (its first actor's), the root link first; empty for a
    /// rigid object.
    std::vector<Actor*> links;
    /// Each actor's pose in the spawn's frame, which stays fixed as the spawn moves.
    std::vector<TransformRT> spawnFromActor;
    /// The object's frame in its first actor's frame (LabConfig::objectFrames or candidate
    /// objectFrame); identity when neither names one.
    TransformRT actorFromObject{};
    /// Active candidate's Mochi-derived mass [kg] and local bbox extents [m] (read at build time).
    float derivedMass = 0.0f;
    std::array<float, 3> derivedBboxExtents{};
    TransformRT resetWorld{};
    /// Whether a support force (the Support effect) acts on the object.
    bool supported = false;
    /// The constraints between two of its actors or links and their stiffness, both read at the
    /// first ScaleConstraints (the scene owns the constraints for the env's life).
    std::optional<std::vector<std::pair<Constraint*, real>>> constraints;
    /// Non-empty only for PerEpisode PrefabSelection: every candidate spawned at startup.
    std::vector<PooledCandidate> pool;
  };

  struct PrefabDraw {
    std::string object;
    std::vector<std::string> prefabs;
    robotics::PrefabSelectionMode mode = robotics::PrefabSelectionMode::PerEnv;
  };

  LabConfig config;
  ComposedLabResolution composed;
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
  /// The robot's link that an object starts on, by the object, and its pose in the robot's start
  /// pose: the object's `parent`, where one names a link.
  struct LinkParent {
    Actor const* link = nullptr;
    TransformRT worldFromLink;
  };
  std::map<std::string, LinkParent, std::less<>> linkParents;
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
  std::vector<PrefabDraw> prefabDraws;
  /// PerEnv PrefabSelection draws resolved at startup (SpawnPrefabDRKey -> scalar index entry).
  DynamicArray<robotics::DREpisodeEntry> startupPrefabEntries;
  /// True when any PerEnv PrefabSelection has > 1 candidates (env carries startup choice state).
  bool hasRandomStartupPrefab = false;
  bool hasPostResetMassDr = false;
  /// Every robot the env drives: this unit first, then the further slots' robots (owned by
  /// `slotUnits`), in the bot scene's slot order.
  std::vector<RobotUnit*> units;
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
  /// The arm's joint trajectory filter limits, which a ruckig or joint_qp filter on the arm
  /// defaults to.
  std::optional<control::JointTrajectoryFilterConfig> armJointFilter;
  /// The arm's nominal model and spec for a joint_qp filter on it.
  lab::ArmJointQp armJointQp;
  /// The last decision's action and the one before it, zeros after a reset (the `action` and
  /// `action.previous` features).
  std::vector<float> lastAction;
  std::vector<float> previousAction;
  /// Actions a reset event queued to replace the policy's at the episode's first decisions
  /// (StepContext::ReplayActions), whole rows of the action's width, and the next row's index.
  std::vector<float> replayActions;
  std::size_t replayNext = 0;
  bool lastStepReplayed = false;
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
  /// The values drawn for each DR key this episode (see SetDrValues), the startup keys' from when
  /// the env is built.
  std::map<std::string, std::vector<float>, std::less<>> drValues;
  /// Every DR key the lab declares, startup keys a variant drops included, and its draws' width.
  std::vector<std::string> drKeys;
  std::map<std::string, int, std::less<>> drWidths;
  /// The record row read after the last decision's physics or at the last reset (see
  /// ReadRecords), and the one snapshotted at the last reset or step, before the components'
  /// Advance.
  std::vector<float> recordStage;
  std::vector<float> recordRow;
  FeatureScene features;
  /// Rigid scene entities (`LabConfig::entities`) by role. ReaderOf copies `features` and appends
  /// them on each lookup so task objects stay separate and new poses stay visible.
  std::vector<std::pair<std::string, Actor*>> rigidEntities;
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
  /// The `substeps:<feature>` readers, with one sample per physics substep in the last decision:
  /// the physics step of its last sample (-1 before the decision's first) and how many substeps
  /// it sampled (fewer than `substeps` when the decision's physics ended early).
  struct Substeps {
    FeatureReader reader;
    std::vector<float> values;
    int64_t step = -1;
    int count = 0;
  };
  mutable std::vector<std::unique_ptr<Substeps>> substepFeatures;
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
  std::map<Actor const*, SmoothingOverride> smoothedActors;
  // Bot prefab edits precede actor creation. Instance names, unlike actor names, are unique.
  std::map<std::string, SmoothingOverride> smoothedSkins;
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
  /// Whether a physics step has solved since the last reset (see FeatureScene::solved).
  bool solved = false;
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
    /// The listed body pairs (ResetDepenetration::bodyPairs) as indices into `bodies`.
    std::vector<std::pair<int, int>> bodyPairs;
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
    /// The current draw's ResetDepenetrationStats::counterpartActed, pairActed, bodyMinBefore and
    /// pairMinBefore.
    bool drawCounterpartActed = false;
    bool drawPairActed = false;
    double drawBodyMinBefore = 0.0;
    double drawPairMinBefore = 0.0;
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
  /// The robot controllers components drive (ComponentHost::ControllerId), by id.
  std::vector<std::pair<RobotUnit*, int>> boundControllers;
  /// The cameras components read (ComponentHost::CameraId), by id.
  std::vector<SensorCamera const*> boundCameras;
  /// The contact bodies components bound (ComponentHost::ContactBody), by id: each its actors that
  /// have contact parameters.
  std::vector<std::vector<Actor*>> contactBodies;
  /// Each actor pair (the lower handle first) between distinct bound contact bodies, with its
  /// override when the env was built (none for no override), snapshotted after startup DR and
  /// before any reset; and the pairs changed since the last reset, which the next reset returns to
  /// it. Keyed by handle, so that their order does not depend on where the actors live in memory.
  std::map<std::pair<ActorHandle, ActorHandle>, std::optional<mochi::ContactPairParamsOverride>>
      builtPairs;
  std::set<std::pair<ActorHandle, ActorHandle>> changedPairs;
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
  /// LabConfig::entities' actors by role.
  std::vector<std::pair<std::string, Actor*>> entityActors;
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
  [[nodiscard]] Actor* FindActor(std::string_view suffix, std::string& error) const;

  /* Task object `name`, or null with `error` set when the task has none. */
  TaskObject const* Object(std::string_view name, Error& error) const;

  /* The actor that carries a task object's frame: its first actor, or an articulated object's root
     link (an articulated actor's own root transform stays where it was placed while its links
     move). */
  static Actor const* FrameActor(TaskObject const& object);

  /* A task object's pose in the world: its frame on its first actor (see
     TaskObject::actorFromObject). */
  /* Gives `object`'s reset pose the sign of its restored frame's rotation in `episode`: Mochi may
     hold a restored articulation's root rotation with the other sign, and a bank's rotations keep
     the sign of the demos' turning (an object turning many times, such as a screw). */
  static void
  SignAsBanked(TaskObject& object, recorder::BankEpisode const& episode, std::size_t frame);

  static TransformRT WorldFromObject(TaskObject const& object);

  /* The bodies a dynamic task object moves: its dynamic
     rigid actors, or a free-root articulated object's links, root first (a tool's handle, whose
     local z is its shaft); none for a static object. */
  std::vector<Actor const*> ObjectBodies(TaskObject const& object) const;

  /* The object's pose in the world with its spawn at `worldFromSpawn`, and back. */
  static TransformRT ObjectAt(TaskObject const& object, TransformRT const& worldFromSpawn);
  static TransformRT SpawnAt(TaskObject const& object, TransformRT const& worldFromObject);

  /* Lists the scene's top-level rigid and articulated actors for the finite check. */
  void TrackActors();

  /* Sets the lab's contact pair overrides (LabConfig::contactPairs) over the pairs' own. */
  [[nodiscard]] bool SetContactPairs(std::string& error);

  /* Replaces legacy 5 mm smoothing on every contact actor after spawn. Also writes
     LabConfig::elastoPlasticFriction, when set, to every actor with contact parameters, and
     `physics.contactDamping`, when set, to every such actor
     whose damping is 0 (a skinned bot's skin included, which the bot's prefab edit also set before
     the skin was built). Only the friction and damping overrides require every collider to
     have contact parameters. */
  [[nodiscard]] bool SetContactDefaults(PhysicsProfileSettings const& physics, std::string& error);

  /* Spawns every reset-state object at its declared pose, from its prefab as startup DR edits it.
   */
  [[nodiscard]] bool
  SpawnTaskObjects(DREpisode const& startup, int64_t startupEpisode, std::string& error);

  /* Parks an inactive pooled candidate out of bounds (z = -100 - 2 * parkSlot) with collision
     disabled, zero velocity, pinned boundary conditions, and hidden from BotScene. */
  void ParkPooledCandidate(TaskObject::PooledCandidate& candidate, int parkSlot, Error& error);

  /* Activates candidate `activeIdx` of pooled `object` at `worldFromSpawn`, parking all other
     candidates in its pool and updating BotScene aliases + active handles + ObjectEdits. */
  void ActivatePooledCandidate(
      TaskObject& object,
      std::size_t activeIdx,
      TransformRT const& worldFromSpawn,
      Error& error);

  /* Refreshes Mochi-derived mass for all task objects and pooled candidates (called in ApplyDR
     during BeginEpisode so startup & reset body.mass / body.density / body.mass_com edits are
     reflected in <object>.mass and <object>.descriptor before any observation is read). */
  void RefreshObjectMassMetrics();

  /* Clears or re-applies parked boundary conditions on inactive pooled candidates around DR
     applications (Mochi refuses center-of-mass edits on actors with translation BCs). */
  void SetParkedBoundaryConditions(bool pinned, Error& error);

  /* Binds the station randomization's features (LabConfig::station), or returns false with `error`
     set. */
  [[nodiscard]] bool BindStation(std::string& error);

  /* Binds the base-pose randomization (LabConfig::basePose): its scale feature and the robots'
     mounts, or returns false with `error` set. */
  [[nodiscard]] bool BindBasePose(std::string& error);

  /* Moves the robots' mounts by the episode's offsets, each from its own draw. */
  void MoveMounts(uint64_t seed, Error& error);

  /* An episode's station α: uniform between its features' values, 1 without a station. */
  [[nodiscard]] float DrawStationAlpha(uint64_t seed) const;

  /* The current episode's task root: the station's (StationTaskRoot) with one, else the scene's. */
  [[nodiscard]] TransformRT EpisodeWorldFromTask() const;
  /* Moves the parents of `task`'s objects that are links to `linkParents`. */
  bool BindLinkParents(std::string& error);
  /* ResolveResetState of `task` at `worldFromRoot`, with the objects on links there. */
  mochi::DynamicArray<robotics::ResolvedSpawn> ResolveObjects(
      mochi::DynamicArray<robotics::DREpisodeEntry> const& values,
      TransformRT const& worldFromRoot,
      Error& error) const;
  /* Refuses an episode that starts with one of these links elsewhere: its object didn't follow. */
  void CheckLinkParents(Error& error) const;

  /* The task root of an episode with station α: moved 1 − α of the way to the station's pose at
     α = 0, along the line and the shortest arc. */
  [[nodiscard]] TransformRT StationTaskRoot(float alpha) const;

  /* Refuses a declared global that nothing reads, which would change nothing; run once every
     reader is bound. */
  [[nodiscard]] bool CheckGlobalsRead(std::string& error) const;

  /* Checks that resets can draw the episodes' values: every pose class they name is defined. */
  [[nodiscard]] bool CheckResetDraws(std::string& error) const;

  /* Checks that every criterion's references resolve, so a typo cannot silently never decide. */
  [[nodiscard]] bool CheckCriteria(std::string& error) const;

  TransformRT ObjectFromBase(TaskObject const& object) const;

  void ResetControllers();

  /* What the env's feature names refer to (see FeatureScene), before any component's poses. */
  FeatureScene Features();

  /* Binds LabConfig::entities to their scene actors, before Features() makes them poses. */
  [[nodiscard]] bool BindEntities(std::string& error);

  /* `unit`'s live tool pose and held input of each pose input, and a registry robot's tool center
     point on its arm controller when that takes no pose input, in its own task frame. */
  static void AddToolFeatures(RobotUnit const& unit, FeatureScene& featureScene);

  /* The unit whose task frame defines task-object poses and gravity_from_base: in a single-slot
     lab, the robot itself; in a multi-slot lab where exactly one slot sets taskFrame, that slot;
     otherwise the first unit. */
  RobotUnit const* TaskFrameUnit() const {
    if (units.size() > 1) {
      RobotUnit const* chosen = nullptr;
      for (RobotUnit const* u : units) {
        if (!u->robotChoice.taskFrame.empty()) {
          if (chosen != nullptr) {
            return this;
          }
          chosen = u;
        }
      }
      if (chosen != nullptr) {
        return chosen;
      }
    }
    return this;
  }

  /* `unit`'s links, for link poses, link sets and contact features, and its skin, if that has a
     collision shape and no robot before it gave one. */
  void AddLinkFeatures(RobotUnit const& unit, FeatureScene& featureScene) const;

  /* `unit`'s joint groups: each controller's, and the whole robot by its bot name. */
  /* A diff_ik filter's conditioning features, `<group>.ik.*` (see IkConditioning). */
  static void
  AddConditioning(std::string const& group, ActionFilter const& filter, FeatureScene& featureScene);

  /* A diff_ik filter's Cartesian reference features, `<group>.filter.tcp_pose`, `.tcp_twist` and
     `.tcp_acceleration` (see TcpReference), in the frame and axes of `<group>.tcp`'s pose. */
  static void AddTcpReference(
      RobotUnit const& unit,
      std::string const& group,
      ActionFilter const& filter,
      FeatureScene& featureScene);

  static void AddJointGroups(RobotUnit const& unit, FeatureScene& featureScene);

  /* A reader of component output `name` ("<instance>.<output>") as it stands when called: empty
     for a name no component declares. The components are bound after the actions, so a slice
     checks its output once they are (CheckGainCommands, CheckOffsetOutputs). */
  [[nodiscard]] std::function<Span<float const>()> ComponentOutput(std::string name) const;

  /* The action slice `actionSpec` drives controller `c` of `unit` with, or nothing with `error`
     set. */
  std::optional<ActionSlice>
  MakeSlice(RobotUnit const& unit, ActionSpec const& actionSpec, int c, std::string& error) const;

  /* `unit`'s hand target couplings as floors on `controller`'s joint input values; false with
     `error` set when the controller does not drive both joints of each. */
  static bool TargetFloors(
      RobotUnit const& unit,
      RobotControllers::Controller const& controller,
      std::vector<ActionSlice::Params::Floor>& floors,
      std::string& error);

  /* Whether `controller` takes velocity and effort targets: an actuator part with the reference
     input whose actuators are all pd or ideal_pd. */
  static bool TakesJointCommands(RobotControllers::Controller const& controller);

  /* The filter `spec` shapes its controller's input with, added to the action manager; false with
     `error` set. A diff_ik filter gives its arm a Pose input; a filtered JSC_V3 streams the
     filter's reference. */
  bool
  AddFilter(ActionFilterSpec const& filterSpec, ObjectPoses const& objectPoses, std::string& error);

  /* A Ruckig filter on controller `c`, or null with `error` set. */
  std::unique_ptr<ActionFilter>
  RuckigFilter(ActionFilterSpec const& filterSpec, int c, std::string& error) const;

  /* A ruckig or joint_qp filter's limits on `controller` into `limits`: its own, else the arm
     spec's; false with `error` set. */
  bool FilterLimits(
      ActionFilterSpec const& filterSpec,
      RobotControllers::Controller const& controller,
      control::JointTrajectoryFilterConfig& limits,
      std::string& error) const;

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
      std::string& error) const;

  /* The diff_ik filter on `unit`'s arm `c`, whose input becomes the TCP pose, or null with `error`
     set. */
  std::unique_ptr<ActionFilter>
  DiffIkFilter(RobotUnit& unit, ActionFilterSpec const& filterSpec, int c, std::string& error);

  /* The mjlab diff_ik filter on the joints `dofs`: the TCP's position and its position Jacobian
     in the articulation root frame (the pose input's) from the live robot, and the joints' soft
     limits. */
  std::unique_ptr<ActionFilter>
  MjlabDiffIk(RobotUnit const& unit, ActionFilterSpec const& filterSpec, std::vector<int> dofs);

  /* Steps each robot's controllers toward their inputs, with the joints' velocity and effort
     targets, and applies their efforts for the next physics step. */
  void ApplyControl(Error& error);

  /* Under a shared IK: every unit's controller inputs first, then the shared IK's solve on the
     arms' pose inputs, which sets their efforts, then each unit's controllers step on its inputs.
   */
  void StepSharedIk(Error& error);

  /* Builds the shared IK (LabConfig::sharedIk) over every unit's arm, a LAB_SHARED_IK_ARM: the
     units' bots of `scenePrefab` exported as one URDF rooted at the world, each unit's slot naming
     its bot's links and joints; each arm's joints controlled, its robot's other movable joints
     passive, and one IK task per arm on its registry TCP. False with `error` set. */
  bool BindSharedIk(BotScenePrefab const& scenePrefab, std::string& error);

  /* Binds LabConfig::deskLoad to the arm's tool link of the env's robot, whose roles `roles` are;
     false with `error` set. */
  bool BindDeskLoad(RobotRoles const& roles, std::string& error);

  /* Adds LabConfig::deskLoad's joint torques to the efforts the controllers set anew for the next
     physics step (RobotControllers::Step sets every DOF's). */
  void CarryDeskLoad(Error& error);

  /* Restarts the robots' tracked limits (see RobotControllers::TrackLimits) from their state now.
   */
  void ClearLimits(Error& error);

  [[nodiscard]] bool TargetsAreFinite() const;
  /* TaskEnv::CommandedEndEffectors, or with `plan` PlannedEndEffectors. */
  [[nodiscard]] std::vector<EndEffectorTarget> EndEffectors(bool plan, Error& error) const;

  /* The first robot target that is not finite, as text (see RobotUnit::NonFiniteTarget). */
  [[nodiscard]] std::string NonFiniteTarget() const;

  /* Sets each robot's controllers' inputs to their initial inputs (see RobotUnit). */
  void SetInitialInputs();

  void ResetActions();

  /* Hands `unit`'s seeded diff_ik filters their seedCommand's "reset_seed" for the next reset, its
     TCP reference moved from the base link's frame into the articulation root's (the input's). */
  void SeedFilters(RobotUnit& unit) const;

  /* One robot per slot the lab chooses, in the bot scene's slot order; the first is the env
     itself. In a lab of several slots each robot's names start with "<slot>.", and the lab may not
     filter actions, randomize fields by event, redraw resets or turn a robot's task frame; its DR
     names bots and task objects, not roles (see WriteRoleTargets). */
  bool SetUpUnits(BotScenePrefab const& scenePrefab, std::string& error);

  /* The robot whose names `name` starts with, and the rest of the name in `rest`: with NamesSlots,
     the slot's robot `name` starts with, or null; else the only robot and all of `name`. */
  RobotUnit* UnitOf(std::string_view name, std::string_view& rest) const;

  /* Runs the control step's physics substeps, stopping at the first that fails. Returns how many
     stepped. With `sample`, it first checks the bound actors' states before every substep and
     stops at one that is not finite, recording which value in result.nonFinite: neither the
     controllers nor Mochi's step, which asserts on a non-finite body, may read it. A component,
     event or the last decision's physics can leave it there. With `reapply`, the slices that take
     the action at every physics step apply the last action again before each substep after the
     first, as at decision (or settle step) `*reapply`. */
  int RunControlStep(bool sample, std::optional<int> reapply, Error& error);
  /// Marks every `substeps:` feature as not yet sampled in the decision.
  void ClearSubsteps();

  /* Takes one decision: a non-finite action, one whose targets are not finite, or a component
     effect refused since the last decision for a non-finite value, ends the episode without
     stepping; any other is applied for one control step, whose physics time the episode
     advances, also when a substep fails. A non-finite state, one past the lab's stateBounds or a
     termination's NaN feature ends the episode before its logic. */
  void Decide(Span<float const> action, Error& error);

  /* Ends the decision's episode as NonFinite: `cause` the kind of value (result.failure), `what`
     the value itself (result.nonFinite). */
  void EndNonFinite(std::string_view cause, std::string what = {});

  [[nodiscard]] bool StateBoundsOn() const;

  /* The task objects' positions (a free-root articulated object's root link's). */
  void ObjectPositions(std::vector<Real3>& positions) const;

  /* Whether the last control step's state is within the lab's stateBounds: every task object
     within maxDisplacement of where it started the episode, every tracked actor's speed within
     maxSpeed. */
  [[nodiscard]] bool WithinStateBounds();

  /* A decision's logic after its physics (see TaskEnv): the components' Sense first (unless
     senseLive ran it before the records and terminations were read), so the terms read the state
     they derive from this step's physics. */
  void Conclude(Error& error);

  /* What an `action.delay` or `sensor.*` selector names: the robots' input delay for `robot`, the
     measurement graph's delay lines and sensors for `sensor/<glob>`, or a bot's sensors for
     `bot/<bot>/sensor/<glob>`; null for any other selector. */
  void* DelayTarget(std::string_view selector);

  /* The interval DR entries' step, with the interval events: features read what they draw, and the
     controllers the gravity they may change. */
  void AdvanceDR(Error& error);

  /* Writes `values` clipped, then scaled, as mjlab's observation terms, then soft-saturated with
     the feature's tanh. */
  static float* Scaled(Span<float const> values, Feature const& feature, float* out);

  /* Writes `written`, each feature's frames oldest first, one control step apart. */
  static void Write(std::vector<Feature> const& written, float* out);

  /* Reads the record features into recordStage, as SnapshotRecord writes them. */
  void ReadRecords();

  /* Steps the observation graph at the measurement graph's last step, the current physics step, so
     that the two graphs' capture steps agree: its features sample now. */
  void SampleObservations(Error& error);

  /* Starts the bot scene's measurement graph, its sensors from the scene and bot files, which
     BotScene steps after every physics step: its random nodes draw from the episode's seed, and it
     samples the scene as it is at time zero. An error it raised since, in the reset's settle steps
     included, fails this reset and every later one: the env must be recreated. */
  void StartMeasurements(Error& error);

  /* Keeps the startup values and `values` for `dr` features. */
  void SetDrValues(DREpisode const& values);

  void SnapshotRecord();

  /* The reset DR entries' values for episode `episode`. */
  DREpisode DrawReset(int64_t episode) const;

  /* Writes every DR entry, `values` holding the reset entries', and keeps the values for features,
     with any other values given (the objects' pose offsets). */
  void ApplyDR(DREpisode const& values, Error& error);

  /* Writes ComposedLabResolution::botNominalEncoderOffsets to every target bot's controllers and
     active joint-encoder sensors before startup DR runs. */
  [[nodiscard]] bool ApplyNominalEncoderOffsets(std::string& error);

  /* A reader of global `name`'s value, or an empty one with `error` set. */
  FeatureReader GlobalReader(std::string_view name, std::string& error) const;

  /* A reader of feature "<term>.state": a term's state (see Term) as it is when sampled, so a
     termination reads what the terms left last step; empty for any other name. */
  FeatureReader TermStateReader(std::string_view name) const;

  /* The reader of feature `name`: a component's output, one of the task's features or a feature
     of the grammar; empty with `error` set when there is none. */
  FeatureReader ReaderOf(std::string_view name, FeatureOptions const& options, std::string& error)
      const;

  /* The reader of `peak:<name>`: the largest of each value of feature `name` over the last control
     step's physics substeps, each read right after its substep (e.g. a contact force's peak, which
     the step's last substep alone may miss), or NaN if any was NaN; before the episode's first
     step, the feature now. */
  FeatureReader PeakReader(std::string_view name, FeatureOptions const& options, std::string& error)
      const;

  /* 1 if any of `values` exceeds `threshold`, NaN if any is NaN, else 0. */
  static float SubstepHit(std::vector<float> const& values, float threshold);

  /* The reader of `substeps_above:<threshold>:<name>` (`rest` after the prefix): how many of the
     last control step's physics substeps had any value of feature `name` above `threshold`, each
     read right after its substep (mjlab's self_collision_cost on a contact sensor's force
     history), or NaN if any was NaN; before the episode's first step, whether one is now. */
  FeatureReader SubstepsAboveReader(
      std::string_view full,
      std::string_view rest,
      FeatureOptions const& options,
      std::string& error) const;

  /* The reader of `substeps:<name>`: samples after each physics substep, in order. Before
     the first decision, it repeats the current sample. */
  FeatureReader
  SubstepsReader(std::string_view name, FeatureOptions const& options, std::string& error) const;

  /* The record reader of `<link>.joint_wrench`: the force and torque (world axes, N and N.m)
     of the joint of robot link `<link>` on that link, as the last physics solve found them. */
  FeatureReader JointWrenchReader(
      std::string_view name,
      std::string_view link,
      FeatureOptions const& options,
      std::string& error) const;

  /* A reader for `unit`'s feature `name`, `rest` without the robot's prefix, that names its action
     slice, its collision links or its link sets; empty, with `error` set if it names a link set the
     robot lacks, for any other. */
  FeatureReader RobotReader(
      RobotUnit const& unit,
      std::string_view name,
      std::string_view rest,
      FeatureOptions const& options,
      std::string& error) const;

  /* `names`, each with `prefix` first. */
  static std::vector<std::string> Prefixed(
      std::string const& prefix,
      std::vector<std::string> const& names);

  /* The reader of "<slot>.collision_links.contact_force.<other slot>.collision_links": for each of
     `unit`'s collision links, the summed norms of the contact forces on it from `other`'s (N), as
     the last physics solve found them; record phase only. Empty with `error` set otherwise. */
  FeatureReader CrossContactReader(
      RobotUnit const& unit,
      RobotUnit const& other,
      std::string_view name,
      FeatureOptions const& options,
      std::string& error) const;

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
      Error& error);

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
      std::string& error);

  /* The options of feature entry `entry` that change what it reads under its name, for
     Features::signatures: empty at the defaults. */
  static std::string FeatureSignature(FeatureSpec const& entry);

  /* Turns the decision's action into the controllers' inputs, each robot its slice of it. */
  void ProcessAction(Span<float const> action);

  /* Applies the last action again, as at decision (or settle step) `decision`, before its physics
     step `substep`, for the slices that take it at every physics step. */
  void ReapplyEachSubstep(int decision, int substep);

  TaskObjectPoseLookup PoseLookup() const;

  /* A reader for one of the task's record features, or an empty one for any other name. */
  FeatureReader TaskReader(std::string_view name) const;

  /* The first failure criterion that holds now, as text. */
  std::string FailureReason() const;

  /* Whether `values` hold the env's startup values: the values of the keys not drawn for each
     episode are its startup values, key for key. */
  bool SameStartup(DREpisode const& values) const;

  /* Episode `episode`'s DR values (see TaskEnv::DrValues): drawn, its pose-class offsets (and with
     `redrawResetDr` its reset entries) those of the reset rule's redraw `draw` when above 0 (see
     ResetValidity), or given
     (LabConfig::drValues). Sets `error` for given values that are missing, hold other keys than the
     env draws, or other startup values than the env's. */
  DREpisode EpisodeValues(int64_t episode, Error& error, int draw = 0, int handDraw = 0) const;

  /* Starts episode `episode` from the task's reset, `restore` frame `frame` of bank episode
     `bankEpisode` when given, as a reset event that comes first would (see TaskEnv::Reset). */
  void ResetEpisode(
      int64_t episode,
      BoundFrames const* restore,
      int64_t bankEpisode,
      int64_t frame,
      Error& error);

  /* One contact point the depenetration reads: a body against a counterpart, or a self pair. */
  struct DepenContact {
    /// -1 for a self pair, else the body's index.
    int body = -1;
    ActorHandle counterpart{};
    /// Whether the sample point is on the counterpart (actorA = counterpart, actorB = body).
    bool counterpartSide = false;
    /// For a contact between the two bodies of a listed pair (then `counterpart` is the other
    /// body's actor): the other body's index; -1 for a counterpart or self contact.
    int otherBody = -1;
    double distance = 0.0;
    Real3 normal{};
    double weight = 0.0;
    int sample = 0;
    std::string pair;
  };

  /* ResetEpisode under LabConfig::resetDepenetration: draws until a draw clears, in the fixed order
     hand draw, self check, projection, full check (see ResetDepenetration); self and body redraws
     share the one retries cap. On exhaust the last draw stands, flagged ("count"), or the reset
     fails ("error"). */
  void ResetEpisodeDepenetrated(int64_t episode, Error& error);

  /* For tests (TaskEnv::DepenetrationExactBoxDepth): the exact box test's geometry on the current
     state, at any depth: the deepest counterpart triangle or collision plane inside a box-shaped
     task-object body's box [m], 0 when none. */
  double ExactBoxDepth() const;

  /* For tests (TaskEnv::DepenetrationExactSelfDepth): the exact self test's geometry on the current
     state: the deepest selfLinks pair the scene lets collide [m], 0 when none. */
  double ExactSelfDepth(Error& error) const;

  /* A static collision plane counterpart in a frame: a point on it and its unit outward normal,
     from its Mochi plane shape (ScenePlanes) and its root transform; nullopt when the actor is not
     a readable base-scene collision plane. */
  [[nodiscard]] std::optional<std::pair<depen_geometry::V3, depen_geometry::V3>> PlaneInFrame(
      Actor const& actor,
      TransformRT const& frameFromWorld) const;

  [[nodiscard]] static bool Among(std::vector<ActorHandle> const& handles, ActorHandle handle);

  /* The depenetration's contact points now, from Mochi's contact query without a step. */
  std::vector<DepenContact> DepenetrationContacts(Error& error);

  /* For tests: the body contacts now, each with its pair, sample index, distance and the direction
     that moves the body out of it. */
  std::vector<DepenetrationContactView> DepenetrationBodyContacts(Error& error);

  /* The deepest body-counterpart, self and listed body-pair contact now (+inf without contact). */
  void DepenetrationMinima(double& bodyMin, double& selfMin, double& pairMin, Error& error);

  /* Of contacts: the deepest body-counterpart and listed body-pair distance (+inf without). */
  static void DepenetrationMinimaOf(
      std::vector<DepenContact> const& contacts,
      double& bodyMin,
      double& pairMin);

  /* Whether a counterpart has no surface mesh (an analytic shape such as a plane): its distance
     field is exact at any depth, so body-side samples against it are trusted. */
  [[nodiscard]] bool DepenAnalytic(ActorHandle counterpart) const;

  /* The direction from a counterpart toward a body, for the push-through check: from the
     counterpart's collision-mesh centroid to the body's (its root for the robot), or a collision
     plane's outward normal from its Mochi plane shape. */
  [[nodiscard]] std::array<double, 3> DepenAwayFrom(
      ActorHandle counterpart,
      Depenetration::Body const& body) const;

  /* The maxDepth of a counterpart seen only from the body's side: the smallest depth over every
     glob that matches its name or its last path component (independent of the map's order), 0
     without a matching glob. */
  [[nodiscard]] double DepenMaxDepth(ActorHandle counterpart) const;

  /* The depenetration's part of BeginEpisode, after the reset DR: the self check, the projection,
     the full check; sets depen.verdict. */
  void DepenetrateAfterDR(Error& error);

  /* Whether the reset rule refuses the robot's and the object's poses now (see ResetValidity). */
  [[nodiscard]] bool Overlapping() const;

  /* One draw of ResetEpisode: the episode's values with draw `draw`'s pose-class offsets. */
  void ResetDraw(
      int64_t episode,
      int draw,
      BoundFrames const* restore,
      int64_t bankEpisode,
      int64_t frame,
      Error& error);

  /* Binds `bank` to the scene for restores (see BindContext::Frames), or returns nothing with
     `error` set. Checks every frame's joint positions once in a process, or with `frame` (bank
     episode, frame) only that frame's. */
  std::optional<BoundFrames> BindBank(
      std::shared_ptr<superdex::recorder::FrameBank const> bank,
      std::optional<std::pair<int64_t, int64_t>> frame,
      std::string& error) const;

  /* Writes controller `c`'s recorded target at frame `frame` of bank episode `episode` into
     `target` as its input (a pose with w >= 0): the target fields of its input's kind (see
     BindContext::Frames) of the bank controller of its name on robot actor `robotActor`. False
     when the episode holds no such fields. */
  bool ReadTarget(
      superdex::recorder::BankEpisode const& episode,
      int32_t robotActor,
      std::size_t c,
      std::size_t frame,
      std::vector<real>& target) const;

  /* ReadTarget for controller `c` of `from`, a held bot's controllers or the robot's, read as
     input kind `kind` (default: the controller's own). */
  static bool ReadTarget(
      RobotControllers const& from,
      superdex::recorder::BankEpisode const& episode,
      int32_t robotActor,
      std::size_t c,
      std::size_t frame,
      std::vector<real>& target,
      std::string_view kind = {});

  /* The actors every frame bank must restore: the robot and the dynamic task objects'. */
  std::vector<Actor const*> RequiredActors() const;

  /* Checks that each joint position `bank` records lies within its DOF's limits, kJointLimitSlack
     beyond them: at frame `frame` of episode `episode`, or every frame when `episode` is -1. */
  bool CheckJoints(
      superdex::recorder::FrameBank const& bank,
      std::vector<superdex::recorder::RecordedActor> const& bound,
      int64_t episode,
      int64_t frame,
      std::string& error) const;

  /* Warns, once per bank in a process, when episode `episode` of `bank` was recorded with other
     startup DR values than the env's (its names::kDrValuesProperty), or with values it cannot
     read. */
  void WarnOfOtherStartupDr(
      std::shared_ptr<superdex::recorder::FrameBank const> const& bank,
      int64_t episode) const;

  /* Puts the scene in frame `frame` of bank episode `episode` of a bound bank (see
     StepContext::Restore). */
  void RestoreFrame(BoundFrames const& bound, int64_t episode, int64_t frame, Error& error);

  /* `episode`'s recorded encoder offsets (names::kEncoderOffsetsProperty) by robot DOF, NaN for a
     DOF whose joint it does not name; empty when it has none or cannot be read. */
  std::vector<real> RecordedOffsets(superdex::recorder::BankEpisode const& episode) const;

  /* Shifts controller `c`'s recorded joint target by this episode's encoder offsets less the
     recording's (`recorded`, see RecordedOffsets; empty for none): the recorded target was in the
     recording's measured frame, so the same physical target reads that much more now. A pose
     input's target stays as recorded. */
  void ShiftRecordedTarget(
      std::size_t c,
      std::vector<real> const& recorded,
      std::vector<real>& target) const;

  /* `episode`'s recorded gravity (names::kGravityProperty), or empty when it has none. */
  static std::optional<Real3> RecordedGravity(superdex::recorder::BankEpisode const& episode);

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
      Error& error);

  /* Ends a reset after its last draw: settles the scene (see SettleAfterReset), then takes the
     episode's start poses, starts the measurement graph and samples its first observation and
     record. */
  void StartEpisode(Error& error);

  /* Unless the reset restored a frame, runs LabConfig::resetSettleSteps control steps of zero
     action through the action path, each settle step drawing as its own, then starts the
     controllers, their inputs, the action filters and the task's criteria again from the settled
     scene, and runs the components' Settled. */
  /* Counts the last physics step's solve in the episode's SolverEpisodeStats. */
  void CountSolverStep();

  void SettleAfterReset(Error& error);

  /* Begins deciding the task's criteria from episode time zero: in the bot scene, after every
     physics step, or here, once per decision, under taskCriteriaAt "decision". */
  void StartCriteria();

  /* Clears the progress toward the task's criteria (held results, latches, dwell) for task
     objects just re-placed, keeping the episode's clock. */
  void RestartCriteriaProgress();

  /* Under taskCriteriaAt "decision", after a decision's physics substeps: evaluates the task's
     criteria at the episode's physics time, unless an outcome already holds. */
  void EvaluateCriteriaAtDecision();

  /* The task's criteria's outcome, wherever they are checked. */
  [[nodiscard]] TerminationOutcome CriteriaOutcome() const;

  /* The first bound actor state value that is not finite in stateSnapshot, as
     `state: <actor> <part>`: its root pose or velocity component, or its joint's position or
     velocity. */
  [[nodiscard]] std::string NonFiniteState() const;

  /* Decides the episode after a finite step: a termination or a failure of the task's criteria,
     then a success of its criteria, then a time-out termination or the time limit. */
  void Judge();

  /* The reader of feature `name` read live, with the robot's soft limits; empty with `error` set.
     Record-phase features only for records, terms and terminations. It takes no entry options, so
     a `.joints.normalized` or `.target_error.normalized` that a term, a termination or a feature
     metric reads is the default map, from the soft limits and clamped (normalizedClip and
     normalizedLimits are an observation, critic or record entry's). */
  FeatureReader Resolve(std::string_view name, bool isRecord, std::string& error) const;

  /* Binds the lab file's terminations, after the components whose outputs they may read. */
  /* Binds the lab's reset rule (LabConfig::resetValidity) to its object's actor and the robot's
     links it names that have a surface. */
  [[nodiscard]] bool BindResetValidity(std::string& error);

  /* Resolves a link glob or "end_effector.<link set>" to the robot's link actors; false with
     `error` set for an unknown set. */
  [[nodiscard]] bool
  DepenLinks(std::string const& linkSpec, std::vector<ActorHandle>& out, std::string& error);

  /* Binds ResetDepenetration::bodyPairs into depen.bodyPairs (after depen.bodies): each entry is
     two different task-object bodies, listed once; refused with bodyExact "box", whose exact test
     has no body pairs. */
  [[nodiscard]] bool BindDepenBodyPairs(ResetDepenetration const& rule, std::string& error);

  /* Binds LabConfig::resetDepenetration (see ResetDepenetration); refuses a lab that also sets
     resetValidity's object, a missing key, a multi-slot lab, an unaudited reset event kind, an
     unknown body, link or actor, and pairs that nobody samples. */
  [[nodiscard]] bool BindResetDepenetration(std::string& error);

  /* Adds LabConfig::jointGroups: each a copy of a controller's or robot's joint group under another
     name, which reads the simulation unless LabConfig::measurements maps that name too. */
  [[nodiscard]] bool BindJointGroups(std::string& error);

  /* Binds LabConfig::measurements: each mapped joint group's measurement is the sensor of that name
     among its robot's bot's sensors, an output of the measurement graph from now on, whose samples
     are joint states ({2, joints}) and whose last axis names the group's joints. */
  [[nodiscard]] bool BindMeasurements(std::string& error);

  /* With config.cameras, makes the bot scene's cameras behind a capture clock outputs of its sensor
     graph, from the next reset on. */
  void BindCameras(Error& error);

  /* Resolves each `images` entry for its camera into spec.images; refuses an entry for a camera
     the bot scene lacks or whose transform does not fit the camera's frame. */
  [[nodiscard]] bool ResolveImages(std::string& error);

  /* Binds the lab's terminations and, under LabConfig::faultPolicy "end_episode", one on the
     `<slot>.arm.fault` of each arm that can fail an update (RobotControllers::CanFault) and that
     none of them reads, named after the feature ("arm_fault"). Under "end_episode" a lab
     termination on that feature may not be a time-out, which would make the fault a truncation. */
  [[nodiscard]] bool BindTerminations(std::string& error);

  /* Binds the lab file's terms, after the components whose outputs they may read. */
  [[nodiscard]] bool BindTerms(LabKinds const& kinds, std::string& error);

  // ComponentHost
  void RejectNonFinite(std::string what) override;

  int ObjectId(std::string_view name, std::string& error) override;
  bool HasPoseClass(int object, std::string_view name, std::string& error) const override;
  FeatureReader LiveFeature(std::string_view feature, std::string& error) const override;
  FeatureReader SenseFeature(std::string_view feature, std::string& error) const override;
  bool AddPose(int slot, std::string_view inFrameOf, bool isUnit) override;
  double ControlDt() const override;
  std::string LabDirectory() const override;
  int64_t CurrentEpisode() const override;
  uint64_t CurrentEpisodeSeed() const override;
  void Place(int object, TransformRT const& fromBase, PlaceOptions const& options, Error& error)
      override;
  void Place(
      int object,
      std::string_view poseClass,
      uint64_t random,
      PlaceOptions const& options,
      Error& error) override;
  void Raise(int object, double dz, Error& error) override;
  [[nodiscard]] Quaternion ResetRotation(int object) const override;
  [[nodiscard]] TransformRT StationMove() const override;
  void Push(int object, Real3 const& velocityChange, Error& error) override;
  void PushRobot(Real3 const& linear, Real3 const& angular, Error& error) override;
  void Support(int object, double fraction, Error& error) override;
  void ScaleConstraints(int object, double scale, Error& error) override;
  std::vector<std::string> Links(int object, std::string& error) override;
  std::vector<TransformRT> LinkTransforms(int object, Error& error) override;
  void SetLinkTransforms(int object, Span<TransformRT const> worldFromLinks, Error& error) override;
  void SetGravity(Real3 const& fromBase, Error& error) override;
  int BindFrames(
      std::shared_ptr<superdex::recorder::FrameBank const> bank,
      bool expectDifferentDr,
      bool skipPoseDr,
      std::string& error) override;
  void Restore(int bank, int64_t episode, int64_t frame, Error& error) override;
  void ReplayActions(Span<float const> actions, Error& error) override;
  bool Restored() const override;
  std::optional<Real3> RestoredGravity() const override;
  int JointGroup(std::string_view name, int& width, std::string& error) override;
  std::vector<std::array<double, 2>> JointLimits(int group, std::string& error) override;
  std::vector<double> FilterMargins(int group, std::string& /*error*/) override;
  void SetJoints(int group, Span<real const> positions, Span<real const> velocities, Error& error)
      override;
  int ControllerId(std::string_view name, std::string& error) override;
  robotics::ControllerBase* Controller(int id) override;
  int CameraId(std::string_view name, std::string& error) override;
  SensorCamera const* Camera(int id) const override {
    return boundCameras[id];
  }
  mochi::TransformRT WorldFromBase() const override {
    return TaskFrameUnit()->WorldFromFrame();
  }
  int ContactBody(std::string_view name, std::string& error) override;
  void SetContactPair(int a, int b, mochi::ContactPairParamsOverride const& params, Error& error)
      override;
  void ClearContactPair(int a, int b, Error& error) override;

  /* Each actor pair of contact bodies `a` and `b` (two bodies), the lower handle first, marked
     changed; empty with `error` set for one body twice. */
  std::vector<std::pair<ActorHandle, ActorHandle>> ChangedPairs(int a, int b, Error& error);

  /* Snapshots the build-time override of every pair between distinct bound contact bodies, after
     SetContactPairs and startup DR and before any reset or episodic DR runs. */
  void SnapshotContactPairs(Error& error);

  /* Returns every actor pair changed since the last reset (changedPairs) to its override when the
     env was built, at the start of a reset. */
  void RestoreContactPairs(Error& error);

  /* Joint controller `name`'s unit and index, one taking joint position targets (a joint
     reference's positions are its first values), or with `ikArm` also a diff_ik arm; a null unit
     with `error` set when there is none. */
  std::pair<RobotUnit*, int>
  JointController(std::string_view name, std::string& error, bool ikArm = false) const;

  /* Puts controller `c`'s joints at `positions`, at rest or at `jointVelocities` (one per joint)
     when given, as its input (a diff_ik arm's: the TCP's pose there), as a frame restore does. */
  void SetJoints(
      RobotUnit& unit,
      int c,
      Span<real const> positions,
      Error& error,
      Span<real const> jointVelocities = {});

  /* A pose for task object `object` drawn from pose class `poseClass` as a reset draws one, from
     random state `stream`: the class's offset applied to the object's declared pose, in its
     parent's frame, the parent placed as declared. */
  TransformRT SamplePoseClass(int object, std::string_view poseClass, uint64_t stream, Error& error)
      const;
};

/* Resolves the actor DOF indices corresponding to `model.PassiveJointNames()` once per slot. */
[[nodiscard]] bool ResolvePassiveDofs(
    Actor const& robot,
    control::RobotModel const& model,
    std::vector<int>& passiveDofs,
    std::string& error);

/* DR target `target` written out if it is a role target:
   `<slot>/groups/<group>`, `<slot>/fingers/<finger>/groups/<group>`, `<slot>/links/...`,
   `<slot>/joints/...`, `<slot>/end_effector/joints`, `slot/actuator/<slot>/<part>`,
   `slot/controller/<slot>/<name>` for any slot in `units` (single- or multi-slot); and in
   single-slot labs also `robot/...`, `actuator/robot/<part>`, `controller/robot/<name>`. Also
   rewrites both sides of `pair/<left>|<right>`. False with `error` set for a missing link set or an
   ambiguous single-robot role in a multi-slot lab. */
bool WriteRoleTarget(std::string& target, std::vector<RobotUnit*> const& units, std::string& error);

} // namespace superdex::lab
