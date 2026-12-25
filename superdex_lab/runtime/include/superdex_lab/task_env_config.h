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

#include <superdex_lab/math/pose.h>
#include <superdex_lab/names.h>
#include <superdex_lab/reset_sampler.h>

#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/scene/bot_task.h>
#include <superdex_robotics/sensors/image_transform.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <mochi_core/solvers/nonlinear_solver_params.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_physics/mochi_physics.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace superdex::control {
struct CollisionPolicy;
} // namespace superdex::control

namespace superdex::lab::dr {
struct Entry;
struct FieldFamily;
} // namespace superdex::lab::dr

namespace superdex::lab {

/// How a feature's samples are noised (see FeatureSpec).
enum class FeatureNoise : uint8_t { None, Uniform, Gaussian };

/// How a termination compares its feature with its threshold (see TerminationSpec).
enum class TerminationCompare : uint8_t { Above, Below, AtLeast };

/// How the learner reduces a metric's values over an episode (see TermSpec).
enum class TermReduce : uint8_t { Mean, Last, Max, Sum, Min };

} // namespace superdex::lab

MOCHI_ENUM_BEGIN(superdex::lab::FeatureNoise)
MOCHI_ENUM_ITEM(None)
MOCHI_ENUM_ITEM(Uniform)
MOCHI_ENUM_ITEM(Gaussian)
MOCHI_ENUM_END()

MOCHI_ENUM_BEGIN(superdex::lab::TerminationCompare)
MOCHI_ENUM_ITEM(Above)
MOCHI_ENUM_ITEM(Below)
MOCHI_ENUM_ITEM(AtLeast)
MOCHI_ENUM_END()

MOCHI_ENUM_BEGIN(superdex::lab::TermReduce)
MOCHI_ENUM_ITEM(Mean)
MOCHI_ENUM_ITEM(Last)
MOCHI_ENUM_ITEM(Max)
MOCHI_ENUM_ITEM(Sum)
MOCHI_ENUM_ITEM(Min)
MOCHI_ENUM_END()

namespace superdex::lab {

/// Per-field ownership axis for multi-axis (.superdex_lab) composition.
enum class LabFieldOwner : uint8_t {
  EmbodimentBase,
  ControlBase,
  TaskBase,
  LeafOnly,
  Merged,
};

#if MOCHI_USE_REFLECTION
/// Reflection attribute declaring which axis owns a LabConfig or SlotBot field in multi-axis
/// composition. Read dynamically by LabConfigFieldOwner() and SlotBotFieldOwner().
struct Attribute_LabFieldOwner final : public SReflect::Attribute {
  LabFieldOwner owner;
  explicit Attribute_LabFieldOwner(LabFieldOwner owner) : owner(owner) {}
};
template <typename InfoT>
inline void AddLabFieldOwnerAttribute(InfoT& info, LabFieldOwner axis) {
  // NOLINTNEXTLINE(facebook-hte-DetailCall) -- SimpleReflection custom attribute registration API
  SReflect::detail::AddAttribute(info, new Attribute_LabFieldOwner(axis));
}
#define SUPERDEX_LAB_OWNER(axis)                                                               \
  {                                                                                            \
    ::superdex::lab::AddLabFieldOwnerAttribute(*myInfo, ::superdex::lab::LabFieldOwner::axis); \
  }
#else
#define SUPERDEX_LAB_OWNER(axis)
#endif

/// What the robot's driver (its firmware) adds between the arm's command and its motors, whichever
/// controller or actuator drives the arm (see RobotControllers::SetDriver). With `gravity`, each
/// physics step every arm joint's torque is g + clamp(u, -totalLimit - g, totalLimit - g), u the
/// drive's command and g the gravity torque of the robot's nominal model at the measured joints:
/// the registry robot's controller model, or the robot's bot as its file builds it, never as DR
/// edits it, so that randomized masses act as a disturbance. The arm's drive then commands no
/// gravity: a JSC_V3 runs without gravity compensation, an idc_jsc or pd_gravity_comp actuator's
/// law drops its gravity term, and an OSC or plain actuator adds none already. Tianji's driver:
/// totalLimit 61/61/48.5/48.5/7.3/7.3/7.3 N.m.
struct RobotDriverConfig {
  /// "none" (the default) or "robot": the nominal model's gravity, arm and end effector together.
  std::string gravity = "none";
  /// N.m per arm joint, optional: the bound on the total torque, beyond which gravity alone is the
  /// driver's capacity fault (`arm.driver_fault`).
  std::vector<mochi::real> totalLimit;

  bool operator==(RobotDriverConfig const&) const = default;

  MOCHI_STRUCT_BEGIN(superdex::lab::RobotDriverConfig)
  MOCHI_FIELD(gravity);
  MOCHI_FIELD(totalLimit) MOCHI_ATTRIBUTE(Units("N*m"));
  MOCHI_STRUCT_END()
};

/// The bot a lab chooses for one slot of its bot scene (see LabConfig::slots), and how the env
/// treats it. Its controllers, and the DOFs each drives, are read from the bot scene (see
/// RobotControllers).
struct SlotBot {
  /// The bot's entry name in the bot scene: one of the bots the slot offers.
  std::string bot{};
  /// Whether the bot's links carry no gravity, as a robot whose firmware compensates it.
  bool gravityCompensated = true;
  /// With gravityCompensated, whether the end effector's links (those below a registry robot's arm
  /// tool link) keep their gravity: the firmware compensates only the arm's links and carries the
  /// end effector as its load (LabConfig::deskLoad), so the end effector's joints hold against
  /// gravity.
  bool endEffectorGravity = false;
  /// Whether the bot's root joint is pinned where the bot scene places it, for a bot with a free
  /// root such as a registry hand standing alone on its mount (Python pins it with boundary
  /// conditions).
  bool pinnedRoot = false;
  /// For a skinned robot, whether the skin's contact points count for the links under it in every
  /// link contact feature: each point goes to the nearest bone (along the fingers when the robot
  /// names its fingers' tip links, else along every link to each child and beyond each link with no
  /// child that isn't welded to its parent) and counts for the bone's link (beyond a leaf: the
  /// leaf) and the links welded to it; `contact_force_sum` sums the skin's force per weld group.
  /// Off: as before, only `contact.any.<task object>` reads the skin, along the fingers.
  bool skinContactBones = false;
  /// The bot link whose frame poses are given in ("base"); empty for the default: its root link,
  /// the frame of its controllers' pose inputs.
  std::string baseLink{};
  /// The bot link whose frame the task's poses are in: `*_from_base` features, component poses
  /// and placements, pushes and gravity (e.g. a hand's wrist, which moves with an arm); empty for
  /// the base link. Controllers' pose inputs stay in the base link's frame. A lab may name one with
  /// a registry robot.
  std::string taskFrame;
  /// The task frame's rotation in its link's frame: the task's poses are in the link's frame turned
  /// by it (e.g. a left hand's wrist turned a half turn so that its palm normal is +y, as the right
  /// hand's is). The env normalizes it.
  mochi::Quaternion taskFrameRotation{};
  /// With a robots registry: "flange" makes the robot's TCP its arm's tool flange instead of its
  /// registry TCP, the frame the arm's TCP commands and its tcp pose are of; empty for the
  /// registry's TCP.
  std::string tcpFrame;
  /// The fraction of each joint's range about its middle, in (0, 1], that the joints' soft limits
  /// allow (mjlab's soft_joint_pos_limit_factor): soft-limit features read it wherever they are
  /// read, and joint action slices with jointTargetClamp "soft_limits" clamp their inputs to it.
  double softLimitFactor = 1.0;
  /// With a robots registry (LabConfig::robots): the registry robot the bot simulates, which must
  /// be the one its bot file lists; empty to infer it from the bot's file. The registry robot gives
  /// the base link (which the lab may then not set), the tool center point, the feature pose
  /// "<arm controller>.tcp" of an arm without a pose input, and the link set `collision_links`.
  std::string robot;
  /// With a robots registry: the controller type per part ("arm", "end_effector"), e.g.
  /// {"arm": "jsc_v3"}, "actuator" for a part its joints' actuators drive directly, or "scene" for
  /// the scene entry's own controllers (see SetUpRegistryControllers); for the arm also
  /// "scene:<controller>", the entry's controller of that name, renamed "arm", beside the
  /// registry's end-effector controller, the bot keeping its own joint parameters as under "scene"
  /// (e.g. a station's pose arm); for the end effector also "<type>:<name>", the registry end
  /// effector's further spec of that type and name, e.g. "basic_jsc_pd:real_driver_pd". Without
  /// one: "actuator" for
  /// a scene joint controller (BASIC_JSC_PD) to bind as an actuator part of that name, e.g.
  /// {"hand": "actuator"}, or "actuator:<scene controller>" to bind that one under the part's name,
  /// e.g. {"end_effector": "actuator:hand"}; its joints `actuators` then drive (see
  /// RobotControllers::Bind).
  std::unordered_map<std::string, std::string> controllers;
  /// With a robots registry and a JSC_V3 arm: "spec" for the arm spec's joint trajectory filter, or
  /// "none" for setpoint mode without one. An action filter on the arm (LabConfig::actionFilters)
  /// puts it in setpoint mode in either case.
  std::string armFilter{"spec"};
  /// With a robots registry and a JSC_V3 or idc_jsc arm: "spec" (the default) for the arm spec's
  /// feed-forward settings, or "off" for none: the arm's JSC_V3, or its idc_jsc actuators, then
  /// leave the reference velocity and acceleration out of the law (the jsc spec's
  /// velocity_feed_forward and acceleration_feed_forward false), as an RL setup commanding position
  /// steps does. A filter in front of the arm still shapes its reference; the controllers' limits
  /// and fault policy are as they were. Not with an idc_jsc actuator that sets its feed-forward.
  std::string armFeedForward{"spec"};
  /// With a robots registry and a JSC_V3 arm, or an arm actuatorMode "explicit" makes one: a JSON
  /// merge patch (RFC 7386) on the arm's spec, applied after armFilter's, e.g. Reach's QP solver
  /// settings; an object in a lab file, JSON text here; empty for none.
  std::string armSpecOverrides;
  /// The fraction of the arm controller's maximum efforts its efforts are clipped to on each DOF,
  /// after the controller's own torque normalization and joint-limit avoidance; unset for no clip.
  /// Only an arm controller that has maximum efforts takes it. Read when the env is built.
  /// Positive.
  std::optional<mochi::real> armEffortLimitFactor;
  /// With a robots registry: the fraction s in (0, 1] of the arm's effort limits that its JSC spec
  /// lets commands use, as the spec's `effort_limit_scale` (0.9 in the FR3's and the Tianji M6's):
  /// a jsc_v3 arm's or an explicit-mode arm's JSC_V3 clamps its efforts at s L, and the joint_qp
  /// filter's effort rows are at s L. Unset: the arm spec's own, the robot controller's value; the
  /// engine settings list the value each slot's arm takes and its source
  /// (TaskEnv::ArmEffortScales). A builtin idc_jsc arm takes none: its actuators clip at their own
  /// effortScale, the full limits unless they give one, while in explicit mode (actuatorMode,
  /// superdex_eval --actuators robot) the arm runs as the robot runs it, at the spec's scale. An
  /// actuator entry on the arm's joints with effortScale "spec", or that names its law and gives
  /// no effortScale, takes s. A shared IK's arm takes the shared IK spec's scale instead. Not with
  /// the arm's motors' effortScale or an `effort_limit_scale` in armSpecOverrides.
  std::optional<double> armEffortLimitScale;
  /// Where a joint-position input (a LAB_JOINT_PD's, say) starts each episode, and with it its
  /// action slice's ema memory, which is the held input: "initial", the controller's initial input
  /// (the bot's start pose), or "measured", the joints the reset leaves, before and after the
  /// reset's settle (LabConfig::resetSettleSteps). A pose input starts at the live tool pose either
  /// way.
  std::string jointInputsAtReset{"initial"};
  /// The robot driver's model (see RobotDriverConfig); its gravity needs gravityCompensated false.
  /// Features `arm.driver_gravity`, `arm.driver_load` and `arm.driver_fault` report it
  /// (RobotControllers::DriverGravity, DriverLoad).
  RobotDriverConfig driver;
  /// With a robots registry: one of the arm's named rotor inertia sets (RobotRoles::armatures, e.g.
  /// "legacy"), which the arm's plant and every controller model then take (see PinArmature): past
  /// labs pin a superseded identification this way. Empty for the arm's default set, if any.
  std::string armature;
  /// With a robots registry: one of the arm's named joint friction sets (RobotRoles::frictions,
  /// e.g. "sysid"), which the arm's joints then take (see PinFriction). Empty for the arm's default
  /// set, if any.
  std::string friction;
  /// With a robots registry: the URDF or bot file, relative to the lab file, that every model-based
  /// controller and the robot driver's gravity load in place of the registry robot's controller
  /// model (RobotRoles::controllerModel), e.g. a newer model of the robot than the one other labs
  /// keep for their baselines. Empty for the registry's.
  std::string controllerModel;
  /// mjlab-style actuators on the robot's joints (see ParseActuators, SetUpRegistryControllers):
  /// position, pd, ideal_pd, idc_jsc and pd_gravity_comp actuators take an actuator part's targets
  /// (a registry part with the controller type "actuator") and turn them into the joints' forces
  /// each physics step; motors set up a jsc_v3 arm's effort limits and armature. A list in a lab
  /// file, JSON text here; empty for the registry robot's own, or none without a registry. A list,
  /// even an empty one, replaces the registry's.
  std::string actuators;
  /// Runs every actuator, the lab's or the registry's, with an explicit law: its whole force
  /// computed each physics step, with no implicit joint damping (see ExplicitActuators). For a
  /// transfer test of a policy trained on the builtin actuators. A joint controller that is not an
  /// actuator part, such as a gripper's, keeps its native damping, with a warning. It isolates the
  /// integration (implicit or explicit) from the QP: unlike actuatorMode "explicit", an idc_jsc
  /// law stays a QP-free actuator.
  bool explicitActuators = false;
  /// "builtin" (the default): the actuators as the lab lists them. "explicit": as the robot runs
  /// them (see SetUpRegistryControllers): a registry arm's inverse_dynamics (idc_jsc) law becomes
  /// the arm's JSC_V3 with its QP, in setpoint mode on motors, with the law's gains, constraints
  /// and effort scale; the other actuators run as explicitActuators makes them. Needs the lab's
  /// physicsHz (from the lab, a variant or superdex_eval), the rate the robot's controller runs
  /// at.
  std::string actuatorMode = "builtin";
  /// With a robots registry: "bot" keeps the end effector's joints as the bot file gives them (its
  /// identified rotor inertia and friction), not taking its actuators' armature, dry friction and
  /// natural damping (see SetUpRegistryControllers); "actuators" for theirs.
  std::string endEffectorJoints = "actuators";
  /// With a robots registry: the capabilities the task needs of the robot (see
  /// RobotRoles::Capabilities); a robot lacking one is refused.
  std::vector<std::string> required;
  /// Without a robots registry: the robot's named link sets, as a registry end effector's
  /// "linkGroups" and its fingers' ({"<group>": [link, ...], "fingers": {"<finger>": {"<group>":
  /// [link, ...]}}}); with one, the registry robot's. Link features read them as
  /// `end_effector.groups.<group>.<rest>` and `end_effector.fingers.<finger>.groups.<group>.<rest>`
  /// (`*` for every finger's together; a registry finger's tip link is its group "tipLink"), and DR
  /// targets as `robot/groups/<group>` and `robot/fingers/<finger>/groups/<group>`. An object in a
  /// lab file, JSON text here.
  std::string linkGroups;
  /// Without a robots registry: the link groups of a registry end effector, {"robots": "<the
  /// .superdex_robots file, relative to the lab's directory, or a base's to the base>",
  /// "endEffector": "<name>"}, taken from the named "endEffectors" entry whether or not a
  /// registry robot uses it, so the bot and its physics stay the scene's. LoadLabFile
  /// expands it into linkGroups (the end effector's groups and its fingers', a finger's tip link as
  /// its group "tipLink") and clears it; groups in linkGroups add to the end effector's and may not
  /// redefine one. An object in a lab file, JSON text here.
  std::string linkGroupsFrom;
  /// Pre-composition reflection overrides on a composed slot's bot; empty for none.
  mochi::DynamicArray<superdex::robotics::BotOverrideEntry> botOverrides;
  /// Frozen controller inertial calibration (ControllerInertialCalibration JSON object:
  /// mode "vetted_calibration" or "zero"); empty for none.
  std::string controllerCalibration;
  /// Explicit controller operational limits (ControllerLimits JSON object); empty for none.
  std::string controllerLimits;
  /// Controller model source: empty/"legacy", "golden_ir", or "golden_bundle".
  std::string controllerModelSource;
  /// Archive-compiled controller bundle reference ("<archive>#controller_bundle/<slot>.json").
  std::string controllerBundle;
  /// True when loaded from JSON that explicitly authored `gravityCompensated` /
  /// `endEffectorGravity` (or when constructed in C++). Not serialized.
  bool hasExplicitGravityCompensated = true;
  bool hasExplicitEndEffectorGravity = true;

  MOCHI_STRUCT_BEGIN(superdex::lab::SlotBot)
  MOCHI_FIELD(bot) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(gravityCompensated) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(endEffectorGravity) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(pinnedRoot) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(skinContactBones)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(baseLink) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(taskFrame) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(taskFrameRotation) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(tcpFrame) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(softLimitFactor) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(robot) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(controllers) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(armFilter) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(armFeedForward) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(armSpecOverrides) MOCHI_ATTRIBUTE(JsonString) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(armEffortLimitFactor) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(armEffortLimitScale) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(jointInputsAtReset) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(driver) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(armature) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(friction) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(controllerModel) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(actuators) MOCHI_ATTRIBUTE(JsonString) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(explicitActuators) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(actuatorMode) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(endEffectorJoints) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD_NAME(required, "requires") SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(linkGroups) MOCHI_ATTRIBUTE(JsonString) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(linkGroupsFrom)
  MOCHI_ATTRIBUTE(JsonString)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(botOverrides) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(controllerCalibration)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(controllerLimits)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(controllerModelSource)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(controllerBundle)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_STRUCT_END()
};

/// One slice of the policy's action: the next values of one controller's float input (see
/// ActionSlice and robotics' ControllerBase::GetInputSize). Every field but `controller` is
/// optional.
///
/// The slice is as wide as the input's kind needs: a JointPositions or Closure input takes one
/// value per input value; a Pose input takes 6 values as a delta (translation, then rotation
/// vector; 3 with `translationOnly`) and 7 absolute (position, then quaternion, which is
/// normalized). Each value is first clipped to [-clip, clip] (value i to [-clipEach[i],
/// clipEach[i]]), then multiplied by its scale, and then:
/// - absolute (no `deltaFrom`): added to the offset, the input at the episode's start ("initial"),
///   0 ("zero") or a component output read at each decision ("<instance>.<output>"); a pose is the
///   scaled values;
/// - `deltaFrom` "target": added to the held input; a pose moves from the held pose and, with
///   `maxLead`, stays within it (m, rad) of the measured pose;
/// - `deltaFrom` "measured": added to the controller's current input; a pose moves from the
///   measured pose, at most `maxStep` (m, rad) per decision (from the target too: each decision's
///   move norm-clipped to it before maxLead applies).
/// `jointTargetClamp` sets the bounds: `limits` uses the joint range, `soft_limits` scales
/// that range about its midpoint, and `none` (the default) sets no bound. A joint input
/// moves a fraction `ema` of the way to the
/// new values, and hold for the episode's first `warmupS` seconds of decisions. A pose delta from
/// the measured pose (not translationOnly) moves a fraction `ema` of the way too, from the held
/// pose: its position along the line, its rotation along the shortest arc (a low-pass). With
/// `noiseStd`, Gaussian noise of that standard deviation is added to each new joint
/// value before its clamp and ema, or to a pose delta's new position (m) and rotation vector (rad:
/// the rotation R becomes exp(log R + n)), before the ema of a delta from the measured pose and
/// after the maxLead of one from the target (whose next delta starts from the noisy target), drawn
/// each decision from a stream keyed by the episode (action noise). A closure is
/// clamped to [0, 1] (see
/// `closureMode`). A slice of joint deltas from the measured input with `substeps` takes the
/// decision's action again before every later physics step of the decision, from the input measured
/// then (mjlab's RelativeJointPositionAction, which with a position PD makes the action a joint
/// velocity). The slice's action feature is "<controller>.<input>" (joint_positions, pose or
/// closure), with "_delta" for deltas.
///
/// A slice with a `command` ("velocity" or "effort") instead gives the velocity or effort targets
/// of an actuator part's joints, whose actuators must be pd or ideal_pd, beside the part's position
/// input (mjlab's JointVelocityAction and JointEffortAction): one value per joint, clipped (clip
/// or clipEach) and scaled, zero at each episode's start; it takes no other setting. Its action
/// feature is "<controller>.joint_velocity" or "<controller>.joint_effort".
struct ActionSpec {
  /// The controller the slice drives, by its scene entry name.
  std::string controller{};
  /// Empty (the controller's input), "velocity" or "effort".
  std::string command;
  /// Empty (absolute), "target" or "measured"; for joint inputs also "filter" or "stop": the
  /// target as its Ruckig filter's reference now, or as the filter's stop point, where the
  /// reference would come to rest if it braked now, computed at the decision. "filter" and "stop"
  /// need a joint Ruckig filter on the controller and are otherwise deltas from the target.
  std::string deltaFrom{};
  /// One value for every action value, or one per value.
  std::vector<mochi::real> scale{1.0};
  /// Absolute joint inputs: "initial" (the controller's initial input), "zero" or, for joint
  /// inputs, "mid_range": each joint's mid-range, the midpoint of its (finite) limits, whatever the
  /// start pose (mjlab_hand's absolute map), for slices without deltaFrom. `scale` stays the
  /// slice's own (mjlab_hand's half of each joint's range takes a per-joint scale), and `ema` and
  /// `warmupS` start from the reset pose, not the mid-range. Or a component output
  /// "<instance>.<output>" (a command's or an event's), for absolute joint and closure slices
  /// without deltaFrom or closureMode: as wide as the slice's input and not a pose, it is read at
  /// each decision as the offset, so it holds what the previous decision's Update wrote (after a
  /// reset, the reset's Update with dt 0): a residual over a reference a component computes. The
  /// `action` feature stays the policy's action. A pose delta from the target with `frame`,
  /// `workspace` or `maxTilt` takes such an output, too: 6 values (translation, then rotation
  /// vector), a step that a component adds to the policy's at each decision.
  std::string offset{"initial"};
  /// Each action value is clipped to [-clip, clip] before its scale; unset for no clip.
  std::optional<mochi::real> clip{};
  /// The same clip per action value, one positive bound for each; empty for none. Not with clip.
  std::vector<mochi::real> clipEach;
  /// Pose deltas: [translation (m), rotation (rad)].
  std::vector<mochi::real> maxStep{};
  /// Pose deltas: [translation (m), rotation (rad)]. Joint deltas: how far (rad) each joint input
  /// may lead its current joint, one value or one per joint (an anti-windup bound).
  std::vector<mochi::real> maxLead{};
  /// Joint inputs: what each new target is clamped to, `names::kJointTargetClamp*`: "none",
  /// "limits" (each joint's range, so that a held target cannot wind past a limit) or "soft_limits"
  /// (the slot's SlotBot::softLimitFactor of each joint's range about its middle). Empty: what the
  /// deprecated clampToSoftLimits and clampToLimits say (JointTargetClampOf), "none" without them,
  /// as Isaac Lab's and mjlab's joint actions, whose held targets can leave the range. Not with
  /// either of them.
  std::string jointTargetClamp;
  /// Old spelling for `soft_limits`. Joint inputs only.
  bool clampToSoftLimits = false;
  /// Deprecated for jointTargetClamp "limits": joint deltas clamp to each joint's range (to the
  /// soft limits with clampToSoftLimits, which clamps either way). Any other slice takes it without
  /// effect, as a resolved dump written before the default changed sets it on every slice.
  bool clampToLimits = false;
  /// Joint inputs and pose deltas from measured.
  std::optional<mochi::real> ema{};
  /// Joint inputs only.
  double warmupS = 0.0;
  bool substeps = false;
  /// Joint inputs and pose deltas, without substeps; 0 for none.
  mochi::real noiseStd = 0;
  /// Joint inputs of a registry robot's hand: its joint target couplings
  /// (RobotRoles::targetConstraints), each in order after the clamp and before the ema.
  /// Legacy-parity labs only.
  bool targetConstraints = false;
  /// Absolute closure inputs only: "binary" closes fully when the scaled value is above 0 and opens
  /// otherwise; "signed" maps scaled values in [-1, 1] to closures in [0, 1]; empty takes the value
  /// as the closure.
  std::string closureMode;
  /// Signed closures only: the closure a scaled value of 0 maps to, in (0, 1); scaled values in
  /// [-1, 0] map linearly to [0, closureCenter] and in [0, 1] to [closureCenter, 1]. Unset is 0.5,
  /// the "signed" map. A gripper whose zero action should squeeze just past contact sets it there.
  std::optional<mochi::real> closureCenter;
  /// Pose deltas only: the slice takes the translation's 3 values and the rotation holds (mjlab's
  /// position-only differential IK action).
  bool translationOnly = false;
  /// Pose deltas from the target only: the axes of the moves, "base" (the default; the pose input's
  /// frame) or "world"; the box of half extents `workspace` (m, 1 or 3 values along the same axes)
  /// around the episode-start target that holds the position; and the largest tilt from the
  /// episode-start rotation `maxTilt` (rad), to which a larger one is scaled down. With a workspace
  /// or maxTilt the slice takes no maxStep or maxLead.
  std::string frame;
  std::vector<mochi::real> workspace;
  std::optional<mochi::real> maxTilt;
  /// Joint deltas from the target only: an error-dependent gain on the scaled values (PolicyIK's
  /// accumulated joint reference), from the errors of the pose_command `gainCommand` at the
  /// decision: g = max(g_p, g_R), g_x = gainMin + (1 − gainMin) clip((e_x − lo) / (hi − lo), 0, 1),
  /// with [lo, hi] gainPositionRamp (m) for the position error and gainRotationRampDeg (degrees)
  /// for the rotation error. Without a gainCommand, g = 1.
  std::string gainCommand;
  double gainMin = 0.1;
  std::vector<double> gainPositionRamp;
  std::vector<double> gainRotationRampDeg;
  /// Deltas from the target only ("target", "filter" or "stop"): how each action value maps to the
  /// step before its clip and scale: "linear" (the default, also empty) or "square", sign(a) a²,
  /// the same largest step with finer resolution near zero.
  std::string actionMap;
  /// A pose_trajectory command's name: the slice takes no action values and streams that command's
  /// "stream" output into the controller's input, a diff_ik arm's TCP pose, before every physics
  /// step, each streamed pose held until the next as a robot receives goals at the stream's rate
  /// (see ActionManager::AddStream).
  std::string stream;
  /// "delta" or "absolute" (with `stream` a pose_trajectory whose samples carry a posture target):
  /// the slice drives the posture target of the controller's diff_ik filter instead of its input,
  /// that command's "posture_stream" plus an offset Δ, Δ += scale a (delta) or Δ = scale a
  /// (absolute) each decision from 0 at each episode's start, unclipped (see
  /// ActionManager::AddPosture).
  std::string posture;

  MOCHI_STRUCT_BEGIN(superdex::lab::ActionSpec)
  MOCHI_ATTRIBUTE(ArrayKey("controller"))
  MOCHI_FIELD(controller)
  MOCHI_FIELD(command);
  MOCHI_FIELD(deltaFrom);
  MOCHI_FIELD(scale)
  MOCHI_FIELD(offset);
  MOCHI_FIELD(clip)
  MOCHI_FIELD(clipEach) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(maxStep);
  MOCHI_FIELD(maxLead);
  MOCHI_FIELD(jointTargetClamp) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(clampToSoftLimits) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(clampToLimits) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(ema)
  MOCHI_FIELD(warmupS) MOCHI_ATTRIBUTE(Units("s"));
  MOCHI_FIELD(substeps);
  MOCHI_FIELD(noiseStd);
  MOCHI_FIELD(targetConstraints);
  MOCHI_FIELD(closureMode);
  MOCHI_FIELD(closureCenter);
  MOCHI_FIELD(translationOnly);
  MOCHI_FIELD(frame);
  MOCHI_FIELD(workspace) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(maxTilt) MOCHI_ATTRIBUTE(Units("rad"));
  MOCHI_FIELD(gainCommand);
  MOCHI_FIELD(gainMin);
  MOCHI_FIELD(gainPositionRamp) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(gainRotationRampDeg);
  MOCHI_FIELD(actionMap);
  MOCHI_FIELD(stream);
  MOCHI_FIELD(posture);
  MOCHI_STRUCT_END()
};

/// A joint_qp filter keeps each pair of its collisionGeometry this far apart [m] (its collision
/// rows' safety distance).
inline constexpr double kJointQpSafetyDistance = 0.005;

/// A filter between the action and one controller (see LabConfig::actionFilters): the action
/// manager's trajectory generator for it. Each physics step it turns the input the action slices
/// hold into a joint reference (positions, velocities, accelerations) that the controller and
/// actuators track: the positions are the controller's input; an actuator part whose actuators are
/// all pd or ideal_pd takes the velocities as velocity targets; a JSC_V3 streams the whole
/// reference (in setpoint mode, which the env sets; its spec's feed-forward settings decide what
/// its law uses); position actuators and LAB_JOINT_PD take the positions alone. Filters keep the
/// robot controllers' timing: they restart at the measured joints at each reset and sample at each
/// step's start. They read the joints as the encoders do, each with its driving controller's
/// encoder offset (see TaskEnv's `encoder.offset`).
/// - "ruckig": time-optimal, jerk-limited trajectories toward each new input (Ruckig, superdex
///   control's JointTrajectoryFilter, as JSC_V3 runs it), replanned from the reference whenever
///   the input changes, within `maxVelocity`, `maxAcceleration` and `maxJerk`; on a registry
///   robot's arm they default to the arm spec's filter (see SlotBot::armFilter "spec"). For a
///   LAB_JOINT_PD, an actuator part or a registry robot's JSC_V3 arm.
/// - "diff_ik": differential IK (superdex control's IkReferenceGenerator) for a registry robot's
///   arm, an actuator part or a JSC_V3 ("arm": "actuator" or "jsc_v3"), as the robot's IK-JSC
///   runs it. The arm's input is then a Pose, the TCP pose in the articulation root frame as a
///   JSC_V3's pose input (see PoseFromInput), which pose action slices drive and the
///   arm's tcp and tcp_target features read. The IK is the arm's "ik_jsc" spec's (its jsc.ik
///   section, with `specOverrides`), on the robot's controller model, solving at the spec's rate,
///   which the physics rate must be a multiple of. With `"solver": "mjlab"` it is mjlab's
///   DifferentialIKAction on the TCP's position instead (the orientation free,
///   mjlab_manipulation's ee_ik): each physics step, one damped least-squares step from the live
///   robot's Jacobian with `damping`, soft joint-limit rows of `jointLimitWeight` at the slot's
///   softLimitFactor, and each joint's step clamped to `maxDq` (see MakeMjlabDiffIkFilter).
/// A joint filter's state is a feature: `<controller>.filter.position` (and `.from_initial`),
/// `.velocity` and `.acceleration`.
/// A filter's controller takes no velocity command: the filter sets its velocity targets.
struct ActionFilterSpec {
  std::string kind;
  /// The controller the filter shapes, by its scene entry name.
  std::string controller;
  /// "ruckig" and "joint_qp" only: the limits (rad/s, rad/s^2, rad/s^3 or m/s, ...), positive: a
  /// list of one value for every joint, or of one per joint in input order; all three empty for
  /// the arm spec's.
  std::vector<mochi::real> maxVelocity;
  std::vector<mochi::real> maxAcceleration;
  std::vector<mochi::real> maxJerk;
  /// "diff_ik" only: a JSON merge patch on the IK-JSC spec; empty for none.
  std::string specOverrides;
  /// "diff_ik" only: "spec" (the default, also when empty) or "mjlab"; and the mjlab solver's
  /// damping (lambda), largest joint step (rad) and joint-limit weight, as mjlab's defaults.
  std::string solver;
  double damping = 0.05;
  double maxDq = 0.5;
  double jointLimitWeight = 0.0;
  /// "diff_ik" only (optional): a pose_trajectory whose segments carry a mid-motion start
  /// ("reset_seed"); each reset then starts the IK moving at the measured joint velocities and the
  /// seed's accelerations, and its target filter at the seed's pose, twist and acceleration.
  std::string seedCommand;
  /// "diff_ik" with the spec solver only: "spec" (the default), the IK spec's target filter
  /// (jsc.ik.target_filter) shaping each new pose input, or "none", for unfiltered RL commands: no
  /// target filter, each pose input the IK's goal as a step (a merge patch removing
  /// jsc.ik.target_filter); not with a seedCommand, which seeds the target filter.
  std::string targetFilter{"spec"};
  /// "joint_qp" only (control::JointQp on a registry robot's arm, solved every physics step on
  /// the arm's nominal model, with effort rows at the arm spec's effort limits times its
  /// effort_limit_scale): each joint's position margin (rad, one value or one per joint; empty for
  /// the arm's JSC_V3 QP margin); the collision geometry document of its collision rows (path
  /// relative to the lab file; empty: no collision rows), each pair kept 5 mm apart, a pair whose
  /// braking certificate no command meets braking as hard as the joints allow along its normal;
  /// and how collision rows that admit no command together give way: "brake_every_joint" (also
  /// when empty: to braking every joint; "brake", its old spelling, is accepted with a warning and
  /// stays as written) or "minimum_violation" (by the least squared shortfall,
  /// control::JointQpCollisionRelaxation); none with obstacleInfeasible "fault".
  std::vector<mochi::real> positionMargin;
  std::string collisionGeometry;
  std::string collisionRelaxation;
  /// "joint_qp" with a collisionGeometry only: bodies of the geometry on "world", each placed by
  /// a task object (body name to object name): at each reset the body takes the object's pose,
  /// the body as the geometry declares it in the object's frame, and keeps it through the episode
  /// (static obstacles). Empty for none.
  std::unordered_map<std::string, std::string> collisionObjects;
  /// "joint_qp" with a collisionGeometry only: whether a solve that predicts an overlap faults the
  /// filter. Such a solve relaxed its collision rows or braked a pair as hard as the joints allow,
  /// and at its reference one solve period later two of the geometry's capsules overlap: their raw
  /// distance (as `<controller>.filter.min_distance` measures it, without the 5 mm safety
  /// distance) is below 0. The arm then holds at the joints measured at that step, at rest, and the
  /// filter is failed until the next reset (`<controller>.filter.fault`). False (the default): such
  /// solves only count.
  bool faultOnPredictedOverlap = false;
  /// "joint_qp" with a collisionGeometry only: what a solve does when a pair's braking certificate
  /// goes unmet or the collision rows admit no command together. "relax" (also when empty): the
  /// pair brakes as hard as the joints allow along its normal, and the rows relax
  /// (collisionRelaxation). "fault": no row relaxes or weakens and no tail plays: such a solve is
  /// infeasible (control::JointQpCollisionInfeasible::Fault), so the filter faults, and
  /// solveFailure decides the reference (`<controller>.filter.unsafe_pair_faults` and
  /// `.filter.conflict_faults` count the two causes; collisionRelaxation is refused). "brake",
  /// which needs obstacleMaxBrakes and obstacleFloorSlackM: no row relaxes (collisionRelaxation is
  /// unused). Each solve that takes a command certifies its braking tail, its step then every joint
  /// braking at its full limits until it lands exactly at rest, on the raw capsule distances: each
  /// pair at or above its floor less obstacleFloorSlackM, but not below 0, at every solve period
  /// (the floor is the 5 mm safety distance, or the smaller gap the pair had at the reset) and at
  /// or above 0 between them, whatever the slack (a pair overlapping at the reset is held to that
  /// gap instead of 0). It stores the tail; such a solve, or one whose tail fails that check, is a
  /// brake step instead, which plays the stored tail's next period back
  /// (control::JointQpCollisionInfeasible::Brake; `<controller>.filter.brakes` and
  /// `.filter.consecutive_brakes`; unsafe_pairs and relaxed stay 0). The obstacleMaxBrakes-th brake
  /// step in a row, a brake step with no tail stored (after a reset whose own braking failed the
  /// check), and a brake step after which the reference one solve period later has two capsules
  /// overlapping (raw distance below 0, `.filter.brake_overlaps`, which the check rules out unless
  /// the geometry changed) fault the filter: the arm then holds at the joints measured at that
  /// step, at rest, until the next reset (`<controller>.filter.fault`). The hold drops the rest of
  /// the tail (in sim the episode ends there; on hardware the tail should first play to rest, a
  /// follow-up). A pair that overlaps at the reset makes the first brake step fault through
  /// brake_overlaps whatever obstacleMaxBrakes is (the O1 bank's floors rule it out).
  /// faultOnPredictedOverlap's solves (relaxed or braked pairs) do not occur under "brake" or
  /// "fault".
  std::string obstacleInfeasible;
  /// "joint_qp" with obstacleInfeasible "brake" only, and required there: the brake steps in a
  /// row that fault, positive.
  std::optional<int> obstacleMaxBrakes;
  /// "joint_qp" with obstacleInfeasible "brake" only, and required there [m]: how far below its
  /// floor a pair may be at a solve period of a checked tail (control::JointQpConfig::
  /// tailFloorSlack), for the collision rows' first-order prediction error; finite, at least 0 and
  /// below kJointQpSafetyDistance. The effective floor at the solve periods is then the safety
  /// distance less it (4.5 mm at 0.0005), never below 0; between them every pair stays at or above
  /// 0.
  std::optional<double> obstacleFloorSlackM;
  /// "joint_qp" only: what a solve that fails does (one whose QP finds no command, or fails for any
  /// other reason; control::JointQpSolveFailure). "brake_and_fault" (also when empty): the
  /// reference brakes each joint on its own as hard as its limits allow (with obstacleInfeasible
  /// "brake", the solve is a brake step instead), and the filter faults
  /// (`<controller>.filter.fault`). "fault": the filter faults and holds at once, without braking:
  /// the arm holds at the joints measured at that step, at rest, until the next reset (with
  /// obstacleInfeasible "brake", the brake step plays its period back first, and the hold drops
  /// the rest of the tail). Either way `<controller>.filter.failed_solves_<status>` counts the
  /// failed solves since the reset by their status (every update that did not return Ok, a
  /// refusal before any solve included). Unset, the resolved lab omits it. A lab with
  /// solveFailure, obstacleInfeasible, effortInfeasible or startInsideSafety "fault" must end the
  /// episode on `<controller>.filter.fault` with a termination that is not a time-out and that
  /// fires when it reads 1 (Above a threshold in [0, 1) or AtLeast one in (0, 1]), or TaskEnv
  /// refuses it: faultPolicy covers only controller faults.
  std::string solveFailure;
  /// "joint_qp" only: what a solve does when its effort rows (at the arm spec's effort limits
  /// times its effort_limit_scale) leave it no command (control::JointQpEffortInfeasible).
  /// "drop" (also when empty): the rows are dropped and the QP solved again without them
  /// (`<controller>.filter.effort_dropped` counts those solves). "fault": the rows stay, and a
  /// solve that has a command only without them is infeasible, so the filter faults and
  /// solveFailure decides the reference (`<controller>.filter.effort_faults`). A filter without
  /// effort rows refuses the key. Unset, the resolved lab omits it.
  std::string effortInfeasible;
  /// "joint_qp" with a collisionGeometry only: what the first solve after a reset does with a pair
  /// already inside the 5 mm safety distance (control::JointQpStartInsideSafety). "hold_gap" (also
  /// when empty): the pair's floor becomes its gap then, so that it may not close further. "fault":
  /// nothing holds the gap, and that solve is infeasible, so the filter faults and solveFailure
  /// decides the reference. Either way `<controller>.filter.start_inside_safety` counts those
  /// solves. Unset, the resolved lab omits it.
  std::string startInsideSafety;

  MOCHI_STRUCT_BEGIN(superdex::lab::ActionFilterSpec)
  MOCHI_FIELD(kind)
  MOCHI_FIELD(controller)
  MOCHI_FIELD(maxVelocity);
  MOCHI_FIELD(maxAcceleration);
  MOCHI_FIELD(maxJerk);
  MOCHI_FIELD(specOverrides) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_FIELD(solver);
  MOCHI_FIELD(damping);
  MOCHI_FIELD(maxDq) MOCHI_ATTRIBUTE(Units("rad"));
  MOCHI_FIELD(jointLimitWeight);
  MOCHI_FIELD(seedCommand);
  MOCHI_FIELD(targetFilter) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(positionMargin) MOCHI_ATTRIBUTE(Units("rad"));
  MOCHI_FIELD(collisionGeometry);
  MOCHI_FIELD(collisionRelaxation);
  MOCHI_FIELD(collisionObjects);
  MOCHI_FIELD(faultOnPredictedOverlap);
  MOCHI_FIELD(obstacleInfeasible);
  MOCHI_FIELD(obstacleMaxBrakes);
  MOCHI_FIELD(obstacleFloorSlackM) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(solveFailure) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(effortInfeasible) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(startInsideSafety) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/// One observation, critic or record feature: the values policies and records see as `name`,
/// sampled from `feature`, a feature of the grammar (see FeatureScene), of the task (see
/// TaskEnv::Spec) or a component's output. In a lab file `name` defaults to `feature`.
struct FeatureSpec {
  using Noise = FeatureNoise;

  FeatureSpec() = default;
  // Implicit, so that a list of names is a list of features.
  FeatureSpec(std::string name) : name{name}, feature{std::move(name)} {} // NOLINT
  FeatureSpec(char const* name) : FeatureSpec{std::string{name}} {} // NOLINT

  std::string name;
  std::string feature;
  /// Noise added to every value when it is sampled, so that histories hold the noisy samples:
  /// uniform in [noiseLow, noiseHigh], or gaussian with standard deviation noiseStd. Records are
  /// never noisy.
  Noise noise = Noise::None;
  double noiseLow = 0.0;
  double noiseHigh = 0.0;
  double noiseStd = 0.0;
  /// With probability noiseInjectProb a sample is replaced whole instead: by values uniform in
  /// [-noiseInjectUniform, noiseInjectUniform], or with noiseInjectSo3 by a uniformly random
  /// rotation in the rot6d_mjlab layout (rot6d_mjlab features only). Only a noisy feature injects.
  double noiseInjectProb = 0.0;
  double noiseInjectUniform = 0.0;
  bool noiseInjectSo3 = false;
  /// The frames written, oldest first, one control step apart.
  int history = 1;
  /// Factors the written values are multiplied by: none, one for every value, or one per value.
  std::vector<float> scale;
  /// The range [low, high] the written values are clipped to before they are scaled (mjlab's
  /// observation term `clip`); unset for none.
  std::optional<std::array<double, 2>> clip;
  /// Whether the scaled values are soft-saturated, tanh(x), rather than written as they are.
  bool tanh = false;
  /// `<group>.joints.normalized` and `<group>.target_error.normalized` only: whether each mapped
  /// joint (and target) is clamped to [-1, 1] (the default) or written as mapped, past ±1 outside
  /// the range. Observation, critic and record entries take it, `peak:` features too; terms,
  /// terminations and feature metrics read the default map (see the README).
  bool normalizedClip = true;
  /// `<group>.joints.normalized` and `<group>.target_error.normalized` only: the range each joint
  /// maps to [-1, 1], "soft" (the default: the slot's softLimitFactor of the joint's range about
  /// its middle, the full range at factor 1) or "hard" (the joint's full range, whatever the
  /// factor). Entries as for normalizedClip.
  std::string normalizedLimits{"soft"};
  /// The DR keys of the `dr` feature; an empty key reads 0.
  std::vector<std::string> keys;

  bool operator==(FeatureSpec const&) const = default;

  MOCHI_STRUCT_BEGIN(superdex::lab::FeatureSpec)
  MOCHI_ATTRIBUTE(ArrayKey("name"))
  MOCHI_FIELD(name);
  MOCHI_FIELD(feature)
  MOCHI_FIELD(noise);
  MOCHI_FIELD(noiseLow);
  MOCHI_FIELD(noiseHigh);
  MOCHI_FIELD(noiseStd);
  MOCHI_FIELD(noiseInjectProb);
  MOCHI_FIELD(noiseInjectUniform);
  MOCHI_FIELD(noiseInjectSo3);
  MOCHI_FIELD(history);
  MOCHI_FIELD(scale);
  MOCHI_FIELD(clip);
  MOCHI_FIELD(tanh);
  MOCHI_FIELD(normalizedClip);
  MOCHI_FIELD(normalizedLimits);
  MOCHI_FIELD(keys);
  MOCHI_STRUCT_END()
};

/// A command or an event (see Component): its instance name, its kind's name and its params, a JSON
/// object its kind reads (an object in a lab file; JSON text here).
struct CommandSpec {
  std::string name{};
  std::string kind{};
  std::string params{};
  /// False for an event a variant drops (LabVariant::dropEvents): it is bound, so its outputs
  /// exist, but it never runs, so they keep their declared values. In a file, as a resolved
  /// config's dump (DumpLabConfig) writes it.
  bool enabled = true;

  MOCHI_STRUCT_BEGIN(superdex::lab::CommandSpec)
  MOCHI_ATTRIBUTE(ArrayKey("name"))
  MOCHI_FIELD(name)
  MOCHI_FIELD(kind)
  MOCHI_FIELD(params) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_FIELD(enabled)
  MOCHI_STRUCT_END()
};

/// An event: as a command, but run before the commands (see LabConfig::events).
using EventSpec = CommandSpec;

/// A termination: the episode fails, with `name` as its reason, when any value of `feature` (a
/// grammar or task feature, a component output or a term's state, "<term>.state") is above, below
/// or at least `threshold`, or its own of `thresholds` (one per value, e.g. a box's half extent on
/// each axis), after a step's physics, before its terms (as mjlab's terminations): a
/// component output as the previous step's Update left it, a term's state as the previous step's
/// terms left it. With `substeps` it also holds when the comparison held after any physics substep
/// of the decision (mjlab's contact sensor history over the decimation, as `illegal_contact` reads
/// it). A NaN value is a bug, not a failure: it ends the episode as NonFinite, as a non-finite
/// state does. With `timeOut` (mjlab's TerminationTermCfg.time_out) it ends the episode as a
/// truncation, TaskOutcome::TimeLimit with `name` as its reason, which learners bootstrap as they
/// do the time limit (e.g. a reference that ran out), not as a failure; it then comes after the
/// failures and the success, as the time limit does. With `success` it ends the episode as a
/// success, TaskOutcome::Success with `name` as its reason, terminal as the task's success is
/// (e.g. a scripted plan that ended with its goal met): every success counter, the trainers'
/// evaluations and superdex_eval's Success outcome among them, counts it. At one decision the
/// failures come first: a termination that fails and the task's failure criteria, then the
/// terminations with `success`, then the task's success criteria, then the time-outs and the time
/// limit (see TaskEnv). `success` and `timeOut` exclude each other. Both off by default.
struct TerminationSpec {
  using Compare = TerminationCompare;
  std::string name;
  std::string feature;
  Compare compare = Compare::Above;
  float threshold = 0.0f;
  bool substeps = false;
  std::vector<float> thresholds{};
  bool timeOut = false;
  bool success = false;
  /// Optional scalar (width-1) feature whose live value multiplies `threshold` / `thresholds` at
  /// evaluation time (e.g. `"item.bbox_z"` for object-relative lift thresholds). Empty = raw
  /// thresholds.
  std::string thresholdScaleFeature{};
  /// For a termination the env bound without the lab listing it (TaskEnv::ImplicitTerminations),
  /// as a run's resolved lab writes it (WithImplicitBinds): the lab keys and values that bound it,
  /// comma-separated, e.g. "faultPolicy=end_episode". Empty for the lab's own; informational, a
  /// loaded value changes nothing.
  std::string autoBound{};

  MOCHI_STRUCT_BEGIN(superdex::lab::TerminationSpec)
  MOCHI_ATTRIBUTE(ArrayKey("name"))
  MOCHI_FIELD(name)
  MOCHI_FIELD(feature)
  MOCHI_FIELD(compare)
  MOCHI_FIELD(threshold)
  MOCHI_FIELD(substeps);
  MOCHI_FIELD(thresholds);
  MOCHI_FIELD(timeOut);
  MOCHI_FIELD(success) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(thresholdScaleFeature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(autoBound) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/// A reward, metric or curriculum term (see Term, Curriculum): its name, its kind's name and its
/// params (as CommandSpec's); a reward's weight or weight global, a metric's reduce (which the
/// learner applies per episode) and the global a curriculum's pooled value sets (empty for none).
struct TermSpec {
  using Reduce = TermReduce;
  std::string name{};
  std::string kind{};
  std::string params{};
  double weight = 1.0;
  /// A declared global a reward reads its weight from at each step when not empty, `weight` then
  /// left at 1: a curriculum that sets the global changes the weight (mjlab's reward_curriculum).
  std::string weightGlobal{};
  Reduce reduce = Reduce::Mean;
  /// The global a curriculum's pooled value sets. A curriculum without one is logged only: its
  /// value is logged and checkpointed, and no env reads it (as wuji-mjlab's
  /// `reorient_success_curriculum`, which only reports its stage).
  std::string global{};

  MOCHI_STRUCT_BEGIN(superdex::lab::TermSpec)
  MOCHI_ATTRIBUTE(ArrayKey("name"))
  MOCHI_FIELD(name)
  MOCHI_FIELD(kind)
  MOCHI_FIELD(params) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_FIELD(weight);
  MOCHI_FIELD(weightGlobal);
  MOCHI_FIELD(reduce);
  MOCHI_FIELD(global);
  MOCHI_STRUCT_END()
};

inline constexpr std::string_view kGlobalPrefix = "global.";

/// A named float that features read as "global.<name>" (see Collector::SetGlobals).
struct GlobalSpec {
  std::string name;
  float defaultValue = 0.0f;
  /// The value evaluations use; the loader requires it.
  std::optional<float> evalValue;

  MOCHI_STRUCT_BEGIN(superdex::lab::GlobalSpec)
  MOCHI_ATTRIBUTE(ArrayKey("name"))
  MOCHI_FIELD(name)
  MOCHI_FIELD_NAME(defaultValue, "default")
  MOCHI_FIELD_NAME(evalValue, "eval")
  MOCHI_STRUCT_END()
};

/// A task object's frame in its first actor's frame, for an object whose prefab's origin is not
/// the point the task places and measures it by (such as a cube's corner, not its center).
struct ObjectFrame {
  std::array<double, 3> translation{};

  MOCHI_STRUCT_BEGIN(superdex::lab::ObjectFrame)
  MOCHI_FIELD(translation) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_STRUCT_END()
};

/// A reset rule against starts inside the robot: while a vertex of a checked link's surface lies
/// deeper than `depth` inside the object's bounding box (in its own frame, which is exact for a box
/// such as a cube), the reset draws the objects' pose-class offsets again, at most `retries` times;
/// the last draw stands. The episode's other draws (its DR, its events' and commands' draws) stay,
/// so the robot's start is the same in every draw, unless `redrawResetDr`. The check is geometric:
/// it holds at any physics rate and contact setting, where Mochi may eject such an object during
/// the first steps.
struct ResetValidity {
  /// The task object checked; empty for no check.
  std::string object;
  /// The robot's links checked: a link glob (e.g. "*_distal") or a link set's feature name (e.g.
  /// "end_effector.groups.collision").
  std::string links;
  double depth = 0.002;
  int retries = 10;
  /// Each redraw also draws the reset DR entries again (e.g. the hand's joint offsets), so the
  /// robot's start changes with the object's.
  bool redrawResetDr = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::ResetValidity)
  MOCHI_FIELD(object)
  MOCHI_FIELD(links)
  MOCHI_FIELD(depth) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(retries)
  MOCHI_FIELD(redrawResetDr);
  MOCHI_STRUCT_END()
};

/// Reset depenetration: after the reset DR, moves
/// the listed free bodies out of the listed counterparts along the counterpart-side contact normals
/// of Mochi's contact query (translation only, no physics step), checks the hand's self pairs, and
/// redraws what it cannot resolve. The order inside one draw is fixed: the hand draw; the self
/// check (a self pair deeper than `trigger` below `margin` redraws only the hand-joint reset draw,
/// the reset DR entries on the end effector's joints, keeping the object pose); the projection; a
/// full check of body and self pairs (a failure redraws the bodies' pose-class offsets, and the
/// reset DR with `redrawResetDr`). Self and body redraws share one `retries` cap. On exhaust
/// `onExhaust` says what happens: "count" (the episode runs from the last draw, flagged and
/// counted) or "error" (the reset fails, naming the lab, env, episode, pair and depth). A lab holds
/// it as an optional block: absent, nothing changes and the dump has no such key. Every key but
/// `bodyPairs` is required inside it (a container may be written empty). A lab may not set it with
/// `resetValidity.object`.
struct ResetDepenetration {
  /// Task objects (rigid, one actor each) to move, or "robot" for the single robot's free root.
  std::optional<std::vector<std::string>> bodies;
  /// Optional: pairs of `bodies` (task objects, each with sample points) also cleared from each
  /// other, e.g. two balls. A listed pair's contacts go through the same projection, checks and
  /// redraws as a body's contacts with a counterpart; both bodies move, each by half the push.
  /// Absent or empty: no body pair is checked.
  std::optional<std::vector<std::vector<std::string>>> bodyPairs;
  /// The robot links the bodies are cleared from: a link glob or "end_effector.<link set>"; "" for
  /// none. Never the skin, which is no link.
  std::optional<std::string> against;
  /// Scene actors the bodies are cleared from (e.g. "StaticPlane" for a floor), by name.
  std::optional<std::vector<std::string>> actors;
  /// The links whose self pairs are checked (a glob or "end_effector.<link set>"); "" for none.
  std::optional<std::string> selfLinks;
  /// Overlaps shallower than this below `margin` are tolerated (resting contact) [m].
  std::optional<double> trigger;
  /// The clearance the projection aims for [m].
  std::optional<double> margin;
  std::optional<int> maxIterations;
  /// The most a body may move in one reset [m].
  std::optional<double> maxShift;
  /// The push-through check's dead band: the cosine between a counterpart's mean push and the
  /// direction from it toward the body must be above tau; below -tau is a push-through, within
  /// +-tau uncertain; both redraw, counted apart.
  std::optional<double> tau;
  /// For pairs seen only from the body's side (the counterpart has no sample points): the deepest
  /// overlap the projection trusts, by counterpart name glob [m]; deeper, or no glob matching,
  /// redraws. A counterpart that several globs match gets the smallest of their depths.
  std::optional<std::unordered_map<std::string, double>> maxDepth;
  std::optional<int> retries;
  std::optional<bool> redrawResetDr;
  /// "count" or "error" (see above).
  std::optional<std::string> onExhaust;
  /// "box": the full check also runs the exact triangle test: every
  /// counterpart triangle against each box-shaped body's exact box shrunk by `trigger`, 13-axis
  /// separating-axis test; a hit redraws the bodies (boxStops). It sees thin parts and edges that
  /// slip between the body's sample points; bind refuses a body that is not a box. "none": no test.
  std::optional<std::string> bodyExact;
  /// "mesh": the self check also runs the exact mesh test on every selfLinks pair the scene lets
  /// collide (triangle-triangle, then the depth inside the other closed mesh); a pair deeper than
  /// `trigger` redraws the hand-joint draw (selfMeshStops). Bind refuses it without selfLinks or
  /// without a hand-joint draw. "none": no test.
  std::optional<std::string> selfExact;

  MOCHI_STRUCT_BEGIN(superdex::lab::ResetDepenetration)
  MOCHI_FIELD(bodies)
  MOCHI_FIELD(bodyPairs)
  MOCHI_FIELD(against)
  MOCHI_FIELD(actors)
  MOCHI_FIELD(selfLinks)
  MOCHI_FIELD(trigger) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(margin) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(maxIterations)
  MOCHI_FIELD(maxShift) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(tau)
  MOCHI_FIELD(maxDepth)
  MOCHI_FIELD(retries)
  MOCHI_FIELD(redrawResetDr)
  MOCHI_FIELD(onExhaust)
  MOCHI_FIELD(bodyExact)
  MOCHI_FIELD(selfExact);
  MOCHI_STRUCT_END()
};

/// Franka Desk's end-effector load, which the arm's firmware carries: a
/// constant force of `mass` times the lab's
/// gravity, against it (a gravity event leaves it), at `center` in the frame of the arm's tool link
/// (RobotRoles::toolLink), applied before every physics step as the joint torques J^T w on top of
/// the controllers' efforts, with w the force and its moment about the link's center of mass and J
/// the link's Jacobian. It carries the end effector of a slot with SlotBot::endEffectorGravity,
/// whose links feel gravity while the arm's stay weightless. Mass 0: none.
struct DeskLoad {
  double mass = 0.0;
  std::array<double, 3> center{};

  MOCHI_STRUCT_BEGIN(superdex::lab::DeskLoad)
  MOCHI_FIELD(mass) MOCHI_ATTRIBUTE(Units("kg"));
  MOCHI_FIELD(center) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_STRUCT_END()
};

/// One controller over the arms of every slot (SlotBot::controllers "arm": "shared_ik"): a
/// station's superdex::robotics::JointSpaceIkController over one model of all the slots' robots,
/// the lab's bot scene as one URDF rooted at the world, with each arm's joints controlled, every
/// other movable joint of the slots' robots passive (entered at its measured state, e.g. a
/// gripper's, which its own controller still drives), and one IK task per arm on its registry TCP.
/// Each arm's input is its TCP pose in its robot's root frame (a Pose action slice).
struct SharedIk {
  /// The controller spec (a superdex::control spec with a jsc section in setpoint mode and an ik
  /// section; its collision_geometry is relative to it), relative to the lab file.
  std::string spec;
  /// A JSON merge patch on the spec; an object in a lab file, JSON text here; empty for none.
  std::string specOverrides;
  /// The gravity the controller commands: "full" (the scene's) or "none".
  std::string gravityCompensation = "full";
  /// "spec" (the default): the spec's target filter (jsc.ik.target_filter) shapes each arm's pose
  /// input; "none": no target filter, each pose input its arm's IK goal as a step.
  std::string targetFilter{"spec"};

  MOCHI_STRUCT_BEGIN(superdex::lab::SharedIk)
  MOCHI_FIELD(spec)
  MOCHI_FIELD(specOverrides) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_FIELD(gravityCompensation);
  MOCHI_FIELD(targetFilter) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/// The station's geometry as domain randomization (LabConfig::station): the task root's pose at
/// α = 0 in the scene's task frame, such as an earlier station's base-to-task transform carried
/// into this scene, and the two features whose values bound α. Each reset draws α uniformly between
/// them (globals that a curriculum widens, which eval episodes set to 1 for the scene's own
/// station) and places the task's spawns, static ones included, at the task root moved the fraction
/// 1 − α of the way to that pose: its translation along the line, its rotation along the shortest
/// arc. Static spawns get there during the first physics step, without velocity. The feature
/// "station.alpha" reads the episode's α. For native resets: a restored frame keeps its recorded
/// poses.
struct StationSpec {
  std::array<double, 3> translation{};
  /// A quaternion (x, y, z, w).
  std::array<double, 4> rotation{0.0, 0.0, 0.0, 1.0};
  /// The features of α's two bounds, read at each reset; empty for no station randomization.
  std::vector<std::string> alpha;

  MOCHI_STRUCT_BEGIN(superdex::lab::StationSpec)
  MOCHI_FIELD(translation) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(rotation)
  MOCHI_FIELD(alpha)
  MOCHI_STRUCT_END()
};

/// A contact pair override the env sets when it is built: after the task objects spawn and before
/// the DR binds and the scene settles, each actor pair `pair` selects takes the fields `params`
/// sets, over the pair's override from the assets if it has one, keeping its other fields. Unlike
/// a base scene's overrides, a side may name task objects. It is the pair's nominal value: a
/// `pair_contact` DR entry scales or adds to it, and restores it.
struct ContactPairSpec {
  /// The pairs, as a `pair_contact` DR entry's target: `pair/<selector>|<selector>`, each side
  /// selecting links, spawns or scene fixtures (e.g. `pair/spawn/ball_*|bot/hand/links/*`).
  std::string pair;
  /// The fields to set; at least one.
  mochi::ContactPairParamsOverride params;

  MOCHI_STRUCT_BEGIN(superdex::lab::ContactPairSpec)
  MOCHI_FIELD(pair)
  MOCHI_FIELD(params)
  MOCHI_STRUCT_END()
};

/// Domain randomization of the robots' mounts: each reset moves every slot
/// robot's and held bot's root from where the bot scene places it by its own random rigid offset,
/// a translation of length uniform in `radius` (m) along a uniformly random direction and a
/// rotation of angle uniform in `rotation` (rad) about a uniformly random axis, both in world axes
/// about the root. `scale`, a feature of one value read at each reset, multiplies both (e.g. a
/// global with eval value 0, so that evaluations run on the scene's mounts); empty for 1. Off when
/// both ranges are 0. A restored bank frame keeps its recorded mounts.
struct BasePoseSpec {
  std::array<double, 2> radius{0.0, 0.0};
  std::array<double, 2> rotation{0.0, 0.0};
  std::string scale;

  MOCHI_STRUCT_BEGIN(superdex::lab::BasePoseSpec)
  MOCHI_FIELD(radius) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(rotation) MOCHI_ATTRIBUTE(Units("rad"));
  MOCHI_FIELD(scale) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/// Bounds past which a finite state is physically impossible for the task: the remains of a
/// simulation blow-up (an object flung kilometres away), which the finite check lets through. An
/// episode whose state leaves them ends as NonFinite with failure "bounds", as a non-finite state's
/// does, so learning leaves its decisions out. A bound of 0 is off; both are off by default.
struct StateBounds {
  /// How far any task object (a free-root articulated object's root link) may move from where it
  /// started the episode.
  double maxDisplacement = 0.0;
  /// The largest speed: a rigid actor's linear (m/s) and angular (rad/s) speed, and each joint
  /// speed of an articulated actor (m/s or rad/s by joint).
  double maxSpeed = 0.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::StateBounds)
  MOCHI_FIELD(maxDisplacement) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(maxSpeed) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/// A variant of a lab (see LoadLabFile): the lab as written, with these changes.
struct LabVariant {
  /// Replaces LabConfig::randomInitialStep.
  std::optional<bool> randomInitialStep;
  /// Replaces LabConfig::episodeS, the episode's length (s); 0 keeps the task's.
  std::optional<double> episodeS;
  /// Drops the observation and critic features' noise and noise injection.
  bool dropNoise = false;
  /// Drops the DR entries and `randomize_field` events drawn at startup; the others stay.
  bool dropStartupDr = false;
  /// Disables these events, by name (e.g. interval pushes); each must be one of the lab's. A
  /// disabled event never runs and its outputs read zero (see CommandSpec::enabled); a disabled
  /// `randomize_field` event draws nothing, its DR key reading as a dropped startup entry's.
  std::vector<std::string> dropEvents;
  /// Replaces LabConfig::physicsHz, e.g. to evaluate a policy at another physics rate.
  std::optional<int> physicsHz;
  /// Replaces LabConfig::integrationMethod unless empty.
  std::string integrationMethod;
  /// Replaces LabConfig::newtonRelStepTol when set.
  std::optional<mochi::real> newtonRelStepTol;
  /// Replaces every robot's TaskEnvRobot::actuatorMode unless empty, e.g. "explicit" to evaluate a
  /// policy on the robot's controller.
  std::string actuatorMode;
  /// DR entries appended to the lab's, in LabConfig::dr's format: e.g. an evaluation profile's
  /// contact damping. No startup entries when dropStartupDr.
  std::string dr;

  MOCHI_STRUCT_BEGIN(superdex::lab::LabVariant)
  MOCHI_FIELD(randomInitialStep)
  MOCHI_FIELD(episodeS)
  MOCHI_FIELD(dropNoise);
  MOCHI_FIELD(dropStartupDr);
  MOCHI_FIELD(dropEvents);
  MOCHI_FIELD(physicsHz) MOCHI_ATTRIBUTE(Units("1/s"));
  MOCHI_FIELD(integrationMethod);
  MOCHI_FIELD(newtonRelStepTol);
  MOCHI_FIELD(actuatorMode);
  MOCHI_FIELD(dr) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_STRUCT_END()
};

/// A camera's image as the lab's policies take it: its name, the camera sensor's name, then the
/// fields of a robotics::ImageTransformParams (crop, density, resize, pad, blur). The lab is the
/// only definition of a camera's transform; an exported policy keeps a copy only to check it.
struct CameraImageSpec : robotics::ImageTransformParams {
  /// The image's name, by which a learner's observation groups read it (EnvSpec::images): an
  /// identifier (letters, digits and underscores, not starting with a digit), unique among the
  /// lab's images, and neither "actor" nor "critic", which name the lab's feature groups.
  std::string name;
  std::string camera;
  /// The decisions whose images of this camera the policy sees, the decision's last: its frame
  /// history (an episode's first decision repeats its own image), which the policy keeps; 1: the
  /// decision's image alone.
  int history = 1;

  MOCHI_STRUCT_BEGIN(superdex::lab::CameraImageSpec)
  MOCHI_BASE_CLASS(superdex::robotics::ImageTransformParams)
  MOCHI_FIELD(name)
  MOCHI_FIELD(camera)
  MOCHI_FIELD(history)
  MOCHI_STRUCT_END()
};

/// A task's lab: a bot scene (robot, station, cameras), a task file (the objects placed at reset,
/// when an episode succeeds or fails, the physics rate and the time limit), and how a policy sees
/// and drives the robot, how it is rewarded and measured, and what is randomized. A .superdex_lab
/// file holds one (see LoadLabFile); its keys are the reflected names below.
struct LabConfig {
  /// Human-readable notes; not read by the runtime.
  robotics::BotSceneMetadata metadata;
  /// The bot scene and the task file ("scene" and "task" in a lab file, relative to `directory`).
  std::string botScene;
  std::string task;
  /// The directory the file's relative paths resolve against: "base", "scene", "task", "robots",
  /// the slots' controller models, the shared IK's spec, the action filters' collision geometry
  /// and component params' files (BindContext::LabPath). A file sets it (relative to the file's
  /// folder, or absolute) when it is a copy of a lab made elsewhere; otherwise LoadLabFile sets it
  /// to the file's folder. A base may not set it.
  std::string directory;
  /// The bot chosen for each slot of the bot scene, by slot name: one of the bots the slot offers.
  /// The env builds the chosen bots and the bots in no slot; a slot the lab does not choose builds
  /// none of its bots. The env drives the robot of each chosen slot (see TaskEnv, NamesSlots).
  std::unordered_map<std::string, SlotBot> slots;
  /// A .superdex_robots registry (see LoadRobotRegistry), relative to the lab file; empty when the
  /// bot scene declares the robot's controllers.
  std::string robots;
  /// Bots in no slot whose controllers hold their inputs instead of leaving their DOFs passive,
  /// such as an idle second arm: each controller's initial input (a pose input: the bot's live
  /// pose) after a reset, or a restored frame's recorded targets for the bot.
  std::vector<std::string> heldBots;
  int controlHz = 20;
  /// The physics rate (Hz) and the episode's length (s) in place of the task's; 0 keeps the task's.
  int physicsHz = 0;
  double episodeS = 0.0;
  /// Mochi's time integrator for the env's scene: "backward_euler" or "bdf2"; empty is backward
  /// Euler.
  std::string integrationMethod;
  /// The relative step tolerance of the scene's Newton solve (Mochi's
  /// NonLinearSolverParams::relStepTol): each step's solve stops once its update is at most this
  /// fraction of the solution; 0 disables this criterion. Unset takes physicsProfile's, then the
  /// scene's if it differs from Mochi's kDefaultRelStepTol, then basePhysicsProfile's.
  std::optional<mochi::real> newtonRelStepTol;
  /// The most Newton iterations of each step's solve (Mochi's NonLinearSolverParams::maxIter), at
  /// least 1; unset keeps the scene's, Mochi's default 4 unless its base scene sets another.
  std::optional<int> newtonMaxIter;
  /// Mochi's Newton line search for the env's scene, and its most trials per Newton iteration (at
  /// least 1); unset keeps Mochi's default (WolfeStrong with 8 trials, formerly ResidualNorm with
  /// 4).
  std::optional<mochi::LineSearchType> lineSearchType;
  std::optional<int> lineSearchMaxIter;
  /// Contact pair overrides the env sets when it is built (see ContactPairSpec), in order: a later
  /// entry's fields replace an earlier one's on a pair both select.
  std::vector<ContactPairSpec> contactPairs;
  /// Whether contacts prefer Mochi's elasto-plastic friction over velocity-regularized friction
  /// (Mochi's ContactParams::preferElastoPlasticFriction): written to every actor with contact
  /// parameters once the task objects spawn. Unset keeps each actor's own, Mochi's default true
  /// unless its asset sets another. A contact pair override of the field still decides its pair.
  /// Mochi uses elasto-plastic friction where it supports it (rigid colliders, static or dynamic,
  /// under backward Euler, BDF2 and the other integrators whose step ends at its last stage); other
  /// contacts use velocity-regularized friction.
  std::optional<bool> elastoPlasticFriction;
  /// Versioned Lab defaults, independent of the opt-in solver profile. Always serialized so
  /// a resolved lab pins its version. Use "superdex_pre_2026_12" to replay runs saved before
  /// the profiles: legacy contacts, and the 1e-12 Newton step tolerance under backward Euler.
  std::string basePhysicsProfile{names::kSuperDex202612};
  /// Per-lab overrides of the base contact defaults, in meters. They replace the legacy
  /// smoothing width and its default threshold, not calibrated contacts or subsequent DR.
  std::optional<mochi::real> penaltySmoothingHalfDistance;
  std::optional<mochi::real> penaltyThresholdDefault;
  /// A named set of physics settings the lab opts into, each of which the lab's own key overrides:
  /// "mochi_recommended_2026_11", the Mochi team's recommended settings of 25 Nov 2026
  /// (integrationMethod "bdf2", contactDamping 1, implicitNormalForceForDissipation true,
  /// fittedContactFrictionHessian false, and newtonRelStepTol Mochi's default kDefaultRelStepTol,
  /// which the Mochi team keeps; see PhysicsProfileSettings). Empty for none.
  std::string physicsProfile;
  /// Whether the scene's friction reads the contact's current normal force rather than the one at
  /// the step's start (Mochi's ExperimentalEvalParams::implicitNormalForceForDissipation). Unset
  /// keeps the scene's, Mochi's default false unless its scene file sets another.
  std::optional<bool> implicitNormalForceForDissipation;
  /// Whether the scene's Coulomb friction uses the Hessian of a fitted quadratic potential (true)
  /// or the exact one (false) (Mochi's ExperimentalEvalParams::fittedSaturationHessian
  /// .contactFriction). Unset keeps the scene's, Mochi's default true unless its scene file sets
  /// another.
  std::optional<bool> fittedContactFrictionHessian;
  /// Normal contact damping (s/m, Mochi's ContactParams::normalViscousDampingCoefficient) of every
  /// actor with contact parameters that has none of its own (0, Mochi's default), the task
  /// objects and a skinned bot's skin included, written once the task objects spawn; an actor
  /// whose asset sets a damping keeps it (a skin also keeps one a startup skin_contact entry
  /// gives; see TaskEnv::DampedActors). Unset writes none. Not negative.
  std::optional<mochi::real> contactDamping;
  /// Control steps an episode may run, in place of the episode's length; 0 keeps the length.
  /// For short test and smoke runs.
  int maxSteps = 0;
  /// Whether each env's first episode starts at a random step in [0, maxSteps) of its time limit,
  /// keyed by the seed and the episode, so the time limits of many envs do not all fall together.
  bool randomInitialStep = false;
  /// Control steps the scene settles for at construction, before the reset baseline is captured.
  /// Default 0: none, as mjlab; the labs that settle name their steps.
  int settleSteps = 0;
  /// Control steps of zero action the scene settles for after each reset that restores no bank
  /// frame, before the episode starts: after the reset events, the DR and
  /// the reset rule, each through the whole action path (the slices' shaping and noise, held
  /// decisions, the action filters) and the control step's physics, with nothing observed,
  /// rewarded or judged. The noise and the holds draw from streams of their own, apart from the
  /// decisions'. Then the episode starts from the settled scene: the controllers restart, their
  /// inputs and the action filters start again as after any reset, the task's criteria and the
  /// time limit start, and the start poses (`displacement`) are taken. ResetPoseFromBase keeps the
  /// pose the reset placed an object at. 0 settles none.
  int resetSettleSteps = 0;
  /// Observation features in policy order (see FeatureScene).
  std::vector<FeatureSpec> observation;
  /// The action slices in policy order, one per driven controller.
  std::vector<ActionSpec> actions;
  /// The policy's actions clamped to [-clipActions, clipActions] before the appliers, the terms and
  /// the `action` features see them; unset for
  /// none. A non-finite action still ends the episode.
  std::optional<mochi::real> clipActions;
  /// The probability that a decision keeps the controllers' held inputs and the joint commands'
  /// targets instead of taking the action (a latency skip): one draw per decision from a
  /// stream keyed by the episode, the same for every robot; never at an episode's first decision.
  /// Legacy-parity labs only.
  double actionHoldProbability = 0.0;
  /// Whether the lab may take the legacy action path, which new labs never use (no command noise,
  /// no low-pass, no target projection): action noise (ActionSpec::noiseStd), a pose delta's ema, a
  /// hand's target couplings (ActionSpec::targetConstraints) and held decisions
  /// (actionHoldProbability); and the arm's Desk load (deskLoad).
  bool legacyParity = false;
  /// The arm's Desk load, for a lab of one slot with SlotBot::endEffectorGravity; legacy-parity
  /// labs only.
  DeskLoad deskLoad;
  /// Bounds past which a finite state ends the episode as NonFinite (see StateBounds); off by
  /// default.
  StateBounds stateBounds;
  /// Filters between the action slices and the controllers, at most one per controller.
  std::vector<ActionFilterSpec> actionFilters;
  /// The shared IK of the slots' arms (see SharedIk); unused while its spec is empty.
  SharedIk sharedIk;
  /// The critic observation group's features (see EnvSpec::critic); none when empty.
  std::vector<FeatureSpec> critic;
  /// The measurement sensor each joint group's joint position features read, by group (e.g.
  /// {"end_effector": "joint_encoder"}): the sensor of that name among the group's robot's bot's
  /// sensors, whose axis labels name joints (a SENSOR_JOINT_ENCODER, or a delay line over one).
  /// The group's joint position features, observations, critic and records alike, read the
  /// positions of its latest sample (see TaskEnv): its samples are joint states ({2, joints}:
  /// positions, then velocities). An unmapped group's features, joint velocities, poses, terms,
  /// terminations and components read the simulation.
  std::unordered_map<std::string, std::string> measurements;
  /// Further joint groups, each over another group's joints, by name (e.g. {"end_effector_sim":
  /// "end_effector"}): the same DOFs, targets, initial pose, efforts and action filter, named apart
  /// so that `measurements` can map one and not the other, e.g. a critic reading the simulation
  /// while the policy reads the encoder. The group must be a controller's or a robot's, and the
  /// name no other group's or pose's.
  std::unordered_map<std::string, std::string> jointGroups;
  /// The cameras' images as camera policies take them, one entry per camera at most; a camera
  /// without one renders its whole sensor frame at its own size.
  std::vector<CameraImageSpec> images;
  /// Features recorded at each control step for learning (see TaskEnv::WriteRecord): any
  /// observation feature, a component's output, or the task's "task.outcome",
  /// "task.success.criteria" and "task.failure.criteria". A record has one frame and no noise.
  std::vector<FeatureSpec> record;
  /// The env's events and commands, each list run in order, events before commands (see TaskEnv).
  std::vector<EventSpec> events;
  std::vector<CommandSpec> commands;
  /// Endings beside the task's criteria (failures, or with `timeOut` truncations and with `success`
  /// successes; see TerminationSpec), each kind checked in this order: the first that holds names
  /// the ending.
  std::vector<TerminationSpec> terminations;
  /// First-class episode objects to spawn on top of `botScene` (reusing `robotics::SpawnEntry`,
  /// keyed by `name`, insertable/removable via `labOverrides`). Mutually exclusive with legacy
  /// `task` (`.superdex_task`).
  mochi::DynamicArray<superdex::robotics::SpawnEntry> objects;
  /// First-class task termination criteria (success/failure groups & leaves, reusing
  /// `robotics::TerminationCriteria`). Mutually exclusive with legacy `task` (`.superdex_task`).
  superdex::robotics::TerminationCriteria criteria;
  /// Leaf-only typed reflection overrides (`ApplyOverrides`) targeting inherited `LabConfig`
  /// fields such as `objects/...`, `criteria/...`, `physicsHz`, `episodeS`, and `taskCriteriaAt`.
  /// Consumed and cleared during `LoadLabFile` so resolved configs stay flat.
  mochi::DynamicArray<superdex::robotics::BotOverrideEntry> labOverrides;
  /// When the task's criteria (its file's terminationCriteria) are checked: "substep" after every
  /// physics step, in the bot scene (see BotScene::StartTermination); "decision" once per
  /// decision, after its physics substeps, so that what holds only between two decisions' ends
  /// does not count, as mjlab checks its terminations. Empty is "decision" (see TaskCriteriaAt).
  std::string taskCriteriaAt;
  /// What a failed update of a slot's arm does to the episode, for an arm that can fail one: a
  /// JSC_V3 or OSC_V3, the registry's or the bot scene's, or a shared IK arm. Either way the arm
  /// handles the failure as its controller does (a JSC_V3 or the shared IK holds where it failed,
  /// with its spec's hold gains), and `<slot>.arm.fault` reads 1 until reset. "end_episode" (the
  /// default): the episode fails at the end of that decision, as a termination on the feature would
  /// end it, named after it ("arm_fault", "<slot>_arm_fault"); a lab termination on the feature
  /// keeps its own name, and may not be a time-out (`timeOut`) or a success (`success`), which
  /// would make the fault a truncation or a success. "hold_position": the episode runs on unless
  /// one of `terminations` reads that feature.
  std::string faultPolicy{"end_episode"};
  /// As a run's resolved lab writes it (WithImplicitBinds): each default the env applied because
  /// the lab sets none, "<controller>: <key>=<value>" (TaskEnv::AppliedDefaults). Informational, a
  /// loaded value changes nothing.
  std::vector<std::string> appliedDefaults{};
  /// When records and terminations read what the components' Sense derives from a decision's
  /// physics: "live" (the default; empty is the same) after Sense, so they see this decision's;
  /// "previous" before it, so they see the previous decision's (the order before 25 Nov 2026). The
  /// terms read them after Sense either way. Termination samples taken at the physics substeps
  /// (TerminationSpec substeps) see the previous decision's outputs in both.
  std::string senseTiming;
  /// The globals components may read; each must be read as "global.<name>" by a feature, a
  /// component's or term's input or a reward's weight (see TaskEnv::Create).
  std::vector<GlobalSpec> globals;
  /// Reward, metric and curriculum terms (see Terms), each list in order.
  std::vector<TermSpec> rewards;
  std::vector<TermSpec> metrics;
  std::vector<TermSpec> curricula;
  /// The metric (one of `metrics`, by name) whose episode value, reduced by its reduce, counts an
  /// episode as a success above 0.5 for superdex_eval's successRate and the episode recorder;
  /// empty: an episode succeeds when it ends in the Success outcome, which a task scored at its
  /// time limit (lift, reach) never does (see EpisodeSucceeded). A dump leaves it out when empty.
  std::string successMetric;
  /// Domain randomization as JSON text: an array of entries {"key", "distribution", "temporal",
  /// "target"} (see dr::ParseEntries); each entry's key fixes what it changes. Empty for
  /// none.
  std::string dr;
  /// Redraws a reset that starts the object inside the robot; none when its object is empty.
  ResetValidity resetValidity;
  /// Moves reset bodies out of overlap (see ResetDepenetration); absent: off, and not dumped.
  std::optional<ResetDepenetration> resetDepenetration;
  /// Randomizes the station's geometry (see StationSpec); off when its `alpha` is empty.
  StationSpec station;
  /// Randomizes the robots' mounts (see BasePoseSpec); off when both its ranges are 0.
  BasePoseSpec basePose;
  /// Pose classes the task's reset-state randomization links to, by name.
  std::unordered_map<std::string, PoseClass> poseClasses;
  /// Task objects' frames, by object name: every pose feature of the object, and every placement
  /// of it (its command's, a pose class's, a demo's), is of this frame. Objects not named keep
  /// their first actor's frame.
  std::unordered_map<std::string, ObjectFrame> objectFrames;
  /// Scene actors the features name by role, e.g. {"knob": "Knob_M8_50mm_4273T84/knob"} (the
  /// manipulation tasks' scene entities): each role is a pose of the feature grammar (see
  /// FeatureScene), the actor's root frame, whatever the actor is: a scene bot's link or
  /// articulated actor, a base scene's fixture, a task object's actor. An actor is named as a
  /// contact feature's: its name, or its name's part after a '/'. A role may not already name a
  /// pose or a joint group.
  std::unordered_map<std::string, std::string> entities;
  /// With the episode ID, keys every draw the env makes; a Collector's training envs derive theirs
  /// with the run's seed (see Collector::Create).
  uint64_t seed = 0;
  /// The lab's variants by name (see LoadLabFile); not read by the runtime.
  std::unordered_map<std::string, LabVariant> variants;
  /// The lab file this was loaded from, which TaskEnv's errors name; empty for a config built in
  /// code. Not in the file.
  std::string source;
  /// The base lab file `source` names (see LoadLabFile), resolved; empty without one. Not in the
  /// file.
  std::string baseSource;
  /// The part that a composed lab's task base shares with other tasks, which `baseSource` names as
  /// its own base, resolved; empty without one. Not in the file.
  std::string sharedBaseSource;

  // Registries read while expanding referenced link groups. Not serialized.
  std::vector<std::string> linkGroupSources;
  /// Whether TaskEnv drops the DR entries drawn at startup, as a variant's
  /// LabVariant::dropStartupDr makes it. In a file, as a resolved config's dump writes it.
  bool dropStartupDr = false;
  /// Task spawnable prefabs declared by a composed/multi-axis lab: JSON object `{name: path}` or
  /// array `[{"name": ..., "path": ...}]`; empty for none.
  std::string taskSpawnablePrefabs;
  /// Required action interface per slot: {<slot>: {"arm": "pose"|"joint_positions"|"none",
  /// "end_effector": "joint_positions"|"closure"|"none"}}; JSON object text, empty for none.
  std::string actionInterface;
  /// Pre-composition reflection overrides on a composed scene; empty for none.
  mochi::DynamicArray<superdex::robotics::BotOverrideEntry> sceneOverrides;
  /// Composed-lab sensor configuration ("from_station" or empty; "none" is refused).
  std::string sensorConfig;
  /// Declarative golden controller collision policy JSON object (`golden_collision/1`); omitted
  /// when empty.
  std::string collisionPolicy;
  /// Pre-declared dynamic obstacle collider slots JSON array; omitted when empty.
  std::string dynamicObstacles;
  /// Optional verification tags for values owned by this lab/control/embodiment file. Untagged
  /// values default to "placeholder".
  std::vector<robotics::VerificationEntry> verification;
  /// Resolved embodimentBase and controlBase paths when loaded via 3-axis composition. Not in the
  /// file.
  std::string embodimentBaseSource;
  std::string controlBaseSource;
  /// True when loaded via multi-axis composition (embodimentBase and/or controlBase). Not in the
  /// file.
  bool multiAxis = false;
  /// Whether TaskEnv runs its bot scene's cameras that have a capture clock: a camera sensor wired
  /// to inputs, such as a robotics::SensorSceneState through a delay line (see TaskEnv::Camera).
  /// Not in the file.
  bool cameras = false;
  /// DR values by episode (its index) in place of drawing them, e.g. a recording's or a Python
  /// sampler's: an env built for an episode takes its startup values, and each reset its episode's
  /// reset values and pose offsets, with the episode's draws (events, commands, noise) following
  /// its episode seed. A reset refuses an episode without an entry, an entry whose keys are not
  /// exactly the env's, and startup values other than the env's. Null to draw. Not in the file.
  std::shared_ptr<robotics::DREpisodeList const> drValues;
  /// With drValues: episode e takes the values of the entry of index e mod the list's size, so a
  /// list of N entries indexed 0..N-1 serves every episode (e.g. one entry per row of a pool the
  /// lab reads in episode order); the episode keeps its own index and episode seed, so its other
  /// draws (events, commands, noise) are its own, not the entry's. Not in the file.
  bool drValuesCycle = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::LabConfig)
  MOCHI_FIELD(metadata) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD_NAME(botScene, "scene") SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(task) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(directory) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(slots) SUPERDEX_LAB_OWNER(Merged);
  MOCHI_FIELD(robots) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(heldBots) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(controlHz) MOCHI_ATTRIBUTE(Units("1/s")) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(physicsHz) MOCHI_ATTRIBUTE(Units("1/s")) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(episodeS) MOCHI_ATTRIBUTE(Units("s")) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(integrationMethod) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(newtonRelStepTol) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(newtonMaxIter) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(lineSearchType) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(lineSearchMaxIter) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(contactPairs) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(elastoPlasticFriction)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(basePhysicsProfile) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(penaltySmoothingHalfDistance)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(penaltyThresholdDefault)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(physicsProfile)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(implicitNormalForceForDissipation)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(fittedContactFrictionHessian)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(contactDamping)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(maxSteps) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(randomInitialStep) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(settleSteps) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(resetSettleSteps) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD_NAME(observation, "observations")
  MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(actions) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(clipActions) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(actionHoldProbability) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(legacyParity) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(deskLoad) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(stateBounds) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(actionFilters) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(sharedIk) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(critic) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(measurements) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(jointGroups) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(images) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD_NAME(record, "records")
  MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(events) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(Merged);
  MOCHI_FIELD(commands) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(terminations) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(objects)
  MOCHI_ATTRIBUTE(NoSerializeDefaults)
  MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(criteria) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(labOverrides) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(taskCriteriaAt) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(faultPolicy) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(appliedDefaults) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(senseTiming) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(globals) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(rewards) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(metrics) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(curricula) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(successMetric) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(dr) MOCHI_ATTRIBUTE(JsonString) SUPERDEX_LAB_OWNER(Merged);
  MOCHI_FIELD(resetValidity) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(resetDepenetration) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(station) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(basePose) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(poseClasses) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(objectFrames) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(entities) MOCHI_ATTRIBUTE(OverrideInsertable) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(seed) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(variants) SUPERDEX_LAB_OWNER(Merged);
  MOCHI_FIELD(dropStartupDr) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(taskSpawnablePrefabs)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(actionInterface)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(sceneOverrides) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(LeafOnly);
  MOCHI_FIELD(sensorConfig) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(EmbodimentBase);
  MOCHI_FIELD(collisionPolicy)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(ControlBase);
  MOCHI_FIELD(dynamicObstacles)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(TaskBase);
  MOCHI_FIELD(verification) MOCHI_ATTRIBUTE(NoSerializeDefaults) SUPERDEX_LAB_OWNER(Merged);
  MOCHI_STRUCT_END()
};

/// The training variant's name: the lab as written.
inline constexpr char const* kTrainVariant = "train";

/// The event kind that randomizes a model field (mjlab's `randomize_field`): any parameter of the
/// world by path, e.g. contact stiffness, joint friction or gravity. Its params are a DR field
/// entry's (see dr::ParseFieldEntry and dr::BuiltinFields), and `temporal` ("startup", "reset",
/// the default, or "interval", as a DR entry's) says when it draws. It draws with the DR entries
/// rather than as a component: at startup and at each reset before the other events, and at
/// intervals before the other interval events. Its draws are DR values under the event's name
/// (TaskEnv::DrValues, the `dr` feature's keys).
inline constexpr std::string_view kRandomizeField = "randomize_field";
/// The `randomize_field` param that says when it draws.
inline constexpr std::string_view kTemporalParam = "temporal";
/// The DR fields that place a bot's root, a body or a joint: the reset DR a frame restore can keep
/// its own placement over (dr::Randomizer::ApplyResetKeeping), as an imported demo's frames do.
inline constexpr std::array<std::string_view, 4> kPoseFields{
    "bot.root_position",
    "bot.root_rotation",
    "body.position",
    "joint.position"};

/// The DR fields of the joints' readings: written first at each reset, before a frame restore,
/// the reset events and the controllers' inputs read the joints (dr::Randomizer::ApplyResetOf).
inline constexpr std::array<std::string_view, 1> kMeasurementFields{"encoder.offset"};

/// The field families of `randomize_field` events: dr::BuiltinFields, and the env's own:
/// `action.delay` on `robot` (every robot's controller inputs reach its controllers that many
/// physics steps late; `action.delay_decisions` in decisions), `sensor.delayMs` and
/// `sensor.jitterMs` on `sensor/<glob>` (the latency and jitter, ms, of the bot scene's measurement
/// delay lines whose node names match; startup or reset; their largest delayMs + jitterMs must fit
/// in each line's bufferMs) and `encoder.offset` on joints. An action
/// delay is its draw rounded to whole steps (e.g. `uniform_int`). `encoder.offset` (abs, one value
/// or one per DOF) changes no physics: the joints' encoders and the controllers that drive them
/// read the joints with it, as `dr/robot/joint_encoder_offset`.
mochi::Span<dr::FieldFamily const> LabFields();

/// The DR field entry of `randomize_field` event `event`; `problem` is set to what is wrong (its
/// field checked against LabFields) or cleared.
dr::Entry RandomizeFieldEntry(EventSpec const& event, std::string& problem);

/// Loads a .superdex_lab file: a JSON object of LabConfig's reflected fields, deserialized by
/// simple_reflection, which refuses an unknown key, an unknown enum value or a value of the wrong
/// type (the error names the file, and the key or value with its path). Missing keys keep their
/// defaults; "scene" and "task" are required, relative to the file's "directory" (by default its
/// folder) or absolute.
///
/// A file may name a "base" lab (relative to its "directory" or absolute; a base has no
/// "directory" itself, and no base except a composed lab's task base, see the README): the file's
/// keys then replace the base's, whole (a list or object is replaced, not merged), and the base's
/// "scene", "task" and "robots" stay relative to the base.
/// Labs that share a task keep it in one base and differ only in their own keys.
///
/// `variant` names the lab's variant to load: "train" is the file as written; any other must be a
/// key of "variants", whose entry changes the file's settings (see LabVariant).
///
/// Then checks what the reflected types cannot (see CheckLabConfig): one chosen slot, named, with
/// its bot named and a positive soft-limit factor, names (features default theirs to their
/// feature), noise and injection, records without noise or history, "keys"
/// for the `dr` feature only, action slices (see ActionSpec), each term list's own settings (a
/// reward's weight or weight global, a metric's reduce, a curriculum's global), term names unique
/// over the three lists, distinct event and command names (none of "collector", "cli" and "dr",
/// which prefix other random streams), params that are JSON objects, `randomize_field` events'
/// params, terminations, pose classes, the DR entries, and the slot's registry settings, which need
/// "robots" (which then gives the base link the slot may not set). Each reward's weight global
/// and each curriculum's global must be declared, a global may be set by one curriculum only, and a
/// logged-only curriculum may not be named like a global. The slots against the bot scene's (each
/// a slot it declares, choosing a bot that slot offers), event, command and term kinds and their
/// params are checked when TaskEnv is built, whose errors name the file (LabConfig::source).
///
/// Returns false and sets `error`, naming the file, on failure.
bool LoadLabFile(
    std::string const& path,
    std::string const& variant,
    LabConfig& config,
    std::string& error);

/// LoadLabFile's training variant.
bool LoadLabFile(std::string const& path, LabConfig& config, std::string& error);

/// `config` as a lab file that LoadLabFile reads back to it (its "train" variant): every
/// reflected field, defaults included, keys sorted, with `variants` empty, the variant being
/// applied already, and its paths absolute (`directory`, which its component params' files stay
/// relative to, among them), so that it loads from any folder. A dump of the config it loads is
/// the same text.
[[nodiscard]] std::string DumpLabConfig(LabConfig const& config);

/// The config a run ran, for its resolved lab: `config` with the terminations its env bound that
/// it does not list (`implicitTerminations`, TaskEnv::ImplicitTerminations, each with its
/// autoBound rule) appended, and the defaults the env applied (`appliedDefaults`,
/// TaskEnv::AppliedDefaults). Loaded back, those terminations are the lab's own, so its env binds
/// the same ones and lists none as implicit.
[[nodiscard]] LabConfig WithImplicitBinds(
    LabConfig config,
    std::vector<TerminationSpec> const& implicitTerminations,
    std::vector<std::string> const& appliedDefaults);

/// The directory `config`'s relative paths resolve against: its `directory`, else the folder of
/// its `source`; empty for none (the working directory).
[[nodiscard]] std::string LabDirectory(LabConfig const& config);

/// When `config`'s task criteria are checked, names::kTaskCriteriaAtSubstep or
/// names::kTaskCriteriaAtDecision: its taskCriteriaAt, or "decision" when that is empty.
[[nodiscard]] std::string_view TaskCriteriaAt(LabConfig const& config);

/// The resolved base defaults (meters) for contacts without their own calibration.
struct LabContactDefaults {
  mochi::real penaltySmoothingHalfDistance;
  mochi::real penaltyThresholdDefault;
};

/// The base defaults, optional solver profile and per-lab overrides.
struct PhysicsProfileSettings {
  /// Empty is backward Euler (see LabConfig::integrationMethod).
  std::string integrationMethod;
  std::optional<mochi::real> contactDamping;
  std::optional<bool> implicitNormalForceForDissipation;
  std::optional<bool> fittedContactFrictionHessian;
  std::optional<mochi::real> newtonRelStepTol;
  LabContactDefaults contact{};
  /// The base profile's Newton step tolerance, for when `newtonRelStepTol` is unset and the scene
  /// keeps Mochi's default.
  mochi::real baseRelStepTol{};
  /// Whether `baseRelStepTol` also replaces a tolerance the scene sets.
  bool baseRelStepTolReplacesScene{};
};

/// Resolve the base profile even when `physicsProfile` is empty. Each explicit lab key wins.
[[nodiscard]] PhysicsProfileSettings ResolvePhysicsProfile(LabConfig const& config);

/// Use the explicit clamp if set. Otherwise, use `soft_limits` if the soft-limit flag is set,
/// `limits` for a delta with the limit flag set, or `none`.
[[nodiscard]] std::string_view JointTargetClampOf(ActionSpec const& slice);

/// The component output "<instance>.<output>" a slice's offset names (see ActionSpec::offset), or
/// empty for "initial", "zero", "mid_range" and a name without an instance and an output.
[[nodiscard]] std::string_view OffsetOutputOf(ActionSpec const& slice);

/// LoadLabFile's checks, for a config from anywhere; TaskEnv makes them when it is built. Defaults
/// feature names to their features. Returns the first problem, or empty.
std::string CheckLabConfig(LabConfig& config);

/// True when `config` is a composed lab (multi-axis composition or any slot using `golden_ir` /
/// `golden_bundle`).
[[nodiscard]] bool IsComposedLab(LabConfig const& config);

/// Whether the lab's names of a robot's parts start with its slot ("right.arm.joints"): always with
/// several slots, and in a composed lab of one if an action slice does ("right.arm"), so that a
/// task written for two robots also runs on a station with one.
[[nodiscard]] bool NamesSlots(LabConfig const& config);

/// Strictly parses a lab's `collisionPolicy` JSON object and top-level `dynamicObstacles` JSON
/// array into a `superdex::control::CollisionPolicy`.
[[nodiscard]] bool ParseLabCollisionPolicy(
    std::string const& collisionPolicyJson,
    std::string const& dynamicObstaclesJson,
    superdex::control::CollisionPolicy& out,
    std::string& error);

/// Ownership axis of reflected LabConfig field `field` (by its JSON name), or nullopt if unlisted.
[[nodiscard]] std::optional<LabFieldOwner> LabConfigFieldOwner(std::string_view field);

/// Ownership axis of reflected SlotBot field `field` (by its JSON name), or nullopt if unlisted.
[[nodiscard]] std::optional<LabFieldOwner> SlotBotFieldOwner(std::string_view field);

/// Materializes a LabConfig's episode task specification (`objects`, `criteria`, `physicsHz`,
/// `episodeS`) as a `robotics::BotTaskPrefab` — directly from native LabConfig fields when
/// `config.task` is empty, or via the one-way legacy `.superdex_task` converter (handling both
/// `resetState` and `_legacySpawns` and strictly refusing mutual exclusion with native
/// `objects`/`criteria`).
[[nodiscard]] bool ResolveLabTaskSpec(
    LabConfig const& config,
    superdex::robotics::BotTaskPrefab& out,
    int& physicsHzOut,
    double& episodeSOut,
    std::string& error);

/// Canonical sorted JSON dump of a lab's resolved episode specification (`objects`, `criteria`,
/// `taskCriteriaAt`, `physicsHz`, `episodeS`), identical before and after retiring
/// `.superdex_task`.
[[nodiscard]] bool
DumpCanonicalEpisodeSpec(LabConfig const& config, std::string& outJson, std::string& error);

} // namespace superdex::lab
