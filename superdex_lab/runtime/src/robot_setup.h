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

#include <superdex_lab/controllers/inverse_dynamics_joint_actuator.h>
#include <superdex_lab/controllers/joint_actuator.h>
#include <superdex_lab/robots.h>

#include <superdex/control/collision_geometry.h>
#include <superdex/control/controller_spec.h>
#include <superdex/control/ik_reference.h>
#include <superdex/control/joint_trajectory_filter.h>
#include <superdex/control/robot_description.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace superdex::lab {

/// An idc_jsc or pd_gravity_comp actuator's law (see robotics::InverseDynamicsJointActuatorParams);
/// unset values default to the arm's spec (see SetUpRegistryControllers).
struct RobotInverseDynamics {
  /// GravityPd for pd_gravity_comp, whose kp and kd are its joint stiffness and damping.
  robotics::InverseDynamicsLaw law = robotics::InverseDynamicsLaw::InverseDynamics;
  mochi::DynamicArray<mochi::real> kp;
  mochi::DynamicArray<mochi::real> kd;
  std::optional<bool> velocityFeedForward;
  std::optional<bool> accelerationFeedForward;
  bool explicitLaw = false;
  std::string modelPath;
};

/// An actuator's hard constraints, as the robot controller's QP keeps them (see
/// control::QpSettings). Each per-joint array holds one value or one per matched joint, and is
/// empty when unset.
struct RobotActuatorConstraints {
  /// Position, when positionMargin is set: each joint stays within [lower + margin, upper - margin]
  /// where its velocity takes it in positionPreview seconds (0 when unset), lower and upper its
  /// joint limits [rad or m, s].
  mochi::DynamicArray<mochi::real> positionMargin;
  std::optional<mochi::real> positionPreview;
  /// Velocity, when velocityLimit is set: |velocity| <= limit - margin (margin 0 when unset)
  /// [rad/s or m/s].
  mochi::DynamicArray<mochi::real> velocityLimit;
  mochi::DynamicArray<mochi::real> velocityMargin;
};

/// One of a robot's actuators: its name (DR targets it as "actuator/<bot>/<name>"; empty for
/// "actuator<k>", k its index among the robot's actuators) and parameters. An idc_jsc actuator
/// has `inverseDynamics`, and `params` (type pd) holds its joints, effort limit, armature, dry
/// friction and natural damping.
struct RobotActuator {
  std::string name;
  robotics::JointActuatorParams params;
  std::optional<RobotInverseDynamics> inverseDynamics;
  /// The fraction s in (0, 1] of each joint's effort limit L that the actuator may use: it clips at
  /// s L (a motor under JSC_V3 also gives s to the controller as its effort_limit_scale). One
  /// value, one per matched joint, or empty for 1. With `effortScaleFromSpec`, the registry arm's
  /// spec's effort_limit_scale instead (see SetUpRegistryControllers).
  mochi::DynamicArray<mochi::real> effortScale;
  bool effortScaleFromSpec = false;
  /// Whether the entry names its `law` rather than its type: such an actuator on a registry arm
  /// takes its effort scale and its constraints from the arm's spec unless it gives them.
  bool fromLaw = false;
  /// Its constraints: the lab's, whose unset values come from the registry arm's spec when it
  /// drives the arm's joints; with `constraintsFromSpec`, the spec's, which the arm must have (see
  /// SetUpRegistryControllers). None for an actuator without.
  std::optional<RobotActuatorConstraints> constraints;
  bool constraintsFromSpec = false;
};

/// An actuator as the lab's limit tracking sees it (see RobotControllers::SetActuatorLimits): its
/// name, its joints in match order and its resolved constraints; a motor (whose efforts a JSC_V3
/// gives) also has its effort limits times its effort scale, per joint, negative for none.
struct ActuatorLimits {
  std::string name;
  std::vector<std::string> joints;
  std::optional<RobotActuatorConstraints> constraints;
  bool motor = false;
  std::vector<mochi::real> motorEffortLimit;
};

/// A registry robot's arm JSC_V3 as SetUpRegistryControllers binds it, for a joint_qp filter's
/// nominal model (see CreateArmJointQp): its model's URDF, its spec file, the merge patch it runs
/// the spec with, and its gravity compensation ("full", "none" or "exclude_actuator_model"); all
/// empty for an arm without a JSC_V3.
struct ArmJscV3Binding {
  std::string model;
  std::string specPath;
  std::string specPatch;
  std::string gravity;
  /// When SetUpRegistryControllers defers shared-model binding (composed labs, zero URDF export),
  /// holds the serialized ControllerOscV3Params/ControllerJscV3Params with empty modelPath so
  /// TaskEnv binds the controller directly via SetParamsWithModel without writing any URDF.
  std::string deferredParamsJson;
};

/// The controllers a task env runs on a registry robot, by part ("arm", "end_effector"), written
/// into the controlled bot's scene entry before the bot is created:
/// - "jsc_v3" (arm): robotics' JSC_V3 on the arm's spec, with the spec's filter: the arm's "jsc_v3"
///   spec, or else its "ik_jsc" spec without its IK and, when the arm gives one, with its joint
///   trajectory filter instead of setpoint mode; with `armFilter` "none", in setpoint mode without
///   a filter; `armSpecOverrides`, a JSON merge patch (empty for none), then patches the spec. Its
///   input is the arm joints' positions; with "arm" in `referenceParts` and `armFilter` "none", the
///   streamed reference (init arg floatInput "reference"). The controller model is the robot's
///   controller model (a URDF, or the URDF of a bot file) or else the URDF of `prefab`, the bot's
///   nominal prefab (the registry's prefab changes, no startup DR), written once to the cache (see
///   ControllerModelCache), its continuous joints bounded to one turn either way as the V3
///   controllers' model needs. Gravity is compensated in full, on the scene's gravity.
/// - "width" (a gripper's end effector), "joint_pd" (a hand's): a joint PD from the end
///   effector's width or joint_pd spec, a LAB_JOINT_PD on the commanded joints:
///   stiffness and damping as Kp and Kd, the effort limits as its saturation. A gripper's runs in
///   closure mode over its width command (closure 1 at the closed target). It also drives the bot's
///   other joints outside the arm (a gripper's closed chain) with zero gains, so they stay passive.
/// - "basic_jsc_pd" (a hand's end effector): a LAB_JOINT_PD on the hand's joints with the end
///   effector's BASIC_JSC_PD params file.
/// - "actuator", for either part: an actuator part, a LAB_JOINT_ACTUATORS named after the part on
///   its joints (the arm's, or the end effector's commanded joints), which its position, pd and
///   ideal_pd actuators drive directly. A part in `referenceParts` (one a joint command drives)
///   takes the reference input (LabJointActuators::IsReference). The joints keep the bot's friction
///   and armature unless the actuators override them. The bot's other joints outside the arm (a
///   gripper's closed chain) get a zero-gain LAB_JOINT_PD, "passive".
/// - "idc_jsc" (arm): an actuator part (a LAB_JOINT_ACTUATORS) driven by idc_jsc actuators (see
///   robotics::InverseDynamicsJointActuator): the arm's registry motors, with their effort limits
///   and armature, turned idc_jsc.
/// - "shared_ik" (arm): a LAB_SHARED_IK_ARM on the arm's joints, an arm of the lab's shared IK
///   (LabConfig::sharedIk), which computes its efforts. Its joints take idc_jsc's joint parameters
///   (the registry motors' armature and friction), and no actuator drives them.
/// - "scene", for every part: the scene entry's own controllers, and no registry actuators.
/// - "scene:<controller>" (arm): the scene entry's controller of that name, renamed "arm", in place
///   of all of the entry's, beside the end effector's registry controller (not an actuator part).
///   As under "scene", no registry actuators: the bot keeps its own joint parameters.
/// The robot's actuators are, for each part, those of its registry actuators
/// (RobotRoles::armActuators, endEffectorActuators) that fit its controller: the motors under a
/// controller, the others on an actuator part; `actuators` (SlotBot::actuators, see
/// ParseActuators), when not empty, replaces them all. They go to the parts that own their joints:
/// position, pd and ideal_pd actuators into actuator parts; motors only set up a jsc_v3 arm
/// (below), as no controller passes its effort through one, and need a gear of 1. With
/// `botEndEffectorJoints` (SlotBot::endEffectorJoints "bot"), the end effector's actuators drop
/// their armature, dry friction and natural damping, so its joints keep the bot file's own.
/// EditRegistryPrefab writes their armature, dry friction and natural damping overrides onto the
/// bot's joints, so the bot is created with them; and a JSC_V3 arm whose motors give every arm
/// joint an armature or an effort limit takes them as its spec's armature and effort limits (before
/// `armSpecOverrides`), so the controller's model is the simulated arm. An idc_jsc actuator's unset
/// values come from the arm's jsc_v3 spec, else its ik_jsc spec, with `armSpecOverrides`: its Kp,
/// Kd and feed-forward flags, its effort limits in full (not scaled by effort_limit_scale) and its
/// armature; its model is the JSC_V3's controller model. An actuator's effortScale "spec" is the
/// arm's JSC spec's effort_limit_scale (with `armSpecOverrides`), on arm joints only, as are its
/// constraints "spec" (the spec's QP's position margin and preview, its velocity limits and its
/// QP's velocity margin); on the arm joints of an arm with a spec, a law entry's unset effort scale
/// and the unset constraints of a law entry, or of an entry with constraints, come from the spec
/// too (the constraints only when the spec has a QP); a JSC_V3 arm
/// takes its motors' effortScale, which they must share, as its effort_limit_scale. The end
/// effector defaults to "width" on a
/// gripper with a width spec, else "joint_pd", else "basic_jsc_pd", for the first spec the end
/// effector has; the arm has no default.
///
/// With `explicitMode` (SlotBot::actuatorMode "explicit"), an arm whose actuators have the
/// inverse_dynamics law ("idc_jsc", or "actuator" with idc_jsc actuators) runs as the robot runs
/// it: the arm's JSC_V3 in setpoint mode without a filter, with the law's gains, feed-forward flags
/// and resolved constraints in its spec (QP margins, preview, velocity limits), on motors that keep
/// the actuators' joints, names, effort limits, armature and effort scale; the law must drive every
/// arm joint. Unset values are the spec's, so an idc_jsc entry without an effort scale runs at the
/// spec's effort_limit_scale here, while builtin it clips at its full limits. `explicitLaws`
/// should then be set too.
///
/// Every JSC_V3 arm holds position on a failed update until reset (`hold_position`); whether the
/// episode then runs on or ends is LabConfig::faultPolicy's. Under a robot driver's gravity
/// (`driverModel`, the driver's nominal model, not empty; see SlotBot::driver) the arm commands no
/// gravity: a JSC_V3 runs without gravity compensation, its efforts residuals; idc_jsc and
/// pd_gravity_comp actuators drop their law's gravity term.
///
/// `limits` receives each actuator's ActuatorLimits, and `armBinding` the arm's JSC_V3 binding.
///
/// Returns false and sets `error` when a part or type is unknown, the robot lacks the spec a type
/// needs, a spec's joints are not the part's, or the model cannot be written; and when two
/// actuators share a joint, an actuator is a motor or drives a joint outside an actuator part or
/// joints of two parts, or an actuator part's joint has none.
bool SetUpRegistryControllers(
    RobotRoles const& robot,
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& armFilter,
    std::string const& armSpecOverrides,
    std::string const& actuators,
    std::set<std::string> const& referenceParts,
    bool botEndEffectorJoints,
    bool explicitLaws,
    bool explicitMode,
    std::string const& driverModel,
    robotics::BotPrefab const& prefab,
    robotics::BotEntry& entry,
    std::vector<ActuatorLimits>& limits,
    ArmJscV3Binding& armBinding,
    std::string& error,
    bool skipSharedArmActuators = false,
    bool deferSharedModel = false);

/// Writes to `path` the URDF of a robot's nominal model, as a robot driver's gravity takes it (see
/// SlotBot::driver): the registry robot's controller model when `robot` has one, else `prefab`,
/// the robot's bot as its file builds it, without startup DR. False with `error` set on failure.
bool NominalModel(
    RobotRoles const* robot,
    robotics::BotPrefab const& prefab,
    std::string& path,
    std::string& error);

/// Whether a registry robot's arm becomes a JSC_V3 in explicit mode (see SetUpRegistryControllers):
/// `actuatorMode` is "explicit" and the arm's controller in `controllers` is "idc_jsc", or
/// "actuator" with one of `actuators` (SlotBot::actuators) of the inverse_dynamics law.
[[nodiscard]] bool ExplicitJscV3Arm(
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& actuatorMode,
    std::string const& actuators);

/// Without a robots registry: makes each scene joint controller (a LAB_JOINT_PD) that `controllers`
/// (SlotBot::controllers) types "actuator", e.g. {"hand": "actuator"}, an actuator part of the same
/// name, or types "actuator:<scene controller>" an actuator part of the key's name, e.g.
/// {"end_effector": "actuator:hand"}: a LAB_JOINT_ACTUATORS on the controller's joints with
/// `actuators` (SlotBot::actuators, see ParseActuators) that drive them, taking the reference input
/// when the part is in `referenceParts`. The controller's law never runs; actions, features and
/// start banks see the same name, joints and initial input. Refuses another type, a name `entry`
/// lacks, a closure LAB_JOINT_PD, a motor or an idc_jsc actuator, an actuator off the parts' joints
/// or on two parts, and a part joint without an actuator.
bool SetUpSceneActuatorParts(
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& actuators,
    std::set<std::string> const& referenceParts,
    bool explicitLaws,
    robotics::BotPrefab const& prefab,
    robotics::BotEntry& entry,
    std::vector<ActuatorLimits>& limits,
    std::string& error);

/// Without a robots registry: writes `actuators`' (SlotBot::actuators) armature, dry friction and
/// natural damping overrides onto `prefab`'s joints, as EditRegistryPrefab does.
bool EditScenePrefab(std::string const& actuators, robotics::BotPrefab& prefab, std::string& error);

/// Parses SlotBot::actuators: a JSON array (empty text for none) of actuators, each {"name",
/// "joints": [regular expressions], "type": "motor", "position", "pd" or "ideal_pd", "stiffness",
/// "damping", "effortLimit", "gear", "armature", "frictionloss", "viscousDamping"}, each number one
/// value for every joint or a list of one per matched joint (see robotics::JointActuatorParams).
/// An "idc_jsc" actuator takes "kp", "kd", "velocityFeedForward", "accelerationFeedForward" and
/// "explicit" (see RobotInverseDynamics) in place of "stiffness", "damping" and "gear". A
/// "pd_gravity_comp" actuator (robotics::InverseDynamicsLaw::GravityPd: a pd actuator with constant
/// gains, no velocity or effort targets, plus idc_jsc's gravity effort) needs "stiffness" and
/// "damping", takes "explicit" (an ideal_pd actuator in place of the pd) and no "gear". An entry
/// may name its "law" in place of its type: "position", "pd", "inverse_dynamics" (idc_jsc),
/// "gravity_pd" (pd_gravity_comp) or "motor" (see RobotActuator::fromLaw). Every actuator takes
/// "effortScale" (see RobotActuator::effortScale): a number or list in (0, 1], or "spec"; and
/// "constraints" (see RobotActuatorConstraints): "spec", or {"position": {"margin", "preview"},
/// "velocity": {"limit", "margin"}}, any key left out. Keys are strict. Returns false and sets
/// `error` on failure.
bool ParseActuators(
    std::string const& json,
    std::vector<RobotActuator>& actuators,
    std::string& error);

/// The effort scale a slot's actuators (`actuators`, else the registry arm's) take from `robot`'s
/// arm JSC spec (jsc_v3, else ik_jsc) with `armSpecOverrides`, as SetUpRegistryControllers fills
/// it: the spec's `effort_limit_scale` when an entry with effortScale "spec", or one that names its
/// law and gives no effortScale, drives arm joints of `prefab`; nothing when none does, the arm has
/// neither spec, or it does not parse.
[[nodiscard]] std::optional<double> ActuatorsArmSpecEffortScale(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    std::string const& actuators,
    robotics::BotPrefab const& prefab);

/// `actuators` with every law explicit (SlotBot::explicitActuators): position and pd become
/// ideal_pd with the same gains, idc_jsc and pd_gravity_comp take "explicit", and motor and
/// ideal_pd, already explicit, stay.
[[nodiscard]] std::vector<RobotActuator> ExplicitActuators(std::vector<RobotActuator> actuators);

/// Where each controller SetUpRegistryControllers gives `robot` comes from, by name ("arm",
/// "end_effector"), as TaskEnv::BuiltControllers reports it: "lab: <type>" when the slot's
/// controllers name the part's type, "registry default: <type>" when they name none and the
/// registry's first fitting type is built (an arm's jsc_v3; an end effector's width, joint_pd or
/// basic_jsc_pd), with ", spec <file>" for an end effector's registry spec, or "scene" for the
/// scene entry's own. Empty when `controllers` do not choose (SetUpRegistryControllers refuses
/// them).
[[nodiscard]] std::map<std::string, std::string> RegistryControllerSources(
    RobotRoles const& robot,
    std::unordered_map<std::string, std::string> const& controllers);

/// The prefab changes the controllers of SetUpRegistryControllers need, made before the bot is
/// created: the joint PD clears its joints' friction and sets their armature, so the solver's
/// implicit damping is the spec's alone, and the robot's actuators (from `actuators` as
/// SetUpRegistryControllers chooses them) write their joint overrides. Returns false and sets
/// `error` as SetUpRegistryControllers.
bool EditRegistryPrefab(
    RobotRoles const& robot,
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& armSpecOverrides,
    std::string const& actuators,
    bool botEndEffectorJoints,
    robotics::BotPrefab& prefab,
    std::string& error);

/// The directory controller models are cached in: $SUPERDEX_LAB_CACHE, else the platform's cache
/// directory's superdex_lab (%LOCALAPPDATA% on Windows, ~/Library/Caches on macOS,
/// $XDG_CACHE_HOME or ~/.cache elsewhere), else the temporary directory's superdex_lab.
std::string ControllerModelCache();

/// The file that a slot's `controllerCalibration.authorityArtifact`, `rawPath`, names: relative to
/// `anchorFile`, a file or a folder, else to the folder `fallbackDir`. With "//", it is searched
/// for from each of them upwards.
std::string ResolveAuthorityArtifactPath(
    std::string const& rawPath,
    std::string const& anchorFile,
    std::string const& fallbackDir);

/// The URDF of `nominal` (a bot file's robot, before the env's prefab edits and startup DR), its
/// continuous joints bounded, written once into the controller-model cache (see
/// ControllerModelCache): its path, or empty with `error` set when it cannot be exported or
/// written.
std::string NominalModelPath(robotics::BotPrefab const& nominal, std::string& error);

/// `urdf` with every continuous joint made revolute within one turn either way (the exporter writes
/// a revolute joint without finite limits, such as a passive joint of a closed chain, as
/// continuous, which the V3 controllers' model rejects).
std::string BoundedUrdf(std::string const& urdf);

/// The URDF of `scene` (SaveBotSceneToUrdfString: rooted at the world, a slot's bot's links and
/// joints named "{slot}_real_{name}"), its continuous joints bounded, in the controller-model
/// cache: the shared IK's model (LabConfig::sharedIk). Relative bot paths resolve against
/// `rootPath`. False with `error` set when it cannot be exported or written.
bool SharedIkModel(
    robotics::BotScenePrefab const& scene,
    std::string const& rootPath,
    std::string& path,
    std::string& error);

/// The joint trajectory filter limits JSC_V3 runs on a registry robot's arm with armFilter "spec"
/// (see SetUpRegistryControllers): the arm's "jsc_v3" spec's filter, or with only an "ik_jsc" spec
/// the robot's jointFilter, after `armSpecOverrides`; a lab's ruckig filter on the arm defaults to
/// them. Returns false and sets `error` when the arm has neither or the spec is rejected.
bool ArmJointFilter(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    control::JointTrajectoryFilterConfig& out,
    std::string& error);

/// Differential IK on a registry robot's arm (see ActionFilterConfig "diff_ik").
struct ArmIk {
  /// One task: the robot's TCP frame (RobotRoles::tcp, else the arm's tool link).
  std::unique_ptr<control::IkReferenceGenerator> ik;
  /// The arm's base link in the IK model's root frame.
  pinocchio::SE3 rootFromBase = pinocchio::SE3::Identity();
  /// The IK's model and its TCP frame there.
  std::shared_ptr<control::RobotModel const> model;
  control::FrameId tcpFrame = 0;
};

/// Armature, operational limits, and couplings extracted from one or more composed RobotModels for
/// unified spec synchronization and staleness validation across V3, DiffIK, JointQP, and SharedIK.
struct SharedModelSpecSync {
  Eigen::VectorXd armature;
  control::JointLimits limits;
  std::vector<control::JointCoupling> couplings;
};

[[nodiscard]] SharedModelSpecSync MakeSharedModelSpecSync(control::RobotModel const& model);
[[nodiscard]] bool ValidateSharedModelVelocityEnvelopes(
    std::vector<control::RobotModel const*> const& models,
    std::string& error);
[[nodiscard]] SharedModelSpecSync MakeSharedModelSpecSync(
    std::vector<control::RobotModel const*> const& models);

/// Injects `armature`, `effort_limits`, `velocity_limits`, optionally `position_lower`/
/// `position_upper`, `velocity_envelope`, and optionally DiffIK couplings from `sync` ONLY for
/// keys authored in NEITHER `baseSpecJson` NOR `userPatchJson`. Fails cleanly on non-finite values
/// instead of throwing from picojson.
[[nodiscard]] bool SyncSpecPatchWithSharedModel(
    std::string const& existingPatch,
    std::string const& userPatchJson,
    std::string const& baseSpecJson,
    SharedModelSpecSync const& sync,
    bool includePositionLimits,
    bool includeCouplings,
    std::string& out,
    std::string& error);

/// Resolves a `"solve_rate": "sim"` entry under `jsc.ik` in `specOverrides` to `physicsHz`.
[[nodiscard]] bool ResolveSimSolveRate(
    std::string const& specOverrides,
    int physicsHz,
    std::string& overridesOut,
    std::string& error);

/// Verifies that every model-owned field explicitly present in `spec` agrees with `sync`.
[[nodiscard]] bool ValidateSpecMatchesSharedModel(
    control::ControllerSpec const& spec,
    SharedModelSpecSync const& sync,
    std::string_view consumer,
    std::string& error);

/// One slot's inputs for multi-slot bimanual cross_arm DiffIK (`CreateMultiSlotArmIk`).
struct MultiSlotArmIkSlot {
  std::string prefix;
  RobotRoles const* roles = nullptr;
  RobotFrame tcp;
  std::shared_ptr<control::RobotModel const> model;
};

/// Builds a world-rooted multi-slot `ArmIk` for bimanual `cross_arm` diff_ik from a merged
/// `RobotDescription` and multi-slot composed `CollisionGeometry`.
[[nodiscard]] bool CreateMultiSlotArmIk(
    control::RobotDescription const& mergedDescription,
    std::vector<MultiSlotArmIkSlot> const& slots,
    std::size_t activeSlotIndex,
    std::string const& specOverrides,
    int physicsHz,
    control::CollisionGeometry const& composedCollision,
    bool collisionRowPerLinkPair,
    bool collisionCullByLinkSpheres,
    ArmIk& out,
    std::string& error);

/// The IK of the arm's "ik_jsc" spec (its jsc.ik section) with `specOverrides`, a JSON merge patch
/// (empty for none), on the robot's controller model as SetUpRegistryControllers' JSC_V3 loads it
/// (`prefab`'s URDF when the robot names none), the arm joints controlled. A jsc.ik.solve_rate of
/// "sim" in the patch solves every physics step, at `physicsHz` (0 refuses it). Returns false and
/// sets `error` when the arm has no such spec or the spec, model or IK is rejected.
bool CreateArmIk(
    RobotRoles const& robot,
    robotics::BotPrefab const& prefab,
    std::string const& specOverrides,
    int physicsHz,
    ArmIk& out,
    std::string& error,
    std::shared_ptr<control::RobotModel const> sharedModel = nullptr,
    control::CollisionGeometry const* composedCollision = nullptr,
    bool collisionRowPerLinkPair = true,
    bool collisionCullByLinkSpheres = true);

/// The arm's nominal model for a joint_qp filter (ActionFilterSpec "joint_qp").
struct ArmJointQp {
  /// The arm joints controlled (the robot's other joints locked, see ControllerModel), with the
  /// spec's armature and limits, under the gravity compensation the arm's controller has.
  std::shared_ptr<control::RobotModel const> model;
  /// The spec: its limits, effort_limit_scale and QP margins.
  control::ControllerSpec spec;
  /// The arm's base link in the model's root frame.
  pinocchio::SE3 rootFromBase = pinocchio::SE3::Identity();
};

/// The arm's JSC_V3 model and spec as SetUpRegistryControllers bound them (`binding`); for an arm
/// without a JSC_V3 (a lab-rate idc_jsc arm), its controller model and JSC spec (jsc_v3, else
/// ik_jsc) with `armSpecOverrides`, under full gravity. False with `error` set when the spec does
/// not parse, the model is rejected or lacks the base link, or the JSC_V3 excludes an actuator
/// model.
bool CreateArmJointQp(
    RobotRoles const& robot,
    robotics::BotPrefab const& prefab,
    std::string const& armSpecOverrides,
    ArmJscV3Binding const& binding,
    ArmJointQp& out,
    std::string& error,
    std::shared_ptr<control::RobotModel const> sharedModel = nullptr);

/// Pins `robot`'s arm to its armature set `name` (RobotRoles::armatures), for plant and controller
/// models alike: `prefab`'s arm joints and the arm's registry actuators carry it (a lab's actuators
/// with an armature of their own still write theirs on the joints they drive). A set a lab names
/// (`named`) also goes into every merge patch in `specOverrides` (on the arm's specs, empty for
/// none) as the specs' armature, refusing a patch that sets its own; the arm's default set is its
/// specs' already. Returns false and sets `error` when the arm has no such set.
bool PinArmature(
    RobotRoles& robot,
    std::string const& name,
    bool named,
    robotics::BotPrefab& prefab,
    std::vector<std::string*> const& specOverrides,
    std::string& error);

/// Pins `robot`'s arm joints to its friction set `name` (RobotRoles::frictions): `prefab`'s arm
/// joints carry its dry friction and viscous damping (a lab's actuators with friction of their own
/// still write theirs on the joints they drive). Returns false and sets `error` when the arm has
/// no such set.
bool PinFriction(
    RobotRoles const& robot,
    std::string const& name,
    robotics::BotPrefab& prefab,
    std::string& error);

} // namespace superdex::lab
