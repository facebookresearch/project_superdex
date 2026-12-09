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

#include <superdex_robotics/superdex_robotics.h>

#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

/// A frame fixed to a robot link: the link's frame moved by `offset` and turned by `rotation`.
struct RobotFrame {
  std::string link;
  mochi::Real3 offset{0.0_r, 0.0_r, 0.0_r};
  mochi::Quaternion rotation{};
};

/// Per arm joint, a joint friction set's dry (Coulomb) friction [N m] and viscous damping
/// [N m s/rad].
struct ArmFriction {
  std::vector<double> coulomb;
  std::vector<double> viscous;

  bool operator==(ArmFriction const&) const = default;
};

/// A gripper's closure command: closure 0 puts the actuated joints at `open`, 1 at `closedTarget`
/// (which may lie past `closed`, so that closed fingers press), linearly in between. The joints
/// outside `actuated`, the passive joints of a closed chain, follow the mechanism.
struct WidthCommand {
  std::vector<std::string> actuated;
  std::vector<double> open;
  /// The actuated joints with the jaws closed, within their limits.
  std::vector<double> closed;
  std::vector<double> closedTarget;

  /// The actuated joints' targets for `closure`, clamped to [0, 1].
  [[nodiscard]] std::vector<double> Targets(double closure) const;
  /// The closure whose targets lie nearest `positions` (the actuated joints'), clamped to [0, 1].
  [[nodiscard]] double Closure(std::vector<double> const& positions) const;
};

/// A finger of a hand, from the link it starts at to its tip link.
struct RobotFinger {
  std::string name;
  std::string base;
  std::string tip;
  /// The links whose surfaces are the fingertip's; the tip link alone when empty.
  std::vector<std::string> surfaces;
  /// Named link sets of the finger, which tasks read by name (see RobotRoles::linkGroups).
  std::map<std::string, std::vector<std::string>> linkGroups;
};

/// A coupling a hand's hardware needs between two of its joint targets: `joint`'s target stays at
/// or above `slope` times `reference`'s target plus `offset` (rad).
struct JointTargetFloor {
  std::string joint;
  std::string reference;
  double slope = 0.0;
  double offset = 0.0;

  bool operator==(JointTargetFloor const&) const = default;
};

/// A robot of the robots registry (see LoadRobotRegistry), its arm, end effector and robot entries
/// resolved: the roles of its bot's links and joints that tasks and controllers read.
struct RobotRoles {
  std::string name;
  std::string side;
  /// The arm's name; empty for an end effector alone (a hand on a fixed mount).
  std::string arm;
  /// The end effector's name; empty for a bare arm.
  std::string endEffector;
  /// "gripper", "hand", or empty for a bare arm.
  std::string endEffectorKind;

  /// The arm joints, base to tool; the links the arm stands on and carries its end effector at.
  /// Without an arm, no joints or tool link, and the base link is the end effector's mount link.
  std::vector<std::string> armJoints;
  std::string baseLink;
  std::string toolLink;
  /// The arm links whose contact with the scene a task may treat as a collision.
  std::vector<std::string> collisionLinks;

  /// The end effector's root link, attached to the arm.
  std::string mountLink;
  /// The tool center point: the robot's own, else its end effector's, else (a bare arm) the arm's
  /// tool link.
  std::optional<RobotFrame> tcp;
  /// A gripper's closure command; none for a hand or a bare arm.
  std::optional<WidthCommand> width;
  /// A hand's joints, in command order; empty otherwise.
  std::vector<std::string> handJoints;
  /// A hand's joint target couplings, in order; a joint slice applies them with
  /// ActionSpec::targetConstraints.
  std::vector<JointTargetFloor> targetConstraints;
  std::vector<std::string> graspSurfaces;
  std::vector<RobotFinger> fingers;
  std::string palmLink;
  /// Named link sets of the end effector (e.g. a hand's palm-side or colliding links), which tasks
  /// read by name; the registry gives them meaning only through the tasks that read them.
  std::map<std::string, std::vector<std::string>> linkGroups;

  /// Controller specs by controller type (e.g. "jsc_v3", "ik_jsc", "width"), absolute paths: the
  /// arm's (its side's first) and the end effector's. The end effector's may add further specs of a
  /// type under "<type>:<name>" (e.g. "basic_jsc_pd:real_driver_pd"), which only a lab's choice
  /// builds.
  std::map<std::string, std::string> armControllers;
  std::map<std::string, std::string> endEffectorControllers;
  /// JSC_V3's joint trajectory filter limits (velocity, acceleration, jerk) when the arm has no
  /// JSC_V3 spec and its IK-JSC spec stands in; empty otherwise.
  std::vector<double> jointFilter;
  /// The arm's (its side's, else the arm's) and the end effector's actuators: JSON lists (see
  /// ParseActuators), empty for none. SetUpRegistryControllers runs those that fit each part's
  /// controller: an end effector's position, pd, ideal_pd or idc_jsc rows apply only when the
  /// slot's controllers give it "end_effector": "actuator"; under its default controller (width,
  /// joint_pd or basic_jsc_pd, a LAB_JOINT_PD from its registry spec) they are unused, which the
  /// setup log warns of. TaskEnv::BuiltControllers lists what each slot runs.
  std::string armActuators;
  std::string endEffectorActuators;
  /// The arm's named rotor inertia sets, one value per arm joint (e.g. its stock values and a
  /// system identification's, which labs pin by name, TaskEnvRobot::armature), and the set its
  /// plant and controller models take unless a lab names another; empty for the bot's and specs'
  /// own.
  std::map<std::string, std::vector<double>> armatures;
  std::string armature;
  /// The same for the arm joints' friction (e.g. its stock values and a system identification's):
  /// named sets, and the one the arm takes unless a lab names another (see PinArmature).
  std::map<std::string, ArmFriction> frictions;
  std::string friction;
  /// The bot or URDF the model-based controllers load, absolute; empty for the simulated bot.
  std::string controllerModel;
  /// Whether the station's firmware gravity compensation also covers the end effector.
  bool firmwareCompensatesEndEffector = false;
  /// The bot files that simulate this robot, absolute and normalized.
  std::vector<std::string> bots;

  /// The end effector's commanded joints: a gripper's actuated joints or a hand's joints.
  [[nodiscard]] std::vector<std::string> const& EndEffectorJoints() const;
  /// What a task may require of the robot: "tcp" always (see tcp), "fingers", "grasp_surfaces" and
  /// "closure" from its end effector, and "collision_links" from its arm.
  [[nodiscard]] std::set<std::string> Capabilities() const;
};

/// The link groups declared by a registry end effector, independent of the robots that use it.
struct EndEffectorLinkGroups {
  std::map<std::string, std::vector<std::string>> linkGroups;
  std::vector<RobotFinger> fingers;
};

/// The robots of a .superdex_robots file (see LoadRobotRegistry).
struct RobotRegistry {
  std::vector<RobotRoles> robots;
  /// The file this was loaded from, which errors name.
  std::string source;
  /// Link groups of each named entry in "endEffectors".
  std::map<std::string, EndEffectorLinkGroups> endEffectorLinkGroups;

  /// The robot named `name`, or null.
  [[nodiscard]] RobotRoles const* Find(std::string_view name) const;
  /// The robots that list bot file `bot` (any path to it) among their bots.
  [[nodiscard]] std::vector<RobotRoles const*> ForBot(std::string const& bot) const;
};

/// Loads a .superdex_robots file: a registry of robots and their roles as data, a JSON object with
/// - "assetsRoot": the directory the file's asset paths are relative to, relative to the file;
/// - "arms": each {"name", "sides": {side: {"bot", "joints", "baseLink", "toolLink",
///   "collisionLinks", "controllers", "actuators"}}, "controllers", "jointFilter",
///   "velocityLimits", "actuators", "armatures", "armature", "frictions", "friction"}, a side's
///   controllers and actuators overriding the arm's, "armatures" named rotor inertia sets {name:
///   [one per arm joint]} and "armature" the one the arm takes by default, "frictions" and
///   "friction" the same for joint friction ({name: {"coulomb": [...], "viscous": [...]}}; see
///   PinArmature);
/// - "endEffectors": each {"name", "kind" ("gripper" or "hand"), "bots": {side: bot},
///   "mountLink", "tcp": {"link", "offset", "rotation"}, "width": {"actuated", "open", "closed",
///   "closedTarget"} (grippers) or "joints" (hands), "graspSurfaces", "fingers": {name: {"base",
///   "tip", "surfaces", "linkGroups"}}, "palmLink", "linkGroups", "controllers", "actuators",
///   "targetConstraints": [{"joint", "reference", "slope", "offset"}, ...] (see
///   JointTargetFloor; each names two of a hand's joints)}, where "linkGroups" are
///   {name: [link, ...]};
/// - "robots": each {"name", "arm", "side", "endEffector", "bots", "tcp", "controllerModel",
///   "firmwareCompensatesEndEffector"}, naming an arm, an end effector, or both.
/// Keys are strict: an unknown key, a value of the wrong type, a robot naming an unknown arm, side
/// or end effector, or a width command whose lists differ in length fails. Returns false and sets
/// `error`, naming the file, on failure.
bool LoadRobotRegistry(std::string const& path, RobotRegistry& registry, std::string& error);

/// The robot whose roles a bot scene entry simulating `bot` takes: the registry robot listing
/// that bot file, which must be the robot named `name` when `name` is not empty (a task may name
/// the robot, and must then agree). Returns null and sets `error` when no robot or more than one
/// fits, or the named robot is unknown or does not fit.
[[nodiscard]] RobotRoles const* InferRobot(
    RobotRegistry const& registry,
    std::string const& bot,
    std::string const& name,
    std::string& error);

/// Checks `robot`'s roles against `prefab`, the bot that simulates it: every link the roles name
/// exists; finger tips lie below their bases; the collision links lie on the arm's chain from the
/// base link to the tool link; the arm and end effector joints exist, have DOFs and are disjoint,
/// and every other joint with DOFs (the root joint aside) belongs to a gripper's closed chain; a
/// gripper's open and closed positions lie within its actuated joints' limits. Returns false and
/// sets `error`, naming the robot and the first violation, on failure.
bool CheckRobotRoles(
    RobotRoles const& robot,
    robotics::BotPrefab const& prefab,
    std::string& error);

/// The capabilities of `required` that `robot` lacks, in `required`'s order.
[[nodiscard]] std::vector<std::string> MissingCapabilities(
    RobotRoles const& robot,
    std::vector<std::string> const& required);

} // namespace superdex::lab
