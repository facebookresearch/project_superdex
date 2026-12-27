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

#include <superdex_robotics/core/context.h>
#include <superdex_robotics/scene/bot_scene.h>

#include <mochi_core/utils/error.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

struct ActuatorLimits;
class LabJointActuators;
class LabJointPd;
class LabSharedIkArm;
class TargetSource;

} // namespace superdex::lab

namespace superdex::control {

class RobotModel;

} // namespace superdex::control

namespace superdex::robotics {

class ControllerOscV3;

}

namespace superdex::lab {

// The kinds of input the lab drives (RobotControllers::Controller::kind).
/// One position per driven DOF, ascending (rad or m).
inline constexpr std::string_view kJointPositions = "JointPositions";
/// The tool frame in the articulation root frame: x, y, z (m), then the rotation's x, y, z, w.
inline constexpr std::string_view kPose = "Pose";
/// One value from 0 (open) to 1 (closed): a LAB_JOINT_PD's closure.
inline constexpr std::string_view kClosure = "Closure";
/// The driven DOFs' positions, then their velocities and accelerations, each ascending, and for a
/// LAB_JOINT_ACTUATORS also their efforts: its reference input (see
/// LabJointActuators::IsReference), or a setpoint-mode JSC_V3's (init arg floatInput "reference").
/// Its positions are a joint-position input's.
inline constexpr std::string_view kJointReference = "JointReference";

/// Binds a robot's superdex_robotics controllers and steps them: the part of control that robotics
/// leaves to its users. Holds no control law and knows no robot.
///
/// Every controller of the robot's bot entry takes float inputs (ControllerBase::GetInputSize) of a
/// kind the lab drives, and every DOF of the robot is driven by at most one controller (see
/// ControllerBase::GetControlledDofs). Each physics step, every controller computes its efforts
/// toward its held input, and the robot gets their sum: each controller outputs zero off its own
/// DOFs, so a DOF no controller drives is passive.
class RobotControllers {
 public:
  /// One bound controller.
  struct Controller {
    /// Its scene entry name and registered type.
    std::string name{};
    std::string type{};
    robotics::ControllerBase* controller = nullptr;
    /// The DOFs it drives, ascending.
    std::vector<int> dofs{};
    /// Its input's kind (kJointPositions, kPose, kClosure or kJointReference) and width.
    std::string kind{};
    int width = 0;
    /// Its input at each episode's start: the scene's initial pose of its DOFs (with zero rates and
    /// efforts for a reference input), or closure 0; empty for a pose input, which starts at the
    /// live tool pose.
    std::vector<mochi::real> initialInput{};
  };

  /// Binds every controller of `bot` in `bots` (`prefab` gives the bot's initial pose) and logs the
  /// passive joints, which no controller drives. Returns null and sets `error` when the bot is
  /// missing, has no articulated actor or no controller, or a controller takes no float input of a
  /// kind the lab drives, or the lab cannot tell which DOFs it drives, or two controllers drive one
  /// DOF.
  [[nodiscard]] static std::unique_ptr<RobotControllers> Bind(
      robotics::BotScene& bots,
      robotics::RoboticsContext& robotics,
      robotics::BotScenePrefab const& prefab,
      std::string const& bot,
      std::string& error);
  ~RobotControllers();
  RobotControllers(RobotControllers const&) = delete;
  RobotControllers& operator=(RobotControllers const&) = delete;
  RobotControllers(RobotControllers&&) = delete;
  RobotControllers& operator=(RobotControllers&&) = delete;

  /// Resets every controller's internal state.
  void Reset();
  /// After Reset and before any step: each JSC_V3 takes up the scene's gravity if a reset event
  /// changed it since Reset (e.g. palm_tilt), resetting again, and the idc_jsc and
  /// pd_gravity_comp actuators read it again.
  void RefreshGravity();
  /// Computes every controller's efforts toward its input (`inputs[c]` for controller c, as wide as
  /// the controller's input) over `physicsDt` and applies their sum for the next physics step. A
  /// pose input's rotation is normalized for the controller; `inputs` stay as given.
  void
  Step(mochi::Span<std::vector<mochi::real> const> inputs, double physicsDt, mochi::Error& error);
  /// Controller `c`'s current input: the one that holds the robot where it is; a pose input keeps
  /// w >= 0.
  void CurrentInput(int c, std::vector<mochi::real>& input, mochi::Error& error) const;

  /// Writes the positions that controller `c`'s input `input`, of any kind but kPose, asks of its
  /// DOFs into `pose`, one value per robot DOF. A LAB_JOINT_PD's DOFs without stiffness (the
  /// passive joints of a gripper's linkage) stay. A TargetSource writes its own, or with `plan` its
  /// plan's, and the motion it returns is returned; else the identity.
  [[nodiscard]] mochi::TransformRT WriteTargets(
      int c,
      mochi::Span<mochi::real const> input,
      mochi::Span<mochi::real> pose,
      bool plan) const;
  /// Controller `c` as a TargetSource, or null.
  [[nodiscard]] TargetSource const* SourceOf(int c) const;

  [[nodiscard]] mochi::Actor* Robot() const;
  /// The articulation's root link, by name: the frame of pose inputs.
  [[nodiscard]] std::string const& RootLink() const;
  /// The bound controllers, in the bot entry's order.
  [[nodiscard]] std::vector<Controller> const& Controllers() const;
  /// The index of the controller named `name`, or -1.
  [[nodiscard]] int Find(std::string_view name) const;
  /// Controller `c`'s gains as built, one entry per joint it drives (its first DOF's): a
  /// LAB_JOINT_PD's stiffness, damping and effort limit (< 0: none). Empty for other types.
  struct Gains {
    std::vector<std::string> joints;
    std::vector<double> stiffness;
    std::vector<double> damping;
    std::vector<double> effortLimit;
  };
  [[nodiscard]] Gains GainsOf(int c) const;
  /// Controller `c`'s params as JSON text: a LAB_JOINT_ACTUATORS' actuators (see
  /// LabJointActuators::GetParamsJson); empty for other types.
  [[nodiscard]] std::string ParamsJsonOf(int c) const;
  /// Controller `c`'s net effort on every DOF at the last Step: a LAB_JOINT_PD's or
  /// LAB_JOINT_ACTUATORS' (see their NetEfforts), else its output; zero before the first Step and
  /// after Reset.
  [[nodiscard]] mochi::Span<mochi::real const> NetEfforts(int c) const;
  /// The offsets per robot DOF that controller `c` reads its joints with: a LAB_JOINT_PD's,
  /// LAB_JOINT_ACTUATORS', LAB_SHARED_IK_ARM's, JSC_V3's or OSC_V3's (see their MeasurementOffsets,
  /// robotics::ControllerOscV3::GetMeasurementOffsets); empty for others.
  [[nodiscard]] mochi::Span<mochi::real const> MeasurementOffsets(int c) const;
  /// The offset DOF `dof` is read with: that of the controller driving it, 0 if none reads offsets.
  [[nodiscard]] mochi::real MeasurementOffset(int dof) const;
  /// The effort limit of DOF `dof`'s actuator in a LAB_JOINT_ACTUATORS as it stands (see
  /// LabJointActuators::EffortLimit), or robotics::kEffortUnbounded without one.
  [[nodiscard]] mochi::real EffortLimit(int dof) const;
  /// The effort DOF `dof`'s controller clips at: its actuator's limit as it stands (EffortLimit),
  /// or a JSC_V3's or OSC_V3's spec effort limit times its effort_limit_scale; negative for none.
  [[nodiscard]] mochi::real EffortClip(int dof) const;
  /// The rated effort limit of DOF `dof`: its actuator's effortLimit before its effortScale, or a
  /// JSC_V3's or OSC_V3's spec effort limit; negative for none.
  [[nodiscard]] mochi::real EffortRating(int dof) const;
  /// For controller `c` of pose input, its current tool pose's distance from `target`, a pose input
  /// (CurrentInput is the pose that holds it): [position (m), rotation angle (rad)].
  [[nodiscard]] std::array<double, 2> PoseTrackingError(
      int c,
      mochi::Span<mochi::real const> target) const;
  /// Whether controller `c`, a JSC_V3, OSC_V3 or LAB_SHARED_IK_ARM, failed an update since the last
  /// Reset (see robotics::ControllerOscV3::DidLastUpdateFail); false for other controllers.
  [[nodiscard]] bool Faulted(int c) const;
  /// Controller `c`'s first failed update since the last Reset, a JSC_V3's or OSC_V3's: its
  /// superdex::control::Status and its IK's, as integers
  /// (robotics::ControllerOscV3::GetLastStatus, a JSC_V3's ControllerJscV3::GetLastIkStatus); zeros
  /// before one, and for other controllers.
  [[nodiscard]] std::array<int, 2> FaultStatus(int c) const;
  /// Whether controller `c` can fail an update, so that Faulted can turn true: a JSC_V3, OSC_V3 or
  /// LAB_SHARED_IK_ARM, whether the registry setup, the bot scene or the shared IK made it.
  [[nodiscard]] bool CanFault(int c) const;
  /// From the next Step on, clips controller `c`'s efforts on its DOFs to [-limits[i], limits[i]]
  /// (one limit per DOF it drives, in Controller::dofs order) as it computes them, before the sum
  /// and its NetEfforts; empty `limits` clip nothing.
  void ClipEfforts(int c, std::vector<mochi::real> limits);
  /// The robot's actuators as the setup resolved them (see ActuatorLimits), which TrackLimits
  /// finds by name.
  void SetActuatorLimits(std::vector<ActuatorLimits> actuators);
  /// Retains an immutable shared RobotModel injected into any JSC_V3/OSC_V3 controller on this
  /// robot so Reset and RefreshGravity re-apply SetParamsWithModel instead of reloading a URDF.
  void SetSharedModel(std::shared_ptr<superdex::control::RobotModel const> model);
  /// Sets the nominal world-from-root placement (`parentFromBot`) for composed slots so V3
  /// controllers, driver gravity, and the firmware-gravity compensation term rotate world gravity
  /// using the nominal mount orientation rather than live mount DR (a real robot does not know its
  /// mount error; plant gravity stays at the live mount).
  void SetNominalWorldFromRoot(std::optional<mochi::TransformRT> nominalWorldFromRoot);
  /// The robot driver's gravity (SlotBot::driver) on the joints `joints` of the URDF `modelPath`:
  /// each physics step, after every controller and actuator, each joint's force u becomes g + u
  /// clamped to [-totalLimit - g, totalLimit - g], g the model's
  /// gravity torque at the measured joints on the scene's gravity, as the Tianji driver adds the
  /// firmware's gravity (safety.cpp evaluateJoint; its soft walls are not modeled). totalLimit is
  /// empty for none, or one per joint. The drives must then command no gravity. False with `error`
  /// set on a bad model, joint or limit.
  bool SetDriver(
      std::string const& modelPath,
      std::vector<std::string> const& joints,
      std::vector<mochi::real> totalLimit,
      std::string& error);
  /// Same as SetDriver(modelPath, ...), using a pre-built immutable shared RobotModel directly
  /// (for composed slots; never reads a URDF).
  bool SetDriver(
      std::shared_ptr<superdex::control::RobotModel const> const& model,
      std::vector<std::string> const& joints,
      std::vector<mochi::real> totalLimit,
      std::string& error);
  /// For a gravity-compensated robot, whose links carry no gravity as its firmware compensates it
  /// (SlotBot::gravityCompensated): the firmware compensates at the encoders' reading under its
  /// nominal mount, while the physical arm feels true gravity at its live mount. With `modelPath`'s
  /// nominal model of `joints` (the arm's), each Step whose joints have any nonzero measurement
  /// offset or live-vs-nominal mount rotation difference adds g_nom(reading) - g_live(true), the
  /// firmware's compensation residual (using the controller's nominal inertials, not the plant's);
  /// when all offsets are zero and nominal == live it adds nothing. False with `error` set on a bad
  /// model or joint.
  bool SetFirmwareGravity(
      std::string const& modelPath,
      std::vector<std::string> const& joints,
      std::string& error);
  /// Same as SetFirmwareGravity(modelPath, ...), using a pre-built immutable shared RobotModel
  /// directly (for composed slots; never reads a URDF).
  bool SetFirmwareGravity(
      std::shared_ptr<superdex::control::RobotModel const> const& model,
      std::vector<std::string> const& joints,
      std::string& error);
  /// Under a driver, the gravity torque it added at the last physics step, per joint; else empty.
  [[nodiscard]] mochi::Span<float const> DriverGravity() const;
  /// Under a driver, since ClearLimits: per joint the worst |g + u| / totalLimit before the clamp
  /// (above 1 where the driver's bound clamps the command; 0 without a totalLimit), then 1 if |g|
  /// alone exceeded a joint's totalLimit (the driver's InsufficientTorqueCapacity fault), else 0.
  /// Empty without a driver.
  [[nodiscard]] mochi::Span<float const> DriverLoad() const;
  /// The joints of the robot's pose-input arm (kPose controllers, e.g. an OSC arm), by name; empty
  /// without one.
  [[nodiscard]] std::vector<std::string> PoseArmJoints() const;
  /// Starts tracking the limits of the actuator named `name` over each control step's physics steps
  /// (see ClearLimits and UpdateLimits). Returns its index for Violation and Margins, the same for
  /// the same name, or -1 for any other name.
  int TrackLimits(std::string_view name);
  /// As TrackLimits, for the QP of the JSC_V3 or OSC_V3 named `name`; -1 for any other name.
  int TrackQpLimits(std::string_view name);
  /// Restarts the tracked limits from the robot's positions and velocities now: at a reset, and
  /// before each control step's physics steps.
  void ClearLimits(mochi::Error& error);
  /// Takes the coming physics step into the tracked limits: the positions and velocities at its
  /// start, and the efforts and controller flags of the Step before it.
  void UpdateLimits(mochi::Error& error);
  /// Tracked actuator `t`'s worst constraint violation since ClearLimits: how far a joint's
  /// previewed position q + T q̇ went past its DOF limits less the margin (rad), how far its speed
  /// went past its velocity limit less the margin (rad/s), 1 if a joint's net effort reached its
  /// effort limit (a clip never lets it pass), and 1 if the JSC_V3 whose efforts it takes failed an
  /// update. A tracked QP's: 1 for each of its position, velocity and effort limits that was
  /// active, and 1 if an update failed.
  [[nodiscard]] mochi::Span<float const> Violation(int t) const;
  /// An actuator's worst raw values per joint since ClearLimits, all joints' of each kind in turn:
  /// the previewed position's signed distance past its DOF limits less the margin (negative
  /// inside), the speed over the velocity limit less the margin (0 without one), and the net
  /// effort over the effort limit (0 unbounded). Empty for a tracked QP.
  [[nodiscard]] mochi::Span<float const> Margins(int t) const;

 private:
  RobotControllers() = default;

  /* Clips controller `c`'s output to its ClipEfforts limits, if any. */
  void ClipOutput(std::size_t c, std::vector<mochi::real>& output) const;

  /// A part whose limits TrackLimits tracks: an actuator, or a JSC_V3's QP (no DOFs).
  struct LimitTrack {
    std::string name;
    /// The JSC_V3 whose QP is tracked, or whose efforts the actuator (a motor) takes; -1 for none.
    int controller = -1;
    std::vector<int> dofs;
    /// Per joint: the motor's effort limit (negative for none); empty for an actuator part's,
    /// whose live limit EffortLimit reads.
    std::vector<mochi::real> motorEffortLimit;
    /// Per joint; a velocity bound of 0 for none.
    std::vector<mochi::real> positionMargin;
    std::vector<mochi::real> velocityBound;
    mochi::real preview = 0;
    std::array<float, 4> violation{};
    std::vector<float> margins;
  };

  /// Takes the robot's positions and velocities now into the tracked limits, and with `efforts`
  /// the last Step's net efforts and controller flags.
  void TakeLimits(bool efforts, mochi::Error& error);
  /// The net effort on DOF `d` at the last Step: its LAB_JOINT_ACTUATORS', or controller `c`'s
  /// output.
  [[nodiscard]] mochi::real NetEffortOn(int d, int c) const;

  mochi::Actor* _robot = nullptr;
  std::string _rootLink;
  std::vector<Controller> _controllers;
  /// Each controller as a LAB_JOINT_PD, or null.
  std::vector<LabJointPd const*> _jointPds;
  /// Each controller as a LAB_JOINT_ACTUATORS, or null.
  std::vector<LabJointActuators const*> _jointActuators;
  /// Each controller as a JSC_V3 or OSC_V3, or null, and whether it failed since the last Reset.
  std::vector<robotics::ControllerOscV3*> _v3s;
  /// Optional immutable shared RobotModel per controller (set on composed slots).
  std::vector<std::shared_ptr<superdex::control::RobotModel const>> _sharedModels;
  /// Optional nominal world-from-root placement (composed slots) for nominal controller gravity.
  std::optional<mochi::TransformRT> _nominalWorldFromRoot;
  /// World-frame gravity vector passed to V3 controllers so R_live^T * v == R_nom^T * g_scene.
  [[nodiscard]] mochi::Real3 EffectiveV3WorldGravity() const;
  /// Scene gravity expressed in the controller root frame (nominal orientation when set).
  [[nodiscard]] mochi::Real3 ControllerRootGravity() const;
  /// Each controller as a LAB_SHARED_IK_ARM, or null.
  std::vector<LabSharedIkArm const*> _sharedArms;
  std::vector<bool> _failed;
  /// Each controller's FaultStatus.
  std::vector<std::array<int, 2>> _faultStatus;
  /// Each controller's effort limits on its DOFs (see ClipEfforts), empty for none.
  // Fills _specClip, _specRating and _actuatorRating from the bound controllers.
  void ReadEffortLimits(int numDofs);
  std::vector<std::vector<mochi::real>> _clips;
  // Per robot DOF, negative for none: a JSC_V3's or OSC_V3's spec effort limit times its
  // effort_limit_scale and the limit itself, and an actuator's effortLimit before its effortScale.
  std::vector<mochi::real> _specClip;
  std::vector<mochi::real> _specRating;
  std::vector<mochi::real> _actuatorRating;
  /// Each controller's last output, and its net efforts (see NetEfforts).
  std::vector<std::vector<mochi::real>> _outputs;
  std::vector<mochi::Span<mochi::real const>> _efforts;
  std::vector<mochi::real> _zeros;
  /// A pose input with its rotation normalized, for the controller.
  std::vector<mochi::real> _pose;
  std::vector<int> _dofIndices;
  std::vector<mochi::experimental::ControlType> _controlTypes;
  std::vector<mochi::real> _forces;
  std::vector<ActuatorLimits> _actuatorLimits;
  std::vector<LimitTrack> _limits;
  std::vector<mochi::real> _limitPose;
  std::vector<mochi::real> _velocities;
  std::vector<mochi::Real2> _dofLimits;
  /// Each DOF's joint name.
  std::vector<std::string> _jointOfDof;
  struct Driver;
  std::shared_ptr<Driver> _driver;
  std::shared_ptr<Driver> _firmware;
  /* The gravity model of `joints` from `modelPath` (one with no passive joints), named `who` in
     `error`; null on failure. */
  [[nodiscard]] std::shared_ptr<Driver> GravityModel(
      std::string const& modelPath,
      std::vector<std::string> const& joints,
      std::string const& who,
      std::string& error) const;
  [[nodiscard]] std::shared_ptr<Driver> GravityModelFromShared(
      std::shared_ptr<superdex::control::RobotModel const> const& model,
      std::vector<std::string> const& joints,
      std::string const& who,
      std::string& error) const;
  /* Adds the driver's gravity to the step's forces (see SetDriver). */
  void ApplyDriver(mochi::Error& error);
  /* Adds the firmware's gravity compensation residual g_nom(q_read) - g_live(q_true) under encoder
     measurement offsets and/or live-vs-nominal mount orientation differences, evaluated with the
     controller's nominal inertials rather than the plant's (see SetFirmwareGravity). */
  void ApplyFirmwareGravity(mochi::Error& error);
};

/// Adds to `torques`, one per DOF of a link's articulated actor, the generalized forces of the
/// world-frame force `force` [N] at world point `point` on the link: J^T [force; (point - com) x
/// force], where `jacobian` is the link's Jacobian (Actor::GetArticulatedJacobian: rows of its
/// center of mass's translation, then of its rotation, in world axes; a column per DOF) and `com`
/// its center of mass.
void AddPointForceTorques(
    mochi::Span<mochi::real const> jacobian,
    mochi::Real3 const& com,
    mochi::Real3 const& point,
    mochi::Real3 const& force,
    mochi::Span<mochi::real> torques);

} // namespace superdex::lab
