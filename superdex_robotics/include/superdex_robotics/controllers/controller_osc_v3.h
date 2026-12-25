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

#include <superdex_physics.h>
#include <superdex_robotics/controllers/controller_base.h>
#include <superdex_robotics/controllers/joint_measurement_offsets.h>
#include <superdex_robotics/controllers/joint_space_ik_controller.h>

#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/dynamic_string.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/transform_rt.h>

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {
struct ControllerSpec;
class JointSpaceController;
class RobotModel;
} // namespace superdex::control

namespace superdex::robotics {

/* @brief Parameters for ControllerOscV3 and ControllerJscV3, the Mochi adapters of the shared
 * superdex::control controllers.
 *
 * The controller's behavior (rotor inertia, limits, gains, filter limits, weights, margins, IK, and
 * solver settings) comes from specPath, the same superdex::control spec the robot loads. These
 * fields only bind it to the simulation: the model, gravity ownership, the task frame, the fault
 * policy, and the control step. */
struct ControllerOscV3Params {
  /* URDF whose joints and root match the actor. Relative paths resolve against the params file. */
  DynamicString modelPath;
  /* superdex::control controller spec (JSON) shared with the robot. Relative paths resolve against
   * the params file. */
  DynamicString specPath;
  /* Optional JSON merge patch applied to the spec, e.g. randomized gains; empty applies none. */
  DynamicString specOverrides;
  /* Which gravity the controller commands: "full", "none", or "exclude_actuator_model". */
  DynamicString gravityCompensation = DynamicString("full");
  /* Model the actuator compensates internally (e.g. the bare arm); it adds its gravity after the
   * command, so the effort limits bound both. Required for exclude_actuator_model. */
  DynamicString actuatorModelPath;
  /* Optional payload lumped into the actuator model (the values given to libfranka set_load). */
  DynamicString loadFrame;
  real loadMass = 0_r;
  Real3 loadCenterOfMass = {0_r, 0_r, 0_r};
  /* Load inertia about its CoM in loadFrame axes: [ixx, iyy, izz, ixy, ixz, iyz]. */
  DynamicArray<real> loadInertia = {};
  /* Add the actuator model's gravity to the applied effort, reproducing an actuator that
   * compensates its own model internally (e.g. the Franka). Requires actuatorModelPath. */
  bool emulateActuatorGravity = false;

  /* Gravity acceleration in the simulation world frame. */
  Real3 worldGravity = {0_r, 0_r, -9.81_r};
  /* Pose of the controlled task frame in the EE link frame. */
  TransformRT EELinkFromEE = TransformRT::Identity();
  /* Control step; SetControlDt replaces it when the simulator steps at another rate. */
  real controlDt = 0.001_r;
  /* "return_error" (end the episode), "hold_position" or "brake" (see control::FaultPolicy). */
  DynamicString faultPolicy = DynamicString("return_error");

  /* Empty or "urdf" uses modelPath. "scene_bot" lowers the composed BotPrefab attached to
   * this adapter; it requires an empty modelPath. */
  DynamicString modelSource;

  static MOCHI_API ControllerOscV3Params
  LoadFromFile(std::string_view path, superdex::Error& error);
  MOCHI_API void SaveToFile(std::string_view path, superdex::Error& error) const;

  MOCHI_STRUCT_BEGIN(superdex::robotics::ControllerOscV3Params)
  MOCHI_FIELD(modelPath)
  MOCHI_FIELD(specPath)
  MOCHI_FIELD(specOverrides)
  MOCHI_FIELD(gravityCompensation)
  MOCHI_FIELD(actuatorModelPath)
  MOCHI_FIELD(loadFrame)
  MOCHI_FIELD(loadMass) MOCHI_ATTRIBUTE(Units("kg"));
  MOCHI_FIELD(loadCenterOfMass) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(loadInertia) MOCHI_ATTRIBUTE(Units("kg*m^2"));
  MOCHI_FIELD(emulateActuatorGravity)
  MOCHI_FIELD(worldGravity) MOCHI_ATTRIBUTE(Units("m/s^2"));
  MOCHI_FIELD(EELinkFromEE)
  MOCHI_FIELD(controlDt) MOCHI_ATTRIBUTE(Units("s"));
  MOCHI_FIELD(faultPolicy)
  MOCHI_FIELD(modelSource)
  MOCHI_STRUCT_END()
};

/* @brief Measured state consumed by ControllerOscV3. */
struct ControllerOscV3Obsv {
  DynamicArray<real> dofPositions;
  DynamicArray<real> dofVelocities;
  TransformRT worldFromRoot = TransformRT::Identity();
};

/* @brief The goal: a task-frame pose for pose-driven specs (osc_qp, or jsc with ik); joint
 * positions for a jsc spec without ik.
 *
 * A changed pose or joint goal replans from the current reference (the spec's filter). With a jsc
 * spec in setpoint mode, joint positions with velocities are a streamed reference instead: every
 * call tracks them as given, which is how a policy commands q_r = q_ref + delta with
 * dq_r = dq_ref; positions alone hold a setpoint. Joint fields are in GetControlledDofs order. */
struct ControllerOscV3Target {
  /* Goal pose of the task frame in the articulation-root frame. */
  TransformRT rootFromTargetEE = TransformRT::Identity();
  /* [rad or m] */
  DynamicArray<real> jointPositions;
  /* Setpoint mode only: reference velocities; empty holds jointPositions [rad/s or m/s]. */
  DynamicArray<real> jointVelocities;
  /* Setpoint mode only, with jointVelocities: reference accelerations; empty is zero. The spec's
   * acceleration_feed_forward decides whether the law uses them [rad/s^2 or m/s^2]. */
  DynamicArray<real> jointAccelerations;
};

/* @brief The pose trajectory filter's state at the last update, in the articulation-root frame (for
 * a mounted arm its base, the frame of the robot host's target poses and plans): the reference it
 * sampled, its twist and acceleration (world-aligned at the task frame), and the goal it plans
 * toward. With a jsc spec and ik this is the filter's output, which the IK then follows.
 */
struct ControllerOscV3FilterReference {
  TransformRT pose = TransformRT::Identity();
  /* [m/s] */
  Real3 linearVelocity = {0_r, 0_r, 0_r};
  /* [rad/s] */
  Real3 angularVelocity = {0_r, 0_r, 0_r};
  /* [m/s^2] */
  Real3 linearAcceleration = {0_r, 0_r, 0_r};
  /* [rad/s^2] */
  Real3 angularAcceleration = {0_r, 0_r, 0_r};
  TransformRT goal = TransformRT::Identity();
  /* False before the first update after a reset, and for specs without a pose filter. */
  bool valid = false;
};

struct ControllerOscV3InitArgs {
  DynamicString baseLinkName;
  DynamicString eeLinkName;
  /* The float input of a jsc spec without ik (see ControllerOscV3::GetInputKind): empty or
   * "joint_positions" for the controlled DOFs' positions; "reference" for a setpoint-mode spec's
   * streamed reference. */
  DynamicString floatInput;

  MOCHI_STRUCT_BEGIN(superdex::robotics::ControllerOscV3InitArgs)
  MOCHI_FIELD(baseLinkName)
  MOCHI_FIELD(eeLinkName)
  MOCHI_FIELD(floatInput)
  MOCHI_STRUCT_END()
};

/* @brief Mochi adapter for the shared constrained operational-space controller (an osc_qp spec).
 *
 * The chain from the base link to the EE link is controlled; every other articulated DOF (e.g. the
 * hand) is passive, so its mass and motion enter the dynamics. All control math lives in
 * superdex::control; this class maps Mochi state and efforts, sets gravity from the actor's root
 * pose, and advances the controller clock by controlDt per ComputeOutput. ControllerJscV3 shares
 * this binding for jsc specs. */
// NOLINTNEXTLINE(cppcoreguidelines-virtual-class-destructor)
class MOCHI_API ControllerOscV3 : public ControllerBase, public JointMeasurementOffsets {
 public:
  static constexpr std::string_view TypeName() {
    return "OSC_V3";
  }

  [[nodiscard]] std::string_view GetTypeName() const override {
    return TypeName();
  }

  using Params = ControllerOscV3Params;
  using Obsv = ControllerOscV3Obsv;
  using Target = ControllerOscV3Target;

  ControllerOscV3(BotPrefab const* prefab, Actor* robot, superdex::Error& error);
  ~ControllerOscV3() override;

  void
  Initialize(std::string_view baseLinkName, std::string_view eeLinkName, superdex::Error& error);

  [[nodiscard]] Params GetParams() const;
  /* @brief Configure the controller from params. When a shared RobotModel was previously supplied
   * via @ref SetParamsWithModel, reuses that retained model via @ref SetParamsWithModel instead of
   * rebuilding from params.modelPath. */
  void SetParams(Params const& params, superdex::Error& error);
  /* @brief Configure the controller from an already-built in-memory RobotModel, bypassing
   * params.modelPath file I/O, and retain that model for subsequent @ref SetParams calls.
   * Validates params.gravityCompensation, params.emulateActuatorGravity, params.EELinkFromEE, and
   * spec armature/limits against sharedModel. params.specPath may be a file path, inline JSON, or
   * empty when params.specOverrides supplies the complete inline spec JSON. */
  void SetParamsWithModel(
      Params const& params,
      std::shared_ptr<control::RobotModel const> sharedModel,
      superdex::Error& error);
  void ConfigureFromSceneEntry(
      std::string_view paramArgs,
      std::string_view initArgs,
      superdex::Error& error) override;

  /* @brief What the float input holds: the task-frame pose (Pose) for osc_qp and jsc with ik; the
   * controlled DOFs' positions (JointPositions) for jsc without ik; with init arg floatInput
   * "reference", a setpoint-mode spec's reference (Custom): the controlled DOFs' positions, then
   * their velocities, then their accelerations, each in GetControlledDofs order. 0 floats and None
   * before SetParams. */
  [[nodiscard]] int GetInputSize() const override;
  [[nodiscard]] ControllerInputKind GetInputKind() const override;
  /* @brief The live task-frame pose (rotation as stored; under a nonzero measurement offset of a
   * controlled DOF, the model's at the encoders' reading), or the controlled DOFs' positions as
   * read, with zero velocities and accelerations. */
  void GetCurrentInput(Span<real> input, superdex::Error& error) override;
  /* @brief ComputeOutput on the live observations with the input as the Target, after SetControlDt
   * when @p dt differs from the control step. */
  void ComputeOutputFromInput(
      Span<real const> input,
      real dt,
      Span<real> efforts,
      superdex::Error& error) override;

  /* @brief Constants to read the recorded target with: ee_link_from_ee for a pose, else
   * target_dof_indices. Nothing before SetParams. */
  void ConfigureRecording(ControllerRecordingSink& sink, superdex::Error& error) const override;
  /* @brief The last ComputeOutput's target (a pose, or the joint positions of every actor DOF, 0
   * where it doesn't control) and efforts. Nothing between a Reset and the next ComputeOutput. */
  void Record(ControllerRecordingSink& sink, superdex::Error& error) const override;

  [[nodiscard]] Span<int const> GetControlledDofs() const override;
  Span<int const> GetControlledLinks();
  [[nodiscard]] int GetEELinkIndex() const;

  /* @brief The actor's joints as the encoders read them (each position plus its measurement
   * offset, see SetMeasurementOffsets), their velocities and the root pose. */
  Obsv GetCurrentObservationsFromMochi(superdex::Error& error);
  /* @brief Sets the measurement offset of each DOF in @p dofs (actor DOF indices; controlled or
   * passive): GetCurrentObservationsFromMochi reads it as the true position plus the offset, so the
   * model's kinematics, dynamics and gravity compensation are all at that reading. Kept across
   * SetParams. */
  void SetMeasurementOffsets(Span<int const> dofs, Span<real const> offsets, superdex::Error& error)
      override;
  /* @brief The measurement offset of every actor DOF, 0 by default. */
  [[nodiscard]] Span<real const> GetMeasurementOffsets() const;
  /* @brief Efforts for every actor DOF. A controller failure is not an error: the efforts are the
   * fault-policy command (gravity only, or the latched hold) and DidLastUpdateFail reports it.
   * Errors are reserved for misuse, such as mismatched observations or missing params. */
  Span<real const> ComputeOutput(Obsv const& obsv, Target const& target, superdex::Error& error);

  /* @brief Control step: how far each ComputeOutput advances the controller clock and the step of
   * the QP's one-step bounds. Simulators call it when they step the controller at another rate. */
  void SetControlDt(real dt, superdex::Error& error);
  /* @brief The next ComputeOutput restarts the controller from the observed state. */
  void Reset() override;

  /* @brief superdex::control::Status of the last update as an integer; 0 is Ok. */
  [[nodiscard]] int GetLastStatus() const;
  [[nodiscard]] bool DidLastUpdateFail() const;
  [[nodiscard]] int GetLastQpIterations() const;
  [[nodiscard]] real GetLastQpPrimalResidual() const;
  [[nodiscard]] real GetLastQpDualResidual() const;
  [[nodiscard]] real GetLastMaxConstraintViolation() const;
  [[nodiscard]] bool GetLastEffortLimitActive() const;
  [[nodiscard]] bool GetLastVelocityLimitActive() const;
  [[nodiscard]] bool GetLastPositionLimitActive() const;
  [[nodiscard]] double GetLastComputeSeconds() const;
  /* @brief Filtered task reference used by the last update, in the articulation-root frame. */
  [[nodiscard]] TransformRT GetLastReferencePose() const;
  /* @brief The pose trajectory filter's state at the last update; see
   * ControllerOscV3FilterReference. */
  [[nodiscard]] ControllerOscV3FilterReference GetLastFilterReference() const;
  /* @brief The plan the pose trajectory filter follows (the OSC task's, or the IK target filter's),
   * in the articulation-root frame, as superdex::control::SerializePosePlanRecord JSON: the record
   * the robot host publishes on ~/plans, numbers round-trip exact. Empty before an update or
   * without a pose filter. */
  [[nodiscard]] DynamicString GetActivePlanJson() const;
  /* @brief UUID of the trajectory that produced the last command. */
  [[nodiscard]] DynamicString GetActiveTrajectoryId() const;
  /* @brief The setup the controller was built from, as self-contained JSON (see
   * superdex::control::SerializeControllerSetup): the spec after specOverrides, the binding, and
   * the URDFs, with the current control step. superdex::control::CreateController rebuilds the same
   * controller from it. */
  [[nodiscard]] DynamicString GetSetupJson() const;

 protected:
  /* @brief Empty when this adapter runs spec's controller, otherwise why not. */
  [[nodiscard]] virtual std::string_view RejectSpec(control::ControllerSpec const& spec) const;
  /* @brief The joint-space controller after SetParams, for jsc specs; null otherwise. */
  [[nodiscard]] control::JointSpaceController const* JointSpace() const;

 private:
  struct Impl;

  void CheckParams(Params const& params, superdex::Error& error) const;
  /* Writes the model's task-frame pose at the encoders' reading as a pose input. */
  void WriteToolPoseAtReading(Span<real> input, superdex::Error& error);

  Params _params;
  std::unique_ptr<Impl> _impl;
  /* @brief Retained shared RobotModel from SetParamsWithModel; reused on later SetParams calls. */
  std::shared_ptr<control::RobotModel const> _sharedModel;

  ActorHandle _baseLinkHandle;
  ActorHandle _eeLinkHandle;
  /* Init arg floatInput "reference". */
  bool _referenceInput = false;
  int _baseLinkIndex = -1;
  int _eeLinkIndex = -1;
  std::string _modelBaseFrameName;
  std::string _modelEEFrameName;
  DynamicArray<int> _dofIndices;
  DynamicArray<int> _passiveDofIndices;
  DynamicArray<int> _linkIndices;
  std::vector<std::string> _jointNames;
  ColumnVector<real> _efforts;
  DynamicArray<real> _measurementOffsets;
};

/* @brief Mochi adapter for the shared joint-space controller (a jsc spec), with the binding of
 * ControllerOscV3.
 *
 * With the spec's ik section the target is the task-frame pose, which differential IK turns into
 * the joint reference; without it the target is the controlled DOFs' positions, which the spec's
 * joint trajectory filter (or setpoint) tracks. */
// NOLINTNEXTLINE(cppcoreguidelines-virtual-class-destructor)
class MOCHI_API ControllerJscV3 final : public ControllerOscV3 {
 public:
  static constexpr std::string_view TypeName() {
    return "JSC_V3";
  }

  [[nodiscard]] std::string_view GetTypeName() const override {
    return TypeName();
  }

  ControllerJscV3(BotPrefab const* prefab, Actor* robot, superdex::Error& error);
  /* Out of line: MSVC emits an exported class's inline destructor wherever the class is declared,
   * and a build without superdex_control has no ~ControllerOscV3 to link it to. */
  ~ControllerJscV3() override;

  /* @brief Joint reference of the last update, in GetControlledDofs order; empty before it. */
  [[nodiscard]] Span<real const> GetLastReferencePositions();
  /* @brief superdex::control::Status of the last IK update as an integer (0 is Ok, also without
   * ik). An IK failure holds the reference and is not a controller failure. */
  [[nodiscard]] int GetLastIkStatus() const;
  /* @brief The last IK solve's diagnostics; default without ik. */
  [[nodiscard]] JointSpaceIkDiagnostics GetIkDiagnostics() const;

 protected:
  [[nodiscard]] std::string_view RejectSpec(control::ControllerSpec const& spec) const override;

 private:
  DynamicArray<real> _referencePositions;
};

} // namespace superdex::robotics
