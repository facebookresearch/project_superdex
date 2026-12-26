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

#include <superdex_robotics/controllers/controller_base.h>

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/reflection.h>

#include <cstdint>
#include <string_view>

namespace superdex::robotics {
class RoboticsContext;
} // namespace superdex::robotics

namespace superdex::lab {

/// LAB_JOINT_PD's params, one value per robot DOF. A BASIC_JSC_PD params file reads unchanged, its
/// Kd applied implicitly and with no target-velocity feed-forward.
struct LabJointPdParams {
  mochi::DynamicArray<mochi::real> Kp; // [N/m or Nm/rad]
  /// The damping, which the solver applies implicitly: the driven joints' viscous friction is the
  /// bot's nominal value plus Kd (see LabJointPd). One value for all DOFs of a joint.
  mochi::DynamicArray<mochi::real> Kd; // [Ns/m or Nms/rad]
  /// The net effort's largest magnitude; < 0 for none. [N or Nm]
  mochi::DynamicArray<mochi::real> saturation;
  /// Removed from the position error before Kp; damping applies regardless. [m or rad]
  mochi::DynamicArray<mochi::real> deadband;

  MOCHI_STRUCT_BEGIN(superdex::lab::LabJointPdParams)
  MOCHI_FIELD(Kp) MOCHI_ATTRIBUTE(Units("N/m or Nm/rad"));
  MOCHI_FIELD(Kd) MOCHI_ATTRIBUTE(Units("Ns/m or Nms/rad"));
  MOCHI_FIELD(saturation) MOCHI_ATTRIBUTE(Units("N or Nm"));
  MOCHI_FIELD(deadband) MOCHI_ATTRIBUTE(Units("m or rad"));
  MOCHI_STRUCT_END()
};

/// Closure mode: the input is one value c, clamped to [0, 1], and each driven DOF targets
/// open + c * (closed - open). One value per driven DOF; empty for joint-position input.
struct LabJointPdClosure {
  mochi::DynamicArray<mochi::real> open; // [rad or m]
  mochi::DynamicArray<mochi::real> closed; // [rad or m]

  MOCHI_STRUCT_BEGIN(superdex::lab::LabJointPdClosure)
  MOCHI_FIELD(open) MOCHI_ATTRIBUTE(Units("rad or m"));
  MOCHI_FIELD(closed) MOCHI_ATTRIBUTE(Units("rad or m"));
  MOCHI_STRUCT_END()
};

/// LAB_JOINT_PD's scene-entry init args; an unknown key is an error.
struct LabJointPdInitArgs {
  /// The joints whose DOFs it drives; empty for all.
  mochi::DynamicArray<mochi::DynamicString> joints;
  LabJointPdClosure closure;

  MOCHI_STRUCT_BEGIN(superdex::lab::LabJointPdInitArgs)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(closure)
  MOCHI_STRUCT_END()
};

/// LAB_JOINT_PD: a joint-space PD over some of a robot's joints, the lab's position actuators
/// (mjlab's). Its input is one position per driven DOF (JointPositions), or one closure value
/// (Custom, see LabJointPdClosure). Undriven DOFs hold their live pose and get zero effort. Its
/// reading of each DOF is the live position plus the DOF's measurement offset (see
/// SetMeasurementOffsets), 0 by default.
///
/// Its damping is implicit: the driven joints' viscous friction is the bot's nominal value plus Kd
/// (written by SetParams and Reset), and its output on a driven DOF is
/// clamp(Kp e - Kd qdot, +-saturation) + Kd qdot. The joint's viscous friction takes Kd times the
/// step's new velocity back out inside the solve, so the net effort is the clipped PD with its
/// damping implicit. It reads the nominal viscous friction when it is created, so LAB_JOINT_PDs on
/// one actor drive disjoint joints.
class LabJointPd final : public robotics::ControllerBase {
 public:
  /// A PD gain, one value per robot DOF.
  enum class Gain : uint8_t { Stiffness, Damping };

  static constexpr std::string_view TypeName() {
    return "LAB_JOINT_PD";
  }

  /// RoboticsContext::RegisterController's constructor.
  LabJointPd(robotics::BotPrefab const* prefab, mochi::Actor* robot, mochi::Error& error);

  [[nodiscard]] std::string_view GetTypeName() const override;
  /// Params as a BASIC_JSC_PD params file, and LabJointPdInitArgs.
  void ConfigureFromSceneEntry(
      std::string_view paramArgs,
      std::string_view initArgs,
      mochi::Error& error) override;
  /// Rewrites the driven joints' viscous friction once params are set (a state restore does not
  /// restore it).
  void Reset() override;
  void ConfigureRecording(robotics::ControllerRecordingSink& sink, mochi::Error& error)
      const override;
  void Record(robotics::ControllerRecordingSink& sink, mochi::Error& error) const override;

  /// The driven DOFs, or 1 in closure mode.
  [[nodiscard]] int GetInputSize() const override;
  /// JointPositions, or Custom in closure mode.
  [[nodiscard]] robotics::ControllerInputKind GetInputKind() const override;
  /// The driven DOFs, ascending.
  [[nodiscard]] mochi::Span<int const> GetControlledDofs() const override;
  /// The driven DOFs' readings, or in closure mode their least-squares closure (unclamped).
  void GetCurrentInput(mochi::Span<mochi::real> input, mochi::Error& error) override;
  /// The PD toward the input on the driven DOFs, from the readings and the live velocities.
  void ComputeOutputFromInput(
      mochi::Span<mochi::real const> input,
      mochi::real dt,
      mochi::Span<mochi::real> efforts,
      mochi::Error& error) override;

  [[nodiscard]] LabJointPdParams const& GetParams() const;
  /// Also writes the driven joints' viscous friction. Refuses a joint whose DOFs differ in Kd.
  void SetParams(LabJointPdParams const& params, mochi::Error& error);

  /// Its net effort on every robot DOF at the last step: the clipped PD, before the Kd qdot
  /// add-back. [N or Nm]
  [[nodiscard]] mochi::Span<mochi::real const> NetEfforts() const;
  /// Whether its input is one closure value (see LabJointPdClosure).
  [[nodiscard]] bool IsClosure() const;
  /// Writes the positions [rad or m] that `input`, GetInputSize() values, asks of the driven DOFs
  /// into `pose`, one value per robot DOF; the other DOFs' stay.
  void WriteTargets(mochi::Span<mochi::real const> input, mochi::Span<mochi::real> pose) const;
  /// Its Kp or Kd per robot DOF.
  [[nodiscard]] mochi::Span<mochi::real const> GetGains(Gain gain) const;
  /// Sets its Kp or Kd per robot DOF, as gain randomization does.
  void SetGains(Gain gain, mochi::Span<mochi::real const> gains, mochi::Error& error);
  /// Sets the offset of its position reading of each DOF in `dofs`, one value per DOF, as an
  /// encoder offset does (0 until set): it reads the true position plus the offset, so its PD
  /// settles at the target minus the offset.
  void SetMeasurementOffsets(
      mochi::Span<int const> dofs,
      mochi::Span<mochi::real const> offsets,
      mochi::Error& error);
  /// Its reading's offset per robot DOF (see SetMeasurementOffsets).
  [[nodiscard]] mochi::Span<mochi::real const> MeasurementOffsets() const;

 private:
  /* A joint whose DOFs it drives. */
  struct Joint {
    int index = 0; // into the actor's joints
    int firstDof = 0;
    int numDofs = 0;
  };

  ~LabJointPd() override = default;

  void CheckParams(LabJointPdParams const& params, mochi::Error& error) const;
  /* Writes the nominal viscous friction plus Kd to the driven joints. */
  void WriteViscousFriction(mochi::Error& error);
  /* Reads the live pose into _positions, with the measurement offsets added. */
  void ReadPositions(mochi::Error& error);

  LabJointPdParams _params;
  mochi::DynamicArray<mochi::real> _efforts;
  mochi::DynamicArray<mochi::real> _netEfforts;
  /* The driven DOFs, ascending, and their joints. */
  mochi::DynamicArray<int> _dofs;
  mochi::DynamicArray<Joint> _joints;
  /* Each joint's viscous friction when the controller was created, and a write buffer. */
  mochi::DynamicArray<mochi::real> _nominalViscous;
  mochi::DynamicArray<mochi::ArticulatedJointFrictionParams> _friction;
  /* Whether SetParams has written the driven joints' viscous friction. */
  bool _viscousWritten = false;
  /* Closure mode's postures over _dofs; empty for joint-position input. */
  mochi::DynamicArray<mochi::real> _closureOpen;
  mochi::DynamicArray<mochi::real> _closureClosed;
  /* The last closure input. */
  mochi::real _closureInput = 0;
  /* Each robot DOF's measurement offset. */
  mochi::DynamicArray<mochi::real> _measurementOffsets;
  /* The readings, live velocities and the step's target over every DOF, reused each step. */
  mochi::DynamicArray<mochi::real> _positions;
  mochi::DynamicArray<mochi::real> _velocities;
  mochi::DynamicArray<mochi::real> _target;
  /* Whether _target holds a step's target since the last Reset. */
  bool _hasTarget = false;
};

/// Registers LAB_JOINT_PD, LAB_JOINT_ACTUATORS (see lab_joint_actuators.h) and LAB_SHARED_IK_ARM
/// (see lab_shared_ik_arm.h) on `robotics` (see LabKinds::ControllerRegistrar).
void RegisterLabControllers(robotics::RoboticsContext& robotics);

} // namespace superdex::lab
