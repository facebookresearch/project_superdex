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
#include <superdex_lab/controllers/lab_joint_pd.h>

#include <superdex_robotics/controllers/controller_base.h>

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/dynamic_string.h>
#include <mochi_core/utils/reflection.h>

#include <memory>
#include <string>
#include <string_view>

namespace superdex::lab {

/// One mjlab-style actuator in a lab controller's scene entry: robotics::JointActuatorParams with
/// its type by name ("motor", "position", "pd" or "ideal_pd") and every per-joint array spelled
/// out, as the lab's setup writes it. An "idc_jsc" actuator is a
/// robotics::InverseDynamicsJointActuator: it takes kp, kd, the feed-forward flags, explicitLaw,
/// gravityCompensation and modelPath in place of stiffness, damping and gear. A "pd_gravity_comp"
/// actuator is one with the GravityPd law: kp and kd are its joint stiffness and damping.
/// Internal modelPath token passed by SetUpRegistryControllers when deferring shared-model
/// injection to TaskEnv (not an authored file path; unbound deferred actuators are refused at
/// TaskEnv::Create).
inline constexpr std::string_view kDeferredSharedModelPath = "__superdex_deferred_shared_model__";

struct LabActuatorSpec {
  /// Its name, which DR targets it by (`actuator/<bot>/<name>`).
  mochi::DynamicString name;
  /// How errors name it, e.g. "actuators[2]" for the lab file's third actuator.
  mochi::DynamicString label;
  mochi::DynamicString type;
  mochi::DynamicArray<mochi::DynamicString> joints;
  mochi::DynamicArray<mochi::real> stiffness;
  mochi::DynamicArray<mochi::real> damping;
  mochi::DynamicArray<mochi::real> effortLimit;
  mochi::DynamicArray<mochi::real> gear;
  mochi::DynamicArray<mochi::real> armature;
  mochi::DynamicArray<mochi::real> frictionloss;
  mochi::DynamicArray<mochi::real> viscousDamping;
  mochi::DynamicArray<mochi::real> kp;
  mochi::DynamicArray<mochi::real> kd;
  bool velocityFeedForward = true;
  bool accelerationFeedForward = true;
  bool explicitLaw = false;
  /// False under a robot driver's gravity (SlotBot::driver), which then adds it.
  bool gravityCompensation = true;
  mochi::DynamicString modelPath;
  /// The fraction in (0, 1] of its effort limits it clips at: one value or one per joint; empty for
  /// 1. It scales the limits as created, so effort-limit DR afterwards scales the clip.
  mochi::DynamicArray<mochi::real> effortScale;

  MOCHI_STRUCT_BEGIN(superdex::lab::LabActuatorSpec)
  MOCHI_FIELD(name)
  MOCHI_FIELD(label)
  MOCHI_FIELD(type)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(stiffness)
  MOCHI_FIELD(damping)
  MOCHI_FIELD(effortLimit)
  MOCHI_FIELD(gear)
  MOCHI_FIELD(armature)
  MOCHI_FIELD(frictionloss)
  MOCHI_FIELD(viscousDamping)
  MOCHI_FIELD(kp) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(kd) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(velocityFeedForward) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(accelerationFeedForward) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(explicitLaw) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(gravityCompensation) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(modelPath) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(effortScale) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/// `spec` as robotics::JointActuatorParams; sets `error` for an unknown type.
[[nodiscard]] robotics::JointActuatorParams ToJointActuatorParams(
    LabActuatorSpec const& spec,
    mochi::Error& error);

/// Creates `specs`' actuators on `robot` into `actuators`, refusing a motor unless `motors` and any
/// other type unless not `motors`, and a joint two of them drive.
void CreateJointActuators(
    mochi::Actor* robot,
    mochi::Span<LabActuatorSpec const> specs,
    bool motors,
    mochi::DynamicArray<std::unique_ptr<robotics::JointActuator>>& actuators,
    mochi::Error& error);

/// The params JSON of LAB_JOINT_ACTUATORS' actuators (LabJointActuators::GetParamsJson):
/// {"actuators":
/// [{"name", "dofs", "stiffness", "damping", "effortLimit", "naturalDamping"}, ...]}, the arrays
/// one value per joint of the actuator (robotics::JointActuator's order), the effort limit negative
/// for none.
[[nodiscard]] std::string ActuatorParamsJson(
    mochi::Span<std::unique_ptr<robotics::JointActuator> const> actuators,
    mochi::Span<mochi::DynamicString const> names);

/// Sets the fields of named actuators that `json` (of ActuatorParamsJson's shape, each actuator by
/// "name" with any of "stiffness", "damping", "effortLimit" and "naturalDamping") gives, through
/// robotics::JointActuator::SetGains and SetNaturalDamping.
void SetActuatorParamsJson(
    std::string_view json,
    mochi::Span<std::unique_ptr<robotics::JointActuator> const> actuators,
    mochi::Span<mochi::DynamicString const> names,
    mochi::Error& error);

/// LAB_JOINT_ACTUATORS' scene-entry init args; an unknown key is an error.
struct LabJointActuatorsInitArgs {
  /// The joints whose DOFs it drives, each with one of `actuators`.
  mochi::DynamicArray<mochi::DynamicString> joints;
  /// Its position, pd, ideal_pd and idc_jsc actuators.
  mochi::DynamicArray<LabActuatorSpec> actuators;
  /// Its float input: empty or "joint_positions" for its DOFs' positions; "reference" for their
  /// positions, velocities, accelerations and efforts (see LabJointActuators).
  mochi::DynamicString floatInput;

  MOCHI_STRUCT_BEGIN(superdex::lab::LabJointActuatorsInitArgs)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(actuators)
  MOCHI_FIELD(floatInput) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/// LAB_JOINT_ACTUATORS: an actuator part, mjlab's actuators driving some of a robot's joints with
/// no controller in between. Its input is one position per driven DOF (JointPositions), each its
/// DOF's position target; with init arg floatInput "reference", its DOFs' positions, then their
/// velocities, accelerations and efforts (Custom, 4 values per DOF), the targets the pd and
/// ideal_pd actuators also read (the idc_jsc actuators: velocities and accelerations). Its
/// position, pd and ideal_pd actuators (robotics::JointActuator) and idc_jsc actuators
/// (robotics::InverseDynamicsJointActuator) turn the targets into the joints' efforts and own the
/// saturation and the implicit damping.
/// Undriven DOFs get zero effort. Its reading of each DOF is the live position plus the DOF's
/// measurement offset (see SetMeasurementOffsets), 0 by default.
class LabJointActuators final : public robotics::ControllerBase {
 public:
  /// A gain, one value per robot DOF, as LAB_JOINT_PD's.
  using Gain = LabJointPd::Gain;

  static constexpr std::string_view TypeName() {
    return "LAB_JOINT_ACTUATORS";
  }

  /// RoboticsContext::RegisterController's constructor.
  LabJointActuators(robotics::BotPrefab const* prefab, mochi::Actor* robot, mochi::Error& error);

  [[nodiscard]] std::string_view GetTypeName() const override;
  /// No params; LabJointActuatorsInitArgs. Refuses a driven joint without an actuator, an actuator
  /// on a joint it does not drive, a motor, and actuators that do not fit their joints.
  void ConfigureFromSceneEntry(
      std::string_view paramArgs,
      std::string_view initArgs,
      mochi::Error& error) override;
  /// Rewrites the actuators' joint damping.
  void Reset() override;
  /// After its first input since Reset, each step's position target over every robot DOF (the
  /// undriven DOFs' readings), as LAB_JOINT_PD records it, so that a frame bank restores it; and
  /// its efforts.
  void Record(robotics::ControllerRecordingSink& sink, mochi::Error& error) const override;
  /// Its idc_jsc and pd_gravity_comp actuators read the scene's gravity again, as one a reset event
  /// changed after Reset needs (robotics::InverseDynamicsJointActuator::RefreshGravity).
  void RefreshGravity();

  /// The driven DOFs, or 4 per driven DOF with the reference input.
  [[nodiscard]] int GetInputSize() const override;
  /// JointPositions, or Custom with the reference input.
  [[nodiscard]] robotics::ControllerInputKind GetInputKind() const override;
  /// The driven DOFs' readings, with zero rates and efforts for the reference input.
  void GetCurrentInput(mochi::Span<mochi::real> input, mochi::Error& error) override;
  /// The actuators' efforts toward the input on the driven DOFs; zero elsewhere.
  void ComputeOutputFromInput(
      mochi::Span<mochi::real const> input,
      mochi::real dt,
      mochi::Span<mochi::real> efforts,
      mochi::Error& error) override;

  /// The driven DOFs, ascending.
  [[nodiscard]] mochi::Span<int const> GetControlledDofs() const override;

  /// The actuators' net efforts at the last step (see robotics::JointActuator::GetNetEfforts).
  [[nodiscard]] mochi::Span<mochi::real const> NetEfforts() const;
  /// The effort limit of robot DOF `dof`'s actuator (also an idc_jsc actuator's) as it stands, or
  /// robotics::kEffortUnbounded off the driven DOFs.
  [[nodiscard]] mochi::real EffortLimit(int dof) const;
  /// The actuators' stiffness or damping per robot DOF; 0 off the driven DOFs and on the idc_jsc
  /// actuators' DOFs.
  [[nodiscard]] mochi::Span<mochi::real const> GetGains(Gain gain) const;
  /// Sets the actuators' stiffness or damping (robotics::JointActuator::SetGains).
  void SetGains(Gain gain, mochi::Span<mochi::real const> gains, mochi::Error& error);
  /// Sets the offset of its position reading of each DOF in `dofs`, as LabJointPd's.
  void SetMeasurementOffsets(
      mochi::Span<int const> dofs,
      mochi::Span<mochi::real const> offsets,
      mochi::Error& error);
  /// Its reading's offset per robot DOF (see SetMeasurementOffsets).
  [[nodiscard]] mochi::Span<mochi::real const> MeasurementOffsets() const;

  /// Whether its input is the reference (init arg floatInput "reference").
  [[nodiscard]] bool IsReference() const;

  /// Its actuators' gains, effort limits and natural damping (see ActuatorParamsJson), then its
  /// idc_jsc actuators' in the same shape: "stiffness" and "damping" are the law's Kp [1/s^2] and
  /// Kd [1/s].
  [[nodiscard]] std::string GetParamsJson() const;
  /// Sets some of the fields GetParamsJson reports, from a JSON object of the same shape; an
  /// idc_jsc actuator's through robotics::InverseDynamicsJointActuator::SetGains and
  /// SetNaturalDamping.
  void SetParamsJson(std::string_view json, mochi::Error& error);

  /// Its position, pd and ideal_pd actuators.
  [[nodiscard]] mochi::Span<std::unique_ptr<robotics::JointActuator> const> Actuators() const;

  /// Its idc_jsc and pd_gravity_comp inverse-dynamics actuators.
  [[nodiscard]] mochi::Span<std::unique_ptr<robotics::InverseDynamicsJointActuator> const>
  InverseDynamicsActuators() const;

 private:
  ~LabJointActuators() override = default;

  /* Reads the live pose into _positions, with the measurement offsets added, and the velocities. */
  void ReadState(mochi::Error& error);
  /* Fills _stiffness and _damping from the actuators' gains. */
  void ReadGains();

  mochi::DynamicArray<std::unique_ptr<robotics::JointActuator>> _actuators;
  mochi::DynamicArray<mochi::DynamicString> _names;
  mochi::DynamicArray<std::unique_ptr<robotics::InverseDynamicsJointActuator>> _inverseDynamics;
  mochi::DynamicArray<mochi::DynamicString> _inverseDynamicsNames;
  mochi::DynamicArray<int> _dofs;
  mochi::DynamicArray<robotics::JointActuatorTargets> _targets;
  mochi::DynamicArray<mochi::real> _positions;
  mochi::DynamicArray<mochi::real> _velocities;
  /* The reference accelerations per robot DOF, for the idc_jsc actuators. */
  mochi::DynamicArray<mochi::real> _accelerations;
  mochi::DynamicArray<mochi::real> _efforts;
  mochi::DynamicArray<mochi::real> _netEfforts;
  mochi::DynamicArray<mochi::real> _stiffness;
  mochi::DynamicArray<mochi::real> _damping;
  mochi::DynamicArray<mochi::real> _measurementOffsets;
  /* The last input's position target per robot DOF, for Record. */
  mochi::DynamicArray<mochi::real> _positionTargets;
  bool _reference = false;
  bool _hasTarget = false;
};

} // namespace superdex::lab
