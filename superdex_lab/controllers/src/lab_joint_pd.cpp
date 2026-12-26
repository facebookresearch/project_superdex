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

#include <superdex_lab/controllers/lab_joint_pd.h>

#include <superdex_lab/controllers/lab_joint_actuators.h>
#include <superdex_lab/controllers/lab_shared_ik_arm.h>

#include <superdex_robotics/core/context.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace superdex::lab {

using namespace mochi;

namespace {

// What it records: constants, then each step's fields on the state series.
constexpr std::string_view kKp = "jsc_kp";
constexpr std::string_view kKd = "jsc_kd";
constexpr std::string_view kSaturation = "jsc_saturation";
constexpr std::string_view kDeadband = "jsc_deadband";
constexpr std::string_view kTargetDofIndices = "target_dof_indices";
constexpr std::string_view kStateStreamName = "state";
constexpr std::string_view kJointPositionTarget = "joint_position_target";
constexpr std::string_view kJointEffortOutput = "joint_effort_output";
constexpr std::string_view kClosureTarget = "closure_target";

} // namespace

LabJointPd::LabJointPd(robotics::BotPrefab const* prefab, Actor* robot, Error& error)
    : ControllerBase(prefab, robot, error) {
  MOCHI_ERROR_RETURN(error);
  Actor* const actor = GetActor();
  MOCHI_ERROR_IF(actor == nullptr, error, "LabJointPd needs a live articulated actor");
  MOCHI_ERROR_RETURN(error);
  int const numDofs = actor->GetNumDofs();
  _efforts.resize(numDofs, 0_r);
  _netEfforts.resize(numDofs, 0_r);
  _measurementOffsets.resize(numDofs, 0_r);
  _positions.resize(numDofs);
  _velocities.resize(numDofs);
  _dofs.resize(numDofs);
  std::iota(_dofs.begin(), _dofs.end(), 0);

  ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(error);
  Span<ArticulatedJointFrictionParams const> const friction =
      actor->GetArticulatedJointFrictionParams(error);
  MOCHI_ERROR_RETURN(error);
  for (int joint = 0; joint < isize(shape.dofInfo); ++joint) {
    ArticulatedDofInfo const& dofInfo = shape.dofInfo[joint];
    if (dofInfo.GetSize() > 0) {
      _joints.push_back({.index = joint, .firstDof = dofInfo.offset, .numDofs = dofInfo.GetSize()});
    }
  }
  _nominalViscous.resize(isize(friction));
  for (int joint = 0; joint < isize(friction); ++joint) {
    _nominalViscous[joint] = friction[joint].viscous;
  }
}

std::string_view LabJointPd::GetTypeName() const {
  return TypeName();
}

LabJointPdParams const& LabJointPd::GetParams() const {
  return _params;
}

void LabJointPd::CheckParams(LabJointPdParams const& params, Error& error) const {
  Actor const* const actor = GetActor();
  MOCHI_ERROR_IF(actor == nullptr, error, "LabJointPd needs a live articulated actor");
  MOCHI_ERROR_RETURN(error);
  int const numDofs = actor->GetNumDofs();
  MOCHI_ERROR_IF(
      isize(params.Kp) != numDofs, error, "LabJointPd params.Kp needs one value per robot DOF");
  MOCHI_ERROR_IF(
      isize(params.Kd) != numDofs, error, "LabJointPd params.Kd needs one value per robot DOF");
  MOCHI_ERROR_IF(
      isize(params.saturation) != numDofs,
      error,
      "LabJointPd params.saturation needs one value per robot DOF");
  MOCHI_ERROR_IF(
      isize(params.deadband) != numDofs,
      error,
      "LabJointPd params.deadband needs one value per robot DOF");
}

void LabJointPd::SetParams(LabJointPdParams const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);
  CheckParams(params, error);
  MOCHI_ERROR_RETURN(error);
  for (Joint const& joint : _joints) {
    for (int dof = joint.firstDof + 1; dof < joint.firstDof + joint.numDofs; ++dof) {
      MOCHI_ERROR_IF(
          params.Kd[dof] != params.Kd[joint.firstDof],
          error,
          "LabJointPd needs one Kd for all DOFs of a joint");
    }
  }
  MOCHI_ERROR_RETURN(error);
  _params = params;
  WriteViscousFriction(error);
}

void LabJointPd::WriteViscousFriction(Error& error) {
  Actor* const actor = GetActor();
  MOCHI_ERROR_IF(actor == nullptr, error, "LabJointPd needs a live articulated actor");
  MOCHI_ERROR_RETURN(error);
  Span<ArticulatedJointFrictionParams const> const friction =
      actor->GetArticulatedJointFrictionParams(error);
  MOCHI_ERROR_RETURN(error);
  _friction.assign(friction.begin(), friction.end());
  for (Joint const& joint : _joints) {
    _friction[joint.index].viscous = _nominalViscous[joint.index] + _params.Kd[joint.firstDof];
  }
  actor->SetArticulatedJointFrictionParams(_friction, error);
  MOCHI_ERROR_RETURN(error);
  _viscousWritten = true;
}

void LabJointPd::ConfigureFromSceneEntry(
    std::string_view paramArgs,
    std::string_view initArgs,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const args = robotics::LoadParamsFromPathOrJson<LabJointPdInitArgs>(initArgs, error);
  MOCHI_ERROR_RETURN(error);
  if (!args.joints.empty()) {
    Actor const* const actor = GetActor();
    MOCHI_ERROR_IF(actor == nullptr, error, "LabJointPd needs a live articulated actor");
    MOCHI_ERROR_IF(
        _viscousWritten, error, "LabJointPd joints must be configured before its params");
    MOCHI_ERROR_RETURN(error);
    ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(error);
    MOCHI_ERROR_RETURN(error);
    DynamicArray<Joint> joints;
    for (DynamicString const& name : args.joints) {
      int joint = 0;
      while (joint < isize(shape.jointNames) &&
             std::string_view(shape.jointNames[joint]) != std::string_view(name)) {
        ++joint;
      }
      bool const known = joint < isize(shape.jointNames);
      bool const hasDofs = known && shape.dofInfo[joint].GetSize() > 0;
      bool const repeated = std::any_of(
          joints.begin(), joints.end(), [joint](Joint const& j) { return j.index == joint; });
      if (!hasDofs || repeated) {
        MOCHI_LOG_ERROR("LabJointPd init args joints: bad joint '%s'", name.c_str());
      }
      MOCHI_ERROR_IF(!known, error, "LabJointPd joints names an unknown joint");
      MOCHI_ERROR_IF(!hasDofs, error, "LabJointPd joints names a joint without DOFs");
      MOCHI_ERROR_IF(repeated, error, "LabJointPd joints names a joint twice");
      MOCHI_ERROR_RETURN(error);
      joints.push_back(
          {.index = joint,
           .firstDof = shape.dofInfo[joint].offset,
           .numDofs = shape.dofInfo[joint].GetSize()});
    }
    std::sort(joints.begin(), joints.end(), [](Joint const& a, Joint const& b) {
      return a.firstDof < b.firstDof;
    });
    _joints = std::move(joints);
    _dofs.clear();
    for (Joint const& joint : _joints) {
      for (int dof = joint.firstDof; dof < joint.firstDof + joint.numDofs; ++dof) {
        _dofs.push_back(dof);
      }
    }
  }
  LabJointPdClosure const& closure = args.closure;
  if (!closure.open.empty() || !closure.closed.empty()) {
    MOCHI_ERROR_IF(
        isize(closure.open) != isize(_dofs) || isize(closure.closed) != isize(_dofs),
        error,
        "LabJointPd closure needs open and closed postures with one value per driven DOF");
    MOCHI_ERROR_RETURN(error);
  }
  _closureOpen = closure.open;
  _closureClosed = closure.closed;
  if (!paramArgs.empty()) {
    auto const params = robotics::LoadParamsFromPathOrJson<LabJointPdParams>(paramArgs, error);
    MOCHI_ERROR_RETURN(error);
    SetParams(params, error);
  }
}

int LabJointPd::GetInputSize() const {
  return IsClosure() ? 1 : isize(_dofs);
}

robotics::ControllerInputKind LabJointPd::GetInputKind() const {
  return IsClosure() ? robotics::ControllerInputKind::Custom
                     : robotics::ControllerInputKind::JointPositions;
}

Span<int const> LabJointPd::GetControlledDofs() const {
  return _dofs;
}

void LabJointPd::GetCurrentInput(Span<real> input, Error& error) {
  MOCHI_ERROR_RETURN(error);
  Actor const* const actor = GetActor();
  MOCHI_ERROR_IF(actor == nullptr, error, "LabJointPd needs a live articulated actor");
  MOCHI_ERROR_IF(
      isize(input) != GetInputSize(), error, "LabJointPd: the input is not GetInputSize() wide");
  MOCHI_ERROR_RETURN(error);
  ReadPositions(error);
  MOCHI_ERROR_RETURN(error);
  if (!IsClosure()) {
    for (int i = 0; i < isize(_dofs); ++i) {
      input[i] = _positions[_dofs[i]];
    }
    return;
  }
  real along = 0_r;
  real length = 0_r;
  for (int i = 0; i < isize(_dofs); ++i) {
    real const span = _closureClosed[i] - _closureOpen[i];
    along += (_positions[_dofs[i]] - _closureOpen[i]) * span;
    length += span * span;
  }
  input[0] = length > 0_r ? along / length : 0_r;
}

void LabJointPd::ComputeOutputFromInput(
    Span<real const> input,
    real /*dt*/,
    Span<real> efforts,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  Actor const* const actor = GetActor();
  MOCHI_ERROR_IF(actor == nullptr, error, "LabJointPd needs a live articulated actor");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      isize(input) != GetInputSize(), error, "LabJointPd: the input is not GetInputSize() wide");
  MOCHI_ERROR_IF(
      isize(efforts) != actor->GetNumDofs(), error, "LabJointPd: efforts need one per robot DOF");
  MOCHI_ERROR_RETURN(error);
  CheckParams(_params, error);
  MOCHI_ERROR_RETURN(error);
  ReadPositions(error);
  actor->GetArticulatedJointVelocities(_velocities, error);
  MOCHI_ERROR_RETURN(error);

  // Undriven DOFs hold where they are.
  _target.assign(_positions.begin(), _positions.end());
  WriteTargets(input, _target);
  if (IsClosure()) {
    _closureInput = input[0];
  }
  _hasTarget = true;

  std::fill(_efforts.begin(), _efforts.end(), 0_r);
  std::fill(_netEfforts.begin(), _netEfforts.end(), 0_r);
  for (int const iDof : _dofs) {
    real poseError = _target[iDof] - _positions[iDof];
    // apply deadband
    real errorSign = Sign(poseError);
    poseError = errorSign * Max(0_r, Abs(poseError) - _params.deadband[iDof]);
    real effort = _params.Kp[iDof] * poseError - _params.Kd[iDof] * _velocities[iDof];
    // apply saturation (negative values mean no saturation / infinity)
    if (_params.saturation[iDof] >= 0) {
      effort = Clamp(effort, -_params.saturation[iDof], _params.saturation[iDof]);
    }
    _netEfforts[iDof] = effort;
    // the joint's viscous friction takes Kd*qdot back out inside the solve
    _efforts[iDof] = effort + _params.Kd[iDof] * _velocities[iDof];
  }
  std::copy(_efforts.begin(), _efforts.end(), efforts.begin());
}

void LabJointPd::ReadPositions(Error& error) {
  GetActor()->GetArticulatedPose(_positions, error);
  MOCHI_ERROR_RETURN(error);
  for (int dof = 0; dof < isize(_positions); ++dof) {
    // A zero offset leaves the reading bit-identical (-0 stays -0).
    if (_measurementOffsets[dof] != 0_r) {
      _positions[dof] += _measurementOffsets[dof];
    }
  }
}

void LabJointPd::Reset() {
  _hasTarget = false;
  if (_viscousWritten) {
    ErrorLog error;
    WriteViscousFriction(error);
  }
}

void LabJointPd::ConfigureRecording(robotics::ControllerRecordingSink& sink, Error& error) const {
  sink.WriteConstantScalars(kKp, _params.Kp, error);
  sink.WriteConstantScalars(kKd, _params.Kd, error);
  sink.WriteConstantScalars(kSaturation, _params.saturation, error);
  sink.WriteConstantScalars(kDeadband, _params.deadband, error);
  std::vector<real> const targetDofIndices(_dofs.begin(), _dofs.end());
  sink.WriteConstantScalars(kTargetDofIndices, targetDofIndices, error);
}

void LabJointPd::Record(robotics::ControllerRecordingSink& sink, Error& error) const {
  if (!_hasTarget) {
    return;
  }
  std::array<robotics::ControllerScalarValues, 3> const fields{{
      {.name = kJointPositionTarget, .values = _target},
      {.name = kJointEffortOutput, .values = _efforts},
      {.name = kClosureTarget, .values = Span<real const>{&_closureInput, 1}},
  }};
  // The closure target is the closure input, in closure mode only.
  std::size_t const count = IsClosure() ? fields.size() : fields.size() - 1;
  sink.WriteScalars(
      kStateStreamName, Span<robotics::ControllerScalarValues const>{fields.data(), count}, error);
}

Span<real const> LabJointPd::NetEfforts() const {
  return _netEfforts;
}

void LabJointPd::WriteTargets(Span<real const> input, Span<real> pose) const {
  if (!IsClosure()) {
    for (int i = 0; i < isize(_dofs); ++i) {
      pose[_dofs[i]] = input[i];
    }
    return;
  }
  real const closure = Clamp(input[0], 0_r, 1_r);
  for (int i = 0; i < isize(_dofs); ++i) {
    pose[_dofs[i]] = _closureOpen[i] + closure * (_closureClosed[i] - _closureOpen[i]);
  }
}

bool LabJointPd::IsClosure() const {
  return !_closureOpen.empty();
}

Span<real const> LabJointPd::GetGains(Gain gain) const {
  return gain == Gain::Stiffness ? _params.Kp : _params.Kd;
}

void LabJointPd::SetGains(Gain gain, Span<real const> gains, Error& error) {
  LabJointPdParams params = _params;
  (gain == Gain::Stiffness ? params.Kp : params.Kd).assign(gains.begin(), gains.end());
  SetParams(params, error);
}

Span<real const> LabJointPd::MeasurementOffsets() const {
  return {_measurementOffsets.data(), _measurementOffsets.size()};
}

void LabJointPd::SetMeasurementOffsets(
    Span<int const> dofs,
    Span<real const> offsets,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      dofs.size() != offsets.size(),
      error,
      "LabJointPd: measurement offsets need one value per DOF");
  MOCHI_ERROR_IF(
      !std::all_of(
          dofs.begin(),
          dofs.end(),
          [this](int dof) { return dof >= 0 && dof < isize(_measurementOffsets); }),
      error,
      "LabJointPd: a measurement offset names a DOF the robot lacks");
  MOCHI_ERROR_IF(
      !std::all_of(offsets.begin(), offsets.end(), [](real o) { return std::isfinite(o); }),
      error,
      "LabJointPd: a measurement offset is not finite");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < dofs.size(); ++i) {
    _measurementOffsets[dofs[i]] = offsets[i];
  }
}

void RegisterLabControllers(robotics::RoboticsContext& robotics) {
  robotics.RegisterController<LabJointPd>();
  robotics.RegisterController<LabJointActuators>();
  robotics.RegisterController<LabSharedIkArm>();
}

} // namespace superdex::lab
