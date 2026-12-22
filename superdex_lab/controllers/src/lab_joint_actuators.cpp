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

#include <superdex_lab/controllers/lab_joint_actuators.h>

#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>

namespace superdex::lab {

using namespace mochi;
using robotics::InverseDynamicsJointActuator;
using robotics::InverseDynamicsJointActuatorParams;
using robotics::JointActuator;
using robotics::JointActuatorGains;
using robotics::JointActuatorParams;
using robotics::JointActuatorType;

JointActuatorParams ToJointActuatorParams(LabActuatorSpec const& spec, Error& error) {
  JointActuatorParams params;
  std::string_view const type{spec.type.c_str()};
  if (type == "motor") {
    params.type = JointActuatorType::Motor;
  } else if (type == "position") {
    params.type = JointActuatorType::Position;
  } else if (type == "pd") {
    params.type = JointActuatorType::Pd;
  } else if (type == "ideal_pd") {
    params.type = JointActuatorType::IdealPd;
  } else {
    MOCHI_ERROR_SET(error, "an actuator's type is not motor, position, pd or ideal_pd");
    return params;
  }
  params.joints = spec.joints;
  params.stiffness = spec.stiffness;
  params.damping = spec.damping;
  params.effortLimit = spec.effortLimit;
  params.gear = spec.gear;
  params.armature = spec.armature;
  params.frictionloss = spec.frictionloss;
  params.viscousDamping = spec.viscousDamping;
  return params;
}

namespace {

/* Clips `actuator`'s bounded effort limits to `scale` of themselves (LabActuatorSpec::effortScale:
   one value or one per joint; empty keeps them). */
template <typename Actuator>
void ScaleEffortLimits(Span<real const> scale, Actuator& actuator, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (scale.empty()) {
    return;
  }
  auto const current = actuator.GetGains();
  DynamicArray<std::decay_t<decltype(current[0])>> gains(current.begin(), current.end());
  MOCHI_ERROR_IF(
      scale.size() != 1 && scale.size() != gains.size(),
      error,
      "an actuator's effortScale needs one value or one per joint");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < gains.size(); ++i) {
    if (gains[i].effortLimit >= 0_r) {
      gains[i].effortLimit *= scale.size() == 1 ? scale[0] : scale[i];
    }
  }
  actuator.SetGains(gains, error);
}

} // namespace

void CreateJointActuators(
    Actor* robot,
    Span<LabActuatorSpec const> specs,
    bool motors,
    DynamicArray<std::unique_ptr<JointActuator>>& actuators,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  DynamicArray<int> owner(robot->GetNumDofs(), -1);
  for (LabActuatorSpec const& spec : specs) {
    JointActuatorParams const params = ToJointActuatorParams(spec, error);
    MOCHI_ERROR_RETURN(error);
    if ((params.type == JointActuatorType::Motor) != motors) {
      MOCHI_LOG_ERROR(
          "%s: %s",
          spec.label.c_str(),
          motors ? "only motors take a controller's effort"
                 : "a motor takes a controller's effort, not an actuator part's targets");
      MOCHI_ERROR_SET(error, "an actuator does not fit its controller");
      return;
    }
    Error status;
    auto actuator = std::make_unique<JointActuator>(robot, params, status);
    if (!status.IsOK()) {
      MOCHI_LOG_ERROR("%s: %s", spec.label.c_str(), status.GetDescription());
      MOCHI_ERROR_SET(error, "an actuator does not fit its joints");
      return;
    }
    for (int const d : actuator->GetDofs()) {
      if (owner[d] >= 0) {
        MOCHI_LOG_ERROR(
            "%s and %s both drive one joint", spec.label.c_str(), specs[owner[d]].label.c_str());
        MOCHI_ERROR_SET(error, "two actuators drive one joint");
        return;
      }
      owner[d] = static_cast<int>(actuators.size());
    }
    actuators.push_back(std::move(actuator));
  }
}

namespace {

/* `value`'s member `key`, or null when it has none or is not an object. */
picojson::value const& Member(picojson::value const& value, char const* key) {
  static picojson::value const none;
  if (!value.is<picojson::object>()) {
    return none;
  }
  picojson::object const& object = value.get<picojson::object>();
  auto const found = object.find(key);
  return found == object.end() ? none : found->second;
}

picojson::value Reals(Span<real const> values) {
  picojson::array array;
  for (real const v : values) {
    array.emplace_back(static_cast<double>(v));
  }
  return picojson::value{array};
}

/* Reads `field` of `entry`, when given, as one value per joint into `out`; false for a misfit. */
bool ReadField(
    picojson::object const& entry,
    char const* field,
    std::size_t joints,
    DynamicArray<real>& out) {
  auto const found = entry.find(field);
  if (found == entry.end()) {
    return true;
  }
  if (!found->second.is<picojson::array>() ||
      found->second.get<picojson::array>().size() != joints) {
    return false;
  }
  out.clear();
  for (picojson::value const& v : found->second.get<picojson::array>()) {
    if (!v.is<double>()) {
      return false;
    }
    out.push_back(static_cast<real>(v.get<double>()));
  }
  return true;
}

} // namespace

std::string ActuatorParamsJson(
    Span<std::unique_ptr<JointActuator> const> actuators,
    Span<DynamicString const> names) {
  picojson::array list;
  for (std::size_t a = 0; a < actuators.size(); ++a) {
    JointActuator const& actuator = *actuators[a];
    DynamicArray<real> stiffness;
    DynamicArray<real> damping;
    DynamicArray<real> effortLimit;
    for (JointActuatorGains const& gains : actuator.GetGains()) {
      stiffness.push_back(gains.stiffness);
      damping.push_back(gains.damping);
      effortLimit.push_back(gains.effortLimit);
    }
    picojson::array dofs;
    for (int const d : actuator.GetDofs()) {
      dofs.emplace_back(static_cast<double>(d));
    }
    picojson::object entry;
    entry["name"] = picojson::value{std::string{names[a].c_str()}};
    entry["dofs"] = picojson::value{dofs};
    entry["stiffness"] = Reals(stiffness);
    entry["damping"] = Reals(damping);
    entry["effortLimit"] = Reals(effortLimit);
    entry["naturalDamping"] = Reals(actuator.GetNaturalDamping());
    list.emplace_back(entry);
  }
  picojson::object root;
  root["actuators"] = picojson::value{list};
  return picojson::value{root}.serialize();
}

void SetActuatorParamsJson(
    std::string_view json,
    Span<std::unique_ptr<JointActuator> const> actuators,
    Span<DynamicString const> names,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  picojson::value root;
  std::string parseError;
  picojson::parse(root, json.begin(), json.end(), &parseError);
  MOCHI_ERROR_IF(
      !parseError.empty() || !root.is<picojson::object>() ||
          !Member(root, "actuators").is<picojson::array>(),
      error,
      "actuator params need {\"actuators\": [...]}");
  MOCHI_ERROR_RETURN(error);
  for (picojson::value const& item : Member(root, "actuators").get<picojson::array>()) {
    MOCHI_ERROR_IF(
        !item.is<picojson::object>() || !Member(item, "name").is<std::string>(),
        error,
        "actuator params name each actuator");
    MOCHI_ERROR_RETURN(error);
    std::string const& name = Member(item, "name").get<std::string>();
    std::size_t a = 0;
    while (a < names.size() && std::string_view{names[a].c_str()} != name) {
      ++a;
    }
    MOCHI_ERROR_IF(a == names.size(), error, "actuator params name an unknown actuator");
    MOCHI_ERROR_RETURN(error);
    JointActuator& actuator = *actuators[a];
    picojson::object const& entry = item.get<picojson::object>();
    std::size_t const joints = actuator.GetDofs().size();
    DynamicArray<real> stiffness;
    DynamicArray<real> damping;
    DynamicArray<real> effortLimit;
    DynamicArray<real> naturalDamping;
    MOCHI_ERROR_IF(
        !ReadField(entry, "stiffness", joints, stiffness) ||
            !ReadField(entry, "damping", joints, damping) ||
            !ReadField(entry, "effortLimit", joints, effortLimit) ||
            !ReadField(entry, "naturalDamping", joints, naturalDamping),
        error,
        "actuator params give one number per joint");
    MOCHI_ERROR_RETURN(error);
    if (!stiffness.empty() || !damping.empty() || !effortLimit.empty()) {
      DynamicArray<JointActuatorGains> gains{
          actuator.GetGains().begin(), actuator.GetGains().end()};
      for (std::size_t i = 0; i < joints; ++i) {
        if (!stiffness.empty()) {
          gains[i].stiffness = stiffness[i];
        }
        if (!damping.empty()) {
          gains[i].damping = damping[i];
        }
        if (!effortLimit.empty()) {
          gains[i].effortLimit = effortLimit[i];
        }
      }
      actuator.SetGains(gains, error);
      MOCHI_ERROR_RETURN(error);
    }
    if (!naturalDamping.empty()) {
      actuator.SetNaturalDamping(naturalDamping, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
}

LabJointActuators::LabJointActuators(robotics::BotPrefab const* prefab, Actor* robot, Error& error)
    : ControllerBase(prefab, robot, error) {
  MOCHI_ERROR_RETURN(error);
  Actor* const actor = GetActor();
  MOCHI_ERROR_IF(actor == nullptr, error, "LabJointActuators needs a live articulated actor");
  MOCHI_ERROR_RETURN(error);
  int const numDofs = actor->GetNumDofs();
  _targets.resize(numDofs);
  _positions.resize(numDofs);
  _velocities.resize(numDofs);
  _accelerations.resize(numDofs, 0_r);
  _efforts.resize(numDofs, 0_r);
  _netEfforts.resize(numDofs, 0_r);
  _stiffness.resize(numDofs, 0_r);
  _damping.resize(numDofs, 0_r);
  _measurementOffsets.resize(numDofs, 0_r);
  _positionTargets.resize(numDofs, 0_r);
}

std::string_view LabJointActuators::GetTypeName() const {
  return TypeName();
}

void LabJointActuators::ConfigureFromSceneEntry(
    std::string_view /*paramArgs*/,
    std::string_view initArgs,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const args = robotics::LoadParamsFromPathOrJson<LabJointActuatorsInitArgs>(initArgs, error);
  MOCHI_ERROR_RETURN(error);
  Actor* const actor = GetActor();
  ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error);
  _dofs.clear();
  for (DynamicString const& name : args.joints) {
    int joint = 0;
    while (joint < isize(shape.jointNames) &&
           std::string_view(shape.jointNames[joint]) != std::string_view(name)) {
      ++joint;
    }
    MOCHI_ERROR_IF(
        joint == isize(shape.jointNames) || shape.dofInfo[joint].GetSize() == 0,
        error,
        "LabJointActuators joints names an unknown joint or one without DOFs");
    MOCHI_ERROR_RETURN(error);
    for (int d = 0; d < shape.dofInfo[joint].GetSize(); ++d) {
      _dofs.push_back(shape.dofInfo[joint].offset + d);
    }
  }
  std::sort(_dofs.begin(), _dofs.end());
  _actuators.clear();
  _names.clear();
  _inverseDynamics.clear();
  _inverseDynamicsNames.clear();
  DynamicArray<LabActuatorSpec> specs;
  for (LabActuatorSpec const& spec : args.actuators) {
    std::string_view const type{spec.type.c_str()};
    if (type != "idc_jsc" && type != "pd_gravity_comp") {
      _names.push_back(spec.name);
      specs.push_back(spec);
      continue;
    }
    Error status;
    _inverseDynamicsNames.push_back(spec.name);
    _inverseDynamics.push_back(
        std::make_unique<InverseDynamicsJointActuator>(
            actor,
            InverseDynamicsJointActuatorParams{
                .joints = spec.joints,
                .effortLimit = spec.effortLimit,
                .effortScale = spec.effortScale,
                .armature = spec.armature,
                .frictionloss = spec.frictionloss,
                .viscousDamping = spec.viscousDamping,
                .law = type == "pd_gravity_comp" ? robotics::InverseDynamicsLaw::GravityPd
                                                 : robotics::InverseDynamicsLaw::InverseDynamics,
                .kp = spec.kp,
                .kd = spec.kd,
                .velocityFeedForward = spec.velocityFeedForward,
                .accelerationFeedForward = spec.accelerationFeedForward,
                .explicitLaw = spec.explicitLaw,
                .gravityCompensation = spec.gravityCompensation,
                .modelPath = std::string_view(spec.modelPath) == kDeferredSharedModelPath
                    ? mochi::DynamicString{}
                    : spec.modelPath,
                .deferSharedModel = std::string_view(spec.modelPath) == kDeferredSharedModelPath},
            status));
    if (!status.IsOK()) {
      MOCHI_LOG_ERROR("%s: %s", spec.label.c_str(), status.GetDescription());
      MOCHI_ERROR_SET(
          error, "an idc_jsc or pd_gravity_comp actuator does not fit its joints or model");
      return;
    }
  }
  CreateJointActuators(
      actor,
      Span<LabActuatorSpec const>{specs.data(), specs.size()},
      /*motors=*/false,
      _actuators,
      error);
  for (std::size_t a = 0; a < _actuators.size(); ++a) {
    ScaleEffortLimits(
        Span<real const>{specs[a].effortScale.data(), specs[a].effortScale.size()},
        *_actuators[a],
        error);
  }
  MOCHI_ERROR_RETURN(error);
  DynamicArray<bool> actuated(actor->GetNumDofs(), false);
  auto const claim = [&](Span<int const> dofs) {
    MOCHI_ERROR_RETURN(error);
    for (int const d : dofs) {
      MOCHI_ERROR_IF(
          std::find(_dofs.begin(), _dofs.end(), d) == _dofs.end(),
          error,
          "LabJointActuators: an actuator drives a joint outside its joints");
      MOCHI_ERROR_IF(actuated[d], error, "LabJointActuators: two actuators drive one joint");
      MOCHI_ERROR_RETURN(error);
      actuated[d] = true;
    }
  };
  for (std::unique_ptr<JointActuator> const& actuator : _actuators) {
    claim(actuator->GetDofs());
  }
  for (std::unique_ptr<InverseDynamicsJointActuator> const& actuator : _inverseDynamics) {
    claim(actuator->GetDofs());
  }
  MOCHI_ERROR_RETURN(error);
  for (int const d : _dofs) {
    MOCHI_ERROR_IF(
        !actuated[d],
        error,
        "LabJointActuators: each of its joints needs a position, pd, ideal_pd or idc_jsc actuator");
    MOCHI_ERROR_RETURN(error);
  }
  std::string_view const floatInput{args.floatInput.c_str()};
  MOCHI_ERROR_IF(
      !floatInput.empty() && floatInput != "joint_positions" && floatInput != "reference",
      error,
      "LabJointActuators floatInput is \"joint_positions\" or \"reference\"");
  MOCHI_ERROR_RETURN(error);
  _reference = floatInput == "reference";
  ReadGains();
}

void LabJointActuators::Reset() {
  for (std::unique_ptr<JointActuator> const& actuator : _actuators) {
    actuator->Reset();
  }
  for (std::unique_ptr<InverseDynamicsJointActuator> const& actuator : _inverseDynamics) {
    actuator->Reset();
  }
  std::fill(_netEfforts.begin(), _netEfforts.end(), 0_r);
  _hasTarget = false;
}

void LabJointActuators::Record(robotics::ControllerRecordingSink& sink, Error& error) const {
  if (!_hasTarget) {
    return;
  }
  std::array<robotics::ControllerScalarValues, 2> const fields{{
      {.name = "joint_position_target", .values = _positionTargets},
      {.name = "joint_effort_output", .values = _efforts},
  }};
  sink.WriteScalars("state", fields, error);
}

void LabJointActuators::RefreshGravity() {
  for (std::unique_ptr<InverseDynamicsJointActuator> const& actuator : _inverseDynamics) {
    actuator->RefreshGravity();
  }
}

int LabJointActuators::GetInputSize() const {
  return (_reference ? 4 : 1) * isize(_dofs);
}

robotics::ControllerInputKind LabJointActuators::GetInputKind() const {
  return _reference ? robotics::ControllerInputKind::Custom
                    : robotics::ControllerInputKind::JointPositions;
}

bool LabJointActuators::IsReference() const {
  return _reference;
}

void LabJointActuators::ReadState(Error& error) {
  Actor const* const actor = GetActor();
  MOCHI_ERROR_IF(actor == nullptr, error, "LabJointActuators needs a live articulated actor");
  MOCHI_ERROR_RETURN(error);
  actor->GetArticulatedPose(_positions, error);
  actor->GetArticulatedJointVelocities(_velocities, error);
  MOCHI_ERROR_RETURN(error);
  for (int dof = 0; dof < isize(_positions); ++dof) {
    // A zero offset leaves the reading bit-identical (-0 stays -0).
    if (_measurementOffsets[dof] != 0_r) {
      _positions[dof] += _measurementOffsets[dof];
    }
  }
}

void LabJointActuators::GetCurrentInput(Span<real> input, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      isize(input) != GetInputSize(),
      error,
      "LabJointActuators: the input is not GetInputSize() wide");
  MOCHI_ERROR_RETURN(error);
  ReadState(error);
  MOCHI_ERROR_RETURN(error);
  std::fill(input.begin(), input.end(), 0_r);
  for (int i = 0; i < isize(_dofs); ++i) {
    input[i] = _positions[_dofs[i]];
  }
}

void LabJointActuators::ComputeOutputFromInput(
    Span<real const> input,
    real /*dt*/,
    Span<real> efforts,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      isize(input) != GetInputSize(),
      error,
      "LabJointActuators: the input is not GetInputSize() wide");
  MOCHI_ERROR_IF(
      isize(efforts) != isize(_efforts),
      error,
      "LabJointActuators: efforts need one per robot DOF");
  MOCHI_ERROR_RETURN(error);
  ReadState(error);
  MOCHI_ERROR_RETURN(error);
  std::fill(_targets.begin(), _targets.end(), robotics::JointActuatorTargets{});
  _positionTargets.assign(_positions.begin(), _positions.end());
  int const n = isize(_dofs);
  for (int i = 0; i < n; ++i) {
    int const d = _dofs[i];
    _targets[d].position = input[i];
    _positionTargets[d] = input[i];
    if (_reference) {
      _targets[d].velocity = input[n + i];
      _accelerations[d] = input[2 * n + i];
      _targets[d].effort = input[3 * n + i];
    }
  }
  _hasTarget = true;
  std::fill(_efforts.begin(), _efforts.end(), 0_r);
  std::fill(_netEfforts.begin(), _netEfforts.end(), 0_r);
  for (std::unique_ptr<JointActuator> const& actuator : _actuators) {
    actuator->Compute(_targets, _positions, _velocities, _efforts, error);
    MOCHI_ERROR_RETURN(error);
    Span<int const> const dofs = actuator->GetDofs();
    Span<real const> const net = actuator->GetNetEfforts();
    for (std::size_t i = 0; i < dofs.size(); ++i) {
      _netEfforts[dofs[i]] = net[i];
    }
  }
  for (std::unique_ptr<InverseDynamicsJointActuator> const& actuator : _inverseDynamics) {
    actuator->Compute(_targets, _accelerations, _positions, _velocities, _efforts, error);
    MOCHI_ERROR_RETURN(error);
    Span<int const> const dofs = actuator->GetDofs();
    Span<real const> const net = actuator->GetNetEfforts();
    for (std::size_t i = 0; i < dofs.size(); ++i) {
      _netEfforts[dofs[i]] = net[i];
    }
  }
  std::copy(_efforts.begin(), _efforts.end(), efforts.begin());
}

Span<int const> LabJointActuators::GetControlledDofs() const {
  return _dofs;
}

Span<real const> LabJointActuators::NetEfforts() const {
  return _netEfforts;
}

real LabJointActuators::EffortLimit(int dof) const {
  auto const limitOf = [dof](auto const& actuator, real& limit) {
    Span<int const> const dofs = actuator->GetDofs();
    auto const it = std::find(dofs.begin(), dofs.end(), dof);
    if (it != dofs.end()) {
      limit = actuator->GetGains()[static_cast<std::size_t>(it - dofs.begin())].effortLimit;
      return true;
    }
    return false;
  };
  real limit = robotics::kEffortUnbounded;
  for (auto const& actuator : _actuators) {
    if (limitOf(actuator, limit)) {
      return limit;
    }
  }
  for (auto const& actuator : _inverseDynamics) {
    if (limitOf(actuator, limit)) {
      return limit;
    }
  }
  return limit;
}

void LabJointActuators::ReadGains() {
  std::fill(_stiffness.begin(), _stiffness.end(), 0_r);
  std::fill(_damping.begin(), _damping.end(), 0_r);
  for (std::unique_ptr<JointActuator> const& actuator : _actuators) {
    Span<int const> const dofs = actuator->GetDofs();
    Span<JointActuatorGains const> const gains = actuator->GetGains();
    for (std::size_t i = 0; i < dofs.size(); ++i) {
      _stiffness[dofs[i]] = gains[i].stiffness;
      _damping[dofs[i]] = gains[i].damping;
    }
  }
}

Span<real const> LabJointActuators::GetGains(Gain gain) const {
  return gain == Gain::Stiffness ? _stiffness : _damping;
}

void LabJointActuators::SetGains(Gain gain, Span<real const> gains, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      gains.size() != _stiffness.size(),
      error,
      "LabJointActuators: gains need one value per robot DOF");
  MOCHI_ERROR_RETURN(error);
  for (std::unique_ptr<JointActuator> const& actuator : _actuators) {
    Span<int const> const dofs = actuator->GetDofs();
    DynamicArray<JointActuatorGains> updated{
        actuator->GetGains().begin(), actuator->GetGains().end()};
    for (std::size_t i = 0; i < dofs.size(); ++i) {
      (gain == Gain::Stiffness ? updated[i].stiffness : updated[i].damping) = gains[dofs[i]];
    }
    actuator->SetGains(updated, error);
    MOCHI_ERROR_RETURN(error);
  }
  ReadGains();
}

Span<real const> LabJointActuators::MeasurementOffsets() const {
  return {_measurementOffsets.data(), _measurementOffsets.size()};
}

void LabJointActuators::SetMeasurementOffsets(
    Span<int const> dofs,
    Span<real const> offsets,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      dofs.size() != offsets.size(),
      error,
      "LabJointActuators: measurement offsets need one value per DOF");
  MOCHI_ERROR_IF(
      !std::all_of(
          dofs.begin(),
          dofs.end(),
          [this](int dof) { return dof >= 0 && dof < isize(_measurementOffsets); }),
      error,
      "LabJointActuators: a measurement offset names a DOF the robot lacks");
  MOCHI_ERROR_IF(
      !std::all_of(offsets.begin(), offsets.end(), [](real o) { return std::isfinite(o); }),
      error,
      "LabJointActuators: a measurement offset is not finite");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < dofs.size(); ++i) {
    _measurementOffsets[dofs[i]] = offsets[i];
  }
}

std::string LabJointActuators::GetParamsJson() const {
  picojson::value root;
  std::string const joints = ActuatorParamsJson(Actuators(), {_names.data(), _names.size()});
  std::string parseError;
  picojson::parse(root, joints.begin(), joints.end(), &parseError);
  picojson::array& list = root.get<picojson::object>().at("actuators").get<picojson::array>();
  for (std::size_t a = 0; a < _inverseDynamics.size(); ++a) {
    InverseDynamicsJointActuator const& actuator = *_inverseDynamics[a];
    DynamicArray<real> kp;
    DynamicArray<real> kd;
    DynamicArray<real> effortLimit;
    for (robotics::InverseDynamicsJointActuatorGains const& gains : actuator.GetGains()) {
      kp.push_back(gains.kp);
      kd.push_back(gains.kd);
      effortLimit.push_back(gains.effortLimit);
    }
    picojson::array dofs;
    for (int const d : actuator.GetDofs()) {
      dofs.emplace_back(static_cast<double>(d));
    }
    picojson::object entry;
    entry["name"] = picojson::value{std::string{_inverseDynamicsNames[a].c_str()}};
    entry["dofs"] = picojson::value{dofs};
    entry["stiffness"] = Reals(kp);
    entry["damping"] = Reals(kd);
    entry["effortLimit"] = Reals(effortLimit);
    entry["naturalDamping"] = Reals(actuator.GetNaturalDamping());
    list.emplace_back(entry);
  }
  return root.serialize();
}

void LabJointActuators::SetParamsJson(std::string_view json, Error& error) {
  MOCHI_ERROR_RETURN(error);
  picojson::value root;
  std::string parseError;
  picojson::parse(root, json.begin(), json.end(), &parseError);
  MOCHI_ERROR_IF(
      !parseError.empty() || !root.is<picojson::object>() ||
          !Member(root, "actuators").is<picojson::array>(),
      error,
      "actuator params need {\"actuators\": [...]}");
  MOCHI_ERROR_RETURN(error);
  // The idc_jsc actuators' entries here; the others' through SetActuatorParamsJson.
  picojson::array others;
  for (picojson::value const& item : Member(root, "actuators").get<picojson::array>()) {
    std::size_t a = 0;
    while (item.is<picojson::object>() && Member(item, "name").is<std::string>() &&
           a < _inverseDynamicsNames.size() &&
           std::string_view{_inverseDynamicsNames[a].c_str()} !=
               Member(item, "name").get<std::string>()) {
      ++a;
    }
    if (!item.is<picojson::object>() || !Member(item, "name").is<std::string>() ||
        a == _inverseDynamicsNames.size()) {
      others.push_back(item);
      continue;
    }
    InverseDynamicsJointActuator& actuator = *_inverseDynamics[a];
    picojson::object const& entry = item.get<picojson::object>();
    std::size_t const joints = actuator.GetDofs().size();
    DynamicArray<real> kp;
    DynamicArray<real> kd;
    DynamicArray<real> effortLimit;
    DynamicArray<real> naturalDamping;
    MOCHI_ERROR_IF(
        !ReadField(entry, "stiffness", joints, kp) || !ReadField(entry, "damping", joints, kd) ||
            !ReadField(entry, "effortLimit", joints, effortLimit) ||
            !ReadField(entry, "naturalDamping", joints, naturalDamping),
        error,
        "actuator params give one number per joint");
    MOCHI_ERROR_RETURN(error);
    if (!kp.empty() || !kd.empty() || !effortLimit.empty()) {
      DynamicArray<robotics::InverseDynamicsJointActuatorGains> gains(
          actuator.GetGains().begin(), actuator.GetGains().end());
      for (std::size_t j = 0; j < joints; ++j) {
        gains[j].kp = kp.empty() ? gains[j].kp : kp[j];
        gains[j].kd = kd.empty() ? gains[j].kd : kd[j];
        gains[j].effortLimit = effortLimit.empty() ? gains[j].effortLimit : effortLimit[j];
      }
      actuator.SetGains(gains, error);
      MOCHI_ERROR_RETURN(error);
    }
    if (!naturalDamping.empty()) {
      actuator.SetNaturalDamping(naturalDamping, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
  if (!others.empty()) {
    picojson::object rest;
    rest["actuators"] = picojson::value{others};
    SetActuatorParamsJson(
        picojson::value{rest}.serialize(), Actuators(), {_names.data(), _names.size()}, error);
  }
  ReadGains();
}

Span<std::unique_ptr<JointActuator> const> LabJointActuators::Actuators() const {
  return {_actuators.data(), _actuators.size()};
}

Span<std::unique_ptr<InverseDynamicsJointActuator> const>
LabJointActuators::InverseDynamicsActuators() const {
  return {_inverseDynamics.data(), _inverseDynamics.size()};
}

} // namespace superdex::lab
