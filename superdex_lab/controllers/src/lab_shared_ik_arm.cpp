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

#include <superdex_lab/controllers/lab_shared_ik_arm.h>

#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/basic_utils.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <cmath>

namespace superdex::lab {

using namespace mochi;

namespace {

constexpr int kPoseWidth = 7;

} // namespace

LabSharedIkArm::LabSharedIkArm(robotics::BotPrefab const* prefab, Actor* robot, Error& error)
    : ControllerBase(prefab, robot, error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(GetActor() == nullptr, error, "LabSharedIkArm needs a live articulated actor");
}

std::string_view LabSharedIkArm::GetTypeName() const {
  return TypeName();
}

void LabSharedIkArm::ConfigureFromSceneEntry(
    std::string_view /*paramArgs*/,
    std::string_view initArgs,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const args = robotics::LoadParamsFromPathOrJson<LabSharedIkArmInitArgs>(initArgs, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(args.joints.empty(), error, "LabSharedIkArm needs its arm's joints");
  MOCHI_ERROR_RETURN(error);
  ArticulatedShapeInfo const shape = GetActor()->GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error);
  std::vector<int> dofs;
  for (DynamicString const& name : args.joints) {
    auto const* const joint = std::find_if(
        shape.jointNames.begin(), shape.jointNames.end(), [&name](auto const& jointName) {
          return std::string_view(jointName) == std::string_view(name);
        });
    MOCHI_ERROR_IF(
        joint == shape.jointNames.end(), error, "LabSharedIkArm joints names an unknown joint");
    MOCHI_ERROR_RETURN(error);
    ArticulatedDofInfo const& info =
        shape.dofInfo[static_cast<std::size_t>(joint - shape.jointNames.begin())];
    for (int dof = info.offset; dof < info.offset + info.GetSize(); ++dof) {
      dofs.push_back(dof);
    }
  }
  std::sort(dofs.begin(), dofs.end());
  MOCHI_ERROR_IF(
      dofs.empty() || std::adjacent_find(dofs.begin(), dofs.end()) != dofs.end(),
      error,
      "LabSharedIkArm joints must name distinct joints with DOFs");
  MOCHI_ERROR_RETURN(error);
  _dofs = std::move(dofs);
  _efforts.assign(_dofs.size(), 0_r);
  _measurementOffsets.assign(static_cast<std::size_t>(GetActor()->GetNumDofs()), 0_r);
}

void LabSharedIkArm::Reset() {
  std::fill(_efforts.begin(), _efforts.end(), 0_r);
  _failed = false;
  if (_host != nullptr) {
    _host->RequestReset();
  }
}

int LabSharedIkArm::GetInputSize() const {
  return kPoseWidth;
}

robotics::ControllerInputKind LabSharedIkArm::GetInputKind() const {
  return robotics::ControllerInputKind::Pose;
}

Span<int const> LabSharedIkArm::GetControlledDofs() const {
  return {_dofs.data(), _dofs.size()};
}

void LabSharedIkArm::GetCurrentInput(Span<real> input, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(_host == nullptr, error, "LabSharedIkArm has no shared IK to read its pose from");
  MOCHI_ERROR_IF(isize(input) != kPoseWidth, error, "LabSharedIkArm takes a 7-value pose");
  MOCHI_ERROR_RETURN(error);
  _host->CurrentPose(_arm, input, error);
}

void LabSharedIkArm::ComputeOutputFromInput(
    Span<real const> input,
    real /*dt*/,
    Span<real> efforts,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(_host == nullptr, error, "LabSharedIkArm steps only under the lab's shared IK");
  MOCHI_ERROR_IF(isize(input) != kPoseWidth, error, "LabSharedIkArm takes a 7-value pose");
  MOCHI_ERROR_IF(
      isize(efforts) != GetActor()->GetNumDofs(),
      error,
      "LabSharedIkArm writes one effort per robot DOF");
  MOCHI_ERROR_RETURN(error);
  std::fill(efforts.begin(), efforts.end(), 0_r);
  for (std::size_t i = 0; i < _dofs.size(); ++i) {
    efforts[_dofs[i]] = _efforts[i];
  }
}

void LabSharedIkArm::SetHost(Host* host, int arm) {
  _host = host;
  _arm = arm;
}

void LabSharedIkArm::SetEfforts(Span<real const> efforts, bool failed, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      efforts.size() != _efforts.size(), error, "LabSharedIkArm takes one effort per arm DOF");
  MOCHI_ERROR_RETURN(error);
  std::copy(efforts.begin(), efforts.end(), _efforts.begin());
  _failed = failed;
}

bool LabSharedIkArm::DidLastUpdateFail() const {
  return _failed;
}

void LabSharedIkArm::SetMeasurementOffsets(
    Span<int const> dofs,
    Span<real const> offsets,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      dofs.size() != offsets.size(),
      error,
      "LabSharedIkArm: measurement offsets need one value per DOF");
  MOCHI_ERROR_IF(
      !std::all_of(
          dofs.begin(),
          dofs.end(),
          [this](int dof) { return std::binary_search(_dofs.begin(), _dofs.end(), dof); }),
      error,
      "LabSharedIkArm: a measurement offset names a DOF it does not drive");
  MOCHI_ERROR_IF(
      !std::all_of(offsets.begin(), offsets.end(), [](real o) { return std::isfinite(o); }),
      error,
      "LabSharedIkArm: a measurement offset is not finite");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < dofs.size(); ++i) {
    _measurementOffsets[static_cast<std::size_t>(dofs[i])] = offsets[i];
  }
}

Span<real const> LabSharedIkArm::MeasurementOffsets() const {
  return {_measurementOffsets.data(), _measurementOffsets.size()};
}

} // namespace superdex::lab
