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

#include "shared_arm_ik.h"

#include "actions/pose_input.h"
#include "robot_control.h"

#include <superdex/control/robot_model.h>
#include <superdex_lab/math/pose.h>

#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <optional>
#include <utility>

namespace superdex::lab {

using namespace mochi;

namespace {

/* Joint `dof` of `arm`'s robot as its encoder reads it: the true position `q[dof]` plus the offset
   of the controller driving it; a zero offset leaves it bit-identical. */
real Measured(SharedArmIkArm const& arm, std::vector<real> const& q, int dof) {
  real const offset = arm.controllers != nullptr ? arm.controllers->MeasurementOffset(dof) : 0_r;
  return offset != 0_r ? q[static_cast<std::size_t>(dof)] + offset
                       : q[static_cast<std::size_t>(dof)];
}

/* The names of `joints`. */
std::vector<std::string> Names(DynamicArray<DynamicString> const& joints) {
  std::vector<std::string> names;
  names.reserve(joints.size());
  for (DynamicString const& joint : joints) {
    names.emplace_back(std::string_view{joint});
  }
  return names;
}

} // namespace

/* The shared model's kinematics, for the tool poses at the encoders' reading. */
struct SharedArmIk::Kinematics {
  std::unique_ptr<control::ModelWorkspace> workspace;
  control::RobotState state;
  std::vector<control::FrameId> tcpFrames;
};

SharedArmIk::SharedArmIk() = default;

std::unique_ptr<SharedArmIk> SharedArmIk::Create(
    robotics::JointSpaceIkControllerParams const& params,
    std::vector<SharedArmIkArm> arms,
    std::string& error,
    control::RobotDescription const* description,
    control::CollisionGeometry const* collisionGeometry) {
  std::size_t controlled = 0;
  std::size_t passive = 0;
  for (SharedArmIkArm const& arm : arms) {
    if (arm.controller == nullptr || arm.robot == nullptr || arm.tcpLink == nullptr) {
      error = "sharedIk: an arm lacks its LAB_SHARED_IK_ARM, robot or TCP link";
      return nullptr;
    }
    Span<int const> const dofs = arm.controller->GetControlledDofs();
    if (!std::equal(
            dofs.begin(), dofs.end(), arm.controlledDofs.begin(), arm.controlledDofs.end())) {
      error = "sharedIk: an arm's controlled joints are not its LAB_SHARED_IK_ARM's";
      return nullptr;
    }
    controlled += arm.controlledDofs.size();
    passive += arm.passiveDofs.size();
  }
  if (controlled != params.controlledJoints.size() || passive != params.passiveJoints.size() ||
      arms.size() != params.taskFrames.size()) {
    error = "sharedIk: the model's joints and tasks are not the arms'";
    return nullptr;
  }
  std::unique_ptr<SharedArmIk> shared{new SharedArmIk};
  superdex::Error status;
  shared->_controller = description != nullptr
      ? robotics::CreateJointSpaceIkControllerWithModel(
            params, *description, collisionGeometry, status)
      : robotics::CreateJointSpaceIkController(params, status);
  if (!status.IsOK()) {
    error = std::string{"sharedIk: "} + status.GetDescription();
    return nullptr;
  }
  shared->_arms = std::move(arms);
  control::RobotModelConfig model;
  if (description != nullptr) {
    model.description = *description;
  } else {
    std::ifstream file{std::string{std::string_view{params.modelPath}}};
    model.urdf =
        std::string{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
  }
  model.controlledJoints = Names(params.controlledJoints);
  model.passiveJoints = Names(params.passiveJoints);
  std::string modelError;
  std::shared_ptr<control::RobotModel const> const kinematics =
      control::RobotModel::Create(model, modelError);
  if (kinematics == nullptr) {
    error = "sharedIk: its model: " + modelError;
    return nullptr;
  }
  shared->_kinematics = std::make_unique<Kinematics>();
  shared->_kinematics->workspace = std::make_unique<control::ModelWorkspace>(kinematics);
  shared->_kinematics->state.q.setZero(static_cast<Eigen::Index>(controlled));
  shared->_kinematics->state.dq.setZero(static_cast<Eigen::Index>(controlled));
  shared->_kinematics->state.qPassive.setZero(static_cast<Eigen::Index>(passive));
  shared->_kinematics->state.dqPassive.setZero(static_cast<Eigen::Index>(passive));
  for (DynamicString const& frame : params.taskFrames) {
    std::optional<control::FrameId> const id = kinematics->FindFrame(std::string_view{frame});
    if (!id) {
      error = "sharedIk: its model has no task frame " + std::string{std::string_view{frame}};
      return nullptr;
    }
    shared->_kinematics->tcpFrames.push_back(*id);
  }
  shared->_obsv.positions.resize(controlled);
  shared->_obsv.velocities.resize(controlled);
  shared->_obsv.passivePositions.resize(passive);
  shared->_obsv.passiveVelocities.resize(passive);
  shared->_targets.resize(shared->_arms.size());
  for (std::size_t a = 0; a < shared->_arms.size(); ++a) {
    SharedArmIkArm const& arm = shared->_arms[a];
    auto const dofs = static_cast<std::size_t>(arm.robot->GetNumDofs());
    shared->_positions.emplace_back(dofs);
    shared->_velocities.emplace_back(dofs);
    arm.controller->SetHost(shared.get(), static_cast<int>(a));
  }
  return shared;
}

SharedArmIk::~SharedArmIk() {
  for (SharedArmIkArm const& arm : _arms) {
    arm.controller->SetHost(nullptr, -1);
  }
}

void SharedArmIk::Step(Span<Span<real const> const> poses, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(poses.size() != _arms.size(), error, "sharedIk takes one pose per arm");
  MOCHI_ERROR_RETURN(error);
  std::size_t c = 0;
  std::size_t p = 0;
  for (std::size_t a = 0; a < _arms.size(); ++a) {
    SharedArmIkArm const& arm = _arms[a];
    MOCHI_ERROR_IF(poses[a].size() != 7, error, "sharedIk takes a 7-value pose per arm");
    MOCHI_ERROR_RETURN(error);
    std::vector<real>& q = _positions[a];
    std::vector<real>& dq = _velocities[a];
    arm.robot->GetArticulatedPose(Span<real>{q.data(), q.size()}, error);
    arm.robot->GetArticulatedJointVelocities(Span<real>{dq.data(), dq.size()}, error);
    MOCHI_ERROR_RETURN(error);
    for (int const dof : arm.controlledDofs) {
      _obsv.positions[c] = Measured(arm, q, dof);
      _obsv.velocities[c] = dq[dof];
      ++c;
    }
    for (int const dof : arm.passiveDofs) {
      _obsv.passivePositions[p] = Measured(arm, q, dof);
      _obsv.passiveVelocities[p] = dq[dof];
      ++p;
    }
    // A real robot does not know its mount DR error: map each arm's root-frame pose input into the
    // world-rooted shared model via the nominal parentFromBot placement on composed slots.
    TransformRT const root = arm.nominalWorldFromRoot.value_or(arm.robot->GetRootTransform());
    _targets[a] = root * PoseFromInput(poses[a]) * Invert(arm.linkFromTcp);
  }
  if (_resetRequested) {
    _controller.Reset();
    _resetRequested = false;
  }
  Span<real const> const efforts = _controller.ComputeOutput(_obsv, _targets, error);
  MOCHI_ERROR_RETURN(error);
  bool const failed = _controller.DidLastUpdateFail();
  std::size_t offset = 0;
  for (SharedArmIkArm const& arm : _arms) {
    arm.controller->SetEfforts(efforts.subspan(offset, arm.controlledDofs.size()), failed, error);
    offset += arm.controlledDofs.size();
  }
}

void SharedArmIk::CurrentPose(int arm, Span<real> pose, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      arm < 0 || arm >= static_cast<int>(_arms.size()) || pose.size() != 7,
      error,
      "sharedIk: no such arm, or a pose not 7 wide");
  MOCHI_ERROR_RETURN(error);
  SharedArmIkArm const& a = _arms[static_cast<std::size_t>(arm)];
  bool const offset = a.controllers != nullptr &&
      std::any_of(a.controlledDofs.begin(), a.controlledDofs.end(), [&a](int dof) {
                        return a.controllers->MeasurementOffset(dof) != 0_r;
                      });
  if (!offset) {
    // Under rigid mount DR both actor root and tcpLink shift by the same mount offset, so
    // RelativePose(T_live, T_live * FK(q) * linkFromTcp) == FK(q) * linkFromTcp ==
    // RelativePose(T_nom, T_nom * FK(q) * linkFromTcp), matching the offset branch at zero offset.
    WritePoseInput(
        RelativePose(a.robot->GetRootTransform(), a.tcpLink->GetRootTransform() * a.linkFromTcp),
        pose);
    return;
  }
  // Every arm's reading, as the model's state; its root is the world.
  Kinematics& k = *_kinematics;
  Eigen::Index c = 0;
  Eigen::Index p = 0;
  for (std::size_t r = 0; r < _arms.size(); ++r) {
    SharedArmIkArm const& each = _arms[r];
    std::vector<real>& q = _positions[r];
    each.robot->GetArticulatedPose(Span<real>{q.data(), q.size()}, error);
    MOCHI_ERROR_RETURN(error);
    for (int const dof : each.controlledDofs) {
      k.state.q[c++] = Measured(each, q, dof);
    }
    for (int const dof : each.passiveDofs) {
      k.state.qPassive[p++] = Measured(each, q, dof);
    }
  }
  MOCHI_ERROR_IF(
      k.workspace->UpdateKinematics(k.state) != control::Status::Ok,
      error,
      "sharedIk: its model rejects the arms' reading");
  MOCHI_ERROR_RETURN(error);
  pinocchio::SE3 const& worldFromLink =
      k.workspace->FramePose(k.tcpFrames[static_cast<std::size_t>(arm)]);
  Eigen::Quaterniond const rotation{worldFromLink.rotation()};
  Eigen::Vector3d const& translation = worldFromLink.translation();
  TransformRT const link{
      Quaternion(
          static_cast<real>(rotation.x()),
          static_cast<real>(rotation.y()),
          static_cast<real>(rotation.z()),
          static_cast<real>(rotation.w())),
      Real3{
          static_cast<real>(translation[0]),
          static_cast<real>(translation[1]),
          static_cast<real>(translation[2])}};
  TransformRT const nominalRoot = a.nominalWorldFromRoot.value_or(a.robot->GetRootTransform());
  WritePoseInput(RelativePose(nominalRoot, link * a.linkFromTcp), pose);
}

void SharedArmIk::RequestReset() {
  _resetRequested = true;
}

int SharedArmIk::Arms() const {
  return static_cast<int>(_arms.size());
}

robotics::JointSpaceIkController const& SharedArmIk::Controller() const {
  return _controller;
}

control::RobotModel const* SharedArmIk::Model() const {
  return _kinematics ? &_kinematics->workspace->Model() : nullptr;
}

} // namespace superdex::lab
