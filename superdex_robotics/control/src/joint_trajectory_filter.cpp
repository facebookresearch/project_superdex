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

#include <superdex/control/joint_trajectory_filter.h>

#include "ruckig_planner.h"

#include <functional>

namespace superdex::control {

std::unique_ptr<JointTrajectoryFilter> JointTrajectoryFilter::Create(
    JointTrajectoryFilterConfig const& config) {
  if (!IsValid(config, config.maxVelocity.size())) {
    return nullptr;
  }
  return std::unique_ptr<JointTrajectoryFilter>(new JointTrajectoryFilter(config));
}

bool JointTrajectoryFilter::IsValid(JointTrajectoryFilterConfig const& config, Eigen::Index dofs) {
  return detail::IsValid(config.maxVelocity, config.maxAcceleration, config.maxJerk, dofs);
}

Status JointTrajectoryFilter::SetLimits(JointTrajectoryFilterConfig const& config) {
  if (!IsValid(config, _plan.targetPosition.size())) {
    return Status::InvalidConfig;
  }
  _planner->SetLimits(config.maxVelocity, config.maxAcceleration, config.maxJerk);
  return Status::Ok;
}

JointTrajectoryFilter::JointTrajectoryFilter(JointTrajectoryFilterConfig const& config)
    : _planner(
          std::make_unique<detail::RuckigPlanner>(detail::KinematicLimits{
              config.maxVelocity,
              config.maxAcceleration,
              config.maxJerk})) {
  Eigen::Index const dofs = config.maxVelocity.size();
  for (Eigen::VectorXd& vector :
       {std::ref(_plan.startPosition),
        std::ref(_plan.startVelocity),
        std::ref(_plan.startAcceleration),
        std::ref(_plan.targetPosition),
        std::ref(_scratch.position),
        std::ref(_scratch.velocity),
        std::ref(_scratch.acceleration)}) {
    vector.setZero(dofs);
  }
}

JointTrajectoryFilter::~JointTrajectoryFilter() = default;

void JointTrajectoryFilter::Reset(JointReference const& current, double time) {
  // Braking to the current position cannot fail for finite input; a non-finite reference leaves the
  // previous plan active, which the controller's state validation reports.
  (void)Plan(current, current.position, time);
}

Status JointTrajectoryFilter::SetGoal(Eigen::VectorXd const& targetPosition, double time) {
  Sample(time, _scratch);
  return Plan(_scratch, targetPosition, time);
}

Status JointTrajectoryFilter::Plan(
    JointReference const& start,
    Eigen::VectorXd const& target,
    double time) {
  Status const status =
      _planner->Plan(start.position, start.velocity, start.acceleration, target, time);
  if (status != Status::Ok) {
    return status;
  }
  _plan.id = _ids.Next();
  _plan.startTime = time;
  _plan.duration = _planner->Duration();
  _plan.startPosition = start.position;
  _plan.startVelocity = start.velocity;
  _plan.startAcceleration = start.acceleration;
  _plan.targetPosition = target;
  return Status::Ok;
}

Status JointTrajectoryFilter::StopPosition(double time, Eigen::Ref<Eigen::VectorXd> stop) const {
  if (stop.size() != _planner->Dofs()) {
    return Status::InvalidGoal;
  }
  Sample(time, _scratch);
  return _planner->Stop(_scratch.position, _scratch.velocity, _scratch.acceleration, stop);
}

void JointTrajectoryFilter::Sample(double time, JointReference& out) const {
  Eigen::Index const dofs = _planner->Dofs();
  out.position.resize(dofs);
  out.velocity.resize(dofs);
  out.acceleration.resize(dofs);
  _planner->Sample(time, out.position, out.velocity, out.acceleration);
  out.trajectoryId = _plan.id;
}

} // namespace superdex::control
