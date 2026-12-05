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

#include "ruckig_planner.h"

#include <algorithm>

namespace superdex::control::detail {
namespace {

void Copy(Eigen::Ref<Eigen::VectorXd const> source, std::vector<double>& destination) {
  std::ranges::copy(source, destination.begin());
}

} // namespace

bool IsValid(
    Eigen::Ref<Eigen::VectorXd const> maxVelocity,
    Eigen::Ref<Eigen::VectorXd const> maxAcceleration,
    Eigen::Ref<Eigen::VectorXd const> maxJerk,
    Eigen::Index dofs) {
  auto positive = [dofs](Eigen::Ref<Eigen::VectorXd const> value) {
    return value.size() == dofs && value.allFinite() && (value.array() > 0.0).all();
  };
  return dofs > 0 && positive(maxVelocity) && positive(maxAcceleration) && positive(maxJerk);
}

RuckigPlanner::RuckigPlanner(KinematicLimits const& limits)
    : _ruckig(static_cast<size_t>(limits.maxVelocity.size())),
      _input(static_cast<size_t>(limits.maxVelocity.size())),
      _trajectory(static_cast<size_t>(limits.maxVelocity.size())),
      _candidate(static_cast<size_t>(limits.maxVelocity.size())),
      _brake(static_cast<size_t>(limits.maxVelocity.size())),
      _brakeInput(static_cast<size_t>(limits.maxVelocity.size())),
      _brakeTrajectory(static_cast<size_t>(limits.maxVelocity.size())),
      _position(limits.maxVelocity.size()),
      _velocity(limits.maxVelocity.size()),
      _acceleration(limits.maxVelocity.size()) {
  SetLimits(limits.maxVelocity, limits.maxAcceleration, limits.maxJerk);
  std::ranges::fill(_input.target_velocity, 0.0);
  std::ranges::fill(_input.target_acceleration, 0.0);
  _input.synchronization = ruckig::Synchronization::Phase;
  std::ranges::fill(_brakeInput.target_velocity, 0.0);
  std::ranges::fill(_brakeInput.target_acceleration, 0.0);
  _brakeInput.control_interface = ruckig::ControlInterface::Velocity;
  _brakeInput.synchronization = ruckig::Synchronization::None;
}

void RuckigPlanner::SetLimits(
    Eigen::Ref<Eigen::VectorXd const> maxVelocity,
    Eigen::Ref<Eigen::VectorXd const> maxAcceleration,
    Eigen::Ref<Eigen::VectorXd const> maxJerk) {
  Copy(maxVelocity, _input.max_velocity);
  Copy(maxAcceleration, _input.max_acceleration);
  Copy(maxJerk, _input.max_jerk);
  Copy(maxVelocity, _brakeInput.max_velocity);
  Copy(maxAcceleration, _brakeInput.max_acceleration);
  Copy(maxJerk, _brakeInput.max_jerk);
}

Status RuckigPlanner::Plan(
    Eigen::Ref<Eigen::VectorXd const> position,
    Eigen::Ref<Eigen::VectorXd const> velocity,
    Eigen::Ref<Eigen::VectorXd const> acceleration,
    Eigen::Ref<Eigen::VectorXd const> target,
    double time) {
  auto const dofs = static_cast<Eigen::Index>(_input.degrees_of_freedom);
  if (position.size() != dofs || velocity.size() != dofs || acceleration.size() != dofs ||
      target.size() != dofs || !position.allFinite() || !velocity.allFinite() ||
      !acceleration.allFinite() || !target.allFinite()) {
    return Status::InvalidGoal;
  }
  Copy(position, _input.current_position);
  Copy(velocity, _input.current_velocity);
  Copy(acceleration, _input.current_acceleration);
  Copy(target, _input.target_position);
  // A start state outside the limits (e.g. after a limit change) is valid input for Ruckig; it
  // decelerates back inside them.
  ruckig::Result const result = _ruckig.calculate(_input, _candidate);
  if (result != ruckig::Result::Working && result != ruckig::Result::Finished) {
    return Status::PlanningFailed;
  }
  std::swap(_trajectory, _candidate);
  _startTime = time;
  return Status::Ok;
}

Status RuckigPlanner::Stop(
    Eigen::Ref<Eigen::VectorXd const> position,
    Eigen::Ref<Eigen::VectorXd const> velocity,
    Eigen::Ref<Eigen::VectorXd const> acceleration,
    Eigen::Ref<Eigen::VectorXd> stop) const {
  Eigen::Index const dofs = Dofs();
  if (position.size() != dofs || velocity.size() != dofs || acceleration.size() != dofs ||
      stop.size() != dofs || !position.allFinite() || !velocity.allFinite() ||
      !acceleration.allFinite()) {
    return Status::InvalidGoal;
  }
  Copy(position, _brakeInput.current_position);
  Copy(velocity, _brakeInput.current_velocity);
  Copy(acceleration, _brakeInput.current_acceleration);
  ruckig::Result const result = _brake.calculate(_brakeInput, _brakeTrajectory);
  if (result != ruckig::Result::Working && result != ruckig::Result::Finished) {
    return Status::PlanningFailed;
  }
  // Each axis holds its rest position once its own brake ends.
  _brakeTrajectory.at_time(_brakeTrajectory.get_duration(), _position, _velocity, _acceleration);
  stop = Eigen::Map<Eigen::VectorXd const>(_position.data(), dofs);
  return Status::Ok;
}

void RuckigPlanner::Sample(
    double time,
    Eigen::Ref<Eigen::VectorXd> position,
    Eigen::Ref<Eigen::VectorXd> velocity,
    Eigen::Ref<Eigen::VectorXd> acceleration) const {
  _trajectory.at_time(std::max(0.0, time - _startTime), _position, _velocity, _acceleration);
  position = Eigen::Map<Eigen::VectorXd const>(_position.data(), Dofs());
  velocity = Eigen::Map<Eigen::VectorXd const>(_velocity.data(), Dofs());
  acceleration = Eigen::Map<Eigen::VectorXd const>(_acceleration.data(), Dofs());
}

} // namespace superdex::control::detail
