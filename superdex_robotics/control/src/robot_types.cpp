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

#include <superdex/control/robot_types.h>

namespace superdex::control {

RobotCommand::RobotCommand(Eigen::Index jointCount)
    : position(Eigen::VectorXd::Zero(jointCount)),
      velocity(Eigen::VectorXd::Zero(jointCount)),
      acceleration(Eigen::VectorXd::Zero(jointCount)),
      effort(Eigen::VectorXd::Zero(jointCount)),
      stiffness(Eigen::VectorXd::Zero(jointCount)),
      damping(Eigen::VectorXd::Zero(jointCount)) {}

void RobotCommand::SetZero() {
  time = 0.0;
  position.setZero();
  velocity.setZero();
  acceleration.setZero();
  effort.setZero();
  stiffness.setZero();
  damping.setZero();
  trajectoryIds.fill(TrajectoryId{});
  trajectoryCount = 0;
}

bool RobotCommand::AddTrajectoryId(TrajectoryId id) {
  if (trajectoryCount >= kMaxTrajectoriesPerCommand) {
    return false;
  }
  trajectoryIds[trajectoryCount++] = id;
  return true;
}

bool ComputeAppliedEffort(
    RobotCommand const& command,
    Eigen::Ref<Eigen::VectorXd const> q,
    Eigen::Ref<Eigen::VectorXd const> dq,
    Eigen::Ref<Eigen::VectorXd> out) {
  Eigen::Index const size = out.size();
  for (Eigen::Index other :
       {q.size(),
        dq.size(),
        command.effort.size(),
        command.stiffness.size(),
        command.position.size(),
        command.damping.size(),
        command.velocity.size()}) {
    if (other != size) {
      return false;
    }
  }
  out = command.effort + command.stiffness.cwiseProduct(command.position - q) +
      command.damping.cwiseProduct(command.velocity - dq);
  return true;
}

} // namespace superdex::control
