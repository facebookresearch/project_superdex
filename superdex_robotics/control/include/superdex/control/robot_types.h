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

#include <superdex/control/trajectory_id.h>

#include <Eigen/Core>

#include <array>
#include <cstdint>

namespace superdex::control {

/* @brief Measured robot state for one control tick. Vectors follow the robot model's
 * controlled-joint and passive-joint orders. */
struct RobotState {
  /* Controller clock [s]; monotonic, shared by trajectory sampling and commands. */
  double time = 0.0;
  Eigen::VectorXd q;
  Eigen::VectorXd dq;
  /* Joints that are measured and modeled but not commanded, e.g. a hand under an arm controller. */
  Eigen::VectorXd qPassive;
  Eigen::VectorXd dqPassive;
};

/* @brief Which RobotCommand fields a controller produces. Adapters check at configuration time
 * that the hardware or simulator can realize the mode. */
enum class CommandMode : uint8_t {
  /* stiffness = damping = 0; effort is the complete commanded torque. */
  Effort,
  /* effort is a feed-forward torque; the actuator closes stiffness/damping around position and
   * velocity at its own servo rate. */
  Impedance,
  /* Only position is meaningful. */
  Position,
};

inline constexpr int32_t kMaxTrajectoriesPerCommand = 4;

/* @brief Per-joint command in the controlled-joint order.
 *
 * Every consumer applies the same law:
 *   tau = effort + stiffness .* (position - q) + damping .* (velocity - dq)
 * Zero stiffness makes position unused; zero damping makes velocity unused.
 * acceleration is the controller's predicted joint acceleration and is informational. */
struct RobotCommand {
  RobotCommand() = default;
  explicit RobotCommand(Eigen::Index jointCount);

  /* Zeroes every field and clears the trajectory IDs without reallocating. */
  void SetZero();

  /* Returns false when the command already references kMaxTrajectoriesPerCommand trajectories. */
  bool AddTrajectoryId(TrajectoryId id);

  /* Controller time [s] at which this command was computed. */
  double time = 0.0;
  Eigen::VectorXd position;
  Eigen::VectorXd velocity;
  Eigen::VectorXd acceleration;
  Eigen::VectorXd effort;
  Eigen::VectorXd stiffness;
  Eigen::VectorXd damping;
  /* Trajectories whose samples produced this command, one per tracked reference. */
  std::array<TrajectoryId, kMaxTrajectoriesPerCommand> trajectoryIds{};
  int32_t trajectoryCount = 0;
};

/* @brief Evaluates the RobotCommand torque law at the given joint state. Allocation-free.
 * @return false, leaving out unchanged, unless every vector in command, q, dq, and out has the same
 * size. */
bool ComputeAppliedEffort(
    RobotCommand const& command,
    Eigen::Ref<Eigen::VectorXd const> q,
    Eigen::Ref<Eigen::VectorXd const> dq,
    Eigen::Ref<Eigen::VectorXd> out);

} // namespace superdex::control
