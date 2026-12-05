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

#include <superdex/control/detail/pinocchio_warnings.h>
#include <superdex/control/trajectory_id.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/se3.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Core>

namespace superdex::control {

using Vector6d = Eigen::Matrix<double, 6, 1>;

/* @brief A sampled joint-space reference. */
struct JointReference {
  Eigen::VectorXd position;
  Eigen::VectorXd velocity;
  Eigen::VectorXd acceleration;
  TrajectoryId trajectoryId;
};

/* @brief A sampled frame reference in the model root frame. Twist and acceleration are
 * [linear; angular], world-aligned at the frame origin (LOCAL_WORLD_ALIGNED). */
struct FrameReference {
  pinocchio::SE3 pose = pinocchio::SE3::Identity();
  Vector6d twist = Vector6d::Zero();
  Vector6d acceleration = Vector6d::Zero();
  TrajectoryId trajectoryId;
};

} // namespace superdex::control
