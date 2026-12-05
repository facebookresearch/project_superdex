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

#include <superdex/control/reference.h>
#include <superdex/control/trajectory_filter.h>

#include <Eigen/Core>

#include <memory>

namespace superdex::control {

namespace detail {
class RuckigPlanner;
} // namespace detail

/* @brief Per-axis limits. Translation axes are those of the filter's limit frame (the model root
 * unless the filter was created with another one, see PoseTrajectoryFilter::Create); rotation axes
 * are those of the orientation at plan time (the rotation-vector coordinates of the plan).
 *
 * When every axis's velocity, acceleration, and jerk limits are proportional to each other's, a
 * goal reached from rest is a straight line in position and a rotation about one axis. Otherwise
 * translation and rotation still finish together but the path bends. The defaults match the shipped
 * FR3 teleop spec, whose angular velocity and acceleration are capped at the FR3's Cartesian limits
 * and so are not proportional to the linear ones. */
struct PoseTrajectoryFilterConfig {
  Eigen::Vector3d maxLinearVelocity = Eigen::Vector3d::Constant(1.0); /* [m/s] */
  Eigen::Vector3d maxLinearAcceleration = Eigen::Vector3d::Constant(5.0); /* [m/s^2] */
  Eigen::Vector3d maxLinearJerk = Eigen::Vector3d::Constant(200.0); /* [m/s^3] */
  Eigen::Vector3d maxAngularVelocity = Eigen::Vector3d::Constant(2.5); /* [rad/s] */
  Eigen::Vector3d maxAngularAcceleration = Eigen::Vector3d::Constant(17.0); /* [rad/s^2] */
  Eigen::Vector3d maxAngularJerk = Eigen::Vector3d::Constant(16.0 / 3.0 * 200.0); /* [rad/s^3] */
};

/* @brief Everything needed to rebuild one pose trajectory offline with the filter limits. */
struct PosePlanRecord {
  TrajectoryId id;
  double startTime = 0.0;
  double duration = 0.0;
  pinocchio::SE3 startPose = pinocchio::SE3::Identity();
  Vector6d startTwist = Vector6d::Zero();
  Vector6d startAcceleration = Vector6d::Zero();
  pinocchio::SE3 targetPose = pinocchio::SE3::Identity();
};

/* @brief Time-optimal, jerk-limited SE(3) trajectories toward pose goals.
 *
 * Each plan is one six-axis Ruckig trajectory over [p; theta], where theta = Log(R_start^T R) is
 * the rotation vector relative to the orientation at plan time. All six axes finish together, so
 * rotation and translation always take the same time. At plan time theta is zero, where the
 * rotation-vector rates equal the body angular velocity and acceleration, so replanning while
 * moving keeps the twist and acceleration continuous. */
class PoseTrajectoryFilter final
    : public TrajectoryFilter<pinocchio::SE3, FrameReference, PosePlanRecord> {
 public:
  /* @brief Returns null when a limit is not finite and positive. */
  [[nodiscard]] static std::unique_ptr<PoseTrajectoryFilter> Create(
      PoseTrajectoryFilterConfig const& config);
  /* @brief As above, with the translation limits acting along the axes of the limit frame, whose
   * orientation in the model root is limitFrame (e.g. the arm base when the root is elsewhere).
   * Goals, samples, and plan records stay in the model root frame. The identity behaves exactly
   * like the overload above. Returns null when limitFrame is not a rotation. */
  [[nodiscard]] static std::unique_ptr<PoseTrajectoryFilter> Create(
      PoseTrajectoryFilterConfig const& config,
      Eigen::Matrix3d const& limitFrame);
  /* @brief True when matrix is a rotation (orthonormal within 1e-9, determinant +1). */
  [[nodiscard]] static bool IsRotation(Eigen::Matrix3d const& matrix);
  /* @brief True when every limit is finite and positive. Allocation-free. */
  [[nodiscard]] static bool IsValid(PoseTrajectoryFilterConfig const& config);
  ~PoseTrajectoryFilter() override;

  void Reset(FrameReference const& current, double time) override;
  /* @brief Replaces the limits for the next goal; the active trajectory keeps its limits. Returns
   * InvalidConfig and changes nothing when a limit is invalid. Real-time safe. */
  [[nodiscard]] Status SetLimits(PoseTrajectoryFilterConfig const& config);
  [[nodiscard]] Status SetGoal(pinocchio::SE3 const& target, double time) override;
  void Sample(double time, FrameReference& out) const override;
  /* @brief Writes to stop the stop pose at time: where the reference would come to rest if it
   * started braking now. It brakes in the coordinates a goal set now would be planned in (the
   * translation along the limit frame's axes, the rotation vector relative to the orientation now),
   * each of the six axes on its own as fast as the acceleration and jerk limits for the next goal
   * allow. Delta actions anchor here rather than at the active goal. Allocation-free;
   * PlanningFailed if the brake can't be planned. */
  [[nodiscard]] Status StopPose(double time, pinocchio::SE3& stop) const;
  [[nodiscard]] PosePlanRecord const& ActivePlan() const override {
    return _plan;
  }

 private:
  PoseTrajectoryFilter(PoseTrajectoryFilterConfig const& config, Eigen::Matrix3d const& limitFrame);
  [[nodiscard]] Status Plan(FrameReference const& start, pinocchio::SE3 const& target, double time);
  /* Pose and world-aligned twist at time, without the acceleration. */
  void SamplePoseAndTwist(double time, pinocchio::SE3& pose, Vector6d& twist) const;
  /* The planner coordinates of a plan starting from start (see Plan): position, rates and
   * accelerations. */
  void StartCoordinates(
      FrameReference const& start,
      Vector6d& position,
      Vector6d& velocity,
      Vector6d& acceleration) const;

  std::unique_ptr<detail::RuckigPlanner> _planner;
  /* The limit frame's orientation in the model root; only used when _rotated, so the identity is
   * exact. */
  Eigen::Matrix3d _limitFrame = Eigen::Matrix3d::Identity();
  bool _rotated = false;
  TrajectoryIdGenerator _ids;
  PosePlanRecord _plan;
  FrameReference _scratch;
  mutable Vector6d _coordinates = Vector6d::Zero();
  mutable Vector6d _rates = Vector6d::Zero();
  mutable Vector6d _accelerations = Vector6d::Zero();
  mutable FrameReference _stopScratch;
  mutable Vector6d _stopPosition = Vector6d::Zero();
  mutable Vector6d _stopVelocity = Vector6d::Zero();
  mutable Vector6d _stopAcceleration = Vector6d::Zero();
  mutable Vector6d _stopCoordinates = Vector6d::Zero();
};

} // namespace superdex::control
