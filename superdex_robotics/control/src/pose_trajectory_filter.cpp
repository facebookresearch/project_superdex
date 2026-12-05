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

#include <superdex/control/pose_trajectory_filter.h>

#include "ruckig_planner.h"

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/explog.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

namespace superdex::control {
namespace {

/* Central-difference step for the angular acceleration of the sampled reference. The trajectory is
 * piecewise cubic, so the error is O(jerk * h^2) and negligible at this step. */
constexpr double kDifferenceStep = 1e-5;

Vector6d Stack(Eigen::Vector3d const& linear, Eigen::Vector3d const& angular) {
  Vector6d value;
  value << linear, angular;
  return value;
}

detail::KinematicLimits ToLimits(PoseTrajectoryFilterConfig const& config) {
  return {
      .maxVelocity = Stack(config.maxLinearVelocity, config.maxAngularVelocity),
      .maxAcceleration = Stack(config.maxLinearAcceleration, config.maxAngularAcceleration),
      .maxJerk = Stack(config.maxLinearJerk, config.maxAngularJerk)};
}

bool IsValidPose(pinocchio::SE3 const& pose) {
  Eigen::Matrix3d const& rotation = pose.rotation();
  return pose.translation().allFinite() && rotation.allFinite() &&
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() <= 1e-6 &&
      rotation.determinant() > 0.0;
}

} // namespace

std::unique_ptr<PoseTrajectoryFilter> PoseTrajectoryFilter::Create(
    PoseTrajectoryFilterConfig const& config) {
  return Create(config, Eigen::Matrix3d::Identity());
}

std::unique_ptr<PoseTrajectoryFilter> PoseTrajectoryFilter::Create(
    PoseTrajectoryFilterConfig const& config,
    Eigen::Matrix3d const& limitFrame) {
  if (!IsValid(config) || !IsRotation(limitFrame)) {
    return nullptr;
  }
  return std::unique_ptr<PoseTrajectoryFilter>(new PoseTrajectoryFilter(config, limitFrame));
}

bool PoseTrajectoryFilter::IsRotation(Eigen::Matrix3d const& matrix) {
  return matrix.allFinite() &&
      (matrix.transpose() * matrix - Eigen::Matrix3d::Identity()).norm() <= 1e-9 &&
      matrix.determinant() > 0.0;
}

bool PoseTrajectoryFilter::IsValid(PoseTrajectoryFilterConfig const& config) {
  return detail::IsValid(
      Stack(config.maxLinearVelocity, config.maxAngularVelocity),
      Stack(config.maxLinearAcceleration, config.maxAngularAcceleration),
      Stack(config.maxLinearJerk, config.maxAngularJerk),
      6);
}

Status PoseTrajectoryFilter::SetLimits(PoseTrajectoryFilterConfig const& config) {
  if (!IsValid(config)) {
    return Status::InvalidConfig;
  }
  _planner->SetLimits(
      Stack(config.maxLinearVelocity, config.maxAngularVelocity),
      Stack(config.maxLinearAcceleration, config.maxAngularAcceleration),
      Stack(config.maxLinearJerk, config.maxAngularJerk));
  return Status::Ok;
}

PoseTrajectoryFilter::PoseTrajectoryFilter(
    PoseTrajectoryFilterConfig const& config,
    Eigen::Matrix3d const& limitFrame)
    : _planner(std::make_unique<detail::RuckigPlanner>(ToLimits(config))),
      _limitFrame(limitFrame),
      _rotated(limitFrame != Eigen::Matrix3d::Identity()) {}

PoseTrajectoryFilter::~PoseTrajectoryFilter() = default;

void PoseTrajectoryFilter::Reset(FrameReference const& current, double time) {
  // Braking to the current pose cannot fail for a valid pose; an invalid one leaves the previous
  // plan active, which the controller's state validation reports.
  (void)Plan(current, current.pose, time);
}

Status PoseTrajectoryFilter::SetGoal(pinocchio::SE3 const& target, double time) {
  Sample(time, _scratch);
  return Plan(_scratch, target, time);
}

Status
PoseTrajectoryFilter::Plan(FrameReference const& start, pinocchio::SE3 const& target, double time) {
  if (!IsValidPose(start.pose) || !IsValidPose(target) || !start.twist.allFinite() ||
      !start.acceleration.allFinite()) {
    return Status::InvalidGoal;
  }
  Vector6d position;
  Vector6d velocity;
  Vector6d acceleration;
  StartCoordinates(start, position, velocity, acceleration);
  Vector6d goal;
  goal
      << (_rotated ? Eigen::Vector3d(_limitFrame.transpose() * target.translation())
                   : target.translation()),
      pinocchio::log3(start.pose.rotation().transpose() * target.rotation());

  Status const status = _planner->Plan(position, velocity, acceleration, goal, time);
  if (status != Status::Ok) {
    return status;
  }
  _plan.id = _ids.Next();
  _plan.startTime = time;
  _plan.duration = _planner->Duration();
  _plan.startPose = start.pose;
  _plan.startTwist = start.twist;
  _plan.startAcceleration = start.acceleration;
  _plan.targetPose = target;
  return Status::Ok;
}

void PoseTrajectoryFilter::StartCoordinates(
    FrameReference const& start,
    Vector6d& position,
    Vector6d& velocity,
    Vector6d& acceleration) const {
  Eigen::Matrix3d const& startRotation = start.pose.rotation();
  // At theta = 0 the right Jacobian of exp is the identity, so the rotation-vector rates are the
  // body angular velocity and acceleration: omega_b = R^T omega, and d(omega_b)/dt = R^T alpha
  // because omega_b x omega_b = 0.
  position << start.pose.translation(), Eigen::Vector3d::Zero();
  velocity << start.twist.head<3>(), startRotation.transpose() * start.twist.tail<3>();
  acceleration << start.acceleration.head<3>(),
      startRotation.transpose() * start.acceleration.tail<3>();
  if (_rotated) {
    // Translation coordinates along the limit frame's axes.
    Eigen::Matrix3d const frameFromRoot = _limitFrame.transpose();
    position.head<3>() = frameFromRoot * start.pose.translation();
    velocity.head<3>() = frameFromRoot * start.twist.head<3>();
    acceleration.head<3>() = frameFromRoot * start.acceleration.head<3>();
  }
}

Status PoseTrajectoryFilter::StopPose(double time, pinocchio::SE3& stop) const {
  Sample(time, _stopScratch);
  StartCoordinates(_stopScratch, _stopPosition, _stopVelocity, _stopAcceleration);
  Status const status =
      _planner->Stop(_stopPosition, _stopVelocity, _stopAcceleration, _stopCoordinates);
  if (status != Status::Ok) {
    return status;
  }
  stop.translation() = _rotated ? Eigen::Vector3d(_limitFrame * _stopCoordinates.head<3>())
                                : Eigen::Vector3d(_stopCoordinates.head<3>());
  stop.rotation() =
      _stopScratch.pose.rotation() * pinocchio::exp3(Eigen::Vector3d(_stopCoordinates.tail<3>()));
  return Status::Ok;
}

void PoseTrajectoryFilter::SamplePoseAndTwist(double time, pinocchio::SE3& pose, Vector6d& twist)
    const {
  _planner->Sample(time, _coordinates, _rates, _accelerations);
  Eigen::Vector3d const theta = _coordinates.tail<3>();
  Eigen::Matrix3d rightJacobian;
  pinocchio::Jexp3(theta, rightJacobian);
  if (_rotated) {
    pose.translation() = _limitFrame * _coordinates.head<3>();
    twist.head<3>() = _limitFrame * _rates.head<3>();
  } else {
    pose.translation() = _coordinates.head<3>();
    twist.head<3>() = _rates.head<3>();
  }
  pose.rotation() = _plan.startPose.rotation() * pinocchio::exp3(theta);
  twist.tail<3>() = pose.rotation() * (rightJacobian * _rates.tail<3>());
}

void PoseTrajectoryFilter::Sample(double time, FrameReference& out) const {
  SamplePoseAndTwist(time, out.pose, out.twist);
  out.acceleration.head<3>() =
      _rotated ? Eigen::Vector3d(_limitFrame * _accelerations.head<3>()) : _accelerations.head<3>();
  // Angular acceleration also contains d(J_r)/dt * theta_dot, which has no compact closed form, so
  // differentiate the world angular velocity. Within one step of the plan start the stencil must
  // not sample before the start, so it switches to second-order forward differences; a first-order
  // one would err by jerk * h right after every retarget.
  pinocchio::SE3 unusedPose;
  Vector6d twistNext;
  Vector6d twistLast;
  if (time - kDifferenceStep >= _plan.startTime) {
    SamplePoseAndTwist(time - kDifferenceStep, unusedPose, twistNext);
    SamplePoseAndTwist(time + kDifferenceStep, unusedPose, twistLast);
    out.acceleration.tail<3>() =
        (twistLast.tail<3>() - twistNext.tail<3>()) / (2.0 * kDifferenceStep);
  } else {
    SamplePoseAndTwist(time + kDifferenceStep, unusedPose, twistNext);
    SamplePoseAndTwist(time + 2.0 * kDifferenceStep, unusedPose, twistLast);
    out.acceleration.tail<3>() =
        (4.0 * twistNext.tail<3>() - 3.0 * out.twist.tail<3>() - twistLast.tail<3>()) /
        (2.0 * kDifferenceStep);
  }
  out.trajectoryId = _plan.id;
}

} // namespace superdex::control
