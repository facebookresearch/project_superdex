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

#include <superdex/control/status.h>

#include <ruckig/ruckig.hpp>

#include <Eigen/Core>

#include <vector>

namespace superdex::control::detail {

struct KinematicLimits {
  Eigen::VectorXd maxVelocity;
  Eigen::VectorXd maxAcceleration;
  Eigen::VectorXd maxJerk;
};

/* True when every limit has dofs finite, positive entries. Allocation-free. */
[[nodiscard]] bool IsValid(
    Eigen::Ref<Eigen::VectorXd const> maxVelocity,
    Eigen::Ref<Eigen::VectorXd const> maxAcceleration,
    Eigen::Ref<Eigen::VectorXd const> maxJerk,
    Eigen::Index dofs);

/* @brief Time-optimal, jerk-limited trajectory in R^n from an arbitrary state to rest at a target.
 * Axes are phase-synchronized (a straight line) when possible and otherwise time-synchronized, so
 * all axes always finish together. Memory is allocated only in the constructor. */
class RuckigPlanner {
 public:
  explicit RuckigPlanner(KinematicLimits const& limits);

  /* @brief Replaces the limits for the next plan; the active trajectory is kept. The limits must be
   * valid (see IsValid). Allocation-free. */
  void SetLimits(
      Eigen::Ref<Eigen::VectorXd const> maxVelocity,
      Eigen::Ref<Eigen::VectorXd const> maxAcceleration,
      Eigen::Ref<Eigen::VectorXd const> maxJerk);

  /* @brief Plans from the given state at time to rest at target. On failure the previous
   * trajectory is kept. */
  [[nodiscard]] Status Plan(
      Eigen::Ref<Eigen::VectorXd const> position,
      Eigen::Ref<Eigen::VectorXd const> velocity,
      Eigen::Ref<Eigen::VectorXd const> acceleration,
      Eigen::Ref<Eigen::VectorXd const> target,
      double time);

  /* @brief Writes to stop where each axis comes to rest if it brakes now from the given state: a
   * velocity-interface plan per axis to zero velocity and acceleration under the acceleration and
   * jerk limits, each axis on its own (no synchronization). The velocity limit plays no part.
   * Allocation-free; InvalidGoal on non-finite or wrongly sized input. */
  [[nodiscard]] Status Stop(
      Eigen::Ref<Eigen::VectorXd const> position,
      Eigen::Ref<Eigen::VectorXd const> velocity,
      Eigen::Ref<Eigen::VectorXd const> acceleration,
      Eigen::Ref<Eigen::VectorXd> stop) const;

  /* @brief Writes the trajectory state at time. Every output must have Dofs() entries. */
  void Sample(
      double time,
      Eigen::Ref<Eigen::VectorXd> position,
      Eigen::Ref<Eigen::VectorXd> velocity,
      Eigen::Ref<Eigen::VectorXd> acceleration) const;

  [[nodiscard]] Eigen::Index Dofs() const {
    return static_cast<Eigen::Index>(_position.size());
  }
  [[nodiscard]] double StartTime() const {
    return _startTime;
  }
  [[nodiscard]] double Duration() const {
    return _trajectory.get_duration();
  }

 private:
  ruckig::Ruckig<ruckig::DynamicDOFs> _ruckig;
  ruckig::InputParameter<ruckig::DynamicDOFs> _input;
  ruckig::Trajectory<ruckig::DynamicDOFs> _trajectory;
  ruckig::Trajectory<ruckig::DynamicDOFs> _candidate;
  /* The braking plan of Stop: the same limits, the velocity interface, no synchronization. */
  mutable ruckig::Ruckig<ruckig::DynamicDOFs> _brake;
  mutable ruckig::InputParameter<ruckig::DynamicDOFs> _brakeInput;
  mutable ruckig::Trajectory<ruckig::DynamicDOFs> _brakeTrajectory;
  double _startTime = 0.0;
  mutable std::vector<double> _position;
  mutable std::vector<double> _velocity;
  mutable std::vector<double> _acceleration;
};

} // namespace superdex::control::detail
