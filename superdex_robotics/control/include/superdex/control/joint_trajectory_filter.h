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

struct JointTrajectoryFilterConfig {
  Eigen::VectorXd maxVelocity;
  Eigen::VectorXd maxAcceleration;
  Eigen::VectorXd maxJerk;
};

/* @brief Everything needed to rebuild one joint trajectory offline with the filter limits. */
struct JointPlanRecord {
  TrajectoryId id;
  double startTime = 0.0;
  double duration = 0.0;
  Eigen::VectorXd startPosition;
  Eigen::VectorXd startVelocity;
  Eigen::VectorXd startAcceleration;
  Eigen::VectorXd targetPosition;
};

/* @brief Time-optimal, jerk-limited joint trajectories (Ruckig) toward joint-position goals. Goals
 * from rest produce straight lines in joint space. */
class JointTrajectoryFilter final
    : public TrajectoryFilter<Eigen::VectorXd, JointReference, JointPlanRecord> {
 public:
  /* @brief Returns null when the limits are not finite and positive. */
  [[nodiscard]] static std::unique_ptr<JointTrajectoryFilter> Create(
      JointTrajectoryFilterConfig const& config);
  /* @brief True when every limit has dofs finite, positive entries. Allocation-free. */
  [[nodiscard]] static bool IsValid(JointTrajectoryFilterConfig const& config, Eigen::Index dofs);
  ~JointTrajectoryFilter() override;

  void Reset(JointReference const& current, double time) override;
  /* @brief Replaces the limits for the next goal; the active trajectory keeps its limits. Returns
   * InvalidConfig and changes nothing when a limit is invalid or sized differently. Real-time
   * safe. */
  [[nodiscard]] Status SetLimits(JointTrajectoryFilterConfig const& config);
  [[nodiscard]] Status SetGoal(Eigen::VectorXd const& targetPosition, double time) override;
  void Sample(double time, JointReference& out) const override;
  /* @brief Writes to stop the stop point at time: where the reference would come to rest if it
   * started braking now, each joint on its own as fast as the acceleration and jerk limits for the
   * next goal allow (a velocity-interface Ruckig plan to zero velocity and acceleration). Delta
   * actions anchor here rather than at the active goal. stop must have one entry per joint.
   * Allocation-free; InvalidGoal on a wrong size, PlanningFailed if the brake can't be planned. */
  [[nodiscard]] Status StopPosition(double time, Eigen::Ref<Eigen::VectorXd> stop) const;
  [[nodiscard]] JointPlanRecord const& ActivePlan() const override {
    return _plan;
  }

 private:
  explicit JointTrajectoryFilter(JointTrajectoryFilterConfig const& config);
  [[nodiscard]] Status
  Plan(JointReference const& start, Eigen::VectorXd const& target, double time);

  std::unique_ptr<detail::RuckigPlanner> _planner;
  TrajectoryIdGenerator _ids;
  JointPlanRecord _plan;
  mutable JointReference _scratch;
};

} // namespace superdex::control
