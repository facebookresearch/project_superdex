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
#include <superdex/control/trajectory_id.h>

namespace superdex::control {

/* @brief Turns discrete goals into a smooth, time-optimal reference.
 *
 * SetGoal plans a new trajectory that starts from the current reference state at the given time,
 * so replanning mid-motion keeps position, velocity, and acceleration continuous. Sample reads the
 * active trajectory. Every method is allocation-free and runs on the control thread; adapters that
 * receive goals on another thread buffer them and call SetGoal from the control loop, which keeps
 * the planning time identical in simulation and on hardware.
 *
 * PlanRecord is the compact description of a plan that, with the filter limits, reproduces the
 * whole trajectory offline; controllers log it once per plan. */
template <typename Goal, typename Reference, typename PlanRecord>
class TrajectoryFilter {
 public:
  virtual ~TrajectoryFilter() = default;

  /* @brief Holds (or smoothly brakes to) the given reference, starting at time. */
  virtual void Reset(Reference const& current, double time) = 0;

  /* @brief Plans toward goal from the reference state at time. On failure the active trajectory is
   * kept and PlanningFailed or InvalidGoal is returned. */
  [[nodiscard]] virtual Status SetGoal(Goal const& goal, double time) = 0;

  /* @brief Reference at time; times before the active plan start return its initial state.
   * Resizes out to the filter's dimension, which allocates only when out has another size. */
  virtual void Sample(double time, Reference& out) const = 0;

  [[nodiscard]] virtual PlanRecord const& ActivePlan() const = 0;
};

} // namespace superdex::control
