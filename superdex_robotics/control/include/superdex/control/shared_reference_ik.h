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

#include <superdex/control/controller_setup.h>
#include <superdex/control/ik_reference.h>
#include <superdex/control/shared_reference.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/se3.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace superdex::control {

/* @brief One arm of a SharedReferenceIk: its joints, the channel's joints of that arm, are the
 * model's controlled joints [firstJoint, firstJoint + joints); task is its IK task. */
struct SharedReferenceIkArm {
  int32_t firstJoint = 0;
  int32_t task = 0;
};

struct SharedReferenceIkDiagnostics {
  /* Steps taken, steps that waited for every arm to hold before the first solve, and solves. */
  uint64_t steps = 0;
  uint64_t waiting = 0;
  uint64_t solves = 0;
  /* Solves that restarted the IK's command state (an arm not chained). */
  uint64_t restarts = 0;
  /* Solves the IK found infeasible (a joint without an admissible jerk brakes; the segments are
   * published), and solves whose segments could not be built (nothing published). */
  uint64_t infeasibleSolves = 0;
  uint64_t buildFailures = 0;
  std::array<SharedArmLink, kSharedReferenceMaxArms> links{};
  /* Wall time of the last Step's IK update [s]. */
  double solveSeconds = 0.0;
};

/* @brief One jerk DiffIk for several arms whose control loops follow it through a
 * SharedReferenceChannel: the arms' tasks, joints and collision rows in one problem, so rows
 * between the arms move both. Each Step solves the segment that starts at startNs (call it a lead
 * before startNs, on a grid of the channel's period) and publishes every arm's share in one commit,
 * so the arms get all of a solve or none of it.
 *
 * The command state is the IK's own and continues exactly from segment to segment. When an arm does
 * not follow the last segment (a missed deadline, a refusal, a restart of either side) the command
 * state restarts from where the arm will be (SharedReferencePublisher::Predict); an arm that is
 * lost or moving along a segment the solver does not know is frozen at its last reported position
 * with its joints locked in the solve, so it stays collision geometry that rows move the other arms
 * away from, and is not published to. The first solve waits for every arm to hold, and starts from
 * their holds; goals set before it apply from it.
 *
 * The measured state the solve uses (measured collision rows, re-anchoring, the tracking monitor)
 * is each arm's newest report predicted to startNs (q + dq tau + ddq_ref tau^2 / 2), and the
 * passive joints' given state predicted the same way without acceleration. Allocation-free after
 * Create, one thread. */
class SharedReferenceIk {
 public:
  /* @brief setup: a joint-space spec with a jerk-formulation ik, bound to the model (one task frame
   * per arm, its collision geometry); its control law is unused. The IK's clock is seconds since
   * epochNs. Returns null and sets error when they do not fit the channel: arms that do not cover
   * the controlled joints once or share a task, an ik solve period other than the channel's, or a
   * finite reanchor_threshold (re-anchoring every joint would refuse every arm's next segment). */
  [[nodiscard]] static std::unique_ptr<SharedReferenceIk> Create(
      ControllerSetup const& setup,
      std::vector<SharedReferenceIkArm> const& arms,
      SharedReferenceChannel& channel,
      SharedReferencePublisherConfig const& publisherConfig,
      int64_t epochNs,
      std::string& error);
  ~SharedReferenceIk();
  SharedReferenceIk(SharedReferenceIk const&) = delete;
  SharedReferenceIk& operator=(SharedReferenceIk const&) = delete;
  SharedReferenceIk(SharedReferenceIk&&) = delete;
  SharedReferenceIk& operator=(SharedReferenceIk&&) = delete;

  /* @brief A pose goal for arm's task in the model root frame, received at nowNs. */
  [[nodiscard]] Status SetTaskGoal(int32_t arm, pinocchio::SE3 const& pose, int64_t nowNs);

  /* @brief Solves and publishes the segments starting at startNs. passive{Position,Velocity}: the
   * model's passive joints measured at passiveNs. Returns InvalidState when a size does not fit;
   * an IK failure is reported by Ik().IkStatus() (its segment is published). */
  [[nodiscard]] Status Step(
      int64_t startNs,
      Eigen::Ref<Eigen::VectorXd const> passivePosition,
      Eigen::Ref<Eigen::VectorXd const> passiveVelocity,
      int64_t passiveNs);

  [[nodiscard]] IkReferenceGenerator const& Ik() const;
  [[nodiscard]] RobotModel const& Model() const;
  [[nodiscard]] SharedReferencePublisher const& Publisher() const;
  [[nodiscard]] SharedReferenceIkDiagnostics const& Diagnostics() const;
  /* @brief arm's newest report, as of the last Step. */
  [[nodiscard]] SharedArmState const& ArmState(int32_t arm) const;

 private:
  struct Impl;
  explicit SharedReferenceIk(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::control
