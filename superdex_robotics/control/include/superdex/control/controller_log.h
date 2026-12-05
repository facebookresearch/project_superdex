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

#include <superdex/control/joint_trajectory_filter.h>
#include <superdex/control/pose_trajectory_filter.h>
#include <superdex/control/reference.h>
#include <superdex/control/robot_types.h>
#include <superdex/control/spsc_queue.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace superdex::control {

/* @brief One sampled frame reference of an operational-space task. */
struct FrameReferenceRecord {
  double time = 0.0;
  int32_t task = 0;
  FrameReference reference;
};

/* @brief One sampled joint reference. */
struct JointReferenceRecord {
  double time = 0.0;
  JointReference reference;
};

/* @brief Log records produced on the control thread and drained elsewhere.
 *
 * Each plan is logged once (its record reproduces the full trajectory with the filter limits);
 * every tick logs the sampled references and the executed command, all tagged with trajectory IDs.
 * Pushes are allocation-free; a full queue drops the record and counts it. Capacity zero disables
 * logging. */
class ControllerLog {
 public:
  ControllerLog(size_t capacity, Eigen::Index jointCount);

  [[nodiscard]] bool Enabled() const {
    return _enabled;
  }

  void Push(JointPlanRecord const& record);
  void Push(PosePlanRecord const& record);
  void Push(JointReferenceRecord const& record);
  void Push(FrameReferenceRecord const& record);
  void Push(RobotCommand const& record);

  /* Consumer side; call from one non-real-time thread. */
  SpscQueue<JointPlanRecord>& JointPlans() {
    return _jointPlans;
  }
  SpscQueue<PosePlanRecord>& PosePlans() {
    return _posePlans;
  }
  SpscQueue<JointReferenceRecord>& JointReferences() {
    return _jointReferences;
  }
  SpscQueue<FrameReferenceRecord>& FrameReferences() {
    return _frameReferences;
  }
  SpscQueue<RobotCommand>& Commands() {
    return _commands;
  }
  [[nodiscard]] uint64_t DroppedCount() const {
    return _dropped.load(std::memory_order_relaxed);
  }

 private:
  template <typename Record>
  void PushTo(SpscQueue<Record>& queue, Record const& record);

  bool _enabled;
  SpscQueue<JointPlanRecord> _jointPlans;
  SpscQueue<PosePlanRecord> _posePlans;
  SpscQueue<JointReferenceRecord> _jointReferences;
  SpscQueue<FrameReferenceRecord> _frameReferences;
  SpscQueue<RobotCommand> _commands;
  std::atomic<uint64_t> _dropped{0};
};

/* @brief plan as one line of JSON: {"id", "start_time", "duration", "start_pose", "start_twist",
 * "start_acceleration", "target_pose"}, poses as {"p": [x, y, z], "q": [x, y, z, w]}, every number
 * printed round-trip exact. Hosts publish plans in this form, so their records compare directly. */
[[nodiscard]] std::string SerializePosePlanRecord(PosePlanRecord const& plan);

} // namespace superdex::control
