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

#include <superdex/control/controller_log.h>

#include <Eigen/Geometry>

#include <array>
#include <cstdio>

namespace superdex::control {
namespace {

void AppendNumber(std::string& out, double value) {
  std::array<char, 32> buffer{};
  std::snprintf(buffer.data(), buffer.size(), "%.17g", value);
  out += buffer.data();
}

template <typename Vector>
void AppendArray(std::string& out, Vector const& values) {
  out += '[';
  for (Eigen::Index index = 0; index < values.size(); ++index) {
    if (index > 0) {
      out += ',';
    }
    AppendNumber(out, values[index]);
  }
  out += ']';
}

void AppendPose(std::string& out, pinocchio::SE3 const& pose) {
  Eigen::Quaterniond const rotation(pose.rotation());
  out += "{\"p\":";
  AppendArray(out, pose.translation());
  out += ",\"q\":";
  AppendArray(out, Eigen::Vector4d{rotation.x(), rotation.y(), rotation.z(), rotation.w()});
  out += '}';
}

JointPlanRecord JointPlanPrototype(Eigen::Index joints) {
  JointPlanRecord record;
  record.startPosition.setZero(joints);
  record.startVelocity.setZero(joints);
  record.startAcceleration.setZero(joints);
  record.targetPosition.setZero(joints);
  return record;
}

JointReferenceRecord JointReferencePrototype(Eigen::Index joints) {
  JointReferenceRecord record;
  record.reference.position.setZero(joints);
  record.reference.velocity.setZero(joints);
  record.reference.acceleration.setZero(joints);
  return record;
}

} // namespace

ControllerLog::ControllerLog(size_t capacity, Eigen::Index jointCount)
    : _enabled(capacity > 0),
      _jointPlans(capacity, JointPlanPrototype(jointCount)),
      _posePlans(capacity, PosePlanRecord{}),
      _jointReferences(capacity, JointReferencePrototype(jointCount)),
      _frameReferences(capacity, FrameReferenceRecord{}),
      _commands(capacity, RobotCommand{jointCount}) {}

template <typename Record>
void ControllerLog::PushTo(SpscQueue<Record>& queue, Record const& record) {
  if (_enabled && !queue.TryPush(record)) {
    _dropped.fetch_add(1, std::memory_order_relaxed);
  }
}

void ControllerLog::Push(JointPlanRecord const& record) {
  PushTo(_jointPlans, record);
}

void ControllerLog::Push(PosePlanRecord const& record) {
  PushTo(_posePlans, record);
}

void ControllerLog::Push(JointReferenceRecord const& record) {
  PushTo(_jointReferences, record);
}

void ControllerLog::Push(FrameReferenceRecord const& record) {
  PushTo(_frameReferences, record);
}

void ControllerLog::Push(RobotCommand const& record) {
  PushTo(_commands, record);
}

std::string SerializePosePlanRecord(PosePlanRecord const& plan) {
  std::string out = R"({"id":")" + plan.id.ToString() + R"(","start_time":)";
  AppendNumber(out, plan.startTime);
  out += ",\"duration\":";
  AppendNumber(out, plan.duration);
  out += ",\"start_pose\":";
  AppendPose(out, plan.startPose);
  out += ",\"start_twist\":";
  AppendArray(out, plan.startTwist);
  out += ",\"start_acceleration\":";
  AppendArray(out, plan.startAcceleration);
  out += ",\"target_pose\":";
  AppendPose(out, plan.targetPose);
  out += '}';
  return out;
}

} // namespace superdex::control
