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

#include <superdex/control/robot_types.h>
#include <superdex/control/spsc_queue.h>
#include <superdex/control/status.h>
#include <superdex/control/trajectory_id.h>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::control {
namespace {

bool IsVersion4Uuid(std::string const& text) {
  auto isHex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
  if (text.size() != 36) {
    return false;
  }
  for (size_t index = 0; index < text.size(); ++index) {
    bool const isDash = index == 8 || index == 13 || index == 18 || index == 23;
    if (isDash ? text[index] != '-' : !isHex(text[index])) {
      return false;
    }
  }
  return text[14] == '4' && std::string_view{"89ab"}.find(text[19]) != std::string_view::npos;
}

TEST(RobotCommandTest, AppliedEffortIgnoresPositionAndVelocityWithoutGains) {
  RobotCommand command{2};
  command.effort << 1.0, -2.0;
  command.position << 10.0, 10.0;
  command.velocity << 5.0, 5.0;
  command.stiffness << 0.0, 3.0;
  command.damping << 0.0, 0.5;
  Eigen::Vector2d const q{0.0, 1.0};
  Eigen::Vector2d const dq{0.0, 1.0};

  Eigen::VectorXd applied(2);
  ASSERT_TRUE(ComputeAppliedEffort(command, q, dq, applied));

  Eigen::Vector2d const expected{1.0, -2.0 + 3.0 * (10.0 - 1.0) + 0.5 * (5.0 - 1.0)};
  EXPECT_TRUE(applied.isApprox(expected));
}

TEST(RobotCommandTest, AppliedEffortRejectsMismatchedSizes) {
  Eigen::VectorXd const q = Eigen::VectorXd::Zero(2);
  Eigen::VectorXd applied = Eigen::VectorXd::Constant(2, 7.0);
  EXPECT_FALSE(ComputeAppliedEffort(RobotCommand{}, q, q, applied));
  EXPECT_FALSE(ComputeAppliedEffort(RobotCommand{3}, q, q, applied));
  EXPECT_TRUE(applied.isApprox(Eigen::VectorXd::Constant(2, 7.0)));
}

TEST(RobotCommandTest, SetZeroClearsFieldsAndTrajectoryIdsWithoutReallocating) {
  RobotCommand command{2};
  command.time = 1.0;
  command.position.setConstant(1.0);
  command.velocity.setConstant(2.0);
  command.acceleration.setConstant(3.0);
  command.effort.setConstant(4.0);
  command.stiffness.setConstant(5.0);
  command.damping.setConstant(6.0);
  TrajectoryIdGenerator generator;
  ASSERT_TRUE(command.AddTrajectoryId(generator.Next()));
  ASSERT_TRUE(command.AddTrajectoryId(generator.Next()));

  std::array<double const*, 6> const data{
      command.position.data(),
      command.velocity.data(),
      command.acceleration.data(),
      command.effort.data(),
      command.stiffness.data(),
      command.damping.data()};

  command.SetZero();

  EXPECT_DOUBLE_EQ(command.time, 0.0);
  EXPECT_TRUE(command.position.isZero());
  EXPECT_TRUE(command.velocity.isZero());
  EXPECT_TRUE(command.acceleration.isZero());
  EXPECT_TRUE(command.effort.isZero());
  EXPECT_TRUE(command.stiffness.isZero());
  EXPECT_TRUE(command.damping.isZero());
  EXPECT_EQ(command.trajectoryCount, 0);
  for (TrajectoryId const& id : command.trajectoryIds) {
    EXPECT_TRUE(id.IsNil());
  }
  EXPECT_EQ(
      (std::array<double const*, 6>{
          command.position.data(),
          command.velocity.data(),
          command.acceleration.data(),
          command.effort.data(),
          command.stiffness.data(),
          command.damping.data()}),
      data);
}

TEST(RobotCommandTest, AddTrajectoryIdRejectsEntriesPastTheLimit) {
  RobotCommand command;
  TrajectoryIdGenerator generator;
  for (int32_t index = 0; index < kMaxTrajectoriesPerCommand; ++index) {
    EXPECT_TRUE(command.AddTrajectoryId(generator.Next()));
  }

  EXPECT_FALSE(command.AddTrajectoryId(generator.Next()));
  EXPECT_EQ(command.trajectoryCount, kMaxTrajectoriesPerCommand);
}

TEST(SpscQueueTest, PreservesOrderAcrossWraparoundAndRejectsWhenFull) {
  SpscQueue<int> queue{3, 0};
  std::vector<int> popped;
  int value = 0;
  for (int round = 0; round < 3; ++round) {
    EXPECT_TRUE(queue.TryPush(3 * round));
    EXPECT_TRUE(queue.TryPush(3 * round + 1));
    EXPECT_TRUE(queue.TryPush(3 * round + 2));
    EXPECT_FALSE(queue.TryPush(-1));
    while (queue.TryPop(value)) {
      popped.push_back(value);
    }
  }
  std::vector<int> const expected{0, 1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_EQ(popped, expected);
}

TEST(TrajectoryIdTest, GeneratesDistinctVersion4Uuids) {
  TrajectoryIdGenerator generator;
  TrajectoryId const first = generator.Next();
  TrajectoryId const second = generator.Next();

  EXPECT_TRUE(IsVersion4Uuid(first.ToString())) << first.ToString();
  EXPECT_NE(first, second);
  EXPECT_FALSE(first.IsNil());
}

TEST(TrajectoryIdTest, DefaultConstructedIdIsNil) {
  EXPECT_TRUE(TrajectoryId{}.IsNil());
}

TEST(StatusTest, ToStringCoversEveryValueAndUnknownFallback) {
  std::array<std::pair<Status, std::string_view>, 9> const values{{
      {Status::Ok, "Ok"},
      {Status::InvalidConfig, "InvalidConfig"},
      {Status::InvalidState, "InvalidState"},
      {Status::InvalidGoal, "InvalidGoal"},
      {Status::ModelFailure, "ModelFailure"},
      {Status::PlanningFailed, "PlanningFailed"},
      {Status::SolverFailed, "SolverFailed"},
      {Status::LimitViolation, "LimitViolation"},
      {Status::FaultLatched, "FaultLatched"},
  }};
  for (auto const& [status, expected] : values) {
    EXPECT_EQ(ToString(status), expected);
  }
  EXPECT_EQ(ToString(static_cast<Status>(255)), "Unknown");
}

} // namespace
} // namespace superdex::control
