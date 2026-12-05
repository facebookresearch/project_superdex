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

#include "test_robots.h"

#include <superdex/control/controller_spec.h>
#include <superdex/control/jerk_diff_ik.h>
#include <superdex/control/shared_reference_ik.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace superdex::control {
namespace {

constexpr int64_t kPeriodNs = 5'000'000;
constexpr int64_t kTickNs = 1'000'000;
constexpr int64_t kLeadNs = 2'000'000;
constexpr double kSafety = 0.03;

/* Two 3-DOF arms 0.8 m apart facing each other, each ending in a hand with a passive finger. */
RobotModelConfig TwoArms() {
  auto const joint = [](std::string const& name,
                        std::string const& type,
                        std::string const& parent,
                        std::string const& child,
                        std::string const& xyz,
                        std::string const& rpy,
                        std::string const& axis) {
    return "<joint name='" + name + "' type='" + type + "'><parent link='" + parent +
        "'/><child link='" + child + "'/><origin xyz='" + xyz + "' rpy='" + rpy + "'/><axis xyz='" +
        axis + "'/><limit lower='-2.5' upper='2.5' velocity='2' effort='50'/></joint>";
  };
  RobotModelConfig config;
  config.urdf = "<robot name='two_arms'><link name='world'/>";
  for (std::string const side : {"right", "left"}) {
    std::string const p = side + "_";
    config.urdf.append("<link name='")
        .append(p)
        .append("base'/><link name='")
        .append(p)
        .append("hand'/>");
    config.urdf += test::Link(p + "link1", 1.0, 0.0) + test::Link(p + "link2", 1.0, 0.15) +
        test::Link(p + "link3", 0.5, 0.1) + test::Link(p + "finger", 0.1, 0.02);
    config.urdf += joint(
        p + "mount",
        "fixed",
        "world",
        p + "base",
        side == "left" ? "-0.4 0 0" : "0.4 0 0",
        side == "left" ? "0 0 0" : "0 0 3.141592653589793",
        "1 0 0");
    config.urdf +=
        joint(p + "joint1", "revolute", p + "base", p + "link1", "0 0 0.1", "0 0 0", "0 0 1");
    config.urdf +=
        joint(p + "joint2", "revolute", p + "link1", p + "link2", "0 0 0.2", "0 0 0", "0 1 0");
    config.urdf +=
        joint(p + "joint3", "revolute", p + "link2", p + "link3", "0.3 0 0", "0 0 0", "0 1 0");
    config.urdf +=
        joint(p + "wrist", "fixed", p + "link3", p + "hand", "0.2 0 0", "0 0 0", "1 0 0");
    config.urdf += joint(
        p + "finger_joint", "revolute", p + "hand", p + "finger", "0.05 0 0", "0 0 0", "0 0 1");
    for (char const* name : {"joint1", "joint2", "joint3"}) {
      config.controlledJoints.push_back(p + name);
    }
    config.passiveJoints.push_back(p + "finger_joint");
  }
  config.urdf += "</robot>";
  return config;
}

/* A sphere on each hand and capsules on the forearms, every right body against every left one. */
CollisionGeometry TwoArmGeometry() {
  CollisionGeometry geometry;
  Eigen::Vector3d const origin = Eigen::Vector3d::Zero();
  for (std::string const side : {"right_", "left_"}) {
    geometry.bodies.push_back({side + "fore", side + "link3", origin, {0.2, 0.0, 0.0}, 0.03});
    geometry.bodies.push_back({side + "palm", side + "hand", origin, origin, 0.04});
  }
  for (std::string const right : {"right_fore", "right_palm"}) {
    for (std::string const left : {"left_fore", "left_palm"}) {
      geometry.pairs.push_back({right, left});
    }
  }
  return geometry;
}

constexpr std::string_view kSpec = R"({
  "armature": 0.1, "effort_limits": 40.0, "velocity_limits": 2.0, "effort_limit_scale": 0.9,
  "hold_stiffness": 100.0, "hold_damping": 20.0,
  "jsc": {
    "feedback_law": "inverse_dynamics", "kp": 400.0, "kd": 40.0, "velocity_feed_forward": true,
    "acceleration_feed_forward": false, "setpoint_mode": true,
    "ik": {"solve_rate": 200, "velocity_hold": "first_order", "damping": 0.001, "gain": 30,
           "position_weight": [1, 1, 1], "orientation_weight": [0, 0, 0],
           "joint_limits": {"mode": "damper", "margin": 0.05, "influence": 0.1,
                            "stop_distance": 0.0025},
           "reference_velocity_cutoff": 0, "formulation": "jerk",
           "jerk": {"max_jerk": 2000, "max_acceleration": 10, "task_frequency": 20},
           "collision": {"mode": "damper", "safety_distance": 0.03, "influence_distance": 0.12,
                         "max_approach_speed": 0.5, "max_active_pairs": 4}}}})";

ControllerSetup MakeSetup() {
  std::string error;
  std::optional<ControllerSpec> spec = ParseControllerSpec(kSpec, 6, error);
  EXPECT_TRUE(spec.has_value()) << error;
  ControllerSetup setup{.spec = spec.value(), .binding = {}};
  setup.binding.model = TwoArms();
  setup.binding.taskFrames = {"right_hand", "left_hand"};
  setup.binding.collisionGeometry = TwoArmGeometry();
  return setup;
}

int64_t gNowNs = 0;
int64_t FakeClock() {
  return gNowNs;
}

/* A solver and two arms on one channel at fake time; each arm's plant tracks its reference
 * exactly. */
struct Station {
  Station() {
    std::string error;
    SharedReferenceLayout layout;
    layout.arms = 2;
    layout.joints = {3, 3, 0, 0};
    layout.periodNs = kPeriodNs;
    channel = SharedReferenceChannel::Attach(storage.data(), layout, true, 0, error);
    EXPECT_NE(channel, nullptr) << error;
    for (int32_t arm = 0; arm < 2; ++arm) {
      followers[arm] = SharedReferenceFollower::Create(*channel, {.arm = arm}, error);
      EXPECT_NE(followers[arm], nullptr) << error;
      references[arm] = {
          .position = Eigen::VectorXd::Zero(3),
          .velocity = Eigen::VectorXd::Zero(3),
          .acceleration = Eigen::VectorXd::Zero(3),
          .trajectoryId = {}};
    }
    SharedReferencePublisherConfig config;
    config.clock = &FakeClock;
    gNowNs = 0;
    ik = SharedReferenceIk::Create(MakeSetup(), {{0, 0}, {3, 1}}, *channel, config, 0, error);
    EXPECT_NE(ik, nullptr) << error;
  }

  void ResetArm(int32_t arm, Eigen::Vector3d const& q) {
    ASSERT_EQ(followers[arm]->Reset(q, armNs), Status::Ok);
    references[arm].position = q;
  }

  /* Ticks the running arms up to untilNs, each measuring the reference it was last given. */
  void TickArms(int64_t untilNs) {
    for (; armNs < untilNs; armNs += kTickNs) {
      for (int32_t arm = 0; arm < 2; ++arm) {
        if (running[arm]) {
          Eigen::VectorXd const measured = references[arm].position;
          Eigen::VectorXd const velocity = references[arm].velocity;
          ASSERT_EQ(followers[arm]->Update(armNs, measured, velocity, references[arm]), Status::Ok);
        }
      }
    }
  }

  /* One period: arms tick to the solve, the solver solves the segment starting at startNs. */
  void Period(int64_t startNs) {
    TickArms(startNs - kLeadNs + 1);
    gNowNs = startNs - kLeadNs;
    ASSERT_EQ(
        ik->Step(startNs, Eigen::VectorXd::Zero(2), Eigen::VectorXd::Zero(2), gNowNs), Status::Ok);
  }

  struct alignas(64) Line {
    std::array<unsigned char, 64> bytes{};
  };
  std::vector<Line> storage = std::vector<Line>(SharedReferenceChannel::Bytes() / 64 + 1);
  std::unique_ptr<SharedReferenceChannel> channel;
  std::array<std::unique_ptr<SharedReferenceFollower>, 2> followers;
  std::array<JointReference, 2> references;
  std::array<bool, 2> running{true, true};
  std::unique_ptr<SharedReferenceIk> ik;
  int64_t armNs = 0;
};

/* Each hand 0.25 m in front of its base, the hands 0.3 m apart. */
Eigen::Vector3d const kStart{0.0, -1.2, 2.0};

TEST(SharedReferenceIkTest, WaitsForBothArmsThenMovesBothApartAtTheirCrossing) {
  Station station;
  station.ResetArm(0, kStart);
  station.running[1] = false;
  station.Period(kPeriodNs);
  EXPECT_EQ(station.ik->Diagnostics().solves, 0U) << "the left arm has not reported";
  station.running[1] = true;
  station.ResetArm(1, kStart);
  // Both hands are sent to the same point midway between the bases: the rows keep them apart.
  pinocchio::SE3 const middle{Eigen::Matrix3d::Identity(), Eigen::Vector3d{0.0, 0.0, 0.35}};
  double minDistance = 1.0;
  for (int64_t k = 2; k < 400; ++k) {
    if (k == 3) {
      ASSERT_EQ(station.ik->SetTaskGoal(0, middle, station.armNs), Status::Ok);
      ASSERT_EQ(station.ik->SetTaskGoal(1, middle, station.armNs), Status::Ok);
    }
    station.Period(k * kPeriodNs);
    if (station.ik->Diagnostics().solves > 0) {
      minDistance =
          std::min(minDistance, station.ik->Ik().Ik().Diagnostics().collision.minDistance);
    }
  }
  SharedReferenceIkDiagnostics const& diagnostics = station.ik->Diagnostics();
  EXPECT_EQ(diagnostics.solves, 398U);
  EXPECT_EQ(diagnostics.restarts, 0U);
  EXPECT_EQ(station.ik->Publisher().Diagnostics().deadlineMisses, 0U);
  for (int32_t arm = 0; arm < 2; ++arm) {
    EXPECT_EQ(station.followers[arm]->Diagnostics().refused, 0U);
    // All but the last, which starts after the arms' last tick.
    EXPECT_EQ(station.followers[arm]->Diagnostics().adopted, 397U);
    EXPECT_EQ(diagnostics.links[arm], SharedArmLink::Chained);
  }
  EXPECT_GE(minDistance, kSafety - 2e-3);
  // Both moved toward the middle, then stopped short of each other.
  pinocchio::SE3 const right = station.ik->Ik().Ik().TaskPose(0);
  pinocchio::SE3 const left = station.ik->Ik().Ik().TaskPose(1);
  EXPECT_LT(right.translation().x(), 0.25);
  EXPECT_GT(left.translation().x(), -0.25);
  EXPECT_GT((right.translation() - left.translation()).norm(), 0.08 + kSafety - 2e-3);
}

TEST(SharedReferenceIkTest, KeepsSolvingForOneArmWhileTheOtherIsLostAndResyncsItsReturn) {
  Station station;
  station.ResetArm(0, kStart);
  station.ResetArm(1, kStart);
  pinocchio::SE3 const goal{Eigen::Matrix3d::Identity(), Eigen::Vector3d{0.15, 0.1, 0.4}};
  for (int64_t k = 1; k < 20; ++k) {
    station.Period(k * kPeriodNs);
  }
  ASSERT_EQ(station.ik->SetTaskGoal(0, goal, station.armNs), Status::Ok);
  // The left arm's controller stops (e.g. switched to another controller).
  station.running[1] = false;
  for (int64_t k = 20; k < 220; ++k) {
    station.Period(k * kPeriodNs);
  }
  EXPECT_EQ(station.ik->Diagnostics().links[1], SharedArmLink::Lost);
  EXPECT_EQ(station.ik->Diagnostics().links[0], SharedArmLink::Chained);
  EXPECT_LT((station.ik->Ik().Ik().TaskPose(0).translation() - goal.translation()).norm(), 0.02);
  // It comes back holding where it stopped, and the next segment starts from that hold.
  station.running[1] = true;
  station.ResetArm(1, station.references[1].position);
  for (int64_t k = 220; k < 230; ++k) {
    station.Period(k * kPeriodNs);
  }
  EXPECT_EQ(station.ik->Diagnostics().links[1], SharedArmLink::Chained);
  EXPECT_EQ(station.followers[0]->Diagnostics().refused, 0U);
  EXPECT_EQ(station.followers[1]->Diagnostics().refused, 0U);
}

TEST(SharedReferenceIkTest, AStoppedArmStaysPutAndTheOtherStopsAtTheSafetyDistanceFromIt) {
  Station station;
  station.ResetArm(0, kStart);
  station.ResetArm(1, kStart);
  for (int64_t k = 1; k < 20; ++k) {
    station.Period(k * kPeriodNs);
  }
  // The left arm stops reporting (e.g. a safety stop) and the right hand is sent into its hand.
  station.running[1] = false;
  Eigen::VectorXd const stopped = station.references[1].position;
  ASSERT_EQ(
      station.ik->SetTaskGoal(0, station.ik->Ik().Ik().TaskPose(1), station.armNs), Status::Ok);
  double minDistance = 1.0;
  for (int64_t k = 20; k < 420; ++k) {
    station.Period(k * kPeriodNs);
    minDistance = std::min(minDistance, station.ik->Ik().Ik().Diagnostics().collision.minDistance);
  }
  ASSERT_EQ(station.ik->Diagnostics().links[1], SharedArmLink::Lost);
  // The solver keeps the left arm where it stopped, so its gaps are the real ones.
  EXPECT_EQ(station.ik->Ik().Ik().Jerk()->Segment().position.tail(3), stopped);
  EXPECT_GE(minDistance, kSafety - 2e-3);
  EXPECT_LT(station.ik->Ik().Ik().Diagnostics().collision.minDistance, kSafety + 5e-3);
}

TEST(SharedReferenceIkTest, AGoalSetBeforeTheFirstSolveApplies) {
  Station station;
  station.ResetArm(0, kStart);
  station.ResetArm(1, kStart);
  pinocchio::SE3 const goal{Eigen::Matrix3d::Identity(), Eigen::Vector3d{0.15, 0.1, 0.4}};
  ASSERT_EQ(station.ik->SetTaskGoal(0, goal, station.armNs), Status::Ok);
  for (int64_t k = 1; k < 200; ++k) {
    station.Period(k * kPeriodNs);
  }
  EXPECT_LT((station.ik->Ik().Ik().TaskPose(0).translation() - goal.translation()).norm(), 0.02);
}

TEST(SharedReferenceIkTest, RejectsAPeriodOtherThanTheSolveRateAndReanchoring) {
  std::string error;
  SharedReferenceLayout layout;
  layout.arms = 2;
  layout.joints = {3, 3, 0, 0};
  layout.periodNs = 2 * kPeriodNs;
  std::vector<unsigned char> storage(SharedReferenceChannel::Bytes() + 64);
  void* const memory =
      storage.data() + (64 - reinterpret_cast<uintptr_t>(storage.data()) % 64) % 64;
  auto channel = SharedReferenceChannel::Attach(memory, layout, true, 0, error);
  ASSERT_NE(channel, nullptr) << error;
  EXPECT_EQ(
      SharedReferenceIk::Create(MakeSetup(), {{0, 0}, {3, 1}}, *channel, {}, 0, error), nullptr);
  EXPECT_NE(error.find("period"), std::string::npos);
  layout.periodNs = kPeriodNs;
  channel = SharedReferenceChannel::Attach(memory, layout, true, 0, error);
  ASSERT_NE(channel, nullptr) << error;
  ControllerSetup setup = MakeSetup();
  std::get<JointSpaceControllerConfig>(setup.spec.controller).ik->ik.jerk.reanchorThreshold = 0.1;
  EXPECT_EQ(SharedReferenceIk::Create(setup, {{0, 0}, {3, 1}}, *channel, {}, 0, error), nullptr);
  EXPECT_NE(error.find("re-anchor"), std::string::npos);
}

TEST(SharedReferenceIkTest, RestartCommandContinuesFromTheGivenState) {
  std::string error;
  ControllerSetup const setup = MakeSetup();
  std::shared_ptr<RobotModel const> model = CreateRobotModel(setup, error);
  ASSERT_NE(model, nullptr) << error;
  JointSpaceIkConfig config = *std::get<JointSpaceControllerConfig>(setup.spec.controller).ik;
  BindIkTasks(config, setup.binding.taskFrames);
  config.ik.collision.mode = DiffIkCollisionMode::Off;
  auto ik = IkReferenceGenerator::Create(model, config, error);
  ASSERT_NE(ik, nullptr) << error;
  RobotState state;
  state.q = (Eigen::VectorXd(6) << kStart, kStart).finished();
  state.dq = Eigen::VectorXd::Zero(6);
  state.qPassive = Eigen::VectorXd::Zero(2);
  state.dqPassive = Eigen::VectorXd::Zero(2);
  JointReference reference;
  Eigen::Array<bool, Eigen::Dynamic, 1> const free = Eigen::Array<bool, 6, 1>::Constant(false);
  EXPECT_EQ(ik->RestartCommand(state.q, state.dq, state.dq, free), Status::InvalidState);
  ASSERT_EQ(ik->Reset(state), Status::Ok);
  ASSERT_EQ(ik->Update(state, reference), Status::Ok);
  Eigen::VectorXd const position = state.q.array() + 0.01;
  Eigen::VectorXd const velocity = Eigen::VectorXd::Constant(6, 0.2);
  Eigen::VectorXd const acceleration = Eigen::VectorXd::Constant(6, -1.0);
  ASSERT_EQ(ik->RestartCommand(position, velocity, acceleration, free), Status::Ok);
  state.time = 0.005;
  ASSERT_EQ(ik->Update(state, reference), Status::Ok);
  JerkSegment const& segment = ik->Ik().Jerk()->Segment();
  EXPECT_EQ(segment.time, 0.005);
  EXPECT_EQ(segment.position, position);
  EXPECT_EQ(segment.velocity, velocity);
  EXPECT_EQ(segment.acceleration, acceleration);
  EXPECT_EQ(reference.position, position);
}

} // namespace
} // namespace superdex::control
