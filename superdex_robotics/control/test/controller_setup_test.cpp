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

#include <superdex/control/controller_setup.h>
#include <superdex/control/osc_qp_controller.h>
#include <superdex/control/pose_trajectory_filter.h>

#include <gtest/gtest.h>

#include <cmath>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::ArmUrdf;
using test::MakeState;

constexpr std::string_view kSpec = R"({
  "armature": [0.1, 0.2, 0.3],
  "effort_limits": 40.0,
  "velocity_limits": 2.5,
  "effort_limit_scale": 0.9,
  "hold_stiffness": 100.0,
  "hold_damping": 20.0,
  "osc_qp": {
    "task": {
      "stiffness": [400, 400, 400, 121, 121, 121],
      "damping": [40, 40, 40, 22, 22, 22],
      "weights": [100, 100, 100, 10, 10, 10],
      "feed_forward": {"linear_velocity": 0, "angular_velocity": 0, "linear_acceleration": 0,
                       "angular_acceleration": 0},
      "filter": {"max_linear_velocity": [0.15, 0.15, 0.15], "max_linear_acceleration": [1, 1, 1],
                 "max_linear_jerk": [5, 5, 5], "max_angular_velocity": [0.8, 0.8, 0.8],
                 "max_angular_acceleration": [4, 4, 4], "max_angular_jerk": [20, 20, 20]}
    },
    "posture": {"target": [0.0, 0.5, -0.5], "stiffness": 16, "damping": 8, "weights": 1},
    "nullspace_regularization": 1e-10,
    "acceleration_weights": 0.001,
    "effort_weights": 0.0001,
    "effort_smoothing": 1e-6,
    "position_margin": 0.08,
    "velocity_margin": 0.005,
    "position_preview": 0.2,
    "solver": {"eps_abs": 1e-7, "eps_rel": 1e-8, "rho": 0.1, "adaptive_rho": true,
               "max_iterations": 1000, "inaccurate_residual_tolerance": 1e-4,
               "constraint_violation_tolerance": 1e-5}
  }
})";

/* A setup exercising every binding field: a passive hand, an offset task frame, and an actuator
 * that compensates the bare arm plus a lumped load. */
ControllerSetup MakeSetup() {
  std::string error;
  std::optional<ControllerSpec> spec = ParseControllerSpec(kSpec, 3, error);
  EXPECT_TRUE(spec.has_value()) << error;
  ControllerSetup setup{.spec = spec.value(), .binding = {}};
  ControllerBinding& binding = setup.binding;
  binding.model = ArmConfig();
  binding.model.frames = {
      {"task",
       "flange",
       {Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()).toRotationMatrix(),
        Eigen::Vector3d{0.01, 0.02, 0.03}}}};
  binding.model.gravityCompensation = GravityCompensation::ExcludeActuatorModel;
  binding.model.actuator.urdf = ArmUrdf(/*withHand=*/false);
  binding.model.actuator.load = LumpedLoad{
      .frame = "link3",
      .mass = 0.4,
      .centerOfMass = Eigen::Vector3d{0.05, 0.0, 0.01},
      .inertia = Eigen::Matrix3d::Identity() * 1e-3};
  binding.taskFrames = {"task"};
  binding.faultPolicy = FaultPolicy::HoldPosition;
  binding.controlPeriod = 2e-3;
  binding.logCapacity = 4;
  binding.qpCaptureCapacity = 2;
  return setup;
}

TEST(ControllerSetup, ALoggedSetupRecreatesTheSameController) {
  ControllerSetup const setup = MakeSetup();
  std::string error;
  std::unique_ptr<ControllerBase> original = CreateController(setup, error);
  ASSERT_NE(original, nullptr) << error;

  std::string const logged = SerializeControllerSetup(setup);
  std::optional<ControllerSetup> const reread = ParseControllerSetup(logged, error);
  ASSERT_TRUE(reread.has_value()) << error;
  EXPECT_EQ(SerializeControllerSetup(*reread), logged);
  std::unique_ptr<ControllerBase> rebuilt = CreateController(*reread, error);
  ASSERT_NE(rebuilt, nullptr) << error;

  // Same goal, same states: the commands match bit for bit.
  RobotState state = MakeState({0.1, -0.1, 0.2}, {0.05, 0.0, -0.05}, 0.3, 0.0);
  pinocchio::SE3 const goal{Eigen::Matrix3d::Identity(), Eigen::Vector3d{0.3, 0.1, 0.4}};
  RobotCommand originalCommand{3};
  RobotCommand rebuiltCommand{3};
  for (ControllerBase* controller : {original.get(), rebuilt.get()}) {
    ASSERT_EQ(controller->Reset(state), Status::Ok);
    ASSERT_EQ(controller->SetTaskGoal(0, goal, 0.0), Status::Ok);
  }
  for (int tick = 1; tick <= 50; ++tick) {
    state.time = tick * setup.binding.controlPeriod;
    ASSERT_EQ(original->Update(state, originalCommand), Status::Ok);
    ASSERT_EQ(rebuilt->Update(state, rebuiltCommand), Status::Ok);
    ASSERT_EQ(originalCommand.effort, rebuiltCommand.effort) << "tick " << tick;
  }
}

TEST(ControllerSetup, AnExtensionControllerThisBuildLacksIsAnError) {
  ControllerSetup setup = MakeSetup();
  setup.spec.controller = ExtensionControllerConfig{.section = "no_controller", .json = "{}"};
  std::string error;
  EXPECT_EQ(CreateController(setup, error), nullptr);
  EXPECT_NE(error.find("no controller for a no_controller spec"), std::string::npos) << error;
}

TEST(ControllerSetup, UnknownKeysAreErrors) {
  std::string logged = SerializeControllerSetup(MakeSetup());
  logged.replace(logged.find(R"("binding": {)"), 12, R"("binding": {"extra": 1,)");
  std::string error;

  EXPECT_FALSE(ParseControllerSetup(logged, error).has_value());
  EXPECT_NE(error.find("unknown key binding.extra"), std::string::npos) << error;
}

TEST(ControllerSetup, ATaskFilterFrameIsLoggedAndShapesTheTaskFilter) {
  std::string error;
  EXPECT_EQ(SerializeControllerSetup(MakeSetup()).find("task_filter_frames"), std::string::npos)
      << "a binding without filter frames logs as before";
  ControllerSetup setup = MakeSetup();
  Eigen::Matrix3d const rootFromBase =
      Eigen::AngleAxisd(1.05, Eigen::Vector3d{0.3, -0.2, 0.9}.normalized()).toRotationMatrix();
  setup.binding.taskFilterFrames = {rootFromBase};

  std::string const logged = SerializeControllerSetup(setup);
  std::optional<ControllerSetup> const reread = ParseControllerSetup(logged, error);
  ASSERT_TRUE(reread.has_value()) << error;
  EXPECT_EQ(SerializeControllerSetup(*reread), logged);
  ASSERT_EQ(reread->binding.taskFilterFrames.size(), 1u);
  EXPECT_TRUE(reread->binding.taskFilterFrames[0].isApprox(rootFromBase, 1e-15));

  // The OSC's task filter plans as a filter with that limit frame does.
  std::unique_ptr<ControllerBase> controller = CreateController(*reread, error);
  ASSERT_NE(controller, nullptr) << error;
  auto* osc = dynamic_cast<OscQpController*>(controller.get());
  ASSERT_NE(osc, nullptr);
  ASSERT_EQ(osc->Reset(MakeState({0.1, -0.1, 0.2}, {0.0, 0.0, 0.0}, 0.3, 0.0)), Status::Ok);
  pinocchio::SE3 const goal{Eigen::Matrix3d::Identity(), Eigen::Vector3d{0.3, 0.1, 0.4}};
  ASSERT_EQ(osc->SetTaskGoal(0, goal, 0.0), Status::Ok);
  PosePlanRecord const& plan = osc->TaskPlan(0);
  PoseTrajectoryFilterConfig const& limits =
      std::get<OscQpControllerConfig>(setup.spec.controller).tasks.at(0).filter;
  FrameReference rest;
  rest.pose = plan.startPose;
  auto framed = PoseTrajectoryFilter::Create(limits, rootFromBase);
  auto unframed = PoseTrajectoryFilter::Create(limits);
  framed->Reset(rest, 0.0);
  unframed->Reset(rest, 0.0);
  ASSERT_EQ(framed->SetGoal(goal, 0.0), Status::Ok);
  ASSERT_EQ(unframed->SetGoal(goal, 0.0), Status::Ok);
  EXPECT_NEAR(plan.duration, framed->ActivePlan().duration, 1e-12);
  EXPECT_GT(std::abs(plan.duration - unframed->ActivePlan().duration), 1e-3);
}

TEST(ControllerSetup, TaskFilterFramesMustMatchTheTaskFramesAndBeRotations) {
  std::string error;
  ControllerSetup setup = MakeSetup();
  setup.binding.taskFilterFrames = {Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
  EXPECT_EQ(CreateController(setup, error), nullptr);
  EXPECT_NE(error.find("one task filter frame per task frame"), std::string::npos) << error;

  setup.binding.taskFilterFrames = {Eigen::Vector3d{1.0, 1.0, -1.0}.asDiagonal()};
  EXPECT_EQ(CreateController(setup, error), nullptr);
  EXPECT_NE(error.find("filter frame a rotation"), std::string::npos) << error;
}

} // namespace
} // namespace superdex::control
