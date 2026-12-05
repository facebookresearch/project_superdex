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

#include <superdex/control/controller_log.h>
#include <superdex/control/controller_setup.h>
#include <superdex/control/controller_spec.h>
#include <superdex/control/ik_reference.h>
#include <superdex/control/joint_space_controller.h>
#include <superdex/control/pose_trajectory_filter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
#include <system_error>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::CreateOrFail;
using test::MakeState;

constexpr double kTick = 1e-3;

/* A pose-driven inverse-dynamics spec for the 3-DOF test arm. */
constexpr std::string_view kIkSpec = R"({
    "armature": 0.1, "effort_limits": 40, "velocity_limits": 2.5,
    "effort_limit_scale": 0.9, "hold_stiffness": 100, "hold_damping": 20,
    "jsc": {"feedback_law": "inverse_dynamics", "kp": 400, "kd": 40,
            "velocity_feed_forward": true, "acceleration_feed_forward": false,
            "setpoint_mode": true,
            "filter": {"max_velocity": 1, "max_acceleration": 2, "max_jerk": 10},
            "ik": {"solve_rate": 200, "velocity_hold": "first_order", "damping": 1e-6,
                   "gain": 10, "position_weight": [1, 1, 1], "orientation_weight": [0, 0, 0],
                   "joint_limits": {"mode": "damper", "margin": 0.1, "influence": 0.1,
                                    "stop_distance": 0.0025},
                   "reference_velocity_cutoff": 10,
                   "target_filter": {"max_linear_velocity": [1, 1, 1],
                                     "max_linear_acceleration": [5, 5, 5],
                                     "max_linear_jerk": [200, 200, 200],
                                     "max_angular_velocity": [2.5, 2.5, 2.5],
                                     "max_angular_acceleration": [17, 17, 17],
                                     "max_angular_jerk": [1000, 1000, 1000]}}}
  })";

ControllerSpec ParseOrFail(std::string_view overrides = {}) {
  std::string error;
  std::optional<std::string> const merged = MergeControllerSpec(kIkSpec, overrides, error);
  EXPECT_TRUE(merged.has_value()) << error;
  std::optional<ControllerSpec> spec = ParseControllerSpec(merged.value_or("{}"), 3, error);
  EXPECT_TRUE(spec.has_value()) << error;
  return spec.value_or(ControllerSpec{});
}

ControllerSetup ArmSetup(std::string_view overrides = {}) {
  ControllerSetup setup;
  setup.spec = ParseOrFail(overrides);
  setup.binding.model = ArmConfig();
  setup.binding.taskFrames = {"flange"};
  return setup;
}

pinocchio::SE3 FlangePose(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& q) {
  ModelWorkspace workspace{model};
  EXPECT_EQ(workspace.Update(MakeState(q, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  return workspace.FramePose(*model->FindFrame("flange"));
}

/* A flange sphere against a world post, as a collision geometry document. */
CollisionGeometry FlangeAndPost() {
  return {
      .bodies =
          {{"flange", "flange", Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 0.05},
           {"post", "world", {3.0, 0.0, -5.0}, {3.0, 0.0, 5.0}, 0.1}},
      .pairs = {{"flange", "post"}}};
}

TEST(IkSpec, ParsesTheIkSectionAndRoundTrips) {
  ControllerSpec const spec = ParseOrFail();
  auto const& jsc = std::get<JointSpaceControllerConfig>(spec.controller);
  ASSERT_TRUE(jsc.ik.has_value());
  DiffIkConfig const& ik = jsc.ik->ik;
  EXPECT_EQ(ik.solveRate, 200.0);
  EXPECT_EQ(ik.velocityHold, DiffIkVelocityHold::FirstOrder);
  EXPECT_EQ(ik.tasks.at(0).orientationWeight, Eigen::Vector3d::Zero());
  EXPECT_EQ(ik.jointLimits.margin, Eigen::Vector3d::Constant(0.1));
  EXPECT_EQ(jsc.ik->referenceVelocityCutoff, 10.0);
  EXPECT_TRUE(jsc.ik->targetFilter.has_value());
  EXPECT_EQ(ik.collision.mode, DiffIkCollisionMode::Off);

  for (std::string_view overrides :
       {std::string_view{},
        std::string_view{R"({"jsc": {"ik": {
            "posture": {"weight": 0.1, "gain": 2, "target": [0.1, 0.2, 0.3], "target_speed": 0.5,
                        "engage_distance": 0.05},
            "error_cap": {"translation": 0.05},
            "singularity": {"threshold": 0.05, "damping": 0.01},
            "collision": {"mode": "damper", "safety_distance": 0.02, "influence_distance": 0.1,
                          "max_approach_speed": 0.5, "max_active_pairs": 4},
            "target_filter": null}}})"},
        std::string_view{R"({"jsc": {"ik": {"formulation": "jerk", "reference_velocity_cutoff": 0,
            "jerk": {"max_jerk": 400, "max_acceleration": 8, "target_acceleration_gain": 0,
                     "task_frequency": 10, "limit_damping": 1, "reanchor_threshold": 0.05}}}})"}}) {
    std::string const serialized = SerializeControllerSpec(ParseOrFail(overrides));
    std::string error;
    std::optional<ControllerSpec> const reparsed = ParseControllerSpec(serialized, 3, error);
    ASSERT_TRUE(reparsed.has_value()) << error;
    EXPECT_EQ(SerializeControllerSpec(*reparsed), serialized);
  }
}

TEST(IkSpec, IkKeysAreCheckedLikeEveryOtherKey) {
  std::string error;
  std::optional<std::string> const merged =
      MergeControllerSpec(kIkSpec, R"({"jsc": {"ik": {"gian": 10}}})", error);
  ASSERT_TRUE(merged.has_value());
  EXPECT_FALSE(ParseControllerSpec(*merged, 3, error).has_value());
  EXPECT_NE(error.find("gian"), std::string::npos) << error;

  // The IK streams the reference, so it needs setpoint mode.
  EXPECT_EQ(CreateController(ArmSetup(R"({"jsc": {"setpoint_mode": false}})"), error), nullptr);
  EXPECT_NE(error.find("setpointMode"), std::string::npos) << error;
}

TEST(JointSpaceIk, TracksAPoseGoalThroughTheIk) {
  // A kinematic loop: the arm follows the streamed reference exactly. The flange reaches a
  // reachable goal (its pose at another configuration), joint goals and streamed references are
  // rejected, and a plain joint-space controller rejects pose goals.
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  std::string error;
  std::unique_ptr<ControllerBase> base = CreateController(ArmSetup(), error);
  ASSERT_NE(base, nullptr) << error;
  auto& controller = dynamic_cast<JointSpaceController&>(*base);
  ASSERT_NE(controller.Ik(), nullptr);
  RobotState state = MakeState({0.2, 0.5, 0.8}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(controller.Reset(state), Status::Ok);
  pinocchio::SE3 const goal = FlangePose(model, state.q + Eigen::Vector3d{0.15, -0.1, 0.1});
  ASSERT_EQ(controller.SetTaskGoal(0, goal, state.time), Status::Ok);
  EXPECT_EQ(controller.SetGoal(state.q, state.time), Status::InvalidConfig);
  EXPECT_EQ(controller.SetReference(controller.Reference()), Status::InvalidConfig);

  RobotCommand command{3};
  for (int tick = 0; tick < 3000; ++tick) {
    state.time = tick * kTick;
    ASSERT_EQ(controller.Update(state, command), Status::Ok) << "tick " << tick;
    ASSERT_EQ(controller.Ik()->IkStatus(), Status::Ok) << "tick " << tick;
    state.q = controller.Reference().position;
    state.dq = controller.Reference().velocity;
  }
  EXPECT_LT((FlangePose(model, state.q).translation() - goal.translation()).norm(), 1e-4);

  ControllerSetup plain = ArmSetup(R"({"jsc": {"ik": null}})");
  std::unique_ptr<ControllerBase> plainBase = CreateController(plain, error);
  ASSERT_NE(plainBase, nullptr) << error;
  EXPECT_EQ(
      dynamic_cast<JointSpaceController&>(*plainBase).SetTaskGoal(0, goal, 0.0),
      Status::InvalidConfig);
}

/* The jerk formulation with the FR3-like limits of the unit tests. */
constexpr std::string_view kJerkIk = R"({"jsc": {"acceleration_feed_forward": true, "ik": {
    "formulation": "jerk", "reference_velocity_cutoff": 0,
    "jerk": {"max_jerk": 400, "max_acceleration": 8}}}})";

TEST(JointSpaceIk, TheJerkFormulationStreamsItsCubicToTheLaw) {
  // Through the controller, the jerk IK reaches a pose goal, every tick's reference acceleration
  // is the reference velocity's rate (the law feeds forward the trajectory it tracks), and the
  // formulation refuses the velocity shaper, which would break that.
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  std::string error;
  std::unique_ptr<ControllerBase> base = CreateController(ArmSetup(kJerkIk), error);
  ASSERT_NE(base, nullptr) << error;
  auto& controller = dynamic_cast<JointSpaceController&>(*base);
  RobotState state = MakeState({0.2, 0.5, 0.8}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(controller.Reset(state), Status::Ok);
  pinocchio::SE3 const goal = FlangePose(model, state.q + Eigen::Vector3d{0.15, -0.1, 0.1});
  ASSERT_EQ(controller.SetTaskGoal(0, goal, state.time), Status::Ok);
  RobotCommand command{3};
  Eigen::Vector3d lastVelocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d lastAcceleration = Eigen::Vector3d::Zero();
  double worstDefect = 0.0;
  for (int tick = 0; tick < 3000; ++tick) {
    state.time = tick * kTick;
    ASSERT_EQ(controller.Update(state, command), Status::Ok) << "tick " << tick;
    ASSERT_EQ(controller.Ik()->IkStatus(), Status::Ok) << "tick " << tick;
    JointReference const& reference = controller.Reference();
    if (tick > 0) {
      // Exact for the piecewise-linear acceleration of the cubic.
      Eigen::Vector3d const trapezoid =
          lastVelocity + 0.5 * kTick * (lastAcceleration + reference.acceleration);
      worstDefect = std::max(worstDefect, (reference.velocity - trapezoid).cwiseAbs().maxCoeff());
    }
    lastVelocity = reference.velocity;
    lastAcceleration = reference.acceleration;
    state.q = reference.position;
    state.dq = reference.velocity;
  }
  EXPECT_LT((FlangePose(model, state.q).translation() - goal.translation()).norm(), 1e-4);
  // A segment boundary inside a tick bends a by at most j_max dt, which costs j_max dt^2 / 4.
  EXPECT_LT(worstDefect, 400.0 * kTick * kTick / 4.0 + 1e-12);

  EXPECT_EQ(
      CreateController(
          ArmSetup(R"({"jsc": {"ik": {"formulation": "jerk", "reference_velocity_cutoff": 10,
                       "jerk": {"max_jerk": 400, "max_acceleration": 8}}}})"),
          error),
      nullptr);
  EXPECT_NE(error.find("reference_velocity_cutoff"), std::string::npos) << error;
}

TEST(JointSpaceIk, APostureTargetSpeedBoundsTheNullspaceSwingAtReset) {
  // The flange holds its pose in x and y only, leaving one redundant direction, and the posture
  // target is far along it. At once, the arm swings there fast; with target_speed 0.2 rad/s it
  // swings no faster than that (plus the tracking lag), and ends at the same configuration.
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const start{0.2, 0.5, 0.8};
  std::array<double, 2> peaks{};
  std::array<Eigen::Vector3d, 2> ends;
  for (int ramped = 0; ramped < 2; ++ramped) {
    std::string const overrides = std::string{R"({"jsc": {"acceleration_feed_forward": true, "ik": {
        "formulation": "jerk", "reference_velocity_cutoff": 0, "target_filter": null,
        "position_weight": [1, 1, 0],
        "jerk": {"max_jerk": 400, "max_acceleration": 8},
        "posture": {"weight": 1, "gain": 3, "target": [0.9, -0.2, 0.3], "target_speed": )"} +
        (ramped ? "0.2" : "0") + "}}}}";
    std::string error;
    std::unique_ptr<ControllerBase> base = CreateController(ArmSetup(overrides), error);
    ASSERT_NE(base, nullptr) << error;
    auto& controller = dynamic_cast<JointSpaceController&>(*base);
    RobotState state = MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0);
    ASSERT_EQ(controller.Reset(state), Status::Ok);
    ASSERT_EQ(controller.SetTaskGoal(0, FlangePose(model, start), state.time), Status::Ok);
    RobotCommand command{3};
    for (int tick = 0; tick < 15000; ++tick) {
      state.time = tick * kTick;
      ASSERT_EQ(controller.Update(state, command), Status::Ok) << "tick " << tick;
      state.q = controller.Reference().position;
      state.dq = controller.Reference().velocity;
      peaks[ramped] = std::max(peaks[ramped], state.dq.cwiseAbs().maxCoeff());
    }
    ends[ramped] = state.q;
  }
  EXPECT_GT((ends[0] - start).cwiseAbs().maxCoeff(), 0.3) << "the posture must swing the arm";
  EXPECT_GT(peaks[0], 0.5);
  EXPECT_LT(peaks[1], 0.25);
  EXPECT_LT((ends[1] - ends[0]).cwiseAbs().maxCoeff(), 1e-3);
}

TEST(JointSpaceIk, APostureEngageDistanceHoldsTheResetConfigurationUntilTheGoalMoves) {
  // With the flange held where it was at reset, a far posture target with engage_distance 0.05 m
  // leaves the arm still. A goal 0.1 m away engages it: the arm ends where an engaged-at-reset
  // target takes it, not where the configuration at reset would.
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const start{0.2, 0.5, 0.8};
  pinocchio::SE3 const hold = FlangePose(model, start);
  pinocchio::SE3 moved = hold;
  moved.translation().x() += 0.1;
  auto const run = [&](std::string const& posture, double& stillness) -> Eigen::Vector3d {
    std::string const overrides = std::string{R"({"jsc": {"acceleration_feed_forward": true, "ik": {
        "formulation": "jerk", "reference_velocity_cutoff": 0, "target_filter": null,
        "position_weight": [1, 1, 0],
        "jerk": {"max_jerk": 400, "max_acceleration": 8},
        "posture": {"weight": 1, "gain": 3)"} +
        posture + "}}}}";
    std::string error;
    std::unique_ptr<ControllerBase> base = CreateController(ArmSetup(overrides), error);
    EXPECT_NE(base, nullptr) << error;
    auto& controller = dynamic_cast<JointSpaceController&>(*base);
    RobotState state = MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0);
    EXPECT_EQ(controller.Reset(state), Status::Ok);
    EXPECT_EQ(controller.SetTaskGoal(0, hold, state.time), Status::Ok);
    RobotCommand command{3};
    stillness = 0.0;
    for (int tick = 0; tick < 12000; ++tick) {
      state.time = tick * kTick;
      if (tick == 3000) {
        EXPECT_EQ(controller.SetTaskGoal(0, moved, state.time), Status::Ok);
      }
      EXPECT_EQ(controller.Update(state, command), Status::Ok) << "tick " << tick;
      state.q = controller.Reference().position;
      state.dq = controller.Reference().velocity;
      if (tick < 3000) {
        stillness = std::max(stillness, (state.q - start).cwiseAbs().maxCoeff());
      }
    }
    return state.q;
  };
  std::string const target = R"(, "target": [0.9, -0.2, 0.3])";
  double stillness = 0.0;
  double unused = 0.0;
  Eigen::Vector3d const engaged = run(target + R"(, "engage_distance": 0.05)", stillness);
  Eigen::Vector3d const atReset = run(target, unused);
  Eigen::Vector3d const resetHeld = run("", unused);
  EXPECT_LT(stillness, 1e-6);
  EXPECT_LT((engaged - atReset).cwiseAbs().maxCoeff(), 1e-3);
  EXPECT_GT((engaged - resetHeld).cwiseAbs().maxCoeff(), 0.1);
}

TEST(JointSpaceIk, TheIkGainIsLiveTunable) {
  // The spec lists jsc.ik.gain with the other tunables, and ApplyTuning changes the running IK's
  // gain or, for a non-positive gain, changes nothing.
  ControllerSetup setup = ArmSetup();
  std::vector<TunableValue> const values = TunableValues(setup.spec);
  auto const gain =
      std::ranges::find_if(values, [](auto const& value) { return value.path == "jsc.ik.gain"; });
  ASSERT_NE(gain, values.end());
  EXPECT_EQ(gain->value, Eigen::VectorXd::Constant(1, 10.0));
  EXPECT_FALSE(SetTunableValue(setup.spec, "jsc.ik.gain", Eigen::VectorXd::Zero(2)));
  ASSERT_TRUE(SetTunableValue(setup.spec, "jsc.ik.gain", Eigen::VectorXd::Constant(1, 25.0)));

  std::string error;
  std::unique_ptr<ControllerBase> base = CreateController(ArmSetup(), error);
  ASSERT_NE(base, nullptr) << error;
  auto& controller = dynamic_cast<JointSpaceController&>(*base);
  ASSERT_EQ(
      controller.ApplyTuning(std::get<JointSpaceControllerConfig>(setup.spec.controller)),
      Status::Ok);
  EXPECT_EQ(controller.Ik()->Ik().Config().tasks.at(0).gain, 25.0);
  EXPECT_EQ(controller.Config().ik->ik.tasks.at(0).gain, 25.0);

  JointSpaceControllerConfig invalid = controller.Config();
  invalid.ik->ik.tasks[0].gain = 0.0;
  invalid.kp *= 2.0;
  EXPECT_EQ(controller.ApplyTuning(invalid), Status::InvalidConfig);
  EXPECT_EQ(controller.Ik()->Ik().Config().tasks.at(0).gain, 25.0);
  EXPECT_EQ(controller.Config().kp, Eigen::Vector3d::Constant(400.0));

  // A plain joint-space spec has no IK gain to tune.
  std::vector<TunableValue> const plain = TunableValues(ParseOrFail(R"({"jsc": {"ik": null}})"));
  EXPECT_TRUE(std::none_of(plain.begin(), plain.end(), [](auto const& value) {
    return value.path == "jsc.ik.gain";
  }));

  ControllerSpec emptyIkSpec;
  JointSpaceControllerConfig emptyIk;
  emptyIk.ik.emplace();
  emptyIkSpec.controller = emptyIk;
  std::vector<TunableValue> const emptyTasks = TunableValues(emptyIkSpec);
  EXPECT_TRUE(std::none_of(emptyTasks.begin(), emptyTasks.end(), [](auto const& value) {
    return value.path == "jsc.ik.gain";
  }));
  EXPECT_FALSE(SetTunableValue(emptyIkSpec, "jsc.ik.gain", Eigen::VectorXd::Constant(1, 25.0)));
}

TEST(JointSpaceIk, ReferenceVelocityIsTheLowPassedIkVelocity) {
  // Two generators in lockstep, unfiltered and at 10 Hz: the shaped velocity follows
  // v_f += a (v - v_f) with a = 1 - exp(-2 pi f dt), and the acceleration is its derivative.
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  JointSpaceIkConfig config =
      std::get<JointSpaceControllerConfig>(ParseOrFail().controller).ik.value();
  config.targetFilter.reset();
  BindIkTasks(config, {"flange"});
  JointSpaceIkConfig raw = config;
  raw.referenceVelocityCutoff = 0.0;
  std::string error;
  auto shapedGenerator = IkReferenceGenerator::Create(model, config, error);
  auto rawGenerator = IkReferenceGenerator::Create(model, raw, error);
  ASSERT_TRUE(shapedGenerator != nullptr && rawGenerator != nullptr) << error;
  RobotState state = MakeState({0.2, 0.5, 0.8}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  pinocchio::SE3 goal = FlangePose(model, state.q);
  goal.translation() += Eigen::Vector3d{0.03, -0.02, 0.02};
  for (IkReferenceGenerator* generator : {shapedGenerator.get(), rawGenerator.get()}) {
    ASSERT_EQ(generator->Reset(state), Status::Ok);
    ASSERT_EQ(generator->SetTaskGoal(0, goal, 0.0), Status::Ok);
  }
  double const gain = 1.0 - std::exp(-2.0 * std::numbers::pi * 10.0 * kTick);
  JointReference shaped;
  JointReference unshaped;
  Eigen::VectorXd previous;
  for (int tick = 0; tick < 500; ++tick) {
    state.time = tick * kTick;
    ASSERT_EQ(shapedGenerator->Update(state, shaped), Status::Ok);
    ASSERT_EQ(rawGenerator->Update(state, unshaped), Status::Ok);
    EXPECT_TRUE(shaped.position.isApprox(unshaped.position, 1e-12)) << "tick " << tick;
    if (tick == 0) {
      EXPECT_TRUE((shaped.velocity.array() == unshaped.velocity.array()).all());
    } else {
      Eigen::VectorXd const expected = previous + gain * (unshaped.velocity - previous);
      EXPECT_LE((shaped.velocity - expected).cwiseAbs().maxCoeff(), 1e-12) << "tick " << tick;
      EXPECT_LE((shaped.acceleration - (expected - previous) / kTick).cwiseAbs().maxCoeff(), 1e-9);
    }
    previous = shaped.velocity;
  }
}

TEST(IkSpec, TheActiveSetSolverIsTheOnlySolver) {
  auto const solverOf = [](ControllerSpec const& spec) {
    return std::get<JointSpaceControllerConfig>(spec.controller).ik->ik.activeSetSolver;
  };
  ControllerSpec const defaults = ParseOrFail();
  EXPECT_TRUE(solverOf(defaults));
  EXPECT_EQ(SerializeControllerSpec(defaults).find("active_set_solver"), std::string::npos);
  EXPECT_TRUE(solverOf(ParseOrFail(R"({"jsc": {"ik": {"active_set_solver": true}}})")));
  std::string error;
  std::optional<std::string> const merged =
      MergeControllerSpec(kIkSpec, R"({"jsc": {"ik": {"active_set_solver": false}}})", error);
  ASSERT_TRUE(merged.has_value()) << error;
  EXPECT_FALSE(ParseControllerSpec(*merged, 3, error).has_value());
  EXPECT_NE(error.find("active_set_solver false is no longer supported"), std::string::npos)
      << error;
}

TEST(IkSpec, FastApproachRowsAreOptInAndRoundTrip) {
  constexpr std::string_view kFast = R"({"collision_geometry": "arm_geometry.json",
      "jsc": {"ik": {"collision": {"mode": "damper", "safety_distance": 0.02,
                                   "influence_distance": 0.1, "max_approach_speed": 0.5,
                                   "max_active_pairs": 4, "fast_approach_rows": true,
                                   "fast_approach_distance": 0.25}}}})";
  auto const collisionOf = [](ControllerSpec const& spec) {
    return std::get<JointSpaceControllerConfig>(spec.controller).ik->ik.collision;
  };
  ControllerSpec const fast = ParseOrFail(kFast);
  EXPECT_TRUE(collisionOf(fast).fastApproachRows);
  EXPECT_EQ(collisionOf(fast).fastApproachDistance, 0.25);
  std::string error;
  std::optional<ControllerSpec> const reparsed =
      ParseControllerSpec(SerializeControllerSpec(fast), 3, error);
  ASSERT_TRUE(reparsed.has_value()) << error;
  EXPECT_TRUE(collisionOf(*reparsed).fastApproachRows);
  EXPECT_EQ(collisionOf(*reparsed).fastApproachDistance, 0.25);
  EXPECT_FALSE(collisionOf(ParseOrFail()).fastApproachRows);
}

TEST(JointSpaceIk, CollisionRowsNeedTheBindingGeometryWhichTheSetupCarries) {
  constexpr std::string_view kCollision = R"({"collision_geometry": "arm_geometry.json",
      "jsc": {"ik": {"collision": {"mode": "damper", "safety_distance": 0.02,
                                   "influence_distance": 0.1, "max_approach_speed": 0.5,
                                   "max_active_pairs": 4}}}})";
  ControllerSetup setup = ArmSetup(kCollision);
  std::string error;
  EXPECT_EQ(CreateController(setup, error), nullptr);
  EXPECT_NE(error.find("collision geometry"), std::string::npos) << error;

  // The host resolves the spec's geometry relative to the spec.
  std::error_code code;
  std::filesystem::path const directory =
      std::filesystem::temp_directory_path(code) / "ik_reference_test";
  ASSERT_FALSE(code) << code.message();
  std::filesystem::create_directories(directory, code);
  ASSERT_FALSE(code) << code.message();
  std::ofstream(directory / "arm_geometry.json") << SerializeCollisionGeometry(FlangeAndPost());
  setup.binding.collisionGeometry =
      LoadSpecCollisionGeometry(setup.spec, (directory / "spec.json").string(), error);
  ASSERT_TRUE(setup.binding.collisionGeometry.has_value()) << error;
  ASSERT_NE(CreateController(setup, error), nullptr) << error;

  std::string const serialized = SerializeControllerSetup(setup);
  std::optional<ControllerSetup> const reparsed = ParseControllerSetup(serialized, error);
  ASSERT_TRUE(reparsed.has_value()) << error;
  EXPECT_EQ(SerializeControllerSetup(*reparsed), serialized);
  ASSERT_TRUE(reparsed->binding.collisionGeometry.has_value());
  EXPECT_EQ(reparsed->binding.collisionGeometry->bodies.size(), 2U);

  ControllerSetup none = ArmSetup();
  EXPECT_FALSE(LoadSpecCollisionGeometry(none.spec, "spec.json", error).has_value());
  EXPECT_TRUE(error.empty()) << "a spec without collision_geometry is not an error";
  std::filesystem::remove_all(directory);
}

TEST(JointSpaceStream, AStreamedReferenceDrivesTheLawWithItsVelocity) {
  // A setpoint spec without IK or filter: SetReference streams (q_r, dq_r), and inverse dynamics
  // commands M (kp e + kd (dq_r - dq)) + bias.
  constexpr std::string_view kStream = R"({"jsc": {"ik": null, "filter": null}})";
  ControllerSpec const spec = ParseOrFail(kStream);
  EXPECT_EQ(SerializeControllerSpec(spec).find("\"filter\""), std::string::npos);
  for (TunableValue const& tunable : TunableValues(spec)) {
    EXPECT_EQ(tunable.path.find("jsc.filter"), std::string::npos) << tunable.path;
  }
  std::string error;
  std::unique_ptr<ControllerBase> base = CreateController(ArmSetup(kStream), error);
  ASSERT_NE(base, nullptr) << error;
  auto& controller = dynamic_cast<JointSpaceController&>(*base);
  RobotState const state = MakeState({0.2, 0.5, 0.8}, {0.1, -0.2, 0.3}, 0.0, 0.0);
  ASSERT_EQ(controller.Reset(state), Status::Ok);
  JointReference reference{
      .position = Eigen::Vector3d{0.21, 0.49, 0.81},
      .velocity = Eigen::Vector3d{0.12, -0.18, 0.28},
      .acceleration = Eigen::Vector3d::Zero(),
      .trajectoryId = {}};
  ASSERT_EQ(controller.SetReference(reference), Status::Ok);
  RobotCommand command{3};
  ASSERT_EQ(controller.Update(state, command), Status::Ok);
  ASSERT_EQ(controller.Diagnostics().effortClampedTicks, 0U) << "the law must be unclamped here";
  EXPECT_TRUE(command.velocity.isApprox(reference.velocity));

  // The spec's rotor inertia is part of M.
  ModelWorkspace workspace{CreateRobotModel(ArmSetup(kStream), error)};
  ASSERT_EQ(workspace.Update(state), Status::Ok);
  Eigen::Vector3d const acceleration =
      400.0 * (reference.position - state.q) + 40.0 * (reference.velocity - state.dq);
  Eigen::Vector3d const expected = workspace.MassMatrix() * acceleration + workspace.Bias();
  EXPECT_LE((command.effort - expected).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(JointSpaceIk, AMovingResetStartsTheReferenceAtTheSeededVelocity) {
  // A jerk IK reset with a seed streams the seeded velocity and acceleration from its first tick,
  // where a plain reset starts at rest; the velocity formulation refuses a moving seed.
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  JointSpaceIkConfig config =
      std::get<JointSpaceControllerConfig>(ArmSetup(kJerkIk).spec.controller).ik.value();
  BindIkTasks(config, {"flange"});
  std::string error;
  std::unique_ptr<IkReferenceGenerator> const generator =
      IkReferenceGenerator::Create(model, config, error);
  ASSERT_NE(generator, nullptr) << error;
  RobotState const state = MakeState({0.2, 0.5, 0.8}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ReferenceSeed seed;
  seed.velocity = Eigen::Vector3d{0.3, -0.2, 0.1};
  seed.acceleration = Eigen::Vector3d{0.5, 0.0, -0.5};

  JointReference moving;
  ASSERT_EQ(generator->Reset(state, seed), Status::Ok);
  ASSERT_EQ(generator->Update(state, moving), Status::Ok);
  EXPECT_LT((moving.velocity - seed.velocity).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_LT((moving.acceleration - seed.acceleration).cwiseAbs().maxCoeff(), 1e-9);
  JointReference resting;
  ASSERT_EQ(generator->Reset(state), Status::Ok);
  ASSERT_EQ(generator->Update(state, resting), Status::Ok);
  EXPECT_LT(resting.velocity.cwiseAbs().maxCoeff(), 1e-9);

  JointSpaceIkConfig velocityConfig =
      std::get<JointSpaceControllerConfig>(
          ArmSetup(R"({"jsc": {"ik": {"position_weight": [1, 0, 0]}}})").spec.controller)
          .ik.value();
  BindIkTasks(velocityConfig, {"flange"});
  std::unique_ptr<IkReferenceGenerator> const velocity =
      IkReferenceGenerator::Create(model, velocityConfig, error);
  ASSERT_NE(velocity, nullptr) << error;
  EXPECT_EQ(velocity->Reset(state, seed), Status::InvalidConfig);
}

TEST(JointSpaceIk, AMovingResetRefusesAnAccelerationAloneAndANonFiniteTaskSeed) {
  // A seed's acceleration needs its velocity, and a seeded target filter reference must be finite.
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  JointSpaceIkConfig config =
      std::get<JointSpaceControllerConfig>(ArmSetup(kJerkIk).spec.controller).ik.value();
  BindIkTasks(config, {"flange"});
  std::string error;
  std::unique_ptr<IkReferenceGenerator> const generator =
      IkReferenceGenerator::Create(model, config, error);
  ASSERT_NE(generator, nullptr) << error;
  RobotState const state = MakeState({0.2, 0.5, 0.8}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ReferenceSeed accelerating;
  accelerating.acceleration = Eigen::Vector3d{0.5, 0.0, -0.5};
  ReferenceSeed nonFinite;
  nonFinite.tasks.emplace_back().twist[0] = std::nan("");

  EXPECT_EQ(generator->Reset(state, accelerating), Status::InvalidState);
  EXPECT_EQ(generator->Reset(state, nonFinite), Status::InvalidState);
  nonFinite.tasks[0].twist[0] = 0.0;
  EXPECT_EQ(generator->Reset(state, nonFinite), Status::Ok);
}

TEST(JointSpaceIk, APostureTargetSetAfterResetIsPursuedAsOneConfiguredAtReset) {
  // Two IKs hold the same goal: one configured with posture target p, one given p by
  // SetPostureTarget after its reset. Their references must match; a wrong-sized target is refused.
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  ControllerSetup const setup = ArmSetup(
      R"({"jsc": {"ik": {"position_weight": [1, 0, 0], "posture": {"weight": 0.5, "gain": 3}}}})");
  JointSpaceIkConfig config =
      std::get<JointSpaceControllerConfig>(setup.spec.controller).ik.value();
  BindIkTasks(config, {"flange"});
  Eigen::Vector3d const posture{0.5, 0.2, 0.4};
  JointSpaceIkConfig configured = config;
  configured.postureTarget = posture;
  std::string error;
  std::unique_ptr<IkReferenceGenerator> const set =
      IkReferenceGenerator::Create(model, config, error);
  std::unique_ptr<IkReferenceGenerator> const reference =
      IkReferenceGenerator::Create(model, configured, error);
  ASSERT_TRUE(set != nullptr && reference != nullptr) << error;
  RobotState state = MakeState({0.2, 0.5, 0.8}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(set->Reset(state), Status::Ok);
  ASSERT_EQ(reference->Reset(state), Status::Ok);
  EXPECT_EQ(set->SetPostureTarget(Eigen::Vector2d::Zero()), Status::InvalidGoal);
  ASSERT_EQ(set->SetPostureTarget(posture), Status::Ok);

  JointReference fromSet;
  JointReference fromReference;
  for (int tick = 0; tick < 200; ++tick) {
    state.time = tick * kTick;
    ASSERT_EQ(set->Update(state, fromSet), Status::Ok);
    ASSERT_EQ(reference->Update(state, fromReference), Status::Ok);
  }
  EXPECT_EQ(fromSet.position, fromReference.position);
  EXPECT_GT((fromSet.position - state.q).norm(), 1e-3);
}

TEST(JointSpaceIk, TheTargetFilterLimitsTranslationAlongTheBindingsFilterFrame) {
  ControllerSetup setup = ArmSetup(R"({"jsc": {"ik": {"target_filter": {
      "max_linear_velocity": [0.2, 0.8, 0.5], "max_linear_acceleration": [1, 4, 2.5],
      "max_linear_jerk": [20, 80, 50]}}}})");
  Eigen::Matrix3d const rootFromBase =
      Eigen::AngleAxisd(1.05, Eigen::Vector3d{0.3, -0.2, 0.9}.normalized()).toRotationMatrix();
  setup.binding.taskFilterFrames = {rootFromBase};
  std::string error;
  std::unique_ptr<ControllerBase> controller = CreateController(setup, error);
  ASSERT_NE(controller, nullptr) << error;
  auto* jsc = dynamic_cast<JointSpaceController*>(controller.get());
  ASSERT_TRUE(jsc != nullptr && jsc->Ik() != nullptr);
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  RobotState const state = MakeState({0.2, 0.5, 0.8}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(jsc->Reset(state), Status::Ok);
  pinocchio::SE3 goal = FlangePose(model, state.q);
  goal.translation() += Eigen::Vector3d{0.06, -0.04, 0.03};
  ASSERT_EQ(jsc->SetTaskGoal(0, goal, 0.0), Status::Ok);

  PosePlanRecord const* plan = jsc->Ik()->TaskPlan(0);
  ASSERT_NE(plan, nullptr);
  PoseTrajectoryFilterConfig const& limits =
      *std::get<JointSpaceControllerConfig>(setup.spec.controller).ik->targetFilter;
  FrameReference rest;
  rest.pose = plan->startPose;
  auto framed = PoseTrajectoryFilter::Create(limits, rootFromBase);
  auto unframed = PoseTrajectoryFilter::Create(limits);
  framed->Reset(rest, 0.0);
  unframed->Reset(rest, 0.0);
  ASSERT_EQ(framed->SetGoal(goal, 0.0), Status::Ok);
  ASSERT_EQ(unframed->SetGoal(goal, 0.0), Status::Ok);
  EXPECT_NEAR(plan->duration, framed->ActivePlan().duration, 1e-12);
  EXPECT_GT(std::abs(plan->duration - unframed->ActivePlan().duration), 1e-3);

  JointSpaceIkConfig config =
      std::get<JointSpaceControllerConfig>(setup.spec.controller).ik.value();
  BindIkTasks(config, {"flange"});
  config.targetFilterFrames = {rootFromBase, rootFromBase};
  EXPECT_EQ(IkReferenceGenerator::Create(model, config, error), nullptr);
  EXPECT_NE(error.find("one per IK task"), std::string::npos) << error;
}

TEST(JointSpaceIk, TheTargetFilterPlansAreLoggedAndSerializeExactly) {
  ControllerSetup setup = ArmSetup();
  setup.binding.logCapacity = 8;
  std::string error;
  std::unique_ptr<ControllerBase> controller = CreateController(setup, error);
  ASSERT_NE(controller, nullptr) << error;
  auto* jsc = dynamic_cast<JointSpaceController*>(controller.get());
  ASSERT_TRUE(jsc != nullptr && jsc->Ik() != nullptr);
  std::shared_ptr<RobotModel const> const model = CreateOrFail(ArmConfig());
  RobotState const state = MakeState({0.2, 0.5, 0.8}, Eigen::Vector3d::Zero(), 0.0, 0.0);

  ASSERT_EQ(jsc->Reset(state), Status::Ok);
  PosePlanRecord record;
  ASSERT_TRUE(jsc->Log().PosePlans().TryPop(record)) << "the reset plan";
  EXPECT_EQ(record.id.ToString(), jsc->Ik()->TaskPlan(0)->id.ToString());

  pinocchio::SE3 goal = FlangePose(model, state.q);
  goal.translation() += Eigen::Vector3d{0.03, -0.02, 0.02};
  ASSERT_EQ(jsc->SetTaskGoal(0, goal, 0.25), Status::Ok);
  ASSERT_TRUE(jsc->Log().PosePlans().TryPop(record)) << "the goal plan";
  EXPECT_EQ(record.id.ToString(), jsc->Ik()->TaskPlan(0)->id.ToString());
  EXPECT_TRUE(record.targetPose.isApprox(goal, 1e-12));
  EXPECT_FALSE(jsc->Log().PosePlans().TryPop(record));

  std::string const json = SerializePosePlanRecord(record);
  EXPECT_NE(json.find(record.id.ToString()), std::string::npos) << json;
  double startTime = 0.0;
  double duration = 0.0;
  ASSERT_EQ(
      std::sscanf(
          json.c_str() + json.find("\"start_time\":"),
          "\"start_time\":%lf,\"duration\":%lf",
          &startTime,
          &duration),
      2)
      << json;
  EXPECT_EQ(startTime, record.startTime);
  EXPECT_EQ(duration, record.duration);
}

} // namespace
} // namespace superdex::control
