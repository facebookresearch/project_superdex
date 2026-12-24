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

#include <superdex/control/collision_geometry.h>
#include <superdex/control/controller_spec.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::CreateOrFail;

/* A spec for the 3-DOF test arm. Scalars stand for every joint where the schema allows it. */
constexpr std::string_view kOscSpec = R"({
  "description": "test arm",
  "armature": [0.1, 0.2, 0.3],
  "effort_limits": [40.0, 30.0, 20.0],
  "velocity_limits": 2.5,
  "effort_limit_scale": 0.8,
  "hold_stiffness": 100.0,
  "hold_damping": [20.0, 21.0, 22.0],
  "osc_qp": {
    "task": {
      "stiffness": [400, 400, 400, 121, 121, 121],
      "damping": [40, 40, 40, 22, 22, 22],
      "weights": [100, 100, 100, 10, 10, 10],
      "feed_forward": {"linear_velocity": 0.5, "angular_velocity": 0, "linear_acceleration": 0,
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

/* Merges overrides into json and parses the result for the 3-joint arm, as hosts do. */
std::optional<ControllerSpec>
MergeAndParse(std::string_view json, std::string_view overrides, std::string& error) {
  std::optional<std::string> const merged = MergeControllerSpec(json, overrides, error);
  return merged ? ParseControllerSpec(*merged, 3, error) : std::nullopt;
}

ControllerSpec ParseOrFail(std::string_view json, std::string_view overrides = {}) {
  std::string error;
  std::optional<ControllerSpec> spec = MergeAndParse(json, overrides, error);
  if (!spec) {
    throw std::runtime_error(error);
  }
  return *std::move(spec);
}

std::string ParseError(std::string_view json, std::string_view overrides = {}) {
  std::string error;
  EXPECT_FALSE(MergeAndParse(json, overrides, error).has_value());
  return error;
}

OscQpControllerConfig Osc(ControllerSpec const& spec) {
  return std::get<OscQpControllerConfig>(spec.controller);
}

TEST(ControllerSpec, TheSpecDefinesTheModelAndAWorkingController) {
  ControllerSpec const spec = ParseOrFail(kOscSpec);
  RobotModelConfig modelConfig = ArmConfig();
  modelConfig.frames = {{.name = "task", .parentFrame = "flange"}};
  ApplyControllerSpec(spec, modelConfig);
  std::shared_ptr<RobotModel const> const model = CreateOrFail(modelConfig);

  // The rotor inertia the controller uses is the spec's, read back from the Pinocchio model.
  pinocchio::Model const& pinocchioModel = model->PinocchioModel();
  Eigen::Vector3d armature;
  for (int joint = 0; joint < 3; ++joint) {
    pinocchio::JointIndex const id =
        pinocchioModel.getJointId(model->ControlledJointNames()[joint]);
    armature[joint] = pinocchioModel.armature[pinocchioModel.idx_vs[id]];
  }
  EXPECT_EQ(armature, Eigen::Vector3d(0.1, 0.2, 0.3));
  EXPECT_EQ(model->Limits().effort, Eigen::Vector3d(40.0, 30.0, 20.0));
  EXPECT_EQ(model->Limits().velocity, Eigen::Vector3d::Constant(2.5));

  OscQpControllerConfig config = Osc(spec);
  config.tasks[0].frame = "task";
  EXPECT_EQ(config.base.holdStiffness, Eigen::Vector3d::Constant(100.0));
  EXPECT_EQ(config.base.holdDamping, Eigen::Vector3d(20.0, 21.0, 22.0));
  EXPECT_EQ(config.base.effortLimitScale, 0.8);
  EXPECT_EQ(config.tasks[0].feedForward.linearVelocity, 0.5);
  std::string error;
  EXPECT_NE(OscQpController::Create(model, config, error), nullptr) << error;
}

TEST(ControllerSpec, OverridesReplaceOnlyTheValuesTheyName) {
  ControllerSpec const spec = ParseOrFail(
      kOscSpec, R"({"osc_qp": {"task": {"stiffness": [1, 2, 3, 4, 5, 6]}}, "hold_damping": 9})");

  Vector6d expectedStiffness;
  expectedStiffness << 1, 2, 3, 4, 5, 6;
  EXPECT_EQ(Osc(spec).tasks[0].stiffness, expectedStiffness);
  EXPECT_EQ(Osc(spec).base.holdDamping, Eigen::Vector3d::Constant(9.0));
  EXPECT_EQ(Osc(spec).tasks[0].damping, Osc(ParseOrFail(kOscSpec)).tasks[0].damping);
}

TEST(ControllerSpec, AMisspelledKeyIsAnErrorEvenInAnOverride) {
  EXPECT_NE(
      ParseError(kOscSpec, R"({"osc_qp": {"task": {"stifness": [1, 2, 3, 4, 5, 6]}}})")
          .find("unknown key osc_qp.task.stifness"),
      std::string::npos);
}

TEST(ControllerSpec, PerJointValuesMustMatchTheControlledJoints) {
  EXPECT_NE(
      ParseError(kOscSpec, R"({"armature": [0.1, 0.2]})").find("armature must be a number or"),
      std::string::npos);
}

TEST(ControllerSpec, EffortLimitScaleMustBeFiniteAndInRange) {
  std::string const expected = "effort_limit_scale must be finite and in (0, 1]";
  EXPECT_NE(ParseError(kOscSpec, R"({"effort_limit_scale": 0})").find(expected), std::string::npos);
  EXPECT_NE(
      ParseError(kOscSpec, R"({"effort_limit_scale": -0.1})").find(expected), std::string::npos);
  EXPECT_NE(
      ParseError(kOscSpec, R"({"effort_limit_scale": 1.1})").find(expected), std::string::npos);
}

TEST(ControllerSpec, ExactlyOneControllerIsSelected) {
  std::string const expected = "exactly one of osc_qp and jsc is required";
  EXPECT_NE(ParseError(kOscSpec, R"({"jsc": {}})").find(expected), std::string::npos);
  EXPECT_NE(ParseError(kOscSpec, R"({"osc_qp": null})").find(expected), std::string::npos);
  EXPECT_EQ(
      ParseError(kOscSpec, R"({"osc_qp": null, "no_controller": {}})"),
      "controller spec: " + expected);
}

TEST(ControllerSpec, VelocityHorizonIsOptionalAndOneStepByDefault) {
  EXPECT_EQ(Osc(ParseOrFail(kOscSpec)).qp.velocityHorizon, 0.0);
  ControllerSpec const spec = ParseOrFail(kOscSpec, R"({"osc_qp": {"velocity_horizon": 0.02}})");
  EXPECT_EQ(Osc(spec).qp.velocityHorizon, 0.02);
  EXPECT_EQ(Osc(ParseOrFail(SerializeControllerSpec(spec))).qp.velocityHorizon, 0.02);
  EXPECT_NE(
      ParseError(kOscSpec, R"({"osc_qp": {"velocity_horizon": "long"}})").find("velocity_horizon"),
      std::string::npos);
}

TEST(ControllerSpec, TheActiveSetSolverIsTheOnlySolver) {
  EXPECT_TRUE(Osc(ParseOrFail(kOscSpec)).qp.activeSetSolver);
  EXPECT_TRUE(
      Osc(ParseOrFail(kOscSpec, R"({"osc_qp": {"active_set_solver": true}})")).qp.activeSetSolver);
  EXPECT_NE(
      ParseError(kOscSpec, R"({"osc_qp": {"active_set_solver": false}})")
          .find("active_set_solver false is no longer supported"),
      std::string::npos);
}

TEST(ControllerSpec, TheSolverObjectAndEachOfItsKeysAreOptional) {
  QpSolverSettings const defaults;
  QpSolverSettings const none =
      Osc(ParseOrFail(kOscSpec, R"({"osc_qp": {"solver": null}})")).qp.solver;
  EXPECT_EQ(none.constraintViolationTolerance, defaults.constraintViolationTolerance);
  EXPECT_EQ(none.maxIterations, defaults.maxIterations);
  QpSolverSettings const one =
      Osc(ParseOrFail(
              kOscSpec,
              R"({"osc_qp": {"solver": {"eps_abs": null, "eps_rel": null, "rho": null,
                  "adaptive_rho": null, "max_iterations": null,
                  "inaccurate_residual_tolerance": null,
                  "constraint_violation_tolerance": 0.001}}})"))
          .qp.solver;
  EXPECT_EQ(one.constraintViolationTolerance, 0.001);
  EXPECT_EQ(one.epsAbs, defaults.epsAbs);
  EXPECT_EQ(one.inaccurateResidualTolerance, defaults.inaccurateResidualTolerance);
}

TEST(ControllerSpec, SerializingAndParsingGivesTheSameSpec) {
  ControllerSpec const spec = ParseOrFail(kOscSpec, R"({"collision_geometry": "arms.json"})");
  std::string const written = SerializeControllerSpec(spec);

  EXPECT_EQ(spec.collisionGeometry, "arms.json");
  EXPECT_EQ(SerializeControllerSpec(ParseOrFail(written)), written);
}

TEST(CollisionGeometry, ParsesBodiesAndPairsStrictly) {
  constexpr std::string_view kGeometry = R"({
    "provenance": {"generator": "test"},
    "bodies": [
      {"name": "upper", "frame": "link2", "type": "capsule", "start": [0, 0, 0],
       "end": [0.3, 0, 0], "radius": 0.04, "provenance": {"volume_ratio": 1.2}},
      {"name": "table", "frame": "world", "type": "sphere", "center": [0, 0, -1], "radius": 0.5}
    ],
    "pairs": [{"first": "upper", "second": "table"}]
  })";
  std::string error;
  std::optional<CollisionGeometry> const geometry = ParseCollisionGeometry(kGeometry, error);
  ASSERT_TRUE(geometry.has_value()) << error;
  ASSERT_EQ(geometry->bodies.size(), 2U);
  EXPECT_EQ(geometry->bodies[0].end, Eigen::Vector3d(0.3, 0.0, 0.0));
  EXPECT_EQ(geometry->bodies[1].start, geometry->bodies[1].end);
  EXPECT_EQ(geometry->pairs[0].second, "table");

  std::string const unknownKey =
      std::string(kGeometry).insert(kGeometry.find("\"radius\": 0.5"), "\"colour\": 1, ");
  EXPECT_FALSE(ParseCollisionGeometry(unknownKey, error).has_value());
  EXPECT_NE(error.find("colour"), std::string::npos) << error;
  std::string const unknownBody =
      std::string(kGeometry).replace(kGeometry.find("\"table\"}"), 7, "\"chair\"");
  EXPECT_FALSE(ParseCollisionGeometry(unknownBody, error).has_value());
  EXPECT_NE(error.find("chair"), std::string::npos) << error;
}

TEST(CollisionGeometry, ParsesBoxesStrictlyAndWritesThemBack) {
  constexpr std::string_view kGeometry = R"({
    "provenance": {},
    "bodies": [
      {"name": "hand", "frame": "link2", "type": "sphere", "center": [0, 0, 0], "radius": 0.05},
      {"name": "table", "frame": "world", "type": "box", "center": [0.5, 0, -0.1],
       "half_extents": [0.4, 0.6, 0.02], "rotation": [0, 0, 0.6, 0.8]}
    ],
    "pairs": [{"first": "hand", "second": "table"}]
  })";
  std::string error;
  std::optional<CollisionGeometry> const geometry = ParseCollisionGeometry(kGeometry, error);
  ASSERT_TRUE(geometry.has_value()) << error;
  CollisionBody const& table = geometry->bodies[1];
  EXPECT_EQ(table.shape, CollisionShape::Box);
  EXPECT_EQ(geometry->bodies[0].shape, CollisionShape::SweptSphere);
  EXPECT_EQ(table.start, Eigen::Vector3d(0.5, 0.0, -0.1));
  EXPECT_EQ(table.end, table.start);
  EXPECT_EQ(table.halfExtents, Eigen::Vector3d(0.4, 0.6, 0.02));
  EXPECT_TRUE(table.rotation.isApprox(Eigen::Quaterniond(0.8, 0.0, 0.0, 0.6)));
  std::string const written = SerializeCollisionGeometry(*geometry);
  std::optional<CollisionGeometry> const reread = ParseCollisionGeometry(written, error);
  ASSERT_TRUE(reread.has_value()) << error;
  EXPECT_EQ(SerializeCollisionGeometry(*reread), written);

  struct Case {
    std::string_view name;
    std::string_view from;
    std::string_view to;
    std::string_view message;
  };
  for (Case const& testCase : std::vector<Case>{
           {"radius on a box", R"("rotation")", R"("radius": 0.1, "rotation")", "radius"},
           {"non-unit rotation", "[0, 0, 0.6, 0.8]", "[0, 0, 0.6, 0.9]", "unit quaternion"},
           {"flat box", "[0.4, 0.6, 0.02]", "[0.4, 0.6, 0]", "half_extents"},
           {"two boxes",
            R"("type": "sphere", "center": [0, 0, 0], "radius": 0.05)",
            R"("type": "box", "center": [0, 0, 0], "half_extents": [0.1, 0.1, 0.1])",
            "two boxes"},
       }) {
    std::string document(kGeometry);
    ASSERT_NE(document.find(testCase.from), std::string::npos) << testCase.name;
    document.replace(document.find(testCase.from), testCase.from.size(), testCase.to);
    EXPECT_FALSE(ParseCollisionGeometry(document, error).has_value()) << testCase.name;
    EXPECT_NE(error.find(testCase.message), std::string::npos) << testCase.name << ": " << error;
  }
}

TEST(ControllerSpec, TunableValuesCanBeReadAndSet) {
  ControllerSpec spec = ParseOrFail(kOscSpec);
  std::vector<TunableValue> const values = TunableValues(spec);
  auto const stiffness = std::ranges::find_if(
      values, [](TunableValue const& value) { return value.path == "osc_qp.task.stiffness"; });
  ASSERT_NE(stiffness, values.end());
  EXPECT_EQ(stiffness->value, Eigen::VectorXd(Osc(spec).tasks[0].stiffness));

  Eigen::VectorXd const stiffer = Eigen::VectorXd::Constant(6, 300.0);
  EXPECT_TRUE(SetTunableValue(spec, "osc_qp.task.stiffness", stiffer));
  EXPECT_EQ(Eigen::VectorXd(Osc(spec).tasks[0].stiffness), stiffer);
  EXPECT_TRUE(SetTunableValue(spec, "osc_qp.posture.damping", Eigen::Vector3d{1.0, 2.0, 3.0}));
  EXPECT_FALSE(SetTunableValue(spec, "osc_qp.task.stiffness", Eigen::VectorXd::Constant(5, 1.0)));
  EXPECT_FALSE(SetTunableValue(spec, "effort_limits", Eigen::Vector3d::Constant(1.0)))
      << "limits are structural, not tunable";
}

constexpr std::string_view kFixedGainSpec = R"({
    "armature": 0.1, "effort_limits": 40, "velocity_limits": 2.5,
    "effort_limit_scale": 0.9, "hold_stiffness": 100, "hold_damping": 20,
    "jsc": {"feedback_law": "fixed_gain", "stiffness": [300, 200, 100], "damping": 20,
            "velocity_feed_forward": true, "acceleration_feed_forward": true,
            "setpoint_mode": false,
            "filter": {"max_velocity": 1, "max_acceleration": 2, "max_jerk": 10}}
  })";

TEST(ControllerSpec, JointSpaceFeedForwardFlagsAreTunable) {
  ControllerSpec spec = ParseOrFail(kFixedGainSpec);
  std::vector<TunableValue> const values = TunableValues(spec);
  auto const acceleration = std::ranges::find_if(
      values, [](auto const& value) { return value.path == "jsc.acceleration_feed_forward"; });
  ASSERT_NE(acceleration, values.end());
  EXPECT_EQ(acceleration->value, Eigen::VectorXd::Constant(1, 1.0));

  EXPECT_TRUE(SetTunableValue(spec, "jsc.acceleration_feed_forward", Eigen::VectorXd::Zero(1)));
  EXPECT_TRUE(SetTunableValue(spec, "jsc.velocity_feed_forward", Eigen::VectorXd::Zero(1)));
  auto const& jsc = std::get<JointSpaceControllerConfig>(spec.controller);
  EXPECT_FALSE(jsc.accelerationFeedForward);
  EXPECT_FALSE(jsc.velocityFeedForward);
  EXPECT_FALSE(SetTunableValue(spec, "jsc.velocity_feed_forward", Eigen::VectorXd::Zero(2)));
}

TEST(ControllerSpec, JointSpaceSpec) {
  ControllerSpec const spec = ParseOrFail(kFixedGainSpec);
  auto const& jsc = std::get<JointSpaceControllerConfig>(spec.controller);
  EXPECT_EQ(jsc.feedbackLaw, JointFeedbackLaw::FixedGain);
  EXPECT_EQ(jsc.stiffness, Eigen::Vector3d(300.0, 200.0, 100.0));
  EXPECT_EQ(jsc.filter.maxJerk, Eigen::Vector3d::Constant(10.0));
  EXPECT_TRUE(jsc.velocityFeedForward && jsc.accelerationFeedForward);
  EXPECT_EQ(jsc.base.holdStiffness, Eigen::Vector3d::Constant(100.0));

  // Each law reads only its own gains; the other law's are unknown keys.
  EXPECT_NE(ParseError(kFixedGainSpec, R"({"jsc": {"kp": 100}})").find("kp"), std::string::npos);
}

TEST(ControllerSpec, InverseDynamicsSpecWithQpRoundTrips) {
  ControllerSpec const spec = ParseOrFail(kFixedGainSpec, R"({"jsc": {
        "feedback_law": "inverse_dynamics", "stiffness": null, "damping": null,
        "kp": 400, "kd": 40,
        "qp": {"acceleration_weights": 0, "effort_weights": 0, "effort_smoothing": 0,
               "position_margin": 0.05, "velocity_margin": 0.1, "position_preview": 0.2,
               "solver": {"eps_abs": 1e-7, "eps_rel": 1e-8, "rho": 0.1, "adaptive_rho": true,
                          "max_iterations": 1000, "inaccurate_residual_tolerance": 1e-4,
                          "constraint_violation_tolerance": 1e-5}}}})");
  auto const& jsc = std::get<JointSpaceControllerConfig>(spec.controller);
  EXPECT_EQ(jsc.feedbackLaw, JointFeedbackLaw::InverseDynamics);
  EXPECT_EQ(jsc.kp, Eigen::Vector3d::Constant(400.0));
  ASSERT_TRUE(jsc.qp.has_value());
  EXPECT_EQ(jsc.qp->velocityMargin, Eigen::Vector3d::Constant(0.1));

  std::string const serialized = SerializeControllerSpec(spec);
  EXPECT_EQ(SerializeControllerSpec(ParseOrFail(serialized)), serialized);
}

TEST(ControllerSpec, VelocityEnvelopeAndIkVelocityScaleRoundTrip) {
  ControllerSpec const plain = ParseOrFail(kOscSpec);
  EXPECT_TRUE(plain.limits.velocityEnvelope.Empty());
  EXPECT_EQ(SerializeControllerSpec(plain).find("velocity_envelope"), std::string::npos);

  ControllerSpec const spec = ParseOrFail(kOscSpec, R"({"velocity_envelope": {
        "position_lower": [-2.7501, -1.7918, 0.54092], "position_upper": [2.7501, 1.7918, 4.5205],
        "gain": [12, 5.17, 11], "offset": [0.3, 0.2, 0.35]}})");
  EXPECT_EQ(spec.limits.velocityEnvelope.gain, (Eigen::Vector3d{12.0, 5.17, 11.0}));
  EXPECT_EQ(spec.limits.velocityEnvelope.positionLower[2], 0.54092);
  std::string const written = SerializeControllerSpec(spec);
  EXPECT_EQ(SerializeControllerSpec(ParseOrFail(written)), written);

  RobotModelConfig model = ArmConfig();
  ApplyControllerSpec(spec, model);
  EXPECT_EQ(model.limitOverrides.velocityEnvelope.offset, (Eigen::Vector3d{0.3, 0.2, 0.35}));

  EXPECT_NE(
      ParseError(kOscSpec, R"({"velocity_envelope": {"gain": [1, 1, 1]}})")
          .find("velocity_envelope"),
      std::string::npos);
}

TEST(ControllerSpec, IkVelocityScaleIsOptionalAndRoundTrips) {
  ControllerSpec const spec = ParseOrFail(kFixedGainSpec, R"({"jsc": {
        "feedback_law": "inverse_dynamics", "stiffness": null, "damping": null,
        "kp": 400, "kd": 40,
        "ik": {"solve_rate": 200, "velocity_hold": "first_order", "damping": 0.001, "gain": 30,
               "position_weight": [1, 1, 1], "orientation_weight": [0.1, 0.1, 0.1],
               "joint_limits": {"mode": "damper", "margin": 0.05, "influence": 0.1,
                                "stop_distance": 0.0025},
               "reference_velocity_cutoff": 10, "velocity_scale": 0.9}}})");
  auto const& jsc = std::get<JointSpaceControllerConfig>(spec.controller);
  ASSERT_TRUE(jsc.ik.has_value());
  EXPECT_EQ(jsc.ik->ik.velocityScale, 0.9);
  std::string const written = SerializeControllerSpec(spec);
  EXPECT_NE(written.find("velocity_scale"), std::string::npos);
  EXPECT_EQ(SerializeControllerSpec(ParseOrFail(written)), written);
}

TEST(ControllerSpec, IkJointCouplingsAreOptionalAndRoundTrip) {
  ControllerSpec const spec = ParseOrFail(kFixedGainSpec, R"({"jsc": {
        "feedback_law": "inverse_dynamics", "stiffness": null, "damping": null,
        "kp": 400, "kd": 40,
        "ik": {"solve_rate": 200, "velocity_hold": "first_order", "damping": 0.001, "gain": 30,
               "position_weight": [1, 1, 1], "orientation_weight": [0.1, 0.1, 0.1],
               "joint_limits": {"mode": "damper", "margin": 0.05, "influence": 0.1,
                                "stop_distance": 0.0025,
                                "couplings": [{"first": 1, "second": 2, "intercept": 1.9,
                                               "slope": 1.025, "margin": 0.14, "influence": 0.3,
                                               "max_approach_speed": 1}]},
               "reference_velocity_cutoff": 10}}})");
  auto const& jsc = std::get<JointSpaceControllerConfig>(spec.controller);
  ASSERT_TRUE(jsc.ik.has_value());
  ASSERT_EQ(jsc.ik->ik.jointLimits.couplings.size(), 1);
  EXPECT_EQ(jsc.ik->ik.jointLimits.couplings[0].slope, 1.025);
  std::string const written = SerializeControllerSpec(spec);
  EXPECT_EQ(SerializeControllerSpec(ParseOrFail(written)), written);
}

} // namespace
} // namespace superdex::control
