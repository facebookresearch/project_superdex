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

#include <superdex_lab/controllers/lab_joint_actuators.h>
#include <superdex_lab/controllers/lab_joint_pd.h>

#include <superdex_robotics/controllers/controller_basic_jsc_pd.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/superdex_robotics.h>

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.hpp> // the helpers' definitions, in one source
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

using namespace mochi;
using namespace mochi::test;
using namespace superdex::lab;
using superdex::robotics::ControllerBasicJscPd;
using superdex::robotics::ControllerHandle;
using superdex::robotics::ControllerInputKind;
using superdex::robotics::ControllerRecordingSink;
using superdex::robotics::ControllerScalarValues;
using superdex::robotics::RoboticsContext;

namespace {

constexpr int kNumDofs = 3;
constexpr real kDt = 0.01_r;
std::vector<real> const kNominalViscous{0.1_r, 0.2_r, 0.3_r};

/* Keeps what a controller records: constants by name, and the last row of each series field. */
class RecordingSink final : public ControllerRecordingSink {
 public:
  void WriteConstantScalars(std::string_view name, Span<real const> values, Error& /*error*/)
      override {
    constants[std::string{name}].assign(values.begin(), values.end());
  }
  void WriteConstantTransform(
      std::string_view /*name*/,
      TransformRT const& /*value*/,
      Error& /*error*/) override {}
  void WriteScalars(
      std::string_view /*seriesName*/,
      Span<ControllerScalarValues const> fields,
      Error& /*error*/) override {
    for (ControllerScalarValues const& field : fields) {
      series[std::string{field.name}].assign(field.values.begin(), field.values.end());
    }
  }
  void WriteTransform(
      std::string_view /*seriesName*/,
      TransformRT const& /*value*/,
      Error& /*error*/) override {}

  std::map<std::string, std::vector<real>> constants;
  std::map<std::string, std::vector<real>> series;
};

/* A three-joint revolute chain (joints "joint0".."joint2", one DOF each) at rest without gravity,
 * with nominal viscous friction, driven by a LAB_JOINT_PD. */
class LabJointPdTest : public testing::Test {
 protected:
  void SetUp() override {
    _mochiContext = mochi::CreateContext(0);
    _scene = _mochiContext->CreateScene("LabJointPdTest");
    _scene->SetGravity(Real3(0_r, 0_r, 0_r));
    _botsCtx = superdex::robotics::CreateRoboticsContext();
    RegisterLabControllers(*_botsCtx);

    auto&& [coordinates, connectivity] = CreateMinimalTetMeshUnitCube();
    auto const shape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ExpectOK{});
    ArticulatedActorParams params;
    params.name = "Robot";
    params.joints.resize(kNumDofs);
    params.links.resize(kNumDofs);
    for (int i = 0; i < kNumDofs; ++i) {
      params.joints[i].name = DynamicString("joint") + DynamicString(std::to_string(i));
      params.joints[i].type = ArticulatedJointType::Revolute;
      params.joints[i].axis = Real3{0_r, 0_r, 1_r};
      if (i > 0) {
        params.joints[i].parentLinkFromJoint = TransformRT{Real3{1_r, 0_r, 0_r}};
      }
      params.links[i].name = DynamicString("link") + DynamicString(std::to_string(i));
      params.links[i].parentLink = i - 1;
      params.links[i].shape = shape;
      params.links[i].density = 1000_r;
    }
    _robot = _scene->CreateArticulatedActor(params, ExpectOK{});
    SetViscous(kNominalViscous);
    _pd = &Create("pd");
  }

  void TearDown() override {
    superdex::robotics::DestroyRoboticsContext(_botsCtx);
    _mochiContext->DestroyScene(_scene);
    mochi::DestroyContext(_mochiContext);
  }

  LabJointPd& Create(std::string_view name) {
    ControllerHandle const handle =
        _botsCtx->CreateController("LAB_JOINT_PD", nullptr, _robot, name, ExpectOK{});
    return *static_cast<LabJointPd*>(_botsCtx->GetController(handle));
  }

  void SetViscous(std::vector<real> const& viscous) {
    Span<ArticulatedJointFrictionParams const> const current =
        _robot->GetArticulatedJointFrictionParams(ExpectOK{});
    std::vector<ArticulatedJointFrictionParams> friction(current.begin(), current.end());
    for (int i = 0; i < kNumDofs; ++i) {
      friction[i].viscous = viscous[i];
    }
    _robot->SetArticulatedJointFrictionParams(friction, ExpectOK{});
  }

  [[nodiscard]] std::vector<real> Viscous() const {
    std::vector<real> viscous;
    for (auto const& friction : _robot->GetArticulatedJointFrictionParams(ExpectOK{})) {
      viscous.push_back(friction.viscous);
    }
    return viscous;
  }

  /* Puts the robot at joint positions `q` moving at `qd`. */
  void SetState(std::vector<real> const& q, std::vector<real> const& qd) {
    _robot->SetArticulatedPoseFromJoints(q, ExpectOK{});
    _robot->SetArticulatedJointVelocities(qd, ExpectOK{});
  }

  static std::vector<real> Compute(LabJointPd& pd, std::vector<real> const& input) {
    std::vector<real> efforts(kNumDofs);
    pd.ComputeOutputFromInput(input, kDt, efforts, ExpectOK{});
    return efforts;
  }

  static LabJointPdParams Gains(real kp, real kd) {
    LabJointPdParams params;
    params.Kp = {kp, kp, kp};
    params.Kd = {kd, kd, kd};
    params.saturation = {-1_r, -1_r, -1_r};
    params.deadband = {0_r, 0_r, 0_r};
    return params;
  }

  /* A stock BASIC_JSC_PD on the same robot with the same gains. */
  ControllerBasicJscPd& StockPd(LabJointPdParams const& params) {
    ControllerHandle const handle =
        _botsCtx->CreateController("BASIC_JSC_PD", nullptr, _robot, "stock", ExpectOK{});
    auto& stock = *static_cast<ControllerBasicJscPd*>(_botsCtx->GetController(handle));
    ControllerBasicJscPd::Params stockParams;
    stockParams.Kp = params.Kp;
    stockParams.Kd = params.Kd;
    stockParams.saturation = params.saturation;
    stockParams.deadband = params.deadband;
    stock.SetParams(stockParams, ExpectOK{});
    return stock;
  }

  /* The stock PD's efforts toward `target` (every DOF) from the live state. */
  static std::vector<real> StockCompute(
      ControllerBasicJscPd& stock,
      std::vector<real> const& target) {
    ControllerBasicJscPd::Obsv obsv = stock.GetCurrentObservationsFromMochi(ExpectOK{});
    obsv.dt = kDt;
    ControllerBasicJscPd::Target t;
    t.targetPose.assign(target.begin(), target.end());
    Span<real const> const out = stock.ComputeOutput(obsv, t, ExpectOK{});
    return {out.begin(), out.end()};
  }

  [[nodiscard]] std::vector<real> Pose() const {
    std::vector<real> pose(kNumDofs);
    _robot->GetArticulatedPose(pose, ExpectOK{});
    return pose;
  }

  /* Applies `efforts` as the robot's forces and steps the scene. */
  void Advance(std::vector<real> const& efforts) {
    std::vector<int> dofs(kNumDofs);
    std::iota(dofs.begin(), dofs.end(), 0);
    std::vector<experimental::ControlType> const types(kNumDofs, experimental::ControlType::Force);
    experimental::SetArticulatedForceAndTargetPose(_robot, efforts, types, dofs, ExpectOK{});
    _scene->Step(kDt);
  }

  static void ExpectBitwiseEqual(real actual, real expected) {
    EXPECT_EQ(std::memcmp(&actual, &expected, sizeof(real)), 0) << actual << " vs " << expected;
  }

  static void ExpectNear(std::vector<real> const& actual, std::vector<real> const& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i], 1e-5_r) << "DOF " << i;
    }
  }

  Context* _mochiContext = nullptr;
  Scene* _scene = nullptr;
  RoboticsContext* _botsCtx = nullptr;
  Actor* _robot = nullptr;
  LabJointPd* _pd = nullptr;
};

/* It outputs clamp(Kp*e - Kd*qdot, +-E) + Kd*qdot, reports the clipped PD as the net effort, and
 * adds nothing for a target step. */
TEST_F(LabJointPdTest, OutputsTheClippedPdLaw) {
  std::vector<real> const kp{1.5_r, 2.2_r, 0.65_r};
  std::vector<real> const kd{0.02_r, 0.04_r, 0.06_r};
  std::vector<real> const effortLimit{0.3_r, 0.5_r, 0.21_r};
  std::vector<real> const q{0.1_r, -0.2_r, 0.05_r};
  std::vector<real> const qd{1_r, -3_r, 2_r};
  std::vector<real> const target{0.5_r, -0.1_r, -0.2_r};

  LabJointPdParams params;
  params.Kp = {kp[0], kp[1], kp[2]};
  params.Kd = {kd[0], kd[1], kd[2]};
  params.saturation = {effortLimit[0], effortLimit[1], effortLimit[2]};
  params.deadband = {0_r, 0_r, 0_r};
  _pd->SetParams(params, ExpectOK{});

  SetState(q, qd);
  Compute(*_pd, {0_r, 0_r, 0_r}); // a target step follows
  std::vector<real> const output = Compute(*_pd, target);

  std::vector<real> expectedNet;
  std::vector<real> expectedOutput;
  for (int i = 0; i < kNumDofs; ++i) {
    real const pd = kp[i] * (target[i] - q[i]) - kd[i] * qd[i];
    real const net = std::clamp(pd, -effortLimit[i], effortLimit[i]);
    expectedNet.push_back(net);
    expectedOutput.push_back(net + kd[i] * qd[i]);
  }
  // DOF 0 saturates high, DOF 1 does not, DOF 2 saturates low
  ASSERT_EQ(expectedNet[0], effortLimit[0]);
  ASSERT_LT(std::abs(expectedNet[1]), effortLimit[1]);
  ASSERT_EQ(expectedNet[2], -effortLimit[2]);
  ExpectNear(output, expectedOutput);
  Span<real const> const net = _pd->NetEfforts();
  ExpectNear({net.begin(), net.end()}, expectedNet);
}

/* The joints' viscous friction is the nominal value plus Kd after SetParams, SetGains and Reset. */
TEST_F(LabJointPdTest, OwnsItsJointsViscousFriction) {
  auto const nominalPlus = [](real kd) {
    std::vector<real> viscous = kNominalViscous;
    for (real& v : viscous) {
      v += kd;
    }
    return viscous;
  };
  _pd->SetParams(Gains(1_r, 0.05_r), ExpectOK{});
  ExpectNear(Viscous(), nominalPlus(0.05_r));

  std::vector<real> const randomized{0.1_r, 0.1_r, 0.1_r}; // gain randomization
  _pd->SetGains(LabJointPd::Gain::Damping, randomized, ExpectOK{});
  ExpectNear(Viscous(), nominalPlus(0.1_r));
  Span<real const> const kd = _pd->GetGains(LabJointPd::Gain::Damping);
  EXPECT_EQ(std::vector<real>(kd.begin(), kd.end()), randomized);

  SetViscous({0_r, 0_r, 0_r}); // something else wrote the joints
  _pd->Reset();
  ExpectNear(Viscous(), nominalPlus(0.1_r));

  _pd->SetGains(LabJointPd::Gain::Damping, std::vector<real>(kNumDofs, 0_r), ExpectOK{});
  ExpectNear(Viscous(), kNominalViscous);
}

/* Before its params are set, Reset leaves the joints' viscous friction alone. */
TEST_F(LabJointPdTest, ResetBeforeParamsLeavesViscousFrictionAlone) {
  std::vector<real> const viscous{0.4_r, 0.5_r, 0.6_r};
  SetViscous(viscous);
  _pd->Reset();
  ExpectNear(Viscous(), viscous);
}

/* initArgs.joints restricts the controller to those joints' DOFs: zero output elsewhere, and it
 * writes only those joints' viscous friction. */
TEST_F(LabJointPdTest, DrivesOnlyItsJoints) {
  _pd->ConfigureFromSceneEntry(
      R"({"Kp": [1, 1, 1], "Kd": [0.1, 0.1, 0.1], "saturation": [-1, -1, -1],
          "deadband": [0, 0, 0]})",
      R"({"joints": ["joint1"]})",
      ExpectOK{});
  Span<int const> const dofs = _pd->GetControlledDofs();
  EXPECT_EQ(std::vector<int>(dofs.begin(), dofs.end()), std::vector<int>{1});
  EXPECT_EQ(_pd->GetInputSize(), 1);
  EXPECT_EQ(_pd->GetInputKind(), ControllerInputKind::JointPositions);

  SetState({0_r, 0_r, 0_r}, {1_r, 1_r, 1_r});
  std::vector<real> const output = Compute(*_pd, {0.5_r});
  real const driven = (1_r * 0.5_r - 0.1_r * 1_r) + 0.1_r * 1_r;
  ExpectNear(output, {0_r, driven, 0_r});
  ExpectNear(Viscous(), {kNominalViscous[0], kNominalViscous[1] + 0.1_r, kNominalViscous[2]});
}

/* Its joints are configured before its params: params own the driven joints' viscous friction. */
TEST_F(LabJointPdTest, RefusesJointsAfterParams) {
  _pd->SetParams(Gains(1_r, 0.1_r), ExpectOK{});
  _pd->ConfigureFromSceneEntry("", R"({"joints": ["joint1"]})", ExpectNotOK{});
}

TEST_F(LabJointPdTest, RejectsBadInitArgs) {
  auto const suppress = SuppressLogError(); // names the bad joint
  _pd->ConfigureFromSceneEntry("", R"({"joints": ["no_such_joint"]})", ExpectNotOK{});
  _pd->ConfigureFromSceneEntry("", R"({"joints": ["joint1", "joint1"]})", ExpectNotOK{});
  _pd->ConfigureFromSceneEntry("", R"({"dofs": [1]})", ExpectNotOK{});
}

TEST_F(LabJointPdTest, NeedsAnActor) {
  auto const suppress = SuppressLogError();
  _botsCtx->CreateController(
      "LAB_JOINT_PD", nullptr, static_cast<Actor*>(nullptr), "detached", ExpectNotOK{});
}

/* With zero Kd (BASIC_JSC_PD applies Kd explicitly), on its DOFs the controller is a stock
 * BASIC_JSC_PD toward the input, step after step, bit for bit; it outputs zero on the others. */
TEST_F(LabJointPdTest, MatchesBasicJscPdOnItsDofs) {
  LabJointPdParams const params = Gains(30_r, 0_r);
  _pd->ConfigureFromSceneEntry("", R"({"joints": ["joint2", "joint0"]})", ExpectOK{});
  _pd->SetParams(params, ExpectOK{});
  ControllerBasicJscPd& stock = StockPd(params);
  ASSERT_EQ(_pd->GetInputSize(), 2);

  for (int step = 0; step < 20; ++step) {
    std::vector<real> const input{
        0.3_r * std::sin(0.1_r * static_cast<real>(step)),
        -0.2_r + 0.01_r * static_cast<real>(step)};
    std::vector<real> target = Pose();
    target[0] = input[0];
    target[2] = input[1];
    std::vector<real> const expected = StockCompute(stock, target);
    std::vector<real> const efforts = Compute(*_pd, input);

    ExpectBitwiseEqual(efforts[0], expected[0]);
    ExpectBitwiseEqual(efforts[2], expected[2]);
    EXPECT_EQ(efforts[1], 0_r);
    Advance(efforts);
  }
}

/* In closure mode the input is one value: 0 targets the open posture, 1 the closed one, values in
 * between interpolate and values outside [0, 1] are clamped. The current input is the live joints'
 * least-squares closure, and Record writes the input as the closure target. */
TEST_F(LabJointPdTest, ClosureModeInterpolatesTwoPostures) {
  char const* const initArgs =
      R"({"joints": ["joint1", "joint2"], "closure": {"open": [0, 0.1], "closed": [0.8, -0.5]}})";
  LabJointPdParams const params = Gains(30_r, 0_r);
  _pd->ConfigureFromSceneEntry("", initArgs, ExpectOK{});
  _pd->SetParams(params, ExpectOK{});
  ControllerBasicJscPd& stock = StockPd(params);
  EXPECT_TRUE(_pd->IsClosure());
  EXPECT_EQ(_pd->GetInputKind(), ControllerInputKind::Custom);
  ASSERT_EQ(_pd->GetInputSize(), 1);

  for (real const closure : {0.25_r, 1.7_r}) {
    real const c = std::min(closure, 1_r);
    std::vector<real> const target{
        Pose()[0], 0_r + c * (0.8_r - 0_r), 0.1_r + c * (-0.5_r - 0.1_r)};
    std::vector<real> const expected = StockCompute(stock, target);
    std::vector<real> const efforts = Compute(*_pd, {closure});
    ExpectBitwiseEqual(efforts[1], expected[1]);
    ExpectBitwiseEqual(efforts[2], expected[2]);
    EXPECT_EQ(efforts[0], 0_r);
  }
  RecordingSink sink;
  _pd->Record(sink, ExpectOK{});
  EXPECT_EQ(sink.series["closure_target"], std::vector<real>{1.7_r});

  std::vector<real> const pose{0.3_r, 0.4_r * 0.8_r, 0.1_r + 0.4_r * -0.6_r};
  _robot->SetArticulatedPoseFromJoints(pose, ExpectOK{});
  std::vector<real> current(1);
  _pd->GetCurrentInput(current, ExpectOK{});
  EXPECT_NEAR(current[0], 0.4_r, 1e-6_r);
}

/* In closure mode the damping is implicit too: the closure joints' viscous friction is the nominal
 * value plus Kd, and the output on them is the clipped PD with Kd*qdot added back. */
TEST_F(LabJointPdTest, ClosureModeDampsImplicitly) {
  _pd->ConfigureFromSceneEntry(
      R"({"Kp": [30, 30, 30], "Kd": [2, 2, 2], "saturation": [-1, -1, 0.5], "deadband": [0, 0, 0]})",
      R"({"joints": ["joint1", "joint2"], "closure": {"open": [0, 0], "closed": [1, 1]}})",
      ExpectOK{});
  SetState({0_r, 0.1_r, 0.2_r}, {0_r, 1_r, -1_r});

  std::vector<real> const output = Compute(*_pd, {0.5_r});

  real const free = (30_r * (0.5_r - 0.1_r) - 2_r * 1_r) + 2_r * 1_r;
  real const clipped = std::clamp(30_r * (0.5_r - 0.2_r) - 2_r * -1_r, -0.5_r, 0.5_r) + 2_r * -1_r;
  ExpectNear(output, {0_r, free, clipped});
  ExpectNear(Viscous(), {kNominalViscous[0], kNominalViscous[1] + 2_r, kNominalViscous[2] + 2_r});
}

TEST_F(LabJointPdTest, ClosureNeedsOnePostureValuePerDrivenDof) {
  _pd->ConfigureFromSceneEntry(
      "",
      R"({"joints": ["joint1"], "closure": {"open": [0, 0], "closed": [1, 1]}})",
      ExpectNotOK{});
  _pd->ConfigureFromSceneEntry("", R"({"closure": {"open": [0, 0, 0]}})", ExpectNotOK{});
}

/* The current input of a joint-position controller is the live pose of its DOFs; it refuses an
 * input of the wrong width. */
TEST_F(LabJointPdTest, CurrentInputIsTheLivePose) {
  _pd->ConfigureFromSceneEntry("", R"({"joints": ["joint0", "joint2"]})", ExpectOK{});
  _pd->SetParams(Gains(1_r, 0.1_r), ExpectOK{});
  _robot->SetArticulatedPoseFromJoints(std::vector<real>{0.1_r, 0.2_r, 0.3_r}, ExpectOK{});
  std::vector<real> current(2);
  _pd->GetCurrentInput(current, ExpectOK{});
  EXPECT_EQ(current, (std::vector<real>{0.1_r, 0.3_r}));
  std::vector<real> efforts(kNumDofs);
  _pd->ComputeOutputFromInput(std::vector<real>{0.1_r, 0.2_r, 0.3_r}, kDt, efforts, ExpectNotOK{});
}

/* A measurement offset is added to its reading of the DOF: the current input is the live pose plus
 * the offset, and the PD acts on that reading. It refuses a DOF the robot lacks, a count that does
 * not match and a non-finite offset. */
TEST_F(LabJointPdTest, MeasurementOffsetsShiftItsReading) {
  _pd->SetParams(Gains(10_r, 1_r), ExpectOK{});
  _pd->SetMeasurementOffsets(
      std::vector<int>{0, 2}, std::vector<real>{0.05_r, -0.03_r}, ExpectOK{});
  SetState({0.1_r, 0.2_r, 0.3_r}, {0_r, 0_r, 0_r});

  std::vector<real> current(kNumDofs);
  _pd->GetCurrentInput(current, ExpectOK{});
  ExpectNear(current, {0.15_r, 0.2_r, 0.27_r});
  ExpectNear(Compute(*_pd, {0.4_r, 0.2_r, 0.3_r}), {10_r * 0.25_r, 0_r, 10_r * 0.03_r});

  _pd->SetMeasurementOffsets(std::vector<int>{3}, std::vector<real>{0.1_r}, ExpectNotOK{});
  _pd->SetMeasurementOffsets(std::vector<int>{0, 1}, std::vector<real>{0.1_r}, ExpectNotOK{});
  _pd->SetMeasurementOffsets(
      std::vector<int>{1}, std::vector<real>{std::numeric_limits<real>::infinity()}, ExpectNotOK{});
}

/* With measurement offsets the joints settle at the target minus the offset, as a hand with
 * miscalibrated encoders does. */
TEST_F(LabJointPdTest, MeasurementOffsetsSettleAtTheTargetMinusTheOffset) {
  _pd->SetParams(Gains(4e4_r, 2e4_r), ExpectOK{});
  std::vector<real> const offsets{0.05_r, -0.04_r, 0.02_r};
  _pd->SetMeasurementOffsets(std::vector<int>{0, 1, 2}, offsets, ExpectOK{});
  std::vector<real> const target{0.3_r, -0.2_r, 0.1_r};

  for (int step = 0; step < 1500; ++step) {
    Advance(Compute(*_pd, target));
  }

  std::vector<real> const pose = Pose();
  for (int i = 0; i < kNumDofs; ++i) {
    EXPECT_NEAR(pose[i], target[i] - offsets[i], 1e-3_r) << "DOF " << i;
  }
}

/* Zero measurement offsets leave the controller bit-identical to one without offsets, step after
 * step, from a pose with a negative zero. */
TEST_F(LabJointPdTest, ZeroMeasurementOffsetsAreBitIdentical) {
  LabJointPdParams const params = Gains(30_r, 2_r);
  LabJointPd& zeroed = Create("zeroed"); // before any SetParams, so both read the nominal friction
  _pd->SetParams(params, ExpectOK{});
  zeroed.SetParams(params, ExpectOK{});
  zeroed.SetMeasurementOffsets(
      std::vector<int>{0, 1, 2}, std::vector<real>(kNumDofs, 0_r), ExpectOK{});
  SetState({-0_r, 0.1_r, -0.2_r}, {0_r, 0_r, 0_r});

  for (int step = 0; step < 20; ++step) {
    std::vector<real> const input{
        -0_r, 0.3_r * std::sin(0.1_r * static_cast<real>(step)), 0.01_r * static_cast<real>(step)};
    std::vector<real> current(kNumDofs);
    std::vector<real> zeroedCurrent(kNumDofs);
    _pd->GetCurrentInput(current, ExpectOK{});
    zeroed.GetCurrentInput(zeroedCurrent, ExpectOK{});
    std::vector<real> const efforts = Compute(*_pd, input);
    std::vector<real> const zeroedEfforts = Compute(zeroed, input);
    for (int i = 0; i < kNumDofs; ++i) {
      ExpectBitwiseEqual(zeroedCurrent[i], current[i]);
      ExpectBitwiseEqual(zeroedEfforts[i], efforts[i]);
    }
    Advance(efforts);
  }
}

/* The recording names the gains and driven DOFs once, then each step's target over every DOF and
 * output; a joint-position controller records no closure target. */
TEST_F(LabJointPdTest, RecordsItsGainsTargetsAndOutputs) {
  _pd->ConfigureFromSceneEntry("", R"({"joints": ["joint2"]})", ExpectOK{});
  _pd->SetParams(Gains(1_r, 0.1_r), ExpectOK{});
  RecordingSink sink;
  _pd->ConfigureRecording(sink, ExpectOK{});
  _pd->Record(sink, ExpectOK{});
  EXPECT_EQ(sink.constants["target_dof_indices"], std::vector<real>{2_r});
  EXPECT_EQ(sink.constants["jsc_kp"], (std::vector<real>{1_r, 1_r, 1_r}));
  EXPECT_TRUE(sink.series.empty());

  std::vector<real> const efforts = Compute(*_pd, {0.5_r});
  _pd->Record(sink, ExpectOK{});
  EXPECT_EQ(sink.series["joint_position_target"], (std::vector<real>{0_r, 0_r, 0.5_r}));
  EXPECT_EQ(sink.series["joint_effort_output"], efforts);
  EXPECT_FALSE(sink.series.contains("closure_target"));
}

/* LAB_JOINT_ACTUATORS records each step's target over every DOF as LAB_JOINT_PD does (the undriven
 * DOFs' readings), so that a frame bank can restore it; nothing before its first input or after a
 * reset. */
TEST_F(LabJointPdTest, ActuatorsRecordTheirTargetsAsLabJointPd) {
  ControllerHandle const handle =
      _botsCtx->CreateController("LAB_JOINT_ACTUATORS", nullptr, _robot, "act", ExpectOK{});
  auto& actuators = *static_cast<LabJointActuators*>(_botsCtx->GetController(handle));
  actuators.ConfigureFromSceneEntry(
      "",
      R"({"joints": ["joint2"], "actuators": [{"name": "a", "label": "actuators[0]",
          "type": "position", "joints": ["joint2"], "stiffness": [1], "damping": [0.1],
          "effortLimit": [-1], "armature": [0], "frictionloss": [0],
          "viscousDamping": [0]}]})",
      ExpectOK{});
  SetState({0.1_r, 0.2_r, 0.3_r}, {0_r, 0_r, 0_r});
  RecordingSink before;
  actuators.Record(before, ExpectOK{});

  std::vector<real> efforts(kNumDofs);
  actuators.ComputeOutputFromInput(std::vector<real>{0.5_r}, kDt, efforts, ExpectOK{});
  RecordingSink stepped;
  actuators.Record(stepped, ExpectOK{});
  actuators.Reset();
  RecordingSink reset;
  actuators.Record(reset, ExpectOK{});

  EXPECT_TRUE(before.series.empty());
  std::map<std::string, std::vector<real>> const expected{
      {"joint_position_target", {0.1_r, 0.2_r, 0.5_r}},
      {"joint_effort_output", efforts},
  };
  EXPECT_EQ(stepped.series, expected);
  EXPECT_TRUE(reset.series.empty());
}

} // namespace
