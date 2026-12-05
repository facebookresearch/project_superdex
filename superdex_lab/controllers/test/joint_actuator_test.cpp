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

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <superdex_lab/controllers/joint_actuator.h>

#include <superdex_robotics/superdex_robotics.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

constexpr int kNumDofs = 3;
std::vector<real> const kNaturalDamping{0.1_r, 0.2_r, 0.3_r};

/* A three-joint revolute chain (joints "joint0".."joint2", one DOF each) with natural viscous
 * damping, without gravity. */
class JointActuatorTest : public testing::Test {
 protected:
  void SetUp() override {
    _context = mochi::CreateContext(0);
    _scene = _context->CreateScene("JointActuatorTest");
    _scene->SetGravity(Real3(0_r, 0_r, 0_r));
    auto&& [coordinates, connectivity] = CreateMinimalTetMeshUnitCube();
    auto const shape = _context->CreateTetMeshShape(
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
    std::vector<ArticulatedJointFrictionParams> friction(kNumDofs);
    for (int i = 0; i < kNumDofs; ++i) {
      friction[i].viscous = kNaturalDamping[i];
    }
    _robot->SetArticulatedJointFrictionParams(friction, ExpectOK{});
  }

  void TearDown() override {
    _context->DestroyScene(_scene);
    mochi::DestroyContext(_context);
  }

  std::vector<real> Viscous() const {
    std::vector<real> viscous;
    for (auto const& friction : _robot->GetArticulatedJointFrictionParams(ExpectOK{})) {
      viscous.push_back(friction.viscous);
    }
    return viscous;
  }

  std::unique_ptr<JointActuator> Make(JointActuatorParams const& params) {
    return std::make_unique<JointActuator>(_robot, params, ExpectOK{});
  }

  /* Whether making an actuator from @p params fails. */
  bool Fails(JointActuatorParams const& params) {
    superdex::Error error;
    JointActuator const actuator{_robot, params, error};
    return !error.IsOK();
  }

  static void ExpectNear(std::vector<real> const& actual, std::vector<real> const& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i], 1e-5_r) << "DOF " << i;
    }
  }

  Context* _context = nullptr;
  Scene* _scene = nullptr;
  Actor* _robot = nullptr;
};

JointActuatorParams Params(JointActuatorType type, real stiffness, real damping, real limit) {
  JointActuatorParams params;
  params.type = type;
  params.joints = {"joint.*"};
  if (type != JointActuatorType::Motor) {
    params.stiffness = {stiffness};
    params.damping = {damping};
  }
  params.effortLimit = {limit};
  return params;
}

/* mjlab's laws, with the net effort a clipped PD: the motor's gear * clip(u), the PDs'
 * clip(kp (q* - q) + kd (qd* - qd) + u), and the position actuator's without velocity and effort
 * targets. The semi-implicit actuators apply the net effort plus kd qd, which the solver takes back
 * out through the joint's damping. */
TEST(ComputeJointActuatorEffort, MatchesMjlabsLaws) {
  JointActuatorGains const gains{
      .stiffness = 2_r, .damping = 0.5_r, .effortLimit = 1_r, .gear = 3_r};
  real const q = 0.1_r;
  real const qd = -0.8_r;
  // An unsaturated PD, and one that saturates high.
  for (JointActuatorTargets const targets :
       {JointActuatorTargets{.position = 0.2_r, .velocity = -0.6_r, .effort = 0.05_r},
        JointActuatorTargets{.position = 1.5_r, .velocity = 0.4_r, .effort = 0.3_r}}) {
    real const pd = 2_r * (targets.position - q) + 0.5_r * (targets.velocity - qd) + targets.effort;
    real const positionPd = 2_r * (targets.position - q) - 0.5_r * qd;
    real const net = std::clamp(pd, -1_r, 1_r);
    real const positionNet = std::clamp(positionPd, -1_r, 1_r);

    auto const effort = [&](JointActuatorType type) {
      return ComputeJointActuatorEffort(type, gains, targets, q, qd);
    };
    JointActuatorEffort const motor = effort(JointActuatorType::Motor);
    EXPECT_NEAR(motor.applied, 3_r * std::clamp(targets.effort, -1_r, 1_r), 1e-6_r);
    EXPECT_EQ(motor.net, motor.applied);

    JointActuatorEffort const ideal = effort(JointActuatorType::IdealPd);
    EXPECT_NEAR(ideal.net, net, 1e-6_r);
    EXPECT_EQ(ideal.applied, ideal.net);

    JointActuatorEffort const semiImplicit = effort(JointActuatorType::Pd);
    EXPECT_NEAR(semiImplicit.net, net, 1e-6_r);
    EXPECT_NEAR(semiImplicit.applied, net + 0.5_r * qd, 1e-6_r);

    JointActuatorEffort const position = effort(JointActuatorType::Position);
    EXPECT_NEAR(position.net, positionNet, 1e-6_r);
    EXPECT_NEAR(position.applied, positionNet + 0.5_r * qd, 1e-6_r);
  }

  // A negative effort limit is no limit.
  JointActuatorGains const unbounded{.stiffness = 100_r, .damping = 1_r, .effortLimit = -1_r};
  JointActuatorTargets const large{.position = 1_r, .effort = 1000_r};
  EXPECT_NEAR(
      ComputeJointActuatorEffort(JointActuatorType::IdealPd, unbounded, large, 0_r, 0_r).net,
      1100_r,
      1e-3_r);
  EXPECT_NEAR(
      ComputeJointActuatorEffort(JointActuatorType::Motor, unbounded, large, 0_r, 0_r).net,
      1000_r,
      1e-3_r);
}

/* The damping already resisting the motion leaves the spring its room: at a velocity whose damping
 * alone exceeds the limit, the position actuator's spring is not clipped to the limit but to the
 * limit plus the damping, and the net effort is exactly the limit. */
TEST(ComputeJointActuatorEffort, DampingDoesNotPreclipTheSpring) {
  JointActuatorGains const gains{.stiffness = 10_r, .damping = 1_r, .effortLimit = 2_r};
  JointActuatorTargets const target{.position = 1_r};
  real const qd = 5_r; // kd qd = 5 > limit
  JointActuatorEffort const effort =
      ComputeJointActuatorEffort(JointActuatorType::Position, gains, target, 0_r, qd);
  EXPECT_NEAR(effort.applied, 2_r + 5_r, 1e-6_r);
  EXPECT_NEAR(effort.net, 2_r, 1e-6_r);
}

/* The semi-implicit actuators put kd on top of the joints' natural damping; the explicit ones leave
 * it alone. The natural damping never enters the net effort. The actuator owns the damping: it
 * rewrites it after new gains, a new natural damping, and at Reset after another writer changed
 * it. */
TEST_F(JointActuatorTest, ImplicitDampingRidesOnTheNaturalDamping) {
  std::vector<real> const plusKd{0.6_r, 0.7_r, 0.8_r};
  for (JointActuatorType const type :
       {JointActuatorType::Position,
        JointActuatorType::Pd,
        JointActuatorType::IdealPd,
        JointActuatorType::Motor}) {
    auto const actuator = Make(Params(type, 2_r, 0.5_r, 1_r));
    bool const implicit = type == JointActuatorType::Position || type == JointActuatorType::Pd;
    ExpectNear(Viscous(), implicit ? plusKd : kNaturalDamping);
    ExpectNear(
        {actuator->GetNaturalDamping().begin(), actuator->GetNaturalDamping().end()},
        kNaturalDamping);

    std::vector<JointActuatorTargets> const targets(kNumDofs, {.position = 0.3_r});
    std::vector<real> const q{0_r, 0.1_r, 0.2_r};
    std::vector<real> const qd{0.4_r, -0.4_r, 0_r};
    std::vector<real> efforts(kNumDofs, 0_r);
    actuator->Compute(targets, q, qd, efforts, ExpectOK{});
    std::vector<real> expected;
    for (int i = 0; i < kNumDofs; ++i) {
      JointActuatorGains const gains{.stiffness = 2_r, .damping = 0.5_r, .effortLimit = 1_r};
      expected.push_back(ComputeJointActuatorEffort(type, gains, targets[i], q[i], qd[i]).net);
    }
    ExpectNear({actuator->GetNetEfforts().begin(), actuator->GetNetEfforts().end()}, expected);

    std::vector<ArticulatedJointFrictionParams> friction(kNumDofs);
    for (int i = 0; i < kNumDofs; ++i) {
      friction[i].viscous = kNaturalDamping[i];
    }
    _robot->SetArticulatedJointFrictionParams(friction, ExpectOK{});
  }

  auto const actuator = Make(Params(JointActuatorType::Position, 2_r, 0.5_r, 1_r));
  std::vector<JointActuatorGains> gains(
      kNumDofs, {.stiffness = 2_r, .damping = 1_r, .effortLimit = 1_r});
  actuator->SetGains(gains, ExpectOK{});
  ExpectNear(Viscous(), {1.1_r, 1.2_r, 1.3_r});
  actuator->SetNaturalDamping(std::vector<real>{0_r, 0_r, 0.5_r}, ExpectOK{});
  ExpectNear(Viscous(), {1_r, 1_r, 1.5_r});
  _robot->SetArticulatedJointFrictionParams(
      std::vector<ArticulatedJointFrictionParams>(kNumDofs), ExpectOK{});
  actuator->Reset();
  ExpectNear(Viscous(), {1_r, 1_r, 1.5_r});
}

/* The joint parameter overrides replace the joints' own: viscous damping as the natural damping,
 * dry friction (without the joints' stiction) and armature. */
TEST_F(JointActuatorTest, OverridesJointParameters) {
  std::vector<ArticulatedJointFrictionParams> stiction(kNumDofs);
  for (int i = 0; i < kNumDofs; ++i) {
    stiction[i] = {.viscous = kNaturalDamping[i], .stictionExtra = 0.04_r, .stribeckVel = 0.1_r};
  }
  _robot->SetArticulatedJointFrictionParams(stiction, ExpectOK{});
  JointActuatorParams params = Params(JointActuatorType::Pd, 2_r, 0.5_r, 1_r);
  params.joints = {"joint[12]"};
  params.viscousDamping = {0.05_r};
  params.frictionloss = {0.01_r, 0.02_r};
  params.armature = {0.003_r};
  auto const actuator = Make(params);
  ExpectNear(Viscous(), {kNaturalDamping[0], 0.55_r, 0.55_r});
  std::vector<real> coulomb;
  for (auto const& friction : _robot->GetArticulatedJointFrictionParams(ExpectOK{})) {
    coulomb.push_back(friction.coulomb);
  }
  ExpectNear(coulomb, {0_r, 0.01_r, 0.02_r});
  std::vector<real> stictionExtra;
  for (auto const& friction : _robot->GetArticulatedJointFrictionParams(ExpectOK{})) {
    stictionExtra.push_back(friction.stictionExtra);
  }
  ExpectNear(stictionExtra, {0.04_r, 0_r, 0_r});
  Span<real const> const inertia = _robot->GetArticulatedJointInertiaParams(ExpectOK{});
  EXPECT_NEAR(inertia[1], 0.003_r, 1e-7_r);
  EXPECT_NEAR(inertia[2], 0.003_r, 1e-7_r);
}

/* Expressions match whole joint names, in order, each joint once; per-joint values follow that
 * order, and the actuator writes only its own DOFs. */
TEST_F(JointActuatorTest, ResolvesJointsInExpressionOrder) {
  JointActuatorParams params;
  params.type = JointActuatorType::Motor;
  params.joints = {"joint2", "joint[01]"};
  params.effortLimit = {5_r, 1_r, 2_r};
  auto const actuator = Make(params);
  std::vector<int> const dofs{actuator->GetDofs().begin(), actuator->GetDofs().end()};
  EXPECT_EQ(dofs, (std::vector<int>{2, 0, 1}));
  EXPECT_EQ(std::string{actuator->GetJointNames()[0].c_str()}, "joint2");

  std::vector<JointActuatorTargets> const targets(kNumDofs, {.effort = 10_r});
  std::vector<real> const zeros(kNumDofs, 0_r);
  std::vector<real> efforts(kNumDofs, -7_r);
  actuator->Compute(targets, zeros, zeros, efforts, ExpectOK{});
  ExpectNear(efforts, {1_r, 2_r, 5_r});

  params.joints = {"joint1"};
  params.effortLimit = {3_r};
  auto const one = Make(params);
  std::vector<real> partial(kNumDofs, -7_r);
  one->Compute(targets, zeros, zeros, partial, ExpectOK{});
  ExpectNear(partial, {-7_r, 3_r, -7_r});
}

TEST(MatchJointActuatorJoints, RefusesAnInvalidExpression) {
  DynamicArray<DynamicString> const names{"joint0", "joint1"};
  DynamicArray<int> const dofCounts{1, 1};
  for (char const* invalid : {"joint(", "joint[", "*"}) {
    DynamicArray<DynamicString> const expressions{invalid};
    superdex::Error error;
    DynamicArray<int> const matches =
        MatchJointActuatorJoints(expressions, names, dofCounts, error);
    EXPECT_FALSE(error.IsOK()) << invalid;
    EXPECT_NE(
        std::string{error.GetDescription()}.find("not a regular expression"), std::string::npos)
        << invalid;
    EXPECT_TRUE(matches.empty()) << invalid;
  }
}

TEST_F(JointActuatorTest, RefusesBadParams) {
  JointActuatorParams const pd = Params(JointActuatorType::Position, 2_r, 0.5_r, 1_r);
  auto with = [&pd](auto&& edit) {
    JointActuatorParams params = pd;
    edit(params);
    return params;
  };
  EXPECT_TRUE(Fails(with([](auto& p) { p.joints = {"wrist"}; })));
  EXPECT_TRUE(Fails(with([](auto& p) { p.joints = {"joint0", "joint.*"}; })));
  EXPECT_TRUE(Fails(with([](auto& p) { p.joints = {"joint("}; })));
  EXPECT_TRUE(Fails(with([](auto& p) { p.joints = {}; })));
  EXPECT_TRUE(Fails(with([](auto& p) { p.stiffness = {1_r, 2_r}; })));
  EXPECT_TRUE(Fails(with([](auto& p) { p.stiffness = {}; })));
  EXPECT_TRUE(Fails(with([](auto& p) { p.damping = {-1_r}; })));
  EXPECT_TRUE(Fails(with([](auto& p) { p.gear = {2_r}; })));
  EXPECT_TRUE(Fails(with([](auto& p) { p.type = JointActuatorType::Motor; })));
  EXPECT_FALSE(Fails(with([](auto& p) { p.effortLimit = {-1_r}; })));
}

/* Stepped in the scene, a stiff, heavily damped position actuator settles at its target (time
 * constant kd / kp = 1 s) with the damping applied implicitly, while the same gains applied
 * explicitly (IdealPd) blow up: kd dt is far beyond the explicit stability limit of twice the
 * joint's inertia. */
TEST_F(JointActuatorTest, ImplicitDampingIsStableWhereExplicitIsNot) {
  real const dt = 0.01_r;
  auto const settle = [&](JointActuatorType type) {
    std::vector<real> const start(kNumDofs, 0_r);
    _robot->SetArticulatedPoseFromJoints(start, ExpectOK{});
    _robot->SetArticulatedJointVelocities(start, ExpectOK{});
    std::vector<ArticulatedJointFrictionParams> friction(kNumDofs);
    for (int i = 0; i < kNumDofs; ++i) {
      friction[i].viscous = kNaturalDamping[i];
    }
    _robot->SetArticulatedJointFrictionParams(friction, ExpectOK{});
    JointActuatorParams params = Params(type, 2e6_r, 2e6_r, -1_r);
    params.joints = {"joint2"};
    auto const actuator = Make(params);
    std::vector<JointActuatorTargets> targets(kNumDofs);
    targets[2].position = 0.5_r;
    std::vector<real> q(kNumDofs);
    std::vector<real> qd(kNumDofs);
    std::vector<real> efforts(kNumDofs);
    std::vector<int> dofs(kNumDofs);
    std::iota(dofs.begin(), dofs.end(), 0);
    std::vector<experimental::ControlType> const force(kNumDofs, experimental::ControlType::Force);
    for (int step = 0; step < 3000; ++step) {
      _robot->GetArticulatedPose(q, ExpectOK{});
      _robot->GetArticulatedJointVelocities(qd, ExpectOK{});
      std::fill(efforts.begin(), efforts.end(), 0_r);
      actuator->Compute(targets, q, qd, efforts, ExpectOK{});
      experimental::SetArticulatedForceAndTargetPose(_robot, efforts, force, dofs, ExpectOK{});
      _scene->Step(dt);
    }
    _robot->GetArticulatedPose(q, ExpectOK{});
    return q[2];
  };
  EXPECT_NEAR(settle(JointActuatorType::Position), 0.5_r, 1e-2_r);
  auto const suppressExplosionWarnings = SuppressLogWarning();
  real const explicitResult = settle(JointActuatorType::IdealPd);
  EXPECT_FALSE(std::isfinite(explicitResult) && std::abs(explicitResult - 0.5_r) < 1e-2_r);
}

} // namespace
