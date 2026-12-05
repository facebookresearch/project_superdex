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

#include <superdex_lab/controllers/inverse_dynamics_joint_actuator.h>

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/file_utils.h>

#include <superdex/control/robot_model.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

constexpr int kArm = 7;

/* The simulated bare FR3 under gravity, without colliders, and its URDF exported from the same
 * prefab, so the model's joints and root match the actor. */
class InverseDynamicsJointActuatorTest : public testing::Test {
 protected:
  void SetUp() override {
    _context = CreateContext(0);
    _scene = _context->CreateScene("InverseDynamicsJointActuatorTest");
    _scene->SetGravity({0_r, 0_r, -9.81_r});
    _robotics = CreateRoboticsContext();
    BotPrefab prefab =
        LoadBotPrefabFromFile(GetAssetPath("bots/arms/fr3/fr3.superdex_bot"), ExpectOK{});
    for (auto& link : prefab.links) {
      link.colliderType = ColliderType::None;
    }
    _modelPath = _directory.Path() / "fr3.urdf";
    std::ofstream(_modelPath) << SaveToUrdfString(prefab, ExpectOK{}).c_str();
    Bot* const bot = CreateBot(_scene, prefab, _robotics, ExpectOK{});
    _actor = bot->GetArticulatedActor();
    _dofs = _actor->GetNumDofs();
  }

  void TearDown() override {
    DestroyRoboticsContext(_robotics);
    _context->DestroyScene(_scene);
    DestroyContext(_context);
  }

  [[nodiscard]] InverseDynamicsJointActuatorParams Params(bool explicitLaw) const {
    InverseDynamicsJointActuatorParams params;
    params.joints = {"fr3_joint[1-7]"};
    params.kp = {900_r};
    params.kd = {60_r};
    params.effortLimit = {-1_r};
    params.frictionloss = {0_r};
    params.viscousDamping = {0_r};
    params.explicitLaw = explicitLaw;
    params.modelPath = DynamicString(_modelPath.generic_string());
    return params;
  }

  /* The arm at a bent pose, moving. */
  void Pose() {
    std::vector<real> q(_dofs, 0_r);
    std::vector<real> qd(_dofs, 0_r);
    std::vector<real> const arm{0.1_r, -0.6_r, 0.2_r, -2.0_r, 0.3_r, 1.6_r, 0.4_r};
    std::vector<real> const armVelocity{0.3_r, -0.2_r, 0.1_r, 0.4_r, -0.5_r, 0.2_r, 0.6_r};
    for (int i = 0; i < kArm; ++i) {
      q[ArmDof(i)] = arm[i];
      qd[ArmDof(i)] = armVelocity[i];
    }
    _actor->SetArticulatedPoseFromJoints(q, ExpectOK{});
    _actor->SetArticulatedJointVelocities(qd, ExpectOK{});
  }

  /* The DOF of arm joint i (fr3_joint<i + 1>). */
  [[nodiscard]] int ArmDof(int i) const {
    ArticulatedShapeInfo const shape = _actor->GetArticulatedShapeInfo(ExpectOK{});
    std::string const name = "fr3_joint" + std::to_string(i + 1);
    for (int joint = 0; joint < isize(shape.jointNames); ++joint) {
      if (shape.jointNames[joint].c_str() == name) {
        return shape.dofInfo[joint].offset;
      }
    }
    return -1;
  }

  /* τ = M (q̈* + Kp e + Kd ė) + b from a model of its own, at the actor's state. */
  [[nodiscard]] Eigen::VectorXd JscLaw(
      std::vector<JointActuatorTargets> const& targets,
      std::vector<real> const& accelerations,
      std::vector<real> const& armature) const {
    std::ifstream file{_modelPath};
    std::stringstream urdf;
    urdf << file.rdbuf();
    superdex::control::RobotModelConfig config;
    config.urdf = urdf.str();
    for (int i = 0; i < kArm; ++i) {
      config.controlledJoints.push_back("fr3_joint" + std::to_string(i + 1));
    }
    config.armature =
        Eigen::Map<Eigen::Matrix<real, Eigen::Dynamic, 1> const>(armature.data(), kArm)
            .cast<double>();
    std::string error;
    auto const model = superdex::control::RobotModel::Create(config, error);
    EXPECT_NE(model, nullptr) << error;
    superdex::control::ModelWorkspace workspace{model};
    std::vector<real> q(_dofs);
    std::vector<real> qd(_dofs);
    _actor->GetArticulatedPose(q, ExpectOK{});
    _actor->GetArticulatedJointVelocities(qd, ExpectOK{});
    superdex::control::RobotState state;
    state.q.resize(kArm);
    state.dq.resize(kArm);
    Eigen::VectorXd a(kArm);
    for (int i = 0; i < kArm; ++i) {
      int const d = ArmDof(i);
      state.q[i] = q[d];
      state.dq[i] = qd[d];
      a[i] = accelerations[d] + 900.0 * (targets[d].position - q[d]) +
          60.0 * (targets[d].velocity - qd[d]);
    }
    EXPECT_EQ(workspace.Update(state), superdex::control::Status::Ok);
    return workspace.MassMatrix() * a + workspace.Bias();
  }

  /* g(q) from a model of its own, at the actor's pose. */
  [[nodiscard]] Eigen::VectorXd ModelGravity() const {
    std::ifstream file{_modelPath};
    std::stringstream urdf;
    urdf << file.rdbuf();
    superdex::control::RobotModelConfig config;
    config.urdf = urdf.str();
    for (int i = 0; i < kArm; ++i) {
      config.controlledJoints.push_back("fr3_joint" + std::to_string(i + 1));
    }
    std::string error;
    auto const model = superdex::control::RobotModel::Create(config, error);
    EXPECT_NE(model, nullptr) << error;
    superdex::control::ModelWorkspace workspace{model};
    std::vector<real> q(_dofs);
    _actor->GetArticulatedPose(q, ExpectOK{});
    superdex::control::RobotState state;
    state.q.resize(kArm);
    state.dq.setZero(kArm);
    for (int i = 0; i < kArm; ++i) {
      state.q[i] = q[ArmDof(i)];
    }
    EXPECT_EQ(workspace.Update(state), superdex::control::Status::Ok);
    return workspace.Gravity();
  }

  [[nodiscard]] std::vector<real> ArmArmature() const {
    Span<real const> const inertia = _actor->GetArticulatedJointInertiaParams(ExpectOK{});
    ArticulatedShapeInfo const shape = _actor->GetArticulatedShapeInfo(ExpectOK{});
    std::vector<real> armature;
    for (int i = 0; i < kArm; ++i) {
      std::string const name = "fr3_joint" + std::to_string(i + 1);
      for (int joint = 0; joint < isize(shape.jointNames); ++joint) {
        if (shape.jointNames[joint].c_str() == name) {
          armature.push_back(inertia[joint]);
        }
      }
    }
    return armature;
  }

  /* Targets that lead the posed arm, with reference velocities and accelerations. */
  void Targets(std::vector<JointActuatorTargets>& targets, std::vector<real>& accelerations) const {
    std::vector<real> q(_dofs);
    _actor->GetArticulatedPose(q, ExpectOK{});
    targets.assign(_dofs, {});
    accelerations.assign(_dofs, 0_r);
    for (int i = 0; i < kArm; ++i) {
      int const d = ArmDof(i);
      targets[d] = {.position = q[d] + 0.01_r * (i + 1), .velocity = 0.1_r * i, .effort = 0_r};
      accelerations[d] = 0.5_r - 0.2_r * i;
    }
  }

  TempDirCleanup _directory = CreateTempDirectory("idc_actuator", ExpectOK{});
  std::filesystem::path _modelPath;
  Context* _context = nullptr;
  Scene* _scene = nullptr;
  RoboticsContext* _robotics = nullptr;
  Actor* _actor = nullptr;
  int _dofs = 0;
};

class InverseDynamicsLawTest : public InverseDynamicsJointActuatorTest,
                               public testing::WithParamInterface<bool> {};

// The net torque is JSC's inverse-dynamics law, M (q̈* + Kp e + Kd ė) + b. Explicit, the actuator
// applies it as is; semi-implicit, each joint's damping is its natural damping (0) plus M_ii Kd_i,
// and the actuator applies the net torque plus that damping times the joint velocity: the cross
// terms of M and the dynamics are in the effort target.
TEST_P(InverseDynamicsLawTest, NetTorqueIsJscsLaw) {
  bool const explicitLaw = GetParam();
  Pose();
  InverseDynamicsJointActuator actuator{_actor, Params(explicitLaw), ExpectOK{}};
  std::vector<JointActuatorTargets> targets;
  std::vector<real> accelerations;
  Targets(targets, accelerations);
  std::vector<real> q(_dofs);
  std::vector<real> qd(_dofs);
  _actor->GetArticulatedPose(q, ExpectOK{});
  _actor->GetArticulatedJointVelocities(qd, ExpectOK{});
  std::vector<real> efforts(_dofs, 0_r);

  actuator.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});

  Eigen::VectorXd const expected = JscLaw(targets, accelerations, ArmArmature());
  Span<real const> const net = actuator.GetNetEfforts();
  Span<ArticulatedJointFrictionParams const> const friction =
      _actor->GetArticulatedJointFrictionParams(ExpectOK{});
  ArticulatedShapeInfo const shape = _actor->GetArticulatedShapeInfo(ExpectOK{});
  for (int i = 0; i < kArm; ++i) {
    int const d = ArmDof(i);
    EXPECT_NEAR(net[i], expected[i], 1e-4 * (1.0 + std::abs(expected[i]))) << i;
    real kd = 0_r;
    for (int joint = 0; joint < isize(shape.jointNames); ++joint) {
      if (shape.dofInfo[joint].GetSize() == 1 && shape.dofInfo[joint].offset == d) {
        kd = friction[joint].viscous;
      }
    }
    EXPECT_NEAR(efforts[d] - kd * qd[d], net[i], 1e-3 * (1.0 + std::abs(net[i]))) << i;
    EXPECT_EQ(kd > 0_r, !explicitLaw) << i;
  }
}

// New gains (per-joint Kp, Kd and a 5 N m limit) act from the next Compute as if the actuator had
// been built with them, in either form; a wrong-sized or negative set is refused and changes
// nothing.
TEST_P(InverseDynamicsLawTest, SetGainsActsAsBuildingWithThem) {
  bool const explicitLaw = GetParam();
  Pose();
  InverseDynamicsJointActuator actuator{_actor, Params(explicitLaw), ExpectOK{}};
  InverseDynamicsJointActuatorParams params = Params(explicitLaw);
  params.kp.clear();
  params.kd.clear();
  params.effortLimit = {5_r};
  std::vector<InverseDynamicsJointActuatorGains> gains;
  for (int i = 0; i < kArm; ++i) {
    params.kp.push_back(900_r * (0.5_r + 0.2_r * i));
    params.kd.push_back(60_r * (1.5_r - 0.1_r * i));
    gains.push_back({.kp = params.kp.back(), .kd = params.kd.back(), .effortLimit = 5_r});
  }
  InverseDynamicsJointActuator built{_actor, params, ExpectOK{}};
  actuator.SetGains(gains, ExpectOK{});
  ASSERT_EQ(actuator.GetGains().size(), kArm);
  EXPECT_EQ(actuator.GetGains()[3].kp, gains[3].kp);
  EXPECT_EQ(actuator.GetGains()[3].kd, gains[3].kd);
  EXPECT_EQ(actuator.GetGains()[3].effortLimit, 5_r);

  std::vector<JointActuatorTargets> targets;
  std::vector<real> accelerations;
  Targets(targets, accelerations);
  std::vector<real> q(_dofs);
  std::vector<real> qd(_dofs);
  _actor->GetArticulatedPose(q, ExpectOK{});
  _actor->GetArticulatedJointVelocities(qd, ExpectOK{});
  std::vector<real> efforts(_dofs, 0_r);
  std::vector<real> builtEfforts(_dofs, 0_r);
  built.Compute(targets, accelerations, q, qd, builtEfforts, ExpectOK{});
  actuator.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});
  int saturated = 0;
  for (int i = 0; i < kArm; ++i) {
    EXPECT_EQ(actuator.GetNetEfforts()[i], built.GetNetEfforts()[i]) << i;
    EXPECT_EQ(efforts[ArmDof(i)], builtEfforts[ArmDof(i)]) << i;
    EXPECT_LE(std::abs(actuator.GetNetEfforts()[i]), 5_r + 1e-4_r) << i;
    saturated += std::abs(actuator.GetNetEfforts()[i]) > 4.99_r ? 1 : 0;
  }
  EXPECT_GT(saturated, 0) << "the limit binds";

  std::vector<InverseDynamicsJointActuatorGains> negative = gains;
  negative[2].kd = -1_r;
  actuator.SetGains(negative, ExpectNotOK{});
  actuator.SetGains(Span<InverseDynamicsJointActuatorGains const>{gains.data(), 3}, ExpectNotOK{});
  EXPECT_EQ(actuator.GetGains()[2].kd, gains[2].kd);
}

// GravityPd's net torque is kp (q* - q) - kd q̇ + g(q) with the law's constant gains, in either
// form: semi-implicit, kd is the joint's implicit damping and the actuator applies the net torque
// plus kd q̇; explicit (an ideal pd), the actuator applies the net torque as is and adds no damping.
TEST_P(InverseDynamicsLawTest, GravityPdNetTorqueIsPdPlusGravity) {
  bool const explicitLaw = GetParam();
  Pose();
  InverseDynamicsJointActuatorParams params = Params(explicitLaw);
  params.law = InverseDynamicsLaw::GravityPd;
  params.kp = {600_r, 1600_r, 1000_r, 1200_r, 350_r, 390_r, 180_r};
  params.kd = {22_r, 55_r, 35_r, 40_r, 18_r, 19_r, 9_r};
  InverseDynamicsJointActuator actuator{_actor, params, ExpectOK{}};
  std::vector<JointActuatorTargets> targets;
  std::vector<real> accelerations;
  Targets(targets, accelerations);
  std::vector<real> q(_dofs);
  std::vector<real> qd(_dofs);
  _actor->GetArticulatedPose(q, ExpectOK{});
  _actor->GetArticulatedJointVelocities(qd, ExpectOK{});
  std::vector<real> efforts(_dofs, 0_r);

  actuator.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});

  Eigen::VectorXd const gravity = ModelGravity();
  Span<real const> const net = actuator.GetNetEfforts();
  Span<ArticulatedJointFrictionParams const> const friction =
      _actor->GetArticulatedJointFrictionParams(ExpectOK{});
  ArticulatedShapeInfo const shape = _actor->GetArticulatedShapeInfo(ExpectOK{});
  for (int i = 0; i < kArm; ++i) {
    int const d = ArmDof(i);
    double const expected =
        params.kp[i] * (targets[d].position - q[d]) - params.kd[i] * qd[d] + gravity[i];
    EXPECT_NEAR(net[i], expected, 1e-4 * (1.0 + std::abs(expected))) << i;
    real damping = 0_r;
    for (int joint = 0; joint < isize(shape.jointNames); ++joint) {
      if (shape.dofInfo[joint].GetSize() == 1 && shape.dofInfo[joint].offset == d) {
        damping = friction[joint].viscous;
      }
    }
    EXPECT_NEAR(damping, explicitLaw ? 0_r : params.kd[i], 1e-6) << i;
    EXPECT_NEAR(efforts[d] - damping * qd[d], net[i], 1e-3 * (1.0 + std::abs(net[i]))) << i;
  }
}

// Without gravity compensation (a robot driver adds gravity after the actuator), each law's net
// torque is what it is with it, less the model's gravity effort g(q).
TEST_P(InverseDynamicsLawTest, WithoutGravityCompensationTheLawLacksGravity) {
  bool const explicitLaw = GetParam();
  Pose();
  std::vector<JointActuatorTargets> targets;
  std::vector<real> accelerations;
  Targets(targets, accelerations);
  std::vector<real> q(_dofs);
  std::vector<real> qd(_dofs);
  _actor->GetArticulatedPose(q, ExpectOK{});
  _actor->GetArticulatedJointVelocities(qd, ExpectOK{});
  Eigen::VectorXd const gravity = ModelGravity();
  for (InverseDynamicsLaw const law :
       {InverseDynamicsLaw::InverseDynamics, InverseDynamicsLaw::GravityPd}) {
    InverseDynamicsJointActuatorParams params = Params(explicitLaw);
    params.law = law;
    std::vector<real> efforts(_dofs, 0_r);
    InverseDynamicsJointActuator full{_actor, params, ExpectOK{}};
    full.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});
    std::vector<real> const withGravity(full.GetNetEfforts().begin(), full.GetNetEfforts().end());
    params.gravityCompensation = false;
    InverseDynamicsJointActuator none{_actor, params, ExpectOK{}};
    none.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});
    Span<real const> const net = none.GetNetEfforts();
    for (int i = 0; i < kArm; ++i) {
      double const expected = withGravity[i] - gravity[i];
      EXPECT_NEAR(net[i], expected, 1e-4 * (1.0 + std::abs(withGravity[i]))) << i;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Forms,
    InverseDynamicsLawTest,
    testing::Bool(),
    [](testing::TestParamInfo<bool> const& info) {
      return info.param ? "Explicit" : "SemiImplicit";
    });

/* Stepped at 500 Hz under gravity, the frictionless arm tracks a 0.2 rad step of every joint's
 * target from rest with either form, and the two forms move alike. */
TEST_F(InverseDynamicsJointActuatorTest, TracksAStepUnderGravityInEitherForm) {
  real const dt = 0.002_r;
  auto const run = [&](bool explicitLaw) {
    std::vector<real> const rest(_dofs, 0_r);
    std::vector<real> start(_dofs, 0_r);
    std::vector<real> const arm{0_r, -0.6_r, 0_r, -2.2_r, 0_r, 1.6_r, 0.8_r};
    for (int i = 0; i < kArm; ++i) {
      start[ArmDof(i)] = arm[i];
    }
    _actor->SetArticulatedPoseFromJoints(start, ExpectOK{});
    _actor->SetArticulatedJointVelocities(rest, ExpectOK{});
    InverseDynamicsJointActuator actuator{_actor, Params(explicitLaw), ExpectOK{}};
    std::vector<JointActuatorTargets> targets(_dofs);
    for (int i = 0; i < kArm; ++i) {
      targets[ArmDof(i)].position = arm[i] + 0.2_r;
    }
    std::vector<real> const accelerations(_dofs, 0_r);
    std::vector<real> q(_dofs);
    std::vector<real> qd(_dofs);
    std::vector<real> efforts(_dofs);
    std::vector<int> dofs(_dofs);
    std::iota(dofs.begin(), dofs.end(), 0);
    std::vector<experimental::ControlType> const force(_dofs, experimental::ControlType::Force);
    std::vector<std::vector<real>> path;
    for (int step = 0; step < 500; ++step) {
      _actor->GetArticulatedPose(q, ExpectOK{});
      _actor->GetArticulatedJointVelocities(qd, ExpectOK{});
      std::fill(efforts.begin(), efforts.end(), 0_r);
      actuator.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});
      experimental::SetArticulatedForceAndTargetPose(_actor, efforts, force, dofs, ExpectOK{});
      _scene->Step(dt);
      path.push_back(q);
    }
    for (int i = 0; i < kArm; ++i) {
      EXPECT_NEAR(path.back()[ArmDof(i)], arm[i] + 0.2_r, 2e-3_r)
          << i << " explicit " << explicitLaw;
    }
    return path;
  };
  std::vector<std::vector<real>> const semiImplicit = run(false);
  std::vector<std::vector<real>> const fullyExplicit = run(true);
  double worst = 0.0;
  for (std::size_t t = 0; t < semiImplicit.size(); ++t) {
    for (int i = 0; i < kArm; ++i) {
      worst = std::max(
          worst,
          std::abs(static_cast<double>(semiImplicit[t][ArmDof(i)]) - fullyExplicit[t][ArmDof(i)]));
    }
  }
  EXPECT_LT(worst, 0.02) << "the forms differ by the damping's discretization";
  RecordProperty("worst_form_gap_rad", std::to_string(worst));
}

} // namespace
