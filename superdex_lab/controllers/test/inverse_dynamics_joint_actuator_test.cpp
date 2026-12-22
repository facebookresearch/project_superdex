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

/* With an injected sharedModel, InverseDynamicsJointActuator uses the immutable controller model
 * directly without reading modelPath or live actor joint inertia (zero plant armature DR leak). */
TEST_F(InverseDynamicsJointActuatorTest, SharedModelIgnoresPlantArmature) {
  Pose();
  std::ifstream file{_modelPath};
  std::stringstream urdf;
  urdf << file.rdbuf();
  superdex::control::RobotModelConfig config;
  config.urdf = urdf.str();
  for (int i = 0; i < kArm; ++i) {
    config.controlledJoints.push_back("fr3_joint" + std::to_string(i + 1));
  }
  std::vector<real> const controllerArmature(kArm, 0.1_r);
  std::vector<real> const plantArmature(kArm, 5.0_r);
  config.armature = Eigen::VectorXd::Constant(kArm, 0.1);
  // An unbounded (+inf) effort limit on sharedModel must be refused loudly (no silent fallback).
  {
    std::string infErr;
    auto const infModel = superdex::control::RobotModel::Create(config, infErr);
    ASSERT_NE(infModel, nullptr) << infErr;
    InverseDynamicsJointActuatorParams infParams = Params(/*explicitLaw*/ true);
    infParams.modelPath = DynamicString("");
    infParams.sharedModel = infModel;
    Error err;
    InverseDynamicsJointActuator failed{_actor, infParams, err};
    EXPECT_FALSE(err.IsOK());
  }
  config.limitOverrides.effort = Eigen::VectorXd::Constant(kArm, 87.0);
  std::string modelError;
  auto const sharedModel = superdex::control::RobotModel::Create(config, modelError);
  ASSERT_NE(sharedModel, nullptr) << modelError;

  InverseDynamicsJointActuatorParams params = Params(/*explicitLaw*/ true);
  params.modelPath = DynamicString("");
  params.armature = DynamicArray<real>(plantArmature.begin(), plantArmature.end());
  params.sharedModel = sharedModel;

  InverseDynamicsJointActuator actuator{_actor, params, ExpectOK{}};
  EXPECT_EQ(actuator.GetModel(), sharedModel);

  std::vector<JointActuatorTargets> targets;
  std::vector<real> accelerations;
  Targets(targets, accelerations);
  std::vector<real> q(_dofs);
  std::vector<real> qd(_dofs);
  _actor->GetArticulatedPose(q, ExpectOK{});
  _actor->GetArticulatedJointVelocities(qd, ExpectOK{});
  std::vector<real> efforts(_dofs, 0_r);
  actuator.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});

  Eigen::VectorXd const expectedController = JscLaw(targets, accelerations, controllerArmature);
  Eigen::VectorXd const leakedPlant = JscLaw(targets, accelerations, plantArmature);
  Span<real const> const net = actuator.GetNetEfforts();
  double maxGapController = 0.0;
  double maxGapPlant = 0.0;
  for (int i = 0; i < kArm; ++i) {
    maxGapController =
        std::max(maxGapController, std::abs(static_cast<double>(net[i]) - expectedController[i]));
    maxGapPlant = std::max(maxGapPlant, std::abs(static_cast<double>(net[i]) - leakedPlant[i]));
  }
  EXPECT_LT(maxGapController, 1e-4);
  EXPECT_GT(maxGapPlant, 1.0);
}

/* With a sharedModel declaring passive joints, Compute populates qPassive and dqPassive from the
 * live actor state every tick so downstream joints (e.g. a hand) enter the dynamics model. */
TEST_F(InverseDynamicsJointActuatorTest, SharedModelFeedsLivePassiveDofsIntoDynamics) {
  std::ifstream file{_modelPath};
  std::stringstream urdf;
  urdf << file.rdbuf();
  superdex::control::RobotModelConfig config;
  config.urdf = urdf.str();
  constexpr int kControlled = 5;
  for (int i = 0; i < kControlled; ++i) {
    config.controlledJoints.push_back("fr3_joint" + std::to_string(i + 1));
  }
  config.passiveJoints = {"fr3_joint6", "fr3_joint7"};
  config.armature = Eigen::VectorXd::Constant(kControlled, 0.1);
  config.limitOverrides.effort = Eigen::VectorXd::Constant(kControlled, 87.0);
  std::string modelError;
  auto const sharedModel = superdex::control::RobotModel::Create(config, modelError);
  ASSERT_NE(sharedModel, nullptr) << modelError;
  ASSERT_EQ(sharedModel->PassiveCount(), 2);

  InverseDynamicsJointActuatorParams params = Params(/*explicitLaw*/ true);
  params.joints = {"fr3_joint[1-5]"};
  params.modelPath = DynamicString("");
  params.sharedModel = sharedModel;
  params.passiveDofIndices = {ArmDof(5), ArmDof(6)};

  InverseDynamicsJointActuator actuator{_actor, params, ExpectOK{}};
  ASSERT_EQ(actuator.GetPassiveDofs().size(), 2u);
  EXPECT_EQ(actuator.GetPassiveDofs()[0], ArmDof(5));
  EXPECT_EQ(actuator.GetPassiveDofs()[1], ArmDof(6));

  std::vector<real> q(_dofs, 0_r);
  std::vector<real> qd(_dofs, 0_r);
  std::vector<real> const baseArm{0.1_r, -0.5_r, 0.2_r, -1.8_r, 0.3_r};
  for (int i = 0; i < kControlled; ++i) {
    q[ArmDof(i)] = baseArm[i];
  }
  std::vector<JointActuatorTargets> targets(_dofs);
  for (int i = 0; i < kControlled; ++i) {
    targets[ArmDof(i)].position = baseArm[i];
  }
  std::vector<real> const accelerations(_dofs, 0_r);

  // Evaluate with passive joints at neutral vs moved with velocity.
  q[ArmDof(5)] = 0.0_r;
  q[ArmDof(6)] = 0.0_r;
  std::vector<real> effortsNeutral(_dofs, 0_r);
  actuator.Compute(targets, accelerations, q, qd, effortsNeutral, ExpectOK{});
  std::vector<real> const netNeutral(
      actuator.GetNetEfforts().begin(), actuator.GetNetEfforts().end());

  q[ArmDof(5)] = 1.4_r;
  q[ArmDof(6)] = -0.9_r;
  qd[ArmDof(5)] = 0.8_r;
  qd[ArmDof(6)] = -0.6_r;
  std::vector<real> effortsMoved(_dofs, 0_r);
  actuator.Compute(targets, accelerations, q, qd, effortsMoved, ExpectOK{});
  std::vector<real> const netMoved(
      actuator.GetNetEfforts().begin(), actuator.GetNetEfforts().end());

  // Direct reference from ModelWorkspace with live passive DOFs.
  superdex::control::ModelWorkspace workspace{sharedModel};
  workspace.SetGravity({0.0, 0.0, -9.81});
  superdex::control::RobotState state;
  state.q.resize(kControlled);
  state.dq.resize(kControlled);
  for (int i = 0; i < kControlled; ++i) {
    state.q[i] = q[ArmDof(i)];
    state.dq[i] = qd[ArmDof(i)];
  }
  state.qPassive =
      Eigen::Vector2d{static_cast<double>(q[ArmDof(5)]), static_cast<double>(q[ArmDof(6)])};
  state.dqPassive =
      Eigen::Vector2d{static_cast<double>(qd[ArmDof(5)]), static_cast<double>(qd[ArmDof(6)])};
  ASSERT_EQ(workspace.Update(state), superdex::control::Status::Ok);
  Eigen::VectorXd const expectedMoved = workspace.Bias();

  double passiveDelta = 0.0;
  for (int i = 0; i < kControlled; ++i) {
    EXPECT_NEAR(netMoved[i], expectedMoved[i], 1e-4) << i;
    passiveDelta =
        std::max(passiveDelta, std::abs(static_cast<double>(netMoved[i] - netNeutral[i])));
  }
  EXPECT_GT(passiveDelta, 1e-3) << "moving passive joints changes arm dynamics";
}

/* Acceptance Test B6 + B3 unit check: passive joint resolution is order-independent (by name, not
 * actor DOF order), effort clips strictly at sharedModel->Limits().effort * effortLimitScale, and
 * mismatched gravityCompensation fails loudly. */
TEST_F(InverseDynamicsJointActuatorTest, PassiveOrderIndependentAndSingleSourceEffortLimit) {
  std::ifstream file{_modelPath};
  std::stringstream urdf;
  urdf << file.rdbuf();
  superdex::control::RobotModelConfig config;
  config.urdf = urdf.str();
  constexpr int kControlled = 5;
  for (int i = 0; i < kControlled; ++i) {
    config.controlledJoints.push_back("fr3_joint" + std::to_string(i + 1));
  }
  // Deliberately reversed order vs actor DOF order (fr3_joint7 before fr3_joint6).
  config.passiveJoints = {"fr3_joint7", "fr3_joint6"};
  config.armature = Eigen::VectorXd::Constant(kControlled, 0.15);
  config.limitOverrides.effort =
      (Eigen::VectorXd(kControlled) << 20.0, 20.0, 15.0, 15.0, 6.0).finished();
  std::string modelError;
  auto const sharedModel = superdex::control::RobotModel::Create(config, modelError);
  ASSERT_NE(sharedModel, nullptr) << modelError;

  // Shared refusal table: mismatched gravity, missing/swapped/duplicate/overlapping passive DOFs,
  // and ExcludeActuatorModel all fail loudly.
  superdex::control::RobotModelConfig exclCfg = config;
  exclCfg.actuator.urdf = config.urdf;
  exclCfg.gravityCompensation = superdex::control::GravityCompensation::ExcludeActuatorModel;
  std::string exclErr;
  auto exclModel = superdex::control::RobotModel::Create(exclCfg, exclErr);
  ASSERT_NE(exclModel, nullptr) << exclErr;

  struct BadBinding {
    std::shared_ptr<superdex::control::RobotModel const> model;
    std::vector<int> passive;
    bool gravityComp = true;
  };
  for (BadBinding const& b : std::vector<BadBinding>{
           {sharedModel, {ArmDof(6), ArmDof(5)}, false}, // gravity mismatch
           {sharedModel, {}, true}, // missing passive
           {sharedModel, {ArmDof(5), ArmDof(6)}, true}, // swapped passive order
           {sharedModel, {ArmDof(6), ArmDof(6)}, true}, // duplicate passive
           {sharedModel, {ArmDof(0), ArmDof(5)}, true}, // overlaps controlled DOF
           {exclModel, {ArmDof(6), ArmDof(5)}, true}, // ExcludeActuatorModel
       }) {
    InverseDynamicsJointActuatorParams bad = Params(/*explicitLaw*/ true);
    bad.joints = {"fr3_joint[1-5]"};
    bad.modelPath = DynamicString("");
    bad.sharedModel = b.model;
    bad.passiveDofIndices = b.passive;
    bad.gravityCompensation = b.gravityComp;
    Error err;
    InverseDynamicsJointActuator failed{_actor, bad, err};
    EXPECT_FALSE(err.IsOK());
  }

  // Actuator effortScale (0.5) must be preserved when BindSharedModel installs a shared model.
  {
    InverseDynamicsJointActuatorParams scaled = Params(/*explicitLaw*/ true);
    scaled.joints = {"fr3_joint[1-5]"};
    scaled.effortScale = {0.5_r};
    scaled.modelPath = DynamicString("");
    scaled.sharedModel = sharedModel;
    scaled.passiveDofIndices = {ArmDof(6), ArmDof(5)};
    scaled.sharedEffortLimitScale = 1_r;
    InverseDynamicsJointActuator act{_actor, scaled, ExpectOK{}};
    EXPECT_NEAR(
        act.GetGains()[0].effortLimit,
        static_cast<real>(sharedModel->Limits().effort[0]) * 0.5_r,
        1e-4_r);

    // Truncated state spans fail cleanly via error instead of OOB indexing passive DOFs.
    DynamicArray<JointActuatorTargets> targets(ArmDof(5), JointActuatorTargets{});
    DynamicArray<real> shortState(ArmDof(5), 0_r);
    DynamicArray<real> efforts(ArmDof(5), 0_r);
    Error spanErr;
    act.Compute(targets, {}, shortState, shortState, efforts, spanErr);
    EXPECT_FALSE(spanErr.IsOK());
  }

  InverseDynamicsJointActuatorParams params = Params(/*explicitLaw*/ true);
  params.joints = {"fr3_joint[1-5]"};
  params.effortLimit = {87_r}; // Motor param is larger; sharedModel->Limits().effort * 0.9 wins.
  params.modelPath = DynamicString("");
  params.sharedModel = sharedModel;
  params.passiveDofIndices = {ArmDof(6), ArmDof(5)};
  params.sharedEffortLimitScale = 0.9_r;

  InverseDynamicsJointActuator actuator{_actor, params, ExpectOK{}};
  ASSERT_EQ(actuator.GetPassiveDofs().size(), 2u);
  EXPECT_EQ(actuator.GetPassiveDofs()[0], ArmDof(6));
  EXPECT_EQ(actuator.GetPassiveDofs()[1], ArmDof(5));

  // Verify name-mapped passive order matches explicit ModelWorkspace reference within float tol.
  std::vector<real> q(_dofs, 0_r);
  std::vector<real> qd(_dofs, 0_r);
  std::vector<real> const baseArm{0.2_r, -0.4_r, 0.15_r, -1.6_r, 0.25_r};
  for (int i = 0; i < kControlled; ++i) {
    q[ArmDof(i)] = baseArm[i];
  }
  q[ArmDof(5)] = 1.2_r;
  q[ArmDof(6)] = -0.8_r;
  qd[ArmDof(5)] = 0.7_r;
  qd[ArmDof(6)] = -0.5_r;

  std::vector<JointActuatorTargets> targets(_dofs);
  for (int i = 0; i < kControlled; ++i) {
    targets[ArmDof(i)].position = baseArm[i];
  }
  std::vector<real> const accelerations(_dofs, 0_r);
  std::vector<real> efforts(_dofs, 0_r);
  actuator.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});

  superdex::control::ModelWorkspace ws{sharedModel};
  ws.SetGravity({0.0, 0.0, -9.81});
  superdex::control::RobotState state;
  state.q.resize(kControlled);
  state.dq.resize(kControlled);
  for (int i = 0; i < kControlled; ++i) {
    state.q[i] = q[ArmDof(i)];
    state.dq[i] = qd[ArmDof(i)];
  }
  // Matches sharedModel->PassiveJointNames() order: fr3_joint7 (ArmDof(6)), fr3_joint6 (ArmDof(5)).
  state.qPassive =
      Eigen::Vector2d{static_cast<double>(q[ArmDof(6)]), static_cast<double>(q[ArmDof(5)])};
  state.dqPassive =
      Eigen::Vector2d{static_cast<double>(qd[ArmDof(6)]), static_cast<double>(qd[ArmDof(5)])};
  ASSERT_EQ(ws.Update(state), superdex::control::Status::Ok);
  Eigen::VectorXd const expected = ws.Bias();
  for (int i = 0; i < kControlled; ++i) {
    double const cap = config.limitOverrides.effort[i] * 0.9;
    double const clipped = std::clamp(expected[i], -cap, cap);
    EXPECT_NEAR(actuator.GetNetEfforts()[i], clipped, 1e-4) << i;
  }

  // Huge target error saturates strictly at sharedModel->Limits().effort * 0.9 (NOT 87 Nm motor).
  for (int i = 0; i < kControlled; ++i) {
    targets[ArmDof(i)].position = baseArm[i] + 10.0_r;
  }
  actuator.Compute(targets, accelerations, q, qd, efforts, ExpectOK{});
  for (int i = 0; i < kControlled; ++i) {
    double const expectedCap = config.limitOverrides.effort[i] * 0.9;
    EXPECT_NEAR(std::abs(static_cast<double>(actuator.GetNetEfforts()[i])), expectedCap, 1e-4) << i;
  }
}

} // namespace
