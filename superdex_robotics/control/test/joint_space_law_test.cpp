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

#include <superdex/control/joint_space_controller.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/model.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Cholesky>

#include <gtest/gtest.h>

#include <array>
#include <random>

/* Each joint-space law is checked as an instantaneous identity: the controller's torque goes into
 * an independently built plant (separate crba / rnea / computeCoriolisMatrix calls on its own
 * Pinocchio model, the passive finger held rigid at its sampled state), and the law's defining
 * closed-loop equation must hold to machine precision at random states and references. */
namespace superdex::control {
namespace {

using test::ArmConfig;
using test::ArmUrdf;
using test::MakeState;

Eigen::Vector3d const kArmature{0.1, 0.2, 0.05};
constexpr int kSamples = 20;
constexpr double kRelativeTolerance = 1e-8;

/* The test arm as RobotModel builds it (aux locked at zero), with the same armature. */
pinocchio::Model BuildPlantModel() {
  pinocchio::Model full;
  pinocchio::urdf::buildModelFromXML(ArmUrdf(/*withHand=*/true), full);
  pinocchio::Model model =
      pinocchio::buildReducedModel(full, {full.getJointId("aux")}, pinocchio::neutral(full));
  std::array<char const*, 3> const arm = {"joint1", "joint2", "joint3"};
  for (int index = 0; index < 3; ++index) {
    model.armature[model.joints[model.getJointId(arm[index])].idx_v()] = kArmature[index];
  }
  return model;
}

class RigidHandPlant {
 public:
  RigidHandPlant() : _model(BuildPlantModel()), _data(_model) {
    std::array<char const*, 3> const arm = {"joint1", "joint2", "joint3"};
    for (int index = 0; index < 3; ++index) {
      auto const& joint = _model.joints[_model.getJointId(arm[index])];
      _armQ[index] = joint.idx_q();
      _armV[index] = joint.idx_v();
    }
    auto const& finger = _model.joints[_model.getJointId("finger_joint")];
    _handQ = finger.idx_q();
    _handV = finger.idx_v();
  }

  /* Arm acceleration with the hand held rigid: M_aa qdd = tau + tauActuator - rnea(q, v, 0)_arm. */
  Eigen::Vector3d Acceleration(
      RobotState const& state,
      Eigen::Vector3d const& tau,
      Eigen::Vector3d const& tauActuator) {
    Set(state);
    Eigen::VectorXd const zero = Eigen::VectorXd::Zero(_model.nv);
    Eigen::VectorXd const bias = pinocchio::rnea(_model, _data, _q, _v, zero);
    return MassMatrix(state).ldlt().solve(tau + tauActuator - Arm(bias));
  }

  Eigen::Matrix3d MassMatrix(RobotState const& state) {
    Set(state);
    pinocchio::crba(_model, _data, _q);
    _data.M.triangularView<Eigen::StrictlyLower>() = _data.M.transpose();
    Eigen::Matrix3d mass;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        mass(row, col) = _data.M(_armV[row], _armV[col]);
      }
    }
    return mass;
  }

  /* Arm rows of C(q, v) times the full velocity with the arm part replaced by armVelocity (the
   * hand keeps its measured velocity). */
  Eigen::Vector3d Coriolis(RobotState const& state, Eigen::Vector3d const& armVelocity) {
    Set(state);
    pinocchio::computeCoriolisMatrix(_model, _data, _q, _v);
    Eigen::VectorXd velocity = _v;
    for (int index = 0; index < 3; ++index) {
      velocity[_armV[index]] = armVelocity[index];
    }
    return Arm(_data.C * velocity);
  }

 private:
  void Set(RobotState const& state) {
    _q = pinocchio::neutral(_model);
    _v = Eigen::VectorXd::Zero(_model.nv);
    for (int index = 0; index < 3; ++index) {
      _q[_armQ[index]] = state.q[index];
      _v[_armV[index]] = state.dq[index];
    }
    _q[_handQ] = state.qPassive[0];
    _v[_handV] = state.dqPassive[0];
  }

  Eigen::Vector3d Arm(Eigen::VectorXd const& full) const {
    return {full[_armV[0]], full[_armV[1]], full[_armV[2]]};
  }

  pinocchio::Model _model;
  pinocchio::Data _data;
  std::array<Eigen::Index, 3> _armQ{};
  std::array<Eigen::Index, 3> _armV{};
  Eigen::Index _handQ = 0;
  Eigen::Index _handV = 0;
  Eigen::VectorXd _q;
  Eigen::VectorXd _v;
};

RobotModelConfig ModelConfig(GravityCompensation gravity, double effortLimit) {
  RobotModelConfig config = ArmConfig();
  config.armature = kArmature;
  config.gravityCompensation = gravity;
  if (gravity == GravityCompensation::ExcludeActuatorModel) {
    config.actuator.urdf = ArmUrdf(/*withHand=*/false);
  }
  config.limitOverrides.effort = Eigen::Vector3d::Constant(effortLimit);
  // Wide, so that only the effort limit can bind in the QP checks.
  config.limitOverrides.velocity = Eigen::Vector3d::Constant(1e3);
  return config;
}

JointSpaceControllerConfig LawConfig(JointFeedbackLaw law, bool feedForward) {
  JointSpaceControllerConfig config;
  config.filter.maxVelocity = Eigen::Vector3d::Constant(3.0);
  config.filter.maxAcceleration = Eigen::Vector3d::Constant(20.0);
  config.filter.maxJerk = Eigen::Vector3d::Constant(300.0);
  config.feedbackLaw = law;
  if (law == JointFeedbackLaw::InverseDynamics) {
    config.kp = Eigen::Vector3d::Constant(400.0); // wn = 20 rad/s
    config.kd = Eigen::Vector3d::Constant(40.0); // zeta = 1
  } else {
    config.stiffness = Eigen::Vector3d{200.0, 150.0, 50.0};
    config.damping = Eigen::Vector3d{30.0, 20.0, 8.0};
  }
  config.velocityFeedForward = feedForward;
  config.accelerationFeedForward = feedForward;
  return config;
}

QpSettings WideQp() {
  QpSettings qp;
  qp.accelerationWeights = Eigen::Vector3d::Zero();
  qp.effortWeights = Eigen::Vector3d::Zero();
  qp.effortSmoothing = Eigen::Vector3d::Zero();
  qp.positionMargin = Eigen::Vector3d::Zero();
  qp.velocityMargin = Eigen::Vector3d::Zero();
  qp.positionPreview = 1e-3;
  qp.solver.epsAbs = 1e-10;
  qp.solver.epsRel = 1e-10;
  qp.solver.maxIterations = 50000;
  return qp;
}

std::unique_ptr<JointSpaceController> MakeController(
    RobotModelConfig const& model,
    JointSpaceControllerConfig const& config) {
  std::string error;
  auto controller = JointSpaceController::Create(test::CreateOrFail(model), config, error);
  EXPECT_NE(controller, nullptr) << error;
  return controller;
}

/* Random states inside the limits, with speeds up to the URDF velocity limit (3 rad/s) so that the
 * Coriolis terms are large, and a random filtered reference with nonzero velocity and
 * acceleration. */
class Sampler {
 public:
  explicit Sampler(uint32_t seed) : _random(seed) {}

  RobotState State(double time) {
    RobotState state = MakeState(Vector(1.5), Vector(3.0), Uniform(1.5), Uniform(3.0));
    state.time = time;
    return state;
  }

  /* Resets every controller to the same start and plans the same goal, so they share one
   * reference; returns the time at which to sample it. */
  double Reference(std::initializer_list<JointSpaceController*> controllers) {
    RobotState start = MakeState(Vector(1.5), Vector(2.0), Uniform(1.5), 0.0);
    Eigen::Vector3d const goal = Vector(1.5);
    for (JointSpaceController* controller : controllers) {
      EXPECT_EQ(controller->Reset(start), Status::Ok);
      EXPECT_EQ(controller->SetGoal(goal, 0.0), Status::Ok);
    }
    return 0.05 + 0.5 * (Uniform(1.0) + 1.0) / 2.0;
  }

 private:
  double Uniform(double bound) {
    return std::uniform_real_distribution<double>(-bound, bound)(_random);
  }
  Eigen::Vector3d Vector(double bound) {
    return {Uniform(bound), Uniform(bound), Uniform(bound)};
  }

  std::mt19937 _random;
};

/* a* = k_acc ddq_ref + kp e + kd (k_vel dq_ref - dq), from the reference the controller tracked. */
Eigen::Vector3d DesiredAcceleration(
    JointSpaceController const& controller,
    RobotState const& state) {
  JointSpaceControllerConfig const& config = controller.Config();
  JointReference const& ref = controller.Reference();
  double const kVel = config.velocityFeedForward ? 1.0 : 0.0;
  double const kAcc = config.accelerationFeedForward ? 1.0 : 0.0;
  return kAcc * ref.acceleration + config.kp.cwiseProduct(ref.position - state.q) +
      config.kd.cwiseProduct(kVel * ref.velocity - state.dq);
}

TEST(JointSpaceLawTest, InverseDynamicsLawHoldsExactly) {
  RigidHandPlant plant;
  for (GravityCompensation const gravity :
       {GravityCompensation::Full, GravityCompensation::ExcludeActuatorModel}) {
    for (bool const feedForward : {false, true}) {
      SCOPED_TRACE(
          testing::Message() << "gravity " << static_cast<int>(gravity) << ", feed-forward "
                             << feedForward);
      auto controller = MakeController(
          ModelConfig(gravity, 1e6), LawConfig(JointFeedbackLaw::InverseDynamics, feedForward));
      Sampler sampler{7};
      RobotCommand command{3};
      for (int sample = 0; sample < kSamples; ++sample) {
        double const time = sampler.Reference({controller.get()});
        RobotState const state = sampler.State(time);

        // Two different previous calls must not change the torque: no history, no differencing.
        std::array<Eigen::Vector3d, 2> efforts;
        for (Eigen::Vector3d& effort : efforts) {
          ASSERT_EQ(controller->Update(sampler.State(time + 0.01), command), Status::Ok);
          ASSERT_EQ(controller->Update(state, command), Status::Ok);
          effort = command.effort;
        }
        EXPECT_TRUE((efforts[0].array() == efforts[1].array()).all());

        Eigen::Vector3d const qdd =
            plant.Acceleration(state, efforts[0], controller->Workspace().ActuatorGravity());
        Eigen::Vector3d const residual =
            plant.MassMatrix(state) * (qdd - DesiredAcceleration(*controller, state));
        EXPECT_LE(residual.norm(), kRelativeTolerance * (1.0 + efforts[0].norm()))
            << "sample " << sample << ": " << residual.transpose();
      }
    }
  }

  // A joint actuator cannot apply M kp and M kd, and acceleration feed-forward without velocity
  // feed-forward would leave a kd dq_ref lag.
  JointSpaceControllerConfig impedance = LawConfig(JointFeedbackLaw::InverseDynamics, true);
  impedance.mode = CommandMode::Impedance;
  JointSpaceControllerConfig accelerationOnly = LawConfig(JointFeedbackLaw::InverseDynamics, true);
  accelerationOnly.velocityFeedForward = false;
  for (JointSpaceControllerConfig const& rejected : {impedance, accelerationOnly}) {
    std::string error;
    EXPECT_EQ(
        JointSpaceController::Create(
            test::CreateOrFail(ModelConfig(GravityCompensation::Full, 1e6)), rejected, error),
        nullptr);
  }
}

TEST(JointSpaceLawTest, FixedGainLawIsPdPlus) {
  // M qdd + C(q, dq) dq = K e + D (k_vel dq_ref - dq) + k_acc M ddq_ref + k_vel C(q, dq) dq_ref.
  // Using C dq (Bias) instead of C dq_ref in the feed-forward leaves C (dq - dq_ref).
  RigidHandPlant plant;
  for (GravityCompensation const gravity :
       {GravityCompensation::Full, GravityCompensation::ExcludeActuatorModel}) {
    for (bool const feedForward : {false, true}) {
      SCOPED_TRACE(
          testing::Message() << "gravity " << static_cast<int>(gravity) << ", feed-forward "
                             << feedForward);
      auto controller = MakeController(
          ModelConfig(gravity, 1e6), LawConfig(JointFeedbackLaw::FixedGain, feedForward));
      JointSpaceControllerConfig const& config = controller->Config();
      double const k = feedForward ? 1.0 : 0.0;
      Sampler sampler{11};
      RobotCommand command{3};
      for (int sample = 0; sample < kSamples; ++sample) {
        RobotState const state = sampler.State(sampler.Reference({controller.get()}));
        ASSERT_EQ(controller->Update(state, command), Status::Ok);
        JointReference const& ref = controller->Reference();

        Eigen::Matrix3d const mass = plant.MassMatrix(state);
        Eigen::Vector3d const qdd =
            plant.Acceleration(state, command.effort, controller->Workspace().ActuatorGravity());
        Eigen::Vector3d const law = config.stiffness.cwiseProduct(ref.position - state.q) +
            config.damping.cwiseProduct(k * ref.velocity - state.dq) + k * mass * ref.acceleration +
            k * plant.Coriolis(state, ref.velocity);
        Eigen::Vector3d const residual = mass * qdd + plant.Coriolis(state, state.dq) - law;
        EXPECT_LE(residual.norm(), kRelativeTolerance * (1.0 + command.effort.norm()))
            << "sample " << sample << ": " << residual.transpose();
      }
    }
  }
}

TEST(JointSpaceLawTest, JointSpaceQpMatchesLawAndIsOptimalWhenSaturated) {
  // The actuator model makes the effort bounds apply to command + actuator gravity, which checks
  // the QP's actuatorEffort wiring.
  constexpr GravityCompensation kGravity = GravityCompensation::ExcludeActuatorModel;
  JointSpaceControllerConfig withQp = LawConfig(JointFeedbackLaw::InverseDynamics, true);
  withQp.qp = WideQp();

  // (a) Limits wide: the QP is the law, which also guards the default zero weights.
  {
    auto law = MakeController(
        ModelConfig(kGravity, 1e6), LawConfig(JointFeedbackLaw::InverseDynamics, true));
    auto qp = MakeController(ModelConfig(kGravity, 1e6), withQp);
    Sampler sampler{7};
    RobotCommand lawCommand{3};
    RobotCommand qpCommand{3};
    for (int sample = 0; sample < kSamples; ++sample) {
      RobotState const state = sampler.State(sampler.Reference({law.get(), qp.get()}));
      ASSERT_EQ(law->Update(state, lawCommand), Status::Ok);
      ASSERT_EQ(qp->Update(state, qpCommand), Status::Ok);
      EXPECT_LE((qpCommand.effort - lawCommand.effort).norm(), 1e-6 * lawCommand.effort.norm())
          << "sample " << sample;
      EXPECT_LE(qp->LastQpDeviation(), 1e-6 * lawCommand.acceleration.norm());
    }
  }

  // (b) A binding effort limit: the solution is feasible and the closest one to a*. With
  // tau = M z + h, stationarity of ||z - a*||^2 gives lambda = -M^-T (z - a*): nonnegative at an
  // upper bound, nonpositive at a lower bound, and zero where the bound is inactive.
  constexpr double kLimit = 0.9 * 10.0;
  auto qp = MakeController(ModelConfig(kGravity, 10.0), withQp);
  RigidHandPlant plant;
  Sampler sampler{3};
  RobotCommand command{3};
  RobotState const state = sampler.State(sampler.Reference({qp.get()}));
  ASSERT_EQ(qp->Update(state, command), Status::Ok);
  ASSERT_TRUE(qp->LastQpDiagnostics().effortLimitActive);
  EXPECT_EQ(qp->Diagnostics().effortClampedTicks, 0U) << "the QP handled the saturation";

  Eigen::Vector3d const motor = command.effort + qp->Workspace().ActuatorGravity();
  double const violation = withQp.qp->solver.constraintViolationTolerance;
  EXPECT_LE(motor.cwiseAbs().maxCoeff(), kLimit + violation) << motor.transpose();
  Eigen::Vector3d const lambda = -plant.MassMatrix(state).transpose().ldlt().solve(
      command.acceleration - DesiredAcceleration(*qp, state));
  double const zero = 1e-6 * std::max(1.0, lambda.cwiseAbs().maxCoeff());
  for (int joint = 0; joint < 3; ++joint) {
    SCOPED_TRACE(testing::Message() << "joint " << joint << ", motor " << motor[joint]);
    if (motor[joint] >= kLimit - 1e-4) {
      EXPECT_GE(lambda[joint], -zero);
    } else if (motor[joint] <= -kLimit + 1e-4) {
      EXPECT_LE(lambda[joint], zero);
    } else {
      EXPECT_NEAR(lambda[joint], 0.0, zero);
    }
  }
}

} // namespace
} // namespace superdex::control
