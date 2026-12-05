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
#include <superdex/control/diff_ik.h>
#include <superdex/control/joint_space_controller.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/explog.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Cholesky>
#include <Eigen/SVD>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::CreateOrFail;
using test::MakeState;

constexpr int kSamples = 20;
constexpr double kTick = 1e-3;

class Random {
 public:
  explicit Random(uint32_t seed) : _random(seed) {}
  double Uniform(double bound) {
    return std::uniform_real_distribution<double>(-bound, bound)(_random);
  }
  Eigen::Vector3d Vector(double bound) {
    return {Uniform(bound), Uniform(bound), Uniform(bound)};
  }
  Eigen::VectorXd Vector(Eigen::Index size, double bound) {
    Eigen::VectorXd vector(size);
    for (Eigen::Index index = 0; index < size; ++index) {
      vector[index] = Uniform(bound);
    }
    return vector;
  }
  Vector6d Twist(double bound) {
    return Vector(6, bound);
  }

 private:
  std::mt19937 _random;
};

/* Tight solver tolerances, no posture, and negligible damping, so the QP is the exact law. */
DiffIkConfig IkConfig(std::vector<DiffIkTaskConfig> tasks) {
  DiffIkConfig config;
  config.tasks = std::move(tasks);
  config.damping = 1e-9;
  config.jointLimits.margin = Eigen::Vector3d::Constant(0.1);
  config.solver.epsAbs = 1e-12;
  config.solver.epsRel = 1e-12;
  config.solver.maxIterations = 100000;
  return config;
}

/* Wide velocity limits, so that only the position box can bind. */
RobotModelConfig WideModel() {
  RobotModelConfig config = ArmConfig();
  config.limitOverrides.velocity = Eigen::Vector3d::Constant(1e3);
  return config;
}

std::unique_ptr<DiffIk> MakeIk(
    std::shared_ptr<RobotModel const> const& model,
    DiffIkConfig const& config) {
  std::string error;
  auto ik = DiffIk::Create(model, config, error);
  EXPECT_NE(ik, nullptr) << error;
  return ik;
}

/* Pose of frame at q (hand at qHand) from an independent model pass. */
pinocchio::SE3 FramePose(
    std::shared_ptr<RobotModel const> const& model,
    std::string const& frame,
    Eigen::Vector3d const& q,
    double qHand) {
  ModelWorkspace workspace{model};
  EXPECT_EQ(workspace.Update(MakeState(q, Eigen::Vector3d::Zero(), qHand, 0.0)), Status::Ok);
  return workspace.FramePose(*model->FindFrame(frame));
}

/* e = [p_ref - p; Log(R_ref R^T)] */
Vector6d PoseError(pinocchio::SE3 const& target, pinocchio::SE3 const& pose) {
  Vector6d error;
  error << target.translation() - pose.translation(),
      pinocchio::log3(target.rotation() * pose.rotation().transpose());
  return error;
}

/* v = H^-1 [sum J'W(alpha e + nu) + N'W_pN alpha_p (q_post - q_d)] from an independent workspace at
 * q_d (the measured q after Reset), with H = sum J'WJ + N'W_pN + lambda I and
 * N = I - Jt^T (Jt Jt^T + lambda I)^-1 Jt over the task rows with a nonzero weight. */
Eigen::Vector3d DampedLeastSquares(
    std::shared_ptr<RobotModel const> const& model,
    DiffIkConfig const& config,
    RobotState const& measured,
    std::vector<pinocchio::SE3> const& targets,
    std::vector<Vector6d> const& twists,
    Eigen::Vector3d const& posture) {
  ModelWorkspace workspace{model};
  EXPECT_EQ(workspace.Update(measured), Status::Ok);
  auto const tasks = static_cast<Eigen::Index>(config.tasks.size());
  Eigen::Matrix3d hessian = config.damping * Eigen::Matrix3d::Identity();
  Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
  Eigen::MatrixXd stacked(6 * tasks, 3);
  for (Eigen::Index task = 0; task < tasks; ++task) {
    DiffIkTaskConfig const& taskConfig = config.tasks[task];
    FrameId const frame = *model->FindFrame(taskConfig.frame);
    Matrix6Xd jacobian(6, 3);
    workspace.FrameJacobian(frame, jacobian);
    Vector6d weight;
    weight << taskConfig.positionWeight, taskConfig.orientationWeight;
    Vector6d const desired =
        taskConfig.gain * PoseError(targets[task], workspace.FramePose(frame)) + twists[task];
    hessian += jacobian.transpose() * weight.asDiagonal() * jacobian;
    rhs += jacobian.transpose() * weight.asDiagonal() * desired;
    // Unscaled rows wherever the weight is nonzero.
    stacked.middleRows<6>(6 * task) =
        (weight.array() > 0.0).cast<double>().matrix().asDiagonal() * jacobian;
  }
  Eigen::MatrixXd const gram = stacked * stacked.transpose() +
      config.damping * Eigen::MatrixXd::Identity(6 * tasks, 6 * tasks);
  Eigen::Matrix3d const nullspace =
      Eigen::Matrix3d::Identity() - stacked.transpose() * gram.ldlt().solve(stacked);
  Eigen::Vector3d const postureWeight =
      config.posture.weight.size() == 0 ? Eigen::Vector3d::Zero() : config.posture.weight;
  Eigen::Matrix3d const postureMetric =
      nullspace.transpose() * postureWeight.asDiagonal() * nullspace;
  hessian += postureMetric;
  rhs += postureMetric * (config.posture.gain * (posture - measured.q));
  return hessian.ldlt().solve(rhs);
}

/* Two 3-DOF arms on one world link, mounted 1 m apart and facing each other, each with a hand and
 * a passive finger: the bimanual plant of the collision tests. Joint 1 yaws and joints 2 and 3
 * pitch, so each hand reaches past the middle. */
RobotModelConfig TwoArmConfig() {
  auto const joint = [](std::string const& name,
                        std::string const& type,
                        std::string const& parent,
                        std::string const& child,
                        std::string const& xyz,
                        std::string const& rpy,
                        std::string const& axis) {
    return "<joint name='" + name + "' type='" + type + "'><parent link='" + parent +
        "'/><child link='" + child + "'/><origin xyz='" + xyz + "' rpy='" + rpy + "'/><axis xyz='" +
        axis +
        "'/><limit lower='-2.5' upper='2.5' velocity='2' effort='50'/>"
        "</joint>";
  };
  RobotModelConfig config;
  config.urdf = "<robot name='two_arms'><link name='world'/>";
  for (std::string const side : {"left", "right"}) {
    std::string const p = side + "_";
    config.urdf += "<link name='";
    config.urdf += p;
    config.urdf += "base'/><link name='";
    config.urdf += p;
    config.urdf += "hand'/>";
    config.urdf += test::Link(p + "link1", 1.0, 0.0);
    config.urdf += test::Link(p + "link2", 1.0, 0.15);
    config.urdf += test::Link(p + "link3", 0.5, 0.1);
    config.urdf += test::Link(p + "finger", 0.1, 0.02);
    config.urdf += joint(
        p + "mount",
        "fixed",
        "world",
        p + "base",
        side == "left" ? "-0.5 0 0" : "0.5 0 0",
        side == "left" ? "0 0 0" : "0 0 3.141592653589793",
        "1 0 0");
    config.urdf +=
        joint(p + "joint1", "revolute", p + "base", p + "link1", "0 0 0.1", "0 0 0", "0 0 1");
    config.urdf +=
        joint(p + "joint2", "revolute", p + "link1", p + "link2", "0 0 0.2", "0 0 0", "0 1 0");
    config.urdf +=
        joint(p + "joint3", "revolute", p + "link2", p + "link3", "0.3 0 0", "0 0 0", "0 1 0");
    config.urdf +=
        joint(p + "wrist", "fixed", p + "link3", p + "hand", "0.25 0 0", "0 0 0", "1 0 0");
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

/* Capsules along links 2 and 3 and a sphere on each hand and finger, every left body paired with
 * every right body, plus a world sphere below the left hand. */
CollisionGeometry TwoArmGeometry() {
  CollisionGeometry geometry;
  std::array<std::vector<std::string>, 2> names;
  for (int arm = 0; arm < 2; ++arm) {
    std::string const p = arm == 0 ? "left_" : "right_";
    Eigen::Vector3d const origin = Eigen::Vector3d::Zero();
    geometry.bodies.push_back({p + "upper", p + "link2", origin, {0.3, 0.0, 0.0}, 0.04});
    geometry.bodies.push_back({p + "fore", p + "link3", origin, {0.25, 0.0, 0.0}, 0.035});
    geometry.bodies.push_back({p + "palm", p + "hand", origin, origin, 0.05});
    geometry.bodies.push_back({p + "tip", p + "finger", {0.03, 0.0, 0.0}, {0.03, 0.0, 0.0}, 0.02});
    for (size_t body = geometry.bodies.size() - 4; body < geometry.bodies.size(); ++body) {
      names[arm].push_back(geometry.bodies[body].name);
    }
  }
  geometry.bodies.push_back({"floor", "world", {0.0, 0.0, -1.0}, {0.0, 0.0, -1.0}, 0.1});
  for (std::string const& left : names[0]) {
    for (std::string const& right : names[1]) {
      geometry.pairs.push_back({left, right});
    }
  }
  geometry.pairs.push_back({"left_palm", "floor"});
  return geometry;
}

/* Hand position tasks on the two-arm plant, with its geometry. */
DiffIkConfig TwoArmIkConfig(DiffIkCollisionMode mode, DiffIkVelocityHold hold) {
  DiffIkConfig config;
  config.tasks = {
      {"left_hand", {1, 1, 1}, {0, 0, 0}, 10.0}, {"right_hand", {1, 1, 1}, {0, 0, 0}, 10.0}};
  // q2 = q3 = 0 is singular, and the arms start near it.
  config.damping = 1e-3;
  config.jointLimits.margin = Eigen::VectorXd::Constant(6, 0.1);
  config.velocityHold = hold;
  config.collision.mode = mode;
  config.collision.geometry = TwoArmGeometry();
  return config;
}

/* The gap of every pair of config at (q, qPassive), from an independent model pass. */
std::vector<double> PairGaps(
    std::shared_ptr<RobotModel const> const& model,
    DiffIkConfig const& config,
    Eigen::VectorXd const& q,
    Eigen::VectorXd const& qPassive) {
  ModelWorkspace workspace{model};
  RobotState state;
  state.q = q;
  state.dq = Eigen::VectorXd::Zero(q.size());
  state.qPassive = qPassive;
  state.dqPassive = Eigen::VectorXd::Zero(qPassive.size());
  EXPECT_EQ(workspace.Update(state), Status::Ok);
  CollisionGeometry const& geometry = config.collision.geometry;
  struct Placed {
    SweptSphere core;
    std::optional<OrientedBox> box;
  };
  auto const place = [&](std::string const& name) {
    CollisionBody const& body = *std::ranges::find_if(
        geometry.bodies, [&](auto const& candidate) { return candidate.name == name; });
    pinocchio::SE3 const pose = body.frame == "world"
        ? pinocchio::SE3::Identity()
        : workspace.FramePose(*model->FindFrame(body.frame));
    Placed placed{
        .core = {.start = pose.act(body.start), .end = pose.act(body.end), .radius = body.radius},
        .box = std::nullopt};
    if (body.shape == CollisionShape::Box) {
      placed.box = OrientedBox{
          .center = placed.core.start,
          .rotation = pose.rotation() * body.rotation.toRotationMatrix(),
          .halfExtents = body.halfExtents};
    }
    return placed;
  };
  std::vector<double> gaps;
  gaps.reserve(geometry.pairs.size());
  for (CollisionPair const& pair : geometry.pairs) {
    Placed const a = place(pair.first);
    Placed const b = place(pair.second);
    gaps.push_back(
        b.box       ? SweptSphereBoxDistance(a.core, *b.box).distance
            : a.box ? SweptSphereBoxDistance(b.core, *a.box).distance
                    : PrimitiveDistanceBetween(a.core, b.core, Eigen::Vector3d::UnitX()).distance);
  }
  return gaps;
}

/* min f over [0, 1] for a convex f, by golden-section search. */
double ConvexMinimum(std::function<double(double)> const& f) {
  double const ratio = (std::sqrt(5.0) - 1.0) / 2.0;
  double low = 0.0;
  double high = 1.0;
  for (int iteration = 0; iteration < 100; ++iteration) {
    double const left = high - ratio * (high - low);
    double const right = low + ratio * (high - low);
    if (f(left) < f(right)) {
      high = right;
    } else {
      low = left;
    }
  }
  return std::min({f(0.0), f(1.0), f(0.5 * (low + high))});
}

/* The gap of two swept spheres by minimizing over both segments' parameters. */
double BruteForceGap(SweptSphere const& a, SweptSphere const& b) {
  auto const point = [](SweptSphere const& sphere, double t) -> Eigen::Vector3d {
    return sphere.start + t * (sphere.end - sphere.start);
  };
  return ConvexMinimum([&](double s) {
           return ConvexMinimum([&](double t) { return (point(a, s) - point(b, t)).norm(); });
         }) -
      a.radius - b.radius;
}

/* A sphere or capsule's gap to a box, by search along its segment of the point's distance to the
 * box (to the clamped point outside, minus the distance to the nearest face inside). */
double BoxBruteForceGap(SweptSphere const& a, OrientedBox const& box) {
  return ConvexMinimum([&](double t) {
           Eigen::Vector3d const p =
               box.rotation.transpose() * (a.start + t * (a.end - a.start) - box.center);
           Eigen::Vector3d const clamped = p.cwiseMax(-box.halfExtents).cwiseMin(box.halfExtents);
           return clamped != p ? (p - clamped).norm()
                               : -(box.halfExtents - p.cwiseAbs()).minCoeff();
         }) -
      a.radius;
}

/* The distance of point to segment's core. */
double SegmentDistance(SweptSphere const& segment, Eigen::Vector3d const& point) {
  Eigen::Vector3d const direction = segment.end - segment.start;
  double const length = direction.squaredNorm();
  double const t =
      length > 0.0 ? std::clamp((point - segment.start).dot(direction) / length, 0.0, 1.0) : 0.0;
  return (segment.start + t * direction - point).norm();
}

TEST(DiffIkTest, QpIsDampedLeastSquares) {
  // Two tasks with unequal per-axis weights, gains, and feed-forward twists, plus the posture term:
  // with the box inactive, v is the damped least-squares solution. The second configuration
  // weights only two task directions, so the posture acts in the remaining nullspace.
  std::vector<std::vector<DiffIkTaskConfig>> const configurations = {
      {{"flange", {1.0, 2.0, 0.5}, {0.3, 0.7, 1.1}, 5.0},
       {"link2", {0.4, 0.1, 0.9}, {0.2, 0.05, 0.6}, 3.0}},
      {{"flange", {1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 5.0},
       {"link2", {0.0, 0.5, 0.0}, {0.0, 0.0, 0.0}, 3.0}}};
  auto const model = CreateOrFail(WideModel());
  Random random{5};
  for (std::vector<DiffIkTaskConfig> const& tasks : configurations) {
    DiffIkConfig config = IkConfig(tasks);
    // The wide velocity limits leave the damper no room; only the position box may bind here.
    config.jointLimits.mode = DiffIkJointLimitMode::OneStep;
    config.velocityHold = DiffIkVelocityHold::ZeroOrder;
    config.posture = {.weight = Eigen::Vector3d{0.1, 0.2, 0.05}, .gain = 2.0};
    config.damping = 1e-3;
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    JointReference out;
    double postureEffect = 0.0;
    for (int sample = 0; sample < kSamples; ++sample) {
      RobotState const measured = MakeState(
          random.Vector(1.0), random.Vector(1.0), random.Uniform(1.0), random.Uniform(1.0));
      ASSERT_EQ(ik->Reset(measured), Status::Ok);
      std::vector<pinocchio::SE3> targets;
      std::vector<Vector6d> twists;
      for (int task = 0; task < 2; ++task) {
        targets.push_back(FramePose(
            model, tasks[task].frame, measured.q + random.Vector(0.3), measured.qPassive[0]));
        twists.push_back(random.Twist(0.2));
        ASSERT_EQ(ik->SetTarget(task, targets[task], twists[task]), Status::Ok);
      }
      Eigen::Vector3d const posture = random.Vector(1.0);
      ASSERT_EQ(ik->SetPostureTarget(posture), Status::Ok);
      ASSERT_EQ(ik->Update(measured, out), Status::Ok);
      ASSERT_FALSE(ik->Diagnostics().jointBoundActive);
      EXPECT_LT(
          PoseError(
              ik->TaskPose(0), FramePose(model, tasks[0].frame, measured.q, measured.qPassive[0]))
              .norm(),
          1e-12)
          << "TaskPose is the frame pose at q_d";

      Eigen::Vector3d const expected =
          DampedLeastSquares(model, config, measured, targets, twists, posture);
      EXPECT_LE((ik->Velocity() - expected).norm(), 1e-6 * expected.norm())
          << "sample " << sample << ": " << ik->Velocity().transpose() << " vs "
          << expected.transpose();
      postureEffect = std::max(
          postureEffect,
          (expected - DampedLeastSquares(model, config, measured, targets, twists, measured.q))
              .norm());
    }
    if (tasks[0].orientationWeight.isZero()) {
      EXPECT_GT(postureEffect, 1e-2) << "the posture must act in the nullspace";
    }
  }
}

TEST(DiffIkTest, ErrorCapAndSingularityDampingReshapeTheLeastSquares) {
  // With a cap binding, v is the least-squares solution for the error scaled by
  // min(c_p / |e_p|, c_R / |e_R|), equivalently the gain scaled by it. With a threshold above
  // every singular value, the single task (which moves every joint) adds
  // lambda_max (1 - (sigma / eps)^2) to the damping, sigma from W^1/2 J.
  auto const model = CreateOrFail(WideModel());
  DiffIkTaskConfig const task{
      .frame = "flange",
      .positionWeight = {1.0, 2.0, 0.5},
      .orientationWeight = {0.3, 0.7, 1.1},
      .gain = 5.0};
  Random random{29};
  for (int sample = 0; sample < kSamples; ++sample) {
    RobotState const measured =
        MakeState(random.Vector(1.0), Eigen::Vector3d::Zero(), random.Uniform(1.0), 0.0);
    pinocchio::SE3 const target =
        FramePose(model, "flange", measured.q + random.Vector(0.3), measured.qPassive[0]);
    Vector6d const twist = random.Twist(0.2);
    Vector6d const error =
        PoseError(target, FramePose(model, "flange", measured.q, measured.qPassive[0]));

    DiffIkConfig capped = IkConfig({task});
    capped.jointLimits.mode = DiffIkJointLimitMode::OneStep;
    capped.velocityHold = DiffIkVelocityHold::ZeroOrder;
    capped.damping = 1e-3;
    capped.errorCap = {
        .translation = 0.5 * error.head<3>().norm(), .rotation = 0.8 * error.tail<3>().norm()};
    DiffIkConfig expectedConfig = capped;
    expectedConfig.tasks[0].gain *= 0.5;

    DiffIkConfig damped = capped;
    damped.errorCap = {};
    damped.singularity = {.threshold = 10.0, .damping = 0.05};
    ModelWorkspace workspace{model};
    ASSERT_EQ(workspace.Update(measured), Status::Ok);
    Matrix6Xd jacobian(6, 3);
    workspace.FrameJacobian(*model->FindFrame("flange"), jacobian);
    Vector6d weight;
    weight << task.positionWeight, task.orientationWeight;
    double const sigma =
        Eigen::JacobiSVD<Matrix6Xd>(weight.cwiseSqrt().asDiagonal() * jacobian).singularValues()[2];
    DiffIkConfig dampedExpected = damped;
    dampedExpected.damping += 0.05 * (1.0 - std::pow(sigma / 10.0, 2));

    for (auto const& [config, reference] :
         {std::pair{capped, expectedConfig}, std::pair{damped, dampedExpected}}) {
      auto ik = MakeIk(model, config);
      ASSERT_NE(ik, nullptr);
      ASSERT_EQ(ik->Reset(measured), Status::Ok);
      ASSERT_EQ(ik->SetTarget(0, target, twist), Status::Ok);
      JointReference out;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok);
      Eigen::Vector3d const expected =
          DampedLeastSquares(model, reference, measured, {target}, {twist}, measured.q);
      EXPECT_LE((ik->Velocity() - expected).norm(), 1e-6 * expected.norm()) << "sample " << sample;
      if (config.singularity.threshold > 0.0) {
        EXPECT_NEAR(ik->Diagnostics().minSingularValue, sigma, 1e-9);
      }
    }
  }
}

TEST(DiffIkTest, ConvergesToReachableTarget) {
  // A reachable target (the flange pose at another configuration) is reached within 10 / alpha.
  // With the rotation task alone, J_w is square and omega = alpha e_R, so the commanded rotation
  // rate stays parallel to the error (the geodesic). Near a singularity of J_w the damping tilts it
  // by about lambda / sigma_min^2, so the parallelism is checked where sigma_min >= 0.05.
  constexpr double kGain = 10.0;
  auto const model = CreateOrFail(ArmConfig());
  auto full = MakeIk(model, IkConfig({{"flange", {1, 1, 1}, {1, 1, 1}, kGain}}));
  auto rotation = MakeIk(model, IkConfig({{"flange", {0, 0, 0}, {1, 1, 1}, kGain}}));
  ASSERT_TRUE(full != nullptr && rotation != nullptr);
  Random random{13};
  int checkedTicks = 0;
  int allTicks = 0;
  for (int sample = 0; sample < kSamples; ++sample) {
    Eigen::Vector3d const goal = random.Vector(1.2);
    pinocchio::SE3 const target = FramePose(model, "flange", goal, 0.0);
    RobotState measured = MakeState(goal + random.Vector(0.2), Eigen::Vector3d::Zero(), 0.0, 0.0);
    for (DiffIk* ik : {full.get(), rotation.get()}) {
      ASSERT_EQ(ik->Reset(measured), Status::Ok);
      ASSERT_EQ(ik->SetTarget(0, target), Status::Ok);
    }
    JointReference out;
    ModelWorkspace workspace{model};
    Matrix6Xd jacobian(6, 3);
    double worstTilt = 0.0;
    for (int tick = 0; tick <= static_cast<int>(10.0 / kGain / kTick); ++tick) {
      measured.time = tick * kTick;
      ASSERT_EQ(full->Update(measured, out), Status::Ok);
      ASSERT_EQ(rotation->Update(measured, out), Status::Ok);
      Eigen::Vector3d const error = PoseError(target, rotation->TaskPose(0)).tail<3>();
      ASSERT_EQ(
          workspace.Update(
              MakeState(rotation->CommandedPosition(), Eigen::Vector3d::Zero(), 0.0, 0.0)),
          Status::Ok);
      workspace.FrameJacobian(*model->FindFrame("flange"), jacobian);
      Eigen::Vector3d const omega = jacobian.bottomRows<3>() * rotation->Velocity();
      Eigen::JacobiSVD<Eigen::Matrix3d> const svd{Eigen::Matrix3d(jacobian.bottomRows<3>())};
      ++allTicks;
      if (error.norm() > 1e-6 && svd.singularValues().minCoeff() >= 0.05) {
        ++checkedTicks;
        worstTilt = std::max(worstTilt, omega.cross(error).norm() / (omega.norm() * error.norm()));
      }
    }
    Vector6d const finalError = PoseError(target, full->TaskPose(0));
    EXPECT_LT(finalError.head<3>().norm(), 1e-4) << "sample " << sample;
    EXPECT_LT(finalError.tail<3>().norm(), 1e-3) << "sample " << sample;
    EXPECT_LT(PoseError(target, rotation->TaskPose(0)).tail<3>().norm(), 1e-3);
    EXPECT_LT(worstTilt, 1e-6) << "omega must stay parallel to e_R, sample " << sample;
  }
  EXPECT_GT(checkedTicks, allTicks / 2) << "most solves must be away from singularities";
}

TEST(DiffIkTest, StaysInsideJointLimits) {
  // A target past a joint limit, with a large gain, under each joint-limit mode and hold: |v| stays
  // inside the velocity limits on every tick, and q_d and q_ref inside the range the mode keeps:
  // [q_min + m + d_stop, q_max - m - d_stop] for the damper, the margins for OneStep with the
  // zero-order hold, and the model limits for OneStep with the first-order hold, whose trapezoid
  // step may pass the margin by dt |v| / 2. A joint riding its damper bound inside the influence
  // distance decelerates by at most 1.05 v_max^2 / d_infl, with about the same peak at 200 Hz and
  // 1 kHz.
  struct Case {
    DiffIkJointLimitMode mode;
    DiffIkVelocityHold hold;
    double rate;
  };
  std::vector<Case> const cases = {
      {DiffIkJointLimitMode::Damper, DiffIkVelocityHold::FirstOrder, 200.0},
      {DiffIkJointLimitMode::Damper, DiffIkVelocityHold::FirstOrder, 1000.0},
      {DiffIkJointLimitMode::Damper, DiffIkVelocityHold::ZeroOrder, 200.0},
      {DiffIkJointLimitMode::OneStep, DiffIkVelocityHold::ZeroOrder, 200.0},
      {DiffIkJointLimitMode::OneStep, DiffIkVelocityHold::FirstOrder, 200.0}};
  auto const model = CreateOrFail(ArmConfig());
  JointLimits const& limits = model->Limits();
  // A joint rides its bound when v is within the solver's tolerance of the bound computed here.
  constexpr double kRiding = 1e-4;
  std::vector<std::vector<double>> peaks(cases.size());
  for (size_t index = 0; index < cases.size(); ++index) {
    Case const& testCase = cases[index];
    DiffIkConfig config = IkConfig({{"flange", {1, 1, 1}, {1, 1, 1}, 200.0}});
    config.solver = DiffIkConfig{}.solver;
    config.jointLimits.mode = testCase.mode;
    config.velocityHold = testCase.hold;
    config.solveRate = testCase.rate;
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    DiffIkJointLimitConfig const& jointLimits = config.jointLimits;
    Eigen::Vector3d const lowerMargin = limits.positionLower + jointLimits.margin;
    Eigen::Vector3d const upperMargin = limits.positionUpper - jointLimits.margin;
    bool const damper = testCase.mode == DiffIkJointLimitMode::Damper;
    Eigen::Vector3d kept = Eigen::Vector3d::Zero();
    if (damper) {
      kept = jointLimits.margin.array() + jointLimits.stopDistance;
    } else if (testCase.hold == DiffIkVelocityHold::ZeroOrder) {
      kept = jointLimits.margin;
    }
    Eigen::Vector3d const lower = limits.positionLower + kept;
    Eigen::Vector3d const upper = limits.positionUpper - kept;
    double const influence = 0.1; // the default
    double const stop = jointLimits.stopDistance;
    Random random{17};
    for (int sample = 0; sample < kSamples; ++sample) {
      int const joint = sample % 3;
      Eigen::Vector3d past = random.Vector(1.0);
      past[joint] = (sample % 2 == 0 ? 1.0 : -1.0) * 2.6; // the URDF limits are +-2 rad
      RobotState measured = MakeState(random.Vector(1.0), Eigen::Vector3d::Zero(), 0.0, 0.0);
      ASSERT_EQ(ik->Reset(measured), Status::Ok);
      ASSERT_EQ(ik->SetTarget(0, FramePose(model, "flange", past, 0.0)), Status::Ok);
      std::string const label =
          "case " + std::to_string(index) + " sample " + std::to_string(sample);
      JointReference out;
      bool limitReached = false;
      double peak = 0.0;
      uint64_t solves = 0;
      // Every damper peak comes before tick 1000; the joints then ride their bounds.
      for (int tick = 0; tick < 1200; ++tick) {
        measured.time = tick * kTick;
        ASSERT_EQ(ik->Update(measured, out), Status::Ok) << label << " tick " << tick;
        for (Eigen::VectorXd const* position :
             {static_cast<Eigen::VectorXd const*>(&out.position), &ik->CommandedPosition()}) {
          ASSERT_TRUE((position->array() >= lower.array() - 1e-12).all())
              << label << " tick " << tick << ": " << position->transpose();
          ASSERT_TRUE((position->array() <= upper.array() + 1e-12).all())
              << label << " tick " << tick << ": " << position->transpose();
        }
        ASSERT_TRUE((out.velocity.cwiseAbs().array() <= limits.velocity.array()).all());
        limitReached = limitReached || ik->Diagnostics().jointBoundActive;
        if (ik->Diagnostics().solves == solves) {
          continue;
        }
        solves = ik->Diagnostics().solves;
        for (int j = 0; j < 3; ++j) {
          double const q = ik->CommandedPosition()[j];
          double const v = ik->Velocity()[j];
          double const deceleration = (ik->PreviousVelocity()[j] - v) * testCase.rate;
          auto const bound = [&](double gap) {
            return limits.velocity[j] * std::clamp((gap - stop) / (influence - stop), 0.0, 1.0);
          };
          double const upperGap = upperMargin[j] - q;
          double const lowerGap = q - lowerMargin[j];
          if (upperGap < influence && v > 0.0 && v >= bound(upperGap) - kRiding) {
            peak = std::max(peak, deceleration);
          }
          if (lowerGap < influence && v < 0.0 && v <= -bound(lowerGap) + kRiding) {
            peak = std::max(peak, -deceleration);
          }
        }
      }
      EXPECT_TRUE(limitReached) << label;
      if (damper) {
        double const vMax = limits.velocity.maxCoeff();
        EXPECT_LE(peak, 1.05 * vMax * vMax / influence) << label;
      }
      peaks[index].push_back(peak);
    }
  }
  for (int sample = 0; sample < kSamples; ++sample) {
    ASSERT_GT(peaks[0][sample], 0.0) << "the damper must engage, sample " << sample;
    EXPECT_NEAR(peaks[1][sample] / peaks[0][sample], 1.0, 0.1)
        << "the damper's deceleration must not depend on the solve rate, sample " << sample;
  }
}

TEST(DiffIkTest, AccelerationLimitBoundsEveryStep) {
  // Solving every tick toward a target past a joint limit: v changes by at most a_max dt per solve,
  // the joints stop inside their margins, and the braking bound means the limits never have to
  // override the acceleration limit.
  auto const model = CreateOrFail(ArmConfig());
  DiffIkConfig config = IkConfig({{"flange", {1, 1, 1}, {1, 1, 1}, 200.0}});
  config.solver = DiffIkConfig{}.solver;
  config.solveRate = 1.0 / kTick;
  config.jointLimits.mode = DiffIkJointLimitMode::OneStep;
  config.jointLimits.maxAcceleration = Eigen::Vector3d{10.0, 5.0, 20.0};
  config.velocityHold = DiffIkVelocityHold::ZeroOrder;
  auto ik = MakeIk(model, config);
  ASSERT_NE(ik, nullptr);
  JointLimits const& limits = model->Limits();
  Eigen::Vector3d const lower = limits.positionLower + config.jointLimits.margin;
  Eigen::Vector3d const upper = limits.positionUpper - config.jointLimits.margin;
  Eigen::Vector3d const maxStep = config.jointLimits.maxAcceleration * kTick;
  Random random{19};
  for (int sample = 0; sample < kSamples; ++sample) {
    Eigen::Vector3d past = random.Vector(1.0);
    past[sample % 3] = (sample % 2 == 0 ? 1.0 : -1.0) * 2.6;
    RobotState measured = MakeState(random.Vector(1.0), Eigen::Vector3d::Zero(), 0.0, 0.0);
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    ASSERT_EQ(ik->SetTarget(0, FramePose(model, "flange", past, 0.0)), Status::Ok);
    JointReference out;
    Eigen::Vector3d previous = Eigen::Vector3d::Zero();
    for (int tick = 0; tick < 3000; ++tick) {
      measured.time = tick * kTick;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok);
      ASSERT_FALSE(ik->Diagnostics().accelerationLimitOverridden)
          << "sample " << sample << " tick " << tick;
      Eigen::Vector3d const step = (out.velocity - previous).cwiseAbs();
      ASSERT_TRUE((step.array() <= maxStep.array() + 1e-9).all())
          << "sample " << sample << " tick " << tick << ": " << step.transpose();
      ASSERT_TRUE((out.position.array() >= lower.array() - 1e-9).all());
      ASSERT_TRUE((out.position.array() <= upper.array() + 1e-9).all());
      previous = out.velocity;
    }
  }
}

TEST(DiffIkTest, StreamsContinuouslyIntoTheJointSpaceController) {
  // Under each hold: q_ref is continuous across solve boundaries (each tick moves it by at most
  // |dq_ref| tick), the controller tracks exactly the streamed reference, and Reset puts q_d
  // exactly at the measured q. With the zero-order hold dq_ref is the last solve's v and ddq_ref =
  // 0. With the first-order hold dq_ref is continuous too, ddq_ref = (v_k - v_k-1) / dt, and each
  // solve's q_d is the trapezoid step q_d,k-1 + dt (v_k-2 + v_k-1) / 2.
  auto const model = CreateOrFail(ArmConfig());
  JointSpaceControllerConfig jscConfig;
  jscConfig.feedbackLaw = JointFeedbackLaw::InverseDynamics;
  jscConfig.kp = Eigen::Vector3d::Constant(400.0);
  jscConfig.kd = Eigen::Vector3d::Constant(40.0);
  jscConfig.velocityFeedForward = true;
  jscConfig.setpointMode = true;
  jscConfig.filter.maxVelocity = Eigen::Vector3d::Constant(1.0);
  jscConfig.filter.maxAcceleration = Eigen::Vector3d::Constant(1.0);
  jscConfig.filter.maxJerk = Eigen::Vector3d::Constant(1.0);
  std::string error;
  auto jsc = JointSpaceController::Create(model, jscConfig, error);
  ASSERT_NE(jsc, nullptr) << error;
  Random random{23};
  for (DiffIkVelocityHold const hold :
       {DiffIkVelocityHold::ZeroOrder, DiffIkVelocityHold::FirstOrder}) {
    bool const firstOrder = hold == DiffIkVelocityHold::FirstOrder;
    DiffIkConfig config = IkConfig({{"flange", {1, 1, 1}, {1, 1, 1}, 10.0}});
    config.solver = DiffIkConfig{}.solver;
    config.velocityHold = hold;
    double const period = 1.0 / config.solveRate;
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    RobotCommand command{3};
    for (int sample = 0; sample < kSamples; ++sample) {
      RobotState measured =
          MakeState(random.Vector(1.0), random.Vector(0.5), random.Uniform(1.0), 0.0);
      ASSERT_EQ(ik->Reset(measured), Status::Ok);
      ASSERT_EQ(jsc->Reset(measured), Status::Ok);
      EXPECT_TRUE((ik->CommandedPosition().array() == measured.q.array()).all());
      ASSERT_EQ(ik->SetTarget(0, FramePose(model, "flange", random.Vector(1.2), 0.0)), Status::Ok);
      JointReference previous;
      for (int tick = 0; tick < 300; ++tick) {
        measured.time = tick * kTick;
        JointReference out;
        uint64_t const solvesBefore = ik->Diagnostics().solves;
        Eigen::VectorXd const commandedBefore = ik->CommandedPosition();
        Eigen::VectorXd const velocityBefore = ik->Velocity();
        Eigen::VectorXd const previousVelocityBefore = ik->PreviousVelocity();
        ASSERT_EQ(ik->Update(measured, out), Status::Ok);
        bool const solved = ik->Diagnostics().solves != solvesBefore;
        if (tick == 0) {
          EXPECT_TRUE((out.position.array() == measured.q.array()).all());
        } else {
          double const step =
              std::max(
                  previous.velocity.cwiseAbs().maxCoeff(), out.velocity.cwiseAbs().maxCoeff()) *
              kTick;
          EXPECT_LE((out.position - previous.position).cwiseAbs().maxCoeff(), step + 1e-12)
              << "sample " << sample << " tick " << tick;
        }
        if (firstOrder) {
          if (tick > 0) {
            double const change = std::max(
                                      previous.acceleration.cwiseAbs().maxCoeff(),
                                      out.acceleration.cwiseAbs().maxCoeff()) *
                kTick;
            EXPECT_LE((out.velocity - previous.velocity).cwiseAbs().maxCoeff(), change + 1e-12)
                << "dq_ref must be continuous, sample " << sample << " tick " << tick;
          }
          EXPECT_LE(
              (out.acceleration - (ik->Velocity() - ik->PreviousVelocity()) / period)
                  .cwiseAbs()
                  .maxCoeff(),
              1e-12);
          if (solved && tick > 0) {
            Eigen::VectorXd const trapezoid =
                commandedBefore + 0.5 * period * (previousVelocityBefore + velocityBefore);
            EXPECT_LE((ik->CommandedPosition() - trapezoid).cwiseAbs().maxCoeff(), 1e-12)
                << "sample " << sample << " tick " << tick;
            EXPECT_TRUE((ik->PreviousVelocity().array() == velocityBefore.array()).all());
          }
        } else {
          EXPECT_TRUE((out.velocity.array() == ik->Velocity().array()).all());
          EXPECT_TRUE(out.acceleration.isZero(0.0));
        }
        ASSERT_EQ(jsc->SetReference(out), Status::Ok);
        ASSERT_EQ(jsc->Update(measured, command), Status::Ok);
        EXPECT_TRUE((jsc->Reference().position.array() == out.position.array()).all());
        EXPECT_TRUE((command.velocity.array() == out.velocity.array()).all());
        previous = out;
      }
    }
  }
}

TEST(DiffIkTest, FailedSolveHoldsTheCommand) {
  // A solve the solver cannot finish returns its status with v = 0, so the streamed reference holds
  // q_d; Reset recovers. OSQP with one iteration cannot finish.
  auto const model = CreateOrFail(ArmConfig());
  DiffIkConfig config = IkConfig({{"flange", {1, 1, 1}, {1, 1, 1}, 10.0}});
  config.activeSetSolver = false;
  config.solver.maxIterations = 1;
  config.solver.inaccurateResidualTolerance = 1e-12;
  auto ik = MakeIk(model, config);
  ASSERT_NE(ik, nullptr);
  RobotState measured = MakeState({0.2, 0.3, 0.4}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  ASSERT_EQ(
      ik->SetTarget(0, FramePose(model, "flange", Eigen::Vector3d{1.0, -0.5, 0.8}, 0.0)),
      Status::Ok);
  JointReference out;
  EXPECT_EQ(ik->Update(measured, out), Status::SolverFailed);
  EXPECT_EQ(ik->Diagnostics().status, Status::SolverFailed);
  EXPECT_EQ(ik->Diagnostics().solves, 0U);
  EXPECT_TRUE(ik->Velocity().isZero(0.0));
  EXPECT_TRUE((out.position.array() == measured.q.array()).all());
  EXPECT_TRUE(out.velocity.isZero(0.0));
  measured.time = 2.0 / config.solveRate;
  EXPECT_EQ(ik->Update(measured, out), Status::SolverFailed);
  EXPECT_TRUE((out.position.array() == measured.q.array()).all()) << "q_d must hold";
  EXPECT_EQ(ik->Reset(measured), Status::Ok);
}

TEST(DiffIkTest, CreateRejectsConfigurationsWithoutTheirGuarantees) {
  auto const model = CreateOrFail(ArmConfig());
  auto const twoArmModel = CreateOrFail(TwoArmConfig());
  DiffIkConfig const valid = IkConfig({{"flange", {1, 1, 1}, {1, 1, 1}, 10.0}});
  DiffIkConfig const validTwoArm =
      TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::FirstOrder);
  struct Case {
    std::string name;
    bool twoArm;
    std::function<void(DiffIkConfig&)> edit;
  };
  std::vector<Case> const cases = {
      {"no task", false, [](DiffIkConfig& c) { c.tasks.clear(); }},
      {"unknown task frame", false, [](DiffIkConfig& c) { c.tasks[0].frame = "nowhere"; }},
      {"zero gain", false, [](DiffIkConfig& c) { c.tasks[0].gain = 0.0; }},
      {"no damping or posture", false, [](DiffIkConfig& c) { c.damping = 0.0; }},
      {"posture weight size",
       false,
       [](DiffIkConfig& c) { c.posture.weight = Eigen::Vector2d::Ones(); }},
      {"negative error cap", false, [](DiffIkConfig& c) { c.errorCap.translation = -1.0; }},
      {"margin fills the range",
       false,
       [](DiffIkConfig& c) { c.jointLimits.margin = Eigen::Vector3d::Constant(2.0); }},
      {"influence below stop",
       false,
       [](DiffIkConfig& c) { c.jointLimits.influence = Eigen::Vector3d::Constant(0.001); }},
      {"damper too coarse for the solve rate", false, [](DiffIkConfig& c) { c.solveRate = 20.0; }},
      {"one-step margin too small for the first-order hold",
       false,
       [](DiffIkConfig& c) {
         c.jointLimits.mode = DiffIkJointLimitMode::OneStep;
         c.jointLimits.margin = Eigen::Vector3d::Constant(0.001);
       }},
      {"acceleration limit with the first-order hold",
       false,
       [](DiffIkConfig& c) { c.jointLimits.maxAcceleration = Eigen::Vector3d::Ones(); }},
      {"epsAbs too close to the violation tolerance",
       false,
       [](DiffIkConfig& c) { c.solver.epsAbs = c.solver.constraintViolationTolerance; }},
      {"influence not above safety",
       true,
       [](DiffIkConfig& c) { c.collision.influenceDistance = c.collision.safetyDistance; }},
      {"collision damper too coarse for the solve rate",
       true,
       [](DiffIkConfig& c) { c.collision.maxApproachSpeed = 100.0; }},
      {"pair on one frame",
       true,
       [](DiffIkConfig& c) { c.collision.geometry.pairs.push_back({"left_upper", "left_upper"}); }},
      {"repeated pair",
       true,
       [](DiffIkConfig& c) { c.collision.geometry.pairs.push_back({"right_palm", "left_palm"}); }},
      {"unknown body",
       true,
       [](DiffIkConfig& c) { c.collision.geometry.pairs.push_back({"left_palm", "nobody"}); }},
      {"unknown body frame",
       true,
       [](DiffIkConfig& c) { c.collision.geometry.bodies[0].frame = "nowhere"; }},
      {"duplicate body name",
       true,
       [](DiffIkConfig& c) {
         c.collision.geometry.bodies[1].name = c.collision.geometry.bodies[0].name;
       }},
  };
  std::string error;
  ASSERT_NE(DiffIk::Create(model, valid, error), nullptr) << error;
  ASSERT_NE(DiffIk::Create(twoArmModel, validTwoArm, error), nullptr) << error;
  for (Case const& testCase : cases) {
    DiffIkConfig config = testCase.twoArm ? validTwoArm : valid;
    testCase.edit(config);
    error.clear();
    EXPECT_EQ(DiffIk::Create(testCase.twoArm ? twoArmModel : model, config, error), nullptr)
        << testCase.name;
    EXPECT_FALSE(error.empty()) << testCase.name;
  }
}

TEST(DiffIkTest, CollisionDistanceAndRateAreExact) {
  // (a) Every kernel against a brute-force minimization over both segments' parameters: random
  // sphere and capsule pairs, with parallel and collinear-overlapping capsules among them. The
  // reported points and normal must reproduce the gap; coincident cores take the fallback normal.
  {
    Random random{21};
    for (int sample = 0; sample < 200; ++sample) {
      SweptSphere a{
          .start = random.Vector(0.2),
          .end = random.Vector(0.2),
          .radius = 0.03 + random.Uniform(0.02)};
      SweptSphere b{
          .start = random.Vector(0.2),
          .end = random.Vector(0.2),
          .radius = 0.03 + random.Uniform(0.02)};
      Eigen::Vector3d const axis = a.end - a.start;
      switch (sample % 6) {
        case 0:
          a.end = a.start;
          b.end = b.start;
          break;
        case 1:
          a.end = a.start;
          break;
        case 2:
          b.end = b.start;
          break;
        case 3:
          break;
        case 4: // parallel
          b.end = b.start + 0.7 * axis;
          break;
        case 5: // collinear and overlapping: the cores intersect
          b.start = a.start + 0.3 * axis;
          b.end = a.start + 1.2 * axis;
          break;
      }
      Eigen::Vector3d const fallback = random.Vector(1.0);
      PrimitiveDistance const result = PrimitiveDistanceBetween(a, b, fallback);
      EXPECT_NEAR(result.distance, BruteForceGap(a, b), 1e-6) << "sample " << sample;
      EXPECT_NEAR(
          (result.closestA - result.closestB).norm() - a.radius - b.radius, result.distance, 1e-12);
      ASSERT_TRUE(result.normal.allFinite());
      EXPECT_NEAR(result.normal.norm(), 1.0, 1e-12);
      Eigen::Vector3d const expected = result.degenerate
          ? Eigen::Vector3d(fallback.normalized())
          : Eigen::Vector3d((result.closestA - result.closestB).normalized());
      EXPECT_LE((result.normal - expected).norm(), 1e-12) << "sample " << sample;
      EXPECT_EQ(result.degenerate, sample % 6 == 5) << "sample " << sample;
    }
    SweptSphere const sphere{
        .start = Eigen::Vector3d::Ones(), .end = Eigen::Vector3d::Ones(), .radius = 0.1};
    PrimitiveDistance const coincident =
        SphereSphereDistance(sphere, sphere, Eigen::Vector3d::Zero());
    EXPECT_TRUE(coincident.degenerate);
    EXPECT_TRUE(coincident.normal.isApprox(Eigen::Vector3d::UnitX()));
    EXPECT_DOUBLE_EQ(coincident.distance, -0.2);
  }

  // (b) On the two-arm plant, with every pair given a row: the predicted rate a'v + b matches the
  // central difference of the gap along (v, dq_passive), and each row's gap is the pair's gap.
  {
    auto const model = CreateOrFail(TwoArmConfig());
    DiffIkConfig config =
        TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::FirstOrder);
    config.collision.influenceDistance = 10.0;
    config.collision.maxActivePairs = static_cast<int32_t>(config.collision.geometry.pairs.size());
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    constexpr double kEpsilon = 1e-6;
    Random random{23};
    for (int sample = 0; sample < kSamples; ++sample) {
      RobotState measured;
      measured.q = random.Vector(6, 1.5);
      measured.dq = Eigen::VectorXd::Zero(6);
      measured.qPassive = random.Vector(2, 1.0);
      measured.dqPassive = random.Vector(2, 1.0);
      Eigen::VectorXd const v = random.Vector(6, 1.0);
      ASSERT_EQ(ik->Reset(measured), Status::Ok);
      JointReference out;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok);
      ASSERT_EQ(ik->Diagnostics().collision.activePairs, config.collision.maxActivePairs);
      std::vector<double> const gaps = PairGaps(model, config, measured.q, measured.qPassive);
      std::vector<double> const plus = PairGaps(
          model,
          config,
          measured.q + kEpsilon * v,
          measured.qPassive + kEpsilon * measured.dqPassive);
      std::vector<double> const minus = PairGaps(
          model,
          config,
          measured.q - kEpsilon * v,
          measured.qPassive - kEpsilon * measured.dqPassive);
      std::vector<CollisionPair> const& pairs = config.collision.geometry.pairs;
      for (int index = 0; index < ik->Diagnostics().collision.activePairs; ++index) {
        DiffIkCollisionRow const& row = ik->CollisionRows()[index];
        double const predicted = row.rate.dot(v) + row.passiveRate;
        double const difference = (plus[row.pair] - minus[row.pair]) / (2.0 * kEpsilon);
        EXPECT_NEAR(predicted, difference, 1e-6)
            << "sample " << sample << " pair " << pairs[row.pair].first << "-"
            << pairs[row.pair].second;
        EXPECT_NEAR(row.distance.distance, gaps[row.pair], 1e-12);
        EXPECT_NEAR(
            (row.witnessA - row.witnessB).dot(row.distance.normal), row.distance.distance, 1e-12);
      }
    }
  }
}

/* The two-arm IK config with a second capsule on each forearm, a second palm sphere and a table
 * box, so that several body pairs share a pair of frames; every pair within reach of a row. */
DiffIkConfig SharedFramesConfig() {
  DiffIkConfig config = TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::FirstOrder);
  CollisionGeometry& geometry = config.collision.geometry;
  for (std::string const p : {"left_", "right_"}) {
    geometry.bodies.push_back(
        {p + "fore_tip", p + "link3", {0.25, 0.0, 0.0}, {0.25, 0.0, 0.08}, 0.03});
    geometry.bodies.push_back(
        {p + "palm_edge", p + "hand", {0.0, 0.04, 0.0}, {0.0, 0.04, 0.0}, 0.03});
  }
  CollisionBody table{
      .name = "table",
      .frame = "world",
      .start = {0.0, 0.0, -0.45},
      .end = {0.0, 0.0, -0.45},
      .radius = 0.0};
  table.shape = CollisionShape::Box;
  table.halfExtents = {0.4, 0.6, 0.05};
  geometry.bodies.push_back(table);
  geometry.pairs.push_back({"left_tip", "table"});
  geometry.pairs.push_back({"right_palm_edge", "table"});
  for (std::string const left : {"left_fore_tip", "left_palm_edge"}) {
    for (std::string const right :
         {"right_upper",
          "right_fore",
          "right_palm",
          "right_tip",
          "right_fore_tip",
          "right_palm_edge"}) {
      geometry.pairs.push_back({left, right});
    }
  }
  for (std::string const left : {"left_upper", "left_fore", "left_palm", "left_tip"}) {
    for (std::string const right : {"right_fore_tip", "right_palm_edge"}) {
      geometry.pairs.push_back({left, right});
    }
  }
  config.collision.influenceDistance = 10.0;
  config.collision.maxActivePairs = static_cast<int32_t>(geometry.pairs.size());
  return config;
}

TEST(DiffIkTest, EachFramePairTakesOneRowFromItsClosestBodyPair) {
  // A second capsule on each forearm and a second palm sphere make several body pairs share a pair
  // of frames. With rowPerFramePair and rows to spare, every frame pair gets exactly one row,
  // filled by its closest body pair, and that row's rate matches the central difference of its gap;
  // by default every body pair keeps its own row.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig config = SharedFramesConfig();
  CollisionGeometry const& geometry = config.collision.geometry;
  auto const framesOf = [&geometry](CollisionPair const& pair) {
    auto const frameOf = [&geometry](std::string const& name) {
      return std::ranges::find_if(
                 geometry.bodies, [&](auto const& body) { return body.name == name; })
          ->frame;
    };
    std::string first = frameOf(pair.first);
    std::string second = frameOf(pair.second);
    return first < second ? std::pair{first, second} : std::pair{second, first};
  };
  std::set<std::pair<std::string, std::string>> framePairs;
  for (CollisionPair const& pair : geometry.pairs) {
    framePairs.insert(framesOf(pair));
  }
  ASSERT_LT(framePairs.size(), geometry.pairs.size());
  auto perPair = MakeIk(model, config);
  config.collision.rowPerFramePair = true;
  auto ik = MakeIk(model, config);
  ASSERT_TRUE(ik != nullptr && perPair != nullptr);
  // Culling by frame spheres only skips pairs that could not get a row: at the default influence
  // distance, the culled IK's rows equal the unculled one's.
  DiffIkConfig near = config;
  near.collision.influenceDistance = 0.1;
  auto unculled = MakeIk(model, near);
  near.collision.cullByFrameSpheres = true;
  auto culled = MakeIk(model, near);
  ASSERT_TRUE(unculled != nullptr && culled != nullptr);
  constexpr double kEpsilon = 1e-6;
  Random random{29};
  for (int sample = 0; sample < kSamples; ++sample) {
    RobotState measured;
    measured.q = random.Vector(6, 1.5);
    measured.dq = Eigen::VectorXd::Zero(6);
    measured.qPassive = random.Vector(2, 1.0);
    measured.dqPassive = Eigen::VectorXd::Zero(2);
    JointReference out;
    ASSERT_EQ(perPair->Reset(measured), Status::Ok);
    ASSERT_EQ(perPair->Update(measured, out), Status::Ok);
    EXPECT_EQ(
        perPair->Diagnostics().collision.activePairs, static_cast<int32_t>(geometry.pairs.size()));
    ASSERT_EQ(unculled->Reset(measured), Status::Ok);
    ASSERT_EQ(unculled->Update(measured, out), Status::Ok);
    ASSERT_EQ(culled->Reset(measured), Status::Ok);
    ASSERT_EQ(culled->Update(measured, out), Status::Ok);
    ASSERT_EQ(
        culled->Diagnostics().collision.activePairs, unculled->Diagnostics().collision.activePairs);
    for (int index = 0; index < culled->Diagnostics().collision.activePairs; ++index) {
      EXPECT_EQ(culled->CollisionRows()[index].pair, unculled->CollisionRows()[index].pair);
      EXPECT_EQ(
          culled->CollisionRows()[index].distance.distance,
          unculled->CollisionRows()[index].distance.distance);
    }
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    ASSERT_EQ(ik->Update(measured, out), Status::Ok);
    DiffIkCollisionDiagnostics const& collision = ik->Diagnostics().collision;
    Eigen::VectorXd const v = random.Vector(6, 1.0);
    std::vector<double> const plus =
        PairGaps(model, config, measured.q + kEpsilon * v, measured.qPassive);
    std::vector<double> const minus =
        PairGaps(model, config, measured.q - kEpsilon * v, measured.qPassive);
    ASSERT_EQ(collision.activePairs, static_cast<int32_t>(framePairs.size()));
    EXPECT_EQ(collision.pairsDropped, 0);
    std::vector<double> const gaps = PairGaps(model, config, measured.q, measured.qPassive);
    std::set<std::pair<std::string, std::string>> seen;
    for (int index = 0; index < collision.activePairs; ++index) {
      DiffIkCollisionRow const& row = ik->CollisionRows()[index];
      int32_t const pair = row.pair;
      EXPECT_NEAR(row.rate.dot(v), (plus[pair] - minus[pair]) / (2.0 * kEpsilon), 1e-6)
          << "sample " << sample;
      auto const frames = framesOf(geometry.pairs[pair]);
      EXPECT_TRUE(seen.insert(frames).second) << "sample " << sample;
      for (size_t other = 0; other < geometry.pairs.size(); ++other) {
        if (framesOf(geometry.pairs[other]) == frames) {
          EXPECT_LE(gaps[pair], gaps[other] + 1e-12) << "sample " << sample;
        }
      }
    }
  }
}

TEST(DiffIkTest, MeasuredRowsTakeTheSmallerGapWithTheCommandedRate) {
  // When the measured arm trails q_d, every row's gap is the smaller of its pair's gaps at q_d and
  // at the measured configuration, and its rate is still q_d's: the central difference of the gap
  // at q_d along v.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig both = SharedFramesConfig();
  both.collision.rowsAtMeasured = true;
  auto atBoth = MakeIk(model, both);
  ASSERT_NE(atBoth, nullptr);
  constexpr double kEpsilon = 1e-6;
  Random random{31};
  int measuredRows = 0;
  for (int sample = 0; sample < kSamples; ++sample) {
    RobotState commanded;
    commanded.q = random.Vector(6, 1.5);
    commanded.dq = Eigen::VectorXd::Zero(6);
    commanded.qPassive = random.Vector(2, 1.0);
    commanded.dqPassive = Eigen::VectorXd::Zero(2);
    RobotState trailing = commanded;
    trailing.q += random.Vector(6, 0.2);
    JointReference out;
    ASSERT_EQ(atBoth->Reset(commanded), Status::Ok);
    ASSERT_EQ(atBoth->Update(trailing, out), Status::Ok);
    std::vector<double> const atCommand = PairGaps(model, both, commanded.q, commanded.qPassive);
    std::vector<double> const atMeasured = PairGaps(model, both, trailing.q, trailing.qPassive);
    Eigen::VectorXd const v = random.Vector(6, 1.0);
    std::vector<double> const plus =
        PairGaps(model, both, commanded.q + kEpsilon * v, commanded.qPassive);
    std::vector<double> const minus =
        PairGaps(model, both, commanded.q - kEpsilon * v, commanded.qPassive);
    int fromMeasured = 0;
    for (int index = 0; index < atBoth->Diagnostics().collision.activePairs; ++index) {
      DiffIkCollisionRow const& row = atBoth->CollisionRows()[index];
      EXPECT_NEAR(
          row.distance.distance, std::min(atCommand[row.pair], atMeasured[row.pair]), 1e-12);
      EXPECT_EQ(row.atMeasured, atMeasured[row.pair] < atCommand[row.pair]);
      EXPECT_NEAR(row.rate.dot(v), (plus[row.pair] - minus[row.pair]) / (2.0 * kEpsilon), 1e-6);
      fromMeasured += row.atMeasured ? 1 : 0;
    }
    measuredRows += fromMeasured;
  }
  EXPECT_GT(measuredRows, 0);
}

TEST(DiffIkTest, InsideTheSafetyDistanceTheApproachStopsWithoutPushingOut) {
  // Damper rows never ask a pair to separate: inside phi_s their lower bound is clipped at zero,
  // so v = 0 meets every row and the QP is feasible by construction, also with measured rows and
  // the measured arms deeper inside. The hands, started overlapping and driven into each other,
  // stop approaching at q_d but are not pushed back out. The exact solver would report Infeasible
  // otherwise.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig config = TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::FirstOrder);
  config.collision.rowsAtMeasured = true;
  config.activeSetSolver = true;
  auto ik = MakeIk(model, config);
  ASSERT_NE(ik, nullptr);
  Eigen::VectorXd inside(6);
  inside << 0.0, 0.6, -1.2, 0.0, 0.6, -1.2;
  Eigen::VectorXd const hands = Eigen::VectorXd::Zero(2);
  RobotState measured;
  measured.q = inside;
  measured.dq = Eigen::VectorXd::Zero(6);
  measured.qPassive = hands;
  measured.dqPassive = Eigen::VectorXd::Zero(2);
  measured.time = 0.0;
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  pinocchio::SE3 const left = ik->TaskPose(0);
  ASSERT_EQ(ik->SetTarget(0, ik->TaskPose(1)), Status::Ok);
  ASSERT_EQ(ik->SetTarget(1, left), Status::Ok);
  auto const minGap = [&](Eigen::VectorXd const& q) {
    std::vector<double> const gaps = PairGaps(model, config, q, hands);
    return *std::ranges::min_element(gaps);
  };
  double const safety = config.collision.safetyDistance;
  double const initialGap = minGap(inside);
  ASSERT_LT(initialGap, safety);
  // The measured arms sit deeper in each other than q_d, so the rows take the measured gaps.
  Eigen::VectorXd deeper(6);
  deeper << 0.0, 0.55, -1.1, 0.0, 0.55, -1.1;
  int measuredRows = 0;
  uint64_t solves = 0;
  JointReference out;
  for (int tick = 0; tick < 1000; ++tick) {
    measured.time = tick * kTick;
    ASSERT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
    measured.q = out.position + deeper - inside;
    if (ik->Diagnostics().solves != solves) {
      solves = ik->Diagnostics().solves;
      for (int index = 0; index < ik->Diagnostics().collision.activePairs; ++index) {
        DiffIkCollisionRow const& row = ik->CollisionRows()[index];
        measuredRows += row.atMeasured ? 1 : 0;
        if (row.distance.distance < safety) {
          EXPECT_EQ(row.lower, 0.0) << "tick " << tick;
          EXPECT_GE(row.rate.dot(ik->Velocity()), -1e-9) << "tick " << tick;
        }
      }
    }
    EXPECT_GE(minGap(out.position), initialGap - 1e-5) << "tick " << tick;
  }
  EXPECT_GT(measuredRows, 0);
  EXPECT_LT(minGap(out.position), safety) << "the hands must not be pushed out";
}

TEST(DiffIkTest, FastApproachRowsExtendTheDamperPastTheInfluenceDistance) {
  // The hands rush at each other from beyond phi_i. Without fastApproachRows the first row appears
  // at phi_i, where the gap is already closing faster than xi; with it, far pairs that approach
  // faster than the damper's extended bound get rows whose lower bound is that extended bound, and
  // the gap crosses phi_i no faster than xi.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig off = TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::FirstOrder);
  off.tasks[0].gain = 40.0;
  off.tasks[1].gain = 40.0;
  off.collision.fastApproachDistance = 0.35;
  // The exact solver, so the comparison does not depend on OSQP's convergence on each platform.
  off.activeSetSolver = true;
  DiffIkConfig on = off;
  on.collision.fastApproachRows = true;
  DiffIkCollisionConfig const& collision = on.collision;
  double const band = collision.influenceDistance - collision.safetyDistance;
  Eigen::VectorXd far(6);
  far << 0.0, 1.1, -2.2, 0.0, 1.1, -2.2;
  Eigen::VectorXd const hands = Eigen::VectorXd::Zero(2);
  auto const minGap = [&](Eigen::VectorXd const& q) {
    std::vector<double> const gaps = PairGaps(model, on, q, hands);
    return *std::ranges::min_element(gaps);
  };
  ASSERT_GT(minGap(far), collision.influenceDistance + 0.05);
  // The rows extend the damper, so they need its mode and a distance beyond phi_i.
  std::string error;
  DiffIkConfig oneStep =
      TwoArmIkConfig(DiffIkCollisionMode::OneStep, DiffIkVelocityHold::FirstOrder);
  ASSERT_NE(DiffIk::Create(model, oneStep, error), nullptr) << error;
  oneStep.collision.fastApproachRows = true;
  EXPECT_EQ(DiffIk::Create(model, oneStep, error), nullptr);
  DiffIkConfig near = on;
  near.collision.fastApproachDistance = near.collision.influenceDistance;
  EXPECT_EQ(DiffIk::Create(model, near, error), nullptr);
  std::array<double, 2> crossingSpeed{0.0, 0.0};
  std::array<int, 2> farRows{0, 0};
  for (int run = 0; run < 2; ++run) {
    DiffIkConfig const& config = run == 0 ? off : on;
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    RobotState measured;
    measured.q = far;
    measured.dq = Eigen::VectorXd::Zero(6);
    measured.qPassive = hands;
    measured.dqPassive = Eigen::VectorXd::Zero(2);
    measured.time = 0.0;
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    pinocchio::SE3 const left = ik->TaskPose(0);
    ASSERT_EQ(ik->SetTarget(0, ik->TaskPose(1)), Status::Ok);
    ASSERT_EQ(ik->SetTarget(1, left), Status::Ok);
    double gap = minGap(far);
    uint64_t solves = 0;
    JointReference out;
    for (int tick = 0; tick < 1500; ++tick) {
      measured.time = tick * kTick;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
      if (ik->Diagnostics().solves != solves) {
        solves = ik->Diagnostics().solves;
        DiffIkCollisionDiagnostics const& diagnostics = ik->Diagnostics().collision;
        for (int index = 0; index < diagnostics.activePairs; ++index) {
          DiffIkCollisionRow const& row = ik->CollisionRows()[index];
          if (row.distance.distance < collision.influenceDistance) {
            continue;
          }
          ++farRows[run];
          double const extended = -collision.maxApproachSpeed *
              (row.distance.distance - collision.safetyDistance) / band;
          EXPECT_NEAR(row.lower, std::min(0.0, extended), 1e-12) << "tick " << tick;
          EXPECT_GE(
              row.rate.dot(ik->Velocity()), row.lower - config.solver.constraintViolationTolerance)
              << "tick " << tick;
        }
        EXPECT_LE(diagnostics.fastApproachPairs, diagnostics.activePairs);
      }
      double const next = minGap(out.position);
      if (gap >= collision.influenceDistance && next < collision.influenceDistance) {
        crossingSpeed[run] = (gap - next) / kTick;
      }
      gap = next;
      measured.q = out.position;
    }
    EXPECT_GE(gap, collision.safetyDistance - 1e-4);
  }
  EXPECT_EQ(farRows[0], 0);
  EXPECT_GT(farRows[1], 0);
  EXPECT_GT(crossingSpeed[0], collision.maxApproachSpeed);
  EXPECT_LE(crossingSpeed[1], collision.maxApproachSpeed * 1.05);
}

TEST(DiffIkTest, MonitorsReportDroppedPairsAndTheTrackingError) {
  // With every pair inside the safety distance and two rows, every dropped pair is below the
  // safety distance; and the tracking monitor is zero while the arm is at q_d and positive when
  // it trails.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig crowded = SharedFramesConfig();
  crowded.collision.safetyDistance = 9.0;
  crowded.collision.maxActivePairs = 2;
  auto monitored = MakeIk(model, crowded);
  ASSERT_NE(monitored, nullptr);
  Random random{37};
  for (int sample = 0; sample < kSamples; ++sample) {
    RobotState measured;
    measured.q = random.Vector(6, 1.5);
    measured.dq = Eigen::VectorXd::Zero(6);
    measured.qPassive = random.Vector(2, 1.0);
    measured.dqPassive = random.Vector(2, 1.0);
    JointReference out;
    ASSERT_EQ(monitored->Reset(measured), Status::Ok);
    ASSERT_EQ(monitored->Update(measured, out), Status::Ok);
    DiffIkCollisionDiagnostics const& crowd = monitored->Diagnostics().collision;
    EXPECT_GT(crowd.pairsDropped, 0);
    EXPECT_EQ(crowd.droppedBelowSafety, crowd.pairsDropped);
    EXPECT_EQ(crowd.trackingError, 0.0);
    RobotState trailing = measured;
    trailing.q += random.Vector(6, 0.2);
    trailing.time = measured.time + 1.0 / crowded.solveRate;
    ASSERT_EQ(monitored->Update(trailing, out), Status::Ok);
    EXPECT_GT(monitored->Diagnostics().collision.trackingError, 0.0);
  }
}

TEST(DiffIkTest, PostureWhileRowsActiveLeavesRowFreeCommandsUnchanged) {
  // With while_rows_active the posture term only acts on solves after one with collision rows: on
  // a motion that never brings a pair within reach the commands equal those without a posture
  // term, and once the hands are driven together they differ.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig plain = TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::FirstOrder);
  DiffIkConfig gated = plain;
  gated.posture.weight = Eigen::VectorXd::Constant(6, 0.5);
  gated.posture.gain = 2.0;
  gated.posture.whileRowsActive = true;
  // The arms swung away from each other (no pair within reach), and side by side.
  Eigen::VectorXd away(6);
  away << 0.8, 0.8, -1.6, -0.8, 0.8, -1.6;
  Eigen::VectorXd apart(6);
  apart << 0.0, 0.8, -1.6, 0.0, 0.8, -1.6;
  Eigen::VectorXd const hands = Eigen::VectorXd::Zero(2);
  int32_t rowsAway = 0;
  auto const run = [&](DiffIkConfig const& config, bool together) {
    auto ik = MakeIk(model, config);
    EXPECT_NE(ik, nullptr);
    RobotState measured;
    measured.q = together ? apart : away;
    measured.dq = Eigen::VectorXd::Zero(6);
    measured.qPassive = hands;
    measured.dqPassive = Eigen::VectorXd::Zero(2);
    measured.time = 0.0;
    EXPECT_EQ(ik->Reset(measured), Status::Ok);
    pinocchio::SE3 const left = ik->TaskPose(0);
    pinocchio::SE3 const right = ik->TaskPose(1);
    // Apart: each hand 2 cm up, far from the other. Together: each to the other's pose.
    pinocchio::SE3 leftUp = left;
    pinocchio::SE3 rightUp = right;
    leftUp.translation().z() += 0.02;
    rightUp.translation().z() += 0.02;
    EXPECT_EQ(ik->SetTarget(0, together ? right : leftUp), Status::Ok);
    EXPECT_EQ(ik->SetTarget(1, together ? left : rightUp), Status::Ok);
    std::vector<Eigen::VectorXd> commands;
    JointReference out;
    for (int tick = 0; tick < 1000; ++tick) {
      measured.time = tick * kTick;
      EXPECT_EQ(ik->Update(measured, out), Status::Ok);
      commands.push_back(out.position);
      if (!together) {
        rowsAway = std::max(rowsAway, ik->Diagnostics().collision.activePairs);
      }
      measured.q = out.position;
    }
    return commands;
  };
  std::vector<Eigen::VectorXd> const plainApart = run(plain, false);
  std::vector<Eigen::VectorXd> const gatedApart = run(gated, false);
  ASSERT_EQ(rowsAway, 0);
  for (size_t tick = 0; tick < plainApart.size(); ++tick) {
    ASSERT_EQ(plainApart[tick], gatedApart[tick]) << "tick " << tick;
  }
  std::vector<Eigen::VectorXd> const plainTogether = run(plain, true);
  std::vector<Eigen::VectorXd> const gatedTogether = run(gated, true);
  EXPECT_GT((plainTogether.back() - gatedTogether.back()).cwiseAbs().maxCoeff(), 1e-6);
}

TEST(DiffIkTest, ResetForgetsTheCollisionRows) {
  // After driving the arms into contact, Reset at another state must solve exactly as a new IK
  // does there: no row of the earlier contact may survive the reset.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig config = TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::ZeroOrder);
  config.solver.epsAbs = 1e-10;
  config.solver.epsRel = 1e-10;
  config.solver.maxIterations = 1000000;
  auto used = MakeIk(model, config);
  auto fresh = MakeIk(model, config);
  ASSERT_TRUE(used != nullptr && fresh != nullptr);
  RobotState measured;
  measured.q = (Eigen::VectorXd(6) << 0.0, 0.6, -1.2, 0.0, 0.6, -1.2).finished();
  measured.dq = Eigen::VectorXd::Zero(6);
  measured.qPassive = Eigen::VectorXd::Zero(2);
  measured.dqPassive = Eigen::VectorXd::Zero(2);
  measured.time = 0.0;
  ASSERT_EQ(used->Reset(measured), Status::Ok);
  pinocchio::SE3 const left = used->TaskPose(0);
  pinocchio::SE3 const right = used->TaskPose(1);
  ASSERT_EQ(used->SetTarget(0, right), Status::Ok);
  ASSERT_EQ(used->SetTarget(1, left), Status::Ok);
  JointReference out;
  for (int tick = 0; tick < 500; ++tick) {
    measured.time = tick * kTick;
    ASSERT_EQ(used->Update(measured, out), Status::Ok);
    measured.q = out.position;
  }
  ASSERT_GT(used->Diagnostics().collision.activePairs, 1);

  // Hands farther apart, so fewer pairs are close.
  RobotState apart = measured;
  apart.q = (Eigen::VectorXd(6) << 0.0, 0.8, -1.6, 0.0, 0.8, -1.6).finished();
  apart.time = 0.0;
  for (DiffIk* ik : {used.get(), fresh.get()}) {
    ASSERT_EQ(ik->Reset(apart), Status::Ok);
    ASSERT_EQ(ik->SetTarget(0, right), Status::Ok);
    ASSERT_EQ(ik->SetTarget(1, left), Status::Ok);
    ASSERT_EQ(ik->Update(apart, out), Status::Ok);
  }
  EXPECT_EQ(used->Diagnostics().collision.activePairs, fresh->Diagnostics().collision.activePairs);
  EXPECT_LE((used->Velocity() - fresh->Velocity()).norm(), 1e-6)
      << used->Velocity().transpose() << " vs " << fresh->Velocity().transpose();
}

TEST(DiffIkTest, AWorldBodyPlacedByAPoseSolvesAsOneDeclaredThere) {
  // The floor sphere declared at the origin and placed below the left hand by its pose gives the
  // solve of a geometry that declares it there. Only world bodies take a pose.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig config = TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::ZeroOrder);
  CollisionBody& floor = config.collision.geometry.bodies.back();
  floor.start = floor.end = Eigen::Vector3d::Zero();
  auto moved = MakeIk(model, config);
  ASSERT_NE(moved, nullptr);
  RobotState measured;
  measured.q = (Eigen::VectorXd(6) << 0.0, 0.6, -1.2, 0.0, 0.6, -1.2).finished();
  measured.dq = Eigen::VectorXd::Zero(6);
  measured.qPassive = Eigen::VectorXd::Zero(2);
  measured.dqPassive = Eigen::VectorXd::Zero(2);
  measured.time = 0.0;
  ASSERT_EQ(moved->Reset(measured), Status::Ok);
  pinocchio::SE3 const hand = moved->TaskPose(0);
  // 3 cm between the palm (radius 5 cm) and the floor sphere (10 cm): inside the influence
  // distance.
  Eigen::Vector3d const below = hand.translation() - Eigen::Vector3d{0.0, 0.0, 0.18};
  std::optional<int32_t> const body = moved->FindCollisionBody("floor");
  ASSERT_TRUE(body.has_value());
  ASSERT_EQ(
      moved->SetCollisionBodyPose(*body, pinocchio::SE3{Eigen::Matrix3d::Identity(), below}),
      Status::Ok);
  floor.start = floor.end = below;
  auto declared = MakeIk(model, config);
  ASSERT_NE(declared, nullptr);
  pinocchio::SE3 lowered = hand;
  lowered.translation() -= Eigen::Vector3d{0.0, 0.0, 0.1};
  JointReference out;
  for (DiffIk* ik : {moved.get(), declared.get()}) {
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    ASSERT_EQ(ik->SetTarget(0, lowered), Status::Ok);
    ASSERT_EQ(ik->SetTarget(1, ik->TaskPose(1)), Status::Ok);
    ASSERT_EQ(ik->Update(measured, out), Status::Ok);
  }
  EXPECT_GT(moved->Diagnostics().collision.activePairs, 0);
  EXPECT_EQ(
      moved->Diagnostics().collision.minDistance, declared->Diagnostics().collision.minDistance);
  EXPECT_LE((moved->Velocity() - declared->Velocity()).norm(), 1e-12)
      << moved->Velocity().transpose() << " vs " << declared->Velocity().transpose();
  EXPECT_FALSE(moved->FindCollisionBody("left_palm").has_value());
  EXPECT_FALSE(moved->FindCollisionBody("missing").has_value());
  EXPECT_EQ(moved->SetCollisionBodyPose(0, pinocchio::SE3::Identity()), Status::InvalidConfig);
}

TEST(DiffIkTest, BoxDistanceIsExact) {
  // Random spheres and capsules against random oriented boxes, outside, through and inside them:
  // the gap matches a search along the segment, closestA lies on the segment and closestB on the
  // box surface, and their separation along the normal reproduces the gap.
  Random random{37};
  for (int sample = 0; sample < 400; ++sample) {
    Eigen::Vector4d const xyzw = random.Vector(4, 1.0);
    OrientedBox const box{
        .center = random.Vector(0.2),
        .rotation =
            Eigen::Quaterniond(xyzw[3], xyzw[0], xyzw[1], xyzw[2]).normalized().toRotationMatrix(),
        .halfExtents = Eigen::Vector3d::Constant(0.08) + random.Vector(0.06)};
    SweptSphere a{
        .start = box.center + random.Vector(0.4),
        .end = box.center + random.Vector(0.4),
        .radius = 0.03 + random.Uniform(0.02)};
    switch (sample % 4) {
      case 0: // a sphere
        a.end = a.start;
        break;
      case 1: // a capsule anywhere
        break;
      case 2: // a capsule through the center
        a.end = 2.0 * box.center - a.start;
        break;
      case 3: // a short capsule starting inside
        a.start = box.center + random.Vector(0.01);
        a.end = a.start + random.Vector(0.02);
        break;
    }
    PrimitiveDistance const result = SweptSphereBoxDistance(a, box);
    std::string const label = "sample " + std::to_string(sample);
    EXPECT_NEAR(result.distance, BoxBruteForceGap(a, box), 1e-9) << label;
    EXPECT_NEAR(result.normal.norm(), 1.0, 1e-12) << label;
    EXPECT_NEAR(
        (result.closestA - result.closestB).dot(result.normal) - a.radius, result.distance, 1e-12)
        << label;
    Eigen::Vector3d const onBox = box.rotation.transpose() * (result.closestB - box.center);
    EXPECT_NEAR((onBox.cwiseAbs() - box.halfExtents).maxCoeff(), 0.0, 1e-12) << label;
    EXPECT_NEAR(SegmentDistance(a, result.closestA), 0.0, 1e-12) << label;
    EXPECT_FALSE(result.degenerate) << label;
    if (sample % 4 >= 2) {
      EXPECT_LT(result.distance, -a.radius) << label << ": the core enters the box";
    }
  }
  // Exactly, beside an axis-aligned box: above the top face, and beyond an edge.
  OrientedBox const box{
      .center = Eigen::Vector3d::Zero(),
      .rotation = Eigen::Matrix3d::Identity(),
      .halfExtents = {0.1, 0.2, 0.3}};
  SweptSphere const above{.start = {0.05, 0.0, 0.5}, .end = {0.05, 0.0, 0.5}, .radius = 0.05};
  PrimitiveDistance const top = SweptSphereBoxDistance(above, box);
  EXPECT_NEAR(top.distance, 0.15, 1e-15);
  EXPECT_TRUE(top.normal.isApprox(Eigen::Vector3d::UnitZ()));
  EXPECT_TRUE(top.closestB.isApprox(Eigen::Vector3d(0.05, 0.0, 0.3)));
  SweptSphere const beyond{.start = {0.4, 0.0, 0.6}, .end = {0.4, 0.0, 0.6}, .radius = 0.05};
  PrimitiveDistance const edge = SweptSphereBoxDistance(beyond, box);
  EXPECT_NEAR(edge.distance, std::sqrt(0.18) - 0.05, 1e-15);
  EXPECT_TRUE(edge.closestB.isApprox(Eigen::Vector3d(0.1, 0.0, 0.3)));

  // On a tabletop-sized box, the gap's gradient under translating the capsule is its normal (the
  // central difference matches it) above the face, beyond an edge and a corner, and behind and
  // below the back edge, where the gap stays positive: a halfspace would report penetration
  // there.
  OrientedBox const table{
      .center = {0.0, 0.0, -0.05},
      .rotation = Eigen::Matrix3d::Identity(),
      .halfExtents = {0.56, 0.95, 0.05}};
  struct Probe {
    char const* region;
    SweptSphere capsule;
  };
  std::vector<Probe> const probes = {
      {"face", {.start = {0.1, 0.2, 0.08}, .end = {0.25, -0.1, 0.12}, .radius = 0.04}},
      {"edge", {.start = {0.62, 0.1, 0.04}, .end = {0.7, 0.3, 0.09}, .radius = 0.04}},
      {"corner", {.start = {0.62, 1.0, 0.05}, .end = {0.75, 1.1, 0.12}, .radius = 0.04}},
      {"behind and below the back edge",
       {.start = {-0.66, 0.0, -0.15}, .end = {-0.8, 0.2, -0.3}, .radius = 0.04}},
  };
  constexpr double kStep = 1e-6;
  for (Probe const& probe : probes) {
    PrimitiveDistance const result = SweptSphereBoxDistance(probe.capsule, table);
    EXPECT_GT(result.distance, 0.0) << probe.region;
    for (int axis = 0; axis < 3; ++axis) {
      Eigen::Vector3d const step = kStep * Eigen::Vector3d::Unit(axis);
      SweptSphere plus = probe.capsule;
      SweptSphere minus = probe.capsule;
      plus.start += step;
      plus.end += step;
      minus.start -= step;
      minus.end -= step;
      double const difference = (SweptSphereBoxDistance(plus, table).distance -
                                 SweptSphereBoxDistance(minus, table).distance) /
          (2.0 * kStep);
      EXPECT_NEAR(difference, result.normal[axis], 1e-6) << probe.region << " axis " << axis;
    }
  }
}

TEST(DiffIkTest, BoxRowsAreExactAndATableHoldsTheHands) {
  // A world box under the two-arm plant's hands, paired with the palms and fingertips. (a) With
  // every pair given a row, each box row's predicted rate a'v + b matches the central difference
  // of its gap. (b) Commanded 30 cm straight down through it, the hands stop above phi_s in both
  // modes (with the zero-order hold, so OneStep is held to phi_s exactly) and no solve fails.
  auto const model = CreateOrFail(TwoArmConfig());
  Eigen::VectorXd apart(6);
  apart << 0.0, 0.8, -1.6, 0.0, 0.8, -1.6;
  Eigen::VectorXd const hands = Eigen::VectorXd::Zero(2);
  RobotState start;
  start.q = apart;
  start.dq = Eigen::VectorXd::Zero(6);
  start.qPassive = hands;
  start.dqPassive = Eigen::VectorXd::Zero(2);
  auto const withTable = [&](DiffIkCollisionMode mode) {
    DiffIkConfig config = TwoArmIkConfig(mode, DiffIkVelocityHold::ZeroOrder);
    auto probe = MakeIk(model, config);
    EXPECT_EQ(probe->Reset(start), Status::Ok);
    Eigen::Vector3d const left = probe->TaskPose(0).translation();
    Eigen::Vector3d const right = probe->TaskPose(1).translation();
    // The top 12 cm below the lower hand.
    double const top = std::min(left.z(), right.z()) - 0.12;
    Eigen::Vector3d const center(
        0.5 * (left.x() + right.x()), 0.5 * (left.y() + right.y()), top - 0.02);
    CollisionGeometry& geometry = config.collision.geometry;
    geometry.bodies.push_back(
        {"table",
         "world",
         center,
         center,
         0.0,
         CollisionShape::Box,
         Eigen::Quaterniond::Identity(),
         {1.0, 1.0, 0.02}});
    for (std::string const name : {"left_palm", "left_tip", "right_palm", "right_tip"}) {
      geometry.pairs.push_back({name, "table"});
    }
    return config;
  };
  auto const isTablePair = [](DiffIkConfig const& config, int32_t pair) {
    return config.collision.geometry.pairs[pair].second == "table";
  };

  {
    DiffIkConfig config = withTable(DiffIkCollisionMode::Damper);
    config.collision.influenceDistance = 10.0;
    config.collision.maxActivePairs = static_cast<int32_t>(config.collision.geometry.pairs.size());
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    constexpr double kEpsilon = 1e-6;
    Random random{41};
    int checked = 0;
    for (int sample = 0; sample < kSamples; ++sample) {
      RobotState measured = start;
      measured.q = apart + random.Vector(6, 0.3);
      measured.dqPassive = random.Vector(2, 1.0);
      Eigen::VectorXd const v = random.Vector(6, 1.0);
      ASSERT_EQ(ik->Reset(measured), Status::Ok);
      JointReference out;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok);
      std::vector<double> const gaps = PairGaps(model, config, measured.q, measured.qPassive);
      std::vector<double> const plus = PairGaps(
          model,
          config,
          measured.q + kEpsilon * v,
          measured.qPassive + kEpsilon * measured.dqPassive);
      std::vector<double> const minus = PairGaps(
          model,
          config,
          measured.q - kEpsilon * v,
          measured.qPassive - kEpsilon * measured.dqPassive);
      for (int index = 0; index < ik->Diagnostics().collision.activePairs; ++index) {
        DiffIkCollisionRow const& row = ik->CollisionRows()[index];
        if (!isTablePair(config, row.pair)) {
          continue;
        }
        ++checked;
        double const predicted = row.rate.dot(v) + row.passiveRate;
        double const difference = (plus[row.pair] - minus[row.pair]) / (2.0 * kEpsilon);
        EXPECT_NEAR(predicted, difference, 1e-6) << "sample " << sample << " pair " << row.pair;
        EXPECT_NEAR(row.distance.distance, gaps[row.pair], 1e-12);
        EXPECT_NEAR(
            (row.witnessA - row.witnessB).dot(row.distance.normal), row.distance.distance, 1e-12);
      }
    }
    EXPECT_EQ(checked, 4 * kSamples);
  }

  for (DiffIkCollisionMode const mode :
       {DiffIkCollisionMode::Damper, DiffIkCollisionMode::OneStep}) {
    std::string const label = mode == DiffIkCollisionMode::Damper ? "damper" : "one step";
    DiffIkConfig const config = withTable(mode);
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    RobotState measured = start;
    measured.time = 0.0;
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    for (int task = 0; task < 2; ++task) {
      pinocchio::SE3 target = ik->TaskPose(task);
      target.translation().z() -= 0.3;
      ASSERT_EQ(ik->SetTarget(task, target), Status::Ok);
    }
    auto const tableGap = [&](Eigen::VectorXd const& q) {
      std::vector<double> const gaps = PairGaps(model, config, q, hands);
      double lowest = std::numeric_limits<double>::infinity();
      for (size_t pair = 0; pair < gaps.size(); ++pair) {
        if (isTablePair(config, static_cast<int32_t>(pair))) {
          lowest = std::min(lowest, gaps[pair]);
        }
      }
      return lowest;
    };
    double const safety = config.collision.safetyDistance;
    ASSERT_GT(tableGap(measured.q), safety) << label;
    double lowest = tableGap(measured.q);
    JointReference out;
    for (int tick = 0; tick < 2000; ++tick) {
      measured.time = tick * kTick;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok) << label << " tick " << tick;
      lowest = std::min(lowest, tableGap(out.position));
      measured.q = out.position;
    }
    EXPECT_GE(lowest, safety - 1e-4) << label;
    EXPECT_LT(lowest, config.collision.influenceDistance)
        << label << ": the hands must have closed in";
  }
}

TEST(DiffIkTest, CollisionConstraintKeepsArmsApart) {
  // A kinematic loop on the two-arm plant: the reference is tracked exactly at 1 kHz and the IK
  // solves at 200 Hz, with each hand commanded to the other's position, through the other hand.
  // In both modes and holds the gap never drops below phi_s (to 1e-4 m of curvature between
  // solves) and no solve fails; started inside phi_s, the gap never decreases. With the damper
  // the approach speed at each solve, by central difference along v_k, is at most xi (phi -
  // phi_s) / (phi_i - phi_s), to the solver's tolerance. OneStep with the first-order hold may
  // pass phi_s by dt |phi_dot| / 2, since the trapezoid step carries v_{k-1}; that is the bound
  // it is held to.
  auto const model = CreateOrFail(TwoArmConfig());
  // Each hand 12 cm (apart) and 4.6 cm (overlapping) from the middle, mirrored.
  Eigen::VectorXd apart(6);
  apart << 0.0, 0.8, -1.6, 0.0, 0.8, -1.6;
  Eigen::VectorXd inside(6);
  inside << 0.0, 0.6, -1.2, 0.0, 0.6, -1.2;
  Eigen::VectorXd const hands = Eigen::VectorXd::Zero(2);
  for (DiffIkCollisionMode const mode :
       {DiffIkCollisionMode::Damper, DiffIkCollisionMode::OneStep}) {
    for (DiffIkVelocityHold const hold :
         {DiffIkVelocityHold::FirstOrder, DiffIkVelocityHold::ZeroOrder}) {
      DiffIkConfig const config = TwoArmIkConfig(mode, hold);
      auto ik = MakeIk(model, config);
      ASSERT_NE(ik, nullptr);
      double const period = 1.0 / config.solveRate;
      DiffIkCollisionConfig const& collision = config.collision;
      double const safety = collision.safetyDistance;
      bool const overshoots =
          mode == DiffIkCollisionMode::OneStep && hold == DiffIkVelocityHold::FirstOrder;
      for (Eigen::VectorXd const* start : {&apart, &inside}) {
        bool const startsInside = start == &inside;
        std::string const label =
            std::string(mode == DiffIkCollisionMode::Damper ? "damper" : "one step") +
            (hold == DiffIkVelocityHold::FirstOrder ? ", first order" : ", zero order") +
            (startsInside ? ", inside" : ", apart");
        RobotState measured;
        measured.q = *start;
        measured.dq = Eigen::VectorXd::Zero(6);
        measured.qPassive = hands;
        measured.dqPassive = Eigen::VectorXd::Zero(2);
        measured.time = 0.0;
        ASSERT_EQ(ik->Reset(measured), Status::Ok);
        pinocchio::SE3 const left = ik->TaskPose(0);
        ASSERT_EQ(ik->SetTarget(0, ik->TaskPose(1)), Status::Ok);
        ASSERT_EQ(ik->SetTarget(1, left), Status::Ok);
        auto const minGap = [&](Eigen::VectorXd const& q) {
          std::vector<double> const gaps = PairGaps(model, config, q, hands);
          return *std::ranges::min_element(gaps);
        };
        double gap = minGap(measured.q);
        double const initialGap = gap;
        ASSERT_EQ(startsInside, initialGap < safety) << label;
        double lowest = gap;
        double fastestApproach = 0.0;
        uint64_t solves = 0;
        int engaged = 0;
        JointReference out;
        for (int tick = 0; tick < 2000; ++tick) {
          measured.time = tick * kTick;
          ASSERT_EQ(ik->Update(measured, out), Status::Ok)
              << label << " tick " << tick << " quality "
              << static_cast<int>(ik->Diagnostics().quality) << " residuals "
              << ik->Diagnostics().primalResidual << " " << ik->Diagnostics().dualResidual;
          int32_t const activePairs = ik->Diagnostics().collision.activePairs;
          if (ik->Diagnostics().solves != solves) {
            solves = ik->Diagnostics().solves;
            if (activePairs > 0) {
              ++engaged;
            }
            if (mode == DiffIkCollisionMode::Damper && activePairs > 0) {
              DiffIkCollisionRow const& closest = ik->CollisionRows()[0];
              constexpr double kEpsilon = 1e-6;
              Eigen::VectorXd const& q = ik->CommandedPosition();
              Eigen::VectorXd const& v = ik->Velocity();
              double const rate = (PairGaps(model, config, q + kEpsilon * v, hands)[closest.pair] -
                                   PairGaps(model, config, q - kEpsilon * v, hands)[closest.pair]) /
                  (2.0 * kEpsilon);
              double const phi = closest.distance.distance;
              double const bound = -collision.maxApproachSpeed * std::max(phi - safety, 0.0) /
                  (collision.influenceDistance - safety);
              // 1e-6 for the difference quotient, plus the tolerance DiffIk meets rows to.
              double const tolerance = 1e-6 + config.solver.constraintViolationTolerance;
              EXPECT_GE(rate, bound - tolerance) << label << " tick " << tick;
            }
          }
          double const next = minGap(out.position);
          fastestApproach = std::max(fastestApproach, (gap - next) / kTick);
          if (startsInside) {
            ASSERT_GE(next, gap - 1e-5) << label << " tick " << tick;
          }
          gap = next;
          lowest = std::min(lowest, gap);
          measured.q = out.position;
        }
        EXPECT_GT(engaged, 0) << label;
        if (startsInside) {
          EXPECT_GE(gap, initialGap - 1e-9) << label;
        } else {
          double const allowed = overshoots ? 0.5 * period * fastestApproach : 0.0;
          EXPECT_GE(lowest, safety - allowed - 1e-4) << label;
          EXPECT_LT(lowest, collision.influenceDistance)
              << label << ": the hands must have closed in";
        }
      }
    }
  }
}

/* Runs the hands into each other (each commanded to the other's pose) for `ticks`, tracking the
 * reference exactly; returns every Update's status and fills the smallest gap of each tick and
 * the velocity of each solve. */
std::vector<Status> RunHandsTogether(
    std::shared_ptr<RobotModel const> const& model,
    DiffIkConfig const& config,
    int ticks,
    std::vector<double>& gaps,
    std::vector<Eigen::VectorXd>& velocities) {
  auto ik = MakeIk(model, config);
  EXPECT_NE(ik, nullptr);
  Eigen::VectorXd apart(6);
  apart << 0.0, 0.8, -1.6, 0.0, 0.8, -1.6;
  Eigen::VectorXd const hands = Eigen::VectorXd::Zero(2);
  RobotState measured;
  measured.q = apart;
  measured.dq = Eigen::VectorXd::Zero(6);
  measured.qPassive = hands;
  measured.dqPassive = Eigen::VectorXd::Zero(2);
  measured.time = 0.0;
  EXPECT_EQ(ik->Reset(measured), Status::Ok);
  pinocchio::SE3 const left = ik->TaskPose(0);
  EXPECT_EQ(ik->SetTarget(0, ik->TaskPose(1)), Status::Ok);
  EXPECT_EQ(ik->SetTarget(1, left), Status::Ok);
  std::vector<Status> statuses;
  JointReference out;
  uint64_t solves = 0;
  for (int tick = 0; tick < ticks; ++tick) {
    measured.time = tick * kTick;
    statuses.push_back(ik->Update(measured, out));
    if (statuses.back() != Status::Ok) {
      continue;
    }
    std::vector<double> const pairGaps = PairGaps(model, config, out.position, hands);
    gaps.push_back(*std::ranges::min_element(pairGaps));
    if (ik->Diagnostics().solves != solves) {
      solves = ik->Diagnostics().solves;
      velocities.push_back(ik->Velocity());
    }
    measured.q = out.position;
  }
  return statuses;
}

TEST(DiffIkTest, ActiveSetSolverMatchesOsqp) {
  // The same closed loop solved by OSQP and by the exact active-set method: every solve
  // succeeds, the hands stop at phi_s, and the first solve's velocities agree to OSQP's
  // tolerance.
  auto const model = CreateOrFail(TwoArmConfig());
  DiffIkConfig osqp = TwoArmIkConfig(DiffIkCollisionMode::Damper, DiffIkVelocityHold::FirstOrder);
  osqp.activeSetSolver = false;
  DiffIkConfig exact = osqp;
  exact.activeSetSolver = true;
  std::vector<double> osqpGaps;
  std::vector<double> exactGaps;
  std::vector<Eigen::VectorXd> osqpVelocities;
  std::vector<Eigen::VectorXd> exactVelocities;
  for (Status const status : RunHandsTogether(model, osqp, 1500, osqpGaps, osqpVelocities)) {
    ASSERT_EQ(status, Status::Ok);
  }
  for (Status const status : RunHandsTogether(model, exact, 1500, exactGaps, exactVelocities)) {
    ASSERT_EQ(status, Status::Ok);
  }
  // The first solve sees the same problem; afterwards the loops drift apart by OSQP's tolerance.
  ASSERT_FALSE(exactVelocities.empty());
  EXPECT_LT((exactVelocities[0] - osqpVelocities[0]).cwiseAbs().maxCoeff(), 1e-5);
  double const safety = exact.collision.safetyDistance;
  EXPECT_GE(*std::min_element(exactGaps.begin(), exactGaps.end()), safety - 1e-4);
  EXPECT_LT(
      *std::min_element(exactGaps.begin(), exactGaps.end()), exact.collision.influenceDistance);
}

} // namespace
} // namespace superdex::control
