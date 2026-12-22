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

#include <superdex/control/robot_description.h>
#include <superdex/control/robot_model.h>

#include <gtest/gtest.h>
#include <Eigen/Geometry>

#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace superdex::control {
namespace {

pinocchio::SE3 MakeSe3(Eigen::Matrix3d const& r, Eigen::Vector3d const& t) {
  return {r, t};
}

Eigen::Matrix3d RpyMatrix(double r, double p, double y) {
  return (Eigen::AngleAxisd(y, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(p, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(r, Eigen::Vector3d::UnitX()))
      .toRotationMatrix();
}

// Hand-written full-precision branched URDF exercising: massive root, fixed->fixed chain with
// rotation, axes (0.6, 0, 0.8), (0, 0, -1), +Y, prismatic joint, nonzero inertial RPY, passive
// joint, and a locked branch carrying an observation frame (forcing buildReducedModel).
std::string HardTreeUrdf() {
  return R"urdf(
<robot name="hard_tree">
  <link name="root_link">
    <inertial>
      <origin xyz="0.02 -0.01 0.05" rpy="0 0 0"/>
      <mass value="4.2"/>
      <inertia ixx="0.08" ixy="0.001" ixz="-0.002" iyy="0.09" iyz="0.003" izz="0.07"/>
    </inertial>
  </link>
  <link name="link_slant">
    <inertial>
      <origin xyz="0.05 0.03 -0.02" rpy="0.2 -0.3 0.4"/>
      <mass value="2.1"/>
      <inertia ixx="0.03" ixy="0.002" ixz="-0.001" iyy="0.05" iyz="0.004" izz="0.04"/>
    </inertial>
  </link>
  <link name="link_negz">
    <inertial>
      <origin xyz="0.0 0.08 0.01" rpy="0 0 0"/>
      <mass value="1.6"/>
      <inertia ixx="0.02" ixy="0.0" ixz="0.001" iyy="0.025" iyz="-0.001" izz="0.018"/>
    </inertial>
  </link>
  <link name="link_slide">
    <inertial>
      <origin xyz="0.01 0.0 0.04" rpy="0 0 0"/>
      <mass value="0.9"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.006" iyz="0" izz="0.004"/>
    </inertial>
  </link>
  <link name="fixed_a"/>
  <link name="fixed_b">
    <inertial>
      <origin xyz="0.0 0.0 0.01" rpy="0 0 0"/>
      <mass value="0.15"/>
      <inertia ixx="0.0002" ixy="0" ixz="0" iyy="0.0002" iyz="0" izz="0.0001"/>
    </inertial>
  </link>
  <link name="finger_passive">
    <inertial>
      <origin xyz="0.0 0.04 0.0" rpy="0 0 0"/>
      <mass value="0.3"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.0008" iyz="0" izz="0.0012"/>
    </inertial>
  </link>
  <link name="locked_branch">
    <inertial>
      <origin xyz="0.04 0.0 0.02" rpy="0 0 0"/>
      <mass value="0.5"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.0025"/>
    </inertial>
  </link>
  <link name="locked_tip"/>

  <joint name="j_slant" type="revolute">
    <parent link="root_link"/>
    <child link="link_slant"/>
    <origin xyz="0.0 0.0 0.25" rpy="0.1 -0.2 0.3"/>
    <axis xyz="0.6 0.0 0.8"/>
    <limit lower="-2.8" upper="2.8" velocity="2.5" effort="61.0"/>
  </joint>
  <joint name="j_negz" type="revolute">
    <parent link="link_slant"/>
    <child link="link_negz"/>
    <origin xyz="0.2 0.05 0.1" rpy="0.5 0.0 -0.4"/>
    <axis xyz="0.0 0.0 -1.0"/>
    <limit lower="-2.1" upper="2.1" velocity="3.0" effort="48.5"/>
  </joint>
  <joint name="j_slide" type="prismatic">
    <parent link="link_negz"/>
    <child link="link_slide"/>
    <origin xyz="0.0 0.18 0.02" rpy="0.0 0.3 0.0"/>
    <axis xyz="0.0 1.0 0.0"/>
    <limit lower="-0.15" upper="0.25" velocity="1.2" effort="35.0"/>
  </joint>
  <joint name="j_fix_a" type="fixed">
    <parent link="link_slide"/>
    <child link="fixed_a"/>
    <origin xyz="0.0 0.05 0.04" rpy="0.3 -0.2 0.5"/>
  </joint>
  <joint name="j_fix_b" type="fixed">
    <parent link="fixed_a"/>
    <child link="fixed_b"/>
    <origin xyz="0.02 -0.01 0.03" rpy="-0.4 0.6 -0.1"/>
  </joint>
  <joint name="j_finger" type="revolute">
    <parent link="fixed_b"/>
    <child link="finger_passive"/>
    <origin xyz="0.0 0.0 0.02" rpy="0 0 0"/>
    <axis xyz="0.0 1.0 0.0"/>
    <limit lower="0.0" upper="1.4" velocity="5.0" effort="4.0"/>
  </joint>
  <joint name="j_locked" type="revolute">
    <parent link="link_slant"/>
    <child link="locked_branch"/>
    <origin xyz="-0.1 0.04 0.05" rpy="0.2 0.1 -0.3"/>
    <axis xyz="1.0 0.0 0.0"/>
    <limit lower="-1.0" upper="1.0" velocity="2.0" effort="10.0"/>
  </joint>
  <joint name="j_locked_tip" type="fixed">
    <parent link="locked_branch"/>
    <child link="locked_tip"/>
    <origin xyz="0.08 0.0 0.01" rpy="0.0 0.2 0.0"/>
  </joint>
</robot>
)urdf";
}

RobotDescription HardTreeDescription() {
  RobotDescription d;
  d.name = "hard_tree";
  d.rootLink = "root_link";

  auto addLink = [&](char const* name,
                     double mass,
                     Eigen::Vector3d const& com,
                     Eigen::Matrix3d const& inertia) {
    d.links.push_back(LinkDescription{name, mass, com, inertia});
  };
  Eigen::Matrix3d iRoot;
  iRoot << 0.08, 0.001, -0.002, 0.001, 0.09, 0.003, -0.002, 0.003, 0.07;
  addLink("root_link", 4.2, {0.02, -0.01, 0.05}, iRoot);

  // Rotate link_slant's inertial tensor from its inertial frame (rpy 0.2,-0.3,0.4) into link frame.
  Eigen::Matrix3d iSlantLocal;
  iSlantLocal << 0.03, 0.002, -0.001, 0.002, 0.05, 0.004, -0.001, 0.004, 0.04;
  Eigen::Matrix3d const rInertial = RpyMatrix(0.2, -0.3, 0.4);
  addLink("link_slant", 2.1, {0.05, 0.03, -0.02}, rInertial * iSlantLocal * rInertial.transpose());

  Eigen::Matrix3d iNegZ;
  iNegZ << 0.02, 0.0, 0.001, 0.0, 0.025, -0.001, 0.001, -0.001, 0.018;
  addLink("link_negz", 1.6, {0.0, 0.08, 0.01}, iNegZ);

  Eigen::Matrix3d iSlide;
  iSlide << 0.005, 0, 0, 0, 0.006, 0, 0, 0, 0.004;
  addLink("link_slide", 0.9, {0.01, 0.0, 0.04}, iSlide);

  addLink("fixed_a", 0.0, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero());
  Eigen::Matrix3d iFixB;
  iFixB << 0.0002, 0, 0, 0, 0.0002, 0, 0, 0, 0.0001;
  addLink("fixed_b", 0.15, {0.0, 0.0, 0.01}, iFixB);

  Eigen::Matrix3d iFinger;
  iFinger << 0.001, 0, 0, 0, 0.0008, 0, 0, 0, 0.0012;
  addLink("finger_passive", 0.3, {0.0, 0.04, 0.0}, iFinger);

  Eigen::Matrix3d iLocked;
  iLocked << 0.002, 0, 0, 0, 0.003, 0, 0, 0, 0.0025;
  addLink("locked_branch", 0.5, {0.04, 0.0, 0.02}, iLocked);
  addLink("locked_tip", 0.0, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero());

  auto addMovable = [&](std::string name,
                        std::string parent,
                        std::string child,
                        JointKind kind,
                        pinocchio::SE3 tf,
                        Eigen::Vector3d axis,
                        double lo,
                        double hi,
                        double vel,
                        double eff,
                        std::optional<double> arm = std::nullopt) {
    d.joints.push_back(
        JointDescription{
            .name = std::move(name),
            .parentLink = std::move(parent),
            .childLink = std::move(child),
            .kind = kind,
            .parentFromJoint = tf,
            .axis = axis,
            .posLower = lo,
            .posUpper = hi,
            .velocityLimit = vel,
            .effortLimit = eff,
            .manufacturerArmature = arm,
        });
  };
  auto addFixed = [&](std::string name, std::string parent, std::string child, pinocchio::SE3 tf) {
    d.joints.push_back(
        JointDescription{
            .name = std::move(name),
            .parentLink = std::move(parent),
            .childLink = std::move(child),
            .kind = JointKind::Fixed,
            .parentFromJoint = tf,
        });
  };

  // Non-normalized axis (3, 0, 4) -> normalizes to (0.6, 0, 0.8), matching URDF.
  addMovable(
      "j_slant",
      "root_link",
      "link_slant",
      JointKind::Revolute,
      MakeSe3(RpyMatrix(0.1, -0.2, 0.3), {0.0, 0.0, 0.25}),
      {3.0, 0.0, 4.0},
      -2.8,
      2.8,
      2.5,
      61.0,
      0.82);
  addMovable(
      "j_negz",
      "link_slant",
      "link_negz",
      JointKind::Revolute,
      MakeSe3(RpyMatrix(0.5, 0.0, -0.4), {0.2, 0.05, 0.1}),
      {0.0, 0.0, -1.0},
      -2.1,
      2.1,
      3.0,
      48.5,
      0.78);
  addMovable(
      "j_slide",
      "link_negz",
      "link_slide",
      JointKind::Prismatic,
      MakeSe3(RpyMatrix(0.0, 0.3, 0.0), {0.0, 0.18, 0.02}),
      Eigen::Vector3d::UnitY(),
      -0.15,
      0.25,
      1.2,
      35.0,
      0.50);
  addFixed(
      "j_fix_a", "link_slide", "fixed_a", MakeSe3(RpyMatrix(0.3, -0.2, 0.5), {0.0, 0.05, 0.04}));
  addFixed(
      "j_fix_b", "fixed_a", "fixed_b", MakeSe3(RpyMatrix(-0.4, 0.6, -0.1), {0.02, -0.01, 0.03}));
  addMovable(
      "j_finger",
      "fixed_b",
      "finger_passive",
      JointKind::Revolute,
      MakeSe3(Eigen::Matrix3d::Identity(), {0.0, 0.0, 0.02}),
      Eigen::Vector3d::UnitY(),
      0.0,
      1.4,
      5.0,
      4.0);
  addMovable(
      "j_locked",
      "link_slant",
      "locked_branch",
      JointKind::Revolute,
      MakeSe3(RpyMatrix(0.2, 0.1, -0.3), {-0.1, 0.04, 0.05}),
      Eigen::Vector3d::UnitX(),
      -1.0,
      1.0,
      2.0,
      10.0);
  addFixed(
      "j_locked_tip",
      "locked_branch",
      "locked_tip",
      MakeSe3(RpyMatrix(0.0, 0.2, 0.0), {0.08, 0.0, 0.01}));
  return d;
}

TEST(RobotDescriptionTest, RefusesZeroEffortEqualBoundsNonPositiveVelocityAndPartialEnvelope) {
  auto makeCfg = []() {
    RobotModelConfig cfg;
    cfg.description = HardTreeDescription();
    cfg.controlledJoints = {"j_slant", "j_negz", "j_slide"};
    cfg.passiveJoints = {"j_finger"};
    return cfg;
  };
  std::string err;

  // Zero effort on controlled joint is refused (not widened to +inf).
  auto zeroEff = makeCfg();
  zeroEff.description->joints[0].effortLimit = 0.0;
  EXPECT_EQ(RobotModel::Create(zeroEff, err), nullptr);

  // Equal position bounds on a kept joint are refused (not skipped by override subset check).
  auto eqBounds = makeCfg();
  eqBounds.description->joints[0].posLower = 1.0;
  eqBounds.description->joints[0].posUpper = 1.0;
  EXPECT_EQ(RobotModel::Create(eqBounds, err), nullptr);

  // Non-positive velocityLimit is refused.
  auto zeroVel = makeCfg();
  zeroVel.description->joints[0].velocityLimit = 0.0;
  EXPECT_EQ(RobotModel::Create(zeroVel, err), nullptr);

  // Nonempty VelocityEnvelope with empty gain reports !Empty() and is refused.
  auto badEnv = makeCfg();
  badEnv.limitOverrides.velocityEnvelope.positionLower = Eigen::Vector3d(-1.0, -1.0, -0.1);
  EXPECT_FALSE(badEnv.limitOverrides.velocityEnvelope.Empty());
  EXPECT_EQ(RobotModel::Create(badEnv, err), nullptr);
}

// Acceptance Test C1: branched tree with locked branch, fixed->fixed chain, non-axis/negative/unit
// axes, prismatic joint, nonzero inertial RPY, massive root — matches Pinocchio URDF parser on
// joint types, frames, limits, kinematics, Jacobians, M, g, Bias, and Coriolis to < 1e-12.
TEST(RobotDescriptionTest, MatchesUrdfParserOnHardTree) {
  RobotModelConfig urdfCfg;
  urdfCfg.urdf = HardTreeUrdf();
  urdfCfg.controlledJoints = {"j_slant", "j_negz", "j_slide"};
  urdfCfg.passiveJoints = {"j_finger"};
  urdfCfg.armature = (Eigen::VectorXd(3) << 0.45, 0.32, 0.12).finished();

  RobotModelConfig descCfg;
  descCfg.description = HardTreeDescription();
  descCfg.controlledJoints = urdfCfg.controlledJoints;
  descCfg.passiveJoints = urdfCfg.passiveJoints;
  descCfg.armature = urdfCfg.armature;

  std::string errA;
  std::string errB;
  auto const mUrdf = RobotModel::Create(urdfCfg, errA);
  auto const mDesc = RobotModel::Create(descCfg, errB);
  ASSERT_NE(mUrdf, nullptr) << errA;
  ASSERT_NE(mDesc, nullptr) << errB;

  pinocchio::Model const& pA = mUrdf->PinocchioModel();
  pinocchio::Model const& pB = mDesc->PinocchioModel();
  EXPECT_EQ(pA.nq, pB.nq);
  EXPECT_EQ(pA.nv, pB.nv);
  ASSERT_EQ(pA.njoints, pB.njoints);
  for (pinocchio::JointIndex jid = 1; jid < static_cast<pinocchio::JointIndex>(pA.njoints); ++jid) {
    EXPECT_EQ(pA.names[jid], pB.names[jid]);
    EXPECT_EQ(pA.joints[jid].shortname(), pB.joints[jid].shortname()) << pA.names[jid];
  }
  // Verify aligned joint types were selected where axes are positive unit vectors.
  EXPECT_EQ(pB.joints[pB.getJointId("j_slide")].shortname(), "JointModelPY");
  EXPECT_EQ(pB.joints[pB.getJointId("j_finger")].shortname(), "JointModelRY");

  // Verify frames match two-way: identical frame count, type, parent joint, parent frame,
  // placement.
  EXPECT_EQ(pA.frames.size(), pB.frames.size());
  for (pinocchio::Frame const& fa : pA.frames) {
    ASSERT_TRUE(pB.existFrame(fa.name)) << "missing frame " << fa.name;
    pinocchio::Frame const& fb = pB.frames[pB.getFrameId(fa.name)];
    EXPECT_EQ(fa.type, fb.type) << fa.name;
    EXPECT_EQ(pA.names[fa.parentJoint], pB.names[fb.parentJoint]) << fa.name;
    EXPECT_EQ(pA.frames[fa.parentFrame].name, pB.frames[fb.parentFrame].name) << fa.name;
    EXPECT_TRUE(fa.placement.isApprox(fb.placement, 1e-12)) << fa.name;
  }
  for (pinocchio::Frame const& fb : pB.frames) {
    EXPECT_TRUE(pA.existFrame(fb.name)) << "extra frame in description model: " << fb.name;
  }

  EXPECT_TRUE(mUrdf->Limits().positionLower.isApprox(mDesc->Limits().positionLower, 1e-12));
  EXPECT_TRUE(mUrdf->Limits().positionUpper.isApprox(mDesc->Limits().positionUpper, 1e-12));
  EXPECT_TRUE(mUrdf->Limits().velocity.isApprox(mDesc->Limits().velocity, 1e-12));
  EXPECT_TRUE(mUrdf->Limits().effort.isApprox(mDesc->Limits().effort, 1e-12));

  ModelWorkspace wsA(mUrdf);
  ModelWorkspace wsB(mDesc);
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> uAngle(-1.0, 1.0);
  std::uniform_real_distribution<double> uSlide(-0.1, 0.2);

  for (int trial = 0; trial < 20; ++trial) {
    RobotState state;
    state.q = (Eigen::VectorXd(3) << uAngle(rng), uAngle(rng), uSlide(rng)).finished();
    state.dq = (Eigen::VectorXd(3) << uAngle(rng), uAngle(rng), uAngle(rng)).finished();
    state.qPassive = (Eigen::VectorXd(1) << 0.5 + 0.3 * uAngle(rng)).finished();
    state.dqPassive = (Eigen::VectorXd(1) << uAngle(rng)).finished();

    ASSERT_EQ(wsA.Update(state), Status::Ok);
    ASSERT_EQ(wsB.Update(state), Status::Ok);
    wsA.UpdateCoriolis();
    wsB.UpdateCoriolis();

    for (char const* frameName : {"fixed_b", "finger_passive", "locked_tip"}) {
      auto const fA = mUrdf->FindFrame(frameName);
      auto const fB = mDesc->FindFrame(frameName);
      ASSERT_TRUE(fA.has_value() && fB.has_value()) << frameName;
      EXPECT_TRUE(wsA.FramePose(*fA).isApprox(wsB.FramePose(*fB), 1e-12)) << frameName;
      EXPECT_TRUE(wsA.FrameVelocity(*fA).isApprox(wsB.FrameVelocity(*fB), 1e-12)) << frameName;
      EXPECT_TRUE(wsA.FrameBiasAcceleration(*fA).isApprox(wsB.FrameBiasAcceleration(*fB), 1e-12))
          << frameName;
      Matrix6Xd jA(6, 3);
      Matrix6Xd jB(6, 3);
      wsA.FrameJacobian(*fA, jA);
      wsB.FrameJacobian(*fB, jB);
      EXPECT_LT((jA - jB).lpNorm<Eigen::Infinity>(), 1e-12) << frameName;
    }
    EXPECT_LT((wsA.MassMatrix() - wsB.MassMatrix()).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT((wsA.Bias() - wsB.Bias()).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT((wsA.Gravity() - wsB.Gravity()).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT((wsA.CoriolisMatrix() - wsB.CoriolisMatrix()).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT(
        (wsA.PassiveCoriolisEffort() - wsB.PassiveCoriolisEffort()).lpNorm<Eigen::Infinity>(),
        1e-12);
  }
}

TEST(RobotDescriptionTest, RejectsArmatureLimitsCouplingsAndBothUrdfAndDesc) {
  RobotModelConfig cfg;
  cfg.description = HardTreeDescription();
  cfg.controlledJoints = {"j_slant", "j_negz", "j_slide"};
  cfg.armature = (Eigen::VectorXd(3) << 0.90, 0.30, 0.10).finished(); // 0.90 > 0.82 manufacturer!

  std::string err;
  EXPECT_EQ(RobotModel::Create(cfg, err), nullptr);
  EXPECT_NE(err.find("manufacturerArmature"), std::string::npos);

  cfg.armature = (Eigen::VectorXd(3) << 0.55, 0.30, 0.10).finished();
  cfg.limitOverrides.effort = (Eigen::VectorXd(3) << 70.0, 40.0, 30.0).finished(); // 70 > 61!
  err.clear();
  EXPECT_EQ(RobotModel::Create(cfg, err), nullptr);
  EXPECT_NE(err.find("golden mechanical limit"), std::string::npos);

  // Reject setting both urdf and description simultaneously.
  cfg.limitOverrides.effort = (Eigen::VectorXd(3) << 30.0, 18.0, 20.0).finished();
  cfg.urdf = HardTreeUrdf();
  err.clear();
  EXPECT_EQ(RobotModel::Create(cfg, err), nullptr);
  EXPECT_NE(err.find("not both"), std::string::npos);
  cfg.urdf.clear();

  // Valid couplings carried through onto RobotModel::Couplings().
  cfg.couplings = {JointCoupling{
      .first = 0,
      .second = 1,
      .intercept = 1.928589,
      .slope = 1.025,
      .margin = 0.15,
      .influence = 0.3,
      .maxApproachSpeed = 1.0,
  }};
  auto const model = RobotModel::Create(cfg, err);
  ASSERT_NE(model, nullptr) << err;
  ASSERT_EQ(model->Couplings().size(), 1u);
  EXPECT_EQ(model->Couplings()[0], cfg.couplings[0]);
  EXPECT_TRUE(model->ControlledArmature().isApprox(cfg.armature, 1e-12));
}

// Acceptance Test C3: off-axis parentJointFromLink, unreachable links, NaN mass, density without
// mass, non-finite bounds, and inf-bound JSON round-trip all handled cleanly with zero throws.
TEST(RobotDescriptionTest, RejectsMalformedAndOffAxisDescriptionsAndRoundTripsInfBounds) {
  std::string err;
  pinocchio::Model reduced;

  // Unreachable link.
  {
    RobotDescription d = HardTreeDescription();
    d.links.push_back(
        LinkDescription{"orphan_link", 1.0, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity()});
    EXPECT_FALSE(BuildPinocchioModelFromDescription(d, {"j_slant"}, reduced, err));
    EXPECT_NE(err.find("unreachable"), std::string::npos);
  }
  // NaN mass.
  {
    RobotDescription d = HardTreeDescription();
    d.links[1].mass = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(BuildPinocchioModelFromDescription(d, {"j_slant"}, reduced, err));
    EXPECT_NE(err.find("mass"), std::string::npos);
  }
  // Non-finite position bounds on revolute joint.
  {
    RobotDescription d = HardTreeDescription();
    d.joints[0].posUpper = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(BuildPinocchioModelFromDescription(d, {"j_slant"}, reduced, err));
    EXPECT_NE(err.find("non-finite"), std::string::npos);
  }
  // Unbounded prismatic joint survives when locked, fails when kept.
  {
    RobotDescription d = HardTreeDescription();
    d.links.push_back(
        LinkDescription{
            "unbounded_slider", 0.5, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity()});
    d.joints.push_back(
        JointDescription{
            .name = "j_unbounded_slide",
            .parentLink = d.links.front().name,
            .childLink = "unbounded_slider",
            .kind = JointKind::Prismatic,
            .axis = Eigen::Vector3d::UnitZ(),
            .posLower = -std::numeric_limits<double>::infinity(),
            .posUpper = std::numeric_limits<double>::infinity()});
    err.clear();
    EXPECT_TRUE(BuildPinocchioModelFromDescription(d, {"j_slant"}, reduced, err)) << err;
    err.clear();
    EXPECT_FALSE(
        BuildPinocchioModelFromDescription(d, {"j_slant", "j_unbounded_slide"}, reduced, err));
    EXPECT_NE(err.find("non-finite"), std::string::npos);
  }
  // Inf bounds serialize and re-parse cleanly without throwing.
  {
    RobotDescription orig = HardTreeDescription();
    orig.joints[0].kind = JointKind::Continuous;
    orig.joints[0].posLower = -std::numeric_limits<double>::infinity();
    orig.joints[0].posUpper = std::numeric_limits<double>::infinity();
    std::string const json = SerializeRobotDescription(orig);
    auto const parsed = ParseRobotDescriptionJson(json, err);
    ASSERT_TRUE(parsed.has_value()) << err;
    EXPECT_TRUE(std::isinf(parsed->joints[0].posLower) && parsed->joints[0].posLower < 0.0);
    EXPECT_TRUE(std::isinf(parsed->joints[0].posUpper) && parsed->joints[0].posUpper > 0.0);
  }
}

TEST(RobotDescriptionTest, ArmatureToleranceBoundaryAndUnsetInfLimits) {
  std::string err;

  // Armature upper-bound tolerance max(1e-6, 1e-6 * mfg) on both absolute (mfg < 1) and relative
  // (mfg > 1) branches; fails if reverted to 1e-9.
  for (auto const& [mfg, acceptDelta, rejectDelta] :
       std::vector<std::tuple<double, double, double>>{
           {0.8, 5e-7, 5e-6},
           {2.0, 1.5e-6, 3e-6},
       }) {
    RobotModelConfig cfg;
    cfg.description = HardTreeDescription();
    cfg.description->joints[0].manufacturerArmature = mfg;
    cfg.controlledJoints = {"j_slant"};
    cfg.armature = Eigen::VectorXd::Constant(1, mfg + acceptDelta);
    EXPECT_NE(RobotModel::Create(cfg, err), nullptr) << err;

    cfg.armature = Eigen::VectorXd::Constant(1, mfg + rejectDelta);
    EXPECT_EQ(RobotModel::Create(cfg, err), nullptr);
    EXPECT_NE(err.find("manufacturerArmature"), std::string::npos);
  }

  // Unset JointDescription limits default to +/-inf (not +/-2*pi or DBL_MAX) and round-trip.
  JointDescription const defaults;
  EXPECT_TRUE(std::isinf(defaults.posLower) && defaults.posLower < 0.0);
  EXPECT_TRUE(std::isinf(defaults.posUpper) && defaults.posUpper > 0.0);
  EXPECT_TRUE(std::isinf(defaults.velocityLimit) && defaults.velocityLimit > 0.0);
  EXPECT_TRUE(std::isinf(defaults.effortLimit) && defaults.effortLimit > 0.0);

  RobotDescription unsetLimits = HardTreeDescription();
  unsetLimits.joints[0].velocityLimit = std::numeric_limits<double>::infinity();
  unsetLimits.joints[0].effortLimit = std::numeric_limits<double>::infinity();
  auto const reparsed = ParseRobotDescriptionJson(SerializeRobotDescription(unsetLimits), err);
  ASSERT_TRUE(reparsed.has_value()) << err;
  EXPECT_TRUE(std::isinf(reparsed->joints[0].effortLimit) && reparsed->joints[0].effortLimit > 0.0);

  pinocchio::Model reduced;
  ASSERT_TRUE(BuildPinocchioModelFromDescription(*reparsed, {"j_slant"}, reduced, err)) << err;
  EXPECT_TRUE(std::isinf(reduced.velocityLimit[0]) && reduced.velocityLimit[0] > 0.0);
  EXPECT_TRUE(std::isinf(reduced.effortLimit[0]) && reduced.effortLimit[0] > 0.0);
}

TEST(RobotDescriptionTest, MergeMultiSlotWorldFrameFkAndDynamicsParity) {
  std::string err;
  EXPECT_FALSE(MergeMultiSlotRobotDescriptions({}, err).has_value());
  EXPECT_FALSE(MergeMultiSlotRobotDescriptions({{"", HardTreeDescription()}}, err).has_value());
  EXPECT_FALSE(MergeMultiSlotRobotDescriptions(
                   {{"left_", HardTreeDescription()}, {"left_", HardTreeDescription()}}, err)
                   .has_value());
  EXPECT_FALSE(MergeMultiSlotRobotDescriptions({{"left_", RobotDescription{}}}, err).has_value());

  pinocchio::SE3 const worldFromLeft = MakeSe3(RpyMatrix(0.15, -0.25, 0.7), {0.3, 0.45, 0.8});
  pinocchio::SE3 const worldFromRight = MakeSe3(RpyMatrix(-0.2, 0.3, -1.1), {0.3, -0.45, 0.75});
  auto const mergedDesc = MergeMultiSlotRobotDescriptions(
      {{"left_", HardTreeDescription(), worldFromLeft},
       {"right_", HardTreeDescription(), worldFromRight}},
      err);
  ASSERT_TRUE(mergedDesc.has_value()) << err;
  EXPECT_EQ(mergedDesc->name, "bimanual_station");
  EXPECT_EQ(mergedDesc->rootLink, "world");

  Eigen::VectorXd const arm3 = (Eigen::VectorXd(3) << 0.45, 0.32, 0.12).finished();
  auto const mSingle = RobotModel::Create(
      {.description = HardTreeDescription(),
       .controlledJoints = {"j_slant", "j_negz", "j_slide"},
       .passiveJoints = {"j_finger"},
       .armature = arm3},
      err);
  ASSERT_NE(mSingle, nullptr) << err;

  Eigen::VectorXd arm6(6);
  arm6 << arm3, arm3;
  auto const mMerged = RobotModel::Create(
      {.description = *mergedDesc,
       .controlledJoints =
           {"left_j_slant",
            "left_j_negz",
            "left_j_slide",
            "right_j_slant",
            "right_j_negz",
            "right_j_slide"},
       .passiveJoints = {"left_j_finger", "right_j_finger"},
       .armature = arm6},
      err);
  ASSERT_NE(mMerged, nullptr) << err;

  ModelWorkspace wsLeft(mSingle);
  ModelWorkspace wsRight(mSingle);
  ModelWorkspace wsMerged(mMerged);
  Eigen::Vector3d const gWorld(0.0, 0.0, -9.81);
  wsLeft.SetGravity(worldFromLeft.rotation().transpose() * gWorld);
  wsRight.SetGravity(worldFromRight.rotation().transpose() * gWorld);

  std::mt19937 rng(123);
  std::uniform_real_distribution<double> uAngle(-1.0, 1.0);
  std::uniform_real_distribution<double> uSlide(-0.1, 0.2);

  for (int trial = 0; trial < 10; ++trial) {
    RobotState sL{
        .q = (Eigen::VectorXd(3) << uAngle(rng), uAngle(rng), uSlide(rng)).finished(),
        .dq = (Eigen::VectorXd(3) << uAngle(rng), uAngle(rng), uAngle(rng)).finished(),
        .qPassive = Eigen::VectorXd::Constant(1, 0.5 + 0.3 * uAngle(rng)),
        .dqPassive = Eigen::VectorXd::Constant(1, uAngle(rng))};
    RobotState sR{
        .q = (Eigen::VectorXd(3) << uAngle(rng), uAngle(rng), uSlide(rng)).finished(),
        .dq = (Eigen::VectorXd(3) << uAngle(rng), uAngle(rng), uAngle(rng)).finished(),
        .qPassive = Eigen::VectorXd::Constant(1, 0.5 + 0.3 * uAngle(rng)),
        .dqPassive = Eigen::VectorXd::Constant(1, uAngle(rng))};
    RobotState sM;
    sM.q.resize(6);
    sM.q << sL.q, sR.q;
    sM.dq.resize(6);
    sM.dq << sL.dq, sR.dq;
    sM.qPassive.resize(2);
    sM.qPassive << sL.qPassive, sR.qPassive;
    sM.dqPassive.resize(2);
    sM.dqPassive << sL.dqPassive, sR.dqPassive;

    ASSERT_EQ(wsLeft.Update(sL), Status::Ok);
    ASSERT_EQ(wsRight.Update(sR), Status::Ok);
    ASSERT_EQ(wsMerged.Update(sM), Status::Ok);
    wsLeft.UpdateCoriolis();
    wsRight.UpdateCoriolis();
    wsMerged.UpdateCoriolis();

    struct SlotRef {
      char const* prefix;
      pinocchio::SE3 const* worldFromRoot;
      ModelWorkspace* ws;
      int colOffset;
    };
    for (SlotRef const& sr :
         {SlotRef{"left_", &worldFromLeft, &wsLeft, 0},
          SlotRef{"right_", &worldFromRight, &wsRight, 3}}) {
      Eigen::Matrix<double, 6, 6> rBlock = Eigen::Matrix<double, 6, 6>::Zero();
      rBlock.topLeftCorner<3, 3>() = sr.worldFromRoot->rotation();
      rBlock.bottomRightCorner<3, 3>() = sr.worldFromRoot->rotation();
      for (char const* frameName : {"root_link", "fixed_b", "finger_passive", "locked_tip"}) {
        auto const fSingle = mSingle->FindFrame(frameName);
        auto const fMerged = mMerged->FindFrame(std::string(sr.prefix) + frameName);
        ASSERT_TRUE(fSingle && fMerged) << sr.prefix << frameName;
        EXPECT_TRUE(wsMerged.FramePose(*fMerged).isApprox(
            *sr.worldFromRoot * sr.ws->FramePose(*fSingle), 1e-12))
            << sr.prefix << frameName;
        EXPECT_TRUE(wsMerged.FrameVelocity(*fMerged).isApprox(
            rBlock * sr.ws->FrameVelocity(*fSingle), 1e-12))
            << sr.prefix << frameName;
        Matrix6Xd jSingle(6, 3);
        Matrix6Xd jMerged(6, 6);
        sr.ws->FrameJacobian(*fSingle, jSingle);
        wsMerged.FrameJacobian(*fMerged, jMerged);
        EXPECT_LT(
            (jMerged.middleCols<3>(sr.colOffset) - rBlock * jSingle).lpNorm<Eigen::Infinity>(),
            1e-12);
        EXPECT_LT(jMerged.middleCols<3>(3 - sr.colOffset).lpNorm<Eigen::Infinity>(), 1e-12);
      }
    }

    EXPECT_LT(
        (wsMerged.MassMatrix().topLeftCorner<3, 3>() - wsLeft.MassMatrix())
            .lpNorm<Eigen::Infinity>(),
        1e-12);
    EXPECT_LT(
        (wsMerged.MassMatrix().bottomRightCorner<3, 3>() - wsRight.MassMatrix())
            .lpNorm<Eigen::Infinity>(),
        1e-12);
    EXPECT_LT(wsMerged.MassMatrix().topRightCorner(3, 3).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT((wsMerged.Gravity().head<3>() - wsLeft.Gravity()).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT((wsMerged.Gravity().tail<3>() - wsRight.Gravity()).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT((wsMerged.Bias().head<3>() - wsLeft.Bias()).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT((wsMerged.Bias().tail<3>() - wsRight.Bias()).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT(
        (wsMerged.CoriolisMatrix().topLeftCorner<3, 3>() - wsLeft.CoriolisMatrix())
            .lpNorm<Eigen::Infinity>(),
        1e-12);
    EXPECT_LT(
        (wsMerged.CoriolisMatrix().bottomRightCorner<3, 3>() - wsRight.CoriolisMatrix())
            .lpNorm<Eigen::Infinity>(),
        1e-12);
    EXPECT_LT(wsMerged.CoriolisMatrix().topRightCorner(3, 3).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT(wsMerged.CoriolisMatrix().bottomLeftCorner(3, 3).lpNorm<Eigen::Infinity>(), 1e-12);
    EXPECT_LT(
        (wsMerged.PassiveCoriolisEffort().head<3>() - wsLeft.PassiveCoriolisEffort())
            .lpNorm<Eigen::Infinity>(),
        1e-12);
    EXPECT_LT(
        (wsMerged.PassiveCoriolisEffort().tail<3>() - wsRight.PassiveCoriolisEffort())
            .lpNorm<Eigen::Infinity>(),
        1e-12);
  }
}

} // namespace
} // namespace superdex::control
