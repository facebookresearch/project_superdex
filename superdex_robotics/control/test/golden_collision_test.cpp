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

#include <superdex/control/diff_ik.h>
#include <superdex/control/golden_collision.h>
#include <superdex/control/joint_qp.h>
#include <superdex/control/robot_model.h>

#include <gtest/gtest.h>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::control {
namespace {

pinocchio::SE3 Se3(Eigen::Matrix3d const& r, Eigen::Vector3d const& t) {
  return {r, t};
}

JointDescription MakeRev(
    std::string name,
    std::string parent,
    std::string child,
    Eigen::Vector3d const& off,
    int axIdx = 2) {
  JointDescription j;
  j.name = std::move(name);
  j.parentLink = std::move(parent);
  j.childLink = std::move(child);
  j.kind = JointKind::Revolute;
  j.parentFromJoint = Se3(Eigen::Matrix3d::Identity(), off);
  j.axis = Eigen::Vector3d::Unit(axIdx);
  j.posLower = -2.5;
  j.posUpper = 2.5;
  j.velocityLimit = 2.0;
  j.effortLimit = 50.0;
  return j;
}

GoldenCollisionPrimitive
Sph(std::string name, std::string link, std::string group, Eigen::Vector3d const& c, double r) {
  return {std::move(name), std::move(link), std::move(group), "sphere", c, c, r};
}

RobotDescription MakeArmHandRobot() {
  RobotDescription d{.name = "arm_hand", .rootLink = "Base_R"};
  constexpr char const* kLinks[] = {
      "Base_R",
      "stand_bracket",
      "Link1_R",
      "Link2_R",
      "Link5_R",
      "wrist_mount_R",
      "wuji_palm",
      "wuji_index_tip"};
  for (char const* n : kLinks) {
    d.links.push_back({n, 1.0, {0, 0, 0.05}, Eigen::Matrix3d::Identity() * 0.01});
  }
  auto const id = Eigen::Matrix3d::Identity();
  d.joints = {
      {.name = "j_bracket", .parentLink = "Base_R", .childLink = "stand_bracket"},
      MakeRev("j1", "Base_R", "Link1_R", {0, 0, 0.25}, 2),
      MakeRev("j2", "Link1_R", "Link2_R", {0, 0, 0.30}, 1),
      MakeRev("j5", "Link2_R", "Link5_R", {0, 0, 0.30}, 2),
      {.name = "j_mount",
       .parentLink = "Link5_R",
       .childLink = "wrist_mount_R",
       .kind = JointKind::Fixed,
       .parentFromJoint = Se3(id, {0, 0, 0.15})},
      {.name = "j_palm",
       .parentLink = "wrist_mount_R",
       .childLink = "wuji_palm",
       .kind = JointKind::Fixed,
       .parentFromJoint = Se3(id, {0, 0, 0.05})},
      MakeRev("wuji_index_j", "wuji_palm", "wuji_index_tip", {0, 0.03, 0.08}, 0)};
  return d;
}

bool HasPair(CollisionGeometry const& g, std::string_view a, std::string_view b) {
  return std::ranges::any_of(g.pairs, [&](CollisionPair const& p) {
    return (p.first == a && p.second == b) || (p.first == b && p.second == a);
  });
}

CollisionBody const* FindBody(CollisionGeometry const& g, std::string_view name) {
  auto const it = std::ranges::find(g.bodies, name, &CollisionBody::name);
  return it == g.bodies.end() ? nullptr : &(*it);
}

TEST(GoldenCollisionTest, JsonParsingOpaqueRecipeProvenanceAndStrictRejections) {
  std::string err;
  std::string const goldenJson = R"json({
    "schemaVersion": "golden_collision/1", "goldenBot": "//bots/tianji_m6_right.superdex_bot",
    "recipe": {"method": "min_volume_capsules", "selfExclusions": [["Base_R", "Link1_R"]],
               "exclusionReasons": {"Base_R|Link1_R": "adjacent revolute joint"}},
    "provenance": {"generatorVersion": "fit/1.0", "goldenBot": "//bots/tianji_m6_right.superdex_bot",
      "sourceMeshHash": {"Link1_R": "xxh3_64:41e8b20c7f91aa03"},
      "linkTransforms": {"Link1_R": {"shapeTranslation": [0.01, -0.02, 0.03]},
                         "wrist_mount_R": {"renderModelRotation": [0, 0, 0.7071067811865475, 0.7071067811865476]}}},
    "bodies": [
      {"name": "Link1_R_c0", "link": "Link1_R", "group": "arm", "shape": "capsule",
       "p0": [0, 0, 0.015], "p1": [0, 0, 0.165], "radius": 0.068},
      {"name": "wrist_mount_R_s0", "link": "wrist_mount_R", "group": "mount", "shape": "sphere",
       "center": [0, 0, 0.024], "radius": 0.048}
    ]
  })json";

  auto const parsed = ParseGoldenCollisionJson(goldenJson, err);
  ASSERT_TRUE(parsed.has_value()) << err;
  EXPECT_EQ(parsed->bodies.size(), 2u);
  EXPECT_EQ(parsed->selfExclusions.size(), 1u);
  EXPECT_TRUE(parsed->provenance.goldenBotHash.empty());
  EXPECT_TRUE(parsed->provenance.linkTransforms.at("Link1_R").shapeTranslation.isApprox(
      Eigen::Vector3d(0.01, -0.02, 0.03), 1e-12));

  auto const scene = ParseSceneCollisionJson(
      R"([{"name":"table","shape":"box","pose":{"translation":[0,0,0.7],"rotation":[0,0,0,1]},"halfExtents":[0.5,0.5,0.03]},
          {"name":"dome","shape":"sphere","center":[0.2,-0.1,1.4],"radius":0.09}])",
      err);
  ASSERT_TRUE(scene.has_value()) << err;
  EXPECT_EQ(scene->bodies.size(), 2u);

  auto const policy = ParseCollisionPolicyJson(
      R"({"collisionPolicy":{"include":["self","scene"],"includeFingers":false,"excludeGroupPairs":[["arm:Link1_*","stand"]]},
          "dynamicObstacles":[{"name":"bin","shape":"box","halfExtents":[0.1,0.1,0.1]}]})",
      err);
  ASSERT_TRUE(policy.has_value()) << err;
  EXPECT_EQ(policy->includeFingers, "false");
  EXPECT_EQ(policy->dynamicObstacles.size(), 1u);

  auto bad = [&](auto fn, std::string const& s, char const* sub) {
    EXPECT_FALSE(fn(s, err).has_value()) << s;
    EXPECT_NE(err.find(sub), std::string::npos) << err;
  };
  std::string const v1 = R"({"schemaVersion":"golden_collision/1",)";
  EXPECT_TRUE(
      ParseGoldenCollisionJson(
          v1 +
              R"("recipe":{"selfExclusions":[["A","B"]]},"selfExclusions":[["B","A"]],"bodies":[]})",
          err)
          .has_value())
      << err;
  bad(ParseGoldenCollisionJson,
      v1 + R"("recipe":{"selfExclusions":[["A","B"]]},"selfExclusions":[["A","C"]],"bodies":[]})",
      "conflicting selfExclusions");
  bad(ParseGoldenCollisionJson, v1 + R"("bogus":1,"bodies":[]})", "unknown key");
  bad(ParseGoldenCollisionJson, v1 + R"("selfExclusionMode":"bad","bodies":[]})", "Mode");
  bad(ParseGoldenCollisionJson,
      v1 + R"("bodies":[{"name":"b","link":"l","group":"arm","shape":"box","radius":0.1}]})",
      "sphere");
  bad(ParseGoldenCollisionJson,
      v1 +
          R"("bodies":[{"name":"b","link":"l","group":"arm","shape":"sphere","center":[0,0,0],"radius":0}]})",
      "positive");
  bad(ParseSceneCollisionJson,
      R"([{"name":"t","shape":"box","pose":{"rotation":[1,1,1,1]},"halfExtents":[1,1,1]}])",
      "unit quaternion");
  bad(ParseSceneCollisionJson,
      R"([{"name":"t","shape":"box","pose":{},"halfExtents":[1,-1,1]}])",
      "positive");
  bad(ParseCollisionPolicyJson, R"({"include":["self"],"unknownKey":true})", "unknown key");
  bad(ParseCollisionPolicyJson,
      R"({"include":["self"],"excludeGroupPairs":[["arm:","scene"]]})",
      "trailing");
}

TEST(GoldenCollisionTest, RigidGroupSkipStaticWorldSkipAndSelfExclusionModeAllMerge) {
  GoldenCollisionSet arm;
  arm.provenance.sourceMeshHash = {{"Link1_R", "xxh3_64:aaaa"}};
  arm.provenance.linkTransforms["Link5_R"].shapeTranslation = {0.01, 0.0, 0.0};
  arm.bodies = {
      Sph("Base_R_s0", "Base_R", "fixed", {0, 0, 0}, 0.08),
      Sph("bracket_s0", "stand_bracket", "mount", {0, 0, 0.05}, 0.04),
      Sph("Link1_R_s0", "Link1_R", "arm", {0, 0, 0.1}, 0.06),
      Sph("Link5_R_c0", "Link5_R", "arm", {0, 0, 0.1}, 0.05),
      Sph("wrist_mount_R_s0", "wrist_mount_R", "mount", {0, 0, 0.02}, 0.045)};
  arm.selfExclusions = {{"Base_R", "Link1_R"}};

  GoldenCollisionSet hand;
  hand.selfExclusionMode = "all";
  hand.provenance.sourceMeshHash = {{"palm", "xxh3_64:cccc"}, {"index_tip", "xxh3_64:dddd"}};
  hand.provenance.linkTransforms["palm"].renderModelScale = {1.0, 1.0, 1.02};
  hand.bodies = {
      Sph("palm_s0", "palm", "palm", {0, 0, 0.03}, 0.04),
      Sph("index_tip_c0", "index_tip", "finger", {0, 0, 0.02}, 0.01)};

  std::string err;
  GoldenCollisionSet const combo = MergeComboGoldenCollisions(arm, hand, "wuji_", err);
  ASSERT_TRUE(err.empty()) << err;
  EXPECT_EQ(combo.selfExclusionMode, "pairs");
  ASSERT_EQ(combo.selfExcludedGroups.size(), 1u);
  EXPECT_EQ(combo.provenance.sourceMeshHash.at("wuji_palm"), "xxh3_64:cccc");
  EXPECT_TRUE(combo.provenance.linkTransforms.at("wuji_palm")
                  .renderModelScale.isApprox(Eigen::Vector3d(1.0, 1.0, 1.02), 1e-12));

  SceneCollisionSet scene;
  scene.bodies = {{.name = "table", .shape = "box", .halfExtents = {0.5, 0.5, 0.05}}};
  CollisionPolicy policy{.include = {"self", "scene"}, .includeFingers = "true"};

  // Fixed chain Link5_R -> wrist_mount_R -> wuji_palm: rigid pairs & static-vs-world skipped.
  auto const fixedGeom = ComposeCollisionGeometry(
      MakeArmHandRobot(), combo, scene, pinocchio::SE3::Identity(), policy, true, true, err);
  ASSERT_TRUE(fixedGeom.has_value()) << err;
  EXPECT_FALSE(HasPair(*fixedGeom, "Link5_R_c0", "wuji_palm_s0"));
  EXPECT_FALSE(HasPair(*fixedGeom, "Link5_R_c0", "wrist_mount_R_s0"));
  EXPECT_FALSE(HasPair(*fixedGeom, "wrist_mount_R_s0", "wuji_palm_s0"));
  EXPECT_FALSE(HasPair(*fixedGeom, "Base_R_s0", "bracket_s0"));
  EXPECT_FALSE(HasPair(*fixedGeom, "Base_R_s0", "table"));
  EXPECT_FALSE(HasPair(*fixedGeom, "bracket_s0", "table"));
  EXPECT_FALSE(HasPair(*fixedGeom, "wuji_palm_s0", "wuji_index_tip_c0"));
  EXPECT_TRUE(HasPair(*fixedGeom, "Link1_R_s0", "wuji_palm_s0"));
  EXPECT_TRUE(HasPair(*fixedGeom, "Link1_R_s0", "wuji_index_tip_c0"));
  EXPECT_TRUE(HasPair(*fixedGeom, "Link5_R_c0", "wuji_index_tip_c0"));
  EXPECT_TRUE(HasPair(*fixedGeom, "wuji_palm_s0", "table"));

  // Movable joint between Link5_R and wrist_mount_R activates Link5_R x wuji_palm.
  RobotDescription movable = MakeArmHandRobot();
  movable.joints[4] = MakeRev("j_mount", "Link5_R", "wrist_mount_R", {0, 0, 0.15});
  auto const movableGeom = ComposeCollisionGeometry(
      movable, combo, scene, pinocchio::SE3::Identity(), policy, true, true, err);
  ASSERT_TRUE(movableGeom.has_value()) << err;
  EXPECT_TRUE(HasPair(*movableGeom, "Link5_R_c0", "wuji_palm_s0"));
  EXPECT_FALSE(HasPair(*movableGeom, "wrist_mount_R_s0", "wuji_palm_s0"));

  // Single-bot selfExclusionMode=="all" skips all robot-robot pairs while keeping scene pairs.
  arm.selfExclusionMode = "all";
  auto const allExcl = ComposeCollisionGeometry(
      MakeArmHandRobot(), arm, scene, pinocchio::SE3::Identity(), policy, true, true, err);
  ASSERT_TRUE(allExcl.has_value()) << err;
  EXPECT_FALSE(HasPair(*allExcl, "Link1_R_s0", "Link5_R_c0"));
  EXPECT_TRUE(HasPair(*allExcl, "Link5_R_c0", "table"));
}

TEST(GoldenCollisionTest, SceneProjectionMatchesHandComputed90DegXRotation) {
  GoldenCollisionSet bot;
  bot.bodies = {Sph("Link5_R_s0", "Link5_R", "arm", {0, 0, 0}, 0.05)};
  // worldFromRoot: +90 deg about X, translation (1, 2, 3) -> inv maps (x,y,z) to (x-1, z-3, 2-y).
  constexpr double kHalfPi = 1.57079632679489661923;
  auto const rx90 = Eigen::AngleAxisd(kHalfPi, Eigen::Vector3d::UnitX()).toRotationMatrix();
  auto const rz90 = Eigen::AngleAxisd(kHalfPi, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  SceneCollisionSet scene;
  scene.bodies = {
      {"table_top", "scene", "box", Se3(rz90, {1.5, 2, 4}), {0.6, 0.9, 0.035}},
      {"mast", "stand", "capsule", pinocchio::SE3::Identity(), {}, {1, 3, 3}, {1, 3, 5}, 0.065},
      {"dome", "scene", "sphere", pinocchio::SE3::Identity(), {}, {2, 1, 3.5}, {}, 0.09}};

  std::string err;
  CollisionPolicy const scPol{.include = {"scene"}};
  auto const geom = ComposeCollisionGeometry(
      MakeArmHandRobot(), bot, scene, Se3(rx90, {1, 2, 3}), scPol, false, true, err);
  ASSERT_TRUE(geom.has_value()) << err;
  Eigen::Matrix3d expectedRot;
  expectedRot << 0, -1, 0, 0, 0, 1, -1, 0, 0;
  auto const* t = FindBody(*geom, "table_top");
  auto const* m = FindBody(*geom, "mast");
  auto const* d = FindBody(*geom, "dome");
  ASSERT_TRUE(t && m && d);
  EXPECT_LT((t->start - Eigen::Vector3d(0.5, 1.0, 0.0)).norm(), 1e-12);
  EXPECT_LT((t->rotation.toRotationMatrix() - expectedRot).norm(), 1e-12);
  EXPECT_LT((m->start - Eigen::Vector3d(0.0, 0.0, -1.0)).norm(), 1e-12);
  EXPECT_LT((m->end - Eigen::Vector3d(0.0, 2.0, -1.0)).norm(), 1e-12);
  EXPECT_LT((d->start - Eigen::Vector3d(1.0, 0.5, 1.0)).norm(), 1e-12);
}

TEST(GoldenCollisionTest, IncludeFingersGlobsCrossArmRefusalAndActiveJointQpChain) {
  RobotDescription const robot = MakeArmHandRobot();
  GoldenCollisionSet bot;
  bot.bodies = {
      Sph("Link1_R_s0", "Link1_R", "arm", {0, 0, 0}, 0.05),
      Sph("Link2_R_s0", "Link2_R", "arm", {0, 0, 0}, 0.05),
      Sph("Link5_R_s0", "Link5_R", "arm", {0, 0, 0}, 0.05),
      Sph("wuji_index_s0", "wuji_index_tip", "finger", {0, 0, 0}, 0.01)};
  SceneCollisionSet scene;
  scene.bodies = {
      {.name = "stand_col", .group = "stand", .shape = "box", .halfExtents = {0.1, 0.1, 0.5}}};
  CollisionPolicy policy{
      .include = {"self", "scene"},
      .includeFingers = "auto",
      .excludeGroupPairs = {{"arm:Link1_*,Link2_*", "stand"}}};

  std::string err;
  auto run = [&](RobotDescription const& r,
                 GoldenCollisionSet const& b,
                 CollisionPolicy const& p,
                 bool handDofs,
                 std::vector<std::string> const& active = {}) {
    return ComposeCollisionGeometry(
        r, b, scene, pinocchio::SE3::Identity(), p, handDofs, true, err, active);
  };

  auto const noHand = run(robot, bot, policy, false);
  ASSERT_TRUE(noHand.has_value()) << err;
  EXPECT_EQ(FindBody(*noHand, "wuji_index_s0"), nullptr);
  EXPECT_FALSE(HasPair(*noHand, "Link1_R_s0", "stand_col"));
  EXPECT_FALSE(HasPair(*noHand, "Link2_R_s0", "stand_col"));
  EXPECT_TRUE(HasPair(*noHand, "Link5_R_s0", "stand_col"));
  auto const withHand = run(robot, bot, policy, true);
  ASSERT_TRUE(withHand.has_value()) << err;
  EXPECT_TRUE(HasPair(*withHand, "Link1_R_s0", "wuji_index_s0"));

  EXPECT_FALSE(run(robot, bot, {.include = {"self", "cross_arm"}}, false).has_value());
  EXPECT_NE(err.find("cross_arm"), std::string::npos);
  GoldenCollisionSet boxBot = bot;
  boxBot.bodies[0].shape = "box";
  EXPECT_FALSE(run(robot, boxBot, policy, false).has_value());
  EXPECT_NE(err.find("box"), std::string::npos);
  CollisionPolicy emptyPol{.include = {"self"}, .excludeGroupPairs = {{"arm", "arm"}}};
  EXPECT_FALSE(run(robot, bot, emptyPol, false).has_value());
  EXPECT_NE(err.find("zero"), std::string::npos);

  // JointQp active-chain check ignores passive continuous hand joint when activeJointNames is set.
  RobotDescription passiveCont = robot;
  passiveCont.joints.back().kind = JointKind::Continuous;
  EXPECT_FALSE(run(passiveCont, bot, policy, false).has_value());
  EXPECT_NE(err.find("continuous"), std::string::npos);
  EXPECT_TRUE(run(passiveCont, bot, policy, false, {"j1", "j2", "j5"}).has_value()) << err;
  EXPECT_FALSE(run(passiveCont, bot, policy, false, {"bogus"}).has_value());
  EXPECT_NE(err.find("unknown joint"), std::string::npos);

  RobotDescription prism = robot;
  prism.joints[1].kind = JointKind::Prismatic;
  prism.joints[1].posUpper = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(run(prism, bot, policy, false, {"j1"}).has_value());
  EXPECT_NE(err.find("prismatic"), std::string::npos);
  prism.joints[1].posLower = -0.2;
  prism.joints[1].posUpper = 0.2;
  EXPECT_TRUE(run(prism, bot, policy, false, {"j1"}).has_value()) << err;
}

TEST(GoldenCollisionTest, LoweredGeometryRunsInDiffIkAndJointQpWithAnalyticDistances) {
  RobotDescription const robot = MakeArmHandRobot();
  GoldenCollisionSet bot;
  bot.bodies = {
      Sph("Base_R_s0", "Base_R", "fixed", {0, 0, 0}, 0.07),
      Sph("Link2_R_s0", "Link2_R", "arm", {0, 0, 0}, 0.05),
      Sph("Link5_R_s0", "Link5_R", "arm", {0, 0, 0.05}, 0.04)};
  bot.selfExclusions = {{"Base_R", "Link2_R"}};
  SceneCollisionSet scene;
  scene.bodies = {
      {.name = "table_top",
       .shape = "box",
       .pose = Se3(Eigen::Matrix3d::Identity(), {0, 0, -0.25}),
       .halfExtents = {0.5, 0.5, 0.05}}};
  CollisionPolicy policy{
      .include = {"self", "scene"},
      .dynamicObstacles = {{.name = "dyn_bin", .shape = "box", .halfExtents = {0.1, 0.1, 0.1}}}};

  std::string err;
  auto const lowered = ComposeCollisionGeometry(
      robot, bot, scene, pinocchio::SE3::Identity(), policy, false, true, err, {"j1", "j2", "j5"});
  ASSERT_TRUE(lowered.has_value()) << err;
  auto const model =
      RobotModel::Create({.description = robot, .controlledJoints = {"j1", "j2", "j5"}}, err);
  ASSERT_NE(model, nullptr) << err;

  DiffIkConfig diffIkCfg{.tasks = {{.frame = "wrist_mount_R"}}, .solveRate = 200.0};
  diffIkCfg.collision = {
      .mode = DiffIkCollisionMode::Damper,
      .geometry = *lowered,
      .rowPerFramePair = policy.rowPerLinkPair,
      .cullByFrameSpheres = policy.cullByLinkSpheres};
  auto const diffIk = DiffIk::Create(model, diffIkCfg, err);
  ASSERT_NE(diffIk, nullptr) << err;

  auto const v3 = [](double x) { return Eigen::VectorXd::Constant(3, x); };
  JointQpConfig jqpCfg{
      .solveRate = 200.0,
      .maxVelocity = v3(1.5),
      .maxAcceleration = v3(5.0),
      .maxJerk = v3(30.0),
      .collision = diffIkCfg.collision,
      .collisionInfeasible = JointQpCollisionInfeasible::Brake};
  auto const jointQp = JointQp::Create(model, jqpCfg, err);
  ASSERT_NE(jointQp, nullptr) << err;

  // dyn_bin at (0.20, 0, 0.90) -> -X face at x=0.10, 0.06 m clear of Link5_R_s0 (r=0.04).
  auto const p = Se3(Eigen::Matrix3d::Identity(), {0.20, 0.0, 0.90});
  ASSERT_EQ(diffIk->SetCollisionBodyPose(*diffIk->FindCollisionBody("dyn_bin"), p), Status::Ok);
  ASSERT_EQ(jointQp->SetCollisionBodyPose(*jointQp->FindCollisionBody("dyn_bin"), p), Status::Ok);

  RobotState state{.time = 0.0, .q = Eigen::VectorXd::Zero(3), .dq = Eigen::VectorXd::Zero(3)};
  ASSERT_EQ(diffIk->Reset(state), Status::Ok);
  ASSERT_EQ(jointQp->Reset(state), Status::Ok);
  state.time = 0.005;
  JointReference ref;
  ASSERT_EQ(diffIk->Update(state, ref), Status::Ok);
  EXPECT_GE(diffIk->Diagnostics().collision.activePairs, 1);
  EXPECT_NEAR(diffIk->Diagnostics().collision.minDistance, 0.06, 1e-5);
  ASSERT_EQ(jointQp->Update(state, ref), Status::Ok);
  EXPECT_NEAR(jointQp->Diagnostics().collision.minDistance, 0.06, 1e-5);

  std::vector<double> dists;
  ASSERT_EQ(jointQp->CollisionDistances(state.q, dists), Status::Ok);
  auto const names = jointQp->CollisionPairNames();
  std::map<std::pair<std::string, std::string>, double> const expected = {
      {{"Base_R_s0", "Link5_R_s0"}, 0.79},
      {{"Link2_R_s0", "Link5_R_s0"}, 0.26},
      {{"Link2_R_s0", "dyn_bin"}, std::hypot(0.10, 0.25) - 0.05},
      {{"Link2_R_s0", "table_top"}, 0.70},
      {{"Link5_R_s0", "dyn_bin"}, 0.06},
      {{"Link5_R_s0", "table_top"}, 1.06}};
  ASSERT_EQ(names.size(), expected.size());
  for (size_t i = 0; i < names.size(); ++i) {
    ASSERT_TRUE(expected.contains(names[i])) << names[i].first << " vs " << names[i].second;
    EXPECT_NEAR(dists[i], expected.at(names[i]), 1e-5) << names[i].first;
  }
}

TEST(GoldenCollisionTest, MultiSlotCrossArmCompositionAndDiffIkClearance) {
  std::string err;
  auto const merged = MergeMultiSlotRobotDescriptions(
      {{"left_", MakeArmHandRobot(), Se3(Eigen::Matrix3d::Identity(), {0.0, 0.08, 0.0})},
       {"right_", MakeArmHandRobot(), Se3(Eigen::Matrix3d::Identity(), {0.0, -0.08, 0.0})}},
      err);
  ASSERT_TRUE(merged.has_value()) << err;

  GoldenCollisionSet arm;
  arm.bodies = {
      Sph("Base_R_s0", "Base_R", "fixed", {0, 0, 0}, 0.06),
      Sph("bracket_s0", "stand_bracket", "mount", {0, 0, 0.05}, 0.03),
      Sph("Link2_R_s0", "Link2_R", "arm", {0, 0, 0}, 0.05),
      Sph("Link5_R_s0", "Link5_R", "arm", {0, 0, 0}, 0.04),
      Sph("palm_s0", "wuji_palm", "palm", {0, 0, 0}, 0.03),
      Sph("index_s0", "wuji_index_tip", "finger", {0, 0, 0}, 0.01)};
  arm.selfExclusions = {{"Base_R", "Link2_R"}, {"wuji_palm", "wuji_index_tip"}};

  SceneCollisionSet scene;
  scene.bodies = {
      {.name = "table_top",
       .shape = "box",
       .pose = Se3(Eigen::Matrix3d::Identity(), {0, 0, -0.25}),
       .halfExtents = {0.5, 0.5, 0.05}},
      {.name = "stand_col",
       .group = "stand",
       .shape = "box",
       .pose = Se3(Eigen::Matrix3d::Identity(), {-0.4, 0, 0.4}),
       .halfExtents = {0.05, 0.05, 0.4}}};
  CollisionPolicy const policy{
      .include = {"self", "cross_arm", "scene"},
      .includeFingers = "auto",
      .excludeGroupPairs = {{"arm:Link2_*", "stand"}, {"fixed", "palm"}}};
  std::vector<SlotCollisionInput> const slots = {
      {.slotName = "left", .framePrefix = "left_", .collision = &arm, .hasPassiveFingers = true},
      {.slotName = "right",
       .framePrefix = "right_",
       .collision = &arm,
       .hasPassiveFingers = false}};
  std::vector<std::string> const activeJoints = {
      "left_j1", "left_j2", "left_j5", "right_j1", "right_j2", "right_j5"};

  auto const geom = ComposeCollisionGeometry(
      *merged, slots, &scene, policy, err, /*forJointQp=*/true, activeJoints);
  ASSERT_TRUE(geom.has_value()) << err;

  // Per-slot passive finger gating, cross-arm pairs, static-vs-static skip, and excludeGroupPairs.
  EXPECT_NE(FindBody(*geom, "left_index_s0"), nullptr);
  EXPECT_EQ(FindBody(*geom, "right_index_s0"), nullptr);
  EXPECT_TRUE(HasPair(*geom, "left_Link2_R_s0", "right_Link2_R_s0"));
  EXPECT_TRUE(HasPair(*geom, "left_Link5_R_s0", "right_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*geom, "left_Base_R_s0", "right_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*geom, "left_Link2_R_s0", "left_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*geom, "left_Link5_R_s0", "table_top"));
  EXPECT_TRUE(HasPair(*geom, "left_Link5_R_s0", "stand_col"));
  EXPECT_FALSE(HasPair(*geom, "left_Base_R_s0", "right_Base_R_s0"));
  EXPECT_FALSE(HasPair(*geom, "left_Base_R_s0", "right_bracket_s0"));
  EXPECT_FALSE(HasPair(*geom, "left_Base_R_s0", "table_top"));
  EXPECT_FALSE(HasPair(*geom, "left_Link5_R_s0", "left_palm_s0"));
  EXPECT_FALSE(HasPair(*geom, "left_Base_R_s0", "left_Link2_R_s0"));
  EXPECT_FALSE(HasPair(*geom, "left_Link2_R_s0", "stand_col"));
  EXPECT_FALSE(HasPair(*geom, "right_Link2_R_s0", "stand_col"));
  EXPECT_FALSE(HasPair(*geom, "left_Base_R_s0", "right_palm_s0"));

  auto const model = RobotModel::Create(
      {.description = *merged,
       .controlledJoints = activeJoints,
       .passiveJoints = {"left_wuji_index_j"}},
      err);
  ASSERT_NE(model, nullptr) << err;

  DiffIkConfig diffIkCfg{
      .tasks = {{.frame = "left_wrist_mount_R"}, {.frame = "right_wrist_mount_R"}},
      .solveRate = 200.0};
  diffIkCfg.collision = {
      .mode = DiffIkCollisionMode::Damper,
      .geometry = *geom,
      .rowPerFramePair = policy.rowPerLinkPair,
      .cullByFrameSpheres = policy.cullByLinkSpheres};
  auto const diffIk = DiffIk::Create(model, diffIkCfg, err);
  ASSERT_NE(diffIk, nullptr) << err;

  // Arms at y=+/-0.08 (0.16 m apart): Link2 spheres (r=0.05 each) have 0.06 m clearance.
  RobotState state{
      .time = 0.0,
      .q = Eigen::VectorXd::Zero(6),
      .dq = Eigen::VectorXd::Zero(6),
      .qPassive = Eigen::VectorXd::Zero(1),
      .dqPassive = Eigen::VectorXd::Zero(1)};
  ASSERT_EQ(diffIk->Reset(state), Status::Ok);
  state.time = 0.005;
  JointReference ref;
  ASSERT_EQ(diffIk->Update(state, ref), Status::Ok);
  EXPECT_GE(diffIk->Diagnostics().collision.activePairs, 2);
  EXPECT_NEAR(diffIk->Diagnostics().collision.minDistance, 0.06, 1e-5);

  auto const& rows = diffIk->CollisionRows();
  auto const activeEnd = rows.begin() + diffIk->Diagnostics().collision.activePairs;
  auto const closest = std::min_element(
      rows.begin(), activeEnd, [](DiffIkCollisionRow const& a, DiffIkCollisionRow const& b) {
        return a.distance.distance < b.distance.distance;
      });
  ASSERT_NE(closest, activeEnd);
  CollisionPair const& closestPair = geom->pairs.at(static_cast<size_t>(closest->pair));
  EXPECT_EQ(
      std::minmax(closestPair.first, closestPair.second),
      std::minmax(std::string("left_Link2_R_s0"), std::string("right_Link2_R_s0")));
}

TEST(GoldenCollisionTest, ActiveJointGroupsSkipPassiveOnlyAndUncommandedArmPairs) {
  RobotDescription const single = MakeArmHandRobot();
  GoldenCollisionSet arm;
  arm.bodies = {
      Sph("Base_R_s0", "Base_R", "fixed", {0, 0, 0}, 0.06),
      Sph("Link2_R_s0", "Link2_R", "arm", {0, 0, 0}, 0.05),
      Sph("Link5_R_s0", "Link5_R", "arm", {0, 0, 0}, 0.04),
      Sph("palm_s0", "wuji_palm", "palm", {0, 0, 0}, 0.03),
      Sph("index_s0", "wuji_index_tip", "finger", {0, 0, 0}, 0.01)};
  SceneCollisionSet scene;
  scene.bodies = {
      {.name = "table_top",
       .shape = "box",
       .pose = Se3(Eigen::Matrix3d::Identity(), {0, 0, -0.25}),
       .halfExtents = {0.5, 0.5, 0.05}}};

  std::string err;
  CollisionPolicy const singlePol{.include = {"self", "scene"}, .includeFingers = "true"};
  auto composeSingle = [&](std::vector<std::string> active = {}) {
    return ComposeCollisionGeometry(
        single, arm, scene, pinocchio::SE3::Identity(), singlePol, true, false, err, active);
  };
  auto const armOnly = composeSingle({"j1", "j2", "j5"});
  ASSERT_TRUE(armOnly.has_value()) << err;
  EXPECT_FALSE(HasPair(*armOnly, "Link5_R_s0", "index_s0"));
  EXPECT_FALSE(HasPair(*armOnly, "palm_s0", "index_s0"));
  EXPECT_TRUE(HasPair(*armOnly, "Link2_R_s0", "index_s0"));
  EXPECT_TRUE(HasPair(*armOnly, "Link5_R_s0", "table_top"));
  EXPECT_TRUE(HasPair(*armOnly, "index_s0", "table_top"));

  auto const withPassive = composeSingle({"j1", "j2", "j5", "wuji_index_j"});
  ASSERT_TRUE(withPassive.has_value()) << err;
  EXPECT_TRUE(HasPair(*withPassive, "Link5_R_s0", "index_s0"));
  EXPECT_TRUE(HasPair(*withPassive, "palm_s0", "index_s0"));

  auto const emptyActive = composeSingle();
  ASSERT_TRUE(emptyActive.has_value()) << err;
  EXPECT_TRUE(HasPair(*emptyActive, "Link5_R_s0", "index_s0"));
  EXPECT_FALSE(HasPair(*emptyActive, "Link5_R_s0", "palm_s0"));

  EXPECT_FALSE(composeSingle({"bogus"}).has_value());
  EXPECT_NE(err.find("unknown joint"), std::string::npos);

  auto const merged = MergeMultiSlotRobotDescriptions(
      {{"left_real_", MakeArmHandRobot(), Se3(Eigen::Matrix3d::Identity(), {0.0, 0.25, 0.0})},
       {"right_real_", MakeArmHandRobot(), Se3(Eigen::Matrix3d::Identity(), {0.0, -0.25, 0.0})}},
      err);
  ASSERT_TRUE(merged.has_value()) << err;
  std::vector<SlotCollisionInput> const slots = {
      {.slotName = "left",
       .framePrefix = "left_real_",
       .collision = &arm,
       .hasPassiveFingers = true},
      {.slotName = "right",
       .framePrefix = "right_real_",
       .collision = &arm,
       .hasPassiveFingers = true}};
  CollisionPolicy const biPol{.include = {"self", "cross_arm", "scene"}, .includeFingers = "auto"};

  // Single-arm-active right-arm IK over bimanual model: left collapses into root/static group 0.
  auto const rightOnly = ComposeCollisionGeometry(
      *merged,
      slots,
      &scene,
      biPol,
      err,
      /*forJointQp=*/false,
      {"right_real_j1", "right_real_j2", "right_real_j5"});
  ASSERT_TRUE(rightOnly.has_value()) << err;
  EXPECT_FALSE(HasPair(*rightOnly, "right_real_Link5_R_s0", "right_real_index_s0"));
  EXPECT_FALSE(HasPair(*rightOnly, "left_real_Link2_R_s0", "left_real_Link5_R_s0"));
  EXPECT_FALSE(HasPair(*rightOnly, "left_real_Link2_R_s0", "left_real_index_s0"));
  EXPECT_FALSE(HasPair(*rightOnly, "left_real_Link5_R_s0", "table_top"));
  EXPECT_FALSE(HasPair(*rightOnly, "left_real_index_s0", "table_top"));
  EXPECT_FALSE(HasPair(*rightOnly, "right_real_Base_R_s0", "left_real_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*rightOnly, "right_real_Link5_R_s0", "left_real_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*rightOnly, "right_real_index_s0", "left_real_index_s0"));
  EXPECT_TRUE(HasPair(*rightOnly, "right_real_Link2_R_s0", "left_real_Base_R_s0"));
  EXPECT_TRUE(HasPair(*rightOnly, "right_real_Link2_R_s0", "right_real_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*rightOnly, "right_real_Link2_R_s0", "right_real_index_s0"));
  EXPECT_TRUE(HasPair(*rightOnly, "right_real_Link5_R_s0", "table_top"));
  EXPECT_TRUE(HasPair(*rightOnly, "right_real_index_s0", "table_top"));

  // Both-arms-active sharedIk: both arms' self/scene + cross-arm kept, passive-only skipped.
  auto const sharedIk = ComposeCollisionGeometry(
      *merged,
      slots,
      &scene,
      biPol,
      err,
      /*forJointQp=*/false,
      {"left_real_j1",
       "left_real_j2",
       "left_real_j5",
       "right_real_j1",
       "right_real_j2",
       "right_real_j5"});
  ASSERT_TRUE(sharedIk.has_value()) << err;
  EXPECT_FALSE(HasPair(*sharedIk, "left_real_Link5_R_s0", "left_real_index_s0"));
  EXPECT_FALSE(HasPair(*sharedIk, "right_real_Link5_R_s0", "right_real_index_s0"));
  EXPECT_TRUE(HasPair(*sharedIk, "left_real_Link2_R_s0", "left_real_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*sharedIk, "right_real_Link2_R_s0", "right_real_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*sharedIk, "left_real_Link5_R_s0", "table_top"));
  EXPECT_TRUE(HasPair(*sharedIk, "right_real_Link5_R_s0", "table_top"));
  EXPECT_TRUE(HasPair(*sharedIk, "left_real_Link5_R_s0", "right_real_Link5_R_s0"));
  EXPECT_TRUE(HasPair(*sharedIk, "left_real_index_s0", "right_real_index_s0"));
}

TEST(GoldenCollisionTest, EveryActiveJointSeparatesRigidGroupsIncludingTerminalWrist) {
  // 7-DOF arm (Joint1_R..Joint7_R) + Fixed palm + passive finger. Pinning exact self/scene pair
  // counts ensures every active revolute joint—including terminal Joint7_R—creates a distinct
  // rigid-body group (catches mutant m03: Joint7 collapsed into Link6's group).
  RobotDescription d{.name = "arm7_hand", .rootLink = "Base_R"};
  std::vector<std::string> links = {"Base_R"};
  for (int i = 1; i <= 7; ++i) {
    links.push_back("Link" + std::to_string(i) + "_R");
  }
  links.push_back("palm");
  links.push_back("finger");
  for (std::string const& n : links) {
    d.links.push_back({n, 1.0, {0, 0, 0.05}, Eigen::Matrix3d::Identity() * 0.01});
  }
  for (int i = 1; i <= 7; ++i) {
    d.joints.push_back(MakeRev(
        "Joint" + std::to_string(i) + "_R", links[i - 1], links[i], {0, 0, 0.1}, (i % 2) ? 2 : 1));
  }
  d.joints.push_back(
      {.name = "j_palm",
       .parentLink = "Link7_R",
       .childLink = "palm",
       .kind = JointKind::Fixed,
       .parentFromJoint = Se3(Eigen::Matrix3d::Identity(), {0, 0, 0.05})});
  d.joints.push_back(MakeRev("finger_j", "palm", "finger", {0, 0, 0.05}, 0));

  GoldenCollisionSet col;
  for (std::string const& n : links) {
    std::string grp = (n == "Base_R") ? "fixed" : (n == "palm" || n == "finger") ? n : "arm";
    col.bodies.push_back(Sph(n + "_s", n, std::move(grp), {0, 0, 0}, 0.03));
  }
  for (std::size_t i = 0; i + 1 < links.size(); ++i) {
    col.selfExclusions.push_back({links[i], links[i + 1]});
  }
  SceneCollisionSet scene;
  scene.bodies = {
      {.name = "table_top",
       .shape = "box",
       .pose = Se3(Eigen::Matrix3d::Identity(), {0, 0, -0.2}),
       .halfExtents = {0.5, 0.5, 0.05}}};
  CollisionPolicy const pol{.include = {"self", "scene"}, .includeFingers = "true"};

  auto countSplit = [](CollisionGeometry const& g) {
    int self = 0;
    int sc = 0;
    for (CollisionPair const& p : g.pairs) {
      if (p.first == "table_top" || p.second == "table_top") {
        ++sc;
      } else {
        ++self;
      }
    }
    return std::pair<int, int>{self, sc};
  };

  std::vector<std::string> const allArm = {
      "Joint1_R", "Joint2_R", "Joint3_R", "Joint4_R", "Joint5_R", "Joint6_R", "Joint7_R"};
  std::string err;
  auto const armActive = ComposeCollisionGeometry(
      d, col, scene, pinocchio::SE3::Identity(), pol, true, false, err, allArm);
  ASSERT_TRUE(armActive.has_value()) << err;
  // 10*9/2 = 45 unordered pairs minus 3 same-group in g7={Link7,palm,finger} minus 7 distinct
  // adjacent exclusions = 35 self; 9 non-root bodies x 1 scene box = 9 scene.
  EXPECT_EQ(countSplit(*armActive), (std::pair<int, int>{35, 9}));
  EXPECT_TRUE(HasPair(*armActive, "Link6_R_s", "palm_s"));
  EXPECT_TRUE(HasPair(*armActive, "Link6_R_s", "finger_s"));
  EXPECT_FALSE(HasPair(*armActive, "Link7_R_s", "finger_s"));

  // Dropping Joint7_R from activeJointNames merges {Link7,palm,finger} into Link6's group (-2).
  std::vector<std::string> const noJ7 = {
      "Joint1_R", "Joint2_R", "Joint3_R", "Joint4_R", "Joint5_R", "Joint6_R"};
  auto const frozenJ7 = ComposeCollisionGeometry(
      d, col, scene, pinocchio::SE3::Identity(), pol, true, false, err, noJ7);
  ASSERT_TRUE(frozenJ7.has_value()) << err;
  EXPECT_EQ(countSplit(*frozenJ7), (std::pair<int, int>{33, 9}));
  EXPECT_FALSE(HasPair(*frozenJ7, "Link6_R_s", "palm_s"));
  EXPECT_FALSE(HasPair(*frozenJ7, "Link6_R_s", "finger_s"));

  // Dropping Joint1_R collapses Link1_R into root group 0 (-1 scene pair).
  std::vector<std::string> const noJ1 = {
      "Joint2_R", "Joint3_R", "Joint4_R", "Joint5_R", "Joint6_R", "Joint7_R"};
  auto const frozenJ1 = ComposeCollisionGeometry(
      d, col, scene, pinocchio::SE3::Identity(), pol, true, false, err, noJ1);
  ASSERT_TRUE(frozenJ1.has_value()) << err;
  EXPECT_EQ(countSplit(*frozenJ1), (std::pair<int, int>{35, 8}));

  // Empty activeJointNames treats every non-Fixed joint (including finger_j) as a boundary (+1).
  auto const allMovable =
      ComposeCollisionGeometry(d, col, scene, pinocchio::SE3::Identity(), pol, true, false, err);
  ASSERT_TRUE(allMovable.has_value()) << err;
  EXPECT_EQ(countSplit(*allMovable), (std::pair<int, int>{36, 9}));
  EXPECT_TRUE(HasPair(*allMovable, "Link7_R_s", "finger_s"));
}

TEST(GoldenCollisionTest, DynamicObstaclesWithoutSceneAndLiteralStarGlob) {
  RobotDescription d = MakeArmHandRobot();
  d.links.push_back({"*xa", 1.0, {0, 0, 0.05}, Eigen::Matrix3d::Identity() * 0.01});
  d.joints.push_back(MakeRev("j_star", "Link5_R", "*xa", {0, 0, 0.1}, 2));
  GoldenCollisionSet col{.schemaVersion = "golden_collision/1"};
  col.bodies = {
      Sph("l1_s", "Link1_R", "arm", {0, 0, 0.1}, 0.05),
      Sph("l5_s", "Link5_R", "arm", {0, 0, 0.1}, 0.05),
      Sph("star_s", "*xa", "arm", {0, 0, 0}, 0.05)};
  SceneCollisionSet scene;
  scene.bodies = {
      {.name = "table",
       .group = "stand",
       .shape = "box",
       .pose = pinocchio::SE3::Identity(),
       .halfExtents = Eigen::Vector3d{0.5, 0.5, 0.05}}};

  std::string err;
  CollisionPolicy dynPol{.include = {"self"}};
  dynPol.dynamicObstacles.push_back(
      {.name = "ball", .shape = "sphere", .group = "scene", .radius = 0.05});
  auto const dynGeom =
      ComposeCollisionGeometry(d, col, scene, pinocchio::SE3::Identity(), dynPol, true, false, err);
  ASSERT_TRUE(dynGeom.has_value()) << err;
  EXPECT_NE(FindBody(*dynGeom, "ball"), nullptr);
  EXPECT_EQ(FindBody(*dynGeom, "table"), nullptr);
  EXPECT_TRUE(HasPair(*dynGeom, "l1_s", "ball"));
  EXPECT_TRUE(HasPair(*dynGeom, "l5_s", "ball"));
  EXPECT_FALSE(HasPair(*dynGeom, "l1_s", "table"));

  // Pattern "*a" must backtrack past literal '*' in link "*xa" and exclude ("star_s", "table"),
  // leaving ("l1_s", "table") and ("l5_s", "table").
  CollisionPolicy globPol{
      .include = {"scene"}, .includeFingers = "false", .excludeGroupPairs = {{"arm:*a", "stand"}}};
  auto const globGeom = ComposeCollisionGeometry(
      d, col, scene, pinocchio::SE3::Identity(), globPol, false, false, err);
  ASSERT_TRUE(globGeom.has_value()) << err;
  EXPECT_FALSE(HasPair(*globGeom, "star_s", "table"));
  EXPECT_TRUE(HasPair(*globGeom, "l1_s", "table"));
  EXPECT_TRUE(HasPair(*globGeom, "l5_s", "table"));
}

} // namespace
} // namespace superdex::control
