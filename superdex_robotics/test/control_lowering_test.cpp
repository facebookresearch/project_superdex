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

#include <superdex_robotics/control_lowering.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <superdex/control/robot_model.h>

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <string>

using namespace mochi;
using namespace mochi::test;
using namespace superdex::robotics;
namespace control = superdex::control;

namespace {

constexpr char const* kBoxObj =
    "v -0.02 -0.02 0\nv 0.02 -0.02 0\nv 0.02 0.02 0\nv -0.02 0.02 0\n"
    "v -0.02 -0.02 0.2\nv 0.02 -0.02 0.2\nv 0.02 0.02 0.2\nv -0.02 0.02 0.2\n"
    "f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\n";

BotPrefab MakeTwoLinkBot() {
  BotPrefab bot;
  bot.name = "two_link";
  BotLinkPrefab base;
  base.name = "base";
  base.parentLink = -1;
  base.mass = 2.0_r;
  base.centerOfMass = Real3{0_r, 0_r, 0_r};
  base.momentOfInertia = Real6{0.0625_r, 0_r, 0_r, 0.0625_r, 0_r, 0.0625_r};

  BotLinkPrefab arm;
  arm.name = "arm";
  arm.parentLink = 0;
  arm.mass = 1.5_r;
  arm.centerOfMass = Real3{0_r, 0_r, 0.25_r};
  arm.momentOfInertia = Real6{0.03125_r, 0_r, 0_r, 0.03125_r, 0_r, 0.015625_r};

  BotLinkPrefab wrist;
  wrist.name = "wrist";
  wrist.parentLink = 1;
  wrist.mass = 0.5_r;
  wrist.centerOfMass = Real3{0_r, 0_r, 0.125_r};
  wrist.momentOfInertia = Real6{0.015625_r, 0_r, 0_r, 0.015625_r, 0_r, 0.015625_r};

  BotJointPrefab rootJ;
  rootJ.name = "world";
  rootJ.type = ArticulatedJointType::Hard;

  BotJointPrefab j1;
  j1.name = "j1";
  j1.type = ArticulatedJointType::Revolute;
  j1.axis = Real3{0_r, 0_r, 1_r};
  j1.parentLinkFromJoint = TransformRT(Quaternion::Identity(), Real3{0_r, 0_r, 0.125_r});
  j1.minLimit = Real3{0_r, 0_r, -2.0_r};
  j1.maxLimit = Real3{0_r, 0_r, 2.0_r};
  j1.velocityLimit = 3.5_r;
  j1.effortLimit = 45.0_r;
  j1.manufacturerArmature = 0.25_r;

  // Second joint intentionally omits manufacturerArmature so tests verify plant-only joint.inertia
  // never leaks into RobotDescription::Joint::manufacturerArmature.
  BotJointPrefab j2;
  j2.name = "j2";
  j2.type = ArticulatedJointType::Revolute;
  j2.axis = Real3{0_r, 1_r, 0_r};
  j2.parentLinkFromJoint = TransformRT(Quaternion::Identity(), Real3{0_r, 0_r, 0.25_r});
  j2.minLimit = Real3{0_r, -1.5_r, 0_r};
  j2.maxLimit = Real3{0_r, 1.5_r, 0_r};
  j2.velocityLimit = 4.0_r;
  j2.effortLimit = 20.0_r;

  bot.links = {base, arm, wrist};
  bot.joints = {rootJ, j1, j2};
  return bot;
}

TEST(ControlLoweringTest, DescribeForControlIgnoresPlantFieldsAndBlocksAbstractControllerPaths) {
  BotPrefab const golden = MakeTwoLinkBot();
  BotPrefab fitted = golden;
  // Mutate every plant-only field on both joints (including j2 with no manufacturerArmature) and
  // links.
  fitted.joints[1].friction.viscous = 0.8_r;
  fitted.joints[1].friction.coulomb = 0.4_r;
  fitted.joints[1].inertia = 0.19_r;
  fitted.joints[1].limitStiffness = 5000.0_r;
  fitted.joints[1].limitDamping = 120.0_r;
  fitted.joints[2].inertia = 0.77_r;
  fitted.joints[2].friction.viscous = 0.3_r;
  fitted.links[1].contact.coulombFrictionCoefficient = 1.4_r;

  DynamicArray<DynamicString> const plantAbstractPaths = {
      "joints/j1/friction/coulomb",
      "joints/j1/friction/viscous",
      "joints/j1/inertia",
      "joints/j1/limitStiffness",
      "joints/j1/limitDamping",
      "links/arm/contact/coulombFrictionCoefficient",
  };
  control::RobotDescription const dGolden =
      DescribeForControl(golden, ExpectOK{}, plantAbstractPaths);
  control::RobotDescription const dFitted =
      DescribeForControl(fitted, ExpectOK{}, plantAbstractPaths);

  // Any declared abstract path targeting a field consumed by DescribeForControl must be refused.
  for (char const* badPath :
       {"scale",
        "name",
        "links/arm",
        "links/arm/mass",
        "links/arm/centerOfMass",
        "links/arm/momentOfInertia",
        "links/arm/parentLink",
        "links/arm/parentJointFromLink",
        "links/arm/density",
        "joints/j1",
        "joints/j1/type",
        "joints/j1/axis",
        "joints/j1/parentLinkFromJoint",
        "joints/j1/minLimit",
        "joints/j1/maxLimit",
        "joints/j1/effortLimit",
        "joints/j1/velocityLimit",
        "joints/j1/manufacturerArmature"}) {
    auto const suppressErr = SuppressLogError();
    DynamicArray<DynamicString> const bad{DynamicString{badPath}};
    Error err;
    (void)DescribeForControl(golden, err, bad);
    EXPECT_FALSE(err.IsOK()) << badPath;
  }
  EXPECT_EQ(
      control::SerializeRobotDescription(dGolden), control::SerializeRobotDescription(dFitted));
  ASSERT_EQ(dGolden.joints.size(), 2u);
  EXPECT_DOUBLE_EQ(dGolden.joints[0].velocityLimit, 3.5);
  EXPECT_DOUBLE_EQ(dGolden.joints[0].effortLimit, 45.0);
  ASSERT_TRUE(dGolden.joints[0].manufacturerArmature.has_value());
  EXPECT_DOUBLE_EQ(*dGolden.joints[0].manufacturerArmature, 0.25);
  EXPECT_FALSE(dGolden.joints[1].manufacturerArmature.has_value());
  EXPECT_FALSE(dFitted.joints[1].manufacturerArmature.has_value());

  // Verify RobotModel built from DescribeForControl matches URDF Pinocchio M(q), g(q), and EE pose.
  DynamicString const urdf = SaveToUrdfString(golden, ExpectOK{});
  std::string errDirect;
  std::string errUrdf;
  control::RobotModelConfig directCfg;
  directCfg.description = dGolden;
  directCfg.controlledJoints = {"j1", "j2"};
  directCfg.frames = {{"ee", "wrist", pinocchio::SE3::Identity()}};
  control::RobotModelConfig urdfCfg;
  urdfCfg.urdf = std::string(urdf.c_str(), urdf.size());
  urdfCfg.controlledJoints = {"j1", "j2"};
  urdfCfg.frames = {{"ee", "wrist", pinocchio::SE3::Identity()}};

  auto const mDirect = control::RobotModel::Create(directCfg, errDirect);
  auto const mUrdf = control::RobotModel::Create(urdfCfg, errUrdf);
  ASSERT_NE(mDirect, nullptr) << errDirect;
  ASSERT_NE(mUrdf, nullptr) << errUrdf;

  control::ModelWorkspace wsDirect(mDirect);
  control::ModelWorkspace wsUrdf(mUrdf);
  wsDirect.SetGravity(Eigen::Vector3d(0.0, 0.0, -9.81));
  wsUrdf.SetGravity(Eigen::Vector3d(0.0, 0.0, -9.81));
  control::RobotState state;
  state.q = Eigen::Vector2d(0.42, -0.35);
  state.dq = Eigen::Vector2d(-0.3, 0.25);
  EXPECT_EQ(wsDirect.Update(state), control::Status::Ok);
  EXPECT_EQ(wsUrdf.Update(state), control::Status::Ok);
  EXPECT_LT((wsDirect.MassMatrix() - wsUrdf.MassMatrix()).norm(), 1e-12);
  EXPECT_LT((wsDirect.Gravity() - wsUrdf.Gravity()).norm(), 1e-12);
  auto const eeDirect = mDirect->FindFrame("ee");
  auto const eeUrdf = mUrdf->FindFrame("ee");
  ASSERT_TRUE(eeDirect.has_value() && eeUrdf.has_value());
  EXPECT_LT(
      pinocchio::log6(wsDirect.FramePose(*eeDirect).actInv(wsUrdf.FramePose(*eeUrdf)))
          .toVector()
          .norm(),
      1e-12);
}

TEST(ControlLoweringTest, ResolveControllerArmatureRefusesFittedNominalAndEnforcesBound) {
  control::RobotDescription const desc = DescribeForControl(MakeTwoLinkBot(), ExpectOK{});
  std::vector<std::string> const controlled = {"j1"};

  // 1) vetted_calibration within manufacturerArmature (0.25) succeeds.
  control::ControllerInertialCalibration vetted;
  vetted.mode = "vetted_calibration";
  vetted.apparentArmature["j1"] = 0.12;
  Eigen::VectorXd const aVetted = ResolveControllerArmature(desc, vetted, controlled, ExpectOK{});
  ASSERT_EQ(aVetted.size(), 1);
  EXPECT_DOUBLE_EQ(aVetted[0], 0.12);

  // 2) zero mode succeeds with 0 armature.
  control::ControllerInertialCalibration zero;
  zero.mode = "zero";
  Eigen::VectorXd const aZero = ResolveControllerArmature(desc, zero, controlled, ExpectOK{});
  ASSERT_EQ(aZero.size(), 1);
  EXPECT_DOUBLE_EQ(aZero[0], 0.0);

  auto const suppressErr = SuppressLogError();
  // 3) fitted_nominal is explicitly refused.
  control::ControllerInertialCalibration legacy;
  legacy.mode = "fitted_nominal";
  legacy.apparentArmature["j1"] = 0.12;
  {
    Error err;
    (void)ResolveControllerArmature(desc, legacy, controlled, err);
    ASSERT_FALSE(err.IsOK());
    EXPECT_NE(std::string(err.GetDescription()).find("fitted_nominal"), std::string::npos);
  }

  // 4) vetted_calibration exceeding manufacturerArmature (0.30 > 0.25) is refused.
  control::ControllerInertialCalibration overBound = vetted;
  overBound.apparentArmature["j1"] = 0.30;
  {
    Error err;
    (void)ResolveControllerArmature(desc, overBound, controlled, err);
    ASSERT_FALSE(err.IsOK());
    EXPECT_NE(std::string(err.GetDescription()).find("manufacturerArmature"), std::string::npos);
  }
}

void WriteCollisionSidecar(
    std::filesystem::path const& path,
    std::string_view goldenBot,
    std::string_view link,
    std::string_view group,
    std::string_view bodyName,
    std::string_view centerZ,
    std::string_view radius,
    std::string_view meshHash,
    std::string_view selfMode = "pairs",
    std::string_view selfExclusions = "[]") {
  WriteFile(
      path,
      std::string(R"({"schemaVersion":"golden_collision/1","goldenBot":")") +
          std::string(goldenBot) +
          R"(","recipe":{},"provenance":{"generatorVersion":"test/1.0","goldenBot":")" +
          std::string(goldenBot) + R"(","linkTransforms":{},"sourceMeshHash":{")" +
          std::string(link) + R"(":"xxh3_64:)" + std::string(meshHash) +
          R"("}},"bodies":[{"name":")" + std::string(bodyName) + R"(","link":")" +
          std::string(link) + R"(","group":")" + std::string(group) +
          R"(","shape":"sphere","center":[0,0,)" + std::string(centerZ) + R"(],"radius":)" +
          std::string(radius) + R"(}],"selfExclusionMode":")" + std::string(selfMode) +
          R"(","selfExclusions":)" + std::string(selfExclusions) + "}",
      ExpectOK{});
}

TEST(ControlLoweringTest, LoadGoldenCollisionVerifiesHashMergesCombosAndCatchesStaleMesh) {
  auto const tempDir = CreateTempDirectory("control_lowering_col_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
  WriteFile(dir / "mesh.obj", std::string_view(kBoxObj), ExpectOK{});

  BotLinkPrefab tmpLink;
  tmpLink.name = "base";
  tmpLink.shapeFile = DynamicString((dir / "mesh.obj").generic_string());
  DynamicString const meshHash = ComputeLinkSourceMeshHash(tmpLink, ExpectOK{});

  WriteCollisionSidecar(
      dir / "arm.golden_collision.json",
      "arm.superdex_bot",
      "base",
      "fixed",
      "base_c0",
      "0.1",
      "0.05",
      std::string_view(meshHash),
      "pairs");
  WriteCollisionSidecar(
      dir / "hand.golden_collision.json",
      "hand.superdex_bot",
      "palm",
      "palm",
      "palm_c0",
      "0.1",
      "0.04",
      std::string_view(meshHash),
      "all");
  WriteFile(
      dir / "arm.superdex_bot",
      std::string_view(R"({
        "name": "arm",
        "controllerCollision": "arm.golden_collision.json",
        "joints": [{"name": "world", "type": "Hard"}],
        "links": [{"name": "base", "parentLink": -1, "shape": "mesh.obj"}]
      })"),
      ExpectOK{});
  WriteFile(
      dir / "hand.superdex_bot",
      std::string_view(R"({
        "name": "hand",
        "controllerCollision": "hand.golden_collision.json",
        "joints": [{"name": "world", "type": "Hard"}],
        "links": [{"name": "palm", "parentLink": -1, "shape": "mesh.obj"}]
      })"),
      ExpectOK{});
  WriteFile(
      dir / "combo.superdex_bot",
      std::string_view(R"({
        "name": "combo",
        "base": "arm.superdex_bot",
        "modifications": [
          {
            "AttachBot": {
              "name": "hand_attach",
              "parentLinkName": "base",
              "prefix": "H_",
              "path": "hand.superdex_bot",
              "joint": {"name": "wrist_mount", "type": "Hard"}
            }
          },
          {
            "RenameLinks": {"renames": [{"from": "H_palm", "to": "H_wrist_palm"}]}
          }
        ]
      })"),
      ExpectOK{});

  auto const col =
      LoadGoldenCollisionForBot((dir / "combo.superdex_bot").generic_string(), ExpectOK{});
  ASSERT_TRUE(col.has_value());
  ASSERT_EQ(col->bodies.size(), 2u);
  EXPECT_EQ(col->bodies[0].link, "base");
  EXPECT_EQ(col->bodies[1].link, "H_wrist_palm");
  EXPECT_EQ(col->bodies[1].name, "H_palm_c0");

  // Mutating a single byte of mesh.obj must immediately trip stale sourceMeshHash verification.
  WriteFile(dir / "mesh.obj", std::string(kBoxObj) + "\n# changed\n", ExpectOK{});
  auto const suppressErr = SuppressLogError();
  {
    Error staleErr;
    (void)LoadGoldenCollisionForBot((dir / "combo.superdex_bot").generic_string(), staleErr);
    ASSERT_FALSE(staleErr.IsOK());
    EXPECT_NE(std::string(staleErr.GetDescription()).find("sourceMeshHash"), std::string::npos);
  }

  // Restore mesh.obj; mutating shapeTranslation must trip linkTransforms verification.
  WriteFile(dir / "mesh.obj", std::string_view(kBoxObj), ExpectOK{});
  WriteFile(
      dir / "arm_shifted.superdex_bot",
      std::string_view(R"({
        "name": "arm_shifted",
        "controllerCollision": "arm.golden_collision.json",
        "joints": [{"name": "world", "type": "Hard"}],
        "links": [{"name": "base", "parentLink": -1, "shape": "mesh.obj", "shapeTranslation": [0, 0, 0.05]}]
      })"),
      ExpectOK{});
  {
    Error trErr;
    (void)LoadGoldenCollisionForBot((dir / "arm_shifted.superdex_bot").generic_string(), trErr);
    ASSERT_FALSE(trErr.IsOK());
    EXPECT_NE(std::string(trErr.GetDescription()).find("linkTransforms"), std::string::npos);
  }

  // Partial combo coverage (meshed sub-bot without controllerCollision) must be refused.
  WriteFile(
      dir / "hand_nocol.superdex_bot",
      std::string_view(R"({
        "name": "hand_nocol",
        "joints": [{"name": "world", "type": "Hard"}],
        "links": [{"name": "palm", "parentLink": -1, "shape": "mesh.obj"}]
      })"),
      ExpectOK{});
  WriteFile(
      dir / "partial_combo.superdex_bot",
      std::string_view(R"({
        "name": "partial_combo",
        "base": "arm.superdex_bot",
        "modifications": [{
          "AttachBot": {
            "name": "hand_attach",
            "parentLinkName": "base",
            "prefix": "H_",
            "path": "hand_nocol.superdex_bot",
            "joint": {"name": "wrist_mount", "type": "Hard"}
          }
        }]
      })"),
      ExpectOK{});
  {
    Error partialErr;
    (void)LoadGoldenCollisionForBot(
        (dir / "partial_combo.superdex_bot").generic_string(), partialErr);
    ASSERT_FALSE(partialErr.IsOK());
    EXPECT_NE(std::string(partialErr.GetDescription()).find("partial"), std::string::npos);
  }

  // A bot without controllerCollision returns nullopt cleanly with OK error.
  auto const noCol =
      LoadGoldenCollisionForBot((dir / "hand_nocol.superdex_bot").generic_string(), ExpectOK{});
  EXPECT_FALSE(noCol.has_value());

  // Combo without base: AttachBot + RenameLinks + RemoveLink must prune attached/renamed links and
  // their descendants (resolving against the live link tree, not a stale empty base).
  WriteFile(
      dir / "two_link_col.golden_collision.json",
      std::string(R"({
        "schemaVersion": "golden_collision/1",
        "goldenBot": "two_link.superdex_bot",
        "recipe": {},
        "provenance": {
          "generatorVersion": "test/1.0",
          "goldenBot": "two_link.superdex_bot",
          "linkTransforms": {},
          "sourceMeshHash": {"root": "xxh3_64:)")
              .append(meshHash.c_str()) +
          R"(", "tip": "xxh3_64:)" + meshHash.c_str() +
          R"("}
        },
        "bodies": [
          {"name": "root_s", "link": "root", "group": "arm", "shape": "sphere", "center": [0, 0, 0], "radius": 0.05},
          {"name": "tip_s", "link": "tip", "group": "arm", "shape": "sphere", "center": [0, 0, 0], "radius": 0.03}
        ],
        "selfExclusionMode": "pairs",
        "selfExclusions": []
      })",
      ExpectOK{});
  WriteFile(
      dir / "two_link.superdex_bot",
      std::string_view(R"({
        "name": "two_link",
        "controllerCollision": "two_link_col.golden_collision.json",
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j_tip", "type": "Revolute", "axis": [0, 0, 1]}
        ],
        "links": [
          {"name": "root", "parentLink": -1, "shape": "mesh.obj"},
          {"name": "tip", "parentLink": 0, "shape": "mesh.obj"}
        ]
      })"),
      ExpectOK{});
  WriteFile(
      dir / "attach_rename_prune_combo.superdex_bot",
      std::string_view(R"({
        "name": "attach_rename_prune_combo",
        "base": "arm.superdex_bot",
        "modifications": [
          {"AttachBot": {
            "name": "left", "parentLinkName": "base", "prefix": "L_", "path": "two_link.superdex_bot",
            "joint": {"name": "base_to_L", "type": "Hard"}
          }},
          {"RenameLinks": {"renames": [{"from": "L_tip", "to": "L_gripper"}]}},
          {"RemoveLink": {"link": "L_gripper"}}
        ]
      })"),
      ExpectOK{});
  {
    auto const pruned = LoadGoldenCollisionForBot(
        (dir / "attach_rename_prune_combo.superdex_bot").generic_string(), ExpectOK{});
    ASSERT_TRUE(pruned.has_value());
    ASSERT_EQ(pruned->bodies.size(), 2u);
    EXPECT_EQ(pruned->bodies[0].link, "base");
    EXPECT_EQ(pruned->bodies[1].link, "L_root");
  }

  // Combo with an inline meshed AttachLink lacking controllerCollision while base declares one
  // must be refused (catches uncoveredMeshedLinks partial-coverage guard).
  WriteFile(
      dir / "inline_meshed_attach_combo.superdex_bot",
      std::string_view(R"({
        "name": "inline_meshed_attach_combo",
        "base": "arm.superdex_bot",
        "modifications": [
          {"AttachLink": {
            "name": "extra_bracket",
            "parentLinkName": "base",
            "joint": {"name": "j_bracket", "type": "Hard"},
            "link": {"name": "bracket_link", "shape": "mesh.obj"}
          }}
        ]
      })"),
      ExpectOK{});
  {
    auto const suppress = SuppressLogError();
    Error inlineErr;
    (void)LoadGoldenCollisionForBot(
        (dir / "inline_meshed_attach_combo.superdex_bot").generic_string(), inlineErr);
    ASSERT_FALSE(inlineErr.IsOK());
    EXPECT_NE(
        std::string(inlineErr.GetDescription()).find("partial controllerCollision coverage"),
        std::string::npos);
  }
}

TEST(ControlLoweringTest, DescribeForControlRefusesOffAxisOffsetDensityOnlyAndHalfBoundedLimits) {
  auto const suppress = SuppressLogError();

  // 1) Off-axis parentJointFromLink translation on a movable joint is refused.
  {
    BotPrefab bot = MakeTwoLinkBot();
    bot.links[1].parentJointFromLink = TransformRT(Quaternion::Identity(), Real3{0.05_r, 0_r, 0_r});
    Error err;
    (void)DescribeForControl(bot, err);
    ASSERT_FALSE(err.IsOK());
    EXPECT_NE(std::string(err.GetDescription()).find("off-axis"), std::string::npos);
  }

  // 2) Link specifying density without explicit mass is refused.
  {
    BotPrefab bot = MakeTwoLinkBot();
    bot.links[1].mass.reset();
    bot.links[1].density = 1000.0_r;
    Error err;
    (void)DescribeForControl(bot, err);
    ASSERT_FALSE(err.IsOK());
    EXPECT_NE(
        std::string(err.GetDescription()).find("density without explicit mass"), std::string::npos);
  }

  // 3) Half-bounded revolute joint (only minLimit OR only maxLimit finite) is refused instead of
  //    silently degrading to Continuous and dropping the real bound.
  {
    BotPrefab minOnly = MakeTwoLinkBot();
    minOnly.joints[1].maxLimit.reset();
    Error err;
    (void)DescribeForControl(minOnly, err);
    ASSERT_FALSE(err.IsOK());
    EXPECT_NE(std::string(err.GetDescription()).find("half-bounded"), std::string::npos);
  }
  {
    BotPrefab maxOnly = MakeTwoLinkBot();
    maxOnly.joints[1].minLimit.reset();
    Error err;
    (void)DescribeForControl(maxOnly, err);
    ASSERT_FALSE(err.IsOK());
    EXPECT_NE(std::string(err.GetDescription()).find("half-bounded"), std::string::npos);
  }
}

TEST(ControlLoweringTest, NonUnitAxisIsNormalizedAndUnmappedSelfExclusionIsRefused) {
  // 1) Non-unit axis (0, 0, 2) must be normalized to unit length in RobotDescription.
  {
    BotPrefab bot = MakeTwoLinkBot();
    bot.joints[1].axis = Real3{0_r, 0_r, 2_r};
    Error err;
    control::RobotDescription const desc = DescribeForControl(bot, err);
    ASSERT_TRUE(err.IsOK()) << err.GetDescription();
    ASSERT_GE(desc.joints.size(), 1u);
    EXPECT_NEAR(desc.joints[0].axis.norm(), 1.0, 1e-9);
    EXPECT_NEAR(desc.joints[0].axis.z(), 1.0, 1e-9);
  }

  // 2) Stale/unmapped leaf link inside selfExclusions or selfExcludedGroups must be refused.
  {
    auto const tempDir = CreateTempDirectory("col_unmapped_self_excl", ExpectOK{});
    auto const& dir = tempDir.Path();
    WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
    WriteFile(dir / "mesh.obj", std::string_view(kBoxObj), ExpectOK{});
    BotLinkPrefab tmpLink;
    tmpLink.shapeFile = DynamicString{(dir / "mesh.obj").generic_string()};
    std::string const h = std::string(ComputeLinkSourceMeshHash(tmpLink, ExpectOK{}));
    WriteCollisionSidecar(
        dir / "col.json",
        "arm.superdex_bot",
        "link1",
        "arm",
        "b0",
        "0",
        "0.02",
        h,
        "pairs",
        R"([["ghost_link", "link1"]])");
    WriteFile(
        dir / "arm.superdex_bot",
        R"({
          "name": "arm",
          "controllerCollision": "col.json",
          "joints": [
            {"name": "world", "type": "Hard"},
            {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [-1, -1, -1], "maxLimit": [1, 1, 1]}
          ],
          "links": [
            {"name": "base", "parentLink": -1, "mass": 1.0},
            {"name": "link1", "parentLink": 0, "shape": "mesh.obj", "mass": 0.5}
          ]
        })",
        ExpectOK{});
    auto const _ = SuppressLogError();
    Error colErr;
    (void)LoadGoldenCollisionForBot((dir / "arm.superdex_bot").generic_string(), colErr);
    EXPECT_FALSE(colErr.IsOK()) << "unmapped leaf link in selfExclusions must be refused";
    EXPECT_NE(
        std::string_view(colErr.GetDescription()).find("unmapped leaf link"), std::string::npos)
        << "expected unmapped selfExclusions error, got: " << colErr.GetDescription();
    EXPECT_EQ(
        std::string_view(colErr.GetDescription()).find("Failed to parse"), std::string_view::npos);
  }
}

TEST(ControlLoweringTest, DescribeForControlRefusesIncompleteInertialsAndInvertedLimits) {
  auto const suppressErr = SuppressLogError();
  // Valid Mochi negative-axis limits (minLimit = axis * lower, maxLimit = axis * upper) succeed.
  {
    BotPrefab negAxis = MakeTwoLinkBot();
    negAxis.joints[1].axis = Real3{0_r, 0_r, -1_r};
    negAxis.joints[1].minLimit = Real3{0_r, 0_r, 1.5_r};
    negAxis.joints[1].maxLimit = Real3{0_r, 0_r, -0.5_r};
    auto const desc = DescribeForControl(negAxis, ExpectOK{});
    EXPECT_NEAR(desc.joints[0].posLower, -1.5, 1e-6);
    EXPECT_NEAR(desc.joints[0].posUpper, 0.5, 1e-6);
  }

  // Incomplete inertials, negative mass, inverted negative-axis limits, and invalid
  // armature/vel/effort must all fail loudly in DescribeForControl.
  struct BadBotCase {
    char const* label;
    void (*mutate)(BotPrefab&);
  };
  constexpr BadBotCase kBadCases[] = {
      {"missing_inertia", [](BotPrefab& b) { b.links[1].momentOfInertia.reset(); }},
      {"missing_mass", [](BotPrefab& b) { b.links[1].mass.reset(); }},
      {"negative_mass", [](BotPrefab& b) { b.links[1].mass = -1.0_r; }},
      {"inverted_neg_axis",
       [](BotPrefab& b) {
         b.joints[1].axis = Real3{0_r, 0_r, -1_r};
         b.joints[1].minLimit = Real3{0_r, 0_r, -1.0_r};
         b.joints[1].maxLimit = Real3{0_r, 0_r, 1.0_r};
       }},
      {"nan_mfg_armature",
       [](BotPrefab& b) {
         b.joints[1].manufacturerArmature = std::numeric_limits<real>::quiet_NaN();
       }},
      {"inf_mfg_armature",
       [](BotPrefab& b) {
         b.joints[1].manufacturerArmature = std::numeric_limits<real>::infinity();
       }},
      {"zero_velocity", [](BotPrefab& b) { b.joints[1].velocityLimit = 0_r; }},
      {"negative_effort", [](BotPrefab& b) { b.joints[1].effortLimit = -2.5_r; }},
      {"nan_effort",
       [](BotPrefab& b) { b.joints[1].effortLimit = std::numeric_limits<real>::quiet_NaN(); }},
  };
  for (auto const& c : kBadCases) {
    BotPrefab bad = MakeTwoLinkBot();
    c.mutate(bad);
    Error err;
    (void)DescribeForControl(bad, err);
    EXPECT_FALSE(err.IsOK()) << c.label;
  }

  // Non-finite manufacturerArmature is also rejected directly in ResolveControllerArmature.
  auto desc = DescribeForControl(MakeTwoLinkBot(), ExpectOK{});
  desc.joints[0].manufacturerArmature = std::numeric_limits<double>::quiet_NaN();
  superdex::control::ControllerInertialCalibration cal;
  cal.mode = "vetted_calibration";
  cal.apparentArmature["j1"] = 100.0;
  Error err;
  (void)ResolveControllerArmature(desc, cal, {"j1"}, err);
  EXPECT_FALSE(err.IsOK());
}

} // namespace
