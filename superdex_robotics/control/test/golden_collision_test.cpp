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

GoldenCollisionPrimitive
Sph(std::string name, std::string link, std::string group, Eigen::Vector3d const& c, double r) {
  return {std::move(name), std::move(link), std::move(group), "sphere", c, c, r};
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
}

} // namespace
} // namespace superdex::control
