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

#include "hand_scenes.h"
#include "tuner_scene.h"

#include <mochi_core/test/mochi_test_helpers.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::web {
namespace {

using mochi::real;
using mochi::Real3;

constexpr real kTop = 0.9_r; // [m]: the workbench's top
// The bodies of the robot scenes' hands begin with these: the proxy hand, the DG-5F, the Wuji hand
// and the skinned Wuji hand.
constexpr std::array<std::string_view, 4> kRobotScenesHands = {
    "openxr_hand",
    "dg5f",
    "wuji_hand2_beta1_right",
    "wuji_hand2_beta1_skinned"};

std::unique_ptr<TunerScene> LoadHandScene(std::string_view name) {
  std::string const assetsRoot =
      std::filesystem::path(mochi::test::GetAssetPath("bots")).parent_path().string();
  std::optional<HandScene> const hands = GetHandScene(name, assetsRoot);
  EXPECT_TRUE(hands.has_value());
  std::string error;
  std::unique_ptr<TunerScene> scene = TunerScene::Load(hands->prefab, hands->options, error);
  EXPECT_NE(scene, nullptr) << error;
  return scene;
}

void StepTo(TunerScene& scene, double time) {
  while (scene.GetSimulationTime() < time - 0.5 * scene.GetTimeStep()) {
    scene.Step();
  }
}

// The bodies whose names start with @p prefix.
std::vector<int> FindBodies(TunerScene const& scene, std::string_view prefix) {
  std::vector<int> found;
  for (int i = 0; i < static_cast<int>(scene.GetBodies().size()); ++i) {
    if (std::string_view(scene.GetBodies()[i].name).starts_with(prefix)) {
      found.push_back(i);
    }
  }
  return found;
}

real LowestZ(TunerScene const& scene, std::vector<int> const& bodies) {
  real lowest = std::numeric_limits<real>::max();
  for (int const body : bodies) {
    lowest = std::min(lowest, scene.GetBodyPose(body).GetTranslation()[2]);
  }
  return lowest;
}

real HighestTrackedZ(TunerScene const& scene) {
  std::vector<std::pair<Real3, Real3>> bones;
  scene.GetTrackedHandBones(bones);
  real highest = -std::numeric_limits<real>::max();
  for (auto const& [from, to] : bones) {
    highest = std::max({highest, from[2], to[2]});
  }
  return highest;
}

TEST(ProxyHands, AHandStopsOnTheTopItsTrackedHandPassesThrough) {
  auto scene = LoadHandScene("hands_press");
  ASSERT_NE(scene, nullptr);
  std::vector<int> const hand = FindBodies(*scene, "openxr_hand");
  ASSERT_FALSE(hand.empty());

  StepTo(*scene, 4.0);
  // The whole tracked hand is below the top, but the hand rests on it.
  EXPECT_LT(HighestTrackedZ(*scene), kTop);
  EXPECT_GT(LowestZ(*scene, hand), kTop - 0.005_r);

  // Then it follows the tracked hand back up.
  StepTo(*scene, 6.0);
  EXPECT_GT(LowestZ(*scene, hand), kTop + 0.08_r);
}

TEST(ProxyHands, FingertipsPushedIntoTheTopStopOnIt) {
  auto scene = LoadHandScene("hands_press");
  ASSERT_NE(scene, nullptr);
  // The tip links mark the ends of the fingers and have no shape: they sit a few millimeters past
  // the fingertips' collision shapes.
  std::vector<int> hand = FindBodies(*scene, "openxr_hand");
  std::erase_if(hand, [&](int body) {
    return std::string_view(scene->GetBodies()[body].name).ends_with("_tip");
  });
  StepTo(*scene, 9.5);
  std::vector<std::pair<Real3, Real3>> bones;
  scene->GetTrackedHandBones(bones);
  real lowestTracked = std::numeric_limits<real>::max();
  for (auto const& [from, to] : bones) {
    lowestTracked = std::min({lowestTracked, from[2], to[2]});
  }
  EXPECT_LT(lowestTracked, kTop - 0.02_r);
  EXPECT_GT(LowestZ(*scene, hand), kTop - 0.005_r);
}

TEST(ProxyHands, RobotHandsRetargetedFromTheTrackedHandStopOnTheTop) {
  auto scene = LoadHandScene("hands_robots_press");
  ASSERT_NE(scene, nullptr);
  StepTo(*scene, 4.0);
  EXPECT_LT(HighestTrackedZ(*scene), kTop);
  for (std::string_view const prefix : kRobotScenesHands) {
    std::vector<int> const hand = FindBodies(*scene, prefix);
    ASSERT_FALSE(hand.empty()) << prefix;
    EXPECT_GT(LowestZ(*scene, hand), kTop - 0.005_r) << prefix;
  }
}

// How high each body named by @p prefixes is lifted off where it rests, at the top of the scene's
// pick-up.
std::vector<real> Lifts(std::string_view name, std::vector<std::string_view> const& prefixes) {
  auto scene = LoadHandScene(name);
  std::vector<real> lifts;
  if (scene == nullptr) {
    return lifts;
  }
  std::vector<real> resting;
  for (std::string_view const prefix : prefixes) {
    std::vector<int> const bodies = FindBodies(*scene, prefix);
    EXPECT_FALSE(bodies.empty()) << prefix;
    resting.push_back(bodies.empty() ? 0_r : LowestZ(*scene, bodies));
  }
  StepTo(*scene, 5.5);
  for (size_t i = 0; i < prefixes.size(); ++i) {
    lifts.push_back(LowestZ(*scene, FindBodies(*scene, prefixes[i])) - resting[i]);
  }
  return lifts;
}

TEST(ProxyHands, AHandPicksUpACylinderAndSetsItDownUpright) {
  for (real const lift : Lifts("hands_cylinder", {"cylinder"})) {
    EXPECT_GT(lift, 0.1_r);
  }
  auto scene = LoadHandScene("hands_cylinder");
  ASSERT_NE(scene, nullptr);
  int const cylinder = FindBodies(*scene, "cylinder").front();
  StepTo(*scene, 11.0);
  Real3 const up = scene->GetBodyPose(cylinder).TransformDirection(Real3{0_r, 0_r, 1_r});
  EXPECT_GT(up[2], 0.99_r);
}

TEST(ProxyHands, AHandPinchesABlock) {
  for (real const lift : Lifts("hands_pinch", {"block"})) {
    EXPECT_GT(lift, 0.1_r);
  }
}

TEST(ProxyHands, RobotHandsRetargetedFromTheTrackedHandPinchTheirBlocks) {
  std::vector<std::string_view> const blocks = {
      "block_yellow", "block_red", "block_blue", "block_green"};
  std::vector<real> const lifts = Lifts("hands_robots", blocks);
  ASSERT_EQ(lifts.size(), blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    EXPECT_GT(lifts[i], 0.1_r) << blocks[i];
  }
}

TEST(ProxyHands, TheSkinnedWujiHandDrawsItsSkinInPlaceOfTheLinksItCovers) {
  auto scene = LoadHandScene("hands_robots");
  ASSERT_NE(scene, nullptr);
  // The OpenXR hand has a skin too.
  auto const& skins = scene->GetSkins();
  auto const it = std::find_if(skins.begin(), skins.end(), [](TunerSkin const& skin) {
    return skin.name.starts_with("wuji_hand2_beta1_skinned");
  });
  ASSERT_NE(it, skins.end());
  int const index = static_cast<int>(it - skins.begin());
  TunerSkin const& skin = *it;
  EXPECT_TRUE(std::filesystem::exists(skin.renderModelFile));
  EXPECT_FALSE(skin.boneLinks.empty());
  EXPECT_TRUE(std::all_of(skin.boneLinks.begin(), skin.boneLinks.end(), [](int link) {
    return link >= 0;
  }));
  EXPECT_FALSE(skin.triangles.empty());
  // The skin draws the finger links and the wrist, and the finger links collide through it; the
  // mount is drawn by itself.
  int checked = 0;
  for (TunerBody const& body : scene->GetBodies()) {
    if (!body.name.starts_with("wuji_hand2_beta1_skinned")) {
      continue;
    }
    if (body.name.ends_with("index_finger_proximal")) {
      EXPECT_TRUE(body.renderModelFile.empty());
      EXPECT_FALSE(body.collides);
      ++checked;
    }
    if (body.name.ends_with("link_01_wrist")) {
      EXPECT_TRUE(body.renderModelFile.empty());
      ++checked;
    }
    if (body.name.ends_with("link_00_mount")) {
      EXPECT_FALSE(body.renderModelFile.empty());
      ++checked;
    }
  }
  EXPECT_EQ(checked, 3);

  // The skin goes where the hand goes: its bones follow its links, and its collision surface is
  // around them.
  StepTo(*scene, 5.5);
  mochi::TransformRT worldFromRoot;
  std::vector<mochi::TransformRT> rootFromBones;
  scene->GetSkinPose(index, worldFromRoot, rootFromBones);
  ASSERT_EQ(rootFromBones.size(), skin.boneLinks.size());
  std::vector<mochi::TransformRT> poses;
  scene->GetBodyPoses(poses);
  int const firstLink = FindBodies(*scene, "wuji_hand2_beta1_skinned").front();
  for (size_t b = 0; b < rootFromBones.size(); ++b) {
    Real3 const bone = (worldFromRoot * rootFromBones[b]).GetTranslation();
    Real3 const link = poses[firstLink + skin.boneLinks[b]].GetTranslation();
    EXPECT_LT(mochi::Norm(bone - link), 1e-4_r) << "bone " << b;
  }
  std::vector<real> positions;
  std::vector<real> normals;
  scene->GetSkinCollisionNodes(index, positions, normals);
  ASSERT_FALSE(positions.empty());
  EXPECT_EQ(normals.size(), positions.size());
  Real3 const hand = poses[firstLink].GetTranslation();
  for (size_t node = 0; node < positions.size(); node += 3) {
    Real3 const p{positions[node], positions[node + 1], positions[node + 2]};
    EXPECT_LT(mochi::Norm(p - hand), 0.3_r);
  }
}

} // namespace
} // namespace superdex::web
