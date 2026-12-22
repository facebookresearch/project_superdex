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

#include "dr/apply.h"
#include "lab_files.h"
#include "superdex_assets.h"

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/domain_randomization/domain_randomization_episode.h>
#include <superdex_robotics/scene/bot_scene.h>

#include <mochi_core/utils/error.h>
#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>
#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>

using namespace superdex::lab;

namespace {

/* dr/robot/link_pseudo_inertia writes its startup draw into the target bot's links, in prefab
   order; alpha alone scales mass and inertia by exp(2 alpha) and keeps the center of mass. */
TEST(PrefabDrTest, LinkInertiaWritesTheStartupDrawIntoTheTargetLinks) {
  namespace dr = superdex::lab::dr;
  superdex::robotics::BotPrefab prefab;
  for (char const* name : {"hand_palm", "hand_tip", "hand_finger"}) {
    superdex::robotics::BotLinkPrefab link;
    link.name = name;
    link.mass = 0.5f;
    link.centerOfMass = mochi::Real3{0.01f, 0.0f, 0.0f};
    link.momentOfInertia = mochi::Real6{2e-4f, 0.0f, 0.0f, 3e-4f, 0.0f, 4e-4f};
    prefab.links.push_back(link);
  }
  dr::Entry entry;
  entry.key = "dr/robot/link_pseudo_inertia";
  entry.distribution = dr::Distribution::Parse(R"(["uniform_vec", 0, 1, 8])", mochi::ErrorAssert{});
  entry.temporal = dr::Temporal::Startup;
  entry.target = "bot/hand/links/*_{palm,finger}";
  std::unique_ptr<dr::Randomizer> const randomizer =
      dr::Randomizer::Create({&entry, 1}, dr::BuiltinKeys(), mochi::ErrorAssert{});
  superdex::robotics::DREpisode startup;
  superdex::robotics::DREpisodeEntry draw;
  draw.key = entry.key;
  draw.value = {0.5f * std::numbers::ln2_v<float>, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f};
  startup.values.push_back(draw);
  mochi::Context* const context = mochi::CreateContext(0);

  randomizer->EditBotPrefab(startup, "hand", prefab, *context, mochi::ErrorAssert{});

  EXPECT_NEAR(*prefab.links[0].mass, 1.0f, 1e-6f);
  EXPECT_NEAR((*prefab.links[0].centerOfMass)[0], 0.01f, 1e-6f);
  EXPECT_NEAR((*prefab.links[0].momentOfInertia)[3], 6e-4f, 1e-9f);
  EXPECT_EQ(*prefab.links[1].mass, 0.5f);
  EXPECT_NEAR(*prefab.links[2].mass, 0.5f, 1e-6f);
  EXPECT_NE(*prefab.links[2].momentOfInertia, *prefab.links[1].momentOfInertia);

  // Another bot is left alone; a draw of the wrong width refuses the env.
  startup.values[0].value.resize(4);
  randomizer->EditBotPrefab(startup, "arm", prefab, *context, mochi::ErrorAssert{});
  mochi::Error error;
  randomizer->EditBotPrefab(startup, "hand", prefab, *context, error);
  EXPECT_FALSE(error.IsOK());
  mochi::DestroyContext(context);
}

/* The Wuji palm-up reorientation station in two-decision episodes. With `dr`, the cube's size and
   the shapes of the fingers' proximal_abd and middle links are drawn at startup (one scale for all
   those links) and written into their prefabs; `cubeName` names the cube in the size's target. */
LabConfig WujiReorient(bool dr, std::string const& cubeName = "cube") {
  mochi::Error status;
  std::filesystem::path const root =
      superdex::lab::test::SuperdexAssets(status) / "tasks/wuji_reorient";
  std::string const randomized = R"(,
  "dr": [
    {"key": "dr/task/object_size_scale", "distribution": ["uniform", 0.85, 1.15],
     "temporal": "startup", "target": "spawn/)" +
      cubeName + R"("},
    {"key": "dr/robot/link_shape_scale", "distribution": ["uniform", 0.97, 1.03],
     "temporal": "startup", "target": "bot/wuji/links/*_{proximal_abd,middle}"}
  ])";
  // One file per test and process: two test targets compile this file, and their runs overlap.
  std::filesystem::path const path = std::filesystem::path{testing::TempDir()} /
      ("superdex_lab_wuji_" +
       std::string{testing::UnitTest::GetInstance()->current_test_info()->name()} + "_" +
       std::to_string(test::ProcessId()) + ".superdex_lab");
  std::ofstream{path} << R"({
  "scene": ")" << (root / "wuji_reorient.superdex_scene").generic_string()
                      << R"(",
  "physicsHz": 200,
  "episodeS": 50.0,
  "objects": [
    {
      "name": "cube",
      "prefabName": "cube",
      "parentFromSpawn": {"translation": [0.007202777, 0.061583755, -0.107999702]},
      "randomization": [{"PoseRandomization": {"domainRandomizationClass": "cube_spawn"}}]
    }
  ],
  "slots": {"hand": {"bot": "wuji", "gravityCompensated": false, "baseLink": "link_01_wrist"}},
  "controlHz": 20,
  "maxSteps": 2,
  "settleSteps": 0,
  "observations": [{"feature": "hand.joints"}],
  "actions": [{"controller": "hand"}],
  "poseClasses": {"cube_spawn": {"posX": [-0.001, 0.001]}})"
                      << (dr ? randomized : "") << R"(,
  "seed": 3
})";
  LabConfig config;
  std::string error;
  EXPECT_TRUE(LoadLabFile(path.string(), config, error)) << error;
  return config;
}

/* The bounding box of an actor's collision surface in its own frame. */
struct Box {
  std::array<double, 3> center{};
  std::array<double, 3> extent{};
};

Box SurfaceBox(mochi::Actor const& actor) {
  mochi::Span<mochi::real const> const nodes = actor.GetSurfaceMesh().coordinates;
  std::array<double, 3> lo{nodes[0], nodes[1], nodes[2]};
  std::array<double, 3> hi = lo;
  for (std::size_t n = 0; n + 2 < nodes.size(); n += 3) {
    for (std::size_t k = 0; k < 3; ++k) {
      lo[k] = std::min<double>(lo[k], nodes[n + k]);
      hi[k] = std::max<double>(hi[k], nodes[n + k]);
    }
  }
  Box box;
  for (std::size_t k = 0; k < 3; ++k) {
    box.center[k] = 0.5 * (lo[k] + hi[k]);
    box.extent[k] = hi[k] - lo[k];
  }
  return box;
}

class PrefabDrEnvTest : public testing::Test {
 protected:
  void SetUp() override {
    _context = mochi::CreateContext(0);
  }
  void TearDown() override {
    mochi::DestroyContext(_context);
  }

  [[nodiscard]] std::unique_ptr<TaskEnv> Build(LabConfig const& config, int64_t startupEpisode)
      const {
    LabKinds kinds;
    kinds.Register(&RegisterLabControllers);
    mochi::Error error;
    return TaskEnv::Create(_context, config, kinds, startupEpisode, error);
  }

  static mochi::Actor& Find(TaskEnv const& env, std::string_view name) {
    mochi::Actor* const actor = env.FindActor(name, mochi::ErrorAssert{});
    EXPECT_NE(actor, nullptr) << name;
    return *actor;
  }

  mochi::Context* _context = nullptr;
};

/* dr/task/object_size_scale scales the cube's shape by the startup draw and keeps its mass; the
   draw follows the startup episode. */
TEST_F(PrefabDrEnvTest, ObjectSizeScaleScalesTheCubeAndKeepsItsMass) {
  std::unique_ptr<TaskEnv> const plain = Build(WujiReorient(false), 7);
  std::unique_ptr<TaskEnv> const scaled = Build(WujiReorient(true), 7);
  std::unique_ptr<TaskEnv> const again = Build(WujiReorient(true), 7);
  std::unique_ptr<TaskEnv> const other = Build(WujiReorient(true), 8);
  ASSERT_TRUE(plain && scaled && again && other);

  Box const before = SurfaceBox(Find(*plain, "cube"));
  Box const after = SurfaceBox(Find(*scaled, "cube"));
  double const s = after.extent[0] / before.extent[0];
  EXPECT_GE(s, 0.85);
  EXPECT_LE(s, 1.15);
  for (std::size_t k = 0; k < 3; ++k) {
    EXPECT_NEAR(after.extent[k], s * before.extent[k], 1e-6) << k;
    EXPECT_NEAR(after.center[k], s * before.center[k], 1e-6) << k;
  }
  double const mass = Find(*plain, "cube").GetMass(mochi::ErrorAssert{});
  EXPECT_NEAR(Find(*scaled, "cube").GetMass(mochi::ErrorAssert{}), mass, 1e-4 * mass);
  EXPECT_EQ(SurfaceBox(Find(*again, "cube")).extent, after.extent);
  EXPECT_NE(SurfaceBox(Find(*other, "cube")).extent, after.extent);
}

/* dr/robot/link_shape_scale scales the target links' shapes about their centers by the startup
   draw and leaves the other links alone; the draw follows the startup episode. */
TEST_F(PrefabDrEnvTest, LinkShapeScaleScalesTheSelectedLinksAboutTheirCenters) {
  std::unique_ptr<TaskEnv> const plain = Build(WujiReorient(false), 7);
  std::unique_ptr<TaskEnv> const scaled = Build(WujiReorient(true), 7);
  std::unique_ptr<TaskEnv> const again = Build(WujiReorient(true), 7);
  std::unique_ptr<TaskEnv> const other = Build(WujiReorient(true), 8);
  ASSERT_TRUE(plain && scaled && again && other);

  char const* const first = "link_10_index_finger_proximal_abd";
  double const s =
      SurfaceBox(Find(*scaled, first)).extent[0] / SurfaceBox(Find(*plain, first)).extent[0];
  EXPECT_GE(s, 0.97);
  EXPECT_LE(s, 1.03);
  for (char const* link : {first, "link_11_index_finger_middle"}) {
    Box const before = SurfaceBox(Find(*plain, link));
    Box const after = SurfaceBox(Find(*scaled, link));
    for (std::size_t k = 0; k < 3; ++k) {
      EXPECT_NEAR(after.extent[k], s * before.extent[k], 1e-6) << link << " " << k;
      EXPECT_NEAR(after.center[k], before.center[k], 1e-6) << link << " " << k;
    }
    EXPECT_FLOAT_EQ(
        Find(*scaled, link).GetMass(mochi::ErrorAssert{}),
        Find(*plain, link).GetMass(mochi::ErrorAssert{}));
    EXPECT_EQ(SurfaceBox(Find(*again, link)).extent, after.extent);
  }
  EXPECT_EQ(
      SurfaceBox(Find(*scaled, "link_12_index_finger_distal")).extent,
      SurfaceBox(Find(*plain, "link_12_index_finger_distal")).extent);
  EXPECT_NE(SurfaceBox(Find(*other, first)).extent, SurfaceBox(Find(*scaled, first)).extent);
}

/* A size whose target names no task object, or a shape scale wider than its links, refuses the
   env. */
TEST_F(PrefabDrEnvTest, EditsRefuseUnknownObjectsAndDrawsThatDoNotFit) {
  EXPECT_EQ(Build(WujiReorient(true, "cub"), 0), nullptr);
  LabConfig wide = WujiReorient(true);
  picojson::value entries;
  std::string parseError;
  picojson::parse(entries, wide.dr.begin(), wide.dr.end(), &parseError);
  std::string const distribution = R"(["uniform_vec", 0.97, 1.03, 3])";
  picojson::parse(
      entries.get<picojson::array>()[1].get<picojson::object>()["distribution"],
      distribution.begin(),
      distribution.end(),
      &parseError);
  wide.dr = entries.serialize();
  EXPECT_EQ(Build(wide, 0), nullptr);
}

} // namespace
