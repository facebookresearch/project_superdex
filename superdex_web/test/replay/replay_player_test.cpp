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

// ReplayPlayer's playback, shots, overlay layers and show, the ground grid's fit, and collision
// colors, without a renderer.

#include "collision_color.h"
#include "replay_player.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace superdex::web {
namespace {

using replay::Body;
using replay::Bundle;

constexpr double kTolerance = 1e-9;

mochi::TransformRT Pose(double x, double y, double z, mochi::Real3 const& axis, double angle) {
  auto const h = static_cast<mochi::real>(0.5 * angle);
  mochi::Real3 const a = std::sin(h) * mochi::Normalize(axis);
  return mochi::TransformRT(
      mochi::Quaternion{a[0], a[1], a[2], std::cos(h)},
      mochi::Real3{
          static_cast<mochi::real>(x), static_cast<mochi::real>(y), static_cast<mochi::real>(z)});
}

Body MakeBody(std::string const& id, replay::Tier tier, bool isStatic = false) {
  Body body;
  body.id = id;
  body.isStatic = isStatic;
  body.visual.tier = tier;
  return body;
}

// Two episodes of a box, 1 s and 2 s long, that moves from x = 0 to 1 m in the first, with three
// overlays in three layers, two fixed shots and one following the box; the playlist
// is 1 + 0.5 + 2 = 3.5 s long.
std::string WriteTestBundle(std::filesystem::path const& folder) {
  Bundle bundle;
  Body box = MakeBody("box", replay::Tier::Mesh);
  box.track = 0;
  Body goal = MakeBody("lab/goals/goal.target", replay::Tier::Mesh, /*isStatic=*/true);
  goal.layer = "lab/goals";
  Body ghost = MakeBody("teleop/hands/box", replay::Tier::Model, /*isStatic=*/true);
  ghost.layer = "teleop/hands";
  Body plan = MakeBody("lab/plan/box", replay::Tier::Mesh, /*isStatic=*/true);
  plan.layer = "lab/plan";
  bundle.bodies = {box, goal, ghost, plan};
  bundle.numTracks = 1;
  bundle.times = {0.0, 1.0, 0.0, 2.0};
  float values[replay::kPoseFloats];
  for (double const x : {0.0, 1.0, 1.0, 1.0}) {
    replay::PoseToFloats(Pose(x, 0.0, 0.0, {0_r, 0_r, 1_r}, 0.0), values);
    bundle.poses.insert(bundle.poses.end(), values, values + replay::kPoseFloats);
  }
  bundle.episodes = {{"a", "success", 0, 2, 0.0}, {"b", "time_limit", 2, 2, 1.5}};
  replay::Shot wide;
  wide.name = "wide";
  wide.eye = {2_r, 0_r, 0_r};
  wide.target = {0_r, 0_r, 0_r};
  wide.fovDeg = 55.0;
  replay::Shot close = wide;
  close.name = "close";
  close.eye = {0_r, 0.5_r, 0_r};
  close.fovDeg = 40.0;
  replay::Shot follow;
  follow.name = "follow";
  follow.follow = replay::Follow{.actor = "box", .offset = {0_r, -1_r, 0_r}};
  bundle.shots = {wide, close, follow};
  std::filesystem::create_directories(folder);
  std::string error;
  EXPECT_TRUE(replay::WriteBundle(bundle, folder.string(), error)) << error;
  return (folder / replay::kManifestFile).string();
}

// A replay drawn nowhere.
class Player final : public ReplayPlayer {
 public:
  bool SetUpRendering(RenderContext const& /*render*/) override {
    return true;
  }
  void UpdateRendering(RenderContext const& /*render*/) override {}
};

class ReplayPlayerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::filesystem::path const folder = std::filesystem::path(::testing::TempDir()) /
        ::testing::UnitTest::GetInstance()->current_test_info()->name();
    std::string error;
    scene = std::make_unique<Player>();
    ASSERT_TRUE(scene->Open(WriteTestBundle(folder), error)) << error;
    scene->SetLoop(true, [this](std::string const& event) { events.push_back(event); });
  }

  picojson::object Run(std::string const& op, picojson::object const& args = {}) {
    picojson::object result;
    EXPECT_TRUE(scene->RunCommand(op, args, result));
    return result;
  }

  std::unique_ptr<Player> scene;
  std::vector<std::string> events;
};

TEST_F(ReplayPlayerTest, DescribesThePlaylistShotsAndLayers) {
  picojson::object description;
  scene->Describe(description);
  EXPECT_NEAR(description["duration"].get<double>(), 3.5, kTolerance);
  EXPECT_EQ(description["episodes"].get<picojson::array>().size(), 2u);
  EXPECT_EQ(description["shot"].get<std::string>(), "wide");
  EXPECT_TRUE(description["loop"].get<bool>());
  picojson::object const expected{
      {"lab/goals", picojson::value(true)},
      {"lab/plan", picojson::value(true)},
      {"teleop/hands", picojson::value(true)}};
  EXPECT_EQ(description["layers"], picojson::value(expected));
  // Only the layers that a legend explains.
  picojson::array const& legend = description["legend"].get<picojson::array>();
  ASSERT_EQ(legend.size(), 1u);
  EXPECT_EQ(legend[0].get<picojson::object>().at("layer").to_str(), "lab/plan");
}

TEST_F(ReplayPlayerTest, PlaybackLoopsAtTheEnd) {
  scene->Seek(3.5 - 0.25 * scene->GetTimeStep());
  scene->Step();
  EXPECT_LT(scene->GetSimulationTime(), scene->GetTimeStep());
  EXPECT_EQ(events, std::vector<std::string>{"looped"});
}

TEST_F(ReplayPlayerTest, PlaybackWithoutLoopingStopsAtTheEndOnce) {
  scene->SetLoop(false, [this](std::string const& event) { events.push_back(event); });
  scene->Seek(3.5);
  scene->Step();
  scene->Step();
  EXPECT_NEAR(scene->GetSimulationTime(), 3.5, kTolerance);
  EXPECT_EQ(events, std::vector<std::string>{"ended"});
}

TEST_F(ReplayPlayerTest, SeekAndEpisodeMovePlayback) {
  Run("seek", {{"time", picojson::value(2.25)}});
  EXPECT_NEAR(scene->GetSimulationTime(), 2.25, kTolerance);
  Run("episode", {{"index", picojson::value(1.0)}});
  EXPECT_NEAR(scene->GetSimulationTime(), 1.5, kTolerance);
  EXPECT_EQ(Run("episode", {{"index", picojson::value(2.0)}}).count("error"), 1u);
}

TEST_F(ReplayPlayerTest, TheCameraFollowsAShotUntilThePointerMovesIt) {
  OrbitCamera camera;
  double fov = 0.0;
  ASSERT_TRUE(scene->GetDirectedCamera(camera, fov));
  EXPECT_NEAR(camera.distance, 2.0, 1e-6);
  EXPECT_NEAR(fov, 55.0, kTolerance);
  EXPECT_EQ(Run("shot", {{"name", picojson::value("close")}})["shot"].get<std::string>(), "close");
  ASSERT_TRUE(scene->GetDirectedCamera(camera, fov));
  EXPECT_NEAR(camera.distance, 0.5, 1e-6);
  EXPECT_NEAR(fov, 40.0, kTolerance);
  scene->OnCameraMoved();
  EXPECT_FALSE(scene->GetDirectedCamera(camera, fov));
  EXPECT_EQ(Run("shot", {{"name", picojson::value("top")}}).count("error"), 1u);
}

TEST_F(ReplayPlayerTest, AFollowShotTracksItsBodyWhereverPlaybackIs) {
  Run("shot", {{"name", picojson::value("follow")}});
  OrbitCamera camera;
  double fov = 0.0;
  for (double const time : {0.25, 0.75, 0.25}) {
    scene->Seek(time);
    ASSERT_TRUE(scene->GetDirectedCamera(camera, fov));
    // The box is at x = time [m]; the eye 1 m behind it along -Y.
    EXPECT_NEAR(camera.target[0], time, 1e-5);
    EXPECT_NEAR(camera.distance, 1.0, 1e-5);
  }
}

TEST_F(ReplayPlayerTest, LayersTurnOnAndOff) {
  // A layer the bundle does not have changes nothing.
  picojson::object const args{
      {"lab/goals", picojson::value(false)}, {"lab/markers", picojson::value(false)}};
  picojson::object expected{
      {"lab/goals", picojson::value(false)},
      {"lab/plan", picojson::value(true)},
      {"teleop/hands", picojson::value(true)}};
  EXPECT_EQ(Run("layers", args)["layers"], picojson::value(expected));
  EXPECT_TRUE(scene->ShowLayer("teleop/hands", false));
  EXPECT_FALSE(scene->ShowLayer("lab/markers", false));
  expected["teleop/hands"] = picojson::value(false);
  EXPECT_EQ(Run("layers")["layers"], picojson::value(expected));
}

// float, as Studio computes its grid.
constexpr double kGridTolerance = 1e-6;

void ExpectGrid(GroundGrid const& grid, GroundGrid const& expected) {
  for (int axis = 0; axis < 2; ++axis) {
    EXPECT_NEAR(grid.corner[axis], expected.corner[axis], kGridTolerance);
    EXPECT_NEAR(grid.size[axis], expected.size[axis], kGridTolerance);
    EXPECT_NEAR(grid.fineLo[axis], expected.fineLo[axis], kGridTolerance);
    EXPECT_NEAR(grid.fineHi[axis], expected.fineHi[axis], kGridTolerance);
  }
  EXPECT_NEAR(grid.radius, expected.radius, kGridTolerance);
}

TEST_F(ReplayPlayerTest, ShowSwitchesBetweenRenderModelsCollisionMeshesAndBoth) {
  picojson::object description;
  scene->Describe(description);
  EXPECT_EQ(description["show"].to_str(), "render");
  for (char const* mode : {"collision", "both", "render"}) {
    EXPECT_EQ(Run("show", {{"mode", picojson::value(mode)}})["show"].to_str(), mode);
  }
  picojson::object const refused = Run("show", {{"mode", picojson::value("wireframe")}});
  EXPECT_TRUE(refused.contains("error"));
  EXPECT_EQ(refused.at("show").to_str(), "render");
  EXPECT_TRUE(scene->SetShow("collision"));
  EXPECT_FALSE(scene->SetShow("visual"));
  scene->Describe(description);
  EXPECT_EQ(description["show"].to_str(), "collision");
}

TEST(CollisionColorTest, AColorIsStudiosForTheSameKey) {
  // Studio's HashStringToColor: ImHashStr (CRC-32, as zlib's crc32 computes it) as RGB bytes.
  // crc32("world/cube") = 0x17e893a3, crc32("assets/bots/x.mochi.h5") = 0xcaac048e.
  auto const expectBytes = [](filament::math::float3 const& color, float r, float g, float b) {
    EXPECT_FLOAT_EQ(color.x * 255.0f, r);
    EXPECT_FLOAT_EQ(color.y * 255.0f, g);
    EXPECT_FLOAT_EQ(color.z * 255.0f, b);
  };
  expectBytes(CollisionColor("world/cube"), 0xa3, 0x93, 0xe8);
  expectBytes(CollisionColor("assets/bots/x.mochi.h5"), 0x8e, 0x04, 0xac);
}

TEST(CollisionColorTest, EdgesAreHalfAUnitOfValueLighterOrDarker) {
  filament::math::float3 const dark = CollisionEdgeColor({0.2f, 0.1f, 0.0f});
  EXPECT_FLOAT_EQ(dark.x, 0.7f);
  EXPECT_FLOAT_EQ(dark.y, 0.35f);
  filament::math::float3 const light = CollisionEdgeColor({0.8f, 0.4f, 0.0f});
  EXPECT_FLOAT_EQ(light.x, 0.3f);
  EXPECT_FLOAT_EQ(light.y, 0.15f);
}

TEST(GroundGridTest, ASmallObjectGetsTheSmallestSquareFinelyLinedThroughout) {
  // A 6 cm cube at the origin.
  float const lo[2] = {-0.03f, -0.03f};
  float const hi[2] = {0.03f, 0.03f};
  ExpectGrid(
      FitGroundGrid(lo, hi, 0.06f, 1.0f),
      {.corner = {-0.5f, -0.5f},
       .size = {1.0f, 1.0f},
       .fineLo = {-0.5f, -0.5f},
       .fineHi = {0.5f, 0.5f},
       .radius = 0.0005f});
}

TEST(GroundGridTest, ATableScenesGridReachesAMetrePastItInWholeMetres) {
  // A 2 m by 1 m scene; fine lines a metre past it, and the thickest lines.
  float const lo[2] = {-1.0f, -0.5f};
  float const hi[2] = {1.0f, 0.5f};
  ExpectGrid(
      FitGroundGrid(lo, hi, 2.0f, 1.0f),
      {.corner = {-2.0f, -2.0f},
       .size = {4.0f, 4.0f},
       .fineLo = {-2.0f, -1.5f},
       .fineHi = {2.0f, 1.5f},
       .radius = 0.0015f});
}

TEST(GroundGridTest, TheGridIsAtMostTwelveMetresWide) {
  float const lo[2] = {0.0f, 0.0f};
  float const hi[2] = {30.0f, 1.0f};
  GroundGrid const grid = FitGroundGrid(lo, hi, 30.0f, 1.0f);
  EXPECT_NEAR(grid.size[0], 12.0f, kGridTolerance);
}

// The offsets of @p grid's lines along X, its metre lines or its fine ones.
std::vector<float> Offsets(GroundGrid const& grid, float spacing, bool metre) {
  std::vector<float> offsets;
  for (GridLine const& line : GetGridLines(grid, spacing)) {
    if (line.axis == 0 && line.metre == metre) {
      offsets.push_back(line.offset);
    }
  }
  return offsets;
}

void ExpectOffsets(std::vector<float> const& offsets, std::vector<float> const& expected) {
  ASSERT_EQ(offsets.size(), expected.size());
  for (size_t i = 0; i < offsets.size(); ++i) {
    EXPECT_NEAR(offsets[i], expected[i], kGridTolerance);
  }
}

TEST(GroundGridTest, MetreLinesFallOnEveryWholeMetreWhateverTheSpacingAndCorner) {
  // A half-metre corner and a spacing that does not divide a metre.
  GroundGrid const grid{
      .corner = {-0.5f, -0.5f},
      .size = {2.0f, 2.0f},
      .fineLo = {-0.5f, -0.5f},
      .fineHi = {1.5f, 1.5f}};

  ExpectOffsets(Offsets(grid, 0.3f, true), {0.0f, 1.0f});
  // Every 0.3 m from the corner, but not on the metre line at 1 m.
  ExpectOffsets(Offsets(grid, 0.3f, false), {-0.5f, -0.2f, 0.1f, 0.4f, 0.7f, 1.3f});
}

TEST(GroundGridTest, FineLinesNearButNotOnAMetreLineAreDrawn) {
  GroundGrid const grid{
      .corner = {0.0f, 0.0f}, .size = {5.0f, 5.0f}, .fineLo = {0.0f, 0.0f}, .fineHi = {5.0f, 5.0f}};

  // Every 2.5 m, but not on the metre lines at 0 and 5 m.
  ExpectOffsets(Offsets(grid, 2.5f, false), {2.5f});
}

TEST(GroundGridTest, FineLinesFarFromTheCornerAreDrawn) {
  // Fine lines only along the far side of a 12 m grid, over 1,024 spacings from its corner.
  GroundGrid const grid{
      .corner = {-6.0f, -6.0f},
      .size = {12.0f, 12.0f},
      .fineLo = {5.0f, 5.0f},
      .fineHi = {6.0f, 6.0f}};

  // From 5 to 6 m every centimetre, but not on the metre lines at 5 and 6 m.
  EXPECT_EQ(Offsets(grid, 0.01f, false).size(), 99U);
}

TEST(GroundGridTest, AGridFarFromTheOriginHasItsMetreLines) {
  // Where a float stepped by 1 m would stop moving.
  GroundGrid const grid{
      .corner = {1e8f, 1e8f}, .size = {12.0f, 12.0f}, .fineLo = {0, 0}, .fineHi = {0, 0}};

  std::vector<float> const metres = Offsets(grid, 0.1f, true);
  EXPECT_GE(metres.size(), 1U);
  EXPECT_LE(metres.size(), 1024U);
}

} // namespace
} // namespace superdex::web
