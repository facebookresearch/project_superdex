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

#include <superdex_replay/bundle.h>

#include <gtest/gtest.h>

#include <fstream>
#include <iterator>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace superdex::replay {
namespace {

using mochi::operator""_r;

constexpr double kTolerance = 1e-5;

// A new folder per test, removed after it.
class TestFolder {
 public:
  TestFolder() {
    auto const suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    _path = std::filesystem::temp_directory_path() /
        ("superdex_replay_bundle_test_" + std::to_string(suffix) + "_" +
         std::to_string(std::random_device{}()));
    std::filesystem::create_directories(_path);
  }
  ~TestFolder() {
    std::error_code ignored;
    std::filesystem::remove_all(_path, ignored);
  }
  [[nodiscard]] std::string Path() const {
    return _path.string();
  }

 private:
  std::filesystem::path _path;
};

// Equal poses: q and -q are the same rotation.
void ExpectNear(mochi::TransformRT const& a, mochi::TransformRT const& b) {
  for (int k = 0; k < 3; ++k) {
    EXPECT_NEAR(a.GetTranslation()[k], b.GetTranslation()[k], kTolerance);
  }
  double dot = 0.0;
  for (int k = 0; k < 4; ++k) {
    dot += double{a.GetRotation().data[k]} * b.GetRotation().data[k];
  }
  EXPECT_NEAR(std::abs(dot), 1.0, kTolerance);
}

mochi::TransformRT At(double x, double yawRad = 0.0) {
  auto const h = static_cast<mochi::real>(0.5 * yawRad);
  return mochi::TransformRT(
      mochi::Quaternion{0_r, 0_r, std::sin(h), std::cos(h)},
      mochi::Real3{static_cast<mochi::real>(x), 0_r, 0_r});
}

// Two episodes of one moving body: the first moves from x = 0 to 1 m in 1 s and turns a quarter
// turn about Z, the second stands at x = 5 m for 2 s. A static body and a goal's ghost come along.
Bundle MakeBundle() {
  Bundle bundle;
  Body moving;
  moving.id = "box";
  moving.track = 0;
  moving.visual.tier = Tier::Mesh;
  moving.collision = "assets/fedcba9876543210.f32";
  Body fixed;
  fixed.id = "table";
  fixed.isStatic = true;
  fixed.staticPose = At(-2.0, 0.3);
  fixed.visual.tier = Tier::Model;
  fixed.visual.asset = "assets/0123456789abcdef.glb";
  fixed.visual.bodyFromModel = At(0.25, 0.1);
  fixed.visual.scale = {2_r, 2_r, 0.5_r};
  Body goal;
  goal.id = "lab/goals/goal.target";
  goal.layer = "lab/goals";
  goal.isStatic = true;
  goal.visual = moving.visual;
  goal.collision = moving.collision;
  fixed.collisionSkin.asset = "assets/aaaaaaaaaaaaaaaa.skin";
  fixed.collisionSkin.bones = {{0, At(0.5, 0.0)}, {-1, At(0.0, 0.0)}};
  bundle.bodies = {moving, fixed, goal};
  bundle.numTracks = 1;
  Shot fixedShot;
  fixedShot.name = "wide";
  fixedShot.eye = {1_r, 2_r, 3_r};
  fixedShot.fovDeg = 40.0;
  Shot follow;
  follow.name = "close";
  follow.follow = Follow{"box", {0_r, -1_r, 0.5_r}, 0.25};
  bundle.shots = {fixedShot, follow};
  bundle.stage.groundHeight = -0.25;
  bundle.stage.lo = {-1_r, -2_r, -0.25_r};
  bundle.stage.hi = {1_r, 2_r, 1.5_r};
  bundle.stage.pedestals = {{{1_r, 2_r, 3_r}, {0.1_r, 0.1_r, 0.7_r}}};
  std::vector<mochi::TransformRT> const samples = {
      At(0.0), At(0.5, 0.25 * M_PI), At(1.0, 0.5 * M_PI), At(5.0), At(5.0)};
  bundle.times = {0.0, 0.5, 1.0, 0.0, 2.0};
  for (mochi::TransformRT const& pose : samples) {
    float values[kPoseFloats];
    PoseToFloats(pose, values);
    bundle.poses.insert(bundle.poses.end(), values, values + kPoseFloats);
  }
  bundle.episodes = {
      {"a", "success", 0, 3, 0.0},
      {"b", "time_limit", 3, 2, 1.5},
  };
  return bundle;
}

mochi::TransformRT PoseAt(Bundle const& bundle, double time, int body = 0) {
  std::vector<mochi::TransformRT> poses;
  GetBodyPoses(bundle, Locate(bundle, time), poses);
  return poses[body];
}

TEST(ReplayBundleTest, TheDurationIsTheEpisodesWithAHoldBetweenThem) {
  EXPECT_NEAR(GetDuration(MakeBundle()), 1.0 + 0.5 + 2.0, kTolerance);
}

TEST(ReplayBundleTest, PositionsBlendLinearlyAndRotationsSphericallyWithinAnEpisode) {
  mochi::TransformRT const pose = PoseAt(MakeBundle(), 0.75);
  EXPECT_NEAR(pose.GetTranslation()[0], 0.75, kTolerance);
  // Halfway between an eighth and a quarter turn: three sixteenths of a turn.
  mochi::TransformRT const expected = At(0.75, 0.375 * M_PI);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(pose.GetRotation().data[i], expected.GetRotation().data[i], kTolerance);
  }
}

TEST(ReplayBundleTest, AnEpisodeHoldsItsLastPoseThenTheNextCutsIn) {
  Bundle const bundle = MakeBundle();
  EXPECT_NEAR(PoseAt(bundle, 1.25).GetTranslation()[0], 1.0, kTolerance);
  EXPECT_NEAR(PoseAt(bundle, 1.5).GetTranslation()[0], 5.0, kTolerance);
  EXPECT_EQ(Locate(bundle, 1.25).episode, 0);
  EXPECT_EQ(Locate(bundle, 1.5).episode, 1);
}

TEST(ReplayBundleTest, StaticBodiesKeepTheirPose) {
  EXPECT_NEAR(PoseAt(MakeBundle(), 2.0, 1).GetTranslation()[0], -2.0, kTolerance);
}

TEST(ReplayBundleTest, AFollowShotTargetsItsBodysMeanPositionOverItsWindow) {
  Bundle bundle = MakeBundle();
  Shot shot;
  shot.follow = Follow{"box", {0_r, -1_r, 0.5_r}, 0.25};
  // The body moves at a constant speed over the window, so its mean is where it is at its middle.
  Camera const camera = EvaluateShot(bundle, shot, 0.5);
  EXPECT_NEAR(camera.target[0], 0.5, 1e-3);
  EXPECT_NEAR(camera.eye[1], -1.0, kTolerance);
}

TEST(ReplayBundleTest, RotationsBlendAlongTheShorterArcWhateverTheirSign) {
  Bundle bundle = MakeBundle();
  // The second sample's rotation, negated: the same rotation.
  for (int i = 3; i < kPoseFloats; ++i) {
    bundle.poses[kPoseFloats + i] = -bundle.poses[kPoseFloats + i];
  }
  ExpectNear(PoseAt(bundle, 0.75), PoseAt(MakeBundle(), 0.75));
}

TEST(ReplayBundleTest, ABodyFasterThanTheCutSpeedJumps) {
  Bundle bundle = MakeBundle();
  // Placed 1 m away within the sample's 0.5 s, faster than kCutSpeed allows for a motion.
  bundle.poses[2 * kPoseFloats] = static_cast<float>(0.5 + 0.5 * kCutSpeed + 1.0);
  EXPECT_NEAR(PoseAt(bundle, 0.6).GetTranslation()[0], 0.5, kTolerance);
  EXPECT_NEAR(PoseAt(bundle, 0.9).GetTranslation()[0], 0.5 + 0.5 * kCutSpeed + 1.0, kTolerance);
}

TEST(ReplayBundleTest, ABundleReadsBackAsWritten) {
  Bundle bundle = MakeBundle();
  TestFolder folder;
  std::string error;
  ASSERT_TRUE(WriteBundle(bundle, folder.Path(), error)) << error;
  Bundle read;
  ASSERT_TRUE(ReadBundle(folder.Path() + "/" + kManifestFile, read, error)) << error;
  EXPECT_EQ(read.bodies.size(), bundle.bodies.size());
  EXPECT_EQ(read.episodes.size(), bundle.episodes.size());
  EXPECT_EQ(read.poses, bundle.poses);
  EXPECT_EQ(read.times, bundle.times);
  EXPECT_NEAR(GetDuration(read), GetDuration(bundle), kTolerance);
  EXPECT_NEAR(PoseAt(read, 0.75).GetTranslation()[0], 0.75, kTolerance);
  // The static body's pose and visual.
  ExpectNear(read.bodies[1].staticPose, bundle.bodies[1].staticPose);
  EXPECT_EQ(read.bodies[1].visual.tier, Tier::Model);
  EXPECT_EQ(read.bodies[1].visual.asset, bundle.bodies[1].visual.asset);
  ExpectNear(read.bodies[1].visual.bodyFromModel, bundle.bodies[1].visual.bodyFromModel);
  EXPECT_FLOAT_EQ(read.bodies[1].visual.scale[2], 0.5f);
  EXPECT_EQ(read.bodies[0].visual.tier, Tier::Mesh);
  EXPECT_EQ(read.bodies[0].collision, bundle.bodies[0].collision);
  EXPECT_EQ(read.bodies[1].collision, "");
  EXPECT_EQ(read.bodies[1].collisionSkin.asset, "assets/aaaaaaaaaaaaaaaa.skin");
  ASSERT_EQ(read.bodies[1].collisionSkin.bones.size(), 2u);
  EXPECT_EQ(read.bodies[1].collisionSkin.bones[1].body, -1);
  ExpectNear(read.bodies[1].collisionSkin.bones[0].frameFromBoneRest, At(0.5, 0.0));
  // The overlay.
  EXPECT_EQ(read.bodies[2].layer, "lab/goals");
  EXPECT_EQ(read.bodies[2].visual.tier, Tier::Mesh);
  EXPECT_EQ(read.bodies[0].layer, "");
  // The shots.
  ASSERT_EQ(read.shots.size(), 2u);
  EXPECT_FLOAT_EQ(read.shots[0].eye[2], 3.0f);
  EXPECT_DOUBLE_EQ(read.shots[0].fovDeg, 40.0);
  ASSERT_TRUE(read.shots[1].follow.has_value());
  EXPECT_EQ(read.shots[1].follow->actor, "box");
  EXPECT_DOUBLE_EQ(read.shots[1].follow->smoothing, 0.25);
  EXPECT_FALSE(read.shots[0].follow.has_value());
  // The stage.
  EXPECT_DOUBLE_EQ(read.stage.groundHeight, -0.25);
  EXPECT_FLOAT_EQ(read.stage.lo[1], -2.0f);
  EXPECT_FLOAT_EQ(read.stage.hi[2], 1.5f);
  ASSERT_EQ(read.stage.pedestals.size(), 1u);
  EXPECT_FLOAT_EQ(read.stage.pedestals[0].size[2], 0.7f);
}

// A bundle drawn in a room: the room adds a body, hides the table and moves the ground; the
// "scene" option none undoes all three from the stage's sceneBase.
TEST(ReplayBundleTest, TheSceneOptionNoneDrawsARoomBundleAsItWasWithoutTheRoom) {
  Bundle const plain = MakeBundle();
  Bundle room = plain;
  Body wall;
  wall.id = "render_scene.room/wall";
  wall.isStatic = true;
  wall.visual.tier = Tier::Model;
  wall.visual.asset = "assets/1111111111111111.glb";
  room.bodies.push_back(wall);
  room.bodies[1].visual = Visual{}; // the table, which a prop replaces
  room.stage.groundHeight = -0.9;
  room.stage.pedestals.clear();
  room.stage.renderScene = "room";
  room.stage.sceneBase = SceneBase{
      .groundHeight = plain.stage.groundHeight,
      .pedestals = plain.stage.pedestals,
      .hidden = {{.body = "table", .visual = plain.bodies[1].visual}}};
  Bundle kept = room;
  Bundle bare = room;

  bool const keptStripped = ApplySceneOption(kept, "auto") || ApplySceneOption(kept, "room");
  bool const bareStripped = ApplySceneOption(bare, "none");

  EXPECT_FALSE(keptStripped);
  EXPECT_EQ(kept.bodies.size(), room.bodies.size());
  EXPECT_TRUE(bareStripped);
  ASSERT_EQ(bare.bodies.size(), plain.bodies.size());
  for (size_t i = 0; i < plain.bodies.size(); ++i) {
    EXPECT_EQ(bare.bodies[i].id, plain.bodies[i].id);
    EXPECT_EQ(bare.bodies[i].visual.tier, plain.bodies[i].visual.tier);
    EXPECT_EQ(bare.bodies[i].visual.asset, plain.bodies[i].visual.asset);
  }
  EXPECT_DOUBLE_EQ(bare.stage.groundHeight, plain.stage.groundHeight);
  EXPECT_EQ(bare.stage.pedestals.size(), plain.stage.pedestals.size());
  EXPECT_EQ(bare.stage.renderScene, "");
  EXPECT_FALSE(bare.stage.sceneBase.has_value());
}

// A bundle without a scene writes no sceneBase, so its manifest is unchanged, and one with a scene
// reads its sceneBase back.
TEST(ReplayBundleTest, OnlyARoomBundlesManifestHoldsASceneBase) {
  Bundle plain = MakeBundle();
  Bundle room = MakeBundle();
  room.stage.renderScene = "room";
  room.stage.sceneBase = SceneBase{.groundHeight = 0.5, .hidden = {{.body = "table"}}};
  TestFolder plainFolder;
  TestFolder roomFolder;
  std::string error;
  ASSERT_TRUE(WriteBundle(plain, plainFolder.Path(), error)) << error;
  ASSERT_TRUE(WriteBundle(room, roomFolder.Path(), error)) << error;
  std::ifstream in(plainFolder.Path() + "/" + kManifestFile);
  std::string const manifest(
      (std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Bundle read;

  ASSERT_TRUE(ReadBundle(roomFolder.Path() + "/" + kManifestFile, read, error)) << error;

  EXPECT_EQ(manifest.find("sceneBase"), std::string::npos);
  ASSERT_TRUE(read.stage.sceneBase.has_value());
  EXPECT_DOUBLE_EQ(read.stage.sceneBase->groundHeight, 0.5);
  ASSERT_EQ(read.stage.sceneBase->hidden.size(), 1u);
  EXPECT_EQ(read.stage.sceneBase->hidden[0].body, "table");
}

TEST(ReplayBundleTest, ASkinnedMeshReadsBackAsWritten) {
  TestFolder folder;
  SkinnedMesh mesh;
  mesh.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  mesh.indices = {0, 1, 2};
  mesh.bones = {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
  mesh.weights = {0.5f, 0.5f, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
  std::string const path = folder.Path() + "/mesh.skin";
  std::vector<char> const bytes = SkinnedMeshToBytes(mesh);
  std::FILE* file = std::fopen(path.c_str(), "wb");
  std::fwrite(bytes.data(), 1, bytes.size(), file);
  std::fclose(file);
  SkinnedMesh read;
  ASSERT_TRUE(ReadSkinnedMesh(path, read));
  EXPECT_EQ(read.positions, mesh.positions);
  EXPECT_EQ(read.indices, mesh.indices);
  EXPECT_EQ(read.bones, mesh.bones);
  EXPECT_EQ(read.weights, mesh.weights);
  // A truncated file is refused.
  file = std::fopen(path.c_str(), "wb");
  std::fwrite(bytes.data(), 1, bytes.size() - 4, file);
  std::fclose(file);
  EXPECT_FALSE(ReadSkinnedMesh(path, read));
}

// One vertex of a surface over MakeBundle's samples: keyframes at x = 0 m and 2 m at the first
// episode's first and last samples, and at 1 m at the second episode's first.
DeformingSurface MakeSurface() {
  DeformingSurface surface;
  surface.extent = {2_r, 0_r, 0_r};
  surface.indices = {0, 0, 0};
  surface.samples = {0, 2, 3};
  uint16_t constexpr kEnd = std::numeric_limits<uint16_t>::max();
  surface.positions = {0, 0, 0, kEnd, 0, 0, kEnd / 2 + 1, 0, 0};
  return surface;
}

float SurfaceXAt(Bundle const& bundle, DeformingSurface const& surface, double time) {
  std::vector<mochi::real> positions;
  GetSurfacePositions(bundle, surface, Locate(bundle, time), positions);
  return positions[0];
}

TEST(ReplayBundleTest, ASurfaceBlendsBetweenItsKeyframesByTimeAndHoldsItsEpisodesLast) {
  Bundle const bundle = MakeBundle();
  DeformingSurface const surface = MakeSurface();
  // Between the first episode's keyframes 1 s apart, across a sample without one.
  EXPECT_NEAR(SurfaceXAt(bundle, surface, 0.25), 0.5, kTolerance);
  EXPECT_NEAR(SurfaceXAt(bundle, surface, 0.75), 1.5, kTolerance);
  // The second episode's only keyframe holds, and the first episode's does not carry over.
  EXPECT_NEAR(SurfaceXAt(bundle, surface, 2.5), 1.0, 1e-4);
}

TEST(ReplayBundleTest, ADeformingSurfaceReadsBackAsWritten) {
  TestFolder folder;
  DeformingSurface const surface = MakeSurface();
  std::string const path = folder.Path() + "/pad.surface";
  std::vector<char> const bytes = DeformingSurfaceToBytes(surface);
  std::FILE* file = std::fopen(path.c_str(), "wb");
  std::fwrite(bytes.data(), 1, bytes.size(), file);
  std::fclose(file);
  DeformingSurface read;
  size_t const numSamples = surface.samples.back() + 1;
  ASSERT_TRUE(ReadDeformingSurface(path, numSamples, read));
  EXPECT_EQ(read.extent, surface.extent);
  EXPECT_EQ(read.indices, surface.indices);
  EXPECT_EQ(read.samples, surface.samples);
  EXPECT_EQ(read.positions, surface.positions);
  // A truncated file is refused.
  file = std::fopen(path.c_str(), "wb");
  std::fwrite(bytes.data(), 1, bytes.size() - 2, file);
  std::fclose(file);
  EXPECT_FALSE(ReadDeformingSurface(path, numSamples, read));
}

TEST(ReplayBundleTest, ASurfaceWithAKeyframePastTheBundlesSamplesIsRefused) {
  TestFolder folder;
  DeformingSurface const surface = MakeSurface();
  std::string const path = folder.Path() + "/pad.surface";
  std::vector<char> const bytes = DeformingSurfaceToBytes(surface);
  std::FILE* file = std::fopen(path.c_str(), "wb");
  std::fwrite(bytes.data(), 1, bytes.size(), file);
  std::fclose(file);
  // Its last keyframe is sample 3, which a bundle of 3 samples does not have.
  DeformingSurface read;
  EXPECT_FALSE(ReadDeformingSurface(path, 3, read));
  EXPECT_TRUE(ReadDeformingSurface(path, 4, read));
}

TEST(ReplayBundleTest, ACorruptSurfaceIsRefused) {
  TestFolder folder;
  std::string const path = folder.Path() + "/pad.surface";
  auto const refused = [&path](DeformingSurface const& surface) {
    std::vector<char> const bytes = DeformingSurfaceToBytes(surface);
    std::FILE* file = std::fopen(path.c_str(), "wb");
    std::fwrite(bytes.data(), 1, bytes.size(), file);
    std::fclose(file);
    DeformingSurface read;
    return !ReadDeformingSurface(path, 4, read);
  };
  EXPECT_FALSE(refused(MakeSurface()));
  // No vertices or triangles, with one keyframe.
  DeformingSurface empty;
  empty.samples = {0};
  EXPECT_TRUE(refused(empty));
  // Two keyframes at one sample.
  DeformingSurface repeated = MakeSurface();
  repeated.samples = {0, 2, 2};
  EXPECT_TRUE(refused(repeated));
  // A box that is not finite, or turned inside out.
  DeformingSurface notFinite = MakeSurface();
  notFinite.lo[1] = std::numeric_limits<mochi::real>::quiet_NaN();
  EXPECT_TRUE(refused(notFinite));
  DeformingSurface insideOut = MakeSurface();
  insideOut.extent[0] = -2_r;
  EXPECT_TRUE(refused(insideOut));
}

TEST(ReplayBundleTest, ASkinNamingABodyTheBundleLacksIsRefused) {
  Bundle bundle = MakeBundle();
  bundle.bodies[1].visual.tier = Tier::Skin;
  bundle.bodies[1].visual.bones = {{3, mochi::TransformRT::Identity()}};
  TestFolder folder;
  std::string error;
  ASSERT_TRUE(WriteBundle(bundle, folder.Path(), error)) << error;
  Bundle read;
  EXPECT_FALSE(ReadBundle(folder.Path() + "/" + kManifestFile, read, error));
  EXPECT_NE(error.find("skin"), std::string::npos) << error;
}

TEST(ReplayBundleTest, AnEpisodeWhoseTimesGoBackIsRefused) {
  Bundle bundle = MakeBundle();
  std::swap(bundle.times[0], bundle.times[1]);
  TestFolder folder;
  std::string error;
  ASSERT_TRUE(WriteBundle(bundle, folder.Path(), error)) << error;
  Bundle read;
  EXPECT_FALSE(ReadBundle(folder.Path() + "/" + kManifestFile, read, error));
  EXPECT_NE(error.find("go back"), std::string::npos) << error;
}

TEST(ReplayBundleTest, ABundleWithoutEpisodesIsRefused) {
  Bundle bundle = MakeBundle();
  bundle.episodes.clear();
  TestFolder folder;
  std::string error;
  ASSERT_TRUE(WriteBundle(bundle, folder.Path(), error)) << error;
  Bundle read;
  EXPECT_FALSE(ReadBundle(folder.Path() + "/" + kManifestFile, read, error));
  EXPECT_NE(error.find("no episodes"), std::string::npos) << error;
}

TEST(ReplayBundleTest, AManifestOfAnotherFormatIsRefused) {
  TestFolder folder;
  {
    std::FILE* file = std::fopen((folder.Path() + "/manifest.json").c_str(), "w");
    std::fputs(R"({"format": "something.else/1"})", file);
    std::fclose(file);
  }
  Bundle read;
  std::string error;
  EXPECT_FALSE(ReadBundle(folder.Path() + "/manifest.json", read, error));
  EXPECT_NE(error.find("superdex.replay.bundle/0"), std::string::npos);
}

TEST(ReplayBundleTest, AManifestFieldOfTheWrongTypeIsRefusedNamingIt) {
  TestFolder folder;
  {
    std::FILE* file = std::fopen((folder.Path() + "/manifest.json").c_str(), "w");
    std::fputs(R"({"format": "superdex.replay.bundle/0", "numTracks": "two"})", file);
    std::fclose(file);
  }
  Bundle read;
  std::string error;
  EXPECT_FALSE(ReadBundle(folder.Path() + "/manifest.json", read, error));
  EXPECT_NE(error.find("numTracks"), std::string::npos) << error;
}

TEST(ReplayBundleTest, TheSuperdexRootIsTheOutermostFolderWithAMarkedAssetsFolder) {
  TestFolder folder;
  namespace fs = std::filesystem;
  // A SuperDex folder whose assets hold another tree with assets of its own (as T5's mochi env).
  fs::path const root = fs::path(folder.Path()) / "superdex";
  fs::path const nested = root / "assets/tasks/env";
  for (fs::path const& marked : {root / "assets/tasks", nested / "assets/bots"}) {
    fs::create_directories(marked);
    std::fclose(std::fopen((marked / ".superdex_root").string().c_str(), "w"));
  }
  fs::path const cwd = fs::current_path();
  fs::current_path(nested);
  std::string const found = FindSuperdexRoot("");
  fs::current_path(cwd);
  EXPECT_EQ(fs::path(found), root);
  EXPECT_EQ(FindSuperdexRoot("/given"), "/given");
}

TEST(ReplayBundleTest, FromTheMonorepoRootTheSuperdexRootIsItsSuperdexFolder) {
  if (*kSuperdexInCheckout == '\0') {
    GTEST_SKIP() << "this build defines no SuperDex folder below a monorepo root";
  }
  TestFolder folder;
  namespace fs = std::filesystem;
  fs::path const checkout = fs::path(folder.Path()) / "monorepo";
  fs::path const superdex = checkout / kSuperdexInCheckout;
  fs::create_directories(superdex / "assets/bots");
  std::fclose(std::fopen((superdex / "assets/bots/.superdex_root").string().c_str(), "w"));
  fs::path const cwd = fs::current_path();
  fs::current_path(checkout);
  std::string const found = FindSuperdexRoot("");
  fs::current_path(cwd);
  EXPECT_EQ(fs::path(found), superdex);
}

} // namespace
} // namespace superdex::replay
