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

#include <superdex_replay/exporter.h>

#include <superdex_recorder/recorder.h>
#include <superdex_recorder/series.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace superdex::replay {
namespace {

using mochi::operator""_r;

namespace fs = std::filesystem;
namespace rec = superdex::recorder;

// A new folder per test, removed after it.
class TestFolder {
 public:
  TestFolder() {
    auto const suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    _path = fs::temp_directory_path() /
        ("superdex_replay_exporter_test_" + std::to_string(suffix) + "_" +
         std::to_string(std::random_device{}()));
    fs::create_directories(_path);
  }
  ~TestFolder() {
    std::error_code ignored;
    fs::remove_all(_path, ignored);
  }
  [[nodiscard]] fs::path const& Path() const {
    return _path;
  }

 private:
  fs::path _path;
};

using Pose = std::array<float, 7>;

Pose At(float x, float y, float z) {
  return {x, y, z, 0.0f, 0.0f, 0.0f, 1.0f};
}

// A recorded entity as PhysicsRecorder writes it: its pose relative to its parent entity per frame,
// its collision mesh, its render model, a link's name, an articulated actor's runtime name, or the
// world/ entity it draws as an overlay. An actor's skin (bound to link names) and hidden links are
// its robot's, as RoboticsRecorder writes them.
struct FakeEntity {
  std::string path;
  std::vector<Pose> poses;
  std::vector<float> mesh;
  std::optional<std::string> model;
  std::string linkName;
  std::string runtimeName;
  std::string skin;
  std::vector<std::string> bones;
  std::vector<std::string> hiddenLinks;
  std::string overlayOf;
  // A skinned collision mesh's bones (see Record).
  std::vector<std::string> skinCollisionBones;
};

FakeEntity Entity(std::string path, std::vector<Pose> poses, std::vector<float> mesh = {}) {
  FakeEntity entity;
  entity.path = std::move(path);
  entity.poses = std::move(poses);
  entity.mesh = std::move(mesh);
  return entity;
}

// A triangle soup spanning a box from @p lo to @p hi: three triangles of its corners.
std::vector<float> Box(std::array<float, 3> const& lo, std::array<float, 3> const& hi) {
  std::vector<float> mesh;
  for (int c = 0; c < 9; ++c) {
    for (int k = 0; k < 3; ++k) {
      mesh.push_back((c >> k) & 1 ? hi[k] : lo[k]);
    }
  }
  return mesh;
}

rec::ComponentField Field(char const* archetype, char const* component) {
  return {archetype, component};
}

// Records one episode: a pose row per frame, 0.1 s apart, with @p gravity [m/s^2].
fs::path Record(
    fs::path const& folder,
    std::vector<FakeEntity> const& entities,
    std::array<double, 3> const& gravity = {0.0, 0.0, -9.81}) {
  rec::Recorder recorder{{.outputDirectory = folder}};
  mochi::Error error;
  auto episode = recorder.BeginEpisode({}, error);
  EXPECT_NE(episode, nullptr) << error.ToString();
  episode->WriteConstantScalars(
      "data/physics/frames",
      Field("superdex.archetypes.PhysicsFrame", "superdex.physics.gravity_xyz"),
      mochi::MakeConstSpan(gravity),
      error);
  std::vector<rec::TransformSeries*> series;
  for (FakeEntity const& e : entities) {
    series.push_back(episode->CreateTransformSeries(e.path, error));
    if (!e.mesh.empty()) {
      std::vector<uint32_t> triangles(e.mesh.size() / 9 * 3);
      for (size_t i = 0; i < triangles.size(); ++i) {
        triangles[i] = static_cast<uint32_t>(i);
      }
      episode->WriteMesh(
          e.path,
          mochi::MakeConstSpan(e.mesh),
          mochi::MakeConstSpan(triangles),
          {255, 255, 255, 255},
          error);
    }
    if (e.model.has_value()) {
      auto const model = Field("superdex.archetypes.RenderModel", "superdex.render.model_file");
      episode->WriteConstantText(e.path, model, *e.model, error);
      std::array<double, 3> const translation{0.0, 0.0, 0.01};
      std::array<double, 3> const scale{2.0, 2.0, 2.0};
      episode->WriteConstantScalars(
          e.path,
          Field("superdex.archetypes.RenderModel", "superdex.render.model_translation_xyz"),
          mochi::MakeConstSpan(translation),
          error);
      episode->WriteConstantScalars(
          e.path,
          Field("superdex.archetypes.RenderModel", "superdex.render.model_scale_xyz"),
          mochi::MakeConstSpan(scale),
          error);
    }
    if (!e.linkName.empty()) {
      episode->WriteConstantText(
          e.path,
          Field("superdex.archetypes.Link", "superdex.physics.link_name"),
          e.linkName,
          error);
    }
    if (!e.runtimeName.empty()) {
      auto const actor = [](char const* component) {
        return Field("superdex.archetypes.PhysicsActor", component);
      };
      std::string const data = "data/physics/actors/" + e.path.substr(std::string("world/").size());
      episode->WriteConstantText(data, actor("superdex.physics.actor_type"), "articulated", error);
      episode->WriteConstantText(
          data, actor("superdex.physics.runtime_name"), e.runtimeName, error);
    }
    std::string const robot = "data/robotics/robots/" + e.runtimeName;
    if (!e.hiddenLinks.empty()) {
      episode->WriteConstantText(
          robot,
          Field("superdex.archetypes.Robot", "superdex.robotics.robot_id"),
          e.runtimeName,
          error);
      episode->WriteConstantTexts(
          robot,
          Field("superdex.archetypes.RobotRender", "superdex.render.hidden_links"),
          e.hiddenLinks,
          error);
    }
    if (!e.skin.empty()) {
      auto const skin = [](char const* component) {
        return Field("superdex.archetypes.RenderSkin", component);
      };
      std::vector<double> const t(3 * e.bones.size(), 0.0);
      std::vector<double> q;
      for (size_t i = 0; i < e.bones.size(); ++i) {
        q.insert(q.end(), {0.0, 0.0, 0.0, 1.0});
      }
      episode->WriteConstantText(robot, skin("superdex.render.skin_file"), e.skin, error);
      episode->WriteConstantTexts(robot, skin("superdex.render.skin_bones"), e.bones, error);
      episode->WriteConstantScalars(
          robot,
          skin("superdex.render.skin_bone_translations_xyz"),
          mochi::MakeConstSpan(t),
          error);
      episode->WriteConstantScalars(
          robot,
          skin("superdex.render.skin_bone_quaternions_xyzw"),
          mochi::MakeConstSpan(q),
          error);
    }
    if (!e.skinCollisionBones.empty()) {
      // Two triangles over four vertices; each vertex has five bone slots, weights 0.1, 0.4, 0.1,
      // 0.3 and 0.1 on bones 0, 1, 0, 1 and 0; bone b rests at x = b m.
      auto const skin = [](char const* component) {
        return Field("superdex.archetypes.ArticulatedSkin", component);
      };
      std::vector<double> positions = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
      std::vector<uint32_t> const triangles = {0, 1, 2, 0, 2, 3};
      std::vector<uint32_t> bones;
      std::vector<double> weights;
      for (int v = 0; v < 4; ++v) {
        bones.insert(bones.end(), {0, 1, 0, 1, 0});
        weights.insert(weights.end(), {0.1, 0.4, 0.1, 0.3, 0.1});
      }
      std::vector<double> t;
      std::vector<double> q;
      for (size_t b = 0; b < e.skinCollisionBones.size(); ++b) {
        t.insert(t.end(), {static_cast<double>(b), 0, 0});
        q.insert(q.end(), {0, 0, 0, 1});
      }
      episode->WriteConstantIndices(
          e.path,
          skin("superdex.physics.skin_triangle_indices"),
          mochi::MakeConstSpan(triangles),
          error);
      episode->WriteConstantIndices(
          e.path, skin("superdex.physics.skin_vertex_bones"), mochi::MakeConstSpan(bones), error);
      for (auto const& [component, values] :
           {std::pair{"superdex.physics.skin_rest_positions_xyz", &positions},
            std::pair{"superdex.physics.skin_vertex_weights", &weights},
            std::pair{"superdex.physics.skin_bone_rest_translations_xyz", &t},
            std::pair{"superdex.physics.skin_bone_rest_quaternions_xyzw", &q}}) {
        episode->WriteConstantScalars(
            e.path, skin(component), mochi::MakeConstSpan(*values), error);
      }
      episode->WriteConstantTexts(
          e.path, skin("superdex.physics.skin_bones"), e.skinCollisionBones, error);
    }
    if (!e.overlayOf.empty()) {
      episode->WriteConstantText(
          e.path,
          Field("superdex.archetypes.RenderOverlay", "superdex.render.body"),
          e.overlayOf,
          error);
    }
  }
  size_t rows = 0;
  for (FakeEntity const& e : entities) {
    rows = std::max(rows, e.poses.size());
  }
  for (size_t row = 0; row < rows; ++row) {
    rec::SampleTime const time{.frame = row, .simulationTimeSec = 0.1 * static_cast<double>(row)};
    for (size_t e = 0; e < entities.size(); ++e) {
      Pose const& p = entities[e].poses[std::min(row, entities[e].poses.size() - 1)];
      series[e]->Append(time, {p[0], p[1], p[2]}, {p[3], p[4], p[5], p[6]}, error);
    }
  }
  episode->CommitSync(error);
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  return episode->GetOutputPath();
}

// A render model file under the SuperDex folder, as PhysicsRecorder names it.
std::string Model(fs::path const& folder) {
  fs::create_directories(folder / "assets/bots/hand");
  std::ofstream(folder / "assets/bots/hand/palm.glb", std::ios::binary) << "a render model";
  return "assets/bots/hand/palm.glb";
}

// A scene: a hand whose mount draws nothing, whose palm has a model and whose pad only collides;
// a cube that falls and comes to rest; a static shelf; a floor box under everything.
std::vector<FakeEntity> MakeScene(fs::path const& folder) {
  std::vector<FakeEntity> scene;
  scene.push_back(Entity("world/hand", {At(0, 0, 0.5f)}));
  scene[0].runtimeName = "hand";
  FakeEntity palm =
      Entity("world/hand/links/mount/palm", {At(0, 0, 0.1f)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.02f}));
  palm.model = Model(folder);
  palm.linkName = "palm";
  scene.push_back(palm);
  scene.push_back(Entity(
      "world/hand/links/mount/palm/pad",
      {At(0, 0, 0), At(0.01f, 0, 0)},
      Box({0, 0, 0}, {0.01f, 0.01f, 0.005f})));
  scene.back().linkName = "pad";
  scene.push_back(Entity(
      "world/cube",
      {At(0, 0, 1), At(0, 0, 0.9f), At(0, 0, 0.8f), At(0, 0, 0.8f), At(0, 0, 0.8f), At(0, 0, 0.8f)},
      Box({-0.025f, -0.025f, -0.025f}, {0.025f, 0.025f, 0.025f})));
  scene.push_back(Entity("world/shelf", {At(1, 0, 0)}, Box({-0.5f, -0.5f, 0}, {0.5f, 0.5f, 0.6f})));
  scene.push_back(Entity("world/floor", {At(0, 0, 0)}, Box({-2, -2, -0.1f}, {2, 2, 0})));
  return scene;
}

ExportOptions Options(fs::path const& folder, std::vector<fs::path> const& recordings) {
  ExportOptions options;
  options.out = (folder / "bundle").string();
  options.superdexRoot = folder.string();
  for (fs::path const& r : recordings) {
    options.recordings.push_back(r.string());
  }
  return options;
}

int FindBody(Bundle const& bundle, std::string const& id) {
  for (size_t i = 0; i < bundle.bodies.size(); ++i) {
    if (bundle.bodies[i].id == id) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

Body const* Find(Bundle const& bundle, std::string const& id) {
  int const index = FindBody(bundle, id);
  return index < 0 ? nullptr : &bundle.bodies[index];
}

bool ExportAndRead(ExportOptions const& options, Bundle& out, std::string& error) {
  std::string summary;
  return Export(options, summary, error) &&
      ReadBundle((fs::path(options.out) / kManifestFile).string(), out, error);
}

// Body @p id's world position at sample @p sample.
mochi::Real3 PositionAt(Bundle const& bundle, std::string const& id, int sample) {
  Cursor cursor;
  cursor.sampleA = cursor.sampleB = sample;
  std::vector<mochi::TransformRT> poses;
  GetBodyPoses(bundle, cursor, poses);
  return poses[FindBody(bundle, id)].GetTranslation();
}

TEST(ReplayExporterTest, BodiesDrawTheirRenderModelsElseTheirCollisionMeshesAndCarryBoth) {
  TestFolder folder;
  fs::path const rrd = Record(folder.Path(), MakeScene(folder.Path()));
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  Body const* palm = Find(bundle, "hand/links/mount/palm");
  ASSERT_NE(palm, nullptr);
  EXPECT_EQ(palm->visual.tier, Tier::Model);
  EXPECT_EQ(palm->visual.source, "assets/bots/hand/palm.glb");
  EXPECT_FLOAT_EQ(palm->visual.bodyFromModel.GetTranslation()[2], 0.01f);
  EXPECT_FLOAT_EQ(palm->visual.scale[1], 2.0f);
  EXPECT_EQ(fs::file_size(folder.Path() / "bundle" / palm->collision), 9 * 3 * sizeof(float));
  // A link with no render model draws its collision mesh, as recorded.
  Body const* pad = Find(bundle, "hand/links/mount/palm/pad");
  ASSERT_NE(pad, nullptr);
  EXPECT_EQ(pad->visual.tier, Tier::Mesh);
  EXPECT_EQ(fs::file_size(folder.Path() / "bundle" / pad->collision), 9 * 3 * sizeof(float));
  // The hand's root draws nothing and is not kept.
  EXPECT_EQ(Find(bundle, "hand"), nullptr);
  EXPECT_EQ(Find(bundle, "cube")->visual.tier, Tier::Mesh);
}

TEST(ReplayExporterTest, ASkinnedCollisionMeshKeepsItsRootAndFourBonesPerVertex) {
  TestFolder folder;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene[0].skinCollisionBones = {"world/hand/links/mount/palm", "world/hand/links/missing"};
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  // The hand's root, which draws nothing, is kept for its skinned collision mesh.
  Body const* hand = Find(bundle, "hand");
  ASSERT_NE(hand, nullptr);
  CollisionSkin const& skin = hand->collisionSkin;
  ASSERT_EQ(skin.bones.size(), 2u);
  EXPECT_EQ(skin.bones[0].body, FindBody(bundle, "hand/links/mount/palm"));
  EXPECT_EQ(skin.bones[1].body, -1);
  EXPECT_FLOAT_EQ(skin.bones[1].frameFromBoneRest.GetTranslation()[0], 1.0f);
  SkinnedMesh mesh;
  ASSERT_TRUE(ReadSkinnedMesh((folder.Path() / "bundle" / skin.asset).string(), mesh));
  EXPECT_EQ(mesh.positions.size(), 12u);
  EXPECT_EQ(mesh.indices, (std::vector<uint32_t>{0, 1, 2, 0, 2, 3}));
  // Each vertex keeps its four heaviest bones, 0.4, 0.3, 0.1 and 0.1, renormalized.
  ASSERT_EQ(mesh.weights.size(), 16u);
  EXPECT_EQ(mesh.bones[0], 1u);
  EXPECT_FLOAT_EQ(mesh.weights[0], 0.4f / 0.9f);
  EXPECT_FLOAT_EQ(mesh.weights[1], 0.3f / 0.9f);
  EXPECT_FLOAT_EQ(mesh.weights[0] + mesh.weights[1] + mesh.weights[2] + mesh.weights[3], 1.0f);
}

TEST(ReplayExporterTest, LinksComposeDownTheirEntityPaths) {
  TestFolder folder;
  fs::path const rrd = Record(folder.Path(), MakeScene(folder.Path()));
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  // hand at 0.5 m, palm 0.1 m above it (".../links" and ".../mount" have no transform), pad 1 cm
  // along x from the palm after the first frame.
  EXPECT_NEAR(PositionAt(bundle, "hand/links/mount/palm", 0)[2], 0.6, 1e-6);
  EXPECT_NEAR(PositionAt(bundle, "hand/links/mount/palm/pad", 1)[0], 0.01, 1e-6);
  EXPECT_NEAR(PositionAt(bundle, "hand/links/mount/palm/pad", 1)[2], 0.6, 1e-6);
}

// An episode of a cube moving 0.1 m along x per physics step, at 20 Hz with two steps a frame
// (the second is the frame's own row).
fs::path RecordSteps(fs::path const& folder) {
  rec::Recorder recorder{{.outputDirectory = folder}};
  mochi::Error error;
  auto episode = recorder.BeginEpisode({}, error);
  EXPECT_NE(episode, nullptr) << error.ToString();
  auto* const cube = episode->CreateTransformSeries("world/cube", error);
  std::vector<float> const mesh = Box({0, 0, 0}, {0.1f, 0.1f, 0.1f});
  std::vector<uint32_t> const triangles = {0, 1, 2};
  episode->WriteMesh("world/cube", mesh, triangles, {255, 255, 255, 255}, error);
  for (uint64_t step = 0; step <= 4; ++step) {
    rec::SampleTime const time{
        .frame = (step + 1) / 2, .simulationTimeSec = 0.05 * static_cast<double>(step)};
    cube->Append(
        time, {0.1_r * static_cast<mochi::real>(step), 0_r, 0_r}, {0_r, 0_r, 0_r, 1_r}, error);
  }
  episode->CommitSync(error);
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  return episode->GetOutputPath();
}

void ExpectTimes(Bundle const& bundle, std::vector<double> const& times) {
  ASSERT_EQ(bundle.times.size(), times.size());
  for (size_t i = 0; i < times.size(); ++i) {
    EXPECT_NEAR(bundle.times[i], times[i], 1e-9);
  }
}

TEST(ReplayExporterTest, SamplesIncludeTheTransformRowsBetweenFrames) {
  TestFolder folder;
  fs::path const rrd = RecordSteps(folder.Path());
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  ExpectTimes(bundle, {0.0, 0.05, 0.1, 0.15, 0.2});
  EXPECT_NEAR(PositionAt(bundle, "cube", 1)[0], 0.1, 1e-6);
}

TEST(ReplayExporterTest, SamplesAreAtMostTheMaxRateApartAndKeepTheLast) {
  TestFolder folder;
  fs::path const rrd = RecordSteps(folder.Path());
  ExportOptions options = Options(folder.Path(), {rrd});
  options.maxRateHz = 15.0;
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  ExpectTimes(bundle, {0.0, 0.1, 0.2});
  // Each kept sample is the cube's pose then, not a blend.
  EXPECT_NEAR(PositionAt(bundle, "cube", 1)[0], 0.2, 1e-6);
}

TEST(ReplayExporterTest, BodiesThatNeverMoveAreStoredOnce) {
  TestFolder folder;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  // A lab moves the shelf during the episode.
  scene[4].poses = {At(1, 0, 0), At(1, 0, 0), At(1, 0.2f, 0)};
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_TRUE(Find(bundle, "hand/links/mount/palm")->isStatic);
  EXPECT_FALSE(Find(bundle, "shelf")->isStatic);
  EXPECT_FALSE(Find(bundle, "cube")->isStatic);
}

TEST(ReplayExporterTest, TheGroundIsTheTopOfAFloorThatIsThenNotDrawn) {
  TestFolder folder;
  fs::path const rrd = Record(folder.Path(), MakeScene(folder.Path()));
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_NEAR(bundle.stage.groundHeight, 0.0, 1e-6);
  EXPECT_EQ(Find(bundle, "floor")->visual.tier, Tier::Frame);
  // The bounds hold every drawn body: the cube's start to the shelf's far side.
  EXPECT_NEAR(bundle.stage.hi[2], 1.025, 1e-5);
  EXPECT_NEAR(bundle.stage.hi[0], 1.5, 1e-5);
}

TEST(ReplayExporterTest, WithoutAFloorTheGroundGoesUnderTheArticulatedBodiesWhereverTheyGo) {
  TestFolder folder;
  // A palm that dips to -0.3 m; a cube that falls off it to -2 m.
  std::vector<FakeEntity> const scene = {
      Entity("world/hand", {At(0, 0, 0)}),
      Entity(
          "world/hand/links/palm",
          {At(0, 0, 0.5f), At(0, 0, -0.3f)},
          Box({0, 0, 0}, {0.1f, 0.1f, 0.01f})),
      Entity("world/cube", {At(0, 0, 0.6f), At(0, 0, -2)}, Box({0, 0, 0}, {0.02f, 0.02f, 0.02f}))};
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_NEAR(bundle.stage.groundHeight, -0.3, 1e-6);
}

TEST(ReplayExporterTest, AYUpRecordingIsTurnedZUp) {
  TestFolder folder;
  // Gravity along -Y: a cube that rises 0.2 m along +Y.
  std::vector<FakeEntity> const scene = {
      Entity("world/cube", {At(0, 0, 0), At(0, 0.2f, 0)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.1f}))};
  fs::path const rrd = Record(folder.Path(), scene, {0.0, -9.81, 0.0});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  mochi::Real3 const risen = PositionAt(bundle, "cube", 1);
  EXPECT_NEAR(risen[1], 0.0, 1e-6);
  EXPECT_NEAR(risen[2], 0.2, 1e-6);
}

TEST(ReplayExporterTest, AnOverlayIsACopyOfTheBodyItNamesAtItsOwnPose) {
  TestFolder folder;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  FakeEntity goal = Entity("lab/goals/goal.target", {At(0.3f, 0.2f, 0.7f)});
  goal.overlayOf = "world/cube";
  scene.push_back(goal);
  FakeEntity grip = Entity("lab/grips/hand", {At(0, 1, 0.5f)});
  grip.overlayOf = "world/hand";
  scene.push_back(grip);
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  Body const* ghost = Find(bundle, "lab/goals/goal.target");
  ASSERT_NE(ghost, nullptr);
  EXPECT_EQ(ghost->layer, "lab/goals");
  EXPECT_EQ(ghost->visual.tier, Tier::Mesh);
  EXPECT_EQ(ghost->collision, Find(bundle, "cube")->collision);
  EXPECT_NEAR(PositionAt(bundle, "lab/goals/goal.target", 0)[0], 0.3, 1e-6);
  // An actor's copy brings its links, posed from the overlay's pose as recorded from the actor's.
  ASSERT_NE(Find(bundle, "lab/grips/hand/links/mount/palm"), nullptr);
  EXPECT_EQ(Find(bundle, "lab/grips/hand/links/mount/palm")->layer, "lab/grips");
  mochi::Real3 const palm = PositionAt(bundle, "lab/grips/hand/links/mount/palm", 0);
  EXPECT_NEAR(palm[1], 1.0, 1e-6);
  EXPECT_NEAR(palm[2], 0.6, 1e-6);
  EXPECT_EQ(Find(bundle, "cube")->layer, "");
}

TEST(ReplayExporterTest, ARobotsSkinDrawsOnItsActorBoundByLinkNameAndItsHiddenLinksDrawNothing) {
  TestFolder folder;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene[0].skin = Model(folder.Path());
  scene[0].bones = {"palm", ""};
  scene[0].hiddenLinks = {"palm"};
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  int const hand = FindBody(bundle, "hand");
  int const palm = FindBody(bundle, "hand/links/mount/palm");
  ASSERT_GE(hand, 0);
  ASSERT_GE(palm, 0);
  Visual const& skin = bundle.bodies[hand].visual;
  EXPECT_EQ(skin.tier, Tier::Skin);
  ASSERT_EQ(skin.bones.size(), 2u);
  EXPECT_EQ(skin.bones[0].body, palm);
  EXPECT_EQ(skin.bones[1].body, -1);
  // The palm draws nothing but keeps its collision mesh.
  EXPECT_FALSE(bundle.bodies[palm].collision.empty());
  EXPECT_EQ(bundle.bodies[palm].visual.tier, Tier::Frame);
}

TEST(ReplayExporterTest, ARobotNamedByTwoActorsDrawsTheirLinksAsRecorded) {
  TestFolder folder;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene[0].skin = Model(folder.Path());
  scene[0].bones = {"palm"};
  scene[0].hiddenLinks = {"palm"};
  scene.push_back(Entity("world/hand_1", {At(1, 0, 0.5f)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.1f})));
  scene.back().runtimeName = "hand";
  fs::path const rrd = Record(folder.Path(), scene);
  ExportOptions const options = Options(folder.Path(), {rrd});
  std::string summary;
  std::string error;
  ASSERT_TRUE(Export(options, summary, error)) << error;
  EXPECT_NE(summary.find("robot hand: no single articulated actor"), std::string::npos) << summary;
  Bundle bundle;
  ASSERT_TRUE(ReadBundle((fs::path(options.out) / kManifestFile).string(), bundle, error)) << error;
  EXPECT_EQ(Find(bundle, "hand/links/mount/palm")->visual.tier, Tier::Model);
}

// Whether exporting @p first then @p second fails, naming @p entity as drawn differently.
void ExpectDrawnDifferently(
    fs::path const& folder,
    fs::path const& first,
    fs::path const& second,
    std::string const& entity) {
  Bundle bundle;
  std::string error;
  EXPECT_FALSE(ExportAndRead(Options(folder, {first, second}), bundle, error));
  EXPECT_NE(error.find("draws " + entity + " differently"), std::string::npos) << error;
}

TEST(ReplayExporterTest, EpisodesThatDrawABodyDifferentlyAreRefused) {
  TestFolder folder;
  fs::path const first = Record(folder.Path(), MakeScene(folder.Path()));
  // Another render model.
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  std::ofstream(folder.Path() / "assets/bots/hand/palm_large.glb", std::ios::binary) << "larger";
  scene[1].model = "assets/bots/hand/palm_large.glb";
  ExpectDrawnDifferently(
      folder.Path(), first, Record(folder.Path(), scene), "world/hand/links/mount/palm");
  // Another collision mesh, as a lab that resizes an object per episode records.
  scene = MakeScene(folder.Path());
  scene[4].mesh = Box({-0.5f, -0.5f, 0}, {0.5f, 0.5f, 0.8f});
  ExpectDrawnDifferently(folder.Path(), first, Record(folder.Path(), scene), "world/shelf");
  // A skinned collision mesh in one episode and not in the other.
  scene = MakeScene(folder.Path());
  scene[0].skinCollisionBones = {"world/hand/links/mount/palm"};
  ExpectDrawnDifferently(folder.Path(), first, Record(folder.Path(), scene), "world/hand");
}

// The pedestals of a hand whose mount floats from 0.5 m up, with a swinging finger @p fingerZ above
// the mount's origin.
std::vector<Pedestal> HandPedestals(float fingerZ) {
  TestFolder folder;
  std::vector<FakeEntity> const scene = {
      Entity("world/hand", {At(0, 0, 0.5f)}, Box({-0.05f, -0.05f, 0}, {0.05f, 0.05f, 0.1f})),
      Entity(
          "world/hand/links/finger",
          {At(0, 0, fingerZ), At(0.05f, 0, fingerZ)},
          Box({0, 0, 0}, {0.02f, 0.02f, 0.1f}))};
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  EXPECT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  return bundle.stage.pedestals;
}

TEST(ReplayExporterTest, ABaseItsLinksHangBelowGetsNoPedestal) {
  // The finger above the mount: a pedestal from the ground at 0 up to the mount.
  std::vector<Pedestal> const above = HandPedestals(0.2f);
  ASSERT_EQ(above.size(), 1u);
  EXPECT_NEAR(above[0].size[2], 0.5, 1e-6);
  // The finger hanging below the mount, from 0.3 m: none, which would run through it.
  EXPECT_TRUE(HandPedestals(-0.2f).empty());
}

TEST(ReplayExporterTest, AModelThatCannotBeReadIsDrawnAsItsCollisionMesh) {
  // A model missing from the checkout, or a path naming a folder.
  for (char const* const model : {"assets/bots/hand/missing.glb", "assets/bots/hand"}) {
    TestFolder folder;
    std::vector<FakeEntity> scene = MakeScene(folder.Path());
    scene[1].model = model;
    fs::path const rrd = Record(folder.Path(), scene);
    Bundle bundle;
    std::string error;
    ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
    Body const* const palm = Find(bundle, "hand/links/mount/palm");
    ASSERT_NE(palm, nullptr);
    EXPECT_EQ(palm->visual.tier, Tier::Mesh) << model;
    EXPECT_FALSE(palm->collision.empty());
  }
}

TEST(ReplayExporterTest, WithoutASuperdexFolderAModelsNoteSaysHowToGiveOne) {
  TestFolder folder;
  fs::path const rrd = Record(folder.Path(), MakeScene(folder.Path()));
  ExportOptions options = Options(folder.Path(), {rrd});
  options.superdexRoot.clear();
  // A working directory with no SuperDex folder above it.
  fs::path const elsewhere = fs::path(folder.Path()) / "elsewhere";
  fs::create_directories(elsewhere);
  fs::path const cwd = fs::current_path();
  fs::current_path(elsewhere);
  std::string summary;
  std::string error;
  bool const exported = Export(options, summary, error);
  fs::current_path(cwd);
  ASSERT_TRUE(exported) << error;
  EXPECT_NE(summary.find("no SuperDex folder"), std::string::npos) << summary;
  EXPECT_NE(summary.find("--superdex-root"), std::string::npos) << summary;
}

TEST(ReplayExporterTest, ShotsAreFollowCamerasOrFramingSpecsAsGiven) {
  TestFolder folder;
  fs::path const rrd = Record(folder.Path(), MakeScene(folder.Path()));
  ExportOptions options = Options(folder.Path(), {rrd});
  options.shotsFile = (folder.Path() / "shots.json").string();
  std::ofstream(options.shotsFile) << R"([
    {"name": "close", "follow": {"actor": "cube", "offset": [0, -1, 0.5], "smoothing": 0.2}},
    {"name": "top", "elevationDeg": 90, "fovDeg": 40}])";
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  ASSERT_EQ(bundle.shots.size(), 2u);
  ASSERT_TRUE(bundle.shots[0].follow.has_value());
  EXPECT_EQ(bundle.shots[0].follow->actor, "cube");
  EXPECT_FLOAT_EQ(bundle.shots[0].follow->offset[2], 0.5f);
  // A framing spec looks down at 60 degrees at most.
  mochi::Real3 const look = bundle.shots[1].target - bundle.shots[1].eye;
  EXPECT_NEAR(-look[2] / mochi::Norm(look), std::sin(M_PI / 3.0), 1e-5);
  EXPECT_DOUBLE_EQ(bundle.shots[1].fovDeg, 40.0);
  // A misspelled field is refused, naming it.
  std::ofstream(options.shotsFile) << R"([{"name": "top", "elevation": 90}])";
  EXPECT_FALSE(ExportAndRead(options, bundle, error));
  EXPECT_NE(error.find("elevation"), std::string::npos) << error;
  // So are a field of view or margin that would put the camera at infinity.
  for (char const* const shot :
       {R"({"name": "flat", "fovDeg": 0})", R"({"name": "tight", "margin": 0})"}) {
    std::ofstream(options.shotsFile) << "[" << shot << "]";
    EXPECT_FALSE(ExportAndRead(options, bundle, error)) << shot;
    EXPECT_NE(error.find("needs a fovDeg"), std::string::npos) << error;
  }
}

TEST(ReplayExporterTest, AnOutputFolderThatCannotBeMadeIsReported) {
  TestFolder folder;
  fs::path const rrd = Record(folder.Path(), MakeScene(folder.Path()));
  ExportOptions options = Options(folder.Path(), {rrd});
  // Inside a file, where no folder can be made.
  std::ofstream(folder.Path() / "file") << "not a folder";
  options.out = (folder.Path() / "file" / "bundle").string();
  std::string summary;
  std::string error;
  EXPECT_FALSE(Export(options, summary, error));
  EXPECT_NE(error.find("cannot write"), std::string::npos) << error;
}

TEST(ReplayExporterTest, ARecordingWithoutTransformsIsRefused) {
  TestFolder folder;
  rec::Recorder recorder{{.outputDirectory = folder.Path()}};
  mochi::Error status;
  auto episode = recorder.BeginEpisode({}, status);
  ASSERT_NE(episode, nullptr);
  episode->CommitSync(status);
  Bundle bundle;
  std::string error;
  EXPECT_FALSE(ExportAndRead(Options(folder.Path(), {episode->GetOutputPath()}), bundle, error));
  EXPECT_NE(error.find("no transforms under world/"), std::string::npos) << error;
}

} // namespace
} // namespace superdex::replay
