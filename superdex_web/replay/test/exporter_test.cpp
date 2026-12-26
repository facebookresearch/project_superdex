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
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <tuple>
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
  // An entity under an overlay that poses the overlay's copy of a link
  // (superdex.render.overlay_link).
  bool overlayLink = false;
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
    std::array<double, 3> const& gravity = {0.0, 0.0, -9.81},
    std::map<std::string, std::string> properties = {}) {
  rec::Recorder recorder{{.outputDirectory = folder}};
  mochi::Error error;
  auto episode = recorder.BeginEpisode({std::move(properties)}, error);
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
    if (e.overlayLink) {
      episode->WriteConstantText(
          e.path,
          Field("superdex.archetypes.RenderOverlay", "superdex.render.overlay_link"),
          "goal",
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

// A render model file that holds only its bounds, from @p lo to @p hi (glTF Y up).
std::string BoundsModel(fs::path const& folder, std::string const& lo, std::string const& hi) {
  std::string gltf = R"({"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                     R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
                     R"("accessors":[{"componentType":5126,"count":2,"type":"VEC3","min":)" +
      lo + R"(,"max":)" + hi + "}]}";
  gltf.append((4 - gltf.size() % 4) % 4, ' ');
  fs::create_directories(folder / "assets/bots/robot");
  std::ofstream glb(folder / "assets/bots/robot/bounds.glb", std::ios::binary);
  auto const u32 = [&glb](uint32_t v) { glb.write(reinterpret_cast<char const*>(&v), 4); };
  u32(0x46546C67);
  u32(2);
  u32(static_cast<uint32_t>(20 + gltf.size()));
  u32(static_cast<uint32_t>(gltf.size()));
  u32(0x4E4F534A);
  glb << gltf;
  return "assets/bots/robot/bounds.glb";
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

TEST(ReplayExporterTest, ALinkThatDrawsAModelButDoesNotCollideIsFramedByItsOrigin) {
  TestFolder folder;
  // A humanoid whose feet alone collide: its head draws a model 1.5 m up and has no mesh.
  std::vector<FakeEntity> scene = {
      Entity("world/robot", {At(0, 0, 0)}),
      Entity("world/robot/links/foot", {At(0, 0, 0)}, Box({0, 0, 0}, {0.2f, 0.1f, 0.05f})),
      Entity("world/robot/links/foot/head", {At(0, 0, 1.5f)}),
      Entity("world/floor", {At(0, 0, 0)}, Box({-2, -2, -0.1f}, {2, 2, 0}))};
  scene[0].runtimeName = "robot";
  scene[1].linkName = "foot";
  scene[2].linkName = "head";
  scene[2].model = Model(folder.Path());
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_EQ(Find(bundle, "robot/links/foot/head")->visual.tier, Tier::Model);
  EXPECT_NEAR(bundle.stage.hi[2], 1.5, 1e-5);
  // The wide shot looks at the robot's middle, not at its feet.
  EXPECT_GT(bundle.shots.at(0).target[2], 0.5);
}

TEST(ReplayExporterTest, AStaticTableWhoseLegsGoThroughTheFloorStillLetsItBeTheGround) {
  TestFolder folder;
  // A floor whose top is at -0.5 m, a table whose legs reach -0.9 m and whose top is at 0, and a
  // wall that goes 5 cm below the floor and 5 cm over its edge.
  std::vector<FakeEntity> const scene = {
      Entity("world/floor", {At(0, 0, -0.5f)}, Box({-2, -2, -0.1f}, {2, 2, 0})),
      Entity("world/table", {At(0, 0, -0.9f)}, Box({0, -0.35f, 0}, {1.35f, 0.35f, 0.9f})),
      Entity("world/wall", {At(0, 2, -0.55f)}, Box({0, -0.05f, 0}, {1.35f, 0.05f, 1.5f})),
      Entity(
          "world/cube",
          {At(0.5f, 0, 0.1f), At(0.5f, 0, 0.3f)},
          Box({0, 0, 0}, {0.05f, 0.05f, 0.05f}))};
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_NEAR(bundle.stage.groundHeight, -0.5, 1e-6);
  EXPECT_EQ(Find(bundle, "floor")->visual.tier, Tier::Frame);
  // The 4 m floor is not framed: the stage spans the table and the cube.
  EXPECT_NEAR(bundle.stage.lo[0], 0.0, 1e-5);
  EXPECT_NEAR(bundle.stage.hi[0], 1.35, 1e-5);
}

TEST(ReplayExporterTest, ATabletopIsNoFloorAboveAStandThatIsOnlyDrawn) {
  TestFolder folder;
  // An arm whose base is over a 1.2 m x 2 m tabletop, in a frame that is only drawn and a little
  // wider, from 0 to 1.7 m (the fixture records models 0.01 m up at scale 2).
  std::vector<FakeEntity> scene = {
      Entity("world/table", {At(0, 0, 0.5f)}, Box({-0.6f, -1, 0}, {0.6f, 1, 0.08f})),
      Entity("world/stand", {At(0, 0, 0)}),
      Entity("world/stand/links/frame", {At(0, 0, 0)}),
      Entity("world/arm", {At(0, 0, 0.65f)}),
      Entity("world/arm/links/base", {At(0, 0, 0)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.1f})),
      Entity(
          "world/arm/links/base/hand",
          {At(0, 0, 0.5f), At(0, 0, 0.6f)},
          Box({0, 0, 0}, {0.1f, 0.1f, 0.1f}))};
  scene[1].runtimeName = "stand";
  scene[2].linkName = "frame";
  scene[2].model = BoundsModel(folder.Path(), "[-0.325,-0.005,-0.525]", "[0.325,0.845,0.525]");
  scene[3].runtimeName = "arm";
  scene[3].hiddenLinks = {"hand"};
  scene[4].linkName = "base";
  scene[5].linkName = "hand";
  fs::path const rrd = Record(folder.Path(), scene);
  ExportOptions const options = Options(folder.Path(), {rrd});
  std::string summary;
  std::string error;
  ASSERT_TRUE(Export(options, summary, error)) << error;
  // The stand holds the arm.
  EXPECT_EQ(summary.find("no support found"), std::string::npos) << summary;
  Bundle bundle;
  ASSERT_TRUE(ReadBundle((fs::path(options.out) / kManifestFile).string(), bundle, error)) << error;
  EXPECT_NEAR(bundle.stage.groundHeight, 0.0, 1e-5);
  EXPECT_NE(Find(bundle, "table")->visual.tier, Tier::Frame);
}

TEST(ReplayExporterTest, AnObstacleTheLabParksFarBelowPlacesNoGroundAndIsNotFramed) {
  TestFolder folder;
  // An arm on a small table whose feet are at -0.5 m; an unused obstacle parked at -5 m.
  std::vector<FakeEntity> scene = {
      Entity("world/arm", {At(0, 0, 0)}),
      Entity(
          "world/arm/links/base",
          {At(0, 0, 0), At(0, 0, 0.1f)},
          Box({-0.1f, -0.1f, 0}, {0.1f, 0.1f, 0.5f})),
      Entity("world/table", {At(0.2f, -0.35f, -0.5f)}, Box({0, 0, 0}, {0.7f, 0.7f, 0.5f})),
      Entity("world/parked", {At(0, 0, -5)}, Box({-0.1f, -0.1f, -0.1f}, {0.1f, 0.1f, 0.1f}))};
  scene[0].runtimeName = "arm";
  scene[1].linkName = "base";
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_NEAR(bundle.stage.groundHeight, -0.5, 1e-6);
  EXPECT_NEAR(bundle.stage.lo[2], -0.5, 1e-5);
  // It is still drawn where the lab keeps it.
  EXPECT_NE(Find(bundle, "parked"), nullptr);
}

TEST(ReplayExporterTest, TheWideShotShowsAtLeastItsMinWidthAndTheLabsGoal) {
  TestFolder folder;
  // A 5 cm cube, and the lab's goal ghost of it 0.3 m above.
  std::vector<FakeEntity> scene = {
      Entity("world/cube", {At(0, 0, 0)}, Box({0, 0, 0}, {0.05f, 0.05f, 0.05f})),
      Entity("lab/goals/goal", {At(0, 0, 0.3f)})};
  scene[1].overlayOf = "world/cube";
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  // The goal is framed: the stage reaches its top.
  EXPECT_NEAR(bundle.stage.hi[2], 0.35, 1e-5);
  // The subject (cube and goal, 0.35 m tall) times 3 is taller than the default shot's 1 m width
  // allows at 16:9, so the shot is 1 m wide (0.5625 m tall) at what it frames: 55 degrees.
  Shot const& shot = bundle.shots.at(0);
  mochi::Real3 const toEye = shot.eye - shot.target;
  EXPECT_NEAR(
      std::sqrt(mochi::Dot(toEye, toEye)),
      0.5 * (9.0 / 16.0) / std::tan(0.5 * 55.0 * M_PI / 180.0),
      0.01);
}

TEST(ReplayExporterTest, TheWideShotFramesTheRobotAndWhatMovesNotAStaticTable) {
  TestFolder folder;
  // A hand over a 1.35 m static table (a lab fixture): the shot frames the hand and its cube, while
  // the stage's bounds still cover the table, for the ground grid.
  std::vector<FakeEntity> scene = {
      Entity("world/hand", {At(0, 0, 0.5f)}),
      Entity("world/hand/links/palm", {At(0, 0, 0)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.02f})),
      Entity(
          "world/cube", {At(0, 0, 0.6f), At(0, 0, 0.62f)}, Box({0, 0, 0}, {0.05f, 0.05f, 0.05f})),
      Entity("world/table", {At(-0.6f, -0.35f, 0)}, Box({0, 0, 0}, {1.35f, 0.7f, 0.4f}))};
  scene[0].runtimeName = "hand";
  scene[1].linkName = "palm";
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_NEAR(bundle.stage.lo[0], -0.6, 1e-5);
  EXPECT_NEAR(bundle.stage.hi[0], 0.75, 1e-5);
  // The hand and cube (about 0.17 m tall) times 3 is 0.5 m tall at what the shot frames.
  Shot const& shot = bundle.shots.at(0);
  mochi::Real3 const toEye = shot.eye - shot.target;
  EXPECT_LT(std::sqrt(mochi::Dot(toEye, toEye)), 0.6);
  EXPECT_GT(shot.target[2], 0.4);
}

TEST(ReplayExporterTest, AModelOnlyLinkIsFramedByItsModelsBounds) {
  TestFolder folder;
  // A link whose model rises 0.5 m above its origin (glTF Y up), as a humanoid's torso and head do.
  std::vector<FakeEntity> scene = {
      Entity("world/robot", {At(0, 0, 0)}),
      Entity("world/robot/links/foot", {At(0, 0, 0)}, Box({0, 0, 0}, {0.2f, 0.1f, 0.05f})),
      Entity("world/robot/links/foot/torso", {At(0, 0, 1.0f)})};
  scene[0].runtimeName = "robot";
  scene[1].linkName = "foot";
  scene[2].linkName = "torso";
  scene[2].model = BoundsModel(folder.Path(), "[-0.1,0,-0.1]", "[0.1,0.5,0.1]");
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  // The model's top is framed, not just the link's origin at 1 m: the fixture records models 0.01 m
  // up at scale 2, so its top is 1 + 0.01 + 2 x 0.5 m up.
  EXPECT_NEAR(bundle.stage.hi[2], 2.01, 1e-4);
}

TEST(ReplayExporterTest, AThrownObjectIsFramedInFlightNotAfterItLandsInTheBin) {
  TestFolder folder;
  // A hand at the origin throws a cube into a 0.3 m bin 1 m away (a body the lab moves, so it
  // is scene), where the cube then rests for most of the episode.
  std::vector<Pose> cube = {At(0, 0, 0.6f), At(0.5f, 0, 0.8f)};
  std::vector<Pose> bin = {At(1, 0, 0), At(1, 0, 0)};
  for (int i = 0; i < 8; ++i) {
    cube.push_back(At(1, 0, 0.1f));
    bin.push_back(At(1, 0, i % 2 == 0 ? 0.0f : 0.001f));
  }
  std::vector<FakeEntity> scene = {
      Entity("world/hand", {At(0, 0, 0.5f)}),
      Entity("world/hand/links/palm", {At(0, 0, 0)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.02f})),
      Entity("world/cube", cube, Box({-0.025f, -0.025f, -0.025f}, {0.025f, 0.025f, 0.025f})),
      Entity("world/bin", bin, Box({-0.15f, -0.15f, 0}, {0.15f, 0.15f, 0.3f}))};
  scene[0].runtimeName = "hand";
  scene[1].linkName = "palm";
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  // The shot looks at the hand's side, not between the hand and the bin.
  EXPECT_LT(bundle.shots.at(0).target[0], 0.4);
}

TEST(ReplayExporterTest, TheDefaultShotTurnsSoABinTheLabMovesIsBehindTheHand) {
  TestFolder folder;
  // A hand at the origin and a 0.3 m bin the lab moves, 0.6 m toward the standard shot's side
  // (azimuth -45: +x, -y), where it would stand between the camera and the hand.
  std::vector<Pose> bin;
  bin.reserve(4);
  for (int i = 0; i < 4; ++i) {
    bin.push_back(At(0.6f, -0.6f, i % 2 == 0 ? 0.0f : 0.001f));
  }
  std::vector<FakeEntity> scene = {
      Entity("world/hand", {At(0, 0, 0.5f)}),
      Entity("world/hand/links/palm", {At(0, 0, 0)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.02f})),
      Entity("world/bin", bin, Box({-0.15f, -0.15f, 0}, {0.15f, 0.15f, 0.3f}))};
  scene[0].runtimeName = "hand";
  scene[1].linkName = "palm";
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  Shot const& shot = bundle.shots.at(0);
  mochi::Real3 const view = mochi::Normalize(shot.target - shot.eye);
  mochi::Real3 const hand{0.05f, 0.05f, 0.51f};
  mochi::Real3 const binMiddle{0.6f, -0.6f, 0.15f};
  // The bin is farther from the camera than the hand.
  EXPECT_GT(mochi::Dot(binMiddle - shot.eye, view), mochi::Dot(hand - shot.eye, view));
}

TEST(ReplayExporterTest, WithNothingTheLabMovesInFrontTheDefaultShotKeepsItsAzimuth) {
  TestFolder folder;
  std::vector<FakeEntity> scene = {
      Entity("world/hand", {At(0, 0, 0.5f)}),
      Entity("world/hand/links/palm", {At(0, 0, 0)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.02f})),
      Entity(
          "world/cube", {At(0, 0, 0.6f), At(0, 0, 0.62f)}, Box({0, 0, 0}, {0.05f, 0.05f, 0.05f}))};
  scene[0].runtimeName = "hand";
  scene[1].linkName = "palm";
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  Shot const& shot = bundle.shots.at(0);
  mochi::Real3 const back = shot.eye - shot.target;
  EXPECT_NEAR(std::atan2(back[1], back[0]) * 180.0 / M_PI, -45.0, 0.5);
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

TEST(ReplayExporterTest, AnOverlaysLinkWithAPoseOfItsOwnIsDrawnThereNotWhereItsLinkIs) {
  TestFolder folder;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  FakeEntity grip = Entity("lab/grips/hand", {At(0, 1, 0.5f)});
  grip.overlayOf = "world/hand";
  scene.push_back(grip);
  // The palm's copy is posed in the overlay, 0.3 m up, instead of 0.1 m up as the palm is (a goal
  // ghost showing a goal state the body is not in).
  FakeEntity palm = Entity("lab/grips/hand/links/mount/palm", {At(0, 0, 0.3f)});
  palm.overlayLink = true;
  scene.push_back(palm);
  fs::path const rrd = Record(folder.Path(), scene);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  ASSERT_NE(Find(bundle, "lab/grips/hand/links/mount/palm"), nullptr);
  mochi::Real3 const copy = PositionAt(bundle, "lab/grips/hand/links/mount/palm", 0);
  EXPECT_NEAR(copy[1], 1.0, 1e-6);
  EXPECT_NEAR(copy[2], 0.8, 1e-6);
  // The link itself, and a link without a pose of its own, are drawn as before.
  EXPECT_NEAR(PositionAt(bundle, "hand/links/mount/palm", 0)[2], 0.6, 1e-6);
  EXPECT_EQ(Find(bundle, "lab/grips/hand/links/mount/palm")->layer, "lab/grips");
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

TEST(ReplayExporterTest, AnOverlayOfASkinnedRobotBendsACopyOfTheSkinWithItsOwnLinks) {
  TestFolder folder;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene[0].skin = Model(folder.Path());
  scene[0].bones = {"palm", ""};
  scene[0].hiddenLinks = {"palm"};
  FakeEntity palm = Entity("lab/commanded/palm", {At(0, 1, 0.5f)});
  palm.overlayOf = "world/hand/links/mount/palm";
  scene.push_back(palm);
  FakeEntity hand = Entity("lab/commanded/hand", {At(0, 2, 0.5f)});
  hand.overlayOf = "world/hand";
  scene.push_back(hand);
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {Record(folder.Path(), scene)}), bundle, error))
      << error;
  auto const boneOf = [&bundle](char const* skin) {
    Body const* const body = Find(bundle, skin);
    EXPECT_TRUE(body != nullptr && body->visual.bones.size() == 2u) << skin;
    return body != nullptr ? body->visual.bones.at(0).body : -2;
  };
  EXPECT_EQ(boneOf("lab/commanded/palm/skin"), FindBody(bundle, "lab/commanded/palm"));
  EXPECT_EQ(
      boneOf("lab/commanded/hand/skin"), FindBody(bundle, "lab/commanded/hand/links/mount/palm"));
  // Its bone without a link is in the skin's own frame: the copied robot's, or the real one's.
  EXPECT_NEAR(PositionAt(bundle, "lab/commanded/hand/skin", 0)[1], 2.0, 1e-6);
  EXPECT_NEAR(PositionAt(bundle, "lab/commanded/palm/skin", 0)[1], 0.0, 1e-6);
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

TEST(ReplayExporterTest, ARobotWithoutASupportIsReportedAndNothingIsDrawnUnderIt) {
  TestFolder folder;
  std::vector<FakeEntity> scene = {
      Entity("world/hand", {At(0, 0, 0.5f)}, Box({-0.05f, -0.05f, 0}, {0.05f, 0.05f, 0.1f})),
      Entity(
          "world/hand/links/finger",
          {At(0, 0, 0.2f), At(0.05f, 0, 0.2f)},
          Box({0, 0, 0}, {0.02f, 0.02f, 0.1f})),
      // A shelf that never moves, on a wall that isn't there.
      Entity("world/shelf", {At(0, 2, 1)}, Box({0, 0, 0}, {0.5f, 0.2f, 0.02f})),
      Entity("world/shelf/links/board", {At(0, 0, 0.2f)}, Box({0, 0, 0}, {0.5f, 0.2f, 0.02f})),
      // An arm on a post on a block on the ground.
      Entity("world/block", {At(1, 0, 0)}, Box({0, 0, 0}, {0.3f, 0.3f, 0.1f})),
      Entity("world/post", {At(1, 0, 0.1f)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.6f})),
      Entity("world/arm", {At(1, 0, 0.7f)}, Box({0, 0, 0}, {0.1f, 0.1f, 0.1f})),
      Entity(
          "world/arm/links/elbow",
          {At(0, 0, -0.2f), At(0.05f, 0, -0.2f)},
          Box({0, 0, 0}, {0.02f, 0.02f, 0.1f}))};
  // Hidden links register the hand and the arm as robots (Record).
  scene[0].runtimeName = "hand";
  scene[0].hiddenLinks = {"finger"};
  scene[1].linkName = "finger";
  scene[6].runtimeName = "arm";
  scene[6].hiddenLinks = {"elbow"};
  scene[7].linkName = "elbow";
  ExportOptions const options = Options(folder.Path(), {Record(folder.Path(), scene)});
  std::string summary;
  std::string error;
  ASSERT_TRUE(Export(options, summary, error)) << error;
  EXPECT_NE(
      summary.find(
          "hand: no support found for its fixed base, 0.50 m above the recording's ground"),
      std::string::npos)
      << summary;
  EXPECT_EQ(summary.find("arm: "), std::string::npos) << summary;
  EXPECT_EQ(summary.find("shelf: "), std::string::npos) << summary;
  Bundle bundle;
  ASSERT_TRUE(ReadBundle((fs::path(options.out) / kManifestFile).string(), bundle, error)) << error;
  EXPECT_TRUE(bundle.stage.pedestals.empty());
}

// A scene table under @p folder's assets/ (kSceneTable) naming @p labs, each with its room floor
// drop, and a room prefab of two draw-only actors (a wall, and a carton scaled 0.5); @p collider
// gives the carton a collider instead.
void WriteScene(
    fs::path const& folder,
    std::vector<std::pair<std::string, double>> const& labs,
    bool collider = false) {
  fs::path const table = folder / kSceneTable;
  fs::create_directories(table.parent_path() / "render");
  std::ofstream(table.parent_path() / "render/wall.glb", std::ios::binary) << "a wall";
  std::ofstream(table.parent_path() / "render/carton.glb", std::ios::binary) << "a carton";
  std::string entries;
  for (auto const& [lab, drop] : labs) {
    entries += std::string(entries.empty() ? "" : ",") + R"({"lab": ")" + lab +
        R"(", "scene": "room", "floorBelowGround": )" + std::to_string(drop) + "}";
  }
  std::ofstream(table)
      << R"({"_comment": "test", "scenes": [{"name": "room", "prefab": "room.superdex_prefab"}], "labs": [)"
      << entries << "]}";
  std::string const carton =
      std::string(R"({"name": "carton", "translation": [1, 2, 0], "rotation": [0, 0, 0, 1],
      "joints": [{"type": "Hard"}], "links": [{"name": "visual", "parentLink": -1, "colliderType": ")") +
      (collider ? "Box" : "None") +
      R"(", "renderModel": "./render/carton.glb", "renderModelScale": [0.5, 0.5, 0.5]}]})";
  std::ofstream(table.parent_path() / "room.superdex_prefab")
      << R"({"_comment": "test room", "actors": {"articulated": [
      {"name": "wall", "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "joints": [{"type": "Hard"}],
       "links": [{"name": "visual", "parentLink": -1, "colliderType": "None", "renderModel": "./render/wall.glb"}]},
      )"
      << carton << "]}}";
}

constexpr char const* kSceneLab = "tasks/grasp/grasp.superdex_lab";

// MakeScene with its hand's base at (0.3, -0.2), recorded as run on @p lab (a recorder's path).
fs::path RecordLab(fs::path const& folder, std::string const& lab) {
  std::vector<FakeEntity> scene = MakeScene(folder);
  scene[0].poses = {At(0.3f, -0.2f, 0.5f)};
  return Record(folder, scene, {0.0, 0.0, -9.81}, {{"lab", lab}});
}

TEST(ReplayExporterTest, ATableLabReplaysInItsSceneOnTheRobotsBaseWithoutChangingAnyPose) {
  TestFolder folder;
  WriteScene(folder.Path(), {{kSceneLab, 0.0}});
  // The lab as the recorder was given it, from another folder.
  fs::path const rrd = RecordLab(folder.Path(), std::string("mirror/assets/") + kSceneLab);
  Bundle bundle;
  std::string error;
  ExportOptions options = Options(folder.Path(), {rrd});
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  EXPECT_EQ(bundle.stage.renderScene, "room");
  Body const* const wall = Find(bundle, "render_scene.room/wall");
  Body const* const carton = Find(bundle, "render_scene.room/carton");
  ASSERT_NE(wall, nullptr);
  ASSERT_NE(carton, nullptr);
  EXPECT_TRUE(wall->isStatic);
  EXPECT_EQ(wall->visual.tier, Tier::Model);
  EXPECT_TRUE(wall->collision.empty());
  // The room's origin on the hand's base, its floor 1 mm over the floor's top at 0.
  mochi::Real3 const w = wall->staticPose.GetTranslation();
  EXPECT_NEAR(w[0], 0.3, 1e-6);
  EXPECT_NEAR(w[1], -0.2, 1e-6);
  EXPECT_NEAR(w[2], 0.001, 1e-6);
  mochi::Real3 const c = carton->staticPose.GetTranslation();
  EXPECT_NEAR(c[0], 1.3, 1e-6);
  EXPECT_NEAR(c[1], 1.8, 1e-6);
  EXPECT_NEAR(carton->visual.scale[0], 0.5, 1e-6);
  // Every recorded body, time and pose as without the scene.
  Bundle plain;
  options.scene = "none";
  options.out = (folder.Path() / "plain").string();
  ASSERT_TRUE(ExportAndRead(options, plain, error)) << error;
  EXPECT_TRUE(plain.stage.renderScene.empty());
  EXPECT_EQ(bundle.bodies.size(), plain.bodies.size() + 2);
  EXPECT_EQ(bundle.times, plain.times);
  EXPECT_EQ(bundle.poses, plain.poses);
  EXPECT_EQ(bundle.numTracks, plain.numTracks);
  EXPECT_EQ(bundle.stage.groundHeight, plain.stage.groundHeight);
}

TEST(ReplayExporterTest, ALabNotInTheSceneTableGetsNoScene) {
  TestFolder folder;
  WriteScene(folder.Path(), {{kSceneLab, 0.0}});
  // Not the table's lab, though its path ends in the same file name.
  fs::path const rrd = RecordLab(folder.Path(), "tasks/other/grasp.superdex_lab");
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_TRUE(bundle.stage.renderScene.empty());
  EXPECT_EQ(Find(bundle, "render_scene.room/wall"), nullptr);
  // Asked for by name, it is drawn all the same.
  ExportOptions options = Options(folder.Path(), {rrd});
  options.scene = "room";
  options.out = (folder.Path() / "named").string();
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  EXPECT_EQ(bundle.stage.renderScene, "room");
}

TEST(ReplayExporterTest, ALabThePublicTableDoesNotStageIsStagedByTheInternalTableWhenThere) {
  TestFolder folder;
  WriteScene(folder.Path(), {{kSceneLab, 0.0}});
  constexpr char const* kInternalLab = "tasks/internal/grasp/grasp.superdex_lab";
  fs::path const rrd = RecordLab(folder.Path(), kInternalLab);
  Bundle bundle;
  std::string error;
  // Without the internal table, no scene.
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_TRUE(bundle.stage.renderScene.empty());
  // The internal table names the public room by a path relative to itself.
  fs::create_directories(folder.Path() / "assets/tasks/internal");
  std::ofstream(folder.Path() / "assets/tasks/internal/render_scenes.json")
      << R"({"scenes": [{"name": "room", "prefab": "../../prefabs/r3_lab_dressing/room.superdex_prefab"}],
      "labs": [{"lab": ")"
      << kInternalLab << R"(", "scene": "room"}]})";
  ExportOptions options = Options(folder.Path(), {rrd});
  options.out = (folder.Path() / "internal").string();
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  EXPECT_EQ(bundle.stage.renderScene, "room");
  EXPECT_NE(Find(bundle, "render_scene.room/wall"), nullptr);
}

TEST(ReplayExporterTest, AFloatingHandsRoomFloorGoesUnderTheGround) {
  TestFolder folder;
  WriteScene(folder.Path(), {{kSceneLab, 0.9}});
  // A hand on a mount with nothing under it, 0.5 m over the ground at 0.
  std::vector<FakeEntity> const scene = {
      Entity("world/hand", {At(0, 0, 0.5f)}, Box({-0.05f, -0.05f, 0}, {0.05f, 0.05f, 0.1f})),
      Entity(
          "world/hand/links/finger",
          {At(0, 0, 0.2f), At(0.05f, 0, 0.2f)},
          Box({0, 0, 0}, {0.02f, 0.02f, 0.1f}))};
  fs::path const rrd = Record(folder.Path(), scene, {0.0, 0.0, -9.81}, {{"lab", kSceneLab}});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_NEAR(bundle.stage.groundHeight, -0.9, 1e-6);
  Body const* const wall = Find(bundle, "render_scene.room/wall");
  ASSERT_NE(wall, nullptr);
  EXPECT_NEAR(wall->staticPose.GetTranslation()[2], -0.899, 1e-6);
}

TEST(ReplayExporterTest, AStandInDrawsInPlaceOfItsBodiesFittedToTheirCollisionMeshes) {
  TestFolder folder;
  WriteScene(folder.Path(), {{kSceneLab, 0.0}});
  // The table's scene with a stand-in for the bucket's parts: a model 0.2 wide and 0.1 tall.
  fs::path const table = folder.Path() / kSceneTable;
  std::ofstream(table.parent_path() / "render/can.glb", std::ios::binary) << "a can";
  std::ifstream in(table);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();
  std::string const prefab = R"("prefab": "room.superdex_prefab")";
  text.replace(
      text.find(prefab),
      prefab.size(),
      prefab + R"(, "standIns": [{"bodies": "bucket.", "model": "render/can.glb",
      "modelLo": [-0.1, -0.1, 0], "modelHi": [0.1, 0.1, 0.1]}])");
  std::ofstream(table) << text;
  // A bucket of a floor and a wall, 0.4 wide and 0.3 tall, moving together; the floor carries it.
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene.push_back(Entity(
      "world/bucket.floor",
      {At(1, 0, 0), At(1.5f, 0, 0)},
      Box({-0.2f, -0.2f, 0}, {0.2f, 0.2f, 0.01f})));
  scene.push_back(Entity(
      "world/bucket.wall",
      {At(1, 0, 0), At(1.5f, 0, 0)},
      Box({0.19f, -0.2f, 0}, {0.2f, 0.2f, 0.3f})));
  fs::path const rrd = Record(folder.Path(), scene, {0.0, 0.0, -9.81}, {{"lab", kSceneLab}});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  Body const* const floor = Find(bundle, "bucket.floor");
  Body const* const wall = Find(bundle, "bucket.wall");
  Body const* const can = Find(bundle, "render_scene.room/stand_in/bucket");
  ASSERT_NE(floor, nullptr);
  ASSERT_NE(wall, nullptr);
  ASSERT_NE(can, nullptr);
  EXPECT_EQ(floor->visual.tier, Tier::Frame);
  EXPECT_EQ(wall->visual.tier, Tier::Frame);
  EXPECT_FALSE(wall->collision.empty());
  EXPECT_EQ(can->visual.tier, Tier::Model);
  EXPECT_EQ(can->track, floor->track);
  EXPECT_NEAR(can->visual.scale[0], 2.0, 1e-5);
  EXPECT_NEAR(can->visual.scale[1], 2.0, 1e-5);
  EXPECT_NEAR(can->visual.scale[2], 3.0, 1e-5);
  mochi::Real3 const at = can->visual.bodyFromModel.GetTranslation();
  EXPECT_NEAR(at[0], 0.0, 1e-5);
  EXPECT_NEAR(at[1], 0.0, 1e-5);
  EXPECT_NEAR(at[2], 0.0, 1e-5);
}

// WriteScene, with @p standIns (a JSON array) on the room scene.
void WriteSceneWithStandIns(fs::path const& folder, std::string const& standIns) {
  WriteScene(folder, {{kSceneLab, 0.0}});
  fs::path const table = folder / kSceneTable;
  std::ofstream(table.parent_path() / "render/bench.glb", std::ios::binary) << "a bench";
  std::ifstream in(table);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();
  std::string const prefab = R"("prefab": "room.superdex_prefab")";
  text.replace(text.find(prefab), prefab.size(), prefab + R"(, "standIns": )" + standIns);
  std::ofstream(table) << text;
}

TEST(ReplayExporterTest, ATabletopStandInStandsOnTheFloorUnderTheCollisionTopOnTheTablesPose) {
  TestFolder folder;
  // A bench model 1 x 0.5 x 1 m, its origin at a corner on the floor.
  WriteSceneWithStandIns(folder.Path(), R"([{"bodies": "table", "fit": "tabletop",
      "model": "render/bench.glb", "modelLo": [0, 0, 0], "modelHi": [1, 0.5, 1]}])");
  // MakeScene's floor top at 0; a tabletop slab 0.6 x 0.4, 0.04 thick, its top at 0.42.
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene.push_back(
      Entity("world/table", {At(0.5f, 0, 0.4f)}, Box({-0.3f, -0.2f, -0.02f}, {0.3f, 0.2f, 0.02f})));
  fs::path const rrd = Record(folder.Path(), scene, {0.0, 0.0, -9.81}, {{"lab", kSceneLab}});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  Body const* const table = Find(bundle, "table");
  Body const* const bench = Find(bundle, "render_scene.room/stand_in/table");
  ASSERT_NE(table, nullptr);
  ASSERT_NE(bench, nullptr);
  EXPECT_EQ(table->visual.tier, Tier::Frame);
  EXPECT_TRUE(bench->isStatic);
  EXPECT_EQ(bench->staticPose.GetTranslation(), table->staticPose.GetTranslation());
  // Footprint 0.6 x 0.4 from 1 x 0.5; height from the room floor (0.001) to the top (0.42).
  EXPECT_NEAR(bench->visual.scale[0], 0.6, 1e-5);
  EXPECT_NEAR(bench->visual.scale[1], 0.8, 1e-5);
  EXPECT_NEAR(bench->visual.scale[2], 0.419, 1e-5);
  mochi::Real3 const at = bench->visual.bodyFromModel.GetTranslation();
  EXPECT_NEAR(at[0], -0.3, 1e-5);
  EXPECT_NEAR(at[1], -0.2, 1e-5);
  EXPECT_NEAR(at[2], 0.001 - 0.4, 1e-5);
}

TEST(ReplayExporterTest, ATabletopStandInIsRefusedWhenABodyPassesUnderTheTable) {
  TestFolder folder;
  WriteSceneWithStandIns(folder.Path(), R"([{"bodies": "table", "fit": "tabletop",
      "model": "render/bench.glb", "modelLo": [0, 0, 0], "modelHi": [1, 0.5, 1]}])");
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene.push_back(
      Entity("world/table", {At(0.5f, 0, 0.4f)}, Box({-0.3f, -0.2f, -0.02f}, {0.3f, 0.2f, 0.02f})));
  // A ball rolling under the tabletop.
  scene.push_back(Entity(
      "world/ball",
      {At(1.5f, 0, 0.1f), At(0.5f, 0, 0.1f)},
      Box({-0.02f, -0.02f, -0.02f}, {0.02f, 0.02f, 0.02f})));
  fs::path const rrd = Record(folder.Path(), scene, {0.0, 0.0, -9.81}, {{"lab", kSceneLab}});
  ExportOptions const options = Options(folder.Path(), {rrd});
  std::string summary;
  std::string error;
  ASSERT_TRUE(Export(options, summary, error)) << error;
  EXPECT_NE(summary.find("ball passes under the table"), std::string::npos) << summary;
  Bundle bundle;
  ASSERT_TRUE(ReadBundle((fs::path(options.out) / kManifestFile).string(), bundle, error)) << error;
  EXPECT_EQ(Find(bundle, "render_scene.room/stand_in/table"), nullptr);
  EXPECT_NE(Find(bundle, "table")->visual.tier, Tier::Frame);
}

TEST(ReplayExporterTest, AnExactStandInIsItsBodiesCollisionShapeOnTheFirstBodysTrack) {
  TestFolder folder;
  WriteSceneWithStandIns(
      folder.Path(), R"([{"bodies": "bucket.", "fit": "exact", "color": [0.05, 0.05, 0.05]}])");
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene.push_back(Entity(
      "world/bucket.floor",
      {At(1, 0, 0), At(1.5f, 0, 0)},
      Box({-0.2f, -0.2f, 0}, {0.2f, 0.2f, 0.01f})));
  scene.push_back(Entity(
      "world/bucket.wall",
      {At(1, 0, 0), At(1.5f, 0, 0)},
      Box({0.19f, -0.2f, 0}, {0.2f, 0.2f, 0.3f})));
  fs::path const rrd = Record(folder.Path(), scene, {0.0, 0.0, -9.81}, {{"lab", kSceneLab}});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  Body const* const floor = Find(bundle, "bucket.floor");
  Body const* const bin = Find(bundle, "render_scene.room/stand_in/bucket");
  ASSERT_NE(bin, nullptr);
  EXPECT_EQ(bin->track, floor->track);
  EXPECT_EQ(floor->visual.tier, Tier::Frame);
  EXPECT_EQ(bin->visual.scale[0], 1.0f);
  EXPECT_TRUE(fs::exists(fs::path(Options(folder.Path(), {rrd}).out) / bin->visual.asset));
}

TEST(ReplayExporterTest, ALabsStagingPlacesTheRoomFloorOriginAndPropsAndHidesAndRimFitsStandIns) {
  TestFolder folder;
  WriteSceneWithStandIns(folder.Path(), R"([{"bodies": "table", "fit": "hide"},
      {"bodies": "bucket.", "fit": "rim", "model": "render/bench.glb", "modelLo": [-0.1, -0.1, 0], "modelHi": [0.1, 0.1, 0.2]}])");
  // The lab entry gets a staging: room floor at -0.5, room origin at (2, 3), a bench prop.
  fs::path const table = folder.Path() / kSceneTable;
  std::ifstream in(table);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();
  std::string const entry = R"("scene": "room", "floorBelowGround": 0.000000)";
  text.replace(text.find(entry), entry.size(), entry + R"(, "floorZ": -0.5, "roomOrigin": [2, 3],
      "props": [{"name": "bench", "model": "render/bench.glb", "translation": [0.5, 0, -0.5], "rotation": [0, 0, 0, 1]}])");
  std::ofstream(table) << text;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene.push_back(
      Entity("world/table", {At(0.5f, 0, 0.4f)}, Box({-0.3f, -0.2f, -0.02f}, {0.3f, 0.2f, 0.02f})));
  scene.push_back(Entity(
      "world/bucket.floor",
      {At(1, 0, 0), At(1.5f, 0, 0)},
      Box({-0.2f, -0.2f, 0}, {0.2f, 0.2f, 0.01f})));
  scene.push_back(Entity(
      "world/bucket.wall",
      {At(1, 0, 0), At(1.5f, 0, 0)},
      Box({0.19f, -0.2f, 0}, {0.2f, 0.2f, 0.3f})));
  fs::path const rrd = Record(folder.Path(), scene, {0.0, 0.0, -9.81}, {{"lab", kSceneLab}});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {rrd}), bundle, error)) << error;
  EXPECT_NEAR(bundle.stage.groundHeight, -0.5, 1e-6);
  Body const* const wall = Find(bundle, "render_scene.room/wall");
  ASSERT_NE(wall, nullptr);
  EXPECT_NEAR(wall->staticPose.GetTranslation()[0], 2.0, 1e-6);
  EXPECT_NEAR(wall->staticPose.GetTranslation()[1], 3.0, 1e-6);
  EXPECT_NEAR(wall->staticPose.GetTranslation()[2], -0.499, 1e-6);
  Body const* const bench = Find(bundle, "render_scene.room/prop/bench");
  ASSERT_NE(bench, nullptr);
  EXPECT_NEAR(bench->staticPose.GetTranslation()[2], -0.5, 1e-6);
  EXPECT_EQ(Find(bundle, "table")->visual.tier, Tier::Frame);
  EXPECT_EQ(Find(bundle, "render_scene.room/stand_in/table"), nullptr);
  Body const* const can = Find(bundle, "render_scene.room/stand_in/bucket");
  ASSERT_NE(can, nullptr);
  // The bucket's widest half-width 0.2 over the model's 0.1: one scale 2, on its bottom.
  EXPECT_NEAR(can->visual.scale[0], 2.0, 1e-5);
  EXPECT_NEAR(can->visual.scale[2], 2.0, 1e-5);
  EXPECT_EQ(can->track, Find(bundle, "bucket.floor")->track);
}

// The staged scene above, exported with the scene and without (--scene none): the scene bundle
// drawn barebones (StripScene) is the bundle without it.
TEST(ReplayExporterTest, ASceneBundleDrawnBarebonesIsTheBundleExportedWithoutTheScene) {
  TestFolder folder;
  WriteSceneWithStandIns(folder.Path(), R"([{"bodies": "table", "fit": "hide"},
      {"bodies": "bucket.", "fit": "rim", "model": "render/bench.glb", "modelLo": [-0.1, -0.1, 0], "modelHi": [0.1, 0.1, 0.2]}])");
  fs::path const table = folder.Path() / kSceneTable;
  std::ifstream in(table);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();
  std::string const entry = R"("scene": "room", "floorBelowGround": 0.000000)";
  text.replace(text.find(entry), entry.size(), entry + R"(, "floorZ": -0.5, "roomOrigin": [2, 3],
      "props": [{"name": "bench", "model": "render/bench.glb", "translation": [0.5, 0, -0.5], "rotation": [0, 0, 0, 1]}])");
  std::ofstream(table) << text;
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene.push_back(
      Entity("world/table", {At(0.5f, 0, 0.4f)}, Box({-0.3f, -0.2f, -0.02f}, {0.3f, 0.2f, 0.02f})));
  scene.push_back(Entity(
      "world/bucket.floor",
      {At(1, 0, 0), At(1.5f, 0, 0)},
      Box({-0.2f, -0.2f, 0}, {0.2f, 0.2f, 0.01f})));
  fs::path const rrd = Record(folder.Path(), scene, {0.0, 0.0, -9.81}, {{"lab", kSceneLab}});
  ExportOptions withScene = Options(folder.Path(), {rrd});
  ExportOptions withoutScene = withScene;
  withoutScene.scene = "none";
  withoutScene.out = (folder.Path() / "bare").string();
  Bundle room;
  Bundle bare;
  std::string error;
  ASSERT_TRUE(ExportAndRead(withScene, room, error)) << error;
  ASSERT_TRUE(ExportAndRead(withoutScene, bare, error)) << error;

  bool const stripped = StripScene(room);

  EXPECT_TRUE(stripped);
  ASSERT_EQ(room.bodies.size(), bare.bodies.size());
  for (size_t i = 0; i < bare.bodies.size(); ++i) {
    EXPECT_EQ(room.bodies[i].id, bare.bodies[i].id);
    EXPECT_EQ(room.bodies[i].visual.tier, bare.bodies[i].visual.tier) << bare.bodies[i].id;
    EXPECT_EQ(room.bodies[i].visual.asset, bare.bodies[i].visual.asset) << bare.bodies[i].id;
  }
  EXPECT_DOUBLE_EQ(room.stage.groundHeight, bare.stage.groundHeight);
  EXPECT_EQ(room.stage.renderScene, "");
}

TEST(ReplayExporterTest, AStandInGroupWhosePartTurnsOnItsCarrierGetsNoStandIn) {
  TestFolder folder;
  WriteSceneWithStandIns(
      folder.Path(), R"([{"bodies": "bucket.", "fit": "exact", "color": [0.05, 0.05, 0.05]}])");
  std::vector<FakeEntity> scene = MakeScene(folder.Path());
  scene.push_back(Entity(
      "world/bucket.floor",
      {At(1, 0, 0), At(1, 0, 0)},
      Box({-0.2f, -0.2f, 0}, {0.2f, 0.2f, 0.01f})));
  // The wall stays put but turns 90 degrees about its own origin.
  Pose turned = At(1, 0, 0);
  turned[5] = 0.70710678f;
  turned[6] = 0.70710678f;
  scene.push_back(Entity(
      "world/bucket.wall", {At(1, 0, 0), turned}, Box({0.19f, -0.2f, 0}, {0.2f, 0.2f, 0.3f})));
  fs::path const rrd = Record(folder.Path(), scene, {0.0, 0.0, -9.81}, {{"lab", kSceneLab}});
  ExportOptions const options = Options(folder.Path(), {rrd});
  std::string summary;
  std::string error;
  ASSERT_TRUE(Export(options, summary, error)) << error;
  EXPECT_NE(summary.find("its bodies move apart"), std::string::npos) << summary;
}

TEST(ReplayExporterTest, ASceneWithAnActorThatCollidesIsNotDrawnAndTheSummarySaysWhy) {
  TestFolder folder;
  WriteScene(folder.Path(), {{kSceneLab, 0.0}}, /*collider=*/true);
  fs::path const rrd = RecordLab(folder.Path(), kSceneLab);
  ExportOptions const options = Options(folder.Path(), {rrd});
  std::string summary;
  std::string error;
  ASSERT_TRUE(Export(options, summary, error)) << error;
  EXPECT_NE(
      summary.find("carton is not a fixed actor of one link that only draws"), std::string::npos)
      << summary;
  Bundle bundle;
  ASSERT_TRUE(ReadBundle((fs::path(options.out) / kManifestFile).string(), bundle, error)) << error;
  EXPECT_TRUE(bundle.stage.renderScene.empty());
  EXPECT_EQ(Find(bundle, "render_scene.room/wall"), nullptr);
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

// One episode of a soft pad, a triangle a metre wide whose third vertex rises 0.1 m a frame, frames
// 0.1 s apart, except at frame 3, which records the same surface as frame 2. Its root moves 1 cm a
// frame along x, or with @p rootStill stays put (static, though no floor).
fs::path RecordSoftPad(fs::path const& folder, bool rootStill = false) {
  rec::Recorder recorder{{.outputDirectory = folder}};
  mochi::Error error;
  auto episode = recorder.BeginEpisode({}, error);
  EXPECT_NE(episode, nullptr) << error.ToString();
  auto* const root = episode->CreateTransformSeries("world/pad", error);
  std::array<uint32_t, 3> const triangle{0, 1, 2};
  auto* const surface = episode->CreateDeformableMeshSeries(
      "world/pad/surface", 3, triangle, {255, 255, 255, 255}, error);
  std::array<mochi::real, 9> const normals{0_r, 0_r, 1_r, 0_r, 0_r, 1_r, 0_r, 0_r, 1_r};
  for (uint64_t frame = 0; frame < 5; ++frame) {
    rec::SampleTime const time{
        .frame = frame, .simulationTimeSec = 0.1 * static_cast<double>(frame)};
    auto const step = static_cast<mochi::real>(frame);
    auto const z = 0.1_r * (frame == 3 ? 2_r : step);
    std::array<mochi::real, 9> const positions{0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r, z};
    root->Append(time, {rootStill ? 0_r : 0.01_r * step, 0_r, 0.5_r}, {0_r, 0_r, 0_r, 1_r}, error);
    surface->Append(time, positions, normals, error);
  }
  episode->CommitSync(error);
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  return episode->GetOutputPath();
}

// One episode of the pad recorded as SuperDex Lab records: a frame every 0.1 s, its third vertex
// at height @p heights[f] at frame f's Record, and three physics steps 25 ms apart before each
// frame recording only the root's transform, which moves 1 cm a step, or with @p rootStill stays
// put. A height that repeats the one before is a surface the recorder leaves out.
fs::path
RecordLabPad(fs::path const& folder, std::vector<float> const& heights, bool rootStill = false) {
  rec::Recorder recorder{{.outputDirectory = folder}};
  mochi::Error error;
  auto episode = recorder.BeginEpisode({}, error);
  EXPECT_NE(episode, nullptr) << error.ToString();
  auto* const root = episode->CreateTransformSeries("world/pad", error);
  std::array<uint32_t, 3> const triangle{0, 1, 2};
  auto* const surface = episode->CreateDeformableMeshSeries(
      "world/pad/surface", 3, triangle, {255, 255, 255, 255}, error);
  std::array<mochi::real, 9> const normals{0_r, 0_r, 1_r, 0_r, 0_r, 1_r, 0_r, 0_r, 1_r};
  constexpr int kSteps = 4; // physics steps a frame
  for (uint64_t frame = 0; frame < heights.size(); ++frame) {
    for (int step = frame == 0 ? kSteps : 1; step <= kSteps; ++step) {
      double const t = 0.1 * (static_cast<double>(frame) - 1.0) + 0.025 * step;
      rec::SampleTime const time{.frame = frame, .simulationTimeSec = t};
      auto const x = rootStill ? 0_r : static_cast<mochi::real>(0.4 * t);
      root->Append(time, {x, 0_r, 0.5_r}, {0_r, 0_r, 0_r, 1_r}, error);
      if (step == kSteps) {
        std::array<mochi::real, 9> const positions{
            0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r, heights[frame]};
        surface->Append(time, positions, normals, error);
      }
    }
  }
  episode->CommitSync(error);
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  return episode->GetOutputPath();
}

// The pad's surface as exported, and its third vertex's height at playlist time @p time.
DeformingSurface ReadPadSurface(ExportOptions const& options, Bundle const& bundle) {
  Body const* pad = Find(bundle, "pad");
  EXPECT_NE(pad, nullptr);
  EXPECT_EQ(pad->visual.tier, Tier::Surface);
  DeformingSurface surface;
  EXPECT_TRUE(ReadDeformingSurface(
      (fs::path(options.out) / pad->visual.asset).string(), bundle.times.size(), surface));
  return surface;
}

double TipHeightAt(Bundle const& bundle, DeformingSurface const& surface, double time) {
  std::vector<mochi::real> positions;
  GetSurfacePositions(bundle, surface, Locate(bundle, time), positions);
  return positions[8];
}

TEST(ReplayExporterTest, ASoftActorDrawsItsSurfaceKeyframedWhereItChangesInEachEpisode) {
  TestFolder folder;
  fs::path const first = RecordSoftPad(folder.Path());
  fs::path const second = RecordSoftPad(folder.Path());
  ExportOptions const options = Options(folder.Path(), {first, second});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  // Frame 3 repeats frame 2, so the recorder left its surface out; its keyframe ends that hold.
  ExpectTimes(bundle, {0.0, 0.1, 0.2, 0.3, 0.4, 0.0, 0.1, 0.2, 0.3, 0.4});
  EXPECT_EQ(surface.samples, (std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
  EXPECT_EQ(surface.indices, (std::vector<uint32_t>{0, 1, 2}));
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.15), 0.15, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.3), 0.2, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.35), 0.3, 1e-5);
  // The second episode starts after the first's 0.4 s and its 0.5 s hold.
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.9 + 0.15), 0.15, 1e-5);
}

TEST(ReplayExporterTest, ASurfaceBlendsOverEachFramesPhysicsSteps) {
  TestFolder folder;
  ExportOptions const options =
      Options(folder.Path(), {RecordLabPad(folder.Path(), {0.0f, 0.1f, 0.2f, 0.3f, 0.4f})});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  // Keyframes at the frames' Records only, every fourth sample; the steps between blend.
  EXPECT_EQ(surface.samples, (std::vector<uint32_t>{0, 4, 8, 12, 16}));
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.125), 0.125, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.15), 0.15, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.375), 0.375, 1e-5);
}

TEST(ReplayExporterTest, ASurfaceHoldsUntilTheFrameBeforeItsNextRowThenBlendsOverOneFrame) {
  TestFolder folder;
  // Frames 3 and 4 repeat frame 2: the surface rests, then changes over frame 5's steps.
  ExportOptions const options =
      Options(folder.Path(), {RecordLabPad(folder.Path(), {0.0f, 0.1f, 0.2f, 0.2f, 0.2f, 0.5f})});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  // A keyframe at frame 4's Record (sample 16) ends the hold.
  EXPECT_EQ(surface.samples, (std::vector<uint32_t>{0, 4, 8, 16, 20}));
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.3), 0.2, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.4), 0.2, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.45), 0.35, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.475), 0.425, 1e-5);
}

TEST(ReplayExporterTest, AHoldWithNothingElseRecordedEndsAtTheFrameBeforeTheNextRow) {
  TestFolder folder;
  // As above, but nothing moves in the hold, so frames 3 and 4 recorded nothing at all.
  ExportOptions const options = Options(
      folder.Path(),
      {RecordLabPad(folder.Path(), {0.0f, 0.1f, 0.2f, 0.2f, 0.2f, 0.5f}, /*rootStill=*/true)});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  // A sample at frame 4's time (0.4 s), which the rows' even frames give, ends the hold.
  ExpectTimes(bundle, {0.0, 0.1, 0.2, 0.4, 0.5});
  EXPECT_EQ(surface.samples, (std::vector<uint32_t>{0, 1, 2, 3, 4}));
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.3), 0.2, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.45), 0.35, 1e-5);
}

TEST(ReplayExporterTest, ASurfaceWithoutVerticesIsRefused) {
  TestFolder folder;
  rec::Recorder recorder{{.outputDirectory = folder.Path()}};
  mochi::Error status;
  auto episode = recorder.BeginEpisode({}, status);
  ASSERT_NE(episode, nullptr) << status.ToString();
  auto* const root = episode->CreateTransformSeries("world/pad", status);
  auto* const surface = episode->CreateDeformableMeshSeries(
      "world/pad/surface", 0, std::span<uint32_t const>{}, {255, 255, 255, 255}, status);
  ASSERT_TRUE(status.IsOK()) << status.ToString();
  for (uint64_t frame = 0; frame < 2; ++frame) {
    rec::SampleTime const time{
        .frame = frame, .simulationTimeSec = 0.1 * static_cast<double>(frame)};
    root->Append(time, {0_r, 0_r, 0.5_r}, {0_r, 0_r, 0_r, 1_r}, status);
    surface->Append(time, {}, {}, status);
  }
  episode->CommitSync(status);
  ASSERT_TRUE(status.IsOK()) << status.ToString();
  Bundle bundle;
  std::string error;
  EXPECT_FALSE(ExportAndRead(Options(folder.Path(), {episode->GetOutputPath()}), bundle, error));
  EXPECT_NE(error.find("no vertices"), std::string::npos) << error;
}

TEST(ReplayExporterTest, ASurfaceSetsSamplesWhereItsRootStaysPutAtMostTheMaxRateApart) {
  TestFolder folder;
  ExportOptions options =
      Options(folder.Path(), {RecordSoftPad(folder.Path(), /*rootStill=*/true)});
  options.maxRateHz = 5.0;
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  // The surface's rows at 0, 0.1, 0.2 and 0.4 s, at most 5 a second, besides frame 3 (0.3 s), where
  // its hold from 0.2 s ends: the sample a hold starts or ends at is kept at any rate.
  ExpectTimes(bundle, {0.0, 0.2, 0.3, 0.4});
  EXPECT_EQ(surface.samples, (std::vector<uint32_t>{0, 1, 2, 3}));
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.3), 0.2, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.35), 0.3, 1e-5);
}

// The pad's surface at one row: its frame, time [s] and third vertex's height [m].
struct PadRow {
  uint64_t frame = 0;
  double time = 0.0;
  float height = 0.0f;
};

// One episode of the pad, row by row: its root's transform at each of @p root (moving 1 cm along x
// a row, @p rootZ high), its surface (triangle @p triangle) at each of @p rows, and a Record
// (data/physics/frames, as PhysicsRecorder writes every frame) at each of @p records.
struct PadEpisode {
  std::vector<rec::SampleTime> root;
  std::vector<PadRow> rows;
  std::vector<rec::SampleTime> records;
  float rootZ = 0.5f;
  std::array<uint32_t, 3> triangle{0, 1, 2};
};

rec::SampleTime When(uint64_t frame, double seconds) {
  return {.frame = frame, .simulationTimeSec = seconds};
}

fs::path RecordPad(fs::path const& folder, PadEpisode const& pad) {
  rec::Recorder recorder{{.outputDirectory = folder}};
  mochi::Error error;
  auto episode = recorder.BeginEpisode({}, error);
  EXPECT_NE(episode, nullptr) << error.ToString();
  auto* const root = episode->CreateTransformSeries("world/pad", error);
  auto* const surface = pad.rows.empty()
      ? nullptr
      : episode->CreateDeformableMeshSeries(
            "world/pad/surface", 3, pad.triangle, {255, 255, 255, 255}, error);
  auto* const records = pad.records.empty()
      ? nullptr
      : episode->CreateScalarSeries(
            "data/physics/frames",
            {Field("superdex.archetypes.PhysicsFrame", "superdex.physics.step_dt_sec")},
            error);
  // Every row in time order: 0 a root's, 1 a surface's, 2 a Record, with its index.
  std::vector<std::tuple<uint64_t, double, int, size_t>> order;
  for (size_t i = 0; i < pad.root.size(); ++i) {
    order.emplace_back(pad.root[i].frame, pad.root[i].simulationTimeSec, 0, i);
  }
  for (size_t i = 0; i < pad.rows.size(); ++i) {
    order.emplace_back(pad.rows[i].frame, pad.rows[i].time, 1, i);
  }
  for (size_t i = 0; i < pad.records.size(); ++i) {
    order.emplace_back(pad.records[i].frame, pad.records[i].simulationTimeSec, 2, i);
  }
  std::sort(order.begin(), order.end());
  std::array<mochi::real, 9> const normals{0_r, 0_r, 1_r, 0_r, 0_r, 1_r, 0_r, 0_r, 1_r};
  for (auto const& [frame, time, kind, i] : order) {
    rec::SampleTime const at{.frame = frame, .simulationTimeSec = time};
    if (kind == 0) {
      auto const x = 0.01_r * static_cast<mochi::real>(i);
      root->Append(at, {x, 0_r, pad.rootZ}, {0_r, 0_r, 0_r, 1_r}, error);
    } else if (kind == 1) {
      std::array<mochi::real, 9> const positions{
          0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r, pad.rows[i].height};
      surface->Append(at, positions, normals, error);
    } else {
      std::array<mochi::real, 1> const step{0.005_r};
      std::array<mochi::Span<mochi::real const>, 1> const fields{step};
      records->Append(at, fields, error);
    }
  }
  episode->CommitSync(error);
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  return episode->GetOutputPath();
}

// Frames 10 to 13 at 1.000, 1.090, 1.095 and 1.100 s; the root moves at frame 11, and the surface
// rests from frame 10 until frame 13.
PadEpisode UnevenFrames() {
  PadEpisode pad;
  pad.root = {When(10, 1.0), When(11, 1.09)};
  pad.rows = {{10, 1.0, 0.0f}, {13, 1.1, 0.3f}};
  return pad;
}

TEST(ReplayExporterTest, AHoldEndsAtItsLastFramesRecordWhenFramesAreUneven) {
  TestFolder folder;
  PadEpisode pad = UnevenFrames();
  pad.records = {When(10, 1.0), When(11, 1.09), When(12, 1.095), When(13, 1.1)};
  ExportOptions const options = Options(folder.Path(), {RecordPad(folder.Path(), pad)});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  // Frame 12's Record (1.095 s) ends the hold.
  ExpectTimes(bundle, {0.0, 0.09, 0.095, 0.1});
  EXPECT_EQ(surface.samples, (std::vector<uint32_t>{0, 2, 3}));
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.095), 0.0, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.0975), 0.15, 1e-5);
}

TEST(ReplayExporterTest, WithoutRecordsAHoldEndsBetweenTheSamplesAroundIt) {
  TestFolder folder;
  ExportOptions const options = Options(folder.Path(), {RecordPad(folder.Path(), UnevenFrames())});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  // Evenly spaced frames would end the hold at 1.067 s, before frame 11's sample: it ends at
  // that sample's time instead, so times stay in order.
  ExpectTimes(bundle, {0.0, 0.09, 0.09, 0.1});
  EXPECT_EQ(surface.samples, (std::vector<uint32_t>{0, 2, 3}));
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.095), 0.15, 1e-5);
}

TEST(ReplayExporterTest, TheChangedRowAfterAHoldIsKeptAtAnyRate) {
  TestFolder folder;
  // Frames at 120 Hz with the root moving every frame, and the surface's rows at frames 10, 20 and
  // 21 (its tip at 0, 8 and 2 cm), thinned to 60 Hz.
  PadEpisode pad;
  for (uint64_t frame = 0; frame <= 21; ++frame) {
    pad.root.push_back(When(frame, static_cast<double>(frame) / 120.0));
  }
  pad.rows = {{10, 10.0 / 120.0, 0.0f}, {20, 20.0 / 120.0, 0.08f}, {21, 21.0 / 120.0, 0.02f}};
  ExportOptions options = Options(folder.Path(), {RecordPad(folder.Path(), pad)});
  options.maxRateHz = 60.0;
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 19.0 / 120.0), 0.0, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 20.0 / 120.0), 0.08, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 21.0 / 120.0), 0.02, 1e-5);
}

TEST(ReplayExporterTest, AnEpisodeRunsToItsLastRecordAfterEverythingRests) {
  TestFolder folder;
  // The pad deforms at frame 1 and then rests, while frames go on to frame 10, 0.1 s apart.
  PadEpisode pad;
  for (uint64_t frame = 0; frame <= 10; ++frame) {
    pad.records.push_back(When(frame, 0.1 * static_cast<double>(frame)));
  }
  pad.root = {When(0, 0.0)};
  pad.rows = {{0, 0.0, 0.0f}, {1, 0.1, 0.1f}};
  ExportOptions const options = Options(folder.Path(), {RecordPad(folder.Path(), pad)});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  EXPECT_NEAR(GetDuration(bundle), 1.0, 1e-9);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.7), 0.1, 1e-5);
}

TEST(ReplayExporterTest, BeforeItsFirstRowASurfaceDrawsThatRow) {
  TestFolder folder;
  // The root moves from frame 0, 0.1 s apart; the surface is recorded from frame 3 (its tip at
  // 0.2 m) and changes at frame 4 (0.6 m).
  PadEpisode pad;
  for (uint64_t frame = 0; frame <= 4; ++frame) {
    pad.root.push_back(When(frame, 0.1 * static_cast<double>(frame)));
  }
  pad.rows = {{3, 0.3, 0.2f}, {4, 0.4, 0.6f}};
  ExportOptions const options = Options(folder.Path(), {RecordPad(folder.Path(), pad)});
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(options, bundle, error)) << error;
  DeformingSurface const surface = ReadPadSurface(options, bundle);
  EXPECT_EQ(surface.samples, (std::vector<uint32_t>{0, 3, 4}));
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.1), 0.2, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.3), 0.2, 1e-5);
  EXPECT_NEAR(TipHeightAt(bundle, surface, 0.35), 0.4, 1e-5);
}

TEST(ReplayExporterTest, TheStageCoversASurfacesWholeMotionAndItsFirstRowPlacesTheGround) {
  TestFolder folder;
  // A pad resting 0.3 m down whose tip rises 0.3 m, then sinks 0.2 m below where it started.
  PadEpisode pad;
  pad.rootZ = -0.3f;
  pad.root = {When(0, 0.0)};
  pad.rows = {{0, 0.0, 0.0f}, {1, 0.1, 0.3f}, {2, 0.2, -0.2f}};
  Bundle bundle;
  std::string error;
  ASSERT_TRUE(ExportAndRead(Options(folder.Path(), {RecordPad(folder.Path(), pad)}), bundle, error))
      << error;
  EXPECT_NEAR(bundle.stage.hi[2], 0.0, 1e-5);
  EXPECT_NEAR(bundle.stage.lo[2], -0.5, 1e-5);
  EXPECT_NEAR(bundle.stage.groundHeight, -0.3, 1e-5);
}

TEST(ReplayExporterTest, EpisodesWhoseSurfacesDifferAreRefused) {
  TestFolder folder;
  PadEpisode pad;
  pad.root = {When(0, 0.0), When(1, 0.1)};
  pad.rows = {{0, 0.0, 0.0f}, {1, 0.1, 0.1f}};
  fs::path const first = RecordPad(folder.Path(), pad);
  // Its triangle wound the other way.
  PadEpisode other = pad;
  other.triangle = {0, 2, 1};
  ExpectDrawnDifferently(
      folder.Path(), first, RecordPad(folder.Path(), other), "world/pad/surface");
  // No surface at all.
  other = pad;
  other.rows.clear();
  ExpectDrawnDifferently(
      folder.Path(), first, RecordPad(folder.Path(), other), "world/pad/surface");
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
