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

#include <superdex_recorder/episode_reader.h>
#include <superdex_recorder/physics_recorder.h>

#include <mochi_physics/mochi_physics_experimental.h>
#include <superdex_physics.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace superdex::recorder {
namespace {

constexpr std::array<real, 24> kCoordinates = {
    -0.1_r, -0.1_r, -0.1_r, +0.1_r, -0.1_r, -0.1_r, -0.1_r, +0.1_r, -0.1_r, +0.1_r, +0.1_r, -0.1_r,
    -0.1_r, -0.1_r, +0.1_r, +0.1_r, -0.1_r, +0.1_r, -0.1_r, +0.1_r, +0.1_r, +0.1_r, +0.1_r, +0.1_r,
};

constexpr std::array<int, 36> kConnectivity = {
    0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 5, 0, 5, 4,
    2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5,
};

constexpr std::array<real, 12> kTetCoordinates =
    {0_r, 0_r, 0_r, 0.1_r, 0_r, 0_r, 0_r, 0.1_r, 0_r, 0_r, 0_r, 0.1_r};

constexpr std::array<int, 4> kTetConnectivity = {0, 1, 2, 3};

class TemporaryDirectory final {
 public:
  TemporaryDirectory() {
    auto const suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    _path = std::filesystem::temp_directory_path() /
        ("superdex_recorder_physics_test_" + std::to_string(suffix) + "_" +
         std::to_string(std::random_device{}()));
    std::filesystem::create_directories(_path);
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(_path, error);
  }

  [[nodiscard]] std::filesystem::path const& Path() const {
    return _path;
  }

 private:
  std::filesystem::path _path;
};

class PhysicsRecorderTest : public testing::Test {
 protected:
  void SetUp() override {
    context = CreateContext(0);
    ASSERT_NE(context, nullptr);
    scene = context->CreateScene("recorder physics test");
    ASSERT_NE(scene, nullptr);
  }

  void TearDown() override {
    if (scene != nullptr) {
      for (Actor* actor : actors) {
        scene->DestroyActor(actor);
      }
      context->DestroyScene(scene);
    }
    if (context != nullptr) {
      DestroyContext(context);
    }
  }

  Actor* CreateRigidActor(std::string_view name, ShapeHandle shape, bool isStatic = false) {
    RigidActorParams params;
    params.name = name;
    params.shape = std::move(shape);
    params.density = 1000_r;
    params.isStatic = isStatic;
    Actor* const actor = scene->CreateRigidActor(params, error);
    if (actor != nullptr) {
      actors.push_back(actor);
    }
    return actor;
  }

  Actor* CreateSoftActor(std::string_view name) {
    SoftActorParams params;
    params.name = name;
    params.shape = context->CreateTetMeshShape(kTetCoordinates, kTetConnectivity, error);
    Actor* const actor = scene->CreateSoftActor(params, error);
    if (actor != nullptr) {
      actors.push_back(actor);
    }
    return actor;
  }

  // A 30 cm rod along x with a tubular contact skin.
  Actor* CreateRodActor(std::string_view name, Real3 const& position) {
    std::array<Real3, 7> nodes{};
    for (size_t i = 0; i < nodes.size(); ++i) {
      nodes[i] = {0.05_r * static_cast<real>(i), 0_r, 0_r};
    }
    ModelData const model =
        experimental::GenerateTubularRodModelData(nodes, {}, 0.01_r, 8, false, error);
    RodActorParams params;
    params.name = name;
    params.shape = context->CreateModelShape(model, error);
    params.worldFromLocal = TransformRT{Quaternion{}, position};
    params.colliderType = ColliderType::PointCloud;
    params.useContactSkin = true;
    Actor* const actor = scene->CreateRodActor(params, error);
    if (actor != nullptr) {
      actors.push_back(actor);
    }
    return actor;
  }

  Context* context = nullptr;
  Scene* scene = nullptr;
  std::vector<Actor*> actors;
  Error error;
};

TEST_F(PhysicsRecorderTest, CommitsWholeSceneWithoutExplicitActorRegistration) {
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  Actor* const cube = CreateRigidActor("cube", shape);
  ShapeHandle const plane = context->CreatePlaneShape({0_r, 0_r, 1_r}, 0_r, error);
  Actor* const ground = CreateRigidActor("ground", plane, true);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_NE(cube, nullptr);
  ASSERT_NE(ground, nullptr);

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_NE(episode, nullptr);
  PhysicsRecorder physics{*episode, *scene, error};
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  physics.Record({.frame = 0, .simulationTimeSec = 0.0}, error);
  scene->Step(0.01);
  physics.Record({.frame = 1, .simulationTimeSec = scene->GetTotalSimulationTime()}, error);
  episode->CommitSync(error);

  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_TRUE(std::filesystem::exists(episode->GetOutputPath()));
}

TEST_F(PhysicsRecorderTest, RecordsTransformsAtThePhysicsStepsBetweenRecords) {
  scene->SetGravity({0_r, 0_r, -9.81_r});
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  ASSERT_NE(CreateRigidActor("cube", shape), nullptr);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_NE(episode, nullptr);
  PhysicsRecorder physics{*episode, *scene, error};
  // Three physics steps to frame 1: transforms after the first two, everything after the last.
  // Record still takes frame 1, which only RecordTransforms has used.
  physics.Record({.frame = 0, .simulationTimeSec = 0.0}, error);
  for (uint64_t step = 1; step <= 3; ++step) {
    scene->Step(0.01);
    SampleTime const time{.frame = 1, .simulationTimeSec = scene->GetTotalSimulationTime()};
    if (step < 3) {
      physics.RecordTransforms(time, error);
    } else {
      physics.Record(time, error);
    }
  }
  episode->CommitSync(error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  auto const reader = EpisodeReader::Open(episode->GetOutputPath(), error);
  ASSERT_NE(reader, nullptr) << error.ToString();

  ScalarRows const transforms = reader->ReadScalars("world/cube", "Transform3D:translation", error);
  ScalarRows const states = reader->ReadScalars(
      "data/physics/actors/cube", "superdex.physics.root_translation_xyz", error);

  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(transforms.frames, (std::vector<int64_t>{0, 1, 1, 1}));
  EXPECT_EQ(states.frames, (std::vector<int64_t>{0, 1}));
  // The cube falls, and the last transform is the state Record wrote.
  for (size_t row = 1; row < transforms.GetNumRows(); ++row) {
    EXPECT_LT(transforms.GetRow(row)[2], transforms.GetRow(row - 1)[2]);
  }
  EXPECT_NEAR(transforms.GetRow(3)[2], states.GetRow(1)[2], 1e-6);
}

TEST_F(PhysicsRecorderTest, ListsTheBodiesItRecordsByEntityPath) {
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  Actor* const first = CreateRigidActor("cube", shape);
  Actor* const second = CreateRigidActor("cube", shape);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_NE(episode, nullptr);

  PhysicsRecorder const physics{*episode, *scene, error};

  ASSERT_TRUE(error.IsOK()) << error.ToString();
  // Two actors of one name get distinct IDs, numbered in the order the recorder lists them (the
  // scene's order, not their creation's).
  std::vector<std::string> paths;
  std::set<ActorHandle> recorded;
  for (RecordedBody const& body : physics.GetBodies()) {
    EXPECT_FALSE(body.link.IsValid());
    paths.push_back(body.entityPath);
    recorded.insert(body.actor);
  }
  EXPECT_EQ(paths, (std::vector<std::string>{"world/cube", "world/cube_1"}));
  EXPECT_EQ(recorded, (std::set<ActorHandle>{first->GetHandle(), second->GetHandle()}));
}

TEST_F(PhysicsRecorderTest, RecordsASkinThatItsLinksPose) {
  // Two links on a revolute joint, under a strip of skin: its middle vertices follow both links,
  // its ends one each.
  ShapeHandle const box = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  MeshData skinMesh;
  skinMesh.nodesPerElement = 3;
  skinMesh.coordinates = {
      0_r,
      0.2_r,
      -0.1_r,
      0_r,
      0.2_r,
      0.1_r,
      0.5_r,
      0.2_r,
      -0.1_r,
      0.5_r,
      0.2_r,
      0.1_r,
      1_r,
      0.2_r,
      -0.1_r,
      1_r,
      0.2_r,
      0.1_r};
  skinMesh.connectivity = {0, 2, 1, 1, 2, 3, 2, 4, 3, 3, 4, 5};
  skinMesh.skinning = SkinningData{};
  skinMesh.skinning->weightsPerNode = 2;
  skinMesh.skinning->indices = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
  skinMesh.skinning->weights = {1_r, 0_r, 1_r, 0_r, 0.5_r, 0.5_r, 0.5_r, 0.5_r, 0_r, 1_r, 0_r, 1_r};
  ArticulatedActorParams params;
  params.name = "arm";
  params.worldFromRoot = TransformRT{Real3{0_r, 0_r, 1_r}};
  params.joints = {
      {.name = "base", .type = ArticulatedJointType::Hard},
      {.name = "elbow",
       .type = ArticulatedJointType::Revolute,
       .parentLinkFromJoint = TransformRT{Real3{0.5_r, 0_r, 0_r}},
       .axis = {0_r, 0_r, 1_r}},
  };
  params.links = {
      {.name = "base", .parentLink = -1, .shape = box, .density = 500_r},
      {.name = "forearm", .parentLink = 0, .shape = box, .density = 500_r},
  };
  params.skin = ArticulatedSkinParams{.shape = context->CreateMeshShape(skinMesh, error)};
  Actor* const arm = scene->CreateArticulatedActor(params, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  actors.push_back(arm);
  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_NE(episode, nullptr);
  {
    PhysicsRecorder physics{*episode, *scene, error};
    physics.Record({.frame = 0, .simulationTimeSec = 0.0}, error);
  }
  episode->CommitSync(error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  auto const reader = EpisodeReader::Open(episode->GetOutputPath(), error);
  ASSERT_NE(reader, nullptr) << error.ToString();
  auto const read = [&](std::string const& component) {
    return reader->ReadStaticScalars("world/arm", "superdex.physics." + component, error);
  };
  auto const readIndices = [&](std::string const& component) {
    return reader->ReadStaticIndices("world/arm", "superdex.physics." + component, error);
  };
  std::vector<double> const rest = read("skin_rest_positions_xyz");
  std::vector<uint32_t> const triangles = readIndices("skin_triangle_indices");
  std::vector<uint32_t> const bones = readIndices("skin_vertex_bones");
  std::vector<double> const weights = read("skin_vertex_weights");
  std::vector<double> const restTranslations = read("skin_bone_rest_translations_xyz");
  std::vector<double> const restQuaternions = read("skin_bone_rest_quaternions_xyzw");
  std::vector<std::string> const boneLinks =
      reader->ReadStaticTexts("world/arm", "superdex.physics.skin_bones", error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(
      triangles, std::vector<uint32_t>(skinMesh.connectivity.begin(), skinMesh.connectivity.end()));
  EXPECT_EQ(
      bones,
      std::vector<uint32_t>(skinMesh.skinning->indices.begin(), skinMesh.skinning->indices.end()));
  EXPECT_EQ(
      boneLinks,
      (std::vector<std::string>{"world/arm/links/base", "world/arm/links/base/forearm"}));

  // Posed by its links from the recorded rest data, the skin is where Mochi has it.
  arm->SetArticulatedPoseFromJoints(std::array{0.7_r}, error);
  std::array<TransformRT, 2> worldFromLinks;
  arm->GetArticulatedLinkTransforms(worldFromLinks, error);
  arm->RegisterQueryAndCompute(QueryType::SurfaceNodePositions, error);
  Span<real const> const posed = arm->GetSurfaceMeshNodePositionsLocal(error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_EQ(posed.size(), rest.size());
  // The forearm's end has moved.
  EXPECT_GT(std::abs(posed[12] - static_cast<real>(rest[12])), 0.1_r);
  TransformRT const rootFromWorld = Invert(arm->GetRootTransform());
  size_t const perVertex = bones.size() * 3 / rest.size();
  for (size_t v = 0; v < rest.size() / 3; ++v) {
    Real3 expected{0_r, 0_r, 0_r};
    for (size_t k = 0; k < perVertex; ++k) {
      size_t const b = bones[v * perVertex + k];
      TransformRT const restPose{
          Quaternion{
              static_cast<real>(restQuaternions[4 * b]),
              static_cast<real>(restQuaternions[4 * b + 1]),
              static_cast<real>(restQuaternions[4 * b + 2]),
              static_cast<real>(restQuaternions[4 * b + 3])},
          Real3{
              static_cast<real>(restTranslations[3 * b]),
              static_cast<real>(restTranslations[3 * b + 1]),
              static_cast<real>(restTranslations[3 * b + 2])}};
      Real3 const x{
          static_cast<real>(rest[3 * v]),
          static_cast<real>(rest[3 * v + 1]),
          static_cast<real>(rest[3 * v + 2])};
      expected += static_cast<real>(weights[v * perVertex + k]) *
          (rootFromWorld * worldFromLinks[b] * Invert(restPose)).TransformPoint(x);
    }
    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR(expected[i], posed[3 * v + i], 1e-5) << "vertex " << v;
    }
  }
}

TEST_F(PhysicsRecorderTest, RecordFailsAfterRecordedActorIsDestroyed) {
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  Actor* const cube = CreateRigidActor("cube", shape);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_NE(cube, nullptr);

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_NE(episode, nullptr);
  PhysicsRecorder physics{*episode, *scene, {.recordContactForces = true}, error};
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  scene->DestroyActor(cube);
  std::erase(actors, cube);
  physics.Record({.frame = 0, .simulationTimeSec = 0.0}, error);

  EXPECT_FALSE(error.IsOK());
}

// Each frame holds one state: a Record at a frame no later than the previous one's fails and writes
// nothing, and the next frame records as usual.
TEST_F(PhysicsRecorderTest, RecordTakesEachFrameOnce) {
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  ASSERT_NE(CreateRigidActor("cube", shape), nullptr);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_NE(episode, nullptr);
  Error repeated;
  {
    PhysicsRecorder physics{*episode, *scene, error};
    physics.Record({.frame = 7, .simulationTimeSec = 0.1}, error);
    physics.Record({.frame = 7, .simulationTimeSec = 0.2}, repeated);
    physics.Record({.frame = 8, .simulationTimeSec = 0.2}, error);
  }
  episode->CommitSync(error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_NE(repeated.ToString().find("frames must increase"), std::string::npos)
      << repeated.ToString();

  auto const recording = EpisodeReader::Open(episode->GetOutputPath(), error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ScalarRows const frames =
      recording->ReadScalars("data/physics/frames", "superdex.physics.step_dt_sec", error);
  ScalarRows const states = recording->ReadScalars(
      "data/physics/actors/cube", "superdex.physics.root_translation_xyz", error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  std::vector<int64_t> const expectedFrames{7, 8};
  std::vector<int64_t> const expectedTimesNs{100'000'000, 200'000'000}; // 0.1 s, 0.2 s
  EXPECT_EQ(frames.frames, expectedFrames);
  EXPECT_EQ(states.frames, expectedFrames);
  EXPECT_EQ(states.simulationTimesNs, expectedTimesNs);
}

/* The values of the last row at or before `frame`. */
std::vector<double> GetHeldRow(ScalarRows const& rows, int64_t frame) {
  auto const after = std::ranges::upper_bound(rows.frames, frame);
  if (after == rows.frames.begin()) {
    return {};
  }
  auto const row = rows.GetRow(static_cast<size_t>(after - rows.frames.begin() - 1));
  return {row.begin(), row.end()};
}

TEST_F(PhysicsRecorderTest, RecordsAStaticActorWhenItMoves) {
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  Actor* const bucket = CreateRigidActor("bucket", shape, true);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_NE(bucket, nullptr);

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_NE(episode, nullptr);
  std::vector<std::vector<double>> livePositions;
  {
    PhysicsRecorder physics{*episode, *scene, error};
    for (uint64_t frame = 0; frame < 6; ++frame) {
      if (frame > 0) {
        scene->Step(0.01);
      }
      // Moved between steps: at once at frame 2, and over the next step at frame 4.
      if (frame == 2 || frame == 4) {
        real const x = frame == 2 ? 0.3_r : -0.2_r;
        bucket->SetRootTransform(TransformRT{Quaternion{}, Real3{x, 0.1_r, 0_r}}, error);
      }
      if (frame == 2) {
        bucket->SetVelocity(Real3{}, Real3{}, error);
      }
      physics.Record({.frame = frame, .simulationTimeSec = scene->GetTotalSimulationTime()}, error);
      Real3 const position = bucket->GetRootTransform().GetTranslation();
      livePositions.push_back({position[0], position[1], position[2]});
    }
  }
  episode->CommitSync(error);
  auto const recording = EpisodeReader::Open(episode->GetOutputPath(), error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ScalarRows const states = recording->ReadScalars(
      "data/physics/actors/bucket", "superdex.physics.root_translation_xyz", error);
  ScalarRows const transforms =
      recording->ReadScalars("world/bucket", "Transform3D:translation", error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  for (int64_t frame = 0; frame < 6; ++frame) {
    std::vector<double> const& live = livePositions[static_cast<size_t>(frame)];
    EXPECT_EQ(GetHeldRow(states, frame), live) << "frame " << frame;
    std::vector<double> const drawn = GetHeldRow(transforms, frame);
    ASSERT_EQ(drawn.size(), 3) << "frame " << frame;
    for (size_t axis = 0; axis < 3; ++axis) {
      EXPECT_EQ(drawn[axis], static_cast<float>(live[axis])) << "frame " << frame;
    }
  }
  // Its pose only, at the first frame and at each move.
  EXPECT_EQ(states.frames, (std::vector<int64_t>{0, 2, 4}));
}

TEST_F(PhysicsRecorderTest, RecordsSoftActors) {
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  ASSERT_NE(CreateRigidActor("cube", shape), nullptr);
  ASSERT_NE(CreateSoftActor("soft"), nullptr);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_NE(episode, nullptr);
  PhysicsRecorder physics{*episode, *scene, error};
  physics.Record({.frame = 0, .simulationTimeSec = 0.0}, error);
  scene->Step(0.01);
  physics.Record({.frame = 1, .simulationTimeSec = scene->GetTotalSimulationTime()}, error);
  episode->CommitSync(error);

  EXPECT_TRUE(error.IsOK()) << error.ToString();
}

TEST_F(PhysicsRecorderTest, RecordsContactsWithRodActors) {
  ShapeHandle const plane = context->CreatePlaneShape({0_r, 1_r, 0_r}, 0_r, error);
  ASSERT_NE(CreateRigidActor("ground", plane, true), nullptr);
  // Touching the ground with its contact skin.
  ASSERT_NE(CreateRodActor("rod", {0_r, 0.01_r, 0_r}), nullptr);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_NE(episode, nullptr);
  PhysicsRecorder physics{*episode, *scene, {.recordContactForces = true}, error};
  scene->Step(0.01);
  physics.Record({.frame = 1, .simulationTimeSec = scene->GetTotalSimulationTime()}, error);
  episode->CommitSync(error);
  auto const recording = EpisodeReader::Open(episode->GetOutputPath(), error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  EXPECT_EQ(
      recording->ReadStaticTexts(
          "data/physics/contacts", "superdex.physics.contact_body_paths", error),
      (std::vector<std::string>{"world/ground", "world/rod"}));
  ScalarRows const bodyA = recording->ReadScalars(
      "data/physics/contacts", "superdex.physics.contact_body_a_indices", error);
  ScalarRows const bodyB = recording->ReadScalars(
      "data/physics/contacts", "superdex.physics.contact_body_b_indices", error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_EQ(bodyA.GetNumRows(), 1);
  size_t const numContacts = bodyA.GetRow(0).size();
  EXPECT_GT(numContacts, 0);
  // Every contact is between the ground (0) and the rod (1).
  EXPECT_EQ(
      std::vector<double>(bodyA.GetRow(0).begin(), bodyA.GetRow(0).end()),
      std::vector<double>(numContacts, 0.0));
  EXPECT_EQ(
      std::vector<double>(bodyB.GetRow(0).begin(), bodyB.GetRow(0).end()),
      std::vector<double>(numContacts, 1.0));
}

TEST_F(PhysicsRecorderTest, RecordsEachRodSelfContactOnce) {
  // A rod folded into a hairpin, whose legs press into each other.
  constexpr int kNumNodes = 21;
  constexpr int kTurn = kNumNodes / 2;
  constexpr real kSegment = 0.02_r;
  constexpr real kRadius = 0.005_r;
  std::array<Real3, kNumNodes> nodes{};
  std::array<real, 3 * kNumNodes> displacements{};
  for (int i = 0; i < kNumNodes; ++i) {
    nodes[i] = {kSegment * static_cast<real>(i), 0_r, 0_r};
    Real3 const folded = i <= kTurn
        ? nodes[i]
        : Real3{kSegment * (static_cast<real>(kNumNodes - 1 - i) + 0.5_r), 1.8_r * kRadius, 0_r};
    for (int k = 0; k < 3; ++k) {
      displacements[3 * i + k] = folded[k] - nodes[i][k];
    }
  }
  std::array<real, 3 * (kNumNodes - 1)> axes{};
  for (int element = 0; element + 1 < kNumNodes; ++element) {
    axes[3 * element + 2] = 1_r;
  }
  RodActorParams params;
  params.name = "rod";
  params.shape = context->CreateModelShape(
      experimental::GenerateTubularRodModelData(nodes, {}, kRadius, 8, false, error), error);
  params.colliderType = ColliderType::PointCloud;
  params.pointCloudCollider.radius = kRadius;
  params.pointCloudCollider.selfContact = true;
  params.useContactSkin = true;
  Actor* const rod = scene->CreateRodActor(params, error);
  ASSERT_NE(rod, nullptr);
  actors.push_back(rod);
  rod->SetRodPose(displacements, axes, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_NE(episode, nullptr);
  PhysicsRecorder physics{*episode, *scene, {.recordContactForces = true}, error};
  scene->Step(1e-3_r);
  physics.Record({.frame = 1, .simulationTimeSec = scene->GetTotalSimulationTime()}, error);
  size_t const numMochiContacts = rod->GetContactPointsWorld(error).size();
  episode->CommitSync(error);
  auto const recording = EpisodeReader::Open(episode->GetOutputPath(), error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  auto const read = [&](char const* field) {
    ScalarRows const rows = recording->ReadScalars("data/physics/contacts", field, error);
    EXPECT_EQ(rows.GetNumRows(), 1);
    return std::vector<double>(rows.GetRow(0).begin(), rows.GetRow(0).end());
  };
  std::vector<double> const bodyA = read("superdex.physics.contact_body_a_indices");
  std::vector<double> const bodyB = read("superdex.physics.contact_body_b_indices");
  std::vector<double> const positionA = read("superdex.physics.contact_position_a_world_xyz");
  std::vector<double> const positionB = read("superdex.physics.contact_position_b_world_xyz");
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  EXPECT_GT(bodyA.size(), 0);
  EXPECT_EQ(bodyA.size(), numMochiContacts);
  EXPECT_EQ(bodyA, std::vector<double>(bodyA.size(), 0.0));
  EXPECT_EQ(bodyB, std::vector<double>(bodyA.size(), 0.0));
  // Each self-contact is recorded once.
  ASSERT_EQ(positionA.size(), 3 * bodyA.size());
  ASSERT_EQ(positionB.size(), 3 * bodyA.size());
  std::set<std::array<double, 6>> distinct;
  for (size_t i = 0; i < bodyA.size(); ++i) {
    distinct.insert(
        {positionA[3 * i],
         positionA[3 * i + 1],
         positionA[3 * i + 2],
         positionB[3 * i],
         positionB[3 * i + 1],
         positionB[3 * i + 2]});
  }
  EXPECT_EQ(distinct.size(), bodyA.size());
}

TEST_F(PhysicsRecorderTest, ContactRecordingRejectsActorsOfOtherTypes) {
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  ASSERT_NE(CreateRigidActor("cube", shape), nullptr);
  ASSERT_NE(CreateSoftActor("soft"), nullptr);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_NE(episode, nullptr);
  PhysicsRecorder physics{*episode, *scene, {.recordContactForces = true}, error};

  EXPECT_NE(
      error.ToString().find("Contact recording supports only rigid, articulated and rod actors."),
      std::string::npos)
      << error.ToString();
}

TEST_F(PhysicsRecorderTest, ExcludedActorsAreOmittedFromRecording) {
  ShapeHandle const shape = context->CreateTriMeshShape(kCoordinates, kConnectivity, error);
  Actor* const active = CreateRigidActor("active_obj", shape);
  Actor* const parked = CreateRigidActor("parked_obj", shape);
  ASSERT_NE(active, nullptr);
  ASSERT_NE(parked, nullptr);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  TemporaryDirectory directory;
  Recorder recorder{{.outputDirectory = directory.Path()}};
  auto episode = recorder.BeginEpisode({}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_NE(episode, nullptr);

  PhysicsRecorderConfig config;
  config.spawnNames = {{active->GetHandle(), "item"}};
  config.excludedActors = {parked->GetHandle()};
  PhysicsRecorder physics{*episode, *scene, config, error};
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  physics.Record({.frame = 0, .simulationTimeSec = 0.0}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_EQ(physics.GetBodies().size(), 1u);
  EXPECT_EQ(physics.GetBodies()[0].actor.value, active->GetHandle().value);
  episode->CommitSync(error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  auto recording = EpisodeReader::Open(episode->GetOutputPath(), error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  ScalarRows const activeRows = recording->ReadScalars(
      "data/physics/actors/item", "superdex.physics.root_translation_xyz", error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(activeRows.GetNumRows(), 1u);
  mochi::Error missingErr;
  ScalarRows const parkedRows = recording->ReadScalars(
      "data/physics/actors/parked_obj", "superdex.physics.root_translation_xyz", missingErr);
  EXPECT_EQ(parkedRows.GetNumRows(), 0u);
}

} // namespace
} // namespace superdex::recorder
