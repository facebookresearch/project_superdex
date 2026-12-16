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

#include "mochi_debugger_test.h"

#include <mochi_core/geometry/mesh_data.h>
#include <mochi_core/test/wait_until.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_physics/dbg/protocol.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/src/mochi_context.h>
#include <mochi_physics/src/mochi_island.h>
#include <mochi_physics/src/mochi_scene.h>
#include <mochi_physics/src/mochi_scene_debugger.h>
#include <mochi_physics/src/mochi_scene_profiler.h>
#include <mochi_physics/src/mochi_shape.h>
#include <mochi_physics/src/mochi_sleep.h>

#include <algorithm>
#include <atomic>
#include <deque>
#include <memory>
#include <ranges>
#include <string>
#include <string_view>

using namespace mochi;
using namespace mochi::dbg;

// Test fixture for tests in this file.
namespace {
class SceneSyncTest : public MochiDebuggerTest {
 protected:
  static constexpr double kTimeStep = 0.01;
  static constexpr double kTimeout = 60.0; // Generous to prevent spurious CI errors [seconds]

  int _actorCount = 0;

  // Time returned by the scene debugger's clock after SetFakeClock [s]
  std::atomic<double> _clockSec{0.0};

  void SetUp() override {
    MochiDebuggerTest::SetUp(); // Call down
    _client->SetSceneStepMode(StepMode::Play);
  }

  ShapeHandle CreateUnitCube() const {
    auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube();
    return _context->CreateTetMeshShape(
        Flatten(MakeConstSpan(coordinates)),
        Flatten(MakeConstSpan(connectivity)),
        test::ExpectOK{});
  }

  // Create a scene. Disable gravity so we don't have to worry about dynamics.
  Scene* CreateSceneNoGravity(std::string_view name = "SceneSyncTest") const {
    Scene* scene = _context->CreateScene(name);
    scene->SetGravity({});
    return scene;
  }

  ShapeHandle CreateShapeWithVisualMesh() const {
    DynamicArray<real> const coordinates = {
        0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 1_r, 1_r, 0_r, 0_r, 1_r, 0_r};
    DynamicArray<int> const surfaceConnectivity = {0, 1, 2, 0, 2, 3};
    DynamicArray<int> const visualConnectivity = {0, 1, 3, 1, 2, 3};

    ModelData model;
    model.mesh.emplace();
    model.mesh->nodesPerElement = 3;
    model.mesh->coordinates = coordinates;
    model.mesh->connectivity = surfaceConnectivity;
    model.visualMesh.emplace();
    model.visualMesh->nodesPerElement = 3;
    model.visualMesh->coordinates = coordinates;
    model.visualMesh->connectivity = visualConnectivity;
    model.visualMesh->skinning.emplace();
    model.visualMesh->skinning->weightsPerNode = 1;
    model.visualMesh->skinning->indices = {0, 1, 2, 3};
    model.visualMesh->skinning->weights = {1_r, 1_r, 1_r, 1_r};
    return _context->CreateModelShape(model, test::ExpectOK{});
  }

  ActorHandle CreateRigidActorWithVisualMesh(Scene* scene) {
    RigidActorParams params;
    params.name = "RigidVisualMesh";
    params.shape = CreateShapeWithVisualMesh();
    params.colliderType = ColliderType::None;
    params.isStatic = true;
    return scene->CreateRigidActor(params, test::ExpectOK{})->GetHandle();
  }

  ActorHandle CreateActorWithVisualMeshOnly(Scene* scene) {
    ModelData model;
    model.mesh.emplace();
    model.mesh->nodesPerElement = 2;
    model.mesh->coordinates = {0_r, 0_r, 0_r, 1_r, 0_r, 0_r};
    model.elementFrameAxes = {0_r, 1_r, 0_r};
    model.visualMesh.emplace();
    model.visualMesh->nodesPerElement = 3;
    model.visualMesh->coordinates = {0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r, 0_r};
    model.visualMesh->connectivity = {0, 1, 2};
    model.visualMesh->skinning.emplace();
    model.visualMesh->skinning->weightsPerNode = 1;
    model.visualMesh->skinning->indices = {0, 0, 0};
    model.visualMesh->skinning->weights = {1_r, 1_r, 1_r};

    RodActorParams params;
    params.name = "VisualMeshOnly";
    params.shape = _context->CreateModelShape(model, test::ExpectOK{});
    params.material.linearDensity = 1_r;
    params.material.linearRotationalInertia = 1_r;
    params.material.axialStiffness = 1e3_r;
    params.material.torsionalStiffness = 1e1_r;
    params.material.flexuralStiffness = {1e1_r, 1e1_r};
    return scene->CreateRodActor(params, test::ExpectOK{})->GetHandle();
  }

  ActorHandle CreateActorWithContactSkinOnly(Scene* scene) {
    ModelData model;
    model.mesh.emplace();
    model.mesh->nodesPerElement = 2;
    model.mesh->coordinates = {0_r, 0_r, 0_r, 1_r, 0_r, 0_r};
    model.mesh->connectivity = {0, 1};
    model.elementFrameAxes = {0_r, 1_r, 0_r};
    model.contactSkinMesh.emplace();
    model.contactSkinMesh->nodesPerElement = 3;
    model.contactSkinMesh->coordinates = {0.5_r, 0_r, 0_r, 0.5_r, 0.1_r, 0_r, 0.5_r, 0_r, 0.1_r};
    model.contactSkinMesh->connectivity = {0, 1, 2};
    model.contactSkinMesh->skinning.emplace();
    model.contactSkinMesh->skinning->weightsPerNode = 1;
    model.contactSkinMesh->skinning->indices = {0, 0, 0};
    model.contactSkinMesh->skinning->weights = {1_r, 1_r, 1_r};

    RodActorParams params;
    params.name = "ContactSkinOnly";
    params.shape = _context->CreateModelShape(model, test::ExpectOK{});
    return scene->CreateRodActor(params, test::ExpectOK{})->GetHandle();
  }

  ActorHandle CreateShellActorWithVisualMesh(Scene* scene) {
    ShellActorParams params;
    params.name = "ShellVisualMesh";
    params.shape = CreateShapeWithVisualMesh();
    params.material.arealDensity = 1_r;
    params.colliderType = ColliderType::None;
    return scene->CreateShellActor(params, test::ExpectOK{})->GetHandle();
  }

  // Create a rigid actor with properties that depend on _actorCount so they are all different.
  ActorHandle CreateRigidActor(Scene* scene, bool isStatic = false) {
    RigidActorParams params;
    params.name = Format("Rigid%02d", _actorCount);
    params.shape = CreateUnitCube();
    params.worldFromLocal.SetRotation(Quaternion::RotationX(0.1_r * _actorCount));
    params.worldFromLocal.SetTranslation(Real3{2.0_r * _actorCount, 0_r, 0_r});
    params.isStatic = isStatic;
    ++_actorCount;
    return scene->CreateRigidActor(params, test::ExpectOK{})->GetHandle();
  }

  // Create a soft actor with properties that depend on _actorCount so they are all different.
  ActorHandle CreateSoftActor(Scene* scene) {
    SoftActorParams params;
    params.name = Format("Soft%02d", _actorCount);
    params.shape = CreateUnitCube();
    params.worldFromLocal.SetRotation(Quaternion::RotationX(0.1_r * _actorCount));
    params.worldFromLocal.SetTranslation(Real3{2.0_r * _actorCount, 0_r, 0_r});
    ++_actorCount;
    return scene->CreateSoftActor(params, test::ExpectOK{})->GetHandle();
  }

  // Create a 2-link articulated actor. Its nested link actors report this actor as their parent.
  ActorHandle CreateArticulatedActor(Scene* scene) {
    ArticulatedActorParams params;
    params.name = Format("Articulated%02d", _actorCount);
    params.worldFromRoot.SetTranslation(Real3{2.0_r * _actorCount, 0_r, 0_r});
    params.joints = {
        {.type = ArticulatedJointType::Free}, {.type = ArticulatedJointType::Spherical}};
    params.links = {
        {.parentLink = -1, .shape = CreateUnitCube(), .colliderType = ColliderType::Box},
        {.parentLink = 0, .shape = CreateUnitCube(), .colliderType = ColliderType::Box}};
    ++_actorCount;
    return scene->CreateArticulatedActor(params, test::ExpectOK{})->GetHandle();
  }

  // Create a one-link articulated actor with one nested soft actor. Its nested soft actor reports
  // this actor as its parent. The soft shape carries skinning data, which binds it to the skeleton,
  // and a constrained node, which the soft-skinned engine needs for its boundary conditions.
  ActorHandle CreateSoftSkinnedActor(Scene* scene) {
    auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube();
    auto mesh = std::make_shared<TetrahedralMesh const>(coordinates, connectivity);
    SkinningData skinning;
    skinning.weightsPerNode = 1;
    skinning.weights.resize(mesh->GetNumNodes(), 1_r);
    skinning.indices.resize(mesh->GetNumNodes(), 0);
    auto softShape = std::make_shared<TetrahedralMeshShape>(
        mesh,
        std::make_shared<SkinningData const>(std::move(skinning)),
        std::make_shared<ConstrainedNodesData const>(DynamicArray<int>{0}));

    NestedSoftActorParams softParams;
    softParams.name = Format("SoftSkin%02d", _actorCount);
    softParams.shape =
        assert_cast<ContextImpl*>(_context)->RegisterShape(softShape, test::ExpectOK{});

    SoftSkinnedActorParams params;
    params.skeletonParams.name = Format("SoftSkinned%02d", _actorCount);
    params.skeletonParams.worldFromRoot.SetTranslation(Real3{2.0_r * _actorCount, 0_r, 0_r});
    params.skeletonParams.joints = {{.type = ArticulatedJointType::Free}};
    params.skeletonParams.links = {
        {.parentLink = -1, .shape = CreateUnitCube(), .colliderType = ColliderType::None}};
    params.softParams.push_back(std::move(softParams));
    ++_actorCount;
    return scene->CreateSoftSkinnedActor(params, test::ExpectOK{})->GetHandle();
  }

  // Expect that the synced data matches the actor in the scene
  void ExpectActorData(Scene* scene, ActorHandle actorHandle, protocol::ActorSyncData const& data) {
    Actor* actor = scene->GetActor(actorHandle);
    ASSERT_NE(nullptr, actor);
    EXPECT_EQ(actorHandle, data.handle);
    EXPECT_EQ(actor->GetType(), data.type);
    EXPECT_STREQ(actor->GetName(), data.name.c_str());
    auto const rt = actor->GetRootTransform();
    EXPECT_EQ(StaticCast<Float3>(rt.GetTranslation()), data.position);
    EXPECT_EQ(StaticCast<Float4>(rt.GetRotation().ToReal4()), data.rotation);
    EXPECT_EQ(actor->IsStatic(), data.isStatic);

    // Parent: nested actors report their parent articulated actor; standalone actors report an
    // invalid handle.
    std::string parentPrefix;
    if (actor->IsNestedLinkActor() || actor->IsNestedSoftActor()) {
      EXPECT_EQ(actor->GetArticulatedActor(test::ExpectOK{}), data.parent);
      Actor const* parent = scene->GetActor(data.parent);
      ASSERT_NE(nullptr, parent);
      parentPrefix = std::string{parent->GetName()} + "/";
    } else {
      EXPECT_FALSE(data.parent.IsValid());
    }

    // The fixture's names need no changes for the console, so the debug name is the name
    // without the parent's prefix
    EXPECT_EQ(actor->GetName(), parentPrefix + std::string{data.debugName});
  }

  template <typename Fn>
  void WithSyncedMesh(ActorHandle actorHandle, Fn&& fn) const {
    _client->GetSceneSyncData([&](SceneSyncData const& data) {
      ASSERT_EQ(isize(data.actors), isize(data.actorMeshes));
      auto const it = std::ranges::find(data.actors, actorHandle, &protocol::ActorSyncData::handle);
      ASSERT_NE(data.actors.end(), it);
      fn(data.actorMeshes[static_cast<int>(it - data.actors.begin())]);
    });
  }

  // Expect that an actor's synchronized mesh matches an explicitly selected source mesh. Returns
  // the synchronized connectivity revision.
  uint64_t ExpectActorMeshMatches(ActorHandle actorHandle, MeshDataView const& expectedMesh) const {
    uint64_t revision = 0;
    WithSyncedMesh(actorHandle, [&](MeshSyncDataView const& synced) {
      // Connectivity is retained across syncs (sent once), so it must always match exactly.
      EXPECT_EQ(expectedMesh.connectivity, synced.connectivity);

      // Coordinates ride the wire as float, so compare at float precision (works in double builds).
      ASSERT_EQ(isize(expectedMesh.coordinates), isize(synced.coordinates));
      for (int i = 0; i < isize(synced.coordinates); ++i) {
        EXPECT_EQ(static_cast<float>(expectedMesh.coordinates[i]), synced.coordinates[i]);
      }
      revision = synced.versionCounter;
    });
    return revision;
  }

  uint64_t ExpectActorMeshMatches(Scene* scene, ActorHandle actorHandle) const {
    Actor* actor = scene->GetActor(actorHandle);
    EXPECT_NE(nullptr, actor);
    return actor ? ExpectActorMeshMatches(actorHandle, actor->GetSurfaceMesh()) : 0;
  }

  uint64_t ExpectActorMeshTopologyMatches(ActorHandle actorHandle, MeshDataView const& expectedMesh)
      const {
    uint64_t revision = 0;
    WithSyncedMesh(actorHandle, [&](MeshSyncDataView const& synced) {
      EXPECT_EQ(expectedMesh.connectivity, synced.connectivity);
      EXPECT_EQ(isize(expectedMesh.coordinates), isize(synced.coordinates));
      revision = synced.versionCounter;
    });
    return revision;
  }

  void ExpectActorMeshEmpty(ActorHandle actorHandle) const {
    WithSyncedMesh(actorHandle, [](MeshSyncDataView const& synced) {
      EXPECT_TRUE(synced.coordinates.empty());
      EXPECT_TRUE(synced.connectivity.empty());
      EXPECT_EQ(0, synced.versionCounter);
    });
  }

  // Return true if the DebugClient's cached scene list contains the given handle.
  bool ClientHasScene(SceneHandle handle) const {
    DynamicArray<SceneInfo> scenes;
    _client->GetSceneList(scenes);
    for (auto const& s : scenes) {
      if (s.handle == handle) {
        return true;
      }
    }
    return false;
  }

  // Return a copy of the current SceneSyncData (normally accessed via callback)
  SceneSyncData GetSceneSyncData() const {
    SceneSyncData outData;
    _client->GetSceneSyncData([&](auto const& data) { outData = data; });
    return outData;
  }

  // Pump the scene until the client has received new sync data, then return it.
  SceneSyncData WaitForSync(Scene* scene, uint64_t expectedCounter) const {
    SceneSyncData data;
    test::WaitUntil([&] {
      scene->UpdateDebugger();
      data = GetSceneSyncData();
      return data.counter >= expectedCounter;
    });
    EXPECT_EQ(data.counter, expectedCounter);
    return data;
  }

  // Expect that no new sync data arrives within a short period of time
  void ExpectNoMoreSync(Scene* scene, uint64_t expectedCounter) const {
    test::WaitUntil(
        [&] {
          scene->UpdateDebugger();
          return GetSceneSyncData().counter != expectedCounter;
        },
        /*timeout*/ 0.01f,
        /*failOnTimeout*/ false);
    EXPECT_EQ(GetSceneSyncData().counter, expectedCounter);
  }

  // Sync parameters that enable automatic synchronization of actor data.
  static SceneSyncParams ActorSyncParams() {
    SceneSyncParams params;
    params.enabled = true;
    params.syncActors = true;
    return params;
  }

  // Sync parameters that enable automatic synchronization of actor data and surface meshes.
  static SceneSyncParams MeshSyncParams() {
    SceneSyncParams params = ActorSyncParams();
    params.syncMeshes = true;
    return params;
  }

  void SetSceneSyncParams(SceneSyncParams const& params) {
    auto settings = _client->GetSettings();
    settings.sync = params;
    _client->SetSettings(settings);
  }

  // Enable debug draw features that depend on the positions of actors.
  void EnableActorDebugDraw() {
    _client->EnableDebugDrawFeature("Actor Mesh", true); // Draws lines
    _client->EnableDebugDrawFeature("Actor Contact Samples", true); // Draws spheres
  }

  // Sync parameters that enable automatic synchronization of actors and step profiles. Actors make
  // each request's immediate reply observable through the sync counter.
  static SceneSyncParams PerformanceSyncParams(float syncInterval = 0.0f) {
    SceneSyncParams params = ActorSyncParams();
    params.syncInterval = syncInterval;
    params.syncPerformance = true;
    return params;
  }

  // Apply params and wait until the server has processed them (its immediate reply arrived).
  void ApplySyncParamsAndWait(Scene* scene, SceneSyncParams const& params) {
    uint64_t const counter = GetSceneSyncData().counter;
    SetSceneSyncParams(params);
    WaitForSync(scene, counter + 1);
  }

  // Make the scene's debugger read time from _clockSec, so tests control sync intervals.
  void SetFakeClock(Scene* scene) {
    auto sceneDebugger = assert_cast<SceneImpl*>(scene)->GetDebugger();
    ASSERT_NE(nullptr, sceneDebugger);
    sceneDebugger->SetClock([this] { return _clockSec.load(); });
  }

  // Put every island to sleep.
  static void ForceSleepAllIslands(Scene* scene) {
    entt::registry& reg = assert_cast<SceneImpl*>(scene)->GetRegistry();
    for (entt::entity island : reg.view<CIslandMembers>()) {
      sleep::ForceSleep(reg, island);
    }
  }

  // Advance the fake clock by one frame, so the Play throttle releases, then step.
  void StepWithFakeClock(Scene* scene) {
    _clockSec += kTimeStep;
    scene->Step(kTimeStep);
  }

  // Return a copy of the client's step profile history, oldest first.
  std::deque<protocol::StepProfileData> GetProfileHistory() const {
    std::deque<protocol::StepProfileData> profiles;
    _client->ReadProfileHistory(
        [&](auto const& history) { profiles.assign(history.begin(), history.end()); });
    return profiles;
  }

  // Pump the scene until the client holds `count` step profiles, then return them.
  std::deque<protocol::StepProfileData> WaitForProfileHistory(Scene* scene, int count) const {
    std::deque<protocol::StepProfileData> profiles;
    test::WaitUntil([&] {
      scene->UpdateDebugger();
      profiles = GetProfileHistory();
      return isize(profiles) >= count;
    });
    EXPECT_EQ(count, isize(profiles));
    return profiles;
  }
};
} // namespace

TEST_F(SceneSyncTest, SelectScene) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  test::WaitUntil([&] { return _client->GetSelectedScene() == sceneHandle; });

  // An invalid handle clears the selection.
  _client->SelectScene(SceneHandle{});
  EXPECT_EQ(SceneHandle{}, _client->GetSelectedScene());
}

TEST_F(SceneSyncTest, SelectionUpdatesSyncDataScene) {
  Scene* sceneA = CreateSceneNoGravity("A");
  Scene* sceneB = CreateSceneNoGravity("B");
  SceneHandle handleA = sceneA->GetHandle();
  SceneHandle handleB = sceneB->GetHandle();

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(handleA) && ClientHasScene(handleB); });

  test::WaitUntil([&] { return _client->GetSelectedScene() == handleB; });
  auto syncData = GetSceneSyncData();
  uint64_t const baseCounter = syncData.counter;
  EXPECT_EQ(uint64_t{1}, baseCounter); // Welcome-time auto-selection is the only increment so far.
  EXPECT_EQ(handleB, syncData.scene);

  // Enable syncing so selection drives synchronization.
  SetSceneSyncParams(ActorSyncParams());
  syncData = GetSceneSyncData();
  EXPECT_EQ(baseCounter, syncData.counter); // no change
  EXPECT_EQ(handleB, syncData.scene); // no change

  // SceneSyncData::scene reflects selection changes immediately.
  _client->SelectScene(handleA);
  syncData = GetSceneSyncData();
  EXPECT_EQ(baseCounter + 1, syncData.counter);
  EXPECT_EQ(handleA, syncData.scene);

  // Switching selection updates it immediately as well.
  _client->SelectScene(handleB);
  syncData = GetSceneSyncData();
  EXPECT_EQ(baseCounter + 2, syncData.counter);
  EXPECT_EQ(handleB, syncData.scene);

  // Deselecting clears it.
  _client->SelectScene({});
  syncData = GetSceneSyncData();
  EXPECT_EQ(baseCounter + 3, syncData.counter);
  EXPECT_EQ(SceneHandle{}, syncData.scene);
}

TEST_F(SceneSyncTest, EnableSyncThenSelectScene) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  ActorHandle actor = CreateRigidActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  _client->SelectScene({});
  uint64_t const noSelectionCounter = GetSceneSyncData().counter;
  EXPECT_EQ(uint64_t{2}, noSelectionCounter); // Auto-selection at welcome, then clearing it.

  // Enable actor syncing
  SetSceneSyncParams(ActorSyncParams());

  // Step the scene a few times. No data should be flowing because we haven't selected a scene.
  for (int i = 0; i < 10; ++i) {
    scene->Step(kTimeStep);
  }
  ExpectNoMoreSync(scene, noSelectionCounter);

  // Now select the scene. This should enable syncing.
  _client->SelectScene(sceneHandle);
  EXPECT_EQ(sceneHandle, _client->GetSelectedScene());
  uint64_t const baseCounter = GetSceneSyncData().counter;

  // Expect data for one actor
  auto syncData = WaitForSync(scene, baseCounter + 1);
  ASSERT_EQ(1, isize(syncData.actors));
  ExpectActorData(scene, actor, syncData.actors[0]);
  ExpectNoMoreSync(scene, baseCounter + 1); // No more data till we step the scene

  // Now step the scene on the server
  scene->Step(kTimeStep);
  syncData = WaitForSync(scene, baseCounter + 2);
  ASSERT_EQ(1, isize(syncData.actors));
  ExpectActorData(scene, actor, syncData.actors[0]);

  // Now deselect the scene. SyncData should be cleared and counter incremented immediately.
  _client->SelectScene({});
  syncData = GetSceneSyncData();
  EXPECT_EQ(SceneHandle{}, syncData.scene);
  EXPECT_EQ(baseCounter + 3, syncData.counter);
  EXPECT_EQ(0, isize(syncData.actors));
}

TEST_F(SceneSyncTest, ReselectSceneResendsMeshes) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle const sceneHandle = scene->GetHandle();
  ActorHandle const rigidActor = CreateRigidActor(scene);
  ActorHandle const softActor = CreateSoftActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SetSceneSyncParams(MeshSyncParams());
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;
  WaitForSync(scene, baseCounter + 1);
  uint64_t const rigidRevision = ExpectActorMeshMatches(scene, rigidActor);
  uint64_t const softRevision = ExpectActorMeshMatches(scene, softActor);

  // Deselecting clears the client mesh cache and tells the server to reset its mesh sync state.
  _client->SelectScene({});
  EXPECT_TRUE(GetSceneSyncData().actorMeshes.empty());

  // Reselecting must provide complete meshes rather than relying on the discarded client cache.
  // Deselect, reselect, and the new reply each increment the client sync counter.
  _client->SelectScene(sceneHandle);
  WaitForSync(scene, baseCounter + 4);
  EXPECT_GT(ExpectActorMeshMatches(scene, rigidActor), rigidRevision);
  EXPECT_GT(ExpectActorMeshMatches(scene, softActor), softRevision);
}

TEST_F(SceneSyncTest, ReenableSyncResendsMeshes) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle const sceneHandle = scene->GetHandle();
  ActorHandle const rigidActor = CreateRigidActor(scene);
  ActorHandle const softActor = CreateSoftActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SceneSyncParams params = MeshSyncParams();
  params.useVisualMesh = false;
  SetSceneSyncParams(params);
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;
  WaitForSync(scene, baseCounter + 1);
  uint64_t const rigidRevision = ExpectActorMeshMatches(scene, rigidActor);
  uint64_t const softRevision = ExpectActorMeshMatches(scene, softActor);
  Actor* const soft = scene->GetActor(softActor);
  ASSERT_NE(nullptr, soft);
  EXPECT_FALSE(soft->GetSurfaceMeshNodePositionsLocal(test::ExpectOK{}).empty());

  // Disabling must cancel the debugger-owned deformable mesh query.
  params.enabled = false;
  SetSceneSyncParams(params);
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    Error error;
    auto const positions = soft->GetSurfaceMeshNodePositionsLocal(error);
    return !error.IsOK() && positions.empty();
  });

  // Re-enabling must start a fresh mesh epoch with complete rigid and deformable meshes. The reply
  // to the disable request can arrive after re-enabling, so wait for the new epoch rather than for
  // the next sync.
  params.enabled = true;
  SetSceneSyncParams(params);
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    bool isNewEpoch = false;
    _client->GetSceneSyncData([&](SceneSyncData const& data) {
      isNewEpoch = std::ranges::any_of(
          data.actorMeshes, [&](auto const& mesh) { return mesh.versionCounter > rigidRevision; });
    });
    return isNewEpoch;
  });
  EXPECT_GT(ExpectActorMeshMatches(scene, rigidActor), rigidRevision);
  EXPECT_GT(ExpectActorMeshMatches(scene, softActor), softRevision);
}

TEST_F(SceneSyncTest, DisablingMeshCategoryCancelsMeshQuery) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle const sceneHandle = scene->GetHandle();
  ActorHandle const softActor = CreateSoftActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SceneSyncParams params = MeshSyncParams();
  params.useVisualMesh = false;
  SetSceneSyncParams(params);
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;
  WaitForSync(scene, baseCounter + 1);

  Actor* const soft = scene->GetActor(softActor);
  ASSERT_NE(nullptr, soft);
  EXPECT_FALSE(soft->GetSurfaceMeshNodePositionsLocal(test::ExpectOK{}).empty());

  params.syncMeshes = false;
  SetSceneSyncParams(params);
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    Error error;
    auto const positions = soft->GetSurfaceMeshNodePositionsLocal(error);
    return !error.IsOK() && positions.empty();
  });
}

TEST_F(SceneSyncTest, SelectSceneThenEnableSync) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  ActorHandle actor = CreateRigidActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  // Select the scene.
  _client->SelectScene(sceneHandle);
  EXPECT_EQ(sceneHandle, _client->GetSelectedScene());
  uint64_t const baseCounter = GetSceneSyncData().counter;

  // Step the scene a few times. No data should be flowing because we haven't enabled syncing.
  for (int i = 0; i < 10; ++i) {
    scene->Step(kTimeStep);
  }
  ExpectNoMoreSync(scene, baseCounter);

  // Enable actor syncing
  SetSceneSyncParams(ActorSyncParams());

  // Expect data for one actor
  auto syncData = WaitForSync(scene, baseCounter + 1);
  ASSERT_EQ(1, isize(syncData.actors));
  ExpectActorData(scene, actor, syncData.actors[0]);
  ExpectNoMoreSync(scene, baseCounter + 1); // No more data till we step the scene

  // Now step the scene on the server
  scene->Step(kTimeStep);
  syncData = WaitForSync(scene, baseCounter + 2);
  ASSERT_EQ(1, isize(syncData.actors));
  ExpectActorData(scene, actor, syncData.actors[0]);

  // Now disable syncing. This should immediately clear data an increment the counter.
  SetSceneSyncParams(SceneSyncParams{.enabled = false});
  syncData = GetSceneSyncData();
  EXPECT_EQ(sceneHandle, syncData.scene);
  EXPECT_EQ(baseCounter + 3, syncData.counter);
  EXPECT_EQ(0, isize(syncData.actors));
}

TEST_F(SceneSyncTest, SyncMultipleActors) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();

  // A mix of rigid and soft actors, each with distinct name/position/rotation.
  CreateRigidActor(scene);
  CreateSoftActor(scene);
  CreateRigidActor(scene, /*isStatic*/ true);
  CreateSoftActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SetSceneSyncParams(ActorSyncParams());
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;

  auto syncData = WaitForSync(scene, baseCounter + 1);
  ASSERT_EQ(4, isize(syncData.actors));

  // Sort by name for a deterministic order, then verify each entry against the scene.
  std::ranges::sort(syncData.actors, [](auto const& a, auto const& b) { return a.name < b.name; });
  for (auto const& actorData : syncData.actors) {
    ExpectActorData(scene, actorData.handle, actorData);
  }
}

TEST_F(SceneSyncTest, SyncReportsNestedActorParents) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();

  ActorHandle articulated = CreateArticulatedActor(scene);
  ActorHandle softSkinned = CreateSoftSkinnedActor(scene);
  CreateRigidActor(scene); // A standalone actor to confirm it reports no parent.

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SetSceneSyncParams(ActorSyncParams());
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;

  auto syncData = WaitForSync(scene, baseCounter + 1);

  // Verify every synced actor against the scene. ExpectActorData checks that nested actors report
  // their articulated parent and that standalone actors report an invalid handle.
  for (auto const& actorData : syncData.actors) {
    ExpectActorData(scene, actorData.handle, actorData);
  }

  // Every nested actor references its articulated actor as its parent. Links and skinned soft
  // bodies are reported through separate server-side branches, so check both.
  auto const expectParents = [&](ActorHandle parent, Span<ActorHandle const> nested) {
    ASSERT_FALSE(nested.empty());
    for (ActorHandle const child : nested) {
      auto* const it = std::ranges::find(syncData.actors, child, &protocol::ActorSyncData::handle);
      ASSERT_NE(syncData.actors.end(), it);
      EXPECT_EQ(parent, it->parent);
    }
  };

  Actor* articulatedActor = scene->GetActor(articulated);
  ASSERT_NE(nullptr, articulatedActor);
  expectParents(articulated, articulatedActor->GetNestedLinkActors(test::ExpectOK{}));

  Actor* softSkinnedActor = scene->GetActor(softSkinned);
  ASSERT_NE(nullptr, softSkinnedActor);
  expectParents(softSkinned, softSkinnedActor->GetNestedSoftActors(test::ExpectOK{}));
}

TEST_F(SceneSyncTest, SyncSendsDebugNames) {
  Scene* scene = CreateSceneNoGravity();
  RigidActorParams params{};
  params.name = "my box";
  params.shape = CreateUnitCube();
  ActorHandle const actor = scene->CreateRigidActor(params, test::ExpectOK{})->GetHandle();

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(scene->GetHandle()); });

  SetSceneSyncParams(ActorSyncParams());
  _client->SelectScene(scene->GetHandle());
  auto const syncData = WaitForSync(scene, GetSceneSyncData().counter + 1);
  ASSERT_EQ(1, isize(syncData.actors));
  EXPECT_EQ(actor, syncData.actors[0].handle);
  EXPECT_EQ("my box", std::string_view{syncData.actors[0].name});
  EXPECT_EQ("my_box", std::string_view{syncData.actors[0].debugName});
}

TEST_F(SceneSyncTest, SyncUpdatesWhenActorMoves) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  ActorHandle actor = CreateRigidActor(scene);

  // Enable debug-draw features whose geometry depends on the actor's pose.

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });
  EnableActorDebugDraw();

  // Sync both actors and debug draw.
  SceneSyncParams params;
  params.enabled = true;
  params.syncActors = true;
  params.syncDebugDraw = true;
  SetSceneSyncParams(params);
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;

  // The immediate reply has actor data but no debug draw yet (nothing stepped). Stepping generates
  // debug-draw geometry, which arrives with the next sync.
  WaitForSync(scene, baseCounter + 1);
  scene->Step(kTimeStep);
  auto before = WaitForSync(scene, baseCounter + 2);
  ASSERT_EQ(1, isize(before.actors));
  ExpectActorData(scene, actor, before.actors[0]);
  EXPECT_FALSE(before.debugDraw.lineVertices.positions.empty());
  EXPECT_FALSE(before.debugDraw.spheres.positions.empty());

  // Move the actor, then step so the new state is captured and synced.
  scene->GetActor(actor)->SetRootTransform(
      TransformRT{Quaternion::RotationX(1.0_r), Real3{5_r, 3_r, -2_r}}, test::ExpectOK{});
  scene->Step(kTimeStep);
  auto after = WaitForSync(scene, baseCounter + 3);
  ASSERT_EQ(1, isize(after.actors));
  ExpectActorData(scene, actor, after.actors[0]);

  // The actor moved, so its synced pose changes.
  EXPECT_NE(before.actors[0].position, after.actors[0].position);

  // The debug-draw geometry is attached to the actor: the same mesh and contact samples, so the
  // amount of data is unchanged, but every position moves with the actor. Comparing equal-sized,
  // non-empty position arrays confirms the geometry moved (rather than merely appearing).
  auto const& beforeLines = before.debugDraw.lineVertices;
  auto const& afterLines = after.debugDraw.lineVertices;
  auto const& beforeSpheres = before.debugDraw.spheres;
  auto const& afterSpheres = after.debugDraw.spheres;
  ASSERT_EQ(beforeLines.positions.size(), afterLines.positions.size());
  ASSERT_EQ(beforeSpheres.positions.size(), afterSpheres.positions.size());
  EXPECT_NE(beforeLines.positions, afterLines.positions);
  EXPECT_NE(beforeSpheres.positions, afterSpheres.positions);
}

TEST_F(SceneSyncTest, SyncDebugDraw) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  CreateRigidActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });
  EnableActorDebugDraw();

  // Sync debug draw only.
  SceneSyncParams params;
  params.enabled = true;
  params.syncDebugDraw = true;
  SetSceneSyncParams(params);
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;

  // Contact-sample spheres are only generated by a step, so sync once the scene has stepped.
  WaitForSync(scene, baseCounter + 1);
  scene->Step(kTimeStep);
  auto data = WaitForSync(scene, baseCounter + 2).debugDraw;

  // Debug draw lines: 3 floats per position, 4 bytes (RGBA) per color.
  EXPECT_FALSE(data.lineVertices.positions.empty());
  EXPECT_EQ(0, isize(data.lineVertices.positions) % 3);
  EXPECT_EQ(0, isize(data.lineVertices.colors) % 4);
  EXPECT_EQ(data.lineVertices.positions.size() / 3, data.lineVertices.colors.size() / 4);

  // Debug draw spheres: 3 floats per position, 1 radius and 4 color bytes per sphere.
  EXPECT_FALSE(data.spheres.positions.empty());
  EXPECT_EQ(0, isize(data.spheres.positions) % 3);
  EXPECT_EQ(0, isize(data.spheres.colors) % 4);
  EXPECT_EQ(data.spheres.radii.size(), data.spheres.positions.size() / 3);
  EXPECT_EQ(data.spheres.radii.size(), data.spheres.colors.size() / 4);
}

TEST_F(SceneSyncTest, SelectingSceneAppliesDebugDrawBeforeInitialSync) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle const sceneHandle = scene->GetHandle();
  CreateRigidActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  _client->SelectScene({});
  _client->EnableDebugDrawFeature("Actor Root Transform", true);

  SceneSyncParams params;
  params.enabled = true;
  params.syncInterval = 100.0f;
  params.syncDebugDraw = true;
  SetSceneSyncParams(params);

  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;
  auto const data = WaitForSync(scene, baseCounter + 1).debugDraw;
  EXPECT_FALSE(data.lineVertices.positions.empty());
}

TEST_F(SceneSyncTest, DisablingCategoryClearsDataSynchronously) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  ActorHandle actor = CreateRigidActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });
  EnableActorDebugDraw();

  // Sync both actors and debug draw.
  SceneSyncParams params = ActorSyncParams();
  params.syncDebugDraw = true;
  SetSceneSyncParams(params);
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;

  // The immediate reply carries actors; stepping adds debug-draw geometry.
  WaitForSync(scene, baseCounter + 1);
  scene->Step(kTimeStep);
  auto data = WaitForSync(scene, baseCounter + 2);
  ASSERT_EQ(1, isize(data.actors));
  ExpectActorData(scene, actor, data.actors[0]);
  EXPECT_NE(protocol::DbgDrawData{}, data.debugDraw);

  // Disabling debug draw clears its cached copy synchronously and bumps the counter, while the
  // actor data is retained.
  params.syncDebugDraw = false;
  SetSceneSyncParams(params);
  data = GetSceneSyncData();
  EXPECT_EQ(baseCounter + 3, data.counter);
  EXPECT_EQ(protocol::DbgDrawData{}, data.debugDraw);
  ASSERT_EQ(1, isize(data.actors));
  ExpectActorData(scene, actor, data.actors[0]);
}

TEST_F(SceneSyncTest, ChangingSelectionClearsAndResyncs) {
  Scene* sceneA = CreateSceneNoGravity("A");
  ActorHandle actorA = CreateRigidActor(sceneA);
  Scene* sceneB = CreateSceneNoGravity("B");
  ActorHandle actorB = CreateRigidActor(sceneB);

  StartServer();
  ConnectClient();
  test::WaitUntil(
      [&] { return ClientHasScene(sceneA->GetHandle()) && ClientHasScene(sceneB->GetHandle()); });

  _client->SelectScene({});
  SetSceneSyncParams(ActorSyncParams());
  _client->SelectScene(sceneA->GetHandle());
  uint64_t const baseCounter = GetSceneSyncData().counter;
  auto dataA = WaitForSync(sceneA, baseCounter + 1);
  ASSERT_EQ(1, isize(dataA.actors));
  ExpectActorData(sceneA, actorA, dataA.actors[0]);

  // Switching selection clears the cached data synchronously and bumps the counter.
  _client->SelectScene(sceneB->GetHandle());
  EXPECT_EQ(sceneB->GetHandle(), _client->GetSelectedScene());
  EXPECT_TRUE(GetSceneSyncData().actors.empty());
  EXPECT_EQ(baseCounter + 2, GetSceneSyncData().counter); // Incremented by SelectScene

  // Scene B's data arrives after pumping it.
  auto dataB = WaitForSync(sceneB, baseCounter + 3);
  ASSERT_EQ(1, isize(dataB.actors));
  ExpectActorData(sceneB, actorB, dataB.actors[0]);
}

TEST_F(SceneSyncTest, DestroyingSelectedSceneDeselects) {
  Scene* scene = CreateSceneNoGravity();
  CreateRigidActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(scene->GetHandle()); });

  SetSceneSyncParams(ActorSyncParams());
  _client->SelectScene(scene->GetHandle());
  uint64_t const baseCounter = GetSceneSyncData().counter;
  WaitForSync(scene, baseCounter + 1);

  // Destroying the selected scene deselects it and clears the cached data.
  _context->DestroyScene(scene);
  test::WaitUntil([&] { return !_client->GetSelectedScene().IsValid(); });
  EXPECT_TRUE(GetSceneSyncData().actors.empty());
}

TEST_F(SceneSyncTest, DisconnectResetsSelectionAndData) {
  Scene* scene = CreateSceneNoGravity();
  CreateRigidActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(scene->GetHandle()); });

  SetSceneSyncParams(ActorSyncParams());
  _client->SelectScene(scene->GetHandle());
  uint64_t const baseCounter = GetSceneSyncData().counter;
  WaitForSync(scene, baseCounter + 1);

  // Disconnecting resets everything tied to the connection.
  DisconnectClient();
  EXPECT_FALSE(_client->GetSelectedScene().IsValid());
  EXPECT_TRUE(GetSceneSyncData().actors.empty());
  DynamicArray<SceneInfo> scenes;
  _client->GetSceneList(scenes);
  EXPECT_TRUE(scenes.empty());
}

TEST_F(SceneSyncTest, PausedAsyncSceneStillAutoSyncs) {
  // An AsyncScene runs on its own thread, so it services sync requests and delivers data
  // automatically without this thread pumping it, even while paused.
  AsyncScene* asyncScene = _context->CreateAsyncScene("AsyncScene", test::ExpectOK{});
  asyncScene->Pause(true);

  ShapeHandle shape = CreateUnitCube();
  SceneHandle sceneHandle;
  ActorHandle actor;
  asyncScene->QueueCommand([&](auto* scene) {
    sceneHandle = scene->GetHandle();
    actor = scene
                ->CreateRigidActor(
                    RigidActorParams{.name = "AsyncActor", .shape = shape}, test::ExpectOK{})
                ->GetHandle();
  });
  asyncScene->WaitForQueuedCommands();

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SetSceneSyncParams(ActorSyncParams());
  _client->SelectScene(sceneHandle);
  uint64_t baseCounter = GetSceneSyncData().counter;

  // Data arrives on its own; note we never call UpdateDebugger/Step from this thread.
  SceneSyncData data;
  test::WaitUntil([&] {
    data = GetSceneSyncData();
    return data.counter >= baseCounter + 1;
  });
  ASSERT_EQ(1, isize(data.actors));
  EXPECT_EQ(actor, data.actors[0].handle);

  // Verify the synced data against the actor on the scene's own thread.
  asyncScene->QueueCommand([this, actorData = data.actors[0]](auto* scene) {
    ExpectActorData(scene, actorData.handle, actorData);
  });
  asyncScene->WaitForQueuedCommands();
}

TEST_F(SceneSyncTest, OneShotRequestDoesNotInterruptSync) {
  // A one-shot request (enableAutoSync left unset) fetches a single snapshot and must not change
  // the server's active syncing. Use a running AsyncScene so periodic syncs keep flowing on its own
  // thread while SendAndAwaitReply blocks this thread.
  AsyncScene* asyncScene = _context->CreateAsyncScene("AsyncScene", test::ExpectOK{});

  ShapeHandle shape = CreateUnitCube();
  SceneHandle sceneHandle;
  asyncScene->QueueCommand([&](auto* scene) {
    scene->SetGravity({});
    sceneHandle = scene->GetHandle();
    scene->CreateRigidActor(
        RigidActorParams{.name = "AsyncActor", .shape = shape}, test::ExpectOK{});
  });
  asyncScene->WaitForQueuedCommands();

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  // Start active periodic syncing. The running scene delivers data automatically.
  SetSceneSyncParams(ActorSyncParams());
  _client->SelectScene(sceneHandle);
  test::WaitUntil([&] { return GetSceneSyncData().counter >= 1; });

  // Confirm syncing is actively advancing before the one-shot.
  uint64_t const beforeOneShot = GetSceneSyncData().counter;
  test::WaitUntil([&] { return GetSceneSyncData().counter > beforeOneShot; });

  // Issue a one-shot request. It returns a single snapshot...
  protocol::SceneSyncRequest request;
  request.scene = sceneHandle;
  request.syncActors = true;
  auto reply = _client->SendAndAwaitReply(request, kTimeout, test::ExpectOK{});
  ASSERT_TRUE(reply.actors.has_value());
  EXPECT_EQ(1, isize(*reply.actors));

  // ...and must not interrupt the active periodic syncing, which keeps advancing afterwards.
  uint64_t const afterOneShot = GetSceneSyncData().counter;
  test::WaitUntil([&] { return GetSceneSyncData().counter > afterOneShot; });
}

TEST_F(SceneSyncTest, PeriodicSyncThrottledByInterval) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  CreateRigidActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  auto sceneDebugger = assert_cast<SceneImpl*>(scene)->GetDebugger();
  ASSERT_NE(nullptr, sceneDebugger);
  std::atomic<double> clockSec{0.0};
  sceneDebugger->SetClock([&] { return clockSec.load(); });

  SceneSyncParams params = ActorSyncParams();
  params.syncInterval = 100.0f;
  SetSceneSyncParams(params);
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;

  // The immediate reply from enabling sync arrives (after the selection snapshot) and starts the
  // interval timer at fake time zero.
  WaitForSync(scene, baseCounter + 1);

  // The fake clock advances by only one simulation frame per step, so periodic syncs are still
  // suppressed even though the playback throttle is allowed to release each step.
  for (int i = 0; i < 20; ++i) {
    clockSec.store(clockSec.load() + kTimeStep);
    scene->Step(kTimeStep);
    scene->UpdateDebugger();
  }
  ExpectNoMoreSync(scene, baseCounter + 1);

  // Once the fake interval elapses, the next step can produce a periodic sync.
  clockSec.store(params.syncInterval);
  scene->Step(kTimeStep);
  WaitForSync(scene, baseCounter + 2);
}

TEST_F(SceneSyncTest, SwitchMeshSourceResendsCompleteMeshesWithoutStepping) {
  EXPECT_TRUE(_client->GetSettings().sync.useVisualMesh);

  Scene* scene = CreateSceneNoGravity();
  SceneHandle const sceneHandle = scene->GetHandle();
  ActorHandle const rigidHandle = CreateRigidActorWithVisualMesh(scene);
  ActorHandle const visualOnlyHandle = CreateActorWithVisualMeshOnly(scene);
  ActorHandle const shellHandle = CreateShellActorWithVisualMesh(scene);
  Actor* const rigidActor = scene->GetActor(rigidHandle);
  Actor* const visualOnlyActor = scene->GetActor(visualOnlyHandle);
  Actor* const shellActor = scene->GetActor(shellHandle);
  ASSERT_NE(nullptr, rigidActor);
  ASSERT_NE(nullptr, visualOnlyActor);
  ASSERT_NE(nullptr, shellActor);
  auto const expectEqualCountsDifferentConnectivity = [](Actor const* actor) {
    ASSERT_EQ(actor->GetVisualMesh().GetNumNodes(), actor->GetSurfaceMesh().GetNumNodes());
    ASSERT_EQ(actor->GetVisualMesh().GetNumElements(), actor->GetSurfaceMesh().GetNumElements());
    ASSERT_NE(actor->GetVisualMesh().connectivity, actor->GetSurfaceMesh().connectivity);
  };
  expectEqualCountsDifferentConnectivity(rigidActor);
  expectEqualCountsDifferentConnectivity(shellActor);
  ASSERT_TRUE(visualOnlyActor->GetSurfaceMesh().connectivity.empty());

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SceneSyncParams params = MeshSyncParams();
  SetSceneSyncParams(params);
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;
  WaitForSync(scene, baseCounter + 1);

  uint64_t const rigidVisualRevision =
      ExpectActorMeshMatches(rigidHandle, rigidActor->GetVisualMesh());
  uint64_t const visualOnlyRevision =
      ExpectActorMeshMatches(visualOnlyHandle, visualOnlyActor->GetVisualMesh());
  uint64_t const shellVisualRevision =
      ExpectActorMeshMatches(shellHandle, shellActor->GetVisualMesh());
  EXPECT_GT(rigidVisualRevision, 0);
  EXPECT_GT(visualOnlyRevision, 0);
  EXPECT_GT(shellVisualRevision, 0);

  params.useVisualMesh = false;
  SetSceneSyncParams(params);

  // The source-only setting change retains the current mesh until the scene-thread request runs.
  EXPECT_EQ(baseCounter + 1, GetSceneSyncData().counter);
  EXPECT_EQ(rigidVisualRevision, ExpectActorMeshMatches(rigidHandle, rigidActor->GetVisualMesh()));
  EXPECT_EQ(
      visualOnlyRevision,
      ExpectActorMeshMatches(visualOnlyHandle, visualOnlyActor->GetVisualMesh()));
  EXPECT_EQ(shellVisualRevision, ExpectActorMeshMatches(shellHandle, shellActor->GetVisualMesh()));

  // Pump only the debugger queue. The complete simulation meshes arrive without a simulation step.
  WaitForSync(scene, baseCounter + 2);
  uint64_t const rigidSurfaceRevision =
      ExpectActorMeshMatches(rigidHandle, rigidActor->GetSurfaceMesh());
  uint64_t const shellSurfaceRevision =
      ExpectActorMeshMatches(shellHandle, shellActor->GetSurfaceMesh());
  EXPECT_GT(rigidSurfaceRevision, rigidVisualRevision);
  EXPECT_GT(shellSurfaceRevision, shellVisualRevision);
  ExpectActorMeshEmpty(visualOnlyHandle);

  // Normal cadence resumes: rigid geometry remains cached and the shell sends live coordinates
  // while retaining the new connectivity revision.
  scene->Step(kTimeStep);
  WaitForSync(scene, baseCounter + 3);
  EXPECT_EQ(
      rigidSurfaceRevision, ExpectActorMeshMatches(rigidHandle, rigidActor->GetSurfaceMesh()));
  EXPECT_EQ(
      shellSurfaceRevision,
      ExpectActorMeshTopologyMatches(shellHandle, shellActor->GetSurfaceMesh()));
  ExpectActorMeshEmpty(visualOnlyHandle);

  // Switching back starts another epoch and re-registers the visual node-position query.
  params.useVisualMesh = true;
  SetSceneSyncParams(params);
  WaitForSync(scene, baseCounter + 4);
  EXPECT_GT(ExpectActorMeshMatches(rigidHandle, rigidActor->GetVisualMesh()), rigidSurfaceRevision);
  EXPECT_GT(
      ExpectActorMeshMatches(visualOnlyHandle, visualOnlyActor->GetVisualMesh()),
      visualOnlyRevision);
  EXPECT_GT(
      ExpectActorMeshTopologyMatches(shellHandle, shellActor->GetVisualMesh()),
      shellSurfaceRevision);
}

TEST_F(SceneSyncTest, ContactSkinOnlyRodSyncsAsContactSkin) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle const sceneHandle = scene->GetHandle();
  ActorHandle const rodHandle = CreateActorWithContactSkinOnly(scene);
  Actor* const rod = scene->GetActor(rodHandle);
  ASSERT_NE(nullptr, rod);
  ASSERT_TRUE(rod->GetVisualMesh().IsEmpty());
  ASSERT_TRUE(rod->GetSurfaceMesh().IsEmpty());
  ASSERT_FALSE(rod->GetContactSkinMesh().IsEmpty());

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SetSceneSyncParams(MeshSyncParams());
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;
  WaitForSync(scene, baseCounter + 1);
  uint64_t const revision = ExpectActorMeshMatches(rodHandle, rod->GetContactSkinMesh());
  EXPECT_GT(revision, 0);

  scene->Step(kTimeStep);
  WaitForSync(scene, baseCounter + 2);
  EXPECT_EQ(revision, ExpectActorMeshTopologyMatches(rodHandle, rod->GetContactSkinMesh()));
}

TEST_F(SceneSyncTest, SyncActorMeshes) {
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  ActorHandle rigidActor = CreateRigidActor(scene);
  ActorHandle softActor = CreateSoftActor(scene);

  StartServer();
  ConnectClient();
  test::WaitUntil([&] { return ClientHasScene(sceneHandle); });

  SetSceneSyncParams(MeshSyncParams());
  _client->SelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;

  // The immediate reply combines both actors and their surface meshes into one buffer.
  auto syncData = WaitForSync(scene, baseCounter + 1);
  ASSERT_EQ(2, isize(syncData.actors));
  ExpectActorMeshMatches(scene, rigidActor);
  ExpectActorMeshMatches(scene, softActor);

  // Step repeatedly to receive several more updates. On each subsequent sync the wire omits data
  // the client already has: the rigid mesh (sent once) and the soft actor's connectivity (sent
  // once, then coordinates-only). ExpectActorMeshMatches reads the client's merged cache, so it
  // passes only if the cache correctly retained the omitted rigid mesh and soft connectivity.
  for (int i = 0; i < 3; ++i) {
    scene->Step(kTimeStep);
    syncData = WaitForSync(scene, baseCounter + 2 + i);
    ASSERT_EQ(2, isize(syncData.actors));
    ExpectActorMeshMatches(scene, rigidActor);
    ExpectActorMeshMatches(scene, softActor);
  }

  // Create another actor that didn't exist before.
  ActorHandle rigidActor2 = CreateRigidActor(scene);
  scene->Step(kTimeStep);
  syncData = WaitForSync(scene, baseCounter + 5);
  ASSERT_EQ(3, isize(syncData.actors));
  ExpectActorMeshMatches(scene, rigidActor);
  ExpectActorMeshMatches(scene, rigidActor2);
  ExpectActorMeshMatches(scene, softActor);

  // Destroy the first rigid actor.
  scene->DestroyActor(rigidActor);
  scene->Step(kTimeStep);
  syncData = WaitForSync(scene, baseCounter + 6);
  ASSERT_EQ(2, isize(syncData.actors));
  ExpectActorMeshMatches(scene, rigidActor2);
  ExpectActorMeshMatches(scene, softActor);
}

TEST_F(SceneSyncTest, SyncInitialStatePaused) {
  _client->SetSceneStepMode(StepMode::Pause);
  _client->SetSettings(DebugClientSettings{.sync = MeshSyncParams()});

  StartServer();
  ConnectClient();

  // Create new scene on the server. It stays paused because the client's step mode is Pause.
  Scene* scene = CreateSceneNoGravity();
  SceneHandle sceneHandle = scene->GetHandle();
  ActorHandle rigidActor = CreateRigidActor(scene);

  ClientSelectScene(sceneHandle);
  uint64_t const baseCounter = GetSceneSyncData().counter;

  // Step the scene on another thread. This will block until we unpause the server.
  std::thread thread{[&]() {
    assert_cast<SceneImpl*>(scene)->SetThreadAffinity();
    scene->Step(kTimeStep);
  }};

  // Wait for the client to receive sync data about the initial state (before first step).
  SceneSyncData syncData;
  test::WaitUntil([&] {
    syncData = GetSceneSyncData();
    return syncData.counter >= baseCounter + 1;
  });
  EXPECT_EQ(baseCounter + 1, syncData.counter);
  ASSERT_EQ(1, isize(syncData.actors));
  ExpectActorData(scene, rigidActor, syncData.actors[0]);
  ExpectActorMeshMatches(scene, rigidActor);

  // Unpause so the thread can finish.
  _client->SetSceneStepMode(StepMode::Play);
  thread.join();

  assert_cast<SceneImpl*>(scene)->SetThreadAffinity();
  ASSERT_EQ(1, isize(syncData.actors));
  ExpectActorData(scene, rigidActor, syncData.actors[0]);
  ExpectActorMeshMatches(scene, rigidActor);
}

TEST_F(SceneSyncTest, PerformanceSyncSendsEveryStepSinceLastSync) {
  Scene* scene = CreateSceneNoGravity();
  CreateRigidActor(scene);
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());

  SetFakeClock(scene);
  float constexpr kSyncInterval = 100.0f;
  ApplySyncParamsAndWait(scene, PerformanceSyncParams(kSyncInterval));

  int constexpr kNumSteps = 4;
  for (int i = 0; i < kNumSteps; ++i) {
    StepWithFakeClock(scene);
  }

  // Nothing is sent until the sync interval elapses. Then every step since the last sync is sent.
  scene->UpdateDebugger();
  EXPECT_TRUE(GetProfileHistory().empty());
  _clockSec += 2.0 * kSyncInterval;
  for (auto const& profile : WaitForProfileHistory(scene, kNumSteps)) {
    EXPECT_EQ(static_cast<float>(kTimeStep), profile.simTimeStepSec);
  }
}

TEST_F(SceneSyncTest, OneShotRequestDoesNotDrainPendingProfiles) {
  Scene* scene = CreateSceneNoGravity();
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());

  SetFakeClock(scene);
  float constexpr kSyncInterval = 100.0f;
  ApplySyncParamsAndWait(scene, PerformanceSyncParams(kSyncInterval));
  for (int i = 0; i < 3; ++i) {
    StepWithFakeClock(scene);
  }

  protocol::SceneSyncRequest request;
  request.scene = scene->GetHandle();
  request.syncPerformance = true;
  protocol::SceneSyncReply reply;
  Error error;
  std::atomic<bool> requestFinished = false;
  std::thread requestThread([&] {
    reply = _client->SendAndAwaitReply(request, kTimeout, error);
    requestFinished = true;
  });
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    return requestFinished.load();
  });
  requestThread.join();

  ASSERT_TRUE(error.IsOK());
  EXPECT_FALSE(reply.performance.has_value());

  _clockSec += 2.0 * kSyncInterval;
  auto const profiles = WaitForProfileHistory(scene, 3);
  EXPECT_EQ(1, profiles.front().sequence);
  EXPECT_EQ(3, profiles.back().sequence);
}

TEST_F(SceneSyncTest, PerformanceSyncReportsOnlyActiveIslands) {
  _context->SetIsSingleThreaded(true);
  Scene* scene = _context->CreateScene("ActiveCounts");
  scene->SetForceSingleIsland(true); // Fixes the island layout from the first step
  ShapeHandle const cube = CreateUnitCube();

  // A static ground box, and a dynamic box sinking slightly into it, so they are in contact.
  RigidActorParams groundParams;
  groundParams.shape = cube;
  groundParams.colliderType = ColliderType::Box;
  groundParams.isStatic = true;
  groundParams.worldFromLocal.SetTranslation(Real3{0_r, -1_r, 0_r});
  scene->CreateRigidActor(groundParams, test::ExpectOK{});
  RigidActorParams restingParams;
  restingParams.shape = cube;
  restingParams.colliderType = ColliderType::Box;
  restingParams.worldFromLocal.SetTranslation(Real3{0_r, -0.01_r, 0_r});
  scene->CreateRigidActor(restingParams, test::ExpectOK{});

  // A distant dynamic box pinned in place by a constraint.
  RigidActorParams pinnedParams;
  pinnedParams.shape = cube;
  pinnedParams.colliderType = ColliderType::None;
  pinnedParams.worldFromLocal.SetTranslation(Real3{10_r, 0_r, 0_r});
  Actor const* pinned = scene->CreateRigidActor(pinnedParams, test::ExpectOK{});
  RigidPivotPositionConstraintParams pinParams;
  pinParams.actor = pinned->GetHandle();
  pinParams.targetPosition = Real3{10_r, 0_r, 0_r};
  scene->CreateRigidPivotPositionConstraint(pinParams, test::ExpectOK{});

  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());
  ApplySyncParamsAndWait(scene, PerformanceSyncParams());

  scene->Step(kTimeStep);
  ConvergenceStatus const awakeConvergence = scene->GetSolverStats().convergenceStatus;
  protocol::StepProfileData const awake = WaitForProfileHistory(scene, 1).back();
  EXPECT_EQ(2, awake.activeActors);
  EXPECT_EQ(1, awake.activeConstraints);
  EXPECT_GT(awake.activeContacts, 0);
  EXPECT_EQ(12, awake.activeDofs);
  EXPECT_EQ(1, awake.activeIslands);
  EXPECT_NE(ConvergenceStatus::None, awake.convergenceStatus);
  EXPECT_EQ(awakeConvergence, awake.convergenceStatus);
  EXPECT_GT(awake.sceneContactSec, 0.0f);
  EXPECT_GT(awake.sceneAssemblySec, 0.0f);
  EXPECT_GT(awake.sceneSolveSec, 0.0f);
  // Each field is rounded to float separately, so allow for rounding.
  EXPECT_LE(
      awake.sceneContactSec + awake.sceneAssemblySec + awake.sceneSolveSec + awake.sceneQueriesSec,
      awake.sceneStepSec * (1.0f + 1e-5f));

  // Nothing in sleeping islands is active.
  ForceSleepAllIslands(scene);
  scene->Step(kTimeStep);
  protocol::StepProfileData const asleep = WaitForProfileHistory(scene, 2).back();
  EXPECT_EQ(0, asleep.activeActors);
  EXPECT_EQ(0, asleep.activeConstraints);
  EXPECT_EQ(0, asleep.activeContacts);
  EXPECT_EQ(0, asleep.activeDofs);
  EXPECT_EQ(0, asleep.activeIslands);
  EXPECT_EQ(ConvergenceStatus::None, asleep.convergenceStatus); // Nothing was solved
  EXPECT_EQ(0.0f, asleep.sceneContactSec);
  EXPECT_EQ(0.0f, asleep.sceneAssemblySec);
  EXPECT_EQ(0.0f, asleep.sceneSolveSec);
}

TEST_F(SceneSyncTest, PerformanceProfileIsCapturedBeforePostStepCallbacks) {
  Scene* scene = CreateSceneNoGravity();
  CreateRigidActor(scene);
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());
  ApplySyncParamsAndWait(scene, PerformanceSyncParams());

  bool callbackRan = false;
  CallbackHandle const callback =
      scene->RegisterPostStepCallback("Sleep islands", [&](auto const&) {
        callbackRan = true;
        ForceSleepAllIslands(scene);
      });

  scene->Step(kTimeStep);
  EXPECT_TRUE(callbackRan);
  protocol::StepProfileData const profile = WaitForProfileHistory(scene, 1).back();
  EXPECT_EQ(1, profile.activeActors);
  EXPECT_EQ(6, profile.activeDofs);
  EXPECT_EQ(1, profile.activeIslands);

  scene->CancelCallback(callback);
}

TEST_F(SceneSyncTest, ProfileSequenceIncreasesAcrossSceneRestore) {
  Scene* scene = CreateSceneNoGravity();
  ActorHandle const actor = CreateRigidActor(scene);
  Real3 const initialPosition = scene->GetActor(actor)->GetRootTransform().GetTranslation();
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());
  ApplySyncParamsAndWait(scene, PerformanceSyncParams());

  // The debugger captures its initial scene snapshot just before this first step.
  scene->Step(kTimeStep);
  uint64_t const beforeRestore = WaitForProfileHistory(scene, 1).back().sequence;

  scene->GetActor(actor)->SetRootTransform(TransformRT{Real3{4_r, 5_r, 6_r}}, test::ExpectOK{});
  _client->RestoreSceneState();
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    return scene->GetActor(actor)->GetRootTransform().GetTranslation() == initialPosition;
  });

  scene->Step(kTimeStep);
  uint64_t const afterRestore = WaitForProfileHistory(scene, 2).back().sequence;
  EXPECT_EQ(beforeRestore + 1, afterRestore);
}

TEST_F(SceneSyncTest, ZeroTimeStepDoesNotCaptureProfile) {
  Scene* scene = CreateSceneNoGravity();
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());
  ApplySyncParamsAndWait(scene, PerformanceSyncParams());

  scene->Step(0.0);
  scene->UpdateDebugger();
  EXPECT_TRUE(GetProfileHistory().empty());

  scene->Step(kTimeStep);
  protocol::StepProfileData const profile = WaitForProfileHistory(scene, 1).back();
  EXPECT_EQ(1, profile.sequence);
  EXPECT_EQ(static_cast<float>(kTimeStep), profile.simTimeStepSec);
}

TEST_F(SceneSyncTest, PerformanceSyncLimitsPendingProfiles) {
  Scene* scene = CreateSceneNoGravity();
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());

  int constexpr kExpectedMaxPendingProfiles = 4096;
  int constexpr kNumSteps = kExpectedMaxPendingProfiles + 1;
  auto settings = _client->GetSettings();
  settings.maxProfileHistory = kNumSteps;
  _client->SetSettings(settings);

  SetFakeClock(scene);
  float constexpr kSyncInterval = 100.0f;
  static_assert(kNumSteps * kTimeStep < kSyncInterval);
  ApplySyncParamsAndWait(scene, PerformanceSyncParams(kSyncInterval));

  // Overflow the server's pending history by one profile, so it drops the oldest one.
  for (int i = 0; i < kNumSteps; ++i) {
    StepWithFakeClock(scene);
  }

  _clockSec += 2.0 * kSyncInterval;
  auto const profiles = WaitForProfileHistory(scene, kExpectedMaxPendingProfiles);
  EXPECT_EQ(2, profiles.front().sequence);
}

TEST_F(SceneSyncTest, PerformanceSyncDisabledSendsNoProfiles) {
  Scene* scene = CreateSceneNoGravity();
  CreateRigidActor(scene);
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());

  ApplySyncParamsAndWait(scene, ActorSyncParams());
  uint64_t const counter = GetSceneSyncData().counter;
  scene->Step(kTimeStep);
  WaitForSync(scene, counter + 1);

  EXPECT_TRUE(GetProfileHistory().empty());
}

TEST_F(SceneSyncTest, ReenablingPerformanceSyncDiscardsUnsentProfiles) {
  Scene* scene = CreateSceneNoGravity();
  CreateRigidActor(scene);
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());

  SetFakeClock(scene);
  float constexpr kSyncInterval = 100.0f;
  SceneSyncParams const enabled = PerformanceSyncParams(kSyncInterval);
  ApplySyncParamsAndWait(scene, enabled);

  _clockSec += 2.0 * kSyncInterval;
  StepWithFakeClock(scene);
  EXPECT_EQ(1, WaitForProfileHistory(scene, 1).back().sequence);

  // These profiles stay on the server because the sync interval has not elapsed.
  for (int i = 0; i < 3; ++i) {
    StepWithFakeClock(scene);
  }

  // Toggle performance syncing off and on. The unsent profiles are now stale.
  SceneSyncParams disabled = enabled;
  disabled.syncPerformance = false;
  ApplySyncParamsAndWait(scene, disabled);
  ApplySyncParamsAndWait(scene, enabled);

  StepWithFakeClock(scene);
  _clockSec += 2.0 * kSyncInterval;
  std::deque<protocol::StepProfileData> profiles;
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    profiles = GetProfileHistory();
    return isize(profiles) == 2 && profiles.back().sequence == 5;
  });
  ASSERT_EQ(2, isize(profiles));
  EXPECT_EQ(1, profiles.front().sequence);
  EXPECT_EQ(5, profiles.back().sequence);
  _client->ReadProfileHistory([](StepProfileHistory const& history) {
    EXPECT_EQ(1, history.GetBeginSequence());
    EXPECT_EQ(6, history.GetEndSequence());
  });
}

TEST_F(SceneSyncTest, ProfileHistoryIsClearedOnSceneChangeDisconnectAndRequest) {
  Scene* sceneA = CreateSceneNoGravity("A");
  Scene* sceneB = CreateSceneNoGravity("B");
  StartServer();
  ConnectClient();
  ClientSelectScene(sceneA->GetHandle());
  ApplySyncParamsAndWait(sceneA, PerformanceSyncParams());

  auto const stepAndWait = [&](Scene* scene) {
    scene->Step(kTimeStep);
    WaitForProfileHistory(scene, 1);
  };

  stepAndWait(sceneA);
  _client->SelectScene(sceneB->GetHandle());
  EXPECT_TRUE(GetProfileHistory().empty());

  WaitForSync(sceneB, GetSceneSyncData().counter + 1); // Syncing of B has started.
  stepAndWait(sceneB);
  _client->ClearProfileHistory();
  EXPECT_TRUE(GetProfileHistory().empty());

  stepAndWait(sceneB);
  DisconnectClient();
  EXPECT_TRUE(GetProfileHistory().empty());
}

TEST_F(SceneSyncTest, ProfileHistoryKeepsNewestUpToCapacity) {
  Scene* scene = CreateSceneNoGravity();
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());

  int constexpr kCapacity = 3;
  auto settings = _client->GetSettings();
  settings.maxProfileHistory = kCapacity;
  _client->SetSettings(settings);
  ApplySyncParamsAndWait(scene, PerformanceSyncParams());

  // Each step uses a distinct time step to identify its profile.
  int constexpr kNumSteps = 5;
  auto const timeStep = [](int step) { return static_cast<float>(kTimeStep * (step + 1)); };
  for (int i = 0; i < kNumSteps; ++i) {
    scene->Step(timeStep(i));
  }
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    auto const profiles = GetProfileHistory();
    return !profiles.empty() && profiles.back().simTimeStepSec == timeStep(kNumSteps - 1);
  });

  auto const getTimeSteps = [&] {
    DynamicArray<float> timeSteps;
    for (auto const& profile : GetProfileHistory()) {
      timeSteps.push_back(profile.simTimeStepSec);
    }
    return timeSteps;
  };
  DynamicArray<float> const expected = {timeStep(2), timeStep(3), timeStep(4)};
  EXPECT_EQ(expected, getTimeSteps());
  _client->ReadProfileHistory([](StepProfileHistory const& history) {
    EXPECT_EQ(3, history.GetBeginSequence());
    EXPECT_EQ(6, history.GetEndSequence());
  });

  // Shrinking keeps the newest profiles.
  settings.maxProfileHistory = 2;
  _client->SetSettings(settings);
  DynamicArray<float> const expectedAfterShrink = {timeStep(3), timeStep(4)};
  EXPECT_EQ(expectedAfterShrink, getTimeSteps());
  _client->ReadProfileHistory([](StepProfileHistory const& history) {
    EXPECT_EQ(4, history.GetBeginSequence());
    EXPECT_EQ(6, history.GetEndSequence());
  });
}

namespace {
class SceneProfileThreadingTest : public SceneSyncTest, public ::testing::WithParamInterface<int> {
 public:
  void SetUp() override {
    _numWorkerThreads = GetParam();
    SceneSyncTest::SetUp();
  }
};
} // namespace

TEST_P(SceneProfileThreadingTest, ReportsEffectiveWorkersForEachStep) {
  Scene* scene = CreateSceneNoGravity();
  for (int i = 0; i < 2; ++i) {
    SoftActorParams params;
    params.shape = CreateUnitCube();
    params.worldFromLocal.SetTranslation(Real3{100_r * i, 0_r, 0_r});
    scene->CreateSoftActor(params, test::ExpectOK{});
  }
  StartServer();
  ConnectClient();
  ClientSelectScene(scene->GetHandle());
  ApplySyncParamsAndWait(scene, PerformanceSyncParams());

  int numProfiles = 0;
  auto const checkStep = [&](int expectedWorkers) {
    scene->Step(kTimeStep);
    auto const profile = WaitForProfileHistory(scene, ++numProfiles).back();
    EXPECT_EQ(expectedWorkers, profile.numWorkerThreads);
    EXPECT_GT(profile.sceneStepSec, 0.0f);
    EXPECT_EQ(2, profile.activeIslands);
    auto const& reg = assert_cast<SceneImpl*>(scene)->GetRegistry();
    CIslandStats totals;
    for (auto&& [island, stats] : reg.view<CIslandStats const, TagIslandIsAwake const>().each()) {
      EXPECT_GT(stats.assemblySec, 0.0);
      EXPECT_GT(stats.queriesSec, 0.0);
      totals.contactSec += stats.contactSec;
      totals.assemblySec += stats.assemblySec;
      totals.solveSec += stats.solveSec;
      totals.queriesSec += stats.queriesSec;
    }
    EXPECT_FLOAT_EQ(
        static_cast<float>(scene->GetPerformanceStats().solveStepDurationSec),
        profile.sceneStepSec);
    if (expectedWorkers == 0) {
      EXPECT_FLOAT_EQ(static_cast<float>(totals.contactSec), profile.sceneContactSec);
      EXPECT_FLOAT_EQ(static_cast<float>(totals.assemblySec), profile.sceneAssemblySec);
      EXPECT_FLOAT_EQ(static_cast<float>(totals.solveSec), profile.sceneSolveSec);
      EXPECT_FLOAT_EQ(static_cast<float>(totals.queriesSec), profile.sceneQueriesSec);
    } else {
      EXPECT_EQ(0.0f, profile.sceneContactSec);
      EXPECT_EQ(0.0f, profile.sceneAssemblySec);
      EXPECT_EQ(0.0f, profile.sceneSolveSec);
      EXPECT_EQ(0.0f, profile.sceneQueriesSec);
    }
  };

  checkStep(GetParam());
  _context->SetIsSingleThreaded(true);
  checkStep(0);
  _context->SetIsSingleThreaded(false);
  checkStep(GetParam());
  {
    ScopedLocalSingleThreadedMode const singleThreaded;
    checkStep(0);
  }
  checkStep(GetParam());

  auto settings = _client->GetSettings();
  settings.scene.forceSingleThreaded = true;
  _client->SetSettings(settings);
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    return assert_cast<SceneImpl*>(scene)->GetDebugger()->IsForceSingleThreaded();
  });
  checkStep(0);
  settings.scene.forceSingleThreaded = false;
  _client->SetSettings(settings);
  test::WaitUntil([&] {
    scene->UpdateDebugger();
    return !assert_cast<SceneImpl*>(scene)->GetDebugger()->IsForceSingleThreaded();
  });
  checkStep(GetParam());
}

INSTANTIATE_TEST_SUITE_P(Workers, SceneProfileThreadingTest, ::testing::Values(0, 2));
