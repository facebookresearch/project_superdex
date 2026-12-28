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

#include <mochi_core/articulated_body/articulated_body.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/src/mochi_common_components.h>
#include <mochi_physics/src/mochi_materials.h>
#include <mochi_physics/src/mochi_rod.h>
#include <mochi_physics/src/mochi_scene.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include "mochi_physics_test_fixture.h"
#include "mochi_prefab_export_test_helpers.h"
#include "mochi_test_scene_builders.h"

#if MOCHI_INTERNAL
#include "internal/franka_hand_prefab_fixtures.h"
#endif

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

using namespace mochi;
using namespace mochi::test;

// The prefab assets used by these tests are not shipped externally.
#if MOCHI_USE_HDF5 && MOCHI_INTERNAL
#define MOCHI_HDF5_AND_INTERNAL 1
#else
#define MOCHI_HDF5_AND_INTERNAL 0
#endif

// Validates that exported and original actor counts match
template <typename T>
static void ValidateActorCounts(DynamicArray<T> const& exported, DynamicArray<T> const& original) {
  EXPECT_EQ(exported.size(), original.size());
}

// Comprehensive comparison function for RigidActorPrefab
static void ExpectEqual(
    prefab::RigidActorPrefab const& expected,
    prefab::RigidActorPrefab const& actual) {
  // Compare RigidActorParams
  EXPECT_STREQ(expected.name.c_str(), actual.name.c_str());
  EXPECT_STREQ(expected.layer.c_str(), actual.layer.c_str());
  EXPECT_EQ(expected.colliderType, actual.colliderType);
  EXPECT_EQ(expected.isStatic, actual.isStatic);

  // Compare comment (optional field)
  EXPECT_EQ(expected.comment, actual.comment);

  // NOTE: shapeFile changes during export (original -> generated file), so we don't compare it
  // NOTE: scale changes during export (gets baked into mesh, reset to [1,1,1]), so we don't compare
  // it

  // Compare shape transform fields that are preserved
  EXPECT_EQ(expected.shapeRotation, actual.shapeRotation);
  EXPECT_EQ(expected.shapeTranslation, actual.shapeTranslation);

  // Compare world transform fields
  EXPECT_EQ(expected.rotation, actual.rotation) << "Rotation should be preserved during export";
  EXPECT_EQ(expected.translation, actual.translation);
}

// Comprehensive comparison function for SoftActorPrefab
static void ExpectEqual(
    prefab::SoftActorPrefab const& expected,
    prefab::SoftActorPrefab const& actual) {
  // Compare SoftActorParams
  EXPECT_STREQ(expected.name.c_str(), actual.name.c_str());
  EXPECT_STREQ(expected.layer.c_str(), actual.layer.c_str());
  EXPECT_EQ(expected.hasGravity, actual.hasGravity);
  EXPECT_EQ(expected.hasInertia, actual.hasInertia);
  EXPECT_EQ(expected.hasStress, actual.hasStress);
  EXPECT_EQ(expected.useContactSkin, actual.useContactSkin);

  // Compare material properties
  EXPECT_EQ(expected.material, actual.material);

  // Compare comment (optional field)
  EXPECT_EQ(expected.comment, actual.comment);

  // NOTE: shapeFile changes during export (original -> generated file), so we don't compare it
  // NOTE: flowFile may change during export, so we don't compare it
  // NOTE: scale changes during export (gets baked into mesh, reset to [1,1,1]), so we don't compare
  // it

  // Compare shape transform fields that are preserved
  EXPECT_EQ(expected.shapeRotation, actual.shapeRotation);
  EXPECT_EQ(expected.shapeTranslation, actual.shapeTranslation);

  // Compare world transform fields
  EXPECT_EQ(expected.rotation, actual.rotation) << "Rotation should be preserved during export";
  EXPECT_EQ(expected.translation, actual.translation);
}

// Inline test prefabs

// Prefab for testing rigid actor export
static constexpr char const* kRigidMinimalCubeStackJson = R"({
  "actors": {
    "rigid": [
      {
        "layer": "Object",
        "name": "BottomCube",
        "colliderType": "Box",
        "scale": [0.1, 0.1, 0.1],
        "shape": "cube/cube_minimal.mochi.json",
        "translation": [0, 0.05, 0]
      },
      {
        "layer": "Object",
        "name": "MiddleCube",
        "colliderType": "Box",
        "scale": [0.1, 0.1, 0.1],
        "shape": "cube/cube_minimal.mochi.json",
        "translation": [0, 0.4, 0]
      },
      {
        "layer": "Object",
        "name": "TopCube",
        "colliderType": "Box",
        "scale": [0.1, 0.1, 0.1],
        "shape": "cube/cube_minimal.mochi.json",
        "translation": [0, 0.75, 0]
      }
    ]
  },
  "scene": {
    "description": "Stack of 3 rigid cubes using the minimal cube mesh."
  }
})";

// Prefab for testing mixed rigid/soft actor export
static constexpr char const* kSoftContactSkinCubeOnRigidCubeJson = R"({
  "actors": {
    "rigid": [
      {
        "layer": "Object",
        "name": "Box",
        "scale": [0.1, 0.1, 0.1],
        "shape": "cube/cube_fine_mesh.mochi.json",
        "translation": [-0.05, 0.9, -0.05]
      },
      {
        "isStatic": true,
        "layer": "Environment",
        "name": "StaticCube",
        "rotation": [0.57735, 0.57735, 0.57735, 0],
        "scale": [0.1, 0.1, 0.1],
        "shape": "cube/cube_fine_mesh.mochi.json",
        "translation": [-0.05, 0.01, -0.05]
      }
    ],
    "soft": [
      {
        "layer": "Object",
        "material": {
          "type": "NeoHookean",
          "neoHookean": {
            "poissonRatio": 0.3,
            "youngsModulus": 10000
          }
        },
        "name": "ContactSkinCube",
        "scale": [0.2, 0.2, 0.2],
        "shape": "cube/cube_minimal_contact_skin.mochi.json",
        "translation": [-0.1, 0.5, -0.1],
        "useContactSkin": true
      }
    ]
  },
  "scene": {
    "description": "Soft contact-skinned cube falling on static rigid cube"
  }
})";

// Prefab for testing soft actor export
static constexpr char const* kSoftSphereOnRigidCubeJson = R"({
  "actors": {
    "rigid": [
      {
        "layer": "Object",
        "name": "Box",
        "colliderType": "Box",
        "scale": [0.4, 0.4, 0.4],
        "shape": "cube/cube_fine_mesh.mochi.json",
        "translation": [-0.2, 0.01, -0.2]
      }
    ],
    "soft": [
      {
        "layer": "Object",
        "material": {
          "type": "NeoHookean",
          "neoHookean": {
            "poissonRatio": 0.3,
            "youngsModulus": 10000
          }
        },
        "name": "Sphere",
        "scale": [0.1, 0.1, 0.1],
        "shape": "sphere/icosphere_4subdiv.1.mochi.json",
        "translation": [0, 0.52, 0]
      }
    ]
  },
  "scene": {
    "description": "Soft sphere on a dynamic rigid box on a rigid ground plane."
  }
})";

static Actor* CreateRigidCubeActor(Context* context, Scene* scene, char const* name) {
  auto shapeHandle = context->LoadShapeFromFile(
      GetAssetPath("cube/cube_minimal.mochi.json"),
      Real3{0.1_r, 0.1_r, 0.1_r},
      TransformRT{Quaternion::Identity(), Real3{0_r, 0_r, 0_r}},
      ExpectOK{});

  RigidActorParams params;
  params.name = name;
  params.shape = shapeHandle;
  params.colliderType = ColliderType::Box;
  params.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{0_r, 0_r, 0_r}};
  return scene->CreateRigidActor(params, ExpectOK{});
}

[[nodiscard]] static prefab::ArticulatedActorPrefab MakeSingleLinkRobot(
    char const* actorName,
    char const* linkName = "boneA") {
  prefab::ArticulatedActorPrefab robot;
  robot.name = actorName;
  robot.joints.resize(1);
  robot.joints[0].type = ArticulatedJointType::Free;
  robot.links.resize(1);
  robot.links[0].name = linkName;
  robot.links[0].parentLink = -1;
  robot.links[0].shapeFile = "articulated/two_links_revolute/bone_a.mochi.h5";
  robot.links[0].colliderType = ColliderType::Box;
  return robot;
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportScene_RigidActors) {
  // Comprehensive test for rigid actor export with physics properties
  auto tempDir = CreateTempDirectory("export_rigid_minimal_cube_stack", ExpectOK{});
  auto originalPrefabPath = CreateTempPrefabFile(
      kRigidMinimalCubeStackJson, "rigid_minimal_cube_stack.mochi_scene", tempDir.Path());
  auto originalPrefab = prefab::ShallowLoadFromFile(originalPrefabPath.string(), ExpectOK{});

  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  auto* scene = context->CreateScene("test_export");
  MOCHI_DEFER(context->DestroyScene(scene));

  prefab::AddToScene(
      originalPrefabPath.string(), GetAssetsDir(), scene, prefab::PrefabParams{}, ExpectOK{});

  auto prefabFile = ExportScene(scene, "rigid_minimal_cube_stack", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  // Validate rigid actors and their properties
  ValidateActorCounts(exportedPrefab.actors.rigid, originalPrefab.actors.rigid);
  EXPECT_EQ(exportedPrefab.actors.rigid.size(), 3);

  // Sort original actors by name to match the alphabetical sorting done during export
  auto sortedOriginal = originalPrefab.actors.rigid;
  std::ranges::sort(sortedOriginal, [](auto const& a, auto const& b) { return a.name < b.name; });

  // Actors were sorted alphabetically
  for (size_t i = 0; i < exportedPrefab.actors.rigid.size(); ++i) {
    auto const& original = sortedOriginal[i];
    auto const& exported = exportedPrefab.actors.rigid[i];

    // Comprehensive validation of ALL fields
    ExpectEqual(original, exported);
    ValidateShapeFile(std::string(exported.shapeFile), tempDir.Path(), prefabFile, "Rigid actor");
  }

  TestRoundTrip(scene, context, prefabFile, tempDir.Path());
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportScene_SoftActors) {
  // Comprehensive test for soft actor export with material properties
  auto tempDir = CreateTempDirectory("export_soft_contact_skin_cube", ExpectOK{});
  auto originalPrefabPath = CreateTempPrefabFile(
      kSoftContactSkinCubeOnRigidCubeJson, "soft_contact_skin_cube.mochi_scene", tempDir.Path());
  auto originalPrefab = prefab::ShallowLoadFromFile(originalPrefabPath.string(), ExpectOK{});

  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  auto* scene = context->CreateScene("test_export");
  MOCHI_DEFER(context->DestroyScene(scene));

  prefab::AddToScene(
      originalPrefabPath.string(), GetAssetsDir(), scene, prefab::PrefabParams{}, ExpectOK{});

  auto prefabFile = ExportScene(scene, "soft_contact_skin_cube", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  // Validate soft actors and their material properties
  ValidateActorCounts(exportedPrefab.actors.soft, originalPrefab.actors.soft);
  ValidateActorsExist(exportedPrefab.actors.soft);

  // Actors were sorted alphabetically
  for (size_t i = 0; i < exportedPrefab.actors.soft.size(); ++i) {
    auto const& original = originalPrefab.actors.soft[i];
    auto const& exported = exportedPrefab.actors.soft[i];

    // Comprehensive validation of ALL fields
    ExpectEqual(original, exported);
    ValidateShapeFile(std::string(exported.shapeFile), tempDir.Path(), prefabFile, "Soft actor");
  }

  TestRoundTrip(scene, context, prefabFile, tempDir.Path());
}

TEST_IF(MOCHI_USE_HDF5, PrefabExport, ExportScene_ExportMixedActors) {
  // Comprehensive test for mixed scene with rigids, softs, and articulated actors
  auto tempDir = CreateTempDirectory("export_soft_sphere_on_rigid_cube", ExpectOK{});
  auto originalPrefabPath = CreateTempPrefabFile(
      kSoftSphereOnRigidCubeJson, "soft_sphere_on_rigid_cube.mochi_scene", tempDir.Path());
  auto originalPrefab = prefab::ShallowLoadFromFile(originalPrefabPath.string(), ExpectOK{});

  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  auto* scene = context->CreateScene("test_export");
  MOCHI_DEFER(context->DestroyScene(scene));

  prefab::AddToScene(
      originalPrefabPath.string(), GetAssetsDir(), scene, prefab::PrefabParams{}, ExpectOK{});

  auto prefabFile = ExportScene(scene, "soft_sphere_on_rigid_cube", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  // Validate all actor types are present and exported correctly
  ValidateActorCounts(exportedPrefab.actors.rigid, originalPrefab.actors.rigid);
  ValidateActorCounts(exportedPrefab.actors.soft, originalPrefab.actors.soft);
  ValidateActorsExist(exportedPrefab.actors.rigid);
  ValidateActorsExist(exportedPrefab.actors.soft);

  // Validate rigid actors
  for (size_t i = 0; i < exportedPrefab.actors.rigid.size(); ++i) {
    auto const& original = originalPrefab.actors.rigid[i];
    auto const& exported = exportedPrefab.actors.rigid[i];

    ExpectEqual(original, exported);
    ValidateShapeFile(std::string(exported.shapeFile), tempDir.Path(), prefabFile, "Rigid actor");
  }

  // Validate soft actors
  for (size_t i = 0; i < exportedPrefab.actors.soft.size(); ++i) {
    auto const& original = originalPrefab.actors.soft[i];
    auto const& exported = exportedPrefab.actors.soft[i];

    ExpectEqual(original, exported);
    ValidateShapeFile(std::string(exported.shapeFile), tempDir.Path(), prefabFile, "Soft actor");
  }

  TestRoundTrip(scene, context, prefabFile, tempDir.Path());
}

// Single-rigid variant of ExportActor_RoundTrip — exercises the rigid branch of the
// dispatcher added when ExportActor was generalized beyond articulated actors.
TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportActor_SingleRigid) {
  static constexpr char const* kSingleRigidCubeJson = R"({
    "actors": {
      "rigid": [
        {
          "layer": "Object",
          "name": "OnlyCube",
          "colliderType": "Box",
          "scale": [0.1, 0.1, 0.1],
          "shape": "cube/cube_minimal.mochi.json",
          "translation": [0, 0.5, 0]
        }
      ]
    }
  })";

  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  auto* scene = context->CreateScene("test_export_actor_rigid");
  MOCHI_DEFER(context->DestroyScene(scene));

  auto tempDir = CreateTempDirectory("export_actor_single_rigid", ExpectOK{});
  auto prefabScenePath =
      CreateTempPrefabFile(kSingleRigidCubeJson, "single_rigid.mochi_scene", tempDir.Path());

  auto const loadResult = prefab::AddToScene(
      prefabScenePath.string(), GetAssetsDir(), scene, prefab::PrefabParams{}, ExpectOK{});
  auto const rigidActors = loadResult.Filter(ActorType::Rigid);
  ASSERT_EQ(rigidActors.size(), 1);

  prefab::ExportActor(rigidActors[0], "exported_rigid", tempDir.Path().string(), ExpectOK{});
  std::filesystem::path const prefabFile =
      tempDir.Path() / "exported_rigid" / "exported_rigid.mochi_scene";
  ASSERT_TRUE(std::filesystem::exists(prefabFile));

  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
  ASSERT_EQ(exportedPrefab.actors.rigid.size(), 1);
  EXPECT_EQ(exportedPrefab.actors.soft.size(), 0);
  EXPECT_EQ(exportedPrefab.actors.articulated.size(), 0);
  EXPECT_EQ(exportedPrefab.actors.softSkinned.size(), 0);
  // ExportActor rewrites the actor name to the export name (consistent with how the
  // single-actor articulated round-trip behaves), so we only assert it is non-empty here.
  EXPECT_FALSE(exportedPrefab.actors.rigid[0].name.empty());
  ValidateShapeFile(
      std::string(exportedPrefab.actors.rigid[0].shapeFile),
      tempDir.Path(),
      prefabFile,
      "Single rigid actor");

  // ExportActor ignores ExportParams::excludeActors, even when it lists the exported actor.
  prefab::ExportParams exportParams;
  exportParams.excludeActors.push_back(rigidActors[0]->GetHandle());
  prefab::ExportActor(
      rigidActors[0], "exported_with_params", tempDir.Path().string(), exportParams, ExpectOK{});
  auto const withParams = prefab::ShallowLoadFromFile(
      (tempDir.Path() / "exported_with_params" / "exported_with_params.mochi_scene").string(),
      ExpectOK{});
  EXPECT_EQ(withParams.actors.rigid.size(), 1);
}

TEST_IF(MOCHI_USE_HDF5, PrefabExport, ExportActor_ShapelessLinkKeepsExplicitInertia) {
  auto constexpr kMass = 2_r;
  auto constexpr kCom = Real3{0.2_r, 0_r, 0_r};
  auto constexpr kMoi = Real6{0.01_r, 0_r, 0_r, 0.02_r, 0_r, 0.03_r};
  auto constexpr kTol = 1e-5_r;

  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("test_export_shapeless_inertia");
  MOCHI_DEFER(context->DestroyScene(scene));

  ArticulatedActorParams params;
  params.joints = {
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = Real3{0_r, 0_r, 1_r}}};
  params.links = {
      {.parentLink = -1},
      {.parentLink = 0, .mass = kMass, .centerOfMass = kCom, .momentOfInertia = kMoi}};
  auto* actor = scene->CreateArticulatedActor(params, ExpectOK{});

  auto tempDir = CreateTempDirectory("export_shapeless_inertia", ExpectOK{});
  prefab::ExportActor(actor, "shapeless", tempDir.Path().string(), ExpectOK{});
  std::filesystem::path const prefabFile = tempDir.Path() / "shapeless" / "shapeless.mochi_scene";
  auto const exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
  ASSERT_EQ(exported.actors.articulated.size(), 1);
  auto const& links = exported.actors.articulated[0].links;
  ASSERT_EQ(links.size(), 2);

  // The massless root exports no mass properties; the shapeless link keeps its explicit inertia.
  EXPECT_FALSE(links[0].mass.has_value());
  EXPECT_FALSE(links[0].density.has_value());
  ASSERT_TRUE(links[1].mass && links[1].centerOfMass && links[1].momentOfInertia);
  EXPECT_FALSE(links[1].density.has_value());
  EXPECT_NEAR_RTOL(kMass, *links[1].mass, kTol);
  EXPECT_NEAR_TOL(kCom, *links[1].centerOfMass, kTol);
  EXPECT_NEAR_TOL(kMoi, *links[1].momentOfInertia, kTol);

  auto* reloadScene = context->CreateScene("test_reload_shapeless_inertia");
  MOCHI_DEFER(context->DestroyScene(reloadScene));
  auto const loadResult = prefab::AddToScene(
      prefabFile.string(), GetAssetsDir(), reloadScene, prefab::PrefabParams{}, ExpectOK{});
  auto const articulated = loadResult.Filter(ActorType::Articulated);
  ASSERT_EQ(articulated.size(), 1);
  Actor* link = reloadScene->GetActor(articulated[0]->GetNestedLinkActors(ExpectOK{})[1]);
  EXPECT_NEAR_RTOL(kMass, link->GetMass(ExpectOK{}), kTol);
  EXPECT_NEAR_TOL(kCom, link->GetRigidCenterOfMassLocal(ExpectOK{}), kTol);
  EXPECT_NEAR_TOL(kMoi, link->GetRigidMomentOfInertiaLocal(ExpectOK{}), kTol);
}

// Exported render models give back the actors' models when the export is added to a scene.
TEST_IF(MOCHI_USE_HDF5, PrefabExport, ExportScene_RenderModels) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("test_export_render_models");
  MOCHI_DEFER(context->DestroyScene(scene));
  auto tempDir = CreateTempDirectory("export_render_models", ExpectOK{});

  // A model scaled along its own axes and turned, as a scaled prefab actor's is.
  RenderModelParams cubeModel;
  cubeModel.file = (tempDir.Path() / "models/cube.glb").string();
  cubeModel.scale = Real3{2_r, 4_r, 6_r};
  cubeModel.actorFromModel = TransformRT(
      Quaternion::FromAxisAngle(Real3{0_r, 0_r, 1_r}, kPI / 4_r), Real3{0.1_r, 0.2_r, 0.3_r});
  RigidActorParams cube;
  cube.name = "cube";
  cube.shape = CreateUnitCubeTetMeshShape(context);
  cube.renderModel = cubeModel;
  scene->CreateRigidActor(cube, ExpectOK{});

  RenderModelParams linkModel = cubeModel;
  linkModel.file = (tempDir.Path() / "models/link.glb").string();
  ArticulatedActorParams arm;
  arm.name = "arm";
  arm.joints.resize(2);
  arm.joints[0].type = ArticulatedJointType::Hard;
  arm.joints[1].type = ArticulatedJointType::Revolute;
  arm.joints[1].axis = Real3{0_r, 0_r, 1_r};
  arm.links.resize(2);
  arm.links[0].parentLink = -1;
  arm.links[1].parentLink = 0;
  arm.links[1].mass = 1_r;
  arm.links[1].centerOfMass = Real3{};
  arm.links[1].momentOfInertia = Real6{0.01_r, 0_r, 0_r, 0.01_r, 0_r, 0.01_r};
  arm.links[1].renderModel = linkModel;
  scene->CreateArticulatedActor(arm, ExpectOK{});

  auto const prefabFile = ExportScene(scene, "render_models", tempDir.Path());
  auto* reloadScene = context->CreateScene("test_reload_render_models");
  MOCHI_DEFER(context->DestroyScene(reloadScene));
  auto const result = prefab::AddToScene(
      prefabFile.string(), GetAssetsDir(), reloadScene, prefab::PrefabParams{}, ExpectOK{});

  auto const expectModel = [](RenderModelParams const& expected, Actor const& actor) {
    RenderModelParams const model = actor.GetRenderModel(ExpectOK{});
    EXPECT_EQ(
        std::filesystem::path(expected.file).lexically_normal().generic_string(),
        std::filesystem::path(model.file).lexically_normal().generic_string());
    EXPECT_NEAR_EQ(expected.scale, model.scale);
    EXPECT_NEAR_EQ(expected.actorFromModel.GetRotation(), model.actorFromModel.GetRotation());
    EXPECT_NEAR_EQ(expected.actorFromModel.GetTranslation(), model.actorFromModel.GetTranslation());
  };
  auto const rigid = result.Filter(ActorType::Rigid);
  ASSERT_EQ(rigid.size(), 1);
  expectModel(cubeModel, *rigid[0]);
  auto const articulated = result.Filter(ActorType::Articulated);
  ASSERT_EQ(articulated.size(), 1);
  Span<ActorHandle const> const links = articulated[0]->GetNestedLinkActors(ExpectOK{});
  ASSERT_EQ(isize(links), 2);
  expectModel(linkModel, *reloadScene->GetActor(links[1]));
  EXPECT_EQ(reloadScene->GetActor(links[0])->GetRenderModel(ExpectNotOK{}), RenderModelParams{});
}

TEST(PrefabExport, ExportActor_NullActorReportsError) {
  prefab::ExportActor(nullptr, "unused", "unused", ExpectNotOK{});
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportScene_MeshDeduplication) {
  Context* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  Scene* scene = context->CreateScene("deduplication_test");
  MOCHI_DEFER(context->DestroyScene(scene));

  // Load one shape that will be shared between multiple actors
  auto sharedShapeHandle = context->LoadShapeFromFile(
      GetAssetPath("duck/duck_coarse_mesh.mochi.json"),
      Real3{1_r, 1_r, 1_r}, // Scale 1x1x1
      TransformRT{Quaternion::Identity(), Real3{0_r, 0_r, 0_r}}, // No rotation/translation
      ExpectOK{});
  // Load another shape with different parameters (creates different Shape* pointer)
  auto differentShapeHandle = context->LoadShapeFromFile(
      GetAssetPath("duck/duck_coarse_mesh.mochi.json"),
      Real3{2_r, 2_r, 2_r}, // Different scale -> different Shape* pointer
      TransformRT{Quaternion::Identity(), Real3{0_r, 0_r, 0_r}},
      ExpectOK{});
  // Create 3 actors that all use the same Shape* pointer (sharedShapeHandle)
  RigidActorParams params1;
  params1.name = "duck_shared_1";
  params1.shape = sharedShapeHandle; // Same Shape* pointer
  params1.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{0_r, 0_r, 0_r}};
  scene->CreateRigidActor(params1, ExpectOK{});

  RigidActorParams params2;
  params2.name = "duck_shared_2";
  params2.shape = sharedShapeHandle; // Same Shape* pointer (should share mesh file)
  params2.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{5_r, 0_r, 0_r}};
  scene->CreateRigidActor(params2, ExpectOK{});

  RigidActorParams params3;
  params3.name = "duck_shared_3";
  params3.shape = sharedShapeHandle; // Same Shape* pointer (should share mesh file)
  params3.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{10_r, 0_r, 0_r}};
  scene->CreateRigidActor(params3, ExpectOK{});

  // Create 1 actor with a different Shape* pointer
  RigidActorParams params4;
  params4.name = "duck_different";
  params4.shape = differentShapeHandle; // Different Shape* pointer (separate mesh file)
  params4.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{15_r, 0_r, 0_r}};
  scene->CreateRigidActor(params4, ExpectOK{});

  // Export the scene
  auto tempDir = CreateTempDirectory("deduplication_test", ExpectOK{});
  auto prefabFile = ExportScene(scene, "deduplication_test", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  // Use test helpers to validate basic export correctness
  EXPECT_EQ(exportedPrefab.actors.rigid.size(), 4) << "Should export 4 rigid actors";
  ValidateActorsExist(exportedPrefab.actors.rigid);

  // Find the actors in the prefab and use helpers to validate each one
  std::unordered_map<std::string, std::string> actorNameToShapeFile;
  for (auto const& actor : exportedPrefab.actors.rigid) {
    actorNameToShapeFile[std::string(actor.name)] = actor.shapeFile;

    // Use existing helper to validate each shape file exists
    ValidateShapeFile(
        std::string(actor.shapeFile), tempDir.Path(), prefabFile, "Deduplication test rigid actor");

    // Validate actor has proper name (not empty)
    EXPECT_FALSE(actor.name.empty()) << "All actors should have names for deduplication test";
  }

  // Verify we have all expected actors
  EXPECT_TRUE(actorNameToShapeFile.contains("duck_shared_1"));
  EXPECT_TRUE(actorNameToShapeFile.contains("duck_shared_2"));
  EXPECT_TRUE(actorNameToShapeFile.contains("duck_shared_3"));
  EXPECT_TRUE(actorNameToShapeFile.contains("duck_different"));

  // Actors using sharedShapeHandle should share the same mesh file
  EXPECT_EQ(actorNameToShapeFile["duck_shared_1"], actorNameToShapeFile["duck_shared_2"]);
  EXPECT_EQ(actorNameToShapeFile["duck_shared_1"], actorNameToShapeFile["duck_shared_3"]);

  // Actor using differentShapeHandle should have a different mesh file
  EXPECT_NE(actorNameToShapeFile["duck_shared_1"], actorNameToShapeFile["duck_different"]);

  // Verify mesh files exist (already validated per-actor above via ValidateShapeFile)
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, PrefabPortability) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  auto* scene = context->CreateScene("prefab_portability");
  MOCHI_DEFER(context->DestroyScene(scene));

  auto tempDir = CreateTempDirectory("mochi_prefab_portability", ExpectOK{});

  // Create a prefab file in our temp directory
  std::string_view constexpr kSrcPrefabJson = R"({
  "actors": {
    "rigid": [
      {
        "colliderType": "Box",
        "layer": "Object",
        "name": "BottomCube",
        "scale": [
          0.10000000149011612,
          0.10000000149011612,
          0.10000000149011612
        ],
        "shape": "cube/cube_minimal.mochi.json",
        "translation": [
          0,
          0.05000000074505806,
          0
        ]
      },
      {
        "colliderType": "Box",
        "layer": "Object",
        "name": "MiddleCube",
        "scale": [
          0.10000000149011612,
          0.10000000149011612,
          0.10000000149011612
        ],
        "shape": "cube/cube_minimal.mochi.json",
        "translation": [
          0,
          0.40000000596046448,
          0
        ]
      },
      {
        "colliderType": "Box",
        "layer": "Object",
        "name": "TopCube",
        "scale": [
          0.10000000149011612,
          0.10000000149011612,
          0.10000000149011612
        ],
        "shape": "cube/cube_minimal.mochi.json",
        "translation": [
          0,
          0.75,
          0
        ]
      }
    ]
  },
  "scene": {
    "description": "Stack of 3 rigid cubes using the minimal cube mesh."
  }
})";
  auto srcFilePath = tempDir.Path() / "cube_stack_original.mochi_scene";
  WriteFile(srcFilePath, kSrcPrefabJson, test::ExpectOK{});

  // Add a simple scene with rigid actors
  prefab::AddToScene(
      srcFilePath.string(), GetAssetsDir(), scene, prefab::PrefabParams{}, ExpectOK{});

  // Export inside assets directory (normal case)
  auto prefabFileInside = ExportScene(scene, "cube_stack_inside", tempDir.Path());

  // Export outside assets directory (portability case)
  std::filesystem::path outsideDir = tempDir.Path() / "prefab_exports_outside_assets";
  prefab::ExportScene(scene, "cube_stack_outside", outsideDir.string(), ExpectOK{});
  auto prefabFileOutside = outsideDir / "cube_stack_outside" / "cube_stack_outside.mochi_scene";

  // Test round-trip loading for both locations
  TestRoundTrip(scene, context, prefabFileInside, tempDir.Path());
  TestRoundTrip(scene, context, prefabFileOutside, outsideDir);
}

TEST_IF(MOCHI_USE_HDF5, PrefabExport, ExportDeterminism) {
  // Test that prefab export is deterministic
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  // Test with mixed scene containing both rigid and soft actors
  {
    auto* scene = context->CreateScene("test_mixed_export");
    MOCHI_DEFER(context->DestroyScene(scene));

    auto tempDir = CreateTempDirectory("export_determinism_mixed", ExpectOK{});

    auto mixedScenePath =
        CreateTempPrefabFile(kSoftSphereOnRigidCubeJson, "mixed_scene.mochi_scene", tempDir.Path());

    // Load the mixed scene
    prefab::AddToScene(
        mixedScenePath.string(), GetAssetsDir(), scene, prefab::PrefabParams{}, ExpectOK{});

    // First export
    auto exportedPrefabFile = ExportScene(scene, "determinism_test", tempDir.Path());

    // Read first export JSON content
    std::ifstream file1(exportedPrefabFile);
    ASSERT_TRUE(file1.is_open()) << "Could not open first export file: "
                                 << exportedPrefabFile.string();
    std::string content1((std::istreambuf_iterator<char>(file1)), std::istreambuf_iterator<char>());
    file1.close();

    // Load the exported prefab into a new scene (this loads all data into memory)
    auto* scene2 = context->CreateScene("test_mixed_export");
    MOCHI_DEFER(context->DestroyScene(scene2));

    prefab::AddToScene(
        exportedPrefabFile.string(),
        tempDir.Path().string(),
        scene2,
        prefab::PrefabParams{},
        ExpectOK{});

    // Delete the first export - should be safe since prefab data is now in memory
    std::filesystem::remove_all(exportedPrefabFile.parent_path());

    // Export the loaded scene to the same location with same name
    auto exportedPrefabFile2 = ExportScene(scene2, "determinism_test", tempDir.Path());
    std::ifstream file2(exportedPrefabFile2);
    ASSERT_TRUE(file2.is_open()) << "Could not open second export file: "
                                 << exportedPrefabFile2.string();
    std::string content2((std::istreambuf_iterator<char>(file2)), std::istreambuf_iterator<char>());
    file2.close();

    // Compare JSON content directly - should be identical if export is deterministic
    EXPECT_STREQ(content1.c_str(), content2.c_str())
        << "Exported JSON content should be identical for deterministic export";
  }

  // The Franka assets used below are not shipped externally.
#if MOCHI_INTERNAL
  // Test with articulated actor scene (franka) - more complex case
  {
    auto* scene = context->CreateScene("test_articulated_export");
    MOCHI_DEFER(context->DestroyScene(scene));

    auto tempDir = CreateTempDirectory("export_determinism_articulated", ExpectOK{});

    // Use franka arm scene as it's complex
    auto frankaScenePath = CreateTempPrefabFile(
        mochi::test::details::kFrankaHandJson, "franka_hand.mochi_scene", tempDir.Path());

    // Load the franka scene
    prefab::AddToScene(
        frankaScenePath.string(), GetAssetsDir(), scene, prefab::PrefabParams{}, ExpectOK{});

    // First export
    auto exportedPrefabFile = ExportScene(scene, "franka_determinism_test", tempDir.Path());

    // Read first export string content
    std::ifstream file1(exportedPrefabFile);
    ASSERT_TRUE(file1.is_open()) << "Could not open first export file: "
                                 << exportedPrefabFile.string();
    std::string content1((std::istreambuf_iterator<char>(file1)), std::istreambuf_iterator<char>());
    file1.close();

    // Load the exported prefab into a new scene (this loads all data into memory)
    // Use the same scene name to ensure the exported description is identical
    auto* scene2 = context->CreateScene("test_articulated_export");
    MOCHI_DEFER(context->DestroyScene(scene2));

    prefab::AddToScene(
        exportedPrefabFile.string(),
        tempDir.Path().string(),
        scene2,
        prefab::PrefabParams{},
        ExpectOK{});

    // Delete the first export - should be safe since prefab data is now in memory
    std::filesystem::remove_all(exportedPrefabFile.parent_path());

    // Export the loaded scene to the same location
    auto exportedPrefabFile2 = ExportScene(scene2, "franka_determinism_test", tempDir.Path());

    // Read second export content
    std::ifstream file2(exportedPrefabFile2);
    ASSERT_TRUE(file2.is_open()) << "Could not open second export file: "
                                 << exportedPrefabFile2.string();
    std::string content2((std::istreambuf_iterator<char>(file2)), std::istreambuf_iterator<char>());
    file2.close();

    // Compare JSON content directly - should be identical if export is deterministic
    EXPECT_STREQ(content1.c_str(), content2.c_str())
        << "Exported JSON content should be identical for deterministic export";
  }
#endif
}

// The soft-skinned Allegro assets are not shipped externally.
#if MOCHI_USE_HDF5 && !MOCHI_DEBUG && MOCHI_INTERNAL
#define MOCHI_HDF5_NOT_DEBUG_AND_INTERNAL 1
#else
#define MOCHI_HDF5_NOT_DEBUG_AND_INTERNAL 0
#endif
// Test times out in debug build.
TEST_IF(MOCHI_HDF5_NOT_DEBUG_AND_INTERNAL, PrefabExport, ExportScene_SoftSkinnedActor) {
  // Test for soft skinned actor export with attachment links
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  auto* scene = context->CreateScene("test_soft_skinned_export");
  MOCHI_DEFER(context->DestroyScene(scene));

  auto tempDir = CreateTempDirectory("mochi_export_allegro_soft", ExpectOK{});

  prefab::AddToScene(
      GetAssetPath("allegro_soft/allegro_soft.mochi_prefab"),
      GetAssetsDir(),
      scene,
      prefab::PrefabParams{},
      ExpectOK{});

  // Capture original material properties from the scene before export
  DynamicArray<SoftMaterialParams> originalMaterials;
  scene->ForEachActor([&](Actor const* actor) {
    if (actor->GetType() == ActorType::Soft) {
      Error materialError;
      auto material = actor->GetSoftMaterialParams(materialError);
      if (materialError.IsOK()) {
        originalMaterials.push_back(material);
      }
    }
  });

  ASSERT_EQ(originalMaterials.size(), 4)
      << "Allegro soft hand should have 4 soft fingertip actors in the original scene";

  auto prefabFile = ExportScene(scene, "allegro_soft", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  // Validate soft skinned actors were exported
  EXPECT_GT(exportedPrefab.actors.softSkinned.size(), 0)
      << "Scene should contain at least one soft skinned actor";

  auto const& exportedSoftSkinned = exportedPrefab.actors.softSkinned[0];

  // Basic soft skinned actor validation
  EXPECT_FALSE(exportedSoftSkinned.skeletonParams.name.empty())
      << "Soft skinned actor should have a skeleton name";

  // Validate the soft skinned actor has soft actors attached
  EXPECT_GT(exportedSoftSkinned.softParams.size(), 0)
      << "Soft skinned actor should have nested soft actors";

  // For allegro_soft, we expect 4 soft actors (one for each fingertip)
  EXPECT_EQ(exportedSoftSkinned.softParams.size(), 4)
      << "Allegro soft hand should have 4 soft fingertip actors";

  // Validate the links
  char const* const expectedLinks[] = {
      "link_15.0_digit2_sensor_base",
      "link_11.0_digit2_sensor_base",
      "link_7.0_digit2_sensor_base",
      "link_3.0_digit2_sensor_base"};
  ASSERT_EQ(isize(expectedLinks), isize(exportedSoftSkinned.softParams));
  for (int i = 0; i < isize(expectedLinks); ++i) {
    EXPECT_STREQ(expectedLinks[i], exportedSoftSkinned.softParams[i].link.c_str());
  }

  // Validate each soft actor properties
  for (size_t i = 0; i < exportedSoftSkinned.softParams.size(); ++i) {
    auto const& softActor = exportedSoftSkinned.softParams[i];

    EXPECT_FALSE(softActor.name.empty()) << "Soft actor " << i << " should have a name";
    EXPECT_FALSE(softActor.shapeFile.empty()) << "Soft actor " << i << " should have a shape file";

    // Verify mesh files exist on disk
    ValidateShapeFile(
        std::string(softActor.shapeFile),
        tempDir.Path(),
        prefabFile,
        "Soft skinned soft actor " + std::to_string(i));

    // Validate soft skinned specific settings
    EXPECT_FALSE(softActor.useRecentering)
        << "Soft actors in soft skinned actors should have useRecentering=false";
    EXPECT_FALSE(softActor.hasGravity)
        << "Soft actors in soft skinned actors should have hasGravity=false";

    // Validate material properties match the original scene values
    EXPECT_EQ(softActor.material, originalMaterials[i]);
  }

  // Validate the skeleton parameters (articulated actor part)
  EXPECT_GT(exportedSoftSkinned.skeletonParams.links.size(), 0) << "Skeleton should have links";
  EXPECT_GT(exportedSoftSkinned.skeletonParams.joints.size(), 0) << "Skeleton should have joints";

  // Verify link shape files exist
  for (size_t i = 0; i < exportedSoftSkinned.skeletonParams.links.size(); ++i) {
    ValidateShapeFile(
        std::string(exportedSoftSkinned.skeletonParams.links[i].shapeFile),
        tempDir.Path(),
        prefabFile,
        "Soft skinned link " + std::to_string(i));
  }

  TestRoundTrip(scene, context, prefabFile, tempDir.Path());
}
#undef MOCHI_HDF5_NOT_DEBUG_AND_INTERNAL

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportScene_SoftSkinnedActorWithoutAttachmentLinks) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("test_soft_skinned_internal_export");
  MOCHI_DEFER(context->DestroyScene(scene));

  prefab::AddToScene(
      GetAssetPath("soft_character/letters/m.mochi_prefab"), GetAssetsDir(), scene, {}, ExpectOK{});

  auto tempDir = CreateTempDirectory("mochi_export_soft_skinned_internal", ExpectOK{});
  auto prefabFile = ExportScene(scene, "soft_skinned_internal", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_EQ(1, isize(exportedPrefab.actors.softSkinned));
  auto const& softSkinned = exportedPrefab.actors.softSkinned[0];
  ASSERT_EQ(1, isize(softSkinned.softParams));
  EXPECT_TRUE(softSkinned.softParams[0].link.empty());
  EXPECT_EQ(EnergyPoseMode::Posed, softSkinned.softParams[0].stressMode);
  EXPECT_TRUE(softSkinned.softParams[0].hasInertia);
  TestRoundTrip(scene, context, prefabFile, tempDir.Path());
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportScene_SoftSkinnedActorEffectiveSoftNames) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("effective_soft_names_export");
  MOCHI_DEFER(context->DestroyScene(scene));

  SoftSkinnedActorParams params;
  auto& skeleton = params.skeletonParams;
  skeleton.name = "Skel";
  skeleton.joints = {{.type = ArticulatedJointType::Free}};
  skeleton.links = {
      {.name = "soft_0",
       .parentLink = -1,
       .shape = CreateUnitCubeTetMeshShape(context),
       .colliderType = ColliderType::None}};

  auto makeSoft = [&](char const* name) {
    NestedSoftActorParams soft;
    soft.name = name;
    soft.shape = CreateUnitCubeTetSoftShape(context);
    soft.hasInertia = false;
    soft.stressMode = EnergyPoseMode::Unposed;
    return soft;
  };
  params.softParams = {makeSoft("named"), makeSoft(""), makeSoft(""), makeSoft("soft_2")};

  Actor* actor = scene->CreateSoftSkinnedActor(params, ExpectOK{});
  ASSERT_NE(nullptr, actor);
  auto const& runtimeSofts = actor->GetNestedSoftActors(ExpectOK{});
  ASSERT_EQ(4, isize(runtimeSofts));
  EXPECT_STREQ("Skel/named", scene->GetActor(runtimeSofts[0])->GetName());
  EXPECT_STREQ("Skel/soft_1", scene->GetActor(runtimeSofts[1])->GetName());
  EXPECT_STREQ("Skel/soft_3", scene->GetActor(runtimeSofts[2])->GetName());
  EXPECT_STREQ("Skel/soft_2", scene->GetActor(runtimeSofts[3])->GetName());

  auto* sourceCubeActor = CreateRigidCubeActor(context, scene, "Cube");
  scene->EnableActorContactSymmetric(
      sourceCubeActor->GetHandle(),
      runtimeSofts[1],
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});

  auto tempDir = CreateTempDirectory("mochi_export_effective_soft_names", ExpectOK{});
  auto prefabFile = ExportScene(scene, "effective_soft_names", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_EQ(1, isize(exportedPrefab.actors.softSkinned));
  auto const& softSkinned = exportedPrefab.actors.softSkinned[0];
  ASSERT_EQ(4, isize(softSkinned.softParams));
  for (auto const& soft : softSkinned.softParams) {
    EXPECT_EQ(EnergyPoseMode::Posed, soft.gravityMode);
    EXPECT_FALSE(soft.hasInertia);
    EXPECT_EQ(EnergyPoseMode::Unposed, soft.stressMode);
  }
  EXPECT_STREQ("named", softSkinned.softParams[0].name.c_str());
  EXPECT_STREQ("soft_1", softSkinned.softParams[1].name.c_str());
  EXPECT_STREQ("soft_3", softSkinned.softParams[2].name.c_str());
  EXPECT_STREQ("soft_2", softSkinned.softParams[3].name.c_str());

  ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
  ASSERT_TRUE(exportedPrefab.contactFilter->actorContactSymmetric.has_value());
  auto containsActor = [](prefab::ActorContactEntry const& entry, DynamicString const& actorName) {
    for (auto const& name : entry.actors) {
      if (name == actorName) {
        return true;
      }
    }
    return false;
  };

  bool foundSoftContactFilter = false;
  for (auto const& entry : *exportedPrefab.contactFilter->actorContactSymmetric) {
    if (containsActor(entry, "Cube") && containsActor(entry, "Skel/soft_1")) {
      EXPECT_FALSE(entry.enable);
      foundSoftContactFilter = true;
    }
  }
  EXPECT_TRUE(foundSoftContactFilter);

  auto reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  ASSERT_EQ(1, isize(reloaded.actors.softSkinned));
  ASSERT_EQ(4, isize(reloaded.actors.softSkinned[0].softParams));
  reloaded.actors.softSkinned[0].softParams[1].name = "";

  auto* newScene = context->CreateScene("roundtrip_effective_soft_name_reference");
  MOCHI_DEFER(context->DestroyScene(newScene));
  prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});

  auto findActor = [&](DynamicString const& name) -> Actor const* {
    Actor const* found = nullptr;
    newScene->ForEachActor([&](Actor const* candidate) {
      if (name == candidate->GetName()) {
        found = candidate;
      }
    });
    return found;
  };
  auto const* roundTripCubeActor = findActor("Cube");
  auto const* roundTripSoftActor = findActor("Skel/soft_1");
  ASSERT_NE(nullptr, roundTripCubeActor);
  ASSERT_NE(nullptr, roundTripSoftActor);

  auto const* sceneImpl = static_cast<SceneImpl const*>(newScene);
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(
      roundTripCubeActor->GetHandle(), roundTripSoftActor->GetHandle(), ExpectOK{}));
}

TEST_IF(MOCHI_USE_HDF5, PrefabExport, ExportScene_SoftSkinnedActorLinkedPadRoundTrips) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("linked_pad_export");
  MOCHI_DEFER(context->DestroyScene(scene));

  // A pad on the tip of an arm whose root link is off the articulation root
  SoftSkinnedActorParams params;
  auto& skeleton = params.skeletonParams;
  skeleton.name = "Arm";
  skeleton.worldFromRoot = TransformRT{Quaternion::RotationX(0.3_r), Real3{0.1_r, 0.2_r, 0.3_r}};
  skeleton.joints = {
      {.type = ArticulatedJointType::Free,
       .parentLinkFromJoint = TransformRT{Real3{0_r, 0.5_r, 0_r}}},
      {.type = ArticulatedJointType::Revolute,
       .parentLinkFromJoint = TransformRT{Quaternion::RotationZ(0.7_r), Real3{1_r, 0_r, 0_r}},
       .axis = {0_r, 0_r, 1_r}}};
  skeleton.links = {
      {.name = "root",
       .parentLink = -1,
       .shape = CreateUnitCubeTetMeshShape(context),
       .colliderType = ColliderType::None},
      {.name = "tip",
       .parentLink = 0,
       .shape = CreateUnitCubeTetMeshShape(context),
       .colliderType = ColliderType::None}};
  auto& pad = params.softParams.push_back();
  pad.name = "pad";
  pad.shape = CreateUnitCubeTetSoftShape(context);
  pad.link = "tip";
  Actor const* actor = scene->CreateSoftSkinnedActor(params, ExpectOK{});

  auto tempDir = CreateTempDirectory("mochi_export_linked_pad", ExpectOK{});
  auto const prefabFile = ExportScene(scene, "linked_pad", tempDir.Path());
  auto const reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  auto* newScene = context->CreateScene("linked_pad_roundtrip");
  MOCHI_DEFER(context->DestroyScene(newScene));
  auto const result = prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});

  ASSERT_EQ(1, isize(result.actors));
  auto const nodes = [](Scene* s, Actor const* a) {
    return Unflatten<Real3 const>(
        s->GetActor(a->GetNestedSoftActors(ExpectOK{})[0])->GetMesh().coordinates);
  };
  auto const original = nodes(scene, actor);
  auto const roundTrip = nodes(newScene, result.actors[0]);
  ASSERT_EQ(isize(original), isize(roundTrip));
  for (int i = 0; i < isize(original); ++i) {
    EXPECT_NEAR_TOL(original[i], roundTrip[i], 1e-5_r);
  }
}

TEST_IF(
    MOCHI_HDF5_AND_INTERNAL,
    PrefabExport,
    ExportScene_DuplicateSoftSkinnedActorsGetLocalNestedNames) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("dup_soft_skinned_export");
  MOCHI_DEFER(context->DestroyScene(scene));

  // Two instances of the same soft-skinned prefab share a base name, so export uniquifies the
  // second actor's name (e.g. "X" -> "X1"). Its nested soft actors inherit that uniquified parent
  // name; stripping the runtime prefix instead of the export name would trip an assert (dev) or
  // emit a malformed "/name" (opt) and break the round-trip.
  for (int i = 0; i < 2; ++i) {
    prefab::AddToScene(
        GetAssetPath("allegro_soft/allegro_soft.mochi_prefab"),
        GetAssetsDir(),
        scene,
        {},
        ExpectOK{});
  }

  auto tempDir = CreateTempDirectory("mochi_export_dup_soft_skinned", ExpectOK{});
  auto prefabFile = ExportScene(scene, "dup_soft_skinned", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_EQ(2, isize(exportedPrefab.actors.softSkinned));
  auto const& first = exportedPrefab.actors.softSkinned[0];
  auto const& second = exportedPrefab.actors.softSkinned[1];
  EXPECT_FALSE(first.skeletonParams.name.empty());
  EXPECT_FALSE(second.skeletonParams.name.empty());
  EXPECT_NE(first.skeletonParams.name, second.skeletonParams.name);
  ASSERT_GT(isize(first.softParams), 0);
  ASSERT_EQ(first.softParams.size(), second.softParams.size());
  for (int i = 0; i < isize(first.softParams); ++i) {
    EXPECT_FALSE(first.softParams[i].name.empty());
    EXPECT_EQ(std::string::npos, std::string(first.softParams[i].name).find('/'));
    EXPECT_STREQ(first.softParams[i].name.c_str(), second.softParams[i].name.c_str());
  }
  TestRoundTrip(scene, context, prefabFile, tempDir.Path());
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportContactFilter) {
  // Test contact filter export with both named and unnamed actors
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));

  auto* scene = context->CreateScene("contact_filter_export_test");
  MOCHI_DEFER(context->DestroyScene(scene));

  auto shapeHandle = context->LoadShapeFromFile(
      GetAssetPath("cube/cube_minimal.mochi.json"),
      Real3{0.1_r, 0.1_r, 0.1_r},
      TransformRT{Quaternion::Identity(), Real3{0_r, 0_r, 0_r}},
      ExpectOK{});
  // Create named actors for layer and actor contact testing
  RigidActorParams namedParams1;
  namedParams1.name = "NamedActorA";
  namedParams1.layer = "LayerA";
  namedParams1.shape = shapeHandle;
  namedParams1.colliderType = ColliderType::Box;
  namedParams1.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{0_r, 0_r, 0_r}};
  auto* namedActor1 = scene->CreateRigidActor(namedParams1, ExpectOK{});

  RigidActorParams namedParams2;
  namedParams2.name = "NamedActorB";
  namedParams2.layer = "LayerB";
  namedParams2.shape = shapeHandle;
  namedParams2.colliderType = ColliderType::Box;
  namedParams2.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{1_r, 0_r, 0_r}};
  auto* namedActor2 = scene->CreateRigidActor(namedParams2, ExpectOK{});

  // Create unnamed actors to test name generation
  RigidActorParams unnamedParams1;
  unnamedParams1.name = ""; // Unnamed
  unnamedParams1.layer = "LayerC";
  unnamedParams1.shape = shapeHandle;
  unnamedParams1.colliderType = ColliderType::Box;
  unnamedParams1.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{2_r, 0_r, 0_r}};
  auto* unnamedActor1 = scene->CreateRigidActor(unnamedParams1, ExpectOK{});

  RigidActorParams unnamedParams2;
  unnamedParams2.name = ""; // Unnamed
  unnamedParams2.layer = "LayerC";
  unnamedParams2.shape = shapeHandle;
  unnamedParams2.colliderType = ColliderType::Box;
  unnamedParams2.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{3_r, 0_r, 0_r}};
  auto* unnamedActor2 = scene->CreateRigidActor(unnamedParams2, ExpectOK{});

  // Set up contact filters
  scene->EnableLayerContactSymmetric("LayerA", "LayerB", false, ExpectOK{});
  scene->EnableActorContactSymmetric(
      namedActor1->GetHandle(),
      namedActor2->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});
  scene->EnableActorContactSymmetric(
      unnamedActor1->GetHandle(),
      unnamedActor2->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});

  // Export the scene
  auto tempDir = CreateTempDirectory("export_contact_filter", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_export", tempDir.Path());

  // Load and verify the exported prefab
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_TRUE(exportedPrefab.contactFilter.has_value())
      << "Exported prefab should have contactFilter";

  auto const& filter = *exportedPrefab.contactFilter;

  // Verify layer contact filter
  EXPECT_TRUE(filter.layerContactSymmetric.has_value());
  EXPECT_GT(filter.layerContactSymmetric->size(), 0);
  bool foundLayerFilter = false;
  for (auto const& entry : *filter.layerContactSymmetric) {
    if ((entry.layers[0] == "LayerA" && entry.layers[1] == "LayerB") ||
        (entry.layers[0] == "LayerB" && entry.layers[1] == "LayerA")) {
      EXPECT_FALSE(entry.enable);
      foundLayerFilter = true;
    }
  }
  EXPECT_TRUE(foundLayerFilter) << "Should find LayerA-LayerB contact filter";

  // All actor names in filters should be non-empty (unnamed get auto-generated names)
  EXPECT_TRUE(filter.actorContactSymmetric.has_value());
  for (auto const& entry : *filter.actorContactSymmetric) {
    EXPECT_FALSE(entry.actors[0].empty()) << "Actor names should not be empty in filter";
    EXPECT_FALSE(entry.actors[1].empty()) << "Actor names should not be empty in filter";
    EXPECT_FALSE(entry.enable);
  }

  // Verify all exported actors have non-empty names
  EXPECT_EQ(exportedPrefab.actors.rigid.size(), 4);
  for (auto const& actor : exportedPrefab.actors.rigid) {
    EXPECT_FALSE(actor.name.empty()) << "All exported actors should have names";
  }
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportContactFilter_UsesExportedNestedLinkNames) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("contact_filter_nested_link_export_test");
  MOCHI_DEFER(context->DestroyScene(scene));

  prefab::ScenePrefab scenePrefab;
  scenePrefab.actors.articulated.push_back(MakeSingleLinkRobot("Robot", "boneA"));
  scenePrefab.actors.articulated.push_back(MakeSingleLinkRobot("Robot", "boneA"));
  scenePrefab.actors.articulated.push_back(MakeSingleLinkRobot("Robot", ""));
  auto& cube = scenePrefab.actors.rigid.push_back();
  cube.name = "Cube";
  cube.shapeFile = "cube/cube_minimal.mochi.json";
  cube.colliderType = ColliderType::Box;

  prefab::LoadShapes(scenePrefab, GetAssetsDir(), context, ExpectOK{});
  auto const result = prefab::AddToScene(scenePrefab, scene, {}, ExpectOK{});
  auto robots = result.Filter(ActorType::Articulated);
  auto rigids = result.Filter(ActorType::Rigid);
  ASSERT_EQ(3, isize(robots));
  ASSERT_EQ(1, isize(rigids));

  for (auto const* robot : robots) {
    auto const& links = robot->GetNestedLinkActors(ExpectOK{});
    ASSERT_EQ(1, isize(links));
    scene->EnableActorContactSymmetric(
        rigids[0]->GetHandle(),
        links[0],
        /*enable*/ false,
        IncludeNestedActors::No,
        ExpectOK{});
  }

  auto tempDir = CreateTempDirectory("export_contact_filter_nested_link_names", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_nested_link_names", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
  ASSERT_TRUE(exportedPrefab.contactFilter->actorContactSymmetric.has_value());
  auto containsActor = [](prefab::ActorContactEntry const& entry, DynamicString const& actorName) {
    for (auto const& name : entry.actors) {
      if (name == actorName) {
        return true;
      }
    }
    return false;
  };

  DynamicArray<DynamicString> expectedNestedLinkNames;
  int namedLinkCount = 0;
  int fallbackLinkCount = 0;
  for (auto const& actor : exportedPrefab.actors.articulated) {
    ASSERT_EQ(1, isize(actor.links));

    DynamicString nestedLinkName = actor.name;
    nestedLinkName += "/";
    nestedLinkName += actor.links[0].name;
    expectedNestedLinkNames.push_back(std::move(nestedLinkName));

    if (actor.links[0].name == "boneA") {
      ++namedLinkCount;
    } else {
      ++fallbackLinkCount;
      EXPECT_FALSE(actor.links[0].name.empty());
    }
  }
  EXPECT_EQ(2, namedLinkCount);
  EXPECT_EQ(1, fallbackLinkCount);

  for (auto const& nestedLinkName : expectedNestedLinkNames) {
    bool foundFilter = false;
    for (auto const& entry : *exportedPrefab.contactFilter->actorContactSymmetric) {
      foundFilter |= containsActor(entry, "Cube") && containsActor(entry, nestedLinkName);
    }
    EXPECT_TRUE(foundFilter);
  }

  // Re-import and confirm each entry reconnects to the correct nested link actor: the exported
  // names must match the nested link names recreated on import (a mismatch silently drops the
  // filter). The unnamed link case also verifies fallback link names are included in exported actor
  // contact-filter names. String checks above only prove the export side; this closes the round
  // trip.
  auto reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  auto* newScene = context->CreateScene("roundtrip");
  MOCHI_DEFER(context->DestroyScene(newScene));
  prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});

  auto findActor = [&](DynamicString const& name) -> Actor const* {
    Actor const* actor = nullptr;
    newScene->ForEachActor([&](Actor const* candidate) {
      if (name == candidate->GetName()) {
        actor = candidate;
      }
    });
    return actor;
  };
  auto const* sceneImpl = static_cast<SceneImpl const*>(newScene);
  Actor const* cubeActor = findActor("Cube");
  ASSERT_NE(nullptr, cubeActor);
  for (auto const& nestedLinkName : expectedNestedLinkNames) {
    Actor const* linkActor = findActor(nestedLinkName);
    ASSERT_NE(nullptr, linkActor);
    EXPECT_FALSE(sceneImpl->IsActorContactEnabled(
        cubeActor->GetHandle(), linkActor->GetHandle(), ExpectOK{}));
  }
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportContactFilter_UsesExportedNestedSoftNames) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("contact_filter_nested_soft_export_test");
  MOCHI_DEFER(context->DestroyScene(scene));

  SoftSkinnedActorParams params;
  auto& skeleton = params.skeletonParams;
  skeleton.name = "Skel";
  skeleton.joints = {{.type = ArticulatedJointType::Free}};
  skeleton.links = {
      {.name = "bone",
       .parentLink = -1,
       .shape = CreateUnitCubeTetMeshShape(context),
       .colliderType = ColliderType::None}};

  auto& soft = params.softParams.push_back();
  soft.name = "soft";
  soft.shape = CreateUnitCubeTetSoftShape(context);
  soft.hasStress = false;

  Actor* skel = scene->CreateSoftSkinnedActor(params, ExpectOK{});
  ASSERT_NE(nullptr, skel);
  auto softActors = skel->GetNestedSoftActors(ExpectOK{});
  ASSERT_EQ(1, isize(softActors));
  auto* cube = CreateRigidCubeActor(context, scene, "Cube");
  scene->EnableActorContactSymmetric(
      cube->GetHandle(),
      softActors[0],
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});

  auto tempDir = CreateTempDirectory("export_contact_filter_nested_soft", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_nested_soft", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_EQ(1, isize(exportedPrefab.actors.softSkinned));
  auto const& exportedSoftSkinned = exportedPrefab.actors.softSkinned[0];
  ASSERT_EQ(1, isize(exportedSoftSkinned.softParams));
  EXPECT_EQ(EnergyPoseMode::Posed, exportedSoftSkinned.softParams[0].inertiaMode);
  EXPECT_FALSE(exportedSoftSkinned.softParams[0].hasStress);
  DynamicString nestedSoftName = exportedSoftSkinned.skeletonParams.name;
  nestedSoftName += "/";
  nestedSoftName += exportedSoftSkinned.softParams[0].name;

  ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
  ASSERT_TRUE(exportedPrefab.contactFilter->actorContactSymmetric.has_value());
  bool foundFilter = false;
  for (auto const& entry : *exportedPrefab.contactFilter->actorContactSymmetric) {
    foundFilter |= entry.actors.size() == 2 &&
        ((entry.actors[0] == "Cube" && entry.actors[1] == nestedSoftName) ||
         (entry.actors[0] == nestedSoftName && entry.actors[1] == "Cube"));
  }
  EXPECT_TRUE(foundFilter);

  auto reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  auto* newScene = context->CreateScene("roundtrip");
  MOCHI_DEFER(context->DestroyScene(newScene));
  prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});

  auto findActor = [&](DynamicString const& name) -> Actor const* {
    Actor const* actor = nullptr;
    newScene->ForEachActor([&](Actor const* candidate) {
      if (name == candidate->GetName()) {
        actor = candidate;
      }
    });
    return actor;
  };
  Actor const* cubeActor = findActor("Cube");
  Actor const* softActor = findActor(nestedSoftName);
  ASSERT_NE(nullptr, cubeActor);
  ASSERT_NE(nullptr, softActor);

  auto const* sceneImpl = static_cast<SceneImpl const*>(newScene);
  EXPECT_FALSE(
      sceneImpl->IsActorContactEnabled(cubeActor->GetHandle(), softActor->GetHandle(), ExpectOK{}));
  EXPECT_FALSE(
      sceneImpl->IsActorContactEnabled(softActor->GetHandle(), cubeActor->GetHandle(), ExpectOK{}));
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportContactFilter_RoundTripsSelfContact) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("contact_filter_self_contact_export_test");
  MOCHI_DEFER(context->DestroyScene(scene));

  prefab::ScenePrefab scenePrefab;
  scenePrefab.actors.articulated.push_back(MakeSingleLinkRobot("Robot"));
  prefab::LoadShapes(scenePrefab, GetAssetsDir(), context, ExpectOK{});
  auto const result = prefab::AddToScene(scenePrefab, scene, {}, ExpectOK{});
  auto const robots = result.Filter(ActorType::Articulated);
  ASSERT_EQ(1, isize(robots));
  auto* robot = robots[0];
  ASSERT_EQ(1, isize(robot->GetNestedLinkActors(ExpectOK{})));

  // Export canonicalizes disabled self-pairs as actorContactSymmetric entries. Exact scope on the
  // articulated parent must survive the round trip without widening to its nested link.
  auto* cube = CreateRigidCubeActor(context, scene, "Cube");
  scene->EnableActorContactSymmetric(
      cube->GetHandle(),
      cube->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});
  scene->EnableActorContactSymmetric(
      robot->GetHandle(),
      robot->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});

  auto tempDir = CreateTempDirectory("export_contact_filter_self_contact", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_self_contact", tempDir.Path());

  std::string exportedJson;
  ReadFile(prefabFile, exportedJson, ExpectOK{});
  EXPECT_NE(std::string::npos, exportedJson.find("\"includeNestedActors\": false"));

  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
  ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
  ASSERT_TRUE(exportedPrefab.contactFilter->actorContactSymmetric.has_value());
  bool foundCubeSelfPair = false;
  bool foundRobotSelfPair = false;
  for (auto const& entry : *exportedPrefab.contactFilter->actorContactSymmetric) {
    if (entry.actors.size() == 2 && entry.actors[0] == "Cube" && entry.actors[1] == "Cube") {
      foundCubeSelfPair = true;
      EXPECT_FALSE(entry.enable);
      EXPECT_TRUE(entry.includeNestedActors);
    }
    if (entry.actors.size() == 2 && entry.actors[0] == "Robot" && entry.actors[1] == "Robot") {
      foundRobotSelfPair = true;
      EXPECT_FALSE(entry.enable);
      EXPECT_FALSE(entry.includeNestedActors);
    }
  }
  EXPECT_TRUE(foundCubeSelfPair);
  EXPECT_TRUE(foundRobotSelfPair);

  auto reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  auto* newScene = context->CreateScene("roundtrip");
  MOCHI_DEFER(context->DestroyScene(newScene));
  prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});

  auto findActor = [&](DynamicString const& name) -> Actor const* {
    Actor const* actor = nullptr;
    newScene->ForEachActor([&](Actor const* candidate) {
      if (name == candidate->GetName()) {
        actor = candidate;
      }
    });
    return actor;
  };
  Actor const* cubeActor = findActor("Cube");
  Actor const* robotActor = findActor("Robot");
  Actor const* robotLink = findActor("Robot/boneA");
  ASSERT_NE(nullptr, cubeActor);
  ASSERT_NE(nullptr, robotActor);
  ASSERT_NE(nullptr, robotLink);

  auto const* sceneImpl = static_cast<SceneImpl const*>(newScene);
  EXPECT_FALSE(
      sceneImpl->IsActorContactEnabled(cubeActor->GetHandle(), cubeActor->GetHandle(), ExpectOK{}));
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(
      robotActor->GetHandle(), robotActor->GetHandle(), ExpectOK{}));
  EXPECT_TRUE(
      sceneImpl->IsActorContactEnabled(robotLink->GetHandle(), robotLink->GetHandle(), ExpectOK{}));
}

TEST_IF(
    MOCHI_HDF5_AND_INTERNAL,
    PrefabExport,
    ExportContactConfiguration_AvoidsTopLevelNestedNameCollision) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("contact_filter_top_level_nested_collision");
  MOCHI_DEFER(context->DestroyScene(scene));

  auto* topLevelActor = CreateRigidCubeActor(context, scene, "Robot/boneA");

  prefab::ArticulatedActorPrefab robot;
  robot.name = "Robot";
  robot.joints.resize(1);
  robot.joints[0].type = ArticulatedJointType::Free;
  robot.links.resize(1);
  robot.links[0].name = "boneA";
  robot.links[0].parentLink = -1;
  robot.links[0].shapeFile = "articulated/two_links_revolute/bone_a.mochi.h5";
  robot.links[0].colliderType = ColliderType::Box;

  prefab::ScenePrefab scenePrefab;
  scenePrefab.actors.articulated.push_back(robot);
  prefab::LoadShapes(scenePrefab, GetAssetsDir(), context, ExpectOK{});
  auto const result = prefab::AddToScene(scenePrefab, scene, {}, ExpectOK{});
  auto robots = result.Filter(ActorType::Articulated);
  ASSERT_EQ(1, isize(robots));

  auto const& links = robots[0]->GetNestedLinkActors(ExpectOK{});
  ASSERT_EQ(1, isize(links));
  scene->EnableActorContactSymmetric(
      topLevelActor->GetHandle(),
      links[0],
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});
  ContactPairParamsOverride paramsOverride;
  paramsOverride.penaltyCoefficient = 7_r;
  scene->SetContactPairParamsOverride(
      topLevelActor->GetHandle(), links[0], paramsOverride, ExpectOK{});

  auto tempDir =
      CreateTempDirectory("export_contact_filter_top_level_nested_collision", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_top_level_nested_collision", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_EQ(1, isize(exportedPrefab.actors.rigid));
  ASSERT_EQ(1, isize(exportedPrefab.actors.articulated));
  ASSERT_EQ(1, isize(exportedPrefab.actors.articulated[0].links));

  DynamicString rigidName = exportedPrefab.actors.rigid[0].name;
  DynamicString nestedLinkName = exportedPrefab.actors.articulated[0].name;
  nestedLinkName += "/";
  nestedLinkName += exportedPrefab.actors.articulated[0].links[0].name;
  EXPECT_NE(rigidName, nestedLinkName);

  ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
  ASSERT_TRUE(exportedPrefab.contactFilter->actorContactSymmetric.has_value());
  auto containsActor = [](prefab::ActorContactEntry const& entry, DynamicString const& actorName) {
    for (auto const& name : entry.actors) {
      if (name == actorName) {
        return true;
      }
    }
    return false;
  };

  bool foundFilter = false;
  for (auto const& entry : *exportedPrefab.contactFilter->actorContactSymmetric) {
    if (containsActor(entry, rigidName) && containsActor(entry, nestedLinkName)) {
      EXPECT_FALSE(entry.enable);
      foundFilter = true;
    }
  }
  EXPECT_TRUE(foundFilter);

  ASSERT_TRUE(exportedPrefab.contactPairParamsOverrides.has_value());
  ASSERT_EQ(1, isize(*exportedPrefab.contactPairParamsOverrides));
  auto const& paramsOverrideEntry = (*exportedPrefab.contactPairParamsOverrides)[0];
  ASSERT_EQ(2, isize(paramsOverrideEntry.actors));
  EXPECT_TRUE(
      (paramsOverrideEntry.actors[0] == rigidName &&
       paramsOverrideEntry.actors[1] == nestedLinkName) ||
      (paramsOverrideEntry.actors[0] == nestedLinkName &&
       paramsOverrideEntry.actors[1] == rigidName));
  EXPECT_EQ(std::optional<real>{7_r}, paramsOverrideEntry.paramsOverride.penaltyCoefficient);

  auto reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  auto* newScene = context->CreateScene("roundtrip_collision");
  MOCHI_DEFER(context->DestroyScene(newScene));
  prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});

  auto findActor = [&](DynamicString const& name) -> Actor const* {
    Actor const* actor = nullptr;
    newScene->ForEachActor([&](Actor const* candidate) {
      if (name == candidate->GetName()) {
        actor = candidate;
      }
    });
    return actor;
  };
  Actor const* rigidActor = findActor(rigidName);
  Actor const* linkActor = findActor(nestedLinkName);
  ASSERT_NE(nullptr, rigidActor);
  ASSERT_NE(nullptr, linkActor);

  auto const* sceneImpl = static_cast<SceneImpl const*>(newScene);
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(
      rigidActor->GetHandle(), linkActor->GetHandle(), ExpectOK{}));
  EXPECT_EQ(
      std::optional<real>{7_r},
      newScene
          ->GetContactPairParamsOverride(
              rigidActor->GetHandle(), linkActor->GetHandle(), ExpectOK{})
          .penaltyCoefficient);
}

// The existing ExportContactFilter tests all exercise the symmetric emit path. These cover the
// asymmetric path: disabling contact in one direction only must be emitted under
// actorContactAsymmetric / layerContactAsymmetric (not symmetric), ordered [colliding, collider],
// and must round-trip as a one-directional disable.
TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportContactFilter_AsymmetricActorRoundTrips) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("contact_filter_asymmetric_actor_export_test");
  MOCHI_DEFER(context->DestroyScene(scene));

  prefab::ScenePrefab scenePrefab;
  scenePrefab.actors.articulated.push_back(MakeSingleLinkRobot("Robot"));
  prefab::LoadShapes(scenePrefab, GetAssetsDir(), context, ExpectOK{});
  auto const robotResult = prefab::AddToScene(scenePrefab, scene, {}, ExpectOK{});
  auto const robots = robotResult.Filter(ActorType::Articulated);
  ASSERT_EQ(1, isize(robots));
  auto* robot = robots[0];
  ASSERT_EQ(1, isize(robot->GetNestedLinkActors(ExpectOK{})));

  // Disable contact A->B only (A colliding against B's collider); B->A stays enabled.
  auto* actorA = CreateRigidCubeActor(context, scene, "ActorA");
  auto* actorB = CreateRigidCubeActor(context, scene, "ActorB");
  scene->EnableActorContactAsymmetric(
      actorA->GetHandle(),
      actorB->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});
  scene->EnableActorContactAsymmetric(
      robot->GetHandle(),
      actorB->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::No,
      ExpectOK{});

  auto tempDir = CreateTempDirectory("export_contact_filter_asymmetric_actor", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_asymmetric_actor", tempDir.Path());

  std::string exportedJson;
  ReadFile(prefabFile, exportedJson, ExpectOK{});
  EXPECT_NE(std::string::npos, exportedJson.find("\"includeNestedActors\": false"));

  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
  auto const& filter = *exportedPrefab.contactFilter;

  // The disabled pairs are emitted as asymmetric entries ordered [colliding, collider].
  ASSERT_TRUE(filter.actorContactAsymmetric.has_value());
  bool foundAsymmetric = false;
  bool foundArticulatedParent = false;
  for (auto const& entry : *filter.actorContactAsymmetric) {
    ASSERT_EQ(2, isize(entry.actors));
    if (entry.actors[0] == "ActorA" && entry.actors[1] == "ActorB") {
      EXPECT_FALSE(entry.enable);
      EXPECT_TRUE(entry.includeNestedActors);
      foundAsymmetric = true;
    }
    if (entry.actors[0] == "Robot" && entry.actors[1] == "ActorB") {
      EXPECT_FALSE(entry.enable);
      EXPECT_FALSE(entry.includeNestedActors);
      foundArticulatedParent = true;
    }
    // The reverse orderings must not be emitted.
    EXPECT_FALSE(entry.actors[0] == "ActorB" && entry.actors[1] == "ActorA");
    EXPECT_FALSE(entry.actors[0] == "ActorB" && entry.actors[1] == "Robot");
  }
  EXPECT_TRUE(foundAsymmetric) << "A->B disable should land under actorContactAsymmetric";
  EXPECT_TRUE(foundArticulatedParent)
      << "Robot->B disable should land under actorContactAsymmetric";

  // ...and must NOT be emitted as a symmetric pair.
  if (filter.actorContactSymmetric.has_value()) {
    for (auto const& entry : *filter.actorContactSymmetric) {
      ASSERT_EQ(2, isize(entry.actors));
      bool const mentionsPair = (entry.actors[0] == "ActorA" && entry.actors[1] == "ActorB") ||
          (entry.actors[0] == "ActorB" && entry.actors[1] == "ActorA") ||
          (entry.actors[0] == "Robot" && entry.actors[1] == "ActorB") ||
          (entry.actors[0] == "ActorB" && entry.actors[1] == "Robot");
      EXPECT_FALSE(mentionsPair) << "Asymmetric pair must not be exported as symmetric";
    }
  }

  // Round-trip: each forward pair stays disabled while reverse and nested pairs stay enabled.
  auto reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  auto* newScene = context->CreateScene("roundtrip");
  MOCHI_DEFER(context->DestroyScene(newScene));
  prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});

  auto findActor = [&](DynamicString const& name) -> Actor const* {
    Actor const* actor = nullptr;
    newScene->ForEachActor([&](Actor const* candidate) {
      if (name == candidate->GetName()) {
        actor = candidate;
      }
    });
    return actor;
  };
  Actor const* reA = findActor("ActorA");
  Actor const* reB = findActor("ActorB");
  Actor const* reRobot = findActor("Robot");
  Actor const* reRobotLink = findActor("Robot/boneA");
  ASSERT_NE(nullptr, reA);
  ASSERT_NE(nullptr, reB);
  ASSERT_NE(nullptr, reRobot);
  ASSERT_NE(nullptr, reRobotLink);
  auto const* sceneImpl = static_cast<SceneImpl const*>(newScene);
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(reA->GetHandle(), reB->GetHandle(), ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(reB->GetHandle(), reA->GetHandle(), ExpectOK{}));
  EXPECT_FALSE(
      sceneImpl->IsActorContactEnabled(reRobot->GetHandle(), reB->GetHandle(), ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(reB->GetHandle(), reRobot->GetHandle(), ExpectOK{}));
  EXPECT_TRUE(
      sceneImpl->IsActorContactEnabled(reRobotLink->GetHandle(), reB->GetHandle(), ExpectOK{}));
  EXPECT_TRUE(
      sceneImpl->IsActorContactEnabled(reB->GetHandle(), reRobotLink->GetHandle(), ExpectOK{}));
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ExportContactFilter_AsymmetricLayerRoundTrips) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("contact_filter_asymmetric_layer_export_test");
  MOCHI_DEFER(context->DestroyScene(scene));

  // Two rigid actors in distinct layers so the layer names exist in the exported prefab.
  auto makeLayeredCube = [&](char const* name, char const* layer, Real3 const& pos) {
    RigidActorParams params;
    params.name = name;
    params.layer = layer;
    params.shape = context->LoadShapeFromFile(
        GetAssetPath("cube/cube_minimal.mochi.json"),
        Real3{0.1_r, 0.1_r, 0.1_r},
        TransformRT{Quaternion::Identity(), pos},
        ExpectOK{});
    params.colliderType = ColliderType::Box;
    params.worldFromLocal = TransformRT{Quaternion::Identity(), pos};
    return scene->CreateRigidActor(params, ExpectOK{});
  };
  makeLayeredCube("CubeX", "LayerX", Real3{0_r, 0_r, 0_r});
  makeLayeredCube("CubeY", "LayerY", Real3{1_r, 0_r, 0_r});

  // Disable LayerX->LayerY only; LayerY->LayerX stays enabled.
  scene->EnableLayerContactAsymmetric("LayerX", "LayerY", false, ExpectOK{});

  auto tempDir = CreateTempDirectory("export_contact_filter_asymmetric_layer", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_asymmetric_layer", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
  auto const& filter = *exportedPrefab.contactFilter;

  // The disabled pair is emitted as a single asymmetric layer entry, ordered [X, Y], enable=false.
  ASSERT_TRUE(filter.layerContactAsymmetric.has_value());
  bool foundAsymmetric = false;
  for (auto const& entry : *filter.layerContactAsymmetric) {
    ASSERT_EQ(2, isize(entry.layers));
    if (entry.layers[0] == "LayerX" && entry.layers[1] == "LayerY") {
      EXPECT_FALSE(entry.enable);
      foundAsymmetric = true;
    }
    EXPECT_FALSE(entry.layers[0] == "LayerY" && entry.layers[1] == "LayerX");
  }
  EXPECT_TRUE(foundAsymmetric) << "LayerX->LayerY disable should land under layerContactAsymmetric";

  // ...and must NOT be emitted as a symmetric pair.
  if (filter.layerContactSymmetric.has_value()) {
    for (auto const& entry : *filter.layerContactSymmetric) {
      ASSERT_EQ(2, isize(entry.layers));
      bool const mentionsPair = (entry.layers[0] == "LayerX" && entry.layers[1] == "LayerY") ||
          (entry.layers[0] == "LayerY" && entry.layers[1] == "LayerX");
      EXPECT_FALSE(mentionsPair) << "Asymmetric layer pair must not be exported as symmetric";
    }
  }

  // Round-trip: reload and re-instantiate; LayerX->LayerY stays disabled, LayerY->LayerX enabled.
  auto reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  auto* newScene = context->CreateScene("roundtrip_layer");
  MOCHI_DEFER(context->DestroyScene(newScene));
  prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});

  EXPECT_FALSE(newScene->IsLayerContactEnabled("LayerX", "LayerY"));
  EXPECT_TRUE(newScene->IsLayerContactEnabled("LayerY", "LayerX"));
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ContactFiltersAreDeterministic) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto tempDirA = CreateTempDirectory("contact_filter_order_a", ExpectOK{});
  auto tempDirB = CreateTempDirectory("contact_filter_order_b", ExpectOK{});
  auto const shape = context->LoadShapeFromFile(
      GetAssetPath("cube/cube_minimal.mochi.json"),
      Real3{0.1_r, 0.1_r, 0.1_r},
      TransformRT{},
      ExpectOK{});

  constexpr int kNumPairs = 24;
  using NamePair = std::pair<std::string, std::string>;
  DynamicArray<NamePair> expectedActorAsymmetric;
  DynamicArray<NamePair> expectedActorSymmetric;
  DynamicArray<NamePair> expectedLayerAsymmetric;
  DynamicArray<NamePair> expectedLayerSymmetric;
  for (int i = 0; i < kNumPairs; ++i) {
    std::string const actorName = "Actor" + std::to_string(i);
    std::string const layerName = "Layer" + std::to_string(i);
    expectedActorAsymmetric.push_back({actorName, "AsymmetricAnchor"});
    expectedActorSymmetric.push_back({actorName, "SymmetricAnchor"});
    expectedLayerAsymmetric.push_back({layerName, "AsymmetricLayer"});
    expectedLayerSymmetric.push_back({layerName, "SymmetricLayer"});
  }
  std::ranges::sort(expectedActorAsymmetric);
  std::ranges::sort(expectedActorSymmetric);
  std::ranges::sort(expectedLayerAsymmetric);
  std::ranges::sort(expectedLayerSymmetric);

  auto actorPairs = [](DynamicArray<prefab::ActorContactEntry> const& entries) {
    DynamicArray<NamePair> pairs;
    pairs.reserve(entries.size());
    for (auto const& entry : entries) {
      pairs.push_back({std::string(entry.actors[0]), std::string(entry.actors[1])});
    }
    return pairs;
  };
  auto layerPairs = [](DynamicArray<prefab::LayerContactEntry> const& entries) {
    DynamicArray<NamePair> pairs;
    pairs.reserve(entries.size());
    for (auto const& entry : entries) {
      pairs.push_back({std::string(entry.layers[0]), std::string(entry.layers[1])});
    }
    return pairs;
  };

  auto exportWithOrder =
      [&](std::filesystem::path const& outputDir, bool reverse, std::string& json) {
        auto* scene = context->CreateScene("contact_filter_determinism");
        MOCHI_DEFER(context->DestroyScene(scene));

        auto makeActor = [&](char const* name, char const* layer) {
          RigidActorParams params;
          params.name = name;
          params.layer = layer;
          params.shape = shape;
          params.colliderType = ColliderType::Box;
          return scene->CreateRigidActor(params, ExpectOK{});
        };
        Actor* const symmetricAnchor = makeActor("SymmetricAnchor", "SymmetricLayer");
        Actor* const asymmetricAnchor = makeActor("AsymmetricAnchor", "AsymmetricLayer");

        DynamicArray<Actor*> actors;
        DynamicArray<std::string> layerNames;
        for (int i = 0; i < kNumPairs; ++i) {
          std::string const actorName = "Actor" + std::to_string(i);
          layerNames.push_back("Layer" + std::to_string(i));
          actors.push_back(makeActor(actorName.c_str(), layerNames.back().c_str()));
        }

        for (int n = 0; n < kNumPairs; ++n) {
          int const i = reverse ? kNumPairs - 1 - n : n;
          scene->EnableActorContactSymmetric(
              actors[i]->GetHandle(),
              symmetricAnchor->GetHandle(),
              false,
              IncludeNestedActors::No,
              ExpectOK{});
          scene->EnableActorContactAsymmetric(
              actors[i]->GetHandle(),
              asymmetricAnchor->GetHandle(),
              false,
              IncludeNestedActors::No,
              ExpectOK{});
          scene->EnableLayerContactSymmetric(layerNames[i], "SymmetricLayer", false, ExpectOK{});
          scene->EnableLayerContactAsymmetric(layerNames[i], "AsymmetricLayer", false, ExpectOK{});
        }

        auto const prefabFile = ExportScene(scene, "contact_filter", outputDir);
        ReadFile(prefabFile, json, ExpectOK{});
        auto const exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
        ASSERT_TRUE(exported.contactFilter.has_value());
        auto const& filter = *exported.contactFilter;
        ASSERT_TRUE(filter.actorContactAsymmetric.has_value());
        ASSERT_TRUE(filter.actorContactSymmetric.has_value());
        ASSERT_TRUE(filter.layerContactAsymmetric.has_value());
        ASSERT_TRUE(filter.layerContactSymmetric.has_value());
        EXPECT_EQ(expectedActorAsymmetric, actorPairs(*filter.actorContactAsymmetric));
        EXPECT_EQ(expectedActorSymmetric, actorPairs(*filter.actorContactSymmetric));
        EXPECT_EQ(expectedLayerAsymmetric, layerPairs(*filter.layerContactAsymmetric));
        EXPECT_EQ(expectedLayerSymmetric, layerPairs(*filter.layerContactSymmetric));
      };

  std::string jsonA;
  std::string jsonB;
  exportWithOrder(tempDirA.Path(), false, jsonA);
  exportWithOrder(tempDirB.Path(), true, jsonB);
  EXPECT_EQ(jsonA, jsonB);
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ContactPairOverridesAreDeterministic) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto tempDirA = CreateTempDirectory("contact_pair_override_order_a", ExpectOK{});
  auto tempDirB = CreateTempDirectory("contact_pair_override_order_b", ExpectOK{});

  constexpr int kNumPairs = 24;
  DynamicArray<std::pair<std::string, real>> expectedEntries;
  for (int i = 0; i < kNumPairs; ++i) {
    expectedEntries.push_back({"Actor" + std::to_string(i), static_cast<real>(i) * 0.01_r});
  }
  std::ranges::sort(expectedEntries);

  auto exportWithOrder = [&](std::filesystem::path const& outputDir,
                             bool reverse,
                             std::string& json) {
    auto* scene = context->CreateScene("pair_override_determinism");
    MOCHI_DEFER(context->DestroyScene(scene));
    Actor* const anchor = CreateRigidCubeActor(context, scene, "Anchor");
    DynamicArray<Actor*> actors;
    for (int i = 0; i < kNumPairs; ++i) {
      actors.push_back(CreateRigidCubeActor(context, scene, ("Actor" + std::to_string(i)).c_str()));
    }

    for (int n = 0; n < kNumPairs; ++n) {
      int const i = reverse ? kNumPairs - 1 - n : n;
      ContactPairParamsOverride params;
      params.coulombFrictionCoefficient = static_cast<real>(i) * 0.01_r;
      scene->SetContactPairParamsOverride(
          actors[i]->GetHandle(), anchor->GetHandle(), params, ExpectOK{});
    }

    auto const prefabFile = ExportScene(scene, "pair_overrides", outputDir);
    ReadFile(prefabFile, json, ExpectOK{});
    auto const exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
    ASSERT_TRUE(exported.contactPairParamsOverrides.has_value());
    ASSERT_EQ(kNumPairs, isize(*exported.contactPairParamsOverrides));
    for (int i = 0; i < kNumPairs; ++i) {
      auto const& entry = (*exported.contactPairParamsOverrides)[i];
      ASSERT_EQ(2, isize(entry.actors));
      EXPECT_STREQ(expectedEntries[i].first.c_str(), entry.actors[0].c_str());
      EXPECT_STREQ("Anchor", entry.actors[1].c_str());
      EXPECT_EQ(
          std::optional<real>{expectedEntries[i].second},
          entry.paramsOverride.coulombFrictionCoefficient);
    }
  };

  std::string jsonA;
  std::string jsonB;
  exportWithOrder(tempDirA.Path(), false, jsonA);
  exportWithOrder(tempDirB.Path(), true, jsonB);
  EXPECT_EQ(jsonA, jsonB);
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, PrefabExport, ContactPairOverridesExcludeAndRoundTrip) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("pair_override_exclusion");
  MOCHI_DEFER(context->DestroyScene(scene));
  Actor* const actorA = CreateRigidCubeActor(context, scene, "ActorA");
  Actor* const actorB = CreateRigidCubeActor(context, scene, "ActorB");
  Actor* const actorC = CreateRigidCubeActor(context, scene, "ActorC");

  auto setOverride = [&](Actor* first, Actor* second, real value) {
    ContactPairParamsOverride params;
    params.penaltyCoefficient = value;
    scene->SetContactPairParamsOverride(
        first->GetHandle(), second->GetHandle(), params, ExpectOK{});
  };
  setOverride(actorA, actorB, 1_r);
  setOverride(actorA, actorC, 2_r);
  setOverride(actorB, actorC, 3_r);
  // Contact filter entries naming the excluded B must be dropped too, or AddToScene fails below.
  scene->EnableActorContactSymmetric(
      actorA->GetHandle(), actorB->GetHandle(), false, IncludeNestedActors::No, ExpectOK{});
  scene->EnableActorContactAsymmetric(
      actorB->GetHandle(), actorC->GetHandle(), false, IncludeNestedActors::No, ExpectOK{});

  auto tempDir = CreateTempDirectory("contact_pair_override_exclusion", ExpectOK{});
  prefab::ExportParams exportParams;
  exportParams.excludeActors.push_back(actorB->GetHandle());
  prefab::ExportScene(scene, "pair_overrides", tempDir.Path().string(), exportParams, ExpectOK{});
  auto const prefabFile = tempDir.Path() / "pair_overrides" / "pair_overrides.mochi_scene";
  auto exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
  ASSERT_TRUE(exported.contactPairParamsOverrides.has_value());
  ASSERT_EQ(1, isize(*exported.contactPairParamsOverrides));
  auto const& entry = (*exported.contactPairParamsOverrides)[0];
  ASSERT_EQ(2, isize(entry.actors));
  EXPECT_STREQ("ActorA", entry.actors[0].c_str());
  EXPECT_STREQ("ActorC", entry.actors[1].c_str());
  EXPECT_EQ(std::optional<real>{2_r}, entry.paramsOverride.penaltyCoefficient);

  auto loaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  auto* roundTripScene = context->CreateScene("roundtrip");
  MOCHI_DEFER(context->DestroyScene(roundTripScene));
  prefab::AddToScene(loaded, roundTripScene, {}, ExpectOK{});
  ActorHandle roundTripA;
  ActorHandle roundTripC;
  roundTripScene->ForEachActor([&](Actor const* actor) {
    if (std::string_view(actor->GetName()) == "ActorA") {
      roundTripA = actor->GetHandle();
    } else if (std::string_view(actor->GetName()) == "ActorC") {
      roundTripC = actor->GetHandle();
    }
  });
  ASSERT_TRUE(roundTripA.IsValid());
  ASSERT_TRUE(roundTripC.IsValid());
  EXPECT_EQ(
      std::optional<real>{2_r},
      roundTripScene->GetContactPairParamsOverride(roundTripA, roundTripC, ExpectOK{})
          .penaltyCoefficient);
}

// A standalone soft actor, an articulated chain covering every DoF kind (Free, Revolute, Prismatic,
// Spherical), a soft-skinned actor, and a rod pinned at one end, all built from procedural shapes.
struct CurrentPoseExportActors {
  Actor* soft = nullptr;
  Actor* articulated = nullptr;
  Actor* skinned = nullptr;
  Actor* rod = nullptr;
  Actor* shell = nullptr;
};

static CurrentPoseExportActors CreateCurrentPoseExportActors(Context* context, Scene* scene) {
  CurrentPoseExportActors actors;

  SoftActorParams softParams;
  softParams.name = "Soft";
  softParams.shape = CreateUnitCubeTetMeshShape(context);
  softParams.worldFromLocal = TransformRT(
      Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), 0.7_r), Real3{1_r, 2_r, 3_r});
  actors.soft = scene->CreateSoftActor(softParams, ExpectOK{});

  ArticulatedActorParams articulatedParams;
  articulatedParams.name = "Chain";
  articulatedParams.worldFromRoot = TransformRT(
      Quaternion::FromAxisAngle(Normalize(Real3{-1_r, 0.5_r, 2_r}), 0.4_r), Real3{-2_r, 1_r, 0_r});
  ShapeHandle const linkShape = CreateUnitCubeTetMeshShape(context);
  ArticulatedJointType const jointTypes[] = {
      ArticulatedJointType::Free,
      ArticulatedJointType::Revolute,
      ArticulatedJointType::Prismatic,
      ArticulatedJointType::Spherical};
  for (int i = 0; i < isize(jointTypes); ++i) {
    articulatedParams.joints.push_back({.type = jointTypes[i], .axis = Real3{0_r, 0_r, 1_r}});
    articulatedParams.links.push_back(
        {.parentLink = i - 1, .shape = linkShape, .colliderType = ColliderType::None});
  }
  actors.articulated = scene->CreateArticulatedActor(articulatedParams, ExpectOK{});

  SoftSkinnedActorParams skinnedParams;
  skinnedParams.skeletonParams.name = "Skeleton";
  skinnedParams.skeletonParams.worldFromRoot =
      TransformRT(Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, 1.1_r), Real3{3_r, 0_r, -1_r});
  skinnedParams.skeletonParams.joints = {{.type = ArticulatedJointType::Free}};
  skinnedParams.skeletonParams.links = {
      {.name = "bone", .parentLink = -1, .shape = linkShape, .colliderType = ColliderType::None}};
  auto& nestedSoft = skinnedParams.softParams.push_back();
  nestedSoft.name = "soft";
  nestedSoft.shape = CreateUnitCubeTetSoftShape(context);
  nestedSoft.hasGravity = false;
  actors.skinned = scene->CreateSoftSkinnedActor(skinnedParams, ExpectOK{});

  DynamicArray<Real3> const rodNodes = {
      {0_r, 0_r, 0_r}, {0.1_r, 0_r, 0_r}, {0.2_r, 0_r, 0_r}, {0.3_r, 0_r, 0_r}};
  RodActorParams rodParams;
  rodParams.name = "Rod";
  rodParams.worldFromLocal = TransformRT(
      Quaternion::FromAxisAngle(Normalize(Real3{0_r, 1_r, 1_r}), 0.5_r), Real3{0_r, 3_r, 2_r});
  rodParams.shape = context->CreateModelShape(
      experimental::GenerateTubularRodModelData(
          rodNodes,
          DynamicArray<Real3>(3, Real3{0_r, 0_r, 1_r}),
          /*radius=*/0.01_r,
          /*numCrossSectionSegments=*/4,
          /*isClosedLoop=*/false,
          ExpectOK{}),
      ExpectOK{});
  rodParams.colliderType = ColliderType::None;
  actors.rod = scene->CreateRodActor(rodParams, ExpectOK{});
  DeformableNodePositionConstraintParams pin;
  pin.actor = actors.rod->GetHandle();
  pin.nodeIndex = 0;
  pin.position = rodParams.worldFromLocal.TransformPoint(rodNodes[0]);
  scene->CreateDeformableNodePositionConstraint(pin, ExpectOK{});

  auto [shellCoords, shellTris] = CreateMinimalTriMeshUnitCube();
  ShellActorParams shellParams;
  shellParams.name = "Shell";
  shellParams.worldFromLocal = TransformRT(
      Quaternion::FromAxisAngle(Normalize(Real3{1_r, 0_r, 1_r}), 0.6_r), Real3{-3_r, 2_r, 1_r});
  shellParams.shape = context->CreateTriMeshShape(
      Flatten(MakeSpan(shellCoords)), Flatten(MakeSpan(shellTris)), ExpectOK{});
  shellParams.colliderType = ColliderType::None;
  actors.shell = scene->CreateShellActor(shellParams, ExpectOK{});
  pin.actor = actors.shell->GetHandle();
  pin.position = shellParams.worldFromLocal.TransformPoint(shellCoords[0]);
  scene->CreateDeformableNodePositionConstraint(pin, ExpectOK{});
  return actors;
}

[[nodiscard]] static DynamicArray<real> GetRodNodeDisplacements(Actor const* rod) {
  return test::GetRodPose(*rod).displacements;
}

[[nodiscard]] static DynamicArray<real> GetRodFrameAxes(Actor const* rod) {
  return test::GetRodPose(*rod).elementFrameAxes;
}

// Elastic (pre-skinning) displacements of a soft actor. For standalone soft actors, this matches
// Actor::GetDisplacements.
[[nodiscard]] static Span<real const> GetElasticDisplacements(Scene* scene, ActorHandle handle) {
  return MakeConstSpan(GetRegistry(scene)
                           .get<CDisplacementSlice<real, TimeStep::Current> const>(
                               GetEntity(GetRegistry(scene), handle, ExpectOK{}))
                           .value);
}

[[nodiscard]] static DynamicArray<real> GetPose(Actor const* actor) {
  DynamicArray<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, ExpectOK{});
  return pose;
}

[[nodiscard]] static DynamicArray<real> MakeDisplacements(int size, real amplitude) {
  DynamicArray<real> displacements(size);
  for (int i = 0; i < size; ++i) {
    displacements[i] = amplitude * StaticCast<real>((i % 5) - 2);
  }
  return displacements;
}

static void SetExportActorPoses(Scene* scene, CurrentPoseExportActors const& actors) {
  actors.soft->SetDisplacements(
      MakeDisplacements(isize(actors.soft->GetDisplacements(ExpectOK{})), 0.01_r), ExpectOK{});
  actors.articulated->SetArticulatedPoseFromJoints(
      DynamicArray<real>{
          0.1_r, -0.2_r, 0.3_r, 0.2_r, -0.1_r, 0.3_r, 0.4_r, 0.05_r, -0.3_r, 0.2_r, 0.1_r},
      ExpectOK{});
  actors.skinned->SetArticulatedPoseFromJoints(
      DynamicArray<real>{0.1_r, -0.2_r, 0.3_r, 0.2_r, -0.1_r, 0.3_r}, ExpectOK{});
  ActorHandle const nestedSoft = actors.skinned->GetNestedSoftActors(ExpectOK{})[0];
  scene->GetActor(nestedSoft)
      ->SetDisplacements(
          MakeDisplacements(isize(GetElasticDisplacements(scene, nestedSoft)), 0.02_r), ExpectOK{});

  // A rigid rotation of the rod about its local origin, which keeps its frame axes valid.
  TransformRT const rotation(Quaternion::FromAxisAngle(Normalize(Real3{1_r, 1_r, 0_r}), 0.3_r));
  DynamicArray<real> rodDisplacements;
  for (Real3 const& x : Unflatten<Real3 const>(actors.rod->GetMesh().coordinates)) {
    Real3 const d = rotation.TransformPoint(x) - x;
    for (real const value : d) {
      rodDisplacements.push_back(value);
    }
  }
  DynamicArray<real> rodAxes = GetRodFrameAxes(actors.rod);
  for (Real3& axis : Unflatten<Real3>(rodAxes)) {
    axis = rotation.TransformDirection(axis);
  }
  actors.rod->SetRodPose(rodDisplacements, rodAxes, ExpectOK{});

  actors.shell->SetDisplacements(
      MakeDisplacements(isize(actors.shell->GetDisplacements(ExpectOK{})), 0.03_r), ExpectOK{});
}

[[nodiscard]] static prefab::ScenePrefab ExportAndLoad(
    Scene* scene,
    std::filesystem::path const& outputDir,
    prefab::ExportParams const& params) {
  auto const prefabFile = ExportScene(scene, "current_pose", outputDir, params);
  return prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
}

static void ExpectNoCurrentPoseFields(prefab::ScenePrefab const& exported) {
  ASSERT_EQ(1, isize(exported.actors.soft));
  ASSERT_EQ(1, isize(exported.actors.articulated));
  ASSERT_EQ(1, isize(exported.actors.softSkinned));
  EXPECT_FALSE(exported.actors.soft[0].nodeDisplacements.has_value());
  EXPECT_FALSE(exported.actors.articulated[0].jointPose.has_value());
  auto const& skinned = exported.actors.softSkinned[0];
  EXPECT_FALSE(skinned.skeletonParams.jointPose.has_value());
  ASSERT_EQ(1, isize(skinned.softParams));
  EXPECT_FALSE(skinned.softParams[0].nodeDisplacements.has_value());
  ASSERT_EQ(1, isize(exported.actors.rod));
  EXPECT_FALSE(exported.actors.rod[0].pose.has_value());
  ASSERT_EQ(1, isize(exported.actors.shell));
  EXPECT_FALSE(exported.actors.shell[0].nodeDisplacements.has_value());
}

class PrefabExportCurrentPoseTest : public MochiSceneTestBase {
 protected:
  void SetUp() override {
    MochiSceneTestBase::SetUp();
    actors = CreateCurrentPoseExportActors(_mochiContext, _scene);
  }

  CurrentPoseExportActors actors;
};

// Freshly created actors, including Free and Spherical joints whose rest pose converts through
// quaternions, are exactly at rest and must not export current pose fields.
TEST_IF_F(MOCHI_USE_HDF5, PrefabExportCurrentPoseTest, ExportScene_FreshActorsExportNoCurrentPose) {
  auto tempDir = CreateTempDirectory("export_fresh_current_pose", ExpectOK{});
  ExpectNoCurrentPoseFields(ExportAndLoad(_scene, tempDir.Path(), {.exportCurrentPose = true}));
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportCurrentPoseTest, ExportScene_DefaultExportsNoCurrentPose) {
  SetExportActorPoses(_scene, actors);
  auto tempDir = CreateTempDirectory("export_default_current_pose", ExpectOK{});
  ExpectNoCurrentPoseFields(ExportAndLoad(_scene, tempDir.Path(), {}));
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportCurrentPoseTest, ExportScene_ExportCurrentPoseFalse) {
  SetExportActorPoses(_scene, actors);
  auto tempDir = CreateTempDirectory("export_current_pose_false", ExpectOK{});
  ExpectNoCurrentPoseFields(ExportAndLoad(_scene, tempDir.Path(), {.exportCurrentPose = false}));
}

enum class PoseSource { SetDirectly, SteppedUnderGravity };

class PrefabExportCurrentPoseRoundTrip : public PrefabExportCurrentPoseTest,
                                         public ::testing::WithParamInterface<PoseSource> {};

// Current-pose exports added back to a new scene restore the same deformation, joint pose,
// and root transforms.
TEST_IF_P(MOCHI_USE_HDF5, PrefabExportCurrentPoseRoundTrip, RestoresState) {
  if (GetParam() == PoseSource::SetDirectly) {
    SetExportActorPoses(_scene, actors);
  } else {
    for (int i = 0; i < 5; ++i) {
      _scene->Step(0.01);
    }
  }
  ActorHandle const nestedSoft = actors.skinned->GetNestedSoftActors(ExpectOK{})[0];

  auto tempDir = CreateTempDirectory("export_displacement_round_trip", ExpectOK{});
  auto const prefabFile =
      ExportScene(_scene, "displacements", tempDir.Path(), {.exportCurrentPose = true});
  auto const exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
  ASSERT_EQ(1, isize(exported.actors.soft));
  EXPECT_TRUE(exported.actors.soft[0].nodeDisplacements.has_value());
  ASSERT_EQ(1, isize(exported.actors.articulated));
  EXPECT_TRUE(exported.actors.articulated[0].jointPose.has_value());
  ASSERT_EQ(1, isize(exported.actors.softSkinned));
  auto const& exportedSkinned = exported.actors.softSkinned[0];
  EXPECT_TRUE(exportedSkinned.skeletonParams.jointPose.has_value());
  // Under gravity the nested soft only follows its bone, so its elastic deformation may be zero.
  if (GetParam() == PoseSource::SetDirectly) {
    EXPECT_TRUE(exportedSkinned.softParams[0].nodeDisplacements.has_value());
  }
  ASSERT_EQ(1, isize(exported.actors.rod));
  EXPECT_TRUE(exported.actors.rod[0].pose.has_value());
  ASSERT_EQ(1, isize(exported.actors.shell));
  EXPECT_TRUE(exported.actors.shell[0].nodeDisplacements.has_value());

  auto* reloaded = _mochiContext->CreateScene("reloaded");
  MOCHI_DEFER(_mochiContext->DestroyScene(reloaded));
  auto const result =
      prefab::AddToScene(prefabFile.string(), tempDir.Path().string(), reloaded, ExpectOK{});
  auto const softs = result.Filter(ActorType::Soft);
  auto const articulated = result.Filter(ActorType::Articulated);
  ASSERT_EQ(1, isize(softs));
  ASSERT_EQ(2, isize(articulated));
  auto findArticulated = [&](char const* name) -> Actor const* {
    auto const* it = std::ranges::find_if(
        articulated, [&](Actor const* a) { return std::string_view(a->GetName()) == name; });
    return it == articulated.end() ? nullptr : *it;
  };
  Actor const* reloadedChain = findArticulated("Chain");
  Actor const* reloadedSkinned = findArticulated("Skeleton");
  ASSERT_NE(nullptr, reloadedChain);
  ASSERT_NE(nullptr, reloadedSkinned);

  real constexpr kTol = 1e-5_r;
  EXPECT_TRUE(NearEqualSpan(
      actors.soft->GetDisplacements(ExpectOK{}), softs[0]->GetDisplacements(ExpectOK{}), kTol));
  EXPECT_NEAR_TOL(actors.soft->GetRootTransform(), softs[0]->GetRootTransform(), kTol);
  EXPECT_TRUE(NearEqualSpan(GetPose(actors.articulated), GetPose(reloadedChain), kTol));
  EXPECT_NEAR_TOL(actors.articulated->GetRootTransform(), reloadedChain->GetRootTransform(), kTol);
  EXPECT_TRUE(NearEqualSpan(GetPose(actors.skinned), GetPose(reloadedSkinned), kTol));
  EXPECT_NEAR_TOL(actors.skinned->GetRootTransform(), reloadedSkinned->GetRootTransform(), kTol);
  EXPECT_TRUE(NearEqualSpan(
      GetElasticDisplacements(_scene, nestedSoft),
      GetElasticDisplacements(reloaded, reloadedSkinned->GetNestedSoftActors(ExpectOK{})[0]),
      kTol));
  auto const rods = result.Filter(ActorType::Rod);
  ASSERT_EQ(1, isize(rods));
  EXPECT_TRUE(
      NearEqualSpan(GetRodNodeDisplacements(actors.rod), GetRodNodeDisplacements(rods[0]), kTol));
  EXPECT_TRUE(NearEqualSpan(GetRodFrameAxes(actors.rod), GetRodFrameAxes(rods[0]), kTol));
  EXPECT_NEAR_TOL(actors.rod->GetRootTransform(), rods[0]->GetRootTransform(), kTol);
  auto const shells = result.Filter(ActorType::Shell);
  ASSERT_EQ(1, isize(shells));
  EXPECT_TRUE(NearEqualSpan(
      actors.shell->GetDisplacements(ExpectOK{}), shells[0]->GetDisplacements(ExpectOK{}), kTol));
  EXPECT_NEAR_TOL(actors.shell->GetRootTransform(), shells[0]->GetRootTransform(), kTol);
}

INSTANTIATE_TEST_SUITE_P(
    PrefabExport,
    PrefabExportCurrentPoseRoundTrip,
    ::testing::Values(PoseSource::SetDirectly, PoseSource::SteppedUnderGravity));

// ExportActor honors ExportParams::exportCurrentPose and serializes the current pose.
TEST_IF_F(MOCHI_USE_HDF5, PrefabExportCurrentPoseTest, ExportActor_CurrentPose) {
  DynamicArray<real> const restRodAxes = GetRodFrameAxes(actors.rod);
  SetExportActorPoses(_scene, actors);
  auto tempDir = CreateTempDirectory("export_actor_current_pose", ExpectOK{});

  auto exportActor = [&](Actor const* actor, char const* name, prefab::ExportParams const& params) {
    prefab::ExportActor(actor, name, tempDir.Path().string(), params, ExpectOK{});
    return prefab::ShallowLoadFromFile(
        (tempDir.Path() / name / (std::string(name) + ".mochi_scene")).string(), ExpectOK{});
  };
  auto expectExportedRodPose = [&](char const* name) {
    auto const rod = exportActor(actors.rod, name, {.exportCurrentPose = true});
    ASSERT_EQ(1, isize(rod.actors.rod));
    ASSERT_TRUE(rod.actors.rod[0].pose.has_value());
    EXPECT_SPAN_EQ(GetRodNodeDisplacements(actors.rod), rod.actors.rod[0].pose->nodeDisplacements);
    EXPECT_SPAN_EQ(GetRodFrameAxes(actors.rod), rod.actors.rod[0].pose->elementFrameAxes);
  };

  auto const soft = exportActor(actors.soft, "soft", {.exportCurrentPose = true});
  auto const chain = exportActor(actors.articulated, "chain", {.exportCurrentPose = true});
  ASSERT_EQ(1, isize(soft.actors.soft));
  ASSERT_EQ(1, isize(chain.actors.articulated));
  ASSERT_TRUE(soft.actors.soft[0].nodeDisplacements.has_value());
  ASSERT_TRUE(chain.actors.articulated[0].jointPose.has_value());
  EXPECT_SPAN_EQ(actors.soft->GetDisplacements(ExpectOK{}), *soft.actors.soft[0].nodeDisplacements);
  EXPECT_SPAN_EQ(GetPose(actors.articulated), *chain.actors.articulated[0].jointPose);
  expectExportedRodPose("rod");
  auto const shell = exportActor(actors.shell, "shell", {.exportCurrentPose = true});
  ASSERT_EQ(1, isize(shell.actors.shell));
  ASSERT_TRUE(shell.actors.shell[0].nodeDisplacements.has_value());
  EXPECT_SPAN_EQ(
      actors.shell->GetDisplacements(ExpectOK{}), *shell.actors.shell[0].nodeDisplacements);

  auto const softRest = exportActor(actors.soft, "soft_rest", {});
  auto const chainRest = exportActor(actors.articulated, "chain_rest", {});
  auto const rodRest = exportActor(actors.rod, "rod_rest", {});
  auto const shellRest = exportActor(actors.shell, "shell_rest", {});
  ASSERT_EQ(1, isize(softRest.actors.soft));
  ASSERT_EQ(1, isize(chainRest.actors.articulated));
  ASSERT_EQ(1, isize(rodRest.actors.rod));
  ASSERT_EQ(1, isize(shellRest.actors.shell));
  EXPECT_FALSE(softRest.actors.soft[0].nodeDisplacements.has_value());
  EXPECT_FALSE(chainRest.actors.articulated[0].jointPose.has_value());
  EXPECT_FALSE(rodRest.actors.rod[0].pose.has_value());
  EXPECT_FALSE(shellRest.actors.shell[0].nodeDisplacements.has_value());

  // A rod displaced without twist, or twisted without displacement, is not at rest.
  int const numNodes = actors.rod->GetMesh().GetNumNodes();
  DynamicArray<Real3> const offsets(numNodes, Real3{0.01_r, -0.02_r, 0.03_r});
  actors.rod->SetRodPose(Flatten(MakeConstSpan(offsets)), restRodAxes, ExpectOK{});
  expectExportedRodPose("rod_translated");

  auto const nodes = Unflatten<Real3 const>(actors.rod->GetMesh().coordinates);
  DynamicArray<real> twistedAxes = restRodAxes;
  auto const axes = Unflatten<Real3>(twistedAxes);
  for (int i = 0; i < isize(axes); ++i) {
    Real3 const tangent = Normalize(nodes[i + 1] - nodes[i]);
    axes[i] = TransformRT(Quaternion::FromAxisAngle(tangent, 0.3_r)).TransformDirection(axes[i]);
  }
  actors.rod->SetRodPose(DynamicArray<real>(kSpaceDim3 * numNodes, 0_r), twistedAxes, ExpectOK{});
  expectExportedRodPose("rod_twisted");
}

#if MOCHI_USE_HDF5 && MOCHI_ENABLE_ROM_ACTORS
#define MOCHI_HDF5_AND_ROM 1
#else
#define MOCHI_HDF5_AND_ROM 0
#endif

// ROM soft actors recompute displacements from their reduced state, so none are exported.
TEST_IF(MOCHI_HDF5_AND_ROM, PrefabExport, ExportScene_RomSoftActorExportsNoDisplacements) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("rom");
  MOCHI_DEFER(context->DestroyScene(scene));

  SoftActorParams softParams;
  softParams.name = "RomSoft";
  softParams.shape = CreateUnitCubeTetMeshShape(context);
  experimental::ExperimentalSoftActorParams experimentalParams;
  experimentalParams.rom = experimental::RomParams{.source = "polynomial_crom_order_1"};
  Actor* rom = experimental::CreateSoftActor(scene, softParams, experimentalParams, ExpectOK{});
  for (int i = 0; i < 5; ++i) {
    scene->Step(0.01);
  }
  auto const displacements = rom->GetDisplacements(ExpectOK{});
  ASSERT_TRUE(std::ranges::any_of(displacements, [](real d) { return d != 0_r; }));

  auto tempDir = CreateTempDirectory("export_rom_displacements", ExpectOK{});
  auto const exported = ExportAndLoad(scene, tempDir.Path(), {.exportCurrentPose = true});
  ASSERT_EQ(1, isize(exported.actors.soft));
  EXPECT_FALSE(exported.actors.soft[0].nodeDisplacements.has_value());
}

#undef MOCHI_HDF5_AND_ROM

// Rods are created directly from generated shapes, so these tests do not depend on internal assets.
class PrefabExportRodTest : public MochiSceneTestBase {
 protected:
  void SetUp() override {
    MochiSceneTestBase::SetUp();

    DynamicArray<Real3> const openNodes = {
        {0_r, 0_r, 0_r}, {0.1_r, 0_r, 0_r}, {0.2_r, 0.05_r, 0_r}, {0.3_r, 0.05_r, 0_r}};
    openParams.name = "OpenRod";
    openParams.layer = "Rods";
    openParams.worldFromLocal = TransformRT(
        Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), 0.7_r), Real3{1_r, 2_r, 3_r});
    openParams.shape = CreateRodShape(openNodes, Real3{0_r, 0_r, 1_r}, /*isClosedLoop=*/false);
    openParams.contact.penaltyCoefficient = 1234_r;
    openParams.contactElementType = ActorSegmentElementType::P1Q1;
    openParams.material.axialStiffness = 321_r;
    openParams.material.flexuralStiffness = {1e-3_r, 2e-3_r};
    openParams.material.axialCollapseBarrierScale = 0.25_r;
    openParams.material.bendingYieldEnergyDensity = 1e-3_r;
    openParams.material.bendingPostYieldStiffnessFraction = 0.25_r;
    openParams.material.torsionYieldEnergyDensity = 2e-4_r;
    openParams.material.torsionPostYieldStiffnessFraction = 0_r;
    openParams.colliderType = ColliderType::PointCloud;
    openParams.pointCloudCollider = {
        .radius = 0.02_r,
        .selfContactExclusionRatio = 2.5_r,
        .spatialHashLoadFactor = 0.125_r,
        .selfContact = true,
        .colliderSegmentElementType = ActorSegmentElementType::P1Q2};
    openParams.hasGravity = false;
    openRod = _scene->CreateRodActor(openParams, ExpectOK{});

    DynamicArray<Real3> const loopNodes = {
        {0_r, 0_r, 0_r}, {0.1_r, 0_r, 0_r}, {0.1_r, 0_r, 0.1_r}, {0_r, 0_r, 0.1_r}};
    loopParams.name = "LoopRod";
    loopParams.worldFromLocal.SetTranslation(Real3{0_r, 1_r, 0_r});
    loopParams.shape = CreateRodShape(loopNodes, Real3{0_r, 1_r, 0_r}, /*isClosedLoop=*/true);
    loopParams.useContactSkin = true;
    loopParams.contactSkinElementType = ActorBoundaryElementType::P1Q6;
    loopRod = _scene->CreateRodActor(loopParams, ExpectOK{});
  }

  [[nodiscard]] ShapeHandle
  CreateRodShape(Span<Real3 const> nodes, Real3 const& frameAxis, bool isClosedLoop) {
    int const numElements = isClosedLoop ? isize(nodes) : isize(nodes) - 1;
    ModelData const model = experimental::GenerateTubularRodModelData(
        nodes,
        DynamicArray<Real3>(numElements, frameAxis),
        /*radius=*/0.01_r,
        /*numCrossSectionSegments=*/4,
        isClosedLoop,
        ExpectOK{});
    return _mochiContext->CreateModelShape(model, ExpectOK{});
  }

  RodActorParams openParams;
  RodActorParams loopParams;
  Actor* openRod = nullptr;
  Actor* loopRod = nullptr;
};

// The prefab that exporting a rod created from `params` at its creation pose must produce.
[[nodiscard]] static prefab::RodActorPrefab ExpectedRodPrefab(
    RodActorParams const& params,
    DynamicString const& shapeFile) {
  prefab::RodActorPrefab expected;
  static_cast<RodActorParams&>(expected) = params;
  expected.shape = {};
  expected.worldFromLocal = RodActorParams{}.worldFromLocal;
  expected.shapeFile = shapeFile;
  expected.rotation = params.worldFromLocal.GetRotation();
  expected.translation = params.worldFromLocal.GetTranslation();
  return expected;
}

[[nodiscard]] static Actor const* FindActor(Span<Actor* const> actors, std::string_view name) {
  auto const* it = std::ranges::find_if(
      actors, [&](Actor const* a) { return std::string_view(a->GetName()) == name; });
  return it == actors.end() ? nullptr : *it;
}

static void ExpectSameRodGeometry(Actor const* expected, Actor const* actual) {
  EXPECT_SPAN_EQ(expected->GetMesh().coordinates, actual->GetMesh().coordinates);
  EXPECT_SPAN_EQ(
      expected->GetContactSkinMesh().coordinates, actual->GetContactSkinMesh().coordinates);
  auto getFrameAxes = [](Actor const* actor) {
    auto const& reg = GetRegistry(actor->GetScene());
    return reg.get<CReferenceElementFrameAxes const>(GetEntity(reg, actor->GetHandle(), ExpectOK{}))
        .axes;
  };
  EXPECT_SPAN_EQ(Flatten(getFrameAxes(expected)), Flatten(getFrameAxes(actual)));
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportRodTest, ExportScene_RoundTrip) {
  _scene->EnableActorContactSymmetric(
      openRod->GetHandle(), loopRod->GetHandle(), false, IncludeNestedActors::No, ExpectOK{});

  auto tempDir = CreateTempDirectory("export_rods", ExpectOK{});
  auto const prefabFile = ExportScene(_scene, "rods", tempDir.Path());
  auto const exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  // Actors are sorted by name.
  ASSERT_EQ(2, isize(exported.actors.rod));
  auto const& exportedLoop = exported.actors.rod[0];
  auto const& exportedOpen = exported.actors.rod[1];
  EXPECT_EQ(ExpectedRodPrefab(loopParams, exportedLoop.shapeFile), exportedLoop);
  EXPECT_EQ(ExpectedRodPrefab(openParams, exportedOpen.shapeFile), exportedOpen);
  for (auto const& rod : exported.actors.rod) {
    ValidateShapeFile(std::string(rod.shapeFile), tempDir.Path(), prefabFile, "Rod actor");
  }

  ASSERT_TRUE(exported.contactFilter.has_value());
  ASSERT_TRUE(exported.contactFilter->actorContactSymmetric.has_value());
  ASSERT_EQ(1, isize(*exported.contactFilter->actorContactSymmetric));
  auto const& entry = (*exported.contactFilter->actorContactSymmetric)[0];
  EXPECT_FALSE(entry.enable);
  EXPECT_EQ((DynamicArray<DynamicString>{"LoopRod", "OpenRod"}), entry.actors);

  auto* reloaded = _mochiContext->CreateScene("reloaded");
  MOCHI_DEFER(_mochiContext->DestroyScene(reloaded));
  auto const result =
      prefab::AddToScene(prefabFile.string(), tempDir.Path().string(), reloaded, ExpectOK{});
  auto const rods = result.Filter(ActorType::Rod);
  ASSERT_EQ(2, isize(rods));
  Actor const* reloadedOpen = FindActor(rods, "OpenRod");
  Actor const* reloadedLoop = FindActor(rods, "LoopRod");
  ASSERT_NE(nullptr, reloadedOpen);
  ASSERT_NE(nullptr, reloadedLoop);
  ExpectSameRodGeometry(openRod, reloadedOpen);
  ExpectSameRodGeometry(loopRod, reloadedLoop);
  EXPECT_FALSE(
      assert_cast<SceneImpl const*>(reloaded)->IsActorContactEnabled(
          reloadedOpen->GetHandle(), reloadedLoop->GetHandle(), ExpectOK{}));
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportRodTest, ExportScene_Deterministic) {
  auto tempDir = CreateTempDirectory("export_rods_determinism", ExpectOK{});
  auto readFile = [](std::filesystem::path const& path) {
    std::ifstream file(path);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  };

  auto const prefabFile = ExportScene(_scene, "rods", tempDir.Path());
  std::string const content1 = readFile(prefabFile);

  // The second scene creates its rods in a different order.
  auto* scene2 = _mochiContext->CreateScene(_scene->GetName());
  MOCHI_DEFER(_mochiContext->DestroyScene(scene2));
  scene2->CreateRodActor(loopParams, ExpectOK{});
  scene2->CreateRodActor(openParams, ExpectOK{});
  std::filesystem::remove_all(prefabFile.parent_path());
  EXPECT_EQ(content1, readFile(ExportScene(scene2, "rods", tempDir.Path())));
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportRodTest, ExportActor_SingleRod) {
  auto tempDir = CreateTempDirectory("export_single_rod", ExpectOK{});
  prefab::ExportActor(openRod, "single_rod", tempDir.Path().string(), ExpectOK{});
  auto const exported = prefab::ShallowLoadFromFile(
      (tempDir.Path() / "single_rod" / "single_rod.mochi_scene").string(), ExpectOK{});

  ASSERT_EQ(1, isize(exported.actors.rod));
  auto expected = ExpectedRodPrefab(openParams, exported.actors.rod[0].shapeFile);
  expected.name = "single_rod";
  EXPECT_EQ(expected, exported.actors.rod[0]);
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportRodTest, ExportActor_OmitsRenderMetadata) {
  prefab::ScenePrefab input;
  auto& rod = input.actors.rod.push_back();
  rod = ExpectedRodPrefab(openParams, {});
  rod.name = "MetadataRod";
  rod.shape = openParams.shape;
  rod.renderModelFile = "missing/unused.glb";
  rod.renderModelScale = {2_r, 3_r, 4_r};
  rod.renderModelRotation = Quaternion(0_r, 0_r, 1_r, 0_r);
  rod.renderModelTranslation = {0.25_r, 0.5_r, 0.75_r};
  auto const result = prefab::AddToScene(input, _scene, {}, ExpectOK{});
  ASSERT_EQ(1, isize(result.actors));

  auto const tempDir = CreateTempDirectory("export_rod_render_metadata", ExpectOK{});
  prefab::ExportActor(result.actors[0], "metadata", tempDir.Path().string(), ExpectOK{});
  auto const exported = prefab::ShallowLoadFromFile(
      (tempDir.Path() / "metadata" / "metadata.mochi_scene").string(), ExpectOK{});
  ASSERT_EQ(1, isize(exported.actors.rod));
  auto const& output = exported.actors.rod[0];
  EXPECT_TRUE(output.renderModelFile.empty());
  EXPECT_EQ(kReal3Ones, output.renderModelScale);
  EXPECT_EQ(Quaternion{}, output.renderModelRotation);
  EXPECT_EQ(Real3{}, output.renderModelTranslation);
}

// A falling, recentered rod is exported at its current root transform, in its rest configuration by
// default, and with its local pose if exportCurrentPose. Either way it reloads where it was.
TEST_IF_F(MOCHI_USE_HDF5, PrefabExportRodTest, ExportScene_MovedRod) {
  for (int i = 0; i < 5; ++i) {
    _scene->Step(0.01);
  }
  TransformRT const rootTransform = loopRod->GetRootTransform();
  ASSERT_NE(loopParams.worldFromLocal.GetTranslation(), rootTransform.GetTranslation());

  for (bool const exportCurrentPose : {false, true}) {
    auto tempDir = CreateTempDirectory("export_moved_rod", ExpectOK{});
    auto const prefabFile =
        ExportScene(_scene, "moved_rod", tempDir.Path(), {.exportCurrentPose = exportCurrentPose});
    auto const exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
    ASSERT_EQ(2, isize(exported.actors.rod));
    auto const& exportedLoop = exported.actors.rod[0];
    ASSERT_EQ("LoopRod", exportedLoop.name);
    EXPECT_EQ(rootTransform.GetRotation(), exportedLoop.rotation);
    EXPECT_EQ(rootTransform.GetTranslation(), exportedLoop.translation);
    if (!exportCurrentPose) {
      EXPECT_FALSE(exportedLoop.pose.has_value());
    }

    auto* reloaded = _mochiContext->CreateScene("reloaded");
    MOCHI_DEFER(_mochiContext->DestroyScene(reloaded));
    auto const result =
        prefab::AddToScene(prefabFile.string(), tempDir.Path().string(), reloaded, ExpectOK{});
    Actor const* reloadedLoop = FindActor(result.Filter(ActorType::Rod), "LoopRod");
    ASSERT_NE(nullptr, reloadedLoop);
    ExpectSameRodGeometry(loopRod, reloadedLoop);
    EXPECT_EQ(rootTransform, reloadedLoop->GetRootTransform());
    if (exportCurrentPose) {
      EXPECT_TRUE(NearEqualSpan(
          GetRodNodeDisplacements(loopRod), GetRodNodeDisplacements(reloadedLoop), 1e-6_r));
      EXPECT_TRUE(NearEqualSpan(GetRodFrameAxes(loopRod), GetRodFrameAxes(reloadedLoop), 1e-6_r));
    } else {
      auto const reloadedDisplacements = GetRodNodeDisplacements(reloadedLoop);
      EXPECT_SPAN_EQ(DynamicArray<real>(reloadedDisplacements.size(), 0_r), reloadedDisplacements);
    }
  }
}

// Shells are created directly from generated shapes, so these tests do not depend on internal
// assets.
class PrefabExportShellTest : public MochiSceneTestBase {
 protected:
  void SetUp() override {
    MochiSceneTestBase::SetUp();

    auto [coords, tris] = CreateMinimalTriMeshUnitCube();
    boxParams.name = "BoxShell";
    boxParams.layer = "Shells";
    boxParams.worldFromLocal = TransformRT(
        Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), 0.7_r), Real3{1_r, 2_r, 3_r});
    boxParams.shape = _mochiContext->CreateTriMeshShape(
        Flatten(MakeSpan(coords)), Flatten(MakeSpan(tris)), ExpectOK{});
    boxParams.material = {
        .membraneLambda = 128_r,
        .membraneMu = 256_r,
        .bendingAlpha = 1e-4_r,
        .bendingBeta = 2e-4_r,
        .arealDensity = 0.5_r,
        .massDampingCoefficient = 0.25_r,
        .stiffnessDampingCoefficient = 1e-3_r,
        .membraneCollapseBarrierScale = 0.03125_r,
        .membraneStrainStiffeningScale = 1.5_r};
    boxParams.contact.penaltyCoefficient = 1234_r;
    boxParams.pointCloudCollider = {
        .radius = 0.02_r,
        .selfContactExclusionRatio = 2.5_r,
        .spatialHashLoadFactor = 0.125_r,
        .selfContact = true,
        .colliderTriangleElementType = ActorBoundaryElementType::P1Q3};
    boxParams.hasGravity = false;
    boxParams.contactElementType = ActorBoundaryElementType::P1Q6;
    boxShell = _scene->CreateShellActor(boxParams, ExpectOK{});

    sheetParams.name = "SheetShell";
    sheetParams.worldFromLocal.SetTranslation(Real3{0_r, 1_r, 0_r});
    sheetParams.shape = _mochiContext->CreateModelShape(MakeMinimalSkinnedShellModel(), ExpectOK{});
    sheetParams.colliderType = ColliderType::None;
    sheetParams.useContactSkin = true;
    sheetParams.contactElementType = ActorBoundaryElementType::P1Q3;
    sheetShell = _scene->CreateShellActor(sheetParams, ExpectOK{});
  }

  ShellActorParams boxParams;
  ShellActorParams sheetParams;
  Actor* boxShell = nullptr;
  Actor* sheetShell = nullptr;
};

// The prefab that exporting a shell created from `params` at its creation pose must produce.
[[nodiscard]] static prefab::ShellActorPrefab ExpectedShellPrefab(
    ShellActorParams const& params,
    DynamicString const& shapeFile) {
  prefab::ShellActorPrefab expected;
  static_cast<ShellActorParams&>(expected) = params;
  expected.shape = {};
  expected.worldFromLocal = ShellActorParams{}.worldFromLocal;
  expected.shapeFile = shapeFile;
  expected.rotation = params.worldFromLocal.GetRotation();
  expected.translation = params.worldFromLocal.GetTranslation();
  return expected;
}

static void ExpectSameShellGeometry(Actor const* expected, Actor const* actual) {
  EXPECT_SPAN_EQ(expected->GetMesh().coordinates, actual->GetMesh().coordinates);
  EXPECT_SPAN_EQ(expected->GetMesh().connectivity, actual->GetMesh().connectivity);
  EXPECT_SPAN_EQ(
      expected->GetContactSkinMesh().coordinates, actual->GetContactSkinMesh().coordinates);
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportShellTest, ExportScene_RoundTrip) {
  _scene->EnableActorContactSymmetric(
      boxShell->GetHandle(), sheetShell->GetHandle(), false, IncludeNestedActors::No, ExpectOK{});

  auto tempDir = CreateTempDirectory("export_shells", ExpectOK{});
  auto const prefabFile = ExportScene(_scene, "shells", tempDir.Path());
  auto const exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});

  // Actors are sorted by name.
  ASSERT_EQ(2, isize(exported.actors.shell));
  auto const& exportedBox = exported.actors.shell[0];
  auto const& exportedSheet = exported.actors.shell[1];
  EXPECT_EQ(ExpectedShellPrefab(boxParams, exportedBox.shapeFile), exportedBox);
  EXPECT_EQ(ExpectedShellPrefab(sheetParams, exportedSheet.shapeFile), exportedSheet);
  for (auto const& shell : exported.actors.shell) {
    ValidateShapeFile(std::string(shell.shapeFile), tempDir.Path(), prefabFile, "Shell actor");
  }

  ASSERT_TRUE(exported.contactFilter.has_value());
  ASSERT_TRUE(exported.contactFilter->actorContactSymmetric.has_value());
  ASSERT_EQ(1, isize(*exported.contactFilter->actorContactSymmetric));
  auto const& entry = (*exported.contactFilter->actorContactSymmetric)[0];
  EXPECT_FALSE(entry.enable);
  EXPECT_EQ((DynamicArray<DynamicString>{"BoxShell", "SheetShell"}), entry.actors);

  auto* reloaded = _mochiContext->CreateScene("reloaded");
  MOCHI_DEFER(_mochiContext->DestroyScene(reloaded));
  auto const result =
      prefab::AddToScene(prefabFile.string(), tempDir.Path().string(), reloaded, ExpectOK{});
  auto const shells = result.Filter(ActorType::Shell);
  ASSERT_EQ(2, isize(shells));
  Actor const* reloadedBox = FindActor(shells, "BoxShell");
  Actor const* reloadedSheet = FindActor(shells, "SheetShell");
  ASSERT_NE(nullptr, reloadedBox);
  ASSERT_NE(nullptr, reloadedSheet);
  ExpectSameShellGeometry(boxShell, reloadedBox);
  ExpectSameShellGeometry(sheetShell, reloadedSheet);
  EXPECT_FALSE(
      assert_cast<SceneImpl const*>(reloaded)->IsActorContactEnabled(
          reloadedBox->GetHandle(), reloadedSheet->GetHandle(), ExpectOK{}));
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportShellTest, ExportScene_Deterministic) {
  auto tempDir = CreateTempDirectory("export_shells_determinism", ExpectOK{});
  auto readFile = [](std::filesystem::path const& path) {
    std::ifstream file(path);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  };

  auto const prefabFile = ExportScene(_scene, "shells", tempDir.Path());
  std::string const content1 = readFile(prefabFile);

  // The second scene creates its shells in a different order.
  auto* scene2 = _mochiContext->CreateScene(_scene->GetName());
  MOCHI_DEFER(_mochiContext->DestroyScene(scene2));
  scene2->CreateShellActor(sheetParams, ExpectOK{});
  scene2->CreateShellActor(boxParams, ExpectOK{});
  std::filesystem::remove_all(prefabFile.parent_path());
  EXPECT_EQ(content1, readFile(ExportScene(scene2, "shells", tempDir.Path())));
}

TEST_IF_F(MOCHI_USE_HDF5, PrefabExportShellTest, ExportActor_SingleShell) {
  auto tempDir = CreateTempDirectory("export_single_shell", ExpectOK{});
  prefab::ExportActor(boxShell, "single_shell", tempDir.Path().string(), ExpectOK{});
  auto const exported = prefab::ShallowLoadFromFile(
      (tempDir.Path() / "single_shell" / "single_shell.mochi_scene").string(), ExpectOK{});

  ASSERT_EQ(1, isize(exported.actors.shell));
  auto expected = ExpectedShellPrefab(boxParams, exported.actors.shell[0].shapeFile);
  expected.name = "single_shell";
  EXPECT_EQ(expected, exported.actors.shell[0]);
}

// A falling, recentered shell is exported at its current root transform, in its rest configuration
// by default, and with its displacements if exportCurrentPose. Either way it reloads where it was.
TEST_IF_F(MOCHI_USE_HDF5, PrefabExportShellTest, ExportScene_MovedShell) {
  for (int i = 0; i < 5; ++i) {
    _scene->Step(0.01);
  }
  TransformRT const rootTransform = sheetShell->GetRootTransform();
  ASSERT_NE(sheetParams.worldFromLocal.GetTranslation(), rootTransform.GetTranslation());

  for (bool const exportCurrentPose : {false, true}) {
    auto tempDir = CreateTempDirectory("export_moved_shell", ExpectOK{});
    auto const prefabFile = ExportScene(
        _scene, "moved_shell", tempDir.Path(), {.exportCurrentPose = exportCurrentPose});
    auto const exported = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
    ASSERT_EQ(2, isize(exported.actors.shell));
    auto const& exportedSheet = exported.actors.shell[1];
    ASSERT_EQ("SheetShell", exportedSheet.name);
    EXPECT_EQ(rootTransform.GetRotation(), exportedSheet.rotation);
    EXPECT_EQ(rootTransform.GetTranslation(), exportedSheet.translation);
    if (!exportCurrentPose) {
      EXPECT_FALSE(exportedSheet.nodeDisplacements.has_value());
    }

    auto* reloaded = _mochiContext->CreateScene("reloaded");
    MOCHI_DEFER(_mochiContext->DestroyScene(reloaded));
    auto const result =
        prefab::AddToScene(prefabFile.string(), tempDir.Path().string(), reloaded, ExpectOK{});
    Actor const* reloadedSheet = FindActor(result.Filter(ActorType::Shell), "SheetShell");
    ASSERT_NE(nullptr, reloadedSheet);
    ExpectSameShellGeometry(sheetShell, reloadedSheet);
    EXPECT_EQ(rootTransform, reloadedSheet->GetRootTransform());
    auto const reloadedDisplacements = reloadedSheet->GetDisplacements(ExpectOK{});
    if (exportCurrentPose) {
      EXPECT_TRUE(
          NearEqualSpan(sheetShell->GetDisplacements(ExpectOK{}), reloadedDisplacements, 1e-6_r));
    } else {
      EXPECT_SPAN_EQ(DynamicArray<real>(reloadedDisplacements.size(), 0_r), reloadedDisplacements);
    }
  }
}

// Finds an actor by name, or returns null.
[[nodiscard]] static Actor const* FindActorByName(Scene const* scene, std::string_view name) {
  Actor const* actor = nullptr;
  scene->ForEachActor([&](Actor const* candidate) {
    if (name == candidate->GetName()) {
      actor = candidate;
    }
  });
  return actor;
}

// Contact between adjacent links, nested soft actors and their attachment links, and skins and
// their links is disabled at creation. Export omits these defaults, so the samples, filtered by
// layers, export no actor entries.
TEST_IF(MOCHI_USE_HDF5, PrefabExport, ExportContactFilter_OmitsDefaultArticulatedPairs) {
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("contact_filter_default_pairs_export_test");
  MOCHI_DEFER(context->DestroyScene(scene));
  for (char const* path :
       {"samples/articulations_skinned_double_pendulum.mochi_scene",
        "samples/articulations_soft_skinned_double_pendulum.mochi_scene"}) {
    prefab::AddToScene(
        GetAssetPath(path), GetAssetsDir(), scene, prefab::PrefabParams{}, ExpectOK{});
  }

  auto tempDir = CreateTempDirectory("export_contact_filter_default_pairs", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_default_pairs", tempDir.Path());
  auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
  ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
  auto const& filter = *exportedPrefab.contactFilter;
  EXPECT_TRUE(!filter.actorContactSymmetric.has_value() || filter.actorContactSymmetric->empty());
  EXPECT_TRUE(!filter.actorContactAsymmetric.has_value() || filter.actorContactAsymmetric->empty());
}

// Contact enabled after creation between actors whose contact is disabled by default is exported,
// in one or both directions, and survives a round trip. The skin is enabled against the upper arm,
// and the upper arm against the lower arm in one or both directions.
TEST_IF(MOCHI_USE_HDF5, PrefabExport, ExportContactFilter_RoundTripsEnabledDefaultPairs) {
  constexpr std::string_view kSkin = "SkinnedDoublePendulum";
  constexpr std::string_view kUpperArm = "SkinnedDoublePendulum/UpperArm";
  constexpr std::string_view kLowerArm = "SkinnedDoublePendulum/LowerArm";
  struct EnabledDirections {
    bool forward;
    bool reverse;
  };
  for (auto const [forward, reverse] :
       {EnabledDirections{.forward = true, .reverse = false},
        EnabledDirections{.forward = false, .reverse = true},
        EnabledDirections{.forward = true, .reverse = true}}) {
    auto* context = CreateContext(0);
    MOCHI_DEFER(DestroyContext(context));
    auto* scene = context->CreateScene("contact_filter_enabled_default_pairs_export_test");
    MOCHI_DEFER(context->DestroyScene(scene));
    prefab::AddToScene(
        GetAssetPath("samples/articulations_skinned_double_pendulum.mochi_scene"),
        GetAssetsDir(),
        scene,
        prefab::PrefabParams{},
        ExpectOK{});
    auto enable = [&](std::string_view colliding, std::string_view collider) {
      scene->EnableActorContactAsymmetric(
          FindActorByName(scene, colliding)->GetHandle(),
          FindActorByName(scene, collider)->GetHandle(),
          /*enable*/ true,
          IncludeNestedActors::No,
          ExpectOK{});
    };
    if (forward) {
      enable(kUpperArm, kLowerArm);
    }
    if (reverse) {
      enable(kLowerArm, kUpperArm);
    }
    enable(kSkin, kUpperArm);
    enable(kUpperArm, kSkin);

    auto tempDir = CreateTempDirectory("export_contact_filter_enabled_default_pairs", ExpectOK{});
    auto prefabFile = ExportScene(scene, "contact_filter_enabled_default_pairs", tempDir.Path());
    auto exportedPrefab = prefab::ShallowLoadFromFile(prefabFile.string(), ExpectOK{});
    ASSERT_TRUE(exportedPrefab.contactFilter.has_value());
    auto const& filter = *exportedPrefab.contactFilter;
    auto const& symmetric = filter.actorContactSymmetric;
    auto const& asymmetric = filter.actorContactAsymmetric;
    using ActorSet = std::unordered_set<std::string_view>;
    ASSERT_TRUE(symmetric.has_value());
    ASSERT_EQ(forward && reverse ? 2 : 1, isize(*symmetric));
    for (auto const& entry : *symmetric) {
      EXPECT_TRUE(entry.enable);
      // The skin row names the articulated actor, which must not expand to its links.
      if (std::string_view(entry.actors[0]) == kSkin ||
          std::string_view(entry.actors[1]) == kSkin) {
        EXPECT_FALSE(entry.includeNestedActors);
      }
    }
    auto const symmetricPairs = [&] {
      DynamicArray<ActorSet> pairs;
      for (auto const& entry : *symmetric) {
        pairs.push_back(ActorSet{entry.actors[0], entry.actors[1]});
      }
      return pairs;
    }();
    EXPECT_NE(symmetricPairs.end(), std::ranges::find(symmetricPairs, ActorSet{kSkin, kUpperArm}));
    if (forward && reverse) {
      EXPECT_TRUE(!asymmetric.has_value() || asymmetric->empty());
      EXPECT_NE(
          symmetricPairs.end(), std::ranges::find(symmetricPairs, ActorSet{kUpperArm, kLowerArm}));
    } else {
      ASSERT_TRUE(asymmetric.has_value());
      ASSERT_EQ(1, isize(*asymmetric));
      EXPECT_TRUE((*asymmetric)[0].enable);
      EXPECT_EQ(forward ? kUpperArm : kLowerArm, std::string_view((*asymmetric)[0].actors[0]));
      EXPECT_EQ(forward ? kLowerArm : kUpperArm, std::string_view((*asymmetric)[0].actors[1]));
    }

    auto reloaded =
        prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
    auto* newScene = context->CreateScene("roundtrip");
    MOCHI_DEFER(context->DestroyScene(newScene));
    prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});
    auto const* sceneImpl = static_cast<SceneImpl const*>(newScene);
    auto isEnabled = [&](std::string_view colliding, std::string_view collider) {
      return sceneImpl->IsActorContactEnabled(
          FindActorByName(newScene, colliding)->GetHandle(),
          FindActorByName(newScene, collider)->GetHandle(),
          ExpectOK{});
    };
    EXPECT_EQ(forward, isEnabled(kUpperArm, kLowerArm));
    EXPECT_EQ(reverse, isEnabled(kLowerArm, kUpperArm));
    EXPECT_TRUE(isEnabled(kSkin, kUpperArm));
    EXPECT_TRUE(isEnabled(kUpperArm, kSkin));
    EXPECT_FALSE(isEnabled(kSkin, kLowerArm));
    EXPECT_FALSE(isEnabled(kLowerArm, kSkin));
  }
}

// Whether a prefab's contact filter has no actor entries.
[[nodiscard]] static bool HasNoActorContactEntries(prefab::ScenePrefab const& scenePrefab) {
  auto const& filter = scenePrefab.contactFilter;
  return !filter.has_value() ||
      ((!filter->actorContactSymmetric.has_value() || filter->actorContactSymmetric->empty()) &&
       (!filter->actorContactAsymmetric.has_value() || filter->actorContactAsymmetric->empty()));
}

// Contact is disabled at creation between links with shape that are adjacent, or connected through
// hard joints or links with no shape, and between nested soft actors and their attachment links.
// Export omits these defaults, and adding the exported prefab to a scene disables them again. A
// link with an implicit shape is exported with its shape, so it keeps its bounds and mass.
TEST_IF(MOCHI_USE_HDF5, PrefabExport, ExportContactFilter_DefaultPairsRoundTrip) {
  auto constexpr kSphereMass = 1_r;
  auto* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = context->CreateScene("contact_filter_default_pairs_round_trip_test");
  MOCHI_DEFER(context->DestroyScene(scene));
  ShapeHandle const shape = CreateUnitCubeTetMeshShape(context);
  auto makeLink = [&](char const* name, int parentLink) {
    return ArticulatedLinkParams{
        .name = name, .parentLink = parentLink, .shape = shape, .colliderType = ColliderType::None};
  };
  Real3 const axis{0_r, 0_r, 1_r};

  // l0 -Hard- l1 - l2 (no shape) - l3 - l4
  ArticulatedActorParams chain;
  chain.name = "Chain";
  chain.joints = {
      {.type = ArticulatedJointType::Free},
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = axis},
      {.type = ArticulatedJointType::Revolute, .axis = axis},
      {.type = ArticulatedJointType::Revolute, .axis = axis}};
  ArticulatedLinkParams shapeless = makeLink("l2", 1);
  shapeless.shape = {};
  shapeless.mass = 1_r;
  shapeless.centerOfMass = Real3{};
  shapeless.momentOfInertia = Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r};
  chain.links = {
      makeLink("l0", -1), makeLink("l1", 0), shapeless, makeLink("l3", 2), makeLink("l4", 3)};
  scene->CreateArticulatedActor(chain, ExpectOK{});

  // A nested soft actor attached to the child link
  SoftSkinnedActorParams skinned;
  skinned.skeletonParams.name = "Skel";
  skinned.skeletonParams.joints = {
      {.type = ArticulatedJointType::Free}, {.type = ArticulatedJointType::Revolute, .axis = axis}};
  skinned.skeletonParams.links = {makeLink("root", -1), makeLink("child", 0)};
  auto& soft = skinned.softParams.push_back();
  soft.name = "soft";
  soft.shape = CreateUnitCubeTetSoftShape(context);
  soft.link = "child";
  scene->CreateSoftSkinnedActor(skinned, ExpectOK{});

  // l0 - s (static, implicit shape) - l1
  ArticulatedActorParams sphereChain;
  sphereChain.name = "SphereChain";
  sphereChain.worldFromRoot =
      TransformRT(Quaternion::FromAxisAngle(axis, 0.7_r), Real3{1_r, 2_r, 3_r});
  sphereChain.joints = {
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = axis},
      {.type = ArticulatedJointType::Revolute, .axis = axis}};
  sphereChain.links = {
      {.name = "s",
       .parentLink = -1,
       .shape = context->CreateSphereShape(Real3{0.1_r, 0.2_r, 0.3_r}, 0.5_r, ExpectOK{}),
       .colliderType = ColliderType::None,
       .mass = kSphereMass,
       .centerOfMass = Real3{},
       .momentOfInertia = Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r}},
      makeLink("l0", 0),
      makeLink("l1", 0)};
  scene->CreateArticulatedActor(sphereChain, ExpectOK{});

  constexpr std::string_view kActors[] = {
      "Chain/l0",
      "Chain/l1",
      "Chain/l2",
      "Chain/l3",
      "Chain/l4",
      "Skel/root",
      "Skel/child",
      "Skel/soft",
      "SphereChain/s",
      "SphereChain/l0",
      "SphereChain/l1"};
  constexpr std::pair<std::string_view, std::string_view> kDisabled[] = {
      {"Chain/l0", "Chain/l1"},
      {"Chain/l0", "Chain/l3"},
      {"Chain/l1", "Chain/l3"},
      {"Chain/l3", "Chain/l4"},
      {"Skel/root", "Skel/child"},
      {"Skel/root", "Skel/soft"},
      {"Skel/child", "Skel/soft"},
      {"SphereChain/s", "SphereChain/l0"},
      {"SphereChain/s", "SphereChain/l1"}};
  auto expectDefaultContacts = [&](Scene const* s) {
    auto const* sceneImpl = static_cast<SceneImpl const*>(s);
    for (std::string_view const colliding : kActors) {
      for (std::string_view const collider : kActors) {
        if (colliding == collider) {
          continue;
        }
        bool const disabled = std::ranges::any_of(kDisabled, [&](auto const& pair) {
          return (pair.first == colliding && pair.second == collider) ||
              (pair.first == collider && pair.second == colliding);
        });
        EXPECT_EQ(
            !disabled,
            sceneImpl->IsActorContactEnabled(
                FindActorByName(s, colliding)->GetHandle(),
                FindActorByName(s, collider)->GetHandle(),
                ExpectOK{}))
            << colliding << " vs " << collider;
      }
    }
  };
  expectDefaultContacts(scene);

  auto tempDir = CreateTempDirectory("export_contact_filter_default_pairs_round_trip", ExpectOK{});
  auto prefabFile = ExportScene(scene, "contact_filter_default_pairs_round_trip", tempDir.Path());
  auto reloaded =
      prefab::LoadFromFile(prefabFile.string(), tempDir.Path().string(), context, ExpectOK{});
  EXPECT_TRUE(HasNoActorContactEntries(reloaded));

  auto* newScene = context->CreateScene("roundtrip");
  MOCHI_DEFER(context->DestroyScene(newScene));
  prefab::AddToScene(reloaded, newScene, {}, ExpectOK{});
  expectDefaultContacts(newScene);

  Actor const* sphereLink = FindActorByName(newScene, "SphereChain/s");
  Aabb const bounds = FindActorByName(scene, "SphereChain/s")->GetAabbWorld(ExpectOK{});
  Aabb const loadedBounds = sphereLink->GetAabbWorld(ExpectOK{});
  EXPECT_NEAR_EQ(bounds.GetMin(), loadedBounds.GetMin());
  EXPECT_NEAR_EQ(bounds.GetMax(), loadedBounds.GetMax());
  EXPECT_NEAR_RTOL(kSphereMass, sphereLink->GetMass(ExpectOK{}), 1e-5_r);
}
