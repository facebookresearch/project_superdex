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

#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/utils/mochi_prefab.h>
#include "mochi_actor.h"
#include "mochi_articulated_actor_params.h"
#include "mochi_articulated_body.h"
#include "mochi_constraint.h"
#include "mochi_contact_filter.h"
#include "mochi_contact_pair_params.h"
#include "mochi_ecs.h"
#include "mochi_ecs_utils.h"
#include "mochi_rod.h"
#include "mochi_rod_pose.h"
#include "mochi_scene.h"
#include "mochi_shell.h"
#include "mochi_simulation.h"
#include "mochi_soft.h"
#include "mochi_soft_skinned.h"

#include <mochi_core/utils/file_utils.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <exception>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

using namespace mochi;
using namespace mochi::prefab;

namespace {
struct ExportActorNameEntry {
  entt::entity entity;
  DynamicString name;
};
} // namespace

// Helper function for deterministic serialization of name pairs.
static void CanonicalizePair(DynamicString& first, DynamicString& second) {
  if (second < first) {
    std::swap(first, second);
  }
}

// Helper function to make a name unique by appending a number if needed
static void MakeNameUnique(DynamicString& name, std::unordered_map<std::string, int>& usedNames) {
  auto [it, inserted] = usedNames.try_emplace(std::string(name), 0);
  if (inserted) {
    // Name is unique, no modification needed
    return;
  }

  // Name already exists, find a unique variant by incrementing counter
  std::string baseName(name);
  int counter = it->second + 1;
  do {
    name = Format("%s%d", baseName.c_str(), counter);
    auto [candidateIt, candidateInserted] = usedNames.try_emplace(std::string(name), 0);
    if (candidateInserted) {
      usedNames[baseName] = counter;
      return;
    }
    counter++;
  } while (true);
}

// Helper function to generate shape file paths for export
static std::pair<DynamicString, std::filesystem::path> GenerateShapeFilePaths(
    std::string_view actorName,
    std::string_view suffix,
    std::string_view relativePrefix,
    std::string_view assetsDir,
    std::unordered_map<std::string, int>& usedFileNames) {
  auto toLowercase = [](std::string_view str) {
    DynamicString result{str};
    std::ranges::transform(result, result.begin(), [](unsigned char c) { return std::tolower(c); });
    return result;
  };

  DynamicString safeName = toLowercase(actorName);
  std::ranges::replace(safeName, '/', '_');
  std::ranges::replace(safeName, '\\', '_');
  std::ranges::replace(safeName, ' ', '_');

  // Generate base filename
  DynamicString stem = suffix.empty()
      ? safeName
      : DynamicString(Format("%s_%s", safeName.c_str(), DynamicString(suffix).c_str()));

  // Handle filename collisions — uniquify the stem before attaching the extension
  MakeNameUnique(stem, usedFileNames);
  DynamicString fileName = DynamicString(Format("%s.mochi.h5", stem.c_str()));

  DynamicString relativePath = DynamicString(relativePrefix) + fileName;
  std::filesystem::path fullPath = std::filesystem::path(assetsDir) / fileName;

  std::filesystem::create_directories(fullPath.parent_path());

  return {relativePath, fullPath};
}

[[nodiscard]] static DynamicString MakeNestedActorName(
    DynamicString const& parentName,
    DynamicString const& localName) {
  DynamicString nestedName = parentName;
  nestedName += "/";
  nestedName += localName;
  return nestedName;
}

// Actor types prefab export can pre-name and serialize. Must stay in sync with the types
// ExportActorToPrefab actually dispatches: a type marked supported here but not handled there (or
// vice versa) would be pre-named yet skipped on export, reintroducing dangling contact-filter
// names.
[[nodiscard]] static constexpr bool IsActorTypeSupportedForPrefabExport(ActorType type) {
  static_assert(
      static_cast<int>(ActorType::Count) == 6,
      "If you add a new ActorType, please update the switch statement below");

  switch (type) {
    case ActorType::Rigid:
    case ActorType::Soft:
    case ActorType::Articulated:
    case ActorType::Shell:
    case ActorType::Rod:
      return true;
    case ActorType::None:
    case ActorType::Count:
      return false;
  }

  MOCHI_ASSERT(false, "Unexpected actor type.");
  return false;
}

// Helper function to get a meaningful base name for an actor
[[nodiscard]] static DynamicString GetActorBaseName(Actor const* actor) {
  DynamicString name = actor->GetName();

  if (!name.empty()) {
    return name;
  }

  auto handle = actor->GetHandle();
  DynamicString typeString;
  switch (actor->GetType()) {
    case ActorType::Rigid:
      typeString = "rigid";
      break;
    case ActorType::Soft:
      typeString = "soft";
      break;
    case ActorType::Articulated:
      typeString = "articulated";
      break;
    case ActorType::Shell:
      typeString = "shell";
      break;
    case ActorType::Rod:
      typeString = "rod";
      break;
    default:
      typeString = "unknown";
      break;
  }
  static_assert(
      static_cast<int>(ActorType::Count) == 6,
      "If you add a new ActorType, consider adding it to the switch statement above");

  DynamicString generatedName(Format("%s_%u", typeString.c_str(), handle.value));
  return generatedName;
}

[[nodiscard]] static DynamicString MakeNameCandidate(DynamicString const& baseName, int suffix) {
  return suffix == 0 ? baseName : DynamicString(Format("%s%d", baseName.c_str(), suffix));
}

// Converts an actor contact mesh to .h5 file
static DynamicString SaveActorMeshToFile(
    Actor const* actor,
    std::string_view filePath,
    std::string_view relativeFilePath,
    std::unordered_map<Shape const*, DynamicString>& exportedShapeCache,
    Error& error) {
  MOCHI_ERROR_RETURN(error, "");

  // Get ECS registry and entity for this actor
  auto const* scene = actor->GetScene();
  auto const* sceneImpl = assert_cast<SceneImpl const*>(scene);
  auto const& registry = sceneImpl->GetRegistry();
  auto entity = GetEntity(registry, actor->GetHandle(), ErrorAssert{});

  // Get the actor's Shape from the registry
  auto const* shapeComponent = ecs::TryGet<CShape const>(registry, entity);
  MOCHI_ERROR_IF(!shapeComponent, error, "Could not determine the model shape for export");
  MOCHI_ERROR_RETURN(error, "");

  Shape const* shapePtr = shapeComponent->shape.get();
  MOCHI_ASSERT(shapePtr, "A null shape pointer should not be in the registry");

  // Check cache
  auto it = exportedShapeCache.find(shapePtr);
  if (it != exportedShapeCache.end()) {
    // Return the previously exported file path
    return it->second;
  }

  // Serialize the model data to an H5 file.
  ModelData data = shapePtr->GetModelData(error);
  model::SaveToFile(data, filePath, FileFormat::H5, error);
  MOCHI_ERROR_RETURN(error, "");

  // Cache the result
  exportedShapeCache[shapePtr] = DynamicString(relativeFilePath);

  return DynamicString(relativeFilePath);
}

// Helper function to extract RigidActorParams for standalone rigids and articulated links
static RigidActorParams ExtractRigidActorParamsHelper(
    Actor const* actor,
    entt::registry const& registry,
    entt::entity entity) {
  MOCHI_ASSERT(actor->GetType() == ActorType::Rigid, "Expected a rigid actor");

  RigidActorParams params;

  // Static rigid actors must be tagged "static"; static articulated links must not.
  // Static actors and dummy articulated links with no mass do not have mass-related properties.
  bool const actorIsStatic = actor->IsStatic();
  bool const shouldExtractPhysics = ecs::Has<TagUseInertia>(registry, entity);
  params.isStatic = actorIsStatic && !actor->IsNestedLinkActor();

  if (shouldExtractPhysics) {
    Error densityError;
    Error massError;
    Error centerOfMassError;
    Error momentOfInertiaError;

    auto density = actor->GetDensity(densityError);
    auto mass = actor->GetMass(massError);
    auto centerOfMass = actor->GetRigidCenterOfMassLocal(centerOfMassError);
    auto momentOfInertia = actor->GetRigidMomentOfInertiaLocal(momentOfInertiaError);

    // For dynamic actors with inertia, all physics properties must be available
    MOCHI_ASSERT(
        densityError.IsOK() && massError.IsOK() && centerOfMassError.IsOK() &&
            momentOfInertiaError.IsOK(),
        "Dynamic actors with inertia should have all physics properties available");

    // Bodies without volume have no density, so they export their mass.
    if (density > 0_r) {
      params.density = density;
    } else {
      params.mass = mass;
    }
    params.centerOfMass = centerOfMass;
    params.momentOfInertia = momentOfInertia;
    params.hasGravity = ecs::Has<TagUseGravity>(registry, entity);
  }

  // Extract contact parameters
  Error contactError;
  auto contactParams = actor->GetContactParams(contactError);
  if (contactError.IsOK()) {
    params.contact = contactParams;
  }

  // Extract layer
  params.layer = actor->GetContactLayer();

  // Extract collider type from ECS registry
  auto const* colliderInfo = ecs::TryGet<CColliderInfo const>(registry, entity);
  params.colliderType = colliderInfo ? colliderInfo->type : ColliderType::None;

  MOCHI_ASSERT(
      ecs::Has<CRigidExportParams>(registry, entity),
      "Missing CRigidExportParams on a rigid actor.");
  auto const& exportParams = ecs::Get<CRigidExportParams const>(registry, entity);
  params.boundaryElementType = exportParams.boundaryElementType;
  params.boundarySubsampling = exportParams.boundarySubsampling;

  return params;
}

static RigidActorPrefab ExportRigidActor(
    Actor const* actor,
    entt::registry const& registry,
    entt::entity entity,
    std::unordered_map<Shape const*, DynamicString>& shapeCache,
    std::unordered_map<entt::entity, DynamicString> const& exportActorNames,
    std::unordered_map<std::string, int>& usedFileNames,
    std::string_view assetsDir,
    std::string_view relativePrefix,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  RigidActorPrefab prefab;

  // Look up pre-assigned name from the map
  auto it = exportActorNames.find(entity);
  MOCHI_ERROR_IF(it == exportActorNames.end(), error, "Actor name not found in export map");
  MOCHI_ERROR_RETURN(error, {});
  prefab.name = it->second;
  prefab.layer = actor->GetContactLayer();
  prefab.isStatic = actor->IsStatic();

  // Transform
  auto transform = actor->GetRootTransform();
  prefab.translation = transform.GetTranslation();
  prefab.rotation = transform.GetRotation();
  prefab.scale = Real3{1_r, 1_r, 1_r}; // Default scale

  // Generate shape file paths
  auto [relativePath, fullShapePath] =
      GenerateShapeFilePaths(prefab.name, "rigid", relativePrefix, assetsDir, usedFileNames);

  // Save mesh data from the actor
  DynamicString shapeFile =
      SaveActorMeshToFile(actor, fullShapePath.string(), relativePath, shapeCache, error);
  MOCHI_ERROR_RETURN(error, {}); // Return if export failed
  prefab.shapeFile = shapeFile;

  // Extract rigid actor parameters
  auto params = ExtractRigidActorParamsHelper(actor, registry, entity);

  // Copy extracted parameters to prefab structure
  prefab.contact = params.contact;
  prefab.colliderType = params.colliderType;
  prefab.boundaryElementType = params.boundaryElementType;
  prefab.boundarySubsampling = params.boundarySubsampling;

  // For dynamic actors, export physics properties and gravity flag
  if (!prefab.isStatic) {
    prefab.hasGravity = params.hasGravity;
    prefab.density = params.density;
    prefab.mass = params.mass;
    prefab.centerOfMass = params.centerOfMass;
    prefab.momentOfInertia = params.momentOfInertia;
  }

  MOCHI_LOG("Exported rigid actor '%s'", prefab.name.c_str());
  return prefab;
}

// Actors at rest omit their soft or shell displacements and joint pose.
[[nodiscard]] static std::optional<DynamicArray<real>> NonZeroOrNullopt(Span<real const> values) {
  if (std::ranges::all_of(values, [](real v) { return v == 0_r; })) {
    return std::nullopt;
  }
  return DynamicArray<real>(values.begin(), values.end());
}

static SoftActorPrefab ExportSoftActor(
    Actor const* actor,
    entt::registry const& registry,
    entt::entity entity,
    std::unordered_map<Shape const*, DynamicString>& shapeCache,
    std::unordered_map<entt::entity, DynamicString> const& exportActorNames,
    std::unordered_map<std::string, int>& usedFileNames,
    std::string_view assetsDir,
    std::string_view relativePrefix,
    bool exportCurrentPose,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  SoftActorPrefab prefab;

  // Look up pre-assigned name from the map
  auto it = exportActorNames.find(entity);
  MOCHI_ERROR_IF(it == exportActorNames.end(), error, "Actor name not found in export map");
  MOCHI_ERROR_RETURN(error, {});
  prefab.name = it->second;
  prefab.layer = actor->GetContactLayer();

  // Transform
  auto transform = actor->GetRootTransform();
  prefab.translation = transform.GetTranslation();
  prefab.rotation = transform.GetRotation();
  prefab.scale = Real3{1_r, 1_r, 1_r}; // Default scale

  // Generate shape file paths
  auto [relativePath, fullShapePath] =
      GenerateShapeFilePaths(prefab.name, "soft", relativePrefix, assetsDir, usedFileNames);

  // Save mesh data from the actor
  DynamicString shapeFile =
      SaveActorMeshToFile(actor, fullShapePath.string(), relativePath, shapeCache, error);
  MOCHI_ERROR_IF(shapeFile.empty(), error, "Soft actor does not have a supported mesh shape.");
  MOCHI_ERROR_RETURN(error, {});

  // Export path to mesh
  prefab.shapeFile = shapeFile;

  // Physics properties - query ECS tags
  prefab.hasGravity = ecs::Has<TagUseGravity>(registry, entity);
  prefab.hasInertia = ecs::Has<TagUseInertia>(registry, entity);
  prefab.hasStress = ecs::Has<TagUseStress>(registry, entity);

  if (auto const* recentering = ecs::TryGet<CRecenteringParams const>(registry, entity)) {
    prefab.useRecentering = recentering->useRecentering;
  } else {
    prefab.useRecentering = false;
  }

  // Export collider type from ECS
  if (auto const* colliderInfo = ecs::TryGet<CColliderInfo const>(registry, entity)) {
    prefab.colliderType = colliderInfo->type;
  }

  // Export boundary element type
  MOCHI_ASSERT(
      ecs::Has<CSoftExportParams>(registry, entity), "Missing CSoftExportParams on a soft actor.");
  prefab.boundaryElementType =
      ecs::Get<CSoftExportParams const>(registry, entity).boundaryElementType;
  prefab.useContactSkin = ecs::Has<TagUseDeformableContactSkin>(registry, entity);

  // Export physics properties
  prefab.contact = actor->GetContactParams(error);

  // Export material properties
  prefab.material = actor->GetSoftMaterialParams(error);
  MOCHI_ERROR_RETURN(error, {});

  // Read the Default layer rather than Actor::GetDisplacements, which for nested soft actors
  // includes skinning. The Default layer is what SetDisplacements writes on load. The exported mesh
  // is the runtime rest shape with an identity model transform, so its model space is the actor's
  // local frame and the displacements need no remapping. ROM actors recompute displacements from
  // their reduced state, so they are skipped.
  if (exportCurrentPose && !ecs::Has<TagRomActor>(registry, entity)) {
    using ElasticDisplacement =
        CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Default>;
    prefab.nodeDisplacements = NonZeroOrNullopt(
        MakeConstSpan(ecs::Get<ElasticDisplacement const>(registry, entity).value));
  }

  MOCHI_LOG("Exported soft actor '%s'", prefab.name.c_str());
  return prefab;
}

// The current rod pose (see Actor::GetRodPose), or nullopt if the rod is at rest. The exported
// shape is the runtime rest shape with an identity model transform, so the actor-local pose needs
// no remapping.
[[nodiscard]] static std::optional<prefab::RodPose> ExportRodPose(
    entt::registry const& registry,
    entt::entity entity) {
  auto const& pose = ecs::Get<CRodPose<TimeStep::Current> const>(registry, entity).value;
  auto const& restAxes = ecs::Get<CReferenceElementFrameAxes const>(registry, entity).axes;
  prefab::RodPose snapshot;
  for (Real4 const& d : Unflatten<Real4 const>(pose.displacements.GetConstSpan())) {
    for (int i = 0; i < kSpaceDim3; ++i) {
      snapshot.nodeDisplacements.push_back(d[i]);
    }
  }
  bool const isAtRest =
      std::ranges::all_of(snapshot.nodeDisplacements, [](real v) { return v == 0_r; }) &&
      std::ranges::equal(pose.frameAxes, restAxes);
  if (isAtRest) {
    return std::nullopt;
  }
  Span<real const> const axes = Flatten(MakeConstSpan(pose.frameAxes));
  snapshot.elementFrameAxes.assign(axes.begin(), axes.end());
  return snapshot;
}

// Rods are exported at the current root transform, with their current pose if exportCurrentPose.
static RodActorPrefab ExportRodActor(
    Actor const* actor,
    entt::registry const& registry,
    entt::entity entity,
    std::unordered_map<Shape const*, DynamicString>& shapeCache,
    std::unordered_map<entt::entity, DynamicString> const& exportActorNames,
    std::unordered_map<std::string, int>& usedFileNames,
    std::string_view assetsDir,
    std::string_view relativePrefix,
    bool exportCurrentPose,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  RodActorPrefab prefab;

  auto it = exportActorNames.find(entity);
  MOCHI_ERROR_IF(it == exportActorNames.end(), error, "Actor name not found in export map");
  MOCHI_ERROR_RETURN(error, {});
  prefab.name = it->second;
  prefab.layer = actor->GetContactLayer();

  auto const transform = actor->GetRootTransform();
  prefab.translation = transform.GetTranslation();
  prefab.rotation = transform.GetRotation();

  auto [relativePath, fullShapePath] =
      GenerateShapeFilePaths(prefab.name, "rod", relativePrefix, assetsDir, usedFileNames);
  prefab.shapeFile =
      SaveActorMeshToFile(actor, fullShapePath.string(), relativePath, shapeCache, error);
  MOCHI_ERROR_RETURN(error, {});

  prefab.hasGravity = ecs::Has<TagUseGravity>(registry, entity);
  prefab.useContactSkin = ecs::Has<TagUseDeformableContactSkin>(registry, entity);
  prefab.colliderType = ecs::Get<CColliderInfo const>(registry, entity).type;
  if (auto const* pointCloud = ecs::TryGet<CPointCloudColliderParams const>(registry, entity)) {
    prefab.pointCloudCollider = static_cast<PointCloudColliderParams const&>(*pointCloud);
  }
  prefab.material =
      static_cast<RodMaterialParams const&>(ecs::Get<CRodMaterialParams const>(registry, entity));
  prefab.contact = actor->GetContactParams(error);
  MOCHI_ERROR_RETURN(error, {});
  auto const& exportParams = ecs::Get<CRodExportParams const>(registry, entity);
  prefab.contactElementType = exportParams.contactElementType;
  prefab.contactSkinElementType = exportParams.contactSkinElementType;
  if (exportCurrentPose) {
    prefab.pose = ExportRodPose(registry, entity);
  }

  MOCHI_LOG("Exported rod actor '%s'", prefab.name.c_str());
  return prefab;
}

// Shells are exported at the current root transform, with their current node displacements if
// exportCurrentPose.
static ShellActorPrefab ExportShellActor(
    Actor const* actor,
    entt::registry const& registry,
    entt::entity entity,
    std::unordered_map<Shape const*, DynamicString>& shapeCache,
    std::unordered_map<entt::entity, DynamicString> const& exportActorNames,
    std::unordered_map<std::string, int>& usedFileNames,
    std::string_view assetsDir,
    std::string_view relativePrefix,
    bool exportCurrentPose,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  ShellActorPrefab prefab;

  auto it = exportActorNames.find(entity);
  MOCHI_ERROR_IF(it == exportActorNames.end(), error, "Actor name not found in export map");
  MOCHI_ERROR_RETURN(error, {});
  prefab.name = it->second;
  prefab.layer = actor->GetContactLayer();

  auto const transform = actor->GetRootTransform();
  prefab.translation = transform.GetTranslation();
  prefab.rotation = transform.GetRotation();

  auto [relativePath, fullShapePath] =
      GenerateShapeFilePaths(prefab.name, "shell", relativePrefix, assetsDir, usedFileNames);
  prefab.shapeFile =
      SaveActorMeshToFile(actor, fullShapePath.string(), relativePath, shapeCache, error);
  MOCHI_ERROR_RETURN(error, {});

  prefab.hasGravity = ecs::Has<TagUseGravity>(registry, entity);
  prefab.useContactSkin = ecs::Has<TagUseDeformableContactSkin>(registry, entity);
  prefab.colliderType = ecs::Get<CColliderInfo const>(registry, entity).type;
  if (auto const* pointCloud = ecs::TryGet<CPointCloudColliderParams const>(registry, entity)) {
    prefab.pointCloudCollider = static_cast<PointCloudColliderParams const&>(*pointCloud);
  }
  prefab.material = static_cast<ShellMaterialParams const&>(
      ecs::Get<CShellMaterialParams const>(registry, entity));
  prefab.contact = actor->GetContactParams(error);
  MOCHI_ERROR_RETURN(error, {});
  prefab.contactElementType =
      ecs::Get<CShellExportParams const>(registry, entity).contactElementType;
  // The exported mesh is the runtime rest shape with an identity model transform, so the
  // actor-local displacements need no remapping.
  if (exportCurrentPose) {
    prefab.nodeDisplacements = NonZeroOrNullopt(actor->GetDisplacements(error));
    MOCHI_ERROR_RETURN(error, {});
  }

  MOCHI_LOG("Exported shell actor '%s'", prefab.name.c_str());
  return prefab;
}

// Helper function to export contact filter settings from the scene
static std::optional<ContactFilter> ExportContactFilter(
    entt::registry const& registry,
    std::unordered_map<entt::entity, DynamicString> const& exportedActorNames,
    ScenePrefab const& prefab,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  ContactFilter contactFilter;
  contactFilter.actorContactAsymmetric = DynamicArray<ActorContactEntry>{};
  contactFilter.actorContactSymmetric = DynamicArray<ActorContactEntry>{};
  contactFilter.layerContactAsymmetric = DynamicArray<LayerContactEntry>{};
  contactFilter.layerContactSymmetric = DynamicArray<LayerContactEntry>{};

  // Access the contact filter data from the registry
  auto const& contactTable = registry.ctx<CContactFilterTable const>();

  // Build reverse map: ContactLayerId -> layer name
  std::unordered_map<ContactLayerId, DynamicString> layerIdToName;
  for (auto const& [name, id] : contactTable.layerNameToId) {
    layerIdToName[id] = name;
  }

  // Directly iterate over disabled layer pairs
  for (auto const& [layerAId, layerBId] : contactTable.layersWithNoContact) {
    // Look up layer names
    auto itA = layerIdToName.find(layerAId);
    auto itB = layerIdToName.find(layerBId);
    MOCHI_ASSERT(
        itA != layerIdToName.end() && itB != layerIdToName.end(),
        "Layer IDs should be in layerIdToName");
    auto const& nameA = itA->second;
    auto const& nameB = itB->second;

    // Check if reverse pair also disabled to determine symmetry
    if (contactTable.layersWithNoContact.contains({layerBId, layerAId})) {
      // Both directions disabled - export as symmetric, only when A <= B to avoid duplicates
      if (layerAId <= layerBId) {
        LayerContactEntry entry;
        entry.enable = false;
        entry.layers = {nameA, nameB};
        CanonicalizePair(entry.layers[0], entry.layers[1]);
        contactFilter.layerContactSymmetric->push_back(entry);
      }
    } else {
      // Only one direction disabled - export as asymmetric
      LayerContactEntry entry;
      entry.enable = false;
      entry.layers = {nameA, nameB};
      contactFilter.layerContactAsymmetric->push_back(entry);
    }
  }

  // Actor entry for a pair of exported actors, or nothing if one is not exported (e.g. excluded via
  // ExportParams::excludeActors).
  auto makeActorEntry = [&](entt::entity entityA,
                            entt::entity entityB,
                            bool enable) -> std::optional<ActorContactEntry> {
    auto itA = exportedActorNames.find(entityA);
    auto itB = exportedActorNames.find(entityB);
    if (itA == exportedActorNames.end() || itB == exportedActorNames.end()) {
      return std::nullopt;
    }
    ActorContactEntry entry;
    entry.enable = enable;
    entry.actors = {itA->second, itB->second};
    if (actor::CanOwnNestedActors(ecs::Get<CActorInfo const>(registry, entityA).type) ||
        actor::CanOwnNestedActors(ecs::Get<CActorInfo const>(registry, entityB).type)) {
      // Each exported entry represents one concrete pair. Prevent a parent name from expanding to
      // additional pairs when the exported prefab is loaded.
      entry.includeNestedActors = false;
    }
    return entry;
  };

  // Articulated actors disable contact between some of their actors at creation (see
  // articulated::compound::CollectDefaultNoContactPairs). Do not export the defaults of the
  // exported actors, which loading the prefab applies.
  std::unordered_map<std::string_view, ArticulatedActorPrefab const*> exportedArticulated;
  for (auto const& actor : prefab.actors.articulated) {
    exportedArticulated.emplace(actor.name, &actor);
  }
  for (auto const& actor : prefab.actors.softSkinned) {
    exportedArticulated.emplace(actor.skeletonParams.name, &actor.skeletonParams);
  }
  DynamicArray<std::pair<entt::entity, entt::entity>> defaultPairs;
  for (entt::entity const e : registry.view<TagArticulatedActor const>()) {
    if (auto const name = exportedActorNames.find(e); name != exportedActorNames.end()) {
      auto const actor = exportedArticulated.find(name->second);
      MOCHI_ASSERT_VERBOSE(
          actor != exportedArticulated.end(), "Exported articulated actor not found.");
      auto const& exportedLinks = actor->second->links;
      DynamicArray<bool> linkHasShape(exportedLinks.size());
      for (int i = 0; i < isize(exportedLinks); ++i) {
        linkHasShape[i] = !exportedLinks[i].shapeFile.empty();
      }
      defaultPairs.append(
          articulated::compound::CollectDefaultNoContactPairs(registry, e, linkHasShape));
    }
  }
  std::unordered_set<CContactFilterTable::EntityPair, CContactFilterTable::EntityPairHash>
      defaultPairSet;
  for (auto const& [entityA, entityB] : defaultPairs) {
    defaultPairSet.insert({entityA, entityB});
    defaultPairSet.insert({entityB, entityA});
  }

  // Directly iterate over disabled entity pairs
  for (auto const& [entityA, entityB] : contactTable.entitiesWithNoContact) {
    if (defaultPairSet.contains({entityA, entityB})) {
      continue;
    }
    auto entry = makeActorEntry(entityA, entityB, /*enable*/ false);
    if (!entry) {
      continue;
    }

    // Check if reverse pair also disabled to determine symmetry
    if (contactTable.entitiesWithNoContact.contains({entityB, entityA})) {
      // Both directions disabled - export as symmetric, only when A <= B to avoid duplicates
      if (entityA <= entityB) {
        CanonicalizePair(entry->actors[0], entry->actors[1]);
        contactFilter.actorContactSymmetric->push_back(*entry);
      }
    } else {
      // Only one direction disabled - export as asymmetric
      contactFilter.actorContactAsymmetric->push_back(*entry);
    }
  }

  // Export the default pairs whose contact was enabled after creation
  for (auto const& [entityA, entityB] : defaultPairs) {
    bool const enabledAB = !contactTable.entitiesWithNoContact.contains({entityA, entityB});
    bool const enabledBA = !contactTable.entitiesWithNoContact.contains({entityB, entityA});
    if (enabledAB && enabledBA) {
      if (auto entry = makeActorEntry(entityA, entityB, /*enable*/ true)) {
        CanonicalizePair(entry->actors[0], entry->actors[1]);
        contactFilter.actorContactSymmetric->push_back(*entry);
      }
    } else if (enabledAB || enabledBA) {
      if (auto entry = enabledAB ? makeActorEntry(entityA, entityB, /*enable*/ true)
                                 : makeActorEntry(entityB, entityA, /*enable*/ true)) {
        contactFilter.actorContactAsymmetric->push_back(*entry);
      }
    }
  }

  std::ranges::sort(*contactFilter.actorContactAsymmetric, {}, [](ActorContactEntry const& entry) {
    return std::pair<std::string_view, std::string_view>{entry.actors[0], entry.actors[1]};
  });
  std::ranges::sort(*contactFilter.actorContactSymmetric, {}, [](ActorContactEntry const& entry) {
    return std::pair<std::string_view, std::string_view>{entry.actors[0], entry.actors[1]};
  });
  std::ranges::sort(*contactFilter.layerContactAsymmetric, {}, [](LayerContactEntry const& entry) {
    return std::pair<std::string_view, std::string_view>{entry.layers[0], entry.layers[1]};
  });
  std::ranges::sort(*contactFilter.layerContactSymmetric, {}, [](LayerContactEntry const& entry) {
    return std::pair<std::string_view, std::string_view>{entry.layers[0], entry.layers[1]};
  });

  // Prune empty optional arrays
  if (contactFilter.actorContactAsymmetric->empty()) {
    contactFilter.actorContactAsymmetric = std::nullopt;
  }
  if (contactFilter.actorContactSymmetric->empty()) {
    contactFilter.actorContactSymmetric = std::nullopt;
  }
  if (contactFilter.layerContactAsymmetric->empty()) {
    contactFilter.layerContactAsymmetric = std::nullopt;
  }
  if (contactFilter.layerContactSymmetric->empty()) {
    contactFilter.layerContactSymmetric = std::nullopt;
  }

  return contactFilter;
}

static std::optional<DynamicArray<ContactPairParamsOverrideEntry>> ExportContactPairParamsOverrides(
    entt::registry const& registry,
    std::unordered_map<entt::entity, DynamicString> const& exportedActorNames) {
  DynamicArray<ContactPairParamsOverrideEntry> entries;
  auto const& table = registry.ctx<CContactPairParamsOverrideTable const>();
  entries.reserve(table.GetRecords().size());

  for (auto const& [entities, paramsOverride] : table.GetRecords()) {
    auto const exportedNameA = exportedActorNames.find(entities.first);
    auto const exportedNameB = exportedActorNames.find(entities.second);
    if (exportedNameA == exportedActorNames.end() || exportedNameB == exportedActorNames.end()) {
      continue;
    }

    ContactPairParamsOverrideEntry entry;
    entry.actors = {exportedNameA->second, exportedNameB->second};
    // Runtime pairs are unordered. Canonicalize by exported name, then sort the unordered table's
    // entries so semantically identical scenes produce deterministic prefab JSON.
    CanonicalizePair(entry.actors[0], entry.actors[1]);
    entry.paramsOverride = paramsOverride;
    entries.push_back(std::move(entry));
  }

  std::ranges::sort(entries, {}, [](ContactPairParamsOverrideEntry const& entry) {
    return std::pair<std::string_view, std::string_view>{entry.actors[0], entry.actors[1]};
  });
  if (entries.empty()) {
    return std::nullopt;
  }
  return entries;
}

static ArticulatedActorPrefab ExportArticulatedActorImpl(
    Actor const* actor,
    entt::registry const& registry,
    entt::entity entity,
    std::unordered_map<Shape const*, DynamicString>& shapeCache,
    std::unordered_map<entt::entity, DynamicString> const& exportActorNames,
    std::unordered_map<std::string, int>& usedFileNames,
    std::string_view assetsDir,
    std::string_view relativePrefix,
    bool exportCurrentPose,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ASSERT(actor != nullptr);

  // Look up pre-assigned name from the map
  auto it = exportActorNames.find(entity);
  MOCHI_ERROR_IF(it == exportActorNames.end(), error, "Actor name not found in export map");
  MOCHI_ERROR_RETURN(error, {});
  DynamicString const& actorName = it->second;

  // Get the articulated shape info and nested link actors
  auto artInfo = actor->GetArticulatedShapeInfo(error);
  auto linkActorHandles = actor->GetNestedLinkActors(error);
  MOCHI_ERROR_RETURN(error, {});

  int const numLinks = isize(linkActorHandles);
  int const numJointsAndCycles = isize(artInfo.jointTypes);
  int const numCycles = isize(artInfo.cycles);
  int const numJoints = numJointsAndCycles - numCycles;

  // More required components
  auto const& inertiaParams = ecs::Get<CArticulatedInertiaParams const>(registry, entity);
  auto const& frictionParams = ecs::Get<CArticulatedJointFrictionParams const>(registry, entity);
  auto const* jointLimitConstraints = ecs::TryGet<CArticulatedJointLimits const>(registry, entity);
  auto const* cycleConstraints =
      ecs::TryGet<CArticulatedCycleJoints const>(registry, entity); // Required if there are cycles
  MOCHI_ERROR_IF(
      !jointLimitConstraints || (numCycles && !cycleConstraints),
      error,
      "Missing internal component. Cannot export without it.");
  MOCHI_ERROR_RETURN(error, {});

  // Array size sanity checks
  MOCHI_ERROR_IF(numLinks != numJoints, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(artInfo.rootFromLinksAtRest) != numLinks, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(artInfo.linkNames) != numLinks, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(artInfo.parents) != numLinks, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(artInfo.jointAxes) != numJointsAndCycles, error, "Array size mismatch");
  MOCHI_ERROR_IF(
      isize(artInfo.jointFromChildLink) != numJointsAndCycles, error, "Array size mismatch");
  MOCHI_ERROR_IF(
      isize(artInfo.parentLinkFromJoint) != numJointsAndCycles, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(artInfo.jointMinLimits) != numJointsAndCycles, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(artInfo.jointMaxLimits) != numJointsAndCycles, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(artInfo.jointNames) != numJointsAndCycles, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(inertiaParams) != numJointsAndCycles, error, "Array size mismatch");
  MOCHI_ERROR_IF(isize(frictionParams) != numJointsAndCycles, error, "Array size mismatch");
  MOCHI_ERROR_IF(
      numCycles != 0 && numCycles != isize(*cycleConstraints), error, "Array size mismatch");
  MOCHI_ERROR_RETURN(error, {});

  Scene const* scene = actor->GetScene();

  // Links
  DynamicArray<ArticulatedLinkPrefab> links(numLinks);
  for (int i = 0; i < numLinks; ++i) {
    Actor const* linkActor = scene->GetActor(linkActorHandles[i]);
    MOCHI_ASSERT(linkActor != nullptr, "GetNestedLinkActors should not give us invalid handles");
    auto linkEntity = GetEntity(registry, linkActorHandles[i], ErrorAssert{});
    auto rigidParams = ExtractRigidActorParamsHelper(linkActor, registry, linkEntity);
    MOCHI_ASSERT(!artInfo.linkNames[i].empty(), "Articulated link names must be non-empty.");

    // Export the link shape (if any)
    DynamicString linkShapeFilePath;
    if (!linkActor->GetSurfaceMesh().IsEmpty()) {
      auto linkFileBaseName =
          DynamicString(Format("%s_%s", actorName.c_str(), artInfo.linkNames[i].c_str()));
      auto [linkRelativePath, linkFullPath] =
          GenerateShapeFilePaths(linkFileBaseName, "", relativePrefix, assetsDir, usedFileNames);
      linkShapeFilePath = SaveActorMeshToFile(
          linkActor, linkFullPath.string(), linkRelativePath, shapeCache, error);
      MOCHI_ERROR_RETURN(error, {});
    }

    // Fill out ArticulatedLinkParams
    auto& link = links[i];
    link.name = artInfo.linkNames[i];
    link.parentLink = artInfo.parents[i];
    link.parentJointFromLink = artInfo.jointFromChildLink[i];
    link.shapeFile = std::move(linkShapeFilePath);
    link.layer = std::move(rigidParams.layer);
    link.colliderType = rigidParams.colliderType;
    link.contact = rigidParams.contact;
    link.hasGravity = rigidParams.hasGravity;
    link.density = rigidParams.density;
    link.mass = rigidParams.mass;
    link.centerOfMass = rigidParams.centerOfMass;
    link.momentOfInertia = rigidParams.momentOfInertia;
    link.boundaryElementType = rigidParams.boundaryElementType;
    link.boundarySubsampling = rigidParams.boundarySubsampling;

    // Apply automatic fixups to the base class (ArticulatedLinkParams)
    AutoCorrect(link, error);
    MOCHI_ERROR_RETURN(error, {});
  }

  // Joints
  DynamicArray<ArticulatedJointPrefab> joints(numJoints);
  for (int i = 0; i < numJoints; ++i) {
    auto& joint = joints[i];
    joint.name = artInfo.jointNames[i];
    joint.type = artInfo.jointTypes[i];
    joint.parentLinkFromJoint = artInfo.parentLinkFromJoint[i];
    joint.axis = artInfo.jointAxes[i];

    joint.friction = frictionParams[i];
    if (inertiaParams[i] != 0_r) {
      joint.inertia = inertiaParams[i];
    }

    if (artInfo.jointMinLimits[i] != -kInf3) {
      joint.minLimit = artInfo.jointMinLimits[i];
    }

    if (artInfo.jointMaxLimits[i] != kInf3) {
      joint.maxLimit = artInfo.jointMaxLimits[i];
    }
  }

  // Get stiffness and damping from the limit constraints (if any)
  for (auto const* constraint : *jointLimitConstraints) {
    MOCHI_ASSERT(constraint != nullptr, "List should not contain null pointers");
    auto constraintEntity = GetEntity(registry, constraint->GetHandle(), ErrorAssert{});
    auto const* data3d =
        ecs::TryGet<CConstraintData<ConstraintType::Articulated3dRotationRange> const>(
            registry, constraintEntity);
    auto const* data1d =
        ecs::TryGet<CConstraintData<ConstraintType::ArticulatedSingleDofRange> const>(
            registry, constraintEntity);
    if (!data3d && !data1d) {
      continue; // Skip non-articulated-joint constraints (e.g. cycle joint rotation range)
    }
    int const jointIdx = data3d ? data3d->jointIdx : data1d->jointIdx;
    MOCHI_ASSERT(jointIdx < numJoints, "Invalid joint index");

    joints[jointIdx].limitStiffness = constraint->GetStiffness();
    joints[jointIdx].limitDamping = constraint->GetDamping();
  }

  // Apply automatic fixups to the base class (ArticulatedJointParams)
  for (auto& joint : joints) {
    AutoCorrect(joint, error);
    MOCHI_ERROR_RETURN(error, {});
  }

  // Cycles
  DynamicArray<ArticulatedCycleJointParams> cycles(numCycles);
  for (int i = 0; i < numCycles; ++i) {
    auto const* constraint = scene->GetConstraint((*cycleConstraints)[i]);
    MOCHI_ERROR_IF(!constraint, error, "Cycle joint constraint not found");
    MOCHI_ERROR_RETURN(error, {});
    cycles[i].parentLink = artInfo.cycles[i].parent;
    cycles[i].childLink = artInfo.cycles[i].child;
    cycles[i].jointFromChildLink = artInfo.jointFromChildLink[numLinks + i];
    cycles[i].stiffness = constraint->GetStiffness();

    // Apply automatic fixups
    AutoCorrect(cycles[i], error);
    MOCHI_ERROR_RETURN(error, {});
  }

  // Skin
  std::optional<ArticulatedSkinPrefab> skin;
  if (!actor->GetSurfaceMesh().IsEmpty()) {
    auto skinFileBaseName = DynamicString(Format("%s_skin", actorName.c_str()));
    auto [skinRelativePath, skinFullPath] =
        GenerateShapeFilePaths(skinFileBaseName, "", relativePrefix, assetsDir, usedFileNames);
    DynamicString skinShapeFile =
        SaveActorMeshToFile(actor, skinFullPath.string(), skinRelativePath, shapeCache, error);
    MOCHI_ERROR_RETURN(error, {});

    ArticulatedSkinPrefab skinPrefab;
    skinPrefab.shapeFile = std::move(skinShapeFile);

    // Recover skin contact params from the ECS (stored on the articulated actor entity)
    skinPrefab.layer = actor->GetContactLayer();
    skinPrefab.contact = actor->GetContactParams(error);
    MOCHI_ERROR_RETURN(error, {});

    // Recover boundary params from the export component (stored during creation via the New API)
    auto const* skinExportParams =
        ecs::TryGet<CArticulatedSkinExportParams const>(registry, entity);
    if (skinExportParams) {
      skinPrefab.boundaryElementType = skinExportParams->boundaryElementType;
      skinPrefab.boundarySubsampling = skinExportParams->boundarySubsampling;
      skinPrefab.nonCollidingLinks = skinExportParams->nonCollidingLinks;
    }

    skin = std::move(skinPrefab);
  }

  // Put it all together
  ArticulatedActorPrefab prefabActor;
  prefabActor.name = actorName;
  auto const rootTransform = actor->GetRootTransform();
  prefabActor.translation = rootTransform.GetTranslation();
  prefabActor.rotation = Normalize(rootTransform.GetRotation());
  prefabActor.cycles = std::move(cycles);
  prefabActor.joints = std::move(joints);
  prefabActor.links = std::move(links);
  prefabActor.skin = std::move(skin);

  // The root transform is the fixed base frame, so the joint pose (including any free root joint)
  // fully describes the current configuration. Joint velocities are not exported.
  if (exportCurrentPose) {
    DynamicArray<real> pose;
    pose.resize_noinit(actor->GetNumDofs());
    actor->GetArticulatedPose(pose, error);
    MOCHI_ERROR_RETURN(error, {});
    prefabActor.jointPose = NonZeroOrNullopt(pose);
  }

  MOCHI_LOG("Exported articulated actor '%s'", prefabActor.name.c_str());

  return prefabActor;
}

static SoftSkinnedActorPrefab ExportSoftSkinnedActor(
    Actor const* actor,
    entt::registry const& registry,
    entt::entity entity,
    std::unordered_map<Shape const*, DynamicString>& shapeCache,
    std::unordered_map<entt::entity, DynamicString> const& exportActorNames,
    std::unordered_map<std::string, int>& usedFileNames,
    std::string_view assetsDir,
    std::string_view relativePrefix,
    bool exportCurrentPose,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  SoftSkinnedActorPrefab prefab;

  // Export the articulated skeleton - this is just the underlying articulated actor
  prefab.skeletonParams = ExportArticulatedActorImpl(
      actor,
      registry,
      entity,
      shapeCache,
      exportActorNames,
      usedFileNames,
      assetsDir,
      relativePrefix,
      exportCurrentPose,
      error);
  MOCHI_ERROR_RETURN(error, {});

  // Get nested soft actors to export
  auto nestedSoftActors = actor->GetNestedSoftActors(error);
  MOCHI_ERROR_RETURN(error, {});

  // The posed terms are the skeleton's, so all its nested soft actors share them.
  MOCHI_ASSERT_VERBOSE(!nestedSoftActors.empty(), "Expected at least one nested soft actor.");
  auto const& posedTerms = ecs::Get<CSkinnedEnergy const>(
      registry, GetEntity(registry, nestedSoftActors[0], ErrorAssert{}));
  prefab.hasGravity = posedTerms.gravity;
  prefab.hasInertia = posedTerms.inertia;
  prefab.hasStress = posedTerms.stress;

  // Export each nested soft actor
  prefab.softParams.reserve(nestedSoftActors.size());
  for (auto softHandle : nestedSoftActors) {
    Actor const* softActor = actor->GetScene()->GetActor(softHandle);
    auto softEntity = GetEntity(registry, softHandle, ErrorAssert{});
    auto softPrefab = ExportSoftActor(
        softActor,
        registry,
        softEntity,
        shapeCache,
        exportActorNames,
        usedFileNames,
        assetsDir,
        relativePrefix,
        exportCurrentPose,
        error);
    MOCHI_ERROR_RETURN(error, {});

    // During loading the parent name is prepended again, so store only the effective local name.
    softPrefab.name = GetNestedActorLocalName(softPrefab.name);
    MOCHI_ASSERT(!softPrefab.name.empty(), "Nested soft local name must be non-empty.");

    // Nested soft actors cannot use recentering or unposed gravity.
    softPrefab.useRecentering = false;
    softPrefab.hasGravity = false;

    // ExportSoftActor's flags also count the posed terms.
    auto const& skinnedEnergy = ecs::Get<CSkinnedEnergy const>(registry, softEntity);
    MOCHI_ASSERT_VERBOSE(
        skinnedEnergy.gravity == posedTerms.gravity &&
            skinnedEnergy.inertia == posedTerms.inertia &&
            skinnedEnergy.stress == posedTerms.stress,
        "All nested soft actors must share the posed terms.");
    softPrefab.hasInertia &= !skinnedEnergy.inertia;
    softPrefab.hasStress &= !skinnedEnergy.stress;

    prefab.softParams.push_back(std::move(softPrefab));
  }

  // Determine enableCollidingLinks by checking if any link has TagUseContact
  auto linkActors = actor->GetNestedLinkActors(ErrorAssert{});
  prefab.enableCollidingLinks = false; // Default to false
  for (auto linkHandle : linkActors) {
    auto linkEntity = GetEntity(registry, linkHandle, ErrorAssert{});
    if (ecs::Has<TagUseContact>(registry, linkEntity)) {
      prefab.enableCollidingLinks = true;
      break; // At least one link has TagUseContact, so we're done
    }
  }

  // Recover soft attachment links from the nested soft actors. Either all or none are attached.
  // Only emit softAttachLinks when external attachments exist. For internally skinned soft-skinned
  // actors it must stay empty. The loader treats a non-empty softAttachLinks array as one link name
  // per soft actor, so unconditionally resizing it would serialize empty link names that fail to
  // resolve on re-import.
  if (ecs::Has<CSoftAttachmentLink>(
          registry, GetEntity(registry, nestedSoftActors[0], ErrorAssert{}))) {
    // Get articulated shape info to convert link indices to names
    auto artInfo = actor->GetArticulatedShapeInfo(error);
    MOCHI_ERROR_RETURN(error, {});

    // Convert from link indices back to link names for the prefab format
    prefab.softAttachLinks.reserve(nestedSoftActors.size());
    for (int softIndex = 0; softIndex < isize(nestedSoftActors); ++softIndex) {
      entt::entity const softEntity =
          GetEntity(registry, nestedSoftActors[softIndex], ErrorAssert{});
      int const linkIndex = ecs::Get<CSoftAttachmentLink const>(registry, softEntity).linkIndex;
      MOCHI_ASSERT(
          linkIndex >= 0 && linkIndex < isize(artInfo.linkNames),
          "Invalid link index %d for soft actor %d. Link indices should be validated during soft skinned actor creation.",
          linkIndex,
          softIndex);
      prefab.softAttachLinks.push_back(DynamicString(artInfo.linkNames[linkIndex]));
    }
  }

  return prefab;
}

// Creates the prefab export directory layout:
//   <outputDir>/<exportName>/
//   <outputDir>/<exportName>/generated_assets/
//
// Returns the (exportDir, assetsDir) pair. Sets `error` and returns empty paths on failure.
static std::pair<std::filesystem::path, std::filesystem::path> CreatePrefabExportDirectories(
    std::string_view outputDir,
    std::string_view exportName,
    Error& error) {
  std::filesystem::path const outputPath = std::filesystem::path(outputDir).lexically_normal();
  std::filesystem::path const exportDir = outputPath / exportName;
  std::filesystem::path const assetsDir = exportDir / "generated_assets";

  try {
    std::filesystem::create_directories(assetsDir);
  } catch (std::exception const& e) {
    MOCHI_LOG_ERROR("Failed to create export directories: %s", e.what());
    MOCHI_ERROR_SET(error, "Failed to create export directories");
    return {};
  }
  return {exportDir, assetsDir};
}

// Serializes `prefab` to <exportDir>/<exportName>.mochi_scene and logs the export directory.
static void WritePrefabToDisk(
    ScenePrefab const& prefab,
    std::filesystem::path const& exportDir,
    std::string_view exportName,
    Error& error) {
  std::filesystem::path const prefabFilePath =
      exportDir / (DynamicString(exportName) + ".mochi_scene");
  auto const json = SReflect::ToJsonString(prefab, true);
  WriteFile(prefabFilePath, json, error);
  if (error.IsOK()) {
    MOCHI_LOG("Export directory: %s", exportDir.string().c_str());
  }
}

// Dispatches a single actor to the appropriate type-specific exporter and appends the
// resulting prefab to `prefab`. Returns false (without setting `error`) when the actor type
// is unsupported, leaving the unsupported-type policy to the caller.
static bool ExportActorToPrefab(
    Actor const* actor,
    entt::registry const& registry,
    entt::entity entity,
    std::unordered_map<Shape const*, DynamicString>& shapeCache,
    std::unordered_map<entt::entity, DynamicString> const& exportActorNames,
    std::unordered_map<std::string, int>& usedFileNames,
    std::string_view assetsDir,
    std::string_view relativePrefix,
    bool exportCurrentPose,
    ScenePrefab& prefab,
    Error& error) {
  MOCHI_ERROR_RETURN(error, false);

  switch (actor->GetType()) {
    case ActorType::Rigid: {
      auto rigidPrefab = ExportRigidActor(
          actor,
          registry,
          entity,
          shapeCache,
          exportActorNames,
          usedFileNames,
          assetsDir,
          relativePrefix,
          error);
      MOCHI_ERROR_RETURN(error, false);
      prefab.actors.rigid.push_back(std::move(rigidPrefab));
      break;
    }
    case ActorType::Soft: {
      auto softPrefab = ExportSoftActor(
          actor,
          registry,
          entity,
          shapeCache,
          exportActorNames,
          usedFileNames,
          assetsDir,
          relativePrefix,
          exportCurrentPose,
          error);
      MOCHI_ERROR_RETURN(error, false);
      prefab.actors.soft.push_back(std::move(softPrefab));
      break;
    }
    case ActorType::Articulated: {
      // A soft skinned actor is an articulated actor that owns nested soft actors.
      auto nestedSoftActors = actor->GetNestedSoftActors(ErrorAssert{});
      if (!nestedSoftActors.empty()) {
        auto softSkinnedPrefab = ExportSoftSkinnedActor(
            actor,
            registry,
            entity,
            shapeCache,
            exportActorNames,
            usedFileNames,
            assetsDir,
            relativePrefix,
            exportCurrentPose,
            error);
        MOCHI_ERROR_RETURN(error, false);
        prefab.actors.softSkinned.push_back(std::move(softSkinnedPrefab));
      } else {
        auto articulatedPrefab = ExportArticulatedActorImpl(
            actor,
            registry,
            entity,
            shapeCache,
            exportActorNames,
            usedFileNames,
            assetsDir,
            relativePrefix,
            exportCurrentPose,
            error);
        MOCHI_ERROR_RETURN(error, false);
        prefab.actors.articulated.push_back(std::move(articulatedPrefab));
      }
      break;
    }
    case ActorType::Rod: {
      auto rodPrefab = ExportRodActor(
          actor,
          registry,
          entity,
          shapeCache,
          exportActorNames,
          usedFileNames,
          assetsDir,
          relativePrefix,
          exportCurrentPose,
          error);
      MOCHI_ERROR_RETURN(error, false);
      prefab.actors.rod.push_back(std::move(rodPrefab));
      break;
    }
    case ActorType::Shell: {
      auto shellPrefab = ExportShellActor(
          actor,
          registry,
          entity,
          shapeCache,
          exportActorNames,
          usedFileNames,
          assetsDir,
          relativePrefix,
          exportCurrentPose,
          error);
      MOCHI_ERROR_RETURN(error, false);
      prefab.actors.shell.push_back(std::move(shellPrefab));
      break;
    }
    case ActorType::None:
    case ActorType::Count:
      // Unsupported for prefab export.
      MOCHI_ASSERT_VERBOSE(
          !IsActorTypeSupportedForPrefabExport(actor->GetType()),
          "IsActorTypeSupportedForPrefabExport must match ExportActorToPrefab.");
      return false;
  }

  MOCHI_ASSERT_VERBOSE(
      IsActorTypeSupportedForPrefabExport(actor->GetType()),
      "IsActorTypeSupportedForPrefabExport must match ExportActorToPrefab.");
  return true;
}

void prefab::ExportScene(
    Scene const* scene,
    std::string_view exportName,
    std::string_view outputDir,
    ExportParams const& params,
    Error& error) {
  MOCHI_ERROR_IF(scene == nullptr, error, "Scene must not be null.");
  MOCHI_ERROR_RETURN(error);

  // Build exclusion set for O(1) lookup.
  std::unordered_set<ActorHandle> excludeSet(
      params.excludeActors.begin(), params.excludeActors.end());

  // Nested link/soft actors are exported through their top-level parent, so a nested handle cannot
  // be excluded on its own.
  for (auto handle : params.excludeActors) {
    Actor const* actor = scene->GetActor(handle);
    MOCHI_ERROR_IF(
        actor != nullptr && (actor->IsNestedLinkActor() || actor->IsNestedSoftActor()),
        error,
        "ExportParams::excludeActors does not support nested actor handles. Pass the top-level "
        "articulated or soft-skinned actor handle instead.");
    MOCHI_ERROR_RETURN(error);
  }

  // Track naming collisions across actors and exported asset files.
  std::unordered_set<std::string> usedActorNames;
  std::unordered_map<std::string, int> usedFileNames;

  // Get ECS registry
  auto const* sceneImpl = static_cast<SceneImpl const*>(scene);
  auto const& registry = sceneImpl->GetRegistry();
  std::unordered_map<entt::entity, DynamicString> exportActorNames;

  auto isExcluded = [&](Actor const* actor) {
    if (excludeSet.contains(actor->GetHandle())) {
      return true;
    }
    if (actor->IsNestedLinkActor()) {
      auto parent = actor->GetArticulatedActor(ErrorAssert{});
      if (excludeSet.contains(parent)) {
        return true;
      }
    }
    if (actor->IsNestedSoftActor()) {
      auto entity = GetEntity(registry, actor->GetHandle(), ErrorAssert{});
      MOCHI_ASSERT(ecs::Has<CSkinnedComposition>(registry, entity), "Missing skinned composition.");
      auto const& composition = ecs::Get<CSkinnedComposition const>(registry, entity);
      if (excludeSet.contains(composition.articulatedHandle)) {
        return true;
      }
    }
    return false;
  };

  auto buildExportNameBundle = [&](Actor const* actor,
                                   entt::entity entity,
                                   DynamicString const& exportActorName) {
    DynamicArray<ExportActorNameEntry> bundle;
    bundle.push_back({entity, exportActorName});

    if (actor->GetType() != ActorType::Articulated) {
      return bundle;
    }

    auto linkActors = actor->GetNestedLinkActors(ErrorAssert{});
    auto artInfo = actor->GetArticulatedShapeInfo(ErrorAssert{});
    MOCHI_ASSERT(
        isize(artInfo.linkNames) == isize(linkActors),
        "Articulated link name/actor count mismatch during prefab export.");
    // Creation guarantees nested local actor names are non-empty and unique within the parent.
    // Export keeps that invariant explicit because prefab actor references share this flat bundle.
    std::unordered_set<std::string> usedLocalNames;
    for (int i = 0; i < isize(artInfo.linkNames); ++i) {
      auto linkEntity = GetEntity(registry, linkActors[i], ErrorAssert{});

      MOCHI_ASSERT(!artInfo.linkNames[i].empty(), "Articulated link names must be non-empty.");
      [[maybe_unused]] bool const insertedLink =
          usedLocalNames.insert(std::string(artInfo.linkNames[i])).second;
      MOCHI_ASSERT(insertedLink, "Nested link actor local names must be unique.");
      bundle.push_back({linkEntity, MakeNestedActorName(exportActorName, artInfo.linkNames[i])});
    }

    auto softActors = actor->GetNestedSoftActors(ErrorAssert{});
    for (auto softHandle : softActors) {
      auto softEntity = GetEntity(registry, softHandle, ErrorAssert{});
      auto const* softActor = scene->GetActor(softHandle);
      MOCHI_ASSERT(softActor, "GetNestedSoftActors should provide valid handles.");

      DynamicString const localName = GetNestedActorLocalName(softActor->GetName());
      MOCHI_ASSERT(!localName.empty(), "Nested soft local name must be non-empty.");
      [[maybe_unused]] bool const insertedSoft =
          usedLocalNames.insert(std::string(localName)).second;
      MOCHI_ASSERT(insertedSoft, "Nested soft actor local names must be unique.");
      bundle.push_back({softEntity, MakeNestedActorName(exportActorName, localName)});
    }

    return bundle;
  };

  // Pre-assign unique names to all scene actors before export begins.
  scene->ForEachActor([&](Actor const* actor) {
    // Nested actors are exported through their parent actor. Skip them in the top-level pass so
    // they are not serialized as standalone actors or assigned names independent of the parent's
    // export name.
    if (isExcluded(actor) || actor->IsNestedLinkActor() || actor->IsNestedSoftActor() ||
        !IsActorTypeSupportedForPrefabExport(actor->GetType())) {
      return;
    }

    auto entity = GetEntity(registry, actor->GetHandle(), ErrorAssert{});
    DynamicString const baseName = GetActorBaseName(actor);

    // Parent and nested actor names share one flat namespace on import, so reserve the whole
    // hierarchy atomically for a candidate parent name before committing any of it. Try successive
    // suffixes until every name in the bundle is free. A free candidate always exists because
    // usedActorNames is finite and each suffix yields a distinct parent name.
    for (int suffix = 0;; ++suffix) {
      auto bundle = buildExportNameBundle(actor, entity, MakeNameCandidate(baseName, suffix));

      std::unordered_set<std::string> bundleNames;
      for (auto const& entry : bundle) {
        // buildExportNameBundle guarantees unique names within a bundle.
        [[maybe_unused]] bool const inserted = bundleNames.insert(std::string(entry.name)).second;
        MOCHI_ASSERT(inserted, "Prefab export generated duplicate actor name.");
      }

      // Retry with the next suffix if any name is already claimed by another actor.
      bool anyNameTaken = false;
      for (auto const& name : bundleNames) {
        if (usedActorNames.contains(name)) {
          anyNameTaken = true;
          break;
        }
      }
      if (anyNameTaken) {
        continue;
      }

      for (auto const& name : bundleNames) {
        usedActorNames.emplace(name);
      }
      for (auto& entry : bundle) {
        MOCHI_ASSERT(
            !exportActorNames.contains(entry.entity),
            "Prefab export generated duplicate actor entity.");
        exportActorNames.emplace(entry.entity, std::move(entry.name));
      }
      return;
    }
  });

  // Create export directories only after name assignment has succeeded, so a name error does not
  // leave stray output directories behind.
  auto const dirs = CreatePrefabExportDirectories(outputDir, exportName, error);
  MOCHI_ERROR_RETURN(error);
  auto const& exportDir = dirs.first;
  auto const& assetsDir = dirs.second;

  // Use prefab-relative paths
  DynamicString relativePrefix = "./generated_assets/";

  // Cache for mesh exports
  std::unordered_map<Shape const*, DynamicString> exportedShapeCache;

  ScenePrefab prefab;

  // Export scene settings
  SceneParams sceneParams;
  sceneParams.description = "Exported scene: " + DynamicString(scene->GetName());
  sceneParams.gravity = scene->GetGravity();
  sceneParams.solver = scene->GetSolverParams();
  prefab.scene = sceneParams;

  // Export all top-level actors.
  scene->ForEachActor([&](Actor const* actor) {
    if (!error.IsOK()) {
      return;
    }

    if (isExcluded(actor)) {
      return;
    }

    // Skip link actors - they are not top-level actors and will be handled
    // as part of their parent articulated actor
    if (actor->IsNestedLinkActor()) {
      return;
    }

    // Skip nested soft actors - they are not top-level actors and will be handled
    // as part of their parent soft skinned actor
    if (actor->IsNestedSoftActor()) {
      return;
    }

    auto entity = GetEntity(registry, actor->GetHandle(), ErrorAssert{});

    bool const handled = ExportActorToPrefab(
        actor,
        registry,
        entity,
        exportedShapeCache,
        exportActorNames,
        usedFileNames,
        assetsDir.string(),
        relativePrefix,
        params.exportCurrentPose,
        prefab,
        error);
    MOCHI_ERROR_RETURN(error);
    if (!handled) {
      MOCHI_LOG_WARNING("Skipping actor '%s' with unsupported type for export", actor->GetName());
    }
  });

  // TODO: Export constraints (iterate through scene constraints and convert to prefab format)
  // TODO: Export controllers (access articulated actor controllers)
  // TODO: Export implicit shapes (generate shape files for non-infinite shapes like
  // boxes/spheres)
  // TODO: Fix implicit shape friction inconsistencies (export friction params or generate
  // explicit geometry)

  MOCHI_ERROR_RETURN(error);

  // Sort all actor arrays alphabetically
  auto sortByName = [](auto& actorContainer) {
    std::ranges::sort(
        actorContainer, {}, &std::remove_reference_t<decltype(actorContainer[0])>::name);
  };

  sortByName(prefab.actors.rigid);
  sortByName(prefab.actors.soft);
  sortByName(prefab.actors.articulated);
  sortByName(prefab.actors.rod);
  sortByName(prefab.actors.shell);
  std::ranges::sort(prefab.actors.softSkinned, {}, [](auto const& a) -> auto const& {
    return a.skeletonParams.name;
  });

  // Export scene-level contact configuration after all actors are named.
  prefab.contactFilter = ExportContactFilter(registry, exportActorNames, prefab, error);
  MOCHI_ERROR_RETURN(error);
  prefab.contactPairParamsOverrides = ExportContactPairParamsOverrides(registry, exportActorNames);

  WritePrefabToDisk(prefab, exportDir, exportName, error);
}

void prefab::ExportActor(
    Actor const* actor,
    std::string_view exportName,
    std::string_view outputDir,
    ExportParams const& params,
    Error& error) {
  MOCHI_ERROR_IF(actor == nullptr, error, "Actor must not be null");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      actor->IsNestedLinkActor(), error, "ExportActor does not support nested link actors.");
  MOCHI_ERROR_IF(
      actor->IsNestedSoftActor(), error, "ExportActor does not support nested soft actors.");
  MOCHI_ERROR_RETURN(error);
  if (actor->GetType() == ActorType::Articulated) {
    auto const nestedSoftActors = actor->GetNestedSoftActors(ErrorAssert{});
    MOCHI_ERROR_IF(
        !nestedSoftActors.empty(),
        error,
        "ExportActor does not support soft-skinned actors. Use ExportScene instead.");
    MOCHI_ERROR_RETURN(error);
  }

  // Reject unsupported actor types before creating any output directory, so a failed export leaves
  // nothing on disk.
  MOCHI_ERROR_IF_NOT(
      IsActorTypeSupportedForPrefabExport(actor->GetType()),
      error,
      "Actor type is unsupported for prefab export.");
  MOCHI_ERROR_RETURN(error);

  auto const dirs = CreatePrefabExportDirectories(outputDir, exportName, error);
  MOCHI_ERROR_RETURN(error);
  auto const& exportDir = dirs.first;
  auto const& assetsDir = dirs.second;

  // Set up internal bookkeeping
  auto const* sceneImpl = assert_cast<SceneImpl const*>(actor->GetScene());
  auto const& registry = sceneImpl->GetRegistry();
  auto const entity = GetEntity(registry, actor->GetHandle(), ErrorAssert{});

  std::unordered_map<Shape const*, DynamicString> shapeCache;
  std::unordered_map<std::string, int> usedFileNames;
  std::unordered_map<entt::entity, DynamicString> exportActorNames;
  exportActorNames[entity] = DynamicString(exportName);
  DynamicString const relativePrefix = "./generated_assets/";

  // Build the prefab in memory (writes mesh files to disk as a side effect).
  ScenePrefab prefab;
  bool const handled = ExportActorToPrefab(
      actor,
      registry,
      entity,
      shapeCache,
      exportActorNames,
      usedFileNames,
      assetsDir.string(),
      relativePrefix,
      params.exportCurrentPose,
      prefab,
      error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ASSERT(handled, "ExportActor type support precheck must match ExportActorToPrefab.");

  WritePrefabToDisk(prefab, exportDir, exportName, error);
}
