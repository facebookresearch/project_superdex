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

#include "assets/mochi_model_asset.h"
#include "app/app.h"
#include "assets/asset_manager.h"
#include "editors/model_editor.h"
#include "rendering/blend_skin.h"
#include "ui/imgui_widgets.h" // HashStringToColor

#include <mochi_core/geometry/mesh_data.h>
#include <mochi_core/geometry/mesh_data_utils.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/string_utils.h>
#include <mochi_mesh/isosurface_reconstruction.h>
#include <mochi_physics/utils/mochi_model_utils.h>
#include <mochi_renderer/deformable_model_instance.h>
#include <mochi_renderer/mesh.h>
#include <mochi_renderer/model_geometry.h>
#include <mochi_renderer/resource_manager.h>
#include <mochi_renderer/utils.h>

#include <superdex_robotics/utils/file_utils.h>

#include <imgui_internal.h>

#include <filament/MaterialInstance.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>
#include <vector>

using namespace mochi_renderer;

namespace superdex::studio {

// Model data is loaded on Studio's main thread. Generations are never reused, even by a new asset
// at the path of an unloaded one.
static uint64_t NextDataGeneration() {
  static uint64_t generation = 0;
  return ++generation;
}

//--------------------------------------------------------------------------------------------------
// MOCHI MODEL ASSET
//--------------------------------------------------------------------------------------------------

std::unique_ptr<MochiModelAsset> MochiModelAsset::Create(
    std::string const& name,
    mochi::Path const& path,
    AssetManager* manager,
    ResourceManager& resourceManager) {
  auto asset = std::unique_ptr<MochiModelAsset>(
      new MochiModelAsset(name, path, AssetType::MochiModel, manager));
  mochi::ErrorLog error;
  asset->_modelData = mochi::model_utils::LoadFromFile(path.ToString(), error);
  MOCHI_ERROR_RETURN(error, nullptr);
  asset->_dataGeneration = NextDataGeneration();
  // Validate the model has usable render geometry (replaces the old RenderModel load check).
  RenderGeometry geometry;
  if (!BuildRenderGeometry(asset->_modelData, resourceManager.GetSpaceConverter(), geometry)) {
    MOCHI_LOG_ERROR("Failed to create MochiModelAsset: model has no usable render geometry.");
    return nullptr;
  }
  // Give each Mochi Model a stable, distinct color derived from its path (see HashStringToColor).
  std::string colorSeed = path.ToString();
  constexpr bool kDeriveColorFromFileHash = false;
  if (kDeriveColorFromFileHash) {
    // TODO: Currently disabled because it makes the asset change color in ModelEditor when the data
    // changes. Leaving code here for future reference since the alternate (path) below is not ideal
    // either.
    mochi::ErrorLog e;
    auto hash = superdex::robotics::HashGenericFile(path.ToString(), e);
    if (e.IsOK()) {
      colorSeed = hash;
    }
  }
  ImVec4 const color = HashStringToColor(colorSeed);
  asset->_color = {color.x, color.y, color.z};
  asset->_wireframeColor = WireframeColorForSurface(asset->_color);
  ImVec4 const sdfColor = HashStringToColor(colorSeed + std::string(kSdfSurfaceColorRole));
  asset->_sdfColor = {sdfColor.x, sdfColor.y, sdfColor.z};

  // Build the one and only render mesh; GetRenderModelInstance() hands out instances.
  if (!asset->InstallRenderGeometry(geometry, resourceManager)) {
    MOCHI_LOG_ERROR("Failed to create MochiModelAsset: could not build render mesh.");
    return nullptr;
  }
  return asset;
}

bool MochiModelAsset::BuildRenderGeometry(
    mochi::ModelData const& model,
    mochi::CoordinateSpaceConverter const* converter,
    RenderGeometry& out) {
  out.isPolyline = model.mesh && model.mesh->nodesPerElement == 2;
  if (out.isPolyline) {
    out.normals.clear();
    return BuildMochiPolylineGeometry(*model.mesh, converter, out.positions, out.indices);
  }
  out.isClosed = !model.mesh || model.mesh->nodesPerElement != 3 || IsWatertight(*model.mesh);
  return BuildMochiModelGeometry(model, converter, out.positions, out.normals, out.indices);
}

bool MochiModelAsset::InstallRenderGeometry(
    RenderGeometry const& geometry,
    ResourceManager& resourceManager) {
  auto const positions = mochi::MakeConstSpan(geometry.positions);
  auto const normals = mochi::MakeConstSpan(geometry.normals);
  auto const indices = mochi::MakeConstSpan(geometry.indices);
  _isClosed = geometry.isClosed;
  // A reload may switch between a polyline and a triangle model. The other kind's mesh is kept, so
  // its live instances stay valid (showing the old geometry) until their owners rebuild.
  if (geometry.isPolyline) {
    if (_polylineRenderModel) {
      return _polylineRenderModel->UpdateGeometry(positions, indices);
    }
    _polylineRenderModel = LineSegmentMesh::CreateLineSegmentMesh(
        resourceManager.GetEngine(),
        positions,
        indices,
        CreatePolylineMaterial(resourceManager, _color),
        /*isDynamic=*/true);
    return _polylineRenderModel != nullptr;
  }
  if (_renderModel) {
    _renderModel->SetBackfaceCulling(geometry.isClosed);
    return _renderModel->UpdateGeometry(positions, normals, indices);
  }
  _renderModel = WireframeMesh::CreateWireframeMesh(
      resourceManager.GetEngine(),
      positions,
      normals,
      indices,
      resourceManager.CreateWireframeMaterial(
          {_wireframeColor.x, _wireframeColor.y, _wireframeColor.z, 1.0f}),
      resourceManager.CreateFlatLitOpaqueMaterial(_color),
      geometry.isClosed,
      /*castShadows=*/true,
      /*isDynamic=*/true);
  return _renderModel != nullptr;
}

MochiModelAsset::~MochiModelAsset() = default;

std::shared_ptr<MaterialInstance> CreatePolylineMaterial(
    ResourceManager const& resourceManager,
    filament::math::float3 color,
    float opacity) {
  auto material =
      resourceManager.CreateUnlitSeeThroughMaterial({color.x, color.y, color.z, opacity});
  material->Get()->setDepthCulling(false);
  return material;
}

bool MochiModelAsset::IsPolyline() const {
  return _modelData.mesh && _modelData.mesh->nodesPerElement == 2;
}

bool MochiModelAsset::IsClosed() const {
  return _isClosed;
}

mochi::Span<mochi::real const> MochiModelAsset::GetElementFrameAxes() {
  using namespace mochi;
  if (!IsPolyline()) {
    return {};
  }
  ErrorLog error;
  ShapeHandle const shape = GetShape(Real3{1_r, 1_r, 1_r}, TransformRT::Identity(), error);
  return _manager->GetStudio()->GetMochiContext()->GetShapeElementFrameAxes(shape, error);
}

std::unique_ptr<SceneObject> MochiModelAsset::GetRenderModelInstance() const {
  if (IsPolyline()) {
    return _polylineRenderModel ? _polylineRenderModel->GetInstance() : nullptr;
  }
  return _renderModel ? _renderModel->GetInstance() : nullptr;
}

mochi::ShapeHandle MochiModelAsset::GetShape(
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& bakeTransform,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  // Mirror mochi's native file cache key (see GetFileCacheKey in mochi_context.cpp), minus the path
  // component since the path is implicit per asset.
  auto const key = mochi::Format(
      "%s:%s:%s",
      SReflect::ToJsonString(bakeScale).c_str(),
      SReflect::ToJsonString(bakeTransform.GetRotation()).c_str(),
      SReflect::ToJsonString(bakeTransform.GetTranslation()).c_str());

  if (auto it = _shapeCache.find(key); it != _shapeCache.end()) {
    return it->second;
  }

  mochi::ShapeHandle shape = CreateShape(bakeScale, bakeTransform, error);
  MOCHI_ERROR_RETURN(error, {});
  _shapeCache.emplace(key, shape);
  return shape;
}

mochi::ShapeHandle MochiModelAsset::CreateShape(
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& bakeTransform,
    mochi::Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  // Note: experimental/ROM data (loaded from .h5 by the file-based path via
  // hdf5::LoadExperimentalModelDataFromFile) is intentionally not handled here. It is out of scope
  // for the in-memory editor path.
  mochi::ModelData modelCopy = _modelData;
  mochi::model_utils::GenerateMissingPolylineFrameAxes(modelCopy, error);
  mochi::model_utils::BakeTransform(modelCopy, bakeScale, bakeTransform, error);
  MOCHI_ERROR_RETURN(error, {});
  return _manager->GetStudio()->GetMochiContext()->CreateModelShape(modelCopy, error);
}

void MochiModelAsset::ClearShapeCache() {
  _shapeCache.clear();
}

mochi::MeshDataView MochiModelAsset::GetNativeSurfaceMesh(
    DeformableSurface surface,
    mochi::Error& error) {
  using namespace mochi;
  // Load the native (unbaked) shape once (cached) and read the mesh from it. This is the same mesh
  // data the physics engine exposes, so the vertex ordering/count matches the per-frame node
  // queries during simulation.
  ShapeHandle const shape = GetShape(Real3{1_r, 1_r, 1_r}, TransformRT::Identity(), error);
  Context const* const context = _manager->GetStudio()->GetMochiContext();
  switch (surface) {
    case DeformableSurface::Visual:
      return context->GetShapeVisualMesh(shape, error);
    case DeformableSurface::ContactSkin:
      return context->GetShapeContactSkinMesh(shape, error);
    case DeformableSurface::Surface:
      return context->GetShapeSurfaceMesh(shape, error);
    case DeformableSurface::Centerline:
      return context->GetShapeMesh(shape, error);
  }
  return {};
}

bool MochiModelAsset::IsSurfaceClosed(DeformableSurface surface) {
  MOCHI_ASSERT_VERBOSE(surface != DeformableSurface::Centerline, "A centerline has no triangles.");
  std::optional<bool>& closed = _surfaceClosed[static_cast<size_t>(surface)];
  if (!closed.has_value()) {
    mochi::ErrorLog error;
    closed = IsWatertight(GetNativeSurfaceMesh(surface, error));
  }
  return *closed;
}

void MochiModelAsset::BakeNodePositions(
    mochi::MeshDataView const& mesh,
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    std::vector<float>& positions) const {
  using namespace mochi;
  // Bake scale then the shape offset into the rest positions on the CPU (topology is
  // scale-independent) rather than baking a new physics shape per scale, which would create and
  // cache a shape on every frame of a scale drag.
  auto const& converter = _manager->GetStudio()->GetEditorToRendererSpaceConverter();
  int const numNodes = mesh.GetNumNodes();
  positions.resize(static_cast<size_t>(numNodes) * 3);
  for (int n = 0; n < numNodes; ++n) {
    Real3 const native{
        mesh.coordinates[3 * n + 0], mesh.coordinates[3 * n + 1], mesh.coordinates[3 * n + 2]};
    Real3 const baked = shapeTransform.TransformPoint(bakeScale * native);
    auto const p = StaticCast<Float3>(converter.TranslationToOutput(baked));
    positions[3 * n + 0] = p[0];
    positions[3 * n + 1] = p[1];
    positions[3 * n + 2] = p[2];
  }
}

bool MochiModelAsset::BakeDeformableSurface(
    DeformableSurface surfaceKind,
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    std::vector<float>& positions,
    std::vector<float>& normals,
    std::vector<int>& indices,
    mochi::Span<filament::math::mat4f const> boneMatrices) {
  using namespace mochi;
  MOCHI_ASSERT_VERBOSE(
      surfaceKind != DeformableSurface::Centerline, "A centerline has no triangles.");
  ErrorLog e;
  MeshDataView const surface = GetNativeSurfaceMesh(surfaceKind, e);
  if (!e.IsOK() || surface.IsEmpty()) {
    return false;
  }
  BakeNodePositions(surface, bakeScale, shapeTransform, positions);
  if (!boneMatrices.empty()) {
    auto const blend = [&](MeshDataView const& mesh, std::vector<float> const& rest) {
      std::vector<float> const weights(
          mesh.skinning->weights.begin(), mesh.skinning->weights.end());
      return BlendSkin(
          MakeConstSpan(rest),
          mesh.skinning->indices,
          MakeConstSpan(weights),
          mesh.skinning->weightsPerNode,
          boneMatrices,
          1.0f);
    };
    if (!surface.skinning) {
      return false;
    }
    if (surfaceKind == DeformableSurface::Surface) {
      positions = blend(surface, positions);
    } else {
      // An embedded mesh follows the posed nodes of the shape's own (tetrahedral) mesh
      MeshDataView const mesh = GetNativeSurfaceMesh(DeformableSurface::Centerline, e);
      if (!e.IsOK() || !mesh.skinning) {
        return false;
      }
      std::vector<float> nodes;
      BakeNodePositions(mesh, bakeScale, shapeTransform, nodes);
      nodes = blend(mesh, nodes);
      SkinningDataView const& embedding = *surface.skinning;
      std::ranges::fill(positions, 0.0f);
      for (int i = 0; i < isize(embedding.indices); ++i) {
        int const v = i / embedding.weightsPerNode;
        int const node = embedding.indices[i];
        for (int c = 0; c < 3; ++c) {
          positions[3 * v + c] += static_cast<float>(embedding.weights[i]) * nodes[3 * node + c];
        }
      }
    }
  }
  indices.assign(surface.connectivity.begin(), surface.connectivity.end());
  ComputeVertexNormalsAreaWeighted(positions, indices, normals);
  return true;
}

mochi::MeshDataView MochiModelAsset::BakeCenterline(
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    std::vector<float>& positions) {
  mochi::ErrorLog error;
  mochi::MeshDataView const mesh = GetNativeSurfaceMesh(DeformableSurface::Centerline, error);
  if (!error.IsOK() || mesh.nodesPerElement != 2 || mesh.GetNumNodes() < 2) {
    return {};
  }
  BakeNodePositions(mesh, bakeScale, shapeTransform, positions);
  return mesh;
}

std::unique_ptr<LineSegmentMesh> MochiModelAsset::CreateCenterlineMesh(
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform) {
  std::vector<float> positions;
  mochi::MeshDataView const mesh = BakeCenterline(bakeScale, shapeTransform, positions);
  if (mesh.IsEmpty()) {
    return nullptr;
  }
  auto const implicitConnectivity = mesh.connectivity.empty()
      ? mochi::MakeSequentialPolylineConnectivity(mesh.GetNumNodes(), /*isClosedLoop=*/false)
      : mochi::DynamicArray<int>{};
  auto const indices =
      mesh.connectivity.empty() ? mochi::MakeConstSpan(implicitConnectivity) : mesh.connectivity;
  ResourceManager& rm = _manager->GetStudio()->GetResourceManager();
  return LineSegmentMesh::CreateLineSegmentMesh(
      rm.GetEngine(),
      mochi::MakeConstSpan(positions),
      indices,
      CreatePolylineMaterial(rm, _color),
      /*isDynamic=*/true);
}

void MochiModelAsset::UpdateCenterlineMesh(
    LineSegmentMesh& centerline,
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform) {
  std::vector<float> positions;
  if (!BakeCenterline(bakeScale, shapeTransform, positions).IsEmpty()) {
    centerline.Update(mochi::MakeConstSpan(positions));
  }
}

bool MochiModelAsset::BakeRestMesh(
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    std::vector<mochi::real>& outNodes,
    std::vector<int>& outConnectivity,
    std::vector<mochi::real>* outFrameAxes) const {
  using namespace mochi;
  MOCHI_ASSERT_VERBOSE(!outFrameAxes || IsPolyline(), "Only a polyline has element frame axes.");
  // A shape of its own, released on return: one per bake would pile up in the shape cache as the
  // actor's scale or offset is dragged.
  ErrorLog error;
  ShapeHandle const shape = CreateShape(bakeScale, shapeTransform, error);
  Context const* const context = _manager->GetStudio()->GetMochiContext();
  MeshDataView const mesh = context->GetShapeMesh(shape, error);
  Span<real const> const frameAxes =
      outFrameAxes ? context->GetShapeElementFrameAxes(shape, error) : Span<real const>();
  if (!error.IsOK()) {
    return false;
  }
  outNodes.assign(mesh.coordinates.begin(), mesh.coordinates.end());
  outConnectivity.assign(mesh.connectivity.begin(), mesh.connectivity.end());
  if (outFrameAxes) {
    outFrameAxes->assign(frameAxes.begin(), frameAxes.end());
  }
  return true;
}

int MochiModelAsset::GetSurfaceVertexCount(DeformableSurface surface) {
  mochi::ErrorLog e;
  mochi::MeshDataView const mesh = GetNativeSurfaceMesh(surface, e);
  return (e.IsOK() && !mesh.IsEmpty()) ? mesh.GetNumNodes() : 0;
}

DeformableSurfaces MochiModelAsset::GetDeformableSurfaces(bool useContactSkin) const {
  return ChooseDeformableSurfaces(_modelData, useContactSkin);
}

bool MochiModelAsset::CreateDeformableMeshes(
    DeformableSurfaces const& surfaces,
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    bool createSolid,
    std::unique_ptr<Mesh>& outSolid,
    std::unique_ptr<WireframeMesh>& outWireframe) {
  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<int> indices;
  ResourceManager& rm = _manager->GetStudio()->GetResourceManager();
  // Solid: opaque, deforming; a visual mesh is smooth-lit like a render model, the collision
  // geometry flat-lit like the rest of the shape views. Wireframe: shaded surface (surface color) +
  // edge overlay (wireframe color), deforming. Both share the actor's hashed colors. A centerline
  // gets neither (see CreateCenterlineMesh).
  bool const createsSolid = createSolid && surfaces.rendered != DeformableSurface::Centerline;
  if (createsSolid) {
    if (!BakeDeformableSurface(
            surfaces.rendered, bakeScale, shapeTransform, positions, normals, indices)) {
      return false;
    }
    outSolid = Mesh::CreateMesh(
        rm.GetEngine(),
        mochi::MakeConstSpan(positions),
        mochi::MakeConstSpan(normals),
        mochi::MakeConstSpan(indices),
        surfaces.rendered == DeformableSurface::Visual ? rm.CreateLitOpaqueMaterial(_color)
                                                       : rm.CreateFlatLitOpaqueMaterial(_color),
        /*isDynamic=*/true,
        IsSurfaceClosed(surfaces.rendered));
  }
  if (surfaces.collision == DeformableSurface::Centerline) {
    return true;
  }
  if ((!createsSolid || surfaces.collision != surfaces.rendered) &&
      !BakeDeformableSurface(
          surfaces.collision, bakeScale, shapeTransform, positions, normals, indices)) {
    return false;
  }
  outWireframe = WireframeMesh::CreateWireframeMesh(
      rm.GetEngine(),
      mochi::MakeConstSpan(positions),
      mochi::MakeConstSpan(normals),
      mochi::MakeConstSpan(indices),
      rm.CreateWireframeMaterial({_wireframeColor.x, _wireframeColor.y, _wireframeColor.z, 1.0f}),
      rm.CreateFlatLitOpaqueMaterial(_color),
      IsSurfaceClosed(surfaces.collision),
      /*castShadows=*/true,
      /*isDynamic=*/true);
  return true;
}

bool MochiModelAsset::BakeDeformableSurfaceSkinning(
    std::vector<int>& boneIndices,
    std::vector<float>& boneWeights,
    int& weightsPerNode,
    int& outMaxBoneIndex) {
  using namespace mochi;
  ErrorLog e;
  MeshDataView const surface = GetNativeSurfaceMesh(DeformableSurface::Surface, e);
  if (!e.IsOK() || surface.IsEmpty() || !surface.skinning) {
    return false;
  }
  auto const& skin = *surface.skinning;
  weightsPerNode = skin.weightsPerNode;
  if (weightsPerNode <= 0 || skin.indices.empty()) {
    return false;
  }
  boneIndices.assign(skin.indices.begin(), skin.indices.end());
  boneWeights.resize(skin.weights.size());
  for (int i = 0; i < isize(skin.weights); ++i) {
    boneWeights[i] = static_cast<float>(skin.weights[i]);
  }
  outMaxBoneIndex = -1;
  for (int idx : boneIndices) {
    outMaxBoneIndex = std::max(outMaxBoneIndex, idx);
  }
  return true;
}

bool MochiModelAsset::CreateSkinnedCollisionWireframe(
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    int boneCount,
    std::unique_ptr<WireframeMesh>& outWireframe) {
  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<int> indices;
  if (!BakeDeformableSurface(
          DeformableSurface::Surface, bakeScale, shapeTransform, positions, normals, indices)) {
    return false;
  }
  std::vector<int> boneIndices;
  std::vector<float> boneWeights;
  int weightsPerNode = 0;
  int maxBoneIndex = -1;
  if (!BakeDeformableSurfaceSkinning(boneIndices, boneWeights, weightsPerNode, maxBoneIndex)) {
    return false;
  }
  // Allocate at least enough bones to cover the referenced indices (bone index == articulation link
  // index; boneCount is the caller's link count, so this is normally already sufficient).
  int const allocatedBones = std::max(boneCount, maxBoneIndex + 1);
  ResourceManager& rm = _manager->GetStudio()->GetResourceManager();
  outWireframe = WireframeMesh::CreateSkinnedWireframeMesh(
      rm.GetEngine(),
      mochi::MakeConstSpan(positions),
      mochi::MakeConstSpan(normals),
      mochi::MakeConstSpan(indices),
      mochi::MakeConstSpan(boneIndices),
      mochi::MakeConstSpan(boneWeights),
      weightsPerNode,
      allocatedBones,
      rm.CreateWireframeMaterial({_wireframeColor.x, _wireframeColor.y, _wireframeColor.z, 1.0f}),
      rm.CreateFlatLitOpaqueMaterial(_color),
      IsSurfaceClosed(DeformableSurface::Surface));
  return true;
}

void MochiModelAsset::UpdateDeformableMeshes(
    DeformableSurfaces const& surfaces,
    Mesh* solid,
    WireframeMesh* wireframe,
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    mochi::Span<filament::math::mat4f const> boneMatrices) {
  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<int> indices;
  bool const bakedRendered =
      solid &&
      BakeDeformableSurface(
          surfaces.rendered, bakeScale, shapeTransform, positions, normals, indices, boneMatrices);
  if (bakedRendered) {
    solid->Update(mochi::MakeConstSpan(positions), mochi::MakeConstSpan(normals));
  }
  if (wireframe &&
      ((bakedRendered && surfaces.collision == surfaces.rendered) ||
       BakeDeformableSurface(
           surfaces.collision,
           bakeScale,
           shapeTransform,
           positions,
           normals,
           indices,
           boneMatrices))) {
    wireframe->Update(mochi::MakeConstSpan(positions), mochi::MakeConstSpan(normals));
  }
}

void MochiModelAsset::UpdateSoftRenderModel(
    DeformableModelInstance& renderModel,
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    mochi::Span<filament::math::mat4f const> boneMatrices) {
  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<int> indices;
  // A failed bake, which BakeDeformableSurface logs (e.g. the model was reloaded without its visual
  // mesh), leaves the instance at its current pose.
  if (BakeDeformableSurface(
          DeformableSurface::Visual,
          bakeScale,
          shapeTransform,
          positions,
          normals,
          indices,
          boneMatrices)) {
    renderModel.SetVertices(mochi::MakeConstSpan(positions), mochi::MakeConstSpan(normals));
  }
}

void MochiModelAsset::UpdateRenderModel() {
  ResourceManager& resourceManager = _manager->GetStudio()->GetResourceManager();
  RenderGeometry geometry;
  if (!BuildRenderGeometry(_modelData, resourceManager.GetSpaceConverter(), geometry)) {
    MOCHI_LOG_ERROR("Failed to rebuild MochiModelAsset render geometry.");
    return;
  }
  // Re-points the single mesh and all its live instances (e.g. open editors, staged scenes).
  if (!InstallRenderGeometry(geometry, resourceManager)) {
    MOCHI_LOG_ERROR("Failed to update MochiModelAsset render mesh.");
  }
}

bool MochiModelAsset::ReloadFromDisk() {
  mochi::ErrorLog error;
  mochi::ModelData reloaded = mochi::model_utils::LoadFromFile(_path.ToString(), error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("Failed to reload MochiModelAsset from disk: %s", _path.ToString().c_str());
    return false;
  }
  ResourceManager& resourceManager = _manager->GetStudio()->GetResourceManager();
  RenderGeometry geometry;
  if (!BuildRenderGeometry(reloaded, resourceManager.GetSpaceConverter(), geometry)) {
    MOCHI_LOG_ERROR("Failed to reload MochiModelAsset: model has no usable render geometry.");
    return false;
  }
  if (!InstallRenderGeometry(geometry, resourceManager)) {
    MOCHI_LOG_ERROR("Failed to reload MochiModelAsset: could not install render geometry.");
    return false;
  }
  _modelData = std::move(reloaded);
  _dataGeneration = NextDataGeneration();
  _surfaceClosed = {};
  _stats.reset();
  // Physics shapes were baked from the previous model data; drop them everywhere they are cached so
  // consumers re-bake from the reloaded data on their next physics load.
  _manager->InvalidateShapeCachesForPath(_path);
  // A surface someone already asked for is likely on screen, so rebuild it now (re-pointing its
  // instances too); otherwise just forget it and let the next request rebuild it.
  bool const sdfWasBuilt = _sdfSurfaceBuilt;
  _sdfSurfaceBuilt = false;
  _sdfSurface.reset();
  if (sdfWasBuilt) {
    EnsureSdfSurface();
  }
  MarkThumbnailDirty();
  return true;
}

mochi::ModelData const& MochiModelAsset::GetModelData() const {
  return _modelData;
}

mochi::ModelData& MochiModelAsset::GetModelData() {
  return _modelData;
}

uint64_t MochiModelAsset::GetDataGeneration() const {
  return _dataGeneration;
}

ModelStats const& MochiModelAsset::GetStats() const {
  if (!_stats) {
    _stats = ComputeCollisionModelStats(_modelData);
  }
  return *_stats;
}

filament::math::float3 MochiModelAsset::GetSurfaceColor() const {
  return _color;
}

std::optional<MochiModelAsset::SdfSurface> MochiModelAsset::ReconstructSdfSurface(
    mochi::GridSdfData const& sdf,
    mochi::CoordinateSpaceConverter const& converter) {
  using namespace mochi;
  ErrorLog error;
  MeshData const surface = mesh::ReconstructSurfaceFromSdf(sdf, error);
  if (!error.IsOK() || surface.GetNumElements() == 0) {
    return std::nullopt;
  }
  // The surface comes back in grid-local space. BakeTransform does not rotate the axis-aligned grid
  // in place; it stores the parent-from-grid transform in the SDF's scale/rotation/translation
  // (applied in that order), so apply it to land in the model frame the simulated SDF uses.
  Real3 const sdfScale = sdf.scale.value_or(Real3{1_r, 1_r, 1_r});
  Quaternion const sdfRotation = sdf.rotation.value_or(Quaternion::Identity());
  Real3 const sdfTranslation = sdf.translation.value_or(Real3{});
  SdfSurface out;
  out.positions.reserve(surface.coordinates.size());
  for (int i = 0; i < surface.GetNumNodes(); ++i) {
    Real3 const local{
        surface.coordinates[3 * i + 0],
        surface.coordinates[3 * i + 1],
        surface.coordinates[3 * i + 2]};
    Real3 const parent = sdfRotation * (local * sdfScale) + sdfTranslation;
    auto const p = StaticCast<Float3>(converter.TranslationToOutput(parent));
    out.positions.insert(out.positions.end(), {p[0], p[1], p[2]});
  }
  out.indices.assign(surface.connectivity.begin(), surface.connectivity.end());
  // A mirrored grid transform (an odd number of negative scale components, as in models baked with
  // a mirroring scale) turns the reconstructed triangles inside out; rewind them to face outward.
  if (sdfScale[0] * sdfScale[1] * sdfScale[2] < 0_r) {
    for (Int3& tri : Unflatten<Int3>(MakeSpan(out.indices))) {
      std::swap(tri[1], tri[2]);
    }
  }
  ComputeVertexNormalsAreaWeighted(out.positions, out.indices, out.normals);
  return out;
}

bool MochiModelAsset::HasSdf() const {
  return _modelData.sdf.has_value();
}

bool MochiModelAsset::IsSdfSurfaceBuilt() const {
  return _sdfSurfaceBuilt;
}

MochiModelAsset::SdfSurface const* MochiModelAsset::EnsureSdfSurface() {
  if (!_sdfSurfaceBuilt) {
    InstallSdfSurface(
        HasSdf() ? ReconstructSdfSurface(
                       *_modelData.sdf, _manager->GetStudio()->GetEditorToRendererSpaceConverter())
                 : std::nullopt);
  }
  return _sdfSurface ? &*_sdfSurface : nullptr;
}

void MochiModelAsset::SetSdfSurface(uint64_t generation, std::optional<SdfSurface> surface) {
  if (generation == _dataGeneration) {
    InstallSdfSurface(std::move(surface));
  }
}

void MochiModelAsset::InstallSdfSurface(std::optional<SdfSurface> surface) {
  _sdfSurface = std::move(surface);
  _sdfSurfaceBuilt = true;
  if (!_sdfSurface) {
    // Instances outlive a surface that disappears on reload (the SDF was removed, or no longer
    // reconstructs); collapse the mesh to a single degenerate triangle so they draw nothing.
    if (_sdfRenderModel) {
      std::vector<float> const positions(9, 0.0f);
      std::vector<float> const normals = {0, 0, 1, 0, 0, 1, 0, 0, 1};
      std::vector<int> const indices = {0, 1, 2};
      _sdfRenderModel->UpdateGeometry(
          mochi::MakeConstSpan(positions),
          mochi::MakeConstSpan(normals),
          mochi::MakeConstSpan(indices));
    }
    return;
  }
  auto const positions = mochi::MakeConstSpan(_sdfSurface->positions);
  auto const normals = mochi::MakeConstSpan(_sdfSurface->normals);
  auto const indices = mochi::MakeConstSpan(_sdfSurface->indices);
  if (_sdfRenderModel) {
    _sdfRenderModel->UpdateGeometry(positions, normals, indices);
    return;
  }
  ResourceManager& rm = _manager->GetStudio()->GetResourceManager();
  filament::math::float3 const wireColor = WireframeColorForSurface(_sdfColor);
  _sdfRenderModel = WireframeMesh::CreateWireframeMesh(
      rm.GetEngine(),
      positions,
      normals,
      indices,
      rm.CreateWireframeMaterial({wireColor.x, wireColor.y, wireColor.z, 1.0f}),
      rm.CreateFlatLitOpaqueMaterial(_sdfColor),
      /*isClosed=*/true,
      /*castShadows=*/true,
      /*isDynamic=*/true);
}

std::unique_ptr<SceneObject> MochiModelAsset::GetSdfRenderModelInstance() const {
  return _sdfSurface && _sdfRenderModel ? _sdfRenderModel->GetInstance() : nullptr;
}

filament::math::float3 MochiModelAsset::GetSdfSurfaceColor() const {
  return _sdfColor;
}

char const* MochiModelAsset::GetTypeLabel() const {
  return "Collision Model";
}

bool MochiModelAsset::RendersThumbnail() const {
  return true;
}

bool MochiModelAsset::IsSavable() const {
  return !IsReadOnly();
}

bool MochiModelAsset::Save() {
  if (IsReadOnly()) {
    MOCHI_LOG_ERROR("Attempting to save read-only MochiModelAsset");
    return false;
  }
  std::string ext = _path.GetExtension();
  std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return std::tolower(c); });
  mochi::FileFormat const format = ext == ".h5" ? mochi::FileFormat::H5 : mochi::FileFormat::JSON;
  mochi::ErrorLog error;
  mochi::model_utils::SaveToFile(_modelData, _path.ToString(), format, error);
  return error.IsOK();
}

void MochiModelAsset::StageThumbnailScene(mochi_renderer::Scene& scene) {
  if (auto instance = GetRenderModelInstance()) {
    scene.AddSceneObjectToScene(std::move(instance));
  }
}

void MochiModelAsset::ShowAssetTileTooltipItems() const {
  ImGui::Text("Elements: %d", _modelData.mesh ? _modelData.mesh->GetNumElements() : 0);
  if (IsPolyline()) {
    ImGui::Text(
        "Polyline: %d nodes, %s",
        _modelData.mesh->GetNumNodes(),
        mochi::IsPolylineClosedLoop(*_modelData.mesh) ? "closed" : "open");
  }
  if (_modelData.sdf) {
    auto const& dims = _modelData.sdf->dims;
    auto const size = static_cast<int>(_modelData.sdf->values.size());
    ImGui::Text("SDF Grid: %d x %d x %d (%d)", dims[0], dims[1], dims[2], size);
  } else {
    ImGui::TextUnformatted("SDF Grid: [none]");
  }
  ImGui::Text("Shapes Cached: %d", static_cast<int>(_shapeCache.size()));
}

std::unique_ptr<AssetEditor> MochiModelAsset::CreateEditor(SuperDexStudio* studio) {
  return std::make_unique<ModelEditor>(studio, this);
}

} // namespace superdex::studio
