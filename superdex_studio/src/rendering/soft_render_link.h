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

#pragma once

#include <mochi_core/geometry/mesh_data.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <string>
#include <vector>

namespace mochi_renderer {
struct DeformableMeshView;
} // namespace mochi_renderer

namespace superdex::studio {

// Where a model sits in its actor's frame. Points are in Mochi's axes; a render model's are its
// file's, converted from renderer axes.
using ModelPlacement = mochi::prefab::ModelPlacement;

// Sets the render-model placement of @p exported (@p authored as export writes it, its shape baked
// in the skeleton's frame) to where @p authored places the render model.
void PlaceExportedRenderModel(
    mochi::prefab::NestedSoftActorPrefab const& authored,
    mochi::prefab::NestedSoftActorPrefab& exported);

// Whether a deformable actor's render model can be drawn deformed by its visual mesh, and if not,
// why.
struct RenderModelLink {
  bool linked = false;
  std::string reason; // empty when linked
};

// Whether @p renderMesh (renderer axes) is the visual mesh @p visualMesh (Mochi axes, model frame),
// as the Model Editor embedded it: the same vertices and triangle indices, and, placed by @p
// render, where the visual mesh is when placed by @p shape. Only then does each simulated
// visual-mesh node position a render-model vertex.
RenderModelLink CheckRenderModelLink(
    mochi_renderer::DeformableMeshView renderMesh,
    mochi::MeshDataView const& visualMesh,
    ModelPlacement const& render,
    ModelPlacement const& shape);

// Binds each vertex of @p renderPositions to the closest point of the triangle surface
// @p surfacePositions, @p surfaceIndices (all flat, in the same frame and axes): @p outVertices
// gets that triangle's 3 vertices and @p outWeights the point's barycentric weights. Lets a render
// model follow a simulated surface it is not the mesh of (e.g. a blended skin's).
void BindToSurface(
    mochi::Span<float const> renderPositions,
    mochi::Span<float const> surfacePositions,
    mochi::Span<int const> surfaceIndices,
    std::vector<int>& outVertices,
    std::vector<float>& outWeights);

} // namespace superdex::studio
