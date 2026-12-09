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

// Collision meshes drawn as Studio draws them, in their colors (collision_color.h).

#include "collision_color.h"

#include <mochi_core/utils/span.h>

#include <math/vec3.h>

#include <memory>

namespace mochi_renderer {
class ResourceManager;
class WireframeMesh;
} // namespace mochi_renderer

namespace superdex::web {

/* @brief A collision surface as Studio draws it: flat-lit in @p color, with its triangles' edges in
 * CollisionEdgeColor(color) over it. Render-space vertices and normals; with @p isDynamic its
 * vertices can move (WireframeMesh::Update). */
[[nodiscard]] std::unique_ptr<mochi_renderer::WireframeMesh> CreateCollisionMesh(
    mochi_renderer::ResourceManager& resources,
    mochi::Span<float const> positions,
    mochi::Span<float const> normals,
    mochi::Span<int const> indices,
    filament::math::float3 const& color,
    bool isClosed,
    bool isDynamic);

/* @brief CreateCollisionMesh's open surface, skinned on the GPU (WireframeMesh::SetBoneMatrices
 * poses it): @p bones and @p weights hold replay::kSkinWeights per vertex. */
[[nodiscard]] std::unique_ptr<mochi_renderer::WireframeMesh> CreateSkinnedCollisionMesh(
    mochi_renderer::ResourceManager& resources,
    mochi::Span<float const> positions,
    mochi::Span<float const> normals,
    mochi::Span<int const> indices,
    mochi::Span<int const> bones,
    mochi::Span<float const> weights,
    int boneCount,
    filament::math::float3 const& color);

} // namespace superdex::web
