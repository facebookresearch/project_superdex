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

#include "collision_style.h"

#include <superdex_replay/bundle.h>

#include <mochi_renderer/mesh.h>
#include <mochi_renderer/resource_manager.h>

namespace superdex::web {

std::unique_ptr<mochi_renderer::WireframeMesh> CreateCollisionMesh(
    mochi_renderer::ResourceManager& resources,
    mochi::Span<float const> positions,
    mochi::Span<float const> normals,
    mochi::Span<int const> indices,
    filament::math::float3 const& color,
    bool isClosed,
    bool isDynamic) {
  filament::math::float3 const edges = CollisionEdgeColor(color);
  return mochi_renderer::WireframeMesh::CreateWireframeMesh(
      resources.GetEngine(),
      positions,
      normals,
      indices,
      resources.CreateWireframeMaterial({edges.x, edges.y, edges.z, 1.0f}),
      resources.CreateFlatLitOpaqueMaterial(color),
      isClosed,
      /*castShadows=*/true,
      isDynamic);
}

std::unique_ptr<mochi_renderer::WireframeMesh> CreateSkinnedCollisionMesh(
    mochi_renderer::ResourceManager& resources,
    mochi::Span<float const> positions,
    mochi::Span<float const> normals,
    mochi::Span<int const> indices,
    mochi::Span<int const> bones,
    mochi::Span<float const> weights,
    int boneCount,
    filament::math::float3 const& color) {
  filament::math::float3 const edges = CollisionEdgeColor(color);
  return mochi_renderer::WireframeMesh::CreateSkinnedWireframeMesh(
      resources.GetEngine(),
      positions,
      normals,
      indices,
      bones,
      weights,
      replay::kSkinWeights,
      boneCount,
      resources.CreateWireframeMaterial({edges.x, edges.y, edges.z, 1.0f}),
      resources.CreateFlatLitOpaqueMaterial(color),
      /*isClosed=*/false);
}

} // namespace superdex::web
