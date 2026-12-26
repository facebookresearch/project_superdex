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

#include "replay_player.h"

#include <math/mat4.h>

#include <memory>
#include <vector>

namespace mochi_renderer {
class Mesh;
class SceneObject;
class WireframeMesh;
} // namespace mochi_renderer

namespace superdex::web {

/* @brief A replay bundle played back without physics (ReplayPlayer), drawn: the bodies at their
 * recorded poses, blended between samples, lit and gridded like Studio's viewport. Show "render"
 * draws render models and skins, else collision meshes; "collision" draws collision meshes as
 * Studio does (collision_style.h), a glove posed by its links; "both" draws the render models
 * see-through over them. Overlays (bodies with a layer) are see-through, but the lab's goal ghosts
 * (lab/goals) draw in their object's own colors. */
class ReplayScene final : public ReplayPlayer {
 public:
  /* @brief The bundle whose manifest is at @p manifestPath, or null with @p outError set; @p scene
   * as ReplayPlayer::Open's. */
  static std::unique_ptr<ReplayScene>
  Load(std::string const& manifestPath, std::string& outError, std::string const& scene = "auto");
  ~ReplayScene() override;

  bool SetUpRendering(RenderContext const& render) override;
  void UpdateRendering(RenderContext const& render) override;
  [[nodiscard]] bool UsesStudioLighting() const override;
  /* @brief Whether it draws a deforming surface: UpdateRendering refills its vertex buffers, which
   * the renderer uploads from in place, so a frame's upload must finish before the next update. */
  [[nodiscard]] bool HasSurfaces() const;

 private:
  ReplayScene() = default;
  void DrawGrid(RenderContext const& render) const;
  // Makes the collision meshes and see-through render models _show needs the first time.
  void ApplyShow(RenderContext const& render);
  // Makes body @p body's skinned collision mesh, posed on the GPU by its bones.
  void AddCollisionSkin(RenderContext const& render, size_t body);
  // _vertexPositions and _vertexNormals: body @p body's surface at @p cursor, in render space.
  void PoseSurface(RenderContext const& render, size_t body, replay::Cursor const& cursor);
  // _rootFromBones: each of @p bones in body @p frame's frame, from its body, else at rest.
  void GetRootFromBones(int frame, std::vector<replay::SkinBone> const& bones);

  struct BodyObject {
    // Its render model or skin, its see-through copy for Show::Both, and its collision mesh.
    mochi_renderer::SceneObject* model = nullptr;
    mochi_renderer::SceneObject* ghost = nullptr;
    mochi_renderer::SceneObject* collision = nullptr;
    // An overlay's outline (see OverlayStyle), and the depth that hides the outline's inside.
    mochi_renderer::SceneObject* outline = nullptr;
    mochi_renderer::SceneObject* depth = nullptr;
    // A skinned collision mesh, and its bones' rest poses and their inverses.
    mochi_renderer::WireframeMesh* skinCollision = nullptr;
    SkinRest collisionRest;
    std::vector<filament::math::mat4f> collisionRestInverse;
    // A skin: its rest pose, and its bones' rest poses in the model, inverted, in render space.
    SkinRest skin;
    std::vector<filament::math::mat4f> restInverse;
    // A soft or rod actor's surface, lit in its color, and the same surface in collision style.
    replay::DeformingSurface surface;
    std::vector<int> surfaceTriangles;
    mochi_renderer::Mesh* surfaceMesh = nullptr;
    mochi_renderer::WireframeMesh* surfaceCollision = nullptr;
  };

  // What the objects were made for.
  Show _shown = Show::Render;
  std::vector<BodyObject> _objects;
  std::vector<mochi::TransformRT> _poses;
  std::vector<mochi::TransformRT> _rootFromBones;
  std::vector<filament::math::mat4f> _boneMatrices;
  std::vector<mochi::real> _surfacePositions;
  std::vector<float> _vertexPositions;
  std::vector<float> _vertexNormals;
};

} // namespace superdex::web
