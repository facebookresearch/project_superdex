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

// Must be first: cleans up the Windows macros that clash with Filament before its headers.
#include <mochi_renderer/windows_compat.h>

#include "replay_scene.h"

#include "collision_style.h"
#include "overlay_style.h"

#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_renderer/debug.h>
#include <mochi_renderer/mesh.h>
#include <mochi_renderer/resource.h>
#include <mochi_renderer/resource_manager.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/scene_object.h>
#include <mochi_renderer/type_conversions.h>
#include <mochi_renderer/utils.h>

#include <math/mat4.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <utility>

namespace superdex::web {

namespace {

using replay::Body;
using replay::Tier;
using replay::Visual;

// The pedestals' color.
constexpr filament::math::float4 kPedestalColor{0.25f, 0.26f, 0.28f, 1.0f};
// Studio's ground grid (GroundGridSettings' defaults): its spacing and color; metre lines at twice
// its opacity.
constexpr float kGridSpacing = 0.1f; // [m]
constexpr filament::math::float4 kGridColor{0.3f, 0.3f, 0.3f, 0.25f};
constexpr filament::math::float4 kGridMetreColor{0.3f, 0.3f, 0.3f, 0.5f};
// The layer of the lab's goal ghosts (superdex_record_episodes' GoalGhost), drawn in their object's
// own colors so that the target orientation shows; other overlays are see-through.
constexpr std::string_view kGoalLayer = "lab/goals";

// An overlay's see-through color, without a style of its own (OverlayStyle).
constexpr filament::math::float3 kGhostColor{0.55f, 0.85f, 0.6f};
constexpr float kGhostAlpha = 0.35f;
// A styled overlay is fainter, since its outline shows where it is.
constexpr float kStyledGhostAlpha = 0.22f;
constexpr float kOutlineThickness = 0.0015f; // of the distance to the camera
// The render models over the collision meshes in Show::Both, as TunerView draws them.
constexpr filament::math::float3 kSeeThroughColor{0.85f, 0.87f, 0.9f};
constexpr float kSeeThroughAlpha = 0.25f;

// A recorded collision mesh (a triangle soup, see replay/README.md) in render space: vertices x y z
// and their normals, flat per triangle.
void ReadCollisionMesh(
    RenderContext const& render,
    std::string const& path,
    std::vector<float>& outPositions,
    std::vector<float>& outNormals) {
  std::ifstream file(path, std::ios::binary);
  std::vector<char> const bytes{std::istreambuf_iterator<char>(file), {}};
  std::vector<float> v(bytes.size() / sizeof(float));
  std::memcpy(v.data(), bytes.data(), v.size() * sizeof(float));
  outPositions.clear();
  outNormals.clear();
  for (size_t t = 0; t + 9 <= v.size(); t += 9) {
    mochi::Real3 const corners[3] = {
        {v[t], v[t + 1], v[t + 2]}, {v[t + 3], v[t + 4], v[t + 5]}, {v[t + 6], v[t + 7], v[t + 8]}};
    mochi::Real3 const n = mochi::Cross(corners[1] - corners[0], corners[2] - corners[0]);
    mochi::real const length = mochi::Norm(n);
    if (length == 0_r) {
      continue;
    }
    mochi::Real3 const normal = render.toRender->DirectionToOutput(n / length);
    for (mochi::Real3 const& corner : corners) {
      mochi::Real3 const p = render.toRender->TranslationToOutput(corner);
      for (int k = 0; k < 3; ++k) {
        outPositions.push_back(static_cast<float>(p[k]));
        outNormals.push_back(static_cast<float>(normal[k]));
      }
    }
  }
}

// A collider's color by Studio's rule, keyed on the entity path of the body @p id.
filament::math::float3 ColorOf(std::string const& id) {
  return CollisionColor("world/" + id);
}

// A body's recorded collision mesh in Studio's style, in its color; an overlay's in its
// see-through color without edges. Null without triangles.
mochi_renderer::SceneObject*
AddCollisionMesh(RenderContext const& render, std::string const& path, Body const& body) {
  std::vector<float> positions;
  std::vector<float> normals;
  ReadCollisionMesh(render, path, positions, normals);
  std::vector<int> indices(positions.size() / 3);
  for (size_t i = 0; i < indices.size(); ++i) {
    indices[i] = static_cast<int>(i);
  }
  if (indices.empty()) {
    return nullptr;
  }
  if (body.layer.empty()) {
    return render.scene->AddSceneObjectToScene(CreateCollisionMesh(
        *render.resources,
        mochi::MakeConstSpan(positions),
        mochi::MakeConstSpan(normals),
        mochi::MakeConstSpan(indices),
        ColorOf(body.id),
        /*isClosed=*/true,
        /*isDynamic=*/false));
  }
  OverlayStyle const* const style = FindOverlayStyle(body.layer);
  auto* const ghost = render.scene->AddSceneObjectToScene(
      mochi_renderer::Mesh::CreateMesh(
          render.resources->GetEngine(),
          mochi::MakeConstSpan(positions),
          mochi::MakeConstSpan(normals),
          mochi::MakeConstSpan(indices),
          render.resources->CreateLitSeeThroughMaterial(
              style ? style->color : kGhostColor, style ? kStyledGhostAlpha : kGhostAlpha)));
  ghost->SetShadows(false, false);
  return ghost;
}

// A render model drawn see-through in @p color, without shadows: an overlay, or a model over its
// collision mesh.
mochi_renderer::SceneObject* AddSeeThroughModel(
    RenderContext const& render,
    std::string const& path,
    filament::math::float3 const& color,
    float alpha) {
  mochi_renderer::SceneObject* model = AddRenderModel(render, path);
  if (model != nullptr) {
    model->SetMaterial(render.resources->CreateLitSeeThroughMaterial(color, alpha));
    model->SetShadows(false, false);
  }
  return model;
}

// A render model again in @p material, drawn after the scene and before what is see-through, in the
// order of @p priority.
mochi_renderer::SceneObject* AddCopyIn(
    RenderContext const& render,
    std::string const& path,
    std::shared_ptr<mochi_renderer::MaterialInstance> material,
    uint8_t priority) {
  mochi_renderer::SceneObject* model = AddRenderModel(render, path);
  if (model != nullptr) {
    model->SetMaterial(std::move(material));
    model->SetShadows(false, false);
    model->SetSortPriority(priority);
  }
  return model;
}

} // namespace

std::unique_ptr<ReplayScene> ReplayScene::Load(
    std::string const& manifestPath,
    std::string& outError,
    std::string const& scene) {
  std::unique_ptr<ReplayScene> replay(new ReplayScene());
  return replay->Open(manifestPath, outError, scene) ? std::move(replay) : nullptr;
}

ReplayScene::~ReplayScene() = default;

bool ReplayScene::SetUpRendering(RenderContext const& render) {
  _objects.assign(_bundle.bodies.size(), {});
  bool ok = true;
  for (size_t i = 0; i < _bundle.bodies.size(); ++i) {
    Body const& body = _bundle.bodies[i];
    Visual const& visual = body.visual;
    BodyObject& object = _objects[i];
    if (visual.tier == Tier::Model || visual.tier == Tier::Skin) {
      std::string const path = InBundle(visual.asset);
      if (body.layer.empty()) {
        object.model = AddRenderModel(render, path);
      } else if (body.layer.starts_with(kGoalLayer)) {
        // It casts a shadow, so that how high it floats over the table reads.
        object.model = AddRenderModel(render, path);
        if (object.model != nullptr) {
          object.model->SetShadows(true, false);
        }
      } else if (OverlayStyle const* const style = FindOverlayStyle(body.layer)) {
        object.model = AddSeeThroughModel(render, path, style->color, kStyledGhostAlpha);
      } else {
        object.model = AddSeeThroughModel(render, path, kGhostColor, kGhostAlpha);
      }
      ok = ok && object.model != nullptr;
    } else if (visual.tier == Tier::Mesh) {
      object.collision = AddCollisionMesh(render, InBundle(body.collision), body);
      ok = ok && object.collision != nullptr;
    } else if (visual.tier == Tier::Surface) {
      if (!replay::ReadDeformingSurface(
              InBundle(visual.asset), _bundle.times.size(), object.surface)) {
        std::printf(
            "[replay] could not read the surface %s, or its keyframes are past the bundle's %zu "
            "samples\n",
            visual.asset.c_str(),
            _bundle.times.size());
        ok = false;
        continue;
      }
      object.surfaceTriangles.assign(object.surface.indices.begin(), object.surface.indices.end());
      PoseSurface(render, i, replay::Locate(_bundle, _time));
      object.surfaceMesh = AddSurfaceMesh(
          render, _vertexPositions, _vertexNormals, object.surfaceTriangles, ColorOf(body.id));
      ok = ok && object.surfaceMesh != nullptr;
    }
    if (visual.tier == Tier::Skin) {
      object.skin.rootFromModel = visual.bodyFromModel;
      object.skin.scale = visual.scale;
      for (replay::SkinBone const& bone : visual.bones) {
        object.skin.rootFromBoneRest.push_back(bone.frameFromBoneRest);
      }
      object.restInverse = GetSkinRestInverses(render, object.skin);
    }
  }
  // The outlines last: a file's instances are limited, and every body goes first.
  for (size_t i = 0; i < _objects.size(); ++i) {
    OverlayStyle const* const style = FindOverlayStyle(_bundle.bodies[i].layer);
    if (style == nullptr || _objects[i].model == nullptr) {
      continue;
    }
    std::string const path = InBundle(_bundle.bodies[i].visual.asset);
    _objects[i].depth =
        AddCopyIn(render, path, render.resources->CreateWireframeDepthMaterial(), 5);
    _objects[i].outline = AddCopyIn(
        render,
        path,
        render.resources->CreateOutlineMaterial({style->color, 1.0f}, kOutlineThickness),
        6);
    if (_objects[i].outline == nullptr && _objects[i].depth != nullptr) {
      render.scene->DestroySceneObject(_objects[i].depth);
      _objects[i].depth = nullptr;
    }
  }
  render.scene->SetGroundPlaneHeight(
      ToRender(render, {0_r, 0_r, static_cast<mochi::real>(_bundle.stage.groundHeight)}).y);
  return ok;
}

void ReplayScene::DrawGrid(RenderContext const& render) const {
  for (GridLine const& line : GetGridLines(_grid, kGridSpacing)) {
    int const other = 1 - line.axis;
    // On the ground, not in it.
    mochi::Real3 a{0_r, 0_r, static_cast<mochi::real>(_bundle.stage.groundHeight + _grid.radius)};
    a[line.axis] = static_cast<mochi::real>(line.offset);
    a[other] = static_cast<mochi::real>(line.from);
    mochi::Real3 b = a;
    b[other] = static_cast<mochi::real>(line.to);
    filament::math::float3 const start = ToRender(render, a);
    render.debugDraw->DrawSolidCylinder(
        start,
        ToRender(render, b) - start,
        _grid.radius,
        line.metre ? kGridMetreColor : kGridColor,
        4,
        true,
        false);
  }
}

void ReplayScene::ApplyShow(RenderContext const& render) {
  bool const collision = _show != Show::Render;
  for (size_t i = 0; i < _bundle.bodies.size(); ++i) {
    Body const& body = _bundle.bodies[i];
    BodyObject& object = _objects[i];
    if (!body.layer.empty()) {
      continue;
    }
    if (collision && object.collision == nullptr && !body.collision.empty()) {
      object.collision = AddCollisionMesh(render, InBundle(body.collision), body);
      if (object.collision == nullptr) {
        std::printf("[replay] could not read the collision mesh %s\n", body.collision.c_str());
      }
    }
    if (collision && object.skinCollision == nullptr && !body.collisionSkin.asset.empty()) {
      AddCollisionSkin(render, i);
    }
    if (collision && object.surfaceCollision == nullptr && object.surfaceMesh != nullptr) {
      PoseSurface(render, i, replay::Locate(_bundle, _time));
      object.surfaceCollision = render.scene->AddSceneObjectToScene(CreateCollisionMesh(
          *render.resources,
          mochi::MakeConstSpan(_vertexPositions),
          mochi::MakeConstSpan(_vertexNormals),
          mochi::MakeConstSpan(object.surfaceTriangles),
          ColorOf(body.id),
          /*isClosed=*/true,
          /*isDynamic=*/true));
    }
    if (_show == Show::Both && object.ghost == nullptr && object.model != nullptr) {
      object.ghost = AddSeeThroughModel(
          render, InBundle(body.visual.asset), kSeeThroughColor, kSeeThroughAlpha);
    }
  }
  _shown = _show;
}

void ReplayScene::AddCollisionSkin(RenderContext const& render, size_t body) {
  replay::CollisionSkin const& skin = _bundle.bodies[body].collisionSkin;
  BodyObject& object = _objects[body];
  replay::SkinnedMesh mesh;
  bool ok = replay::ReadSkinnedMesh(InBundle(skin.asset), mesh) && !mesh.indices.empty();
  for (uint32_t const bone : mesh.bones) {
    ok = ok && bone < skin.bones.size();
  }
  if (!ok) {
    std::printf("[replay] could not read the skinned collision mesh %s\n", skin.asset.c_str());
    return;
  }
  // Its rest vertices in render space, as the bone matrices are.
  for (size_t v = 0; v + 3 <= mesh.positions.size(); v += 3) {
    mochi::Real3 const p = render.toRender->TranslationToOutput(
        mochi::Real3{mesh.positions[v], mesh.positions[v + 1], mesh.positions[v + 2]});
    for (int k = 0; k < 3; ++k) {
      mesh.positions[v + k] = static_cast<float>(p[k]);
    }
  }
  for (replay::SkinBone const& bone : skin.bones) {
    object.collisionRest.rootFromBoneRest.push_back(bone.frameFromBoneRest);
  }
  object.collisionRestInverse = GetSkinRestInverses(render, object.collisionRest);
  std::vector<int> const indices(mesh.indices.begin(), mesh.indices.end());
  std::vector<int> const bones(mesh.bones.begin(), mesh.bones.end());
  std::vector<float> normals;
  mochi_renderer::ComputeVertexNormalsAreaWeighted(mesh.positions, indices, normals);
  object.skinCollision = render.scene->AddSceneObjectToScene(CreateSkinnedCollisionMesh(
      *render.resources,
      mochi::MakeConstSpan(mesh.positions),
      mochi::MakeConstSpan(normals),
      mochi::MakeConstSpan(indices),
      mochi::MakeConstSpan(bones),
      mochi::MakeConstSpan(mesh.weights),
      static_cast<int>(skin.bones.size()),
      ColorOf(_bundle.bodies[body].id)));
}

void ReplayScene::PoseSurface(
    RenderContext const& render,
    size_t body,
    replay::Cursor const& cursor) {
  BodyObject const& object = _objects[body];
  replay::GetSurfacePositions(_bundle, object.surface, cursor, _surfacePositions);
  ToRenderVertices(
      render, _surfacePositions, {}, object.surfaceTriangles, _vertexPositions, _vertexNormals);
}

void ReplayScene::GetRootFromBones(int frame, std::vector<replay::SkinBone> const& bones) {
  mochi::TransformRT const frameFromWorld = mochi::Invert(_poses[frame]);
  _rootFromBones.resize(bones.size());
  for (size_t b = 0; b < bones.size(); ++b) {
    _rootFromBones[b] =
        bones[b].body >= 0 ? frameFromWorld * _poses[bones[b].body] : bones[b].frameFromBoneRest;
  }
}

bool ReplayScene::HasSurfaces() const {
  return std::any_of(_bundle.bodies.begin(), _bundle.bodies.end(), [](Body const& body) {
    return body.visual.tier == Tier::Surface;
  });
}

void ReplayScene::UpdateRendering(RenderContext const& render) {
  if (_show != _shown) {
    ApplyShow(render);
  }
  replay::Cursor const cursor = replay::Locate(_bundle, _time);
  replay::GetBodyPoses(_bundle, cursor, _poses);
  for (size_t i = 0; i < _bundle.bodies.size(); ++i) {
    Body const& body = _bundle.bodies[i];
    Visual const& visual = body.visual;
    BodyObject const& object = _objects[i];
    // An overlay is drawn as its body's visual in every mode; a world body as _show says, a body
    // whose visual is its collision mesh in every mode.
    bool const overlay = !body.layer.empty();
    bool const shown = IsShown(body);
    bool const collision = _show != Show::Render;
    if (object.model != nullptr) {
      object.model->SetVisible(shown && (overlay || _show == Show::Render));
    }
    for (mochi_renderer::SceneObject* copy : {object.depth, object.outline}) {
      if (copy != nullptr) {
        copy->SetVisible(shown);
      }
    }
    if (object.ghost != nullptr) {
      object.ghost->SetVisible(_show == Show::Both);
    }
    if (object.collision != nullptr) {
      object.collision->SetVisible(shown && (overlay || collision || visual.tier == Tier::Mesh));
      object.collision->SetLocalTransform(_poses[i], render.toRender);
    }
    if (overlay && !shown) {
      continue; // nothing to pose
    }
    if (object.skinCollision != nullptr) {
      object.skinCollision->SetVisible(collision);
      if (collision) {
        GetRootFromBones(static_cast<int>(i), body.collisionSkin.bones);
        GetSkinBoneMatrices(
            render,
            object.collisionRest,
            object.collisionRestInverse,
            _rootFromBones,
            _boneMatrices);
        object.skinCollision->SetBoneMatrices(mochi::MakeConstSpan(_boneMatrices));
        object.skinCollision->SetLocalTransform(_poses[i], render.toRender);
      }
    }
    // A surface: lit in its color in render mode, in collision style otherwise. Only the shown one
    // moves; ApplyShow has made it.
    if (object.surfaceMesh != nullptr) {
      object.surfaceMesh->SetVisible(!collision);
      if (object.surfaceCollision != nullptr) {
        object.surfaceCollision->SetVisible(collision);
      }
      if (!collision) {
        PoseSurface(render, i, cursor);
        object.surfaceMesh->SetLocalTransform(_poses[i], render.toRender);
        object.surfaceMesh->Update(
            mochi::MakeConstSpan(_vertexPositions), mochi::MakeConstSpan(_vertexNormals));
      } else if (object.surfaceCollision != nullptr) {
        PoseSurface(render, i, cursor);
        object.surfaceCollision->SetLocalTransform(_poses[i], render.toRender);
        object.surfaceCollision->Update(
            mochi::MakeConstSpan(_vertexPositions), mochi::MakeConstSpan(_vertexNormals));
      }
    }
    if (visual.tier == Tier::Skin && object.model != nullptr) {
      GetRootFromBones(static_cast<int>(i), visual.bones);
      GetSkinBoneMatrices(render, object.skin, object.restInverse, _rootFromBones, _boneMatrices);
      for (mochi_renderer::SceneObject* skin :
           {object.model, object.ghost, object.depth, object.outline}) {
        if (skin != nullptr) {
          PlaceSkin(render, object.skin, _poses[i], _boneMatrices, *skin);
        }
      }
    } else if (visual.tier == Tier::Model) {
      for (mochi_renderer::SceneObject* model :
           {object.model, object.ghost, object.depth, object.outline}) {
        if (model != nullptr) {
          model->SetLocalTransform(_poses[i] * visual.bodyFromModel, visual.scale, render.toRender);
        }
      }
    }
  }
  for (replay::Pedestal const& pedestal : _bundle.stage.pedestals) {
    filament::math::float3 const center = ToRender(render, pedestal.center);
    filament::math::float3 const half =
        abs(ToRender(render, pedestal.center + 0.5_r * pedestal.size) - center);
    render.debugDraw->DrawSolidAxisAlignedBox({center, half}, kPedestalColor);
  }
  // A scene brings its own floor (README.md, Scenes).
  if (_bundle.stage.renderScene.empty()) {
    DrawGrid(render);
  }
}

bool ReplayScene::UsesStudioLighting() const {
  return true;
}

} // namespace superdex::web
