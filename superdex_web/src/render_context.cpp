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

// What scenes draw with, for every host: the browser viewer and the offline replay host.

#include "viewer.h"

#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_renderer/mesh.h>
#include <mochi_renderer/path.h>
#include <mochi_renderer/resource.h>
#include <mochi_renderer/resource_manager.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/scene_object.h>
#include <mochi_renderer/type_conversions.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace superdex::web {

filament::math::float3 ToRender(RenderContext const& render, mochi::Real3 const& p) {
  return mochi_renderer::ToFilament<float>(render.toRender->TranslationToOutput(p));
}

mochi_renderer::SceneObject* AddRenderModel(RenderContext const& render, std::string const& path) {
  mochi_renderer::RenderModel* model = render.resources->LoadGltf(mochi::Path(path));
  if (model == nullptr) {
    std::printf("[viewer] could not load the render model %s\n", path.c_str());
    return nullptr;
  }
  mochi_renderer::SceneObject* const object =
      render.scene->AddSceneObjectToScene(model->GetInstance());
  if (object != nullptr) {
    // Filament's default: an instance that an earlier scene used keeps the priority it had there.
    object->SetSortPriority(4);
  }
  return object;
}

double FitShotFieldOfView(double fovDegrees, double aspect) {
  constexpr double kShotAspect = 16.0 / 9.0;
  if (aspect >= kShotAspect) {
    return fovDegrees;
  }
  double const halfTan = std::tan(0.5 * fovDegrees * M_PI / 180.0) * kShotAspect / aspect;
  return 2.0 * std::atan(halfTan) * 180.0 / M_PI;
}

void ToRenderVertices(
    RenderContext const& render,
    std::vector<mochi::real> const& positions,
    std::vector<mochi::real> const& normals,
    std::vector<int> const& triangles,
    std::vector<float>& outPositions,
    std::vector<float>& outNormals) {
  size_t const numNodes = positions.size() / 3;
  auto const node = [&](std::vector<mochi::real> const& values, size_t i) {
    return mochi::Real3{values[3 * i], values[3 * i + 1], values[3 * i + 2]};
  };
  std::vector<mochi::real> computed;
  if (normals.size() != positions.size()) {
    computed.assign(positions.size(), 0_r);
    for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
      size_t const a = triangles[t];
      size_t const b = triangles[t + 1];
      size_t const c = triangles[t + 2];
      mochi::Real3 const n = mochi::Cross(
          node(positions, b) - node(positions, a), node(positions, c) - node(positions, a));
      for (size_t i : {a, b, c}) {
        for (int k = 0; k < 3; ++k) {
          computed[3 * i + k] += n[k];
        }
      }
    }
  }
  std::vector<mochi::real> const& nodeNormals = computed.empty() ? normals : computed;
  outPositions.resize(3 * numNodes);
  outNormals.resize(3 * numNodes);
  for (size_t i = 0; i < numNodes; ++i) {
    filament::math::float3 const p = ToRender(render, node(positions, i));
    mochi::Real3 n = node(nodeNormals, i);
    mochi::real const length = mochi::Norm(n);
    n = length > 0_r ? n * (1_r / length) : mochi::Real3{0_r, 0_r, 1_r};
    mochi::Real3 const rn = render.toRender->DirectionToOutput(n);
    for (int k = 0; k < 3; ++k) {
      outPositions[3 * i + k] = p[k];
      outNormals[3 * i + k] = static_cast<float>(rn[k]);
    }
  }
}

mochi_renderer::Mesh* AddSurfaceMesh(
    RenderContext const& render,
    std::vector<float> const& positions,
    std::vector<float> const& normals,
    std::vector<int> const& triangles,
    filament::math::float3 const& color) {
  return render.scene->AddSceneObjectToScene(
      mochi_renderer::Mesh::CreateMesh(
          render.resources->GetEngine(),
          mochi::MakeConstSpan(positions),
          mochi::MakeConstSpan(normals),
          mochi::MakeConstSpan(triangles),
          render.resources->CreateLitOpaqueMaterial(color),
          /*isDynamic=*/true,
          /*isClosed=*/true));
}

namespace {

// A transform in simulation coordinates as a renderer-space matrix.
filament::math::mat4f ToMatrix(RenderContext const& render, mochi::TransformRT const& t) {
  mochi::TransformRT const r = render.toRender->TransformToOutput(t);
  return filament::math::mat4f::translation(mochi_renderer::ToFilament(r.GetTranslation())) *
      filament::math::mat4f{mochi_renderer::ToFilament(r.GetRotation())};
}

} // namespace

std::vector<filament::math::mat4f> GetSkinRestInverses(
    RenderContext const& render,
    SkinRest const& rest) {
  mochi::TransformRT const modelFromRoot = mochi::Invert(rest.rootFromModel);
  std::vector<filament::math::mat4f> inverses;
  inverses.reserve(rest.rootFromBoneRest.size());
  for (mochi::TransformRT const& rootFromBone : rest.rootFromBoneRest) {
    inverses.push_back(inverse(ToMatrix(render, modelFromRoot * rootFromBone)));
  }
  return inverses;
}

void GetSkinBoneMatrices(
    RenderContext const& render,
    SkinRest const& rest,
    std::vector<filament::math::mat4f> const& restInverses,
    std::vector<mochi::TransformRT> const& rootFromBones,
    std::vector<filament::math::mat4f>& outBoneMatrices) {
  mochi::TransformRT const modelFromRoot = mochi::Invert(rest.rootFromModel);
  outBoneMatrices.resize(std::min(rootFromBones.size(), restInverses.size()));
  // The model's scale applies outside its bones: their translations are in unscaled units. Its x
  // scale stands for all three, as it always has in TunerView: right for a uniform scale only.
  float const inverseScale = 1.0f / static_cast<float>(rest.scale[0]);
  for (size_t b = 0; b < outBoneMatrices.size(); ++b) {
    outBoneMatrices[b] = ToMatrix(render, modelFromRoot * rootFromBones[b]) * restInverses[b];
    outBoneMatrices[b][3].xyz *= inverseScale;
  }
}

void PlaceSkin(
    RenderContext const& render,
    SkinRest const& rest,
    mochi::TransformRT const& worldFromRoot,
    std::vector<filament::math::mat4f> const& boneMatrices,
    mochi_renderer::SceneObject& model) {
  model.SetLocalTransform(worldFromRoot * rest.rootFromModel, rest.scale, render.toRender);
  if (mochi_renderer::SkinnedModelInstance* skinned = model.AsSkinnedModelInstance()) {
    skinned->SetBoneMatrices(mochi::MakeConstSpan(boneMatrices));
  }
}

} // namespace superdex::web
