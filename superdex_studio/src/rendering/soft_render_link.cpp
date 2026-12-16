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

#include "rendering/soft_render_link.h"

#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/string_utils.h>
#include <mochi_renderer/deformable_mesh.h>
#include <mochi_renderer/render_space.h>

#include <algorithm>
#include <limits>

namespace superdex::studio {

void PlaceExportedRenderModel(
    mochi::prefab::NestedSoftActorPrefab const& authored,
    mochi::prefab::NestedSoftActorPrefab& exported) {
  using namespace mochi;
  auto const [scale, rootFromModel] = prefab::GetRenderModelPlacement(authored, 1_r);
  exported.renderModelScale = scale / exported.scale;
  exported.renderModelRotation = rootFromModel.GetRotation();
  exported.renderModelTranslation = rootFromModel.GetTranslation();
}

RenderModelLink CheckRenderModelLink(
    mochi_renderer::DeformableMeshView renderMesh,
    mochi::MeshDataView const& visualMesh,
    ModelPlacement const& render,
    ModelPlacement const& shape) {
  using namespace mochi;
  if (visualMesh.IsEmpty()) {
    return {.reason = "The Mochi model has no visual mesh."};
  }
  if (!visualMesh.skinning.has_value()) {
    return {.reason = "The visual mesh has no deformation embedding."};
  }
  int const renderVertexCount = isize(renderMesh.restPositions) / 3;
  if (renderVertexCount != visualMesh.GetNumNodes()) {
    return {
        .reason = Format(
            "The render model has %d vertices, but the visual mesh has %d.",
            renderVertexCount,
            visualMesh.GetNumNodes())};
  }
  if (!std::equal(
          renderMesh.triangleIndices.begin(),
          renderMesh.triangleIndices.end(),
          visualMesh.connectivity.begin(),
          visualMesh.connectivity.end())) {
    return {.reason = "The render model's triangles differ from the visual mesh's."};
  }

  // Both placed in the actor frame, in Mochi's axes.
  CoordinateSpaceConverter const renderToMochi(
      mochi_renderer::RenderSpace(), CoordinateSpace::Default());
  // Bounds the size of a placed point and of each term placing it; float round-off scales with it.
  auto const placedMagnitude = [](ModelPlacement const& placement, Real3 const& point) {
    return Norm(placement.scale) * Norm(point) + Norm(placement.transform.GetTranslation());
  };
  real maxDistance = 0_r;
  real magnitude = 0_r;
  for (int node = 0; node < renderVertexCount; ++node) {
    Real3 const renderSource = renderToMochi.TranslationToOutput(
        Real3{
            renderMesh.restPositions[3 * node],
            renderMesh.restPositions[3 * node + 1],
            renderMesh.restPositions[3 * node + 2]});
    Real3 const visualSource{
        visualMesh.coordinates[3 * node],
        visualMesh.coordinates[3 * node + 1],
        visualMesh.coordinates[3 * node + 2]};
    Real3 const renderPoint = render.transform.TransformPoint(render.scale * renderSource);
    Real3 const visualPoint = shape.transform.TransformPoint(shape.scale * visualSource);
    maxDistance = Max(maxDistance, Norm(renderPoint - visualPoint));
    magnitude =
        Max(magnitude,
            Max(placedMagnitude(render, renderSource), placedMagnitude(shape, visualSource)));
  }
  // Relative to that size, so round-off passes wherever and however large the part is.
  real const tolerance = 1e-4_r * magnitude;
  if (maxDistance > tolerance) {
    return {
        .reason = Format(
            "The render model is up to %.3g m from the visual mesh: its offset or scale differs "
            "from the Mochi model's, or either file changed after embedding.",
            static_cast<double>(maxDistance))};
  }
  return {.linked = true};
}

// The barycentric weights of the point of triangle @p a, @p b, @p c closest to @p p.
static mochi::NdArray<float, 3> ClosestPointWeights(
    mochi::NdArray<float, 3> const& p,
    mochi::NdArray<float, 3> const& a,
    mochi::NdArray<float, 3> const& b,
    mochi::NdArray<float, 3> const& c) {
  using namespace mochi;
  auto const toSimd = [](NdArray<float, 3> const& v) { return ToSimd(StaticCast<Real3>(v), 1_r); };
  VDistanceSignParams sign;
  Vec4r barycentric;
  (void)VDistancePointTriangleSqr(toSimd(p), toSimd(a), toSimd(b), toSimd(c), sign, &barycentric);
  return StaticCast<NdArray<float, 3>>(ToReal3(barycentric));
}

void BindToSurface(
    mochi::Span<float const> renderPositions,
    mochi::Span<float const> surfacePositions,
    mochi::Span<int const> surfaceIndices,
    std::vector<int>& outVertices,
    std::vector<float>& outWeights) {
  using namespace mochi;
  auto const render = Unflatten<NdArray<float, 3> const>(renderPositions);
  auto const surface = Unflatten<NdArray<float, 3> const>(surfacePositions);
  int const numTriangles = isize(surfaceIndices) / 3;
  // Each triangle's bounding sphere skips the triangles farther than the closest one so far
  std::vector<NdArray<float, 3>> centers(numTriangles);
  std::vector<float> radii(numTriangles);
  for (int t = 0; t < numTriangles; ++t) {
    auto const& a = surface[surfaceIndices[3 * t]];
    auto const& b = surface[surfaceIndices[3 * t + 1]];
    auto const& c = surface[surfaceIndices[3 * t + 2]];
    centers[t] = (a + b + c) * (1.0f / 3.0f);
    radii[t] = Sqrt(Max(NormSqr(a - centers[t]), NormSqr(b - centers[t]), NormSqr(c - centers[t])));
  }
  outVertices.resize(3 * render.size());
  outWeights.resize(3 * render.size());
  for (int i = 0; i < isize(render); ++i) {
    float best = std::numeric_limits<float>::max();
    for (int t = 0; t < numTriangles; ++t) {
      if (Norm(render[i] - centers[t]) - radii[t] >= best) {
        continue;
      }
      Span<int const> const triangle = surfaceIndices.subspan(3 * t, 3);
      auto const weights = ClosestPointWeights(
          render[i], surface[triangle[0]], surface[triangle[1]], surface[triangle[2]]);
      auto const closest = weights[0] * surface[triangle[0]] + weights[1] * surface[triangle[1]] +
          weights[2] * surface[triangle[2]];
      float const distance = Norm(render[i] - closest);
      if (distance < best) {
        best = distance;
        for (int k = 0; k < 3; ++k) {
          outVertices[3 * i + k] = triangle[k];
          outWeights[3 * i + k] = weights[k];
        }
      }
    }
  }
}

} // namespace superdex::studio
