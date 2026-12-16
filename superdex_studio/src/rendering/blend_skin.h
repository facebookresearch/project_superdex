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

#include <mochi_renderer/type_conversions.h>

#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>

#include <math/mat4.h>

#include <vector>

namespace superdex::studio {

// A renderer-space transform as the bone matrix SetBoneMatrices expects: translation * rotation.
inline filament::math::mat4f ToFilamentMat4(mochi::TransformRT const& t) {
  return filament::math::mat4f::translation(mochi_renderer::ToFilament(t.GetTranslation())) *
      filament::math::mat4f{mochi_renderer::ToFilament(t.GetRotation())};
}

// The bone matrices that pose a mesh baked at rest in the frame @p worldFromRest by linear blend
// skinning, bone b moving from @p bindLinks[b] to @p links[b] (world transforms), in renderer space
// relative to that frame, as a skin's are (see ApplySkinnedJointPose).
inline std::vector<filament::math::mat4f> SkinBoneMatrices(
    mochi::TransformRT const& worldFromRest,
    mochi::Span<mochi::TransformRT const> links,
    mochi::Span<mochi::TransformRT const> bindLinks,
    mochi::CoordinateSpaceConverter const& converter) {
  mochi::TransformRT const restFromWorld = Invert(worldFromRest);
  auto const local = [&](mochi::TransformRT const& t) {
    return ToFilamentMat4(converter.TransformToOutput(restFromWorld * t));
  };
  std::vector<filament::math::mat4f> matrices;
  for (size_t b = 0; b < links.size() && b < bindLinks.size(); ++b) {
    matrices.push_back(local(links[b]) * inverse(local(bindLinks[b])));
  }
  return matrices;
}

// Blend skins @p rest (flat, 3 per vertex) by @p boneMatrices with @p weightsPerNode @p bones and
// @p weights per vertex: as points if @p w is 1, as directions if it is 0.
inline std::vector<float> BlendSkin(
    mochi::Span<float const> rest,
    mochi::Span<int const> bones,
    mochi::Span<float const> weights,
    int weightsPerNode,
    mochi::Span<filament::math::mat4f const> boneMatrices,
    float w) {
  std::vector<float> out(rest.size(), 0.0f);
  for (size_t v = 0; v < rest.size() / 3; ++v) {
    filament::math::float4 const x{rest[3 * v], rest[3 * v + 1], rest[3 * v + 2], w};
    for (size_t i = v * weightsPerNode; i < (v + 1) * weightsPerNode; ++i) {
      if (weights[i] > 0.0f && bones[i] < mochi::isize(boneMatrices)) {
        filament::math::float4 const y = weights[i] * (boneMatrices[bones[i]] * x);
        for (int c = 0; c < 3; ++c) {
          out[3 * v + c] += y[c];
        }
      }
    }
  }
  return out;
}

} // namespace superdex::studio
