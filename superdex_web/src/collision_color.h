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

// Collision meshes' colors, as Studio picks them: one flat color per collider, with its triangles'
// edges in a lighter or darker shade of it.

#include <math/vec3.h>

#include <string_view>

namespace superdex::web {

/* @brief A collider's color by Studio's rule (HashStringToColor): the CRC-32 of @p key, the hash
 * Dear ImGui's ImHashStr computes, its low three bytes as red, green and blue. Replays key it on a
 * body's entity path, tuner scenes on a body's name. */
[[nodiscard]] filament::math::float3 CollisionColor(std::string_view key);

/* @brief The color of a collision surface's triangle edges, as Studio draws them
 * (WireframeColorForSurface): the surface's hue and saturation, half a unit of value darker, or
 * lighter for a surface darker than half. */
[[nodiscard]] filament::math::float3 CollisionEdgeColor(filament::math::float3 const& surface);

} // namespace superdex::web
