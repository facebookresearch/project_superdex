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

// How a replay draws the overlays that a viewer explains in a legend.

#include <math/vec3.h>

#include <array>
#include <string_view>

namespace superdex::web {

struct OverlayStyle {
  std::string_view layer;
  /* What the legend says of the layer. */
  std::string_view legend;
  /* Of its see-through copies, their outlines and the legend, in sRGB. */
  filament::math::float3 color;
};

/* superdex_record_episodes' layers of the robots' end effectors: where the controllers are told to
 * hold them, and where the plan that a policy corrects has them. */
inline constexpr std::array<OverlayStyle, 2> kOverlayStyles{{
    {"lab/commanded", "commanded", {0.1f, 0.85f, 0.25f}},
    {"lab/plan", "planned", {0.1f, 0.35f, 1.0f}},
}};

/* The style of overlay layer @p layer, or null for one without a legend. */
[[nodiscard]] constexpr OverlayStyle const* FindOverlayStyle(std::string_view layer) {
  for (OverlayStyle const& style : kOverlayStyles) {
    if (style.layer == layer) {
      return &style;
    }
  }
  return nullptr;
}

} // namespace superdex::web
