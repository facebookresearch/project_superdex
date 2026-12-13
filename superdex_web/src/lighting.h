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

// The light and view the browser viewer and the offline replay host draw with.

#include <mochi_renderer/types.h>

#include <math/vec3.h>
#include <math/vec4.h>

#include <string>

namespace mochi_renderer {
class ResourceManager;
class Scene;
} // namespace mochi_renderer

namespace superdex::web {

/* @brief A sun, the environment light, a ground that only catches shadows, and the view's
 * post-processing. */
struct LightingPreset {
  float sunIntensity = 100'000.0f; // [lux]
  filament::math::float3 sunDirection = {0.25f, -1.0f, 0.3f}; // render space, Y up
  float iblIntensity = 15'000.0f; // [lux]
  /* Draw the environment behind the scene; otherwise the background is a flat color. */
  bool showEnvironment = true;
  /* The skybox until the environment light loads (the renderer's default green, which the viewer
   * shows for that moment), and the backdrop without the environment. */
  filament::math::float4 background = {0.0f, 1.0f, 0.0f, 1.0f};
  mochi_renderer::SceneViewSettings view;
};

/* @brief The browser viewer's own scenes, as they have always been drawn. */
[[nodiscard]] LightingPreset const& ViewerLighting();

/* @brief Replays, like Studio's viewport: its dark gray background and light, with the sun high
 * overhead, PCF shadows, MSAA 4x and filmic tone mapping, without SSAO, bloom or vignette. */
[[nodiscard]] LightingPreset const& StudioLighting();

/* @brief Replays drawn in a render-only room (a bundle's renderScene): Studio's light, exposure
 * +0.5 EV, as the room's reference picture (the replay viewer) reads. */
[[nodiscard]] LightingPreset const& RoomLighting();

/* @brief Sets up @p preset in @p scene: its view, sun, a flat ambient light until the environment
 * light loads, and the ground shadow catcher at height 0. Calling it again replaces the previous
 * preset's. */
void SetUpLighting(LightingPreset const& preset, mochi_renderer::Scene& scene);

/* @brief Loads the environment light at @p path into @p scene at @p preset's intensity, or returns
 * false after printing why. */
bool SetEnvironmentLight(
    LightingPreset const& preset,
    mochi_renderer::Scene& scene,
    mochi_renderer::ResourceManager& resources,
    std::string const& path);

} // namespace superdex::web
