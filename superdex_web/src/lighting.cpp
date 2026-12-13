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

#include "lighting.h"

#include <mochi_renderer/ibl.h>
#include <mochi_renderer/path.h>
#include <mochi_renderer/resource_manager.h>
#include <mochi_renderer/scene.h>

#include <filament/IndirectLight.h>

#include <cstdio>

namespace superdex::web {

namespace {

// Studio's viewport (its background is GraphicsSettings::clearColor), but with the sun high
// overhead, so that a hand or an object above a table casts its shadow close beneath it, and the
// environment light at half Studio's, so that it does not glare off glossy table tops. The view
// is the renderer's default (shadows, MSAA 4x, filmic tone mapping) but for these.
LightingPreset MakeStudio() {
  LightingPreset preset;
  preset.showEnvironment = false;
  preset.background = {0.056f, 0.058f, 0.074f, 1.0f};
  // GTAO darkens large flat faces seen at grazing angles (a table's side goes black), so replays
  // rely on shadows alone.
  preset.view.ssaoEnabled = false;
  preset.view.bloomEnabled = false;
  preset.view.vignetteEnabled = false;
  preset.view.showSkybox = true;
  return preset;
}

// Studio's, half a stop brighter, so a render-only room reads as its reference picture does.
LightingPreset MakeRoom() {
  LightingPreset preset = MakeStudio();
  preset.view.exposure = 0.5f;
  return preset;
}

} // namespace

LightingPreset const& ViewerLighting() {
  // The renderer's default view.
  static LightingPreset const s_viewer;
  return s_viewer;
}

LightingPreset const& StudioLighting() {
  static LightingPreset const s_studio = MakeStudio();
  return s_studio;
}

LightingPreset const& RoomLighting() {
  static LightingPreset const s_room = MakeRoom();
  return s_room;
}

void SetUpLighting(LightingPreset const& preset, mochi_renderer::Scene& scene) {
  // Shows or hides the skybox there is before the new one replaces it: a preset that shows its
  // skybox sets showSkybox.
  scene.ApplyViewSettings(preset.view);
  scene.CreateSkybox(preset.background);
  scene.CreateSunlight(preset.sunIntensity, preset.sunDirection);
  scene.CreateIndirectLight();
  scene.CreateGroundPlane();
}

bool SetEnvironmentLight(
    LightingPreset const& preset,
    mochi_renderer::Scene& scene,
    mochi_renderer::ResourceManager& resources,
    std::string const& path) {
  mochi_renderer::IBL* ibl = resources.LoadIbl(mochi::Path(path));
  if (ibl == nullptr) {
    std::printf("[lighting] could not load the environment light %s\n", path.c_str());
    return false;
  }
  ibl->GetIndirectLight()->setIntensity(preset.iblIntensity);
  scene.SetIbl(ibl);
  if (!preset.showEnvironment) {
    // The environment lights the scene from behind a flat backdrop.
    scene.CreateSkybox(preset.background);
  }
  return true;
}

} // namespace superdex::web
