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
#include <mochi_renderer/path.h>
#include <mochi_renderer/resource.h>
#include <mochi_renderer/resource_manager.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/scene_object.h>
#include <mochi_renderer/type_conversions.h>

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
  return render.scene->AddSceneObjectToScene(model->GetInstance());
}

} // namespace superdex::web
