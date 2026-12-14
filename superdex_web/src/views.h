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

#include "scene_simulation.h"
#include "tuner_scene.h"
#include "viewer.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace superdex::web {

/* @brief A tuner file, prefab or SuperDex scene to show, see @ref TunerScene. */
struct TunerViewOptions {
  std::string path;
  TunerSceneOptions scene;
  /* @brief Replay the run from the start when its duration ends. */
  std::optional<bool> loop;
  /* @brief Unset: the camera frames the bodies. */
  std::optional<OrbitCamera> camera;
  /* @brief Draw each rigid body without a render model as its collision surface, as replays do,
   * instead of the edges of its bounds. */
  bool collisionStandIns = false;
};

/* @brief The viewer scene a "load" command names, or null with @p outError set: a scene built in
 * from the examples (see built_in_scenes.h), the path of a `.superdex_tuner` file or prefab, or a
 * JSON object with the file and options: {"file": <path>, "rate": <Hz>, "loop": <bool>, "camera":
 * {"target": [x, y, z], "yaw": <deg>, "pitch": <deg>, "distance": <m>}, "overrides": [[<JSON
 * path>, <value>], ...]}, or a replay bundle: {"replay": <manifest path>, "loop": <bool, true by
 * default>, "scene": <"auto" by default, or "none" for a barebones view without the render-only
 * room>} (see replay_scene.h), or a SuperDex Lab file played by its policy: {"lab": <path>,
 * "policy": <path, empty for zero actions>, "variant": <name, "train" by default>, "scene": <"auto"
 * by default, the room replays of the lab are drawn in; "none" for none; or a scene's name>,
 * "camera": ...} (see lab_scene.h). A camera's missing fields keep the default orbit. Paths are in
 * the module's file system. */
std::unique_ptr<ViewerScene> CreateViewerScene(std::string_view scene, std::string& outError);

std::unique_ptr<ViewerScene> CreateTunerView(
    TunerViewOptions const& options,
    std::string& outError);

/* @brief A view of the scene @p source gives (see scene_simulation.h), such as a lab's (see
 * lab_scene.h). @p options' path names the scene in its status; its scene options are not used. */
std::unique_ptr<ViewerScene> CreateTunerView(
    std::unique_ptr<SceneSource> source,
    TunerViewOptions const& options);

/* @brief The tuner file, prefab or SuperDex scene @p options name, simulated as they say, or null
 * with @p outError set. */
std::unique_ptr<SceneSimulation> LoadSimulation(
    TunerViewOptions const& options,
    std::string& outError);

/* @brief @p scene simulated for a view, its events posted to the host (see PostEvent). */
std::unique_ptr<SceneSimulation> CreateSimulation(
    std::unique_ptr<TunerScene> scene,
    SimulationOptions options);

} // namespace superdex::web
