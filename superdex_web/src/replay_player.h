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

#include "viewer.h"

#include <superdex_replay/bundle.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace superdex::web {

/* @brief Studio's ground grid on a scene's ground: a square from `corner`, `size` wide, with metre
 * lines across it and 0.1 m lines within `fineLo`..`fineHi`, `radius` thick [m]. */
struct GroundGrid {
  float corner[2] = {-0.5f, -0.5f};
  float size[2] = {1.0f, 1.0f};
  float fineLo[2] = {-0.5f, -0.5f};
  float fineHi[2] = {0.5f, 0.5f};
  float radius = 0.0005f;
};

/* @brief The grid for a scene whose bounds on the ground are @p lo..@p hi and whose largest extent
 * is @p extent: the bounds with a margin as large as the scene (0.25 to 1 m), out to half metres
 * for a scene under 1 m and whole metres otherwise, @p minSize to 12 m wide. Fine lines cover the
 * margin and at least @p minSize around the scene; lines thicken with the scene from 0.5 to 1.5 mm.
 * The twin of superdex_studio's FitGroundGrid (rendering/viewport.cpp): keep the two in step. */
[[nodiscard]] GroundGrid
FitGroundGrid(float const lo[2], float const hi[2], float extent, float minSize);

/* @brief A ground grid line at `offset` along `axis`, from `from` to `to` along the other [m]. */
struct GridLine {
  int axis = 0;
  float offset = 0.0f;
  float from = 0.0f;
  float to = 0.0f;
  bool metre = false;
};

/* @brief @p grid's lines: one at every whole metre across it, and one every @p spacing from its
 * corner within its fine region, at most 1,024 each way and none on a metre line. The twin of
 * superdex_studio's DrawGroundGrid (rendering/viewport.cpp): keep the two in step. */
[[nodiscard]] std::vector<GridLine> GetGridLines(GroundGrid const& grid, float spacing);

/* @brief A replay bundle's playback without drawing it (replay/README.md): the clock, which Step
 * advances, looping unless SetLoop turns that off; the shot the camera follows, the first at the
 * start, until the host's pointer moves it; the overlay layers shown; and what the world bodies
 * draw, "render" (the default), "collision" or "both". ReplayScene draws it; tests run it without
 * a renderer.
 *
 * Commands (RunCommand): "seek" {"time"}, "episode" {"index"}, "shot" {"name"}, "layers"
 * {"<layer>": bool} and "show" {"mode"}. Describe adds "duration", "episodes", "shots", "shot",
 * "loop", "layers" and "show". */
class ReplayPlayer : public ViewerScene {
 public:
  /* @brief Plays the bundle whose manifest is at @p manifestPath; false with @p outError set.
   * @p scene is the "scene" option (replay README.md, Scenes): "auto" draws the bundle's
   * render-only scene, "none" draws it barebones (replay::ApplySceneOption). */
  bool
  Open(std::string const& manifestPath, std::string& outError, std::string const& scene = "auto");

  [[nodiscard]] double GetTimeStep() const override;
  bool SetTimeStep(double timeStep) override;
  void Step() override;
  [[nodiscard]] double GetSimulationTime() const override;
  [[nodiscard]] OrbitCamera GetInitialCamera() const override;
  [[nodiscard]] std::string GetStatus() const override;
  void Describe(picojson::object& outResult) const override;
  bool RunCommand(std::string const& op, picojson::object const& args, picojson::object& outResult)
      override;
  bool GetDirectedCamera(OrbitCamera& outCamera, double& outFovDegrees) const override;
  void OnCameraMoved() override;

  /* @brief With @p loop, playback wraps to the start at the end; otherwise it stops there. Either
   * way @p onEvent, if set, hears of it: "looped", or "ended" once. */
  void SetLoop(bool loop, std::function<void(std::string const&)> onEvent = {});

  /* @brief Moves the playback clock to @p time [s], clamped to the playlist. */
  void Seek(double time);
  [[nodiscard]] double GetDuration() const;
  /* @brief The render-only scene the replay draws in (its stage's renderScene), or empty. */
  [[nodiscard]] std::string const& GetRenderScene() const {
    return _bundle.stage.renderScene;
  }
  /* @brief Shot @p shot's camera at the current time, in simulation coordinates. */
  [[nodiscard]] replay::Camera GetShotCamera(int shot) const;
  /* @brief Shows or hides an overlay layer; false, changing nothing, if the bundle has no such
   * layer.
   */
  bool ShowLayer(std::string const& layer, bool shown);
  /* @brief Draws "render", "collision" or "both" (see above); false for another @p mode. */
  bool SetShow(std::string const& mode);

 protected:
  // What the world bodies draw: render models, collision meshes, or both (see above).
  enum class Show { Render, Collision, Both };

  [[nodiscard]] std::string InBundle(std::string const& file) const;
  [[nodiscard]] bool IsShown(replay::Body const& body) const;

  replay::Bundle _bundle;
  double _time = 0.0;
  GroundGrid _grid;
  Show _show = Show::Render;

 private:
  [[nodiscard]] int FindShot(std::string const& name) const;
  [[nodiscard]] picojson::value LayersToJson() const;

  std::string _folder;
  double _timeStep = 1.0 / 60.0;
  bool _loop = true;
  bool _ended = false;
  std::function<void(std::string const&)> _onEvent;
  // The shot the camera follows, or -1 once the host's pointer has moved it.
  int _shot = -1;
  // Each overlay layer, and whether it is shown.
  std::map<std::string, bool> _layers;
};

} // namespace superdex::web
