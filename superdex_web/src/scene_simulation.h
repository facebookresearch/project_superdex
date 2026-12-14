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

// A view draws a simulated scene from what does not change once it loads, its SceneDescription, and
// from the frames the simulation records after its physics steps. The view's input goes back to the
// simulation as SceneInputs. Nothing a view draws reads the simulation itself, so the simulation
// can run beside the view (LocalSource) or elsewhere.

#include "tuner_scene.h"

#include <deque>
#include <functional>
#include <memory>
#include <string>

namespace superdex::web {

/* @brief The frames a view draws from, oldest first. */
class FrameQueue {
 public:
  /* @brief Adds @p frame after forgetting the frames at its time or later: a decision that starts
   * after an episode reset, which steps on its own, takes the reset's frames over, and the frame an
   * input records without a step, as on a paused scene, takes the place of the one at its time. */
  void Push(SceneFrame frame);
  /* @brief The frame nearest @p time, the later of two as near, or null when there is none. */
  [[nodiscard]] SceneFrame const* Find(double time) const;
  /* @brief Forgets the frames before the last one at or before @p time: views draw at their time or
   * later. */
  void ForgetBefore(double time);
  [[nodiscard]] SceneFrame const* GetNewest() const;
  [[nodiscard]] size_t GetSize() const;
  /* @brief The frames, oldest first, which the queue no longer holds. */
  [[nodiscard]] std::deque<SceneFrame> Take();

 private:
  std::deque<SceneFrame> _frames;
};

/* @brief What a view tells its scene's simulation. */
struct SceneInput {
  enum class Kind {
    /* @brief Drag body @ref index by @ref point, in its frame, toward @ref target. */
    Drag,
    /* @brief Drag soft or rod actor @ref index toward @ref target, by its simulation node nearest
     * @ref point, where it was grabbed in the world. */
    DragDeformable,
    ClearDrag,
    /* @brief Apply load @ref load with magnitude @ref value, or drive a pose path's point to
     * @ref point (DriveLoadTo), until ReleaseLoad. */
    DriveLoad,
    DriveLoadTo,
    ReleaseLoad,
    /* @brief Turn the script off, or back on (@ref on), which plays it from the start. */
    Script,
    /* @brief The time step is @ref value [s]. */
    TimeStep,
    /* @brief Record the skins' collision surfaces in the frames (@ref on), for a collision view. */
    SkinCollision,
  };
  Kind kind = Kind::ClearDrag;
  int index = -1;
  mochi::Real3 point = {};
  mochi::Real3 target = {};
  std::string load;
  double value = 0.0;
  bool on = false;
};

/* @brief How a @ref SceneSimulation plays its scene. */
struct SimulationOptions {
  /* @brief The tuner file, prefab or SuperDex scene that loads again for a loop or to play the
   * script from the start, or empty for a scene that cannot, such as a lab's. */
  std::string path;
  TunerSceneOptions scene;
  /* @brief Plays a script from the start when it ends. */
  bool loop = false;
};

/* @brief A scene simulated for a view: it plays a tuner file's or hands' script to its end, or
 * loops it, takes the view's inputs, and hands its frames to a sink on a clock that runs on across
 * loops. Events ("looped", "ended" with "error" when a loop failed to load) go to @p onEvent. */
class SceneSimulation {
 public:
  SceneSimulation(
      std::unique_ptr<TunerScene> scene,
      SimulationOptions options,
      std::function<void(std::string const& type, std::string const& error)> onEvent);

  /* @brief Where the frames go, the frame now first (see @ref TunerScene::SetFrameSink). */
  void SetFrameSink(std::function<void(SceneFrame&&)> sink);
  [[nodiscard]] SceneDescription const& GetDescription() const;
  /* @brief Steps by the time step; at the script's end, plays it from the start or says it ended.
   */
  void Step();
  [[nodiscard]] double GetTimeStep() const;
  /* @brief The frames' clock [s]: the scene's simulation time, plus the loops' before it. */
  [[nodiscard]] double GetTime() const;
  [[nodiscard]] double GetSceneTime() const;
  /* @brief Applies @p input; one that fails, such as a load that is not there, is printed. */
  void Apply(SceneInput const& input);

 private:
  // Loads the scene again from the start of its script.
  bool Reload(std::string& outError);
  void BindFrames();

  std::unique_ptr<TunerScene> _scene;
  SimulationOptions _options;
  std::function<void(std::string const&, std::string const&)> _onEvent;
  std::function<void(SceneFrame&&)> _sink;
  SceneDescription _description;
  // A tuner file, or a scene with hands, plays a script to its end.
  bool _scripted = false;
  bool _ended = false;
  // The frames' clock when the scene loaded.
  double _timeOffset = 0.0;
  bool _recordSkinCollision = false;
  // The deformable a drag holds, and the simulation node it holds it by (see
  // TunerScene::FindNearestNode).
  int _dragDeformable = -1;
  int _dragNode = -1;
};

/* @brief Where a view's scene comes from: its description and frames, the view's time, and where
 * the view's inputs go. */
class SceneSource {
 public:
  virtual ~SceneSource() = default;
  [[nodiscard]] virtual SceneDescription const& GetDescription() const = 0;
  /* @brief The view's time moves by a time step, and the frames reach it. */
  virtual void Step() = 0;
  [[nodiscard]] virtual double GetTimeStep() const = 0;
  /* @brief The view's time [s], on the frames' clock. */
  [[nodiscard]] virtual double GetTime() const = 0;
  /* @brief The scene's own simulation time there, which a loop starts over. */
  [[nodiscard]] virtual double GetSceneTime() const = 0;
  /* @brief The frame nearest @p time (see @ref FrameQueue::Find), or null. */
  [[nodiscard]] virtual SceneFrame const* FindFrame(double time) const = 0;
  virtual void Send(SceneInput const& input) = 0;
  /* @brief The source's part of the view's status, or empty. */
  [[nodiscard]] virtual std::string GetStatus() const {
    return {};
  }
};

/* @brief A view's scene simulated beside it: each step steps the simulation. */
[[nodiscard]] std::unique_ptr<SceneSource> CreateLocalSource(
    std::unique_ptr<SceneSimulation> simulation);

} // namespace superdex::web
