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

#include <superdex_lab/task_env_config.h>

#include <mochi_physics/mochi_physics.h>

#include <picojson/picojson.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace superdex::robotics {
class BotScene;
} // namespace superdex::robotics

namespace superdex::lab {

/// A recording of a scene's surfaces for a meshcat clip (tools/clips/make_clip.py), in
/// superdex_clip's format. Construction writes mesh_<i>.bin per actor with a surface (an
/// articulated actor's own surface is a skin, so its links stand for it): int32 node and triangle
/// counts, float32 local positions, int32 triangles. Recorded from a BotScene, the actors without a
/// surface that it draws a render model for (e.g. a bot's shapeless mount link) are recorded too,
/// with an empty mesh (zero nodes and triangles). Each Capture appends a frame to poses.bin
/// (float32 [actors][7]: x y z qx qy qz qw in the world) and markers.bin (float32 [markers][3]).
/// Finish writes meta.json: the caller's keys plus "actors" and "frames".
class ClipRecording {
 public:
  ClipRecording(mochi::Scene& scene, std::filesystem::path out);
  /// As the scene overload, on `bots`' scene, plus its actors without a surface that have a render
  /// model; each actor's meta.json entry also gets the render model `bots` draws for it
  /// (BotScene::FindRenderModel), where it has one: "renderModel" with "file", and the model's
  /// "rotation" (x y z w), "translation" and "scale" in the actor's frame.
  ClipRecording(robotics::BotScene const& bots, std::filesystem::path out);

  /// Captures from `scene` from now on: a rebuild of the recorded scene (e.g. an env built for
  /// another episode's startup DR), whose recorded actors (those with a surface, and the recorded
  /// render-only ones) must have the recorded names in the recorded order. The meshes stay those
  /// written at construction. Returns false, changing nothing, when the actors differ.
  [[nodiscard]] bool Rebind(mochi::Scene& scene);
  /// The actors whose surface in a scene Rebind took differs from the mesh written at construction
  /// (e.g. a startup DR of object or link size), in the order first seen; the clip draws them with
  /// the written meshes regardless.
  [[nodiscard]] std::vector<std::string> const& StaleMeshes() const {
    return _staleMeshes;
  }

  [[nodiscard]] std::size_t Actors() const {
    return _actors.size();
  }
  [[nodiscard]] int Frames() const {
    return _frames;
  }
  void Capture(std::vector<mochi::Real3> const& markers);
  void Finish(picojson::object meta);

 private:
  ClipRecording(
      mochi::Scene& scene,
      std::filesystem::path out,
      std::vector<std::string> renderOnly);

  std::filesystem::path _out;
  std::vector<std::string> _renderOnly;
  std::vector<mochi::Actor*> _actors;
  std::vector<std::string> _names;
  std::vector<std::vector<float>> _written;
  std::vector<std::string> _staleMeshes;
  picojson::array _actorMeta;
  std::ofstream _poses;
  std::ofstream _markers;
  int _frames = 0;
};

/// superdex_clip's poses: adds "goal.target" to an empty `markers`, and "arm.tcp" to an empty
/// `tracked` when `markers` then has one, each only when `knows` it. Returns the problem, or empty:
/// a name of `markers`, `tracked` or `extra` that `knows` refuses ("the lab has no pose '<name>'"),
/// or more tracked poses than markers.
[[nodiscard]] std::string ResolveClipPoses(
    std::function<bool(std::string const&)> const& knows,
    std::vector<std::string>& markers,
    std::vector<std::string>& tracked,
    std::vector<std::string> const& extra);

/// The goal superdex_clip draws for a lab given no --marker: for the first enabled command whose
/// params name an "object", the first of "<name>.pose", "<name>.goal" and "<name>.target" that
/// `knows` knows, as the marker, and the object, when `knows` knows it, as the tracked pose (empty
/// otherwise). Both empty when no command fits.
[[nodiscard]] std::pair<std::string, std::string> DefaultGoalPoses(
    std::vector<CommandSpec> const& commands,
    std::function<bool(std::string const&)> const& knows);

/// The --scalar names that record the state of each marker's command: for a marker
/// "<command>.<output>" (no "SLOT:" prefix) naming one of `commands`, every value of every one of
/// `outputs` ({name, number of values}) named "<command>.*", as "<name>" for a one-value output and
/// "<name>[i]" otherwise, in `outputs`' order, each once.
[[nodiscard]] std::vector<std::string> GoalScalarNames(
    std::vector<std::string> const& markers,
    std::vector<CommandSpec> const& commands,
    std::vector<std::pair<std::string, std::size_t>> const& outputs);

/// A superdex_clip --scalar: value `index` of component output `output`.
struct ClipScalar {
  std::string output;
  std::size_t index = 0;
};

/// superdex_clip's --scalar `name`, "<instance>.<output>" (a one-value output) or
/// "<instance>.<output>[i]" (value i), into `scalar`; `width` gives an output's number of values,
/// or nothing for a name the lab has no output of. Returns the problem, or empty: an "[i]" that is
/// not a decimal index ending the name, an output the lab lacks, an index past the output's values,
/// or an output of several values named without "[i]".
[[nodiscard]] std::string ResolveClipScalar(
    std::string const& name,
    std::function<std::optional<std::size_t>(std::string const&)> const& width,
    ClipScalar& scalar);

} // namespace superdex::lab
