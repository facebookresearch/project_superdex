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

#include <superdex_recorder/export.h>
#include <superdex_recorder/frame_bank.h>

#include <mochi_core/utils/error.h>
#include <mochi_physics/cpp_api/mochi_scene.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace superdex::recorder {

class EpisodeReader;

/** @brief A recorded actor and the scene actor that it binds to. */
struct RecordedActor {
  /** @brief Recorded data path, such as "data/physics/actors/cube". */
  std::string path;
  /** @brief The actor's name when it was recorded. */
  std::string runtimeName;
  /** @brief Handle of the bound actor in the destination scene. */
  mochi::ActorHandle handle;
  /** @brief Recorded actor type, checked against the destination actor. */
  mochi::ActorType type = mochi::ActorType::None;
  /** @brief Whether the actor was recorded as static. */
  bool isStatic = false;
};

/** @brief Finds the scene actor of each recorded actor. Returns them sorted by path.
 * Scene actors must have unique names. An actor with a recorded spawn name binds by spawn name
 * plus '/' plus runtime name, then spawn name alone, then runtime name; other actors bind by
 * runtime name. A nested soft actor binds by its local name within the articulated actor its
 * recorded articulated actor binds to. Fails if a recorded actor has no scene actor or one of
 * another type, or if two bind to one scene actor.
 * It reads a recording, so it is in superdex_recorder_physics; the rest of this file is in
 * superdex_recorder_banks, which needs no recording reader. */
std::vector<RecordedActor>
BindRecordedActors(mochi::Scene& scene, EpisodeReader const& recording, mochi::Error& error);

/** @brief Restores a scene to the end of any recorded step.
 * Each restore sets the scene clock, each actor's state through the public setters, pose-controller
 * targets, and external forces, then takes a zero step. It does not rebuild geometry, reapply
 * physical parameters, or restore robotics controllers' internal state. The integrator starts
 * afresh from the restored state. Nested soft actors restore their recorded deformation at zero
 * deformation velocity, as those velocities are not recorded. Friction preload is not recorded, so
 * resumed contacts with elasto-plastic friction start without friction anchors and may slip before
 * they hold again. This is not a bitwise simulation checkpoint. Static actors move to their
 * recorded pose at the selected frame, at rest. Motion pending for the next step is not replayed.
 * The scene must outlive the restorer. */
class SUPERDEX_RECORDER_API EpisodeRestorer final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(EpisodeRestorer)

 public:
  /** @brief Binds a recorded episode to a scene, as @ref BindRecordedActors does.
   * Static scene actors must match their first recorded poses, and every dynamic actor that is not
   * nested must have been recorded. Restoring a frame applies each robot's joint effort recorded
   * for the step after it, which holds until the next recorded effort. Actors that were spawned or
   * destroyed during the episode are not supported. The reader is needed only during creation;
   * failure returns nullptr and sets error. Like @ref BindRecordedActors, this overload is in
   * the superdex_recorder_physics library. */
  static std::unique_ptr<EpisodeRestorer>
  Create(mochi::Scene& scene, EpisodeReader const& recording, mochi::Error& error);

  /** @brief Binds a bank's actors once and keeps shared ownership of the bank.
   * Every episode must list the same actors, with state arrays matching the scene actors' degrees
   * of freedom. A restore places each static actor at the selected frame's pose. Dynamic scene
   * actors that the bank does not hold keep their state, though a restore may wake them. Failure
   * returns nullptr and sets error. */
  static std::unique_ptr<EpisodeRestorer>
  Create(mochi::Scene& scene, std::shared_ptr<FrameBank const> bank, mochi::Error& error);
  ~EpisodeRestorer();

  /** @brief Recorded frame numbers of the first episode, by zero-based frame index. */
  [[nodiscard]] std::vector<int64_t> const& GetFrames() const;

  /** @brief Bound actors sorted by recorded path, including static actors. */
  [[nodiscard]] std::vector<RecordedActor> const& GetActors() const;

  /** @brief Restores a zero-based frame index in the first episode, not a recorded frame number.
   * The final mochi::Scene::Step(0) runs pre/post-step callbacks, which may change restored forces
   * or other scene state. */
  void RestoreFrame(size_t frameIndex, mochi::Error& error);

  /** @brief Restores a zero-based frame index in a zero-based bank episode.
   * Out-of-range indices and destroyed bound actors set error. A failed restore may have already
   * changed the scene clock or some actors. The final mochi::Scene::Step(0) runs pre/post-step
   * callbacks, which may change restored forces or other scene state. */
  void RestoreFrame(size_t episode, size_t frameIndex, mochi::Error& error);

 private:
  EpisodeRestorer(
      mochi::Scene& scene,
      std::shared_ptr<FrameBank const> bank,
      std::vector<RecordedActor> actors);

  mochi::Scene& _scene;
  std::shared_ptr<FrameBank const> _bank;
  std::vector<int64_t> _frames;
  std::vector<RecordedActor> _recordedActors;
  /* DOF indices 0, 1, ..., for every restore. */
  std::vector<int> _dofIndices;
};

} // namespace superdex::recorder
