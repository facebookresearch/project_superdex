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

#include "rendering/deformable_surface.h"
#include "rendering/scene_stage.h"

#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_physics/mochi_physics.h>

#include <string>

namespace superdex::studio {

// True for the actor types SceneStage stages as deformable actors: soft, rod and shell actors.
[[nodiscard]] bool IsDeformableActorType(mochi::ActorType type);

// Mirrors one simulated deformable actor, or an articulated actor's skin surface, into the
// deforming meshes SceneStage staged for it: reads the deformed nodes of the meshes the staged
// actor was built from, a rod's pose and a shell's nodes, each step. Track, Untrack and Produce run
// on the simulation thread.
class DeformableActorSimSync {
 public:
  // Starts tracking `actor` and registers the node queries of `surfaces`. The updates target the
  // staged actor at `stagedIndex`, named `stagedName`, or, when `stagedIndex` is negative, the one
  // named `stagedName`. Returns false (and logs) if the queries cannot be registered, having
  // released any that were.
  bool
  Track(mochi::Actor& actor, DeformableSurfaces surfaces, int stagedIndex, std::string stagedName);
  // Cancels the queries. Call while the actor is still alive.
  void Untrack(mochi::Scene* scene);

  // Fills `update` with this step's deformed meshes of the tracked actor. Reuses its buffers.
  void Produce(
      mochi::Actor const& actor,
      mochi::CoordinateSpaceConverter const& editorToRenderer,
      DeformableMeshUpdate& update) const;

  [[nodiscard]] mochi::ActorHandle GetActorHandle() const {
    return _actor;
  }

 private:
  mochi::ActorHandle _actor;
  DeformableSurfaces _surfaces;
  int _stagedIndex = -1;
  std::string _stagedName;
  bool _isRod = false;
  bool _isShell = false;
  mochi::QueryHandle _nodePositions;
  mochi::QueryHandle _positions;
  mochi::QueryHandle _normals;
  mochi::QueryHandle _collisionPositions;
  mochi::QueryHandle _collisionNormals;
};

} // namespace superdex::studio
