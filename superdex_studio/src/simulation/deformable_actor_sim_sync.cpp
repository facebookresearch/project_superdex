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

#include "simulation/deformable_actor_sim_sync.h"

#include "simulation/deformable_surface_queries.h"

#include <tuple>
#include <utility>

namespace superdex::studio {

bool IsDeformableActorType(mochi::ActorType type) {
  switch (type) {
    case mochi::ActorType::Soft:
    case mochi::ActorType::Rod:
    case mochi::ActorType::Shell:
      return true;
    case mochi::ActorType::None:
    case mochi::ActorType::Rigid:
    case mochi::ActorType::Articulated:
    case mochi::ActorType::Count:
      break;
  }
  return false;
}

bool DeformableActorSimSync::Track(
    mochi::Actor& actor,
    DeformableSurfaces surfaces,
    int stagedIndex,
    std::string stagedName) {
  _actor = actor.GetHandle();
  _surfaces = surfaces;
  _stagedIndex = stagedIndex;
  _stagedName = std::move(stagedName);
  _isRod = actor.GetType() == mochi::ActorType::Rod;
  _isShell = actor.GetType() == mochi::ActorType::Shell;
  mochi::ErrorLog e;
  // A shell's point-cloud collider follows its nodes, which no surface query reports when it is
  // drawn with a visual mesh or contact skin.
  if (_isShell) {
    _nodePositions = actor.RegisterQuery(mochi::QueryType::NodePositions, e);
  }
  std::tie(_positions, _normals) = RegisterDeformableSurfaceQueries(actor, _surfaces.rendered, e);
  if (_surfaces.collision != _surfaces.rendered) {
    std::tie(_collisionPositions, _collisionNormals) =
        RegisterDeformableSurfaceQueries(actor, _surfaces.collision, e);
  }
  if (!e.IsOK()) {
    MOCHI_LOG_ERROR("Failed to register surface queries for '%s'", _stagedName.c_str());
    Untrack(actor.GetScene());
    return false;
  }
  return true;
}

void DeformableActorSimSync::Untrack(mochi::Scene* scene) {
  // Unregistered (invalid) handles are ignored.
  if (auto* actor = scene->GetActor(_actor)) {
    actor->CancelQuery(_nodePositions);
    actor->CancelQuery(_positions);
    actor->CancelQuery(_normals);
    actor->CancelQuery(_collisionPositions);
    actor->CancelQuery(_collisionNormals);
  }
}

void DeformableActorSimSync::Produce(
    mochi::Actor const& actor,
    mochi::CoordinateSpaceConverter const& editorToRenderer,
    DeformableMeshUpdate& update) const {
  MOCHI_ASSERT_VERBOSE(actor.GetHandle() == _actor);
  mochi::ErrorLog e;
  update.name = _stagedName;
  update.stagedIndex = _stagedIndex;
  update.worldTransform = actor.GetRootTransform();
  ReadDeformableSurfaceNodes(
      actor, _surfaces.rendered, editorToRenderer, update.positions, update.normals, e);
  if (_surfaces.collision != _surfaces.rendered) {
    ReadDeformableSurfaceNodes(
        actor,
        _surfaces.collision,
        editorToRenderer,
        update.collisionPositions,
        update.collisionNormals,
        e);
  } else {
    update.collisionPositions.clear();
    update.collisionNormals.clear();
  }
  update.nodes.clear();
  if (_isShell) {
    mochi::ErrorLog nodeError;
    mochi::Span<mochi::real const> const nodes = actor.GetNodePositionsLocal(nodeError);
    update.nodes.assign(nodes.begin(), nodes.end());
  }
  if (!_isRod) {
    update.rodPose.nodes.clear();
    update.rodPose.frameAxes.clear();
    return;
  }
  // Its own error: a failure reading the meshes must not drop the rod's pose.
  mochi::ErrorLog rodError;
  ReadRodPose(actor, update.rodPose, rodError);
  update.nodes = update.rodPose.nodes;
  // A centerline has no node queries, so its slot's positions come from the pose. Only a rod
  // without a visual mesh or contact skin draws its centerline in the render slot, and then also in
  // the shape slot.
  if (_surfaces.rendered == DeformableSurface::Centerline) {
    ConvertRodPoseNodes(update.rodPose, editorToRenderer, update.positions);
  } else if (_surfaces.collision == DeformableSurface::Centerline) {
    ConvertRodPoseNodes(update.rodPose, editorToRenderer, update.collisionPositions);
  }
}

} // namespace superdex::studio
