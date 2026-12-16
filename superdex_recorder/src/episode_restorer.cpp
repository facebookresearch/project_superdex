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

#include <superdex_recorder/episode_restorer.h>

#include "actor_binding.h"

#include "formatted_error.h"

#include <mochi_core/utils/quaternion_utils.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::recorder {
namespace {

using mochi::operator""_r;

using Values = mochi::DynamicArray<mochi::real>;

mochi::Real3 GetXyz(Values const& values, size_t frameIndex) {
  size_t const offset = 3 * frameIndex;
  return {values[offset], values[offset + 1], values[offset + 2]};
}

mochi::Quaternion GetXyzw(Values const& values, size_t frameIndex) {
  size_t const offset = 4 * frameIndex;
  return mochi::Quaternion{
      values[offset], values[offset + 1], values[offset + 2], values[offset + 3]};
}

mochi::Span<mochi::real const>
GetFrameValues(Values const& values, size_t frameIndex, size_t width) {
  return {values.data() + frameIndex * width, width};
}

mochi::TransformRT GetWorldFromCom(BankActor const& actor, size_t frameIndex) {
  return mochi::TransformRT{
      GetXyzw(actor.rootRotations, frameIndex), GetXyz(actor.comTranslations, frameIndex)};
}

mochi::TransformRT GetWorldFromRoot(BankActor const& actor, size_t frameIndex) {
  return mochi::TransformRT{
      GetXyzw(actor.rootRotations, frameIndex), GetXyz(actor.rootTranslations, frameIndex)};
}

bool HasFrames(Values const& values, size_t width, size_t numFrames) {
  return values.size() == width * numFrames;
}

bool HasStatePerFrame(
    BankActor const& actor,
    mochi::ActorType type,
    mochi::Actor const& sceneActor,
    size_t numFrames) {
  if (actor.isStatic) {
    size_t const numRows = actor.rootTranslations.size() == 3 ? 1 : numFrames;
    return !sceneActor.IsNestedSoftActor() && HasFrames(actor.rootRotations, 4, numRows) &&
        HasFrames(actor.rootTranslations, 3, numRows);
  }
  if (type == mochi::ActorType::Rigid) {
    return HasFrames(actor.rootRotations, 4, numFrames) &&
        HasFrames(actor.comTranslations, 3, numFrames) &&
        HasFrames(actor.linearVelocities, 3, numFrames) &&
        HasFrames(actor.angularVelocities, 3, numFrames);
  }
  auto const numDofs = static_cast<size_t>(sceneActor.GetNumDofs());
  bool const hasRoot = HasFrames(actor.rootRotations, 4, numFrames) &&
      HasFrames(actor.rootTranslations, 3, numFrames);
  if (type == mochi::ActorType::Soft) {
    return hasRoot && HasFrames(actor.displacements, numDofs, numFrames) &&
        (sceneActor.IsNestedSoftActor()
             // Restored as displacements, so not a ROM actor's reduced DoFs
             ? actor.nodeVelocities.empty() && sceneActor.GetMesh().coordinates.size() == numDofs
             : HasFrames(actor.nodeVelocities, numDofs, numFrames));
  }
  if (type == mochi::ActorType::Rod) {
    auto const mesh = sceneActor.GetMesh();
    return hasRoot && HasFrames(actor.displacements, mesh.coordinates.size(), numFrames) &&
        HasFrames(
               actor.elementFrameAxes, 3 * static_cast<size_t>(mesh.GetNumElements()), numFrames) &&
        HasFrames(actor.nodeVelocities, numDofs, numFrames);
  }
  return hasRoot && HasFrames(actor.jointPositions, numDofs, numFrames) &&
      HasFrames(actor.jointVelocities, numDofs, numFrames) &&
      (actor.controllerTargets.empty() || HasFrames(actor.controllerTargets, numDofs, numFrames)) &&
      (actor.jointEfforts.empty() || HasFrames(actor.jointEfforts, numDofs, numFrames));
}

/* Checks that an episode holds the state of each bound actor at each frame, as wide as the scene
 * actor. */
void ValidateStates(
    mochi::Scene& scene,
    BankEpisode const& episode,
    std::vector<RecordedActor> const& recorded,
    mochi::Error& error) {
  size_t const numFrames = episode.frames.size();
  MOCHI_ERROR_IF(
      numFrames == 0 || episode.simulationTimesSec.size() != numFrames ||
          episode.stepDtsSec.size() != numFrames || episode.actors.size() != recorded.size(),
      error,
      "A bank episode has no valid frames or other actors.");
  for (size_t i = 0; i < recorded.size() && error.IsOK(); ++i) {
    mochi::Actor const* const sceneActor = scene.GetActor(recorded[i].handle);
    if (sceneActor == nullptr) {
      MOCHI_ERROR_SET(error, "A recorded actor was destroyed.");
      return;
    }
    if (!HasStatePerFrame(episode.actors[i], recorded[i].type, *sceneActor, numFrames)) {
      SUPERDEX_ERROR_SET(
          error,
          "Recorded states of '%s' do not match the degrees of freedom of scene actor '%s'.",
          recorded[i].path.c_str(),
          sceneActor->GetName());
    }
  }
}

bool HaveSameActors(BankEpisode const& a, BankEpisode const& b) {
  return std::equal(
      a.actors.begin(),
      a.actors.end(),
      b.actors.begin(),
      b.actors.end(),
      [](BankActor const& x, BankActor const& y) {
        return x.path == y.path && x.runtimeName == y.runtimeName && x.spawnName == y.spawnName &&
            x.type == y.type && x.isStatic == y.isStatic;
      });
}

} // namespace

namespace detail {

std::optional<mochi::ActorType> ParseActorType(std::string_view name) {
  if (name == "rigid") {
    return mochi::ActorType::Rigid;
  }
  if (name == "articulated") {
    return mochi::ActorType::Articulated;
  }
  if (name == "soft") {
    return mochi::ActorType::Soft;
  }
  if (name == "rod") {
    return mochi::ActorType::Rod;
  }
  return std::nullopt;
}

std::vector<RecordedActor>
BindActors(mochi::Scene& scene, mochi::DynamicArray<BankActor> const& actors, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::map<std::string, mochi::Actor*, std::less<>> sceneActors;
  ForEachTopLevelActor(scene, [&](std::string const& name, mochi::Actor& actor) {
    if (!sceneActors.emplace(name, &actor).second) {
      SUPERDEX_ERROR_SET(error, "Restoring requires unique actor names: '%s'.", name.c_str());
    }
  });
  MOCHI_ERROR_RETURN(error, {});

  // Loading a task names a spawn's bodies "<spawn name>/<name>", and a spawned bot after its spawn.
  auto const findByName = [&](BankActor const& banked, bool ofRecordedType) -> mochi::Actor* {
    std::string const runtimeName{banked.runtimeName};
    std::string const spawnName{banked.spawnName};
    for (std::string const& candidate : spawnName.empty()
             ? std::vector<std::string>{runtimeName}
             : std::vector<std::string>{spawnName + "/" + runtimeName, spawnName, runtimeName}) {
      auto const actor = sceneActors.find(candidate);
      if (actor != sceneActors.end() &&
          (!ofRecordedType || actor->second->GetType() == ParseActorType(banked.type))) {
        return actor->second;
      }
    }
    return nullptr;
  };
  // Bind by name to an actor of the recorded type, then each remaining actor as a nested soft
  // actor, "<articulated>/<local name>", by its local name among those of a bound articulated actor
  // whose runtime name prefixes its own (or is empty: Mochi names an unnamed one's nested soft
  // actors itself). An actor still unbound binds to one of another type, which fails below.
  auto const localName = [](std::string_view name) { return name.substr(name.rfind('/') + 1); };
  std::vector<mochi::Actor*> bound(actors.size(), nullptr);
  for (size_t i = 0; i < actors.size(); ++i) {
    bound[i] = findByName(actors[i], /*ofRecordedType=*/true);
  }
  for (size_t i = 0; i < actors.size(); ++i) {
    std::string const name{actors[i].runtimeName};
    for (size_t parent = 0; bound[i] == nullptr && parent < actors.size(); ++parent) {
      std::string const parentName{actors[parent].runtimeName};
      if (bound[parent] == nullptr || bound[parent]->GetType() != mochi::ActorType::Articulated ||
          actors[parent].spawnName != actors[i].spawnName ||
          !(parentName.empty() || name.starts_with(parentName + "/"))) {
        continue;
      }
      for (mochi::ActorHandle const soft : bound[parent]->GetNestedSoftActors(error)) {
        if (localName(scene.GetActor(soft)->GetName()) == localName(name)) {
          bound[i] = scene.GetActor(soft);
        }
      }
    }
  }

  std::vector<RecordedActor> recorded;
  std::map<mochi::Actor const*, std::string> boundPaths;
  for (size_t i = 0; i < actors.size(); ++i) {
    BankActor const& banked = actors[i];
    std::string const path{banked.path};
    std::string const runtimeName{banked.runtimeName};
    bound[i] = bound[i] != nullptr ? bound[i] : findByName(banked, /*ofRecordedType=*/false);
    if (bound[i] == nullptr) {
      std::string const name = banked.spawnName.empty()
          ? runtimeName
          : std::string(banked.spawnName) + "/" + runtimeName;
      SUPERDEX_ERROR_SET(error, "Scene is missing recorded actor '%s'.", name.c_str());
      return {};
    }
    mochi::Actor const& actor = *bound[i];
    if (auto const [other, inserted] = boundPaths.emplace(&actor, path); !inserted) {
      SUPERDEX_ERROR_SET(
          error,
          "Recorded actors '%s' and '%s' both bind to scene actor '%s'.",
          other->second.c_str(),
          path.c_str(),
          actor.GetName());
      return {};
    }
    if (ParseActorType(banked.type) != actor.GetType()) {
      SUPERDEX_ERROR_SET(
          error,
          "Actor '%s' was recorded as %s, but the scene actor is not.",
          runtimeName.c_str(),
          banked.type.c_str());
      return {};
    }
    recorded.push_back({
        .path = path,
        .runtimeName = runtimeName,
        .handle = actor.GetHandle(),
        .type = actor.GetType(),
        .isStatic = banked.isStatic,
    });
  }
  return recorded;
}

} // namespace detail

std::unique_ptr<EpisodeRestorer> EpisodeRestorer::Create(
    mochi::Scene& scene,
    std::shared_ptr<FrameBank const> bank,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(bank == nullptr || bank->episodes.empty(), error, "The bank has no episodes.");
  MOCHI_ERROR_RETURN(error, nullptr);
  std::vector<RecordedActor> recorded = detail::BindActors(scene, bank->episodes[0].actors, error);
  for (size_t e = 0; e < bank->episodes.size() && error.IsOK(); ++e) {
    if (!HaveSameActors(bank->episodes[e], bank->episodes[0])) {
      SUPERDEX_ERROR_SET(error, "Bank episode %zu lists other actors than episode 0.", e);
    }
    ValidateStates(scene, bank->episodes[e], recorded, error);
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::unique_ptr<EpisodeRestorer>{
      new EpisodeRestorer{scene, std::move(bank), std::move(recorded)}};
}

EpisodeRestorer::EpisodeRestorer(
    mochi::Scene& scene,
    std::shared_ptr<FrameBank const> bank,
    std::vector<RecordedActor> actors)
    : _scene{scene},
      _bank{std::move(bank)},
      _frames(_bank->episodes[0].frames.begin(), _bank->episodes[0].frames.end()),
      _recordedActors{std::move(actors)} {
  int maxDofs = 0;
  for (RecordedActor const& actor : _recordedActors) {
    maxDofs = std::max(maxDofs, _scene.GetActor(actor.handle)->GetNumDofs());
  }
  _dofIndices.resize(static_cast<size_t>(maxDofs));
  std::iota(_dofIndices.begin(), _dofIndices.end(), 0);
}

EpisodeRestorer::~EpisodeRestorer() = default;

std::vector<int64_t> const& EpisodeRestorer::GetFrames() const {
  return _frames;
}

std::vector<RecordedActor> const& EpisodeRestorer::GetActors() const {
  return _recordedActors;
}

void EpisodeRestorer::RestoreFrame(size_t frameIndex, mochi::Error& error) {
  RestoreFrame(0, frameIndex, error);
}

void EpisodeRestorer::RestoreFrame(size_t episodeIndex, size_t frameIndex, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(episodeIndex >= _bank->episodes.size(), error, "Episode index is out of range.");
  MOCHI_ERROR_RETURN(error);
  BankEpisode const& episode = _bank->episodes[episodeIndex];
  MOCHI_ERROR_IF(frameIndex >= episode.frames.size(), error, "Frame index is out of range.");
  MOCHI_ERROR_RETURN(error);
  mochi::experimental::SetSimulationTime(
      &_scene, episode.simulationTimesSec[frameIndex], episode.stepDtsSec[frameIndex], error);
  // Nested soft actors go last: restoring one skins its nodes by its articulated actor's pose.
  std::vector<size_t> nestedSoftActors;
  for (size_t i = 0; i < _recordedActors.size(); ++i) {
    BankActor const& actor = episode.actors[i];
    mochi::Actor* const sceneActor = _scene.GetActor(_recordedActors[i].handle);
    MOCHI_ERROR_IF(sceneActor == nullptr, error, "A restored actor was destroyed.");
    MOCHI_ERROR_RETURN(error);
    // External forces persist until replaced, so clear any left from before the restore.
    sceneActor->ClearExternalForces();
    if (sceneActor->IsNestedSoftActor()) {
      nestedSoftActors.push_back(i);
      continue;
    }
    if (actor.isStatic) {
      sceneActor->SetRootTransform(GetWorldFromRoot(actor, GetBankRow(actor, frameIndex)), error);
      // Zero velocity places the actor at once; otherwise Mochi sweeps it there over the next step.
      sceneActor->SetVelocity(mochi::Real3{0_r, 0_r, 0_r}, mochi::Real3{0_r, 0_r, 0_r}, error);
      continue;
    }
    if (_recordedActors[i].type == mochi::ActorType::Rigid) {
      sceneActor->SetCenterOfMassTransform(GetWorldFromCom(actor, frameIndex), error);
      sceneActor->SetVelocity(
          GetXyz(actor.linearVelocities, frameIndex),
          GetXyz(actor.angularVelocities, frameIndex),
          error);
      continue;
    }

    auto const numDofs = static_cast<size_t>(sceneActor->GetNumDofs());
    sceneActor->SetRootTransform(GetWorldFromRoot(actor, frameIndex), error);
    mochi::ActorType const type = _recordedActors[i].type;
    if (type == mochi::ActorType::Soft || type == mochi::ActorType::Rod) {
      if (type == mochi::ActorType::Rod) {
        auto const mesh = sceneActor->GetMesh();
        sceneActor->SetRodPose(
            GetFrameValues(actor.displacements, frameIndex, mesh.coordinates.size()),
            GetFrameValues(
                actor.elementFrameAxes, frameIndex, 3 * static_cast<size_t>(mesh.GetNumElements())),
            error);
      } else {
        sceneActor->SetDisplacements(
            GetFrameValues(actor.displacements, frameIndex, numDofs), error);
      }
      sceneActor->SetNodeVelocitiesLocal(
          GetFrameValues(actor.nodeVelocities, frameIndex, numDofs), error);
      continue;
    }
    sceneActor->SetArticulatedPoseFromJoints(
        GetFrameValues(actor.jointPositions, frameIndex, numDofs), error);
    sceneActor->SetArticulatedJointVelocities(
        GetFrameValues(actor.jointVelocities, frameIndex, numDofs), error);
    // The pose setter resets the target, so set it afterwards.
    if (!actor.controllerTargets.empty()) {
      sceneActor->SetArticulatedTargetPose(
          GetFrameValues(actor.controllerTargets, frameIndex, numDofs), error);
    }
    if (!actor.jointEfforts.empty()) {
      sceneActor->SetExternalForcesOnDofs(
          mochi::Span<int const>{_dofIndices.data(), numDofs},
          GetFrameValues(actor.jointEfforts, frameIndex, numDofs),
          error);
    }
  }
  for (size_t const i : nestedSoftActors) {
    mochi::Actor* const sceneActor = _scene.GetActor(_recordedActors[i].handle);
    // Mochi cannot set the velocities of their own deformation, so they restore at zero.
    sceneActor->SetZeroDisplacementsAndVelocities(error);
    sceneActor->SetDisplacements(
        GetFrameValues(
            episode.actors[i].displacements,
            frameIndex,
            static_cast<size_t>(sceneActor->GetNumDofs())),
        error);
  }
  MOCHI_ERROR_RETURN(error);
  _scene.Step(0.0);
}

} // namespace superdex::recorder
