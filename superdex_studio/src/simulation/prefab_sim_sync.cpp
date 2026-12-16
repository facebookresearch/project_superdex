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

#include "simulation/prefab_sim_sync.h"

#include "simulation/skin_sim_sync.h"

#include <mochi_core/utils/basic_utils.h>

#include <algorithm>
#include <utility>

namespace superdex::studio {

void PrefabSimSync::CaptureStagedSurfaces(SceneStage const& stage) {
  _stagedSurfaces.clear();
  for (StagedActor const& staged : stage.GetActors()) {
    _stagedSurfaces.try_emplace(staged.name, staged.deformableSurfaces);
  }
}

bool PrefabSimSync::Track(mochi::Span<mochi::Actor* const> actors) {
  _actors.clear();
  _skinBoneLinkRemaps.clear();
  _deformableSyncs.clear();
  for (auto* actor : actors) {
    _actors.push_back(actor->GetHandle());
  }
  // Register per-deformable-actor node queries so the deforming meshes can be read each step. Kept
  // until the actors are torn down (cancelled in Untrack). Nested soft actors are tracked like soft
  // actors.
  std::vector<mochi::Actor*> deformables(actors.begin(), actors.end());
  for (auto* actor : actors) {
    if (actor->GetType() == mochi::ActorType::Articulated) {
      for (mochi::ActorHandle const soft : actor->GetNestedSoftActors(mochi::ErrorAssert{})) {
        deformables.push_back(actor->GetScene()->GetActor(soft));
      }
    }
  }
  for (auto* actor : deformables) {
    // Deformable actors expose their deforming meshes (a rod's centerline through its pose
    // instead); articulated actors expose a surface only when they carry a skin (folded into the
    // compound entity, sharing the actor's handle). Both are read the same way and emitted as
    // DeformableMeshUpdates each step, so they share this query list.
    bool const isSkinnedArticulated =
        actor->GetType() == mochi::ActorType::Articulated && !actor->GetSurfaceMesh().IsEmpty();
    if (!IsDeformableActorType(actor->GetType()) && !isSkinnedArticulated) {
      continue;
    }
    char const* const name = actor->GetName();
    std::string const actorName = name ? name : "";
    // The skin has no independent actor, so it is identified by its skin staged name to match the
    // deforming mesh SceneStage staged for it (ApplyDeformableMeshUpdates matches by name).
    std::string stagedName = isSkinnedArticulated ? SkinStagedName(actorName) : actorName;
    // Query the meshes the staged actor was built from, so each query feeds its staged mesh.
    // An actor staged under another name (e.g. an unnamed one) is not updated, like a rigid actor.
    auto const staged = _stagedSurfaces.find(stagedName);
    if (staged == _stagedSurfaces.end()) {
      continue;
    }
    // Abort setup rather than storing a half-registered actor whose per-frame mesh update would
    // read nothing.
    if (!_deformableSyncs.emplace_back().Track(
            *actor, staged->second, /*stagedIndex=*/-1, std::move(stagedName))) {
      _deformableSyncs.pop_back();
      return false;
    }
  }
  return true;
}

void PrefabSimSync::SetSkinBoneLinkRemap(
    mochi::ActorHandle actor,
    mochi::DynamicArray<int> boneLinkRemap) {
  _skinBoneLinkRemaps.emplace_back(actor, std::move(boneLinkRemap));
}

void PrefabSimSync::Untrack(mochi::Scene* scene) {
  for (auto& deformableSync : _deformableSyncs) {
    deformableSync.Untrack(scene);
  }
}

void PrefabSimSync::Produce(mochi::Scene* scene) {
  mochi::ErrorLog e;
  auto& data = _simData.GetProducerData();
  data.actorTransforms.clear();
  data.actorNames.clear();
  data.skinnedPoseUpdates.clear();
  // Build the ordered transform list to match StagePrefab's staged-actor order: articulated
  // actors expand to their nested link transforms; rigid and deformable actors push their root
  // transform. Deformable actors are included here so their world transform is applied by name
  // and their row appears in the Render Scene Stage debug view; their deformed meshes are
  // additionally applied via the per-vertex mesh-update channel below (ApplyDeformableMeshUpdates).
  for (auto const& handle : _actors) {
    auto* actor = scene->GetActor(handle);
    if (!actor) {
      continue;
    }
    if (actor->GetType() == mochi::ActorType::Articulated) {
      auto const links = actor->GetNestedLinkActors(e);
      std::vector<mochi::TransformRT> linkTransforms(links.size());
      actor->GetArticulatedLinkTransforms(mochi::MakeSpan(linkTransforms), e);
      for (int i = 0; i < mochi::isize(linkTransforms); ++i) {
        data.actorTransforms.push_back(linkTransforms[i]);
        char const* const linkName = scene->GetActor(links[i])->GetName();
        data.actorNames.emplace_back(linkName ? linkName : "");
      }
      for (mochi::ActorHandle const softHandle : actor->GetNestedSoftActors(e)) {
        mochi::Actor const* soft = scene->GetActor(softHandle);
        data.actorTransforms.push_back(soft->GetRootTransform());
        data.actorNames.emplace_back(soft->GetName());
      }
      // If this articulated actor carries a skin, add a row for it (matched by skin staged
      // name) so its transform is applied and its row appears in the Render Scene Stage debug
      // view; its deformed surface is additionally applied via the mesh-update channel below.
      if (!actor->GetSurfaceMesh().IsEmpty()) {
        char const* const actorName = actor->GetName();
        data.actorTransforms.push_back(actor->GetRootTransform());
        data.actorNames.push_back(SkinStagedName(actorName ? actorName : ""));
        // Pose the skin's render model from this actor's link world transforms (nested-link
        // order == GLB joint order, unless a bot remaps them). ApplySkinnedPose no-ops if the skin
        // has no render model.
        SkinnedPoseUpdate poseUpdate;
        poseUpdate.name = SkinStagedName(actorName ? actorName : "");
        auto const remap = std::find_if(
            _skinBoneLinkRemaps.begin(), _skinBoneLinkRemaps.end(), [&](auto const& entry) {
              return entry.first == handle;
            });
        ComputeSkinBoneTransforms(
            mochi::MakeConstSpan(linkTransforms),
            remap == _skinBoneLinkRemaps.end() ? mochi::Span<int const>()
                                               : mochi::MakeConstSpan(remap->second),
            poseUpdate.linkWorldTransforms);
        data.skinnedPoseUpdates.push_back(std::move(poseUpdate));
      }
    } else if (
        actor->GetType() == mochi::ActorType::Rigid || IsDeformableActorType(actor->GetType())) {
      data.actorTransforms.push_back(actor->GetRootTransform());
      char const* const name = actor->GetName();
      data.actorNames.emplace_back(name ? name : "");
    }
  }
  // Deformable actors and skins: overwrite per-vertex mesh deformations (matched to staged meshes
  // by name), converting local positions/normals to renderer space. The DeformableMeshUpdate
  // entries and their position/normal buffers are kept resident across steps and
  // resized/overwritten in place to avoid per-step reallocation; the vector is trimmed to the
  // number of live deformable actors so the consumer sees exactly the valid updates.
  data.deformableMeshUpdates.resize(_deformableSyncs.size());
  int updateCount = 0;
  for (auto const& deformableSync : _deformableSyncs) {
    if (auto* actor = scene->GetActor(deformableSync.GetActorHandle())) {
      deformableSync.Produce(*actor, _editorToRenderer, data.deformableMeshUpdates[updateCount++]);
    }
  }
  // Trim any trailing entries left over from deformable actors that were missing this step (rare;
  // reuse keeps the common all-present case allocation-free).
  data.deformableMeshUpdates.resize(updateCount);
  _simData.Produce();
}

bool PrefabSimSync::Apply(
    SceneStage& stage,
    mochi::CoordinateSpaceConverter const& editorToRenderer) {
  if (!_simData.Consume()) {
    return false;
  }
  ApplyLatest(stage, editorToRenderer);
  return true;
}

void PrefabSimSync::ApplyLatest(
    SceneStage& stage,
    mochi::CoordinateSpaceConverter const& editorToRenderer) {
  auto const& data = _simData.GetConsumerData();
  // Rigid, deformable, and articulated actors are matched by name here. Deformable actors
  // additionally have their deformed surface mesh applied by ApplyDeformableMeshUpdates below.
  stage.ApplyWorldTransforms(
      mochi::MakeConstSpan(data.actorNames),
      mochi::MakeConstSpan(data.actorTransforms),
      editorToRenderer);
  stage.ApplyDeformableMeshUpdates(
      mochi::MakeConstSpan(data.deformableMeshUpdates), editorToRenderer);
  stage.ApplySkinnedPose(mochi::MakeConstSpan(data.skinnedPoseUpdates), editorToRenderer);
}

void PrefabSimSync::Reset() {
  _skinBoneLinkRemaps.clear();
  _deformableSyncs.clear();
  _simData.Consume();
  _actors.clear();
}

} // namespace superdex::studio
