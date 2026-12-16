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

#include "editors/nested_soft_actors.h"

#include "assets/prefab_constraints.h"

#include <algorithm>
#include <filesystem>
#include <map>
#include <utility>

namespace superdex::studio {

int NumArticulatedActors(mochi::prefab::ActorLists const& actors) {
  return mochi::isize(actors.articulated) + mochi::isize(actors.softSkinned);
}

mochi::prefab::ArticulatedActorPrefab const* ArticulatedActorAt(
    mochi::prefab::ActorLists const& actors,
    int index) {
  int const numArticulated = mochi::isize(actors.articulated);
  if (index < 0 || index >= NumArticulatedActors(actors)) {
    return nullptr;
  }
  return index < numArticulated ? &actors.articulated[index]
                                : &actors.softSkinned[index - numArticulated].skeletonParams;
}

mochi::prefab::ArticulatedActorPrefab* ArticulatedActorAt(
    mochi::prefab::ActorLists& actors,
    int index) {
  return const_cast<mochi::prefab::ArticulatedActorPrefab*>(
      ArticulatedActorAt(std::as_const(actors), index));
}

mochi::Span<mochi::prefab::NestedSoftActorPrefab const> NestedSoftActorsAt(
    mochi::prefab::ActorLists const& actors,
    int index) {
  int const skinned = index - mochi::isize(actors.articulated);
  return skinned >= 0 && skinned < mochi::isize(actors.softSkinned)
      ? mochi::MakeConstSpan(actors.softSkinned[skinned].softParams)
      : mochi::Span<mochi::prefab::NestedSoftActorPrefab const>();
}

mochi::Span<mochi::prefab::NestedSoftActorPrefab> NestedSoftActorsAt(
    mochi::prefab::ActorLists& actors,
    int index) {
  auto const softs = NestedSoftActorsAt(std::as_const(actors), index);
  return {const_cast<mochi::prefab::NestedSoftActorPrefab*>(softs.data()), softs.size()};
}

int AddNestedSoftActor(
    mochi::prefab::ActorLists& actors,
    int index,
    mochi::prefab::NestedSoftActorPrefab soft) {
  if (index < mochi::isize(actors.articulated)) {
    actors.softSkinned.push_back().skeletonParams = std::move(actors.articulated[index]);
    actors.articulated.erase(actors.articulated.begin() + index);
    index = NumArticulatedActors(actors) - 1;
  }
  actors.softSkinned[index - mochi::isize(actors.articulated)].softParams.push_back(
      std::move(soft));
  return index;
}

void RemoveNestedSoftActor(mochi::prefab::ScenePrefab& prefab, int index, int softIndex) {
  auto& actor = prefab.actors.softSkinned[index - mochi::isize(prefab.actors.articulated)];
  auto& softs = actor.softParams;
  std::string const name =
      std::string(actor.skeletonParams.name) + "/" + softs[softIndex].name.c_str();
  RemoveConstraintsReferencingActor(prefab.constraints, name);
  RemoveContactsReferencingActor(prefab, name);
  softs.erase(softs.begin() + softIndex);
}

void MakeEmptySoftSkinnedActorsArticulated(mochi::prefab::ActorLists& actors) {
  for (int k = mochi::isize(actors.softSkinned) - 1; k >= 0; --k) {
    if (actors.softSkinned[k].softParams.empty()) {
      actors.articulated.push_back(std::move(actors.softSkinned[k].skeletonParams));
      actors.softSkinned.erase(actors.softSkinned.begin() + k);
    }
  }
}

void RemoveArticulatedActor(mochi::prefab::ScenePrefab& prefab, int index) {
  std::string_view const name(ArticulatedActorAt(prefab.actors, index)->name);
  RemoveConstraintsReferencingActor(prefab.constraints, name);
  RemoveContactsReferencingActor(prefab, name);
  auto& actors = prefab.actors;
  int const numArticulated = mochi::isize(actors.articulated);
  if (index < numArticulated) {
    actors.articulated.erase(actors.articulated.begin() + index);
  } else {
    actors.softSkinned.erase(actors.softSkinned.begin() + (index - numArticulated));
  }
}

mochi::prefab::NestedSoftActorPrefab MakeNestedSoftActor(
    std::string_view shapeFile,
    std::string_view link,
    mochi::TransformRT const& rootFromLink) {
  std::filesystem::path const path(shapeFile);
  // "pad.mochi.h5" -> "pad"
  std::string const stem = path.filename().string().substr(0, path.filename().string().find('.'));
  mochi::prefab::NestedSoftActorPrefab soft;
  soft.name = stem;
  soft.shapeFile = shapeFile;
  soft.link = link;
  soft.shapeRotation = soft.renderModelRotation = rootFromLink.GetRotation();
  soft.shapeTranslation = soft.renderModelTranslation = rootFromLink.GetTranslation();
  std::filesystem::path const renderModel =
      path.parent_path().parent_path() / "render" / (stem + ".glb");
  if (std::filesystem::exists(renderModel)) {
    soft.renderModelFile = renderModel.generic_string();
  }
  return soft;
}

std::string NestedSoftActorLink(
    mochi::prefab::NestedSoftActorPrefab const& soft,
    mochi::ModelData const* model,
    mochi::Span<mochi::DynamicString const> boneLinks,
    std::function<std::string(int)> const& linkName) {
  if (!soft.link.empty()) {
    return std::string(soft.link);
  }
  auto const* const skinning = model != nullptr && model->mesh.has_value() && model->mesh->skinning
      ? &*model->mesh->skinning
      : nullptr;
  std::map<int, mochi::real> weights;
  for (int i = 0; skinning != nullptr && i < mochi::isize(skinning->weights); ++i) {
    weights[skinning->indices[i]] += skinning->weights[i];
  }
  auto const heaviest =
      std::ranges::max_element(weights, {}, [](auto const& entry) { return entry.second; });
  if (heaviest == weights.end()) {
    return {};
  }
  int const bone = heaviest->first;
  return boneLinks.empty()                          ? linkName(bone)
      : bone >= 0 && bone < mochi::isize(boneLinks) ? std::string(boneLinks[bone])
                                                    : std::string();
}

} // namespace superdex::studio
