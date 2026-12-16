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

#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_physics/utils/mochi_model_utils.h>

#include <algorithm>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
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

// Skins @p nodes by the links of @p sets, where @p constrainedBy is the set constraining each node
// or -1: each set's link alone skins the set's nodes, and every set's link skins the other nodes by
// inverse squared distance to the set's nearest node, relative to the closest set. One influence
// per set and node, in set order.
static mochi::SkinningData ComputeConstrainedNodeSkinning(
    mochi::Span<mochi::Real3 const> nodes,
    mochi::Span<ConstrainedNodeSet const> sets,
    mochi::Span<int const> constrainedBy) {
  int const numNodes = mochi::isize(nodes);
  int const numSets = mochi::isize(sets);
  mochi::SkinningData skinning;
  skinning.weightsPerNode = numSets;
  skinning.indices.reserve(numNodes * numSets);
  for (int node = 0; node < numNodes; ++node) {
    for (auto const& set : sets) {
      skinning.indices.push_back(set.bone);
    }
  }
  skinning.weights.resize(numNodes * numSets, mochi::real{0});
  for (int node = 0; node < numNodes; ++node) {
    mochi::Span<mochi::real> const weights =
        mochi::MakeSpan(skinning.weights).subspan(node * numSets, numSets);
    if (constrainedBy[node] >= 0) {
      weights[constrainedBy[node]] = 1;
      continue;
    }
    for (int s = 0; s < numSets; ++s) {
      weights[s] = std::numeric_limits<mochi::real>::max();
      for (int const constrained : sets[s].nodes) {
        weights[s] = mochi::Min(weights[s], mochi::NormSqr(nodes[node] - nodes[constrained]));
      }
    }
    // Inverse squared distances, relative to the closest, so that a node coincident with
    // constrained nodes goes to their sets only
    mochi::real const closest = *std::ranges::min_element(weights);
    mochi::real sum = 0;
    for (mochi::real& weight : weights) {
      weight = closest > 0 ? closest / weight : mochi::real(weight == 0);
      sum += weight;
    }
    for (mochi::real& weight : weights) {
      weight /= sum;
    }
  }
  return skinning;
}

// The model at @p modelPath with @p sets written into it as WriteConstrainedNodes writes them.
static mochi::ModelData ModelWithConstrainedNodes(
    std::string const& modelPath,
    mochi::Span<ConstrainedNodeSet const> sets,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  mochi::ModelData model = mochi::model_utils::LoadFromFile(modelPath, error);
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF_NOT(
      model.mesh.has_value() && model.mesh->nodesPerElement == 4,
      error,
      "Expected a tetrahedral Mochi model.");
  MOCHI_ERROR_IF(
      model.experimentalDataDetected,
      error,
      "The model has experimental data (e.g. a ROM), which rewriting it would drop.");
  MOCHI_ERROR_IF(sets.empty(), error, "Constrained nodes need at least one link.");
  MOCHI_ERROR_RETURN(error, {});
  int const numNodes = model.mesh->GetNumNodes();
  std::vector<int> constrainedBy(numNodes, -1);
  for (int s = 0; s < mochi::isize(sets); ++s) {
    MOCHI_ERROR_IF(
        sets[s].bone < 0 || sets[s].nodes.empty() ||
            std::any_of(
                sets.begin(),
                sets.begin() + s,
                [&](auto const& other) { return other.bone == sets[s].bone; }),
        error,
        "Each link must have a bone and constrain one non-empty set of nodes.");
    for (int const node : sets[s].nodes) {
      MOCHI_ERROR_IF(node < 0 || node >= numNodes, error, "A node is not a node of the model.");
      MOCHI_ERROR_RETURN(error, {});
      MOCHI_ERROR_IF(
          constrainedBy[node] >= 0 && constrainedBy[node] != s,
          error,
          "A node is constrained to several links.");
      constrainedBy[node] = s;
    }
  }
  MOCHI_ERROR_RETURN(error, {});
  auto& constrained = model.constrainedNodes.emplace();
  for (int node = 0; node < numNodes; ++node) {
    if (constrainedBy[node] >= 0) {
      constrained.push_back(node);
    }
  }
  if (sets.size() > 1) {
    model.mesh->skinning = ComputeConstrainedNodeSkinning(
        mochi::Unflatten<mochi::Real3 const>(mochi::MakeConstSpan(model.mesh->coordinates)),
        sets,
        mochi::MakeConstSpan(constrainedBy));
  }
  return model;
}

// Writes @p sets into the model at @p modelPath as a temporary file beside it, and reads it back.
// Returns that file's path, or removes it and returns an empty path on error.
static std::string WriteConstrainedNodesBeside(
    std::string const& modelPath,
    mochi::Span<ConstrainedNodeSet const> sets,
    mochi::Error& error) {
  mochi::ModelData const model = ModelWithConstrainedNodes(modelPath, sets, error);
  MOCHI_ERROR_RETURN(error, {});
  std::filesystem::path const path(modelPath);
  std::string const temp = (path.parent_path() / (".tmp." + path.filename().string())).string();
  auto const format =
      modelPath.ends_with(".json") ? mochi::FileFormat::JSON : mochi::FileFormat::H5;
  mochi::model_utils::SaveToFile(model, temp, format, error);
  std::ignore = mochi::model_utils::LoadFromFile(temp, error);
  if (!error.IsOK()) {
    std::error_code ec;
    std::filesystem::remove(temp, ec);
    return {};
  }
  return temp;
}

void WriteConstrainedNodes(
    std::string const& modelPath,
    mochi::Span<ConstrainedNodeSet const> sets,
    mochi::Error& error) {
  std::string const temp = WriteConstrainedNodesBeside(modelPath, sets, error);
  MOCHI_ERROR_RETURN(error);
  std::error_code ec;
  std::filesystem::rename(temp, modelPath, ec);
  MOCHI_ERROR_IF(ec, error, "Could not replace the model.");
  if (ec) {
    std::filesystem::remove(temp, ec);
  }
}

std::vector<std::string> WriteConstrainedNodes(
    std::map<std::string, std::vector<ConstrainedNodeSet>> const& models,
    mochi::Error& error) {
  std::vector<std::pair<std::string, std::string>> temps; // each model path and its written file
  for (auto const& [modelPath, sets] : models) {
    std::string temp = WriteConstrainedNodesBeside(modelPath, sets, error);
    if (!error.IsOK()) {
      break;
    }
    temps.emplace_back(modelPath, std::move(temp));
  }
  std::vector<std::string> replaced;
  std::error_code ec;
  for (auto const& [modelPath, temp] : temps) {
    if (error.IsOK()) {
      std::filesystem::rename(temp, modelPath, ec);
      MOCHI_ERROR_IF(ec, error, "Could not replace the model.");
    }
    if (error.IsOK()) {
      replaced.push_back(modelPath);
    } else {
      std::filesystem::remove(temp, ec);
    }
  }
  return replaced;
}

void CheckConstrainedNodes(
    std::string const& modelPath,
    mochi::Span<ConstrainedNodeSet const> sets,
    mochi::Error& error) {
  std::ignore = ModelWithConstrainedNodes(modelPath, sets, error);
}

std::vector<ConstrainedNodeSet> CurrentConstrainedNodeSets(
    mochi::prefab::NestedSoftActorPrefab const& soft,
    mochi::ModelData const* model,
    std::vector<std::string> const& linkNames) {
  ConstrainedNodeSet constrained{.link = std::string(soft.link)};
  if (model != nullptr && model->constrainedNodes.has_value()) {
    constrained.nodes.assign(model->constrainedNodes->begin(), model->constrainedNodes->end());
  }
  auto const* skinning = model != nullptr && model->mesh ? &model->mesh->skinning : nullptr;
  if (!soft.link.empty() || skinning == nullptr || !skinning->has_value()) {
    return {std::move(constrained)};
  }
  // Each node belongs to the bone that fully weighs it, in bone order
  int const k = (*skinning)->weightsPerNode;
  std::map<int, ConstrainedNodeSet> byBone;
  for (int const node : constrained.nodes) {
    for (int slot = 0; slot < k; ++slot) {
      if ((*skinning)->weights[node * k + slot] == 1.0f) {
        int const bone = (*skinning)->indices[node * k + slot];
        ConstrainedNodeSet& set = byBone[bone];
        set.link = bone < mochi::isize(linkNames) ? linkNames[bone] : std::string();
        set.bone = bone;
        set.nodes.push_back(node);
      }
    }
  }
  std::vector<ConstrainedNodeSet> sets;
  for (auto& [bone, set] : byBone) {
    sets.push_back(std::move(set));
  }
  return sets.empty() ? std::vector{std::move(constrained)} : sets;
}

std::vector<mochi::Real3> PlaceModelNodes(
    mochi::ModelData const& model,
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    mochi::TransformRT const& worldFromShape) {
  std::vector<mochi::Real3> nodes;
  if (!model.mesh.has_value()) {
    return nodes;
  }
  auto const& coordinates = model.mesh->coordinates;
  mochi::TransformRT const worldFromModel = worldFromShape * shapeTransform;
  nodes.reserve(coordinates.size() / 3);
  for (size_t i = 0; i + 2 < coordinates.size(); i += 3) {
    nodes.push_back(worldFromModel.TransformPoint(
        mochi::Real3{coordinates[i], coordinates[i + 1], coordinates[i + 2]} * bakeScale));
  }
  return nodes;
}

static mochi::Actor const* FindLinkActor(
    mochi::Scene const& scene,
    mochi::Actor const& articulated,
    std::string_view linkName,
    mochi::Error& error) {
  // Mochi names nested link actors "<actor>/<link>"
  std::string const name = std::string(articulated.GetName()) + "/" + std::string(linkName);
  for (mochi::ActorHandle const handle : articulated.GetNestedLinkActors(error)) {
    mochi::Actor const* const link = scene.GetActor(handle);
    if (link != nullptr && link->GetName() == name) {
      return link;
    }
  }
  MOCHI_ERROR_SET(error, "The link actor was not found.");
  return nullptr;
}

std::vector<int> SelectSoftNodesNearLink(
    mochi::Actor const& articulated,
    mochi::Actor const& link,
    mochi::prefab::NestedSoftActorPrefab const& soft,
    mochi::ModelData const& model,
    mochi::real scale,
    mochi::real maxDistance,
    mochi::Error& error) {
  std::vector<mochi::Real3> const nodes = PlaceModelNodes(
      model,
      soft.scale * scale,
      mochi::TransformRT{soft.shapeRotation, soft.shapeTranslation * scale},
      articulated.GetRootTransform());
  std::vector<mochi::real> distances(nodes.size());
  link.GetPointsDistanceToSurface(mochi::MakeConstSpan(nodes), mochi::MakeSpan(distances), error);
  MOCHI_ERROR_RETURN(error, {});
  std::vector<int> selected;
  for (int i = 0; i < mochi::isize(distances); ++i) {
    if (distances[i] <= maxDistance) {
      selected.push_back(i);
    }
  }
  return selected;
}

std::vector<int> SelectSoftNodesNearLink(
    mochi::Scene const& scene,
    mochi::Actor const& articulated,
    std::string_view linkName,
    mochi::prefab::NestedSoftActorPrefab const& soft,
    mochi::ModelData const& model,
    mochi::real scale,
    mochi::real maxDistance,
    mochi::Error& error) {
  mochi::Actor const* const link = FindLinkActor(scene, articulated, linkName, error);
  MOCHI_ERROR_RETURN(error, {});
  return SelectSoftNodesNearLink(articulated, *link, soft, model, scale, maxDistance, error);
}

bool HasMeasurableCollider(mochi::prefab::ArticulatedLinkPrefab const& link) {
  return !link.shapeFile.empty() && link.colliderType != mochi::ColliderType::None &&
      link.colliderType != mochi::ColliderType::PointCloud;
}

bool SkinBlends(mochi::ModelData const* skin, std::string_view soft) {
  return skin != nullptr && skin->blending.has_value() &&
      std::ranges::any_of(*skin->blending, [&](mochi::BlendingData const& blending) {
           return std::string_view(blending.sourceShape) == soft;
         });
}

} // namespace superdex::studio
