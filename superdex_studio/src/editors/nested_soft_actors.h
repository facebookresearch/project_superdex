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

#include <mochi_core/geometry/model_data.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::studio {

// The Prefab Editor lists a prefab's articulated actors, then the skeletons of its soft-skinned
// actors, as its articulated actors. Their nested soft actors are the soft-skinned actors'.
int NumArticulatedActors(mochi::prefab::ActorLists const& actors);

// Articulated actor @p index, or null.
mochi::prefab::ArticulatedActorPrefab const* ArticulatedActorAt(
    mochi::prefab::ActorLists const& actors,
    int index);
mochi::prefab::ArticulatedActorPrefab* ArticulatedActorAt(
    mochi::prefab::ActorLists& actors,
    int index);

// The nested soft actors of articulated actor @p index.
mochi::Span<mochi::prefab::NestedSoftActorPrefab const> NestedSoftActorsAt(
    mochi::prefab::ActorLists const& actors,
    int index);
mochi::Span<mochi::prefab::NestedSoftActorPrefab> NestedSoftActorsAt(
    mochi::prefab::ActorLists& actors,
    int index);

// Adds @p soft to articulated actor @p index, which becomes soft-skinned with its first. Returns
// the actor's index after.
int AddNestedSoftActor(
    mochi::prefab::ActorLists& actors,
    int index,
    mochi::prefab::NestedSoftActorPrefab soft);

// Removes nested soft actor @p softIndex of articulated actor @p index, and the constraints and
// contacts naming it. A soft-skinned actor left without any stays one until
// MakeEmptySoftSkinnedActorsArticulated.
void RemoveNestedSoftActor(mochi::prefab::ScenePrefab& prefab, int index, int softIndex);

// Makes each soft-skinned actor without nested soft actors articulated again, after the
// articulated actors.
void MakeEmptySoftSkinnedActorsArticulated(mochi::prefab::ActorLists& actors);

// Removes articulated actor @p index, and the constraints and contacts naming it or its nested
// actors.
void RemoveArticulatedActor(mochi::prefab::ScenePrefab& prefab, int index);

// Whether no link of @p links, joint of @p joints and nested soft actor of @p softs other than
// @p self is named @p name. Nested soft actors share their articulated actor's nested actor names
// with its links, and a bot's names with its joints too.
template <typename Link, typename Joint = Link>
bool IsNestedSoftActorNameFree(
    mochi::Span<Link const> links,
    mochi::Span<mochi::prefab::NestedSoftActorPrefab const> softs,
    std::string_view name,
    mochi::prefab::NestedSoftActorPrefab const* self = nullptr,
    mochi::Span<Joint const> joints = {}) {
  for (auto const& link : links) {
    if (std::string_view(link.name) == name) {
      return false;
    }
  }
  for (auto const& joint : joints) {
    if (std::string_view(joint.name) == name) {
      return false;
    }
  }
  for (auto const& soft : softs) {
    if (&soft != self && std::string_view(soft.name) == name) {
      return false;
    }
  }
  return true;
}

// @p base, or @p base with the first free "_<n>" suffix.
template <typename Link, typename Joint = Link>
std::string MakeUniqueNestedSoftActorName(
    mochi::Span<Link const> links,
    mochi::Span<mochi::prefab::NestedSoftActorPrefab const> softs,
    std::string_view base,
    mochi::Span<Joint const> joints = {}) {
  std::string name(base);
  for (int n = 1; !IsNestedSoftActorNameFree(links, softs, name, nullptr, joints); ++n) {
    name = std::string(base) + "_" + std::to_string(n);
  }
  return name;
}

// The root-from-link transform of link @p name of @p links (entered by @p joints) at the zero pose;
// identity for no link.
template <typename Joint, typename Link>
mochi::TransformRT RootFromLinkAtZeroPose(
    mochi::Span<Joint const> joints,
    mochi::Span<Link const> links,
    std::string_view name) {
  int l = -1;
  for (int i = 0; i < mochi::isize(links); ++i) {
    l = std::string_view(links[i].name) == name ? i : l;
  }
  mochi::TransformRT rootFromLink = mochi::TransformRT::Identity();
  for (; l >= 0; l = links[l].parentLink) {
    rootFromLink = joints[l].parentLinkFromJoint * links[l].parentJointFromLink * rootFromLink;
  }
  return rootFromLink;
}

// A new nested soft actor of the Mochi model @p shapeFile with default energy terms, named after
// the model and moving with link @p link, its shape and render model placed at @p rootFromLink, the
// link's zero pose. Its render model is the model's GLB in a sibling "render" directory (as
// Studio's asset layout puts it) when that file exists.
mochi::prefab::NestedSoftActorPrefab MakeNestedSoftActor(
    std::string_view shapeFile,
    std::string_view link,
    mochi::TransformRT const& rootFromLink);

// The link a hierarchy lists @p soft under: its link, or else the one carrying the most weight in
// the skinning of its shape @p model (null while it is not loaded), where bone b binds to
// @p boneLinks[b], or to @p linkName(b) when @p boneLinks is empty. Empty if none.
std::string NestedSoftActorLink(
    mochi::prefab::NestedSoftActorPrefab const& soft,
    mochi::ModelData const* model,
    mochi::Span<mochi::DynamicString const> boneLinks,
    std::function<std::string(int)> const& linkName);

// The nodes of a nested soft actor's model constrained to one link: @p link names it, and @p bone
// is its skinning bone index.
struct ConstrainedNodeSet {
  std::string link;
  int bone = -1;
  std::vector<int> nodes;

  bool operator==(ConstrainedNodeSet const&) const = default;
};

// Writes @p sets into the tetrahedral Mochi model at @p modelPath: their nodes as its constrained
// nodes and, with several sets, its skinning, where each set's link alone skins the set's nodes and
// every set's link skins the other nodes by inverse squared distance to the set's nearest node. The
// rest of the model is left as it is. Leaves the file untouched on error.
void WriteConstrainedNodes(
    std::string const& modelPath,
    mochi::Span<ConstrainedNodeSet const> sets,
    mochi::Error& error);

// Writes the sets of each model path of @p models like WriteConstrainedNodes, but none unless all
// can be: each model is written beside it first, and replaced once all are. Returns the model paths
// it replaced: all of them, unless replacing one fails.
std::vector<std::string> WriteConstrainedNodes(
    std::map<std::string, std::vector<ConstrainedNodeSet>> const& models,
    mochi::Error& error);

// Sets @p error if WriteConstrainedNodes would fail to write @p sets into the model at
// @p modelPath, without writing it.
void CheckConstrainedNodes(
    std::string const& modelPath,
    mochi::Span<ConstrainedNodeSet const> sets,
    mochi::Error& error);

// The constrained node sets of @p soft: the constrained nodes of its shape @p model (null while it
// is not loaded) constrained to its link or, without one, a set per skinning bone (named by
// @p linkNames) that fully weighs some of them.
std::vector<ConstrainedNodeSet> CurrentConstrainedNodeSets(
    mochi::prefab::NestedSoftActorPrefab const& soft,
    mochi::ModelData const* model,
    std::vector<std::string> const& linkNames);

// The nodes of @p model's mesh baked like a soft actor's shape (@p bakeScale, then
// @p shapeTransform) and placed by @p worldFromShape.
[[nodiscard]] std::vector<mochi::Real3> PlaceModelNodes(
    mochi::ModelData const& model,
    mochi::Real3 const& bakeScale,
    mochi::TransformRT const& shapeTransform,
    mochi::TransformRT const& worldFromShape);

// The nodes of @p soft (of Mochi model @p model, in an articulation scaled by @p scale), placed in
// the frame of @p articulated, whose signed distance to the surface of link actor @p link is at
// most @p maxDistance [m]. @p link must have a collider other than a point cloud.
[[nodiscard]] std::vector<int> SelectSoftNodesNearLink(
    mochi::Actor const& articulated,
    mochi::Actor const& link,
    mochi::prefab::NestedSoftActorPrefab const& soft,
    mochi::ModelData const& model,
    mochi::real scale,
    mochi::real maxDistance,
    mochi::Error& error);

// SelectSoftNodesNearLink for @p articulated (in @p scene) and its nested link actor @p linkName.
[[nodiscard]] std::vector<int> SelectSoftNodesNearLink(
    mochi::Scene const& scene,
    mochi::Actor const& articulated,
    std::string_view linkName,
    mochi::prefab::NestedSoftActorPrefab const& soft,
    mochi::ModelData const& model,
    mochi::real scale,
    mochi::real maxDistance,
    mochi::Error& error);

// Whether the blending data of skin model @p skin (null while it is not loaded) names nested soft
// actor @p soft.
bool SkinBlends(mochi::ModelData const* skin, std::string_view soft);

// Whether Mochi can measure distances to @p link's collider (any but a point cloud).
bool HasMeasurableCollider(mochi::prefab::ArticulatedLinkPrefab const& link);

} // namespace superdex::studio
