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

#include <superdex_robotics/utils/bot_utils.h>

#include <superdex_robotics/utils/bot_overrides.h>

#include <mochi_core/articulated_body/articulated_body.h>
#include <mochi_core/geometry/model_data.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_physics/cpp_api/mochi_context.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/utils/mochi_model_utils.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <variant>

#include "superdex_robotics/core/loader.h"

using namespace mochi;
using namespace superdex::robotics;

/* The link name each skinning bone of @p soft, a nested soft actor without a link, binds to: the
 * name of the link at the bone's index in @p links, or empty for a bone that skins no node (see
 * BotPrefab::_nestedSoftBoneLinks). */
static DynamicArray<DynamicString> MakeNestedSoftBoneLinks(
    prefab::NestedSoftActorPrefab const& soft,
    Span<BotLinkPrefab const> links,
    IBotLoader const& loader,
    Error& error) {
  ModelData const model = loader.LoadModelData(soft.shapeFile, error);
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(
      !model.mesh || !model.mesh->skinning,
      error,
      "A nested soft actor without a link needs skinning data in its shape.");
  MOCHI_ERROR_RETURN(error, {});
  auto const& skinning = *model.mesh->skinning;
  DynamicArray<DynamicString> boneLinks;
  for (int i = 0; i < isize(skinning.weights); ++i) {
    int const bone = skinning.indices[i];
    if (skinning.weights[i] != 0_r) {
      MOCHI_ERROR_IF(
          bone < 0 || bone >= isize(links),
          error,
          "A nested soft actor's skinning names a bone the bot has no link for.");
      MOCHI_ERROR_RETURN(error, {});
      boneLinks.resize(Max(isize(boneLinks), bone + 1));
      boneLinks[bone] = links[bone].name;
    }
  }
  return boneLinks;
}

/* Records the bone links of each nested soft actor of @p botPrefab without a link or recorded
 * bone links, while its bones still index the links (see BotPrefab::_nestedSoftBoneLinks). */
static void
RecordNestedSoftBoneLinks(BotPrefab& botPrefab, IBotLoader const& loader, Error& error) {
  botPrefab._nestedSoftBoneLinks.resize(botPrefab.nestedSoftActors.size());
  for (int s = 0; s < isize(botPrefab.nestedSoftActors) && error.IsOK(); ++s) {
    auto const& soft = botPrefab.nestedSoftActors[s];
    if (soft.link.empty() && botPrefab._nestedSoftBoneLinks[s].empty()) {
      botPrefab._nestedSoftBoneLinks[s] =
          MakeNestedSoftBoneLinks(soft, botPrefab.links, loader, error);
    }
  }
}

static constexpr real kUnitVectorTolerance = 5e-6_r;

static int AlphaNumCompare(std::string_view l, std::string_view r) {
  auto IsDigit = [](char const c) { return c >= '0' && c <= '9'; };
  auto li = l.begin();
  auto ri = r.begin();
  while (li != l.end() && ri != r.end()) {
    bool const lDigit = IsDigit(*li);
    bool const rDigit = IsDigit(*ri);
    if (lDigit && rDigit) {
      unsigned long lNum = 0;
      while (li != l.end() && IsDigit(*li)) {
        lNum = lNum * 10 + (*li - '0');
        ++li;
      }
      unsigned long rNum = 0;
      while (ri != r.end() && IsDigit(*ri)) {
        rNum = rNum * 10 + (*ri - '0');
        ++ri;
      }
      if (lNum != rNum) {
        return lNum < rNum ? -1 : 1;
      }
    } else if (lDigit) {
      return -1;
    } else if (rDigit) {
      return 1;
    } else {
      if (*li != *ri) {
        return *li < *ri ? -1 : 1;
      }
      ++li;
      ++ri;
    }
  }
  if (ri != r.end()) {
    return -1;
  }
  if (li != l.end()) {
    return 1;
  }
  return 0;
}

std::string superdex::robotics::CanonicalBotFileKey(std::string_view path) {
  if (path.empty()) {
    return {};
  }
  std::filesystem::path const filePath(path);
  std::error_code errorCode;
  std::filesystem::path const canonical = std::filesystem::weakly_canonical(filePath, errorCode);
  return (errorCode ? filePath.lexically_normal() : canonical).generic_string();
}

DynamicArray<std::string> superdex::robotics::GetReferencedBotFiles(ModBotPrefab const& recipe) {
  DynamicArray<std::string> files;
  if (!recipe.base.empty()) {
    files.emplace_back(recipe.base);
  }
  for (auto const& mod : recipe.modifications) {
    auto const* attach = std::get_if<AttachBot>(&mod);
    auto const* replaceLink = std::get_if<ReplaceLinkWithBot>(&mod);
    auto const* block = std::get_if<Override>(&mod);
    if (attach && attach->enabled) {
      files.emplace_back(attach->path);
    } else if (replaceLink && replaceLink->enabled) {
      files.emplace_back(replaceLink->path);
    }
    for (auto const& entry :
         block && block->enabled ? block->entries : Span<BotOverrideEntry const>{}) {
      if (entry.enabled && !entry.with.empty()) {
        files.emplace_back(entry.with);
      }
    }
  }
  return files;
}

bool superdex::robotics::IsBotDescendantOf(
    IBotLoader const& loader,
    std::string_view withPath,
    std::string_view replacePath,
    std::string& reason) {
  reason.clear();
  std::string const replaceKey = CanonicalBotFileKey(replacePath);
  std::string path(withPath);
  for (int depth = 0; depth < kMaxBotFileNesting; ++depth) {
    Error error;
    std::string detail;
    BotFileContent const content = loader.LoadBotFile(path, error, &detail);
    if (!error.IsOK()) {
      reason = Format(
          "\"%s\": %s",
          path.c_str(),
          detail.empty() ? std::string(error.GetDescription()).c_str() : detail.c_str());
      return false;
    }
    auto const* recipe = std::get_if<ModBotPrefab>(&content);
    if (recipe == nullptr || recipe->base.empty()) {
      break;
    } else if (CanonicalBotFileKey(recipe->base) == replaceKey) {
      return true;
    }
    path = recipe->base;
  }
  reason = Format(
      R"("%s" is not a child of "%s")",
      std::string(withPath).c_str(),
      std::string(replacePath).c_str());
  return false;
}

std::string superdex::robotics::FormatBotChain(Span<BotChainLink const> links) {
  std::string chain;
  for (size_t i = 0; i < links.size(); ++i) {
    chain += i == 0 ? std::string(links[i].file)
                    : Format(" -> (%s) %s", links[i].step.c_str(), links[i].file.c_str());
  }
  return chain;
}

// Free technically contributes 6, but Free joints are only allowed on the root of Mochi Bots and
// are stripped from defaultPose, therefore 0 here.
int superdex::robotics::GetBotJointNumDofs(ArticulatedJointType type) {
  if (type == ArticulatedJointType::Free) {
    return 0;
  }
  auto const dofs = articulated::GetJointTypeNumDofs(type);
  return dofs.first + dofs.second;
}

BotPoseByJoint superdex::robotics::GetBotPoseByJoint(BotPrefab const& botPrefab) {
  MOCHI_ASSERT_VERBOSE(
      botPrefab._dofIndices.size() == botPrefab.defaultPose.size(),
      "GetBotPoseByJoint: _dofIndices/defaultPose size mismatch (call RebuildBotData first)");
  BotPoseByJoint pose;
  for (size_t k = 0; k < botPrefab._dofIndices.size(); ++k) {
    int const jointIdx = botPrefab._dofIndices[k];
    MOCHI_ASSERT_VERBOSE(
        jointIdx >= 0 && jointIdx < isize(botPrefab.joints),
        "GetBotPoseByJoint: _dofIndices is stale or unrebuilt (call RebuildBotData first)");
    pose[std::string(botPrefab.joints[jointIdx].name)].push_back(botPrefab.defaultPose[k]);
  }
  return pose;
}

void superdex::robotics::SetBotPoseByJoint(BotPrefab& botPrefab, BotPoseByJoint const& pose) {
  MOCHI_ASSERT_VERBOSE(
      botPrefab._dofIndices.size() == botPrefab.defaultPose.size(),
      "SetBotPoseByJoint: _dofIndices/defaultPose size mismatch (call RebuildBotData first)");
  bool const hasSnapshot = botPrefab._preClampDefaultPose.size() == botPrefab.defaultPose.size() &&
      botPrefab._postClampDefaultPose.size() == botPrefab.defaultPose.size();
  std::map<std::string, size_t> written;
  for (size_t k = 0; k < botPrefab._dofIndices.size(); ++k) {
    int const jointIdx = botPrefab._dofIndices[k];
    MOCHI_ASSERT_VERBOSE(
        jointIdx >= 0 && jointIdx < isize(botPrefab.joints),
        "SetBotPoseByJoint: _dofIndices is stale or unrebuilt (call RebuildBotData first)");
    auto const& joint = botPrefab.joints[jointIdx];
    auto const found = pose.find(std::string(joint.name));
    size_t const i = written[std::string(joint.name)]++;
    bool const fits = found != pose.end() &&
        isize(found->second) == GetBotJointNumDofs(joint.type) && i < found->second.size();
    real const nextVal = fits ? found->second[i] : 0_r;
    if (nextVal != botPrefab.defaultPose[k]) {
      botPrefab.defaultPose[k] = nextVal;
      if (hasSnapshot) {
        botPrefab._preClampDefaultPose[k] = nextVal;
        botPrefab._postClampDefaultPose[k] = std::numeric_limits<real>::quiet_NaN();
      }
    }
  }
  if (!hasSnapshot) {
    botPrefab._postClampDefaultPose.clear();
  }
}

// Returns the expected number of DOFs for a BotPrefab congurent with
// the size of defaultPose. This does NOT include the first 6 DOFs of
// bots with a Free world joint.
static int ComputeExpectedNumDofs(BotPrefab const& botPrefab) {
  int numDofs = 0;
  for (auto const& joint : botPrefab.joints) {
    numDofs += GetBotJointNumDofs(joint.type);
  }
  return numDofs;
}

// Remap (and prune) transmission/tendon joint & link references through an
// old->new index map. oldToNew[oldIdx] == kIndexNone marks a joint/link that was
// removed: any transmission or tendon referencing it is dropped, mirroring how
// cycles and contact overrides are dropped on removal. Because joint i travels
// with link i (one joint per link at the same index), the same map applies to
// both joint indices (linearTransmission jointIndices, LinearJoint routing) and
// link indices (Waypoint routing). Pre-existing out-of-range indices are left
// untouched so Validate can still surface malformed data.
static void RemapTransmissionAndTendonIndices(
    BotPrefab& botPrefab,
    DynamicArray<int> const& oldToNew) {
  auto isRemoved = [&](int idx) {
    return idx >= 0 && idx < isize(oldToNew) && oldToNew[idx] == kIndexNone;
  };
  auto remap = [&](int& idx) {
    if (idx >= 0 && idx < isize(oldToNew) && oldToNew[idx] != kIndexNone) {
      idx = oldToNew[idx];
    }
  };

  auto& transmissions = botPrefab.linearTransmissions;
  transmissions.erase(
      std::remove_if(
          transmissions.begin(),
          transmissions.end(),
          [&](BotLinearTransmissionPrefab const& t) {
            return std::any_of(t.jointIndices.begin(), t.jointIndices.end(), isRemoved);
          }),
      transmissions.end());
  for (auto& t : transmissions) {
    for (int& jointIdx : t.jointIndices) {
      remap(jointIdx);
    }
  }

  auto& tendons = botPrefab.spatialTendons;
  tendons.erase(
      std::remove_if(
          tendons.begin(),
          tendons.end(),
          [&](BotSpatialTendonPrefab const& s) {
            return std::any_of(
                s.routingElements.begin(), s.routingElements.end(), [&](RoutingElement const& e) {
                  return isRemoved(e.index);
                });
          }),
      tendons.end());
  for (auto& s : tendons) {
    for (auto& e : s.routingElements) {
      remap(e.index);
    }
  }
}

int superdex::robotics::AddLink(
    BotPrefab& botPrefab,
    int parentLinkIdx,
    std::string_view baseName,
    Error& error) {
  MOCHI_ERROR_IF(
      parentLinkIdx < 0 || parentLinkIdx >= isize(botPrefab.links),
      error,
      "Parent link index is out of bounds.");
  MOCHI_ERROR_RETURN(error, kIndexNone);
  // Find insertion index: after iLink and all its descendants
  struct Local {
    static int FindLastDescendant(BotPrefab const& params, int idx) {
      int last = idx;
      for (int child : params.links[idx]._childrenIndices) {
        last = std::max(last, FindLastDescendant(params, child));
      }
      return last;
    }
  };
  int newLinkIdx = Local::FindLastDescendant(botPrefab, parentLinkIdx) + 1;
  // Generate a unique name
  DynamicString baseNameD(baseName);
  // Note: std::unordered_set<DynamicString> does not compile on some platforms
  std::set<DynamicString> existingNames;
  for (auto const& link : botPrefab.links) {
    existingNames.insert(link.name);
  }
  DynamicString name = baseNameD;
  int suffix = 1;
  while (existingNames.count(name) > 0) {
    name = baseNameD + "_" + DynamicString(std::to_string(suffix++));
  }
  // Create the new link and joint
  BotLinkPrefab newLink;
  newLink.name = name;
  newLink.parentLink = parentLinkIdx;
  BotJointPrefab newJoint;
  newJoint.type = ArticulatedJointType::Hard;
  newJoint.name = newLink.name + "_joint";
  // Update parentLink for links at or after the insertion point
  for (auto& link : botPrefab.links) {
    if (link.parentLink >= newLinkIdx) {
      ++link.parentLink;
    }
  }
  // Shift transmission/tendon joint & link references at or after the insertion
  // point up by one to match the link/joint insertion below. The map is indexed
  // by old indices, so it must be built while botPrefab.links still has its
  // pre-insertion size. This is a pure shift (bijection, no kIndexNone), so
  // nothing is dropped; the freshly-inserted link is not yet referenced.
  DynamicArray<int> insertShift(isize(botPrefab.links));
  for (int i = 0; i < isize(insertShift); ++i) {
    insertShift[i] = i < newLinkIdx ? i : i + 1;
  }
  RemapTransmissionAndTendonIndices(botPrefab, insertShift);
  // Insert link at newLinkIdx by appending and rotating into place
  botPrefab.links.push_back(std::move(newLink));
  for (int i = isize(botPrefab.links) - 1; i > newLinkIdx; --i) {
    std::swap(botPrefab.links[i], botPrefab.links[i - 1]);
  }
  // Insert joint at newLinkIdx by appending and rotating into place
  botPrefab.joints.push_back(std::move(newJoint));
  for (int i = isize(botPrefab.joints) - 1; i > newLinkIdx; --i) {
    std::swap(botPrefab.joints[i], botPrefab.joints[i - 1]);
  }
  return newLinkIdx;
}

void superdex::robotics::RemoveLinkAndDescendants(
    BotPrefab& botPrefab,
    int linkIdx,
    bool keepParentJoint,
    IBotLoader const& loader,
    int& outNewParentIdx,
    BotJointPrefab& outConnectingJoint,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  // Find linkToReplace by name; error if not found or is root or OOB
  MOCHI_ERROR_IF(linkIdx == kIndexNone, error, "Link to replace not found");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(linkIdx == 0, error, "Cannot replace root link");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      linkIdx < 0 || linkIdx >= botPrefab.links.size(), error, "Link index is out of bounds");
  MOCHI_ERROR_RETURN(error);
  RecordNestedSoftBoneLinks(botPrefab, loader, error);
  MOCHI_ERROR_RETURN(error);
  // Save the parent link index and connecting joint
  int const parentLinkIdx = botPrefab.links[linkIdx].parentLink;
  outConnectingJoint = botPrefab.joints[linkIdx];
  // Save connecting joint's default positions using _dofIndices
  int const connectingJointIdx = linkIdx;
  DynamicArray<real> connectingJointDefaultPositions;
  for (size_t iDof = 0; iDof < botPrefab._dofIndices.size(); ++iDof) {
    if (botPrefab._dofIndices[iDof] == connectingJointIdx) {
      if (iDof < botPrefab.defaultPose.size()) {
        connectingJointDefaultPositions.push_back(botPrefab.defaultPose[iDof]);
      } else {
        connectingJointDefaultPositions.push_back(0_r);
      }
    }
  }
  // Mark link and descendants for removal
  DynamicArray<bool> toRemove(botPrefab.links.size(), false);
  toRemove[linkIdx] = true;
  for (int i = linkIdx + 1; i < isize(botPrefab.links); ++i) {
    if (toRemove[botPrefab.links[i].parentLink]) {
      toRemove[i] = true;
    }
  }
  // Build new links/joints arrays with remapped indices
  DynamicArray<int> indexMap(botPrefab.links.size(), kIndexNone);
  DynamicArray<BotLinkPrefab> newLinks;
  DynamicArray<BotJointPrefab> newJoints;
  std::unordered_set<std::string_view> removedLinks;
  for (int i = 0; i < isize(botPrefab.links); ++i) {
    if (toRemove[i]) {
      removedLinks.insert(std::string_view(botPrefab.links[i].name));
    } else {
      indexMap[i] = isize(newLinks);
      BotLinkPrefab link = botPrefab.links[i];
      if (link.parentLink != kIndexNone) {
        link.parentLink = indexMap[link.parentLink];
      }
      newLinks.push_back(link);
      newJoints.push_back(botPrefab.joints[i]); // joint i goes with link i
    }
  }
  // Drop cycles that reference removed links and remap surviving valid endpoints.
  // Preserve pre-existing malformed indices so validation can report them.
  auto& cycles = botPrefab.cycles;
  cycles.erase(
      std::remove_if(
          cycles.begin(),
          cycles.end(),
          [&](ArticulatedCycleJointParams const& cycle) {
            return (cycle.parentLink >= 0 && cycle.parentLink < isize(indexMap) &&
                    indexMap[cycle.parentLink] == kIndexNone) ||
                (cycle.childLink >= 0 && cycle.childLink < isize(indexMap) &&
                 indexMap[cycle.childLink] == kIndexNone);
          }),
      cycles.end());
  for (auto& cycle : cycles) {
    if (cycle.parentLink >= 0 && cycle.parentLink < isize(indexMap)) {
      cycle.parentLink = indexMap[cycle.parentLink];
    }
    if (cycle.childLink >= 0 && cycle.childLink < isize(indexMap)) {
      cycle.childLink = indexMap[cycle.childLink];
    }
  }
  // Remap surviving transmission/tendon joint & link references and drop any
  // transmission/tendon that referenced a removed joint or link (indexMap entry
  // == kIndexNone), mirroring the cycle handling above.
  RemapTransmissionAndTendonIndices(botPrefab, indexMap);
  // Determine which joints are being deleted
  std::unordered_set<int> jointsToDelete;
  for (int i = 0; i < isize(botPrefab.links); ++i) {
    if (toRemove[i]) {
      jointsToDelete.insert(i);
    }
  }
  // Rebuild defaultJointPositions for surviving DOFs
  DynamicArray<real> newDefaultJointPositions;
  for (size_t iDof = 0; iDof < botPrefab._dofIndices.size(); ++iDof) {
    int const jointIdx = botPrefab._dofIndices[iDof];
    if (jointsToDelete.count(jointIdx) == 0) {
      if (iDof < botPrefab.defaultPose.size()) {
        newDefaultJointPositions.push_back(botPrefab.defaultPose[iDof]);
      } else {
        newDefaultJointPositions.push_back(0_r);
      }
    }
  }
  // Drop the nested soft actors that move with a removed link: their nodes would come loose
  auto const removed = [&](DynamicString const& name) {
    return removedLinks.contains(std::string_view(name));
  };
  for (int s = isize(botPrefab.nestedSoftActors) - 1; s >= 0; --s) {
    auto const& soft = botPrefab.nestedSoftActors[s];
    auto const& boneLinks = botPrefab._nestedSoftBoneLinks[s];
    bool const drop =
        soft.link.empty() ? std::ranges::any_of(boneLinks, removed) : removed(soft.link);
    if (drop) {
      botPrefab.nestedSoftActors.erase(botPrefab.nestedSoftActors.begin() + s);
      botPrefab._nestedSoftBoneLinks.erase(botPrefab._nestedSoftBoneLinks.begin() + s);
    }
  }
  botPrefab.links = std::move(newLinks);
  botPrefab.joints = std::move(newJoints);
  botPrefab.defaultPose = std::move(newDefaultJointPositions);
  if (keepParentJoint) {
    // Append the connecting joint's default positions
    // (the joint itself will be pushed by the caller via AttachLink/AttachBot)
    for (real const pos : connectingJointDefaultPositions) {
      botPrefab.defaultPose.push_back(pos);
    }
  }
  // Return remapped parent index
  outNewParentIdx = indexMap[parentLinkIdx];
}

void superdex::robotics::RemoveLinkAndDescendants(
    BotPrefab& botPrefab,
    int linkIdx,
    IBotLoader const& loader,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  int newParentIdx = 0;
  BotJointPrefab connectingJoint;
  bool keepParentJoint = false;
  RemoveLinkAndDescendants(
      botPrefab, linkIdx, keepParentJoint, loader, newParentIdx, connectingJoint, error);
}

void superdex::robotics::ApplyMod(
    BotPrefab& botPrefab,
    AttachLink const& mod,
    IBotLoader const& /*unused*/,
    bool /*validate*/,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  int const parentLinkIdx = FindLinkIndexByName(botPrefab, mod.parentLinkName);
  MOCHI_ERROR_IF(parentLinkIdx == kIndexNone, error, "Parent link not found");
  MOCHI_ERROR_RETURN(error);
  BotLinkPrefab newLink = mod.link;
  newLink.parentLink = parentLinkIdx;
  newLink._parentFromLink = mod.joint.parentLinkFromJoint;
  newLink._index = isize(botPrefab.links);
  newLink._childrenIndices.clear();
  botPrefab.joints.push_back(mod.joint);
  botPrefab.links.push_back(newLink);
}

namespace {

// Checked before the attached bot is loaded, so a bad link is reported first.
void CheckParentLink(BotPrefab const& botPrefab, AttachBot const& mod, Error& error) {
  MOCHI_ERROR_IF(
      FindLinkIndexByName(botPrefab, mod.parentLinkName) == kIndexNone,
      error,
      "Parent link not found");
}

// Remove the link a ReplaceLinkWithBot replaces and return the AttachBot that puts its bot there.
AttachBot ReplaceLinkWithAttachBot(
    BotPrefab& botPrefab,
    ReplaceLinkWithBot const& mod,
    IBotLoader const& loader,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  int newParentIdx = 0;
  BotJointPrefab connectingJoint;
  auto linkIdx = FindLinkIndexByName(botPrefab, mod.linkToReplace);
  MOCHI_ERROR_IF(linkIdx == kIndexNone, error, "Link to replace not found");
  RemoveLinkAndDescendants(botPrefab, linkIdx, true, loader, newParentIdx, connectingJoint, error);
  MOCHI_ERROR_RETURN(error, {});
  AttachBot attachMod;
  attachMod.path = mod.path;
  attachMod.prefix = mod.prefix;
  attachMod.parentLinkName = botPrefab.links[newParentIdx].name;
  attachMod.joint = connectingJoint;
  return attachMod;
}

void AttachComposedBot(
    BotPrefab& botPrefab,
    AttachBot const& mod,
    BotPrefab const& child,
    IBotLoader const& loader,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  int const parentLinkIdx = FindLinkIndexByName(botPrefab, mod.parentLinkName);
  MOCHI_ERROR_IF(parentLinkIdx == kIndexNone, error, "Parent link not found");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      child.scale != 1_r, error, "BotPrefab::scale is not supported for bots attached by mods");
  // A blended skin names the nested soft actors it blends, which the prefix would rename
  MOCHI_ERROR_IF(
      child.skin.has_value() && !child.nestedSoftActors.empty() && !mod.prefix.empty(),
      error,
      "AttachBot cannot prefix a bot with both a skin and nested soft actors");
  MOCHI_ERROR_RETURN(error);
  if (child.links.empty()) {
    MOCHI_LOG_WARNING("BuiltBot: Child bot '%s' has no links", mod.path.c_str());
    MOCHI_ERROR_SET(error, "Child bot has no links");
    MOCHI_ERROR_RETURN(error);
  }
  // A bot has one self-contact rule: the base's, else one an attached bot names. A child that names
  // a rule the bot names otherwise refuses the combo instead of silently dropping its rule.
  MOCHI_ERROR_IF(
      child.selfContactFilter && botPrefab.selfContactFilter &&
          *child.selfContactFilter != *botPrefab.selfContactFilter,
      error,
      "Cannot attach a bot whose selfContactFilter differs from the bot's (a combo has one rule).");
  MOCHI_ERROR_RETURN(error);
  if (!botPrefab.selfContactFilter) {
    botPrefab.selfContactFilter = child.selfContactFilter;
  }
  // A bot supports at most one skin, so a skinned child cannot be attached onto a bot that already
  // has one.
  MOCHI_ERROR_IF(
      child.skin.has_value() && botPrefab.skin.has_value(),
      error,
      "Cannot attach a skinned bot onto a bot that already has a skin (a bot supports at most one skin).");
  MOCHI_ERROR_RETURN(error);
  if (mod.attachLinearTransmissions) {
    for (auto const& transmission : child.linearTransmissions) {
      for (int jointIdx : transmission.jointIndices) {
        MOCHI_ERROR_IF(
            jointIdx <= 0 || jointIdx >= isize(child.joints),
            error,
            "AttachBot::attachLinearTransmissions: a linear transmission of the attached bot names a "
            "joint index that is out of range or is its world joint (0)");
        MOCHI_ERROR_RETURN(error);
      }
    }
  }
  // The child's articulation root in the bot's at the zero pose, which places the child's nested
  // soft actors. Walks the joints, since the cached DoF data may be stale here.
  TransformRT rootFromChildRoot = mod.joint.parentLinkFromJoint *
      child.links[0].parentJointFromLink *
      Invert(child.joints[0].parentLinkFromJoint * child.links[0].parentJointFromLink);
  for (int l = parentLinkIdx; l != kIndexNone; l = botPrefab.links[l].parentLink) {
    rootFromChildRoot = botPrefab.joints[l].parentLinkFromJoint *
        botPrefab.links[l].parentJointFromLink * rootFromChildRoot;
  }
  // Record current link count for index offset
  int const linkOffset = isize(botPrefab.links);
  int const jointOffset = isize(botPrefab.joints);
  // Append child joints, replacing child's world joint (index 0) with connecting joint
  for (int iJoint = 0; iJoint < isize(child.joints); ++iJoint) {
    BotJointPrefab prefixedJoint;
    if (iJoint == 0) {
      prefixedJoint = mod.joint;
    } else {
      prefixedJoint = child.joints[iJoint];
      prefixedJoint.name = mod.prefix + child.joints[iJoint].name;
    }
    botPrefab.joints.push_back(prefixedJoint);
  }
  // Append child links with prefixed names and remapped indices
  for (int iLink = 0; iLink < isize(child.links); ++iLink) {
    BotLinkPrefab prefixedLink = child.links[iLink];
    prefixedLink.name = mod.prefix + child.links[iLink].name;
    if (iLink == 0) {
      // Root link of child: attach to parent link
      prefixedLink.parentLink = parentLinkIdx;
      prefixedLink._parentFromLink = mod.joint.parentLinkFromJoint;
    } else {
      // Non-root link: offset parent index
      prefixedLink.parentLink = child.links[iLink].parentLink + linkOffset;
    }
    // Remap children indices (will be rebuilt by RebuildBotData anyway)
    prefixedLink._childrenIndices.clear();
    for (int childIdx : child.links[iLink]._childrenIndices) {
      prefixedLink._childrenIndices.push_back(childIdx + linkOffset);
    }
    // Update _index
    prefixedLink._index = linkOffset + iLink;
    botPrefab.links.push_back(prefixedLink);
  }
  // Append child nested soft actors with prefixed names and links, their shapes and render models
  // re-posed from the child's root frame into the bot's (at the zero pose). One without a link
  // binds its bones to the prefixed child links.
  botPrefab._nestedSoftBoneLinks.resize(botPrefab.nestedSoftActors.size());
  for (int s = 0; s < isize(child.nestedSoftActors); ++s) {
    auto soft = child.nestedSoftActors[s];
    soft.name = mod.prefix + soft.name;
    TransformRT const rootFromShape =
        rootFromChildRoot * TransformRT(soft.shapeRotation, soft.shapeTranslation);
    TransformRT const rootFromRenderModel =
        rootFromChildRoot * TransformRT(soft.renderModelRotation, soft.renderModelTranslation);
    soft.shapeRotation = rootFromShape.GetRotation();
    soft.shapeTranslation = rootFromShape.GetTranslation();
    soft.renderModelRotation = rootFromRenderModel.GetRotation();
    soft.renderModelTranslation = rootFromRenderModel.GetTranslation();
    DynamicArray<DynamicString> boneLinks;
    if (!soft.link.empty()) {
      soft.link = mod.prefix + soft.link;
    } else {
      if (s < isize(child._nestedSoftBoneLinks)) {
        boneLinks = child._nestedSoftBoneLinks[s];
      }
      if (boneLinks.empty()) {
        boneLinks = MakeNestedSoftBoneLinks(soft, child.links, loader, error);
        MOCHI_ERROR_RETURN(error);
      }
      for (auto& name : boneLinks) {
        name = name.empty() ? name : mod.prefix + name;
      }
    }
    botPrefab.nestedSoftActors.push_back(std::move(soft));
    botPrefab._nestedSoftBoneLinks.push_back(std::move(boneLinks));
  }
  // Append default joint positions from child
  for (real pos : child.defaultPose) {
    botPrefab.defaultPose.push_back(pos);
  }
  // Append child contact overrides with prefixed link names. A party that names the child's skin
  // (the child's own top-level actor name) is re-pointed to this bot's top-level actor name,
  // because the child skin is adopted below and referenced by the composed bot's name (see
  // GetBotSkinName).
  std::string_view const childSkinName =
      child.skin.has_value() ? GetBotSkinName(child) : std::string_view{};
  for (auto const& over : child.contactOverrides) {
    BotContactOverride prefixed = over;
    if (!childSkinName.empty() && std::string_view(over.linkA) == childSkinName) {
      prefixed.linkA = botPrefab.name;
    } else {
      prefixed.linkA = mod.prefix + over.linkA;
    }
    if (!childSkinName.empty() && std::string_view(over.linkB) == childSkinName) {
      prefixed.linkB = botPrefab.name;
    } else {
      prefixed.linkB = mod.prefix + over.linkB;
    }
    botPrefab.contactOverrides.push_back(std::move(prefixed));
  }
  // Append child cycle joints, offsetting valid child-local link indices into
  // the merged link array. Preserve malformed indices for validation.
  int const childNumLinks = isize(child.links);
  for (auto const& cycle : child.cycles) {
    ArticulatedCycleJointParams offsetCycle = cycle;
    if (cycle.parentLink >= 0 && cycle.parentLink < childNumLinks) {
      offsetCycle.parentLink += linkOffset;
    }
    if (cycle.childLink >= 0 && cycle.childLink < childNumLinks) {
      offsetCycle.childLink += linkOffset;
    }
    botPrefab.cycles.push_back(offsetCycle);
  }
  if (mod.attachLinearTransmissions) {
    for (auto const& transmission : child.linearTransmissions) {
      BotLinearTransmissionPrefab offsetTransmission = transmission;
      offsetTransmission.name = mod.prefix + transmission.name;
      for (int& jointIdx : offsetTransmission.jointIndices) {
        jointIdx += jointOffset;
      }
      botPrefab.linearTransmissions.push_back(std::move(offsetTransmission));
    }
  }
  // Adopt the child's skin (the base has none; verified above). Record the composed link name each
  // skin bone binds to (_skinBoneLinks) so the skin's baked bone indices can be remapped onto the
  // reordered composed skeleton in BuildArticulatedActorParams. Link names are stable across the
  // RebuildBotData re-sort, so this mapping survives composition.
  if (child.skin.has_value()) {
    botPrefab.skin = child.skin;
    botPrefab._skinBoneLinks.clear();
    if (!child._skinBoneLinks.empty()) {
      // Nested combo: the child already carries a bone->link mapping; extend the prefix.
      for (auto const& name : child._skinBoneLinks) {
        botPrefab._skinBoneLinks.push_back(mod.prefix + name);
      }
    } else {
      // Leaf child: skin bone b is identity with the child's link order (child.links is in bone
      // order), so bone b binds to child link b.
      for (int iLink = 0; iLink < childNumLinks; ++iLink) {
        botPrefab._skinBoneLinks.push_back(mod.prefix + child.links[iLink].name);
      }
    }
  }
}

} // namespace

void superdex::robotics::ApplyMod(
    BotPrefab& botPrefab,
    AttachBot const& mod,
    IBotLoader const& loader,
    bool validate,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  CheckParentLink(botPrefab, mod, error);
  // Load child bot recursively (supports nested combos)
  BotPrefab const child = LoadBotPrefab(mod.path, loader, validate, error);
  AttachComposedBot(botPrefab, mod, child, loader, error);
}

void superdex::robotics::ApplyMod(
    BotPrefab& botPrefab,
    ReplaceLink const& mod,
    IBotLoader const& loader,
    bool validate,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  int newParentIdx = 0;
  BotJointPrefab connectingJoint;
  auto linkIdx = FindLinkIndexByName(botPrefab, mod.linkToReplace);
  MOCHI_ERROR_IF(linkIdx == kIndexNone, error, "Link to replace not found");
  MOCHI_ERROR_RETURN(error);
  RemoveLinkAndDescendants(botPrefab, linkIdx, true, loader, newParentIdx, connectingJoint, error);
  MOCHI_ERROR_RETURN(error);
  AttachLink attachMod;
  attachMod.link = mod.link;
  attachMod.parentLinkName = botPrefab.links[newParentIdx].name;
  attachMod.joint = connectingJoint;
  ApplyMod(botPrefab, attachMod, loader, validate, error);
}

void superdex::robotics::ApplyMod(
    BotPrefab& botPrefab,
    ReplaceLinkWithBot const& mod,
    IBotLoader const& loader,
    bool validate,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  AttachBot const attachMod = ReplaceLinkWithAttachBot(botPrefab, mod, loader, error);
  ApplyMod(botPrefab, attachMod, loader, validate, error);
}

void superdex::robotics::ApplyMod(
    BotPrefab& botPrefab,
    AttachSkin const& mod,
    IBotLoader const& /*loader*/,
    bool /*validate*/,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  // A bot supports at most one skin.
  MOCHI_ERROR_IF(
      botPrefab.skin.has_value(),
      error,
      "Cannot attach a skin to a bot that already has one (a bot supports at most one skin).");
  MOCHI_ERROR_RETURN(error);
  botPrefab.skin = mod.skin;
  // Record the link each skin bone binds to by NAME: identity, i.e. skin bone b -> the bot's link b
  // in its current order. Names are stable across RebuildBotData's re-sort and nested composition,
  // so the skin's baked bone indices remap correctly in BuildArticulatedActorParams. This mirrors
  // the AttachBot "leaf child" branch and reduces to the base-bot identity skin path when the link
  // order is unchanged.
  botPrefab._skinBoneLinks.clear();
  botPrefab._skinBoneLinks.reserve(isize(botPrefab.links));
  for (auto const& link : botPrefab.links) {
    botPrefab._skinBoneLinks.push_back(link.name);
  }
}

void superdex::robotics::ApplyMod(
    BotPrefab& botPrefab,
    AttachNestedSoftActor const& mod,
    IBotLoader const& loader,
    bool /*validate*/,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const& soft = mod.nestedSoftActor;
  MOCHI_ERROR_IF(
      !soft.link.empty() && FindLinkIndexByName(botPrefab, soft.link) == kIndexNone,
      error,
      "Nested soft actor link not found");
  MOCHI_ERROR_RETURN(error);
  DynamicArray<DynamicString> boneLinks;
  if (soft.link.empty()) {
    boneLinks = MakeNestedSoftBoneLinks(soft, botPrefab.links, loader, error);
    MOCHI_ERROR_RETURN(error);
  }
  botPrefab._nestedSoftBoneLinks.resize(botPrefab.nestedSoftActors.size());
  botPrefab.nestedSoftActors.push_back(soft);
  botPrefab._nestedSoftBoneLinks.push_back(std::move(boneLinks));
}

namespace {

template <typename T, typename F>
void EraseIf(DynamicArray<T>& array, F const& f) {
  array.erase(std::remove_if(array.begin(), array.end(), f), array.end());
}

constexpr std::string_view kOtherLinkInput = "../";

// The link a sensor input reads from by name (`../link/sensor`), or empty.
std::string_view InputLink(std::string_view input) {
  size_t const slash = input.find('/', kOtherLinkInput.size());
  return input.starts_with(kOtherLinkInput) && slash != std::string_view::npos
      ? input.substr(kOtherLinkInput.size(), slash - kOtherLinkInput.size())
      : std::string_view();
}

// For each link of a rebuilt bot, whether it is the link at linkIdx or one of its descendants.
DynamicArray<bool> Subtree(BotPrefab const& botPrefab, int linkIdx) {
  auto const& links = botPrefab.links;
  DynamicArray<bool> inside(links.size(), false);
  inside[linkIdx] = true;
  for (int i = linkIdx + 1; i < isize(links); ++i) {
    int const parent = links[i].parentLink;
    inside[i] = parent >= 0 && parent < i && inside[parent];
  }
  return inside;
}

// Removes mod.link, its subtree and the references to them; appends a warning to dropped for each
// cycle, transmission and tendon it drops. Returns the problem, if any.
std::string ApplyStructuralMod(
    BotPrefab& botPrefab,
    RemoveLink const& mod,
    IBotLoader const& loader,
    DynamicArray<std::string>& dropped,
    Error& error) {
  auto const& links = botPrefab.links;
  int const linkIdx = FindLinkIndexByName(botPrefab, mod.link);
  if (linkIdx == kIndexNone) {
    return Format("no link named '%s'", mod.link.c_str());
  } else if (linkIdx == 0) {
    return Format("'%s' is the root link", mod.link.c_str());
  }
  DynamicArray<bool> const removed = Subtree(botPrefab, linkIdx);
  std::set<std::string> names;
  for (int i = 0; i < isize(links); ++i) {
    if (removed[i]) {
      names.emplace(links[i].name);
    }
  }
  auto const isRemoved = [&](std::string_view name) { return names.contains(std::string(name)); };
  for (auto const& name : botPrefab._skinBoneLinks) {
    if (isRemoved(name)) {
      return Format("the skin is bound to link '%s'", name.c_str());
    }
  }
  for (int i = 0; i < isize(links); ++i) {
    for (auto const& sensor : links[i].sensors) {
      for (auto const& input : sensor.inputs) {
        if (!removed[i] && isRemoved(InputLink(input))) {
          return Format(
              "sensor '%s/%s' reads '%s' of a removed link",
              links[i].name.c_str(),
              sensor.name.c_str(),
              input.c_str());
        }
      }
    }
  }
  // As RemoveLinkAndDescendants drops them: joint i belongs to link i.
  auto const uses = [&](int i) { return i >= 0 && i < isize(links) && removed[i]; };
  auto const name = [&](int i) {
    return i >= 0 && i < isize(links) ? std::string(links[i].name) : std::to_string(i);
  };
  for (auto const& cycle : botPrefab.cycles) {
    if (uses(cycle.parentLink) || uses(cycle.childLink)) {
      dropped.push_back(Format(
          "dropped the cycle joint between '%s' and '%s'",
          name(cycle.parentLink).c_str(),
          name(cycle.childLink).c_str()));
    }
  }
  for (auto const& transmission : botPrefab.linearTransmissions) {
    if (std::ranges::any_of(transmission.jointIndices, uses)) {
      dropped.push_back(Format("dropped the linear transmission '%s'", transmission.name.c_str()));
    }
  }
  for (auto const& tendon : botPrefab.spatialTendons) {
    if (std::ranges::any_of(
            tendon.routingElements, [&](RoutingElement const& e) { return uses(e.index); })) {
      dropped.push_back(Format("dropped the spatial tendon '%s'", tendon.name.c_str()));
    }
  }
  EraseIf(botPrefab.contactOverrides, [&](BotContactOverride const& pair) {
    return isRemoved(pair.linkA) || isRemoved(pair.linkB);
  });
  RemoveLinkAndDescendants(botPrefab, linkIdx, loader, error);
  return {};
}

// Applies the renames. Returns the problem, if any.
std::string ApplyStructuralMod(
    BotPrefab& botPrefab,
    RenameLinks const& mod,
    IBotLoader const& /*loader*/,
    DynamicArray<std::string>& /*dropped*/,
    Error& /*error*/) {
  auto const isLink = [&](std::string_view name) {
    return FindLinkIndexByName(botPrefab, name) != kIndexNone;
  };
  auto const isJoint = [&](std::string_view name) {
    return std::ranges::any_of(botPrefab.joints, [&](BotJointPrefab const& joint) {
      return std::string_view(joint.name) == name;
    });
  };
  std::map<std::string, std::string> links;
  std::map<std::string, std::string> joints;
  std::set<std::string> froms;
  std::set<std::string> tos;
  for (auto const& rename : mod.renames) {
    std::string const from(rename.from);
    std::string const to(rename.to);
    bool const swaps = std::ranges::any_of(mod.renames, [&](BotRename const& other) {
      return other.from == rename.to && other.to == rename.from;
    });
    if (!isLink(from) && !isJoint(from)) {
      return Format("no link or joint named '%s'", from.c_str());
    } else if (to.empty()) {
      return Format("'%s' is renamed to an empty name", from.c_str());
    } else if (!froms.insert(from).second) {
      return Format("'%s' is renamed twice", from.c_str());
    } else if (!tos.insert(to).second) {
      return Format("two names are renamed to '%s'", to.c_str());
    } else if (swaps) {
      return Format("'%s' and '%s' swap names", from.c_str(), to.c_str());
    } else if (
        isLink(to) || isJoint(to) ||
        std::ranges::any_of(
            botPrefab.nestedSoftActors,
            [&](auto const& soft) { return std::string_view(soft.name) == to; }) ||
        (botPrefab.skin.has_value() && to == GetBotSkinName(botPrefab))) {
      return Format("'%s' is already taken", to.c_str());
    }
    if (isLink(from)) {
      links[from] = to;
    }
    if (isJoint(from)) {
      joints[from] = to;
    }
  }
  RenameBotLinks(botPrefab, links);
  for (auto& joint : botPrefab.joints) {
    RenameIfMapped(joints, joint.name);
  }
  return {};
}

template <typename Mod>
void ApplyStructuralModAndLog(
    BotPrefab& botPrefab,
    Mod const& mod,
    IBotLoader const& loader,
    char const* type,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  DynamicArray<std::string> dropped;
  std::string const problem = ApplyStructuralMod(botPrefab, mod, loader, dropped, error);
  for (auto const& message : dropped) {
    MOCHI_LOG_WARNING("%s \"%s\": %s", type, mod.name.c_str(), message.c_str());
  }
  if (!problem.empty()) {
    MOCHI_LOG_ERROR("%s \"%s\": %s", type, mod.name.c_str(), problem.c_str());
    MOCHI_ERROR_SET(error, "Cannot apply the modification");
  }
}

} // namespace

void superdex::robotics::ApplyMod(
    BotPrefab& botPrefab,
    RemoveLink const& mod,
    IBotLoader const& loader,
    bool /*validate*/,
    Error& error) {
  ApplyStructuralModAndLog(botPrefab, mod, loader, "RemoveLink", error);
}

void superdex::robotics::ApplyMod(
    BotPrefab& botPrefab,
    RenameLinks const& mod,
    IBotLoader const& loader,
    bool /*validate*/,
    Error& error) {
  ApplyStructuralModAndLog(botPrefab, mod, loader, "RenameLinks", error);
}

void superdex::robotics::RenameIfMapped(
    std::map<std::string, std::string> const& names,
    DynamicString& value) {
  auto const it = names.find(std::string(value));
  if (it != names.end()) {
    value.assign(it->second.c_str(), it->second.size()); // Keeps the string's allocator.
  }
}

void superdex::robotics::RenameBotLinks(
    BotPrefab& botPrefab,
    std::map<std::string, std::string> const& names) {
  for (auto& link : botPrefab.links) {
    RenameIfMapped(names, link.name);
    for (auto& sensor : link.sensors) {
      for (auto& input : sensor.inputs) {
        std::string_view const text(input);
        std::string_view const from = InputLink(text);
        auto const it = names.find(std::string(from));
        if (!from.empty() && it != names.end()) {
          std::string const renamed = std::string(kOtherLinkInput) + it->second +
              std::string(text.substr(kOtherLinkInput.size() + from.size()));
          input.assign(renamed.c_str(), renamed.size());
        }
      }
    }
  }
  for (auto& pair : botPrefab.contactOverrides) {
    RenameIfMapped(names, pair.linkA);
    RenameIfMapped(names, pair.linkB);
  }
  for (auto& name : botPrefab._skinBoneLinks) {
    RenameIfMapped(names, name);
  }
  for (auto& soft : botPrefab.nestedSoftActors) {
    RenameIfMapped(names, soft.link);
  }
  for (auto& boneLinks : botPrefab._nestedSoftBoneLinks) {
    for (auto& name : boneLinks) {
      RenameIfMapped(names, name);
    }
  }
}

namespace {

char const* GetBotModTypeName(BotMod const& mod) {
  auto const& variant =
      static_cast<SReflect::VariantTypeInfo const&>(SReflect::GetTypeInfo<BotMod>());
  if (mod.index() < variant._innerTypes.size()) {
    std::string_view full = variant._innerTypes[mod.index()]->_name;
    auto const pos = full.rfind("::");
    return (pos == std::string_view::npos ? full : full.substr(pos + 2)).data();
  }
  return "BotMod";
}

// The top file's modification that added each link, joint and the skin, by name; -1 for the base.
struct PartSources {
  explicit PartSources(BotPrefab const& bot) {
    Follow(bot, nullptr, -1);
  }

  // Before mod: a replaced link and its subtree are forgotten, so what it brings back under the
  // same names is new, except the replaced link's joint, which the replacement keeps.
  void Forget(BotPrefab const& bot, BotMod const& mod) {
    std::string_view replaced;
    if (auto const* replaceLink = std::get_if<ReplaceLink>(&mod)) {
      replaced = replaceLink->linkToReplace;
    } else if (auto const* replaceWithBot = std::get_if<ReplaceLinkWithBot>(&mod)) {
      replaced = replaceWithBot->linkToReplace;
    }
    int const replacedIdx =
        IsEnabled(mod) && !replaced.empty() ? FindLinkIndexByName(bot, replaced) : -1;
    if (replacedIdx <= 0) {
      return;
    }
    DynamicArray<bool> const subtree = Subtree(bot, replacedIdx);
    for (int i = 0; i < isize(bot.links); ++i) {
      if (subtree[i]) {
        links.erase(std::string(bot.links[i].name));
        if (i != replacedIdx) {
          joints.erase(std::string(bot.joints[i].name));
        }
      }
    }
  }

  // After mod (or for the base when mod is null): renamed parts keep their source, removed ones
  // are forgotten and new ones come from mod. A bot that mod attaches brings joints held by the
  // bot's own file, except the mount joint an AttachBot's body holds.
  void Follow(BotPrefab const& bot, BotMod const* mod, int index) {
    auto const* attach = mod ? std::get_if<AttachBot>(mod) : nullptr;
    bool const attachesBot = attach || (mod && std::holds_alternative<ReplaceLinkWithBot>(*mod));
    auto const* rename = mod && IsEnabled(*mod) ? std::get_if<RenameLinks>(mod) : nullptr;
    for (auto const& r :
         rename ? Span<BotRename const>(rename->renames) : Span<BotRename const>{}) {
      for (auto* names : {&links, &joints}) {
        if (auto node = names->extract(std::string(r.from))) {
          node.key() = std::string(r.to);
          names->insert(std::move(node));
        }
      }
    }
    std::set<std::string> linkNames;
    std::set<std::string> jointNames;
    for (int i = 0; i < isize(bot.links); ++i) {
      linkNames.emplace(bot.links[i].name);
      jointNames.emplace(bot.joints[i].name);
      links.emplace(bot.links[i].name, index);
      bool const inBody = !attachesBot || (attach && bot.joints[i].name == attach->joint.name);
      joints.emplace(bot.joints[i].name, inBody ? index : -1);
    }
    std::erase_if(links, [&](auto const& source) { return !linkNames.contains(source.first); });
    std::erase_if(joints, [&](auto const& source) { return !jointNames.contains(source.first); });
    if (!bot.skin.has_value()) {
      skin.reset();
    } else if (!skin) {
      skin = index;
    }
  }

  static bool IsEnabled(BotMod const& mod) {
    return std::visit([](auto const& m) { return m.enabled; }, mod);
  }

  std::map<std::string, int> links;
  std::map<std::string, int> joints;
  std::optional<int> skin; // Empty: no skin.
};

// Lexical cache identity: preserves symlink directory context so two symlinks A/part and B/part
// pointing at one canonical file still resolve sibling relative assets against their own folder.
std::string GetBotCacheKey(std::string_view path) {
  if (path.empty()) {
    return {};
  }
  return std::filesystem::path(path).lexically_normal().generic_string();
}
// Composes the bots of one top-level call: tracks the files being composed (to detect cycles and
// name the chain in errors) and caches each composed file.
class BotComposer {
 public:
  BotComposer(IBotLoader const& loader, bool validate, ComposeBotResults* results)
      : _loader(loader), _validate(validate), _results(results) {}

  BotPrefab ComposeFile(std::string_view path, Error& error);

  BotPrefab ComposeRecipe(ModBotPrefab const& modBotPrefab, std::string_view path, Error& error);

  void Report() const;

 private:
  struct File {
    std::string key; // Empty for a recipe that has no file.
    std::string cycleKey; // See CycleKey; empty for a recipe that has no file.
    std::string name;
    std::string step; // The base, a modification, ...
    int height = 1; // Files in the longest chain from this one down, itself included.
    DynamicArray<int> failedReplacements; // Replace entries of its Override report mode skipped.
  };

  // A replace/with entry, in effect while its file is composed.
  struct Replacement {
    std::string replaceKey;
    std::string replace;
    std::string withKey;
    std::string with;
    std::string file; // The declaring file, for results.
    int scope = 0; // The composition of the declaring file.
    int entry = 0;
    bool used = false;
    bool recorded = false;
  };

  struct ComposedFile {
    BotPrefab botPrefab;
    int height = 1;
  };

  // Compose path, whose canonical key is key, without replacing it.
  BotPrefab ComposeResolved(std::string key, std::string_view path, Error& error);

  // The outermost entry in effect for the file with this key, or -1.
  int Winner(std::string const& key) const;

  // The key of a file and what its composition depends on: for each replaced file, the winning
  // with and whether it is off. A cycle repeats it.
  std::string CycleKey(std::string key) const;

  // The cache key of a file: the file and the replacements in effect, and which of them are off.
  std::string CacheKey(std::string key) const;

  BotPrefab Build(ModBotPrefab const& buildParams, Error& error);

  // Check the entries of the recipe's Override and put its replacements in effect.
  void AddReplacements(Override const& block, int index, Error& error);

  // Whether path, its base chain, a bot it attaches or a with it replaces a bot with, at any depth,
  // is the file with this key.
  bool IsBuiltFrom(std::string const& path, std::string const& key) const;

  void FailReplacement(int entry, std::string const& replace, std::string message, Error& error);

  DynamicString IssueFile() const;

  void ApplyOverride(
      BotPrefab& botPrefab,
      ModBotPrefab const& buildParams,
      int index,
      Override const& block,
      Error& error);

  // Keep issue in the results with the chain that led to its file, or log it.
  void AddIssue(BotComposeIssue issue);

  // The files being composed, with the step of each that referenced the next.
  DynamicArray<BotChainLink> ChainLinks() const;

  std::string FormatChain() const;

  // Describe the first error with the file and step that set it, and detail if not empty instead of
  // the error's description.
  void RecordError(Error const& error, std::string const& detail = {});

  IBotLoader const& _loader;
  bool const _validate;
  ComposeBotResults* const _results;
  DynamicArray<File> _files;
  std::unordered_map<std::string, ComposedFile> _cache;
  DynamicArray<Replacement> _replacements; // In effect, outermost file first.
  std::set<std::string> _suspended; // Replaced files whose with file is being composed.
  int _scopes = 0;
  std::string _errorMessage;
  // Log the message for a caller that asked for no results only if it says more than the error.
  bool _logError = false;
};

// Rule A: for each original file, the outermost entry in effect wins. Inside the file its with
// names, however that file is reached, the original means the original at every level.
BotPrefab BotComposer::ComposeFile(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string key = CanonicalBotFileKey(path);
  std::string resolved(path);
  for (auto& replacement : _replacements) {
    replacement.used |= !key.empty() && replacement.replaceKey == key;
  }
  int const winner = key.empty() || _suspended.contains(key) ? -1 : Winner(key);
  if (winner >= 0) {
    Replacement& replacement = _replacements[winner];
    if (_results && !replacement.recorded) {
      _results->replacements.push_back({
          .replace = DynamicString(replacement.replace),
          .with = DynamicString(replacement.with),
          .file = DynamicString(replacement.file),
          .entry = replacement.entry,
      });
      auto& recorded = _results->replacements.back();
      recorded.chainLinks = ChainLinks();
      recorded.chainLinks.push_back(
          {.file = DynamicString(path), .step = DynamicString(_files.back().step)});
      replacement.recorded = true;
    }
    key = replacement.withKey;
    resolved = replacement.with;
  }
  DynamicArray<std::string> suspended;
  for (int i = 0; i < isize(_replacements); ++i) {
    std::string const& original = _replacements[i].replaceKey;
    if (_replacements[i].withKey == key && Winner(original) == i &&
        _suspended.insert(original).second) {
      suspended.push_back(original);
    }
  }
  BotPrefab botPrefab = ComposeResolved(key, resolved, error);
  for (auto const& original : suspended) {
    _suspended.erase(original);
  }
  return botPrefab;
}

int BotComposer::Winner(std::string const& key) const {
  auto const it = std::ranges::find(_replacements, key, &Replacement::replaceKey);
  return it == _replacements.end() ? -1 : static_cast<int>(it - _replacements.begin());
}

std::string BotComposer::CycleKey(std::string key) const {
  std::map<std::string, std::string> winners;
  for (auto const& replacement : _replacements) {
    winners.try_emplace(
        replacement.replaceKey,
        (_suspended.contains(replacement.replaceKey) ? "!" : "") + replacement.withKey);
  }
  for (auto const& [original, with] : winners) {
    key += "\n" + original + ">" + with;
  }
  return key;
}

std::string BotComposer::CacheKey(std::string key) const {
  for (auto const& replacement : _replacements) {
    key += Format(
        "\n%s%d:%d",
        _suspended.contains(replacement.replaceKey) ? "!" : "",
        replacement.scope,
        replacement.entry);
  }
  return key;
}

// Rule B: a composition depends only on its file and replacement state, never on attachment order
// or the cache, so a cycle is the same file reached again in the same state (see CycleKey).
BotPrefab BotComposer::ComposeResolved(std::string key, std::string_view path, Error& error) {
  std::string cacheKey = CacheKey(GetBotCacheKey(path));
  std::string cycleKey = CycleKey(key);
  auto const cached = _cache.find(cacheKey);
  int height = cached != _cache.end() ? cached->second.height : 1;
  if (!cycleKey.empty() &&
      std::ranges::any_of(_files, [&](File const& file) { return file.cycleKey == cycleKey; })) {
    MOCHI_ERROR_SET(error, "Bot files reference each other in a cycle");
  } else if (isize(_files) + height > kMaxBotFileNesting) {
    MOCHI_ERROR_SET(error, "Bot files nest too deeply");
  }

  BotPrefab botPrefab;
  if (error.IsOK() && cached != _cache.end()) {
    botPrefab = cached->second.botPrefab;
  } else {
    _files.push_back({.key = key, .cycleKey = std::move(cycleKey), .name = std::string(path)});
    if (!error.IsOK()) {
      _errorMessage = Format("%s: %s", error.GetDescription(), FormatChain().c_str());
      _logError = true;
    } else {
      std::string detail;
      BotFileContent content = _loader.LoadBotFile(path, error, &detail);
      RecordError(error, detail);
      if (auto const* modBotPrefab = std::get_if<ModBotPrefab>(&content)) {
        botPrefab = Build(*modBotPrefab, error);
      } else {
        botPrefab = std::move(std::get<BotPrefab>(content));
        if (_validate) {
          Validate(botPrefab, nullptr, error);
        }
      }
      RecordError(error);
    }
    height = _files.back().height;
    _files.pop_back();
    if (error.IsOK()) {
      _cache.emplace(std::move(cacheKey), ComposedFile{botPrefab, height});
    }
  }
  if (!_files.empty()) {
    _files.back().height = std::max(_files.back().height, height + 1);
  }
  return botPrefab;
}

BotPrefab
BotComposer::ComposeRecipe(ModBotPrefab const& modBotPrefab, std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string key = CanonicalBotFileKey(path);
  std::string cycleKey = key.empty() ? key : CycleKey(key);
  _files.push_back(
      {.key = std::move(key),
       .cycleKey = std::move(cycleKey),
       .name = std::string(path.empty() ? std::string_view(modBotPrefab.name) : path)});
  BotPrefab botPrefab = Build(modBotPrefab, error);
  RecordError(error);
  _files.pop_back();
  return botPrefab;
}

void BotComposer::Report() const {
  if (_results) {
    _results->errorMessage = _errorMessage;
  } else if (_logError) {
    MOCHI_LOG_ERROR("%s", _errorMessage.c_str());
  }
}

BotPrefab BotComposer::Build(ModBotPrefab const& buildParams, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  auto const& mods = buildParams.modifications;
  int const numMods = isize(mods);
  auto const* block = numMods > 0 ? std::get_if<Override>(&mods.back()) : nullptr;
  int const outerReplacements = isize(_replacements);
  MOCHI_DEFER(_replacements.erase(_replacements.begin() + outerReplacements, _replacements.end()));
  if (block) {
    AddReplacements(*block, numMods - 1, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  // A mod bot without a base starts from an empty bot -- newly created mod bots have no base
  // assigned yet.
  BotPrefab botPrefab;
  if (!buildParams.base.empty()) {
    _files.back().step = "base";
    botPrefab = ComposeFile(buildParams.base, error);
    MOCHI_ERROR_IF(
        botPrefab.scale != 1_r,
        error,
        "BotPrefab::scale is not supported for bots composed with mods");
    if (_validate) {
      Validate(botPrefab, nullptr, error);
    }
    MOCHI_ERROR_RETURN(error, {});
  }
  _files.back().step.clear();
  // Rebuild to populate _dofIndices before any mods
  RebuildBotData(botPrefab, error);
  MOCHI_ERROR_RETURN(error, {});
  RecordNestedSoftBoneLinks(botPrefab, _loader, error);
  MOCHI_ERROR_RETURN(error, {});
  superdex::robotics::details::InheritAsChild(botPrefab, buildParams.name);
  bool const isTop = _results && isize(_files) == 1;
  std::optional<PartSources> sources;
  if (isTop) {
    sources.emplace(botPrefab);
  }
  // Process each modification
  for (int iMod = 0; iMod < numMods - (block ? 1 : 0); ++iMod) {
    auto const& mod = mods[iMod];
    if (sources) {
      sources->Forget(botPrefab, mod);
    }
    std::visit(
        [&](auto const& m) {
          _files.back().step =
              Format("%s [%d] \"%s\"", GetBotModTypeName(mod), iMod, m.name.c_str());
          using Mod = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<Mod, Override>) {
            MOCHI_ERROR_SET(error, "The Override modification must be the last modification");
          }
          if (!m.enabled || !error.IsOK()) {
            return;
          }
          auto const attachBot = [&](AttachBot const& attachMod) {
            CheckParentLink(botPrefab, attachMod, error);
            AttachComposedBot(
                botPrefab, attachMod, ComposeFile(attachMod.path, error), _loader, error);
          };
          if constexpr (std::is_same_v<Mod, AttachBot>) {
            attachBot(m);
          } else if constexpr (std::is_same_v<Mod, ReplaceLinkWithBot>) {
            attachBot(ReplaceLinkWithAttachBot(botPrefab, m, _loader, error));
          } else if constexpr (
              std::is_same_v<Mod, RemoveLink> || std::is_same_v<Mod, RenameLinks>) {
            // Applied here rather than through ApplyMod, so what they drop becomes issues.
            DynamicArray<std::string> dropped;
            std::string const problem = ApplyStructuralMod(botPrefab, m, _loader, dropped, error);
            for (auto const& message : dropped) {
              AddIssue({
                  .severity = BotComposeSeverity::Warning,
                  .file = IssueFile(),
                  .message = DynamicString(_files.back().step + ": " + message),
              });
            }
            if (!problem.empty()) {
              MOCHI_ERROR_SET(error, "Cannot apply the modification");
              RecordError(error, problem);
            }
          } else if constexpr (!std::is_same_v<Mod, Override>) {
            ApplyMod(botPrefab, m, _loader, _validate, error);
          }
        },
        mod);
    // Validate after each mod
    if (_validate) {
      Validate(botPrefab, nullptr, error);
    }
    // Rebuild after each mod to keep _dofIndices in sync for subsequent mods
    RebuildBotData(botPrefab, error);
    MOCHI_ERROR_RETURN(error, {});
    if (sources) {
      sources->Follow(botPrefab, &mod, iMod);
    }
  }
  // Apply the recipe's own contact-filter overrides on top of the composed bot. These are matched
  // by party name (link names, or the skin party == the composed bot name), so RebuildBotData's
  // name-keyed prune keeps the ones whose parties exist and drops (with a warning) any dangling
  // references.
  if (!buildParams.contactOverrides.empty()) {
    _files.back().step = "contactOverrides";
    auto& composed = botPrefab.contactOverrides;
    for (auto const& over : buildParams.contactOverrides) {
      for (std::string_view const party :
           {std::string_view(over.linkA), std::string_view(over.linkB)}) {
        bool const isNestedSoft = std::ranges::any_of(
            botPrefab.nestedSoftActors,
            [&](auto const& soft) { return std::string_view(soft.name) == party; });
        if (FindLinkIndexByName(botPrefab, party) == kIndexNone &&
            party != GetBotSkinName(botPrefab) && !isNestedSoft) {
          AddIssue({
              .severity = BotComposeSeverity::Warning,
              .file = IssueFile(),
              .message = DynamicString(Format(
                  "contactOverrides: dropped %s|%s: no link named '%.*s'",
                  over.linkA.c_str(),
                  over.linkB.c_str(),
                  static_cast<int>(party.size()),
                  party.data())),
          });
          break;
        }
      }
      // AttachBot may already have contributed a prefixed child override for this same pair. Drop
      // it so the recipe's entry is the only one: readers that stop at the first match would
      // otherwise report the child's value, while spawning applies every entry in order and ends up
      // with the recipe's -- the editor matrix and the spawned bot would disagree.
      std::string_view const a(over.linkA);
      std::string_view const b(over.linkB);
      composed.erase(
          std::remove_if(
              composed.begin(),
              composed.end(),
              [&](BotContactOverride const& existing) {
                std::string_view const ea(existing.linkA);
                std::string_view const eb(existing.linkB);
                return (ea == a && eb == b) || (ea == b && eb == a);
              }),
          composed.end());
      composed.push_back(over);
    }
    RebuildBotData(botPrefab, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  for (auto const& over : buildParams.linkOverrides) {
    int const link = FindLinkIndexByName(botPrefab, over.link);
    if (link != kIndexNone) {
      botPrefab.links[link].isColliding =
          over.isColliding.value_or(botPrefab.links[link].isColliding);
      botPrefab.links[link].isRendered = over.isRendered.value_or(botPrefab.links[link].isRendered);
      continue;
    }
    auto const soft = std::ranges::find(
        botPrefab.nestedSoftActors, over.link, &prefab::NestedSoftActorPrefab::name);
    MOCHI_ERROR_IF(
        soft == botPrefab.nestedSoftActors.end(),
        error,
        "A link override names a link or nested soft actor the bot does not have.");
    MOCHI_ERROR_IF(
        over.isRendered.has_value(), error, "A nested soft actor's link override sets isRendered.");
    MOCHI_ERROR_RETURN(error, {});
    soft->isColliding = over.isColliding.value_or(soft->isColliding);
  }
  for (int i = outerReplacements; i < isize(_replacements) && error.IsOK(); ++i) {
    if (!_replacements[i].used) {
      _files.back().step = Format("Override [%d] \"%s\"", numMods - 1, block->name.c_str());
      FailReplacement(
          _replacements[i].entry, _replacements[i].replace, "nothing in this bot uses it", error);
    }
  }
  MOCHI_ERROR_RETURN(error, {});
  if (_results && _results->keepInheritedBot && isize(_files) == 1) {
    _results->inheritedBot = botPrefab;
  }
  if (block) {
    ApplyOverride(botPrefab, buildParams, numMods - 1, *block, error);
    if (_validate) {
      Validate(botPrefab, nullptr, error);
    }
    MOCHI_ERROR_RETURN(error, {});
  }
  if (sources) {
    int const fallbackMod = block ? numMods - 1 : -1;
    auto const lookupMod = [&](std::map<std::string, int> const& table, DynamicString const& name) {
      auto const it = table.find(std::string(name));
      return it != table.end() ? it->second : fallbackMod;
    };
    _results->linkSources.clear();
    for (int i = 0; i < isize(botPrefab.links); ++i) {
      _results->linkSources.push_back(
          {.link = botPrefab.links[i].name,
           .modification = lookupMod(sources->links, botPrefab.links[i].name),
           .jointModification = lookupMod(sources->joints, botPrefab.joints[i].name)});
    }
    _results->skinModification = sources->skin.value_or(-1);
  }
  return botPrefab;
}

void BotComposer::ApplyOverride(
    BotPrefab& botPrefab,
    ModBotPrefab const& buildParams,
    int index,
    Override const& block,
    Error& error) {
  bool const isTop = isize(_files) == 1;
  _files.back().step = Format("Override [%d] \"%s\"", index, block.name.c_str());
  ComposeBotResults results{.reportOverrides = _results && _results->reportOverrides};
  if (block.enabled) {
    superdex::robotics::details::ApplyComposedBotOverrides(
        botPrefab,
        block.entries,
        _files.back().key.empty() ? std::string_view() : std::string_view(_files.back().name),
        &results,
        error,
        buildParams.contactOverrides);
  } else {
    results.overrideEntries.resize(
        block.entries.size(), BotOverrideEntryResult{.status = BotOverrideStatus::Disabled});
  }
  std::string detail;
  for (auto& issue : results.issues) {
    if (issue.severity == BotComposeSeverity::Error && !error.IsOK()) {
      BotComposeIssue inFile = issue;
      inFile.file.clear();
      detail = FormatBotComposeIssue(inFile);
      if (_results == nullptr) {
        continue; // Logged with the error.
      }
    }
    AddIssue(std::move(issue));
  }
  if (isTop && _results) {
    _results->overrideEntries = std::move(results.overrideEntries);
    for (int const entry : _files.back().failedReplacements) {
      _results->overrideEntries[entry].status = BotOverrideStatus::Failed;
    }
  }
  RecordError(error, detail);
}

void BotComposer::AddReplacements(Override const& block, int index, Error& error) {
  _files.back().step = Format("Override [%d] \"%s\"", index, block.name.c_str());
  int const scope = _scopes++;
  std::map<std::string, int> sameScopeWinner;
  std::set<std::string> conflictedKeys;
  for (int i = 0; i < isize(block.entries) && error.IsOK(); ++i) {
    BotOverrideEntry const& entry = block.entries[i];
    std::string problem = superdex::robotics::details::CheckOverrideEntry(entry);
    if (!problem.empty()) {
      MOCHI_ERROR_SET(error, "Invalid bot modifications");
      RecordError(error, Format("entry %d: %s", i, problem.c_str()));
    } else if (block.enabled && entry.enabled && !entry.replace.empty()) {
      std::string const replace(entry.replace);
      std::string const with(entry.with);
      if (IsBotDescendantOf(_loader, with, replace, problem) &&
          IsBuiltFrom(with, _files.back().key)) {
        problem = "a bot cannot be replaced with this file or a bot built from it";
      }
      if (!problem.empty()) {
        FailReplacement(i, replace, problem, error);
      } else {
        std::string const replaceKey = CanonicalBotFileKey(replace);
        if (conflictedKeys.contains(replaceKey)) {
          FailReplacement(
              i,
              replace,
              "conflicts with another replacement of the same bot in this block",
              error);
        } else if (auto const existing = sameScopeWinner.find(replaceKey);
                   existing != sameScopeWinner.end()) {
          int const firstIdx = existing->second;
          int const firstEntry = _replacements[firstIdx].entry;
          std::string const firstReplace = _replacements[firstIdx].replace;
          _replacements.erase(_replacements.begin() + firstIdx);
          sameScopeWinner.erase(existing);
          for (auto& [k, idx] : sameScopeWinner) {
            if (idx > firstIdx) {
              --idx;
            }
          }
          conflictedKeys.insert(replaceKey);
          FailReplacement(
              firstEntry,
              firstReplace,
              "conflicts with another replacement of the same bot in this block",
              error);
          if (error.IsOK()) {
            FailReplacement(
                i,
                replace,
                "conflicts with another replacement of the same bot in this block",
                error);
          }
        } else {
          sameScopeWinner.emplace(replaceKey, isize(_replacements));
          _replacements.push_back(
              {.replaceKey = replaceKey,
               .replace = replace,
               .withKey = CanonicalBotFileKey(with),
               .with = with,
               .file = _files.back().name,
               .scope = scope,
               .entry = i});
        }
      }
    }
  }
  _files.back().step.clear();
}

bool BotComposer::IsBuiltFrom(std::string const& path, std::string const& key) const {
  std::set<std::string> seen;
  DynamicArray<std::string> pending{path};
  while (!key.empty() && !pending.empty()) {
    std::string const file = std::move(pending.back());
    pending.pop_back();
    if (CanonicalBotFileKey(file) == key) {
      return true;
    } else if (!seen.insert(CanonicalBotFileKey(file)).second) {
      continue;
    }
    Error error;
    std::string detail;
    BotFileContent const content = _loader.LoadBotFile(file, error, &detail);
    if (auto const* recipe = std::get_if<ModBotPrefab>(&content); error.IsOK() && recipe) {
      Append(pending, GetReferencedBotFiles(*recipe));
    }
  }
  return false;
}

void BotComposer::FailReplacement(
    int entry,
    std::string const& replace,
    std::string message,
    Error& error) {
  BotComposeIssue issue{
      .file = IssueFile(),
      .entry = entry,
      .path = DynamicString(replace),
      .message = DynamicString(message)};
  if (_results && _results->reportOverrides) {
    _files.back().failedReplacements.push_back(entry);
  } else {
    MOCHI_ERROR_SET(error, "Bot overrides failed");
    BotComposeIssue inFile = issue;
    inFile.file.clear();
    RecordError(error, FormatBotComposeIssue(inFile));
  }
  if (_results) {
    AddIssue(std::move(issue));
  }
}

DynamicString BotComposer::IssueFile() const {
  return _files.back().key.empty() ? DynamicString() : DynamicString(_files.back().name);
}

void BotComposer::AddIssue(BotComposeIssue issue) {
  if (isize(_files) > 1) {
    issue.chainLinks = ChainLinks();
  }
  if (_results) {
    _results->issues.push_back(std::move(issue));
  } else {
    MOCHI_LOG_WARNING("%s", FormatBotComposeIssue(issue).c_str());
  }
}

DynamicArray<BotChainLink> BotComposer::ChainLinks() const {
  DynamicArray<BotChainLink> links;
  for (int i = 0; i < isize(_files); ++i) {
    links.push_back(
        {.file = DynamicString(_files[i].name),
         .step = DynamicString(i == 0 ? "" : _files[i - 1].step)});
  }
  return links;
}

std::string BotComposer::FormatChain() const {
  return FormatBotChain(ChainLinks());
}

void BotComposer::RecordError(Error const& error, std::string const& detail) {
  if (error.IsOK() || !_errorMessage.empty()) {
    return;
  }
  File const& file = _files.back();
  _errorMessage = file.name + ": ";
  if (!file.step.empty()) {
    _errorMessage += file.step + ": ";
  }
  _errorMessage += detail.empty() ? error.GetDescription() : detail;
  _logError = isize(_files) > 1 || !file.step.empty() || !detail.empty();
  if (isize(_files) > 1) {
    _errorMessage += "\n  chain: " + FormatChain();
  }
}

void ResetComposeBotOutputs(ComposeBotResults* results) {
  if (results == nullptr) {
    return;
  }
  results->errorMessage.clear();
  results->issues.clear();
  results->overrideEntries.clear();
  results->inheritedBot.reset();
  results->replacements.clear();
  results->linkSources.clear();
  results->skinModification = -1;
}

} // namespace

BotPrefab superdex::robotics::ComposeBot(
    std::string_view path,
    IBotLoader const& loader,
    bool validate,
    ComposeBotResults* results,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  ResetComposeBotOutputs(results);
  BotComposer composer(loader, validate, results);
  BotPrefab botPrefab = composer.ComposeFile(path, error);
  composer.Report();
  return botPrefab;
}

BotPrefab superdex::robotics::ComposeBot(
    ModBotPrefab const& modBotPrefab,
    std::string_view path,
    IBotLoader const& loader,
    bool validate,
    ComposeBotResults* results,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  ResetComposeBotOutputs(results);
  BotComposer composer(loader, validate, results);
  BotPrefab botPrefab = composer.ComposeRecipe(modBotPrefab, path, error);
  composer.Report();
  return botPrefab;
}

BotPrefab superdex::robotics::BuildBot(
    ModBotPrefab const& buildParams,
    IBotLoader const& loader,
    bool validate,
    Error& error) {
  return ComposeBot(buildParams, {}, loader, validate, nullptr, error);
}

// clang-format off
#define REPORT_BOT_ISSUE(results, ...)                                        \
  do {                                                                        \
    auto _msg = Format(__VA_ARGS__);                                          \
    if (!(results) || !(results)->suppressWarnings) {                         \
      MOCHI_LOG_WARNING("Validate: %s", _msg.c_str());                        \
    }                                                                         \
    if (results) {                                                            \
      (results)->botIssues.push_back(DynamicString(std::move(_msg)));         \
    }                                                                         \
  } while (0)

#define REPORT_LINK_ISSUE(results, idx, ...)                                  \
  do {                                                                        \
    auto _msg = Format(__VA_ARGS__);                                          \
    if (!(results) || !(results)->suppressWarnings) {                         \
      MOCHI_LOG_WARNING("Validate: %s", _msg.c_str());                        \
    }                                                                         \
    if (results) {                                                            \
      (results)->linkIssues[idx].push_back(DynamicString(std::move(_msg)));   \
    }                                                                         \
  } while (0)

#define REPORT_JOINT_ISSUE(results, idx, ...)                                 \
  do {                                                                        \
    auto _msg = Format(__VA_ARGS__);                                          \
    if (!(results) || !(results)->suppressWarnings) {                         \
      MOCHI_LOG_WARNING("Validate: %s", _msg.c_str());                        \
    }                                                                         \
    if (results) {                                                            \
      (results)->jointIssues[idx].push_back(DynamicString(std::move(_msg)));  \
    }                                                                         \
  } while (0)
// clang-format on

/* Whether a bot supports @p soft: named, with a uniform positive scale, identity rotation and
 * translation, and neither node displacements nor a flow file. */
static bool IsSupportedNestedSoftActor(prefab::NestedSoftActorPrefab const& soft) {
  Real3 const& scale = soft.scale;
  return !soft.name.empty() && IsFinite(scale[0]) && scale[0] > 0_r && scale[0] == scale[1] &&
      scale[1] == scale[2] &&
      NearEqual(TransformRT{soft.rotation, soft.translation}, TransformRT::Identity()) &&
      (!soft.nodeDisplacements || soft.nodeDisplacements->empty()) && soft.flowFile.empty();
}

void superdex::robotics::Validate(
    BotPrefab const& botPrefab,
    ValidateResults* results,
    Error& error) {
  MOCHI_ERROR_RETURN(error);

  int const numLinks = isize(botPrefab.links);
  int const numJoints = isize(botPrefab.joints);

  if (results) {
    results->botIssues.clear();
    results->linkIssues.clear();
    results->linkIssues.resize(numLinks);
    results->jointIssues.clear();
    results->jointIssues.resize(numJoints);
  }

  // Structural validation
  bool const knownFilter = !botPrefab.selfContactFilter ||
      *botPrefab.selfContactFilter == SelfContactFilter::Mochi ||
      *botPrefab.selfContactFilter == SelfContactFilter::Mujoco;
  if (!knownFilter) {
    REPORT_BOT_ISSUE(results, "selfContactFilter must be Mochi or Mujoco");
  }
  MOCHI_ERROR_IF(!knownFilter, error, "Invalid BotPrefab; see log warnings for details");
  if (botPrefab.name.empty()) {
    REPORT_BOT_ISSUE(results, "bot has no name");
  }
  MOCHI_ERROR_IF(botPrefab.name.empty(), error, "Invalid BotPrefab; see log warnings for details");
  if (numLinks == 0) {
    REPORT_BOT_ISSUE(results, "bot has no links");
  }
  MOCHI_ERROR_IF(numLinks == 0, error, "Invalid BotPrefab; see log warnings for details");
  if (numJoints != numLinks) {
    REPORT_BOT_ISSUE(
        results, "expected %d joints for %d links, got %d", numLinks, numLinks, numJoints);
  }
  MOCHI_ERROR_IF(numJoints != numLinks, error, "Invalid BotPrefab; see log warnings for details");
  MOCHI_ERROR_RETURN(error);

  // Experimental uniform scale
  bool const validScale = IsFinite(botPrefab.scale) && botPrefab.scale > 0_r;
  if (!validScale) {
    REPORT_BOT_ISSUE(results, "scale must be positive and finite, got %g", botPrefab.scale);
  }
  bool const unsupportedScale = botPrefab.scale != 1_r &&
      (!botPrefab.linearTransmissions.empty() || !botPrefab.spatialTendons.empty() ||
       !botPrefab.nestedSoftActors.empty());
  if (unsupportedScale) {
    REPORT_BOT_ISSUE(
        results,
        "scale is not supported for bots with transmissions, tendons or nested soft actors");
  }
  bool const unsupportedSoft =
      !std::ranges::all_of(botPrefab.nestedSoftActors, IsSupportedNestedSoftActor);
  if (unsupportedSoft) {
    REPORT_BOT_ISSUE(
        results,
        "nested soft actors must be named, with a uniform scale, identity rotation and translation "
        "and neither nodeDisplacements nor flowFile");
  }
  MOCHI_ERROR_IF(
      !validScale || unsupportedScale || unsupportedSoft,
      error,
      "Invalid BotPrefab; see log warnings for details");
  MOCHI_ERROR_RETURN(error);

  // Name uniqueness
  std::unordered_set<std::string_view> names;
  for (int i = 0; i < numLinks; ++i) {
    if (botPrefab.links[i].name.empty()) {
      REPORT_LINK_ISSUE(results, i, "link [%d] has an empty name", i);
    }
    MOCHI_ERROR_IF(
        botPrefab.links[i].name.empty(), error, "Invalid BotPrefab; see log warnings for details");
    if (botPrefab.joints[i].name.empty()) {
      REPORT_JOINT_ISSUE(results, i, "joint [%d] has an empty name", i);
    }
    MOCHI_ERROR_IF(
        botPrefab.joints[i].name.empty(), error, "Invalid BotPrefab; see log warnings for details");
    if (!names.insert(std::string_view(botPrefab.links[i].name)).second) {
      REPORT_LINK_ISSUE(
          results, i, "duplicate name '%s' (link [%d])", botPrefab.links[i].name.c_str(), i);
      MOCHI_ERROR_SET(error, "Invalid BotPrefab; see log warnings for details");
    }
    if (!names.insert(std::string_view(botPrefab.joints[i].name)).second) {
      REPORT_JOINT_ISSUE(
          results, i, "duplicate name '%s' (joint [%d])", botPrefab.joints[i].name.c_str(), i);
      MOCHI_ERROR_SET(error, "Invalid BotPrefab; see log warnings for details");
    }
  }
  // Nested soft actors share the link namespace (e.g. in contact overrides)
  for (auto const& soft : botPrefab.nestedSoftActors) {
    if (!names.insert(std::string_view(soft.name)).second) {
      REPORT_BOT_ISSUE(results, "duplicate name '%s' (nested soft actor)", soft.name.c_str());
      MOCHI_ERROR_SET(error, "Invalid BotPrefab; see log warnings for details");
    }
  }
  MOCHI_ERROR_RETURN(error);

  for (int i = 0; i < numLinks; ++i) {
    BotLinkPrefab const& link = botPrefab.links[i];
    std::unordered_set<std::string_view> sensorNames;
    for (BotSensorPrefab const& sensor : link.sensors) {
      if (sensor.name.empty()) {
        continue;
      }
      if (!sensorNames.insert(std::string_view(sensor.name)).second) {
        REPORT_LINK_ISSUE(
            results,
            i,
            "link '%s' has duplicate sensor name '%s'",
            link.name.c_str(),
            sensor.name.c_str());
        MOCHI_ERROR_SET(error, "Invalid BotPrefab: duplicate sensor name within a link");
        return;
      }
    }
  }

  // The skin is referenced in contact overrides by the bot's (top-level actor's) name, so no link
  // may share that name -- otherwise a skin<->link override reference would be ambiguous.
  if (botPrefab.skin.has_value()) {
    std::string_view const skinName = GetBotSkinName(botPrefab);
    for (int i = 0; i < numLinks; ++i) {
      if (std::string_view(botPrefab.links[i].name) == skinName) {
        REPORT_LINK_ISSUE(
            results,
            i,
            "link [%d] name '%s' collides with the bot name (used to reference the skin)",
            i,
            botPrefab.links[i].name.c_str());
        MOCHI_ERROR_SET(error, "Invalid BotPrefab; see log warnings for details");
      }
    }
  }
  MOCHI_ERROR_RETURN(error);

  // Parent index & topology validation
  if (botPrefab.links[0].parentLink != kIndexNone) {
    REPORT_LINK_ISSUE(
        results,
        0,
        "root link has parentLink %d, expected kIndexNone",
        botPrefab.links[0].parentLink);
  }
  MOCHI_ERROR_IF(
      botPrefab.links[0].parentLink != kIndexNone,
      error,
      "Invalid BotPrefab; see log warnings for details");
  for (int i = 1; i < numLinks; ++i) {
    int const parent = botPrefab.links[i].parentLink;
    if (parent < 0 || parent >= numLinks) {
      REPORT_LINK_ISSUE(results, i, "link [%d] has out-of-range parentLink %d", i, parent);
    }
    MOCHI_ERROR_IF(
        parent < 0 || parent >= numLinks, error, "Invalid BotPrefab; see log warnings for details");
    if (parent == i) {
      REPORT_LINK_ISSUE(results, i, "link [%d] is its own parent", i);
    }
    MOCHI_ERROR_IF(parent == i, error, "Invalid BotPrefab; see log warnings for details");
  }
  MOCHI_ERROR_RETURN(error);

  // Cycle detection: walk parent chain; if steps exceed numLinks, a cycle exists
  for (int i = 1; i < numLinks; ++i) {
    int current = botPrefab.links[i].parentLink;
    for (int step = 0; step < numLinks; ++step) {
      if (current == kIndexNone) {
        break;
      }
      current = botPrefab.links[current].parentLink;
    }
    if (current != kIndexNone) {
      REPORT_LINK_ISSUE(results, i, "circular parent chain detected starting at link [%d]", i);
    }
    MOCHI_ERROR_IF(current != kIndexNone, error, "Invalid BotPrefab; see log warnings for details");
  }
  MOCHI_ERROR_RETURN(error);

  // Joint parameter validation
  for (int i = 0; i < numJoints; ++i) {
    auto const& joint = botPrefab.joints[i];
    // Root joint (joint[0], connecting the root link to the world) may only be
    // Free or Hard. All non-root joints must not be Free.
    if (i == 0) {
      if (joint.type != ArticulatedJointType::Free && joint.type != ArticulatedJointType::Hard) {
        REPORT_JOINT_ISSUE(
            results, i, "root joint [%d] '%s' must be Free or Hard", i, joint.name.c_str());
        MOCHI_ERROR_SET(error, "Invalid BotPrefab; see log warnings for details");
      }
    } else if (joint.type == ArticulatedJointType::Free) {
      REPORT_JOINT_ISSUE(
          results, i, "non-root joint [%d] '%s' must not be Free", i, joint.name.c_str());
      MOCHI_ERROR_SET(error, "Invalid BotPrefab; see log warnings for details");
    }
    if (joint.type == ArticulatedJointType::Revolute ||
        joint.type == ArticulatedJointType::Prismatic) {
      if (!IsFinite(joint.axis)) {
        REPORT_JOINT_ISSUE(
            results, i, "joint [%d] '%s' has non-finite axis", i, joint.name.c_str());
      }
      MOCHI_ERROR_IF(
          !IsFinite(joint.axis), error, "Invalid BotPrefab; see log warnings for details");
      real const axisMagSqr = NormSqr(joint.axis);
      if (axisMagSqr == 0_r) {
        REPORT_JOINT_ISSUE(results, i, "joint [%d] '%s' has zero axis", i, joint.name.c_str());
      }
      MOCHI_ERROR_IF(axisMagSqr == 0_r, error, "Invalid BotPrefab; see log warnings for details");
      if (joint.minLimit.has_value() && joint.maxLimit.has_value()) {
        real const minProj = Dot(*joint.minLimit, joint.axis);
        real const maxProj = Dot(*joint.maxLimit, joint.axis);
        bool const unlimited = minProj == -std::numeric_limits<real>::infinity() &&
            maxProj == std::numeric_limits<real>::infinity();
        if (!unlimited) {
          if (!IsFinite(*joint.minLimit)) {
            REPORT_JOINT_ISSUE(
                results, i, "joint [%d] '%s' has non-finite minLimit", i, joint.name.c_str());
          }
          MOCHI_ERROR_IF(
              !IsFinite(*joint.minLimit), error, "Invalid BotPrefab; see log warnings for details");
          if (!IsFinite(*joint.maxLimit)) {
            REPORT_JOINT_ISSUE(
                results, i, "joint [%d] '%s' has non-finite maxLimit", i, joint.name.c_str());
          }
          MOCHI_ERROR_IF(
              !IsFinite(*joint.maxLimit), error, "Invalid BotPrefab; see log warnings for details");
          if (minProj == 0_r && maxProj == 0_r) {
            REPORT_JOINT_ISSUE(
                results, i, "joint [%d] '%s' has zero limits along axis", i, joint.name.c_str());
          }
          MOCHI_ERROR_IF(
              minProj == 0_r && maxProj == 0_r,
              error,
              "Invalid BotPrefab; see log warnings for details");
          if (minProj > maxProj) {
            REPORT_JOINT_ISSUE(
                results,
                i,
                "joint [%d] '%s' has minLimit > maxLimit along axis",
                i,
                joint.name.c_str());
          }
          MOCHI_ERROR_IF(
              minProj > maxProj, error, "Invalid BotPrefab; see log warnings for details");
        }
      }
    }
    if (joint.friction.viscous < 0_r) {
      REPORT_JOINT_ISSUE(
          results,
          i,
          "joint [%d] '%s' has negative damping coefficient %g",
          i,
          joint.name.c_str(),
          static_cast<double>(joint.friction.viscous));
    }
    MOCHI_ERROR_IF(
        joint.friction.viscous < 0_r, error, "Invalid BotPrefab; see log warnings for details");
    if (joint.inertia.has_value() && joint.inertia.value() < 0_r) {
      REPORT_JOINT_ISSUE(
          results,
          i,
          "joint [%d] '%s' has negative inertia coefficient %g",
          i,
          joint.name.c_str(),
          static_cast<double>(joint.inertia.value()));
    }
    MOCHI_ERROR_IF(
        joint.inertia.has_value() && joint.inertia.value() < 0_r,
        error,
        "Invalid BotPrefab; see log warnings for details");
    if (joint.friction.coulomb < 0_r) {
      REPORT_JOINT_ISSUE(
          results,
          i,
          "joint [%d] '%s' has negative coulomb friction coefficient %g",
          i,
          joint.name.c_str(),
          static_cast<double>(joint.friction.coulomb));
    }
    MOCHI_ERROR_IF(
        joint.friction.coulomb < 0_r, error, "Invalid BotPrefab; see log warnings for details");
    if (joint.limitStiffness < 0_r) {
      REPORT_JOINT_ISSUE(
          results,
          i,
          "joint [%d] '%s' has negative limit stiffness coefficient %g",
          i,
          joint.name.c_str(),
          static_cast<double>(joint.limitStiffness));
    }
    MOCHI_ERROR_IF(
        joint.limitStiffness < 0_r, error, "Invalid BotPrefab; see log warnings for details");
    if (joint.limitDamping < 0_r) {
      REPORT_JOINT_ISSUE(
          results,
          i,
          "joint [%d] '%s' has negative limit damping coefficient %g",
          i,
          joint.name.c_str(),
          static_cast<double>(joint.limitDamping));
    }
    MOCHI_ERROR_IF(
        joint.limitDamping < 0_r, error, "Invalid BotPrefab; see log warnings for details");
  }
  MOCHI_ERROR_RETURN(error);

  // Link parameter validation
  for (int i = 0; i < numLinks; ++i) {
    auto const& link = botPrefab.links[i];
    if (!link.shapeFile.empty()) {
      bool const hasDensity = link.density.has_value();
      bool const hasMass = link.mass.has_value();
      bool const hasCOM = link.centerOfMass.has_value();
      bool const hasMOI = link.momentOfInertia.has_value();
      // Valid combinations:
      //   (a) all null
      //   (b) density only
      //   (c) mass only
      //   (d) mass+COM+MOI
      //   (e) density+COM+MOI
      bool const allNull = !hasDensity && !hasMass && !hasCOM && !hasMOI;
      bool const densityOnly = hasDensity && !hasMass && !hasCOM && !hasMOI;
      bool const massOnly = !hasDensity && hasMass && !hasCOM && !hasMOI;
      bool const explicitMass = !hasDensity && hasMass && hasCOM && hasMOI;
      bool const explicitDensity = hasDensity && !hasMass && hasCOM && hasMOI;
      if (!allNull && !densityOnly && !massOnly && !explicitMass && !explicitDensity) {
        REPORT_LINK_ISSUE(
            results,
            i,
            "link [%d] '%s' has invalid mass property combination",
            i,
            link.name.c_str());
      }
      MOCHI_ERROR_IF(
          !allNull && !densityOnly && !massOnly && !explicitMass && !explicitDensity,
          error,
          "Invalid BotPrefab; see log warnings for details");
      if (hasDensity) {
        if (!IsFinite(link.density.value())) {
          REPORT_LINK_ISSUE(
              results, i, "link [%d] '%s' has non-finite density", i, link.name.c_str());
        }
        MOCHI_ERROR_IF(
            !IsFinite(link.density.value()),
            error,
            "Invalid BotPrefab; see log warnings for details");
        if (link.density.value() <= 0_r) {
          REPORT_LINK_ISSUE(
              results,
              i,
              "link [%d] '%s' has non-positive density %g",
              i,
              link.name.c_str(),
              static_cast<double>(link.density.value()));
        }
        MOCHI_ERROR_IF(
            link.density.value() <= 0_r, error, "Invalid BotPrefab; see log warnings for details");
      }
      if (hasMass) {
        if (!IsFinite(link.mass.value())) {
          REPORT_LINK_ISSUE(results, i, "link [%d] '%s' has non-finite mass", i, link.name.c_str());
        }
        MOCHI_ERROR_IF(
            !IsFinite(link.mass.value()), error, "Invalid BotPrefab; see log warnings for details");
        if (link.mass.value() <= 0_r) {
          REPORT_LINK_ISSUE(
              results,
              i,
              "link [%d] '%s' has non-positive mass %g",
              i,
              link.name.c_str(),
              static_cast<double>(link.mass.value()));
        }
        MOCHI_ERROR_IF(
            link.mass.value() <= 0_r, error, "Invalid BotPrefab; see log warnings for details");
      }
    } else if (link.mass && link.centerOfMass && link.momentOfInertia) {
      // Mirrors mochi's ValidateLink: a shapeless link has no volume, so only a full explicit
      // inertia applies to it (other mass properties are ignored). Its mass may be zero (a massless
      // frame) but not negative, and the inertia must be finite.
      bool const invalid = !IsFinite(link.mass.value()) || link.mass.value() < 0_r ||
          !IsFinite(link.centerOfMass.value()) || !IsFinite(link.momentOfInertia.value());
      if (invalid) {
        REPORT_LINK_ISSUE(
            results,
            i,
            "link [%d] '%s' has a negative mass or a non-finite inertia",
            i,
            link.name.c_str());
      }
      MOCHI_ERROR_IF(invalid, error, "Invalid BotPrefab; see log warnings for details");
    }
  }

  // Cycle joint validation. Mirrors mochi's ValidateCycleJoint.
  for (int i = 0; i < isize(botPrefab.cycles); ++i) {
    auto const& cycle = botPrefab.cycles[i];
    if (cycle.childLink < 0 || cycle.childLink >= numLinks) {
      REPORT_BOT_ISSUE(results, "cycle [%d] has out-of-range childLink %d", i, cycle.childLink);
    }
    MOCHI_ERROR_IF(
        cycle.childLink < 0 || cycle.childLink >= numLinks,
        error,
        "Invalid BotPrefab; see log warnings for details");
    if (cycle.parentLink < 0 || cycle.parentLink >= numLinks) {
      REPORT_BOT_ISSUE(results, "cycle [%d] has out-of-range parentLink %d", i, cycle.parentLink);
    }
    MOCHI_ERROR_IF(
        cycle.parentLink < 0 || cycle.parentLink >= numLinks,
        error,
        "Invalid BotPrefab; see log warnings for details");
    if (cycle.parentLink == cycle.childLink) {
      REPORT_BOT_ISSUE(
          results,
          "cycle [%d] parentLink and childLink must differ (both %d)",
          i,
          cycle.parentLink);
    }
    MOCHI_ERROR_IF(
        cycle.parentLink == cycle.childLink,
        error,
        "Invalid BotPrefab; see log warnings for details");
    if (!IsFinite(cycle.jointFromChildLink) ||
        !NearEqual(1_r, Norm(cycle.jointFromChildLink.GetRotation()), kUnitVectorTolerance)) {
      REPORT_BOT_ISSUE(results, "cycle [%d] has invalid jointFromChildLink transform", i);
    }
    MOCHI_ERROR_IF(
        !IsFinite(cycle.jointFromChildLink) ||
            !NearEqual(1_r, Norm(cycle.jointFromChildLink.GetRotation()), kUnitVectorTolerance),
        error,
        "Invalid BotPrefab; see log warnings for details");
    if (!IsFinite(cycle.stiffness) || cycle.stiffness < 0_r) {
      REPORT_BOT_ISSUE(
          results,
          "cycle [%d] has non-finite or negative stiffness %g",
          i,
          static_cast<double>(cycle.stiffness));
    }
    MOCHI_ERROR_IF(
        !IsFinite(cycle.stiffness) || cycle.stiffness < 0_r,
        error,
        "Invalid BotPrefab; see log warnings for details");
  }
  MOCHI_ERROR_RETURN(error);

  // defaultPose size check. defaultPose holds one entry per DOF; each joint
  // contributes a fixed number of DOFs based on its type.
  int const expectedNumDofs = ComputeExpectedNumDofs(botPrefab);
  if (!botPrefab.defaultPose.empty() && isize(botPrefab.defaultPose) > expectedNumDofs) {
    REPORT_BOT_ISSUE(
        results,
        "defaultPose size (%d) exceeds expected number of DOFs (%d)",
        isize(botPrefab.defaultPose),
        expectedNumDofs);
  }
  MOCHI_ERROR_IF(
      !botPrefab.defaultPose.empty() && isize(botPrefab.defaultPose) > expectedNumDofs,
      error,
      "Invalid BotPrefab; see log warnings for details");

  MOCHI_ERROR_RETURN(error);
}

void superdex::robotics::RebuildBotData(BotPrefab& botPrefab, Error& error) {
  MOCHI_ERROR_RETURN(error);
  SortBotPrefab(botPrefab, error);
  MOCHI_ERROR_RETURN(error);
  int const numLinks = isize(botPrefab.links);
  int const numJoints = isize(botPrefab.joints);
  // Validate: joints should be numLinks (one joint per link)
  if (numLinks > 0 && numJoints != numLinks) {
    MOCHI_LOG_WARNING(
        "RebuildBotData: expected %d joints for %d links, got %d", numLinks, numLinks, numJoints);
    MOCHI_ERROR_SET(error, "RebuildBotData: invalid number of links and joints");
    MOCHI_ERROR_RETURN(error);
  }
  // Clear children indices for all links
  for (auto& link : botPrefab.links) {
    link._childrenIndices.clear();
  }
  for (int iLink = 0; iLink < numLinks; ++iLink) {
    auto& link = botPrefab.links[iLink];
    link._index = iLink;

    if (iLink == 0) {
      // Root link
      link.parentLink = kIndexNone;
      link._parentFromLink = TransformRT::Identity();
      link._rootFromLink = TransformRT::Identity();
    } else {
      // Non-root link: get transform from joint
      auto const& joint = botPrefab.joints[iLink];
      link._parentFromLink = joint.parentLinkFromJoint;

      // Add this link to parent's children
      int const iParent = link.parentLink;
      if (iParent < 0 || iParent >= numLinks) {
        MOCHI_LOG_WARNING("RebuildBotData: link %d has invalid parent index %d", iLink, iParent);
        MOCHI_ERROR_SET(error, "RebuildBotData: invalid parent index");
        MOCHI_ERROR_RETURN(error);
      }
      botPrefab.links[iParent]._childrenIndices.push_back(iLink);

      // Compute link-to-root: parent's linkToRoot * this linkToParent
      link._rootFromLink = botPrefab.links[iParent]._rootFromLink * link._parentFromLink;
    }
  }

  // Update DOF indices and count. Revolute/Prismatic joints contribute 1 DOF
  // (1 entry in _dofIndices). Spherical joints contribute RigidSize::kDRot = 3
  // DOFs (3 entries pointing at the same joint index). Hard, Cycle, and Free
  // joints contribute no DOFs here (Free is the base/world joint; bot space always
  // excludes its 6 DOFs, which BuildArticulatedPoseFromBotPose zero-fills).
  botPrefab._dofIndices.clear();
  for (int iJoint = 0; iJoint < numJoints; ++iJoint) {
    auto const& joint = botPrefab.joints[iJoint];
    if (joint.type == ArticulatedJointType::Revolute ||
        joint.type == ArticulatedJointType::Prismatic) {
      botPrefab._dofIndices.push_back(iJoint);
    } else if (joint.type == ArticulatedJointType::Spherical) {
      for (int i = 0; i < RigidSize::kDRot; ++i) {
        botPrefab._dofIndices.push_back(iJoint);
      }
    }
  }
  botPrefab._numDofs = isize(botPrefab._dofIndices);
  auto const clampJointCoord = [](BotJointPrefab const& joint, real q) -> real {
    if (joint.type == ArticulatedJointType::Prismatic ||
        joint.type == ArticulatedJointType::Revolute) {
      if (joint.minLimit.has_value() && IsFinite(*joint.minLimit)) {
        real const lo = Dot(*joint.minLimit, joint.axis);
        if (q < lo) {
          q = lo;
        }
      }
      if (joint.maxLimit.has_value() && IsFinite(*joint.maxLimit)) {
        real const hi = Dot(*joint.maxLimit, joint.axis);
        if (q > hi) {
          q = hi;
        }
      }
    }
    return q;
  };
  // Update default joint positions
  botPrefab.defaultPose.resize(botPrefab._numDofs);
  if (botPrefab._preClampDefaultPose.size() != botPrefab.defaultPose.size() ||
      botPrefab._postClampDefaultPose.size() != botPrefab.defaultPose.size()) {
    botPrefab._preClampDefaultPose = botPrefab.defaultPose;
  } else {
    for (size_t k = 0; k < botPrefab.defaultPose.size(); ++k) {
      BotJointPrefab const& joint = botPrefab.joints[botPrefab._dofIndices[k]];
      // Retain the saved pre-clamp pose only while replaying it against the current joint's limits
      // still yields the observed post-clamp value; if limits changed (e.g. minLimit relaxed) or
      // defaultPose was edited directly, refresh from the actual runtime slot.
      if (botPrefab.defaultPose[k] != botPrefab._postClampDefaultPose[k] ||
          clampJointCoord(joint, botPrefab._preClampDefaultPose[k]) != botPrefab.defaultPose[k]) {
        botPrefab._preClampDefaultPose[k] = botPrefab.defaultPose[k];
      }
    }
  }
  int i = 0;
  for (auto& dofIdx : botPrefab._dofIndices) {
    botPrefab.defaultPose[i] = clampJointCoord(botPrefab.joints[dofIdx], botPrefab.defaultPose[i]);
    ++i;
  }
  botPrefab._postClampDefaultPose = botPrefab.defaultPose;
  // Drop contact overrides that reference links no longer present in the prefab.
  // Link names are stable across SortBotPrefab, so a missing name indicates the
  // referenced link was removed (e.g. via RemoveLinkAndDescendants/ReplaceLink).
  std::unordered_set<std::string_view> linkNames;
  linkNames.reserve(numLinks);
  for (auto const& link : botPrefab.links) {
    linkNames.insert(std::string_view(link.name));
  }
  for (auto const& soft : botPrefab.nestedSoftActors) {
    linkNames.insert(std::string_view(soft.name));
  }
  // The skin is a valid contact-override party, referenced by the bot's (top-level actor's) name,
  // so keep skin overrides when a skin is present and prune them when it is absent (mirrors
  // link-name pruning).
  if (botPrefab.skin.has_value()) {
    linkNames.insert(GetBotSkinName(botPrefab));
  }
  auto& overrides = botPrefab.contactOverrides;
  overrides.erase(
      std::remove_if(
          overrides.begin(),
          overrides.end(),
          [&](BotContactOverride const& f) {
            return linkNames.count(std::string_view(f.linkA)) == 0 ||
                linkNames.count(std::string_view(f.linkB)) == 0;
          }),
      overrides.end());
  // NOTE: Cycle joints are intentionally NOT pruned here. Their link references
  // are remapped in SortBotPrefab, but invalid cycles (out-of-range or
  // parent == child) are left in place so the user's edits are not silently
  // discarded (e.g. transiently selecting the same link in the editor). Invalid
  // cycles are surfaced by Validate and rejected by actor creation instead.
}

void superdex::robotics::SortBotPrefab(BotPrefab& botPrefab, Error& error) {
  MOCHI_ERROR_RETURN(error);
  int const numLinks = isize(botPrefab.links);
  if (numLinks <= 1) {
    return;
  }
  MOCHI_ERROR_IF(
      botPrefab.links[0].parentLink != kIndexNone,
      error,
      "SortBotPrefab: links[0] is not root (parentLink != kIndexNone)");
  MOCHI_ERROR_IF(
      isize(botPrefab.joints) != numLinks,
      error,
      "SortBotPrefab: expected same number of joints and links");
  MOCHI_ERROR_RETURN(error);
  // Validate parent indices
  for (int i = 1; i < numLinks; ++i) {
    MOCHI_ERROR_IF(
        botPrefab.links[i].parentLink < 0 || botPrefab.links[i].parentLink >= numLinks,
        error,
        "SortBotPrefab: link has invalid parentLink");
  }
  MOCHI_ERROR_RETURN(error);
  // Build children lists from parentLink
  DynamicArray<DynamicArray<int>> children;
  children.resize(numLinks);
  for (int i = 1; i < numLinks; ++i) {
    children[botPrefab.links[i].parentLink].push_back(i);
  }
  // Sort children at each node using alphanumeric comparison on link names
  for (auto& childList : children) {
    std::sort(childList.begin(), childList.end(), [&](int a, int b) {
      return AlphaNumCompare(botPrefab.links[a].name, botPrefab.links[b].name) < 0;
    });
  }
  // DFS pre-order traversal to produce newOrder (newOrder[newIdx] = oldIdx)
  DynamicArray<int> newOrder;
  newOrder.reserve(numLinks);
  DynamicArray<int> stack;
  stack.push_back(0);
  while (!stack.empty()) {
    int const idx = stack.back();
    stack.pop_back();
    newOrder.push_back(idx);
    for (int i = isize(children[idx]) - 1; i >= 0; --i) {
      stack.push_back(children[idx][i]);
    }
  }
  // DFS visits fewer than numLinks nodes only if the link graph is disconnected
  // (e.g. a parent cycle not reachable from root). Reject before indexing below.
  MOCHI_ERROR_IF(
      isize(newOrder) != numLinks,
      error,
      "SortBotPrefab: link graph is not a tree rooted at link 0 (cycle or disconnected component).");
  MOCHI_ERROR_RETURN(error);
  // Build inverse map: oldToNew[oldIdx] = newIdx
  DynamicArray<int> oldToNew(numLinks, 0);
  for (int newIdx = 0; newIdx < numLinks; ++newIdx) {
    oldToNew[newOrder[newIdx]] = newIdx;
  }
  // Build old-joint-to-old-DOF-start map. Stores the index of the first DOF
  // for each joint in defaultPose (kIndexNone if the joint contributes 0 DOFs).
  DynamicArray<int> oldJointToDof(numLinks, kIndexNone);
  int dofCount = 0;
  for (int i = 0; i < numLinks; ++i) {
    auto const& joint = botPrefab.joints[i];
    int const jointDofs = GetBotJointNumDofs(joint.type);
    if (jointDofs > 0) {
      oldJointToDof[i] = dofCount;
      dofCount += jointDofs;
    }
  }
  // Apply permutation to links and joints
  DynamicArray<BotLinkPrefab> newLinks;
  DynamicArray<BotJointPrefab> newJoints;
  newLinks.reserve(numLinks);
  newJoints.reserve(numLinks);
  for (int newIdx = 0; newIdx < numLinks; ++newIdx) {
    int const oldIdx = newOrder[newIdx];
    newLinks.push_back(botPrefab.links[oldIdx]);
    newJoints.push_back(botPrefab.joints[oldIdx]);
  }
  // Remap parentLink
  for (int i = 1; i < numLinks; ++i) {
    newLinks[i].parentLink = oldToNew[newLinks[i].parentLink];
  }
  // Remap valid cycle link references through the same permutation. Cycles are
  // not reordered, and malformed references remain present for validation.
  auto remapCycleLink = [&](int& linkIdx) {
    if (linkIdx >= 0 && linkIdx < numLinks) {
      linkIdx = oldToNew[linkIdx];
    }
  };
  for (auto& cycle : botPrefab.cycles) {
    remapCycleLink(cycle.parentLink);
    remapCycleLink(cycle.childLink);
  }
  // Remap transmission/tendon joint & link references through the same
  // permutation. oldToNew is a bijection here, so nothing is dropped.
  RemapTransmissionAndTendonIndices(botPrefab, oldToNew);
  // Reorder defaultPose (and its pre/post clamp snapshot when aligned) based on new DOF order.
  // Each joint contributes 1 (Revolute/Prismatic) or RigidSize::kDRot (Spherical) consecutive
  // entries.
  bool const hasSnapshot = botPrefab._preClampDefaultPose.size() == botPrefab.defaultPose.size() &&
      botPrefab._postClampDefaultPose.size() == botPrefab.defaultPose.size();
  DynamicArray<real> newDefaultPose;
  DynamicArray<real> newPreClamp;
  DynamicArray<real> newPostClamp;
  newDefaultPose.reserve(botPrefab.defaultPose.size());
  if (hasSnapshot) {
    newPreClamp.reserve(botPrefab.defaultPose.size());
    newPostClamp.reserve(botPrefab.defaultPose.size());
  }
  for (int newIdx = 0; newIdx < numLinks; ++newIdx) {
    int const oldIdx = newOrder[newIdx];
    auto const& joint = botPrefab.joints[oldIdx];
    int const jointDofs = GetBotJointNumDofs(joint.type);
    int const oldDofStart = oldJointToDof[oldIdx];
    for (int k = 0; k < jointDofs; ++k) {
      if (oldDofStart != kIndexNone && oldDofStart + k < isize(botPrefab.defaultPose)) {
        newDefaultPose.push_back(botPrefab.defaultPose[oldDofStart + k]);
        if (hasSnapshot) {
          newPreClamp.push_back(botPrefab._preClampDefaultPose[oldDofStart + k]);
          newPostClamp.push_back(botPrefab._postClampDefaultPose[oldDofStart + k]);
        }
      } else {
        newDefaultPose.push_back(0_r);
        if (hasSnapshot) {
          newPreClamp.push_back(0_r);
          newPostClamp.push_back(std::numeric_limits<real>::quiet_NaN());
        }
      }
    }
  }
  // Assign permuted data back
  botPrefab.links = std::move(newLinks);
  botPrefab.joints = std::move(newJoints);
  botPrefab.defaultPose = std::move(newDefaultPose);
  if (hasSnapshot) {
    botPrefab._preClampDefaultPose = std::move(newPreClamp);
    botPrefab._postClampDefaultPose = std::move(newPostClamp);
  } else {
    botPrefab._postClampDefaultPose.clear();
  }
}

/* Scales joint friction, joint inertia, joint limit stiffness/damping and cycle stiffness so the
 * scaled bot responds like the nominal one on the same time scale (dynamic similarity).
 * Stiffness, damping and inertia scale by @ref details::JointGainScale, Coulomb and stiction
 * forces/torques by @ref details::JointEffortScale, and presliding displacements and Stribeck
 * velocities of translational joints by s. Free and hard joints are left unchanged; cycle stiffness
 * scales by s^3. */
static void ScaleJointDynamics(ArticulatedActorParams& params, real scale) {
  if (scale == 1_r) {
    return;
  }
  for (auto& joint : params.joints) {
    bool const translational = joint.type == ArticulatedJointType::Prismatic;
    bool const rotational = joint.type == ArticulatedJointType::Revolute ||
        joint.type == ArticulatedJointType::Spherical;
    if (!translational && !rotational) {
      continue;
    }
    real const gainScale = superdex::robotics::details::JointGainScale(joint.type, scale);
    real const effortScale = superdex::robotics::details::JointEffortScale(joint.type, scale);
    joint.friction.viscous *= gainScale;
    joint.friction.coulomb *= effortScale;
    joint.friction.stictionExtra *= effortScale;
    if (translational) {
      joint.friction.preslidingDisplacement *= scale;
      joint.friction.stribeckVel *= scale;
    }
    if (joint.inertia.has_value()) {
      *joint.inertia *= gainScale;
    }
    joint.limitStiffness *= gainScale;
    joint.limitDamping *= gainScale;
  }
  for (auto& cycle : params.cycles) {
    cycle.stiffness *= scale * scale * scale;
  }
}

/* A bot-space pose for a bot instantiated at BotPrefab::scale: prismatic DOFs are distances and
 * scale, rotational DOFs are angles and do not. */
static DynamicArray<real>
ScaleBotPose(BotPrefab const& botPrefab, Span<real const> pose, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  DynamicArray<real> scaled(pose.begin(), pose.end());
  if (botPrefab.scale == 1_r) {
    return scaled;
  }
  MOCHI_ERROR_IF(
      isize(pose) != isize(botPrefab._dofIndices),
      error,
      "Pose size does not match the bot's DOF count (call RebuildBotData first)");
  MOCHI_ERROR_RETURN(error, {});
  for (int dof = 0; dof < isize(scaled); ++dof) {
    if (botPrefab.joints[botPrefab._dofIndices[dof]].type == ArticulatedJointType::Prismatic) {
      scaled[dof] *= botPrefab.scale;
    }
  }
  return scaled;
}

ArticulatedActorParams superdex::robotics::BuildArticulatedActorParams(
    BotPrefab const& botPrefab,
    IBotLoader const& loader,
    Context* context,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  real const scale = botPrefab.scale;
  MOCHI_ERROR_IF_NOT(
      IsFinite(scale) && scale > 0_r, error, "BotPrefab::scale must be positive and finite");
  // Validate reports these too, but CreateBot does not validate.
  MOCHI_ERROR_IF(
      scale != 1_r &&
          (!botPrefab.linearTransmissions.empty() || !botPrefab.spatialTendons.empty() ||
           !botPrefab.nestedSoftActors.empty()),
      error,
      "BotPrefab::scale is not supported for bots with linear transmissions, spatial tendons or "
      "nested soft actors");
  MOCHI_ERROR_IF(
      !std::ranges::all_of(botPrefab.nestedSoftActors, IsSupportedNestedSoftActor),
      error,
      "BotPrefab::nestedSoftActors must be named, with a uniform scale, identity rotation and "
      "translation and neither nodeDisplacements nor flowFile");
  MOCHI_ERROR_RETURN(error, {});

  // Joints
  int const numJoints = isize(botPrefab.joints);
  DynamicArray<ArticulatedJointParams> jointParams(numJoints);
  for (int i = 0; i < numJoints; ++i) {
    auto const& joint = botPrefab.joints[i];
    jointParams[i].name = joint.name;
    jointParams[i].type = joint.type;
    jointParams[i].parentLinkFromJoint = joint.parentLinkFromJoint;
    jointParams[i].axis = joint.axis;
    jointParams[i].friction = joint.friction;
    jointParams[i].inertia = joint.inertia;
    jointParams[i].minLimit = joint.minLimit;
    jointParams[i].maxLimit = joint.maxLimit;
    jointParams[i].limitStiffness = joint.limitStiffness;
    jointParams[i].limitDamping = joint.limitDamping;
  }

  // Links
  int const numLinks = isize(botPrefab.links);
  DynamicArray<ArticulatedLinkParams> linkParams(numLinks);
  for (int i = 0; i < numLinks; ++i) {
    auto const& link = botPrefab.links[i];
    ShapeHandle linkShape;
    if (!link.shapeFile.empty()) {
      linkShape = loader.LoadShape(
          link.shapeFile,
          link.shapeScale * scale,
          TransformRT(link.shapeRotation, link.shapeTranslation * scale),
          context,
          error);
    }
    MOCHI_ERROR_RETURN(error, {});
    linkParams[i].name = link.name;
    linkParams[i].parentLink = link.parentLink;
    linkParams[i].parentJointFromLink = link.parentJointFromLink;
    linkParams[i].shape = linkShape;
    linkParams[i].layer = link.layer;
    linkParams[i].colliderType = link.colliderType;
    linkParams[i].contact = link.contact;
    linkParams[i].isColliding = link.isColliding;
    linkParams[i].hasGravity = link.hasGravity;
    linkParams[i].density = link.density;
    linkParams[i].mass = link.mass;
    linkParams[i].centerOfMass = link.centerOfMass;
    linkParams[i].momentOfInertia = link.momentOfInertia;
    linkParams[i].boundaryElementType = link.boundaryElementType;
    linkParams[i].boundarySubsampling = link.boundarySubsampling;
    if (!link.renderModelFile.empty()) {
      // Placed where the link shape is baked above.
      prefab::ModelPlacement const placement = prefab::GetRenderModelPlacement(link, scale);
      linkParams[i].renderModel = RenderModelParams{
          .file = link.renderModelFile,
          .scale = placement.scale,
          .actorFromModel = placement.transform};
    }
  }

  ArticulatedActorParams articulatedParams;
  articulatedParams.name = botPrefab.name;
  articulatedParams.worldFromRoot = botPrefab.worldFromRoot;
  articulatedParams.joints = std::move(jointParams);
  articulatedParams.links = std::move(linkParams);
  articulatedParams.cycles = botPrefab.cycles;

  // Skin (optional). The skin has no baked transform (see ArticulatedSkinPrefab), so the shape is
  // loaded with only BotPrefab::scale baked in.
  if (botPrefab.skin.has_value() && botPrefab.skin->shapeFile.empty() &&
      botPrefab.skin->renderModelFile.empty()) {
    // A skin with only a render model is a valid render-only skin; one with neither is not.
    MOCHI_LOG_WARNING(
        "BuiltBot: bot '%s' has a skin with no shape or render model file; instantiating without a "
        "skin.",
        botPrefab.name.c_str());
  }
  if (botPrefab.skin.has_value() && !botPrefab.skin->shapeFile.empty()) {
    ShapeHandle skinShape;
    if (botPrefab._skinBoneLinks.empty()) {
      // Identity bone->link mapping: the skin's baked bone indices already match the link order, so
      // the cached file shape can be used directly.
      skinShape = loader.LoadShape(
          botPrefab.skin->shapeFile, {scale, scale, scale}, TransformRT{}, context, error);
      MOCHI_ERROR_RETURN(error, {});
    } else {
      // A composed (mod) bot re-sorts links, so the skin's baked bone indices (which index link
      // frames positionally) must be remapped onto the final link order. Resolve each skin bone's
      // target link by name (names are stable across the sort), load the skin model, offset its
      // skinning indices, and bake a fresh shape from the remapped model data.
      std::unordered_map<std::string_view, int> linkIndexByName;
      linkIndexByName.reserve(botPrefab.links.size());
      for (int iLink = 0; iLink < isize(botPrefab.links); ++iLink) {
        linkIndexByName.emplace(std::string_view(botPrefab.links[iLink].name), iLink);
      }
      // _skinBoneLinks carries one entry per link at the time the skin was attached, which is
      // generally more than the skin has bones for. An entry that no longer resolves is only a
      // problem if a bone actually references it, so record -1 here and fail below only for the
      // bones the skin really uses -- otherwise removing an unrelated, unweighted link would fail
      // the whole build.
      DynamicArray<int> boneRemap;
      boneRemap.reserve(isize(botPrefab._skinBoneLinks));
      for (auto const& linkName : botPrefab._skinBoneLinks) {
        auto it = linkIndexByName.find(std::string_view(linkName));
        boneRemap.push_back(it == linkIndexByName.end() ? -1 : it->second);
      }
      ModelData skinModel = loader.LoadModelData(botPrefab.skin->shapeFile, error);
      MOCHI_ERROR_RETURN(error, {});
      if (!skinModel.mesh.has_value() || !skinModel.mesh->skinning.has_value()) {
        MOCHI_LOG_WARNING(
            "BuiltBot: skin model '%s' has no skinning data to remap.",
            botPrefab.skin->shapeFile.c_str());
        MOCHI_ERROR_SET(error, "Skin model has no skinning data to remap.");
        MOCHI_ERROR_RETURN(error, {});
      }
      // The skin mesh's rest coordinates are authored in the standalone (sub-)bot's own root frame,
      // where that root link is actor link 0. In the composed articulation the top-level actor root
      // is a different link, and the skinning solver resolves rest coordinates in that top-level
      // root frame. Re-express the rest coordinates by baking the transform of the skin's origin
      // link (skin bone 0's link) relative to the composed root, evaluated at the zero pose -- the
      // same reference pose at which the actor captures its reference bone frames. For a standalone
      // bot this transform is identity, which is why the branch above bakes only the scale.
      DynamicArray<TransformRT> rootFromLink;
      DynamicArray<real> const zeroPose(botPrefab._numDofs, 0_r);
      ComputeLinkTransformsFromPose(
          botPrefab, zeroPose, rootFromLink, LinkTransformSpace::RootFromParent, error);
      MOCHI_ERROR_RETURN(error, {});
      if (boneRemap.empty() || boneRemap[0] < 0) {
        MOCHI_LOG_WARNING(
            "BuiltBot: skin origin link '%s' is not present in the built bot.",
            boneRemap.empty() ? "<none>" : botPrefab._skinBoneLinks[0].c_str());
        MOCHI_ERROR_SET(error, "Skin origin link is not present in the built bot.");
        MOCHI_ERROR_RETURN(error, {});
      }
      TransformRT const rootFromSkinOrigin = rootFromLink[boneRemap[0]];
      model_utils::BakeTransform(
          skinModel,
          {scale, scale, scale},
          TransformRT(
              rootFromSkinOrigin.GetRotation(), rootFromSkinOrigin.GetTranslation() * scale),
          error);
      MOCHI_ERROR_RETURN(error, {});
      for (int& boneIndex : skinModel.mesh->skinning->indices) {
        if (boneIndex < 0 || boneIndex >= isize(boneRemap)) {
          MOCHI_LOG_WARNING(
              "BuiltBot: skin bone index %d out of range for bone->link mapping (size %d).",
              boneIndex,
              isize(boneRemap));
          MOCHI_ERROR_SET(error, "Skin bone index out of range for the skin's bone->link mapping.");
          MOCHI_ERROR_RETURN(error, {});
        }
        if (boneRemap[boneIndex] < 0) {
          MOCHI_LOG_WARNING(
              "BuiltBot: skin bone references link '%s' not present in the built bot.",
              botPrefab._skinBoneLinks[boneIndex].c_str());
          MOCHI_ERROR_SET(error, "Skin bone references a link not present in the built bot.");
          MOCHI_ERROR_RETURN(error, {});
        }
        boneIndex = boneRemap[boneIndex];
      }
      skinShape = context->CreateModelShape(skinModel, error);
      MOCHI_ERROR_RETURN(error, {});
    }
    ArticulatedSkinParams skinParams = *botPrefab.skin; // slice base ArticulatedSkinParams fields
    skinParams.shape = skinShape;
    articulatedParams.skin.emplace(std::move(skinParams));
  }

  prefab::ScaleArticulatedActorParams(articulatedParams, scale, error);
  MOCHI_ERROR_RETURN(error, {});
  ScaleJointDynamics(articulatedParams, scale);

  return articulatedParams;
}

DynamicArray<real> superdex::robotics::BuildArticulatedPoseFromBotPose(
    BotPrefab const& botPrefab,
    Span<real const> srcPose,
    int numActorDofs,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  if (botPrefab.joints.empty()) {
    MOCHI_ERROR_SET(error, "Bot must have at least one joint");
    return {};
  }
  // TODO: either handle the other joint types for the base or invalidate them in Validate
  bool const hardWorldRoot = botPrefab.joints[0].type == ArticulatedJointType::Hard;
  bool const freeWorldRoot = botPrefab.joints[0].type == ArticulatedJointType::Free;
  if (!hardWorldRoot && !freeWorldRoot) {
    MOCHI_ERROR_SET(error, "Bot root joint must be Hard or Free")
    return {};
  }
  int const numBaseDofs = hardWorldRoot ? 0 : 6;
  int const expectedPoseSize = numActorDofs - numBaseDofs;
  int const poseSize = isize(srcPose);
  if (poseSize != expectedPoseSize) {
    MOCHI_LOG_ERROR(
        "Pose size [%d] does not match expected size [%d].", poseSize, expectedPoseSize);
    MOCHI_ERROR_SET(error, "Pose size does not match expected size.");
    return {};
  }
  DynamicArray<real> pose;
  pose.resize_noinit(numActorDofs);
  for (int i = 0; i < numBaseDofs; ++i) {
    pose[i] = 0_r;
  }
  for (int i = 0; i < poseSize; ++i) {
    pose[i + numBaseDofs] = srcPose[i];
  }
  return pose;
}

void superdex::robotics::details::InheritAsChild(BotPrefab& bot, DynamicString const& name) {
  // A flat skinned bot binds bones to links by index. Record those bindings by link name while they
  // hold, since later changes re-sort links (ApplyMod(AttachSkin) does the same).
  if (bot.skin.has_value() && bot._skinBoneLinks.empty()) {
    bot._skinBoneLinks.reserve(isize(bot.links));
    for (auto const& link : bot.links) {
      bot._skinBoneLinks.push_back(link.name);
    }
  }
  // The skin is named after the bot (see GetBotSkinName), so pairs naming it follow the rename.
  if (bot.skin.has_value()) {
    std::string_view const baseName(bot.name);
    for (auto& over : bot.contactOverrides) {
      for (DynamicString* party : {&over.linkA, &over.linkB}) {
        if (std::string_view(*party) == baseName) {
          *party = name;
        }
      }
    }
  }
  bot.name = name;
}

std::string_view superdex::robotics::GetBotSkinName(BotPrefab const& botPrefab) {
  if (!botPrefab.skin.has_value()) {
    return {};
  }
  // The skin shares the bot's top-level articulated actor, so it is referenced by that actor's
  // name (BotPrefab::name, which BuildArticulatedActorParams assigns to
  // ArticulatedActorParams::name).
  return std::string_view(botPrefab.name);
}

static std::unordered_map<std::string_view, int> MakeLinkIndexByName(
    Span<DynamicString const> linkNames) {
  std::unordered_map<std::string_view, int> linkIndexByName;
  linkIndexByName.reserve(linkNames.size());
  for (int i = 0; i < isize(linkNames); ++i) {
    linkIndexByName.emplace(std::string_view(linkNames[i]), i);
  }
  return linkIndexByName;
}

DynamicArray<int> superdex::robotics::ComputeSkinBoneLinkIndices(
    BotPrefab const& botPrefab,
    Span<DynamicString const> linkNames) {
  DynamicArray<int> boneLinks;
  if (!botPrefab.skin.has_value()) {
    return boneLinks;
  }
  if (botPrefab._skinBoneLinks.empty()) {
    boneLinks.resize_noinit(isize(linkNames));
    std::iota(boneLinks.begin(), boneLinks.end(), 0);
    return boneLinks;
  }
  auto const linkIndexByName = MakeLinkIndexByName(linkNames);
  boneLinks.reserve(isize(botPrefab._skinBoneLinks));
  for (auto const& name : botPrefab._skinBoneLinks) {
    auto const it = linkIndexByName.find(std::string_view(name));
    boneLinks.push_back(it != linkIndexByName.end() ? it->second : kIndexNone);
  }
  return boneLinks;
}

DynamicArray<bool> superdex::robotics::ComputeSkinCoveredLinks(
    BotPrefab const& botPrefab,
    Span<DynamicString const> linkNames) {
  DynamicArray<bool> covered(isize(linkNames), false);
  // A skin without a collision shape is not part of the physics actor, so it covers nothing.
  if (!botPrefab.skin.has_value() || botPrefab.skin->shapeFile.empty()) {
    return covered;
  }
  for (int i = 0; i < isize(linkNames); ++i) {
    int const link = FindLinkIndexByName(botPrefab, linkNames[i]);
    covered[i] = link != kIndexNone && !botPrefab.links[link].isColliding;
  }
  return covered;
}

static void ApplyBotContactOverrides(
    BotPrefab const& botPrefab,
    Span<BotContactOverride const> contactOverrides,
    Actor* actor,
    Scene* scene,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (contactOverrides.empty()) {
    return;
  }
  // Map prefab link names -> prefab link index -> nested link actor handle.
  // Handles are returned in the same order as the link params passed to
  // CreateArticulatedActorNew, which matches botPrefab.links. Mochi may
  // rename the nested actors, so do not rely on Actor::GetName().
  Span<ActorHandle const> const linkActors = actor->GetNestedLinkActors(error);
  MOCHI_ERROR_RETURN(error);
  if (isize(linkActors) != isize(botPrefab.links)) {
    MOCHI_ERROR_SET(
        error,
        "ApplyBotContactOverrides: nested link actor count does not match bot prefab link count");
    return;
  }
  // Nested soft actor actors follow BotPrefab::nestedSoftActors, so they can be named like links.
  Span<ActorHandle const> const softActors = actor->GetNestedSoftActors(error);
  MOCHI_ERROR_RETURN(error);
  std::unordered_map<std::string_view, ActorHandle> nameToHandle;
  nameToHandle.reserve(botPrefab.links.size() + softActors.size() + 1);
  // A skin party resolves to the articulated actor's own compound entity handle (the skin shares
  // the top-level actor).
  if (botPrefab.skin.has_value()) {
    nameToHandle.emplace(GetBotSkinName(botPrefab), actor->GetHandle());
  }
  for (int i = 0; i < isize(botPrefab.links); ++i) {
    nameToHandle.emplace(std::string_view(botPrefab.links[i].name), linkActors[i]);
  }
  for (int i = 0; i < Min(isize(softActors), isize(botPrefab.nestedSoftActors)); ++i) {
    nameToHandle.emplace(std::string_view(botPrefab.nestedSoftActors[i].name), softActors[i]);
  }
  for (auto const& over : contactOverrides) {
    auto const itA = nameToHandle.find(std::string_view(over.linkA));
    auto const itB = nameToHandle.find(std::string_view(over.linkB));
    if (itA == nameToHandle.end() || itB == nameToHandle.end()) {
      MOCHI_LOG_WARNING(
          "ApplyBotContactOverrides: contact override references unknown link or skin '%s' or '%s'",
          over.linkA.c_str(),
          over.linkB.c_str());
      continue;
    }
    scene->EnableActorContactSymmetric(
        itA->second, itB->second, /*enable*/ over.enable, IncludeNestedActors::No, error);
    MOCHI_ERROR_RETURN(error);
  }
}

/* Under SelfContactFilter::Mujoco, sets every pair of the bot's shaped links, and every nested soft
   actor and shaped link, whose contact the scene does not already have as MuJoCo's rule gives it,
   reading the scene's own table (Mochi's rule applied at creation), before the bot's contact
   overrides. A nested soft actor is welded to the links that move it (@p softLinks), and touches
   neither them nor a link MuJoCo filters with one of them. */
static void ApplySelfContactFilter(
    BotPrefab const& botPrefab,
    Span<DynamicArray<int> const> softLinks,
    Actor* actor,
    Scene* scene,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  SelfContactFilter const filter = botPrefab.selfContactFilter.value_or(SelfContactFilter::Mochi);
  MOCHI_ERROR_IF(
      filter != SelfContactFilter::Mochi && filter != SelfContactFilter::Mujoco,
      error,
      "BotPrefab::selfContactFilter must be Mochi or Mujoco");
  MOCHI_ERROR_RETURN(error);
  if (filter != SelfContactFilter::Mujoco) {
    return;
  }
  Span<ActorHandle const> const linkActors = actor->GetNestedLinkActors(error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      isize(linkActors) != isize(botPrefab.links),
      error,
      "ApplySelfContactFilter: nested link actor count does not match bot prefab link count");
  MOCHI_ERROR_RETURN(error);
  auto const setContact = [&](ActorHandle a, ActorHandle b, bool mujocoCollides) {
    if (error.IsOK() && scene->IsContactEnabled(a, b, error) != mujocoCollides) {
      scene->EnableActorContactSymmetric(a, b, mujocoCollides, IncludeNestedActors::No, error);
    }
  };
  for (int a = 0; a < isize(botPrefab.links); ++a) {
    for (int b = a + 1; b < isize(botPrefab.links); ++b) {
      if (!botPrefab.links[a].shapeFile.empty() && !botPrefab.links[b].shapeFile.empty()) {
        setContact(linkActors[a], linkActors[b], !MujocoFiltersSelfContact(botPrefab, a, b));
      }
    }
  }
  Span<ActorHandle const> const softActors = actor->GetNestedSoftActors(error);
  for (int s = 0; s < isize(softLinks) && error.IsOK(); ++s) {
    for (int link = 0; link < isize(botPrefab.links); ++link) {
      if (!botPrefab.links[link].shapeFile.empty()) {
        bool const welded = std::ranges::any_of(softLinks[s], [&](int softLink) {
          return softLink == link || MujocoFiltersSelfContact(botPrefab, softLink, link);
        });
        setContact(softActors[s], linkActors[link], !welded);
      }
    }
  }
}

/* Loads the shape of a nested soft actor baked at @p bakeScale and @p bakeTransform, with its
 * skinning bones remapped onto the bot's links by @p boneRemap unless it is empty. */
static ShapeHandle LoadNestedSoftShape(
    DynamicString const& shapeFile,
    Real3 const& bakeScale,
    TransformRT const& bakeTransform,
    Span<int const> boneRemap,
    IBotLoader const& loader,
    Context* context,
    Error& error) {
  if (boneRemap.empty()) {
    return loader.LoadShape(shapeFile, bakeScale, bakeTransform, context, error);
  }
  ModelData model = loader.LoadModelData(shapeFile, error);
  MOCHI_ERROR_IF(
      error.IsOK() && (!model.mesh || !model.mesh->skinning),
      error,
      "A nested soft actor without a link needs skinning data in its shape.");
  model_utils::BakeTransform(model, bakeScale, bakeTransform, error);
  MOCHI_ERROR_RETURN(error, ShapeHandle{});
  auto& skinning = *model.mesh->skinning;
  for (int k = 0; k < isize(skinning.indices); ++k) {
    int const bone = skinning.indices[k];
    int const link = bone >= 0 && bone < isize(boneRemap) ? boneRemap[bone] : kIndexNone;
    MOCHI_ERROR_IF(
        link == kIndexNone && skinning.weights[k] != 0_r,
        error,
        "A nested soft actor's skinning names a bone that binds to no link of the bot.");
    skinning.indices[k] = link == kIndexNone ? 0 : link;
  }
  MOCHI_ERROR_RETURN(error, ShapeHandle{});
  return context->CreateModelShape(model, error);
}

static Actor* AddToSceneImpl(
    BotPrefab const& botPrefab,
    Scene* scene,
    IBotLoader const& loader,
    Span<real const> pose,
    Span<BotContactOverride const> contactOverrides,
    Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  auto* context = scene->GetContext();
  auto params = BuildArticulatedActorParams(botPrefab, loader, context, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  // A bot whose links have no gravity, as when its controller compensates it, has nested soft
  // actors without gravity too
  DynamicArray<prefab::NestedSoftActorPrefab> nestedSoftActors = botPrefab.nestedSoftActors;
  if (std::ranges::none_of(botPrefab.links, &BotLinkPrefab::hasGravity)) {
    for (prefab::NestedSoftActorPrefab& soft : nestedSoftActors) {
      soft.hasGravity = false;
      soft.gravityMode = EnergyPoseMode::Default;
    }
  }
  // The links that move each nested soft actor: its link, or the links its skinning bones bind to
  // (see BotPrefab::_nestedSoftBoneLinks), whose bone indices are remapped onto the bot's links
  DynamicArray<DynamicArray<int>> softLinks(nestedSoftActors.size());
  DynamicArray<DynamicArray<int>> boneRemaps(nestedSoftActors.size());
  for (int s = 0; s < isize(nestedSoftActors) && error.IsOK(); ++s) {
    boneRemaps[s] = FindNestedSoftBoneLinks(botPrefab, s, loader, error);
    for (int const link : boneRemaps[s]) {
      if (link != kIndexNone) {
        softLinks[s].push_back(link);
      }
    }
    bool const isIdentity =
        s >= isize(botPrefab._nestedSoftBoneLinks) || botPrefab._nestedSoftBoneLinks[s].empty();
    if (isIdentity || !nestedSoftActors[s].link.empty()) {
      boneRemaps[s].clear();
    }
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  Actor* actor = nullptr;
  if (nestedSoftActors.empty()) {
    actor = scene->CreateArticulatedActor(params, error);
  } else {
    // A bot with nested soft actors is a soft-skinned actor
    SoftSkinnedActorParams softSkinnedParams;
    experimental::ExperimentalSoftSkinnedActorParams experimentalParams;
    for (int s = 0; s < isize(nestedSoftActors); ++s) {
      auto const& soft = nestedSoftActors[s];
      auto const [bakeScale, rootFromShape] = prefab::GetShapePlacement(soft, botPrefab.scale);
      auto& softParams = softSkinnedParams.softParams.push_back();
      static_cast<SoftActorParams&>(softParams) = soft;
      softParams.shape = LoadNestedSoftShape(
          soft.shapeFile, bakeScale, rootFromShape, boneRemaps[s], loader, context, error);
      softParams.link = soft.link;
      softParams.isColliding = soft.isColliding;
      softParams.stressMode = soft.stressMode;
      softParams.inertiaMode = soft.inertiaMode;
      softParams.gravityMode = soft.gravityMode;
      auto& experimentalSoft = experimentalParams.softParams.push_back();
      experimentalSoft.colliderType = soft.colliderType;
      experimentalSoft.sdf = soft.sdf;
      experimentalSoft.useRecentering = soft.useRecentering;
    }
    MOCHI_ERROR_RETURN(error, nullptr);
    softSkinnedParams.skeletonParams = std::move(params);
    actor =
        experimental::CreateSoftSkinnedActor(scene, softSkinnedParams, experimentalParams, error);
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<real> const scaledPose = ScaleBotPose(botPrefab, pose, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<real> actorPose =
      BuildArticulatedPoseFromBotPose(botPrefab, scaledPose, actor->GetNumDofs(), error);
  MOCHI_ERROR_RETURN(error, nullptr);
  actor->SetArticulatedPoseFromJoints(actorPose, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  // Mochi disables contact between the skin and every link. The skin keeps that default only with
  // the links the bot had when the skin was added (BotContactFilterBuilder in SuperDex Studio
  // mirrors this), so prepend implicit overrides that enable the others. The explicit overrides
  // follow, so they win.
  Span<BotContactOverride const> overrides = contactOverrides;
  DynamicArray<BotContactOverride> contactOverridesWithSkin;
  if (botPrefab.skin.has_value()) {
    DynamicArray<DynamicString> linkNames;
    linkNames.reserve(botPrefab.links.size());
    for (auto const& link : botPrefab.links) {
      linkNames.push_back(link.name);
    }
    DynamicArray<bool> isSkinLink(linkNames.size(), false);
    for (int const link : ComputeSkinBoneLinkIndices(botPrefab, MakeConstSpan(linkNames))) {
      if (link != kIndexNone) {
        isSkinLink[link] = true;
      }
    }
    std::string_view const skinName = GetBotSkinName(botPrefab);
    for (int i = 0; i < isize(linkNames); ++i) {
      if (!isSkinLink[i]) {
        contactOverridesWithSkin.push_back(
            BotContactOverride{
                DynamicString(skinName.data(), skinName.size()), linkNames[i], true});
      }
    }
    Append(contactOverridesWithSkin, contactOverrides);
    overrides = MakeConstSpan(contactOverridesWithSkin);
  }
  ApplySelfContactFilter(botPrefab, softLinks, actor, scene, error);
  ApplyBotContactOverrides(botPrefab, overrides, actor, scene, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  return actor;
}

Actor* superdex::robotics::AddToScene(
    BotPrefab const& botPrefab,
    Scene* scene,
    IBotLoader const& loader,
    Error& error) {
  return AddToSceneImpl(
      botPrefab, scene, loader, botPrefab.defaultPose, botPrefab.contactOverrides, error);
}

Actor* superdex::robotics::AddToScene(BotPrefab const& botPrefab, Scene* scene, Error& error) {
  return AddToSceneImpl(
      botPrefab, scene, FileBotLoader{}, botPrefab.defaultPose, botPrefab.contactOverrides, error);
}

DynamicArray<int> superdex::robotics::FindNestedSoftBoneLinks(
    BotPrefab const& botPrefab,
    int softIndex,
    IBotLoader const& loader,
    Error& error) {
  auto const& soft = botPrefab.nestedSoftActors[softIndex];
  DynamicArray<DynamicString> boneLinks;
  if (!soft.link.empty()) {
    boneLinks = {soft.link};
  } else if (
      softIndex < isize(botPrefab._nestedSoftBoneLinks) &&
      !botPrefab._nestedSoftBoneLinks[softIndex].empty()) {
    boneLinks = botPrefab._nestedSoftBoneLinks[softIndex];
  } else {
    boneLinks = MakeNestedSoftBoneLinks(soft, botPrefab.links, loader, error);
  }
  DynamicArray<int> links;
  for (auto const& name : boneLinks) {
    int const link = name.empty() ? kIndexNone : FindLinkIndexByName(botPrefab, name);
    MOCHI_ERROR_IF(
        !name.empty() && link == kIndexNone,
        error,
        "A nested soft actor's skinning binds to a link the bot does not have.");
    links.push_back(link);
  }
  return links;
}

int superdex::robotics::FindLinkIndexByName(BotPrefab const& bot, std::string_view name) {
  for (int i = 0; i < isize(bot.links); ++i) {
    if (bot.links[i].name == name) {
      return i;
    }
  }
  return kIndexNone;
}

DynamicArray<int> superdex::robotics::FindLeafLinkIndices(BotPrefab const& botPrefab) {
  int const numLinks = isize(botPrefab.links);
  DynamicArray<bool> isParent(numLinks, false);
  for (auto const& link : botPrefab.links) {
    if (link.parentLink >= 0 && link.parentLink < numLinks) {
      isParent[link.parentLink] = true;
    }
  }
  DynamicArray<int> leafIndices;
  for (int i = 0; i < numLinks; ++i) {
    if (!isParent[i]) {
      leafIndices.push_back(i);
    }
  }
  return leafIndices;
}

// Motion of a joint in its own frame for the bot-space DOFs starting at pose[inOutDofIndex], which
// is advanced past them. As Mochi's articulated::ComputeJointTransform, with axes normalized as
// Mochi does when it creates the actor, so a prismatic position is along the unit axis [m].
static TransformRT
ComputeBotJointMotion(BotJointPrefab const& joint, Span<real const> pose, int& inOutDofIndex) {
  switch (joint.type) {
    case ArticulatedJointType::Revolute:
      return TransformRT(Quaternion::FromAxisAngle(joint.axis, pose[inOutDofIndex++]));
    case ArticulatedJointType::Prismatic:
      return TransformRT(Normalize(joint.axis) * pose[inOutDofIndex++]);
    case ArticulatedJointType::Spherical: {
      static_assert(RigidSize::kDRot == 3, "Spherical joint pose layout assumes 3 rotation DOFs.");
      Real3 const rotVec{pose[inOutDofIndex], pose[inOutDofIndex + 1], pose[inOutDofIndex + 2]};
      inOutDofIndex += RigidSize::kDRot;
      return TransformRT(Quaternion::FromRotationVector(rotVec));
    }
    case ArticulatedJointType::Free:
    case ArticulatedJointType::Hard:
    case ArticulatedJointType::Cycle:
    case ArticulatedJointType::Count:
      break;
  }
  return TransformRT::Identity();
}

void superdex::robotics::ComputeLinkTransformsFromPose(
    BotPrefab const& botPrefab,
    Span<real const> pose,
    DynamicArray<TransformRT>& outLinkTransforms,
    LinkTransformSpace transformSpace,
    Error& error,
    int finalLinkIndex) {
  MOCHI_ERROR_RETURN(error);
  int const numLinks = isize(botPrefab.links);
  MOCHI_ERROR_IF(numLinks == 0, error, "botPrefab has no links");
  MOCHI_ERROR_IF(isize(botPrefab.joints) != numLinks, error, "Joint count not equal to link count");
  MOCHI_ERROR_IF(isize(pose) != botPrefab._numDofs, error, "pose size does not match DOF count");
  MOCHI_ERROR_RETURN(error);
  int const iFinal = finalLinkIndex < 0 ? numLinks : Min(finalLinkIndex + 1, numLinks);
  outLinkTransforms.resize(iFinal);
  outLinkTransforms[0] = TransformRT::Identity();
  int iDof = 0;
  for (int iLink = 1; iLink < iFinal; ++iLink) {
    auto const& link = botPrefab.links[iLink];
    auto const& joint = botPrefab.joints[iLink];
    MOCHI_ASSERT_VERBOSE(
        link.parentLink >= 0 && link.parentLink < iLink, "Links must follow their parents");
    // As Mochi's articulated::ComputeTransformsFromReducedPose: parentFromLink =
    // parentLinkFromJoint * motion * jointFromChildLink.
    outLinkTransforms[iLink] = joint.parentLinkFromJoint *
        ComputeBotJointMotion(joint, pose, iDof) * link.parentJointFromLink;
    if (transformSpace == LinkTransformSpace::RootFromParent) {
      // Mochi: parent * child (opposite of Unreal's child * parent)
      outLinkTransforms[iLink] = outLinkTransforms[link.parentLink] * outLinkTransforms[iLink];
    }
  }
  MOCHI_ASSERT_VERBOSE(iFinal < numLinks || iDof == botPrefab._numDofs, "Stale _numDofs");
}

// Angle [rad] of the rotation of a unit quaternion with the given vector and scalar parts, in
// [0, pi]. atan2 keeps small angles accurate, unlike acos of the scalar part.
static real RotationAngle(Real3 const& vectorPart, real scalarPart) {
  return 2_r * std::atan2(Norm(vectorPart), Abs(scalarPart));
}

// What a joint's motion holds that the joint can't produce (see LinkPoseResidual).
static LinkPoseResidual ComputeJointResidual(
    BotJointPrefab const& joint,
    TransformRT const& motion) {
  Quaternion const& q = motion.GetRotation();
  Real3 const vectorPart{q.data[0], q.data[1], q.data[2]};
  Real3 const translation = motion.GetTranslation();
  switch (joint.type) {
    case ArticulatedJointType::Revolute: {
      // The swing left after the nearest rotation about the axis, whose quaternion is the axis
      // component of the vector part with the scalar part.
      Real3 const axis = Normalize(joint.axis);
      real const sinHalf = Dot(vectorPart, axis);
      return {
          RotationAngle(
              vectorPart - axis * sinHalf, std::sqrt(sinHalf * sinHalf + q.data[3] * q.data[3])),
          Norm(translation)};
    }
    case ArticulatedJointType::Prismatic: {
      Real3 const axis = Normalize(joint.axis);
      return {
          RotationAngle(vectorPart, q.data[3]), Norm(translation - axis * Dot(translation, axis))};
    }
    case ArticulatedJointType::Spherical:
      return {0_r, Norm(translation)};
    case ArticulatedJointType::Hard:
      return {RotationAngle(vectorPart, q.data[3]), Norm(translation)};
    case ArticulatedJointType::Free:
    case ArticulatedJointType::Cycle:
    case ArticulatedJointType::Count:
      break;
  }
  return {};
}

void superdex::robotics::ComputePoseFromLinkTransforms(
    BotPrefab const& botPrefab,
    Span<TransformRT const> linkTransforms,
    DynamicArray<real>& outPose,
    LinkTransformSpace transformSpace,
    Error& error,
    Span<real const> referencePose,
    DynamicArray<LinkPoseResidual>* outResiduals) {
  // Below this squared norm of the twist quaternion (a swing within about 2e-5 rad of a half turn
  // off a revolute axis), the revolute angle is undetermined.
  static constexpr real kDegenerateTwistSq = 1e-10_r;
  MOCHI_ERROR_RETURN(error);
  int const numLinks = isize(botPrefab.links);
  MOCHI_ERROR_IF(numLinks == 0, error, "botPrefab has no links");
  MOCHI_ERROR_IF(isize(botPrefab.joints) != numLinks, error, "Joint count not equal to link count");
  MOCHI_ERROR_IF(
      isize(linkTransforms) != numLinks, error, "Link transform count not equal to link count");
  MOCHI_ERROR_IF(
      !referencePose.empty() && isize(referencePose) != botPrefab._numDofs,
      error,
      "referencePose size does not match DOF count");
  MOCHI_ERROR_RETURN(error);
  outPose.resize(botPrefab._numDofs);
  if (outResiduals != nullptr) {
    *outResiduals = DynamicArray<LinkPoseResidual>(numLinks, LinkPoseResidual{});
  }
  int iDof = 0;
  for (int iLink = 1; iLink < numLinks; ++iLink) {
    auto const& link = botPrefab.links[iLink];
    auto const& joint = botPrefab.joints[iLink];
    // Mochi: parent * child (opposite of Unreal's child * parent)
    TransformRT const parentFromLink = transformSpace == LinkTransformSpace::RootFromParent
        ? Invert(linkTransforms[link.parentLink]) * linkTransforms[iLink]
        : linkTransforms[iLink];
    // ComputeLinkTransformsFromPose: parentFromLink = parentLinkFromJoint * motion *
    // parentJointFromLink.
    TransformRT const motion =
        Invert(joint.parentLinkFromJoint) * parentFromLink * Invert(link.parentJointFromLink);
    if (outResiduals != nullptr) {
      (*outResiduals)[iLink] = ComputeJointResidual(joint, motion);
    }
    Quaternion const& q = motion.GetRotation();
    switch (joint.type) {
      case ArticulatedJointType::Revolute: {
        // The twist of the motion about the axis, 2 atan2(v . axis, w): the nearest rotation about
        // the axis. Both vanish when every angle is equally near (a half turn about a
        // perpendicular axis); the angle is then the reference (or 0) rather than whatever
        // rounding gives. Of the angles 2 pi apart giving the same rotation, take the nearest to
        // the reference, else the one in [-pi, pi].
        real const sinHalf = Dot(Real3{q.data[0], q.data[1], q.data[2]}, Normalize(joint.axis));
        real const cosHalf = q.data[3];
        real const reference = referencePose.empty() ? 0_r : referencePose[iDof];
        real const angle = sinHalf * sinHalf + cosHalf * cosHalf > kDegenerateTwistSq
            ? 2_r * std::atan2(sinHalf, cosHalf)
            : reference;
        outPose[iDof++] = angle + 2_r * kPI * std::round((reference - angle) / (2_r * kPI));
        break;
      }
      case ArticulatedJointType::Prismatic:
        // Translation of the motion along the unit axis.
        outPose[iDof++] = Dot(motion.GetTranslation(), Normalize(joint.axis));
        break;
      case ArticulatedJointType::Spherical: {
        // Rotation vector of norm <= pi, as Mochi's articulated::ConvertPoseToDofs.
        Real3 const rotVec = q.ToRotationVector();
        outPose[iDof++] = rotVec[0];
        outPose[iDof++] = rotVec[1];
        outPose[iDof++] = rotVec[2];
        break;
      }
      case ArticulatedJointType::Free:
      case ArticulatedJointType::Hard:
      case ArticulatedJointType::Cycle:
      case ArticulatedJointType::Count:
        break;
    }
  }
  MOCHI_ASSERT_VERBOSE(iDof == botPrefab._numDofs, "Stale _numDofs");
}

// Computes and bakes mass properties (centerOfMass, momentOfInertia, and mass for density-only
// links) for a single link from its mesh geometry. No-op for links without a shape, links already
// fully specified, or links with neither mass nor density.
static void BakeLinkMassProperties(
    BotLinkPrefab& link,
    Scene* scene,
    Context* context,
    IBotLoader const& loader,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  // Skip links without a shape (cannot compute from geometry).
  if (link.shapeFile.empty()) {
    return;
  }
  // Skip links that already have full inertial specification.
  if (link.centerOfMass.has_value() && link.momentOfInertia.has_value()) {
    return;
  }
  // Skip links that have neither mass nor density (nothing to anchor computation).
  if (!link.mass.has_value() && !link.density.has_value()) {
    return;
  }

  // Load the link's shape.
  ShapeHandle const shape = loader.LoadShape(
      link.shapeFile,
      link.shapeScale,
      TransformRT(link.shapeRotation, link.shapeTranslation),
      context,
      error);
  MOCHI_ERROR_RETURN(error);

  // Create a temporary rigid actor - the engine computes COM/MOI from the mesh.
  RigidActorParams params;
  params.shape = shape;
  params.density = link.density;
  params.mass = link.mass;
  params.boundaryElementType = link.boundaryElementType;
  auto* actor = scene->CreateRigidActor(params, error);
  MOCHI_ERROR_RETURN(error);

  // Read back computed mass properties.
  link.centerOfMass = actor->GetRigidCenterOfMassLocal(error);
  MOCHI_ERROR_RETURN(error);
  link.momentOfInertia = actor->GetRigidMomentOfInertiaLocal(error);
  MOCHI_ERROR_RETURN(error);
  // Bake density into mass (mass = density * volume) and clear density.
  if (!link.mass.has_value()) {
    link.mass = actor->GetMass(error);
    MOCHI_ERROR_RETURN(error);
  }
  link.density.reset();

  scene->DestroyActor(actor);
}

void superdex::robotics::BakeMassProperties(
    BotPrefab& botPrefab,
    Context* context,
    IBotLoader const& loader,
    Error& error) {
  MOCHI_ERROR_RETURN(error);

  auto* scene = context->CreateScene("BakeMassProperties");
  if (scene == nullptr) {
    MOCHI_ERROR_SET(error, "Failed to create scene for BakeMassProperties");
    return;
  }
  MOCHI_DEFER(context->DestroyScene(scene));

  for (auto& link : botPrefab.links) {
    BakeLinkMassProperties(link, scene, context, loader, error);
    MOCHI_ERROR_RETURN(error);
  }
}

void superdex::robotics::BakeMassProperties(
    ModBotPrefab& modBotPrefab,
    Context* context,
    IBotLoader const& loader,
    Error& error) {
  MOCHI_ERROR_RETURN(error);

  auto* scene = context->CreateScene("BakeMassProperties");
  if (scene == nullptr) {
    MOCHI_ERROR_SET(error, "Failed to create scene for BakeMassProperties");
    return;
  }
  MOCHI_DEFER(context->DestroyScene(scene));

  // Bake the inertial properties of the link introduced by each AttachLink / ReplaceLink mod.
  for (auto& mod : modBotPrefab.modifications) {
    if (auto* attach = std::get_if<AttachLink>(&mod)) {
      BakeLinkMassProperties(attach->link, scene, context, loader, error);
    } else if (auto* replace = std::get_if<ReplaceLink>(&mod)) {
      BakeLinkMassProperties(replace->link, scene, context, loader, error);
    }
    MOCHI_ERROR_RETURN(error);
  }
}

DynamicArray<std::pair<int, int>> superdex::robotics::CollectImplicitlyDisabledContactPairs(
    BotPrefab const& botPrefab) {
  int const numLinks = isize(botPrefab.links);
  auto isLink = [&](int index) { return index >= 0 && index < numLinks; };
  ErrorLog error;
  MOCHI_ERROR_IF(
      isize(botPrefab.joints) != numLinks, error, "Expected an equal number of joints and links.");
  for (int i = 0; i < numLinks; ++i) {
    int const parent = botPrefab.links[i].parentLink;
    MOCHI_ERROR_IF(
        parent != kIndexNone && (!isLink(parent) || parent == i),
        error,
        "Parent link index out-of-range.");
  }
  for (ArticulatedCycleJointParams const& cycle : botPrefab.cycles) {
    MOCHI_ERROR_IF(
        !isLink(cycle.childLink) || !isLink(cycle.parentLink) ||
            cycle.childLink == cycle.parentLink,
        error,
        "Cycle joint must join two different links.");
  }
  MOCHI_ERROR_RETURN(error, {});

  DynamicArray<int> parents;
  DynamicArray<bool> linkHasShape;
  parents.reserve(botPrefab.links.size());
  linkHasShape.reserve(botPrefab.links.size());
  for (BotLinkPrefab const& link : botPrefab.links) {
    parents.push_back(link.parentLink);
    linkHasShape.push_back(!link.shapeFile.empty());
  }
  DynamicArray<ArticulatedJointType> jointTypes;
  jointTypes.reserve(botPrefab.joints.size());
  for (BotJointPrefab const& joint : botPrefab.joints) {
    jointTypes.push_back(joint.type);
  }
  DynamicArray<ArticulatedCycleJoint> cycles;
  cycles.reserve(botPrefab.cycles.size());
  for (ArticulatedCycleJointParams const& cycle : botPrefab.cycles) {
    cycles.push_back(ArticulatedCycleJoint{.child = cycle.childLink, .parent = cycle.parentLink});
  }
  return articulated::CollectDefaultNoContactLinkPairs(parents, jointTypes, cycles, linkHasShape);
}

bool superdex::robotics::MujocoFiltersSelfContact(
    BotPrefab const& botPrefab,
    int linkA,
    int linkB) {
  int const numLinks = isize(botPrefab.links);
  if (linkA < 0 || linkA >= numLinks || linkB < 0 || linkB >= numLinks || linkA == linkB) {
    return false;
  }
  // A link's weld: the highest link it reaches over hard joints, the root's being its own.
  auto weldOf = [&](int link) {
    while (botPrefab.links[link].parentLink != kIndexNone && link < isize(botPrefab.joints) &&
           botPrefab.joints[link].type == ArticulatedJointType::Hard) {
      link = botPrefab.links[link].parentLink;
    }
    return link;
  };
  auto parentWeldOf = [&](int weld) {
    int const parent = botPrefab.links[weld].parentLink;
    return parent == kIndexNone ? kIndexNone : weldOf(parent);
  };
  int const weldA = weldOf(linkA);
  int const weldB = weldOf(linkB);
  if (weldA == weldB || parentWeldOf(weldA) == weldB || parentWeldOf(weldB) == weldA) {
    return true;
  }
  return std::any_of(
      botPrefab.cycles.begin(), botPrefab.cycles.end(), [&](ArticulatedCycleJointParams const& c) {
        return (c.parentLink == linkA && c.childLink == linkB) ||
            (c.parentLink == linkB && c.childLink == linkA);
      });
}

// Iterate the DOFs of bp in pose order; for each one call fn(jointType, lo_opt, hi_opt)
// and append its result to the returned pose. Sets err and returns {} if the produced size
// does not match bp._numDofs.
template <typename Fn>
static DynamicArray<real> BuildPoseImpl(BotPrefab const& bp, char const* name, Error& err, Fn fn) {
  MOCHI_ERROR_RETURN(err, {});
  DynamicArray<real> pose;
  pose.reserve(bp._numDofs);
  int const numJoints = isize(bp.joints);
  for (int iJoint = 0; iJoint < numJoints; ++iJoint) {
    auto const& joint = bp.joints[iJoint];
    if (joint.type == ArticulatedJointType::Revolute ||
        joint.type == ArticulatedJointType::Prismatic) {
      std::optional<real> lo;
      std::optional<real> hi;
      if (joint.minLimit.has_value() && IsFinite(*joint.minLimit)) {
        lo = Dot(*joint.minLimit, joint.axis);
      }
      if (joint.maxLimit.has_value() && IsFinite(*joint.maxLimit)) {
        hi = Dot(*joint.maxLimit, joint.axis);
      }
      pose.push_back(fn(joint.type, lo, hi));
    } else if (joint.type == ArticulatedJointType::Spherical) {
      // Spherical pose is a 3-component rotation vector (axis-angle).
      static_assert(RigidSize::kDRot == 3, "Spherical joint pose layout assumes 3 rotation DOFs.");
      for (int k = 0; k < RigidSize::kDRot; ++k) {
        std::optional<real> lo;
        std::optional<real> hi;
        if (joint.minLimit.has_value() && IsFinite(*joint.minLimit)) {
          lo = (*joint.minLimit)[k];
        }
        if (joint.maxLimit.has_value() && IsFinite(*joint.maxLimit)) {
          hi = (*joint.maxLimit)[k];
        }
        pose.push_back(fn(joint.type, lo, hi));
      }
    }
    // Hard / Cycle / Free contribute no entries to the pose.
  }
  if (isize(pose) != bp._numDofs) {
    MOCHI_LOG_ERROR(
        "%s: produced pose size [%d] does not match _numDofs [%d]. "
        "Call RebuildBotData first.",
        name,
        isize(pose),
        bp._numDofs);
    MOCHI_ERROR_SET(err, "Produced pose size does not match _numDofs.");
    return {};
  }
  return pose;
}

DynamicArray<real>
superdex::robotics::MakeBotPose(BotPrefab const& botPrefab, MakeBotPoseType type, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  constexpr real kTwoPi = 2_r * kPI;
  constexpr real kPrismaticDefaultHalfRange = 1_r;
  auto fallbackLo = [](ArticulatedJointType jt) {
    return jt == ArticulatedJointType::Prismatic ? -kPrismaticDefaultHalfRange : 0_r;
  };
  auto fallbackHi = [](ArticulatedJointType jt) {
    return jt == ArticulatedJointType::Prismatic ? kPrismaticDefaultHalfRange : kTwoPi;
  };
  switch (type) {
    case MakeBotPoseType::Zero:
      return BuildPoseImpl(
          botPrefab,
          "MakeBotPose(Zero)",
          error,
          [](ArticulatedJointType, std::optional<real> lo, std::optional<real> hi) -> real {
            real v = 0_r;
            if (lo.has_value()) {
              v = std::max(v, *lo);
            }
            if (hi.has_value()) {
              v = std::min(v, *hi);
            }
            return v;
          });
    case MakeBotPoseType::Min:
      return BuildPoseImpl(
          botPrefab,
          "MakeBotPose(Min)",
          error,
          [&](ArticulatedJointType jt, std::optional<real> lo, std::optional<real>) -> real {
            return lo.value_or(fallbackLo(jt));
          });
    case MakeBotPoseType::Max:
      return BuildPoseImpl(
          botPrefab,
          "MakeBotPose(Max)",
          error,
          [&](ArticulatedJointType jt, std::optional<real>, std::optional<real> hi) -> real {
            return hi.value_or(fallbackHi(jt));
          });
    case MakeBotPoseType::Mid:
      return BuildPoseImpl(
          botPrefab,
          "MakeBotPose(Mid)",
          error,
          [](ArticulatedJointType, std::optional<real> lo, std::optional<real> hi) -> real {
            if (lo.has_value() && hi.has_value()) {
              return (*lo + *hi) * 0.5_r;
            }
            real v = 0_r;
            if (lo.has_value()) {
              v = std::max(v, *lo);
            }
            if (hi.has_value()) {
              v = std::min(v, *hi);
            }
            return v;
          });
    case MakeBotPoseType::Random: {
      std::mt19937 rng{std::random_device{}()};
      return BuildPoseImpl(
          botPrefab,
          "MakeBotPose(Random)",
          error,
          [&](ArticulatedJointType jt, std::optional<real> lo, std::optional<real> hi) -> real {
            real l = lo.value_or(fallbackLo(jt));
            real h = hi.value_or(fallbackHi(jt));
            if (l > h) {
              std::swap(l, h);
            }
            std::uniform_real_distribution<real> dist(l, h);
            return dist(rng);
          });
    }
  }
  MOCHI_ERROR_SET(error, "MakeBotPose: invalid MakeBotPoseType");
  return {};
}

DynamicArray<real> superdex::robotics::GetEffortLimitsPerDof(
    BotPrefab const& botPrefab,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  // Walk _dofIndices (bot-space DOF order) exactly as RebuildBotData builds defaultPose, so a
  // Spherical joint's single effortLimit repeats across its 3 DOF slots. Values keep their
  // BotJointPrefab::effortLimit semantics (< 0 unbounded, 0 non-actuated, > 0 finite); finite
  // limits are scaled for BotPrefab::scale.
  DynamicArray<real> limits;
  limits.resize(isize(botPrefab._dofIndices));
  for (int dof = 0; dof < isize(botPrefab._dofIndices); ++dof) {
    int const jointIndex = botPrefab._dofIndices[dof];
    MOCHI_ERROR_IF(
        jointIndex < 0 || jointIndex >= isize(botPrefab.joints),
        error,
        "GetEffortLimitsPerDof: _dofIndices is stale or unrebuilt (call RebuildBotData first)");
    MOCHI_ERROR_RETURN(error, {});
    BotJointPrefab const& joint = botPrefab.joints[jointIndex];
    limits[dof] = joint.effortLimit > 0_r ? joint.effortLimit *
            superdex::robotics::details::JointEffortScale(joint.type, botPrefab.scale)
                                          : joint.effortLimit;
  }
  return limits;
}
