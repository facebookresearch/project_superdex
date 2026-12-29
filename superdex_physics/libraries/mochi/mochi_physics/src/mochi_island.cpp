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

#include "mochi_island.h"

#include "dbg/mochi_scene_profiler.h"
#include "mochi_actor_preconditioner_policy.h"
#include "mochi_capture.h"
#include "mochi_common_components.h"
#include "mochi_compound.h"
#include "mochi_contact.h"
#include "mochi_contact_filter.h"
#include "mochi_differentiable.h"
#include "mochi_ecs.h"
#include "mochi_simulation.h"
#include "mochi_sleep.h"
#include "mochi_snle.h"

#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/hash_utils.h>

#include <algorithm>
#include <functional>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace mochi;

namespace {

// Global context component used in this cpp file to reduce re-allocation of temporary data storage.
struct CTempIslandPartitioningData {
  std::vector<entt::entity> islands;
  std::vector<int> actorPartitions;
  // memberIndices[p] is the index, among the members of the island being partitioned, of the
  // entity at position p of the CIslandMemberInfo storage. Entries of other entities are stale or
  // uninitialized.
  DynamicArray<int> memberIndices;
};

// Global context component with special support for unit tests
struct CIslandTestConfig {
  std::function<void()> preIslandUpdateCallback;
  std::function<void()> postIslandUpdateCallback;
  island::AssembledResidualCallback assembledResidualCallback;
};

// If everything is forced to simulate using a single island, then this is it.
struct CGlobalIsland {
  entt::entity island = entt::null;
  bool forceSingleIslandByUserRequest = false;
  bool forceSingleIslandByDebugger = false;
};

} // namespace

static constexpr size_t kIslandStackCount = 512;
static constexpr size_t kMemberStackCount = 2048;

static void PrepareForCapture(entt::registry& reg);
static void RestoreIslands(entt::registry& reg, Error& error);

namespace mochi::island {
void InitializeOnce(entt::registry& reg) {
  // ECS Component Types:
  ecs::RegisterComponent<CCapturedIslands>(reg);
  ecs::RegisterComponent<CGlobalIsland>(reg);
  ecs::RegisterComponent<CIslandDescendants>(reg);
  ecs::RegisterComponent<CIslandDofInfo>(reg);
  ecs::RegisterComponent<CIslandMemberInfo>(reg);
  ecs::RegisterComponent<CIslandMembers>(reg);
  ecs::RegisterComponent<CIslandSolverStats>(reg);
  ecs::RegisterComponent<CIslandPreconditioner>(reg);
  ecs::RegisterComponent<CIslandActorPreconditionerPolicy>(reg);
  ecs::RegisterComponent<CIslandTestConfig>(reg);
  ecs::RegisterComponent<CTempIslandPartitioningData>(reg);
  ecs::RegisterComponent<TagIsland>(reg);
  ecs::RegisterComponent<TagIslandCompositionChanged>(reg);
  ecs::RegisterComponent<TagForceSingleIsland>(reg);

  // Init global context component
  auto& data = reg.set<CTempIslandPartitioningData>();
  reg.set<CGlobalIsland>();
  reg.set<CCapturedIslands>();
  capture::RegisterPreCaptureCallback(reg, &PrepareForCapture);
  capture::details::RegisterPostRestoreCallback(reg, &RestoreIslands);

  // Reserve memory for a modest number of islands up front
  data.islands.reserve(64);
  data.actorPartitions.reserve(64);
}

[[nodiscard]] bool ShouldRunSingleThreaded(
    entt::registry const& reg,
    entt::entity island,
    CIslandDescendants const& descendants) {
  MOCHI_ASSERT(ecs::Has<TagIsland>(reg, island), "Expected an island.");

  // Covers typical rigid and articulated islands while excluding pathological many-actor islands.
  constexpr int kMaxNumDofs = 128;

  // Conservatively excludes contact-heavy islands. Some contact-heavy islands remain faster
  // single-threaded even above this cutoff.
  constexpr int kMaxNumContactSamples = 6000;

  // Check the DoF threshold.
  if (ecs::Get<CIslandDofInfo const>(reg, island).dofsSize >= kMaxNumDofs) {
    return false;
  }

  // Rigid, static, and compound actors only (compounds include articulated bodies).
  // Compound members are flattened into descendants.actors, so each is checked individually.
  for (entt::entity e : descendants.actors) {
    MOCHI_ASSERT_VERBOSE(
        !ecs::Has<TagArticulatedActor>(reg, e) || ecs::Has<TagCompoundActor>(reg, e),
        "Expected articulated actors to be compounds.");
    if (!ecs::HasAny<TagRigidActor, TagStaticActor, TagCompoundActor>(reg, e)) {
      return false;
    }
  }

  // Check the contact-sample threshold.
  int numSamples = 0;
  for (entt::entity e : descendants.actors) {
    if (!ecs::HasAll<TagUseContact, CContactSamples<TimeStep::Current>>(reg, e)) {
      continue;
    }
    auto const& samples = ecs::Get<CContactSamples<TimeStep::Current> const>(reg, e);
    // CContactSamples::activePositions is only populated during the step, so derive the active
    // sample count from CActiveBoundaryFaces, which is up-to-date even before the first step.
    auto const* activeBoundaryFaces = ecs::TryGet<CActiveBoundaryFaces const>(reg, e);
    int const numActorSamples = activeBoundaryFaces
        ? isize(activeBoundaryFaces->ViewIndices()) * activeBoundaryFaces->NumQuadPerFace()
        : isize(samples.positions);
    numSamples += numActorSamples;
    if (numSamples >= kMaxNumContactSamples) {
      return false;
    }
  }
  return true;
}

uint64_t HashNonCompoundActors(CIslandDescendants const& descendants) {
  // The actors include the compounds, so subtracting the compounds' hash leaves the others'.
  return HashUnordered(descendants.actors) - HashUnordered(descendants.compoundActors);
}

} // namespace mochi::island

entt::entity island::CreateEmpty(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();
  auto island = reg.create();

  // Island-specific components:
  reg.emplace<TagIsland>(island);
  reg.emplace<CIslandMembers>(island);
  reg.emplace<CIslandDescendants>(island);
  reg.emplace<CIslandDofInfo>(island);
  reg.emplace<CIslandContactSnle>(island);
  reg.emplace<CIslandPreconditioner>(
      island, std::make_shared<PreconditionerRecyclingManager<real>>());
  reg.emplace<CIslandSolverStats>(island);
  reg.emplace<CIslandActorPreconditionerPolicy>(island);
  sleep::InitIsland(reg, island);
  if (reg.try_ctx<TagDifferentiableScene>()) {
    InitDifferentiableIsland(reg, island);
  }

  if (profiler::IsEnabled(reg)) {
    reg.emplace<CIslandStats>(island);
  }

  // Let other systems (e.g. debug draw) know that this island is ready for inspection.
  reg.emplace<TagFullyInitialized>(island);

  return island;
}

static void
AddIslandMemberInfo(entt::registry& reg, entt::entity island, entt::entity actor, bool isNested) {
  // Add CIslandMemberInfo to actor. An actor joining an island is awake, since the island wakes
  // when its composition changes.
  auto& memberInfo = reg.emplace<CIslandMemberInfo>(actor);
  memberInfo.island = island;
  memberInfo.isNested = isNested;
  if (!compound::IsAutoCompound(reg, actor)) {
    reg.emplace_or_replace<TagActorIsAwake>(actor);
  }

  // If actor is a compound, then also add the components to every nested member
  auto const* children = ecs::TryGet<CGroupMembers const>(reg, actor);
  if (children) {
    ForEachDescendant(reg, *children, [&](entt::entity e) {
      auto& nestedInfo = reg.emplace<CIslandMemberInfo>(e);
      nestedInfo.island = island;
      nestedInfo.isNested = true;
      if (!compound::IsAutoCompound(reg, e)) {
        reg.emplace_or_replace<TagActorIsAwake>(e);
      }
    });
  }
}

void island::AddActor(entt::registry& reg, entt::entity island, entt::entity actor) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(ecs::Has<TagIsland>(reg, island), "Not an island");
  MOCHI_ASSERT(ecs::Has<CActorInfo>(reg, actor), "Not an actor");
  MOCHI_ASSERT(
      !ecs::Has<CIslandMemberInfo>(reg, actor),
      "Actor must first be removed from its previous island");
  MOCHI_ASSERT(
      !ecs::Has<CGroupMemberInfo>(reg, actor),
      "An actor in a group cannot be added to an island directly.");

  // Add actor to CIslandMembers
  auto& members = ecs::Get<CIslandMembers>(reg, island);
  MOCHI_ASSERT(!Contains(members.actors, actor));
  members.actors.push_back(actor);

  // Add CIslandMemberInfo to all actors that are joining the island, including nested ones.
  AddIslandMemberInfo(reg, island, actor, false);

  // Update derived data on the next step
  reg.emplace_or_replace<TagIslandCompositionChanged>(island);
}

void island::AddNestedActor(
    entt::registry& reg,
    entt::entity island,
    entt::entity parentCompound,
    entt::entity nestedChild) {
  MOCHI_ASSERT(ecs::Has<TagIsland>(reg, island), "Not an island");
  MOCHI_ASSERT(ecs::Has<TagCompoundActor>(reg, parentCompound), "Not a compound");
  MOCHI_ASSERT(
      ecs::Get<CIslandMemberInfo const>(reg, parentCompound).island == island,
      "Not an island member");
  MOCHI_ASSERT(
      ecs::Get<CGroupMemberInfo const>(reg, nestedChild).group == parentCompound,
      "Not a compound member");

  // Add CIslandMemberInfo to the nested child and any nested grandchildren.
  AddIslandMemberInfo(reg, island, nestedChild, true);

  // Update derived data on the next step
  reg.emplace_or_replace<TagIslandCompositionChanged>(island);
}

entt::entity island::CreateForActor(entt::registry& reg, entt::entity actor) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(ecs::Has<CActorInfo>(reg, actor), "Not an actor");
  entt::entity island = island::CreateEmpty(reg);
  island::AddActor(reg, island, actor);
  return island;
}

void island::RemoveActor(entt::registry& reg, entt::entity actor) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(ecs::Has<CActorInfo>(reg, actor), "Not an actor");
  auto const* info = ecs::TryGet<CIslandMemberInfo const>(reg, actor);
  if (info == nullptr) {
    return; // Not in an island
  }

  entt::entity island = info->island;
  MOCHI_ASSERT(ecs::Has<TagIsland>(reg, island), "Not an island");
  MOCHI_ASSERT(!ecs::Has<CActorInfo>(reg, island), "Island cannot be an actor");

  // Remove the actor from CIslandMembers unless it was nested within a compound (in which case it
  // shouldn't be listed there).
  auto& members = ecs::Get<CIslandMembers>(reg, island);
  auto foundIt = std::ranges::find(members.actors, actor);
  if (info->isNested) {
    MOCHI_ASSERT(foundIt == members.actors.end(), "CIslandMemberInfo::isNested was incorrect");
  } else {
    MOCHI_ASSERT(foundIt != members.actors.end(), "Actor not in island");
    EraseIndexUnordered(members.actors, foundIt - members.actors.begin());
  }

  // Remove CIslandMemberInfo from all actors leaving the island, including nested onces.
  ForEntityAndEachDescendant(reg, actor, [&](entt::entity e) { reg.erase<CIslandMemberInfo>(e); });

  if (members.actors.empty() && members.constraints.empty()) {
    // Destroy the empty island
    reg.destroy(island);
  } else {
    // Update derived data on the next step
    reg.emplace_or_replace<TagIslandCompositionChanged>(island);
  }
}

void island::InitDifferentiableIsland(entt::registry& reg, entt::entity island) {
  reg.emplace_or_replace<CIslandDiffInputInfo>(island);
  reg.emplace_or_replace<CIslandBackPropSolverStats>(island);
}

// Remove an actor from srcIsland and add it to dstIsland.
// Faster than AddActor + RemoveActor because components are not destroyed.
static void TransferActor(
    entt::registry& reg,
    entt::entity actor,
    int srcIndex,
    entt::entity srcIsland,
    entt::entity dstIsland) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(srcIsland != dstIsland);
  MOCHI_ASSERT_VERBOSE(ecs::Has<CActorInfo>(reg, actor), "Not an actor");
  MOCHI_ASSERT_VERBOSE(ecs::Has<TagIsland>(reg, srcIsland), "Not an island");
  MOCHI_ASSERT_VERBOSE(ecs::Has<TagIsland>(reg, dstIsland), "Not an island");

  // Update CIslandMembers on both islands
  auto& srcMembers = ecs::Get<CIslandMembers>(reg, srcIsland);
  auto& dstMembers = ecs::Get<CIslandMembers>(reg, dstIsland);
  MOCHI_ASSERT_VERBOSE(srcIndex < isize(srcMembers.actors));
  MOCHI_ASSERT_VERBOSE(srcMembers.actors[srcIndex] == actor);
  EraseIndexUnordered(srcMembers.actors, srcIndex);
  MOCHI_ASSERT_VERBOSE(!Contains(dstMembers.actors, actor));
  dstMembers.actors.push_back(actor);

  // Update CIslandMemberInfo on all actors being transferred, including nested ones.
  ForEntityAndEachDescendant(reg, actor, [&](entt::entity e) {
    auto& memberInfo = ecs::Get<CIslandMemberInfo>(reg, e);
    MOCHI_ASSERT_VERBOSE(memberInfo.island == srcIsland);
    MOCHI_ASSERT_VERBOSE(memberInfo.isNested == (e != actor));
    memberInfo.island = dstIsland;
  });

  // Update derived data on the next step
  reg.emplace_or_replace<TagIslandCompositionChanged>(srcIsland);
  reg.emplace_or_replace<TagIslandCompositionChanged>(dstIsland);
}

// Merge the contents of srcIsland into dstIsland. Then destroy srcIsland.
static void MergeIslandPair(entt::registry& reg, entt::entity srcIsland, entt::entity dstIsland) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(srcIsland != dstIsland);

  // Move actors and constraints to dstIsland
  auto const& srcMembers = ecs::Get<CIslandMembers const>(reg, srcIsland);
  auto& dstMembers = ecs::Get<CIslandMembers>(reg, dstIsland);
  Append(dstMembers.actors, srcMembers.actors);
  Append(dstMembers.constraints, srcMembers.constraints);

  // Update CIslandMemberInfo for each actor that moved, including nested ones.
  ForEachDescendant(reg, srcMembers, [&](entt::entity e) {
    auto& memberInfo = ecs::Get<CIslandMemberInfo>(reg, e);
    MOCHI_ASSERT_VERBOSE(memberInfo.island == srcIsland);
    memberInfo.island = dstIsland;
  });

  reg.destroy(srcIsland);

  // Update derived data on the next step
  reg.emplace_or_replace<TagIslandCompositionChanged>(dstIsland);
}

static void TryMergeIslands(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();
  auto const& memberInfos = ecs::FindPool<CIslandMemberInfo>(reg);
  // If any dynamic actor has a potential collider
  for (auto&& [e, syncColls, membership] :
       ecs::GetView<
           CConservativePotentialColliders</*kIsSync*/ true> const,
           CIslandMemberInfo const>(reg)
           .each()) {
    entt::entity dstIsland = membership.island;
    for (entt::entity const col : syncColls) {
      auto const* memberInfo = ecs::TryGet(memberInfos, col);
      if (memberInfo) {
        entt::entity srcIsland = memberInfo->island;
        if (srcIsland != dstIsland) {
          MergeIslandPair(reg, srcIsland, dstIsland);
        }
      }
    }
  }
}

// Sleeping islands are not split: their actors have no conservative potential colliders. Islands
// that wake up in this step can split if their actors are awake, which they are once the broadphase
// has woken them.
static void TrySplitIslands(entt::registry& reg, bool canSplitWakingIslands) {
  MOCHI_PROFILE_SCOPE();

  // Recycle memory stored on CTempIslandPartitioningData
  auto& ctx = reg.ctx<CTempIslandPartitioningData>();
  auto& islands = ctx.islands;
  islands.clear();

  // Find all islands that might need to split
  auto const& awakeIslands = ecs::FindPool<TagIslandIsAwake>(reg);
  auto const& wakeUps = ecs::FindPool<TagWakeUp>(reg);
  for (auto&& [e, members] : ecs::GetView<CIslandMembers>(reg).each()) {
    bool const isAwake = awakeIslands.contains(e) || (canSplitWakingIslands && wakeUps.contains(e));
    if (isAwake && members.actors.size() > 1) {
      islands.push_back(e);
    }
  }
  if (islands.empty()) {
    return;
  }

  auto const& syncColliders = ecs::FindPool<CConservativePotentialColliders</*kIsSync*/ true>>(reg);
  auto const& memberInfos = ecs::FindPool<CIslandMemberInfo>(reg);
  auto const& groupMemberInfos = ecs::FindPool<CGroupMemberInfo>(reg);
  // Splitting only edits CIslandMemberInfo in place, so positions in its storage don't change.
  auto& memberIndices = ctx.memberIndices;
  memberIndices.resize_noinit(memberInfos.size());

  // For each island
  int const numIslandsBeforeAnySplits = isize(islands);
  for (int islandIdx = 0; islandIdx < numIslandsBeforeAnySplits; ++islandIdx) {
    entt::entity island = islands[islandIdx];
    auto const& members = ecs::Get<CIslandMembers>(reg, island).actors;
    auto& actorPartitions = ctx.actorPartitions;

    // actorPartitions[i] is the partition index for actor i
    actorPartitions.clear();
    actorPartitions.resize(members.size(), -1);

    for (int i = 0; i < isize(members); ++i) {
      memberIndices[memberInfos.index(members[i])] = i;
    }

    // We will partition the actors by walking the graph of potential colliders.
    // Actors in the same partition must remain in the same island.
    int nextPartitionId = 0;
    int numUnusedPartitionIds = 0;

    // For each member
    for (int i = 0; i < isize(members); ++i) {
      entt::entity iActor = members[i];
      if (actorPartitions[i] == -1) {
        // Start a new partition
        MOCHI_ASSERT_VERBOSE(!Contains(actorPartitions, nextPartitionId));
        actorPartitions[i] = nextPartitionId++;
      }

      // Find all entities that might collide with iActor, or with any of iActor's descendants.
      ForEntityAndEachDescendant(reg, iActor, [&](entt::entity e) {
        if (auto const* potentialColliders = ecs::TryGet(syncColliders, e)) {
          for (entt::entity jActor : *potentialColliders) {
            auto const* jInfo = &memberInfos.get(jActor);
            MOCHI_ASSERT_VERBOSE(
                jInfo->island == island, "These islands should have already merged");

            // If the other actor is nested in a group, then find the parent group instead.
            while (jInfo->isNested) {
              jActor = groupMemberInfos.get(jActor).group;
              jInfo = &memberInfos.get(jActor);
              MOCHI_ASSERT_VERBOSE(
                  jInfo->island == island, "These islands should have already merged");
            }

            if (jActor == iActor) {
              continue; // Self contact
            }

            int const j = memberIndices[memberInfos.index(jActor)];
            MOCHI_ASSERT_VERBOSE(
                0 <= j && j < isize(members) && members[j] == jActor,
                "CIslandMemberInfo is out of sync");

            if (actorPartitions[j] != actorPartitions[i]) {
              if (actorPartitions[j] == -1) {
                // Add it to the same partition
                actorPartitions[j] = actorPartitions[i];
              } else {
                // Merge the greater partition index into the lesser one
                auto replaceThis = Max(actorPartitions[i], actorPartitions[j]);
                auto withThis = Min(actorPartitions[i], actorPartitions[j]);
                std::ranges::replace(actorPartitions, replaceThis, withThis);
                ++numUnusedPartitionIds;
              }
            }
          }
        }
      });
    }

    // Partition IDs are allocated sequentially, so nextPartitionId should be the
    // number of unique IDs unless some were merged in the loop above.
    int const numUniquePartitions = nextPartitionId - numUnusedPartitionIds;
#if MOCHI_ASSERT_VERBOSE_ENABLED
    {
      // Check numUniquePartitions in Debug builds
      std::unordered_set<int> uniqueSet;
      for (int id : actorPartitions) {
        uniqueSet.insert(id);
      }
      MOCHI_ASSERT_VERBOSE(
          numUniquePartitions == isize(uniqueSet), "numUniquePartitions is incorrect");
    }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

    // If we found more than one partition, then the island should split because actors in one
    // partition have no synchronous contact dependency with islands in other groups.
    if (numUniquePartitions > 1) {
      MOCHI_ASSERT_VERBOSE(
          actorPartitions[0] == 0, "The first actor always goes in the first partition");
      // Resize the islands array based on the number of partition IDs allocated. The number
      // actually used (after mergers) may be less. If so, we'll prune them at the end.
      int const maxNumNewIslands = nextPartitionId - 1;
      int const prevNumIslands = isize(islands);
      islands.resize(prevNumIslands + maxNumNewIslands, entt::null);
      // Transfer the members to new islands according to their partition IDs
      for (int i = isize(members) - 1; i > 0; --i) {
        MOCHI_ASSERT(actorPartitions[i] >= 0);
        if (actorPartitions[i] > 0) {
          int newIslandIndex = prevNumIslands + actorPartitions[i] - 1;
          MOCHI_ASSERT(newIslandIndex < isize(islands));
          auto& newIsland = islands[newIslandIndex];
          if (newIsland == entt::null) {
            newIsland = island::CreateEmpty(reg);
          }
          TransferActor(reg, ecs::Get<CIslandMembers>(reg, island).actors[i], i, island, newIsland);
        }
      }
      // Prune any entt::null values from the islands array. These correspond to the unused (merged)
      // partition IDs.
      islands.erase(
          std::remove(islands.begin() + prevNumIslands, islands.end(), entt::null), islands.end());
      [[maybe_unused]] int numNewIslands = isize(islands) - prevNumIslands;
      MOCHI_ASSERT(numNewIslands == numUniquePartitions - 1);
    }
  }
}

static void UpdateIslandDofInfo(
    entt::registry& reg,
    CIslandMembers const& members,
    CIslandDofInfo& outDofInfo) {
  // Assign each member a DOF offset
  int dofsSizeFound = 0;
  int poseSizeFound = 0;
  for (auto actor : members.actors) {
    auto& actorDof = ecs::Get<CDofOffset>(reg, actor);
    if (actorDof.poseOffset != poseSizeFound || actorDof.dofsOffset != dofsSizeFound) {
      actorDof.dofsOffset = dofsSizeFound;
      actorDof.poseOffset = poseSizeFound;
      reg.emplace_or_replace<TagGlobalDofsChanged>(actor); // Notify actor
    }

    auto const& actorDofInfo = ecs::Get<CActorDofInfo const>(reg, actor);
    dofsSizeFound += actorDofInfo.dofsSize;
    poseSizeFound += actorDofInfo.poseSize;
  }
  // Store the total
  outDofInfo.dofsSize = dofsSizeFound;
  outDofInfo.poseSize = poseSizeFound;
}

static void UpdateIslandDiffInputInfo(
    entt::registry& reg,
    CIslandMembers const& members,
    CIslandDiffInputInfo& outInputInfo) {
  // Assign each member an input offset
  int inputSizeFound = 0;
  for (auto actor : members.actors) {
    auto& actorInput = ecs::Get<CDiffInputOffset>(reg, actor);
    if (actorInput.dofsOffset != inputSizeFound) {
      actorInput.dofsOffset = inputSizeFound;
      reg.emplace_or_replace<TagGlobalDofsChanged>(actor); // Notify actor
    }
    inputSizeFound += ecs::Get<CActorDiffInputInfo const>(reg, actor).dofsSize;
  }
  // Store the total
  outInputInfo.size = inputSizeFound;
}

// We need one global island if the user or debugger requested it, or TagForceSingleIsland is
// present.
static bool NeedsGlobalIsland(entt::registry const& reg) {
  auto const& global = reg.ctx<CGlobalIsland const>();
  return global.forceSingleIslandByUserRequest || global.forceSingleIslandByDebugger ||
      !ecs::FindPool<TagForceSingleIsland>(reg).empty();
}

static bool IsGlobalIslandValid(entt::registry const& reg, entt::entity globalIsland) {
  // The handle may outlive the island, and once the entity's version wraps around, it can refer to
  // an unrelated entity.
  return reg.valid(globalIsland) && ecs::Has<TagIsland>(reg, globalIsland);
}

bool island::WillMergeIntoGlobalIsland(entt::registry const& reg) {
  if (!NeedsGlobalIsland(reg)) {
    return false;
  }
  // Every island other than an existing global island merges into the global island, which is
  // created if needed.
  bool const hasGlobalIsland = IsGlobalIslandValid(reg, reg.ctx<CGlobalIsland const>().island);
  return ecs::FindPool<TagIsland>(reg).size() > (hasGlobalIsland ? 1u : 0u);
}

// If we are required to force all entities into a single island, then this function will make it so
// and return true.
static bool UpdateForceGlobalIsland(entt::registry& reg) {
  auto& global = reg.ctx<CGlobalIsland>();
  bool const needsGlobalIsland = NeedsGlobalIsland(reg);

  if (needsGlobalIsland) {
    // Ensure that the global island exists, unless it would be empty.
    if (!IsGlobalIslandValid(reg, global.island)) {
      global.island = ecs::FindPool<TagIsland>(reg).empty() ? entt::null : island::CreateEmpty(reg);
    }

    // Merge any other islands into it
    for (auto&& [srcIsland] : ecs::GetView<TagIsland>(reg).each()) {
      if (srcIsland != global.island) {
        MergeIslandPair(reg, srcIsland, global.island);
      }
    }
  } else {
    // If there was a global island, then forget it. It may get split like any other island. It will
    // be cleaned up automatically when it becomes empty (again like any other island).
    global.island = entt::null;
  }

  return needsGlobalIsland;
}

// Sort CIslandMembers
static void SortIslandMembers(CIslandMembers& outMembers) {
  // Sort actors and constraints by entity value for deterministic ordering
  auto sortMembers = [](std::vector<entt::entity>& members) {
    std::ranges::sort(members, [&](entt::entity a, entt::entity b) {
      return static_cast<uint32_t>(a) < static_cast<uint32_t>(b);
    });
  };
  sortMembers(outMembers.actors);
  sortMembers(outMembers.constraints);
}

// Update CIslandDescendants based on CIslandMembers
static void UpdateIslandDescendants(
    entt::registry const& reg,
    CIslandMembers const& members,
    CIslandDescendants& outDescendants) {
  outDescendants.Clear();
  ForEachDescendant(reg, members, [&](auto e) {
    // Add to list of all entities
    outDescendants.actors.push_back(e);

    // Add entity to type-specific lists
    if (ecs::Has<TagCompoundActor>(reg, e)) {
      outDescendants.compoundActors.push_back(e);
    }
    if (ecs::Has<TagRigidActor>(reg, e)) {
      outDescendants.rigidActors.push_back(e);
    }
    if (ecs::Has<TagArticulatedLinkActor>(reg, e)) {
      MOCHI_ASSERT_VERBOSE(
          ecs::Has<TagRigidActor>(reg, e), "An articulated link must also be a rigid actor.");
      outDescendants.articulatedLinkActors.push_back(e);
    }
    if (ecs::Has<TagSoftActor>(reg, e)) {
      outDescendants.softActors.push_back(e);
    }
    if (ecs::Has<TagShellActor>(reg, e)) {
      outDescendants.shellActors.push_back(e);
    }
    if (ecs::Has<TagRodActor>(reg, e)) {
      outDescendants.rodActors.push_back(e);
    }
    if (ecs::Has<TagNestedSoftActor>(reg, e)) {
      outDescendants.nestedSoftActors.push_back(e);
    }
    if (ecs::Has<TagBlendedActor>(reg, e)) {
      outDescendants.blendedActors.push_back(e);
    }
    MOCHI_ASSERT_VERBOSE(
        (ecs::Has<TagCompoundActor>(reg, e) + ecs::Has<TagRigidActor>(reg, e) +
         ecs::Has<TagSoftActor>(reg, e) + ecs::Has<TagShellActor>(reg, e) +
         ecs::Has<TagRodActor>(reg, e)) == 1,
        "An actor must be exactly one of compound, rigid, soft, shell and rod.");
  });
}

static void UpdateChangedIslands(entt::registry& reg, bool queueWakeUp) {
  for (auto&& [island, members, descendants] :
       ecs::GetView<TagIslandCompositionChanged, CIslandMembers, CIslandDescendants>(reg).each()) {
    SortIslandMembers(members);
    UpdateIslandDescendants(reg, members, descendants);
    ecs::Get<CIslandPreconditioner>(reg, island).Reset();
    if (queueWakeUp) {
      reg.emplace_or_replace<TagWakeUp>(island);
    }
  }
  ecs::Clear<TagIslandCompositionChanged>(reg);
}

void island::CompleteDeferredMaintenance(entt::registry& reg) {
  // Resolve TagEnsureEntityInCompound and TagAutoCompoundChanged, then clear them.
  // This may add TagIslandCompositionChanged to affected islands.
  compound::UpdateAutoCompounds(reg);

  // Update islands with TagIslandCompositionChanged and then remove the tag.
  // As a result TagWakeUp may be added to some islands.
  UpdateChangedIslands(reg, /*queueWakeUp*/ true);

  // Wake up islands with TagWakeUp, then remove the tag.
  sleep::ApplyTaggedWakeRequests(reg);
}

static void PrepareForCapture(entt::registry& reg) {
  island::CompleteDeferredMaintenance(reg);
#if MOCHI_ASSERT_VERBOSE_ENABLED
  sleep::CheckActorAwakeTags(reg); // A restore rebuilds the tags from the islands
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  auto& snapshot = reg.ctx<CCapturedIslands>().snapshot;
  if (!reg.ctx<CSleepParams const>().canSleep) {
    snapshot.reset();
    return;
  }
  if (!snapshot) {
    snapshot.emplace();
  }
  auto& captured = *snapshot;
  captured.Clear();

  using IslandKey = std::pair<entt::entity, entt::entity>;
  MOCHI_FILO_STACK_ALLOCATOR(allocator, kIslandStackCount * sizeof(IslandKey));
  DynamicArray<IslandKey> islands(&allocator);
  islands.reserve(ecs::FindPool<TagIsland>(reg).size());
  for (auto&& [island, members] : ecs::GetView<TagIsland, CIslandMembers const>(reg).each()) {
    MOCHI_ASSERT_VERBOSE(!members.actors.empty());
    islands.emplace_back(members.actors.front(), island);
  }
  std::ranges::sort(islands);
  entt::entity const globalIsland = reg.ctx<CGlobalIsland const>().island;
  for (auto const& [firstMember, island] : islands) {
    if (island == globalIsland) {
      captured.globalIsland = isize(captured.numMembers);
    }
    auto const& actors = ecs::Get<CIslandMembers const>(reg, island).actors;
    captured.members.append(actors.begin(), actors.end());
    captured.numMembers.push_back(isize(actors));
    auto const& sleepState = ecs::Get<CIslandSleepState const>(reg, island);
    captured.restSteps.push_back(sleepState.numConsecutiveRestSteps);
    captured.restTime.push_back(sleepState.consecutiveRestTime);
    captured.restPoseSizes.push_back(isize(sleepState.restPose));
    captured.restPoses.append(sleepState.restPose.begin(), sleepState.restPose.end());
    captured.awake.push_back(ecs::Has<TagIslandIsAwake>(reg, island));
  }
}

static void ValidateCapturedIslandLayout(CapturedIslandsData const& capturedIslands, Error& error) {
  MOCHI_ERROR_RETURN(error);
  size_t const numIslands = capturedIslands.numMembers.size();
  MOCHI_ERROR_IF(
      capturedIslands.restSteps.size() != numIslands ||
          capturedIslands.restTime.size() != numIslands ||
          capturedIslands.restPoseSizes.size() != numIslands ||
          capturedIslands.awake.size() != numIslands || capturedIslands.globalIsland < -1 ||
          capturedIslands.globalIsland >= static_cast<int64_t>(numIslands),
      error,
      "Invalid island snapshot shape");
  MOCHI_ERROR_RETURN(error);
  size_t offset = 0;
  size_t restPoseOffset = 0;
  for (size_t i = 0; i < numIslands; ++i) {
    int const count = capturedIslands.numMembers[i];
    int const restPoseSize = capturedIslands.restPoseSizes[i];
    MOCHI_ERROR_IF(
        count <= 0 || static_cast<size_t>(count) > capturedIslands.members.size() - offset ||
            capturedIslands.restSteps[i] < 0 || !(capturedIslands.restTime[i] >= 0.0) ||
            restPoseSize < 0 ||
            static_cast<size_t>(restPoseSize) > capturedIslands.restPoses.size() - restPoseOffset,
        error,
        "Invalid island snapshot state");
    MOCHI_ERROR_RETURN(error);
    offset += count;
    restPoseOffset += restPoseSize;
  }
  MOCHI_ERROR_IF(
      offset != capturedIslands.members.size(), error, "Invalid island snapshot member count");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      restPoseOffset != capturedIslands.restPoses.size() ||
          !std::ranges::all_of(capturedIslands.restPoses, [](real x) { return IsFinite(x); }),
      error,
      "Invalid island rest poses");
}

// Captured groups with the same members as a current island were checked while matching.
// Validate that the other captured groups cover the remaining current top-level actors once.
// matchedIslands is indexed by captured island, with entt::null where regrouping is needed.
// currentIslandUsed is indexed like currentIslands and marks islands reserved for those matches.
static void ValidateCapturedIslandMembership(
    entt::registry const& reg,
    CapturedIslandsData const& capturedIslands,
    Span<entt::entity const> matchedIslands,
    Span<entt::entity const> currentIslands,
    Span<bool const> currentIslandUsed,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  size_t capturedMemberCount = 0;
  for (size_t i = 0; i < matchedIslands.size(); ++i) {
    if (matchedIslands[i] == entt::null) {
      capturedMemberCount += capturedIslands.numMembers[i];
    }
  }
  size_t currentMemberCount = 0;
  for (size_t i = 0; i < currentIslands.size(); ++i) {
    if (!currentIslandUsed[i]) {
      currentMemberCount += ecs::Get<CIslandMembers const>(reg, currentIslands[i]).actors.size();
    }
  }
  MOCHI_ERROR_IF(
      capturedMemberCount != currentMemberCount,
      error,
      "Current top-level members do not match the island snapshot");
  MOCHI_ERROR_RETURN(error);
  if (capturedMemberCount == 0) {
    return;
  }

  auto const& memberInfos = ecs::FindPool<CIslandMemberInfo>(reg);
  auto const& islandPool = ecs::FindPool<TagIsland>(reg);
  MOCHI_FILO_STACK_ALLOCATOR(allocator, kMemberStackCount * sizeof(bool));
  DynamicArray<bool> seen(&allocator);
  // Indices belonging to matched islands are never read.
  seen.resize_noinit(memberInfos.size());
  for (size_t i = 0; i < currentIslands.size(); ++i) {
    if (!currentIslandUsed[i]) {
      for (entt::entity actor : ecs::Get<CIslandMembers const>(reg, currentIslands[i]).actors) {
        seen[memberInfos.index(actor)] = false;
      }
    }
  }

  // Equal counts and unique live members establish complete coverage of the unmatched groups.
  size_t offset = 0;
  for (size_t i = 0; i < matchedIslands.size(); ++i) {
    auto const members =
        MakeConstSpan(capturedIslands.members).subspan(offset, capturedIslands.numMembers[i]);
    offset += members.size();
    if (matchedIslands[i] != entt::null) {
      continue;
    }
    for (entt::entity member : members) {
      auto const* info = reg.valid(member) ? ecs::TryGet(memberInfos, member) : nullptr;
      MOCHI_ERROR_IF(
          info == nullptr || info->isNested,
          error,
          "Captured island member is no longer top-level");
      MOCHI_ERROR_RETURN(error);
      MOCHI_ERROR_IF(
          currentIslandUsed[islandPool.index(info->island)],
          error,
          "Duplicate captured island member");
      MOCHI_ERROR_RETURN(error);
      auto& entry = seen[memberInfos.index(member)];
      MOCHI_ERROR_IF(entry, error, "Duplicate captured island member");
      MOCHI_ERROR_RETURN(error);
      entry = true;
    }
  }
}

static void RestoreIslands(entt::registry& reg, Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const& snapshot = reg.ctx<CCapturedIslands const>().snapshot;
  if (snapshot) {
    ValidateCapturedIslandLayout(*snapshot, error);
    MOCHI_ERROR_RETURN(error);
  }
  ecs::Clear<TagWakeUp>(reg);
  if (!snapshot) {
    // Captured while islands could not sleep, so they were all awake.
    sleep::EnsureAllIslandsAwake(reg);
    if (reg.ctx<CSleepParams const>().canSleep) {
      sleep::WakeAll(reg);
    }
    return;
  }
  auto const& capturedIslands = *snapshot;
  MOCHI_FILO_STACK_ALLOCATOR(
      allocator, kIslandStackCount * (2 * sizeof(entt::entity) + sizeof(bool)));
  auto const& islandPool = ecs::FindPool<TagIsland>(reg);
  DynamicArray<entt::entity> currentIslands(
      islandPool.data(), islandPool.data() + islandPool.size(), &allocator);
  DynamicArray<bool> currentIslandUsed(currentIslands.size(), false, &allocator);
  DynamicArray<entt::entity> matchedIslands(
      capturedIslands.numMembers.size(), entt::null, &allocator);
  size_t offset = 0;
  // Claim exact matches first, so regrouping cannot take an island that needs no derived updates.
  for (size_t i = 0; i < capturedIslands.numMembers.size(); ++i) {
    auto const members =
        MakeConstSpan(capturedIslands.members).subspan(offset, capturedIslands.numMembers[i]);
    offset += members.size();
    auto const* info =
        reg.valid(members[0]) ? ecs::TryGet<CIslandMemberInfo const>(reg, members[0]) : nullptr;
    if (info && !info->isNested) {
      entt::entity const island = info->island;
      if (std::ranges::equal(ecs::Get<CIslandMembers const>(reg, island).actors, members)) {
        auto& entry = currentIslandUsed[islandPool.index(island)];
        MOCHI_ERROR_IF(entry, error, "Duplicate captured island member");
        MOCHI_ERROR_RETURN(error);
        matchedIslands[i] = island;
        entry = true;
      }
    }
  }
  ValidateCapturedIslandMembership(
      reg,
      capturedIslands,
      MakeConstSpan(matchedIslands),
      MakeConstSpan(currentIslands),
      MakeConstSpan(currentIslandUsed),
      error);
  MOCHI_ERROR_RETURN(error);
  entt::entity globalIsland = entt::null;
  size_t nextUnused = 0;
  offset = 0;
  size_t restPoseOffset = 0;
  for (size_t i = 0; i < matchedIslands.size(); ++i) {
    auto const members =
        MakeConstSpan(capturedIslands.members).subspan(offset, capturedIslands.numMembers[i]);
    offset += members.size();
    auto const restPose = MakeConstSpan(capturedIslands.restPoses)
                              .subspan(restPoseOffset, capturedIslands.restPoseSizes[i]);
    restPoseOffset += restPose.size();
    entt::entity island = matchedIslands[i];
    if (island == entt::null) {
      while (nextUnused < currentIslands.size() && currentIslandUsed[nextUnused]) {
        ++nextUnused;
      }
      if (nextUnused < currentIslands.size()) {
        island = currentIslands[nextUnused];
        currentIslandUsed[nextUnused] = true;
        ++nextUnused;
      } else {
        island = island::CreateEmpty(reg);
      }
      auto& actors = ecs::Get<CIslandMembers>(reg, island).actors;
      actors.assign(members.begin(), members.end());
      for (entt::entity member : members) {
        ForEntityAndEachDescendant(reg, member, [&](entt::entity actor) {
          ecs::Get<CIslandMemberInfo>(reg, actor).island = island;
        });
      }
      reg.emplace<TagIslandCompositionChanged>(island);
    }
    auto& sleepState = ecs::Get<CIslandSleepState>(reg, island);
    sleepState.numConsecutiveRestSteps = capturedIslands.restSteps[i];
    sleepState.consecutiveRestTime = capturedIslands.restTime[i];
    sleepState.restPose.assign(restPose.begin(), restPose.end());
    if (capturedIslands.awake[i]) {
      reg.emplace_or_replace<TagIslandIsAwake>(island);
    } else {
      reg.remove<TagIslandIsAwake>(island);
    }
    if (static_cast<int>(i) == capturedIslands.globalIsland) {
      globalIsland = island;
    }
  }
  for (size_t i = 0; i < currentIslands.size(); ++i) {
    if (!currentIslandUsed[i]) {
      reg.destroy(currentIslands[i]);
    }
  }
  reg.ctx<CGlobalIsland>().island = globalIsland;
  UpdateChangedIslands(reg, /*queueWakeUp*/ false);

  // Rebuild the actors' awake tags from the awake islands, since captures don't store them.
  ecs::Clear<TagActorIsAwake>(reg);
  sleep::TagActorsOfIslands(reg, ecs::FindPool<TagIslandIsAwake>(reg));
}

void island::PreStep(entt::registry& reg, bool updateSleepState) {
  MOCHI_PROFILE_SCOPE();

  // Unit test support
  auto const* testConfig = reg.try_ctx<CIslandTestConfig const>();
  if (testConfig && testConfig->preIslandUpdateCallback) {
    testConfig->preIslandUpdateCallback();
  }

  // In some cases, we may be forced to merge all entities into a single island.
  bool hasGlobalIsland = UpdateForceGlobalIsland(reg);

  if (!hasGlobalIsland) {
    // Merge islands if they contain actors that might interact with sync contact
    TryMergeIslands(reg);

    // Split islands if we can find a subset of the actors that do not interact with the others via
    // sync contact. A solve-free assembly does not wake islands, so their actors stay asleep.
    TrySplitIslands(reg, /*canSplitWakingIslands*/ updateSleepState);
  }

  UpdateChangedIslands(reg, /*queueWakeUp*/ true);

  // Update island's DoFs. This is always executed since there are scenarios where the island's
  // composition does not change, but its member actors change their DoF count so the island offsets
  // must be recomputed.
  // Note: This function is relatively cheap. Just a scan-type op over actors to compute the
  // corresponding offsets.
  for (auto&& [island, members, dofs] :
       ecs::GetView<CIslandMembers const, CIslandDofInfo>(reg).each()) {
    UpdateIslandDofInfo(reg, members, dofs);
  }

  // Similarly to the above, for differentiable scenes update island's differentiable-input sizes.
  for (auto&& [island, members, input] :
       ecs::GetView<CIslandMembers const, CIslandDiffInputInfo>(reg).each()) {
    UpdateIslandDiffInputInfo(reg, members, input);
  }

  // Apply wake requests, then put islands at rest to sleep.
  if (updateSleepState) {
    sleep::PreStep(reg);
  }

  // Unit test support
  if (testConfig && testConfig->postIslandUpdateCallback) {
    testConfig->postIslandUpdateCallback();
  }
}

bool mochi::island::GetForceSingleIsland(entt::registry const& reg) {
  return reg.ctx<CGlobalIsland const>().forceSingleIslandByUserRequest;
}

void mochi::island::SetForceSingleIsland(entt::registry& reg, bool forceSingleIsland) {
  reg.ctx<CGlobalIsland>().forceSingleIslandByUserRequest = forceSingleIsland;
}

bool mochi::island::GetForceSingleIslandByDebugger(entt::registry const& reg) {
  return reg.ctx<CGlobalIsland const>().forceSingleIslandByDebugger;
}

void mochi::island::SetForceSingleIslandByDebugger(entt::registry& reg, bool forceSingleIsland) {
  reg.ctx<CGlobalIsland>().forceSingleIslandByDebugger = forceSingleIsland;
}

void mochi::island::SetTestCallback_PreIslandUpdate(entt::registry& reg, std::function<void()> fn) {
  reg.ctx_or_set<CIslandTestConfig>().preIslandUpdateCallback = std::move(fn);
}

void mochi::island::SetTestCallback_PostIslandUpdate(
    entt::registry& reg,
    std::function<void()> fn) {
  reg.ctx_or_set<CIslandTestConfig>().postIslandUpdateCallback = std::move(fn);
}

void mochi::island::SetTestCallback_AssembledResidual(
    entt::registry& reg,
    AssembledResidualCallback fn) {
  reg.ctx_or_set<CIslandTestConfig>().assembledResidualCallback = std::move(fn);
}

void mochi::island::InvokeTestCallback_AssembledResidual(
    entt::registry const& reg,
    entt::entity island,
    ColumnVectorView<real const> residual) {
  auto const* testConfig = reg.try_ctx<CIslandTestConfig const>();
  if (testConfig && testConfig->assembledResidualCallback) {
    testConfig->assembledResidualCallback(island, residual);
  }
}
