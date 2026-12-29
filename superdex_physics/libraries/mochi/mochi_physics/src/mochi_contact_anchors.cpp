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

#include "mochi_contact_anchors.h"

#include "mochi_contact.h"

#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>
#include <array>
#include <numeric>

using namespace mochi;

void mochi::FillFrictionAnchorOffsets(
    CFrictionAnchorIndex<AnchorSet::Active> const& index,
    Span<FrictionAnchor const> anchorsIn,
    ActiveCollision& outCollision,
    int& inOutHint) {
  auto& outResult = outCollision.collisionResult;
  auto const collider = entt::to_integral(outCollision.colliderEntity);
  int const numContacts = isize(outResult.sampleIndices);
  MOCHI_ASSERT_VERBOSE(
      isize(outResult.posCollidingStageStart) == numContacts,
      "Collision detection must evaluate the stage-start contact positions.");
  outResult.anchorOffset.resize_noinit(numContacts);
  if (anchorsIn.empty()) {
    Fill(MakeSpan(outResult.anchorOffset), Real3{});
    return;
  }

  // The offset stores can't alias these locals, so the loop needn't reload them. The anchors span
  // is copied too, since some ABIs (e.g. Windows x64) pass it by reference.
  auto const anchors = anchorsIn;
  auto const offsets = MakeSpan(outResult.anchorOffset);
  auto const sampleIndices = MakeConstSpan(outResult.sampleIndices);
  auto const posCollidingStageStart = MakeConstSpan(outResult.posCollidingStageStart);
  Double3 const positionsOrigin = outResult.positionsOrigin;
  int hint = inOutHint;
  for (int c = 0; c < numContacts; ++c) {
    int const i = FindFrictionAnchorFromHint(index, anchors, sampleIndices[c], collider, hint);
    // Add in the same order as UpdateFrictionAnchors, so that a contact at rest keeps its offset.
    offsets[c] = i == kSentinelIndex
        ? Real3{}
        : StaticCast<Real3>(
              (positionsOrigin + StaticCast<Double3>(posCollidingStageStart[c])) -
              anchors[i].point);
  }
  inOutHint = hint;
}

void mochi::UpdateFrictionAnchors(
    CConvergenceStatus const* convergence,
    CContactSamples<TimeStep::Current> const& samples,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const& asyncCollisions,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const& syncCollisions,
    CFrictionAnchors<AnchorSet::Pending>& outNext,
    CFrictionAnchorIndex<AnchorSet::Active>& outIndex) {
  outIndex.anchorsChanged = true;

  // A stopped solve is accepted. A divergence, at any stage, resets the actor's state, which the
  // anchors no longer match: release them.
  if (convergence && convergence->stepStatus == ConvergenceStatus::Diverged) {
    outNext.anchors.clear();
    return;
  }

  auto& pending = outNext.anchors;
  std::array<Span<ActiveCollision const>, 2> const allCollisions{
      MakeConstSpan(asyncCollisions), MakeConstSpan(syncCollisions)};

  // 1. Append the anchors in visiting order, using the index as scratch to locate the first anchor
  // of each sample. Sized to the contacts that use elasto-plastic friction, the only ones with the
  // keep mask, which bounds the number of anchors.
  int maxAnchors = 0;
  for (auto const collisions : allCollisions) {
    for (auto const& collision : collisions) {
      maxAnchors += isize(collision.collisionResult.keepsAnchor);
    }
  }
  if (maxAnchors == 0) {
    pending.clear();
    return;
  }
  outIndex.Allocate(isize(samples.positions));
  pending.resize_noinit(maxAnchors);
  int numAnchors = 0;
  bool isGrouped = true;
  for (auto const collisions : allCollisions) {
    for (auto const& collision : collisions) {
      auto const& result = collision.collisionResult;
      if (result.keepsAnchor.empty()) {
        continue;
      }
      auto const colliderId = entt::to_integral(collision.colliderEntity);
      int const numContacts = isize(result.sampleIndices);
      MOCHI_ASSERT_VERBOSE(
          isize(result.anchorOffset) == numContacts && isize(result.keepsAnchor) == numContacts &&
              isize(result.posColliding) == numContacts,
          "The anchor advance must fill the friction anchor offsets, which contacts keep them, and "
          "the contact positions.");
      for (int i = 0; i < numContacts; ++i) {
        if (!result.keepsAnchor[i]) {
          continue;
        }
        int const sampleIdx = result.sampleIndices[i];
        MOCHI_ASSERT_VERBOSE(
            sampleIdx >= 0 && sampleIdx < isize(outIndex), "Invalid sample index.");
        // The first anchor of a sample starts its group; later ones must directly follow it.
        Span<FrictionAnchor const> const appended(pending.data(), static_cast<size_t>(numAnchors));
        if (!IsAnchorOfSample(appended, outIndex[sampleIdx], sampleIdx)) {
          outIndex[sampleIdx] = numAnchors;
        } else if (pending[numAnchors - 1].sample != sampleIdx) {
          isGrouped = false; // The sample's anchors are not contiguous.
        }
        Real3 const& offset = result.anchorOffset[i];
        pending[numAnchors++] = FrictionAnchor{
            .sample = sampleIdx,
            .collider = colliderId,
            .point = (result.positionsOrigin + StaticCast<Double3>(result.posColliding[i])) -
                StaticCast<Double3>(offset)};
      }
    }
  }
  pending.resize(numAnchors);

  // 2. If the anchors of a sample are not contiguous, which requires anchors on several rigid
  // colliders, group them by sample. index[s] is the position of the first anchor of s, unique per
  // sample, so a counting sort by it groups the anchors of each sample, in order of first
  // appearance, in linear time.
  if (!isGrouped) {
    // The number of anchors of the group starting at each position, then where the group goes.
    DynamicArray<int> groupStarts(static_cast<size_t>(numAnchors));
    for (FrictionAnchor const& anchor : pending) {
      ++groupStarts[outIndex[anchor.sample]];
    }
    std::exclusive_scan(groupStarts.begin(), groupStarts.end(), groupStarts.begin(), 0);
    DynamicArray<FrictionAnchor> grouped;
    grouped.resize_noinit(numAnchors);
    for (FrictionAnchor const& anchor : pending) {
      grouped[groupStarts[outIndex[anchor.sample]]++] = anchor;
    }
    std::ranges::copy(grouped, pending.begin());
  }
}

void mochi::PromotePendingFrictionAnchors(
    CFrictionAnchors<AnchorSet::Pending> const& pending,
    CFrictionAnchors<AnchorSet::Active>& outActive) {
  outActive.anchors.clear();
  outActive.anchors.append(pending.anchors);
}

template <AnchorSet kSet>
void mochi::IndexFrictionAnchors(
    CContactSamples<TimeStep::Current> const& samples,
    CFrictionAnchors<kSet> const& anchorsComp,
    CFrictionAnchorIndex<kSet>& outIndex) {
  // Only the samples with anchors are set; other entries may be stale, and lookups reject them.
  auto const& anchors = anchorsComp.anchors;
  if (anchors.empty()) {
    return;
  }
  outIndex.Allocate(isize(samples.positions));
  for (int i = 0; i < isize(anchors); ++i) {
    if (i == 0 || anchors[i - 1].sample != anchors[i].sample) {
      outIndex[anchors[i].sample] = i;
    }
  }
}

template void mochi::IndexFrictionAnchors(
    CContactSamples<TimeStep::Current> const& samples,
    CFrictionAnchors<AnchorSet::Active> const& anchorsComp,
    CFrictionAnchorIndex<AnchorSet::Active>& outIndex);
template void mochi::IndexFrictionAnchors(
    CContactSamples<TimeStep::Current> const& samples,
    CFrictionAnchors<AnchorSet::Pending> const& anchorsComp,
    CFrictionAnchorIndex<AnchorSet::Pending>& outIndex);

// The per-actor passes are cheap, so each task takes a batch of actors.
static constexpr int kMinActorsPerTask = 8;

void mochi::ApplyFrictionAnchorClearRequests(entt::registry& reg) {
  // Collect the requested colliders with friction anchors, as the anchors store them: including the
  // version, so the anchors on a destroyed collider never match a recycled entity.
  constexpr int kStackColliders = 256;
  MOCHI_FILO_STACK_ALLOCATOR(colliderAllocator, kStackColliders * sizeof(uint32_t));
  DynamicArray<uint32_t> colliders(&colliderAllocator);
  auto const& requests = ecs::FindPool<CFrictionAnchorClearRequest>(reg);
  bool anyRequested = false;
  for (auto [e, request] : requests.each()) {
    if (request.requested) {
      anyRequested = true;
      if (HasFrictionAnchors(reg, e)) {
        if (colliders.empty()) {
          // Reserve once. A nonempty FILO-backed array cannot reallocate.
          colliders.reserve(requests.size());
        }
        colliders.push_back(entt::to_integral(e));
      }
    }
  }
  if (!anyRequested) {
    return;
  }

  MOCHI_PROFILE_SCOPE();

  std::ranges::sort(colliders);
  auto const isRequested = [&](uint32_t collider) {
    return std::ranges::binary_search(colliders, collider);
  };

  // Drops the anchors on requested colliders. The stable compaction keeps the anchors of each
  // sample contiguous. Returns whether any anchor was dropped.
  auto const dropRequested = [&](DynamicArray<FrictionAnchor>& anchors) {
    if (anchors.empty()) {
      return false;
    }
    // Consecutive anchors often share a collider: search only when it changes.
    uint32_t lastCollider = anchors[0].collider;
    bool removeLast = isRequested(lastCollider);
    int const numAnchors = isize(anchors);
    int numKept = 0;
    for (int i = 0; i < numAnchors; ++i) {
      uint32_t const collider = anchors[i].collider;
      if (collider != lastCollider) {
        lastCollider = collider;
        removeLast = isRequested(collider);
      }
      if (!removeLast) {
        anchors[numKept++] = anchors[i];
      }
    }
    anchors.resize(numKept);
    return numKept < numAnchors;
  };

  // Drop all the anchors of requested actors as colliding, from both sets: a promotion before the
  // next solve rebuilds Pending, e.g., while the island sleeps, must not bring them back. Drop the
  // anchors on requested colliders from the other actors. The anchor components are emplaced
  // together, so the actors are those with an index, and each has a request.
  auto& indices = ecs::FindPool<CFrictionAnchorIndex<AnchorSet::Active>>(reg);
  auto& active = ecs::FindPool<CFrictionAnchors<AnchorSet::Active>>(reg);
  auto& pending = ecs::FindPool<CFrictionAnchors<AnchorSet::Pending>>(reg);
  entt::sparse_set const& actors = indices;
  ParallelForEach(
      "ApplyFrictionAnchorClearRequests", actors, kMinActorsPerTask, [&](entt::entity e) {
        auto& activeAnchors = active.get(e).anchors;
        auto& pendingAnchors = pending.get(e).anchors;
        auto& index = indices.get(e);
        if (requests.get(e).requested) {
          activeAnchors.clear();
          pendingAnchors.clear();
          index.anchorsChanged = true;
        } else if (!colliders.empty()) {
          bool const droppedActive = dropRequested(activeAnchors);
          bool const droppedPending = dropRequested(pendingAnchors);
          if (droppedActive || droppedPending) {
            index.anchorsChanged = true;
          }
        }
      });
  ecs::InvokeForEachGlobal(
      +[](CFrictionAnchorClearRequest& outRequest) { outRequest.requested = false; }, reg);
}

void mochi::ClearFrictionAnchors(entt::registry& reg) {
  ecs::InvokeForEachGlobal(
      +[](CFrictionAnchors<AnchorSet::Active>& active,
          CFrictionAnchors<AnchorSet::Pending>& pending,
          CFrictionAnchorIndex<AnchorSet::Active>& outIndex) {
        if (!active.anchors.empty() || !pending.anchors.empty()) {
          outIndex.anchorsChanged = true;
        }
        active.anchors.clear();
        pending.anchors.clear();
      },
      reg);
  ecs::InvokeForEachGlobal(
      +[](CFrictionAnchorClearRequest& outRequest) { outRequest.requested = false; }, reg);
}

void mochi::PrepareFrictionAnchors(entt::registry& reg, bool promotePending) {
  // The anchor components are emplaced together, so the actors are those with an index.
  auto& indices = ecs::FindPool<CFrictionAnchorIndex<AnchorSet::Active>>(reg);
  auto& active = ecs::FindPool<CFrictionAnchors<AnchorSet::Active>>(reg);
  entt::sparse_set const& actors = indices;
  if (promotePending) {
    auto const& pending = ecs::FindPool<CFrictionAnchors<AnchorSet::Pending>>(reg);
    ParallelForEach(
        "PromotePendingFrictionAnchors", actors, kMinActorsPerTask, [&](entt::entity e) {
          if (indices.get(e).anchorsChanged) {
            PromotePendingFrictionAnchors(pending.get(e), active.get(e));
          }
        });
  }
  ApplyFrictionAnchorClearRequests(reg);
  // A solve-free assembly keeps the flags: the promotion is still owed.
  auto const& samples = ecs::FindPool<CContactSamples<TimeStep::Current>>(reg);
  ParallelForEach("IndexFrictionAnchors", actors, kMinActorsPerTask, [&](entt::entity e) {
    auto& index = indices.get(e);
    if (index.anchorsChanged) {
      IndexFrictionAnchors(samples.get(e), active.get(e), index);
      index.anchorsChanged = !promotePending;
    }
  });
}

void mochi::EmplaceFrictionAnchors(entt::registry& reg, entt::entity e) {
  reg.emplace<CFrictionAnchors<AnchorSet::Active>>(e);
  reg.emplace<CFrictionAnchors<AnchorSet::Pending>>(e);
  reg.emplace<CFrictionAnchorIndex<AnchorSet::Active>>(e);
}
