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

#include "mochi_point_cloud_contact.h"

#include <mochi_core/contact/contact_utils.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/array_utils.h>

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>

namespace mochi {

void ValidatePointCloudColliderParams(
    PointCloudColliderParams const& params,
    ContactParams const& contactParams,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.radius) && params.radius > 0_r,
      error,
      "Point-cloud collider radius must be finite and positive.");
  MOCHI_ERROR_IF_NOT(
      !params.selfContact ||
          (IsFinite(params.selfContactExclusionRatio) && params.selfContactExclusionRatio > 1_r),
      error,
      "Point-cloud self-contact exclusion ratio must be finite and > 1.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.spatialHashLoadFactor) && params.spatialHashLoadFactor > 0_r,
      error,
      "Point-cloud spatial hash load factor must be finite and positive.");
  real const contactRange =
      params.radius + contactParams.GetPenaltyThresholdDist(/*addPadding*/ true);
  MOCHI_ERROR_IF_NOT(
      IsFinite(contactRange) && contactRange > 0_r,
      error,
      "Point-cloud collider radius plus contact threshold must be finite and positive.");
}

SpatialHashTable CreateSpatialHashTable(
    PointCloudColliderParams const& params,
    CColliderPointCloudDiscretization const& colliderDiscretization,
    real contactThreshold) {
  int const numColliderPoints = colliderDiscretization.GetNumColliderPoints();
  MOCHI_ASSERT(numColliderPoints > 0, "Collider discretization must have at least one point");
  real const cellSize = params.radius + contactThreshold;
  MOCHI_ASSERT(
      IsFinite(cellSize) && cellSize > 0_r,
      "Point-cloud spatial hash cell size must be finite and positive.");
  auto const minNumBinsDouble = static_cast<double>(
      Ceil(static_cast<real>(numColliderPoints) / params.spatialHashLoadFactor));
  MOCHI_ASSERT(
      IsFinite(minNumBinsDouble) && minNumBinsDouble >= 1.0 &&
          minNumBinsDouble <= static_cast<double>(std::numeric_limits<int>::max()),
      "Point-cloud spatial hash load factor produced an invalid bin count.");
  auto const minNumBins = static_cast<int>(minNumBinsDouble);
  return {cellSize, numColliderPoints, minNumBins};
}

template <TimeStep kTimeStep>
void UpdateSpatialHashTable(
    ecs::Included<TagUsePointCloudContact>,
    CColliderPointCloudDiscretization const& colliderDiscretization,
    CFinalDisplacementRef<kTimeStep> const& colliderDisplacementsRef,
    CSpatialHashTable& outHashTable) {
  int const dofsPerNode = colliderDiscretization.dofsPerNode;
  MOCHI_ASSERT_VERBOSE(
      dofsPerNode > 0,
      "CColliderPointCloudDiscretization::dofsPerNode was not set (zero sentinel)");
  colliderDiscretization.VisitCollider([&](auto const& disc) {
    using DiscretizationT = std::decay_t<decltype(disc)>;
    static_assert(DiscretizationT::kSpaceDim == kSpaceDim3, "Invalid spatial dimension");
    int constexpr kNumEleNodes = DiscretizationT::kNumEleNodes;
    int const numElements = isize(disc.femElements);
    MOCHI_ASSERT(numElements > 0, "Collider discretization must have at least one element");
    ColumnVectorView<real const> colliderDisplacements = colliderDisplacementsRef.value;

    MOCHI_ASSERT_VERBOSE(
        outHashTable.GetCapacity() == numElements * DiscretizationT::kNumQuads,
        "Inconsistent hash table capacity");
    outHashTable.Reset();

    for (int elementIndex = 0; elementIndex < numElements; ++elementIndex) {
      auto const& element = disc.femElements[elementIndex];
      Real3 nodeDisplacements[kNumEleNodes];
      for (int k = 0; k < kNumEleNodes; ++k) {
        int const globalNodeIndex = element.connectivity[elementIndex][k];
        int const dofOffset = globalNodeIndex * dofsPerNode;
        nodeDisplacements[k] = {
            colliderDisplacements[dofOffset],
            colliderDisplacements[dofOffset + 1],
            colliderDisplacements[dofOffset + 2]};
      }
      for (int q = 0; q < DiscretizationT::kNumQuads; ++q) {
        int const colliderPointIndex = elementIndex * DiscretizationT::kNumQuads + q;
        Real3 position = element.mapEvaluated[q];
        for (int k = 0; k < kNumEleNodes; ++k) {
          real const basisVal = DiscretizationT::ElementT::kBasisEvaluated[q][k];
          position += basisVal * nodeDisplacements[k];
        }
        outHashTable.AddPoint(colliderPointIndex, position);
      }
    }
  });
}

template void UpdateSpatialHashTable<TimeStep::Current>(
    ecs::Included<TagUsePointCloudContact>,
    CColliderPointCloudDiscretization const&,
    CFinalDisplacementRef<TimeStep::Current> const&,
    CSpatialHashTable&);
template void UpdateSpatialHashTable<TimeStep::StageStart>(
    ecs::Included<TagUsePointCloudContact>,
    CColliderPointCloudDiscretization const&,
    CFinalDisplacementRef<TimeStep::StageStart> const&,
    CSpatialHashTable&);

// Stable counting sort of `items` by `key(item)` in [0, numKeys), with numKeys at most kMaxKeys:
// calls `place(index, item)` on each item, in input order, with its index in the sorted order.
template <int kMaxKeys, typename T, typename KeyFunction, typename PlaceFunction>
static void StableCountingSort(
    Span<T const> items,
    int numKeys,
    KeyFunction const& key,
    PlaceFunction const& place) {
  MOCHI_ASSERT_VERBOSE(numKeys > 0 && numKeys <= kMaxKeys, "Invalid number of keys.");

  // Entry k + 1 counts the items of key k, so the prefix sum makes entry k the first output slot of
  // key k.
  std::array<int, kMaxKeys + 1> keyBeginsStorage MOCHI_NO_INIT;
  auto const keyBegins = MakeSpan(keyBeginsStorage).subspan(0, numKeys + 1);
  Fill(keyBegins, 0);
  for (T const& item : items) {
    MOCHI_ASSERT_VERBOSE(key(item) >= 0 && key(item) < numKeys, "Sort key out of range.");
    ++keyBegins[key(item) + 1];
  }
  std::partial_sum(keyBegins.begin(), keyBegins.end(), keyBegins.begin());
  for (T const& item : items) {
    place(keyBegins[key(item)]++, item);
  }
}

template <bool kSelfContact, typename ColliderDiscretizationT>
static void ComputePointCloudContactIndicesImpl(
    PointCloudColliderParams const& pointCloudColliderParams,
    ColliderDiscretizationT const& colliderDisc,
    TransformRT const& worldFromCollider,
    CollidingPointCloudDiscretization const& collidingDiscretization,
    Span<Real3 const> collidingPointPositions,
    Span<int const> collidingPointSampleIndices,
    TransformRT const& worldFromColliding,
    SpatialHashTable const& colliderHashTable,
    real contactThreshold,
    DynamicArray<int>& outPointIndices,
    DynamicArray<int>& outColliderPointIndices) {
  MOCHI_ASSERT_VERBOSE(
      colliderHashTable.GetNumPoints() == colliderDisc.GetNumQuadPoints(),
      "Point-cloud collider hash table must be populated before collision queries.");

  int const numCollidingPoints = isize(collidingPointPositions);

  struct ContactPair {
    int collidingPointIndex;
    int colliderPointIndex;
  };
  // The colliding points are processed in ranges of kPointCloudCollidingPointsPerRange points.
  // (The contact and exclusion ranges below are distances.)
  int constexpr kMaxStackAllocatedRanges = 256;
  int const numRanges = (numCollidingPoints + kPointCloudCollidingPointsPerRange - 1) /
      kPointCloudCollidingPointsPerRange;
  MOCHI_FILO_STACK_ALLOCATOR(
      allocator, kMaxStackAllocatedRanges * sizeof(DynamicArray<ContactPair>));
  DynamicArray<DynamicArray<ContactPair>> contactPairsPerRange(numRanges, &allocator);

  real const contactRange = pointCloudColliderParams.radius + contactThreshold;
  [[maybe_unused]] real const cellSize = colliderHashTable.GetCellSize();
  MOCHI_ASSERT_VERBOSE(
      cellSize >= contactRange || NearEqualRel(cellSize, contactRange),
      "Point-cloud spatial hash cell size must cover the contact range.");
  real const contactRangeSquared = Sqr(contactRange);
  real const selfContactExclusionRangeSquared =
      Sqr(pointCloudColliderParams.radius * pointCloudColliderParams.selfContactExclusionRatio +
          contactThreshold);
  Aabb const queryBounds = ExpandShape(colliderHashTable.GetOccupiedPointBounds(), contactRange);

  [[maybe_unused]] VMatrix4x4r colliderFromCollidingT MOCHI_NO_INIT;
  if constexpr (kSelfContact) {
    MOCHI_ASSERT_VERBOSE(
        NearEqual(worldFromCollider, worldFromColliding),
        "Self-contact requires matching collider and colliding transforms.");
  } else {
    // Transformation from colliding local coordinates to collider local coordinates.
    TransformRT const colliderFromColliding = Invert(worldFromCollider) * worldFromColliding;
    colliderFromCollidingT = ToVMatrix4x4Transpose(colliderFromColliding);
  }

  // A colliding point's candidates are the collider points the hash table returns near it, before
  // the exclusion and distance tests. Their current positions are the ones the hash table was
  // filled with. A collider point can be a candidate of many colliding points, so for self-contact,
  // its reference (zero-displacement) position is computed once per call.
  Span<Real3 const> const colliderPointPositions = colliderHashTable.GetPointPositions();
  DynamicArray<Real3> colliderPointReferencePositions;
  if constexpr (kSelfContact) {
    int const numColliderPoints = colliderDisc.GetNumQuadPoints();
    colliderPointReferencePositions.resize_noinit(numColliderPoints);
    for (int colliderPointIndex = 0; colliderPointIndex < numColliderPoints; ++colliderPointIndex) {
      colliderPointReferencePositions[colliderPointIndex] =
          colliderDisc.femElements[colliderPointIndex / ColliderDiscretizationT::kNumQuads]
              .mapEvaluated[colliderPointIndex % ColliderDiscretizationT::kNumQuads];
    }
  }

  // Each range writes to a distinct output buffer. All shared inputs are read-only.
  ParallelForN("PointCloudCollisionDetection", numRanges, 1, [&](int rangeIndex) {
    int const begin = rangeIndex * kPointCloudCollidingPointsPerRange;
    int const end = Min(begin + kPointCloudCollidingPointsPerRange, numCollidingPoints);

    using V = Simd<real>;
    using I = std::conditional_t<sizeof(real) == 8, int64_t, int>; // Same size as real
    using VI = Simd<I, V::kSize>;
    using V3 = NdArray<V, kSpaceDim3>;
    static_assert(V::kIsSupported && VI::kIsSupported);
    V const laneIndices = StaticCast<V>(Sequence<VI>());

    // Query points: the range's colliding points inside the query bounds. Each vector of colliding
    // points is moved to the collider frame and tested against the bounds. If a point is inside,
    // the vector stores its points' positions and hash bins at their offsets in the range, and
    // appends the offsets of the points inside.
    V3 const queryBoundsMin = BroadcastEach<V>(queryBounds.GetMin());
    V3 const queryBoundsMax = BroadcastEach<V>(queryBounds.GetMax());
    [[maybe_unused]] NdArray<V, kSpaceDim3, kSpaceDim3> rotationT MOCHI_NO_INIT;
    [[maybe_unused]] V3 translation MOCHI_NO_INIT;
    if constexpr (!kSelfContact) {
      rotationT = Broadcast3x3<V>(colliderFromCollidingT);
      translation = Broadcast3<V>(colliderFromCollidingT[3]);
    }

    // A whole vector is stored at each offset, and the offsets append whole vectors too.
    static_assert(kPointCloudCollidingPointsPerRange % V::kSize == 0);
    real positionsByOffset[kSpaceDim3][kPointCloudCollidingPointsPerRange] MOCHI_NO_INIT;
    int binsByOffset[kPointCloudCollidingPointsPerRange] MOCHI_NO_INIT;
    I queryPointOffsets[kPointCloudCollidingPointsPerRange] MOCHI_NO_INIT;
    Span<real const> const collidingPointCoordinates = Flatten(collidingPointPositions);
    int numQueryPoints = 0;
    for (int first = begin; first < end; first += V::kSize) {
      // In the range's last vector, the lanes past its end repeat its last point, and are masked
      // out.
      V3 collidingPositions MOCHI_NO_INIT;
      if (first + V::kSize <= end) {
        LoadTransposed(
            &collidingPointCoordinates[static_cast<size_t>(first) * kSpaceDim3],
            collidingPositions);
      } else {
        NdArray<real, V::kSize, kSpaceDim3> lastPoints MOCHI_NO_INIT;
        for (int lane = 0; lane < V::kSize; ++lane) {
          lastPoints[lane] = collidingPointPositions[Min(first + lane, end - 1)];
        }
        LoadTransposed(&lastPoints[0][0], collidingPositions);
      }

      // Coordinate d of the points in the collider frame.
      auto const toColliderFrame = [&](int d) MOCHI_FORCE_INLINE_LAMBDA {
        if constexpr (kSelfContact) {
          return collidingPositions[d];
        } else {
          return collidingPositions[0] * rotationT[0][d] + collidingPositions[1] * rotationT[1][d] +
              collidingPositions[2] * rotationT[2][d] + translation[d];
        }
      };
      V3 positions MOCHI_NO_INIT;
      auto const isInside = [&](int d) MOCHI_FORCE_INLINE_LAMBDA {
        return (positions[d] >= queryBoundsMin[d]) & (positions[d] <= queryBoundsMax[d]);
      };

      // Against another actor, most vectors have no point inside the bounds: testing x and y first
      // skips z for them.
      positions[0] = toColliderFrame(0);
      positions[1] = toColliderFrame(1);
      V isQueryPoint = isInside(0) & isInside(1);
      if (!AnyTrue(isQueryPoint)) {
        continue;
      }

      positions[2] = toColliderFrame(2);
      isQueryPoint &= isInside(2);
      if (first + V::kSize > end) {
        isQueryPoint &= laneIndices < Broadcast<V>(static_cast<real>(end - first));
      }
      if (!AnyTrue(isQueryPoint)) {
        continue;
      }

      // The lanes outside the bounds take zero, because their positions may not convert to cells.
      V3 const insidePositions = {
          Select(isQueryPoint, positions[0], SimdZero<V>()),
          Select(isQueryPoint, positions[1], SimdZero<V>()),
          Select(isQueryPoint, positions[2], SimdZero<V>())};
      int const offset = first - begin;
      for (int d = 0; d < kSpaceDim3; ++d) {
        Store(&positionsByOffset[d][offset], positions[d]);
      }
      colliderHashTable.GetBinIndices(insidePositions, &binsByOffset[offset]);

      numQueryPoints += StoreSelected(
          &queryPointOffsets[numQueryPoints], isQueryPoint, Sequence<VI>() + Broadcast<VI>(offset));
    }

    // Against another actor, a range often has no point inside the query bounds, and so no pairs:
    // skip the rest, whose padding copies the first query point, and whose bin sort zero-fills and
    // prefix-sums kPointCloudCollidingPointsPerRange + 1 counters even without points.
    if (numQueryPoints == 0) {
      return;
    }

    // The points of one bin share their candidates, in the same order (see IteratePointsNearBin).
    // Grouping the points by bin lets each run of a bin's points gather its candidates once, and
    // test each against a vector of the run's points at a time. The sort key is the bin index
    // modulo kPointCloudCollidingPointsPerRange (a power of two, so a mask): bins with the same key
    // may interleave, and then split into several runs. The sort scatters the points to arrays for
    // vector loads.
    static_assert(IsPowerOfTwo(kPointCloudCollidingPointsPerRange));
    int constexpr kMaxPaddedQueryPoints = kPointCloudCollidingPointsPerRange + V::kSize - 1;
    real queryCoordinates[kSpaceDim3][kMaxPaddedQueryPoints] MOCHI_NO_INIT;
    [[maybe_unused]]
    real queryReferenceCoordinates[kSpaceDim3][kMaxPaddedQueryPoints] MOCHI_NO_INIT;
    I queryCollidingPointIndices[kMaxPaddedQueryPoints] MOCHI_NO_INIT;
    int queryBins[kMaxPaddedQueryPoints] MOCHI_NO_INIT;

    auto const storeQueryPoint = [&](int index, I offset) MOCHI_FORCE_INLINE_LAMBDA {
      for (int d = 0; d < kSpaceDim3; ++d) {
        queryCoordinates[d][index] = positionsByOffset[d][offset];
      }
      queryCollidingPointIndices[index] = begin + offset;
      queryBins[index] = binsByOffset[offset];
    };

    StableCountingSort<kPointCloudCollidingPointsPerRange>(
        Span<I const>(queryPointOffsets, numQueryPoints),
        kPointCloudCollidingPointsPerRange,
        [&](I offset) MOCHI_FORCE_INLINE_LAMBDA {
          return binsByOffset[offset] & (kPointCloudCollidingPointsPerRange - 1);
        },
        storeQueryPoint);

    // Pad the arrays with copies of a point, so that a vector load at any point stays in bounds and
    // reads a point's values.
    int const numPaddedQueryPoints = numQueryPoints + V::kSize - 1;
    for (int index = numQueryPoints; index < numPaddedQueryPoints; ++index) {
      storeQueryPoint(index, queryPointOffsets[0]);
    }

    // Look up each query point's reference position for the self-contact exclusion test below,
    // which skips pairs whose reference positions are closer than the exclusion range: neighbors on
    // the same surface or rod, not contacts. Visit dispatches through a std::visit that some
    // standard libraries don't inline, so it runs once per range rather than once per point.
    if constexpr (kSelfContact) {
      collidingDiscretization.Visit([&](auto const& collidingDisc) {
        using CollidingDiscretizationT = std::decay_t<decltype(collidingDisc)>;
        for (int index = 0; index < numPaddedQueryPoints; ++index) {
          // A caller that queries a subset of the samples maps each colliding point to its sample;
          // otherwise colliding point i is sample i.
          auto const collidingPointIndex = static_cast<int>(queryCollidingPointIndices[index]);
          int const sampleIndex = collidingPointSampleIndices.empty()
              ? collidingPointIndex
              : collidingPointSampleIndices[collidingPointIndex];
          Real3 const& referencePosition =
              collidingDisc.femElements[sampleIndex / CollidingDiscretizationT::kNumQuads]
                  .mapEvaluated[sampleIndex % CollidingDiscretizationT::kNumQuads];
          for (int d = 0; d < kSpaceDim3; ++d) {
            queryReferenceCoordinates[d][index] = referencePosition[d];
          }
        }
      });
    }

    V const contactRangeSquaredV = Broadcast<V>(contactRangeSquared);
    [[maybe_unused]] V const selfContactExclusionRangeSquaredV =
        Broadcast<V>(selfContactExclusionRangeSquared);

    DynamicArray<ContactPair> groupedContactPairs;
    DynamicArray<int> candidates;
    for (int runBegin = 0, runEnd = 0; runBegin < numQueryPoints; runBegin = runEnd) {
      int const bin = queryBins[runBegin];
      runEnd = runBegin + 1;
      while (runEnd < numQueryPoints && queryBins[runEnd] == bin) {
        ++runEnd;
      }

      candidates.clear();
      colliderHashTable.IteratePointsNearBin(
          bin, [&](int colliderPointIndex) MOCHI_FORCE_INLINE_LAMBDA {
            candidates.push_back(colliderPointIndex);
          });

      // Lanes past the run's last point are masked out.
      for (int first = runBegin; first < runEnd; first += V::kSize) {
        V const isInRun = laneIndices < Broadcast<V>(static_cast<real>(runEnd - first));
        V3 const positions = {
            Load<V>(&queryCoordinates[0][first]),
            Load<V>(&queryCoordinates[1][first]),
            Load<V>(&queryCoordinates[2][first])};
        [[maybe_unused]] V3 referencePositions MOCHI_NO_INIT;
        if constexpr (kSelfContact) {
          referencePositions = {
              Load<V>(&queryReferenceCoordinates[0][first]),
              Load<V>(&queryReferenceCoordinates[1][first]),
              Load<V>(&queryReferenceCoordinates[2][first])};
        }

        for (int const colliderPointIndex : candidates) {
          V3 const displacements =
              positions - BroadcastEach<V>(colliderPointPositions[colliderPointIndex]);
          V isPair = isInRun & (NormSqr(displacements) < contactRangeSquaredV);
          if constexpr (kSelfContact) {
            V3 const referenceDisplacements = referencePositions -
                BroadcastEach<V>(colliderPointReferencePositions[colliderPointIndex]);
            isPair &= NormSqr(referenceDisplacements) >= selfContactExclusionRangeSquaredV;
          }

          // In self-contact, few candidates pass both tests, so a vector of points without any
          // pair skips the output.
          if (!AnyTrue(isPair)) {
            continue;
          }

          I pairCollidingPointIndices[V::kSize] MOCHI_NO_INIT;
          int const numPairs = StoreSelected(
              pairCollidingPointIndices, isPair, Load<VI>(&queryCollidingPointIndices[first]));
          for (int j = 0; j < numPairs; ++j) {
            ContactPair& contactPair = groupedContactPairs.push_back();
            contactPair.collidingPointIndex = static_cast<int>(pairCollidingPointIndices[j]);
            contactPair.colliderPointIndex = colliderPointIndex;
          }
        }
      }
    }

    // Like the sort above, the pairs' sort fills and sums its counters even without pairs.
    if (groupedContactPairs.empty()) {
      return;
    }

    // Sort the pairs back into colliding-point order. A point's pairs were appended in candidate
    // order, which the stable sort keeps: the order of querying the points one by one. The keys
    // span the query points, whose offsets ascend.
    DynamicArray<ContactPair>& orderedContactPairs = contactPairsPerRange[rangeIndex];
    orderedContactPairs.resize_noinit(isize(groupedContactPairs));
    int const firstQueryPoint = begin + static_cast<int>(queryPointOffsets[0]);
    StableCountingSort<kPointCloudCollidingPointsPerRange>(
        MakeConstSpan(groupedContactPairs),
        static_cast<int>(queryPointOffsets[numQueryPoints - 1] - queryPointOffsets[0]) + 1,
        [&](ContactPair const& contactPair)
            MOCHI_FORCE_INLINE_LAMBDA { return contactPair.collidingPointIndex - firstQueryPoint; },
        [&](int index, ContactPair const& contactPair)
            MOCHI_FORCE_INLINE_LAMBDA { orderedContactPairs[index] = contactPair; });
  });

  // The ranges' pairs, in range order, come by colliding point, so a stable counting sort by
  // collider element orders them by element, then by colliding point.
  int totalContacts = 0;
  int firstColliderPoint = std::numeric_limits<int>::max();
  int lastColliderPoint = std::numeric_limits<int>::min();
  for (auto const& contactPairs : contactPairsPerRange) {
    totalContacts += isize(contactPairs);
    for (auto const& contactPair : contactPairs) {
      firstColliderPoint = Min(firstColliderPoint, contactPair.colliderPointIndex);
      lastColliderPoint = Max(lastColliderPoint, contactPair.colliderPointIndex);
    }
  }
  outPointIndices.resize_noinit(totalContacts);
  outColliderPointIndices.resize_noinit(totalContacts);

  if (totalContacts == 0) {
    return;
  }

  auto const elementOf = [](int colliderPointIndex) MOCHI_FORCE_INLINE_LAMBDA {
    return colliderPointIndex / ColliderDiscretizationT::kNumQuads;
  };

  int const firstElement = elementOf(firstColliderPoint);
  int const lastElement = elementOf(lastColliderPoint);

  auto const forEachPair = [&](auto const& visit) MOCHI_FORCE_INLINE_LAMBDA {
    for (auto const& contactPairs : contactPairsPerRange) {
      for (auto const& contactPair : contactPairs) {
        visit(contactPair);
      }
    }
  };

  auto const writePair = [&](int contactIndex,
                             ContactPair const& contactPair) MOCHI_FORCE_INLINE_LAMBDA {
    outPointIndices[contactIndex] = contactPair.collidingPointIndex;
    outColliderPointIndices[contactIndex] = contactPair.colliderPointIndex;
  };

  // The pairs of a single element are already in order.
  if (firstElement == lastElement) {
    int contactIndex = 0;
    forEachPair([&](ContactPair const& contactPair)
                    MOCHI_FORCE_INLINE_LAMBDA { writePair(contactIndex++, contactPair); });
    return;
  }

  MOCHI_FILO_STACK_ALLOCATOR(
      elementAllocator, (kPointCloudMaxStackAllocatedElements + 1) * sizeof(int));

  // A pass is a stable counting sort, by digit(pair), of the pairs that visitPairs visits: entry
  // d + 1 counts the pairs of digit d, so the prefix sum makes entry d the first slot of digit d.
  // place(slot, pair) receives each pair, in visiting order, with its slot.
  DynamicArray<int> digitBegins(&elementAllocator);
  auto const sortPass =
      [&](auto const& visitPairs, auto const& digit, auto const& place) MOCHI_FORCE_INLINE_LAMBDA {
        Fill(MakeSpan(digitBegins), 0);
        visitPairs([&](ContactPair const& contactPair) MOCHI_FORCE_INLINE_LAMBDA {
          MOCHI_ASSERT_VERBOSE(
              digit(contactPair) >= 0 && digit(contactPair) + 1 < isize(digitBegins),
              "Sort digit outside the counters.");
          ++digitBegins[digit(contactPair) + 1];
        });
        std::partial_sum(digitBegins.begin(), digitBegins.end(), digitBegins.begin());
        visitPairs([&](ContactPair const& contactPair) MOCHI_FORCE_INLINE_LAMBDA {
          place(digitBegins[digit(contactPair)]++, contactPair);
        });
      };

  auto const elementOffset = [&](ContactPair const& contactPair) MOCHI_FORCE_INLINE_LAMBDA {
    return elementOf(contactPair.colliderPointIndex) - firstElement;
  };

  // One pass, with a counter per element, takes spans of up to kPointCloudMaxStackAllocatedElements
  // elements, whose counters fit on the stack, and spans of no more elements than pairs, where it
  // costs O(pairs) like two passes, without the second pass and its pair buffer.
  int const elementSpan = lastElement - firstElement + 1;
  if (elementSpan <= Max(kPointCloudMaxStackAllocatedElements, totalContacts)) {
    digitBegins.resize_noinit(elementSpan + 1);
    sortPass(forEachPair, elementOffset, writePair);
    return;
  }

  // Wider spans take two passes, by the low and then the high half of the element offset's bits,
  // with O(√span) counters: as kPointCloudMaxStackAllocatedElements is a power of two, they fit on
  // the stack for spans of up to its square.
  static_assert(IsPowerOfTwo(kPointCloudMaxStackAllocatedElements));
  int const numLowBits = (std::bit_width(static_cast<unsigned>(elementSpan - 1)) + 1) / 2;
  digitBegins.resize_noinit((1 << numLowBits) + 1);
  DynamicArray<ContactPair> pairsByLowBits(&elementAllocator);
  pairsByLowBits.resize_noinit(totalContacts);
  sortPass(
      forEachPair,
      [&](ContactPair const& contactPair) MOCHI_FORCE_INLINE_LAMBDA {
        return elementOffset(contactPair) & ((1 << numLowBits) - 1);
      },
      [&](int index, ContactPair const& contactPair)
          MOCHI_FORCE_INLINE_LAMBDA { pairsByLowBits[index] = contactPair; });
  sortPass(
      [&](auto const& visit) MOCHI_FORCE_INLINE_LAMBDA {
        for (ContactPair const& contactPair : pairsByLowBits) {
          visit(contactPair);
        }
      },
      [&](ContactPair const& contactPair)
          MOCHI_FORCE_INLINE_LAMBDA { return elementOffset(contactPair) >> numLowBits; },
      writePair);
}

void ComputePointCloudContactIndices(
    PointCloudColliderParams const& pointCloudColliderParams,
    CColliderPointCloudDiscretization const& colliderDiscretization,
    TransformRT const& worldFromCollider,
    CollidingPointCloudDiscretization const& collidingDiscretization,
    bool selfContact,
    Span<Real3 const> collidingPointPositions,
    Span<int const> collidingPointSampleIndices,
    TransformRT const& worldFromColliding,
    SpatialHashTable const& colliderHashTable,
    real contactThreshold,
    DynamicArray<int>& outPointIndices,
    DynamicArray<int>& outColliderPointIndices) {
  MOCHI_PROFILE_SCOPE();
  colliderDiscretization.VisitCollider([&](auto const& colliderDisc) {
    if (selfContact) {
      ComputePointCloudContactIndicesImpl</*kSelfContact*/ true>(
          pointCloudColliderParams,
          colliderDisc,
          worldFromCollider,
          collidingDiscretization,
          collidingPointPositions,
          collidingPointSampleIndices,
          worldFromColliding,
          colliderHashTable,
          contactThreshold,
          outPointIndices,
          outColliderPointIndices);
    } else {
      ComputePointCloudContactIndicesImpl</*kSelfContact*/ false>(
          pointCloudColliderParams,
          colliderDisc,
          worldFromCollider,
          collidingDiscretization,
          collidingPointPositions,
          collidingPointSampleIndices,
          worldFromColliding,
          colliderHashTable,
          contactThreshold,
          outPointIndices,
          outColliderPointIndices);
    }
  });
}

void ComputePointCloudContactDetectionFields(
    CColliderPointCloudDiscretization const& colliderDiscretization,
    ColumnVectorView<real const> colliderDisplacements,
    TransformRT const& worldFromCollider,
    Span<Real3 const> collidingPointPositions,
    TransformRT const& worldFromColliding,
    Span<int const> pointIndices,
    Span<int const> colliderPointIndices,
    real radius,
    DynamicArray<Real3>& outPosColliding,
    SdfInfo* outSdfInfo,
    int* outNdofs,
    DynamicArray<real>* outColliderIntegrationWeights,
    DynamicArray<VMatrix3x3r>* outJacColliderFromWorld,
    DynamicArray<ColliderJacDofs>* outJacWorldFromDofs) {
  MOCHI_PROFILE_SCOPE();
  int const totalContacts = isize(pointIndices);
  if (totalContacts == 0) {
    return;
  }

  int const dofsPerNode = colliderDiscretization.dofsPerNode;
  MOCHI_ASSERT_VERBOSE(
      dofsPerNode > 0,
      "CColliderPointCloudDiscretization::dofsPerNode was not set (zero sentinel)");
  colliderDiscretization.VisitCollider([&](auto const& disc) {
    using DiscretizationT = std::decay_t<decltype(disc)>;
    static_assert(DiscretizationT::kSpaceDim == kSpaceDim3, "Invalid spatial dimension");
    int constexpr kNumEleNodes = DiscretizationT::kNumEleNodes;

    // Each collider point has kNumEleNodes * kSpaceDim3 spatial DoFs.
    if (outNdofs != nullptr) {
      *outNdofs = kSpaceDim3 * kNumEleNodes;
    }

    int const numElements = isize(disc.femElements);
    if (numElements == 0) MOCHI_UNLIKELY {
      return;
    }

    // Populate collider integration weights from element quadrature weights.
    if (outColliderIntegrationWeights != nullptr) {
      outColliderIntegrationWeights->resize_noinit(totalContacts);
      for (int contactIndex = 0; contactIndex < totalContacts; ++contactIndex) {
        int const cpIndex = colliderPointIndices[contactIndex];
        int const elementIndex = cpIndex / DiscretizationT::kNumQuads;
        int const localQuadIndex = cpIndex % DiscretizationT::kNumQuads;
        (*outColliderIntegrationWeights)[contactIndex] =
            disc.femElements[elementIndex].quadWeights[localQuadIndex];
      }
    }

    // Transformation from colliding local coordinates to collider local coordinates.
    VMatrix4x4r const colliderFromCollidingT =
        ToVMatrix4x4Transpose(Invert(worldFromCollider) * worldFromColliding);
    VMatrix3x3r const colliderRotT = ToVMatrix3x3Transpose(worldFromCollider.GetRotation());

    outPosColliding.resize_noinit(totalContacts);
    if (outSdfInfo != nullptr) {
      outSdfInfo->resize_noinit(totalContacts);
    }
    if (outJacWorldFromDofs != nullptr) {
      outJacWorldFromDofs->resize_noinit(totalContacts);
    }
    if (outJacColliderFromWorld != nullptr) {
      outJacColliderFromWorld->resize_noinit(1);
      (*outJacColliderFromWorld)[0] = colliderRotT;
    }

    int constexpr kMinPerTask = 256;
    ParallelForN(
        "PointCloudContactDetectionFields", totalContacts, kMinPerTask, [&](int contactIndex) {
          int const collidingPointIndex = pointIndices[contactIndex];
          int const cpIndex = colliderPointIndices[contactIndex];
          int const elementIndex = cpIndex / DiscretizationT::kNumQuads;
          int const localQuadIndex = cpIndex % DiscretizationT::kNumQuads;
          auto const& element = disc.femElements[elementIndex];

          Vec4r const collidingPointPosition =
              Load<kSpaceDim3, Vec4r>(&(collidingPointPositions[collidingPointIndex][0]));

          // Interpolate collider point position from element nodes.
          Real3 const colliderPointPos = details::InterpolateColliderPointPosition<DiscretizationT>(
              element, elementIndex, localQuadIndex, colliderDisplacements, dofsPerNode);
          Vec4r const colliderPointPosition = Load<kSpaceDim3, Vec4r>(&colliderPointPos[0]);

          // Transform the colliding point to the collider's local frame.
          Vec4r const collidingPositionInCollider =
              DotVecMat4x4(ToSimdPoint(collidingPointPosition), colliderFromCollidingT) -
              colliderPointPosition;

          Store<kSpaceDim3>(&(outPosColliding[contactIndex][0]), collidingPositionInCollider);

          if (outSdfInfo != nullptr) {
            real const physicalDistance = Norm<3>(collidingPositionInCollider);
            outSdfInfo->val[contactIndex] = physicalDistance - radius;
            Vec4r sdfGrad =
                collidingPositionInCollider / (physicalDistance + std::numeric_limits<real>::min());
            Store<kSpaceDim3>(&(outSdfInfo->grad[contactIndex][0]), sdfGrad);
          }

          // Populate Jacobians weighted by basis functions.
          if (outJacWorldFromDofs != nullptr) {
            ColliderJacDofs& jacWorldFromDofs = (*outJacWorldFromDofs)[contactIndex];
            for (int k = 0; k < DiscretizationT::kNumEleNodes; ++k) {
              real const basisVal = DiscretizationT::ElementT::kBasisEvaluated[localQuadIndex][k];
              int const globalNodeIndex = element.connectivity[elementIndex][k];
              for (int d = 0; d < kSpaceDim3; ++d) {
                jacWorldFromDofs.jac[kSpaceDim3 * k + d] = basisVal * colliderRotT[d];
                jacWorldFromDofs.inds[kSpaceDim3 * k + d] = globalNodeIndex * dofsPerNode + d;
              }
            }
          }
        });
  });
}

namespace point_cloud_contact {
void InitializeOnce(entt::registry& reg) {
  ecs::RegisterComponent<CPointCloudColliderParams>(reg);
  ecs::RegisterComponent<CSpatialHashTable>(reg);
  ecs::RegisterComponent<CNodalWeights>(reg);
  ecs::RegisterComponent<CColliderPointCloudDiscretization>(reg);
  ecs::RegisterComponent<TagUsePointCloudContact>(reg);
}
} // namespace point_cloud_contact
} // namespace mochi
