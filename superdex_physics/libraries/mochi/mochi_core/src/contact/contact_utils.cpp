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

#include <mochi_core/contact/contact_utils.h>
#include <mochi_core/geometry/tetrahedral_map.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/vmatrix.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

using namespace mochi;

// Call batchFn<kBatchSize, kIsPartial>(first, numNewPoints) for each batch of a range of contact
// points. A full batch has kBatchSize points, but only the first numNewPoints count in sums: the
// next batch has the others too. So batchFn must not update its inputs in place.
//
// The points that don't fill a full batch go first: in a small batch if they fit in one, in small
// batches too if the range has no full batch, and otherwise in a full batch that overlaps the next
// one.
template <class BatchFnT>
MOCHI_FORCE_INLINE static void ForEachContactBatch(Interval<int> pointRange, BatchFnT&& batchFn) {
  int const numLeftOver = pointRange.Size() % kCollResponseBatchSize;
  bool const usesSmallBatches =
      pointRange.Size() < kCollResponseBatchSize || numLeftOver <= kCollResponseSmallBatchSize;
  int const end = pointRange.Max() + 1;
  int const fullBatchesBegin = pointRange.Min() + (usesSmallBatches ? numLeftOver : 0);

  int first = pointRange.Min();
  while (first < fullBatchesBegin) {
    int const numNewPoints = Min(fullBatchesBegin - first, kCollResponseSmallBatchSize);
    batchFn.template operator()<kCollResponseSmallBatchSize, /*kIsPartial*/ true>(
        first, numNewPoints);
    first += numNewPoints;
  }
  while (first < end) {
    // Only the first full batch may overlap the next one.
    int const numNewPoints = (end - first - 1) % kCollResponseBatchSize + 1;
    batchFn.template operator()<kCollResponseBatchSize, /*kIsPartial*/ false>(first, numNewPoints);
    first += numNewPoints;
  }
}

// Apply collider integration weights from a ContactDetectionResult to a CollisionResponseResult.
// This scales the assembled energy, force, dforce and dforceAnchor arrays by the corresponding
// collider weights. The other arrays may keep the size of an earlier assembly, so they are not
// touched.
// If colliderIntegrationWeights is empty, this function is a no-op.
static void ApplyColliderWeightsToCollisionResponse(
    ContactDetectionResult const& contactQuery,
    Interval<int> pointRange,
    bool assemEnergy,
    bool assemForce,
    bool assemDForce,
    bool assemDForceAnchor,
    CollisionResponseResult& outResponse) {
  if (contactQuery.colliderIntegrationWeights.empty()) {
    return;
  }
  for (auto s : pointRange) {
    real colliderWeight = contactQuery.colliderIntegrationWeights[s];
    if (assemEnergy) {
      outResponse.energy[s] *= colliderWeight;
    }
    if (assemForce) {
      outResponse.force[s] *= colliderWeight;
    }
    if (assemDForce) {
      outResponse.dforce[s] *= colliderWeight;
    }
    if (assemDForceAnchor) {
      outResponse.dforceAnchor[s] *= colliderWeight;
    }
  }
}

// Compute the collision response of a batch of contact points (see ForEachContactBatch) and store
// it per point. See ComputeCollisionResponseRange.
template <int kBatchSize, GradTarget kGradTarget, bool kIsPartial>
static void ComputeBatchPointResponses(
    int first,
    int numNewPoints,
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    real dtStage,
    bool assemEnergy,
    bool assemForce,
    bool assemDForce,
    bool assemDForceAnchor,
    CollisionResponseResult& outResponse,
    CollisionResponseResult* outNonPotential,
    real* outTrustMargin) {
  int const numPoints = kIsPartial ? numNewPoints : kBatchSize;
  ComputeBatchCollisionForceDForce<kBatchSize, kGradTarget, kIsPartial>(
      assemEnergy ? MakeSpan(outResponse.energy).subspan(first, numPoints) : Span<double>{},
      assemForce ? MakeSpan(outResponse.force).subspan(first, numPoints) : Span<Real3>{},
      assemDForce ? MakeSpan(outResponse.dforce).subspan(first, numPoints) : Span<VMatrix3x3r>{},
      MakeConstSpan(contactQuery.sdfInfo.val).subspan(first, numPoints),
      MakeConstSpan(contactQuery.sdfInfo.grad).subspan(first, numPoints),
      config.explicitNormals
          ? MakeConstSpan(contactQuery.sdfInfoStageStart.val).subspan(first, numPoints)
          : Span<real const>{},
      config.explicitNormals
          ? MakeConstSpan(contactQuery.sdfInfoStageStart.grad).subspan(first, numPoints)
          : Span<Real3 const>{},
      config.validCollidingNormals
          ? MakeConstSpan(contactQuery.normalColliding).subspan(first, numPoints)
          : Span<Real3 const>{},
      MakeConstSpan(contactQuery.posColliding).subspan(first, numPoints),
      MakeConstSpan(contactQuery.posCollidingStageStart).subspan(first, numPoints),
      config.elastoPlasticFriction
          ? MakeConstSpan(contactQuery.anchorOffset).subspan(first, numPoints)
          : Span<Real3 const>{},
      params,
      config,
      dtStage,
      assemEnergy,
      assemForce,
      assemDForce,
      contactQuery.isSdfGradUnitary,
      contactQuery.isNormalCollidingUnitary,
      outNonPotential ? MakeSpan(outNonPotential->energy).subspan(first, numPoints)
                      : Span<double>{},
      outNonPotential ? MakeSpan(outNonPotential->force).subspan(first, numPoints) : Span<Real3>{},
      assemDForceAnchor ? MakeSpan(outResponse.dforceAnchor).subspan(first, numPoints)
                        : Span<VSymMatrix3x3r>{},
      outTrustMargin);
}

template <GradTarget kGradTarget>
void mochi::ComputeCollisionResponseRange(
    Interval<int> pointRange,
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    real dtStage,
    bool assemEnergy,
    bool assemForce,
    bool assemDForce,
    bool assemDForceAnchor,
    CollisionResponseResult& outResponse,
    CollisionResponseResult* outNonPotential,
    real* outTrustMargin) {
  MOCHI_PROFILE_SCOPE();

  // Outputs should already be the correct size
  MOCHI_ASSERT(!assemEnergy || (outResponse.energy.size() == isize(contactQuery.sampleIndices)));
  MOCHI_ASSERT(!assemForce || (outResponse.force.size() == isize(contactQuery.sampleIndices)));
  MOCHI_ASSERT(!assemDForce || (outResponse.dforce.size() == isize(contactQuery.sampleIndices)));
  MOCHI_ASSERT(
      !assemDForceAnchor || (outResponse.dforceAnchor.size() == isize(contactQuery.sampleIndices)));
  MOCHI_ASSERT_VERBOSE(
      !outNonPotential ||
          (kGradTarget == GradTarget::Current &&
           HasNonPotentialTerms(params, config.validCollidingNormals) &&
           outNonPotential != &outResponse &&
           isize(outNonPotential->energy) == isize(contactQuery.sampleIndices) &&
           isize(outNonPotential->force) == isize(contactQuery.sampleIndices)),
      "The non-potential response requires GradTarget::Current, non-potential terms and its own "
      "storage of the size of the contact points.");

  MOCHI_ASSERT_VERBOSE(
      !config.explicitNormals ||
          contactQuery.sdfInfo.size() == contactQuery.sdfInfoStageStart.size(),
      "Explicit normals require stage-start sdf info");
  MOCHI_ASSERT_VERBOSE(
      !config.validCollidingNormals ||
          contactQuery.sdfInfo.size() == contactQuery.normalColliding.size(),
      "Valid colliding normals require normalColliding");
  MOCHI_ASSERT_VERBOSE(
      !config.elastoPlasticFriction ||
          contactQuery.anchorOffset.size() == contactQuery.sampleIndices.size(),
      "Elasto-plastic friction requires anchor offsets");

  // Compute the contact response of all contact samples, in batches to improve performance.
  ForEachContactBatch(
      pointRange,
      [&]<int kBatchSize, bool kIsPartial>(int first, int numNewPoints) MOCHI_FORCE_INLINE_LAMBDA {
        ComputeBatchPointResponses<kBatchSize, kGradTarget, kIsPartial>(
            first,
            numNewPoints,
            contactQuery,
            params,
            config,
            dtStage,
            assemEnergy,
            assemForce,
            assemDForce,
            assemDForceAnchor,
            outResponse,
            outNonPotential,
            outTrustMargin);
      });

  // Apply collider integration weights (e.g., for shell/shell contact).
  ApplyColliderWeightsToCollisionResponse(
      contactQuery,
      pointRange,
      assemEnergy,
      assemForce,
      assemDForce,
      assemDForceAnchor,
      outResponse);
  if (outNonPotential) {
    ApplyColliderWeightsToCollisionResponse(
        contactQuery,
        pointRange,
        /*assemEnergy*/ true,
        /*assemForce*/ true,
        /*assemDForce*/ false,
        /*assemDForceAnchor*/ false,
        *outNonPotential);
  }
}

#define MOCHI_SPECIALIZE_COMPUTE_COLLISION_RESPONSE_RANGE(kGradTarget) \
  template void mochi::ComputeCollisionResponseRange<kGradTarget>(     \
      Interval<int>,                                                   \
      ContactDetectionResult const&,                                   \
      ContactParams const&,                                            \
      ContactEvalConfig const&,                                        \
      real,                                                            \
      bool,                                                            \
      bool,                                                            \
      bool,                                                            \
      bool,                                                            \
      CollisionResponseResult&,                                        \
      CollisionResponseResult*,                                        \
      real*);
MOCHI_SPECIALIZE_COMPUTE_COLLISION_RESPONSE_RANGE(GradTarget::Current);
MOCHI_SPECIALIZE_COMPUTE_COLLISION_RESPONSE_RANGE(GradTarget::Previous);
#undef MOCHI_SPECIALIZE_COMPUTE_COLLISION_RESPONSE_RANGE

// Updates a value per contact, its anchor offset or the adjoint of it, in place. Calls
// batchFn<kBatchSize, kIsPartial>(first, outValues, values, inputs...) for each batch, after
// checking that the contacts have the data it reads. The inputs are the arguments of
// ComputeBatchAnchorDisplacement after the anchor offsets, for the batch.
template <class BatchFnT>
static void AdvanceAnchorBatches(
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    Span<Real3> inOutValues,
    BatchFnT&& batchFn) {
  int const numContacts = isize(contactQuery.sampleIndices);
  MOCHI_ASSERT_VERBOSE(isize(inOutValues) == numContacts);
  MOCHI_ASSERT_VERBOSE(
      config.elastoPlasticFriction && isize(contactQuery.anchorOffset) == numContacts,
      "Anchors advance only with elasto-plastic friction, which requires anchor offsets.");
  MOCHI_ASSERT_VERBOSE(
      !config.explicitNormals || isize(contactQuery.sdfInfoStageStart.grad) == numContacts,
      "Explicit normals require stage-start SDF info.");
  MOCHI_ASSERT_VERBOSE(
      !config.validCollidingNormals || isize(contactQuery.normalColliding) == numContacts,
      "Valid colliding normals require normalColliding.");

  // Takes the number of points instead of a span of values, because compilers don't propagate the
  // constant size of a span argument.
  auto const callBatch =
      [&]<int kBatchSize, bool kIsPartial>(int first, int numPoints, Real3 const* values)
          MOCHI_FORCE_INLINE_LAMBDA {
            batchFn.template operator()<kBatchSize, kIsPartial>(
                first,
                inOutValues.subspan(first, numPoints),
                Span<Real3 const>(values, numPoints),
                MakeConstSpan(contactQuery.sdfInfo.val).subspan(first, numPoints),
                MakeConstSpan(contactQuery.sdfInfo.grad).subspan(first, numPoints),
                config.explicitNormals
                    ? MakeConstSpan(contactQuery.sdfInfoStageStart.grad).subspan(first, numPoints)
                    : Span<Real3 const>{},
                config.validCollidingNormals
                    ? MakeConstSpan(contactQuery.normalColliding).subspan(first, numPoints)
                    : Span<Real3 const>{},
                MakeConstSpan(contactQuery.posColliding).subspan(first, numPoints),
                MakeConstSpan(contactQuery.posCollidingStageStart).subspan(first, numPoints),
                params,
                config,
                contactQuery.isSdfGradUnitary,
                contactQuery.isNormalCollidingUnitary);
          };

  if (numContacts < kCollResponseSmallBatchSize) {
    if (numContacts > 0) {
      callBatch.template operator()<kCollResponseSmallBatchSize, /*kIsPartial*/ true>(
          0, numContacts, inOutValues.data());
    }
    return;
  }

  // Full batches, then up to two small batches for the other contacts. The last one ends at the
  // last contact, so it may repeat contacts of the batch before it, from a copy of their values.
  //
  // Not ForEachContactBatch: its overlapping batches would read values that are already updated,
  // and its partial batches are slower than repeating contacts.
  int const lastStart = numContacts - kCollResponseSmallBatchSize;
  std::array<Real3, kCollResponseSmallBatchSize> lastValues MOCHI_NO_INIT;
  std::copy_n(&inOutValues[lastStart], kCollResponseSmallBatchSize, lastValues.data());
  int i = 0;
  for (; i <= numContacts - kCollResponseBatchSize; i += kCollResponseBatchSize) {
    callBatch.template operator()<kCollResponseBatchSize, /*kIsPartial*/ false>(
        i, kCollResponseBatchSize, &inOutValues[i]);
  }
  for (; i < numContacts; i += kCollResponseSmallBatchSize) {
    int const first = Min(i, lastStart);
    callBatch.template operator()<kCollResponseSmallBatchSize, /*kIsPartial*/ false>(
        first,
        kCollResponseSmallBatchSize,
        first == lastStart ? lastValues.data() : &inOutValues[first]);
  }
}

void mochi::AdvanceAnchorOffsets(
    ContactDetectionResult& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config) {
  MOCHI_PROFILE_SCOPE();
  contactQuery.keepsAnchor.resize_noinit(contactQuery.sampleIndices.size());
  AdvanceAnchorBatches(
      contactQuery,
      params,
      config,
      MakeSpan(contactQuery.anchorOffset),
      [&]<int kBatchSize, bool kIsPartial>(
          int first,
          Span<Real3> outAnchorOffset,
          Span<Real3 const> anchorOffset,
          auto const&... inputs) {
        ComputeBatchAnchorOffsets<kBatchSize, kIsPartial>(
            outAnchorOffset,
            MakeSpan(contactQuery.keepsAnchor).subspan(first, outAnchorOffset.size()),
            anchorOffset,
            inputs...);
      });
}

void mochi::AdvanceAnchorOffsetsVjp(
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    Span<Real3> inOutAdjoint) {
  MOCHI_PROFILE_SCOPE();
  AdvanceAnchorBatches(
      contactQuery,
      params,
      config,
      inOutAdjoint,
      [&]<int kBatchSize, bool kIsPartial>(
          int first, Span<Real3> outAdjoint, Span<Real3 const> adjoint, auto const&... inputs) {
        ComputeBatchAnchorOffsetsVjp<kBatchSize, kIsPartial>(
            outAdjoint,
            adjoint,
            MakeConstSpan(contactQuery.anchorOffset).subspan(first, adjoint.size()),
            inputs...);
      });
}

// Sum over the lanes of a batch of 3-vectors or 3x3 matrices. HSumEach reduces several lane vectors
// together, in fewer instructions than separate HSum calls.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE static Vec4r SumLanes3(BatchReal3<kBatchSize> const& v) {
  if constexpr (kHasHSumEach<BatchReal<kBatchSize>>) {
    return HSumEach(v[0], v[1], v[2], BatchReal<kBatchSize>{});
  } else {
    return {HSum(v[0]), HSum(v[1]), HSum(v[2]), 0_r};
  }
}

template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE static VMatrix3x3r SumLanes3x3(BatchReal3x3<kBatchSize> const& m) {
  return {SumLanes3<kBatchSize>(m[0]), SumLanes3<kBatchSize>(m[1]), SumLanes3<kBatchSize>(m[2])};
}

// Sum over the lanes of a batch of symmetric 3x3 matrices.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE static VMatrix3x3r SumLanesSym3x3(
    BatchSymMatrix3x3<kBatchSize> const& m) {
  if constexpr (kHasHSumEach<BatchReal<kBatchSize>>) {
    // Reducing the off-diagonal entries twice avoids the shuffles to build the rows from 6 sums.
    return SumLanes3x3<kBatchSize>(SymToFull3x3(m));
  } else {
    real const m00 = HSum(m[0]), m11 = HSum(m[1]), m22 = HSum(m[2]);
    real const m01 = HSum(m[3]), m02 = HSum(m[4]), m12 = HSum(m[5]);
    return {Vec4r{m00, m01, m02, 0_r}, Vec4r{m01, m11, m12, 0_r}, Vec4r{m02, m12, m22, 0_r}};
  }
}

// S(r) m. The columns of S(r) m are r x (the columns of m).
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE static BatchReal3x3<kBatchSize> SkewTimes(
    BatchReal3<kBatchSize> const& r,
    BatchReal3x3<kBatchSize> const& m) {
  return {r[1] * m[2] - r[2] * m[1], r[2] * m[0] - r[0] * m[2], r[0] * m[1] - r[1] * m[0]};
}

// m S(r). The rows of m S(r) are (the rows of m) x r.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE static BatchReal3x3<kBatchSize> TimesSkew(
    BatchReal3x3<kBatchSize> const& m,
    BatchReal3<kBatchSize> const& r) {
  return {Cross(m[0], r), Cross(m[1], r), Cross(m[2], r)};
}

// The same for a symmetric product. Compilers drop the entries that aren't used.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE static BatchSymMatrix3x3<kBatchSize> TimesSkewSym(
    BatchReal3x3<kBatchSize> const& m,
    BatchReal3<kBatchSize> const& r) {
  BatchReal3x3<kBatchSize> const p = TimesSkew<kBatchSize>(m, r);
  return {p[0][0], p[1][1], p[2][2], p[0][1], p[0][2], p[1][2]};
}

// Compute the collision response of a batch of contact points (see ForEachContactBatch), store its
// forces in outForce if not empty, and gather the weights of the first numNewPoints points, zero
// for the other lanes. If computeLeverArms, also compute the lever arms from 'origin' to the
// contact points at the time step of kGradTarget. If outNonPotential is not null, also compute the
// energy and force of the non-potential terms in it, and if outTrustMargin is not null, lower it to
// the minimum trust margin of the contact points.
template <int kBatchSize, GradTarget kGradTarget, bool kIsPartial>
MOCHI_FORCE_INLINE static void ComputeBatchSumsPrologue(
    int first,
    int numNewPoints,
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    real dtStage,
    Span<real const> weights,
    Vec4r const& origin,
    bool assemEnergy,
    bool assemForce,
    bool assemDForce,
    bool computeLeverArms,
    Span<Real3> outForce,
    BatchCollisionResponse<kBatchSize, kGradTarget>& outResponse,
    BatchReal<kBatchSize>& outW,
    BatchReal3<kBatchSize>& outLeverArms,
    BatchCollisionResponse<kBatchSize, kGradTarget>* outNonPotential,
    real* outTrustMargin) {
  using V = BatchReal<kBatchSize>;
  MOCHI_ASSERT_VERBOSE(
      !config.elastoPlasticFriction ||
          contactQuery.anchorOffset.size() == contactQuery.sampleIndices.size(),
      "Elasto-plastic friction requires anchor offsets.");
  int const numPoints = kIsPartial ? numNewPoints : kBatchSize;
  ComputeBatchCollisionResponse<kBatchSize, kGradTarget, kIsPartial>(
      outResponse,
      MakeConstSpan(contactQuery.sdfInfo.val).subspan(first, numPoints),
      MakeConstSpan(contactQuery.sdfInfo.grad).subspan(first, numPoints),
      config.explicitNormals
          ? MakeConstSpan(contactQuery.sdfInfoStageStart.val).subspan(first, numPoints)
          : Span<real const>{},
      config.explicitNormals
          ? MakeConstSpan(contactQuery.sdfInfoStageStart.grad).subspan(first, numPoints)
          : Span<Real3 const>{},
      config.validCollidingNormals
          ? MakeConstSpan(contactQuery.normalColliding).subspan(first, numPoints)
          : Span<Real3 const>{},
      MakeConstSpan(contactQuery.posColliding).subspan(first, numPoints),
      MakeConstSpan(contactQuery.posCollidingStageStart).subspan(first, numPoints),
      config.elastoPlasticFriction
          ? MakeConstSpan(contactQuery.anchorOffset).subspan(first, numPoints)
          : Span<Real3 const>{},
      params,
      config,
      dtStage,
      assemEnergy,
      assemForce,
      assemDForce,
      contactQuery.isSdfGradUnitary,
      contactQuery.isNormalCollidingUnitary,
      outNonPotential,
      /*outDForceAnchor*/ nullptr,
      outTrustMargin);

  if (!outForce.empty()) {
    details::StoreBatch<kBatchSize, kIsPartial>(
        outForce.subspan(first, numPoints), outResponse.force);
  }

  real sampleWeights[kBatchSize] MOCHI_NO_INIT;
  for (int i = 0; i < kBatchSize; ++i) {
    sampleWeights[i] = i < numNewPoints ? weights[contactQuery.sampleIndices[first + i]] : 0_r;
  }
  outW = Load<V>(sampleWeights);

  if (computeLeverArms) {
    auto const& positions = (kGradTarget == GradTarget::Current)
        ? contactQuery.posColliding
        : contactQuery.posCollidingStageStart;
    outLeverArms = details::LoadBatch<kBatchSize, kIsPartial>(
        MakeConstSpan(positions).subspan(first, numPoints));
    outLeverArms -= Broadcast3<V>(origin);
  }
}

// Add the lanes of a batch to lane sums with the same number of lanes, or half of them.
template <class SumT, class BatchT>
MOCHI_FORCE_INLINE static void AddLanes(SumT& outSum, BatchT const& batch) {
  if constexpr (!IsSimd<SumT>) {
    static_assert(SumT::size() == BatchT::size());
    // Expanded at compile time: some compilers (e.g. MSVC) don't unroll a loop, and copy the batch
    // to memory for it.
    [&]<size_t... i>(std::index_sequence<i...>) MOCHI_FORCE_INLINE_LAMBDA {
      (AddLanes(outSum[i], batch[i]), ...);
    }(std::make_index_sequence<SumT::size()>{});
  } else if constexpr (BatchT::kSize == SumT::kSize) {
    outSum += batch;
  } else {
    static_assert(BatchT::kSize == 2 * SumT::kSize);
    outSum += GetHalf<0>(batch) + GetHalf<1>(batch);
  }
}

namespace {

// Partial RigidContactSums of a range of contact points, one per SIMD lane. The lane sums are
// carried across all the batches of the range and reduced over the lanes once at the end. This is
// cheap because a rigid slice has a single pair, so the lane sums have a fixed size (~2 KB for 8
// double lanes) that stays in L1, and their zeroing and final reduction are amortized over all the
// batches. See AddBatchSkinnedContactSums for the skinned case.
//
// TODO: Explore selecting the force derivatives at compile time (a kDForce template parameter), so
// that the residual path carries no derivative sums. See D122431619.
struct RigidContactLaneSums {
  static constexpr int kNumLanes = Simd<real>::kSize;

  BatchDouble<kNumLanes> energy = {};
  BatchReal3<kNumLanes> force = {};
  BatchReal3<kNumLanes> torque = {};
  BatchSymMatrix3x3<kNumLanes> dForce;
  BatchReal3x3<kNumLanes> skewDForce;
  BatchSymMatrix3x3<kNumLanes> skewDForceSkew;

  // Zero the derivatives only if requested. Declare instances MOCHI_NO_INIT, otherwise the build
  // may zero them anyway. Zeroing the energy, force and torque unconditionally is cheaper than
  // branching on their flags.
  explicit RigidContactLaneSums(bool assemDForce) {
    if (assemDForce) {
      dForce = {};
      skewDForce = {};
      skewDForceSkew = {};
    }
  }

  // Add the requested quantities of the collision response of a batch of contact points, with
  // weights w and lever arms s.
  template <int kBatchSize, GradTarget kGradTarget>
  MOCHI_FORCE_INLINE void Add(
      BatchCollisionResponse<kBatchSize, kGradTarget> const& response,
      BatchReal<kBatchSize> const& w,
      BatchReal3<kBatchSize> const& s,
      bool assemEnergy,
      bool assemForce,
      bool assemDForce) {
    if (assemEnergy) {
      AddLanes(energy, StaticCast<BatchDouble<kBatchSize>>(w) * response.energy);
    }
    if (assemForce) {
      BatchReal3<kBatchSize> const wf = w * response.force;
      AddLanes(force, wf);
      AddLanes(torque, Cross(s, wf));
    }
    MOCHI_ASSERT_VERBOSE(
        kGradTarget == GradTarget::Current || !assemDForce,
        "The force derivative sums only support GradTarget::Current.");
    if constexpr (kGradTarget == GradTarget::Current) {
      if (assemDForce) {
        BatchSymMatrix3x3<kBatchSize> const wd = w * response.dForce;
        BatchReal3x3<kBatchSize> const sd = SkewTimes<kBatchSize>(s, SymToFull3x3(wd));
        AddLanes(dForce, wd);
        AddLanes(skewDForce, sd);
        AddLanes(skewDForceSkew, TimesSkewSym<kBatchSize>(sd, s));
      }
    }
  }

  // Add the sums over the lanes of the requested quantities to outSums.
  void AddTo(RigidContactSums& outSums, bool assemEnergy, bool assemForce, bool assemDForce) const {
    if (assemEnergy) {
      outSums.energy += HSum(energy);
    }
    if (assemForce) {
      outSums.force += SumLanes3<kNumLanes>(force);
      outSums.torque += SumLanes3<kNumLanes>(torque);
    }
    if (assemDForce) {
      outSums.dForce += SumLanesSym3x3<kNumLanes>(dForce);
      outSums.skewDForce += SumLanes3x3<kNumLanes>(skewDForce);
      outSums.skewDForceSkew += SumLanesSym3x3<kNumLanes>(skewDForceSkew);
    }
  }
};

} // namespace

// Add the collision response of a batch of contact points (see ForEachContactBatch) to outLaneSums,
// and store its forces in outForce if not empty. If outNonPotentialLaneSums is not null, also add
// the energy, force and torque of its non-potential terms to it. If outTrustMargin is not null,
// also lower it to the minimum trust margin of the batch. See ComputeRigidContactSums.
template <int kBatchSize, GradTarget kGradTarget, bool kIsPartial>
static void AddBatchRigidContactSums(
    int first,
    int numNewPoints,
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    real dtStage,
    Span<real const> weights,
    Vec4r const& origin,
    bool assemEnergy,
    bool assemForce,
    bool assemDForce,
    Span<Real3> outForce,
    RigidContactLaneSums& outLaneSums,
    RigidContactLaneSums* outNonPotentialLaneSums,
    real* outTrustMargin) {
  BatchCollisionResponse<kBatchSize, kGradTarget> response MOCHI_NO_INIT;
  BatchCollisionResponse<kBatchSize, kGradTarget> nonPotential MOCHI_NO_INIT;
  BatchReal<kBatchSize> w MOCHI_NO_INIT;
  BatchReal3<kBatchSize> leverArms MOCHI_NO_INIT;
  ComputeBatchSumsPrologue<kBatchSize, kGradTarget, kIsPartial>(
      first,
      numNewPoints,
      contactQuery,
      params,
      config,
      dtStage,
      weights,
      origin,
      assemEnergy,
      assemForce,
      assemDForce,
      /*computeLeverArms*/ assemForce || assemDForce || outNonPotentialLaneSums,
      outForce,
      response,
      w,
      leverArms,
      outNonPotentialLaneSums ? &nonPotential : nullptr,
      outTrustMargin);

  outLaneSums.Add(response, w, leverArms, assemEnergy, assemForce, assemDForce);
  if (outNonPotentialLaneSums) {
    outNonPotentialLaneSums->Add(
        nonPotential,
        w,
        leverArms,
        /*assemEnergy*/ true,
        /*assemForce*/ true,
        /*assemDForce*/ false);
  }
}

template <GradTarget kGradTarget>
RigidContactSums mochi::ComputeRigidContactSums(
    Interval<int> pointRange,
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    real dtStage,
    Span<real const> weights,
    Vec4r origin,
    bool assemEnergy,
    bool assemForce,
    bool assemDForce,
    Span<Real3> outForce,
    RigidContactSums* outNonPotential,
    real* outTrustMargin) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(pointRange.Valid());
  MOCHI_ASSERT_VERBOSE(
      pointRange.Min() >= 0 && pointRange.Max() < isize(contactQuery.sampleIndices));
  MOCHI_ASSERT_VERBOSE(
      !config.explicitNormals ||
          contactQuery.sdfInfo.size() == contactQuery.sdfInfoStageStart.size(),
      "Explicit normals require stage-start SDF info.");
  MOCHI_ASSERT_VERBOSE(
      !config.validCollidingNormals ||
          contactQuery.sdfInfo.size() == contactQuery.normalColliding.size(),
      "Valid colliding normals require normalColliding.");
  MOCHI_ASSERT_VERBOSE(
      outForce.empty() || (assemForce && isize(outForce) == isize(contactQuery.sampleIndices)),
      "outForce requires assemForce and must be indexed like the contact points.");
  MOCHI_ASSERT_VERBOSE(
      contactQuery.colliderIntegrationWeights.empty(),
      "Rigid contact sums do not support collider integration weights.");
  static_assert(kGradTarget == GradTarget::Current || kGradTarget == GradTarget::Previous);
  MOCHI_ASSERT_VERBOSE(
      kGradTarget == GradTarget::Current || !assemDForce,
      "The force derivative sums only support GradTarget::Current.");
  MOCHI_ASSERT_VERBOSE(
      !outNonPotential ||
          (kGradTarget == GradTarget::Current &&
           HasNonPotentialTerms(params, config.validCollidingNormals)),
      "The non-potential sums require GradTarget::Current and non-potential terms.");
  MOCHI_ASSERT_VERBOSE(
      !outTrustMargin || kGradTarget == GradTarget::Current,
      "The trust margin requires GradTarget::Current.");

  RigidContactLaneSums laneSums MOCHI_NO_INIT(assemDForce);
  RigidContactLaneSums nonPotentialLaneSums MOCHI_NO_INIT(/*assemDForce*/ false);
  ForEachContactBatch(
      pointRange,
      [&]<int kBatchSize, bool kIsPartial>(int first, int numNewPoints) MOCHI_FORCE_INLINE_LAMBDA {
        AddBatchRigidContactSums<kBatchSize, kGradTarget, kIsPartial>(
            first,
            numNewPoints,
            contactQuery,
            params,
            config,
            dtStage,
            weights,
            origin,
            assemEnergy,
            assemForce,
            assemDForce,
            outForce,
            laneSums,
            outNonPotential ? &nonPotentialLaneSums : nullptr,
            outTrustMargin);
      });

  RigidContactSums sums;
  laneSums.AddTo(sums, assemEnergy, assemForce, assemDForce);
  if (outNonPotential) {
    nonPotentialLaneSums.AddTo(
        *outNonPotential, /*assemEnergy*/ true, /*assemForce*/ true, /*assemDForce*/ false);
  }
  return sums;
}

#define MOCHI_SPECIALIZE_COMPUTE_RIGID_CONTACT_SUMS(kGradTarget)         \
  template RigidContactSums mochi::ComputeRigidContactSums<kGradTarget>( \
      Interval<int>,                                                     \
      ContactDetectionResult const&,                                     \
      ContactParams const&,                                              \
      ContactEvalConfig const&,                                          \
      real,                                                              \
      Span<real const>,                                                  \
      Vec4r,                                                             \
      bool,                                                              \
      bool,                                                              \
      bool,                                                              \
      Span<Real3>,                                                       \
      RigidContactSums*,                                                 \
      real*);
MOCHI_SPECIALIZE_COMPUTE_RIGID_CONTACT_SUMS(GradTarget::Current);
MOCHI_SPECIALIZE_COMPUTE_RIGID_CONTACT_SUMS(GradTarget::Previous);
#undef MOCHI_SPECIALIZE_COMPUTE_RIGID_CONTACT_SUMS

namespace {

// Quantities of a slice for a batch of contact points: s, r and S(r) w D in SkinnedContactSums.
template <int kBatchSize>
struct SkinnedContactBatchSlice {
  BatchReal<kBatchSize> s;
  BatchReal3<kBatchSize> r;
  BatchReal3x3<kBatchSize> skewWD;
};

} // namespace

// Gather the vectors rows[i][index], i < N, into a vector of N lanes per component.
//
// TODO: Transpose whole registers instead of 4x4 blocks. This needs a two-vector Shuffle for types
// with more than 4 lanes. See D140955233.
template <int N>
[[nodiscard]] MOCHI_FORCE_INLINE static auto GatherTransposed(Vec4r const* const* rows, int index) {
  if constexpr (N == 1) {
    return rows[0][index];
  } else if constexpr (N == 4) {
    return Transpose4x4(
        VMatrix4x4r{rows[0][index], rows[1][index], rows[2][index], rows[3][index]});
  } else {
    using V = Simd<real, N>;
    auto const a = GatherTransposed<N / 2>(rows, index);
    auto const b = GatherTransposed<N / 2>(rows + N / 2, index);
    return NdArray<V, 4>{V{a[0], b[0]}, V{a[1], b[1]}, V{a[2], b[2]}, V{a[3], b[3]}};
  }
}

// Add the sums of a batch of contact points (see ForEachContactBatch) to outSums, reducing them
// over the lanes of the batch right away. Unlike RigidContactLaneSums, lane sums are not carried
// across batches: they would need four 3x3 matrices per slice pair, i.e. O(numSlices^2) storage
// (~2.3 KB per pair for 8 double lanes), which exceeds L1 for a handful of slices. Every batch
// would read and write all of it, and zeroing and reducing it would dominate each call, since
// skinned contact pairs typically have few points. Reducing every batch keeps the state in the
// scalar sums, O(numSlices^2) but kBatchSize times smaller, at the cost of a lane reduction per
// batch. If outNonPotential is not null, also add the energy, force and torque sums of its
// non-potential terms to it. See ComputeSkinnedContactSums.
template <int kBatchSize, bool kIsPartial>
static void AddBatchSkinnedContactSums(
    int first,
    int numNewPoints,
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    real dtStage,
    Span<real const> weights,
    SkinnedContactSlices const& slices,
    bool assemEnergy,
    bool assemForce,
    bool assemDForce,
    Span<Real3> outForce,
    Allocator* filoAllocator,
    SkinnedContactSums& outSums,
    SkinnedContactSums* outNonPotential,
    real* outTrustMargin) {
  using V = BatchReal<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  GradTarget constexpr kGradTarget = GradTarget::Current;
  int const numBones = isize(slices.boneRotations);
  int const numSlices = slices.NumSlices();
  bool const hasRigidColliderSlice = slices.rigidColliderOrigin.has_value();

  BatchCollisionResponse<kBatchSize, kGradTarget> response MOCHI_NO_INIT;
  BatchCollisionResponse<kBatchSize, kGradTarget> nonPotential MOCHI_NO_INIT;
  V w MOCHI_NO_INIT;
  V3 rigidColliderLeverArms MOCHI_NO_INIT;
  ComputeBatchSumsPrologue<kBatchSize, kGradTarget, kIsPartial>(
      first,
      numNewPoints,
      contactQuery,
      params,
      config,
      dtStage,
      weights,
      slices.rigidColliderOrigin.value_or(Vec4r{}),
      assemEnergy,
      assemForce,
      assemDForce,
      /*computeLeverArms*/ hasRigidColliderSlice && (assemForce || assemDForce || outNonPotential),
      outForce,
      response,
      w,
      rigidColliderLeverArms,
      outNonPotential ? &nonPotential : nullptr,
      outTrustMargin);

  if (assemEnergy) {
    outSums.energy += HSum(StaticCast<BatchDouble<kBatchSize>>(w) * response.energy);
  }
  if (outNonPotential) {
    outNonPotential->energy += HSum(StaticCast<BatchDouble<kBatchSize>>(w) * nonPotential.energy);
  }
  if (!assemForce && !assemDForce && !outNonPotential) {
    return;
  }

  // Gather (rho, s) of each bone and compute r = M rho. The rigid-collider slice has s = 1.
  DynamicArray<SkinnedContactBatchSlice<kBatchSize>> batchSlices(filoAllocator);
  batchSlices.resize_noinit(numSlices);
  Vec4r const* samplePoints[kBatchSize] MOCHI_NO_INIT;
  for (int i = 0; i < kBatchSize; ++i) {
    // Lanes without a contact point repeat the last one, with zero weight.
    int const point = first + (kIsPartial ? Min(i, numNewPoints - 1) : i);
    int const sample = contactQuery.sampleIndices[point];
    int const offset = slices.pointOffsets[sample];
    MOCHI_ASSERT_VERBOSE(
        slices.pointOffsets[sample + 1] - offset == numBones,
        "Every sample must have one point per bone.");
    samplePoints[i] = slices.points.subspan(offset, numBones).data();
  }
  for (int j = 0; j < numBones; ++j) {
    auto const lanes = GatherTransposed<kBatchSize>(samplePoints, j);
    V3 const rho{lanes[0], lanes[1], lanes[2]};
    batchSlices[j].s = lanes[3];
    VMatrix3x3r const& m = slices.boneRotations[j];
    for (int c = 0; c < 3; ++c) {
      batchSlices[j].r[c] = m[c][0] * rho[0] + m[c][1] * rho[1] + m[c][2] * rho[2];
    }
  }
  if (hasRigidColliderSlice) {
    batchSlices[numBones].s = V{1_r};
    batchSlices[numBones].r = rigidColliderLeverArms;
  }

  if (assemForce) {
    V3 const wf = w * response.force;
    for (int a = 0; a < numSlices; ++a) {
      outSums.force[a] += SumLanes3<kBatchSize>(batchSlices[a].s * wf);
      outSums.torque[a] += SumLanes3<kBatchSize>(Cross(batchSlices[a].r, wf));
    }
  }
  if (outNonPotential) {
    V3 const wf = w * nonPotential.force;
    for (int a = 0; a < numSlices; ++a) {
      outNonPotential->force[a] += SumLanes3<kBatchSize>(batchSlices[a].s * wf);
      outNonPotential->torque[a] += SumLanes3<kBatchSize>(Cross(batchSlices[a].r, wf));
    }
  }

  if (assemDForce) {
    BatchSymMatrix3x3<kBatchSize> const wd = w * response.dForce;
    for (auto& slice : batchSlices) {
      slice.skewWD = SkewTimes<kBatchSize>(slice.r, SymToFull3x3(wd));
    }
    // dForce is symmetric for every pair, and skewDForceSkew for diagonal pairs, where skewADForce
    // equals skewBDForce.
    for (int a = 0; a < numSlices; ++a) {
      auto const& [sA, rA, hA] = batchSlices[a];
      int const aa = outSums.PairIndex(a, a);
      VMatrix3x3r const skewDForce = SumLanes3x3<kBatchSize>(sA * hA);
      outSums.dForce[aa] += SumLanesSym3x3<kBatchSize>((sA * sA) * wd);
      outSums.skewBDForce[aa] += skewDForce;
      outSums.skewADForce[aa] += skewDForce;
      outSums.skewDForceSkew[aa] += SumLanesSym3x3<kBatchSize>(TimesSkewSym<kBatchSize>(hA, rA));
      for (int b = a + 1; b < numSlices; ++b) {
        auto const& [sB, rB, hB] = batchSlices[b];
        int const ab = outSums.PairIndex(a, b);
        outSums.dForce[ab] += SumLanesSym3x3<kBatchSize>((sA * sB) * wd);
        outSums.skewBDForce[ab] += SumLanes3x3<kBatchSize>(sA * hB);
        outSums.skewADForce[ab] += SumLanes3x3<kBatchSize>(sB * hA);
        outSums.skewDForceSkew[ab] += SumLanes3x3<kBatchSize>(TimesSkew<kBatchSize>(hA, rB));
      }
    }
  }
}

SkinnedContactSums mochi::ComputeSkinnedContactSums(
    Interval<int> pointRange,
    ContactDetectionResult const& contactQuery,
    ContactParams const& params,
    ContactEvalConfig const& config,
    real dtStage,
    Span<real const> weights,
    SkinnedContactSlices const& slices,
    bool assemEnergy,
    bool assemForce,
    bool assemDForce,
    Allocator* filoAllocator,
    Span<Real3> outForce,
    SkinnedContactSums* outNonPotential,
    real* outTrustMargin) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(pointRange.Valid());
  MOCHI_ASSERT_VERBOSE(
      !outNonPotential ||
          (HasNonPotentialTerms(params, config.validCollidingNormals) &&
           outNonPotential->numSlices == slices.NumSlices() &&
           isize(outNonPotential->force) == slices.NumSlices()),
      "The non-potential sums require non-potential terms and their force arrays.");
  MOCHI_ASSERT_VERBOSE(
      pointRange.Min() >= 0 && pointRange.Max() < isize(contactQuery.sampleIndices));
  MOCHI_ASSERT_VERBOSE(
      !config.explicitNormals ||
          contactQuery.sdfInfo.size() == contactQuery.sdfInfoStageStart.size(),
      "Explicit normals require stage-start SDF info.");
  MOCHI_ASSERT_VERBOSE(
      !config.validCollidingNormals ||
          contactQuery.sdfInfo.size() == contactQuery.normalColliding.size(),
      "Valid colliding normals require normalColliding.");
  MOCHI_ASSERT_VERBOSE(
      outForce.empty() || (assemForce && isize(outForce) == isize(contactQuery.sampleIndices)),
      "outForce requires assemForce and must be indexed like the contact points.");
  MOCHI_ASSERT_VERBOSE(
      contactQuery.colliderIntegrationWeights.empty(),
      "Skinned contact sums do not support collider integration weights.");

  // Allocate the output before any temporary data, to keep the FILO order.
  SkinnedContactSums sums(slices.NumSlices(), assemForce, assemDForce, filoAllocator);

  ForEachContactBatch(
      pointRange,
      [&]<int kBatchSize, bool kIsPartial>(int first, int numNewPoints) MOCHI_FORCE_INLINE_LAMBDA {
        AddBatchSkinnedContactSums<kBatchSize, kIsPartial>(
            first,
            numNewPoints,
            contactQuery,
            params,
            config,
            dtStage,
            weights,
            slices,
            assemEnergy,
            assemForce,
            assemDForce,
            outForce,
            filoAllocator,
            sums,
            outNonPotential,
            outTrustMargin);
      });
  return sums;
}

template <typename Bv>
int MeshColliderBvh<Bv>::FindClosestFaceBruteForce(Vec4r position, real& outDistSqr) const {
  auto const& faces = _mesh->GetElementConnectivity();
  int closestFace = 0;
  outDistSqr = std::numeric_limits<real>::infinity();
  for (size_t f = 0; f < faces.size(); ++f) {
    // Get face geometry
    Int3 const& face = faces[f];
    Vec4r A = ToSimd(_nodeCoordinates[face[0]]);
    Vec4r B = ToSimd(_nodeCoordinates[face[1]]);
    Vec4r C = ToSimd(_nodeCoordinates[face[2]]);

    // NOTE: Consider the option of this function returning also position/normal
    VDistanceSignParams unused;
    real currentDist2 = Get0(VDistancePointTriangleSqr(position, A, B, C, unused));
    if (currentDist2 < outDistSqr) {
      outDistSqr = currentDist2;
      closestFace = (int)f;
    }
  }
  return closestFace;
}

template <typename Bv>
bool MeshColliderBvh<Bv>::QueryPoint(
    Vec4r position,
    ContactDetectionParams const& params,
    real& outSdf,
    Vec4r& outSdfGrad) const {
  // Find closest element to point in collider.
  // Disregard both sign and parameterization at this point - We will need to recover them
  // afterwards when testing the specific scenario we're dealing with.
  real closestDist2 = std::numeric_limits<real>::infinity();
  int closestFace = params.useAccelerationStructures
      ? _bvhTree->VFindClosest(position, &closestDist2)
      : FindClosestFaceBruteForce(position, closestDist2);

  // Now that we know the closest face, get the signed distance (squared).
  // TODO: This code is inefficient, because it calls the distance query for this triangle twice.
  Int3 const& face = _mesh->GetElementConnectivity()[closestFace];
  Vec4r A = ToSimd(_nodeCoordinates[face[0]]);
  Vec4r B = ToSimd(_nodeCoordinates[face[1]]);
  Vec4r C = ToSimd(_nodeCoordinates[face[2]]);
  auto const& halfEdges = _halfEdge.halfEdges;
  HalfEdge const& heAB = halfEdges[_halfEdge.face2half[closestFace]];
  HalfEdge const& heBC = halfEdges[heAB.next];
  HalfEdge const& heCA = halfEdges[heBC.next];
  VDistanceSignParams signParams;
  signParams.normalA = ToSimd(_nodeNormals[face[0]]);
  signParams.normalB = ToSimd(_nodeNormals[face[1]]);
  signParams.normalC = ToSimd(_nodeNormals[face[2]]);
  signParams.normalAB = ToSimd(_edgeNormals[heAB.edge]);
  signParams.normalBC = ToSimd(_edgeNormals[heBC.edge]);
  signParams.normalCA = ToSimd(_edgeNormals[heCA.edge]);
  signParams.computeSign = true;
  Vec4r par;
  [[maybe_unused]] real closestDist2_again =
      Get0(VDistancePointTriangleSqr(position, A, B, C, signParams, &par));
  MOCHI_ASSERT_VERBOSE(
      closestDist2_again == closestDist2, "This math should be deterministic to full precision");

  // Determine signed distance (negative inside the mesh). Note that the point can be outside the
  // mesh even though it is BELOW the plane of the triangle. This often happens when the closest
  // point is an edge or a node of the triangle. In those cases, VDistancePointTriangle uses the
  // pre-computed edge normal or node normal to determine whether the node is inside or outside
  // the volume which is enclosed by the mesh.
  real distance = signParams.outSign * std::sqrt(closestDist2);

  // If there is contact, add to results.
  if (distance <= params.tolerance) {
    // The gradient of the signed distance is the face normal inside the face. On an edge or a
    // vertex, it is the signed direction of the offset from the closest point, computed from the
    // feature's own vertices. Rounding perturbs the offset by about epsilon times the query point's
    // distance to those vertices, and its direction by that over the length of the offset, which
    // leaves the direction undefined at the feature. So the offset is blended towards the
    // pseudonormal that determined the sign, weighted by that perturbation against how far the
    // gradient can deviate from the pseudonormal: |n_face - n_ps| for either face of an edge, and
    // the largest over a vertex's faces, since its pseudonormal can match one of them. The sign
    // keeps the gradient within 90° of the pseudonormal, a deviation of √2, which the boundary of
    // an open mesh can reach, so boundary edges take √2 and boundary vertices at least √2. The
    // normal is then within rounding of the gradient of the feature found, the face normal on flat
    // features whose stored normals agree, and the pseudonormal where the computed offset
    // vanishes. It is continuous up to rounding wherever the exact gradient is, and across edges,
    // where it tends to the pseudonormal, but not at sharp vertices, where the perturbation shrinks
    // with the offset, so it follows the exact gradient, which has no limit there. A point on a
    // vertex gets the vertex's pseudonormal, whichever incident face the search returned, since
    // rounding can leave its barycentrics on an incident edge or inside the face.
    Vec4r const faceNormal = ToSimd(_elementNormals[closestFace]);
    Vec4r normal = faceNormal;
    int const vertex = Equal<3>(position, A) ? 0
        : Equal<3>(position, B)              ? 1
        : Equal<3>(position, C)              ? 2
                                             : -1;
    Vec4r const isPositive = par > SimdZero();
    if (vertex >= 0) {
      normal = ToSimd(_nodeNormals[face[vertex]]);
    } else if (!AllTrue<3>(isPositive)) {
      bool const bA = IsTrue<0>(isPositive);
      bool const bB = IsTrue<1>(isPositive);
      bool const bC = IsTrue<2>(isPositive);
      Vec4r pseudonormal MOCHI_NO_INIT;
      real deviation MOCHI_NO_INIT;
      Vec4r diff MOCHI_NO_INIT;
      real roundoff MOCHI_NO_INIT;
      if (int(bA) + int(bB) + int(bC) == 1) {
        int const node = face[bA ? 0 : bB ? 1 : 2];
        pseudonormal = ToSimd(_nodeNormals[node]);
        deviation = _nodeNormalDeviations[node];
        diff = position - ToSimd(_nodeCoordinates[node]);
        roundoff = std::numeric_limits<real>::epsilon() * HMax<3>(Abs(diff));
      } else {
        HalfEdge const& he = !bC ? heAB : !bA ? heBC : heCA;
        pseudonormal = ToSimd(_edgeNormals[he.edge]);
        deviation = he.pair == -1 ? kSqrt2 : Norm<3>(faceNormal - pseudonormal);
        Vec4r const v0 = !bC ? A : !bA ? B : C;
        Vec4r const v1 = !bC ? B : !bA ? C : A;
        Vec4r const edge = v1 - v0;
        Vec4r const p0 = position - v0;
        Vec4r const p1 = position - v1;
        Vec4r const nearer = NormSqr<3>(p1) < NormSqr<3>(p0) ? p1 : p0;
        diff = nearer - (Dot<3>(nearer, edge) / NormSqr<3>(edge)) * edge;
        roundoff = std::numeric_limits<real>::epsilon() * HMax<3>(Max(Abs(p0), Abs(p1)));
      }
      Vec4r const blend = (deviation * signParams.outSign) * diff + roundoff * pseudonormal;
      real const blendSqr = NormSqr<3>(blend);
      normal =
          blendSqr >= std::numeric_limits<real>::min() ? Normalize(blend, blendSqr) : pseudonormal;
    }

    // Copy result
    outSdf = distance;
    outSdfGrad = normal;
    return true;
  } else {
    return false;
  }
}

/*************************************************************************************************/

// Call LoadTransposed for a partial batch without inlining. This is a work-around for a performance
// issue with the Clang compiler. When inlined, this function changes the register allocation of the
// whole function causing a significant performance regression to the hot loop even though this
// function is called outside the hot loop.
template <class V3>
MOCHI_NO_INLINE static V3 LoadTransposedNoInline(Real3 const* points, int count) {
  V3 pt MOCHI_NO_INIT;
  LoadTransposed(&points[0][0], pt, count);
  return pt;
}

// A flush of fewer points than a batch loads the whole first batch (see ForEachBatch), where
// StoreSelected may leave the slots past the points unwritten.
template <class V, size_t kRowSize>
MOCHI_FORCE_INLINE static void ZeroFirstBatch(real (&rows)[3][kRowSize]) {
  for (auto& row : rows) {
    Store(&row[0], V::Zero());
  }
}

// Calls fn(j) for the batches [j, j + V::kSize) that cover size buffered points. Batches start at
// multiples of V::kSize, except a partial last batch, which ends at the last point and overlaps the
// previous batch, so fn must compute each point independently of its lane. With 1 to V::kSize - 1
// points, the only batch is the first one, which extends past them. The last batch reuses the loop,
// so that fn is inlined once.
template <class V, class Fn>
MOCHI_FORCE_INLINE static void ForEachBatch(size_t size, Fn const& fn) {
  size_t const fullBatchesEnd = size - size % V::kSize;
  size_t end = fullBatchesEnd > 0 ? fullBatchesEnd : size;
  size_t j = 0;
  while (true) {
    for (; j < end; j += V::kSize) {
      fn(j);
    }
    if (j >= size) {
      return;
    }

    j = size - V::kSize;
    end = size;
  }
}

/*************************************************************************************************/

// Implementation of FindPointContactsT for a plane collider. Transform the collider to the space of
// the points. Then transform active collisions to the collider's space.
template <>
void mochi::FindPointContactsT<Plane>(
    Span<Real3 const> points,
    Plane const* collider,
    ContactDetectionParams const& params,
    ContactQueryFrame const& frame,
    DynamicArray<int>& outIndices,
    DynamicArray<Real3>& outContacts,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary) {
  MOCHI_PROFILE_SCOPE();
  outIsSdfGradUnitary = true;

  // Transform collider shape to colliding space, composing in double.
  auto const& [rotation, translation] = frame.colliderFromPoints;
  auto const normal = StaticCast<Double3>(collider->GetNormal());
  // Broadcast3<V>(planeNormal) happens inside the loop to reduce register pressure.
  Vec4r const planeNormal =
      ToSimd(StaticCast<Real3>(RotateNormalized(rotation.GetConjugate(), normal)));
  auto const planeDist =
      static_cast<real>(collider->GetDistanceFromOrigin() - Dot(normal, translation));

  // Use native SIMD size except on ARM where 2x that size has been shown to improve performance.
  // Minimum size is 4 because Simd<int, N> must also be supported.
  constexpr int N = Max(4, MOCHI_ARCH_ARM_NEON ? (2 * Simd<real>::kSize) : Simd<real>::kSize);
  static_assert(Simd<real, N>::kIsSupported && Simd<int, N>::kIsSupported);
  using V = Simd<real, N>; // Empirically selected batch size
  using V3 = NdArray<V, 3>; // 3xN
  using V3x3 = NdArray<V, 3, 3>; // 3x3xN

  V3x3 const rotT = Broadcast3x3<V>(ToVMatrix3x3Transpose(rotation));
  V3 const positionsFromPointsTrans = Broadcast3<V>(frame.GetPositionsFromPointsTrans());
  real const maxDist = planeDist + params.tolerance;
  size_t const numPoints = points.size();
  auto const sequence = Sequence<Simd<int, V::kSize>>(); // {0, 1, 2, ...}

  int constexpr kBufferFlushSize = 64; // Flush the buffer when it grows to at least this size
  alignas(V) real bufPoints[3][kBufferFlushSize + V::kSize] MOCHI_NO_INIT; // {Xs, Ys, Zs}
  ZeroFirstBatch<V>(bufPoints);

  size_t iSrc = 0; // Input index
  size_t iDst = 0; // Output index
  size_t iBuf = 0; // Buffer index

  auto flush = [&]() {
    auto offset = iDst - iBuf;
    ForEachBatch<V>(iBuf, [&](size_t j) MOCHI_FORCE_INLINE_LAMBDA {
      V3 pt{Load<V>(&bufPoints[0][j]), Load<V>(&bufPoints[1][j]), Load<V>(&bufPoints[2][j])};
      StoreTransposed(
          &outContacts[offset + j][0], TransformPointsBatch(pt, rotT, positionsFromPointsTrans));
    });
    iBuf = 0;
  };

  auto process = [&](V3 const& pt, auto hitMask) {
    V sd = Dot(Broadcast3<V>(planeNormal), pt);
    V hit = sd <= maxDist;
    if constexpr (IsSimd<decltype(hitMask)>) {
      // The final call might be a partial batch. This may ignore some of the hits.
      hit &= ReinterpretCast<V>(hitMask);
    }
    if (!AnyTrue(hit)) {
      return;
    }

    sd -= planeDist;

    // Select just the points that are in contact.
    // Write indices and distances directly to the output.
    StoreSelected(&outIndices[iDst], hit, sequence + static_cast<int>(iSrc));
    iDst += StoreSelected(&outSdf.val[iDst], hit, sd);

    // Write positions to a temporary buffer
    StoreSelected(&bufPoints[0][iBuf], hit, pt[0]);
    StoreSelected(&bufPoints[1][iBuf], hit, pt[1]);
    iBuf += StoreSelected(&bufPoints[2][iBuf], hit, pt[2]);

    // Flush the batch after it grows large enough.
    if (iBuf >= kBufferFlushSize) {
      flush();
    }
  };

  // Allocate output buffers with padding at the end to allow batch writes.
  outIndices.resize_noinit(numPoints + V::kSize);
  outContacts.resize_noinit(numPoints + V::kSize);
  outSdf.resize_noinit(numPoints + V::kSize);

  // Process points V::kSize at a time
  V3 pt;
  for (; iSrc + V::kSize <= numPoints; iSrc += V::kSize) {
    LoadTransposed(&points[iSrc][0], pt);
    process(pt, false);
  }

  // Process any trailing points
  auto numRemaining = static_cast<int>(numPoints - iSrc);
  if (numRemaining) {
    pt = LoadTransposedNoInline<V3>(&points[iSrc], numRemaining);
    using I = std::conditional_t<(sizeof(real) == 4), int, int64_t>; // Integer same size as real
    using VI = Simd<I, V::kSize>;
    auto hitMask = StaticCast<VI>(sequence) < numRemaining; // Only consider numRemaining points.
    process(pt, hitMask);
  }
  flush();

  // Resize down to correct output size
  outIndices.resize(iDst);
  outContacts.resize(iDst);
  outSdf.resize(iDst);

  // sdfGrad is the same for every point.
  Fill(MakeSpan(outSdf.grad), collider->GetNormal());
}

// Implementation of FindPointContactsT for a sphere collider. Transform the collider to the space
// of the points. Then transform active collisions to the collider's space.
template <>
void mochi::FindPointContactsT<Sphere>(
    Span<Real3 const> points,
    Sphere const* collider,
    ContactDetectionParams const& params,
    ContactQueryFrame const& frame,
    DynamicArray<int>& outIndices,
    DynamicArray<Real3>& outContacts,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary) {
  MOCHI_PROFILE_SCOPE();
  outIsSdfGradUnitary = true;

  // Use native SIMD size except on ARM where 2x that size has been shown to improve performance.
  // Minimum size is 4 because Simd<int, N> must also be supported.
  constexpr int N = Max(4, MOCHI_ARCH_ARM_NEON ? (2 * Simd<real>::kSize) : Simd<real>::kSize);
  static_assert(Simd<real, N>::kIsSupported && Simd<int, N>::kIsSupported);
  using V = Simd<real, N>; // Empirically selected batch size
  using V3 = NdArray<V, 3>; // 3xN
  using V3x3 = NdArray<V, 3, 3>; // 3x3xN

  // Rotated points are translated separately to the sphere's center and to the output space, so
  // that gaps don't round at the distance from the positions' origin.
  auto const& [rotation, translation] = frame.colliderFromPoints;
  Vec4r const rayTrans =
      ToSimd(StaticCast<Real3>(translation - StaticCast<Double3>(collider->GetCenter())));
  V3x3 const rotT = Broadcast3x3<V>(ToVMatrix3x3Transpose(rotation));
  V3 const positionsFromPointsTrans = Broadcast3<V>(frame.GetPositionsFromPointsTrans());
  Vec4r const sphereCenter = rotation.GetConjugate() * -rayTrans; // In the space of the points
  real const radius = collider->GetRadius();
  real const radiusPlusToleranceSqr = SignedSqr(radius + params.tolerance);
  size_t const numPoints = points.size();
  auto const sequence = Sequence<Simd<int, V::kSize>>(); // {0, 1, 2, ...}
  real constexpr kDistanceEpsilon = 10_r * std::numeric_limits<real>::epsilon();

  int constexpr kBufferFlushSize = 64; // Flush the buffer when it grows to at least this size
  alignas(V) real bufPoints[3][kBufferFlushSize + V::kSize] MOCHI_NO_INIT; // {Xs, Ys, Zs}
  ZeroFirstBatch<V>(bufPoints);

  size_t iSrc = 0; // Input index
  size_t iDst = 0; // Output index
  size_t iBuf = 0; // Buffer index

  auto flush = [&]() {
    auto offset = iDst - iBuf;
    ForEachBatch<V>(iBuf, [&](size_t j) MOCHI_FORCE_INLINE_LAMBDA {
      V3 pt{Load<V>(&bufPoints[0][j]), Load<V>(&bufPoints[1][j]), Load<V>(&bufPoints[2][j])};
      V3 rotated = RotateVectorsBatch(pt, rotT);
      StoreTransposed(&outContacts[offset + j][0], rotated + positionsFromPointsTrans);

      V3 rayFromCenter = rotated + Broadcast3<V>(rayTrans); // Ray in the collider's axes
      V distFromCenter = Norm(rayFromCenter);
      V sd = distFromCenter - radius;
      Store(&outSdf.val[offset + j], sd);

      V3 gsd = rayFromCenter * (1_r / distFromCenter); // Normalize
      // If pt is extremely close to the center, then gsd might not be unitary.
      // In this case, we arbitrarily choose {1, 0, 0} as the gradient.
      V nearCenter = (distFromCenter < kDistanceEpsilon);
      gsd[0] = Select(nearCenter, V{1_r}, gsd[0]);
      gsd[1] = Select(nearCenter, V{0_r}, gsd[1]);
      gsd[2] = Select(nearCenter, V{0_r}, gsd[2]);
      StoreTransposed(&outSdf.grad[offset + j][0], gsd);
    });
    iBuf = 0;
  };

  auto process = [&](V3 const& pt, auto hitMask) {
    V3 rayFromCenter = pt - Broadcast3<V>(sphereCenter);
    V distSqr = NormSqr(rayFromCenter);
    V hit = (distSqr <= radiusPlusToleranceSqr);
    if constexpr (IsSimd<decltype(hitMask)>) {
      // The final call might be a partial batch. This may ignore some of the hits.
      hit &= ReinterpretCast<V>(hitMask);
    }
    if (!AnyTrue(hit)) {
      return;
    }

    // Select just the points that are in contact. Write indices directly to the output.
    iDst += StoreSelected(&outIndices[iDst], hit, sequence + static_cast<int>(iSrc));

    // Write positions to a temporary buffer
    StoreSelected(&bufPoints[0][iBuf], hit, pt[0]);
    StoreSelected(&bufPoints[1][iBuf], hit, pt[1]);
    iBuf += StoreSelected(&bufPoints[2][iBuf], hit, pt[2]);

    // Flush the batch after it grows large enough.
    if (iBuf >= kBufferFlushSize) {
      flush();
    }
  };

  // Allocate output buffers with padding at the end to allow batch writes.
  outIndices.resize_noinit(numPoints + V::kSize);
  outContacts.resize_noinit(numPoints + V::kSize);
  outSdf.resize_noinit(numPoints + V::kSize);

  // Process points V::kSize at a time
  V3 pt;
  for (; iSrc + V::kSize <= numPoints; iSrc += V::kSize) {
    LoadTransposed(&points[iSrc][0], pt);
    process(pt, false);
  }

  // Process any trailing points
  auto numRemaining = static_cast<int>(numPoints - iSrc);
  if (numRemaining) {
    pt = LoadTransposedNoInline<V3>(&points[iSrc], numRemaining);
    using I = std::conditional_t<(sizeof(real) == 4), int, int64_t>; // Integer same size as real
    using VI = Simd<I, V::kSize>;
    auto hitMask = StaticCast<VI>(sequence) < numRemaining; // Only consider numRemaining points.
    process(pt, hitMask);
  }
  flush();

  // Resize down to correct output size
  outIndices.resize(iDst);
  outContacts.resize(iDst);
  outSdf.resize(iDst);
}

// Implementation of FindPointContactsT for an OBB collider. Transform the points to the box's
// local space. Then transform active collisions to the collider's space.
template <>
void mochi::FindPointContactsT<Obb>(
    Span<Real3 const> points,
    Obb const* collider,
    ContactDetectionParams const& params,
    ContactQueryFrame const& frame,
    DynamicArray<int>& outIndices,
    DynamicArray<Real3>& outContacts,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary) {
  MOCHI_PROFILE_SCOPE();
  outIsSdfGradUnitary = true;

  // Use native SIMD size except on ARM where 2x that size has been shown to improve performance.
  // Minimum size is 4 because Simd<int, N> must also be supported.
  constexpr int N = Max(4, MOCHI_ARCH_ARM_NEON ? (2 * Simd<real>::kSize) : Simd<real>::kSize);

  using V = Simd<real, N>; // Empirically selected batch size
  using V3 = NdArray<V, 3>; // 3xN
  using V3x3 = NdArray<V, 3, 3>; // 3x3xN

  // Compute transformation to the box local space. Its translation is along the box's axes, so
  // distances from a face round at the box's half extent along that axis.
  auto const boxCenter = StaticCast<Double3>(collider->GetCenter());
  V3x3 const boxFromPointsRotT = Broadcast3x3<V>(
      Dot3x3(ToVMatrix3x3Transpose(frame.colliderFromPoints.rotation), collider->VGetRotation()));
  V3 const boxFromPointsTrans = Broadcast3<V>(StaticCast<Vec4r>(DotVecMat3x3(
      ToSimd(frame.colliderFromPoints.translation - boxCenter),
      StaticCast<VMatrix3x3d>(collider->VGetRotation()))));

  // Points are buffered rotated to the box's axes but not translated, so that output positions
  // don't round at their distance from the box's center.
  V3x3 const colliderFromBoxRotT = Broadcast3x3<V>(Transpose3x3(collider->VGetRotation()));
  V3 const positionsFromPointsTrans = Broadcast3<V>(frame.GetPositionsFromPointsTrans());

  // Tolerance used to avoid divide-by-near-zero when normalizing the gradient vector.
  auto constexpr kDistanceEpsilon = 10_r * std::numeric_limits<real>::epsilon();

  // Buffer for temporary storage of points.
  int constexpr kBufferFlushSize = 64; // Flush the buffer when it grows to at least this size
  alignas(V) real bufPoints[3][kBufferFlushSize + V::kSize] MOCHI_NO_INIT; // {Xs, Ys, Zs}
  ZeroFirstBatch<V>(bufPoints);

  // {0, 1, 2, 3, ...}
  auto const sequence = Sequence<Simd<int, N>>();

  size_t iSrc = 0; // Input index
  size_t iDst = 0; // Output index
  size_t iBuf = 0; // Buffer index

  auto flush = [&]() {
    auto offset = iDst - iBuf;
    ForEachBatch<V>(iBuf, [&](size_t j) MOCHI_FORCE_INLINE_LAMBDA {
      V3 rotated{Load<V>(&bufPoints[0][j]), Load<V>(&bufPoints[1][j]), Load<V>(&bufPoints[2][j])};
      V3 localPos = rotated + boxFromPointsTrans;

      // First, assume localPos is outside the box. Clamp it to the surface.
      V3 vHalfExt = Broadcast3<V>(collider->VGetHalfExtents());
      V3 clampPos{
          Clamp(localPos[0], -vHalfExt[0], vHalfExt[0]),
          Clamp(localPos[1], -vHalfExt[1], vHalfExt[1]),
          Clamp(localPos[2], -vHalfExt[2], vHalfExt[2])};

      // Then, find the closest face, assuming localPos is inside the box.
      V3 faceDist = vHalfExt - Abs(localPos);
      V minFaceDist = Min(faceDist[0], faceDist[1], faceDist[2]);
      V3 isClosestFace MOCHI_NO_INIT;
      isClosestFace[0] = VEqual(minFaceDist, faceDist[0]);
      isClosestFace[1] = VEqual(minFaceDist, faceDist[1]) & ~isClosestFace[0];
      isClosestFace[2] = VEqual(minFaceDist, faceDist[2]) & ~isClosestFace[0] & ~isClosestFace[1];
      // Select the unit normal of the closest face
      V3 projNormal{
          Select(isClosestFace[0], Sign(localPos[0]), V::Zero()),
          Select(isClosestFace[1], Sign(localPos[1]), V::Zero()),
          Select(isClosestFace[2], Sign(localPos[2]), V::Zero())};
      // Project position onto the closest face.
      V3 projPos{
          Select(isClosestFace[0], projNormal[0] * vHalfExt[0], localPos[0]),
          Select(isClosestFace[1], projNormal[1] * vHalfExt[1], localPos[1]),
          Select(isClosestFace[2], projNormal[2] * vHalfExt[2], localPos[2])};

      // Select the surface position from one of the above calculations.
      V isInside = (minFaceDist >= 0_r);
      V3 surfacePos{
          Select(isInside, projPos[0], clampPos[0]),
          Select(isInside, projPos[1], clampPos[1]),
          Select(isInside, projPos[2], clampPos[2])};

      // Compute signed distance
      V3 surfaceDelta = localPos - surfacePos;
      V sd = Norm(surfaceDelta);
      sd = Select(isInside, -sd, sd);
      Store(&outSdf.val[offset + j], sd);

      // Use the projected normal if the point is on or very close to the surface of the box.
      // Otherwise, use surfaceDelta to compute the normal.
      V sdInv = 1_r / sd;
      V3 normal{
          Select(sd < kDistanceEpsilon, projNormal[0], surfaceDelta[0] * sdInv),
          Select(sd < kDistanceEpsilon, projNormal[1], surfaceDelta[1] * sdInv),
          Select(sd < kDistanceEpsilon, projNormal[2], surfaceDelta[2] * sdInv)};

      // Apply the output rotation to the normal
      normal = RotateVectorsBatch(normal, colliderFromBoxRotT);
      StoreTransposed(&outSdf.grad[offset + j][0], normal);

      // Apply the output transform to the position
      V3 outPos = TransformPointsBatch(rotated, colliderFromBoxRotT, positionsFromPointsTrans);
      StoreTransposed(&outContacts[offset + j][0], outPos);
    });
    iBuf = 0;
  };

  Vec4r halfExtPlusTol = collider->VGetHalfExtents() + params.tolerance;
  auto process = [&](V3 const& pt) MOCHI_FORCE_INLINE_LAMBDA {
    // Transform to the local space of the box.
    V3 rotated = RotateVectorsBatch(pt, boxFromPointsRotT);
    V3 localPos = rotated + boxFromPointsTrans;
    // In local-space, the box is an AABB with center at the origin. Points will be included in the
    // output if they are within that AABB, after padding by the contact tolerance. Points at the
    // extreme corners may return a signed distance greater than tolerance, but that is considered
    // to be OK.
    V hit = //
        (Abs(localPos[0]) <= Get<0>(halfExtPlusTol)) & //
        (Abs(localPos[1]) <= Get<1>(halfExtPlusTol)) & //
        (Abs(localPos[2]) <= Get<2>(halfExtPlusTol));
    if (!AnyTrue(hit)) {
      return;
    }

    // Select just the points with contact. Write the corresponding indices to the output.
    iDst += StoreSelected(&outIndices[iDst], hit, sequence + static_cast<int>(iSrc));

    // Write rotated points to a temporary buffer
    StoreSelected(&bufPoints[0][iBuf], hit, rotated[0]);
    StoreSelected(&bufPoints[1][iBuf], hit, rotated[1]);
    iBuf += StoreSelected(&bufPoints[2][iBuf], hit, rotated[2]);

    // Flush the buffer after it grows large enough.
    if (iBuf >= kBufferFlushSize) {
      flush();
    }
  };

  // Allocate output buffers with padding at the end to allow batch writes.
  size_t const numPoints = points.size();
  outIndices.resize_noinit(numPoints + V::kSize);
  outContacts.resize_noinit(numPoints + V::kSize);
  outSdf.resize_noinit(numPoints + V::kSize);

  // Process points V::kSize at a time
  V3 pt;
  for (; iSrc + V::kSize <= numPoints; iSrc += V::kSize) {
    LoadTransposed(&points[iSrc][0], pt);
    process(pt);
  }

  // Process any trailing points
  auto numRemaining = static_cast<int>(numPoints - iSrc);
  if (numRemaining) {
    // Load remaining points into one last SIMD batch
    LoadTransposed(&points[iSrc][0], pt, numRemaining);
    // Fill unused points with QNaN so they fail the AABB test.
    using I = std::conditional_t<(sizeof(real) == 4), int, int64_t>;
    using VI = Simd<I, V::kSize>;
    auto mask = StaticCast<VI>(sequence) < static_cast<I>(numRemaining);
    pt[0] = Select(mask, pt[0], V{std::numeric_limits<real>::quiet_NaN()});
    pt[1] = Select(mask, pt[1], V{std::numeric_limits<real>::quiet_NaN()});
    pt[2] = Select(mask, pt[2], V{std::numeric_limits<real>::quiet_NaN()});
    process(pt);
  }
  flush();

  // Resize down to correct output size
  outIndices.resize(iDst);
  outContacts.resize(iDst);
  outSdf.resize(iDst);
}

// Implementation of FindPointContactsT for a mesh collider. Transform the points to the collider
// space. Then output active collisions in the collider's space.
template <>
void mochi::FindPointContactsT<MeshCollider>(
    Span<Real3 const> points,
    MeshCollider const* collider,
    ContactDetectionParams const& params,
    ContactQueryFrame const& frame,
    DynamicArray<int>& outIndices,
    DynamicArray<Real3>& outContacts,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(collider, "MeshCollider is null");
  MOCHI_ASSERT_VERBOSE(collider->IsInitialized(), "MeshCollider is not initialized");
  MOCHI_ASSERT_VERBOSE(outIndices.empty(), "Expected empty contact detection result.");

  // Rotated points are translated separately to the mesh's space and to the output space, so that
  // gaps don't depend on the positions' origin.
  auto const& [rotation, translation] = frame.colliderFromPoints;
  VMatrix3x3r const rotT = ToVMatrix3x3Transpose(rotation);
  Vec4r const queryTrans = ToSimd(StaticCast<Real3>(translation), 1_r);
  Vec4r const positionsFromPointsTrans = frame.GetPositionsFromPointsTrans();

  // Query MeshCollider for each point
  outIsSdfGradUnitary = true;
  for (int i = 0; i < isize(points); ++i) {
    real sdf = {};
    Vec4r sdfGrad = {};
    Vec4r const rotated = DotVecMat3x3(ToSimd(points[i]), rotT);
    if (collider->QueryPoint(rotated + queryTrans, params, sdf, sdfGrad)) {
      outIndices.push_back(i);
      outContacts.push_back(ToReal3(rotated + positionsFromPointsTrans));
      outSdf.push_back(sdf, ToReal3(sdfGrad));
    }
  }
}

// Implementation of FindPointContactsT for a GridSdf collider. Transform the points to the collider
// space. Then output active collisions in the collider's space.
template <>
void mochi::FindPointContactsT<GridSdf>(
    Span<Real3 const> points,
    GridSdf const* collider,
    ContactDetectionParams const& params,
    ContactQueryFrame const& frame,
    DynamicArray<int>& outIndices,
    DynamicArray<Real3>& outContacts,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary) {
  collider->FindPointContacts(
      points, frame, params, outIndices, outContacts, outSdf, outIsSdfGradUnitary);
}

void mochi::FindPointContactsMapped(
    Span<Real3 const> points,
    MappedSdfCollider const* collider,
    ContactDetectionParams const& params,
    PreciseTransformRT const& colliderFromPoints,
    AnyShape const& bounds,
    DynamicArray<int>& outIndices,
    DynamicArray<Real3>& outContacts,
    SdfInfo* outSdf,
    bool& outIsSdfGradUnitary,
    int* outNDofs,
    DynamicArray<VMatrix3x3r>* outMapJac,
    DynamicArray<ColliderJacDofs>* outDofsJac) {
  // Cull points based on collider bounds. The culled points are in collider space.
  DynamicArray<Real3> pointsCulled;
  DynamicArray<int> indsCulled;
  pointsCulled.resize_noinit(points.size());
  indsCulled.resize_noinit(points.size());
  auto numPointsCulled = static_cast<size_t>(FindPointsInAnyShape(
      bounds, points, ToTransformRT(colliderFromPoints), pointsCulled, indsCulled));

  // Map the points. If SDF data is required, use temporary storage for the result.
  DynamicArray<Real3> pointsMapped;
  DynamicArray<int> indsMapped;
  collider->mapping->MapPoints(
      Span{pointsCulled.data(), numPointsCulled},
      Span{indsCulled.data(), numPointsCulled},
      outSdf ? pointsMapped : outContacts,
      outSdf ? indsMapped : outIndices,
      outMapJac,
      outDofsJac);

  // Run the query if SDF data is required
  if (outSdf) {
    MOCHI_ASSERT(collider->shape);
    auto const* gridSdf = dynamic_cast<GridSdf const*>(collider->shape);
    MOCHI_ASSERT(gridSdf, "Only grid SDF is supported.");
    // Pass an identity frame because the points are already in the collider space.
    // TODO: Try to leverage identity frames in GridSdf.
    FindPointContactsT(
        pointsMapped,
        gridSdf,
        params,
        ContactQueryFrame{},
        outIndices,
        outContacts,
        *outSdf,
        outIsSdfGradUnitary);

    // The grid places contacts through its own transform. Use the mapped points themselves, as the
    // query without SDF data does, so that both give the same positions.
    for (int i = 0; i < isize(outIndices); ++i) {
      outContacts[i] = pointsMapped[outIndices[i]];
    }

    // Reindex the result
    BaseMap::ReindexResult(indsMapped, outIndices, outMapJac, outDofsJac);
  }

  // The SDF might not be unitary after the mapping
  outIsSdfGradUnitary = false;

  // Define the number of DoFs of the mapping if needed
  if (outNDofs) {
    *outNDofs = collider->mapping->GetNumDofs();
  }
}

void mochi::ContactJac::CompressIndices() {
  if (nContacts == 0) {
    // Nothing to do
    groupsInitialized = true;
    return;
  }

  int numRows = hasSharedDoFs ? 1 : nContacts;

  // Prepare index groups. Create a temporary data structure that stores the index groups of each
  // row that differs from the previous one. Consecutive contacts often act on the same DoFs (e.g.,
  // samples of one surface element), so a repeated row reuses the previous row's groups. Until the
  // final storage is filled, indGroupCounts holds the index of each row's groups in indGroupsAll.
  MOCHI_FILO_STACK_ALLOCATOR(tempAlloc, 16 * 1024); // Probably more than enough
  DynamicArray<IndexGroups> indGroupsAll(&tempAlloc);
  indGroupsAll.reserve(numRows);
  _data.indGroupCounts.resize_noinit(numRows);
  int maxGroups = 0;
  for (int i = 0; i < numRows; i++) {
    if (i == 0 || Inds(i) != Inds(i - 1)) {
      auto groups = CreateIndexGroups(Inds(i), &tempAlloc);
      maxGroups = Max(maxGroups, isize(groups));
      indGroupsAll.emplace_back(std::move(groups));
    }
    _data.indGroupCounts[i] = isize(indGroupsAll) - 1;
  }

  // Create final storage. Use the maximum group count across all contacts, since different
  // contacts may have different numbers of index groups (e.g., rod surface contact where
  // skinning connectivity varies per contact). Per-contact group counts are stored so that
  // IndGroups(i) returns only the valid entries for each contact.
  _data.indGroups.clear();
  _data.indGroups.resize_noinit(numRows * maxGroups);
  _indGroups.Reset(_data.indGroups.data(), numRows, maxGroups);
  for (int i = 0; i < numRows; i++) {
    auto const& groups = indGroupsAll[_data.indGroupCounts[i]];
    _data.indGroupCounts[i] = isize(groups);
    std::copy_n(groups.begin(), groups.size(), _indGroups.Row(i).Data());
  }

  // The index groups are properly initialized
  groupsInitialized = true;
}
