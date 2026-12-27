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

#include "mochi_contact.h"
#include "mochi_rod_pose.h"
#include "mochi_simulation.h"
#include "mochi_sleep.h"

#include <mochi_core/element_operations/element_assembler.h>
#include <mochi_core/element_operations/fem_traction.h>
#include <mochi_core/linear_algebra/matrix_fwd.h>
#include <mochi_core/linear_algebra/utils/assembly.h>
#include <mochi_core/utils/batch_config.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/vmatrix.h>

#include <optional>
#include <type_traits>

namespace mochi {

// Forwards
struct CRigidTransformEval;

// To be run pre-simulation step for all deformable actors
void PreStepDeformableActorAsync(entt::registry& reg, entt::entity e);

// This namespace is intended to contain code that is shared between different types of deformable
// actors, including (volume) soft actors, shell actors and rod actors.
namespace deformable {

// Update the maximum world-space nodal speed for an ordinary soft or shell actor.
void UpdateMaxGeometrySpeed(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagDeformableActor>,
    ecs::Excluded<TagNestedSoftActor, TagRodActor>,
    ecs::OptionalTag<TagUseDeformableContactSkin> usesContactSkin,
    CVelocitySlice<real, TimeStep::Current> const& velocity,
    CColliderInfo const& collider,
    CContactSkinMesh const* contactSkin,
    CConservativeStepBounds& outStepBounds);

// Index of the reference node closest to the centroid of all reference nodes.
[[nodiscard]] int FindRecenteringPivotNode(Span<Real3 const> referenceNodes);

// Pivot translation [m] below which recentering is skipped because it would mostly add rounding
// noise. Recentering rounds the root translation and moves all local positions the opposite way,
// which re-rounds every world-space node position by up to about one rounding step of its largest
// coordinate. Recentering for pivot motion of only a few such steps would mostly add noise, which
// can feed back into the pivot motion of a resting actor and keep it recentering every step. The
// floor is 8 rounding steps of the largest absolute coordinate of the root translation and the
// actor's world-space bounds.
[[nodiscard]] real GetRecenteringNoiseFloor(
    TransformRT const& worldFromLocal,
    CBoundingVolume const& bounds);

// Translate the root transform so that a pivot node with local displacement `pivotDisplacement`
// returns to its reference position, moving the previous-step root transform and the local bounds
// along with the local frame. Returns the translation the caller must add to all stored local
// positions, including those of previous steps, or nullopt if recentering is disabled or the pivot
// has not moved beyond both `params.translationEpsilon` and GetRecenteringNoiseFloor. Velocities
// are unaffected by a translation of the local frame.
[[nodiscard]] std::optional<Real3> TranslateRootForRecentering(
    CRecenteringParams const& params,
    Real3 const& pivotDisplacement,
    CRootTransform& root,
    CBoundingVolume& bounds);

// (Actors with a deforming surface) Set up normals of all active collision points.
template <bool kIsSync>
void SetupActiveCollisionNormals(
    ecs::Excluded<TagShellActor, TagRodActor, TagUseDeformableContactSkin>,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CFemSurfaceDiscretization const& femDisc,
    CSimplicialMesh const& mesh,
    CFinalDisplacementRef<TimeStep::Current> const& currentDispl,
    CFinalDisplacementRef<TimeStep::StageStart> const& stageStartDispl,
    CRootTransform const& transform,
    CContactSamples<TimeStep::Current> const& contactPositions,
    CActiveCollisions<kIsSync, TimeStep::Current>& activeCollisions);

// Contact points per chunk and chunks per task of EvaluateAsyncContacts, which evaluates the
// contact points in parallel if they fill more than one task.
constexpr int kAsyncContactChunkSize = 256; // ~5 μs @ ~20 ns per contact point (measured on cloth).
constexpr int kAsyncContactChunksPerTask = 4; // ~20 μs per task.

// Evaluates the async contacts of a deformable actor for an assembly with params: indexes them by
// contact element and computes their responses (see CDeformableAsyncContactResponses). It must run
// even without collisions, to free the responses of past colliders. With a residual and
// queryActiveContacts, it also writes their forces (see ContactDetectionResult::forcePerUnitArea).
// With ReportsContactTrustMargin, outTrustMargin is lowered to the minimum trust margin of the
// contacts (see ComputeBatchTrustMargin). The active elements must be in allowedContactElementMask,
// if not empty.
template <typename DiscretizationType>
void EvaluateAsyncContacts(
    ContactAssemblyReg reg,
    entt::entity e,
    CSimulationParams const& simParams,
    ecs::OptionalTag<TagQueryActiveContacts> queryActiveContacts,
    DiscretizationType const& discretization,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& collisions,
    CTimeIntegratorState const& intState,
    CRootTransform const& rootTransform,
    AssemblyParams const& params,
    CDeformableAsyncContactResponses& outContacts,
    real& outTrustMargin,
    Span<bool const> allowedContactElementMask = {});

namespace details {

// Tractions of the quadrature points of a batch of contact elements, and the traction callback of
// fem::TractionWork that reads them. The contacts are added lane by lane, so each component is
// stored as the scalars of its lanes, which the callback loads as a batch value.
template <int kBatchSize, int kNumQuads>
struct BatchQuadTractions {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  static_assert(V::kSize == kBatchSize, "The batch size must be a SIMD size.");

  alignas(alignof(Vd)) double energy[kNumQuads][kBatchSize];
  alignas(alignof(V)) real force[kNumQuads][3][kBatchSize];

  // Components 00, 11, 22, 01, 02 and 12 of the symmetric force derivative, as in
  // BatchSymMatrix3x3.
  alignas(alignof(V)) real dForce[kNumQuads][6][kBatchSize];

  NdArray<bool, kBatchSize> hasContact[kNumQuads];

  // Zeroes the requested tractions and clears the contact flags.
  MOCHI_FORCE_INLINE void Reset(bool assemEnergy, bool assemForce, bool assemDForce) {
    for (int q = 0; q < kNumQuads; ++q) {
      hasContact[q] = {};
      if (assemEnergy) {
        Store(energy[q], SimdZero<Vd>());
      }
      if (assemForce) {
        for (int j = 0; j < 3; ++j) {
          Store(force[q][j], SimdZero<V>());
        }
      }
      if (assemDForce) {
        for (int c = 0; c < 6; ++c) {
          Store(dForce[q][c], SimdZero<V>());
        }
      }
    }
  }

  // Adds the requested response of a contact point to the tractions of quadrature point q of lane
  // b. The force derivative of the response must be symmetric.
  MOCHI_FORCE_INLINE void Add(
      int q,
      int b,
      CollisionResponseResult const& response,
      int point,
      bool assemEnergy,
      bool assemForce,
      bool assemDForce) {
    hasContact[q][b] = true;
    if (assemEnergy) {
      energy[q][b] += response.energy[point];
    }
    if (assemForce) {
      for (int j = 0; j < 3; ++j) {
        force[q][j][b] += response.force[point][j];
      }
    }
    if (assemDForce) {
      auto const& pointDForce = response.dforce[point];
      dForce[q][0][b] += pointDForce[0][0];
      dForce[q][1][b] += pointDForce[1][1];
      dForce[q][2][b] += pointDForce[2][2];
      dForce[q][3][b] += pointDForce[0][1];
      dForce[q][4][b] += pointDForce[0][2];
      dForce[q][5][b] += pointDForce[1][2];
    }
  }

  // Loads the tractions of quadrature point q (see fem::TractionWork).
  MOCHI_FORCE_INLINE void operator()(
      NdArray<int, kBatchSize> const& /*eleIndices*/,
      int q,
      Vd* outEnergy,
      V3* outForce,
      BatchReal3x3<kBatchSize>* outDForce,
      NdArray<bool, kBatchSize>& hasForce) const {
    hasForce = hasContact[q];
    if (outEnergy) {
      *outEnergy = Load<Vd>(energy[q]);
    }
    if (outForce) {
      for (int j = 0; j < 3; ++j) {
        (*outForce)[j] = Load<V>(force[q][j]);
      }
    }
    if (outDForce) {
      V const d00 = Load<V>(dForce[q][0]);
      V const d11 = Load<V>(dForce[q][1]);
      V const d22 = Load<V>(dForce[q][2]);
      V const d01 = Load<V>(dForce[q][3]);
      V const d02 = Load<V>(dForce[q][4]);
      V const d12 = Load<V>(dForce[q][5]);
      (*outDForce)[0] = V3{d00, d01, d02};
      (*outDForce)[1] = V3{d01, d11, d12};
      (*outDForce)[2] = V3{d02, d12, d22};
    }
  }
};

} // namespace details

/**
 * @brief Creates the contact element op of async contact assembly. It integrates the responses of
 * the contacts of each batch of contact elements: their requested energy, residual and dresidual,
 * or with kNonPotential, their non-potential energy and residual, without a dresidual. The
 * collisions and contacts must be those of the last @ref EvaluateAsyncContacts, for the same
 * assembly.
 */
template <
    class ElementT,
    int kNumFields = ElementT::kSpaceDim,
    int kBatchSize = kDefaultFemBatchSize,
    bool kNonPotential = false>
[[nodiscard]] NoDispElOpFnType<ElementT, kNumFields, kBatchSize> MakeBatchedAsyncContactOp(
    Span<ElementT const> elements,
    Span<ActiveCollision const> collisions,
    CDeformableAsyncContactResponses const& contacts,
    Span<real const> bdFaceWeights) {
  MOCHI_ASSERT_VERBOSE(
      contacts.IsMatchedTo(collisions), "The contacts must be those of the collisions.");

  return [elements, collisions, &contacts, bdFaceWeights](
             NdArray<int, kBatchSize> const& elemIndices,
             Span<int const> /*indicesFlat*/,
             BatchDouble<kBatchSize>* outEnergy,
             fem::BatchElementVector<kBatchSize, ElementT, kNumFields>* outRes,
             fem::BatchElementMatrix<kBatchSize, ElementT, kNumFields>* outDRes,
             bool /*projectPsd*/) -> bool {
    MOCHI_ASSERT_VERBOSE(!kNonPotential || !outDRes, "Non-potential terms have no dresidual.");

    bool const assemEnergy = outEnergy != nullptr;
    bool const assemForce = outRes != nullptr;
    bool const assemDForce = outDRes != nullptr;
    details::BatchQuadTractions<kBatchSize, ElementT::kNumQuadPoints> tractions MOCHI_NO_INIT;
    tractions.Reset(assemEnergy, assemForce, assemDForce);

    for (int b = 0; b < kBatchSize; ++b) {
      // The assembler pads a batch by repeating its last element, and discards the padded lanes.
      if (b > 0 && elemIndices[b] == elemIndices[b - 1]) {
        break;
      }

      // Quadrature point q of the element is contact sample firstSample + q.
      int const firstSample = elemIndices[b] * ElementT::kNumQuadPoints;
      for (auto const& range : contacts.GetContactRanges(elemIndices[b])) {
        auto const& response = kNonPotential ? contacts.responses[range.collision].nonPotential
                                             : contacts.responses[range.collision].response;
        if (kNonPotential && response.energy.empty()) {
          continue;
        }

        auto const samples =
            MakeConstSpan(collisions[range.collision].collisionResult.sampleIndices);
        for (int const point : range.points) {
          tractions.Add(
              samples[point] - firstSample,
              b,
              response,
              point,
              assemEnergy,
              assemForce,
              assemDForce);
        }
      }
    }

    return fem::TractionWork<kBatchSize, ElementT, kNumFields>(
        elemIndices, elements, outEnergy, outRes, outDRes, tractions, bdFaceWeights);
  };
}

// Assembles the non-potential terms of the async contacts of collisions, if some are nonzero (see
// CDeformableAsyncContactResponses::hasNonzeroNonPotential), as non-potential terms of outSnle (see
// SnleProblem::nonPotentialEnergy) in its full DoFs.
template <class ElementT, int kNumFields = ElementT::kSpaceDim>
void AssembleContactNonPotentialTerms(
    Local2GlobalMap const& l2g,
    NodalBasedStructure const& nbs,
    Span<ElementT const> elements,
    Span<ActiveCollision const> collisions,
    CDeformableAsyncContactResponses const& contacts,
    Span<real const> bdFaceWeights,
    ActorSnle& outSnle) {
  if (!contacts.hasNonzeroNonPotential) {
    return;
  }
  AssembleObjResDRes<ElementT, kNumFields>(
      l2g,
      nbs,
      MakeBatchedAsyncContactOp<
          ElementT,
          kNumFields,
          kDefaultFemBatchSize,
          /*kNonPotential*/ true>(elements, collisions, contacts, bdFaceWeights),
      {.outObj = &outSnle.nonPotentialEnergy,
       .outRes = outSnle.NonPotentialResidual(outSnle.fullResidual.Rows()),
       .params = {.assemObj = true, .assemRes = true}},
      contacts.ViewActiveElementSubset());
}

// AssembleContactNonPotentialTerms, projected element by element onto the reduced DoFs with the
// dense Jacobian of a ROM.
template <class ElementT>
void AssembleAndProjectContactNonPotentialTerms(
    Local2GlobalMap const& l2g,
    Span<ElementT const> elements,
    Span<ActiveCollision const> collisions,
    CDeformableAsyncContactResponses const& contacts,
    Span<real const> bdFaceWeights,
    RowMatrixView<real const> romJacobian,
    ActorSnle& outSnle) {
  if (!contacts.hasNonzeroNonPotential) {
    return;
  }
  AssembleAndProjectObjResDRes<ElementT>(
      l2g,
      MakeBatchedAsyncContactOp<
          ElementT,
          ElementT::kSpaceDim,
          kDefaultFemBatchSize,
          /*kNonPotential*/ true>(elements, collisions, contacts, bdFaceWeights),
      contacts.ViewActiveElementSubset(),
      romJacobian,
      outSnle.nonPotentialEnergy,
      outSnle.NonPotentialResidual(romJacobian.Cols()),
      MatrixView<real>{},
      {.assemObj = true, .assemRes = true});
}

// Assembles the async contacts of a shell or rod actor without a contact skin into its full SNLE.
template <typename ActorTag, typename DiscretizationType>
void AssembleAsyncContact(
    AssemblyParams const& params,
    entt::entity e,
    ecs::Included<ActorTag, TagUseContact>,
    ecs::Excluded<TagUseDeformableContactSkin>,
    ecs::OptionalTag<TagQueryActiveContacts> queryActiveContacts,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CTimeIntegratorState const& intState,
    ContactAssemblyReg reg,
    DiscretizationType const& femDisc,
    CContactLocal2GlobalMap const& contactL2g,
    CContactNodalBasedStructure const& contactNbs,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& collisions,
    CRootTransform const& rootTransform,
    CDeformableAsyncContactResponses& outContacts,
    CActorSnle& outActorSnle);

// Compute the contact Jacobians as colliding actor
template <typename ActorTag, typename DiscretizationType>
void SetupCollidingJacobians(
    ecs::Included<ActorTag>,
    ecs::Excluded<TagRomActor, TagNestedSoftActor, TagUseDeformableContactSkin>,
    DiscretizationType const& discretization,
    CRootTransform const& transform,
    CDofOffset const& dofOffset,
    CCollJacs<CollRole::Colliding>& outJacobians);

// Compute the contact Jacobians as collider actor
void SetupColliderJacobians(
    [[maybe_unused]] ecs::OptionalTag<TagSoftActor> isSoftActor,
    [[maybe_unused]] ecs::OptionalTag<TagShellActor> isShellActor,
    [[maybe_unused]] ecs::OptionalTag<TagRodActor> isRodActor,
    ecs::OptionalTag<TagRomActor> isRomActor,
    CDofOffset const& dofOffset,
    CCollJacs<CollRole::Collider>& outJacobians);

// Emplace the maps that assemble contact over the given elements into the actor's body matrix,
// whose node-to-node sparsity is nToN. The elements must number the nodes as the actor does.
template <typename ConnectivityT>
void EmplaceDirectContactAssembly(
    entt::registry& reg,
    entt::entity e,
    ConnectivityT const& connectivity,
    int numFields,
    Graph<int, int> const& nToN) {
  reg.emplace<CContactLocal2GlobalMap>(e).InitializeFromElementNodeConnectivity(
      connectivity, numFields);
  reg.emplace<CContactNodalBasedStructure>(
      e, NodalBasedStructure(GraphFromRangeOfRanges<int, int>(connectivity), nToN));
}

// Emplace the contact components after the surface or segment discretization.
void EmplaceContactComponents(entt::registry& reg, entt::entity e, int numContactPartitions);

void RecordState(
    CDisplacementSlice<real, TimeStep::Current> const* disp,
    CVelocitySlice<real, TimeStep::Current> const& vel,
    CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const* dispSkinned,
    CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned> const* velSkinned,
    CRodPose<TimeStep::Current> const* rodPose,
    ecs::OptionalTag<TagSoftActor> isSoft,
    ecs::OptionalTag<TagShellActor> isShell,
    ecs::OptionalTag<TagRodActor> isRod,
    CRecordingData& outData);

void RecordRigidTransformEval(CRigidTransformEval const& eval, CRecordingData& outData);

void RecordingPipeline(entt::registry& reg, Span<entt::entity const> entities);

namespace details {

// Writes the deformed face normals in the collider frame. nodePosition returns a vertex in the
// colliding actor's local frame. kUseShortestEdge makes the normals of thin faces more accurate, at
// the cost of a third edge.
// TODO: Revisit whether the accuracy of kUseShortestEdge is worth its cost.
template <bool kUseShortestEdge, typename ActiveCollisionsT, typename NodePositionFn>
void SetupActiveCollisionNormalsFromElements(
    bool explicitNormals,
    CRootTransform const& transform,
    CFemSurfaceDiscretization const& femDisc,
    ActiveCollisionsT& activeCollisions,
    NodePositionFn const& nodePosition) {
  auto const rotWorldFromCollidingT =
      ToVMatrix3x3Transpose(transform.GetWorldFromLocal().GetRotation());

  ParallelForEach("SetupCollisionResultNormals", activeCollisions, 1, [&](auto& activeCollision) {
    auto& collisionResult = activeCollision.collisionResult;
    if (collisionResult.sampleIndices.empty()) {
      return;
    }

    collisionResult.normalColliding.resize_noinit(collisionResult.sampleIndices.size());

    // Initialize with the transform of the first contact. For rigid colliders, it is shared by all.
    auto const& jacColliderFromWorld = explicitNormals
        ? collisionResult.jacColliderFromWorldStageStart
        : collisionResult.jacColliderFromWorld;
    auto const jacColliderFromCollidingT =
        Dot3x3(rotWorldFromCollidingT, Transpose3x3(jacColliderFromWorld[0]));

    femDisc.Visit([&](auto const& discretizationImpl) {
      using DiscretizationImplT = std::decay_t<decltype(discretizationImpl)>;
      static_assert(
          DiscretizationImplT::ElementT::kPolyOrder == 1 &&
              DiscretizationImplT::ElementT::kNumNodes == 3,
          "Collision-normal caching requires linear triangular faces.");
      static int constexpr kNumQuads = DiscretizationImplT::kNumQuads;
      int prevElementIndex = -1;
      Vec4r normalColliding;

      for (int i = 0; i < isize(collisionResult.sampleIndices); ++i) {
        int const sampleIndex = collisionResult.sampleIndices[i];
        int const elementIndex = sampleIndex / kNumQuads;
        if (elementIndex != prevElementIndex) {
          auto const& element = discretizationImpl.femElements[elementIndex];
          auto const nodes = element.Nodes();
          Vec4r const p0 = nodePosition(nodes[0]);
          Vec4r const p1 = nodePosition(nodes[1]);
          Vec4r const p2 = nodePosition(nodes[2]);
          Vec4r const edge = p1 - p0;
          Vec4r toThird = p2 - p0;
          if constexpr (kUseShortestEdge) {
            // Include the shortest edge to avoid cancellation on thin faces.
            Vec4r const other = p2 - p1;
            toThird = Select(VNormSqr<3>(other) < VNormSqr<3>(toThird), other, toThird);
          }
          normalColliding = Normalize<3>(Cross3(edge, toThird));
          prevElementIndex = elementIndex;
        }

        // Transform to the collider's local frame.
        if (jacColliderFromWorld.size() == 1) {
          collisionResult.normalColliding[i] =
              ToReal3(DotVecMat3x3(normalColliding, jacColliderFromCollidingT));
        } else {
          auto const normalWorld = DotVecMat3x3(normalColliding, rotWorldFromCollidingT);
          collisionResult.normalColliding[i] =
              ToReal3(DotMatVec3x3(jacColliderFromWorld[i], normalWorld));
        }
      }
    });
  });
}

/**
 * @brief Assemble one translational external-force entry (3 displacement DoFs) into the
 * residual and/or objective. Used by both deformable and rod external-force assembly.
 *
 * On the fast path (three consecutive in-order DoFs at `nodeStartIndex`, `nodeStartIndex+1`,
 * `nodeStartIndex+2`), returns 2 so the caller's outer loop can skip the already-consumed
 * components. Otherwise treats the single component as a sparse vector, rotates it, and
 * returns 0.
 *
 * @param[in] externalForces Sparse external-force component.
 * @param[in] i Index into `externalForces.dofs`/`forces` of the entry being assembled.
 * @param[in] component Translational component index in [0, 3) of `externalForces.dofs[i]`
 * relative to its node.
 * @param[in] nodeStartIndex DoF index of the first component of the node containing
 * `externalForces.dofs[i]`.
 * @param[in] worldFromLocalR Rotation from local to world (used to bring force into local frame).
 * @param[in] displacements Local-frame displacement DoFs of the actor.
 * @param[in] stageStartDisplacements Local-frame stage-start displacement DoFs of the actor.
 * @param[in,out] outObj Optional objective accumulator. The energy is relative to the stage start.
 * @param[in,out] outRes Optional residual accumulator.
 * @return Number of additional `externalForces` entries consumed beyond `i` (0 or 2). The caller
 * should advance its loop index by this amount in addition to its own `++i`.
 */
[[nodiscard]] MOCHI_FORCE_INLINE int AddTranslationalExternalForceEntry(
    CExternalForces const& externalForces,
    int i,
    int component,
    int nodeStartIndex,
    VMatrix3x3r const& worldFromLocalR,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> stageStartDisplacements,
    double* outObj,
    ColumnVectorView<real>* outRes) {
  int const numForces = isize(externalForces.dofs);

  // Treat external forces as vectors in world coordinates and transform at assembly time.
  //
  // Branching hint: full nodal forces are typically provided with components in order, but the
  // out-of-order/partial case is still handled correctly because rotation is linear and forces can
  // be superposed.
  Vec4r forceWorld MOCHI_NO_INIT;
  int extraConsumed = 0;
  if ((component == 0) && ((i + 2) < numForces) &&
      (externalForces.dofs[i + 1] == nodeStartIndex + 1) &&
      (externalForces.dofs[i + 2] == nodeStartIndex + 2)) MOCHI_LIKELY {
    forceWorld = Load<3, Vec4r>(&(externalForces.forces[i]));
    extraConsumed = 2;
  } else {
    forceWorld = Set(Vec4r{}, component, externalForces.forces[i]);
  }
  Vec4r const forceLocal =
      DotVecMat3x3(forceWorld, worldFromLocalR); // worldFromLocalR^T * forceWorld
  if (outObj) {
    Vec4r const dispLocal = Load<3, Vec4r>(&displacements[nodeStartIndex]) -
        Load<3, Vec4r>(&stageStartDisplacements[nodeStartIndex]);
    *outObj -= StaticCast<double>(Dot<3>(dispLocal, forceLocal));
  }
  if (outRes) {
    // Note that forces are subtracted from the residual.
    outRes->MiddleRows<3>(nodeStartIndex, 3) -= AsColumnVectorView<3>(forceLocal);
  }
  return extraConsumed;
}

} // namespace details

} // namespace deformable
} // namespace mochi
