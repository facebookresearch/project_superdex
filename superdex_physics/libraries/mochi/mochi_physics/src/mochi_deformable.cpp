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

#include "mochi_deformable.h"

#include "mochi_contact.h"
#include "mochi_contact_anchors.h"
#include "mochi_discretization_components.h"
#include "mochi_ecs_utils.h"
#include "mochi_rod.h"
#include "mochi_scene_recorder.h"
#include "mochi_soft.h"

#include <mochi_core/contact/dmap.h>
#include <mochi_core/element_operations/fem_traction.h>
#include <mochi_core/utils/array_utils.h>

#include <limits>

using namespace mochi;
using namespace dmap;

// Update CDirichletBC (local space) based on CDofPositionsBC (if any)
static void UpdateDirichletBC(
    CRootTransform const& root,
    CSimplicialMesh const& mesh,
    CDofPositionsBC const* inWorldBC,
    CDirichletBC<real>& outLocalBC) {
  MOCHI_PROFILE_SCOPE();
  outLocalBC.Clear();

  // CDofPositionsBC only exists if the user set BCs through the public API
  if (!inWorldBC || inWorldBC->poseIndices.empty()) {
    return; // No fixed nodes
  }

  MOCHI_ASSERT(isize(inWorldBC->poseIndices) % 3 == 0, "Expected 3 DOFs per node");
  MOCHI_ASSERT(isize(inWorldBC->poseValues) == isize(inWorldBC->poseIndices));
  MOCHI_ASSERT(isize(inWorldBC->dofIndices) == isize(inWorldBC->poseIndices));
  MOCHI_ASSERT(isize(inWorldBC->colValueIndices) % 3 == 0);

  // Sanity check
#if MOCHI_ASSERT_VERBOSE_ENABLED
  int const numNodes = mesh.mesh->GetNumNodes();
  for (int i = 0; i < isize(inWorldBC->poseIndices); i += 3) {
    int iDof = inWorldBC->poseIndices[i];
    int iNode = iDof / 3;
    MOCHI_ASSERT_VERBOSE(iDof % 3 == 0, "Expected 3 DOF indices per node");
    MOCHI_ASSERT_VERBOSE(iNode < numNodes, "Index out-of-range");
  }
#endif

  // Copy BC DOF indices
  outLocalBC.poseIndices = inWorldBC->poseIndices;
  outLocalBC.dofIndices = inWorldBC->dofIndices;
  outLocalBC.colValueIndices = inWorldBC->colValueIndices;

  // DotVecMat(vec, matrixTranspose) is the fastest way to transform points. Subtract the
  // translation before rotating, in double, and round only the displacement: it then carries no
  // rounding of world or local coordinates, and the rounding of the rotation matrix rotates all
  // nodes alike.
  auto const translation = StaticCast<Vec4d>(root.worldFromLocal.VGetTranslation());
  auto const localFromWorldRotationT =
      StaticCast<VMatrix3x3d>(ToVMatrix3x3Transpose(Conjugate(root.worldFromLocal.GetRotation())));

  // SNLE BC stores BC values as displacements, but we store BC positions.
  // Subtract our positions from the reference pose to update SNLE BC.
  outLocalBC.poseValues.resize_noinit(inWorldBC->poseIndices.size());
  Span<real const> refPositions = Flatten(mesh.mesh->GetNodeCoordinates());
  for (int i = 0; i < isize(inWorldBC->poseValues); i += 3) {
    auto const posWorld = StaticCast<Vec4d>(Load<3, Vec4r>(&inWorldBC->poseValues[i]));
    Vec4d const posLocal = DotVecMat3x3(posWorld - translation, localFromWorldRotationT);
    auto const posRef = StaticCast<Vec4d>(Load<3, Vec4r>(&refPositions[inWorldBC->poseIndices[i]]));
    Store<3>(&outLocalBC.poseValues[i], StaticCast<Vec4r>(posLocal - posRef));
  }
}

void mochi::PreStepDeformableActorAsync(entt::registry& reg, entt::entity e) {
  MOCHI_PROFILE_SCOPE();
  // Called on an ASYNC WORKER TREAD to prepare a specific soft actor
  // for the simulation step. DO NOT ADD/REMOVE COMPONENTS AT THIS TIME.

  ecs::InvokeOnEntity(&UpdateDirichletBC, reg, e);
}

// Skin-node velocities are the weighted sums of physics-node velocities, as skin-node displacements
// are of physics-node displacements.
[[nodiscard]] static real ComputeMaxContactSkinSpeed(
    LinearMeshEmbedding const& embedding,
    ColumnVectorView<real const> velocity) {
  auto const weightsPerNode = StaticCast<int>(embedding.GetNumSkinningWeightsPerEntry());
  Span<int const> const indices = embedding.GetIndices();
  Span<real const> const weights = embedding.GetWeights();
  auto const nodeVelocities = Unflatten<Real3 const>(velocity.GetConstSpan());

  real maxSpeedSqr = 0_r;
  for (int first = 0; first < isize(indices); first += weightsPerNode) {
    Vec4r skinVelocity{};
    for (int i = first; i < first + weightsPerNode; ++i) {
      MOCHI_ASSERT_VERBOSE(indices[i] >= 0 && indices[i] < isize(nodeVelocities));
      skinVelocity += weights[i] * Load<3, Vec4r>(nodeVelocities[indices[i]].data());
    }
    maxSpeedSqr = Max(maxSpeedSqr, NormSqr<3>(skinVelocity));
  }
  return Sqrt(maxSpeedSqr);
}

void deformable::UpdateMaxGeometrySpeed(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagDeformableActor>,
    ecs::Excluded<TagNestedSoftActor, TagRodActor>,
    ecs::OptionalTag<TagUseDeformableContactSkin> usesContactSkin,
    CVelocitySlice<real, TimeStep::Current> const& velocity,
    CColliderInfo const& collider,
    CContactSkinMesh const* contactSkin,
    CConservativeStepBounds& outStepBounds) {
  // Match tight bounds: skin-only actors use the skin, while colliders also use the physics mesh.
  real const physicsMaxSpeed = (collider.type != ColliderType::None || !usesContactSkin)
      ? MaxPackedVector3Norm<kSpaceDim3>(velocity.value.GetConstSpan())
      : 0_r;

  real contactSkinMaxSpeed = 0_r;
  if (usesContactSkin) {
    MOCHI_ASSERT_VERBOSE(
        contactSkin && contactSkin->embedding, "Contact skin requires an embedding.");
    contactSkinMaxSpeed = ComputeMaxContactSkinSpeed(*contactSkin->embedding, velocity.value);
  }
  outStepBounds.maxGeometrySpeed = Max(physicsMaxSpeed, contactSkinMaxSpeed);
}

int deformable::FindRecenteringPivotNode(Span<Real3 const> referenceNodes) {
  MOCHI_ASSERT(!referenceNodes.empty());
  Real3 centroid{};
  for (Real3 const& node : referenceNodes) {
    centroid += node;
  }
  centroid = centroid * (1_r / static_cast<real>(referenceNodes.size()));
  int closest = 0;
  real closestDistSqr = NormSqr(referenceNodes[0] - centroid);
  for (int i = 1; i < isize(referenceNodes); ++i) {
    real const distSqr = NormSqr(referenceNodes[i] - centroid);
    if (distSqr < closestDistSqr) {
      closest = i;
      closestDistSqr = distSqr;
    }
  }
  return closest;
}

static constexpr real kRecenteringNoiseSteps = 8_r;

real deformable::GetRecenteringNoiseFloor(
    TransformRT const& worldFromLocal,
    CBoundingVolume const& bounds) {
  Aabb const worldBounds = GetAabb(TransformShape(worldFromLocal, bounds.localShape));
  real const maxAbsCoordinate =
      Max(Max(Abs(worldFromLocal.GetTranslation())),
          Max(Max(Abs(worldBounds.GetMin())), Max(Abs(worldBounds.GetMax()))));
  return kRecenteringNoiseSteps * std::numeric_limits<real>::epsilon() * maxAbsCoordinate;
}

std::optional<Real3> deformable::TranslateRootForRecentering(
    CRecenteringParams const& params,
    Real3 const& pivotDisplacement,
    CRootTransform& root,
    CBoundingVolume& bounds) {
  if (!params.useRecentering) {
    return std::nullopt;
  }
  real const noiseFloor = GetRecenteringNoiseFloor(root.worldFromLocal, bounds);
  if (NearEqual(Real3{}, pivotDisplacement, Max(params.translationEpsilon, noiseFloor))) {
    return std::nullopt;
  }
  Real3 const oldTranslation = root.worldFromLocal.GetTranslation();
  root.worldFromLocal.SetTranslation(root.worldFromLocal.TransformPoint(pivotDisplacement));
  // Use the stored (rounded) translation change so that world-space positions are preserved,
  // rather than accumulating round-off with every recentering.
  Real3 const shift = -root.worldFromLocal.TransformDirectionInverse(
      root.worldFromLocal.GetTranslation() - oldTranslation);

  // The previous-step state is translated too, so move its root transform to keep it fixed in world
  // space.
  TransformRT const newLocalFromOldLocal{Quaternion::Identity(), shift};
  root.worldFromLocalPrev = root.worldFromLocalPrev * Invert(newLocalFromOldLocal);
  bounds.localShape = TransformShape(newLocalFromOldLocal, bounds.localShape);
  return shift;
}

template <bool kIsSync, typename DiscretizationT>
void deformable::SetupActiveCollisionNormals(
    ecs::Excluded<TagShellActor, TagRodActor, TagUseDeformableContactSkin>,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    DiscretizationT const& femDisc,
    CFinalDisplacementRef<TimeStep::Current> const& currentDispl,
    CFinalDisplacementRef<TimeStep::StageStart> const& stageStartDispl,
    CRootTransform const& transform,
    [[maybe_unused]] CContactSamples<TimeStep::Current> const& contactPositions,
    CActiveCollisions<kIsSync, TimeStep::Current>& activeCollisions) {
  MOCHI_PROFILE_SCOPE();
  static_assert(
      std::is_same_v<DiscretizationT, CFemBoundaryDiscretization> ||
          std::is_same_v<DiscretizationT, CFemSurfaceDiscretization>,
      "deformable::SetupActiveCollisionNormals: unsupported discretization type.");

  MOCHI_ASSERT_VERBOSE(
      !contactPositions.normals.has_value(),
      "Expected no pre-computed normals for a deformable actor");

  auto const explicitNormals = simParams->experimentalEval.explicitNormals;
  ColumnVectorView<real const> displForNormals =
      explicitNormals ? stageStartDispl.value : currentDispl.value;

  details::SetupActiveCollisionNormalsFromElements(
      explicitNormals,
      transform,
      femDisc,
      activeCollisions,
      [&](auto const& discretizationImpl, int elementIndex, int quadPointIndex) -> Vec4r {
        using DiscretizationImplT = std::decay_t<decltype(discretizationImpl)>;
        static int constexpr kNumEleNodes = DiscretizationImplT::kNumEleNodes;
        auto const& element = discretizationImpl.femElements[elementIndex];
        auto const baseElementDofIndices = kSpaceDim3 * element.GetBaseElement().Nodes();
        NdArray<Vec4r, kNumEleNodes> nodeCoords;
        for (int j = 0; j < kNumEleNodes; ++j) {
          if constexpr (std::is_same_v<DiscretizationT, CFemBoundaryDiscretization>) {
            nodeCoords[j] = ToSimd(element.nodesCrdsPhys[j]);
          } else {
            nodeCoords[j] = ToSimd(element.coordinates[element.Nodes()[j]]);
          }
          nodeCoords[j] += Load<3, Vec4r>(&displForNormals[baseElementDofIndices[j]]);
        }

        // Compute the surface normal in the colliding actor's local frame. Linear elements have a
        // constant normal across their quadrature points.
        Vec4r normalColliding;
        if constexpr (std::is_same_v<DiscretizationT, CFemBoundaryDiscretization>) {
          // Tetrahedral trace: evaluate the deformed normal from the tetrahedral map.
          Vec4r vmap;
          VMatrix3x3r vdmap;
          element.QuadraturePointEvaluateMap(quadPointIndex, nodeCoords, vmap, vdmap);
          real const det = Det3x3(vdmap);
          real unused = 0_r;
          element.QuadraturePointEvaluateWeightNormal(
              quadPointIndex, det, Invert3x3(vdmap, det), unused, normalColliding);
        } else {
          // Triangular surface: evaluate the deformed tangent map as in Pk2DElement::Initialize.
          using ElementImplT = std::decay_t<decltype(element)>;
          Vec4r tangent0{};
          Vec4r tangent1{};
          for (int f = 0; f < kNumEleNodes; ++f) {
            auto const& dBasis =
                ElementImplT::kBasisEvaluatedParametric.kDBasisEvaluated[quadPointIndex][f];
            tangent0 += nodeCoords[f] * dBasis[0];
            tangent1 += nodeCoords[f] * dBasis[1];
          }
          normalColliding = Normalize<3>(Cross3(tangent0, tangent1));
        }
        return normalColliding;
      });
}

#define MOCHI_SETUP_ACTIVE_COLLISIONS_KINEMATICS_INST(IS_SYNC, DISCRETIZATION_TYPE)    \
  template void deformable::SetupActiveCollisionNormals<IS_SYNC, DISCRETIZATION_TYPE>( \
      ecs::Excluded<TagShellActor, TagRodActor, TagUseDeformableContactSkin>,          \
      ecs::CtxGlobal<CSimulationParams const>,                                         \
      DISCRETIZATION_TYPE const&,                                                      \
      CFinalDisplacementRef<TimeStep::Current> const&,                                 \
      CFinalDisplacementRef<TimeStep::StageStart> const&,                              \
      CRootTransform const&,                                                           \
      CContactSamples<TimeStep::Current> const&,                                       \
      CActiveCollisions<IS_SYNC, TimeStep::Current>&);
MOCHI_SETUP_ACTIVE_COLLISIONS_KINEMATICS_INST(/*kIsSync*/ false, CFemBoundaryDiscretization);
MOCHI_SETUP_ACTIVE_COLLISIONS_KINEMATICS_INST(/*kIsSync*/ true, CFemBoundaryDiscretization);
MOCHI_SETUP_ACTIVE_COLLISIONS_KINEMATICS_INST(/*kIsSync*/ false, CFemSurfaceDiscretization);
MOCHI_SETUP_ACTIVE_COLLISIONS_KINEMATICS_INST(/*kIsSync*/ true, CFemSurfaceDiscretization);
#undef MOCHI_SETUP_ACTIVE_COLLISIONS_KINEMATICS_INST

template <typename DiscretizationType>
void deformable::EvaluateAsyncContacts(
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
    [[maybe_unused]] Span<bool const> allowedContactElementMask) {
  MOCHI_PROFILE_SCOPE();

  // Match the responses even if there's nothing to evaluate, to free those of past colliders.
  outContacts.MatchResponses(MakeConstSpan(collisions));
  if (outContacts.Empty() && !collisions.HasContact()) {
    // Nothing to clear or evaluate.
    return;
  }

  struct CollisionEval {
    ContactParams pairParams;
    ContactEvalConfig config;
    VMatrix3x3r colliderFromLocal;
    bool reportsNonPotential = false;
  };

  struct Chunk {
    int collision = 0;
    Interval<int> points;
    real trustMargin = kInf;
    bool hasNonzeroNonPotential = false;
  };

  auto const config = MakeContactEvalConfigForColliding(
      simParams, reg, e, params.psdDRes, params.fittedSaturationHessian.contactFriction);
  bool const reportsNonPotential = ReportsContactNonPotentialTerms(params, simParams);
  bool const reportsTrustMargin = ReportsContactTrustMargin(params);
  bool const writesQueryForces = queryActiveContacts && params.assemRes;
  auto const worldFromLocalRotation = ToVMatrix3x3(rootTransform.worldFromLocal.GetRotation());

  // Count the contact points and chunks. The evaluation is parallel if its points fill more than
  // one task, and the chunks must be reserved: an array in the FILO allocator can't grow.
  int const numCollisions = isize(collisions);
  int numContactPoints = 0;
  int numChunks = 0;
  for (auto const& activeCollision : collisions) {
    int const numPoints = isize(activeCollision.collisionResult.sampleIndices);
    numContactPoints += numPoints;
    numChunks += (numPoints + kAsyncContactChunkSize - 1) / kAsyncContactChunkSize;
  }
  bool const isParallel = numContactPoints > kAsyncContactChunksPerTask * kAsyncContactChunkSize;

  // The index doesn't depend on the responses, so a task builds it while the contacts are set up
  // and evaluated in parallel. BuildIndex writes only the index, which the evaluation doesn't
  // read, and reads only the sample indices, which the evaluation doesn't write.
  auto const buildIndex = [&discretization, &collisions, &outContacts]() {
    discretization.Visit([&](auto const& disc) {
      outContacts.BuildIndex(
          MakeConstSpan(collisions),
          isize(disc.femElements),
          std::decay_t<decltype(disc)>::kNumQuads);
    });
  };

  TaskSemaphore indexBuilt;
  if (isParallel) {
    Schedule(indexBuilt, "BuildAsyncContactIndex", buildIndex);
  } else {
    buildIndex();
  }

  // Holds the evaluations and chunks of, e.g., 64 collisions and 350 chunks (90k contact points) in
  // single precision. More take a heap page.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 16 * 1024);
  DynamicArray<CollisionEval> evals(&allocator);
  evals.resize_noinit(numCollisions);
  DynamicArray<Chunk> chunks(&allocator);
  chunks.reserve(numChunks);

  // Set up the evaluation of each collision, and split its contact points into chunks.
  for (int collision = 0; collision < numCollisions; ++collision) {
    auto& query = collisions[collision].collisionResult;
    int const numPoints = isize(query.sampleIndices);
    if (numPoints == 0) {
      continue;
    }

    auto const collider = collisions[collision].colliderEntity;
    auto& eval = evals[collision];
    eval.pairParams = GetContactPairParams(reg, e, collider);
    eval.config = MakeContactEvalConfigForCollider(config, reg, collider, eval.pairParams);
    eval.reportsNonPotential = reportsNonPotential &&
        HasNonPotentialTerms(eval.pairParams, eval.config.validCollidingNormals);

    // The response is the gradient wrt the current contact points, so map it back through the
    // current collider frame even when explicit normals take the friction plane from the
    // stage-start frame.
    MOCHI_ASSERT(
        query.jacColliderFromWorld.size() == 1,
        "Collider transform must be shared by all sample points for async contact.");
    eval.colliderFromLocal = Dot3x3(query.jacColliderFromWorld[0], worldFromLocalRotation);

    outContacts.responses[collision].response.ResizeNoInit(
        numPoints, params.assemObj, params.assemRes, params.assemDRes);
    outContacts.responses[collision].nonPotential.ResizeNoInit(
        eval.reportsNonPotential ? numPoints : 0, true, true, false);
    if (writesQueryForces) {
      query.forcePerUnitArea.resize_noinit(numPoints);
    }

    for (int first = 0; first < numPoints; first += kAsyncContactChunkSize) {
      chunks.push_back(
          {.collision = collision,
           .points = {first, Min(first + kAsyncContactChunkSize, numPoints)}});
    }
  }

  // Evaluate the chunks, each with its own trust margin and nonzero flag, so that parallel tasks
  // share no writes.
  auto const evaluateChunk = [&](Chunk& chunk) {
    auto& query = collisions[chunk.collision].collisionResult;
    auto const& eval = evals[chunk.collision];
    auto& response = outContacts.responses[chunk.collision].response;
    auto* nonPotential =
        eval.reportsNonPotential ? &outContacts.responses[chunk.collision].nonPotential : nullptr;
    real trustMargin = kInf;
    ComputeCollisionResponseRange<GradTarget::Current>(
        chunk.points,
        query,
        eval.pairParams,
        eval.config,
        intState.dtStage,
        params.assemObj,
        params.assemRes,
        params.assemDRes,
        /*assemDForceAnchor*/ false,
        response,
        nonPotential,
        reportsTrustMargin ? &trustMargin : nullptr);

    // A local copy, which the stores below can't alias, lets the compiler keep the rotation in
    // registers.
    auto const colliderFromLocal = eval.colliderFromLocal;
    bool hasNonzeroNonPotential = false;
    for (int const point : chunk.points) {
      if (params.assemRes) {
        response.force[point] =
            TransformContactForceToCollidingLocal(colliderFromLocal, response.force[point]);
        if (writesQueryForces) {
          query.forcePerUnitArea[point] = response.force[point];
        }
      }
      if (params.assemDRes) {
        response.dforce[point] =
            TransformContactDForceToCollidingLocal(colliderFromLocal, response.dforce[point]);
      }
      if (nonPotential) {
        auto& nonPotentialForce = nonPotential->force[point];
        nonPotentialForce =
            TransformContactForceToCollidingLocal(colliderFromLocal, nonPotentialForce);
        hasNonzeroNonPotential |=
            nonPotential->energy[point] != 0.0 || nonPotentialForce != Real3{};
      }
    }

    chunk.trustMargin = trustMargin;
    chunk.hasNonzeroNonPotential = hasNonzeroNonPotential;
  };

  if (isParallel) {
    ParallelForEach("EvaluateAsyncContacts", chunks, kAsyncContactChunksPerTask, evaluateChunk);
  } else {
    for (auto& chunk : chunks) {
      evaluateChunk(chunk);
    }
  }

  outContacts.hasNonzeroNonPotential = false;
  for (auto const& chunk : chunks) {
    outTrustMargin = Min(outTrustMargin, chunk.trustMargin);
    outContacts.hasNonzeroNonPotential |= chunk.hasNonzeroNonPotential;
  }

  indexBuilt.Wait();

#if MOCHI_ASSERT_VERBOSE_ENABLED
  if (!allowedContactElementMask.empty() && !outContacts.Empty()) {
    auto const activeSubset = outContacts.ViewActiveElementSubset();
    MOCHI_ASSERT_VERBOSE(
        allowedContactElementMask.size() == activeSubset.isElementActive.size(),
        "Allowed contact element mask size must match the number of contact elements.");
    for (int const contactElementIndex : activeSubset.activeElementIndices) {
      MOCHI_ASSERT_VERBOSE(
          allowedContactElementMask[contactElementIndex],
          "Active contact element is outside the allowed contact element set.");
    }
  }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED
}

template void deformable::EvaluateAsyncContacts<CFemBoundaryDiscretization>(
    ContactAssemblyReg,
    entt::entity,
    CSimulationParams const&,
    ecs::OptionalTag<TagQueryActiveContacts>,
    CFemBoundaryDiscretization const&,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>&,
    CTimeIntegratorState const&,
    CRootTransform const&,
    AssemblyParams const&,
    CDeformableAsyncContactResponses&,
    real&,
    Span<bool const>);

template <typename ActorTag, typename DiscretizationType>
void deformable::AssembleAsyncContact(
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
    CActorSnle& outActorSnle) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(params.assemObj || params.assemRes || params.assemDRes, "Must assemble something");

  EvaluateAsyncContacts(
      reg,
      e,
      simParams.value,
      queryActiveContacts,
      femDisc,
      collisions,
      intState,
      rootTransform,
      params,
      outContacts,
      outActorSnle.trustMargin);

  if (outContacts.Empty()) {
    return;
  }

  AssemblyResults<real> results{
      .outObj = &outActorSnle.objective,
      .outRes = AsView(outActorSnle.fullResidual),
      .outDRes = AsView(outActorSnle.fullDResidual),
      .params = params};

  femDisc.Visit([&](auto const& disc) {
    using ElementT = typename std::decay_t<decltype(disc)>::ElementT;
    int constexpr kNumFields =
        std::is_same_v<ActorTag, TagRodActor> ? fem::kNumRodFields : ElementT::kSpaceDim;

    auto const elements = MakeConstSpan(disc.femElements);
    AssembleObjResDRes<ElementT, kNumFields>(
        contactL2g,
        contactNbs,
        MakeBatchedAsyncContactOp<ElementT, kNumFields>(
            elements, MakeConstSpan(collisions), outContacts, Span<real const>{}),
        results,
        outContacts.ViewActiveElementSubset());
    AssembleContactNonPotentialTerms<ElementT, kNumFields>(
        contactL2g,
        contactNbs,
        elements,
        MakeConstSpan(collisions),
        outContacts,
        Span<real const>{},
        outActorSnle);
  });
}

#define MOCHI_ASSEMBLE_ASYNC_CONTACT_INST(ACTOR_TAG, DISCRETIZATION_TYPE)         \
  template void deformable::AssembleAsyncContact<ACTOR_TAG, DISCRETIZATION_TYPE>( \
      AssemblyParams const&,                                                      \
      entt::entity,                                                               \
      ecs::Included<ACTOR_TAG, TagUseContact>,                                    \
      ecs::Excluded<TagUseDeformableContactSkin>,                                 \
      ecs::OptionalTag<TagQueryActiveContacts>,                                   \
      ecs::CtxGlobal<CSimulationParams const>,                                    \
      CTimeIntegratorState const&,                                                \
      ContactAssemblyReg,                                                         \
      DISCRETIZATION_TYPE const&,                                                 \
      CContactLocal2GlobalMap const&,                                             \
      CContactNodalBasedStructure const&,                                         \
      CActiveCollisions</*kIsSync*/ false, TimeStep::Current>&,                   \
      CRootTransform const&,                                                      \
      CDeformableAsyncContactResponses&,                                          \
      CActorSnle&);
MOCHI_ASSEMBLE_ASYNC_CONTACT_INST(TagShellActor, CFemSurfaceDiscretization);
MOCHI_ASSEMBLE_ASYNC_CONTACT_INST(TagRodActor, CFemSegmentDiscretization);
#undef MOCHI_ASSEMBLE_ASYNC_CONTACT_INST

template <typename ActorTag, typename DiscretizationType>
void deformable::SetupCollidingJacobians(
    ecs::Included<ActorTag>,
    ecs::Excluded<TagRomActor, TagNestedSoftActor, TagUseDeformableContactSkin>,
    DiscretizationType const& discretization,
    CRootTransform const& transform,
    CDofOffset const& dofOffset,
    CCollJacs<CollRole::Colliding>& outJacobians) {
  MOCHI_PROFILE_SCOPE();

  int constexpr kNumFields = std::is_same_v<ActorTag, TagRodActor> ? 4 : 3;

  discretization.Visit([&](auto const& discretizationImpl) {
    using DiscretizationT = std::decay_t<decltype(discretizationImpl)>;

    // Define shared differentiable maps
    DMapDeformable<kNumFields> dsoft(0, dofOffset.dofsOffset);
    DMapRTConst dtransform(transform.worldFromLocal);

    // Find all the Sync jacs
    MOCHI_FILO_STACK_ALLOCATOR(tempAlloc, 256 * sizeof(JacData*)); // Probably more than enough
    DynamicArray<JacData*> syncJacs(&tempAlloc);
    syncJacs.reserve(outJacobians.size());
    for (int i = 0; i < isize(outJacobians); ++i) {
      if (outJacobians[i].isSync) {
        syncJacs.push_back(&outJacobians[i]);
      }
    }

    // Compute Jacobians (in parallel if there are several)
    int constexpr kMinPerTask = 2;
    ParallelForEach(
        "deformable::SetupCollidingJacobians Range", syncJacs, kMinPerTask, [&](JacData* jac) {
          MOCHI_ASSERT_VERBOSE(jac->isSync);

          // Create differentiable map
          using DQuad = DMapQuad<typename DiscretizationT::ElementT>;
          DQuad dquad(discretizationImpl.femElements, jac->query->jacColliderFromWorld);
          DMap<DQuad, DMapRTConst, DMapDeformable<kNumFields>> dmap(&dquad, &dtransform, &dsoft);

          auto jacs = jac->PrepareJacs(1);
          dmap.GetJac(jac->query->sampleIndices, jacs, jac->JacScratch());
          jacs[0].CompressIndices();
        });
  });
}

#define MOCHI_SETUP_COLLIDING_JACOBIANS_INST(ACTOR_TAG, DISCRETIZATION_TYPE)         \
  template void deformable::SetupCollidingJacobians<ACTOR_TAG, DISCRETIZATION_TYPE>( \
      ecs::Included<ACTOR_TAG>,                                                      \
      ecs::Excluded<TagRomActor, TagNestedSoftActor, TagUseDeformableContactSkin>,   \
      DISCRETIZATION_TYPE const& discretization,                                     \
      CRootTransform const& transform,                                               \
      CDofOffset const& dofOffset,                                                   \
      CCollJacs<CollRole::Colliding>& outJacobians);
MOCHI_SETUP_COLLIDING_JACOBIANS_INST(TagSoftActor, CFemBoundaryDiscretization);
MOCHI_SETUP_COLLIDING_JACOBIANS_INST(TagShellActor, CFemSurfaceDiscretization);
MOCHI_SETUP_COLLIDING_JACOBIANS_INST(TagRodActor, CFemSegmentDiscretization);

void deformable::SetupColliderJacobians(
    [[maybe_unused]] ecs::OptionalTag<TagSoftActor> isSoftActor,
    [[maybe_unused]] ecs::OptionalTag<TagShellActor> isShellActor,
    [[maybe_unused]] ecs::OptionalTag<TagRodActor> isRodActor,
    ecs::OptionalTag<TagRomActor> isRomActor,
    CDofOffset const& dofOffset,
    CCollJacs<CollRole::Collider>& outJacobians) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(
      isSoftActor || isShellActor || isRodActor,
      "Invalid actor type for deformable::SetupColliderJacobians.");

  // Create differentiable map
  DMapInverse dinvmap(0, dofOffset.dofsOffset, isRomActor);
  DMap<DMapInverse> dmap(&dinvmap);

  // Compute Jacobians
  for (auto& jac : outJacobians) {
    dinvmap.SetData(jac.query);
    auto jacs = jac.PrepareJacs(1);
    dmap.GetJac({}, jacs);
    jacs[0].CompressIndices();
  }
}

void deformable::EmplaceContactComponents(
    entt::registry& reg,
    entt::entity e,
    int numContactPartitions) {
  if (auto const* boundary = ecs::TryGet<CFemBoundaryDiscretization const>(reg, e)) {
    reg.emplace<CContactQuadratureWeights>(e, *boundary);
  } else if (auto const* surface = ecs::TryGet<CFemSurfaceDiscretization const>(reg, e)) {
    reg.emplace<CContactQuadratureWeights>(e, *surface);
  } else {
    reg.emplace<CContactQuadratureWeights>(e, ecs::Get<CFemSegmentDiscretization const>(reg, e));
  }

  int const numCollidingSamples = isize(ecs::Get<CContactQuadratureWeights const>(reg, e).View());
  reg.emplace<TagUseContact>(e);
  reg.emplace<CConservativePotentialColliders</*kIsSync*/ false>>(e);
  reg.emplace<CConservativePotentialColliders</*kIsSync*/ true>>(e);
  reg.emplace<CPotentialColliders</*kIsSync*/ false>>(e);
  reg.emplace<CPotentialColliders</*kIsSync*/ true>>(e);
  reg.emplace<CContactSamples<TimeStep::Current>>(e, numCollidingSamples);
  reg.emplace<CContactSamples<TimeStep::StageStart>>(e, numCollidingSamples);
  EmplaceFrictionAnchors(reg, e);
  reg.emplace<CFrictionAnchorClearRequest>(e);
  reg.emplace<CContactCorrespondence</*kIsSync*/ false>>(e, numCollidingSamples);
  reg.emplace<CContactCorrespondence</*kIsSync*/ true>>(e, numCollidingSamples);
  reg.emplace<CActiveCollisions</*kIsSync*/ false, TimeStep::Current>>(e, numContactPartitions);
  reg.emplace<CActiveCollisions</*kIsSync*/ false, TimeStep::StageStart>>(e, numContactPartitions);
  reg.emplace<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(e, numContactPartitions);
  reg.emplace<CActiveCollisions</*kIsSync*/ true, TimeStep::StageStart>>(e, numContactPartitions);
  reg.emplace<CCollJacs<CollRole::Colliding>>(e);
}

void mochi::deformable::RecordRigidTransformEval(
    CRigidTransformEval const& eval,
    CRecordingData& outData) {
  WriteTransformAttributes("pivotEvalTranslation", "pivotEvalRotation", eval.value, outData);
}

void mochi::deformable::RecordState(
    CDisplacementSlice<real, TimeStep::Current> const* disp,
    CVelocitySlice<real, TimeStep::Current> const& vel,
    CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const* dispSkinned,
    CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned> const* velSkinned,
    CRodPose<TimeStep::Current> const* rodPose,
    [[maybe_unused]] ecs::OptionalTag<TagSoftActor> isSoft,
    [[maybe_unused]] ecs::OptionalTag<TagShellActor> isShell,
    ecs::OptionalTag<TagRodActor> isRod,
    CRecordingData& outData) {
  MOCHI_ASSERT_VERBOSE(
      (isSoft.hasTag + isShell.hasTag + isRod.hasTag) == 1,
      "Deformable recording requires exactly one deformable actor tag");

  // Get displacement data from either the displacement slice or the rod pose
  Span<real const> dispSpan;
  if (disp) {
    dispSpan = disp->value.GetConstSpan();
  } else if (rodPose) {
    dispSpan = rodPose->value.displacements.GetConstSpan();
  } else {
    MOCHI_ASSERT(false, "Expected either CDisplacementSlice or CRodPose");
    return;
  }

  int const dofsPerNode = isRod ? 4 : 3;
  MOCHI_ASSERT(
      isize(dispSpan) % dofsPerNode == 0, "Unexpected number of displacement values per node");
  int const numNodes = isize(dispSpan) / dofsPerNode;
  // Displacements of the default layer
  int const dims[2] = {numNodes, dofsPerNode};
  RecordDataset("displacement", dims, dispSpan, outData);

  // Velocities of the default layer
  MOCHI_ASSERT(
      vel.value.size() % dofsPerNode == 0, "Unexpected number of velocity values per node");
  MOCHI_ASSERT(isize(vel.value) == isize(dispSpan), "Displacement/velocity size mismatch");
  RecordDataset("velocity", dims, vel.value.GetConstSpan(), outData);

  // Displacements of the skinned layer
  if (dispSkinned) {
    MOCHI_ASSERT_VERBOSE(isSoft, "Skinned displacements are only supported for soft actors");
    MOCHI_ASSERT(dispSkinned->value.size() % 3 == 0, "Expected 3 values per node");
    MOCHI_ASSERT(isize(dispSkinned->value) == isize(dispSpan), "Size mismatch");
    RecordDataset("displacementSkinned", dims, dispSkinned->value.GetConstSpan(), outData);
  }

  // Velocities of the skinned layer
  if (velSkinned) {
    MOCHI_ASSERT_VERBOSE(isSoft, "Skinned velocities are only supported for soft actors");
    MOCHI_ASSERT(velSkinned->value.size() % 3 == 0, "Expected 3 values per node");
    MOCHI_ASSERT(isize(velSkinned->value) == isize(dispSpan), "Size mismatch");
    RecordDataset("velocitySkinned", dims, velSkinned->value.GetConstSpan(), outData);
  }

  // Element frame axes (rod actors only — read from CRodPose<Current>)
  if (rodPose) {
    MOCHI_ASSERT_VERBOSE(isRod, "Rod pose is only supported for rod actors");
    int const numElements = isize(rodPose->value.frameAxes);
    MOCHI_ASSERT_VERBOSE(
        numElements == numNodes - 1 || numElements == numNodes,
        "Element/node number mismatch for rod actor");
    int const axesDims[2] = {numElements, 3};
    RecordDataset(
        "elementFrameAxes", axesDims, Flatten(MakeSpan(rodPose->value.frameAxes)), outData);
  }
}

void mochi::deformable::RecordingPipeline(entt::registry& reg, Span<entt::entity const> entities) {
  ecs::InvokeForEach(&RecordState, reg, entities);
  ecs::InvokeForEach(&RecordRigidTransformEval, reg, entities);
}
