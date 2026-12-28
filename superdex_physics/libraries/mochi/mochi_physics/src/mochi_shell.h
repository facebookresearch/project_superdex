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

#include "mochi_common_components.h"
#include "mochi_contact.h"
#include "mochi_discretization_components.h"
#include "mochi_discretization_functions.h"
#include "mochi_ecs.h"
#include "mochi_ecs_utils.h"
#include "mochi_materials.h"
#include "mochi_shape.h"
#include "mochi_simulation.h"
#include "mochi_sleep.h"
#include "mochi_snle.h"

#include <mochi_core/element_operations/element_assembler.h>
#include <mochi_core/element_operations/fem_gravity.h>
#include <mochi_core/element_operations/fem_inertia.h>
#include <mochi_core/element_operations/fem_shell.h>
#include <mochi_core/elements/eval_point.h>
#include <mochi_core/elements/triangular/finite_element.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/linear_algebra/matrix_fwd.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/transform_rt.h>

#include <algorithm>

namespace mochi {
// Shell creation params that are consumed during InitShellActor and cannot be recovered from the
// ECS afterward. Used for lossless prefab export.
struct CShellExportParams : NoCopy {
  ActorBoundaryElementType contactElementType = ActorBoundaryElementType::Default;
};

/**
 * @brief Plastic state of each element of a shell actor with bending or membrane plasticity (see
 * ShellMaterialParams::bendingYieldEnergyDensity and membraneYieldEnergyDensity): its plastic
 * curvature strain [1/m] and plastic membrane strain, with one component per edge of its triangle,
 * and their accumulated plastic strains, which harden them (see fem::BatchShellPlasticity). The
 * arrays of a mode are empty unless it is plastic. It is the committed state that the last step
 * used, zero at creation.
 *
 * @details Every stage, Newton iteration and line-search trial of a step evaluates the incremental
 * potential from it. The return to a completed step's endpoint is deferred until the next solve
 * or until a pose setter would overwrite that endpoint. Intermediate pose edits are not steps.
 * A solve-free assembly uses the same history as the completed step. If any stage diverges,
 * the shell and its plastic state reset together at step end.
 *
 * @note Capture preserves both the history and whether the current pose is a solved endpoint.
 * Recentering and rigid motion do not change either.
 */
struct CShellPlasticState : NoCopy {
  DynamicArray<Real3> plasticCurvatureStrain;
  DynamicArray<real> accumulatedPlasticCurvatureStrain;
  DynamicArray<Real3> plasticMembraneStrain;
  DynamicArray<real> accumulatedPlasticMembraneStrain;
  bool hasPendingReturn = false;

  // Allocates the zero state of the plastic modes.
  void Resize(int numElements, bool hasMembranePlasticity, bool hasBendingPlasticity) {
    if (hasMembranePlasticity) {
      plasticMembraneStrain.resize(numElements, Real3{});
      accumulatedPlasticMembraneStrain.resize(numElements, 0_r);
    }
    if (hasBendingPlasticity) {
      plasticCurvatureStrain.resize(numElements, Real3{});
      accumulatedPlasticCurvatureStrain.resize(numElements, 0_r);
    }
  }

  void SetZero() {
    std::ranges::fill(plasticCurvatureStrain, Real3{});
    std::ranges::fill(accumulatedPlasticCurvatureStrain, 0_r);
    std::ranges::fill(plasticMembraneStrain, Real3{});
    std::ranges::fill(accumulatedPlasticMembraneStrain, 0_r);
    hasPendingReturn = false;
  }

  MOCHI_STRUCT_BEGIN(mochi::CShellPlasticState);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_FIELD(plasticCurvatureStrain);
  MOCHI_FIELD(accumulatedPlasticCurvatureStrain);
  MOCHI_FIELD(plasticMembraneStrain);
  MOCHI_FIELD(accumulatedPlasticMembraneStrain);
  MOCHI_FIELD(hasPendingReturn);
  MOCHI_STRUCT_END();
};

/// @brief Plasticity of the membrane or bending of a shell actor: its material parameters (see
/// ShellMaterialParams) and committed plastic state (see CShellPlasticState), empty if elastic.
struct ShellPlasticity {
  real yieldEnergyDensity = 0_r;
  real postYieldStiffnessFraction = 0_r;
  Span<Real3 const> plasticStrain;
  Span<real const> accumulatedPlasticStrain;

  [[nodiscard]] bool IsPlastic() const {
    return !plasticStrain.empty();
  }

  [[nodiscard]] bool HasOneEntryPerElement(int numElements) const {
    return !IsPlastic() ||
        (isize(plasticStrain) == numElements && isize(accumulatedPlasticStrain) == numElements);
  }
};
} // namespace mochi

namespace mochi::shell {

int constexpr kNumStencilNodes = fem::kBendingStencilNodes;

/** @brief Alias for the 6-node shell bending assembly stencil tag. */
using ShellStencilElement = fem::ShellStencilElement;

/** @brief Alias for the 3-node shell triangle sub-stencil tag. */
using ShellTriangleElement = fem::ShellTriangleElement;

// Discretization info
using FemInfo = CFemSurfaceDiscretizationP1Q1;

// Global nodes of the bending stencils of a batch of elements, with kSentinelIndex for missing
// hinge nodes, from the padded stencil DoFs @p indicesFlat.
template <int kBatchSize>
[[nodiscard]] NdArray<int, fem::kBendingStencilNodes, kBatchSize> GatherStencilGlobalNodes(
    Span<int const> indicesFlat,
    NdArray<int, kBatchSize> const& elemIndices) {
  NdArray<int, fem::kBendingStencilNodes, kBatchSize> stencilGlobalNodes MOCHI_NO_INIT;
  for (int b = 0; b < kBatchSize; ++b) {
    auto const stencil = fem::GlobalStencilIndices(
        indicesFlat.subspan(elemIndices[b] * fem::kBendingStencilDofs, fem::kBendingStencilDofs));
    for (int n = 0; n < fem::kBendingStencilNodes; ++n) {
      stencilGlobalNodes[n][b] = stencil[n];
    }
  }
  return stencilGlobalNodes;
}

// Gathers the plasticity of a batch of elements into @p outBatch, and returns it, or null if
// elastic.
template <int kBatchSize>
[[nodiscard]] fem::BatchShellPlasticity<kBatchSize>* GatherShellPlasticity(
    ShellPlasticity const& plasticity,
    NdArray<int, kBatchSize> const& elemIndices,
    fem::BatchShellPlasticity<kBatchSize>& outBatch) {
  if (!plasticity.IsPlastic()) {
    return nullptr;
  }
  outBatch = fem::GatherPlasticity<kBatchSize, fem::kTriangleNodes>(
      plasticity.yieldEnergyDensity,
      plasticity.postYieldStiffnessFraction,
      Flatten(plasticity.plasticStrain),
      plasticity.accumulatedPlasticStrain,
      elemIndices);
  return &outBatch;
}

/**
 * @brief Creates a batched shell assembly operator composing stress (membrane + bending), gravity,
 * inertia and damping into a single ElOpFnType over the 6-node bending stencil.
 *
 * @note Inertia and mass damping use each triangle's mass matrix in closed form; their dresidual is
 * that matrix scaled by 1/dt² + @p massDampingScale.
 *
 * @note Gravity, inertia and mass damping operate on the 3-node triangle sub-stencil (nodes 0–2,
 * DoFs 0–8). Their 9-DoF contributions are extracted from / accumulated into the 18-DoF stencil
 * vectors. Stress (membrane + bending) operates on the full 6-node stencil.
 *
 * @param[in] meshNodes Rest positions of the shell's simulation mesh, not its contact skin.
 * @param[in] predTarget Predicted target u₀ + dt·v₀ of each DoF. Read only for a finite @p dtStage,
 * for the objective and residual.
 * @param[in] membranePlasticity, bendingPlasticity Membrane and bending plasticity, whose plastic
 * states have one entry per element. Empty if elastic.
 */
template <typename TriElementT>
[[nodiscard]] ElOpFnType<ShellStencilElement> MakeBatchedBodyOp(
    Span<TriElementT const> triElements,
    Span<Real3 const> meshNodes,
    bool hasGravity,
    real membraneLambda,
    real membraneMu,
    real bendingAlpha,
    real bendingBeta,
    real membraneCollapseBarrierStiffness,
    real membraneStrainStiffeningStiffness,
    Real3 gravity,
    real arealDensity,
    Span<real const> predTarget,
    Span<real const> stageStartDispl,
    real dtStage,
    real massDampingScale,
    real stiffnessDampingFactor,
    ShellPlasticity const& membranePlasticity = {},
    ShellPlasticity const& bendingPlasticity = {}) {
  static_assert(TriElementT::kSpaceDim == ShellTriangleElement::kSpaceDim);
  static_assert(TriElementT::kNumDofs == ShellTriangleElement::kNumDofs);
  MOCHI_ASSERT_VERBOSE(
      membranePlasticity.HasOneEntryPerElement(isize(triElements)) &&
          bendingPlasticity.HasOneEntryPerElement(isize(triElements)),
      "The plastic states have one entry per element.");
  constexpr int kBatchSize = kDefaultFemBatchSize;
  constexpr int kStencilDofs = fem::kBendingStencilDofs;
  real const dtfi2 = 1_r / Sqr(dtStage);

  // Inertia vanishes in quasistatic steps, whose time step is infinite.
  bool const hasInertia = IsFinite(dtStage);
  bool const hasMassDamping = hasInertia && massDampingScale > 0_r;
  bool const hasStiffnessDamping = stiffnessDampingFactor > 0_r;

  real const massDResScale = arealDensity * (dtfi2 + massDampingScale);

  return [= /*All copies are inexpensive*/](
             NdArray<int, kBatchSize> const& elemIndices,
             Span<int const> indicesFlat,
             fem::BatchElementVector<kBatchSize, ShellStencilElement> const& displ,
             BatchDouble<kBatchSize>* outEnergy,
             fem::BatchElementVector<kBatchSize, ShellStencilElement>* outRes,
             fem::BatchElementMatrix<kBatchSize, ShellStencilElement>* outDRes,
             bool projectPsd) -> bool {
    bool out = false;

    // --- Gather the stencil global nodes and the stage-start displacements once ---
    //
    // Stress uses the global nodes of the full 6-node bending stencil. Stiffness damping reads the
    // stage-start displacement of the full stencil (18 DoFs), and its strain also feeds the stress
    // tangent, so it is gathered on every evaluation. Without stiffness damping, only the
    // triangle's (its first 9 DoFs) is gathered, for the gravity energy and the mass damping energy
    // and residual.
    auto const stencilGlobalNodes = GatherStencilGlobalNodes<kBatchSize>(indicesFlat, elemIndices);
    fem::BatchElementVector<kBatchSize, ShellStencilElement> stageStartDispBatch MOCHI_NO_INIT;
    if (hasStiffnessDamping) {
      fem::GatherBatchElementVector<kBatchSize, ShellStencilElement>(
          indicesFlat, elemIndices, stageStartDispl, stageStartDispBatch);
    } else if ((hasGravity && outEnergy) || (hasMassDamping && (outEnergy || outRes))) {
      fem::
          GatherBatchElementVector<kBatchSize, ShellTriangleElement, fem::kSpaceDim3, kStencilDofs>(
              indicesFlat, elemIndices, stageStartDispl, stageStartDispBatch);
    }

    // --- Gravity, inertia and mass damping on the 3-node triangle sub-stencil (DoFs 0-8) ---
    if (outEnergy || outRes) {
      // Nodes 0-2 (DoFs 0-8) of the bending stencil are the triangle vertices.
      if (hasGravity) {
        out |= fem::GravityWork<kBatchSize>(
            elemIndices,
            triElements,
            displ,
            stageStartDispBatch,
            outEnergy,
            outRes,
            gravity,
            arealDensity);
      }

      if (hasInertia) {
        // Gather the predicted target with the stride-18 padded L2G. GatherBatchElementVector reads
        // only the first 3 nodes at the stride-18 offsets. The vector is stencil-sized to match
        // `displ`; InertiaWork uses only its first 9 entries.
        fem::BatchElementVector<kBatchSize, ShellStencilElement> predTargetBatch MOCHI_NO_INIT;
        fem::GatherBatchElementVector<
            kBatchSize,
            ShellTriangleElement,
            fem::kSpaceDim3,
            kStencilDofs>(indicesFlat, elemIndices, predTarget, predTargetBatch);
        out |= fem::InertiaWork<kBatchSize>(
            elemIndices,
            triElements,
            displ,
            predTargetBatch,
            outEnergy,
            outRes,
            arealDensity,
            dtfi2);
      }

      if (hasMassDamping) {
        // Mass damping: α/dt · M · (d - d_stageStart). Reuse the triangle's gathered stage-start
        // displacement above.
        out |= fem::InertiaWork<kBatchSize>(
            elemIndices,
            triElements,
            displ,
            stageStartDispBatch,
            outEnergy,
            outRes,
            arealDensity,
            massDampingScale);
      }
    }

    // --- Stress (membrane + bending) on the full 6-node stencil ---
    fem::BatchShellPlasticity<kBatchSize> membraneBatch MOCHI_NO_INIT;
    fem::BatchShellPlasticity<kBatchSize> bendingBatch MOCHI_NO_INIT;
    out |= fem::ShellWork<kBatchSize>(
        stencilGlobalNodes,
        meshNodes,
        displ,
        outEnergy,
        outRes,
        outDRes,
        membraneLambda,
        membraneMu,
        bendingAlpha,
        bendingBeta,
        membraneCollapseBarrierStiffness,
        membraneStrainStiffeningStiffness,
        projectPsd,
        stiffnessDampingFactor,
        hasStiffnessDamping ? &stageStartDispBatch : nullptr,
        GatherShellPlasticity<kBatchSize>(membranePlasticity, elemIndices, membraneBatch),
        GatherShellPlasticity<kBatchSize>(bendingPlasticity, elemIndices, bendingBatch));

    // --- Inertia and mass-damping dresidual on the 3-node triangle sub-stencil ---
    if (hasInertia && outDRes) {
      out |= fem::AddMassToDRes<kBatchSize, ShellStencilElement>(
          elemIndices, triElements, massDResScale, *outDRes);
    }

    return out;
  };
}

// Assemble just the volume term into CActorSnle.
void AssembleBody(
    AssemblyParams const& params, // external parameter
    ecs::Included<TagShellActor>,
    ecs::CtxGlobal<CSceneGravity const> sceneGravity,
    ecs::OptionalTag<TagUseGravity> hasGravityTag,
    CLocal2GlobalMap const& l2g,
    CNodalBasedStructure const& nbs,
    CTriangularMesh const& triMesh,
    CFemSurfaceDiscretizationP1Q1 const& femSurfDisc,
    CRootTransform const& rootTransform,
    CShellMaterialParams const& materialParams,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::Current> const& currDispl,
    CDisplacementSlice<real, TimeStep::StageStart> const& stageStartDispl,
    CVelocitySlice<real, TimeStep::StageStart> const& stageStartVel,
    CExternalForces const& externalForces,
    CShellPlasticState const* plasticState,
    CActorSnle& outActorSnle);

/**
 * @brief Returns the plastic state of a shell actor with bending or membrane plasticity to its
 * current displacement (see CShellPlasticState): the plastic state that a step ending there reaches
 * from it.
 *
 * @note Called at the start of a solving step, including after an externally imposed pose, or
 * before a setter overwrites the endpoint of a completed step.
 */
void AdvanceShellPlasticity(
    ecs::Included<TagShellActor>,
    CLocal2GlobalMap const& l2g,
    CTriangularMesh const& triMesh,
    CShellMaterialParams const& materialParams,
    CDisplacementSlice<real, TimeStep::Current> const& currDispl,
    CShellPlasticState& inOutPlasticState);

// Called after validating a pose edit, before overwriting the only copy of the solved endpoint.
void CommitPendingPlasticity(entt::registry& reg, entt::entity actor);

/**
 * @brief Add per-DoF external forces to the residual and objective for a shell actor with
 * 3 translational DoFs per node.
 *
 * @param[in] externalForces Sparse external-force component (DoF indices and force values in
 * world coordinates).
 * @param[in] worldFromLocal Rigid transform from the actor's local frame to world.
 * @param[in] displacements Current displacement DoFs in the actor's local frame.
 * @param[in] stageStartDisplacements Stage-start displacement DoFs in the actor's local frame.
 * @param[in,out] outObj Objective accumulator. If non-null, `dot(displacement -
 * stageStartDisplacement, force)` (in local coordinates) is subtracted from it.
 * @param[in,out] outRes Residual accumulator. If non-null, the local-frame force is subtracted
 * from the residual entries at the affected DoFs.
 *
 * @note Force values are interpreted as world-frame Cartesian forces and are rotated into the
 * actor's local frame before being applied.
 */
void AddExternalForces(
    CExternalForces const& externalForces,
    TransformRT const& worldFromLocal,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> stageStartDisplacements,
    double* outObj,
    ColumnVectorView<real>* outRes);

//////////////// TODO: The following may be combine-able with soft-FEM counterparts. //////////////

void EntityIncrementStep(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagShellActor>,
    CDisplacementSlice<real, TimeStep::Current> const& currDispl,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CDisplacementSlice<real, TimeStep::Previous>& prevDispl,
    CVelocitySlice<real, TimeStep::Previous>& prevVel);

/*
 * Reconstructs the begin-of-step @ref TimeStep::Previous state from the integration history if
 * history is present and the integration method allows, otherwise it estimates the state from
 * constant velocity.
 */
void EntityReconstructPreviousStep(
    ecs::Included<TagShellActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CDisplacementSlice<real, TimeStep::Current> const& currDispl,
    CVelocitySlice<real, TimeStep::Current> const& currVel,
    CIntegrationDisplacementSlices const& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default> const& intVels,
    CDisplacementSlice<real, TimeStep::Previous>& outPrevDispl,
    CVelocitySlice<real, TimeStep::Previous>& outPrevVel);

// Recenter the local frame on the pivot node. The pivot carries no rotation, so only translation is
// recentered.
void RecenterSolutionUsingPivotNode(
    ecs::Included<TagShellActor>,
    CRecenteringParams const& params,
    CRecenteringPivotNode const& pivot,
    CRootTransform& root,
    CDisplacementSlice<real, TimeStep::Current>& currDispl,
    CDisplacementSlice<real, TimeStep::Previous>& prevDispl,
    CIntegrationDisplacementSlices& intDispls,
    CBoundingVolume& bounds);

void EntityPreFirstStage(
    ecs::Included<TagShellActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::Previous> const& prevDispl,
    CVelocitySlice<real, TimeStep::Previous> const& prevVel,
    CIntegrationDisplacementSlices& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels);

void EntityPreStage(
    ecs::Included<TagShellActor>,
    CTimeIntegratorState const& intState,
    CIntegrationDisplacementSlices& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CDisplacementSlice<real, TimeStep::StageStart>& stageStartDispl,
    CVelocitySlice<real, TimeStep::StageStart>& stageStartVel);

void EntityPostStage(
    ecs::Included<TagShellActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::StageStart> const& stageStartDispl,
    CDisplacementSlice<real, TimeStep::Current>& currDispl,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CIntegrationDisplacementSlices& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels);

void EntityPostLastStage(
    ecs::Included<TagShellActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::Current>& currDispl,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CIntegrationDisplacementSlices& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CShellPlasticState* plasticState);

void EntityPostNewSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagShellActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& actorDofInfo,
    CDisplacementSlice<real, TimeStep::Current>& currSol);

void EntityPostNewIncrement(
    ColumnVectorView<real const> reference,
    ColumnVectorView<real const> increment,
    ecs::Included<TagShellActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& actorDofInfo,
    CDisplacementSlice<real, TimeStep::Current>& currSol);

void EntityGetSolution(
    ColumnVectorView<real> outSolution,
    ecs::Included<TagShellActor>,
    CDisplacementSlice<real, TimeStep::Current> const& currSol);

void EntitySetSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagShellActor>,
    CDisplacementSlice<real, TimeStep::Current>& currSol);

// TODO: Consider adding this as a case in ActorInterfaceImpl::SetMaterialParams once the shell
// implementation matures.
inline void SetMaterialParams(
    ShellMaterialParams const& inParams,
    CShellMaterialParams& outMaterial) {
  outMaterial = inParams;
}

// Update CBoundingVolume.localShape based on the deformation of the shell. kStep selects the
// displacement state used to compute the bounds.
template <TimeStep kStep>
void UpdateBounds(
    ecs::Included<TagShellActor>,
    ecs::Excluded<TagUseDeformableContactSkin>,
    CTriangularMesh const& meshComponent,
    CFinalDisplacementRef<kStep> const& solComponent,
    CPointCloudColliderParams const* pointCloudColliderParams,
    CBoundingVolume& outBounds) {
  static_assert(kStep == TimeStep::Current || kStep == TimeStep::StageStart);
  MOCHI_PROFILE_SCOPE();

  auto const nodeDisplacements = Unflatten<Real3 const>(solComponent.value.GetConstSpan());
  Aabb bounds =
      CalcAabbWithDisplacements(meshComponent.mesh->GetNodeCoordinates(), nodeDisplacements);
  if (pointCloudColliderParams) {
    bounds = GetAabb(ExpandShape(GetObb(bounds), pointCloudColliderParams->radius));
  }
  outBounds.localShape = GetObb(bounds);
}

void InitializeOnce(entt::registry& reg);

// The collider type a shell actor uses: ColliderType::Auto resolves to ColliderType::PointCloud.
[[nodiscard]] inline ColliderType ResolveColliderType(ColliderType colliderType) {
  return colliderType == ColliderType::Auto ? ColliderType::PointCloud : colliderType;
}

// Get the mass of a shell actor.
[[nodiscard]] real GetActorMass(entt::registry const& reg, entt::entity actor);

// Validate ShellMaterialParams for physical admissibility:
//  - All fields finite.
//  - membraneMu > 0 and membraneLambda > -membraneMu (positive 2D bulk modulus
//    membraneLambda + membraneMu).
//  - bendingBeta > 0 and bendingAlpha > -bendingBeta / 2 (analogous bound for bending
//    coefficients).
//  - arealDensity > 0.
//  - massDampingCoefficient >= 0.
//  - stiffnessDampingCoefficient >= 0.
//  - membraneCollapseBarrierScale >= 0.
//  - membraneStrainStiffeningScale >= 0.
//  - bendingYieldEnergyDensity, if set, > 0.
//  - 0 <= bendingPostYieldStiffnessFraction < 1.
//  - membraneYieldEnergyDensity, if set, > 0.
//  - 0 <= membranePostYieldStiffnessFraction < 1.
void ValidateShellMaterialParams(ShellMaterialParams const& params, Error& error);

} // namespace mochi::shell
