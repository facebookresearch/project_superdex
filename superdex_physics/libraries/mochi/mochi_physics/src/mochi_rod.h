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
#include "mochi_ecs.h"
#include "mochi_physics/mochi_physics_experimental.h"
#include "mochi_rod_pose.h"
#include "mochi_simulation.h"
#include "mochi_sleep.h"
#include "mochi_snle.h"

#include <mochi_core/element_operations/element_assembler.h>
#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/linear_algebra/sparse_matrix.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/graph.h>

#include <algorithm>
#include <memory>
#include <utility>

namespace mochi {

// Precomputed data for embedding a triangular mesh into a rod's element frames. Each surface node
// is expressed as a weighted blend of affine transformations from nearby rod elements. The affine
// transformation for each (surface node, element) pair uses local coordinates ξ that encode the
// surface node's offset from the element midpoint in the element's *normalized* reference-frame
// basis {unit_reference_tangent, frame_axis, binormal}, where
// unit_reference_tangent = (X1 - X0) / referenceLength has unit length in the reference
// configuration. ξ[0] is therefore a signed arc-length offset and ξ[1], ξ[2] are length-units
// offsets along the frame axis and binormal directions. At runtime, ξ[0] is multiplied by
// invReferenceLengths[elemIdx] when applied to the deformed edge (x1 - x0), to give a
// stretch-aware skinning that stays well-conditioned under stretch and is independent of
// element edge length in the reference configuration.
struct RodSurfaceEmbeddingData {
  int weightsPerNode = 0;
  DynamicArray<int> elementIndices; // flat: numSurfaceNodes × weightsPerNode
  // flat: numSurfaceNodes × weightsPerNode. Slots with zero weight can name any element.
  DynamicArray<real> weights;
  DynamicArray<Real3> localCoordinates; // flat: numSurfaceNodes × weightsPerNode (precomputed ξ)
  // Per-element reciprocal reference lengths: invReferenceLengths[e] = 1 / |X1_e - X0_e|.
  // Size = numElements. Used to convert ξ[0] (in length units) into a stretched unit-tangent
  // multiplier at runtime.
  DynamicArray<real> invReferenceLengths;
};

// Forward declarations for ComputeRodSurfaceEmbedding.
class TriangularMesh;
struct SkinningData;

// Precompute a rod surface embedding from a polyline's reference-configuration nodes, element
// frame axes, triangular surface mesh, and skinning data. Returns a fully-constructed
// RodSurfaceEmbeddingData with local coordinates ξ for each (surface node, element) pair.
// The skinning indices/weights are moved into the returned embedding to avoid extra copies.
[[nodiscard]] RodSurfaceEmbeddingData ComputeRodSurfaceEmbedding(
    Span<Real3 const> nodes,
    Span<Real3 const> frameAxes,
    TriangularMesh const& surfaceMesh,
    SkinningData&& skinning,
    bool isClosedLoop);

// ECS component holding the rod-specific visual mesh embedding. This is separate from the
// linear MeshEmbedding used by soft/shell actors, because rod visual node positions depend
// nonlinearly on element frame axes via per-element affine transformations.
struct CRodVisualMeshEmbedding : public NoCopy {
  explicit CRodVisualMeshEmbedding(std::shared_ptr<RodSurfaceEmbeddingData const> dataIn)
      : data(std::move(dataIn)) {
    MOCHI_ASSERT(data != nullptr);
  }
  std::shared_ptr<RodSurfaceEmbeddingData const> data;
};

// ECS component holding the nonlinear rod embedding of the contact skin stored in CContactSkinMesh.
// Present whenever the shape has a contact skin, regardless of whether it is used for contact.
struct CRodContactSkinEmbedding : public NoCopy {
  explicit CRodContactSkinEmbedding(std::shared_ptr<RodSurfaceEmbeddingData const> dataIn)
      : data(std::move(dataIn)) {
    MOCHI_ASSERT(data != nullptr);
  }
  std::shared_ptr<RodSurfaceEmbeddingData const> data;
};

// This stores const spans of the rod actor's reference mesh. The underlying data is owned by the
// CShape component.
struct CPolylineMesh : public NoCopy {
  CPolylineMesh(Span<Real3 const> nodesIn, Span<int const> flatConnectivityIn, bool isClosedLoopIn)
      : nodes(nodesIn), flatConnectivity(flatConnectivityIn), isClosedLoop(isClosedLoopIn) {
    MOCHI_ASSERT(isize(nodes) >= 2);
    MOCHI_ASSERT(!isClosedLoop || isize(nodes) >= 3);
    MOCHI_ASSERT(isize(flatConnectivity) == 2 * NumElements(), "Invalid connectivity.");
  }

  int NumElements() const {
    return isClosedLoop ? isize(nodes) : isize(nodes) - 1;
  }

  Int2 ElementNodes(int elemIdx) const {
    return {elemIdx, (elemIdx + 1) % isize(nodes)};
  }

  Span<Real3 const> nodes;
  Span<int const> flatConnectivity;
  bool isClosedLoop = false;
};

// This stores lumped nodal masses for the rod actor, computed from the mesh and linear mass density
// at initialization.
struct CNodalMasses {
  DynamicArray<real> values;
};

// This stores lumped rotational inertias for the rod actor's elements.
struct CElementRotationalInertias {
  DynamicArray<real> values;
};

// This stores reference-configuration cross-section principal axes for the rod actor's elements.
// See the documentation for RodActorParams::elementFrameAxes for additional notes on the physical
// interpretation of these axes.
struct CReferenceElementFrameAxes : public NoCopy {
  // Reference-configuration axes owned by the CShape component.
  CReferenceElementFrameAxes(Span<Real3 const> axesIn) : axes(axesIn) {
    MOCHI_ASSERT(!axes.empty());
  }
  Span<Real3 const> axes;
};

// Reference bending and twist of the stencil that starts at each node of the rod actor (see
// fem::ComputeRodReferenceBendTwist).
struct CRodReferenceBendTwist : public NoCopy {
  DynamicArray<Real3> values;
};

// Per-node reference curvature binormal [1/m]. Computed at initialization from the rest
// configuration. For open polylines, endpoint entries are zero (no curvature defined at boundary
// nodes). For closed-loop polylines, every entry is computed via wraparound neighbors.
struct CReferenceNodeCurvatureBinormal : public NoCopy {
  explicit CReferenceNodeCurvatureBinormal(DynamicArray<Real3>&& valuesIn)
      : values(std::move(valuesIn)) {}
  DynamicArray<Real3> values;
};

struct CRodMaterialParams : public RodMaterialParams {};

/**
 * @brief Plastic state of each node of a rod actor with bending or torsion plasticity (see
 * RodMaterialParams::bendingYieldEnergyDensity and torsionYieldEnergyDensity): the plastic
 * curvature in the material axes and plastic twist rate, per unit reference length, and their
 * accumulated plastic strains, which harden them (see fem::BatchPlasticity). The arrays of a
 * mode are empty unless it is plastic. Each entry belongs to the center node of a bend/twist
 * stencil; the endpoints of an open rod have none, and keep zero entries. It is the committed state
 * that the last step used, zero at creation.
 *
 * @details Every stage, Newton iteration and line-search trial evaluates the incremental
 * potential from the same state. The return at the retained endpoint is deferred until the next
 * solving step so solve-free assembly can reuse that state. Before a pose edit overwrites the
 * endpoint, commit its return once. Only the final imposed pose is returned at the next step.
 * A diverged step resets both pose and history at the step boundary.
 *
 * @note It is captured: it reproduces the completed step's forces (solve-free assembly), and
 * resumes forward simulation. Rigid motion, recentering and twist-coordinate recentering do not
 * change it.
 */
struct CRodPlasticState : NoCopy {
  DynamicArray<Real2> plasticCurvature;
  DynamicArray<real> accumulatedPlasticCurvature;
  DynamicArray<real> plasticTwist;
  DynamicArray<real> accumulatedPlasticTwist;
  bool hasPendingReturn = false; ///< The current pose is a completed step's endpoint.

  // Allocates the zero state of the plastic modes.
  void Resize(int numNodes, bool hasBendingPlasticity, bool hasTorsionPlasticity) {
    if (hasBendingPlasticity) {
      plasticCurvature.resize(numNodes, Real2{});
      accumulatedPlasticCurvature.resize(numNodes, 0_r);
    }
    if (hasTorsionPlasticity) {
      plasticTwist.resize(numNodes, 0_r);
      accumulatedPlasticTwist.resize(numNodes, 0_r);
    }
  }

  void SetZero() {
    std::ranges::fill(plasticCurvature, Real2{});
    std::ranges::fill(accumulatedPlasticCurvature, 0_r);
    std::ranges::fill(plasticTwist, 0_r);
    std::ranges::fill(accumulatedPlasticTwist, 0_r);
    hasPendingReturn = false;
  }

  MOCHI_STRUCT_BEGIN(mochi::CRodPlasticState);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_FIELD(plasticCurvature);
  MOCHI_FIELD(accumulatedPlasticCurvature);
  MOCHI_FIELD(plasticTwist);
  MOCHI_FIELD(accumulatedPlasticTwist);
  MOCHI_FIELD(hasPendingReturn);
  MOCHI_STRUCT_END();
};

/// @brief Plasticity of the bending or torsion of a rod actor: its material parameters (see
/// RodMaterialParams) and committed per-node plastic state (see CRodPlasticState), with the plastic
/// strains flattened, empty if elastic.
struct RodPlasticity {
  real yieldEnergyDensity = 0_r;
  real postYieldStiffnessFraction = 0_r;
  Span<real const> plasticStrain;
  Span<real const> accumulatedPlasticStrain;

  [[nodiscard]] bool IsPlastic() const {
    return !accumulatedPlasticStrain.empty();
  }
};

// Rod creation params that are consumed during InitRodActor and cannot be recovered from the ECS
// afterward. Used for lossless prefab export.
struct CRodExportParams : NoCopy {
  ActorSegmentElementType contactElementType = ActorSegmentElementType::Default;
  ActorBoundaryElementType contactSkinElementType = ActorBoundaryElementType::Default;
};

// Generate variable-width rod connectivity and matching stencil positions. Each node gets an
// up-to-3-node stencil [i, i+1, i+2]. Open-rod boundary stencils are shorter, while closed-loop
// stencils wrap around using modular indexing.
[[nodiscard]] std::pair<Graph<int, int>, Graph<int, int>> GenerateRodConnectivityAndStencil(
    int numNodes,
    bool isClosedLoop);

// Initialize a rod actor in the ECS registry from its actor params and shape.
void InitRodActor(
    ecs::Registry& reg,
    ecs::Entity e,
    RodActorParams const& params,
    std::shared_ptr<PolylineShape const> shapePtr,
    Error& error);

/**************************************************************************
  ECS Components for Rod Actors
*/

// CRodPose<kTimeStep> holds the combined displacement+twist+axes state at each time level.
// CIntegrationRodPoses is the single integration bundle for multi-step/multi-stage methods.
// CIntegrationVelocitySlices handles velocity integration independently.

namespace rod {

// The collider type a rod actor uses: ColliderType::Auto resolves to ColliderType::PointCloud.
[[nodiscard]] inline ColliderType ResolveColliderType(ColliderType colliderType) {
  return colliderType == ColliderType::Auto ? ColliderType::PointCloud : colliderType;
}

/**************************************************************************
  ECS Systems for Rod Actors
*/

/// @brief Assemble gravity, inertia and stress in one pass over the rod stencils.
/// Stencil i must start at node i, as in the map from @ref GenerateRodConnectivityAndStencil.
[[nodiscard]] ElOpFnType<fem::RodStencilElement, fem::kNumRodFields> MakeBatchedBodyOp(
    Span<Real3 const> meshNodes,
    bool hasGravity,
    Span<real const> nodalMasses,
    Span<real const> elementRotationalInertias,
    Span<Real3 const> frameAxes,
    Span<Real3 const> referenceBendTwist,
    RodMaterialParams const& materialParams,
    Real3 gravity,
    Span<real const> stageStartDispl,
    Span<real const> stageStartVel,
    Span<Real3 const> stageStartFrameAxes,
    real dtStage,
    RodPlasticity const& bendingPlasticity = {},
    RodPlasticity const& torsionPlasticity = {});

void AssembleBody(
    AssemblyParams const& params,
    ecs::Included<TagRodActor>,
    ecs::CtxGlobal<CSceneGravity const> sceneGravity,
    ecs::OptionalTag<TagUseGravity> hasGravityTag,
    CLocal2GlobalMap const& l2g,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& currPose,
    CRodReferenceBendTwist const& referenceBendTwist,
    CNodalMasses const& nodalMasses,
    CElementRotationalInertias const& elementRotationalInertias,
    CRootTransform const& rootTransform,
    CRodMaterialParams const& materialParams,
    CTimeIntegratorState const& intState,
    CRodPose<TimeStep::StageStart> const& stageStartPose,
    CVelocitySlice<real, TimeStep::StageStart> const& stageStartVel,
    CExternalForces const& externalForces,
    CRodPlasticState const* plasticState,
    CActorSnle& outActorSnle,
    CNodalBasedStructure const& nbs);

/**
 * @brief Returns the plastic state to the current pose at step start or before an endpoint is
 * overwritten (see @ref CRodPlasticState).
 */
void AdvanceRodPlasticity(
    ecs::Included<TagRodActor>,
    CLocal2GlobalMap const& l2g,
    CPolylineMesh const& mesh,
    CRodReferenceBendTwist const& referenceBendTwist,
    CRodMaterialParams const& materialParams,
    CRodPose<TimeStep::Current> const& currPose,
    CRodPlasticState& inOutPlasticState);

/**************************************************************************
  ECS Systems for Rod Actors
*/

/*
 * System to serialize the rod actor's pose (displacement-twist DoFs + element frame axes)
 * into a column vector. The column vector represents the pose-sized portion of the
 * non-linear problem solution vector corresponding to the actor.
 */
void EntityGetSolution(
    ColumnVectorView<real> outSolution,
    ecs::Included<TagRodActor>,
    CRodPose<TimeStep::Current> const& currPose);

/*
 * System to deserialize a column vector into the rod actor's displacement-twist slice
 * and element frame axes. The column vector contains the pose-sized portion of the
 * non-linear problem solution vector corresponding to the actor.
 */
void EntitySetSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagRodActor>,
    CRodPose<TimeStep::Current>& currPose);

/*
 * System executed after the solution of the non-linear problem is updated.
 * Extracts displacement-twist DoFs and element frame axes from the global solution.
 */
void EntityPostNewSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagRodActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& actorDofInfo,
    CRodPose<TimeStep::Current>& currPose);

/*
 * System to update the rod actor's displacement-twist slice from a reference solution
 * plus an increment. This is called after each Newton iteration to update the actor's
 * internal state with the new increment.
 */
void EntityPostNewIncrement(
    ColumnVectorView<real const> reference,
    ColumnVectorView<real const> increment,
    ecs::Included<TagRodActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& actorDofInfo,
    CPolylineMesh const& mesh,
    CRodPose<TimeStep::Current>& currPose);

/*
 * System executed before the time step. Saves current state to previous and resets velocity.
 */
void EntityIncrementStep(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRodActor>,
    CRodPose<TimeStep::Current>& currPose,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CVelocitySlice<real, TimeStep::Previous>& prevVel,
    CRodPose<TimeStep::Previous>& prevPose,
    CIntegrationRodPoses& intPoses);

/*
 * Reconstructs the begin-of-step @ref TimeStep::Previous state from the integration history if
 * history is present and the integration method allows, otherwise it estimates the state from
 * constant velocity.
 */
void EntityReconstructPreviousStep(
    ecs::Included<TagRodActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CPolylineMesh const& mesh,
    CRodPose<TimeStep::Current> const& currPose,
    CVelocitySlice<real, TimeStep::Current> const& currVel,
    CIntegrationRodPoses const& intPoses,
    CIntegrationVelocitySlices<DisplacementLayer::Default> const& intVels,
    CRodPose<TimeStep::Previous>& outPrevPose,
    CVelocitySlice<real, TimeStep::Previous>& outPrevVel);

// Recenter the local frame on the pivot node. The pivot carries no rotation, so only translation is
// recentered.
void RecenterSolutionUsingPivotNode(
    ecs::Included<TagRodActor>,
    CPolylineMesh const& mesh,
    CRecenteringParams const& params,
    CRecenteringPivotNode const& pivot,
    CRootTransform& root,
    CRodPose<TimeStep::Current>& currPose,
    CRodPose<TimeStep::Previous>& prevPose,
    CIntegrationRodPoses& intPoses,
    CBoundingVolume& bounds);

/*
 * System executed before the first time integration stage of the time step.
 * Computes the differential variables at the beginning of the step.
 */
void EntityPreFirstStage(
    ecs::Included<TagRodActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CTimeIntegratorState const& intState,
    CPolylineMesh const& mesh,
    CVelocitySlice<real, TimeStep::Previous> const& prevVel,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CRodPose<TimeStep::Previous> const& prevPose,
    CIntegrationRodPoses& intPoses);

/*
 * System executed before each time integration stage.
 * Computes the differential variables at the beginning of the stage.
 */
void EntityPreStage(
    ecs::Included<TagRodActor>,
    CTimeIntegratorState const& intState,
    CPolylineMesh const& mesh,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CVelocitySlice<real, TimeStep::StageStart>& stageStartVel,
    CIntegrationRodPoses& intPoses,
    CRodPose<TimeStep::StageStart>& stageStartPose);

/*
 * System executed after each time integration stage.
 * Updates velocity via finite differences and pushes to integration vectors.
 */
void EntityPostStage(
    ecs::Included<TagRodActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CRodPose<TimeStep::StageStart> const& stageStartPose,
    CRodPose<TimeStep::Current>& currPose,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CIntegrationRodPoses& intPoses,
    CReferenceElementFrameAxes const& referenceAxes);

/*
 * System executed after the last time integration stage.
 * Computes the differential variables at the end of the time step.
 */
void EntityPostLastStage(
    ecs::Included<TagRodActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CPolylineMesh const& mesh,
    CRodPose<TimeStep::Current>& currPose,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CIntegrationRodPoses& intPoses,
    CReferenceElementFrameAxes const& referenceAxes,
    CRodPlasticState* plasticState);

void InitializeOnce(ecs::Registry& reg);

// Compute deformed visual surface node positions (and optionally normals) for a rod actor.
// Uses the rod-specific affine embedding rather than the linear MeshEmbedding used by soft/shell.
void UpdateQueryVisualNodePositionsAndNormals(
    CVisualMesh const& visualMesh,
    CRodVisualMeshEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CQueryVisualNodePositions& outVisPosQuery,
    CQueryVisualNodeNormals* outVisNormQuery);

// Compute deformed contact skin node positions (and optionally normals) for a rod actor.
void UpdateQueryContactSkinNodePositionsAndNormals(
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CQueryContactSkinNodePositions& outPosQuery,
    CQueryContactSkinNodeNormals* outNormQuery);

// Builds the CSR sparsity pattern of the contact-skin Jacobian ∂x_skin/∂(rod DoFs). The sparsity
// depends only on topology-invariant embedding data, so this runs once during actor setup. The
// resulting matrix has the correct structure and zero values.
void InitializeContactSkinningJacobian(
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CContactSkinningData& outSkinning);

// Computes contact-skin Jacobian values using the current rod frame axes. The sparsity pattern must
// already be initialized by InitializeContactSkinningJacobian.
// TODO: Explore reducing this work. It resolves every skin node's row at each Jacobian update, even
// when the skin has no contacts, and only the colliding Jacobians of the skin's contacts read them.
void ResolveContactSkinningJacobian(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CContactSkinningData& outSkinning);

// Computes the deformed contact-skin node positions from the rod pose.
template <TimeStep kStep>
void UpdateContactSkinNodes(
    ecs::Included<TagRodActor>,
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<kStep> const& rodPose,
    CDeformedContactSkinNodes& outNodes);

// Updates the shared bounding volume from the deformed contact-skin nodes, which must be up to date
// for kStep, and, when present, the point-cloud centerline and radius.
template <TimeStep kStep>
void UpdateSurfaceContactBounds(
    ecs::Included<TagRodActor>,
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CPolylineMesh const& polylineMesh,
    CRodPose<kStep> const& rodPose,
    CDeformedContactSkinNodes const& deformedNodes,
    CPointCloudColliderParams const* pointCloudColliderParams,
    CBoundingVolume& outBounds);

// Get the mass of a rod actor.
[[nodiscard]] real GetActorMass(ecs::Registry const& reg, ecs::Entity actor);

// Get the current pose of a rod actor (see Actor::GetRodPose).
void GetPose(
    ecs::Registry const& reg,
    ecs::Entity actor,
    Span<real> outDisplacements,
    Span<real> outElementFrameAxes,
    Error& error);

// Set the current pose of a rod actor (see Actor::SetRodPose). Validates sizes and finiteness,
// warns on shape-tolerance violations, copies frame axes unchanged, and zeroes twist DoFs.
// Does not invalidate step history or wake the actor.
void SetPose(
    ecs::Registry& reg,
    ecs::Entity actor,
    Span<real const> displacements,
    Span<real const> elementFrameAxes,
    Error& error);

// Compute per-node curvature binormal vectors [1/m] for a rod centerline polyline.
//
// For open polylines, the endpoints have no defined curvature and the corresponding entries are
// set to 0. For closed-loop polylines, every node has a well-defined curvature, computed via
// wraparound neighbors.
//
// @param[in]  nodes                  Node positions [m], size N (>=2 for open, >=3 for closed).
// @param[in]  isClosedLoop           Whether the polyline wraps around (last node connects to
// first).
// @param[out] outCurvatureBinormals  Output buffer for per-node curvature binormals, size N.
void ComputeRodNodeCurvatureBinormals(
    Span<Real3 const> nodes,
    bool isClosedLoop,
    Span<Real3> outCurvatureBinormals);

// Computes the maximum speed of the represented rod geometry. Centerline rods reduce translational
// node speed. Surface-contact rods evaluate embedding velocity with finite-step twist rotation so
// material-frame motion is included, and also bound centerline motion with a point-cloud collider.
void UpdateMaxGeometrySpeed(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRodActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CVelocitySlice<real, TimeStep::Current> const& velocity,
    ecs::OptionalTag<TagUseDeformableContactSkin> usesContactSkin,
    CContactSkinMesh const* contactSkin,
    CRodContactSkinEmbedding const* rodEmbedding,
    CPointCloudColliderParams const* pointCloudColliderParams,
    CConservativeStepBounds& outStepBounds);

// Update CBoundingVolume.localShape based on the deformation of the rod. kStep defines the data to
// be used in the update.
// Note: Rods have 4 DoFs per node (3 displacement + 1 twist), so we extract
// just the displacement components (stride of 4) to compute the bounding volume.
// Excluded<CFemSurfaceDiscretization> ensures this only runs for centerline contact rods;
// contact-skin rods use UpdateSurfaceContactBounds to bound both collision roles.
template <TimeStep kStep>
void UpdateBounds(
    ecs::Excluded<CFemSurfaceDiscretization>,
    CPolylineMesh const& mesh,
    CFinalDisplacementRef<kStep> const& solComponent,
    CPointCloudColliderParams const* pointCloudColliderParams,
    CBoundingVolume& outBounds) {
  static_assert(kStep == TimeStep::Current || kStep == TimeStep::StageStart);
  MOCHI_PROFILE_SCOPE();
  Aabb bounds = CalcDeformedRodCenterlineAabb(mesh.nodes, solComponent.value);
  if (pointCloudColliderParams) {
    bounds = ExpandShape(bounds, pointCloudColliderParams->radius);
  }
  outBounds.localShape = GetObb(bounds);
}

} // namespace rod

} // namespace mochi
