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

#include "mochi_articulated_body.h"
#include "mochi_common_components.h"
#include "mochi_ecs.h"
#include "mochi_rom_jacobian.h"
#include "mochi_simulation.h"
#include "mochi_sleep.h"

#include <mochi_core/utils/variant_jacobian.h>

namespace mochi {

// Forwards
struct CIslandMemberInfo;
struct CRomProjectionStrategy;

// Composition linking a nested soft actor to its articulated parent.
struct CSkinnedComposition : public NoCopy {
  entt::entity articulated;
  ActorHandle articulatedHandle;
};

// Component to store node positions including soft displacements, prior to skinning.
struct CNodePositions : public NoCopy {
  explicit CNodePositions(int size) : value(size) {}
  ColumnVector<real> value;
};

// Jacobian of the skinned mesh wrt soft-actor displacements, at rest. It is a block diagonal
// matrix, so the data structure stores only the diagonal blocks.
struct CSoftSkinnedJacobianRest {
  VariantJacobian::MatrixBlockDiag value;
};

// Jacobian of the skinned mesh wrt soft-actor DoFs. It admits two implementations:
// - For FOM soft actors, it is a block diagonal matrix, and only the diagonal blocks are stored.
// - For ROM soft actors, it is a dense matrix.
struct CSoftSkinnedJacobianDynamic : public VariantJacobian {
  CSoftSkinnedJacobianDynamic(bool isBlockDiag, int numRows, int numCols)
      : VariantJacobian(isBlockDiag, numRows, numCols) {}
};

// Jacobian of the skinned mesh wrt articulated DoFs.
struct CSoftSkinnedJacobianArticulated : public NoCopy {
  RowMatrix<real> dJoints;
};

// Jacobian of an articulated actor with soft skinned actors, in dense form, for their
// DTransformDJoints. skinned::UpdateJacobiansPipeline expands it once for all of them.
struct CDenseArticulatedJacobian : public NoCopy {
  RowMatrix<real> value;
};

// Reusable memory used during skinned::EntityAssembleBody. JartT_A_Jart also passes its articulated
// block to skinned::AddArticulatedDResidual.
struct CSoftSkinnedAssemblyScratchMemory {
  RowMatrix<real> A_Jsoft; // Only needed for ROMs. Will be resized on the fly.
  RowMatrix<real> A_Jart; // Will be resized on the fly.
  Matrix<real> JartT_A_Jart; // Will be resized on the fly.
};

// Component on a nested soft actor with a NestedSoftActorParams::link. The link defines default
// contacts (see articulated::compound::CollectDefaultNoContactPairs) and is exported.
struct CNestedSoftLink {
  int linkIndex = kSentinelIndex; // Index of the link in the articulated actor
};

// Component on a nested soft actor without a NestedSoftActorParams::link: the links that skin one
// of its constrained nodes, which define its default contacts (see
// articulated::compound::CollectDefaultNoContactPairs).
struct CNestedSoftConstrainedNodeLinks {
  DynamicArray<int> linkIndices;
};

/*
Nested soft actor systems
*/
namespace skinned {

void EntityAssembleBody(
    AssemblyParams const& params, // external parameter
    TaskSemaphore const& softAssemblySem,
    ecs::PartialRegistry<CDofOffset const, CArticulatedLinkTransforms<TimeStep::Current> const> reg,
    ecs::CtxGlobal<CSceneGravity const> sceneGravity,
    ecs::OptionalTag<TagUseGravity> hasGravityTag,
    ecs::OptionalTag<TagUseInertia> hasInertiaTag,
    ecs::OptionalTag<TagUseStress> hasStressTag,
    ecs::OptionalTag<TagRomActor> isRom,
    CSkinnedEnergy const& skinnedEnergy,
    CLocal2GlobalMap const& l2g,
    CNodalBasedStructure const& nbs,
    CFemVolumeDiscretizationP1Q1 const& femVolDisc,
    CSoftMaterialParams const& materialParams,
    CMassMatrix const* massMatrix,
    CDofOffset const& dofOffset,
    CActiveVolumeElements const* activeVolElems,
    CActiveUniqueNodes const* activeNodes,
    CSkinnedComposition const& composition,
    CTimeIntegratorState const& intState,
    CArticulatedSkinningData const& skinningData,
    CNodePositions const& positions,
    CSoftSkinnedJacobianArticulated const& jacobianArticulated,
    CSoftSkinnedJacobianDynamic const& jacobianSoft,
    CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const& currDispl,
    CDisplacementSlice<real, TimeStep::StageStart, DisplacementLayer::Skinned> const&
        stageStartDispl,
    CVelocitySlice<real, TimeStep::StageStart, DisplacementLayer::Skinned> const* stageStartVel,
    CRomProjectionStrategy const* romProjectionStrategy,
    CSoftSkinnedAssemblyScratchMemory& scratchMemory,
    CActorSnle& outSoftSnle,
    CSoftSkinnedUnposedSnle& outSoftSkinnedSnle,
    CArticulatedSkinnedBodyLinkResidual& outLinkResidual,
    CSkinnedInteractionSnle& outInteractionSnle);

// Adds the articulated blocks of the nested soft actors' posed body energies, which their
// EntityAssembleBody computes in parallel into their scratch memory, to the reduced dresidual of
// the articulated actor, one at a time and in a fixed order. Must run after those
// EntityAssembleBody and after articulated::compound::EntityAssemble, which resets that dresidual.
void AddArticulatedDResidual(
    AssemblyParams const& params, // external parameter
    ecs::PartialRegistry<CSoftSkinnedAssemblyScratchMemory const> reg,
    CBlendedComposition const& composition,
    CActorSnle& outArticulatedSnle);

// Initialize a nested soft actor attached by blended::AttachNestedSoftActors, with the posed energy
// terms of its params, whose modes are resolved.
void InitSkinnedActor(
    entt::registry& reg,
    entt::entity e,
    NestedSoftActorParams const& params,
    bool useContact,
    Error& error);

void EntityIncrementStep(
    ecs::RequiredTag<TagNestedSoftActor, TagActorIsAwake>,
    CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned>& currVel,
    CVelocitySlice<real, TimeStep::Previous, DisplacementLayer::Skinned>& prevVel);

/*
 * Reconstructs the begin-of-step @ref TimeStep::Previous state from the integration history if
 * history is present and the integration method allows, otherwise it estimates the state from
 * constant velocity.
 */
void EntityReconstructPreviousStep(
    ecs::RequiredTag<TagNestedSoftActor>,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned> const& currVel,
    CIntegrationVelocitySlices<DisplacementLayer::Skinned> const& intVels,
    CVelocitySlice<real, TimeStep::Previous, DisplacementLayer::Skinned>& outPrevVel);

/*
 * Executed before the first time integration stage of the time step.
 */
void EntityPreFirstStage(
    ecs::RequiredTag<TagNestedSoftActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CTimeIntegratorState const& intState,
    CVelocitySlice<real, TimeStep::Previous, DisplacementLayer::Skinned> const& prevVel,
    CIntegrationVelocitySlices<DisplacementLayer::Skinned>& intVels);

/*
 * Pipeline executed before each time integration stage.
 */
void PreStagePipeline(entt::registry& reg, Span<entt::entity const> entities);

/*
 * System executed after each time integration stage. It must be called after
 * articulated::compound::PostStagePipeline.
 */
void EntityPostStage(
    ecs::RequiredTag<TagNestedSoftActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::StageStart, DisplacementLayer::Skinned> const&
        stageStartDispl,
    CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned>& currDispl,
    CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned>& currVel,
    CIntegrationVelocitySlices<DisplacementLayer::Skinned>& intVels);

/*
 * Pipeline executed after the last time integration stage of the time step.
 */
void PostLastStagePipeline(entt::registry& reg, Span<entt::entity const> entities);

/*
 * Pipeline to resolve current skinning displacements for all nodes, including inactive nodes when
 * subsampling is enabled.
 */
void ResolveAllNodeSkinningDisplacementsPipeline(
    entt::registry& reg,
    Span<entt::entity const> entities);

/*
 * Synchronize a nested soft actor's current skinned displacement and velocity after an external
 * displacement and velocity change. If it belongs to a blended actor, republishes the parent's
 * final displacement and invalidates the parent's step history.
 */
void SynchronizeAfterExternalChange(entt::registry& reg, entt::entity e);

// Compute the world-space skinned velocity of a nested soft actor with posed inertia. This
// velocity is a state.
void UpdateSkinningVelocity(
    ecs::PartialRegistry<
        CArticulatedLinkTransforms<TimeStep::Current> const,
        CArticulatedLinkVels const> reg,
    CSkinnedComposition const& composition,
    CVelocitySlice<real, TimeStep::Current> const& softVelocity,
    CArticulatedSkinningData const& skinningData,
    CNodePositions const& positions,
    CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned>& outVelocity);

// Bound the maximum world-space speed of a nested soft actor by its skinned velocity, a state that
// only actors with posed inertia have.
void UpdateMaxGeometrySpeedFromSkinnedVelocity(
    ecs::RequiredTag<TagActorIsAwake>,
    CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned> const& velocity,
    CConservativeStepBounds& outStepBounds);

// Bound the maximum world-space speed of a nested soft actor by its bones' motion and its soft
// displacements and velocities. Over a time step h, a node moves at the velocity its bones give its
// predicted end-of-step position, plus its skinned soft velocity. Its soft displacement u and
// velocity du/dt put that position within max |u| + h max |du/dt| of its rest position in the bone
// frames. So the bones' largest speed over their boxes grown by that distance bounds the first
// term (see ComputeSkinBoneMaxSpeed), and max |du/dt| bounds the second. The largest sum of
// absolute weights of a node scales both (see CSkinBoneBounds). Actors with posed inertia bound
// their speed by their skinned velocity instead, so only those without get CSkinBoneBounds.
void UpdateMaxGeometrySpeed(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::PartialRegistry<
        CArticulatedLinkTransforms<TimeStep::Current> const,
        CArticulatedLinkVels const> reg,
    CSkinnedComposition const& composition,
    CSkinBoneBounds const& boneBounds,
    CDisplacementSlice<real, TimeStep::Current> const& softDisplacement,
    CVelocitySlice<real, TimeStep::Current> const& softVelocity,
    CConservativeStepBounds& outStepBounds);

/*
 * Pipeline to update quantities that are a function of the state (aka derived state) of the
 * nested soft actor and make them consistent with the state. Must be called after
 * articulated::compound::UpdateDerivedStatePipeline()
 */
void UpdateDerivedStatePipeline(entt::registry& reg, Span<entt::entity const> entities);

/*
 * Pipeline to update Jacobians for assembly. Must be called after
 * articulated::compound::UpdateJacobiansStatePipeline<TimeStep::Current>(). compoundActors must
 * include the articulated actors of the entities.
 */
void UpdateJacobiansPipeline(
    entt::registry& reg,
    Span<entt::entity const> compoundActors,
    Span<entt::entity const> entities);

// Call once on startup
void InitializeOnce(entt::registry& reg);

} // namespace skinned

} // namespace mochi
