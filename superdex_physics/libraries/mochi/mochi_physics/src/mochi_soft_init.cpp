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

#include "mochi_soft_init.h"

#include "mochi_actor_convergence.h"
#include "mochi_actor_preconditioner_policy.h"
#include "mochi_common_components.h"
#include "mochi_contact.h"
#include "mochi_contact_filter.h"
#include "mochi_deformable.h"
#include "mochi_ecs.h"
#include "mochi_island.h"
#include "mochi_linear_contact_skin.h"
#include "mochi_scene_recorder.h"
#include "mochi_simulation.h"
#include "mochi_snle.h"

#include <mochi_core/element_operations/element_assembler.h>
#include <mochi_core/geometry/deep_flow_map.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/tetrahedral_map.h>
#include <mochi_core/materials/material_params_utils.h>
#include <mochi_core/solvers/snle_problem.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/sparsity_utils.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <memory>
#include <utility>

#include <entt/entity/view.hpp>

using namespace mochi;
using namespace mochi::experimental;

static void EmplaceSoftActorDiscretization(
    entt::registry& reg,
    entt::entity e,
    std::shared_ptr<TetrahedralMeshShape const> shape) {
  reg.emplace<CShape>(e, shape);
  reg.emplace<CTetrahedralMesh>(e, shape->GetMesh());
  reg.emplace<CSimplicialMesh>(e, shape->GetMesh());
  reg.emplace<CSurfaceMesh>(e, shape->GetMesh()->GetBoundaryMesh());

  if (shape->GetVisualMesh() && shape->GetVisualEmbedding()) {
    reg.emplace<CVisualMesh>(e, shape->GetVisualMesh(), shape->GetVisualEmbedding());
  }

  if (shape->GetContactSkin()) {
    reg.emplace<CContactSkinMesh>(e, shape->GetContactSkin(), shape->GetContactSkinEmbedding());
  }
}

static void EmplaceSoftActorContactSdf(
    entt::registry& reg,
    entt::entity e,
    std::shared_ptr<TetrahedralMeshShape const> shape,
    std::shared_ptr<DeepFlowShape const> flow,
    SoftActorParams const& params,
    ExperimentalSoftActorParams const& experimentalParams,
    Error& error) {
  MOCHI_ERROR_RETURN(error);

  auto const& surfMesh = shape->GetSurfaceMesh();

  ContactParams contactParams = params.contact;

  // If a deep flow is provided, create deep flow mappings
  if (flow) {
    reg.emplace<CSdfMapping<TimeStep::StageStart>>(
        e, CreateDeepFlowMap(flow->flow, contactParams.objScale, error));
    reg.emplace<CSdfMapping<TimeStep::Current>>(
        e, CreateDeepFlowMap(flow->flow, contactParams.objScale, error));

    reg.emplace<TagHasDeepFlowCollider>(e);

    // All deep flow collision queries need to be combined into a single batch to send to the GPU.
    // That means that all actors with deep flow colliders must be in a single island, together with
    // any other actors that might collide with them. The easiest way to accomplish this is to force
    // every actor into a single island.
    //
    // WARNING: Forming one large island can be very bad for CPU performance. We should revisit this
    // requirement if we every use Deep Flow for interactive experiences.
    //
    reg.emplace<TagForceSingleIsland>(e);
  }
  // Otherwise create tetrahedral mappings
  else {
    MOCHI_ERROR_IF(
        experimentalParams.rom, error, "Tetrahedral map SDF not supported for ROM actors.");
    MOCHI_ERROR_RETURN(error);
    reg.emplace<CSdfMapping<TimeStep::StageStart>>(
        e, std::make_unique<TetrahedralMap>(shape->GetMesh()));
    reg.emplace<CSdfMapping<TimeStep::Current>>(
        e, std::make_unique<TetrahedralMap>(shape->GetMesh()));

    // Contact with tetrahedral mappings works only with a distance of 0
    contactParams.penaltyThresholdDefault = 0_r;
    contactParams.penaltyThresholdExtraPadding = 0_r;
  }

  auto& contactParamsComponent = reg.emplace<CContactParams>(e, contactParams);

  // Create the SDF
  auto& colliderObj = reg.emplace<CSdfCollider>(e);
  GridSdfParams gridSdfParams = experimentalParams.sdf;
  gridSdfParams.boundaryPaddingDist = GetGridSdfPadding(contactParamsComponent);
  colliderObj.shape = std::make_unique<GridSdf>(surfMesh, gridSdfParams, error);
  MOCHI_ERROR_RETURN(error);

  LogSdfColliderDiagnostics(colliderObj, ecs::Get<CActorInfo>(reg, e).name);
}

static void EmplaceSoftActorContact(
    entt::registry& reg,
    entt::entity e,
    SoftActorParams const& params,
    ExperimentalSoftActorParams const& experimentalParams,
    bool useContact,
    std::shared_ptr<TetrahedralMeshShape const> shape,
    Error& error,
    std::shared_ptr<DeepFlowShape const> flow) {
  reg.emplace<CBoundingVolume>(e, shape->GetMesh()->GetObb());
  auto& collider = reg.emplace<CColliderInfo>(e);

  static_assert(
      static_cast<int>(ColliderType::Count) == 8,
      "Please update the following switch statement if the ColliderType enum changes.");

  ColliderType resolvedColliderType = experimentalParams.colliderType;

  switch (resolvedColliderType) {
    case ColliderType::Sphere:
    case ColliderType::Box:
    case ColliderType::Mesh:
    case ColliderType::Plane:
    case ColliderType::PointCloud: {
      MOCHI_ERROR_SET(error, "Unsupported ColliderType.");
    } break;

    case ColliderType::Auto:
    case ColliderType::Sdf: {
      EmplaceSoftActorContactSdf(reg, e, shape, flow, params, experimentalParams, error);
      collider.type = ColliderType::Sdf;
    } break;

    case ColliderType::None: {
      // Other actors won't be able to collide with this one. That is legal. Contact might still
      // be possible via sync contact, as long as the other actor has a valid ColliderType.
      reg.emplace<CContactParams>(e, params.contact);
      collider.type = ColliderType::None;
    } break;

    default:
      MOCHI_ASSERT(false, "Invalid ColliderType");
      break;
  }

  // Components to detect and compute contact against other actors
  if (useContact) {
    deformable::EmplaceContactComponents(reg, e, /*numContactPartitions*/ 1);
    reg.emplace<CDeformableAsyncContactResponses>(e);
  }
  if (collider.type != ColliderType::None) {
    reg.emplace<CCollJacs<CollRole::Collider>>(e);
  }

  reg.emplace<CActorAsyncContactSemaphore>(e);
}

static void EmplaceSoftActorRigidPivotAndRecentering(
    entt::registry& reg,
    entt::entity e,
    TetrahedralMesh const& solverMesh,
    CFemVolumeDiscretizationP1Q1 const& femVolDisc) {
  Real3 rigidPivotPos = {};
  int rigidPivotEleIdx = -1;

  bool pivotFound = solverMesh.GetRigidPivot(rigidPivotEleIdx, rigidPivotPos);
  MOCHI_ASSERT(pivotFound, "No recentering pivot; something went wrong");
  MOCHI_ASSERT(rigidPivotEleIdx >= 0);
  MOCHI_ASSERT(rigidPivotEleIdx < isize(femVolDisc.femElements));
  auto const& pivotElement = femVolDisc.femElements[rigidPivotEleIdx];
  auto const& rigidTransformEvalPoint =
      reg.emplace_or_replace<CRigidTransformEvalPoint>(e, pivotElement, rigidPivotPos);
  MOCHI_ASSERT(
      rigidTransformEvalPoint.IsValid(),
      "The EvalPoint should be valid because the element index is valid");
  reg.emplace_or_replace<CRigidTransformEval>(e);
  ecs::InvokeOnEntity(&soft::UpdateRigidTransformEval, reg, e);
  reg.emplace_or_replace<CMeshPivot>(e, rigidPivotPos);

  // Recentering
  reg.emplace_or_replace<CRecenteringParams>(e);
}

// Prescribe the constrained nodes' initial elastic displacements in the moving skinning frame.
static CDirichletBC<real> MakeNestedSoftBoundaryConditions(
    Span<int const> constrainedNodes,
    Span<real const> initialDisplacements,
    CActorSnle const& snle) {
  CDirichletBC<real> bc;
  bc.dofIndices.reserve(kSpaceDim3 * constrainedNodes.size());
  bc.poseValues.reserve(kSpaceDim3 * constrainedNodes.size());
  for (int const node : constrainedNodes) {
    MOCHI_ASSERT_VERBOSE(node >= 0 && node < isize(initialDisplacements) / kSpaceDim3);
    for (int axis = 0; axis < kSpaceDim3; ++axis) {
      int const dof = kSpaceDim3 * node + axis;
      bc.dofIndices.push_back(dof);
      bc.poseValues.push_back(initialDisplacements[dof]);
    }
  }
  bc.poseIndices = bc.dofIndices;
  AppendColValueIndexCache(AsConstView(snle.fullDResidual), bc.dofIndices, bc.colValueIndices);
  return bc;
}

void mochi::InitSoftActor(
    entt::registry& reg,
    entt::entity e,
    SoftActorParams const& params,
    ExperimentalSoftActorParams const& experimentalParams,
    bool useContact,
    bool isNestedSoft,
    std::shared_ptr<TetrahedralMeshShape const> shapePtr,
    std::shared_ptr<DeepFlowShape const> flow,
    Error& error) {
  MOCHI_ERROR_IF(
      !isNestedSoft && !params.hasInertia && !params.hasGravity && !params.hasStress,
      error,
      "Soft actors must have at least one of inertia, gravity or stress enabled.");
  ValidateSoftMaterialParams(params.material, error);
  ValidateContactParams(params.contact, error);
  MOCHI_ERROR_IF(
      params.useContactSkin && experimentalParams.rom,
      error,
      "useContactSkin is not supported for ROM soft actors.");
  MOCHI_ERROR_IF(
      params.useContactSkin && isNestedSoft,
      error,
      "useContactSkin is not supported for nested soft actors.");
  MOCHI_ERROR_IF(
      params.useContactSkin && !shapePtr->GetContactSkin(),
      error,
      "useContactSkin requires a soft shape with a contact skin.");
  MOCHI_ERROR_IF(
      shapePtr->GetMesh()->GetNumActiveNodes() != shapePtr->GetMesh()->GetNumNodes(),
      error,
      "Soft mesh must not contain nodes that are unreferenced by its tetrahedra.");
  MOCHI_ERROR_RETURN(error);

  // Identification
  reg.emplace<TagSoftActor>(e);
  reg.emplace<TagDeformableActor>(e);
  reg.emplace<CActorInfo>(e, std::string(params.name), ActorType::Soft);
  reg.emplace_or_replace<CDofOffset>(e);

  reg.emplace<CSoftExportParams>(e).boundaryElementType = params.boundaryElementType;

  EmplaceContactLayer(reg, e, params.layer);

  reg.emplace<CRootTransform>(e, params.worldFromLocal);
  reg.emplace<CTimeIntegratorState>(e);
  reg.emplace<CConvergenceStatus>(e);

  auto& material = reg.emplace_or_replace<CSoftMaterialParams>(e);
  soft::SetMaterialParams(params.material, material);

  // WARNING: If the model file contained per-element material data for the same SoftMaterialType,
  // then we will use the parameters from the model file and ignore the parameters provided via
  // SoftActorParams::material. Is that what the caller wanted?
  // TODO: Improve the public API to make the behavior unambiguous.
  auto const& materialField = shapePtr->GetSoftMaterialParamsField();
  if (materialField && (materialField->type == params.material.type)) {
    soft::SetMaterialParamsField(
        materialField.get(), shapePtr->GetMesh()->GetNumElements(), material, error);
    MOCHI_ERROR_RETURN(error);
  }

  // energy terms
  if (params.hasInertia) {
    reg.emplace<TagUseInertia>(e);
  }
  if (params.hasStress) {
    reg.emplace<TagUseStress>(e);
  }
  if (params.hasGravity) {
    reg.emplace<TagUseGravity>(e);
  }
  // by default, no energy is evaluated on skinned positions
  reg.emplace<CSkinnedEnergy>(e);

  // Nested soft actors warn in skinned::InitSkinnedActor, once both bodies' terms are known.
  if (!isNestedSoft) {
    WarnIfSoftDampingInactive(reg, e);
  }

  EmplaceSoftActorDiscretization(reg, e, shapePtr);
  reg.emplace<CPrevRigidVelocity>(e);

  TetrahedralMesh const& actorTetMesh = *shapePtr->GetMesh();
  CActorDofInfo& dofInfo = reg.emplace<CActorDofInfo>(e);
  dofInfo.poseSize = actorTetMesh.GetNumNodes() * 3;
  dofInfo.dofsSize = dofInfo.poseSize;

  // Kinematics data
  int const actorMeshDofs = actorTetMesh.GetNumNodes() * 3;
  auto& dispCurr = reg.emplace<CDisplacementSlice<real, TimeStep::Current>>(e, actorMeshDofs);
  reg.emplace<CDisplacementSlice<real, TimeStep::Previous>>(e, actorMeshDofs);
  auto& dispStart = reg.emplace<CDisplacementSlice<real, TimeStep::StageStart>>(e, actorMeshDofs);
  reg.emplace<CIntegrationDisplacementSlices>(e, actorMeshDofs);

  reg.emplace<CVelocitySlice<real, TimeStep::Current>>(e, actorMeshDofs);
  reg.emplace<CVelocitySlice<real, TimeStep::Previous>>(e, actorMeshDofs);
  reg.emplace<CVelocitySlice<real, TimeStep::StageStart>>(e, actorMeshDofs);
  reg.emplace<CIntegrationVelocitySlices<DisplacementLayer::Default>>(e, actorMeshDofs);

  // Set default displacement-slice references. These may be overwritten if the actor is skinned.
  reg.emplace<CFinalDisplacementRef<TimeStep::Current>>(e, dispCurr.value);
  reg.emplace<CFinalDisplacementRef<TimeStep::StageStart>>(e, dispStart.value);
  reg.emplace<CStressDisplacementRef>(e, dispCurr.value);

  // Nodal based structure.
  auto const& nbs = reg.emplace<CNodalBasedStructure>(e, actorTetMesh.GetElementConnectivity());

  // L2G
  CLocal2GlobalMap* l2g = nullptr;
  tetrahedral::BarycentricBasisTetrahedra<1> basis;
  l2g = &reg.emplace<CLocal2GlobalMap>(e);
  l2g->InitializeFromMeshAndBasis(&actorTetMesh, basis, 3);

  // Actor SNLE data.
  auto const& snle = reg.emplace<CActorSnle>(
      e, BlockSparseMatrix<real, 3>(actorTetMesh.GetNumNodes(), nbs.GetNToN()));
  auto& dirichlet = reg.emplace<CDirichletBC<real>>(e);
  if (!isNestedSoft) {
    reg.emplace<CDofPositionsBC>(e);
  } else if (!experimentalParams.rom) {
    dirichlet = MakeNestedSoftBoundaryConditions(
        shapePtr->GetMeshConstrainedNodes()->constrainedNodes, dispCurr.value.GetConstSpan(), snle);
  }

  // Non-linear solver convergence weights (lazily initialized).
  reg.emplace<CActorConvergenceWeights>(e);

  // Copy of the island's adaptive preconditioner selection (written by the island solve).
  reg.emplace<CActorPreconditionerPolicyCopy>(e);

  // Volume discretization
  auto& femVolDisc = reg.emplace<CFemVolumeDiscretizationP1Q1>(e);
  {
    femVolDisc.femElements.reserve(actorTetMesh.GetNumElements());
    auto const meshCoords = actorTetMesh.GetNodeCoordinates();
    auto const meshConnec = actorTetMesh.GetElementConnectivity();
    int const meshNumEle = actorTetMesh.GetNumElements();
    for (int i = 0; i < meshNumEle; ++i) {
      femVolDisc.femElements.emplace_back(i, meshCoords, meshConnec);
    }
  }

  // Initialize recentering
  if (experimentalParams.useRecentering) {
    EmplaceSoftActorRigidPivotAndRecentering(reg, e, actorTetMesh, femVolDisc);
  }

  if (params.useContactSkin) {
    auto const& contactSkin = *shapePtr->GetContactSkin();
    auto const& surfaceDisc = reg.emplace<CFemSurfaceDiscretization>(
        e, CFemSurfaceDiscretization::Create(params.boundaryElementType, contactSkin));
    reg.emplace<CFemSurfaceDiscretizationLite>(
        e, CFemSurfaceDiscretizationLite::Create(params.boundaryElementType, contactSkin));
    linear_contact_skin::EmplaceComponents(
        reg,
        e,
        surfaceDisc,
        contactSkin,
        *shapePtr->GetContactSkinEmbedding(),
        actorTetMesh.GetNodeCoordinates());
  } else {
    auto const& boundaryDisc = reg.emplace<CFemBoundaryDiscretization>(
        e,
        CFemBoundaryDiscretization::Create(actorTetMesh, femVolDisc, params.boundaryElementType));

    boundaryDisc.Visit([&](auto const& disc) {
      BoundaryAssemblyData bdData(
          MakeConstSpan(disc.femElements),
          actorTetMesh.GetElementConnectivity(),
          nbs.GetNToN(),
          /*numFields*/ kSpaceDim3);
      reg.emplace<CBoundaryNodalBasedStructure>(e, std::move(bdData.nbs));
      reg.emplace<CBoundaryLocal2GlobalMap>(e, std::move(bdData.l2g));
    });
  }

  EmplaceSoftActorContact(reg, e, params, experimentalParams, useContact, shapePtr, error, flow);
  MOCHI_ERROR_RETURN(error);

  if (params.useContactSkin) {
    ecs::InvokeOnEntity(linear_contact_skin::UpdateBounds<TimeStep::Current>, reg, e);
  } else {
    ecs::InvokeOnEntity(soft::UpdateBounds<TimeStep::Current>, reg, e);
  }

  // Bounds used for collision detection.
  reg.emplace<CConservativeStepBounds>(e);

  // Lumped mass, for the convergence weights, and the mass matrix of a body with inertia but no
  // stress. A nested soft actor with posed inertia gets the latter in skinned::InitSkinnedActor.
  reg.emplace<CLumpedMassMatrix>(e);
  if (params.hasInertia && !params.hasStress) {
    reg.emplace<CMassMatrix>(e);
  }
  ecs::InvokeOnEntity(&soft::UpdateSoftMass, reg, e);
}

void mochi::WarnIfSoftDampingInactive(entt::registry const& reg, entt::entity e) {
  auto const& material = ecs::Get<CSoftMaterialParams const>(reg, e);
  if (!ecs::Has<TagUseInertia>(reg, e) && material.massDampingCoefficient > 0_r) {
    MOCHI_LOG_WARNING("Nonzero soft mass damping inactive because hasInertia is false.");
  }
  if (!ecs::Has<TagUseStress>(reg, e) && material.stiffnessDampingCoefficient > 0_r) {
    MOCHI_LOG_WARNING("Nonzero soft stiffness damping inactive because hasStress is false.");
  }
}
