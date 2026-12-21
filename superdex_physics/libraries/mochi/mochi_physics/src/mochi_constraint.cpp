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

#include "mochi_constraint.h"

#include "mochi_articulated_body.h"
#include "mochi_ecs.h"
#include "mochi_ecs_utils.h"
#include "mochi_group.h"
#include "mochi_query.h"
#include "mochi_rigid.h"
#include "mochi_rod.h"
#include "mochi_soft.h"
#include "mochi_soft_rom_components.h"
#include "mochi_soft_skinned.h"

#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/linear_algebra/matrix_operations.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/lie.h>

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

using namespace mochi;

#define MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error)                        \
  MOCHI_ERROR_IF_NOT(                                                                 \
      ((params).stiffness >= 0_r && IsFinite((params).stiffness)),                    \
      error,                                                                          \
      "Constraint stiffness must be non-negative and finite.");                       \
  MOCHI_ERROR_IF_NOT(                                                                 \
      ((params).damping >= 0_r && IsFinite((params).damping)),                        \
      error,                                                                          \
      "Constraint damping must be non-negative and finite.");                         \
  MOCHI_ERROR_IF_NOT(                                                                 \
      IsFinite((params).saturation), error, "Constraint saturation must be finite."); \
  MOCHI_ERROR_IF(                                                                     \
      (params).saturation == 0_r,                                                     \
      error,                                                                          \
      "Constraint saturation must not be zero. Use any negative value "               \
      "to disable saturation or a positive value to enable it.");                     \
  MOCHI_ERROR_RETURN(error);

#define MOCHI_VALIDATE_DEFORMABLE_ACTOR(reg, e, error)                  \
  MOCHI_ERROR_IF(                                                       \
      !(ecs::HasAny<TagSoftActor, TagShellActor, TagRodActor>(reg, e)), \
      error,                                                            \
      "Invalid actor type. Expected a soft, shell, or rod actor.");     \
  MOCHI_ERROR_IF(                                                       \
      (ecs::HasAny<TagRomActor, CRomFomSwitchingParams>(reg, e)),       \
      error,                                                            \
      "Deformable node constraints are not supported on ROM actors.");

#define MOCHI_VALIDATE_NOT_NESTED_SOFT_ACTOR(reg, e, error)                                  \
  MOCHI_ERROR_IF(                                                                            \
      ecs::Has<TagNestedSoftActor>(reg, e),                                                  \
      error,                                                                                 \
      "Deformable node coupling constraints are not supported on nested soft actors, whose " \
      "nodes are posed by skinning.");

static int DofsPerNode(entt::registry const& reg, entt::entity e) {
  if (ecs::HasAny<TagSoftActor, TagShellActor>(reg, e)) {
    // These actors only have displacement DoFs
    return 3;
  } else if (ecs::Has<TagRodActor>(reg, e)) {
    // Rod actors have an additional twist angle per node
    return 4;
  } else {
    // This branch should never become accessible via the user-facing API, so it asserts instead of
    // error-ing.
    MOCHI_ASSERT(false, "Expected a soft, shell, or rod actor");
    return 0;
  }
}

entt::entity mochi::TryGetParentArticulatedActor(
    ecs::PartialRegistry<CArticulatedEntity const> reg,
    entt::entity actor) {
  if (auto const* articulatedEntity = reg.try_get<CArticulatedEntity const>(actor)) {
    return articulatedEntity->entity;
  }
  return entt::null;
}

// Emplace the target components of a constraint, with equal current and old targets.
template <typename T>
static void EmplaceConstraintTargets(entt::registry& reg, entt::entity e, T const& value) {
  reg.emplace<CConstraintTarget<T, TimeStep::Current>>(e).value = value;
  reg.emplace<CConstraintTarget<T, TimeStep::StageStart>>(e).value = value;
  reg.emplace<CConstraintPrescribedMotion>(e);
}

void mochi::InitConstraint_RigidSphericalJoint(
    entt::registry& reg,
    entt::entity e,
    RigidSphericalJointConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(IsFinite(params.localPosA), error, "Local position A must be finite.");
  MOCHI_ERROR_IF_NOT(IsFinite(params.localPosB), error, "Local position B must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entities
  entt::entity objA = GetEntity(reg, ActorHandle(params.actorA), error);
  entt::entity objB = GetEntity(reg, ActorHandle(params.actorB), error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(objA == objB, error, "Constrained objects cannot be the same");
  MOCHI_ERROR_RETURN(error);

  // Make sure they are rigid bodies
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objA), error, "Invalid actor A type");
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objB), error, "Invalid actor B type");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {objA, objB};
  std::vector<std::vector<int>> actorDofs = {{0, 1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 5}};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::RigidSphericalJoint,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(2),
      params);
  info.name = "RigidSphericalJointConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::RigidSphericalJoint>>(e);
  data.posLocalA =
      params.localPosA - ToReal3(ecs::Get<CRigidBodyInertia>(reg, objA).GetCenterOfMassLocal());
  data.posLocalB =
      params.localPosB - ToReal3(ecs::Get<CRigidBodyInertia>(reg, objB).GetCenterOfMassLocal());
}

void mochi::InitConstraint_RigidPrismaticJoint(
    entt::registry& reg,
    entt::entity e,
    RigidPrismaticJointConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF(
      !IsFinite(params.freeAxis) || NearEqual(Norm(params.freeAxis), 0_r),
      error,
      "Free axis must be non-zero and finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  if (params.max && params.min) {
    MOCHI_ERROR_IF(
        params.max.value() < params.min.value(), error, "Wrong limits for prismatic joint");
    MOCHI_ERROR_RETURN(error);
  }

  // Get actor entities
  entt::entity objA = GetEntity(reg, ActorHandle(params.actorA), error);
  entt::entity objB = GetEntity(reg, ActorHandle(params.actorB), error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(objA == objB, error, "Constrained objects cannot be the same");
  MOCHI_ERROR_RETURN(error);

  // Make sure they are rigid bodies
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objA), error, "Invalid actor A type");
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objB), error, "Invalid actor B type");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {objA, objB};
  std::vector<std::vector<int>> actorDofs = {{0, 1, 2, 3, 4, 5}, {0, 1, 2}};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::RigidPrismaticJoint,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(2),
      params);
  info.name = "RigidPrismaticJointConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::RigidPrismaticJoint>>(e);
  // Compute local axis
  auto const& stateA = ecs::Get<CRigidState<TimeStep::Current> const>(reg, objA).value;
  auto localAxis = stateA.GetRotation().GetConjugate() * params.freeAxis;
  localAxis = Normalize(localAxis);
  // Compute local frame, the rotation taking localAxis onto +Z. Within 1e-3 rad of -Z, where the
  // minimal rotation's twist about Z depends on the tilt direction, it first flips π around X.
  bool const nearMinusZ = localAxis[2] < 0_r && NormSqr(Cross(localAxis, kReal3ZAxis)) <= 1e-6_r;
  Quaternion const flip = nearMinusZ ? Quaternion{1_r, 0_r, 0_r, 0_r} : Quaternion{};
  Real3 const flippedAxis = flip * localAxis;
  Real3 axis = Cross(flippedAxis, kReal3ZAxis);
  real const sinAngle = Norm(axis);
  if (sinAngle > 0_r) {
    axis *= ATan2(sinAngle, flippedAxis[2]) / sinAngle;
  }
  data.localFrame = Quaternion::FromRotationVector(axis) * flip;
  // Compute reference translation
  Real3 const trel = stateA.GetRotation().GetConjugate() *
      GetRigidCenterOfMassDifference<TimeStep::Current>(reg, objB, objA);
  data.tRef = data.localFrame * trel;
  // Add limits (optional)
  data.min = params.min;
  data.max = params.max;
}

// Returns the boundary node of a soft actor's reference mesh nearest to the world position `point`.
// Ties go to the lowest node index, as boundary nodes are in ascending order.
static int FindClosestBoundaryNode(
    entt::registry const& reg,
    entt::entity e,
    Double3 const& point,
    Error& error) {
  MOCHI_ERROR_IF(
      !ecs::Has<TagSoftActor>(reg, e), error, "findClosest is only supported for soft actors.");
  MOCHI_ERROR_RETURN(error, {});

  auto const& mesh = ecs::Get<CTetrahedralMesh const>(reg, e).mesh;
  PreciseTransformRT const worldFromSoft =
      ecs::Get<CRootTransform const>(reg, e).GetPreciseWorldFromLocal();
  auto nodes = mesh->GetNodeCoordinates();
  Real3 const pointMeshLocal =
      worldFromSoft.rotation.GetConjugate() * StaticCast<Real3>(point - worldFromSoft.translation);

  int closestNode = -1;
  real closestDistSqr = kInf;
  for (int node : mesh->GetBoundaryNodes()) {
    real const distSqr = NormSqr(nodes[node] - pointMeshLocal);
    if (distSqr < closestDistSqr) {
      closestNode = node;
      closestDistSqr = distSqr;
    }
  }

  MOCHI_ERROR_IF(
      closestNode < 0, error, "findClosest found no boundary node in the soft actor's mesh.");
  return closestNode;
}

// This function assumes that displacement DoFs are the first 3 DoFs of each node
static std::vector<int> NodeIndexToDisplacementDofs(int nodeIndex, int dofsPerNode) {
  auto offset = nodeIndex * dofsPerNode;
  return std::vector<int>{offset + 0, offset + 1, offset + 2};
}

static Real3
GetNodeCoordinates(entt::registry const& reg, entt::entity e, int index, Error& error) {
  auto allCoords = [&]() {
    if (auto const* tetMesh = ecs::TryGet<CTetrahedralMesh const>(reg, e)) {
      // Soft actor
      return tetMesh->mesh->GetNodeCoordinates();
    } else if (auto const* polylineMesh = ecs::TryGet<CPolylineMesh const>(reg, e)) {
      // Rod actor. Rod constraints always use centerline node indices, even when the actor exposes
      // an authored surface mesh.
      MOCHI_ASSERT_VERBOSE(ecs::Has<TagRodActor>(reg, e), "Expected a rod actor");
      return polylineMesh->nodes;
    } else if (auto const* triMesh = ecs::TryGet<CTriangularMesh const>(reg, e)) {
      // Shell actor
      MOCHI_ASSERT_VERBOSE(ecs::Has<TagShellActor>(reg, e), "Expected a shell actor");
      return triMesh->mesh->GetNodeCoordinates();
    } else {
      MOCHI_ERROR_SET(error, "Expected a soft, shell, or rod actor");
      return Span<Real3 const>{};
    }
  }();
  MOCHI_ERROR_IF((index < 0) || (index >= isize(allCoords)), error, "Node index out-of-bounds");
  MOCHI_ERROR_RETURN(error, {});
  return allCoords[index];
}

void mochi::InitConstraint_DeformableNodeToDeformableNode(
    entt::registry& reg,
    entt::entity e,
    DeformableNodeToDeformableNodeConstraintParams const& params,
    Error& error) {
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entities
  entt::entity objA = GetEntity(reg, ActorHandle(params.actorA), error);
  entt::entity objB = GetEntity(reg, ActorHandle(params.actorB), error);
  MOCHI_ERROR_RETURN(error);

  // Make sure they are deformable bodies
  MOCHI_VALIDATE_DEFORMABLE_ACTOR(reg, objA, error);
  MOCHI_VALIDATE_DEFORMABLE_ACTOR(reg, objB, error);
  MOCHI_VALIDATE_NOT_NESTED_SOFT_ACTOR(reg, objA, error);
  MOCHI_VALIDATE_NOT_NESTED_SOFT_ACTOR(reg, objB, error);
  MOCHI_ERROR_RETURN(error);

  // If requested, define constraint based on closest nodes to the mid-point of the transforms
  DeformableNodeToDeformableNodeConstraintParams paramsIn = params;
  if (params.findClosest) {
    auto const& softTransA = ecs::Get<CRootTransform const>(reg, objA).GetWorldFromLocal();
    auto const& softTransB = ecs::Get<CRootTransform const>(reg, objB).GetWorldFromLocal();
    Double3 const midPoint = 0.5 *
        (StaticCast<Double3>(softTransA.GetTranslation()) +
         StaticCast<Double3>(softTransB.GetTranslation()));
    paramsIn.nodeIndexA = FindClosestBoundaryNode(reg, objA, midPoint, error);
    paramsIn.nodeIndexB = FindClosestBoundaryNode(reg, objB, midPoint, error);
    MOCHI_ERROR_RETURN(error);
  }

  // Get the node coordinates
  Real3 restA = GetNodeCoordinates(reg, objA, paramsIn.nodeIndexA, error);
  Real3 restB = GetNodeCoordinates(reg, objB, paramsIn.nodeIndexB, error);
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {objA, objB};
  int const dofsPerNodeA = DofsPerNode(reg, objA);
  int const dofsPerNodeB = DofsPerNode(reg, objB);
  std::vector<std::vector<int>> actorDofs = {
      NodeIndexToDisplacementDofs(paramsIn.nodeIndexA, dofsPerNodeA),
      NodeIndexToDisplacementDofs(paramsIn.nodeIndexB, dofsPerNodeB)};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::DeformableNodeToDeformableNode,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(2),
      paramsIn);
  info.name = "DeformableNodeToDeformableNodeConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::DeformableNodeToDeformableNode>>(e);
  data.restA = restA;
  data.restB = restB;
}

// Helper to get displacement values from a deformable actor, which may be a rod (CRodPose)
// or a soft/shell actor (CDisplacementSlice).
template <TimeStep kTimeStep, typename RegT>
static Real3 GetDeformableDisplacement(RegT const& reg, entt::entity actor, Span<int const> dofs) {
  if (auto const* rodPose = reg.template try_get<CRodPose<kTimeStep> const>(actor)) {
    auto const& d = rodPose->value.displacements;
    return Real3{d[dofs[0]], d[dofs[1]], d[dofs[2]]};
  }
  auto const& d = reg.template get<CDisplacementSlice<real, kTimeStep> const>(actor).value;
  return Real3{d[dofs[0]], d[dofs[1]], d[dofs[2]]};
}

// Returns the DoFs of both nodes of a rod element (displacements and twist), after validating the
// element index
static std::array<int, 2 * fem::kNumRodFields> GetRodElementDofs(
    entt::registry const& reg,
    entt::entity rodActor,
    int elementIndex,
    Error& error) {
  auto const& polylineMesh = ecs::Get<CPolylineMesh const>(reg, rodActor);
  MOCHI_ERROR_IF(
      elementIndex < 0 || elementIndex >= polylineMesh.NumElements(),
      error,
      "Element index out of bounds");
  MOCHI_ERROR_RETURN(error, {});
  Int2 const en = polylineMesh.ElementNodes(elementIndex);
  std::array<int, 2 * fem::kNumRodFields> dofs MOCHI_NO_INIT;
  for (int i = 0; i < fem::kNumRodFields; ++i) {
    dofs[i] = fem::kNumRodFields * en[0] + i;
    dofs[fem::kNumRodFields + i] = fem::kNumRodFields * en[1] + i;
  }
  return dofs;
}

namespace {
// Inputs to evaluate the world rotation of a rod element
struct RodElementRotationInputs {
  TransformRT worldFromLocal;
  Vec4r X0;
  Vec4r X1;
  Vec4r frameAxis;
  NdArray<real, 2 * fem::kNumRodFields> dofs;
};

using RodElementRotationReg = ecs::PartialRegistry<
    CRodPose<TimeStep::Current> const,
    CRodPose<TimeStep::StageStart> const,
    CPolylineMesh const,
    CRootTransform const>;
} // namespace

template <TimeStep kTimeStep>
static RodElementRotationInputs
GetRodElementRotationInputs(RodElementRotationReg reg, entt::entity rodActor, int elementIndex) {
  auto const& polylineMesh = reg.get<CPolylineMesh const>(rodActor);
  auto const& pose = reg.get<CRodPose<kTimeStep> const>(rodActor).value;
  Int2 const en = polylineMesh.ElementNodes(elementIndex);
  RodElementRotationInputs inputs MOCHI_NO_INIT;
  inputs.worldFromLocal = reg.get<CRootTransform const>(rodActor).GetWorldFromLocal();
  inputs.X0 = ToSimd(polylineMesh.nodes[en[0]]);
  inputs.X1 = ToSimd(polylineMesh.nodes[en[1]]);
  inputs.frameAxis = Normalize<3>(ToSimd(pose.frameAxes[elementIndex]));
  Store(&(inputs.dofs[0]), Load<Vec4r>(&(pose.displacements[fem::kNumRodFields * en[0]])));
  Store(
      &(inputs.dofs[fem::kNumRodFields]),
      Load<Vec4r>(&(pose.displacements[fem::kNumRodFields * en[1]])));
  return inputs;
}

static Quaternion
GetRodElementRotation(entt::registry const& reg, entt::entity rodActor, int elementIndex) {
  auto const inputs = GetRodElementRotationInputs<TimeStep::Current>(reg, rodActor, elementIndex);
  VMatrix3x3r rotLocalMat MOCHI_NO_INIT;
  fem::ComputeRodElementRotationLocal(
      inputs.X0, inputs.X1, inputs.frameAxis, MakeConstSpan(inputs.dofs), rotLocalMat, nullptr);
  return inputs.worldFromLocal.GetRotation() * Normalize(QuaternionFromMatrix(rotLocalMat));
}

void mochi::InitConstraint_DeformableNodeToRigid(
    entt::registry& reg,
    entt::entity e,
    DeformableNodeToRigidConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(IsFinite(params.rigidLocalPos), error, "Rigid local position must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entities
  entt::entity objRigid = GetEntity(reg, ActorHandle(params.rigidActor), error);
  entt::entity objDeformable = GetEntity(reg, ActorHandle(params.deformableActor), error);
  MOCHI_ERROR_RETURN(error);

  // Make sure they are rigid and deformable bodies
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objRigid), error, "Invalid rigid actor type");
  MOCHI_VALIDATE_DEFORMABLE_ACTOR(reg, objDeformable, error);
  MOCHI_VALIDATE_NOT_NESTED_SOFT_ACTOR(reg, objDeformable, error);
  MOCHI_ERROR_RETURN(error);

  TransformRT const& rbState = ecs::Get<CRigidState<TimeStep::Current> const>(reg, objRigid).value;
  Double3 const& rbOrigin = ecs::Get<CRootTransform const>(reg, objRigid).GetStateOrigin();
  auto rbLocalCom = ecs::Get<CRigidBodyInertia const>(reg, objRigid).GetCenterOfMassLocal();

  // If requested, define constraint based on the closest node to the rigid actor's point
  DeformableNodeToRigidConstraintParams paramsIn = params;
  if (params.findClosest) {
    paramsIn.deformableNodeIndex = FindClosestBoundaryNode(
        reg,
        objDeformable,
        rbOrigin + StaticCast<Double3>(rbState.GetTranslation()) +
            StaticCast<Double3>(
                rbState.TransformDirection(params.rigidLocalPos - ToReal3(rbLocalCom))),
        error);
    MOCHI_ERROR_RETURN(error);
  }

  // Get the node coordinates
  Real3 restDeformable =
      GetNodeCoordinates(reg, objDeformable, paramsIn.deformableNodeIndex, error);
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {objRigid, objDeformable};
  int const dofsPerNode = DofsPerNode(reg, objDeformable);
  std::vector<std::vector<int>> actorDofs = {
      {0, 1, 2, 3, 4, 5}, NodeIndexToDisplacementDofs(paramsIn.deformableNodeIndex, dofsPerNode)};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::DeformableNodeToRigid,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(2),
      paramsIn);
  info.name = "DeformableNodeToRigidConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::DeformableNodeToRigid>>(e);
  data.restDeformable = restDeformable;
  if (params.fixToDeformablePos) {
    auto const dofs = NodeIndexToDisplacementDofs(paramsIn.deformableNodeIndex, dofsPerNode);
    Real3 dispDeformable =
        GetDeformableDisplacement<TimeStep::Current>(reg, objDeformable, MakeConstSpan(dofs));
    auto const& deformableTrans =
        ecs::Get<CRootTransform const>(reg, objDeformable).GetWorldFromLocal();
    // Form the node's offset from the rigid body from the frames' relative translation, not from
    // world positions, so that the attachment starts at zero deviation far from the origin too.
    Quaternion const& rotDeformable = deformableTrans.GetRotation();
    Vec4r const offsetWorld =
        (ToSimd(Rebase(deformableTrans.GetTranslation(), /*from=*/{}, rbOrigin)) -
         rbState.VGetTranslation()) +
        rotDeformable * ToSimd(data.restDeformable) + rotDeformable * ToSimd(dispDeformable);
    data.posLocalRigid = ToReal3(rbState.TransformDirectionInverse(offsetWorld));
  } else {
    data.posLocalRigid = params.rigidLocalPos - ToReal3(rbLocalCom);
  }
}

void mochi::InitConstraint_JointRotationRange(
    entt::registry& reg,
    entt::entity e,
    JointRotationRangeConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.refFrameRotVec), error, "Reference frame rotation vector must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entities
  entt::entity objA = GetEntity(reg, ActorHandle(params.actorA), error);
  entt::entity objB = GetEntity(reg, ActorHandle(params.actorB), error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(objA == objB, error, "Constrained objects cannot be the same");
  MOCHI_ERROR_RETURN(error);

  // Make sure they are rigid bodies
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objA), error, "Invalid actor A type");
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objB), error, "Invalid actor B type");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {objA, objB};
  std::vector<std::vector<int>> actorDofs = {{3, 4, 5}, {3, 4, 5}};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::JointRotationRange,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(2),
      params);
  info.name = "JointRotationRangeConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::JointRotationRange>>(e);
  // Compute joint frame in rest configuration
  auto const& rotA = ecs::Get<CRigidState<TimeStep::Current> const>(reg, objA).value.GetRotation();
  Quaternion qR = Quaternion::FromRotationVector(params.refFrameRotVec);
  data.q0 = Normalize(rotA.GetConjugate() * qR);
  // Set reference rotation
  if (params.rangeAroundRest) {
    auto const& rotB =
        ecs::Get<CRigidState<TimeStep::Current> const>(reg, objB).value.GetRotation();
    data.qr = Normalize(RelativeRotation_Reference(rotA, rotB, data.q0));
  } else {
    data.qr = Quaternion::Identity();
  }
  // Set ranges
  data.minRotVec = {params.angleRangeX[0], params.angleRangeY[0], params.angleRangeZ[0]};
  data.maxRotVec = {params.angleRangeX[1], params.angleRangeY[1], params.angleRangeZ[1]};
}

void mochi::InitConstraint_JointRotationTracking(
    entt::registry& reg,
    entt::entity e,
    JointRotationTrackingConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.refFrameRotVec), error, "Reference frame rotation vector must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entities
  entt::entity objA = GetEntity(reg, ActorHandle(params.actorA), error);
  entt::entity objB = GetEntity(reg, ActorHandle(params.actorB), error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(objA == objB, error, "Constrained objects cannot be the same");
  MOCHI_ERROR_RETURN(error);

  // Make sure they are rigid bodies
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objA), error, "Invalid actor A type");
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, objB), error, "Invalid actor B type");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {objA, objB};
  std::vector<std::vector<int>> actorDofs = {{3, 4, 5}, {3, 4, 5}};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::JointRotationTracking,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(2),
      params);
  info.name = "JointRotationTrackingConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::JointRotationTracking>>(e);
  // Compute joint frame in rest configuration
  auto const& rotA = ecs::Get<CRigidState<TimeStep::Current> const>(reg, objA).value.GetRotation();
  auto const& rotB = ecs::Get<CRigidState<TimeStep::Current> const>(reg, objB).value.GetRotation();
  Quaternion qR = Quaternion::FromRotationVector(params.refFrameRotVec);
  data.q0 = Normalize(rotA.GetConjugate() * qR);

  // Create targets. Initialize the target rotation as the current relative rotation
  EmplaceConstraintTargets(reg, e, Normalize(rotA.GetConjugate() * rotB));
}

void mochi::InitConstraint_RodElementRotationToRigid(
    entt::registry& reg,
    entt::entity e,
    RodElementRotationToRigidConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.refFrameRotVec), error, "Reference frame rotation vector must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entities
  entt::entity rigidActor = GetEntity(reg, ActorHandle(params.rigidActor), error);
  entt::entity rodActor = GetEntity(reg, ActorHandle(params.rodActor), error);
  MOCHI_ERROR_RETURN(error);

  // Make sure they are rigid and rod actors
  MOCHI_ERROR_IF(!ecs::Has<TagRigidActor>(reg, rigidActor), error, "Invalid rigid actor type");
  MOCHI_ERROR_IF(!ecs::Has<TagRodActor>(reg, rodActor), error, "Invalid rod actor type");
  MOCHI_ERROR_RETURN(error);

  auto const rodDofs = GetRodElementDofs(reg, rodActor, params.elementIndex, error);
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {rigidActor, rodActor};
  std::vector<std::vector<int>> actorDofs = {
      {3, 4, 5}, std::vector<int>(rodDofs.begin(), rodDofs.end())};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::RodElementRotationToRigid,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(2),
      params);
  info.name = "RodElementRotationToRigidConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::RodElementRotationToRigid>>(e);
  data.elementIndex = params.elementIndex;
  // Compute joint frame in rest configuration
  auto const& rotRigid =
      ecs::Get<CRigidState<TimeStep::Current> const>(reg, rigidActor).value.GetRotation();
  Quaternion qR = Quaternion::FromRotationVector(params.refFrameRotVec);
  data.q0 = Normalize(rotRigid.GetConjugate() * qR);

  // Create targets. Initialize the target rotation as the current relative rotation
  Quaternion const rotRod = GetRodElementRotation(reg, rodActor, params.elementIndex);
  EmplaceConstraintTargets(reg, e, Normalize(rotRigid.GetConjugate() * rotRod));
}

void mochi::InitConstraint_RodElementRotation(
    entt::registry& reg,
    entt::entity e,
    RodElementRotationConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.refFrameRotVec), error, "Reference frame rotation vector must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entity
  entt::entity rodActor = GetEntity(reg, ActorHandle(params.actor), error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!ecs::Has<TagRodActor>(reg, rodActor), error, "Invalid rod actor type");
  MOCHI_ERROR_RETURN(error);

  auto const rodDofs = GetRodElementDofs(reg, rodActor, params.elementIndex, error);
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {rodActor};
  std::vector<std::vector<int>> actorDofs = {std::vector<int>(rodDofs.begin(), rodDofs.end())};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::RodElementRotation,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(1),
      params);
  info.name = "RodElementRotationConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::RodElementRotation>>(e);
  data.elementIndex = params.elementIndex;
  data.q0 = Quaternion::FromRotationVector(params.refFrameRotVec);

  // Create targets. Initialize the target rotation as the current rotation
  EmplaceConstraintTargets(reg, e, GetRodElementRotation(reg, rodActor, params.elementIndex));
}

void mochi::InitConstraint_RigidPivotPosition(
    entt::registry& reg,
    entt::entity e,
    RigidPivotPositionConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(IsFinite(params.targetPosition), error, "Target position must be finite.");
  MOCHI_ERROR_IF_NOT(IsFinite(params.localPosition), error, "Local position must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  ActorHandle handle(params.actor);
  auto actore = GetEntity(reg, handle, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      !ecs::Has<CRigidState<TimeStep::Current>>(reg, actore),
      error,
      "Invalid actor type for this handle");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {actore};
  std::vector<std::vector<int>> actorDofs = {{0, 1, 2, 3, 4, 5}};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::RigidPivotPosition,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(1),
      params);
  info.name = "RigidPivotPositionConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::RigidPivotPosition>>(e);
  data.posLocal = params.localPosition;

  // Create targets
  EmplaceConstraintTargets(reg, e, params.targetPosition);
}

void mochi::InitConstraint_RigidPivotToRigidTarget(
    entt::registry& reg,
    entt::entity e,
    RigidPivotToRigidTargetConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(IsFinite(params.localPosition), error, "Local position must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  ActorHandle handle(params.actor);
  auto actore = GetEntity(reg, handle, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      !ecs::Has<CRigidState<TimeStep::Current>>(reg, actore),
      error,
      "Invalid actor type for this handle");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {actore};
  std::vector<std::vector<int>> actorDofs = {{0, 1, 2, 3, 4, 5}};
  std::vector<std::vector<int>> actorTargets = {{0, 1, 2, 3, 4, 5}};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::RigidPivotToRigidTarget,
      std::move(actors),
      std::move(actorDofs),
      std::move(actorTargets),
      params);
  info.name = "RigidPivotToRigidTargetConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::RigidPivotToRigidTarget>>(e);
  data.posLocal = params.localPosition;

  // Create targets
  EmplaceConstraintTargets(reg, e, params.targetTransform);
}

void mochi::InitConstraint_RigidPivotRotation(
    entt::registry& reg,
    entt::entity e,
    RigidPivotRotationConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(IsFinite(params.targetRotation), error, "Target rotation must be finite.");
  MOCHI_ERROR_IF_NOT(IsFinite(params.localRotation), error, "Local rotation must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  ActorHandle handle(params.actor);
  auto actore = GetEntity(reg, handle, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      !ecs::Has<CRigidState<TimeStep::Current>>(reg, actore),
      error,
      "Invalid actor type for this handle");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {actore};
  std::vector<std::vector<int>> actorDofs = {{3, 4, 5}};
  std::vector<std::vector<int>> actorTargets = {{3, 4, 5}};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::RigidPivotRotation,
      std::move(actors),
      std::move(actorDofs),
      std::move(actorTargets),
      params);
  info.name = "RigidPivotRotationConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::RigidPivotRotation>>(e);
  data.rotLocal = Quaternion::FromRotationVector(params.localRotation);

  // Create targets
  EmplaceConstraintTargets(reg, e, Quaternion::FromRotationVector(params.targetRotation));
}

void mochi::InitConstraint_DeformableNodePosition(
    entt::registry& reg,
    entt::entity e,
    DeformableNodePositionConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(IsFinite(params.position), error, "Deformable node position must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entity
  entt::entity obj = GetEntity(reg, ActorHandle(params.actor), error);
  MOCHI_ERROR_RETURN(error);

  // Make sure it is a deformable actor
  MOCHI_VALIDATE_DEFORMABLE_ACTOR(reg, obj, error);
  MOCHI_ERROR_RETURN(error);

  // Get the node coordinates
  Real3 rest = GetNodeCoordinates(reg, obj, params.nodeIndex, error);
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {obj};
  int const dofsPerNode = DofsPerNode(reg, obj);
  std::vector<std::vector<int>> actorDofs = {
      NodeIndexToDisplacementDofs(params.nodeIndex, dofsPerNode)};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::DeformableNodePosition,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(1),
      params);
  info.name = "DeformableNodePositionConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::DeformableNodePosition>>(e);
  data.rest = rest;

  // Create targets
  EmplaceConstraintTargets(reg, e, params.position);
}

void mochi::InitConstraint_ArticulatedSingleDofTarget(
    entt::registry& reg,
    entt::entity e,
    ArticulatedSingleDofTargetConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(IsFinite(params.targetValue), error, "Target DoF must be finite.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entity
  entt::entity obj = GetEntity(reg, ActorHandle(params.actor), error);
  MOCHI_ERROR_RETURN(error);

  // Make sure the actor is an articulated body
  MOCHI_ERROR_IF_NOT(ecs::Has<TagArticulatedActor>(reg, obj), error, "Invalid actor type");
  MOCHI_ERROR_RETURN(error);

  // Ensure the joint is in the valid range
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, obj).shape->GetJointsData();
  MOCHI_ERROR_IF(
      params.jointIndex < 0 || params.jointIndex >= isize(joints->dofInfo),
      error,
      "The joint id is not valid");
  MOCHI_ERROR_RETURN(error);

  // Ensure the joint is a translation or 1D joint
  auto const& dofInfo = joints->dofInfo[params.jointIndex];
  MOCHI_ERROR_IF_NOT(
      dofInfo.transSize > 0 || dofInfo.rotSize == 1,
      error,
      "ArticulatedSingleDofTargetConstraint must affect a translation or 1D joint");
  MOCHI_ERROR_RETURN(error);

  // Ensure the target dof is valid
  MOCHI_ERROR_IF(
      (params.dofIndex < 0) || (params.dofIndex >= dofInfo.GetSize()) ||
          (dofInfo.rotSize == 3 && params.dofIndex >= dofInfo.transSize),
      error,
      "Wrong dof index for ArticulatedSingleDofTargetConstraint");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {obj};
  std::vector<std::vector<int>> actorDofs = {{dofInfo.offset + params.dofIndex}};
  std::vector<std::vector<int>> actorTargets = {{dofInfo.offset + params.dofIndex}};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::ArticulatedSingleDofTarget,
      std::move(actors),
      std::move(actorDofs),
      std::move(actorTargets),
      params);
  info.name = "ArticulatedSingleDofTargetConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::ArticulatedSingleDofTarget>>(e);
  data.jointIdx = params.jointIndex;
  data.dofIdx = params.dofIndex;

  // Create targets
  EmplaceConstraintTargets(reg, e, params.targetValue);
}

void mochi::InitConstraint_Articulated3dRotationTarget(
    entt::registry& reg,
    entt::entity e,
    Articulated3dRotationTargetConstraintParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(IsFinite(params.target), error, "Target quaternion must be finite.");
  MOCHI_ERROR_IF(NearEqual(Norm(params.target), 0_r), error, "Target quaternion must be non-zero.");
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entity
  entt::entity obj = GetEntity(reg, ActorHandle(params.actor), error);
  MOCHI_ERROR_RETURN(error);

  // Make sure the actor is an articulated body
  MOCHI_ERROR_IF_NOT(ecs::Has<TagArticulatedActor>(reg, obj), error, "Invalid actor type");
  MOCHI_ERROR_RETURN(error);

  // Ensure the joint is in the valid range
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, obj).shape->GetJointsData();
  MOCHI_ERROR_IF(
      params.jointIndex < 0 || params.jointIndex >= isize(joints->dofInfo),
      error,
      "The joint id is not valid");
  MOCHI_ERROR_RETURN(error);

  // Ensure the joint is a 3D rotation joint (spherical or free)
  auto const& dofInfo = joints->dofInfo[params.jointIndex];
  MOCHI_ERROR_IF(
      dofInfo.rotSize != 3,
      error,
      "Articulated3dRotationTargetConstraint must affect a joint with 3D rotation (spherical or free)");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {obj};
  std::vector<std::vector<int>> actorDofs(1);
  actorDofs[0].resize(3);
  std::iota(actorDofs[0].begin(), actorDofs[0].end(), dofInfo.GetRotOffset());
  std::vector<std::vector<int>> actorTargets = {actorDofs[0]};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::Articulated3dRotationTarget,
      std::move(actors),
      std::move(actorDofs),
      std::move(actorTargets),
      params);
  info.name = "Articulated3dRotationTargetConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::Articulated3dRotationTarget>>(e);
  data.jointIdx = params.jointIndex;

  // Create targets
  EmplaceConstraintTargets(reg, e, Normalize(params.target));
}

void mochi::InitConstraint_ArticulatedSingleDofRange(
    entt::registry& reg,
    entt::entity e,
    ArticulatedSingleDofRangeConstraintParams const& params,
    Error& error) {
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entity
  entt::entity obj = GetEntity(reg, ActorHandle(params.actor), error);
  MOCHI_ERROR_RETURN(error);

  // Make sure the actor is an articulated body
  MOCHI_ERROR_IF_NOT(ecs::Has<TagArticulatedActor>(reg, obj), error, "Invalid actor type");
  MOCHI_ERROR_RETURN(error);

  // Ensure the joint is in the valid range
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, obj).shape->GetJointsData();
  MOCHI_ERROR_IF(
      params.jointIndex < 0 || params.jointIndex >= isize(joints->dofInfo),
      error,
      "The joint id is not valid");
  MOCHI_ERROR_RETURN(error);

  // Ensure the joint is a translation or 1D joint
  auto const& dofInfo = joints->dofInfo[params.jointIndex];
  MOCHI_ERROR_IF_NOT(
      dofInfo.transSize > 0 || dofInfo.rotSize == 1,
      error,
      "ArticulatedSingleDofRangeConstraint must affect a translation or 1D joint");
  MOCHI_ERROR_RETURN(error);

  // Ensure the target dof is valid
  MOCHI_ERROR_IF(
      (params.dofIndex < 0) || (params.dofIndex >= dofInfo.GetSize()) ||
          (dofInfo.rotSize == 3 && params.dofIndex >= dofInfo.transSize),
      error,
      "Wrong dof index for ArticulatedSingleDofRangeConstraint");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {obj};
  std::vector<std::vector<int>> actorDofs(1);
  actorDofs[0] = {dofInfo.offset + params.dofIndex};
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::ArticulatedSingleDofRange,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(1),
      params);
  info.name = "ArticulatedSingleDofRangeConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::ArticulatedSingleDofRange>>(e);
  data.jointIdx = params.jointIndex;
  data.dofIdx = params.dofIndex;
  data.minValue = params.minValue;
  data.maxValue = params.maxValue;
}

void mochi::InitConstraint_Articulated3dRotationRange(
    entt::registry& reg,
    entt::entity e,
    Articulated3dRotationRangeConstraintParams const& params,
    Error& error) {
  MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS(params, error);
  MOCHI_PROFILE_SCOPE();

  // Get actor entity
  entt::entity obj = GetEntity(reg, ActorHandle(params.actor), error);
  MOCHI_ERROR_RETURN(error);

  // Make sure the actor is an articulated body
  MOCHI_ERROR_IF_NOT(ecs::Has<TagArticulatedActor>(reg, obj), error, "Invalid actor type");
  MOCHI_ERROR_RETURN(error);

  // Ensure the joint is in the valid range
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, obj).shape->GetJointsData();
  MOCHI_ERROR_IF(
      params.jointIndex < 0 || params.jointIndex >= isize(joints->dofInfo),
      error,
      "The joint id is not valid");
  MOCHI_ERROR_RETURN(error);

  // Ensure the joint is a 3D rotation joint (spherical or free)
  auto const& dofInfo = joints->dofInfo[params.jointIndex];
  MOCHI_ERROR_IF(
      dofInfo.rotSize != 3,
      error,
      "Articulated3dRotationTargetConstraint must affect a joint with 3D rotation (spherical or free)");
  MOCHI_ERROR_RETURN(error);

  // Create constraint info
  std::vector<entt::entity> actors = {obj};
  std::vector<std::vector<int>> actorDofs(1);
  actorDofs[0].resize(3);
  std::iota(actorDofs[0].begin(), actorDofs[0].end(), dofInfo.GetRotOffset());
  auto& info = reg.emplace<CConstraintInfo>(
      e,
      reg,
      ConstraintType::Articulated3dRotationRange,
      std::move(actors),
      std::move(actorDofs),
      std::vector<std::vector<int>>(1),
      params);
  info.name = "Articulated3dRotationRangeConstraint";

  // Create specific constraint data
  auto& data = reg.emplace<CConstraintData<ConstraintType::Articulated3dRotationRange>>(e);
  data.jointIdx = params.jointIndex;
  data.minValues = params.minValues;
  data.maxValues = params.maxValues;
}

#undef MOCHI_VALIDATE_COMMON_CONSTRAINT_PARAMS
#undef MOCHI_VALIDATE_DEFORMABLE_ACTOR
#undef MOCHI_VALIDATE_NOT_NESTED_SOFT_ACTOR

namespace {
// Partial registries for the evaluation of constraints and their Jacobians.
using RigidConstraintReg = ecs::PartialRegistry<
    CRootTransform const,
    CRigidState<TimeStep::Current> const,
    CRigidState<TimeStep::StageStart> const,
    CTimeIntegratorState const>;

using DeformableConstraintReg = ecs::PartialRegistry<
    CDisplacementSlice<real, TimeStep::Current> const,
    CDisplacementSlice<real, TimeStep::StageStart> const,
    CRodPose<TimeStep::Current> const,
    CRodPose<TimeStep::StageStart> const,
    CRootTransform const,
    CSkinnedComposition const, // Nested soft actors, and the links that skin them
    CArticulatedSkinningData const,
    CArticulatedLinkTransforms<TimeStep::Current> const,
    CArticulatedLinkTransforms<TimeStep::StageStart> const,
    CGroupMembers const,
    CTimeIntegratorState const>;

using DeformableAndRigidConstraintReg = ecs::PartialRegistry<
    CDisplacementSlice<real, TimeStep::Current> const,
    CDisplacementSlice<real, TimeStep::StageStart> const,
    CRodPose<TimeStep::Current> const,
    CRodPose<TimeStep::StageStart> const,
    CRootTransform const,
    CRigidState<TimeStep::Current> const,
    CRigidState<TimeStep::StageStart> const,
    CTimeIntegratorState const>;

using PivotConstraintReg = ecs::PartialRegistry<
    CRootTransform const,
    CRigidState<TimeStep::Current> const,
    CRigidState<TimeStep::StageStart> const,
    CRigidBodyInertia const,
    CMeshPivot const,
    CTimeIntegratorState const>;

using ArticulatedConstraintReg = ecs::PartialRegistry<
    CArticulatedReducedPose<TimeStep::Current> const,
    CArticulatedReducedPose<TimeStep::StageStart> const,
    CArticulatedBodyShape const,
    CArticulatedJointPoseInfo const,
    CTimeIntegratorState const>;

using RodAndRigidConstraintReg = ecs::PartialRegistry<
    CRigidState<TimeStep::Current> const,
    CRigidState<TimeStep::StageStart> const,
    CRodPose<TimeStep::Current> const,
    CRodPose<TimeStep::StageStart> const,
    CPolylineMesh const,
    CRootTransform const,
    CTimeIntegratorState const>;

using RodConstraintReg = ecs::PartialRegistry<
    CRodPose<TimeStep::Current> const,
    CRodPose<TimeStep::StageStart> const,
    CPolylineMesh const,
    CRootTransform const,
    CTimeIntegratorState const>;

// Partial registry for global assembly that requires link actor lookups
using LinkActorAssemblyReg =
    ecs::PartialRegistry<CArticulatedEntity const, CArticulatedJacobian const, CDofOffset const>;

// The target type of constraints that have no target value. It is only declared, so that a lookup
// of their target components, which they don't have, fails to compile.
struct NoTarget;

// Traits to map ConstraintType to its PartialRegistry type and target type
template <ConstraintType kType>
struct ConstraintTraits {};

#define MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(kType, kReg, kTargetType) \
  template <>                                                        \
  struct ConstraintTraits<ConstraintType::kType> {                   \
    using RegistryType = kReg;                                       \
    using TargetType = kTargetType;                                  \
  }

MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(RigidSphericalJoint, RigidConstraintReg, NoTarget);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(RigidPrismaticJoint, RigidConstraintReg, NoTarget);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(
    DeformableNodeToDeformableNode,
    DeformableConstraintReg,
    NoTarget);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(
    DeformableNodeToRigid,
    DeformableAndRigidConstraintReg,
    NoTarget);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(DeformableNodePosition, DeformableConstraintReg, Real3);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(JointRotationRange, RigidConstraintReg, NoTarget);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(JointRotationTracking, RigidConstraintReg, Quaternion);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(RodElementRotationToRigid, RodAndRigidConstraintReg, Quaternion);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(RodElementRotation, RodConstraintReg, Quaternion);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(RigidPivotPosition, PivotConstraintReg, Real3);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(RigidPivotToRigidTarget, PivotConstraintReg, TransformRT);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(RigidPivotRotation, RigidConstraintReg, Quaternion);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(ArticulatedSingleDofTarget, ArticulatedConstraintReg, real);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(
    Articulated3dRotationTarget,
    ArticulatedConstraintReg,
    Quaternion);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(ArticulatedSingleDofRange, ArticulatedConstraintReg, NoTarget);
MOCHI_SPECIALIZE_CONSTRAINT_TRAITS(Articulated3dRotationRange, ArticulatedConstraintReg, NoTarget);

#undef MOCHI_SPECIALIZE_CONSTRAINT_TRAITS
} // namespace

// Overloaded constraint evaluation functions
template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    RigidConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::RigidSphericalJoint> const& data,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 12>* outJac,
    bool& outActive) {
  auto const& stateA = reg.get<CRigidState<kTimeStep> const>(info.actors[0]);
  auto const& stateB = reg.get<CRigidState<kTimeStep> const>(info.actors[1]);

  // The joint depends on the translations only through their difference, so A sits at the origin.
  TransformRT const poseA{stateA.value.GetRotation()};
  TransformRT const poseB{
      stateB.value.GetRotation(),
      GetRigidCenterOfMassDifference(
          stateB,
          reg.get<CRootTransform const>(info.actors[1]),
          stateA,
          reg.get<CRootTransform const>(info.actors[0]))};
  EvalRigidSphericalJointConstraint(poseA, poseB, data.posLocalA, data.posLocalB, outC, outJac);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    RigidConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::RigidPrismaticJoint> const& data,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 9>* outJac,
    bool& outActive) {
  auto const& stateA = reg.get<CRigidState<kTimeStep> const>(info.actors[0]);

  // The joint depends on the translations only through their difference, so A sits at the origin.
  TransformRT const poseA{stateA.value.GetRotation()};
  Real3 const posB = GetRigidCenterOfMassDifference(
      reg.get<CRigidState<kTimeStep> const>(info.actors[1]),
      reg.get<CRootTransform const>(info.actors[1]),
      stateA,
      reg.get<CRootTransform const>(info.actors[0]));
  EvalRigidPrismaticJointConstraint(
      poseA, posB, data.localFrame, data.tRef, data.max, data.min, outC, outJac);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    DeformableConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::DeformableNodeToDeformableNode> const& data,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 6>* outJac,
    bool& outActive) {
  auto const& transformA = reg.get<CRootTransform const>(info.actors[0]).GetWorldFromLocal();
  auto const& transformB = reg.get<CRootTransform const>(info.actors[1]).GetWorldFromLocal();
  Real3 dispA =
      GetDeformableDisplacement<kTimeStep>(reg, info.actors[0], MakeConstSpan(info.actorDofs[0]));
  Real3 dispB =
      GetDeformableDisplacement<kTimeStep>(reg, info.actors[1], MakeConstSpan(info.actorDofs[1]));
  EvalDeformableNodeToDeformableNodeConstraint(
      transformA, transformB, data.restA, dispA, data.restB, dispB, outC, outJac);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    DeformableAndRigidConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::DeformableNodeToRigid> const& data,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 9>* outJac,
    bool& outActive) {
  auto const& stateRigid = reg.get<CRigidState<kTimeStep> const>(info.actors[0]).value;
  TransformRT const transformDeformable = Rebase(
      reg.get<CRootTransform const>(info.actors[1]).GetWorldFromLocal(),
      /*from=*/{},
      reg.get<CRootTransform const>(info.actors[0]).GetStateOrigin());
  Real3 dispDeformable =
      GetDeformableDisplacement<kTimeStep>(reg, info.actors[1], MakeConstSpan(info.actorDofs[1]));
  EvalDeformableNodeToRigidConstraint(
      stateRigid,
      transformDeformable,
      data.restDeformable,
      dispDeformable,
      data.posLocalRigid,
      outC,
      outJac);
  outActive = true;
}

// The node of a deformable node position constraint
static int GetConstrainedNode(CConstraintInfo const& info) {
  return info.actorDofs[0][0] / 3;
}

// The link actor of bone `bone` of a nested soft actor
static entt::entity GetBoneLink(DeformableConstraintReg reg, entt::entity soft, int bone) {
  entt::entity const articulated = reg.get<CSkinnedComposition const>(soft).articulated;
  return reg.get<CGroupMembers const>(articulated).actors[bone];
}

// The transforms of the links that skin a nested soft actor, its skinning bones
template <TimeStep kTimeStep>
static Span<TransformRT const> GetBoneTransforms(DeformableConstraintReg reg, entt::entity soft) {
  return reg.get<CArticulatedLinkTransforms<kTimeStep> const>(
      reg.get<CSkinnedComposition const>(soft).articulated);
}

// A node of a nested soft actor, posed by skinning (see DSkinningTransform): y = sum_k w_k T_k P_k
// x, with x = rest + displacement. The world transform of its reference bone, its heaviest, and
// the node's rest and displacement terms in that bone's frame. They are kept apart so that the
// node keeps its precision far from the origin.
namespace {
struct SkinnedNodePos {
  TransformRT worldFromRef;
  Real3 restInRef;
  Real3 dispInRef;
};
} // namespace

template <TimeStep kTimeStep>
static SkinnedNodePos EvalSkinnedNodePos(
    DeformableConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::DeformableNodePosition> const& data) {
  entt::entity const soft = info.actors[0];
  DSkinningTransform const& skinning =
      reg.get<CArticulatedSkinningData const>(soft).skinningTransform;
  Span<TransformRT const> const boneTransforms = GetBoneTransforms<kTimeStep>(reg, soft);
  auto const bones = skinning.perVertexBones[GetConstrainedNode(info)];
  MOCHI_ASSERT_VERBOSE(!bones.empty(), "Expected a skinned node.");
  int const refBone =
      std::ranges::max_element(bones, {}, [](auto const& bone) { return bone.second; })->first;
  Real3 const disp =
      GetDeformableDisplacement<kTimeStep>(reg, soft, MakeConstSpan(info.actorDofs[0]));

  SkinnedNodePos pos{.worldFromRef = boneTransforms[refBone], .restInRef = {}, .dispInRef = {}};
  for (auto const& [bone, weight] : bones) {
    TransformRT const& worldFromBone = boneTransforms[bone];
    // Not Invert(worldFromRef) * worldFromBone, which rotates each world translation before they
    // cancel. TransformPointInverse subtracts them first.
    TransformRT const refFromRest =
        TransformRT{
            pos.worldFromRef.GetRotation().GetConjugate() * worldFromBone.GetRotation(),
            pos.worldFromRef.TransformPointInverse(worldFromBone.GetTranslation())} *
        skinning.GetBonePreTransform(bone);
    pos.restInRef += weight * refFromRest.TransformPoint(data.rest);
    pos.dispInRef += weight * refFromRest.TransformDirection(disp);
  }
  return pos;
}

// The Jacobian of a node of a nested soft actor wrt its displacement, sum_k w_k R(T_k) R(P_k).
// With several bones, it is not a rotation.
template <TimeStep kTimeStep>
static VMatrix3x3r EvalSkinnedNodeJac(DeformableConstraintReg reg, CConstraintInfo const& info) {
  entt::entity const soft = info.actors[0];
  return reg.get<CArticulatedSkinningData const>(soft).skinningTransform.VertexDTransform(
      GetBoneTransforms<kTimeStep>(reg, soft), GetConstrainedNode(info));
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    DeformableConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::DeformableNodePosition> const& data,
    Real3 const& target,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 3>* outJac,
    RowMatrix<real, 3, 3>* outJacTarget,
    bool& outActive) {
  entt::entity const soft = info.actors[0];
  outActive = true;
  if (!reg.all_of<CSkinnedComposition>(soft)) {
    auto const& transform = reg.get<CRootTransform const>(soft).GetWorldFromLocal();
    Real3 const disp =
        GetDeformableDisplacement<kTimeStep>(reg, soft, MakeConstSpan(info.actorDofs[0]));
    EvalDeformableNodeFixedConstraint(
        transform, data.rest, disp, target, outC, outJac, outJacTarget);
    return;
  }

  // A node of a nested soft actor moves with the links that skin it.
  if (outC || outJacTarget) {
    SkinnedNodePos const pos = EvalSkinnedNodePos<kTimeStep>(reg, info, data);
    EvalDeformableNodeFixedConstraint(
        pos.worldFromRef, pos.restInRef, pos.dispInRef, target, outC, nullptr, outJacTarget);
  }
  if (outJac) {
    *outJac = AsMatrixView(EvalSkinnedNodeJac<kTimeStep>(reg, info));
  }
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    RigidConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::JointRotationRange> const& data,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 6>* outJac,
    bool& outActive) {
  auto const& rotA = reg.get<CRigidState<kTimeStep> const>(info.actors[0]).value.GetRotation();
  auto const& rotB = reg.get<CRigidState<kTimeStep> const>(info.actors[1]).value.GetRotation();
  EvalJointRotationRangeConstraint(
      rotA, rotB, data.q0, data.qr, data.minRotVec, data.maxRotVec, outC, outJac, outActive);
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    RigidConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::JointRotationTracking> const& data,
    Quaternion const& target,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 6>* outJac,
    RowMatrix<real, 3, 3>* outJacTarget,
    bool& outActive) {
  auto const& rotA = reg.get<CRigidState<kTimeStep> const>(info.actors[0]).value.GetRotation();
  auto const& rotB = reg.get<CRigidState<kTimeStep> const>(info.actors[1]).value.GetRotation();
  EvalJointRotationTargetConstraint(rotA, rotB, data.q0, target, outC, outJac, outJacTarget);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    RodAndRigidConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::RodElementRotationToRigid> const& data,
    Quaternion const& target,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 11>* outJac,
    RowMatrix<real, 3, 3>* outJacTarget,
    bool& outActive) {
  auto const& rotRigid = reg.get<CRigidState<kTimeStep> const>(info.actors[0]).value.GetRotation();
  auto const rod = GetRodElementRotationInputs<kTimeStep>(reg, info.actors[1], data.elementIndex);
  EvalRodElementRotationToRigidConstraint(
      rotRigid,
      rod.worldFromLocal,
      rod.X0,
      rod.X1,
      rod.frameAxis,
      MakeConstSpan(rod.dofs),
      data.q0,
      target,
      outC,
      outJac,
      outJacTarget);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    RodConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::RodElementRotation> const& data,
    Quaternion const& target,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 8>* outJac,
    RowMatrix<real, 3, 3>* outJacTarget,
    bool& outActive) {
  auto const rod = GetRodElementRotationInputs<kTimeStep>(reg, info.actors[0], data.elementIndex);
  EvalRodElementRotationConstraint(
      rod.worldFromLocal,
      rod.X0,
      rod.X1,
      rod.frameAxis,
      MakeConstSpan(rod.dofs),
      data.q0,
      target,
      outC,
      outJac,
      outJacTarget);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    PivotConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::RigidPivotPosition> const& data,
    Real3 const& target,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 6>* outJac,
    RowMatrix<real, 3, 3>* outJacTarget,
    bool& outActive) {
  auto const& state = reg.get<CRigidState<kTimeStep> const>(info.actors[0]).value;
  auto [inertia, pivot] = reg.try_get<CRigidBodyInertia const, CMeshPivot const>(info.actors[0]);
  Real3 pivotPos = pivot ? pivot->position : Real3{};
  Real3 const targetPos =
      Rebase(target, /*from=*/{}, reg.get<CRootTransform const>(info.actors[0]).GetStateOrigin());
  if (inertia) {
    EvalRigidPositionFixedConstraint(
        state,
        data.posLocal - ToReal3(inertia->GetCenterOfMassLocal()),
        targetPos,
        outC,
        outJac,
        outJacTarget);
  } else {
    EvalRigidPositionFixedConstraint(
        state, data.posLocal - pivotPos, targetPos, outC, outJac, outJacTarget);
  }
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    PivotConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::RigidPivotToRigidTarget> const& data,
    TransformRT const& target,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 6>* outJac,
    RowMatrix<real, 3, 6>* outJacTarget,
    bool& outActive) {
  auto const& state = reg.get<CRigidState<kTimeStep> const>(info.actors[0]).value;
  auto const com = ToReal3(reg.get<CRigidBodyInertia const>(info.actors[0]).GetCenterOfMassLocal());
  TransformRT const targetPose =
      Rebase(target, /*from=*/{}, reg.get<CRootTransform const>(info.actors[0]).GetStateOrigin());
  EvalRigidPositionToRigidTargetConstraint(
      state, targetPose, data.posLocal - com, outC, outJac, outJacTarget);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    RigidConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::RigidPivotRotation> const& data,
    Quaternion const& target,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 3>* outJac,
    RowMatrix<real, 3, 3>* outJacTarget,
    bool& outActive) {
  auto const& rot = reg.get<CRigidState<kTimeStep> const>(info.actors[0]).value.GetRotation();
  EvalRotationFixedConstraint(rot, data.rotLocal, target, outC, outJac, outJacTarget);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    ArticulatedConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::ArticulatedSingleDofTarget> const& data,
    real target,
    ColumnVector<real, 1>* outC,
    RowMatrix<real, 1, 1>* outJac,
    RowMatrix<real, 1, 1>* outJacTarget,
    bool& outActive) {
#if MOCHI_ASSERT_VERBOSE_ENABLED
  auto const* joints = reg.get<CArticulatedBodyShape const>(info.actors[0]).shape->GetJointsData();
  MOCHI_ASSERT_VERBOSE(
      data.dofIdx >= 0 && data.dofIdx < joints->dofInfo[data.jointIdx].GetSize(),
      "DoF index out of bounds.");
#endif
  auto const& reducedPose = reg.get<CArticulatedReducedPose<kTimeStep> const>(info.actors[0]).value;
  auto const& poseInfo = reg.get<CArticulatedJointPoseInfo const>(info.actors[0])[data.jointIdx];
  auto dofValue = reducedPose(poseInfo.offset + data.dofIdx);
  real* outValPtr = outC ? outC->data() : nullptr;
  real* outJacPtr = outJac ? outJac->data() : nullptr;
  real* outJacTargetPtr = outJacTarget ? outJacTarget->data() : nullptr;
  EvalSingleDofTargetConstraint(dofValue, target, outValPtr, outJacPtr, outJacTargetPtr);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    ArticulatedConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::Articulated3dRotationTarget> const& data,
    Quaternion const& target,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 3>* outJac,
    RowMatrix<real, 3, 3>* outJacTarget,
    bool& outActive) {
  auto const& reducedPose = reg.get<CArticulatedReducedPose<kTimeStep> const>(info.actors[0]).value;
  auto const* joints = reg.get<CArticulatedBodyShape const>(info.actors[0]).shape->GetJointsData();
  auto const& poseInfo = reg.get<CArticulatedJointPoseInfo const>(info.actors[0])[data.jointIdx];
  Quaternion rot = mochi::articulated::ComputeJointTransform(
                       reducedPose,
                       joints->jointTypes[data.jointIdx],
                       joints->jointAxes[data.jointIdx],
                       poseInfo)
                       .GetRotation();
  EvalRotationFixedConstraint(rot, Quaternion::Identity(), target, outC, outJac, outJacTarget);
  outActive = true;
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    ArticulatedConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::ArticulatedSingleDofRange> const& data,
    ColumnVector<real, 1>* outC,
    RowMatrix<real, 1, 1>* outJac,
    bool& outActive) {
#if MOCHI_ASSERT_VERBOSE_ENABLED
  auto const* joints = reg.get<CArticulatedBodyShape const>(info.actors[0]).shape->GetJointsData();
  MOCHI_ASSERT_VERBOSE(
      data.dofIdx >= 0 && data.dofIdx < joints->dofInfo[data.jointIdx].GetSize(),
      "DoF index out of bounds.");
#endif
  auto const& reducedPose = reg.get<CArticulatedReducedPose<kTimeStep> const>(info.actors[0]).value;
  auto const& poseInfo = reg.get<CArticulatedJointPoseInfo const>(info.actors[0])[data.jointIdx];
  auto dofValue = reducedPose(poseInfo.offset + data.dofIdx);
  real* outValPtr = outC ? outC->data() : nullptr;
  real* outJacPtr = outJac ? outJac->data() : nullptr;
  EvalSingleDofRangeConstraint(
      dofValue, data.minValue, data.maxValue, outValPtr, outJacPtr, outActive);
}

template <TimeStep kTimeStep>
static void EvalConstraintImpl(
    ArticulatedConstraintReg reg,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::Articulated3dRotationRange> const& data,
    ColumnVector<real, 3>* outC,
    RowMatrix<real, 3, 3>* outJac,
    bool& outActive) {
  auto const& reducedPose = reg.get<CArticulatedReducedPose<kTimeStep> const>(info.actors[0]).value;
  auto const* joints = reg.get<CArticulatedBodyShape const>(info.actors[0]).shape->GetJointsData();
  auto const& poseInfo = reg.get<CArticulatedJointPoseInfo const>(info.actors[0])[data.jointIdx];
  Quaternion rot = mochi::articulated::ComputeJointTransform(
                       reducedPose,
                       joints->jointTypes[data.jointIdx],
                       joints->jointAxes[data.jointIdx],
                       poseInfo)
                       .GetRotation();
  EvalRotationRangeConstraint(
      rot.ToRotationVector(), data.minValues, data.maxValues, outC, outJac, outActive);
}

template <ConstraintType kType, TimeStep kTimeStep>
static void EvalConstraintT(
    entt::registry& reg,
    entt::entity e,
    Span<real> outC,
    Span<real> outJac,
    Span<real> outJacTarget,
    bool& outActive) {
  // Create containers with compile-time sizes
  static int constexpr kCSize = GetConstraintSize(kType);
  static int constexpr kDofsSize = GetNumConstrainedDofs(kType);
  static int constexpr kTargetSize = GetNumConstrainedTargets(kType);
  MOCHI_ASSERT_VERBOSE(
      !outC || isize(outC) == kCSize, "EvalConstraint output does not match constraint size");
  MOCHI_ASSERT_VERBOSE(
      !outJac || isize(outJac) == kCSize * kDofsSize,
      "EvalConstraint output does not match constraint Jacobian size");
  MOCHI_ASSERT_VERBOSE(
      !outJacTarget || isize(outJacTarget) == kCSize * kTargetSize,
      "EvalConstraint output does not match constraint target Jacobian size");
  ColumnVector<real, kCSize> c;
  RowMatrix<real, kCSize, kDofsSize> jac;
  auto* cPtr = outC ? &c : nullptr;
  auto* jacPtr = outJac ? &jac : nullptr;

  // Fetch constraint data and call evaluation
  auto const& info = ecs::Get<CConstraintInfo const>(reg, e);
  auto const& data = ecs::Get<CConstraintData<kType> const>(reg, e);
  if constexpr (std::is_same_v<typename ConstraintTraits<kType>::TargetType, NoTarget>) {
    EvalConstraintImpl<kTimeStep>(reg, info, data, cPtr, jacPtr, outActive);
  } else {
    using CTarget = CConstraintTarget<typename ConstraintTraits<kType>::TargetType, kTimeStep>;
    auto const& target = ecs::Get<CTarget const>(reg, e).value;
    RowMatrix<real, kCSize, kTargetSize> jacTarget;
    auto* jacTargetPtr = outJacTarget ? &jacTarget : nullptr;
    EvalConstraintImpl<kTimeStep>(reg, info, data, target, cPtr, jacPtr, jacTargetPtr, outActive);

    // Copy target Jacobian to the output container
    if (outJacTarget) {
      RowMatrixView<real, kCSize, kTargetSize>(outJacTarget.data()) = jacTarget;
    }
  }

  // Copy results to the output containers
  if (outC) {
    AsView(outC) = c;
  }
  if (outJac) {
    RowMatrixView<real, kCSize, kDofsSize>(outJac.data()) = jac;
  }
}

template <TimeStep kTimeStep>
void mochi::EvalConstraint(
    entt::registry& reg,
    entt::entity e,
    Span<real> outC,
    Span<real> outJac,
    Span<real> outJacTarget,
    bool& outActive) {
  static_assert(kTimeStep == TimeStep::Current || kTimeStep == TimeStep::StageStart);

  auto const& type = ecs::Get<CConstraintInfo const>(reg, e).type;

  static_assert(
      static_cast<int>(ConstraintType::Count) == 17,
      "Please update the switch statement below if ConstraintType enum changes");

#define MOCHI_TRY_CALL_EVAL_CONSTRAINT(kType)                                         \
  case kType:                                                                         \
    EvalConstraintT<kType, kTimeStep>(reg, e, outC, outJac, outJacTarget, outActive); \
    break;

  switch (type) {
    case ConstraintType::None:
      MOCHI_ASSERT(false, "Invalid constraint type");
      break;
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::ArticulatedSingleDofRange);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::Articulated3dRotationRange);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::ArticulatedSingleDofTarget);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::Articulated3dRotationTarget);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::JointRotationRange);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::JointRotationTracking);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::RodElementRotationToRigid);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::RodElementRotation);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::RigidPivotPosition);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::RigidPivotToRigidTarget);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::RigidPivotRotation);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::RigidPrismaticJoint);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::RigidSphericalJoint);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::DeformableNodePosition);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::DeformableNodeToRigid);
      MOCHI_TRY_CALL_EVAL_CONSTRAINT(ConstraintType::DeformableNodeToDeformableNode);
    default:
      MOCHI_ASSERT(false, "Unhandled constraint type");
      break;
  }

#undef MOCHI_TRY_CALL_EVAL_CONSTRAINT
}

template void mochi::EvalConstraint<TimeStep::Current>(
    entt::registry&,
    entt::entity,
    Span<real>,
    Span<real>,
    Span<real>,
    bool&);
template void mochi::EvalConstraint<TimeStep::StageStart>(
    entt::registry&,
    entt::entity,
    Span<real>,
    Span<real>,
    Span<real>,
    bool&);

template <GradTarget kGradTarget, int kCSize, int kDofsSize>
static void ComputeLocalObjResDRes(
    CConstraintInfo const& info,
    real dtStage,
    bool useFittedSaturationHessian,
    ColumnVectorView<real const, kCSize> c,
    ColumnVectorView<real const, kCSize> cOld,
    RowMatrixView<real const, kCSize, kDofsSize> jac, // jac or jacOld, depending on kGradTarget
    double* outObj,
    ColumnVector<real, kDofsSize>* outRes,
    Matrix<real, kDofsSize, kDofsSize>* outDRes) {
  MOCHI_PROFILE_SCOPE();

  static_assert(
      kGradTarget == GradTarget::Current || kGradTarget == GradTarget::Previous ||
          IsInputGradTarget(kGradTarget),
      "Unexpected grad target");

  real const stiffness = info.stiffness;
  real const dampingFactor = info.damping / dtStage;
  real const saturation = info.saturation;

  // Compute constraint objective, residual and dresidual and store in result structures.
  // With GradTarget::Previous or GradTarget::PreviousInput saturation is irrelevant, because we
  // only support residual computation and the residual is due only to the damping term.
  if (saturation < 0_r || kGradTarget == GradTarget::Previous ||
      kGradTarget == GradTarget::PreviousInput) {
    // Add objective and residual
    if (outObj || outRes) {
      ColumnVector<real, kCSize> dC = c - cOld;
      if (outObj) {
        *outObj = 0.5 * (stiffness * c.NormSqr() + dampingFactor * dC.NormSqr());
      }
      if (outRes) {
        if constexpr (
            kGradTarget == GradTarget::Previous || kGradTarget == GradTarget::PreviousInput) {
          *outRes = jac.Transpose() * ColumnVector<real, kCSize>((-dampingFactor) * dC);
        } else {
          *outRes =
              jac.Transpose() * ColumnVector<real, kCSize>(stiffness * c + dampingFactor * dC);
        }
      }
    }

    // Add dresidual. We ignore the term that depends on the second derivative of the constraint
    if (outDRes) {
      *outDRes =
          Matrix<real, kDofsSize, kCSize>((stiffness + dampingFactor) * jac.Transpose()) * jac;
    }
  } else {
    real const valNorm = c.Norm();
    real const maxForce = stiffness * saturation;

    // Compute smooth force clamping f(valNorm) -> [0,1]
    real smoother = 0_r;
    real dSmoother = 0_r;
    real ddSmoother = 0_r;
    real dSmoother_valNorm = 0_r;
    IPCstepC1(valNorm, saturation, smoother, dSmoother, ddSmoother, dSmoother_valNorm);

    // Add objective and residual
    if (outObj || outRes) {
      ColumnVector<real, kCSize> dC = c - cOld;
      if (outObj) {
        *outObj = maxForce * smoother + 0.5 * dampingFactor * dC.NormSqr();
      }
      if (outRes) {
        *outRes = jac.Transpose() *
            ColumnVector<real, kCSize>((maxForce * dSmoother_valNorm) * c + dampingFactor * dC);
      }
    }

    // Add dresidual
    if (outDRes) {
      if (useFittedSaturationHessian) {
        // The exact Hessian in the direction of cUnit is problematic, as it gives a bad global
        // quadratic approximation of the merit. Instead, use the same Hessian as in other
        // directions, which amounts to fitting a global quadratic approximation based on the local
        // gradient. This approach is the same as the one used for static IPC friction in
        // contact_utils.h

        // NOTE: we ignore the term that depends on the second derivative of the constraint
        Matrix<real, kDofsSize, kCSize> tmp =
            (dSmoother_valNorm * maxForce + dampingFactor) * jac.Transpose();
        *outDRes = tmp * jac;
      } else {
        // Used only for consistency tests
        Matrix<real, kCSize, kCSize> eye;
        eye.SetIdentity();
        Matrix<real, kCSize, kCSize> d2c;
        if (valNorm < 1e-9_r) {
          d2c = dSmoother_valNorm * eye;
        } else {
          ColumnVector<real, kCSize> cUnit = (1_r / valNorm) * c;
          Matrix<real, kCSize, kCSize> cUnitCUnitT = cUnit * cUnit.Transpose();
          d2c = dSmoother_valNorm * eye + (ddSmoother - dSmoother_valNorm) * cUnitCUnitT;
        }

        // NOTE: we ignore the term that depends on the second derivative of the constraint
        Matrix<real, kCSize, kCSize> tmp = maxForce * d2c + dampingFactor * eye;
        *outDRes = Matrix<real, kDofsSize, kCSize>(jac.Transpose() * tmp) * jac;
      }
    }
  }
}

// Global assembly of the residual and dresidual of a constraint without link actors
template <int kDofsSize>
static void AssembleDirectResDRes(
    ConstraintGlobalSparsityCache const& sparsity,
    ColumnVector<real, kDofsSize> const* res,
    Matrix<real, kDofsSize, kDofsSize> const* dres,
    CCompoundConstraintSnle& outConstraintSnle) {
  MOCHI_PROFILE_SCOPE();

  if (res) {
    auto const& globalResIndices = sparsity.resIndices;
    MOCHI_ASSERT_VERBOSE(isize(globalResIndices) == kDofsSize);
    auto& outRes = outConstraintSnle.residuals[0].second;
    ArrayPlusEqualsIndexedDst(outRes.data(), res->data(), globalResIndices.data(), kDofsSize);
  }

  if (dres) {
    auto const& globalDResIndices = sparsity.dresIndices;
    MOCHI_ASSERT_VERBOSE(isize(globalDResIndices) == kDofsSize * kDofsSize);
    auto& outDRes = std::get<SparseMatrix<real>>(outConstraintSnle.dresiduals[0].matrix);
    ArrayPlusEqualsIndexedDst(
        outDRes.Values().data(), dres->data(), globalDResIndices.data(), kDofsSize * kDofsSize);
  }
}

// Global assembly of the residual and dresidual of a constraint with mixed links (see
// CConstraintInfo::hasMixedLinks)
template <int kDofsSize>
static void AssembleMixedLinksResDRes(
    ConstraintGlobalSparsityCache const& sparsity,
    CConstraintInfo const& info,
    LinkActorAssemblyReg const& reg,
    ColumnVector<real, kDofsSize> const* res,
    Matrix<real, kDofsSize, kDofsSize> const* dres,
    CCompoundConstraintSnle& outConstraintSnle,
    Span<ArticulatedLinkResidual* const> outLinkResiduals) {
  MOCHI_PROFILE_SCOPE();

  // Some actors are links of an articulation. Constraints with mixed links are only assembled for
  // the state grad targets.
  if (res) {
    // The residual on the DoFs of a link is already in link space. Add it to the link-space
    // residual of its articulation. Add the residual on the DoFs of other actors directly.
    MOCHI_ASSERT_VERBOSE(isize(outLinkResiduals) >= isize(info.actors));
    auto& outRes = outConstraintSnle.residuals[0].second;
    int constraintDofOffset = 0;
    for (int o = 0; o < isize(info.actors); ++o) {
      entt::entity const actor = info.actors[o];
      auto const& actorDofs = info.actorDofs[o];
      int const numActorDofs = isize(actorDofs);
      int const actorDofsOffset = reg.get<CDofOffset const>(actor).dofsOffset;
      if (reg.all_of<CArticulatedEntity>(actor)) {
        // Articulations without reduced DoFs have no link-space residual.
        if (auto* outLinkResidual = outLinkResiduals[o]) {
          for (int d = 0; d < numActorDofs; d += 3) {
            outLinkResidual->AddTriple(
                actorDofsOffset + actorDofs[d], res->template Slice<3>(constraintDofOffset + d, 3));
          }
        }
      } else {
        for (int d = 0; d < numActorDofs; ++d) {
          outRes[actorDofsOffset + actorDofs[d]] += (*res)[constraintDofOffset + d];
        }
      }
      constraintDofOffset += numActorDofs;
    }
  }

  if (dres) {
    // The constraint Jacobian used for the (approximate) dresidual is
    //
    // d(constraint value) / d(compound DoFs)
    //  = d(constraint value) / d(constraint DoFs) * d(constraint DoFs) / d(compound DoFs)
    //
    // where "constraint DoFs" includes position and/or rotation DoFs of the links, and "compound
    // DoFs" instead uses reduced-pose DoFs of the parent articulation. In this function, we use the
    // notation
    //
    //  J := d(constraint DoFs) / d(compound DoFs)
    //
    // for brevity. In the special case of a constraint on all rigid-body DoFs of a link actor, this
    // would be the link's block of the articulated Jacobian.

    auto const& allCompoundDofs = sparsity.resIndices;
    int const compoundDofsSize = isize(allCompoundDofs);

    // Build the Jacobian matrix on the fly using current link Jacobian values
    // J has shape (kDofsSize x compoundDofsSize) and maps from compound DoFs to constraint DoFs
    RowMatrix<real> J = RowMatrix<real>::Zero(kDofsSize, compoundDofsSize);

    int constraintDofOffset = 0;
    int compoundDofOffset = 0;
    for (int o = 0; o < isize(info.actors); ++o) {
      entt::entity actor = info.actors[o];
      auto const& actorDofs = info.actorDofs[o];
      int numActorDofs = isize(actorDofs);
      if (auto const* articulatedEntity = reg.try_get<CArticulatedEntity const>(actor)) {
        // This actor is a link. Map through the link Jacobian.
        auto const linkJacobian = reg.get<CArticulatedJacobian const>(articulatedEntity->entity)
                                      .value.Link(articulatedEntity->linkIndex);
        int const numLinkReducedDofs = isize(linkJacobian.dofs);

        // For each actor DoF used by the constraint, find the corresponding row
        // in the link Jacobian and add its contributions
        for (int localIdx = 0; localIdx < numActorDofs; ++localIdx) {
          int const actorDof = actorDofs[localIdx];
          J.Row(constraintDofOffset + localIdx).MiddleCols(compoundDofOffset, numLinkReducedDofs) =
              linkJacobian.block.Row(actorDof);
        }
        compoundDofOffset += numLinkReducedDofs;
      } else {
        // Regular actor, identity mapping for these DoFs
        for (int localIdx = 0; localIdx < numActorDofs; ++localIdx) {
          int const compoundDofIdx = compoundDofOffset + localIdx;
          J(constraintDofOffset + localIdx, compoundDofIdx) = 1_r;
        }
        compoundDofOffset += numActorDofs;
      }
      constraintDofOffset += numActorDofs;
    }

    // Compute transformed dresidual: dres_compound = J^T * dres_constraint * J
    Matrix<real> const dresTransformed = Transpose(J) * (*dres) * J;

    // Add to global dresidual
    auto const& globalDResIndices = sparsity.dresIndices;
    MOCHI_ASSERT_VERBOSE(isize(globalDResIndices) == compoundDofsSize * compoundDofsSize);
    auto& outDRes = std::get<SparseMatrix<real>>(outConstraintSnle.dresiduals[0].matrix);
    ArrayPlusEqualsIndexedDst(
        outDRes.Values().data(),
        dresTransformed.data(),
        globalDResIndices.data(),
        compoundDofsSize * compoundDofsSize);
  }
}

// Global assembly of the residual and dresidual of a constraint on a node of a nested soft actor,
// at the time step of the state. The node moves with its DoFs and with the reduced DoFs of the
// articulation that move the bones skinning it. res and dres are wrt the constraint value (local
// terms with an identity Jacobian). With the Jacobians of the node wrt its DoFs, J_node, and wrt
// the link-space DoFs of bone k, J_k, the Jacobian wrt the global DoFs is
// J = [J_node, sum_k J_k J_link_k]. Bone k adds J_k^T res to the link-space residual of the
// articulation. J_node is not inverted, so a singular J_node, a weighted sum of bone rotations,
// is not a special case.
template <TimeStep kTimeStep>
static void AssembleNestedSoftNodeResDRes(
    DeformableConstraintReg reg,
    LinkActorAssemblyReg const& linkReg,
    ConstraintGlobalSparsityCache const& sparsity,
    CConstraintInfo const& info,
    CConstraintData<ConstraintType::DeformableNodePosition> const& data,
    RowMatrixView<real const, 3, 3> jacNode,
    ColumnVector<real, 3> const* res,
    Matrix<real, 3, 3> const* dres,
    CCompoundConstraintSnle& outConstraintSnle,
    ArticulatedLinkResidual* outLinkResidual) {
  entt::entity const soft = info.actors[0];
  DSkinningTransform const& skinning =
      reg.get<CArticulatedSkinningData const>(soft).skinningTransform;
  Span<TransformRT const> const boneTransforms = GetBoneTransforms<kTimeStep>(reg, soft);
  int const node = GetConstrainedNode(info);
  Real3 const unposed =
      data.rest + GetDeformableDisplacement<kTimeStep>(reg, soft, MakeConstSpan(info.actorDofs[0]));

  // The global sparsity holds the node DoFs, then the articulated DoFs that move its bones.
  entt::entity const articulated = reg.get<CSkinnedComposition const>(soft).articulated;
  int const articulatedOffset = linkReg.get<CDofOffset const>(articulated).dofsOffset;
  int const compoundDofsSize = isize(sparsity.resIndices);
  Span<int const> const articulatedDofs = MakeConstSpan(sparsity.resIndices).subspan(3);
  if (res) {
    ColumnVector<real, 3> const nodeRes = jacNode.Transpose() * (*res);
    auto& outRes = outConstraintSnle.residuals[0].second;
    ArrayPlusEqualsIndexedDst(outRes.data(), nodeRes.data(), sparsity.resIndices.data(), 3);
    MOCHI_ASSERT_VERBOSE(outLinkResidual, "Missing link-space residual.");
  }
  auto J = RowMatrix<real, 3, krylov::kDynamic>::Zero(3, dres ? compoundDofsSize : 0);
  if (dres) {
    J.LeftCols<3>(3) = jacNode;
  }
  for (auto const& [bone, weight] : skinning.perVertexBones[node]) {
    RowMatrix<real, 3, RigidSize::kDAll> const jacBone =
        skinning.VertexDTransformDBone(boneTransforms, unposed, bone, weight);
    if (res) {
      ColumnVector<real, RigidSize::kDAll> const linkRes = jacBone.Transpose() * (*res);
      outLinkResidual->AddLinkResidual(
          linkReg.get<CDofOffset const>(GetBoneLink(reg, soft, bone)).dofsOffset,
          AsConstView(linkRes));
    }
    if (dres) {
      auto const linkJacobian =
          linkReg.get<CArticulatedJacobian const>(articulated).value.Link(bone);
      for (int c = 0; c < isize(linkJacobian.dofs); ++c) {
        int const column = 3 +
            static_cast<int>(std::ranges::lower_bound(
                                 articulatedDofs, articulatedOffset + linkJacobian.dofs[c]) -
                             articulatedDofs.begin());
        J.Col(column) += jacBone * linkJacobian.block.Col(c);
      }
    }
  }
  if (dres) {
    Matrix<real> const dresTransformed = Transpose(J) * (*dres) * J;

    auto const& globalDResIndices = sparsity.dresIndices;
    MOCHI_ASSERT_VERBOSE(isize(globalDResIndices) == compoundDofsSize * compoundDofsSize);
    auto& outDRes = std::get<SparseMatrix<real>>(outConstraintSnle.dresiduals[0].matrix);
    ArrayPlusEqualsIndexedDst(
        outDRes.Values().data(),
        dresTransformed.data(),
        globalDResIndices.data(),
        compoundDofsSize * compoundDofsSize);
  }
}

// The global sparsity of the constraint residual wrt the DoFs, or wrt the target for input grad
// targets.
template <GradTarget kGradTarget>
using ConstraintSparsityCacheFor = std::conditional_t<
    IsInputGradTarget(kGradTarget),
    CConstraintGlobalInputSparsityCache,
    CConstraintGlobalSparsityCache>;

// The constraint target at the given time step, which targeted constraints have from creation
// (EmplaceConstraintTargets). Target-less constraints look nothing up.
template <ConstraintType kType, TimeStep kTimeStep>
using ConstraintTargetParam = std::conditional_t<
    std::is_same_v<typename ConstraintTraits<kType>::TargetType, NoTarget>,
    ecs::NoComponent,
    CConstraintTarget<typename ConstraintTraits<kType>::TargetType, kTimeStep> const&>;

// Assembles the constraint terms wrt the DoFs, or wrt the constraint target for input grad targets.
template <ConstraintType kType, GradTarget kGradTarget>
static void AssembleConstraintT(
    AssemblyParams const& params,
    CCompoundConstraintSnle& outConstraintSnle,
    Span<ArticulatedLinkResidual* const> outLinkResiduals,
    LinkActorAssemblyReg linkActorReg,
    typename ConstraintTraits<kType>::RegistryType reg,
    CConstraintInfo const& info,
    CConstraintData<kType> const& data,
    ConstraintTargetParam<kType, TimeStep::Current> target,
    ConstraintTargetParam<kType, TimeStep::StageStart> targetOld,
    ConstraintSparsityCacheFor<kGradTarget> const& sparsity,
    CQueryConstraintForce* outQuery) {
  MOCHI_PROFILE_SCOPE();

  static bool constexpr kIsInput = IsInputGradTarget(kGradTarget);
  static_assert(
      kGradTarget == GradTarget::Current || kGradTarget == GradTarget::Previous || kIsInput,
      "Unexpected grad target");
  static_assert(
      !kIsInput || !std::is_same_v<typename ConstraintTraits<kType>::TargetType, NoTarget>,
      "Input grad targets need a constraint with target");
  static bool constexpr kIsCurrent =
      kGradTarget == GradTarget::Current || kGradTarget == GradTarget::CurrentInput;
  static int constexpr kCSize = GetConstraintSize(kType);
  static int constexpr kResSize =
      kIsInput ? GetNumConstrainedTargets(kType) : GetNumConstrainedDofs(kType);

  // Input grad targets assemble only the residual.
  bool const assemObj = !kIsInput && params.assemObj;
  bool const assemRes = kIsInput || params.assemRes;
  bool const assemDRes = !kIsInput && params.assemDRes;

  auto handleQuery = [&](ColumnVectorView<real const, kResSize> force) MOCHI_FORCE_INLINE_LAMBDA {
    if (outQuery && assemRes && kGradTarget == GradTarget::Current) {
      outQuery->force.Resize(kResSize);
      outQuery->force = force;
    }
  };

  if ((info.stiffness == 0_r || !kIsCurrent) && info.damping == 0_r) {
    // Handle force queries and early exit
    handleQuery(ColumnVector<real, kResSize>::Zero());
    return;
  }

  // Create containers for constraint evaluation
  bool const evalC = assemObj || assemRes || info.saturation > 0;
  bool const evalCOld = evalC && info.damping > 0_r;
  bool const evalJac = kIsCurrent && (assemRes || assemDRes);
  bool const evalJacOld = !kIsCurrent && assemRes;
  ColumnVector<real, kCSize> c MOCHI_NO_INIT;
  ColumnVector<real, kCSize> cOld = {};
  RowMatrix<real, kCSize, kResSize> jac MOCHI_NO_INIT;
  auto* cPtr = evalC ? &c : nullptr;
  auto* cOldPtr = evalCOld ? &cOld : nullptr;
  auto* jacPtr = evalJac ? &jac : nullptr;
  auto* jacOldPtr = evalJacOld ? &jac : nullptr;

  // On a node of a nested soft actor, jac is the Jacobian of the node wrt its displacement, J_node,
  // and AssembleNestedSoftNodeResDRes assembles the local terms wrt the node and link DoFs. Only
  // deformable node position constraints can act on nested soft actors.
  static bool constexpr kCanBeNested = kType == ConstraintType::DeformableNodePosition && !kIsInput;
  bool isNested = false;
  if constexpr (kCanBeNested) {
    isNested = reg.template all_of<CSkinnedComposition>(info.actors[0]);
  }

  auto const& intState = reg.template get<CTimeIntegratorState const>(info.actors[0]);
  MOCHI_ASSERT_VERBOSE(
      !kIsInput || (intState.stageStartFraction == 0_r && intState.stageEndFraction == 1_r),
      "Input grad targets require backward Euler.");

  // Evaluates the constraint value and its Jacobian wrt the DoFs, or wrt the stage target for input
  // grad targets. The stage target equals the input target, because back-propagation requires
  // backward Euler (stage fractions 0 and 1).
  auto const eval = [&]<TimeStep kTimeStep>(
                        ColumnVector<real, kCSize>* outC,
                        RowMatrix<real, kCSize, kResSize>* outJac,
                        bool& outActive) MOCHI_FORCE_INLINE_LAMBDA {
    if constexpr (std::is_same_v<typename ConstraintTraits<kType>::TargetType, NoTarget>) {
      EvalConstraintImpl<kTimeStep>(reg, info, data, outC, outJac, outActive);
    } else {
      auto const stageTarget = GetConstraintStageTarget<kTimeStep>(intState, target, targetOld);
      if constexpr (kIsInput) {
        EvalConstraintImpl<kTimeStep>(reg, info, data, stageTarget, outC, {}, outJac, outActive);
      } else {
        EvalConstraintImpl<kTimeStep>(reg, info, data, stageTarget, outC, outJac, {}, outActive);
      }
    }
  };

  // Evaluate current constraint value and Jacobian
  bool isActive{};
  eval.template operator()<TimeStep::Current>(cPtr, jacPtr, isActive);

  // Possibly evaluate old constraint value and Jacobian
  MOCHI_ASSERT_VERBOSE(
      evalCOld || !evalJacOld, "Should not evaluate old Jacobian if old value is not needed");
  if (evalCOld) {
    bool isActiveOld{};
    eval.template operator()<TimeStep::StageStart>(cOldPtr, jacOldPtr, isActiveOld);
    isActive |= isActiveOld;
  }

  if (!isActive) {
    // Handle force queries and early exit
    handleQuery(ColumnVector<real, kResSize>::Zero());
    return;
  }

  // Compute local terms. On a node of a nested soft actor, they are wrt the constraint value.
  [[maybe_unused]] RowMatrix<real, kCSize, kResSize> identity MOCHI_NO_INIT;
  RowMatrix<real, kCSize, kResSize> const* localJac = &jac;
  if constexpr (kCanBeNested) {
    if (isNested) {
      identity.SetIdentity();
      localJac = &identity;
    }
  }
  double obj = 0.0;
  ColumnVector<real, kResSize> res{}; // Zero-initialized to avoid "-res" UB in handleQuery
  Matrix<real, kResSize, kResSize> dres MOCHI_NO_INIT;
  ComputeLocalObjResDRes<kGradTarget>(
      info,
      intState.dtStage,
      params.fittedSaturationHessian.constraintSaturation,
      AsConstView(c),
      AsConstView(cOld),
      AsConstView(*localJac),
      assemObj ? &obj : nullptr,
      assemRes ? &res : nullptr,
      assemDRes ? &dres : nullptr);

  // Add energy (objective is independent of DoF transformation)
  if (assemObj) {
    outConstraintSnle.objective += obj;
  }

  // Global assembly, with a Jacobian transformation for constraints involving link actors or nested
  // soft actors, whose nodes move with links.
  if (assemRes || assemDRes) {
    ColumnVector<real, kResSize> const* resPtr = assemRes ? &res : nullptr;
    Matrix<real, kResSize, kResSize> const* dresPtr = assemDRes ? &dres : nullptr;
    if (isNested) {
      if constexpr (kCanBeNested) {
        static TimeStep constexpr kStateTimeStep =
            kIsCurrent ? TimeStep::Current : TimeStep::StageStart;
        AssembleNestedSoftNodeResDRes<kStateTimeStep>(
            reg,
            linkActorReg,
            sparsity,
            info,
            data,
            AsConstView(jac),
            resPtr,
            dresPtr,
            outConstraintSnle,
            outLinkResiduals[0]);
        // The force query reports the generalized force on the node DoFs.
        if (outQuery && assemRes) {
          res = ColumnVector<real, kResSize>(jac.Transpose() * res);
        }
      }
    } else if (info.hasMixedLinks) {
      AssembleMixedLinksResDRes(
          sparsity, info, linkActorReg, resPtr, dresPtr, outConstraintSnle, outLinkResiduals);
    } else {
      AssembleDirectResDRes(sparsity, resPtr, dresPtr, outConstraintSnle);
    }
  }

  // Handle force queries
  handleQuery(ColumnVector<real, kResSize>(-res));
}

template <GradTarget kGradTarget>
void mochi::AssembleConstraint(
    entt::registry& reg,
    entt::entity e,
    AssemblyParams const& params,
    CCompoundConstraintSnle& outConstraintSnle) {
  static_assert(
      kGradTarget == GradTarget::Current || kGradTarget == GradTarget::Previous ||
          IsInputGradTarget(kGradTarget),
      "Constraint assembly not needed for this target");
  MOCHI_ASSERT_VERBOSE(kGradTarget == params.gradTarget, "Inconsistent grad target");
  MOCHI_ASSERT_VERBOSE(
      kGradTarget == GradTarget::Current || (!params.assemObj && !params.assemDRes),
      "Unsupported assembly params for this grad target");
  MOCHI_ASSERT_VERBOSE(
      !IsInputGradTarget(kGradTarget) || params.assemRes,
      "Input grad targets assemble the residual.");

  // Early exit if the request is an input gradient and the constraint has no differentiable input
  if (IsInputGradTarget(kGradTarget) && !ecs::Has<TagConstraintWithDifferentiableInput>(reg, e)) {
    return;
  }

  auto const& info = ecs::Get<CConstraintInfo const>(reg, e);

  // Per constrained actor, the link-space residual of its articulation if the actor is a link of an
  // articulation with reduced DoFs and the constraint has mixed links, or null otherwise. For a
  // constraint on a node of a nested soft actor, the first entry is the link-space residual of the
  // articulation. Only this compound's constraint task writes them, so they are passed as external
  // parameters.
  std::array<ArticulatedLinkResidual*, 2> linkResiduals{};
  if constexpr (IsInputGradTarget(kGradTarget)) {
    if (info.hasMixedLinks) {
      MOCHI_ASSERT(
          false,
          "Differentiability not supported for constraints between links of an articulated body "
          "and external actors.");
      return;
    }
  } else if (info.hasMixedLinks) {
    MOCHI_ASSERT_VERBOSE(isize(linkResiduals) >= isize(info.actors));
    for (int o = 0; o < isize(info.actors); ++o) {
      entt::entity const articulated = TryGetParentArticulatedActor(reg, info.actors[o]);
      if (articulated != entt::null) {
        linkResiduals[o] = ecs::TryGet<CArticulatedConstraintLinkResidual>(reg, articulated);
      }
    }
  } else if (ecs::Has<TagNestedSoftActor>(reg, info.actors[0])) {
    MOCHI_ASSERT_VERBOSE(
        info.type == ConstraintType::DeformableNodePosition,
        "Only deformable node position constraints act on nested soft actors.");
    linkResiduals[0] = ecs::TryGet<CArticulatedConstraintLinkResidual>(
        reg, ecs::Get<CSkinnedComposition const>(reg, info.actors[0]).articulated);
  }

  static_assert(
      static_cast<int>(ConstraintType::Count) == 17,
      "Please update the switch statements below if ConstraintType enum changes");

// Macro for the assembly of each constraint type. Input grad targets need a constraint with target.
#define MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(kType)                                         \
  case kType:                                                                               \
    if constexpr (                                                                          \
        IsInputGradTarget(kGradTarget) &&                                                   \
        std::is_same_v<typename ConstraintTraits<kType>::TargetType, NoTarget>) {           \
      MOCHI_ASSERT_VERBOSE(false, "Constraint with differentiable input must have target"); \
    } else {                                                                                \
      ecs::InvokeOnEntity<ecs::policy::AllowMutableExternalParams>(                         \
          AssembleConstraintT<kType, kGradTarget>,                                          \
          reg,                                                                              \
          e,                                                                                \
          std::cref(params),                                                                \
          std::ref(outConstraintSnle),                                                      \
          MakeConstSpan(linkResiduals));                                                    \
    }                                                                                       \
    break;

  switch (info.type) {
    case ConstraintType::None:
      MOCHI_ASSERT(false, "Invalid constraint type");
      break;
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::ArticulatedSingleDofRange);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::Articulated3dRotationRange);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::ArticulatedSingleDofTarget);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::Articulated3dRotationTarget);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::JointRotationRange);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::JointRotationTracking);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::RodElementRotationToRigid);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::RodElementRotation);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::RigidPivotPosition);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::RigidPivotToRigidTarget);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::RigidPivotRotation);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::RigidPrismaticJoint);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::RigidSphericalJoint);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::DeformableNodePosition);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::DeformableNodeToRigid);
      MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT(ConstraintType::DeformableNodeToDeformableNode);
    default:
      MOCHI_ASSERT(false, "Unhandled constraint type");
      break;
  }
#undef MOCHI_TRY_INVOKE_ASSEMBLE_CONSTRAINT
}

template void mochi::AssembleConstraint<GradTarget::Current>(
    entt::registry&,
    entt::entity,
    AssemblyParams const&,
    CCompoundConstraintSnle&);
template void mochi::AssembleConstraint<GradTarget::Previous>(
    entt::registry&,
    entt::entity,
    AssemblyParams const&,
    CCompoundConstraintSnle&);
template void mochi::AssembleConstraint<GradTarget::CurrentInput>(
    entt::registry&,
    entt::entity,
    AssemblyParams const&,
    CCompoundConstraintSnle&);
template void mochi::AssembleConstraint<GradTarget::PreviousInput>(
    entt::registry&,
    entt::entity,
    AssemblyParams const&,
    CCompoundConstraintSnle&);

namespace mochi::constraint {
void InitializeOnce(entt::registry& reg) {
  ecs::RegisterComponent<CConstraintGlobalSparsityCache>(reg);
  ecs::RegisterComponent<CConstraintGlobalInputSparsityCache>(reg);
  ecs::RegisterComponent<CConstraintInfo>(reg);
  ecs::RegisterComponent<CConstraintMemberInfo>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::RigidSphericalJoint>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::RigidPrismaticJoint>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::DeformableNodeToDeformableNode>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::DeformableNodeToRigid>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::DeformableNodePosition>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::JointRotationRange>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::JointRotationTracking>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::RodElementRotationToRigid>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::RodElementRotation>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::RigidPivotPosition>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::RigidPivotToRigidTarget>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::RigidPivotRotation>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::ArticulatedSingleDofTarget>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::Articulated3dRotationTarget>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::ArticulatedSingleDofRange>>(reg);
  ecs::RegisterComponent<CConstraintData<ConstraintType::Articulated3dRotationRange>>(reg);
  ecs::RegisterComponent<CConstraintTarget<real, TimeStep::Current>>(reg);
  ecs::RegisterComponent<CConstraintTarget<real, TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CConstraintTarget<Real3, TimeStep::Current>>(reg);
  ecs::RegisterComponent<CConstraintTarget<Real3, TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CConstraintTarget<Quaternion, TimeStep::Current>>(reg);
  ecs::RegisterComponent<CConstraintTarget<Quaternion, TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CConstraintTarget<TransformRT, TimeStep::Current>>(reg);
  ecs::RegisterComponent<CConstraintTarget<TransformRT, TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CConstraintPrescribedMotion>(reg);
}
} // namespace mochi::constraint
