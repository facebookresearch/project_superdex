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
#include "mochi_contact_partition.h"
#include "mochi_ecs.h"
#include "mochi_pose_controller.h"
#include "mochi_rigid.h"
#include "mochi_shape.h"
#include "mochi_sleep.h"
#include "mochi_snle.h"

#include <mochi_physics/cpp_api/mochi_structs.h> // ArticulatedActorParams, ArticulatedSkinParams

#include <mochi_core/articulated_body/articulated_body.h>
#include <mochi_core/articulated_body/transmission.h>
#include <mochi_core/geometry/aabb.h>
#include <mochi_core/integration/integration_utils.h>
#include <mochi_core/utils/dskinning.h>
#include <mochi_core/utils/graph.h>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace mochi {

// Forwards
struct CBlendedComposition;
struct CDofOffset;
struct CGroupMembers;
struct CIslandMemberInfo;
struct CQueryArticulatedJointWrenches;

/*
Base data structures used to define articulated-body and articulated rigid components
*/

// Stores the actor handles of rigid bodies in the articulated body compound
struct CBoneHandles : NoCopy {
  std::vector<ActorHandle> bones;
};

// Data structure that stores the pose for an articulated body or articulated rigid. Used later to
// define components for articulated bodies and articulated rigids
struct ArticulatedPose {
  ArticulatedPose() = default;
  explicit ArticulatedPose(int size) : value(ColumnVector<real>::Zero(size)) {}
  explicit ArticulatedPose(ColumnVector<real> const& value) : value(value) {};
  explicit ArticulatedPose(ColumnVector<real>&& value) : value(std::move(value)) {};

  ColumnVector<real> value;

  MOCHI_STRUCT_BEGIN(mochi::ArticulatedPose);
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

// Component to store a reference to the full pose of an articulated body
struct CArticulatedFullPoseRef : public VectorComponentRef {
  using VectorComponentRef::VectorComponentRef;
};

// Component to store skinning data
struct CArticulatedSkinningData : public NoCopy {
  ColumnVector<real> restCoords;
  SkinningData skinningData;
  DSkinningTransform skinningTransform;
};

/**
 * @brief Component storing the root and link transforms whose skinning a compound's current
 * skinned displacements hold, on all nodes or only on the active ones (see
 * @ref CActiveUniqueNodes).
 *
 * @details Besides these transforms, skinning depends only on data fixed at creation, the active
 * nodes included, so the displacements are reused for identical transforms unless something
 * modifies them after skinning. Verbose builds check each reuse. Articulated skins have one (see
 * @ref InitSkinMesh), and the systems treat it as optional: a compound without one skins at every
 * call. Like the displacements, it isn't captured.
 */
struct CArticulatedSkinnedTransforms : public NoCopy {
  TransformRT worldFromRoot;
  DynamicArray<TransformRT> worldFromLinks; // Empty if the displacements hold no skinning.
  bool allNodes = false;

  // Set at creation if something modifies the displacements after skinning, as blending does.
  // TODO: Explore reusing the skinning of blended compounds too.
  bool modifiesDisplacementsAfterSkinning = false;

  /**
   * @brief Returns true if the displacements hold the skinning of @p root and @p links, on all
   * nodes if @p onAllNodes: the transforms are bitwise identical to the recorded ones, the record
   * covers those nodes, and nothing modifies the displacements after skinning.
   */
  [[nodiscard]] bool
  Matches(TransformRT const& root, Span<TransformRT const> links, bool onAllNodes) const;
};

/**
 * Component storing the contact samples of an articulated skin as weighted homogeneous points in
 * the local frames of their skinning bones. For each contact sample and each bone of the sample's
 * partition, point = [rho; s] = sum_k N_k w_k [P x_k; 1], where k spans the nodes of the sample,
 * N_k are the quadrature weights, w_k are the bone's skinning weights at the nodes, P is the
 * bone's pre-transform, and x_k are the rest positions of the nodes. rho is the weighted lever arm
 * about the link origin, and s the total weight.
 *
 * The points are stored in a compressed sparse representation: the points of sample i are
 * Span(points).subspan(offsets[i], offsets[i + 1] - offsets[i]), one per bone of the sample's
 * partition, in the order of the partition's bones. Partitions with a soft slice (blended actors)
 * also get points, which ignore the soft displacement and are never read.
 *
 * With Q the collider-from-world rotation and R_j the link rotation, the contact Jacobian slice of
 * bone j has the rigid form [s Q, -S(Q R_j rho) Q]. This allows fast assembly of skinned contact,
 * mimicking rigid contact but with homogeneous points (see ComputeSkinnedContactSums).
 */
struct CContactSampleBonePoints : public NoCopy {
  DynamicArray<Vec4r> points; // [rho; s] of each contact sample and bone of its partition.
  DynamicArray<int> offsets; // Offset in 'points' of the points of each contact sample.
};

/**
 * Component storing a box for each bone that influences nodes of a colliding articulated skin or of
 * a nested soft actor without posed inertia. The box holds the bone-frame rest positions P x_k of
 * those nodes, with P the bone's pre-transform. The component depends only on data fixed at
 * creation, so it isn't captured.
 *
 * Skinning moves these positions rigidly with the bone, so the bone's largest speed over its box
 * bounds the speed it gives the nodes. A node moves at the sum of its bones' velocities scaled by
 * its weights. So the largest bone bound times the largest sum of absolute weights of a node bounds
 * an articulated skin's speed (see articulated::compound::UpdateMaxGeometrySpeed). That sum is
 * about one for the usual nonnegative weights. Nested soft actors move their nodes off these
 * positions and add their soft velocities, so their bound grows the boxes and adds the soft speed
 * (see skinned::UpdateMaxGeometrySpeed).
 */
struct CSkinBoneBounds : public NoCopy {
  struct Bone {
    Aabb box;
    int boneIndex = 0; // Also the index of the bone's link transform and velocity.
  };

  DynamicArray<Bone> bones;
  real maxAbsWeightSum = 0_r; // Largest sum of absolute weights of a node.
};

// Components registered to an articulated body actor
template <TimeStep kRelTime>
struct CArticulatedReducedPose : public ArticulatedPose, NoCopy {
  using ArticulatedPose::ArticulatedPose; // Inherit base class' constructors

  MOCHI_TEMPLATE_BEGIN(mochi::CArticulatedReducedPose, kRelTime);
  MOCHI_ATTRIBUTE_IF(kRelTime == TimeStep::Current, CaptureState);
  MOCHI_BASE_CLASS(ArticulatedPose);
  MOCHI_TEMPLATE_END();
};
struct CArticulatedFullPose : public ArticulatedPose, NoCopy {
  using ArticulatedPose::ArticulatedPose; // Inherit base class' constructors
};
template <TimeStep kRelTime>
struct CArticulatedJointTransforms : public std::vector<TransformRT>, NoCopy {
  using std::vector<TransformRT>::vector; // Inherit base class' constructors
};
template <TimeStep kRelTime>
struct CArticulatedLinkTransforms : public std::vector<TransformRT>, NoCopy {
  using std::vector<TransformRT>::vector; // Inherit base class' constructors
};
// Per-joint velocities. The meaning of each RigidBodyVel depends on the joint type:
// - Free: finite-step rigid velocity (vcom, omega and vsym).
// - Spherical: finite-step rotation velocity (omega and vsym); vcom is zero.
// - Revolute: exact angle rate times the joint axis in omega; vcom and vsym are zero.
// - Prismatic: exact displacement rate times the joint axis in vcom; omega and vsym are zero.
struct ArticulatedJointVelocities {
  ArticulatedJointVelocities() = default;
  explicit ArticulatedJointVelocities(int size) : value(size) {}
  explicit ArticulatedJointVelocities(DynamicArray<RigidBodyVel> const& valueIn) : value(valueIn) {}
  explicit ArticulatedJointVelocities(DynamicArray<RigidBodyVel>&& valueIn)
      : value(std::move(valueIn)) {}

  DynamicArray<RigidBodyVel> value;

  MOCHI_STRUCT_BEGIN(mochi::ArticulatedJointVelocities);
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

template <TimeStep kRelTime>
struct CArticulatedJointVels : public ArticulatedJointVelocities, NoCopy {
  using ArticulatedJointVelocities::ArticulatedJointVelocities;

  MOCHI_TEMPLATE_BEGIN(mochi::CArticulatedJointVels, kRelTime);
  MOCHI_ATTRIBUTE_IF(kRelTime == TimeStep::Current, CaptureState);
  MOCHI_BASE_CLASS(ArticulatedJointVelocities);
  MOCHI_TEMPLATE_END();
};

// Derived world-space link velocities, mirroring each link's CRigidVel<TimeStep::Current>.
struct CArticulatedLinkVels : public DynamicArray<RigidBodyVel>, NoCopy {
  using DynamicArray<RigidBodyVel>::DynamicArray;
};

/// @brief Component for time integration of articulated reduced pose.
MOCHI_DEFINE_INTEGRATION_COMPONENT(CIntegrationArticulatedReducedPose, ArticulatedPose);

/// @brief Component for time integration of articulated joint velocities.
MOCHI_DEFINE_INTEGRATION_COMPONENT(CIntegrationArticulatedJointVels, ArticulatedJointVelocities);

struct CArticulatedRestTransforms : public articulated::RestTransformArray, NoCopy {};

// ECS component storing skin creation params that are consumed during InitSkinMesh and cannot
// be recovered from the ECS afterward. Used for lossless prefab export.
struct CArticulatedSkinExportParams : NoCopy {
  ActorBoundaryElementType boundaryElementType = ActorBoundaryElementType::Default;
  std::optional<BoundarySubsamplingParams> boundarySubsampling;
};

struct CArticulatedParents : public articulated::ParentIndexArray, NoCopy {};

// Component to store the pose size and offset of each joint. Dofs sizes and offsets are stored in
// CArticulatedBodyShape::shape->GetJointsData()->dofInfo
struct CArticulatedJointPoseInfo : public DynamicArray<ArticulatedPoseInfo>, NoCopy {};

struct CArticulatedProps : public ArticulatedProperties, NoCopy {};

struct CArticulatedInertiaParams : public std::vector<real>, NoCopy {};

struct CArticulatedJointFrictionParams : public std::vector<ArticulatedJointFrictionParams>,
                                         NoCopy {};

struct CArticulatedJointFrictionAnchors; // See mochi_joint_friction.h

// Jacobian of the links wrt the joint DoFs, evaluated on the current pose. Back-propagation
// assemblies wrt GradTarget::Previous or an input target overwrite it with the Jacobian on the
// stage-start pose or on the target pose (see solver::UpdateJacobiansSubpipeline).
struct CArticulatedJacobian : public NoCopy {
  ArticulatedJacobian value;

  MOCHI_DECLARE_MOVE(CArticulatedJacobian);
  explicit CArticulatedJacobian(ArticulatedJacobian&& valueIn) : value(std::move(valueIn)) {}
};

// Stores pointers to joint-limit constraints
struct CArticulatedJointLimits : public std::vector<Constraint*>, NoCopy {};

// Store cycle joint constraint handles
struct CArticulatedCycleJoints : public std::vector<ConstraintHandle>, NoCopy {};

// Components registered to an articulated rigid actor
struct CArticulatedEntity : public NoCopy {
  CArticulatedEntity(entt::entity e, int linkIndexIn) : entity(e), linkIndex(linkIndexIn) {}
  entt::entity entity;
  int linkIndex; // Index of the link in the articulated actor
};

// A link actor's rows of the articulated Jacobian, which Actor::GetArticulatedJacobian fills at
// each call. Empty until the first call. The getter's span survives entt moving the component,
// because a move keeps the matrix's heap buffer.
struct CArticulatedLinkJacobianRows : public NoCopy {
  RowMatrix<real, RigidSize::kDAll> value;
};

struct CTransmissions : public NoCopy {
  DynamicArray<std::unique_ptr<Transmission>> transmissions;
};

/**
  Link-space (full-DoF) residual of an articulated actor, projected to its reduced DoFs after
  assembly. The residual is valid only if isActive. Producers accumulate into it through
  AddLinkResidual() or AddTriple(), and its consumer, articulated::compound::ProjectFullResidual,
  reads it if active and then deactivates it. Likewise for its non-potential part.
*/
struct ArticulatedLinkResidual : NoCopy {
  explicit ArticulatedLinkResidual(int fullDofs) : residual(fullDofs) {}

  // Adds the residual of a link at its offset in the full DoFs, zeroing the residual on the first
  // write after deactivation.
  void AddLinkResidual(int linkDofOffset, ColumnVectorView<real const, RigidSize::kDAll> linkRes) {
    Activate();
    residual.Slice<RigidSize::kDAll>(linkDofOffset, RigidSize::kDAll) += linkRes;
  }

  // Adds a value to the aligned triple of full DoFs that starts at fullDof, zeroing the residual on
  // the first write after deactivation.
  void AddTriple(int fullDof, ColumnVectorView<real const, 3> value) {
    Activate();
    residual.Slice<3>(fullDof, 3) += value;
  }

  // Adds the non-potential residual of a link (see SnleProblem::nonPotentialEnergy) at its offset
  // in the full DoFs, zeroing the non-potential part on the first write after deactivation.
  void AddNonPotentialLinkResidual(
      int linkDofOffset,
      ColumnVectorView<real const, RigidSize::kDAll> linkRes) {
    if (!isNonPotentialActive) {
      nonPotentialResidual.Resize(residual.Rows());
      nonPotentialResidual.SetZero();
      isNonPotentialActive = true;
    }
    nonPotentialResidual.Slice<RigidSize::kDAll>(linkDofOffset, RigidSize::kDAll) += linkRes;
  }

  ColumnVector<real> residual;
  bool isActive = false;
  ColumnVector<real> nonPotentialResidual;
  bool isNonPotentialActive = false;

 private:
  void Activate() {
    if (!isActive) {
      residual.SetZero();
      isActive = true;
    }
  }
};

// On an articulated actor. Written by sync contact.
struct CArticulatedSyncContactLinkResidual : ArticulatedLinkResidual {
  using ArticulatedLinkResidual::ArticulatedLinkResidual;
};

// On a skinned contact entity. Written by its async contact.
struct CArticulatedAsyncContactLinkResidual : ArticulatedLinkResidual {
  using ArticulatedLinkResidual::ArticulatedLinkResidual;
};

// On an articulated actor. Written by the constraints of its outer compound, i.e., constraints
// between its links and other actors, and constraints on nested soft actors attached to its links.
struct CArticulatedConstraintLinkResidual : ArticulatedLinkResidual {
  using ArticulatedLinkResidual::ArticulatedLinkResidual;
};

// On a nested soft actor. Written by the assembly of its posed body energy.
struct CArticulatedSkinnedBodyLinkResidual : ArticulatedLinkResidual {
  using ArticulatedLinkResidual::ArticulatedLinkResidual;
};

// Emplace data to process a skinned mesh.
void InitSkinnedMesh(
    entt::registry& reg,
    entt::entity entity,
    entt::entity articulated,
    std::shared_ptr<Shape const> shape,
    Error& error);

// Emplace the boundary (tetrahedral skins) or surface (triangle skins) discretization of a skinned
// mesh, and its active faces when subsampling.
void InitDiscretizationSkinMesh(
    entt::registry& reg,
    entt::entity e,
    Shape const& shape,
    std::optional<BoundarySubsamplingParams> boundarySubsampling,
    ActorBoundaryElementType elementType,
    Error& error);

// Emplace data to process a colliding skinned mesh, whose boundary or surface discretization must
// already be emplaced.
void InitCollidingSkinMesh(
    entt::registry& reg,
    entt::entity e,
    entt::entity articulated,
    Shape const& shape,
    Span<ContactPartitionStrategy const> strategies,
    ContactParams const& contactParams);

// Initialize the bone bounds of a skinned mesh from its rest positions.
void InitSkinBoneBounds(
    CArticulatedSkinningData const& skinningData,
    CSkinBoneBounds& outBoneBounds);

/**
 * Returns the largest speed [m/s] at which the bones of a skinned mesh move a point of their boxes
 * grown by @p reach [m]. The grown box holds the nodes up to @p reach away from their rest
 * positions in the bone frame (see CSkinBoneBounds).
 */
[[nodiscard]] real ComputeSkinBoneMaxSpeed(
    CSkinBoneBounds const& boneBounds,
    Span<TransformRT const> linkTransforms,
    Span<RigidBodyVel const> linkVels,
    real reach);

/*
  Systems for an articulated body
*/
namespace articulated::compound {

// General method to initialize an articulated actor.
void InitArticulatedBodyActor(
    entt::registry& reg,
    entt::entity e,
    ArticulatedActorParams const& params,
    bool useContact,
    std::shared_ptr<ArticulatedBodyShape const> articulatedShapePtr,
    std::shared_ptr<Shape const> skinMeshShape,
    Span<ActorHandle const> bones,
    Error& error);

// Errors if the articulated actor has skinning, which differentiability doesn't support. The params
// overload checks the same rule before creation.
void ValidateDifferentiabilitySupport(entt::registry const& reg, entt::entity e, Error& error);
void ValidateDifferentiabilitySupport(ArticulatedActorParams const& params, Error& error);

// Initialization specific to a differentiable scene
void InitDifferentiableActor(entt::registry& reg, entt::entity e, Error& error);

// Update the DoF offsets of the links, relative to the articulated actor, and the sparsity of its
// constraints. Necessary on creation and after a change of constraints.
void UpdateFullDofInfo(entt::registry& reg, entt::entity e);

/*
 * Pipeline to set values of internal full-space and reduced pose from the state of the bones, and
 * trigger other derived updates. Snaps the links onto the joint manifold so they stay consistent
 * with the projected reduced pose.
 */
void SetArticulatedPoseFromLinks(entt::registry& reg, entt::entity e);

// Set the articulated body's dofs
void SetArticulatedBodyPose(
    entt::registry& reg,
    entt::entity e,
    Span<real const> pose,
    Error& error);

// Set the articulated body's root transform (world-from-root) and recompute derived state (the link
// world transforms depend on the root via forward kinematics).
void SetArticulatedRootTransform(
    entt::registry& reg,
    entt::entity e,
    TransformRT const& worldFromRoot);

// Get the link transforms
void GetLinkTransforms(
    entt::registry& reg,
    entt::entity e,
    Span<TransformRT> outWorldFromLinks,
    Error& error);

// Copy each active joint's velocity into the reduced-DoF layout, skipping cycle joints.
void GetArticulatedJointVelocities(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedDofInfo const> jointDofInfo,
    Span<RigidBodyVel const> jointVels,
    ColumnVectorView<real> outVel);

// Get the time derivatives of the articulated body's dofs. Velocity is implicitly represented by
// current and previous state, so it's computed by finite differences.
void GetArticulatedJointVelocities(
    entt::registry const& reg,
    entt::entity e,
    Span<real> outVel,
    Error& error);

// Get the wrench transmitted by each non-cycle joint, from CQueryArticulatedJointWrenches.
void GetJointWrenches(
    entt::registry const& reg,
    entt::entity e,
    Span<Real3> outForces,
    Span<Real3> outTorques,
    Error& error);

// Get the force transmitted by a non-cycle joint, from CQueryArticulatedJointWrenches.
[[nodiscard]] Real3
GetJointForce(entt::registry const& reg, entt::entity e, int jointIndex, Error& error);

// Get the torque transmitted by a non-cycle joint, from CQueryArticulatedJointWrenches.
[[nodiscard]] Real3
GetJointTorque(entt::registry const& reg, entt::entity e, int jointIndex, Error& error);

// Set the time derivatives of the articulated body's dofs. The function sets the previous state of
// the actor's joints and the velocity of the bones.
void SetArticulatedJointVelocities(
    entt::registry& reg,
    entt::entity e,
    Span<real const> vel,
    Error& error);

// Add a pose controller (unless one already exists)
void AddPoseController(
    entt::registry& reg,
    entt::entity e,
    Scene* scene,
    PoseControllerParams const& params,
    Error& error);

// Initialize the pose controller for differentiability
void InitializeDifferentiablePoseController(entt::registry& reg, entt::entity e);

// Remove the pose controller with differentiability
void RemoveDifferentiablePoseController(entt::registry& reg, entt::entity e);

// Get the last target world-from-local link transforms set to the pose controller
void GetTargetLinkTransforms(
    entt::registry const& reg,
    entt::entity e,
    Span<TransformRT> outWorldFromTargets,
    Error& error);

// Set the target world-from-local link transforms for the pose controller. Returns whether the
// stored target changed.
bool SetTargetLinkTransforms(
    entt::registry& reg,
    entt::entity e,
    Span<TransformRT const> worldFromTargets,
    Error& error);

// Set the target pose (as joint dofs) for the pose controller. Returns whether the stored target
// changed.
bool SetTargetPose(entt::registry& reg, entt::entity e, Span<real const> pose, Error& error);

// Combine joint-level and link-level control targets into a single set of target link transforms.
// linkTransforms must contain root-frame transforms with 3D controls already applied.
// pose must contain the modified joint DOFs (with single-DOF controls already applied).
// Per-link bool spans indicate which links have position/rotation/joint controls.
// Position and rotation are merged independently per link: each is taken from the link target when
// controlled, and from forward kinematics otherwise. Descendants compose from the merged parent
// transform, so a partially controlled parent influences its whole subtree.
// On return, linkTransforms contains the combined root-frame target link transforms.
void CombinePoseAndLinkTargets(
    entt::registry& reg,
    entt::entity e,
    Span<real const> pose,
    Span<bool const> isLinkPosControlled,
    Span<bool const> isLinkRotControlled,
    Span<TransformRT> outLinkTransforms);

// Reset the target world-from-local link transforms for the pose controller
void ResetTargetLinkTransforms(
    entt::registry& reg,
    entt::entity e,
    Span<TransformRT const> worldFromTargets,
    Error& error);

// Reset the target pose (as joint dofs) for the pose controller
void ResetTargetPose(entt::registry& reg, entt::entity e, Span<real const> pose, Error& error);

// Set the target velocity (as time-derivatives of joint dofs) for the pose controller
void SetTargetJointVelocities(
    entt::registry& reg,
    entt::entity e,
    Span<real const> vel,
    Error& error);

// System to set the old targets of a pose controller at the beginning of a step, from its
// prescribed motion. A target velocity sets the old targets, and those of the controller
// constraints, to the current targets moved back by the velocity over the time step. Quasistatic
// steps ignore it. Otherwise, without a new target, a new step stays at the end targets of the last
// step, while a solve-free assembly (@p preserveHistory) keeps the current targets. Then the
// prescribed motion is cleared.
void ApplyControllerStepStart(
    entt::registry& reg,
    entt::entity e,
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CControllerTarget<TimeStep::Current> const& target,
    CControllerTarget<TimeStep::Previous>& outTargetOld,
    CControllerPrescribedMotion& outMotion);

// Get the parameters of the pose-controller constraints.
// All three arrays are link-indexed and must be pre-sized to numLinks (the arrays are not resized,
// as they may be owned by another module). JointTracking params for links without a controllable
// joint are set to zero gains.
void GetPoseControllerParams(
    entt::registry& reg,
    entt::entity e,
    PoseControllerParams& outParams,
    Error& error);

// Set the parameters of the pose-controller constraints.
// Each array must be empty, size 1 (broadcast to all links), or size numLinks. An empty array will
// broadcast using a default-constructed PoseTrackingParams (zero gains) to all links.
void SetPoseControllerParams(
    entt::registry& reg,
    entt::entity e,
    PoseControllerParams const& params,
    Error& error);

// Query the force of the pose controller
Span<real const> GetPoseControllerForce(entt::registry& reg, entt::entity e, Error& error);

// To be run pre-simulation step for all articulated body actors
void PreStepArticulatedBodyActorAsync(entt::registry& reg, entt::entity e);

/*
 * Pipeline to update quantities that are a function of the state (aka derived state) of the
 * articulated body actor and make them consistent with the state.
 */
void UpdateDerivedStatePipeline(entt::registry& reg, Span<entt::entity const> entities);

// Pipeline to update the articulated Jacobians for a gradient target: on the state at the end of
// the step (GradTarget::Current) or at its start (GradTarget::Previous), or on the current or
// previous controller targets (GradTarget::CurrentInput, GradTarget::PreviousInput).
void UpdateJacobiansPipeline(
    entt::registry& reg,
    GradTarget gradTarget,
    Span<entt::entity const> entities);

/*
 * Update the Jacobian from joint DoFs to full-space DoFs (DBones/DJoints), evaluated on the state
 */
template <TimeStep kTimeStep>
void UpdateJacobianState(
    ecs::Included<TagArticulatedActor>,
    CArticulatedRestTransforms const& restTransforms,
    CRootTransform const& rootTransform,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointTransforms<kTimeStep> const& jointTransforms,
    CArticulatedLinkTransforms<kTimeStep> const& linkTransforms,
    CArticulatedJacobian& outJacobian) {
  MOCHI_PROFILE_SCOPE();
  outJacobian.value.Update(
      bodyShape.shape->GetJointsData()->jointAxes,
      restTransforms,
      rootTransform.GetWorldFromLocal(),
      jointTransforms,
      linkTransforms);
}

/*
 * Pipeline to resolve current skinning displacements for all nodes, including inactive nodes when
 * subsampling is enabled.
 */
void ResolveAllNodeSkinningDisplacementsPipeline(
    entt::registry& reg,
    Span<entt::entity const> entities);

// Bound the maximum world-space speed of an articulated skin by the largest speed of its bones
// over their boxes (see ComputeSkinBoneMaxSpeed), scaled by the largest sum of absolute weights of
// a node.
void UpdateMaxGeometrySpeed(
    ecs::RequiredTag<TagActorIsAwake>,
    CSkinBoneBounds const& boneBounds,
    CArticulatedLinkTransforms<TimeStep::Current> const& linkTransforms,
    CArticulatedLinkVels const& linkVels,
    CConservativeStepBounds& outStepBounds);

/**
 * System to assemble the objective, residual and dresidual of the damping forces acting on joints
 * of the articulated body. Internally called by EntityAssemble.
 */
void AssembleDampingForces(
    AssemblyParams const& params,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CArticulatedJointFrictionParams const& frictionParams,
    CArticulatedJointTransforms<TimeStep::Current> const& currJointTxs,
    CArticulatedJointTransforms<TimeStep::StageStart> const& stageStartJointTxs,
    CArticulatedReducedPose<TimeStep::Current> const& currPose,
    CArticulatedReducedPose<TimeStep::StageStart> const& stageStartPose,
    CTimeIntegratorState const& intState,
    CActorSnle& outCompoundSnle);

/**
 * System to assemble the objective, residual, and dresidual of forces from transmissions attached
 * to the articulated body. For GradTarget::Current and GradTarget::Previous only. Link-dependent
 * residual terms are added to the full residual, to be projected by ProjectFullResidual.
 */
void AssembleTransmissionForces(
    AssemblyParams const& params,
    CArticulatedLinkTransforms<TimeStep::Current> const& currLinkTxs,
    CArticulatedLinkTransforms<TimeStep::StageStart> const& stageStartLinkTxs,
    CArticulatedJacobian const& jacobian,
    CArticulatedReducedPose<TimeStep::Current> const& currPose,
    CArticulatedReducedPose<TimeStep::StageStart> const& stageStartPose,
    CTimeIntegratorState const& intState,
    CTransmissions const& transmissions,
    CActorSnle& outCompoundSnle);

/**
 * Compute the per-link world-from-CoM transforms for the given reduced pose by running forward
 * kinematics. Reads the entity's joint info / parents / rest transforms / root transform from the
 * registry. `outLinkTransformsCom.size()` must equal the number of links.
 */
void GetLinkTransformsComFromPose(
    entt::registry const& reg,
    entt::entity e,
    Span<real const> pose,
    Span<TransformRT> outLinkTransformsCom);

/**
 * Collect the pairs of actors of an articulated actor whose contact is disabled at creation, each
 * pair once:
 * - Links and nested soft actors per articulated::CollectDefaultNoContactLinkPairs, where each
 *   nested soft actor has a shape and is joined by a hard joint to its link (see CNestedSoftLink)
 *   or, without one, to each link that skins its constrained nodes (see
 *   CNestedSoftConstrainedNodeLinks).
 * - The articulated actor and each link and nested soft actor, if it has a skin (see
 *   ArticulatedSkinParams).
 * The joints are those of the actor's shape.
 */
[[nodiscard]] DynamicArray<std::pair<entt::entity, entt::entity>> CollectDefaultNoContactPairs(
    entt::registry const& reg,
    entt::entity e);

/**
 * System to assemble the objective, residual and dresidual of the inertia forces acting on joints
 * of the articulated body. Internally called by EntityAssemble.
 */
void AssembleInertiaForces(
    AssemblyParams const& params,
    CVelocityConstructionStep const* velocityStep,
    ecs::OptionalTag<TagUseNewtonEulerInertia> useNewtonEulerInertia,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CArticulatedProps const& props,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CArticulatedInertiaParams const& inertiaParams,
    CArticulatedJointTransforms<TimeStep::Current> const& currJointTxs,
    CArticulatedJointTransforms<TimeStep::StageStart> const& stageStartJointTxs,
    CArticulatedJointVels<TimeStep::StageStart> const& stageStartJointVels,
    CArticulatedReducedPose<TimeStep::Current> const& currPose,
    CArticulatedReducedPose<TimeStep::StageStart> const& stageStartPose,
    CTimeIntegratorState const& intState,
    CActorSnle& outCompoundSnle);

/**
 * System to assemble the objective, residual and dresidual of the elasto-plastic dry friction
 * forces acting on joints of the articulated body, measured from the friction anchors. For
 * GradTarget::Current only: the anchors are not part of the state. With the exact joint friction
 * Hessian, the objective and residual assemblies also lower the trust margin of the SNLE (see
 * SingleDofFrictionTrustMargin) at the joints with some DoF not fixed by boundary conditions.
 * Internally called by EntityAssemble.
 */
void AssembleFrictionForces(
    AssemblyParams const& params,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CArticulatedJointFrictionParams const& frictionParams,
    CArticulatedJointFrictionAnchors const& frictionAnchors,
    CArticulatedReducedPose<TimeStep::StageStart> const& stageStartPose,
    CArticulatedReducedPose<TimeStep::Current> const& currPose,
    CDirichletBC<real> const& dirichlet,
    CTimeIntegratorState const& intState,
    CActorSnle& outCompoundSnle);

/**
 * System to assemble the objective, residual and dresidual of external forces acting on joint dofs.
 * Internally called by EntityAssemble.
 */
void AssembleExternalForces(
    AssemblyParams const& params,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CArticulatedProps const& props,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CExternalForces const& externalForces,
    CArticulatedJointTransforms<TimeStep::Current> const& currJointTxs,
    CArticulatedJointTransforms<TimeStep::StageStart> const& stageStartJointTxs,
    CArticulatedReducedPose<TimeStep::Current> const& currPose,
    CArticulatedReducedPose<TimeStep::StageStart> const& stageStartPose,
    CActorSnle& outCompoundSnle);

/*
 * System to copy a span of reals to the position state of the articulated compound actor (i.e.
 * CArticulatedReducedPose<TimeStep::Current>). It also updates CArticulatedFullPose (derived
 * state). The span of reals is usually the components of the non-linear problem solution vector
 * corresponding to the actor, thereby the name.
 */
void EntitySetSolution(
    ColumnVectorView<real const> solution,
    ecs::RequiredTag<TagArticulatedActor>,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CArticulatedParents const& parents,
    CArticulatedRestTransforms const& restTransforms,
    CRootTransform const& rootTransform,
    CArticulatedReducedPose<TimeStep::Current>& outReducedPose,
    CArticulatedJointTransforms<TimeStep::Current>& outJointTransforms,
    CArticulatedLinkTransforms<TimeStep::Current>& outLinkTransforms,
    CArticulatedFullPose& outFullPose);

/*
 * System to copy the position state of the articulated compound actor (i.e.
 * CArticulatedReducedPose<TimeStep::Current>) to a span of reals. The span of reals is usually the
 * components of the non-linear problem solution vector corresponding to the actor, thereby the
 * name.
 */
void EntityGetSolution(
    ColumnVectorView<real> outSolution,
    ecs::RequiredTag<TagArticulatedActor>,
    CArticulatedReducedPose<TimeStep::Current> const& reducedPose);

/*
 * System executed after the solution of the non-linear problem is updated. It MUST update the
 * position components of the articulated actor state (aka position state) to make it
 * consistent with the new solution. It may OPTIONALLY update other quantities that are a function
 * of the state (aka derived state). In particular, it updates:
 * 1. CArticulatedReducedPose<TimeStep::Current> (position state)
 * 2. CArticulatedFullPose (derived state)
 * 3. CArticulatedJointTransforms<TimeStep::Current> (derived state)
 * 4. CArticulatedLinkTransforms<TimeStep::Current> (derived state)
 * Any derived state that is required for assembly and not updated in this system MUST be
 * updated in EntityAssemble or in mochi_solve's UpdateDerivedStateBeforeAssembly.
 */
void EntityPostNewSolution(
    ColumnVectorView<real const> solution,
    ecs::RequiredTag<TagArticulatedActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& dofInfo,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CArticulatedParents const& parents,
    CArticulatedRestTransforms const& restTransforms,
    CRootTransform const& rootTransform,
    CArticulatedJointTransforms<TimeStep::Current>& jointTransforms,
    CArticulatedLinkTransforms<TimeStep::Current>& linkTransforms,
    CArticulatedFullPose& fullPose,
    CArticulatedReducedPose<TimeStep::Current>& reducedPose);

/*
 * System executed after the solution increment of the non-linear problem is updated. It MUST update
 * the position components of the articulated actor state (aka position state) to make it consistent
 * with the new solution. It may OPTIONALLY update other quantities that are a function of the state
 * (aka derived state). In particular, it updates:
 * 1. CArticulatedReducedPose<TimeStep::Current> (position state)
 * 2. CArticulatedFullPose (derived state)
 * 3. CArticulatedJointTransforms<TimeStep::Current> (derived state)
 * 4. CArticulatedLinkTransforms<TimeStep::Current> (derived state)
 * Any derived state that is required for assembly and not updated in this system MUST be
 * updated in EntityAssemble or in mochi_solve's UpdateDerivedStateBeforeAssembly.
 */
void EntityPostNewIncrement(
    ColumnVectorView<real const> reference,
    ColumnVectorView<real const> increment,
    ecs::RequiredTag<TagArticulatedActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& dofInfo,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CArticulatedParents const& parents,
    CArticulatedRestTransforms const& restTransforms,
    CRootTransform const& rootTransform,
    CDirichletBC<real> const& dirichlet,
    CArticulatedJointTransforms<TimeStep::Current>& jointTransforms,
    CArticulatedLinkTransforms<TimeStep::Current>& linkTransforms,
    CArticulatedFullPose& fullPose,
    CArticulatedReducedPose<TimeStep::Current>& reducedPose);

// mochi::articulated::compound
// Adds the constraint SNLE of an articulated actor's compound to its full SNLE. The link
// constraints are in link DoFs. Call it after the link bodies. It also sizes the reduced residual
// for the grad target. For an input target, it is the Jacobian-transpose product of the full
// residual. For the state, it is zero, and ProjectFullResidual adds the projection.
void AssembleConstraintResidual(
    AssemblyParams const& params,
    CArticulatedProps const& props,
    CArticulatedJacobian const& jacobian,
    CCompoundConstraintSnle const* constraintFullSnle,
    CActorDiffInputInfo const* diffInputInfo,
    CActorSnle& outCompoundSnle);

// mochi::articulated::compound
void EntityAssemble(
    AssemblyParams const& params,
    ecs::RequiredTag<TagArticulatedActor>,
    ecs::PartialRegistry<CActorSnle const, CDofOffset const> reg,
    CVelocityConstructionStep const* velocityStep,
    ecs::OptionalTag<TagUseNewtonEulerInertia> useNewtonEulerInertia,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CArticulatedProps const& props,
    CGroupMembers const& groupMembers,
    CArticulatedJacobian const& jacobian,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CTimeIntegratorState const& intState,
    CArticulatedInertiaParams const& inertiaParams,
    CArticulatedJointFrictionParams const& frictionParams,
    CArticulatedJointFrictionAnchors const& frictionAnchors,
    CCompoundConstraintSnle const* constraintFullSnle,
    CExternalForces const& externalForces,
    CTransmissions const& transmissions,
    CArticulatedReducedPose<TimeStep::StageStart> const& stageStartPose,
    CArticulatedReducedPose<TimeStep::Current> const& currPose,
    CDirichletBC<real> const& dirichlet,
    CArticulatedJointTransforms<TimeStep::StageStart> const& stageStartJointTxs,
    CArticulatedJointTransforms<TimeStep::Current> const& currJointTxs,
    CArticulatedLinkTransforms<TimeStep::StageStart> const& stageStartLinkTxs,
    CArticulatedLinkTransforms<TimeStep::Current> const& currLinkTxs,
    CArticulatedJointVels<TimeStep::StageStart> const& stageStartJointVels,
    CActorDiffInputInfo const* diffInputInfo,
    CActorSnle& outCompoundSnle);

// Adds the active link-space residuals of the articulated actor (sync contact, constraints of its
// outer compound, async contact of the actor, and async contact and posed body energy of its nested
// soft actors) to its full residual, projects it to the reduced DoFs, and adds it to the reduced
// residual. For state grad targets only. Must run after contact, constraint, articulated and nested
// soft actor assembly. As their only consumer, it deactivates the link-space residuals, whether
// projected or not, and projects their active non-potential parts into the compound's
// non-potential residual. For GradTarget::Current, it also computes the joint wrenches if queried.
void ProjectFullResidual(
    AssemblyParams const& params,
    ecs::RequiredTag<TagArticulatedActor>,
    entt::registry& reg,
    CArticulatedRestTransforms const& restTransforms,
    CArticulatedLinkTransforms<TimeStep::Current> const& currLinkTxs,
    CArticulatedJacobian const& jacobian,
    CBlendedComposition const* blendedComposition,
    CArticulatedAsyncContactLinkResidual* asyncContactLinkResidual,
    CArticulatedSyncContactLinkResidual& syncContactLinkResidual,
    CArticulatedConstraintLinkResidual& constraintLinkResidual,
    CQueryArticulatedJointWrenches* jointWrenchesQuery,
    CActorSnle& outCompoundSnle);

/*
 * Pipeline executed before each time step.
 */
void PreStepPipeline(entt::registry& reg);

/*
 * Copies the links' current velocities to the compound's CArticulatedLinkVels, which is otherwise
 * updated only after a solve.
 */
void SyncLinkVelocities(entt::registry& reg, entt::entity compound);

/*
 * Reconstructs the begin-of-step @ref TimeStep::Previous state from the integration history if
 * history is present and the integration method allows, otherwise it estimates the state from
 * constant velocity.
 */
void ReconstructPreviousStepPipeline(entt::registry& reg);

/*
 * Executed before the first time integration stage of the time step.
 */
void EntityPreFirstStage(
    ecs::Included<TagArticulatedActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CTimeIntegratorState const& intState,
    CArticulatedReducedPose<TimeStep::Previous> const& prevPose,
    CArticulatedJointVels<TimeStep::Previous> const& prevJointVels,
    CIntegrationArticulatedReducedPose& outIntPose,
    CIntegrationArticulatedJointVels& outIntJointVels);

/*
 * Pipeline executed before each time integration stage.
 */
void PreStagePipeline(
    entt::registry& reg,
    Span<entt::entity const> compounds,
    Span<entt::entity const> links);

/**
 * @brief Pipeline executed after each time integration stage.
 *
 * @warning It doesn't skin: the compounds' current skinned displacements keep what the stage's last
 * assembly left, whose pose can differ from the stage's final pose. The next assembly resolves them
 * on the active nodes of compounds that have them, and the step end on all nodes (see
 * @ref solver::ResolveAllNodeSkinningAndBlendingPipeline).
 */
void PostStagePipeline(
    entt::registry& reg,
    Span<entt::entity const> compounds,
    Span<entt::entity const> links);

/*
 * Pipeline executed after the last time integration stage of the time step.
 */
void PostLastStagePipeline(
    entt::registry& reg,
    Span<entt::entity const> compounds,
    Span<entt::entity const> links);

/*
 * ECS system to record the target state of an articulated pose controller.
 */
void RecordTargetState(
    CArticulatedProps const& articulatedProps,
    CControllerTarget<TimeStep::Current> const& controllerTarget,
    CControllerConstraints const& controllerConstraints,
    entt::registry& reg,
    entt::entity e,
    CRecordingData& outData);

/*
 * ECS system to record the current state of an articulated actor.
 */
void RecordState(
    CArticulatedReducedPose<TimeStep::Current> const& reducedPose,
    CArticulatedJointVels<TimeStep::Current> const& jointVels,
    CControllerTarget<TimeStep::Previous> const* targetOld,
    CRecordingData& outData);

/*
 * ECS system to possibly update vsym of joint and link velocities at the beginning of a time step.
 */
void UpdateVSym(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagArticulatedActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    CArticulatedJointVels<TimeStep::Current>& outJointVels,
    CArticulatedLinkVels& outLinkVels);

/*
 * [Differentiability] Projects a derived state gradient to a state gradient, dg/dq = dg/dx * dx/dq.
 * The derived state stacks the joint DoFs and the link DoFs.
 */
void ProjectDerivedStateGradientImpl(
    ArticulatedJacobian const& jacobian,
    ColumnVectorView<real const> derivedStateGrad,
    ColumnVectorView<real> outStateGrad);

/*
 * [Differentiability] System to project a derived state gradient to a state gradient.
 * It computes dg/dq = dg/dx * dx/dq.
 */
MOCHI_FORCE_INLINE void ProjectDerivedStateGradient(
    ecs::Included<TagArticulatedActor>,
    CArticulatedJacobian const& jacobian,
    CDiffContainerDerivedState const& derivedStateGrad,
    CDiffContainerState& outStateGrad) {
  ProjectDerivedStateGradientImpl(
      jacobian.value, AsConstView(derivedStateGrad), AsView(outStateGrad));
}

/*
 * [Differentiability] System to shift a derived state gradient.
 * It computes dg/dxold = dg/dDeltax * dDeltax/dxold
 */
void ShiftDerivedStateGradient(
    ecs::PartialRegistry<
        CRigidState<TimeStep::Current> const,
        CRigidState<TimeStep::Previous> const> reg,
    ecs::Included<TagArticulatedActor>,
    CArticulatedProps const& props,
    CArticulatedBodyShape const& bodyShape,
    CArticulatedJointPoseInfo const& poseInfo,
    CGroupMembers const& members,
    CArticulatedReducedPose<TimeStep::Current> const& currPose,
    CArticulatedReducedPose<TimeStep::Previous> const& prevPose,
    CDiffContainerDerivedState& outDerivedStateGrad);

/*
 * System to transport a gradient according to Lie derivatives.
 */
void TransportGradient(
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outGradient,
    ecs::Included<TagArticulatedActor>,
    CArticulatedBodyShape const& bodyShape,
    CDofOffset const& dofOffset,
    CActorDofInfo const& dofInfo);

// Transpose the external-torque moving-chart term for the adjoint solve.
void AddExternalTorqueChartTerm(
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outGradient,
    ecs::Included<TagArticulatedActor>,
    CArticulatedBodyShape const& bodyShape,
    CDofOffset const& dofOffset,
    CActorDofInfo const& dofInfo,
    CExternalForces const& externalForces);

/*
 * System to project contact-force adjoints from the links to the articulated actor.
 */
template <GradTarget kGradTarget>
void ProjectContactForceAdjoints(
    ecs::PartialRegistry<CDiffContactGrad<kGradTarget> const> reg,
    ecs::RequiredTag<TagArticulatedActor>,
    CGroupMembers const& groupMembers,
    CArticulatedJacobian const& jacobian,
    CDiffContactGrad<kGradTarget>& outGrad);

// Update CBoundingVolume.localShape from the deformation of a triangular skin mesh on a compound
// (articulated/blended) actor. kStep selects the state used to compute the bounds.
template <TimeStep kStep>
void UpdateBounds(
    ecs::RequiredTag<TagCompoundActor>,
    CTriangularMesh const& meshComponent,
    CFinalDisplacementRef<kStep> const& solComponent,
    CBoundingVolume& outBounds);

} // namespace articulated::compound

/*
Systems for an articulated rigid
*/
namespace articulated::rigid {

// Compute the contact Jacobians as colliding actor
template <TimeStep kTimeStep>
MOCHI_FORCE_INLINE void SetupCollidingJacobians(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    CRigidState<kTimeStep> const& state,
    ecs::PartialRegistry<CDofOffset const, CArticulatedJacobian const> reg,
    CArticulatedEntity const& entArticulated,
    CDofOffset const& linkDofOffset,
    CRigidBodyInertia const& rigidInertia,
    CContactSamples<TimeStep::Current> const& samples, // Not templatized, they are constant
    CCollJacs<CollRole::Colliding>& outJacobians) {
  auto const linkJacobian = reg.get<CArticulatedJacobian const>(entArticulated.entity)
                                .value.Link(entArticulated.linkIndex);
  mochi::rigid::SetupCollidingJacobiansImpl(
      state.value,
      reg.get<CDofOffset const>(entArticulated.entity),
      rigidInertia,
      samples,
      outJacobians,
      linkJacobian.block,
      linkJacobian.dofs,
      linkDofOffset.dofsOffset);
}

// Compute the contact Jacobians as collider actor
template <TimeStep kTimeStep>
MOCHI_FORCE_INLINE void SetupColliderJacobians(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    CRigidState<kTimeStep> const& state,
    ecs::PartialRegistry<CDofOffset const, CArticulatedJacobian const> reg,
    CArticulatedEntity const& entArticulated,
    CDofOffset const& linkDofOffset,
    CRigidBodyInertia const& rigidInertia,
    CCollJacs<CollRole::Collider>& outJacobians) {
  auto const linkJacobian = reg.get<CArticulatedJacobian const>(entArticulated.entity)
                                .value.Link(entArticulated.linkIndex);
  mochi::rigid::SetupColliderJacobiansImpl(
      state.value,
      reg.get<CDofOffset const>(entArticulated.entity),
      rigidInertia,
      outJacobians,
      linkJacobian.block,
      linkJacobian.dofs,
      linkDofOffset.dofsOffset);
}

/*
 * Copies the position state of the articulated actor to the position state of the underlying rigid
 * actors.
 */
void EntitySetSolution(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    CDofOffset const& rigidDofOffset,
    CArticulatedFullPoseRef const& fullPoseRef,
    CRigidState<TimeStep::Current>& outCurrPose);

void EntityPreStep(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CRigidState<TimeStep::Previous>& prevPose,
    CRigidVel<TimeStep::Previous>& prevVel);

/*
 * Reconstructs the begin-of-step @ref TimeStep::Previous state from the integration history if
 * history is present and the integration method allows, otherwise it estimates the state from
 * constant velocity.
 */
void EntityReconstructPreviousStep(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CRigidVel<TimeStep::Current> const& currVel,
    CIntegrationRigidVels const& intVels,
    CRigidVel<TimeStep::Previous>& outPrevVel);

void EntityPreFirstStage(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CTimeIntegratorState const& intState,
    CRigidVel<TimeStep::Previous> const& prevVel,
    CIntegrationRigidVels& intVels);

void EntityPreStage(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    ecs::OptionalTag<TagStaticActor> isStatic,
    CDofOffset const& rigidDofOffset,
    CRigidBodyInertia const& rigidInertia,
    CArticulatedFullPoseRef const& fullPoseRef,
    CTimeIntegratorState const& intState,
    CIntegrationRigidVels& intVels,
    CRigidState<TimeStep::StageStart>& stageStartPose,
    CRigidVel<TimeStep::StageStart>& stageStartVel,
    CRootTransform& rootTransform);

void EntityPostStage(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    CConvergenceStatus const& convergence,
    CDofOffset const& rigidDofOffset,
    CTimeIntegratorState const& intState,
    CArticulatedFullPoseRef const& fullPoseRef,
    CRigidState<TimeStep::StageStart> const& stageStartPose,
    CRigidState<TimeStep::Current>& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CIntegrationRigidVels& intRigidVels);

void EntityPostLastStage(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    ecs::OptionalTag<TagStaticActor> isStatic,
    CRigidBodyInertia const& rigidInertia,
    CDofOffset const& rigidDofOffset,
    CTimeIntegratorState const& intState,
    CArticulatedFullPoseRef const& fullPoseRef,
    CRigidState<TimeStep::Current>& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CIntegrationRigidVels& intVels,
    CRootTransform& rootTransform);

/*
 * System executed after the solution of the non-linear problem is updated. It MUST update the
 * pose of the articulated rigid actor (aka position state) to make it consistent with the new
 * solution. It may OPTIONALLY update other quantities that are a function of the state (aka derived
 * state). In particular, it updates:
 * 1. CRigidState (position state)
 * 2. CRootTransform (derived state)
 * Any derived state that is required for assembly and not updated in this system MUST be
 * updated in EntityAssemble or in mochi_solve's UpdateDerivedStateBeforeAssembly.
 */
void EntityPostNewSolution(
    ecs::RequiredTag<TagArticulatedLinkActor>,
    ecs::Excluded<TagStaticActor>,
    CRigidBodyInertia const& rigidInertia,
    CDofOffset const& rigidDofOffset,
    CArticulatedFullPoseRef& fullPoseRef,
    CRigidState<TimeStep::Current>& rigidPose,
    CRootTransform& rootTransform);

} // namespace articulated::rigid

namespace articulated {
void InitializeOnce(entt::registry& reg);

// Get the mass of an articulated actor.
[[nodiscard]] real GetActorMass(entt::registry const& reg, entt::entity actor);
} // namespace articulated

} // namespace mochi
