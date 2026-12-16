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

#include <mochi_core/articulated_body/articulated_body_params.h>
#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/graph.h>
#include <mochi_core/utils/rigid_body_size.h>
#include <mochi_core/utils/rodrigues_utils.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>

#include <cstdint>
#include <utility>

/************************************************************************************************/
// Definition of lib-level articulated compound data structures and algorithms
//
// Based on the definition in chapter 2 of Physics-Based Animation, by K. Erleben et al.
//
// To describe the transformation to/from a bone and its parent we use two auxiliary frames:
// - An "outer" frame of the joint, i.e., the frame of the joint fixed in the reference system of
// the parent
// - An "inner" frame of the joint, i.e., the frame of the joint fixed in the reference system of
// the bone
//
// The joint transform is the transformation from inner to outer frame, which is defined by 3
// transforms:
// - T_po = parent from outer which remains constant (aka. body from outer)
// - T_oi = outer from inner (the time - varying joint transform)
// - T_ib = inner from bone,  which remains constant (aka. inverse of body from inner)
//
// At runtime we compute parent from bone as:
//
//   T_pb = T_po * T_oi * T_ib.
//
// These transforms are concatenated to find the state of any internal rigid body in world space.
//
// Terminology:
//  - Reduced pose/dofs: joint-space representation of the position (i.e. pose) and its dofs.
//  - Full pose/dofs: link-space representation of the position (i.e. pose) and its dofs.
//  - Joint Info:
//    - Joint type
//      - FREE: 6 dofs {tx, ty, tz, rx, ry, rz}; pose as 3D translation and quaternion.
//      - SPHERICAL: 3 dofs {rx, ry, rz}; pose as quaternion.
//      - PRISMATIC: 1 dof/pose {t}, as the translation along the joint axis.
//      - REVOLUTE: 1 dof/pose {r}, as the rotation around the joint axis.
//    - Axis: axis onto which joint dofs are applied
//  - Link hierarchy: structure defining the hierarchy of links.
/************************************************************************************************/

namespace mochi {

class RigidBodyVel;

struct ArticulatedProperties {
  uint32_t numLinks = 0;
  // Pose refers to the position state representation, while DoFs refer to the local tangent space
  // of the pose. For 3D translation, 1D translation and 1D rotation they match, but for 3D rotation
  // pose is represented using quaternion and DoFs are represented using Lie algebra (local rotation
  // vector). This distinction applies both to 3D rotations of links and 3D rotations of joints
  // (free and spherical).
  uint32_t fullDofsDim = 0; // Number of DoFs of the link-level pose (3 DoFs per 3D rotation)
  uint32_t fullPoseDim = 0; // Size of the link-level pose (4 values per 3D rotation quaternion)
  uint32_t reducedDofsDim = 0; // Number of DoFs of the joint-level pose (3 DoFs per 3D rotation)
  uint32_t reducedPoseDim = 0; // Size of the joint-level pose (4 values per 3D rotation quaternion)
};

// @brief Pose-space layout for one articulated joint: the offset and translation/rotation sizes
// within the flattened reduced-pose array. Mirrors @ref ArticulatedDofInfo but for pose space,
// where a 3D rotation occupies 4 values (quaternion) rather than 3 DoFs.
struct ArticulatedPoseInfo {
  int offset = -1;
  int transSize = 0;
  int rotSize = 0;

  int GetTransOffset() const {
    return offset;
  }
  int GetRotOffset() const {
    return offset + transSize;
  }
  int GetSize() const {
    return transSize + rotSize;
  }

#if MOCHI_LANGUAGE_CPP20
  bool operator==(ArticulatedPoseInfo const&) const = default;
#endif
};

// @brief Rest-pose transforms between a bone/link's center-of-mass and an articulated joint.
class ArticulatedRestTransform {
 public:
  /** @brief Transform from the child bone (link) frame to the joint's inner frame. */
  TransformRT innerFromBone;
  /** @brief Transform from the joint's outer frame to the parent bone (link) frame. */
  TransformRT parentFromOuter;
  /** @brief Inverse of @ref innerFromBone, computed automatically. */
  TransformRT boneFromInner;
  /** @brief Inverse of @ref parentFromOuter, computed automatically. */
  TransformRT outerFromParent;

  ArticulatedRestTransform() = default;
  ArticulatedRestTransform(TransformRT const& innerFromBone, TransformRT const& parentFromOuter)
      : innerFromBone(innerFromBone),
        parentFromOuter(parentFromOuter),
        boneFromInner(Invert(innerFromBone)),
        outerFromParent(Invert(parentFromOuter)) {}
};

/**
 * @brief Jacobian of each link's world-frame center-of-mass translation [m] and world-frame Lie
 * rotation [rad] with respect to the reduced DoFs ([m] or [rad], Lie algebra for 3D rotations),
 * stored per link over the link's ancestor DoFs only: its parent's list, then its own joint's DoFs.
 */
class ArticulatedJacobian {
 public:
  // Views into the object's storage, showing every later Update. Moving the object keeps them
  // valid; destroying it or assigning another Jacobian to it invalidates them.
  struct LinkView {
    RowMatrixView<real const, RigidSize::kDAll> block; // 6 × dofs.size(), row-major.
    Span<int const> dofs; // Reduced DoF of each block column, ascending.
  };

  // Stores the layout (each link's parent and joint DoFs) and builds each link's DoF list. Links
  // must be sorted parents first, with their joints' DoFs laid out in link order, and joints past
  // the links must have no DoFs. Block values are undefined until the first Update.
  explicit ArticulatedJacobian(Span<int const> parents, Span<ArticulatedDofInfo const> dofInfo);
  MOCHI_DECLARE_MOVE_ONLY(ArticulatedJacobian);
  ~ArticulatedJacobian() = default;

  // Evaluates every entry of every block from the geometry and the configuration. The only writer;
  // never resizes.
  void Update(
      Span<Real3 const> jointAxes,
      Span<ArticulatedRestTransform const> restTransforms,
      TransformRT const& worldFromRoot,
      Span<TransformRT const> jointTransforms,
      Span<TransformRT const> linkTransforms);

  [[nodiscard]] int NumLinks() const {
    return isize(_parents);
  }

  [[nodiscard]] int NumDofs() const {
    return _numDofs;
  }

  [[nodiscard]] LinkView Link(int link) const {
    MOCHI_ASSERT_VERBOSE(link >= 0 && link < NumLinks(), "Invalid link.");
    int const begin = _offsets[link];
    int const numCols = _offsets[link + 1] - begin;
    return {
        .block = RowMatrixView<real const, RigidSize::kDAll>(
            _values.data() + RigidSize::kDAll * begin, RigidSize::kDAll, numCols),
        .dofs = MakeConstSpan(_dofs).subspan(begin, numCols)};
  }

  // outFull = J·reduced. Arguments must not alias.
  void Apply(ColumnVectorView<real const> reduced, ColumnVectorView<real> outFull) const;

  // inOutReduced += Jᵀ·full, in time linear in the number of links: each link's [force; torque]
  // accumulates over its subtree, moving to its parent through the lever arm between their centers
  // of mass. If outSubtree is not empty (6·NumLinks()), it receives each link's subtree sum, as
  // [force; torque] about the link's center of mass. Arguments must not alias.
  void AddTransposeProduct(
      ColumnVectorView<real const> full,
      ColumnVectorView<real> inOutReduced,
      ColumnVectorView<real> outSubtree = {}) const;

  // inOutReduced += J_linkᵀ·linkFull, over one link's 6 rows. Arguments must not alias.
  void AddLinkTransposeProduct(
      int link,
      ColumnVectorView<real const, RigidSize::kDAll> linkFull,
      ColumnVectorView<real> inOutReduced) const;

  // Dense rows, zero outside each link's DoFs: all links (6·NumLinks() × NumDofs()) or one link.
  void ToDense(RowMatrixView<real> out) const;
  void LinkToDense(int link, RowMatrixView<real, RigidSize::kDAll> out) const;

 private:
  DynamicArray<int> _parents;
  DynamicArray<ArticulatedDofInfo> _dofInfo; // One per link.
  DynamicArray<int> _dofs; // All link DoF lists, concatenated.
  // Start of each link's list in _dofs, then the total. Link l's block starts at 6·_offsets[l].
  DynamicArray<int> _offsets;
  DynamicArray<real> _values; // All blocks, row-major, in link order.
  // From each link's parent's center of mass to its own, in world frame [m].
  DynamicArray<Vec4r> _leverArms;
  int _numDofs = 0;
};
} // namespace mochi

namespace mochi::articulated {

/************************************************************************************************/
// Exposed interface
/************************************************************************************************/

using RestTransformArray = DynamicArray<ArticulatedRestTransform>;

// Index of the parent bone per bone. -1 if the bone has no parent (root).
using ParentIndexArray = DynamicArray<int>;

template <int Value>
void AssertJointTypeCount() {
  static_assert(
      static_cast<int>(ArticulatedJointType::Count) == Value,
      "Please update the caller if you add a new ArticulatedJointType.");
}

// Get the number of DoFs for a specific joint type (first: translation, second: rotation)
[[nodiscard]] inline std::pair<int, int> constexpr GetJointTypeNumDofs(ArticulatedJointType type) {
  switch (type) {
    case ArticulatedJointType::Free:
      return {RigidSize::kDTrans, RigidSize::kDRot};
    case ArticulatedJointType::Spherical:
      return {0, RigidSize::kDRot};
    case ArticulatedJointType::Prismatic:
      return {1, 0};
    case ArticulatedJointType::Revolute:
      return {0, 1};
    case ArticulatedJointType::Hard:
    case ArticulatedJointType::Cycle:
      return {0, 0};
    case ArticulatedJointType::Count: // fallthrough
    default:
      AssertJointTypeCount<6>();
      return {0, 0};
  }
}

// Get the pose size for a specific joint type (first: translation, second: rotation)
[[nodiscard]] inline std::pair<int, int> constexpr GetJointTypeNumPose(ArticulatedJointType type) {
  switch (type) {
    case ArticulatedJointType::Free:
      return {RigidSize::kTrans, RigidSize::kRot};
    case ArticulatedJointType::Spherical:
      return {0, RigidSize::kRot};
    case ArticulatedJointType::Prismatic:
      return {1, 0};
    case ArticulatedJointType::Revolute:
      return {0, 1};
    case ArticulatedJointType::Hard:
    case ArticulatedJointType::Cycle:
      return {0, 0};
    case ArticulatedJointType::Count: // fallthrough
    default:
      AssertJointTypeCount<6>();
      return {0, 0};
  }
}

// Set up per-joint dofs based on joint types
[[nodiscard]] inline DynamicArray<ArticulatedDofInfo> SetupJointDofs(
    Span<ArticulatedJointType const> types) {
  // Loop over joints and set joint-specific sizes and offsets.
  DynamicArray<ArticulatedDofInfo> result;
  result.reserve(types.size());
  int offset = 0;
  for (auto const& type : types) {
    auto const size = GetJointTypeNumDofs(type);
    result.push_back(ArticulatedDofInfo{offset, size.first, size.second});
    offset += result.back().GetSize();
  }
  return result;
}

// Set up per-joint pose based on joint types
[[nodiscard]] inline DynamicArray<ArticulatedPoseInfo> SetupJointPose(
    Span<ArticulatedJointType const> types) {
  // Loop over joints and set joint-specific sizes and offsets.
  DynamicArray<ArticulatedPoseInfo> result;
  result.reserve(types.size());
  int offset = 0;
  for (auto const& type : types) {
    auto const size = GetJointTypeNumPose(type);
    result.push_back(ArticulatedPoseInfo{offset, size.first, size.second});
    offset += result.back().GetSize();
  }
  return result;
}

// Get the size of the reduced pose from the joint pose info
[[nodiscard]] int GetReducedPoseSize(Span<ArticulatedPoseInfo const> poseInfo);

// Get the number of reduced dofs from the joint dofs info
[[nodiscard]] int GetReducedDofsSize(Span<ArticulatedDofInfo const> dofInfo);

// Given a Lie Jacobian dx/dq, with q an articulated pose, this function computes the Jacobian
// dx/du, with u expressing 3D rotations as full rotation vectors.
void TransportInputOfLieJacobian(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> u,
    RowMatrixView<real> outJacobian);

// Given a Jacobian dx/du, with u expressing an articulated pose's 3D rotations as full rotation
// vectors, this function computes the Lie Jacobian dx/dq. This inverts TransportInputOfLieJacobian.
void InverseTransportInputOfLieJacobian(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> u,
    RowMatrixView<real> outJacobian);

// Pull a covector of the derived joint velocities back to the joint velocities, in place. The
// derived velocity of a 3D rotation is its finite rotation step per time, and
// ChainFiniteRotationStepGradientToOmega pulls its block back to omega. Other DoFs are unchanged.
void ChainFiniteRotationStepGradientToJointVelocities(
    Span<ArticulatedDofInfo const> dofInfo,
    Span<RigidBodyVel const> jointVelocities,
    real dt,
    ColumnVectorView<real> outGradient);

// Inverse of ChainFiniteRotationStepGradientToJointVelocities. It pulls a covector of the joint
// velocities back to the derived joint velocities, in place.
void ChainJointVelocityGradientToFiniteRotationSteps(
    Span<ArticulatedDofInfo const> dofInfo,
    Span<RigidBodyVel const> jointVelocities,
    real dt,
    ColumnVectorView<real> outGradient);

// Given a Lie Jacobian dq/dx, with q an articulated pose, this function computes the Jacobian
// du/dx, with u expressing 3D rotations as full rotation vectors.
void TransportOutputOfLieJacobian(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> u,
    RowMatrixView<real> outJacobian);

// Apply R(rotationIncrement)^T to Free/Spherical rotational DOFs. Leave other rows unchanged.
void TransportArticulatedGradientByRotationIncrement(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> rotationIncrement,
    ColumnVectorView<real> outGradient);

// Convert Free/Spherical torque blocks to moving-chart terms in place. Zero all other rows.
void ConvertExternalForcesToChartTerm(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outForces);

// Given two articulated poses qNew and qOld, with relative pose qDelta, this operation
// implements the chain rule df/dqOld = df/dqDelta * dqDelta/dqOld.
void ChainArticulatedGradientDDeltaDOld(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> qNew,
    ColumnVectorView<real const> qOld,
    ColumnVectorView<real> inOutGrad);

// Convert a pose (using quaternion) to dofs (using rotation vector)
void ConvertPoseToDofs(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> pose,
    ColumnVectorView<real> outDofs);

// Convert dofs (using rotation vector) to pose (using quaternion)
void ConvertDofsToPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> dofs,
    ColumnVectorView<real> outPose);

// Convert flags on dofs to flags on pose
void ConvertDofFlagsToPoseFlags(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<bool const> dofs,
    Span<bool> outPose);

// Computes the distances between two reduced poses. The distance of 3D rotation joints is
// evaluated as the angle of the relative rotation. Start and end pose vectors must be of
// the same size as reported by GetReducedPoseSize. Output distances must be a span of the same
// size as the number of joints. Note that some joints may not have translational or rotational
// DoFs, in which case the distances are set to zero.
void ReducedPoseDistance(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> poseA,
    ColumnVectorView<real const> poseB,
    Span<real> outTransDistances,
    Span<real> outRotDistances);

// Add a Lie-algebra pose increment (i.e., using incremental rotation vectors for 3D rotations).
void AddLieDeltaToReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> pose,
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outPose);

// Compute the Lie-algebra difference between two reduced poses (i.e., using incremental rotation
// vectors for 3D rotations).
void ComputeLieDeltaReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> start,
    ColumnVectorView<real const> end,
    ColumnVectorView<real> outDelta);

// Compute the Lie-algebra difference between two full poses (i.e., using incremental rotation
// vectors for 3D rotations).
void ComputeLieDeltaFullPose(
    ColumnVectorView<real const> start,
    ColumnVectorView<real const> end,
    ColumnVectorView<real> outDelta);

// Compute joint and link transforms from reduced dofs.
void ComputeTransformsFromReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    ColumnVectorView<real const> reducedPose,
    Span<TransformRT> outJointTransforms,
    Span<TransformRT> outLinkTransforms);

// Compute full pose from reduced pose. The function also outputs the joint and link transforms,
// which are necessary intermediate steps.
void ComputeFullPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    ColumnVectorView<real const> reducedPose,
    Span<TransformRT> outJointTransforms,
    Span<TransformRT> outLinkTransforms,
    ColumnVectorView<real> outFullPose);

// Compute reduced pose from full pose
void ComputeReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    ColumnVectorView<real const> fullPose,
    Span<TransformRT> outJointTransforms,
    Span<TransformRT> outLinkTransforms,
    ColumnVectorView<real> outReducedPose);

// Compute joint transforms from link transforms
void ComputeJointTransformsFromLinkTransforms(
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT const> worldFromBoneTransforms,
    Span<TransformRT> outJointTransforms);

// Compute reduced pose from link transforms
void ComputeReducedPoseFromTransforms(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT const> worldFromBoneTransforms,
    Span<TransformRT> outJointTransforms,
    ColumnVectorView<real> outReducedPose);

// Create rest transforms of joints wrt bones. It takes as input joint-link transforms expressed in
// link root, and it outputs joint-link transforms expressed in link CoM.
RestTransformArray CreateRestTransforms(
    Span<Real3 const> comLocals,
    Span<int const> jointsChildLinks,
    Span<int const> jointsParentLinks,
    Span<TransformRT const> jointFromChildLink,
    Span<TransformRT const> parentLinkFromJoint);

// Compute joint transform based on the full joint pose of the articulated body. Requires joint info
// to interpret the pose.This function can only be called on active joints, not on passive joints
// (cycles).
TransformRT ComputeJointTransform(
    ColumnVectorView<real const> pose,
    ArticulatedJointType type,
    Real3 const& axis,
    ArticulatedPoseInfo const& poseInfo);

// Compute reduced joint pose based on joint transform. Requires joint info to produce the expected
// output. The joint information is used to write onto the appropriate indices in the output pose
// vector.
void ComputeJointPose(
    ArticulatedJointType type,
    Real3 const& axis,
    ArticulatedPoseInfo const& poseInfo,
    TransformRT const& jointTransform,
    ColumnVectorView<real> outReducedPose);

// Given a reduced pose, normalize all quaternion representations of 3D rotations.
void NormalizeQuaternions(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real> outReducedPose);

// Collect the pairs of links whose contact is disabled by default, each pair once as (min, max), in
// sorted order: links with shape where one reaches the other through the joints, including the
// cycle joints, either directly or through links entered through a Hard joint or with no shape. The
// rule is symmetric and does not depend on the order of the links, joints or cycle joints.
// Link i has parent parents[i] (-1 if none, else another link), joined through a joint of type
// jointTypes[i]. Cycle joints join two different links and are not Hard.
[[nodiscard]] DynamicArray<std::pair<int, int>> CollectDefaultNoContactLinkPairs(
    Span<int const> parents,
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedCycleJoint const> cycles,
    Span<bool const> linkHasShape);

/************************************************************************************************/
// Internal utility functions to convert between reduced dofs, full pose and transforms
/************************************************************************************************/
namespace internal {
// Compute array of active joint transforms based on reduced pose
// Requires array of joint info to interpret the pose
void ComputeActiveJointTransforms(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> reducedPose,
    Span<TransformRT> outJointTransforms);

// Compute reduced pose based on array of joint transforms
// Requires array of joint info to produce the expected reduced pose
void ComputeReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<TransformRT const> jointTransforms,
    ColumnVectorView<real> outReducedPose);

// Compute array of parent from bone transforms based on array of joint transforms
void ComputeParentFromBone(
    Span<ArticulatedRestTransform const> restTransforms,
    Span<TransformRT const> jointTransforms,
    Span<TransformRT> outParentFromBoneTransforms);

// Compute array of active joint transforms based on array of parent from bone transforms
void ComputeActiveJointTransforms(
    Span<ArticulatedRestTransform const> restTransforms,
    Span<TransformRT const> parentFromBoneTransforms,
    Span<TransformRT> outJointTransforms);

// Compute array of world from bone transforms based on array of parent from bone transforms
void ComputeWorldFromBone(
    Span<int const> parents,
    Span<TransformRT const> parentFromBoneTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT> outWorldFromBoneTransforms);

// Compute array of parent from bone transforms based on array of world from bone transforms
void ComputeParentFromBone(
    Span<int const> parents,
    Span<TransformRT const> worldFromBoneTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT> outParentFromBoneTransforms);

// Compute full pose based on array of world from bone transforms
void ComputeFullPose(
    Span<TransformRT const> worldFromBoneTransforms,
    ColumnVectorView<real> outFullPose);

// Compute array of world from bone transforms based on full pose
void ComputeWorldFromBone(
    ColumnVectorView<real const> fullPose,
    Span<TransformRT> outWorldFromBoneTransforms);

} // namespace internal
} // namespace mochi::articulated
