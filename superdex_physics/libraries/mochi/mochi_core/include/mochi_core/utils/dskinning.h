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

/*
    A utility file for performing differentiable skinning operations. These utilities are
    used for articulated model reduction.
*/

/*
    A differentiable skinning transform takes the following form:

    y(i) = sum_{k = 1}^N w(k, i) T_{j_{i,k}}(P_{j_{i,k}}(x(i))),            eq. (1)

    where:
        x(i) is the input vector (in reference configuration),
        y(i) is the output skinned vector,
        w(k, i) are the skinning weights. Every vertex has only N nonzero
            weights for nearby bones.
        j_{i,1}, ..., j_{i,N} denote the indices of those bones for which
            vertex i has nonzero weight.
        P_j denotes the fixed rigid pre-transform into bone j's reference frame.
        T_j denotes the current rigid bone transform.

    /////////////////////////////////////////////////////////////
    //  Input derivatives
    /////////////////////////////////////////////////////////////

    If x is a function of a reduced parameter set z (i.e., x = x(z)), then the derivative of dy/dz
    has the form:

        dy(i)/dz = sum_{k = 1}^N w(k, i) R(T_{j_{i,k}}) R(P_{j_{i,k}}) dx(i)/dz

    where R(T) denotes the rotation of transform T. Computing dy/dz from dx/dz is handled with the
    DTransform function and the process is essentially the same as the Transform operation.

    /////////////////////////////////////////////////////////////
    //  Bone derivatives
    /////////////////////////////////////////////////////////////

    Suppose that theta is the vector of bone transform parameters. That is, theta is a block vector
    where each block theta_j holds the translation and Lie rotation parameters of T_j. Then the
    derivative of y with respect to theta is

        dy(i)/dtheta = sum_{k = 1}^N
            w(k, i) dT_{j_{i,k}}/dtheta (P_{j_{i,k}}(x(i)))

    In particular, this means dy/dtheta is a sparse matrix. Moreover, the (i, j) block of dy/dtheta,
    corresponding to the i-th vertex and j-th bone is zero if j is not in the set of skinning bones
    for vertex i. Therefore, we only need to compute the blocks

        dy(i)/dtheta_{j_{i,k}} =
            w(j_{i,k}, i) dT_{j_{i,k}}/dtheta_j (P_{j_{i,k}}(x(i)))

    All other blocks for vertex i will be zero.
*/

#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/graph.h>
#include <mochi_core/utils/rigid_body_size.h>
#include <mochi_core/utils/rigid_body_utils.h>
#include <mochi_core/utils/transform_rt.h>

#include <utility>

namespace mochi {

constexpr int kDSkinningDofsPerVertex = 3;

// A differentiable skinning transform
// See notes at top of file for complete explanation.
struct DSkinningTransform {
  // The bones of each vertex with their weights.
  Graph<std::pair<int, real>, int> perVertexBones;
  // Fixed transforms from skin reference coordinates into each bone's reference frame.
  DynamicArray<TransformRT> preTransforms;

  DSkinningTransform() = default;

  /**
   * @brief Constructs a differentiable skinning transform from vertex-major skinning weights.
   *
   * @param[in] skinIndices Bone index for each skinning weight.
   * @param[in] skinWeights Skinning weights, grouped by vertex.
   * @param[in] weightsPerNode Number of consecutive weights stored for each vertex.
   * @param[in] bonePreTransforms Fixed transform into each bone's reference frame.
   *
   * @note Zero weights are dropped and repeated bone indices within a vertex are summed. Bones are
   * stored in ascending index order. Weights are not normalized.
   */
  explicit DSkinningTransform(
      Span<int const> skinIndices,
      Span<real const> skinWeights,
      int weightsPerNode,
      DynamicArray<TransformRT> bonePreTransforms);
  MOCHI_DECLARE_MOVE_ONLY(DSkinningTransform);

  // Compute the forward map
  inline void Transform(
      Span<TransformRT const> worldFromBoneTransforms,
      ColumnVectorView<real const> input,
      ColumnVectorView<real> output,
      Span<int const> activeVertices = {}) const;

  // Apply the derivative of the forward map with respect to the inputs to a packed vector.
  // The input and output may be the same view. When activeVertices is non-empty, only the
  // corresponding output entries are written; all other entries are left unchanged.
  inline void DTransform(
      Span<TransformRT const> worldFromBoneTransforms,
      ColumnVectorView<real const> input,
      ColumnVectorView<real> output,
      Span<int const> activeVertices = {}) const;

  // Compute the derivative of the forward map with respect to the inputs.
  inline void DTransform(
      Span<TransformRT const> worldFromBoneTransforms,
      RowMatrixView<real const, krylov::kDynamic, RigidSize::kDim> input,
      RowMatrixView<real, krylov::kDynamic, RigidSize::kDim> output,
      Span<int const> activeVertices = {}) const;

  // Apply the derivative of the forward map with respect to the bone parameters to an array of
  // bone velocities, using their linear velocities and tangent rotation velocities (omega). When
  // activeVertices is non-empty, only the corresponding output entries are written.
  inline void DTransformDBones(
      Span<TransformRT const> worldFromBoneTransforms,
      ColumnVectorView<real const> unposedPositions,
      Span<RigidBodyVel const> boneVelocities,
      ColumnVectorView<real> output,
      Span<int const> activeVertices = {}) const;

  // Apply the transpose of DTransformDBones to a packed vector of vertex values, such as forces,
  // giving RigidSize::kDAll values per bone. Every bone's values are written, zero for bones
  // without contributing vertices. When activeVertices is non-empty, only its vertices, which must
  // be distinct, contribute.
  inline void DTransformDBonesTranspose(
      Span<TransformRT const> worldFromBoneTransforms,
      ColumnVectorView<real const> unposedPositions,
      ColumnVectorView<real const> input,
      ColumnVectorView<real> output,
      Span<int const> activeVertices = {}) const;

  // Compute the derivative of the forward map with respect to joint parameters, given the
  // derivative of the bone parameters with respect to them, dBonesDJoints, with RigidSize::kDAll
  // rows per bone: DTransformDBones applied to each column of dBonesDJoints. When activeVertices is
  // non-empty, only the rows of its vertices, which must be distinct, are written. output must not
  // overlap input or dBonesDJoints.
  inline void DTransformDJoints(
      Span<TransformRT const> worldFromBoneTransforms,
      ColumnVectorView<real const> input,
      RowMatrixView<real const> dBonesDJoints,
      RowMatrixView<real> output,
      Span<int const> activeVertices = {}) const;

  // The derivative of the forward map of one vertex with respect to its input,
  // sum_k w(k, i) R(T_{j_{i,k}}) R(P_{j_{i,k}}) (see Input derivatives).
  inline VMatrix3x3r VertexDTransform(Span<TransformRT const> worldFromBoneTransforms, int vertexId)
      const;

  // The block of the derivative of the forward map of a vertex with respect to the parameters of
  // one of its bones, with tangent velocities: w [I | sk(-R(T_j) P_j(x))], with w the bone's weight
  // for the vertex and x the vertex's unposed position (see Bone derivatives).
  inline RowMatrix<real, RigidSize::kDim, RigidSize::kDAll> VertexDTransformDBone(
      Span<TransformRT const> worldFromBoneTransforms,
      Real3 const& unposedPosition,
      int boneId,
      real weight) const;

  TransformRT const& GetBonePreTransform(int boneId) const {
    MOCHI_ASSERT_VERBOSE(boneId >= 0 && boneId < GetBoneCount(), "Invalid bone index.");
    return preTransforms[boneId];
  }

  int GetNumVertices() const {
    return isize(perVertexBones);
  }
  int GetBoneCount() const {
    return isize(preTransforms);
  }
};

} // namespace mochi

#include "dskinning_inl.h"
