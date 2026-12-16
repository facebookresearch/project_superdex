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

#include "dskinning.h"

#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/lie.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/transform_rt_utils.h>

#include <string_view>
#include <utility>

namespace mochi {
namespace details {

constexpr int kMaxStackBones = 64;
constexpr size_t kBoneJacobiansStackSize =
    kMaxStackBones * sizeof(VMatrix3x3r) + alignof(VMatrix3x3r);
constexpr size_t kBoneTransformsStackSize =
    kMaxStackBones * sizeof(VMatrix4x4r) + alignof(VMatrix4x4r);

// The rotation of a bone's term of the forward map, R(T_j) R(P_j)
MOCHI_FORCE_INLINE Quaternion BoneRotation(
    DSkinningTransform const& dskinning,
    Span<TransformRT const> boneTransforms,
    int boneId) {
  return boneTransforms[boneId].GetRotation() * dskinning.GetBonePreTransform(boneId).GetRotation();
}

// A bone's pre-transform rotated by the bone, R(T_j) P_j. It maps a vertex to the point whose
// rotation derivative gives the bone's term of the bone derivatives.
MOCHI_FORCE_INLINE TransformRT RotatedPreTransform(
    DSkinningTransform const& dskinning,
    Span<TransformRT const> boneTransforms,
    int boneId) {
  // Bone translation does not affect the radius used by the rotation derivative.
  return TransformRT{boneTransforms[boneId].GetRotation()} * dskinning.GetBonePreTransform(boneId);
}

template <bool kTranspose>
void ComputeBoneJacobians(
    DSkinningTransform const& dskinning,
    Span<TransformRT const> boneTransforms,
    DynamicArray<VMatrix3x3r>& jacobians) {
  jacobians.reserve(dskinning.GetBoneCount());
  for (int boneId = 0; boneId < dskinning.GetBoneCount(); ++boneId) {
    Quaternion const rotation = BoneRotation(dskinning, boneTransforms, boneId);
    if constexpr (kTranspose) {
      jacobians.emplace_back(ToVMatrix3x3Transpose(rotation));
    } else {
      jacobians.emplace_back(ToVMatrix3x3(rotation));
    }
  }
}

MOCHI_FORCE_INLINE VMatrix3x3r WeightedVertexJacobian(
    Span<std::pair<int, real> const, int> vertexBones,
    Span<VMatrix3x3r const> jacobians) {
  MOCHI_ASSERT_VERBOSE(!vertexBones.empty(), "Vertex has no skinning bones.");
  VMatrix3x3r weightedJacobian = vertexBones[0].second * jacobians[vertexBones[0].first];
  for (auto const& [boneId, weight] : vertexBones.subspan(1)) {
    weightedJacobian += weight * jacobians[boneId];
  }
  return weightedJacobian;
}

// Precompute the transformed points used by the rotation derivatives. Translation derivatives are
// weight-scaled identities and are written directly at the call sites.
inline void ComputeRotatedPreTransforms(
    DSkinningTransform const& dskinning,
    Span<TransformRT const> boneTransforms,
    DynamicArray<VMatrix4x4r>& preMatT) {
  preMatT.reserve(dskinning.GetBoneCount());
  for (int boneId = 0; boneId < dskinning.GetBoneCount(); ++boneId) {
    preMatT.emplace_back(
        ToVMatrix4x4Transpose(RotatedPreTransform(dskinning, boneTransforms, boneId)));
  }
}

// The affine maps that give each bone's velocity at a point, transposed as for DotVecMat4x4: a bone
// moves a point at its linear velocity plus its rotation velocity applied to the point transformed
// by (R * preTransform), so the map is that rotation velocity applied to each row of the
// transform's transpose, plus the linear velocity in the translation row.
inline void ComputeVelocityMapsT(
    DSkinningTransform const& dskinning,
    Span<TransformRT const> boneTransforms,
    Span<RigidBodyVel const> boneVelocities,
    DynamicArray<VMatrix4x4r>& velocityMapsT) {
  ComputeRotatedPreTransforms(dskinning, boneTransforms, velocityMapsT);

  for (int boneId = 0; boneId < dskinning.GetBoneCount(); ++boneId) {
    RigidBodyVel const& boneVelocity = boneVelocities[boneId];
    VMatrix4x4r& velocityMapT = velocityMapsT[boneId];
    Vec4r const omega = boneVelocity.GetOmegaAndVSym().first;
    for (Vec4r& row : velocityMapT) {
      row = Cross3(omega, row);
    }
    velocityMapT[3] += boneVelocity.GetVCom();
  }
}

constexpr int kMinMappedVerticesPerTask = 6000; // 30 μs @ 5 ns per vertex (empirical value).

// Maps the vertices activeVertices[begin, end), or [begin, end) if activeVertices is empty, by the
// weighted sum of their bones' affine maps, given transposed as for DotVecMat4x4. Not inlined, so
// that every caller runs the same code for each vertex, whichever parallel range it falls in.
//
// TODO: Explore mapping vertices in SIMD batches sorted by their bones (see D136816585).
MOCHI_NO_INLINE inline void MapVertexRange(
    DSkinningTransform const& dskinning,
    Span<VMatrix4x4r const> mapsT,
    ColumnVectorView<real const> input,
    ColumnVectorView<real> output,
    Span<int const> activeVertices,
    int begin,
    int end) {
  constexpr int kDim = RigidSize::kDim;
  // The stores below can't alias these locals, so the loop needn't reload them.
  auto const perVertexBones = AsConstView(dskinning.perVertexBones);
  auto const in = input;
  auto out = output;

  // This loop could be slightly faster by using full SIMD loads and stores for all vertices
  // except the last one, and partial SIMD loads and stores for the last one.
  for (int i = begin; i < end; ++i) {
    int const vertexId = activeVertices.empty() ? i : activeVertices[i];
    auto const vertexBones = perVertexBones[vertexId];
    MOCHI_ASSERT_VERBOSE(!vertexBones.empty(), "Vertex has no skinning bones.");
    VMatrix4x4r weightedMapT = vertexBones[0].second * mapsT[vertexBones[0].first];
    for (auto const& [boneId, weight] : vertexBones.subspan(1)) {
      weightedMapT += weight * mapsT[boneId];
    }
    Vec4r inPoint = ToSimdPoint(Load<kDim, Vec4r>(&in[vertexId * kDim]));
    Store<kDim>(&out[vertexId * kDim], DotVecMat4x4(inPoint, weightedMapT));
  }
}

// Maps the vertices activeVertices, or all of the input's vertices if activeVertices is empty, with
// MapVertexRange in parallel ranges.
inline void MapVertices(
    std::string_view debugName,
    DSkinningTransform const& dskinning,
    Span<VMatrix4x4r const> mapsT,
    ColumnVectorView<real const> input,
    ColumnVectorView<real> output,
    Span<int const> activeVertices) {
  int const numVertices =
      activeVertices.empty() ? input.Rows() / RigidSize::kDim : isize(activeVertices);
  ParallelForRange(
      debugName, 0, numVertices, kMinMappedVerticesPerTask, INT_MAX, [&](int begin, int end) {
        MapVertexRange(dskinning, mapsT, input, output, activeVertices, begin, end);
      });
}

} // namespace details

void DSkinningTransform::Transform(
    Span<TransformRT const> boneTransforms,
    ColumnVectorView<real const> input,
    ColumnVectorView<real> output,
    Span<int const> activeVertices) const {
  MOCHI_PROFILE_SCOPE();
  static_assert(RigidSize::kDim == 3, "Only supported for 3D");
  MOCHI_ASSERT_VERBOSE(boneTransforms.size() == GetBoneCount());
  MOCHI_ASSERT_VERBOSE(input.Rows() % RigidSize::kDim == 0 && input.Rows() == output.Rows());

  // Precompute per-bone full transform and store its transpose to later operate with DotVecMat,
  // which is faster than DotMatVec.
  MOCHI_FILO_STACK_ALLOCATOR(alloc, details::kBoneTransformsStackSize);
  DynamicArray<VMatrix4x4r> transformT(&alloc);
  transformT.reserve(GetBoneCount());
  for (int boneId = 0; boneId < GetBoneCount(); ++boneId) {
    transformT.emplace_back(
        ToVMatrix4x4Transpose(boneTransforms[boneId] * GetBonePreTransform(boneId)));
  }

  details::MapVertices("Transform", *this, transformT, input, output, activeVertices);
}

void DSkinningTransform::DTransform(
    Span<TransformRT const> boneTransforms,
    ColumnVectorView<real const> input,
    ColumnVectorView<real> output,
    Span<int const> activeVertices) const {
  MOCHI_PROFILE_SCOPE();
  static_assert(RigidSize::kDim == 3, "Only supported for 3D");
  MOCHI_ASSERT_VERBOSE(boneTransforms.size() == GetBoneCount());
  MOCHI_ASSERT_VERBOSE(input.Rows() % RigidSize::kDim == 0 && input.Rows() == output.Rows());

  // Store transposed per-bone Jacobians to use the faster DotVecMat3x3 in the vertex loop.
  MOCHI_FILO_STACK_ALLOCATOR(alloc, details::kBoneJacobiansStackSize);
  DynamicArray<VMatrix3x3r> jacobianT(&alloc);
  details::ComputeBoneJacobians</* kTranspose */ true>(*this, boneTransforms, jacobianT);

  auto workerTask = [&](int loopStart, int loopEnd) {
    constexpr int kDim = RigidSize::kDim;
    // The stores below can't alias these locals, so the loop needn't reload them.
    auto const vertexBones = AsConstView(perVertexBones);
    Span<VMatrix3x3r const> const jacobianTSpan = jacobianT;
    Span<int const> const active = activeVertices;
    auto const in = input;
    auto out = output;

    for (int i = loopStart; i < loopEnd; ++i) {
      int const vertexId = active.empty() ? i : active[i];
      VMatrix3x3r const weightedJacobianT =
          details::WeightedVertexJacobian(vertexBones[vertexId], jacobianTSpan);
      Vec4r const inVector = Load<kDim, Vec4r>(&in[vertexId * kDim]);
      Store<kDim>(&out[vertexId * kDim], DotVecMat3x3(inVector, weightedJacobianT));
    }
  };

  // Use the forward-transform threshold until this overload is benchmarked independently.
  constexpr int kMinVerticesPerTask = details::kMinMappedVerticesPerTask;
  int const numVertices =
      activeVertices.empty() ? input.Rows() / RigidSize::kDim : isize(activeVertices);
  ParallelForRange("DTransformVector", 0, numVertices, kMinVerticesPerTask, INT_MAX, workerTask);
}

void DSkinningTransform::DTransform(
    Span<TransformRT const> boneTransforms,
    RowMatrixView<real const, krylov::kDynamic, RigidSize::kDim> inputJacobian,
    RowMatrixView<real, krylov::kDynamic, RigidSize::kDim> outputJacobian,
    Span<int const> activeVertices) const {
  MOCHI_PROFILE_SCOPE();
  static_assert(RigidSize::kDim == 3, "Only supported for 3D");
  MOCHI_ASSERT_VERBOSE(boneTransforms.size() == GetBoneCount());
  MOCHI_ASSERT_VERBOSE(inputJacobian.Rows() % RigidSize::kDim == 0);
  MOCHI_ASSERT_VERBOSE(inputJacobian.Rows() == outputJacobian.Rows());

  MOCHI_FILO_STACK_ALLOCATOR(alloc, details::kBoneJacobiansStackSize);
  DynamicArray<VMatrix3x3r> jacobians(&alloc);
  details::ComputeBoneJacobians</* kTranspose */ false>(*this, boneTransforms, jacobians);

  auto workerTask = [&](int loopStart, int loopEnd) {
    constexpr int kDim = RigidSize::kDim;
    // The stores below can't alias these locals, so the loop needn't reload them.
    auto const vertexBones = AsConstView(perVertexBones);
    Span<VMatrix3x3r const> const jacobiansSpan = jacobians;
    Span<int const> const active = activeVertices;
    auto const in = inputJacobian;
    auto out = outputJacobian;

    VMatrix3x3r inVertexJac;
    for (int i = loopStart; i < loopEnd; ++i) {
      int const vertexId = active.empty() ? i : active[i];
      VMatrix3x3r const weightedJacobian =
          details::WeightedVertexJacobian(vertexBones[vertexId], jacobiansSpan);
      LoadMatrix<3, 3>(inVertexJac, &in(vertexId * kDim, 0));
      StoreMatrix<3, 3>(&out(vertexId * kDim, 0), Dot3x3(weightedJacobian, inVertexJac));
    }
  };

  constexpr int kMinFlopsPerTask = 75000; // 50 μs @ 1.5 GFLOPs (small matrix operations).
  constexpr int kFlopsPerVertex =
      (2 * RigidSize::kDim - 1) * RigidSize::kDim * RigidSize::kDim; // Lower bound.
  constexpr int kMinVerticesPerTask = Max(1, kMinFlopsPerTask / kFlopsPerVertex);
  int const numVertices =
      activeVertices.empty() ? inputJacobian.Rows() / RigidSize::kDim : isize(activeVertices);
  ParallelForRange("DTransform", 0, numVertices, kMinVerticesPerTask, INT_MAX, workerTask);
}

void DSkinningTransform::DTransformDBones(
    Span<TransformRT const> boneTransforms,
    ColumnVectorView<real const> unposedPositions,
    Span<RigidBodyVel const> boneVelocities,
    ColumnVectorView<real> output,
    Span<int const> activeVertices) const {
  MOCHI_PROFILE_SCOPE();
  static_assert(RigidSize::kDim == 3, "Only supported for 3D");
  MOCHI_ASSERT_VERBOSE(boneTransforms.size() == GetBoneCount());
  MOCHI_ASSERT_VERBOSE(boneVelocities.size() == GetBoneCount());
  MOCHI_ASSERT_VERBOSE(
      unposedPositions.Rows() % RigidSize::kDim == 0 && unposedPositions.Rows() == output.Rows());

  // A vertex's velocity is its point mapped by the weighted sum of its bones' velocity maps, as
  // Transform maps it by the weighted sum of their transforms.
  MOCHI_FILO_STACK_ALLOCATOR(alloc, details::kBoneTransformsStackSize);
  DynamicArray<VMatrix4x4r> velocityMapsT(&alloc);
  details::ComputeVelocityMapsT(*this, boneTransforms, boneVelocities, velocityMapsT);

  details::MapVertices(
      "DTransformDBones", *this, velocityMapsT, unposedPositions, output, activeVertices);
}

void DSkinningTransform::DTransformDBonesTranspose(
    Span<TransformRT const> boneTransforms,
    ColumnVectorView<real const> unposedPositions,
    ColumnVectorView<real const> input,
    ColumnVectorView<real> output,
    Span<int const> activeVertices) const {
  MOCHI_PROFILE_SCOPE();
  static_assert(RigidSize::kDim == 3, "Only supported for 3D");
  MOCHI_ASSERT_VERBOSE(boneTransforms.size() == GetBoneCount());
  MOCHI_ASSERT_VERBOSE(
      unposedPositions.Rows() == RigidSize::kDim * GetNumVertices() &&
      input.Rows() == unposedPositions.Rows());
  MOCHI_ASSERT_VERBOSE(output.Rows() == RigidSize::kDAll * GetBoneCount());
  MOCHI_ASSERT_VERBOSE(IsUnique(activeVertices));

  // The block of the derivative with respect to the bone parameters, for a vertex and a bone, is
  // [w I | sk(-p)] (see DTransformDJoints), so its transpose maps a value v to [w v; p x v].
  struct BoneSums {
    Vec4r forces;
    Vec4r torques;
  };

  MOCHI_FILO_STACK_ALLOCATOR(
      alloc,
      details::kBoneTransformsStackSize + details::kMaxStackBones * sizeof(BoneSums) +
          alignof(BoneSums));
  DynamicArray<VMatrix4x4r> preMatT(&alloc); // preMatT = (R * preTransform)^T
  details::ComputeRotatedPreTransforms(*this, boneTransforms, preMatT);
  DynamicArray<BoneSums> sums(GetBoneCount(), BoneSums{}, &alloc);

  // TODO: Explore looping over per-bone vertex lists (CSC), accumulating each bone's moment tensor
  // sum(w (x - o_b) v^T) instead of per-pair cross products, which removes the store-to-load
  // chains through the bone sums. A prototype made the loop 1.8-4.5x faster for ~85 more lines.

  // SIMD stores may alias any memory, so the loop reads what it needs from locals.
  int const* const active = activeVertices.empty() ? nullptr : activeVertices.data();
  real const* const inPoints = unposedPositions.Data();
  real const* const inValues = input.Data();
  VMatrix4x4r const* const preMat = preMatT.data();
  auto const vertexBones = AsConstView(perVertexBones);
  BoneSums* const boneSums = sums.data();
  int const numVertices = active ? isize(activeVertices) : GetNumVertices();
  for (int i = 0; i < numVertices; ++i) {
    int const vertexId = active ? active[i] : i;
    Vec4r const inPoint =
        ToSimdPoint(Load<RigidSize::kDim, Vec4r>(inPoints + RigidSize::kDim * vertexId));
    Vec4r const value = Load<RigidSize::kDim, Vec4r>(inValues + RigidSize::kDim * vertexId);
    for (auto const [boneId, weight] : vertexBones[vertexId]) {
      Vec4r const weightedValue = weight * value;
      boneSums[boneId].forces += weightedValue;
      boneSums[boneId].torques += Cross3(DotVecMat4x4(inPoint, preMat[boneId]), weightedValue);
    }
  }

  for (int boneId = 0; boneId < GetBoneCount(); ++boneId) {
    Store<RigidSize::kDTrans>(&output[RigidSize::kDAll * boneId], sums[boneId].forces);
    Store<RigidSize::kDRot>(
        &output[RigidSize::kDAll * boneId + RigidSize::kDTrans], sums[boneId].torques);
  }
}

void DSkinningTransform::DTransformDJoints(
    Span<TransformRT const> boneTransforms,
    ColumnVectorView<real const> input,
    RowMatrixView<real const> dBonesDJoints,
    RowMatrixView<real> output,
    Span<int const> activeVertices) const {
  MOCHI_PROFILE_SCOPE();
  static_assert(RigidSize::kDim == 3, "Only supported for 3D");
  MOCHI_ASSERT_VERBOSE(boneTransforms.size() == GetBoneCount());
  MOCHI_ASSERT_VERBOSE(
      input.Rows() == RigidSize::kDim * GetNumVertices() && input.Rows() == output.Rows());
  MOCHI_ASSERT_VERBOSE(
      dBonesDJoints.Rows() == RigidSize::kDAll * GetBoneCount() &&
      dBonesDJoints.Cols() == output.Cols());
  MOCHI_ASSERT_VERBOSE(IsUnique(activeVertices));

  MOCHI_FILO_STACK_ALLOCATOR(alloc, details::kBoneTransformsStackSize);
  DynamicArray<VMatrix4x4r> preMatT(&alloc); // preMatT = (R * preTransform)^T
  details::ComputeRotatedPreTransforms(*this, boneTransforms, preMatT);

  // The block of the derivative with respect to the bone parameters, for a vertex and a bone, is
  // [w I | sk(-p)], with p the vertex mapped by the bone's rotation and pre-transform, times w. The
  // rows of a vertex are accumulated over its bones in registers, kSize columns at a time.
  struct BoneTerm {
    real weight;
    Real3 point;
    real const* rows; // The bone's first row in dBonesDJoints.
  };

  using V = Simd<real>;
  auto workerTask = [&](int loopBegin, int loopEnd) {
    // SIMD stores may alias any memory, so the loops read what they need from locals.
    int const numCols = output.Cols();
    auto const inStride = static_cast<size_t>(dBonesDJoints.LeadDim());
    auto const outStride = static_cast<size_t>(output.LeadDim());
    real const* const inRows = dBonesDJoints.Data();
    real* const outRows = output.Data();
    real const* const inPoints = input.Data();
    int const* const active = activeVertices.empty() ? nullptr : activeVertices.data();
    VMatrix4x4r const* const preMat = preMatT.data();
    auto const vertexBones = AsConstView(perVertexBones);

    MOCHI_FILO_STACK_ALLOCATOR(
        termAlloc, details::kMaxStackBones * sizeof(BoneTerm) + alignof(BoneTerm));
    DynamicArray<BoneTerm> terms(&termAlloc);
    terms.resize_noinit(GetBoneCount()); // A vertex has at most one term per bone.
    BoneTerm* const termData = terms.data();

    for (int i = loopBegin; i < loopEnd; ++i) {
      int const vertexId = active ? active[i] : i;
      Vec4r const inPoint =
          ToSimdPoint(Load<RigidSize::kDim, Vec4r>(inPoints + vertexId * RigidSize::kDim));
      int numTerms = 0;
      for (auto const& [boneId, weight] : vertexBones[vertexId]) {
        Vec4r const point = weight * DotVecMat4x4(inPoint, preMat[boneId]);
        termData[numTerms++] = {
            .weight = weight,
            .point = ToReal3(point),
            .rows = inRows + RigidSize::kDAll * boneId * inStride};
      }

      real* const out = outRows + RigidSize::kDim * vertexId * outStride;
      auto const accumulate = [&](int col, int count) MOCHI_FORCE_INLINE_LAMBDA {
        auto const load = [&](real const* ptr) MOCHI_FORCE_INLINE_LAMBDA {
          return count == V::kSize ? Load<V>(ptr) : Load<V>(ptr, count);
        };

        V row0 = {};
        V row1 = {};
        V row2 = {};
        for (int t = 0; t < numTerms; ++t) {
          BoneTerm const& term = termData[t];
          real const* const rows = term.rows + col;
          V const tx = load(rows);
          V const ty = load(rows + inStride);
          V const tz = load(rows + 2 * inStride);
          V const rx = load(rows + 3 * inStride);
          V const ry = load(rows + 4 * inStride);
          V const rz = load(rows + 5 * inStride);
          row0 += term.weight * tx;
          row0 += term.point[2] * ry;
          row0 -= term.point[1] * rz;
          row1 += term.weight * ty;
          row1 -= term.point[2] * rx;
          row1 += term.point[0] * rz;
          row2 += term.weight * tz;
          row2 += term.point[1] * rx;
          row2 -= term.point[0] * ry;
        }

        if (count == V::kSize) {
          Store(out + col, row0);
          Store(out + outStride + col, row1);
          Store(out + 2 * outStride + col, row2);
        } else {
          Store(out + col, row0, count);
          Store(out + outStride + col, row1, count);
          Store(out + 2 * outStride + col, row2, count);
        }
      };

      int col = 0;
      for (; col + V::kSize <= numCols; col += V::kSize) {
        accumulate(col, V::kSize);
      }
      if (col < numCols) {
        accumulate(col, numCols - col);
      }
    }
  };

  constexpr int kMinFlopsPerTask = 100000; // 20 μs @ 5 GFLOPs (SIMD operations).
  constexpr int kFlopsPerBoneAndCol = 2 * 3 * RigidSize::kDim; // 3 multiply-adds per row.
  int const flopsPerVertex = kFlopsPerBoneAndCol * output.Cols(); // Lower bound: one bone.
  int const minVerticesPerTask = Max(1, kMinFlopsPerTask / Max(1, flopsPerVertex));
  int const numVertices =
      activeVertices.empty() ? input.Rows() / RigidSize::kDim : isize(activeVertices);
  ParallelForRange("DTransformDJoints", 0, numVertices, minVerticesPerTask, INT_MAX, workerTask);
}

VMatrix3x3r DSkinningTransform::VertexDTransform(
    Span<TransformRT const> boneTransforms,
    int vertexId) const {
  static_assert(RigidSize::kDim == 3, "Only supported for 3D");
  MOCHI_ASSERT_VERBOSE(boneTransforms.size() == GetBoneCount());
  auto const vertexBones = perVertexBones[vertexId];
  MOCHI_ASSERT_VERBOSE(!vertexBones.empty(), "Vertex has no skinning bones.");
  VMatrix3x3r jacobian = vertexBones[0].second *
      ToVMatrix3x3(details::BoneRotation(*this, boneTransforms, vertexBones[0].first));
  for (auto const& [boneId, weight] : vertexBones.subspan(1)) {
    jacobian += weight * ToVMatrix3x3(details::BoneRotation(*this, boneTransforms, boneId));
  }
  return jacobian;
}

RowMatrix<real, RigidSize::kDim, RigidSize::kDAll> DSkinningTransform::VertexDTransformDBone(
    Span<TransformRT const> boneTransforms,
    Real3 const& unposedPosition,
    int boneId,
    real weight) const {
  static_assert(RigidSize::kDim == 3, "Only supported for 3D");
  MOCHI_ASSERT_VERBOSE(boneTransforms.size() == GetBoneCount());
  RowMatrix<real, RigidSize::kDim, RigidSize::kDAll> block MOCHI_NO_INIT;
  auto translation = block.LeftCols<RigidSize::kDTrans>(RigidSize::kDTrans);
  translation.SetZero();
  translation.Diagonal().SetConstant(weight);
  // sk(-p) is linear in p, so the weight scales the point
  block.RightCols<RigidSize::kDRot>(RigidSize::kDRot) = AsMatrixView(
      lie::DMultRotVecDRot(
          weight *
          details::RotatedPreTransform(*this, boneTransforms, boneId)
              .TransformPoint(ToSimd(unposedPosition))));
  return block;
}

} // namespace mochi
