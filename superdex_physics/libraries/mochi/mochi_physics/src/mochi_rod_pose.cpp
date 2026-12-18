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

#include "mochi_rod_pose.h"

#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/vmatrix.h>

namespace mochi::rod {

Aabb CalcDeformedRodCenterlineAabb(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> displacements) {
  MOCHI_ASSERT_VERBOSE(isize(meshNodes) >= 2, "Rod must have at least 2 nodes");
  MOCHI_ASSERT_VERBOSE(
      isize(displacements) == isize(meshNodes) * fem::kNumRodFields, "displacements size mismatch");

  Vec4r min = ToSimd(meshNodes[0], 0_r) + Load<Vec4r>(&displacements[0]);
  Vec4r max = min;
  for (int i = 1; i < isize(meshNodes); ++i) {
    int const offset = i * fem::kNumRodFields;
    Vec4r const pos = ToSimd(meshNodes[i], 0_r) + Load<Vec4r>(&displacements[offset]);
    min = Min(min, pos);
    max = Max(max, pos);
  }
  return Aabb{Set(min, 3, 0_r), Set(max, 3, 0_r)};
}

Real3 ComputeRodElementEdge(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> displacement,
    int elementIndex) {
  int const i0 = elementIndex;
  int const i1 = (elementIndex + 1) % isize(meshNodes);
  int const offset0 = fem::kNumRodFields * i0;
  int const offset1 = fem::kNumRodFields * i1;
  Real3 const x0 = meshNodes[i0] +
      Real3{displacement[offset0], displacement[offset0 + 1], displacement[offset0 + 2]};
  Real3 const x1 = meshNodes[i1] +
      Real3{displacement[offset1], displacement[offset1 + 1], displacement[offset1 + 2]};
  return x1 - x0;
}

Real3 TransportRodElementFrameAxis(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> refDisplacement,
    ColumnVectorView<real const> outDisplacement,
    Real3 const& refAxis,
    real twist,
    int elementIndex) {
  Real3 const refEdge = ComputeRodElementEdge(meshNodes, refDisplacement, elementIndex);
  Real3 const outEdge = ComputeRodElementEdge(meshNodes, outDisplacement, elementIndex);
  return fem::TransportFrameAxis(refEdge, outEdge, twist, refAxis);
}

// Nodes load and store their DoFs as one Vec4r: the displacement and the next field.
static_assert(fem::kNumRodFields >= 4);

namespace {
struct NodePositions {
  Vec4r before;
  Vec4r after;
};
} // namespace

// Visit each node once, in order. Each lane transports one edge; the closing edge, if any,
// reuses the first node in the scalar tail. outAxes may alias refAxes.
template <class MoveNode, class Twist>
static void TransportFrameAxes(
    int numNodes,
    Span<Real3 const> refAxes,
    Span<Real3> outAxes,
    MoveNode moveNode,
    Twist twist) {
  auto const xyz = [](VMatrix4x4r const& edges) MOCHI_FORCE_INLINE_LAMBDA {
    auto const t = Transpose4x4(edges);
    return BatchReal3<4>{t[0], t[1], t[2]};
  };

  NodePositions const first = moveNode(0);
  NodePositions start = first;
  int i = 0;
  for (; i + 4 < numNodes; i += 4) {
    VMatrix4x4r before MOCHI_NO_INIT, after MOCHI_NO_INIT;
    for (int j = 0; j < 4; ++j) {
      NodePositions const end = moveNode(i + j + 1);
      before[j] = end.before - start.before;
      after[j] = end.after - start.after;
      start = end;
    }
    BatchReal3<4> axes MOCHI_NO_INIT;
    LoadTransposed(refAxes[i].data(), axes);
    Vec4r const angles{twist(i), twist(i + 1), twist(i + 2), twist(i + 3)};
    auto const result = fem::TransportFrameAxis(xyz(before), xyz(after), angles, axes);
    StoreTransposed(outAxes[i].data(), result);
  }

  for (; i < isize(refAxes); ++i) {
    NodePositions const end = i + 1 == numNodes ? first : moveNode(i + 1);
    outAxes[i] = fem::TransportFrameAxis(
        ToReal3(end.before - start.before), ToReal3(end.after - start.after), twist(i), refAxes[i]);
    start = end;
  }
}

void TranslatePose(Span<Real3 const> meshNodes, Real3 const& shift, RodPose& pose) {
  Vec4r const offset = ToSimd(shift, 0_r);

  auto const translate = [&](int i) MOCHI_FORCE_INLINE_LAMBDA {
    real* const dofs = &pose.displacements[i * fem::kNumRodFields];
    auto const before = Load<Vec4r>(dofs);
    Vec4r const after = before + offset;
    Store(dofs, after);
    Vec4r const x = ToSimd(meshNodes[i]);
    return NodePositions{.before = x + before, .after = x + after};
  };

  TransportFrameAxes(
      isize(meshNodes),
      pose.frameAxes,
      pose.frameAxes,
      translate,
      [](int) MOCHI_FORCE_INLINE_LAMBDA { return 0_r; });
}

void TransportRodFrameAxes(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> refDisplacement,
    ColumnVectorView<real const> outDisplacement,
    Span<Real3 const> refAxes,
    Span<Real3> outAxes) {
  MOCHI_ASSERT_VERBOSE(isize(meshNodes) >= 2, "Rod must have at least 2 nodes");
  MOCHI_ASSERT_VERBOSE(
      isize(refDisplacement) == isize(meshNodes) * fem::kNumRodFields,
      "refDisplacement size mismatch");
  MOCHI_ASSERT_VERBOSE(
      isize(refAxes) == isize(meshNodes) - 1 || isize(refAxes) == isize(meshNodes),
      "refAxes size mismatch");
  MOCHI_ASSERT_VERBOSE(
      isize(outDisplacement) == isize(refDisplacement), "outDisplacement size mismatch");
  MOCHI_ASSERT_VERBOSE(isize(outAxes) == isize(refAxes), "outAxes size mismatch");

  auto const move = [&](int i) MOCHI_FORCE_INLINE_LAMBDA {
    Vec4r const x = ToSimd(meshNodes[i]);
    int const offset = i * fem::kNumRodFields;
    return NodePositions{
        .before = x + Load<Vec4r>(&refDisplacement[offset]),
        .after = x + Load<Vec4r>(&outDisplacement[offset])};
  };

  TransportFrameAxes(
      isize(meshNodes), refAxes, outAxes, move, [&](int i) MOCHI_FORCE_INLINE_LAMBDA {
        int const offset = i * fem::kNumRodFields + fem::kRodThetaDofOffset;
        return outDisplacement[offset] - refDisplacement[offset];
      });
}

void ApplyLieDeltaToPose(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> refDisplacement,
    Span<Real3 const> refAxes,
    ColumnVectorView<real const> dofDelta,
    ColumnVectorView<real> outDisplacement,
    Span<Real3> outAxes) {
  MOCHI_ASSERT_VERBOSE(isize(meshNodes) >= 2, "Rod must have at least 2 nodes");
  MOCHI_ASSERT_VERBOSE(
      isize(refDisplacement) == isize(meshNodes) * fem::kNumRodFields,
      "refDisplacement size mismatch");
  MOCHI_ASSERT_VERBOSE(
      isize(refAxes) == isize(meshNodes) - 1 || isize(refAxes) == isize(meshNodes),
      "refAxes size mismatch");
  MOCHI_ASSERT_VERBOSE(isize(dofDelta) == isize(refDisplacement), "dofDelta size mismatch");
  MOCHI_ASSERT_VERBOSE(
      isize(outDisplacement) == isize(refDisplacement), "outDisplacement size mismatch");
  MOCHI_ASSERT_VERBOSE(isize(outAxes) == isize(refAxes), "outAxes size mismatch");

  outDisplacement = refDisplacement + dofDelta;

  auto const move = [&](int i) MOCHI_FORCE_INLINE_LAMBDA {
    Vec4r const x = ToSimd(meshNodes[i]);
    int const offset = i * fem::kNumRodFields;
    return NodePositions{
        .before = x + Load<Vec4r>(&refDisplacement[offset]),
        .after = x + Load<Vec4r>(&outDisplacement[offset])};
  };

  TransportFrameAxes(
      isize(meshNodes), refAxes, outAxes, move, [&](int i) MOCHI_FORCE_INLINE_LAMBDA {
        return dofDelta[i * fem::kNumRodFields + fem::kRodThetaDofOffset];
      });
}

} // namespace mochi::rod
