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

#include <mochi_core/element_operations/batched_element_utils.h>
#include <mochi_core/element_operations/resultant_plasticity.h>
#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/local_to_global_map.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>

#include <limits>
#include <type_traits>

/*
 * This file implements element/stencil-level kernels for a Kirchhoff rod formulation with axial,
 * bending, and torsional deformation, but no transverse shear (as opposed to Cosserat rods, which
 * include transverse shear but require additional degrees of freedom).
 *
 * Some notes on different aspects of the formulation:
 *
 * Inertia and gravity: These assume lumped nodal masses.
 *
 * Axial deformation: This is equivalent to standard 1D linear finite elements, using a 1D reduced
 * St. Venant--Kirchhoff constitutive model that is linear in the axial Green--Lagrange strain, plus
 * an optional barrier against axial collapse.
 *
 * Bending: This uses the binormal curvature discretization from the discrete elastic rods
 * formulation from computer graphics (https://www.cs.columbia.edu/cg/rods/), which infintely
 * penalizes 180-degree folds between adjacent elements.
 *
 * Torsion: This leverages the Kirchhoff-rod zero transverse shear assumption to express element
 * rotations in terms of the centerline nodal displacement DoFs and a single additional scalar twist
 * angle per element (grouped with the displacement DoFs of the element's first node, for
 * bookkeeping). To avoid robustness issues for large deformations, the scalar twist is applied
 * relative to a "parallel transport in time" rotation of the element's material frame from the
 * previous-step to current centerline orientation (cf. the discrete viscous threads formulation,
 * https://www.cs.columbia.edu/cg/threads/). The twist energy's discrete rate of change of
 * cross-section axes w.r.t. the axial coordinate also uses the same formula as binormal curvature,
 * to robustly block adjacent elements from twisting by more than 180 degrees relative to each
 * other.
 */

namespace mochi::fem {

int constexpr kNumRodFields = 4;
int constexpr kRodThetaDofOffset = kNumRodFields - 1;
int constexpr kNumRodStencilNodes = 3;
int constexpr kNumRodStencilDofs = kNumRodStencilNodes * kNumRodFields;

// Minimal rotation transforming n0 to n
MOCHI_FORCE_INLINE VMatrix3x3r ParallelTransportOperator(Vec4r const& n0, Vec4r const& n) {
  Vec4r const n0CrossN = Cross3(n0, n);
  real const n0DotN = Dot<3>(n0, n);
  return VDiagonalMatrix<3>(n0DotN) + Skew3(n0CrossN) +
      1_r / Max(1_r + n0DotN, std::numeric_limits<real>::min()) * Outer3(n0CrossN, n0CrossN);
}

// This assumes (without checking) that the input vectors are normalized. This is equivalent to the
// formula in terms of un-normalized vectors, except the product of magnitudes in the denominator
// has been simplified to 1.
MOCHI_FORCE_INLINE Vec4r IntegratedCurvatureBinormal(Vec4r const& e0Hat, Vec4r const& e1Hat) {
  // The denominator should always be positive if the assumption of unit vector inputs is met,
  // except in the case of exactly-opposite orientations, where it goes singular. It is regularized
  // here to avoid NaN or sign flips.
  real const onePlusDot = Max(1_r + Dot<3>(e0Hat, e1Hat), std::numeric_limits<real>::min());
  return (2_r / onePlusDot) * Cross3(e0Hat, e1Hat);
}

/// @brief Compute the deformed edge vector of a rod element, from the reference positions @p X0 and
/// @p X1 of its nodes and their displacements @p u0 and @p u1.
///
/// @details Frame axes have to stay orthogonal to their edge. So everything that transports or uses
/// them has to get the edge from here, because another formula would round it differently. This one
/// doesn't round the displaced positions, which would lose precision far from the origin.
template <class T>
[[nodiscard]] MOCHI_FORCE_INLINE T
ComputeRodElementEdge(T const& X0, T const& X1, T const& u0, T const& u1) {
  return (X1 - X0) + (u1 - u0);
}

namespace details {

// Avoid four scalar sine calls for small twist increments. On [-1/4, 1/4] the first
// omitted term of this series is at most (1/4)^13 / 13! < 2.4e-18.
MOCHI_FORCE_INLINE Vec4d TwistSin(Vec4d x) {
  if (!AllTrue(Abs(x) <= Vec4d{0.25})) {
    return Sin(x);
  }

  Vec4d const u = x * x;
  Vec4d const p = -1.0 / 5040.0 + u * (1.0 / 362880.0 - u * (1.0 / 39916800.0));
  return x + x * u * (-1.0 / 6.0 + u * (1.0 / 120.0 + u * p));
}

MOCHI_FORCE_INLINE double TwistSin(double x) {
  return Sin(x);
}

} // namespace details

// Parallel-transport one frame axis or four in parallel, then twist about the new edge.
// Apply both rotations as increments in double precision and round only the final axis.
template <class T>
MOCHI_FORCE_INLINE NdArray<T, 3> TransportFrameAxis(
    NdArray<T, 3> const& baseEdge,
    NdArray<T, 3> const& newEdge,
    T twist,
    NdArray<T, 3> const& frameAxis) {
  using D = std::conditional_t<IsSimd<T>, Vec4d, double>;
  using D3 = NdArray<D, 3>;
  D const guard{std::numeric_limits<double>::min()};
  auto const unit = [=](D3 const& edge) MOCHI_FORCE_INLINE_LAMBDA {
    // A reciprocal multiply can fuse into t0 - t1, moving even a resting frame.
    return edge / (Norm(edge) + guard);
  };
  auto const t0 = unit(StaticCast<D3>(baseEdge));
  auto const t1 = unit(StaticCast<D3>(newEdge));
  auto const axis = StaticCast<D3>(frameAxis);

  // Shortest-arc quaternion (t0 x t1, 1 + t0 . t1), evaluated as ((t0 - t1) x (t0 + t1), |t0 +
  // t1|²) / 2 to stay accurate near both zero and a half-turn. Exactly opposite tangents have no
  // unique turn; keep the axis before twisting.
  auto const sum = t0 + t1;
  auto const v = D{0.5} * Cross(t0 - t1, sum);
  D const w = 0.5 * NormSqr(sum);
  D const scale = D{2.0} / Max(NormSqr(v) + w * w, guard);
  auto const transported = axis + scale * Cross(v, w * axis + Cross(v, axis));

  // Rodrigues' formula, using 2 sin²(θ/2) to avoid cancellation in 1 - cos θ at small angles.
  auto const angle = StaticCast<D>(twist);
  auto const binormal = Cross(t1, transported);
  D const sinHalf = details::TwistSin(0.5 * angle);
  auto const twistDelta =
      details::TwistSin(angle) * binormal + (2.0 * sinHalf * sinHalf) * Cross(t1, binormal);
  return StaticCast<NdArray<T, 3>>(transported + twistDelta);
}

MOCHI_FORCE_INLINE Vec4r TransportFrameAxis(
    Vec4r const& baseEdge,
    Vec4r const& newEdge,
    real twist,
    Vec4r const& frameAxis) {
  return ToSimd(TransportFrameAxis(ToReal3(baseEdge), ToReal3(newEdge), twist, ToReal3(frameAxis)));
}

// Computes the actor-local material-frame rotation of a rod element with reference nodes X0
// and X1. elementDofs is [ux_0, uy_0, uz_0, theta_0, ux_1, uy_1, uz_1, theta_1]. frameAxis must
// be unit length and orthogonal to the nonzero deformed element tangent, with the current twist
// already incorporated.
// If outJacobian is non-null, it receives the 3x8 Jacobian of the actor-local spatial rotation
// increment omega, with dR = skew(omega) R. This is evaluated at zero incremental twist and
// includes motion of frameAxis with the DoFs, as in TransportFrameAxis: parallel transport for
// translations and rotation about the tangent for theta_0. frameAxis is not held fixed, and
// theta_1 does not affect this element's frame.
MOCHI_FORCE_INLINE void ComputeRodElementRotationLocal(
    Vec4r const& X0,
    Vec4r const& X1,
    Vec4r const& frameAxis,
    Span<real const> elementDofs,
    VMatrix3x3r& outRotation,
    NdArray<real, 3, 2 * kNumRodFields>* outJacobian) {
  MOCHI_ASSERT_VERBOSE(
      elementDofs.size() == 2 * kNumRodFields,
      "Expected the displacement/twist DoFs for these two nodes in order, i.e., "
      "[ux_0, uy_0, uz_0, theta_0, ux_1, uy_1, uz_1, theta_1]");

  Vec4r const e = ComputeRodElementEdge(
      X0, X1, Load<Vec4r>(&elementDofs[0]), Load<Vec4r>(&elementDofs[kNumRodFields]));
  // Match Normalize<3>'s divide-by-zero guard for collapsed elements.
  real const invLength = 1_r / (Sqrt(Dot<3>(e, e)) + std::numeric_limits<real>::min());
  Vec4r const eHat = invLength * e;
  Vec4r const b = Cross3(eHat, frameAxis);
  outRotation = Transpose3x3(VMatrix3x3r{eHat, frameAxis, b});
  if (outJacobian) {
    // Translations rotate the frame by parallel transport, omega = eHat x deHat = skew(eHat)
    // de/|e|; theta_0 rotates it about eHat; theta_1 does not affect it.
    VMatrix3x3r const jacTranslation = invLength * Skew3(eHat);
    auto jac = AsView<real, 3, 2 * kNumRodFields>(*outJacobian);
    jac.LeftCols<3>(3) = AsMatrixView(-jacTranslation);
    jac.Col(kRodThetaDofOffset) = AsColumnVectorView<3>(eHat);
    jac.MiddleCols<3>(kNumRodFields, 3) = AsMatrixView(jacTranslation);
    jac.Col(kNumRodFields + kRodThetaDofOffset).SetZero();
  }
}

// The frame [tangent | frameAxis | binormal] of a deformed rod element, where binormal = tangent x
// frameAxis, and its derivatives. The frame axis follows the tangent by infinitesimal parallel
// transport. A twist change moves it along the binormal, and the binormal along tangent x binormal.
// These are exact for any frame axis, including one that rounding has tilted toward the tangent.
struct RodElementFrameDifferential {
  Vec4r binormal;
  Vec4r tangentCrossBinormal;
  Vec4r tangentOverLength; // tangent / |edge|
  real tiltOverLength; // (tangent . frameAxis) / |edge|

  // Changes of the frame axis and the binormal for a change of the edge.
  [[nodiscard]] MOCHI_FORCE_INLINE Vec4r
  FrameAxisChange(Vec4r const& frameAxis, Vec4r const& edgeChange) const {
    return tiltOverLength * edgeChange - Dot<3>(frameAxis, edgeChange) * tangentOverLength;
  }
  [[nodiscard]] MOCHI_FORCE_INLINE Vec4r BinormalChange(Vec4r const& edgeChange) const {
    return -Dot<3>(binormal, edgeChange) * tangentOverLength;
  }
};

[[nodiscard]] MOCHI_FORCE_INLINE RodElementFrameDifferential
ComputeRodElementFrameDifferential(Vec4r const& deformedEdge, Vec4r const& currentFrameAxis) {
  // The smallest normal number keeps a collapsed element's tangent and derivatives zero instead of
  // non-finite.
  real const invLength = 1_r / (Norm<3>(deformedEdge) + std::numeric_limits<real>::min());
  Vec4r const tangent = invLength * deformedEdge;
  Vec4r const binormal = Cross3(tangent, currentFrameAxis);
  return {
      .binormal = binormal,
      .tangentCrossBinormal = Cross3(tangent, binormal),
      .tangentOverLength = invLength * tangent,
      .tiltOverLength = invLength * Dot<3>(tangent, currentFrameAxis)};
}

// Derivatives of a 3D vector with respect to the DoFs of a rod node, one per row.
using RodNodeJacobian = NdArray<real, kNumRodFields, 3>;

// The same matrix as three vectors of four values. Each vector starts with a diagonal entry.
using VRodNodeJacobian = NdArray<Vec4r, 3>;

// Derivatives of an element's frame axis and binormal with respect to the DoFs of its first node.
// The displacement of the second node has the opposite effect, and its twist has none.
struct alignas(Vec4r) RodElementFrameJacobian {
  RodNodeJacobian frameAxis;
  RodNodeJacobian binormal;
};

MOCHI_FORCE_INLINE void ComputeRodElementFrameJacobian(
    Vec4r const& deformedEdge,
    Vec4r const& currentFrameAxis,
    RodElementFrameJacobian& outJacobian) {
  auto const differential = ComputeRodElementFrameDifferential(deformedEdge, currentFrameAxis);
  // The negatives of FrameAxisChange and BinormalChange, because the edge starts at the first node.
  VMatrix3x3r const dFrameAxis = Outer3(currentFrameAxis, differential.tangentOverLength) -
      VDiagonalMatrix<3>(differential.tiltOverLength);
  VMatrix3x3r const dBinormal = Outer3(differential.binormal, differential.tangentOverLength);
  StoreMatrix(
      outJacobian.frameAxis,
      VMatrix4x3r{dFrameAxis[0], dFrameAxis[1], dFrameAxis[2], differential.binormal});
  StoreMatrix(
      outJacobian.binormal,
      VMatrix4x3r{dBinormal[0], dBinormal[1], dBinormal[2], differential.tangentCrossBinormal});
}

// Computes the derivatives of an embedded point's position with respect to the DoFs of the
// element's two nodes. The point has homogeneous coordinates in the frame [edge | frameAxis |
// binormal | midpoint], and the derivatives scale with them.
MOCHI_FORCE_INLINE void ComputeEmbeddedPointElementJacobian(
    Real4 const& point,
    RodElementFrameJacobian const& frameJacobian,
    VRodNodeJacobian& outNode0,
    VRodNodeJacobian& outNode1) {
  static_assert(kNumRodFields == 4 && kRodThetaDofOffset == 3);
  // Diagonal terms. The edge is x1 - x0, and each node moves the midpoint by half.
  Vec4r const edgeTerm{point[0], 0_r, 0_r, 0_r};
  Vec4r const midpointTerm{0.5_r * point[3], 0_r, 0_r, 0_r};
  Vec4r const diagonal0 = midpointTerm - edgeTerm;
  Vec4r const diagonal1 = midpointTerm + edgeTerm;
  for (int i = 0; i < 3; ++i) {
    Vec4r const frameTerm = point[1] * Load<Vec4r>(frameJacobian.frameAxis[0].data() + 4 * i) +
        point[2] * Load<Vec4r>(frameJacobian.binormal[0].data() + 4 * i);
    outNode0[i] = diagonal0 + frameTerm;
    outNode1[i] = diagonal1 - frameTerm;
  }
  outNode1[2] = Blend<0, 1, 1, 1>(outNode1[2], Vec4r{}); // Only the first node owns the twist.
}

// Convenience overload that computes the element differential geometry before evaluating the
// embedded-point Jacobian.
//
// Parameters:
//   X0, X1: Reference positions of the element nodes.
//   xi: Local coordinates [xi_t, xi_d, xi_b]. xi_t is a signed arc-length offset along the
//       stretched tangent; xi_d and xi_b are length-unit offsets along frame axis and binormal.
//   invReferenceLength: 1 / |X1 - X0|, used to scale xi_t for the deformed configuration.
//   currentFrameAxis: Current frame axis.
//   elementDofs: [ux0, uy0, uz0, theta0, ux1, uy1, uz1, theta1]. The twist DoFs are zero in the
//       stored pose because they are recentered each time step.
//   outJacobian: 3x8 Jacobian of embedded-point position with respect to the element DoFs.
inline void ComputeEmbeddedPointElementJacobian(
    Real3 const& X0,
    Real3 const& X1,
    Real3 const& xi,
    real invReferenceLength,
    Real3 const& currentFrameAxis,
    Span<real const> elementDofs,
    NdArray<real, 3, 2 * kNumRodFields>& outJacobian) {
  MOCHI_ASSERT_VERBOSE(
      elementDofs.size() == 2 * kNumRodFields,
      "Expected the displacement/twist DoFs for two nodes: [ux0, uy0, uz0, θ0, ux1, uy1, uz1, θ1]");

  Vec4r const edge = ComputeRodElementEdge(
      ToSimd(X0),
      ToSimd(X1),
      Load<Vec4r>(&elementDofs[0]),
      Load<Vec4r>(&elementDofs[kNumRodFields]));
  Real4 const point{xi[0] * invReferenceLength, xi[1], xi[2], 1_r};
  RodElementFrameJacobian frameJacobian MOCHI_NO_INIT;
  ComputeRodElementFrameJacobian(edge, ToSimd(currentFrameAxis), frameJacobian);
  NdArray<VRodNodeJacobian, 2> nodeJacobians MOCHI_NO_INIT;
  ComputeEmbeddedPointElementJacobian(point, frameJacobian, nodeJacobians[0], nodeJacobians[1]);
  NdArray<real, 2 * kNumRodFields, 3> dofRows MOCHI_NO_INIT;
  StoreMatrix<3, 4>(dofRows[0].data(), nodeJacobians[0]);
  StoreMatrix<3, 4>(dofRows[kNumRodFields].data(), nodeJacobians[1]);
  outJacobian = Transpose(dofRows);
}

/// @brief Element tag for gathering just the first node of a rod stencil.
struct RodNodeElement {
  static constexpr int kSpaceDim = 3;
  static constexpr int kNumDofs = 1;
};

/// @brief Compile-time element tag for the 3-node rod assembly stencil.
///
/// @details Used as the @p ElementT parameter for FEM assembly and batched rod vectors/matrices.
/// Each stencil node contributes @ref kNumRodFields fields through @ref ElOpFnType.
struct RodStencilElement {
  static constexpr int kSpaceDim = 3;
  static constexpr int kNumDofs = kNumRodStencilNodes; // 3
};

template <int kBatchSize>
using BatchRodVector = BatchElementVector<kBatchSize, RodStencilElement, kNumRodFields>;

template <int kBatchSize>
using BatchRodMatrix = BatchElementMatrix<kBatchSize, RodStencilElement, kNumRodFields>;

namespace details {

/// @brief Global node index of local stencil node @p localNode for a given element, read from the
/// flattened local-to-global map (so it supports periodic wrap-around and collapsed boundaries).
[[nodiscard]] MOCHI_FORCE_INLINE int
RodStencilNodeIndex(Span<int const> l2gFlat, int elementIndex, int localNode) {
  constexpr int kStride = kNumRodStencilNodes * kNumRodFields;
  return l2gFlat[elementIndex * kStride + localNode * kNumRodFields] / kNumRodFields;
}

} // namespace details

// ================================================================================================
// Rod element operations
// ================================================================================================

/// @brief Compute gravity work for a batch of rod stencils.
///
/// Only the displacement DoFs (first 3 of 4) of node 0 contribute, via the potential
/// -(u - u₀)·(m g) relative to the stage-start displacement u₀. Node 0 always exists, so no lane
/// masking is required. The caller discards padded-lane contributions during scatter.
///
/// @tparam kBatchSize Batch size.
/// @param[in] nodalMasses  Per-node lumped mass array [kg].
/// @param[in] disp  Batched stencil displacement vector (12 DoFs = 3 nodes × 4 fields).
/// @param[in] stageStartDisp  Stage-start DoFs of node 0. Only needed for the energy.
/// @param[in] nodeIndices  Global index of each stencil's first node, one per lane.
/// @param[out] outEnergy  If non-null, accumulates per-element energy.
/// @param[out] outRes  If non-null, accumulates per-element residual.
/// @param[in] gravity  Gravity vector [m/s²].
/// @return true if outputs were written.
template <int kBatchSize>
bool RodGravity(
    Span<real const> nodalMasses,
    BatchRodVector<kBatchSize> const& disp,
    Span<BatchReal<kBatchSize> const> stageStartDisp,
    NdArray<int, kBatchSize> const& nodeIndices,
    BatchDouble<kBatchSize>* outEnergy,
    BatchRodVector<kBatchSize>* outRes,
    Real3 gravity) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;

  bool const evalObj = (outEnergy != nullptr);
  bool const evalRes = (outRes != nullptr);
  if (!evalObj && !evalRes) {
    return false;
  }

  // Gather per-lane nodal mass for node 0 (always valid).
  alignas(alignof(V)) real staging[V::kSize]{};
  for (int b = 0; b < kBatchSize; ++b) {
    int const node0 = nodeIndices[b];
    MOCHI_ASSERT_VERBOSE(node0 >= 0 && node0 < isize(nodalMasses), "Node index out of range");
    staging[b] = nodalMasses[node0];
  }
  V const mass = Load<V>(staging);

  V const mgx = mass * V{gravity[0]};
  V const mgy = mass * V{gravity[1]};
  V const mgz = mass * V{gravity[2]};

  if (evalObj) {
    // Energy = -dot(u - u₀, m*g).
    *outEnergy -= StaticCast<Vd>(
        (disp[0] - stageStartDisp[0]) * mgx + (disp[1] - stageStartDisp[1]) * mgy +
        (disp[2] - stageStartDisp[2]) * mgz);
  }
  if (evalRes) {
    (*outRes)[0] -= mgx;
    (*outRes)[1] -= mgy;
    (*outRes)[2] -= mgz;
  }
  return true;
}

/// @brief Compute inertia work for a batch of rod stencils.
///
/// Applies lumped translational mass on the 3 displacement DoFs and rotational inertia on the twist
/// DoF of node 0. Node 0 always exists, so no lane masking is required; the caller discards
/// padded-lane contributions during scatter.
///
/// @tparam kBatchSize Batch size.
/// @param[in] nodalMasses  Per-node lumped mass array [kg].
/// @param[in] elementRotationalInertias  Per-element rotational inertia [kg·m²]. May be shorter
/// than the number of nodes (the last node of an open rod has no element); 0 is used for
/// out-of-range.
/// @param[in] disp  Batched stencil displacement vector.
/// @param[in] predTarget  Target for the 4 DoFs of node 0. Only needed for energy or residual.
/// @param[in] nodeIndices  Global index of each stencil's first node, one per lane.
/// @param[out] outEnergy  If non-null, accumulates per-element energy.
/// @param[out] outRes  If non-null, accumulates per-element residual.
/// @param[out] outDRes  If non-null, accumulates per-element stiffness.
/// @param[in] dtfi2  Inverse squared time step factor: 1/(Δt·α)².
/// @return true if outputs were written.
template <int kBatchSize>
bool RodInertia(
    Span<real const> nodalMasses,
    Span<real const> elementRotationalInertias,
    BatchRodVector<kBatchSize> const& disp,
    Span<BatchReal<kBatchSize> const> predTarget,
    NdArray<int, kBatchSize> const& nodeIndices,
    BatchDouble<kBatchSize>* outEnergy,
    BatchRodVector<kBatchSize>* outRes,
    BatchRodMatrix<kBatchSize>* outDRes,
    real dtfi2) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;

  bool const evalObj = (outEnergy != nullptr);
  bool const evalRes = (outRes != nullptr);
  bool const evalDRes = (outDRes != nullptr);
  if (!evalObj && !evalRes && !evalDRes) {
    return false;
  }

  // Gather per-lane nodal mass and rotational inertia for node 0.
  int const numRotInertias = isize(elementRotationalInertias);
  alignas(alignof(V)) real massStaging[V::kSize]{};
  alignas(alignof(V)) real rotStaging[V::kSize]{};
  for (int b = 0; b < kBatchSize; ++b) {
    int const node0 = nodeIndices[b];
    MOCHI_ASSERT_VERBOSE(node0 >= 0 && node0 < isize(nodalMasses), "Node index out of range");
    massStaging[b] = nodalMasses[node0];
    rotStaging[b] = (node0 < numRotInertias) ? elementRotationalInertias[node0] : 0_r;
  }
  V const dtfi2Mass = dtfi2 * Load<V>(massStaging);
  V const dtfi2Rot = dtfi2 * Load<V>(rotStaging);

  if (evalObj || evalRes) {
    // Acceleration at node 0: x - predTarget.
    NdArray<V, kNumRodFields> accel MOCHI_NO_INIT;
    for (int d = 0; d < kNumRodFields; ++d) {
      accel[d] = disp[d] - predTarget[d];
    }

    if (evalObj) {
      V const dispNormSqr = accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2];
      *outEnergy +=
          StaticCast<Vd>(0.5_r * (dtfi2Mass * dispNormSqr + dtfi2Rot * accel[3] * accel[3]));
    }
    if (evalRes) {
      (*outRes)[0] += dtfi2Mass * accel[0];
      (*outRes)[1] += dtfi2Mass * accel[1];
      (*outRes)[2] += dtfi2Mass * accel[2];
      (*outRes)[3] += dtfi2Rot * accel[3];
    }
  }

  if (evalDRes) {
    constexpr int kRowSize = kNumRodStencilDofs;
    (*outDRes)[0 * kRowSize + 0] += dtfi2Mass;
    (*outDRes)[1 * kRowSize + 1] += dtfi2Mass;
    (*outDRes)[2 * kRowSize + 2] += dtfi2Mass;
    (*outDRes)[3 * kRowSize + 3] += dtfi2Rot;
  }
  return true;
}

/// @brief Compute axial stress work for a batch of rod stencils.
///
/// Uses 1D Green–Lagrange strain with a reduced St. Venant–Kirchhoff model on the left element
/// (nodes 0 and 1) of each stencil, plus an optional collapse barrier. Node indices are read from
/// @p l2gFlat, so node 1 may be non-consecutive (periodic). A boundary stencil whose node 1
/// collapses onto node 0 is masked to zero.
///
/// @tparam kBatchSize Batch size.
/// @param[in] meshNodes  Reference node positions [m].
/// @param[in] disp  Batched stencil displacement vector.
/// @param[in] elementIndices  Stencil indices for each batch lane.
/// @param[in] l2gFlat  Flattened local-to-global map; node indices and the boundary mask are read
///   from it.
/// @param[out] outEnergy  If non-null, accumulates per-element energy.
/// @param[out] outRes  If non-null, accumulates per-element residual.
/// @param[out] outDRes  If non-null, accumulates per-element stiffness.
/// @param[in] axialStiffness  EA [N].
/// @param[in] axialCollapseBarrierStiffness  Stiffness k ≥ 0 [N] of the axial collapse barrier
///   k·⟨λ⁻² − 1⟩³ per unit reference length, with stretch λ; skipped when zero. Its stiffness uses
///   a PSD Gauss–Newton approximation, and it is excluded from stiffness damping. Below a stretch
///   of 2⁻⁸ in single precision (2⁻⁶⁴ in double), its energy continues linearly in λ² and its
///   stiffness saturates, to avoid overflow; the residual stays the exact derivative of the energy.
/// @param[in] projectPsd  If true, project the geometric stiffness to PSD.
/// @param[in] stiffnessDampingFactor  β/dt factor for stiffness damping (dimensionless). Unified
///   into the elastic response by scaling the material stiffness to (1+factor)·EA and using the
///   modified strain ε − (factor/(1+factor))·ε₀ (ε₀ = stage-start strain).
/// @param[in] stageStartDisp  Stage-start displacement stencil (required when
///   @p stiffnessDampingFactor > 0; may be null otherwise).
/// @return true if outputs were written.
template <int kBatchSize>
bool RodAxialStress(
    Span<Real3 const> meshNodes,
    BatchRodVector<kBatchSize> const& disp,
    NdArray<int, kBatchSize> const& elementIndices,
    Span<int const> l2gFlat,
    BatchDouble<kBatchSize>* outEnergy,
    BatchRodVector<kBatchSize>* outRes,
    BatchRodMatrix<kBatchSize>* outDRes,
    real axialStiffness,
    real axialCollapseBarrierStiffness,
    bool projectPsd,
    real stiffnessDampingFactor = 0_r,
    NdArray<BatchReal<kBatchSize>, kNumRodStencilDofs> const* stageStartDisp = nullptr);

/**************************************************************************************************
  Plasticity of rod bending and torsion (see resultant_plasticity.h), with the strain densities of
  @ref RodBendTwistStrains and the stiffness K = diag(EI₁, EI₂) for bending or K = GJ for torsion. A
  plastic mode keeps its plastic strain and accumulated plastic strain at the center node of each
  bend/twist stencil. The yield energy density is in [J/m], and the accumulated plastic strain in
  [√(J/m)].
*/

/// @brief Plasticity of the bending of a batch of rod stencils, with plastic strain (κ₁, κ₂) [1/m].
template <int kBatchSize>
using BatchRodBendingPlasticity = BatchPlasticity<kBatchSize, 2>;

/// @brief Plasticity of the torsion of a batch of rod stencils, with plastic strain τ [1/m].
template <int kBatchSize>
using BatchRodTorsionPlasticity = BatchPlasticity<kBatchSize, 1>;

/// @brief Diagonal stiffness K of the bending, (EI₁, EI₂), or the torsion, GJ, of a rod [N·m²].
template <int kBatchSize, int kDim>
struct RodStiffness {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  using V = BatchReal<kBatchSize>;

  NdArray<V, kDim> diagonal;

  /// zᵀKz.
  [[nodiscard]] MOCHI_FORCE_INLINE V NormSqr(NdArray<V, kDim> const& strain) const {
    return Dot(diagonal * strain, strain);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE NdArray<V, kDim> operator*(
      NdArray<V, kDim> const& strain) const {
    return diagonal * strain;
  }

  /// The vector m with K − n⊗n = m⊗m, for n = K·direction and |direction|_K = 1 (see
  /// @ref ModeResponse). It's the resultant of the unit strain that is orthogonal to @p direction.
  [[nodiscard]] MOCHI_FORCE_INLINE NdArray<V, 2> OrthogonalResultant(
      NdArray<V, 2> const& direction) const {
    // The product K₀·K₁ could overflow.
    V const scale = Sqrt(diagonal[0]) * Sqrt(diagonal[1]);
    return {scale * direction[1], -scale * direction[0]};
  }
};

/// @brief Gathers the plasticity of a batch of rod stencils from its per-node plastic state, at the
/// center node (local node 1) of each stencil.
///
/// @param[in] plasticStrain Plastic strains, @p kDim values per node.
/// @param[in] accumulatedPlasticStrain Accumulated plastic strains, one per node.
/// @param[in] elementIndices, l2gFlat Stencil indices and flattened local-to-global map, as in
///   @ref RodBendTwistStress.
template <int kBatchSize, int kDim>
[[nodiscard]] MOCHI_FORCE_INLINE BatchPlasticity<kBatchSize, kDim> GatherRodPlasticity(
    real yieldEnergyDensity,
    real postYieldStiffnessFraction,
    Span<real const> plasticStrain,
    Span<real const> accumulatedPlasticStrain,
    NdArray<int, kBatchSize> const& elementIndices,
    Span<int const> l2gFlat) {
  NdArray<int, kBatchSize> centerNodes MOCHI_NO_INIT;
  for (int b = 0; b < kBatchSize; ++b) {
    centerNodes[b] = details::RodStencilNodeIndex(l2gFlat, elementIndices[b], 1);
    MOCHI_ASSERT_VERBOSE(
        centerNodes[b] >= 0 && centerNodes[b] < isize(accumulatedPlasticStrain),
        "Node index out of range");
  }
  return GatherPlasticity<kBatchSize, kDim>(
      yieldEnergyDensity,
      postYieldStiffnessFraction,
      plasticStrain,
      accumulatedPlasticStrain,
      centerNodes);
}

/// @brief Computes the bending and the twist of the reference state of a rod stencil: the
/// components of its integrated curvature binormal in the material axes, and 2 tan(φ/2) for the
/// twist angle φ. All are dimensionless, and zero without a full 3-node stencil.
///
/// @param[in] meshNodes, l2gFlat  As in @ref RodBendTwistStress.
/// @param[in] referenceAxes  Reference per-edge material frame axes.
/// @param[in] elementIndex  Index of the stencil.
[[nodiscard]] Real3 ComputeRodReferenceBendTwist(
    Span<Real3 const> meshNodes,
    Span<Real3 const> referenceAxes,
    int elementIndex,
    Span<int const> l2gFlat);

/// @brief Bend/twist strain densities of a batch of rod stencils (see @ref BatchPlasticity).
template <int kBatchSize>
struct RodBendTwistStrains {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  /// Reference-subtracted curvature components (κ₁, κ₂) in the material axes [1/m].
  NdArray<BatchReal<kBatchSize>, 2> bending;
  /// Reference-subtracted twist per unit reference length τ [1/m].
  NdArray<BatchReal<kBatchSize>, 1> torsion;
  /// Mask of the lanes with a full 3-node stencil. The strains of other lanes are meaningless.
  BatchReal<kBatchSize> isActive;
};

/// @brief Computes the bend/twist strain densities of a batch of rod stencils, from the current
/// positions and frame axes, as @ref RodBendTwistStress evaluates them.
///
/// @param[in] meshNodes, frameAxes, referenceBendTwist, disp, elementIndices, l2gFlat As in
///   @ref RodBendTwistStress.
template <int kBatchSize>
[[nodiscard]] RodBendTwistStrains<kBatchSize> ComputeRodBendTwistStrains(
    Span<Real3 const> meshNodes,
    Span<Real3 const> frameAxes,
    Span<Real3 const> referenceBendTwist,
    BatchRodVector<kBatchSize> const& disp,
    NdArray<int, kBatchSize> const& elementIndices,
    Span<int const> l2gFlat);

/// @brief Radial return of the bending and torsion plasticity of a batch of rod stencils at the
/// displacement @p disp and frame axes @p frameAxes: advances the committed plastic state of each
/// non-null plasticity to the one that a step ending there reaches (see
/// @ref ReturnPlasticState). Lanes without a full 3-node stencil keep their state.
///
/// @param[in] meshNodes, frameAxes, referenceBendTwist, disp, elementIndices, l2gFlat,
///   flexuralStiffness, torsionalStiffness As in @ref RodBendTwistStress.
/// @param[in,out] bendingPlasticity, torsionPlasticity Plasticity to advance, or null.
template <int kBatchSize>
void ReturnRodPlasticity(
    Span<Real3 const> meshNodes,
    Span<Real3 const> frameAxes,
    Span<Real3 const> referenceBendTwist,
    BatchRodVector<kBatchSize> const& disp,
    NdArray<int, kBatchSize> const& elementIndices,
    Span<int const> l2gFlat,
    Real2 flexuralStiffness,
    real torsionalStiffness,
    BatchRodBendingPlasticity<kBatchSize>* bendingPlasticity,
    BatchRodTorsionPlasticity<kBatchSize>* torsionPlasticity);

/// @brief Compute bending + torsion stress work for a batch of rod stencils.
///
/// Uses discrete-elastic-rod binormal bending plus torsion, using the current per-edge material
/// frame axes @p frameAxes and linearizing the twist about angle 0. The per-step
/// parallel-transport-in-time frame update is performed externally by the caller. Requires a full
/// 3-node stencil; a boundary stencil whose padded map collapses two of the three nodes is masked
/// to zero.
///
/// Precondition: the frame axes of each state must be unit vectors orthogonal to its edges (see
/// @ref ComputeRodElementEdge).
///
/// @tparam kBatchSize Batch size.
/// @param[in] meshNodes  Reference node positions [m].
/// @param[in] frameAxes  Current per-edge material frame axes (axis of edge e stored at node e).
/// @param[in] referenceBendTwist  Result of @ref ComputeRodReferenceBendTwist for each stencil.
/// @param[in] disp  Batched stencil displacement vector.
/// @param[in] elementIndices  Stencil indices for each batch lane.
/// @param[in] l2gFlat  Flattened local-to-global map; node indices and the boundary mask are read
///   from it.
/// @param[out] outEnergy  If non-null, accumulates per-element energy.
/// @param[out] outRes  If non-null, accumulates per-element residual.
/// @param[in,out] outDRes  If non-null, accumulates per-element stiffness. Must be symmetric.
/// @param[in] flexuralStiffness  Bending stiffness {EI1, EI2} [N·m²].
/// @param[in] torsionalStiffness  Torsional stiffness GJ [N·m²].
/// @param[in] stiffnessDampingFactor  β/dt factor for stiffness damping (dimensionless). Unified
///   into the elastic response by scaling each material stiffness to (1+factor)·k and using the
///   modified strains ε − (factor/(1+factor))·ε₀ (ε₀ = stage-start strain). In plastic modes, it
///   damps only the elastic strain (see resultant_plasticity.h).
/// @param[in] stageStartDisp  Stage-start displacement stencil (required when
///   @p stiffnessDampingFactor > 0; may be null otherwise).
/// @param[in] stageStartFrameAxes  Stage-start per-edge frame axes (required when
///   @p stiffnessDampingFactor > 0; may be empty otherwise).
/// @param[in] bendingPlasticity, torsionPlasticity  If non-null, the mode is plastic, with the
///   incremental potential of a step from its committed plastic state (see
///   @ref BatchPlasticity).
/// @param[out] outBendTwist  Current bending and twist, valid only for full 3-node stencils.
///   If requested, @p referenceBendTwist may be empty and the other outputs and both plasticity
///   pointers must be null.
/// @return true if outputs were written.
template <int kBatchSize>
bool RodBendTwistStress(
    Span<Real3 const> meshNodes,
    Span<Real3 const> frameAxes,
    Span<Real3 const> referenceBendTwist,
    BatchRodVector<kBatchSize> const& disp,
    NdArray<int, kBatchSize> const& elementIndices,
    Span<int const> l2gFlat,
    BatchDouble<kBatchSize>* outEnergy,
    BatchRodVector<kBatchSize>* outRes,
    BatchRodMatrix<kBatchSize>* outDRes,
    Real2 flexuralStiffness,
    real torsionalStiffness,
    real stiffnessDampingFactor = 0_r,
    NdArray<BatchReal<kBatchSize>, kNumRodStencilDofs> const* stageStartDisp = nullptr,
    Span<Real3 const> stageStartFrameAxes = {},
    BatchRodBendingPlasticity<kBatchSize> const* bendingPlasticity = nullptr,
    BatchRodTorsionPlasticity<kBatchSize> const* torsionPlasticity = nullptr,
    BatchReal3<kBatchSize>* outBendTwist = nullptr);

} // namespace mochi::fem
