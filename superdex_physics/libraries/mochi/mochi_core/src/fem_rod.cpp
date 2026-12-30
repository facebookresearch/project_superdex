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

#include <mochi_core/element_operations/fem_rod.h>

#include <mochi_core/materials/material_params_utils.h>
#include <mochi_core/utils/batch_config.h>
#include <mochi_core/utils/batch_gather.h>

#include <array>

namespace mochi::fem {

// Smallest squared stretch λ² at which the axial collapse barrier is evaluated exactly: λ₀ = 2⁻⁸ in
// single precision (2⁻⁶⁴ in double). Below it, the barrier continues linearly in λ², which keeps
// its residual and tangent finite, far from overflow.
static real constexpr kAxialCollapseBarrierMinStretchSq =
    MOCHI_USE_DOUBLE_PRECISION ? 0x1p-128_r : 0x1p-16_r;

/// @brief Compute the deformed edge between the nodes @p node and @p node + 1 of a stencil, from
/// their reference positions @p X0 and @p X1 and the displacements @p u of the stencil.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BatchReal3<kBatchSize> ComputeStencilEdge(
    BatchReal3<kBatchSize> const& X0,
    BatchReal3<kBatchSize> const& X1,
    BatchRodVector<kBatchSize> const& u,
    int node) {
  int const i0 = node * kNumRodFields, i1 = i0 + kNumRodFields;
  return ComputeRodElementEdge(
      X0,
      X1,
      BatchReal3<kBatchSize>{u[i0], u[i0 + 1], u[i0 + 2]},
      BatchReal3<kBatchSize>{u[i1], u[i1 + 1], u[i1 + 2]});
}

/// @brief Scatter one symmetric component (kI0, kJ0) of the 3x3 axial tangent into the stencil.
///
/// @details Since dx = x1 - x0, each component contributes with the sign pattern [+,-;-,+] across
/// the two node blocks. Off-diagonal components (kI0 != kJ0) also write the mirrored transpose
/// entries.
template <int kI0, int kJ0, class V>
static MOCHI_FORCE_INLINE void ScatterRodAxialTangentComponent(
    V const& value,
    NdArray<V, kNumRodStencilDofs * kNumRodStencilDofs>& outDRes) {
  static_assert(
      0 <= kI0 && kI0 <= kJ0 && kJ0 < RodStencilElement::kSpaceDim,
      "Component indices must address the upper triangle of a symmetric 3x3 tensor.");
  constexpr int kRow = kNumRodStencilDofs;
  constexpr int kI1 = kI0 + kNumRodFields;
  constexpr int kJ1 = kJ0 + kNumRodFields;
  outDRes[kI0 * kRow + kJ0] += value;
  outDRes[kI0 * kRow + kJ1] -= value;
  outDRes[kI1 * kRow + kJ0] -= value;
  outDRes[kI1 * kRow + kJ1] += value;
  if constexpr (kI0 != kJ0) {
    outDRes[kJ0 * kRow + kI0] += value;
    outDRes[kJ0 * kRow + kI1] -= value;
    outDRes[kJ1 * kRow + kI0] -= value;
    outDRes[kJ1 * kRow + kI1] += value;
  }
}

/// @brief Axial collapse barrier ψ = k·⟨λ⁻² − 1⟩³ per unit reference length, at u = λ².
///
/// @details With p = ⟨1 − u⟩, ψ = k·p³/u³ and ψ' = −3k·p²/u⁴ diverge at collapse. Below
/// u₀ = @ref kAxialCollapseBarrierMinStretchSq, ψ continues along its tangent line in u: with
/// ū = max(u, u₀) and p̄ = ⟨1 − ū⟩, ψ = k·(p̄³/ū³ + 3p̄²(ū − u)/ū⁴). So ψ'(ū) is its exact derivative
/// everywhere. The tangent is the PSD Gauss–Newton approximation in g = λ⁻² − 1, 6k·g·∇g⊗∇g, whose
/// coefficient of q⊗q/L is held at its value at u₀ below u₀.
///
/// @return {ψ, 2ψ', 24k·p̄/ū⁵}: the energy density and the coefficients that the barrier adds to the
/// axial stress (of q) and modulus (of q⊗q/L) for an element with u = |q|².
template <class V>
[[nodiscard]] static MOCHI_FORCE_INLINE std::array<V, 3> AxialCollapseBarrier(V u, V k) {
  V const uBar = Max(u, V{kAxialCollapseBarrierMinStretchSq});
  V const invUBar = V{1} / uBar;
  V const pBar = Max(V{1} - uBar, V{0});
  V const kP2InvU4 = k * Sqr(pBar * Sqr(invUBar));
  return {
      kP2InvU4 * (pBar * uBar + V{3} * (uBar - u)),
      V{-6} * kP2InvU4,
      V{24} * k * pBar * Sqr(Sqr(invUBar)) * invUBar};
}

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
    real stiffnessDampingFactor,
    NdArray<BatchReal<kBatchSize>, kNumRodStencilDofs> const* stageStartDisp) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  constexpr auto kSpaceDim = RodStencilElement::kSpaceDim;

  bool const evalObj = (outEnergy != nullptr);
  bool const evalRes = (outRes != nullptr);
  bool const evalDRes = (outDRes != nullptr);
  if (!evalObj && !evalRes && !evalDRes) {
    return false;
  }

  bool const hasDamping = (stiffnessDampingFactor > 0_r) && (stageStartDisp != nullptr);
  MOCHI_ASSERT_VERBOSE(
      stiffnessDampingFactor == 0_r || stageStartDisp != nullptr,
      "Nonzero stiffnessDampingFactor requires stageStartDisp.");

  // Per-lane stencil node indices (read from the L2G map so node 1 can wrap for periodic rods).
  // A 1-node boundary stencil has node 1 collapsed onto node 0; mask those lanes to zero.
  alignas(alignof(V)) real staging[V::kSize]{};
  NdArray<int, kBatchSize> node0Idx MOCHI_NO_INIT;
  NdArray<int, kBatchSize> node1Idx MOCHI_NO_INIT;
  for (int b = 0; b < kBatchSize; ++b) {
    node0Idx[b] = details::RodStencilNodeIndex(l2gFlat, elementIndices[b], 0);
    node1Idx[b] = details::RodStencilNodeIndex(l2gFlat, elementIndices[b], 1);
    staging[b] = (node0Idx[b] != node1Idx[b]) ? 1_r : 0_r;
  }
  V const isActive = (Load<V>(staging) > V{0});
  if (!AnyTrue(isActive)) MOCHI_UNLIKELY {
    return false;
  }

  V3 const X0 = GatherReal3<kBatchSize>(meshNodes, node0Idx);
  V3 const X1 = GatherReal3<kBatchSize>(meshNodes, node1Idx);

  V3 const dX = X1 - X0;
  V3 const dx = ComputeStencilEdge<kBatchSize>(X0, X1, disp, 0);

  // Use q = dx/L for Green strain. The clamp keeps division defined in collapsed lanes; inactive
  // products may still overflow and are masked before contributing to outputs.
  V const L = Max(Norm(dX), V{std::numeric_limits<real>::min()});
  V const invL = V{1} / L;
  V3 q MOCHI_NO_INIT;
  for (int i = 0; i < kSpaceDim; ++i) {
    q[i] = Select(isActive, invL * dx[i], V{0});
  }
  V const stretchSq = NormSqr(q);
  V const strain = V{0.5_r} * (stretchSq - V{1});

  // Stiffness damping unified into the elastic formulas: scale the material stiffness by
  // (1 + factor) and use a modified strain ε̃ = ε − (factor/(1+factor))·ε₀ (ε₀ = stage-start
  // strain). Feeding (effEA, effStrain) through the standard undamped quadratic reproduces the
  // damped stress σ = EA·[ε + factor·(ε − ε₀)] and its exact tangent, since the SVK response is
  // linear in strain. When damping is off, effEA = EA and effStrain = strain.
  real const effFactor = hasDamping ? stiffnessDampingFactor : 0_r;
  V const effEA{(1_r + effFactor) * axialStiffness};
  real const ssWeight = effFactor > 0_r ? effFactor / (1_r + effFactor) : 0_r;

  V strainSs = V{0};
  if (hasDamping) {
    V3 const dxSs = ComputeStencilEdge<kBatchSize>(X0, X1, *stageStartDisp, 0);
    V3 qSs MOCHI_NO_INIT;
    for (int i = 0; i < kSpaceDim; ++i) {
      qSs[i] = Select(isActive, invL * dxSs[i], V{0});
    }
    strainSs = V{0.5_r} * (NormSqr(qSs) - V{1});
  }
  V const effStrain = strain - V{ssWeight} * strainSs;
  V const effStress = effEA * effStrain;

  // Coefficients of q in the residual and of q⊗q/L in the material tangent. The collapse barrier's
  // Gauss–Newton tangent has no geometric term, so the geometric coefficient stays effStress/L.
  V stress = effStress;
  V modulus = effEA;
  if (axialCollapseBarrierStiffness > 0_r) {
    // Evaluated at the plain strain with unscaled stiffness, so stiffness damping remains based on
    // EA alone. Inactive lanes are evaluated at rest, where the barrier vanishes.
    V const u = Select(isActive, stretchSq, V{1});
    if (AnyTrue<kBatchSize>(u < V{1})) {
      auto const [energyDensity, barrierStress, barrierModulus] =
          AxialCollapseBarrier(u, V{axialCollapseBarrierStiffness});
      if (evalObj) {
        *outEnergy += StaticCast<Vd>(energyDensity * L);
      }
      stress += barrierStress;
      modulus += barrierModulus;
    }
  }

  if (evalObj) {
    // Standard quadratic in the modified strain; equals the elastic + dissipation potential up to
    // an x-independent constant (ε₀ is fixed within a stage), which is immaterial to the solver.
    *outEnergy += StaticCast<Vd>(Select(isActive, V{0.5_r} * effStress * effStrain * L, V{0}));
  }

  if (evalRes) {
    // q is exactly zero in inactive lanes, so the residual contribution vanishes there.
    for (int i = 0; i < kSpaceDim; ++i) {
      V const resComponent = stress * q[i];
      (*outRes)[i] -= resComponent;
      (*outRes)[kNumRodFields + i] += resComponent;
    }
  }

  if (evalDRes) {
    V const materialCoeff = Select(isActive, modulus * invL, V{0});
    V geometricCoeff = effStress * invL;
    if (projectPsd) {
      V const eps{materials::kMinProjectedEigenvalue};
      // The geometric tangent is geometricCoeff * I, so its PSD projection reduces to flooring its
      // repeated eigenvalue at eps. Written as a comparison rather than Max(geometricCoeff, eps)
      // since Max has undefined NaN behavior, so it would silently swallow NaNs in active lanes.
      // Inactive lanes are masked below.
      geometricCoeff = Select(geometricCoeff < eps, eps, geometricCoeff);
    }
    geometricCoeff = Select(isActive, geometricCoeff, V{0});

    // Symmetric 3x3 tangent: material outer(q, q) plus the isotropic geometric term.
    V3 const materialTimesQ = materialCoeff * q;
    ScatterRodAxialTangentComponent<0, 0>(materialTimesQ[0] * q[0] + geometricCoeff, *outDRes);
    ScatterRodAxialTangentComponent<1, 1>(materialTimesQ[1] * q[1] + geometricCoeff, *outDRes);
    ScatterRodAxialTangentComponent<2, 2>(materialTimesQ[2] * q[2] + geometricCoeff, *outDRes);
    ScatterRodAxialTangentComponent<0, 1>(materialTimesQ[0] * q[1], *outDRes);
    ScatterRodAxialTangentComponent<0, 2>(materialTimesQ[0] * q[2], *outDRes);
    ScatterRodAxialTangentComponent<1, 2>(materialTimesQ[1] * q[2], *outDRes);
  }

  return true;
}

namespace {
/// @brief Bending and twist between two consecutive edges.
template <class V>
struct BendTwist {
  using V3 = NdArray<V, 3>;

  V3 t0, t1; ///< Unit tangents of the edges.
  V3 q; ///< 2 (t₀ + t₁) / |t₀ + t₁|².
  V3 k; ///< Curvature binormal 2 t₀ × q.
  V3 a, b; ///< Averaged directors at edge 0.
  V invLength0, invLength1; ///< Reciprocal lengths of the edges.
  V length; ///< Mean length of the edges.
  V curvatureA, curvatureB; ///< k · a and k · b.
  V twist; ///< 2 tan(φ/2) for the twist angle φ.
};
} // namespace

/// @brief Compute the bending and the twist between two consecutive edges.
///
/// @details The curvature binormal of the unit tangents t₀ and t₁ is k = 2 t₀ × t₁ / (1 + t₀ · t₁).
/// A minimum rotation between the tangents turns about k, so it keeps the components along k.
/// Hence, the directors can be averaged at edge 0 instead of at the averaged tangent, with the same
/// result.
///
/// @param[in] e0, e1  Edges from the first to the second node, and from the second to the third.
/// @param[in] a0, a1  First directors of the edges, which are unit vectors orthogonal to them.
template <class V>
[[nodiscard]] static MOCHI_FORCE_INLINE BendTwist<V> ComputeBendTwist(
    NdArray<V, 3> const& e0,
    NdArray<V, 3> const& e1,
    NdArray<V, 3> const& a0,
    NdArray<V, 3> const& a1) {
  using V3 = NdArray<V, 3>;
  V const half{0.5_r}, one{1_r}, two{2_r}, tiny{std::numeric_limits<real>::min()};

  // The reciprocal length of a collapsed edge is zero, so it gets no force instead of an infinite
  // one.
  V const lengthSqr0 = NormSqr(e0), lengthSqr1 = NormSqr(e1);
  V const length0 = Sqrt(lengthSqr0), length1 = Sqrt(lengthSqr1);
  V const invLength0 = length0 / (lengthSqr0 + tiny), invLength1 = length1 / (lengthSqr1 + tiny);
  V3 const t0 = invLength0 * e0, t1 = invLength1 * e1;

  // Sums and differences of the tangents stay accurate for both straight edges and folds, unlike
  // t₀ × t₁ and 1 + t₀ · t₁.
  V3 const tSum = t0 + t1;
  V3 const q = (two / (NormSqr(tSum) + tiny)) * tSum;
  V3 const k = Cross(q, t1 - t0);

  // Transport the second director to edge 0, and average it there with the first one. Adding and
  // subtracting the directors before the correction avoids rounding the transported director. That
  // would twist a straight rod that rotates.
  V3 const correction = Dot(a1, q) * tSum;
  V3 const aDiff = (a1 - a0) - correction;
  V3 const aSum = (a1 + a0) - correction;
  V const invASumNorm = one / (Norm(aSum) + tiny);
  V3 const a = invASumNorm * aSum;
  V3 const b = Cross(t0, a);

  // The twist diverges at half a turn. The product with 2 goes last because it's exact, so fusing
  // it with a subtraction doesn't change the result (see BendTwistStrainDensities).
  V const twist = two * (invASumNorm * Dot(b, aDiff));
  V const length = half * (length0 + length1);
  return {t0, t1, q, k, a, b, invLength0, invLength1, length, Dot(k, a), Dot(k, b), twist};
}

/// @brief Add the residual Gᵀf, for the gradients G of the scaled strains L̄²κ₁, L̄²κ₂ and L̄τ, with
/// the reference mean length L̄, and the derivatives f of the energy with respect to them,
/// @p forces.
///
/// @details Expanding the product takes fewer operations than computing @ref BendTwistGradients.
template <class V>
static MOCHI_FORCE_INLINE void AddBendTwistResidual(
    BendTwist<V> const& s,
    NdArray<V, 3> const& forces,
    NdArray<V, kNumRodStencilDofs>& outRes) {
  V const half{0.5_r}, one{1_r};
  // The curvatures are proportional to the mean length of the edges, which causes a tension.
  V const tension = half * (forces[0] * s.curvatureA + forces[1] * s.curvatureB);
  V const torque = forces[2] * (one + Sqr(half * s.twist));
  for (int i = 0; i < 3; ++i) {
    // Parts with equal and with opposite signs on the two edges.
    V const even = half * torque * s.k[i] - s.length * tension * s.q[i];
    V const odd = s.length * (tension * s.t0[i] + forces[0] * s.b[i] - forces[1] * s.a[i]);
    V const force0 = tension * s.t0[i] + s.invLength0 * (even + odd);
    V const force1 = tension * s.t1[i] + s.invLength1 * (even - odd);
    outRes[i] -= force0;
    outRes[kNumRodFields + i] += force0 - force1;
    outRes[2 * kNumRodFields + i] += force1;
  }
  // Twisting an edge turns the averaged directors by half of its angle.
  V const turn = half * s.length * (forces[0] * s.curvatureB - forces[1] * s.curvatureA);
  outRes[kRodThetaDofOffset] += turn - torque;
  outRes[kNumRodFields + kRodThetaDofOffset] += turn + torque;
}

/// @brief Gradients G of the strains with respect to the DoFs of the stencil, as [DoF][strain]. The
/// twist of the last node belongs to another edge, so it's not included.
///
/// @details Both k and φ depend on q: k = 2 t₀ × q, and a small rotation ω of one frame relative to
/// the other changes φ by q · ω. The gradients follow from:
///   ∂(k · a)/∂e₀ =  (b + (k · a) (t₀ - q) / 2) / |e₀|,    ∂φ/∂e₀ = k / (2 |e₀|),
///   ∂(k · a)/∂e₁ = -(b + (k · a) (t₀ + q) / 2) / |e₁|,    ∂φ/∂e₁ = k / (2 |e₁|).
/// Those of k · b replace a and b with b and -a.
template <class V>
[[nodiscard]] static MOCHI_FORCE_INLINE NdArray<V, kNumRodStencilDofs - 1, 3> BendTwistGradients(
    BendTwist<V> const& s) {
  using V3 = NdArray<V, 3>;
  V const half{0.5_r};
  V const halfA = half * s.curvatureA, halfB = half * s.curvatureB;
  V const scale0 = s.length * s.invLength0, scale1 = s.length * s.invLength1;
  V const dTwist = V{1_r} + Sqr(half * s.twist);
  V const dTwist0 = half * dTwist * s.invLength0, dTwist1 = half * dTwist * s.invLength1;
  NdArray<V, kNumRodStencilDofs - 1, 3> gradients MOCHI_NO_INIT;
  for (int i = 0; i < 3; ++i) {
    // Changes of the binormal and of the mean length, relative to the curvatures.
    V const growth0 = scale0 * (s.t0[i] - s.q[i]) + s.t0[i];
    V const growth1 = s.t1[i] - scale1 * (s.t0[i] + s.q[i]);
    V3 const dEdge0 = {
        halfA * growth0 + scale0 * s.b[i], halfB * growth0 - scale0 * s.a[i], dTwist0 * s.k[i]};
    V3 const dEdge1 = {
        halfA * growth1 - scale1 * s.b[i], halfB * growth1 + scale1 * s.a[i], dTwist1 * s.k[i]};
    gradients[i] = -dEdge0;
    gradients[kNumRodFields + i] = dEdge0 - dEdge1;
    gradients[2 * kNumRodFields + i] = dEdge1;
  }
  // Twisting an edge turns the averaged directors by half of its angle.
  V const dA = s.length * halfB, dB = -s.length * halfA;
  gradients[kRodThetaDofOffset] = V3{dA, dB, -dTwist};
  gradients[kNumRodFields + kRodThetaDofOffset] = V3{dA, dB, dTwist};
  return gradients;
}

/// @brief Add the tangent GᵀDG, for the @p gradients G of some strains, as [DoF][strain], and their
/// diagonal @p stiffness D.
///
/// @details All entries multiply the same gradients, so the tangent is PSD up to the rounding of
/// its entries. Computing the products for the two edges first would take fewer operations. But the
/// middle node would need their differences, which nearly cancel for two similar edges. That could
/// make the tangent indefinite.
template <class V, size_t kNumStrains>
static MOCHI_FORCE_INLINE void AddBendTwistDResidual(
    NdArray<V, kNumRodStencilDofs - 1, kNumStrains> const& gradients,
    NdArray<V, kNumStrains> const& stiffness,
    NdArray<V, kNumRodStencilDofs * kNumRodStencilDofs>& outDRes) {
  for (int i = 0; i < kNumRodStencilDofs - 1; ++i) {
    auto const applied = stiffness * gradients[i];
    outDRes[i * kNumRodStencilDofs + i] += Dot(applied, gradients[i]);
    for (int j = i + 1; j < kNumRodStencilDofs - 1; ++j) {
      // outDRes is symmetric, so both entries get the same sum.
      V const sum = outDRes[i * kNumRodStencilDofs + j] + Dot(applied, gradients[j]);
      outDRes[i * kNumRodStencilDofs + j] = sum;
      outDRes[j * kNumRodStencilDofs + i] = sum;
    }
  }
}

namespace {
/// @brief Indices of a batch of bend/twist stencils.
///
/// @details Edges are indexed by their first node. Padded stencils, at the end of an open rod,
/// repeat a node and are inactive. Their edges can be out of bounds, so they're clamped.
template <int kBatchSize>
struct BendTwistIndices {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  NdArray<int, kNumRodStencilNodes, kBatchSize> nodes;
  NdArray<int, kNumRodStencilNodes - 1, kBatchSize> edges;
};

/// @brief Reference geometry of a batch of bend/twist stencils.
///
/// @note The indices are in a separate struct for performance.
template <int kBatchSize>
struct BendTwistStencils {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  BatchReal<kBatchSize> isActive;
  NdArray<BatchReal3<kBatchSize>, kNumRodStencilNodes> X;

  /// Mean length L̄ of the two edges and its reciprocal. Both are 0 in inactive stencils.
  BatchReal<kBatchSize> length;
  BatchReal<kBatchSize> invLength;
};
} // namespace

template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BendTwistIndices<kBatchSize> GetBendTwistIndices(
    NdArray<int, kBatchSize> const& elementIndices,
    Span<int const> l2gFlat,
    int numEdges) {
  BendTwistIndices<kBatchSize> out MOCHI_NO_INIT;
  for (int b = 0; b < kBatchSize; ++b) {
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      out.nodes[n][b] = details::RodStencilNodeIndex(l2gFlat, elementIndices[b], n);
    }
    for (int e = 0; e < kNumRodStencilNodes - 1; ++e) {
      out.edges[e][b] = Min(out.nodes[e][b], numEdges - 1);
    }
  }
  return out;
}

template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BendTwistStencils<kBatchSize> GatherBendTwistStencils(
    Span<Real3 const> meshNodes,
    BendTwistIndices<kBatchSize> const& indices) {
  using V = BatchReal<kBatchSize>;
  auto const& nodes = indices.nodes;
  BendTwistStencils<kBatchSize> out MOCHI_NO_INIT;
  alignas(alignof(V)) real staging[V::kSize]{};
  for (int b = 0; b < kBatchSize; ++b) {
    bool const distinct =
        nodes[0][b] != nodes[1][b] && nodes[1][b] != nodes[2][b] && nodes[0][b] != nodes[2][b];
    MOCHI_ASSERT_VERBOSE(
        !distinct || (indices.edges[0][b] == nodes[0][b] && indices.edges[1][b] == nodes[1][b]),
        "Missing frame axes.");
    staging[b] = distinct ? 1_r : 0_r;
  }
  out.isActive = (Load<V>(staging) > V{0});
  for (int n = 0; n < kNumRodStencilNodes; ++n) {
    out.X[n] = GatherReal3<kBatchSize>(meshNodes, nodes[n]);
  }
  V const length = V{0.5_r} * (Norm(out.X[1] - out.X[0]) + Norm(out.X[2] - out.X[1]));
  out.length = Select(out.isActive, length, V{0});
  V const tiny{std::numeric_limits<real>::min()};
  out.invLength = Select(out.isActive, V{1} / (length + tiny), V{0});
  return out;
}

/// @brief @ref ComputeBendTwist of the stencils displaced by @p u, with the directors @p axes.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BendTwist<BatchReal<kBatchSize>> DisplacedBendTwist(
    BendTwistStencils<kBatchSize> const& stencils,
    BendTwistIndices<kBatchSize> const& indices,
    BatchRodVector<kBatchSize> const& u,
    Span<Real3 const> axes) {
  return ComputeBendTwist(
      ComputeStencilEdge<kBatchSize>(stencils.X[0], stencils.X[1], u, 0),
      ComputeStencilEdge<kBatchSize>(stencils.X[1], stencils.X[2], u, 1),
      GatherReal3<kBatchSize>(axes, indices.edges[0]),
      GatherReal3<kBatchSize>(axes, indices.edges[1]));
}

/// @brief Strains of the state @p s per unit reference length, relative to the reference bending
/// and twist @p ref.
///
/// @details No sum has two products. Otherwise, compilers could fuse a different one wherever this
/// function is inlined, and round the strains of equal states differently. Damping would then act
/// without motion, and right after a plastic return, the tangent could be that of further yielding
/// instead of unloading.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE RodBendTwistStrains<kBatchSize> BendTwistStrainDensities(
    BendTwistStencils<kBatchSize> const& stencils,
    BendTwist<BatchReal<kBatchSize>> const& s,
    BatchReal3<kBatchSize> const& ref) {
  // With the mean lengths L and L̄, (L k − L̄ k̄) / L̄² = (k − k̄ + stretch k) / L̄.
  auto const& invLength = stencils.invLength;
  auto const stretch = invLength * (s.length - stencils.length);
  return {
      .bending =
          {invLength * ((s.curvatureA - ref[0]) + stretch * s.curvatureA),
           invLength * ((s.curvatureB - ref[1]) + stretch * s.curvatureB)},
      .torsion = {invLength * (s.twist - ref[2])},
      .isActive = stencils.isActive};
}

Real3 ComputeRodReferenceBendTwist(
    Span<Real3 const> meshNodes,
    Span<Real3 const> referenceAxes,
    int elementIndex,
    Span<int const> l2gFlat) {
  constexpr int kBatchSize = kDefaultFemBatchSize;
  NdArray<int, kBatchSize> elementIndices MOCHI_NO_INIT;
  for (int& index : elementIndices) {
    index = elementIndex;
  }
  // Use the actor's kernel and batch size to minimize rounding differences between the reference
  // and current bending and twist at rest.
  BatchReal3<kBatchSize> out{};
  RodBendTwistStress<kBatchSize>(
      meshNodes,
      referenceAxes,
      /*referenceBendTwist*/ {},
      /*disp*/ {},
      elementIndices,
      l2gFlat,
      /*outEnergy*/ nullptr,
      /*outRes*/ nullptr,
      /*outDRes*/ nullptr,
      /*flexuralStiffness*/ {},
      /*torsionalStiffness*/ 0_r,
      /*stiffnessDampingFactor*/ 0_r,
      /*stageStartDisp*/ nullptr,
      /*stageStartFrameAxes*/ {},
      /*bendingPlasticity*/ nullptr,
      /*torsionPlasticity*/ nullptr,
      &out);
  return {out[0][0], out[1][0], out[2][0]};
}

template <int kBatchSize>
RodBendTwistStrains<kBatchSize> ComputeRodBendTwistStrains(
    Span<Real3 const> meshNodes,
    Span<Real3 const> frameAxes,
    Span<Real3 const> referenceBendTwist,
    BatchRodVector<kBatchSize> const& disp,
    NdArray<int, kBatchSize> const& elementIndices,
    Span<int const> l2gFlat) {
  auto const indices = GetBendTwistIndices<kBatchSize>(elementIndices, l2gFlat, isize(frameAxes));
  auto const stencils = GatherBendTwistStencils<kBatchSize>(meshNodes, indices);
  // Without an active lane, the axis arrays may be empty.
  if (!AnyTrue(stencils.isActive)) MOCHI_UNLIKELY {
    return {.bending = {}, .torsion = {}, .isActive = stencils.isActive};
  }
  return BendTwistStrainDensities<kBatchSize>(
      stencils,
      DisplacedBendTwist<kBatchSize>(stencils, indices, disp, frameAxes),
      GatherReal3<kBatchSize>(referenceBendTwist, elementIndices));
}

// Returns @p inOutPlasticity at @p strain in the active lanes, and keeps it in the others.
template <int kBatchSize, int kDim>
static MOCHI_FORCE_INLINE void ReturnActiveLanes(
    BatchReal<kBatchSize> isActive,
    NdArray<BatchReal<kBatchSize>, kDim> const& strain,
    RodStiffness<kBatchSize, kDim> const& stiffness,
    BatchPlasticity<kBatchSize, kDim>& inOutPlasticity) {
  auto const returned = ReturnPlasticState<kBatchSize, kDim>(strain, stiffness, inOutPlasticity);
  for (int c = 0; c < kDim; ++c) {
    inOutPlasticity.plasticStrain[c] =
        Select(isActive, returned.plasticStrain[c], inOutPlasticity.plasticStrain[c]);
  }
  inOutPlasticity.accumulatedPlasticStrain =
      Select(isActive, returned.accumulatedPlasticStrain, inOutPlasticity.accumulatedPlasticStrain);
}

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
    BatchRodTorsionPlasticity<kBatchSize>* torsionPlasticity) {
  using V = BatchReal<kBatchSize>;
  auto const strains = ComputeRodBendTwistStrains<kBatchSize>(
      meshNodes, frameAxes, referenceBendTwist, disp, elementIndices, l2gFlat);
  if (bendingPlasticity) {
    ReturnActiveLanes<kBatchSize, 2>(
        strains.isActive,
        strains.bending,
        {{V{flexuralStiffness[0]}, V{flexuralStiffness[1]}}},
        *bendingPlasticity);
  }
  if (torsionPlasticity) {
    ReturnActiveLanes<kBatchSize, 1>(
        strains.isActive, strains.torsion, {{V{torsionalStiffness}}}, *torsionPlasticity);
  }
}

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
    real stiffnessDampingFactor,
    NdArray<BatchReal<kBatchSize>, kNumRodStencilDofs> const* stageStartDisp,
    Span<Real3 const> stageStartFrameAxes,
    BatchRodBendingPlasticity<kBatchSize> const* bendingPlasticity,
    BatchRodTorsionPlasticity<kBatchSize> const* torsionPlasticity,
    BatchReal3<kBatchSize>* outBendTwist) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;

  bool const evalObj = (outEnergy != nullptr);
  bool const evalRes = (outRes != nullptr);
  bool const evalDRes = (outDRes != nullptr);
  if (!evalObj && !evalRes && !evalDRes && (outBendTwist == nullptr)) {
    return false;
  }

  MOCHI_ASSERT_VERBOSE(
      (outBendTwist == nullptr) ||
          (!evalObj && !evalRes && !evalDRes && !bendingPlasticity && !torsionPlasticity),
      "outBendTwist excludes other outputs and plasticity.");

  bool const hasDamping =
      (stiffnessDampingFactor > 0_r) && (stageStartDisp != nullptr) && !stageStartFrameAxes.empty();
  MOCHI_ASSERT_VERBOSE(
      stiffnessDampingFactor == 0_r || (stageStartDisp != nullptr && !stageStartFrameAxes.empty()),
      "Nonzero stiffnessDampingFactor requires stageStartDisp and stageStartFrameAxes.");
  MOCHI_ASSERT_VERBOSE(
      !hasDamping || isize(stageStartFrameAxes) == isize(frameAxes),
      "All states must have the same number of frame axes.");

  auto const indices = GetBendTwistIndices<kBatchSize>(elementIndices, l2gFlat, isize(frameAxes));
  auto const stencils = GatherBendTwistStencils<kBatchSize>(meshNodes, indices);
  if (!AnyTrue(stencils.isActive)) MOCHI_UNLIKELY {
    return false;
  }
  auto const current = DisplacedBendTwist<kBatchSize>(stencils, indices, disp, frameAxes);

  real const dampingFactor = hasDamping ? stiffnessDampingFactor : 0_r;
  RodStiffness<kBatchSize, 2> const flexural{{V{flexuralStiffness[0]}, V{flexuralStiffness[1]}}};
  RodStiffness<kBatchSize, 1> const torsional{{V{torsionalStiffness}}};
  ModeResponse<kBatchSize, 2> bending MOCHI_NO_INIT;
  ModeResponse<kBatchSize, 1> torsion MOCHI_NO_INIT;
  if (evalObj || evalRes || bendingPlasticity || torsionPlasticity) {
    auto const reference = GatherReal3<kBatchSize>(referenceBendTwist, elementIndices);
    auto const strains = BendTwistStrainDensities<kBatchSize>(stencils, current, reference);
    // Without geometric stiffness, the state at the start of the stage doesn't change the tangent.
    bool const needsStageStart = hasDamping && (evalObj || evalRes);
    RodBendTwistStrains<kBatchSize> stageStartStrains MOCHI_NO_INIT;
    if (needsStageStart) {
      stageStartStrains = BendTwistStrainDensities<kBatchSize>(
          stencils,
          DisplacedBendTwist<kBatchSize>(stencils, indices, *stageStartDisp, stageStartFrameAxes),
          reference);
    }
    bending = ComputeModeResponse<kBatchSize, 2>(
        strains.bending,
        needsStageStart ? &stageStartStrains.bending : nullptr,
        dampingFactor,
        flexural,
        bendingPlasticity,
        evalObj);
    torsion = ComputeModeResponse<kBatchSize, 1>(
        strains.torsion,
        needsStageStart ? &stageStartStrains.torsion : nullptr,
        dampingFactor,
        torsional,
        torsionPlasticity,
        evalObj);
  } else if (outBendTwist != nullptr) MOCHI_UNLIKELY {
    *outBendTwist = {current.curvatureA, current.curvatureB, current.twist};
    return true;
  } else {
    // The elastic tangents don't depend on the strains.
    bending.isotropic = torsion.isotropic = V{1_r + dampingFactor};
  }

  // The lengths of 0 make the energy, forces and stiffness of padded stencils zero, except for the
  // torque of a committed plastic twist. Their gradients are finite, because both of their edges
  // have the same director.
  if (evalObj) {
    // With stiffness damping, this equals the elastic + dissipation potential up to an
    // x-independent constant (the stage-start strains are fixed within a stage), which is
    // immaterial to the solver.
    *outEnergy += StaticCast<Vd>(stencils.length * (bending.energy + torsion.energy));
  }
  if (evalRes) {
    // Derivatives with respect to the scaled strains.
    auto const moments = stencils.invLength * (flexural * bending.elasticStrain);
    auto const torque = torsional * torsion.elasticStrain;
    AddBendTwistResidual(
        current, {moments[0], moments[1], Select(stencils.isActive, torque[0], V{0})}, *outRes);
  }
  if (evalDRes) {
    // Quadratic (automatically-PSD) "material stiffness" approximation, by analogy to how bending
    // is handled in shell and to geometrically-nonlinear constraints. It omits the geometric
    // stiffness, so stiffness damping only scales it.
    V const invLCubed = stencils.invLength * Sqr(stencils.invLength);
    V3 const stiffness = {
        invLCubed * bending.isotropic * flexural.diagonal[0],
        invLCubed * bending.isotropic * flexural.diagonal[1],
        stencils.invLength * torsion.isotropic * torsional.diagonal[0]};
    auto const gradients = BendTwistGradients(current);
    if (bendingPlasticity) {
      // The radial part of the tangent is the stiffness of one more strain. Adding it to that of
      // the curvatures would let rounding make the tangent indefinite.
      auto const m = flexural.OrthogonalResultant(bending.direction);
      NdArray<V, kNumRodStencilDofs - 1, 4> plasticGradients MOCHI_NO_INIT;
      for (int i = 0; i < kNumRodStencilDofs - 1; ++i) {
        V3 const& g = gradients[i];
        plasticGradients[i] = {g[0], g[1], g[2], m[0] * g[0] + m[1] * g[1]};
      }
      AddBendTwistDResidual(
          plasticGradients,
          {stiffness[0], stiffness[1], stiffness[2], invLCubed * bending.radial},
          *outDRes);
    } else {
      AddBendTwistDResidual(gradients, stiffness, *outDRes);
    }
  }

  return true;
}

static_assert(kDefaultFemBatchSize != 1, "Avoid duplicate explicit instantiations.");

#define MOCHI_INSTANTIATE_ROD_AXIAL_STRESS(BatchSize) \
  template bool RodAxialStress<BatchSize>(            \
      Span<Real3 const>,                              \
      BatchRodVector<BatchSize> const&,               \
      NdArray<int, BatchSize> const&,                 \
      Span<int const>,                                \
      BatchDouble<BatchSize>*,                        \
      BatchRodVector<BatchSize>*,                     \
      BatchRodMatrix<BatchSize>*,                     \
      real,                                           \
      real,                                           \
      bool,                                           \
      real,                                           \
      NdArray<BatchReal<BatchSize>, kNumRodStencilDofs> const*);

#define MOCHI_INSTANTIATE_ROD_BEND_TWIST_STRESS(BatchSize)                       \
  template bool RodBendTwistStress<BatchSize>(                                   \
      Span<Real3 const>,                                                         \
      Span<Real3 const>,                                                         \
      Span<Real3 const>,                                                         \
      BatchRodVector<BatchSize> const&,                                          \
      NdArray<int, BatchSize> const&,                                            \
      Span<int const>,                                                           \
      BatchDouble<BatchSize>*,                                                   \
      BatchRodVector<BatchSize>*,                                                \
      BatchRodMatrix<BatchSize>*,                                                \
      Real2,                                                                     \
      real,                                                                      \
      real,                                                                      \
      NdArray<BatchReal<BatchSize>, kNumRodStencilDofs> const*,                  \
      Span<Real3 const>,                                                         \
      BatchRodBendingPlasticity<BatchSize> const*,                               \
      BatchRodTorsionPlasticity<BatchSize> const*,                               \
      BatchReal3<BatchSize>*);                                                   \
  template RodBendTwistStrains<BatchSize> ComputeRodBendTwistStrains<BatchSize>( \
      Span<Real3 const>,                                                         \
      Span<Real3 const>,                                                         \
      Span<Real3 const>,                                                         \
      BatchRodVector<BatchSize> const&,                                          \
      NdArray<int, BatchSize> const&,                                            \
      Span<int const>);                                                          \
  template void ReturnRodPlasticity<BatchSize>(                                  \
      Span<Real3 const>,                                                         \
      Span<Real3 const>,                                                         \
      Span<Real3 const>,                                                         \
      BatchRodVector<BatchSize> const&,                                          \
      NdArray<int, BatchSize> const&,                                            \
      Span<int const>,                                                           \
      Real2,                                                                     \
      real,                                                                      \
      BatchRodBendingPlasticity<BatchSize>*,                                     \
      BatchRodTorsionPlasticity<BatchSize>*);

MOCHI_INSTANTIATE_ROD_AXIAL_STRESS(1)
MOCHI_INSTANTIATE_ROD_AXIAL_STRESS(kDefaultFemBatchSize)

MOCHI_INSTANTIATE_ROD_BEND_TWIST_STRESS(1)
MOCHI_INSTANTIATE_ROD_BEND_TWIST_STRESS(kDefaultFemBatchSize)

#undef MOCHI_INSTANTIATE_ROD_AXIAL_STRESS
#undef MOCHI_INSTANTIATE_ROD_BEND_TWIST_STRESS

} // namespace mochi::fem
