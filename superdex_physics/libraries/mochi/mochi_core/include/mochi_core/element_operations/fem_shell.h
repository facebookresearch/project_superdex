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
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/decomposition_utils.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/vmatrix.h>

#include <limits>

namespace mochi::fem {

// Bending stencil constants.
inline int constexpr kBendingStencilNodes = 6;
inline int constexpr kSpaceDim3 = 3;
inline int constexpr kBendingStencilDofs = kBendingStencilNodes * kSpaceDim3;
inline int constexpr kTriangleNodes = 3;

/// @brief Compile-time element tag for the 6-node shell bending assembly stencil.
///
/// @details Used as the @p ElementT parameter for FEM assembly and batched element
/// vectors/matrices. Nodes 0-2 are the triangle vertices; nodes 3-5 are the opposite hinge
/// vertices used by bending.
struct ShellStencilElement {
  static constexpr int kNumDofs = kBendingStencilNodes;
  static constexpr int kSpaceDim = kSpaceDim3;
};

/// @brief Compile-time element tag for the 3-node shell triangle sub-stencil.
///
/// @details Used for spatial-only shell gravity and inertia work inside the 6-node shell assembly
/// path. The sub-stencil corresponds to nodes 0-2 of @ref ShellStencilElement.
struct ShellTriangleElement {
  static constexpr int kNumDofs = kTriangleNodes;
  static constexpr int kSpaceDim = kSpaceDim3;
};

// Decodes an element's padded stencil DoFs (see Local2GlobalMap::InitializePaddedIndices) into its
// global nodes, with kSentinelIndex at missing hinges. The padding repeats node 0 at a boundary
// element's missing hinges, which no real hinge holds: a hinge is never a vertex of its own
// triangle unless the mesh has duplicate faces. The assembler treats such slots as padding too.
[[nodiscard]] MOCHI_FORCE_INLINE NdArray<int, kBendingStencilNodes> GlobalStencilIndices(
    Span<int const> paddedStencilDofs) {
  MOCHI_ASSERT_VERBOSE(
      isize(paddedStencilDofs) == kBendingStencilDofs, "Expected one padded stencil of DoFs.");
  NdArray<int, kBendingStencilNodes> stencilGlobalIndices;
  int const node0 = paddedStencilDofs[0] / kSpaceDim3;
  for (int n = 0; n < kBendingStencilNodes; ++n) {
    int const node = paddedStencilDofs[n * kSpaceDim3] / kSpaceDim3;
    stencilGlobalIndices[n] = (n >= kTriangleNodes && node == node0) ? kSentinelIndex : node;
  }
  return stencilGlobalIndices;
}

/**************************************************************************************************
  Metric tensor and strain.
*/

// Avoids catastrophic cancellation in 0.5*(Metric(x) - Metric(X)) by expanding in terms of
// reference edges and displacement differences.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal2x2<kBatchSize> MembraneStrain(
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs> const& refPos,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs> const& disp) {
  using V = BatchReal<kBatchSize>;
  BatchReal3<kBatchSize> E0 MOCHI_NO_INIT, E1 MOCHI_NO_INIT, du0 MOCHI_NO_INIT, du1 MOCHI_NO_INIT;
  for (int d = 0; d < kSpaceDim3; ++d) {
    E0[d] = refPos[1 * kSpaceDim3 + d] - refPos[0 * kSpaceDim3 + d];
    E1[d] = refPos[2 * kSpaceDim3 + d] - refPos[0 * kSpaceDim3 + d];
    du0[d] = disp[1 * kSpaceDim3 + d] - disp[0 * kSpaceDim3 + d];
    du1[d] = disp[2 * kSpaceDim3 + d] - disp[0 * kSpaceDim3 + d];
  }
  return SymMatrix2x2(
      Dot(E0 + V{0.5_r} * du0, du0),
      V{0.5_r} * (Dot(E0, du1) + Dot(du0, E1 + du1)),
      Dot(E1 + V{0.5_r} * du1, du1));
}

/// @brief Metric tensor of the central triangle, from the stencil edge vectors of
/// @ref EdgeVectors: e0 = x1 - x0 = v[0] and e1 = x2 - x0 = -v[2].
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal2x2<kBatchSize> Metric(
    NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes> const& v) {
  BatchReal3<kBatchSize> const& e0 = v[0];
  BatchReal3<kBatchSize> const e1 = -v[2];
  return SymMatrix2x2(Dot(e0, e0), Dot(e0, e1), Dot(e1, e1));
}

/// @brief Derivative of @ref Metric with respect to the triangle node positions, from the stencil
/// edge vectors of @ref EdgeVectors.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE NdArray<BatchSymMatrix2x2<kBatchSize>, kTriangleNodes, kSpaceDim3>
DMetricDx(NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes> const& v) {
  using V = BatchReal<kBatchSize>;
  BatchReal3<kBatchSize> const& e0 = v[0];
  BatchReal3<kBatchSize> const e1 = -v[2];
  NdArray<BatchSymMatrix2x2<kBatchSize>, kTriangleNodes, kSpaceDim3> da_dx MOCHI_NO_INIT;
  V const two{2_r};
  for (int i = 0; i < kSpaceDim3; ++i) {
    da_dx[0][i] = Sym2x2Components(-two * e0[i], -e0[i] - e1[i], -two * e1[i]);
    da_dx[1][i] = Sym2x2Components(two * e0[i], e1[i], V{0_r});
    da_dx[2][i] = Sym2x2Components(V{0_r}, e0[i], two * e1[i]);
  }
  return da_dx;
}

/// @brief Returns the second derivatives of the metric tensor with respect to nodal positions.
/// Result is indexed as d2a_dx2[nodeA][nodeB] -> raw [00, 01, 11] components representing the
/// second derivative d^2(a)/d(x[nodeA][i])d(x[nodeB][i]).
///
/// @note The second derivatives are non-zero only when the spatial indices match (i == j). This is
/// because the metric tensor depends on edge vectors e0 = x[1] - x[0] and e1 = x[2] - x[0], and
/// de_k[i]/dx[node][j] = delta_{ij} * (coefficient). Therefore, this function returns a 2D array
/// indexed by [nodeA][nodeB], where each entry stores the diagonal values for all spatial
/// components i in one symmetric 2x2 component vector (exploiting that the values are the same for
/// all i).
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE
    NdArray<BatchSymMatrix2x2<kBatchSize>, kTriangleNodes, kTriangleNodes>
    D2MetricDx2() {
  using V = BatchReal<kBatchSize>;
  NdArray<BatchSymMatrix2x2<kBatchSize>, kTriangleNodes, kTriangleNodes> d2a MOCHI_NO_INIT;
  d2a[0][0] = Sym2x2Components(V{2_r}, V{2_r}, V{2_r});
  d2a[0][1] = Sym2x2Components(V{-2_r}, V{-1_r}, V{0_r});
  d2a[0][2] = Sym2x2Components(V{0_r}, V{-1_r}, V{-2_r});
  d2a[1][0] = d2a[0][1];
  d2a[1][1] = Sym2x2Components(V{2_r}, V{0_r}, V{0_r});
  d2a[1][2] = Sym2x2Components(V{0_r}, V{1_r}, V{0_r});
  d2a[2][0] = d2a[0][2];
  d2a[2][1] = d2a[1][2];
  d2a[2][2] = Sym2x2Components(V{0_r}, V{0_r}, V{2_r});
  return d2a;
}

/**************************************************************************************************
  SVK constitutive response (shared by membrane and bending).
*/

/// @brief St. Venant–Kirchhoff energy density (per unit reference area) in terms of tr(ε) and
/// tr(ε²), with Lamé parameters that absorb thickness. Shared by membrane and bending.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchDouble<kBatchSize> PsiSVK(
    BatchReal2x2<kBatchSize> const& strain,
    BatchReal<kBatchSize> lambda,
    BatchReal<kBatchSize> mu) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  V const tr = Trace(strain);
  V const tr2 = Trace(Dot(strain, strain));
  return StaticCast<Vd>(V{0.5_r} * lambda * tr * tr) + StaticCast<Vd>(mu * tr2);
}

template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal2x2<kBatchSize> DPsiSVK(
    BatchReal2x2<kBatchSize> const& strain,
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> lambda,
    BatchReal<kBatchSize> mu) {
  using V = BatchReal<kBatchSize>;
  V const tr = Trace(strain);
  BatchReal2x2<kBatchSize> const sAInv = Dot(strain, AInv);
  return lambda * tr * AInv + V{2_r} * mu * sAInv;
}

/// @brief Reduced SVK material tangent for symmetric 2x2 strain/stress tensors.
///
/// @details Rows and columns are ordered as raw [00, 01, 11] components. The six unique tangent
/// entries use the symmetric 3x3 layout [C00, C11, C22, C01, C02, C12]. Apply this tangent to a
/// symmetric tensor x using the weighted input [x00, 2*x01, x11]; contract the resulting symmetric
/// tensor with test tensors using @ref ColonSym2x2.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchSymMatrix3x3<kBatchSize> D2PsiSVKSym2x2(
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> lambda,
    BatchReal<kBatchSize> mu) {
  using V = BatchReal<kBatchSize>;
  V const a00 = AInv[0][0];
  V const a01 = AInv[0][1];
  V const a11 = AInv[1][1];
  V const lambdaPlusTwoMu = lambda + V{2_r} * mu;

  V const c00 = lambdaPlusTwoMu * a00 * a00;
  V const c01 = lambdaPlusTwoMu * a00 * a01;
  V const c02 = V{2_r} * mu * a01 * a01 + lambda * a00 * a11;
  V const c11 = mu * (a00 * a11 + a01 * a01) + lambda * a01 * a01;
  V const c12 = lambdaPlusTwoMu * a01 * a11;
  V const c22 = lambdaPlusTwoMu * a11 * a11;
  return {c00, c11, c22, c01, c02, c12};
}

namespace details {

template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE constexpr BatchSymMatrix2x2<kBatchSize> ApplySym2x2Tangent(
    BatchSymMatrix3x3<kBatchSize> const& tangent,
    BatchSymMatrix2x2<kBatchSize> const& x) {
  using V = BatchReal<kBatchSize>;
  V const twoX01 = V{2_r} * x[1];
  return {
      tangent[0] * x[0] + tangent[3] * twoX01 + tangent[4] * x[2],
      tangent[3] * x[0] + tangent[1] * twoX01 + tangent[5] * x[2],
      tangent[4] * x[0] + tangent[5] * twoX01 + tangent[2] * x[2]};
}

/// @brief Symmetric Kronecker product of symmetric 2x2 tensors y and a, in the reduced tangent
/// layout of @ref D2PsiSVKSym2x2. It represents the bilinear form ½ tr(y·δ₁·a·δ₂ + a·δ₁·y·δ₂), so
/// SymKroneckerSym2x2(A⁻¹, A⁻¹) is the μ-part of @ref D2PsiSVKSym2x2 divided by 2μ.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE constexpr BatchSymMatrix3x3<kBatchSize> SymKroneckerSym2x2(
    BatchSymMatrix2x2<kBatchSize> const& y,
    BatchSymMatrix2x2<kBatchSize> const& a) {
  using V = BatchReal<kBatchSize>;
  V const half{0.5_r};
  return {
      y[0] * a[0],
      V{0.25_r} * (y[0] * a[2] + y[2] * a[0]) + half * y[1] * a[1],
      y[2] * a[2],
      half * (y[0] * a[1] + y[1] * a[0]),
      y[1] * a[1],
      half * (y[1] * a[2] + y[2] * a[1])};
}

} // namespace details

/**************************************************************************************************
  Membrane strain stiffening, ψ = k·Σᵢ⟨εᵢ⟩³ for eigenvalues εᵢ of the mixed membrane strain ε.
*/

/// @brief Positive part ε₊ = Σᵢ⟨εᵢ⟩·Pᵢ of a mixed 2x2 strain ε, with the eigenvalues and weights
/// that express ψ and its derivatives without dividing by the eigenvalue gap where it may vanish.
///
/// @details With ε₀ ≥ ε₁, ε₊ = a·ε + b·I, where (a, b) = (0, 0) if ε₀ ≤ 0, (1, 0) if ε₁ ≥ 0, and
/// (r, −r·ε₁) with r = ε₀/(ε₀ − ε₁) ∈ (0, 1] if ε₀ > 0 > ε₁. The tangent weights its two PSD terms
/// by a and b ≥ 0.
template <int kBatchSize>
struct MixedStrainPositivePart {
  BatchReal<kBatchSize> e0, e1; ///< Eigenvalues, e0 ≥ e1.
  BatchReal2x2<kBatchSize> epsPlus; ///< Positive part ε₊.
  /// Eigenprojector P₀ = (ε − ε₁·I)/(ε₀ − ε₁) where ε₀ > 0 > ε₁, zero elsewhere.
  BatchReal2x2<kBatchSize> projector;
  BatchReal<kBatchSize> a, b; ///< ε₊ = a·ε + b·I.
};

template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE MixedStrainPositivePart<kBatchSize> PositivePart(
    BatchReal2x2<kBatchSize> const& strain) {
  using V = BatchReal<kBatchSize>;
  V const zero{0_r};
  V const one{1_r};
  V const t = Trace(strain);
  V const d = Det(strain);

  // The eigenvalues are the roots of x² − t·x + d. Their discriminant t² − 4d is evaluated as
  // (ε₀₀ − ε₁₁)² + 4·ε₀₁·ε₁₀, which does not cancel when they are close. The root t/2 ± ρ/2 farther
  // from zero has no cancellation, and the other follows from their product d. σ = 0 only if both
  // roots vanish.
  V const diff = strain[0][0] - strain[1][1];
  V const rho = Sqrt(Max(diff * diff + V{4_r} * strain[0][1] * strain[1][0], zero));
  V const sigma = t + Select(t >= zero, rho, -rho);
  V const farRoot = V{0.5_r} * sigma;
  V const nearRoot = V{2_r} * d / Select(Abs(sigma) > zero, sigma, one);
  MixedStrainPositivePart<kBatchSize> out;
  out.e0 = Select(t >= zero, farRoot, nearRoot);
  out.e1 = Select(t >= zero, nearRoot, farRoot);

  // Eigenvalues have opposite signs iff d < 0, where e0 − e1 adds magnitudes. The floor only keeps
  // the unselected lanes finite.
  V const hasMixedSigns = d < zero;
  V const invGap =
      Select(hasMixedSigns, one / Max(out.e0 - out.e1, V{std::numeric_limits<real>::min()}), zero);
  V const r = out.e0 * invGap;
  out.a = Select(hasMixedSigns, r, Select(t >= zero, one, zero));
  out.b = -r * out.e1;
  BatchReal2x2<kBatchSize> const identity = Eye<2, V>();
  out.projector = invGap * (strain - out.e1 * identity);
  out.epsPlus = out.a * strain + out.b * identity;
  return out;
}

/// @brief Strain-stiffening energy density k·Σᵢ⟨εᵢ⟩³ (per unit reference area).
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchDouble<kBatchSize> PsiStrainStiffening(
    MixedStrainPositivePart<kBatchSize> const& part,
    BatchReal<kBatchSize> stiffness) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  Vd const e0 = StaticCast<Vd>(Max(part.e0, V{0_r}));
  Vd const e1 = StaticCast<Vd>(Max(part.e1, V{0_r}));
  return StaticCast<Vd>(stiffness) * (e0 * e0 * e0 + e1 * e1 * e1);
}

/// @brief Derivative 3k·ε₊²·A⁻¹ of @ref PsiStrainStiffening with respect to the fully covariant
/// strain, analogous to @ref DPsiSVK.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal2x2<kBatchSize> DPsiStrainStiffening(
    MixedStrainPositivePart<kBatchSize> const& part,
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> stiffness) {
  using V = BatchReal<kBatchSize>;
  return (V{3_r} * stiffness) * Dot(Dot(part.epsPlus, part.epsPlus), AInv);
}

/// @brief Second derivative of @ref PsiStrainStiffening with respect to the fully covariant strain,
/// in the reduced tangent layout of @ref D2PsiSVKSym2x2. It is the exact tangent
/// 6k·(a·ε₊A⁻¹ ⊛ A⁻¹ + b·P₀A⁻¹ ⊗ P₀A⁻¹), which is PSD because a, b ≥ 0.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchSymMatrix3x3<kBatchSize> D2PsiStrainStiffeningSym2x2(
    MixedStrainPositivePart<kBatchSize> const& part,
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> stiffness) {
  using V = BatchReal<kBatchSize>;
  V const sixK = V{6_r} * stiffness;
  BatchSymMatrix2x2<kBatchSize> const aInv = Sym2x2Components(AInv);
  BatchSymMatrix2x2<kBatchSize> const epsPlusRaised = Sym2x2Components(Dot(part.epsPlus, AInv));
  BatchSymMatrix2x2<kBatchSize> const projectorRaised = Sym2x2Components(Dot(part.projector, AInv));
  return details::SymKroneckerSym2x2<kBatchSize>((sixK * part.a) * epsPlusRaised, aInv) +
      OuterSym((sixK * part.b) * projectorRaised, projectorRaised);
}

/**************************************************************************************************
  Membrane residual and dresidual.
*/

template <int kBatchSize>
MOCHI_FORCE_INLINE void AddMembraneResidual(
    NdArray<BatchSymMatrix2x2<kBatchSize>, kTriangleNodes, kSpaceDim3> const& da_dx,
    BatchReal2x2<kBatchSize> const& dpsi_da,
    BatchReal<kBatchSize> referenceArea,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs>& outRes) {
  BatchSymMatrix2x2<kBatchSize> const dpsi = Sym2x2Components(dpsi_da);
  for (int a = 0; a < kTriangleNodes; ++a) {
    for (int i = 0; i < kSpaceDim3; ++i) {
      outRes[a * kSpaceDim3 + i] += referenceArea * ColonSym2x2(da_dx[a][i], dpsi);
    }
  }
}

/// @brief Adds the membrane material stiffness of the tangent @p d2psi (∂²ψ/∂ε², in the reduced
/// layout of @ref D2PsiSVKSym2x2) and the geometric stiffness of the stress @p dpsi_da.
template <int kBatchSize>
MOCHI_FORCE_INLINE void AddMembraneDResidual(
    NdArray<BatchSymMatrix2x2<kBatchSize>, kTriangleNodes, kSpaceDim3> const& da_dx,
    BatchReal2x2<kBatchSize> const& dpsi_da,
    BatchSymMatrix3x3<kBatchSize> d2psi,
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> referenceArea,
    bool projectPsd,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs * kBendingStencilDofs>& outDRes) {
  using V = BatchReal<kBatchSize>;
  using V2x2 = BatchReal2x2<kBatchSize>;

  // Material stiffness: pre-absorb scale = 0.25 * area (two factors of 0.5 from dε/da).
  d2psi *= V{0.25_r} * referenceArea;
  for (int trialNode = 0; trialNode < kTriangleNodes; ++trialNode) {
    NdArray<BatchSymMatrix2x2<kBatchSize>, kSpaceDim3> tangentApplied MOCHI_NO_INIT;
    for (int j = 0; j < kSpaceDim3; ++j) {
      tangentApplied[j] = details::ApplySym2x2Tangent<kBatchSize>(d2psi, da_dx[trialNode][j]);
    }
    for (int testNode = 0; testNode <= trialNode; ++testNode) {
      for (int i = 0; i < kSpaceDim3; ++i) {
        BatchSymMatrix2x2<kBatchSize> const& test = da_dx[testNode][i];
        int const outBase =
            (testNode * kSpaceDim3 + i) * kBendingStencilDofs + trialNode * kSpaceDim3;
        for (int j = 0; j < kSpaceDim3; ++j) {
          outDRes[outBase + j] += ColonSym2x2(test, tangentApplied[j]);
        }
      }
    }
  }

  // Geometric stiffness: dpsi_da * d2a/dx2 (upper triangle only).
  V2x2 const dpsi_da_proj =
      projectPsd ? BatchedProjectPsdWithMetric<kBatchSize>(dpsi_da, AInv) : dpsi_da;
  BatchSymMatrix2x2<kBatchSize> const dpsi_da_projSym = Sym2x2Components(dpsi_da_proj);

  auto const d2a_dx2 = D2MetricDx2<kBatchSize>();
  for (int testNode = 0; testNode < kTriangleNodes; ++testNode) {
    for (int trialNode = testNode; trialNode < kTriangleNodes; ++trialNode) {
      V const contraction =
          referenceArea * ColonSym2x2(d2a_dx2[testNode][trialNode], dpsi_da_projSym);
      for (int i = 0; i < kSpaceDim3; ++i) {
        outDRes[(testNode * kSpaceDim3 + i) * kBendingStencilDofs + trialNode * kSpaceDim3 + i] +=
            contraction;
      }
    }
  }
}

/// @brief Gauss–Newton tangent of the membrane collapse barrier, @p scale · v ⊗ v with
/// v = @p dq_da : ∂a/∂x (upper node-pair blocks only), for any direction dq/da in metric space. PSD
/// whenever @p scale ≥ 0.
template <int kBatchSize>
MOCHI_FORCE_INLINE void AddMembraneCollapseBarrierDResidual(
    NdArray<BatchSymMatrix2x2<kBatchSize>, kTriangleNodes, kSpaceDim3> const& da_dx,
    BatchReal2x2<kBatchSize> const& dq_da,
    BatchReal<kBatchSize> scale,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs * kBendingStencilDofs>& outDRes) {
  using V = BatchReal<kBatchSize>;
  BatchSymMatrix2x2<kBatchSize> const dq = Sym2x2Components(dq_da);
  NdArray<V, kTriangleNodes, kSpaceDim3> dq_dx MOCHI_NO_INIT;
  for (int a = 0; a < kTriangleNodes; ++a) {
    for (int i = 0; i < kSpaceDim3; ++i) {
      dq_dx[a][i] = ColonSym2x2(da_dx[a][i], dq);
    }
  }
  for (int testNode = 0; testNode < kTriangleNodes; ++testNode) {
    for (int i = 0; i < kSpaceDim3; ++i) {
      V const scaledTest = scale * dq_dx[testNode][i];
      for (int trialNode = testNode; trialNode < kTriangleNodes; ++trialNode) {
        int const outBase =
            (testNode * kSpaceDim3 + i) * kBendingStencilDofs + trialNode * kSpaceDim3;
        for (int j = 0; j < kSpaceDim3; ++j) {
          outDRes[outBase + j] += scaledTest * dq_dx[trialNode][j];
        }
      }
    }
  }
}

/**************************************************************************************************
  Second fundamental form and derivatives.
*/

/// @brief Compute the 6 edge vectors of a bending stencil for a batch of elements.
///
/// @details Edges 0–2 are the triangle edges (v[i] = x_{(i+1)%3} - x_i), edges 3–5 connect triangle
/// vertices to their opposite hinge nodes (v[i+3] = x_{i+3} - x_{(i+1)%3}). Edges to missing hinge
/// nodes are invalid until set by @ref ExtrapolateStencilEdges.
///
/// @param[in] pos  Batched 18-DoF position vector (6 nodes × 3 spatial).
/// @return Per-edge batched 3-vectors, indexed as result[edge][dim].
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes> EdgeVectors(
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs> const& pos) {
  NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes> v MOCHI_NO_INIT;
  for (int i = 0; i < kTriangleNodes; ++i) {
    int const ip1 = (i + 1) % 3;
    for (int d = 0; d < kSpaceDim3; ++d) {
      v[i][d] = pos[ip1 * kSpaceDim3 + d] - pos[i * kSpaceDim3 + d];
      v[i + 3][d] = pos[(i + 3) * kSpaceDim3 + d] - pos[ip1 * kSpaceDim3 + d];
    }
  }
  return v;
}

/// @brief Overwrite the edges of @ref EdgeVectors to missing hinge nodes with those of their
/// extrapolated positions.
///
/// @details A missing hinge node is extrapolated as x_{i+3} = x_{(i+1)%3} + x_{(i+2)%3} - x_i, so
/// its edge v[i+3] = x_{(i+2)%3} - x_i = -v[(i+2)%3]. Negating the triangle edge is exact, while
/// extrapolating the position would round it to the precision of the positions.
template <int kBatchSize>
MOCHI_FORCE_INLINE void ExtrapolateStencilEdges(
    NdArray<int, kBendingStencilNodes, kBatchSize> const& stencilGlobalNodes,
    NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes>& outEdges) {
  using V = BatchReal<kBatchSize>;
  alignas(alignof(V)) real staging[V::kSize]{};
  for (int i = 0; i < kTriangleNodes; ++i) {
    for (int b = 0; b < kBatchSize; ++b) {
      staging[b] = (stencilGlobalNodes[i + kTriangleNodes][b] == kSentinelIndex) ? 1_r : 0_r;
    }
    V const isMissing = (Load<V>(staging) > V{0_r});
    for (int d = 0; d < kSpaceDim3; ++d) {
      outEdges[i + kTriangleNodes][d] =
          Select(isMissing, -outEdges[(i + 2) % 3][d], outEdges[i + kTriangleNodes][d]);
    }
  }
}

/// @brief Kelvin inversion (inversion in the unit sphere) of a batched 3-vector: v / |v|^2.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal3<kBatchSize> BatchKelvinInversion(
    BatchReal3<kBatchSize> const& v) {
  using V = BatchReal<kBatchSize>;
  V const invNormSqr = V{1_r} / (NormSqr(v) + V{std::numeric_limits<real>::min()});
  return invNormSqr * v;
}

/// @brief Derivative of @ref BatchKelvinInversion w.r.t. v: (1/|v|^2) * (I - 2 * vHat (x) vHat),
/// expanded to avoid a square root as invNormSqr * I - 2 * invNormSqr^2 * (v (x) v).
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal3x3<kBatchSize> BatchDKelvinInversion(
    BatchReal3<kBatchSize> const& v) {
  using V = BatchReal<kBatchSize>;
  V const normSqr = NormSqr(v);
  V const invNormSqr = V{1_r} / (normSqr + V{std::numeric_limits<real>::min()});
  // Avoid squaring invNormSqr directly, to prevent overflow for normSqr near zero.
  V const twoInvNormSqrSqr = V{2_r} / (normSqr * normSqr + V{std::numeric_limits<real>::min()});
  return invNormSqr * Eye<3, V>() - twoInvNormSqrSqr * Outer(v, v);
}

/// @brief Compute the discrete second fundamental form for a batch of shell elements.
///
/// @details Uses averaged face normals from the 4 triangles formed by the bending stencil. Each
/// face normal n̂_i is computed from edge cross products. The averaged normal driving the form is
/// the Kelvin inversion of the mean of each pair (n̄_f = KelvinInversion(0.5 * (n̂_0 + n̂_{f+1}))),
/// producing 3 averaged normals. The 2×2 symmetric second fundamental form is assembled from dot
/// products of normal differences with edges.
///
/// @param[in] v  Batched edge vectors (6 edges, from @ref EdgeVectors).
/// @return Batched 2×2 second fundamental form matrix (symmetric, row-major).
template <int kBatchSize>
// Not MOCHI_FORCE_INLINE: forced inlining creates oversized ShellWork stack frames on MSVC.
[[nodiscard]] inline BatchReal2x2<kBatchSize> SecondFundamentalForm(
    NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes> const& v) {
  using V = BatchReal<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;

  NdArray<V3, 4> nHat MOCHI_NO_INIT;
  for (int i = 0; i < 4; ++i) {
    int const e0 = i + 2, e1 = (e0 + 1) % 3;
    nHat[i] = Normalize(Cross(v[e0], v[e1]));
  }
  V const half{0.5_r};
  NdArray<V3, 3> nAvg MOCHI_NO_INIT;
  for (int f = 0; f < 3; ++f) {
    nAvg[f] = BatchKelvinInversion<kBatchSize>(half * (nHat[0] + nHat[f + 1]));
  }
  V3 const d10 = nAvg[1] - nAvg[0];
  V3 const d02 = nAvg[0] - nAvg[2];
  V const two{2_r};
  return SymMatrix2x2(two * Dot(d10, v[0]), two * Dot(nAvg[0], v[2]), two * Dot(d02, v[2]));
}

/// @brief Derivative of the second fundamental form with respect to edge vectors.
///
/// @details Computes db/dv where b is the discrete second fundamental form and v are the 6 stencil
/// edge vectors.
///
/// @param[in] v  Batched edge vectors (6 edges, from @ref EdgeVectors).
/// @return db_dv[edge][dim] — raw [00, 01, 11] derivative components per edge per spatial
/// dimension.
template <int kBatchSize>
// Not MOCHI_FORCE_INLINE: forced inlining creates oversized ShellWork stack frames on MSVC.
[[nodiscard]] inline NdArray<BatchSymMatrix2x2<kBatchSize>, kBendingStencilNodes, kSpaceDim3>
DSecondFundamentalFormDEdges(NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes> const& v) {
  using V = BatchReal<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  using V3x3 = BatchReal3x3<kBatchSize>;

  NdArray<V3, 4> n MOCHI_NO_INIT, nHat MOCHI_NO_INIT;
  for (int i = 0; i < 4; ++i) {
    int const e0 = i + 2, e1 = (e0 + 1) % 3;
    n[i] = Cross(v[e0], v[e1]);
    nHat[i] = Normalize(n[i]);
  }
  NdArray<V3, 3> nMid MOCHI_NO_INIT, nAvg MOCHI_NO_INIT;
  V const half{0.5_r};
  for (int f = 0; f < 3; ++f) {
    nMid[f] = half * (nHat[0] + nHat[f + 1]);
    nAvg[f] = BatchKelvinInversion<kBatchSize>(nMid[f]);
  }
  // Taking nSum = 2 * nMid, d(nAvg)/d(nSum) = 0.5 * d(KelvinInversion)/d(nMid).
  NdArray<V3x3, 3> const dnAvg_dnSum = {
      half * BatchDKelvinInversion<kBatchSize>(nMid[0]),
      half * BatchDKelvinInversion<kBatchSize>(nMid[1]),
      half * BatchDKelvinInversion<kBatchSize>(nMid[2])};

  // Precompute dnHat/dn for each face normal (reused across per-edge loop).
  NdArray<V3x3, 4> const dnHat_dn = {
      DNormalize(n[0]), DNormalize(n[1]), DNormalize(n[2]), DNormalize(n[3])};

  NdArray<BatchSymMatrix2x2<kBatchSize>, kBendingStencilNodes, kSpaceDim3> db_dv
      MOCHI_NO_INIT; // Required to avoid memset calls (e.g. on MSVC).
  for (int i = 0; i < kBendingStencilNodes; ++i) {
    for (int j = 0; j < kSpaceDim3; ++j) {
      for (int k = 0; k < 3; ++k) {
        db_dv[i][j][k] = V{0_r};
      }
    }
  }
  V const two{2_r};
  V3 const twoNAvg1Minus0 = two * (nAvg[1] - nAvg[0]);
  V3 const twoNAvg0Minus2 = two * (nAvg[0] - nAvg[2]);
  for (int i = 0; i < kSpaceDim3; ++i) {
    db_dv[0][i][0] = twoNAvg1Minus0[i];
    db_dv[2][i] = Sym2x2Components(V{0_r}, two * nAvg[0][i], twoNAvg0Minus2[i]);
  }

  V3 const v0d1 = DotVecMat(v[0], dnAvg_dnSum[1]);
  V3 const v0d0 = DotVecMat(v[0], dnAvg_dnSum[0]);
  V3 const v2d0 = DotVecMat(v[2], dnAvg_dnSum[0]);
  V3 const v2d2 = DotVecMat(v[2], dnAvg_dnSum[2]);

  for (int vi = 0; vi < kBendingStencilNodes; ++vi) {
    V3x3 dn0 MOCHI_NO_INIT; // Required to avoid memset calls (e.g. on MSVC).
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        dn0[r][c] = V{0_r};
      }
    }
    if (vi == 2) {
      dn0 = -Dot(dnHat_dn[0], Skew(v[0]));
    } else if (vi == 0) {
      dn0 = Dot(dnHat_dn[0], Skew(v[2]));
    }

    NdArray<V3x3, 3> dnSum_dv_vi MOCHI_NO_INIT;
    for (int ns = 0; ns < 3; ++ns) {
      int const ni = ns + 1;
      int const e0 = ni + 2, e1 = (e0 + 1) % 3;
      V3x3 dn_ni MOCHI_NO_INIT; // Required to avoid memset calls (e.g. on MSVC).
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          dn_ni[r][c] = V{0_r};
        }
      }
      if (vi == e0) {
        dn_ni = -Dot(dnHat_dn[ni], Skew(v[e1]));
      } else if (vi == e1) {
        dn_ni = Dot(dnHat_dn[ni], Skew(v[e0]));
      }
      dnSum_dv_vi[ns] = dn0 + dn_ni;
    }

    V3 const v0_dnAvg1 = DotVecMat(v0d1, dnSum_dv_vi[1]);
    V3 const v0_dnAvg0 = DotVecMat(v0d0, dnSum_dv_vi[0]);
    V3 const v2_dnAvg0 = DotVecMat(v2d0, dnSum_dv_vi[0]);
    V3 const v2_dnAvg2 = DotVecMat(v2d2, dnSum_dv_vi[2]);
    for (int j = 0; j < kSpaceDim3; ++j) {
      db_dv[vi][j] += Sym2x2Components(
          two * (v0_dnAvg1[j] - v0_dnAvg0[j]),
          two * v2_dnAvg0[j],
          two * (v2_dnAvg0[j] - v2_dnAvg2[j]));
    }
  }
  return db_dv;
}

/// Fused computation of the second fundamental form (b) and its edge derivative (db_dv).
/// TODO: This function improves performance at the cost of duplicating code from
/// SecondFundamentalForm and DSecondFundamentalFormDEdges. Consider implementing them as a single
/// templated function.
template <int kBatchSize>
// Not MOCHI_FORCE_INLINE: forced inlining creates oversized ShellWork stack frames on MSVC.
inline void SecondFundamentalFormAndDEdges(
    NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes> const& v,
    BatchReal2x2<kBatchSize>& outB,
    NdArray<BatchSymMatrix2x2<kBatchSize>, kBendingStencilNodes, kSpaceDim3>& outDb_dv) {
  using V = BatchReal<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  using V3x3 = BatchReal3x3<kBatchSize>;

  NdArray<V3, 4> n MOCHI_NO_INIT, nHat MOCHI_NO_INIT;
  for (int i = 0; i < 4; ++i) {
    int const e0 = i + 2, e1 = (e0 + 1) % 3;
    n[i] = Cross(v[e0], v[e1]);
    nHat[i] = Normalize(n[i]);
  }
  NdArray<V3, 3> nMid MOCHI_NO_INIT, nAvg MOCHI_NO_INIT;
  V const half{0.5_r};
  for (int f = 0; f < 3; ++f) {
    nMid[f] = half * (nHat[0] + nHat[f + 1]);
    nAvg[f] = BatchKelvinInversion<kBatchSize>(nMid[f]);
  }

  V const two{2_r};
  V3 const d10 = nAvg[1] - nAvg[0];
  V3 const d02 = nAvg[0] - nAvg[2];
  outB = SymMatrix2x2(two * Dot(d10, v[0]), two * Dot(nAvg[0], v[2]), two * Dot(d02, v[2]));

  // nMid = 0.5 * nSum, so d(nAvg)/d(nSum) = 0.5 * d(KelvinInversion)/d(nMid).
  NdArray<V3x3, 3> const dnAvg_dnSum = {
      half * BatchDKelvinInversion<kBatchSize>(nMid[0]),
      half * BatchDKelvinInversion<kBatchSize>(nMid[1]),
      half * BatchDKelvinInversion<kBatchSize>(nMid[2])};

  NdArray<V3x3, 4> const dnHat_dn = {
      DNormalize(n[0]), DNormalize(n[1]), DNormalize(n[2]), DNormalize(n[3])};

  // Zeroed in loops: required to avoid memset calls (e.g. on MSVC).
  for (int i = 0; i < kBendingStencilNodes; ++i) {
    for (int j = 0; j < kSpaceDim3; ++j) {
      for (int k = 0; k < 3; ++k) {
        outDb_dv[i][j][k] = V{0_r};
      }
    }
  }
  V3 const twoNAvg1Minus0 = two * d10;
  V3 const twoNAvg0Minus2 = two * d02;
  for (int i = 0; i < kSpaceDim3; ++i) {
    outDb_dv[0][i][0] = twoNAvg1Minus0[i];
    outDb_dv[2][i] = Sym2x2Components(V{0_r}, two * nAvg[0][i], twoNAvg0Minus2[i]);
  }
  V3 const v0d1 = DotVecMat(v[0], dnAvg_dnSum[1]);
  V3 const v0d0 = DotVecMat(v[0], dnAvg_dnSum[0]);
  V3 const v2d0 = DotVecMat(v[2], dnAvg_dnSum[0]);
  V3 const v2d2 = DotVecMat(v[2], dnAvg_dnSum[2]);
  for (int vi = 0; vi < kBendingStencilNodes; ++vi) {
    V3x3 dn0 MOCHI_NO_INIT; // Required to avoid memset calls (e.g. on MSVC).
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        dn0[r][c] = V{0_r};
      }
    }
    if (vi == 2) {
      dn0 = -Dot(dnHat_dn[0], Skew(v[0]));
    } else if (vi == 0) {
      dn0 = Dot(dnHat_dn[0], Skew(v[2]));
    }
    NdArray<V3x3, 3> dnSum_dv_vi MOCHI_NO_INIT;
    for (int ns = 0; ns < 3; ++ns) {
      int const ni = ns + 1;
      int const e0 = ni + 2, e1 = (e0 + 1) % 3;
      V3x3 dn_ni MOCHI_NO_INIT; // Required to avoid memset calls (e.g. on MSVC).
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          dn_ni[r][c] = V{0_r};
        }
      }
      if (vi == e0) {
        dn_ni = -Dot(dnHat_dn[ni], Skew(v[e1]));
      } else if (vi == e1) {
        dn_ni = Dot(dnHat_dn[ni], Skew(v[e0]));
      }
      dnSum_dv_vi[ns] = dn0 + dn_ni;
    }
    V3 const v0_dnAvg1 = DotVecMat(v0d1, dnSum_dv_vi[1]);
    V3 const v0_dnAvg0 = DotVecMat(v0d0, dnSum_dv_vi[0]);
    V3 const v2_dnAvg0 = DotVecMat(v2d0, dnSum_dv_vi[0]);
    V3 const v2_dnAvg2 = DotVecMat(v2d2, dnSum_dv_vi[2]);
    for (int j = 0; j < kSpaceDim3; ++j) {
      outDb_dv[vi][j] += Sym2x2Components(
          two * (v0_dnAvg1[j] - v0_dnAvg0[j]),
          two * v2_dnAvg0[j],
          two * (v2_dnAvg0[j] - v2_dnAvg2[j]));
    }
  }
}

/// @brief Derivative of the second fundamental form w.r.t. the (non-extrapolated) node positions,
/// computed directly from the per-edge derivative db/dv and the stencil topology.
///
/// @details db/dx = (db/dv) . (dv/dx). For an interior stencil dv/dx is the constant edge-incidence
/// matrix kC (each of the 6 edge rows has exactly one +1 and one -1), so the fast path is just the
/// column contraction db_dx[n] = sum_e kC[e][n] * db_dv[e]:
///   n0: db_dv[2]-db_dv[0]-db_dv[5]   n1: db_dv[0]-db_dv[1]-db_dv[3]
///   n2: db_dv[1]-db_dv[2]-db_dv[4]   n3: db_dv[3]   n4: db_dv[4]   n5: db_dv[5]
/// On a boundary, a missing opposite stencil node x_{i+3} is extrapolated as
/// x_{i+3} = x_{(i+1)%3} + x_{(i+2)%3} - x_i, which redistributes that edge's contribution onto the
/// triangle vertices. The slow path applies this per lane via the missingOppositeNode /
/// oppositeNodePresent factors.
///
/// @param[in] db_dv  Per-edge derivative of the second fundamental form, db/dv[edge][dim].
/// @param[in] stencilGlobalNodes  Per-lane 6-node global indices. @ref kSentinelIndex marks a
/// missing opposite stencil node.
///
/// @return db_dx[node][dim] — derivative of the second fundamental form w.r.t. the 6 physical node
/// positions, stored as raw [00, 01, 11] components.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE
    NdArray<BatchSymMatrix2x2<kBatchSize>, kBendingStencilNodes, kSpaceDim3>
    DSecondFundamentalFormDx(
        NdArray<BatchSymMatrix2x2<kBatchSize>, kBendingStencilNodes, kSpaceDim3> const& db_dv,
        NdArray<int, kBendingStencilNodes, kBatchSize> const& stencilGlobalNodes) {
  using V = BatchReal<kBatchSize>;

  alignas(alignof(V)) real staging[V::kSize]{};
  NdArray<V, kTriangleNodes> missingOppositeNode MOCHI_NO_INIT;
  bool anyMissingOppositeNode = false;
  for (int h = 0; h < kTriangleNodes; ++h) {
    for (int lane = 0; lane < kBatchSize; ++lane) {
      bool const missing = (stencilGlobalNodes[h + kTriangleNodes][lane] == kSentinelIndex);
      staging[lane] = missing ? 1_r : 0_r;
      anyMissingOppositeNode = anyMissingOppositeNode || missing;
    }
    missingOppositeNode[h] = Load<V>(staging);
  }

  NdArray<BatchSymMatrix2x2<kBatchSize>, kBendingStencilNodes, kSpaceDim3> db_dx MOCHI_NO_INIT;
  if (!anyMissingOppositeNode) {
    for (int i = 0; i < kSpaceDim3; ++i) {
      db_dx[0][i] = db_dv[2][i] - db_dv[0][i] - db_dv[5][i];
      db_dx[1][i] = db_dv[0][i] - db_dv[1][i] - db_dv[3][i];
      db_dx[2][i] = db_dv[1][i] - db_dv[2][i] - db_dv[4][i];
      db_dx[3][i] = db_dv[3][i];
      db_dx[4][i] = db_dv[4][i];
      db_dx[5][i] = db_dv[5][i];
    }
    return db_dx;
  }

  V const one{1_r};
  V const oppositeNode0Present = one - missingOppositeNode[0];
  V const oppositeNode1Present = one - missingOppositeNode[1];
  V const oppositeNode2Present = one - missingOppositeNode[2];
  for (int i = 0; i < kSpaceDim3; ++i) {
    db_dx[0][i] = db_dv[2][i] - db_dv[0][i] - missingOppositeNode[0] * db_dv[3][i] +
        missingOppositeNode[1] * db_dv[4][i] - oppositeNode2Present * db_dv[5][i];
    db_dx[1][i] = db_dv[0][i] - db_dv[1][i] - oppositeNode0Present * db_dv[3][i] -
        missingOppositeNode[1] * db_dv[4][i] + missingOppositeNode[2] * db_dv[5][i];
    db_dx[2][i] = db_dv[1][i] - db_dv[2][i] + missingOppositeNode[0] * db_dv[3][i] -
        oppositeNode1Present * db_dv[4][i] - missingOppositeNode[2] * db_dv[5][i];
    db_dx[3][i] = oppositeNode0Present * db_dv[3][i];
    db_dx[4][i] = oppositeNode1Present * db_dv[4][i];
    db_dx[5][i] = oppositeNode2Present * db_dv[5][i];
  }
  return db_dx;
}

/**************************************************************************************************
  Bending residual and dresidual.
*/

/// @brief Adds the bending residual of the bending moment @p moment = ∂ψ/∂κ, in contravariant
/// components (see @ref DPsiSVK).
template <int kBatchSize>
MOCHI_FORCE_INLINE void AddBendingResidual(
    NdArray<BatchSymMatrix2x2<kBatchSize>, kBendingStencilNodes, kSpaceDim3> const& db_dx,
    BatchReal2x2<kBatchSize> const& moment,
    BatchReal<kBatchSize> referenceArea,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs>& outRes) {
  // dψ/db = -dψ/dκ because κ = B - b.
  BatchSymMatrix2x2<kBatchSize> const dpsi = Sym2x2Components(-moment);
  for (int a = 0; a < kBendingStencilNodes; ++a) {
    for (int i = 0; i < kSpaceDim3; ++i) {
      outRes[a * kSpaceDim3 + i] += referenceArea * ColonSym2x2(db_dx[a][i], dpsi);
    }
  }
}

/// @brief Adds the bending material stiffness of the tangent @p d2psi (∂²ψ/∂κ², in the reduced
/// layout of @ref D2PsiSVKSym2x2).
template <int kBatchSize>
MOCHI_FORCE_INLINE void AddBendingDResidual(
    NdArray<BatchSymMatrix2x2<kBatchSize>, kBendingStencilNodes, kSpaceDim3> const& db_dx,
    BatchSymMatrix3x3<kBatchSize> d2psi,
    BatchReal<kBatchSize> referenceArea,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs * kBendingStencilDofs>& outDRes) {
  // Pre-absorb referenceArea into d2psi.
  d2psi *= referenceArea;
  for (int trialNode = 0; trialNode < kBendingStencilNodes; ++trialNode) {
    NdArray<BatchSymMatrix2x2<kBatchSize>, kSpaceDim3> tangentApplied MOCHI_NO_INIT;
    for (int j = 0; j < kSpaceDim3; ++j) {
      tangentApplied[j] = details::ApplySym2x2Tangent<kBatchSize>(d2psi, db_dx[trialNode][j]);
    }
    for (int testNode = 0; testNode <= trialNode; ++testNode) {
      for (int i = 0; i < kSpaceDim3; ++i) {
        BatchSymMatrix2x2<kBatchSize> const& test = db_dx[testNode][i];
        int const outBase =
            (testNode * kSpaceDim3 + i) * kBendingStencilDofs + trialNode * kSpaceDim3;
        for (int j = 0; j < kSpaceDim3; ++j) {
          outDRes[outBase + j] += ColonSym2x2(test, tangentApplied[j]);
        }
      }
    }
  }

  // NOTE: The geometric bending stiffness is omitted here, following recommendations from the
  // graphics literature, e.g., Section 10.4.2 of
  // https://www.tkim.graphics/DYNAMIC_DEFORMABLES/DynamicDeformables.pdf, which recommends an
  // analogous simplification to the tangent of a related bending formulation.
}

/**************************************************************************************************
  Plasticity of a quadratic shell energy with linear isotropic hardening, shared by membrane and
  bending. For a covariant strain E (membrane strain ε or curvature strain κ) with the elastic
  energy ½|E|²_C, |X|²_C = X:C:X of the SVK form with Lamé parameters (λ, μ), the stress
  N = C:(E − Eₚ) of the elastic strain E − Eₚ, with the plastic strain Eₚ, is bounded by the yield
  criterion |N|_C⁻¹ ≤ R, with associative flow of Eₚ. The yield radius R = √(2W_y) + H·Ēₚ grows
  from that of the yield energy density W_y with the accumulated plastic strain Ēₚ = Σ|ΔEₚ|_C, with
  the hardening modulus H = φ / (1 − φ), where φ ∈ [0, 1) is the fraction of the elastic stiffness
  retained after yield.

  Within a step, the committed Eₚ,ₙ and Ēₚ,ₙ are fixed, and the energy is the incremental potential
  of a backward Euler step of the flow,
    W(E) = min_ΔEₚ ½|E − Eₚ,ₙ − ΔEₚ|²_C + Rₙ·|ΔEₚ|_C + ½H·|ΔEₚ|²_C,
    Rₙ = √(2W_y) + H·Ēₚ,ₙ,
  whose minimizer is the radial return ΔEₚ = θ·K of the trial elastic strain K = E − Eₚ,ₙ, with
  r = |K|_C, the plastic increment Δγ = max(r − Rₙ, 0) / (1 + H) and the flow fraction θ = Δγ/r.
  Then W = ½(r − Δγ)² + Rₙ·Δγ + ½H·Δγ², the stress is s·T with T = C:K and s = 1 − θ, and the
  tangent is s·C − Rₙ/((1 + H)·r³)·T⊗T beyond the yield surface, whose stiffness along T is φ.

  Stiffness damping acts on the elastic strain alone, so it does not resist plastic flow. With the
  factor f = β/dt and the stage-start strain E₀, its stress f·(N(E) − N(E₀)) is β times the backward
  Euler rate of N = C:(E − Eₚ), with both stresses returned from the same committed state. (E₀ can
  lie beyond the committed yield surface in multistep and multistage methods.) Its potential
  f·[W(E) − W(E₀) − N(E₀):(E − E₀)] is nonnegative and convex, since W is convex, and its tangent is
  f times that of W. The return does not see the damping stress, so yield is tested on N alone.
*/

/// @brief Plasticity of a quadratic energy of a batch of shell elements (see above).
template <int kBatchSize>
struct BatchShellPlasticity {
  /// Yield energy density W_y > 0, the maximum elastic energy per unit reference area before any
  /// hardening, which sets the onset of yield [J/m²].
  real yieldEnergyDensity;

  /// Fraction φ ∈ [0, 1) of the elastic stiffness retained after yield.
  real postYieldStiffnessFraction;

  /// Committed plastic strain Eₚ,ₙ of each lane, in the covariant [00, 01, 11] components of the
  /// reference triangle, like the strain.
  BatchSymMatrix2x2<kBatchSize> plasticStrain;

  /// Committed accumulated plastic strain Ēₚ,ₙ = Σ|ΔEₚ|_C of each lane [√(J/m²)].
  BatchReal<kBatchSize> accumulatedPlasticStrain;
};

/// @brief Gathers the plastic state of a batch of elements, stored per element as in
/// @ref BatchShellPlasticity.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchShellPlasticity<kBatchSize> GatherShellPlasticity(
    real yieldEnergyDensity,
    real postYieldStiffnessFraction,
    Span<Real3 const> plasticStrain,
    Span<real const> accumulatedPlasticStrain,
    NdArray<int, kBatchSize> const& elemIndices) {
  using V = BatchReal<kBatchSize>;
  BatchShellPlasticity<kBatchSize> out MOCHI_NO_INIT;
  out.yieldEnergyDensity = yieldEnergyDensity;
  out.postYieldStiffnessFraction = postYieldStiffnessFraction;
  alignas(alignof(V)) real staging[V::kSize]{};
  for (int c = 0; c < 3; ++c) {
    for (int b = 0; b < kBatchSize; ++b) {
      staging[b] = plasticStrain[elemIndices[b]][c];
    }
    out.plasticStrain[c] = Load<V>(staging);
  }
  for (int b = 0; b < kBatchSize; ++b) {
    staging[b] = accumulatedPlasticStrain[elemIndices[b]];
  }
  out.accumulatedPlasticStrain = Load<V>(staging);
  return out;
}

/// @brief Trial state of the radial return of shell plasticity (see above).
template <int kBatchSize>
struct ShellPlasticTrial {
  BatchReal2x2<kBatchSize> trialStrain; ///< Covariant trial elastic strain K = E − Eₚ,ₙ.
  BatchReal2x2<kBatchSize> mixedStrain; ///< Mixed trial elastic strain A⁻¹K.
  BatchReal<kBatchSize> norm; ///< Trial norm r = |K|_C.
  BatchReal<kBatchSize> yieldRadius; ///< Committed yield radius Rₙ.
  BatchReal<kBatchSize> increment; ///< Plastic increment Δγ = max(r − Rₙ, 0) / (1 + H).
  BatchReal<kBatchSize> scale; ///< Return factor s = 1 − Δγ/r ∈ (0, 1].
  BatchReal<kBatchSize> flowFraction; ///< Flow fraction θ = Δγ/r ∈ [0, 1).
};

/// @brief Hardening modulus H = φ / (1 − φ) of the post-yield stiffness fraction φ.
[[nodiscard]] constexpr real PlasticHardeningModulus(real postYieldStiffnessFraction) {
  return postYieldStiffnessFraction / (1_r - postYieldStiffnessFraction);
}

/// @brief Trial state of the radial return of shell plasticity at the covariant strain @p strain E,
/// with the SVK Lamé parameters @p lambda and @p mu of C.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE ShellPlasticTrial<kBatchSize> ComputeShellPlasticTrial(
    BatchReal2x2<kBatchSize> const& strain,
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> lambda,
    BatchReal<kBatchSize> mu,
    BatchShellPlasticity<kBatchSize> const& plasticity) {
  using V = BatchReal<kBatchSize>;
  MOCHI_ASSERT_VERBOSE(
      plasticity.yieldEnergyDensity > 0_r, "The yield energy density must be positive.");
  MOCHI_ASSERT_VERBOSE(
      plasticity.postYieldStiffnessFraction >= 0_r && plasticity.postYieldStiffnessFraction < 1_r,
      "The post-yield stiffness fraction must be in [0, 1).");
  real const hardening = PlasticHardeningModulus(plasticity.postYieldStiffnessFraction);
  BatchSymMatrix2x2<kBatchSize> const& plasticStrain = plasticity.plasticStrain;
  ShellPlasticTrial<kBatchSize> out;
  out.trialStrain = strain - SymMatrix2x2(plasticStrain[0], plasticStrain[1], plasticStrain[2]);
  out.mixedStrain = Dot(AInv, out.trialStrain);
  V const tr = Trace(out.mixedStrain);
  V const twiceEnergy =
      lambda * tr * tr + V{2_r} * mu * Trace(Dot(out.mixedStrain, out.mixedStrain));
  out.norm = Sqrt(Max(twiceEnergy, V{0_r}));
  // Form the radius without overflowing 2 W_y for large finite thresholds.
  out.yieldRadius = V{Sqrt(2_r) * Sqrt(plasticity.yieldEnergyDensity)} +
      V{hardening} * plasticity.accumulatedPlasticStrain;
  V const invOnePlusH{1_r / (1_r + hardening)};
  V const excess = Max(out.norm - out.yieldRadius, V{0_r});
  out.increment = excess * invOnePlusH;
  // s = (H·r + Rₙ)/((1 + H)·r) and θ = (r − Rₙ)/((1 + H)·r) beyond the yield surface, without the
  // cancellation of 1 − θ or 1 − s. Elastic lanes, including r = 0, divide by Rₙ > 0 instead.
  V const isYielded = out.norm > out.yieldRadius;
  V const invScaledNorm = invOnePlusH / Max(out.norm, out.yieldRadius);
  out.scale =
      Select(isYielded, (V{hardening} * out.norm + out.yieldRadius) * invScaledNorm, V{1_r});
  out.flowFraction = Select(isYielded, excess * invScaledNorm, V{0_r});
  return out;
}

// Roundoff in E − Eₚ scales with the plastic strain as well as the yield radius. The accumulated
// strain bounds |Eₚ|_C without another metric contraction. Cap the allowance so that long cyclic
// histories cannot arbitrarily widen the nearly elastic band during continued plastic loading.
inline real constexpr kPlasticYieldRoundoff = 16_r * std::numeric_limits<real>::epsilon();
inline real constexpr kMaxPlasticYieldRelativeTol = 5e-4_r;

/// @brief Energy density, stress and material tangent of shell plasticity.
template <int kBatchSize>
struct ShellPlasticResponseResult {
  BatchDouble<kBatchSize> energy; ///< Incremental potential W [J/m²].
  BatchReal2x2<kBatchSize> stress; ///< Stress N = ∂W/∂E, contravariant (see @ref DPsiSVK).
  /// Consistent tangent ∂²W/∂E², in the reduced layout of @ref D2PsiSVKSym2x2.
  BatchSymMatrix3x3<kBatchSize> tangent;
};

/// @brief Incremental potential of shell plasticity at the covariant strain @p strain, with its
/// stress and, if @p evalTangent, its consistent tangent (see @ref BatchShellPlasticity).
///
/// @param[in] lambda, mu SVK Lamé parameters of C: (λ, μ) for membrane, (α, ½β) for bending.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE ShellPlasticResponseResult<kBatchSize> ShellPlasticResponse(
    BatchReal2x2<kBatchSize> const& strain,
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> lambda,
    BatchReal<kBatchSize> mu,
    BatchShellPlasticity<kBatchSize> const& plasticity,
    bool evalTangent) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  real const hardening = PlasticHardeningModulus(plasticity.postYieldStiffnessFraction);
  auto const trial = ComputeShellPlasticTrial<kBatchSize>(strain, AInv, lambda, mu, plasticity);
  V const dGamma = trial.increment;

  ShellPlasticResponseResult<kBatchSize> out;
  // ½(r − Δγ)² + Rₙ·Δγ + ½H·Δγ², which is ½r² within the yield surface. Its nonnegative terms
  // avoid the cancellation of ½r² − ½(1 + H)·Δγ².
  V const elasticNorm = trial.scale * trial.norm;
  out.energy = StaticCast<Vd>(V{0.5_r} * elasticNorm * elasticNorm) +
      StaticCast<Vd>(trial.yieldRadius * dGamma) +
      StaticCast<Vd>(V{0.5_r * hardening} * dGamma * dGamma);
  BatchReal2x2<kBatchSize> const T = DPsiSVK<kBatchSize>(trial.mixedStrain, AInv, lambda, mu);
  out.stress = trial.scale * T;
  if (evalTangent) {
    out.tangent = D2PsiSVKSym2x2<kBatchSize>(AInv, trial.scale * lambda, trial.scale * mu);
    // Yielded lanes lose the stiffness Rₙ/((1 + H)·r)·n⊗n along their trial stress direction
    // n = T/r, which leaves them φ·C along it. Lanes within rounding of the yield surface, such as
    // those that a step's return leaves on it, keep it. They stay nearly elastic (s ≈ 1), to
    // predict the elastic unloading that follows yield. With the zero radial stiffness of perfect
    // plasticity, Newton can otherwise explode on such unloading.
    V const tolerance =
        Min(V{kPlasticYieldRoundoff} * (trial.yieldRadius + plasticity.accumulatedPlasticStrain),
            V{kMaxPlasticYieldRelativeTol} * trial.yieldRadius);
    V const isYieldedBeyondRounding = trial.norm > trial.yieldRadius + tolerance;
    V const invNorm = V{1_r} / Max(trial.norm, trial.yieldRadius);
    V const radialScale = Select(
        isYieldedBeyondRounding, trial.yieldRadius * V{1_r / (1_r + hardening)} * invNorm, V{0_r});
    BatchSymMatrix2x2<kBatchSize> const nSym = invNorm * Sym2x2Components(T);
    out.tangent -= OuterSym(radialScale * nSym, nSym);
  }
  return out;
}

/// @brief Radial return of shell plasticity at the covariant strain @p strain: @p plasticity with
/// the plastic state Eₚ = Eₚ,ₙ + θ·K, Ēₚ = Ēₚ,ₙ + Δγ that the step from its committed state reaches
/// there (see @ref BatchShellPlasticity).
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchShellPlasticity<kBatchSize> ReturnShellPlasticState(
    BatchReal2x2<kBatchSize> const& strain,
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> lambda,
    BatchReal<kBatchSize> mu,
    BatchShellPlasticity<kBatchSize> plasticity) {
  auto const trial = ComputeShellPlasticTrial<kBatchSize>(strain, AInv, lambda, mu, plasticity);
  plasticity.plasticStrain += trial.flowFraction * Sym2x2Components(trial.trialStrain);
  plasticity.accumulatedPlasticStrain += trial.increment;
  return plasticity;
}

/**************************************************************************************************
  Top-level shell work.
*/

/// @brief Compute combined membrane + bending work for a batch of shell elements.
///
/// @param[in] stencilGlobalNodes  Per-lane array of 6 global node indices.
/// @param[in] meshNodes  Global mesh node coordinates.
/// @param[in] disp  Batched 18-DoF displacement vector (6 nodes × 3 spatial).
/// @param[out] outEnergy  If non-null, accumulates per-element energy.
/// @param[out] outRes  If non-null, accumulates per-element residual.
/// @param[out] outDRes  If non-null, accumulates per-element stiffness.
/// @param[in] membraneLambda  Membrane Lamé first parameter [Pa·m].
/// @param[in] membraneMu  Membrane Lamé second parameter [Pa·m].
/// @param[in] bendingAlpha  Bending stiffness first parameter [Pa·m³].
/// @param[in] bendingBeta  Bending stiffness second parameter [Pa·m³].
/// @param[in] membraneCollapseBarrierStiffness  Stiffness k ≥ 0 of the membrane collapse barrier
///   k·⟨tr(C⁻¹) − 2⟩³ per unit reference area [Pa·m]; skipped when zero. Its stiffness uses a
///   PSD Gauss–Newton approximation, and it is excluded from stiffness damping. Once tr(C⁻¹)
///   exceeds 2¹⁶ in single precision (2¹²⁸ in double), about a 2⁻⁸ (2⁻⁶⁴) stretch under uniaxial
///   compression, its energy continues linearly in 1/tr(C⁻¹) and its stiffness saturates, to avoid
///   overflow; the residual stays the exact derivative of the energy unless tr C or det A
///   underflows.
/// @param[in] membraneStrainStiffeningStiffness  Stiffness k ≥ 0 of the membrane strain-stiffening
///   energy k·Σᵢ⟨εᵢ⟩³ per unit reference area [Pa·m], with eigenvalues εᵢ of the mixed membrane
///   strain; skipped when zero. It is convex in the deformation, so its exact stiffness is PSD, and
///   it is excluded from stiffness damping.
/// @param[in] projectPsd  If true, project membrane geometric stiffness to be PSD.
/// @param[in] stiffnessDampingFactor  β/dt factor for stiffness damping (dimensionless). Unified
///   into the elastic response by scaling the material stiffnesses to (1+factor)·k and using
///   modified strains ε − (factor/(1+factor))·ε₀ (ε₀ = stage-start strain). In plastic modes, it
///   damps only the elastic strain (see @ref BatchShellPlasticity).
/// @param[in] stageStartDisp  Stage-start displacements for stiffness damping (18-DoF batched;
///   required when @p stiffnessDampingFactor > 0, may be null otherwise).
/// @param[in] membranePlasticity  If non-null, the SVK membrane energy is plastic, with the
///   incremental potential of a step from its committed plastic strain (see
///   @ref BatchShellPlasticity). The collapse barrier and strain stiffening stay elastic functions
///   of the total strain, outside the return.
/// @param[in] bendingPlasticity  If non-null, bending is plastic, with the incremental potential of
///   a step from its committed plastic curvature strain (see @ref BatchShellPlasticity).
template <int kBatchSize>
bool ShellWork(
    NdArray<int, kBendingStencilNodes, kBatchSize> const& stencilGlobalNodes,
    Span<Real3 const> meshNodes,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs> const& disp,
    BatchDouble<kBatchSize>* outEnergy,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs>* outRes,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs * kBendingStencilDofs>* outDRes,
    real membraneLambda,
    real membraneMu,
    real bendingAlpha,
    real bendingBeta,
    real membraneCollapseBarrierStiffness,
    real membraneStrainStiffeningStiffness,
    bool projectPsd,
    real stiffnessDampingFactor = 0_r,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs> const* stageStartDisp = nullptr,
    BatchShellPlasticity<kBatchSize> const* membranePlasticity = nullptr,
    BatchShellPlasticity<kBatchSize> const* bendingPlasticity = nullptr);

/// @brief Radial return of the membrane and bending plasticity of a batch of shell elements at the
/// displacement @p disp: advances the committed plastic state of each non-null plasticity to the
/// one that a step ending there reaches (see @ref ReturnShellPlasticState). The membrane return
/// reads only the triangle nodes.
///
/// @param[in] stencilGlobalNodes, meshNodes, disp, membraneLambda, membraneMu, bendingAlpha,
///   bendingBeta  As in @ref ShellWork.
/// @param[in,out] membranePlasticity, bendingPlasticity  Plasticity to advance, or null.
template <int kBatchSize>
void ReturnShellPlasticity(
    NdArray<int, kBendingStencilNodes, kBatchSize> const& stencilGlobalNodes,
    Span<Real3 const> meshNodes,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs> const& disp,
    real membraneLambda,
    real membraneMu,
    real bendingAlpha,
    real bendingBeta,
    BatchShellPlasticity<kBatchSize>* membranePlasticity,
    BatchShellPlasticity<kBatchSize>* bendingPlasticity);

} // namespace mochi::fem
