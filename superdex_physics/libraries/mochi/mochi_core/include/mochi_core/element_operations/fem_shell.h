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
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>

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
  Membrane strain stiffening, ψ = k·Σᵢ⟨εᵢ⟩³ for eigenvalues εᵢ of the mixed membrane strain ε.
*/

namespace details {

/// @brief Symmetric Kronecker product of symmetric 2x2 tensors y and a, in the reduced layout
/// of @ref D2PsiStrainStiffeningSym2x2. It represents the bilinear form ½ tr(y·δ₁·a·δ₂ +
/// a·δ₁·y·δ₂).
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
/// strain, in contravariant components.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal2x2<kBatchSize> DPsiStrainStiffening(
    MixedStrainPositivePart<kBatchSize> const& part,
    BatchReal2x2<kBatchSize> const& AInv,
    BatchReal<kBatchSize> stiffness) {
  using V = BatchReal<kBatchSize>;
  return (V{3_r} * stiffness) * Dot(Dot(part.epsPlus, part.epsPlus), AInv);
}

/// @brief Second derivative of @ref PsiStrainStiffening with respect to the fully covariant strain,
/// as the exact tangent 6k·(a·ε₊A⁻¹ ⊛ A⁻¹ + b·P₀A⁻¹ ⊗ P₀A⁻¹), which is PSD because a, b ≥ 0.
///
/// @details In reduced form: rows and columns are the [00, 01, 11] components, and the six entries
/// are [C00, C11, C22, C01, C02, C12]. It applies to strains with a doubled 01 component.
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
  Plasticity of the membrane and the bending (see resultant_plasticity.h), per unit reference area.
*/

/// @brief Plasticity of the membrane or the bending of a batch of shell elements. The plastic
/// strain has the components of the strains of @ref ShellWork, which are dimensionless for the
/// membrane and in [1/m] for the bending. The yield energy density is in [J/m²], and the
/// accumulated plastic strain in [√(J/m²)].
template <int kBatchSize>
using BatchShellPlasticity = BatchPlasticity<kBatchSize, kTriangleNodes>;

/**************************************************************************************************
  Top-level shell work.
*/

/// @brief Compute combined membrane + bending work for a batch of shell elements.
///
/// @details Edge f is opposite to node f, and hinge f is the same edge, where the triangle meets
/// the neighbor with node f + 3. The membrane strain and the curvature strain have one component
/// per edge, in the basis 2A ∇λ_f ⊗ ∇λ_f of the reference area A and the barycentric coordinates
/// λ_f:
/// - Membrane: −(e_j · e_k − E_j · E_k) / 4A, for the other two edges e_j, e_k, which are E_j, E_k
///   at rest.
/// - Bending: (C_f − c_f) / 2A, for the curvature c_f [m] of the hinge, which is C_f at rest. The
///   curvature is 2 tan(θ/2) times the height of the triangle over the hinge, for the angle θ
///   between the normals of the two triangles. It's positive if they fold towards their normals.
///
/// @param[in] stencilGlobalNodes  Per-lane array of 6 global node indices. Missing neighbors are
///   @ref kSentinelIndex.
/// @param[in] meshNodes  Global mesh node coordinates.
/// @param[in] disp  Batched 18-DoF displacement vector (6 nodes × 3 spatial). Must be finite for
///   missing neighbors, too.
/// @param[out] outEnergy  If non-null, accumulates per-element energy.
/// @param[out] outRes  If non-null, accumulates per-element residual.
/// @param[in,out] outDRes  If non-null, accumulates per-element stiffness. Must be symmetric.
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
/// @param[in] stiffnessDampingFactor  β/dt factor for stiffness damping (dimensionless). It adds
///   factor·K(ε − ε₀) to the stress Kε of a mode, for its strain ε₀ at the start of the stage. In
///   plastic modes, it damps only the elastic strain (see resultant_plasticity.h).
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
/// one that a step ending there reaches (see @ref ReturnPlasticState). The membrane return
/// depends only on the triangle nodes.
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
