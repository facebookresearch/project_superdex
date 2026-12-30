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

#include <mochi_core/element_operations/fem_shell.h>

#include <mochi_core/materials/material_params_utils.h>
#include <mochi_core/utils/batch_config.h>
#include <mochi_core/utils/batch_gather.h>

namespace mochi::fem {

// Regularization constants of the membrane collapse barrier (see ShellWork). Its energy and
// residual are exact until g ≈ gMax = 2¹⁶ in single precision (2¹²⁸ in double), and its tangent
// adds ε = gMax⁻⁵ to u⁵. This bounds the residual and tangent by O(k·gMax⁴) and O(k·gMax⁵), far
// from overflow, and the energy by 4k·A·gMax³.
static real constexpr kMembraneCollapseBarrierInvMaxG =
    MOCHI_USE_DOUBLE_PRECISION ? 0x1p-128_r : 0x1p-16_r;
static real constexpr kMembraneCollapseBarrierDResEps =
    Sqr(Sqr(kMembraneCollapseBarrierInvMaxG)) * kMembraneCollapseBarrierInvMaxG;

/**************************************************************************************************
  Tensors of the reference triangle.

  A symmetric tensor T in the plane of the triangle has one component T_f per edge f, in the basis
  2A ∇λ_f ⊗ ∇λ_f of its area A and the barycentric coordinates λ_f of the nodes opposite to the
  edges. With j, k = f + 1, f + 2 (modulo 3) and the cotangents cot_f = −2A ∇λ_j · ∇λ_k of the
  angles, I_f = cot_f,    tr T = Σ_f (cot_j + cot_k) T_f,    det T = T₀T₁ + T₁T₂ + T₂T₀.

  The membrane strain and the curvature strain have this form (see @ref ShellWork). Their St.
  Venant-Kirchhoff energy density ½λ tr(T)² + μ T:T = ½(λ + 2μ) tr(T)² − 2μ det T has two kinds of
  derivatives: the moments, with respect to T_f, and the edge forces, with respect to T_j + T_k. For
  the membrane strain, T_j + T_k is the change of the squared length of edge f, divided by 4A.
*/

/// @brief The edges of a bending stencil. Edge f < 3 is opposite to node f, and goes from node f +
/// 1 to node f + 2 (modulo 3). Edge f + 3 goes from node f + 1 to the neighbor node f + 3.
template <int kBatchSize>
using StencilEdges = NdArray<BatchReal3<kBatchSize>, kBendingStencilNodes>;

template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE StencilEdges<kBatchSize> ComputeStencilEdges(
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs> const& pos) {
  StencilEdges<kBatchSize> edges MOCHI_NO_INIT;
  for (int f = 0; f < kTriangleNodes; ++f) {
    int const start = (f + 1) % 3, end = (f + 2) % 3;
    for (int d = 0; d < kSpaceDim3; ++d) {
      edges[f][d] = pos[end * kSpaceDim3 + d] - pos[start * kSpaceDim3 + d];
      edges[f + 3][d] = pos[(f + 3) * kSpaceDim3 + d] - pos[start * kSpaceDim3 + d];
    }
  }
  return edges;
}

namespace {
/// @brief Shape of the reference triangle.
template <int kBatchSize>
struct TriangleShape {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  BatchReal<kBatchSize> area;
  BatchReal<kBatchSize> invTwiceArea;
  BatchReal3<kBatchSize> cot; ///< Cotangents of the angles.
  BatchReal3<kBatchSize> cotSum; ///< cot_j + cot_k.
};

template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal<kBatchSize> Trace(
    TriangleShape<kBatchSize> const& shape,
    BatchReal3<kBatchSize> const& tensor) {
  return Dot(shape.cotSum, tensor);
}

template <class V>
[[nodiscard]] MOCHI_FORCE_INLINE V Determinant(NdArray<V, 3> const& tensor) {
  return tensor[0] * tensor[1] + tensor[2] * (tensor[0] + tensor[1]);
}

/// @brief The sums T_j + T_k of the components of a tensor T, for each edge f.
template <class V>
[[nodiscard]] MOCHI_FORCE_INLINE NdArray<V, 3> PairSums(NdArray<V, 3> const& tensor) {
  return {tensor[1] + tensor[2], tensor[2] + tensor[0], tensor[0] + tensor[1]};
}

/// @brief Stiffness K of a St. Venant-Kirchhoff energy of a strain tensor, per unit area.
template <int kBatchSize>
struct ShellStiffness {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  using V = BatchReal<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;

  TriangleShape<kBatchSize> const& shape;
  real lambda;
  real mu;

  /// Twice the energy density of @p strain.
  [[nodiscard]] MOCHI_FORCE_INLINE V NormSqr(V3 const& strain) const {
    return V{lambda + 2_r * mu} * Sqr(Trace(shape, strain)) - V{4_r * mu} * Determinant(strain);
  }

  /// Moments of @p strain.
  [[nodiscard]] MOCHI_FORCE_INLINE V3 operator*(V3 const& strain) const {
    return (V{lambda + 2_r * mu} * Trace(shape, strain)) * shape.cotSum -
        V{2_r * mu} * PairSums(strain);
  }

  /// Edge forces of @p strain.
  [[nodiscard]] MOCHI_FORCE_INLINE V3 EdgeForces(V3 const& strain) const {
    return (V{lambda + 2_r * mu} * Trace(shape, strain)) * shape.cot - V{2_r * mu} * strain;
  }
};

/// @brief Gradients of the hinge curvatures with respect to the node positions.
template <int kBatchSize>
struct HingeGradients {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  /// Triangle nodes, as [node][dim][hinge].
  NdArray<BatchReal3<kBatchSize>, kTriangleNodes, kSpaceDim3> triangle;

  /// Neighbor nodes, as [hinge][dim], because only their own hinge depends on them.
  NdArray<BatchReal3<kBatchSize>, kTriangleNodes> neighbors;
};
} // namespace

/// @brief Length of the normal @p n of a triangle, which is twice its area.
///
/// @details The floor avoids divisions by zero for collapsed triangles, including those of padding
/// lanes.
template <class V>
[[nodiscard]] static MOCHI_FORCE_INLINE V NormalLength(NdArray<V, 3> const& n) {
  return Sqrt(Max(NormSqr(n), V{std::numeric_limits<real>::min()}));
}

template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE TriangleShape<kBatchSize> ComputeTriangleShape(
    StencilEdges<kBatchSize> const& refEdges) {
  using V = BatchReal<kBatchSize>;
  TriangleShape<kBatchSize> out MOCHI_NO_INIT;
  V const twiceArea = NormalLength(Cross(refEdges[0], refEdges[1]));
  out.area = V{0.5_r} * twiceArea;
  out.invTwiceArea = V{1_r} / twiceArea;
  for (int f = 0; f < kTriangleNodes; ++f) {
    out.cot[f] = -out.invTwiceArea * Dot(refEdges[(f + 1) % 3], refEdges[(f + 2) % 3]);
  }
  out.cotSum = PairSums(out.cot);
  return out;
}

/// @brief The matrix k a⊗a + d I − c 1⊗1.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BatchReal3x3<kBatchSize> StiffnessMatrix(
    BatchReal3<kBatchSize> const& a,
    BatchReal<kBatchSize> k,
    BatchReal<kBatchSize> d,
    BatchReal<kBatchSize> c) {
  auto const ka = k * a;
  BatchReal3x3<kBatchSize> out MOCHI_NO_INIT;
  for (int f = 0; f < kTriangleNodes; ++f) {
    out[f][f] = ka[f] * a[f] + (d - c);
    for (int g = 0; g < f; ++g) {
      out[f][g] = ka[f] * a[g] - c;
      out[g][f] = out[f][g];
    }
  }
  return out;
}

/// @brief Tangent of the edge forces of a mode with respect to T_j + T_k (see @ref ModeResponse).
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BatchReal3x3<kBatchSize> EdgeForceTangent(
    ShellStiffness<kBatchSize> const& stiffness,
    ModeResponse<kBatchSize, kTriangleNodes> const& response,
    bool isPlastic) {
  using V = BatchReal<kBatchSize>;
  auto const& [shape, lambda, mu] = stiffness;
  V const scale = response.isotropic + response.radial;
  auto out = StiffnessMatrix<kBatchSize>(
      shape.cot, scale * V{lambda + 2_r * mu}, scale * V{2_r * mu}, scale * V{mu});
  if (isPlastic) {
    auto const n = stiffness.EdgeForces(response.direction);
    out -= Outer(response.radial * n, n);
  }
  return out;
}

/// @brief Tangent of the moments of a mode with respect to T_f (see @ref ModeResponse).
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BatchReal3x3<kBatchSize> MomentTangent(
    ShellStiffness<kBatchSize> const& stiffness,
    ModeResponse<kBatchSize, kTriangleNodes> const& response,
    bool isPlastic) {
  using V = BatchReal<kBatchSize>;
  auto const& [shape, lambda, mu] = stiffness;
  V const scale = response.isotropic + response.radial;
  auto out = StiffnessMatrix<kBatchSize>(
      shape.cotSum, scale * V{lambda + 2_r * mu}, scale * V{2_r * mu}, scale * V{2_r * mu});
  if (isPlastic) {
    auto const n = stiffness * response.direction;
    out -= Outer(response.radial * n, n);
  }
  return out;
}

/// @brief Membrane strain (see @ref ShellWork). It comes from the edges of the displacement,
/// because the difference of the products of the current and the reference edges would lose small
/// strains to rounding.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BatchReal3<kBatchSize> MembraneStrain(
    TriangleShape<kBatchSize> const& shape,
    StencilEdges<kBatchSize> const& refEdges,
    StencilEdges<kBatchSize> const& dispEdges) {
  using V = BatchReal<kBatchSize>;
  V const scale = V{-0.5_r} * shape.invTwiceArea;
  BatchReal3<kBatchSize> out MOCHI_NO_INIT;
  for (int f = 0; f < kTriangleNodes; ++f) {
    int const j = (f + 1) % 3, k = (f + 2) % 3;
    out[f] =
        scale * (Dot(dispEdges[j], refEdges[k]) + Dot(refEdges[j] + dispEdges[j], dispEdges[k]));
  }
  return out;
}

/// @brief Curvatures c_f of the hinges (see @ref ShellWork), and optionally their gradients.
///
/// @details With the unit normals n̂₀ of the triangle and n̂_f of the neighbor, and the height vector
/// u of the triangle over the hinge, c_f = n̂_f · u / |(n̂₀ + n̂_f) / 2|².
///
/// @param[in] edges Edges of the stencil.
/// @param[in] hasNeighbor 1 for each hinge with a neighbor. 0 for the others, which have no
/// curvature and may have any neighbor node.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BatchReal3<kBatchSize> HingeCurvatures(
    StencilEdges<kBatchSize> const& edges,
    BatchReal3<kBatchSize> const& hasNeighbor,
    HingeGradients<kBatchSize>* outGradients = nullptr) {
  using V = BatchReal<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  V const quarter{0.25_r}, one{1_r}, tiny{std::numeric_limits<real>::min()};

  V3 const n0 = Cross(edges[0], edges[1]);
  V const n0Norm = NormalLength(n0);
  V3 const n0Hat = (one / n0Norm) * n0;

  V3 curvatures MOCHI_NO_INIT;
  for (int f = 0; f < kTriangleNodes; ++f) {
    int const start = (f + 1) % 3, end = (f + 2) % 3; // Nodes of the hinge.
    V3 const& hinge = edges[f];
    V3 const& neighborEdge = edges[f + 3];
    V3 const nf = Cross(neighborEdge, hinge);
    V const nfNorm = Norm(nf);
    // The sum of the unit normals, times |n_f|. It stays accurate for sharp folds, unlike
    // 1 + n̂₀ · n̂_f.
    V3 const nSum = nfNorm * n0Hat + nf;
    V const invSum = hasNeighbor[f] / (quarter * NormSqr(nSum) + tiny);
    V const scale = nfNorm * invSum;
    // Any edge from the hinge to node f works as u, because n̂_f is orthogonal to the hinge.
    curvatures[f] = scale * Dot(nf, edges[start]);

    if (outGradients) {
      // Gradients at node f and at the node of the neighbor, i.e. those of 2h tan(θ/2) for a height
      // h. In this order, the products are zero without a neighbor and finite for collapsed
      // triangles.
      V3 const dNode = scale * (nSum - Dot(n0Hat, nf) * n0Hat);
      V3 const dNeighbor = n0Norm * (invSum * nf);
      // Neither rigid motions nor moves of a hinge node along the hinge change the curvature. So
      // the hinge nodes balance the force and the torque of these two gradients. Each splits
      // between them by the projection of its node onto the hinge, which is 0 at the start and 1 at
      // the end.
      V const invHingeSqr = one / (NormSqr(hinge) + tiny);
      V const nodeFraction = -Dot(edges[end], hinge) * invHingeSqr;
      V const neighborFraction = Dot(neighborEdge, hinge) * invHingeSqr;
      for (int i = 0; i < kSpaceDim3; ++i) {
        outGradients->triangle[f][i][f] = dNode[i];
        outGradients->triangle[start][i][f] =
            (nodeFraction - one) * dNode[i] + (neighborFraction - one) * dNeighbor[i];
        outGradients->triangle[end][i][f] =
            -nodeFraction * dNode[i] - neighborFraction * dNeighbor[i];
      }
      outGradients->neighbors[f] = dNeighbor;
    }
  }
  return curvatures;
}

/// @brief Forces F_in e_in − F_out e_out of the edge forces F on each node, whose edges in and out
/// are those that end and start at it.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE NdArray<BatchReal3<kBatchSize>, kTriangleNodes> NodalForces(
    StencilEdges<kBatchSize> const& edges,
    BatchReal3<kBatchSize> const& edgeForces) {
  NdArray<BatchReal3<kBatchSize>, kTriangleNodes> out MOCHI_NO_INIT;
  for (int n = 0; n < kTriangleNodes; ++n) {
    int const edgeIn = (n + 1) % 3, edgeOut = (n + 2) % 3;
    out[n] = edgeForces[edgeIn] * edges[edgeIn] - edgeForces[edgeOut] * edges[edgeOut];
  }
  return out;
}

/**************************************************************************************************
  Optional membrane terms. They add to the energy density, to the edge forces and to the tangent of
  the edge forces or to the stiffness.
*/

/// @brief Strain stiffening k·Σᵢ⟨εᵢ⟩³, with its exact (PSD) tangent.
template <int kBatchSize>
static MOCHI_FORCE_INLINE void AddStrainStiffening(
    TriangleShape<kBatchSize> const& shape,
    BatchReal3<kBatchSize> const& strain,
    BatchReal<kBatchSize> stiffness,
    BatchDouble<kBatchSize>* outEnergyDensity,
    BatchReal3<kBatchSize>* outEdgeForces,
    BatchReal3x3<kBatchSize>* outTangent) {
  using V = BatchReal<kBatchSize>;
  using V2x2 = BatchReal2x2<kBatchSize>;
  // The covariant strain and the inverse metric for the basis x₁ − x₀, x₂ − x₀, divided and
  // multiplied by 2A. In terms of the sums S_f = T_j + T_k, the strain is
  // E₀₀ = S₂, E₁₁ = S₁, 2 E₀₁ = S₁ + S₂ − S₀, so the chain rule gives the edge forces and their
  // tangent.
  V2x2 const covariant = SymMatrix2x2(strain[0] + strain[1], strain[0], strain[0] + strain[2]);
  V2x2 const inverseMetric = SymMatrix2x2(shape.cotSum[1], -shape.cot[0], shape.cotSum[2]);
  auto const positivePart = PositivePart<kBatchSize>(Dot(inverseMetric, covariant));
  if (outEnergyDensity) {
    *outEnergyDensity += PsiStrainStiffening<kBatchSize>(positivePart, stiffness);
  }
  if (outEdgeForces) {
    auto const stress = DPsiStrainStiffening<kBatchSize>(positivePart, inverseMetric, stiffness);
    *outEdgeForces += BatchReal3<kBatchSize>{
        -stress[0][1], stress[1][1] + stress[0][1], stress[0][0] + stress[0][1]};
  }
  if (outTangent) {
    auto const c = D2PsiStrainStiffeningSym2x2<kBatchSize>(positivePart, inverseMetric, stiffness);
    V const d01 = -(c[1] + c[5]), d02 = -(c[1] + c[3]);
    *outTangent += SymToFull3x3(
        BatchSymMatrix3x3<kBatchSize>{
            c[1], c[2] + c[5] - d01, c[0] + c[3] - d02, d01, d02, c[3] + c[4] - d01});
  }
}

/// @brief Collapse barrier k·⟨g⟩³, g = tr(C⁻¹) − 2, with a PSD Gauss–Newton tangent.
///
/// @param[out] outDRes If non-null, accumulates the stiffness of the nodes, only in the upper
/// triangle. @ref AddDResidual mirrors it.
template <int kBatchSize>
static MOCHI_FORCE_INLINE void AddCollapseBarrier(
    TriangleShape<kBatchSize> const& shape,
    StencilEdges<kBatchSize> const& edges,
    BatchReal3<kBatchSize> const& strain,
    BatchReal<kBatchSize> stiffness,
    BatchDouble<kBatchSize>* outEnergyDensity,
    BatchReal3<kBatchSize>* outEdgeForces,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs * kBendingStencilDofs>* outDRes) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;

  // C = I + 2ε is the current metric relative to the reference one. It comes from the current
  // edges, with C_f = −e_j·e_k / 2A and det C = |e₀ × e₁|² / 4A², and tr C − 2 det C = −2 Σ_f C_f
  // (ε_j + ε_k) also from the strain ε. This keeps g accurate both near collapse (small C) and near
  // the reference configuration (small ε).
  V3 C MOCHI_NO_INIT;
  for (int f = 0; f < kTriangleNodes; ++f) {
    C[f] = -shape.invTwiceArea * Dot(edges[(f + 1) % 3], edges[(f + 2) % 3]);
  }
  V const trC = Trace(shape, C);
  V const detC = NormSqr(Cross(edges[0], edges[1])) * Sqr(shape.invTwiceArea);

  // Normalizing by tr C, with u = det C / tr C = 1 / tr(C⁻¹),
  //   g = p / u,  p = max((tr C − 2 det C) / tr C, 0) = max(1 − 2u, 0) ∈ [0, 1],
  // and the edge forces of g are b / u² with b = 2(u·I − C) / tr C, where p and b stay bounded and
  // u ≈ 1 / g → 0 near collapse. Collapse to a point (C = 0) makes p = 0/0, but u ≤ tr C / 4 gives
  // p → 1 along every path, so p saturates wherever the tr C floor is active. This also covers
  // padding lanes, whose outputs are unused.
  V const trCFloor{std::numeric_limits<real>::min()};
  V const invTrC = V{1_r} / Max(trC, trCFloor);
  V const u = detC * invTrC;
  V const p =
      Select(trC >= trCFloor, Max(V{-2_r} * Dot(C, PairSums(strain)) * invTrC, V{0_r}), V{1_r});

  // The exact energy k·p³/u³, force 3k·p²·b/u⁴, and Gauss–Newton tangent 6k·p/u⁵·b⊗b diverge as
  // u → 0. Below u₀ = 1/gMax, the energy continues along its tangent line in u: with
  // ū = max(u, u₀) and p̄ = p(ū), it is k·(p̄³/ū³ + 3p̄²·(ū − u)/ū⁴), and the force 3k·p̄²·b/ū⁴ is its
  // exact derivative while the floors are inactive. The tangent instead adds a constant to u⁵,
  // staying PSD but not exact.
  V const u0{kMembraneCollapseBarrierInvMaxG};
  V const pBar = Select(u >= u0, p, V{1_r - 2_r * kMembraneCollapseBarrierInvMaxG});
  if (outEnergyDensity) {
    // Evaluated as k·ḡ²·(ḡ + 3(ū − u)/ū²) with ḡ = p̄/ū and ū − u set to 0 for u ≥ u₀, which keeps
    // inactive lanes zero when u overflows.
    Vd const uD = StaticCast<Vd>(u);
    Vd const u0D{static_cast<double>(kMembraneCollapseBarrierInvMaxG)};
    Vd const invUBarD = Vd{1.0} / StaticCast<Vd>(Max(u, u0));
    Vd const gBarD = StaticCast<Vd>(pBar) * invUBarD;
    Vd const uGapD = Select(uD >= u0D, Vd{0.0}, u0D - uD);
    *outEnergyDensity +=
        StaticCast<Vd>(stiffness) * gBarD * gBarD * (gBarD + Vd{3.0} * uGapD * Sqr(invUBarD));
  }
  if (outEdgeForces || outDRes) {
    // Near collapse, 2 / tr C is almost too large for its type, so the factor 1 / 2A stays apart.
    V3 const b = (V{2_r} * invTrC) * (u * shape.cot - C);
    V const u4 = Sqr(Sqr(u));
    if (outEdgeForces) {
      V const uBar4 = Max(u4, V{Sqr(Sqr(kMembraneCollapseBarrierInvMaxG))});
      *outEdgeForces += (V{3_r} * stiffness * pBar * pBar / uBar4) * b;
    }
    if (outDRes) {
      // The outer product of the nodal gradient u²·∇g stays PSD near collapse. Adding b⊗b to the
      // tangent of the edge forces would not, because the terms of parallel edges cancel.
      auto const gradient = NodalForces<kBatchSize>(edges, shape.invTwiceArea * b);
      V const scale =
          V{6_r} * shape.area * stiffness * p / (u4 * u + V{kMembraneCollapseBarrierDResEps});
      for (int n = 0; n < kTriangleNodes; ++n) {
        for (int i = 0; i < kSpaceDim3; ++i) {
          V* const row = &(*outDRes)[(n * kSpaceDim3 + i) * kBendingStencilDofs];
          V const scaled = scale * gradient[n][i];
          for (int m = n; m < kTriangleNodes; ++m) {
            for (int j = (m == n) ? i : 0; j < kSpaceDim3; ++j) {
              row[m * kSpaceDim3 + j] += scaled * gradient[m][j];
            }
          }
        }
      }
    }
  }
}

/**************************************************************************************************
  Residual and dresidual.
*/

/// @brief Edge forces with the principal stresses raised to a small positive minimum, which makes
/// their geometric stiffness PSD.
///
/// @details The edge forces are the components of the stress σ, rotated by 90°. So with the
/// principal stresses s₀ ≥ s₁ and the minimum m, the projection is (s₀ − m)/(s₀ − s₁)·(σ − s₁·I) +
/// m·I if s₁ < m < s₀, and m·I if s₀ < m.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BatchReal3<kBatchSize> ProjectToTension(
    TriangleShape<kBatchSize> const& shape,
    BatchReal3<kBatchSize> const& edgeForces) {
  using V = BatchReal<kBatchSize>;
  // The projected matrix is the derivative with respect to the metric, i.e. half of the stress.
  V const minStress{2_r * materials::kMinProjectedEigenvalue};
  V const mean = V{0.5_r} * Trace(shape, edgeForces);
  V const radius = Sqrt(Max(mean * mean - Determinant(edgeForces), V{0_r}));
  V const largest = Max(mean + radius, minStress);
  V const smallest = Min(mean - radius, minStress);
  V const scale =
      (largest - minStress) / Max(largest - smallest, V{std::numeric_limits<real>::min()});
  return scale * (edgeForces - smallest * shape.cot) + minStress * shape.cot;
}

/// @brief Adds the residual of the edge forces of the membrane and the moments of the bending.
template <int kBatchSize>
static MOCHI_FORCE_INLINE void AddResidual(
    StencilEdges<kBatchSize> const& edges,
    HingeGradients<kBatchSize> const& hingeGradients,
    BatchReal3<kBatchSize> const& edgeForces,
    BatchReal3<kBatchSize> const& moments,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs>& outRes) {
  using V = BatchReal<kBatchSize>;
  // An edge force is the derivative with respect to |e_f|² / 4A, and a moment with respect to
  // −c_f / 2A. The area cancels.
  auto const nodalForces = NodalForces<kBatchSize>(edges, V{0.5_r} * edgeForces);
  auto const halfMoments = V{-0.5_r} * moments;
  for (int n = 0; n < kTriangleNodes; ++n) {
    for (int i = 0; i < kSpaceDim3; ++i) {
      outRes[n * kSpaceDim3 + i] +=
          nodalForces[n][i] + Dot(halfMoments, hingeGradients.triangle[n][i]);
      outRes[(n + 3) * kSpaceDim3 + i] += halfMoments[n] * hingeGradients.neighbors[n][i];
    }
  }
}

/// @brief Adds the stiffness of the tangents of the edge forces and the moments, and the geometric
/// stiffness of the edge forces @p edgeForces. Mirrors the upper triangle of @p outDRes at the end.
///
/// @note The geometric bending stiffness is omitted, following recommendations from the graphics
/// literature, e.g., Section 10.4.2 of
/// https://www.tkim.graphics/DYNAMIC_DEFORMABLES/DynamicDeformables.pdf, which recommends an
/// analogous simplification to the tangent of a related bending formulation.
template <int kBatchSize>
static MOCHI_FORCE_INLINE void AddDResidual(
    TriangleShape<kBatchSize> const& shape,
    StencilEdges<kBatchSize> const& edges,
    HingeGradients<kBatchSize> const& hingeGradients,
    BatchReal3x3<kBatchSize> const& membraneTangent,
    BatchReal3x3<kBatchSize> const& bendingTangent,
    BatchReal3<kBatchSize> const& edgeForces,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs * kBendingStencilDofs>& outDRes) {
  using V = BatchReal<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  constexpr int kDofs = kBendingStencilDofs;
  // As in the residual, with one more division by 2A.
  V const scale = V{0.5_r} * shape.invTwiceArea;
  auto const membraneStiffness = scale * membraneTangent;
  auto const bendingStiffness = scale * bendingTangent;

  // Upper triangle. Unrolled, because computing the indices takes more instructions than the
  // products.
  MOCHI_UNROLL_LOOP_N(3)
  for (int a = 0; a < kTriangleNodes; ++a) {
    int const aIn = (a + 1) % 3, aOut = (a + 2) % 3; // Edges that end and start at the node.
    for (int i = 0; i < kSpaceDim3; ++i) {
      V* const row = &outDRes[(a * kSpaceDim3 + i) * kDofs];
      V3 const membrane =
          edges[aIn][i] * membraneStiffness[aIn] - edges[aOut][i] * membraneStiffness[aOut];
      V3 const bending = DotMatVec(bendingStiffness, hingeGradients.triangle[a][i]);
      for (int b = a; b < kTriangleNodes; ++b) {
        int const bIn = (b + 1) % 3, bOut = (b + 2) % 3;
        for (int j = (b == a) ? i : 0; j < kSpaceDim3; ++j) {
          row[b * kSpaceDim3 + j] += membrane[bIn] * edges[bIn][j] -
              membrane[bOut] * edges[bOut][j] + Dot(bending, hingeGradients.triangle[b][j]);
        }
      }
      for (int f = 0; f < kTriangleNodes; ++f) {
        for (int j = 0; j < kSpaceDim3; ++j) {
          row[(f + 3) * kSpaceDim3 + j] += bending[f] * hingeGradients.neighbors[f][j];
        }
      }
    }
  }
  MOCHI_UNROLL_LOOP_N(3)
  for (int f = 0; f < kTriangleNodes; ++f) {
    for (int i = 0; i < kSpaceDim3; ++i) {
      V* const row = &outDRes[((f + 3) * kSpaceDim3 + i) * kDofs];
      for (int g = f; g < kTriangleNodes; ++g) {
        V const bending = bendingStiffness[f][g] * hingeGradients.neighbors[f][i];
        for (int j = (g == f) ? i : 0; j < kSpaceDim3; ++j) {
          row[(g + 3) * kSpaceDim3 + j] += bending * hingeGradients.neighbors[g][j];
        }
      }
    }
  }

  // The geometric stiffness of the edge forces, as springs between the nodes.
  auto const halfForces = V{0.5_r} * edgeForces;
  for (int f = 0; f < kTriangleNodes; ++f) {
    int const j = (f + 1) % 3, k = (f + 2) % 3;
    int const first = Min(j, k) * kSpaceDim3, second = Max(j, k) * kSpaceDim3;
    V const nodal = halfForces[j] + halfForces[k];
    for (int i = 0; i < kSpaceDim3; ++i) {
      outDRes[(f * kSpaceDim3 + i) * (kDofs + 1)] += nodal;
      outDRes[(first + i) * kDofs + second + i] -= halfForces[f];
    }
  }

  // Lower triangle.
  MOCHI_UNROLL_LOOP_N(6)
  for (int n = 0; n < kBendingStencilNodes; ++n) {
    for (int m = n; m < kBendingStencilNodes; ++m) {
      for (int i = 0; i < kSpaceDim3; ++i) {
        for (int j = (m == n) ? i + 1 : 0; j < kSpaceDim3; ++j) {
          int const row = n * kSpaceDim3 + i, col = m * kSpaceDim3 + j;
          outDRes[col * kDofs + row] = outDRes[row * kDofs + col];
        }
      }
    }
  }
}

/**************************************************************************************************
  Gathering.
*/

/// @brief Gather the edges of the reference stencils.
///
/// @note Missing neighbors (kSentinelIndex) get the position of mesh node 0, because
/// @ref HingeCurvatures accepts any position for them.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE StencilEdges<kBatchSize> GatherStencilEdges(
    Span<Real3 const> meshNodes,
    NdArray<int, kBendingStencilNodes, kBatchSize> const& stencilGlobalNodes) {
  NdArray<BatchReal3<kBatchSize>, kTriangleNodes> triangle MOCHI_NO_INIT;
  for (int n = 0; n < kTriangleNodes; ++n) {
    triangle[n] = GatherReal3<kBatchSize>(meshNodes, stencilGlobalNodes[n]);
  }
  StencilEdges<kBatchSize> edges MOCHI_NO_INIT;
  for (int f = 0; f < kTriangleNodes; ++f) {
    int const start = (f + 1) % 3, end = (f + 2) % 3;
    NdArray<int, kBatchSize> neighbors MOCHI_NO_INIT;
    for (int b = 0; b < kBatchSize; ++b) {
      int const node = stencilGlobalNodes[f + 3][b];
      neighbors[b] = (node != kSentinelIndex) ? node : 0;
    }
    edges[f] = triangle[end] - triangle[start];
    edges[f + 3] = GatherReal3<kBatchSize>(meshNodes, neighbors) - triangle[start];
  }
  return edges;
}

/// @brief 1 for each hinge with a neighbor, and 0 for those where its node is missing.
template <int kBatchSize>
[[nodiscard]] static MOCHI_FORCE_INLINE BatchReal3<kBatchSize> HasNeighbor(
    NdArray<int, kBendingStencilNodes, kBatchSize> const& stencilGlobalNodes) {
  using V = BatchReal<kBatchSize>;
  alignas(alignof(V)) real staging[V::kSize]{};
  BatchReal3<kBatchSize> hasNeighbor MOCHI_NO_INIT;
  for (int f = 0; f < kTriangleNodes; ++f) {
    for (int b = 0; b < kBatchSize; ++b) {
      staging[b] = (stencilGlobalNodes[f + kTriangleNodes][b] != kSentinelIndex) ? 1_r : 0_r;
    }
    hasNeighbor[f] = Load<V>(staging);
  }
  return hasNeighbor;
}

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
    real stiffnessDampingFactor,
    NdArray<BatchReal<kBatchSize>, kBendingStencilDofs> const* stageStartDisp,
    BatchShellPlasticity<kBatchSize> const* membranePlasticity,
    BatchShellPlasticity<kBatchSize> const* bendingPlasticity) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  using V3x3 = BatchReal3x3<kBatchSize>;

  bool const evalObj = (outEnergy != nullptr);
  bool const evalRes = (outRes != nullptr);
  bool const evalDRes = (outDRes != nullptr);
  bool const needDerivs = evalRes || evalDRes;
  MOCHI_ASSERT_VERBOSE(evalObj || needDerivs, "Must assemble something.");

  bool const hasDamping = (stiffnessDampingFactor > 0_r) && (stageStartDisp != nullptr);
  MOCHI_ASSERT_VERBOSE(
      stiffnessDampingFactor == 0_r || stageStartDisp != nullptr,
      "Nonzero stiffnessDampingFactor requires stageStartDisp.");
  real const dampingFactor = hasDamping ? stiffnessDampingFactor : 0_r;

  // Adding the edges of the displacements keeps small displacements from being rounded to the
  // precision of large reference positions.
  auto const hasNeighbor = HasNeighbor<kBatchSize>(stencilGlobalNodes);
  auto const refEdges = GatherStencilEdges<kBatchSize>(meshNodes, stencilGlobalNodes);
  auto const dispEdges = ComputeStencilEdges<kBatchSize>(disp);
  auto const edges = refEdges + dispEdges;
  auto const shape = ComputeTriangleShape<kBatchSize>(refEdges);
  StencilEdges<kBatchSize> stageStartDispEdges MOCHI_NO_INIT;
  if (hasDamping) {
    stageStartDispEdges = ComputeStencilEdges<kBatchSize>(*stageStartDisp);
  }

  // Membrane. The optional terms stay elastic functions of the plain strain, without damping.
  V3 const membraneStrain = MembraneStrain<kBatchSize>(shape, refEdges, dispEdges);
  V3 stageStartMembraneStrain MOCHI_NO_INIT;
  if (hasDamping) {
    stageStartMembraneStrain = MembraneStrain<kBatchSize>(shape, refEdges, stageStartDispEdges);
  }
  ShellStiffness<kBatchSize> const membraneStiffness{
      .shape = shape, .lambda = membraneLambda, .mu = membraneMu};
  auto const membrane = ComputeModeResponse<kBatchSize, kTriangleNodes>(
      membraneStrain,
      hasDamping ? &stageStartMembraneStrain : nullptr,
      dampingFactor,
      membraneStiffness,
      membranePlasticity,
      evalObj);
  Vd optionalEnergy{0.0};
  V3 edgeForces = membraneStiffness.EdgeForces(membrane.elasticStrain);
  V3x3 membraneTangent MOCHI_NO_INIT;
  if (evalDRes) {
    membraneTangent = EdgeForceTangent<kBatchSize>(
        membraneStiffness, membrane, /*isPlastic*/ membranePlasticity != nullptr);
  }
  if (membraneStrainStiffeningStiffness > 0_r) {
    AddStrainStiffening<kBatchSize>(
        shape,
        membraneStrain,
        V{membraneStrainStiffeningStiffness},
        evalObj ? &optionalEnergy : nullptr,
        needDerivs ? &edgeForces : nullptr,
        evalDRes ? &membraneTangent : nullptr);
  }
  // The geometric stiffness excludes the collapse barrier.
  V3 geometricEdgeForces MOCHI_NO_INIT;
  if (evalDRes) {
    geometricEdgeForces = projectPsd ? ProjectToTension<kBatchSize>(shape, edgeForces) : edgeForces;
  }
  if (membraneCollapseBarrierStiffness > 0_r) {
    AddCollapseBarrier<kBatchSize>(
        shape,
        edges,
        membraneStrain,
        V{membraneCollapseBarrierStiffness},
        evalObj ? &optionalEnergy : nullptr,
        evalRes ? &edgeForces : nullptr,
        outDRes);
  }

  // Bending, with the St. Venant-Kirchhoff parameters α and β/2.
  HingeGradients<kBatchSize> hingeGradients MOCHI_NO_INIT;
  V3 const curvatures =
      HingeCurvatures<kBatchSize>(edges, hasNeighbor, needDerivs ? &hingeGradients : nullptr);
  ShellStiffness<kBatchSize> const bendingStiffness{
      .shape = shape, .lambda = bendingAlpha, .mu = 0.5_r * bendingBeta};
  ModeResponse<kBatchSize, kTriangleNodes> bending MOCHI_NO_INIT;
  if (evalObj || evalRes || bendingPlasticity) {
    // TODO: The reference curvatures and the shape of the triangle are independent of the unknown
    // current solution and could be precomputed.
    V3 const refCurvatures = HingeCurvatures<kBatchSize>(refEdges, hasNeighbor);
    auto const curvatureStrain = [&](V3 const& c) MOCHI_FORCE_INLINE_LAMBDA {
      return shape.invTwiceArea * (refCurvatures - c);
    };
    // Without geometric bending stiffness, the state at the start of the stage doesn't change the
    // tangent.
    bool const needsStageStart = hasDamping && (evalObj || evalRes);
    V3 stageStartCurvatureStrain MOCHI_NO_INIT;
    if (needsStageStart) {
      stageStartCurvatureStrain =
          curvatureStrain(HingeCurvatures<kBatchSize>(refEdges + stageStartDispEdges, hasNeighbor));
    }
    bending = ComputeModeResponse<kBatchSize, kTriangleNodes>(
        curvatureStrain(curvatures),
        needsStageStart ? &stageStartCurvatureStrain : nullptr,
        dampingFactor,
        bendingStiffness,
        bendingPlasticity,
        evalObj);
  } else {
    // The elastic tangent does not depend on the strain.
    bending.isotropic = V{1_r + dampingFactor};
    bending.radial = V{0_r};
  }

  if (evalObj) {
    // With stiffness damping, this equals the elastic + dissipation potential up to an
    // x-independent constant (the stage-start strains are fixed within a stage), which is
    // immaterial to the solver.
    *outEnergy +=
        (StaticCast<Vd>(membrane.energy) + StaticCast<Vd>(bending.energy) + optionalEnergy) *
        StaticCast<Vd>(shape.area);
  }
  if (evalRes) {
    AddResidual<kBatchSize>(
        edges, hingeGradients, edgeForces, bendingStiffness * bending.elasticStrain, *outRes);
  }
  if (evalDRes) {
    AddDResidual<kBatchSize>(
        shape,
        edges,
        hingeGradients,
        membraneTangent,
        MomentTangent<kBatchSize>(
            bendingStiffness, bending, /*isPlastic*/ bendingPlasticity != nullptr),
        geometricEdgeForces,
        *outDRes);
  }
  return true;
}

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
    BatchShellPlasticity<kBatchSize>* bendingPlasticity) {
  // The same strains as in ShellWork.
  auto const refEdges = GatherStencilEdges<kBatchSize>(meshNodes, stencilGlobalNodes);
  auto const dispEdges = ComputeStencilEdges<kBatchSize>(disp);
  auto const shape = ComputeTriangleShape<kBatchSize>(refEdges);
  if (membranePlasticity) {
    *membranePlasticity = ReturnPlasticState<kBatchSize, kTriangleNodes>(
        MembraneStrain<kBatchSize>(shape, refEdges, dispEdges),
        ShellStiffness<kBatchSize>{.shape = shape, .lambda = membraneLambda, .mu = membraneMu},
        *membranePlasticity);
  }
  if (bendingPlasticity) {
    auto const hasNeighbor = HasNeighbor<kBatchSize>(stencilGlobalNodes);
    *bendingPlasticity = ReturnPlasticState<kBatchSize, kTriangleNodes>(
        shape.invTwiceArea *
            (HingeCurvatures<kBatchSize>(refEdges, hasNeighbor) -
             HingeCurvatures<kBatchSize>(refEdges + dispEdges, hasNeighbor)),
        ShellStiffness<kBatchSize>{
            .shape = shape, .lambda = bendingAlpha, .mu = 0.5_r * bendingBeta},
        *bendingPlasticity);
  }
}

static_assert(kDefaultFemBatchSize != 1, "Avoid duplicate explicit instantiations.");

#define MOCHI_INSTANTIATE_SHELL_WORK(BatchSize)                                  \
  template bool ShellWork<BatchSize>(                                            \
      NdArray<int, kBendingStencilNodes, BatchSize> const&,                      \
      Span<Real3 const>,                                                         \
      NdArray<BatchReal<BatchSize>, kBendingStencilDofs> const&,                 \
      BatchDouble<BatchSize>*,                                                   \
      NdArray<BatchReal<BatchSize>, kBendingStencilDofs>*,                       \
      NdArray<BatchReal<BatchSize>, kBendingStencilDofs * kBendingStencilDofs>*, \
      real,                                                                      \
      real,                                                                      \
      real,                                                                      \
      real,                                                                      \
      real,                                                                      \
      real,                                                                      \
      bool,                                                                      \
      real,                                                                      \
      NdArray<BatchReal<BatchSize>, kBendingStencilDofs> const*,                 \
      BatchShellPlasticity<BatchSize> const*,                                    \
      BatchShellPlasticity<BatchSize> const*);                                   \
  template void ReturnShellPlasticity<BatchSize>(                                \
      NdArray<int, kBendingStencilNodes, BatchSize> const&,                      \
      Span<Real3 const>,                                                         \
      NdArray<BatchReal<BatchSize>, kBendingStencilDofs> const&,                 \
      real,                                                                      \
      real,                                                                      \
      real,                                                                      \
      real,                                                                      \
      BatchShellPlasticity<BatchSize>*,                                          \
      BatchShellPlasticity<BatchSize>*);

MOCHI_INSTANTIATE_SHELL_WORK(1)
MOCHI_INSTANTIATE_SHELL_WORK(kDefaultFemBatchSize)

#undef MOCHI_INSTANTIATE_SHELL_WORK

} // namespace mochi::fem
