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

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/simd.h>

#include <limits>

/*
 * Scalar algebra of the radial return of a quadratic energy with linear isotropic hardening, shared
 * by the plastic bending and torsion of rods. The membrane and bending plasticity of shells is the
 * same law for tensor strains, with its own implementation in fem_shell.h. For a strain z with the
 * elastic energy ½|z − p|²_K of a constant stiffness K and a plastic strain p, |u|_K = √(uᵀKu), the
 * resultant M = K(z − p) is bounded by the yield criterion |M|_K⁻¹ ≤ R, with associative flow of p.
 * The yield radius R = √(2W_y) + H·a grows from that of the yield energy density W_y with the
 * accumulated plastic strain a = Σ|Δp|_K, with the hardening modulus H = φ/(1 − φ) of the
 * post-yield stiffness fraction φ ∈ [0, 1).
 *
 * Within a step, the committed pₙ and aₙ are fixed, and the energy is the incremental potential of
 * a backward Euler step of the flow,
 *   W(z) = min_Δp ½|z − pₙ − Δp|²_K + Rₙ·|Δp|_K + ½H·|Δp|²_K,
 *   Rₙ = √(2W_y) + H·aₙ,
 * whose minimizer is the radial return Δp = θ·q of the trial elastic strain q = z − pₙ, with the
 * trial norm r = |q|_K, the increment d = (1 − φ)·max(r − Rₙ, 0) and the flow fraction θ = d/r.
 * Then W = ½(s·r)² + Rₙ·d + ½H·d², the resultant is s·K·q with s = 1 − θ, and the consistent
 * tangent is s·K − c·n⊗n with c = (1 − φ)·Rₙ/r and n = K·q/r beyond the yield surface, whose
 * stiffness along continued radial loading is φ·K.
 *
 * Stiffness damping acts on the elastic strain alone, so it does not resist plastic flow. With the
 * factor f = β/dt and the stage-start strain z₀, its resultant f·(M(z) − M(z₀)) is β times the
 * backward Euler rate of M = K(z − p), with both resultants returned from the same committed state.
 * (z₀ can lie beyond the committed yield surface in multistep and multistage methods.) Its
 * potential f·[W(z) − W(z₀) − M(z₀)·(z − z₀)] is nonnegative and convex, since W is convex, and its
 * tangent is f times that of W. The return does not see the damping resultant, so yield is tested
 * on M alone.
 */

namespace mochi::fem::plasticity {

/// @brief Hardening modulus H = φ/(1 − φ) of the post-yield stiffness fraction φ ∈ [0, 1).
[[nodiscard]] constexpr real HardeningModulus(real postYieldStiffnessFraction) {
  return postYieldStiffnessFraction / (1_r - postYieldStiffnessFraction);
}

// The accumulated strain bounds |pₙ|_K, so Rₙ + aₙ sets the scale for roundoff in z − pₙ
// near yield. Cap the allowance for large histories so resolved loading still softens the tangent.
inline real constexpr kYieldRoundoff = 16_r * std::numeric_limits<real>::epsilon();
inline real constexpr kMaxYieldRelativeTol = 5e-4_r;

/// @brief Radial return of a trial strain (see above).
template <class V>
struct Return {
  V yieldRadius; ///< Committed yield radius Rₙ.
  V increment; ///< Plastic increment d.
  V scale; ///< Return factor s = 1 − θ ∈ (0, 1].
  V flowFraction; ///< Flow fraction θ = d/r ∈ [0, 1).
  V invNorm; ///< 1/max(r, Rₙ), which is 1/r beyond the yield surface.
  real hardeningModulus; ///< H.
  real postYieldStiffnessFraction; ///< φ.
};

/// @brief Radial return of the trial norm @p trialNorm r from the committed accumulated plastic
/// strain @p accumulatedPlasticStrain aₙ (see above).
///
/// @param[in] yieldEnergyDensity Yield energy density W_y > 0.
/// @param[in] postYieldStiffnessFraction Post-yield stiffness fraction φ ∈ [0, 1).
template <class V>
[[nodiscard]] MOCHI_FORCE_INLINE Return<V> ComputeReturn(
    V trialNorm,
    V accumulatedPlasticStrain,
    real yieldEnergyDensity,
    real postYieldStiffnessFraction) {
  real const phi = postYieldStiffnessFraction;
  MOCHI_ASSERT_VERBOSE(yieldEnergyDensity > 0_r, "The yield energy density must be positive.");
  MOCHI_ASSERT_VERBOSE(
      phi >= 0_r && phi < 1_r, "The post-yield stiffness fraction must be in [0, 1).");
  Return<V> out;
  out.hardeningModulus = HardeningModulus(phi);
  out.postYieldStiffnessFraction = phi;
  // Scale by a power of two before the square root, including when doubling W_y would overflow.
  real const initialRadius = yieldEnergyDensity > std::numeric_limits<real>::max() / 2_r
      ? 2_r * Sqrt(0.5_r * yieldEnergyDensity)
      : Sqrt(2_r * yieldEnergyDensity);
  out.yieldRadius = V{initialRadius} + V{out.hardeningModulus} * accumulatedPlasticStrain;
  out.increment = V{1_r - phi} * Max(trialNorm - out.yieldRadius, V{0_r});
  // s = (φ·r + (1 − φ)·Rₙ)/r beyond the yield surface, without the cancellation of 1 − θ. Elastic
  // lanes, including r = 0, divide by Rₙ > 0 instead.
  V const isYielded = trialNorm > out.yieldRadius;
  out.invNorm = V{1_r} / Max(trialNorm, out.yieldRadius);
  out.scale = Select(
      isYielded, (V{phi} * trialNorm + V{1_r - phi} * out.yieldRadius) * out.invNorm, V{1_r});
  out.flowFraction = Select(isYielded, out.increment * out.invNorm, V{0_r});
  return out;
}

/// @brief Incremental potential W of a return, which is ½r² within the yield surface. Its
/// nonnegative terms avoid the cancellation of ½r² − ½(1 + H)·d².
template <class V>
[[nodiscard]] MOCHI_FORCE_INLINE V IncrementalEnergy(Return<V> const& ret, V trialNorm) {
  V const elasticNorm = ret.scale * trialNorm;
  return V{0.5_r} * elasticNorm * elasticNorm + ret.yieldRadius * ret.increment +
      V{0.5_r * ret.hardeningModulus} * ret.increment * ret.increment;
}

/// @brief Scales of the consistent tangent C = s·K − c·n⊗n of a return, written as
/// C = isotropic·K + radial·(K − n⊗n). K − n⊗n is PSD, since |n|_K⁻¹ = 1.
template <class V>
struct TangentScales {
  V isotropic; ///< s − c: φ beyond the yield surface, s otherwise.
  V radial; ///< c beyond the yield surface, zero otherwise.
};

/// @brief Tangent scales of a return (see @ref TangentScales). Within roundoff of yield, use
/// the nearly elastic tangent s·K to predict unloading after a return. This does not change the
/// energy, stress or flow.
template <class V>
[[nodiscard]] MOCHI_FORCE_INLINE TangentScales<V>
ComputeTangentScales(Return<V> const& ret, V trialNorm, V accumulatedPlasticStrain) {
  real const phi = ret.postYieldStiffnessFraction;
  V const tolerance =
      Min(V{kYieldRoundoff} * (ret.yieldRadius + accumulatedPlasticStrain),
          V{kMaxYieldRelativeTol} * ret.yieldRadius);
  V const isYieldedBeyondTol = trialNorm > ret.yieldRadius + tolerance;
  return {
      Select(isYieldedBeyondTol, V{phi}, ret.scale),
      Select(isYieldedBeyondTol, V{1_r - phi} * ret.yieldRadius * ret.invNorm, V{0_r})};
}

} // namespace mochi::fem::plasticity
