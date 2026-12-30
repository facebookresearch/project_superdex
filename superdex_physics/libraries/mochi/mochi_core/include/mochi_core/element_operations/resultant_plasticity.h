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
#include <mochi_core/utils/batch_gather.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>

#include <limits>

/*
 * Plasticity of a quadratic energy with linear isotropic hardening, shared by the modes of shells
 * (membrane and bending) and rods (bending and torsion). For a strain z with the elastic energy
 * ½|z − p|²_K of a constant stiffness K and a plastic strain p, |u|_K = √(uᵀKu), the resultant
 * M = K(z − p) is bounded by the yield criterion |M|_K⁻¹ ≤ R, with associative flow of p.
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
//
// The rounding errors of the strains can be larger than this. So right after a return, either
// tangent can be selected, which doesn't measurably change the convergence (see D141430985).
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

namespace mochi::fem {

/// @brief Plasticity of a mode with @p kDim strains, for a batch of elements (see above).
template <int kBatchSize, int kDim>
struct BatchPlasticity {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  /// Yield energy density W_y > 0, the maximum elastic energy per unit reference measure before any
  /// hardening, which sets the onset of yield.
  real yieldEnergyDensity;

  /// Fraction φ ∈ [0, 1) of the elastic stiffness retained along continued proportional loading
  /// after yield.
  real postYieldStiffnessFraction;

  /// Committed plastic strain pₙ of each lane.
  NdArray<BatchReal<kBatchSize>, kDim> plasticStrain;

  /// Committed accumulated plastic strain aₙ = Σ|Δp|_K of each lane.
  BatchReal<kBatchSize> accumulatedPlasticStrain;
};

/// @brief Gathers the plasticity of a batch from the entries @p indices of arrays with @p kDim
/// plastic strains and one accumulated plastic strain per entry.
template <int kBatchSize, int kDim>
[[nodiscard]] MOCHI_FORCE_INLINE BatchPlasticity<kBatchSize, kDim> GatherPlasticity(
    real yieldEnergyDensity,
    real postYieldStiffnessFraction,
    Span<real const> plasticStrain,
    Span<real const> accumulatedPlasticStrain,
    NdArray<int, kBatchSize> const& indices) {
  MOCHI_ASSERT_VERBOSE(
      plasticStrain.size() == kDim * accumulatedPlasticStrain.size(), "Inconsistent sizes.");
  BatchPlasticity<kBatchSize, kDim> out MOCHI_NO_INIT;
  out.yieldEnergyDensity = yieldEnergyDensity;
  out.postYieldStiffnessFraction = postYieldStiffnessFraction;
  out.accumulatedPlasticStrain = GatherIndexed<kBatchSize>(accumulatedPlasticStrain, indices);
  GatherConsecutive<kBatchSize, kDim>(
      plasticStrain.data(),
      [&](int b) MOCHI_FORCE_INLINE_LAMBDA { return kDim * indices[b]; },
      out.plasticStrain.data());
  return out;
}

/// @brief Response of a mode, for its resultant and tangent (see @ref ComputeModeResponse).
template <int kBatchSize, int kDim>
struct ModeResponse {
  static_assert(
      kBatchSize == 1 || BatchReal<kBatchSize>::kSize == kBatchSize,
      "The batch size must be 1 or a SIMD size.");

  /// Energy density, if requested.
  BatchReal<kBatchSize> energy;

  /// Elastic strain e, for the resultant K·e. It includes the damping.
  NdArray<BatchReal<kBatchSize>, kDim> elasticStrain;

  /// The tangent is isotropic·K + radial·(K − n⊗n), with n = K·direction. K − n⊗n is PSD, since
  /// |direction|_K = 1. An elastic mode has no radial part and no direction.
  BatchReal<kBatchSize> isotropic;
  BatchReal<kBatchSize> radial;
  NdArray<BatchReal<kBatchSize>, kDim> direction;
};

namespace details {

/// @brief Norm |z|_K of the strain @p strain z of a mode with the stiffness @p stiffness K.
template <class V, size_t kDim, class StiffnessT>
[[nodiscard]] MOCHI_FORCE_INLINE V
StiffnessNorm(NdArray<V, kDim> const& strain, StiffnessT const& stiffness) {
  // Rounding can make the square slightly negative. Unlike Max, Select keeps a NaN.
  V const normSqr = stiffness.NormSqr(strain);
  return Sqrt(Select(normSqr < V{0_r}, V{0_r}, normSqr));
}

template <int kBatchSize, int kDim, class StiffnessT>
[[nodiscard]] MOCHI_FORCE_INLINE ModeResponse<kBatchSize, kDim> ComputePlasticResponse(
    NdArray<BatchReal<kBatchSize>, kDim> const& strain,
    StiffnessT const& stiffness,
    BatchPlasticity<kBatchSize, kDim> const& plasticity,
    bool evalEnergy) {
  using V = BatchReal<kBatchSize>;
  auto const trialStrain = strain - plasticity.plasticStrain;
  V const trialNorm = StiffnessNorm(trialStrain, stiffness);
  auto const ret = plasticity::ComputeReturn(
      trialNorm,
      plasticity.accumulatedPlasticStrain,
      plasticity.yieldEnergyDensity,
      plasticity.postYieldStiffnessFraction);
  auto const scales =
      plasticity::ComputeTangentScales(ret, trialNorm, plasticity.accumulatedPlasticStrain);
  return {
      .energy = evalEnergy ? plasticity::IncrementalEnergy(ret, trialNorm) : V{0_r},
      .elasticStrain = ret.scale * trialStrain,
      .isotropic = scales.isotropic,
      .radial = scales.radial,
      .direction = ret.invNorm * trialStrain};
}

} // namespace details

/// @brief Response of an elastic or plastic mode at the strains @p strain.
///
/// @param[in] stageStartStrain Strains z₀ at the start of the stage. Null without damping, or if
///   only the tangent is needed.
/// @param[in] dampingFactor Stiffness damping factor f.
/// @param[in] stiffness Stiffness K, with K * z and K.NormSqr(z) = zᵀKz.
/// @param[in] plasticity Plasticity of the mode, or null if it is elastic.
/// @param[in] evalEnergy Whether to compute the energy. With damping, the one of an elastic mode
///   omits a constant.
template <int kBatchSize, int kDim, class StiffnessT>
[[nodiscard]] MOCHI_FORCE_INLINE ModeResponse<kBatchSize, kDim> ComputeModeResponse(
    NdArray<BatchReal<kBatchSize>, kDim> const& strain,
    NdArray<BatchReal<kBatchSize>, kDim> const* stageStartStrain,
    real dampingFactor,
    StiffnessT const& stiffness,
    BatchPlasticity<kBatchSize, kDim> const* plasticity,
    bool evalEnergy) {
  using V = BatchReal<kBatchSize>;
  MOCHI_ASSERT_VERBOSE(
      dampingFactor == 0_r || stageStartStrain || !evalEnergy,
      "The energy of a damped mode requires stageStartStrain.");
  V const factor{dampingFactor};
  V const scale{1_r + dampingFactor};
  if (!plasticity) {
    ModeResponse<kBatchSize, kDim> out{};
    out.elasticStrain = stageStartStrain ? strain + factor * (strain - *stageStartStrain) : strain;
    if (evalEnergy) {
      out.energy = V{0.5_r / (1_r + dampingFactor)} * stiffness.NormSqr(out.elasticStrain);
    }
    out.isotropic = scale;
    return out;
  }

  auto out =
      details::ComputePlasticResponse<kBatchSize, kDim>(strain, stiffness, *plasticity, evalEnergy);
  if (stageStartStrain) {
    auto const stageStart = details::ComputePlasticResponse<kBatchSize, kDim>(
        *stageStartStrain, stiffness, *plasticity, evalEnergy);
    if (evalEnergy) {
      out.energy += factor *
          (out.energy - stageStart.energy -
           Dot(stiffness * stageStart.elasticStrain, strain - *stageStartStrain));
    }
    out.elasticStrain += factor * (out.elasticStrain - stageStart.elasticStrain);
  }
  out.isotropic *= scale;
  out.radial *= scale;
  return out;
}

/// @brief Radial return at the strains @p strain: @p plasticity with the plastic state pₙ + θ·q,
/// aₙ + d that a step from its committed state reaches there. Lanes where it is not finite keep
/// their state.
template <int kBatchSize, int kDim, class StiffnessT>
[[nodiscard]] MOCHI_FORCE_INLINE BatchPlasticity<kBatchSize, kDim> ReturnPlasticState(
    NdArray<BatchReal<kBatchSize>, kDim> const& strain,
    StiffnessT const& stiffness,
    BatchPlasticity<kBatchSize, kDim> plasticity) {
  using V = BatchReal<kBatchSize>;
  auto const trialStrain = strain - plasticity.plasticStrain;
  auto const ret = plasticity::ComputeReturn(
      details::StiffnessNorm(trialStrain, stiffness),
      plasticity.accumulatedPlasticStrain,
      plasticity.yieldEnergyDensity,
      plasticity.postYieldStiffnessFraction);
  auto const plasticStrain = plasticity.plasticStrain + ret.flowFraction * trialStrain;
  V const accumulatedPlasticStrain = plasticity.accumulatedPlasticStrain + ret.increment;
  V const isValid = VIsFinite(accumulatedPlasticStrain) & VIsFinite(plasticStrain);
  for (int c = 0; c < kDim; ++c) {
    plasticity.plasticStrain[c] = Select(isValid, plasticStrain[c], plasticity.plasticStrain[c]);
  }
  plasticity.accumulatedPlasticStrain =
      Select(isValid, accumulatedPlasticStrain, plasticity.accumulatedPlasticStrain);
  return plasticity;
}

} // namespace mochi::fem
