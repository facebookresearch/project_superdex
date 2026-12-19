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

#include <mochi_core/materials/batched_active_aniso_arap.h>

#include <mochi_core/materials/material_params_utils.h>
#include <mochi_core/materials/material_utils.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/decomposition_utils.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/simd.h>

#include <limits>

namespace mochi::materials {

template <int kBatchSize>
void BatchedActiveAnisoArapConstitutiveResponse(
    BatchActiveAnisoArapParams<kBatchSize> const& params,
    BatchReal3x3<kBatchSize> const& F,
    BatchDouble<kBatchSize>* outEnergy,
    BatchReal3x3<kBatchSize>* outPK1,
    NdArray<BatchReal3x3<kBatchSize>, 3, 3>* outTangent,
    bool projectPsd) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  using V3 = BatchReal3<kBatchSize>;
  using V3x3 = BatchReal3x3<kBatchSize>;
  MOCHI_ASSERT_VERBOSE(
      AllTrue<kBatchSize>(params.alpha >= V{0_r}) && AllTrue<kBatchSize>(params.length >= V{0_r}),
      "Invalid active aniso ARAP parameters.");
  MOCHI_ASSERT_VERBOSE(
      IsResolvedPsdStrategySupported<ActiveAnisoArapMaterialParams>(params.psdStrategy),
      "Batched material response requires a supported, resolved PSD strategy.");
  MaterialPsdStrategy const psdStrategy = params.psdStrategy;

  V const alpha = params.alpha;
  V const length = params.length;
  V3 const aDir = params.anisoDir;

  // Note that BatchedRotationVariantSvdValsAndVT3x3 returns V^T and sigma such that det(V^T) >= 0,
  // and sigma[2] < 0 if and only if det(F) < 0.
  V3x3 VT MOCHI_NO_INIT;
  V3 sigma MOCHI_NO_INIT;
  BatchedRotationVariantSvdValsAndVT3x3<kBatchSize>(F, sigma, VT);

  // Compute I4 = aᵀ VTᵀ Diag(σ) VT a efficiently via v = VT·a.
  V3 const VTa = DotMatVec(VT, aDir);
  V const I4 = Dot(sigma, VTa * VTa);

  // signumI4: per-lane sign of I4.
  V const zero = 0_r;
  V const one = 1_r;
  V const signumI4 = Select(I4 > zero, one, Select(I4 < zero, V{-1_r}, zero));

  // Fa = F * aDir
  V3 const Fa = DotMatVec(F, aDir);

  // I5 = ||Fa||^2
  V const I5 = NormSqr(Fa);

  // A component's square can underflow even when I₅ is normal. Rescale only when the
  // resulting relative error can exceed ε, so Fa / √I₅ remains a unit vector.
  using Limits = std::numeric_limits<real>;
  V sqrtI5 = Sqrt(Max(I5, V{Limits::min()}));
  V const tiny = (I5 > zero) && (I5 < V{Limits::min() / Limits::epsilon()});
  if (AnyTrue<kBatchSize>(tiny)) MOCHI_UNLIKELY {
    V const scaledNorm = Norm(Fa * Select(tiny, V{1_r / kSqrtMinNormal<real>}, zero));
    sqrtI5 = Select(tiny, V{kSqrtMinNormal<real>} * scaledNorm, sqrtI5);
  }

  // Validity mask: 1.0 for valid lanes, 0.0 for degenerate (I4==0 or I5==0).
  V const validLane = Select(VEqual(I4, zero), zero, one) * Select(I5 <= zero, zero, one);
  V const isValid = (validLane > zero);

  if (outEnergy) {
    V const diff = sqrtI5 - length * signumI4;
    V const energyV = 0.5_r * alpha * diff * diff * validLane;
    *outEnergy = StaticCast<Vd>(energyV);
  }

  if (outPK1 == nullptr && outTangent == nullptr) {
    return;
  }

  V const ratio = length * signumI4 / sqrtI5;
  V const eigs12 = alpha * (one - ratio);

  if (outPK1) {
    *outPK1 = Outer(Fa, aDir);
    *outPK1 *= eigs12 * validLane;
  }

  // With n = Fa / ‖Fa‖, the tangent is Hᵢⱼₖₗ = Dᵢₖ aⱼ aₗ, where
  // D = α nnᵀ + λ₁₂ (I − nnᵀ). This keeps the fiber stiffness α along n and lets us
  // project just the transverse eigenvalue λ₁₂, without ever dividing by ‖Fa‖³.
  //
  // Note: The references [Kim 2019, Kim & Eberle 2022] use Ψ = α(√I₅ − ℓ·sgn(I₄))² (no ½
  // factor), so their PK1 and tangent expressions differ from ours by a factor of 2. There also
  // appear to be errors in the eigenvalue formulas of [Kim 2019]. Our expressions were
  // independently derived and verified with unit tests.
  if (outTangent) {
    V3 const n = Fa * (one / sqrtI5);
    V transverse = eigs12;
    V coeff = alpha * ratio; // α − λ₁₂, without cancellation for small ratios.
    if (projectPsd && psdStrategy != MaterialPsdStrategy::None) {
      V const needsProj = eigs12 <= zero;
      V const projected = psdStrategy == MaterialPsdStrategy::AbsEigenProjection
          ? Max(-eigs12, V{kMinProjectedEigenvalue})
          : zero;
      transverse = Select(needsProj, projected, eigs12);
      coeff = Select(needsProj, alpha - projected, coeff);
    }

    V const axial = Select(isValid, alpha, zero);
    transverse = Select(isValid, transverse, zero);
    coeff = Select(isValid, coeff, zero);

    // Use nⱼ² + nₖ² for 1 − nᵢ². Subtracting would lose the axial stiffness when
    // |λ₁₂| ≫ α and the deformed fiber is nearly axis-aligned.
    V3x3 const nnT = Outer(n, n);
    V3x3 D = coeff * nnT;
    for (int i = 0; i < 3; ++i) {
      int const j = (i + 1) % 3;
      int const k = (i + 2) % 3;
      D[i][i] = axial * nnT[i][i] + transverse * (nnT[j][j] + nnT[k][k]);
    }

    V3x3 const aaT = Outer(aDir, aDir);
    auto& C = *outTangent;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) {
          for (int l = 0; l < 3; ++l) {
            C[i][j][k][l] = D[i][k] * aaT[j][l];
          }
        }
      }
    }
  }
}

MOCHI_INSTANTIATE_BATCHED_MATERIAL(
    BatchedActiveAnisoArapConstitutiveResponse,
    BatchActiveAnisoArapParams);

} // namespace mochi::materials
