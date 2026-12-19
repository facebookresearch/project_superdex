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

#include "batched_material_invariant_test_helpers.h"

#include "data/material_test_data.h"

#include <mochi_core/materials/batched_materials.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/span.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <utility>

using namespace mochi;
using namespace mochi::materials;
using namespace mochi::materials::test;

template <typename Spec, int kBS>
static void RunCommonForBatchSize() {
  auto const permutedIndices = MakePermutedElementIndices<kBS>();
  VerifyBatchedMatchesSingleLaneBatched<Spec, kBS, BatchedParamLayout::Homogeneous>(
      permutedIndices);
  VerifyBatchedMatchesSingleLaneBatched<Spec, kBS, BatchedParamLayout::PerElementHomogeneous>(
      permutedIndices);
  VerifyBatchedMatchesSingleLaneBatched<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>(
      permutedIndices);

  VerifyBatchedOutputMasks<Spec, kBS, BatchedParamLayout::Homogeneous>();
  VerifyBatchedOutputMasks<Spec, kBS, BatchedParamLayout::PerElementHomogeneous>();
  VerifyBatchedOutputMasks<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();

  if constexpr (ShouldRunBatchedFiniteDifference<Spec>()) {
    VerifyBatchedPk1FiniteDifference<Spec, kBS, BatchedParamLayout::Homogeneous>();
    VerifyBatchedTangentFiniteDifference<Spec, kBS, BatchedParamLayout::Homogeneous>();
    VerifyBatchedPk1FiniteDifference<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();
    VerifyBatchedTangentFiniteDifference<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();
  }

  VerifyBatchedPsdStrategyDoesNotAffectEnergyOrPk1<Spec, kBS, BatchedParamLayout::Homogeneous>();
  VerifyBatchedPsdStrategyDoesNotAffectEnergyOrPk1<
      Spec,
      kBS,
      BatchedParamLayout::PerElementHomogeneous>();
  VerifyBatchedPsdStrategyDoesNotAffectEnergyOrPk1<
      Spec,
      kBS,
      BatchedParamLayout::PerElementHeterogeneous>();

#if MOCHI_USE_EIGEN
  VerifyBatchedPsdProjectionProducesPsdTangent<Spec, kBS, BatchedParamLayout::Homogeneous>();
  VerifyBatchedPsdProjectionProducesPsdTangent<
      Spec,
      kBS,
      BatchedParamLayout::PerElementHomogeneous>();
  VerifyBatchedPsdProjectionProducesPsdTangent<
      Spec,
      kBS,
      BatchedParamLayout::PerElementHeterogeneous>();
  if constexpr (Spec::kHasAnalyticPsdProjectionTests) {
    VerifyBatchedAnalyticPsdProjection<Spec, kBS, BatchedParamLayout::Homogeneous>(
        Spec::kAnalyticPsdProjectionRelTol);
  }
#endif
}

template <typename Spec>
static void RunCommonMaterialTests() {
  RunCommonForBatchSize<Spec, 1>();
  RunCommonForBatchSize<Spec, 4>();
  RunCommonForBatchSize<Spec, 8>();
}

template <typename Spec, int kBS>
static void RunInvariantsForBatchSize() {
  if constexpr (requires { Spec::kHasDefaultFrameInvariantRestState; }) {
    if constexpr (Spec::kHasDefaultFrameInvariantRestState) {
      VerifyBatchedDefaultUndeformedTet<Spec, kBS, BatchedParamLayout::Homogeneous>();
      VerifyBatchedDefaultUndeformedTet<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();
    }
  }
  if constexpr (Spec::kHasFrameInvariantRestState) {
    VerifyBatchedUndeformedTet<Spec, kBS, BatchedParamLayout::Homogeneous>();
    VerifyBatchedUndeformedTet<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();
  }
  if constexpr (Spec::kHasRotationInvariantRestState) {
    VerifyBatchedRotatedTet<Spec, kBS, BatchedParamLayout::Homogeneous>();
    VerifyBatchedRotatedTet<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();
  }
  if constexpr (Spec::kHasMinimumEnergy) {
    VerifyBatchedMinimumEnergy<Spec, kBS, BatchedParamLayout::Homogeneous>();
    VerifyBatchedMinimumEnergy<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();
  }
  if constexpr (Spec::kHasMatchingTarget) {
    VerifyBatchedMatchingShapeTarget<Spec, kBS, BatchedParamLayout::Homogeneous>();
    VerifyBatchedMatchingShapeTarget<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();
  }
  if constexpr (Spec::kHasLinearElasticLimit) {
    VerifyBatchedLinearElasticLimit<Spec, kBS, BatchedParamLayout::Homogeneous>();
    VerifyBatchedLinearElasticLimit<Spec, kBS, BatchedParamLayout::PerElementHeterogeneous>();
  }
}

template <typename Spec>
static void RunInvariantMaterialTests() {
  RunInvariantsForBatchSize<Spec, 1>();
  RunInvariantsForBatchSize<Spec, 4>();
  RunInvariantsForBatchSize<Spec, 8>();
}

template <typename Spec>
static void RunMaterialTests() {
  RunCommonMaterialTests<Spec>();
  RunInvariantMaterialTests<Spec>();
}

static void RunSmithNeoHookeanOracleMaterialTests(MaterialPsdOracle oracle) {
  static_assert(
      static_cast<int>(MaterialPsdOracle::Count) == 3,
      "Please update switch statement below if MaterialPsdOracle enum changes");
  switch (oracle) {
    case MaterialPsdOracle::None:
      RunMaterialTests<SmithNeoHookeanOracleSpec<MaterialPsdOracle::None>>();
      break;
    case MaterialPsdOracle::Correct:
      RunMaterialTests<SmithNeoHookeanOracleSpec<MaterialPsdOracle::Correct>>();
      break;
    case MaterialPsdOracle::Conservative:
      RunMaterialTests<SmithNeoHookeanOracleSpec<MaterialPsdOracle::Conservative>>();
      break;
    case MaterialPsdOracle::Count:
      MOCHI_ASSERT(false, "Unexpected PSD oracle.");
      break;
  }
}

static constexpr real kGoldenDataDenominatorEpsilon = 1e-8_r;
static constexpr real kGoldenDataRelTol = 1e-4_r;

static void ExpectGoldenDataTensorNear(
    Tensor3x3x3x3r const& expected,
    Tensor3x3x3x3r const& actual) {
  auto const& expectedFlat = reinterpret_cast<NdArray<real, 81> const&>(expected);
  auto const& actualFlat = reinterpret_cast<NdArray<real, 81> const&>(actual);
  EXPECT_NEAR(
      0_r,
      Norm(expectedFlat - actualFlat),
      kGoldenDataRelTol * (Norm(expectedFlat) + kGoldenDataDenominatorEpsilon));
}

template <int kBS, typename GoldenData>
static void ExpectGoldenDataMatch(
    GoldenData const& expected,
    BatchDouble<kBS> const& energy,
    BatchReal3x3<kBS> const& pk1,
    NdArray<BatchReal3x3<kBS>, 3, 3> const& tangent,
    int lane) {
  EXPECT_NEAR(
      Abs(expected.strainEnergy - energy[lane]) /
          (Abs(expected.strainEnergy) + kGoldenDataDenominatorEpsilon),
      0_r,
      kGoldenDataRelTol);
  auto const pk1Lane = GetPk1Lane(pk1, lane);
  EXPECT_NEAR(
      Norm3x3(ToSimdMatrix(pk1Lane - expected.piolaKirchhoffStress)) /
          (Norm3x3(ToSimdMatrix(expected.piolaKirchhoffStress)) + kGoldenDataDenominatorEpsilon),
      0_r,
      kGoldenDataRelTol);
  auto const tangentLane = GetTangentLane(tangent, lane);
  ExpectGoldenDataTensorNear(expected.tangent, tangentLane);
}

template <int kBS, typename EvalFn>
[[nodiscard]] static BatchedMaterialOutputs<kBS> EvalBatchedMaterialFull(EvalFn eval) {
  BatchDouble<kBS> energy MOCHI_NO_INIT;
  BatchReal3x3<kBS> pk1 MOCHI_NO_INIT;
  NdArray<BatchReal3x3<kBS>, 3, 3> tangent MOCHI_NO_INIT;
  eval(&energy, &pk1, &tangent);
  return {.energy = energy, .pk1 = pk1, .tangent = tangent};
}

template <int kBS>
struct ActiveNeoHookeanComponentOutputs {
  BatchedMaterialOutputs<kBS> composite;
  BatchedMaterialOutputs<kBS> smith;
  BatchedMaterialOutputs<kBS> aniso;
};

template <int kBS>
[[nodiscard]] static ActiveNeoHookeanComponentOutputs<kBS> EvalActiveNeoHookeanComponents(
    ActiveNeoHookeanMaterialParams const& params,
    BatchReal3x3<kBS> const& batchedF,
    bool projectPsd) {
  return {
      .composite = EvalBatchedMaterialFull<kBS>([&](auto* energy, auto* pk1, auto* tangent) {
        BatchedActiveNeoHookeanConstitutiveResponse<kBS>(
            BuildBatchParams<kBS>(params), batchedF, energy, pk1, tangent, projectPsd);
      }),
      .smith = EvalBatchedMaterialFull<kBS>([&](auto* energy, auto* pk1, auto* tangent) {
        BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
            BuildBatchParams<kBS>(params.passiveIsotropic),
            batchedF,
            energy,
            pk1,
            tangent,
            projectPsd);
      }),
      .aniso = EvalBatchedMaterialFull<kBS>([&](auto* energy, auto* pk1, auto* tangent) {
        BatchedActiveAnisoArapConstitutiveResponse<kBS>(
            BuildBatchParams<kBS>(params.activeAnisotropic),
            batchedF,
            energy,
            pk1,
            tangent,
            projectPsd);
      }),
  };
}

template <int kBS>
static void VerifyStVenantKirchhoffGoldenData() {
  // The golden data compares against independently-generated first Piola-Kirchhoff stress and
  // tangent values for randomly generated deformation gradients.
  auto const testData = mochi::materials::test::st_venant_kirchhoff_test_data::kTestData;
  StVenantKirchhoffMaterialParams params;
  params.youngsModulus = 1.0_r;
  params.poissonRatio = 0.4_r;

  for (bool projectPsd : {false, true}) {
    for (auto psdStrategy :
         {MaterialPsdStrategy::None,
          MaterialPsdStrategy::Projection,
          MaterialPsdStrategy::AbsEigenProjection}) {
      params.psdStrategy = psdStrategy;
      auto const batchedParams = BuildBatchParams<kBS>(params);

      for (int start = 0; start < isize(testData); start += kBS) {
        std::array<Matrix3x3r, kBS> Fs{};
        for (int lane = 0; lane < kBS; ++lane) {
          Fs[lane] = testData[(start + lane) % isize(testData)].deformationGradient;
        }
        auto const batchedF = mochi::test::LoadBatchMatrix3x3<kBS>(Fs);
        BatchDouble<kBS> energy MOCHI_NO_INIT;
        BatchReal3x3<kBS> pk1 MOCHI_NO_INIT;
        NdArray<BatchReal3x3<kBS>, 3, 3> tangent MOCHI_NO_INIT;
        BatchedStVenantKirchhoffConstitutiveResponse<kBS>(
            batchedParams, batchedF, &energy, &pk1, &tangent, projectPsd);

        for (int lane = 0; lane < kBS; ++lane) {
          auto const& ref = testData[(start + lane) % isize(testData)];
          ExpectGoldenDataMatch<kBS>(ref, energy, pk1, tangent, lane);
        }
      }
    }
  }
}

template <int kBS>
static void VerifySmithNeoHookeanGoldenData(MaterialPsdOracle oracle) {
  // The golden data compares against independently-generated first Piola-Kirchhoff stress and
  // tangent values for randomly generated deformation gradients.
  auto const testData = mochi::materials::test::smith_neo_hookean_test_data::kTestData;
  SmithNeoHookeanMaterialParams params;
  params.youngsModulus = 1.0_r;
  params.poissonRatio = 0.4_r;
  params.psdStrategy = MaterialPsdStrategy::None;
  auto const batchedParams = BuildBatchParams<kBS>(params);

  for (int start = 0; start < isize(testData); start += kBS) {
    std::array<Matrix3x3r, kBS> Fs{};
    for (int lane = 0; lane < kBS; ++lane) {
      Fs[lane] = testData[(start + lane) % isize(testData)].deformationGradient;
    }
    auto const batchedF = mochi::test::LoadBatchMatrix3x3<kBS>(Fs);
    BatchDouble<kBS> energy MOCHI_NO_INIT;
    BatchReal3x3<kBS> pk1 MOCHI_NO_INIT;
    NdArray<BatchReal3x3<kBS>, 3, 3> tangent MOCHI_NO_INIT;
    BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
        batchedParams, batchedF, &energy, &pk1, &tangent, false, oracle);

    for (int lane = 0; lane < kBS; ++lane) {
      auto const& ref = testData[(start + lane) % isize(testData)];
      ExpectGoldenDataMatch<kBS>(ref, energy, pk1, tangent, lane);
    }
  }
}

// U * diag(sigma) * V^T for random rotations U and V, formed in double.
template <typename Generator>
[[nodiscard]] static Matrix3x3r MakeRotatedDeformation(
    Generator& generator,
    std::array<double, 3> const& sigma) {
  auto const U = GetRandomRotationMatrix(generator);
  auto const V = GetRandomRotationMatrix(generator);

  Matrix3x3r F{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double entry = 0.0;
      for (int k = 0; k < 3; ++k) {
        entry += static_cast<double>(U(i, k)) * sigma[k] * static_cast<double>(V(j, k));
      }
      F[i][j] = static_cast<real>(entry);
    }
  }
  return F;
}

// Lanes F = U * diag(sigma) * V^T on either side of a PSD threshold, at relative margins of 512 eps
// to sqrt(eps), scaled like rounding errors, which grow with jmaCondition:
//   - twist and flip, for poissonRatio > -0.9: lambdaHat^2 * (J - alpha)^2 * max_i(sigma_i^2)
//     against muHatK^2, with margins scaled by jmaCondition over its value 17/3 at
//     poissonRatio = 0.3, and the two largest singular values nearly equal, where values-only
//     singular values lose up to half their digits;
//   - scaling block, with twist and flip positive: its smallest eigenvalue over muHatK against
//     zero, with margins scaled by max(1, jmaCondition / 16), since near incompressibility that
//     ratio only reaches about -0.03; expansions for poissonRatio > -0.9, otherwise compressions
//     below J = 2/5 * alpha.
// About a quarter of the lanes are at or near rest, and none may count as indefinite: F = I or a
// rotation, on the twist and flip threshold, or, in odd batches, F = s * I instead of I, with s
// placing its margin at 12 eps * jmaCondition, 3/4 of the largest margin Correct exempts, unless
// Correct's cap binds, where s = 1. Fast drops the d^2J term in exactly the lanes the oracle counts
// as indefinite.
template <int kBS>
static void VerifySmithNeoHookeanCorrectOracleNearPsdBoundary(
    real youngsModulus,
    real poissonRatio) {
  SmithNeoHookeanMaterialParams params;
  params.youngsModulus = youngsModulus;
  params.poissonRatio = poissonRatio;
  params.psdStrategy = MaterialPsdStrategy::Fast;
  auto const batchedParams = BuildBatchParams<kBS>(params);
  auto const [lambda, mu] = utils::ComputeLameConstants(params.youngsModulus, params.poissonRatio);
  double const muHat = 4.0 / 3.0 * mu;
  double const lambdaHat = lambda + 5.0 / 6.0 * mu;
  double const alpha = 1.0 + 0.75 * muHat / lambdaHat;
  double const eps = std::numeric_limits<real>::epsilon();
  double const jmaCondition = (alpha + 1.0) / (alpha - 1.0);
  bool const expansion = poissonRatio > -0.9_r;
  // F = s * I has the margin (1 - s) * (6 / (alpha - 1) - 1) to first order.
  double const restMargin = 16.0 * jmaCondition < 8192.0 ? 12.0 * eps * jmaCondition : 0.0;
  real const restScale = static_cast<real>(1.0 - restMargin / (6.0 / (alpha - 1.0) - 1.0));

  // The smallest twist and flip eigenvalue and the smallest scaling block eigenvalue, over muHatK,
  // at sigma = t * (1, 1, beta) with t > 0 and 0 < beta <= 1. The scaling block has the eigenvector
  // (1, -1, 0); its other eigenvalues are those of its restriction to (1, 1, 0) / sqrt(2) and
  // (0, 0, 1).
  struct MinEigenvalues {
    double twistFlip;
    double scaling;
  };
  auto const minEigenvalues = [&](double t, double beta) {
    double const t3 = t * beta;
    double const J = t * t * t3;
    double const Ic = 2.0 * t * t + t3 * t3;
    double const muHatK = muHat * Ic / (Ic + 1.0);
    double const c3 = 2.0 * muHat / Sqr(Ic + 1.0);
    double const J2alphaLambda = (2.0 * J - alpha) * lambdaHat;
    double const a11 = muHatK + c3 * t * t + lambdaHat * Sqr(t * t3);
    double const a12 = c3 * t * t + J2alphaLambda * t3;
    double const a13 = c3 * t * t3 + J2alphaLambda * t;
    double const a33 = muHatK + c3 * t3 * t3 + lambdaHat * Sqr(t * t);
    double const p = a11 + a12;
    return MinEigenvalues{
        .twistFlip = 1.0 - lambdaHat * Abs(J - alpha) * t / muHatK,
        .scaling = Min(a11 - a12, 0.5 * (p + a33) - std::hypot(0.5 * (p - a33), Sqrt(2.0) * a13)) /
            muHatK};
  };

  auto generator = RandomGenerator(42);
  for (int batch = 0; batch < 64; ++batch) {
    std::array<Matrix3x3r, kBS> Fs{};
    std::array<bool, kBS> indefinite{};
    for (int lane = 0; lane < kBS; ++lane) {
      if (RandomUniformValue(generator, 0, 3) == 0) {
        Fs[lane] = RandomUniformValue(generator, 0, 1) == 0
            ? (batch % 2 == 0 ? 1_r : restScale) * Eye<3, real>()
            : ToNdArray3x3(ToSimdMatrix(GetRandomRotationMatrix(generator)));
        continue;
      }
      indefinite[lane] = RandomUniformValue(generator, 0, 1) == 1;
      double const margin =
          512.0 * eps * Pow(1.0 / (512.0 * Sqrt(eps)), RandomUniformValue(generator, 0.0, 1.0));
      std::array<double, 3> sigma{};
      if (expansion && (batch * kBS + lane) % 2 == 0) {
        // Bisect t for the target: twistFlipMargin tends to +inf as t -> 0 and is -1 at J = alpha.
        double const eta = Pow(10.0, RandomUniformValue(generator, -7.0, -2.0));
        double const beta = RandomUniformValue(generator, 0.3, 0.7);
        double const target = (indefinite[lane] ? margin : -margin) * 3.0 / 17.0 * jmaCondition;
        auto const twistFlipMargin = [&](double t) {
          double const J = t * t * t * (1.0 - eta) * beta;
          double const Ic = t * t * (1.0 + (1.0 - eta) * (1.0 - eta) + beta * beta);
          return Sqr(lambdaHat * (J - alpha) * t * (Ic + 1.0) / (muHat * Ic)) - 1.0;
        };

        double hi = std::cbrt(alpha / ((1.0 - eta) * beta));
        double lo = 1e-3 * hi;
        for (int i = 0; i < 100; ++i) {
          double const mid = 0.5 * (lo + hi);
          (twistFlipMargin(mid) > target ? lo : hi) = mid;
        }
        sigma = {lo, lo * (1.0 - eta), lo * beta};
      } else {
        // Walk from J = alpha or 2/5 * alpha, where the scaling block is positive definite, to the
        // first crossing of the target with twist and flip above 1e-3 * muHatK, clear of their
        // threshold so that the lane tests the scaling block alone, then bisect. Expansions cross
        // within a relative distance of about (alpha - 1) / alpha of J = alpha, hence the step.
        double const target = (indefinite[lane] ? -margin : margin) * Max(1.0, jmaCondition / 16.0);
        double const step = 1.0 + 1e-3 * (alpha - 1.0) / alpha;
        bool found = false;

        for (int attempt = 0; attempt < 100 && !found; ++attempt) {
          double const beta = expansion ? RandomUniformValue(generator, 0.6, 0.95)
                                        : RandomUniformValue(generator, 0.985, 1.0);
          double t0 = std::cbrt((expansion ? alpha : 0.4 * alpha) / beta);
          auto e0 = minEigenvalues(t0, beta);
          for (int i = 0; i < 1000 && !found; ++i) {
            double const t1 = expansion ? t0 * step : t0 / step;
            auto const e1 = minEigenvalues(t1, beta);
            if (e0.twistFlip > 1e-3 && e1.twistFlip > 1e-3 &&
                (e0.scaling > target) != (e1.scaling > target)) {
              double lo = t0;
              double hi = t1;
              for (int k = 0; k < 100; ++k) {
                double const mid = 0.5 * (lo + hi);
                double const scaling = minEigenvalues(mid, beta).scaling;
                ((scaling > target) == (e0.scaling > target) ? lo : hi) = mid;
              }
              sigma = {lo, lo, lo * beta};
              found = true;
            }
            t0 = t1;
            e0 = e1;
          }
        }
        ASSERT_TRUE(found);
      }

      Fs[lane] = MakeRotatedDeformation(generator, sigma);
    }
    auto const batchedF = mochi::test::LoadBatchMatrix3x3<kBS>(Fs);
    NdArray<BatchReal3x3<kBS>, 3, 3> correct MOCHI_NO_INIT;
    NdArray<BatchReal3x3<kBS>, 3, 3> dropped MOCHI_NO_INIT;
    NdArray<BatchReal3x3<kBS>, 3, 3> kept MOCHI_NO_INIT;
    BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
        batchedParams, batchedF, nullptr, nullptr, &correct, true, MaterialPsdOracle::Correct);
    BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
        batchedParams, batchedF, nullptr, nullptr, &dropped, true, MaterialPsdOracle::None);
    BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
        batchedParams, batchedF, nullptr, nullptr, &kept, false);
    for (int lane = 0; lane < kBS; ++lane) {
      // The alternatives differ only by the d^2J term, which can be much smaller than the tangent.
      auto const flat = [lane](NdArray<BatchReal3x3<kBS>, 3, 3> const& tangent) {
        Tensor3x3x3x3r const laneTangent = GetTangentLane(tangent, lane);
        return reinterpret_cast<NdArray<real, 81> const&>(laneTangent);
      };
      EXPECT_LE(
          Norm(flat(correct) - flat(indefinite[lane] ? dropped : kept)),
          0.25_r * Norm(flat(dropped) - flat(kept)));
    }
  }
}

// At the largest Poisson's ratio below 0.5, F = nextafter(1, 0) * I compresses enough to make the
// twist eigenvalues a few times mu below zero: the oracle must count every lane as indefinite, so
// Fast drops the d^2J term.
template <int kBS>
static void VerifySmithNeoHookeanCorrectOracleNearIncompressible() {
  SmithNeoHookeanMaterialParams params;
  params.youngsModulus = 1_r;
  params.poissonRatio = std::nextafter(0.5_r, 0_r);
  params.psdStrategy = MaterialPsdStrategy::Fast;
  auto const batchedParams = BuildBatchParams<kBS>(params);
  std::array<Matrix3x3r, kBS> Fs{};
  Fs.fill(std::nextafter(1_r, 0_r) * Eye<3, real>());
  auto const batchedF = mochi::test::LoadBatchMatrix3x3<kBS>(Fs);
  NdArray<BatchReal3x3<kBS>, 3, 3> correct MOCHI_NO_INIT;
  NdArray<BatchReal3x3<kBS>, 3, 3> dropped MOCHI_NO_INIT;
  BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
      batchedParams, batchedF, nullptr, nullptr, &correct, true, MaterialPsdOracle::Correct);
  BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
      batchedParams, batchedF, nullptr, nullptr, &dropped, true, MaterialPsdOracle::None);
  for (int lane = 0; lane < kBS; ++lane) {
    EXPECT_EQ(GetTangentLane(dropped, lane), GetTangentLane(correct, lane));
  }
}

#if MOCHI_USE_EIGEN
// Batches whose lanes all have a positive definite scaling block, so that the projection corrects
// the unprojected tangent along the twist and flip modes: a compression with negative twist
// eigenvalues, alternating lane by lane with stretches where one or two flip eigenvalues are
// negative and with 15:1 needles, just inside the bound, where the corrections need the SVD to be
// accurate and to pair U and V consistently. Every fourth lane, from lane 3, replaces the
// compression with a 15:1 needle with J = alpha, where the d^2J term vanishes and nothing needs
// clamping: the corrections leave it unprojected, to 16 eps, while the eigensystem path, from
// singular vectors only accurate to about (sigma0 / sigma1)^2 eps, is up to about 44 eps off, so
// these checks catch a gate that always falls back, if not every batch that falls back. The
// projection must match Eigen's to rounding: 128 eps of the unprojected tangent's norm. The random
// test deformations, with singular values up to 1, never reach a positive definite scaling block
// with a negative flip.
template <int kBS>
static void VerifySmithNeoHookeanTwistAndFlipProjection() {
  constexpr std::array<double, 3> kCompression = {0.95, 0.95, 0.9};
  constexpr std::pair<real, std::array<double, 3>> kCases[] = {
      {-0.1_r, {3.175, 2.25, 0.5}}, // Two negative flips, the lowest at -2.6% of the norm.
      {0.3_r, {2.3, 1.525, 0.5}}, // One negative flip, at -1.6%.
      {0.4_r, {7.5, 0.5, 0.25}}, // Needle with distinct small singular values.
      {0.4_r, {6.0, 0.4, 0.4}}}; // Needle with equal small singular values.

  auto generator = RandomGenerator(7);
  for (auto const& [poissonRatio, sigma] : kCases) {
    // The kernel's 1 + 3/4 * muHat / lambdaHat.
    double const alpha = 1.0 + 6.0 * (1.0 - 2.0 * poissonRatio) / (5.0 + 2.0 * poissonRatio);
    double const t = std::cbrt(alpha / 15.0);
    std::array<double, 3> const unclampedNeedle = {15.0 * t, t, t};
    std::array<Matrix3x3r, kBS> Fs{};
    for (int lane = 0; lane < kBS; ++lane) {
      Fs[lane] = MakeRotatedDeformation(
          generator, lane % 2 == 0 ? sigma : (lane % 4 == 1 ? kCompression : unclampedNeedle));
    }
    auto const batchedF = mochi::test::LoadBatchMatrix3x3<kBS>(Fs);

    for (auto psdStrategy : kAnalyticPsdProjectionStrategies) {
      auto const batchedParams = BuildBatchParams<kBS>(SmithNeoHookeanMaterialParams{
          .youngsModulus = 1e5_r, .poissonRatio = poissonRatio, .psdStrategy = psdStrategy});
      NdArray<BatchReal3x3<kBS>, 3, 3> unprojected MOCHI_NO_INIT;
      NdArray<BatchReal3x3<kBS>, 3, 3> projected MOCHI_NO_INIT;
      BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
          batchedParams, batchedF, nullptr, nullptr, &unprojected, false);
      BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
          batchedParams, batchedF, nullptr, nullptr, &projected, true, MaterialPsdOracle::None);
      ExpectAnalyticPsdProjection<kBS>(
          unprojected, projected, psdStrategy, 128 * std::numeric_limits<real>::epsilon());
      for (int lane = 3; lane < kBS; lane += 4) {
        auto const unprojectedLane = GetTangentLane(unprojected, lane);
        auto const projectedLane = GetTangentLane(projected, lane);
        auto const& unprojectedFlat = reinterpret_cast<NdArray<real, 81> const&>(unprojectedLane);
        EXPECT_LE(
            Norm(reinterpret_cast<NdArray<real, 81> const&>(projectedLane) - unprojectedFlat),
            16 * std::numeric_limits<real>::epsilon() * Norm(unprojectedFlat));
      }
    }
  }

  // Needles beyond the bound, with J near 0.8 * alpha, where the corrections fail first: every lane
  // falls back, and the projection stays positive semidefinite. Without the bound, U is too
  // inaccurate for the corrections, which fail on the first shape in float and on the second in
  // double.
  for (auto const& sigma : {std::array{175.0, 0.105, 0.0525}, std::array{8000.0, 0.0155, 0.0078}}) {
    for (int repeat = 0; repeat < 2; ++repeat) {
      for (auto psdStrategy : kAnalyticPsdProjectionStrategies) {
        std::array<Matrix3x3r, kBS> Fs{};
        for (auto& F : Fs) {
          F = MakeRotatedDeformation(generator, sigma);
        }
        NdArray<BatchReal3x3<kBS>, 3, 3> projected MOCHI_NO_INIT;
        BatchedSmithNeoHookeanConstitutiveResponse<kBS>(
            BuildBatchParams<kBS>(SmithNeoHookeanMaterialParams{
                .youngsModulus = 1e5_r, .poissonRatio = 0.4_r, .psdStrategy = psdStrategy}),
            mochi::test::LoadBatchMatrix3x3<kBS>(Fs),
            nullptr,
            nullptr,
            &projected,
            true,
            MaterialPsdOracle::None);
        for (int lane = 0; lane < kBS; ++lane) {
          ExpectPsdTangent(GetTangentLane(projected, lane));
        }
      }
    }
  }
}
#endif // MOCHI_USE_EIGEN

template <int kBS>
static void VerifyActiveNeoHookeanComposite() {
  for (int testIdx = 0; testIdx < kBatchedMaterialTestCases; ++testIdx) {
    auto const params = MakeRandomMaterialParams<ActiveNeoHookeanMaterialParams>(
        testIdx, MaterialPsdStrategy::None);

    std::array<Matrix3x3r, kBS> Fs = MakeBatchFs<kBS>(testIdx);
    auto const batchedF = mochi::test::LoadBatchMatrix3x3<kBS>(Fs);

    for (bool projectPsd : {false, true}) {
      auto const outputs = EvalActiveNeoHookeanComponents<kBS>(params, batchedF, projectPsd);

      for (int lane = 0; lane < kBS; ++lane) {
        ExpectEnergyNear(
            outputs.smith.energy[lane] + outputs.aniso.energy[lane],
            outputs.composite.energy[lane]);
        ExpectMatrixNear(
            GetPk1Lane(outputs.smith.pk1, lane) + GetPk1Lane(outputs.aniso.pk1, lane),
            GetPk1Lane(outputs.composite.pk1, lane));
        ExpectTensorNear(
            GetTangentLane(outputs.smith.tangent, lane) +
                GetTangentLane(outputs.aniso.tangent, lane),
            GetTangentLane(outputs.composite.tangent, lane));
      }
    }
  }
}

static void VerifyActiveNeoHookeanDefaultParamsComposite() {
  constexpr int kBS = 1;
  ActiveNeoHookeanMaterialParams params;
  EXPECT_GT(params.passiveIsotropic.youngsModulus, 0_r);
  EXPECT_GT(params.activeAnisotropic.alpha, 0_r);
  EXPECT_GT(params.activeAnisotropic.length, 0_r);

  for (int testIdx = 0; testIdx < kBatchedMaterialTestCases; ++testIdx) {
    std::array<Matrix3x3r, kBS> Fs{
        ToNdArray3x3(ToSimdMatrix(Matrix<real, 3, 3>::Random(testIdx, -1_r, 1_r)))};
    auto const batchedF = mochi::test::LoadBatchMatrix3x3<kBS>(Fs);

    for (bool projectPsd : {false, true}) {
      auto const outputs = EvalActiveNeoHookeanComponents<kBS>(params, batchedF, projectPsd);

      ExpectEnergyNear(
          outputs.smith.energy[0] + outputs.aniso.energy[0], outputs.composite.energy[0]);
      ExpectMatrixNear(
          GetPk1Lane(outputs.smith.pk1, 0) + GetPk1Lane(outputs.aniso.pk1, 0),
          GetPk1Lane(outputs.composite.pk1, 0));
      ExpectTensorNear(
          GetTangentLane(outputs.smith.tangent, 0) + GetTangentLane(outputs.aniso.tangent, 0),
          GetTangentLane(outputs.composite.tangent, 0));
    }
  }
}

// Runs generic batched checks for the linear elastic material.
TEST(BatchedMaterials, LinearElastic) {
  RunMaterialTests<LinearElasticSpec>();
}

// Runs generic batched checks for St. Venant-Kirchhoff, including PSD projections.
TEST(BatchedMaterials, StVenantKirchhoff) {
  RunMaterialTests<StVenantKirchhoffSpec>();
}

// Runs generic Smith neo-Hookean checks for the default oracle and each explicit oracle, and checks
// the projection where only twist and flip eigenvalues need clamping.
TEST(BatchedMaterials, SmithNeoHookean) {
  RunMaterialTests<SmithNeoHookeanSpec>();
  for (int i = 0; i < static_cast<int>(MaterialPsdOracle::Count); ++i) {
    RunSmithNeoHookeanOracleMaterialTests(static_cast<MaterialPsdOracle>(i));
  }
#if MOCHI_USE_EIGEN
  VerifySmithNeoHookeanTwistAndFlipProjection<1>();
  VerifySmithNeoHookeanTwistAndFlipProjection<4>();
  VerifySmithNeoHookeanTwistAndFlipProjection<8>();
#endif
}

// Checks the Smith neo-Hookean Correct oracle's decisions at rest and near the PSD boundary, for
// strongly auxetic to nearly incompressible materials whose squared Young's moduli are the smallest
// normal number or whose fourth powers overflow float, and slightly compressed at the largest
// Poisson's ratio below 0.5.
TEST(BatchedMaterials, SmithNeoHookeanCorrectOracleDecisions) {
  for (real const youngsModulus : {Sqrt(std::numeric_limits<real>::min()), 1e11_r}) {
    for (real const poissonRatio : {-0.95_r, -0.5_r, 0_r, 0.3_r, 0.45_r, 0.49_r, 0.499_r}) {
      VerifySmithNeoHookeanCorrectOracleNearPsdBoundary<1>(youngsModulus, poissonRatio);
      VerifySmithNeoHookeanCorrectOracleNearPsdBoundary<4>(youngsModulus, poissonRatio);
      VerifySmithNeoHookeanCorrectOracleNearPsdBoundary<8>(youngsModulus, poissonRatio);
    }
  }
  VerifySmithNeoHookeanCorrectOracleNearIncompressible<1>();
  VerifySmithNeoHookeanCorrectOracleNearIncompressible<4>();
  VerifySmithNeoHookeanCorrectOracleNearIncompressible<8>();
}

// Runs generic batched checks for Kim neo-Hookean, including rest, rigid-motion, and linear-limit
// invariants.
TEST(BatchedMaterials, KimNeoHookean) {
  RunMaterialTests<KimNeoHookeanSpec>();
}

// Runs generic batched checks for ARAP, including rigid-motion and minimum-energy invariants.
TEST(BatchedMaterials, Arap) {
  RunMaterialTests<ArapSpec>();
}

// Runs generic batched checks for active anisotropic ARAP, including rest, rigid-motion, and
// minimum-energy invariants.
TEST(BatchedMaterials, ActiveAnisoArap) {
  RunMaterialTests<ActiveAnisoArapSpec>();
}

// Runs generic batched checks for active shape-targeting ARAP, including matching-target states.
TEST(BatchedMaterials, ActiveShapeTargetingArap) {
  RunMaterialTests<ActiveShapeTargetingArapSpec>();
}

// Runs generic batched checks for active neo-Hookean, including rest, rigid-motion, and
// minimum-energy invariants.
TEST(BatchedMaterials, ActiveNeoHookean) {
  RunMaterialTests<ActiveNeoHookeanSpec>();
}

// Compares St. Venant-Kirchhoff batched outputs against golden data.
TEST(BatchedMaterials, StVenantKirchhoffGoldenData) {
  VerifyStVenantKirchhoffGoldenData<1>();
  VerifyStVenantKirchhoffGoldenData<4>();
  VerifyStVenantKirchhoffGoldenData<8>();
}

// Compares Smith neo-Hookean batched outputs against golden data for every oracle.
TEST(BatchedMaterials, SmithNeoHookeanGoldenData) {
  for (int i = 0; i < static_cast<int>(MaterialPsdOracle::Count); ++i) {
    auto const oracle = static_cast<MaterialPsdOracle>(i);
    VerifySmithNeoHookeanGoldenData<1>(oracle);
    VerifySmithNeoHookeanGoldenData<4>(oracle);
    VerifySmithNeoHookeanGoldenData<8>(oracle);
  }
}

// Verifies active neo-Hookean equals the sum of its Smith and active anisotropic ARAP parts.
TEST(BatchedMaterials, ActiveNeoHookeanComposite) {
  VerifyActiveNeoHookeanDefaultParamsComposite();
  VerifyActiveNeoHookeanComposite<1>();
  VerifyActiveNeoHookeanComposite<4>();
  VerifyActiveNeoHookeanComposite<8>();
}

[[nodiscard]] static real TangentTrace(Tensor3x3x3x3r const& tangent) {
  real trace = 0_r;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      trace += tangent[i][j][i][j];
    }
  }
  return trace;
}

// Verifies that collapsed and reflected lanes drop only singular modes left after projection.
TEST(BatchedMaterials, ArapSingularTwistModes) {
  Matrix3x3r const identity = Eye<3, real>();
  Matrix3x3r reflected = identity;
  reflected[2][2] = -1_r;
  std::array<Matrix3x3r, 4> const Fs = {Matrix3x3r{}, reflected, identity, identity};
  auto const F = mochi::test::LoadBatchMatrix3x3<4>(Fs);

  for (auto strategy : ArapSpec::kSupportedPsdStrategies) {
    auto const params = BuildBatchParams<4>(ArapMaterialParams{.psdStrategy = strategy});
    BatchedMaterialOutputs<4> out;
    BatchedArapConstitutiveResponse<4>(params, F, nullptr, nullptr, &out.tangent, true);
    EXPECT_TRUE(IsFinite(out.tangent));

    // At reflection, six modes have stiffness μ and one twist has zero stiffness.
    // Projection clamps the other two to ε; dropping their corrections leaves μ each.
    bool const clamp = params.psdStrategy == MaterialPsdStrategy::Projection;
    EXPECT_NEAR_RTOL(
        (clamp ? 6_r : 8_r) * params.stiffness[1],
        TangentTrace(GetTangentLane(out.tangent, 1)),
        1e-5_r);

    EXPECT_NEAR_RTOL(0.5_r * params.stiffness[2], out.tangent[0][1][0][1][2], 1e-5_r);
  }
}

// Verifies that a zero target, reflection and QR underflow do not corrupt a regular lane.
TEST(BatchedMaterials, ActiveShapeTargetingArapSingularTwistModes) {
  Matrix3x3r const identity = Eye<3, real>();
  Matrix3x3r reflected = identity;
  reflected[2][2] = -1_r;

  std::array<ActiveShapeTargetingArapMaterialParams, 4> params{};
  // S = 0 in lane 0, so the energy is μ ‖F‖² / 2 and the tangent is μ I.
  params[0].shapeTargetTensor = {-1_r, 0_r, 0_r, -1_r, 0_r, -1_r};

  // Scale F so the twist coefficient stays finite even though its squared QR norm underflows.
  constexpr real eps = std::numeric_limits<real>::epsilon();
  constexpr real d = kSqrtMinNormal<real> * eps;
  params[2].shapeTargetTensor = {-1_r, d, 0_r, -1_r, 0_r, 0_r};
  Matrix3x3r stretched = identity;
  stretched[0][0] = -2_r / eps;
  stretched[1][1] = 2_r / eps;
  std::array<Matrix3x3r, 4> const Fs = {identity, reflected, stretched, identity};

  for (auto strategy : ActiveShapeTargetingArapSpec::kSupportedPsdStrategies) {
    for (auto& p : params) {
      p.psdStrategy = strategy;
    }
    auto const out = EvalBatchedFull<ActiveShapeTargetingArapSpec, 4>(
        params, {0, 1, 2, 3}, Fs, BatchedParamLayout::PerElementHeterogeneous, true);
    EXPECT_TRUE(IsFinite(out.tangent));

    EXPECT_EQ(params[0].stiffness * kFourthOrderEye, GetTangentLane(out.tangent, 0));
    EXPECT_EQ(params[0].stiffness * identity, GetPk1Lane(out.pk1, 0));

    // Reflection leaves one finite twist, which only per-term projection removes.
    bool const perTerm = strategy == MaterialPsdStrategy::PerTermProjection;
    EXPECT_NEAR_RTOL(
        (perTerm ? 9_r : 8_r) * params[1].stiffness,
        TangentTrace(GetTangentLane(out.tangent, 1)),
        1e-5_r);

    // The other two twists each subtract μ from the trace unless projected away.
    EXPECT_NEAR_RTOL(
        (perTerm ? 9_r : 7_r) * params[2].stiffness,
        TangentTrace(GetTangentLane(out.tangent, 2)),
        1e-5_r);

    real const shear = perTerm ? 1_r : 0.5_r;
    EXPECT_NEAR_RTOL(shear * params[3].stiffness, out.tangent[0][1][0][1][3], 1e-5_r);
  }
}

// Verifies that a discarded twist cannot displace either of the two active QR directions.
TEST(BatchedMaterials, ActiveShapeTargetingArapDiscardedTwist) {
  constexpr real b = std::numeric_limits<real>::epsilon() / 2_r;
  Matrix3x3r F{};
  F[0][0] = 1_r;
  F[0][1] = b * b / 32_r;
  ActiveShapeTargetingArapMaterialParams const params{
      .shapeTargetTensor = {-1_r, 0_r, 0_r, -1_r, 2_r, b - 1_r},
      .psdStrategy = MaterialPsdStrategy::Projection};

  // F S has rank one. Projection clamps the two finite twists, leaving seven modes at μ.
  auto const out = EvalBatchedFull<ActiveShapeTargetingArapSpec, 1>(
      {params}, {0}, {F}, BatchedParamLayout::Homogeneous, true);
  auto const tangent = GetTangentLane(out.tangent, 0);
  EXPECT_TRUE(IsFinite(tangent));
  EXPECT_NEAR_RTOL(7_r * params.stiffness, TangentTrace(tangent), 1e-5_r);
}

// Verifies that a collapsed fiber contributes nothing, tiny stretches retain their stiffness
// even at zero reference length, and a regular neighbor is unaffected.
TEST(BatchedMaterials, ActiveAnisoArapDegenerateLane) {
  Matrix3x3r const identity = Eye<3, real>();
  Matrix3x3r collapsed = identity;
  collapsed[0][0] = 0_r;

  // Exercise a subnormal squared stretch and roundoff in the unit direction. Probe at
  // runtime: if subnormals flush to zero, double the stretch to keep this lane active.
  real const volatile tiny = 0.91_r * kSqrtMinNormal<real>;
  real const stretch = tiny * tiny > 0_r ? tiny : 2_r * tiny;

  // The tilted fiber has a normal squared stretch but a subnormal first squared component.
  Matrix3x3r tilted{};
  tilted[0][0] = 0.5_r * kSqrtMinNormal<real>;
  tilted[2][0] = kSqrtMinNormal<real>;
  std::array<Matrix3x3r, 4> const Fs = {collapsed, stretch * identity, tilted, identity};

  std::array<ActiveAnisoArapMaterialParams, 4> params{};
  params[2].length = 0_r;

  for (auto strategy : ActiveAnisoArapSpec::kSupportedPsdStrategies) {
    for (auto& p : params) {
      p.psdStrategy = strategy;
    }
    auto const out = EvalBatchedFull<ActiveAnisoArapSpec, 4>(
        params, {0, 1, 2, 3}, Fs, BatchedParamLayout::PerElementHeterogeneous, true);
    EXPECT_TRUE(IsFinite(out.tangent));

    EXPECT_EQ(0.0, out.energy[0]);
    EXPECT_EQ(Matrix3x3r{}, GetPk1Lane(out.pk1, 0));
    EXPECT_EQ(Tensor3x3x3x3r{}, GetTangentLane(out.tangent, 0));

    // For an x-aligned fiber the three nontrivial modes are the entries of column 0.
    real const alpha = params[1].alpha;
    real const transverse = alpha * (1_r - 1_r / stretch);
    real const projected = strategy == MaterialPsdStrategy::AbsEigenProjection ? -transverse : 0_r;
    real const expected = strategy == MaterialPsdStrategy::None ? transverse : projected;
    EXPECT_NEAR(0.5_r * alpha, out.energy[1], 1e-5_r * alpha);
    EXPECT_NEAR_RTOL(-alpha, out.pk1[0][0][1], 1e-5_r);
    EXPECT_NEAR_RTOL(alpha, out.tangent[0][0][0][0][1], 1e-5_r);
    EXPECT_NEAR_RTOL(expected, out.tangent[1][0][1][0][1], 1e-5_r);

    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR_RTOL(params[2].alpha, out.tangent[i][0][i][0][2], 1e-5_r);
    }

    EXPECT_EQ(0.0, out.energy[3]);
    EXPECT_EQ(Matrix3x3r{}, GetPk1Lane(out.pk1, 3));
    EXPECT_NEAR_RTOL(params[3].alpha, out.tangent[0][0][0][0][3], 1e-5_r);
  }
}

// Verifies per-element Lame parameters built from E/nu arrays match direct conversion.
TEST(BatchedMaterials, BuildPerElementLameParamsFromArrays) {
  // Multi-element heterogeneous case: distinct E and nu per element, including negative nu.
  DynamicArray<real> E = {1e3_r, 1e4_r, 5e5_r, 2e6_r};
  DynamicArray<real> nu = {-0.4_r, 0_r, 0.25_r, 0.45_r};
  auto const peDefault = BuildPerElementLameParams(MakeConstSpan(E), MakeConstSpan(nu));
  ASSERT_EQ(isize(E), isize(peDefault.lambda));
  ASSERT_EQ(isize(E), isize(peDefault.mu));
  EXPECT_EQ(MaterialPsdStrategy::MaterialDefault, peDefault.psdStrategy);
  for (int i = 0; i < isize(E); ++i) {
    auto const [lambda, mu] = utils::ComputeLameConstants(E[i], nu[i]);
    EXPECT_NEAR_RTOL(lambda, peDefault.lambda[i], kBatchedMaterialRelTol);
    EXPECT_NEAR_RTOL(mu, peDefault.mu[i], kBatchedMaterialRelTol);
  }

  // Custom PSD strategy is propagated.
  auto const pePsd = BuildPerElementLameParams(
      MakeConstSpan(E), MakeConstSpan(nu), MaterialPsdStrategy::Projection);
  EXPECT_EQ(MaterialPsdStrategy::Projection, pePsd.psdStrategy);

  // Single-element case.
  DynamicArray<real> Eone = {1e5_r};
  DynamicArray<real> nuOne = {0.3_r};
  auto const peOne = BuildPerElementLameParams(MakeConstSpan(Eone), MakeConstSpan(nuOne));
  EXPECT_EQ(1, isize(peOne.lambda));
  EXPECT_EQ(1, isize(peOne.mu));
  auto const [lambdaOne, muOne] = utils::ComputeLameConstants(Eone[0], nuOne[0]);
  EXPECT_NEAR_RTOL(lambdaOne, peOne.lambda[0], kBatchedMaterialRelTol);
  EXPECT_NEAR_RTOL(muOne, peOne.mu[0], kBatchedMaterialRelTol);
}

// Verifies heterogeneous per-element gather honors permuted and repeated element indices.
TEST(BatchedMaterials, PerElementGatherUsesPermutedAndRepeatedIndices) {
  constexpr int kBS = 4;
  VerifyBatchedMatchesSingleLaneBatched<
      KimNeoHookeanSpec,
      kBS,
      BatchedParamLayout::PerElementHeterogeneous>(MakePermutedElementIndices<kBS>());
  VerifyBatchedMatchesSingleLaneBatched<
      KimNeoHookeanSpec,
      kBS,
      BatchedParamLayout::PerElementHeterogeneous>(MakeRepeatedElementIndices<kBS>());
}
