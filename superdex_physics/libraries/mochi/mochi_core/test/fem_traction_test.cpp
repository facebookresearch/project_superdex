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

#include <mochi_core/element_operations/fem_traction.h>
#include <mochi_core/elements/triangular/finite_element.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/test/batched_work_test_utils.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/dynamic_array.h>

#include <gtest/gtest.h>

using namespace mochi;
using namespace mochi::fem;

// The batched traction kernel is position-independent: the callback supplies force / dforce /
// energy per (element, quad point), and the kernel integrates them against the face basis. This
// test validates that integration against a closed-form reference computed directly from the
// face element's basis and quadrature weights, and the mesh's face normals:
//   res[f,d]            = -normal[d] * sum_q (q + 1) * N_f(q) * w_q * w_e
//   dRes[(f,r),(g,c)]   = -dforce[r][c] * sum_q (q + 1) * N_f(q) N_g(q) * w_q * w_e
//   energy              =  cbEnergy * sum_q w_q * w_e
// The callback supplies a general, non-symmetric, per-element-scaled dforce[r][c] so the full
// off-diagonal dResidual assembly (and any r/c transpose) is exercised, not just the diagonal.
// The lanes cycle through the faces, and the callback masks odd-indexed elements, so per-lane
// masking (active vs inactive) is exercised (mixed-lane). Passing implies correctness, including
// the mask and the kNumFields==4 (extra non-spatial DoF) layout.

template <int kNumQuadPoints>
using FaceElement = triangular::Pk2DElement<1, kNumQuadPoints>;
static constexpr int kNumFaces = 4;
// General non-symmetric per-component force gradient dforce[r][c] (diagonally dominant for a
// well-conditioned dResidual), scaled per element in the callback / reference below.
static constexpr real kBaseDForce[3][3] = {
    {3.0_r, 0.2_r, -0.3_r},
    {0.4_r, 2.5_r, 0.5_r},
    {-0.6_r, 0.7_r, 4.0_r}};
static constexpr real kRefTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9_r : 1e-5_r;

// Batched callback: face-normal force, non-symmetric per-element-scaled dforce, and a simple
// per-element energy. Odd-indexed elements produce no force (mask coverage).
template <int kBS>
static auto MakeBatchedTraction(Span<Real3 const> normals) {
  using V = BatchReal<kBS>;
  using Vd = BatchDouble<kBS>;
  using V3 = BatchReal3<kBS>;
  return [normals](
             NdArray<int, kBS> const& elementIndices,
             int q,
             Vd* outEnergy,
             V3* outForce,
             BatchReal3x3<kBS>* outDForce,
             NdArray<bool, kBS>& outHasForce) {
    for (int b = 0; b < kBS; ++b) {
      outHasForce[b] = (elementIndices[b] % 2 == 0);
    }
    if (outEnergy) {
      alignas(alignof(Vd)) double energyStaging[Vd::kSize]{};
      for (int b = 0; b < kBS; ++b) {
        energyStaging[b] = static_cast<double>(elementIndices[b]) + 0.5;
      }
      *outEnergy = Load<Vd>(energyStaging);
    }
    real const scale = static_cast<real>(q + 1); // Tells the nodes of a face apart.
    alignas(alignof(V)) real staging[V::kSize]{};
    if (outForce) {
      for (int d = 0; d < 3; ++d) {
        for (int b = 0; b < kBS; ++b) {
          staging[b] = scale * normals[elementIndices[b]][d];
        }
        (*outForce)[d] = Load<V>(staging);
      }
    }
    if (outDForce) {
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          for (int b = 0; b < kBS; ++b) {
            staging[b] =
                scale * kBaseDForce[r][c] * (1_r + 0.1_r * static_cast<real>(elementIndices[b]));
          }
          (*outDForce)[r][c] = Load<V>(staging);
        }
      }
    }
  };
}

// Closed-form reference matching MakeBatchedTraction, computed from the face geometry directly.
template <class FaceT, int kNumFields>
static void ComputeReference(
    FaceT const& face,
    Real3 const& normal,
    int elementIndex,
    real extraWeight,
    NdArray<real, FaceT::kNumDofs * kNumFields>& refRes,
    NdArray<real, (FaceT::kNumDofs * kNumFields) * (FaceT::kNumDofs * kNumFields)>& refDRes,
    double& refEnergy) {
  constexpr int kNumNodes = FaceT::kNumDofs;
  constexpr int kNumDof = kNumNodes * kNumFields;
  refRes = {};
  refDRes = {};
  refEnergy = 0.0;

  bool const active = (elementIndex % 2 == 0);
  if (!active) {
    return;
  }

  real area = 0_r;
  for (int q = 0; q < FaceT::kNumQuadPoints; ++q) {
    area += face.quadWeights[q] * extraWeight;
  }
  refEnergy = (static_cast<double>(elementIndex) + 0.5) * static_cast<double>(area);

  for (int f = 0; f < kNumNodes; ++f) {
    real integral = 0_r;
    for (int q = 0; q < FaceT::kNumQuadPoints; ++q) {
      integral +=
          static_cast<real>(q + 1) * face.kBasisEvaluated[q][f] * face.quadWeights[q] * extraWeight;
    }
    for (int d = 0; d < 3; ++d) {
      refRes[f * kNumFields + d] = -normal[d] * integral;
    }
  }

  real const dforceScale = 1_r + 0.1_r * static_cast<real>(elementIndex);
  for (int f = 0; f < kNumNodes; ++f) {
    for (int g = 0; g < kNumNodes; ++g) {
      real mass = 0_r;
      for (int q = 0; q < FaceT::kNumQuadPoints; ++q) {
        mass += static_cast<real>(q + 1) * face.kBasisEvaluated[q][f] * face.kBasisEvaluated[q][g] *
            face.quadWeights[q] * extraWeight;
      }
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          refDRes[(f * kNumFields + r) * kNumDof + (g * kNumFields + c)] =
              -kBaseDForce[r][c] * dforceScale * mass;
        }
      }
    }
  }
}

template <int kBS, class FaceT, int kNumFields>
static void VerifyBatchedTraction(OutputConfig cfg) {
  constexpr int kNumNodes = FaceT::kNumDofs;
  constexpr int kDim = kNumNodes * kNumFields;

  TetrahedralMesh const mesh(test::CreateMinimalTetMeshSingleTet());
  auto const faces = FaceT::CreateElements(*mesh.GetBoundaryMesh());
  auto const normals = mesh.GetBoundaryMesh()->GetElementNormals();
  auto const batchedTraction = MakeBatchedTraction<kBS>(normals);

  DynamicArray<real> extraWeights(kNumFaces);
  for (int i = 0; i < kNumFaces; ++i) {
    extraWeights[i] = 1_r + 0.1_r * static_cast<real>(i);
  }

  for (int trial = 0; trial < kNumTrials; ++trial) {
    NdArray<int, kBS> elementIndices{};
    for (int b = 0; b < kBS; ++b) {
      elementIndices[b] = (trial + b) % kNumFaces;
    }

    BatchDouble<kBS> energy{0.0};
    fem::BatchElementVector<kBS, FaceT, kNumFields> res{};
    fem::BatchElementMatrix<kBS, FaceT, kNumFields> dres{};
    bool const wrote = TractionWork<kBS, FaceT, kNumFields>(
        elementIndices,
        MakeConstSpan(faces),
        cfg.energy ? &energy : nullptr,
        cfg.residual ? &res : nullptr,
        cfg.dresidual ? &dres : nullptr,
        batchedTraction,
        MakeConstSpan(extraWeights));

    bool expectedWrote = false;
    for (int b = 0; b < kBS; ++b) {
      expectedWrote |= (elementIndices[b] % 2 == 0);
    }
    EXPECT_EQ(expectedWrote, wrote);

    for (int b = 0; b < kBS; ++b) {
      int const e = elementIndices[b];
      NdArray<real, kDim> refRes;
      NdArray<real, kDim * kDim> refDRes;
      double refEnergy = 0.0;
      ComputeReference<FaceT, kNumFields>(
          faces[e], normals[e], e, extraWeights[e], refRes, refDRes, refEnergy);

      if (cfg.energy) {
        ExpectNearEnergy(refEnergy, energy[b], kRefTol);
      }
      if (cfg.residual) {
        NdArray<real, kDim> actualRes;
        for (int k = 0; k < kDim; ++k) {
          actualRes[k] = res[k][b];
        }
        ExpectNearL2(refRes, actualRes, kRefTol);
      }
      if (cfg.dresidual) {
        NdArray<real, kDim * kDim> actualDRes;
        for (int k = 0; k < kDim * kDim; ++k) {
          actualDRes[k] = dres[k][b];
        }
        ExpectNearL2(refDRes, actualDRes, kRefTol);
      }
    }
  }
}

TEST(Traction, MatchesReference) {
  for (auto cfg : kAllOutputConfigs) {
    RunAllBatchSizes([&]<int kBS>() { VerifyBatchedTraction<kBS, FaceElement<1>, 3>(cfg); });
    RunAllBatchSizes([&]<int kBS>() { VerifyBatchedTraction<kBS, FaceElement<1>, 4>(cfg); });
    RunAllBatchSizes([&]<int kBS>() { VerifyBatchedTraction<kBS, FaceElement<3>, 3>(cfg); });
    RunAllBatchSizes([&]<int kBS>() { VerifyBatchedTraction<kBS, FaceElement<3>, 4>(cfg); });

    // The weights of this rule differ between quadrature points.
    RunAllBatchSizes([&]<int kBS>() { VerifyBatchedTraction<kBS, FaceElement<6>, 3>(cfg); });
  }
}
