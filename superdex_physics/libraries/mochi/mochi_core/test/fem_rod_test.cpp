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

#include <gtest/gtest.h>
#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/materials/material_params_utils.h>
#include <mochi_core/test/batched_work_test_utils.h>
#include <mochi_core/test/fem_rod_test_helpers.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/quaternion.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <utility>

using namespace mochi;
using namespace mochi::fem;
using namespace mochi::test;

class FemRodTest : public ::testing::Test {
 protected:
  // Finite difference parameters
  static constexpr real kEps = MOCHI_USE_DOUBLE_PRECISION ? 1e-7_r : 1e-3_r;
  static constexpr real kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-2_r;

  void SetUp() override {
    // Set up common test data
    SetupTestRodStencil();
  }

  void SetupTestRodStencil() {
    // Create a simple rod stencil with 3 nodes
    // Reference positions
    _testRefNodes[0] = Real3{0.1_r, 0_r, 0_r}; // Node 0
    _testRefNodes[1] = Real3{1_r, 0_r, 0_r}; // Node 1
    _testRefNodes[2] = Real3{2.3_r, 0_r, 0_r}; // Node 2

    // Convert to SIMD Vec4r for computation
    _testX[0] = ToSimd(_testRefNodes[0]);
    _testX[1] = ToSimd(_testRefNodes[1]);
    _testX[2] = ToSimd(_testRefNodes[2]);

    // Test displacements (includes both position and twist angle for each node)
    _testDisplacements[0] = 0.1_r; // u_x node 0
    _testDisplacements[1] = 0.2_r; // u_y node 0
    _testDisplacements[2] = 0.3_r; // u_z node 0
    _testDisplacements[3] = 0.1_r; // theta node 0
    _testDisplacements[4] = 0.15_r; // u_x node 1
    _testDisplacements[5] = 0.25_r; // u_y node 1
    _testDisplacements[6] = 0.35_r; // u_z node 1
    _testDisplacements[7] = 0.15_r; // theta node 1
    _testDisplacements[8] = 0.2_r; // u_x node 2
    _testDisplacements[9] = 0.3_r; // u_y node 2
    _testDisplacements[10] = 0.4_r; // u_z node 2
    _testDisplacements[11] = 0.2_r; // theta node 2
  }

  // Test data
  NdArray<Real3, kNumRodStencilNodes> _testRefNodes{};
  NdArray<Vec4r, kNumRodStencilNodes> _testX{};
  NdArray<real, kNumRodStencilDofs> _testDisplacements{};
};

// ===== IntegratedCurvatureBinormal Tests =====

TEST_F(FemRodTest, IntegratedCurvatureBinormal_RightAngle) {
  Vec4r const e0Hat = Vec4r{1_r, 0_r, 0_r};
  Vec4r const e1Hat = Vec4r{0_r, 1_r, 0_r};

  Vec4r const result = IntegratedCurvatureBinormal(e0Hat, e1Hat);

  Vec4r const expected = Vec4r{0_r, 0_r, 2_r};
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR_EQ(result[i], expected[i]);
  }
}

TEST_F(FemRodTest, IntegratedCurvatureBinormal_Straight) {
  Vec4r const e0Hat = Normalize<3>(Vec4r{1_r, 2_r, 3_r});
  Vec4r const e1Hat = e0Hat;

  Vec4r const result = IntegratedCurvatureBinormal(e0Hat, e1Hat);

  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR_EQ(result[i], 0_r);
  }
}

// ===== ComputeRodElementRotationLocal Tests =====

// Test that outJacobian is the derivative of the rotation increment of outRotation w.r.t.
// elementDofs
TEST_F(FemRodTest, ComputeRodElementRotationLocal_JacobianConsistency) {
  // Set up element DoFs (8 values: displacement + twist for 2 nodes)
  NdArray<real, 2 * kNumRodFields> baseElementDofs;
  for (int i = 0; i < 2 * kNumRodFields; i++) {
    baseElementDofs[i] = _testDisplacements[i];
  }

  // Set up frame axis (orthogonal to deformed edge direction)
  Vec4r const deformedEdge = Normalize<3>(ComputeRodElementEdge(
      _testX[0],
      _testX[1],
      Load<Vec4r>(&baseElementDofs[0]),
      Load<Vec4r>(&baseElementDofs[kNumRodFields])));
  Vec4r frameAxis = Vec4r{0_r, 1_r, 0_r};
  // Make sure axis is orthogonal to the deformed edge
  frameAxis = Normalize<3>(frameAxis - Dot<3>(frameAxis, deformedEdge) * deformedEdge);

  // Compute rotation and the Jacobian of its increment
  VMatrix3x3r rotation;
  NdArray<real, 3, 2 * kNumRodFields> jacobian;
  ComputeRodElementRotationLocal(
      _testX[0], _testX[1], frameAxis, MakeConstSpan(baseElementDofs), rotation, &jacobian);
  VMatrix3x3r const rotationT = Transpose3x3(rotation);

  // Compute finite differences of the rotation increment to verify the Jacobian
  NdArray<real, 3, 2 * kNumRodFields> jacobianFD{};
  // Perturbation to apply to DoFs
  NdArray<real, 2 * kNumRodFields> perturbation{};
  for (int dofIndex = 0; dofIndex < 2 * kNumRodFields; dofIndex++) {
    // Perturb each DoF
    perturbation[dofIndex] = kEps;

    // Apply the perturbation to the DoFs and frame axis consistently
    NdArray<real, 2 * kNumRodFields> perturbedElementDofs = baseElementDofs + perturbation;
    Vec4r const perturbedFrameAxis = test::ComputePerturbedFrameAxis(
        _testX[0],
        _testX[1],
        MakeConstSpan(baseElementDofs),
        MakeConstSpan(perturbation),
        frameAxis);

    VMatrix3x3r rotationPerturbed;
    ComputeRodElementRotationLocal(
        _testX[0],
        _testX[1],
        perturbedFrameAxis,
        MakeConstSpan(perturbedElementDofs),
        rotationPerturbed,
        nullptr);

    // Finite difference rotation increment for this DoF: skew(omega) = dR R^T
    Vec4r const omegaFD = InvSkew3(Dot3x3(rotationPerturbed - rotation, rotationT)) / kEps;
    for (int i = 0; i < 3; i++) {
      jacobianFD[i][dofIndex] = omegaFD[i];
    }

    // Restore perturbation to zero
    perturbation[dofIndex] = 0_r;
  }

  // Compare finite differences to the computed Jacobian
  for (int i = 0; i < 3; i++) {
    for (int dofIndex = 0; dofIndex < 2 * kNumRodFields; dofIndex++) {
      real const jacAnalytic = jacobian[i][dofIndex];
      real const jacFD = jacobianFD[i][dofIndex];
      EXPECT_NEAR_TOL(jacFD, jacAnalytic, std::max(kTol, kTol * Abs(jacAnalytic)));
    }
  }
}

// ===== TransportFrameAxis Tests =====

// A resting frame must not drift, even if its axis is tilted. Exactly opposite edges have no
// unique turn, so they keep the axis too.
TEST_F(FemRodTest, TransportFrameAxis_Identity) {
  Vec4r const edge{1_r, 2_r, 3_r};
  Vec4r const frameAxis{0_r, 0_r, 1_r};
  for (Vec4r const& newEdge : {edge, -edge}) {
    EXPECT_EQ(ToReal3(TransportFrameAxis(edge, newEdge, 0_r, frameAxis)), ToReal3(frameAxis));
  }
}

TEST_F(FemRodTest, TransportFrameAxis_NearlyOppositeEdges) {
  // The in-plane axis follows the tangent through almost a half-turn.
  Vec4r const edge{-1_r, 1e-9_r, 0_r};
  Vec4r const result = TransportFrameAxis({1_r, 0_r, 0_r}, edge, 0_r, {0_r, 1_r, 0_r});
  EXPECT_NEAR_EQ(result[0] / edge[1], -1_r);
  EXPECT_NEAR_EQ(result[1], edge[0]);
  EXPECT_NEAR_EQ(result[2], 0_r);
}

// When frameAxis is orthogonal to baseTangent, the result should be orthogonal to newTangent.
TEST_F(FemRodTest, TransportFrameAxis_OrthogonalityPreservation) {
  Vec4r const baseTangent = Vec4r{1_r, 0_r, 0_r};
  Vec4r const newTangent = Normalize<3>(Vec4r{1_r, 1_r, 0_r});
  Vec4r const frameAxis = Vec4r{0_r, 1_r, 0_r}; // orthogonal to baseTangent
  real const twist = 0.3_r;

  Vec4r const result = TransportFrameAxis(baseTangent, newTangent, twist, frameAxis);

  EXPECT_NEAR_EQ(Dot<3>(result, newTangent), 0_r);
}

// A twist of pi should negate the frame axis when it is entirely perpendicular to the tangent.
TEST_F(FemRodTest, TransportFrameAxis_TwistPi) {
  Vec4r const tangent = Vec4r{1_r, 0_r, 0_r};
  Vec4r const frameAxis = Vec4r{0_r, 1_r, 0_r}; // orthogonal to tangent

  Vec4r const result = TransportFrameAxis(tangent, tangent, kPI, frameAxis);

  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR_EQ(result[i], -frameAxis[i]);
  }
}

TEST_F(FemRodTest, TransportFrameAxis_RepeatedTwists) {
  // The increments and their sum are exactly representable.
  constexpr int kSteps = 10000;
  constexpr real kTwist = 0.125_r;
  Vec4r const edge{1_r, 2_r, 3_r};
  Vec4r const initial = Normalize<3>(Vec4r{2_r, -1_r, 0_r});
  Vec4r axis = initial;
  for (int i = 0; i < kSteps; ++i) {
    axis = TransportFrameAxis(edge, edge, kTwist, axis);
  }

  Vec4r const expected =
      Quaternion::FromUnitAxisAngle(Normalize<3>(edge), kSteps * kTwist) * initial;
  EXPECT_NEAR_TOL(Norm<3>(axis - expected), 0_r, MOCHI_USE_DOUBLE_PRECISION ? 1e-12_r : 1e-5_r);
}

// Check a tilted axis and edges of different lengths against two independent rotations.
TEST_F(FemRodTest, TransportFrameAxis_GeneralCase) {
  Vec4r const baseEdge{3_r, 0_r, 0_r};
  Vec4r const newEdge{1_r, 1_r, 1_r};
  Vec4r const frameAxis = Normalize<3>(Vec4r{0.2_r, 0_r, 1_r});
  real const twist = 0.7_r;

  Vec4r const tangent = Normalize<3>(newEdge);
  Vec4r const parallel =
      DotMatVec3x3(ParallelTransportOperator(Normalize<3>(baseEdge), tangent), frameAxis);
  Vec4r const expected = Quaternion::FromUnitAxisAngle(tangent, twist) * parallel;
  Vec4r const result = TransportFrameAxis(baseEdge, newEdge, twist, frameAxis);

  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR_EQ(result[i], expected[i]);
  }
}

// ============================================================================
// Embedded Point Jacobian Tests
// ============================================================================

class FemRodEmbeddingTest : public ::testing::Test {
 protected:
  static constexpr real kFdEps = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-4_r;
  static constexpr real kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-4_r : 1e-2_r;
  static constexpr int kElementDofs = 2 * fem::kNumRodFields;

  // Test configuration: 2-node element along x-axis with non-unit reference length, so that
  // invReferenceLength != 1 and the test exercises the unit-reference-tangent rescaling.
  Real3 _X0 = {0_r, 0_r, 0_r};
  Real3 _X1 = {2.5_r, 0_r, 0_r};
  Real3 _refFrameAxis = {0_r, 1_r, 0_r}; // y-axis
};

TEST_F(FemRodEmbeddingTest, ComputeEmbeddedPointElementJacobian_FiniteDifferenceConsistency) {
  // Compute the embedded point position independently of the Jacobian function under test.
  // Mirrors the production forward map in unit-reference-tangent parametrization:
  //   x_vis = mid + xi[0] · (e · invReferenceLength) + xi[1] · d + xi[2] · b.
  auto const embeddedPosition = [](Vec4r const& X0,
                                   Vec4r const& X1,
                                   Real3 const& xi,
                                   real invReferenceLength,
                                   Vec4r const& frameAxis,
                                   Span<real const> dofs) -> Vec4r {
    auto const u0 = Load<Vec4r>(&dofs[0]);
    auto const u1 = Load<Vec4r>(&dofs[fem::kNumRodFields]);
    Vec4r const e = ComputeRodElementEdge(X0, X1, u0, u1);
    Vec4r const eHat = Normalize<3>(e);
    Vec4r const binormal = Cross3(eHat, frameAxis);
    return 0.5_r * ((X0 + u0) + (X1 + u1)) + (xi[0] * invReferenceLength) * e + xi[1] * frameAxis +
        xi[2] * binormal;
  };

  // Test with various local coordinates and element DoFs
  std::array<Real3, 4> testXi = {{
      {0_r, 0_r, 0_r}, // At midpoint
      {0.25_r, 0_r, 0_r}, // Offset along tangent
      {0_r, 0.1_r, 0_r}, // Offset along frame axis
      {0_r, 0_r, 0.05_r}, // Offset along binormal
  }};

  // Nonzero first-node twist angles deform currentFrameAxis but do not otherwise affect the
  // embedding. The second node's twist does not influence this element's frame axis.
  std::array<NdArray<real, kElementDofs>, 3> testDofs = {{
      {0_r, 0_r, 0_r, 0_r, 0_r, 0_r, 0_r, 0_r}, // Zero deformation
      {0.1_r, 0.05_r, -0.02_r, 0.15_r, -0.05_r, 0.1_r, 0.03_r, 0_r}, // Small deformation
      {0.5_r, -0.3_r, 0.4_r, 0.5_r, -0.4_r, 0.6_r, -0.2_r, 0_r}, // Larger deformation
  }};

  NdArray<real, kElementDofs> const zeroDofs = {0_r, 0_r, 0_r, 0_r, 0_r, 0_r, 0_r, 0_r};

  real const invReferenceLength = 1_r / Norm(_X1 - _X0);

  for (Real3 const& xi : testXi) {
    for (auto& baseDofs : testDofs) {
      // Compute the current frame axis by transporting from reference
      Vec4r const currentFrameAxis = test::ComputePerturbedFrameAxis(
          ToSimd(_X0),
          ToSimd(_X1),
          MakeConstSpan(zeroDofs),
          MakeConstSpan(baseDofs),
          ToSimd(_refFrameAxis));

      // Compute analytic Jacobian. The test fixture uses a non-unit reference length, so the
      // analytic Jacobian and the reference embeddedPosition above must both apply the
      // invReferenceLength rescaling of xi[0] for the comparison to be meaningful.
      NdArray<real, 3, kElementDofs> analyticJac;
      ComputeEmbeddedPointElementJacobian(
          _X0,
          _X1,
          xi,
          invReferenceLength,
          ToReal3(currentFrameAxis),
          MakeConstSpan(baseDofs),
          analyticJac);

      // Compute finite difference derivatives for each DoF
      for (int j = 0; j < kElementDofs; ++j) {
        NdArray<real, kElementDofs> perturbation = {};
        perturbation[j] = kFdEps;

        // Perturbed DoFs and frame axis (plus)
        NdArray<real, kElementDofs> perturbedDofsPlus = baseDofs + perturbation;
        Vec4r const perturbedFrameAxisPlus = test::ComputePerturbedFrameAxis(
            ToSimd(_X0),
            ToSimd(_X1),
            MakeConstSpan(baseDofs),
            MakeConstSpan(perturbation),
            currentFrameAxis);

        Vec4r const positionPlus = embeddedPosition(
            ToSimd(_X0),
            ToSimd(_X1),
            xi,
            invReferenceLength,
            perturbedFrameAxisPlus,
            MakeConstSpan(perturbedDofsPlus));

        // Perturbed DoFs and frame axis (minus)
        perturbation[j] = -kFdEps;
        NdArray<real, kElementDofs> perturbedDofsMinus = baseDofs + perturbation;
        Vec4r const perturbedFrameAxisMinus = test::ComputePerturbedFrameAxis(
            ToSimd(_X0),
            ToSimd(_X1),
            MakeConstSpan(baseDofs),
            MakeConstSpan(perturbation),
            currentFrameAxis);

        Vec4r const positionMinus = embeddedPosition(
            ToSimd(_X0),
            ToSimd(_X1),
            xi,
            invReferenceLength,
            perturbedFrameAxisMinus,
            MakeConstSpan(perturbedDofsMinus));

        Vec4r const fdDeriv = (positionPlus - positionMinus) / (2_r * kFdEps);

        for (int i = 0; i < 3; ++i) {
          EXPECT_NEAR(analyticJac[i][j], fdDeriv[i], kTol)
              << "Mismatch at dPosition[" << i << "][" << j << "] for xi=(" << xi[0] << "," << xi[1]
              << "," << xi[2] << ")";
        }
      }
    }
  }

  // A collapsed element gets zero frame derivatives, so at xi_t = 0 its Jacobian is the midpoint's.
  NdArray<real, 3, kElementDofs> collapsedJac;
  ComputeEmbeddedPointElementJacobian(
      _X0,
      _X0,
      testXi[3],
      invReferenceLength,
      _refFrameAxis,
      MakeConstSpan(zeroDofs),
      collapsedJac);
  NdArray<real, 3, kElementDofs> midpointJac = {};
  for (int i = 0; i < 3; ++i) {
    midpointJac[i][i] = 0.5_r;
    midpointJac[i][fem::kNumRodFields + i] = 0.5_r;
  }
  EXPECT_EQ(midpointJac, collapsedJac);
}

// The four rod kernels (gravity, inertia, axial stress, bend/twist stress) are covered by
// finite-difference consistency checks. For each kernel, the residual is checked as dE/du. For
// kernels that produce dresidual, dresidual is checked as d(residual)/du over the 12 stencil DoFs.
//   - gravity / inertia / axial are frame-independent, so the FD perturbs displacement only.
//   - bend/twist is linearized around parallel-transported material frames, so the FD perturbs the
//     displacement AND re-transports the frame axes via test::ComputePerturbedFrameAxis. A
//     fixed-frame FD would NOT match the bend/twist tangent.
//   - bend/twist dresidual is checked at rest, where the quadratic material-stiffness tangent is
//     exact.
// Boundary stencils (1 or 2 nodes) must produce zero from ops needing a complete element (masking),
// the rest state has zero elastic energy, axial PSD projection is SPD, and each lane carries
// distinct data with shuffled global indices (mixed-lane + connectivity-agnostic gather). The axial
// kernel includes the collapse barrier, comparable to SVK at the compressions used here, unless a
// test sets its stiffness.

static constexpr real kAxialStiffness = 12.0_r;
static constexpr real kAxialCollapseBarrierStiffness = 8.0_r;
static constexpr Real2 kFlexuralStiffness = {1.3_r, 0.7_r};
static constexpr real kTorsionalStiffness = 0.5_r;
static constexpr Real3 kGravity = {1.0_r, -2.0_r, 3.0_r};
static constexpr real kDtfi2 = 1.0_r / (0.01_r * 0.01_r);

static constexpr int kStencilStride = kNumRodStencilNodes * kNumRodFields; // 12

static constexpr real kEps = MOCHI_USE_DOUBLE_PRECISION ? 1e-7_r : 1e-3_r;
static constexpr real kResRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-2_r;
static constexpr real kResAbsTol = MOCHI_USE_DOUBLE_PRECISION ? 2e-7_r : 4e-4_r;
static constexpr real kDResRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-2_r;
static constexpr real kDResAbsTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-2_r;

namespace {
struct RodStencil {
  NdArray<Real3, kNumRodStencilNodes> X; // reference node positions
  NdArray<real, kNumRodStencilDofs> disp; // displacement DoFs (incl. twist at 3, 7, 11)
  NdArray<Real3, 2> a; // current per-edge frame axes (parallel-transported)
  NdArray<Real3, 2> A; // reference per-edge frame axes
  NdArray<real, kNumRodStencilNodes> nodalMass;
  NdArray<real, 2> rotInertia;
  NdArray<real, kNumRodFields> predTarget; // node-0 predicted target (xexp + dt*vexp)
  int nodeCount = kNumRodStencilNodes; // 1, 2, or 3 distinct nodes
};

struct RodResult {
  double energy = 0.0;
  NdArray<real, kNumRodStencilDofs> residual = {};
  NdArray<real, kNumRodStencilDofs * kNumRodStencilDofs> dresidual = {};
};

template <int kBS>
struct BatchLayout {
  DynamicArray<Real3> meshNodes;
  DynamicArray<Real3> frameAxes;
  DynamicArray<Real3> referenceAxes;
  DynamicArray<real> nodalMasses;
  DynamicArray<real> rotInertias;
  DynamicArray<int> l2gFlat;
  NdArray<int, kBS> elementIndices;
  BatchRodVector<kBS> disp;
  NdArray<BatchReal<kBS>, kNumRodFields> predTarget;
  real axialCollapseBarrierStiffness = kAxialCollapseBarrierStiffness;
  Real2 flexuralStiffness = kFlexuralStiffness;
  real torsionalStiffness = kTorsionalStiffness;
  // Stiffness-damping inputs (zero factor => disabled, matching the kernel defaults). The gravity
  // energy also reads stageStartDisp.
  real stiffnessDampingFactor = 0_r;
  BatchRodVector<kBS> stageStartDisp = {};
  DynamicArray<Real3> stageStartFrameAxes;
  // Bend/twist plasticity, elastic if unset.
  std::optional<BatchRodBendingPlasticity<kBS>> bendingPlasticity;
  std::optional<BatchRodTorsionPlasticity<kBS>> torsionPlasticity;

  NdArray<int, kBS> FirstNodeIndices() const {
    NdArray<int, kBS> nodes MOCHI_NO_INIT;
    for (int b = 0; b < kBS; ++b) {
      nodes[b] =
          mochi::fem::details::RodStencilNodeIndex(MakeConstSpan(l2gFlat), elementIndices[b], 0);
    }
    return nodes;
  }
};
} // namespace

static Real3 NodeDisp(RodStencil const& s, int n) {
  return Real3{
      s.disp[n * kNumRodFields], s.disp[n * kNumRodFields + 1], s.disp[n * kNumRodFields + 2]};
}

// Builds reference axes (orthogonal to the reference tangent) and current axes (the reference axis
// parallel-transported to the deformed tangent and rotated by the node twist), matching the frame
// contract used by the bend/twist kernel.
static void ComputeFrames(RodStencil& s) {
  for (int e = 0; e < 2; ++e) {
    Real3 const seed = (e == 0) ? Real3{0_r, 1_r, 0_r} : Real3{0_r, 0_r, 1_r};
    Real3 const TrefHat = Normalize(s.X[e + 1] - s.X[e]);
    Real3 const tDefHat =
        Normalize(ComputeRodElementEdge(s.X[e], s.X[e + 1], NodeDisp(s, e), NodeDisp(s, e + 1)));
    Real3 const refAxis = Normalize(Cross(TrefHat, seed));
    real const twistE = s.disp[e * kNumRodFields + kRodThetaDofOffset];
    Vec4r const curAxis =
        TransportFrameAxis(ToSimd(TrefHat), ToSimd(tDefHat), twistE, ToSimd(refAxis));
    s.A[e] = refAxis;
    s.a[e] = ToReal3(curAxis);
  }
}

static RodStencil MakeRandomStencil(unsigned int seed) {
  RodStencil s;
  NdArray<real, 9> const rp = MakeRandomArray<9>(seed, -0.2_r, 0.2_r);
  s.X[0] = Real3{0.0_r, 0.0_r, 0.0_r} + Real3{rp[0], rp[1], rp[2]};
  s.X[1] = Real3{1.0_r, 0.0_r, 0.0_r} + Real3{rp[3], rp[4], rp[5]};
  s.X[2] = Real3{2.0_r, 0.0_r, 0.0_r} + Real3{rp[6], rp[7], rp[8]};
  s.disp = MakeRandomArray<kNumRodStencilDofs>(seed + 1u, -0.03_r, 0.03_r);
  NdArray<real, 5> const mp = MakeRandomArray<5>(seed + 3u, 0.5_r, 2.0_r);
  s.nodalMass = {mp[0], mp[1], mp[2]};
  s.rotInertia = {mp[3], mp[4]};
  s.predTarget = MakeRandomArray<kNumRodFields>(seed + 4u, -0.1_r, 0.1_r);
  ComputeFrames(s);
  return s;
}

enum class Deformation { Random, Zero, Bent, Twisted, Combined, AxialExtension, AxialCompression };

static RodStencil MakeStencil(unsigned int seed, Deformation kind, int nodeCount) {
  RodStencil s = MakeRandomStencil(seed);
  s.nodeCount = nodeCount;
  switch (kind) {
    case Deformation::Random:
      break;
    case Deformation::Zero:
      s.disp = {};
      s.predTarget = {};
      break;
    case Deformation::Bent:
      s.disp = {};
      s.disp[kNumRodFields + 1] = 0.4_r;
      break;
    case Deformation::Twisted:
      s.disp = {};
      s.disp[kRodThetaDofOffset] = 0.5_r;
      s.disp[kNumRodFields + kRodThetaDofOffset] = -0.3_r;
      break;
    case Deformation::Combined:
      s.disp = {};
      s.disp[0] = 0.1_r;
      s.disp[1] = 0.2_r;
      s.disp[2] = 0.1_r;
      s.disp[kRodThetaDofOffset] = 0.2_r;
      s.disp[kNumRodFields] = 0.15_r;
      s.disp[kNumRodFields + 1] = 0.4_r;
      s.disp[kNumRodFields + 2] = 0.15_r;
      s.disp[kNumRodFields + kRodThetaDofOffset] = 0.4_r;
      s.disp[2 * kNumRodFields] = 0.2_r;
      s.disp[2 * kNumRodFields + 1] = 0.3_r;
      s.disp[2 * kNumRodFields + 2] = 0.2_r;
      break;
    case Deformation::AxialExtension:
      s.disp = {};
      s.disp[0] = -0.05_r;
      s.disp[kNumRodFields] = 0.1_r;
      break;
    case Deformation::AxialCompression: {
      s.disp = {};
      Real3 const referenceEdge = s.X[1] - s.X[0];
      for (int d = 0; d < 3; ++d) {
        s.disp[kNumRodFields + d] = -0.1_r * referenceEdge[d];
      }
      break;
    }
  }
  ComputeFrames(s);
  return s;
}

static constexpr std::array kDeformations = {
    Deformation::Random,
    Deformation::Zero,
    Deformation::Bent,
    Deformation::Twisted,
    Deformation::Combined,
    Deformation::AxialExtension,
    Deformation::AxialCompression};
static constexpr int kNumDeformations = static_cast<int>(kDeformations.size());
static constexpr int kNodeCounts[] = {kNumRodStencilNodes, 2, 1};

template <int kBS>
static void PackDisp(NdArray<RodStencil, kBS> const& stencils, BatchRodVector<kBS>& disp) {
  using V = BatchReal<kBS>;
  alignas(alignof(V)) real staging[V::kSize]{};
  for (int dof = 0; dof < kNumRodStencilDofs; ++dof) {
    for (int b = 0; b < kBS; ++b) {
      staging[b] = stencils[b].disp[dof];
    }
    disp[dof] = Load<V>(staging);
  }
}

template <int kBS>
static void PackPredTarget(
    NdArray<RodStencil, kBS> const& stencils,
    NdArray<BatchReal<kBS>, kNumRodFields>& predTarget) {
  using V = BatchReal<kBS>;
  alignas(alignof(V)) real staging[V::kSize]{};
  for (int d = 0; d < kNumRodFields; ++d) {
    for (int b = 0; b < kBS; ++b) {
      staging[b] = stencils[b].predTarget[d];
    }
    predTarget[d] = Load<V>(staging);
  }
}

template <int kBS>
static void ResizeLayout(BatchLayout<kBS>& layout, int numNodes, int numEdges) {
  layout.meshNodes.resize(numNodes);
  layout.nodalMasses.resize(numNodes);
  layout.frameAxes.resize(numEdges);
  layout.referenceAxes.resize(numEdges);
  layout.rotInertias.resize(numEdges);
  layout.l2gFlat.resize(kBS * kStencilStride);
}

// kBS independent stencils, each at a distinct global node block; nodes beyond nodeCount-1 collapse
// onto the last valid node so boundary stencils are masked by the kernels.
template <int kBS>
static BatchLayout<kBS> BuildIndependent(NdArray<RodStencil, kBS> const& stencils) {
  BatchLayout<kBS> layout;
  ResizeLayout(layout, kNumRodStencilNodes * kBS, kNumRodStencilNodes * kBS);
  for (int b = 0; b < kBS; ++b) {
    RodStencil const& s = stencils[b];
    int const base = b * kNumRodStencilNodes;
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      layout.meshNodes[base + n] = s.X[n];
      layout.nodalMasses[base + n] = s.nodalMass[n];
      layout.frameAxes[base + n] = (n < 2) ? s.a[n] : s.a[1];
      layout.referenceAxes[base + n] = (n < 2) ? s.A[n] : s.A[1];
      layout.rotInertias[base + n] = (n < 2) ? s.rotInertia[n] : 0.0_r;
    }
    layout.elementIndices[b] = b;
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      int const globalNode = base + Min(n, s.nodeCount - 1);
      for (int d = 0; d < kNumRodFields; ++d) {
        layout.l2gFlat[b * kStencilStride + n * kNumRodFields + d] = globalNode * kNumRodFields + d;
      }
    }
  }
  PackDisp<kBS>(stencils, layout.disp);
  PackPredTarget<kBS>(stencils, layout.predTarget);
  return layout;
}

// Full stencils whose global node indices are deliberately non-consecutive within each lane.
template <int kBS>
static BatchLayout<kBS> BuildShuffledIndependent(NdArray<RodStencil, kBS> const& stencils) {
  BatchLayout<kBS> layout;
  constexpr int kNodesPerLane = 5;
  ResizeLayout(layout, kNodesPerLane * kBS, kNodesPerLane * kBS);
  for (int b = 0; b < kBS; ++b) {
    RodStencil const& s = stencils[b];
    int const base = b * kNodesPerLane;
    NdArray<int, kNumRodStencilNodes> const nodes{base + 3, base, base + 4};
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      int const node = nodes[n];
      layout.meshNodes[node] = s.X[n];
      layout.nodalMasses[node] = s.nodalMass[n];
    }
    for (int e = 0; e < 2; ++e) {
      int const edgeNode = nodes[e];
      layout.frameAxes[edgeNode] = s.a[e];
      layout.referenceAxes[edgeNode] = s.A[e];
      layout.rotInertias[edgeNode] = s.rotInertia[e];
    }
    layout.elementIndices[b] = b;
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      for (int d = 0; d < kNumRodFields; ++d) {
        layout.l2gFlat[b * kStencilStride + n * kNumRodFields + d] = nodes[n] * kNumRodFields + d;
      }
    }
  }
  PackDisp<kBS>(stencils, layout.disp);
  PackPredTarget<kBS>(stencils, layout.predTarget);
  return layout;
}

// Private per-lane cyclic layouts exercise periodic-style wrapped gathers without sharing frame
// axes across lanes, keeping finite differences lane-local.
template <int kBS>
static BatchLayout<kBS> BuildCyclicIndependent(NdArray<RodStencil, kBS> const& stencils) {
  BatchLayout<kBS> layout;
  ResizeLayout(layout, kNumRodStencilNodes * kBS, kNumRodStencilNodes * kBS);
  for (int b = 0; b < kBS; ++b) {
    RodStencil const& s = stencils[b];
    int const base = b * kNumRodStencilNodes;
    int const shift = b % kNumRodStencilNodes;
    NdArray<int, kNumRodStencilNodes> nodes;
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      nodes[n] = base + ((shift + n) % kNumRodStencilNodes);
    }
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      int const node = nodes[n];
      layout.meshNodes[node] = s.X[n];
      layout.nodalMasses[node] = s.nodalMass[n];
      layout.rotInertias[node] = 0_r;
    }
    for (int e = 0; e < 2; ++e) {
      int const edgeNode = nodes[e];
      layout.frameAxes[edgeNode] = s.a[e];
      layout.referenceAxes[edgeNode] = s.A[e];
      layout.rotInertias[edgeNode] = s.rotInertia[e];
    }
    layout.elementIndices[b] = b;
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      for (int d = 0; d < kNumRodFields; ++d) {
        layout.l2gFlat[b * kStencilStride + n * kNumRodFields + d] = nodes[n] * kNumRodFields + d;
      }
    }
  }
  PackDisp<kBS>(stencils, layout.disp);
  PackPredTarget<kBS>(stencils, layout.predTarget);
  return layout;
}

// Open rod layout: kBS stencils over kBS nodes, with boundary stencils collapsed and per-edge
// arrays sized as production stores them (numNodes - 1). Each stencil displaces its first node.
template <int kBS>
[[nodiscard]] static BatchLayout<kBS> BuildOpenRod(NdArray<RodStencil, kBS> const& stencils) {
  BatchLayout<kBS> layout;
  ResizeLayout(layout, kBS, kBS - 1);
  NdArray<RodStencil, kBS> connected = stencils;
  for (int i = 0; i < kBS; ++i) {
    layout.meshNodes[i] = Real3{StaticCast<real>(i), 0_r, 0_r};
    layout.nodalMasses[i] = stencils[i].nodalMass[0];
    layout.elementIndices[i] = i;
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      int const node = (i + n < kBS) ? i + n : i;
      for (int d = 0; d < kNumRodFields; ++d) {
        layout.l2gFlat[i * kStencilStride + n * kNumRodFields + d] = node * kNumRodFields + d;
        connected[i].disp[n * kNumRodFields + d] = stencils[node].disp[d];
      }
    }
  }
  for (int e = 0; e < kBS - 1; ++e) {
    layout.frameAxes[e] = Real3{0_r, 1_r, 0_r};
    layout.referenceAxes[e] = Real3{0_r, 1_r, 0_r};
    layout.rotInertias[e] = stencils[e].rotInertia[0];
  }
  PackDisp<kBS>(connected, layout.disp);
  PackPredTarget<kBS>(stencils, layout.predTarget);
  return layout;
}

template <int kBS>
static void ExtractLane(
    int b,
    OutputConfig cfg,
    BatchDouble<kBS> const& energy,
    BatchRodVector<kBS> const& res,
    BatchRodMatrix<kBS> const& dres,
    RodResult& out) {
  if (cfg.energy) {
    out.energy = energy[b];
  }
  if (cfg.residual) {
    for (int i = 0; i < kNumRodStencilDofs; ++i) {
      out.residual[i] = res[i][b];
    }
  }
  if (cfg.dresidual) {
    for (int i = 0; i < kNumRodStencilDofs * kNumRodStencilDofs; ++i) {
      out.dresidual[i] = dres[i][b];
    }
  }
}

template <int kBS, class Kernel>
[[nodiscard]] static NdArray<RodResult, kBS> RunBatched(OutputConfig cfg, Kernel const& kernel) {
  BatchDouble<kBS> energy{0.0};
  BatchRodVector<kBS> res = {};
  BatchRodMatrix<kBS> dres = {};
  // The kernels add to their outputs, so a second call doubles them.
  for (int call = 0; call < 2; ++call) {
    kernel(
        cfg.energy ? &energy : nullptr,
        cfg.residual ? &res : nullptr,
        cfg.dresidual ? &dres : nullptr);
  }
  energy *= BatchDouble<kBS>{0.5};
  res *= BatchReal<kBS>{0.5_r};
  dres *= BatchReal<kBS>{0.5_r};
  NdArray<RodResult, kBS> out{};
  for (int b = 0; b < kBS; ++b) {
    ExtractLane<kBS>(b, cfg, energy, res, dres, out[b]);
  }
  return out;
}

template <int kBS>
static bool HasAnyActiveAxialLane(BatchLayout<kBS> const& layout) {
  Span<int const> const l2g = MakeConstSpan(layout.l2gFlat);
  for (int b = 0; b < kBS; ++b) {
    int const elementIndex = layout.elementIndices[b];
    int const node0 = mochi::fem::details::RodStencilNodeIndex(l2g, elementIndex, 0);
    int const node1 = mochi::fem::details::RodStencilNodeIndex(l2g, elementIndex, 1);
    if (node0 != node1) {
      return true;
    }
  }
  return false;
}

template <int kBS>
[[nodiscard]] static bool IsActiveBendTwistLane(BatchLayout<kBS> const& layout, int lane) {
  Span<int const> const l2g = MakeConstSpan(layout.l2gFlat);
  int const elementIndex = layout.elementIndices[lane];
  int const node0 = mochi::fem::details::RodStencilNodeIndex(l2g, elementIndex, 0);
  int const node1 = mochi::fem::details::RodStencilNodeIndex(l2g, elementIndex, 1);
  int const node2 = mochi::fem::details::RodStencilNodeIndex(l2g, elementIndex, 2);
  return node0 != node1 && node1 != node2 && node0 != node2;
}

template <int kBS>
[[nodiscard]] static bool HasAnyActiveBendTwistLane(BatchLayout<kBS> const& layout) {
  for (int b = 0; b < kBS; ++b) {
    if (IsActiveBendTwistLane(layout, b)) {
      return true;
    }
  }
  return false;
}

template <int kBS>
static NdArray<RodResult, kBS> RunRodGravity(BatchLayout<kBS> const& layout, OutputConfig cfg) {
  return RunBatched<kBS>(
      OutputConfig{.energy = cfg.energy, .residual = cfg.residual, .dresidual = false},
      [&](BatchDouble<kBS>* e, BatchRodVector<kBS>* r, BatchRodMatrix<kBS>* /*d*/) {
        bool const wrote = RodGravity<kBS>(
            MakeConstSpan(layout.nodalMasses),
            layout.disp,
            MakeConstSpan(layout.stageStartDisp),
            layout.FirstNodeIndices(),
            e,
            r,
            kGravity);
        EXPECT_EQ((e != nullptr) || (r != nullptr), wrote);
      });
}

template <int kBS>
static NdArray<RodResult, kBS> RunRodInertia(BatchLayout<kBS> const& layout, OutputConfig cfg) {
  return RunBatched<kBS>(
      cfg, [&](BatchDouble<kBS>* e, BatchRodVector<kBS>* r, BatchRodMatrix<kBS>* d) {
        bool const wrote = RodInertia<kBS>(
            MakeConstSpan(layout.nodalMasses),
            MakeConstSpan(layout.rotInertias),
            layout.disp,
            MakeConstSpan(layout.predTarget),
            layout.FirstNodeIndices(),
            e,
            r,
            d,
            kDtfi2);
        EXPECT_EQ((e != nullptr) || (r != nullptr) || (d != nullptr), wrote);
      });
}

template <int kBS>
static NdArray<RodResult, kBS>
RunRodAxialStress(BatchLayout<kBS> const& layout, OutputConfig cfg, bool projectPsd) {
  return RunBatched<kBS>(
      cfg, [&](BatchDouble<kBS>* e, BatchRodVector<kBS>* r, BatchRodMatrix<kBS>* d) {
        bool const wrote = RodAxialStress<kBS>(
            MakeConstSpan(layout.meshNodes),
            layout.disp,
            layout.elementIndices,
            MakeConstSpan(layout.l2gFlat),
            e,
            r,
            d,
            kAxialStiffness,
            layout.axialCollapseBarrierStiffness,
            projectPsd,
            layout.stiffnessDampingFactor,
            layout.stiffnessDampingFactor > 0_r ? &layout.stageStartDisp : nullptr);
        bool const hasOutput = (e != nullptr) || (r != nullptr) || (d != nullptr);
        EXPECT_EQ(hasOutput && HasAnyActiveAxialLane(layout), wrote);
      });
}

// Reference bending and twist of the stencils of @p layout.
template <int kBS>
[[nodiscard]] static NdArray<Real3, kBS> GetReferenceBendTwist(BatchLayout<kBS> const& layout) {
  NdArray<Real3, kBS> out;
  for (int const element : layout.elementIndices) {
    out[element] = ComputeRodReferenceBendTwist(
        MakeConstSpan(layout.meshNodes),
        MakeConstSpan(layout.referenceAxes),
        element,
        MakeConstSpan(layout.l2gFlat));
  }
  return out;
}

template <int kBS>
[[nodiscard]] static NdArray<RodResult, kBS> RunRodBendTwistStress(
    BatchLayout<kBS> const& layout,
    OutputConfig cfg) {
  auto const referenceBendTwist = GetReferenceBendTwist<kBS>(layout);
  return RunBatched<kBS>(
      cfg, [&](BatchDouble<kBS>* e, BatchRodVector<kBS>* r, BatchRodMatrix<kBS>* d) {
        bool const wrote = RodBendTwistStress<kBS>(
            MakeConstSpan(layout.meshNodes),
            MakeConstSpan(layout.frameAxes),
            MakeConstSpan(referenceBendTwist),
            layout.disp,
            layout.elementIndices,
            MakeConstSpan(layout.l2gFlat),
            e,
            r,
            d,
            layout.flexuralStiffness,
            layout.torsionalStiffness,
            layout.stiffnessDampingFactor,
            layout.stiffnessDampingFactor > 0_r ? &layout.stageStartDisp : nullptr,
            layout.stiffnessDampingFactor > 0_r ? MakeConstSpan(layout.stageStartFrameAxes)
                                                : Span<Real3 const>{},
            layout.bendingPlasticity ? &*layout.bendingPlasticity : nullptr,
            layout.torsionPlasticity ? &*layout.torsionPlasticity : nullptr);
        bool const hasOutput = (e != nullptr) || (r != nullptr) || (d != nullptr);
        EXPECT_EQ(hasOutput && HasAnyActiveBendTwistLane(layout), wrote);
      });
}

template <size_t N>
static void ExpectNearL2(
    NdArray<real, N> const& ref,
    NdArray<real, N> const& actual,
    real relTol,
    real absTol) {
  EXPECT_LE(Norm(ref - actual), Max(absTol, relTol * Norm(ref)));
}

static void ExpectNearResult(RodResult const& ref, RodResult const& actual, OutputConfig cfg) {
  if (cfg.energy) {
    ExpectNearEnergy(ref.energy, actual.energy);
  }
  if (cfg.residual) {
    ExpectNearL2(ref.residual, actual.residual, kResRelTol, kResAbsTol);
  }
  if (cfg.dresidual) {
    ExpectNearL2(ref.dresidual, actual.dresidual, kDResRelTol, kDResAbsTol);
  }
}

static void ExpectZeroEnergyResDRes(RodResult const& actual) {
  EXPECT_EQ(0.0, actual.energy);
  EXPECT_EQ(0_r, Norm(actual.residual));
  EXPECT_EQ(0_r, Norm(actual.dresidual));
}

template <int kBS, class Run>
static void VerifyOutputModes(BatchLayout<kBS> const& layout, Run const& run) {
  auto const all = run(layout, OutputConfig{.energy = true, .residual = true, .dresidual = true});
  for (OutputConfig const cfg : kAllOutputConfigs) {
    auto const actual = run(layout, cfg);
    for (int b = 0; b < kBS; ++b) {
      ExpectNearResult(all[b], actual[b], cfg);
    }
  }
}

// FD for frame-independent ops (gravity / inertia / axial): perturb displacement only.
template <int kBS, bool kHasDRes, class Run>
static void VerifyPlainFd(BatchLayout<kBS> const& base, Run const& run, real fdStep = kEps) {
  using V = BatchReal<kBS>;
  constexpr int kN = kNumRodStencilDofs;
  auto const baseR =
      run(base, OutputConfig{.energy = false, .residual = true, .dresidual = kHasDRes});
  NdArray<NdArray<real, kN>, kBS> resFd{};
  NdArray<NdArray<real, kN * kN>, kBS> dresFd{};
  for (int j = 0; j < kN; ++j) {
    BatchLayout<kBS> lp = base;
    BatchLayout<kBS> lm = base;
    lp.disp[j] = lp.disp[j] + V{fdStep};
    lm.disp[j] = lm.disp[j] - V{fdStep};
    auto const ep = run(lp, OutputConfig{.energy = true, .residual = false, .dresidual = false});
    auto const em = run(lm, OutputConfig{.energy = true, .residual = false, .dresidual = false});
    NdArray<RodResult, kBS> rp{}, rm{};
    if constexpr (kHasDRes) {
      rp = run(lp, OutputConfig{.energy = false, .residual = true, .dresidual = false});
      rm = run(lm, OutputConfig{.energy = false, .residual = true, .dresidual = false});
    }
    for (int b = 0; b < kBS; ++b) {
      resFd[b][j] =
          static_cast<real>((ep[b].energy - em[b].energy) / (2.0 * static_cast<double>(fdStep)));
      if constexpr (kHasDRes) {
        for (int i = 0; i < kN; ++i) {
          dresFd[b][i * kN + j] = (rp[b].residual[i] - rm[b].residual[i]) / (2_r * fdStep);
        }
      }
    }
  }
  for (int b = 0; b < kBS; ++b) {
    ExpectNearL2(resFd[b], baseR[b].residual, kResRelTol, kResAbsTol);
    if constexpr (kHasDRes) {
      ExpectNearL2(dresFd[b], baseR[b].dresidual, kDResRelTol, kDResAbsTol);
    }
  }
}

// Re-transports a stencil's per-edge frame axes for a single-DoF displacement perturbation, writing
// the perturbed axes into the lane's layout slots.
template <int kBS>
static void PerturbFrames(
    NdArray<RodStencil, kBS> const& stencils,
    BatchLayout<kBS>& layout,
    int dof,
    real signedEps) {
  for (int b = 0; b < kBS; ++b) {
    RodStencil const& s = stencils[b];
    int const row = layout.elementIndices[b] * kStencilStride;
    for (int e = 0; e < 2; ++e) {
      NdArray<real, 2 * kNumRodFields> baseDofs{};
      for (int k = 0; k < 2 * kNumRodFields; ++k) {
        baseDofs[k] = s.disp[e * kNumRodFields + k];
      }
      NdArray<real, 2 * kNumRodFields> pert{};
      int const local = dof - e * kNumRodFields;
      if (local >= 0 && local < 2 * kNumRodFields) {
        pert[local] = signedEps;
      }
      Vec4r const aPert = test::ComputePerturbedFrameAxis(
          ToSimd(s.X[e]),
          ToSimd(s.X[e + 1]),
          MakeConstSpan(baseDofs),
          MakeConstSpan(pert),
          ToSimd(s.a[e]));
      int const globalNode = layout.l2gFlat[row + e * kNumRodFields] / kNumRodFields;
      layout.frameAxes[Min(globalNode, isize(layout.frameAxes) - 1)] = ToReal3(aPert);
    }
  }
}

// Verifies the residual against finite differences of the energy and, if @p checkRestTangent, the
// tangent against finite differences of the residual at the rest state, where the elastic
// bend/twist tangent is exact.
template <int kBS>
static void VerifyBendTwistFd(
    NdArray<RodStencil, kBS> const& stencils,
    BatchLayout<kBS> const& base,
    bool checkRestTangent = true) {
  using V = BatchReal<kBS>;
  constexpr int kN = kNumRodStencilDofs;

  // Residual == d(energy)/d(disp) at the general (base) deformation.
  auto const baseR = RunRodBendTwistStress(
      base, OutputConfig{.energy = false, .residual = true, .dresidual = false});
  NdArray<NdArray<real, kN>, kBS> resFd{};
  for (int j = 0; j < kN; ++j) {
    BatchLayout<kBS> lp = base;
    BatchLayout<kBS> lm = base;
    lp.disp[j] = lp.disp[j] + V{kEps};
    lm.disp[j] = lm.disp[j] - V{kEps};
    PerturbFrames<kBS>(stencils, lp, j, kEps);
    PerturbFrames<kBS>(stencils, lm, j, -kEps);
    auto const ep = RunRodBendTwistStress(
        lp, OutputConfig{.energy = true, .residual = false, .dresidual = false});
    auto const em = RunRodBendTwistStress(
        lm, OutputConfig{.energy = true, .residual = false, .dresidual = false});
    for (int b = 0; b < kBS; ++b) {
      resFd[b][j] =
          static_cast<real>((ep[b].energy - em[b].energy) / (2.0 * static_cast<double>(kEps)));
    }
  }
  for (int b = 0; b < kBS; ++b) {
    ExpectNearL2(resFd[b], baseR[b].residual, kResRelTol, kResAbsTol);
  }
  if (!checkRestTangent) {
    return;
  }

  // Dresidual == d(residual)/d(disp) at the rest state, where the bend/twist tangent is exact.
  NdArray<RodStencil, kBS> rest = stencils;
  for (int b = 0; b < kBS; ++b) {
    rest[b].disp = {};
    ComputeFrames(rest[b]);
  }
  BatchLayout<kBS> restLayout = base;
  // Preserve the layout topology under test. At rest, current material axes match reference axes.
  PackDisp<kBS>(rest, restLayout.disp);
  restLayout.frameAxes = restLayout.referenceAxes;
  // Reset the stage-start to rest so the damped tangent (scaled by 1+factor) is exact at rest.
  // No-op when damping is disabled, since these fields are unused in that case.
  restLayout.stageStartDisp = restLayout.disp;
  restLayout.stageStartFrameAxes = restLayout.referenceAxes;
  auto const restR = RunRodBendTwistStress(
      restLayout, OutputConfig{.energy = false, .residual = true, .dresidual = true});
  NdArray<NdArray<real, kN * kN>, kBS> dresFd{};
  for (int j = 0; j < kN; ++j) {
    BatchLayout<kBS> lp = restLayout;
    BatchLayout<kBS> lm = restLayout;
    lp.disp[j] = lp.disp[j] + V{kEps};
    lm.disp[j] = lm.disp[j] - V{kEps};
    PerturbFrames<kBS>(rest, lp, j, kEps);
    PerturbFrames<kBS>(rest, lm, j, -kEps);
    auto const rp = RunRodBendTwistStress(
        lp, OutputConfig{.energy = false, .residual = true, .dresidual = false});
    auto const rm = RunRodBendTwistStress(
        lm, OutputConfig{.energy = false, .residual = true, .dresidual = false});
    for (int b = 0; b < kBS; ++b) {
      for (int i = 0; i < kN; ++i) {
        dresFd[b][i * kN + j] = (rp[b].residual[i] - rm[b].residual[i]) / (2_r * kEps);
      }
    }
  }
  for (int b = 0; b < kBS; ++b) {
    ExpectNearL2(dresFd[b], restR[b].dresidual, kDResRelTol, kDResAbsTol);
  }
}

template <int kBS>
static void VerifyAllOpsFd(
    NdArray<RodStencil, kBS> const& stencils,
    BatchLayout<kBS> const& layout) {
  VerifyPlainFd<kBS, /*kHasDRes*/ false>(
      layout, [](BatchLayout<kBS> const& l, OutputConfig c) { return RunRodGravity(l, c); });
  VerifyPlainFd<kBS, true>(
      layout, [](BatchLayout<kBS> const& l, OutputConfig c) { return RunRodInertia(l, c); });
  auto const axial = [](BatchLayout<kBS> const& l, OutputConfig c) {
    return RunRodAxialStress(l, c, /*projectPsd*/ false);
  };
  VerifyPlainFd<kBS, /*kHasDRes*/ false>(layout, axial);
  // The collapse barrier's Gauss–Newton tangent is not the exact Hessian, so the tangent is checked
  // without it.
  BatchLayout<kBS> withoutBarrier = layout;
  withoutBarrier.axialCollapseBarrierStiffness = 0_r;
  VerifyPlainFd<kBS, true>(withoutBarrier, axial);
  VerifyBendTwistFd<kBS>(stencils, layout);
}

// Stiffness-proportional damping is unified into the elastic response: each material stiffness is
// scaled to (1+factor)·k and the modified strain ε̃ = ε − (factor/(1+factor))·ε_stageStart is fed
// through the same formulas as the undamped path. When factor == 0 the kernels run the existing
// undamped path. The stage-start state is held fixed during a stage, so the FD scaffolding (which
// perturbs `disp` only) carries damping through transparently.
static constexpr real kStiffnessDampingFactor = 0.5_r;

// Build a stage-start stencil that shares the reference geometry of @p current but carries a
// distinct fixed deformation, so the damping delta-strains are nonzero.
static RodStencil
MakeStageStartFor(RodStencil const& current, unsigned int seed, Deformation kind) {
  RodStencil ss = MakeStencil(seed, kind, current.nodeCount);
  ss.X = current.X;
  ComputeFrames(ss);
  return ss;
}

// Attach a stage-start state to a layout for stiffness damping. The stage-start stencils share the
// reference geometry/topology of the base layout.
template <int kBS>
static void AttachStageStart(
    BatchLayout<kBS>& layout,
    NdArray<RodStencil, kBS> const& stageStartStencils,
    real factor) {
  layout.stiffnessDampingFactor = factor;
  PackDisp<kBS>(stageStartStencils, layout.stageStartDisp);
  layout.stageStartFrameAxes = layout.frameAxes;
  for (int b = 0; b < kBS; ++b) {
    for (int e = 0; e < 2; ++e) {
      int const edge = fem::details::RodStencilNodeIndex(
          MakeConstSpan(layout.l2gFlat), layout.elementIndices[b], e);
      layout.stageStartFrameAxes[edge] = stageStartStencils[b].a[e];
    }
  }
}

// Independent full stencils, distinct random deformation per lane (mixed-lane), all batch sizes.
// Displacements are modest so the second-difference (dResidual) finite differences stay
// well-conditioned; larger deformations are covered by the residual FD and the rest/masking checks.
TEST(Rod, AllOpsFd) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (int trial = 0; trial < kNumDeformations; ++trial) {
      NdArray<RodStencil, kBS> stencils;
      for (int b = 0; b < kBS; ++b) {
        Deformation const kind = kDeformations[(b + trial) % kNumDeformations];
        stencils[b] = MakeStencil(static_cast<unsigned int>(1000 * trial + 31 * b + 1), kind, 3);
      }
      for (real const dampingFactor : {0_r, kStiffnessDampingFactor}) {
        auto layout = BuildShuffledIndependent<kBS>(stencils);
        if (dampingFactor > 0_r) {
          NdArray<RodStencil, kBS> stageStart;
          for (int b = 0; b < kBS; ++b) {
            Deformation const ssKind = kDeformations[(b + trial + 2) % kNumDeformations];
            stageStart[b] = MakeStageStartFor(
                stencils[b], static_cast<unsigned int>(9100 + 1000 * trial + 31 * b), ssKind);
          }
          AttachStageStart<kBS>(layout, stageStart, dampingFactor);
        }
        VerifyAllOpsFd<kBS>(stencils, layout);
      }
    }
  });
}

// Scale the shape of a stencil. A power of 2 keeps it exact, so the axes still fit.
static void ScaleStencil(real scale, RodStencil& s) {
  for (int n = 0; n < kNumRodStencilNodes; ++n) {
    s.X[n] *= scale;
    for (int d = 0; d < 3; ++d) {
      s.disp[n * kNumRodFields + d] *= scale;
    }
  }
}

// Documented curvatures and twist {κ₁, κ₂, τ}, with the directors averaged at the averaged tangent.
[[nodiscard]] static Real3 BendTwistStrainsClosedForm(
    RodStencil const& s,
    NdArray<real, kNumRodStencilDofs> const& disp,
    NdArray<Real3, 2> const& axes) {
  auto const binormal = [](Real3 const& t0, Real3 const& t1) {
    return (2_r / (1_r + Dot(t0, t1))) * Cross(t0, t1);
  };
  NdArray<Real3, 2> edges{}, tangents{};
  real length = 0_r, refLength = 0_r;
  for (int e = 0; e < 2; ++e) {
    Real3 const refEdge = s.X[e + 1] - s.X[e];
    for (int d = 0; d < 3; ++d) {
      edges[e][d] = refEdge[d] + (disp[(e + 1) * kNumRodFields + d] - disp[e * kNumRodFields + d]);
    }
    tangents[e] = Normalize(edges[e]);
    length += 0.5_r * Norm(edges[e]);
    refLength += 0.5_r * Norm(refEdge);
  }
  Real3 const t = Normalize(tangents[0] + tangents[1]);
  Real3 const a0 = TransportFrameAxis(tangents[0], t, 0_r, axes[0]);
  Real3 const a1 = TransportFrameAxis(tangents[1], t, 0_r, axes[1]);
  Real3 const a = Normalize(a0 + a1);
  Real3 const k = (length / Sqr(refLength)) * binormal(tangents[0], tangents[1]);
  return {Dot(k, a), Dot(k, Cross(t, a)), Dot(binormal(a0, a1), t) / refLength};
}

// Finite differences check the residual against the energy, and the tangent only at rest. With a
// single stiffness, the energy checks one strain, and the tangent K follows from the energy E and
// the residual r: 2 E K = r rᵀ.
TEST(Rod, BendTwistMatchesClosedForm) {
  constexpr int kN = kNumRodStencilDofs;
  constexpr real kTangentRelTol = 1000_r * std::numeric_limits<real>::epsilon();
  Real3 const stiffnesses{kFlexuralStiffness[0], kFlexuralStiffness[1], kTorsionalStiffness};
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (int trial = 0; trial < kNumDeformations; ++trial) {
      // Every other trial has edges of about 0.1 mm, with a stiffness that keeps the energies.
      real const scale = trial % 2 == 0 ? 1_r : 0x1p-13_r;
      NdArray<RodStencil, kBS> stencils;
      NdArray<RodStencil, kBS> stageStart;
      for (int b = 0; b < kBS; ++b) {
        auto const seed = static_cast<unsigned int>(1000 * trial + 31 * b + 7);
        stencils[b] = MakeStencil(seed, kDeformations[(b + trial) % kNumDeformations], 3);
        stageStart[b] = MakeStageStartFor(
            stencils[b], seed + 500u, kDeformations[(b + trial + 2) % kNumDeformations]);
        ScaleStencil(scale, stencils[b]);
        ScaleStencil(scale, stageStart[b]);
      }
      for (real const factor : {0_r, 2_r}) {
        auto layout = BuildShuffledIndependent<kBS>(stencils);
        if (factor > 0_r) {
          AttachStageStart<kBS>(layout, stageStart, factor);
        }
        for (int i = 0; i < 3; ++i) {
          Real3 stiffness{};
          stiffness[i] = scale * stiffnesses[i];
          layout.flexuralStiffness = {stiffness[0], stiffness[1]};
          layout.torsionalStiffness = stiffness[2];
          auto const actual = RunRodBendTwistStress(
              layout, OutputConfig{.energy = true, .residual = true, .dresidual = true});
          for (int b = 0; b < kBS; ++b) {
            RodStencil const& s = stencils[b];
            Real3 const reference = BendTwistStrainsClosedForm(s, {}, s.A);
            Real3 const strains = BendTwistStrainsClosedForm(s, s.disp, s.a) - reference;
            Real3 const stageStartStrains =
                BendTwistStrainsClosedForm(s, stageStart[b].disp, stageStart[b].a) - reference;
            Real3 const effStrains = strains - (factor / (1_r + factor)) * stageStartStrains;
            real const refLength = 0.5_r * (Norm(s.X[1] - s.X[0]) + Norm(s.X[2] - s.X[1]));
            ExpectNearEnergy(
                0.5_r * refLength * (1_r + factor) * stiffness[i] * Sqr(effStrains[i]),
                actual[b].energy);

            RodResult const& r = actual[b];
            NdArray<real, kN * kN> residualOuter MOCHI_NO_INIT;
            for (int k = 0; k < kN * kN; ++k) {
              residualOuter[k] = r.residual[k / kN] * r.residual[k % kN];
            }
            ExpectNearL2(
                residualOuter,
                (2_r * static_cast<real>(r.energy)) * r.dresidual,
                kTangentRelTol,
                0_r);
          }
        }
      }
    }
  });
}

// Moving the middle node out of the plane of two edges twists both, in opposite directions. With
// edges of similar length, the twists nearly cancel, and so does the stiffness of that motion. The
// tangent has to stay positive semidefinite, which implies K_ij² ≤ K_ii K_jj.
TEST(Rod, BendTwistTangentWithSimilarEdges) {
  constexpr int kN = kNumRodStencilDofs;
  constexpr int kMiddleZ = kNumRodFields + 2;
  constexpr real kEpsilon = std::numeric_limits<real>::epsilon();
  constexpr real kLength0 = 0.3_r;
  constexpr real kLength1 = (1_r + 2000_r * kEpsilon) * kLength0;
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    RodStencil stencil{};
    stencil.X = {Real3{-kLength0, 0_r, 0_r}, Real3{}, Real3{0_r, kLength1, 0_r}};
    stencil.A = {Real3{0_r, 0_r, 1_r}, Real3{0_r, 0_r, 1_r}};
    stencil.a = stencil.A;
    NdArray<RodStencil, kBS> stencils;
    std::ranges::fill(stencils, stencil);
    auto layout = BuildIndependent<kBS>(stencils);
    layout.flexuralStiffness = {kFlexuralStiffness[0], 0_r};

    real const expected = layout.torsionalStiffness / (0.5_r * (kLength0 + kLength1)) *
        Sqr(1_r / kLength0 - 1_r / kLength1);
    for (RodResult const& result : RunRodBendTwistStress(
             layout, OutputConfig{.energy = false, .residual = false, .dresidual = true})) {
      auto const& K = result.dresidual;
      EXPECT_NEAR(1_r, K[kMiddleZ * kN + kMiddleZ] / expected, 1e-2_r);
      for (int i = 0; i < kN; ++i) {
        for (int j = 0; j < kN; ++j) {
          EXPECT_LE(
              Abs(K[i * kN + j]),
              (1_r + 16_r * kEpsilon) * Sqrt(K[i * kN + i]) * Sqrt(K[j * kN + j]));
        }
      }
    }
  });
}

// A stencil that is straight and untwisted at rest, with edges of 1 cm. Its bend and its twist are
// the given angles short of half a turn.
[[nodiscard]] static RodStencil MakeFoldedStencil(real bendGap, real twistGap) {
  Real3 const axis{0_r, 0.6_r, 0.8_r};
  Real3 const edge0{0.01_r, 0_r, 0_r};
  Real3 const edge1 = 0.01_r * Real3{-Cos(bendGap), Sin(bendGap), 0_r};
  RodStencil s{};
  s.X = {-edge0, Real3{}, edge0};
  for (int d = 0; d < 3; ++d) {
    s.disp[2 * kNumRodFields + d] = edge1[d] - edge0[d];
  }
  s.A = {axis, axis};
  // Along the edge that the kernel computes, which differs from edge1 by rounding.
  s.a = {axis, -TransportFrameAxis(edge0, s.X[2] + NodeDisp(s, 2), -twistGap, axis)};
  return s;
}

// The curvature and the twist are 2 tan(φ/2), so they diverge at half a turn. Their energies have
// to stay accurate close to it, and all outputs finite.
TEST(Rod, BendTwistNearHalfATurn) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (real const gap : {1e-2_r, 1e-4_r, 1e-6_r}) {
      for (Real2 const gaps : {Real2{gap, 1_r}, Real2{1_r, gap}}) {
        NdArray<RodStencil, kBS> stencils;
        std::ranges::fill(stencils, MakeFoldedStencil(gaps[0], gaps[1]));
        auto layout = BuildIndependent<kBS>(stencils);
        layout.flexuralStiffness = {kFlexuralStiffness[0], kFlexuralStiffness[0]};
        real const expected = (2_r / 0.01_r) *
            (kFlexuralStiffness[0] / Sqr(Tan(0.5_r * gaps[0])) +
             kTorsionalStiffness / Sqr(Tan(0.5_r * gaps[1])));
        for (RodResult const& result : RunRodBendTwistStress(
                 layout, OutputConfig{.energy = true, .residual = true, .dresidual = true})) {
          EXPECT_NEAR(
              1_r,
              static_cast<real>(result.energy) / expected,
              6_r * std::numeric_limits<real>::epsilon() / gap);
          EXPECT_TRUE(IsFinite(result.residual));
          EXPECT_TRUE(IsFinite(result.dresidual));
        }
      }
    }
  });
}

// A collapsed edge has no direction. It gets no force, instead of an infinite one. The rod is bent
// and twisted at rest, so that it has moments then.
TEST(Rod, BendTwistWithCollapsedEdge) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (int const node : {0, 2}) {
      RodStencil stencil = MakeFoldedStencil(2_r, 2_r);
      stencil.X[2] += NodeDisp(stencil, 2);
      stencil.A = stencil.a;
      stencil.disp = {};
      for (int d = 0; d < 3; ++d) {
        stencil.disp[node * kNumRodFields + d] = -stencil.X[node][d];
      }
      NdArray<RodStencil, kBS> stencils;
      std::ranges::fill(stencils, stencil);
      for (RodResult const& result : RunRodBendTwistStress(
               BuildIndependent<kBS>(stencils),
               OutputConfig{.energy = true, .residual = true, .dresidual = true})) {
        EXPECT_TRUE(std::isfinite(result.energy));
        for (int d = 0; d < 3; ++d) {
          EXPECT_EQ(0_r, result.residual[node * kNumRodFields + d]);
        }
        EXPECT_TRUE(IsFinite(Norm(result.residual)));
        EXPECT_TRUE(IsFinite(Norm(result.dresidual)));
      }
    }
  });
}

// Moving a rod far away doesn't change it, whether by its reference positions or by its
// displacements. All coordinates are on grids that keep the differences between nodes exact. The
// displacements are either on a finer grid than the moved positions can represent, or on a coarser
// one, but so large that adding them to a position or to an edge rounds them.
TEST(Rod, InvariantUnderTranslation) {
  constexpr real kEpsilon = std::numeric_limits<real>::epsilon();
  constexpr real kSpacing = 1_r / 4096_r;
  auto const snap = [](real dispSpacing, RodStencil& s) {
    for (int n = 0; n < kNumRodStencilNodes; ++n) {
      for (int d = 0; d < 3; ++d) {
        real& disp = s.disp[n * kNumRodFields + d];
        s.X[n][d] = kSpacing * Round(s.X[n][d] / kSpacing);
        disp = dispSpacing * Round(disp / dispSpacing);
      }
    }
    ComputeFrames(s);
  };
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (real const dispSpacing : {4_r * kEpsilon, 4_r * kSpacing}) {
      NdArray<RodStencil, kBS> stencils;
      NdArray<RodStencil, kBS> stageStart;
      for (int b = 0; b < kBS; ++b) {
        auto const seed = static_cast<unsigned int>(701 + 31 * b);
        stencils[b] = MakeStencil(seed, Deformation::Random, 3);
        snap(dispSpacing, stencils[b]);
        stageStart[b] = MakeStageStartFor(stencils[b], seed + 500u, Deformation::Combined);
        snap(dispSpacing, stageStart[b]);
      }
      auto layout = BuildShuffledIndependent<kBS>(stencils);
      AttachStageStart<kBS>(layout, stageStart, kStiffnessDampingFactor);
      auto translated = layout;
      for (Real3& x : translated.meshNodes) {
        x += Real3{16_r, -16_r, 16_r};
      }
      BatchReal<kBS> const translation{dispSpacing / kEpsilon};
      for (int n = 0; n < kNumRodStencilNodes; ++n) {
        for (int d = 0; d < 3; ++d) {
          translated.disp[n * kNumRodFields + d] += translation;
          translated.stageStartDisp[n * kNumRodFields + d] += translation;
        }
      }
      auto const expectEqual = [](NdArray<RodResult, kBS> const& expected,
                                  NdArray<RodResult, kBS> const& actual) {
        for (int b = 0; b < kBS; ++b) {
          EXPECT_EQ(expected[b].energy, actual[b].energy);
          EXPECT_EQ(expected[b].residual, actual[b].residual);
          EXPECT_EQ(expected[b].dresidual, actual[b].dresidual);
        }
      };
      OutputConfig const all{.energy = true, .residual = true, .dresidual = true};
      expectEqual(RunRodAxialStress(layout, all, false), RunRodAxialStress(translated, all, false));
      expectEqual(RunRodBendTwistStress(layout, all), RunRodBendTwistStress(translated, all));

      // The first element of the first lane, in the functions for constraints and skins.
      auto const elementJacobians = [](BatchLayout<kBS> const& l) {
        NdArray<int, 2> nodes;
        for (int n = 0; n < 2; ++n) {
          nodes[n] =
              fem::details::RodStencilNodeIndex(MakeConstSpan(l.l2gFlat), l.elementIndices[0], n);
        }
        Real3 const& X0 = l.meshNodes[nodes[0]];
        Real3 const& X1 = l.meshNodes[nodes[1]];
        Real3 const& axis = l.frameAxes[nodes[0]];
        NdArray<real, 2 * kNumRodFields> dofs;
        for (int i = 0; i < 2 * kNumRodFields; ++i) {
          dofs[i] = l.disp[i][0];
        }
        VMatrix3x3r rotation;
        NdArray<real, 3, 2 * kNumRodFields> rotationJacobian;
        ComputeRodElementRotationLocal(
            ToSimd(X0), ToSimd(X1), ToSimd(axis), MakeConstSpan(dofs), rotation, &rotationJacobian);
        NdArray<real, 3, 2 * kNumRodFields> pointJacobian;
        ComputeEmbeddedPointElementJacobian(
            X0, X1, Real3{0.1_r, 0.2_r, 0.3_r}, 1_r, axis, MakeConstSpan(dofs), pointJacobian);
        return std::pair{rotationJacobian, pointJacobian};
      };
      EXPECT_EQ(elementJacobians(layout), elementJacobians(translated));
    }
  });
}

TEST(Rod, PeriodicWrappedGatherFd) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    for (int b = 0; b < kBS; ++b) {
      Deformation const kind = kDeformations[b % kNumDeformations];
      stencils[b] = MakeStencil(static_cast<unsigned int>(601 + 17 * b), kind, 3);
    }
    VerifyAllOpsFd<kBS>(stencils, BuildCyclicIndependent<kBS>(stencils));
  });
}

// Boundary stencils: ops needing a complete element produce zero on incomplete lanes (masking).
TEST(Rod, BoundaryMasking) {
  // Collapsed lanes clamp L to the smallest normal real, so invL ~ 1/min. This displacement makes
  // invL * dx overflow to inf, verifying the isActive masks scrub it before it reaches the outputs.
  real constexpr kOverflowDisp = 10_r;
  static_assert(
      kOverflowDisp > std::numeric_limits<real>::min() * std::numeric_limits<real>::max(),
      "Displacement must be large enough that invL * dx overflows in collapsed lanes.");
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    for (int b = 0; b < kBS; ++b) {
      int const nodeCount = (kBS == 1) ? 1 : kNodeCounts[b % 3];
      stencils[b] = MakeStencil(static_cast<unsigned int>(77 + b), Deformation::Random, nodeCount);
      if (nodeCount < 2) {
        stencils[b].disp[kNumRodFields] = kOverflowDisp;
      }
    }
    auto layout = BuildIndependent<kBS>(stencils);
    OutputConfig const all{.energy = true, .residual = true, .dresidual = true};
    auto const axial = RunRodAxialStress(layout, all, false);
    auto const axialPsd = RunRodAxialStress(layout, all, true);
    auto const bend = RunRodBendTwistStress(layout, all);

    // Damping normalizes the stage-start edge by the same overflowing invL, so mirror the
    // displacement to overflow that path too. Only the axial overflow path is exercised here. The
    // bend/twist damping path additionally needs stageStartFrameAxes, which this layout leaves
    // empty, so any bend/twist run must stay above this point.
    NdArray<RodStencil, kBS> stageStart = stencils;
    for (int b = 0; b < kBS; ++b) {
      stageStart[b].disp[kNumRodFields] = -stencils[b].disp[kNumRodFields];
    }
    layout.stiffnessDampingFactor = kStiffnessDampingFactor;
    PackDisp<kBS>(stageStart, layout.stageStartDisp);
    auto const axialDamped = RunRodAxialStress(layout, all, false);
    auto const axialDampedPsd = RunRodAxialStress(layout, all, true);

    for (int b = 0; b < kBS; ++b) {
      if (stencils[b].nodeCount < 2) {
        ExpectZeroEnergyResDRes(axial[b]);
        ExpectZeroEnergyResDRes(axialPsd[b]);
        ExpectZeroEnergyResDRes(axialDamped[b]);
        ExpectZeroEnergyResDRes(axialDampedPsd[b]);
      }
      if (stencils[b].nodeCount < kNumRodStencilNodes) {
        ExpectZeroEnergyResDRes(bend[b]);
      }
    }
  });
}

TEST(Rod, OpenRodBoundarySentinels) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    for (int b = 0; b < kBS; ++b) {
      stencils[b] = MakeStencil(static_cast<unsigned int>(211 + b), Deformation::Random, 3);
    }
    auto const layout = BuildOpenRod<kBS>(stencils);
    OutputConfig const all{.energy = true, .residual = true, .dresidual = true};
    auto const inertia = RunRodInertia(layout, all);
    auto const axial = RunRodAxialStress(layout, all, false);
    auto const bend = RunRodBendTwistStress(layout, all);

    int constexpr kTheta0 = kRodThetaDofOffset;
    int constexpr kDResTheta0 = kTheta0 * kNumRodStencilDofs + kTheta0;
    EXPECT_EQ(0_r, inertia[kBS - 1].residual[kTheta0]);
    EXPECT_EQ(0_r, inertia[kBS - 1].dresidual[kDResTheta0]);
    ExpectZeroEnergyResDRes(axial[kBS - 1]);
    if constexpr (kBS >= 2) {
      ExpectZeroEnergyResDRes(bend[kBS - 2]);
    }
    ExpectZeroEnergyResDRes(bend[kBS - 1]);

    VerifyPlainFd<kBS, /*kHasDRes*/ false>(
        layout, [](BatchLayout<kBS> const& l, OutputConfig c) { return RunRodGravity(l, c); });
    VerifyPlainFd<kBS, true>(
        layout, [](BatchLayout<kBS> const& l, OutputConfig c) { return RunRodInertia(l, c); });
  });
}

// Finite differences alone would agree even if a lane used the wrong node's mass.
TEST(Rod, ShuffledFirstNodeMasses) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    for (int b = 0; b < kBS; ++b) {
      stencils[b] = MakeStencil(static_cast<unsigned int>(401 + b), Deformation::Random, 3);
    }
    auto const layout = BuildShuffledIndependent<kBS>(stencils);
    auto const gravity = RunRodGravity(layout, {.residual = true});
    auto const inertia = RunRodInertia(layout, {.dresidual = true});

    constexpr int kTwistDiagonal = kRodThetaDofOffset * (kNumRodStencilDofs + 1);
    for (int b = 0; b < kBS; ++b) {
      EXPECT_EQ(-kGravity[0] * stencils[b].nodalMass[0], gravity[b].residual[0]);
      EXPECT_EQ(kDtfi2 * stencils[b].nodalMass[0], inertia[b].dresidual[0]);
      EXPECT_EQ(kDtfi2 * stencils[b].rotInertia[0], inertia[b].dresidual[kTwistDiagonal]);
    }
  });
}

TEST(Rod, OutputModes) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    NdArray<RodStencil, kBS> stageStart;
    for (int b = 0; b < kBS; ++b) {
      auto const seed = static_cast<unsigned int>(401 + b);
      stencils[b] = MakeStencil(seed, Deformation::Random, 3);
      stageStart[b] = MakeStageStartFor(stencils[b], seed + 500u, Deformation::Combined);
    }
    auto layout = BuildShuffledIndependent<kBS>(stencils);
    VerifyOutputModes<kBS>(
        layout, [](BatchLayout<kBS> const& l, OutputConfig c) { return RunRodGravity(l, c); });
    VerifyOutputModes<kBS>(
        layout, [](BatchLayout<kBS> const& l, OutputConfig c) { return RunRodInertia(l, c); });
    for (real const factor : {0_r, kStiffnessDampingFactor}) {
      AttachStageStart<kBS>(layout, stageStart, factor);
      VerifyOutputModes<kBS>(layout, [](BatchLayout<kBS> const& l, OutputConfig c) {
        return RunRodAxialStress(l, c, false);
      });
      VerifyOutputModes<kBS>(layout, [](BatchLayout<kBS> const& l, OutputConfig c) {
        return RunRodBendTwistStress(l, c);
      });
    }
  });
}

// A straight rod that only rotates gets no twist from rounding, not even in the last digit of its
// directors.
TEST(Rod, BendTwistOfRotatedStraightRod) {
  // Both edges have exactly the same length.
  constexpr real kLength = 3_r / 256_r;
  Real3 const edge{kLength, 0_r, 0_r};
  Real3 const newEdge = Real3{1_r, 2_r, 2_r} / 256_r;
  Real3 const axis{0_r, 0.6_r, 0.8_r};
  RodStencil stencil{};
  stencil.X = {-edge, Real3{}, edge};
  for (int d = 0; d < 3; ++d) {
    stencil.disp[d] = edge[d] - newEdge[d];
    stencil.disp[2 * kNumRodFields + d] = newEdge[d] - edge[d];
  }
  Real3 const newAxis = TransportFrameAxis(edge, newEdge, 0_r, axis);
  stencil.A = {axis, axis};
  stencil.a = {newAxis, newAxis};
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    std::ranges::fill(stencils, stencil);
    for (RodResult const& result : RunRodBendTwistStress(
             BuildIndependent<kBS>(stencils),
             OutputConfig{.energy = false, .residual = true, .dresidual = false})) {
      EXPECT_LT(
          Norm(result.residual),
          1e-4_r * std::numeric_limits<real>::epsilon() * kTorsionalStiffness / kLength);
    }
  });
}

// Rest state: zero displacement => zero elastic (axial + bend/twist) energy, and no bend/twist
// forces beyond rounding, with and without damping. Stage-start displacement => zero gravity
// energy.
TEST(Rod, RestState) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    for (int b = 0; b < kBS; ++b) {
      stencils[b] = MakeStencil(static_cast<unsigned int>(5 + b), Deformation::Zero, 3);
    }
    auto layout = BuildShuffledIndependent<kBS>(stencils);
    OutputConfig const e{.energy = true, .residual = false, .dresidual = false};
    auto const axial = RunRodAxialStress(layout, e, false);
    for (real const factor : {0_r, kStiffnessDampingFactor}) {
      AttachStageStart<kBS>(layout, stencils, factor);
      for (RodResult const& bend : RunRodBendTwistStress(
               layout, OutputConfig{.energy = true, .residual = true, .dresidual = false})) {
        EXPECT_NEAR(0.0, bend.energy, 1e-9);
        EXPECT_LT(Norm(bend.residual), 10_r * std::numeric_limits<real>::epsilon());
      }
    }
    for (int b = 0; b < kBS; ++b) {
      stencils[b] = MakeStencil(static_cast<unsigned int>(5 + b), Deformation::Random, 3);
    }
    auto atStageStart = BuildIndependent<kBS>(stencils);
    atStageStart.stageStartDisp = atStageStart.disp;
    auto const gravity = RunRodGravity(atStageStart, e);
    for (int b = 0; b < kBS; ++b) {
      EXPECT_NEAR(0.0, axial[b].energy, 1e-9);
      EXPECT_EQ(0.0, gravity[b].energy);
    }
  });
}

// Damping must not change the forces when the rod hasn't moved since the start of the stage.
// The deformed edges (2, 0, 0) and (0, 4, 0) give exact lengths, curvatures and twist.
// A large damping factor magnifies any rounding difference between the two strains.
TEST(Rod, NoDampingWithoutMotion) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils{};
    for (int b = 0; b < kBS; ++b) {
      real const y = StaticCast<real>(b + 1);
      stencils[b].X = {Real3{-1_r, 0_r, 0_r}, Real3{}, Real3{2_r, y, 0_r}};
      stencils[b].disp = {-1_r, 0_r, 0_r, 0_r, 0_r, 0_r, 0_r, 0_r, -2_r, 4_r - y, 0_r, 0_r};
      stencils[b].a = stencils[b].A = {Real3{0_r, 0_r, 1_r}, Real3{0_r, 0_r, 1_r}};
    }
    auto layout = BuildIndependent<kBS>(stencils);
    OutputConfig const residual{.energy = false, .residual = true, .dresidual = false};
    auto const undamped = RunRodBendTwistStress(layout, residual);
    AttachStageStart<kBS>(layout, stencils, 1_r / std::numeric_limits<real>::epsilon());
    auto const damped = RunRodBendTwistStress(layout, residual);
    for (int b = 0; b < kBS; ++b) {
      EXPECT_EQ(undamped[b].residual, damped[b].residual);
    }
  });
}

// Tangent symmetry plus v^T K v >= 0 for the unit vectors and a handful of random ones.
static void ExpectSymmetricPsd(RodResult const& actual, unsigned int seed) {
  int constexpr kN = kNumRodStencilDofs;
  // The projected tangent is PSD by construction, so v^T K v can only go negative through
  // rounding, which scales with the summed term magnitudes rather than the result. An absolute
  // floor would be vacuous for large tangents; a lost projection is a relative-order-one
  // violation, so it is still caught easily.
  double constexpr kPsdRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-12 : 1e-5;
  for (int i = 0; i < kN; ++i) {
    EXPECT_GE(actual.dresidual[i * kN + i], 0_r);
    for (int j = i + 1; j < kN; ++j) {
      EXPECT_EQ(actual.dresidual[i * kN + j], actual.dresidual[j * kN + i]);
    }
  }
  for (int t = 0; t < 5; ++t) {
    auto const v = MakeRandomArray<kN>(seed + static_cast<unsigned int>(11 * t), -1_r, 1_r);
    double quad = 0.0;
    double quadScale = 0.0;
    for (int i = 0; i < kN; ++i) {
      for (int j = 0; j < kN; ++j) {
        auto const term = static_cast<double>(v[i]) *
            static_cast<double>(actual.dresidual[i * kN + j]) * static_cast<double>(v[j]);
        quad += term;
        quadScale += Abs(term);
      }
    }
    EXPECT_GE(quad, -kPsdRelTol * quadScale);
  }
}

// PSD projection => symmetric positive-semi-definite axial dresidual.
TEST(Rod, AxialPsd) {
  // Verifies the closed-form results are scale invariant: the reference length spans ~13 (float) /
  // ~103 (double) decades below unity, so the tangent reaches ~1e20 / ~1e110 while the rescaled
  // results stay exact. Powers of two keep the rescaling itself free of rounding error.
  real constexpr kTinyScale = MOCHI_USE_DOUBLE_PRECISION ? 0x1p-342_r : 0x1p-43_r;
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    int constexpr kN = kNumRodStencilDofs;
    real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-12_r : 1e-5_r;
    // Closed form for a straight rod with EA = kAxialStiffness = 12, stretch q, and a stage-start
    // stretch 2 − q mirrored about the rest state: effEA = (1 + f)·EA = 18 and ssWeight =
    // f/(1 + f) = 1/3 give effStrain = (q² − 1)/2 − ((2 − q)² − 1)/6 = (q − 1)(q + 3)/3 and
    // effStress = effEA·effStrain. Then energy = effStress·effStrain·L/2, residual = effStress·q,
    // material = effEA·q²/L, and geometric = effStress/L (floored at eps when projected). In
    // compression, the collapse barrier ψ = k·p³/u³ at the plain stretch (u = q², p = 1 − u) adds
    // ψ·L to the energy, 2ψ' = −6k·p²/u⁴ to the stress, its Gauss–Newton term 24k·p/u⁵ to the
    // modulus effEA, and nothing to the geometric term. Lanes cycle through tension (q = 1.5) and
    // compression at q = 0.5 and 0.25: at u = 1/4 alone, 24k·p/u⁵ would equal expressions such as
    // 6k·p/u⁶ and 32k·p²/u⁵.
    real constexpr kStretches[] = {1.5_r, 0.5_r, 0.25_r};
    for (real const barrierStiffness : {0_r, kAxialCollapseBarrierStiffness}) {
      for (int const firstLane : {0, 1, 2}) {
        auto const stretch = [&](int b) { return kStretches[(b + firstLane) % 3]; };
        for (real const scale : {1_r, kTinyScale}) {
          NdArray<RodStencil, kBS> stencils{};
          NdArray<RodStencil, kBS> stageStart{};
          for (int b = 0; b < kBS; ++b) {
            stencils[b].X = {Real3{}, Real3{scale, 0_r, 0_r}, Real3{2_r * scale, 0_r, 0_r}};
            stencils[b].disp[kNumRodFields] = (stretch(b) - 1_r) * scale;
            stageStart[b] = stencils[b];
            stageStart[b].disp[kNumRodFields] = -stencils[b].disp[kNumRodFields];
          }
          auto layout = BuildShuffledIndependent<kBS>(stencils);
          layout.axialCollapseBarrierStiffness = barrierStiffness;
          AttachStageStart<kBS>(layout, stageStart, kStiffnessDampingFactor);
          for (bool const projectPsd : {false, true}) {
            auto const axial = RunRodAxialStress(
                layout,
                OutputConfig{.energy = true, .residual = true, .dresidual = true},
                projectPsd);
            for (int b = 0; b < kBS; ++b) {
              double const q = stretch(b);
              double const u = Sqr(q);
              double const p = Max(1.0 - u, 0.0);
              double const k = barrierStiffness;
              double const effStrain = (q - 1.0) * (q + 3.0) / 3.0;
              double const effStress = 18.0 * effStrain;
              double const expectedEnergy = 0.5 * effStress * effStrain + k * Pow(p / u, 3);
              double const expectedResidual = (effStress - 6.0 * k * Sqr(p) / Pow(u, 4)) * q;
              double const expectedMaterial = (18.0 + 24.0 * k * p / Pow(u, 5)) * u;
              EXPECT_NEAR(expectedEnergy, axial[b].energy / scale, kTol * expectedEnergy);
              EXPECT_NEAR(
                  expectedResidual, axial[b].residual[kNumRodFields], kTol * Abs(expectedResidual));
              real const Kxx = axial[b].dresidual[0];
              real const Kyy = axial[b].dresidual[kN + 1];
              if (projectPsd && effStress < 0.0) {
                // Compression gives a negative stress, so the projection floors the geometric term.
                EXPECT_EQ(materials::kMinProjectedEigenvalue, Kyy);
              } else {
                EXPECT_NEAR(effStress, scale * Kyy, kTol * Abs(effStress));
              }
              EXPECT_NEAR(expectedMaterial, scale * (Kxx - Kyy), kTol * expectedMaterial);
              // The rod is x-aligned, so the 3x3 block is diagonal and transversely isotropic.
              EXPECT_EQ(Kyy, axial[b].dresidual[2 * kN + 2]);
              EXPECT_EQ(0_r, axial[b].dresidual[1]);
              EXPECT_EQ(0_r, axial[b].dresidual[2]);
              EXPECT_EQ(0_r, axial[b].dresidual[kN + 2]);
              if (projectPsd) {
                ExpectSymmetricPsd(axial[b], static_cast<unsigned int>(b));
              }
            }
          }
        }
      }
    }

    // Generic orientation: the aligned cases above have identically zero off-diagonal components,
    // so they cannot exercise the projection on a fully populated tangent.
    NdArray<RodStencil, kBS> generic;
    for (int b = 0; b < kBS; ++b) {
      generic[b] = MakeStencil(static_cast<unsigned int>(303 + b), Deformation::Random, 3);
    }
    auto const genericPsd = RunRodAxialStress(
        BuildShuffledIndependent<kBS>(generic),
        OutputConfig{.energy = false, .residual = false, .dresidual = true},
        /*projectPsd*/ true);
    for (int b = 0; b < kBS; ++b) {
      ExpectSymmetricPsd(genericPsd[b], static_cast<unsigned int>(303 + b));
    }
  });
}

// Ordered by decreasing stretch λ of x-aligned unit elements. In single precision, 2⁻⁷ and 2⁻¹⁰
// straddle the collapse barrier's saturation at λ₀ = 2⁻⁸ (2⁻⁶⁴ in double). The energy keeps growing
// toward collapse, matching k·(λ⁻² − 1)³ at 2⁻⁷ and its continuation k·p̄²(p̄ + 3)/λ₀⁶ (p̄ = 1 − λ₀²)
// at λ = 0, plus the SVK energy, and the residual stays its derivative. The barrier pushes back
// until total collapse, where the residual vanishes with q. Powers of two keep the perturbed
// displacements exact.
TEST(Rod, AxialCollapseBarrierNearCollapse) {
  real constexpr kBarrierStiffness = 0x1p-12_r;
  real constexpr kFdStepPerStretch = MOCHI_USE_DOUBLE_PRECISION ? 0x1p-14_r : 0x1p-8_r;
  double constexpr kEnergyRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-12 : 1e-6;
  double constexpr kMinStretchSq = MOCHI_USE_DOUBLE_PRECISION ? 0x1p-128 : 0x1p-16;
  double constexpr kPBar = 1.0 - kMinStretchSq;
  double constexpr kG = 0x1p14 - 1.0; // λ⁻² − 1 at λ = 2⁻⁷
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    auto const run = [](BatchLayout<kBS> const& l, OutputConfig c) {
      return RunRodAxialStress(l, c, /*projectPsd*/ true);
    };
    double previousEnergy = 0.0;
    for (real const stretch : {0x1p-7_r, 0x1p-10_r, 1e-5_r, 0_r}) {
      NdArray<RodStencil, kBS> stencils{};
      for (int b = 0; b < kBS; ++b) {
        stencils[b].X = {Real3{}, Real3{1_r, 0_r, 0_r}, Real3{2_r, 0_r, 0_r}};
        stencils[b].disp[kNumRodFields] = stretch - 1_r;
      }
      auto layout = BuildShuffledIndependent<kBS>(stencils);
      layout.axialCollapseBarrierStiffness = kBarrierStiffness;
      auto const out =
          run(layout, OutputConfig{.energy = true, .residual = true, .dresidual = true});
      for (int b = 0; b < kBS; ++b) {
        EXPECT_TRUE(IsFinite(out[b].energy));
        EXPECT_GT(out[b].energy, previousEnergy);
        real const residualNorm = Norm(out[b].residual);
        EXPECT_TRUE(IsFinite(residualNorm));
        EXPECT_EQ(stretch > 0_r, residualNorm > 0_r);
        for (real const v : out[b].dresidual) {
          EXPECT_TRUE(IsFinite(v));
        }
      }
      if (stretch == 0x1p-7_r || stretch == 0_r) {
        double const svkEnergy =
            0.5 * kAxialStiffness * Sqr(0.5 * (Sqr(static_cast<double>(stretch)) - 1.0));
        double const barrierEnergy = stretch > 0_r ? kBarrierStiffness * kG * kG * kG
                                                   : kBarrierStiffness * kPBar * kPBar *
                (kPBar + 3.0) / (kMinStretchSq * kMinStretchSq * kMinStretchSq);
        for (int b = 0; b < kBS; ++b) {
          EXPECT_NEAR(svkEnergy + barrierEnergy, out[b].energy, kEnergyRelTol * barrierEnergy);
        }
      }
      if (stretch >= 0x1p-10_r) {
        VerifyPlainFd<kBS, /*kHasDRes*/ false>(layout, run, stretch * kFdStepPerStretch);
      }
      previousEnergy = out[0].energy;
    }
  });
}

// ===== Bend/twist plasticity =====

// Single-lane local law of a rod plasticity mode, with zero committed state unless set.
template <int kDim>
[[nodiscard]] static BatchPlasticity<1, kDim> MakeLocalPlasticity(
    real yieldEnergyDensity,
    real postYieldStiffnessFraction,
    NdArray<real, kDim> const& plasticStrain = {},
    real accumulatedPlasticStrain = 0_r) {
  BatchPlasticity<1, kDim> out{};
  out.yieldEnergyDensity = yieldEnergyDensity;
  out.postYieldStiffnessFraction = postYieldStiffnessFraction;
  for (int c = 0; c < kDim; ++c) {
    out.plasticStrain[c] = BatchReal<1>{plasticStrain[c]};
  }
  out.accumulatedPlasticStrain = BatchReal<1>{accumulatedPlasticStrain};
  return out;
}

template <int kDim>
[[nodiscard]] static NdArray<BatchReal<1>, kDim> ToLane(NdArray<real, kDim> const& values) {
  NdArray<BatchReal<1>, kDim> out;
  for (int c = 0; c < kDim; ++c) {
    out[c] = BatchReal<1>{values[c]};
  }
  return out;
}

template <int kBS, int kDim>
[[nodiscard]] static RodStiffness<kBS, kDim> MakeRodStiffness(NdArray<real, kDim> const& diagonal) {
  RodStiffness<kBS, kDim> out;
  for (int c = 0; c < kDim; ++c) {
    out.diagonal[c] = BatchReal<kBS>{diagonal[c]};
  }
  return out;
}

namespace {
// Energy density, moment and tangent of a plastic mode, as [00] for torsion or [00, 01, 11] for
// bending.
template <int kBS, int kDim>
struct RodPlasticResponseResult {
  BatchReal<kBS> energy;
  NdArray<BatchReal<kBS>, kDim> moment;
  NdArray<BatchReal<kBS>, kDim*(kDim + 1) / 2> tangent;
};
} // namespace

template <int kBS, int kDim>
[[nodiscard]] static RodPlasticResponseResult<kBS, kDim> RodPlasticResponse(
    NdArray<BatchReal<kBS>, kDim> const& strain,
    NdArray<real, kDim> const& stiffness,
    BatchPlasticity<kBS, kDim> const& plasticity) {
  auto const K = MakeRodStiffness<kBS, kDim>(stiffness);
  auto const r = ComputeModeResponse<kBS, kDim>(
      strain,
      /*stageStartStrain*/ nullptr,
      /*dampingFactor*/ 0_r,
      K,
      &plasticity,
      /*evalEnergy*/ true);
  auto const isotropic = r.isotropic * K.diagonal;
  auto const moment = K * r.elasticStrain;
  if constexpr (kDim == 1) {
    return {r.energy, moment, isotropic};
  } else {
    auto const m = K.OrthogonalResultant(r.direction);
    return {
        r.energy,
        moment,
        {isotropic[0] + r.radial * m[0] * m[0],
         r.radial * m[0] * m[1],
         isotropic[1] + r.radial * m[1] * m[1]}};
  }
}

template <int kDim>
[[nodiscard]] static RodPlasticResponseResult<1, kDim> LocalResponse(
    NdArray<real, kDim> const& strain,
    NdArray<real, kDim> const& stiffness,
    BatchPlasticity<1, kDim> const& plasticity) {
  return RodPlasticResponse<1, kDim>(ToLane<kDim>(strain), stiffness, plasticity);
}

template <int kDim>
[[nodiscard]] static BatchPlasticity<1, kDim> LocalReturn(
    NdArray<real, kDim> const& strain,
    NdArray<real, kDim> const& stiffness,
    BatchPlasticity<1, kDim> const& plasticity) {
  return ReturnPlasticState<1, kDim>(
      ToLane<kDim>(strain), MakeRodStiffness<1, kDim>(stiffness), plasticity);
}

static constexpr real kLocalTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-12_r : 1e-5_r;

// Load beyond yield, unload to zero moment, and reverse load to the grown yield radius, for a unit
// torsional stiffness with yield radius 1.
TEST(RodPlasticity, TorsionScalarOracle) {
  NdArray<real, 1> const K{1_r};
  for (real const phi : {0_r, 0.1_r}) {
    SCOPED_TRACE(phi);
    auto const initial = MakeLocalPlasticity<1>(0.5_r, phi);

    // Elastic below yield, and at the yield surface, with the elastic tangent.
    for (real const tau : {0.5_r, 1_r}) {
      auto const r = LocalResponse<1>({tau}, K, initial);
      EXPECT_NEAR(0.5_r * tau * tau, r.energy[0], kLocalTol);
      EXPECT_NEAR(tau, r.moment[0][0], kLocalTol);
      EXPECT_EQ(1_r, r.tangent[0][0]);
      EXPECT_EQ(0_r, LocalReturn<1>({tau}, K, initial).accumulatedPlasticStrain[0]);
    }

    // Beyond yield: p = a = 0.45, M = 1.05 and C = 0.1 with hardening, and p = a = 0.5, M = 1 and
    // C = 0 without. The energy is ½M² + Rₙ·d + ½H·d².
    real const expectedFlow = phi > 0_r ? 0.45_r : 0.5_r;
    real const expectedMoment = phi > 0_r ? 1.05_r : 1_r;
    real const H = phi / (1_r - phi);
    auto const loaded = LocalResponse<1>({1.5_r}, K, initial);
    EXPECT_NEAR(expectedMoment, loaded.moment[0][0], kLocalTol);
    EXPECT_NEAR(phi, loaded.tangent[0][0], kLocalTol);
    EXPECT_NEAR(
        0.5_r * Sqr(expectedMoment) + expectedFlow + 0.5_r * H * Sqr(expectedFlow),
        loaded.energy[0],
        kLocalTol);
    auto const yielded = LocalReturn<1>({1.5_r}, K, initial);
    real const p = yielded.plasticStrain[0][0];
    EXPECT_NEAR(expectedFlow, p, kLocalTol);
    EXPECT_NEAR(expectedFlow, yielded.accumulatedPlasticStrain[0], kLocalTol);

    // Unloading to zero moment leaves the permanent set.
    auto const unloaded = LocalResponse<1>({p}, K, yielded);
    EXPECT_EQ(0_r, unloaded.moment[0][0]);
    EXPECT_EQ(p, LocalReturn<1>({p}, K, yielded).plasticStrain[0][0]);

    // The grown yield radius 1 + H·a bounds the reverse moment: elastic just within it, and
    // yielding beyond it, with the post-yield stiffness φ.
    real const grownRadius = 1_r + H * expectedFlow;
    auto const within = LocalReturn<1>({p - 0.999_r * grownRadius}, K, yielded);
    EXPECT_EQ(p, within.plasticStrain[0][0]);
    real const reverseStrain = p - 1.3_r;
    auto const reverse = LocalResponse<1>({reverseStrain}, K, yielded);
    EXPECT_NEAR(-(grownRadius + phi * (1.3_r - grownRadius)), reverse.moment[0][0], kLocalTol);
    auto const reversed = LocalReturn<1>({reverseStrain}, K, yielded);
    real const reverseFlow = (1_r - phi) * (1.3_r - grownRadius);
    EXPECT_NEAR(p - reverseFlow, reversed.plasticStrain[0][0], kLocalTol);
    EXPECT_NEAR(expectedFlow + reverseFlow, reversed.accumulatedPlasticStrain[0], kLocalTol);
  }
}

// Anisotropic bending K = diag(4, 1) at z = (0.5, 1), with yield radius 1 and no hardening: the
// trial norm is √2, so the return scales the trial moment (2, 1) onto the ellipse.
TEST(RodPlasticity, BendingAnisotropicOracle) {
  NdArray<real, 2> const K{4_r, 1_r};
  NdArray<real, 2> const z{0.5_r, 1_r};
  real const invSqrt2 = 1_r / Sqrt(2_r);
  auto const r = LocalResponse<2>(z, K, MakeLocalPlasticity<2>(0.5_r, 0_r));
  EXPECT_NEAR(2_r * invSqrt2, r.moment[0][0], kLocalTol);
  EXPECT_NEAR(invSqrt2, r.moment[1][0], kLocalTol);
  EXPECT_NEAR(Sqrt(2_r) - 0.5_r, r.energy[0], kLocalTol);
  // On the yield ellipse MᵀK⁻¹M = 1.
  EXPECT_NEAR(1_r, Sqr(r.moment[0][0]) / K[0] + Sqr(r.moment[1][0]) / K[1], kLocalTol);
  // No stiffness along continued radial loading, and C = s·K across it in the energy metric.
  EXPECT_NEAR(0_r, r.tangent[0][0] * z[0] + r.tangent[1][0] * z[1], kLocalTol);
  EXPECT_NEAR(0_r, r.tangent[1][0] * z[0] + r.tangent[2][0] * z[1], kLocalTol);
  NdArray<real, 2> const across{z[1] / K[0], -z[0] / K[1]}; // K-orthogonal to z.
  real const acrossC = across[0] * (r.tangent[0][0] * across[0] + r.tangent[1][0] * across[1]) +
      across[1] * (r.tangent[1][0] * across[0] + r.tangent[2][0] * across[1]);
  real const acrossK = K[0] * Sqr(across[0]) + K[1] * Sqr(across[1]);
  EXPECT_NEAR(invSqrt2 * acrossK, acrossC, kLocalTol);
  auto const yielded = LocalReturn<2>(z, K, MakeLocalPlasticity<2>(0.5_r, 0_r));
  EXPECT_NEAR((1_r - invSqrt2) * z[0], yielded.plasticStrain[0][0], kLocalTol);
  EXPECT_NEAR((1_r - invSqrt2) * z[1], yielded.plasticStrain[1][0], kLocalTol);
  EXPECT_NEAR(Sqrt(2_r) - 1_r, yielded.accumulatedPlasticStrain[0], kLocalTol);
}

// Incremental potential f(Δp) = ½|q − Δp|²_K + Rₙ·|Δp|_K + ½H·|Δp|²_K of a step from @p plasticity.
[[nodiscard]] static double LocalIncrementalPotential(
    NdArray<real, 2> const& strain,
    NdArray<real, 2> const& stiffness,
    BatchPlasticity<1, 2> const& plasticity,
    NdArray<double, 2> const& increment) {
  double const H = plasticity::HardeningModulus(plasticity.postYieldStiffnessFraction);
  double const R = Sqrt(2.0 * plasticity.yieldEnergyDensity) +
      H * static_cast<double>(plasticity.accumulatedPlasticStrain[0]);
  double elastic = 0.0;
  double flowSq = 0.0;
  for (int c = 0; c < 2; ++c) {
    double const q = static_cast<double>(strain[c]) - plasticity.plasticStrain[c][0];
    elastic += stiffness[c] * Sqr(q - increment[c]);
    flowSq += stiffness[c] * Sqr(increment[c]);
  }
  return 0.5 * elastic + R * Sqrt(flowSq) + 0.5 * H * flowSq;
}

// Nonproportional loading after yield, checked against the incremental potential, and invariance
// under rotation of the strain and plastic strain for an isotropic stiffness.
TEST(RodPlasticity, NonproportionalLoadingAndIsotropicRotation) {
  NdArray<real, 2> const K{2_r, 2_r};
  real constexpr kWy = 0.5_r;
  real constexpr kPhi = 0.1_r;
  auto const yielded = LocalReturn<2>({1_r, 0_r}, K, MakeLocalPlasticity<2>(kWy, kPhi));
  ASSERT_GT(yielded.accumulatedPlasticStrain[0], 0_r);

  NdArray<real, 2> const z{1_r, 0.8_r};
  auto const r = LocalResponse<2>(z, K, yielded);
  auto const next = LocalReturn<2>(z, K, yielded);
  NdArray<double, 2> const increment{
      next.plasticStrain[0][0] - yielded.plasticStrain[0][0],
      next.plasticStrain[1][0] - yielded.plasticStrain[1][0]};
  double const minimum = LocalIncrementalPotential(z, K, yielded, increment);
  double constexpr kEnergyTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-12 : 1e-5;
  EXPECT_NEAR(minimum, r.energy[0], kEnergyTol);
  // The potential is convex, so the return is its minimizer if no nearby increment is lower.
  for (int t = 0; t < 16; ++t) {
    real const angle = 2_r * kPI * StaticCast<real>(t) / 16_r;
    NdArray<double, 2> const nearby{
        increment[0] + 1e-3 * Cos(angle), increment[1] + 1e-3 * Sin(angle)};
    EXPECT_GE(LocalIncrementalPotential(z, K, yielded, nearby), minimum - kEnergyTol);
  }

  real const angle = 0.7_r;
  auto const rotate = [&](NdArray<real, 2> const& v) {
    return NdArray<real, 2>{
        Cos(angle) * v[0] - Sin(angle) * v[1], Sin(angle) * v[0] + Cos(angle) * v[1]};
  };
  auto const rotatedState = MakeLocalPlasticity<2>(
      kWy,
      kPhi,
      rotate({yielded.plasticStrain[0][0], yielded.plasticStrain[1][0]}),
      yielded.accumulatedPlasticStrain[0]);
  auto const rotated = LocalResponse<2>(rotate(z), K, rotatedState);
  NdArray<real, 2> const expectedMoment = rotate({r.moment[0][0], r.moment[1][0]});
  EXPECT_NEAR(r.energy[0], rotated.energy[0], kLocalTol);
  EXPECT_NEAR(expectedMoment[0], rotated.moment[0][0], kLocalTol);
  EXPECT_NEAR(expectedMoment[1], rotated.moment[1][0], kLocalTol);
  EXPECT_NEAR(
      next.accumulatedPlasticStrain[0],
      LocalReturn<2>(rotate(z), K, rotatedState).accumulatedPlasticStrain[0],
      kLocalTol);
}

// Trial norm factors r/Rₙ of the test lanes: yielded and elastic lanes away from the yield surface
// and from the tangent tolerance band beyond it.
static constexpr real kLaneTrialNormFactors[] = {2.5_r, 0.5_r, 1.5_r, 0.2_r, 4_r, 1.2_r, 0.8_r};

static real LaneTrialNormFactor(int lane, unsigned int seed) {
  return kLaneTrialNormFactors[(lane + static_cast<int>(seed)) % std::size(kLaneTrialNormFactors)];
}

// A plasticity whose trial elastic strains at @p strain have, in each lane, the norm
// LaneTrialNormFactor(lane, seed)·Rₙ in a random direction, with random accumulated plastic
// strains.
template <int kBS, int kDim>
[[nodiscard]] static BatchPlasticity<kBS, kDim> MakeLanePlasticity(
    NdArray<BatchReal<kBS>, kDim> const& strain,
    NdArray<real, kDim> const& stiffness,
    real yieldEnergyDensity,
    real postYieldStiffnessFraction,
    unsigned int seed) {
  using V = BatchReal<kBS>;
  real const H = plasticity::HardeningModulus(postYieldStiffnessFraction);
  real const R0 = Sqrt(2_r * yieldEnergyDensity);
  auto const accumulated = MakeRandomArray<kBS>(seed, 0_r, R0);
  auto const directions = MakeRandomArray<kBS * kDim>(seed + 1u, -1_r, 1_r);
  alignas(alignof(V)) real plasticStaging[kDim][V::kSize]{};
  alignas(alignof(V)) real accumulatedStaging[V::kSize]{};
  for (int b = 0; b < kBS; ++b) {
    real normSq = 0_r;
    for (int c = 0; c < kDim; ++c) {
      normSq += stiffness[c] * Sqr(directions[kDim * b + c]);
    }
    real const trialNorm = LaneTrialNormFactor(b, seed) * (R0 + H * accumulated[b]);
    for (int c = 0; c < kDim; ++c) {
      plasticStaging[c][b] = strain[c][b] - trialNorm * directions[kDim * b + c] / Sqrt(normSq);
    }
    accumulatedStaging[b] = accumulated[b];
  }
  BatchPlasticity<kBS, kDim> out{};
  out.yieldEnergyDensity = yieldEnergyDensity;
  out.postYieldStiffnessFraction = postYieldStiffnessFraction;
  for (int c = 0; c < kDim; ++c) {
    out.plasticStrain[c] = Load<V>(plasticStaging[c]);
  }
  out.accumulatedPlasticStrain = Load<V>(accumulatedStaging);
  return out;
}

// Energy → moment → tangent by finite differences in mixed elastic/yielded lanes, PSD tangents with
// the radial stiffness φ·K beyond yield, the dissipation √(2W_y)·d, the moment kept by the return,
// and its idempotence.
template <int kBS, int kDim>
static void VerifyLocalLaw(NdArray<real, kDim> const& stiffness, real phi, unsigned int seed) {
  using V = BatchReal<kBS>;
  real constexpr kWy = 0.125_r; // Rₙ ≥ 0.5
  real constexpr kFdStep = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-3_r;
  real constexpr kFdTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-7_r : 2e-3_r;
  NdArray<V, kDim> strain;
  auto const values = MakeRandomArray<kBS * kDim>(seed, -1_r, 1_r);
  for (int c = 0; c < kDim; ++c) {
    alignas(alignof(V)) real staging[V::kSize]{};
    for (int b = 0; b < kBS; ++b) {
      staging[b] = values[kDim * b + c];
    }
    strain[c] = Load<V>(staging);
  }
  auto const pl = MakeLanePlasticity<kBS, kDim>(strain, stiffness, kWy, phi, seed);
  auto const r = RodPlasticResponse<kBS, kDim>(strain, stiffness, pl);
  auto const tangentAt = [&](RodPlasticResponseResult<kBS, kDim> const& res, int c, int d, int b) {
    int const i = Min(c, d);
    int const j = Max(c, d);
    return res.tangent[i == 0 ? j : 2][b];
  };

  for (int d = 0; d < kDim; ++d) {
    NdArray<V, kDim> plus = strain;
    NdArray<V, kDim> minus = strain;
    plus[d] += V{kFdStep};
    minus[d] -= V{kFdStep};
    auto const rp = RodPlasticResponse<kBS, kDim>(plus, stiffness, pl);
    auto const rm = RodPlasticResponse<kBS, kDim>(minus, stiffness, pl);
    for (int b = 0; b < kBS; ++b) {
      EXPECT_NEAR(
          (static_cast<double>(rp.energy[b]) - rm.energy[b]) / (2.0 * kFdStep),
          r.moment[d][b],
          kFdTol);
      for (int c = 0; c < kDim; ++c) {
        EXPECT_NEAR(
            (rp.moment[c][b] - rm.moment[c][b]) / (2_r * kFdStep), tangentAt(r, c, d, b), kFdTol);
      }
    }
  }

  auto const K = MakeRodStiffness<kBS, kDim>(stiffness);
  auto const returned = ReturnPlasticState<kBS, kDim>(strain, K, pl);
  auto const atReturned = RodPlasticResponse<kBS, kDim>(strain, stiffness, returned);
  auto const returnedAgain = ReturnPlasticState<kBS, kDim>(strain, K, returned);
  real const H = plasticity::HardeningModulus(phi);
  for (int b = 0; b < kBS; ++b) {
    real const R = Sqrt(2_r * kWy) + H * pl.accumulatedPlasticStrain[b];
    real trialNormSq = 0_r;
    real radialStiffness = 0_r; // qᵀCq
    for (int c = 0; c < kDim; ++c) {
      real const q = strain[c][b] - pl.plasticStrain[c][b];
      trialNormSq += stiffness[c] * Sqr(q);
      for (int d = 0; d < kDim; ++d) {
        radialStiffness += q * tangentAt(r, c, d, b) * (strain[d][b] - pl.plasticStrain[d][b]);
      }
    }
    bool const isYielded = trialNormSq > Sqr(R);
    // PSD.
    EXPECT_GE(tangentAt(r, 0, 0, b), 0_r);
    if constexpr (kDim == 2) {
      EXPECT_GE(
          tangentAt(r, 0, 0, b) * tangentAt(r, 1, 1, b) - Sqr(tangentAt(r, 0, 1, b)),
          -kLocalTol * stiffness[0] * stiffness[1]);
    }
    // Radial stiffness φ·K beyond yield, and K within the yield surface.
    EXPECT_NEAR((isYielded ? phi : 1_r) * trialNormSq, radialStiffness, kLocalTol * trialNormSq);
    // The increment is nonnegative and dissipates √(2W_y)·d: W equals the stored elastic and
    // hardening energies after the return, plus the dissipation.
    real const d = returned.accumulatedPlasticStrain[b] - pl.accumulatedPlasticStrain[b];
    EXPECT_EQ(isYielded, d > 0_r);
    EXPECT_GE(d, 0_r);
    real elasticEnergy = 0_r;
    for (int c = 0; c < kDim; ++c) {
      elasticEnergy += 0.5_r * stiffness[c] * Sqr(strain[c][b] - returned.plasticStrain[c][b]);
    }
    real const hardeningEnergy = 0.5_r * H *
        (Sqr(returned.accumulatedPlasticStrain[b]) - Sqr(pl.accumulatedPlasticStrain[b]));
    EXPECT_NEAR(
        elasticEnergy + hardeningEnergy + Sqrt(2_r * kWy) * d, r.energy[b], kLocalTol * 10_r);
    // Advancing the history keeps the moment, and returning again is a no-op up to rounding.
    for (int c = 0; c < kDim; ++c) {
      EXPECT_NEAR(r.moment[c][b], atReturned.moment[c][b], kLocalTol * R);
    }
    EXPECT_NEAR(
        returned.accumulatedPlasticStrain[b],
        returnedAgain.accumulatedPlasticStrain[b],
        kLocalTol * R);
  }
}

TEST(RodPlasticity, LocalLaw) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (real const phi : {0_r, 0.1_r, 0.5_r}) {
      for (unsigned int seed = 1; seed < 8; ++seed) {
        VerifyLocalLaw<kBS, 2>({4_r, 0.25_r}, phi, seed);
        VerifyLocalLaw<kBS, 1>({2_r}, phi, 100u + seed);
      }
    }
  });
}

// Only the tangent drops radial softening within the roundoff band, even when history widens it
// to the relative cap. The return, energy and moment still use the actual excess over yield.
TEST(RodPlasticity, TangentToleranceBand) {
  NdArray<real, 2> const K{3_r, 1_r};
  NdArray<real, 2> const direction{1_r / Sqrt(2_r * K[0]), 1_r / Sqrt(2_r * K[1])}; // Unit K-norm.
  constexpr real kEpsilon = std::numeric_limits<real>::epsilon();
  for (real const a : {0_r, 8_r, 1_r / kEpsilon}) {
    real const phi = a > 8_r ? kEpsilon : 0.1_r;
    auto const initial = MakeLocalPlasticity<2>(0.5_r, phi, {}, a);
    real const H = phi / (1_r - phi);
    real const R = 1_r + H * a;
    real const tol = Min(16_r * kEpsilon * (R + a), 5e-4_r * R);
    for (real const excess : {0.5_r * tol, 1.5_r * tol}) {
      real const r = R + excess;
      NdArray<real, 2> const z = r * direction;
      auto const out = LocalResponse<2>(z, K, initial);
      real const s = phi + (1_r - phi) * R / r;
      real const d = (1_r - phi) * excess;
      EXPECT_GT(LocalReturn<2>(z, K, initial).plasticStrain[0][0], 0_r);
      EXPECT_NEAR(0.5_r * Sqr(s * r) + R * d + 0.5_r * H * Sqr(d), out.energy[0], kLocalTol);
      for (int c = 0; c < 2; ++c) {
        EXPECT_NEAR(s * K[c] * z[c], out.moment[c][0], kLocalTol);
      }
      if (excess < tol) {
        EXPECT_NEAR(s * K[0], out.tangent[0][0], kLocalTol);
        EXPECT_EQ(0_r, out.tangent[1][0]);
        EXPECT_NEAR(s * K[1], out.tangent[2][0], kLocalTol);
      } else {
        real const radial = z[0] * (out.tangent[0][0] * z[0] + out.tangent[1][0] * z[1]) +
            z[1] * (out.tangent[1][0] * z[0] + out.tangent[2][0] * z[1]);
        EXPECT_NEAR(phi * Sqr(r), radial, kLocalTol);
      }
    }
  }
}

TEST(RodPlasticity, MaxFiniteYieldEnergyDensity) {
  auto const initial = MakeLocalPlasticity<1>(std::numeric_limits<real>::max(), 0.25_r);
  auto const out = LocalResponse<1>({2_r}, {3_r}, initial);
  EXPECT_NEAR(6_r, out.energy[0], kLocalTol);
  EXPECT_EQ(6_r, out.moment[0][0]);
  EXPECT_EQ(3_r, out.tangent[0][0]);
  EXPECT_EQ(0_r, LocalReturn<1>({2_r}, {3_r}, initial).accumulatedPlasticStrain[0]);
}

TEST(RodPlasticity, BendingTangentExtremeStiffness) {
  // Scaling K and W_y together preserves R/r = 1/2 and scales C linearly, even when k₀k₁
  // overflows or underflows. At unit scale C = φ·K + (1 − φ)/2 · (K − n⊗n).
  real const large = Sqrt(std::numeric_limits<real>::max()) / std::numeric_limits<real>::epsilon();
  for (real const k : {large, 1_r / large}) {
    auto const out = LocalResponse<2>({1_r, 2_r}, {4_r * k, k}, MakeLocalPlasticity<2>(k, 0.25_r));
    EXPECT_NEAR(1.75_r, out.tangent[0][0] / k, kLocalTol);
    EXPECT_NEAR(-0.375_r, out.tangent[1][0] / k, kLocalTol);
    EXPECT_NEAR(0.4375_r, out.tangent[2][0] / k, kLocalTol);
  }
}

TEST(RodPlasticity, NonfiniteTrialKeepsOnlyAffectedLanes) {
  using V = BatchReal<4>;
  BatchRodBendingPlasticity<4> const initial{0.5_r, 0.5_r, {V{0.25_r}, V{-0.5_r}}, V{1_r}};
  using Limits = std::numeric_limits<real>;
  V const x{Limits::max(), Limits::quiet_NaN(), 0.25_r, 3.25_r};
  V const y{3.5_r, 3.5_r, -0.5_r, 3.5_r};
  auto const out = ReturnPlasticState<4, 2>({x, y}, MakeRodStiffness<4, 2>({1_r, 1_r}), initial);
  EXPECT_FALSE(IsFinite(RodPlasticResponse<4, 2>({x, y}, {1_r, 1_r}, initial).energy[1]));
  // Overflow, NaN and elastic lanes keep both components and their accumulated strain.
  for (int b = 0; b < 3; ++b) {
    EXPECT_EQ(initial.plasticStrain[0][b], out.plasticStrain[0][b]);
    EXPECT_EQ(initial.plasticStrain[1][b], out.plasticStrain[1][b]);
    EXPECT_EQ(initial.accumulatedPlasticStrain[b], out.accumulatedPlasticStrain[b]);
  }
  // q = (3, 4), R = 2, d = (5 − 2)/2.
  EXPECT_NEAR(1.15_r, out.plasticStrain[0][3], kLocalTol);
  EXPECT_NEAR(0.7_r, out.plasticStrain[1][3], kLocalTol);
  EXPECT_NEAR(2.5_r, out.accumulatedPlasticStrain[3], kLocalTol);
}

TEST(RodPlasticity, GatherCenterNodesAndPadding) {
  auto const p = MakeRandomArray<30>(17u, -1_r, 1_r);
  auto const a = MakeRandomArray<15>(19u, 1_r, 2_r);
  // The first three shuffled stencils have center nodes 0, 5 and 10. Gather them out of order.
  auto const layout = BuildShuffledIndependent<4>({});
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<int, kBS> stencils;
    for (int b = 0; b < kBS; ++b) {
      stencils[b] = (b + 2) % 3;
    }
    auto const out = GatherRodPlasticity<kBS, 2>(
        0.5_r, 0.25_r, MakeConstSpan(p), MakeConstSpan(a), stencils, MakeConstSpan(layout.l2gFlat));
    EXPECT_EQ(0.5_r, out.yieldEnergyDensity);
    EXPECT_EQ(0.25_r, out.postYieldStiffnessFraction);
    for (int b = 0; b < BatchReal<kBS>::kSize; ++b) {
      bool const active = b < kBS;
      int const node = active ? 5 * stencils[b] : 0;
      EXPECT_EQ(active ? p[2 * node] : 0_r, out.plasticStrain[0][b]);
      EXPECT_EQ(active ? p[2 * node + 1] : 0_r, out.plasticStrain[1][b]);
      EXPECT_EQ(active ? a[node] : 0_r, out.accumulatedPlasticStrain[b]);
    }
  });
}

// Lays out a stage-start state for stiffness damping, or none.
template <int kBS>
static void MaybeAttachStageStart(
    BatchLayout<kBS>& layout,
    NdArray<RodStencil, kBS> const& stencils,
    real dampingFactor,
    unsigned int seed) {
  if (dampingFactor == 0_r) {
    return;
  }
  NdArray<RodStencil, kBS> stageStart;
  for (int b = 0; b < kBS; ++b) {
    stageStart[b] = MakeStageStartFor(
        stencils[b],
        seed + static_cast<unsigned int>(31 * b),
        kDeformations[(b + 2) % kNumDeformations]);
  }
  AttachStageStart<kBS>(layout, stageStart, dampingFactor);
}

template <int kBS>
static RodBendTwistStrains<kBS> ComputeLayoutStrains(BatchLayout<kBS> const& layout) {
  auto const referenceBendTwist = GetReferenceBendTwist<kBS>(layout);
  return ComputeRodBendTwistStrains<kBS>(
      MakeConstSpan(layout.meshNodes),
      MakeConstSpan(layout.frameAxes),
      MakeConstSpan(referenceBendTwist),
      layout.disp,
      layout.elementIndices,
      MakeConstSpan(layout.l2gFlat));
}

template <int kBS>
static void ReturnLayoutPlasticity(
    BatchLayout<kBS> const& layout,
    BatchRodBendingPlasticity<kBS>* bending,
    BatchRodTorsionPlasticity<kBS>* torsion) {
  auto const referenceBendTwist = GetReferenceBendTwist<kBS>(layout);
  ReturnRodPlasticity<kBS>(
      MakeConstSpan(layout.meshNodes),
      MakeConstSpan(layout.frameAxes),
      MakeConstSpan(referenceBendTwist),
      layout.disp,
      layout.elementIndices,
      MakeConstSpan(layout.l2gFlat),
      kFlexuralStiffness,
      kTorsionalStiffness,
      bending,
      torsion);
}

// Yield energy densities whose yield radii are comparable to the trial norms of the test stencils.
static constexpr real kBendingYieldEnergyDensity = 1e-3_r;
static constexpr real kTorsionYieldEnergyDensity = 2e-4_r;

// Sets the bending and/or torsion plasticity of a layout, in mixed elastic and yielded lanes.
template <int kBS>
static void SetLanePlasticity(
    BatchLayout<kBS>& layout,
    bool bending,
    bool torsion,
    real phi,
    unsigned int seed) {
  auto const strains = ComputeLayoutStrains<kBS>(layout);
  if (bending) {
    layout.bendingPlasticity = MakeLanePlasticity<kBS, 2>(
        strains.bending, kFlexuralStiffness, kBendingYieldEnergyDensity, phi, seed);
  }
  if (torsion) {
    layout.torsionPlasticity = MakeLanePlasticity<kBS, 1>(
        strains.torsion, {kTorsionalStiffness}, kTorsionYieldEnergyDensity, phi, seed + 7u);
  }
}

// Moment M and material tangent C of the strain densities (κ₁, κ₂, τ) of each lane, from the local
// law of each plastic mode, without damping.
template <int kBS>
struct BendTwistMaterialResponse {
  NdArray<NdArray<real, 3>, kBS> moment{};
  NdArray<NdArray<real, 3, 3>, kBS> tangent{};
};

template <int kBS>
[[nodiscard]] static BendTwistMaterialResponse<kBS> ComputeMaterialResponse(
    BatchLayout<kBS> const& layout) {
  auto const strains = ComputeLayoutStrains<kBS>(layout);
  BendTwistMaterialResponse<kBS> out;
  for (int b = 0; b < kBS; ++b) {
    for (int c = 0; c < 2; ++c) {
      out.moment[b][c] = kFlexuralStiffness[c] * strains.bending[c][b];
      out.tangent[b][c][c] = kFlexuralStiffness[c];
    }
    out.moment[b][2] = kTorsionalStiffness * strains.torsion[0][b];
    out.tangent[b][2][2] = kTorsionalStiffness;
  }
  if (layout.bendingPlasticity) {
    auto const bending =
        RodPlasticResponse<kBS, 2>(strains.bending, kFlexuralStiffness, *layout.bendingPlasticity);
    for (int b = 0; b < kBS; ++b) {
      out.moment[b][0] = bending.moment[0][b];
      out.moment[b][1] = bending.moment[1][b];
      out.tangent[b][0][0] = bending.tangent[0][b];
      out.tangent[b][0][1] = out.tangent[b][1][0] = bending.tangent[1][b];
      out.tangent[b][1][1] = bending.tangent[2][b];
    }
  }
  if (layout.torsionPlasticity) {
    auto const torsion = RodPlasticResponse<kBS, 1>(
        strains.torsion, {kTorsionalStiffness}, *layout.torsionPlasticity);
    for (int b = 0; b < kBS; ++b) {
      out.moment[b][2] = torsion.moment[0][b];
      out.tangent[b][2][2] = torsion.tangent[0][b];
    }
  }
  return out;
}

// The residual and tangent equal the independent pullbacks L·Jᵀ·m and L·Jᵀ·C·J of the strain
// densities (Gauss–Newton, not the full Hessian), with J by finite differences. The moments
// m = M + f·(M − M₀) and tangent C = (1 + f)·∂M/∂z damp only the elastic strain, by the change of
// the moment M from its stage-start value M₀, which returns from the same committed state.
template <int kBS>
static void VerifyBendTwistPullback(
    NdArray<RodStencil, kBS> const& stencils,
    BatchLayout<kBS> const& layout) {
  using V = BatchReal<kBS>;
  constexpr int kN = kNumRodStencilDofs;
  real const f = layout.stiffnessDampingFactor;
  auto const out = RunRodBendTwistStress(
      layout, OutputConfig{.energy = false, .residual = true, .dresidual = true});
  auto material = ComputeMaterialResponse<kBS>(layout);
  if (f > 0_r) {
    auto stageStart = layout;
    stageStart.disp = layout.stageStartDisp;
    stageStart.frameAxes = layout.stageStartFrameAxes;
    auto const materialAtStart = ComputeMaterialResponse<kBS>(stageStart);
    for (int b = 0; b < kBS; ++b) {
      material.moment[b] += f * (material.moment[b] - materialAtStart.moment[b]);
      material.tangent[b] *= 1_r + f;
    }
  }

  // Jacobian of the strain densities.
  NdArray<NdArray<real, 3, kN>, kBS> J{};
  for (int j = 0; j < kN; ++j) {
    BatchLayout<kBS> lp = layout;
    BatchLayout<kBS> lm = layout;
    lp.disp[j] = lp.disp[j] + V{kEps};
    lm.disp[j] = lm.disp[j] - V{kEps};
    PerturbFrames<kBS>(stencils, lp, j, kEps);
    PerturbFrames<kBS>(stencils, lm, j, -kEps);
    auto const sp = ComputeLayoutStrains<kBS>(lp);
    auto const sm = ComputeLayoutStrains<kBS>(lm);
    for (int b = 0; b < kBS; ++b) {
      J[b][0][j] = (sp.bending[0][b] - sm.bending[0][b]) / (2_r * kEps);
      J[b][1][j] = (sp.bending[1][b] - sm.bending[1][b]) / (2_r * kEps);
      J[b][2][j] = (sp.torsion[0][b] - sm.torsion[0][b]) / (2_r * kEps);
    }
  }

  for (int b = 0; b < kBS; ++b) {
    RodStencil const& s = stencils[b];
    real const L = 0.5_r * (Norm(s.X[1] - s.X[0]) + Norm(s.X[2] - s.X[1]));
    NdArray<real, kN> expectedRes{};
    NdArray<real, kN * kN> expectedDRes{};
    for (int i = 0; i < kN; ++i) {
      for (int c = 0; c < 3; ++c) {
        expectedRes[i] += L * J[b][c][i] * material.moment[b][c];
        for (int j = 0; j < kN; ++j) {
          for (int d = 0; d < 3; ++d) {
            expectedDRes[i * kN + j] += L * J[b][c][i] * material.tangent[b][c][d] * J[b][d][j];
          }
        }
      }
    }
    ExpectNearL2(expectedRes, out[b].residual, kResRelTol, kResAbsTol);
    ExpectNearL2(expectedDRes, out[b].dresidual, kDResRelTol, kDResAbsTol);
    ExpectSymmetricPsd(out[b], static_cast<unsigned int>(b));
  }
}

// Energy → residual by finite differences, and the residual and tangent pullbacks, for each
// combination of plastic modes, with and without hardening and stiffness damping. The precurved and
// pretwisted stencils have nonuniform edges, are independent or periodic-wrapped, and mix elastic
// and yielded lanes. Also checks the output modes, including tangent-only.
TEST(Rod, PlasticBendTwistFd) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (int const modes : {1, 2, 3}) {
      for (real const phi : {0_r, 0.1_r}) {
        for (real const dampingFactor : {0_r, kStiffnessDampingFactor}) {
          for (bool const cyclic : {false, true}) {
            auto const seed = static_cast<unsigned int>(
                1000 * modes + 100 * (phi > 0_r) + 10 * (dampingFactor > 0_r) + cyclic);
            NdArray<RodStencil, kBS> stencils;
            for (int b = 0; b < kBS; ++b) {
              Deformation const kind = kDeformations[(b + seed) % kNumDeformations];
              stencils[b] = MakeStencil(seed + static_cast<unsigned int>(31 * b), kind, 3);
            }
            auto layout = cyclic ? BuildCyclicIndependent<kBS>(stencils)
                                 : BuildShuffledIndependent<kBS>(stencils);
            MaybeAttachStageStart<kBS>(layout, stencils, dampingFactor, seed + 9000u);
            SetLanePlasticity<kBS>(layout, modes & 1, modes & 2, phi, seed);
            VerifyBendTwistFd<kBS>(stencils, layout, /*checkRestTangent*/ false);
            VerifyBendTwistPullback<kBS>(stencils, layout);
            VerifyOutputModes<kBS>(layout, [](BatchLayout<kBS> const& l, OutputConfig c) {
              return RunRodBendTwistStress(l, c);
            });
          }
        }
      }
    }
  });
}

// Perfectly plastic bending has no stiffness in the direction of its flow. In a fold, the gradient
// of that curvature is by far the largest, and its rounding errors must not make the tangent
// indefinite.
TEST(Rod, PlasticTangentOfFold) {
  RodStencil const stencil = MakeFoldedStencil(kRadiansPerDegree, kPI);
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    std::ranges::fill(stencils, stencil);
    auto layout = BuildIndependent<kBS>(stencils);
    layout.torsionalStiffness = 0_r;
    BatchRodBendingPlasticity<kBS> plasticity{};
    plasticity.yieldEnergyDensity = 0.1_r;
    layout.bendingPlasticity = plasticity;
    auto const out = RunRodBendTwistStress(
        layout, OutputConfig{.energy = false, .residual = false, .dresidual = true});
    for (int b = 0; b < kBS; ++b) {
      EXPECT_GT(Norm(out[b].dresidual), 0_r);
      ExpectSymmetricPsd(out[b], static_cast<unsigned int>(b));
    }
  });
}

// Within the yield surface, the plastic kernel matches the elastic one. With stiffness damping, the
// energies differ by a constant.
TEST(Rod, PlasticMatchesElasticWithinYieldSurface) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (real const dampingFactor : {0_r, kStiffnessDampingFactor}) {
      NdArray<RodStencil, kBS> stencils;
      for (int b = 0; b < kBS; ++b) {
        stencils[b] =
            MakeStencil(static_cast<unsigned int>(51 + b), kDeformations[b % kNumDeformations], 3);
      }
      auto elastic = BuildShuffledIndependent<kBS>(stencils);
      MaybeAttachStageStart<kBS>(elastic, stencils, dampingFactor, 5100u);
      auto plastic = elastic;
      BatchRodBendingPlasticity<kBS> bending{};
      bending.yieldEnergyDensity = 1e6_r;
      bending.postYieldStiffnessFraction = 0.1_r;
      BatchRodTorsionPlasticity<kBS> torsion{};
      torsion.yieldEnergyDensity = 1e6_r;
      torsion.postYieldStiffnessFraction = 0_r;
      plastic.bendingPlasticity = bending;
      plastic.torsionPlasticity = torsion;
      OutputConfig const all{.energy = true, .residual = true, .dresidual = true};
      auto const e = RunRodBendTwistStress(elastic, all);
      auto const p = RunRodBendTwistStress(plastic, all);
      for (int b = 0; b < kBS; ++b) {
        ExpectNearResult(
            e[b],
            p[b],
            OutputConfig{.energy = dampingFactor == 0_r, .residual = true, .dresidual = true});
      }
    }
  });
}

// Boundary stencils stay zero with plasticity, and their plastic state does not change.
TEST(Rod, PlasticBoundaryMasking) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<RodStencil, kBS> stencils;
    for (int b = 0; b < kBS; ++b) {
      int const nodeCount = (kBS == 1) ? 1 : kNodeCounts[b % 3];
      stencils[b] = MakeStencil(static_cast<unsigned int>(707 + b), Deformation::Bent, nodeCount);
    }
    for (auto layout : {BuildIndependent<kBS>(stencils), BuildOpenRod<kBS>(stencils)}) {
      BatchRodBendingPlasticity<kBS> bending{};
      bending.yieldEnergyDensity = 1e-8_r;
      bending.postYieldStiffnessFraction = 0.1_r;
      bending.plasticStrain = {BatchReal<kBS>{0.25_r}, BatchReal<kBS>{-0.5_r}};
      bending.accumulatedPlasticStrain = BatchReal<kBS>{0.125_r};
      BatchRodTorsionPlasticity<kBS> torsion = {
          1e-8_r, 0_r, {BatchReal<kBS>{0.5_r}}, BatchReal<kBS>{0.25_r}};
      layout.bendingPlasticity = bending;
      layout.torsionPlasticity = torsion;
      auto const out = RunRodBendTwistStress(
          layout, OutputConfig{.energy = true, .residual = true, .dresidual = true});
      ReturnLayoutPlasticity(layout, &bending, &torsion);
      for (int b = 0; b < kBS; ++b) {
        if (IsActiveBendTwistLane(layout, b)) {
          continue;
        }
        ExpectZeroEnergyResDRes(out[b]);
        EXPECT_EQ(0.25_r, bending.plasticStrain[0][b]);
        EXPECT_EQ(-0.5_r, bending.plasticStrain[1][b]);
        EXPECT_EQ(0.125_r, bending.accumulatedPlasticStrain[b]);
        EXPECT_EQ(0.5_r, torsion.plasticStrain[0][b]);
        EXPECT_EQ(0.25_r, torsion.accumulatedPlasticStrain[b]);
      }
    }
  });
}

// The batched return matches the local return of each lane's strains, up to rounding; it keeps the
// residual of the step, is idempotent, grows yielded lanes and keeps elastic ones; returning both
// modes together matches returning each alone.
TEST(Rod, ReturnRodPlasticity) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (real const phi : {0_r, 0.1_r}) {
      for (bool const cyclic : {false, true}) {
        unsigned int const seed = 300u + 10u * (phi > 0_r) + cyclic;
        NdArray<RodStencil, kBS> stencils;
        for (int b = 0; b < kBS; ++b) {
          stencils[b] = MakeStencil(
              seed + static_cast<unsigned int>(31 * b), kDeformations[b % kNumDeformations], 3);
        }
        auto layout = cyclic ? BuildCyclicIndependent<kBS>(stencils)
                             : BuildShuffledIndependent<kBS>(stencils);
        SetLanePlasticity<kBS>(layout, true, true, phi, seed);
        auto const committedB = *layout.bendingPlasticity;
        auto const committedT = *layout.torsionPlasticity;
        auto const returnModes = [&](BatchLayout<kBS> const& l, bool bending, bool torsion) {
          auto b = committedB;
          auto t = committedT;
          ReturnLayoutPlasticity(l, bending ? &b : nullptr, torsion ? &t : nullptr);
          return std::pair{b, t};
        };
        auto const [returnedB, returnedT] = returnModes(layout, true, true);
        auto const strains = ComputeLayoutStrains<kBS>(layout);
        auto const expectedB = ReturnPlasticState<kBS, 2>(
            strains.bending, MakeRodStiffness<kBS, 2>(kFlexuralStiffness), committedB);
        auto const expectedT = ReturnPlasticState<kBS, 1>(
            strains.torsion, MakeRodStiffness<kBS, 1>({kTorsionalStiffness}), committedT);
        auto const bendingOnly = returnModes(layout, true, false).first;
        auto const torsionOnly = returnModes(layout, false, true).second;
        for (int b = 0; b < kBS; ++b) {
          for (int c = 0; c < 2; ++c) {
            EXPECT_NEAR(expectedB.plasticStrain[c][b], returnedB.plasticStrain[c][b], kLocalTol);
            EXPECT_EQ(bendingOnly.plasticStrain[c][b], returnedB.plasticStrain[c][b]);
          }
          EXPECT_NEAR(expectedT.plasticStrain[0][b], returnedT.plasticStrain[0][b], kLocalTol);
          EXPECT_EQ(torsionOnly.plasticStrain[0][b], returnedT.plasticStrain[0][b]);
          EXPECT_NEAR(
              expectedB.accumulatedPlasticStrain[b],
              returnedB.accumulatedPlasticStrain[b],
              kLocalTol);
          EXPECT_NEAR(
              expectedT.accumulatedPlasticStrain[b],
              returnedT.accumulatedPlasticStrain[b],
              kLocalTol);
          // SetLanePlasticity seeds torsion with seed + 7.
          EXPECT_EQ(
              LaneTrialNormFactor(b, seed) > 1_r,
              returnedB.accumulatedPlasticStrain[b] > committedB.accumulatedPlasticStrain[b]);
          EXPECT_EQ(
              LaneTrialNormFactor(b, seed + 7u) > 1_r,
              returnedT.accumulatedPlasticStrain[b] > committedT.accumulatedPlasticStrain[b]);
        }
        // The residual of the step is unchanged by advancing the history there.
        auto advanced = layout;
        advanced.bendingPlasticity = returnedB;
        advanced.torsionPlasticity = returnedT;
        OutputConfig const res{.energy = false, .residual = true, .dresidual = false};
        auto const before = RunRodBendTwistStress(layout, res);
        auto const after = RunRodBendTwistStress(advanced, res);
        for (int b = 0; b < kBS; ++b) {
          ExpectNearL2(before[b].residual, after[b].residual, kResRelTol, kResAbsTol);
        }
        // Idempotence up to rounding.
        auto again = returnedB;
        auto againT = returnedT;
        ReturnLayoutPlasticity(layout, &again, &againT);
        for (int b = 0; b < kBS; ++b) {
          EXPECT_NEAR(
              returnedB.accumulatedPlasticStrain[b], again.accumulatedPlasticStrain[b], kLocalTol);
          EXPECT_NEAR(
              returnedT.accumulatedPlasticStrain[b], againT.accumulatedPlasticStrain[b], kLocalTol);
        }
      }
    }
  });
}

// The strains are densities per unit reference length: a uniform curvature or twist rate gives the
// same strains, and the same plastic return, at any edge length. The integrated binormal of a turn
// by an angle β is 2·tan(β/2), so turns by β = 2·atan(k·h/2) over edges of length h have the
// curvature or twist density k.
TEST(Rod, BendTwistStrainDensitiesAreMeshIndependent) {
  real constexpr kCurvature = 0.75_r;
  real constexpr kTwistRate = -0.5_r;
  real constexpr kPhi = 0.1_r;
  for (real const h : {0.5_r, 2_r}) {
    real const bendAngle = 2_r * ATan(0.5_r * kCurvature * h);
    real const twistAngle = 2_r * ATan(0.5_r * kTwistRate * h);
    // Bend in the xy-plane, with the frame axes along z, about which it bends.
    BatchLayout<1> bend;
    ResizeLayout(bend, 3, 3);
    bend.meshNodes[0] = Real3{-h, 0_r, 0_r};
    bend.meshNodes[1] = Real3{};
    bend.meshNodes[2] = Real3{h, 0_r, 0_r};
    for (int e = 0; e < 3; ++e) {
      bend.frameAxes[e] = bend.referenceAxes[e] = Real3{0_r, 0_r, 1_r};
    }
    for (int n = 0; n < 3; ++n) {
      for (int d = 0; d < kNumRodFields; ++d) {
        bend.l2gFlat[n * kNumRodFields + d] = n * kNumRodFields + d;
      }
    }
    bend.elementIndices[0] = 0;
    bend.disp = {};
    bend.disp[2 * kNumRodFields] = BatchReal<1>{h * (Cos(bendAngle) - 1_r)};
    bend.disp[2 * kNumRodFields + 1] = BatchReal<1>{h * Sin(bendAngle)};
    auto const bendStrains = ComputeLayoutStrains<1>(bend);
    EXPECT_NEAR(kCurvature, bendStrains.bending[0][0], kLocalTol);
    EXPECT_NEAR(0_r, bendStrains.bending[1][0], kLocalTol);
    EXPECT_NEAR(0_r, bendStrains.torsion[0][0], kLocalTol);

    // Twist of a straight rod along x.
    BatchLayout<1> twist = bend;
    twist.disp = {};
    twist.frameAxes[0] = twist.referenceAxes[0] = twist.referenceAxes[1] = Real3{0_r, 1_r, 0_r};
    twist.frameAxes[1] = Real3{0_r, Cos(twistAngle), Sin(twistAngle)};
    auto const twistStrains = ComputeLayoutStrains<1>(twist);
    EXPECT_NEAR(kTwistRate, twistStrains.torsion[0][0], kLocalTol);
    EXPECT_NEAR(0_r, twistStrains.bending[0][0], kLocalTol);
    EXPECT_NEAR(0_r, twistStrains.bending[1][0], kLocalTol);

    // Yield at half the strain of each mode.
    auto bending = MakeLocalPlasticity<2>(0.125_r * kFlexuralStiffness[0] * Sqr(kCurvature), kPhi);
    auto torsion = MakeLocalPlasticity<1>(0.125_r * kTorsionalStiffness * Sqr(kTwistRate), kPhi);
    ReturnLayoutPlasticity<1>(bend, &bending, nullptr);
    ReturnLayoutPlasticity<1>(twist, nullptr, &torsion);
    // The permanent set (1 − φ)·(k − k_y) of proportional loading.
    EXPECT_NEAR((1_r - kPhi) * 0.5_r * kCurvature, bending.plasticStrain[0][0], kLocalTol);
    EXPECT_NEAR((1_r - kPhi) * 0.5_r * kTwistRate, torsion.plasticStrain[0][0], kLocalTol);
  }
}
