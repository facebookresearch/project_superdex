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
#include <mochi_core/geometry/model_data.h>
#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/linear_algebra/block_sparse_matrix.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/rand_utils.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_physics/src/mochi_context.h>
#include <mochi_physics/src/mochi_integration.h>
#include <mochi_physics/src/mochi_island.h>
#include <mochi_physics/src/mochi_rod.h>
#include <mochi_physics/src/mochi_rod_pose.h>
#include <mochi_physics/src/mochi_step.h>
#include "mochi_core/test/mochi_test_helpers.h"
#include "mochi_physics_test_fixture.h"
#include "mochi_test_scene_builders.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <utility>
#include <variant>

using namespace mochi;
using namespace mochi::experimental;

// Parameter struct for world-from-local transformation of the rod actor.
// Used to test that the rod physics is invariant under rigid body transformations.
struct RodTransformParam {
  TransformRT worldFromLocal;
  std::string name;

  // Factory methods for common test cases
  static RodTransformParam Identity() {
    return {TransformRT::Identity(), "Identity"};
  }

  static RodTransformParam Translation(Real3 const& t, std::string const& nameStr) {
    return {TransformRT{t}, nameStr};
  }

  static RodTransformParam Rotation(Quaternion const& q, std::string const& nameStr) {
    return {TransformRT{q, Real3{0_r, 0_r, 0_r}}, nameStr};
  }

  static RodTransformParam Full(Quaternion const& q, Real3 const& t, std::string const& nameStr) {
    return {TransformRT{q, t}, nameStr};
  }
};

// Returns a set of test transformations covering identity, translations, and various rotations
inline DynamicArray<RodTransformParam> GetRodTransformTestCases() {
  return {
      RodTransformParam::Identity(),
      RodTransformParam::Translation(Real3{1.5_r, -2.3_r, 0.7_r}, "TranslationOnly"),
      RodTransformParam::Rotation(
          Quaternion::FromAxisAngle(Real3{1_r, 0_r, 0_r}, kPI / 4_r), "RotateX45"),
      RodTransformParam::Rotation(
          Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, kPI / 3_r), "RotateY60"),
      RodTransformParam::Rotation(
          Quaternion::FromAxisAngle(Real3{0_r, 0_r, 1_r}, kPI / 2_r), "RotateZ90"),
      RodTransformParam::Rotation(
          Quaternion::FromAxisAngle(Normalize(Real3{1_r, 1_r, 1_r}), 2_r * kPI / 3_r),
          "RotateDiag120"),
      RodTransformParam::Full(
          Quaternion::FromAxisAngle(Normalize(Real3{1_r, -2_r, 0.5_r}), kPI / 5_r),
          Real3{-0.5_r, 1.2_r, 2.1_r},
          "FullTransform"),
  };
}

static void PinRodNode(Scene* scene, Actor* rod, int nodeIndex, Real3 const& positionWorld) {
  DeformableNodePositionConstraintParams params;
  params.actor = rod->GetHandle();
  params.nodeIndex = nodeIndex;
  params.position = positionWorld;
  scene->CreateDeformableNodePositionConstraint(params, ErrorAssert{});
}

// Holds the world rotation of a rod element at its value when this is called.
static void FixRodElementRotation(Scene* scene, Actor* rod, int elementIndex) {
  RodElementRotationConstraintParams params;
  params.actor = rod->GetHandle();
  params.elementIndex = elementIndex;
  scene->CreateRodElementRotationConstraint(params, ErrorAssert{});
}

// Limits CG to the one iteration that it needs if the rod preconditioner is exact. Selects CG,
// because Auto uses a direct solver for small rods.
static void UseOneCGIteration(Scene* scene) {
  auto solverParams = scene->GetSolverParams();
  solverParams.linearSolver.solverType = LinearSolverType::CG;
  solverParams.linearSolver.maxIter = 1;
  scene->SetSolverParams(solverParams, ErrorAssert{});
}

class MochiRodActorStraightRodScene : public test::MochiSceneTestBase,
                                      public ::testing::WithParamInterface<RodTransformParam> {
 protected:
  Actor* _actor = nullptr;
  TransformRT _worldFromLocal;
  DynamicArray<Real3> _visNodePositions;

 public:
  void SetUp() override {
    test::MochiSceneTestBase::SetUp();

    _worldFromLocal = GetParam().worldFromLocal;

    // Create rod actor
    // This is a straight rod along the x-axis from 0 to 1
    auto& reg = GetRegistry();

    // Define nodes for a straight rod
    DynamicArray<Real3> nodes;
    nodes.push_back(Real3{0_r, 0_r, 0_r});
    nodes.push_back(Real3{0.25_r, 0_r, 0_r});
    nodes.push_back(Real3{0.5_r, 0_r, 0_r});
    nodes.push_back(Real3{0.75_r, 0_r, 0_r});
    nodes.push_back(Real3{1_r, 0_r, 0_r});

    // Define element frame axes (using y-axis as the frame axis)
    int const numNodes = isize(nodes);
    int const numElements = numNodes - 1;
    DynamicArray<Real3> elementFrameAxes;
    for (int i = 0; i < numElements; ++i) {
      elementFrameAxes.push_back(Real3{0_r, 1_r, 0_r});
    }

    // Visual mesh: 3 nodes forming a triangle around element 2's midpoint
    _visNodePositions = {
        Real3{0.625_r, 0_r, 0_r}, Real3{0.625_r, 0.1_r, 0_r}, Real3{0.625_r, 0_r, 0.1_r}};
    DynamicArray<Int3> visTriangles = {Int3{0, 1, 2}};
    DynamicArray<int> visElementIndices = {2, 2, 2};
    DynamicArray<real> visWeights = {1_r, 1_r, 1_r};

    ModelDataView modelView;
    modelView.mesh.emplace();
    modelView.mesh->nodesPerElement = 2;
    modelView.mesh->coordinates = Flatten(MakeConstSpan(nodes));
    modelView.elementFrameAxes = Flatten(MakeConstSpan(elementFrameAxes));

    modelView.visualMesh.emplace();
    modelView.visualMesh->nodesPerElement = 3;
    modelView.visualMesh->coordinates = Flatten(MakeConstSpan(_visNodePositions));
    modelView.visualMesh->connectivity = Flatten(MakeConstSpan(visTriangles));
    modelView.visualMesh->skinning.emplace();
    modelView.visualMesh->skinning->weightsPerNode = 1;
    modelView.visualMesh->skinning->indices = MakeConstSpan(visElementIndices);
    modelView.visualMesh->skinning->weights = MakeConstSpan(visWeights);

    ShapeHandle shape = _scene->GetContext()->CreateModelShape(modelView, ErrorAssert{});

    RodActorParams params;
    params.worldFromLocal = _worldFromLocal;
    params.shape = shape;
    params.material.linearDensity = 1_r;
    params.material.linearRotationalInertia = 1_r;
    params.material.axialStiffness = 1e3_r;
    params.material.torsionalStiffness = 1e1_r;
    params.material.flexuralStiffness = {1e1_r, 1e1_r};

    _actor = _scene->CreateRodActor(params, ErrorAssert{});
    EXPECT_NE(ecs::Entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }
};

TEST_P(MochiRodActorStraightRodScene, RodActorFreefall) {
  // Simulate with a gravitational acceleration in all three directions (in world space).
  Real3 constexpr kGravityWorld = {1_r, 2_r, 3_r};
  _scene->SetGravity(kGravityWorld);

  // Need implicit midpoint for exact free-falling trajectory.
  auto solverParams = _scene->GetSolverParams();
  solverParams.integrationMethod = IntegrationMethod::SymplecticDIRK12;
  _scene->SetSolverParams(solverParams, ErrorAssert{});
  if (MOCHI_USE_DOUBLE_PRECISION) {
    UseOneCGIteration(_scene);
  }

  _actor->RegisterQuery(QueryType::VisualNodePositions, ErrorAssert{});

  real constexpr kTimeInterval = 4_r;
  int constexpr kNumSteps = 16;
  real constexpr kTimeStep = kTimeInterval / (real)kNumSteps;
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kTimeStep);
  }

  // Expected displacement in world space
  Real3 const expectedDisplacementWorld = 0.5_r * kGravityWorld * kTimeInterval * kTimeInterval;
  // Transform to local space for comparison with DoF values (which are in local coords)
  Real3 const expectedDisplacementLocal =
      _worldFromLocal.TransformDirectionInverse(expectedDisplacementWorld);

  int const numDofs = _actor->GetNumDofs();
  EXPECT_TRUE(numDofs % 4 == 0);
  DynamicArray<real> const dofValues =
      test::GetDofValuesRelativeToInitialFrame(*_actor, _worldFromLocal, fem::kNumRodFields);

  real constexpr kTolerance = MOCHI_USE_DOUBLE_PRECISION ? 1e-8_r : 1e-3_r;

  // Check the first 3 DoFs (displacement) for each node
  for (int i = 0; i < numDofs; i += 4) {
    // The result should be exact up to algebraic solver tolerances (and floating point rounding
    // errors). The truncation error from time integration should be zero in freefall with implicit
    // midpoint.
    for (int j = 0; j < 3; ++j) {
      EXPECT_NEAR_RTOL(expectedDisplacementLocal[j], dofValues[i + j], kTolerance);
    }
  }

  // Visual mesh positions should translate by the same freefall displacement
  auto visPositions = _actor->GetVisualMeshNodePositionsLocal(ErrorAssert{});
  ASSERT_EQ(isize(visPositions), 3 * isize(_visNodePositions));
  TransformRT const initialFromCurrent = test::GetInitialFromCurrentLocal(*_actor, _worldFromLocal);
  auto const visPositionsCurrent = Unflatten<Real3 const>(visPositions);
  for (int i = 0; i < isize(_visNodePositions); ++i) {
    Real3 const expected = _visNodePositions[i] + expectedDisplacementLocal;
    Real3 const actual = initialFromCurrent.TransformPoint(visPositionsCurrent[i]);
    for (int d = 0; d < 3; ++d) {
      EXPECT_NEAR_RTOL(expected[d], actual[d], kTolerance)
          << "Visual node " << i << " component " << d;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    WorldFromLocalTransform,
    MochiRodActorStraightRodScene,
    ::testing::ValuesIn(GetRodTransformTestCases()),
    [](::testing::TestParamInfo<RodTransformParam> const& info) { return info.param.name; });

class MochiRodActorAxialStretchScene : public test::MochiSceneTestBase,
                                       public ::testing::WithParamInterface<RodTransformParam> {
 protected:
  Actor* _actor = nullptr;
  TransformRT _worldFromLocal = {};

 public:
  static real constexpr kLength = 2_r;
  static int constexpr kNumNodes = 9;
  static real constexpr kAxialStiffness = 1e3_r;
  static real constexpr kLinearDensity = 1_r;
  // Large enough that FP32 rounding of the strain changes the implied force by well under
  // kTightTolerance, and small enough that the small-strain estimate stays within kLooseTolerance.
  static real constexpr kForce = 5_r;
  // Approximate asserts
  static real constexpr kLooseTolerance = 1e-2_r;
  // Exact asserts
  static real constexpr kTightTolerance = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1.2e-4_r;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();

    _worldFromLocal = GetParam().worldFromLocal;
    auto& reg = GetRegistry();

    // Create a straight rod along the x-axis
    DynamicArray<Real3> nodes;
    nodes.reserve(kNumNodes);
    for (int i = 0; i < kNumNodes; ++i) {
      real t = static_cast<real>(i) / static_cast<real>(kNumNodes - 1);
      nodes.push_back(Real3{t * kLength, 0_r, 0_r});
    }

    // Define element frame axes
    DynamicArray<Real3> elementFrameAxes;
    elementFrameAxes.reserve(kNumNodes - 1);
    for (int i = 0; i < kNumNodes - 1; ++i) {
      elementFrameAxes.push_back(Real3{0_r, 1_r, 0_r});
    }

    ShapeHandle shape = CreatePolylineShape(
        _scene->GetContext(), nodes, elementFrameAxes, /*isClosedLoop=*/false, ErrorAssert{});

    RodActorParams params;
    params.worldFromLocal = _worldFromLocal;
    params.shape = shape;
    params.material.linearDensity = kLinearDensity;
    params.material.axialStiffness = kAxialStiffness;
    params.material.torsionalStiffness = 1e3_r;
    params.material.flexuralStiffness = {1e3_r, 1e3_r};
    // The exact stretch check is specific to plain StVK, though the barrier is inactive in tension.
    params.material.axialCollapseBarrierScale = 0_r;

    _actor = _scene->CreateRodActor(params, ErrorAssert{});
    EXPECT_NE(ecs::Entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }

  void TearDown() override {
    _scene->DestroyActor(_actor);
    test::MochiSceneTestBase::TearDown();
  }
};

TEST_P(MochiRodActorAxialStretchScene, RodActorAxialStretch) {
  // No gravity for this test
  _scene->SetGravity({0_r, 0_r, 0_r});

  // Fix the position of the first node, and the rotation of the first element to remove the rigid
  // spinning mode. The first node is at local position (0, 0, 0).
  PinRodNode(_scene, _actor, 0, _worldFromLocal.GetTranslation());
  FixRodElementRotation(_scene, _actor, 0);

  // Apply axial force on the last node in the local +x direction (transformed to world)
  // The force DoF API takes forces on rod displacement DoFs in world coordinates
  Real3 const forceLocalDir = Normalize(Real3{1_r, 0_r, 0_r});
  Real3 const forceWorldDir = _worldFromLocal.TransformDirection(forceLocalDir);

  DynamicArray<int> forceDofs;
  DynamicArray<real> forceValues;
  int const lastNodeIndex = kNumNodes - 1;
  for (int dof = 0; dof < 3; ++dof) {
    forceDofs.push_back(4 * lastNodeIndex + dof);
    forceValues.push_back(kForce * forceWorldDir[dof]);
  }
  _actor->SetExternalForcesOnDofs(forceDofs, forceValues, ErrorAssert{});

  if (MOCHI_USE_DOUBLE_PRECISION) {
    UseOneCGIteration(_scene);
  }

  // Take a small step first to avoid a singular DResidual to machine precision if using a large
  // step first.
  real constexpr kDummyTimeStep = 1e-2_r;
  _scene->Step(kDummyTimeStep);

  // Take large backward Euler steps to reach static equilibrium quickly
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  real constexpr kTimeInterval = 1e8_r;
  int constexpr kNumSteps = 10;
  real constexpr kTimeStep = kTimeInterval / (real)kNumSteps;
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kTimeStep);
  }

  // Check the axial displacement at the end
  auto const displacements = test::GetDofValues(*_actor);

  // Get the displacement of the last node relative to the first node in local coordinates, which
  // excludes the compliance of the constraint on the first node. Recentering only translates the
  // local frame, so differences of displacements need no conversion to the initial frame, which
  // would round them to the resolution of node positions.
  Real3 const lastNodeDisplacementLocal{
      displacements[4 * lastNodeIndex + 0] - displacements[0],
      displacements[4 * lastNodeIndex + 1] - displacements[1],
      displacements[4 * lastNodeIndex + 2] - displacements[2]};

  // The displacement direction should match the local x-axis (rod axis)
  // Project the displacement onto the local x-axis to get the axial displacement
  real const actualDisplacement = lastNodeDisplacementLocal[0];

  // The transverse displacement should be negligible (rod only stretches axially)
  real const transverseDisplacement =
      Sqrt(Sqr(lastNodeDisplacementLocal[1]) + Sqr(lastNodeDisplacementLocal[2]));
  EXPECT_NEAR(0_r, transverseDisplacement, kLooseTolerance * Abs(actualDisplacement));

  // Expected axial displacement in the small-strain limit: delta = F * L / (E * A) where E*A is the
  // axial stiffness Note: This formula is not exact for large deformations, due to the use of the
  // Green--Lagrange strain, but it accurate in the small-strain limit. The approximate nature of
  // this assert is why the "loose" tolerance is used.
  real constexpr kExpectedDisplacement = kForce * kLength / kAxialStiffness;

  EXPECT_NEAR(
      kExpectedDisplacement, actualDisplacement, kLooseTolerance * Abs(kExpectedDisplacement));

  // Stretch should satisfy this exactly for the Green--Lagrange-strain-based St. Venant--Kirchhoff
  // constitutive model, so it uses the "tight" tolerance. The Green--Lagrange strain
  // (stretchRatio² - 1) / 2 is expanded in the engineering strain to avoid cancellation.
  real const engineeringStrain = actualDisplacement / kLength;
  real const stretchRatio = 1_r + engineeringStrain;
  real const glStrain = engineeringStrain * (1_r + 0.5_r * engineeringStrain);
  EXPECT_NEAR(kForce, kAxialStiffness * glStrain * stretchRatio, kTightTolerance * Abs(kForce));
}

INSTANTIATE_TEST_SUITE_P(
    WorldFromLocalTransform,
    MochiRodActorAxialStretchScene,
    ::testing::ValuesIn(GetRodTransformTestCases()),
    [](::testing::TestParamInfo<RodTransformParam> const& info) { return info.param.name; });

class MochiRodActorTorsionScene : public test::MochiSceneTestBase,
                                  public ::testing::WithParamInterface<RodTransformParam> {
 protected:
  Actor* _actor = nullptr;
  TransformRT _worldFromLocal = {};

 public:
  static real constexpr kLength = 2_r;
  static int constexpr kNumNodes = 128;
  static real constexpr kTorsionalStiffness = 1e3_r;
  static real constexpr kLinearDensity = 1_r;
  static real constexpr kTorque = 10_r;
  // Note: There is some discretization error here, due to the nonlinear preasymptotic torsional
  // stiffness penalizing large jumps in twist between elements, so the tolerance should be well
  // above what would be used for a patch test.
  static real constexpr kTolerance = 1e-3_r;

  static int constexpr kNumElements = kNumNodes - 1;
  static real constexpr kElementLength = kLength / kNumElements;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();

    _worldFromLocal = GetParam().worldFromLocal;
    auto& reg = GetRegistry();

    // Create a straight rod along the x-axis
    DynamicArray<Real3> nodes;
    nodes.reserve(kNumNodes);
    for (int i = 0; i < kNumNodes; ++i) {
      real t = static_cast<real>(i) / static_cast<real>(kNumElements);
      nodes.push_back(Real3{t * kLength, 0_r, 0_r});
    }

    // Define element frame axes
    DynamicArray<Real3> elementFrameAxes;
    elementFrameAxes.reserve(kNumElements);
    for (int i = 0; i < kNumElements; ++i) {
      elementFrameAxes.push_back(Real3{0_r, 1_r, 0_r});
    }

    ShapeHandle shape = CreatePolylineShape(
        _scene->GetContext(), nodes, elementFrameAxes, /*isClosedLoop=*/false, ErrorAssert{});

    RodActorParams params;
    params.worldFromLocal = _worldFromLocal;
    params.shape = shape;
    params.material.linearDensity = kLinearDensity;
    params.material.axialStiffness = 1e3_r;
    params.material.torsionalStiffness = kTorsionalStiffness;
    params.material.flexuralStiffness = {1e3_r, 1e3_r};

    _actor = _scene->CreateRodActor(params, ErrorAssert{});
    EXPECT_NE(ecs::Entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }

  void TearDown() override {
    _scene->DestroyActor(_actor);
    test::MochiSceneTestBase::TearDown();
  }
};

TEST_P(MochiRodActorTorsionScene, RodActorTorsion) {
  // No gravity for this test
  _scene->SetGravity({0_r, 0_r, 0_r});

  // Fix the rotation of the first element, and the end positions of the rod to remove rotational
  // rigid body modes. For pure torsion, the centerline doesn't deform, so the position constraints
  // don't affect the physics.
  FixRodElementRotation(_scene, _actor, 0);
  PinRodNode(_scene, _actor, 0, _worldFromLocal.TransformPoint(Real3{0_r, 0_r, 0_r}));
  PinRodNode(
      _scene, _actor, kNumNodes - 1, _worldFromLocal.TransformPoint(Real3{kLength, 0_r, 0_r}));

  // Apply torque to the last element's twist DoF (grouped with the second-to-last node)
  DynamicArray<int> forceDofs;
  DynamicArray<real> forceValues;
  int const secondToLastNodeIndex = kNumNodes - 2;
  forceDofs.push_back(4 * secondToLastNodeIndex + 3); // twist DoF
  forceValues.push_back(kTorque);
  _actor->SetExternalForcesOnDofs(forceDofs, forceValues, ErrorAssert{});

  if (MOCHI_USE_DOUBLE_PRECISION) {
    UseOneCGIteration(_scene);
  }

  // Take large backward Euler steps to reach static equilibrium quickly
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  real constexpr kTimeInterval = 1e8_r;
  int constexpr kNumSteps = 10;
  real constexpr kTimeStep = kTimeInterval / (real)kNumSteps;
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kTimeStep);
  }

  // Get the element frame axes to check the twist distribution
  auto& reg = GetRegistry();
  auto entity = mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{});
  auto const& currPose = reg.get<CRodPose<TimeStep::Current>>(entity);

  // Expected total twist angle: theta = M * L / (G * J) where G*J is the torsional stiffness
  real constexpr kExpectedTotalTwist = kTorque * kLength / kTorsionalStiffness;

  // The twist should be distributed linearly over the rod length
  // For each element, compute the angle between the element frame axis and the reference frame
  // axis
  for (int i = 0; i < kNumElements; ++i) {
    // Position along the rod (at element center)
    real const positionAlongRod = (static_cast<real>(i) + 0.5_r) * kElementLength;

    // Expected twist angle at this position (linear distribution)
    real const expectedTwistAtPosition = kExpectedTotalTwist * positionAlongRod / kLength;

    // The frame axis is rotated from the reference axis by the twist angle
    // Reference axis is [0, 1, 0], rotated about the x-axis (rod axis)
    Real3 const expectedAxis = {0_r, Cos(expectedTwistAtPosition), Sin(expectedTwistAtPosition)};

    // Check that the element frame axis matches the expected axis
    Real3 const actualAxis = currPose.value.frameAxes[i];
    for (int j = 0; j < 3; ++j) {
      EXPECT_NEAR_RTOL(expectedAxis[j], actualAxis[j], kTolerance);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    WorldFromLocalTransform,
    MochiRodActorTorsionScene,
    ::testing::ValuesIn(GetRodTransformTestCases()),
    [](::testing::TestParamInfo<RodTransformParam> const& info) { return info.param.name; });

// Combined parameter struct for cantilever tests: gravity direction + world-from-local transform
struct CantileverTestParam {
  int gravityAxis; // 1 for y-axis, 2 for z-axis
  TransformRT worldFromLocal;
  std::string name;
};

// Returns a set of test parameters combining gravity directions and transforms
inline DynamicArray<CantileverTestParam> GetCantileverTestCases() {
  DynamicArray<CantileverTestParam> params;

  DynamicArray<std::pair<int, std::string>> gravityDirs = {{1, "GravY"}, {2, "GravZ"}};

  DynamicArray<RodTransformParam> transforms = GetRodTransformTestCases();

  for (auto const& [axis, axisName] : gravityDirs) {
    for (auto const& tx : transforms) {
      params.push_back({axis, tx.worldFromLocal, axisName + "_" + tx.name});
    }
  }

  return params;
}

class MochiRodActorCantileverScene : public test::MochiSceneTestBase,
                                     public ::testing::WithParamInterface<CantileverTestParam> {
 protected:
  Actor* _actor = nullptr;
  TransformRT _worldFromLocal = {};

 public:
  static real constexpr kLength = 1_r; // Axial length in x-direction
  static real constexpr kWidth = 2e-2_r; // Cross-section width in y-direction
  static real constexpr kHeight = 1e-2_r; // Cross-section height in z-direction
  static int constexpr kNumElements = 64;
  static int constexpr kNumNodes = kNumElements + 1;
  static real constexpr kShearModulus = 1e5_r;
  static real constexpr kYoungsModulus = 1e5_r;
  static real constexpr kDensity = 1e0_r;
  static real constexpr kGravity = 1e0_r;
  // Asserts are based on a solution from linearized beam theory, so they are not expected to be
  // exact for the nonlinear formulation, but this test can still detect significant errors in the
  // bending formulation.
  static real constexpr kTolerance = 5e-2_r;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();

    _worldFromLocal = GetParam().worldFromLocal;
    auto& reg = GetRegistry();

    // Create a straight rod along the x-axis
    DynamicArray<Real3> nodes;
    DynamicArray<Real3> frameAxes;
    nodes.reserve(kNumNodes);
    frameAxes.reserve(kNumElements);

    for (int i = 0; i < kNumNodes; ++i) {
      real t = static_cast<real>(i) / static_cast<real>(kNumElements);
      nodes.push_back(Real3{t * kLength, 0_r, 0_r});
      if (i < kNumNodes - 1) {
        frameAxes.push_back(Real3{0_r, 1_r, 0_r});
      }
    }

    ShapeHandle shape = CreatePolylineShape(
        _scene->GetContext(), nodes, frameAxes, /*isClosedLoop=*/false, ErrorAssert{});

    RodActorParams params;
    params.worldFromLocal = _worldFromLocal;
    params.shape = shape;

    real const area = kWidth * kHeight;
    params.material.linearDensity = kDensity * area;
    params.material.axialStiffness = area * kYoungsModulus;

    // For a rectangular cross section, the second moment of area is:
    // I_y = (width * height^3) / 12 (bending about y-axis, deflection in z-direction)
    // I_z = (height * width^3) / 12 (bending about z-axis, deflection in y-direction)
    real const Iy = (kWidth * Pow(kHeight, 3)) / 12_r;
    real const Iz = (kHeight * Pow(kWidth, 3)) / 12_r;
    params.material.flexuralStiffness = kYoungsModulus * Real2{Iy, Iz};

    // This is not correct for a rectangular cross section (which in general has no closed-form
    // expression, requiring a solution of the Prandtl stress function), but the torsion constant is
    // not important for verifying pure bending.
    real const torsionConstant = 1e-8_r;
    params.material.torsionalStiffness = kShearModulus * torsionConstant;

    _actor = _scene->CreateRodActor(params, ErrorAssert{});
    EXPECT_NE(ecs::Entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }

  void TearDown() override {
    _scene->DestroyActor(_actor);
    test::MochiSceneTestBase::TearDown();
  }
};

TEST_P(MochiRodActorCantileverScene, RodActorCantileverBending) {
  CantileverTestParam const param = GetParam();

  // Define the gravity direction in local coordinates
  Real3 gravityDirLocal{0_r, 0_r, 0_r};
  gravityDirLocal[param.gravityAxis] = -1_r;

  // Transform to world coordinates for setting the scene gravity
  Real3 const gravityWorld = _worldFromLocal.TransformDirection(gravityDirLocal) * kGravity;
  _scene->SetGravity(gravityWorld);

  // Cantilever support: fix the position of the first node and the rotation of the first element
  PinRodNode(_scene, _actor, 0, _worldFromLocal.GetTranslation());
  FixRodElementRotation(_scene, _actor, 0);

  // Increase number of non-linear iterations for accurate static solution.
  auto solverParams = _scene->GetSolverParams();
  solverParams.nonLinearSolver.maxIter = 8;
  _scene->SetSolverParams(solverParams, ErrorAssert{});
  if (MOCHI_USE_DOUBLE_PRECISION) {
    UseOneCGIteration(_scene);
  }

  // Take large backward Euler steps to reach static equilibrium quickly
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  real constexpr kTimeInterval = 1e6_r;
  int constexpr kNumSteps = 16;
  real constexpr kTimeStep = kTimeInterval / (real)kNumSteps;
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kTimeStep);
  }

  // Get the DoF values to check the tip deflection
  DynamicArray<real> const dofValues =
      test::GetDofValuesRelativeToInitialFrame(*_actor, _worldFromLocal, fem::kNumRodFields);

  // For a cantilever beam under uniform load (self-weight), the tip deflection from linearized beam
  // theory is: delta = (w * L^4) / (8 * E * I) where w is the load per unit length, L is the
  // length, E is Young's modulus, and I is the second moment of area.
  real const w = kDensity * kWidth * kHeight * kGravity;

  // Choose correct area moment of inertia for analytical solution based on gravity axis.
  real const Iz = (kHeight * Pow(kWidth, 3)) / 12_r;
  real const Iy = (kWidth * Pow(kHeight, 3)) / 12_r;
  real const IAxis = param.gravityAxis == 1 ? Iz : Iy;
  real const expectedTipDeflection = (w * Pow(kLength, 4)) / (8_r * kYoungsModulus * IAxis);

  // Get tip deflection in local coordinates
  // DoF values are in local coordinates, so the deflection direction corresponds to the gravity
  // axis
  int const lastNodeIndex = kNumNodes - 1;
  real const actualTipDeflection = dofValues[4 * lastNodeIndex + param.gravityAxis];

  EXPECT_NEAR(-expectedTipDeflection, actualTipDeflection, kTolerance * Abs(expectedTipDeflection));
}

INSTANTIATE_TEST_SUITE_P(
    GravityAndTransform,
    MochiRodActorCantileverScene,
    ::testing::ValuesIn(GetCantileverTestCases()),
    [](::testing::TestParamInfo<CantileverTestParam> const& info) { return info.param.name; });

TEST(RodApplyLieDeltaToPose, ZeroDeltaPreservesPose) {
  // Exercise a full batch and a scalar tail with non-axis-aligned edges.
  DynamicArray<Real3> const meshNodes = {
      {0_r, 0_r, 0_r},
      {0.1_r, 0.2_r, 0.3_r},
      {0.3_r, 0.1_r, 0.4_r},
      {0.4_r, 0.2_r, 0.3_r},
      {0.5_r, 0.3_r, 0.1_r},
      {0.6_r, 0.1_r, 0.2_r}};
  int const numNodes = isize(meshNodes);
  int const numElements = numNodes - 1;
  int const numDofs = numNodes * fem::kNumRodFields;

  ColumnVector<real> refDisp = ColumnVector<real>::Zero(numDofs);
  DynamicArray<Real3> refAxes(numElements);
  for (int i = 0; i < numElements; ++i) {
    refAxes[i] = Normalize(Cross(meshNodes[i + 1] - meshNodes[i], Real3{0_r, 0_r, 1_r}));
  }

  // Zero delta.
  ColumnVector<real> dofDelta = ColumnVector<real>::Zero(numDofs);

  // Output buffers.
  ColumnVector<real> outDisp(numDofs);
  DynamicArray<Real3> outAxes(numElements);

  rod::ApplyLieDeltaToPose(
      MakeConstSpan(meshNodes),
      refDisp,
      MakeConstSpan(refAxes),
      dofDelta,
      outDisp,
      MakeSpan(outAxes));

  EXPECT_SPAN_EQ(refDisp, outDisp);
  EXPECT_EQ(refAxes, outAxes);
}

TEST(RodApplyLieDeltaToPose, BatchesAndTailMatchIndividualElements) {
  // The first batch uses small twists, the second includes larger ones. The last two
  // elements, including the closing edge, use the scalar path. The reference twists are
  // exact in binary, so the twist DoF difference equals the increment. The elements are a few
  // millimeters long, with positions and displacements of 16 m, where edges between displaced
  // positions would be rounded. The expected axes come from the same rod with positions close to
  // the origin.
  constexpr int kCount = 10;
  constexpr real kSpacing = 1_r / 1024_r;
  DynamicArray<Real3> localNodes(kCount);
  DynamicArray<Real3> nodes(kCount);
  DynamicArray<Real3> axes(kCount);
  DynamicArray<Real3> outAxes(kCount);
  ColumnVector<real> ref = ColumnVector<real>::Zero(kCount * fem::kNumRodFields);
  ColumnVector<real> delta = ref;
  ColumnVector<real> out(isize(ref));
  for (int i = 0; i < kCount; ++i) {
    localNodes[i] = kSpacing * Real3{0.3_r * real(i), Sqr(real(i)), 0_r};
    nodes[i] = localNodes[i] + Real3{0_r, 0_r, 16_r};
    axes[i] = Real3{0_r, 0.125_r * real(i), 1_r};
    ref[i * fem::kNumRodFields] = 16_r;
    ref[i * fem::kNumRodFields + 2] = kSpacing * 0.3_r * real(i);
    ref[i * fem::kNumRodFields + fem::kRodThetaDofOffset] = real(i);
    delta[i * fem::kNumRodFields + 2] = kSpacing * 0.1_r * Sqr(real(i));
    delta[i * fem::kNumRodFields + fem::kRodThetaDofOffset] = 0.125_r * (i - 2);
  }

  rod::ApplyLieDeltaToPose(nodes, ref, axes, delta, out, outAxes);
  DynamicArray<Real3> transported(kCount);
  rod::TransportRodFrameAxes(nodes, ref, out, axes, transported);

  for (int i = 0; i < kCount; ++i) {
    real const twist = delta[i * fem::kNumRodFields + fem::kRodThetaDofOffset];
    Real3 const expected =
        rod::TransportRodElementFrameAxis(localNodes, ref, out, axes[i], twist, i);
    EXPECT_LT(Norm(outAxes[i] - expected), 16_r * std::numeric_limits<real>::epsilon());
    EXPECT_LT(Norm(transported[i] - expected), 16_r * std::numeric_limits<real>::epsilon());
  }
}

TEST(RodApplyLieDeltaToPose, PureTwistRotatesAxes) {
  // A 2-node rod along the x-axis: nodes at (0,0,0), (1,0,0).
  DynamicArray<Real3> meshNodes = {{0_r, 0_r, 0_r}, {1_r, 0_r, 0_r}};
  int const numNodes = isize(meshNodes);
  int const numElements = numNodes - 1;
  int const numDofs = numNodes * fem::kNumRodFields;

  ColumnVector<real> refDisp = ColumnVector<real>::Zero(numDofs);
  DynamicArray<Real3> refAxes(numElements, Real3{0_r, 1_r, 0_r});

  // Apply a pi/2 twist at the first node (twist DOF index = 3).
  ColumnVector<real> dofDelta = ColumnVector<real>::Zero(numDofs);
  real const twist = kPI / 2_r;
  dofDelta[3] = twist;

  ColumnVector<real> outDisp(numDofs);
  DynamicArray<Real3> outAxes(numElements);

  rod::ApplyLieDeltaToPose(
      MakeConstSpan(meshNodes),
      refDisp,
      MakeConstSpan(refAxes),
      dofDelta,
      outDisp,
      MakeSpan(outAxes));

  // Displacements should equal the delta (pure additive for displacement DOFs).
  for (int i = 0; i < numDofs; ++i) {
    EXPECT_NEAR(dofDelta[i], outDisp[i], kDefaultNearEqualEpsilon<real>);
  }

  // The tangent is along x-axis and doesn't change (no translational displacement).
  // The twist rotates the frame axis (y-axis) by pi/2 about the x-axis → z-axis.
  real const tol = 1e-5_r;
  EXPECT_NEAR(0_r, outAxes[0][0], tol);
  EXPECT_NEAR(0_r, outAxes[0][1], tol);
  EXPECT_NEAR(1_r, outAxes[0][2], tol);
}

TEST(RodApplyLieDeltaToPose, TranslationalDisplacementTransportsAxes) {
  // A 2-node rod along the x-axis: nodes at (0,0,0), (1,0,0).
  DynamicArray<Real3> meshNodes = {{0_r, 0_r, 0_r}, {1_r, 0_r, 0_r}};
  int const numNodes = isize(meshNodes);
  int const numElements = numNodes - 1;
  int const numDofs = numNodes * fem::kNumRodFields;

  ColumnVector<real> refDisp = ColumnVector<real>::Zero(numDofs);
  DynamicArray<Real3> refAxes(numElements, Real3{0_r, 1_r, 0_r});

  // Apply a translational displacement that rotates the tangent into the x-z plane.
  // Move the second node upward in z, so the new tangent is in the x-z plane.
  ColumnVector<real> dofDelta = ColumnVector<real>::Zero(numDofs);
  dofDelta[fem::kNumRodFields + 2] = 1_r; // z-displacement of node 1

  ColumnVector<real> outDisp(numDofs);
  DynamicArray<Real3> outAxes(numElements);

  rod::ApplyLieDeltaToPose(
      MakeConstSpan(meshNodes),
      refDisp,
      MakeConstSpan(refAxes),
      dofDelta,
      outDisp,
      MakeSpan(outAxes));

  // The frame axis should be parallel-transported to the new tangent direction.
  // Since the tangent rotated within the x-z plane, and the frame axis was along y,
  // the transported axis should remain along y (orthogonal to the rotation plane).
  real const tol = 1e-5_r;
  EXPECT_NEAR(0_r, outAxes[0][0], tol);
  EXPECT_NEAR(1_r, outAxes[0][1], tol);
  EXPECT_NEAR(0_r, outAxes[0][2], tol);

  // The output axis should be orthogonal to the new tangent.
  Real3 const newTangent =
      Normalize(Real3{1_r, 0_r, 1_r}); // (1,0,0) + delta(0,0,1) for node1, node0 unchanged
  real const dotProduct = Dot(outAxes[0], newTangent);
  EXPECT_NEAR(0_r, dotProduct, tol);
}

// ============================================================================
// Rotational inertia test
// ============================================================================

// Tests rod rotational inertia with a multi-step integrator (BDF3).
// A single-element rod spins freely about its axis. The test verifies that angular momentum is
// conserved and the frame axis rotates as expected. Multi-step integrators are non-trivial for rods
// because twist recentering must preserve differences between previous step values; if done
// incorrectly, the rotational inertia term would be scrambled and this test would fail.
class MochiRodRotationalInertiaTest : public test::MochiSceneTestBase {
 protected:
  Actor* _actor = nullptr;

 public:
  static real constexpr kLength = 1_r;
  static int constexpr kNumNodes = 2;
  static int constexpr kNumElements = kNumNodes - 1;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();

    auto& reg = GetRegistry();

    // Create a single-element rod along the x-axis.
    DynamicArray<Real3> nodes;
    nodes.push_back(Real3{0_r, 0_r, 0_r});
    nodes.push_back(Real3{kLength, 0_r, 0_r});

    DynamicArray<Real3> frameAxes;
    frameAxes.push_back(Real3{0_r, 1_r, 0_r});

    ShapeHandle shape = CreatePolylineShape(
        _scene->GetContext(), nodes, frameAxes, /*isClosedLoop=*/false, ErrorAssert{});

    RodActorParams params;
    params.shape = shape;
    // Use default material parameters, except for a unit rotational inertia.
    params.material.linearRotationalInertia = 1_r;

    _actor = _scene->CreateRodActor(params, ErrorAssert{});
    EXPECT_NE(ecs::Entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }

  void TearDown() override {
    _scene->DestroyActor(_actor);
    test::MochiSceneTestBase::TearDown();
  }
};

TEST_F(MochiRodRotationalInertiaTest, GetSetNodeVelocitiesLocal) {
  // Each node has a translational velocity and a twist rate.
  ColumnVector<real> velocities(kNumNodes * fem::kNumRodFields);
  velocities.SetRandom(123);
  _actor->SetNodeVelocitiesLocal(velocities, ErrorAssert{});
  EXPECT_SPAN_EQ(_actor->GetNodeVelocitiesLocal(ErrorAssert{}), MakeConstSpan(velocities));
}

TEST_F(MochiRodRotationalInertiaTest, RecenteringSkipsRoundingNoiseFarFromOrigin) {
  _actor->SetRootTransform(TransformRT{Real3{1000_r, 0_r, 0_r}}, test::ExpectOK{});
  test::ExpectRecenteringSkipsRoundingNoise(
      _scene, _actor, fem::kNumRodFields, {}, [&](real speed) {
        ColumnVector<real> velocities(kNumNodes * fem::kNumRodFields);
        velocities.SetZero();
        for (int i = 0; i < kNumNodes; ++i) {
          velocities[i * fem::kNumRodFields + 1] = speed;
        }
        _actor->SetNodeVelocitiesLocal(velocities, test::ExpectOK{});
      });
}

TEST_F(MochiRodRotationalInertiaTest, FreeSpinningRodWithBDF3) {
  // No gravity.
  _scene->SetGravity({0_r, 0_r, 0_r});

  // No boundary conditions - let the rod spin freely.

  // Use BDF3 integrator (multi-step) - this is the non-trivial case for recentering.
  SolverParams solverParams = _scene->GetSolverParams();
  solverParams.integrationMethod = IntegrationMethod::BDF3;
  _scene->SetSolverParams(solverParams, ErrorAssert{});

  // Apply initial twist rate using SetNodeVelocitiesLocal.
  // For rod actors: 4 values per node — (vx, vy, vz) in [m/s] plus a twist rate [rad/s].
  real constexpr kInitialTwistRate = 2_r; // rad/s
  DynamicArray<real> initialVelocities(kNumNodes * 4, 0_r);
  for (int node = 0; node < kNumNodes; ++node) {
    initialVelocities[node * 4 + 3] = kInitialTwistRate;
  }
  _actor->SetNodeVelocitiesLocal(MakeConstSpan(initialVelocities), ErrorAssert{});

  // Simulate for multiple time steps.
  // BDF3 needs 3 previous steps, so we need at least 4 steps to exercise the full BDF3 logic.
  real constexpr kTimeStep = 0.1_r;
  int constexpr kNumSteps = 10;
  real constexpr kTotalTime = kTimeStep * kNumSteps;

  // Expected total twist angle from conservation of angular momentum.
  real constexpr kExpectedTotalTwist = kInitialTwistRate * kTotalTime;

  auto& reg = GetRegistry();
  auto entity = mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{});

  real maxTwistDoF = 0_r;
  for (int step = 0; step < kNumSteps; ++step) {
    _scene->Step(kTimeStep);

    // After each step, verify that the current twist DoFs stay bounded (recentered).
    // Without recentering, the twist DoFs would grow unboundedly as the rod spins.
    // With recentering, they should stay near one time step's worth of rotation at most.
    auto const& currPose = reg.get<CRodPose<TimeStep::Current>>(entity);
    for (int node = 0; node < kNumNodes; ++node) {
      real const currentTwist = Abs(currPose.value.displacements[node * 4 + 3]);
      maxTwistDoF = Max(maxTwistDoF, currentTwist);

      // The twist DoF should be bounded (not accumulating indefinitely).
      real const twistBound = 3_r * kInitialTwistRate * kTimeStep;
      EXPECT_LT(currentTwist, twistBound)
          << "At step " << step + 1 << ", node " << node
          << ": twist DoF should be recentered, but has large value: " << currentTwist
          << " (bound: " << twistBound << ")";
    }
  }

  // Verify the frame axis has rotated by approximately the expected total angle.
  auto const& currPose = reg.get<CRodPose<TimeStep::Current>>(entity);
  Real3 const actualAxis = currPose.value.frameAxes[0];

  // The frame axis started as [0, 1, 0] and should rotate about the x-axis by expectedTotalTwist.
  Real3 const expectedAxis = {0_r, Cos(kExpectedTotalTwist), Sin(kExpectedTotalTwist)};

  // Use looser tolerance due to time integration errors and torsional stiffness.
  real constexpr kAxisTolerance = MOCHI_USE_DOUBLE_PRECISION ? 5e-2_r : 1e-1_r;
  for (int j = 0; j < 3; ++j) {
    EXPECT_NEAR(expectedAxis[j], actualAxis[j], kAxisTolerance)
        << "Frame axis component " << j << " mismatch after " << kNumSteps << " steps. "
        << "Expected total twist: " << kExpectedTotalTwist << " rad";
  }

  // Verify twist DoFs stayed small throughout (implicitly tests recentering).
  EXPECT_LT(maxTwistDoF, kExpectedTotalTwist / 2_r)
      << "Twist DoFs should stay bounded (recentered), not accumulate to total rotation. "
      << "Max twist DoF: " << maxTwistDoF << ", Expected total twist: " << kExpectedTotalTwist;
}

TEST_F(MochiRodRotationalInertiaTest, SetZeroDisplacementsAndVelocitiesRestoresRestPose) {
  _scene->SetGravity({0_r, 0_r, 0_r});
  SolverParams solverParams = _scene->GetSolverParams();
  solverParams.integrationMethod = IntegrationMethod::BDF3;
  _scene->SetSolverParams(solverParams, ErrorAssert{});

  // Swing and twist the rod for long enough to fill the BDF3 history.
  DynamicArray<real> const velocities = {0_r, 0_r, 0_r, 2_r, 0_r, 1_r, 0_r, 0_r};
  _actor->SetNodeVelocitiesLocal(MakeConstSpan(velocities), ErrorAssert{});
  real constexpr kTimeStep = 0.1_r;
  for (int step = 0; step < 4; ++step) {
    _scene->Step(kTimeStep);
  }

  // The reset returns the rod to its rest pose, where it stays.
  _actor->SetZeroDisplacementsAndVelocities(test::ExpectOK{});
  _scene->Step(kTimeStep);
  EXPECT_TRUE(
      test::NearEqualSpan(DynamicArray<real>(4 * kNumNodes, 0_r), test::GetDofValues(*_actor)));
  auto& reg = GetRegistry();
  auto const entity = mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{});
  EXPECT_NEAR_EQ(
      (Real3{0_r, 1_r, 0_r}), reg.get<CRodPose<TimeStep::Current>>(entity).value.frameAxes[0]);
}

// ============================================================================
// AddWeightedDifferences tests for RodPose
// ============================================================================

class RodAddWeightedDifferencesTest : public ::testing::Test {
 protected:
  // Default: 2-node rod along x-axis.
  void SetUp() override {
    SetUpRod(2);
  }

  void SetUpRod(int numNodes) {
    meshNodes_.clear();
    for (int i = 0; i < numNodes; ++i) {
      meshNodes_.push_back(Real3{real(i), 0_r, 0_r});
    }
    numNodes_ = numNodes;
    numElements_ = numNodes - 1;
    numDofs_ = numNodes * fem::kNumRodFields;

    base_.displacements = ColumnVector<real>::Zero(numDofs_);
    base_.frameAxes.clear();
    for (int i = 0; i < numElements_; ++i) {
      base_.frameAxes.push_back(Real3{0_r, 1_r, 0_r});
    }
  }

  RodPose MakePose() const {
    RodPose pose;
    pose.displacements = ColumnVector<real>::Zero(numDofs_);
    pose.frameAxes.clear();
    for (int i = 0; i < numElements_; ++i) {
      pose.frameAxes.push_back(Real3{0_r, 1_r, 0_r});
    }
    return pose;
  }

  void SetFrameAxes(RodPose& pose, Real3 const& axis) const {
    pose.frameAxes.clear();
    for (int i = 0; i < numElements_; ++i) {
      pose.frameAxes.push_back(axis);
    }
  }

  void RunAddWeightedDifferences(
      std::initializer_list<RodPose> poses,
      std::initializer_list<real> coefficients) {
    // Pre-initialize output with correct dimensions (required by AddWeightedDifferences).
    out_.displacements = ColumnVector<real>::Zero(numDofs_);
    out_.frameAxes.clear();
    for (int i = 0; i < numElements_; ++i) {
      out_.frameAxes.push_back(Real3{0_r, 0_r, 0_r});
    }
    DynamicArray<RodPoseContainer> vals;
    for (auto const& pose : poses) {
      vals.push_back(RodPoseContainer(pose));
    }
    DynamicArray<real> coeffs;
    for (auto c : coefficients) {
      coeffs.push_back(c);
    }
    integration::details::AddWeightedDifferences(
        MakeConstSpan(meshNodes_),
        base_,
        MakeConstSpan(vals),
        MakeConstSpan(coeffs),
        Int2{0, isize(coeffs)},
        out_);
  }

  DynamicArray<Real3> meshNodes_;
  int numNodes_ = 0;
  int numElements_ = 0;
  int numDofs_ = 0;
  RodPose base_;
  RodPose out_;
  static constexpr real kTol = 1e-5_r;
};

TEST_F(RodAddWeightedDifferencesTest, ZeroCoefficientsPreservesBase) {
  RodPose pose1 = MakePose();
  pose1.displacements[0] = 0.5_r;
  pose1.displacements[3] = kPI / 4_r;
  SetFrameAxes(pose1, Real3{0_r, 0_r, 1_r});

  RunAddWeightedDifferences({pose1}, {0_r});

  for (int i = 0; i < numDofs_; ++i) {
    EXPECT_NEAR(base_.displacements[i], out_.displacements[i], kTol);
  }
  for (int i = 0; i < numElements_; ++i) {
    EXPECT_NEAR(base_.frameAxes[i][1], out_.frameAxes[i][1], kTol);
  }
}

TEST_F(RodAddWeightedDifferencesTest, UnitCoefficientCopiesPose) {
  RodPose pose1 = MakePose();
  pose1.displacements[3] = kPI / 2_r;
  SetFrameAxes(pose1, Real3{0_r, 0_r, 1_r});

  RunAddWeightedDifferences({pose1}, {1_r});

  EXPECT_NEAR(kPI / 2_r, out_.displacements[3], kTol);
  EXPECT_NEAR(0_r, out_.frameAxes[0][1], kTol);
  EXPECT_NEAR(1_r, out_.frameAxes[0][2], kTol);
}

TEST_F(RodAddWeightedDifferencesTest, HalfCoefficientInterpolatesTwist) {
  RodPose pose1 = MakePose();
  pose1.displacements[3] = kPI / 2_r;
  SetFrameAxes(pose1, Real3{0_r, 0_r, 1_r});

  RunAddWeightedDifferences({pose1}, {0.5_r});

  // Expected twist: 0.5 * (pi/2) = pi/4.
  EXPECT_NEAR(kPI / 4_r, out_.displacements[3], kTol);

  // Expected frame axis: rotated by pi/4 about x-axis from y toward z.
  real const sqrt2Over2 = Sqrt(2_r) / 2_r;
  EXPECT_NEAR(sqrt2Over2, out_.frameAxes[0][1], kTol);
  EXPECT_NEAR(sqrt2Over2, out_.frameAxes[0][2], kTol);
}

TEST_F(RodAddWeightedDifferencesTest, MultipleStagesWeightedCombination) {
  RodPose stage1 = MakePose();
  stage1.displacements[0] = 1_r;

  RodPose stage2 = MakePose();
  stage2.displacements[0] = 2_r;

  RunAddWeightedDifferences({stage1, stage2}, {0.3_r, 0.7_r});

  // Expected: 0 + 0.3*(1-0) + 0.7*(2-0) = 1.7.
  EXPECT_NEAR(1.7_r, out_.displacements[0], kTol);
}

TEST_F(RodAddWeightedDifferencesTest, TranslationalDisplacementTransportsAxes) {
  // Move node 1 up in z, rotating tangent into x-z plane.
  RodPose pose1 = MakePose();
  pose1.displacements[fem::kNumRodFields + 2] = 1_r;

  RunAddWeightedDifferences({pose1}, {1_r});

  // Frame axis remains along y (parallel transport in x-z plane).
  EXPECT_NEAR(0_r, out_.frameAxes[0][0], kTol);
  EXPECT_NEAR(1_r, out_.frameAxes[0][1], kTol);
  EXPECT_NEAR(0_r, out_.frameAxes[0][2], kTol);

  // Verify orthogonality to new tangent.
  Real3 const newTangent = Normalize(Real3{1_r, 0_r, 1_r});
  EXPECT_NEAR(0_r, Dot(out_.frameAxes[0], newTangent), kTol);
}

TEST_F(RodAddWeightedDifferencesTest, CombinedTwistAndTranslation) {
  RodPose pose1 = MakePose();
  pose1.displacements[0] = 0.5_r;
  pose1.displacements[3] = kPI / 2_r;
  SetFrameAxes(pose1, Real3{0_r, 0_r, 1_r});

  RunAddWeightedDifferences({pose1}, {1_r});

  EXPECT_NEAR(0.5_r, out_.displacements[0], kTol);
  EXPECT_NEAR(kPI / 2_r, out_.displacements[3], kTol);
  EXPECT_NEAR(1_r, out_.frameAxes[0][2], kTol);
}

// ============================================================================
// Rod Visual Mesh Tests
// ============================================================================

class MochiRodSurfaceMeshes : public test::MochiSceneTestBase {
 protected:
  // These members are populated by CreateRodShapeWithVisualMesh for use by tests that need to
  // reference the input geometry (e.g., ReferenceConfigQueriesMatchInput, Hdf5RoundTrip).
  static constexpr int kNumNodes = 4;
  DynamicArray<Real3> _rodNodes;
  DynamicArray<Real3> _visNodePositions;
  DynamicArray<Int3> _visTriangles;
  DynamicArray<int> _elementIndices;
  DynamicArray<real> _weights;
  int _weightsPerNode = 1;
  int _numOpenRodNodes = kNumNodes;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
  }

  // Create rod model data with a visual mesh triangle. When periodic, the visual mesh is placed on
  // the closing element to exercise wrapping; otherwise it is placed on an interior element.
  ModelData CreateRodModelWithVisualMesh(bool isClosedLoop = false, bool includeSkinning = true) {
    if (isClosedLoop) {
      _rodNodes = {
          Real3{0_r, 0_r, 0_r},
          Real3{0.75_r, 0_r, 0_r},
          Real3{0.75_r, 0_r, 0.75_r},
          Real3{0_r, 0_r, 0.75_r}};
    } else {
      _rodNodes.clear();
      for (int i = 0; i < _numOpenRodNodes; ++i) {
        _rodNodes.push_back(Real3{0.25_r * static_cast<real>(i), 0_r, 0_r});
      }
    }
    int const numNodes = isize(_rodNodes);
    int const numElements = isClosedLoop ? numNodes : numNodes - 1;
    DynamicArray<Real3> frameAxes(numElements, Real3{0_r, 1_r, 0_r});

    // Use default visual mesh if not already set by the test.
    if (_visNodePositions.empty()) {
      int const visElement = isClosedLoop ? numElements - 1 : 1;
      Int2 const en = {visElement, (visElement + 1) % numNodes};
      Real3 const midpoint = 0.5_r * (_rodNodes[en[0]] + _rodNodes[en[1]]);
      _visNodePositions = {
          midpoint, midpoint + Real3{0_r, 0.1_r, 0_r}, midpoint + Real3{0_r, 0_r, 0.1_r}};
      _visTriangles = {Int3{0, 1, 2}};
      _weightsPerNode = 1;
      _elementIndices = {visElement, visElement, visElement};
      _weights = {1_r, 1_r, 1_r};
    }

    DynamicArray<int> connectivity;
    connectivity.reserve(2 * numElements);
    for (int i = 0; i < numElements; ++i) {
      connectivity.push_back(i);
      connectivity.push_back((i + 1) % numNodes);
    }

    ModelData model;
    model.mesh.emplace();
    model.mesh->nodesPerElement = 2;
    model.mesh->coordinates = DynamicArray<real>{Flatten(MakeConstSpan(_rodNodes))};
    model.mesh->connectivity = std::move(connectivity);
    model.elementFrameAxes = DynamicArray<real>{Flatten(MakeConstSpan(frameAxes))};

    model.visualMesh.emplace();
    model.visualMesh->nodesPerElement = 3;
    model.visualMesh->coordinates = DynamicArray<real>{Flatten(MakeConstSpan(_visNodePositions))};
    model.visualMesh->connectivity = DynamicArray<int>{Flatten(MakeConstSpan(_visTriangles))};
    if (includeSkinning) {
      model.visualMesh->skinning.emplace();
      model.visualMesh->skinning->weightsPerNode = _weightsPerNode;
      model.visualMesh->skinning->indices = _elementIndices;
      model.visualMesh->skinning->weights = _weights;
    }
    return model;
  }

  ShapeHandle CreateRodShapeWithVisualMesh(bool isClosedLoop = false, bool includeSkinning = true) {
    return _scene->GetContext()->CreateModelShape(
        CreateRodModelWithVisualMesh(isClosedLoop, includeSkinning), ErrorAssert{});
  }
  ShapeHandle CreateRodShapeWithContactSkin(
      bool includeVisualMesh = true,
      bool isClosedLoop = false) {
    ModelData model = CreateRodModelWithVisualMesh(isClosedLoop);
    model.contactSkinMesh.emplace();
    model.contactSkinMesh->nodesPerElement = 3;
    model.contactSkinMesh->coordinates =
        DynamicArray<real>{Flatten(MakeConstSpan(_visNodePositions))};
    model.contactSkinMesh->skinning.emplace();
    model.contactSkinMesh->skinning->weightsPerNode = _weightsPerNode;
    model.contactSkinMesh->skinning->indices = _elementIndices;
    model.contactSkinMesh->skinning->weights = _weights;
    Real3 const extraNode = _visNodePositions[0] + Real3{0_r, -0.1_r, 0_r};
    model.contactSkinMesh->coordinates.push_back(extraNode[0]);
    model.contactSkinMesh->coordinates.push_back(extraNode[1]);
    model.contactSkinMesh->coordinates.push_back(extraNode[2]);
    model.contactSkinMesh->connectivity = DynamicArray<int>{0, 1, 2, 0, 2, 3};
    for (int i = 0; i < _weightsPerNode; ++i) {
      model.contactSkinMesh->skinning->indices.push_back(_elementIndices[i]);
      model.contactSkinMesh->skinning->weights.push_back(_weights[i]);
    }
    if (!includeVisualMesh) {
      model.visualMesh = std::nullopt;
    }

    return _scene->GetContext()->CreateModelShape(model, test::ExpectOK{});
  }

  static RodActorParams GetRodActorParams(
      ShapeHandle shape,
      bool useContactSkin = false,
      ActorBoundaryElementType contactSkinElementType = ActorBoundaryElementType::Default) {
    RodActorParams params;
    params.shape = shape;
    params.useContactSkin = useContactSkin;
    params.contactSkinElementType = contactSkinElementType;
    params.material.linearDensity = 1_r;
    params.material.linearRotationalInertia = 1_r;
    params.material.axialStiffness = 1e3_r;
    params.material.torsionalStiffness = 1e1_r;
    params.material.flexuralStiffness = {1e1_r, 1e1_r};
    return params;
  }

  Actor* CreateTestRodActor(
      ShapeHandle shape,
      bool useContactSkin = false,
      ActorBoundaryElementType contactSkinElementType = ActorBoundaryElementType::Default) {
    return _scene->CreateRodActor(
        GetRodActorParams(shape, useContactSkin, contactSkinElementType), ErrorAssert{});
  }

  Actor* CreateTestRodActorWithContactSkin(
      ShapeHandle shape,
      ActorBoundaryElementType contactSkinElementType = ActorBoundaryElementType::Default) {
    return CreateTestRodActor(shape, true, contactSkinElementType);
  }

  // Embeds skin nodes 0 and 2 in element 1 and node 1 in element 2: the skin's first triangle acts
  // on rod nodes 1 to 3, and its second, whose extra node copies node 0 (see
  // CreateRodShapeWithContactSkin), on rod nodes 1 and 2, so its padding repeats DoF 4, not 0.
  void UseTwoElementContactSkin() {
    _visNodePositions = {
        Real3{0.375_r, 0.1_r, 0_r}, Real3{0.625_r, 0_r, 0.1_r}, Real3{0.375_r, 0_r, -0.1_r}};
    _visTriangles = {Int3{0, 1, 2}};
    _weightsPerNode = 1;
    _elementIndices = {1, 2, 1};
    _weights = {1_r, 1_r, 1_r};
  }

  // Embeds each skin node in its own run of 9 elements of a 28-node rod, listed last to first, so
  // that its row holds 40 columns and the elements' first columns sit at 9 of its 10 node starts,
  // and the skin's first triangle acts on all 112 DoFs, more than the 64 columns kept on the stack
  // (kMaxStackColumns in WriteContactSkinCollidingJacobian).
  void UseWideStencilContactSkin() {
    _numOpenRodNodes = 28;
    _visNodePositions = {
        Real3{1_r, 0.1_r, 0_r}, Real3{3.45_r, -0.1_r, 0.1_r}, Real3{5.6_r, 0.05_r, -0.1_r}};
    _visTriangles = {Int3{0, 1, 2}};
    _weightsPerNode = 9;
    _elementIndices.clear();
    _weights.clear();
    for (int node = 0; node < 3; ++node) {
      for (int e = 8; e >= 0; --e) {
        _elementIndices.push_back(9 * node + e);
        _weights.push_back(1_r / 9_r);
      }
    }
  }

  // For the closed rod, whose elements are 0 to 3. The first skin node follows the elements at both
  // ends, the second one all elements, listed last to first, and the third one two that share no
  // node, one of them twice. The slots without weight name other elements.
  void UseBlendedClosedLoopContactSkin() {
    _visNodePositions = {
        Real3{0.1_r, 0.1_r, 0.1_r}, Real3{0.6_r, -0.1_r, 0.5_r}, Real3{0.2_r, 0.1_r, 0.6_r}};
    _visTriangles = {Int3{0, 1, 2}};
    _weightsPerNode = 4;
    _elementIndices = {0, 2, 3, 1, 3, 2, 1, 0, 2, 0, 2, 1};
    _weights = {0.6_r, 0_r, 0.4_r, 0_r, 0.2_r, 0.4_r, 0.3_r, 0.1_r, 0.5_r, 0.3_r, 0.2_r, 0_r};
  }

  // Verify skinning Jacobian FD consistency at reference config, after a deformation step, and with
  // the frame axes then tilted toward the element tangents. Rounding tilts them slowly over long
  // runs; the large tilt here makes frame derivatives that assume orthogonal axes fail.
  void VerifySkinningJacobianFDAtRefAndDeformed(Actor* actor) {
    _scene->Step(0_r);
    VerifySkinningJacobianFD(actor);

    // Pin the first node to ensure a non-trivial deformation (not just rigid-body translation)
    PinRodNode(_scene, actor, 0, Real3{0_r, 0_r, 0_r});
    _scene->SetGravity({1e2_r, 2e2_r, 3e2_r});
    _scene->Step(0.1_r);

    VerifySkinningJacobianFD(actor);

    auto& reg = GetRegistry();
    ecs::Entity const entity = GetEntity(actor);
    auto const& polylineMesh = reg.get<CPolylineMesh const>(entity);
    auto& pose = reg.get<CRodPose<TimeStep::Current>>(entity).value;
    for (int e = 0; e < isize(pose.frameAxes); ++e) {
      pose.frameAxes[e] +=
          0.2_r * Normalize(rod::ComputeRodElementEdge(polylineMesh.nodes, pose.displacements, e));
    }

    VerifySkinningJacobianFD(actor);
  }
  void VerifySkinningJacobianFD(Actor* actor) {
    static constexpr real kFdEps = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-4_r;
    static constexpr real kFdTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-4_r : 1e-2_r;

    auto& reg = GetRegistry();
    auto entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});

    auto const& polylineMesh = reg.get<CPolylineMesh const>(entity);
    auto const& basePose = reg.get<CRodPose<TimeStep::Current> const>(entity);
    int const numElements = polylineMesh.NumElements();

    auto const& contactSkin = reg.get<CContactSkinMesh const>(entity);
    auto const& rodEmbedding = reg.get<CRodContactSkinEmbedding const>(entity);
    CContactSkinningData skinningData;
    rod::InitializeContactSkinningJacobian(contactSkin, rodEmbedding, polylineMesh, skinningData);
    // Resolving into reused storage must replace every value, including zero derivatives.
    Fill(skinningData.jacobian.Values(), Real3{1_r, 2_r, 3_r});
    rod::ResolveContactSkinningJacobian(
        {}, contactSkin, rodEmbedding, polylineMesh, basePose, skinningData);

    auto const& jac = skinningData.jacobian;
    int const numDofs = jac.Cols();
    int const numSurfaceNodes = jac.Rows();

    auto computeSurfacePositions = [&](CRodPose<TimeStep::Current> const& pose) {
      CQueryContactSkinNodePositions posQuery;
      rod::UpdateQueryContactSkinNodePositionsAndNormals(
          contactSkin, rodEmbedding, polylineMesh, pose, posQuery, nullptr);
      return posQuery.nodePositions;
    };

    for (int dofIdx = 0; dofIdx < numDofs; ++dofIdx) {
      ColumnVector<real> dofDeltaPlus = ColumnVector<real>::Zero(numDofs);
      dofDeltaPlus(dofIdx) = kFdEps;

      CRodPose<TimeStep::Current> perturbedPosePlus;
      perturbedPosePlus.value.displacements = ColumnVector<real>::Zero(numDofs);
      perturbedPosePlus.value.frameAxes.resize(numElements, Real3{});
      rod::ApplyLieDeltaToPose(
          polylineMesh.nodes,
          basePose.value.displacements,
          MakeConstSpan(basePose.value.frameAxes),
          dofDeltaPlus,
          perturbedPosePlus.value.displacements,
          MakeSpan(perturbedPosePlus.value.frameAxes));

      auto positionsPlus = computeSurfacePositions(perturbedPosePlus);

      ColumnVector<real> dofDeltaMinus = ColumnVector<real>::Zero(numDofs);
      dofDeltaMinus(dofIdx) = -kFdEps;

      CRodPose<TimeStep::Current> perturbedPoseMinus;
      perturbedPoseMinus.value.displacements = ColumnVector<real>::Zero(numDofs);
      perturbedPoseMinus.value.frameAxes.resize(numElements, Real3{});
      rod::ApplyLieDeltaToPose(
          polylineMesh.nodes,
          basePose.value.displacements,
          MakeConstSpan(basePose.value.frameAxes),
          dofDeltaMinus,
          perturbedPoseMinus.value.displacements,
          MakeSpan(perturbedPoseMinus.value.frameAxes));

      auto positionsMinus = computeSurfacePositions(perturbedPoseMinus);

      for (int surfaceNodeIdx = 0; surfaceNodeIdx < numSurfaceNodes; ++surfaceNodeIdx) {
        // Zero for DoFs that the row doesn't list. It can list one twice.
        Real3 analytic{};
        for (int i = 0; i < isize(jac.Indices(surfaceNodeIdx)); ++i) {
          if (jac.Indices(surfaceNodeIdx)[i] == dofIdx) {
            analytic += jac.Values(surfaceNodeIdx)[i];
          }
        }

        for (int d = 0; d < 3; ++d) {
          real const fdDeriv =
              (positionsPlus[3 * surfaceNodeIdx + d] - positionsMinus[3 * surfaceNodeIdx + d]) /
              (2_r * kFdEps);

          EXPECT_NEAR(analytic[d], fdDeriv, kFdTol)
              << "Mismatch at dPosition_surface[" << surfaceNodeIdx << "][" << d << "] / dDoF["
              << dofIdx << "]";
        }
      }
    }
  }
};

TEST_F(MochiRodSurfaceMeshes, CenterlineMaxGeometrySpeedIgnoresTwist) {
  ShapeHandle const shape = CreateRodShapeWithVisualMesh();
  Actor* const actor = CreateTestRodActor(shape);
  ecs::Entity const entity = GetEntity(actor);

  // Centerline contact geometry depends only on node positions; unlike surface contact, twist does
  // not move it.
  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  velocity[fem::kRodThetaDofOffset] = 100_r;
  velocity[fem::kNumRodFields] = 3_r;
  velocity[fem::kNumRodFields + 1] = -4_r;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  UpdateMaxGeometrySpeeds(GetRegistry());

  EXPECT_NEAR_EQ(5_r, GetRegistry().get<CConservativeStepBounds const>(entity).maxGeometrySpeed);
}

TEST_F(MochiRodSurfaceMeshes, CenterlineMaxGeometrySpeedIgnoresUnusedContactSkin) {
  ShapeHandle const shape = CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false);
  Actor* const actor = CreateTestRodActor(shape);
  ecs::Entity const entity = GetEntity(actor);
  ASSERT_FALSE(actor->GetContactSkinMesh().IsEmpty());

  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  velocity[fem::kRodThetaDofOffset] = 100_r;
  velocity[fem::kNumRodFields] = 3_r;
  velocity[fem::kNumRodFields + 1] = -4_r;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  UpdateMaxGeometrySpeeds(GetRegistry());

  EXPECT_NEAR_EQ(5_r, GetRegistry().get<CConservativeStepBounds const>(entity).maxGeometrySpeed);
}

TEST_F(MochiRodSurfaceMeshes, SurfaceContactMaxGeometrySpeedIncludesTwist) {
  ShapeHandle const shape = CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false);
  Actor* const actor = CreateTestRodActorWithContactSkin(shape);
  ecs::Entity const entity = GetEntity(actor);

  real constexpr kTranslationSpeed = 3_r;
  real constexpr kTwistRate = 40_r;
  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  for (int node = 0; node < kNumNodes; ++node) {
    velocity[node * fem::kNumRodFields] = kTranslationSpeed;
  }
  velocity[fem::kNumRodFields + fem::kRodThetaDofOffset] = kTwistRate;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  UpdateMaxGeometrySpeeds(GetRegistry());

  real const timeStep = static_cast<real>(GetRegistry().ctx<CSceneTime const>().DeltaTime());
  real const twistAngle = kTwistRate * timeStep;
  Real3 constexpr kElementMidpoint{0.375_r, 0_r, 0_r};
  Real3 constexpr kTangent{1_r, 0_r, 0_r};
  Real3 constexpr kCenterlineVelocity{kTranslationSpeed, 0_r, 0_r};
  real expectedMaxSpeed = 0_r;
  Span<Real3 const> const surfacePositions =
      Unflatten<Real3 const>(actor->GetContactSkinMesh().coordinates);
  for (Real3 const& surfacePosition : surfacePositions) {
    Real3 const radialOffset = surfacePosition - kElementMidpoint;
    Real3 const rotatedOffset =
        Cos(twistAngle) * radialOffset + Sin(twistAngle) * Cross(kTangent, radialOffset);
    Real3 const expectedVelocity = kCenterlineVelocity + (rotatedOffset - radialOffset) / timeStep;
    expectedMaxSpeed = Max(expectedMaxSpeed, Norm(expectedVelocity));
  }

  EXPECT_NEAR_EQ(
      expectedMaxSpeed, GetRegistry().get<CConservativeStepBounds const>(entity).maxGeometrySpeed);
}

TEST_F(
    MochiRodSurfaceMeshes,
    SurfaceContactMaxGeometrySpeedMatchesJacobianForWeightedClosedLoopTranslation) {
  _visNodePositions = {
      Real3{0.1_r, 0.1_r, 0.1_r}, Real3{0.5_r, -0.1_r, 0.2_r}, Real3{0.2_r, 0.15_r, 0.6_r}};
  _visTriangles = {Int3{0, 1, 2}};
  _weightsPerNode = 2;
  _elementIndices = {3, 0, 3, 1, 3, 2};
  _weights = {0.25_r, 0.75_r, 0_r, 1_r, 0.65_r, 0.35_r};
  ShapeHandle const shape = CreateRodShapeWithContactSkin(
      /*includeVisualMesh=*/false, /*isClosedLoop=*/true);
  Actor* const actor = CreateTestRodActorWithContactSkin(shape);
  ecs::Entity const entity = GetEntity(actor);

  DynamicArray<real> velocity = {
      0.2_r,
      -0.3_r,
      0.5_r,
      0_r,
      -0.4_r,
      0.7_r,
      0.1_r,
      0_r,
      0.6_r,
      0.2_r,
      -0.5_r,
      0_r,
      -0.1_r,
      -0.6_r,
      0.8_r,
      0_r};
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  UpdateMaxGeometrySpeeds(GetRegistry());
  real const directMaxSpeed =
      GetRegistry().get<CConservativeStepBounds const>(entity).maxGeometrySpeed;

  auto& reg = GetRegistry();
  auto const& contactSkin = reg.get<CContactSkinMesh const>(entity);
  auto const& rodEmbedding = reg.get<CRodContactSkinEmbedding const>(entity);
  auto const& polylineMesh = reg.get<CPolylineMesh const>(entity);
  auto const& rodPose = reg.get<CRodPose<TimeStep::Current> const>(entity);
  auto& skinningData = reg.get<CContactSkinningData>(entity);
  rod::ResolveContactSkinningJacobian(
      {}, contactSkin, rodEmbedding, polylineMesh, rodPose, skinningData);

  auto const& dofVelocity = reg.get<CVelocitySlice<real, TimeStep::Current> const>(entity).value;
  real expectedMaxSpeed = 0_r;
  for (int row = 0; row < skinningData.jacobian.Rows(); ++row) {
    Real3 surfaceVelocity{};
    auto const indices = skinningData.jacobian.Indices(row);
    auto const values = skinningData.jacobian.Values(row);
    for (int i = 0; i < isize(indices); ++i) {
      surfaceVelocity += dofVelocity[indices[i]] * values[i];
    }
    expectedMaxSpeed = Max(expectedMaxSpeed, Norm(surfaceVelocity));
  }

  EXPECT_NEAR_EQ(expectedMaxSpeed, directMaxSpeed);
}

TEST_F(MochiRodSurfaceMeshes, SurfaceContactMaxGeometrySpeedIncludesOpposingBlendedTwists) {
  real constexpr kMaxRadius = 0.11_r;
  _visNodePositions = {
      Real3{0.25_r, 0.1_r, 0_r}, Real3{0.25_r, 0.1_r, 0.01_r}, Real3{0.25_r, kMaxRadius, 0_r}};
  _visTriangles = {Int3{0, 1, 2}};
  _weightsPerNode = 2;
  _elementIndices = {0, 1, 0, 1, 0, 1};
  _weights = {0.5_r, 0.5_r, 0.5_r, 0.5_r, 0.5_r, 0.5_r};
  ShapeHandle const shape = CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false);
  Actor* const actor = CreateTestRodActorWithContactSkin(shape);
  ecs::Entity const entity = GetEntity(actor);

  real constexpr kTwistRate = 40_r;
  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  velocity[fem::kRodThetaDofOffset] = kTwistRate;
  velocity[fem::kNumRodFields + fem::kRodThetaDofOffset] = -kTwistRate;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  UpdateMaxGeometrySpeeds(GetRegistry());

  real const timeStep = static_cast<real>(GetRegistry().ctx<CSceneTime const>().DeltaTime());
  real const expectedMaxSpeed = (1_r - Cos(kTwistRate * timeStep)) * kMaxRadius / timeStep;
  EXPECT_NEAR_EQ(
      expectedMaxSpeed, GetRegistry().get<CConservativeStepBounds const>(entity).maxGeometrySpeed);
}

TEST_F(MochiRodSurfaceMeshes, SurfaceContactMaxGeometrySpeedIncludesPointCloudCollider) {
  ShapeHandle const shape = CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false);
  RodActorParams params = GetRodActorParams(shape, /*useContactSkin=*/true);
  params.colliderType = ColliderType::PointCloud;
  Actor* const actor = _scene->CreateRodActor(params, test::ExpectOK{});
  ecs::Entity const entity = GetEntity(actor);

  // The authored skin is embedded in the middle element, so node 0 affects only the centerline
  // point-cloud collider.
  real constexpr kEndpointSpeed = 5_r;
  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  velocity[0] = kEndpointSpeed;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  UpdateMaxGeometrySpeeds(GetRegistry());

  EXPECT_NEAR_EQ(
      kEndpointSpeed, GetRegistry().get<CConservativeStepBounds const>(entity).maxGeometrySpeed);
}

TEST_F(MochiRodSurfaceMeshes, StiffnessWarningUsesSelectedContactGeometry) {
  ShapeHandle const shape = CreateRodShapeWithContactSkin(
      /*includeVisualMesh=*/false, /*isClosedLoop=*/true);
  for (bool const useContactSkin : {false, true}) {
    // Against 29.4 N of weight, the square's diagonal with a 1 cm width gives 19.9 N.
    // The skin gives 20 N: its two triangles cover only half their 20 x 10 cm box.
    auto params = GetRodActorParams(shape, useContactSkin);
    params.colliderType = ColliderType::PointCloud;
    params.contact.collidingPenaltyLengthScale = 0.01_r;
    params.contact.penaltySmoothingHalfDistance = 0_r;
    params.contact.penaltyCoefficient =
        (useContactSkin ? 20_r : 5_r) / std::numeric_limits<real>::epsilon();
    Actor* const rod = _scene->CreateRodActor(params, test::ExpectOK{}); // Does not warn

    params.contact.penaltyCoefficient *= 2_r;
    test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);
    rod->SetContactParams(params.contact, test::ExpectOK{});
  }
}

TEST_F(MochiRodSurfaceMeshes, ReferenceConfigQueriesMatchInput) {
  ShapeHandle shape = CreateRodShapeWithVisualMesh();
  Actor* actor = CreateTestRodActor(shape);

  auto const visualMesh = actor->GetVisualMesh();

  // Reference positions should match input
  auto refPositions = visualMesh.coordinates;
  ASSERT_EQ(isize(refPositions), 3 * isize(_visNodePositions));
  for (int i = 0; i < isize(_visNodePositions); ++i) {
    for (int d = 0; d < 3; ++d) {
      EXPECT_NEAR(_visNodePositions[i][d], refPositions[3 * i + d], kTolerance);
    }
  }

  // Connectivity should match input
  auto connectivity = visualMesh.connectivity;
  ASSERT_EQ(isize(connectivity), 3);
  EXPECT_EQ(connectivity[0], 0);
  EXPECT_EQ(connectivity[1], 1);
  EXPECT_EQ(connectivity[2], 2);

  // Register both queries and step at dt=0
  actor->RegisterQuery(QueryType::VisualNodePositions, ErrorAssert{});
  actor->RegisterQuery(QueryType::VisualNodeNormals, ErrorAssert{});
  _scene->Step(0_r);

  // At reference configuration, queried positions should match input
  auto positions = actor->GetVisualMeshNodePositionsLocal(ErrorAssert{});
  ASSERT_EQ(isize(positions), 3 * isize(_visNodePositions));
  for (int i = 0; i < isize(_visNodePositions); ++i) {
    for (int d = 0; d < 3; ++d) {
      EXPECT_NEAR(_visNodePositions[i][d], positions[3 * i + d], kTolerance)
          << "Node " << i << " component " << d;
    }
  }

  // Normals should be along ±x for this triangle lying in the y-z plane
  auto normals = actor->GetVisualMeshNodeNormalsLocal(ErrorAssert{});
  ASSERT_EQ(isize(normals), 3 * isize(_visNodePositions));
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(Abs(normals[3 * i + 0]), 1_r, kTolerance) << "Node " << i;
    EXPECT_NEAR(normals[3 * i + 1], 0_r, kTolerance) << "Node " << i;
    EXPECT_NEAR(normals[3 * i + 2], 0_r, kTolerance) << "Node " << i;
  }
}

TEST_F(MochiRodSurfaceMeshes, VisualOnlyRodHasNoSurfaceMeshOrContactSkin) {
  Actor* actor = CreateTestRodActor(CreateRodShapeWithVisualMesh());

  EXPECT_EQ(MeshDataView{}, actor->GetSurfaceMesh());
  EXPECT_EQ(MeshDataView{}, actor->GetContactSkinMesh());
  actor->RegisterQuery(QueryType::SurfaceNodePositions, test::ExpectNotOK{});
  actor->RegisterQuery(QueryType::SurfaceNodeNormals, test::ExpectNotOK{});
  actor->RegisterQuery(QueryType::ContactSkinNodePositions, test::ExpectNotOK{});
  actor->RegisterQuery(QueryType::ContactSkinNodeNormals, test::ExpectNotOK{});

  auto& reg = GetRegistry();
  auto const entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
  EXPECT_TRUE(reg.all_of<CFemSegmentDiscretization>(entity));
  EXPECT_FALSE((reg.any_of<CContactSkinMesh, CRodContactSkinEmbedding>(entity)));
  EXPECT_FALSE(reg.all_of<CContactSkinningData>(entity));
  EXPECT_FALSE(reg.all_of<CFemSurfaceDiscretization>(entity));
  EXPECT_FALSE(reg.all_of<TagUseDeformableContactSkin>(entity));
}

TEST_F(MochiRodSurfaceMeshes, QueryWithoutVisualMeshFails) {
  // Rod without visual mesh should fail visual query registration
  CreateRodShapeWithVisualMesh(); // populate _rodNodes
  DynamicArray<Real3> frameAxes(kNumNodes - 1, Real3{0_r, 1_r, 0_r});
  ShapeHandle shape = CreatePolylineShape(
      _scene->GetContext(), _rodNodes, frameAxes, /*isClosedLoop=*/false, ErrorAssert{});
  RodActorParams params;
  params.shape = shape;
  Actor* actor = _scene->CreateRodActor(params, ErrorAssert{});

  EXPECT_FALSE(actor->RegisterQuery(QueryType::VisualNodePositions, test::ExpectNotOK{}).IsValid());
}

TEST_F(MochiRodSurfaceMeshes, UnskinnedVisualMeshIsIgnored) {
  ShapeHandle shape =
      CreateRodShapeWithVisualMesh(/*isClosedLoop=*/false, /*includeSkinning=*/false);

  test::ExpectLoggingInScope expectWarning(_scene->GetContext(), LogChannel::Warning);
  Actor* actor = CreateTestRodActor(shape);
  ASSERT_NE(nullptr, actor);

  EXPECT_EQ(MeshDataView{}, actor->GetVisualMesh());
  actor->RegisterQuery(QueryType::VisualNodePositions, test::ExpectNotOK{});

  auto& reg = GetRegistry();
  auto entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
  EXPECT_TRUE(reg.all_of<CFemSegmentDiscretization>(entity));
  EXPECT_FALSE(reg.all_of<CVisualMesh>(entity));
  EXPECT_FALSE(reg.all_of<CRodVisualMeshEmbedding>(entity));
  EXPECT_FALSE((reg.any_of<CContactSkinMesh, CRodContactSkinEmbedding>(entity)));
  EXPECT_FALSE(reg.all_of<CContactSkinningData>(entity));
  EXPECT_FALSE(reg.all_of<CFemSurfaceDiscretization>(entity));
  EXPECT_FALSE(reg.all_of<TagUseDeformableContactSkin>(entity));
}

static void ExpectEqualElementColumns(
    ContactSkinElementColumns const& expected,
    ContactSkinElementColumns const& actual) {
  EXPECT_SPAN_EQ(expected.elementDofOffsets, actual.elementDofOffsets);
  EXPECT_SPAN_EQ(expected.elementDofIndices, actual.elementDofIndices);
  EXPECT_SPAN_EQ(expected.nodeEntryColumnOffsets, actual.nodeEntryColumnOffsets);
  EXPECT_SPAN_EQ(expected.nodeEntryColumns, actual.nodeEntryColumns);
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinContact_InitializesSkinningJacobianSparsity) {
  ShapeHandle shape = CreateRodShapeWithContactSkin();
  Actor* actor = CreateTestRodActorWithContactSkin(shape, ActorBoundaryElementType::P1Q3);

  auto& reg = GetRegistry();
  auto entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});

  ASSERT_TRUE((reg.all_of<
               CContactSkinMesh,
               CRodContactSkinEmbedding,
               CContactSkinningData,
               CFemSurfaceDiscretization,
               TagUseDeformableContactSkin>(entity)));
  EXPECT_FALSE(reg.all_of<CLinearContactSkinElementMap>(entity));
  EXPECT_FALSE(reg.all_of<CFemSegmentDiscretization>(entity));

  auto const& contactSkin = reg.get<CContactSkinMesh const>(entity);
  auto const& skinningData = reg.get<CContactSkinningData const>(entity);

  auto const& jac = skinningData.jacobian;

  int const numSurfaceNodes = jac.Rows();
  EXPECT_EQ(numSurfaceNodes, contactSkin.mesh->GetNumNodes());
  EXPECT_EQ(jac.Cols(), kNumNodes * fem::kNumRodFields);

  for (int i = 0; i < numSurfaceNodes; ++i) {
    int const nnz = isize(jac.Indices(i));
    EXPECT_EQ(nnz, 8) << "Surface node " << i << " should have 8 DoFs (2 nodes × 4 DoFs)";
  }

  for (int i = 0; i < numSurfaceNodes; ++i) {
    auto const colIndices = jac.Indices(i);

    int const elemIdx = 1;
    int const node0Start = elemIdx * fem::kNumRodFields;
    int const node1Start = (elemIdx + 1) * fem::kNumRodFields;

    DynamicArray<int> expectedDofs;
    for (int d = 0; d < fem::kNumRodFields; ++d) {
      expectedDofs.push_back(node0Start + d);
      expectedDofs.push_back(node1Start + d);
    }
    std::ranges::sort(expectedDofs);

    ASSERT_EQ(isize(colIndices), isize(expectedDofs));
    for (int j = 0; j < isize(expectedDofs); ++j) {
      EXPECT_EQ(colIndices[j], expectedDofs[j]) << "Surface node " << i << " DoF index " << j;
    }
  }

  EXPECT_EQ(jac.NumNonZeros(), isize(jac.Indices(0)) * numSurfaceNodes);

  auto const& elementColumns = skinningData.elementColumns;
  ContactSkinElementColumns expectedColumns;
  expectedColumns.elementDofOffsets = {0, 8, 16};
  expectedColumns.elementDofIndices = {4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11};
  expectedColumns.nodeEntryColumnOffsets = {0, 8, 16, 24, 32, 40, 48};
  for (int elementNode = 0; elementNode < 6; ++elementNode) {
    for (int column = 0; column < 8; ++column) {
      expectedColumns.nodeEntryColumns.push_back(column);
    }
  }
  ExpectEqualElementColumns(expectedColumns, elementColumns);

  rod::ResolveContactSkinningJacobian(
      {},
      contactSkin,
      reg.get<CRodContactSkinEmbedding const>(entity),
      reg.get<CPolylineMesh const>(entity),
      reg.get<CRodPose<TimeStep::Current> const>(entity),
      reg.get<CContactSkinningData>(entity));
  ExpectEqualElementColumns(expectedColumns, elementColumns);
  bool hasNonzeroValue = false;
  for (Real3 const& value : jac.Values()) {
    hasNonzeroValue = hasNonzeroValue || NormSqr(value) > 0_r;
  }
  EXPECT_TRUE(hasNonzeroValue);
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinElementColumnsMatchSkinningSparsity) {
  ShapeHandle const shape = CreateRodShapeWithContactSkin();
  Actor* const actor = CreateTestRodActorWithContactSkin(shape, ActorBoundaryElementType::P1Q3);
  auto& reg = GetRegistry();
  ecs::Entity const entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});

  DynamicArray<int> rowPointers = {0, 2, 5, 7, 11};
  DynamicArray<int> columnIndices = {1, 4, 0, 4, 5, 1, 5, 0, 2, 5, 6};
  DynamicArray<Real3> values(isize(columnIndices), Real3{});
  SparseMatrix<Real3> const skinningJacobian{
      7, std::move(rowPointers), std::move(columnIndices), std::move(values)};

  ContactSkinElementColumns expectedColumns;
  expectedColumns.elementDofOffsets = {0, 4, 10};
  expectedColumns.elementDofIndices = {0, 1, 4, 5, 0, 1, 2, 4, 5, 6};
  expectedColumns.nodeEntryColumnOffsets = {0, 2, 5, 7, 9, 11, 15};
  expectedColumns.nodeEntryColumns = {1, 2, 0, 2, 3, 1, 3, 1, 3, 1, 4, 0, 2, 4, 5};

  // Building again over the built columns gives the same ones.
  ContactSkinElementColumns columns;
  for (int build = 0; build < 2; ++build) {
    InitializeContactSkinElementColumns(
        reg.get<CFemSurfaceDiscretization const>(entity), AsConstView(skinningJacobian), columns);
    ExpectEqualElementColumns(expectedColumns, columns);
  }
}

TEST_F(MochiRodSurfaceMeshes, PreconditionerCompensationDependsOnContactSkin) {
  int constexpr kNumRodNodes = 16;
  real constexpr kRadius = 0.1_r;
  DynamicArray<Real3> nodes;
  for (int i = 0; i < kNumRodNodes; ++i) {
    real const angle = 2_r * kPI * static_cast<real>(i) / static_cast<real>(kNumRodNodes);
    nodes.push_back({Cos(angle), Sin(angle), 0_r});
  }
  auto const getParams = [&](ModelData const& model, bool useContactSkin) {
    ShapeHandle const shape = _mochiContext->CreateModelShape(model, test::ExpectOK{});
    Actor* actor = CreateTestRodActor(shape, useContactSkin);
    return GetRegistry()
        .get<CActorPreconditionerParams const>(GetEntity(actor))
        .addNearbyAbsToDiagonalParams;
  };

  for (bool const isClosedLoop : {false, true}) {
    ModelData model = GenerateTubularRodModelData(
        nodes, {}, kRadius, /*numCrossSectionSegments=*/8, isClosedLoop, test::ExpectOK{});
    // The body's sparsity pattern reaches two nodes. Add the span of a contact element, and with a
    // contact skin, a margin of two nodes.
    auto const centerline = getParams(model, /*useContactSkin=*/false);
    EXPECT_EQ(2 + 1, centerline.maxBlockDistance);
    EXPECT_EQ(1_r, centerline.dofScales[fem::kRodThetaDofOffset]);
    auto const tube = getParams(model, /*useContactSkin=*/true);
    EXPECT_EQ(2 + 2 + 2, tube.maxBlockDistance);
    // All vertices are on the surface of the tube, except for the centers of the two caps.
    auto const numVertices = static_cast<real>(model.contactSkinMesh->GetNumNodes());
    real const rmsRadius = kRadius * Sqrt((numVertices - (isClosedLoop ? 0_r : 2_r)) / numVertices);
    EXPECT_NEAR_EQ(rmsRadius, tube.dofScales[fem::kRodThetaDofOffset]);

    // Embed a vertex of the first ring in element 4. Its triangles then span from node 0 to node 5,
    // or from the last node in a closed rod.
    model.contactSkinMesh->skinning->indices[0] = 4;
    EXPECT_EQ(
        2 + (isClosedLoop ? 6 : 5) + 2, getParams(model, /*useContactSkin=*/true).maxBlockDistance);
  }
}

TEST_F(MochiRodSurfaceMeshes, TwistScaleUsesAbsoluteSkinningWeights) {
  // A triangle between three nodes of a square rod. Each vertex follows the element that starts at
  // its node, so the skin has no radius. The second slots name the last element.
  ModelData model = CreateRodModelWithVisualMesh(/*isClosedLoop=*/true);
  auto& skin = model.contactSkinMesh.emplace();
  skin.nodesPerElement = 3;
  skin.coordinates = Flatten(MakeConstSpan(_rodNodes).subspan(0, 3));
  skin.connectivity = {0, 1, 2};
  auto& skinning = skin.skinning.emplace();
  skinning.weightsPerNode = 2;
  skinning.indices = {0, 3, 1, 3, 2, 3};
  skinning.weights = {1_r, 0_r, 1_r, 0_r, 1_r, 0_r};
  auto const getTwistScale = [&] {
    ShapeHandle const shape = _mochiContext->CreateModelShape(model, test::ExpectOK{});
    Actor* const actor = CreateTestRodActor(shape, /*useContactSkin=*/true);
    return GetRegistry()
        .get<CActorPreconditionerParams const>(GetEntity(actor))
        .addNearbyAbsToDiagonalParams.dofScales[fem::kRodThetaDofOffset];
  };
  EXPECT_EQ(1_r, getTwistScale());

  // The second vertex is one side of the square away from the last element.
  skinning.weights[2] = 1.25_r;
  skinning.weights[3] = -0.25_r;
  EXPECT_NEAR_EQ(0.75_r * Sqrt(0.25_r / (1_r + 1.5_r + 1_r)), getTwistScale());
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinIgnoresSlotsWithoutWeight) {
  auto const createActor = [&] {
    ShapeHandle const shape =
        CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false, /*isClosedLoop=*/true);
    return GetEntity(CreateTestRodActor(shape, /*useContactSkin=*/true));
  };
  ecs::Entity const expected = createActor();

  // Add slots without weight that name the opposite element.
  _weightsPerNode = 2;
  _elementIndices = {3, 1, 3, 1, 3, 1};
  _weights = {1_r, 0_r, 1_r, 0_r, 1_r, 0_r};
  ecs::Entity const actual = createActor();

  auto& reg = GetRegistry();
  for (ecs::Entity const e : {expected, actual}) {
    rod::ResolveContactSkinningJacobian(
        {},
        reg.get<CContactSkinMesh const>(e),
        reg.get<CRodContactSkinEmbedding const>(e),
        reg.get<CPolylineMesh const>(e),
        reg.get<CRodPose<TimeStep::Current> const>(e),
        reg.get<CContactSkinningData>(e));
  }
  auto const& expectedJacobian = reg.get<CContactSkinningData const>(expected).jacobian;
  auto const& actualJacobian = reg.get<CContactSkinningData const>(actual).jacobian;
  EXPECT_SPAN_EQ(expectedJacobian.Pointers(), actualJacobian.Pointers());
  EXPECT_SPAN_EQ(expectedJacobian.Indices(), actualJacobian.Indices());
  EXPECT_SPAN_EQ(expectedJacobian.Values(), actualJacobian.Values());
  auto const& expectedParams =
      reg.get<CActorPreconditionerParams const>(expected).addNearbyAbsToDiagonalParams;
  auto const& actualParams =
      reg.get<CActorPreconditionerParams const>(actual).addNearbyAbsToDiagonalParams;
  EXPECT_EQ(expectedParams.maxBlockDistance, actualParams.maxBlockDistance);
  EXPECT_EQ(expectedParams.dofScales, actualParams.dofScales);
}

TEST_F(MochiRodSurfaceMeshes, CenterlineContact_WhenContactSkinIsNotRequested) {
  ShapeHandle shape = CreateRodShapeWithContactSkin();
  Actor* actor = CreateTestRodActor(shape);

  auto& reg = GetRegistry();
  auto const entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
  EXPECT_TRUE(reg.all_of<CFemSegmentDiscretization>(entity));
  EXPECT_FALSE((reg.any_of<CSurfaceMesh, TagUseDeformableContactSkin>(entity)));
  EXPECT_TRUE((reg.all_of<CContactSkinMesh, CRodContactSkinEmbedding>(entity)));
  EXPECT_EQ(kNumNodes, actor->GetMesh().GetNumNodes());
  EXPECT_EQ(MeshDataView{}, actor->GetSurfaceMesh());
  EXPECT_EQ(4, actor->GetContactSkinMesh().GetNumNodes());
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinDebugDrawRefCountsQuery) {
  Actor* const actor =
      CreateTestRodActor(CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false));
  auto& reg = GetRegistry();
  ecs::Entity const entity = GetEntity(actor);
  auto& debugDraw = _scene->GetDebugDraw();
  int const feature = debugDraw.FindFeature("Actor Contact Skin");
  ASSERT_GE(feature, 0);

  debugDraw.Enable(true);
  debugDraw.EnableFeature(feature, true);
  EXPECT_TRUE(reg.all_of<CQueryContactSkinNodePositions>(entity));
  _scene->Step(0_r);
  int const numSkinEdges = isize(reg.get<CContactSkinMesh const>(entity).mesh->GetEdges());
  EXPECT_EQ(2 * numSkinEdges, isize(debugDraw.GatherData().lineVertices.positions));

  debugDraw.EnableFeature(feature, false);
  EXPECT_FALSE(reg.all_of<CQueryContactSkinNodePositions>(entity));

  // A user-registered query outlives the debug-draw feature.
  QueryHandle const userQuery =
      actor->RegisterQuery(QueryType::ContactSkinNodePositions, test::ExpectOK{});
  debugDraw.EnableFeature(feature, true);
  debugDraw.EnableFeature(feature, false);
  EXPECT_TRUE(reg.all_of<CQueryContactSkinNodePositions>(entity));
  actor->CancelQuery(userQuery);
  EXPECT_FALSE(reg.all_of<CQueryContactSkinNodePositions>(entity));
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinQueries) {
  ShapeHandle const shape = CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false);
  Actor* const actor = CreateTestRodActor(shape);

  EXPECT_EQ(MeshDataView{}, actor->GetSurfaceMesh());
  actor->RegisterQuery(QueryType::SurfaceNodePositions, test::ExpectNotOK{});
  actor->RegisterQuery(QueryType::SurfaceNodeNormals, test::ExpectNotOK{});

  MeshDataView const contactSkinMesh = actor->GetContactSkinMesh();
  ASSERT_EQ(4, contactSkinMesh.GetNumNodes());
  ASSERT_EQ(2, contactSkinMesh.GetNumElements());
  EXPECT_FALSE(contactSkinMesh.skinning.has_value());
  constexpr std::array kExpectedConnectivity = {0, 1, 2, 0, 2, 3};
  EXPECT_SPAN_EQ(MakeConstSpan(kExpectedConnectivity), contactSkinMesh.connectivity);
  MeshDataView const shapeContactSkin =
      _scene->GetContext()->GetShapeContactSkinMesh(shape, test::ExpectOK{});
  EXPECT_SPAN_EQ(shapeContactSkin.coordinates, contactSkinMesh.coordinates);

  actor->RegisterQueryAndCompute(QueryType::ContactSkinNodePositions, test::ExpectOK{});
  actor->RegisterQueryAndCompute(QueryType::ContactSkinNodeNormals, test::ExpectOK{});
  DynamicArray<real> const referencePositions{
      actor->GetContactSkinMeshNodePositionsLocal(test::ExpectOK{})};
  EXPECT_SPAN_EQ(contactSkinMesh.coordinates, MakeConstSpan(referencePositions));
  DynamicArray<real> const referenceNormals{
      actor->GetContactSkinMeshNodeNormalsLocal(test::ExpectOK{})};
  auto const immediateNormals = MakeConstSpan(referenceNormals);
  ASSERT_EQ(isize(contactSkinMesh.coordinates), isize(immediateNormals));
  for (int i = 0; i < contactSkinMesh.GetNumNodes(); ++i) {
    EXPECT_NEAR(Abs(immediateNormals[3 * i]), 1_r, kTolerance);
    EXPECT_NEAR(immediateNormals[3 * i + 1], 0_r, kTolerance);
    EXPECT_NEAR(immediateNormals[3 * i + 2], 0_r, kTolerance);
  }

  PinRodNode(_scene, actor, 1, Real3{0.25_r, 0_r, 0_r});
  PinRodNode(_scene, actor, 2, Real3{0.5_r, 0.1_r, 0_r});
  TransformRT const worldFromLocalInitial = actor->GetRootTransform();
  _scene->Step(0.1_r);

  auto const deformedPositions =
      Unflatten<Real3 const>(actor->GetContactSkinMeshNodePositionsLocal(test::ExpectOK{}));
  auto const deformedNormals =
      Unflatten<Real3 const>(actor->GetContactSkinMeshNodeNormalsLocal(test::ExpectOK{}));
  auto const referencePositionVectors = Unflatten<Real3 const>(MakeConstSpan(referencePositions));
  ASSERT_EQ(contactSkinMesh.GetNumNodes(), isize(deformedPositions));
  ASSERT_EQ(contactSkinMesh.GetNumNodes(), isize(deformedNormals));
  TransformRT const initialFromCurrent =
      test::GetInitialFromCurrentLocal(*actor, worldFromLocalInitial);
  EXPECT_GT(
      NormSqr(
          initialFromCurrent.TransformPoint(deformedPositions[0]) - referencePositionVectors[0]),
      1e-6_r);

  Real3 const expectedNormal = Normalize(Cross(
      deformedPositions[1] - deformedPositions[0], deformedPositions[2] - deformedPositions[0]));
  for (Real3 const& normal : deformedNormals) {
    for (int d = 0; d < 3; ++d) {
      EXPECT_NEAR(expectedNormal[d], normal[d], kTolerance);
    }
  }
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinContact_UsesDedicatedSurface) {
  ShapeHandle shape = CreateRodShapeWithContactSkin();
  Actor* actor = CreateTestRodActorWithContactSkin(shape);

  auto& reg = GetRegistry();
  auto const entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
  ASSERT_TRUE((reg.all_of<
               CContactSkinMesh,
               CRodContactSkinEmbedding,
               CContactSkinningData,
               CFemSurfaceDiscretization,
               TagUseDeformableContactSkin>(entity)));
  EXPECT_FALSE(reg.all_of<CFemSegmentDiscretization>(entity));

  auto const& visualMesh = reg.get<CVisualMesh const>(entity);
  auto const& contactSkin = reg.get<CContactSkinMesh const>(entity);
  EXPECT_NE(contactSkin.mesh, visualMesh.mesh);
  EXPECT_EQ(4, contactSkin.mesh->GetNumNodes());
  EXPECT_EQ(3, visualMesh.mesh->GetNumNodes());
  EXPECT_EQ(3, actor->GetVisualMesh().GetNumNodes());
  EXPECT_EQ(4, actor->GetContactSkinMesh().GetNumNodes());

  actor->RegisterQueryAndCompute(QueryType::ContactSkinNodePositions, test::ExpectOK{});
  actor->RegisterQueryAndCompute(QueryType::ContactSkinNodeNormals, test::ExpectOK{});
  EXPECT_EQ(
      3 * actor->GetContactSkinMesh().GetNumNodes(),
      isize(actor->GetContactSkinMeshNodePositionsLocal(test::ExpectOK{})));
  EXPECT_EQ(
      3 * actor->GetContactSkinMesh().GetNumNodes(),
      isize(actor->GetContactSkinMeshNodeNormalsLocal(test::ExpectOK{})));

  Aabb const expectedBounds = contactSkin.mesh->GetAabb();
  auto expectContactSkinBounds = [&] {
    Aabb const actualBounds = GetAabb(reg.get<CBoundingVolume const>(entity).localShape);
    EXPECT_NEAR_EQ(expectedBounds.GetMin(), actualBounds.GetMin());
    EXPECT_NEAR_EQ(expectedBounds.GetMax(), actualBounds.GetMax());
  };

  expectContactSkinBounds();
  _scene->Step(0_r);
  expectContactSkinBounds();
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinContact_BoundsIncludePointCloudCollider) {
  constexpr real kRadius = 0.05_r;

  for (ColliderType const colliderType : {ColliderType::PointCloud, ColliderType::Auto}) {
    ShapeHandle const shape = CreateRodShapeWithContactSkin();
    RodActorParams params = GetRodActorParams(shape, /*useContactSkin=*/true);
    params.colliderType = colliderType;
    params.pointCloudCollider.radius = kRadius;
    // Self-contact makes the rod gather its samples' reference positions from its contact skin.
    params.pointCloudCollider.selfContact = true;
    Actor* const actor = _scene->CreateRodActor(params, test::ExpectOK{});
    actor->RegisterQueryAndCompute(QueryType::ContactSkinNodePositions, test::ExpectOK{});

    auto& reg = GetRegistry();
    auto const entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
    ASSERT_TRUE(reg.all_of<CPointCloudColliderParams>(entity));

    auto const& polylineMesh = reg.get<CPolylineMesh const>(entity);
    auto& displacements = reg.get<CRodPose<TimeStep::Current>>(entity).value.displacements;
    auto expectBounds = [&] {
      auto const surfacePositions =
          Unflatten<Real3 const>(actor->GetContactSkinMeshNodePositionsLocal(test::ExpectOK{}));
      Aabb const surfaceBounds = CalcAabb(surfacePositions);

      DynamicArray<Real3> centerlinePositions(polylineMesh.nodes.size());
      for (int i = 0; i < isize(polylineMesh.nodes); ++i) {
        int const offset = i * fem::kNumRodFields;
        centerlinePositions[i] = polylineMesh.nodes[i] +
            Real3{displacements[offset], displacements[offset + 1], displacements[offset + 2]};
      }
      Aabb const pointCloudBounds = ExpandShape(CalcAabb(centerlinePositions), kRadius);
      Aabb const expectedBounds = GetAabb(surfaceBounds, pointCloudBounds);
      Aabb const actualBounds = GetAabb(reg.get<CBoundingVolume const>(entity).localShape);
      EXPECT_NEAR_EQ(expectedBounds.GetMin(), actualBounds.GetMin());
      EXPECT_NEAR_EQ(expectedBounds.GetMax(), actualBounds.GetMax());
    };

    expectBounds();

    // Moves the element that carries the skin sideways, so that the skin sets the bounds' maximum
    // y, and the last node, which carries none, up, so that the centerline sets their maximum z.
    for (int const node : {1, 2}) {
      displacements[node * fem::kNumRodFields + 1] = 0.3_r;
    }
    displacements[(isize(polylineMesh.nodes) - 1) * fem::kNumRodFields + 2] = 0.3_r;
    _scene->UpdateQueries(test::ExpectOK{});
    expectBounds();
  }
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinElementTypeControlsSurfaceQuadrature) {
  ShapeHandle shape = CreateRodShapeWithContactSkin();

  for (auto const& [elementType, expectedNumSamples] :
       {std::pair{ActorBoundaryElementType::P1Q1, 2},
        std::pair{ActorBoundaryElementType::P1Q6, 12}}) {
    RodActorParams params = GetRodActorParams(shape, true, elementType);
    Actor* actor = _scene->CreateRodActor(params, ErrorAssert{});
    auto& reg = GetRegistry();
    auto const entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});

    EXPECT_EQ(
        expectedNumSamples, reg.get<CFemSurfaceDiscretization const>(entity).GetNumQuadPoints());
    EXPECT_EQ(
        expectedNumSamples,
        isize(reg.get<CContactSamples<TimeStep::Current> const>(entity).positions));
    EXPECT_EQ(
        expectedNumSamples,
        isize(reg.get<CContactSamples<TimeStep::StageStart> const>(entity).positions));
  }
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinContact_WithoutVisualMesh) {
  ShapeHandle shape = CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false);
  Actor* actor = CreateTestRodActorWithContactSkin(shape);

  auto& reg = GetRegistry();
  auto const entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
  EXPECT_TRUE((reg.all_of<
               CContactSkinMesh,
               CRodContactSkinEmbedding,
               CFemSurfaceDiscretization,
               TagUseDeformableContactSkin>(entity)));
  EXPECT_FALSE((reg.all_of<CVisualMesh, CFemSegmentDiscretization>(entity)));
  EXPECT_EQ(4, actor->GetContactSkinMesh().GetNumNodes());
  _scene->Step(0_r);
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinContact_MissingContactSkinFails) {
  ShapeHandle shape = CreateRodShapeWithVisualMesh();
  RodActorParams params;
  params.shape = shape;
  params.useContactSkin = true;
  EXPECT_EQ(nullptr, _scene->CreateRodActor(params, test::ExpectNotOK{}));
}

TEST_F(MochiRodSurfaceMeshes, ContactSkinJacobian_FiniteDifferenceConsistency) {
  ShapeHandle shape = CreateRodShapeWithContactSkin();
  Actor* actor = CreateTestRodActorWithContactSkin(shape);
  VerifySkinningJacobianFDAtRefAndDeformed(actor);
}

enum class ContactSkinLayout {
  OneElement,
  TwoElements,
  ClosedLoop,
  BlendedClosedLoop,
  WideStencil,
};

struct ContactSkinCollidingJacobianParam {
  std::string name;
  ContactSkinLayout layout = ContactSkinLayout::OneElement;
  int expectedWidth = 0;
};

class MochiRodContactSkinCollidingJacobian
    : public MochiRodSurfaceMeshes,
      public ::testing::WithParamInterface<ContactSkinCollidingJacobianParam> {};

TEST_P(MochiRodContactSkinCollidingJacobian, MatchesFiniteDifferences) {
  ContactSkinLayout const layout = GetParam().layout;
  if (layout == ContactSkinLayout::TwoElements) {
    UseTwoElementContactSkin();
  } else if (layout == ContactSkinLayout::BlendedClosedLoop) {
    UseBlendedClosedLoopContactSkin();
  } else if (layout == ContactSkinLayout::WideStencil) {
    UseWideStencilContactSkin();
  }
  bool const isClosedLoop =
      layout == ContactSkinLayout::ClosedLoop || layout == ContactSkinLayout::BlendedClosedLoop;
  ShapeHandle const shape =
      CreateRodShapeWithContactSkin(/*includeVisualMesh=*/false, isClosedLoop);
  RodActorParams params =
      GetRodActorParams(shape, /*useContactSkin=*/true, ActorBoundaryElementType::P1Q3);
  // A self-colliding point cloud is its own candidate, so the detection passes below update its
  // samples.
  params.colliderType = ColliderType::PointCloud;
  params.pointCloudCollider.selfContact = true;
  params.worldFromLocal =
      TransformRT{Quaternion::FromAxisAngle(Normalize(Real3{1_r, -2_r, 0.5_r}), 0.7_r)};
  Actor* const actor = _scene->CreateRodActor(params, test::ExpectOK{});
  _scene->Step(0_r);

  // Set up the island, which the detection passes below read, without stepping.
  auto& reg = GetRegistry();
  reg.ctx<CSceneTime>().Advance(CSceneTime::kDefaultTimeStep);
  PreStepEcs(reg);

  ecs::Entity const entity = GetEntity(actor);
  auto& pose = reg.get<CRodPose<TimeStep::Current>>(entity);
  auto const& polylineMesh = reg.get<CPolylineMesh const>(entity);
  auto& skinningData = reg.get<CContactSkinningData>(entity);
  rod::ResolveContactSkinningJacobian(
      {},
      reg.get<CContactSkinMesh const>(entity),
      reg.get<CRodContactSkinEmbedding const>(entity),
      polylineMesh,
      pose,
      skinningData);

  // Samples 4 and 5 lie on the second surface element and sample 0 on the first, which is wider in
  // TwoElements and WideStencil, so a narrower contact precedes it. The first query has one
  // collider frame for all its contacts, the second one per contact.
  int constexpr kSamplesPerElement = 3;
  std::array<int, 3> constexpr kSampleIndices = {4, 0, 5};
  std::array<TransformRT, 3> colliderFromWorld;
  std::array<ContactDetectionResult, 2> queries;
  for (int contact = 0; contact < isize(kSampleIndices); ++contact) {
    colliderFromWorld[contact] = TransformRT{Quaternion::FromAxisAngle(
        Normalize(Real3{2_r, 1_r, -1_r}), 0.5_r * static_cast<real>(contact + 1))};
    for (ContactDetectionResult& query : queries) {
      query.sampleIndices.push_back(kSampleIndices[contact]);
    }
    queries[1].jacColliderFromWorld.push_back(
        ToVMatrix3x3(colliderFromWorld[contact].GetRotation()));
  }
  queries[0].jacColliderFromWorld.push_back(queries[1].jacColliderFromWorld[0]);

  // A nonzero DoF offset checks that the DoF indices are offset.
  CDofOffset dofOffset;
  dofOffset.dofsOffset = 17;
  CCollJacs<CollRole::Colliding> collidingJacobians;
  for (ContactDetectionResult& query : queries) {
    collidingJacobians.emplace_back(
        /*isSync=*/false,
        &query,
        /*useContactSums=*/false,
        entt::null,
        /*collidingPartitionId=*/0);
  }
  auto setUpJacobians = [&] {
    SetupContactSkinCollidingJacobians(
        {},
        reg.get<CFemSurfaceDiscretization const>(entity),
        reg.get<CRootTransform const>(entity),
        dofOffset,
        skinningData,
        collidingJacobians);
  };
  setUpJacobians();

  // Each contact acts on the DoFs of its element, padded to the widest with the first one.
  auto const& elementColumns = skinningData.elementColumns;
  for (JacData const& jacData : collidingJacobians) {
    ContactJac const& jac = jacData.GetJacs()[0];
    ASSERT_EQ(isize(kSampleIndices), jac.nContacts);
    ASSERT_EQ(GetParam().expectedWidth, jac.nDoFsInternal);
    for (int contact = 0; contact < jac.nContacts; ++contact) {
      Span<int const> const dofs =
          elementColumns.ElementDofIndices(kSampleIndices[contact] / kSamplesPerElement);
      for (int column = 0; column < jac.nDoFsInternal; ++column) {
        int const dof = column < isize(dofs) ? dofs[column] : dofs[0];
        EXPECT_EQ(dofOffset.dofsOffset + dof, jac.Inds(contact)[column]);
      }
    }
  }

  // Setting up again over the recycled Jacobians, filled with nonzero values, gives the same ones,
  // so every entry is written, padding included.
  ContactJac& recycledJac = collidingJacobians[1].PrepareJacs(1).front();
  test::ContactJacSnapshot const firstSetup = test::SnapshotContactJac(recycledJac);
  for (int contact = 0; contact < recycledJac.nContacts; ++contact) {
    recycledJac.Jac(contact).SetConstant(1_r);
  }
  setUpJacobians();
  test::ExpectEqualContactJacSnapshots(firstSetup, test::SnapshotContactJac(recycledJac));

  auto const baseDisplacements = pose.value.displacements;
  auto const baseFrameAxes = pose.value.frameAxes;
  auto& stageStartPose = reg.get<CRodPose<TimeStep::StageStart>>(entity);
  auto const& samples = reg.get<CContactSamples<TimeStep::Current> const>(entity);
  auto const& stageStartSamples = reg.get<CContactSamples<TimeStep::StageStart> const>(entity);
  int const numDofs = pose.value.displacements.Rows();
  ColumnVector<real> dofDelta = ColumnVector<real>::Zero(numDofs);
  real constexpr kEpsilon = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-4_r;
  real constexpr kTolerance = MOCHI_USE_DOUBLE_PRECISION ? 1e-4_r : 1e-2_r;

  // Moves the current pose by delta along a DoF and the stage-start pose by -delta, then runs both
  // detection passes, which must each interpolate their samples from their own pose. The default
  // stage-start update runs first, while the skin nodes still hold the previous evaluation's poses,
  // and must match the stage-start pass.
  auto evaluatePerturbedPositions = [&](int dof, real delta) {
    for (auto [stepPose, stepDelta] :
         {std::pair{&pose.value, delta}, std::pair{&stageStartPose.value, -delta}}) {
      dofDelta.SetZero();
      dofDelta(dof) = stepDelta;
      rod::ApplyLieDeltaToPose(
          polylineMesh.nodes,
          baseDisplacements,
          MakeConstSpan(baseFrameAxes),
          dofDelta,
          stepPose->displacements,
          MakeSpan(stepPose->frameAxes));
    }

    for (auto [island] : reg.view<TagIsland>().each()) {
      auto const& descendants = reg.get<CIslandDescendants const>(island);
      UpdateStageStartDataPipeline(reg, descendants);
      DynamicArray<Real3> const defaultStageStartPositions(stageStartSamples.positions);
      CollisionDetectionPipeline<TimeStep::Current>(reg, descendants);
      CollisionDetectionPipeline<TimeStep::StageStart>(reg, descendants);
      EXPECT_SPAN_EQ(defaultStageStartPositions, stageStartSamples.positions);
    }
    return std::pair{
        DynamicArray<Real3>(samples.positions), DynamicArray<Real3>(stageStartSamples.positions)};
  };

  // Sample positions are local, so their derivatives map to the collider frame through the root.
  TransformRT const& worldFromLocal = reg.get<CRootTransform const>(entity).GetWorldFromLocal();
  for (int dof = 0; dof < numDofs; ++dof) {
    auto const [positionsPlus, stageStartPositionsMinus] =
        evaluatePerturbedPositions(dof, kEpsilon);
    auto const [positionsMinus, stageStartPositionsPlus] =
        evaluatePerturbedPositions(dof, -kEpsilon);
    for (int queryIndex = 0; queryIndex < isize(queries); ++queryIndex) {
      ContactJac const& jac = collidingJacobians[queryIndex].GetJacs()[0];
      for (int contact = 0; contact < jac.nContacts; ++contact) {
        int const sampleIndex = kSampleIndices[contact];
        TransformRT const colliderFromLocal =
            colliderFromWorld[queryIndex == 0 ? 0 : contact] * worldFromLocal;

        Real3 analytic{};
        for (int column = 0; column < jac.nDoFsInternal; ++column) {
          if (jac.Inds(contact)[column] == dofOffset.dofsOffset + dof) {
            for (int component = 0; component < 3; ++component) {
              analytic[component] += jac.Jac(contact)(component, column);
            }
          }
        }
        for (Real3 const difference :
             {positionsPlus[sampleIndex] - positionsMinus[sampleIndex],
              stageStartPositionsPlus[sampleIndex] - stageStartPositionsMinus[sampleIndex]}) {
          Real3 const finiteDifference =
              colliderFromLocal.TransformDirection(difference / (2_r * kEpsilon));
          for (int component = 0; component < 3; ++component) {
            EXPECT_NEAR(analytic[component], finiteDifference[component], kTolerance);
          }
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Layouts,
    MochiRodContactSkinCollidingJacobian,
    ::testing::Values(
        ContactSkinCollidingJacobianParam{"OneElement", ContactSkinLayout::OneElement, 8},
        ContactSkinCollidingJacobianParam{"TwoElements", ContactSkinLayout::TwoElements, 12},
        ContactSkinCollidingJacobianParam{"ClosedLoop", ContactSkinLayout::ClosedLoop, 8},
        ContactSkinCollidingJacobianParam{
            "BlendedClosedLoop",
            ContactSkinLayout::BlendedClosedLoop,
            16},
        ContactSkinCollidingJacobianParam{"WideStencil", ContactSkinLayout::WideStencil, 112}),
    [](::testing::TestParamInfo<ContactSkinCollidingJacobianParam> const& info) {
      return info.param.name;
    });

TEST_F(MochiRodSurfaceMeshes, ContactSkinJacobian_FiniteDifferenceConsistency_WideStencil) {
  UseWideStencilContactSkin();
  ShapeHandle shape = CreateRodShapeWithContactSkin();
  Actor* actor = CreateTestRodActorWithContactSkin(shape);
  VerifySkinningJacobianFDAtRefAndDeformed(actor);
}

TEST_F(
    MochiRodSurfaceMeshes,
    ResolveContactSkinningJacobian_FiniteDifferenceConsistency_ClosedLoop) {
  UseBlendedClosedLoopContactSkin();
  ShapeHandle shape = CreateRodShapeWithContactSkin(
      /*includeVisualMesh=*/false, /*isClosedLoop=*/true);
  Actor* actor = CreateTestRodActorWithContactSkin(shape);

  // The rod nodes of each row, in blocks of 4 DoFs. Consecutive elements share the node between
  // them. The node at the seam has two blocks.
  auto const& jacobian = GetRegistry().get<CContactSkinningData const>(GetEntity(actor)).jacobian;
  auto const getRodNodes = [&](int row) {
    DynamicArray<int> rodNodes;
    for (int i = 0; i < isize(jacobian.Indices(row)); i += fem::kNumRodFields) {
      rodNodes.push_back(jacobian.Indices(row)[i] / fem::kNumRodFields);
    }
    return rodNodes;
  };
  EXPECT_SPAN_EQ((DynamicArray<int>{0, 1, 3, 0}), getRodNodes(0));
  EXPECT_SPAN_EQ((DynamicArray<int>{0, 1, 2, 3, 0}), getRodNodes(1));
  EXPECT_SPAN_EQ((DynamicArray<int>{0, 1, 2, 3, 2, 3}), getRodNodes(2));

  VerifySkinningJacobianFDAtRefAndDeformed(actor);
}

// ============================================================================
// GenerateTubularRodModelData Tests
// ============================================================================

namespace {

class MochiRodTubularCrossSection : public test::MochiSceneTestBase {
 protected:
  static constexpr int kNumNodes = 5;
  static constexpr int kNumElements = kNumNodes - 1;
  static constexpr int kNumCrossSectionSegments = 8;

  DynamicArray<Real3> _nodes;
  DynamicArray<Real3> _frameAxes;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();

    // Straight rod along x-axis
    _nodes.reserve(kNumNodes);
    for (int i = 0; i < kNumNodes; ++i) {
      real const t = static_cast<real>(i) / static_cast<real>(kNumElements);
      _nodes.push_back(Real3{t, 0_r, 0_r});
    }
    _frameAxes.resize(kNumElements);
    Fill(MakeSpan(_frameAxes), Real3{0_r, 1_r, 0_r});
  }

  Actor* CreateRodActorFromShape(ShapeHandle shape, bool useContactSkin = false) {
    RodActorParams params;
    params.shape = shape;
    params.useContactSkin = useContactSkin;
    params.material.linearDensity = 1_r;
    params.material.linearRotationalInertia = 1_r;
    params.material.axialStiffness = 1e3_r;
    params.material.torsionalStiffness = 1e1_r;
    params.material.flexuralStiffness = {1e1_r, 1e1_r};
    return _scene->CreateRodActor(params, ErrorAssert{});
  }
};

TEST_F(MochiRodTubularCrossSection, TopologyMatchesExpected) {
  real constexpr kRadius = 0.01_r;
  for (int i = 0; i < kNumElements; ++i) {
    real const angle = static_cast<real>(i) * kPI / 6_r;
    _frameAxes[i] = Real3{0_r, Cos(angle), Sin(angle)};
  }
  ModelData const model = GenerateTubularRodModelData(
      _nodes, _frameAxes, kRadius, kNumCrossSectionSegments, /*isClosedLoop=*/false, ErrorAssert{});
  ASSERT_TRUE(model.elementFrameAxes.has_value());
  EXPECT_SPAN_EQ(*model.elementFrameAxes, Flatten(MakeConstSpan(_frameAxes)));
  EXPECT_FALSE(model.visualMesh.has_value());
  ASSERT_TRUE(model.contactSkinMesh.has_value());
  ASSERT_TRUE(model.contactSkinMesh->skinning.has_value());
  ShapeHandle shape = _scene->GetContext()->CreateModelShape(model, ErrorAssert{});
  ASSERT_TRUE(shape.IsValid());

  Actor* actor = CreateRodActorFromShape(shape);
  ASSERT_NE(actor, nullptr);

  actor->RegisterQuery(QueryType::VisualNodePositions, test::ExpectNotOK{});
  actor->RegisterQuery(QueryType::ContactSkinNodePositions, ErrorAssert{});
  _scene->Step(0_r);

  int const expectedSurfaceNodes = kNumCrossSectionSegments * (kNumElements + 2) + 2;
  auto positions = actor->GetContactSkinMeshNodePositionsLocal(ErrorAssert{});
  EXPECT_EQ(isize(positions), 3 * expectedSurfaceNodes);
  auto const ringNodes = Unflatten<Real3 const>(positions);
  for (int r = 0; r < kNumElements + 2; ++r) {
    int const element = Clamp(r - 1, 0, kNumElements - 1);
    Real3 const center = r == 0 ? _nodes[0]
        : r == kNumElements + 1 ? _nodes[kNumNodes - 1]
                                : 0.5_r * (_nodes[element] + _nodes[element + 1]);
    EXPECT_NEAR_EQ(ringNodes[r * kNumCrossSectionSegments], center + kRadius * _frameAxes[element]);
  }

  int const expectedTriangles =
      2 * kNumCrossSectionSegments * (kNumElements + 1) + 2 * kNumCrossSectionSegments;
  auto connectivity = actor->GetContactSkinMesh().connectivity;
  EXPECT_EQ(isize(connectivity) / 3, expectedTriangles);

  // Verify ring 0 vertices are at expected radius from centerline.
  // For a straight rod along the x-axis, the first ring is at node 0 and consists of
  // kNumCrossSectionSegments vertices. Each should be at distance kRadius from the
  // x-axis (i.e., sqrt(y² + z²) ≈ kRadius).
  for (int i = 0; i < kNumCrossSectionSegments; ++i) {
    int const vertexIndex = i;
    real const y = positions[3 * vertexIndex + 1];
    real const z = positions[3 * vertexIndex + 2];
    real const distFromAxis = Sqrt(Sqr(y) + Sqr(z));
    EXPECT_NEAR(kRadius, distFromAxis, kTolerance)
        << "Ring vertex " << i << " is not at expected radius from centerline";
  }

  auto& reg = GetRegistry();
  auto const centerlineEntity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
  EXPECT_TRUE(reg.all_of<CFemSegmentDiscretization>(centerlineEntity));
  EXPECT_FALSE(reg.all_of<TagUseDeformableContactSkin>(centerlineEntity));

  Actor* contactActor = CreateRodActorFromShape(shape, /*useContactSkin=*/true);
  auto const contactEntity = mochi::GetEntity(reg, contactActor->GetHandle(), test::ExpectOK{});
  EXPECT_TRUE((reg.all_of<TagUseDeformableContactSkin, CFemSurfaceDiscretization>(contactEntity)));
  EXPECT_FALSE(reg.all_of<CFemSegmentDiscretization>(contactEntity));
}

TEST_F(MochiRodTubularCrossSection, AutoGeneratedFrameAxes) {
  real constexpr kRadius = 0.01_r;
  ModelData const model = GenerateTubularRodModelData(
      _nodes, {}, kRadius, kNumCrossSectionSegments, /*isClosedLoop=*/false, ErrorAssert{});
  ASSERT_TRUE(model.elementFrameAxes.has_value());
  auto const axes = model::GenerateDiscreteBishopFrame(_nodes, false);
  EXPECT_SPAN_EQ(*model.elementFrameAxes, Flatten(MakeConstSpan(axes)));
  EXPECT_FALSE(model.visualMesh.has_value());
  ASSERT_TRUE(model.contactSkinMesh.has_value());
  ASSERT_TRUE(model.contactSkinMesh->skinning.has_value());
  ShapeHandle shape = _scene->GetContext()->CreateModelShape(model, ErrorAssert{});
  ASSERT_TRUE(shape.IsValid());

  Actor* actor = CreateRodActorFromShape(shape);
  ASSERT_NE(actor, nullptr);

  actor->RegisterQuery(QueryType::ContactSkinNodePositions, ErrorAssert{});
  _scene->Step(0_r);

  int const expectedSurfaceNodes = kNumCrossSectionSegments * (kNumElements + 2) + 2;
  auto positions = actor->GetContactSkinMeshNodePositionsLocal(ErrorAssert{});
  EXPECT_EQ(isize(positions), 3 * expectedSurfaceNodes);
  EXPECT_NEAR_EQ(Unflatten<Real3 const>(positions)[0], _nodes[0] + kRadius * axes[0]);
}

TEST_F(MochiRodTubularCrossSection, ClosedLoopTopologyMatchesExpected) {
  int constexpr kClosedLoopNumNodes = 6;
  real constexpr kRadius = 0.01_r;
  DynamicArray<Real3> nodes;
  nodes.reserve(kClosedLoopNumNodes);
  for (int i = 0; i < kClosedLoopNumNodes; ++i) {
    real const angle = 2_r * kPI * static_cast<real>(i) / static_cast<real>(kClosedLoopNumNodes);
    nodes.push_back(Real3{Cos(angle), 0_r, Sin(angle)});
  }

  ModelData const model = GenerateTubularRodModelData(
      nodes, {}, kRadius, kNumCrossSectionSegments, /*isClosedLoop=*/true, ErrorAssert{});
  EXPECT_FALSE(model.visualMesh.has_value());
  ASSERT_TRUE(model.contactSkinMesh.has_value());
  ASSERT_TRUE(model.contactSkinMesh->skinning.has_value());
  EXPECT_EQ(kNumCrossSectionSegments * kClosedLoopNumNodes, model.contactSkinMesh->GetNumNodes());
  EXPECT_EQ(
      2 * kNumCrossSectionSegments * kClosedLoopNumNodes, model.contactSkinMesh->GetNumElements());
}

TEST_F(MochiRodTubularCrossSection, InvalidRadiusErrors) {
  {
    test::ExpectNotOK error;
    (void)GenerateTubularRodModelData(
        _nodes, _frameAxes, 0_r, kNumCrossSectionSegments, /*isClosedLoop=*/false, error);
  }
  {
    test::ExpectNotOK error;
    (void)GenerateTubularRodModelData(
        _nodes, _frameAxes, -1_r, kNumCrossSectionSegments, /*isClosedLoop=*/false, error);
  }
  {
    test::ExpectNotOK error;
    (void)GenerateTubularRodModelData(
        _nodes,
        _frameAxes,
        std::numeric_limits<real>::infinity(),
        kNumCrossSectionSegments,
        /*isClosedLoop=*/false,
        error);
  }
  {
    test::ExpectNotOK error;
    (void)GenerateTubularRodModelData(
        _nodes,
        _frameAxes,
        std::numeric_limits<real>::quiet_NaN(),
        kNumCrossSectionSegments,
        /*isClosedLoop=*/false,
        error);
  }
}

TEST_F(MochiRodTubularCrossSection, InsufficientSegmentsErrors) {
  test::ExpectNotOK error;
  (void)GenerateTubularRodModelData(_nodes, _frameAxes, 0.01_r, 2, /*isClosedLoop=*/false, error);
}

TEST_F(MochiRodTubularCrossSection, InsufficientNodesErrors) {
  real constexpr kRadius = 0.01_r;
  {
    test::ExpectNotOK error;
    DynamicArray<Real3> emptyNodes;
    (void)GenerateTubularRodModelData(
        emptyNodes, {}, kRadius, kNumCrossSectionSegments, /*isClosedLoop=*/false, error);
  }
  {
    test::ExpectNotOK error;
    DynamicArray<Real3> singleNode = {Real3{0_r, 0_r, 0_r}};
    (void)GenerateTubularRodModelData(
        singleNode, {}, kRadius, kNumCrossSectionSegments, /*isClosedLoop=*/false, error);
  }
}

TEST_F(MochiRodTubularCrossSection, NonFiniteNodesErrors) {
  DynamicArray<Real3> nodes = _nodes;
  nodes[1][0] = std::numeric_limits<real>::quiet_NaN();
  for (Span<Real3 const> const axes :
       {Span<Real3 const>{}, MakeConstSpan(_frameAxes).subspan(0, kNumElements - 1)}) {
    ModelData const model = GenerateTubularRodModelData(
        nodes, axes, 0.01_r, kNumCrossSectionSegments, false, test::ExpectNotOK{});
    EXPECT_FALSE(model.mesh.has_value());
    EXPECT_FALSE(model.contactSkinMesh.has_value());
  }
}

TEST_F(MochiRodTubularCrossSection, InvalidFrameAxesErrors) {
  DynamicArray<Real3> const nonUnitAxes(kNumElements, Real3{0_r, 2_r, 0_r});
  for (Span<Real3 const> const axes :
       {MakeConstSpan(nonUnitAxes), MakeConstSpan(_frameAxes).subspan(0, kNumElements - 1)}) {
    ModelData const model = GenerateTubularRodModelData(
        _nodes, axes, 0.01_r, kNumCrossSectionSegments, false, test::ExpectNotOK{});
    EXPECT_FALSE(model.mesh.has_value());
    EXPECT_FALSE(model.contactSkinMesh.has_value());
  }
}

TEST_F(MochiRodTubularCrossSection, OversizedMeshErrors) {
  ModelData const model = GenerateTubularRodModelData(
      _nodes, {}, 0.01_r, std::numeric_limits<int>::max(), false, test::ExpectNotOK{});
  EXPECT_FALSE(model.mesh.has_value());
  EXPECT_FALSE(model.contactSkinMesh.has_value());
}

TEST_F(MochiRodTubularCrossSection, NonFiniteGeneratedCoordinatesErrors) {
  real const max = std::numeric_limits<real>::max();
  DynamicArray<Real3> const nodes = {Real3{max, 0_r, 0_r}, Real3{max, 0_r, 1_r}};
  ModelData const model =
      GenerateTubularRodModelData(nodes, {}, 0.1_r, 4, false, test::ExpectNotOK{});
  EXPECT_FALSE(model.mesh.has_value());
  EXPECT_FALSE(model.contactSkinMesh.has_value());
}

} // namespace

TEST_F(MochiRodSurfaceMeshes, UnskinnedVisualMeshModelDataRoundTrip) {
  ShapeHandle shape =
      CreateRodShapeWithVisualMesh(/*isClosedLoop=*/false, /*includeSkinning=*/false);

  auto* contextImpl = assert_cast<ContextImpl*>(_scene->GetContext());
  auto shapePtr = contextImpl->GetShapeSharedPtr(shape);
  ASSERT_NE(nullptr, shapePtr);
  ModelData modelData = shapePtr->GetModelData(ErrorAssert{});

  ASSERT_TRUE(modelData.visualMesh.has_value());
  EXPECT_FALSE(modelData.visualMesh->skinning.has_value());
  EXPECT_SPAN_EQ(Flatten(MakeConstSpan(_visNodePositions)), modelData.visualMesh->coordinates);
  EXPECT_SPAN_EQ(Flatten(MakeConstSpan(_visTriangles)), modelData.visualMesh->connectivity);

  ModelData expectedModelData = modelData;
  auto newShapePtr = ContextImpl::CreateShapeFromModelData(std::move(modelData), ErrorAssert{});
  ASSERT_NE(nullptr, newShapePtr);
  EXPECT_EQ(expectedModelData, newShapePtr->GetModelData(ErrorAssert{}));
}

TEST_IF_F(MOCHI_USE_HDF5, MochiRodSurfaceMeshes, Hdf5RoundTrip) {
  ShapeHandle shape = CreateRodShapeWithContactSkin();

  // Get model data from shape via internal API
  auto* contextImpl = assert_cast<ContextImpl*>(_scene->GetContext());
  auto shapePtr = contextImpl->GetShapeSharedPtr(shape);
  ASSERT_NE(shapePtr, nullptr);
  ModelData modelData = shapePtr->GetModelData(ErrorAssert{});

  // Verify visual mesh is present in model data
  ASSERT_TRUE(modelData.visualMesh.has_value());
  ASSERT_TRUE(modelData.visualMesh->skinning.has_value());
  EXPECT_EQ(modelData.visualMesh->skinning->weightsPerNode, _weightsPerNode);
  EXPECT_EQ(isize(modelData.visualMesh->skinning->indices), isize(_elementIndices));
  ASSERT_TRUE(modelData.contactSkinMesh.has_value());
  ASSERT_TRUE(modelData.contactSkinMesh->skinning.has_value());
  EXPECT_EQ(4, modelData.contactSkinMesh->GetNumNodes());
  EXPECT_EQ(2, modelData.contactSkinMesh->GetNumElements());

  // Create a new shape from the model data (round-trip)
  auto newShapePtr = ContextImpl::CreateShapeFromModelData(std::move(modelData), ErrorAssert{});
  auto newShape = contextImpl->RegisterShape(newShapePtr, ErrorAssert{});

  // Create an actor from the round-tripped shape and verify visual mesh queries work
  RodActorParams params;
  params.shape = newShape;
  params.material.linearDensity = 1_r;
  params.material.linearRotationalInertia = 1_r;
  params.material.axialStiffness = 1e3_r;
  params.material.torsionalStiffness = 1e1_r;
  params.material.flexuralStiffness = {1e1_r, 1e1_r};
  Actor* actor = _scene->CreateRodActor(params, ErrorAssert{});

  actor->RegisterQuery(QueryType::VisualNodePositions, ErrorAssert{});
  _scene->Step(0_r);

  auto positions = actor->GetVisualMeshNodePositionsLocal(ErrorAssert{});
  ASSERT_EQ(isize(positions), 3 * isize(_visNodePositions));
  for (int i = 0; i < isize(_visNodePositions); ++i) {
    for (int d = 0; d < 3; ++d) {
      EXPECT_NEAR(_visNodePositions[i][d], positions[3 * i + d], kTolerance)
          << "Node " << i << " component " << d;
    }
  }
}

TEST_F(MochiRodSurfaceMeshes, SkinningUnderRotation) {
  // Create a rod shape with a visual mesh
  ShapeHandle shape = CreateRodShapeWithVisualMesh();
  Actor* actor = CreateTestRodActor(shape);
  actor->RegisterQuery(QueryType::VisualNodePositions, ErrorAssert{});

  // Fix the first node and the rotation of the first element
  PinRodNode(_scene, actor, 0, _rodNodes[0]);
  FixRodElementRotation(_scene, actor, 0);

  // Fix the last node position at its reference position
  PinRodNode(_scene, actor, kNumNodes - 1, _rodNodes[kNumNodes - 1]);

  // Apply a torque to the middle nodes to induce twist
  real constexpr kTorque = 5_r;
  DynamicArray<int> torqueDofIndices;
  DynamicArray<real> torqueValues;
  for (int node = 1; node < kNumNodes - 1; ++node) {
    torqueDofIndices.push_back(4 * node + 3);
    torqueValues.push_back(kTorque);
  }
  actor->SetExternalForcesOnDofs(torqueDofIndices, torqueValues, ErrorAssert{});

  // Step to static equilibrium (quasi-static)
  _scene->SetGravity({0_r, 0_r, 0_r});

  // Quasistatic steps warn unless the scene uses backward Euler.
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  _scene->Step(std::numeric_limits<double>::infinity());

  // Query visual mesh positions
  auto positions = actor->GetVisualMeshNodePositionsLocal(ErrorAssert{});
  ASSERT_EQ(isize(positions), 3 * isize(_visNodePositions));

  // The visual mesh nodes are at element 1's midpoint.
  // After applying torque, the rod twists and frame axes rotate.
  // Visual nodes that were offset along the y-axis (frame axis direction) should now
  // have an offset that rotates in the y-z plane.

  // Node 0 was at midpoint (0.375, 0, 0) -- should remain approximately there
  EXPECT_NEAR(0.375_r, positions[0], kTolerance);
  EXPECT_NEAR(0_r, positions[1], kTolerance);
  EXPECT_NEAR(0_r, positions[2], kTolerance);

  // Nodes 1 and 2 were offset from the midpoint along frame axis and binormal.
  // After twist, the offset should have rotated around the x-axis.
  // Node 1 was at (0.375, 0.1, 0) -- the offset (0, 0.1, 0) should rotate.
  // Node 2 was at (0.375, 0, 0.1) -- the offset (0, 0, 0.1) should rotate.

  // Verify the x-coordinate remains at the midpoint
  EXPECT_NEAR(0.375_r, positions[3], kTolerance);
  EXPECT_NEAR(0.375_r, positions[6], kTolerance);

  // Compute offsets from the midpoint (node 0) for nodes 1 and 2
  Real3 const node0Pos{positions[0], positions[1], positions[2]};
  Real3 const node1Pos{positions[3], positions[4], positions[5]};
  Real3 const node2Pos{positions[6], positions[7], positions[8]};
  Real3 const offset1 = node1Pos - node0Pos;
  Real3 const offset2 = node2Pos - node0Pos;

  // Verify that the offset magnitudes are preserved (rotation doesn't change length)
  real const node1OffsetMag = Norm(offset1);
  real const node2OffsetMag = Norm(offset2);
  EXPECT_NEAR(0.1_r, node1OffsetMag, kTolerance) << "Node 1 offset magnitude should be preserved";
  EXPECT_NEAR(0.1_r, node2OffsetMag, kTolerance) << "Node 2 offset magnitude should be preserved";

  // Verify that nodes 1 and 2 have rotated: after twist, node 1 should have non-zero z offset
  // and node 2 should have non-zero y offset (both were zero initially).
  // With non-zero torque, there should be measurable rotation.
  real constexpr kRotationThreshold = 1e-4_r;
  EXPECT_GT(Abs(offset1[2]), kRotationThreshold)
      << "Node 1 z-offset should become non-zero after twist";
  EXPECT_GT(Abs(offset2[1]), kRotationThreshold)
      << "Node 2 y-offset should become non-zero after twist";
}

TEST_F(MochiRodSurfaceMeshes, DistinctVisualAndContactMeshesSupportMultiElementSkinning) {
  // Test with weightsPerNode = 2, where a visual node is blended across two elements.
  // Also validates skinning Jacobian sparsity with K>1 (exercises deduplication logic).

  // Create a simple visual mesh with one node at the junction between elements 0 and 1.
  // The node at x = 0.25 is exactly at the boundary between element 0 and element 1.
  // We'll blend it 50% from each element.
  // We need at least 3 nodes to form a valid (non-degenerate) triangle for the visual mesh.
  _visNodePositions = {
      Real3{0.25_r, 0.05_r, 0_r}, Real3{0.25_r, 0.06_r, 0_r}, Real3{0.25_r, 0.05_r, 0.01_r}};
  _visTriangles = {Int3{0, 1, 2}};
  _weightsPerNode = 2;
  // All 3 nodes blend 50% from element 0 and 50% from element 1.
  _elementIndices = {0, 1, 0, 1, 0, 1};
  _weights = {0.5_r, 0.5_r, 0.5_r, 0.5_r, 0.5_r, 0.5_r};

  ShapeHandle shape = CreateRodShapeWithContactSkin();
  Actor* actor = CreateTestRodActorWithContactSkin(shape);
  actor->RegisterQuery(QueryType::VisualNodePositions, ErrorAssert{});

  // At reference configuration, position should match the input
  _scene->Step(0_r);
  auto positions = actor->GetVisualMeshNodePositionsLocal(ErrorAssert{});
  ASSERT_EQ(isize(positions), 9); // 3 nodes × 3 components
  for (int n = 0; n < 3; ++n) {
    for (int d = 0; d < 3; ++d) {
      EXPECT_NEAR(_visNodePositions[n][d], positions[3 * n + d], kTolerance)
          << "Node " << n << " component " << d << " at reference config";
    }
  }

  // Validate skinning Jacobian sparsity for K=2 multi-element blending.
  // With K=2, each visual node depends on DoFs from 2 elements.
  // Elements 0 and 1 share rod node 1 (rod has 4 nodes: 0, 1, 2, 3).
  // Element 0 uses nodes 0, 1 and element 1 uses nodes 1, 2.
  // After deduplication, each visual node depends on nodes 0, 1, 2 → 12 DoFs (3 nodes × 4 DoFs).
  {
    auto& reg = GetRegistry();
    auto entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});

    auto const& contactSkin = reg.get<CContactSkinMesh const>(entity);
    auto const& rodEmbedding = reg.get<CRodContactSkinEmbedding const>(entity);
    auto const& polylineMesh = reg.get<CPolylineMesh const>(entity);
    auto const& basePose = reg.get<CRodPose<TimeStep::Current> const>(entity);

    CContactSkinningData skinningData;
    rod::InitializeContactSkinningJacobian(contactSkin, rodEmbedding, polylineMesh, skinningData);
    rod::ResolveContactSkinningJacobian(
        {}, contactSkin, rodEmbedding, polylineMesh, basePose, skinningData);

    auto const& jac = skinningData.jacobian;
    int const numSurfaceNodes = jac.Rows();
    EXPECT_EQ(numSurfaceNodes, 4);

    for (int i = 0; i < numSurfaceNodes; ++i) {
      int const nnz = isize(jac.Indices(i));
      EXPECT_EQ(nnz, 12) << "Surface node " << i << " should have 12 DoFs (3 nodes × 4 DoFs)";
    }

    VerifySkinningJacobianFD(actor);

    // The scale of the twist is the RMS distance from the rod.
    auto const& preconditionerParams =
        reg.get<CActorPreconditionerParams const>(entity).addNearbyAbsToDiagonalParams;
    EXPECT_NEAR_EQ(
        Sqrt((3_r * Sqr(0.05_r) + Sqr(0.06_r) + Sqr(0.01_r)) / 4_r),
        preconditionerParams.dofScales[fem::kRodThetaDofOffset]);
  }

  // Apply a small displacement to the middle node (node 1) to create different deformations
  // in elements 0 and 1.
  _scene->SetGravity({0_r, 0_r, 0_r});
  // Fix nodes 0, 2, 3 at reference position, and the rotation of the last element, which spans
  // nodes 2 and 3, to remove the rigid spinning mode.
  for (int node : {0, 2, 3}) {
    PinRodNode(_scene, actor, node, _rodNodes[node]);
  }
  FixRodElementRotation(_scene, actor, 2);
  // Move node 1 slightly in the y direction
  real constexpr kDisplacement = 0.02_r;
  PinRodNode(_scene, actor, 1, _rodNodes[1] + Real3{0_r, kDisplacement, 0_r});

  TransformRT const worldFromLocalInitial = actor->GetRootTransform();
  _scene->Step(1e6_r);

  positions = actor->GetVisualMeshNodePositionsLocal(ErrorAssert{});
  ASSERT_EQ(isize(positions), 9); // 3 nodes × 3 components
  Real3 const firstVisualNode = test::GetInitialFromCurrentLocal(*actor, worldFromLocalInitial)
                                    .TransformPoint(Unflatten<Real3 const>(positions)[0]);

  // The visual nodes at the junction should be the weighted average of the two element
  // reconstructions. Since node 1 moved in y, the visual nodes should also move in y,
  // with the amount depending on the local coordinate within each element's frame.
  // The key assertion is that the blending produces a reasonable result that differs
  // from the single-element case.
  EXPECT_NEAR(0.25_r, firstVisualNode[0], kTolerance) << "x-position should be preserved";
  EXPECT_GT(firstVisualNode[1], _visNodePositions[0][1])
      << "y-position should increase due to node 1 displacement";
}

// ============================================================================
// Rod Contact-Skin Contact Tests
// ============================================================================

struct RodSurfaceContactTestParams {
  bool boxIsStatic = false;
};

// Covers the contact skin against both asynchronous static contact and same-island dynamic contact.
class MochiRodContactSkinOnBox : public test::MochiSceneTestBase,
                                 public ::testing::WithParamInterface<RodSurfaceContactTestParams> {
 protected:
  static constexpr int kNumNodes = 17;
  static constexpr int kNumElements = kNumNodes - 1;
  static constexpr real kLength = 1_r;
  static constexpr real kRadius = 0.02_r;
  static constexpr int kNumCrossSectionSegments = 16;
  static constexpr real kDensity = 1e3_r;
  static constexpr real kYoungsModulus = 1e5_r;
  static constexpr real kShearModulus = 1e5_r;
  static constexpr real kGravity = -10_r;
  static constexpr real kTimeStep = 1e-2_r;
  // Need stiffer-than-default contact to precisely assert on expected effect of offsetting contact
  // by skin mesh radius.
  static constexpr real kPenaltyCoefficient = 1e11_r;
  static constexpr real kBoxHeight = 0.5_r;
  static constexpr Real3 kBoxSize{2_r, kBoxHeight, 2_r};
  static constexpr real kBoxDensity = 1e4_r;
  static constexpr real kRodInitialHeight = kBoxHeight + 0.1_r;

  Actor* _rodActor = nullptr;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();

    // The at-rest force-balance check (to 0.1%) relies on backward Euler's damping.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);

    _scene->SetGravity(Real3{0_r, kGravity, 0_r});

    // Create the rod above the box
    DynamicArray<Real3> nodes;
    DynamicArray<Real3> frameAxes;
    nodes.reserve(kNumNodes);
    frameAxes.reserve(kNumElements);

    for (int i = 0; i < kNumNodes; ++i) {
      real const t = static_cast<real>(i) / static_cast<real>(kNumNodes - 1);
      nodes.push_back(Real3{t * kLength, kRodInitialHeight, 0_r});
      if (i < kNumNodes - 1) {
        frameAxes.push_back(Real3{0_r, 1_r, 0_r});
      }
    }

    RodActorParams rodParams;
    rodParams.name = "TestRod";
    ModelData const model = GenerateTubularRodModelData(
        nodes, frameAxes, kRadius, kNumCrossSectionSegments, /*isClosedLoop=*/false, ErrorAssert{});
    rodParams.shape = _scene->GetContext()->CreateModelShape(model, ErrorAssert{});
    rodParams.useContactSkin = true;
    rodParams.contact.penaltyCoefficient = kPenaltyCoefficient;

    real const area = kPI * Sqr(kRadius);
    real const polarMomentOfInertia = 0.5_r * kPI * Pow(kRadius, 4);
    rodParams.material.linearDensity = kDensity * area;
    rodParams.material.linearRotationalInertia = kDensity * polarMomentOfInertia;
    rodParams.material.axialStiffness = area * kYoungsModulus;
    rodParams.material.flexuralStiffness =
        kYoungsModulus * Real2{0.25_r * kPI * Pow(kRadius, 4), 0.25_r * kPI * Pow(kRadius, 4)};
    real const torsionConstant = 0.5_r * kPI * Pow(kRadius, 4);
    rodParams.material.torsionalStiffness = kShearModulus * torsionConstant;

    _rodActor = _scene->CreateRodActor(rodParams, ErrorAssert{});
    ASSERT_NE(_rodActor, nullptr);
    _rodActor->RegisterQuery(QueryType::TotalContactForce, ErrorAssert{});

    // Create ground plane
    Real3 const planeNormal = Real3{0_r, 1_r, 0_r};
    auto planeShape = _scene->GetContext()->CreatePlaneShape(planeNormal, 0_r, ErrorAssert{});
    RigidActorParams planeParams;
    planeParams.name = "Ground";
    planeParams.isStatic = true;
    planeParams.shape = planeShape;
    planeParams.colliderType = ColliderType::Plane;
    planeParams.contact.penaltyCoefficient = kPenaltyCoefficient;
    _scene->CreateRigidActor(planeParams, ErrorAssert{});

    // Create box on top of the ground plane (static or dynamic based on test parameter)
    auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube(kBoxSize);
    auto boxShape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    RigidActorParams boxParams;
    boxParams.name = "Box";
    boxParams.shape = boxShape;
    boxParams.colliderType = ColliderType::Box;
    boxParams.isStatic = GetParam().boxIsStatic;
    boxParams.worldFromLocal.SetTranslation(Real3{-0.5_r, 0_r, -1_r});
    boxParams.contact.penaltyCoefficient = kPenaltyCoefficient;
    if (!GetParam().boxIsStatic) {
      boxParams.density = kBoxDensity;
    }
    _scene->CreateRigidActor(boxParams, ErrorAssert{});
  }

  void TearDown() override {
    _scene->DestroyActor(_rodActor);
    test::MochiSceneTestBase::TearDown();
  }
};

TEST_P(MochiRodContactSkinOnBox, RodSettlesOnBox) {
  int constexpr kNumSteps = 250;
  TransformRT const worldFromLocalInitial = _rodActor->GetRootTransform();
  for (int step = 0; step < kNumSteps; ++step) {
    _scene->Step(kTimeStep);
  }

  // Read rod DOFs and compute the minimum y-coordinate of the centerline nodes
  DynamicArray<real> const dofs = test::GetDofValuesRelativeToInitialFrame(
      *_rodActor, worldFromLocalInitial, fem::kNumRodFields);

  real minY = std::numeric_limits<real>::max();
  for (int i = 0; i < kNumNodes; ++i) {
    // Rod DoFs: [dx0, dy0, dz0, twist0, dx1, dy1, dz1, twist1, ...]
    real const defY = kRodInitialHeight + dofs[4 * i + 1];
    minY = Min(minY, defY);
  }

  // Verify the total contact force balances the rod's weight. In double precision, the only source
  // of error is solver convergence, so a tight tolerance is appropriate. In single precision,
  // position round-off is comparable to the penetration depth under this stiff penalty, which
  // perturbs the force by up to ~0.1%.
  Real3 const contactForce = _rodActor->GetContactForceWorld(ErrorAssert{});
  real const expectedWeight = kDensity * kPI * Sqr(kRadius) * kLength * (-kGravity);
  real constexpr kForceRelativeTolerance = MOCHI_USE_DOUBLE_PRECISION ? 1e-3_r : 2e-3_r;
  EXPECT_NEAR(contactForce[1], expectedWeight, kForceRelativeTolerance * expectedWeight)
      << "Contact force y-component should balance the rod weight";

  // The rod should settle on the box. With contact-skin contact and radius kRadius,
  // the centerline should be approximately kRadius (plus contact threshold) above the
  // box top surface. A loose relative tolerance accounts for finite penalty stiffness
  // and geometric discretization of the tubular contact skin.
  real constexpr kHeightRelativeTolerance = 0.1_r;
  real constexpr kExpectedHeight = kBoxHeight + kRadius + ContactParams{}.penaltyThresholdDefault;
  EXPECT_NEAR(minY, kExpectedHeight, kHeightRelativeTolerance * (kExpectedHeight - kBoxHeight))
      << "Rod centerline should settle at approximately kRadius above the box top";
  EXPECT_GT(minY, kBoxHeight) << "Rod centerline should be above the box top";
}

INSTANTIATE_TEST_SUITE_P(
    SurfaceAndBoxType,
    MochiRodContactSkinOnBox,
    ::testing::Values(RodSurfaceContactTestParams{false}, RodSurfaceContactTestParams{true}),
    [](::testing::TestParamInfo<RodSurfaceContactTestParams> const& info) {
      return info.param.boxIsStatic ? "StaticBox" : "DynamicBox";
    });

// =============================================================================
// Periodic (closed-loop) rod tests
// =============================================================================

TEST(MochiClosedLoopRod, StencilGeneration) {
  // Test that periodic stencil generation produces uniform 3-node stencils with modular wrapping
  int constexpr kNumNodes = 5;
  auto const [connectivity, stencil] =
      GenerateRodConnectivityAndStencil(kNumNodes, /*isClosedLoop=*/true);

  // All nodes should have exactly 3-node stencils
  for (int i = 0; i < kNumNodes; ++i) {
    auto const row = connectivity[i];
    EXPECT_EQ(isize(row), 3) << "Closed-loop rod: all stencils need 3 nodes (node " << i << ")";
    EXPECT_EQ(row[0], i);
    EXPECT_EQ(row[1], (i + 1) % kNumNodes);
    EXPECT_EQ(row[2], (i + 2) % kNumNodes);
  }
}

TEST(MochiClosedLoopRod, StencilGenerationOpen) {
  // Verify that open-polyline stencils are unchanged
  int constexpr kNumNodes = 5;
  auto const [connectivity, stencil] =
      GenerateRodConnectivityAndStencil(kNumNodes, /*isClosedLoop=*/false);

  // First node: 3 entries [0, 1, 2]
  EXPECT_EQ(isize(connectivity[0]), 3);
  // Second-to-last node: 2 entries [3, 4]
  EXPECT_EQ(isize(connectivity[kNumNodes - 2]), 2);
  // Last node: 1 entry [4]
  EXPECT_EQ(isize(connectivity[kNumNodes - 1]), 1);
}

// ============================================================================
// Rod actor creation validation
// ============================================================================

class MochiRodActorValidationTest : public test::MochiSceneTestBase {};

TEST_F(MochiRodActorValidationTest, CreationRejectsInvalidContactParams) {
  DynamicArray<Real3> const nodes{{0_r, 0_r, 0_r}, {1_r, 0_r, 0_r}};
  DynamicArray<Real3> const frameAxes{Real3{0_r, 1_r, 0_r}};
  ShapeHandle const shape = CreatePolylineShape(
      _scene->GetContext(), nodes, frameAxes, /*isClosedLoop=*/false, test::ExpectOK{});
  RodActorParams params;
  params.shape = shape;
  params.contact.penaltyThresholdDefault = std::numeric_limits<real>::infinity();

  EXPECT_EQ(nullptr, _scene->CreateRodActor(params, test::ExpectNotOK{}));
}

class MochiClosedLoopRodActorTest : public test::MochiSceneTestBase {};

TEST_F(MochiClosedLoopRodActorTest, CreateAndStep) {
  // Create a closed-loop rod actor and verify it can be stepped without errors
  int constexpr kNumNodes = 8;
  real constexpr kRadius = 0.5_r;

  DynamicArray<Real3> nodes;
  nodes.reserve(kNumNodes);
  for (int i = 0; i < kNumNodes; ++i) {
    real const theta = 2_r * kPI * static_cast<real>(i) / static_cast<real>(kNumNodes);
    nodes.push_back(Real3{kRadius * Cos(theta), 0_r, kRadius * Sin(theta)});
  }

  RodActorParams actorParams;
  actorParams.name = "ClosedLoopRod";
  actorParams.shape =
      CreatePolylineShape(_scene->GetContext(), nodes, {}, /*isClosedLoop=*/true, ErrorAssert{});

  real constexpr kCrossSectionRadius = 0.01_r;
  real constexpr kArea = kPI * Sqr(kCrossSectionRadius);
  actorParams.material.linearDensity = 1000_r * kArea;
  actorParams.material.linearRotationalInertia = 1000_r * 0.5_r * kPI * Pow(kCrossSectionRadius, 4);
  actorParams.material.axialStiffness = 1e6_r * kArea;
  actorParams.material.flexuralStiffness = 1e6_r *
      Real2{0.25_r * kPI * Pow(kCrossSectionRadius, 4), 0.25_r * kPI * Pow(kCrossSectionRadius, 4)};
  actorParams.material.torsionalStiffness = 1e6_r * 0.5_r * kPI * Pow(kCrossSectionRadius, 4);

  Actor* actor = _scene->CreateRodActor(actorParams, ErrorAssert{});
  ASSERT_NE(actor, nullptr);

  // Verify element count = node count for closed-loop rods
  EXPECT_EQ(actor->GetMesh().GetNumElements(), kNumNodes);

  // Step the simulation. Hang the rod from a node, so that it deforms.
  PinRodNode(_scene, actor, 0, nodes[0]);
  _scene->SetGravity(Real3{0_r, -10_r, 0_r});
  if (MOCHI_USE_DOUBLE_PRECISION) {
    UseOneCGIteration(_scene);
  }
  auto const& reg = GetRegistry();
  for (int i = 0; i < 5; ++i) {
    _scene->Step(0.01_r);
    for (ecs::Entity const island : reg.view<CIslandSolverStats const>()) {
      for (auto const& stage : reg.get<CIslandSolverStats const>(island).stages) {
        EXPECT_EQ(LinearSolverConvergenceStatus::Converged, stage.worstLinearConvergence);
      }
    }
  }
}

// The actor stores the bending and twist of its rest shape. With wrong ones, this irregular rod
// would move.
TEST_F(MochiClosedLoopRodActorTest, StaysInRestShape) {
  DynamicArray<Real3> const nodes = {
      {0_r, 0_r, 0_r}, {1_r, 0_r, 0_r}, {2_r, 1_r, 0_r}, {2_r, 2_r, 1_r}, {0_r, 2_r, 1_r}};
  for (bool const isClosedLoop : {false, true}) {
    auto const shape = CreatePolylineShape(
        _scene->GetContext(), nodes, /*elementFrameAxes*/ {}, isClosedLoop, test::ExpectOK{});
    // Make the residual from a misindexed reference exceed the solver tolerance.
    Actor* const rod = _scene->CreateRodActor(
        {.shape = shape,
         .material = {.torsionalStiffness = 1_r, .flexuralStiffness = {1_r, 1_r}},
         .hasGravity = false},
        test::ExpectOK{});
    ASSERT_NE(rod, nullptr);
    _scene->Step(0.1_r);
    for (real const u : test::GetDofValues(*rod)) {
      EXPECT_NEAR(0_r, u, 1e-6_r);
    }
    _scene->DestroyActor(rod);
  }
}

TEST_F(MochiClosedLoopRodActorTest, MassDistribution) {
  // Create a closed-loop rod actor (circular ring) and verify total mass and nodal mass
  // distribution
  int constexpr kNumNodes = 8;
  real constexpr kRadius = 0.5_r;
  real constexpr kLinearDensity = 100_r;

  DynamicArray<Real3> nodes;
  nodes.reserve(kNumNodes);
  for (int i = 0; i < kNumNodes; ++i) {
    real const theta = 2_r * kPI * static_cast<real>(i) / static_cast<real>(kNumNodes);
    nodes.push_back(Real3{kRadius * Cos(theta), 0_r, kRadius * Sin(theta)});
  }

  RodActorParams actorParams;
  actorParams.shape =
      CreatePolylineShape(_scene->GetContext(), nodes, {}, /*isClosedLoop=*/true, ErrorAssert{});
  actorParams.material.linearDensity = kLinearDensity;

  Actor* actor = _scene->CreateRodActor(actorParams, ErrorAssert{});
  ASSERT_NE(actor, nullptr);

  // Compute expected total length (circumference of the regular polygon)
  auto& reg = GetRegistry();
  auto entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
  auto const& mesh = reg.get<CPolylineMesh const>(entity);
  real expectedTotalLength = 0_r;
  for (int i = 0; i < kNumNodes; ++i) {
    Int2 const en = mesh.ElementNodes(i);
    expectedTotalLength += Norm(mesh.nodes[en[1]] - mesh.nodes[en[0]]);
  }

  // Verify total mass
  real const expectedTotalMass = kLinearDensity * expectedTotalLength;
  EXPECT_NEAR(actor->GetMass(test::ExpectOK{}), expectedTotalMass, 1e-4_r * expectedTotalMass);

  // Verify all nodal masses are equal (circular ring with equal-sized elements)
  auto const& nodalMasses = reg.get<CNodalMasses const>(entity);
  ASSERT_EQ(isize(nodalMasses.values), kNumNodes);
  real const expectedNodalMass = expectedTotalMass / static_cast<real>(kNumNodes);
  for (int i = 0; i < kNumNodes; ++i) {
    EXPECT_NEAR(nodalMasses.values[i], expectedNodalMass, 1e-4_r * expectedNodalMass)
        << "Nodal mass mismatch at node " << i;
  }
}

TEST_F(MochiClosedLoopRodActorTest, ContactSamplesAndAssemblyUseTheSameOrderedSegments) {
  DynamicArray<Real3> const nodes = {
      Real3{0_r, 0_r, 0_r}, Real3{1_r, 0_r, 0_r}, Real3{1_r, 1_r, 0_r}, Real3{0_r, 1_r, 0_r}};
  auto& reg = GetRegistry();
  for (bool const closed : {false, true}) {
    RodActorParams params;
    params.shape = CreatePolylineShape(_scene->GetContext(), nodes, {}, closed, test::ExpectOK{});
    Actor* const actor = _scene->CreateRodActor(params, test::ExpectOK{});
    ASSERT_NE(actor, nullptr);
    auto const entity = mochi::GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
    auto const& l2g = reg.get<CContactLocal2GlobalMap const>(entity);
    auto const& nbs = reg.get<CContactNodalBasedStructure const>(entity);
    int const numSegments = closed ? 4 : 3;
    ASSERT_EQ(l2g.GetNumElements(), numSegments);
    ASSERT_EQ(nbs.NumElements(), numSegments);
    reg.get<CFemSegmentDiscretization const>(entity).Visit([&](auto const& disc) {
      ASSERT_EQ(isize(disc.femElements), numSegments);
      for (int e = 0; e < numSegments; ++e) {
        Int2 const expected{e, (e + 1) % isize(nodes)};
        ASSERT_EQ(l2g.GetElementSize(e), 2 * fem::kNumRodFields);
        Int2 assembled;
        l2g.GetElementNodes(e, assembled);
        EXPECT_EQ(assembled, expected);
        EXPECT_SPAN_EQ(expected, nbs.GetEleNodes(e));
        EXPECT_EQ(disc.femElements[e].Nodes(), expected);
      }
    });
  }
}

TEST_F(MochiClosedLoopRodActorTest, GetShapeMeshEncodesPeriodicityViaConnectivity) {
  // Periodicity is now exposed through the connectivity array returned by
  // Context::GetShapeMesh. Closed-loop polylines: 2 * numNodes entries; open: 2 * (numNodes - 1).
  int constexpr kNumNodes = 6;
  real constexpr kRadius = 0.5_r;

  DynamicArray<Real3> nodes;
  nodes.reserve(kNumNodes);
  for (int i = 0; i < kNumNodes; ++i) {
    real const theta = 2_r * kPI * static_cast<real>(i) / static_cast<real>(kNumNodes);
    nodes.push_back(Real3{kRadius * Cos(theta), 0_r, kRadius * Sin(theta)});
  }

  ShapeHandle const periodicShape =
      CreatePolylineShape(_scene->GetContext(), nodes, {}, /*isClosedLoop=*/true, ErrorAssert{});
  MeshDataView const periodicView =
      _scene->GetContext()->GetShapeMesh(periodicShape, ErrorAssert{});
  ASSERT_EQ(periodicView.nodesPerElement, 2);
  EXPECT_EQ(isize(periodicView.connectivity), 2 * kNumNodes);
  EXPECT_EQ(periodicView.connectivity[2 * (kNumNodes - 1) + 1], 0);

  ShapeHandle const openShape =
      CreatePolylineShape(_scene->GetContext(), nodes, {}, /*isClosedLoop=*/false, ErrorAssert{});
  MeshDataView const openView = _scene->GetContext()->GetShapeMesh(openShape, ErrorAssert{});
  ASSERT_EQ(openView.nodesPerElement, 2);
  EXPECT_EQ(isize(openView.connectivity), 2 * (kNumNodes - 1));
}

TEST_P(MochiRodActorStraightRodScene, ExternalForceEnergyResidualConsistency) {
  int constexpr kNumNodes = 5;
  int const lastNode = kNumNodes - 1;

  // Apply external forces on displacement DOFs (world coords) and a twist DOF.
  Real3 const forceWorldDir = _worldFromLocal.TransformDirection(Real3{0.3_r, -0.5_r, 0.7_r});
  DynamicArray<int> forceDofs;
  DynamicArray<real> forceValues;
  for (int d = 0; d < fem::kRodThetaDofOffset; ++d) {
    forceDofs.push_back(fem::kNumRodFields * lastNode + d);
    forceValues.push_back(10_r * forceWorldDir[d]);
  }
  forceDofs.push_back(fem::kNumRodFields * 1 + fem::kRodThetaDofOffset);
  forceValues.push_back(5_r);
  _actor->SetExternalForcesOnDofs(forceDofs, forceValues, ErrorAssert{});

  _scene->Step(0.01_r);

  auto& reg = GetRegistry();
  auto entity = mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{});

  // Assemble baseline objective and residual.
  AssemblyParams const params{.assemObj = true, .assemRes = true, .assemDRes = false};
  ecs::InvokeOnEntity(rod::AssembleBody, reg, entity, std::cref(params));

  auto const& snle = reg.get<CActorSnle const>(entity);
  ColumnVector<real> const r0(snle.fullResidual);

  // Finite-difference verification: dE/du_i ≈ R_i for each DOF.
  // Perturbations use ApplyLieDeltaToPose to keep displacements and frame axes consistent.
  AssemblyParams const objOnly{.assemObj = true, .assemRes = false, .assemDRes = false};
  auto& currPose = reg.get<CRodPose<TimeStep::Current>>(entity);
  auto const& polylineMesh = reg.get<CPolylineMesh const>(entity);
  int const numDofs = r0.Rows();
  int const numElements = polylineMesh.NumElements();

  // Save baseline pose.
  ColumnVector<real> const baseDisp(currPose.value.displacements);
  DynamicArray<Real3> const baseAxes(currPose.value.frameAxes);

  real constexpr kEps = MOCHI_USE_DOUBLE_PRECISION ? 1e-7_r : 1e-4_r;
  real constexpr kRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-5_r : 2e-2_r;

  ColumnVector<real> dofDelta = ColumnVector<real>::Zero(numDofs);
  ColumnVector<real> pertDisp(numDofs);
  DynamicArray<Real3> pertAxes(numElements);

  auto const evalObjAt = [&](real eps, int dof) {
    dofDelta(dof) = eps;
    rod::ApplyLieDeltaToPose(
        polylineMesh.nodes,
        baseDisp,
        MakeConstSpan(baseAxes),
        dofDelta,
        pertDisp,
        MakeSpan(pertAxes));
    currPose.value.displacements = pertDisp;
    currPose.value.frameAxes = pertAxes;
    ecs::InvokeOnEntity(rod::AssembleBody, reg, entity, std::cref(objOnly));
    dofDelta(dof) = 0_r;
    return snle.objective;
  };

  for (int i = 0; i < numDofs; ++i) {
    double const ePlus = evalObjAt(kEps, i);
    double const eMinus = evalObjAt(-kEps, i);

    double const fdGrad = (ePlus - eMinus) / (2.0 * static_cast<double>(kEps));
    double const scale = Max(1.0, Max(Abs(fdGrad), Abs(double(r0[i]))));
    EXPECT_NEAR(fdGrad, double(r0[i]), double(kRelTol) * scale) << "DOF " << i;
  }

  // At the stage start, the external forces and gravity contribute no energy.
  currPose.value.displacements = baseDisp;
  currPose.value.frameAxes = baseAxes;
  reg.get<CRodPose<TimeStep::StageStart>>(entity).value.displacements = baseDisp;
  ecs::InvokeOnEntity(rod::AssembleBody, reg, entity, std::cref(objOnly));
  double const objective = snle.objective;
  _actor->ClearExternalForces();
  _scene->SetGravity({0_r, 0_r, 0_r});
  ecs::InvokeOnEntity(rod::AssembleBody, reg, entity, std::cref(objOnly));
  EXPECT_EQ(objective, snle.objective);
}

// Builds `numNodes` points equally spaced by `angleStep` (signed) on a circle of `radius` in the XY
// plane. Pass angleStep = 2*pi/numNodes for a closed regular polygon; negative for clockwise.
static DynamicArray<Real3> CircularPolyline(int numNodes, real radius, real angleStep) {
  DynamicArray<Real3> nodes(numNodes);
  for (int i = 0; i < numNodes; ++i) {
    real const theta = angleStep * static_cast<real>(i);
    nodes[i] = Real3{radius * Cos(theta), radius * Sin(theta), 0_r};
  }
  return nodes;
}

// Verifies curvature binormals for equally-spaced circular samples against the analytical value:
// every node (interior, or all nodes for a closed loop) equals (0, 0, sign/(radius*cos(angle/2)));
// open-loop endpoints are zero. The cross product of consecutive CCW edges points along +Z.
static void
ExpectCircularCurvature(Span<Real3 const> nodes, bool isClosedLoop, real radius, real angleStep) {
  int const numNodes = isize(nodes);
  DynamicArray<Real3> out(numNodes);
  rod::ComputeRodNodeCurvatureBinormals(nodes, isClosedLoop, MakeSpan(out));

  Real3 const expected{0_r, 0_r, Sign(angleStep) / (radius * Cos(0.5_r * angleStep))};
  for (int i = 0; i < numNodes; ++i) {
    real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-12_r : 1e-4_r;
    bool const isOpenEndpoint = !isClosedLoop && (i == 0 || i == numNodes - 1);
    EXPECT_NEAR_TOL(out[i], isOpenEndpoint ? Real3{} : expected, kTol);
  }
}

// Closed regular polygon: every node, including node 0 and the last node (which rely on modular
// wraparound indexing), matches the analytical curvature 1/(R*cos(pi/N)).
TEST(RodCurvatureBinormal, ClosedRegularPolygonMatchesAnalyticalCurvature) {
  int constexpr kNumNodes = 6;
  real constexpr kRadius = 2_r;
  real constexpr kAngleStep = 2_r * kPI / static_cast<real>(kNumNodes);
  auto const nodes = CircularPolyline(kNumNodes, kRadius, kAngleStep);
  ExpectCircularCurvature(MakeConstSpan(nodes), /*isClosedLoop*/ true, kRadius, kAngleStep);
}

// Open circular arc: interior nodes match the analytical curvature; both endpoints are zero.
TEST(RodCurvatureBinormal, OpenArcZeroesEndpointsAndMatchesInterior) {
  int constexpr kNumNodes = 5;
  real constexpr kRadius = 1.5_r;
  real constexpr kAngleStep = kPI / 12_r;
  auto const nodes = CircularPolyline(kNumNodes, kRadius, kAngleStep);
  ExpectCircularCurvature(MakeConstSpan(nodes), /*isClosedLoop*/ false, kRadius, kAngleStep);
}

// Reversing the winding (clockwise) flips the binormal direction.
TEST(RodCurvatureBinormal, ReversedWindingFlipsSign) {
  int constexpr kNumNodes = 6;
  real constexpr kRadius = 2_r;
  real constexpr kAngleStep = -2_r * kPI / static_cast<real>(kNumNodes);
  auto const nodes = CircularPolyline(kNumNodes, kRadius, kAngleStep);
  ExpectCircularCurvature(MakeConstSpan(nodes), /*isClosedLoop*/ true, kRadius, kAngleStep);
}

// Single 90-degree corner (open, 3 nodes): hand-computed binormal, zero at the two endpoints.
// e0=(1,0,0), e1=(0,1,0): kappa_b = 2*(e0 x e1)/(1 + e0.e1) = (0,0,2); averaged length L = 1.
TEST(RodCurvatureBinormal, SingleCornerMatchesHandComputedValue) {
  DynamicArray<Real3> const nodes{{-1_r, 0_r, 0_r}, {0_r, 0_r, 0_r}, {0_r, 1_r, 0_r}};
  DynamicArray<Real3> out(3);
  rod::ComputeRodNodeCurvatureBinormals(
      MakeConstSpan(nodes), /*isClosedLoop*/ false, MakeSpan(out));
  real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-12_r : 1e-6_r;
  EXPECT_NEAR_TOL(out[0], Real3{}, kTol);
  EXPECT_NEAR_TOL(out[1], (Real3{0_r, 0_r, 2_r}), kTol);
  EXPECT_NEAR_TOL(out[2], Real3{}, kTol);
}

// A straight (collinear) polyline has zero curvature at every node.
TEST(RodCurvatureBinormal, StraightLineHasZeroCurvature) {
  DynamicArray<Real3> const nodes{
      {0_r, 0_r, 0_r}, {1_r, 0_r, 0_r}, {2_r, 0_r, 0_r}, {3_r, 0_r, 0_r}};
  DynamicArray<Real3> out(4);
  rod::ComputeRodNodeCurvatureBinormals(
      MakeConstSpan(nodes), /*isClosedLoop*/ false, MakeSpan(out));
  real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-12_r : 1e-6_r;
  for (auto const& k : out) {
    EXPECT_NEAR_TOL(k, Real3{}, kTol);
  }
}

// ============================================================================
// Rod damping (actor-level)
// ============================================================================

namespace {

// Fixture providing helpers to build straight rods and run damped/undamped single steps.
class MochiRodDampingTest : public test::MochiSceneTestBase {
 protected:
  // Straight rod of `numNodes` nodes spaced 1 m along +x, with the given material.
  Actor* CreateStraightRod(int numNodes, RodMaterialParams const& material) {
    DynamicArray<Real3> nodes;
    for (int i = 0; i < numNodes; ++i) {
      nodes.push_back(Real3{static_cast<real>(i), 0_r, 0_r});
    }
    DynamicArray<Real3> const frameAxes(numNodes - 1, Real3{0_r, 1_r, 0_r});
    ShapeHandle const shape = CreatePolylineShape(
        _scene->GetContext(), nodes, frameAxes, /*isClosedLoop=*/false, ErrorAssert{});
    RodActorParams params;
    params.shape = shape;
    params.material = material;
    // These tests have no colliders. A lower penalty avoids the warning for long or light rods.
    params.contact.penaltyCoefficient = 1e6_r;
    return _scene->CreateRodActor(params, ErrorAssert{});
  }

  // Backward Euler with an exact direct linear solve (LU, no preconditioner) and a fully-converged
  // nonlinear solve. The rod's element frame axes (which carry the twist/bend strain) are refreshed
  // between Newton iterations, so a pure-twist mode is only resisted from the second iteration
  // onward; forcing several tightly-converged iterations (and disabling early stopping) is required
  // for the implicit step to capture the torsional response.
  void UseBackwardEulerDirectSolver() {
    SolverParams sp = _scene->GetSolverParams();
    sp.integrationMethod = IntegrationMethod::BackwardEuler;
    sp.linearSolver.solverType = LinearSolverType::LU;
    sp.linearSolver.preconditionerType = PreconditionerType::None;
    _scene->SetSolverParams(sp, ErrorAssert{});
  }

  // Rods created by these tests start with the identity transform, so DoFs are reported relative to
  // it to undo recentering.
  static DynamicArray<real> GetDofs(Actor* actor) {
    return test::GetDofValuesRelativeToInitialFrame(
        *actor, TransformRT::Identity(), fem::kNumRodFields);
  }

  // Material with positive everything; callers override stiffness as needed.
  static RodMaterialParams BaseMaterial() {
    RodMaterialParams m;
    m.linearDensity = 1_r;
    m.linearRotationalInertia = 1_r;
    m.axialStiffness = 1e3_r;
    m.torsionalStiffness = 1e1_r;
    m.flexuralStiffness = {1e1_r, 1e1_r};
    return m;
  }
};

// The same straight-rod helpers, for the axial collapse barrier.
class MochiRodCollapseBarrierTest : public MochiRodDampingTest {};

} // namespace

// Between otherwise identical rods compressed uniformly to stretch λ, the objective differs by the
// axial collapse barrier η·EA·L·(λ⁻² − 1)³ summed over the elements.
TEST_F(MochiRodCollapseBarrierTest, BarrierEnergyUnderUniformCompression) {
  real constexpr kBarrierScale = 0.1_r;
  real constexpr kStretch = 0.5_r;
  int constexpr kNumNodes = 3;
  double constexpr kEnergyRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9 : 1e-4;
  _scene->SetGravity({0_r, 0_r, 0_r});
  RodMaterialParams material = BaseMaterial();
  material.axialCollapseBarrierScale = 0_r;
  Actor* const withoutBarrier = CreateStraightRod(kNumNodes, material);
  material.axialCollapseBarrierScale = kBarrierScale;
  Actor* const withBarrier = CreateStraightRod(kNumNodes, material);

  // A unit step at rest initializes the integrator state without moving either rod.
  _scene->Step(1_r);

  auto& reg = GetRegistry();
  AssemblyParams const objectiveOnly{.assemObj = true, .assemRes = false, .assemDRes = false};
  auto const compressedObjective = [&](Actor* actor) {
    ecs::Entity const entity = GetEntity(actor);
    auto const& nodes = reg.get<CPolylineMesh const>(entity).nodes;
    auto& displacements = reg.get<CRodPose<TimeStep::Current>>(entity).value.displacements;
    for (int n = 0; n < kNumNodes; ++n) {
      for (int d = 0; d < fem::kRodThetaDofOffset; ++d) {
        displacements[fem::kNumRodFields * n + d] = (kStretch - 1_r) * (nodes[n][d] - nodes[0][d]);
      }
    }
    ecs::InvokeOnEntity(rod::AssembleBody, reg, entity, std::cref(objectiveOnly));
    return reg.get<CActorSnle const>(entity).objective;
  };

  double const g = 1.0 / Sqr(static_cast<double>(kStretch)) - 1.0;
  double const expected =
      static_cast<double>(kBarrierScale * material.axialStiffness) * (kNumNodes - 1) * g * g * g;
  double const actual = compressedObjective(withBarrier) - compressedObjective(withoutBarrier);
  EXPECT_NEAR(expected, actual, kEnergyRelTol * expected);
}

// A backward-Euler step whose inertial prediction crushes a pinned 2-node rod to 1% of its rest
// length. The free node's balance gives a stretch of 0.011 without the barrier and 0.42 with the
// default one.
TEST_F(MochiRodCollapseBarrierTest, DefaultBarrierResistsCrushingStep) {
  real constexpr kDt = 1e-2_r;
  _scene->SetGravity({0_r, 0_r, 0_r});
  UseBackwardEulerDirectSolver();
  SolverParams sp = _scene->GetSolverParams();
  sp.nonLinearSolver.maxIter = 100;
  _scene->SetSolverParams(sp, ErrorAssert{});

  auto const stretchAfterStep = [&](real barrierScale) {
    RodMaterialParams material = BaseMaterial();
    material.axialCollapseBarrierScale = barrierScale;
    Actor* const actor = CreateStraightRod(2, material);
    MOCHI_DEFER(_scene->DestroyActor(actor));
    PinRodNode(_scene, actor, 0, Real3{0_r, 0_r, 0_r});
    DynamicArray<real> vel(2 * 4, 0_r);
    vel[1 * 4 + 0] = -0.99_r / kDt;
    actor->SetNodeVelocitiesLocal(MakeConstSpan(vel), ErrorAssert{});
    _scene->Step(kDt);
    return 1_r + GetDofs(actor)[1 * 4 + 0];
  };

  EXPECT_LT(stretchAfterStep(0_r), 0.02_r);
  EXPECT_GT(stretchAfterStep(RodMaterialParams{}.axialCollapseBarrierScale), 0.3_r);
}

// CreateRodActor rejects non-finite or out-of-range material parameters and accepts a small
// positive damping pair.
TEST_F(MochiRodDampingTest, ValidationRejectsInvalidMaterialParams) {
  auto const rejected = [&](auto mutate) {
    RodMaterialParams m = BaseMaterial();
    mutate(m);
    DynamicArray<Real3> const nodes{{0_r, 0_r, 0_r}, {1_r, 0_r, 0_r}};
    DynamicArray<Real3> const frameAxes{Real3{0_r, 1_r, 0_r}};
    ShapeHandle const shape = CreatePolylineShape(
        _scene->GetContext(), nodes, frameAxes, /*isClosedLoop=*/false, ErrorAssert{});
    RodActorParams params;
    params.shape = shape;
    params.material = m;
    test::ExpectNotOK error;
    EXPECT_EQ(nullptr, _scene->CreateRodActor(params, error));
  };
  constexpr real kNan = std::numeric_limits<real>::quiet_NaN();
  for (real const bad : {0_r, -1_r, kNan, kInf}) {
    rejected([&](RodMaterialParams& m) { m.linearDensity = bad; });
    rejected([&](RodMaterialParams& m) { m.linearRotationalInertia = bad; });
    rejected([&](RodMaterialParams& m) { m.axialStiffness = bad; });
  }
  for (real const bad : {-1_r, kNan, kInf}) {
    rejected([&](RodMaterialParams& m) { m.torsionalStiffness = bad; });
    rejected([&](RodMaterialParams& m) { m.flexuralStiffness[0] = bad; });
    rejected([&](RodMaterialParams& m) { m.flexuralStiffness[1] = bad; });
    rejected([&](RodMaterialParams& m) { m.massDampingCoefficient = bad; });
    rejected([&](RodMaterialParams& m) { m.stiffnessDampingCoefficient = bad; });
    rejected([&](RodMaterialParams& m) { m.axialCollapseBarrierScale = bad; });
  }

  // A valid small positive pair succeeds.
  RodMaterialParams valid = BaseMaterial();
  valid.massDampingCoefficient = 0.1_r;
  valid.stiffnessDampingCoefficient = 0.01_r;
  EXPECT_NE(nullptr, CreateStraightRod(2, valid));
}

// Exercise the first-node and full-stencil gathers, including a partial batch.
TEST_F(MochiRodDampingTest, StageStartGatherForResidualAndTangent) {
  constexpr int kNodes = kDefaultFemBatchSize + 1;
  constexpr real kDt = 0.5_r;
  auto const y = [](int i) { return i * fem::kNumRodFields + 1; };
  _scene->SetGravity(Real3{});
  UseBackwardEulerDirectSolver();

  for (bool const damped : {false, true}) {
    RodMaterialParams material = BaseMaterial();
    material.flexuralStiffness = {0_r, 0_r};
    material.torsionalStiffness = 0_r;
    material.massDampingCoefficient = damped ? 0.25_r : 0_r;
    material.stiffnessDampingCoefficient = damped ? kDt : 0_r;
    Actor* const actor = CreateStraightRod(kNodes, material);
    MOCHI_DEFER(_scene->DestroyActor(actor));
    _scene->Step(kDt); // Initialize the integrator at rest.

    auto& reg = GetRegistry();
    auto const entity = GetEntity(actor);
    auto& start = reg.get<CRodPose<TimeStep::StageStart>>(entity).value.displacements;
    auto& velocity = reg.get<CVelocitySlice<real, TimeStep::StageStart>>(entity).value;
    for (int i = 0; i < kNodes; ++i) {
      start[y(i)] = static_cast<real>(kNodes - i);
      velocity[y(i)] = static_cast<real>(i);
    }

    // The current edges lie along x, so only inertia and mass damping contribute in y.
    AssemblyParams const residualOnly{.assemObj = false, .assemRes = true};
    ecs::InvokeOnEntity(rod::AssembleBody, reg, entity, std::cref(residualOnly));
    auto const& snle = reg.get<CActorSnle const>(entity);
    for (int i = 0; i < kNodes; ++i) {
      real const mass = (i == 0 || i == kNodes - 1) ? 0.5_r : 1_r;
      real const prediction = start[y(i)] + kDt * velocity[y(i)];
      real const damping = material.massDampingCoefficient / kDt * start[y(i)];
      EXPECT_EQ(-mass * (prediction / Sqr(kDt) + damping), snle.fullResidual[y(i)]);
    }

    // Give each unit edge a different stage-start strain. Only the geometric stiffness
    // contributes to the transverse coupling between neighbors.
    for (int i = 0; i < kNodes; ++i) {
      start[y(i)] = 0.25_r * Sqr(static_cast<real>(i));
    }
    AssemblyParams const tangentOnly{.assemObj = false, .assemDRes = true, .psdDRes = false};
    ecs::InvokeOnEntity(rod::AssembleBody, reg, entity, std::cref(tangentOnly));
    auto const& tangent = std::get<BlockSparseMatrix<real, fem::kNumRodFields>>(snle.fullDResidual);
    for (int i = 0; i < kNodes - 1; ++i) {
      real const strain = 0.5_r * Sqr(start[y(i + 1)] - start[y(i)]);
      real const expected =
          material.stiffnessDampingCoefficient / kDt * material.axialStiffness * strain;
      EXPECT_EQ(expected, tangent(y(i), y(i + 1)));
    }
  }
}

// Mass-proportional damping decays a uniform translational velocity by the analytic backward-Euler
// factor v_n = v0 / (1 + alpha*dt)^n. The undamped (alpha = 0) case conserves velocity. Stiffness
// damping is parameterized too: under rigid translation the strain stays zero so it is inert, but a
// nonzero coefficient switches assembly to the full-stencil stage-start gather (with mass damping
// reusing its leading sub-span), guarding that shared gather against corrupting the mass target.
TEST_F(MochiRodDampingTest, MassDampingVelocityDecay) {
  _scene->SetGravity({0_r, 0_r, 0_r});
  UseBackwardEulerDirectSolver();

  int constexpr kNumNodes = 3;
  real constexpr kDt = 1e-2_r;
  int constexpr kNumSteps = 5;
  real constexpr kV0 = 2_r;

  auto const run = [&](real alpha, real beta) {
    RodMaterialParams m = BaseMaterial();
    m.massDampingCoefficient = alpha;
    m.stiffnessDampingCoefficient = beta;
    Actor* actor = CreateStraightRod(kNumNodes, m);
    MOCHI_DEFER(_scene->DestroyActor(actor));

    // Uniform initial translational velocity in +x for every node (rigid translation => no strain).
    DynamicArray<real> vel(kNumNodes * 4, 0_r);
    for (int n = 0; n < kNumNodes; ++n) {
      vel[n * 4 + 0] = kV0;
    }
    actor->SetNodeVelocitiesLocal(MakeConstSpan(vel), ErrorAssert{});

    real const kRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-5_r : 5e-3_r;
    DynamicArray<real> prev = GetDofs(actor);
    real expectedVel = kV0;
    for (int step = 0; step < kNumSteps; ++step) {
      _scene->Step(kDt);
      DynamicArray<real> const curr = GetDofs(actor);
      // Recover velocity of node 0's x-DoF from the displacement increment.
      real const measuredVel = (curr[0] - prev[0]) / kDt;
      expectedVel = kV0 / Pow(1_r + alpha * kDt, static_cast<real>(step + 1));
      EXPECT_NEAR_RTOL(expectedVel, measuredVel, kRelTol)
          << "alpha=" << alpha << " beta=" << beta << " step=" << step;
      prev = curr;
    }
  };

  run(3_r, 0_r); // mass damping only
  run(3_r, 0.5_r); // mass + stiffness damping; stiffness inert under rigid translation
  run(0_r, 0_r); // undamped control: velocity conserved (expectedVel stays kV0)
}

// Rigid translation produces zero strain, so stiffness damping has no effect: velocity is conserved
// even with a large stiffness-damping coefficient.
TEST_F(MochiRodDampingTest, RigidTranslationUnaffectedByStiffnessDamping) {
  _scene->SetGravity({0_r, 0_r, 0_r});
  UseBackwardEulerDirectSolver();

  int constexpr kNumNodes = 3;
  real constexpr kDt = 1e-2_r;
  real constexpr kV0 = 2_r;

  RodMaterialParams m = BaseMaterial();
  m.stiffnessDampingCoefficient = 0.5_r; // large, but inactive for rigid translation
  Actor* actor = CreateStraightRod(kNumNodes, m);
  MOCHI_DEFER(_scene->DestroyActor(actor));

  DynamicArray<real> vel(kNumNodes * 4, 0_r);
  for (int n = 0; n < kNumNodes; ++n) {
    vel[n * 4 + 0] = kV0;
  }
  actor->SetNodeVelocitiesLocal(MakeConstSpan(vel), ErrorAssert{});

  real const kRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-5_r : 5e-3_r;
  DynamicArray<real> prev = GetDofs(actor);
  for (int step = 0; step < 4; ++step) {
    _scene->Step(kDt);
    DynamicArray<real> const curr = GetDofs(actor);
    real const measuredVel = (curr[0] - prev[0]) / kDt;
    EXPECT_NEAR_RTOL(kV0, measuredVel, kRelTol) << "step=" << step;
    prev = curr;
  }
}

namespace {

// A single backward-Euler step from an initial velocity, at a realistic (small, dynamic) timestep
// where the stiff elastic mode is under-resolved — exactly the regime where stiffness damping is
// useful. Stiffness damping contributes an effective stiffness K*(1 + beta/dt), so the damped
// single-step displacement is (m*v0/dt)/(m/dt^2 + K*(1+beta/dt)) versus (m*v0/dt)/(m/dt^2 + K)
// undamped. With the mode in the stiff regime (K >> m/dt^2) the ratio approaches dt/(dt+beta). The
// velocity is kept small so the predictor (dt*v0) stays in the linear-kinematics regime.
real constexpr kRatioDt = 0.1_r;
real constexpr kRatioBeta = 0.1_r; // beta/dt = 1 => ratio dt/(dt+beta) = 0.5
real constexpr kRatioStiffness =
    1e4_r; // stiff vs the inertia scale m/dt^2 (~1e2), well-conditioned
real constexpr kRatioV0 = 1_r; // small initial velocity => predictor dt*v0 stays linear
real constexpr kRatioExpected = kRatioDt / (kRatioDt + kRatioBeta);
real constexpr kRatioTol = 5e-2_r;

} // namespace

// Axial stiffness damping: a 2-node rod given an axial velocity at its free node displaces over one
// step by ~dt/(dt+beta) of the undamped amount.
TEST_F(MochiRodDampingTest, AxialStiffnessDampingDecayRatio) {
  _scene->SetGravity({0_r, 0_r, 0_r});
  UseBackwardEulerDirectSolver();

  auto const runFreeDisp = [&](real beta) {
    RodMaterialParams m = BaseMaterial();
    m.axialStiffness = kRatioStiffness;
    m.flexuralStiffness = {0_r, 0_r};
    m.torsionalStiffness = 0_r; // ok: rotational inertia is nonzero
    m.stiffnessDampingCoefficient = beta;
    Actor* actor = CreateStraightRod(2, m);
    MOCHI_DEFER(_scene->DestroyActor(actor));

    PinRodNode(_scene, actor, 0, Real3{0_r, 0_r, 0_r});

    DynamicArray<real> vel(2 * 4, 0_r);
    vel[1 * 4 + 0] = kRatioV0; // axial velocity on the free node
    actor->SetNodeVelocitiesLocal(MakeConstSpan(vel), ErrorAssert{});

    _scene->Step(kRatioDt);
    return GetDofs(actor)[1 * 4 + 0];
  };

  real const damped = runFreeDisp(kRatioBeta);
  real const undamped = runFreeDisp(0_r);
  EXPECT_NEAR_RTOL(kRatioExpected, damped / undamped, kRatioTol);
}

// Bending stiffness damping: a cantilever (first two nodes constrained, isolating bending from
// membrane coupling) given a transverse tip velocity deflects over one step by ~dt/(dt+beta) of the
// undamped amount.
TEST_F(MochiRodDampingTest, BendingStiffnessDampingDecayRatio) {
  _scene->SetGravity({0_r, 0_r, 0_r});
  UseBackwardEulerDirectSolver();
  int constexpr kNumNodes = 4;
  int constexpr kTip = kNumNodes - 1;

  auto const runTipDisp = [&](real beta) {
    RodMaterialParams m = BaseMaterial();
    m.linearDensity = 1e-3_r; // light beam: puts the bending mode in the stiff regime vs inertia
    m.flexuralStiffness = {kRatioStiffness, kRatioStiffness};
    m.torsionalStiffness = 0_r;
    m.stiffnessDampingCoefficient = beta;
    Actor* actor = CreateStraightRod(kNumNodes, m);
    MOCHI_DEFER(_scene->DestroyActor(actor));

    // Cantilever clamp: pin the first two nodes at their reference positions (x = node index),
    // which fixes the root position and tangent, and leave the rest free.
    for (int node : {0, 1}) {
      PinRodNode(_scene, actor, node, Real3{static_cast<real>(node), 0_r, 0_r});
    }

    DynamicArray<real> vel(kNumNodes * 4, 0_r);
    vel[kTip * 4 + 1] = kRatioV0; // transverse (y) velocity at the tip
    actor->SetNodeVelocitiesLocal(MakeConstSpan(vel), ErrorAssert{});

    _scene->Step(kRatioDt);
    return GetDofs(actor)[kTip * 4 + 1];
  };

  real const damped = runTipDisp(kRatioBeta);
  real const undamped = runTipDisp(0_r);
  EXPECT_NEAR_RTOL(kRatioExpected, damped / undamped, kRatioTol);
}

// Twist stiffness damping: a 3-node rod with all translations fixed and the first element's twist
// anchored, given a twist rate on the second element, twists over one step by ~dt/(dt+beta) of the
// undamped amount. Twists are element quantities grouped with each element's first node. The twist
// DoF is recentered at the start of the next step, so after this single step it still holds the
// element's twist response and can be read directly.
TEST_F(MochiRodDampingTest, TwistStiffnessDampingDecayRatio) {
  _scene->SetGravity({0_r, 0_r, 0_r});
  UseBackwardEulerDirectSolver();

  auto const runTwist = [&](real beta) {
    RodMaterialParams m = BaseMaterial();
    m.torsionalStiffness = kRatioStiffness;
    m.flexuralStiffness = {0_r, 0_r};
    m.stiffnessDampingCoefficient = beta;
    Actor* actor = CreateStraightRod(3, m);
    MOCHI_DEFER(_scene->DestroyActor(actor));

    // Pin all nodes at their reference positions (x = node index), so there is no bending/axial
    // motion, and fix the first element's rotation. The second element's twist (node 1) is free and
    // feels the torsional restoring force.
    for (int node = 0; node < 3; ++node) {
      PinRodNode(_scene, actor, node, Real3{static_cast<real>(node), 0_r, 0_r});
    }
    FixRodElementRotation(_scene, actor, 0);

    DynamicArray<real> vel(3 * 4, 0_r);
    vel[1 * 4 + 3] = kRatioV0; // twist rate on the second element (grouped with node 1)
    actor->SetNodeVelocitiesLocal(MakeConstSpan(vel), ErrorAssert{});

    _scene->Step(kRatioDt);
    // The twist DoF is recentered at the start of the next step, so after this single step it still
    // holds the element's twist response.
    return GetDofs(actor)[1 * 4 + 3];
  };

  real const damped = runTwist(kRatioBeta);
  real const undamped = runTwist(0_r);
  EXPECT_NEAR_RTOL(kRatioExpected, damped / undamped, kRatioTol);
}

// The displacements of the first and closing edges straddle 1, where the spacing of representable
// numbers doubles. So recentering rounds them differently at the two ends, which turns these edges.
// The nodes are 16 m from the origin, where edges between displaced positions would be rounded.
TEST(RodRecentering, FrameAxesFollowRoundedEdges) {
  constexpr real kEps = std::numeric_limits<real>::epsilon();
  constexpr real kShift = 1_r / 4096_r + 0.5_r * kEps;
  constexpr real kHalfWidth = 1_r / 128_r;
  constexpr int kPivot = 2;

  constexpr real kX = 16_r;
  DynamicArray<Real3> const nodes = {
      {kX, 0_r, 0_r},
      {kX, 2_r * kHalfWidth, 0_r},
      {kX + 2_r * kHalfWidth, 2_r * kHalfWidth, 0_r},
      {kX + 2_r * kHalfWidth, -2_r * kHalfWidth, 0_r},
      {kX, -2_r * kHalfWidth, 0_r}};
  DynamicArray<int> const connectivity = {0, 1, 1, 2, 2, 3, 3, 4, 4, 0};
  CPolylineMesh const mesh{nodes, connectivity, /*isClosedLoopIn=*/true};
  NdArray<real, 5> const displacements = {
      1_r - kHalfWidth, 1_r + kHalfWidth, kShift, kShift, 1_r + kHalfWidth};

  CRodPose<TimeStep::Current> current(isize(nodes), true);
  for (int i = 0; i < isize(nodes); ++i) {
    current.value.displacements[i * fem::kNumRodFields] = displacements[i];
    current.value.displacements[i * fem::kNumRodFields + fem::kRodThetaDofOffset] = real(i);
  }
  CRodPose<TimeStep::Previous> previous(current.value);
  CIntegrationRodPoses history;
  history.prevSteps.emplace_back(current.value);
  // A bent pose in the history needs its own correction.
  history.prevSteps[0].value.displacements[fem::kNumRodFields + 1] = 6_r * kHalfWidth;

  Real3 const normal{0_r, 0_r, 1_r};
  std::array<RodPose*, 3> const poses{&current.value, &previous.value, &history.prevSteps[0].value};
  for (RodPose* pose : poses) {
    for (int i = 0; i < mesh.NumElements(); ++i) {
      Real3 const edge = rod::ComputeRodElementEdge(nodes, pose->displacements, i);
      pose->frameAxes[i] = Normalize(Cross(normal, edge));
    }
  }

  CRootTransform root{TransformRT::Identity()};
  CBoundingVolume bounds{Sphere{Real3{}, 2_r}};
  rod::RecenterSolutionUsingPivotNode(
      {}, mesh, {}, {.index = kPivot}, root, current, previous, history, bounds);

  for (RodPose const* pose : poses) {
    for (int i = 0; i < mesh.NumElements(); ++i) {
      EXPECT_EQ(pose->displacements[i * fem::kNumRodFields], displacements[i] - kShift);
      EXPECT_EQ(pose->displacements[i * fem::kNumRodFields + fem::kRodThetaDofOffset], real(i));
      Real3 const edge = rod::ComputeRodElementEdge(nodes, pose->displacements, i);
      EXPECT_LT(Norm(pose->frameAxes[i] - Normalize(Cross(normal, edge))), 4_r * kEps);
    }
  }
}

// Translational recentering must not change the world-space motion of a rod. The rod translates,
// spins, and twists under gravity with a multistep integrator, optionally with a nonzero
// recentering translation epsilon.
class MochiRodRecenteringTest : public test::MochiSceneTestBase,
                                public ::testing::WithParamInterface<real> {
 protected:
  static constexpr int kNumNodes = 9;
  static constexpr real kLength = 2_r;
  static constexpr Real3 kInitialVelocity{0.5_r, 0_r, 1_r};
  static constexpr Real3 kAngularVelocity{0_r, 2_r, 1_r};
  static constexpr real kTwistRate = 1_r;

  Actor* CreateRod() {
    DynamicArray<Real3> nodes;
    for (int i = 0; i < kNumNodes; ++i) {
      real const t = static_cast<real>(i) / static_cast<real>(kNumNodes - 1);
      nodes.push_back(Real3{t * kLength, 0.2_r * Sqr(t), 0_r});
    }
    DynamicArray<Real3> const frameAxes =
        model::GenerateDiscreteBishopFrame(nodes, /*isClosedLoop=*/false);
    RodActorParams params;
    params.worldFromLocal =
        TransformRT{Quaternion::FromAxisAngle(Real3{0_r, 0_r, 1_r}, 0.3_r), Real3{1_r, -2_r, 3_r}};
    params.shape = CreatePolylineShape(
        _scene->GetContext(), nodes, frameAxes, /*isClosedLoop=*/false, ErrorAssert{});
    params.material.axialStiffness = 1e3_r;
    params.material.torsionalStiffness = 1e-1_r;
    params.material.flexuralStiffness = {1e-1_r, 1e-1_r};
    Actor* const actor = _scene->CreateRodActor(params, ErrorAssert{});

    Real3 const center{0.5_r * kLength, 0_r, 0_r};
    DynamicArray<real> velocities(actor->GetNumDofs(), 0_r);
    for (int n = 0; n < kNumNodes; ++n) {
      Real3 const v = kInitialVelocity + Cross(kAngularVelocity, nodes[n] - center);
      for (int d = 0; d < 3; ++d) {
        velocities[fem::kNumRodFields * n + d] = v[d];
      }
      velocities[fem::kNumRodFields * n + fem::kRodThetaDofOffset] = kTwistRate;
    }
    actor->SetNodeVelocitiesLocal(MakeConstSpan(velocities), ErrorAssert{});
    return actor;
  }
};

TEST_P(MochiRodRecenteringTest, WorldMotionMatchesNonRecentered) {
  test::ExpectRecenteringPreservesWorldMotion(
      _scene,
      [this] { return CreateRod(); },
      RecenteringParams{.translationEpsilon = GetParam()},
      fem::kNumRodFields,
      /*minRecenteringDistance=*/0.5_r);
}

INSTANTIATE_TEST_SUITE_P(
    TranslationEpsilons,
    MochiRodRecenteringTest,
    ::testing::Values(0_r, 0.1_r),
    [](::testing::TestParamInfo<real> const& info) {
      return info.param > 0_r ? "WithTranslationEpsilon" : "Default";
    });

// Rod pose: Actor::GetRodPose, Actor::SetRodPose, and the twist entries of Actor::GetDofValues.
class MochiRodPoseTest : public test::MochiSceneTestBase {
 protected:
  static constexpr int kNumNodes = 6;

  void SetUp() override {
    MochiSceneTestBase::SetUp();
    _scene->SetGravity(Real3{});
  }

  [[nodiscard]] ShapeHandle CreateShape(bool isClosedLoop) {
    DynamicArray<Real3> nodes;
    for (int i = 0; i < kNumNodes; ++i) {
      if (isClosedLoop) {
        real const angle = 2_r * kPI * StaticCast<real>(i) / StaticCast<real>(kNumNodes);
        nodes.push_back(Real3{0.1_r * Cos(angle), 0_r, 0.1_r * Sin(angle)});
      } else {
        nodes.push_back(Real3{0.05_r * StaticCast<real>(i), 0_r, 0_r});
      }
    }
    int const numElements = isClosedLoop ? kNumNodes : kNumNodes - 1;
    ModelData const model = GenerateTubularRodModelData(
        nodes,
        DynamicArray<Real3>(numElements, Real3{0_r, 1_r, 0_r}),
        /*radius=*/0.005_r,
        /*numCrossSectionSegments=*/6,
        isClosedLoop,
        test::ExpectOK{});
    return _mochiContext->CreateModelShape(model, test::ExpectOK{});
  }

  // A rod pinned at node 0. Recentering is disabled, so rods with equal local poses are also equal
  // in world space.
  [[nodiscard]] Actor* CreateRod(ShapeHandle shape) {
    RodActorParams params;
    params.shape = shape;
    Actor* rod = _scene->CreateRodActor(params, test::ExpectOK{});
    rod->SetRecenteringParams({.useRecentering = false}, test::ExpectOK{});
    DeformableNodePositionConstraintParams pin;
    pin.actor = rod->GetHandle();
    pin.nodeIndex = 0;
    pin.position = Unflatten<Real3 const>(rod->GetMesh().coordinates)[0];
    pin.stiffness = 1e2_r;
    _scene->CreateDeformableNodePositionConstraint(pin, test::ExpectOK{});
    return rod;
  }

  // A twist torque on element 2 and a transverse force on node 4 bend and twist the rod.
  static void ApplyLoads(Actor* rod) {
    std::array<int, 2> const dofs = {
        fem::kNumRodFields * 2 + fem::kRodThetaDofOffset, fem::kNumRodFields * 4 + 1};
    std::array<real, 2> const values = {1e-3_r, -1e-2_r};
    rod->SetExternalForcesOnDofs(dofs, values, test::ExpectOK{});
  }

  [[nodiscard]] static DynamicArray<real> Twists(Actor const* rod) {
    DynamicArray<real> const dofs = test::GetDofValues(*rod);
    DynamicArray<real> twists;
    for (int i = fem::kRodThetaDofOffset; i < isize(dofs); i += fem::kNumRodFields) {
      twists.push_back(dofs[i]);
    }
    return twists;
  }

  static void ExpectNearPoses(Actor const* expected, Actor const* actual) {
    auto const expectedPose = test::GetRodPose(*expected);
    auto const actualPose = test::GetRodPose(*actual);
    EXPECT_TRUE(test::NearEqualSpan(expectedPose.displacements, actualPose.displacements, 1e-6_r));
    EXPECT_TRUE(
        test::NearEqualSpan(expectedPose.elementFrameAxes, actualPose.elementFrameAxes, 1e-6_r));
  }
};

// The twist DoF values are the twist accumulated during the last step.
TEST_F(MochiRodPoseTest, TwistDofValuesAreStepIncrements) {
  for (bool const isClosedLoop : {false, true}) {
    Actor* rod = CreateRod(CreateShape(isClosedLoop));
    EXPECT_SPAN_EQ(DynamicArray<real>(kNumNodes, 0_r), Twists(rod));

    ApplyLoads(rod);
    _scene->Step(0.01);
    auto const twists = Twists(rod);
    EXPECT_TRUE(std::ranges::any_of(twists, [](real twist) { return twist != 0_r; }));
    if (!isClosedLoop) {
      EXPECT_EQ(0_r, twists.back()) << "The padding twist angle of an open rod stays zero.";
    }
    _scene->DestroyActor(rod);
  }
}

// SetRodPose zeroes the twist DoF values without changing the pose, because the frame axes already
// carry the twist.
TEST_F(MochiRodPoseTest, SetRodPoseZeroesTwistDofs) {
  for (bool const isClosedLoop : {false, true}) {
    Actor* rod = CreateRod(CreateShape(isClosedLoop));
    ApplyLoads(rod);
    _scene->Step(0.01);
    ASSERT_TRUE(std::ranges::any_of(Twists(rod), [](real twist) { return twist != 0_r; }));

    auto const pose = test::GetRodPose(*rod);
    rod->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
    EXPECT_SPAN_EQ(DynamicArray<real>(kNumNodes, 0_r), Twists(rod));
    auto const after = test::GetRodPose(*rod);
    EXPECT_SPAN_EQ(pose.displacements, after.displacements);
    EXPECT_TRUE(test::NearEqualSpan(pose.elementFrameAxes, after.elementFrameAxes, 1e-6_r));
    _scene->DestroyActor(rod);
  }
}

// The pose of a bent and twisted rod transfers to a fresh rod with the same shape.
TEST_F(MochiRodPoseTest, SetRodPoseRoundTrips) {
  for (bool const isClosedLoop : {false, true}) {
    ShapeHandle const shape = CreateShape(isClosedLoop);
    Actor* source = CreateRod(shape);
    ApplyLoads(source);
    for (int i = 0; i < 3; ++i) {
      _scene->Step(0.01);
    }
    Actor* target = CreateRod(shape);
    auto const pose = test::GetRodPose(*source);
    target->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});

    EXPECT_SPAN_EQ(pose.displacements, test::GetRodPose(*target).displacements);
    ExpectNearPoses(source, target);
    for (Actor* rod : {source, target}) {
      rod->RegisterQueryAndCompute(QueryType::ContactSkinNodePositions, test::ExpectOK{});
    }
    EXPECT_TRUE(
        test::NearEqualSpan(
            source->GetContactSkinMeshNodePositionsLocal(test::ExpectOK{}),
            target->GetContactSkinMeshNodePositionsLocal(test::ExpectOK{}),
            1e-6_r));
    _scene->DestroyActor(source);
    _scene->DestroyActor(target);
  }
}

TEST_F(MochiRodPoseTest, SetRodPoseRestartsMultistepIntegrationAndPreservesVelocities) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BDF2);
  for (bool const isClosedLoop : {false, true}) {
    ShapeHandle const shape = CreateShape(isClosedLoop);
    Actor* source = CreateRod(shape);
    ApplyLoads(source);
    for (int i = 0; i < 3; ++i) {
      _scene->Step(0.01);
    }
    Actor* target = CreateRod(shape);
    auto const entity = GetEntity(source);
    auto const& poseHistory = GetRegistry().get<CIntegrationRodPoses>(entity);
    auto const& velocityHistory =
        GetRegistry().get<CIntegrationVelocitySlices<DisplacementLayer::Default>>(entity);
    ASSERT_FALSE(poseHistory.prevSteps.empty());
    ASSERT_FALSE(velocityHistory.prevSteps.empty());
    auto const& sourceVelocity =
        GetRegistry().get<CVelocitySlice<real, TimeStep::Current>>(entity).value;
    ColumnVector<real> const velocities = sourceVelocity;
    ASSERT_NE(0_r, velocities[fem::kNumRodFields * 4 + 1]);
    ASSERT_NE(0_r, velocities[fem::kNumRodFields * 2 + fem::kRodThetaDofOffset]);
    auto const pose = test::GetRodPose(*source);
    target->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
    target->SetNodeVelocitiesLocal(velocities.GetConstSpan(), test::ExpectOK{});
    ApplyLoads(target);

    // Only the pose setter resets the source's history; its velocities must remain unchanged.
    source->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
    EXPECT_TRUE(poseHistory.prevSteps.empty());
    EXPECT_TRUE(velocityHistory.prevSteps.empty());
    EXPECT_SPAN_EQ(velocities.GetConstSpan(), sourceVelocity.GetConstSpan());

    _scene->Step(0.01);
    ExpectNearPoses(source, target);
    auto const& targetVelocity =
        GetRegistry().get<CVelocitySlice<real, TimeStep::Current>>(GetEntity(target)).value;
    EXPECT_TRUE(
        test::NearEqualSpan(sourceVelocity.GetConstSpan(), targetVelocity.GetConstSpan(), 1e-6_r));
    _scene->DestroyActor(source);
    _scene->DestroyActor(target);
  }
}

// A rod continues the same motion whether or not it keeps the twist DoF values of its last step,
// both for the solve-free assembly of UpdateQueries and for the next step.
TEST_F(MochiRodPoseTest, TwistDofsHaveNoDynamicalEffect) {
  auto addRotationConstraint = [&](Actor* rod) {
    RodElementRotationConstraintParams params;
    params.actor = rod->GetHandle();
    params.elementIndex = 1;
    params.stiffness = 1e-2_r;
    params.damping = 1e-3_r;
    Constraint* constraint = _scene->CreateRodElementRotationConstraint(params, test::ExpectOK{});
    constraint->RegisterQuery(QueryType::ConstraintForce, test::ExpectOK{});
    return constraint;
  };
  for (bool const isClosedLoop : {false, true}) {
    ShapeHandle const shape = CreateShape(isClosedLoop);
    Actor* withTwist = CreateRod(shape);
    Actor* withoutTwist = CreateRod(shape);
    Constraint* constraintWithTwist = addRotationConstraint(withTwist);
    Constraint* constraintWithoutTwist = addRotationConstraint(withoutTwist);
    ApplyLoads(withTwist);
    for (int i = 0; i < 3; ++i) {
      _scene->Step(0.01);
    }
    ASSERT_TRUE(std::ranges::any_of(Twists(withTwist), [](real twist) { return twist != 0_r; }));

    auto const pose = test::GetRodPose(*withTwist);
    withoutTwist->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
    // Setting velocities also resets the step history of both rods.
    DynamicArray<real> const zeroVelocities(withTwist->GetNumDofs(), 0_r);
    for (Actor* rod : {withTwist, withoutTwist}) {
      rod->SetNodeVelocitiesLocal(zeroVelocities, test::ExpectOK{});
    }
    ApplyLoads(withoutTwist);

    _scene->UpdateQueries(test::ExpectOK{});
    EXPECT_TRUE(
        test::NearEqualSpan(
            constraintWithTwist->GetForce(test::ExpectOK{}),
            constraintWithoutTwist->GetForce(test::ExpectOK{}),
            1e-6_r));

    _scene->Step(0.01);
    ExpectNearPoses(withTwist, withoutTwist);
    EXPECT_TRUE(test::NearEqualSpan(Twists(withTwist), Twists(withoutTwist), 1e-6_r));
    _scene->DestroyActor(withTwist);
    _scene->DestroyActor(withoutTwist);
  }
}

TEST_F(MochiRodPoseTest, SetRodPoseValidatesSizesAndFiniteness) {
  for (bool const isClosedLoop : {false, true}) {
    Actor* rod = CreateRod(CreateShape(isClosedLoop));
    auto const rest = test::GetRodPose(*rod);
    auto const& restDisplacements = rest.displacements;
    auto const& restAxes = rest.elementFrameAxes;
    auto expectError = [&](Span<real const> displacements,
                           Span<real const> axes,
                           char const* expectedDescription) {
      Error error;
      rod->SetRodPose(displacements, axes, error);
      EXPECT_STREQ(expectedDescription, error.GetDescription());
      auto const after = test::GetRodPose(*rod);
      EXPECT_SPAN_EQ(restDisplacements, after.displacements);
      EXPECT_SPAN_EQ(restAxes, after.elementFrameAxes);
    };
    auto displaced = [&](int dof, real value) {
      DynamicArray<real> out = restDisplacements;
      out[dof] = value;
      return out;
    };

    expectError(
        Span<real const>(restDisplacements.data(), restDisplacements.size() - 1),
        restAxes,
        "Rod displacements must have 3 values per node.");
    expectError(
        restDisplacements,
        Span<real const>(restAxes.data(), restAxes.size() - 1),
        "Rod element frame axes must have 3 values per element.");
    expectError(
        displaced(0, std::numeric_limits<real>::quiet_NaN()), restAxes, "Rod pose must be finite.");
    DynamicArray<real> nonfiniteAxes = restAxes;
    nonfiniteAxes[1] = std::numeric_limits<real>::infinity();
    expectError(restDisplacements, nonfiniteAxes, "Rod pose must be finite.");
    _scene->DestroyActor(rod);
  }
}

TEST_F(MochiRodPoseTest, SetRodPoseRestoresExtremeDeformations) {
  for (bool const isClosedLoop : {false, true}) {
    Actor* rod = CreateRod(CreateShape(isClosedLoop));
    auto const rest = test::GetRodPose(*rod);
    auto const nodes = Unflatten<Real3 const>(rod->GetMesh().coordinates);
    auto pose = rest;
    auto const displacements = Unflatten<Real3>(MakeSpan(pose.displacements));
    // A compressed edge and a near-180-degree fold exceed shape-creation tolerances.
    std::array<Real3, kNumNodes> const deformed = {
        Real3{},
        Real3{1e-7_r, 0_r, 0_r},
        Real3{-0.05_r, 0_r, 1e-4_r},
        Real3{-0.1_r, 0_r, 0.05_r},
        Real3{-0.05_r, 0_r, 0.1_r},
        Real3{0.05_r, 0_r, 0.05_r}};
    for (int i = 0; i < kNumNodes; ++i) {
      displacements[i] = deformed[i] - nodes[i];
    }
    auto const axes = Unflatten<Real3>(MakeSpan(pose.elementFrameAxes));
    for (auto& axis : axes) {
      axis = Real3{0_r, 1_r, 0_r};
    }
    {
      test::ExpectLoggingInScope expectWarning(_scene->GetContext(), LogChannel::Warning);
      rod->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
      EXPECT_EQ(1, expectWarning._messagesReceived);
    }
    auto const captured = test::GetRodPose(*rod);
    rod->SetRodPose(rest.displacements, rest.elementFrameAxes, test::ExpectOK{});
    {
      test::ExpectLoggingInScope expectWarning(_scene->GetContext(), LogChannel::Warning);
      rod->SetRodPose(captured.displacements, captured.elementFrameAxes, test::ExpectOK{});
      EXPECT_EQ(1, expectWarning._messagesReceived);
    }
    auto const restored = test::GetRodPose(*rod);
    EXPECT_SPAN_EQ(captured.displacements, restored.displacements);
    EXPECT_SPAN_EQ(captured.elementFrameAxes, restored.elementFrameAxes);
    _scene->DestroyActor(rod);
  }
}

TEST_F(MochiRodPoseTest, SetRodPoseWarnsOnInvalidFramesWithoutChangingInput) {
  for (bool const isClosedLoop : {false, true}) {
    Actor* rod = CreateRod(CreateShape(isClosedLoop));
    auto pose = test::GetRodPose(*rod);
    auto const axes = Unflatten<Real3>(MakeSpan(pose.elementFrameAxes));
    for (Real3 const axis : {Real3{0_r, 1.01_r, 0_r}, Real3{1_r, 0_r, 0_r}, Real3{}}) {
      std::ranges::fill(axes, axis);
      {
        test::ExpectLoggingInScope expectWarning(_scene->GetContext(), LogChannel::Warning);
        rod->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
        EXPECT_EQ(1, expectWarning._messagesReceived);
      }
      auto const after = test::GetRodPose(*rod);
      EXPECT_SPAN_EQ(pose.displacements, after.displacements);
      EXPECT_SPAN_EQ(pose.elementFrameAxes, after.elementFrameAxes);
    }
    _scene->DestroyActor(rod);
  }
}

// The second element is short, and far from the origin and from the first node. Rounded positions
// would hide that it turns, so its axis would look tilted, and SetRodPose would log a warning. Any
// unexpected warning fails a test.
TEST_F(MochiRodPoseTest, SetRodPoseAcceptsShortElementFarFromOrigin) {
  // 20 m in FP32. The larger distance in FP64 rounds the positions by as much.
  constexpr real kX = 20_r * (MOCHI_USE_DOUBLE_PRECISION ? 0x1p29_r : 1_r);
  constexpr real kLength = 1_r / 4096_r;
  constexpr real kTurn = 1_r / 512_r;
  DynamicArray<Real3> const nodes = {{0_r, 0_r, 0_r}, {kX, 0_r, 0_r}, {kX, kLength, 0_r}};
  DynamicArray<Real3> const axes = {{0_r, 0_r, 1_r}, {1_r, 0_r, 0_r}};
  RodActorParams params;
  params.shape = experimental::CreatePolylineShape(
      _mochiContext, nodes, axes, /*isClosedLoop=*/false, test::ExpectOK{});
  params.contact.penaltyCoefficient = 1e4_r; // Avoid a stiffness warning for the long first edge.
  Actor* rod = _scene->CreateRodActor(params, test::ExpectOK{});
  auto pose = test::GetRodPose(*rod);
  Unflatten<Real3>(MakeSpan(pose.displacements))[1][0] = -kTurn * kLength;
  Unflatten<Real3>(MakeSpan(pose.elementFrameAxes))[1] = Normalize(Real3{1_r, -kTurn, 0_r});
  rod->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
}

TEST_F(MochiRodPoseTest, SetRodPoseWarnsOnAntiparallelEdges) {
  Actor* rod = CreateRod(CreateShape(/*isClosedLoop=*/false));
  auto pose = test::GetRodPose(*rod);
  auto const nodes = Unflatten<Real3 const>(rod->GetMesh().coordinates);
  auto const displacements = Unflatten<Real3>(MakeSpan(pose.displacements));
  displacements[2] = nodes[0] - nodes[2];
  {
    test::ExpectLoggingInScope expectWarning(_scene->GetContext(), LogChannel::Warning);
    rod->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
    EXPECT_EQ(1, expectWarning._messagesReceived);
  }
  auto const after = test::GetRodPose(*rod);
  EXPECT_SPAN_EQ(pose.displacements, after.displacements);
  EXPECT_SPAN_EQ(pose.elementFrameAxes, after.elementFrameAxes);
}

TEST_F(MochiRodPoseTest, SetRodPosePreservesFrameAxesExactly) {
  for (bool const isClosedLoop : {false, true}) {
    Actor* rod = CreateRod(CreateShape(isClosedLoop));
    auto pose = test::GetRodPose(*rod);
    // Do not silently repair rounding errors in a captured simulation frame.
    pose.elementFrameAxes[0] = 1e-4_r;
    pose.elementFrameAxes[1] += 1e-4_r;
    rod->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
    auto const restored = test::GetRodPose(*rod);
    EXPECT_SPAN_EQ(pose.displacements, restored.displacements);
    EXPECT_SPAN_EQ(pose.elementFrameAxes, restored.elementFrameAxes);
    _scene->DestroyActor(rod);
  }
}

TEST_F(MochiRodPoseTest, GetRodPoseValidatesOutputSizes) {
  for (bool const isClosedLoop : {false, true}) {
    Actor* rod = CreateRod(CreateShape(isClosedLoop));
    auto pose = test::GetRodPose(*rod);
    Error displacementsError;
    rod->GetRodPose(
        Span<real>(pose.displacements.data(), pose.displacements.size() - 1),
        pose.elementFrameAxes,
        displacementsError);
    EXPECT_STREQ(
        "Rod displacements must have 3 values per node.", displacementsError.GetDescription());
    Error axesError;
    rod->GetRodPose(
        pose.displacements,
        Span<real>(pose.elementFrameAxes.data(), pose.elementFrameAxes.size() - 1),
        axesError);
    EXPECT_STREQ(
        "Rod element frame axes must have 3 values per element.", axesError.GetDescription());
    _scene->DestroyActor(rod);
  }
}

TEST_F(MochiRodPoseTest, PoseApiIsRodOnly) {
  Actor* rod = CreateRod(CreateShape(/*isClosedLoop=*/false));
  Error displacementsError;
  EXPECT_TRUE(rod->GetDisplacements(displacementsError).empty());
  EXPECT_STREQ(
      "GetDisplacements is not supported for rod actors. Use GetRodPose.",
      displacementsError.GetDescription());

  auto pose = test::GetRodPose(*rod);
  Error setDisplacementsError;
  rod->SetDisplacements(pose.displacements, setDisplacementsError);
  EXPECT_STREQ(
      "SetDisplacements is not supported for rod actors. Use SetRodPose.",
      setDisplacementsError.GetDescription());
  Actor* cube = test::AddRigidCube(_scene);
  Error setError;
  cube->SetRodPose(pose.displacements, pose.elementFrameAxes, setError);
  EXPECT_STREQ("SetRodPose is only supported for rod actors.", setError.GetDescription());
  Error getError;
  cube->GetRodPose(pose.displacements, pose.elementFrameAxes, getError);
  EXPECT_STREQ("GetRodPose is only supported for rod actors.", getError.GetDescription());
}

// ---------------------------------------------------------------------------
// Rod plasticity
// ---------------------------------------------------------------------------

namespace {

// A copy of a plastic state, which is not copyable.
void CopyRodPlasticState(CRodPlasticState const& from, CRodPlasticState& to) {
  to.plasticCurvature = from.plasticCurvature;
  to.accumulatedPlasticCurvature = from.accumulatedPlasticCurvature;
  to.plasticTwist = from.plasticTwist;
  to.accumulatedPlasticTwist = from.accumulatedPlasticTwist;
  to.hasPendingReturn = from.hasPendingReturn;
}

void ExpectZeroRodPlasticState(CRodPlasticState const& state, bool hasPendingReturn = false) {
  EXPECT_EQ(hasPendingReturn, state.hasPendingReturn);
  for (Real2 const& curvature : state.plasticCurvature) {
    EXPECT_EQ(Real2{}, curvature);
  }
  for (Span<real const> const values :
       {MakeConstSpan(state.accumulatedPlasticCurvature),
        MakeConstSpan(state.plasticTwist),
        MakeConstSpan(state.accumulatedPlasticTwist)}) {
    for (real const value : values) {
      EXPECT_EQ(0_r, value);
    }
  }
}

void ExpectEqualRodPlasticStates(CRodPlasticState const& expected, CRodPlasticState const& actual) {
  EXPECT_EQ(expected.hasPendingReturn, actual.hasPendingReturn);
  EXPECT_SPAN_EQ(
      Flatten(MakeConstSpan(expected.plasticCurvature)),
      Flatten(MakeConstSpan(actual.plasticCurvature)));
  EXPECT_SPAN_EQ(
      MakeConstSpan(expected.accumulatedPlasticCurvature),
      MakeConstSpan(actual.accumulatedPlasticCurvature));
  EXPECT_SPAN_EQ(MakeConstSpan(expected.plasticTwist), MakeConstSpan(actual.plasticTwist));
  EXPECT_SPAN_EQ(
      MakeConstSpan(expected.accumulatedPlasticTwist),
      MakeConstSpan(actual.accumulatedPlasticTwist));
}

// A free straight rod along x, with frame axes along z, bent in the xy-plane about its frame axes
// with a uniform curvature k, or twisted about x at a uniform rate t, without stretching, and
// released. The turns β = 2·atan(k·h/2) between edges of length h give the discrete curvature
// density k exactly (likewise for twist), so the bend stores ½·EI₁·k² per unit length, and the
// twist ½·GJ·t². With the post-yield stiffness fraction φ, the radial return at the deformed pose
// leaves the plastic strain (1 - φ)·(k - k_y) and grows the yield surface to the moment at k. The
// springback is elastic, since the yield surface stays centered at zero moment, and a free rod
// comes to rest where every strain equals its plastic strain.
class MochiRodPlasticityScene : public test::MochiSceneTestBase {
 protected:
  static constexpr int kNumNodes = 11;
  static constexpr real kEdgeLength = 0.1_r;
  static constexpr Real2 kFlexuralStiffness = {2e-2_r, 1e-2_r};
  static constexpr real kTorsionalStiffness = 1e-2_r;
  static constexpr real kBentCurvature = 4_r;
  static constexpr real kYieldCurvature = 2_r;
  static constexpr real kBendingYieldEnergy =
      0.5_r * kFlexuralStiffness[0] * kYieldCurvature * kYieldCurvature;
  static constexpr real kTwistRate = 3_r;
  static constexpr real kYieldTwistRate = 1.5_r;
  static constexpr real kTorsionYieldEnergy =
      0.5_r * kTorsionalStiffness * kYieldTwistRate * kYieldTwistRate;
  static constexpr real kDt = 1_r;
  static constexpr real kCantileverFraction = 0.5_r;
  static constexpr real kCantileverDt = 0.1_r;

  Actor* _actor = nullptr;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    _scene->SetGravity(Real3{});
    SolverParams params = _scene->GetSolverParams();
    params.nonLinearSolver.absTol = 1e-8_r;
    _scene->SetSolverParams(params, ErrorAssert{});
  }

  static RodMaterialParams Material(
      std::optional<real> bendingYieldEnergyDensity,
      real bendingPostYieldStiffnessFraction,
      std::optional<real> torsionYieldEnergyDensity,
      real torsionPostYieldStiffnessFraction) {
    RodMaterialParams material;
    material.linearDensity = 0.1_r;
    material.linearRotationalInertia = 1e-4_r;
    material.axialStiffness = 1e3_r;
    material.flexuralStiffness = kFlexuralStiffness;
    material.torsionalStiffness = kTorsionalStiffness;
    material.bendingYieldEnergyDensity = bendingYieldEnergyDensity;
    material.bendingPostYieldStiffnessFraction = bendingPostYieldStiffnessFraction;
    material.torsionYieldEnergyDensity = torsionYieldEnergyDensity;
    material.torsionPostYieldStiffnessFraction = torsionPostYieldStiffnessFraction;
    return material;
  }

  // A material with the default post-yield stiffness fractions.
  static RodMaterialParams Material(
      std::optional<real> bendingYieldEnergyDensity,
      std::optional<real> torsionYieldEnergyDensity) {
    RodMaterialParams const defaults;
    return Material(
        bendingYieldEnergyDensity,
        defaults.bendingPostYieldStiffnessFraction,
        torsionYieldEnergyDensity,
        defaults.torsionPostYieldStiffnessFraction);
  }

  Actor* CreateRod(RodMaterialParams const& material, int numNodes = kNumNodes) {
    DynamicArray<Real3> nodes;
    for (int i = 0; i < numNodes; ++i) {
      nodes.push_back(Real3{kEdgeLength * StaticCast<real>(i), 0_r, 0_r});
    }
    ShapeHandle const shape = CreatePolylineShape(
        _scene->GetContext(),
        nodes,
        DynamicArray<Real3>(numNodes - 1, Real3{0_r, 0_r, 1_r}),
        /*isClosedLoop=*/false,
        ErrorAssert{});
    RodActorParams params;
    params.shape = shape;
    params.material = material;
    params.hasGravity = false;
    // These tests have no colliders. A lower penalty avoids the warning at this solver tolerance.
    params.contact.penaltyCoefficient = 1e6_r;
    _actor = _scene->CreateRodActor(params, ErrorAssert{});
    return _actor;
  }

  // Bends the rod with the curvature @p curvature in the xy-plane and twists it at the rate
  // @p twistRate, without stretching, and rigidly rotates it about z by @p rotation and translates
  // it by @p translation.
  static void Deform(
      Actor* actor,
      real curvature,
      real twistRate,
      real rotation = 0_r,
      Real3 const& translation = {}) {
    int const numNodes = actor->GetNumDofs() / fem::kNumRodFields;
    real const turn = 2_r * ATan(0.5_r * curvature * kEdgeLength);
    real const relativeTwist = 2_r * ATan(0.5_r * twistRate * kEdgeLength);
    DynamicArray<real> displacements(3 * numNodes);
    DynamicArray<real> frameAxes(3 * (numNodes - 1));
    Real3 position{};
    real heading = rotation;
    for (int i = 0; i < numNodes; ++i) {
      Real3 const deformed = position + translation;
      for (int d = 0; d < 3; ++d) {
        displacements[3 * i + d] = deformed[d] - (d == 0 ? kEdgeLength * StaticCast<real>(i) : 0_r);
      }
      if (i + 1 < numNodes) {
        if (i > 0) {
          heading += turn;
        }
        Real3 const tangent{Cos(heading), Sin(heading), 0_r};
        // The frame axis z, rotated about the tangent by the twist angle of the element.
        real const twist = relativeTwist * StaticCast<real>(i);
        Real3 const axis =
            Cos(twist) * Real3{0_r, 0_r, 1_r} + Sin(twist) * Cross(tangent, Real3{0_r, 0_r, 1_r});
        for (int d = 0; d < 3; ++d) {
          frameAxes[3 * i + d] = axis[d];
        }
        position += kEdgeLength * tangent;
      }
    }
    actor->SetRodPose(displacements, frameAxes, ErrorAssert{});
  }

  // The displacements of the bend/twist stencil @p stencil of @p actor.
  [[nodiscard]] fem::BatchRodVector<1> GatherStencilDisplacements(Actor* actor, int stencil) const {
    auto const& reg = GetRegistry();
    ecs::Entity const e = GetEntity(actor);
    fem::BatchRodVector<1> disp;
    fem::GatherBatchElementVector<1, fem::RodStencilElement, fem::kNumRodFields>(
        ecs::Get<CLocal2GlobalMap const>(reg, e).GetPaddedGlobalIndices(),
        NdArray<int, 1>{stencil},
        ecs::Get<CRodPose<TimeStep::Current> const>(reg, e).value.displacements.GetConstSpan(),
        disp);
    return disp;
  }

  // Strain densities (κ₁, κ₂, τ) of each bend/twist stencil of @p actor, as the kernels evaluate
  // them.
  [[nodiscard]] DynamicArray<Real3> MeasureStrains(Actor* actor) const {
    auto const& reg = GetRegistry();
    ecs::Entity const e = GetEntity(actor);
    auto const& mesh = ecs::Get<CPolylineMesh const>(reg, e);
    auto const& pose = ecs::Get<CRodPose<TimeStep::Current> const>(reg, e).value;
    Span<int const> const l2g = ecs::Get<CLocal2GlobalMap const>(reg, e).GetPaddedGlobalIndices();
    int const numStencils = mesh.isClosedLoop ? isize(mesh.nodes) : isize(mesh.nodes) - 2;
    DynamicArray<Real3> strains;
    for (int i = 0; i < numStencils; ++i) {
      NdArray<int, 1> const elementIndices{i};
      auto const s = fem::ComputeRodBendTwistStrains<1>(
          mesh.nodes,
          MakeConstSpan(pose.frameAxes),
          MakeConstSpan(ecs::Get<CRodReferenceBendTwist const>(reg, e).values),
          GatherStencilDisplacements(actor, i),
          elementIndices,
          l2g);
      strains.push_back(Real3{s.bending[0][0], s.bending[1][0], s.torsion[0][0]});
    }
    return strains;
  }

  // Largest relative change of an edge length.
  [[nodiscard]] static real MeasureMaxAxialStrain(Actor* actor) {
    auto const pose = test::GetRodPose(*actor);
    auto const displacements = Unflatten<Real3 const>(MakeConstSpan(pose.displacements));
    real maxStrain = 0_r;
    for (int i = 0; i + 1 < isize(displacements); ++i) {
      Real3 const edge = Real3{kEdgeLength, 0_r, 0_r} + displacements[i + 1] - displacements[i];
      maxStrain = Max(maxStrain, Abs(Norm(edge) / kEdgeLength - 1_r));
    }
    return maxStrain;
  }

  [[nodiscard]] CRodPlasticState const& GetPlasticState(Actor* actor) const {
    return ecs::Get<CRodPlasticState const>(GetRegistry(), GetEntity(actor));
  }

  void Step(int numSteps, real dt = kDt) {
    for (int i = 0; i < numSteps; ++i) {
      _scene->Step(dt);
    }
  }

  // Advances a copy of the plastic state of @p actor as the next step start would, at @p pose.
  void AdvanceCopy(Actor* actor, CRodPose<TimeStep::Current> const& pose, CRodPlasticState& out)
      const {
    auto const& reg = GetRegistry();
    ecs::Entity const e = GetEntity(actor);
    CopyRodPlasticState(GetPlasticState(actor), out);
    rod::AdvanceRodPlasticity(
        ecs::Included<TagRodActor>{},
        ecs::Get<CLocal2GlobalMap const>(reg, e),
        ecs::Get<CPolylineMesh const>(reg, e),
        ecs::Get<CRodReferenceBendTwist const>(reg, e),
        ecs::Get<CRodMaterialParams const>(reg, e),
        pose,
        out);
  }

  // Bend the three-node rod by moving its middle node and twist it by spinning its second
  // element. Both modes first yield during the solve.
  void LoadPastYield(Actor* rod, CRodPlasticState& returned) {
    auto params = _scene->GetSolverParams();
    params.integrationMethod = IntegrationMethod::BackwardEuler;
    params.nonLinearSolver.relTol = 1e-3_r;
    _scene->SetSolverParams(params, test::ExpectOK{});
    real constexpr kLoadingDt = 1e-3_r;
    DynamicArray<real> velocity(rod->GetNumDofs(), 0_r);
    velocity[fem::kNumRodFields + 1] = 0.5_r * kBentCurvature * Sqr(kEdgeLength) / kLoadingDt;
    velocity[fem::kNumRodFields + fem::kRodThetaDofOffset] = kTwistRate * kEdgeLength / kLoadingDt;
    rod->SetNodeVelocitiesLocal(velocity, test::ExpectOK{});
    Step(1, kLoadingDt);
    ASSERT_NE(ConvergenceStatus::Diverged, rod->GetConvergenceStatus());
    ExpectZeroRodPlasticState(GetPlasticState(rod), /*hasPendingReturn=*/true);
    auto const& pose = ecs::Get<CRodPose<TimeStep::Current> const>(GetRegistry(), GetEntity(rod));
    AdvanceCopy(rod, pose, returned);
    ASSERT_GT(returned.accumulatedPlasticCurvature[1], 0_r);
    ASSERT_GT(returned.accumulatedPlasticTwist[1], 0_r);
  }

  // A cantilever, clamped at its first element, loaded at its free end by a transverse force and a
  // torque beyond both yield moments, with bending and torsion plasticity. A post-yield stiffness
  // fraction of 0.5 keeps the yielded curvatures moderate.
  Actor* CreateLoadedCantilever() {
    Actor* rod = CreateRod(Material(
        kBendingYieldEnergy, kCantileverFraction, kTorsionYieldEnergy, kCantileverFraction));
    rod->SetRecenteringParams({.useRecentering = false}, ErrorAssert{});
    for (int node : {0, 1}) {
      DeformableNodePositionConstraintParams pin;
      pin.actor = rod->GetHandle();
      pin.nodeIndex = node;
      pin.position = Real3{kEdgeLength * StaticCast<real>(node), 0_r, 0_r};
      pin.stiffness = 1e4_r;
      _scene->CreateDeformableNodePositionConstraint(pin, ErrorAssert{});
    }
    RodElementRotationConstraintParams clamp;
    clamp.actor = rod->GetHandle();
    clamp.elementIndex = 0;
    clamp.stiffness = 1e2_r;
    _scene->CreateRodElementRotationConstraint(clamp, ErrorAssert{});
    // The clamp moments 1.5·Y exceed the yield moments Y = EI₁·k_y and GJ·t_y.
    real const length = kEdgeLength * StaticCast<real>(kNumNodes - 1);
    std::array<int, 2> const dofs = {
        fem::kNumRodFields * (kNumNodes - 1) + 1,
        fem::kNumRodFields * (kNumNodes - 2) + fem::kRodThetaDofOffset};
    std::array<real, 2> const forces = {
        1.5_r * kFlexuralStiffness[0] * kYieldCurvature / length,
        1.5_r * kTorsionalStiffness * kYieldTwistRate};
    rod->SetExternalForcesOnDofs(dofs, forces, ErrorAssert{});
    return rod;
  }
};

} // namespace

// Equal and opposite torques on two edges drive a small, resolved increment past yield. The
// nearly elastic unloading tangent would miss most of the increment in four iterations.
TEST_F(MochiRodPlasticityScene, TorqueDrivenLoadingJustPastYield) {
  constexpr real kYield = 0.5_r;
  constexpr real kIncrement = 1e-3_r * kYield;
  constexpr real kTarget = kYield + kIncrement;
  constexpr real kStep = 0.04_r;
  auto material = Material(std::nullopt, 0.5_r * kTorsionalStiffness * Sqr(kYield));
  // Keep the axial forces due to rounding errors below the force tolerance.
  material.axialStiffness = 1e-2_r;
  Actor* rod = CreateRod(material, 3);
  Deform(rod, 0_r, kYield);
  // Only torque is out of balance. Measure it in N·m, without scaling by the small inertia.
  auto params = _scene->GetSolverParams();
  params.integrationMethod = IntegrationMethod::BackwardEuler;
  params.nonLinearSolver.convergenceMode = NonLinearSolverConvergenceMode::Global;
  params.nonLinearSolver.maxIter = 4;
  _scene->SetSolverParams(params, test::ExpectOK{});

  // τ = 2 tan(θ/2)/L. Each edge rotates by half the change in relative angle θ, and
  // the material torque pulls back to the angular DoF with the factor sec²(θ/2).
  real const halfTurn = ATan(0.5_r * kEdgeLength * kTarget);
  real const delta = halfTurn - ATan(0.5_r * kEdgeLength * kYield);
  real const moment =
      kTorsionalStiffness * (kYield + material.torsionPostYieldStiffnessFraction * kIncrement);
  real const torque = moment * (1_r + Sqr(0.5_r * kEdgeLength * kTarget)) +
      material.linearRotationalInertia * kEdgeLength * delta / Sqr(kStep);
  std::array<int, 2> const dofs{
      fem::kRodThetaDofOffset, fem::kNumRodFields + fem::kRodThetaDofOffset};
  std::array<real, 2> const values{-torque, torque};
  rod->SetExternalForcesOnDofs(dofs, values, test::ExpectOK{});
  Step(1, kStep);
  EXPECT_EQ(ConvergenceStatus::Converged, rod->GetConvergenceStatus());
  EXPECT_NEAR(kTarget, MeasureStrains(rod)[0][2], 0.05_r * kIncrement);
}

// Released below the yield strain, or without plasticity, a bent or twisted rod springs back
// straight, without plastic strain. Beyond it, it keeps the permanent set of the radial return,
// all of it without hardening, and less with the default hardening. The other mode, and the edge
// lengths, stay unstrained.
TEST_F(MochiRodPlasticityScene, PermanentSetAfterRelease) {
  real constexpr kTol = 0.01_r;
  real const defaultFraction = RodMaterialParams{}.bendingPostYieldStiffnessFraction;
  struct Case {
    std::optional<real> yieldEnergyScale; // Relative to the yield energy of the test.
    real postYieldStiffnessFraction;
    real expectedSetFraction; // Of the strain beyond yield.
  };
  for (bool const twist : {false, true}) {
    real const strain = twist ? kTwistRate : kBentCurvature;
    real const yieldStrain = twist ? kYieldTwistRate : kYieldCurvature;
    real const yieldEnergy = twist ? kTorsionYieldEnergy : kBendingYieldEnergy;
    for (Case const& c :
         {Case{
              .yieldEnergyScale = std::nullopt,
              .postYieldStiffnessFraction = defaultFraction,
              .expectedSetFraction = 0_r},
          Case{
              .yieldEnergyScale = 16_r,
              .postYieldStiffnessFraction = defaultFraction,
              .expectedSetFraction = 0_r},
          Case{
              .yieldEnergyScale = 1_r,
              .postYieldStiffnessFraction = 0_r,
              .expectedSetFraction = 1_r},
          Case{
              .yieldEnergyScale = 1_r,
              .postYieldStiffnessFraction = defaultFraction,
              .expectedSetFraction = 1_r - defaultFraction}}) {
      SCOPED_TRACE(twist);
      SCOPED_TRACE(c.yieldEnergyScale.value_or(-1_r));
      SCOPED_TRACE(c.postYieldStiffnessFraction);
      std::optional<real> const yield =
          c.yieldEnergyScale ? std::optional{*c.yieldEnergyScale * yieldEnergy} : std::nullopt;
      Actor* rod = CreateRod(
          twist ? Material(std::nullopt, defaultFraction, yield, c.postYieldStiffnessFraction)
                : Material(yield, c.postYieldStiffnessFraction, std::nullopt, defaultFraction));
      Deform(rod, twist ? 0_r : kBentCurvature, twist ? kTwistRate : 0_r);
      for (Real3 const& s : MeasureStrains(rod)) {
        EXPECT_NEAR(strain, s[twist ? 2 : 0], 1e-4_r * strain);
      }
      Step(10);
      real const expected = c.expectedSetFraction * (strain - yieldStrain);
      for (Real3 const& s : MeasureStrains(rod)) {
        EXPECT_NEAR(expected, s[twist ? 2 : 0], kTol * strain);
        EXPECT_NEAR(0_r, s[twist ? 0 : 2], kTol * strain);
        EXPECT_NEAR(0_r, s[1], kTol * strain);
      }
      EXPECT_LT(MeasureMaxAxialStrain(rod), 1e-4_r);
      if (yield && c.expectedSetFraction == 0_r) {
        ExpectZeroRodPlasticState(GetPlasticState(rod), /*hasPendingReturn=*/true);
      }
      _scene->DestroyActor(rod);
    }
  }
}

// With both modes plastic and an isotropic flexural stiffness, bending and twisting together
// leaves each mode its own permanent set.
TEST_F(MochiRodPlasticityScene, CombinedBendAndTwistKeepIndependentSets) {
  real const fraction = RodMaterialParams{}.bendingPostYieldStiffnessFraction;
  RodMaterialParams material = Material(kBendingYieldEnergy, kTorsionYieldEnergy);
  material.flexuralStiffness = {kFlexuralStiffness[0], kFlexuralStiffness[0]};
  Actor* rod = CreateRod(material);
  Deform(rod, kBentCurvature, kTwistRate);
  Step(10);
  for (Real3 const& s : MeasureStrains(rod)) {
    EXPECT_NEAR(
        (1_r - fraction) * (kBentCurvature - kYieldCurvature),
        Norm(Real2{s[0], s[1]}),
        0.02_r * kBentCurvature);
    EXPECT_NEAR((1_r - fraction) * (kTwistRate - kYieldTwistRate), s[2], 0.02_r * kTwistRate);
  }
  EXPECT_LT(MeasureMaxAxialStrain(rod), 1e-4_r);
}

// Axial stretch does not yield: a stretched, plastic rod springs back to its length without plastic
// strain.
TEST_F(MochiRodPlasticityScene, AxialStretchStaysElastic) {
  Actor* rod = CreateRod(Material(kBendingYieldEnergy, kTorsionYieldEnergy));
  auto pose = test::GetRodPose(*rod);
  for (int i = 0; i < kNumNodes; ++i) {
    pose.displacements[3 * i] = 0.1_r * kEdgeLength * StaticCast<real>(i);
  }
  rod->SetRodPose(pose.displacements, pose.elementFrameAxes, ErrorAssert{});
  EXPECT_NEAR(0.1_r, MeasureMaxAxialStrain(rod), 1e-5_r);
  Step(10);
  EXPECT_LT(MeasureMaxAxialStrain(rod), 1e-5_r);
  ExpectZeroRodPlasticState(GetPlasticState(rod), /*hasPendingReturn=*/true);
}

// The plastic state is material-local: a rigidly rotated and translated deformed pose, which the
// step start recenters, reaches the same plastic state.
TEST_F(MochiRodPlasticityScene, RigidMotionKeepsPlasticState) {
  RodMaterialParams const material = Material(kBendingYieldEnergy, kTorsionYieldEnergy);
  Actor* reference = CreateRod(material);
  Actor* moved = CreateRod(material);
  Deform(reference, kBentCurvature, kTwistRate);
  Deform(moved, kBentCurvature, kTwistRate, /*rotation*/ 1_r, Real3{30_r, -20_r, 10_r});
  Step(1);
  CRodPlasticState const& expected = GetPlasticState(reference);
  CRodPlasticState const& actual = GetPlasticState(moved);
  ASSERT_GT(expected.accumulatedPlasticCurvature[1], 0_r);
  ASSERT_GT(expected.accumulatedPlasticTwist[1], 0_r);
  real constexpr kTol = 1e-4_r;
  for (int i = 0; i < kNumNodes; ++i) {
    for (int c = 0; c < 2; ++c) {
      EXPECT_NEAR(
          expected.plasticCurvature[i][c], actual.plasticCurvature[i][c], kTol * kBentCurvature);
    }
    EXPECT_NEAR(expected.plasticTwist[i], actual.plasticTwist[i], kTol * kTwistRate);
  }
}

// Every integration method advances the plastic state once per step, at its start, from the end of
// the last step: it is the return of the plastic state that the last step used. For DIRK23, whose
// last stage is not the end of the step, a return from the last stage would differ.
TEST_F(MochiRodPlasticityScene, AdvancesFromTheEndOfEachStep) {
  for (int m = 0; m < static_cast<int>(IntegrationMethod::Count); ++m) {
    auto const method = static_cast<IntegrationMethod>(m);
    SCOPED_TRACE(static_cast<int>(method));
    test::SetSceneIntegrationMethod(_scene, method);
    Actor* rod = CreateLoadedCantilever();
    auto const& reg = GetRegistry();
    ecs::Entity const e = GetEntity(rod);
    real maxStageDifference = 0_r;
    for (int step = 0; step < 10; ++step) {
      CRodPlasticState expected;
      AdvanceCopy(rod, ecs::Get<CRodPose<TimeStep::Current> const>(reg, e), expected);
      auto const& intPoses = ecs::Get<CIntegrationRodPoses const>(reg, e);
      if (step > 0 && !intPoses.stages.empty()) {
        CRodPlasticState fromLastStage;
        AdvanceCopy(rod, CRodPose<TimeStep::Current>(intPoses.stages.back().value), fromLastStage);
        for (int i = 0; i < kNumNodes; ++i) {
          maxStageDifference =
              Max(maxStageDifference,
                  Abs(fromLastStage.accumulatedPlasticCurvature[i] -
                      expected.accumulatedPlasticCurvature[i]));
        }
      }
      Step(1, kCantileverDt);
      ASSERT_NE(ConvergenceStatus::Diverged, rod->GetConvergenceStatus());
      expected.hasPendingReturn = true;
      ExpectEqualRodPlasticStates(expected, GetPlasticState(rod));
    }
    EXPECT_GT(GetPlasticState(rod).accumulatedPlasticCurvature[1], 0_r);
    EXPECT_GT(GetPlasticState(rod).accumulatedPlasticTwist[1], 0_r);
    if (method == IntegrationMethod::DIRK23) {
      EXPECT_GT(maxStageDifference, 1e-3_r * kYieldCurvature);
    }
    _scene->DestroyActor(rod);
  }
}

// Capture and restore reproduce the trajectory, which depends on the plastic state.
TEST_F(MochiRodPlasticityScene, CaptureRestoreReproducesPlasticState) {
  Actor* rod = CreateLoadedCantilever();
  Step(3, kCantileverDt);
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});
  CRodPlasticState captured;
  CopyRodPlasticState(GetPlasticState(rod), captured);
  Step(3, kCantileverDt);
  auto const pose = test::GetRodPose(*rod);
  CRodPlasticState plastic;
  CopyRodPlasticState(GetPlasticState(rod), plastic);
  auto const total = [](CRodPlasticState const& state) {
    return HSum(MakeConstSpan(state.accumulatedPlasticCurvature)) +
        HSum(MakeConstSpan(state.accumulatedPlasticTwist));
  };
  ASSERT_GT(total(plastic), total(captured));

  _scene->RestoreState(state, /*releaseImmediately*/ true, test::ExpectOK{});
  ExpectEqualRodPlasticStates(captured, GetPlasticState(rod));
  Step(3, kCantileverDt);
  EXPECT_SPAN_EQ(pose.displacements, test::GetRodPose(*rod).displacements);
  ExpectEqualRodPlasticStates(plastic, GetPlasticState(rod));
}

// A solve-free assembly (UpdateQueries) keeps the plastic state that the last step used, and
// reproduces its constraint forces.
TEST_F(MochiRodPlasticityScene, SolveFreeAssemblyKeepsPlasticState) {
  Actor* rod = CreateRod(Material(kBendingYieldEnergy, kTorsionYieldEnergy), 3);
  RodElementRotationConstraintParams params;
  params.actor = rod->GetHandle();
  params.elementIndex = 1;
  params.stiffness = 1e-3_r;
  Constraint* constraint = _scene->CreateRodElementRotationConstraint(params, ErrorAssert{});
  constraint->RegisterQuery(QueryType::ConstraintForce, test::ExpectOK{});
  CRodPlasticState returned;
  LoadPastYield(rod, returned);
  auto const force = constraint->GetForce(test::ExpectOK{});
  DynamicArray<real> const stepForce(force.begin(), force.end());
  CRodPlasticState before;
  CopyRodPlasticState(GetPlasticState(rod), before);

  // UpdateQueries restores the scene after assembly, so inspect the single island before then.
  CRodPlasticState duringAssembly;
  island::SetTestCallback_AssembledResidual(GetRegistry(), [&](ecs::Entity, auto) {
    CopyRodPlasticState(GetPlasticState(rod), duringAssembly);
  });
  MOCHI_DEFER(island::SetTestCallback_AssembledResidual(GetRegistry(), {}));
  _scene->UpdateQueries(test::ExpectOK{});
  ExpectEqualRodPlasticStates(before, duringAssembly);
  ExpectEqualRodPlasticStates(before, GetPlasticState(rod));
  EXPECT_TRUE(
      test::NearEqualSpan(
          MakeConstSpan(stepForce), constraint->GetForce(test::ExpectOK{}), 1e-5_r));
}

TEST_F(MochiRodPlasticityScene, PoseEditsCommitOnlyTheSolvedEndpoint) {
  Actor* rod = CreateRod(Material(kBendingYieldEnergy, 0.5_r, kTorsionYieldEnergy, 0.5_r), 3);
  CRodPlasticState returned;
  LoadPastYield(rod, returned);
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});
  rod->SetZeroDisplacementsAndVelocities(test::ExpectOK{});
  ExpectZeroRodPlasticState(GetPlasticState(rod));
  _scene->RestoreState(state, /*releaseImmediately=*/true, test::ExpectOK{});
  ExpectZeroRodPlasticState(GetPlasticState(rod), /*hasPendingReturn=*/true);

  rod->SetRootTransform(GetRodTransformTestCases().back().worldFromLocal, test::ExpectOK{});
  DynamicArray<real> const zero(rod->GetNumDofs(), 0_r);
  rod->SetNodeVelocitiesLocal(zero, test::ExpectOK{});
  auto pose = test::GetRodPose(*rod);
  rod->SetRodPose({}, pose.elementFrameAxes, test::ExpectNotOK{});
  ExpectZeroRodPlasticState(GetPlasticState(rod), /*hasPendingReturn=*/true);
  pose.elementFrameAxes[0] = kInf;
  rod->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectNotOK{});
  ExpectZeroRodPlasticState(GetPlasticState(rod), /*hasPendingReturn=*/true);

  Deform(rod, 0_r, 0_r);
  returned.hasPendingReturn = false;
  ExpectEqualRodPlasticStates(returned, GetPlasticState(rod));
  // Neither unsolved excursion belongs to the loading path.
  Deform(rod, kBentCurvature, -kTwistRate);
  Deform(rod, -kBentCurvature, kTwistRate);
  Deform(rod, 0_r, 0_r);
  ExpectEqualRodPlasticStates(returned, GetPlasticState(rod));
  Step(1);
  returned.hasPendingReturn = true;
  ExpectEqualRodPlasticStates(returned, GetPlasticState(rod));
}

// A released rod set straight is within the grown yield surface, so it springs back to its
// permanent set. An explicit reset instead restores the stress-free reference configuration.
TEST_F(MochiRodPlasticityScene, PoseEditsAndResets) {
  real const fraction = RodMaterialParams{}.bendingPostYieldStiffnessFraction;
  // With an isotropic flexural stiffness, the twist does not change the bending yield.
  RodMaterialParams material = Material(kBendingYieldEnergy, kTorsionYieldEnergy);
  material.flexuralStiffness = {kFlexuralStiffness[0], kFlexuralStiffness[0]};
  Actor* rod = CreateRod(material);
  real const bendingSet = (1_r - fraction) * (kBentCurvature - kYieldCurvature);
  real const twistSet = (1_r - fraction) * (kTwistRate - kYieldTwistRate);
  auto const expectStrains = [&](real curvature, real twistRate) {
    for (Real3 const& s : MeasureStrains(rod)) {
      EXPECT_NEAR(curvature, Norm(Real2{s[0], s[1]}), 0.02_r * kBentCurvature);
      EXPECT_NEAR(twistRate, s[2], 0.02_r * kTwistRate);
    }
  };

  Deform(rod, kBentCurvature, kTwistRate);
  Step(10);
  expectStrains(bendingSet, twistSet);
  CRodPlasticState released;
  CopyRodPlasticState(GetPlasticState(rod), released);

  Deform(rod, 0_r, 0_r);
  released.hasPendingReturn = false;
  ExpectEqualRodPlasticStates(released, GetPlasticState(rod));
  Step(10);
  released.hasPendingReturn = true;
  ExpectEqualRodPlasticStates(released, GetPlasticState(rod));
  expectStrains(bendingSet, twistSet);

  rod->SetZeroDisplacementsAndVelocities(test::ExpectOK{});
  ExpectZeroRodPlasticState(GetPlasticState(rod));
  Step(2);
  expectStrains(0_r, 0_r);
}

TEST_F(MochiRodPlasticityScene, DivergedStepRestoresReferenceState) {
  real constexpr kStepDt = 0.01_r;
  auto const& reg = GetRegistry();
  TransformRT const root = GetRodTransformTestCases().back().worldFromLocal;
  for (auto const method :
       {IntegrationMethod::BackwardEuler,
        IntegrationMethod::SymplecticDIRK12,
        IntegrationMethod::DIRK23,
        IntegrationMethod::DIRK22,
        IntegrationMethod::BDF2}) {
    SCOPED_TRACE(static_cast<int>(method));
    test::SetSceneIntegrationMethod(_scene, method);
    Actor* rod = CreateRod(Material(kBendingYieldEnergy, kTorsionYieldEnergy));
    rod->SetRecenteringParams({.useRecentering = false}, test::ExpectOK{});
    rod->SetRootTransform(root, test::ExpectOK{});
    auto const rest = test::GetRodPose(*rod);
    DynamicArray<real> const zero(rod->GetNumDofs(), 0_r);
    auto const e = GetEntity(rod);
    auto const& poses = ecs::Get<CIntegrationRodPoses const>(reg, e);
    auto const& velocities =
        ecs::Get<CIntegrationVelocitySlices<DisplacementLayer::Default> const>(reg, e);
    Deform(rod, kBentCurvature, kTwistRate);
    Step(2, kStepDt);
    ASSERT_GT(GetPlasticState(rod).accumulatedPlasticCurvature[1], 0_r);
    ASSERT_GT(GetPlasticState(rod).accumulatedPlasticTwist[1], 0_r);
    ASSERT_FALSE(std::ranges::equal(zero, rod->GetNodeVelocitiesLocal(test::ExpectOK{})));
    if (method == IntegrationMethod::BDF2) {
      ASSERT_FALSE(poses.prevSteps.empty());
      ASSERT_FALSE(velocities.prevSteps.empty());
    }

    SolverParams const params = _scene->GetSolverParams();
    SolverParams divergingParams = params;
    divergingParams.nonLinearSolver.absTol = 0_r;
    divergingParams.nonLinearSolver.relTol = 0_r;
    divergingParams.nonLinearSolver.relStepTol = 0_r;
    divergingParams.nonLinearSolver.absDivTol = 1e-30_r;
    _scene->SetSolverParams(divergingParams, test::ExpectOK{});
    {
      test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);
      Step(1, kStepDt);
    }
    ASSERT_EQ(ConvergenceStatus::Diverged, rod->GetConvergenceStatus());
    EXPECT_EQ(root, rod->GetRootTransform());
    EXPECT_SPAN_EQ(zero, test::GetDofValues(*rod));
    EXPECT_SPAN_EQ(rest.elementFrameAxes, test::GetRodPose(*rod).elementFrameAxes);
    EXPECT_SPAN_EQ(MakeConstSpan(zero), rod->GetNodeVelocitiesLocal(test::ExpectOK{}));
    EXPECT_TRUE(poses.prevSteps.empty());
    EXPECT_TRUE(velocities.prevSteps.empty());
    ExpectZeroRodPlasticState(GetPlasticState(rod));

    // A new pose after divergence still participates in the next step's return.
    _scene->SetSolverParams(params, test::ExpectOK{});
    Deform(rod, kBentCurvature, kTwistRate);
    ExpectZeroRodPlasticState(GetPlasticState(rod));
    Step(1, kStepDt);
    EXPECT_GT(GetPlasticState(rod).accumulatedPlasticCurvature[1], 0_r);
    EXPECT_GT(GetPlasticState(rod).accumulatedPlasticTwist[1], 0_r);
    _scene->DestroyActor(rod);
  }
}

// The batched advance matches the per-stencil return of each center node, for open rods and closed
// loops whose stencil counts leave partial tail batches, and leaves the endpoints of an open rod
// untouched.
TEST_F(MochiRodPlasticityScene, AdvanceMatchesPerStencilReturn) {
  int constexpr kOddNodes = 13;
  static_assert(
      (kOddNodes - 2) % kDefaultFemBatchSize != 0 && kOddNodes % kDefaultFemBatchSize != 0);
  for (bool const isClosedLoop : {false, true}) {
    SCOPED_TRACE(isClosedLoop);
    DynamicArray<Real3> nodes;
    DynamicArray<Real3> frameAxes;
    for (int i = 0; i < kOddNodes; ++i) {
      real const angle = 2_r * kPI * StaticCast<real>(i) / StaticCast<real>(kOddNodes);
      nodes.push_back(
          isClosedLoop ? Real3{0.3_r * Cos(angle), 0.3_r * Sin(angle), 0_r}
                       : Real3{kEdgeLength * StaticCast<real>(i), 0_r, 0_r});
    }
    int const numElements = isClosedLoop ? kOddNodes : kOddNodes - 1;
    for (int i = 0; i < numElements; ++i) {
      frameAxes.push_back(Real3{0_r, 0_r, 1_r});
    }
    RodActorParams params;
    params.shape =
        CreatePolylineShape(_scene->GetContext(), nodes, frameAxes, isClosedLoop, ErrorAssert{});
    params.material = Material(kBendingYieldEnergy, 0.2_r, kTorsionYieldEnergy, 0.3_r);
    params.hasGravity = false;
    params.contact.penaltyCoefficient = 1e6_r;
    Actor* rod = _scene->CreateRodActor(params, ErrorAssert{});
    // Bend and twist the rod nonuniformly.
    auto pose = test::GetRodPose(*rod);
    for (int i = 0; i < kOddNodes; ++i) {
      real const s = StaticCast<real>(i) / StaticCast<real>(kOddNodes);
      pose.displacements[3 * i + 2] = 0.3_r * Sin(5_r * s);
    }
    DynamicArray<Real3> deformedNodes;
    for (int i = 0; i < kOddNodes; ++i) {
      deformedNodes.push_back(
          nodes[i] + Unflatten<Real3 const>(MakeConstSpan(pose.displacements))[i]);
    }
    for (int i = 0; i < numElements; ++i) {
      Real3 const tangent = Normalize(deformedNodes[(i + 1) % kOddNodes] - deformedNodes[i]);
      Real3 const normal = Normalize(Cross(tangent, Real3{0_r, 0_r, 1_r}));
      real const twist = 0.4_r * StaticCast<real>(i * i % 5);
      Real3 const axis = Cos(twist) * Cross(normal, tangent) + Sin(twist) * normal;
      for (int d = 0; d < 3; ++d) {
        pose.elementFrameAxes[3 * i + d] = axis[d];
      }
    }
    rod->SetRodPose(pose.displacements, pose.elementFrameAxes, ErrorAssert{});

    auto& reg = GetRegistry();
    ecs::Entity const e = GetEntity(rod);
    auto& state = ecs::Get<CRodPlasticState>(reg, e);
    for (int i = 0; i < kOddNodes; ++i) {
      state.plasticCurvature[i] = Real2{0.1_r * StaticCast<real>(i % 3), -0.2_r};
      state.accumulatedPlasticCurvature[i] = 1e-3_r * StaticCast<real>(i);
      state.plasticTwist[i] = -0.3_r + 0.05_r * StaticCast<real>(i);
      state.accumulatedPlasticTwist[i] = 2e-3_r * StaticCast<real>(i);
    }
    CRodPlasticState before;
    CopyRodPlasticState(state, before);
    CRodPlasticState advanced;
    AdvanceCopy(rod, ecs::Get<CRodPose<TimeStep::Current> const>(reg, e), advanced);

    auto const& material = ecs::Get<CRodMaterialParams const>(reg, e);
    auto const& pose0 = ecs::Get<CRodPose<TimeStep::Current> const>(reg, e).value;
    Span<int const> const l2g = ecs::Get<CLocal2GlobalMap const>(reg, e).GetPaddedGlobalIndices();
    int const numStencils = isClosedLoop ? kOddNodes : kOddNodes - 2;
    DynamicArray<bool> isCenter(kOddNodes, false);
    int numYielded = 0;
    for (int i = 0; i < numStencils; ++i) {
      NdArray<int, 1> const elementIndices{i};
      int const center = (i + 1) % kOddNodes;
      isCenter[center] = true;
      auto bending = fem::GatherRodPlasticity<1, 2>(
          kBendingYieldEnergy,
          0.2_r,
          Flatten(MakeConstSpan(before.plasticCurvature)),
          MakeConstSpan(before.accumulatedPlasticCurvature),
          elementIndices,
          l2g);
      auto torsion = fem::GatherRodPlasticity<1, 1>(
          kTorsionYieldEnergy,
          0.3_r,
          MakeConstSpan(before.plasticTwist),
          MakeConstSpan(before.accumulatedPlasticTwist),
          elementIndices,
          l2g);
      fem::ReturnRodPlasticity<1>(
          nodes,
          MakeConstSpan(pose0.frameAxes),
          MakeConstSpan(ecs::Get<CRodReferenceBendTwist const>(reg, e).values),
          GatherStencilDisplacements(rod, i),
          elementIndices,
          l2g,
          material.flexuralStiffness,
          material.torsionalStiffness,
          &bending,
          &torsion);
      real constexpr kTol = 1e-5_r;
      for (int c = 0; c < 2; ++c) {
        EXPECT_NEAR(bending.plasticStrain[c][0], advanced.plasticCurvature[center][c], kTol);
      }
      EXPECT_NEAR(
          bending.accumulatedPlasticStrain[0], advanced.accumulatedPlasticCurvature[center], kTol);
      EXPECT_NEAR(torsion.plasticStrain[0][0], advanced.plasticTwist[center], kTol);
      EXPECT_NEAR(
          torsion.accumulatedPlasticStrain[0], advanced.accumulatedPlasticTwist[center], kTol);
      numYielded +=
          advanced.accumulatedPlasticCurvature[center] > before.accumulatedPlasticCurvature[center];
    }
    EXPECT_GT(numYielded, 0);
    for (int i = 0; i < kOddNodes; ++i) {
      EXPECT_EQ(isClosedLoop || (i > 0 && i < kOddNodes - 1), isCenter[i]);
      if (!isCenter[i]) {
        EXPECT_EQ(before.plasticCurvature[i], advanced.plasticCurvature[i]);
        EXPECT_EQ(before.accumulatedPlasticCurvature[i], advanced.accumulatedPlasticCurvature[i]);
        EXPECT_EQ(before.plasticTwist[i], advanced.plasticTwist[i]);
        EXPECT_EQ(before.accumulatedPlasticTwist[i], advanced.accumulatedPlasticTwist[i]);
      }
    }
    _scene->DestroyActor(rod);
  }
}

// Only rods with bending or torsion plasticity keep a plastic state, one entry per node of each
// plastic mode, zero at creation.
TEST_F(MochiRodPlasticityScene, PlasticStateComponent) {
  for (bool const bending : {false, true}) {
    for (bool const torsion : {false, true}) {
      SCOPED_TRACE(bending);
      SCOPED_TRACE(torsion);
      Actor* rod = CreateRod(Material(
          bending ? std::optional{kBendingYieldEnergy} : std::nullopt,
          torsion ? std::optional{kTorsionYieldEnergy} : std::nullopt));
      ASSERT_EQ(bending || torsion, ecs::Has<CRodPlasticState>(GetRegistry(), GetEntity(rod)));
      if (bending || torsion) {
        auto const& state = GetPlasticState(rod);
        int const bendingCount = bending ? kNumNodes : 0;
        int const torsionCount = torsion ? kNumNodes : 0;
        EXPECT_EQ(bendingCount, isize(state.plasticCurvature));
        EXPECT_EQ(bendingCount, isize(state.accumulatedPlasticCurvature));
        EXPECT_EQ(torsionCount, isize(state.plasticTwist));
        EXPECT_EQ(torsionCount, isize(state.accumulatedPlasticTwist));
        ExpectZeroRodPlasticState(state);
      }
      _scene->DestroyActor(rod);
    }
  }
}

// Validation of the yield energy densities, post-yield stiffness fractions and the stiffnesses that
// plasticity requires.
TEST_F(MochiRodPlasticityScene, ValidatesPlasticityParams) {
  auto const expectCreation = [&](RodMaterialParams const& material, bool ok) {
    DynamicArray<Real3> nodes;
    for (int i = 0; i < 4; ++i) {
      nodes.push_back(Real3{kEdgeLength * StaticCast<real>(i), 0_r, 0_r});
    }
    RodActorParams params;
    params.shape = CreatePolylineShape(
        _scene->GetContext(),
        nodes,
        DynamicArray<Real3>(3, Real3{0_r, 0_r, 1_r}),
        /*isClosedLoop=*/false,
        ErrorAssert{});
    params.material = material;
    Error error;
    Actor* rod = _scene->CreateRodActor(params, error);
    EXPECT_EQ(ok, error.IsOK()) << error.GetDescription();
    if (rod) {
      _scene->DestroyActor(rod);
    }
  };
  real const fraction = RodMaterialParams{}.bendingPostYieldStiffnessFraction;
  real constexpr kNaN = std::numeric_limits<real>::quiet_NaN();
  for (bool const bending : {false, true}) {
    SCOPED_TRACE(bending);
    auto const material = [&](std::optional<real> yield, real f) {
      return bending ? Material(yield, f, std::nullopt, fraction)
                     : Material(std::nullopt, fraction, yield, f);
    };
    expectCreation(material(1e-3_r, 0_r), true);
    expectCreation(material(1e-3_r, 0.5_r), true);
    for (real const invalid : {0_r, -1_r, kInf, kNaN}) {
      expectCreation(material(invalid, fraction), false);
    }
    for (real const invalid : {-0.1_r, 1_r, kInf, kNaN}) {
      expectCreation(material(1e-3_r, invalid), false);
      // The fraction is validated even when the mode is elastic.
      expectCreation(material(std::nullopt, invalid), false);
    }
    // Plasticity requires the stiffness of its mode, which elastic rods may set to zero.
    RodMaterialParams zeroStiffness = material(1e-3_r, fraction);
    if (bending) {
      zeroStiffness.flexuralStiffness[1] = 0_r;
    } else {
      zeroStiffness.torsionalStiffness = 0_r;
    }
    expectCreation(zeroStiffness, false);
    if (bending) {
      zeroStiffness.bendingYieldEnergyDensity.reset();
    } else {
      zeroStiffness.torsionYieldEnergyDensity.reset();
    }
    expectCreation(zeroStiffness, true);
  }
}
