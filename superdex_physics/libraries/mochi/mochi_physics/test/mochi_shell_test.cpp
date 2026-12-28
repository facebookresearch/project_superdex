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
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_physics/src/mochi_contact.h>
#include <mochi_physics/src/mochi_island.h>
#include <mochi_physics/src/mochi_linear_contact_skin.h>
#include <mochi_physics/src/mochi_point_cloud_contact.h>
#include <mochi_physics/src/mochi_rod.h>
#include <mochi_physics/src/mochi_shell.h>
#include <mochi_physics/src/mochi_step.h>
#include "mochi_core/test/mochi_test_helpers.h"
#include "mochi_physics_test_fixture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <tuple>
#include <type_traits>

using namespace mochi;
using namespace mochi::shell;
using namespace mochi::experimental;

class MochiShellActorUnitCubeScene : public test::MochiSceneTestBase {
 protected:
  Actor* _actor = nullptr;

 public:
  void SetUp() override {
    test::MochiSceneTestBase::SetUp();

    // Create shell actor
    // This is a cube of size 1, centered at 0.5
    auto& reg = GetRegistry();
    auto&& [unitCubeCoordinates, unitCubeConnectivity] = test::CreateMinimalTriMeshUnitCube();
    ShellActorParams params;
    params.material.arealDensity = 1_r;
    params.colliderType = ColliderType::Auto;
    // Set reasonable membrane stiffness parameters (roughly corresponding to E=100, nu=0.25).
    params.material.membraneLambda = 40_r;
    params.material.membraneMu = 40_r;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(unitCubeCoordinates)),
        Flatten(MakeSpan(unitCubeConnectivity)),
        ErrorAssert{});
    _actor = _scene->CreateShellActor(params, ErrorAssert{});
    EXPECT_NE(entt::entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }
};

TEST_F(MochiShellActorUnitCubeScene, GetSetNodeVelocitiesLocal) {
  ColumnVector<real> velocities(_actor->GetNumDofs());
  velocities.SetRandom(123);
  _actor->SetNodeVelocitiesLocal(velocities, ErrorAssert{});
  EXPECT_SPAN_EQ(_actor->GetNodeVelocitiesLocal(ErrorAssert{}), MakeConstSpan(velocities));
}

TEST_F(MochiShellActorUnitCubeScene, RecenteringSkipsRoundingNoiseFarFromOrigin) {
  _actor->SetRootTransform(TransformRT{Real3{1000_r, 0_r, 0_r}}, test::ExpectOK{});
  test::ExpectRecenteringSkipsRoundingNoise(_scene, _actor, kSpaceDim3, {}, [&](real speed) {
    test::SetRigidNodeVelocitiesLocal(_actor, Real3{speed, 0_r, 0_r}, Real3{}, Real3{});
  });
}

TEST_F(MochiShellActorUnitCubeScene, ShellActorFreefall) {
  // Simulate with a gravitational acceleration in all three directions.
  Real3 constexpr kGravity = {1_r, 2_r, 3_r};
  _scene->SetGravity(kGravity);

  // Need implicit midpoint for exact free-falling trajectory.
  auto solverParams = _scene->GetSolverParams();
  solverParams.integrationMethod = IntegrationMethod::SymplecticDIRK12;
  _scene->SetSolverParams(solverParams, ErrorAssert{});

  real constexpr kTimeInterval = 4_r;
  int constexpr kNumSteps = 50;
  real constexpr kTimeStep = kTimeInterval / (real)kNumSteps;
  TransformRT const worldFromLocalInitial = _actor->GetRootTransform();
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kTimeStep);
  }
  Real3 const kExpectedPosition = 0.5_r * kGravity * kTimeInterval * kTimeInterval;
  int const numDofs = _actor->GetNumDofs();
  DynamicArray<real> const dofValues =
      test::GetDofValuesRelativeToInitialFrame(*_actor, worldFromLocalInitial, kSpaceDim3);

  for (int i = 0; i < numDofs; i += 3) {
    // The result should be exact up to algebraic solver tolerances (and floating point rounding
    // errors). The truncation error from time integration should be zero in freefall with implicit
    // midpoint.
    real constexpr kTolerance = 2e-5_r;
    for (int j = 0; j < 3; ++j) {
      EXPECT_NEAR_RTOL(kExpectedPosition[j], dofValues[i + j], kTolerance);
    }
  }
}

class MochiShellActorAxialDeformationScene : public test::MochiSceneTestBase {
 protected:
  Actor* _actor = nullptr;

 public:
  static constexpr real kScale = 2_r;
  static constexpr int kM = 16;
  static constexpr int kN = 16;
  static constexpr real kYoungsModulus3d = 1e5_r;
  static constexpr real kPoissonsRatio3d = 0_r;
  static constexpr real kDensity2d = 1_r;
  static constexpr real kThickness = 1e-1_r;
  static constexpr real kGravityMagnitude = 1_r;
  static constexpr real kBcEps = 1e-3_r;
  static constexpr real kTolerance = 1e-2;

  void PerTestSetUp() {
    auto& reg = GetRegistry();
    auto&& [coordinates, connectivity] =
        UniformSquareTriangularMeshData(Int2{kM, kN}, Real2{kScale, kScale});
    ShellActorParams params;

    params.material = mochi::experimental::ShellMaterialParamsFrom3dIsotropic(
        kYoungsModulus3d, kPoissonsRatio3d, kDensity2d / kThickness, kThickness, ErrorAssert{});

    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    _actor = _scene->CreateShellActor(params, ErrorAssert{});
    EXPECT_NE(entt::entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }
  void PerTestTearDown() {
    _scene->DestroyActor(_actor);
  }

  void RunTest() {
    PerTestSetUp();
    _scene->SetGravity({0_r, -kGravityMagnitude, 0_r});
    experimental::ConstrainNodesByPosition(
        _actor,
        [](int, Real3 const& x) -> bool { return x[1] > 0.5_r * kScale - kBcEps; },
        ErrorAssert{});

    // Take one large backward Euler step to get to static equilibrium quickly.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
    real constexpr kTimeInterval = 1e8_r;
    int constexpr kNumSteps = 1;
    real constexpr kTimeStep = kTimeInterval / (real)kNumSteps;
    TransformRT const worldFromLocalInitial = _actor->GetRootTransform();
    for (int i = 0; i < kNumSteps; ++i) {
      _scene->Step(kTimeStep);
    }

    // Check the maximum displacement at the end of the time stepping, and compare against the
    // expected solution from elementary strength of materials.
    int const numDofs = _actor->GetNumDofs();
    int const numNodes = numDofs / 3;
    DynamicArray<real> const dofValues =
        test::GetDofValuesRelativeToInitialFrame(*_actor, worldFromLocalInitial, kSpaceDim3);
    real const expected =
        0.5_r * kDensity2d * kGravityMagnitude * kScale * kScale / kYoungsModulus3d / kThickness;
    real maxYDisplacement = 0_r;
    for (int nodeIndex = 0; nodeIndex < numNodes; nodeIndex++) {
      maxYDisplacement = Max(Abs(dofValues[3 * nodeIndex + 1]), maxYDisplacement);
    }
    EXPECT_NEAR(expected, maxYDisplacement, kTolerance * Abs(expected));
    PerTestTearDown();
  }
};
TEST_F(MochiShellActorAxialDeformationScene, ShellActorAxialDeformation) {
  RunTest();
}

class MochiShellActorSimplySupportedBeamScene : public test::MochiSceneTestBase {
 protected:
  Actor* _actor = nullptr;

 public:
  static constexpr real kScale = 2_r;
  static constexpr int kM = 1;
  static constexpr int kN = 8;
  static constexpr real kYoungsModulus3d = 1e9_r;
  static constexpr real kPoissonsRatio3d = 0_r;
  static constexpr real kDensity2d = 90_r;
  static constexpr real kThickness = 1e-1_r;
  static constexpr real kGravityMagnitude = 1_r;
  static constexpr real kBcEps = 1e-3_r;
  static constexpr real kTolerance = 5e-2;

  void PerTestSetup() {
    auto& reg = GetRegistry();
    auto&& [coordinates, connectivity] =
        UniformSquareTriangularMeshData(Int2{kM, kN}, Real2{kScale, kScale});
    ShellActorParams params;

    params.material = mochi::experimental::ShellMaterialParamsFrom3dIsotropic(
        kYoungsModulus3d, kPoissonsRatio3d, kDensity2d / kThickness, kThickness, ErrorAssert{});

    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    _actor = _scene->CreateShellActor(params, ErrorAssert{});
    EXPECT_NE(entt::entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }
  void PerTestTearDown() {
    _scene->DestroyActor(_actor);
  }

  void RunTest() {
    PerTestSetup();
    _scene->SetGravity({0_r, 0_r, -kGravityMagnitude});
    experimental::ConstrainNodesByPosition(
        _actor,
        [](int, Real3 const& x) -> bool { return Abs(x[1]) > 0.5_r * kScale - kBcEps; },
        ErrorAssert{});

    // Take one large backward Euler step to get to static equilibrium quickly.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
    real constexpr kTimeInterval = 1e6_r;
    int constexpr kNumSteps = 1;

    real constexpr kTimeStep = kTimeInterval / (real)kNumSteps;
    TransformRT const worldFromLocalInitial = _actor->GetRootTransform();
    for (int i = 0; i < kNumSteps; ++i) {
      _scene->Step(kTimeStep);
    }

    // Check the maximum deflection at the end of the time stepping, and compare against the
    // expected solution from Euler--Bernoulli beam theory.
    int const numDofs = _actor->GetNumDofs();
    int const numNodes = numDofs / 3;
    DynamicArray<real> const dofValues =
        test::GetDofValuesRelativeToInitialFrame(*_actor, worldFromLocalInitial, kSpaceDim3);

    // This is an analytical exact solution to linear beam theory.  We do not expect to match this
    // exactly, and check it with a loose tolerance.
    real const I = Pow(kThickness, 3_r) * kScale / 12_r;
    real const w = kGravityMagnitude * kDensity2d * kScale;
    real const expectedExact = -5_r * w * Pow(kScale, 4_r) / (384_r * kYoungsModulus3d * I);
    real minZDisplacement = 0_r;
    for (int nodeIndex = 0; nodeIndex < numNodes; nodeIndex++) {
      minZDisplacement = Min(dofValues[3 * nodeIndex + 2], minZDisplacement);
    }
    EXPECT_NEAR(expectedExact, minZDisplacement, kTolerance * Abs(expectedExact));
    MOCHI_LOG_VERBOSE("Computed displacement = %.60lf", (double)minZDisplacement);
    PerTestTearDown();
  }
};

TEST_F(MochiShellActorSimplySupportedBeamScene, ShellActorSimplySupportedBeam) {
  RunTest();
}

class MochiShellActorSimplySupportedPlateScene : public test::MochiSceneTestBase {
 protected:
  Actor* _actor = nullptr;

 public:
  static constexpr real kScale = 1_r;
  static constexpr int kM = 32;
  static constexpr int kN = 32;
  static constexpr real kYoungsModulus3d = 4.8e5_r;
  static constexpr real kPoissonsRatio3d = 0.38_r;
  static constexpr real kDensity2d = 90_r;
  static constexpr real kThickness = 1e-1_r;
  static constexpr real kGravityMagnitude = 1_r;
  static constexpr real kBcEps = 1e-3_r;
  static constexpr real kTolerance = 5e-2;

  void PerTestSetUp() {
    auto& reg = GetRegistry();
    auto&& [coordinates, connectivity] =
        UniformSquareTriangularMeshData(Int2{kM, kN}, Real2{kScale, kScale});
    ShellActorParams params;

    params.material = mochi::experimental::ShellMaterialParamsFrom3dIsotropic(
        kYoungsModulus3d, kPoissonsRatio3d, kDensity2d / kThickness, kThickness, ErrorAssert{});
    // The literature reference (and gold value) is for plain StVK, even though the collapse barrier
    // contribution is negligible here for typical choices of the scale value.
    params.material.membraneCollapseBarrierScale = 0_r;

    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    _actor = _scene->CreateShellActor(params, ErrorAssert{});
    EXPECT_NE(entt::entity{}, mochi::GetEntity(reg, _actor->GetHandle(), test::ExpectOK{}));
  }
  void PerTestTearDown() {
    _scene->DestroyActor(_actor);
  }

  void RunTest() {
    PerTestSetUp();
    _scene->SetGravity({0_r, 0_r, -kGravityMagnitude});
    experimental::ConstrainNodesByPosition(
        _actor,
        [](int, Real3 const& x) -> bool {
          return (Abs(x[0]) > 0.5_r * kScale - kBcEps) || (Abs(x[1]) > 0.5_r * kScale - kBcEps);
        },
        ErrorAssert{});

    // Take one large backward Euler steps to get to static equilibrium quickly.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
    real constexpr kTimeInterval = 1e6_r;
    int constexpr kNumSteps = 1;

    real constexpr kTimeStep = kTimeInterval / (real)kNumSteps;
    TransformRT const worldFromLocalInitial = _actor->GetRootTransform();
    for (int i = 0; i < kNumSteps; ++i) {
      _scene->Step(kTimeStep);
    }

    // Check the maximum deflection at the end of the time stepping, and compare against a reference
    // value from the literature.
    int const numDofs = _actor->GetNumDofs();
    int const numNodes = numDofs / 3;
    DynamicArray<real> const dofValues =
        test::GetDofValuesRelativeToInitialFrame(*_actor, worldFromLocalInitial, kSpaceDim3);
    // The "exact" expected value is taken from a high-resolution reference computation in the
    // literature, using a different code.  We only expect to match this up to discretization error,
    // and therefore test the corresponding assert with a loose tolerance.
    real constexpr kExpectedExact = -0.0078_r;
    // Gold values to detect smaller changes, with some potential for false positives.
    real constexpr kExpectedGold = -0.00754_r;
    real constexpr kGoldTol = 2e-5_r;
    real minZDisplacement = 0_r;
    for (int nodeIndex = 0; nodeIndex < numNodes; nodeIndex++) {
      minZDisplacement = Min(dofValues[3 * nodeIndex + 2], minZDisplacement);
    }

    EXPECT_NEAR(kExpectedExact, minZDisplacement, kTolerance * Abs(kExpectedExact));
    EXPECT_NEAR(kExpectedGold, minZDisplacement, kGoldTol);
    MOCHI_LOG_VERBOSE("Computed displacement = %.60lf", (double)minZDisplacement);
    PerTestTearDown();
  }
};

TEST_F(MochiShellActorSimplySupportedPlateScene, ShellActorSimplySupportedPlate) {
  RunTest();
}

namespace {
ShellMaterialParams MakeValidShellMaterialParams() {
  ShellMaterialParams p;
  p.membraneLambda = 30_r;
  p.membraneMu = 40_r;
  p.bendingAlpha = 1e-5_r;
  p.bendingBeta = 5e-5_r;
  p.arealDensity = 1_r;
  return p;
}
} // namespace

TEST(ShellMaterialValidation, ValidateShellMaterialParams) {
  // Valid baseline passes.
  ValidateShellMaterialParams(MakeValidShellMaterialParams(), test::ExpectOK{});

  // Each bound, one violation each.
  auto reject = [](auto mutate) {
    ShellMaterialParams p = MakeValidShellMaterialParams();
    mutate(p);
    ValidateShellMaterialParams(p, test::ExpectNotOK{});
  };
  reject([](ShellMaterialParams& p) { p.membraneMu = 0_r; }); // μ > 0
  reject([](ShellMaterialParams& p) { p.membraneLambda = -p.membraneMu; }); // λ > -μ (strict)
  reject([](ShellMaterialParams& p) { p.bendingBeta = 0_r; }); // β > 0
  reject(
      [](ShellMaterialParams& p) { p.bendingAlpha = -p.bendingBeta / 2_r; }); // α > -β/2 (strict)
  reject([](ShellMaterialParams& p) { p.arealDensity = 0_r; }); // ρ > 0
  reject([](ShellMaterialParams& p) {
    p.membraneMu = std::numeric_limits<real>::quiet_NaN();
  }); // finite
  reject([](ShellMaterialParams& p) { p.membraneCollapseBarrierScale = -1_r; });
  reject([](ShellMaterialParams& p) {
    p.membraneCollapseBarrierScale = std::numeric_limits<real>::infinity();
  });
  reject([](ShellMaterialParams& p) { p.membraneStrainStiffeningScale = -1_r; });
  reject([](ShellMaterialParams& p) {
    p.membraneStrainStiffeningScale = std::numeric_limits<real>::infinity();
  });
}

TEST(ShellMaterialValidation, ShellMaterialParamsFrom3dIsotropic) {
  real constexpr kE = 1e5_r;
  real constexpr kNu = 0.25_r;
  real constexpr kRho = 1e3_r;
  real constexpr kT = 1e-2_r;

  // Round-trip: valid 3D inputs produce valid ShellMaterialParams.
  ShellMaterialParams const params =
      ShellMaterialParamsFrom3dIsotropic(kE, kNu, kRho, kT, test::ExpectOK{});
  ValidateShellMaterialParams(params, test::ExpectOK{});

  // Each input bound, one violation each.
  ShellMaterialParamsFrom3dIsotropic(0_r, kNu, kRho, kT, test::ExpectNotOK{}); // E > 0
  ShellMaterialParamsFrom3dIsotropic(kE, -1_r, kRho, kT, test::ExpectNotOK{}); // ν > -1
  ShellMaterialParamsFrom3dIsotropic(kE, 0.5_r, kRho, kT, test::ExpectNotOK{}); // ν < 0.5
  ShellMaterialParamsFrom3dIsotropic(kE, kNu, 0_r, kT, test::ExpectNotOK{}); // ρ > 0
  ShellMaterialParamsFrom3dIsotropic(kE, kNu, kRho, 0_r, test::ExpectNotOK{}); // t > 0
}

class MochiShellCreateActorValidationScene : public test::MochiSceneTestBase {};

TEST_F(MochiShellCreateActorValidationScene, CreateShellActor_RejectsInvalidParams) {
  auto&& [coords, conn] = test::CreateMinimalTriMeshUnitCube();
  ShellActorParams params;
  params.shape = _scene->GetContext()->CreateTriMeshShape(
      Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), ErrorAssert{});
  EXPECT_NE(nullptr, _scene->CreateShellActor(params, test::ExpectOK{}));

  ShellActorParams invalidMaterial = params;
  invalidMaterial.material.membraneMu = -1_r;
  EXPECT_EQ(nullptr, _scene->CreateShellActor(invalidMaterial, test::ExpectNotOK{}));

  coords.emplace_back(2_r, 2_r, 2_r); // Not referenced by any triangle.
  params.shape = _scene->GetContext()->CreateTriMeshShape(
      Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), ErrorAssert{});
  EXPECT_EQ(nullptr, _scene->CreateShellActor(params, test::ExpectNotOK{}));
}

// Unexpected warnings fail tests, so the non-warning cases are checked implicitly.
TEST_F(MochiShellCreateActorValidationScene, CreateShellActor_WarnsAboveIncompressibleLameRatio) {
  auto&& [coords, conn] = test::CreateMinimalTriMeshUnitCube();
  ShellActorParams params;
  params.shape = _scene->GetContext()->CreateTriMeshShape(
      Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), test::ExpectOK{});
  auto createAndDestroy = [&]() {
    _scene->DestroyActor(_scene->CreateShellActor(params, test::ExpectOK{}));
  };

  // Plane stress of a nearly incompressible 3D material approaches the ratio 2 from below.
  params.material = ShellMaterialParamsFrom3dIsotropic(
      1e5_r, std::nextafter(0.5_r, 0_r), 1e3_r, 1e-2_r, test::ExpectOK{});
  createAndDestroy();

  params.material.membraneLambda = (2_r + 5e-5_r) * params.material.membraneMu;
  createAndDestroy();

  params.material.membraneLambda = 2.5_r * params.material.membraneMu;
  {
    test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);
    createAndDestroy();
  }
}

// ---------------------------------------------------------------------------
// Shell damping validation tests
// ---------------------------------------------------------------------------

TEST(ShellMaterialValidation, ValidateShellDampingCoefficients) {
  {
    ShellMaterialParams p = MakeValidShellMaterialParams();
    p.massDampingCoefficient = 5_r;
    p.stiffnessDampingCoefficient = 0.01_r;
    ValidateShellMaterialParams(p, test::ExpectOK{});
  }
  auto reject = [](auto mutate) {
    ShellMaterialParams p = MakeValidShellMaterialParams();
    mutate(p);
    ValidateShellMaterialParams(p, test::ExpectNotOK{});
  };
  reject([](ShellMaterialParams& p) { p.massDampingCoefficient = -1_r; });
  reject([](ShellMaterialParams& p) { p.stiffnessDampingCoefficient = -1_r; });
  reject([](ShellMaterialParams& p) {
    p.massDampingCoefficient = std::numeric_limits<real>::quiet_NaN();
  });
  reject([](ShellMaterialParams& p) {
    p.stiffnessDampingCoefficient = std::numeric_limits<real>::quiet_NaN();
  });
}

class MochiShellMembraneTermScene : public test::MochiSceneTestBase {
 protected:
  static constexpr double kRefArea = std::numbers::sqrt3 / 4.0;

  // Objective difference between a single-triangle actor (reference area kRefArea, material
  // MakeValidShellMaterialParams()) with the material scale `term` set to `value` and one with it
  // zero, both at the equibiaxial stretch `stretch`.
  double
  EquibiaxialObjectiveDifference(real ShellMaterialParams::* term, real value, real stretch) {
    DynamicArray<Real3> const coords = {
        Real3{0_r, 0_r, 0_r}, Real3{1_r, 0_r, 0_r}, Real3{0.5_r, kSqrt3Over2, 0_r}};
    DynamicArray<Int3> const conn = {Int3{0, 1, 2}};
    ShellActorParams params;
    params.material = MakeValidShellMaterialParams();
    params.hasGravity = false;
    params.colliderType = ColliderType::None;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeConstSpan(coords)), Flatten(MakeConstSpan(conn)), test::ExpectOK{});
    params.material.*term = 0_r;
    Actor* const without = _scene->CreateShellActor(params, test::ExpectOK{});
    params.material.*term = value;
    Actor* const with = _scene->CreateShellActor(params, test::ExpectOK{});
    MOCHI_DEFER({
      _scene->DestroyActor(with);
      _scene->DestroyActor(without);
    });
    if (!without || !with) {
      ADD_FAILURE() << "Shell actor creation failed.";
      return std::numeric_limits<double>::quiet_NaN();
    }

    // A unit step at rest initializes the integrator state without moving either actor.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
    _scene->Step(1_r);

    auto& reg = GetRegistry();
    AssemblyParams const objectiveOnly{.assemObj = true, .assemRes = false, .assemDRes = false};
    auto stretchedObjective = [&](Actor* actor) {
      entt::entity const entity = GetEntity(actor);
      auto& displacement = reg.get<CDisplacementSlice<real, TimeStep::Current>>(entity).value;
      for (int n = 0; n < isize(coords); ++n) {
        for (int d = 0; d < kSpaceDim3; ++d) {
          displacement(kSpaceDim3 * n + d) = (stretch - 1_r) * coords[n][d];
        }
      }
      ecs::InvokeOnEntity(shell::AssembleBody, reg, entity, std::cref(objectiveOnly));
      return reg.get<CActorSnle const>(entity).objective;
    };
    return stretchedObjective(with) - stretchedObjective(without);
  }
};

class MochiShellCollapseBarrierScene : public MochiShellMembraneTermScene {};

// Between otherwise identical actors, the objective differs by the barrier 2ημ·A·⟨tr(C⁻¹) − 2⟩³
// for scale η, membrane μ, and reference area A.
TEST_F(MochiShellCollapseBarrierScene, BarrierEnergyUnderEquibiaxialCompression) {
  real constexpr kBarrierScale = 0.1_r;
  real constexpr kStretch = 0.5_r;
  double constexpr kEnergyRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9 : 1e-4;

  double const g = 2.0 / Sqr(static_cast<double>(kStretch)) - 2.0;
  double const expected = 2.0 *
      static_cast<double>(kBarrierScale * MakeValidShellMaterialParams().membraneMu) * kRefArea *
      g * g * g;
  double const actual = EquibiaxialObjectiveDifference(
      &ShellMaterialParams::membraneCollapseBarrierScale, kBarrierScale, kStretch);
  EXPECT_NEAR(expected, actual, kEnergyRelTol * expected);
}

class MochiShellStrainStiffeningScene : public MochiShellMembraneTermScene {};

// Between otherwise identical actors, the objective differs by γμ·A·Σᵢ⟨εᵢ⟩³ for scale γ, membrane
// μ, reference area A, and principal Green–Lagrange strains εᵢ, which vanishes under compression.
TEST_F(MochiShellStrainStiffeningScene, StiffeningEnergyUnderEquibiaxialStretch) {
  real constexpr kStiffeningScale = 30_r;
  double constexpr kEnergyRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9 : 1e-4;
  for (real const stretch : {1.2_r, 0.8_r}) {
    double const e = Max(0.5 * (Sqr(static_cast<double>(stretch)) - 1.0), 0.0);
    double const expected =
        static_cast<double>(kStiffeningScale * MakeValidShellMaterialParams().membraneMu) *
        kRefArea * 2.0 * e * e * e;
    double const actual = EquibiaxialObjectiveDifference(
        &ShellMaterialParams::membraneStrainStiffeningScale, kStiffeningScale, stretch);
    EXPECT_NEAR(expected, actual, kEnergyRelTol * expected);
  }
}

// ---------------------------------------------------------------------------
// Mass damping: backward Euler velocity decay
// ---------------------------------------------------------------------------

// Creates a flat shell with zero stiffness, no gravity, uniform initial velocity, and backward
// Euler integration. With mass damping α, the velocity should decay as v_n = v_0 / (1 + α·dt)^n,
// whatever the stiffness damping, which a rigid translation doesn't strain.
class MochiShellMassDampingScene : public test::MochiSceneTestBase,
                                   public ::testing::WithParamInterface<std::tuple<real, real>> {
 protected:
  Actor* _actor = nullptr;
  int _numDofs = 0;
  static constexpr int kDofsPerNode = 3;
  static constexpr real kV0 = 1_r;
  static constexpr real kArealDensity = 2_r;

  Actor* CreateDampedShellActor(real massDampingCoefficient, real stiffnessDampingCoefficient) {
    auto&& [coords, conn] = test::CreateMinimalTriMeshUnitCube();
    ShellActorParams params;
    params.material.membraneLambda = 0_r;
    params.material.membraneMu = 1e-10_r; // Near-zero but valid (must be > 0).
    params.material.bendingAlpha = 0_r;
    params.material.bendingBeta = 1e-10_r; // Near-zero but valid (must be > 0).
    params.material.arealDensity = kArealDensity;
    params.material.massDampingCoefficient = massDampingCoefficient;
    params.material.stiffnessDampingCoefficient = stiffnessDampingCoefficient;
    params.hasGravity = false;
    params.colliderType = ColliderType::None;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), ErrorAssert{});
    return _scene->CreateShellActor(params, ErrorAssert{});
  }

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    auto solverParams = _scene->GetSolverParams();
    solverParams.integrationMethod = IntegrationMethod::BackwardEuler;
    _scene->SetSolverParams(solverParams, ErrorAssert{});
  }

  void InitWithDamping(real massDampingCoefficient, real stiffnessDampingCoefficient) {
    _actor = CreateDampedShellActor(massDampingCoefficient, stiffnessDampingCoefficient);
    _numDofs = _actor->GetNumDofs();

    // Uniform initial velocity in x-direction.
    DynamicArray<real> vel(_numDofs, 0_r);
    for (int i = 0; i < _numDofs; i += kDofsPerNode) {
      vel[i] = kV0;
    }
    _actor->SetNodeVelocitiesLocal(MakeSpan(vel), ErrorAssert{});
  }
};

TEST_P(MochiShellMassDampingScene, VelocityDecay) {
  auto const [alpha, stiffnessDampingCoefficient] = GetParam();
  real constexpr kDt = 0.01_r;
  int constexpr kNumSteps = 10;
  real constexpr kVelRtol = 1e-4_r;
  real constexpr kMassRtol = 1e-5_r;
  InitWithDamping(alpha, stiffnessDampingCoefficient);

  // The lumped mass adds up to the areal density times the cube's area (6), per DoF component.
  auto const& lumpedMass = GetRegistry().get<CLumpedMassMatrix const>(GetEntity(_actor)).values;
  EXPECT_NEAR_RTOL(3_r * kArealDensity * 6_r, HSum(MakeConstSpan(lumpedMass)), kMassRtol);
  TransformRT const worldFromLocalInitial = _actor->GetRootTransform();

  // Step and track displacement to compute velocity via finite differences.
  DynamicArray<real> prevDispl(_numDofs, 0_r);
  for (int step = 0; step < kNumSteps; ++step) {
    _scene->Step(kDt);
    DynamicArray<real> const currDispl =
        test::GetDofValuesRelativeToInitialFrame(*_actor, worldFromLocalInitial, kDofsPerNode);

    // Velocity = (d_curr - d_prev) / dt.
    real const expectedVel = kV0 / Pow(1_r + alpha * kDt, step + 1);
    for (int i = 0; i < _numDofs; i += kDofsPerNode) {
      real const vel = (currDispl[i] - prevDispl[i]) / kDt;
      EXPECT_NEAR_RTOL(expectedVel, vel, kVelRtol);
    }
    prevDispl = currDispl;
  }

  // The near-zero stiffness adds nothing measurable.
  test::ExpectUniformTranslationAssembly(_scene, _actor, kMassRtol);
}

INSTANTIATE_TEST_SUITE_P(
    MassDamping,
    MochiShellMassDampingScene,
    ::testing::Combine(::testing::Values(0_r, 3_r), ::testing::Values(0_r, 0.5_r)));

// ---------------------------------------------------------------------------
// Stiffness damping: rigid translation invariance
// ---------------------------------------------------------------------------

class MochiShellStiffnessDampingScene : public test::MochiSceneTestBase {
 protected:
  Actor* _actor = nullptr;
  int _numDofs = 0;
  static constexpr real kV0 = 1_r;

  Actor* CreateStiffnessDampedShellActor(real stiffnessDampingCoefficient) {
    auto&& [coords, conn] = test::CreateMinimalTriMeshUnitCube();
    ShellActorParams params;
    params.material.membraneLambda = 40_r;
    params.material.membraneMu = 40_r;
    params.material.bendingAlpha = 1e-5_r;
    params.material.bendingBeta = 5e-5_r;
    params.material.arealDensity = 1_r;
    params.material.stiffnessDampingCoefficient = stiffnessDampingCoefficient;
    params.hasGravity = false;
    params.colliderType = ColliderType::None;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), ErrorAssert{});
    return _scene->CreateShellActor(params, ErrorAssert{});
  }

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    auto solverParams = _scene->GetSolverParams();
    solverParams.integrationMethod = IntegrationMethod::BackwardEuler;
    _scene->SetSolverParams(solverParams, ErrorAssert{});
  }

  void InitWithDamping(real stiffnessDampingCoefficient) {
    _actor = CreateStiffnessDampedShellActor(stiffnessDampingCoefficient);
    _numDofs = _actor->GetNumDofs();
  }
};

TEST_F(MochiShellStiffnessDampingScene, StiffnessProportionalDecayRatio) {
  // Verify the *magnitude* of stiffness-proportional damping via a single backward Euler step on
  // a 1-element equilateral triangle in the stiff limit. In that limit, the ratio of damped to
  // undamped displacement of a single free node is dt/(dt+β), independent of stiffness and mass.
  static constexpr int kDofsPerNode = 3;
  static constexpr real kBeta = 1_r;
  static constexpr real kDt = 1_r;
  static constexpr int kFreeNode = 2;
  static constexpr int kFreeNodeYDof = kFreeNode * kDofsPerNode + 1;
  static constexpr real kRatioRtol = 1e-2_r;
  static constexpr real kSymmetryRtol = 1e-4_r;
  static constexpr real kStiffLimitBound = 1e-2_r;

  DynamicArray<Real3> coords = {
      Real3{0_r, 0_r, 0_r}, Real3{1_r, 0_r, 0_r}, Real3{0.5_r, kSqrt3Over2, 0_r}};
  DynamicArray<Int3> conn = {Int3{0, 1, 2}};
  auto shape = _scene->GetContext()->CreateTriMeshShape(
      Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), ErrorAssert{});

  auto createActor = [&](real stiffnessDampingCoeff) -> Actor* {
    ShellActorParams params;
    params.material.membraneLambda = 1e4_r;
    params.material.membraneMu = 1e4_r;
    params.material.arealDensity = 1_r;
    params.material.stiffnessDampingCoefficient = stiffnessDampingCoeff;
    params.hasGravity = false;
    params.colliderType = ColliderType::None;
    params.shape = shape;
    Actor* actor = _scene->CreateShellActor(params, ErrorAssert{});

    ConstrainNodesByPosition(actor, [](int i, Real3 const&) { return i <= 1; }, ErrorAssert{});

    int const numDofs = actor->GetNumDofs();
    DynamicArray<real> vel(numDofs, 0_r);
    vel[kFreeNodeYDof] = kV0;
    actor->SetNodeVelocitiesLocal(MakeSpan(vel), ErrorAssert{});

    return actor;
  };

  Actor* undampedActor = createActor(0_r);
  Actor* dampedActor = createActor(kBeta);
  TransformRT const undampedWorldFromLocalInitial = undampedActor->GetRootTransform();
  TransformRT const dampedWorldFromLocalInitial = dampedActor->GetRootTransform();

  _scene->Step(kDt);

  DynamicArray<real> const undampedDispl = test::GetDofValuesRelativeToInitialFrame(
      *undampedActor, undampedWorldFromLocalInitial, kDofsPerNode);
  DynamicArray<real> const dampedDispl = test::GetDofValuesRelativeToInitialFrame(
      *dampedActor, dampedWorldFromLocalInitial, kDofsPerNode);

  real const dUndamped = undampedDispl[kFreeNodeYDof];
  real const dDamped = dampedDispl[kFreeNodeYDof];

  // Guard: both displacements must be positive and non-trivial, ruling out unconverged solves.
  EXPECT_GT(dUndamped, 0_r);
  EXPECT_GT(dDamped, 0_r);

  // Stiff-limit check: displacement << v0 * dt confirms ω²dt² >> 1.
  EXPECT_LT(dUndamped, kStiffLimitBound * kV0 * kDt);

  // 1D symmetry: x and z displacements of node 2 should be negligible vs. y.
  real const symmetryTol = kSymmetryRtol * dUndamped;
  EXPECT_NEAR_TOL(0_r, undampedDispl[kFreeNode * kDofsPerNode + 0], symmetryTol);
  EXPECT_NEAR_TOL(0_r, undampedDispl[kFreeNode * kDofsPerNode + 2], symmetryTol);
  EXPECT_NEAR_TOL(0_r, dampedDispl[kFreeNode * kDofsPerNode + 0], symmetryTol);
  EXPECT_NEAR_TOL(0_r, dampedDispl[kFreeNode * kDofsPerNode + 2], symmetryTol);

  // Ratio check: d_damped / d_undamped ≈ dt / (dt + β).
  real const expectedRatio = kDt / (kDt + kBeta);
  EXPECT_NEAR_RTOL(expectedRatio, dDamped / dUndamped, kRatioRtol);
}

TEST_F(MochiShellStiffnessDampingScene, BendingStiffnessProportionalDecayRatio) {
  // Same stiff-limit ratio technique as StiffnessProportionalDecayRatio, but exercising bending
  // rather than membrane stiffness. A 4-triangle equilateral patch with the central triangle fixed
  // and the three outer nodes given out-of-plane velocity. The 3-fold rotational symmetry reduces
  // the system to a single effective DOF.
  static constexpr int kDofsPerNode = 3;
  static constexpr real kBeta = 1_r;
  static constexpr real kDt = 1_r;
  static constexpr int kFirstOuterNode = 3;
  static constexpr int kNumOuterNodes = 3;
  static constexpr int kZComponent = 2;
  static constexpr real kRatioRtol = 1e-2_r;
  static constexpr real kSymmetryRtol = 1e-4_r;
  static constexpr real kStiffLimitBound = 1e-2_r;

  DynamicArray<Real3> coords = {
      Real3{0_r, 0_r, 0_r},
      Real3{1_r, 0_r, 0_r},
      Real3{0.5_r, kSqrt3Over2, 0_r},
      Real3{1.5_r, kSqrt3Over2, 0_r},
      Real3{-0.5_r, kSqrt3Over2, 0_r},
      Real3{0.5_r, -kSqrt3Over2, 0_r}};
  DynamicArray<Int3> conn = {Int3{0, 1, 2}, Int3{1, 3, 2}, Int3{2, 4, 0}, Int3{1, 0, 5}};
  auto shape = _scene->GetContext()->CreateTriMeshShape(
      Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), ErrorAssert{});

  auto createActor = [&](real stiffnessDampingCoeff) -> Actor* {
    ShellActorParams params;
    params.material.membraneLambda = 40_r;
    params.material.membraneMu = 40_r;
    params.material.bendingAlpha = 1e4_r;
    params.material.bendingBeta = 1e4_r;
    params.material.arealDensity = 1_r;
    params.material.stiffnessDampingCoefficient = stiffnessDampingCoeff;
    params.hasGravity = false;
    params.colliderType = ColliderType::None;
    params.shape = shape;
    Actor* actor = _scene->CreateShellActor(params, ErrorAssert{});

    ConstrainNodesByPosition(actor, [](int i, Real3 const&) { return i <= 2; }, ErrorAssert{});

    int const numDofs = actor->GetNumDofs();
    DynamicArray<real> vel(numDofs, 0_r);
    for (int n = 0; n < kNumOuterNodes; ++n) {
      vel[(kFirstOuterNode + n) * kDofsPerNode + kZComponent] = kV0;
    }
    actor->SetNodeVelocitiesLocal(MakeSpan(vel), ErrorAssert{});

    return actor;
  };

  Actor* undampedActor = createActor(0_r);
  Actor* dampedActor = createActor(kBeta);
  TransformRT const undampedWorldFromLocalInitial = undampedActor->GetRootTransform();
  TransformRT const dampedWorldFromLocalInitial = dampedActor->GetRootTransform();

  _scene->Step(kDt);

  DynamicArray<real> const undampedDispl = test::GetDofValuesRelativeToInitialFrame(
      *undampedActor, undampedWorldFromLocalInitial, kDofsPerNode);
  DynamicArray<real> const dampedDispl = test::GetDofValuesRelativeToInitialFrame(
      *dampedActor, dampedWorldFromLocalInitial, kDofsPerNode);

  // Guard: all z-displacements of outer nodes must be positive.
  for (int n = 0; n < kNumOuterNodes; ++n) {
    int const zDof = (kFirstOuterNode + n) * kDofsPerNode + kZComponent;
    EXPECT_GT(undampedDispl[zDof], 0_r);
    EXPECT_GT(dampedDispl[zDof], 0_r);
  }

  // 3-fold symmetry: all three outer nodes should have the same z-displacement.
  real dUndampedSum = 0_r;
  real dDampedSum = 0_r;
  for (int n = 0; n < kNumOuterNodes; ++n) {
    int const zDof = (kFirstOuterNode + n) * kDofsPerNode + kZComponent;
    dUndampedSum += undampedDispl[zDof];
    dDampedSum += dampedDispl[zDof];
  }
  real const dUndamped = dUndampedSum / kNumOuterNodes;
  real const dDamped = dDampedSum / kNumOuterNodes;
  for (int n = 0; n < kNumOuterNodes; ++n) {
    int const zDof = (kFirstOuterNode + n) * kDofsPerNode + kZComponent;
    EXPECT_NEAR_RTOL(dUndamped, undampedDispl[zDof], kSymmetryRtol);
    EXPECT_NEAR_RTOL(dDamped, dampedDispl[zDof], kSymmetryRtol);
  }

  // In-plane displacements should be negligible relative to z.
  real const symmetryTol = kSymmetryRtol * dUndamped;
  for (int n = 0; n < kNumOuterNodes; ++n) {
    int const baseDof = (kFirstOuterNode + n) * kDofsPerNode;
    EXPECT_NEAR_TOL(0_r, undampedDispl[baseDof + 0], symmetryTol);
    EXPECT_NEAR_TOL(0_r, undampedDispl[baseDof + 1], symmetryTol);
    EXPECT_NEAR_TOL(0_r, dampedDispl[baseDof + 0], symmetryTol);
    EXPECT_NEAR_TOL(0_r, dampedDispl[baseDof + 1], symmetryTol);
  }

  // Stiff-limit check: displacement << v0 * dt confirms ω²dt² >> 1.
  EXPECT_LT(dUndamped, kStiffLimitBound * kV0 * kDt);

  // Ratio check: d_damped / d_undamped ≈ dt / (dt + β).
  real const expectedRatio = kDt / (kDt + kBeta);
  EXPECT_NEAR_RTOL(expectedRatio, dDamped / dUndamped, kRatioRtol);
}

TEST_F(MochiShellStiffnessDampingScene, RigidTranslationUndamped) {
  // Uniform velocity → zero strain rate → stiffness damping should have no effect.
  // Velocity should be conserved (same as undamped).
  static constexpr int kDofsPerNode = 3;
  real constexpr kBeta = 0.1_r;
  real constexpr kDt = 0.01_r;
  int constexpr kNumSteps = 5;
  real constexpr kVelRtol = 1e-3_r;
  InitWithDamping(kBeta);

  // Set uniform initial velocity.
  DynamicArray<real> vel(_numDofs, 0_r);
  for (int i = 0; i < _numDofs; i += kDofsPerNode) {
    vel[i] = kV0;
  }
  _actor->SetNodeVelocitiesLocal(MakeSpan(vel), ErrorAssert{});
  TransformRT const worldFromLocalInitial = _actor->GetRootTransform();

  DynamicArray<real> prevDispl(_numDofs, 0_r);
  for (int step = 0; step < kNumSteps; ++step) {
    _scene->Step(kDt);
    DynamicArray<real> const currDispl =
        test::GetDofValuesRelativeToInitialFrame(*_actor, worldFromLocalInitial, kDofsPerNode);
    for (int i = 0; i < _numDofs; i += kDofsPerNode) {
      real const velX = (currDispl[i] - prevDispl[i]) / kDt;
      EXPECT_NEAR_RTOL(kV0, velX, kVelRtol);
    }
    prevDispl = currDispl;
  }
}

// Cantilever shell strip in uniaxial tension under a tip end-load applied via
// SetExternalForcesOnDofs. Verifies (a) the API accepts shell actors, and (b) world-frame nodal
// forces are correctly rotated into the local frame at assembly time and produce the equilibrium
// stretch predicted by the exact St. Venant--Kirchhoff stretch-from-load relation, optionally with
// membrane strain stiffening.
//
// Parameterized on whether external forces are supplied as full per-node vectors (three
// consecutive in-order DoFs per node, exercising the fast path in
// `deformable::details::AddTranslationalExternalForceEntry`) or as scalar y-components only
// (one DoF per node with `component == 1`, exercising the slow / sparse path), and on the strain
// stiffening scale. The fixture's `worldFromLocal` rotation is about the Y axis so that local-y
// aligns with world-Y, making the two force parameterizations physically equivalent.
class MochiShellActorExternalForcesScene
    : public test::MochiSceneTestBase,
      public ::testing::WithParamInterface<std::tuple<bool, real>> {
 protected:
  Actor* _actor = nullptr;
  TransformRT _worldFromLocal;
  DynamicArray<Real3> _nodeCoordsLocal;

 public:
  static constexpr real kScale = 2_r;
  static constexpr int kM = 3;
  static constexpr int kN = 7;
  static constexpr real kYoungsModulus3d = 1e6_r;
  static constexpr real kPoissonsRatio3d = 0_r;
  static constexpr real kDensity3d = 1e3_r;
  static constexpr real kThickness = 1e-2_r;
  static constexpr real kBcEps = 1e-3_r;
  // Total end-load applied at the tip along the local strip axis (-y) to pull the free tip
  // away from the fixed top edge in tension.
  static constexpr real kTipForce = 1e1_r;
  // Loose tolerance: linear-elastic prediction is exact only in the small-strain limit.
  static constexpr real kLooseTolerance = 5e-2_r;
  // Tight tolerance: the St. Venant--Kirchhoff stretch-from-load relation is exact (and the
  // uniform-strain solution is exactly representable on this linear-FE mesh).
  static constexpr real kTightTolerance = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-3_r;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    // Rotation about Y only, so that the local y-axis (the strip's axial direction) maps to
    // world Y. This keeps both parameterizations of the end-load test physically equivalent
    // while still exercising the X-Z rotation entries of `worldFromLocalR` on node positions.
    _worldFromLocal = TransformRT{
        Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, kPI / 5_r), Real3{-0.5_r, 1.2_r, 2.1_r}};

    auto&& [coordinates, connectivity] =
        UniformSquareTriangularMeshData(Int2{kM, kN}, Real2{kScale, kScale});
    _nodeCoordsLocal = coordinates;
    ShellActorParams params;
    params.worldFromLocal = _worldFromLocal;
    params.material = mochi::experimental::ShellMaterialParamsFrom3dIsotropic(
        kYoungsModulus3d, kPoissonsRatio3d, kDensity3d, kThickness, ErrorAssert{});
    // The exact stretch-from-load check below omits the collapse barrier, even though it is
    // inactive in this tension-only deformation.
    params.material.membraneCollapseBarrierScale = 0_r;
    params.material.membraneStrainStiffeningScale = std::get<1>(GetParam());
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    _actor = _scene->CreateShellActor(params, ErrorAssert{});
  }

  void TearDown() override {
    _scene->DestroyActor(_actor);
    test::MochiSceneTestBase::TearDown();
  }
};

TEST_P(MochiShellActorExternalForcesScene, ShellActorUniaxialEndLoad) {
  auto const [useScalarYOnly, stiffeningScale] = GetParam();

  _scene->SetGravity({0_r, 0_r, 0_r});

  // Identify the top-edge (fixed) and bottom-edge (free) nodes from the source mesh in local
  // coordinates, since classifying nodes in world space would be brittle under non-identity
  // `worldFromLocal`.
  int const numNodes = isize(_nodeCoordsLocal);
  DynamicArray<int> topNodes;
  DynamicArray<int> tipNodes;
  for (int n = 0; n < numNodes; ++n) {
    real const y = _nodeCoordsLocal[n][1];
    if (y > 0.5_r * kScale - kBcEps) {
      topNodes.push_back(n);
    }
    if (y < -0.5_r * kScale + kBcEps) {
      tipNodes.push_back(n);
    }
  }
  ASSERT_FALSE(topNodes.empty());
  ASSERT_FALSE(tipNodes.empty());

  // Fix the top edge: BCs are specified as world positions.
  DynamicArray<real> bcNodePositionsWorld;
  for (int const n : topNodes) {
    Real3 const worldPos = _worldFromLocal.TransformPoint(_nodeCoordsLocal[n]);
    for (int d = 0; d < 3; ++d) {
      bcNodePositionsWorld.push_back(worldPos[d]);
    }
  }
  _actor->AddBoundaryConditionNodesWorld(
      MakeConstSpan(topNodes), MakeConstSpan(bcNodePositionsWorld), ErrorAssert{});

  // Apply a uniformly distributed pull along the local -y axis at the bottom edge, expressed in
  // world coordinates. This stretches the strip in tension (pulling the free tip away from the
  // fixed top edge). Compute consistent nodal forces by splitting the total tip load evenly
  // between the edges along the tip, then giving each node half the load of each of its
  // incident edges, so that corner nodes receive half the load of interior nodes.
  Real3 const forceLocalDir{0_r, -1_r, 0_r};
  Real3 const forceWorldDir = _worldFromLocal.TransformDirection(forceLocalDir);
  std::ranges::sort(
      tipNodes, [this](int a, int b) { return _nodeCoordsLocal[a][0] < _nodeCoordsLocal[b][0]; });
  int const numTipEdges = isize(tipNodes) - 1;
  ASSERT_GT(numTipEdges, 0);
  real const halfForcePerEdge = 0.5_r * kTipForce / static_cast<real>(numTipEdges);
  DynamicArray<real> forceMagPerNode(tipNodes.size(), 0_r);
  for (int e = 0; e < numTipEdges; ++e) {
    forceMagPerNode[e] += halfForcePerEdge;
    forceMagPerNode[e + 1] += halfForcePerEdge;
  }
  DynamicArray<int> forceDofs;
  DynamicArray<real> forceValues;
  for (int i = 0; i < isize(tipNodes); ++i) {
    int const n = tipNodes[i];
    if (useScalarYOnly) {
      // Slow path: a single DoF per node with `component == 1`. Equivalent to the full-vector
      // case because the fixture's Y-axis rotation makes `forceWorldDir[0] == forceWorldDir[2]
      // == 0`.
      forceDofs.push_back(3 * n + 1);
      forceValues.push_back(forceMagPerNode[i] * forceWorldDir[1]);
    } else {
      // Fast path: three consecutive in-order DoFs per node.
      for (int d = 0; d < 3; ++d) {
        forceDofs.push_back(3 * n + d);
        forceValues.push_back(forceMagPerNode[i] * forceWorldDir[d]);
      }
    }
  }
  _actor->SetExternalForcesOnDofs(
      MakeConstSpan(forceDofs), MakeConstSpan(forceValues), ErrorAssert{});

  // Single large backward-Euler step to reach static equilibrium, to within the algebraic solver
  // tolerances. The default absolute residual tolerance is too loose for the exact
  // stretch-from-load check below with strain stiffening, so only the relative one is used.
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  auto solverParams = _scene->GetSolverParams();
  solverParams.nonLinearSolver.absTol = 0_r;
  _scene->SetSolverParams(solverParams, test::ExpectOK{});
  _scene->Step(1e2_r);

  DynamicArray<real> const dofValues =
      test::GetDofValuesRelativeToInitialFrame(*_actor, _worldFromLocal, kSpaceDim3);

  // Average the tip's local-y displacement and track the maximum off-axis (local x, z)
  // displacement at the tip.
  real avgTipDisplY = 0_r;
  real maxTipDisplOffAxis = 0_r;
  for (int const n : tipNodes) {
    avgTipDisplY += dofValues[3 * n + 1];
    maxTipDisplOffAxis =
        Max(maxTipDisplOffAxis, Sqrt(Sqr(dofValues[3 * n + 0]) + Sqr(dofValues[3 * n + 2])));
  }
  avgTipDisplY /= static_cast<real>(tipNodes.size());
  // The applied force is in local -y, so the tip moves in local -y and the strip's elongation
  // is the negative of the tip's local-y displacement.
  real const tipElongation = -avgTipDisplY;

  // Expected uniaxial-tension elongation: Δ = F · L / (E · A), with A = width × thickness. The
  // shell strip has length L = kScale (between the top BC and the free tip) and width kScale.
  // This linear formula is only exact in the small-strain limit, so it uses the loose tolerance,
  // and strain stiffening invalidates it.
  real constexpr kExpected = kTipForce * kScale / (kYoungsModulus3d * kScale * kThickness);
  if (stiffeningScale == 0_r) {
    EXPECT_NEAR(kExpected, tipElongation, kLooseTolerance * Abs(kExpected));
  }
  EXPECT_NEAR(0_r, maxTipDisplOffAxis, kLooseTolerance * Abs(kExpected));

  // Stretch should satisfy this exactly for the Green--Lagrange-strain-based St. Venant--Kirchhoff
  // constitutive model with zero Poisson's ratio, so it uses the tight tolerance. The 2D
  // membrane analogue of the rod's E·A is E · width · thickness. With zero Poisson's ratio, the
  // lateral strain vanishes, so strain stiffening with scale γ adds 3γμ·ε² = 1.5γ·E·thickness·ε² to
  // the axial second Piola–Kirchhoff stress. The Green–Lagrange strain ½(λ² − 1) is expanded in
  // the engineering strain λ − 1 so that no term cancels, even where fast floating-point math (e.g.
  // MSVC /fp:fast) distributes the products below.
  real const engineeringStrain = tipElongation / kScale;
  real const stretchRatio = 1_r + engineeringStrain;
  real const glStrain = engineeringStrain * (1_r + 0.5_r * engineeringStrain);
  real constexpr kAxialStiffness = kYoungsModulus3d * kScale * kThickness;
  EXPECT_NEAR(
      kTipForce,
      kAxialStiffness * glStrain * (1_r + 1.5_r * stiffeningScale * glStrain) * stretchRatio,
      kTightTolerance * Abs(kTipForce));
}

static std::string UniaxialEndLoadParamName(
    ::testing::TestParamInfo<MochiShellActorExternalForcesScene::ParamType> const& info) {
  auto const [useScalarYOnly, stiffeningScale] = info.param;
  return std::string(useScalarYOnly ? "ScalarYOnly" : "FullVector") +
      (stiffeningScale > 0_r ? "StrainStiffening" : "");
}

INSTANTIATE_TEST_SUITE_P(
    DofLayout,
    MochiShellActorExternalForcesScene,
    ::testing::Values(
        std::tuple{false, 0_r},
        std::tuple{true, 0_r},
        std::tuple{false, 1000_r},
        std::tuple{true, 1000_r}),
    UniaxialEndLoadParamName);
class MochiShellContactSkinTest : public test::MochiSceneTestBase {
 protected:
  static constexpr std::array<Real3, 5> kPhysicsNodes = {
      Real3{0_r, 0_r, 0_r},
      Real3{1_r, 0_r, 0_r},
      Real3{1_r, 1_r, 0_r},
      Real3{0_r, 1_r, 0_r},
      Real3{0.5_r, 0.5_r, 0_r},
  };
  static constexpr std::array<Int3, 4> kPhysicsTriangles = {
      Int3{0, 1, 4},
      Int3{1, 2, 4},
      Int3{2, 3, 4},
      Int3{3, 0, 4}};
  static constexpr std::array<Real3, 3> kSkinNodes = {
      Real3{0.5_r, 0_r, 0_r},
      Real3{1_r, 0.25_r, 0_r},
      Real3{0.5_r, 1_r, 0_r},
  };
  static constexpr std::array<Int3, 1> kSkinTriangles = {Int3{0, 1, 2}};

  ShapeHandle CreateShape(bool includeContactSkin = true, bool extrapolateContactSkin = false) {
    ModelData model;
    model.mesh.emplace();
    model.mesh->nodesPerElement = 3;
    model.mesh->coordinates = DynamicArray<real>{Flatten(MakeConstSpan(kPhysicsNodes))};
    model.mesh->connectivity = DynamicArray<int>{Flatten(MakeConstSpan(kPhysicsTriangles))};

    if (includeContactSkin) {
      model.contactSkinMesh.emplace();
      model.contactSkinMesh->nodesPerElement = 3;
      auto skinNodes = kSkinNodes;
      if (extrapolateContactSkin) {
        skinNodes[0][0] = 2_r;
      }
      model.contactSkinMesh->coordinates = DynamicArray<real>{Flatten(MakeConstSpan(skinNodes))};
      model.contactSkinMesh->connectivity =
          DynamicArray<int>{Flatten(MakeConstSpan(kSkinTriangles))};
      model.contactSkinMesh->skinning.emplace();
      model.contactSkinMesh->skinning->weightsPerNode = 3;
      model.contactSkinMesh->skinning->indices = DynamicArray<int>{0, 0, 1, 1, 1, 2, 2, 3, 3};
      model.contactSkinMesh->skinning->weights = DynamicArray<real>{
          extrapolateContactSkin ? -0.5_r : 0.25_r,
          extrapolateContactSkin ? -0.5_r : 0.25_r,
          extrapolateContactSkin ? 2_r : 0.5_r,
          0.25_r,
          0.5_r,
          0.25_r,
          0.5_r,
          0.25_r,
          0.25_r};
    }
    return _mochiContext->CreateModelShape(model, test::ExpectOK{});
  }

  Actor* CreateActor(
      ShapeHandle shape,
      bool useContactSkin = false,
      ActorBoundaryElementType contactElementType = ActorBoundaryElementType::Default,
      ColliderType colliderType = ColliderType::None) {
    ShellActorParams params;
    params.shape = shape;
    params.material.arealDensity = 1_r;
    params.colliderType = colliderType;
    params.useContactSkin = useContactSkin;
    params.contactElementType = contactElementType;
    return _scene->CreateShellActor(params, test::ExpectOK{});
  }
};

TEST_F(MochiShellContactSkinTest, ContactSkinSelectionRequiresContactSkin) {
  ShellActorParams params;
  params.shape = CreateShape(/*includeContactSkin=*/false);
  params.useContactSkin = true;
  EXPECT_EQ(nullptr, _scene->CreateShellActor(params, test::ExpectNotOK{}));
}

TEST_F(MochiShellContactSkinTest, AuthoredSkinIsExposedIndependentlyOfContactSelection) {
  constexpr std::array kExpectedSkinningIndices = {0, 0, 1, 1, 1, 2, 2, 3, 3};
  for (bool const useContactSkin : {false, true}) {
    Actor* const actor = CreateActor(CreateShape(), useContactSkin);
    auto& reg = GetRegistry();
    entt::entity const entity = GetEntity(actor);

    EXPECT_EQ(isize(kPhysicsNodes), actor->GetMesh().GetNumNodes());
    EXPECT_EQ(isize(kPhysicsNodes), actor->GetSurfaceMesh().GetNumNodes());
    EXPECT_EQ(
        reg.get<CTriangularMesh const>(entity).mesh, reg.get<CSurfaceMesh const>(entity).mesh);
    EXPECT_EQ(useContactSkin, reg.all_of<TagUseDeformableContactSkin>(entity));
    EXPECT_EQ(useContactSkin, reg.all_of<CLinearContactSkinElementMap>(entity));
    EXPECT_NE(
        useContactSkin, (reg.all_of<CContactLocal2GlobalMap, CContactNodalBasedStructure>(entity)));

    MeshDataView const contactSkin = actor->GetContactSkinMesh();
    EXPECT_SPAN_EQ(Flatten(MakeConstSpan(kSkinNodes)), contactSkin.coordinates);
    EXPECT_SPAN_EQ(Flatten(MakeConstSpan(kSkinTriangles)), contactSkin.connectivity);
    ASSERT_TRUE(contactSkin.skinning.has_value());
    EXPECT_EQ(3, contactSkin.skinning->weightsPerNode);
    EXPECT_SPAN_EQ(MakeConstSpan(kExpectedSkinningIndices), contactSkin.skinning->indices);
  }
}

TEST_F(MochiShellContactSkinTest, SurfaceQueriesFollowPhysicsMeshAndSkinQueriesFollowEmbedding) {
  std::array<Real3, 5> const displacements = {
      Real3{1_r, 0_r, 0_r},
      Real3{0_r, 2_r, 0_r},
      Real3{0_r, 0_r, 3_r},
      Real3{1_r, 1_r, 1_r},
      Real3{2_r, 0_r, 0_r},
  };
  std::array<Real3, 5> const expectedSurfacePositions = {
      Real3{1_r, 0_r, 0_r},
      Real3{1_r, 2_r, 0_r},
      Real3{1_r, 1_r, 3_r},
      Real3{1_r, 2_r, 1_r},
      Real3{2.5_r, 0.5_r, 0_r},
  };
  std::array<Real3, 3> const expectedSkinPositions = {
      Real3{1_r, 1_r, 0_r},
      Real3{1_r, 1.75_r, 0.75_r},
      Real3{1_r, 1.5_r, 2_r},
  };
  Real3 const expectedSkinNormal = Normalize(Cross(
      expectedSkinPositions[1] - expectedSkinPositions[0],
      expectedSkinPositions[2] - expectedSkinPositions[0]));

  for (bool const useContactSkin : {false, true}) {
    Actor* const actor = CreateActor(CreateShape(), useContactSkin);
    auto& reg = GetRegistry();
    entt::entity const entity = GetEntity(actor);
    actor->RegisterQueryAndCompute(QueryType::SurfaceNodePositions, test::ExpectOK{});
    actor->RegisterQueryAndCompute(QueryType::SurfaceNodeNormals, test::ExpectOK{});
    actor->RegisterQueryAndCompute(QueryType::ContactSkinNodePositions, test::ExpectOK{});
    actor->RegisterQueryAndCompute(QueryType::ContactSkinNodeNormals, test::ExpectOK{});

    auto& displacement = reg.get<CDisplacementSlice<real, TimeStep::Current>>(entity).value;
    auto const flatDisplacements = Flatten(MakeConstSpan(displacements));
    for (int i = 0; i < isize(flatDisplacements); ++i) {
      displacement(i) = flatDisplacements[i];
    }
    ecs::InvokeOnEntity(&UpdateQueryNodePositions, reg, entity);
    ecs::InvokeOnEntity(&UpdateQuerySurfaceNodePositions, reg, entity);
    ecs::InvokeOnEntity(&UpdateQuerySurfaceNodeNormals, reg, entity);
    ecs::InvokeOnEntity(&UpdateQueryContactSkinNodePositionsAndNormals, reg, entity);

    EXPECT_SPAN_EQ(
        MakeConstSpan(expectedSurfacePositions),
        Unflatten<Real3 const>(actor->GetSurfaceMeshNodePositionsLocal(test::ExpectOK{})));
    EXPECT_EQ(
        isize(Flatten(MakeConstSpan(expectedSurfacePositions))),
        isize(actor->GetSurfaceMeshNodeNormalsLocal(test::ExpectOK{})));
    EXPECT_SPAN_EQ(
        MakeConstSpan(expectedSkinPositions),
        Unflatten<Real3 const>(actor->GetContactSkinMeshNodePositionsLocal(test::ExpectOK{})));
    auto const skinNormals =
        Unflatten<Real3 const>(actor->GetContactSkinMeshNodeNormalsLocal(test::ExpectOK{}));
    ASSERT_EQ(expectedSkinPositions.size(), skinNormals.size());
    for (Real3 const& normal : skinNormals) {
      EXPECT_NEAR_EQ(expectedSkinNormal, normal);
    }
  }
}

TEST_F(MochiShellContactSkinTest, ContactJacobianMatchesFiniteDifferences) {
  Actor* const actor = CreateActor(
      CreateShape(),
      /*useContactSkin=*/true,
      ActorBoundaryElementType::P1Q3);
  auto& reg = GetRegistry();
  entt::entity const entity = GetEntity(actor);
  auto const& elementMap = reg.get<CLinearContactSkinElementMap const>(entity);
  ASSERT_EQ(isize(kSkinTriangles), elementMap.NumElements());

  // The map implies d(sample q)/d(physics node p) = sum_k W(p)[k] N_k(q) I_3 for the only skin
  // element.
  int const numPhysicsNodes = isize(kPhysicsNodes);
  int const numSamples = elementMap.samplesPerElement;
  DynamicArray<real> mappedBasis(numSamples * numPhysicsNodes, 0_r);
  auto const physicsNodes = elementMap.PhysicsNodeIndices(0);
  auto const skinWeights = elementMap.SkinNodeWeights(0);
  reg.get<CFemSurfaceDiscretization const>(entity).Visit([&](auto const& disc) {
    using ElementT = typename std::decay_t<decltype(disc)>::ElementT;
    for (int sample = 0; sample < numSamples; ++sample) {
      for (int i = 0; i < isize(physicsNodes); ++i) {
        for (int skinNode = 0; skinNode < ElementT::kNumNodes; ++skinNode) {
          mappedBasis[sample * numPhysicsNodes + physicsNodes[i]] +=
              skinWeights[i][skinNode] * ElementT::kBasisEvaluated[sample][skinNode];
        }
      }
    }
  });

  auto& displacement = reg.get<CDisplacementSlice<real, TimeStep::Current>>(entity).value;
  ColumnVector<real> const baseDisplacement = displacement;
  auto& samples = reg.get<CContactSamples<TimeStep::Current>>(entity);
  ASSERT_EQ(numSamples, isize(samples.positions));
  real constexpr kEpsilon = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-4_r;
  real constexpr kTolerance = MOCHI_USE_DOUBLE_PRECISION ? 1e-8_r : 5e-4_r;

  for (int dof = 0; dof < displacement.Rows(); ++dof) {
    displacement = baseDisplacement;
    displacement(dof) += kEpsilon;
    ecs::InvokeOnEntity(
        linear_contact_skin::UpdatePositionsAndSamples<TimeStep::Current>, reg, entity);
    DynamicArray<Real3> const positionsPlus(samples.positions);

    displacement = baseDisplacement;
    displacement(dof) -= kEpsilon;
    ecs::InvokeOnEntity(
        linear_contact_skin::UpdatePositionsAndSamples<TimeStep::Current>, reg, entity);
    auto const& positionsMinus = samples.positions;

    for (int sample = 0; sample < numSamples; ++sample) {
      Real3 const finiteDifference =
          (positionsPlus[sample] - positionsMinus[sample]) / (2_r * kEpsilon);
      Real3 analytic{};
      analytic[dof % kSpaceDim3] = mappedBasis[sample * numPhysicsNodes + dof / kSpaceDim3];
      EXPECT_NEAR_TOL(analytic, finiteDifference, kTolerance)
          << "Sample " << sample << ", DoF " << dof;
    }
  }
  displacement = baseDisplacement;
}

TEST_F(MochiShellContactSkinTest, ContactForceIsDistributedThroughSkinWeights) {
  // A half turn about x keeps the shell in the z = 0 plane but flips its local frame relative to
  // the collider, so query forces transformed with the wrong frame point into the plane.
  std::array<Quaternion, 2> const rotations = {
      Quaternion::Identity(), Quaternion(1_r, 0_r, 0_r, 0_r)};
  for (Quaternion const& rotation : rotations) {
    ShellActorParams shellParams;
    shellParams.shape = CreateShape();
    shellParams.material.arealDensity = 1_r;
    shellParams.useContactSkin = true;
    shellParams.contactElementType = ActorBoundaryElementType::P1Q1;
    shellParams.worldFromLocal = TransformRT{rotation, Real3{0_r, 0_r, -0.01_r}};
    shellParams.contact.penaltyCoefficient = 1e6_r;
    Actor* const shellActor = _scene->CreateShellActor(shellParams, test::ExpectOK{});
    MOCHI_DEFER(_scene->DestroyActor(shellActor));
    shellActor->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
    shellActor->RegisterQuery(QueryType::NodeContactForces, test::ExpectOK{});

    RigidActorParams planeParams;
    planeParams.shape =
        _mochiContext->CreatePlaneShape(Real3{0_r, 0_r, 1_r}, 0_r, test::ExpectOK{});
    planeParams.isStatic = true;
    planeParams.colliderType = ColliderType::Plane;
    planeParams.contact.penaltyCoefficient = shellParams.contact.penaltyCoefficient;
    Actor* const planeActor = _scene->CreateRigidActor(planeParams, test::ExpectOK{});
    MOCHI_DEFER(_scene->DestroyActor(planeActor));

    _scene->SetGravity({});
    _scene->Step(1e-4_r);

    auto& reg = GetRegistry();
    entt::entity const entity = GetEntity(shellActor);
    auto const& contactSnle = reg.get<CSkinnedContactSnle const>(entity);
    ASSERT_TRUE(contactSnle.useInSolver);
    ASSERT_EQ(1, isize(contactSnle.residuals));

    // Residuals are in the shell's local frame.
    std::array<Real3, 5> nodeForces{};
    int const shellDofOffset = reg.get<CDofOffset const>(entity).dofsOffset;
    for (auto const& [residualOffset, residual] : contactSnle.residuals) {
      for (int i = 0; i < residual.Rows(); ++i) {
        int const localDof = residualOffset + i - shellDofOffset;
        if (localDof >= 0 && localDof < kSpaceDim3 * isize(nodeForces)) {
          nodeForces[localDof / kSpaceDim3][localDof % kSpaceDim3] -= residual[i];
        }
      }
    }

    real totalNormalForce = 0_r;
    for (Real3& force : nodeForces) {
      force = rotation * force;
      totalNormalForce += force[2];
    }
    ASSERT_GT(totalNormalForce, 0_r);
    // The rotated actor frame adds round-off relative to the force magnitude.
    real const tangentialTolerance = 1e-6_r * totalNormalForce;
    for (Real3 const& force : nodeForces) {
      EXPECT_NEAR(0_r, force[0], tangentialTolerance);
      EXPECT_NEAR(0_r, force[1], tangentialTolerance);
    }

    std::array<real, 5> const expectedFractions = {
        1_r / 6_r, 5_r / 12_r, 1_r / 4_r, 1_r / 6_r, 0_r};
    for (int node = 0; node < isize(nodeForces); ++node) {
      EXPECT_NEAR(expectedFractions[node], nodeForces[node][2] / totalNormalForce, 1e-4_r)
          << "Physics node " << node;
    }

    auto const contactPoints = shellActor->GetContactPointsWorld(test::ExpectOK{});
    ASSERT_FALSE(contactPoints.empty());
    Real3 totalContactForce{};
    for (ContactPoint const& contactPoint : contactPoints) {
      EXPECT_EQ(0, contactPoint.elementIndex);
      EXPECT_NEAR_EQ((Real3{1_r / 3_r, 1_r / 3_r, 1_r / 3_r}), contactPoint.parametricCoords);
      totalContactForce += contactPoint.force;
    }
    real const forceTolerance = 1e-5_r * totalNormalForce;
    EXPECT_NEAR_TOL((Real3{0_r, 0_r, totalNormalForce}), totalContactForce, forceTolerance);

    auto const contactForces = shellActor->GetNodeContactForcesWorld(test::ExpectOK{});
    ASSERT_EQ(3, isize(contactForces));
    std::array<bool, 3> foundNodes{};
    Real3 totalNodeContactForce{};
    for (NodeContactForce const& contactForce : contactForces) {
      ASSERT_GE(contactForce.index, 0);
      ASSERT_LT(contactForce.index, isize(foundNodes));
      foundNodes[contactForce.index] = true;
      EXPECT_NEAR_TOL(totalContactForce / 3_r, contactForce.force, forceTolerance);
      totalNodeContactForce += contactForce.force;
    }
    EXPECT_EQ((std::array{true, true, true}), foundNodes);
    EXPECT_NEAR_TOL(totalContactForce, totalNodeContactForce, forceTolerance);
  }
}

TEST_F(MochiShellContactSkinTest, DirectContactQueriesUsePhysicsMeshIndices) {
  ShellActorParams shellParams;
  shellParams.shape = CreateShape();
  shellParams.material.arealDensity = 1_r;
  shellParams.contactElementType = ActorBoundaryElementType::P1Q1;
  shellParams.worldFromLocal.SetTranslation(Real3{0_r, 0_r, -0.01_r});
  shellParams.contact.penaltyCoefficient = 1e6_r;
  Actor* const shellActor = _scene->CreateShellActor(shellParams, test::ExpectOK{});
  shellActor->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
  shellActor->RegisterQuery(QueryType::NodeContactForces, test::ExpectOK{});

  RigidActorParams planeParams;
  planeParams.shape = _mochiContext->CreatePlaneShape(Real3{0_r, 0_r, 1_r}, 0_r, test::ExpectOK{});
  planeParams.isStatic = true;
  planeParams.colliderType = ColliderType::Plane;
  planeParams.contact.penaltyCoefficient = shellParams.contact.penaltyCoefficient;
  _scene->CreateRigidActor(planeParams, test::ExpectOK{});

  _scene->SetGravity({});
  _scene->Step(1e-4_r);

  auto const contactPoints = shellActor->GetContactPointsWorld(test::ExpectOK{});
  ASSERT_EQ(isize(kPhysicsTriangles), isize(contactPoints));
  std::array<bool, 4> foundElements{};
  for (ContactPoint const& contactPoint : contactPoints) {
    ASSERT_GE(contactPoint.elementIndex, 0);
    ASSERT_LT(contactPoint.elementIndex, isize(foundElements));
    foundElements[contactPoint.elementIndex] = true;
  }
  EXPECT_EQ((std::array{true, true, true, true}), foundElements);

  auto const contactForces = shellActor->GetNodeContactForcesWorld(test::ExpectOK{});
  ASSERT_EQ(isize(kPhysicsNodes), isize(contactForces));
  std::array<bool, 5> foundNodes{};
  for (NodeContactForce const& contactForce : contactForces) {
    ASSERT_GE(contactForce.index, 0);
    ASSERT_LT(contactForce.index, isize(foundNodes));
    foundNodes[contactForce.index] = true;
  }
  EXPECT_EQ((std::array{true, true, true, true, true}), foundNodes);
}

TEST_F(MochiShellContactSkinTest, ContactSkinQuadratureDoesNotChangePointCloudCollider) {
  Actor* const actor = CreateActor(
      CreateShape(),
      /*useContactSkin=*/true,
      ActorBoundaryElementType::P1Q6,
      ColliderType::PointCloud);
  auto& reg = GetRegistry();
  entt::entity const entity = GetEntity(actor);

  EXPECT_EQ(6, reg.get<CFemSurfaceDiscretization const>(entity).GetNumQuadPoints());
  EXPECT_EQ(6, isize(reg.get<CContactSamples<TimeStep::Current> const>(entity).positions));
  EXPECT_EQ(
      isize(kPhysicsNodes),
      reg.get<CColliderPointCloudDiscretization const>(entity).GetNumColliderPoints());

  ecs::InvokeOnEntity(
      linear_contact_skin::UpdatePositionsAndSamples<TimeStep::Current>, reg, entity);
  for (Real3 const& sample : reg.get<CContactSamples<TimeStep::Current> const>(entity).positions) {
    EXPECT_GE(sample[0], 0.5_r);
  }
}

TEST_F(MochiShellContactSkinTest, ContactSkinBoundsUseSkinAndColliderGeometryForBothStates) {
  ShapeHandle const shape =
      CreateShape(/*includeContactSkin=*/true, /*extrapolateContactSkin=*/true);
  Actor* const skinOnlyActor = CreateActor(shape, /*useContactSkin=*/true);
  Actor* const pointCloudActor = CreateActor(
      shape,
      /*useContactSkin=*/true,
      ActorBoundaryElementType::Default,
      ColliderType::PointCloud);
  auto& reg = GetRegistry();
  entt::entity const skinOnlyEntity = GetEntity(skinOnlyActor);
  entt::entity const pointCloudEntity = GetEntity(pointCloudActor);

  auto const expectBounds = [&reg](entt::entity entity, Aabb const& expected) {
    Aabb const actual = GetAabb(reg.get<CBoundingVolume const>(entity).localShape);
    EXPECT_NEAR_EQ(expected.GetMin(), actual.GetMin());
    EXPECT_NEAR_EQ(expected.GetMax(), actual.GetMax());
  };

  Aabb const physicsBounds = CalcAabb(MakeConstSpan(kPhysicsNodes));
  real const radius = reg.get<CPointCloudColliderParams const>(pointCloudEntity).radius;
  Aabb const expandedPhysicsBounds = GetAabb(ExpandShape(GetObb(physicsBounds), radius));
  Aabb const skinBounds{Real3{0.5_r, 0_r, 0_r}, Real3{2_r, 1_r, 0_r}};
  auto const expectTranslatedBounds = [&](Real3 const& translation) {
    Aabb const translatedSkinBounds{
        skinBounds.GetMin() + translation, skinBounds.GetMax() + translation};
    Aabb const translatedPhysicsBounds{
        expandedPhysicsBounds.GetMin() + translation, expandedPhysicsBounds.GetMax() + translation};
    Aabb const expectedPointCloudBounds{
        Min(translatedSkinBounds.VGetMin(), translatedPhysicsBounds.VGetMin()),
        Max(translatedSkinBounds.VGetMax(), translatedPhysicsBounds.VGetMax())};
    expectBounds(skinOnlyEntity, translatedSkinBounds);
    expectBounds(pointCloudEntity, expectedPointCloudBounds);
  };

  expectTranslatedBounds({});

  Real3 const currentTranslation{1_r, 2_r, 3_r};
  Real3 const stageStartTranslation{-2_r, -3_r, -4_r};
  for (entt::entity const entity : {skinOnlyEntity, pointCloudEntity}) {
    auto& current = reg.get<CDisplacementSlice<real, TimeStep::Current>>(entity).value;
    auto& stageStart = reg.get<CDisplacementSlice<real, TimeStep::StageStart>>(entity).value;
    for (int node = 0; node < isize(kPhysicsNodes); ++node) {
      for (int component = 0; component < kSpaceDim3; ++component) {
        current[kSpaceDim3 * node + component] = currentTranslation[component];
        stageStart[kSpaceDim3 * node + component] = stageStartTranslation[component];
      }
    }
    ecs::InvokeOnEntity(linear_contact_skin::UpdateBounds<TimeStep::Current>, reg, entity);
  }
  expectTranslatedBounds(currentTranslation);

  for (entt::entity const entity : {skinOnlyEntity, pointCloudEntity}) {
    ecs::InvokeOnEntity(linear_contact_skin::UpdateBounds<TimeStep::StageStart>, reg, entity);
  }
  expectTranslatedBounds(stageStartTranslation);
}

TEST_F(MochiShellContactSkinTest, MaxGeometrySpeedUsesContactSkinThroughEcsDispatch) {
  Actor* const actor = CreateActor(
      CreateShape(/*includeContactSkin=*/true, /*extrapolateContactSkin=*/true),
      /*useContactSkin=*/true);
  auto& reg = GetRegistry();
  entt::entity const entity = GetEntity(actor);
  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  velocity[0] = 1_r;
  velocity[3] = -1_r;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  UpdateMaxGeometrySpeeds(reg);

  EXPECT_NEAR_EQ(3_r, reg.get<CConservativeStepBounds const>(entity).maxGeometrySpeed);

  // The last skin node, which moves off the x axis, is the fastest.
  std::ranges::fill(velocity, 0_r);
  velocity[kSpaceDim3 * 3 + 1] = 6_r;
  velocity[kSpaceDim3 * 3 + 2] = 8_r;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  UpdateMaxGeometrySpeeds(reg);

  EXPECT_NEAR_EQ(5_r, reg.get<CConservativeStepBounds const>(entity).maxGeometrySpeed);
}

TEST_F(MochiShellContactSkinTest, PhysicsNodeConsumersIgnoreAuthoredSkinOrdering) {
  ShapeHandle const shape = CreateShape();
  Actor* const actorA = CreateActor(shape);
  Actor* const actorB = CreateActor(shape);

  DynamicArray<int> selectedNodes;
  Real3 const physicsNode = kPhysicsNodes[4];
  Real3 constexpr kHalfExtent{0.01_r, 0.01_r, 0.01_r};
  actorA->RegisterQueryAndCompute(QueryType::SurfaceNodePositions, test::ExpectOK{});
  actorA->QueryNodesInVolumeLocal(
      Aabb{physicsNode - kHalfExtent, physicsNode + kHalfExtent},
      /*boundaryOnly=*/true,
      [&](int nodeIndex, Real3) { selectedNodes.push_back(nodeIndex); },
      test::ExpectOK{});
  std::array<int, 1> const expectedNodes = {4};
  EXPECT_SPAN_EQ(MakeConstSpan(expectedNodes), MakeConstSpan(selectedNodes));

  DeformableNodeToDeformableNodeConstraintParams constraintParams;
  constraintParams.actorA = actorA->GetHandle();
  constraintParams.actorB = actorB->GetHandle();
  constraintParams.nodeIndexA = 4;
  constraintParams.nodeIndexB = 4;
  EXPECT_NE(
      nullptr,
      _scene->CreateDeformableNodeToDeformableNodeConstraint(constraintParams, test::ExpectOK{}));
}

TEST_F(MochiShellContactSkinTest, ShellWithoutContactSkinKeepsDefaultRepresentation) {
  Actor* const actor = CreateActor(CreateShape(/*includeContactSkin=*/false));
  auto& reg = GetRegistry();
  entt::entity const entity = GetEntity(actor);

  EXPECT_EQ(isize(kPhysicsNodes), actor->GetMesh().GetNumNodes());
  EXPECT_EQ(isize(kPhysicsNodes), actor->GetSurfaceMesh().GetNumNodes());
  EXPECT_EQ(MeshDataView{}, actor->GetContactSkinMesh());
  EXPECT_FALSE(actor->IsQuerySupported(QueryType::ContactSkinNodePositions));
  EXPECT_FALSE(actor->IsQuerySupported(QueryType::ContactSkinNodeNormals));
  EXPECT_FALSE((reg.any_of<
                CContactSkinMesh,
                TagUseDeformableContactSkin,
                CLinearContactSkinElementMap,
                CDeformedContactSkinNodes>(entity)));
  EXPECT_TRUE((reg.all_of<CContactLocal2GlobalMap, CContactNodalBasedStructure>(entity)));
}

// After a step that starts by recentering the shell's root transform, the contact-point, SDF
// distance, and contact-sample queries must agree with sample positions computed from the current
// state.
TEST_F(MochiShellContactSkinTest, RecenteringKeepsContactQueriesConsistent) {
  ShellActorParams shellParams;
  shellParams.shape = CreateShape(/*includeContactSkin=*/false);
  shellParams.material.arealDensity = 1_r;
  shellParams.contactElementType = ActorBoundaryElementType::P1Q1;
  shellParams.worldFromLocal.SetTranslation(Real3{0_r, 0_r, -0.01_r});
  shellParams.contact.penaltyCoefficient = 1e6_r;
  Actor* const shellActor = _scene->CreateShellActor(shellParams, test::ExpectOK{});
  shellActor->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
  shellActor->RegisterQuery(QueryType::SdfDistances, test::ExpectOK{});
  auto& reg = GetRegistry();
  entt::entity const entity = GetEntity(shellActor);
  reg.emplace<CQueryContactSamples>(entity);

  // Slide the shell along the plane so that recentering moves its root transform.
  DynamicArray<real> velocities(shellActor->GetNumDofs(), 0_r);
  for (int i = 0; i < isize(velocities); i += kSpaceDim3) {
    velocities[i] = 1_r;
  }
  shellActor->SetNodeVelocitiesLocal(MakeConstSpan(velocities), test::ExpectOK{});

  RigidActorParams planeParams;
  planeParams.shape = _mochiContext->CreatePlaneShape(Real3{0_r, 0_r, 1_r}, 0_r, test::ExpectOK{});
  planeParams.isStatic = true;
  planeParams.colliderType = ColliderType::Plane;
  planeParams.contact.penaltyCoefficient = shellParams.contact.penaltyCoefficient;
  _scene->CreateRigidActor(planeParams, test::ExpectOK{});

  _scene->SetGravity({});
  // The first step cannot recenter, since the pivot starts at its reference position.
  _scene->Step(1e-3_r);
  TransformRT const rootBeforeStep = shellActor->GetRootTransform();
  _scene->Step(1e-3_r);

  TransformRT const worldFromLocal = shellActor->GetRootTransform();
  real const recenteringDistance =
      Norm(worldFromLocal.GetTranslation() - rootBeforeStep.GetTranslation());
  ASSERT_GT(recenteringDistance, 1e-4_r);
  // Small relative to the recentering distance, so that pairing samples with the wrong root
  // transform is detected. Loose enough to absorb the final Newton increment applied after the last
  // update of the contact samples.
  real const tolerance = 1e-2_r * recenteringDistance;

  DynamicArray<Real3> const nodesWorld = test::GetWorldNodePositions(*shellActor, kSpaceDim3);
  auto const contactPoints = shellActor->GetContactPointsWorld(test::ExpectOK{});
  ASSERT_FALSE(contactPoints.empty());
  SdfDistances const sdfDistances = shellActor->GetSdfDistances(test::ExpectOK{});
  auto const& samplesLocal = ecs::Get<CQueryContactSamples const>(reg, entity).positions;
  for (ContactPoint const& contactPoint : contactPoints) {
    Int3 const triangle = kPhysicsTriangles[contactPoint.elementIndex];
    Real3 expected{};
    for (int k = 0; k < 3; ++k) {
      expected += contactPoint.parametricCoords[k] * nodesWorld[triangle[k]];
    }
    EXPECT_NEAR_TOL(expected, contactPoint.posA, tolerance);
    EXPECT_NEAR_TOL(
        expected, worldFromLocal.TransformPoint(samplesLocal[contactPoint.sampleIndex]), tolerance);

    auto const* const sdfIt =
        std::ranges::find(sdfDistances.sampleIndices, contactPoint.sampleIndex);
    ASSERT_NE(sdfIt, sdfDistances.sampleIndices.end());
    EXPECT_NEAR_TOL(
        expected,
        sdfDistances.worldPositions[sdfIt - sdfDistances.sampleIndices.begin()],
        tolerance);
  }
}

// Translational recentering must not change the world-space motion of a shell. The cube translates
// and spins under gravity with a multistep integrator, optionally with a node pinned by a
// world-space boundary condition and with a nonzero recentering translation epsilon.
class MochiShellRecenteringTest : public test::MochiSceneTestBase,
                                  public ::testing::WithParamInterface<std::tuple<bool, real>> {
 protected:
  static constexpr Real3 kInitialVelocity{0.5_r, 0_r, 1_r};
  static constexpr Real3 kAngularVelocity{0_r, 2_r, 1_r};
  static constexpr Real3 kCubeCenter{0.5_r, 0.5_r, 0.5_r};
  // Not the pivot node, so that the pinned actor still recenters.
  static constexpr int kPinnedNode = 7;

  static bool IsPinned() {
    return std::get<0>(GetParam());
  }

  Actor* CreateCube() {
    auto&& [coords, conn] = test::CreateMinimalTriMeshUnitCube();
    ShellActorParams params;
    params.worldFromLocal =
        TransformRT{Quaternion::FromAxisAngle(Real3{0_r, 0_r, 1_r}, 0.3_r), Real3{1_r, -2_r, 3_r}};
    params.material.arealDensity = 1_r;
    params.material.membraneLambda = 40_r;
    params.material.membraneMu = 40_r;
    params.colliderType = ColliderType::None;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), ErrorAssert{});
    Actor* const actor = _scene->CreateShellActor(params, ErrorAssert{});

    DynamicArray<real> velocities(actor->GetNumDofs());
    for (int n = 0; n < isize(coords); ++n) {
      Real3 const v = kInitialVelocity + Cross(kAngularVelocity, coords[n] - kCubeCenter);
      for (int d = 0; d < kSpaceDim3; ++d) {
        velocities[kSpaceDim3 * n + d] = v[d];
      }
    }
    actor->SetNodeVelocitiesLocal(MakeConstSpan(velocities), ErrorAssert{});

    if (IsPinned()) {
      std::array<int, 1> const pinnedNodes{kPinnedNode};
      std::array<Real3, 1> const pinWorld{
          params.worldFromLocal.TransformPoint(coords[kPinnedNode])};
      actor->AddBoundaryConditionNodesWorldPermanent(
          MakeConstSpan(pinnedNodes), Flatten(MakeConstSpan(pinWorld)), ErrorAssert{});
    }
    return actor;
  }
};

TEST_P(MochiShellRecenteringTest, WorldMotionMatchesNonRecentered) {
  test::ExpectRecenteringPreservesWorldMotion(
      _scene,
      [this] { return CreateCube(); },
      RecenteringParams{.translationEpsilon = std::get<1>(GetParam())},
      kSpaceDim3,
      /*minRecenteringDistance=*/IsPinned() ? 1e-2_r : 0.5_r);
}

INSTANTIATE_TEST_SUITE_P(
    BoundaryConditionsAndEpsilons,
    MochiShellRecenteringTest,
    ::testing::Combine(::testing::Bool(), ::testing::Values(0_r, 0.1_r)),
    [](::testing::TestParamInfo<std::tuple<bool, real>> const& info) {
      return std::string(std::get<0>(info.param) ? "Pinned" : "Free") +
          (std::get<1>(info.param) > 0_r ? "WithTranslationEpsilon" : "");
    });

// ---------------------------------------------------------------------------
// Shell plasticity
// ---------------------------------------------------------------------------

// A copy of a plastic state, which is not copyable.
static void CopyPlasticState(CShellPlasticState const& from, CShellPlasticState& to) {
  to.plasticCurvatureStrain = from.plasticCurvatureStrain;
  to.accumulatedPlasticCurvatureStrain = from.accumulatedPlasticCurvatureStrain;
  to.plasticMembraneStrain = from.plasticMembraneStrain;
  to.accumulatedPlasticMembraneStrain = from.accumulatedPlasticMembraneStrain;
  to.hasPendingReturn = from.hasPendingReturn;
}

static void ExpectZeroPlasticState(CShellPlasticState const& state) {
  EXPECT_FALSE(state.hasPendingReturn);
  for (Span<Real3 const> const values :
       {MakeConstSpan(state.plasticCurvatureStrain), MakeConstSpan(state.plasticMembraneStrain)}) {
    for (Real3 const& plasticStrain : values) {
      EXPECT_EQ(Real3{}, plasticStrain);
    }
  }
  for (Span<real const> const values :
       {MakeConstSpan(state.accumulatedPlasticCurvatureStrain),
        MakeConstSpan(state.accumulatedPlasticMembraneStrain)}) {
    for (real const accumulated : values) {
      EXPECT_EQ(0_r, accumulated);
    }
  }
}

// A strip along y, clamped flat at its middle three rows of nodes, whose free halves are bent into
// circular arcs of curvature kBentCurvature, tangent to the clamp, without stretching, or stretched
// along y, and released. With ν = 0, bending to curvature k stores ½·D·k² per unit area,
// D = E·h³/12, so the yield curvature is k_y = √(2·W_y / D). With the post-yield stiffness fraction
// φ, the radial return leaves a plastic curvature strain of magnitude (1 - φ)·(k - k_y), and grows
// the yield surface to the moment at k. The springback is elastic, since the yield surface stays
// centered at zero moment: the halves come to rest where the curvature strain equals the plastic
// one. Likewise, stretching to the Green–Lagrange strain e along y stores μ·e² per unit area, and
// leaves the plastic membrane strain (1 - φ)·(e - e_y) along y, e_y = √(W_y / μ), at which the
// halves come to rest.
class MochiShellPlasticityScene : public test::MochiSceneTestBase {
 protected:
  static constexpr int kNumCellsX = 2;
  static constexpr int kNumCellsY = 16;
  static constexpr real kWidth = 0.25_r;
  static constexpr real kLength = 1_r;
  static constexpr real kYoungsModulus3d = 1e7_r;
  static constexpr real kThickness = 1e-2_r;
  static constexpr real kDensity3d = 1e3_r;
  static constexpr real kFlexuralRigidity =
      kYoungsModulus3d * kThickness * kThickness * kThickness / 12_r;
  static constexpr real kBentCurvature = 2_r;
  static constexpr real kYieldCurvature = 1_r;
  static constexpr real kYieldEnergy =
      0.5_r * kFlexuralRigidity * kYieldCurvature * kYieldCurvature;
  // Membrane shear modulus μ = E·h/2 with ν = 0, and Green–Lagrange strain of the stretch 1.1.
  static constexpr real kMembraneMu = 0.5_r * kYoungsModulus3d * kThickness;
  static constexpr real kStretch = 1.1_r;
  static constexpr real kStretchStrain = 0.5_r * (kStretch * kStretch - 1_r);
  // Membrane yield at half the stretch strain.
  static constexpr real kMembraneYieldEnergy =
      0.25_r * kMembraneMu * kStretchStrain * kStretchStrain;
  static constexpr real kDt = 1_r;
  static constexpr real kLoadingDt = 2e-4_r;
  // Half-width of the clamp, one cell on each side of the middle row.
  static constexpr real kClamp = kLength / kNumCellsY;

  Actor* _actor = nullptr;
  DynamicArray<Real3> _refCoords;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    // The springback forces are small, so a tighter tolerance resolves its end.
    SolverParams params = _scene->GetSolverParams();
    params.nonLinearSolver.absTol = 1e-6_r;
    _scene->SetSolverParams(params, ErrorAssert{});
  }

  void CreateStrip(
      std::optional<real> bendingYieldEnergyDensity,
      real bendingPostYieldStiffnessFraction =
          ShellMaterialParams{}.bendingPostYieldStiffnessFraction,
      std::optional<real> membraneYieldEnergyDensity = std::nullopt,
      real membranePostYieldStiffnessFraction =
          ShellMaterialParams{}.membranePostYieldStiffnessFraction) {
    auto&& [coordinates, connectivity] =
        UniformSquareTriangularMeshData(Int2{kNumCellsX, kNumCellsY}, Real2{kWidth, kLength});
    _refCoords = coordinates;
    ShellActorParams params;
    params.material = ShellMaterialParamsFrom3dIsotropic(
        kYoungsModulus3d, 0_r, kDensity3d, kThickness, ErrorAssert{});
    params.material.bendingYieldEnergyDensity = bendingYieldEnergyDensity;
    params.material.bendingPostYieldStiffnessFraction = bendingPostYieldStiffnessFraction;
    params.material.membraneYieldEnergyDensity = membraneYieldEnergyDensity;
    params.material.membranePostYieldStiffnessFraction = membranePostYieldStiffnessFraction;
    params.hasGravity = false;
    params.colliderType = ColliderType::None;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    _actor = _scene->CreateShellActor(params, ErrorAssert{});
    ConstrainNodesByPosition(
        _actor, [](int, Real3 const& x) { return Abs(x[1]) < kClamp + 1e-4_r; }, ErrorAssert{});
  }

  // Bends the free halves into arcs of curvature @p curvature, stretched by @p stretch along y.
  [[nodiscard]] DynamicArray<Real3> DeformedPositions(real curvature, real stretch) const {
    DynamicArray<Real3> deformed(_refCoords.size());
    for (int i = 0; i < isize(_refCoords); ++i) {
      real const y = _refCoords[i][1];
      real const arcLength = stretch * Max(Abs(y) - kClamp, 0_r);
      real const along = curvature == 0_r ? arcLength : Sin(curvature * arcLength) / curvature;
      real const across = curvature == 0_r ? 0_r : (1_r - Cos(curvature * arcLength)) / curvature;
      deformed[i] = Real3{_refCoords[i][0], Sign(y) * (Min(Abs(y), kClamp) + along), across};
    }
    return deformed;
  }

  void Deform(real curvature, real stretch) {
    auto const deformed = DeformedPositions(curvature, stretch);
    _actor->SetNodePositionsLocal(Flatten(MakeConstSpan(deformed)), ErrorAssert{});
  }

  // Drive both modes beyond yield during the solve, not just at the imposed starting pose.
  void LoadPastYield() {
    auto params = _scene->GetSolverParams();
    params.integrationMethod = IntegrationMethod::BackwardEuler;
    // The short loading step has large inertial forces, unlike the slow springback tests.
    params.nonLinearSolver.relTol = 1e-3_r;
    _scene->SetSolverParams(params, test::ExpectOK{});
    auto const target = DeformedPositions(kBentCurvature, kStretch);
    auto const displacements = Unflatten<Real3 const>(GetDisplacements());
    DynamicArray<Real3> velocities(target.size());
    for (int i = 0; i < isize(target); ++i) {
      velocities[i] = (target[i] - _refCoords[i] - displacements[i]) / kLoadingDt;
    }
    _actor->SetNodeVelocitiesLocal(Flatten(MakeConstSpan(velocities)), test::ExpectOK{});
    _scene->Step(kLoadingDt);
    ASSERT_EQ(ConvergenceStatus::Converged, _actor->GetConvergenceStatus());
    ASSERT_TRUE(GetPlasticState().hasPendingReturn);
  }

  void Bend() {
    Deform(kBentCurvature, 1_r);
  }

  void Stretch() {
    Deform(0_r, kStretch);
  }

  // Green–Lagrange strain along y of the free halves, from the mean positions of their end rows.
  [[nodiscard]] real MeasureStretchStrain() const {
    auto const displacements = Unflatten<Real3 const>(GetDisplacements());
    real length = 0_r;
    int count = 0;
    for (int i = 0; i < isize(_refCoords); ++i) {
      real const y = _refCoords[i][1];
      if (Abs(Abs(y) - 0.5_r * kLength) < 1e-4_r) {
        length += Abs(y + displacements[i][1]) - kClamp;
        ++count;
      }
    }
    real const stretch = length / (static_cast<real>(count) * (0.5_r * kLength - kClamp));
    return 0.5_r * (stretch * stretch - 1_r);
  }

  [[nodiscard]] Span<real const> GetDisplacements() const {
    return ecs::Get<CDisplacementSlice<real, TimeStep::Current> const>(
               GetRegistry(), GetEntity(_actor))
        .value.GetConstSpan();
  }

  // Mean curvature of the circles through three rows of nodes of each half, away from the clamp,
  // from their mean positions in the yz-plane, positive when the halves bend up.
  [[nodiscard]] real MeasureCurvature() const {
    auto const displacements = Unflatten<Real3 const>(GetDisplacements());
    auto const meanRowPosition = [&](real y) {
      Real2 sum{};
      for (int i = 0; i < isize(_refCoords); ++i) {
        if (Abs(_refCoords[i][1] - y) < 1e-4_r) {
          sum += Real2{y + displacements[i][1], displacements[i][2]};
        }
      }
      return sum / static_cast<real>(kNumCellsX + 1);
    };
    real curvature = 0_r;
    for (real const side : {-1_r, 1_r}) {
      Real2 p[3];
      for (int r = 0; r < 3; ++r) {
        p[r] = meanRowPosition(side * (0.25_r + 0.125_r * r) * kLength);
        p[r][0] *= side;
      }
      Real2 const a = p[1] - p[0];
      Real2 const b = p[2] - p[0];
      real const cross = a[0] * b[1] - a[1] * b[0];
      curvature += 2_r * cross / (Norm(a) * Norm(b) * Norm(p[2] - p[1]));
    }
    return 0.5_r * curvature;
  }

  [[nodiscard]] CShellPlasticState const& GetPlasticState() const {
    return ecs::Get<CShellPlasticState const>(GetRegistry(), GetEntity(_actor));
  }

  [[nodiscard]] Span<Real3 const> GetPlasticCurvatureStrain() const {
    return MakeConstSpan(GetPlasticState().plasticCurvatureStrain);
  }

  [[nodiscard]] Span<Real3 const> GetPlasticMembraneStrain() const {
    return MakeConstSpan(GetPlasticState().plasticMembraneStrain);
  }

  void ComputeReturnedState(CShellPlasticState& expected) const {
    auto const& reg = GetRegistry();
    entt::entity const e = GetEntity(_actor);
    CopyPlasticState(GetPlasticState(), expected);
    AdvanceShellPlasticity(
        ecs::Included<TagShellActor>{},
        ecs::Get<CLocal2GlobalMap const>(reg, e),
        ecs::Get<CTriangularMesh const>(reg, e),
        ecs::Get<CShellMaterialParams const>(reg, e),
        ecs::Get<CDisplacementSlice<real, TimeStep::Current> const>(reg, e),
        expected);
  }

  void ExpectPlasticHistory(CShellPlasticState const& expected) const {
    auto const& actual = GetPlasticState();
    EXPECT_SPAN_EQ(MakeConstSpan(expected.plasticCurvatureStrain), GetPlasticCurvatureStrain());
    EXPECT_SPAN_EQ(
        MakeConstSpan(expected.accumulatedPlasticCurvatureStrain),
        MakeConstSpan(actual.accumulatedPlasticCurvatureStrain));
    EXPECT_SPAN_EQ(MakeConstSpan(expected.plasticMembraneStrain), GetPlasticMembraneStrain());
    EXPECT_SPAN_EQ(
        MakeConstSpan(expected.accumulatedPlasticMembraneStrain),
        MakeConstSpan(actual.accumulatedPlasticMembraneStrain));
  }

  // Creates a strip with bending and membrane plasticity, bent and stretched beyond both yield
  // surfaces.
  void CreateDeformedPlasticStrip() {
    CreateStrip(
        kYieldEnergy,
        ShellMaterialParams{}.bendingPostYieldStiffnessFraction,
        kMembraneYieldEnergy);
    Deform(kBentCurvature, kStretch);
  }

  void Step(int numSteps) {
    for (int i = 0; i < numSteps; ++i) {
      _scene->Step(kDt);
    }
  }
};

// Released below the yield curvature, or without plasticity, the strip springs back flat, without
// plastic curvature strain. Beyond it, it keeps the permanent set of the radial return, all of it
// without hardening, and less with the default hardening.
TEST_F(MochiShellPlasticityScene, PermanentSetAfterRelease) {
  real constexpr kTol = 0.01_r;
  real const defaultFraction = ShellMaterialParams{}.bendingPostYieldStiffnessFraction;
  struct Case {
    std::optional<real> yieldEnergy;
    real postYieldStiffnessFraction;
    real expectedCurvature;
  };
  real const elasticYieldEnergy = 0.5_r * kFlexuralRigidity * Sqr(2_r * kBentCurvature);
  for (Case const& c :
       {Case{
            .yieldEnergy = std::nullopt,
            .postYieldStiffnessFraction = defaultFraction,
            .expectedCurvature = 0_r},
        Case{
            .yieldEnergy = elasticYieldEnergy,
            .postYieldStiffnessFraction = defaultFraction,
            .expectedCurvature = 0_r},
        Case{
            .yieldEnergy = kYieldEnergy,
            .postYieldStiffnessFraction = 0_r,
            .expectedCurvature = kBentCurvature - kYieldCurvature},
        Case{
            .yieldEnergy = kYieldEnergy,
            .postYieldStiffnessFraction = defaultFraction,
            .expectedCurvature = (1_r - defaultFraction) * (kBentCurvature - kYieldCurvature)}}) {
    SCOPED_TRACE(c.yieldEnergy.value_or(-1_r));
    SCOPED_TRACE(c.postYieldStiffnessFraction);
    CreateStrip(c.yieldEnergy, c.postYieldStiffnessFraction);
    Bend();
    EXPECT_NEAR(kBentCurvature, MeasureCurvature(), kTol * kBentCurvature);
    Step(10);
    EXPECT_NEAR(c.expectedCurvature, MeasureCurvature(), kTol * kBentCurvature);
    if (c.yieldEnergy == elasticYieldEnergy) {
      for (Real3 const& kappaP : GetPlasticCurvatureStrain()) {
        EXPECT_EQ(Real3{}, kappaP);
      }
    }
    _scene->DestroyActor(_actor);
  }
}

// Every integration method advances the plastic state once per step, at its start, from the end of
// the last step: it is the return of the plastic state that the last step used.
TEST_F(MochiShellPlasticityScene, AdvancesFromTheEndOfEachStep) {
  for (int m = 0; m < static_cast<int>(IntegrationMethod::Count); ++m) {
    auto const method = static_cast<IntegrationMethod>(m);
    SCOPED_TRACE(static_cast<int>(method));
    test::SetSceneIntegrationMethod(_scene, method);
    CreateDeformedPlasticStrip();
    for (int step = 0; step < 3; ++step) {
      CShellPlasticState expected;
      ComputeReturnedState(expected);
      Step(1);
      ExpectPlasticHistory(expected);
    }
    auto const isNonzero = [](Real3 const& plasticStrain) { return plasticStrain != Real3{}; };
    EXPECT_TRUE(std::ranges::any_of(GetPlasticCurvatureStrain(), isNonzero));
    EXPECT_TRUE(std::ranges::any_of(GetPlasticMembraneStrain(), isNonzero));
    _scene->DestroyActor(_actor);
  }
}

TEST_F(MochiShellPlasticityScene, PoseEditsCommitOnlyTheSolvedEndpoint) {
  for (bool const useDisplacements : {false, true}) {
    SCOPED_TRACE(useDisplacements);
    // With 50% hardening, unloading to the reference pose stays inside both yield surfaces.
    CreateStrip(kYieldEnergy, 0.5_r, kMembraneYieldEnergy, 0.5_r);
    CShellPlasticState initial;
    CopyPlasticState(GetPlasticState(), initial);
    LoadPastYield();
    CShellPlasticState returned;
    ComputeReturnedState(returned);
    ASSERT_GT(std::ranges::max(returned.accumulatedPlasticCurvatureStrain), 0_r);
    ASSERT_GT(std::ranges::max(returned.accumulatedPlasticMembraneStrain), 0_r);

    DynamicArray<real> const zero(_actor->GetNumDofs(), 0_r);
    _actor->SetNodeVelocitiesLocal(zero, test::ExpectOK{});
    EXPECT_TRUE(GetPlasticState().hasPendingReturn);
    ExpectPlasticHistory(initial);
    auto const unload = [&] {
      if (useDisplacements) {
        _actor->SetDisplacements(zero, test::ExpectOK{});
      } else {
        _actor->SetNodePositionsLocal(Flatten(MakeConstSpan(_refCoords)), test::ExpectOK{});
      }
    };
    unload();
    EXPECT_FALSE(GetPlasticState().hasPendingReturn);
    ExpectPlasticHistory(returned);

    // An unsolved excursion past yield must not become part of the loading path.
    Deform(-kBentCurvature, 1.2_r);
    unload();
    ExpectPlasticHistory(returned);
    _scene->Step(kLoadingDt);
    ExpectPlasticHistory(returned);
    _scene->DestroyActor(_actor);
  }
}

TEST_F(MochiShellPlasticityScene, UpdateQueriesKeepsTheSolvedStepsPlasticHistory) {
  CreateStrip(kYieldEnergy, 0.5_r, kMembraneYieldEnergy, 0.5_r);
  _actor->RegisterQuery(QueryType::SdfDistances, test::ExpectOK{});
  LoadPastYield();
  CShellPlasticState before;
  CopyPlasticState(GetPlasticState(), before);

  // Inspect the single island during assembly, before UpdateQueries restores the scene.
  CShellPlasticState duringAssembly;
  island::SetTestCallback_AssembledResidual(GetRegistry(), [&](entt::entity, auto) {
    CopyPlasticState(GetPlasticState(), duringAssembly);
  });
  MOCHI_DEFER(island::SetTestCallback_AssembledResidual(GetRegistry(), {}));
  _scene->UpdateQueries(test::ExpectOK{});
  EXPECT_TRUE(duringAssembly.hasPendingReturn);
  EXPECT_TRUE(GetPlasticState().hasPendingReturn);
  ExpectPlasticHistory(duringAssembly);
  ExpectPlasticHistory(before);
}

TEST_F(MochiShellPlasticityScene, CaptureRestoreReproducesPermanentSet) {
  CreateStrip(kYieldEnergy, 0.5_r, kMembraneYieldEnergy, 0.5_r);
  // Yield at the imposed pose, then load further so the pending return changes both histories.
  Deform(1.3_r, 1.065_r);
  ExpectZeroPlasticState(GetPlasticState());
  CShellPlasticState captured;
  ComputeReturnedState(captured);
  ASSERT_GT(std::ranges::max(captured.accumulatedPlasticCurvatureStrain), 0_r);
  ASSERT_GT(std::ranges::max(captured.accumulatedPlasticMembraneStrain), 0_r);
  LoadPastYield();
  ExpectPlasticHistory(captured);
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kLoadingDt);
  DynamicArray<real> const displacements(GetDisplacements().begin(), GetDisplacements().end());
  CShellPlasticState advanced;
  CopyPlasticState(GetPlasticState(), advanced);
  EXPECT_FALSE(
      std::ranges::equal(captured.plasticCurvatureStrain, advanced.plasticCurvatureStrain));
  EXPECT_FALSE(std::ranges::equal(captured.plasticMembraneStrain, advanced.plasticMembraneStrain));
  EXPECT_GT(
      std::ranges::max(advanced.accumulatedPlasticCurvatureStrain),
      std::ranges::max(captured.accumulatedPlasticCurvatureStrain));
  EXPECT_GT(
      std::ranges::max(advanced.accumulatedPlasticMembraneStrain),
      std::ranges::max(captured.accumulatedPlasticMembraneStrain));

  _actor->SetZeroDisplacementsAndVelocities(test::ExpectOK{});
  ExpectZeroPlasticState(GetPlasticState());
  _scene->RestoreState(state, /*releaseImmediately*/ true, test::ExpectOK{});
  EXPECT_TRUE(GetPlasticState().hasPendingReturn);
  ExpectPlasticHistory(captured);
  _scene->Step(kLoadingDt);
  EXPECT_SPAN_EQ(MakeConstSpan(displacements), GetDisplacements());
  ExpectPlasticHistory(advanced);
}

// Resets to the reference configuration, by a diverged step or SetZeroDisplacementsAndVelocities,
// also reset the plastic state, to the stress-free state: the strip stays flat and unstretched.
TEST_F(MochiShellPlasticityScene, ResetsClearPlasticState) {
  CreateDeformedPlasticStrip();
  DynamicArray<real> const zero(_actor->GetNumDofs(), 0_r);
  auto const expectFlatAndStressFree = [&] {
    ExpectZeroPlasticState(GetPlasticState());
    EXPECT_SPAN_EQ(MakeConstSpan(zero), GetDisplacements());
    EXPECT_SPAN_EQ(MakeConstSpan(zero), _actor->GetNodeVelocitiesLocal(test::ExpectOK{}));
    Step(2);
    EXPECT_NEAR(0_r, MeasureCurvature(), 1e-4_r);
    EXPECT_NEAR(0_r, MeasureStretchStrain(), 1e-5_r);
  };

  Step(2);
  _actor->SetZeroDisplacementsAndVelocities(test::ExpectOK{});
  expectFlatAndStressFree();

  auto const e = GetEntity(_actor);
  auto const& displacements = ecs::Get<CIntegrationDisplacementSlices const>(GetRegistry(), e);
  auto const& velocities =
      ecs::Get<CIntegrationVelocitySlices<DisplacementLayer::Default> const>(GetRegistry(), e);
  for (auto const method :
       {IntegrationMethod::BackwardEuler,
        IntegrationMethod::SymplecticDIRK12,
        IntegrationMethod::DIRK23,
        IntegrationMethod::BDF2}) {
    SCOPED_TRACE(static_cast<int>(method));
    test::SetSceneIntegrationMethod(_scene, method);
    Deform(kBentCurvature, kStretch);
    Step(2);
    ASSERT_FALSE(std::ranges::equal(zero, GetDisplacements()));
    ASSERT_FALSE(std::ranges::equal(zero, _actor->GetNodeVelocitiesLocal(test::ExpectOK{})));
    if (method == IntegrationMethod::BDF2) {
      ASSERT_FALSE(displacements.prevSteps.empty());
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
      Step(1);
    }
    ASSERT_EQ(ConvergenceStatus::Diverged, _actor->GetConvergenceStatus());
    EXPECT_TRUE(displacements.prevSteps.empty());
    EXPECT_TRUE(velocities.prevSteps.empty());
    _scene->SetSolverParams(params, test::ExpectOK{});
    expectFlatAndStressFree();
  }
}

// Only shells with bending or membrane plasticity keep a plastic state, one entry per element of
// each plastic mode, zero at creation.
TEST_F(MochiShellPlasticityScene, PlasticStateComponent) {
  auto& reg = GetRegistry();
  real const fraction = ShellMaterialParams{}.bendingPostYieldStiffnessFraction;
  int constexpr kNumElements = 2 * kNumCellsX * kNumCellsY;
  for (bool const bending : {false, true}) {
    for (bool const membrane : {false, true}) {
      SCOPED_TRACE(bending);
      SCOPED_TRACE(membrane);
      CreateStrip(
          bending ? std::optional{kYieldEnergy} : std::nullopt,
          fraction,
          membrane ? std::optional{kMembraneYieldEnergy} : std::nullopt);
      ASSERT_EQ(bending || membrane, ecs::Has<CShellPlasticState>(reg, GetEntity(_actor)));
      if (bending || membrane) {
        auto const& state = GetPlasticState();
        int const bendingCount = bending ? kNumElements : 0;
        int const membraneCount = membrane ? kNumElements : 0;
        EXPECT_EQ(bendingCount, isize(state.plasticCurvatureStrain));
        EXPECT_EQ(bendingCount, isize(state.accumulatedPlasticCurvatureStrain));
        EXPECT_EQ(membraneCount, isize(state.plasticMembraneStrain));
        EXPECT_EQ(membraneCount, isize(state.accumulatedPlasticMembraneStrain));
        ExpectZeroPlasticState(state);
      }
      _scene->DestroyActor(_actor);
    }
  }
}

// The yield energy densities and post-yield stiffness fractions of membrane and bending.
static constexpr std::array kPlasticityParams = {
    std::pair{
        &ShellMaterialParams::membraneYieldEnergyDensity,
        &ShellMaterialParams::membranePostYieldStiffnessFraction},
    std::pair{
        &ShellMaterialParams::bendingYieldEnergyDensity,
        &ShellMaterialParams::bendingPostYieldStiffnessFraction}};

TEST(ShellMaterialValidation, ValidateYieldEnergyDensity) {
  for (auto const [yieldEnergyDensity, fraction] : kPlasticityParams) {
    ShellMaterialParams p = MakeValidShellMaterialParams();
    p.*yieldEnergyDensity = 1e-3_r;
    ValidateShellMaterialParams(p, test::ExpectOK{});
    for (real const invalid :
         {0_r,
          -1_r,
          std::numeric_limits<real>::infinity(),
          std::numeric_limits<real>::quiet_NaN()}) {
      p.*yieldEnergyDensity = invalid;
      ValidateShellMaterialParams(p, test::ExpectNotOK{});
    }
  }
}

TEST(ShellMaterialValidation, ValidatePostYieldStiffnessFraction) {
  for (auto const [yieldEnergyDensity, fraction] : kPlasticityParams) {
    ShellMaterialParams p = MakeValidShellMaterialParams();
    p.*yieldEnergyDensity = 1e-3_r;
    for (real const valid : {0_r, 0.5_r}) {
      p.*fraction = valid;
      ValidateShellMaterialParams(p, test::ExpectOK{});
    }
    for (real const invalid :
         {-0.1_r,
          1_r,
          std::numeric_limits<real>::infinity(),
          std::numeric_limits<real>::quiet_NaN()}) {
      p.*fraction = invalid;
      ValidateShellMaterialParams(p, test::ExpectNotOK{});
    }
  }
}

// A cantilever whose clamp yields under gravity, without hardening, folds into a hinge and hangs
// down, without divergence, while an elastic one bends by about a tenth of its length.
TEST_F(MochiShellPlasticityScene, CantileverFoldsAtYieldingClamp) {
  real constexpr kStiffYoungsModulus3d = 1e9_r;
  // Only inertia resists the hinge rotation of a yielded clamp, which the iterative linear solver
  // may not resolve within its iteration limit. This test checks the nonlinear robustness, so it
  // silences the resulting warnings.
  SolverParams solverParams;
  solverParams.nonLinearSolver.verbosity = VerbosityLevel::Error;
  _scene->SetSolverParams(solverParams, ErrorAssert{});
  auto&& [coordinates, connectivity] =
      UniformSquareTriangularMeshData(Int2{kNumCellsX, kNumCellsY}, Real2{kWidth, kLength});
  _scene->SetGravity({0_r, 0_r, -9.81_r});
  for (std::optional<real> const yieldEnergy :
       {std::optional<real>{}, std::optional{1e-2_r * kYieldEnergy}}) {
    SCOPED_TRACE(yieldEnergy.value_or(-1_r));
    ShellActorParams params;
    params.material = ShellMaterialParamsFrom3dIsotropic(
        kStiffYoungsModulus3d, 0.3_r, kDensity3d, kThickness, ErrorAssert{});
    params.material.bendingYieldEnergyDensity = yieldEnergy;
    params.material.bendingPostYieldStiffnessFraction = 0_r;
    params.colliderType = ColliderType::None;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    _actor = _scene->CreateShellActor(params, ErrorAssert{});
    // Clamp the two end rows of nodes.
    ConstrainNodesByPosition(
        _actor,
        [](int, Real3 const& x) { return x[1] < (1.5_r / kNumCellsY - 0.5_r) * kLength; },
        ErrorAssert{});
    for (int i = 0; i < 120; ++i) {
      _scene->Step(1_r / 60_r);
      ASSERT_NE(ConvergenceStatus::Diverged, _actor->GetConvergenceStatus());
    }
    real minZ = 0_r;
    for (Real3 const& d : Unflatten<Real3 const>(GetDisplacements())) {
      minZ = Min(minZ, d[2]);
    }
    if (yieldEnergy) {
      EXPECT_LT(minZ, -0.4_r * kLength);
    } else {
      EXPECT_GT(minZ, -0.2_r * kLength);
    }
    _scene->DestroyActor(_actor);
  }
}

// The batched advance matches the return of each element alone, in both modes, including the tail
// batch of a mesh whose element count is not a multiple of the batch size.
TEST_F(MochiShellPlasticityScene, AdvanceMatchesPerElementReturn) {
  int constexpr kOddCellsX = 3;
  int constexpr kOddCellsY = 15;
  static_assert((2 * kOddCellsX * kOddCellsY) % 4 != 0);
  auto&& [coordinates, connectivity] =
      UniformSquareTriangularMeshData(Int2{kOddCellsX, kOddCellsY}, Real2{kWidth, kLength});
  ShellActorParams params;
  params.material = ShellMaterialParamsFrom3dIsotropic(
      kYoungsModulus3d, 0.3_r, kDensity3d, kThickness, ErrorAssert{});
  params.material.bendingYieldEnergyDensity = kYieldEnergy;
  params.material.membraneYieldEnergyDensity = kMembraneYieldEnergy;
  params.colliderType = ColliderType::None;
  params.shape = _scene->GetContext()->CreateTriMeshShape(
      Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
  _actor = _scene->CreateShellActor(params, ErrorAssert{});
  DynamicArray<Real3> deformed(coordinates.size());
  for (int i = 0; i < isize(coordinates); ++i) {
    real const arcLength = kStretch * coordinates[i][1];
    deformed[i] = Real3{
        coordinates[i][0],
        Sin(kBentCurvature * arcLength) / kBentCurvature,
        (1_r - Cos(kBentCurvature * arcLength)) / kBentCurvature};
  }
  _actor->SetNodePositionsLocal(Flatten(MakeConstSpan(deformed)), ErrorAssert{});

  auto& reg = GetRegistry();
  entt::entity const e = GetEntity(_actor);
  auto const& l2g = ecs::Get<CLocal2GlobalMap const>(reg, e);
  auto const& triMesh = ecs::Get<CTriangularMesh const>(reg, e);
  auto const& displ = ecs::Get<CDisplacementSlice<real, TimeStep::Current> const>(reg, e);
  auto const& material = ecs::Get<CShellMaterialParams const>(reg, e);
  int const numElements = l2g.GetNumElements();
  CShellPlasticState plastic;
  for (int i = 0; i < numElements; ++i) {
    plastic.plasticCurvatureStrain.push_back(Real3{0.01_r * i, -0.2_r, 0.005_r * i});
    plastic.accumulatedPlasticCurvatureStrain.push_back(1e-4_r * i);
    plastic.plasticMembraneStrain.push_back(Real3{1e-4_r * i, 2e-3_r, -1e-4_r * i});
    plastic.accumulatedPlasticMembraneStrain.push_back(1e-3_r * i);
  }
  CShellPlasticState before;
  CopyPlasticState(plastic, before);
  AdvanceShellPlasticity(ecs::Included<TagShellActor>{}, l2g, triMesh, material, displ, plastic);

  auto const expectNear = [](fem::BatchShellPlasticity<1> const& expected,
                             Real3 const& plasticStrain,
                             real accumulatedPlasticStrain) {
    for (int c = 0; c < 3; ++c) {
      real const expectedStrain = expected.plasticStrain[c][0];
      EXPECT_NEAR(expectedStrain, plasticStrain[c], 1e-5_r * (1_r + Abs(expectedStrain)));
    }
    real const expectedAccumulated = expected.accumulatedPlasticStrain[0];
    EXPECT_NEAR(
        expectedAccumulated, accumulatedPlasticStrain, 1e-5_r * (1_r + expectedAccumulated));
  };
  for (int i = 0; i < numElements; ++i) {
    NdArray<int, 1> const elemIndices{i};
    fem::BatchElementVector<1, ShellStencilElement> disp;
    fem::
        GatherBatchElementVector<1, ShellStencilElement, fem::kSpaceDim3, fem::kBendingStencilDofs>(
            l2g.GetPaddedGlobalIndices(), elemIndices, displ.value.GetConstSpan(), disp);
    auto membrane = fem::GatherPlasticity<1, fem::kTriangleNodes>(
        kMembraneYieldEnergy,
        material.membranePostYieldStiffnessFraction,
        Flatten(MakeConstSpan(before.plasticMembraneStrain)),
        MakeConstSpan(before.accumulatedPlasticMembraneStrain),
        elemIndices);
    auto bending = fem::GatherPlasticity<1, fem::kTriangleNodes>(
        kYieldEnergy,
        material.bendingPostYieldStiffnessFraction,
        Flatten(MakeConstSpan(before.plasticCurvatureStrain)),
        MakeConstSpan(before.accumulatedPlasticCurvatureStrain),
        elemIndices);
    fem::ReturnShellPlasticity<1>(
        GatherStencilGlobalNodes<1>(l2g.GetPaddedGlobalIndices(), elemIndices),
        triMesh.mesh->GetNodeCoordinates(),
        disp,
        material.membraneLambda,
        material.membraneMu,
        material.bendingAlpha,
        material.bendingBeta,
        &membrane,
        &bending);
    expectNear(
        membrane, plastic.plasticMembraneStrain[i], plastic.accumulatedPlasticMembraneStrain[i]);
    expectNear(
        bending, plastic.plasticCurvatureStrain[i], plastic.accumulatedPlasticCurvatureStrain[i]);
  }
  EXPECT_NE(before.plasticCurvatureStrain.back(), plastic.plasticCurvatureStrain.back());
  EXPECT_GT(
      plastic.accumulatedPlasticCurvatureStrain.back(),
      before.accumulatedPlasticCurvatureStrain.back());
  EXPECT_NE(before.plasticMembraneStrain.back(), plastic.plasticMembraneStrain.back());
  EXPECT_GT(
      plastic.accumulatedPlasticMembraneStrain.back(),
      before.accumulatedPlasticMembraneStrain.back());
}

// Released below the membrane yield strain, or without membrane plasticity, the stretched strip
// springs back to its length, without plastic strain. Beyond it, it keeps the permanent stretch of
// the radial return, all of it without hardening, and less with the default hardening.
TEST_F(MochiShellPlasticityScene, PermanentStretchAfterRelease) {
  real constexpr kTol = 0.01_r;
  real const defaultFraction = ShellMaterialParams{}.membranePostYieldStiffnessFraction;
  real const yieldStrain = 0.5_r * kStretchStrain;
  struct Case {
    std::optional<real> yieldEnergy;
    real postYieldStiffnessFraction;
    real expectedStrain;
  };
  for (Case const& c :
       {Case{
            .yieldEnergy = std::nullopt,
            .postYieldStiffnessFraction = defaultFraction,
            .expectedStrain = 0_r},
        Case{
            .yieldEnergy = 16_r * kMembraneYieldEnergy,
            .postYieldStiffnessFraction = defaultFraction,
            .expectedStrain = 0_r},
        Case{
            .yieldEnergy = kMembraneYieldEnergy,
            .postYieldStiffnessFraction = 0_r,
            .expectedStrain = kStretchStrain - yieldStrain},
        Case{
            .yieldEnergy = kMembraneYieldEnergy,
            .postYieldStiffnessFraction = defaultFraction,
            .expectedStrain = (1_r - defaultFraction) * (kStretchStrain - yieldStrain)}}) {
    SCOPED_TRACE(c.yieldEnergy.value_or(-1_r));
    SCOPED_TRACE(c.postYieldStiffnessFraction);
    CreateStrip(std::nullopt, 0_r, c.yieldEnergy, c.postYieldStiffnessFraction);
    Stretch();
    EXPECT_NEAR(kStretchStrain, MeasureStretchStrain(), kTol * kStretchStrain);
    Step(10);
    EXPECT_NEAR(c.expectedStrain, MeasureStretchStrain(), kTol * kStretchStrain);
    if (c.yieldEnergy && *c.yieldEnergy > kMembraneYieldEnergy) {
      for (Real3 const& epsilonP : GetPlasticMembraneStrain()) {
        EXPECT_EQ(Real3{}, epsilonP);
      }
    }
    _scene->DestroyActor(_actor);
  }
}

// Bending without stretching barely strains the membrane: with a membrane yield consistent with
// the bending yield of a homogeneous plate (3 times its energy density), the membrane does not
// yield, and the bending permanent set is unchanged.
TEST_F(MochiShellPlasticityScene, BendingLeavesMembraneElastic) {
  real const fraction = ShellMaterialParams{}.bendingPostYieldStiffnessFraction;
  CreateStrip(kYieldEnergy, fraction, 3_r * kYieldEnergy);
  Bend();
  Step(10);
  EXPECT_NEAR(
      (1_r - fraction) * (kBentCurvature - kYieldCurvature),
      MeasureCurvature(),
      0.01_r * kBentCurvature);
  for (real const accumulated : GetPlasticState().accumulatedPlasticMembraneStrain) {
    EXPECT_EQ(0_r, accumulated);
  }
}
