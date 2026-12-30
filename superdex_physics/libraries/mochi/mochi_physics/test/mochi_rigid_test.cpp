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

#include "mochi_physics_test_fixture.h"

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_physics/src/mochi_contact.h>
#include <mochi_physics/src/mochi_island.h>
#include <mochi_physics/src/mochi_rigid.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>

using namespace mochi;

class AccurateRigidInertia : public test::MochiSceneTestBase {};

TEST_F(AccurateRigidInertia, AccurateRigidInertia) {
  real constexpr kDt = 1e-1_r;

  auto runTest = [&](IntegrationMethod method,
                     bool useNewtonEulerInertia,
                     real tol,
                     real angularVelocityScale = 1_r) {
    // Disable gravity
    _scene->SetGravity(Real3{});

    // Set integration method
    auto solver = _scene->GetSolverParams();
    solver.integrationMethod = method;
    _scene->SetSolverParams(solver, test::ExpectOK{});

    // Create rigid actor
    auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube(Real3{1_r, 2_r, 0.5_r});
    auto shape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
    RigidActorParams params;
    params.shape = shape;
    params.colliderType = ColliderType::None;
    params.density = 1_r;
    auto* actor = _scene->CreateRigidActor(params, test::ExpectOK{});

    // Enable Newton-Euler inertia
    experimental::EnableNewtonEulerInertia(actor, useNewtonEulerInertia, test::ExpectOK{});

    // Set initial angular velocity
    actor->SetVelocity(
        Real3{}, angularVelocityScale * Real3{1.5_r, 0.3_r, 0.6_r}, test::ExpectOK{});

    // Get rest-pose inertia
    auto m = actor->GetRigidMomentOfInertiaLocal(test::ExpectOK{});

    // Convert to symmetrical 3x3 matrix
    VMatrix3x3r M = {
        Vec4r{m[0], m[1], m[2]}, //
        Vec4r{m[1], m[3], m[4]}, //
        Vec4r{m[2], m[4], m[5]}};

    // lambda to evaluate angular momentum
    auto evalAngularMomentum = [&]() {
      auto q = actor->GetRootTransform().GetRotation();
      auto omega = ToSimd(actor->GetAngularVelocity(test::ExpectOK{}));
      return ToReal3(DotMatVec3x3(RotateInertia(M, q), omega));
    };

    // Initial angular momentum
    auto const initialAngularMomentum = evalAngularMomentum();

    // Step the simulation 100 times
    for (int i = 0; i < 100; ++i) {
      _scene->Step(kDt);
    }

    // Check final angular momentum
    auto const finalAngularMomentum = evalAngularMomentum();

    // Check error
    real error = Norm(finalAngularMomentum - initialAngularMomentum) / Norm(initialAngularMomentum);
    EXPECT_LE(error, tol);

    // Destroy actor
    _scene->DestroyActor(actor);
  };

  // Run test with different integration methods, with Rigid IPC inertia and Newton-Euler inertia
  runTest(
      IntegrationMethod::BackwardEuler,
      /* useNewtonEulerInertia */ false,
      6e-1_r); // 60% tolerance
  runTest(IntegrationMethod::BDF2, /* useNewtonEulerInertia */ false, 6e-1_r); // 60% tolerance
  runTest(IntegrationMethod::DIRK33, /* useNewtonEulerInertia */ false, 6e-1_r); // 60% tolerance
  runTest(
      IntegrationMethod::BackwardEuler,
      /* useNewtonEulerInertia */ true,
      2e-1_r); // 20% tolerance, due to dissipation
  runTest(IntegrationMethod::BDF2, /* useNewtonEulerInertia */ true, 3e-2_r); // 3% tolerance
  runTest(IntegrationMethod::DIRK33, /* useNewtonEulerInertia */ true, 2e-3_r); // 0.2% tolerance
  // A fast spin, 71 degrees on the first step, where the exact rotational Hessian turns indefinite
  runTest(
      IntegrationMethod::BackwardEuler,
      /* useNewtonEulerInertia */ false,
      0.95_r, // 95% tolerance, due to dissipation
      /* angularVelocityScale */ 5.75_r);
}

class StaticActor : public test::MochiSceneTestBase {
 protected:
  static real constexpr kDt = 1e-2_r;

  Actor* CreateCube(bool isStatic = true, Real3 const& translation = Real3{}) {
    return CreateBox(Real3{0.5_r, 0.5_r, 0.5_r}, isStatic, TransformRT{translation});
  }

  Actor* CreateBox(
      Real3 const& size,
      bool isStatic,
      TransformRT const& transform,
      ColliderType colliderType = ColliderType::Auto,
      ContactParams const& contact = {}) {
    auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube(size);
    auto shape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
    MOCHI_DEFER(_mochiContext->ReleaseShape(shape));
    RigidActorParams params;
    params.shape = shape;
    params.isStatic = isStatic;
    params.worldFromLocal = transform;
    params.colliderType = colliderType;
    params.contact = contact;
    return _scene->CreateRigidActor(params, test::ExpectOK{});
  }

  template <TimeStep kTimeStep>
  [[nodiscard]] TransformRT GetStagePose(TimeIntegratorState const& state, Actor* actor) {
    return ToTransformRT(
        GetStaticColliderTransform<kTimeStep>(
            state, GetRegistry(), GetEntity(actor), GetRoot(actor)));
  }

  CRootTransform const& GetRoot(Actor* actor) {
    return GetRegistry().get<CRootTransform const>(GetEntity(actor));
  }

  // Velocity reference point of a static actor: the center of its bounding sphere.
  Vec4r GetPivotLocal(Actor* actor) {
    auto const& bounds = GetRegistry().get<CBoundingVolume const>(GetEntity(actor));
    return GetBoundingSphere(bounds.localShape).VGetCenter();
  }

  static void ExpectNearTransform(TransformRT const& a, TransformRT const& b, real tol) {
    EXPECT_NEAR_TOL(a.GetTranslation(), b.GetTranslation(), tol);
    EXPECT_NEAR_TOL(a.GetRotation(), b.GetRotation(), tol);
  }
};

// SetRootTransform prescribes the end pose of the next step, starting from the end pose of the last
// step. The velocity is the change of root transform over the time step.
TEST_F(StaticActor, SetRootTransformPrescribesEndPose) {
  Actor* cube = CreateCube();
  _scene->Step(kDt);
  TransformRT const start = cube->GetRootTransform();
  TransformRT const end{
      Quaternion::FromRotationVector(Real3{0.01_r, -0.02_r, 0.03_r}),
      Real3{0.01_r, 0.02_r, -0.01_r}};

  // Repeated calls prescribe the same motion.
  cube->SetRootTransform(end, test::ExpectOK{});
  cube->SetRootTransform(end, test::ExpectOK{});
  Vec4r expectedLinVelSimd, expectedAngVelSimd;
  FiniteDifferenceRigidTransformLie(
      kDt, end, start, GetPivotLocal(cube), expectedLinVelSimd, expectedAngVelSimd);
  Real3 const expectedLinVel = ToReal3(expectedLinVelSimd);
  Real3 const expectedAngVel = ToReal3(expectedAngVelSimd);
  real constexpr kTol = 1e-5_r;
  EXPECT_NEAR_TOL(expectedLinVel, cube->GetLinearVelocity(test::ExpectOK{}), kTol);
  EXPECT_NEAR_TOL(expectedAngVel, cube->GetAngularVelocity(test::ExpectOK{}), kTol);

  // The step moves from start to end, and the velocity is preserved after the step.
  _scene->Step(kDt);
  EXPECT_EQ(start, GetRoot(cube).worldFromLocalPrev);
  EXPECT_EQ(end, GetRoot(cube).GetWorldFromLocal());
  EXPECT_NEAR_TOL(expectedLinVel, cube->GetLinearVelocity(test::ExpectOK{}), kTol);
  EXPECT_NEAR_TOL(expectedAngVel, cube->GetAngularVelocity(test::ExpectOK{}), kTol);

  // Without a new prescription, the actor stays.
  _scene->Step(kDt);
  EXPECT_EQ(end, GetRoot(cube).worldFromLocalPrev);
  EXPECT_EQ(end, GetRoot(cube).GetWorldFromLocal());
  EXPECT_EQ(Real3{}, cube->GetLinearVelocity(test::ExpectOK{}));
  EXPECT_NEAR_TOL(Real3{}, cube->GetAngularVelocity(test::ExpectOK{}), kTol);
}

// SetVelocity prescribes the start pose of the next step: the end pose moved back by the velocity
// over the time step, which is only known when the step begins.
TEST_F(StaticActor, SetVelocityPrescribesStartPose) {
  Actor* cube = CreateCube();
  _scene->Step(kDt);
  TransformRT const end = cube->GetRootTransform();
  Real3 const linVel{0.5_r, -1_r, 0.25_r};
  Real3 const angVel{1_r, 0.5_r, -2_r};

  cube->SetVelocity(linVel, angVel, test::ExpectOK{});
  EXPECT_EQ(linVel, cube->GetLinearVelocity(test::ExpectOK{}));
  EXPECT_EQ(angVel, cube->GetAngularVelocity(test::ExpectOK{}));

  real constexpr kNewDt = 2_r * kDt;
  _scene->Step(kNewDt);
  TransformRT const start =
      IntegrateRigidTransformLie(-kNewDt, end, GetPivotLocal(cube), ToSimd(linVel), ToSimd(angVel));
  real constexpr kTol = 1e-5_r;
  ExpectNearTransform(start, GetRoot(cube).worldFromLocalPrev, kTol);
  EXPECT_EQ(end, GetRoot(cube).GetWorldFromLocal());
  EXPECT_NEAR_TOL(linVel, cube->GetLinearVelocity(test::ExpectOK{}), 1e-4_r);
  EXPECT_NEAR_TOL(angVel, cube->GetAngularVelocity(test::ExpectOK{}), 1e-4_r);
}

// SetRootTransform followed by a zero SetVelocity teleports exactly: the start pose equals the end
// pose bit for bit, so no spurious velocity arises from rounding.
TEST_F(StaticActor, ZeroVelocityTeleportsExactly) {
  Actor* cube = CreateCube();
  _scene->Step(kDt);
  for (int i = 1; i <= 16; ++i) {
    real const s = StaticCast<real>(i);
    TransformRT const pose{
        Quaternion::FromRotationVector(Real3{0.11_r * s, -0.07_r * s, 0.05_r * s}),
        Real3{0.013_r * s, -0.021_r * s, 0.9_r + 0.004_r * s}};
    cube->SetRootTransform(pose, test::ExpectOK{});
    cube->SetVelocity(Real3{}, Real3{}, test::ExpectOK{});
    _scene->Step(kDt);
    EXPECT_EQ(pose, GetRoot(cube).worldFromLocalPrev);
    EXPECT_EQ(pose, GetRoot(cube).GetWorldFromLocal());
  }
}

// SetRootTransform and SetVelocity prescribe the end and start poses independently of call order.
TEST_F(StaticActor, PrescribedMotionIsOrderIndependent) {
  Actor* cubeA = CreateCube();
  Actor* cubeB = CreateCube();
  TransformRT const end{Real3{0.1_r, 0_r, 0_r}};
  Real3 const linVel{0_r, 1_r, 0_r};
  Real3 const angVel{0_r, 0_r, 2_r};

  cubeA->SetRootTransform(end, test::ExpectOK{});
  cubeA->SetVelocity(linVel, angVel, test::ExpectOK{});
  cubeB->SetVelocity(linVel, angVel, test::ExpectOK{});
  cubeB->SetRootTransform(end, test::ExpectOK{});
  _scene->Step(kDt);

  EXPECT_EQ(GetRoot(cubeA).worldFromLocalPrev, GetRoot(cubeB).worldFromLocalPrev);
  EXPECT_EQ(end, GetRoot(cubeA).GetWorldFromLocal());
  EXPECT_EQ(end, GetRoot(cubeB).GetWorldFromLocal());
}

// Quasistatic steps ignore a prescribed velocity.
TEST_F(StaticActor, QuasistaticStepIgnoresVelocity) {
  Actor* cube = CreateCube();
  cube->SetVelocity(Real3{1_r, 0_r, 0_r}, Real3{}, test::ExpectOK{});
  _scene->Step(std::numeric_limits<real>::infinity());
  EXPECT_EQ(GetRoot(cube).GetWorldFromLocal(), GetRoot(cube).worldFromLocalPrev);
  EXPECT_EQ(Real3{}, cube->GetLinearVelocity(test::ExpectOK{}));
}

// A pending prescription is part of the captured state.
TEST_F(StaticActor, CaptureRestorePrescribedMotion) {
  Actor* cube = CreateCube();
  _scene->Step(kDt);
  cube->SetRootTransform(TransformRT{Real3{0.1_r, 0_r, 0_r}}, test::ExpectOK{});
  cube->SetVelocity(Real3{0_r, 1_r, 0_r}, Real3{0_r, 0_r, 2_r}, test::ExpectOK{});
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});

  _scene->Step(kDt);
  TransformRT const expectedPrev = GetRoot(cube).worldFromLocalPrev;
  TransformRT const expectedCurr = GetRoot(cube).GetWorldFromLocal();
  Real3 const expectedLinVel = cube->GetLinearVelocity(test::ExpectOK{});

  _scene->RestoreState(state, /*releaseImmediately=*/true, test::ExpectOK{});
  _scene->Step(kDt);
  EXPECT_EQ(expectedPrev, GetRoot(cube).worldFromLocalPrev);
  EXPECT_EQ(expectedCurr, GetRoot(cube).GetWorldFromLocal());
  EXPECT_EQ(expectedLinVel, cube->GetLinearVelocity(test::ExpectOK{}));
}

// The broad phase uses the bounds swept by a static actor over the step, so a static actor that
// moves farther than the contact padding in one step still makes contact.
TEST_F(StaticActor, BroadPhaseUsesSweptBounds) {
  _scene->SetGravity(Real3{});
  Actor* staticCube = CreateCube();
  Actor* dynamicCube = CreateCube(/*isStatic=*/false, Real3{3_r, 0_r, 0_r});
  dynamicCube->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  _scene->Step(kDt);
  EXPECT_EQ(Real3{}, dynamicCube->GetContactForceWorld(test::ExpectOK{}));

  // Sweep the static cube into the dynamic cube, overlapping by 0.1.
  staticCube->SetRootTransform(TransformRT{Real3{2.6_r, 0_r, 0_r}}, test::ExpectOK{});
  _scene->Step(kDt);
  EXPECT_GT(Norm(dynamicCube->GetContactForceWorld(test::ExpectOK{})), 0_r);
}

// Test that static actors can be teleported with SetVelocity(zero). We run a rigid actor with
// initial velocity touching a static actor, then run the same scene translated and rotated by 90
// degrees around the Y axis. The relative motion should be the same.
TEST_F(StaticActor, SetVelocity) {
  int constexpr kNumSteps = 50;

  // Scene setup: Create a static plane and a rigid cube touching it with initial velocity
  auto runSimulation = [&](TransformRT const& sceneTransform) {
    auto const& sceneRotation = sceneTransform.GetRotation();

    // Static plane at Y=0 facing up
    Real3 const planeNormal = sceneRotation * Real3{0_r, 1_r, 0_r};
    auto planeShape = _mochiContext->CreatePlaneShape(planeNormal, 0_r, test::ExpectOK{});
    RigidActorParams planeParams;
    planeParams.name = "Plane";
    planeParams.isStatic = true;
    planeParams.shape = planeShape;
    auto* planeActor = _scene->CreateRigidActor(planeParams, test::ExpectOK{});

    // Dynamic rigid cube at the plane
    auto [coordinates, connectivity] =
        test::CreateMinimalTetMeshUnitCube(Real3{0.5_r, 0.5_r, 0.5_r});
    auto cubeShape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
    RigidActorParams cubeParams;
    cubeParams.name = "Cube";
    cubeParams.shape = cubeShape;
    auto* cubeActor = _scene->CreateRigidActor(cubeParams, test::ExpectOK{});

    // Set initial velocity of the rigid cube
    Real3 const linearVelocity = sceneRotation * Real3{1_r, 0_r, -1_r};
    Real3 const angularVelocity = sceneRotation * Real3{0.1_r, 0.2_r, -0.1_r};
    cubeActor->SetVelocity(linearVelocity, angularVelocity, test::ExpectOK{});

    // Set root transform of both actors
    planeActor->SetRootTransform(sceneTransform, test::ExpectOK{});
    cubeActor->SetRootTransform(sceneTransform, test::ExpectOK{});

    // Call SetVelocity(zero) on the static actor — this is the behavior being tested
    planeActor->SetVelocity(Real3{}, Real3{}, test::ExpectOK{});

    // Register contact force query
    cubeActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});

    // Record initial transform
    TransformRT const initialTransform = cubeActor->GetRootTransform();

    // Run simulation
    real maxContactForce = 0_r;
    for (int i = 0; i < kNumSteps; ++i) {
      _scene->Step(kDt);
      Real3 const contactForce = cubeActor->GetContactForceWorld(test::ExpectOK{});
      maxContactForce = Max(maxContactForce, Norm(contactForce));
    }

    // Verify non-zero contact forces occurred
    EXPECT_GT(maxContactForce, 0_r) << "Contact forces should be non-zero";

    // Compute relative transform in local frame
    TransformRT const finalTransform = cubeActor->GetRootTransform();
    TransformRT const relativeTransform = Invert(finalTransform) * initialTransform;

    // Clean up actors for next run
    _scene->DestroyActor(cubeActor);
    _scene->DestroyActor(planeActor);

    return relativeTransform;
  };

  // Run without rotation
  TransformRT const transformA = runSimulation(TransformRT{});

  // Run with 90-degree Y rotation and translation
  Quaternion const rotation90Y = Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, kPI / 2_r);
  Real3 const translation = Real3{5_r, 0_r, 3_r};
  TransformRT const transformB = runSimulation(TransformRT{rotation90Y, translation});

  // Confirm the transforms are the same
  real constexpr kTol = 1e-3_r;
  EXPECT_NEAR_TOL(transformA.GetTranslation(), transformB.GetTranslation(), kTol);
  EXPECT_NEAR_TOL(transformA.GetRotation(), transformB.GetRotation(), kTol);
}

TEST_F(StaticActor, StageSamplingPreservesPivotMotionAndEndpoints) {
  Actor* cube = CreateCube();
  Real3 const pivot = ToReal3(GetPivotLocal(cube));
  Real3 const delta{0.03_r, -0.02_r, 0.01_r};
  real constexpr angle = 0.4_r;
  Quaternion const endRotation = Quaternion::FromAxisAngle(Real3{0_r, 0_r, 1_r}, angle);
  TransformRT const end{endRotation, pivot + delta - endRotation * pivot};
  cube->SetRootTransform(end, test::ExpectOK{});
  _scene->Step(kDt);
  auto const& root = GetRoot(cube);
  TransformRT const start = root.worldFromLocalPrev;

  for (int m = 0; m < static_cast<int>(IntegrationMethod::Count); ++m) {
    auto const params = CreateTimeIntegratorParams(static_cast<IntegrationMethod>(m));
    for (int stage = 0; stage < params.numStages; ++stage) {
      TimeIntegratorState state;
      state.Set(params, stage, kDt);
      auto const a = GetStagePose<TimeStep::StageStart>(state, cube);
      auto const b = GetStagePose<TimeStep::Current>(state, cube);
      EXPECT_NEAR_TOL(
          delta / kDt, (b.TransformPoint(pivot) - a.TransformPoint(pivot)) / state.dtStage, 2e-4_r);
      EXPECT_NEAR_TOL(
          (Real3{0_r, 0_r, angle / kDt}),
          (b.GetRotation() * a.GetRotation().GetConjugate()).ToRotationVector() / state.dtStage,
          2e-4_r);
      EXPECT_EQ(start, root.worldFromLocalPrev);
      EXPECT_EQ(end, root.GetWorldFromLocal());
    }
  }
  TimeIntegratorState midpoint;
  midpoint.Set(CreateTimeIntegratorParams(IntegrationMethod::SymplecticDIRK12), 0, kDt);
  auto const middle = GetStagePose<TimeStep::Current>(midpoint, cube);
  EXPECT_NEAR_TOL(pivot + 0.5_r * delta, middle.TransformPoint(pivot), 1e-6_r);
  EXPECT_NEAR_TOL(
      Quaternion::FromAxisAngle(Real3{0_r, 0_r, 1_r}, 0.5_r * angle), middle.GetRotation(), 1e-6_r);
  TimeIntegratorState quasistatic;
  quasistatic.Set(CreateTimeIntegratorParams(IntegrationMethod::BackwardEuler), 0, kInf);
  EXPECT_EQ(start, GetStagePose<TimeStep::StageStart>(quasistatic, cube));
  EXPECT_EQ(end, GetStagePose<TimeStep::Current>(quasistatic, cube));
}

// A bar turning a quarter turn reaches the cube only at the stage midpoint, so the broad phase
// must cover the stage poses, not only the step endpoints.
TEST_F(StaticActor, BroadPhaseCoversTurningStages) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::SymplecticDIRK12);
  _scene->SetGravity(Real3{});
  Real3 const barSize{2_r, 0.4_r, 0.4_r};
  auto const turnedBar = [&](real angle) {
    return TransformRT{Quaternion::RotationY(angle)} * TransformRT{-0.5_r * barSize};
  };
  Actor* bar = CreateBox(barSize, true, turnedBar(-0.25_r * kPI), ColliderType::Box);
  Actor* cube = CreateCube(false, Real3{0.92_r, -0.25_r, -0.25_r});
  cube->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  _scene->Step(kDt);
  EXPECT_EQ(Real3{}, cube->GetContactForceWorld(test::ExpectOK{}));

  bar->SetRootTransform(turnedBar(0.25_r * kPI), test::ExpectOK{});
  _scene->Step(kDt);
  EXPECT_GT(Norm(cube->GetContactForceWorld(test::ExpectOK{})), 0_r);
}

TEST_F(StaticActor, MovingContactMatchesStationaryFrameAcrossIntegrators) {
  enum class Motion { Translation, Rotation, Conveyor };
  auto run = [&](IntegrationMethod method, bool explicitNormals, Motion motion, bool moving) {
    auto solver = _scene->GetSolverParams();
    solver.integrationMethod = method;
    solver.experimentalEval.explicitNormals = explicitNormals;
    solver.nonLinearSolver.maxIter = 20;
    _scene->SetSolverParams(solver, test::ExpectOK{});
    ContactParams contact;
    contact.coulombFrictionCoefficient = 1_r;
    contact.frictionFalloffVel = 1e-3_r;
    Real3 const plateSize{1_r, 0.1_r, 1_r};
    TransformRT const plateStart{Real3{-0.5_r, -0.1_r, -0.5_r}};
    Real3 const pivot{0_r, -0.05_r, 0_r};
    Real3 const velocity = !moving || motion == Motion::Rotation
        ? Real3{}
        : (motion == Motion::Translation ? Real3{0.3_r, 0.05_r, -0.2_r}
                                         : Real3{0.3_r, 0_r, -0.2_r});
    Real3 const omega = moving && motion == Motion::Rotation ? Real3{0_r, 0.25_r, 0_r} : Real3{};
    auto const surfaceFrame = [&](real time) {
      return TransformRT{time * velocity} * TransformRT{pivot} *
          TransformRT{Quaternion::FromRotationVector(time * omega)} * TransformRT{-pivot} *
          plateStart;
    };
    Actor* plate = CreateBox(plateSize, true, plateStart, ColliderType::Box, contact);
    Actor* cube = CreateBox(
        Real3{0.2_r, 0.2_r, 0.2_r},
        false,
        TransformRT{Real3{-0.3_r, 0_r, -0.1_r}},
        ColliderType::Box,
        contact);
    Real3 const com = cube->GetCenterOfMassTransform(test::ExpectOK{}).GetTranslation();
    cube->SetVelocity(velocity + Cross(omega, com - pivot), omega, test::ExpectOK{});
    cube->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
    int constexpr numSteps = 12;
    real maxContactForce = 0_r;
    for (int step = 1; step <= numSteps; ++step) {
      if (moving) {
        if (motion == Motion::Conveyor) {
          plate->SetVelocity(velocity, Real3{}, test::ExpectOK{});
        } else {
          plate->SetRootTransform(surfaceFrame(step * kDt), test::ExpectOK{});
        }
      }
      _scene->Step(kDt);
      maxContactForce = Max(maxContactForce, Norm(cube->GetContactForceWorld(test::ExpectOK{})));
    }
    EXPECT_GT(maxContactForce, 0_r);
    TransformRT const result = Invert(surfaceFrame(numSteps * kDt)) * cube->GetRootTransform();
    _scene->DestroyActor(cube);
    _scene->DestroyActor(plate);
    return result;
  };
  for (int m = 0; m < static_cast<int>(IntegrationMethod::Count); ++m) {
    for (bool const explicitNormals : {false, true}) {
      for (Motion const motion : {Motion::Translation, Motion::Rotation, Motion::Conveyor}) {
        auto const method = static_cast<IntegrationMethod>(m);
        ExpectNearTransform(
            run(method, explicitNormals, motion, false),
            run(method, explicitNormals, motion, true),
            1e-4_r);
      }
    }
  }
}

class StaticActorParallel : public StaticActor {
 protected:
  StaticActorParallel() {
    _numWorkerThreads = 2;
  }
};

TEST_IF_F(
    MOCHI_HAS_THREADS,
    StaticActorParallel,
    SharedColliderWithDifferentIslandHistoriesMatchesParallelSolve) {
  auto solver = _scene->GetSolverParams();
  solver.integrationMethod = IntegrationMethod::BDF3;
  _scene->SetSolverParams(solver, test::ExpectOK{});
  auto shape = _mochiContext->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, test::ExpectOK{});
  MOCHI_DEFER(_mochiContext->ReleaseShape(shape));
  RigidActorParams params;
  params.isStatic = true;
  params.shape = shape;
  Actor* plane = _scene->CreateRigidActor(params, test::ExpectOK{});
  Actor* oldCube = CreateCube(false);
  for (int step = 0; step < 3; ++step) {
    _scene->Step(kDt);
  }
  Actor* newCube = CreateCube(false, Real3{4_r, 0_r, 0_r});
  StateHandle const initial = _scene->CaptureState(test::ExpectOK{});
  bool const wasSingleThreaded = _mochiContext->IsSingleThreaded();
  MOCHI_DEFER(_mochiContext->SetIsSingleThreaded(wasSingleThreaded));
  MOCHI_DEFER(_scene->ReleaseState(initial));
  auto run = [&](bool singleThreaded) {
    _scene->RestoreState(initial, false, test::ExpectOK{});
    _mochiContext->SetIsSingleThreaded(singleThreaded);
    EXPECT_EQ(singleThreaded, _mochiContext->IsSingleThreaded());
    plane->SetRootTransform(TransformRT{Real3{0.02_r, 0_r, 0.01_r}}, test::ExpectOK{});
    _scene->Step(kDt);
    auto const& reg = GetRegistry();
    ecs::Entity const a = GetEntity(oldCube);
    ecs::Entity const b = GetEntity(newCube);
    EXPECT_NE(
        reg.get<CIslandMemberInfo const>(a).island, reg.get<CIslandMemberInfo const>(b).island);
    EXPECT_EQ(3, reg.get<CTimeIntegratorState const>(a).numSteps);
    EXPECT_EQ(1, reg.get<CTimeIntegratorState const>(b).numSteps);
    return std::array{oldCube->GetRootTransform(), newCube->GetRootTransform()};
  };
  auto const serial = run(true);
  auto const parallel = run(false);
  for (int actor = 0; actor < 2; ++actor) {
    ExpectNearTransform(serial[actor], parallel[actor], 1e-6_r);
  }
}

TEST_F(StaticActor, SweptBoundsCoverRotationAndStageExtrapolation) {
  Actor* cube = CreateCube();
  auto const& reg = GetRegistry();
  ecs::Entity const e = GetEntity(cube);
  auto const& bounds = reg.get<CBoundingVolume const>(e);
  auto const& motion = reg.get<CStaticPrescribedMotion const>(e);
  auto const& contact = reg.get<CContactParams const>(e);
  for (real const angle : {0_r, 0.1_r, 0.8_r, 2.8_r}) {
    cube->SetRootTransform(
        TransformRT{Quaternion::FromAxisAngle(Real3{0_r, 0_r, 1_r}, angle), Real3{1_r, 0_r, 0_r}},
        test::ExpectOK{});
    _scene->Step(kDt);
    auto const& root = GetRoot(cube);
    auto const method = IntegrationMethod::DIRK23;
    auto const params = CreateTimeIntegratorParams(method);
    Aabb const swept =
        GetStaticColliderStepBounds(root, bounds, contact, &motion, params.StageFractionRange());
    if (angle == 0.1_r) {
      EXPECT_LT(swept.GetSize()[2], 2_r * GetBoundingSphere(bounds.localShape).radius);
    }
    for (Real2 const range : {params.StageFractionRange(), Real2{-2_r, 3_r}}) {
      Aabb const sweep = GetStaticColliderStepBounds(root, bounds, contact, &motion, range);
      for (int i = 0; i <= 32; ++i) {
        real const fraction = range[0] + (range[1] - range[0]) * (i / 32_r);
        auto const pose = SampleStaticColliderTransform(root, motion, fraction);
        Aabb const sample = GetAabb(TransformShape(pose, bounds.localShape));
        for (int axis = 0; axis < 3; ++axis) {
          EXPECT_LE(sweep.GetMin()[axis], sample.GetMin()[axis]);
          EXPECT_GE(sweep.GetMax()[axis], sample.GetMax()[axis]);
        }
      }
    }
    for (int stage = 0; stage < params.numStages; ++stage) {
      TimeIntegratorState state;
      state.Set(params, stage, kDt);
      for (auto const& pose :
           {GetStagePose<TimeStep::StageStart>(state, cube),
            GetStagePose<TimeStep::Current>(state, cube)}) {
        Aabb const sample = GetAabb(TransformShape(pose, bounds.localShape));
        for (int axis = 0; axis < 3; ++axis) {
          EXPECT_LE(swept.GetMin()[axis], sample.GetMin()[axis]);
          EXPECT_GE(swept.GetMax()[axis], sample.GetMax()[axis]);
        }
      }
    }
  }
}

TEST_F(StaticActor, TurningPlanePreservesHalfSpaceBounds) {
  auto const shape = _mochiContext->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, test::ExpectOK{});
  MOCHI_DEFER(_mochiContext->ReleaseShape(shape));
  RigidActorParams params;
  params.isStatic = true;
  params.shape = shape;
  Actor* plane = _scene->CreateRigidActor(params, test::ExpectOK{});
  plane->SetRootTransform(TransformRT{Quaternion::RotationY(0.8_r)}, test::ExpectOK{});
  auto const& reg = GetRegistry();
  ecs::Entity const e = GetEntity(plane);
  auto const& root = GetRoot(plane);
  auto const& bounds = reg.get<CBoundingVolume const>(e);
  auto const& motion = reg.get<CStaticPrescribedMotion const>(e);
  auto const& contact = reg.get<CContactParams const>(e);
  Aabb const expected = ExpandColliderBoundsForContact(
      GetAabb(TransformShape(root.GetWorldFromLocal(), bounds.localShape)),
      contact,
      GetRoundingPadding(root.GetWorldFromLocal()));
  auto const range = CreateTimeIntegratorParams(IntegrationMethod::DIRK23).StageFractionRange();
  Aabb const sweep = GetStaticColliderStepBounds(root, bounds, contact, &motion, range);
  EXPECT_EQ(expected.GetMin(), sweep.GetMin());
  EXPECT_EQ(expected.GetMax(), sweep.GetMax());
  Aabb const fullTurn =
      GetStaticColliderStepBounds(root, bounds, contact, &motion, Real2{-5_r, 5_r});
  EXPECT_EQ(expected.GetMin(), fullTurn.GetMin());
  EXPECT_EQ(expected.GetMax(), fullTurn.GetMax());
}

TEST_F(StaticActor, SweptBoundsStayTightAndFailOpenForOverflow) {
  CRootTransform root{TransformRT{}};
  root.SetPreciseWorldFromLocal(
      ToPreciseTransformRT(TransformRT{Quaternion::RotationZ(0.5_r * kPI), Real3{1_r, 0_r, 0_r}}));
  CStaticPrescribedMotion motion;
  ContactParams contact;
  CBoundingVolume const sphere{Sphere{Real3{}, 0.5_r}};
  Aabb const expected = ExpandColliderBoundsForContact(
      EncloseShapes(
          GetAabb(TransformShape(root.worldFromLocalPrev, sphere.localShape)),
          GetAabb(TransformShape(root.GetWorldFromLocal(), sphere.localShape))),
      contact,
      GetRoundingPadding(root.GetWorldFromLocal()));
  Aabb const sphereSweep =
      GetStaticColliderStepBounds(root, sphere, contact, &motion, Real2{0_r, 1_r});
  EXPECT_EQ(expected.GetMin(), sphereSweep.GetMin());
  EXPECT_EQ(expected.GetMax(), sphereSweep.GetMax());

  real const extent = 4_r * Sqrt(std::numeric_limits<real>::max());
  CBoundingVolume const largeBox{
      Aabb{Real3{-extent, -extent, -extent}, Real3{extent, extent, extent}}};
  ASSERT_FALSE(IsFinite(GetBoundingSphere(largeBox.localShape).radius));
  Aabb const largeSweep =
      GetStaticColliderStepBounds(root, largeBox, contact, &motion, Real2{0_r, 1_r});
  EXPECT_EQ((Real3{-kInf, -kInf, -kInf}), largeSweep.GetMin());
  EXPECT_EQ((Real3{kInf, kInf, kInf}), largeSweep.GetMax());
}

// Without contact padding, the step bounds contain the box's initial corners computed in double,
// whether its root stays at y = -2^20 m or moves to the origin. The box starts centered at
// y = -2^21 m, where the float spacing is twice that at its root.
TEST_F(StaticActor, StepBoundsContainFarGeometry) {
  ContactParams noPadding;
  noPadding.penaltyThresholdDefault = 0_r;
  TransformRT const farPose{Real3{0_r, -1048576_r, 0_r}};
  CRootTransform root{farPose};
  CBoundingVolume const box{Obb{farPose, Real3{0.125_r, 0.125_r, 0.125_r}}};

  Aabb const local = GetAabb(box.localShape);

  for (TransformRT const& end : {TransformRT{}, farPose}) {
    root.SetPreciseWorldFromLocal(ToPreciseTransformRT(end));
    Aabb const bounds = GetStaticColliderStepBounds(
        root, box, noPadding, /*motion=*/nullptr, /*stageFractionRange=*/Real2{0_r, 1_r});
    for (int axis = 0; axis < 3; ++axis) {
      double const translation = farPose.GetTranslation()[axis];
      EXPECT_LE(bounds.GetMin()[axis], translation + local.GetMin()[axis]);
      EXPECT_GE(bounds.GetMax()[axis], translation + local.GetMax()[axis]);
    }
  }
}

TEST_F(StaticActor, SweptPlaneBoundsDoNotHideIntermediateTilt) {
  real const tilt = 7_r * std::numeric_limits<real>::epsilon();
  CBoundingVolume const plane{Plane{Normalize(Real3{tilt, 1_r, tilt}), 0_r}};
  CRootTransform root{TransformRT{}};
  root.SetPreciseWorldFromLocal(
      ToPreciseTransformRT(TransformRT{Quaternion::RotationY(0.5_r * kPI)}));
  CStaticPrescribedMotion motion;
  ContactParams contact;
  EXPECT_TRUE(
      IsFinite(GetAabb(TransformShape(root.worldFromLocalPrev, plane.localShape)).GetMax()[1]));
  EXPECT_TRUE(
      IsFinite(GetAabb(TransformShape(root.GetWorldFromLocal(), plane.localShape)).GetMax()[1]));
  auto const midpoint = SampleStaticColliderTransform(root, motion, 0.5_r);
  EXPECT_EQ(kInf, GetAabb(TransformShape(midpoint, plane.localShape)).GetMax()[1]);
  Aabb const sweep = GetStaticColliderStepBounds(root, plane, contact, &motion, Real2{0_r, 1_r});
  EXPECT_EQ((Real3{-kInf, -kInf, -kInf}), sweep.GetMin());
  EXPECT_EQ((Real3{kInf, kInf, kInf}), sweep.GetMax());
}

namespace {
class RigidActorParamsTest : public test::MochiSceneTestBase {};
} // namespace

TEST_F(RigidActorParamsTest, DynamicRigidActorRequiresAMesh) {
  // Create a static sphere actor
  RigidActorParams params;
  params.name = "sphere";
  params.isStatic = true;
  params.mass = 1_r;
  params.centerOfMass = Real3{};
  params.momentOfInertia = Real6{0.4_r, 0_r, 0_r, 0.4_r, 0_r, 0.4_r};
  params.shape =
      _mochiContext->CreateSphereShape(/*center*/ Real3{}, /*radius*/ 1_r, test::ExpectOK{});
  auto* actor = _scene->CreateRigidActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  _scene->DestroyActor(actor);
  actor = nullptr;

  // Change only "isStatic". Fail because a dynamic actor requires a mesh.
  params.isStatic = false;
  ASSERT_EQ(nullptr, _scene->CreateRigidActor(params, test::ExpectNotOK{}));
}

TEST_F(RigidActorParamsTest, SphereColliderBoundsCoverItsMesh) {
  // An octahedron is close to a ball, unless it's stretched. With two short tips, neither its
  // collider nor its tightest sphere contains the other.
  std::array<Real3, 6> const nodes = {
      Real3{1_r, 0_r, 0_r},
      Real3{-1_r, 0_r, 0_r},
      Real3{0_r, 1_r, 0_r},
      Real3{0_r, -0.375_r, 0_r},
      Real3{0_r, 0_r, 1_r},
      Real3{0_r, 0_r, -0.375_r}};
  std::array<Int3, 8> const triangles = {
      Int3{0, 2, 4},
      Int3{2, 1, 4},
      Int3{1, 3, 4},
      Int3{3, 0, 4},
      Int3{2, 0, 5},
      Int3{1, 2, 5},
      Int3{3, 1, 5},
      Int3{0, 3, 5}};
  for (bool const isBall : {true, false}) {
    Real3 const scale = isBall ? Real3{1_r, 1_r, 1_r} : Real3{3_r, 2_r, 1_r};
    std::array<Real3, 6> scaledNodes = nodes;
    for (Real3& node : scaledNodes) {
      node = node * scale;
    }
    ShapeHandle const shape = _mochiContext->CreateTriMeshShape(
        Flatten(MakeSpan(scaledNodes)), Flatten(MakeSpan(triangles)), test::ExpectOK{});
    Actor* const actor = _scene->CreateRigidActor(
        {.shape = shape, .colliderType = ColliderType::Sphere, .isStatic = true}, test::ExpectOK{});
    ecs::Entity const e = GetEntity(actor);
    AnyShape const& bounds = GetRegistry().get<CBoundingVolume const>(e).localShape;
    Sphere const& collider = GetRegistry().get<CSphereCollider const>(e).shape;
    EXPECT_EQ(isBall, std::holds_alternative<Sphere>(bounds));
    if (isBall) {
      EXPECT_NEAR_EQ(
          std::get<Sphere>(bounds).radius,
          EncloseShapes(std::get<Sphere>(bounds), collider).radius);
    }
    for (Real3 const& node : scaledNodes) {
      EXPECT_TRUE(HasOverlap(bounds, Sphere{node, 0_r}));
    }
  }
}

TEST_F(RigidActorParamsTest, InvalidParams) {
  auto [coordinates, connectivity] = test::CreateMinimalTriMeshUnitCube();
  auto shape = _mochiContext->CreateTriMeshShape(
      Flatten(MakeConstSpan(coordinates)), Flatten(MakeConstSpan(connectivity)), test::ExpectOK{});

  // Create a valid actor
  RigidActorParams params;
  params.name = "box";
  params.isStatic = false;
  params.shape = shape;
  auto* actor = _scene->CreateRigidActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  _scene->DestroyActor(actor);

  // Invalid ColliderTypes
  for (auto colliderType : {static_cast<ColliderType>(-1), ColliderType::Count}) {
    auto params2 = params;
    params2.colliderType = colliderType;
    ASSERT_EQ(nullptr, _scene->CreateRigidActor(params2, test::ExpectNotOK{}));
  }

  // Invalid ActorBoundaryElementType
  for (auto boundaryElementType :
       {static_cast<ActorBoundaryElementType>(-1), ActorBoundaryElementType::Count}) {
    auto params2 = params;
    params2.boundaryElementType = boundaryElementType;
    ASSERT_EQ(nullptr, _scene->CreateRigidActor(params2, test::ExpectNotOK{}));
  }

  // Invalid BoundarySubsamplingStrategy
  for (auto boundarySubsamplingStrategy :
       {static_cast<BoundarySubsamplingStrategy>(-1), BoundarySubsamplingStrategy::Count}) {
    auto params2 = params;
    params2.boundarySubsampling.emplace();
    params2.boundarySubsampling->strategy = boundarySubsamplingStrategy;
    ASSERT_EQ(nullptr, _scene->CreateRigidActor(params2, test::ExpectNotOK{}));
  }

  // Mesh with a zero-area triangle
  connectivity.emplace_back(0, 0, 1);
  params.shape = _mochiContext->CreateTriMeshShape(
      Flatten(MakeConstSpan(coordinates)), Flatten(MakeConstSpan(connectivity)), test::ExpectOK{});
  ASSERT_EQ(nullptr, _scene->CreateRigidActor(params, test::ExpectNotOK{}));
}

// The active samples of a subsampled rigid actor integrate its whole surface, as all its samples do
// without subsampling. The contact samples view draws only them.
TEST_F(RigidActorParamsTest, SubsampledSamplesIntegrateSurface) {
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  params.boundarySubsampling = BoundarySubsamplingParams{.subsamplingDensity = 0.25_r};
  Actor* actor = _scene->CreateRigidActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto const& samples =
      GetRegistry().get<CContactSamples<TimeStep::Current> const>(GetEntity(actor));
  auto const weights = GetContactSampleWeights(GetRegistry(), GetEntity(actor));
  real activeMeasure = 0_r;
  for (int const sample : samples.activeIndices) {
    activeMeasure += weights[sample];
  }
  real constexpr kCubeArea = 6_r;
  EXPECT_NEAR(kCubeArea, activeMeasure, 1e-5_r * kCubeArea);

  auto const& geometry = GetRegistry().get<CCollidingGeometry const>(GetEntity(actor));
  EXPECT_NEAR_EQ(kReal3Ones, geometry.referenceSize);
  EXPECT_NEAR_EQ(kCubeArea, geometry.referenceArea);

#if MOCHI_ASSERT_VERBOSE_ENABLED
  // Contact detection never visits the other samples, whose weights are NaN.
  for (int sample = 0; sample < isize(weights); ++sample) {
    if (!Contains(samples.activeIndices, sample)) {
      EXPECT_TRUE(std::isnan(weights[sample]));
    }
  }
#endif

  auto& debugDraw = _scene->GetDebugDraw();
  debugDraw.Enable(true);
  debugDraw.EnableFeature(debugDraw.FindFeature("Actor Contact Samples"), true);
  _scene->UpdateQueries(test::ExpectOK{});
  auto const spheres = debugDraw.GatherData().spheres.positions;
  auto const& active = ecs::Get<CActiveBoundaryFaces const>(GetRegistry(), GetEntity(actor));
  int const numQuads = active.NumQuadPerFace();
  ASSERT_EQ(isize(active.ViewIndices()) * numQuads, isize(spheres));
  int sample = 0;
  for (int face : active.ViewIndices()) {
    for (int q = 0; q < numQuads; ++q) {
      EXPECT_NEAR_EQ(
          actor->GetRootTransform().TransformPoint(samples.positions[face * numQuads + q]),
          spheres[sample++]);
    }
  }
}

namespace {
class RigidScene : public test::MochiContextTestBase {};
class RigidStateOrigin : public test::MochiSceneTestBase {};
} // namespace

// Actors created concurrently in different scenes share the contact samples of their shape and
// element type, except for a subsampled actor's active samples, weights and sphere tree. The actors
// keep the shape, and so the samples, alive after its handle is released.
TEST_IF_F(MOCHI_HAS_THREADS, RigidScene, ActorsShareContactSamplesOfShape) {
  auto const [coordinates, connectivity] = test::CreateMinimalTriMeshUnitCube();
  std::array const shapes{
      test::CreateUnitCubeTetMeshShape(_mochiContext),
      _mochiContext->CreateTriMeshShape(
          Flatten(MakeConstSpan(coordinates)),
          Flatten(MakeConstSpan(connectivity)),
          test::ExpectOK{})};
  std::array constexpr kElementTypes{
      std::pair{ActorBoundaryElementType::P1Q1, 1}, std::pair{ActorBoundaryElementType::P1Q3, 3}};
  int constexpr kNumActors = 4;
  int constexpr kSubsampledActor = kNumActors - 1;

  for (ShapeHandle const& shape : shapes) {
    std::array<std::array<ContactSamples const*, kNumActors>, kElementTypes.size()> samples{};
    for (int type = 0; type < isize(kElementTypes); ++type) {
      ActorBoundaryElementType const elementType = kElementTypes[type].first;
      int const numQuads = kElementTypes[type].second;
      auto& typeSamples = samples[type];
      std::array<Span<real const>, kNumActors> weights{};
      std::array<std::thread, kNumActors> threads;
      for (int i = 0; i < kNumActors; ++i) {
        threads[i] = std::thread([&, i] {
          _mochiContext->BindThisThread();
          MOCHI_DEFER(_mochiContext->UnbindThisThread());
          Scene* const scene = _mochiContext->CreateScene("Scene");
          RigidActorParams params;
          params.shape = shape;
          params.boundaryElementType = elementType;
          params.colliderType = ColliderType::None; // A pending SDF would keep the shape alive too
          if (i == kSubsampledActor) {
            params.boundarySubsampling = BoundarySubsamplingParams{.subsamplingDensity = 0.5_r};
          }
          Actor* const actor = scene->CreateRigidActor(params, test::ExpectOK{});
          auto const& reg = test::GetRegistry(scene);
          ecs::Entity const e = GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
          typeSamples[i] = &ecs::Get<CContactSamples<TimeStep::Current> const>(reg, e);
          weights[i] = GetContactSampleWeights(reg, e);
        });
      }
      for (std::thread& thread : threads) {
        thread.join();
      }

      EXPECT_EQ(12 * numQuads, isize(typeSamples[0]->positions));
      EXPECT_NEAR(6_r, std::accumulate(weights[0].begin(), weights[0].end(), 0_r), 1e-5_r);
      for (int i = 1; i < kNumActors; ++i) {
        bool const isSubsampled = i == kSubsampledActor;
        EXPECT_EQ(typeSamples[0]->positions.data(), typeSamples[i]->positions.data());
        EXPECT_EQ(typeSamples[0]->normals.data(), typeSamples[i]->normals.data());
        EXPECT_EQ(isSubsampled, typeSamples[0]->bsh != typeSamples[i]->bsh);
        EXPECT_EQ(isSubsampled, weights[0].data() != weights[i].data());
      }
    }

    _mochiContext->ReleaseShape(shape);
    for (auto const& typeSamples : samples) {
      for (ContactSamples const* const actorSamples : typeSamples) {
        bool const isSubsampled = actorSamples == typeSamples[kSubsampledActor];
        EXPECT_EQ(
            isSubsampled ? isize(actorSamples->activePositions) : isize(actorSamples->positions),
            actorSamples->bsh->GetNumSamples());
        EXPECT_TRUE(IsFinite(Flatten(actorSamples->positions)));
        ASSERT_EQ(actorSamples->positions.size(), actorSamples->normals.size());
        for (Real3 const& normal : actorSamples->normals) {
          EXPECT_NEAR_EQ(1_r, Norm(normal));
        }
      }
    }
  }
}

// A stack of cubes dropped on a static box, with a cube hanging from a joint on the top one, moves
// the same when translated far from the origin. The offsets and the scene's positions are dyadic,
// so the translated scene is authored exactly in float.
TEST_F(RigidScene, CubeStackIsOffsetInvariant) {
  // Returns the dynamic actors' final centers of mass relative to `offset`, formed in double from
  // their states (the float getters would round them at the world scale).
  auto run = [&](Real3 const& offset) {
    Scene* const scene = _mochiContext->CreateScene("CubeStack");
    MOCHI_DEFER(_mochiContext->DestroyScene(scene));

    // Solve tighter than by default, so that the runs differ by rounding, not by where Newton
    // stops.
    SolverParams solverParams = scene->GetSolverParams();
    solverParams.nonLinearSolver.absTol = 1e-4_r;
    solverParams.nonLinearSolver.maxIter = 20;
    scene->SetSolverParams(solverParams, test::ExpectOK{});

    // Rest thresholds grow with the distance from the origin (see
    // SleepParamsInternal::roundingNoiseSteps), so the far scenes would fall asleep sooner.
    scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});

    auto createCube = [&](Real3 const& size, Real3 const& corner, bool isStatic = false) {
      RigidActorParams params;
      params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext, size);
      params.worldFromLocal = TransformRT{offset + corner};
      params.colliderType = ColliderType::Box;
      params.isStatic = isStatic;
      return scene->CreateRigidActor(params, test::ExpectOK{});
    };

    createCube({4_r, 1_r, 4_r}, {-2_r, -1_r, -2_r}, /*isStatic=*/true);
    std::array const actors{
        createCube({1_r, 1_r, 1_r}, {-0.5_r, 0.0625_r, -0.5_r}),
        createCube({0.5_r, 0.5_r, 0.5_r}, {-0.25_r, 1.125_r, -0.25_r}),
        createCube({0.25_r, 0.25_r, 0.25_r}, {0.625_r, 1.25_r, -0.125_r})};
    RigidSphericalJointConstraintParams joint;
    joint.actorA = actors[1]->GetHandle();
    joint.actorB = actors[2]->GetHandle();
    joint.localPosA = {1_r, 0.5_r, 0.25_r};
    joint.localPosB = {0.125_r, 0.375_r, 0.125_r};
    scene->CreateRigidSphericalJointConstraint(joint, test::ExpectOK{});

    for (int i = 0; i < 50; ++i) {
      scene->Step(0.02);
    }

    ecs::Registry const& reg = test::GetRegistry(scene);
    DynamicArray<Double3> coms;
    for (Actor const* actor : actors) {
      ecs::Entity const e = GetEntity(reg, actor->GetHandle(), test::ExpectOK{});
      coms.push_back(
          rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation -
          StaticCast<Double3>(offset));
    }
    return coms;
  };

  DynamicArray<Double3> const expectedComs = run(/*offset=*/{});
  // The bottom two cubes settle 6 and 12 cm below where they start, which rules out all steps
  // rolling back.
  EXPECT_NEAR(expectedComs[0][1], 0.5, 1e-2);
  EXPECT_NEAR(expectedComs[1][1], 1.25, 1e-2);
  for (Real3 const& offset : {Real3{1024_r, 0_r, -1024_r}, Real3{65536_r, 0_r, 65536_r}}) {
    DynamicArray<Double3> const coms = run(offset);
    // The runs round differently, by float ulps of the 1 m scene (1.2e-7 m) accumulated over the
    // steps.
    for (int i = 0; i < isize(coms); ++i) {
      EXPECT_NEAR_TOL(expectedComs[i], coms[i], 1e-5);
    }
  }
}

// A rigid joint between a link and a standalone actor acts the same in either actor order. The
// actor's center of mass is at x = 80.5 + 2^-19 m. A float world position would lose the 2^-19 m: a
// spherical joint at their shared point would pull the bodies together with 2 N, and a prismatic
// joint along x, limited to 2^-19 m either way, would not engage when the actor's center of mass
// moves to 80.5 - 2^-19 m.
TEST_F(RigidScene, LinkJointActsTheSameInEitherOrder) {
  real constexpr kDelta = 1_r / 524288;
  ShapeHandle const linkCube = test::CreateUnitCubeTetMeshShape(_mochiContext);
  ShapeHandle const actorCube =
      test::CreateUnitCubeTetMeshShape(_mochiContext, Real3{1_r + 2_r * kDelta, 1_r, 1_r});
  TransformRT const worldFromRoot{Real3{80_r, 0_r, 0_r}};

  for (bool const prismatic : {false, true}) {
    std::array<real, 2> forces{};
    for (bool const linkFirst : {false, true}) {
      Scene* const scene = _mochiContext->CreateScene("LinkJoint");
      MOCHI_DEFER(_mochiContext->DestroyScene(scene));
      scene->SetGravity(Real3{});

      ArticulatedActorParams tree;
      tree.worldFromRoot = worldFromRoot;
      tree.joints = {{.type = ArticulatedJointType::Free}};
      tree.links = {{.parentLink = -1, .shape = linkCube, .colliderType = ColliderType::None}};
      ActorHandle const link = scene->CreateArticulatedActor(tree, test::ExpectOK{})
                                   ->GetNestedLinkActors(test::ExpectOK{})[0];

      RigidActorParams params;
      params.shape = actorCube;
      params.worldFromLocal = worldFromRoot;
      params.colliderType = ColliderType::None;
      ActorHandle const actor = scene->CreateRigidActor(params, test::ExpectOK{})->GetHandle();

      Constraint* constraint = nullptr;
      if (prismatic) {
        RigidPrismaticJointConstraintParams joint;
        joint.actorA = linkFirst ? link : actor;
        joint.actorB = linkFirst ? actor : link;
        joint.freeAxis = kReal3XAxis;
        joint.min = -kDelta;
        joint.max = kDelta;
        constraint = scene->CreateRigidPrismaticJointConstraint(joint, test::ExpectOK{});
        ecs::Registry& reg = test::GetRegistry(scene);
        auto& state =
            reg.get<CRigidState<TimeStep::Current>>(GetEntity(reg, actor, test::ExpectOK{})).value;
        state.SetTranslation(state.GetTranslation() - Real3{2_r * kDelta, 0_r, 0_r});
      } else {
        // The bodies share their local frame, so the joint has the same local position on both.
        RigidSphericalJointConstraintParams joint;
        joint.actorA = linkFirst ? link : actor;
        joint.actorB = linkFirst ? actor : link;
        joint.localPosA = Real3{0.5_r, 0.5_r, 0.5_r};
        joint.localPosB = joint.localPosA;
        constraint = scene->CreateRigidSphericalJointConstraint(joint, test::ExpectOK{});
      }

      constraint->RegisterQuery(QueryType::ConstraintForce, test::ExpectOK{});
      scene->Step(0.01);
      forces[linkFirst] = Norm(Unflatten<Real3 const>(constraint->GetForce(test::ExpectOK{}))[0]);
      if (prismatic) {
        EXPECT_GT(forces[linkFirst], 1_r);
      } else {
        EXPECT_LT(forces[linkFirst], 1e-3_r);
      }
    }

    EXPECT_NEAR(forces[0], forces[1], 1e-3_r);
  }
}

// A frictionless box that lands on a sliding link, or on a static box, and slides across it ends
// with the same angular velocity when translated far from the origin: sync and async contact take
// the box's torque about its unrounded center of mass, which the box's world position would round
// at the world scale.
TEST_F(RigidScene, SlidingBoxIsOffsetInvariant) {
  // Returns the box's final angular velocity.
  auto run = [&](Real3 const& offset, bool staticGround) {
    Scene* const scene = _mochiContext->CreateScene("BoxOnLink");
    MOCHI_DEFER(_mochiContext->DestroyScene(scene));
    Actor* const box = test::AddBoxOnFrictionlessGround(
        scene, offset, /*height=*/0.375_r + 1_r / 128, staticGround);

    for (int i = 0; i < 30; ++i) {
      scene->Step(0.01);
    }

    // The box rests on the top face, its center of mass 1/16 m above it, and keeps sliding.
    EXPECT_NEAR(
        box->GetCenterOfMassTransform(test::ExpectOK{}).GetTranslation()[1], 0.4375_r, 1e-3_r);
    EXPECT_NEAR_TOL(box->GetLinearVelocity(test::ExpectOK{}), (Real3{0.3_r, 0_r, 0.2_r}), 1e-3_r);
    return box->GetAngularVelocity(test::ExpectOK{});
  };

  for (bool const staticGround : {false, true}) {
    Real3 const expected = run(/*offset=*/{}, staticGround);
    for (Real3 const& offset : {Real3{1024_r, 0_r, -1024_r}, Real3{65536_r, 0_r, 65536_r}}) {
      EXPECT_NEAR_TOL(expected, run(offset, staticGround), 1e-5_r);
    }
  }
}

// Far from the origin, a dynamic rigid actor keeps its center of mass in double, not rounded at the
// world scale: when it is created, when its center-of-mass transform is set or read, when its local
// center of mass changes, and when a boundary condition holds it. Neither is it rounded at its
// distance from the actor's root.
TEST_F(RigidStateOrigin, FarActorKeepsCenterOfMassInDouble) {
  ecs::Registry const& reg = GetRegistry();

  // This rotation takes (x, y, z) to (z, x, y). Rotating this center of mass in float would round
  // its Z component at the size of X.
  {
    TransformRT const turned{Quaternion{0.5_r, 0.5_r, 0.5_r, 0.5_r}};
    real constexpr kComZ = 0x1.99999ap-4_r; // About 0.1, and exact in float and double.
    RigidActorParams params;
    params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
    params.worldFromLocal = turned;
    Actor* const actor = _scene->CreateRigidActor(params, test::ExpectOK{});
    MOCHI_DEFER(_scene->DestroyActor(actor));
    ecs::Entity const e = GetEntity(actor);
    actor->SetInertiaProperties(
        1_r, Real3{3_r, 0_r, kComZ}, Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r}, test::ExpectOK{});
    EXPECT_NEAR_TOL(
        (Double3{kComZ, 3.0, 0.0}),
        rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation,
        1e-12);

    actor->SetCenterOfMassTransform(
        TransformRT{turned.GetRotation(), Real3{1_r, 2_r, 3_r}}, test::ExpectOK{});
    EXPECT_NEAR_TOL(
        (Double3{1.0 - kComZ, -1.0, 3.0}),
        reg.get<CRootTransform const>(e).GetPreciseWorldFromLocal().translation,
        1e-12);
  }

  // Float represents the root translation, but not the center of mass, which the box's local center
  // of mass (0.15, 0.25, 0.35) puts between float values.
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext, Real3{0.3_r, 0.5_r, 0.7_r});
  params.worldFromLocal = TransformRT{
      Quaternion::FromRotationVector(Real3{0.3_r, -0.2_r, 0.1_r}),
      Real3{65536.25_r, -65536.5_r, 65536.75_r}};
  Actor* const box = _scene->CreateRigidActor(params, test::ExpectOK{});
  ecs::Entity const e = GetEntity(box);
  Real3 const comOffset = ToReal3(
      params.worldFromLocal.GetRotation() *
      reg.get<CRigidBodyInertia const>(e).GetCenterOfMassLocal());
  auto const pose = rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e);
  EXPECT_EQ(params.worldFromLocal.GetRotation(), pose.rotation);
  EXPECT_NEAR_TOL(
      StaticCast<Double3>(params.worldFromLocal.GetTranslation()) + StaticCast<Double3>(comOffset),
      pose.translation,
      1e-6);
  TransformRT const state = reg.get<CRigidState<TimeStep::Current> const>(e).value;
  EXPECT_EQ(state, reg.get<CRigidState<TimeStep::Previous> const>(e).value);
  EXPECT_EQ(state, reg.get<CRigidState<TimeStep::StageStart> const>(e).value);

  TransformRT const worldFromCom{Real3{65536.25_r, 65536.5_r, -65536.75_r}};
  box->SetCenterOfMassTransform(worldFromCom, test::ExpectOK{});
  EXPECT_EQ(
      StaticCast<Double3>(worldFromCom.GetTranslation()),
      rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation);
  EXPECT_EQ(worldFromCom, box->GetCenterOfMassTransform(test::ExpectOK{}));

  // Steps of BDF3, which keeps the poses of its last three steps, move the root translation between
  // float values. Setting the same root directly moves the state origin to the center of mass, and
  // re-expresses that history at the same world positions. The inertia setter then moves the state
  // origin to the new center of mass, which it keeps in double, and clears the pose and velocity
  // histories, which measure the old center of mass.
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BDF3);
  for (int step = 0; step < 3; ++step) {
    _scene->Step(0.01);
  }
  auto const& poseHistory = reg.get<CIntegrationRigidStates const>(e).prevSteps;
  auto const& velocityHistory = reg.get<CIntegrationRigidVels const>(e).prevSteps;
  ASSERT_EQ(3, isize(poseHistory));
  ASSERT_EQ(3, isize(velocityHistory));
  PreciseTransformRT const root = reg.get<CRootTransform const>(e).GetPreciseWorldFromLocal();

  Double3 const com = rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation;
  Double3 const origin = reg.get<CRootTransform const>(e).GetStateOrigin();
  auto const history = poseHistory;
  ecs::InvokeOnEntity(&rigid::SetRootTransform, GetRegistry(), e, std::cref(root));
  ASSERT_EQ(isize(history), isize(poseHistory));
  ASSERT_EQ(3, isize(velocityHistory));
  Double3 const newOrigin = reg.get<CRootTransform const>(e).GetStateOrigin();
  EXPECT_EQ(newOrigin, rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation);
  EXPECT_NEAR_TOL(
      com, rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation, 1e-6);
  for (int i = 0; i < isize(history); ++i) {
    EXPECT_NEAR_TOL(
        origin + StaticCast<Double3>(history[i].value.GetTranslation()),
        newOrigin + StaticCast<Double3>(poseHistory[i].value.GetTranslation()),
        1e-6);
  }

  box->SetInertiaProperties(
      1_r, Real3{0.1_r, 0.2_r, 0.3_r}, Real6{0.1_r, 0_r, 0_r, 0.1_r, 0_r, 0.1_r}, test::ExpectOK{});
  EXPECT_TRUE(poseHistory.empty());
  EXPECT_TRUE(velocityHistory.empty());
  EXPECT_EQ(
      root.translation, reg.get<CRootTransform const>(e).GetPreciseWorldFromLocal().translation);
  EXPECT_NEAR_TOL(
      root.translation +
          StaticCast<Double3>(
              ToReal3(root.rotation * reg.get<CRigidBodyInertia const>(e).GetCenterOfMassLocal())),
      rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation,
      1e-6);

  // A step leaves the state a displacement from the state origin, which the getter adds in double.
  box->SetVelocity({0.5_r, 0_r, 0_r}, /*angularVel=*/{}, test::ExpectOK{});
  _scene->Step(0.01);
  Real3 const target = box->GetCenterOfMassTransform(test::ExpectOK{}).GetTranslation();
  EXPECT_EQ(
      StaticCast<Real3>(rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation),
      target);

  box->AddBoundaryConditionDofsWorld(
      std::array{0, 1, 2}, std::array{target[0], target[1], target[2]}, test::ExpectOK{});
  _scene->Step(0.01);
  EXPECT_NEAR_TOL(
      StaticCast<Double3>(target),
      rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation,
      1e-6);
}

// Sets a private Double3 member of a root transform by its reflected name.
static void SetReflectedField(CRootTransform& root, char const* name) {
  auto const* field = SReflect::GetTypeInfo<CRootTransform>().FindField(name);
  ASSERT_NE(nullptr, field);
  Double3 const value{1.0, 0.0, 0.0};
  field->SetValue(&root, &value);
}

// A dynamic rigid actor's state origin, the translation that its root transform rounds and its
// stage-start root are part of its captured state: captures that differ only in one of them are
// different states.
TEST_F(RigidStateOrigin, CapturedStateIncludesStateOriginAndPreciseRoots) {
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  ecs::Entity const cube = GetEntity(_scene->CreateRigidActor(params, test::ExpectOK{}));
  for (auto const perturb : std::initializer_list<void (*)(CRootTransform&)>{
           [](CRootTransform& root) { SetReflectedField(root, "stateOrigin"); },
           [](CRootTransform& root) { SetReflectedField(root, "preciseTranslation"); },
           [](CRootTransform& root) { root.worldFromLocalStageStart.translation[0] += 1.0; },
           [](CRootTransform& root) {
             root.worldFromLocalStageStart.rotation = Quaternion::RotationY(1_r);
           }}) {
    StateHandle const before = _scene->CaptureState(test::ExpectOK{});
    MOCHI_DEFER(_scene->ReleaseState(before));
    perturb(GetRegistry().get<CRootTransform>(cube));
    StateHandle const after = _scene->CaptureState(test::ExpectOK{});
    MOCHI_DEFER(_scene->ReleaseState(after));
    EXPECT_FALSE(_scene->IsEqualState(before, after));
  }
}

// For consistency at stage exit, a diverged stage puts a rigid actor back at its previous pose and
// rebuilds its root transform from it, without rounding its translation. The box is about
// 65,536 m from the origin along each axis (113.5 km away).
TEST_F(RigidStateOrigin, DivergedStageRestoresPreciseRoot) {
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext, Real3{0.3_r, 0.5_r, 0.7_r});
  params.worldFromLocal = TransformRT{
      Quaternion::FromRotationVector(Real3{0.3_r, -0.2_r, 0.1_r}),
      Real3{65536.25_r, -65536.5_r, 65536.75_r}};
  ecs::Entity const e = GetEntity(_scene->CreateRigidActor(params, test::ExpectOK{}));
  _scene->Step(0.01);

  // Moving the previous pose by 1/512 m puts its root translation between floats.
  auto& reg = GetRegistry();
  auto& root = reg.get<CRootTransform>(e);
  auto const& inertia = reg.get<CRigidBodyInertia const>(e);
  auto& previous = reg.get<CRigidState<TimeStep::Previous>>(e).value;
  previous.SetTranslation(previous.GetTranslation() + Real3{1_r / 512, 0_r, 0_r});
  PreciseTransformRT const expected = rigid::RigidStateToPreciseRootTransform(
      inertia.GetCenterOfMassLocal(), previous, root.GetStateOrigin());

  reg.get<CConvergenceStatus>(e).stageStatus = ConvergenceStatus::Diverged;
  auto& state = reg.get<CRigidState<TimeStep::Current>>(e);
  state.value =
      TransformRT{Quaternion::FromRotationVector(Real3{0.1_r, 0.2_r, 0.3_r}), Real3{1_r, 2_r, 3_r}};
  rigid::ComputeRootTransformCurrent(inertia, state, root);

  ASSERT_NE(expected.translation, root.GetPreciseWorldFromLocal().translation);

  ecs::InvokeOnEntity(&rigid::EntityPostStage, reg, e);
  EXPECT_EQ(expected.rotation, root.GetPreciseWorldFromLocal().rotation);
  EXPECT_EQ(expected.translation, root.GetPreciseWorldFromLocal().translation);
}

// A free box at constant velocity, which BDF3 and DIRK23 reproduce exactly, follows its analytical
// trajectory at the origin and 1024 m and 65536 m from it: in its center of mass after each step,
// and in the step-start poses that its history keeps, which BDF3 steps from. Each step moves the
// box 1 mm, under half the float spacing at 65536 m, so float world coordinates would lose the
// motion there.
TEST_F(RigidStateOrigin, FreeBoxFollowsAnalyticalTrajectory) {
  double constexpr kDt = 0.01;
  real constexpr kSpeed = 0.1_r;
  ecs::Registry const& reg = GetRegistry();
  _scene->SetGravity(Real3{});
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  params.linearVelocity = Real3{kSpeed, 0_r, 0_r};

  for (IntegrationMethod const method : {IntegrationMethod::BDF3, IntegrationMethod::DIRK23}) {
    test::SetSceneIntegrationMethod(_scene, method);
    for (real const offset : {0_r, 1024_r, 65536_r}) {
      params.worldFromLocal = TransformRT{Real3{offset, 0_r, 0_r}};
      Actor* const box = _scene->CreateRigidActor(params, test::ExpectOK{});
      MOCHI_DEFER(_scene->DestroyActor(box));
      ecs::Entity const e = GetEntity(box);

      // The center of mass after `step` steps, starting from the cube's center.
      auto const com = [&](int step) {
        return Double3{offset + 0.5 + step * kDt * kSpeed, 0.5, 0.5};
      };

      for (int step = 1; step <= 5; ++step) {
        _scene->Step(kDt);
        EXPECT_NEAR_TOL(
            com(step),
            rigid::GetWorldFromCenterOfMass<TimeStep::Current>(reg, e).translation,
            1e-6);
        EXPECT_NEAR_TOL(
            com(step - 1),
            rigid::GetWorldFromCenterOfMass<TimeStep::Previous>(reg, e).translation,
            1e-6);

        // The history keeps the step-start poses of the method's last steps, the latest first.
        Double3 const origin = reg.get<CRootTransform const>(e).GetStateOrigin();
        auto const& history = reg.get<CIntegrationRigidStates const>(e).prevSteps;
        EXPECT_EQ(Min(step, GetNumSteps(method)), isize(history));
        for (int i = 0; i < isize(history); ++i) {
          EXPECT_NEAR_TOL(
              com(step - 1 - i),
              origin + StaticCast<Double3>(history[i].value.GetTranslation()),
              1e-6);
        }
      }
    }
  }
}
