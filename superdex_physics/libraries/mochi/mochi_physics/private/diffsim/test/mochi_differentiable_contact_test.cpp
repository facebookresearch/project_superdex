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

#include "mochi_differentiable_test_utils.h"
#include "mochi_physics_test_fixture.h"

#include <mochi_core/utils/defer.h>
#include <mochi_physics/src/mochi_contact.h>
#include <mochi_physics/src/mochi_differentiable.h>

#include <array>

using namespace mochi;
using namespace mochi::diffsim;
using namespace mochi::test;

namespace {
real constexpr kDt = 0.01_r;
} // namespace

/***************************************************************************************************
  Prepare back propagation for contact
*/

namespace {
class MochiDifferentiableContactPrepare : public MochiSceneTestBase {
 public:
  void SetUp() override {
    MochiSceneTestBase::SetUp();
    // Back-propagation requires backward Euler.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  }
};
} // namespace

// Validate that PrepareBackPropagate zero-initializes `forcePerUnitArea`
TEST_F(MochiDifferentiableContactPrepare, InitializesContactForceAdjoints) {
  LoadScenePrefab(
      _scene,
      "mixed_rigid_and_articulated_contact_high_damping_control.mochi_scene",
      "ArticulatedActor1/ArticulatedActor/Link2_Horizontal");
  MakeSceneDifferentiable(_scene, test::ExpectOK{});

  auto const& reg = GetRegistry();
  _scene->ForEachActor([&](Actor* actor) {
    entt::entity const e = GetEntity(actor);
    if (reg.all_of<CContactSamples<TimeStep::Current> const>(e)) {
      actor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
    }
  });

  StateHandle statePre = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(statePre));
  _scene->Step(kDt);
  StateHandle statePost = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(statePost));

  PrepareBackPropagate(_scene, statePost, statePre, test::ExpectOK{});

  int numPreparedContacts = 0;
  reg.view<CQueryActorContactForces const>().each(
      [&](entt::entity e, CQueryActorContactForces const&) {
        auto verifyCollisionResult = [&](ContactDetectionResult const& collisionResult) {
          for (Real3 const& forceAdjoint : collisionResult.forcePerUnitArea) {
            EXPECT_EQ(forceAdjoint, Real3{});
          }
          numPreparedContacts += isize(collisionResult.forcePerUnitArea);
        };

        auto const& activeCollisionsAsync =
            reg.get<CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const>(e);
        for (auto const& collision : activeCollisionsAsync) {
          verifyCollisionResult(collision.collisionResult);
        }
        auto const& activeCollisionsSync =
            reg.get<CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const>(e);
        for (auto const& collision : activeCollisionsSync) {
          verifyCollisionResult(collision.collisionResult);
        }
        if (auto const* colliderJacs = reg.try_get<CCollJacs<CollRole::Collider> const>(e)) {
          for (auto const& jac : *colliderJacs) {
            verifyCollisionResult(*jac.query);
          }
        }
      });
  EXPECT_GT(numPreparedContacts, 0);
}

/***************************************************************************************************
  Chain-rule of contact adjoints
*/

namespace {
class MochiDifferentiableContact : public MochiSceneTestBase {
 public:
  void SetUp() override {
    MochiSceneTestBase::SetUp();

    // Back-propagation requires backward Euler.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);

    MakeSceneDifferentiableForPrecision(_scene);
    TightenForwardSolver(_scene);
  }

 protected:
  template <bool kIsSync>
  void ForEachCollisionResult(auto const& fn) {
    entt::registry& reg = test::GetRegistry(_scene);
    if (auto* collisions =
            reg.try_get<CActiveCollisions<kIsSync, TimeStep::Current>>(_queryEntity)) {
      for (auto& collision : *collisions) {
        fn(collision.collisionResult);
      }
    }
    if constexpr (kIsSync) {
      if (auto* colliderJacs = reg.try_get<CCollJacs<CollRole::Collider>>(_queryEntity)) {
        for (auto& jac : *colliderJacs) {
          fn(*jac.query);
        }
      }
    }
  }

  template <bool kIsSync>
  int CountContacts() {
    int count = 0;
    ForEachCollisionResult<kIsSync>(
        [&](ContactDetectionResult const& result) { count += isize(result.forcePerUnitArea); });
    return count;
  }

  template <bool kIsSync>
  void SetUnitContactForceAdjoints() {
    ForEachCollisionResult<kIsSync>([&](ContactDetectionResult& result) {
      for (Real3& adjoint : result.forcePerUnitArea) {
        adjoint = Real3{1_r, 1_r, 1_r};
      }
    });
  }

  template <bool kIsSync>
  real EvaluateLoss() {
    _scene->Step(kDt);
    real loss = 0_r;
    ForEachCollisionResult<kIsSync>([&](ContactDetectionResult const& result) {
      for (auto const& force : result.forcePerUnitArea) {
        loss += Sum(force);
      }
    });
    return loss;
  }

  template <bool kIsSync>
  void RunTest(
      std::string_view prefabName,
      std::string_view queryActorName,
      std::string_view gradActorName,
      real tolerance,
      bool elastoPlasticFriction = true) {
    real constexpr kEps = 1e-7_r;

    entt::registry& reg = test::GetRegistry(_scene);
    MOCHI_DEFER({ _scene->ReleaseAllStates(); });

    // Initialize the scene and actors
    LoadScenePrefab(_scene, prefabName);
    if (!elastoPlasticFriction) {
      test::PreferVelocityRegularizedFriction(_scene);
    }
    _queryActor = FindActorByName(_scene, queryActorName);
    _queryEntity = GetEntity(_queryActor);
    _gradActor = FindActorByName(_scene, gradActorName);
    _gradEntity = GetEntity(_gradActor);
    auto actorAddEpsFn = GetActorAddEpsFn(_gradActor->GetType());

    // Register contact queries
    _queryActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});

    // Compute the analytical gradient.
    StateHandle preState = _scene->CaptureState(test::ExpectOK{});
    _scene->Step(kDt);
    StateHandle postState = _scene->CaptureState(test::ExpectOK{});
    ResetBackPropagation(_scene, test::ExpectOK{});
    PrepareBackPropagate(_scene, postState, preState, test::ExpectOK{});
    int const numContacts = CountContacts<kIsSync>();
    EXPECT_GT(numContacts, 0);
    SetUnitContactForceAdjoints<kIsSync>();
    BackPropagate(_scene, test::ExpectOK{});
    ColumnVector<real> analyticalInternal = reg.get<CDiffStateGrad const>(_gradEntity).value;
    ColumnVector<real> analytical =
        ConvertActorGradientInternalToExternal(_gradActor, analyticalInternal);

    // Compute the finite difference gradient wrt the input state through the full backpropagation.
    MakeSceneNotDifferentiable(_scene, test::ExpectOK{});
    ColumnVector<real> finiteDiff = analytical;
    for (int dim = 0; dim < analytical.Rows(); ++dim) {
      _scene->RestoreState(preState, /*releaseImmediately*/ false, test::ExpectOK{});
      actorAddEpsFn(_gradActor, dim, kEps);
      real const lossPlus = EvaluateLoss<kIsSync>();
      int numContactsTest = CountContacts<kIsSync>();
      EXPECT_EQ(numContactsTest, numContacts); // The test is fragile if #contacts varies

      _scene->RestoreState(preState, /*releaseImmediately*/ false, test::ExpectOK{});
      actorAddEpsFn(_gradActor, dim, -kEps);
      real const lossMinus = EvaluateLoss<kIsSync>();
      numContactsTest = CountContacts<kIsSync>();
      EXPECT_EQ(numContactsTest, numContacts); // The test is fragile if #contacts varies

      finiteDiff(dim) = (lossPlus - lossMinus) / (2_r * kEps);
    }

    // Compare
    real analyticalNorm = analytical.Norm();
    real finiteDiffNorm = finiteDiff.Norm();
    ColumnVector<real> diff = analytical - finiteDiff;
    auto diffNorm = diff.Norm();
    EXPECT_NEAR(diffNorm / Max(analyticalNorm, finiteDiffNorm), 0_r, tolerance);
  }

  Actor* _queryActor = {};
  Actor* _gradActor = {};
  entt::entity _queryEntity = {};
  entt::entity _gradEntity = {};
};
} // namespace

TEST_IF_F(MOCHI_USE_DOUBLE_PRECISION, MochiDifferentiableContact, ConsistencyTestRigidAsync) {
  RunTest</*kIsSync*/ false>(
      "rigid_cube_on_plane_frictionless.mochi_scene", "Cube", "Cube", /*tolerance*/ 1e-2_r);
}

TEST_IF_F(MOCHI_USE_DOUBLE_PRECISION, MochiDifferentiableContact, ConsistencyTestRigidSync) {
  RunTest</*kIsSync*/ true>(
      "two_rigid_cubes_on_plane_frictionless.mochi_scene",
      "TopCube",
      "TopCube",
      /*tolerance*/ 1e-2_r);
}

TEST_IF_F(MOCHI_USE_DOUBLE_PRECISION, MochiDifferentiableContact, ConsistencyTestArticulatedAsync) {
  RunTest</*kIsSync*/ false>(
      "articulated_actor_on_plane.mochi_scene",
      "ArticulatedActor/Link0_Root",
      "ArticulatedActor",
      /*tolerance*/ 2e-2_r);
}

TEST_IF_F(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiableContact,
    ConsistencyTestArticulatedAsyncVelocityRegularizedFriction) {
  RunTest</*kIsSync*/ false>(
      "articulated_actor_on_plane.mochi_scene",
      "ArticulatedActor/Link0_Root",
      "ArticulatedActor",
      /*tolerance*/ 2e-2_r,
      /*elastoPlasticFriction*/ false);
}

TEST_IF_F(MOCHI_USE_DOUBLE_PRECISION, MochiDifferentiableContact, ConsistencyTestArticulatedSync) {
  RunTest</*kIsSync*/ true>(
      "articulated_and_rigid_actor_contact.mochi_scene",
      "ArticulatedActor/Link2_Horizontal",
      "ArticulatedActor",
      /*tolerance*/ 2e-2_r);
}

// A box sliding on a carriage, in sync contact, or on static ground, in async contact, and a copy
// translated far from the origin have the same gradients: the contact frames take the box's center
// of mass relative to the carriage's or to the ground's root, and the contact torque's adjoint
// relative to the box's root, in double, which world coordinates would round at the world scale.
TEST_F(MochiDifferentiableContact, TranslatedCopyHasTheSameGradients) {
  MOCHI_DEFER({ _scene->ReleaseAllStates(); });

  // A box and its translated copy.
  auto const addPair = [&](Real3 const& offset, bool staticGround) {
    return std::array{
        test::AddBoxOnFrictionlessGround(_scene, offset, /*height=*/0.375_r, staticGround),
        test::AddBoxOnFrictionlessGround(
            _scene, offset + Real3{65536_r, 0_r, 65536_r}, /*height=*/0.375_r, staticGround)};
  };

  // The static ground pair is 4 m away along z, clear of the carriages.
  std::array const pairs{
      addPair(/*offset=*/{}, /*staticGround=*/false),
      addPair(Real3{0_r, 0_r, 4_r}, /*staticGround=*/true)};
  for (auto const& pair : pairs) {
    for (Actor* box : pair) {
      box->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
    }
  }

  // Back-propagates the second step, which starts with the boxes between float values, from the
  // contact forces and torques, then from the torques alone, whose gradients are much smaller.
  _scene->Step(kDt);
  StateHandle const preState = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  StateHandle const postState = _scene->CaptureState(test::ExpectOK{});
  DynamicArray<real> const gradOutput(RigidSize::kDTrans, 1_r);
  auto const& reg = GetRegistry();
  for (bool const withForces : {true, false}) {
    ResetBackPropagation(_scene, test::ExpectOK{});
    PrepareBackPropagate(_scene, postState, preState, test::ExpectOK{});
    for (int i = 0; i < isize(pairs); ++i) {
      for (Actor* box : pairs[i]) {
        _queryEntity = GetEntity(box);
        // The boxes on carriages are in sync contact, the ones on static ground in async contact.
        EXPECT_GT(
            i == 0 ? CountContacts</*kIsSync*/ true>() : CountContacts</*kIsSync*/ false>(), 0);
        if (withForces) {
          SetUnitContactForceAdjoints</*kIsSync*/ true>();
          SetUnitContactForceAdjoints</*kIsSync*/ false>();
        }
        GetContactTorqueWorldBackward(box, gradOutput, test::ExpectOK{});
      }
    }
    BackPropagate(_scene, test::ExpectOK{});

    // In FP64 builds, the rounding of the copies' world coordinates changes the torques' gradients
    // by about 1e-6 of their norm.
    real const tolerance = withForces ? 1e-6_r : 1e-5_r;
    for (auto const& [box, copy] : pairs) {
      ColumnVector<real> const& expected = reg.get<CDiffStateGrad const>(GetEntity(box)).value;
      ColumnVector<real> const difference =
          reg.get<CDiffStateGrad const>(GetEntity(copy)).value - expected;
      EXPECT_LT(difference.Norm(), tolerance * expected.Norm());
    }
  }
}

// The contact-force backward pass must not crash when an active collision has zero contacts.
// Broad-phase pairs are retained (e.g. for warm-starting) even when narrow-phase finds no contacts,
// leaving `jacColliderFromWorld` empty.
TEST_F(MochiDifferentiableContact, ContactForceBackwardNoContacts) {
  MOCHI_DEFER({ _scene->ReleaseAllStates(); });

  LoadScenePrefab(_scene, "rigid_cube_on_plane_frictionless.mochi_scene");
  _queryActor = FindActorByName(_scene, "Cube");
  _queryEntity = GetEntity(_queryActor);
  _queryActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});

  StateHandle preState = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  StateHandle postState = _scene->CaptureState(test::ExpectOK{});
  PrepareBackPropagate(_scene, postState, preState, test::ExpectOK{});

  // Emulate broad-phase pairs retained without contacts: clear each active collision so it has zero
  // contacts and an empty `jacColliderFromWorld`, matching the state left by narrow-phase culling.
  int numCleared = 0;
  auto clearResult = [&](ContactDetectionResult& result) {
    result.Clear();
    ++numCleared;
  };
  ForEachCollisionResult</*kIsSync*/ false>(clearResult);
  ForEachCollisionResult</*kIsSync*/ true>(clearResult);
  ASSERT_GT(numCleared, 0)
      << "Expected at least one active collision to exercise the backward pass.";

  // Backward pass over the zero-contact collisions must not crash.
  DynamicArray<real> const gradOutput(RigidSize::kDTrans, 1_r);
  GetContactForceWorldBackward(_queryActor, gradOutput, test::ExpectOK{});
}

// A step back-propagated after the rollout went on reads none of the later contacts, such as those
// of an actor without contact-force query that hits the queried actor only later.
TEST_F(MochiDifferentiableContact, ContactForceBackwardIgnoresLaterContacts) {
  MOCHI_DEFER({ _scene->ReleaseAllStates(); });

  _scene->SetGravity(Real3{});
  real constexpr kSize = 0.2_r;
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext, Real3{kSize, kSize, kSize});
  params.colliderType = ColliderType::Box;
  Actor* const queried = _scene->CreateRigidActor(params, test::ExpectOK{});
  queried->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  params.worldFromLocal.SetTranslation(Real3{0_r, 4_r * kSize, 0_r});
  Actor* const other = _scene->CreateRigidActor(params, test::ExpectOK{});
  other->SetVelocity(Real3{0_r, -2_r, 0_r}, Real3{}, test::ExpectOK{});

  // Not the first step, whose step bounds, relaxed after creation, put both cubes in one island.
  _scene->Step(kDt);
  StateHandle const preState = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  StateHandle const postState = _scene->CaptureState(test::ExpectOK{});
  for (int i = 0; i < 50 && queried->GetContactForceWorld(test::ExpectOK{}) == Real3{}; ++i) {
    _scene->Step(kDt);
  }
  ASSERT_NE(queried->GetContactForceWorld(test::ExpectOK{}), Real3{});

  // Without output gradients, the input gradients are zero.
  ResetBackPropagation(_scene, test::ExpectOK{});
  PrepareBackPropagate(_scene, postState, preState, test::ExpectOK{});
  entt::registry const& reg = test::GetRegistry(_scene);
  ASSERT_NE(
      reg.get<CIslandMemberInfo const>(GetEntity(queried)).island,
      reg.get<CIslandMemberInfo const>(GetEntity(other)).island);
  BackPropagate(_scene, test::ExpectOK{});
  for (Actor* actor : {queried, other}) {
    DynamicArray<real> gradTransform(RigidSize::kAll, 1_r);
    SetCenterOfMassTransformBackward(actor, gradTransform, test::ExpectOK{});
    EXPECT_EQ(gradTransform, DynamicArray<real>(RigidSize::kAll, 0_r));
  }
}

// Queries cannot be registered or cancelled between PrepareBackPropagate and BackPropagate,
// whatever their type, also when the actor already has the query. They can before the rollout and
// after BackPropagate.
TEST_F(MochiDifferentiableContact, QueryChangesRefusedBetweenPrepareAndBackPropagate) {
  MOCHI_DEFER({ _scene->ReleaseAllStates(); });

  LoadScenePrefab(_scene, "rigid_cube_on_plane_frictionless.mochi_scene");
  _queryActor = FindActorByName(_scene, "Cube");
  _queryEntity = GetEntity(_queryActor);
  entt::registry const& reg = test::GetRegistry(_scene);
  QueryHandle const forceQuery =
      _queryActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  EXPECT_TRUE(forceQuery.IsValid());

  StateHandle preState = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  StateHandle postState = _scene->CaptureState(test::ExpectOK{});
  ResetBackPropagation(_scene, test::ExpectOK{});
  PrepareBackPropagate(_scene, postState, preState, test::ExpectOK{});

  // Refused registrations change no components.
  EXPECT_FALSE(
      _queryActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectNotOK{}).IsValid());
  EXPECT_FALSE(_queryActor->RegisterQuery(QueryType::ContactPoints, test::ExpectNotOK{}).IsValid());
  EXPECT_FALSE(_queryActor->RegisterQueryAndCompute(QueryType::ContactPoints, test::ExpectNotOK{})
                   .IsValid());
  EXPECT_FALSE(ecs::Has<CQueryContactPoints>(reg, _queryEntity));
  {
    test::ExpectLoggingInScope expectError(_mochiContext, LogChannel::Error);
    _queryActor->CancelQuery(forceQuery);
  }
  // The query is still registered, so its dual works.
  EXPECT_TRUE(ecs::Has<CQueryActorContactForces>(reg, _queryEntity));
  DynamicArray<real> const gradOutput(RigidSize::kDTrans, 1_r);
  GetContactForceWorldBackward(_queryActor, gradOutput, test::ExpectOK{});
  BackPropagate(_scene, test::ExpectOK{});

  QueryHandle const pointsQuery =
      _queryActor->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
  EXPECT_TRUE(pointsQuery.IsValid());
  _queryActor->CancelQuery(pointsQuery);
  _queryActor->CancelQuery(forceQuery);
  EXPECT_FALSE(ecs::Has<CQueryActorContactForces>(reg, _queryEntity));
}

// The query reports zero force and torque after a diverged step, so they have no gradient.
TEST_IF_F(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiableContact,
    ContactWrenchBackwardDivergedStep) {
  MOCHI_DEFER({ _scene->ReleaseAllStates(); });
  test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);

  LoadScenePrefab(_scene, "rigid_cube_on_plane_frictionless.mochi_scene");
  _queryActor = FindActorByName(_scene, "Cube");
  _queryActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});

  // Zero tolerances and a tiny divergence threshold make the step diverge.
  SolverParams divergingParams = _scene->GetSolverParams();
  divergingParams.nonLinearSolver.absTol = 0_r;
  divergingParams.nonLinearSolver.relTol = 0_r;
  divergingParams.nonLinearSolver.relStepTol = 0_r;
  divergingParams.nonLinearSolver.absDivTol = 1e-30_r;
  _scene->SetSolverParams(divergingParams, test::ExpectOK{});

  StateHandle preState = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  StateHandle postState = _scene->CaptureState(test::ExpectOK{});
  ASSERT_EQ(_queryActor->GetConvergenceStatus(), ConvergenceStatus::Diverged);
  EXPECT_EQ(_queryActor->GetContactForceWorld(test::ExpectOK{}), Real3{});
  EXPECT_EQ(_queryActor->GetContactTorqueWorld(test::ExpectOK{}), Real3{});

  ResetBackPropagation(_scene, test::ExpectOK{});
  PrepareBackPropagate(_scene, postState, preState, test::ExpectOK{});
  DynamicArray<real> const gradOutput(RigidSize::kDTrans, 1_r);
  GetContactForceWorldBackward(_queryActor, gradOutput, test::ExpectOK{});
  GetContactTorqueWorldBackward(_queryActor, gradOutput, test::ExpectOK{});
  BackPropagate(_scene, test::ExpectOK{});
  DynamicArray<real> gradTransform(RigidSize::kAll, 1_r);
  SetCenterOfMassTransformBackward(_queryActor, gradTransform, test::ExpectOK{});
  EXPECT_EQ(gradTransform, DynamicArray<real>(RigidSize::kAll, 0_r));
}
