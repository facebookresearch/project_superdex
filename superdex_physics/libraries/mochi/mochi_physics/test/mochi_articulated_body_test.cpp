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

#include "mochi_articulated_test_scenes.h"
#include "mochi_physics_test_fixture.h"
#include "mochi_test_scene_builders.h"

#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <mochi_core/articulated_body/articulated_body.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_physics/src/mochi_active_collisions.h>
#include <mochi_physics/src/mochi_articulated_body.h>
#include <mochi_physics/src/mochi_blended.h>
#include <mochi_physics/src/mochi_constraint.h>
#include <mochi_physics/src/mochi_contact.h>
#include <mochi_physics/src/mochi_contact_anchors.h>
#include <mochi_physics/src/mochi_contact_partition.h>
#include <mochi_physics/src/mochi_context.h>
#include <mochi_physics/src/mochi_discretization_components.h>
#include <mochi_physics/src/mochi_group.h>
#include <mochi_physics/src/mochi_island.h>
#include <mochi_physics/src/mochi_joint_friction.h>
#include <mochi_physics/src/mochi_rigid.h>
#include <mochi_physics/src/mochi_scene.h>
#include <mochi_physics/src/mochi_shape.h>
#include <mochi_physics/src/mochi_snle.h>
#include <mochi_physics/src/mochi_solve.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

using namespace mochi;

// The articulated actor assets used by these tests are not shipped externally.
#if MOCHI_USE_HDF5 && MOCHI_INTERNAL
#define MOCHI_HDF5_AND_INTERNAL 1
#else
#define MOCHI_HDF5_AND_INTERNAL 0

#endif
using namespace mochi::articulated;

using mochi::experimental::ControlType;
using mochi::experimental::GetArticulatedRootDofsFromLinkTransform;
using mochi::experimental::SetArticulatedForceAndTargetPose;

template <typename RandomEngine>
static auto RandomVector(RandomEngine& generator, int size) {
  DynamicArray<real> res(size);
  SetRandom(generator, -1_r, 1_r, MakeSpan(res));
  return res;
}

template <TimeStep kStep>
[[nodiscard]] static Double3 GetWorldCom(ecs::Registry const& reg, ecs::Entity link) {
  return mochi::rigid::GetWorldFromCenterOfMass<kStep>(reg, link).translation;
}

/**************************************************************************************
  ArticulatedRigidTest - Test fixture used to test functionality of the articulated body
**************************************************************************************/
class ArticulatedRigidTest : public test::MochiSceneTestBase {
 public:
  ShapeHandle _cubeShape;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp(); // call down
    _scene->SetGravity(kDefaultGravity);

    auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube();
    _cubeShape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
  }
};

/**************************************************************************************
  Tests for articulated rigids (components of articulated body)
**************************************************************************************/

static void NormalizeQuaternion(ColumnVectorView<real, RigidSize::kRot> outVector) {
  auto rot = Quaternion(Load<Vec4r>(outVector.data()));
  rot = Normalize(rot);
  Store(outVector.data(), rot.data);
}

// A single-link actor with a Hard (weld) root joint has zero reduced dofs, so no CActorSnle
// component is emplaced on the compound. The scene must still step without crashing.
TEST_F(ArticulatedRigidTest, ZeroDof_SingleHardJoint_NoActorSnle) {
  ecs::Registry& reg = GetRegistry();

  ArticulatedActorParams params;
  params.joints = {{.type = ArticulatedJointType::Hard}};
  params.links = {{.parentLink = -1, .shape = _cubeShape, .colliderType = ColliderType::Box}};
  auto* ac = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  auto eAC = GetEntity(ac->GetHandle());

  EXPECT_EQ(reg.get<CArticulatedProps const>(eAC).reducedDofsDim, 0u);
  EXPECT_FALSE(reg.all_of<CActorSnle>(eAC));

  _scene->Step(1e-2_r);
}

// A two-link actor with all Hard joints (mirrors the rigid_on_hard_articulated prefab) also has
// zero reduced dofs and thus no CActorSnle. The scene must still step without crashing.
TEST_F(ArticulatedRigidTest, ZeroDof_AllHardMultiLink_NoActorSnle) {
  ecs::Registry& reg = GetRegistry();

  ArticulatedActorParams params;
  params.joints = {{.type = ArticulatedJointType::Hard}, {.type = ArticulatedJointType::Hard}};
  params.links = {
      {.parentLink = -1, .shape = _cubeShape, .colliderType = ColliderType::Box},
      {.parentLink = 0, .shape = _cubeShape, .colliderType = ColliderType::Box}};
  auto* ac = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  auto eAC = GetEntity(ac->GetHandle());

  EXPECT_EQ(reg.get<CArticulatedProps const>(eAC).reducedDofsDim, 0u);
  EXPECT_FALSE(reg.all_of<CActorSnle>(eAC));

  _scene->Step(1e-2_r);
}

TEST_F(
    ArticulatedRigidTest,
    DestroyConstraint_ActorGeneratedConstraintsCannotBeDestroyedIndividually) {
  ArticulatedActorParams params;
  params.joints = {
      {.type = ArticulatedJointType::Spherical,
       .minLimit = Real3{-1_r, -1_r, -1_r},
       .maxLimit = Real3{1_r, 1_r, 1_r}},
      {.type = ArticulatedJointType::Revolute,
       .axis = kReal3ZAxis,
       .minLimit = Real3{0_r, 0_r, -1_r},
       .maxLimit = Real3{0_r, 0_r, 1_r}}};
  params.links = {
      {.parentLink = -1, .shape = _cubeShape, .colliderType = ColliderType::Box},
      {.parentLink = 0, .shape = _cubeShape, .colliderType = ColliderType::Box}};
  params.cycles = {{.parentLink = 0, .childLink = 1}};
  auto* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ActorHandle const actorHandle = actor->GetHandle();

  auto const jointLimits = actor->GetArticulatedJointLimitConstraints(test::ExpectOK{});
  ASSERT_EQ(2, isize(jointLimits));
  ConstraintHandle const jointLimitHandle = jointLimits[0]->GetHandle();

  DynamicArray<ConstraintHandle> structuralHandles;
  ConstraintHandle cycleHandle;
  _scene->ForEachConstraint([&](Constraint* constraint) {
    structuralHandles.push_back(constraint->GetHandle());
    if (constraint->GetType() == ConstraintType::RigidSphericalJoint) {
      cycleHandle = constraint->GetHandle();
    }
  });
  ASSERT_EQ(3, isize(structuralHandles));
  ASSERT_TRUE(cycleHandle.IsValid());

  actor->AddArticulatedPoseController({}, test::ExpectOK{});
  auto const poseConstraints = actor->GetArticulatedPoseConstraints(test::ExpectOK{});
  ASSERT_FALSE(poseConstraints.empty());
  DynamicArray<ConstraintHandle> poseHandles;
  poseHandles.reserve(poseConstraints.size());
  for (auto const& constraint : poseConstraints) {
    poseHandles.push_back(constraint.handle);
  }

  DynamicArray<ConstraintHandle> allHandles;
  _scene->ForEachConstraint(
      [&](Constraint* constraint) { allHandles.push_back(constraint->GetHandle()); });
  int const numConstraints = _scene->GetNumConstraints();
  {
    test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);
    _scene->DestroyConstraint(jointLimits[0]);
    for (ConstraintHandle handle : allHandles) {
      if (handle != jointLimitHandle) {
        _scene->DestroyConstraint(handle);
      }
    }
  }

  EXPECT_EQ(numConstraints, _scene->GetNumConstraints());
  for (ConstraintHandle handle : allHandles) {
    EXPECT_NE(nullptr, _scene->GetConstraint(handle));
  }

  actor->RemoveArticulatedPoseController(test::ExpectOK{});
  for (ConstraintHandle handle : poseHandles) {
    EXPECT_EQ(nullptr, _scene->GetConstraint(handle));
  }
  EXPECT_NE(nullptr, _scene->GetConstraint(jointLimitHandle));
  EXPECT_NE(nullptr, _scene->GetConstraint(cycleHandle));
  EXPECT_EQ(3, _scene->GetNumConstraints());

  _scene->DestroyActor(actorHandle);
  EXPECT_EQ(0, _scene->GetNumActors());
  EXPECT_EQ(0, _scene->GetNumConstraints());
}

// A one-sided limit bounds its own side of the joint range, even on an axis with three negative
// components.
TEST_F(ArticulatedRigidTest, OneSidedJointLimitsOnNegativeAxis) {
  Real3 const axis = Normalize(Real3{-1_r, -1_r, -1_r});
  ArticulatedActorParams params;
  params.joints = {
      {.type = ArticulatedJointType::Revolute, .axis = axis, .maxLimit = 0.5_r * axis},
      {.type = ArticulatedJointType::Revolute, .axis = axis, .minLimit = -0.5_r * axis}};
  params.links = {{.parentLink = -1, .shape = _cubeShape}, {.parentLink = 0, .shape = _cubeShape}};
  std::array<Real2, 2> limits;
  _scene->CreateArticulatedActor(params, test::ExpectOK{})
      ->GetArticulatedDofLimits(limits, test::ExpectOK{});

  EXPECT_EQ(-kInf, limits[0][0]);
  EXPECT_NEAR(0.5_r, limits[0][1], kTolerance);
  EXPECT_NEAR(-0.5_r, limits[1][0], kTolerance);
  EXPECT_EQ(kInf, limits[1][1]);
}

TEST_F(ArticulatedRigidTest, Rigid_EntitySetSolution) {
  // Get registry
  ecs::Registry& reg = GetRegistry();

  // Create 2 rigid actors
  RigidActorParams rParams{.shape = _cubeShape, .colliderType = ColliderType::Box};

  auto* actorA = _scene->CreateRigidActor(rParams, test::ExpectOK{});
  auto eA = GetEntity(actorA);
  auto* actorB = _scene->CreateRigidActor(rParams, test::ExpectOK{});
  auto eB = GetEntity(actorB);

  // Create an articulated compound with 2 internal rigid actors
  ArticulatedActorParams acParamsNew;
  acParamsNew.joints = {
      {.type = ArticulatedJointType::Free}, {.type = ArticulatedJointType::Spherical}};
  acParamsNew.links = {
      {.parentLink = -1, .shape = _cubeShape, .colliderType = ColliderType::Box},
      {.parentLink = 0, .shape = _cubeShape, .colliderType = ColliderType::Box}};
  auto* ac = _scene->CreateArticulatedActor(acParamsNew, test::ExpectOK{});
  auto actors = ac->GetNestedLinkActors(test::ExpectOK{});

  auto eC = GetEntity(actors[0]);
  auto eD = GetEntity(actors[1]);
  auto eAC = GetEntity(ac->GetHandle());

  // Set values for solution vectors of the separate rigid actors
  ColumnVector<real> solA = {{1_r, 2_r, 3_r, 4_r, 5_r, 6_r, 7_r}};
  NormalizeQuaternion(solA.BottomRows<RigidSize::kRot>(RigidSize::kRot));
  ColumnVector<real> solB = {{0.1_r, 0.2_r, 0.3_r, 0.4_r, 0.5_r, 0.6_r, 0.7_r}};
  NormalizeQuaternion(solB.BottomRows<RigidSize::kRot>(RigidSize::kRot));

  // Set full dofs on the articulated compound
  ColumnVector<real> solCD(solA.size() + solB.size());
  solCD.TopRows(solA.size()) = solA;
  solCD.MiddleRows(solA.size(), solB.size()) = solB;
  auto& fullDofs = reg.get<CArticulatedFullPose>(eAC);
  fullDofs.value = solCD;

  // Call SetSolution on the separate rigid actors
  auto& rbStateA = reg.get<CRigidState<TimeStep::Current>>(eA);
  mochi::rigid::EntitySetSolution(solA, {}, {}, rbStateA);

  auto& rbStateB = reg.get<CRigidState<TimeStep::Current>>(eB);
  mochi::rigid::EntitySetSolution(solB, {}, {}, rbStateB);

  // Call EntitySetSolution on the articulated compound's internal rigid actors
  auto& rbStateC = reg.get<CRigidState<TimeStep::Current>>(eC);
  auto& dofOffsetC = reg.get<CDofOffset>(eC);
  dofOffsetC.poseOffset = 0;
  mochi::articulated::rigid::EntitySetSolution(
      {}, dofOffsetC, reg.get<CArticulatedFullPoseRef>(eC), rbStateC);

  auto& rbStateD = reg.get<CRigidState<TimeStep::Current>>(eD);
  auto& dofOffsetD = reg.get<CDofOffset>(eD);
  dofOffsetD.poseOffset = RigidSize::kAll;
  mochi::articulated::rigid::EntitySetSolution(
      {}, dofOffsetD, reg.get<CArticulatedFullPoseRef>(eD), rbStateD);

  // Validate that the resulting internal state of the separate and the internal rigid actors is the
  // same
  EXPECT_EQ(rbStateA.value.GetTranslation(), rbStateC.value.GetTranslation());
  EXPECT_EQ(rbStateA.value.GetRotation(), rbStateC.value.GetRotation());
  EXPECT_EQ(rbStateB.value.GetTranslation(), rbStateD.value.GetTranslation());
  EXPECT_EQ(rbStateB.value.GetRotation(), rbStateD.value.GetRotation());
}

TEST_F(ArticulatedRigidTest, Rigid_EntityPostNewSolution) {
  // Get registry
  ecs::Registry& reg = GetRegistry();

  // Create 2 rigid actors
  RigidActorParams rParams{.shape = _cubeShape, .colliderType = ColliderType::Box};

  auto* actorA = _scene->CreateRigidActor(rParams, test::ExpectOK{});
  auto eA = GetEntity(actorA);
  auto* actorB = _scene->CreateRigidActor(rParams, test::ExpectOK{});
  auto eB = GetEntity(actorB);

  // Create an articulated compound with 2 internal rigid actors
  ArticulatedActorParams acParamsNew;
  acParamsNew.joints = {
      {.type = ArticulatedJointType::Free}, {.type = ArticulatedJointType::Spherical}};
  acParamsNew.links = {
      {.parentLink = -1, .shape = _cubeShape, .colliderType = ColliderType::Box},
      {.parentLink = 0, .shape = _cubeShape, .colliderType = ColliderType::Box}};
  auto* ac = _scene->CreateArticulatedActor(acParamsNew, test::ExpectOK{});
  auto actors = ac->GetNestedLinkActors(test::ExpectOK{});

  auto eC = GetEntity(actors[0]);
  auto eD = GetEntity(actors[1]);
  auto eAC = GetEntity(ac->GetHandle());

  // Define solutions
  DynamicArray<real> solA = {1_r, 2_r, 3_r, 4_r, 5_r, 6_r, 7_r};
  NormalizeQuaternion(AsView(solA).BottomRows<RigidSize::kRot>(RigidSize::kRot));
  DynamicArray<real> solB = {0.1_r, 0.2_r, 0.3_r, 0.4_r, 0.5_r, 0.6_r, 0.7_r};
  NormalizeQuaternion(AsView(solB).BottomRows<RigidSize::kRot>(RigidSize::kRot));
  DynamicArray<real> sol;
  sol.reserve(solA.size() + solB.size());
  std::ranges::copy(solA, std::back_inserter(sol));
  std::ranges::copy(solB, std::back_inserter(sol));

  // Create individual problem objects for each separate rigid
  ColumnVector<real, 2 * RigidSize::kAll> solutionAB;
  std::ranges::copy(sol, solutionAB.data());
  SnleProblem<real> problemAB;
  problemAB.solution.Reset(AsView(solutionAB));

  // Call EntityPostNewSolution on the separate rigid actors
  auto& dofOffsetA = reg.get<CDofOffset>(eA);
  dofOffsetA.poseOffset = 0;
  auto& dofOffsetB = reg.get<CDofOffset>(eB);
  dofOffsetB.poseOffset = RigidSize::kAll;
  std::vector<ecs::Entity> rEs = {eA, eB};
  // The solutions are world poses.
  Double3 const worldOrigin{};
  ecs::InvokeForEach(mochi::rigid::StateOrigin::Move, reg, rEs, std::cref(worldOrigin));
  ecs::InvokeForEach(
      mochi::rigid::EntityPostNewSolution, reg, rEs, AsConstView(problemAB.solution));

  // Set full dofs on articulated body
  auto& fullDofs = reg.get<CArticulatedFullPose>(eAC);
  fullDofs.value = solutionAB;

  // Call EntityPostNewSolution on the articulated compound's internal rigid actors
  auto& dofOffsetC = reg.get<CDofOffset>(eC);
  dofOffsetC.poseOffset = 0;
  auto& dofOffsetD = reg.get<CDofOffset>(eD);
  dofOffsetD.poseOffset = RigidSize::kAll;
  std::vector<ecs::Entity> arEs = {eC, eD};
  ecs::InvokeForEach(mochi::articulated::rigid::EntityPostNewSolution, reg, arEs);

  // Validate that the resulting internal state of the separate and the internal rigid actors is the
  // same
  auto& rbInertiaA = reg.get<CRigidBodyInertia>(eA);
  auto& rbStateA = reg.get<CRigidState<TimeStep::Current>>(eA).value;
  auto& rbRootTxA = reg.get<CRootTransform>(eA);
  auto& rbInertiaC = reg.get<CRigidBodyInertia>(eC);
  auto& rbStateC = reg.get<CRigidState<TimeStep::Current>>(eC).value;
  auto& rbRootTxC = reg.get<CRootTransform>(eC);

  EXPECT_EQ(ToReal4(rbInertiaA.GetCenterOfMassLocal()), ToReal4(rbInertiaC.GetCenterOfMassLocal()));
  EXPECT_EQ(rbInertiaA.GetSecondMomentLocal(), rbInertiaC.GetSecondMomentLocal());
  EXPECT_EQ(rbStateA.GetTranslation(), rbStateC.GetTranslation());
  EXPECT_EQ(rbStateA.GetRotation(), rbStateC.GetRotation());
  EXPECT_EQ(rbRootTxA.GetWorldFromLocal(), rbRootTxC.GetWorldFromLocal());

  auto& rbInertiaB = reg.get<CRigidBodyInertia>(eB);
  auto& rbStateB = reg.get<CRigidState<TimeStep::Current>>(eB).value;
  auto& rbRootTxB = reg.get<CRootTransform>(eB);
  auto& rbInertiaD = reg.get<CRigidBodyInertia>(eD);
  auto& rbStateD = reg.get<CRigidState<TimeStep::Current>>(eD).value;
  auto& rbRootTxD = reg.get<CRootTransform>(eD);

  EXPECT_EQ(ToReal4(rbInertiaB.GetCenterOfMassLocal()), ToReal4(rbInertiaD.GetCenterOfMassLocal()));
  EXPECT_EQ(rbInertiaB.GetSecondMomentLocal(), rbInertiaD.GetSecondMomentLocal());
  EXPECT_EQ(rbStateB.GetTranslation(), rbStateD.GetTranslation());
  EXPECT_EQ(rbStateB.GetRotation(), rbStateD.GetRotation());
  EXPECT_EQ(rbRootTxB.GetWorldFromLocal(), rbRootTxD.GetWorldFromLocal());
}

TEST_F(ArticulatedRigidTest, Rigid_EntityPreStep) {
  // Get registry
  ecs::Registry& reg = GetRegistry();

  // Create an articulated rigid and a basic rigid actor
  RigidActorParams params{.shape = _cubeShape, .colliderType = ColliderType::Box};

  Actor* rigid = _scene->CreateRigidActor(params, test::ExpectOK{});
  auto rE = GetEntity(rigid->GetHandle());

  Actor* articulatedRigid = _scene->CreateRigidActor(params, test::ExpectOK{});
  auto arE = GetEntity(articulatedRigid->GetHandle());
  reg.emplace<TagArticulatedLinkActor>(arE);

  // Set components
  auto& rbPose = reg.get<CRigidState<TimeStep::Current>>(rE).value;
  rbPose.SetTranslation(Real3{1_r, 2_r, 3_r});
  SetRotationVector(Vec4r{0.1_r, 0.2_r, 0.3_r}, rbPose);

  auto& intState = reg.get<CTimeIntegratorState>(rE);
  intState.dtStage = 0.01_r;

  auto& arbPose = reg.get<CRigidState<TimeStep::Current>>(arE).value;
  arbPose.SetTranslation(rbPose.GetTranslation());
  arbPose.SetRotation(rbPose.GetRotation());

  auto& aIntState = reg.get<CTimeIntegratorState>(arE);
  aIntState.dtStage = intState.dtStage;

  // Perform pre-step on both
  ecs::InvokeOnEntity(mochi::rigid::EntityIncrementStep, reg, rE);
  ecs::InvokeOnEntity(mochi::articulated::rigid::EntityPreStep, reg, arE);

  // Both should result in the same pose and velocity
  auto& rPrevPose = reg.get<CRigidState<TimeStep::Previous>>(rE).value;
  auto& rPrevVel = reg.get<CRigidVel<TimeStep::Previous>>(rE);
  auto& arPrevPose = reg.get<CRigidState<TimeStep::Previous>>(arE).value;
  auto& arPrevVel = reg.get<CRigidVel<TimeStep::Previous>>(arE);

  EXPECT_EQ(rPrevPose.GetTranslation(), rbPose.GetTranslation());
  EXPECT_EQ(rPrevPose.GetTranslation(), arPrevPose.GetTranslation());
  EXPECT_EQ(rPrevPose.GetRotation(), rbPose.GetRotation());
  EXPECT_EQ(rPrevPose.GetRotation(), arPrevPose.GetRotation());
  EXPECT_EQ(rPrevVel.value.GetVCom(), Vec4r{});
  EXPECT_EQ(rPrevVel.value.GetVCom(), arPrevVel.value.GetVCom());
  EXPECT_EQ(rPrevVel.value.GetOmegaAndVSym().first, Vec4r{});
  EXPECT_EQ(rPrevVel.value.GetOmegaAndVSym().first, arPrevVel.value.GetOmegaAndVSym().first);
}

/**************************************************************************************
  ArticulatedBodyTest - Test fixture used to test functionality of the articulated body
**************************************************************************************/
class ArticulatedBodyTest : public test::MochiSceneTestBase {
 public:
  ShapeHandle _cubeShape;
  ecs::Entity _eAC;
  DynamicArray<real> _expectedReducedDofsData;
  DynamicArray<real> _expectedFullDofsData;

  DynamicArray<Real3> _jointAxes;
  RestTransformArray _restTransforms;

  void CreateRigidActors() {
    // Create 4 rigid actors
    RigidActorParams rParams{.shape = _cubeShape, .colliderType = ColliderType::Box};

    _scene->CreateRigidActor(rParams, test::ExpectOK{});
    rParams.worldFromLocal.SetTranslation(Real3{1_r, 0_r, 0_r});
    _scene->CreateRigidActor(rParams, test::ExpectOK{});
    rParams.worldFromLocal.SetTranslation(Real3{2_r, 0_r, 0_r});
    _scene->CreateRigidActor(rParams, test::ExpectOK{});
    rParams.worldFromLocal.SetTranslation(Real3{3_r, 0_r, 0_r});
    _scene->CreateRigidActor(rParams, test::ExpectOK{});
  }

  ecs::Entity CreateArticulatedBody() {
    TransformRT const offset{Real3{1_r, 0_r, 0_r}};

    ArticulatedActorParams params;
    params.name = "myArticulation";
    params.joints = {
        {.name = "myFreeJoint", .type = ArticulatedJointType::Free},
        {.name = "mySphericalJoint",
         .type = ArticulatedJointType::Spherical,
         .parentLinkFromJoint = offset},
        {.name = "myRevoluteJoint",
         .type = ArticulatedJointType::Revolute,
         .parentLinkFromJoint = offset,
         .axis = Real3{0_r, 0_r, 1_r}},
        {.name = "myPrismaticJoint",
         .type = ArticulatedJointType::Prismatic,
         .parentLinkFromJoint = offset,
         .axis = Real3{1_r, 0_r, 0_r}}};
    params.links = {
        {.name = "myLink0",
         .parentLink = -1,
         .shape = _cubeShape,
         .colliderType = ColliderType::Box},
        {.name = "myLink1",
         .parentLink = 0,
         .shape = _cubeShape,
         .colliderType = ColliderType::Box},
        {.name = "myLink2",
         .parentLink = 1,
         .shape = _cubeShape,
         .colliderType = ColliderType::Box},
        {.name = "myLink3",
         .parentLink = 2,
         .shape = _cubeShape,
         .colliderType = ColliderType::Box}};
    auto* ac = _scene->CreateArticulatedActor(params, test::ExpectOK{});
    auto eAC = GetEntity(ac->GetHandle());

    // Get joint transforms
    ecs::Registry const& reg = GetRegistry();
    _restTransforms = reg.get<CArticulatedRestTransforms const>(eAC);

    // Get joint axes
    auto const shapeInfo = ac->GetArticulatedShapeInfo(test::ExpectOK{});
    _jointAxes.assign(shapeInfo.jointAxes.begin(), shapeInfo.jointAxes.end());

    // Check the actor names
    EXPECT_STREQ("myArticulation", ac->GetName());
    auto linkActors = ac->GetNestedLinkActors(test::ExpectOK{});
    EXPECT_EQ(4, isize(linkActors));
    EXPECT_STREQ("myArticulation/myLink0", _scene->GetActor(linkActors[0])->GetName());
    EXPECT_STREQ("myArticulation/myLink1", _scene->GetActor(linkActors[1])->GetName());
    EXPECT_STREQ("myArticulation/myLink2", _scene->GetActor(linkActors[2])->GetName());
    EXPECT_STREQ("myArticulation/myLink3", _scene->GetActor(linkActors[3])->GetName());

    return eAC;
  }

  void SetUp() override {
    test::MochiSceneTestBase::SetUp(); // call down
    _scene->SetGravity(kDefaultGravity);

    auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube();
    _cubeShape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});

    CreateRigidActors();
    _eAC = CreateArticulatedBody();

    // Define reduced dofs
    real k20 = real(20_r * kPI / 180_r);
    Real3 p0 = Real3{0_r, 1_r, 2_r};
    Quaternion q0 = Quaternion::FromRotationVector(Real3{});
    Quaternion q1 = Quaternion::FromRotationVector(Real3{0.1_r, 0.2_r, 0.3_r});
    real angle2 = k20;
    real t3 = 0.5_r;

    // Define joint transforms
    TransformRT txJ0 = TransformRT(q0, p0);
    TransformRT txJ1 = TransformRT(q1, Real3{});
    TransformRT txJ2 = TransformRT(Quaternion::FromRotationVector(angle2 * _jointAxes[2]), Real3{});
    TransformRT txJ3 = TransformRT(Quaternion::Identity(), t3 * _jointAxes[3]);
    DynamicArray<TransformRT> txJs = {txJ0, txJ1, txJ2, txJ3};

    // Define reduced solution
    _expectedReducedDofsData.resize(RigidSize::kAll + RigidSize::kRot + 1 + 1);
    TransformToRawPose(
        txJ0, AsView(_expectedReducedDofsData).TopRows<RigidSize::kAll>(RigidSize::kAll));
    AsView(_expectedReducedDofsData).Slice<RigidSize::kRot>(RigidSize::kAll, RigidSize::kRot) =
        AsColumnVectorView(q1.data);
    _expectedReducedDofsData[RigidSize::kAll + RigidSize::kRot] = angle2;
    _expectedReducedDofsData[RigidSize::kAll + RigidSize::kRot + 1] = t3;

    // Compute world from bone
    DynamicArray<TransformRT> txWs(4);
    txWs[0] = _restTransforms[0].parentFromOuter * txJs[0] * _restTransforms[0].innerFromBone;
    for (int i = 1; i < 4; ++i) {
      txWs[i] = txWs[i - 1] * _restTransforms[i].parentFromOuter * txJs[i] *
          _restTransforms[i].innerFromBone;
    }

    // Define expected full space data
    _expectedFullDofsData.resize(4 * RigidSize::kAll);
    for (int i = 0, offset = 0; i < 4; ++i, offset += RigidSize::kAll) {
      auto fullDofs = AsView(_expectedFullDofsData).Slice<RigidSize::kAll>(offset, RigidSize::kAll);
      TransformToRawPose(txWs[i], fullDofs);
    }
  }
};

/**************************************************************************************
  Tests for articulated body
**************************************************************************************/
TEST_F(ArticulatedBodyTest, Articulated_Initialization) {
  // Get registry
  ecs::Registry& reg = GetRegistry();

  // Collect components
  auto const& groupMembers = reg.get<CGroupMembers const>(_eAC);
  auto const& fullDofs = reg.get<CArticulatedFullPose const>(_eAC);

  // Compose full dofs from rigid actor states
  DynamicArray<real> expectedFullDofs(groupMembers.actors.size() * RigidSize::kAll);
  int offset = 0;
  for (auto aE : groupMembers.actors) {
    auto const& rbState = reg.get<CRigidState<TimeStep::Current> const>(aE).value;
    TransformToRawPose(
        rbState, AsView(expectedFullDofs).Slice<RigidSize::kAll>(offset, RigidSize::kAll));
    offset += RigidSize::kAll;
  }

  // Compare full dofs after initialization
  EXPECT_SPAN_EQ(fullDofs.value.GetConstSpan(), MakeSpan(expectedFullDofs));
}

TEST_F(ArticulatedBodyTest, Articulated_EntitySetSolution) {
  // Get registry
  ecs::Registry& reg = GetRegistry();

  // Collect components
  auto const& bodyShape = reg.get<CArticulatedBodyShape const>(_eAC);
  auto const& poseInfo = reg.get<CArticulatedJointPoseInfo const>(_eAC);
  auto const& parents = reg.get<CArticulatedParents const>(_eAC);
  auto const& restTransforms = reg.get<CArticulatedRestTransforms const>(_eAC);
  auto const& rootTransform = reg.get<CRootTransform const>(_eAC);
  auto& reducedPose = reg.get<CArticulatedReducedPose<TimeStep::Current>>(_eAC);
  auto& jointTransforms = reg.get<CArticulatedJointTransforms<TimeStep::Current>>(_eAC);
  auto& linkTransforms = reg.get<CArticulatedLinkTransforms<TimeStep::Current>>(_eAC);
  auto& fullDofs = reg.get<CArticulatedFullPose>(_eAC);

  // Call EntitySetSolution
  Span<real> expectedReducedSolSpan = MakeSpan(_expectedReducedDofsData);
  mochi::articulated::compound::EntitySetSolution(
      AsConstView(expectedReducedSolSpan),
      {},
      bodyShape,
      poseInfo,
      parents,
      restTransforms,
      rootTransform,
      reducedPose,
      jointTransforms,
      linkTransforms,
      fullDofs);

  // Compare reduced dofs after EntitySetSolution
  EXPECT_TRUE(test::NearEqualSpan(reducedPose.value.GetConstSpan(), expectedReducedSolSpan));

  // Compare full dofs after EntitySetSolution
  EXPECT_TRUE(test::NearEqualSpan(fullDofs.value.GetConstSpan(), MakeSpan(_expectedFullDofsData)));
}

TEST_F(ArticulatedBodyTest, Articulated_EntityGetSolution) {
  // Get registry
  ecs::Registry& reg = GetRegistry();

  // Collect components
  auto& reducedPose = reg.get<CArticulatedReducedPose<TimeStep::Current>>(_eAC);
  Span<real> reducedPoseSpan = reducedPose.value.GetSpan();
  std::ranges::copy(_expectedReducedDofsData, reducedPoseSpan.begin());

  // Call EntityGetSolution
  DynamicArray<real> solData(_expectedReducedDofsData.size());
  Span<real> solSpan = MakeSpan(solData);
  mochi::articulated::compound::EntityGetSolution(AsView(solSpan), {}, reducedPose);

  // Compare reduced dofs after EntityGetSolution
  EXPECT_SPAN_EQ(solSpan, reducedPoseSpan);
}

TEST_F(ArticulatedBodyTest, Articulated_EntityPostNewSolution) {
  // Get registry
  ecs::Registry& reg = GetRegistry();

  // Collect components
  auto& articulatedProps = reg.get<CArticulatedProps>(_eAC);

  // Create problem object
  ColumnVector<real> solution(articulatedProps.reducedPoseDim);
  Span solSpan = solution.GetSpan();
  memcpy(
      solSpan.data(),
      _expectedReducedDofsData.data(),
      sizeof(real) * articulatedProps.reducedPoseDim);
  SnleProblem<real> problem;
  problem.solution.Reset(solution);

  // Call EntityPostNewSolution
  ecs::InvokeOnEntity(
      mochi::articulated::compound::EntityPostNewSolution,
      reg,
      _eAC,
      AsConstView(problem.solution));

  // Compare reduced dofs after EntityPostNewSolution
  auto& reducedPose = reg.get<CArticulatedReducedPose<TimeStep::Current>>(_eAC);
  Span<real> expectedReducedSolSpan = MakeSpan(_expectedReducedDofsData);
  Span<real const> reducedSolSpan = reducedPose.value.GetConstSpan();
  EXPECT_SPAN_EQ(reducedSolSpan, expectedReducedSolSpan);

  // Compare full dofs after EntityPostNewSolution
  auto& fullDofs = reg.get<CArticulatedFullPose>(_eAC);
  Span<real> expectedFullSolSpan = MakeSpan(_expectedFullDofsData);
  Span<real const> fullDofsSpan = fullDofs.value.GetConstSpan();
  EXPECT_TRUE(test::NearEqualSpan(fullDofsSpan, expectedFullSolSpan));
}

// Test whether the data in CArticulatedLinkTransforms, the per-link rigid state and the links' DoF
// values are in sync.
TEST_F(ArticulatedBodyTest, Articulated_LinkTransformsInSync) {
  auto runChecks = [&]() {
    ecs::Registry& reg = GetRegistry();
    auto const& skeletonPoseCurr =
        reg.get<CArticulatedLinkTransforms<TimeStep::Current> const>(_eAC);
    auto const& groupMembers = reg.get<CGroupMembers const>(_eAC);
    Double3 const rootTranslation =
        reg.get<CRootTransform const>(_eAC).GetPreciseWorldFromLocal().translation;
    for (int i = 0; i < isize(groupMembers.actors); ++i) {
      ecs::Entity aE = groupMembers.actors[i];
      auto const& rbState = reg.get<CRigidState<TimeStep::Current> const>(aE).value;
      EXPECT_EQ(skeletonPoseCurr[i].GetRotation(), rbState.GetRotation());
      EXPECT_EQ(skeletonPoseCurr[i].GetTranslation(), rbState.GetTranslation());

      std::array<real, RigidSize::kDAll> dofs{};
      _scene->GetActor(GetActorHandle(aE, _scene->GetHandle()))
          ->GetDofValues({}, dofs, test::ExpectOK{});
      EXPECT_NEAR_EQ(
          Rebase(skeletonPoseCurr[i].GetTranslation(), rootTranslation, /*to=*/{}),
          (Real3{dofs[0], dofs[1], dofs[2]}));
      EXPECT_NEAR_EQ(rbState.GetRotation().ToRotationVector(), (Real3{dofs[3], dofs[4], dofs[5]}));
    }
  };

  // Compare at initialization.
  runChecks();

  // Compare after a step, in an island that also holds rigid actors other than the links.
  _scene->SetForceSingleIsland(true);
  _scene->Step(1e-2_r);
  runChecks();

  auto const& reg = GetRegistry();
  auto const& descendants =
      reg.get<CIslandDescendants const>(reg.get<CIslandMemberInfo const>(_eAC).island);
  auto const& links = reg.get<CGroupMembers const>(_eAC).actors;
  EXPECT_GT(descendants.rigidActors.size(), links.size());
  EXPECT_EQ(links, descendants.articulatedLinkActors);

  // Compare after moving and rotating the root, so that world and root-relative values differ. The
  // links' state origin is the new root translation, and their previous states keep their world
  // centers of mass.
  ecs::Entity const link = links.back();
  Double3 const prevCom = GetWorldCom<TimeStep::Previous>(reg, link);
  TransformRT const worldFromRoot{
      Quaternion::FromRotationVector(Real3{0.1_r, 0.2_r, 0.3_r}), Real3{1_r, 2_r, 3_r}};
  auto* actor = _scene->GetActor(GetActorHandle(_eAC, _scene->GetHandle()));
  actor->SetRootTransform(worldFromRoot, test::ExpectOK{});
  runChecks();
  EXPECT_EQ(
      StaticCast<Double3>(worldFromRoot.GetTranslation()),
      reg.get<CRootTransform const>(link).GetStateOrigin());
  EXPECT_NEAR_TOL(prevCom, GetWorldCom<TimeStep::Previous>(reg, link), 1e-6);

  // Cycles of getting and setting the links far from the origin keep the joints.
  actor->SetRootTransform(
      TransformRT{worldFromRoot.GetRotation(), Real3{120.7_r, 2_r, 3_r}}, test::ExpectOK{});
  DynamicArray<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  DynamicArray<TransformRT> worldFromLinks(links.size());
  for (int i = 0; i < 100; ++i) {
    actor->GetArticulatedLinkTransforms(worldFromLinks, test::ExpectOK{});
    actor->SetArticulatedPoseFromLinks(worldFromLinks, test::ExpectOK{});
  }
  DynamicArray<real> cycledPose(pose.size());
  actor->GetArticulatedPose(cycledPose, test::ExpectOK{});
  EXPECT_TRUE(test::NearEqualSpan(pose, cycledPose, 1e-5_r));
}

// Guards link-authored pose projection from republishing off-manifold transforms.
TEST_F(ArticulatedBodyTest, SetPoseFromLinksPublishesCanonicalPose) {
  auto* actor = _scene->GetActor(GetActorHandle(_eAC, _scene->GetHandle()));
  ASSERT_NE(nullptr, actor);
  actor->AddArticulatedPoseController({}, test::ExpectOK{});

  DynamicArray<TransformRT> requested(4);
  actor->GetArticulatedLinkTransforms(requested, test::ExpectOK{});

  int constexpr kRevoluteLink = 2;
  int constexpr kParentLink = 1;
  // Turn the whole body, so that the links' centers of mass turn about their roots.
  TransformRT const turn{Quaternion::FromRotationVector(Real3{0.3_r, -0.2_r, 0.5_r})};
  for (TransformRT& link : requested) {
    link = turn * link;
  }
  Real3 const worldAxis = requested[kParentLink].GetRotation() * _jointAxes[kRevoluteLink];
  requested[kRevoluteLink].SetRotation(
      Quaternion::FromRotationVector(0.25_r * worldAxis) * requested[kRevoluteLink].GetRotation());
  requested[kRevoluteLink].SetTranslation(
      requested[kRevoluteLink].GetTranslation() + Real3{0_r, 2_r, 0_r});

  actor->SetArticulatedPoseFromLinks(requested, test::ExpectOK{});

  DynamicArray<TransformRT> canonical(requested.size());
  actor->GetArticulatedLinkTransforms(canonical, test::ExpectOK{});
  EXPECT_FALSE(NearEqual(canonical[kRevoluteLink], requested[kRevoluteLink], kTolerance));
  EXPECT_TRUE(EquivalentRotation(
      requested[kRevoluteLink].GetRotation(), canonical[kRevoluteLink].GetRotation(), kTolerance));

  // The pose controller targets the same joint positions, so it doesn't load the joints.
  DynamicArray<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  DynamicArray<real> targetPose(pose.size());
  actor->GetArticulatedTargetPose(targetPose, test::ExpectOK{});
  EXPECT_TRUE(
      test::NearEqualSpan(
          MakeConstSpan(pose),
          MakeConstSpan(targetPose),
          16_r * std::numeric_limits<real>::epsilon()));
  actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});

  DynamicArray<TransformRT> replayed(requested.size());
  actor->GetArticulatedLinkTransforms(replayed, test::ExpectOK{});
  for (int i = 0; i < isize(canonical); ++i) {
    EXPECT_TRUE(NearEqual(canonical[i], replayed[i], kTolerance));
  }
}

static void Compare(MatrixView<real const> a, MatrixView<real const> b, real tol = 1e-2_r) {
  real normMax = Max(a.Norm(), b.Norm());
  if (normMax > 1e-6_r) {
    real normDiff = Matrix<real>(a - b).Norm();
    EXPECT_NEAR(normDiff / normMax, 0_r, tol);
  }
}

/**************************************************************************************
  ArticulatedBodyDynamicsTest - Test fixture for articulated body dynamics (velocities and forces)
**************************************************************************************/

class ArticulatedBodyDynamicsTest : public test::MochiSceneTestBase {
 protected:
  ShapeHandle _cubeShape;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp(); // call down
    _scene->SetGravity(kDefaultGravity);
    _scene->EnableLayerContactSymmetric("Articulated", "Articulated", false, test::ExpectOK{});

    auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube();
    _cubeShape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
  }

  Actor* CreateActor(
      Span<ArticulatedJointType const> joints,
      real dampingCoeff,
      real inertiaCoeff,
      real frictionCoeff) {
    return test::CreateUnitCubeChain(
        _scene, _cubeShape, joints, dampingCoeff, inertiaCoeff, frictionCoeff);
  }

  void TestGetVelocity(Span<ArticulatedJointType const> joints) {
    // Rationale of the test:
    // 1. Set an initial state.
    // 2. Set a target state via Dirichlet BCs.
    // 3. Define the expected velocity by finite differences.
    // 4. Run a step.
    // 5. Get the velocity and compare to the expected velocity.
    // Error should be very small.

    auto generator = mochi::RandomGenerator(20);
    real constexpr kDt = 1e-2_r;

    // Create articulated-body actor
    Actor* actor = CreateActor(joints, 0_r, 0_r, 0_r);
    auto const numDofs = actor->GetNumDofs();
    DynamicArray<int> inds(numDofs);
    std::iota(inds.begin(), inds.end(), 0);

    // Define random velocity and initial state
    DynamicArray<real> previous(numDofs);
    DynamicArray<real> vel(numDofs);
    SetRandom(generator, -1_r, 1_r, MakeSpan(previous));
    SetRandom(generator, -1_r, 1_r, MakeSpan(vel));

    // Set initial state
    actor->SetArticulatedPoseFromJoints(previous, test::ExpectOK{});

    // Compute target state from previous state and velocity
    DynamicArray<real> delta(numDofs);
    AsView(delta) = kDt * AsConstView(vel);
    DynamicArray<real> target(numDofs);
    actor->AddArticulatedDeltaToPose(previous, delta, target, test::ExpectOK{});

    // Check that we obtain the same delta when computing the difference. Poses are about 1 and
    // deltas about kDt, so a few roundings of the pose limit the relative accuracy of the delta to
    // a few epsilon / kDt.
    DynamicArray<real> deltaTest(numDofs);
    actor->ComputeArticulatedPoseDelta(previous, target, deltaTest, test::ExpectOK{});
    Compare(
        AsConstView(delta), AsConstView(deltaTest), 4 * std::numeric_limits<real>::epsilon() / kDt);

    // Set target state as Dirichlet BCs and run one step
    actor->AddBoundaryConditionDofsWorld(inds, target, test::ExpectOK{});
    _scene->Step(kDt);

    // Get velocity and test
    DynamicArray<real> velTest(numDofs);
    actor->GetArticulatedJointVelocities(velTest, test::ExpectOK{});
    Compare(AsConstView(vel), AsConstView(velTest), 1e-3_r);

    _scene->DestroyActor(actor->GetHandle());
  }

  void TestSetVelocity(Span<ArticulatedJointType const> joints) {
    // Rationale of the test:
    // 1. Set an initial state.
    // 2. Set an initial velocity.
    // 3. Run a small step.
    // 4. Get the current velocity and compare to the initial velocity.
    // There should be some error due to acceleration.

    auto generator = mochi::RandomGenerator(20);
    real constexpr kDt = 1e-3_r;

    // Create articulated-body actor
    Actor* actor = CreateActor(joints, 0_r, 0_r, 0_r);
    auto const numDofs = actor->GetNumDofs();
    DynamicArray<int> inds(numDofs);
    std::iota(inds.begin(), inds.end(), 0);

    // Define random velocity and initial state
    DynamicArray<real> pose(numDofs);
    DynamicArray<real> vel(numDofs);
    SetRandom(generator, -1_r, 1_r, MakeSpan(pose));
    SetRandom(generator, -1_r, 1_r, MakeSpan(vel));

    // Set initial state and velocity; run one step
    actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
    actor->SetArticulatedJointVelocities(vel, test::ExpectOK{});
    _scene->Step(kDt);

    // Get velocity and test
    DynamicArray<real> velTest(numDofs);
    actor->GetArticulatedJointVelocities(velTest, test::ExpectOK{});
    real normVel = AsConstView(vel).Norm();
    real normVelTest = AsConstView(velTest).Norm();
    ColumnVector<real> diff = AsConstView(vel) - AsConstView(velTest);
    real normDiff = diff.Norm();
    EXPECT_NEAR(normDiff / Max(normVel, normVelTest), 0_r, 1.1e-2_r);

    _scene->DestroyActor(actor->GetHandle());
  }

  template <
      typename SystemT,
      typename ActorSetupCallbackT = std::nullptr_t,
      bool = ecs::details::kCompleteSystemParams<SystemT>>
  void TestJointForces(
      SystemT system,
      Span<ArticulatedJointType const> joints,
      bool testHessian,
      bool useNewtonEulerInertia,
      real residualTol = 1e-2_r,
      ActorSetupCallbackT actorSetupCallback = nullptr) {
    auto generator = mochi::RandomGenerator(20);
    real constexpr kNearWrapAround = 0.575_r * kPI;
    real constexpr kVel = 10_r;
    real constexpr kEps = 1e-3_r;
    real constexpr kOneOverTwoEps = 1_r / (2_r * kEps);

    AssemblyParams const paramsObjAndRes{.assemObj = true, .assemRes = true};
    AssemblyParams const paramsAll{
        .assemObj = true,
        .assemRes = true,
        .assemDRes = true,
        .psdDRes = false,
        .fittedSaturationHessian = SaturationHessianParams::All(false)};

    // Validate that kNearWrapAround does not produce wrap around
    Vec4r nearWrapAround{kNearWrapAround};
    EXPECT_EQ(nearWrapAround, RotVectorPiCap(kNearWrapAround));

    // Validate that the default time step produces wrap-around on some rotation vector
    real constexpr kDt = CSceneTime::kDefaultTimeStep;
    Vec4r wrapAround = nearWrapAround + Vec4r{kVel * kDt};
    EXPECT_NE(wrapAround, RotVectorPiCap(wrapAround));

    // Create articulated-body actor
    real constexpr kDamping = 1_r;
    real constexpr kInertia = 1_r;
    real constexpr kFriction = 2_r;
    Actor* actor = CreateActor(joints, kDamping, kInertia, kFriction);
    auto entity = GetEntity(actor->GetHandle());
    auto& registry = GetRegistry();

    // Add external forces
    auto const numDofs = actor->GetNumDofs();
    DynamicArray<int> dofIndices(numDofs);
    std::iota(dofIndices.begin(), dofIndices.end(), 0);
    DynamicArray<real> forceValues = RandomVector(generator, numDofs);
    actor->SetExternalForcesOnDofs(dofIndices, forceValues, test::ExpectOK{});

    // Enable/disable Newton-Euler inertia
    experimental::EnableNewtonEulerInertia(actor, useNewtonEulerInertia, test::ExpectOK{});

    // Call optional actor setup callback (e.g., to add transmissions)
    if constexpr (!std::is_same_v<ActorSetupCallbackT, std::nullptr_t>) {
      actorSetupCallback(actor);
    }

    // Fetch relevant components.
    auto& actorSnle = registry.get<CActorSnle>(entity);
    EXPECT_TRUE(actorSnle.UseReduced());
    MOCHI_ASSERT(
        std::holds_alternative<Matrix<real>>(actorSnle.reducedDResidual),
        "Expected dense storage.");
    auto const* jointsData =
        registry.get<CArticulatedBodyShape const>(entity).shape->GetJointsData();

    // Generate test poses: zero, random, near wrap-around.
    std::array<DynamicArray<real>, 3> testPoses = {
        {DynamicArray<real>(numDofs, 0_r),
         RandomVector(generator, numDofs),
         DynamicArray<real>(numDofs, kNearWrapAround)}};

    // Generate a random velocity
    DynamicArray<real> testVel = RandomVector(generator, numDofs);

    // Setup time integrator.
    auto& intState = registry.get<CTimeIntegratorState>(entity);
    intState.dtStage = kDt;
    intState.dtFromStepStart = kDt;

    // Delta and pose vectors
    ColumnVector<real> delta(numDofs);
    delta.SetZero();
    ColumnVector<real> perturbedPose(numDofs);

    // Perform a consistency test - Ensure the approximate Hessians agree with their
    // analytical counterparts.
    for (auto const& testPose : testPoses) {
      // Set the desired pose and velocity
      actor->SetArticulatedPoseFromJoints(testPose, test::ExpectOK{});
      actor->SetArticulatedJointVelocities(testVel, test::ExpectOK{});

      // Simulate a step, which produces a small deviation between the current and stage-start
      // poses.
      _scene->Step(kDt);
      DynamicArray<real> refPose(testPose.size());
      actor->GetArticulatedPose(refPose, test::ExpectOK{});

      // Pose setters drop the joint friction anchors of the step, so they are restored after each.
      auto& frictionAnchors = registry.get<CArticulatedJointFrictionAnchors>(entity).value;
      ColumnVector<real> const stepFrictionAnchors = frictionAnchors.Duplicate();
      auto restoreFrictionAnchors = [&]() {
        frictionAnchors.Resize(stepFrictionAnchors.Rows());
        frictionAnchors = stepFrictionAnchors;
      };

      // Evaluate gradient and Hessian at current state.
      actorSnle.objective = 0.0;
      actorSnle.reducedResidual.SetZero();
      std::get<Matrix<real>>(actorSnle.reducedDResidual).SetZero();
      ecs::InvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
          system, registry, entity, std::cref(paramsAll));
      [[maybe_unused]] double obj = actorSnle.objective;
      ColumnVector<real> res = actorSnle.reducedResidual.Duplicate();
      Matrix<real> const dres = std::get<Matrix<real>>(actorSnle.reducedDResidual).Duplicate();

      // Approximate gradient and Hessian with central finite differences.
      ColumnVector<real> resFD = res.Duplicate();
      Matrix<real> dresFD = dres.Duplicate();

      auto evaluate = [&]() {
        actor->AddArticulatedDeltaToPose(refPose, delta, perturbedPose, test::ExpectOK{});
        actor->SetArticulatedPoseFromJoints(perturbedPose, test::ExpectOK{});
        restoreFrictionAnchors();
        actorSnle.objective = 0.0;
        actorSnle.reducedResidual.SetZero();
        ecs::InvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
            system, registry, entity, std::cref(paramsObjAndRes));
      };

      for (auto i = 0; i < numDofs; ++i) {
        delta[i] = kEps;
        evaluate();
        auto objFwd = actorSnle.objective;
        auto resFwd = actorSnle.reducedResidual.Duplicate();
        articulated::TransportInputOfLieJacobian(
            jointsData->jointTypes, jointsData->dofInfo, delta, resFwd.Transpose());

        delta[i] = -kEps;
        evaluate();
        auto objBwd = actorSnle.objective;
        auto resBwd = actorSnle.reducedResidual.Duplicate();
        articulated::TransportInputOfLieJacobian(
            jointsData->jointTypes, jointsData->dofInfo, delta, resBwd.Transpose());

        resFD(i) = kOneOverTwoEps * (objFwd - objBwd);
        dresFD.Col(i) = kOneOverTwoEps * (resFwd - resBwd);
        delta[i] = 0_r;
      }

      // Compare approximate and analytical gradient and Hessian.
      Compare(resFD, res, residualTol);
      if (testHessian) {
        // For external forces the analytical Hessian is zero, so there's no point in comparing to
        // finite differences.
        Compare(dresFD, dres);
      }
    }

    _scene->DestroyActor(actor->GetHandle());
  }
};

/**************************************************************************************
  Tests for articulated body dynamics (velocities and forces)
**************************************************************************************/

namespace {
std::array<DynamicArray<ArticulatedJointType>, 6> kBodies = {
    {{ArticulatedJointType::Spherical},
     {ArticulatedJointType::Free, ArticulatedJointType::Revolute},
     {ArticulatedJointType::Revolute, ArticulatedJointType::Spherical},
     {ArticulatedJointType::Free, ArticulatedJointType::Spherical, ArticulatedJointType::Revolute},
     {ArticulatedJointType::Free, ArticulatedJointType::Prismatic, ArticulatedJointType::Prismatic},
     {ArticulatedJointType::Free,
      ArticulatedJointType::Spherical,
      ArticulatedJointType::Revolute,
      ArticulatedJointType::Spherical}}};
}

TEST_F(ArticulatedBodyDynamicsTest, GetArticulatedJointVelocities) {
  for (auto const& body : kBodies) {
    TestGetVelocity(body);
  }
}

TEST_F(ArticulatedBodyDynamicsTest, SetArticulatedJointVelocities) {
  for (auto const& body : kBodies) {
    TestSetVelocity(body);
  }
}

// GetArticulatedRootDofsFromLinkTransform gives the root DoFs that place a Free root link at a
// world transform, whatever the actor's root transform. Other root joint types, nested link actors
// and rigid actors are refused.
TEST_F(ArticulatedBodyDynamicsTest, GetArticulatedRootDofsFromLinkTransform) {
  auto generator = mochi::RandomGenerator(7);
  TransformRT const worldFromRootLink{
      Quaternion::FromAxisAngle(Normalize(Real3{-1_r, 0.5_r, 2_r}), 1.3_r),
      Real3{-0.4_r, 1.2_r, 0.6_r}};
  // The root joint frames are rotated and offset, so every factor of the root joint motion matters.
  auto createActor = [&](ArticulatedJointType root) {
    ArticulatedActorParams params;
    params.joints.resize(2);
    params.links.resize(2);
    params.joints[0].type = root;
    params.joints[0].parentLinkFromJoint = TransformRT{
        Quaternion::FromAxisAngle(Normalize(Real3{0.2_r, -1_r, 0.5_r}), 0.9_r),
        Real3{1_r, 1_r, 1_r}};
    params.joints[1].type = ArticulatedJointType::Revolute;
    params.links[0].parentJointFromLink = TransformRT{
        Quaternion::FromAxisAngle(Normalize(Real3{-0.3_r, 0.4_r, 1_r}), 0.5_r),
        Real3{0.2_r, -0.1_r, 0.3_r}};
    for (int i = 0; i < 2; ++i) {
      params.joints[i].axis = Real3{1_r, 0_r, 0_r};
      params.links[i].parentLink = i - 1;
      params.links[i].shape = _cubeShape;
      params.links[i].layer = "Articulated";
      params.links[i].colliderType = ColliderType::Box;
    }
    Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
    actor->SetRootTransform(
        TransformRT{
            Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), 0.7_r),
            Real3{0.3_r, -0.7_r, 1.1_r}},
        test::ExpectOK{});
    return actor;
  };

  {
    SCOPED_TRACE("Free root");
    Actor* actor = createActor(ArticulatedJointType::Free);
    DynamicArray<real> pose(actor->GetNumDofs());
    DynamicArray<TransformRT> worldFromLinks(2);
    DynamicArray<real> rootDofs(6);

    // At a pose, the root link gives back the pose's root DoFs.
    SetRandom(generator, -1_r, 1_r, MakeSpan(pose));
    actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
    actor->GetArticulatedLinkTransforms(worldFromLinks, test::ExpectOK{});
    GetArticulatedRootDofsFromLinkTransform(actor, worldFromLinks[0], rootDofs, test::ExpectOK{});
    for (int i = 0; i < 6; ++i) {
      EXPECT_NEAR(rootDofs[i], pose[i], 1e-4_r) << "root DoF " << i;
    }

    // The root DoFs of any transform place the root link on it.
    GetArticulatedRootDofsFromLinkTransform(actor, worldFromRootLink, rootDofs, test::ExpectOK{});
    std::ranges::copy(rootDofs, pose.begin());
    actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
    actor->GetArticulatedLinkTransforms(worldFromLinks, test::ExpectOK{});
    EXPECT_TRUE(NearEqual(worldFromLinks[0], worldFromRootLink, 1e-4_r));

    DynamicArray<real> tooShort(5);
    GetArticulatedRootDofsFromLinkTransform(
        actor, worldFromRootLink, tooShort, test::ExpectNotOK{});
    Actor const* rootLink = _scene->GetActor(actor->GetNestedLinkActors(test::ExpectOK{})[0]);
    GetArticulatedRootDofsFromLinkTransform(
        rootLink, worldFromRootLink, rootDofs, test::ExpectNotOK{});
    _scene->DestroyActor(actor->GetHandle());
  }

  for (ArticulatedJointType const root :
       {ArticulatedJointType::Spherical,
        ArticulatedJointType::Revolute,
        ArticulatedJointType::Prismatic,
        ArticulatedJointType::Hard}) {
    SCOPED_TRACE(static_cast<int>(root));
    Actor* actor = createActor(root);
    ArticulatedShapeInfo const shapeInfo = actor->GetArticulatedShapeInfo(test::ExpectOK{});
    DynamicArray<real> rootDofs(shapeInfo.dofInfo[0].GetSize());
    GetArticulatedRootDofsFromLinkTransform(
        actor, worldFromRootLink, rootDofs, test::ExpectNotOK{});
    _scene->DestroyActor(actor->GetHandle());
  }

  RigidActorParams rigidParams;
  rigidParams.shape = _cubeShape;
  rigidParams.colliderType = ColliderType::Box;
  Actor* rigid = _scene->CreateRigidActor(rigidParams, test::ExpectOK{});
  DynamicArray<real> rigidDofs(6);
  GetArticulatedRootDofsFromLinkTransform(rigid, worldFromRootLink, rigidDofs, test::ExpectNotOK{});
}

// Checks that a revolute joint velocity stores rate * axis in omega, with zero vcom and vsym.
static void
ExpectRevoluteJointVelocity(RigidBodyVel const& jointVel, Real3 const& axis, real rate) {
  ASSERT_FALSE(jointVel.IsVSymDirty());
  ColumnVector<real, RigidBodyVel::kRawSize> raw;
  jointVel.ToRawValues(raw);
  real const tol = 1e-5_r * Max(1_r, Abs(rate));
  for (int k = 0; k < 3; ++k) {
    EXPECT_EQ(raw[k], 0_r) << "vcom[" << k << "]";
    EXPECT_NEAR(raw[4 + k], rate * axis[k], tol) << "omega[" << k << "]";
  }
  for (int k = 8; k < RigidBodyVel::kRawSize; ++k) {
    EXPECT_EQ(raw[k], 0_r) << "vsym entry " << k - 8;
  }
}

// A revolute joint velocity is the exact angle rate, even for large per-step rotations where the
// finite-step rotation velocity sin(dtheta) / h would differ noticeably.
TEST_F(ArticulatedBodyDynamicsTest, RevoluteJointVelocityIsExactAngleRate) {
  auto solverParams = _scene->GetSolverParams();
  solverParams.integrationMethod = IntegrationMethod::BackwardEuler;
  _scene->SetSolverParams(solverParams, test::ExpectOK{});

  std::array const joints{ArticulatedJointType::Revolute};
  real constexpr kDt = 1e-2_r;
  real constexpr kAngleStep = 0.8_r;
  Actor* actor = CreateActor(joints, 0_r, 0_r, 0_r);
  std::array<real, 1> pose{0.3_r};
  actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});

  pose[0] += kAngleStep;
  std::array const inds{0};
  actor->AddBoundaryConditionDofsWorld(inds, pose, test::ExpectOK{});
  _scene->Step(kDt);

  real constexpr kRate = kAngleStep / kDt;
  std::array<real, 1> vel{};
  actor->GetArticulatedJointVelocities(vel, test::ExpectOK{});
  EXPECT_NEAR(vel[0], kRate, 1e-5_r * kRate);
  auto const& jointVels =
      GetRegistry()
          .get<CArticulatedJointVels<TimeStep::Current> const>(GetEntity(actor->GetHandle()))
          .value;
  ExpectRevoluteJointVelocity(jointVels[0], Real3{1_r, 0_r, 0_r}, kRate);

  _scene->DestroyActor(actor->GetHandle());
}

// Setting a revolute joint velocity stores a clean velocity, so the step-start vsym update leaves
// it unchanged.
TEST_F(ArticulatedBodyDynamicsTest, SetRevoluteJointVelocityHasZeroVSym) {
  std::array const joints{ArticulatedJointType::Free, ArticulatedJointType::Revolute};
  Actor* actor = CreateActor(joints, 0_r, 0_r, 0_r);
  auto const numDofs = actor->GetNumDofs();
  DynamicArray<real> vel(numDofs, 0.5_r);
  real constexpr kRevoluteRate = 30_r;
  vel.back() = kRevoluteRate;
  actor->SetArticulatedJointVelocities(vel, test::ExpectOK{});

  auto const& jointVels =
      GetRegistry()
          .get<CArticulatedJointVels<TimeStep::Current> const>(GetEntity(actor->GetHandle()))
          .value;
  ExpectRevoluteJointVelocity(jointVels[1], Real3{1_r, 0_r, 0_r}, kRevoluteRate);

  _scene->DestroyActor(actor->GetHandle());
}

// Between steps, the old and current targets of a pose controller, and those of its constraints,
// hold the targets at the start and at the end of the last step. A target velocity starts the step
// at the current target moved back by the velocity.
TEST_F(ArticulatedBodyDynamicsTest, PoseControllerTargetMotionOfLastStepIsKept) {
  real constexpr kDt = 1e-2_r;
  std::array const joints{ArticulatedJointType::Revolute};
  Actor* actor = CreateActor(joints, 0_r, 0_r, 0_r);
  PoseControllerParams params;
  params.jointTracking = {PoseTrackingParams{.stiffness = 1e3_r, .damping = 1e2_r}};
  actor->AddArticulatedPoseController(params, test::ExpectOK{});

  auto const& reg = GetRegistry();
  ecs::Entity const e = GetEntity(actor->GetHandle());
  auto const getOld = [&] {
    return reg.get<CControllerTarget<TimeStep::Previous>>(e).JointPose()[0];
  };
  auto const getCurrent = [&] {
    return reg.get<CControllerTarget<TimeStep::Current>>(e).JointPose()[0];
  };
  ecs::Entity jointConstraint = entt::null;
  for (auto const& c : reg.get<CControllerConstraints>(e).impl) {
    ecs::Entity const ce = GetEntity(c.constraint->GetHandle());
    if (reg.all_of<CConstraintTarget<real, TimeStep::Current>>(ce)) {
      jointConstraint = ce;
    }
  }
  ASSERT_TRUE(jointConstraint != entt::null);
  auto const getConstraintOld = [&] {
    return reg.get<CConstraintTarget<real, TimeStep::StageStart>>(jointConstraint).value;
  };
  auto const getConstraintCurrent = [&] {
    return reg.get<CConstraintTarget<real, TimeStep::Current>>(jointConstraint).value;
  };

  real const target0 = getCurrent();
  _scene->Step(kDt);
  EXPECT_EQ(target0, getOld());
  EXPECT_EQ(target0, getCurrent());

  std::array const target1{target0 + 0.3_r};
  actor->SetArticulatedTargetPose(target1, test::ExpectOK{});
  _scene->Step(kDt);
  EXPECT_EQ(target0, getOld());
  EXPECT_EQ(target1[0], getCurrent());
  EXPECT_EQ(target0, getConstraintOld());
  EXPECT_EQ(target1[0], getConstraintCurrent());

  std::array const velocity{2_r};
  actor->SetArticulatedTargetVelocity(velocity, test::ExpectOK{});
  _scene->Step(kDt);
  real const expectedOld = target1[0] - kDt * velocity[0];
  EXPECT_NEAR(expectedOld, getOld(), 1e-6_r);
  EXPECT_EQ(target1[0], getCurrent());
  EXPECT_NEAR(expectedOld, getConstraintOld(), 1e-6_r);
  EXPECT_EQ(target1[0], getConstraintCurrent());

  _scene->DestroyActor(actor->GetHandle());
}

// A reset of the targets of a pose controller starts the next step at rest at the targets, so
// damping pulls with no force, also where forward kinematics does not round-trip the targets: link
// drives on a rotated root.
TEST_F(ArticulatedBodyDynamicsTest, PoseControllerResetStartsAtRest) {
  real constexpr kDt = 1e-2_r;
  PoseTrackingParams const drive{.stiffness = 0_r, .damping = 1e6_r};
  for (bool const prismatic : {false, true}) {
    std::array const joints{
        prismatic ? ArticulatedJointType::Prismatic : ArticulatedJointType::Revolute};
    Actor* actor = CreateActor(joints, 0_r, 0_r, 0_r);
    actor->SetRootTransform(
        TransformRT{
            Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), 0.7_r),
            Real3{0.3_r, -0.7_r, 1.1_r}},
        test::ExpectOK{});
    PoseControllerParams params;
    if (prismatic) {
      params.linkPosTracking = {drive};
    } else {
      params.linkRotTracking = {drive};
    }
    actor->AddArticulatedPoseController(params, test::ExpectOK{});
    actor->RegisterQuery(QueryType::ArticulatedControllerForce, test::ExpectOK{});
    std::array const dofs{0};
    std::array const pinnedPose{0_r};
    actor->AddBoundaryConditionDofsWorld(dofs, pinnedPose, test::ExpectOK{});

    // Targets spread over [0.011, 0.31], reset alternately by pose and by link transforms.
    for (int i = 0; i < 40; ++i) {
      std::array const target{0.0137_r * StaticCast<real>(i * 7 % 23) + 0.011_r};
      actor->SetArticulatedTargetPose(target, test::ExpectOK{});
      _scene->Step(kDt);
      if (i % 2 == 0) {
        std::array<TransformRT, 1> links;
        actor->GetArticulatedTargetLinkTransforms(links, test::ExpectOK{});
        actor->ResetArticulatedTargetLinkTransforms(links, test::ExpectOK{});
      } else {
        actor->ResetArticulatedTargetPose(target, test::ExpectOK{});
      }
      _scene->Step(kDt);
      EXPECT_EQ(0_r, actor->GetArticulatedControllerForce(test::ExpectOK{})[0]) << i;
    }

    // A quasistatic step ignores target velocities, so a reset there also starts at rest. A DIRK
    // preview, which uses the default time step after a quasistatic step, must not see the reset.
    std::array const resetPose{0.25_r};
    actor->ResetArticulatedTargetPose(resetPose, test::ExpectOK{});
    _scene->Step(std::numeric_limits<double>::infinity());
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::DIRK22);
    _scene->UpdateQueries(test::ExpectOK{});
    EXPECT_EQ(0_r, actor->GetArticulatedControllerForce(test::ExpectOK{})[0]);
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);

    _scene->DestroyActor(actor->GetHandle());
  }

  // For this chain far from the origin, the initial link targets match the world transforms
  // returned by GetArticulatedLinkTransforms. For joint targets, the root translation is added
  // after forward kinematics.
  ArticulatedJointParams const weld{
      .type = ArticulatedJointType::Hard,
      .parentLinkFromJoint = TransformRT{Real3{0.1_r, 0_r, 0_r}}};
  Actor* chain = test::CreateCubeTree(
      _scene,
      {{.type = ArticulatedJointType::Prismatic, .axis = kReal3XAxis},
       weld,
       weld,
       weld,
       {.type = ArticulatedJointType::Prismatic,
        .parentLinkFromJoint = weld.parentLinkFromJoint,
        .axis = kReal3XAxis}},
      {.worldFromRoot = TransformRT{Real3{150_r, 0_r, 0_r}}});
  chain->AddArticulatedPoseController({}, test::ExpectOK{});
  std::array<TransformRT, 5> links;
  chain->GetArticulatedLinkTransforms(links, test::ExpectOK{});
  std::array<TransformRT, 5> targets;
  chain->GetArticulatedTargetLinkTransforms(targets, test::ExpectOK{});
  EXPECT_EQ(links, targets);

  auto const expectTipTarget = [&](real expected) {
    chain->GetArticulatedTargetLinkTransforms(targets, test::ExpectOK{});
    EXPECT_NEAR(expected, targets.back().GetTranslation()[0], 2e-5_r);
  };

  chain->SetArticulatedTargetPose(std::array{0.5_r, 0.5_r}, test::ExpectOK{});
  expectTipTarget(151.4_r);
  SetArticulatedForceAndTargetPose(
      chain, Real3{}, std::array{ControlType::LinkRot}, std::array{0}, test::ExpectOK{});
  expectTipTarget(150.4_r);

  // A link target keeps joint targets that place links between float world positions.
  SetArticulatedForceAndTargetPose(
      chain,
      std::array{0.4_r, 0_r, 0_r, 0_r},
      std::array{ControlType::SingleDof, ControlType::LinkRot},
      std::array{0, 1},
      test::ExpectOK{});
  std::array<real, 2> targetPose{};
  chain->GetArticulatedTargetPose(targetPose, test::ExpectOK{});
  EXPECT_NEAR(0.4_r, targetPose[0], 1e-6_r);

  // Finite targets that overflow together fail, and keep the previous ones.
  real constexpr kMax = std::numeric_limits<real>::max();
  SetArticulatedForceAndTargetPose(
      chain,
      std::array{kMax, kMax, 0_r, 0_r, 0_r},
      std::array{ControlType::SingleDof, ControlType::SingleDof, ControlType::LinkRot},
      std::array{0, 1, 1},
      test::ExpectNotOK{});
  std::array<real, 2> keptPose{};
  chain->GetArticulatedTargetPose(keptPose, test::ExpectOK{});
  EXPECT_EQ(targetPose, keptPose);
}

// A pinned link drive with damping only pulls with damping times the target speed under every
// integrator, for a target velocity and for a target that moves between steps. Once the target
// stops, it pulls with no force.
TEST_F(ArticulatedBodyDynamicsTest, PoseControllerDampingFollowsTargetSpeedUnderEveryIntegrator) {
  real constexpr kDt = 1e-2_r;
  real constexpr kDamping = 1e2_r;
  real constexpr kSpeed = 2_r;
  for (int m = 0; m < static_cast<int>(IntegrationMethod::Count); ++m) {
    test::SetSceneIntegrationMethod(_scene, static_cast<IntegrationMethod>(m));
    std::array const joints{ArticulatedJointType::Prismatic};
    Actor* actor = CreateActor(joints, 0_r, 0_r, 0_r);
    PoseControllerParams params;
    params.linkPosTracking = {PoseTrackingParams{.stiffness = 0_r, .damping = kDamping}};
    actor->AddArticulatedPoseController(params, test::ExpectOK{});
    actor->RegisterQuery(QueryType::ArticulatedControllerForce, test::ExpectOK{});
    std::array const dofs{0};
    std::array const pinnedPose{0_r};
    actor->AddBoundaryConditionDofsWorld(dofs, pinnedPose, test::ExpectOK{});
    auto const force = [&] { return actor->GetArticulatedControllerForce(test::ExpectOK{})[0]; };
    for (int i = 0; i < kMaxIntegrationSteps; ++i) {
      _scene->Step(kDt);
    }

    std::array const velocity{kSpeed};
    actor->SetArticulatedTargetVelocity(velocity, test::ExpectOK{});
    _scene->Step(kDt);
    EXPECT_NEAR(kDamping * kSpeed, Abs(force()), 1e-3_r * kDamping * kSpeed);
    for (int i = 1; i <= 3; ++i) {
      std::array const target{kSpeed * kDt * StaticCast<real>(i)};
      actor->SetArticulatedTargetPose(target, test::ExpectOK{});
      _scene->Step(kDt);
      EXPECT_NEAR(kDamping * kSpeed, Abs(force()), 1e-3_r * kDamping * kSpeed) << i;
    }
    _scene->Step(kDt);
    EXPECT_EQ(0_r, force());

    _scene->DestroyActor(actor->GetHandle());
  }
}

// With dominant joint inertia, a freely spinning revolute joint keeps its angle rate. The
// single-dof inertia compares angle differences with the stored joint velocity, so a finite-step
// velocity sin(h * rate) / h would make the rate decay at every step. The joint inertia must
// dominate, because the link's own rigid inertia dissipates at this large rotation per step.
TEST_F(ArticulatedBodyDynamicsTest, RevoluteJointWithInertiaKeepsConstantRate) {
  _scene->SetGravity({});
  std::array const joints{ArticulatedJointType::Revolute};
  real constexpr kDt = 1e-2_r;
  real constexpr kRate = 50_r; // 0.5 rad per step
  real constexpr kJointInertia = 1e6_r;
  for (IntegrationMethod const method :
       {IntegrationMethod::BackwardEuler, IntegrationMethod::BDF2, IntegrationMethod::DIRK22}) {
    auto solverParams = _scene->GetSolverParams();
    solverParams.integrationMethod = method;
    _scene->SetSolverParams(solverParams, test::ExpectOK{});

    Actor* actor = CreateActor(joints, 0_r, kJointInertia, 0_r);
    std::array<real, 1> vel{kRate};
    actor->SetArticulatedJointVelocities(vel, test::ExpectOK{});
    for (int step = 0; step < 10; ++step) {
      _scene->Step(kDt);
    }
    actor->GetArticulatedJointVelocities(vel, test::ExpectOK{});
    EXPECT_NEAR(vel[0], kRate, 1e-2_r * kRate) << "method " << static_cast<int>(method);

    _scene->DestroyActor(actor->GetHandle());
  }
}

TEST_F(ArticulatedBodyDynamicsTest, DampingForces) {
  for (auto const& body : kBodies) {
    TestJointForces(
        articulated::compound::AssembleDampingForces,
        body,
        /* testHessian */ true,
        /* useNewtonEulerInertia */ false);
  }
}

TEST_F(ArticulatedBodyDynamicsTest, InertiaForces) {
  for (auto const& body : kBodies) {
    TestJointForces(
        articulated::compound::AssembleInertiaForces,
        body,
        /* testHessian */ true,
        /* useNewtonEulerInertia */ false);
  }
}

TEST_F(ArticulatedBodyDynamicsTest, InertiaForcesNewtonEuler) {
  for (auto const& body : kBodies) {
    TestJointForces(
        articulated::compound::AssembleInertiaForces,
        body,
        /* testHessian */ false,
        /* useNewtonEulerInertia */ true,
        /* residualTol */ 3e-2_r);
  }
}

TEST_IF_F(MOCHI_USE_DOUBLE_PRECISION, ArticulatedBodyDynamicsTest, FrictionForces) {
  for (auto const& body : kBodies) {
    TestJointForces(
        articulated::compound::AssembleFrictionForces,
        body,
        /* testHessian */ true,
        /* useNewtonEulerInertia */ false);
  }
}

// A failed Newton attempt is retried to fit the joint-friction Hessian only on islands with joint
// dry friction, its only reader. Other exact saturation Hessians still trigger the retry.
TEST_F(ArticulatedBodyDynamicsTest, RetriesForJointFrictionOnlyWithJointDryFriction) {
  // One Newton iteration, whose attempts each run one line-search iteration. Armijo with a
  // sufficient-decrease coefficient above 1/2 rejects full Newton steps on these nearly quadratic
  // merits, so every attempt fails and the line-search iterations count the attempts.
  auto solverParams = _scene->GetSolverParams();
  solverParams.nonLinearSolver.maxIter = 1;
  solverParams.nonLinearSolver.lineSearchType = LineSearchType::Armijo;
  solverParams.nonLinearSolver.lineSearchWolfe1 = 0.75_r;
  solverParams.nonLinearSolver.lineSearchMaxIter = 1;
  _scene->SetSolverParams(solverParams, test::ExpectOK{});

  auto const expectNewtonAttempts = [&](Actor* actor, int expected) {
    _scene->Step(1e-2_r);
    EXPECT_EQ(expected, _scene->GetSolverStats().maxLineSearchIters);
    _scene->DestroyActor(actor->GetHandle());
  };
  auto const createRigidActor = [&]() {
    return _scene->CreateRigidActor(
        {.shape = _cubeShape, .colliderType = ColliderType::None}, test::ExpectOK{});
  };
  expectNewtonAttempts(createRigidActor(), 1);
  std::array const joints{ArticulatedJointType::Revolute};
  expectNewtonAttempts(CreateActor(joints, 0_r, 0_r, /* frictionCoeff */ 0_r), 1);
  expectNewtonAttempts(CreateActor(joints, 0_r, 0_r, /* frictionCoeff */ 1e-3_r), 2);

  solverParams.experimentalEval.fittedSaturationHessian.contactFriction = false;
  _scene->SetSolverParams(solverParams, test::ExpectOK{});
  expectNewtonAttempts(createRigidActor(), 2);
}

// GetIslandNewtonParams marks the joint-friction pathway fitted on islands without joint dry
// friction, so no other term may read it: with every actor type, its Hessian choice changes exactly
// the dresiduals of islands with joint dry friction. Some island without joint dry friction must
// also have contact friction whose own Hessian choice matters, so that the test catches the scene's
// contact friction reading the joint-friction choice.
TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedBodyDynamicsTest,
    OnlyJointDryFrictionReadsJointFrictionHessianChoice) {
  auto [scene, agent] =
      test::CreateSceneActorTypes(_mochiContext, "ActorTypes", IntegrationMethod::BackwardEuler);
  // Gravity keeps the agent's joints moving against its pose controller, so that the fitted and
  // exact Hessians of its joint dry friction differ.
  DynamicArray<ArticulatedJointFrictionParams> friction(
      agent->GetArticulatedJointFrictionParams(test::ExpectOK{}));
  for (auto& params : friction) {
    params.coulomb = 1e-3_r;
  }
  agent->SetArticulatedJointFrictionParams(friction, test::ExpectOK{});
  test::AdvanceScene(scene, 3);

  auto& reg = test::GetRegistry(scene);
  bool contactFrictionChoiceMatters = false;
  for (ecs::Entity island : reg.view<CIslandDescendants const>()) {
    auto const& descendants = reg.get<CIslandDescendants const>(island);
    auto const assembleDResidual = [&](SaturationHessianParams const& fitted) {
      SnleProblemFunctions<real> functions;
      functions.assemble = [&](SnleProblem<real>& problem, AssemblyParams const& params) {
        solver::AssembleIslandPipeline(reg, island, params, problem);
      };
      auto const& dofInfo = reg.get<CIslandDofInfo const>(island);
      SnleProblem<real> problem(dofInfo.dofsSize, dofInfo.poseSize, std::move(functions));
      GetSolutions(problem.solution, reg, descendants.actors, /*baseOffset*/ 0);
      problem.UpdateDResidual(/*psdDRes*/ false, fitted);
      return ToMatrix(problem.GetDResidual());
    };
    auto const dResidual = assembleDResidual({});
    bool const readsJointFriction =
        articulated::HasJointDryFriction(reg, descendants.compoundActors);
    EXPECT_EQ(
        readsJointFriction,
        !test::NearEqualMatrices(dResidual, assembleDResidual({.jointFriction = true}), 0_r));
    contactFrictionChoiceMatters |= !readsJointFriction &&
        !test::NearEqualMatrices(dResidual, assembleDResidual({.contactFriction = false}), 0_r);
  }
  EXPECT_TRUE(contactFrictionChoiceMatters);
  _mochiContext->DestroyScene(scene);
}

TEST_F(ArticulatedBodyDynamicsTest, ExternalForces) {
  for (auto const& body : kBodies) {
    TestJointForces(
        articulated::compound::AssembleExternalForces,
        body,
        /* testHessian */ false,
        /* useNewtonEulerInertia */ false);
  }
}

// Along a step p, the central differences of E - N equal (F - g)·p, with N and g the energy and
// residual of the non-potential terms, here external torques and Newton-Euler inertia. Checked:
// - away from the stage-start rotations, where E only approximates the energy of these terms;
// - with the non-potential terms of objective-only assemblies, which later assemblies that
//   reuse the objective keep;
// - with a fixed DoF that p moves.
TEST_IF_F(
    MOCHI_USE_DOUBLE_PRECISION,
    ArticulatedBodyDynamicsTest,
    NonPotentialTermsLeaveAPotential) {
  auto generator = mochi::RandomGenerator(7);
  // Only the line searches that test the merit get the non-potential terms.
  auto solverParams = _scene->GetSolverParams();
  solverParams.nonLinearSolver.lineSearchType = LineSearchType::WolfeStrong;
  _scene->SetSolverParams(solverParams, test::ExpectOK{});
  // In one island, at nonzero offsets: a free anisotropic box under torques only, a copy spinning
  // with Newton-Euler inertia and no forces, and a tree whose links' DoF columns are not a prefix
  // of the DoFs, with armature and a fixed revolute DoF, spinning with Newton-Euler inertia under
  // forces on every DoF and on every link but the last. The box reports torques only, the copy and
  // the last link Newton-Euler only, and the other links both. Only the copy has a gyroscopic term:
  // the tree's cubes and armature are isotropic.
  auto [coordinates, connectivity] = test::CreateMinimalTetMeshUnitCube(Real3{1_r, 2_r, 0.5_r});
  RigidActorParams boxParams;
  boxParams.shape = _mochiContext->CreateTetMeshShape(
      Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
  boxParams.colliderType = ColliderType::None;
  Actor* box = _scene->CreateRigidActor(boxParams, test::ExpectOK{});
  box->SetVelocity(Real3{0.3_r, -0.2_r, 0.1_r}, Real3{1.5_r, 0.3_r, 0.6_r}, test::ExpectOK{});
  Actor* newtonEulerBox = _scene->CreateRigidActor(boxParams, test::ExpectOK{});
  newtonEulerBox->SetVelocity(Real3{}, Real3{1.5_r, 0.3_r, 0.6_r}, test::ExpectOK{});
  DynamicArray<ArticulatedJointParams> joints(4);
  for (auto& joint : joints) {
    joint.type = ArticulatedJointType::Spherical;
    joint.inertia = 100_r;
  }
  joints[0].type = ArticulatedJointType::Free;
  joints[2].type = ArticulatedJointType::Revolute;
  joints[2].axis = Normalize(Real3{1_r, 0.5_r, 0.2_r});
  test::CubeTreeOptions treeOptions;
  treeOptions.parents = {-1, 0, 0, 2};
  Actor* tree = test::CreateCubeTree(_scene, std::move(joints), treeOptions);
  tree->AddBoundaryConditionDofsWorldPermanent(std::array{9}, std::array{0_r}, test::ExpectOK{});
  tree->SetArticulatedJointVelocities(
      RandomVector(generator, tree->GetNumDofs()), test::ExpectOK{});
  DynamicArray<Actor*> actors{box, tree};
  Span<ActorHandle const> const links = tree->GetNestedLinkActors(test::ExpectOK{});
  for (int i = 0; i + 1 < isize(links); ++i) {
    actors.push_back(_scene->GetActor(links[i]));
  }
  for (Actor* actor : actors) {
    int const firstDof = actor == box ? 3 : 0;
    DynamicArray<int> dofs(actor->GetNumDofs() - firstDof);
    std::iota(dofs.begin(), dofs.end(), firstDof);
    DynamicArray<real> forces = RandomVector(generator, isize(dofs));
    AsView(forces) *= 1e5_r;
    actor->SetExternalForcesOnDofs(dofs, forces, test::ExpectOK{});
  }
  experimental::EnableNewtonEulerInertia(newtonEulerBox, true, test::ExpectOK{});
  experimental::EnableNewtonEulerInertia(tree, true, test::ExpectOK{});
  _scene->SetForceSingleIsland(true);
  _scene->Step(1e-2_r);

  auto& reg = GetRegistry();
  for (ecs::Entity const island : reg.view<CIslandDescendants const>()) {
    SnleProblem<real> problem = solver::InitIslandAssembly(
        reg, island, reg.get<CIslandDescendants const>(island), /*syncCurrentState*/ true);
    ColumnVector<real> x0 = problem.solution.Duplicate();
    auto moveBy = [&](DynamicArray<real> increment, real scale) {
      AsView(increment) *= scale;
      problem.solution = x0;
      solver::PostNewIncrementLocalPipeline(reg, island, AsConstView(increment), problem.solution);
      problem.InvalidateCachedData();
    };
    moveBy(RandomVector(generator, problem.GetDofsSize()), 0.3_r);
    x0 = problem.solution.Duplicate();
    DynamicArray<real> const p = RandomVector(generator, problem.GetDofsSize());
    auto keptEnergy = [&](real scale) {
      moveBy(p, scale);
      problem.UpdateObjective();
      return problem.GetObjective() - problem.nonPotentialEnergy;
    };
    real constexpr kStep = 1e-6_r;
    double const keptSlope = (keptEnergy(kStep) - keptEnergy(-kStep)) / (2.0 * kStep);
    moveBy(p, 0_r);
    problem.UpdateObjective();
    problem.UpdateObjResDRes({.assemObj = true, .assemRes = true, .assemDRes = true});
    double nonPotentialSlope = 0.0;
    for (auto const& [offset, residual] : problem.nonPotentialResiduals) {
      nonPotentialSlope += residual->Dot(AsConstView(p).MiddleRows(offset, residual->Rows()));
    }
    EXPECT_NEAR(
        keptSlope,
        problem.GetResidual().Dot(AsConstView(p)) - nonPotentialSlope,
        1e-6 * problem.GetResidual().Norm() * AsConstView(p).Norm());

    // ResidualNorm, which doesn't test the merit, gets none.
    reg.ctx<CSimulationParams>().nonLinearSolver.lineSearchType = LineSearchType::ResidualNorm;
    problem.InvalidateCachedData();
    problem.UpdateObjective();
    EXPECT_EQ(problem.nonPotentialEnergy, 0.0);
    EXPECT_TRUE(problem.nonPotentialResiduals.empty());
  }
}

TEST_F(ArticulatedBodyDynamicsTest, TransmissionForces) {
  // Test transmission forces on a body with revolute and prismatic joints that can have
  // transmissions
  DynamicArray<ArticulatedJointType> body = {
      ArticulatedJointType::Free, ArticulatedJointType::Revolute, ArticulatedJointType::Prismatic};

  // Define callback to add transmission to actor
  auto addTransmission = [](Actor* actor) {
    // Add a transmission connecting joints 1 and 2
    experimental::LinearTransmissionParams transmissionParams;
    transmissionParams.jointIndices = {1, 2};
    transmissionParams.jointCoefficients = {0.5_r, -0.3_r};

    int transmissionIndex =
        experimental::AddLinearTransmission(actor, transmissionParams, test::ExpectOK{});
    EXPECT_GE(transmissionIndex, 0);

    // Attach a displacement control actuator
    experimental::DisplacementControlActuatorParams actuatorParams;
    actuatorParams.targetDisplacement = 0.1_r;
    actuatorParams.stiffness = 1e3_r;
    actuatorParams.damping = 10_r;
    experimental::AttachDisplacementControlActuator(
        actor, transmissionIndex, actuatorParams, test::ExpectOK{});
  };

  // Use TestJointForces to verify consistency via finite differences
  TestJointForces(
      articulated::compound::AssembleTransmissionForces,
      body,
      /* testHessian */ true,
      /* useNewtonEulerInertia */ false,
      /* residualTol */ 1e-2_r,
      /* actorSetupCallback */ addTransmission);
}

// The links and full-DoF constraints contribute the exactly symmetric J^T * D * J to the reduced
// dresidual, with D their full-DoF dresidual. The tree has a zero-DoF root link, links with
// non-contiguous ancestor DoFs, and links with 10 of them. A cycle and a prismatic joint couple
// link 3 with two links, and a second cycle couples two links through the last DoF. The
// constraints act on all 6 DoFs of some links but only on the rotation (link 1) or the position
// (link 4) of others, and they leave link 5 unconstrained.
TEST_F(ArticulatedBodyDynamicsTest, LinkAndConstraintDResidual) {
  TransformRT const jointOffset{Real3{0.5_r, 0.2_r, 0.1_r}};
  ArticulatedActorParams params;
  params.joints = {
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Spherical, .parentLinkFromJoint = jointOffset},
      {.type = ArticulatedJointType::Revolute,
       .parentLinkFromJoint = jointOffset,
       .axis = kReal3ZAxis},
      {.type = ArticulatedJointType::Prismatic,
       .parentLinkFromJoint = jointOffset,
       .axis = kReal3XAxis},
      {.type = ArticulatedJointType::Revolute,
       .parentLinkFromJoint = jointOffset,
       .axis = kReal3YAxis},
      {.type = ArticulatedJointType::Revolute,
       .parentLinkFromJoint = jointOffset,
       .axis = kReal3XAxis},
      {.type = ArticulatedJointType::Spherical, .parentLinkFromJoint = jointOffset},
      {.type = ArticulatedJointType::Spherical, .parentLinkFromJoint = jointOffset},
      {.type = ArticulatedJointType::Hard, .parentLinkFromJoint = jointOffset}};

  for (int parent : {-1, 0, 1, 1, 0, 4, 3, 6, 7}) {
    params.links.push_back({.parentLink = parent, .shape = _cubeShape, .layer = "Articulated"});
  }
  params.cycles = {
      {.parentLink = 2, .childLink = 3, .stiffness = 1e7_r},
      {.parentLink = 7, .childLink = 8, .stiffness = 1e7_r}};
  Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});

  auto const links = actor->GetNestedLinkActors(test::ExpectOK{});
  RigidPivotRotationConstraintParams rotation;
  rotation.actor = links[1];
  _scene->CreateRigidPivotRotationConstraint(rotation, test::ExpectOK{});
  // Acts on all of link 3's DoFs but only on link 4's position.
  RigidPrismaticJointConstraintParams prismatic;
  prismatic.freeAxis = kReal3XAxis;
  prismatic.actorA = links[3];
  prismatic.actorB = links[4];
  _scene->CreateRigidPrismaticJointConstraint(prismatic, test::ExpectOK{});

  auto& reg = GetRegistry();
  auto const entity = GetEntity(actor->GetHandle());

  // The constraint added after creation updates the full-DoF problem on the next step, which must
  // also handle a reduced residual left resized by a gradient assembly for its target.
  reg.get<CActorSnle>(entity).reducedResidual.Resize(0);
  _scene->Step(CSceneTime::kDefaultTimeStep);

  AssemblyParams const assemblyParams{.assemObj = false, .assemDRes = true};
  ecs::InvokeOnEntity<ecs::policy::AllowReadWriteSameComponent>(
      articulated::compound::EntityAssemble, reg, entity, std::cref(assemblyParams));

  auto const& compactJacobian = reg.get<CArticulatedJacobian const>(entity).value;
  RowMatrix<real> jacobian(
      RigidSize::kDAll * compactJacobian.NumLinks(), compactJacobian.NumDofs());
  compactJacobian.ToDense(jacobian);
  Matrix<real> fullDRes = Matrix<real>::Zero(jacobian.Rows(), jacobian.Rows());
  for (auto link : reg.get<CGroupMembers const>(entity).actors) {
    int const offset = reg.get<CDofOffset const>(link).dofsOffset;
    fullDRes.Block(offset, offset, RigidSize::kDAll, RigidSize::kDAll) =
        std::get<Matrix<real>>(reg.get<CActorSnle const>(link).fullDResidual);
  }
  auto const constraintDRes =
      ToMatrix(AsConstView(reg.get<CCompoundConstraintSnle const>(entity).dresiduals[0].matrix));
  fullDRes.Block(0, 0, constraintDRes.Rows(), constraintDRes.Cols()) += constraintDRes;
  auto const& reducedDRes =
      std::get<Matrix<real>>(reg.get<CActorSnle const>(entity).reducedDResidual);
  Compare(Matrix<real>(jacobian.Transpose() * fullDRes * jacobian), reducedDRes, 1e-5_r);
  Compare(reducedDRes, Matrix<real>(reducedDRes.Transpose()), 0_r);
}

// Fixed-base link motion keeps its precision when the scene is translated.
TEST_F(ArticulatedBodyDynamicsTest, FixedBaseLinksAreOffsetInvariant) {
  auto run = [&](real offset) {
    _mochiContext->DestroyScene(_scene);
    _scene = _mochiContext->CreateScene("OffsetInvariance");

    // Link 1 rests on a static link of another actor. Both joints are 0.05 mm above their actors'
    // roots, so that at 1024 m, the links' world translations round: contact must use their
    // unrounded poses.
    Real3 const root = Real3{offset, offset, offset} + Real3{0.125_r, 0.25_r, 0.375_r};
    real constexpr kJointHeight = 5e-5_r;
    test::CreateCubeTree(
        _scene,
        {{.type = ArticulatedJointType::Hard,
          .parentLinkFromJoint = TransformRT{Real3{0_r, kJointHeight, 0_r}}}},
        {.worldFromRoot = TransformRT{root + Real3{1.5_r, -1_r, 0_r}},
         .colliderType = ColliderType::Box});
    Actor* actor = test::CreateCubeTree(
        _scene,
        {{.type = ArticulatedJointType::Hard},
         {.type = ArticulatedJointType::Prismatic,
          .parentLinkFromJoint = TransformRT{Real3{1.5_r, kJointHeight, 0_r}},
          .axis = kReal3YAxis},
         test::MakeRevoluteJoint(Real3{1.5_r, 0_r, 0_r})},
        {.worldFromRoot = TransformRT{root}, .colliderType = ColliderType::Box});
    auto const links = actor->GetNestedLinkActors(test::ExpectOK{});

    RigidPivotPositionConstraintParams pivot;
    pivot.stiffness = 1e3_r;
    pivot.actor = links[2];
    pivot.localPosition = Real3{1_r, 1_r, 0.5_r};
    pivot.targetPosition = root + Real3{4.5_r, 1_r, 0.5_r};
    _scene->CreateRigidPivotPositionConstraint(pivot, test::ExpectOK{});

    for (int step = 0; step < 10; ++step) {
      _scene->Step(1e-2_r);
    }

    std::array<real, 2> pose{};
    actor->GetArticulatedPose(pose, test::ExpectOK{});
    EXPECT_GT(Abs(pose[1]), 0.02_r); // The scene moves.

    DynamicArray<Double3> coms;
    for (ActorHandle const link : links) {
      coms.push_back(
          GetWorldCom<TimeStep::Current>(GetRegistry(), GetEntity(link)) -
          StaticCast<Double3>(root));
    }
    return coms;
  };

  auto const expectedComs = run(0_r);
  // The static link carries link 1, which would otherwise fall 5 cm.
  EXPECT_NEAR(0.5, expectedComs[1][1], 1e-2);
  auto const coms = run(1024_r);
  // The runs round differently, by a few float ulps of the 3 m chain (2.4e-7 m).
  for (int i = 0; i < isize(coms); ++i) {
    EXPECT_NEAR_TOL(expectedComs[i], coms[i], 1e-6);
  }
}

/**************************************************************************************
  ArticulatedActorApiTest - Test fixture for API queries on articulated actors
**************************************************************************************/

class ArticulatedActorApiTest : public test::MochiSceneTestBase {
 protected:
  Actor* _actor = nullptr;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp(); // call down

    // Create a scene off the origin, where the world link targets differ from the
    // CArticulatedLinkTransforms. Horizontally, to keep the ground contacts.
    auto rootPath = test::GetAssetPath("");
    auto prefabPath = test::GetAssetPath("benchmarks/half_cheetah/half_cheetah.mochi_scene");
    prefab::AddToScene(
        prefabPath, rootPath, _scene, {.translation = Real3{3_r, 0_r, -2_r}}, test::ExpectOK{});

    // Get the articulated actor
    DynamicArray<Actor*> actors(_scene->GetNumActors());
    _scene->GetActors(actors, test::ExpectOK{});
    _actor = actors[0];
    EXPECT_EQ(_actor->GetType(), ActorType::Articulated);
  }

  void AddGround() {
    RigidActorParams groundParams;
    groundParams.name = "Ground";
    Real3 normal = Real3{0_r, 1_r, 0_r};
    normal = Normalize(normal);
    groundParams.shape = _mochiContext->CreatePlaneShape(normal, 0_r, test::ExpectOK{});
    groundParams.isStatic = true;
    groundParams.colliderType = ColliderType::Plane;
    _scene->CreateRigidActor(groundParams, test::ExpectOK{});
  }

  void UpdateTrackingParams(std::optional<real> stiffness, std::optional<real> damping) {
    auto const numLinks = _actor->GetNestedLinkActors(test::ExpectOK{}).size();
    PoseControllerParams params(static_cast<int>(numLinks));
    _actor->GetArticulatedPoseControllerParams(params, test::ExpectOK{});
    auto const jointTypes = _actor->GetArticulatedShapeInfo(test::ExpectOK{}).jointTypes;
    for (size_t i = 0; i < numLinks; ++i) {
      if (stiffness) {
        params.linkPosTracking[i].stiffness = *stiffness;
        params.linkRotTracking[i].stiffness = *stiffness;
        params.jointTracking[i].stiffness =
            jointTypes[i] == ArticulatedJointType::Hard ? 0_r : *stiffness;
      }
      if (damping) {
        params.linkPosTracking[i].damping = *damping;
        params.linkRotTracking[i].damping = *damping;
        params.jointTracking[i].damping =
            jointTypes[i] == ArticulatedJointType::Hard ? 0_r : *damping;
      }
    }
    _actor->SetArticulatedPoseControllerParams(params, test::ExpectOK{});
  }

  void TestAddEmptyArticulatedPoseController() {
    PoseControllerParams params;
    _actor->RemoveArticulatedPoseController(test::ExpectOK{});
    _actor->AddArticulatedPoseController(params, test::ExpectOK{});

    auto const shapeInfo = _actor->GetArticulatedShapeInfo(test::ExpectOK{});
    auto const jointTypes = shapeInfo.jointTypes;
    int const numLinks = isize(shapeInfo.linkNames);
    int const numControllableJoints = static_cast<int>(
        std::count_if(jointTypes.begin(), jointTypes.end(), [](ArticulatedJointType type) {
          return type != ArticulatedJointType::Hard;
        }));
    auto const constraints = _actor->GetArticulatedPoseConstraints(test::ExpectOK{});
    EXPECT_EQ(2 * numLinks + numControllableJoints, isize(constraints));

    std::array<int, static_cast<int>(PoseConstraintType::Count)> typeCounts{};
    for (auto const& constraint : constraints) {
      ++typeCounts[static_cast<int>(constraint.type)];
    }
    EXPECT_EQ(numControllableJoints, typeCounts[static_cast<int>(PoseConstraintType::Joint)]);
    EXPECT_EQ(numLinks, typeCounts[static_cast<int>(PoseConstraintType::LinkTranslation)]);
    EXPECT_EQ(numLinks, typeCounts[static_cast<int>(PoseConstraintType::LinkRotation)]);

    // Empty controller params create all constraints with zero gains. Arrays are link-indexed and
    // sized to numLinks.
    PoseControllerParams trackingParams(numLinks);
    _actor->GetArticulatedPoseControllerParams(trackingParams, test::ExpectOK{});
    for (auto const* array :
         {&trackingParams.linkPosTracking,
          &trackingParams.linkRotTracking,
          &trackingParams.jointTracking}) {
      for (auto const& trackingParam : *array) {
        EXPECT_EQ(0_r, trackingParam.stiffness);
        EXPECT_EQ(0_r, trackingParam.damping);
      }
    }

    // Gains are settable. Joint slots for links without a controllable joint stay at zero gains.
    for (auto* array : {&trackingParams.linkPosTracking, &trackingParams.linkRotTracking}) {
      for (auto& trackingParam : *array) {
        trackingParam.stiffness = 1_r;
        trackingParam.damping = 2_r;
      }
    }
    for (int i = 0; i < isize(trackingParams.jointTracking); ++i) {
      if (jointTypes[i] != ArticulatedJointType::Hard) {
        trackingParams.jointTracking[i].stiffness = 1_r;
        trackingParams.jointTracking[i].damping = 2_r;
      }
    }
    _actor->SetArticulatedPoseControllerParams(trackingParams, test::ExpectOK{});

    PoseControllerParams updatedTrackingParams(numLinks);
    _actor->GetArticulatedPoseControllerParams(updatedTrackingParams, test::ExpectOK{});
    for (auto const* array :
         {&updatedTrackingParams.linkPosTracking, &updatedTrackingParams.linkRotTracking}) {
      for (auto const& trackingParam : *array) {
        EXPECT_EQ(1_r, trackingParam.stiffness);
        EXPECT_EQ(2_r, trackingParam.damping);
      }
    }
    int jointSetCount = 0;
    for (auto const& trackingParam : updatedTrackingParams.jointTracking) {
      if (trackingParam.stiffness != 0_r) {
        EXPECT_EQ(1_r, trackingParam.stiffness);
        EXPECT_EQ(2_r, trackingParam.damping);
        ++jointSetCount;
      }
    }
    EXPECT_EQ(numControllableJoints, jointSetCount);

    // Invalid params leave every gain unchanged. The last link's joint is Hard: its jointTracking
    // entry is validated even though no constraint reads it.
    ASSERT_EQ(ArticulatedJointType::Hard, jointTypes.back());
    std::function<void(PoseControllerParams&)> const invalidations[] = {
        [](auto& p) { p.linkPosTracking.back().stiffness = -1_r; },
        [](auto& p) { p.linkRotTracking.back().damping = kInf; },
        [](auto& p) { p.jointTracking.back().saturation = 0_r; },
        [](auto& p) { p.jointTracking = {PoseTrackingParams{0_r, 0_r, kInf}}; },
        [](auto& p) { p.linkRotTracking.pop_back(); },
    };
    for (auto const& invalidate : invalidations) {
      PoseControllerParams invalidParams(numLinks);
      invalidate(invalidParams);
      _actor->SetArticulatedPoseControllerParams(invalidParams, test::ExpectNotOK{});
      PoseControllerParams currentParams(numLinks);
      _actor->GetArticulatedPoseControllerParams(currentParams, test::ExpectOK{});
      EXPECT_EQ(updatedTrackingParams.linkPosTracking, currentParams.linkPosTracking);
      EXPECT_EQ(updatedTrackingParams.linkRotTracking, currentParams.linkRotTracking);
      EXPECT_EQ(updatedTrackingParams.jointTracking, currentParams.jointTracking);
    }
  }
};

/**************************************************************************************
  Tests for the API of articulated actors
**************************************************************************************/

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, GetArticulatedDofLimits) {
  auto const N = _actor->GetNumDofs();

  real constexpr kSentinel = std::numeric_limits<real>::quiet_NaN();
  DynamicArray<Real2> valueLimits(N, Real2{kSentinel, kSentinel});
  _actor->GetArticulatedDofLimits(valueLimits, test::ExpectOK{});

  // Check that the limits are not empty and in the appropriate order.
  for (auto const& limit : valueLimits) {
    EXPECT_EQ(limit[0], limit[0]); // Checks for NaN
    EXPECT_EQ(limit[1], limit[1]); // Checks for NaN
    EXPECT_LE(limit[0], limit[1]); // min <= max
  }
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, SetArticulatedPoseFromJoints) {
  auto const N = _actor->GetNumDofs();

  // Test setting all dofs
  DynamicArray<real> pose(N, 0.01_r);
  _actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});

  DynamicArray<real> poseTest(N);
  _actor->GetArticulatedPose(poseTest, test::ExpectOK{});
  for (int i = 0; i < N; ++i) {
    EXPECT_NEAR(poseTest[i], pose[i], kDefaultNearEqualEpsilon<real>);
  }
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, GetArticulatedShapeInfo) {
  auto const info = _actor->GetArticulatedShapeInfo(test::ExpectOK{});

  // Check sizes
  int constexpr kNumJoints = 10;
  EXPECT_EQ(info.dofInfo.size(), kNumJoints);
  EXPECT_EQ(info.jointAxes.size(), kNumJoints);
  EXPECT_EQ(info.jointTypes.size(), kNumJoints);
  EXPECT_EQ(info.jointFromChildLink.size(), kNumJoints);
  EXPECT_EQ(info.jointNames.size(), kNumJoints);
  EXPECT_EQ(info.linkNames.size(), kNumJoints);
  EXPECT_EQ(info.parents.size(), kNumJoints);
  EXPECT_EQ(info.rootFromLinksAtRest.size(), kNumJoints);
  EXPECT_EQ(info.jointMinLimits.size(), kNumJoints);
  EXPECT_EQ(info.jointMaxLimits.size(), kNumJoints);

  // Check some values
  EXPECT_EQ(info.jointAxes[1], (Real3{0_r, 1_r, 0_r}));
  EXPECT_EQ(info.jointTypes[0], ArticulatedJointType::Prismatic);
  EXPECT_EQ(info.jointTypes[6], ArticulatedJointType::Revolute);
  EXPECT_EQ(info.jointTypes[9], ArticulatedJointType::Hard);
  EXPECT_EQ(info.jointFromChildLink[1], TransformRT{});
  EXPECT_EQ(info.jointNames[1], "RootZ");
  EXPECT_EQ(info.jointNames[5], "BackFoot");
  EXPECT_EQ(info.linkNames[2], "Torso");
  EXPECT_EQ(info.linkNames[7], "FrontShin");
  EXPECT_EQ(info.parents[0], -1);
  EXPECT_EQ(info.parents[2], 1);
  EXPECT_EQ(info.parents[6], 2);
  EXPECT_EQ(info.jointMinLimits[0], -kInf3);
  EXPECT_EQ(info.jointMaxLimits[0], kInf3);
  // In the shape file, the limits have the opposite sign, but it makes sense because the axis of
  // rotation is (0, 0, -1). Use EXPECT_NEAR_EQ to account for floating point errors.
  EXPECT_NEAR_EQ(info.jointMinLimits[4], (Real3{0_r, 0_r, 0.785_r}));
  EXPECT_NEAR_EQ(info.jointMaxLimits[4], (Real3{0_r, 0_r, -0.785_r}));
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, GetArticulatedJointLayout) {
  auto const info = _actor->GetArticulatedShapeInfo(test::ExpectOK{});

  // Check size
  int constexpr kNumJoints = 10;
  EXPECT_EQ(info.jointTypes.size(), kNumJoints);

  // Check some values
  EXPECT_EQ(info.jointAxes[1], (Real3{0_r, 1_r, 0_r}));
  EXPECT_EQ(info.jointTypes[0], ArticulatedJointType::Prismatic);
  EXPECT_EQ(info.jointTypes[6], ArticulatedJointType::Revolute);
  EXPECT_EQ(info.jointTypes[9], ArticulatedJointType::Hard);
  EXPECT_EQ(info.parents[0], -1);
  EXPECT_EQ(info.parents[2], 1);
  EXPECT_EQ(info.parents[6], 2);
  EXPECT_EQ(info.dofInfo[0].offset, 0);
  EXPECT_EQ(info.dofInfo[0].GetTransOffset(), 0);
  EXPECT_EQ(info.dofInfo[0].GetRotOffset(), 1);
  EXPECT_EQ(info.dofInfo[0].GetSize(), 1);
  EXPECT_EQ(info.dofInfo[0].transSize, 1);
  EXPECT_EQ(info.dofInfo[0].rotSize, 0);
  EXPECT_EQ(info.dofInfo[6].offset, 6);
  EXPECT_EQ(info.dofInfo[6].GetTransOffset(), 6);
  EXPECT_EQ(info.dofInfo[6].GetRotOffset(), 6);
  EXPECT_EQ(info.dofInfo[6].GetSize(), 1);
  EXPECT_EQ(info.dofInfo[6].transSize, 0);
  EXPECT_EQ(info.dofInfo[6].rotSize, 1);
  EXPECT_EQ(info.dofInfo[9].offset, 9);
  EXPECT_EQ(info.dofInfo[9].GetTransOffset(), 9);
  EXPECT_EQ(info.dofInfo[9].GetRotOffset(), 9);
  EXPECT_EQ(info.dofInfo[9].GetSize(), 0);
  EXPECT_EQ(info.dofInfo[9].transSize, 0);
  EXPECT_EQ(info.dofInfo[9].rotSize, 0);
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, SetGetArticulatedTargetPose) {
  // Extract number of dofs
  auto const N = _actor->GetNumDofs();

  // Extract current pose
  DynamicArray<real> initialPose(N);
  _actor->GetArticulatedPose(initialPose, test::ExpectOK{});

  // Compute new target pose by applying a small offset and set as current pose
  DynamicArray<real> targetPose = initialPose;
  real constexpr kDelta = 0.1_r;
  for (auto i = 0; i < N; ++i) {
    targetPose[i] += kDelta;
  }
  _actor->SetArticulatedTargetPose(targetPose, test::ExpectOK{});

  // Confirm that the target pose matches the one set
  DynamicArray<real> targetPoseTest(N);
  _actor->GetArticulatedTargetPose(targetPoseTest, test::ExpectOK{});
  EXPECT_TRUE(targetPoseTest == targetPose);

  // Extract current pose and ensure pose is the same (no simulation step yet)
  DynamicArray<real> poseAfterSet(N);
  _actor->GetArticulatedPose(poseAfterSet, test::ExpectOK{});

  EXPECT_TRUE(initialPose == poseAfterSet);

  // Run some simulation steps
  for (int i = 0; i < 100; ++i) {
    _scene->Step(1e-2_r);
  }

  // Confirm that the target is still the same
  _actor->GetArticulatedTargetPose(targetPoseTest, test::ExpectOK{});
  EXPECT_TRUE(targetPoseTest == targetPose);

  // Extract current pose
  DynamicArray<real> poseAfterRun(N);
  _actor->GetArticulatedPose(poseAfterRun, test::ExpectOK{});

  // Ensure pose is different from first one
  EXPECT_TRUE(initialPose != poseAfterRun);

  // Ensure pose is close enough to target pose.
  // Skip the first 3 dofs (root), because they're not controlled.
  real constexpr kTol = kDelta / 10_r;
  int constexpr kRoot = 3;
  for (auto i = kRoot; i < N; ++i) {
    EXPECT_NEAR(targetPose[i], poseAfterRun[i], kTol);
  }
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, SetArticulatedTargetVelocity) {
  real constexpr kDt = 1e-2_r;

  // Set the controller damping to be very large
  UpdateTrackingParams({}, 1e6_r);

  // Set zero velocity on the agent
  auto const N = _actor->GetNumDofs();
  DynamicArray<real> vel(N);
  _actor->SetArticulatedJointVelocities(vel, test::ExpectOK{});

  // Initialize a random velocity for the controller
  auto generator = RandomGenerator(42);
  SetRandom(generator, -1_r, 1_r, MakeSpan(vel));
  _actor->SetArticulatedTargetVelocity(vel, test::ExpectOK{});

  // Simulate a step
  _scene->Step(kDt);

  // Get the velocity of the agent and compare it with the target velocity
  // Skip the first 3 dofs (root), because they're not controlled.
  DynamicArray<real> velTest(N);
  _actor->GetArticulatedJointVelocities(velTest, test::ExpectOK{});
  int constexpr kRoot = 3;
  for (auto i = kRoot; i < N; ++i) {
    EXPECT_NEAR(velTest[i], vel[i], 1e-2_r);
  }
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, AddEmptyArticulatedPoseController) {
  TestAddEmptyArticulatedPoseController();
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    AddEmptyArticulatedPoseControllerDifferentiable) {
  // Back-propagation requires backward Euler.
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  MakeSceneDifferentiableInternal(_scene, test::ExpectOK{});
  TestAddEmptyArticulatedPoseController();
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, SetArticulatedPoseControllerParams) {
  // Add a ground to prevent a simple free fall.
  AddGround();

  auto const N = _actor->GetNumDofs();
  DynamicArray<real> initialPose(N);
  DynamicArray<real> currentPose(N);
  _actor->GetArticulatedPose(initialPose, test::ExpectOK{});

  auto const M = _actor->GetArticulatedShapeInfo(test::ExpectOK{}).jointTypes.size();

  // Lambda to compute distances between poses. Skip the first 3 joints (root).
  auto IsPoseSimilarToCurrent = [&]() {
    DynamicArray<real> transDistances(M, 0_r);
    DynamicArray<real> rotDistances(M, 0_r);
    _actor->GetArticulatedPoseDistance(
        initialPose, currentPose, transDistances, rotDistances, test::ExpectOK{});
    int constexpr kRoot = 3;
    for (int i = 0; i < kRoot; ++i) {
      transDistances[i] = 0_r;
      rotDistances[i] = 0_r;
    }
    auto constexpr kMaxLinearDist = 2e-3_r;
    auto constexpr kMaxAngularDist = kRadiansPerDegree;
    return *MaxElement(transDistances.begin(), transDistances.end()) < kMaxLinearDist &&
        *MaxElement(rotDistances.begin(), rotDistances.end()) < kMaxAngularDist;
  };

  // Set stiff tracking params, set the initial pose as target and confirm it is (nearly) preserved
  // after some iterations.
  UpdateTrackingParams(1e6_r, {});
  _actor->SetArticulatedTargetPose(initialPose, test::ExpectOK{});
  for (int i = 0; i < 20; ++i) {
    _scene->Step(1e-2_r);
  }
  _actor->GetArticulatedPose(currentPose, test::ExpectOK{});
  EXPECT_TRUE(IsPoseSimilarToCurrent());

  // Set the tracking params to zero and confirm the pose is no longer preserved.
  UpdateTrackingParams(0_r, 0_r);
  for (int i = 0; i < 20; ++i) {
    _scene->Step(1e-2_r);
  }

  _actor->GetArticulatedPose(currentPose, test::ExpectOK{});
  EXPECT_FALSE(IsPoseSimilarToCurrent());
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, GetArticulatedControllerForce) {
  real constexpr kDt = 1e-1_r;

  // Add a ground to prevent a simple free fall.
  AddGround();

  // Set stiff tracking params and set the initial pose as target
  UpdateTrackingParams(1e6_r, {});
  auto const N = _actor->GetNumDofs();
  DynamicArray<real> initialPose(N);
  _actor->GetArticulatedPose(initialPose, test::ExpectOK{});
  _actor->SetArticulatedTargetPose(initialPose, test::ExpectOK{});

  // Try to get the force, but confirm that the force is not available yet.
  EXPECT_TRUE(_actor->GetArticulatedControllerForce(test::ExpectNotOK{}).empty());

  // Enable force query, but confirm that the force is not available yet.
  auto query = _actor->RegisterQuery(QueryType::ArticulatedControllerForce, test::ExpectOK{});
  EXPECT_TRUE(_actor->GetArticulatedControllerForce(test::ExpectNotOK{}).empty());

  // Simulate a step. Confirm that the force is now available.
  _scene->Step(kDt);
  auto forceValues = DynamicArray<real>{_actor->GetArticulatedControllerForce(test::ExpectOK{})};
  EXPECT_EQ(N, isize(forceValues));

  // Confirm the force is non-zero
  EXPECT_GT(AsConstView(forceValues).Norm(), 1e-3_r);

  // Confirms that the force is the sum of the forces of the pose constraints, projected to the
  // joint DoFs by the link Jacobians: all their rows for link translation, and the rotation rows
  // for link rotation. Every link's Jacobian is queried before any is read, to check that its rows
  // survive the queries of the other links.
  auto expectConstraintForceSum = [&](Span<real const> controllerForce) {
    DynamicArray<Span<real const>> linkJacobians;
    for (ActorHandle const link : _actor->GetNestedLinkActors(test::ExpectOK{})) {
      linkJacobians.push_back(_scene->GetActor(link)->GetArticulatedJacobian(test::ExpectOK{}));
    }
    ColumnVector<real> expectedForce = ColumnVector<real>::Zero(N);
    for (PoseConstraintInfo const& info : _actor->GetArticulatedPoseConstraints(test::ExpectOK{})) {
      Constraint const* constraint = _scene->GetConstraint(info.handle);
      Span<real const> const force = constraint->GetForce(test::ExpectOK{});
      if (info.type == PoseConstraintType::Joint) {
        Span<int const> const dofs = constraint->GetDofIndicesForActor(0);
        for (int i = 0; i < isize(dofs); ++i) {
          expectedForce[dofs[i]] += force[i];
        }
      } else {
        RowMatrixView<real const> const linkJacobian(
            linkJacobians[info.link].data(), RigidSize::kDAll, N);
        int const firstRow = RigidSize::kDAll - isize(force);
        expectedForce +=
            linkJacobian.MiddleRows(firstRow, isize(force)).Transpose() * AsConstView(force);
      }
    }
    real const tol = (MOCHI_USE_DOUBLE_PRECISION ? 1e-10_r : 1e-4_r) * expectedForce.Norm();
    EXPECT_TRUE(test::NearEqualSpan(controllerForce, expectedForce.GetConstSpan(), tol));
  };
  expectConstraintForceSum(forceValues);

  // Step towards a moved target and confirm again, to check that the Jacobian queries recompute the
  // rows.
  DynamicArray<real> movedTarget(initialPose);
  for (real& value : movedTarget) {
    value += 0.1_r;
  }
  _actor->SetArticulatedTargetPose(movedTarget, test::ExpectOK{});
  _scene->Step(kDt);
  expectConstraintForceSum(_actor->GetArticulatedControllerForce(test::ExpectOK{}));

  // Disable force query. Confirm that the force is not available anymore.
  _actor->CancelQuery(query);
  EXPECT_TRUE(_actor->GetArticulatedControllerForce(test::ExpectNotOK{}).empty());
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    SetArticulatedForceAndTargetPose_ValidConfigurations) {
  auto const N = _actor->GetNumDofs();
  // Test 1: Empty spans (valid - no action)
  {
    Span<real const> target;
    Span<ControlType const> controlTypes;
    Span<int const> dofs;
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectOK{});
  }

  // Test 2: Force only (no pose controller required)
  {
    std::array<real, 2> target = {1.0_r, 2.0_r};
    std::array<ControlType, 2> controlTypes = {ControlType::Force, ControlType::Force};
    std::array<int, 2> dofs = {0, 1};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectOK{});
  }

  // Test 3: Single force value
  {
    std::array<real, 1> target = {0.5_r};
    std::array<ControlType, 1> controlTypes = {ControlType::Force};
    std::array<int, 1> dofs = {0};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectOK{});
  }

  // Test 4: Forces on all dofs
  {
    DynamicArray<real> target(N, 0.1_r);
    DynamicArray<ControlType> controlTypes(N, ControlType::Force);
    DynamicArray<int> dofs(N);
    std::iota(dofs.begin(), dofs.end(), 0);
    Span<ControlType const> ctSpan(controlTypes.data(), isize(controlTypes));
    SetArticulatedForceAndTargetPose(_actor, target, ctSpan, dofs, test::ExpectOK{});
  }

  // Test 5: Force on last DOF (boundary test)
  {
    std::array<real, 1> target = {1.0_r};
    std::array<ControlType, 1> controlTypes = {ControlType::Force};
    std::array<int, 1> dofs = {N - 1};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectOK{});
  }

  // Test 6: With pose controller - pose targets only
  {
    std::array<real, 2> target = {1_r, 2_r};
    std::array<ControlType, 2> controlTypes = {ControlType::SingleDof, ControlType::SingleDof};
    std::array<int, 2> dofs = {3, 4};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectOK{});
  }

  // Test 7: With pose controller - mixed force and pose
  {
    std::array<real, 3> target = {1.0_r, 2_r, 3.0_r};
    std::array<ControlType, 3> controlTypes = {
        ControlType::Force, ControlType::SingleDof, ControlType::Force};
    std::array<int, 3> dofs = {3, 4, 5};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectOK{});
  }

  // Test 8: Non-sequential DOFs
  {
    std::array<real, 3> target = {0.5_r, 0.5_r, 0.5_r};
    std::array<ControlType, 3> controlTypes = {
        ControlType::Force, ControlType::Force, ControlType::Force};
    std::array<int, 3> dofs = {0, N / 2, N - 1}; // first, middle, last
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectOK{});
  }

  // Test 9: Reverse order DOFs
  {
    std::array<real, 3> target = {0.5_r, 0.5_r, 0.5_r};
    std::array<ControlType, 3> controlTypes = {
        ControlType::Force, ControlType::Force, ControlType::Force};
    std::array<int, 3> dofs = {N - 1, N - 2, N - 3};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectOK{});
  }
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    SetArticulatedForceAndTargetPose_InvalidConfigurations) {
  auto const N = _actor->GetNumDofs();
  // Test 1: Size mismatch - controlTypes smaller than target
  {
    std::array<real, 3> target = {1.0_r, 2.0_r, 3.0_r};
    std::array<ControlType, 2> controlTypes = {ControlType::Force, ControlType::Force};
    std::array<int, 3> dofs = {0, 1, 2};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 2: Size mismatch - controlTypes larger than target
  {
    std::array<real, 2> target = {1.0_r, 2.0_r};
    std::array<ControlType, 3> controlTypes = {
        ControlType::Force, ControlType::Force, ControlType::Force};
    std::array<int, 2> dofs = {0, 1};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 3: Size mismatch - dofs smaller than target
  {
    std::array<real, 3> target = {1.0_r, 2.0_r, 3.0_r};
    std::array<ControlType, 3> controlTypes = {
        ControlType::Force, ControlType::Force, ControlType::Force};
    std::array<int, 2> dofs = {0, 1}; // size 2, but target is size 3
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 4: Size mismatch - dofs larger than target
  {
    std::array<real, 2> target = {1.0_r, 2.0_r};
    std::array<ControlType, 2> controlTypes = {ControlType::Force, ControlType::Force};
    std::array<int, 3> dofs = {0, 1, 2}; // size 3, but target is size 2
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 5: DOF index out of range - negative index
  {
    std::array<real, 1> target = {1.0_r};
    std::array<ControlType, 1> controlTypes = {ControlType::Force};
    std::array<int, 1> dofs = {-1};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 6: DOF index out of range - index equals numDofs
  {
    std::array<real, 1> target = {1.0_r};
    std::array<ControlType, 1> controlTypes = {ControlType::Force};
    std::array<int, 1> dofs = {N}; // N is out of range (valid range is 0 to N-1)
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 7: DOF index out of range - index greater than numDofs
  {
    std::array<real, 1> target = {1.0_r};
    std::array<ControlType, 1> controlTypes = {ControlType::Force};
    std::array<int, 1> dofs = {N + 100};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 8: Valid DOF with out-of-range DOF
  {
    std::array<real, 2> target = {1.0_r, 2.0_r};
    std::array<ControlType, 2> controlTypes = {ControlType::Force, ControlType::Force};
    std::array<int, 2> dofs = {0, N}; // first valid, second out of range
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 9: Large negative DOF index
  {
    std::array<real, 1> target = {1.0_r};
    std::array<ControlType, 1> controlTypes = {ControlType::Force};
    std::array<int, 1> dofs = {-1000};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 10: All spans have different sizes (triple mismatch)
  {
    std::array<real, 2> target = {1.0_r, 2.0_r};
    std::array<ControlType, 3> controlTypes = {
        ControlType::Force, ControlType::Force, ControlType::Force};
    std::array<int, 1> dofs = {0};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 11: Duplicate DOF indices
  {
    std::array<real, 2> target = {1.0_r, 2.0_r};
    std::array<ControlType, 2> controlTypes = {ControlType::Force, ControlType::Force};
    std::array<int, 2> dofs = {0, 0}; // duplicate index
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 12: Duplicate DOF indices in longer list
  {
    std::array<real, 4> target = {1.0_r, 2.0_r, 3.0_r, 4.0_r};
    std::array<ControlType, 4> controlTypes = {
        ControlType::Force, ControlType::Force, ControlType::Force, ControlType::Force};
    std::array<int, 4> dofs = {0, 1, 2, 1}; // index 1 appears twice
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 13: Duplicate DOF indices with mixed control types (SingleDof and Force share DOF
  // namespace)
  {
    std::array<real, 2> target = {1.0_r, 2.0_r};
    std::array<ControlType, 2> controlTypes = {ControlType::SingleDof, ControlType::Force};
    std::array<int, 2> dofs = {0, 0}; // same DOF with different control types
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofs, test::ExpectNotOK{});
  }

  // Test 14: Same link with different 3D control types (Pos + Rot) is valid (6-DOF control)
  {
    std::array<real, 6> target = {1.0_r, 2.0_r, 3.0_r, 4.0_r, 5.0_r, 6.0_r};
    std::array<ControlType, 2> controlTypes = {ControlType::LinkPos, ControlType::LinkRot};
    std::array<int, 2> links = {0, 0}; // same link with different 3D control types - OK
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, links, test::ExpectOK{});
  }

  // Test 15: Same index used for DOF and link is OK (different namespaces)
  {
    std::array<real, 4> target = {1.0_r, 2.0_r, 3.0_r, 4.0_r};
    std::array<ControlType, 2> controlTypes = {ControlType::Force, ControlType::LinkPos};
    std::array<int, 2> dofOrLink = {
        0, 0}; // DOF 0 and Link 0 are separate namespaces - should be OK
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, dofOrLink, test::ExpectOK{});
  }
}

TEST_IF_F(MOCHI_HDF5_AND_INTERNAL, ArticulatedActorApiTest, GetContactForceAndTorque) {
  // Add a ground to prevent a simple free fall.
  AddGround();

  // Enable contact queries on all links with a shape. Skip the first 2 links, which are part of the
  // root and are shapeless.
  int constexpr kShapeless = 2;
  auto const linkHandles = _actor->GetNestedLinkActors(test::ExpectOK{});
  DynamicArray<Actor*> links(linkHandles.size() - kShapeless);
  DynamicArray<QueryHandle> queries(2 * linkHandles.size() - kShapeless);
  for (int i = 0; i < links.size(); ++i) {
    auto* link = _scene->GetActor(linkHandles[i + kShapeless]);
    links[i] = link;
    queries[2 * i] = link->RegisterQuery(QueryType::NodeContactForces, test::ExpectOK{});
    queries[2 * i + 1] = link->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  }

  // Step the scene some steps
  for (int i = 0; i < 50; ++i) {
    _scene->Step(1e-2_r);
  }

  // Get the contact forces and torques for each link
  // Check that at least some forces and torques are non-zero
  // Check that there are some contacts.
  Real3 totalForceA = {};
  Real3 totalForceB = {};
  Real3 totalTorque = {};
  int totalContacts = 0;
  for (auto const* link : links) {
    auto force = link->GetContactForceWorld(test::ExpectOK{});
    auto torque = link->GetContactTorqueWorld(test::ExpectOK{});
    totalForceA += force;
    totalTorque += torque;

    auto contactForces = link->GetNodeContactForcesWorld(test::ExpectOK{});
    auto numContacts = isize(contactForces);
    totalContacts += numContacts;

    if (numContacts > 0) {
      for (auto const& contactForce : contactForces) {
        totalForceB += contactForce.force;
      }
    }
  }
  EXPECT_GT(totalContacts, 0);
  EXPECT_NE(Real3{}, totalForceA);
  EXPECT_NE(Real3{}, totalForceB);
  EXPECT_NE(Real3{}, totalTorque);
  EXPECT_NEAR_TOL(totalForceA, totalForceB, 2e-4_r);

  // Disable the contact queries
  for (int i = 0; i < links.size(); ++i) {
    links[i]->CancelQuery(queries[2 * i]);
    links[i]->CancelQuery(queries[2 * i + 1]);
  }

  // Try to get contact force and torque again
  for (auto const* link : links) {
    EXPECT_EQ(Real3{}, link->GetContactForceWorld(test::ExpectNotOK{}));
    EXPECT_EQ(Real3{}, link->GetContactTorqueWorld(test::ExpectNotOK{}));
    EXPECT_TRUE(link->GetNodeContactForcesWorld(test::ExpectNotOK{}).empty());
  }
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    SetGetArticulatedTargetPoseAndLinkTransforms) {
  // Get number of links and dofs
  auto const numLinks = _actor->GetNestedLinkActors(test::ExpectOK{}).size();
  auto const numDofs = _actor->GetNumDofs();

  // Get current link transforms, which will serve later as target
  DynamicArray<TransformRT> transforms(numLinks);
  _actor->GetArticulatedLinkTransforms(transforms, test::ExpectOK{});

  // Get current pose
  DynamicArray<real> pose(numDofs);
  _actor->GetArticulatedPose(pose, test::ExpectOK{});

  // Apply a small perturbation to the target pose
  for (auto& dof : pose) {
    dof += 0.1_r;
  }
  _actor->SetArticulatedTargetPose(pose, test::ExpectOK{});

  // Validate that it's correct
  DynamicArray<real> poseTest(numDofs);
  _actor->GetArticulatedTargetPose(poseTest, test::ExpectOK{});
  for (int i = 0; i < numDofs; ++i) {
    EXPECT_EQ(pose[i], poseTest[i]);
  }

  // Validate that the current target pose does not match the initial one.
  // Skip the first two links, because their target rotations don't change (the first two joints are
  // prismatic).
  DynamicArray<TransformRT> transformsTest(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(transformsTest, test::ExpectOK{});
  for (size_t i = 2; i < numLinks; ++i) {
    EXPECT_NE(transforms[i].GetTranslation(), transformsTest[i].GetTranslation());
    EXPECT_NE(transforms[i].GetRotation(), transformsTest[i].GetRotation());
  }

  // Set the target link transforms
  _actor->SetArticulatedTargetLinkTransforms(transforms, test::ExpectOK{});

  // Get the target link transforms back and verify round-trip
  _actor->GetArticulatedTargetLinkTransforms(transformsTest, test::ExpectOK{});

  // Verify that the retrieved target transforms match what we set
  for (size_t i = 0; i < numLinks; ++i) {
    EXPECT_NEAR_EQ(transforms[i].GetTranslation(), transformsTest[i].GetTranslation());
    EXPECT_NEAR_EQ(transforms[i].GetRotation(), transformsTest[i].GetRotation());
  }
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    SetArticulatedForceAndTargetPose_LinkPos) {
  auto const numLinks = _actor->GetNestedLinkActors(test::ExpectOK{}).size();

  // Get initial target transforms
  DynamicArray<TransformRT> initialTargetTransforms(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(initialTargetTransforms, test::ExpectOK{});

  // Test 3D position control on a link
  // Note: The actual effect depends on the model's kinematics. This test verifies the API
  // executes without error and exercises the LinkPos code path.
  int constexpr kLinkIndex = 2;
  Real3 const targetPos{1.5_r, 2.0_r, 3.0_r};

  std::array<real, 3> target = {targetPos[0], targetPos[1], targetPos[2]};
  std::array<ControlType, 1> controlTypes = {ControlType::LinkPos};
  std::array<int, 1> links = {kLinkIndex};

  // The API should succeed without error
  SetArticulatedForceAndTargetPose(_actor, target, controlTypes, links, test::ExpectOK{});

  // Verify that target link transform has changed (IK was triggered)
  DynamicArray<TransformRT> targetTransforms(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(targetTransforms, test::ExpectOK{});

  // The rotation should have changed (IK may not reach exactly due to joint constraints)
  Real3 const initialPos = initialTargetTransforms[kLinkIndex].GetTranslation();
  Real3 const newPos = targetTransforms[kLinkIndex].GetTranslation();
  EXPECT_NE(initialPos, newPos);
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    SetArticulatedForceAndTargetPose_LinkRot) {
  auto const numLinks = _actor->GetNestedLinkActors(test::ExpectOK{}).size();

  // Get initial target transforms
  DynamicArray<TransformRT> initialTargetTransforms(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(initialTargetTransforms, test::ExpectOK{});

  // Test 3D rotation control on a link (skip root links)
  int constexpr kLinkIndex = 3;
  Real3 const rotVec{0.1_r, 0.2_r, 0.3_r};

  std::array<real, 3> target = {rotVec[0], rotVec[1], rotVec[2]};
  std::array<ControlType, 1> controlTypes = {ControlType::LinkRot};
  std::array<int, 1> links = {kLinkIndex};

  SetArticulatedForceAndTargetPose(_actor, target, controlTypes, links, test::ExpectOK{});

  // Verify that target link transform has changed (IK was triggered)
  DynamicArray<TransformRT> targetTransforms(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(targetTransforms, test::ExpectOK{});

  // The rotation should have changed (IK may not reach exactly due to joint constraints)
  Quaternion const initialRot = initialTargetTransforms[kLinkIndex].GetRotation();
  Quaternion const newRot = targetTransforms[kLinkIndex].GetRotation();
  EXPECT_NE(initialRot, newRot);
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    SetArticulatedForceAndTargetPose_MixedModes) {
  auto const numLinks = _actor->GetNestedLinkActors(test::ExpectOK{}).size();
  auto const numDofs = _actor->GetNumDofs();

  int constexpr kDofIndex = 3;
  int constexpr kLinkIndex = 4;
  real constexpr kPoseVal = 0.5_r;

  // The root-frame merge only differs from a CoM-frame merge when the controlled link has a
  // nonzero CoM offset, so the assertions below are only meaningful for such a link.
  auto const& linkActors = _actor->GetNestedLinkActors(test::ExpectOK{});
  Actor* const controlledLink = _scene->GetActor(linkActors[kLinkIndex]);
  ASSERT_NE(nullptr, controlledLink);
  EXPECT_FALSE(NearEqual(Real3{}, controlledLink->GetRigidCenterOfMassLocal(test::ExpectOK{})));

  // Descendants compose from the merged parent transform, so pick a child of the controlled link.
  auto const parents = _actor->GetArticulatedShapeInfo(test::ExpectOK{}).parents;
  auto const childIt = std::find(parents.begin() + kLinkIndex + 1, parents.end(), kLinkIndex);
  ASSERT_NE(parents.end(), childIt);
  auto const childIndex = static_cast<int>(childIt - parents.begin());

  DynamicArray<real> fkPose(numDofs);
  _actor->GetArticulatedPose(fkPose, test::ExpectOK{});
  fkPose[kDofIndex] = kPoseVal;

  DynamicArray<TransformRT> fkTransforms(numLinks);
  DynamicArray<TransformRT> targetTransforms(numLinks);
  _actor->SetArticulatedTargetPose(fkPose, test::ExpectOK{});
  _actor->GetArticulatedTargetLinkTransforms(fkTransforms, test::ExpectOK{});
  {
    Real3 const posOffset{0.25_r, -0.1_r, 0.15_r};
    Real3 const targetPos = fkTransforms[kLinkIndex].GetTranslation() + posOffset;
    std::array<real, 4> target = {kPoseVal, targetPos[0], targetPos[1], targetPos[2]};
    std::array<ControlType, 2> controlTypes = {ControlType::SingleDof, ControlType::LinkPos};
    std::array<int, 2> indices = {kDofIndex, kLinkIndex};

    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, indices, test::ExpectOK{});

    _actor->GetArticulatedTargetLinkTransforms(targetTransforms, test::ExpectOK{});
    EXPECT_NEAR_EQ(targetPos, targetTransforms[kLinkIndex].GetTranslation());
    EXPECT_NEAR_EQ(
        fkTransforms[kLinkIndex].GetRotation(), targetTransforms[kLinkIndex].GetRotation());

    // The parent's rotation is unchanged, so the child is rigidly translated by the same offset.
    EXPECT_NEAR_EQ(
        fkTransforms[childIndex].GetTranslation() + posOffset,
        targetTransforms[childIndex].GetTranslation());
    EXPECT_NEAR_EQ(
        fkTransforms[childIndex].GetRotation(), targetTransforms[childIndex].GetRotation());
  }

  _actor->SetArticulatedTargetPose(fkPose, test::ExpectOK{});
  _actor->GetArticulatedTargetLinkTransforms(fkTransforms, test::ExpectOK{});
  {
    Real3 const rotVec{0.2_r, 0.1_r, -0.1_r};
    Quaternion const targetRot = Quaternion::FromRotationVector(rotVec);
    std::array<real, 4> target = {kPoseVal, rotVec[0], rotVec[1], rotVec[2]};
    std::array<ControlType, 2> controlTypes = {ControlType::SingleDof, ControlType::LinkRot};
    std::array<int, 2> indices = {kDofIndex, kLinkIndex};

    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, indices, test::ExpectOK{});

    _actor->GetArticulatedTargetLinkTransforms(targetTransforms, test::ExpectOK{});
    EXPECT_NEAR_EQ(
        fkTransforms[kLinkIndex].GetTranslation(), targetTransforms[kLinkIndex].GetTranslation());
    EXPECT_NEAR_EQ(targetRot, targetTransforms[kLinkIndex].GetRotation());
  }

  _actor->SetArticulatedTargetPose(fkPose, test::ExpectOK{});
  _actor->GetArticulatedTargetLinkTransforms(fkTransforms, test::ExpectOK{});
  {
    // Full 6-DoF control: both components come from the target, so the requested transform must
    // round-trip exactly through the root/CoM frame conversions.
    Real3 const targetPos =
        fkTransforms[kLinkIndex].GetTranslation() + Real3{-0.2_r, 0.3_r, 0.05_r};
    Real3 const rotVec{0.2_r, 0.1_r, -0.1_r};
    Quaternion const targetRot = Quaternion::FromRotationVector(rotVec);
    std::array<real, 7> target = {
        kPoseVal, targetPos[0], targetPos[1], targetPos[2], rotVec[0], rotVec[1], rotVec[2]};
    std::array<ControlType, 3> controlTypes = {
        ControlType::SingleDof, ControlType::LinkPos, ControlType::LinkRot};
    std::array<int, 3> indices = {kDofIndex, kLinkIndex, kLinkIndex};

    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, indices, test::ExpectOK{});

    _actor->GetArticulatedTargetLinkTransforms(targetTransforms, test::ExpectOK{});
    EXPECT_NEAR_EQ(targetPos, targetTransforms[kLinkIndex].GetTranslation());
    EXPECT_NEAR_EQ(targetRot, targetTransforms[kLinkIndex].GetRotation());
  }
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    SetArticulatedForceAndTargetPose_MixedForceAnd3DRot) {
  auto const numLinks = _actor->GetNestedLinkActors(test::ExpectOK{}).size();

  // Get initial state
  DynamicArray<TransformRT> initialTargetTransforms(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(initialTargetTransforms, test::ExpectOK{});

  // Mix force (Force) with 3D rotation (LinkRot)
  real constexpr kForceVal = 10.0_r;
  Real3 const rotVec{0.2_r, 0.1_r, -0.1_r};
  int constexpr kDofIndex = 5;
  int constexpr kLinkIndex = 3;

  // target = [forceVal, rotX, rotY, rotZ]
  std::array<real, 4> target = {kForceVal, rotVec[0], rotVec[1], rotVec[2]};
  std::array<ControlType, 2> controlTypes = {ControlType::Force, ControlType::LinkRot};
  std::array<int, 2> indices = {kDofIndex, kLinkIndex};

  SetArticulatedForceAndTargetPose(_actor, target, controlTypes, indices, test::ExpectOK{});

  // Verify link rotation has changed (IK was triggered)
  DynamicArray<TransformRT> targetTransforms(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(targetTransforms, test::ExpectOK{});

  Quaternion const initialRot = initialTargetTransforms[kLinkIndex].GetRotation();
  Quaternion const newRot = targetTransforms[kLinkIndex].GetRotation();
  EXPECT_NE(initialRot, newRot);
}

TEST_IF_F(
    MOCHI_HDF5_AND_INTERNAL,
    ArticulatedActorApiTest,
    SetArticulatedForceAndTargetPose_Invalid3DModes) {
  auto const numLinks = _actor->GetNestedLinkActors(test::ExpectOK{}).size();

  // Test 1: LinkPos with out-of-range link index (negative)
  {
    std::array<real, 3> target = {1.0_r, 2.0_r, 3.0_r};
    std::array<ControlType, 1> controlTypes = {ControlType::LinkPos};
    std::array<int, 1> links = {-1};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, links, test::ExpectNotOK{});
  }

  // Test 2: LinkPos with out-of-range link index (too large)
  {
    std::array<real, 3> target = {1.0_r, 2.0_r, 3.0_r};
    std::array<ControlType, 1> controlTypes = {ControlType::LinkPos};
    std::array<int, 1> links = {static_cast<int>(numLinks)};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, links, test::ExpectNotOK{});
  }

  // Test 3: LinkRot with out-of-range link index
  {
    std::array<real, 3> target = {0.1_r, 0.2_r, 0.3_r};
    std::array<ControlType, 1> controlTypes = {ControlType::LinkRot};
    std::array<int, 1> links = {static_cast<int>(numLinks) + 100};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, links, test::ExpectNotOK{});
  }

  // Test 4: Insufficient values for 3D mode (only 2 values instead of 3)
  {
    std::array<real, 2> target = {1.0_r, 2.0_r}; // should be 3 values
    std::array<ControlType, 1> controlTypes = {ControlType::LinkPos};
    std::array<int, 1> links = {2};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, links, test::ExpectNotOK{});
  }

  // Test 5: Too many values for single control type
  {
    std::array<real, 4> target = {1.0_r, 2.0_r, 3.0_r, 4.0_r}; // should be 3 values
    std::array<ControlType, 1> controlTypes = {ControlType::LinkRot};
    std::array<int, 1> links = {2};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, links, test::ExpectNotOK{});
  }

  // Test 6: Mixed modes with incorrect total values
  {
    // SingleDof (1 value) + LinkPos (3 values) = 4 values expected
    std::array<real, 3> target = {0.5_r, 1.0_r, 2.0_r}; // only 3, should be 4
    std::array<ControlType, 2> controlTypes = {ControlType::SingleDof, ControlType::LinkPos};
    std::array<int, 2> indices = {3, 2};
    SetArticulatedForceAndTargetPose(_actor, target, controlTypes, indices, test::ExpectNotOK{});
  }
}

namespace {

// Build a TetrahedralMeshShape with single-bone skinning (every node pinned to bone 'boneIndex')
// and register it with the context. Returns the resulting handle.
ShapeHandle CreateUnitCubeTetMeshShapeWithSkinning(
    Context* context,
    int boneIndex = 0,
    bool addUnreferencedNode = false) {
  auto&& [coords, connectivity] = test::CreateMinimalTetMeshUnitCube();
  if (addUnreferencedNode) {
    coords.emplace_back(2_r, 2_r, 2_r);
  }
  auto mesh = std::make_shared<TetrahedralMesh const>(coords, connectivity);
  auto skinning = std::make_shared<SkinningData const>(
      test::MakeSingleBoneSkinning(mesh->GetNumNodes(), boneIndex));
  auto shape = std::make_shared<TetrahedralMeshShape>(mesh, skinning);
  return assert_cast<ContextImpl*>(context)->RegisterShape(shape, test::ExpectOK{});
}

// Build a TriangularMeshShape with single-bone skinning (every node pinned to bone 0)
// and register it with the context. Returns the resulting handle.
ShapeHandle CreateUnitCubeTriMeshShapeWithSkinning(
    Context* context,
    bool addUnreferencedNode = false) {
  auto&& [coords, connectivity] = test::CreateMinimalTriMeshUnitCube();
  if (addUnreferencedNode) {
    coords.emplace_back(2_r, 2_r, 2_r);
  }
  auto mesh = std::make_unique<TriangularMesh>(coords, connectivity);
  int const numNodes = mesh->GetNumNodes();
  auto skinning =
      std::make_shared<SkinningData const>(test::MakeSingleBoneSkinning(numNodes, /*boneIndex=*/0));
  auto shape = std::make_shared<TriangularMeshShape>(std::move(mesh), skinning);
  return assert_cast<ContextImpl*>(context)->RegisterShape(shape, test::ExpectOK{});
}

// Build a one-to-one blending map for one soft actor. Each target node receives `softWeight`
// from the matching source node.
std::shared_ptr<BlendingDataMap const>
MakeOneToOneBlendingMap(DynamicString const& softName, int numTargetNodes, real softWeight = 1_r) {
  BlendingDataTargetMesh target;
  target.indices.resize(numTargetNodes);
  target.weights.resize(numTargetNodes);
  for (int t = 0; t < numTargetNodes; ++t) {
    target.indices[t] = t;
    target.weights[t] = softWeight;
  }
  auto map = std::make_shared<BlendingDataMap>();
  map->perSourceShapeData.emplace(softName, std::move(target));
  return map;
}

// Build a *blended* TetrahedralMeshShape with single-bone skinning and a one-to-one
// blending map keyed by the given soft-actor name.
ShapeHandle CreateUnitCubeTetBlendedSkinShape(
    Context* context,
    DynamicString const& softName,
    real softWeight = 1_r) {
  auto&& [coords, connectivity] = test::CreateMinimalTetMeshUnitCube();
  auto mesh = std::make_shared<TetrahedralMesh const>(coords, connectivity);
  int const numNodes = mesh->GetNumNodes();
  auto skinning =
      std::make_shared<SkinningData const>(test::MakeSingleBoneSkinning(numNodes, /*boneIndex=*/0));
  auto blending = MakeOneToOneBlendingMap(softName, numNodes, softWeight);
  auto shape = std::make_shared<TetrahedralMeshShape>(
      mesh, skinning, /*constrainedNodesData=*/nullptr, blending);
  return assert_cast<ContextImpl*>(context)->RegisterShape(shape, test::ExpectOK{});
}

// Build a *blended* TriangularMeshShape: includes single-bone skinning and an identity
// blending map keyed by the given soft-actor name.
ShapeHandle CreateUnitCubeTriBlendedSkinShape(Context* context, DynamicString const& softName) {
  auto&& [coords, connectivity] = test::CreateMinimalTriMeshUnitCube();
  auto mesh = std::make_unique<TriangularMesh>(coords, connectivity);
  int const numNodes = mesh->GetNumNodes();
  auto skinning =
      std::make_shared<SkinningData const>(test::MakeSingleBoneSkinning(numNodes, /*boneIndex=*/0));
  auto blending = MakeOneToOneBlendingMap(softName, numNodes);
  auto shape = std::make_shared<TriangularMeshShape>(
      std::move(mesh), skinning, /*constrainedNodesData=*/nullptr, blending);
  return assert_cast<ContextImpl*>(context)->RegisterShape(shape, test::ExpectOK{});
}

// Non-trivial subsampling configuration so the subsampling code path is exercised.
BoundarySubsamplingParams MakeSubsampling(real density = 0.5_r) {
  BoundarySubsamplingParams subsampling;
  subsampling.subsamplingDensity = density;
  return subsampling;
}

// Two Free-jointed links (each a tet-mesh Box collider) plus a tet skin. Link names are set
// explicitly. The links carry real colliders so the links that collide keep rigid contact.
ArticulatedActorParams MakeTwoLinkSkinnedParams(Context* context) {
  ArticulatedActorParams params;
  params.joints = {{.type = ArticulatedJointType::Free}, {.type = ArticulatedJointType::Free}};
  params.links = {
      {.name = "link_0",
       .parentLink = -1,
       .shape = test::CreateUnitCubeTetMeshShape(context),
       .colliderType = ColliderType::Box},
      {.name = "link_1",
       .parentLink = 0,
       .shape = test::CreateUnitCubeTetMeshShape(context),
       .colliderType = ColliderType::Box}};
  ArticulatedSkinParams skin;
  skin.shape = CreateUnitCubeTetMeshShapeWithSkinning(context);
  params.skin = skin;
  return params;
}

[[nodiscard]] bool DisplacementsMatchTranslation(
    Span<real const> before,
    Span<real const> after,
    Real3 const& translation,
    real tolerance) {
  if (before.empty() || before.size() != after.size() || before.size() % 3 != 0) {
    return false;
  }
  DynamicArray<real> expected(before);
  for (int i = 0; i < isize(expected); i += 3) {
    for (int axis = 0; axis < 3; ++axis) {
      expected[i + axis] += translation[axis];
    }
  }
  return test::NearEqualSpan(expected, after, tolerance);
}

} // namespace

using CreateArticulatedActorTest = test::MochiSceneTestBase;

TEST_F(CreateArticulatedActorTest, InvalidLinkShapeLeavesSceneUnchanged) {
  ShapeHandle validShape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  ShapeHandle missingShape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  _mochiContext->ReleaseShape(missingShape);

  ArticulatedActorParams params;
  params.joints = {{.type = ArticulatedJointType::Free}, {.type = ArticulatedJointType::Spherical}};
  params.links = {
      {.parentLink = -1, .shape = validShape, .colliderType = ColliderType::None},
      {.parentLink = 0, .shape = missingShape, .colliderType = ColliderType::None}};
  int const numActorsBefore = _scene->GetNumActors();

  Actor const* actor = _scene->CreateArticulatedActor(params, test::ExpectNotOK{});

  EXPECT_EQ(nullptr, actor);
  EXPECT_EQ(numActorsBefore, _scene->GetNumActors());
}

class CreateSkinnedArticulatedActorTest : public test::MochiSceneTestBase {
 protected:
  // Build minimal ArticulatedActorParams describing a one-bone articulated skeleton with
  // the given shape used as the skin shape. Subsampling is enabled.
  ArticulatedActorParams MakeMinimalSkinnedParams(ShapeHandle skinShape) {
    ArticulatedActorParams params;
    params.joints = {{.type = ArticulatedJointType::Free}};
    params.links = {
        {.parentLink = -1,
         .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
         .colliderType = ColliderType::None}};
    ArticulatedSkinParams skin;
    skin.shape = skinShape;
    skin.boundarySubsampling = MakeSubsampling();
    params.skin = skin;
    return params;
  }

  // Returns true if the skinned displacements of an actor at kStep match, to tolerance, the
  // skinning of its link transforms at kStep, computed from scratch, on the given nodes, or on all
  // nodes if null.
  template <TimeStep kStep>
  [[nodiscard]] bool IsSkinningOfLinkTransforms(
      ecs::Entity entity,
      CActiveUniqueNodes const* nodes = nullptr) {
    auto const& reg = GetRegistry();
    auto const& skinningData = ecs::Get<CArticulatedSkinningData const>(reg, entity);
    TransformRT const rootFromState =
        Invert(ecs::Get<CRootTransform const>(reg, entity).GetWorldAxesFromLocal());

    DynamicArray<TransformRT> rootFromLinks;
    for (TransformRT const& stateFromLink :
         ecs::Get<CArticulatedLinkTransforms<kStep> const>(reg, entity)) {
      rootFromLinks.push_back(rootFromState * stateFromLink);
    }

    ColumnVector<real> skinning(skinningData.restCoords.Rows());
    skinningData.skinningTransform.Transform(rootFromLinks, skinningData.restCoords, skinning);
    skinning -= skinningData.restCoords;

    auto const& displacements =
        ecs::Get<CDisplacementSlice<real, kStep, DisplacementLayer::Skinned> const>(reg, entity)
            .value;
    if (!nodes) {
      return test::NearEqualMatrices(skinning, displacements);
    }

    auto const skinning3 = Unflatten<Real3 const>(skinning.GetConstSpan());
    auto const displacements3 = Unflatten<Real3 const>(displacements.GetConstSpan());
    return std::ranges::all_of(nodes->ViewIds(), [&](int node) {
      return NearEqual(skinning3[node], displacements3[node]);
    });
  }
};

// The contact samples view draws the samples of the active faces, in their order, from the last
// query refresh. Refreshing moves them with the skeleton, without a solve or a write to the
// collision samples. A change of the active faces, as in a ROM swap, needs no refresh.
TEST_F(CreateSkinnedArticulatedActorTest, DebugSamplesFollowTheQueriedPose) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  params.links[0].isColliding = false; // Only the skin has samples.
  auto* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  ecs::Entity const e = GetEntity(actor);
  auto& reg = GetRegistry();
  auto const& samples = ecs::Get<CContactSamples<TimeStep::Current> const>(reg, e);
  DynamicArray<Real3> const before(samples.positions);

  auto& debugDraw = _scene->GetDebugDraw();
  debugDraw.Enable(true);
  debugDraw.EnableFeature(debugDraw.FindFeature("Actor Contact Samples"), true);
  EXPECT_TRUE(debugDraw.GatherData().spheres.positions.empty());

  // Expects the samples of the active faces at their reference positions, translated locally.
  auto& active = ecs::Get<CActiveBoundaryFaces>(reg, e);
  auto const& boundary = ecs::Get<CFemSurfaceDiscretization const>(reg, e);
  auto const expectDrawnAt = [&](Real3 const& translation) {
    auto const drawn = debugDraw.GatherData().spheres.positions;
    TransformRT const root = actor->GetRootTransform();
    ASSERT_EQ(isize(active.ViewIndices()) * active.NumQuadPerFace(), isize(drawn));
    boundary.Visit([&](auto const& disc) {
      int sample = 0;
      for (int face : active.ViewIndices()) {
        for (Real3 const& reference : disc.femElements[face].mapEvaluated) {
          EXPECT_NEAR_TOL(
              root.TransformPoint(reference + translation), drawn[sample++], kTolerance);
        }
      }
    });
  };
  _scene->UpdateQueries(test::ExpectOK{});
  expectDrawnAt(Real3{});

  DynamicArray<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  Real3 constexpr kTranslation{0.25_r, 0_r, 0_r};
  pose[0] += kTranslation[0];
  actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
  _scene->UpdateQueries(test::ExpectOK{});
  expectDrawnAt(kTranslation);

  // Activate every face, in reverse order, then none.
  DynamicArray<int> faces(active.ViewIsActive().size());
  std::iota(faces.begin(), faces.end(), 0);
  std::ranges::reverse(faces);
  boundary.Visit([&](auto const& disc) {
    active.Recompute(MakeConstSpan(faces), MakeConstSpan(disc.femElements));
  });
  expectDrawnAt(kTranslation);
  boundary.Visit([&](auto const& disc) {
    active.Recompute(Span<int const>{}, MakeConstSpan(disc.femElements));
  });
  EXPECT_TRUE(debugDraw.GatherData().spheres.positions.empty());
  EXPECT_SPAN_EQ(before, samples.positions);
}

// Guards joint-pose resets from leaving skin-only public displacements stale.
TEST_F(CreateSkinnedArticulatedActorTest, JointPosePublishesSkinBeforeStep) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  auto* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto const initialSpan = actor->GetDisplacements(test::ExpectOK{});
  DynamicArray<real> const initial(initialSpan);
  DynamicArray<TransformRT> linkTransforms(1);
  actor->GetArticulatedLinkTransforms(linkTransforms, test::ExpectOK{});
  Real3 const linkTranslationBefore = linkTransforms[0].GetTranslation();
  DynamicArray<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  ASSERT_FALSE(pose.empty());
  Real3 constexpr kTranslation{1_r, 0_r, 0_r};
  pose[0] += kTranslation[0];
  // Without a record, the pipeline skins at every call.
  GetRegistry().remove<CArticulatedSkinnedTransforms>(GetEntity(actor));

  actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});

  actor->GetArticulatedLinkTransforms(linkTransforms, test::ExpectOK{});
  EXPECT_TRUE(NearEqual(
      linkTranslationBefore + kTranslation, linkTransforms[0].GetTranslation(), kTolerance));
  EXPECT_TRUE(DisplacementsMatchTranslation(
      initial, actor->GetDisplacements(test::ExpectOK{}), kTranslation, kTolerance));
}

TEST_F(CreateSkinnedArticulatedActorTest, NonIdentityRootKeepsRestDisplacementsLocal) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  params.worldFromRoot = TransformRT{
      Quaternion::FromRotationVector(Real3{0.2_r, -0.3_r, 0.4_r}), Real3{1_r, 2_r, 3_r}};

  auto* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto const displacements = actor->GetDisplacements(test::ExpectOK{});
  DynamicArray<real> const expected(displacements.size(), 0_r);
  EXPECT_TRUE(test::NearEqualSpan(expected, displacements, kTolerance));

  DynamicArray<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  Real3 constexpr kTranslation{0.1_r, -0.2_r, 0.3_r};
  for (int axis = 0; axis < 3; ++axis) {
    pose[axis] += kTranslation[axis];
  }
  actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});

  EXPECT_TRUE(DisplacementsMatchTranslation(
      expected, actor->GetDisplacements(test::ExpectOK{}), kTranslation, kTolerance));
}

TEST_F(CreateSkinnedArticulatedActorTest, EmptyActiveNodesLeaveDerivedStateUnchanged) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  params.skin->boundarySubsampling = MakeSubsampling(0_r);
  auto* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto& reg = GetRegistry();
  ecs::Entity const entity = GetEntity(actor);
  ASSERT_EQ(0, ecs::Get<CActiveUniqueNodes const>(reg, entity).Count());
  auto& displacements =
      ecs::Get<CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned>>(reg, entity)
          .value;
  displacements.SetConstant(9_r);
  // Without a record, the pipeline skins instead of reusing the skinning from creation.
  reg.remove<CArticulatedSkinnedTransforms>(entity);
  ColumnVector<real> const expectedDisplacements(displacements);

  articulated::compound::UpdateDerivedStatePipeline(reg, MakeSingletonConstSpan(entity));

  EXPECT_TRUE(test::NearEqualMatrices(expectedDisplacements, displacements));
}

// Skinning is reused only for identical transforms: a non-finite pose re-skins and then matches
// itself, the finite pose re-skins again, and transforms that differ only in the sign of a zero
// don't match.
TEST_F(CreateSkinnedArticulatedActorTest, ReuseRequiresIdenticalTransforms) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  auto* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto& reg = GetRegistry();
  ecs::Entity const entity = GetEntity(actor);
  TransformRT& stateFromLink =
      ecs::Get<CArticulatedLinkTransforms<TimeStep::Current>>(reg, entity)[0];
  TransformRT const finiteStateFromLink = stateFromLink;
  auto const& displacements =
      ecs::Get<CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const>(
          reg, entity)
          .value;

  auto const& skinned = ecs::Get<CArticulatedSkinnedTransforms const>(reg, entity);
  TransformRT const stateFromRoot =
      ecs::Get<CRootTransform const>(reg, entity).GetWorldAxesFromLocal();
  EXPECT_TRUE(skinned.Matches(stateFromRoot, MakeSingletonConstSpan(stateFromLink), true));

  stateFromLink.SetTranslation(Real3{std::numeric_limits<real>::quiet_NaN(), 0_r, 0_r});
  articulated::compound::ResolveAllNodeSkinningDisplacementsPipeline(
      reg, MakeSingletonConstSpan(entity));
  EXPECT_FALSE(IsFinite(displacements.GetConstSpan()));
  EXPECT_TRUE(skinned.Matches(stateFromRoot, MakeSingletonConstSpan(stateFromLink), true));

  stateFromLink = finiteStateFromLink;
  articulated::compound::ResolveAllNodeSkinningDisplacementsPipeline(
      reg, MakeSingletonConstSpan(entity));
  EXPECT_TRUE(IsSkinningOfLinkTransforms<TimeStep::Current>(entity));

  CArticulatedSkinnedTransforms record;
  record.stateFromLinks.push_back(TransformRT{});
  record.allNodes = true;
  TransformRT const negativeZero{Real3{std::copysign(0_r, -1_r), 0_r, 0_r}};
  EXPECT_TRUE(record.Matches(TransformRT{}, record.stateFromLinks, true));
  EXPECT_FALSE(record.Matches(negativeZero, record.stateFromLinks, true));
  EXPECT_FALSE(record.Matches(TransformRT{}, MakeSingletonConstSpan(negativeZero), true));
}

// Under every integrator, with and without subsampling, a step leaves the skinning of the pose it
// ends at and of its last stage start, also when it diverges or starts with boundary conditions
// that move the pose, and restoring a state brings back its skinned displacements bit for bit, and
// its link's world transform up to rounding, also after the root moves.
// With a force query, UpdateQueries describes all nodes at the pose that pending boundary
// conditions move to.
TEST_F(CreateSkinnedArticulatedActorTest, StepLeavesSkinningOfFinalPose) {
  auto& reg = GetRegistry();
  _scene->SetGravity(kDefaultGravity); // Moves the pose at every step.
  for (int m = 0; m < static_cast<int>(IntegrationMethod::Count); ++m) {
    test::SetSceneIntegrationMethod(_scene, static_cast<IntegrationMethod>(m));
    SolverParams const solverParams = _scene->GetSolverParams();
    // Zero tolerances and a tiny divergence threshold make a step diverge.
    SolverParams divergingParams = solverParams;
    divergingParams.nonLinearSolver.absTol = 0_r;
    divergingParams.nonLinearSolver.relTol = 0_r;
    divergingParams.nonLinearSolver.relStepTol = 0_r;
    divergingParams.nonLinearSolver.absDivTol = 1e-30_r;

    for (bool const subsampled : {false, true}) {
      auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
      params.skin->boundarySubsampling =
          subsampled ? std::optional{MakeSubsampling(0.1_r)} : std::nullopt;
      params.worldFromRoot = TransformRT{Real3{100.3_r, -50.1_r, 20.7_r}};
      Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
      ASSERT_NE(nullptr, actor);
      actor->RegisterQuery(QueryType::SurfaceNodePositions, test::ExpectOK{});
      // A force query makes UpdateQueries evaluate forces.
      actor->RegisterQuery(QueryType::ArticulatedJointWrenches, test::ExpectOK{});
      ecs::Entity const entity = GetEntity(actor);
      // Subsampling leaves some of the 8 nodes inactive.
      auto const* activeNodes = ecs::TryGet<CActiveUniqueNodes const>(reg, entity);
      ASSERT_EQ(subsampled, activeNodes && activeNodes->Count() > 0 && activeNodes->Count() < 8);

      // Stage-start skinning writes only the active nodes, so a value written to an inactive node's
      // stage-start displacement stays.
      int inactiveNode = 0;
      auto const inactiveStageStartX = [&]() -> real& {
        return ecs::Get<CDisplacementSlice<real, TimeStep::StageStart, DisplacementLayer::Skinned>>(
                   reg, entity)
            .value[RigidSize::kDim * inactiveNode];
      };
      if (subsampled) {
        Span<int const> const activeIds = activeNodes->ViewIds();
        while (Contains(activeIds, inactiveNode)) {
          ++inactiveNode;
        }
        inactiveStageStartX() = 9_r;
      }

      auto const stepAndExpectSkinningOfPose = [&] {
        _scene->Step(CSceneTime::kDefaultTimeStep);
        EXPECT_TRUE(IsSkinningOfLinkTransforms<TimeStep::Current>(entity));
        EXPECT_TRUE(IsSkinningOfLinkTransforms<TimeStep::StageStart>(entity, activeNodes));
        EXPECT_TRUE(!subsampled || inactiveStageStartX() == 9_r);
      };

      for (int i = 0; i < kMaxIntegrationSteps; ++i) {
        stepAndExpectSkinningOfPose();
      }

      // At the pose a step ends at, updating the derived state reuses its all-node skinning.
      articulated::compound::UpdateDerivedStatePipeline(reg, MakeSingletonConstSpan(entity));
      EXPECT_TRUE(ecs::Get<CArticulatedSkinnedTransforms const>(reg, entity).allNodes);

      // Restoring a state skins its pose exactly as stepping did, whether the restore recomputes
      // the skinning or, restoring twice in a row, reuses it.
      auto const getDisplacements = [&] {
        return ecs::Get<
                   CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const>(
                   reg, entity)
            .value.GetConstSpan();
      };

      DynamicArray<real> const capturedDisplacements(getDisplacements());
      TransformRT capturedLink;
      actor->GetArticulatedLinkTransforms(MakeSingletonSpan(capturedLink), test::ExpectOK{});
      StateHandle const state = _scene->CaptureState(test::ExpectOK{});
      actor->SetRootTransform(TransformRT{Real3{-7.9_r, 3.3_r, 0.6_r}}, test::ExpectOK{});
      stepAndExpectSkinningOfPose();
      for (bool const releaseImmediately : {false, true}) {
        _scene->RestoreState(state, releaseImmediately, test::ExpectOK{});
        auto const restoredDisplacements = getDisplacements();
        ASSERT_EQ(capturedDisplacements.size(), restoredDisplacements.size());
        EXPECT_EQ(
            0,
            std::memcmp(
                capturedDisplacements.data(),
                restoredDisplacements.data(),
                capturedDisplacements.size() * sizeof(real)));
        TransformRT restoredLink;
        actor->GetArticulatedLinkTransforms(MakeSingletonSpan(restoredLink), test::ExpectOK{});
        // World positions round to 8e-6 m here in FP32.
        EXPECT_TRUE(NearEqual(capturedLink, restoredLink, 3e-5_r));
      }

      _scene->SetSolverParams(divergingParams, test::ExpectOK{});
      {
        test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);
        stepAndExpectSkinningOfPose();
      }
      EXPECT_EQ(ConvergenceStatus::Diverged, actor->GetConvergenceStatus());
      _scene->SetSolverParams(solverParams, test::ExpectOK{});
      stepAndExpectSkinningOfPose();

      // Boundary conditions on all DoFs move the pose at the start of the step, and keep it there.
      // Before the step, UpdateQueries evaluates forces at that pose.
      DynamicArray<real> pose(actor->GetNumDofs());
      actor->GetArticulatedPose(pose, test::ExpectOK{});
      Real3 constexpr kTranslation{0.1_r, 0_r, 0_r};
      pose[0] += kTranslation[0];
      DynamicArray<int> dofs(pose.size());
      std::iota(dofs.begin(), dofs.end(), 0);
      actor->AddBoundaryConditionDofsWorld(dofs, pose, test::ExpectOK{});
      DynamicArray<real> const positions(actor->GetSurfaceMeshNodePositionsLocal(test::ExpectOK{}));

      _scene->UpdateQueries(test::ExpectOK{});
      EXPECT_TRUE(DisplacementsMatchTranslation(
          positions,
          actor->GetSurfaceMeshNodePositionsLocal(test::ExpectOK{}),
          kTranslation,
          kTolerance));
      stepAndExpectSkinningOfPose();

      _scene->DestroyActor(actor->GetHandle());
    }
  }
}

// Create a minimal one-bone articulated actor whose skin is a tetrahedral mesh, with
// boundary subsampling enabled. Exercises the volumetric-skin code path.
TEST_F(CreateSkinnedArticulatedActorTest, TetMesh) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));

  Actor const* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  EXPECT_EQ(ActorType::Articulated, actor->GetType());
}

// SharedBones keeps only the skinning bones that depend on articulated DoFs. With a Hard root
// joint, bone 0 is static and must be dropped, while bone 1 (Spherical joint) must be kept.
TEST_F(CreateSkinnedArticulatedActorTest, SharedBonesKeepsOnlyActiveSkinningBones) {
  struct Case {
    int skinnedBone;
    DynamicArray<int> expectedBoneIds;
  };
  Case const cases[] = {{0, {}}, {1, {1}}};

  for (auto const& c : cases) {
    auto params = MakeMinimalSkinnedParams(
        CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext, c.skinnedBone));
    ShapeHandle const linkShape = params.links[0].shape;
    params.joints = {
        {.type = ArticulatedJointType::Hard}, {.type = ArticulatedJointType::Spherical}};
    params.links = {
        {.parentLink = -1, .shape = linkShape, .colliderType = ColliderType::None},
        {.parentLink = 0, .shape = linkShape, .colliderType = ColliderType::None}};

    Actor* const actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
    ASSERT_NE(nullptr, actor);

    auto const& reg = GetRegistry();
    ecs::Entity const entity = GetEntity(actor);
    ContactPartitionStrategy const strategy = ContactPartitionStrategy::SharedBones;
    auto partitions =
        InitializeContactPartitions(reg, entity, entity, MakeSingletonConstSpan(strategy));

    ASSERT_EQ(1, partitions.size());
    auto const descriptors = partitions[0].GetDofDescriptors();
    ASSERT_EQ(1, descriptors.size());
    ASSERT_TRUE(std::holds_alternative<DynamicArray<int>>(descriptors[0]));
    EXPECT_SPAN_EQ(
        MakeConstSpan(c.expectedBoneIds),
        MakeConstSpan(std::get<DynamicArray<int>>(descriptors[0])));
    EXPECT_EQ(
        reg.get<CFemSurfaceDiscretization const>(entity).GetNumQuadPoints(),
        partitions[0].GetIndices().size());
  }
}

// Create a minimal one-bone articulated actor whose skin is a triangular mesh, with
// boundary subsampling enabled. Exercises the surface-only skin code path.
TEST_F(CreateSkinnedArticulatedActorTest, TriMesh) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTriMeshShapeWithSkinning(_mochiContext));

  Actor const* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  EXPECT_EQ(ActorType::Articulated, actor->GetType());
}

// A zero-dof (all-Hard) skeleton cannot carry a skin: there is no joint Jacobian for the skin to
// deform with, so creation must fail with an error.
TEST_F(CreateSkinnedArticulatedActorTest, ZeroDofHardSkeletonWithSkinRejected) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  params.joints = {{.type = ArticulatedJointType::Hard}};

  EXPECT_EQ(nullptr, _scene->CreateArticulatedActor(params, test::ExpectNotOK{}));
}

TEST_F(CreateSkinnedArticulatedActorTest, InvalidSkinContactLeavesSceneUnchanged) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  // Skin contact is validated after links are created but before ownership transfer.
  params.skin->contact.penaltyCoefficient = 0_r;
  int const numActorsBefore = _scene->GetNumActors();

  Actor const* actor = _scene->CreateArticulatedActor(params, test::ExpectNotOK{});

  EXPECT_EQ(nullptr, actor);
  EXPECT_EQ(numActorsBefore, _scene->GetNumActors());
}

TEST_F(CreateSkinnedArticulatedActorTest, DifferentiableSceneRejectsSkinBeforeCreation) {
  auto params = MakeMinimalSkinnedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  params.joints[0].type = ArticulatedJointType::Spherical;
  params.joints[0].minLimit = Real3{-1_r, -1_r, -1_r};
  params.joints[0].maxLimit = Real3{1_r, 1_r, 1_r};

  // Differentiable scenes reject skinned articulations before creating any link or joint limit.
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  MakeSceneDifferentiableInternal(_scene, test::ExpectOK{});
  int const numActorsBefore = _scene->GetNumActors();
  int const numConstraintsBefore = _scene->GetNumConstraints();

  Actor const* actor = _scene->CreateArticulatedActor(params, test::ExpectNotOK{});

  EXPECT_EQ(nullptr, actor);
  EXPECT_EQ(numActorsBefore, _scene->GetNumActors());
  EXPECT_EQ(numConstraintsBefore, _scene->GetNumConstraints());

  // Step afterward to detect dangling internal simulation state that public counts would miss.
  double constexpr kTimeStep = 1e-2;
  _scene->Step(kTimeStep);
  EXPECT_NEAR_EQ(kTimeStep, _scene->GetTotalSimulationTime());
}

// A link with isColliding false drops its rigid contact (the skin collides in its place), while the
// other links keep theirs.
TEST_F(CreateSkinnedArticulatedActorTest, LinkWithoutIsCollidingDropsRigidContact) {
  ecs::Registry& reg = GetRegistry();
  auto params = MakeTwoLinkSkinnedParams(_mochiContext);
  params.links[0].isColliding = false;

  // The first link still has a box collider, so its stiffness can trigger a warning.
  params.links[0].contact.penaltyCoefficient = std::numeric_limits<real>::max();
  test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);
  auto* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  auto const& members = reg.get<CGroupMembers const>(GetEntity(actor->GetHandle())).actors;
  ASSERT_EQ(2, static_cast<int>(members.size()));
  EXPECT_FALSE(reg.all_of<TagUseContact>(members[0]));
  EXPECT_TRUE(reg.all_of<TagUseContact>(members[1]));
}

// Skin params whose shape handle is invalid describe a skin that cannot exist. Reject them rather
// than silently discarding every other skin setting. Articulated and
// soft-skinned actors also reject skins whose mesh has a node that no element references.
TEST_F(CreateSkinnedArticulatedActorTest, SkinWithoutValidShapeIsRejected) {
  auto params = MakeTwoLinkSkinnedParams(_mochiContext);
  params.skin->shape = ShapeHandle{};
  int const numActorsBefore = _scene->GetNumActors();

  EXPECT_EQ(nullptr, _scene->CreateArticulatedActor(params, test::ExpectNotOK{}));
  EXPECT_EQ(numActorsBefore, _scene->GetNumActors());

  NestedSoftActorParams softParams;
  softParams.shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
  SoftSkinnedActorParams softSkinnedParams;
  softSkinnedParams.softParams.push_back(softParams);
  for (ShapeHandle const& shape :
       {CreateUnitCubeTetMeshShapeWithSkinning(
            _mochiContext, /*boneIndex=*/0, /*addUnreferencedNode=*/true),
        CreateUnitCubeTriMeshShapeWithSkinning(_mochiContext, /*addUnreferencedNode=*/true)}) {
    params.skin->shape = shape;
    Error error;
    EXPECT_EQ(nullptr, _scene->CreateArticulatedActor(params, error));
    EXPECT_NOT_OK(error);
    // This skin has no blending data, so only an identical error shows the same check rejected it.
    softSkinnedParams.skeletonParams = params;
    Error blendedError;
    EXPECT_EQ(nullptr, _scene->CreateSoftSkinnedActor(softSkinnedParams, blendedError));
    EXPECT_STREQ(error.GetDescription(), blendedError.GetDescription());
  }
}

class CreateBlendedActorTest : public CreateSkinnedArticulatedActorTest {
 protected:
  // Add a nested soft body to the one-bone skeleton, using the given shape as its blended skin.
  SoftSkinnedActorParams MakeMinimalBlendedParams(ShapeHandle blendedSkinShape) {
    SoftSkinnedActorParams params;
    params.skeletonParams = MakeMinimalSkinnedParams(blendedSkinShape);
    NestedSoftActorParams softParams;
    softParams.name = "soft";
    softParams.shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
    softParams.isColliding = false;
    params.softParams = {softParams};
    return params;
  }
};

// On the soft-skinned path too, a link collides unless its isColliding is false.
TEST_F(CreateBlendedActorTest, LinkCollidesUnlessIsCollidingIsFalse) {
  ecs::Registry& reg = GetRegistry();
  for (bool const isColliding : {true, false}) {
    auto params = MakeMinimalBlendedParams(
        CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
    params.skeletonParams.links[0].isColliding = isColliding;
    auto* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
    ASSERT_NE(nullptr, actor);
    auto const linkHandles = actor->GetNestedLinkActors(test::ExpectOK{});
    ASSERT_EQ(1, isize(linkHandles));
    EXPECT_EQ(isColliding, reg.all_of<TagUseContact>(GetEntity(linkHandles[0])));
  }
}

// A nested soft actor with contact keeps it under a skin without blending data for it. The skin
// never contacts the nested soft actor.
TEST_F(CreateBlendedActorTest, SoftWithContactKeepsItUnderASkin) {
  ecs::Registry& reg = GetRegistry();
  auto params = MakeMinimalBlendedParams(CreateUnitCubeTetMeshShapeWithSkinning(_mochiContext));
  params.softParams[0].isColliding = true;

  auto* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  ActorHandle const soft = actor->GetNestedSoftActors(test::ExpectOK{})[0];
  EXPECT_TRUE(reg.all_of<TagUseContact>(GetEntity(soft)));
  EXPECT_FALSE(
      assert_cast<SceneImpl const*>(_scene)->IsActorContactEnabled(
          actor->GetHandle(), soft, test::ExpectOK{}));
  _scene->Step(0.01_r);
}

// A nested soft actor without contact is blended, and the skin collides in its place.
TEST_F(CreateBlendedActorTest, SoftWithoutContactIsBlended) {
  ecs::Registry& reg = GetRegistry();
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));

  auto* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  EXPECT_FALSE(
      reg.all_of<TagUseContact>(GetEntity(actor->GetNestedSoftActors(test::ExpectOK{})[0])));
}

// Blending is independent of contact: a nested soft actor without contact or blending data has no
// contact surface, and one with both keeps its contact and is blended.
TEST_F(CreateBlendedActorTest, BlendingIsIndependentOfContact) {
  ecs::Registry& reg = GetRegistry();
  for (bool const collidingAndBlended : {false, true}) {
    auto params = MakeMinimalBlendedParams(
        CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
    if (!collidingAndBlended) {
      params.softParams[0].name = "other";
    }
    params.softParams[0].isColliding = collidingAndBlended;

    auto* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
    ASSERT_NE(nullptr, actor);
    ecs::Entity const soft = GetEntity(actor->GetNestedSoftActors(test::ExpectOK{})[0]);
    EXPECT_EQ(collidingAndBlended, reg.all_of<TagUseContact>(soft));
    EXPECT_EQ(
        collidingAndBlended,
        !reg.get<CBlendingData>(GetEntity(actor->GetHandle()))[0].nodesSource.empty());
  }
}

// Parameterized over the body that carries inertia.
class ExternalPoseResetTest : public CreateBlendedActorTest,
                              public ::testing::WithParamInterface<bool> {
 protected:
  enum class Route { Links, Joints, Root };

  [[nodiscard]] static DynamicArray<real> CopyDisplacements(Actor const& actor) {
    return DynamicArray<real>(actor.GetDisplacements(test::ExpectOK{}));
  }

  void CheckExternalPoseReset(Route route) {
    bool const posedInertia = GetParam();
    _scene->SetGravity({});
    auto solverParams = _scene->GetSolverParams();
    solverParams.integrationMethod = IntegrationMethod::BDF3;
    _scene->SetSolverParams(solverParams, test::ExpectOK{});

    auto params = MakeMinimalBlendedParams(
        CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
    params.softParams[0].inertiaMode =
        posedInertia ? EnergyPoseMode::Posed : EnergyPoseMode::Unposed;
    params.softParams[0].hasStress = false;

    auto* parent = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
    ASSERT_NE(nullptr, parent);
    auto const linkHandles = parent->GetNestedLinkActors(test::ExpectOK{});
    auto const softHandles = parent->GetNestedSoftActors(test::ExpectOK{});
    ASSERT_EQ(1, isize(linkHandles));
    ASSERT_EQ(1, isize(softHandles));
    auto* link = _scene->GetActor(linkHandles[0]);
    auto* nested = _scene->GetActor(softHandles[0]);
    ASSERT_NE(nullptr, link);
    ASSERT_NE(nullptr, nested);

    TransformRT const linkInitial = link->GetRootTransform();
    auto const nestedInitial = CopyDisplacements(*nested);
    DynamicArray<real> elastic(nestedInitial.size(), 0_r);
    ASSERT_GT(elastic.size(), 3u);
    elastic[3] = 0.25_r;
    nested->SetDisplacements(elastic, test::ExpectOK{});

    for (int i = 0; i < 3; ++i) {
      _scene->Step(1e-3_r);
    }

    TransformRT const linkBefore = link->GetRootTransform();
    TransformRT const rootBefore = parent->GetRootTransform();
    auto const nestedBefore = CopyDisplacements(*nested);
    auto const parentBefore = CopyDisplacements(*parent);
    ASSERT_TRUE(NearEqual(linkInitial, linkBefore, kTolerance));
    ASSERT_FALSE(test::NearEqualSpan(nestedInitial, nestedBefore, kTolerance));
    ASSERT_TRUE(test::NearEqualSpan(parentBefore, nestedBefore, kTolerance));

    auto& reg = GetRegistry();
    ecs::Entity const parentEntity = GetEntity(parent);
    ecs::Entity const linkEntity = GetEntity(link);
    ecs::Entity const nestedEntity = GetEntity(nested);
    ASSERT_FALSE(reg.get<CIntegrationArticulatedReducedPose const>(parentEntity).prevSteps.empty());
    ASSERT_FALSE(reg.get<CIntegrationArticulatedJointVels const>(parentEntity).prevSteps.empty());
    ASSERT_FALSE(reg.get<CIntegrationRigidVels const>(linkEntity).prevSteps.empty());
    ASSERT_FALSE(reg.get<CIntegrationDisplacementSlices const>(nestedEntity).prevSteps.empty());
    ASSERT_FALSE(reg.get<CConservativeStepBounds const>(linkEntity).needsNextStepRelaxation);
    ASSERT_FALSE(reg.get<CConservativeStepBounds const>(nestedEntity).needsNextStepRelaxation);
    ASSERT_NE(ConvergenceStatus::None, reg.get<CConvergenceStatus const>(parentEntity).stepStatus);
    std::array const affected{parentEntity, linkEntity, nestedEntity};
    // Seed joint friction anchors: setting the joint positions drops them, moving the root keeps
    // them.
    auto& jointAnchors = reg.get<CArticulatedJointFrictionAnchors>(parentEntity).value;
    auto const& currentPose =
        reg.get<CArticulatedReducedPose<TimeStep::Current> const>(parentEntity).value;
    jointAnchors.Resize(currentPose.Rows());
    jointAnchors = currentPose;
    ColumnVector<real> const seededJointAnchors = jointAnchors.Duplicate();
    FrictionAnchor const seededAnchor{
        .sample = 0, .collider = entt::to_integral(linkEntity), .point = Double3{1.0, 0.0, 0.0}};
    ASSERT_TRUE(
        (reg.all_of<CFrictionAnchors<AnchorSet::Active>, CFrictionAnchors<AnchorSet::Pending>>(
            parentEntity)));
    for (auto const actorEntity : affected) {
      if (auto* active = reg.try_get<CFrictionAnchors<AnchorSet::Active>>(actorEntity)) {
        active->anchors = {seededAnchor};
        reg.get<CFrictionAnchors<AnchorSet::Pending>>(actorEntity).anchors = active->anchors;
      }
    }

    Real3 constexpr kTranslation{1_r, 0_r, 0_r};
    switch (route) {
      case Route::Links: {
        DynamicArray<TransformRT> links(1);
        parent->GetArticulatedLinkTransforms(links, test::ExpectOK{});
        links[0].SetTranslation(links[0].GetTranslation() + kTranslation);
        parent->SetArticulatedPoseFromLinks(links, test::ExpectOK{});
        break;
      }
      case Route::Joints: {
        DynamicArray<real> pose(parent->GetNumDofs());
        parent->GetArticulatedPose(pose, test::ExpectOK{});
        ASSERT_FALSE(pose.empty());
        pose[0] += kTranslation[0];
        parent->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
        break;
      }
      case Route::Root: {
        TransformRT root = rootBefore;
        root.SetTranslation(root.GetTranslation() + kTranslation);
        parent->SetRootTransform(root, test::ExpectOK{});
        break;
      }
    }

    Real3 const translationBefore =
        route == Route::Root ? rootBefore.GetTranslation() : linkBefore.GetTranslation();
    Real3 const translationAfter = route == Route::Root
        ? parent->GetRootTransform().GetTranslation()
        : link->GetRootTransform().GetTranslation();
    EXPECT_TRUE(NearEqual(translationBefore + kTranslation, translationAfter, kTolerance));
    auto const nestedAfter = CopyDisplacements(*nested);
    auto const parentAfter = CopyDisplacements(*parent);
    if (route == Route::Root) {
      // The skin and the nested soft actor move with the root.
      EXPECT_TRUE(test::NearEqualSpan(parentBefore, parentAfter, kTolerance));
      EXPECT_TRUE(test::NearEqualSpan(nestedBefore, nestedAfter, kTolerance));
      EXPECT_EQ(translationAfter, nested->GetRootTransform().GetTranslation());
    } else {
      EXPECT_TRUE(
          DisplacementsMatchTranslation(nestedBefore, nestedAfter, kTranslation, kTolerance));
      EXPECT_TRUE(test::NearEqualSpan(parentAfter, nestedAfter, kTolerance));
    }

    EXPECT_TRUE(reg.get<CIntegrationArticulatedReducedPose const>(parentEntity).prevSteps.empty());
    EXPECT_TRUE(reg.get<CIntegrationArticulatedJointVels const>(parentEntity).prevSteps.empty());
    EXPECT_TRUE(reg.get<CIntegrationRigidVels const>(linkEntity).prevSteps.empty());
    EXPECT_TRUE(reg.get<CIntegrationDisplacementSlices const>(nestedEntity).prevSteps.empty());
    EXPECT_TRUE(reg.get<CConservativeStepBounds const>(linkEntity).needsNextStepRelaxation);
    EXPECT_TRUE(reg.get<CConservativeStepBounds const>(nestedEntity).needsNextStepRelaxation);
    EXPECT_EQ(ConvergenceStatus::None, reg.get<CConvergenceStatus const>(parentEntity).stepStatus);
    if (route == Route::Root) {
      EXPECT_TRUE(test::NearEqualMatrices(jointAnchors, seededJointAnchors, 0_r));
    } else {
      EXPECT_EQ(jointAnchors.Rows(), 0);
    }
    for (auto const actorEntity : affected) {
      // Only the actors that can hold anchors or be colliders with anchors take requests.
      auto const* request = reg.try_get<CFrictionAnchorClearRequest const>(actorEntity);
      EXPECT_EQ(
          reg.all_of<CFrictionAnchors<AnchorSet::Active>>(actorEntity) ||
              HasFrictionAnchors(reg, actorEntity),
          request != nullptr);
      EXPECT_TRUE(!request || request->requested);
    }
    ApplyFrictionAnchorClearRequests(reg);
    for (auto const actorEntity : affected) {
      if (auto const* active = reg.try_get<CFrictionAnchors<AnchorSet::Active>>(actorEntity)) {
        auto const& pending = reg.get<CFrictionAnchors<AnchorSet::Pending>>(actorEntity).anchors;
        EXPECT_TRUE(active->anchors.empty());
        EXPECT_TRUE(pending.empty());
      }
    }
  }
};

// Guards link-authored resets against stale dependent state and integration history.
TEST_P(ExternalPoseResetTest, FromLinksPublishesDerivedState) {
  CheckExternalPoseReset(Route::Links);
}

// Guards joint-authored resets against stale dependent state and integration history.
TEST_P(ExternalPoseResetTest, FromJointsPublishesDerivedState) {
  CheckExternalPoseReset(Route::Joints);
}

// Guards root-transform resets against stale dependent state and integration history.
TEST_P(ExternalPoseResetTest, FromRootPublishesDerivedState) {
  CheckExternalPoseReset(Route::Root);
}

INSTANTIATE_TEST_SUITE_P(Configurations, ExternalPoseResetTest, ::testing::Bool());

// Parameterized over the body, unposed (false) or posed (true), that carries inertia and the one
// that carries stress. Without stress, the body with inertia copies its stored mass matrix into its
// dresidual; with stress, its element loop adds the mass. Gravity, which only the posed body may
// have, is always on.
class NestedSoftInertiaTest : public CreateBlendedActorTest,
                              public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(NestedSoftInertiaTest, UniformTranslationAssembly) {
  auto const [posedInertia, posedStress] = GetParam();
  real constexpr kDensity = 2_r;
  real constexpr kRtol = 1e-5_r;
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
  params.softParams[0].inertiaMode = posedInertia ? EnergyPoseMode::Posed : EnergyPoseMode::Unposed;
  params.softParams[0].stressMode = posedStress ? EnergyPoseMode::Posed : EnergyPoseMode::Unposed;

  auto* parent = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, parent);
  auto const softHandles = parent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(softHandles));
  Actor* nested = _scene->GetActor(softHandles[0]);
  // A step sets the stage time step that the checks use.
  _scene->Step(1e-2_r);

  // The stored mass matrix, the element loop's mass and the lumped mass must all follow
  // SetSoftMaterialParams and SetDensity.
  auto const expectMass = [&](real density) {
    // The unit cube's lumped mass adds up to its density, per DoF component.
    auto const& lumpedMass = GetRegistry().get<CLumpedMassMatrix const>(GetEntity(nested)).values;
    EXPECT_NEAR_RTOL(3_r * density, HSum(MakeConstSpan(lumpedMass)), kRtol);
    test::ExpectUniformTranslationAssembly(_scene, nested, kRtol);
  };
  SoftMaterialParams material = nested->GetSoftMaterialParams(test::ExpectOK{});
  material.density = kDensity;
  material.massDampingCoefficient = 3_r;
  // Keeps stress round-off out of the residual of a posed body with gravity but no inertia.
  material.neoHookean.youngsModulus = 1e-10_r;
  nested->SetSoftMaterialParams(material, test::ExpectOK{});
  expectMass(kDensity);
  nested->SetDensity(2_r * kDensity, test::ExpectOK{});
  expectMass(2_r * kDensity);
}

INSTANTIATE_TEST_SUITE_P(
    PosedInertiaAndStress,
    NestedSoftInertiaTest,
    ::testing::Combine(::testing::Bool(), ::testing::Bool()));

TEST_F(CreateBlendedActorTest, NestedDisplacementSettersPublishDerivedState) {
  real constexpr kSoftWeight = 0.5_r;
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}, kSoftWeight));
  params.softParams[0].inertiaMode = EnergyPoseMode::Posed;
  params.softParams[0].hasStress = false;

  auto* parent = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, parent);
  auto const softHandles = parent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(softHandles));
  auto* nested = _scene->GetActor(softHandles[0]);
  ASSERT_NE(nullptr, nested);

  DynamicArray<real> jointVelocity(6, 0_r);
  jointVelocity[5] = 1_r;
  parent->SetArticulatedJointVelocities(jointVelocity, test::ExpectOK{});

  auto& reg = GetRegistry();
  ecs::Entity const parentEntity = GetEntity(parent);
  ecs::Entity const nestedEntity = GetEntity(nested);
  DynamicArray<real> const childBaseline(nested->GetDisplacements(test::ExpectOK{}));
  DynamicArray<real> const parentBaseline(parent->GetDisplacements(test::ExpectOK{}));
  auto const& childVelocity =
      reg.get<CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned> const>(
             nestedEntity)
          .value;
  ColumnVector<real> const childVelocityBaseline = childVelocity;
  reg.get<CConservativeStepBounds>(nestedEntity).needsNextStepRelaxation = false;
  reg.get<CConservativeStepBounds>(parentEntity).needsNextStepRelaxation = false;

  auto const primeHistory = [&] {
    auto& parentPoses = reg.get<CIntegrationArticulatedReducedPose>(parentEntity);
    parentPoses.prevSteps.clear();
    parentPoses.prevSteps.emplace_back(
        reg.get<CArticulatedReducedPose<TimeStep::Current> const>(parentEntity).value);
    auto& parentVels = reg.get<CIntegrationArticulatedJointVels>(parentEntity);
    parentVels.prevSteps.clear();
    parentVels.prevSteps.emplace_back(
        reg.get<CArticulatedJointVels<TimeStep::Current> const>(parentEntity).value);
    auto& nestedDisplacements = reg.get<CIntegrationDisplacementSlices>(nestedEntity);
    nestedDisplacements.prevSteps.clear();
    nestedDisplacements.prevSteps.emplace_back(
        reg.get<CDisplacementSlice<real, TimeStep::Current> const>(nestedEntity).value);
    auto& convergence = reg.get<CConvergenceStatus>(parentEntity);
    convergence.stageStatus = ConvergenceStatus::Converged;
    convergence.stepStatus = ConvergenceStatus::Converged;
  };
  auto const expectHistoryReset = [&] {
    EXPECT_TRUE(reg.get<CIntegrationArticulatedReducedPose const>(parentEntity).prevSteps.empty());
    EXPECT_TRUE(reg.get<CIntegrationArticulatedJointVels const>(parentEntity).prevSteps.empty());
    EXPECT_TRUE(reg.get<CIntegrationDisplacementSlices const>(nestedEntity).prevSteps.empty());
    EXPECT_EQ(ConvergenceStatus::None, reg.get<CConvergenceStatus const>(parentEntity).stageStatus);
    EXPECT_EQ(ConvergenceStatus::None, reg.get<CConvergenceStatus const>(parentEntity).stepStatus);
  };

  // A rotational skeleton velocity makes the skinned velocity depend on node position.
  DynamicArray<real> elastic(childBaseline.size(), 0_r);
  ASSERT_GT(elastic.size(), 3u);
  elastic[3] = 0.25_r;
  primeHistory();
  nested->SetDisplacements(elastic, test::ExpectOK{});
  expectHistoryReset();

  DynamicArray<real> const childAfterSet(nested->GetDisplacements(test::ExpectOK{}));
  DynamicArray<real> const parentAfterSet(parent->GetDisplacements(test::ExpectOK{}));
  EXPECT_FALSE(test::NearEqualSpan(childBaseline, childAfterSet, kTolerance));
  ASSERT_EQ(parentBaseline.size(), childBaseline.size());
  ASSERT_EQ(childAfterSet.size(), childBaseline.size());
  DynamicArray<real> expectedParent(parentBaseline);
  for (int i = 0; i < isize(expectedParent); ++i) {
    expectedParent[i] += kSoftWeight * (childAfterSet[i] - childBaseline[i]);
  }
  EXPECT_TRUE(test::NearEqualSpan(expectedParent, parentAfterSet, kTolerance));

  ColumnVector<real> const childVelocityAfterSet = childVelocity;
  ColumnVector<real> const childVelocityChange = childVelocityAfterSet - childVelocityBaseline;
  EXPECT_GT(childVelocityChange.Norm(), kTolerance);
  EXPECT_TRUE(reg.get<CConservativeStepBounds const>(nestedEntity).needsNextStepRelaxation);
  EXPECT_TRUE(reg.get<CConservativeStepBounds const>(parentEntity).needsNextStepRelaxation);

  // Repeating the same update must not apply blending a second time.
  primeHistory();
  nested->SetDisplacements(elastic, test::ExpectOK{});
  expectHistoryReset();
  EXPECT_SPAN_EQ(parent->GetDisplacements(test::ExpectOK{}), parentAfterSet);
  Compare(AsConstView(childVelocityAfterSet), AsConstView(childVelocity), kTolerance);
  // Resetting elastic state must restore the skeleton-driven displacement and velocity.
  primeHistory();
  nested->SetZeroDisplacementsAndVelocities(test::ExpectOK{});
  expectHistoryReset();

  EXPECT_TRUE(
      test::NearEqualSpan(childBaseline, nested->GetDisplacements(test::ExpectOK{}), kTolerance));
  EXPECT_TRUE(
      test::NearEqualSpan(parentBaseline, parent->GetDisplacements(test::ExpectOK{}), kTolerance));
  auto const& currentDisplacement =
      reg.get<CDisplacementSlice<real, TimeStep::Current> const>(nestedEntity);
  auto const& previousDisplacement =
      reg.get<CDisplacementSlice<real, TimeStep::Previous> const>(nestedEntity);
  auto const& currentVelocity =
      reg.get<CVelocitySlice<real, TimeStep::Current> const>(nestedEntity);
  auto const& previousVelocity =
      reg.get<CVelocitySlice<real, TimeStep::Previous> const>(nestedEntity);
  EXPECT_EQ(0_r, currentDisplacement.value.Norm());
  EXPECT_EQ(0_r, previousDisplacement.value.Norm());
  EXPECT_EQ(0_r, currentVelocity.value.Norm());
  EXPECT_EQ(0_r, previousVelocity.value.Norm());
  Compare(AsConstView(childVelocityBaseline), AsConstView(childVelocity), kTolerance);
}

TEST_F(CreateBlendedActorTest, TetMesh) {
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));

  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  EXPECT_EQ(ActorType::Articulated, actor->GetType());
}

TEST_F(CreateBlendedActorTest, TriMesh) {
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTriBlendedSkinShape(_mochiContext, DynamicString{"soft"}));

  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  EXPECT_EQ(ActorType::Articulated, actor->GetType());
}

TEST_F(CreateBlendedActorTest, NonIdentityRootKeepsRestDisplacementsLocal) {
  _scene->SetGravity({});
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
  // Far from the origin, where float world positions round by more than the tolerance.
  params.skeletonParams.worldFromRoot = TransformRT{
      Quaternion::FromRotationVector(Real3{0.2_r, -0.3_r, 0.4_r}),
      Real3{5000.3_r, -6000.7_r, 4500.1_r}};

  auto* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  Actor* nested = _scene->GetActor(actor->GetNestedSoftActors(test::ExpectOK{})[0]);
  EXPECT_EQ(TransformRT{actor->GetRootTransform().GetTranslation()}, nested->GetRootTransform());
  DynamicArray<real> const nestedRest(nested->GetDisplacements(test::ExpectOK{}));

  auto const displacements = actor->GetDisplacements(test::ExpectOK{});
  DynamicArray<real> const expected(displacements.size(), 0_r);
  EXPECT_TRUE(test::NearEqualSpan(expected, displacements, kTolerance));

  // The actor stays at rest over a step.
  _scene->Step(1e-2_r);
  EXPECT_TRUE(test::NearEqualSpan(expected, actor->GetDisplacements(test::ExpectOK{}), kTolerance));
  EXPECT_TRUE(
      test::NearEqualSpan(nestedRest, nested->GetDisplacements(test::ExpectOK{}), kTolerance));

  // The skin follows the soft actor, and both follow the link.
  DynamicArray<real> elastic(expected);
  elastic[3] = 0.25_r;
  nested->SetDisplacements(elastic, test::ExpectOK{});
  EXPECT_TRUE(test::NearEqualSpan(elastic, actor->GetDisplacements(test::ExpectOK{}), kTolerance));

  DynamicArray<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  Real3 constexpr kTranslation{0.1_r, -0.2_r, 0.3_r};
  for (int axis = 0; axis < 3; ++axis) {
    pose[axis] += kTranslation[axis];
  }
  actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});

  EXPECT_TRUE(DisplacementsMatchTranslation(
      elastic, actor->GetDisplacements(test::ExpectOK{}), kTranslation, kTolerance));
}

TEST_F(CreateBlendedActorTest, EmptyActiveNodesLeaveDerivedStateUnchanged) {
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
  params.skeletonParams.skin->boundarySubsampling = MakeSubsampling(0_r);
  auto* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto& reg = GetRegistry();
  ecs::Entity const entity = GetEntity(actor);
  ASSERT_EQ(0, reg.get<CActiveUniqueNodes const>(entity).Count());
  auto& displacements =
      reg.get<CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned>>(entity)
          .value;
  displacements.SetConstant(9_r);
  ColumnVector<real> const expectedDisplacements(displacements);

  blended::UpdateDerivedStatePipeline(reg, MakeSingletonConstSpan(entity));

  EXPECT_TRUE(test::NearEqualMatrices(expectedDisplacements, displacements));
}

// With a force query, UpdateQueries describes all nodes of a subsampled blended skin, blending
// included, at the pose that pending boundary conditions move to.
TEST_F(CreateBlendedActorTest, UpdateQueriesBlendsAllNodesAtEvaluatedPose) {
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
  params.skeletonParams.skin->boundarySubsampling = MakeSubsampling(0.1_r);
  Actor* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  // Subsampling leaves some of the 8 nodes inactive.
  ASSERT_LT(ecs::Get<CActiveUniqueNodes const>(GetRegistry(), GetEntity(actor)).Count(), 8);

  // A deformed nested soft actor makes blending differ from skinning.
  Actor* nested = _scene->GetActor(actor->GetNestedSoftActors(test::ExpectOK{})[0]);
  DynamicArray<real> elastic(nested->GetDisplacements(test::ExpectOK{}).size(), 0_r);
  elastic[3] = 0.25_r;
  nested->SetDisplacements(elastic, test::ExpectOK{});

  actor->RegisterQueryAndCompute(QueryType::SurfaceNodePositions, test::ExpectOK{});
  // A force query makes UpdateQueries evaluate forces.
  actor->RegisterQuery(QueryType::ArticulatedJointWrenches, test::ExpectOK{});
  DynamicArray<real> const positions(actor->GetSurfaceMeshNodePositionsLocal(test::ExpectOK{}));

  DynamicArray<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  Real3 constexpr kTranslation{0.1_r, 0_r, 0_r};
  pose[0] += kTranslation[0];
  DynamicArray<int> dofs(pose.size());
  std::iota(dofs.begin(), dofs.end(), 0);
  actor->AddBoundaryConditionDofsWorld(dofs, pose, test::ExpectOK{});
  _scene->UpdateQueries(test::ExpectOK{});

  EXPECT_TRUE(DisplacementsMatchTranslation(
      positions,
      actor->GetSurfaceMeshNodePositionsLocal(test::ExpectOK{}),
      kTranslation,
      kTolerance));
}

// A soft-skinned actor cannot be bound to a zero-dof (all-Hard) skeleton: there is no joint
// Jacobian to deform the soft bodies, so creation must fail with an error.
TEST_F(CreateBlendedActorTest, ZeroDofHardSkeletonRejected) {
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
  params.skeletonParams.joints = {{.type = ArticulatedJointType::Hard}};

  EXPECT_EQ(nullptr, _scene->CreateSoftSkinnedActor(params, test::ExpectNotOK{}));
}

// Nested actors cannot be destroyed individually, and destroying the blended skeleton must also
// destroy the nested soft actors it owns.
TEST_F(CreateBlendedActorTest, DestroyBlendedActorDestroysNestedActors) {
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));

  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  EXPECT_GT(_scene->GetNumActors(), 1);

  for (ActorHandle const nested :
       {actor->GetNestedLinkActors(test::ExpectOK{})[0],
        actor->GetNestedSoftActors(test::ExpectOK{})[0]}) {
    {
      test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);
      _scene->DestroyActor(nested);
    }
    ASSERT_NE(nullptr, _scene->GetActor(nested));
  }

  _scene->Step(1e-2_r);

  _scene->DestroyActor(actor->GetHandle());

  EXPECT_EQ(0, _scene->GetNumActors());
  _scene->Step(1e-2_r);
}

// Creation fails after the nested soft actors are initialized if the skin subsampling is invalid,
// and after only the first of two is initialized if the second has both posed and unposed inertia.
TEST_F(CreateBlendedActorTest, FailedCreationLeavesSceneUnchanged) {
  auto params = MakeMinimalBlendedParams(
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));

  // A limited root joint gives the skeleton a joint-limit constraint for the rollback to destroy.
  params.skeletonParams.joints[0].type = ArticulatedJointType::Spherical;
  params.skeletonParams.joints[0].minLimit = Real3{-1_r, -1_r, -1_r};
  params.skeletonParams.joints[0].maxLimit = Real3{1_r, 1_r, 1_r};

  auto invalidSubsampling = params;
  invalidSubsampling.skeletonParams.skin->boundarySubsampling = MakeSubsampling(2_r);

  // Without a skin, nothing fails before the second soft actor, whose material is invalid.
  auto invalidMaterial = params;
  invalidMaterial.skeletonParams.skin.reset();
  invalidMaterial.softParams.push_back(params.softParams[0]);
  invalidMaterial.softParams[1].name = "other_soft";
  invalidMaterial.softParams[1].material.density = -1_r;

  int const numActorsBefore = _scene->GetNumActors();
  int const numConstraintsBefore = _scene->GetNumConstraints();

  for (auto const& invalidParams : {invalidSubsampling, invalidMaterial}) {
    EXPECT_EQ(nullptr, _scene->CreateSoftSkinnedActor(invalidParams, test::ExpectNotOK{}));
    EXPECT_EQ(numActorsBefore, _scene->GetNumActors());
    EXPECT_EQ(numConstraintsBefore, _scene->GetNumConstraints());
  }

  _scene->Step(1e-2_r);
}

enum class NonCollider {
  TriangleSkin,
  BlendedSkin,
  NestedSoft,
  Soft,
  ContactSkinSoft,
  Shell,
  ContactSkinShell,
  Rod,
  ContactSkinRod,
};

// Vary the colliding geometry, static vs. dynamic collider and explicit vs. implicit normals.
class NonColliderContactInputsTest
    : public CreateBlendedActorTest,
      public ::testing::WithParamInterface<std::tuple<NonCollider, bool, bool>> {
 protected:
  Actor* CreateFallingActor(Scene* scene) {
    NonCollider const kind = std::get<0>(GetParam());
    switch (kind) {
      case NonCollider::TriangleSkin: {
        auto params =
            MakeMinimalSkinnedParams(CreateUnitCubeTriMeshShapeWithSkinning(_mochiContext));
        params.links[0].isColliding = false;
        return scene->CreateArticulatedActor(params, test::ExpectOK{});
      }
      case NonCollider::BlendedSkin:
      case NonCollider::NestedSoft: {
        auto params = MakeMinimalBlendedParams(
            CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}));
        params.skeletonParams.links[0].isColliding = false;
        if (kind == NonCollider::NestedSoft) {
          params.skeletonParams.skin.reset();
          params.softParams[0].isColliding = true;
        }
        return scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
      }
      case NonCollider::Soft:
      case NonCollider::ContactSkinSoft: {
        SoftActorParams params;
        params.useContactSkin = kind == NonCollider::ContactSkinSoft;
        params.shape = params.useContactSkin
            ? _mochiContext->CreateModelShape(
                  test::CreateUnitCubeContactSkinModel(), test::ExpectOK{})
            : test::CreateUnitCubeTetMeshShape(_mochiContext);
        return scene->CreateSoftActor(params, test::ExpectOK{});
      }
      case NonCollider::Shell:
      case NonCollider::ContactSkinShell: {
        // Use the cube surface as both the shell and its optional contact skin.
        ModelData model = test::CreateUnitCubeContactSkinModel();
        model.mesh = model.contactSkinMesh;
        model.mesh->skinning.reset();
        ShellActorParams params;
        params.colliderType = ColliderType::None;
        params.useContactSkin = kind == NonCollider::ContactSkinShell;
        if (!params.useContactSkin) {
          model.contactSkinMesh.reset();
        }
        params.shape = _mochiContext->CreateModelShape(model, test::ExpectOK{});
        return scene->CreateShellActor(params, test::ExpectOK{});
      }
      case NonCollider::Rod:
      case NonCollider::ContactSkinRod: {
        // A V spanning the same unit cube.
        DynamicArray<Real3> const nodes = {
            Real3{0_r, 1_r, 0.5_r},
            Real3{0.25_r, 0.5_r, 0.5_r},
            Real3{0.5_r, 0_r, 0.5_r},
            Real3{0.75_r, 0.5_r, 0.5_r},
            Real3{1_r, 1_r, 0.5_r}};
        DynamicArray<Real3> const axes(isize(nodes) - 1, Real3{0_r, 0_r, 1_r});
        RodActorParams params;
        params.useContactSkin = kind == NonCollider::ContactSkinRod;
        params.shape = params.useContactSkin
            ? _mochiContext->CreateModelShape(
                  experimental::GenerateTubularRodModelData(
                      nodes,
                      axes,
                      /*radius*/ 0.01_r,
                      /*numCrossSectionSegments*/ 8,
                      /*isClosedLoop*/ false,
                      test::ExpectOK{}),
                  test::ExpectOK{})
            : experimental::CreatePolylineShape(
                  _mochiContext, nodes, axes, /*isClosedLoop*/ false, test::ExpectOK{});
        return scene->CreateRodActor(params, test::ExpectOK{});
      }
    }
    return nullptr;
  }

  Actor* CreateBox(Scene* scene, Real3 const& position, bool isStatic) {
    RigidActorParams params;
    params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
    params.colliderType = ColliderType::Box;
    params.isStatic = isStatic;
    params.hasGravity = false;
    params.worldFromLocal = TransformRT{position};
    return scene->CreateRigidActor(params, test::ExpectOK{});
  }

  // Create the falling actor above a floor. Returns the colliding actor, its root and the floor.
  std::tuple<Actor*, Actor*, Actor*> CreateFallingScene(Scene* scene) {
    auto const [kind, staticCollider, explicitNormals] = GetParam();
    scene->SetGravity(kDefaultGravity);
    SolverParams params = scene->GetSolverParams();
    params.integrationMethod = IntegrationMethod::BackwardEuler;
    params.experimentalEval.explicitNormals = explicitNormals;
    scene->SetSolverParams(params, test::ExpectOK{});
    Actor* const floor = CreateBox(scene, Real3{0_r, -1.15_r, 0_r}, staticCollider);
    Actor* const root = CreateFallingActor(scene);
    Actor* const actor = kind == NonCollider::NestedSoft
        ? scene->GetActor(root->GetNestedSoftActors(test::ExpectOK{})[0])
        : root;
    return {actor, root, floor};
  }
};

TEST_P(NonColliderContactInputsTest, SkipsGeometryOnlyWithoutCandidates) {
  bool const staticCollider = std::get<1>(GetParam());
  bool const explicitNormals = std::get<2>(GetParam());
  Scene* const reference = _mochiContext->CreateScene("Reference");
  ASSERT_NE(nullptr, reference);
  MOCHI_DEFER(_mochiContext->DestroyScene(reference));
  auto const [actor, root, floor] = CreateFallingScene(_scene);
  auto const [refActor, refRoot, refFloor] = CreateFallingScene(reference);
  actor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  refActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});

  // The extra box is within the conservative margin, but never touches the falling actor.
  Actor* const box = CreateBox(reference, Real3{-1.02_r, 0_r, 0_r}, /*isStatic*/ true);
  auto& reg = GetRegistry();
  auto& refReg = test::GetRegistry(reference);
  ecs::Entity const e = GetEntity(actor);
  ecs::Entity const ref = mochi::GetEntity(refReg, refActor->GetHandle(), test::ExpectOK{});
  ecs::Entity const side = mochi::GetEntity(refReg, box->GetHandle(), test::ExpectOK{});
  auto const step = [&]() {
    _scene->Step(CSceneTime::kDefaultTimeStep);
    reference->Step(CSceneTime::kDefaultTimeStep);
    EXPECT_TRUE(
        Contains(ecs::Get<CConservativePotentialColliders<false> const>(refReg, ref), side));
    EXPECT_FALSE(Contains(ecs::Get<CPotentialColliders<false> const>(refReg, ref), side));
    bool const hasCandidate =
        !ecs::Get<CConservativePotentialColliders<false> const>(reg, e).empty() ||
        !ecs::Get<CConservativePotentialColliders<true> const>(reg, e).empty();
    EXPECT_EQ(test::GetDofValues(*refRoot), test::GetDofValues(*root));
    if (actor->GetType() != ActorType::Rod) {
      EXPECT_SPAN_EQ(
          refActor->GetDisplacements(test::ExpectOK{}), actor->GetDisplacements(test::ExpectOK{}));
    }
    EXPECT_EQ(
        refActor->GetContactForceWorld(test::ExpectOK{}),
        actor->GetContactForceWorld(test::ExpectOK{}));
    return hasCandidate;
  };

  // The first step relaxes new actors' conservative bounds. Then the floor is out of range
  // until the actor has fallen far enough to pick it up again.
  EXPECT_TRUE(step());
  auto const& current = ecs::Get<CContactSamples<TimeStep::Current> const>(reg, e).positions;
  auto const& start = ecs::Get<CContactSamples<TimeStep::StageStart> const>(reg, e).positions;
  DynamicArray<Real3> const initialCurrent(current);
  DynamicArray<Real3> const initialStart(start);

  EXPECT_FALSE(step());
  EXPECT_SPAN_EQ(initialCurrent, current);
  EXPECT_SPAN_EQ(initialStart, start);
  EXPECT_EQ(0_r, Norm(actor->GetContactForceWorld(test::ExpectOK{})));
  for (int i = 0; Norm(refActor->GetContactForceWorld(test::ExpectOK{})) == 0_r; ++i) {
    ASSERT_LT(i, 50);
    step();
  }
  // Start one more step in contact so explicit normals also have stage-start records to clear.
  EXPECT_TRUE(step());
  auto const& currentAsync = ecs::Get<CActiveCollisions<false, TimeStep::Current> const>(reg, e);
  auto const& currentSync = ecs::Get<CActiveCollisions<true, TimeStep::Current> const>(reg, e);
  auto const& startAsync = ecs::Get<CActiveCollisions<false, TimeStep::StageStart> const>(reg, e);
  auto const& startSync = ecs::Get<CActiveCollisions<true, TimeStep::StageStart> const>(reg, e);
  ASSERT_TRUE(staticCollider ? currentAsync.HasContact() : currentSync.HasContact());
  EXPECT_EQ(explicitNormals, startAsync.HasColliders() || startSync.HasColliders());
  for (auto const& [scene, a, other] :
       {std::tuple{_scene, root, floor}, std::tuple{reference, refRoot, refFloor}}) {
    scene->EnableActorContactSymmetric(
        a->GetHandle(),
        other->GetHandle(),
        /*enable*/ false,
        IncludeNestedActors::Yes,
        test::ExpectOK{});
  }
  EXPECT_FALSE(step());
  EXPECT_EQ(0_r, Norm(actor->GetContactForceWorld(test::ExpectOK{})));
  EXPECT_FALSE(currentAsync.HasColliders() || currentSync.HasColliders());
  EXPECT_FALSE(startAsync.HasColliders() || startSync.HasColliders());
}

// Contact points lie on the triangle they name, except those of rods, which name none.
TEST_P(NonColliderContactInputsTest, ContactPointsNameTheirTriangle) {
  NonCollider const kind = std::get<0>(GetParam());
  Actor* const actor = std::get<0>(CreateFallingScene(_scene));
  bool const isRod = actor->GetType() == ActorType::Rod;
  bool const usesSkin =
      kind == NonCollider::ContactSkinSoft || kind == NonCollider::ContactSkinShell;
  actor->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
  if (!isRod) {
    actor->RegisterQuery(
        usesSkin ? QueryType::ContactSkinNodePositions : QueryType::SurfaceNodePositions,
        test::ExpectOK{});
  }

  Span<ContactPoint const> points;
  for (int i = 0; points.empty(); ++i) {
    ASSERT_LT(i, 50);
    _scene->Step(CSceneTime::kDefaultTimeStep);
    points = actor->GetContactPointsWorld(test::ExpectOK{});
  }

  if (isRod) {
    for (ContactPoint const& point : points) {
      EXPECT_EQ(actor->GetHandle(), point.actorA);
      EXPECT_EQ(0, point.elementIndex);
      EXPECT_EQ(Real3{}, point.parametricCoords);
    }
    return;
  }

  auto const triangles = Unflatten<Int3 const>(
      (usesSkin ? actor->GetContactSkinMesh() : actor->GetSurfaceMesh()).connectivity);
  auto const positions = Unflatten<Real3 const>(
      usesSkin ? actor->GetContactSkinMeshNodePositionsLocal(test::ExpectOK{})
               : actor->GetSurfaceMeshNodePositionsLocal(test::ExpectOK{}));
  for (ContactPoint const& point : points) {
    EXPECT_EQ(actor->GetHandle(), point.actorA);
    ASSERT_GE(point.elementIndex, 0);
    ASSERT_LT(point.elementIndex, isize(triangles));
    EXPECT_NEAR_EQ(1_r, Sum(point.parametricCoords));
    Real3 position = {};
    for (int k = 0; k < 3; ++k) {
      EXPECT_GE(point.parametricCoords[k], 0_r);
      position += point.parametricCoords[k] * positions[triangles[point.elementIndex][k]];
    }
    EXPECT_NEAR_EQ(actor->GetRootTransform().TransformPoint(position), point.posA);
  }
}

INSTANTIATE_TEST_SUITE_P(
    GeometryColliderAndNormals,
    NonColliderContactInputsTest,
    ::testing::Combine(
        ::testing::Values(
            NonCollider::TriangleSkin,
            NonCollider::BlendedSkin,
            NonCollider::NestedSoft,
            NonCollider::Soft,
            NonCollider::ContactSkinSoft,
            NonCollider::Shell,
            NonCollider::ContactSkinShell,
            NonCollider::Rod,
            NonCollider::ContactSkinRod),
        ::testing::Bool(),
        ::testing::Bool()));
