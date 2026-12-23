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
#include "mochi_constraint_test.h"

#include <array>
#include <limits>

using namespace mochi;
using namespace mochi::test;
using namespace mochi::constraint_test;

/********************************************************************************
  DeformableNodeToDeformableNodeConstraint
********************************************************************************/
namespace {

struct DeformableNodeToDeformableNodeData {
  static bool constexpr kHasDifferentiableTarget = false;
  static bool constexpr kHasMixedLinks = false;
  TimeStepPair<Real3> dispA = {};
  TimeStepPair<Real3> dispB = {};

  template <TimeStep kTimeStep>
  void InitState(entt::registry& reg, Span<entt::entity const> entities) {
    SetSoftState<kTimeStep>(reg, entities[0], dispA[kTimeStep]);
    SetSoftState<kTimeStep>(reg, entities[1], dispB[kTimeStep]);
  }

  template <TimeStep kTimeStep>
  void AddToState(
      entt::registry& reg,
      Span<entt::entity const> entities,
      int idxi,
      real di,
      int idxj,
      real dj) {
    AddToSoftState<kTimeStep>(reg, entities[idxi / 3], idxi % 3, di);
    AddToSoftState<kTimeStep>(reg, entities[idxj / 3], idxj % 3, dj);
  }

  ConstraintHandle InitConstraint(
      entt::registry& reg,
      Scene* scene,
      Span<entt::entity const> entities,
      real stiffness,
      real damping,
      real saturation,
      real dtStage,
      Real3& cVal,
      Real3& dCVal) {
    DeformableNodeToDeformableNodeConstraintParams conParams;
    conParams.nodeIndexA = 0;
    conParams.nodeIndexB = 0;
    conParams.actorA = GetActorHandle(entities[0], scene->GetHandle());
    conParams.actorB = GetActorHandle(entities[1], scene->GetHandle());
    conParams.findClosest = false;
    conParams.stiffness = stiffness;
    conParams.damping = damping;
    conParams.saturation = saturation;
    auto const* constraint =
        scene->CreateDeformableNodeToDeformableNodeConstraint(conParams, ExpectOK{});
    Real3 restA = reg.get<CTetrahedralMesh const>(entities[0]).mesh->GetNodeCoordinates()[0];
    Real3 restB = reg.get<CTetrahedralMesh const>(entities[1]).mesh->GetNodeCoordinates()[0];

    Quaternion qA = Quaternion::FromAxisAngle(Normalize(Real3{-1_r, 3_r, -1_r}), kPI * 0.3);
    Real3 tA = {0.5_r, -0.5_r, 0.3_r};
    TransformRT const txA(qA, tA);
    reg.get<CRootTransform>(entities[0]).SetPreciseWorldFromLocal(ToPreciseTransformRT(txA));
    Quaternion qB = Quaternion::FromAxisAngle(Normalize(Real3{-2_r, -1_r, 1_r}), kPI * 0.3);
    Real3 tB = {0.1_r, -0.2_r, -0.3_r};
    TransformRT const txB(qB, tB);
    reg.get<CRootTransform>(entities[1]).SetPreciseWorldFromLocal(ToPreciseTransformRT(txB));

    dispA[TimeStep::Current] = {0.2_r, 0.4_r, 0.6_r};
    Real3 wA = txA.TransformPoint(restA + dispA[TimeStep::Current]);
    dispB[TimeStep::Current] = txB.TransformPointInverse(wA - cVal) - restB;
    InitState<TimeStep::Current>(reg, entities);

    dispA[TimeStep::StageStart] = dispA[TimeStep::Current];
    dispB[TimeStep::StageStart] = txB.TransformPointInverse(wA - cVal + dtStage * dCVal) - restB;
    InitState<TimeStep::StageStart>(reg, entities);

    return constraint->GetHandle();
  }
};

class ConstraintDeformableNodeToDeformableNode
    : public ConstraintTestBaseT<DeformableNodeToDeformableNodeData> {
 public:
  void SetUp() override {
    ConstraintTestBase::SetUp();

    _conSize = 3;
    _supSize = 6;
    _targetSize = 0;

    SoftActorParams params;
    params.shape = GetUnitCubeShape(_scene->GetContext());
    auto* actorA = _scene->CreateSoftActor(params, ExpectOK{});
    auto* actorB = _scene->CreateSoftActor(params, ExpectOK{});
    _entitiesActors.push_back(GetEntity(actorA));
    _entitiesActors.push_back(GetEntity(actorB));

    _isLinear = true;

    InitBase();
  }
};

} // namespace

TEST_F(ConstraintDeformableNodeToDeformableNode, Test) {
  RunAllTests();
}

/********************************************************************************
  DeformableNodeToRigidConstraint
********************************************************************************/
namespace {

struct DeformableNodeToRigidCouplingData {
  static bool constexpr kHasDifferentiableTarget = false;
  static bool constexpr kHasMixedLinks = false;
  TimeStepPair<Real3> disp = {};
  TimeStepPair<Quaternion> r = {};
  TimeStepPair<Real3> t = {};

  template <TimeStep kTimeStep>
  void InitState(entt::registry& reg, Span<entt::entity const> entities) {
    SetRigidState<kTimeStep>(reg, entities[0], t[kTimeStep], r[kTimeStep]);
    SetSoftState<kTimeStep>(reg, entities[1], disp[kTimeStep]);
  }

  template <TimeStep kTimeStep>
  void AddToState(
      entt::registry& reg,
      Span<entt::entity const> entities,
      int idxi,
      real di,
      int idxj,
      real dj) {
    auto addToState = [&](int i, real eps) {
      if (i < 6) {
        AddToRigidState<kTimeStep>(reg, entities[0], i, eps);
      } else {
        AddToSoftState<kTimeStep>(reg, entities[1], i - 6, eps);
      }
    };
    addToState(idxi, di);
    addToState(idxj, dj);
  }

  ConstraintHandle InitConstraint(
      entt::registry& reg,
      Scene* scene,
      Span<entt::entity const> entities,
      real stiffness,
      real damping,
      real saturation,
      real dtStage,
      Real3& cVal,
      Real3& dCVal) {
    DeformableNodeToRigidConstraintParams conParams;
    conParams.rigidLocalPos = {1_r, 2_r, 3_r};
    conParams.rigidActor = GetActorHandle(entities[0], scene->GetHandle());
    conParams.deformableActor = GetActorHandle(entities[1], scene->GetHandle());
    conParams.deformableNodeIndex = 0;
    conParams.findClosest = false;
    conParams.fixToDeformablePos = false;
    conParams.stiffness = stiffness;
    conParams.damping = damping;
    conParams.saturation = saturation;
    auto const* constraint = scene->CreateDeformableNodeToRigidConstraint(conParams, ExpectOK{});

    r[TimeStep::Current] = Quaternion::FromAxisAngle(Normalize(Real3{1_r, -2_r, -5_r}), kPI * 0.2);
    t[TimeStep::Current] = Real3{0.3_r, -0.2_r, 0.7_r};
    Quaternion qs = Quaternion::FromAxisAngle(Normalize(Real3{-2_r, -1_r, 1_r}), kPI * 0.3);
    Real3 ts = {0.1_r, -0.5_r, 0.3_r};
    TransformRT const softTx(qs, ts);
    reg.get<CRootTransform>(entities[1]).SetPreciseWorldFromLocal(ToPreciseTransformRT(softTx));

    Real3 rbLocalCom =
        ToReal3(reg.get<CRigidBodyInertia const>(entities[0]).GetCenterOfMassLocal());
    Real3 r_local = conParams.rigidLocalPos - rbLocalCom;
    Real3 rworld = TransformRT(r[TimeStep::Current], t[TimeStep::Current]).TransformPoint(r_local);
    Real3 pS = rworld - cVal;
    Real3 softRest = reg.get<CTetrahedralMesh const>(entities[1]).mesh->GetNodeCoordinates()[0];
    disp[TimeStep::Current] = softTx.TransformPointInverse(pS) - softRest;

    InitState<TimeStep::Current>(reg, entities);

    Real3 pR0 = rworld - 0.5_r * dCVal * dtStage;
    Real3 pS0 = pS + 0.5_r * dCVal * dtStage;
    r[TimeStep::StageStart] = Quaternion::FromAxisAngle(Real3{3_r, -2_r, -1_r}, kPI * 0.1);
    t[TimeStep::StageStart] =
        pR0 - TransformRT(r[TimeStep::StageStart], Real3{}).TransformPoint(r_local);

    disp[TimeStep::StageStart] = softTx.TransformPointInverse(pS0) - softRest;
    InitState<TimeStep::StageStart>(reg, entities);

    return constraint->GetHandle();
  }
};

class ConstraintDeformableNodeToRigidCoupling
    : public ConstraintTestBaseT<DeformableNodeToRigidCouplingData> {
 public:
  void SetUp() override {
    ConstraintTestBase::SetUp();

    _conSize = 3;
    _supSize = 9;
    _targetSize = 0;

    RigidActorParams paramsRigid;
    paramsRigid.shape = GetUnitCubeShape(_scene->GetContext());
    paramsRigid.colliderType = ColliderType::None;
    auto* actorRigid = _scene->CreateRigidActor(paramsRigid, ExpectOK{});
    _entitiesActors.push_back(GetEntity(actorRigid));
    SoftActorParams paramsSoft;
    paramsSoft.shape = paramsRigid.shape;
    auto* actorSoft = _scene->CreateSoftActor(paramsSoft, ExpectOK{});
    _entitiesActors.push_back(GetEntity(actorSoft));

    InitBase();
  }
};

} // namespace

TEST_F(ConstraintDeformableNodeToRigidCoupling, Test) {
  RunAllTests();
}

namespace {
class ConstraintDeformableNodeToRigidAttachment : public test::MochiSceneTestBase {};
} // namespace

// An attachment to the deformable nodes' positions starts at zero deviation far from the origin
// too, to the precision of the actors' relative offsets rather than of their world positions, also
// once a step has moved the rigid actor off its state origin.
TEST_F(ConstraintDeformableNodeToRigidAttachment, StartsAtZeroDeviationFarFromOrigin) {
  Real3 const offset{1000_r, -1000_r, 1000_r};
  RigidActorParams paramsRigid;
  paramsRigid.shape = GetUnitCubeShape(_scene->GetContext());
  paramsRigid.colliderType = ColliderType::None;
  paramsRigid.worldFromLocal = TransformRT(
      Quaternion::FromAxisAngle(Normalize(Real3{1_r, -2_r, -5_r}), 0.6_r),
      offset + Real3{0.3_r, -0.2_r, 0.7_r});
  Actor* const rigid = _scene->CreateRigidActor(paramsRigid, ExpectOK{});
  SoftActorParams paramsSoft;
  paramsSoft.shape = paramsRigid.shape;
  paramsSoft.worldFromLocal =
      TransformRT(Quaternion::FromAxisAngle(Normalize(Real3{-2_r, -1_r, 1_r}), 0.9_r), offset);
  Actor* const soft = _scene->CreateSoftActor(paramsSoft, ExpectOK{});
  soft->SetDisplacements(DynamicArray<real>(soft->GetNumDofs(), 0.05_r), ExpectOK{});
  _scene->Step(0.01_r);

  // Rounding of a few rotations and sums of relative offsets of a few metres
  real constexpr kTol = 16_r * std::numeric_limits<real>::epsilon();
  DeformableNodeToRigidConstraintParams params;
  params.rigidActor = rigid->GetHandle();
  params.deformableActor = soft->GetHandle();
  for (int node = 0; node < soft->GetMesh().GetNumNodes(); ++node) {
    params.deformableNodeIndex = node;
    Constraint const* const constraint =
        _scene->CreateDeformableNodeToRigidConstraint(params, ExpectOK{});
    EXPECT_TRUE(test::NearEqualSpan(Real3{}, constraint->GetDeviation(), kTol));
  }
}

namespace {
class ConstraintDeformableFindClosest : public test::MochiSceneTestBase {};
} // namespace

// findClosest selects the boundary node of each soft actor nearest to the search point, the
// lowest-index one on ties. In each case below, the coupling of soft actors A and B searches at the
// midpoint of their origins, and the attachment of B to a rigid actor at a point on it.
TEST_F(ConstraintDeformableFindClosest, SelectsNearestBoundaryNode) {
  // Node (i, j, k) of this grid of the unit cube is at (i, j, k) / 2 and has index i + 3j + 9k
  auto const [coordinates, connectivity] =
      CreateMinimalTetMeshUnitGrid(Real3{1_r, 1_r, 1_r}, Int3{2, 2, 2});
  SoftActorParams paramsSoft;
  paramsSoft.shape = _scene->GetContext()->CreateTetMeshShape(
      Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ExpectOK{});
  Actor* const softA = _scene->CreateSoftActor(paramsSoft, ExpectOK{});
  Actor* const softB = _scene->CreateSoftActor(paramsSoft, ExpectOK{});
  // findClosest searches the reference mesh, so B's displacements don't change its picks.
  softB->SetDisplacements(DynamicArray<real>(softB->GetNumDofs(), 0.3_r), ExpectOK{});

  RigidActorParams paramsRigid;
  paramsRigid.shape = GetUnitCubeShape(_scene->GetContext());
  paramsRigid.colliderType = ColliderType::None;
  paramsRigid.worldFromLocal = TransformRT(
      Quaternion::FromAxisAngle(Normalize(Real3{1_r, -2_r, -5_r}), 0.6_r),
      Real3{0.3_r, -0.2_r, 0.7_r});
  Actor* const rigid = _scene->CreateRigidActor(paramsRigid, ExpectOK{});

  DeformableNodeToDeformableNodeConstraintParams toDeformable;
  toDeformable.actorA = softA->GetHandle();
  toDeformable.actorB = softB->GetHandle();
  toDeformable.findClosest = true;

  DeformableNodeToRigidConstraintParams toRigid;
  toRigid.rigidActor = rigid->GetHandle();
  toRigid.deformableActor = softB->GetHandle();
  toRigid.findClosest = true;

  auto const nodeDofs = [](int node) {
    return std::array<int, 3>{3 * node, 3 * node + 1, 3 * node + 2};
  };

  auto const expectPicks = [&](int nodeA, int nodeB) {
    Constraint const* const coupling =
        _scene->CreateDeformableNodeToDeformableNodeConstraint(toDeformable, ExpectOK{});
    Constraint const* const attachment =
        _scene->CreateDeformableNodeToRigidConstraint(toRigid, ExpectOK{});
    ASSERT_NE(nullptr, coupling);
    ASSERT_NE(nullptr, attachment);
    EXPECT_SPAN_EQ(nodeDofs(nodeA), coupling->GetDofIndicesForActor(0));
    EXPECT_SPAN_EQ(nodeDofs(nodeB), coupling->GetDofIndicesForActor(1));
    EXPECT_SPAN_EQ(nodeDofs(nodeB), attachment->GetDofIndicesForActor(1));
  };

  // Near the origin, the rigid point is the coupling's search point. A stays at the world origin,
  // which keeps its tie in the first case exact. B, rotated a quarter turn about Z, moves to twice
  // the search point, so it sees the point mirrored through its origin and turned back.
  Quaternion const quarterTurnZ = Quaternion::FromAxisAngle(kReal3ZAxis, 0.5_r * kPI);
  auto const expectNodes = [&](Real3 const& point, int nodeA, int nodeB) {
    softB->SetRootTransform(TransformRT(quarterTurnZ, 2_r * point), ExpectOK{});
    toRigid.rigidLocalPos = paramsRigid.worldFromLocal.TransformPointInverse(point);
    expectPicks(nodeA, nodeB);
  };

  // At the grid's center, an interior node, A's six face centers tie, and the lowest-index one,
  // node 4 at (0.5, 0.5, 0), wins. B sees the point at (-0.5, 0.5, -0.5), nearest to its node 3 at
  // (0, 0.5, 0).
  expectNodes(Real3{0.5_r, 0.5_r, 0.5_r}, 4, 3);

  // At A's node 5 at (1, 0.5, 0), B sees the point at (-0.5, 1, 0), nearest to its node 6 at
  // (0, 1, 0).
  expectNodes(Real3{1_r, 0.5_r, 0_r}, 5, 6);

  // Far from the origin, findClosest measures the search points from each soft actor in double. At
  // x = 64 m, float rounds to multiples of 2^-17 m: it would round the coupling's search point,
  // 2^-18 m past the middle of B's nodes 0 and 1, and the rigid point, 2^-19 m past it, onto the
  // middle, where node 0 wins the tie. A standalone rigid actor holds its distance from the origin
  // in its state origin; a link moved by the free joint of an articulated actor at the origin holds
  // it in its state.
  real constexpr kSpacing = 1_r / 131072;
  softA->SetRootTransform(TransformRT{Real3{64.5_r + kSpacing, 0_r, 0_r}}, ExpectOK{});
  softB->SetRootTransform(TransformRT{Real3{64_r, 0_r, 0_r}}, ExpectOK{});
  rigid->SetRootTransform(TransformRT{Real3{64_r, 0_r, 0_r}}, ExpectOK{});
  toRigid.rigidLocalPos = {0.25_r + kSpacing / 4, 0_r, 0_r};
  expectPicks(0, 1);

  ArticulatedActorParams paramsArticulated;
  paramsArticulated.joints = {{.type = ArticulatedJointType::Free}};
  paramsArticulated.links = {
      {.parentLink = -1, .shape = paramsRigid.shape, .colliderType = ColliderType::None}};
  Actor* const articulated = _scene->CreateArticulatedActor(paramsArticulated, ExpectOK{});
  articulated->SetArticulatedPoseFromJoints(std::array{64_r, 0_r, 0_r, 0_r, 0_r, 0_r}, ExpectOK{});
  toRigid.rigidActor = articulated->GetNestedLinkActors(ExpectOK{})[0];
  expectPicks(0, 1);
}

/********************************************************************************
  DeformableNodePositionConstraint
********************************************************************************/
namespace {

struct DeformableNodePositionData {
  static bool constexpr kHasDifferentiableTarget = true;
  static bool constexpr kHasMixedLinks = false;
  TimeStepPair<Real3> disp = {};
  TimeStepPair<Real3> target = {};

  template <TimeStep kTimeStep>
  void InitState(entt::registry& reg, Span<entt::entity const> entities) {
    SetSoftState<kTimeStep>(reg, entities[0], disp[kTimeStep]);
  }

  template <TimeStep kTimeStep>
  void AddToState(
      entt::registry& reg,
      Span<entt::entity const> entities,
      int idxi,
      real di,
      int idxj,
      real dj) {
    AddToSoftState<kTimeStep>(reg, entities[0], idxi, di);
    AddToSoftState<kTimeStep>(reg, entities[0], idxj, dj);
  }

  template <TimeStep kTimeStep>
  void InitTarget(entt::registry& reg, entt::entity e) {
    SetPositionTarget<kTimeStep>(reg, e, target[kTimeStep]);
  }

  template <TimeStep kTimeStep>
  void AddToTarget(entt::registry& reg, entt::entity e, int idx, real d) {
    AddToPositionTarget<kTimeStep>(reg, e, idx, d);
  }

  ConstraintHandle InitConstraint(
      entt::registry& reg,
      Scene* scene,
      Span<entt::entity const> entities,
      real stiffness,
      real damping,
      real saturation,
      real dtStage,
      Real3& cVal,
      Real3& dCVal) {
    target[TimeStep::Current] = Real3{1_r, 2_r, 3_r};
    target[TimeStep::StageStart] = target[TimeStep::Current];

    DeformableNodePositionConstraintParams conParams;
    conParams.nodeIndex = 0;
    conParams.actor = GetActorHandle(entities[0], scene->GetHandle());
    conParams.position = target[TimeStep::Current];
    conParams.stiffness = stiffness;
    conParams.damping = damping;
    conParams.saturation = saturation;
    auto const* constraint = scene->CreateDeformableNodePositionConstraint(conParams, ExpectOK{});

    // Set actor targets
    auto& info = reg.get<CConstraintInfo>(GetEntity(reg, constraint->GetHandle(), ExpectOK{}));
    info.actorTargets = {{0, 1, 2}};

    Quaternion q = Quaternion::FromAxisAngle(Normalize(Real3{-1_r, 3_r, -1_r}), kPI * 0.3);
    Real3 t = {0.5_r, -0.5_r, 0.3_r};
    TransformRT const tx(q, t);
    reg.get<CRootTransform>(entities[0]).SetPreciseWorldFromLocal(ToPreciseTransformRT(tx));

    Real3 rest = reg.get<CTetrahedralMesh const>(entities[0]).mesh->GetNodeCoordinates()[0];
    disp[TimeStep::Current] = tx.TransformPointInverse(cVal + conParams.position) - rest;
    InitState<TimeStep::Current>(reg, entities);

    disp[TimeStep::StageStart] =
        tx.TransformPointInverse(cVal - dtStage * dCVal + conParams.position) - rest;
    InitState<TimeStep::StageStart>(reg, entities);

    return constraint->GetHandle();
  }
};

class ConstraintDeformableNodePosition : public ConstraintTestBaseT<DeformableNodePositionData> {
 public:
  void SetUp() override {
    ConstraintTestBase::SetUp();

    _conSize = 3;
    _supSize = 3;
    _targetSize = 3;

    SoftActorParams params;
    params.shape = GetUnitCubeShape(_scene->GetContext());
    auto* actor = _scene->CreateSoftActor(params, ExpectOK{});
    auto actorEntity = GetEntity(actor);
    _entitiesActors.push_back(actorEntity);
    auto& reg = GetRegistry();
    reg.emplace<CDiffInputOffset>(actorEntity);
    reg.emplace<CActorDiffInputInfo>(actorEntity);

    _isLinear = true;

    InitBase();
  }
};

} // namespace

TEST_F(ConstraintDeformableNodePosition, Test) {
  RunAllTests();
}

/********************************************************************************
  DeformableNodePositionConstraint on a node of a nested soft actor, attached to a link or skinned
  by its shape to several links
********************************************************************************/
namespace {

struct DeformableNodePositionNestedData {
  static bool constexpr kHasDifferentiableTarget = false;
  // Not CConstraintInfo::hasMixedLinks, but like those constraints, the global DoFs include link
  // DoFs, mapped through the articulated Jacobian.
  static bool constexpr kHasMixedLinks = true;
  // A node away from the rest origin and from the pinned node. When skinned by its shape, it is
  // skinned by the 3 links, with weights 0.2, 0.5 and 0.3.
  static int constexpr kNode = 5;
  TimeStepPair<Real3> disp = {};
  TimeStepPair<ColumnVector<real, 8>> articulatedPose = {}; // 2 spherical joints (quaternions)
  ColumnVector<real, 8> restPose = {};

  template <TimeStep kTimeStep>
  void InitState(entt::registry& reg, Span<entt::entity const> entities) {
    // entities[0] is the nested soft actor, entities[1] its articulated actor
    SetSoftState<kTimeStep>(reg, entities[0], disp[kTimeStep], kNode);
    SetArticulatedStateFromDofs<kTimeStep>(reg, entities[1], articulatedPose[kTimeStep]);
    ecs::InvokeForEachGlobal(&articulated::compound::UpdateJacobianState<kTimeStep>, reg);
  }

  // The constraint DoFs are the node DoFs
  template <TimeStep kTimeStep>
  void AddToState(
      entt::registry& reg,
      Span<entt::entity const> entities,
      int idxi,
      real di,
      int idxj,
      real dj) {
    AddToSoftState<kTimeStep>(reg, entities[0], idxi, di, kNode);
    AddToSoftState<kTimeStep>(reg, entities[0], idxj, dj, kNode);
  }

  // The global DoFs are the node DoFs, then the 6 DoFs of the 2 spherical joints that move the link
  template <TimeStep kTimeStep>
  void AddToStateFull(
      entt::registry& reg,
      Span<entt::entity const> entities,
      int idxi,
      real di,
      int idxj,
      real dj) {
    auto addToDof = [&](int idx, real d) {
      if (idx < 3) {
        AddToSoftState<kTimeStep>(reg, entities[0], idx, d, kNode);
      } else {
        AddToArticulatedState<kTimeStep>(reg, entities[1], idx - 3, d);
      }
    };
    addToDof(idxi, di);
    addToDof(idxj, dj);
  }

  ConstraintHandle InitConstraint(
      entt::registry& reg,
      Scene* scene,
      Span<entt::entity const> entities,
      real stiffness,
      real damping,
      real saturation,
      real dtStage,
      Real3& cVal,
      Real3& dCVal) {
    // Rotate both joints from the rest pose, differently at stage start and at the end of the
    // stage, and displace the node
    auto rotatePose = [&](real angle) {
      SetArticulatedStateFromDofs<TimeStep::Current>(reg, entities[1], restPose);
      for (int i = 0; i < 6; ++i) {
        AddToArticulatedState<TimeStep::Current>(reg, entities[1], i, angle * real(i + 1));
      }
    };
    rotatePose(0.08_r);
    articulatedPose[TimeStep::StageStart] =
        reg.get<CArticulatedReducedPose<TimeStep::Current> const>(entities[1]).value;
    rotatePose(0.1_r);
    articulatedPose[TimeStep::Current] =
        reg.get<CArticulatedReducedPose<TimeStep::Current> const>(entities[1]).value;
    disp[TimeStep::Current] = Real3{0.01_r, -0.02_r, 0.03_r};
    disp[TimeStep::StageStart] = disp[TimeStep::Current];
    InitState<TimeStep::Current>(reg, entities);
    InitState<TimeStep::StageStart>(reg, entities);

    DeformableNodePositionConstraintParams conParams;
    conParams.nodeIndex = kNode;
    conParams.actor = GetActorHandle(entities[0], scene->GetHandle());
    conParams.stiffness = stiffness;
    conParams.damping = damping;
    conParams.saturation = saturation;
    auto const* constraint = scene->CreateDeformableNodePositionConstraint(conParams, ExpectOK{});
    entt::entity const e = GetEntity(reg, constraint->GetHandle(), ExpectOK{});

    // With a zero target, the constraint value is the skinned node position (checked independently
    // by ConstraintDeformableNodePositionNestedScene.MeasuresSkinnedNode). Place the target at
    // -cVal from it.
    ColumnVector<real> nodePos(3);
    bool isActive{};
    EvalConstraint<TimeStep::Current>(reg, e, nodePos, {}, {}, isActive);
    Real3 const target = Real3{nodePos[0], nodePos[1], nodePos[2]} - cVal;
    SetPositionTarget<TimeStep::Current>(reg, e, target);
    SetPositionTarget<TimeStep::StageStart>(reg, e, target);

    // Displace the node at stage start so that the constraint value is cVal - dtStage * dCVal, with
    // the inverse of the Jacobian wrt the node DoFs (constant in the node displacement).
    ColumnVector<real> cOld(3);
    RowMatrix<real> jacOld(3, 3);
    EvalConstraint<TimeStep::StageStart>(reg, e, cOld, jacOld, {}, isActive);
    auto const jacOldInv = Inverse(jacOld);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        disp[TimeStep::StageStart][i] += jacOldInv(i, j) * (cVal[j] - dtStage * dCVal[j] - cOld[j]);
      }
    }
    InitState<TimeStep::StageStart>(reg, entities);

    return constraint->GetHandle();
  }
};

// A soft actor on a hard root and 2 spherical joints, attached to link_2 or skinned by its shape to
// all 3 links
template <ThreeBoneSoftSkinnedMode kMode>
class ConstraintDeformableNodePositionNested
    : public ConstraintTestBaseT<DeformableNodePositionNestedData> {
 public:
  void SetUp() override {
    ConstraintTestBase::SetUp();

    _conSize = 3;
    _supSize = 3;

    Actor const* actor = CreateThreeBoneSoftSkinnedActor(
        _mochiContext,
        _scene,
        kMode,
        TransformRT::Identity(),
        0_r,
        0_r,
        0_r,
        ActorBoundaryElementType::Default);
    _entitiesActors.push_back(GetEntity(actor->GetNestedSoftActors(ExpectOK{})[0]));
    _entitiesActors.push_back(GetEntity(actor->GetHandle()));
    _constraintData.restPose =
        GetRegistry()
            .template get<CArticulatedReducedPose<TimeStep::Current> const>(_entitiesActors[1])
            .value;

    InitBase();
  }
};

using ConstraintDeformableNodePositionAttached =
    ConstraintDeformableNodePositionNested<ThreeBoneSoftSkinnedMode::AttachedFom>;
using ConstraintDeformableNodePositionShapeSkinned =
    ConstraintDeformableNodePositionNested<ThreeBoneSoftSkinnedMode::Fom>;
class ConstraintDeformableNodePositionNestedScene : public test::MochiSceneTestBase {
 protected:
  // The constraint measures the skinned node position, which the NodePositions query reports, also
  // far from the origin.
  void ExpectMeasuresSkinnedNode(ThreeBoneSoftSkinnedMode mode) {
    TransformRT const worldFromRoot{
        Quaternion::FromRotationVector(Real3{0.2_r, -0.4_r, 0.3_r}), Real3{1e3_r, 0_r, 0_r}};
    Actor const* actor = CreateThreeBoneSoftSkinnedActor(
        _mochiContext,
        _scene,
        mode,
        worldFromRoot,
        0_r,
        0_r,
        0_r,
        ActorBoundaryElementType::Default,
        {.linkDensity = 1e3_r, .softYoungsModulus = 1e5_r, .softHasInertia = true});
    Actor* soft = _scene->GetActor(actor->GetNestedSoftActors(ExpectOK{})[0]);
    soft->RegisterQuery(QueryType::NodePositions, ExpectOK{});

    // Pulls a node, skinned by the 3 links when skinned by the shape, so that the joints rotate and
    // the soft actor deforms
    int constexpr kNode = 5;
    DeformableNodePositionConstraintParams params;
    params.stiffness = 1e3_r;
    params.nodeIndex = kNode;
    params.position =
        worldFromRoot.TransformPoint(Unflatten<Real3 const>(soft->GetMesh().coordinates)[kNode]) +
        Real3{0.1_r, 0.2_r, 0_r};
    params.actor = soft->GetHandle();
    Constraint const* constraint =
        _scene->CreateDeformableNodePositionConstraint(params, ExpectOK{});
    for (int step = 0; step < 5; ++step) {
      _scene->Step(0.01_r);
    }

    // Compares offsets from the target, because world positions round to 6e-5 m here in FP32. The
    // root of the nested soft actor has no rotation.
    Real3 const node = Unflatten<Real3 const>(soft->GetNodePositionsLocal(ExpectOK{}))[kNode];
    Real3 const expected = Rebase(
        node,
        StaticCast<Double3>(soft->GetRootTransform().GetTranslation()),
        StaticCast<Double3>(params.position));
    DynamicArray<real> const deviation = constraint->GetDeviation();
    EXPECT_NEAR_TOL(expected, (Real3{deviation[0], deviation[1], deviation[2]}), 1e-6_r);
  }
};

} // namespace

TEST_F(ConstraintDeformableNodePositionAttached, Test) {
  RunAllTests();
}

TEST_F(ConstraintDeformableNodePositionShapeSkinned, Test) {
  RunAllTests();
}

TEST_F(ConstraintDeformableNodePositionNestedScene, MeasuresSkinnedNodeOfAttachedSoft) {
  ExpectMeasuresSkinnedNode(ThreeBoneSoftSkinnedMode::AttachedFom);
}

TEST_F(ConstraintDeformableNodePositionNestedScene, MeasuresSkinnedNodeOfShapeSkinnedSoft) {
  ExpectMeasuresSkinnedNode(ThreeBoneSoftSkinnedMode::Fom);
}
