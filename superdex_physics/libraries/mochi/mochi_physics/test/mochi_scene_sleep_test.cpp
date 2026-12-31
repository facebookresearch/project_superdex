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

#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/src/mochi_articulated_body.h>
#include <mochi_physics/src/mochi_rigid.h>

// These tests inspect island sleep state and rigid state, which are not exposed through the public
// API.
#include <mochi_physics/src/mochi_capture.h>
#include <mochi_physics/src/mochi_common_components.h>
#include <mochi_physics/src/mochi_compound.h>
#include <mochi_physics/src/mochi_constraint.h>
#include <mochi_physics/src/mochi_contact.h>
#include <mochi_physics/src/mochi_group.h>
#include <mochi_physics/src/mochi_integration.h>
#include <mochi_physics/src/mochi_island.h>
#include <mochi_physics/src/mochi_query.h>
#include <mochi_physics/src/mochi_rod_pose.h>
#include <mochi_physics/src/mochi_scene.h>
#include <mochi_physics/src/mochi_sleep.h>
#include <mochi_physics/src/mochi_step.h>
#include <simple_reflection/simple_reflection_console.h>

#include <cstring>

#include <algorithm>
#include <array>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

using namespace mochi;
using namespace mochi::experimental;

namespace {

// Island sleeping parameters, including the internal ones. Designated initializers cannot name the
// fields of SleepParamsInternal's base class.
struct TestSleepParams {
  bool canSleep = SleepParams{}.canSleep;
  double maxRestSpeed = SleepParamsInternal{}.maxRestSpeed;
  double maxRestDisplacement = SleepParamsInternal{}.maxRestDisplacement;
  int minRestSteps = SleepParams{}.minRestSteps;
  double minRestTime = SleepParams{}.minRestTime;
  double roundingNoiseSteps = SleepParamsInternal{}.roundingNoiseSteps;

  operator SleepParamsInternal() const {
    SleepParamsInternal params;
    params.canSleep = canSleep;
    params.maxRestSpeed = maxRestSpeed;
    params.maxRestDisplacement = maxRestDisplacement;
    params.minRestSteps = minRestSteps;
    params.minRestTime = minRestTime;
    params.roundingNoiseSteps = roundingNoiseSteps;
    return params;
  }
};

void SetSleepParamsInternal(Scene* scene, TestSleepParams const& params, Error& error) {
  assert_cast<SceneImpl*>(scene)->SetSleepParamsInternal(params, error);
}

SleepParamsInternal GetSleepParamsInternal(Scene const* scene) {
  return assert_cast<SceneImpl const*>(scene)->GetSleepParamsInternal();
}

} // namespace

/***************************************************************************************************
  SleepParams
*/

namespace {
class SceneSleepParams : public test::MochiSceneTestBase {};
} // namespace

TEST_F(SceneSleepParams, DefaultsEnableSleep) {
  EXPECT_EQ(SleepParams{}, _scene->GetSleepParams());
  EXPECT_TRUE(_scene->GetSleepParams().canSleep);
}

TEST_F(SceneSleepParams, SetThenGet) {
  for (SleepParams const& params :
       {SleepParams{.canSleep = true, .minRestSteps = 2, .minRestTime = 0.0},
        SleepParams{.canSleep = false, .minRestSteps = 3, .minRestTime = 0.123456789123}}) {
    _scene->SetSleepParams(params, test::ExpectOK{});
    EXPECT_EQ(params, _scene->GetSleepParams());
  }
  for (TestSleepParams const& params :
       {TestSleepParams{
            .canSleep = true,
            .maxRestSpeed = 0.0,
            .maxRestDisplacement = 0.0,
            .minRestSteps = 2,
            .minRestTime = 0.0,
            .roundingNoiseSteps = 0.0},
        TestSleepParams{
            .canSleep = false,
            .maxRestSpeed = 1e-2,
            .maxRestDisplacement = 1e-3,
            .minRestSteps = 3,
            .minRestTime = 0.123456789123,
            .roundingNoiseSteps = 3.5}}) {
    SetSleepParamsInternal(_scene, params, test::ExpectOK{});
    EXPECT_EQ(static_cast<SleepParamsInternal>(params), GetSleepParamsInternal(_scene));
  }
}

TEST_F(SceneSleepParams, RejectsInvalidParams) {
  auto const expectRejected = [&](TestSleepParams const& params) {
    SetSleepParamsInternal(_scene, params, test::ExpectNotOK{});
    EXPECT_EQ(SleepParamsInternal{}, GetSleepParamsInternal(_scene))
        << "Invalid params must not be stored.";
  };
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  expectRejected({.maxRestSpeed = -1e-4});
  expectRejected({.maxRestSpeed = kNaN});
  expectRejected({.maxRestSpeed = kInfinity});
  expectRejected({.maxRestDisplacement = -1e-6});
  expectRejected({.maxRestDisplacement = kNaN});
  expectRejected({.maxRestDisplacement = kInfinity});
  expectRejected({.minRestSteps = 0});
  expectRejected({.minRestSteps = 1});
  expectRejected({.minRestSteps = -1});
  expectRejected({.minRestTime = -0.1});
  expectRejected({.minRestTime = kNaN});
  expectRejected({.minRestTime = kInfinity});
  expectRejected({.roundingNoiseSteps = -1.0});
  expectRejected({.roundingNoiseSteps = kNaN});
  expectRejected({.roundingNoiseSteps = kInfinity});

  _scene->SetSleepParams({.minRestSteps = 1}, test::ExpectNotOK{});
  EXPECT_EQ(SleepParams{}, _scene->GetSleepParams());
}

TEST_F(SceneSleepParams, PublicSetKeepsInternalParams) {
  TestSleepParams const internal{.maxRestSpeed = 1e-3, .maxRestDisplacement = 1e-4};
  SetSleepParamsInternal(_scene, internal, test::ExpectOK{});
  auto& requests = assert_cast<SceneImpl*>(_scene)->GetRegistry().ctx<CWakeUpRequests>();
  requests.wakeAll = false;

  // Unchanged API parameters change nothing.
  _scene->SetSleepParams({}, test::ExpectOK{});
  EXPECT_FALSE(requests.wakeAll);

  SleepParams const params{.canSleep = true, .minRestSteps = 3, .minRestTime = 0.5};
  _scene->SetSleepParams(params, test::ExpectOK{});
  EXPECT_TRUE(requests.wakeAll);
  EXPECT_EQ(params, _scene->GetSleepParams());
  SleepParamsInternal const stored = GetSleepParamsInternal(_scene);
  EXPECT_EQ(internal.maxRestSpeed, stored.maxRestSpeed);
  EXPECT_EQ(internal.maxRestDisplacement, stored.maxRestDisplacement);
  EXPECT_EQ(internal.roundingNoiseSteps, stored.roundingNoiseSteps);
}

/***************************************************************************************************
  Test fixture
*/

static DynamicArray<ActorType> GetAllActorTypes() {
  DynamicArray<ActorType> types;
  for (int i = static_cast<int>(ActorType::None) + 1; i < static_cast<int>(ActorType::Count); ++i) {
    types.push_back(static_cast<ActorType>(i));
  }
  return types;
}

static std::string ActorTypeName(testing::TestParamInfo<ActorType> const& info) {
  return SReflect::EnumToString(info.param);
}

static DynamicArray<real> GetAllDofValues(Actor const* actor) {
  DynamicArray<real> values(actor->GetNumDofs());
  actor->GetDofValues({}, MakeSpan(values), test::ExpectOK{});
  return values;
}

namespace {

struct ActorReplayState {
  DynamicArray<ecs::Entity> islandActors;
  bool isAwake = false;
  int numConsecutiveRestSteps = 0;
  DynamicArray<real> values;
  DynamicArray<uint8_t> velocities;
};

class SceneSleep : public test::MochiSceneTestBase {
 public:
  static constexpr double kDt = 0.01;
  static constexpr int kMaxStepsToSleep = 1000;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    SetUpScene();
  }

  void SetUpScene() {
    // Backward Euler's numerical damping lets actors settle quickly.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
    _scene->SetSleepParams({.canSleep = true}, test::ExpectOK{});
    _ground = CreateGround();
  }

  Actor* CreateGround(Real3 normal = Real3{0_r, 1_r, 0_r}) {
    RigidActorParams params;
    params.name = "Ground";
    params.isStatic = true;
    params.shape = _mochiContext->CreatePlaneShape(Normalize(normal), 0_r, test::ExpectOK{});
    params.colliderType = ColliderType::Plane;
    return _scene->CreateRigidActor(params, test::ExpectOK{});
  }

  ShapeHandle CreateCubeShape(real size) {
    auto [coords, conn] = test::CreateMinimalTetMeshUnitCube(Real3{size, size, size});
    return _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coords)), Flatten(MakeSpan(conn)), test::ExpectOK{});
  }

  Actor* CreateStaticBox(Real3 const& corner, real size) {
    RigidActorParams params;
    params.isStatic = true;
    params.shape = CreateCubeShape(size);
    params.colliderType = ColliderType::Box;
    params.worldFromLocal.SetTranslation(corner);
    return _scene->CreateRigidActor(params, test::ExpectOK{});
  }

  Actor* CreateStaticArticulatedBox(Real3 const& corner, real size) {
    ArticulatedActorParams params;
    params.joints = {{.type = ArticulatedJointType::Hard}};
    params.links = {
        {.parentLink = -1, .shape = CreateCubeShape(size), .colliderType = ColliderType::Box}};
    params.worldFromRoot.SetTranslation(corner);
    return _scene->CreateArticulatedActor(params, test::ExpectOK{});
  }

  // Create an actor whose bottom is at the given height, centered on x = z = 0. A rod can use a
  // tubular contact skin instead of its centerline for contact.
  Actor*
  CreateTestActor(ActorType type, real bottomHeight = 0.02_r, bool rodUsesContactSkin = false) {
    constexpr real kCubeSize = 0.2_r; // Edge length of rigid and soft cubes [m]
    constexpr real kThinActorSize = 0.8_r * kCubeSize; // Shells and rods fit on top of a cube [m]
    // The cube and patch meshes have a corner at their local origin.
    auto const cornerAt = [bottomHeight](real size) {
      return Real3{-0.5_r * size, bottomHeight, -0.5_r * size};
    };
    switch (type) {
      case ActorType::Rigid: {
        RigidActorParams params;
        params.shape = CreateCubeShape(kCubeSize);
        params.colliderType = ColliderType::Box;
        params.worldFromLocal.SetTranslation(cornerAt(kCubeSize));
        return _scene->CreateRigidActor(params, test::ExpectOK{});
      }
      case ActorType::Soft: {
        SoftActorParams params;
        params.shape = CreateCubeShape(kCubeSize);
        params.worldFromLocal.SetTranslation(cornerAt(kCubeSize));
        return _scene->CreateSoftActor(params, test::ExpectOK{});
      }
      case ActorType::Shell: {
        DynamicArray<Real3> const coords = {
            Real3{0_r, 0_r, 0_r},
            Real3{kThinActorSize, 0_r, 0_r},
            Real3{kThinActorSize, 0_r, kThinActorSize},
            Real3{0_r, 0_r, kThinActorSize}};
        DynamicArray<Int3> const conn = {Int3{0, 1, 2}, Int3{0, 2, 3}};
        ShellActorParams params;
        params.shape = _mochiContext->CreateTriMeshShape(
            Flatten(MakeConstSpan(coords)), Flatten(MakeConstSpan(conn)), test::ExpectOK{});
        params.worldFromLocal.SetTranslation(cornerAt(kThinActorSize));
        return _scene->CreateShellActor(params, test::ExpectOK{});
      }
      case ActorType::Rod: {
        // Along x, centered on the rod's local origin.
        constexpr int kNumNodes = 5;
        DynamicArray<Real3> nodes;
        for (int i = 0; i < kNumNodes; ++i) {
          real const t = StaticCast<real>(i) / (kNumNodes - 1) - 0.5_r;
          nodes.push_back(Real3{t * kThinActorSize, 0_r, 0_r});
        }
        DynamicArray<Real3> const elementFrameAxes(kNumNodes - 1, Real3{0_r, 1_r, 0_r});
        RodActorParams params;
        if (rodUsesContactSkin) {
          constexpr real kSkinRadius = 0.01_r; // [m]
          constexpr int kNumCrossSectionSegments = 8;
          params.shape = _mochiContext->CreateModelShape(
              experimental::GenerateTubularRodModelData(
                  nodes,
                  elementFrameAxes,
                  kSkinRadius,
                  kNumCrossSectionSegments,
                  /*isClosedLoop=*/false,
                  test::ExpectOK{}),
              test::ExpectOK{});
          params.useContactSkin = true;
        } else {
          params.shape = CreatePolylineShape(
              _mochiContext, nodes, elementFrameAxes, /*isClosedLoop=*/false, test::ExpectOK{});
        }
        params.material.linearDensity = 10_r;
        params.material.linearRotationalInertia = 1_r;
        params.material.axialStiffness = 1e5_r;
        params.material.torsionalStiffness = 1e3_r;
        params.material.flexuralStiffness = {1e3_r, 1e3_r};
        params.worldFromLocal.SetTranslation(Real3{0_r, bottomHeight, 0_r});
        return _scene->CreateRodActor(params, test::ExpectOK{});
      }
      case ActorType::Articulated: {
        real const linkSize = 0.5_r * kCubeSize;
        auto const linkShape = CreateCubeShape(linkSize);
        ArticulatedActorParams params;
        params.joints = {
            {.type = ArticulatedJointType::Free},
            {.type = ArticulatedJointType::Spherical,
             .parentLinkFromJoint = TransformRT{Real3{0.5_r * linkSize, 0_r, 0_r}}}};
        params.links = {
            {.parentLink = -1, .shape = linkShape, .colliderType = ColliderType::Box},
            {.parentLink = 0,
             .parentJointFromLink = TransformRT{Real3{0.5_r * linkSize, 0_r, 0_r}},
             .shape = linkShape,
             .colliderType = ColliderType::Box}};
        params.worldFromRoot.SetTranslation(Real3{-linkSize, bottomHeight, -0.5_r * linkSize});
        return _scene->CreateArticulatedActor(params, test::ExpectOK{});
      }
      case ActorType::None:
      case ActorType::Count:
        break;
    }
    static_assert(
        static_cast<int>(ActorType::Count) == 6,
        "If you add an actor type, then please update the code above.");
    ADD_FAILURE() << "Unsupported actor type.";
    return nullptr;
  }

  ecs::Entity GetIsland(Actor const* actor) const {
    auto const* memberInfo =
        GetRegistry().try_get<CIslandMemberInfo const>(GetEntity(actor->GetHandle()));
    EXPECT_NE(nullptr, memberInfo);
    return memberInfo ? memberInfo->island : ecs::Entity{entt::null};
  }

  bool IsAwake(Actor const* actor) const {
    return sleep::IsIslandAwake(GetRegistry(), GetIsland(actor));
  }

  DynamicArray<ActorReplayState> CaptureReplayState(
      std::initializer_list<Actor const*> actors) const {
    DynamicArray<ActorReplayState> states;
    auto const& reg = GetRegistry();
    for (Actor const* actor : actors) {
      ecs::Entity const island = GetIsland(actor);
      ActorReplayState state;
      for (ecs::Entity e : reg.get<CIslandDescendants const>(island).actors) {
        if (!reg.all_of<TagCompoundActor>(e)) {
          state.islandActors.push_back(e);
        }
      }
      std::ranges::sort(state.islandActors);
      state.isAwake = IsAwake(actor);
      state.numConsecutiveRestSteps =
          reg.get<CIslandSleepState const>(island).numConsecutiveRestSteps;
      state.values = GetAllDofValues(actor);
      TransformRT const transform = actor->GetRootTransform();
      for (int k = 0; k < 3; ++k) {
        state.values.push_back(transform.GetTranslation()[k]);
      }
      ecs::Entity actorEntity = GetEntity(actor->GetHandle());
      ForEntityAndEachDescendant(reg, actorEntity, [&](ecs::Entity entity) {
        auto const append = [&]<class T>() {
          if (auto const* component = reg.try_get<T const>(entity)) {
            auto const bytes = SReflect::ToBytes(*component);
            state.velocities.append(bytes.begin(), bytes.end());
          }
        };
        append.template operator()<CRigidVel<TimeStep::Current>>();
        append.template operator()<CVelocitySlice<real, TimeStep::Current>>();
        append.template operator()<CArticulatedJointVels<TimeStep::Current>>();
      });
      Real4 const rotation = transform.GetRotation().ToReal4();
      for (int k = 0; k < 4; ++k) {
        state.values.push_back(rotation[k]);
      }
      states.push_back(std::move(state));
    }
    return states;
  }

  void ExpectReplayState(
      std::initializer_list<Actor const*> actors,
      DynamicArray<ActorReplayState> const& expected) const {
    auto const actual = CaptureReplayState(actors);
    ASSERT_EQ(expected.size(), actual.size());
    for (int i = 0; i < isize(expected); ++i) {
      EXPECT_EQ(expected[i].islandActors, actual[i].islandActors);
      EXPECT_EQ(expected[i].isAwake, actual[i].isAwake);
      EXPECT_EQ(expected[i].numConsecutiveRestSteps, actual[i].numConsecutiveRestSteps);
      EXPECT_EQ(expected[i].velocities, actual[i].velocities);
      ASSERT_EQ(expected[i].values.size(), actual[i].values.size());
      EXPECT_EQ(
          0,
          std::memcmp(
              expected[i].values.data(),
              actual[i].values.data(),
              expected[i].values.size() * sizeof(real)));
    }
  }

  void Step(int numSteps = 1) {
    for (int i = 0; i < numSteps; ++i) {
      _scene->Step(kDt);
    }
  }

  // Step until the actor's island is asleep. Call this right after the island was created or woken.
  // Fails if the island falls asleep sooner than its rest window allows, or if it is still awake
  // after maxSteps. Pass wasSolvedWhenWoken if the island was awake and solved when it was
  // woken: the first step after the wake then also judges that solve.
  void StepUntilAsleep(
      Actor const* actor,
      int maxSteps = kMaxStepsToSleep,
      bool wasSolvedWhenWoken = false) {
    // Each step judges the previous solve, so an island solved N times at rest goes to sleep during
    // the next step.
    auto const params = _scene->GetSleepParams();
    int const numStepsWithoutSolveToJudge = wasSolvedWhenWoken ? 0 : 1;
    int numSteps = 0;
    do {
      ASSERT_LT(numSteps, maxSteps);
      Step();
      ++numSteps;
    } while (IsAwake(actor));
    int const numJudgedSolves = numSteps - numStepsWithoutSolveToJudge;
    ASSERT_GE(numJudgedSolves, params.minRestSteps);
    EXPECT_GE(numJudgedSolves * kDt, params.minRestTime);
  }

  // Make the island go to sleep during the next PreStep unless something wakes or moves it: judge
  // its first rest solve, which records its positions, and then fill its rest window, as if it had
  // been solved at rest since.
  void FillRestWindow(ecs::Entity island) {
    auto& reg = GetRegistry();
    auto const params = _scene->GetSleepParams();
    auto& state = reg.get<CIslandSleepState>(island);
    MarkSolved(island);
    sleep::PreStep(reg);
    ASSERT_FALSE(state.restPose.empty());
    state.numConsecutiveRestSteps = params.minRestSteps;
    state.consecutiveRestTime = params.minRestTime;
  }

  // Step and fail if the actor's island is asleep after any of the steps.
  void StepExpectAwake(Actor const* actor, int numSteps) {
    for (int i = 0; i < numSteps; ++i) {
      Step();
      ASSERT_TRUE(IsAwake(actor));
    }
  }

  // Disallow sleep for the actor and step for as long as the island of islandMate could take to
  // fall asleep, failing if it does. Then allow sleep again and step until it falls asleep, failing
  // if it does so before a full rest window.
  void ExpectAwakeWhileCannotSleep(Actor* actor, Actor const* islandMate) {
    actor->SetCanSleep(false);
    ASSERT_FALSE(actor->CanSleep());
    ASSERT_NO_FATAL_FAILURE(StepExpectAwake(islandMate, kMaxStepsToSleep));
    actor->SetCanSleep(true);
    ASSERT_TRUE(actor->CanSleep());
    // The rest window starts with the solve of the last step.
    StepUntilAsleep(islandMate, kMaxStepsToSleep, /*wasSolvedWhenWoken=*/true);
  }

  // Apply pending wake-up requests without simulating, as the next step would.
  void ApplyWakeRequests() {
    sleep::PreStep(GetRegistry());
  }

  // Mark the island's actors as having just been solved with the given status.
  void MarkSolved(ecs::Entity island, ConvergenceStatus status = ConvergenceStatus::Converged) {
    auto& reg = GetRegistry();
    for (ecs::Entity e : reg.get<CIslandDescendants const>(island).actors) {
      if (auto* convergence = reg.try_get<CConvergenceStatus>(e)) {
        convergence->stepStatus = status;
      }
    }
  }

  // Judge the island's last solve without simulating, as the next step would, as if it had just
  // been solved with the given time step and status. The step bounds keep their current speeds.
  void JudgeSolve(
      ecs::Entity island,
      double timeStep = kDt,
      ConvergenceStatus status = ConvergenceStatus::Converged) {
    MarkSolved(island, status);
    auto& time = GetRegistry().ctx<CSceneTime>();
    time.Reset(time.StepStartTime(), timeStep, time.DeltaTime());
    sleep::PreStep(GetRegistry());
  }

  // A rest window of two solves without a minimum duration, for tests that judge solves directly.
  void UseShortRestWindow(double maxRestSpeed = SleepParamsInternal{}.maxRestSpeed) {
    SetSleepParamsInternal(
        _scene,
        {.canSleep = true, .maxRestSpeed = maxRestSpeed, .minRestSteps = 2, .minRestTime = 0.0},
        test::ExpectOK{});
  }

  // Wake the island and judge its last solve for a full rest window (see UseShortRestWindow). The
  // first judgment applies the wake-up first. True if the island fell asleep.
  bool SleepsAfterRestWindow(
      ecs::Entity island,
      ConvergenceStatus status = ConvergenceStatus::Converged) {
    auto& reg = GetRegistry();
    auto const params = _scene->GetSleepParams();
    EXPECT_EQ(0.0, params.minRestTime);
    sleep::WakeUp(reg, island);
    for (int i = 0; i < params.minRestSteps; ++i) {
      JudgeSolve(island, kDt, status);
    }
    return !sleep::IsIslandAwake(reg, island);
  }

  // Position of the actor, for measuring how far it moved. Articulated actors have no world AABB,
  // so use their root joint's translation DoFs, which are relative to the initial root transform.
  static Real3 GetPosition(Actor const* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      auto const dofs = GetAllDofValues(actor);
      return Real3{dofs[0], dofs[1], dofs[2]};
    }
    return actor->GetAabbWorld(test::ExpectOK{}).GetCenter();
  }

  // Node positions of a deformable actor before any simulation, in the world frame.
  static DynamicArray<Real3> GetRestNodePositionsWorld(Actor const* actor) {
    TransformRT const worldFromLocal = actor->GetRootTransform();
    DynamicArray<Real3> positions;
    for (Real3 const& p : Unflatten<Real3 const>(actor->GetMesh().coordinates)) {
      positions.push_back(worldFromLocal.TransformPoint(p));
    }
    return positions;
  }

  // Hold every position DoF of the actor in place with boundary conditions, or with constraints for
  // rods, which do not support boundary conditions.
  static void ConstrainInPlace(Scene* scene, Actor* actor) {
    ActorType const type = actor->GetType();
    if (type == ActorType::Rigid || type == ActorType::Articulated) {
      auto const values = GetAllDofValues(actor);
      DynamicArray<int> dofs(isize(values));
      std::iota(dofs.begin(), dofs.end(), 0);
      actor->AddBoundaryConditionDofsWorld(
          MakeConstSpan(dofs), MakeConstSpan(values), test::ExpectOK{});
      return;
    }
    auto const positions = GetRestNodePositionsWorld(actor);
    if (type == ActorType::Rod) {
      DeformableNodePositionConstraintParams params;
      params.actor = actor->GetHandle();
      // Softer than the default, so that single-precision roundoff in the penalty forces at rest
      // stays below the solver tolerance and the island can fall asleep.
      params.stiffness = 1e4_r;
      for (int i = 0; i < isize(positions); ++i) {
        params.nodeIndex = i;
        params.position = positions[i];
        scene->CreateDeformableNodePositionConstraint(params, test::ExpectOK{});
      }
      return;
    }
    DynamicArray<int> nodes(isize(positions));
    std::iota(nodes.begin(), nodes.end(), 0);
    actor->AddBoundaryConditionNodesWorld(
        MakeConstSpan(nodes), Flatten(MakeConstSpan(positions)), test::ExpectOK{});
  }

  // Give the actor a rigid-body velocity (world frame). Deformables rotate about their local
  // origin.
  static void SetVelocity(Actor* actor, Real3 const& linear, Real3 const& angular = Real3{}) {
    ActorType const type = actor->GetType();
    if (type == ActorType::Rigid) {
      actor->SetVelocity(linear, angular, test::ExpectOK{});
    } else if (type == ActorType::Articulated) {
      // The root free joint has translation DoFs first, then rotation DoFs.
      DynamicArray<real> velocities(actor->GetNumDofs(), 0_r);
      for (int k = 0; k < 3; ++k) {
        velocities[k] = linear[k];
        velocities[3 + k] = angular[k];
      }
      actor->SetArticulatedJointVelocities(MakeConstSpan(velocities), test::ExpectOK{});
    } else {
      // Node velocities in the local frame, which has no rotation. Rod nodes also have a twist.
      int const valuesPerNode = (type == ActorType::Rod) ? 4 : 3;
      auto const positions = Unflatten<Real3 const>(actor->GetMesh().coordinates);
      DynamicArray<real> velocities(isize(positions) * valuesPerNode, 0_r);
      for (int i = 0; i < isize(positions); ++i) {
        Real3 const v = linear + Cross(angular, positions[i]);
        for (int k = 0; k < 3; ++k) {
          velocities[valuesPerNode * i + k] = v[k];
        }
      }
      actor->SetNodeVelocitiesLocal(MakeConstSpan(velocities), test::ExpectOK{});
    }
  }

 protected:
  Actor* _ground = nullptr;
};

class SceneSleepPerType : public SceneSleep, public testing::WithParamInterface<ActorType> {};

// Actor types that recenter by default.
class SceneSleepRecentering : public SceneSleepPerType {};

} // namespace

/***************************************************************************************************
  Going to sleep
*/

TEST_F(SceneSleep, InvalidSpeedsResetRestHistory) {
  UseShortRestWindow();
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Step();
  auto& reg = GetRegistry();
  ecs::Entity const island = GetIsland(actor);
  auto& bounds = reg.get<CConservativeStepBounds>(GetEntity(actor->GetHandle()));

  for (real invalidSpeed :
       {-1_r, std::numeric_limits<real>::quiet_NaN(), std::numeric_limits<real>::infinity()}) {
    SCOPED_TRACE(invalidSpeed);
    // The next judgment applies the wake-up first.
    sleep::WakeUp(reg, island);
    bounds.maxGeometrySpeed = 0_r;
    JudgeSolve(island);
    bounds.maxGeometrySpeed = invalidSpeed;
    JudgeSolve(island);
    ASSERT_TRUE(IsAwake(actor));

    // The window restarts, so it takes two more rest solves to sleep.
    bounds.maxGeometrySpeed = 0_r;
    JudgeSolve(island);
    EXPECT_TRUE(IsAwake(actor));
    JudgeSolve(island);
    EXPECT_FALSE(IsAwake(actor));
  }
}

TEST_F(SceneSleep, RestRequiresSpeedAtMostThreshold) {
  UseShortRestWindow();
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Step();
  ecs::Entity const island = GetIsland(actor);
  auto& bounds = GetRegistry().get<CConservativeStepBounds>(GetEntity(actor->GetHandle()));
  real const threshold = StaticCast<real>(GetSleepParamsInternal(_scene).maxRestSpeed);
  // Centered on the origin, so that the rounding noise is below the threshold. Nothing steps after
  // this, so the overlap with the ground does not matter.
  actor->SetRootTransform(TransformRT{Real3{-0.1_r, -0.1_r, -0.1_r}}, test::ExpectOK{});

  for (real const speedFactor : {0.9_r, 1.1_r}) {
    SCOPED_TRACE(speedFactor);
    bounds.maxGeometrySpeed = speedFactor * threshold;
    EXPECT_EQ(speedFactor < 1_r, SleepsAfterRestWindow(island));
  }
}

TEST_F(SceneSleep, RestSpeedIncludesRoundingNoiseFarFromOrigin) {
  UseShortRestWindow();
  _scene->SetGravity(Real3{});
  real const threshold = StaticCast<real>(GetSleepParamsInternal(_scene).maxRestSpeed);
  // Far enough that the rounding noise is about 20 times the threshold, in either precision.
  real const farCoordinate = 20_r * threshold * StaticCast<real>(kDt) /
      (StaticCast<real>(GetSleepParamsInternal(_scene).roundingNoiseSteps) *
       std::numeric_limits<real>::epsilon());
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  actor->SetRootTransform(TransformRT{Real3{farCoordinate, 1_r, 0_r}}, test::ExpectOK{});
  Step();
  ecs::Entity const island = GetIsland(actor);
  auto& bounds = GetRegistry().get<CConservativeStepBounds>(GetEntity(actor->GetHandle()));
  // The allowance uses the geometry's bounds, not the step bounds, which are padded for the next
  // step.
  real const paddedCoordinate = 1e3_r * farCoordinate;
  bounds.worldAabb = Aabb{Real3{paddedCoordinate, 0_r, 0_r}, Real3{paddedCoordinate, 0_r, 0_r}};
  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  real const maxCoordinate = Max(Abs(aabb.GetMin()[0]), Abs(aabb.GetMax()[0]));
  real const roundingSpeed = StaticCast<real>(GetSleepParamsInternal(_scene).roundingNoiseSteps) *
      std::numeric_limits<real>::epsilon() * maxCoordinate / StaticCast<real>(kDt);
  ASSERT_GT(roundingSpeed, 10_r * threshold);

  for (real const speedFactor : {0.9_r, 1.1_r}) {
    SCOPED_TRACE(speedFactor);
    bounds.maxGeometrySpeed = speedFactor * roundingSpeed;
    EXPECT_EQ(speedFactor < 1_r, SleepsAfterRestWindow(island));
  }
}

TEST_F(SceneSleep, ShapelessLinkRestSpeedIncludesRoundingNoiseOfItsMass) {
  // Like the geometry of other actors, the mass of a link without a shape sets its rounding noise.
  // Its origin is at the world origin, and its center of mass is far from it.
  UseShortRestWindow();
  _scene->SetGravity(Real3{});
  real const threshold = StaticCast<real>(GetSleepParamsInternal(_scene).maxRestSpeed);
  real const roundingSpeedPerMeter =
      StaticCast<real>(GetSleepParamsInternal(_scene).roundingNoiseSteps) *
      std::numeric_limits<real>::epsilon() / StaticCast<real>(kDt);
  // Far enough that the rounding noise is about 20 times the threshold, in either precision.
  real const farCoordinate = 20_r * threshold / roundingSpeedPerMeter;
  ArticulatedActorParams params;
  params.joints = {
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = Real3{0_r, 0_r, 1_r}}};
  // The radius of gyration is negligible next to the distance of the center of mass.
  params.links = {
      {.parentLink = -1},
      {.parentLink = 0,
       .mass = 1_r,
       .centerOfMass = Real3{farCoordinate, 0_r, 0_r},
       .momentOfInertia = Real6{1e-6_r, 0_r, 0_r, 1e-6_r, 0_r, 1e-6_r}}};
  Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  Actor const* link = _scene->GetActor(actor->GetNestedLinkActors(test::ExpectOK{})[1]);
  Step();
  ecs::Entity const island = GetIsland(link);
  auto& vel = GetRegistry().get<CRigidVel<TimeStep::Previous>>(GetEntity(link->GetHandle())).value;
  real const roundingSpeed = roundingSpeedPerMeter * farCoordinate;

  for (real const speedFactor : {0.9_r, 1.1_r}) {
    SCOPED_TRACE(speedFactor);
    vel.SetVCom(Vec4r{speedFactor * roundingSpeed, 0_r, 0_r, 0_r});
    EXPECT_EQ(speedFactor < 1_r, SleepsAfterRestWindow(island));
  }
}

TEST_F(SceneSleep, SoftActorRestingFarFromOriginSleeps) {
  // Single-precision rounding at 100 m makes the resting nodes jitter faster than the threshold.
  CreateStaticBox(Real3{99_r, -1_r, -1_r}, 2_r);
  SoftActorParams params;
  params.shape = CreateCubeShape(0.2_r);
  params.worldFromLocal.SetTranslation(Real3{99.9_r, 1.02_r, -0.1_r});
  Actor const* actor = _scene->CreateSoftActor(params, test::ExpectOK{});
  StepUntilAsleep(actor);
}

TEST_F(SceneSleep, QuasistaticStepWakesIslandsAndRestartsWindow) {
  constexpr int kWindowSteps = 5;
  _scene->SetSleepParams(
      {.canSleep = true, .minRestSteps = kWindowSteps, .minRestTime = 0.0}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  // One rest solve short of sleeping: the first step judges nothing.
  Step(kWindowSteps);
  ASSERT_TRUE(IsAwake(actor));

  for (bool startAsleep : {false, true}) {
    SCOPED_TRACE(startAsleep);
    // The previous iteration ended asleep.
    ASSERT_EQ(startAsleep, !IsAwake(actor));
    _scene->Step(std::numeric_limits<double>::infinity());
    // Sleeping actors report None, so the quasistatic step solved the woken island.
    EXPECT_NE(ConvergenceStatus::None, actor->GetConvergenceStatus());
    // The window restarted, and the quasistatic solve does not count toward it.
    ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  }
}

TEST_F(SceneSleep, QuasistaticStepSkipsWakeWhenSleepDisabled) {
  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Step();
  auto& reg = GetRegistry();
  int numUpdates = 0;
  island::SetTestCallback_PreIslandUpdate(reg, [&] {
    ++numUpdates;
    EXPECT_FALSE(reg.ctx<CWakeUpRequests const>().wakeAll);
  });
  MOCHI_DEFER(island::SetTestCallback_PreIslandUpdate(reg, {}));

  _scene->Step(std::numeric_limits<double>::infinity());
  EXPECT_EQ(1, numUpdates);
}

TEST_F(SceneSleep, QuasistaticSolveDoesNotCountTowardSleep) {
  UseShortRestWindow();
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  _scene->Step(std::numeric_limits<double>::infinity());

  // Each solve is judged during the next step, which does not count the quasistatic one.
  Step(2);
  EXPECT_TRUE(IsAwake(actor));
  Step();
  EXPECT_FALSE(IsAwake(actor));
}

TEST_F(SceneSleep, ZeroTimeStepPreservesRestHistory) {
  UseShortRestWindow();
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  // Each solve is judged during the next step, so this judges one rest solve.
  Step(2);

  // A zero step neither counts nor restarts the window.
  _scene->Step(0.0);
  EXPECT_TRUE(IsAwake(actor));

  // The last solve is still judged.
  Step();
  EXPECT_FALSE(IsAwake(actor));
}

TEST_F(SceneSleep, RestRequiresActorsSolvedWithoutDivergence) {
  struct Case {
    ConvergenceStatus status = ConvergenceStatus::None;
    bool sleeps = false;
  };
  // Asleep, new and API-overwritten actors report None.
  constexpr Case kCases[] = {
      {.status = ConvergenceStatus::Converged, .sleeps = true},
      {.status = ConvergenceStatus::None, .sleeps = false},
      {.status = ConvergenceStatus::Stopped, .sleeps = true},
      {.status = ConvergenceStatus::Diverged, .sleeps = false}};
  UseShortRestWindow();
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Step();
  ecs::Entity const island = GetIsland(actor);
  GetRegistry().get<CConservativeStepBounds>(GetEntity(actor->GetHandle())).maxGeometrySpeed = 0_r;

  for (auto const& testCase : kCases) {
    EXPECT_EQ(testCase.sleeps, SleepsAfterRestWindow(island, testCase.status))
        << SReflect::EnumToString(testCase.status);
  }
}

TEST_F(SceneSleep, RequiresBothRestStepsAndTime) {
  struct Case {
    int minSteps = 0;
    double minTime = 0.0;
    double timeStep = 0.0;
    int requiredSteps = 0;
  };
  // The time counts from the end of the window's first solve, which records the rest pose.
  constexpr Case kCases[] = {
      {.minSteps = 3, .minTime = 0.015625, .timeStep = 0.125, .requiredSteps = 3},
      {.minSteps = 2, .minTime = 0.125, .timeStep = 0.015625, .requiredSteps = 9}};
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Step();
  ecs::Entity const island = GetIsland(actor);

  for (auto const& testCase : kCases) {
    _scene->SetSleepParams(
        {.canSleep = true, .minRestSteps = testCase.minSteps, .minRestTime = testCase.minTime},
        test::ExpectOK{});

    // Setting the parameters wakes the island, which restarts its window before the first judgment.
    for (int step = 1; step <= testCase.requiredSteps; ++step) {
      JudgeSolve(island, testCase.timeStep);
      EXPECT_EQ(step < testCase.requiredSteps, IsAwake(actor)) << "step=" << step;
    }
  }
}

TEST_F(SceneSleep, RestTimeAccumulatesTimeSteps) {
  _scene->SetSleepParams(
      {.canSleep = true, .minRestSteps = 2, .minRestTime = 0.25}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  // The first step judges nothing: the new actor has not been solved yet.
  _scene->Step(0.03125);

  // Each step judges the previous solve, with that solve's time step. Two rest solves, but only
  // 0.03125 + 0.125 s of the required 0.25 s. Judging with each step's own time step would sleep.
  _scene->Step(0.125);
  _scene->Step(0.5);
  EXPECT_TRUE(IsAwake(actor));

  // 0.03125 + 0.125 + 0.5 s.
  _scene->Step(0.0078125);
  EXPECT_FALSE(IsAwake(actor));
}

TEST_F(SceneSleep, ShortQuietWindowNearApexDoesNotSleep) {
  constexpr real kThreshold = 0.03_r; // [m/s]
  constexpr double kTimeStep = 1e-4; // [s]
  SetSleepParamsInternal(
      _scene,
      {.canSleep = true, .maxRestSpeed = kThreshold, .minRestSteps = 20, .minRestTime = 0.0625},
      test::ExpectOK{});
  _scene->SetGravity(Real3{0_r, -10_r, 0_r});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  real const startY = GetPosition(actor)[1];
  for (int step = 0; step < 200; ++step) {
    _scene->Step(kTimeStep);
    ASSERT_TRUE(IsAwake(actor));
  }
  // Falling 1 mm in 0.02 s averages 0.05 m/s, so it left the quiet window near the apex.
  EXPECT_LT(GetPosition(actor)[1], startY - 1e-3_r);
}

TEST_P(SceneSleepPerType, SettlesOnGroundThenSleeps) {
  Actor const* actor = CreateTestActor(GetParam());
  StepUntilAsleep(actor);
}

TEST_P(SceneSleepPerType, FloatsWithoutGravityThenSleeps) {
  _scene->SetGravity(Real3{});
  Actor const* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  StepUntilAsleep(actor);
}

TEST_P(SceneSleepPerType, StateIsFrozenWhileAsleep) {
  Actor const* actor = CreateTestActor(GetParam());
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  auto const dofValues = GetAllDofValues(actor);
  auto const rootTransform = actor->GetRootTransform();
  Step(10);
  EXPECT_FALSE(IsAwake(actor));
  EXPECT_EQ(dofValues, GetAllDofValues(actor));
  EXPECT_EQ(rootTransform.GetTranslation(), actor->GetRootTransform().GetTranslation());
}

// Queries are only refreshed for awake islands, so recentering must not move the root transform
// when the island falls asleep, or local-space queries would be left in the old frame.
TEST_P(SceneSleepRecentering, DoesNotRecenterAsItFallsAsleep) {
  Actor const* actor = CreateTestActor(GetParam());
  ASSERT_TRUE(actor->GetRecenteringParams().useRecentering);
  TransformRT const initialRoot = actor->GetRootTransform();
  TransformRT rootBeforeStep;
  int numSteps = 0;
  do {
    ASSERT_LT(numSteps, kMaxStepsToSleep);
    rootBeforeStep = actor->GetRootTransform();
    Step();
    ++numSteps;
  } while (IsAwake(actor));
  EXPECT_TRUE(NearEqual(rootBeforeStep, actor->GetRootTransform(), 0_r));
  // Otherwise, the check above would be vacuous.
  EXPECT_FALSE(NearEqual(initialRoot, actor->GetRootTransform(), 0_r));
}

// Likewise, the single-precision recentering of rigid state doesn't touch the island that falls
// asleep, which keeps the pose and state origin that its last solve left until it wakes.
TEST_F(SceneSleep, DoesNotRecenterRigidStateAsItFallsAsleep) {
  // Any motion counts as rest, so that the actor falls asleep though it moves away from its state
  // origin.
  SetSleepParamsInternal(
      _scene,
      {.maxRestSpeed = 10.0, .maxRestDisplacement = 1.0, .minRestSteps = 2, .minRestTime = 0.0},
      test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  actor->SetVelocity(Real3{1_r, 0_r, 0_r}, Real3{}, test::ExpectOK{});
  // Each solve is judged during the next step, so the third step puts the island to sleep.
  Step(2);
  ASSERT_TRUE(IsAwake(actor));

  auto const& reg = GetRegistry();
  ecs::Entity const e = GetEntity(actor->GetHandle());
  Double3 const origin = reg.get<CRootTransform const>(e).GetStateOrigin();
  TransformRT const pose = reg.get<CRigidState<TimeStep::Current> const>(e).value;
  // Otherwise, recentering would not move the state origin, and the last checks would be vacuous.
  ASSERT_NE(Real3{}, pose.GetTranslation());

  Step();
  ASSERT_FALSE(IsAwake(actor));
  EXPECT_EQ(origin, reg.get<CRootTransform const>(e).GetStateOrigin());
  EXPECT_EQ(pose, reg.get<CRigidState<TimeStep::Current> const>(e).value);

  // The pre-step recenters it, previous pose included, at the start of the step that follows the
  // wake-up.
  sleep::WakeUp(GetRegistry(), GetIsland(actor));
  Step();
  ASSERT_TRUE(IsAwake(actor));
  // Keyed on the precision, not on rigid::kRecenterStates, to pin FP32-only recentering.
  Double3 const expectedOrigin =
      MOCHI_USE_DOUBLE_PRECISION ? origin : origin + StaticCast<Double3>(pose.GetTranslation());
  EXPECT_EQ(expectedOrigin, reg.get<CRootTransform const>(e).GetStateOrigin());
  EXPECT_EQ(
      Rebase(pose, origin, expectedOrigin),
      reg.get<CRigidState<TimeStep::Previous> const>(e).value);
}

TEST_P(SceneSleepPerType, SleepingActorHasNoConvergenceStatus) {
  Actor const* actor = CreateTestActor(GetParam());
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  EXPECT_EQ(ConvergenceStatus::None, actor->GetConvergenceStatus());

  // Changing the sleep parameters wakes all islands.
  SetSleepParamsInternal(_scene, {.canSleep = true, .maxRestSpeed = 2e-4_r}, test::ExpectOK{});
  Step();
  ASSERT_TRUE(IsAwake(actor));
  EXPECT_NE(ConvergenceStatus::None, actor->GetConvergenceStatus());
}

TEST_P(SceneSleepPerType, CanSleepFalsePreventsSleep) {
  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  Actor const* actor = CreateTestActor(GetParam());
  StepExpectAwake(actor, kMaxStepsToSleep);
}

/***************************************************************************************************
  Staying awake while moving
*/

namespace {
class SceneSleepMoving : public SceneSleepPerType {
 public:
  static constexpr int kNumSteps = 200;

  void SetUp() override {
    SceneSleep::SetUp();
    _scene->SetGravity(Real3{});
    // Pin the tolerance below which the solver skips iterating. The speeds in these tests keep the
    // initial residual well above it.
    auto params = _scene->GetSolverParams();
    params.nonLinearSolver.convergenceMode = NonLinearSolverConvergenceMode::PerActorWeighted;
    params.nonLinearSolver.absTol = 1e-3_r;
    _scene->SetSolverParams(params, test::ExpectOK{});
  }

  // Like StepExpectAwake, but also fail if the solver skips iterating, since the island could then
  // rightly go to sleep.
  void StepExpectIteratingAndAwake(Actor const* actor, int numSteps) {
    for (int i = 0; i < numSteps; ++i) {
      Step();
      ASSERT_GT(_scene->GetSolverStats().maxNonLinearIters, 0);
      ASSERT_TRUE(IsAwake(actor));
    }
  }
};
} // namespace

TEST_P(SceneSleepMoving, SlowConstantVelocityStaysAwake) {
  // Slow, but well above the smallest speed the solver resolves at kDt (~1e-5 m/s without
  // gravity). Below that, the solver itself stops the motion, and then sleeping is correct.
  constexpr real kSpeed = 1e-3_r; // [m/s]
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  SetVelocity(actor, Real3{kSpeed, 0_r, 0_r});
  real const startX = GetPosition(actor)[0];
  StepExpectIteratingAndAwake(actor, kNumSteps);
  real const expectedDistance = kSpeed * kNumSteps * kDt;
  EXPECT_NEAR(expectedDistance, GetPosition(actor)[0] - startX, 0.1_r * expectedDistance);
}

TEST_P(SceneSleepMoving, SlowConstantRotationStaysAwake) {
  constexpr real kAngularSpeed = 0.1_r; // [rad/s], ~1 cm/s at the ends of an actor
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  SetVelocity(actor, Real3{}, Real3{0_r, kAngularSpeed, 0_r});
  auto const start = GetAllDofValues(actor);
  StepExpectIteratingAndAwake(actor, kNumSteps);
  EXPECT_NE(start, GetAllDofValues(actor));
}

TEST_P(SceneSleepMoving, DriftSlowerThanMaxRestSpeedStaysAwake) {
  // Every step looks like rest, but the drift over a rest window is far above the displacement
  // threshold.
  constexpr real kSpeed = 1e-3_r; // [m/s]
  SetSleepParamsInternal(
      _scene, {.canSleep = true, .maxRestSpeed = 10_r * kSpeed}, test::ExpectOK{});
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  SetVelocity(actor, Real3{kSpeed, 0_r, 0_r});
  real const startX = GetPosition(actor)[0];
  StepExpectIteratingAndAwake(actor, kNumSteps);
  real const expectedDistance = kSpeed * kNumSteps * kDt;
  EXPECT_NEAR(expectedDistance, GetPosition(actor)[0] - startX, 0.1_r * expectedDistance);
}

// In double precision, the rounding noise allowance is far below the maximum rest speed, so it
// never raises the rest speed.
#if MOCHI_USE_DOUBLE_PRECISION
#define MOCHI_ROUNDING_NOISE_RAISES_REST_SPEED 0
#else
#define MOCHI_ROUNDING_NOISE_RAISES_REST_SPEED 1
#endif

TEST_IF_P(
    MOCHI_ROUNDING_NOISE_RAISES_REST_SPEED,
    SceneSleepMoving,
    DriftSlowerThanRoundingNoiseStaysAwake) {
  // Far from the origin, the rest speed is raised to the rounding noise of the actor's coordinates.
  // A drift in one direction below that speed passes every step's speed check, but it moves far
  // more than the rounding noise over a rest window.
  constexpr real kHeight = 100_r; // [m]
  real const roundingSpeed = StaticCast<real>(GetSleepParamsInternal(_scene).roundingNoiseSteps) *
      std::numeric_limits<real>::epsilon() * kHeight / StaticCast<real>(kDt);
  ASSERT_GT(roundingSpeed, 10_r * GetSleepParamsInternal(_scene).maxRestSpeed);
  Actor* actor = CreateTestActor(GetParam(), kHeight);
  SetVelocity(actor, Real3{0.5_r * roundingSpeed, 0_r, 0_r});
  auto const& state = GetRegistry().get<CIslandSleepState>(GetIsland(actor));
  int const windowSteps = _scene->GetSleepParams().minRestSteps;

  // Recorded positions are kept, or recorded again, for as long as every step is at rest.
  int numStepsWithRecord = 0;
  int maxStepsWithRecord = 0;
  for (int i = 0; i < kNumSteps; ++i) {
    Step();
    ASSERT_GT(_scene->GetSolverStats().maxNonLinearIters, 0);
    ASSERT_TRUE(IsAwake(actor));
    numStepsWithRecord = state.restPose.empty() ? 0 : numStepsWithRecord + 1;
    maxStepsWithRecord = Max(maxStepsWithRecord, numStepsWithRecord);
  }
  // A full window passed the speed check, so the recorded positions are what kept it awake.
  EXPECT_GT(maxStepsWithRecord, windowSteps);
}

TEST_P(SceneSleepMoving, RotationSlowerThanMaxRestSpeedStaysAwake) {
  constexpr real kAngularSpeed = 0.1_r; // [rad/s], ~1 cm/s at the ends of an actor
  SetSleepParamsInternal(_scene, {.canSleep = true, .maxRestSpeed = 1_r}, test::ExpectOK{});
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  SetVelocity(actor, Real3{}, Real3{0_r, kAngularSpeed, 0_r});
  StepExpectIteratingAndAwake(actor, kNumSteps);
}

INSTANTIATE_TEST_SUITE_P(
    AllActorTypes,
    SceneSleepMoving,
    testing::ValuesIn(GetAllActorTypes()),
    ActorTypeName);

/***************************************************************************************************
  Integration methods
*/

using IntegrationParam = std::tuple<ActorType, IntegrationMethod>;

namespace {

// An actor at rest must be able to sleep with every integration method.
class SceneSleepIntegration : public SceneSleep,
                              public testing::WithParamInterface<IntegrationParam> {
 public:
  void SetUp() override {
    SceneSleep::SetUp();
    _scene->SetGravity(Real3{});
    test::SetSceneIntegrationMethod(_scene, std::get<IntegrationMethod>(GetParam()));
  }

  Actor* CreateFloatingActor() {
    return CreateTestActor(std::get<ActorType>(GetParam()), /*bottomHeight=*/1_r);
  }
};
} // namespace

static DynamicArray<IntegrationMethod> GetAllIntegrationMethods() {
  DynamicArray<IntegrationMethod> methods;
  for (int i = 0; i < static_cast<int>(IntegrationMethod::Count); ++i) {
    methods.push_back(static_cast<IntegrationMethod>(i));
  }
  return methods;
}

static std::string IntegrationParamName(testing::TestParamInfo<IntegrationParam> const& info) {
  return std::string(SReflect::EnumToString(std::get<ActorType>(info.param))) + "_" +
      std::string(SReflect::EnumToString(std::get<IntegrationMethod>(info.param)));
}

TEST_P(SceneSleepIntegration, AtRestSleeps) {
  Actor const* actor = CreateFloatingActor();
  StepUntilAsleep(actor);
}

[[nodiscard]] static bool HasMultiStepIntegrationData(ecs::Registry const& reg) {
  bool hasData = false;
  auto const check = [&]<class T>() {
    for (auto&& [e, integration] : reg.view<T const>().each()) {
      hasData = hasData || !integration.prevSteps.empty();
    }
  };
  check.template operator()<CIntegrationRigidStates>();
  check.template operator()<CIntegrationRigidVels>();
  check.template operator()<CIntegrationDisplacementSlices>();
  check.template operator()<CIntegrationVelocitySlices<DisplacementLayer::Default>>();
  check.template operator()<CIntegrationVelocitySlices<DisplacementLayer::Skinned>>();
  check.template operator()<CIntegrationArticulatedReducedPose>();
  check.template operator()<CIntegrationArticulatedJointVels>();
  return hasData;
}

// Sleeping steps do not advance the multistep integration history, so it must not outlive the
// sleep.
TEST_P(SceneSleepIntegration, SleepClearsIntegrationHistory) {
  Actor const* actor = CreateFloatingActor();
  bool hadData = false;
  for (int i = 0; i < kMaxStepsToSleep && IsAwake(actor); ++i) {
    Step();
    hadData = hadData || HasMultiStepIntegrationData(GetRegistry());
  }
  ASSERT_FALSE(IsAwake(actor));
  EXPECT_FALSE(HasMultiStepIntegrationData(GetRegistry()));
  if (std::get<IntegrationMethod>(GetParam()) == IntegrationMethod::BDF2) {
    EXPECT_TRUE(hadData) << "BDF2 should have kept a history while awake.";
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllActorTypesAndMethods,
    SceneSleepIntegration,
    testing::Combine(
        testing::ValuesIn(GetAllActorTypes()),
        testing::ValuesIn(GetAllIntegrationMethods())),
    IntegrationParamName);

TEST_F(SceneSleep, SoftSkinnedActorAtRestSleeps) {
  _scene->SetGravity(Real3{});
  SoftSkinnedActorParams params;
  ArticulatedJointParams joint;
  joint.type = ArticulatedJointType::Free;
  params.skeletonParams.joints = {joint};
  ArticulatedLinkParams link;
  link.parentLink = -1;
  link.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  link.colliderType = ColliderType::None;
  params.skeletonParams.links = {link};
  params.skeletonParams.worldFromRoot.SetTranslation(Real3{0_r, 1_r, 0_r});
  NestedSoftActorParams softParams;
  softParams.shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
  params.softParams.push_back(softParams);
  StepUntilAsleep(_scene->CreateSoftSkinnedActor(params, test::ExpectOK{}));
}

TEST_F(SceneSleep, SlowLightActorOnHeavyActorStaysAwake) {
  constexpr real kHeavySize = 1_r; // [m]
  constexpr real kLightSize = 0.1_r; // [m], 1000 times lighter
  constexpr real kSpeed = 1e-3_r; // [m/s]
  constexpr int kNumSteps = 200;
  auto params = _scene->GetSolverParams();
  params.nonLinearSolver.convergenceMode = NonLinearSolverConvergenceMode::PerActorWeighted;
  _scene->SetSolverParams(params, test::ExpectOK{});
  ASSERT_LT(GetSleepParamsInternal(_scene).maxRestSpeed, kSpeed);

  RigidActorParams actorParams;
  actorParams.colliderType = ColliderType::Box;
  actorParams.shape = CreateCubeShape(kHeavySize);
  actorParams.worldFromLocal.SetTranslation(Real3{-0.5_r * kHeavySize, 0_r, -0.5_r * kHeavySize});
  Actor const* heavy = _scene->CreateRigidActor(actorParams, test::ExpectOK{});
  actorParams.shape = CreateCubeShape(kLightSize);
  actorParams.worldFromLocal.SetTranslation(
      Real3{-0.5_r * kLightSize, kHeavySize, -0.5_r * kLightSize});
  Actor* light = _scene->CreateRigidActor(actorParams, test::ExpectOK{});
  ContactPairParamsOverride frictionless;
  frictionless.viscousFrictionCoefficient = 0_r;
  frictionless.coulombFrictionCoefficient = 0_r;
  _scene->SetContactPairParamsOverride(
      light->GetHandle(), heavy->GetHandle(), frictionless, test::ExpectOK{});
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(light));
  ASSERT_EQ(GetIsland(light), GetIsland(heavy));

  // Slides without friction, so it never stops.
  SetVelocity(light, Real3{kSpeed, 0_r, 0_r});
  real const startX = GetPosition(light)[0];
  StepExpectAwake(light, kNumSteps);
  real const expectedDistance = kSpeed * kNumSteps * kDt;
  EXPECT_NEAR(expectedDistance, GetPosition(light)[0] - startX, 0.1_r * expectedDistance);
}

TEST_F(SceneSleep, DriftSlowerThanMaxRestSpeedStaysAwake) {
  // Fast enough that the solver iterates every step (see SceneSleepMoving), but slower than
  // SleepParamsInternal::maxRestSpeed, so only the rest window displacement can detect it.
  constexpr real kSpeed = 1e-3_r; // [m/s]
  constexpr int kNumSteps = 200;
  SetSleepParamsInternal(
      _scene, {.canSleep = true, .maxRestSpeed = 2_r * kSpeed}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  SetVelocity(actor, Real3{kSpeed, 0_r, 0_r});
  real const startX = GetPosition(actor)[0];
  StepExpectAwake(actor, kNumSteps);
  real const expectedDistance = kSpeed * kNumSteps * kDt;
  EXPECT_NEAR(expectedDistance, GetPosition(actor)[0] - startX, 0.1_r * expectedDistance);
}

TEST_F(SceneSleep, SlowerThanBothThresholdsSleepsWhileMoving) {
  constexpr real kSpeed = 1e-3_r; // [m/s]
  SetSleepParamsInternal(
      _scene,
      {.canSleep = true, .maxRestSpeed = 2_r * kSpeed, .maxRestDisplacement = 1_r},
      test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  SetVelocity(actor, Real3{kSpeed, 0_r, 0_r});
  real const startX = GetPosition(actor)[0];
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  int const minSteps = _scene->GetSleepParams().minRestSteps;
  EXPECT_GT(GetPosition(actor)[0] - startX, kSpeed * StaticCast<real>(minSteps * kDt))
      << "It should have been moving until it fell asleep.";
}

TEST_F(SceneSleep, SpinningInPlaceStaysAwake) {
  // The center of mass is still, but the corners move at ~14 mm/s.
  constexpr real kAngularSpeed = 0.1_r; // [rad/s]
  SetSleepParamsInternal(_scene, {.canSleep = true, .maxRestSpeed = 5e-3_r}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  actor->SetVelocity(Real3{}, Real3{0_r, kAngularSpeed, 0_r}, test::ExpectOK{});
  StepExpectAwake(actor, 200);
}

TEST_F(SceneSleep, ShapelessLinkWithMassStaysAwake) {
  // The bob has no shape. Its bounds are a point on the joint axis, which stays still as it swings.
  ArticulatedActorParams params;
  params.worldFromRoot.SetTranslation(Real3{0_r, 1_r, 0_r});
  params.joints = {
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = Real3{0_r, 0_r, 1_r}}};
  params.links = {
      {.parentLink = -1},
      {.parentLink = 0,
       .mass = 1_r,
       .centerOfMass = Real3{0.3_r, 0_r, 0_r},
       .momentOfInertia = Real6{0.01_r, 0_r, 0_r, 0.01_r, 0_r, 0.01_r}}};
  Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  Actor const* bob = _scene->GetActor(actor->GetNestedLinkActors(test::ExpectOK{})[1]);
  StepExpectAwake(bob, 100);
}

TEST_F(SceneSleep, ShapelessLinkSwingingFromStillLinkSettlesThenSleeps) {
  // A shapeless link with mass, like a sensor mount, hangs from a cube held in place by boundary
  // conditions, so the cube is a still dynamic link judged in the same island. The mount starts
  // away from equilibrium and swings until its joint damping stops it.
  constexpr real kCubeSize = 0.1_r; // [m]
  constexpr real kInitialAngle = 0.5_r; // [rad]
  constexpr int kSwingDof = 6; // After the root free joint's 6 DoFs
  ArticulatedActorParams params;
  params.worldFromRoot.SetTranslation(Real3{0_r, 1_r, 0_r});
  params.joints = {
      {.type = ArticulatedJointType::Free},
      {.type = ArticulatedJointType::Revolute,
       .parentLinkFromJoint = TransformRT{Real3{0.5_r * kCubeSize, 0_r, 0.5_r * kCubeSize}},
       .axis = Real3{0_r, 0_r, 1_r},
       .friction = {.viscous = 1e-3_r}}};
  params.links = {
      {.parentLink = -1, .shape = CreateCubeShape(kCubeSize), .colliderType = ColliderType::Box},
      {.parentLink = 0,
       .mass = 0.05_r,
       .centerOfMass = Real3{0_r, -0.05_r, 0_r},
       .momentOfInertia = Real6{1e-5_r, 0_r, 0_r, 1e-5_r, 0_r, 1e-5_r}}};
  Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  Actor const* mount = _scene->GetActor(actor->GetNestedLinkActors(test::ExpectOK{})[1]);
  DynamicArray<real> pose(actor->GetNumDofs(), 0_r);
  pose[kSwingDof] = kInitialAngle;
  actor->SetArticulatedPoseFromJoints(MakeConstSpan(pose), test::ExpectOK{});
  DynamicArray<int> heldDofs(kSwingDof);
  std::iota(heldDofs.begin(), heldDofs.end(), 0);
  actor->AddBoundaryConditionDofsWorld(
      MakeConstSpan(heldDofs), MakeConstSpan(pose).subspan(0, kSwingDof), test::ExpectOK{});

  DynamicArray<real> angles = {kInitialAngle};
  while (IsAwake(mount)) {
    ASSERT_LT(isize(angles), kMaxStepsToSleep);
    Step();
    angles.push_back(GetAllDofValues(actor)[kSwingDof]);
  }

  EXPECT_LT(std::ranges::min(angles), 0_r) << "It should have swung past equilibrium.";
  // The solver stops it once gravity's torque falls below its tolerance, slightly off equilibrium.
  // The island fell asleep during the step after its last rest solve, which did not move it. The
  // link must have stopped for its last minRestSteps solves.
  int const windowSteps = _scene->GetSleepParams().minRestSteps;
  ASSERT_GT(isize(angles), windowSteps + 1);
  auto const [minAngle, maxAngle] = std::ranges::minmax(
      MakeConstSpan(angles).subspan(angles.size() - windowSteps - 1, windowSteps));
  EXPECT_LT(maxAngle - minAngle, 1e-4_r)
      << "It should have stopped swinging before it fell asleep.";
}

namespace {

struct ShapelessLinkParam {
  std::string name;
  Real3 centerOfMass; // [m] in the link frame, whose origin is on the joint axis
  real radiusOfGyration; // [m] about the joint axis through the center of mass
};

// A shapeless link with mass on a revolute joint about its local x axis, attached to a static root
// link that is rotated, so that local and world axes differ. As it turns, its center of mass moves
// at its distance from the axis and its rotation moves its mass at its radius of gyration, so the
// judged motion is their sum times the angle or angular speed. The larger moments about the other
// axes would give larger radii.
class SceneSleepShapelessLink : public SceneSleep,
                                public testing::WithParamInterface<ShapelessLinkParam> {
 public:
  void SetUp() override {
    SceneSleep::SetUp();
    _scene->SetGravity(Real3{});
    constexpr real kMass = 2_r; // [kg]
    real const moment = kMass * Sqr(GetParam().radiusOfGyration); // [kg m^2]
    ArticulatedActorParams params;
    params.worldFromRoot = TransformRT{Quaternion::RotationZ(kPI / 3_r), Real3{0_r, 1_r, 0_r}};
    params.joints = {
        {.type = ArticulatedJointType::Hard},
        {.type = ArticulatedJointType::Revolute, .axis = Real3{1_r, 0_r, 0_r}}};
    params.links = {
        {.parentLink = -1},
        {.parentLink = 0,
         .mass = kMass,
         .centerOfMass = GetParam().centerOfMass,
         .momentOfInertia = Real6{moment, 0_r, 0_r, 5_r * moment, 0_r, 5_r * moment}}};
    _articulation = _scene->CreateArticulatedActor(params, test::ExpectOK{});
    _link = _scene->GetActor(_articulation->GetNestedLinkActors(test::ExpectOK{})[1]);
  }

  // Judged motion of the link's mass [m] per unit angle [rad] about the joint axis.
  static real GetJudgedRadius() {
    Real3 const& com = GetParam().centerOfMass;
    return Sqrt(Sqr(com[1]) + Sqr(com[2])) + GetParam().radiusOfGyration;
  }

 protected:
  Actor* _articulation = nullptr;
  Actor const* _link = nullptr;
};

} // namespace

TEST_P(SceneSleepShapelessLink, SpeedOfMassIsJudged) {
  // Far above the rounding noise allowance of the link's coordinates. The displacement threshold is
  // far above the rotation over a rest window, so only the speed check can keep it awake.
  constexpr real kThreshold = 1e-3_r; // [m/s]
  SetSleepParamsInternal(
      _scene,
      {.canSleep = true,
       .maxRestSpeed = kThreshold,
       .maxRestDisplacement = 1_r,
       .minRestSteps = 2,
       .minRestTime = 0.0},
      test::ExpectOK{});
  constexpr int kNumSteps = 20;

  // Setting the velocity wakes the island.
  for (real const speedFactor : {0.9_r, 1.1_r}) {
    SCOPED_TRACE(speedFactor);
    DynamicArray<real> const velocity = {speedFactor * kThreshold / GetJudgedRadius()};
    _articulation->SetArticulatedJointVelocities(MakeConstSpan(velocity), test::ExpectOK{});
    if (speedFactor < 1_r) {
      ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(_link, kNumSteps));
    } else {
      StepExpectAwake(_link, kNumSteps);
    }
  }
}

TEST_P(SceneSleepShapelessLink, HalfTurnPerStepStaysAwake) {
  // A half turn has almost zero skew velocity, while its symmetric velocity moves the mass.
  SetSleepParamsInternal(
      _scene,
      {.canSleep = true, .maxRestSpeed = 1e-2_r, .maxRestDisplacement = 1_r},
      test::ExpectOK{});
  // Dominant joint inertia maintains half-turn steps despite the link's finite-step inertia.
  DynamicArray<real> const jointInertias = {0_r, 1e8_r};
  _articulation->SetArticulatedJointInertiaParams(MakeConstSpan(jointInertias), test::ExpectOK{});

  real const angularSpeed = kPI / StaticCast<real>(kDt);
  DynamicArray<real> jointVelocities = {angularSpeed};
  _articulation->SetArticulatedJointVelocities(MakeConstSpan(jointVelocities), test::ExpectOK{});
  ASSERT_NO_FATAL_FAILURE(StepExpectAwake(_link, 60));
  _articulation->GetArticulatedJointVelocities(MakeSpan(jointVelocities), test::ExpectOK{});
  EXPECT_GT(jointVelocities[0], 0.99_r * angularSpeed);

  jointVelocities[0] = 0_r;
  _articulation->SetArticulatedJointVelocities(MakeConstSpan(jointVelocities), test::ExpectOK{});
  StepUntilAsleep(_link);
}

TEST_P(SceneSleepShapelessLink, DisplacementOfMassIsJudged) {
  // Far above the rounding noise allowance of the link's coordinates.
  constexpr real kThreshold = 1e-4_r; // [m]
  SetSleepParamsInternal(
      _scene, {.canSleep = true, .maxRestDisplacement = kThreshold}, test::ExpectOK{});
  Step();
  auto& reg = GetRegistry();
  ecs::Entity const island = GetIsland(_link);
  auto& root = reg.get<CRootTransform>(GetEntity(_link->GetHandle()));

  for (real const angleFactor : {0.9_r, 1.1_r}) {
    sleep::WakeUp(reg, island);
    ApplyWakeRequests();
    ASSERT_NO_FATAL_FAILURE(FillRestWindow(island));
    // Turn about the joint axis without waking, as rotation slower than the speed threshold would.
    real const angle = angleFactor * kThreshold / GetJudgedRadius(); // [rad]
    PreciseTransformRT turned = root.GetPreciseWorldFromLocal();
    turned.rotation = turned.rotation * Quaternion::RotationX(angle);
    root.SetPreciseWorldFromLocal(turned);
    sleep::PreStep(reg);
    EXPECT_EQ(angleFactor < 1_r, !IsAwake(_link));
  }
}

INSTANTIATE_TEST_SUITE_P(
    CenterOfMass,
    SceneSleepShapelessLink,
    testing::Values(
        ShapelessLinkParam{"OnAxis", Real3{}, 0.1_r},
        ShapelessLinkParam{"OffAxis", Real3{0_r, 0.1_r, 0_r}, 0.1_r}),
    [](testing::TestParamInfo<ShapelessLinkParam> const& info) { return info.param.name; });

TEST_F(SceneSleep, OpenRodPaddingTwistDoesNotPreventSleep) {
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rod, /*bottomHeight=*/1_r);
  auto const initialPose = test::GetRodPose(*actor);
  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  velocity.back() = 0.1_r;

  for (auto method : {IntegrationMethod::SymplecticDIRK12, IntegrationMethod::SymplecticDIRK22}) {
    SCOPED_TRACE(SReflect::EnumToString(method));
    test::SetSceneIntegrationMethod(_scene, method);
    actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});
    ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor, /*maxSteps=*/100));
    auto const finalPose = test::GetRodPose(*actor);
    EXPECT_SPAN_EQ(initialPose.displacements, finalPose.displacements);
    EXPECT_SPAN_EQ(initialPose.elementFrameAxes, finalPose.elementFrameAxes);
  }
}

TEST_F(SceneSleep, ClosedLoopRodLastTwistDofKeepsAwake) {
  UseShortRestWindow();
  _scene->SetGravity(Real3{});
  DynamicArray<Real3> const nodes = {
      Real3{0_r, 1_r, 0_r},
      Real3{0.16_r, 1_r, 0_r},
      Real3{0.16_r, 1_r, 0.16_r},
      Real3{0_r, 1_r, 0.16_r}};
  RodActorParams params;
  params.shape =
      CreatePolylineShape(_mochiContext, nodes, {}, /*isClosedLoop=*/true, test::ExpectOK{});
  params.material.linearDensity = 10_r;
  params.material.linearRotationalInertia = 1_r;
  Actor* actor = _scene->CreateRodActor(params, test::ExpectOK{});
  Step();

  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  velocity.back() = 0.1_r;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});

  // Judge the final element's twist before elastic forces distribute it to other elements.
  EXPECT_FALSE(SleepsAfterRestWindow(GetIsland(actor)));
}

TEST_F(SceneSleep, RodTwistSpeedIsAtRadiusOfGyration) {
  // Far above the rounding noise allowance of the rod's coordinates.
  constexpr real kThreshold = 1e-3_r; // [m/s]
  UseShortRestWindow(kThreshold);
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rod, /*bottomHeight=*/1_r);
  Step();
  // sqrt(linearRotationalInertia / linearDensity) for the test rod's material.
  real const radiusOfGyration = Sqrt(1_r / 10_r); // [m]
  ecs::Entity const island = GetIsland(actor);

  for (real const speedFactor : {0.9_r, 1.1_r}) {
    SCOPED_TRACE(speedFactor);
    DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
    for (int i = 0; i < actor->GetMesh().GetNumElements(); ++i) {
      velocity[fem::kNumRodFields * i + fem::kRodThetaDofOffset] =
          speedFactor * kThreshold / radiusOfGyration;
    }
    actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});
    EXPECT_EQ(speedFactor < 1_r, SleepsAfterRestWindow(island));
  }
}

// Parameterized by whether the rod uses a contact skin, whose speed includes twist.
class SceneSleepTwistingRod : public SceneSleep, public testing::WithParamInterface<bool> {};

TEST_P(SceneSleepTwistingRod, StaysAwakeWithStationaryCenterline) {
  constexpr real kTwistSpeed = 0.1_r; // [rad/s]
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rod, /*bottomHeight=*/1_r, GetParam());
  auto const initialPose = test::GetRodPose(*actor);
  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  for (int i = 0; i < actor->GetMesh().GetNumElements(); ++i) {
    velocity[fem::kNumRodFields * i + fem::kRodThetaDofOffset] = kTwistSpeed;
  }
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});
  auto const params = _scene->GetSleepParams();
  int const numSteps = 2 * params.minRestSteps;

  // The centerline barely moves. The twist of the rod's material keeps it awake.
  StepExpectAwake(actor, numSteps);
  auto const finalPose = test::GetRodPose(*actor);
  auto const initialAxis = Unflatten<Real3 const>(MakeConstSpan(initialPose.elementFrameAxes))[0];
  auto const finalAxis = Unflatten<Real3 const>(MakeConstSpan(finalPose.elementFrameAxes))[0];
  EXPECT_GT(Norm(finalAxis - initialAxis), 0.5_r * kTwistSpeed * numSteps * kDt);
}

TEST_P(SceneSleepTwistingRod, SlowerThanMaxRestSpeedStaysAwake) {
  // The twist DoFs are zeroed every step, so only the frame axes, or the contact skin, record the
  // accumulated twist.
  constexpr real kTwistSpeed = 0.1_r; // [rad/s]
  SetSleepParamsInternal(_scene, {.canSleep = true, .maxRestSpeed = 1_r}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rod, /*bottomHeight=*/1_r, GetParam());
  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  for (int i = 0; i < actor->GetMesh().GetNumElements(); ++i) {
    velocity[fem::kNumRodFields * i + fem::kRodThetaDofOffset] = kTwistSpeed;
  }
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});
  StepExpectAwake(actor, 200);
}

INSTANTIATE_TEST_SUITE_P(
    ContactSkin,
    SceneSleepTwistingRod,
    testing::Bool(),
    [](testing::TestParamInfo<bool> const& info) {
      return info.param ? "ContactSkin" : "Centerline";
    });

namespace {
class SceneSleepContactSkin : public SceneSleep, public testing::WithParamInterface<ActorType> {};
} // namespace

TEST_P(SceneSleepContactSkin, ContactSkinDisplacementKeepsAwake) {
  // The skin's own positions are compared, since it can move differently from the nodes, e.g. far
  // beyond a rod's material radius. Only sleep::PreStep runs, so the skin positions set here are
  // the ones judged.
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  Step();
  auto& reg = GetRegistry();
  ecs::Entity const e = GetEntity(actor->GetHandle());
  ecs::Entity const island = GetIsland(actor);
  reg.emplace<TagUseDeformableContactSkin>(e);
  auto& skin = reg.emplace<CDeformedContactSkinNodes>(e);
  skin.positions = {0_r, 0.1_r, 0_r, 0_r, -0.1_r, 0_r};
  // Well beyond the threshold and the rounding noise.
  constexpr real kSkinMove = 1e-4_r; // [m]

  for (bool moveSkin : {true, false}) {
    SCOPED_TRACE(moveSkin);
    sleep::WakeUp(reg, island);
    ApplyWakeRequests();
    ASSERT_NO_FATAL_FAILURE(FillRestWindow(island));
    if (moveSkin) {
      skin.positions[2] += kSkinMove;
    }
    sleep::PreStep(reg);
    EXPECT_EQ(moveSkin, IsAwake(actor));
  }
}

INSTANTIATE_TEST_SUITE_P(
    DeformableActorTypes,
    SceneSleepContactSkin,
    testing::Values(ActorType::Soft, ActorType::Shell, ActorType::Rod),
    ActorTypeName);

TEST_F(SceneSleep, RodWithContactSkinJudgesCenterlineOnlyWithPointCloudCollider) {
  // Like its speed, a rod with a skin is judged by its skin, unless a point-cloud collider also
  // exposes its centerline. Only sleep::PreStep runs, so the positions set here are the ones
  // judged.
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rod, /*bottomHeight=*/1_r);
  Step();
  auto& reg = GetRegistry();
  ecs::Entity const e = GetEntity(actor->GetHandle());
  ecs::Entity const island = GetIsland(actor);
  reg.emplace<TagUseDeformableContactSkin>(e);
  reg.emplace<CDeformedContactSkinNodes>(e).positions = {0_r, 0.1_r, 0_r, 0_r, -0.1_r, 0_r};
  real const threshold = StaticCast<real>(GetSleepParamsInternal(_scene).maxRestDisplacement);

  for (bool hasPointCloudCollider : {false, true}) {
    SCOPED_TRACE(hasPointCloudCollider);
    if (hasPointCloudCollider) {
      reg.emplace<CPointCloudColliderParams>(e);
    }
    sleep::WakeUp(reg, island);
    ApplyWakeRequests();
    ASSERT_NO_FATAL_FAILURE(FillRestWindow(island));
    reg.get<CRodPose<TimeStep::Current>>(e).value.displacements[0] += 2_r * threshold;
    sleep::PreStep(reg);
    EXPECT_EQ(hasPointCloudCollider, IsAwake(actor));
  }
}

TEST_F(SceneSleep, FailedDisplacementCheckStartsWindowAtCurrentSolve) {
  constexpr int kWindowSteps = 5;
  _scene->SetSleepParams(
      {.canSleep = true, .minRestSteps = kWindowSteps, .minRestTime = 0.0}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Step();
  auto& reg = GetRegistry();
  ecs::Entity const island = GetIsland(actor);
  ASSERT_NO_FATAL_FAILURE(FillRestWindow(island));

  // Move without waking, as motion slower than the speed threshold would, by far more than the
  // displacement threshold and the rounding noise near the origin.
  auto& root = reg.get<CRootTransform>(GetEntity(actor->GetHandle()));
  PreciseTransformRT moved = root.GetPreciseWorldFromLocal();
  moved.translation[0] += 1e-3;
  root.SetPreciseWorldFromLocal(moved);
  JudgeSolve(island);
  ASSERT_TRUE(IsAwake(actor));

  // The judged solve is the first of the new window.
  for (int step = 2; step <= kWindowSteps; ++step) {
    JudgeSolve(island);
    EXPECT_EQ(step < kWindowSteps, IsAwake(actor)) << "step=" << step;
  }
}

TEST_P(SceneSleepPerType, ThrownUpwardStaysAwakeThroughApexAndFall) {
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/0.5_r);
  SetVelocity(actor, Real3{0_r, 2_r, 0_r});
  // Rises for ~0.2 s, then falls. Stay awake through the apex and part of the fall.
  StepExpectAwake(actor, 40);
  real const height = GetPosition(actor)[1];
  StepExpectAwake(actor, 5);
  EXPECT_LT(GetPosition(actor)[1], height) << "Should be falling by now.";
}

TEST_P(SceneSleepPerType, FullyConstrainedSleeps) {
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  ConstrainInPlace(_scene, actor);
  StepUntilAsleep(actor);
}

TEST_P(SceneSleepPerType, DestroyingGroundWakesActorAndItFalls) {
  Actor const* actor = CreateTestActor(GetParam());
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  real const height = GetPosition(actor)[1];
  _scene->DestroyActor(_ground);
  StepExpectAwake(actor, 20);
  EXPECT_LT(GetPosition(actor)[1], height - 0.1_r);
}

TEST_P(SceneSleepPerType, LoweringGroundWakesActorUntilItSettlesAgain) {
  constexpr real kDrop = 0.1_r;
  Actor const* actor = CreateTestActor(GetParam());
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  real const height = GetPosition(actor)[1];
  _ground->SetRootTransform(TransformRT{Real3{0_r, -kDrop, 0_r}}, test::ExpectOK{});
  StepUntilAsleep(actor);
  EXPECT_NEAR(height - kDrop, GetPosition(actor)[1], 0.01_r);
}

namespace {
// Swinging from a pivot 0.5 m away (rigid), or from one of its nodes (deformables).
class SceneSleepPendulum : public SceneSleepPerType {};
} // namespace

TEST_P(SceneSleepPendulum, SwingingStaysAwake) {
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  if (GetParam() == ActorType::Rigid) {
    RigidPivotPositionConstraintParams params;
    params.actor = actor->GetHandle();
    params.localPosition = Real3{-0.5_r, 0_r, 0_r};
    params.targetPosition = actor->GetRootTransform().TransformPoint(params.localPosition);
    _scene->CreateRigidPivotPositionConstraint(params, test::ExpectOK{});
  } else {
    DeformableNodePositionConstraintParams params;
    params.actor = actor->GetHandle();
    params.nodeIndex = 0;
    params.position = GetRestNodePositionsWorld(actor)[0];
    _scene->CreateDeformableNodePositionConstraint(params, test::ExpectOK{});
  }
  // A few swings. Backward Euler damping takes much longer to stop them.
  StepExpectAwake(actor, 300);
}

INSTANTIATE_TEST_SUITE_P(
    ConstrainableActorTypes,
    SceneSleepPendulum,
    testing::Values(ActorType::Rigid, ActorType::Soft, ActorType::Shell, ActorType::Rod),
    ActorTypeName);

INSTANTIATE_TEST_SUITE_P(
    AllActorTypes,
    SceneSleepPerType,
    testing::ValuesIn(GetAllActorTypes()),
    ActorTypeName);

INSTANTIATE_TEST_SUITE_P(
    RecenteringActorTypes,
    SceneSleepRecentering,
    testing::Values(ActorType::Soft, ActorType::Shell, ActorType::Rod),
    ActorTypeName);

/***************************************************************************************************
  Stacks
*/

namespace {
struct StackParam {
  ActorType bottom = {};
  ActorType top = {};
};

class SceneSleepStack : public SceneSleep, public testing::WithParamInterface<StackParam> {};
} // namespace

TEST_P(SceneSleepStack, SettlesThenSleepsTogether) {
  // Let the bottom actor settle first, then drop the top one just above it.
  Actor const* bottom = CreateTestActor(GetParam().bottom);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(bottom));
  real const bottomTop = bottom->GetAabbWorld(test::ExpectOK{}).GetMax()[1];
  Actor const* top = CreateTestActor(GetParam().top, /*bottomHeight=*/bottomTop + 0.005_r);
  StepUntilAsleep(top);
  EXPECT_EQ(GetIsland(top), GetIsland(bottom));
  EXPECT_GT(GetPosition(top)[1], GetPosition(bottom)[1])
      << "The top actor should rest on the bottom one.";
}

INSTANTIATE_TEST_SUITE_P(
    Pairs,
    SceneSleepStack,
    testing::Values(
        StackParam{ActorType::Rigid, ActorType::Rigid},
        StackParam{ActorType::Rigid, ActorType::Soft},
        StackParam{ActorType::Soft, ActorType::Rigid},
        StackParam{ActorType::Rigid, ActorType::Shell}),
    [](testing::TestParamInfo<StackParam> const& info) {
      return std::string(SReflect::EnumToString(info.param.top)) + "On" +
          SReflect::EnumToString(info.param.bottom);
    });

TEST_F(SceneSleep, ManyIslandsSleepInTheSameStep) {
  _scene->SetGravity(Real3{});
  RigidActorParams params;
  params.shape = CreateCubeShape(0.2_r);
  params.colliderType = ColliderType::Box;
  DynamicArray<Actor const*> actors;
  for (int i = 0; i < 100; ++i) {
    // 1 m apart, so each actor is its own island.
    params.worldFromLocal.SetTranslation(Real3{StaticCast<real>(i), 1_r, 0_r});
    actors.push_back(_scene->CreateRigidActor(params, test::ExpectOK{}));
  }
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actors[0]));
  for (Actor const* actor : actors) {
    EXPECT_FALSE(IsAwake(actor));
  }
}

/***************************************************************************************************
  Sleep parameters
*/

TEST_F(SceneSleep, SleepsAfterMinStepsAtZeroThreshold) {
  SetSleepParamsInternal(
      _scene,
      {.canSleep = true, .maxRestSpeed = 0_r, .minRestSteps = 5, .minRestTime = 0.0},
      test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor const* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  // At rest from the start, so the solver never iterates and every step counts. It sleeps as soon
  // as the minimum step count allows.
  StepUntilAsleep(actor, /*maxSteps=*/6);
}

TEST_F(SceneSleep, DisablingSleepWakesAllIslands) {
  _scene->SetSleepParams(
      {.canSleep = true, .minRestSteps = 2, .minRestTime = 0.0}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor, /*maxSteps=*/3));
  _scene->SetSleepParams({.canSleep = false, .minRestSteps = 2}, test::ExpectOK{});
  StepExpectAwake(actor, 3);
}

/***************************************************************************************************
  Sleep requests
*/

TEST_P(SceneSleepPerType, RequestSleepSleepsInTheNextStep) {
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/0.5_r);
  actor->RequestSleep();
  Real3 const position = GetPosition(actor);
  Step();
  EXPECT_FALSE(IsAwake(actor));
  EXPECT_EQ(position, GetPosition(actor)) << "A sleeping actor should not fall.";
}

TEST_F(SceneSleep, RequestSleepSoftSkinnedActorSleepsInTheNextStep) {
  SoftSkinnedActorParams params;
  params.skeletonParams.joints = {{.name = "", .type = ArticulatedJointType::Free}};
  params.skeletonParams.links = {
      {.name = "",
       .parentLink = -1,
       .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
       .colliderType = ColliderType::None}};
  params.skeletonParams.worldFromRoot.SetTranslation(Real3{0_r, 1_r, 0_r});
  auto& softParams = params.softParams.push_back();
  softParams.shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
  softParams.hasGravity = false;
  Actor* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  actor->RequestSleep();
  Step();
  EXPECT_FALSE(IsAwake(actor));
}

TEST_F(SceneSleep, RequestSleepStackStaysAsleepAfterMerging) {
  // Two touching new actors, whose islands merge in the next step.
  Actor* bottom = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/0_r);
  real const bottomTop = bottom->GetAabbWorld(test::ExpectOK{}).GetMax()[1];
  Actor* top = CreateTestActor(ActorType::Rigid, bottomTop);
  bottom->RequestSleep();
  top->RequestSleep();
  Step(3);
  EXPECT_EQ(GetIsland(top), GetIsland(bottom));
  EXPECT_FALSE(IsAwake(bottom));
}

TEST_F(SceneSleep, RequestSleepNeedsEveryActorOfTheIsland) {
  Actor* bottom = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(bottom));
  real const bottomTop = bottom->GetAabbWorld(test::ExpectOK{}).GetMax()[1];
  Actor* top = CreateTestActor(ActorType::Rigid, bottomTop);
  top->RequestSleep();
  Step();
  EXPECT_EQ(GetIsland(top), GetIsland(bottom));
  EXPECT_TRUE(IsAwake(top)) << "The existing actor did not request sleep.";
  bottom->RequestSleep();
  Step();
  EXPECT_TRUE(IsAwake(top)) << "Requests last only until the next step.";
}

TEST_F(SceneSleep, RequestSleepFreezesAMovingActor) {
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Step(3);
  actor->RequestSleep();
  Step();
  EXPECT_FALSE(IsAwake(actor));
  EXPECT_EQ(Real3{}, actor->GetLinearVelocity(test::ExpectOK{}));
  Real3 const frozen = GetPosition(actor);
  Step(3);
  EXPECT_EQ(frozen, GetPosition(actor));

  sleep::WakeUp(GetRegistry(), GetIsland(actor));
  Step();
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_LT(GetPosition(actor)[1], frozen[1]);
}

TEST_F(SceneSleep, RequestSleepWokenActorDoesNotResumeMotionFromBeforeSleep) {
  // Multistep integrators extrapolate from earlier steps, which predate the sleep.
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BDF2);
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  actor->SetVelocity(Real3{0_r, 1_r, 0_r}, Real3{}, test::ExpectOK{});
  Step(3);
  actor->RequestSleep();
  Step(2);
  sleep::WakeUp(GetRegistry(), GetIsland(actor));
  Step();
  EXPECT_NEAR(0_r, Norm(actor->GetLinearVelocity(test::ExpectOK{})), 1e-3_r);
}

TEST_F(SceneSleep, RequestSleepWinsOverChangesBeforeTheStep) {
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/0.5_r);
  Step();
  actor->SetVelocity(Real3{}, Real3{}, test::ExpectOK{});
  actor->RequestSleep();
  actor->SetRootTransform(actor->GetRootTransform(), test::ExpectOK{});
  _scene->SetGravity(Real3{0_r, -10_r, 0_r}); // Wakes all islands
  Step();
  EXPECT_FALSE(IsAwake(actor));
}

TEST_F(SceneSleep, RequestSleepAfterMovingFindsContactInUpdateQueries) {
  _scene->SetGravity(Real3{});
  Actor* other = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/5_r);
  actor->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
  other->RequestSleep();
  actor->RequestSleep();
  Step();
  ASSERT_FALSE(IsAwake(other) || IsAwake(actor));
  ASSERT_NE(GetIsland(other), GetIsland(actor));

  // Move the sleeping cube just into the top of the other one, which doesn't request sleep again.
  TransformRT const moved{Real3{-0.1_r, 1.199_r, -0.1_r}};
  actor->SetRootTransform(moved, test::ExpectOK{});
  actor->RequestSleep();
  _scene->UpdateQueries(test::ExpectOK{});
  EXPECT_FALSE(actor->GetContactPointsWorld(test::ExpectOK{}).empty());

  // The step merges their islands, so both wake and separate.
  Step();
  EXPECT_TRUE(IsAwake(other));
  EXPECT_GT(actor->GetRootTransform().GetTranslation()[1], moved.GetTranslation()[1]);
}

TEST_F(SceneSleep, RequestSleepIgnoredWhenIslandsCannotSleep) {
  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/0.5_r);
  actor->RequestSleep();
  Step();
  _scene->SetSleepParams({.canSleep = true}, test::ExpectOK{});
  Step();
  EXPECT_TRUE(IsAwake(actor)) << "Requests last only until the next step.";
}

TEST_F(SceneSleep, RequestSleepIgnoredInAQuasistaticStep) {
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  actor->RequestSleep();
  _scene->Step(std::numeric_limits<double>::infinity());
  EXPECT_TRUE(IsAwake(actor)) << "A quasistatic step solves every island.";
}

TEST_F(SceneSleep, RequestSleepIsCaptured) {
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/0.5_r);
  StateHandle const withoutRequest = _scene->CaptureState(test::ExpectOK{});
  actor->RequestSleep();
  StateHandle const withRequest = _scene->CaptureState(test::ExpectOK{});
  Step();
  EXPECT_FALSE(IsAwake(actor));

  _scene->RestoreState(withRequest, /*releaseImmediately=*/true, test::ExpectOK{});
  Step();
  EXPECT_FALSE(IsAwake(actor)) << "Restoring a state restores its pending request.";

  actor->RequestSleep();
  _scene->RestoreState(withoutRequest, /*releaseImmediately=*/true, test::ExpectOK{});
  Step();
  EXPECT_TRUE(IsAwake(actor)) << "Restoring a state removes requests made since.";
}

class SceneSleepRequestOnAsleepIsland : public SceneSleep,
                                        public testing::WithParamInterface<bool> {};

TEST_P(SceneSleepRequestOnAsleepIsland, KeepsItAsleepDespiteEarlierWakes) {
  bool const captureBeforeStep = GetParam();
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  actor->RequestSleep();
  Step();
  ASSERT_FALSE(IsAwake(actor));
  Real3 const velocity{0_r, 1_r, 0_r};
  actor->SetVelocity(velocity, Real3{}, test::ExpectOK{});
  actor->RequestSleep();
  actor->SetRootTransform(actor->GetRootTransform(), test::ExpectOK{});
  if (captureBeforeStep) {
    // Capturing and restoring change neither the state nor the outcome.
    _scene->RestoreState(
        _scene->CaptureState(test::ExpectOK{}), /*releaseImmediately=*/true, test::ExpectOK{});
    EXPECT_EQ(velocity, actor->GetLinearVelocity(test::ExpectOK{}));
  }
  Real3 const position = GetPosition(actor);
  Step();
  EXPECT_FALSE(IsAwake(actor));
  EXPECT_EQ(position, GetPosition(actor));
  EXPECT_EQ(Real3{}, actor->GetLinearVelocity(test::ExpectOK{}));
}

TEST_P(SceneSleepRequestOnAsleepIsland, KeepsMovedActorInPlaceWhenAMergeWakesIt) {
  bool const captureBeforeStep = GetParam();
  _scene->SetGravity(Real3{});
  Actor const* awakeActor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/5_r);
  actor->RequestSleep();
  Step();
  ASSERT_FALSE(IsAwake(actor));
  ASSERT_TRUE(IsAwake(awakeActor));

  // The next step merges the islands only after it has shifted the states of awake actors.
  _scene->SetForceSingleIsland(true);
  TransformRT const moved{Real3{-0.1_r, 1.23_r, -0.1_r}};
  actor->SetRootTransform(moved, test::ExpectOK{});
  actor->RequestSleep();
  if (captureBeforeStep) {
    _scene->ReleaseState(_scene->CaptureState(test::ExpectOK{}));
  }
  Step();
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_NEAR(moved.GetTranslation()[1], actor->GetRootTransform().GetTranslation()[1], 1e-3_r);
}

INSTANTIATE_TEST_SUITE_P(
    CaptureBeforeStep,
    SceneSleepRequestOnAsleepIsland,
    testing::Bool(),
    [](auto const& info) { return info.param ? "Capture" : "NoCapture"; });

class SceneSleepCapturedState : public SceneSleep, public testing::WithParamInterface<bool> {};

// Moving sleeping actor B next to sleeping actor A wakes B's island, and waking A's island then
// lets the step merge them. A capture between the wakes applies B's wake early, which must change
// neither a capture that applies A's wake nor the state after the step.
TEST_P(SceneSleepCapturedState, DoesNotDependOnCaptureBetweenWakes) {
  bool const stepBeforeCapture = GetParam();
  _scene->SetGravity(Real3{});
  Actor* a = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Actor* b = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/5_r);
  a->RequestSleep();
  b->RequestSleep();
  Step();
  ASSERT_FALSE(IsAwake(a) || IsAwake(b));
  ASSERT_NE(GetIsland(a), GetIsland(b));

  StateHandle const asleep = _scene->CaptureState(test::ExpectOK{});

  auto const wakeAndCapture = [&](bool captureBetweenWakes) {
    b->SetRootTransform(TransformRT{Real3{-0.1_r, 1.23_r, -0.1_r}}, test::ExpectOK{});
    if (captureBetweenWakes) {
      _scene->ReleaseState(_scene->CaptureState(test::ExpectOK{}));
    }
    sleep::WakeUp(GetRegistry(), GetIsland(a));
    if (stepBeforeCapture) {
      Step();
    }
    return _scene->CaptureState(test::ExpectOK{});
  };

  StateHandle const direct = wakeAndCapture(/*captureBetweenWakes=*/false);
  _scene->RestoreState(asleep, /*releaseImmediately=*/true, test::ExpectOK{});
  StateHandle const withCapture = wakeAndCapture(/*captureBetweenWakes=*/true);
  EXPECT_TRUE(_scene->IsEqualState(direct, withCapture));
}

INSTANTIATE_TEST_SUITE_P(
    StepBeforeCapture,
    SceneSleepCapturedState,
    testing::Bool(),
    [](auto const& info) { return info.param ? "Step" : "NoStep"; });

TEST_F(SceneSleep, RequestSleepWinsOverNearbyStaticChanges) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  // Wakes the actor without a request: see AddingStaticActorNearbyWakesActor.
  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  CreateStaticBox(Real3{aabb.GetMax()[0] + 0.001_r, 0_r, aabb.GetMin()[2]}, aabb.GetSize()[0]);
  actor->RequestSleep();
  Step();
  EXPECT_FALSE(IsAwake(actor));
}

TEST_F(SceneSleep, RequestSleepStopsArticulatedLinks) {
  Actor* actor = CreateTestActor(ActorType::Articulated, /*bottomHeight=*/1_r);
  Step(3);
  actor->RequestSleep();
  Step();
  ASSERT_FALSE(IsAwake(actor));
  // Contact skins and gradients read the links' velocities from this copy.
  auto const& linkVels = GetRegistry().get<CArticulatedLinkVels>(GetEntity(actor->GetHandle()));
  for (auto const& linkVel : linkVels) {
    ColumnVector<real, RigidBodyVel::kRawSize> raw;
    linkVel.ToRawValues(raw);
    for (int i = 0; i < RigidBodyVel::kRawSize; ++i) {
      EXPECT_EQ(0_r, raw[i]);
    }
  }
}

TEST_F(SceneSleep, RequestSleepAfterSetDisplacementsReportsZeroVelocity) {
  Actor* actor = CreateTestActor(ActorType::Soft, /*bottomHeight=*/0.5_r);
  Step(2);
  DynamicArray<real> displacements;
  displacements.assign(
      actor->GetDisplacements(test::ExpectOK{}).begin(),
      actor->GetDisplacements(test::ExpectOK{}).end());
  for (int i = 0; i < isize(displacements); i += 3) {
    displacements[i] += 0.1_r;
  }
  actor->SetDisplacements(MakeConstSpan(displacements), test::ExpectOK{});
  actor->RequestSleep();
  Step(2);
  ASSERT_FALSE(IsAwake(actor));
  EXPECT_EQ(Real3{}, actor->GetLinearVelocity(test::ExpectOK{}));
}

/***************************************************************************************************
  Actors that cannot sleep
*/

TEST_P(SceneSleepPerType, ActorThatCannotSleepKeepsItsIslandAwake) {
  Actor* actor = CreateTestActor(GetParam());
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  actor->SetCanSleep(true);
  Step();
  EXPECT_FALSE(IsAwake(actor)) << "Allowing sleep, the default, should not wake the island.";
  ASSERT_NO_FATAL_FAILURE(ExpectAwakeWhileCannotSleep(actor, actor));
}

TEST_F(SceneSleep, ActorThatCannotSleepKeepsOnlyItsIslandAwake) {
  Actor* bottom = CreateTestActor(ActorType::Rigid);
  real const bottomTop = bottom->GetAabbWorld(test::ExpectOK{}).GetMax()[1];
  Actor* top = CreateTestActor(ActorType::Rigid, bottomTop);
  Actor* distant = CreateTestActor(ActorType::Rigid);
  distant->SetRootTransform(
      TransformRT{distant->GetRootTransform().GetTranslation() + Real3{2_r, 0_r, 0_r}},
      test::ExpectOK{});
  top->SetCanSleep(false);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(distant));
  ASSERT_EQ(GetIsland(top), GetIsland(bottom));
  // The stack would fall asleep within this many steps if both actors could sleep.
  ASSERT_NO_FATAL_FAILURE(StepExpectAwake(bottom, kMaxStepsToSleep));

  bottom->SetCanSleep(false);
  Step();
  EXPECT_FALSE(IsAwake(distant)) << "Disallowing sleep should wake only the actor's island.";
}

TEST_F(SceneSleep, ActorThatCannotSleepWinsOverRequestSleep) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  actor->RequestSleep();
  actor->SetCanSleep(false);
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, StaticActorThatCannotSleepWakesNothing) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  _ground->SetCanSleep(false);
  Step();
  EXPECT_FALSE(IsAwake(actor)) << "A static actor outside articulations is in no island.";
}

TEST_F(SceneSleep, StaticLinkThatCannotSleepKeepsItsArticulationAwake) {
  _scene->SetGravity(Real3{});
  ArticulatedActorParams params;
  params.worldFromRoot.SetTranslation(Real3{0_r, 1_r, 0_r});
  params.joints = {
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = Real3{0_r, 0_r, 1_r}}};
  params.links = {
      {.parentLink = -1},
      {.parentLink = 0, .shape = CreateCubeShape(0.1_r), .colliderType = ColliderType::Box}};
  Actor* articulation = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  auto const links = articulation->GetNestedLinkActors(test::ExpectOK{});
  Actor* base = _scene->GetActor(links[0]);
  ASSERT_TRUE(base->IsStatic());
  ASSERT_NO_FATAL_FAILURE(ExpectAwakeWhileCannotSleep(base, _scene->GetActor(links[1])));
}

TEST_F(SceneSleep, NestedSoftActorThatCannotSleepKeepsItsSoftSkinnedActorAwake) {
  _scene->SetGravity(Real3{});
  SoftSkinnedActorParams params;
  params.skeletonParams.joints = {{.type = ArticulatedJointType::Free}};
  params.skeletonParams.links = {
      {.parentLink = -1,
       .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
       .colliderType = ColliderType::None}};
  params.skeletonParams.worldFromRoot.SetTranslation(Real3{0_r, 1_r, 0_r});
  params.softParams.push_back().shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
  Actor* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  // Before the first step, which moves the soft actor into the soft skinned actor's island.
  Actor* soft = _scene->GetActor(actor->GetNestedSoftActors(test::ExpectOK{})[0]);
  ASSERT_NO_FATAL_FAILURE(ExpectAwakeWhileCannotSleep(soft, actor));
}

TEST_F(SceneSleep, RestoreStateWakesIslandOfActorThatCannotSleep) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  StateHandle const asleep = _scene->CaptureState(test::ExpectOK{});
  actor->SetCanSleep(false);
  _scene->RestoreState(asleep, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_FALSE(actor->CanSleep()) << "Restoring a state should keep the configuration.";
  EXPECT_TRUE(IsAwake(actor));
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, RestoreStateRestartsRestWindowOfActorThatCannotSleep) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  sleep::WakeUp(GetRegistry(), GetIsland(actor));
  ApplyWakeRequests();
  ASSERT_NO_FATAL_FAILURE(FillRestWindow(GetIsland(actor)));
  StateHandle const almostAsleep = _scene->CaptureState(test::ExpectOK{});
  actor->SetCanSleep(false);
  _scene->RestoreState(almostAsleep, /*releaseImmediately=*/true, test::ExpectOK{});
  actor->SetCanSleep(true);
  Step();
  EXPECT_TRUE(IsAwake(actor)) << "Once it can sleep again, the island needs a full rest window.";
}

/***************************************************************************************************
  Waking up
*/

TEST_F(SceneSleep, FallingActorWakesSleepingActor) {
  Actor const* bottom = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(bottom));
  Actor const* top = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/0.5_r);
  // Islands merge when the falling actor gets close.
  StepExpectAwake(bottom, 1);
  EXPECT_EQ(GetIsland(top), GetIsland(bottom));
  StepUntilAsleep(bottom);
}

// An actor that could touch a sleeping actor wakes the sleeping actor's island before the islands
// are updated. The woken actors' step bounds then account for the time step, and can wake more
// islands in the same step.
TEST_F(SceneSleep, BroadphaseWakesSleepingIslandsInCascade) {
  _scene->SetGravity(Real3{});
  constexpr real kSize = 1_r; // [m]
  RigidActorParams params;
  params.shape = CreateCubeShape(kSize);
  params.colliderType = ColliderType::Box;
  auto const createBoxAt = [&](real x) {
    params.worldFromLocal.SetTranslation(Real3{x, 1_r, 0_r});
    return _scene->CreateRigidActor(params, test::ExpectOK{});
  };
  // Gaps of 0.2 m and 0.5 m are too wide for the step bounds to overlap at kDt, so each actor is
  // its own island. At kLargeDt, awake actors' step bounds grow by 400 m/s^2 * kLargeDt^2 = 1 m.
  constexpr double kLargeDt = 0.05;
  Actor* mover = createBoxAt(-kSize - 0.2_r);
  Actor* nearActor = createBoxAt(0_r);
  Actor* farActor = createBoxAt(kSize + 0.5_r);
  // The mover moves slowly enough not to approach, but too fast to sleep.
  SetVelocity(mover, Real3{0_r, 0_r, 1e-3_r});
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(nearActor));
  ASSERT_FALSE(IsAwake(farActor));
  ASSERT_TRUE(IsAwake(mover));
  ASSERT_NE(GetIsland(mover), GetIsland(nearActor));
  ASSERT_NE(GetIsland(nearActor), GetIsland(farActor));

  // The mover's step bounds reach the near actor but not the far one, which only the near actor's
  // step bounds reach once it is awake.
  _scene->Step(kLargeDt);
  EXPECT_TRUE(IsAwake(nearActor));
  EXPECT_TRUE(IsAwake(farActor));
  EXPECT_EQ(GetIsland(mover), GetIsland(nearActor));
  EXPECT_EQ(GetIsland(mover), GetIsland(farActor));
}

// Forcing a single island moves every island into the global island after the broadphase, waking
// the sleeping ones, even a lone one. They wake before the broadphase, so that their first solve
// has their conservative potential colliders.
TEST_F(SceneSleep, ForcingSingleIslandWakesBeforeBroadphase) {
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  _scene->SetForceSingleIsland(true);
  Step();
  EXPECT_TRUE(IsAwake(actor));
  auto const& colliders = GetRegistry().get<CConservativePotentialColliders</*kIsSync*/ false>>(
      GetEntity(actor->GetHandle()));
  EXPECT_TRUE(Contains(colliders, GetEntity(_ground->GetHandle())));
}

// An actor added to a sleeping global island wakes it before the broadphase.
TEST_F(SceneSleep, ActorJoiningSleepingGlobalIslandWakesItBeforeBroadphase) {
  _scene->SetForceSingleIsland(true);
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  CreateTestActor(ActorType::Rigid, /*bottomHeight=*/5_r);
  Step();
  EXPECT_TRUE(IsAwake(actor));
  auto const& colliders = GetRegistry().get<CConservativePotentialColliders</*kIsSync*/ false>>(
      GetEntity(actor->GetHandle()));
  EXPECT_TRUE(Contains(colliders, GetEntity(_ground->GetHandle())));
}

// A pending WakeAll wakes the islands before the broadphase, so an island it wakes can split in the
// same step, here once contact between its two actors is disabled.
TEST_F(SceneSleep, WakeAllLetsWokenIslandsSplitInSameStep) {
  Actor* bottom = CreateTestActor(ActorType::Rigid);
  Actor* top = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/0.22_r);
  bottom->SetContactLayer("Bottom");
  top->SetContactLayer("Top");
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(top));
  ASSERT_EQ(GetIsland(top), GetIsland(bottom));
  _scene->EnableLayerContactSymmetric("Bottom", "Top", false, test::ExpectOK{});
  ASSERT_TRUE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
  Step();
  EXPECT_TRUE(IsAwake(top));
  EXPECT_TRUE(IsAwake(bottom));
  EXPECT_NE(GetIsland(top), GetIsland(bottom));
}

// Point-cloud colliders pair outside the sweep, and wake sleeping point-cloud colliders that an
// awake one could touch in the same way.
TEST_F(SceneSleep, BroadphaseWakesSleepingPointCloudColliders) {
  _scene->SetGravity(Real3{});
  auto const createShellAt = [&](real x) {
    Actor* shell = CreateTestActor(ActorType::Shell);
    shell->SetRootTransform(TransformRT{Real3{x, 1_r, 0_r}}, test::ExpectOK{});
    return shell;
  };
  Actor* nearShell = createShellAt(0_r);
  Actor* farShell = createShellAt(2_r);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(nearShell));
  ASSERT_FALSE(IsAwake(farShell));

  // The shells are 0.16 m wide. A new actor's first step bounds are relaxed by three times its
  // size, which reaches the near shell but not the far one.
  Actor* newShell = createShellAt(0.4_r);
  // The broadphase wakes the near shell, before the islands merge.
  auto& reg = GetRegistry();
  int numUpdates = 0;
  island::SetTestCallback_PreIslandUpdate(reg, [&] {
    ++numUpdates;
    EXPECT_TRUE(reg.all_of<TagActorIsAwake>(GetEntity(nearShell->GetHandle())));
  });
  MOCHI_DEFER(island::SetTestCallback_PreIslandUpdate(reg, {}));
  Step();
  EXPECT_EQ(1, numUpdates);
  EXPECT_TRUE(IsAwake(nearShell));
  EXPECT_EQ(GetIsland(newShell), GetIsland(nearShell));
  auto const& colliders =
      reg.get<CConservativePotentialColliders</*kIsSync*/ true>>(GetEntity(newShell->GetHandle()));
  EXPECT_TRUE(Contains(colliders, GetEntity(nearShell->GetHandle())));
  EXPECT_FALSE(IsAwake(farShell));
}

TEST_F(SceneSleep, DestroyingSupportWakesStack) {
  Actor* bottom = CreateTestActor(ActorType::Rigid);
  Aabb const support = bottom->GetAabbWorld(test::ExpectOK{});
  Actor const* top =
      CreateTestActor(ActorType::Rigid, /*bottomHeight=*/support.GetMax()[1] + 0.01_r);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(top));
  ASSERT_EQ(GetIsland(top), GetIsland(bottom));
  real const heightBefore = GetPosition(top)[1];
  _scene->DestroyActor(bottom);
  StepUntilAsleep(top);
  EXPECT_LT(GetPosition(top)[1], heightBefore - 0.5_r * support.GetSize()[1])
      << "The top actor should fall onto the ground.";
}

TEST_F(SceneSleep, RegisteringQueryWakesIsland) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  auto const query = actor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  StepUntilAsleep(actor);
  real const weight = actor->GetMass(test::ExpectOK{}) * Norm(_scene->GetGravity());
  EXPECT_NEAR(weight, actor->GetContactForceWorld(test::ExpectOK{})[1], 0.01_r * weight);
  actor->CancelQuery(query);
}

/***************************************************************************************************
  Scene statistics
*/

TEST_F(SceneSleep, SolverStatsIgnoreSleepingIslands) {
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  Step();
  auto const stats = _scene->GetSolverStats();
  EXPECT_EQ(0, stats.maxNonLinearIters);
  EXPECT_EQ(0.0, stats.residualNorm);
  EXPECT_EQ(ConvergenceStatus::None, stats.convergenceStatus);
}

TEST_F(SceneSleep, SolverStatsAggregateAwakeIslands) {
  Actor const* sleeping = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(sleeping));
  Actor const* falling = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/2_r);
  Step();
  ASSERT_FALSE(IsAwake(sleeping));
  ASSERT_NE(GetIsland(sleeping), GetIsland(falling));
  EXPECT_NE(ConvergenceStatus::None, falling->GetConvergenceStatus());
  EXPECT_EQ(falling->GetConvergenceStatus(), _scene->GetSolverStats().convergenceStatus);
}

/***************************************************************************************************
  Wake-up conditions

  Each case calls the public API while the actor's island is asleep, and expects the call to wake
  the island. Then the case repeats the same call on the sleeping island, and expects a wake-up only
  if OnRepeat says so. Setters that ignore unchanged values should not wake the island again. To
  cover a new wake-up condition, add a case to GetWakeCases(). A case's apply must make the same
  call each time it runs, so use fixed values rather than values relative to the current state.
*/

namespace {
// Whether repeating a case's call with the same arguments wakes the island again.
enum class OnRepeat {
  WakeUp,
  NoWake, // The value is unchanged, so there is nothing to wake for.
  NotRepeatable, // The call cannot be repeated (e.g. removing something that no longer exists).
};

struct WakeContext {
  Scene* scene = nullptr;
  Actor* actor = nullptr;
  Actor* ground = nullptr;
  Constraint* constraint = nullptr; // Created by WakeCase::setup, if needed
};

struct WakeCase {
  std::string name;
  DynamicArray<ActorType> types; // Actor types the case applies to
  OnRepeat onRepeat;
  std::function<void(WakeContext&)> apply;
  std::function<void(WakeContext&)> setup = {}; // Runs before the actor first settles
};

struct WakeTestParam {
  WakeCase const* wakeCase = nullptr;
  ActorType actorType = {};
};

class SceneSleepWake : public SceneSleep, public testing::WithParamInterface<WakeTestParam> {};
} // namespace

// Holds a rigid actor in place at its center of mass.
static void CreatePivotAtCenterOfMass(WakeContext& ctx) {
  RigidPivotPositionConstraintParams params;
  params.actor = ctx.actor->GetHandle();
  params.localPosition = ctx.actor->GetRigidCenterOfMassLocal(test::ExpectOK{});
  params.targetPosition = ctx.actor->GetRootTransform().TransformPoint(params.localPosition);
  ctx.constraint = ctx.scene->CreateRigidPivotPositionConstraint(params, test::ExpectOK{});
}

static void CreateRotationConstraint(WakeContext& ctx) {
  RigidPivotRotationConstraintParams params;
  params.actor = ctx.actor->GetHandle();
  ctx.constraint = ctx.scene->CreateRigidPivotRotationConstraint(params, test::ExpectOK{});
}

// Holds a rigid actor in place with a transform target, which has a position and a rotation.
static void CreatePivotToRigidTarget(WakeContext& ctx) {
  RigidPivotToRigidTargetConstraintParams params;
  params.actor = ctx.actor->GetHandle();
  params.targetTransform = ctx.actor->GetCenterOfMassTransform(test::ExpectOK{});
  ctx.constraint = ctx.scene->CreateRigidPivotToRigidTargetConstraint(params, test::ExpectOK{});
}

static void CreateSingleDofTargetConstraint(WakeContext& ctx) {
  ArticulatedSingleDofTargetConstraintParams params;
  params.actor = ctx.actor->GetHandle();
  ctx.constraint = ctx.scene->CreateArticulatedSingleDofTargetConstraint(params, test::ExpectOK{});
}

static void AddPoseController(WakeContext& ctx) {
  ctx.actor->AddArticulatedPoseController(PoseControllerParams{}, test::ExpectOK{});
}

static void SetZeroExternalForce(WakeContext& ctx) {
  int const dof = 0;
  real const force = 0_r;
  ctx.actor->SetExternalForcesOnDofs(Span{&dof, 1}, Span{&force, 1}, test::ExpectOK{});
}

static void SetPairFrictionOverride(WakeContext& ctx) {
  ContactPairParamsOverride const params{.coulombFrictionCoefficient = 0.25_r};
  ctx.scene->SetContactPairParamsOverride(
      ctx.actor->GetHandle(), ctx.ground->GetHandle(), params, test::ExpectOK{});
}

// Zeros except for one entry.
static DynamicArray<real> MakeUnitArray(int size, int index, real value) {
  DynamicArray<real> values(size, 0_r);
  values[index] = value;
  return values;
}

static DynamicArray<WakeCase> const& GetWakeCases() {
  DynamicArray<ActorType> const kAll = GetAllActorTypes();
  DynamicArray<ActorType> const kRigidOnly = {ActorType::Rigid};
  DynamicArray<ActorType> const kRigidAndSoft = {ActorType::Rigid, ActorType::Soft};
  DynamicArray<ActorType> const kDeformables = {ActorType::Soft, ActorType::Shell, ActorType::Rod};
  DynamicArray<ActorType> const kArticulatedOnly = {ActorType::Articulated};
  DynamicArray<ActorType> const kWithContactParams = {
      ActorType::Rigid, ActorType::Soft, ActorType::Shell, ActorType::Rod};
  DynamicArray<ActorType> const kWithExternalForces = {
      ActorType::Rigid, ActorType::Shell, ActorType::Rod, ActorType::Articulated};
  DynamicArray<ActorType> const kWithBoundaryConditions = {
      ActorType::Rigid, ActorType::Soft, ActorType::Shell, ActorType::Articulated};
  static DynamicArray<WakeCase> const cases = {
      // Actor state
      {"SetRootTransform",
       kAll,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.actor->SetRootTransform(TransformRT{Real3{0_r, 1_r, 0_r}}, test::ExpectOK{});
       }},
      {"SetCenterOfMassTransform",
       kRigidOnly,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.actor->SetCenterOfMassTransform(TransformRT{Real3{0_r, 1_r, 0_r}}, test::ExpectOK{});
       }},
      {"SetVelocity",
       kRigidAndSoft,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.actor->SetVelocity(Real3{0_r, 0.01_r, 0_r}, Real3{}, test::ExpectOK{});
       }},
      {"SetNodeVelocitiesLocal",
       kDeformables,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         auto const velocities = MakeUnitArray(c.actor->GetNumDofs(), 1, 0.01_r);
         c.actor->SetNodeVelocitiesLocal(MakeConstSpan(velocities), test::ExpectOK{});
       }},
      {"SetDisplacements",
       {ActorType::Soft, ActorType::Shell},
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         int const size = isize(c.actor->GetDisplacements(test::ExpectOK{}));
         auto const displacements = MakeUnitArray(size, 1, 0.001_r);
         c.actor->SetDisplacements(MakeConstSpan(displacements), test::ExpectOK{});
       }},
      {"SetRodPose",
       {ActorType::Rod},
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         // Translating every node by the same y offset keeps the frame axes valid.
         auto pose = test::GetRodPose(*c.actor);
         for (int i = 1; i < isize(pose.displacements); i += kSpaceDim3) {
           pose.displacements[i] += 0.001_r;
         }
         c.actor->SetRodPose(pose.displacements, pose.elementFrameAxes, test::ExpectOK{});
       }},
      {"SetNodePositionsLocal",
       {ActorType::Soft},
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         MeshDataView const mesh = c.actor->GetMesh();
         DynamicArray<real> positions;
         positions.assign(mesh.coordinates.begin(), mesh.coordinates.end());
         positions[1] += 0.001_r;
         c.actor->SetNodePositionsLocal(MakeConstSpan(positions), test::ExpectOK{});
       }},
      {"SetZeroDisplacementsAndVelocities",
       kDeformables,
       OnRepeat::WakeUp,
       [](WakeContext& c) { c.actor->SetZeroDisplacementsAndVelocities(test::ExpectOK{}); }},
      {"SetArticulatedPoseFromJoints",
       kArticulatedOnly,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         auto const pose = MakeUnitArray(c.actor->GetNumDofs(), 1, 0.1_r);
         c.actor->SetArticulatedPoseFromJoints(MakeConstSpan(pose), test::ExpectOK{});
       }},
      {"SetArticulatedJointVelocities",
       kArticulatedOnly,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         auto const velocities = MakeUnitArray(c.actor->GetNumDofs(), 1, 0.01_r);
         c.actor->SetArticulatedJointVelocities(MakeConstSpan(velocities), test::ExpectOK{});
       }},
      // Actor properties
      {"SetCanSleep",
       kAll,
       OnRepeat::WakeUp,
       // An actor that cannot sleep keeps its island awake, so allow sleep again before repeating.
       [](WakeContext& c) {
         c.actor->SetCanSleep(false);
         c.actor->SetCanSleep(true);
       }},
      {"SetDensity",
       kRigidAndSoft,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.actor->SetDensity(1500_r, test::ExpectOK{}); }},
      {"SetInertiaProperties",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         c.actor->SetInertiaProperties(
             10_r,
             c.actor->GetRigidCenterOfMassLocal(test::ExpectOK{}),
             c.actor->GetRigidMomentOfInertiaLocal(test::ExpectOK{}),
             test::ExpectOK{});
       }},
      {"SetSoftMaterialParams",
       {ActorType::Soft},
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         auto params = c.actor->GetSoftMaterialParams(test::ExpectOK{});
         params.density = 1500_r;
         c.actor->SetSoftMaterialParams(params, test::ExpectOK{});
       }},
      {"SetRecenteringParams",
       kDeformables,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto params = c.actor->GetRecenteringParams();
         params.translationEpsilon = 0.01_r;
         c.actor->SetRecenteringParams(params, test::ExpectOK{});
       }},
      {"SetContactParams",
       kWithContactParams,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto params = c.actor->GetContactParams(test::ExpectOK{});
         params.coulombFrictionCoefficient = 0.25_r;
         c.actor->SetContactParams(params, test::ExpectOK{});
       }},
      {.name = "SetContactParams_PreferElastoPlasticFriction",
       .types = kWithContactParams,
       .onRepeat = OnRepeat::NoWake,
       .apply =
           [](WakeContext& c) {
             auto params = c.actor->GetContactParams(test::ExpectOK{});
             params.preferElastoPlasticFriction = false;
             c.actor->SetContactParams(params, test::ExpectOK{});
           }},
      {.name = "SetContactParams_CollidingPadding",
       .types = kWithContactParams,
       .onRepeat = OnRepeat::NoWake,
       .apply =
           [](WakeContext& c) {
             auto params = c.actor->GetContactParams(test::ExpectOK{});
             params.collidingPenaltyThresholdPadding = 0.01_r;
             c.actor->SetContactParams(params, test::ExpectOK{});
           }},
      {"SetContactLayer",
       kWithContactParams,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.actor->SetContactLayer("WakeTestLayer"); }},
      {"SetArticulatedJointFrictionParams",
       kArticulatedOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto const current = c.actor->GetArticulatedJointFrictionParams(test::ExpectOK{});
         DynamicArray<ArticulatedJointFrictionParams> friction;
         friction.assign(current.begin(), current.end());
         friction.back().viscous = 0.05_r; // The root joint may be free, which has no friction
         c.actor->SetArticulatedJointFrictionParams(MakeConstSpan(friction), test::ExpectOK{});
       }},
      {"SetArticulatedJointInertiaParams",
       kArticulatedOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto const current = c.actor->GetArticulatedJointInertiaParams(test::ExpectOK{});
         DynamicArray<real> inertia;
         inertia.assign(current.begin(), current.end());
         inertia.back() = 0.05_r; // The root joint may be free, which has no joint inertia
         c.actor->SetArticulatedJointInertiaParams(MakeConstSpan(inertia), test::ExpectOK{});
       }},
      {"EnableNewtonEulerInertia",
       {ActorType::Rigid, ActorType::Articulated},
       OnRepeat::WakeUp,
       [](WakeContext& c) { EnableNewtonEulerInertia(c.actor, true, test::ExpectOK{}); }},
      {"SetActorPreconditionerType",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         SetActorPreconditionerType(c.actor, PreconditionerType::Jacobi, test::ExpectOK{});
       }},
      // Forces, boundary conditions and queries
      {"SetExternalForcesOnDofs", kWithExternalForces, OnRepeat::WakeUp, SetZeroExternalForce},
      {"ClearExternalForces",
       kWithExternalForces,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.actor->ClearExternalForces(); },
       SetZeroExternalForce},
      {"AddBoundaryConditionDofsWorld",
       kRigidOnly,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         // The first 3 DoFs of a rigid actor are its center of mass in world space.
         DynamicArray<int> const dofs = {0, 1, 2};
         auto const values = GetAllDofValues(c.actor);
         c.actor->AddBoundaryConditionDofsWorld(
             MakeConstSpan(dofs), Span{values.data(), 3}, test::ExpectOK{});
       }},
      {"AddBoundaryConditionNodesWorld",
       {ActorType::Soft, ActorType::Shell},
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         DynamicArray<int> const nodes = {0};
         DynamicArray<Real3> const positions = {SceneSleep::GetRestNodePositionsWorld(c.actor)[0]};
         c.actor->AddBoundaryConditionNodesWorld(
             MakeConstSpan(nodes), Flatten(MakeConstSpan(positions)), test::ExpectOK{});
       }},
      {"ClearBoundaryConditions",
       kWithBoundaryConditions,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.actor->ClearBoundaryConditions(); },
       [](WakeContext& c) { SceneSleep::ConstrainInPlace(c.scene, c.actor); }},
      {"RegisterQuery",
       kRigidAndSoft,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.actor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
       }},
      {"RegisterQueryAndCompute_SurfaceNodePositions",
       kRigidOnly,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.actor->RegisterQueryAndCompute(QueryType::SurfaceNodePositions, test::ExpectOK{});
       }},
      {"RegisterQueryAndCompute_NodePositions",
       {ActorType::Soft},
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.actor->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
       }},
      // Pose controllers
      {"AddArticulatedPoseController",
       kArticulatedOnly,
       OnRepeat::NotRepeatable,
       AddPoseController},
      {"SetArticulatedTargetPose",
       kArticulatedOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto const pose = MakeUnitArray(c.actor->GetNumDofs(), 1, 0.1_r);
         c.actor->SetArticulatedTargetPose(MakeConstSpan(pose), test::ExpectOK{});
       },
       AddPoseController},
      {"SetArticulatedTargetLinkTransforms",
       kArticulatedOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto const numLinks = c.actor->GetNestedLinkActors(test::ExpectOK{}).size();
         DynamicArray<TransformRT> const targets(numLinks, TransformRT{Real3{0_r, 1_r, 0_r}});
         c.actor->SetArticulatedTargetLinkTransforms(MakeConstSpan(targets), test::ExpectOK{});
       },
       AddPoseController},
      {"RemoveArticulatedPoseController",
       kArticulatedOnly,
       OnRepeat::NotRepeatable,
       [](WakeContext& c) { c.actor->RemoveArticulatedPoseController(test::ExpectOK{}); },
       AddPoseController},
      // Constraints
      {"CreateConstraint", kRigidOnly, OnRepeat::WakeUp, CreatePivotAtCenterOfMass},
      {"DestroyConstraint",
       kRigidOnly,
       OnRepeat::NotRepeatable,
       [](WakeContext& c) { c.scene->DestroyConstraint(c.constraint); },
       CreatePivotAtCenterOfMass},
      {"Constraint_SetStiffness",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.constraint->SetStiffness(12345_r, test::ExpectOK{}); },
       CreatePivotAtCenterOfMass},
      {"Constraint_SetDamping",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.constraint->SetDamping(0.5_r, test::ExpectOK{}); },
       CreatePivotAtCenterOfMass},
      {"Constraint_SetSaturation",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.constraint->SetSaturation(-2_r, test::ExpectOK{}); },
       CreatePivotAtCenterOfMass},
      {"Constraint_SetTargetPosition",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         c.constraint->SetTargetPosition(Real3{0_r, 1_r, 0_r}, test::ExpectOK{});
       },
       CreatePivotAtCenterOfMass},
      {"Constraint_SetTargetPosition_RigidTarget",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         c.constraint->SetTargetPosition(Real3{0_r, 1_r, 0_r}, test::ExpectOK{});
       },
       CreatePivotToRigidTarget},
      {"Constraint_SetTargetRotation",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         c.constraint->SetTargetRotation(
             Quaternion::FromRotationVector(Real3{0.001_r, 0_r, 0_r}), test::ExpectOK{});
       },
       CreateRotationConstraint},
      {"Constraint_SetTargetRotation_RigidTarget",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         c.constraint->SetTargetRotation(
             Quaternion::FromRotationVector(Real3{0.001_r, 0_r, 0_r}), test::ExpectOK{});
       },
       CreatePivotToRigidTarget},
      {"Constraint_SetTargetDof",
       kArticulatedOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.constraint->SetTargetDof(0.001_r, test::ExpectOK{}); },
       CreateSingleDofTargetConstraint},
      {"Constraint_UpdateOldTarget",
       kRigidOnly,
       OnRepeat::WakeUp,
       [](WakeContext& c) { c.constraint->UpdateOldTarget(test::ExpectOK{}); },
       CreatePivotAtCenterOfMass},
      {"Constraint_RegisterQuery",
       kRigidOnly,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.constraint->RegisterQuery(QueryType::ConstraintForce, test::ExpectOK{});
       },
       CreatePivotAtCenterOfMass},
      // Scene settings
      {"SetGravity",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.scene->SetGravity(Real3{0_r, -5_r, 0_r}); }},
      {"SetSolverParams",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         SolverParams params = c.scene->GetSolverParams();
         params.nonLinearSolver.maxIter = 37;
         c.scene->SetSolverParams(params, test::ExpectOK{});
       }},
      {"SetSleepParams",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto params = c.scene->GetSleepParams();
         params.minRestTime = 0.5;
         c.scene->SetSleepParams(params, test::ExpectOK{});
       }},
      {"EnableLayerContact",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         c.scene->EnableLayerContactSymmetric("unusedA", "unusedB", false, test::ExpectOK{});
       }},
      {"EnableActorContact",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         c.scene->EnableActorContactSymmetric(
             c.actor->GetHandle(),
             c.actor->GetHandle(),
             false,
             IncludeNestedActors::No,
             test::ExpectOK{});
       }},
      {"SetContactPairParamsOverride",
       kWithContactParams,
       OnRepeat::NoWake,
       SetPairFrictionOverride},
      {"ClearContactPairParamsOverride",
       kWithContactParams,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         c.scene->ClearContactPairParamsOverride(
             c.actor->GetHandle(), c.ground->GetHandle(), test::ExpectOK{});
       },
       SetPairFrictionOverride},
      // Static ground
      {"Ground_SetRootTransform",
       kAll,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.ground->SetRootTransform(TransformRT{Real3{0_r, -0.001_r, 0_r}}, test::ExpectOK{});
       }},
      {"Static_DIRK23Extrapolation",
       kRigidOnly,
       OnRepeat::WakeUp,
       [](WakeContext& c) {
         c.ground->SetRootTransform(TransformRT{Real3{1.5_r, 0_r, 0_r}}, test::ExpectOK{});
       },
       [](WakeContext& c) {
         c.scene->SetGravity({});
         test::SetSceneIntegrationMethod(c.scene, IntegrationMethod::DIRK23);
         RigidActorParams params;
         params.isStatic = true;
         params.shape = test::CreateUnitCubeTetMeshShape(c.scene->GetContext());
         params.colliderType = ColliderType::Box;
         params.worldFromLocal.SetTranslation(Real3{0.5_r, 0_r, 0_r});
         c.ground = c.scene->CreateRigidActor(params, test::ExpectOK{});
       }},
      {"Ground_SetVelocity",
       kAll,
       OnRepeat::WakeUp,
       [](WakeContext& c) { c.ground->SetVelocity(Real3{}, Real3{}, test::ExpectOK{}); }},
      {"Ground_SetContactParams",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto params = c.ground->GetContactParams(test::ExpectOK{});
         params.coulombFrictionCoefficient = 0.25_r;
         c.ground->SetContactParams(params, test::ExpectOK{});
       }},
      {"Ground_SetContactParams_PreferElastoPlasticFriction",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) {
         auto params = c.ground->GetContactParams(test::ExpectOK{});
         params.preferElastoPlasticFriction = false;
         c.ground->SetContactParams(params, test::ExpectOK{});
       }},
      {"Ground_SetContactLayer",
       kAll,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.ground->SetContactLayer("GroundWakeTestLayer"); }},
      {"ClearBoundaryConditions_KeepsPermanent",
       kRigidOnly,
       OnRepeat::NoWake,
       [](WakeContext& c) { c.actor->ClearBoundaryConditions(); },
       [](WakeContext& c) {
         auto const values = GetAllDofValues(c.actor);
         DynamicArray<int> const permanent = {0, 1, 2};
         DynamicArray<int> const temporary = {3, 4, 5};
         c.actor->AddBoundaryConditionDofsWorldPermanent(
             MakeConstSpan(permanent), Span{values.data(), 3}, test::ExpectOK{});
         c.actor->AddBoundaryConditionDofsWorld(
             MakeConstSpan(temporary), Span{values.data() + 3, 3}, test::ExpectOK{});
       }},
  };
  return cases;
}

static DynamicArray<WakeTestParam> GetWakeTestParams() {
  DynamicArray<WakeTestParam> params;
  for (auto const& wakeCase : GetWakeCases()) {
    for (auto type : wakeCase.types) {
      params.push_back({&wakeCase, type});
    }
  }
  return params;
}

TEST_P(SceneSleepWake, WakesIsland) {
  auto const& [wakeCase, actorType] = GetParam();
  WakeContext context{.scene = _scene, .actor = CreateTestActor(actorType), .ground = _ground};
  if (wakeCase->setup) {
    wakeCase->setup(context);
  }
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(context.actor));

  wakeCase->apply(context);
  ApplyWakeRequests();
  ASSERT_TRUE(IsAwake(context.actor));
  if (wakeCase->onRepeat == OnRepeat::NotRepeatable) {
    return;
  }

  ASSERT_NO_FATAL_FAILURE(FillRestWindow(GetIsland(context.actor)));

  wakeCase->apply(context);
  ApplyWakeRequests();
  EXPECT_EQ(wakeCase->onRepeat == OnRepeat::WakeUp, IsAwake(context.actor))
      << "Unexpected wake-up state after repeating the call.";
}

INSTANTIATE_TEST_SUITE_P(
    AllCases,
    SceneSleepWake,
    testing::ValuesIn(GetWakeTestParams()),
    [](testing::TestParamInfo<WakeTestParam> const& info) {
      return info.param.wakeCase->name + "_" + SReflect::EnumToString(info.param.actorType);
    });

/*
  Neither skipping sleeping actors in the per-actor step systems nor the storage order of the awake
  tags may change results. Each test runs a scenario twice in fresh scenes: as usual, and with every
  step also running the systems on sleeping actors, by tagging them as awake until the step's
  PreStep puts them back to sleep. The runs start each step with the tags in opposite orders. After
  every step, the captured state and every actor's awake tag and step bounds, which are not
  captured, must be bit-identical between the runs. The captured state is compared as JSON, which
  writes every value exactly but not the unused lanes of SIMD vectors, whose contents can differ
  between scenes.
*/

namespace {
class SceneSleepSkipping : public SceneSleep {
 public:
  // Steps, then records the state. With runOnAllActors, the step's per-actor systems also run on
  // sleeping actors.
  void StepAndRecord(bool runOnAllActors, double dt = kDt) {
    auto& reg = GetRegistry();
    DynamicArray<ecs::Entity> sleepingActors;
    for (ecs::Entity e : reg.view<CIslandMemberInfo const>(entt::exclude<TagActorIsAwake>)) {
      if (!compound::IsAutoCompound(reg, e)) {
        sleepingActors.push_back(e);
      }
    }
    if (!sleepingActors.empty()) {
      ++_numStepsWithSleepingActors;
    }
    if (runOnAllActors) {
      for (ecs::Entity e : sleepingActors) {
        reg.emplace<TagActorIsAwake>(e);
      }
    }
    reg.sort<TagActorIsAwake>(
        [&](ecs::Entity a, ecs::Entity b) { return runOnAllActors ? a < b : b < a; });
    _scene->Step(dt);

    std::string record =
        capture::CaptureStateToJson(reg, /*prettyMultiLine*/ false, test::ExpectOK{});
    for (ecs::Entity e : reg.view<CIslandMemberInfo const>()) {
      record.push_back(reg.all_of<TagActorIsAwake>(e) ? '1' : '0');
    }
    auto const append = [&record](auto const& values) {
      record.append(reinterpret_cast<char const*>(values.data()), sizeof(values));
    };
    for (auto&& [e, stepBounds] : reg.view<CConservativeStepBounds const>().each()) {
      std::array<real, 7> const values = {
          stepBounds.worldAabb.GetMin()[0],
          stepBounds.worldAabb.GetMin()[1],
          stepBounds.worldAabb.GetMin()[2],
          stepBounds.worldAabb.GetMax()[0],
          stepBounds.worldAabb.GetMax()[1],
          stepBounds.worldAabb.GetMax()[2],
          stepBounds.maxGeometrySpeed};
      append(values);
    }
    _records.push_back(std::move(record));
  }

  // Step and record until the actor's island is asleep.
  void StepAndRecordUntilAsleep(Actor const* actor, bool runOnAllActors) {
    for (int i = 0; i < kMaxStepsToSleep && IsAwake(actor); ++i) {
      StepAndRecord(runOnAllActors);
    }
    ASSERT_FALSE(IsAwake(actor));
  }

  // Runs the scenario as usual, then again in a fresh scene also running the per-actor systems on
  // sleeping actors in every step, and compares the records.
  void ExpectSameAsRunningOnAllActors(std::function<void(bool runOnAllActors)> const& scenario) {
    ASSERT_NO_FATAL_FAILURE(scenario(false));
    EXPECT_GT(_numStepsWithSleepingActors, 0) << "No step had sleeping actors.";
    auto const expected = std::move(_records);

    _records.clear();
    _mochiContext->DestroyScene(_scene);
    _scene = _mochiContext->CreateScene("MochiPhysicsTest");
    SceneSleep::SetUpScene();
    ASSERT_NO_FATAL_FAILURE(scenario(true));

    ASSERT_EQ(expected.size(), _records.size());
    for (int i = 0; i < isize(expected); ++i) {
      ASSERT_EQ(expected[i].size(), _records[i].size())
          << "Record sizes differ after step " << i + 1;
      auto const [it, unused] = std::ranges::mismatch(expected[i], _records[i]);
      ASSERT_EQ(it, expected[i].end())
          << "Records differ after step " << i + 1 << " at byte " << (it - expected[i].begin())
          << " of " << expected[i].size();
    }
  }

 private:
  DynamicArray<std::string> _records;
  int _numStepsWithSleepingActors = 0;
};

class SceneSleepSkippingWake : public SceneSleepSkipping,
                               public testing::WithParamInterface<WakeTestParam> {};
} // namespace

// The API call changes the sleeping actor or its surroundings. The next step runs the systems on
// the actors whose islands it wakes, because the call's changes would otherwise be ignored.
TEST_P(SceneSleepSkippingWake, MatchesRunningOnAllActors) {
  auto const& [wakeCase, actorType] = GetParam();
  ExpectSameAsRunningOnAllActors([&](bool runOnAllActors) {
    WakeContext context{.scene = _scene, .actor = CreateTestActor(actorType), .ground = _ground};
    if (wakeCase->setup) {
      wakeCase->setup(context);
    }
    ASSERT_NO_FATAL_FAILURE(StepAndRecordUntilAsleep(context.actor, runOnAllActors));
    for (int i = 0; i < 5; ++i) {
      StepAndRecord(runOnAllActors);
    }
    wakeCase->apply(context);
    for (int i = 0; i < 50; ++i) {
      StepAndRecord(runOnAllActors);
    }
  });
}

INSTANTIATE_TEST_SUITE_P(
    AllCases,
    SceneSleepSkippingWake,
    testing::ValuesIn(GetWakeTestParams()),
    [](testing::TestParamInfo<WakeTestParam> const& info) {
      return info.param.wakeCase->name + "_" + SReflect::EnumToString(info.param.actorType);
    });

namespace {
class SceneSleepSkippingPerType : public SceneSleepSkipping,
                                  public testing::WithParamInterface<ActorType> {};
} // namespace

// Covers time step changes, a restore, an actor that falls onto a sleeping one and a static actor
// added nearby, which wake islands after the systems have run.
TEST_P(SceneSleepSkippingPerType, MatchesRunningOnAllActors) {
  ExpectSameAsRunningOnAllActors([&](bool runOnAllActors) {
    Actor* actor = CreateTestActor(GetParam());
    Actor* other = CreateTestActor(ActorType::Rigid);
    other->SetRootTransform(TransformRT{Real3{0.9_r, 0.02_r, -0.1_r}}, test::ExpectOK{});
    ASSERT_NO_FATAL_FAILURE(StepAndRecordUntilAsleep(actor, runOnAllActors));
    ASSERT_NO_FATAL_FAILURE(StepAndRecordUntilAsleep(other, runOnAllActors));
    for (int i = 0; i < 5; ++i) {
      StepAndRecord(runOnAllActors, 0.5 * kDt);
    }
    for (int i = 0; i < 5; ++i) {
      StepAndRecord(runOnAllActors);
    }

    StateHandle const captured = _scene->CaptureState(test::ExpectOK{});
    MOCHI_DEFER(_scene->ReleaseState(captured));
    for (int i = 0; i < 5; ++i) {
      StepAndRecord(runOnAllActors);
    }
    _scene->RestoreState(captured, false, test::ExpectOK{});
    for (int i = 0; i < 5; ++i) {
      StepAndRecord(runOnAllActors);
    }

    // Drop an actor from within the sleeping actor's parked step bounds, so that it wakes the
    // sleeping actor in its first step. Running the systems on all actors gives the sleeping actor
    // step bounds for the time step, which would reach an actor approaching from farther sooner.
    real top = -kInf;
    for (ecs::Entity e : GetRegistry().get<CIslandDescendants const>(GetIsland(actor)).actors) {
      if (auto const* stepBounds = GetRegistry().try_get<CConservativeStepBounds const>(e)) {
        top = Max(top, stepBounds->worldAabb.GetMax()[1]);
      }
    }
    CreateTestActor(ActorType::Rigid, top - 0.005_r);
    for (int i = 0; i < 100; ++i) {
      StepAndRecord(runOnAllActors);
    }
    // Within the contact padding of the sleeping actor's parked step bounds, so that it wakes.
    CreateStaticBox(Real3{1.105_r, 0_r, 0_r}, 0.2_r);
    for (int i = 0; i < 20; ++i) {
      StepAndRecord(runOnAllActors);
    }
  });
}

// An island that goes to sleep while moving slower than both thresholds has nonzero velocities,
// which putting it to sleep sets to zero.
TEST_P(SceneSleepSkippingPerType, SleepingWhileMovingMatchesRunningOnAllActors) {
  ExpectSameAsRunningOnAllActors([&](bool runOnAllActors) {
    constexpr real kSpeed = 1e-3_r; // [m/s]
    SetSleepParamsInternal(
        _scene,
        {.canSleep = true, .maxRestSpeed = 2_r * kSpeed, .maxRestDisplacement = 1_r},
        test::ExpectOK{});
    _scene->SetGravity(Real3{});
    Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
    SetVelocity(actor, Real3{kSpeed, 0_r, 0_r});
    ASSERT_NO_FATAL_FAILURE(StepAndRecordUntilAsleep(actor, runOnAllActors));
    for (int i = 0; i < 5; ++i) {
      StepAndRecord(runOnAllActors);
    }
    SetVelocity(actor, Real3{kSpeed, 0_r, 0_r});
    for (int i = 0; i < 5; ++i) {
      StepAndRecord(runOnAllActors);
    }
  });
}

INSTANTIATE_TEST_SUITE_P(
    AllTypes,
    SceneSleepSkippingPerType,
    testing::ValuesIn(GetAllActorTypes()),
    ActorTypeName);

// Bytes of an actor's previous state and velocities, which putting it to sleep parks.
static DynamicArray<uint8_t> GetParkedStateBytes(ecs::Registry const& reg, ecs::Entity e) {
  DynamicArray<uint8_t> bytes;
  auto const append = [&]<class T>() {
    if (auto const* component = reg.try_get<T const>(e)) {
      auto const componentBytes = SReflect::ToBytes(*component);
      bytes.append(componentBytes.begin(), componentBytes.end());
    }
  };
  append.template operator()<CRigidState<TimeStep::Previous>>();
  append.template operator()<CRigidVel<TimeStep::Current>>();
  append.template operator()<CRigidVel<TimeStep::Previous>>();
  append.template operator()<CDisplacementSlice<real, TimeStep::Previous>>();
  append.template operator()<CVelocitySlice<real, TimeStep::Current>>();
  append.template operator()<CVelocitySlice<real, TimeStep::Previous>>();
  append.template operator()<CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned>>();
  append
      .template operator()<CVelocitySlice<real, TimeStep::Previous, DisplacementLayer::Skinned>>();
  append.template operator()<CRodPose<TimeStep::Previous>>();
  append.template operator()<CArticulatedReducedPose<TimeStep::Previous>>();
  append.template operator()<CArticulatedJointVels<TimeStep::Current>>();
  append.template operator()<CArticulatedJointVels<TimeStep::Previous>>();
  append.template operator()<CPrevRigidVelocity>();
  return bytes;
}

namespace {
class SceneSleepParking : public SceneSleep, public testing::WithParamInterface<ActorType> {
 public:
  // Expects every actor of the island to be parked.
  void ExpectParked(ecs::Entity island) {
    auto& reg = GetRegistry();
    for (ecs::Entity e : reg.get<CIslandDescendants const>(island).actors) {
      EXPECT_FALSE(reg.all_of<TagActorIsAwake>(e));
      if (auto const* stepBounds = reg.try_get<CConservativeStepBounds const>(e)) {
        EXPECT_EQ(0_r, stepBounds->maxGeometrySpeed);
      }
      auto const before = GetParkedStateBytes(reg, e);
      integration::ParkAtRest(reg, e);
      EXPECT_EQ(before, GetParkedStateBytes(reg, e));
    }
  }
};
} // namespace

// An island that goes to sleep while moving slower than both thresholds has nonzero velocities.
TEST_P(SceneSleepParking, SleepParksActors) {
  constexpr real kSpeed = 1e-3_r; // [m/s]
  SetSleepParamsInternal(
      _scene,
      {.canSleep = true, .maxRestSpeed = 2_r * kSpeed, .maxRestDisplacement = 1_r},
      test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(GetParam(), /*bottomHeight=*/1_r);
  SetVelocity(actor, Real3{kSpeed, 0_r, 0_r});
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  ExpectParked(GetIsland(actor));
}

// Previous states and geometry speeds are not captured. A region wake-up wakes the restored actor
// after the per-actor systems have skipped it, so its solve starts from its parked state.
TEST_P(SceneSleepParking, RestoreParksSleepingActors) {
  Actor* staticBox = CreateStaticBox(Real3{5_r, 0_r, 5_r}, 0.2_r);
  Actor* actor = CreateTestActor(GetParam());
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  // Articulated actors have no world AABB, so use their members' step bounds, which pad the
  // geometry by more than 1 cm.
  Vec4r lower = Vec4r{kInf, kInf, kInf, 1_r};
  Vec4r upper = -lower;
  for (ecs::Entity e : GetRegistry().get<CIslandDescendants const>(GetIsland(actor)).actors) {
    if (auto const* stepBounds = GetRegistry().try_get<CConservativeStepBounds const>(e)) {
      lower = Min(lower, stepBounds->worldAabb.VGetMin());
      upper = Max(upper, stepBounds->worldAabb.VGetMax());
    }
  }
  Aabb const aabb{lower, upper};
  StateHandle const asleep = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(asleep));

  auto const restoreAndWake = [&](bool moveFirst) {
    if (moveFirst) {
      SetVelocity(actor, Real3{0_r, 0.5_r, 0_r});
      Step(10);
    }
    _scene->RestoreState(asleep, /*releaseImmediately=*/false, test::ExpectOK{});
    EXPECT_FALSE(IsAwake(actor));
    ExpectParked(GetIsland(actor));
    staticBox->SetRootTransform(
        TransformRT{Real3{aabb.GetMax()[0] - 0.005_r, 0_r, aabb.GetMin()[2]}}, test::ExpectOK{});
    DynamicArray<DynamicArray<real>> steps;
    for (int i = 0; i < 10; ++i) {
      Step();
      EXPECT_TRUE(IsAwake(actor));
      steps.push_back(GetAllDofValues(actor));
    }
    return steps;
  };
  auto const expected = restoreAndWake(/*moveFirst=*/false);
  auto const actual = restoreAndWake(/*moveFirst=*/true);
  ASSERT_EQ(expected.size(), actual.size());
  for (int i = 0; i < isize(expected); ++i) {
    ASSERT_EQ(expected[i].size(), actual[i].size());
    EXPECT_EQ(
        0, std::memcmp(expected[i].data(), actual[i].data(), expected[i].size() * sizeof(real)))
        << "Step " << i + 1;
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllTypes,
    SceneSleepParking,
    testing::ValuesIn(GetAllActorTypes()),
    ActorTypeName);

namespace {
class SceneSleepParkedBounds : public SceneSleepParking {
 public:
  // Exceeds the default contact padding [m].
  static constexpr real kContactPadding = 0.05_r;

  // Creates a test actor whose contact parameters, or those of its links if it is articulated, have
  // kContactPadding.
  Actor* CreatePaddedTestActor() {
    Actor* actor = CreateTestActor(GetParam());
    auto const pad = [](Actor* a) {
      ContactParams contact = a->GetContactParams(test::ExpectOK{});
      contact.collidingPenaltyThresholdPadding = kContactPadding;
      a->SetContactParams(contact, test::ExpectOK{});
    };
    if (GetParam() == ActorType::Articulated) {
      for (ActorHandle link : actor->GetNestedLinkActors(test::ExpectOK{})) {
        pad(_scene->GetActor(link));
      }
    } else {
      pad(actor);
    }
    return actor;
  }

  // Step bounds of the island's actors, which are expected to be parked.
  DynamicArray<Aabb> GetParkedStepBounds(ecs::Entity island) {
    auto& reg = GetRegistry();
    DynamicArray<Aabb> bounds;
    for (ecs::Entity e : reg.get<CIslandDescendants const>(island).actors) {
      if (auto const* stepBounds = reg.try_get<CConservativeStepBounds const>(e)) {
        Aabb const before = stepBounds->worldAabb;
        // Independently of ParkConservativeStepBounds, parked bounds pad the actor's tight bounds
        // by at least its contact padding, if it has contact parameters, and the 1 cm absolute
        // padding, without the much larger padding for motion.
        Aabb const tight = GetAabb(TransformShape(
            reg.get<CRootTransform const>(e).GetWorldFromLocal(),
            reg.get<CBoundingVolume const>(e).localShape));
        real const contactPadding = reg.all_of<CContactParams>(e) ? kContactPadding : 0_r;
        real const minPadding = contactPadding + 0.01_r - 1e-5_r;
        real const maxPadding = contactPadding + 0.1_r;
        for (int k = 0; k < 3; ++k) {
          EXPECT_LE(before.GetMin()[k], tight.GetMin()[k] - minPadding);
          EXPECT_GE(before.GetMax()[k], tight.GetMax()[k] + minPadding);
          EXPECT_GE(before.GetMin()[k], tight.GetMin()[k] - maxPadding);
          EXPECT_LE(before.GetMax()[k], tight.GetMax()[k] + maxPadding);
        }
        ParkConservativeStepBounds(reg, e);
        EXPECT_EQ(before.GetMin(), stepBounds->worldAabb.GetMin());
        EXPECT_EQ(before.GetMax(), stepBounds->worldAabb.GetMax());
        bounds.push_back(before);
      }
    }
    EXPECT_FALSE(bounds.empty());
    return bounds;
  }

  static void ExpectSameBounds(
      DynamicArray<Aabb> const& expected,
      DynamicArray<Aabb> const& actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (int i = 0; i < isize(expected); ++i) {
      EXPECT_EQ(expected[i].GetMin(), actual[i].GetMin());
      EXPECT_EQ(expected[i].GetMax(), actual[i].GetMax());
    }
  }
};
} // namespace

// A sleeping actor's step bounds are its current bounds padded only for contact, whatever the time
// step.
TEST_P(SceneSleepParkedBounds, IgnoreTimeStep) {
  Actor* actor = CreatePaddedTestActor();
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  auto const parked = GetParkedStepBounds(GetIsland(actor));
  _scene->Step(10 * kDt);
  ASSERT_FALSE(IsAwake(actor));
  ExpectSameBounds(parked, GetParkedStepBounds(GetIsland(actor)));
}

// Step bounds are not captured. The first step after a restore parks them again.
TEST_P(SceneSleepParkedBounds, RecomputedAfterRestore) {
  Actor* actor = CreatePaddedTestActor();
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  auto const parked = GetParkedStepBounds(GetIsland(actor));
  StateHandle const asleep = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(asleep));
  SetVelocity(actor, Real3{0_r, 0.5_r, 0_r});
  Step(10);
  _scene->RestoreState(asleep, /*releaseImmediately=*/false, test::ExpectOK{});
  Step();
  ASSERT_FALSE(IsAwake(actor));
  ExpectSameBounds(parked, GetParkedStepBounds(GetIsland(actor)));
}

INSTANTIATE_TEST_SUITE_P(
    AllTypes,
    SceneSleepParkedBounds,
    testing::ValuesIn(GetAllActorTypes()),
    ActorTypeName);

// A WakeAll does not stop an API change from waking its island, so that a capture before the step
// records the island awake, and a restore keeps the change instead of parking the actor. The
// WakeAll covers the wake regions of static actors, which are not queued.
TEST_F(SceneSleep, ChangeWhileWakeAllIsPendingSurvivesRestore) {
  Actor* staticBox = CreateStaticBox(Real3{5_r, 0_r, 5_r}, 0.2_r);
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  _scene->SetGravity(Real3{0_r, -9_r, 0_r});
  staticBox->SetRootTransform(TransformRT{Real3{6_r, 0_r, 5_r}}, test::ExpectOK{});
  EXPECT_TRUE(GetRegistry().ctx<CWakeUpRequests const>().regions.empty());
  Real3 const velocity{0_r, 0.5_r, 0_r};
  actor->SetVelocity(velocity, Real3{}, test::ExpectOK{});
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});
  _scene->RestoreState(state, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_EQ(velocity, actor->GetLinearVelocity(test::ExpectOK{}));
}

TEST_F(SceneSleep, ReadingStateDoesNotWake) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  (void)actor->GetRootTransform();
  (void)GetAllDofValues(actor);
  (void)actor->GetContactParams(test::ExpectOK{});
  actor->SetUserData(nullptr);
  Step();
  EXPECT_FALSE(IsAwake(actor));
}

TEST_F(SceneSleep, RejectedSetRodPoseDoesNotWake) {
  Actor* rod = CreateTestActor(ActorType::Rod);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(rod));
  rod->SetRodPose({}, {}, test::ExpectNotOK{});
  ApplyWakeRequests();
  EXPECT_FALSE(IsAwake(rod));
}

TEST_F(SceneSleep, WakingOneIslandLeavesOthersAsleep) {
  Actor* a = CreateTestActor(ActorType::Rigid);
  Actor* b = CreateTestActor(ActorType::Rigid);
  b->SetRootTransform(
      TransformRT{b->GetRootTransform().GetTranslation() + Real3{2_r, 0_r, 0_r}}, test::ExpectOK{});
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(a));
  ASSERT_FALSE(IsAwake(b));
  ASSERT_NE(GetIsland(a), GetIsland(b));
  a->SetVelocity(Real3{0_r, 0.01_r, 0_r}, Real3{}, test::ExpectOK{});
  Step();
  EXPECT_TRUE(IsAwake(a));
  EXPECT_FALSE(IsAwake(b));
}

namespace {
class SceneSleepRestoreTiming : public SceneSleep, public testing::WithParamInterface<bool> {};
} // namespace

// Captures before the first rest solve was judged, or after it recorded the positions.
TEST_P(SceneSleepRestoreTiming, RestoreStateRepeatsSleepTiming) {
  bool const afterRecording = GetParam();
  _scene->SetSleepParams(
      {.canSleep = true, .minRestSteps = 5, .minRestTime = 0.0}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor const* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  // The first step judges nothing: the new actor has not been solved yet.
  Step(afterRecording ? 3 : 1);
  ecs::Entity const island = GetIsland(actor);
  auto const& sleepState = GetRegistry().get<CIslandSleepState const>(island);
  ASSERT_EQ(afterRecording, sleepState.numConsecutiveRestSteps > 0);
  ASSERT_EQ(afterRecording, !sleepState.restPose.empty());
  auto const beforeSteps = CaptureReplayState({actor});
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});
  DynamicArray<DynamicArray<ActorReplayState>> steps;
  for (int i = 0; IsAwake(actor); ++i) {
    ASSERT_LT(i, kMaxStepsToSleep);
    _scene->Step(i % 2 == 0 ? 0.0075 : 0.0125);
    steps.push_back(CaptureReplayState({actor}));
  }

  _scene->RestoreState(state, /*releaseImmediately=*/true, test::ExpectOK{});

  EXPECT_EQ(island, GetIsland(actor)) << "An island that already matches is kept.";
  ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor}, beforeSteps));
  for (int i = 0; i < isize(steps); ++i) {
    _scene->Step(i % 2 == 0 ? 0.0075 : 0.0125);
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor}, steps[i]));
  }
  EXPECT_FALSE(IsAwake(actor));
}

INSTANTIATE_TEST_SUITE_P(
    CaptureWindow,
    SceneSleepRestoreTiming,
    testing::Bool(),
    [](testing::TestParamInfo<bool> const& info) {
      return info.param ? "AfterRecording" : "BeforeRecording";
    });

TEST_F(SceneSleep, RestoreStateKeepsRestPose) {
  // Drifts 50 um per window: slower than SleepParamsInternal::maxRestSpeed, faster than
  // SleepParamsInternal::maxRestDisplacement. Restoring from the middle of a window must compare
  // against the positions recorded before the capture, not those at the capture.
  constexpr real kSpeed = 1e-3_r; // [m/s]
  constexpr int kWindowSteps = 5;
  SetSleepParamsInternal(
      _scene,
      {.canSleep = true,
       .maxRestSpeed = 10_r * kSpeed,
       .maxRestDisplacement = 0.6_r * kSpeed * kWindowSteps * StaticCast<real>(kDt),
       .minRestSteps = kWindowSteps,
       .minRestTime = 0.0},
      test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  SetVelocity(actor, Real3{kSpeed, 0_r, 0_r});
  auto const& reg = GetRegistry();
  auto const& sleepState = [&]() -> CIslandSleepState const& {
    return reg.get<CIslandSleepState const>(GetIsland(actor));
  };
  // Speeds are judged one step late, so the first rest solve records the positions during step 2.
  Step(2);
  ASSERT_FALSE(sleepState().restPose.empty());
  DynamicArray<real> const recorded = sleepState().restPose;
  Step(3);
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});
  auto const expected = [&] {
    DynamicArray<DynamicArray<ActorReplayState>> steps;
    for (int i = 0; i < 2 * kWindowSteps; ++i) {
      Step();
      steps.push_back(CaptureReplayState({actor}));
    }
    return steps;
  }();

  _scene->RestoreState(state, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_EQ(recorded, sleepState().restPose);
  for (int i = 0; i < isize(expected); ++i) {
    SCOPED_TRACE(i);
    Step();
    ASSERT_TRUE(IsAwake(actor));
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor}, expected[i]));
  }
}

TEST_F(SceneSleep, RestoreStateRegroupsIslands) {
  Actor const* bottom = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(bottom));
  real const bottomTop = bottom->GetAabbWorld(test::ExpectOK{}).GetMax()[1];
  Actor const* top = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/bottomTop + 0.05_r);
  ASSERT_NE(GetIsland(bottom), GetIsland(top));
  StateHandle const separate = _scene->CaptureState(test::ExpectOK{});
  DynamicArray<DynamicArray<ActorReplayState>> steps;
  for (int i = 0; IsAwake(top); ++i) {
    ASSERT_LT(i, kMaxStepsToSleep);
    Step();
    steps.push_back(CaptureReplayState({bottom, top}));
  }
  ASSERT_EQ(GetIsland(bottom), GetIsland(top));
  StateHandle const merged = _scene->CaptureState(test::ExpectOK{});

  ecs::Entity const mergedIsland = GetIsland(bottom);
  // Restoring splits the merged island, and merges the islands again.
  _scene->RestoreState(separate, /*releaseImmediately=*/false, test::ExpectOK{});
  EXPECT_TRUE(GetRegistry().valid(mergedIsland));
  EXPECT_TRUE(GetIsland(bottom) == mergedIsland || GetIsland(top) == mergedIsland);
  EXPECT_NE(GetIsland(bottom), GetIsland(top));
  EXPECT_FALSE(IsAwake(bottom));
  EXPECT_TRUE(IsAwake(top));
  ecs::Entity const bottomIsland = GetIsland(bottom);
  ecs::Entity const topIsland = GetIsland(top);
  _scene->RestoreState(merged, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_TRUE(GetIsland(bottom) == bottomIsland || GetIsland(bottom) == topIsland);
  EXPECT_NE(GetRegistry().valid(bottomIsland), GetRegistry().valid(topIsland));
  EXPECT_EQ(GetIsland(bottom), GetIsland(top));
  EXPECT_FALSE(IsAwake(top));

  // Repeating the steps gives identical results.
  _scene->RestoreState(separate, /*releaseImmediately=*/true, test::ExpectOK{});
  for (int i = 0; i < isize(steps); ++i) {
    Step();
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({bottom, top}, steps[i]));
  }
  EXPECT_EQ(GetIsland(bottom), GetIsland(top));
  EXPECT_FALSE(IsAwake(top));
}

TEST_F(SceneSleep, RestoreStateRestoresWakeRequests) {
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  auto& reg = GetRegistry();
  StateHandle const withoutRequests = _scene->CaptureState(test::ExpectOK{});
  sleep::WakeAll(reg);
  StateHandle const withRequests = _scene->CaptureState(test::ExpectOK{});

  _scene->RestoreState(withoutRequests, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_FALSE(reg.ctx<CWakeUpRequests const>().wakeAll);
  _scene->RestoreState(withRequests, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_TRUE(reg.ctx<CWakeUpRequests const>().wakeAll);
  EXPECT_FALSE(IsAwake(actor));
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, RestoreStateRepeatsRegionWakeUp) {
  Actor* staticBox = CreateStaticBox(Real3{5_r, 0_r, 5_r}, 0.2_r);
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  Actor* farActor = CreateTestActor(ActorType::Rigid);
  farActor->SetRootTransform(
      TransformRT{farActor->GetRootTransform().GetTranslation() + Real3{-2_r, 0_r, 0_r}},
      test::ExpectOK{});
  for (int i = 0; IsAwake(actor) || IsAwake(farActor); ++i) {
    ASSERT_LT(i, kMaxStepsToSleep);
    Step();
  }
  ASSERT_NE(GetIsland(actor), GetIsland(farActor));
  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  staticBox->SetRootTransform(
      TransformRT{Real3{aabb.GetMax()[0] + 0.001_r, 0_r, aabb.GetMin()[2]}}, test::ExpectOK{});
  auto const& requests = GetRegistry().ctx<CWakeUpRequests const>();
  ASSERT_FALSE(requests.regions.empty());
  auto const regions = requests.regions;
  StateHandle const captured = _scene->CaptureState(test::ExpectOK{});
  DynamicArray<DynamicArray<ActorReplayState>> steps;
  for (double dt : {0.01, 0.0075, 0.0125}) {
    _scene->Step(dt);
    EXPECT_TRUE(IsAwake(actor));
    EXPECT_FALSE(IsAwake(farActor));
    steps.push_back(CaptureReplayState({actor, farActor}));
  }

  sleep::WakeAll(GetRegistry());
  _scene->RestoreState(captured, /*releaseImmediately=*/false, test::ExpectOK{});
  EXPECT_FALSE(requests.wakeAll);
  ASSERT_EQ(regions.size(), requests.regions.size());
  for (size_t i = 0; i < regions.size(); ++i) {
    EXPECT_EQ(regions[i].min, requests.regions[i].min);
    EXPECT_EQ(regions[i].max, requests.regions[i].max);
  }
  int i = 0;
  for (double dt : {0.01, 0.0075, 0.0125}) {
    _scene->Step(dt);
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor, farActor}, steps[i++]));
  }

  sleep::WakeUp(GetRegistry(), GetEntity(staticBox->GetHandle()));
  ASSERT_FALSE(requests.regions.empty());
  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  EXPECT_TRUE(requests.regions.empty());
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_TRUE(IsAwake(farActor));
  _scene->RestoreState(captured, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_TRUE(requests.regions.empty());
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_TRUE(IsAwake(farActor));
  EXPECT_FALSE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
}

TEST_F(SceneSleep, DisabledCaptureOmitsIslandState) {
  _scene->SetGravity(Real3{});
  for (int i = 0; i < 4; ++i) {
    Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
    actor->SetRootTransform(TransformRT{Real3{StaticCast<real>(i), 1_r, 0_r}}, test::ExpectOK{});
  }
  Step(2);
  DynamicArray<uint8_t> enabled, disabled, disabledSingleIsland;
  _scene->CaptureStateToBytes(enabled, test::ExpectOK{});
  ASSERT_TRUE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
  EXPECT_EQ(4, GetRegistry().ctx<CCapturedIslands const>().snapshot->numMembers.size());

  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  EXPECT_FALSE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
  _scene->CaptureStateToBytes(disabled, test::ExpectOK{});
  EXPECT_FALSE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
  EXPECT_LT(disabled.size(), enabled.size());
  std::string const json =
      capture::CaptureStateToJson(GetRegistry(), /*prettyMultiLine=*/false, test::ExpectOK{});
  for (char const* component :
       {"CIslandSleepState", "TagIslandIsAwake", "TagWakeUp", "TagIslandCompositionChanged"}) {
    EXPECT_EQ(std::string::npos, json.find(component)) << component << '\n' << json;
  }

  island::SetForceSingleIsland(GetRegistry(), true);
  Step();
  _scene->CaptureStateToBytes(disabledSingleIsland, test::ExpectOK{});
  EXPECT_FALSE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
  EXPECT_EQ(1, GetRegistry().view<TagIsland>().size());
  EXPECT_EQ(disabled.size(), disabledSingleIsland.size());
}

TEST_F(SceneSleep, RestoreStateAlternatesSleepCaptureModes) {
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  DynamicArray<uint8_t> enabled, disabled;
  _scene->CaptureStateToBytes(enabled, test::ExpectOK{});

  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  EXPECT_TRUE(IsAwake(actor));
  Step();
  _scene->CaptureStateToBytes(disabled, test::ExpectOK{});
  ASSERT_FALSE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
  ASSERT_FALSE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());

  _scene->SetSleepParams({.canSleep = true}, test::ExpectOK{});
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor, kMaxStepsToSleep, /*wasSolvedWhenWoken=*/true));
  for (int i = 0; i < 2; ++i) {
    _scene->RestoreStateFromBytes(disabled, test::ExpectOK{});
    EXPECT_TRUE(IsAwake(actor));
    EXPECT_TRUE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
    EXPECT_FALSE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
    Step();
    EXPECT_TRUE(IsAwake(actor));

    _scene->RestoreStateFromBytes(enabled, test::ExpectOK{});
    EXPECT_FALSE(IsAwake(actor));
    EXPECT_FALSE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
    EXPECT_TRUE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
    Step();
    EXPECT_FALSE(IsAwake(actor));
  }

  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  _scene->RestoreStateFromBytes(disabled, test::ExpectOK{});
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_FALSE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
  EXPECT_FALSE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, CaptureRestoresEnabledEmptyScene) {
  ApplyWakeRequests();
  DynamicArray<uint8_t> captured;
  _scene->CaptureStateToBytes(captured, test::ExpectOK{});
  auto const& islands = GetRegistry().ctx<CCapturedIslands const>();
  ASSERT_TRUE(islands.snapshot.has_value());
  EXPECT_TRUE(islands.snapshot->members.empty());
  EXPECT_TRUE(islands.snapshot->numMembers.empty());
  EXPECT_TRUE(islands.snapshot->restSteps.empty());
  EXPECT_EQ(-1, islands.snapshot->globalIsland);

  sleep::WakeAll(GetRegistry());
  _scene->RestoreStateFromBytes(captured, test::ExpectOK{});
  EXPECT_TRUE(islands.snapshot.has_value());
  EXPECT_FALSE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
  _scene->Step(0.0);
  _scene->UpdateQueries(test::ExpectOK{});
  Step();
  EXPECT_TRUE(GetRegistry().view<TagIsland>().empty());
}

TEST_IF_F(MOCHI_USE_HDF5, SceneSleep, RecordingCapturePreservesRestHistory) {
  _scene->SetSleepParams(
      {.canSleep = true, .minRestSteps = 5, .minRestTime = 0.0}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  auto file = CreateTempFile("sleep_state_recording", ".h5", test::ExpectOK{});
  actor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  StateHandle const sleeping = _scene->CaptureState(test::ExpectOK{});
  int const sleepingRestSteps =
      GetRegistry().get<CIslandSleepState const>(GetIsland(actor)).numConsecutiveRestSteps;
  experimental::StartRecording(
      _scene, file.Path().string(), RecordingParams::All(false), test::ExpectOK{});
  MOCHI_DEFER(experimental::StopRecording(_scene, test::ExpectOK{}));
  _scene->RestoreState(sleeping, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_EQ(
      sleepingRestSteps,
      GetRegistry().get<CIslandSleepState const>(GetIsland(actor)).numConsecutiveRestSteps);
  StateHandle const beforeQueries = _scene->CaptureState(test::ExpectOK{});
  int const restBeforeQueries =
      GetRegistry().get<CIslandSleepState const>(GetIsland(actor)).numConsecutiveRestSteps;
  _scene->Step(0.0);
  _scene->UpdateQueries(test::ExpectOK{});
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_TRUE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
  EXPECT_EQ(
      restBeforeQueries,
      GetRegistry().get<CIslandSleepState const>(GetIsland(actor)).numConsecutiveRestSteps);
  EXPECT_TRUE(_scene->IsEqualState(beforeQueries, _scene->CaptureState(test::ExpectOK{})));
  sleep::WakeUp(GetRegistry(), GetIsland(actor));
  Step(2);
  ecs::Entity const island = GetIsland(actor);
  int const restSteps = GetRegistry().get<CIslandSleepState const>(island).numConsecutiveRestSteps;
  ASSERT_GT(restSteps, 0);
  StateHandle const captured = _scene->CaptureState(test::ExpectOK{});
  EXPECT_TRUE(GetRegistry().ctx<CCapturedIslands const>().snapshot.has_value());
  Step(6);
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_GT(GetRegistry().get<CIslandSleepState const>(island).numConsecutiveRestSteps, restSteps);

  _scene->RestoreState(captured, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_EQ(
      restSteps,
      GetRegistry().get<CIslandSleepState const>(GetIsland(actor)).numConsecutiveRestSteps);
  EXPECT_FALSE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
}

TEST_F(SceneSleep, RestoreStateRepeatsStepAfterUnorderedMemberRemoval) {
  _scene->SetGravity(Real3{});
  island::SetForceSingleIsland(GetRegistry(), true);
  DynamicArray<Actor*> actors;
  for (int i = 0; i < 4; ++i) {
    Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
    actor->SetRootTransform(TransformRT{Real3{StaticCast<real>(i), 1_r, 0_r}}, test::ExpectOK{});
    actors.push_back(actor);
  }
  Step(2);
  _scene->DestroyActor(actors[1]);
  auto const& reg = GetRegistry();
  ecs::Entity const island = GetIsland(actors[0]);
  ASSERT_TRUE(reg.all_of<TagIslandCompositionChanged>(island));
  auto const& membersBeforeCapture = reg.get<CIslandMembers const>(island).actors;
  ASSERT_FALSE(std::ranges::is_sorted(membersBeforeCapture));
  StateHandle const captured = _scene->CaptureState(test::ExpectOK{});
  ASSERT_TRUE(reg.ctx<CCapturedIslands const>().snapshot.has_value());
  EXPECT_TRUE(std::ranges::is_sorted(reg.ctx<CCapturedIslands const>().snapshot->members));
  EXPECT_TRUE(std::ranges::is_sorted(reg.get<CIslandMembers const>(island).actors));
  EXPECT_FALSE(reg.all_of<TagIslandCompositionChanged>(island));
  DynamicArray<DynamicArray<ActorReplayState>> steps;
  for (double dt : {0.01, 0.0075, 0.0125}) {
    _scene->Step(dt);
    steps.push_back(CaptureReplayState({actors[0], actors[2], actors[3]}));
  }

  _scene->RestoreState(captured, /*releaseImmediately=*/true, test::ExpectOK{});
  EXPECT_FALSE(reg.all_of<TagIslandCompositionChanged>(GetIsland(actors[0])));
  int i = 0;
  for (double dt : {0.01, 0.0075, 0.0125}) {
    _scene->Step(dt);
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actors[0], actors[2], actors[3]}, steps[i++]));
  }
}

TEST_F(SceneSleep, DifferentiableSceneDisablesSleep) {
  _scene->SetGravity(Real3{});
  Actor const* staticBox = CreateStaticBox(Real3{5_r, 0_r, 5_r}, 0.2_r);
  Actor const* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  auto const& reg = GetRegistry();
  sleep::WakeUp(GetRegistry(), GetEntity(staticBox->GetHandle()));
  ASSERT_FALSE(reg.ctx<CWakeUpRequests const>().regions.empty());
  DynamicArray<uint8_t> captured;
  _scene->CaptureStateToBytes(captured, test::ExpectOK{});
  ASSERT_TRUE(reg.ctx<CCapturedIslands const>().snapshot.has_value());

  MakeSceneDifferentiableInternal(_scene, test::ExpectOK{});
  EXPECT_FALSE(_scene->GetSleepParams().canSleep);
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_TRUE(reg.ctx<CWakeUpRequests const>().regions.empty());
  EXPECT_FALSE(reg.ctx<CCapturedIslands const>().snapshot.has_value());

  _scene->SetSleepParams({.canSleep = true}, test::ExpectNotOK{});
  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
}

namespace {
// Actor A rests on the ground, and actor B rests on top of A or beside it.
struct CompoundContext {
  Scene* scene = nullptr;
  Actor* a = nullptr;
  Actor* b = nullptr;
  Constraint* joint = nullptr;
};

// A change that the next step applies to automatic compounds, e.g. by building one for a new
// constraint.
struct CompoundChange {
  std::string name;
  bool isBOnTopOfA = false;
  std::function<void(CompoundContext&)> setup = {}; // Runs before the actors settle
  std::function<void(CompoundContext&)> apply;
};

static void PrintTo(CompoundChange const& change, std::ostream* os) {
  *os << change.name;
}

class SceneSleepCompoundChange : public SceneSleep,
                                 public testing::WithParamInterface<CompoundChange> {};
} // namespace

static void CreatePivotOnA(CompoundContext& ctx) {
  WakeContext pivotContext{.scene = ctx.scene, .actor = ctx.a};
  CreatePivotAtCenterOfMass(pivotContext);
}

// Joins B to A at A's center of mass.
static void JoinBToA(CompoundContext& ctx) {
  RigidSphericalJointConstraintParams params;
  params.actorA = ctx.a->GetHandle();
  params.actorB = ctx.b->GetHandle();
  params.localPosA = ctx.a->GetRigidCenterOfMassLocal(test::ExpectOK{});
  params.localPosB = ctx.b->GetRootTransform().TransformPointInverse(
      ctx.a->GetRootTransform().TransformPoint(params.localPosA));
  ctx.joint = ctx.scene->CreateRigidSphericalJointConstraint(params, test::ExpectOK{});
}

// Capture settles pending compound maintenance, and the following steps replay exactly.
TEST_P(SceneSleepCompoundChange, RestoreStateRepeatsStepAfterCapture) {
  CompoundChange const& change = GetParam();
  Actor* a = CreateTestActor(ActorType::Rigid);
  real const aTop = a->GetAabbWorld(test::ExpectOK{}).GetMax()[1];
  Actor* b = CreateTestActor(ActorType::Rigid, change.isBOnTopOfA ? aTop + 0.005_r : 0.02_r);
  if (!change.isBOnTopOfA) {
    b->SetRootTransform(
        TransformRT{b->GetRootTransform().GetTranslation() + Real3{0.3_r, 0_r, 0_r}},
        test::ExpectOK{});
  }
  Actor* farActor = CreateTestActor(ActorType::Rigid);
  farActor->SetRootTransform(
      TransformRT{farActor->GetRootTransform().GetTranslation() + Real3{2_r, 0_r, 0_r}},
      test::ExpectOK{});
  CompoundContext context{.scene = _scene, .a = a, .b = b};
  if (change.setup) {
    change.setup(context);
  }
  for (int i = 0; IsAwake(a) || IsAwake(b) || IsAwake(farActor); ++i) {
    ASSERT_LT(i, kMaxStepsToSleep);
    Step();
  }
  change.apply(context);
  StateHandle const captured = _scene->CaptureState(test::ExpectOK{});
  DynamicArray<DynamicArray<ActorReplayState>> steps;
  do {
    ASSERT_LT(isize(steps), kMaxStepsToSleep);
    Step();
    steps.push_back(CaptureReplayState({a, b, farActor}));
  } while (IsAwake(a));
  StateHandle const afterSteps = _scene->CaptureState(test::ExpectOK{});

  _scene->RestoreState(captured, /*releaseImmediately=*/true, test::ExpectOK{});

  auto const& reg = GetRegistry();
  EXPECT_FALSE(reg.all_of<TagIslandCompositionChanged>(GetIsland(a)));
  EXPECT_FALSE(reg.all_of<TagIslandCompositionChanged>(GetIsland(b)));
  EXPECT_FALSE(reg.all_of<TagIslandCompositionChanged>(GetIsland(farActor)));
  for (int i = 0; i < isize(steps); ++i) {
    Step();
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({a, b, farActor}, steps[i]));
    EXPECT_FALSE(IsAwake(farActor));
  }
  StateHandle const afterRepeatedSteps = _scene->CaptureState(test::ExpectOK{});
  EXPECT_TRUE(_scene->IsEqualState(afterSteps, afterRepeatedSteps));
}

INSTANTIATE_TEST_SUITE_P(
    AllChanges,
    SceneSleepCompoundChange,
    testing::Values(
        // A joins a new compound, which leaves B alone in the island.
        CompoundChange{.name = "CompoundCreated", .isBOnTopOfA = true, .apply = CreatePivotOnA},
        // B joins A's compound, from another island.
        CompoundChange{.name = "CompoundGrew", .setup = CreatePivotOnA, .apply = JoinBToA},
        // A's compound is rebuilt without B.
        CompoundChange{
            .name = "CompoundRebuilt",
            .setup =
                [](CompoundContext& ctx) {
                  CreatePivotOnA(ctx);
                  JoinBToA(ctx);
                },
            .apply = [](CompoundContext& ctx) { ctx.scene->DestroyConstraint(ctx.joint); }}),
    [](testing::TestParamInfo<CompoundChange> const& info) { return info.param.name; });

namespace {
class SceneSleepReplay : public SceneSleep, public testing::WithParamInterface<ActorType> {};
} // namespace

TEST_P(SceneSleepReplay, RestoreStateRepeatsNumericalStateAndSleepTiming) {
  constexpr std::array<double, 3> timeSteps{0.01, 0.0075, 0.0125};
  Actor* actor = CreateTestActor(GetParam());
  StateHandle const moving = _scene->CaptureState(test::ExpectOK{});
  DynamicArray<DynamicArray<ActorReplayState>> movingSteps;
  for (double dt : timeSteps) {
    _scene->Step(dt);
    movingSteps.push_back(CaptureReplayState({actor}));
  }
  _scene->RestoreState(moving, true, test::ExpectOK{});
  int movingStep = 0;
  for (double dt : timeSteps) {
    _scene->Step(dt);
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor}, movingSteps[movingStep++]));
  }
  sleep::WakeUp(GetRegistry(), GetIsland(actor));
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  StateHandle const sleeping = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(sleeping));
  auto const asleep = CaptureReplayState({actor});
  sleep::WakeUp(GetRegistry(), GetIsland(actor));
  StateHandle const awake = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(awake));
  ASSERT_TRUE(IsAwake(actor));

  DynamicArray<DynamicArray<ActorReplayState>> steps;
  for (int i = 0; IsAwake(actor); ++i) {
    ASSERT_LT(i, kMaxStepsToSleep);
    _scene->Step(timeSteps[i % timeSteps.size()]);
    steps.push_back(CaptureReplayState({actor}));
  }
  for (int checkpoint = 0; checkpoint < 2; ++checkpoint) {
    _scene->RestoreState(sleeping, false, test::ExpectOK{});
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor}, asleep));
    _scene->RestoreState(awake, false, test::ExpectOK{});
    for (int i = 0; i < isize(steps); ++i) {
      _scene->Step(timeSteps[i % timeSteps.size()]);
      ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor}, steps[i]));
    }
    EXPECT_FALSE(IsAwake(actor));
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllActors,
    SceneSleepReplay,
    testing::ValuesIn(GetAllActorTypes()),
    ActorTypeName);

namespace {
struct TestCaptureHeader {
  std::array<char, 4> label;
  uint16_t numCtxTypes;
  uint16_t numEntityTypes;
  uint32_t unused;
  uint64_t dataSize;
};
struct TestComponentHeader {
  SReflect::TypeId id;
  uint64_t entityHash;
  uint32_t dataSize;
  uint32_t count;
};
static_assert(sizeof(TestCaptureHeader) == 24 && sizeof(TestComponentHeader) == 24);

static Span<uint8_t> GetCapturedPayload(DynamicArray<uint8_t>& bytes, SReflect::TypeId type) {
  TestCaptureHeader header;
  std::memcpy(&header, bytes.data(), sizeof(header));
  size_t offset = sizeof(header);
  for (size_t i = 0; i < size_t(header.numCtxTypes) + header.numEntityTypes; ++i) {
    TestComponentHeader block;
    std::memcpy(&block, bytes.data() + offset, sizeof(block));
    offset += sizeof(block);
    if (block.id == type) {
      return MakeSpan(bytes).subspan(offset, block.dataSize);
    }
    offset += block.dataSize;
  }
  return {};
}
} // namespace

TEST_F(SceneSleep, InvalidCaptureHeaderPreservesCapturedState) {
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  DynamicArray<uint8_t> before;
  _scene->CaptureStateToBytes(before, test::ExpectOK{});
  auto const& reg = GetRegistry();
  auto const actorState = CaptureReplayState({actor});
  for (int corruption = 0; corruption < 3; ++corruption) {
    DynamicArray<uint8_t> invalid = before;
    switch (corruption) {
      case 0:
        invalid.clear();
        break;
      case 1:
        invalid.resize(sizeof(TestCaptureHeader) - 1);
        break;
      case 2:
        invalid[0] = 'x';
        break;
    }
    _scene->RestoreStateFromBytes(invalid, test::ExpectNotOK{});
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor}, actorState));
    EXPECT_FALSE(reg.ctx<CWakeUpRequests const>().wakeAll);
    EXPECT_TRUE(reg.ctx<CWakeUpRequests const>().regions.empty());
    DynamicArray<uint8_t> after;
    _scene->CaptureStateToBytes(after, test::ExpectOK{});
    EXPECT_TRUE(capture::IsEqualState(reg, before, after));
    EXPECT_FALSE(IsAwake(actor));
  }
  DynamicArray<uint8_t> padded = before;
  padded.resize(padded.size() + 16);
  _scene->RestoreStateFromBytes(padded, test::ExpectOK{});
  ASSERT_NO_FATAL_FAILURE(ExpectReplayState({actor}, actorState));
  EXPECT_FALSE(reg.ctx<CWakeUpRequests const>().wakeAll);
  EXPECT_TRUE(reg.ctx<CWakeUpRequests const>().regions.empty());
  DynamicArray<uint8_t> after;
  _scene->CaptureStateToBytes(after, test::ExpectOK{});
  EXPECT_TRUE(capture::IsEqualState(reg, before, after));
}

TEST_F(SceneSleep, RestoreStatePreservesUnchangedIslandStorage) {
  Actor* a = CreateTestActor(ActorType::Rigid, 1_r);
  Actor* b = CreateTestActor(ActorType::Rigid, 1_r);
  Actor* unchanged = CreateTestActor(ActorType::Rigid, 1_r);
  StateHandle const captured = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(captured));
  auto& reg = GetRegistry();
  ecs::Entity const unchangedIsland = GetIsland(unchanged);
  auto const preconditioner = reg.get<CIslandPreconditioner const>(unchangedIsland);

  ecs::Entity const member = GetEntity(b->GetHandle());
  island::RemoveActor(reg, member);
  island::AddActor(reg, GetIsland(a), member);
  _scene->RestoreState(captured, false, test::ExpectOK{});

  EXPECT_NE(GetIsland(a), GetIsland(b));
  EXPECT_EQ(unchangedIsland, GetIsland(unchanged));
  EXPECT_EQ(preconditioner.get(), reg.get<CIslandPreconditioner const>(unchangedIsland).get());
}

// Removing a temporary joint rebuilds the auto compound of the remaining joint under a new entity,
// although the captured actors and joints still exist. With sleeping disabled, the captured state
// does not refer to the compound, so the restore succeeds. (With sleeping enabled, the captured
// island layout rejects the restore.)
TEST_F(SceneSleep, RestoreAfterAutoCompoundRebuild) {
  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* a = CreateTestActor(ActorType::Rigid, 1_r);
  Actor* b = CreateTestActor(ActorType::Rigid, 1_r);
  Actor* c = CreateTestActor(ActorType::Rigid, 1_r);
  RigidSphericalJointConstraintParams params;
  params.actorA = a->GetHandle();
  params.actorB = b->GetHandle();
  _scene->CreateRigidSphericalJointConstraint(params, test::ExpectOK{});
  Step();
  StateHandle const captured = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(captured));

  params.actorA = b->GetHandle();
  params.actorB = c->GetHandle();
  Constraint* temporary = _scene->CreateRigidSphericalJointConstraint(params, test::ExpectOK{});
  Step();
  _scene->DestroyConstraint(temporary);
  Step();
  _scene->RestoreState(captured, false, test::ExpectOK{});
  Step();
}

TEST_F(SceneSleep, RestoreStateRejectsRemovedSphericalJoint) {
  _scene->SetGravity(Real3{});
  Actor* a = CreateTestActor(ActorType::Rigid, 1_r);
  Actor* b = CreateTestActor(ActorType::Rigid, 1_r);
  RigidSphericalJointConstraintParams params;
  params.actorA = a->GetHandle();
  params.actorB = b->GetHandle();
  Constraint* joint = _scene->CreateRigidSphericalJointConstraint(params, test::ExpectOK{});
  StateHandle const captured = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(captured));

  _scene->DestroyConstraint(joint);
  Error error;
  _scene->RestoreState(captured, false, error);
  ASSERT_FALSE(error.IsOK());
  // The capture created a compound for the joint, which destroying the joint removed. The captured
  // island snapshot rejects the restore.
  EXPECT_TRUE(std::string_view(error.GetFile()).ends_with("mochi_island.cpp"));
}

TEST_F(SceneSleep, InvalidIslandSnapshotReportsError) {
  _scene->SetGravity(Real3{});
  Actor* a = CreateTestActor(ActorType::Rigid, 1_r);
  Actor* b = CreateTestActor(ActorType::Rigid, 1_r);
  b->SetRootTransform(TransformRT{Real3{2_r, 1_r, 0_r}}, test::ExpectOK{});
  Step(2);
  DynamicArray<uint8_t> before;
  _scene->CaptureStateToBytes(before, test::ExpectOK{});
  auto const& reg = GetRegistry();
  auto const& captured = reg.ctx<CCapturedIslands const>();
  auto const actorState = CaptureReplayState({a, b});
  ASSERT_EQ(2, captured.snapshot->numMembers.size());
  for (int corruption = 0; corruption < 8; ++corruption) {
    CCapturedIslands malformed;
    malformed.snapshot = captured.snapshot;
    auto& snapshot = *malformed.snapshot;
    switch (corruption) {
      case 0:
        snapshot.numMembers[0] = -1;
        break;
      case 1:
        ++snapshot.numMembers[0];
        break;
      case 2:
        snapshot.members[1] = snapshot.members[0];
        break;
      case 3:
        snapshot.members[0] = entt::null;
        break;
      case 4:
        snapshot.restSteps[0] = -1;
        break;
      case 5:
        snapshot.globalIsland = 2;
        break;
      case 6:
        snapshot.restPoseSizes[0] = -1;
        break;
      case 7:
        // Larger than the captured rest poses.
        snapshot.restPoseSizes[0] = 1;
        break;
    }
    auto bytes = SReflect::ToBytes(malformed);
    DynamicArray<uint8_t> invalid = before;
    auto const payload = GetCapturedPayload(invalid, SReflect::GetTypeId<CCapturedIslands>());
    ASSERT_EQ(payload.size(), bytes.size());
    std::ranges::copy(bytes, payload.begin());
    _scene->RestoreStateFromBytes(invalid, test::ExpectNotOK{});
    EXPECT_TRUE(reg.ctx<CWakeUpRequests const>().wakeAll);
    _scene->RestoreStateFromBytes(before, test::ExpectOK{});
    ASSERT_NO_FATAL_FAILURE(ExpectReplayState({a, b}, actorState));
    EXPECT_FALSE(reg.ctx<CWakeUpRequests const>().wakeAll);
  }
}

TEST_F(SceneSleep, LateRestoreFailureQueuesRecoveryWake) {
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  DynamicArray<uint8_t> captured;
  _scene->CaptureStateToBytes(captured, test::ExpectOK{});
  DynamicArray<uint8_t> invalid = captured;
  auto const payload = GetCapturedPayload(invalid, SReflect::GetTypeId<CWakeUpRequests>());
  uint64_t const invalidRegionCount = 1;
  ASSERT_EQ(sizeof(bool) + sizeof(invalidRegionCount), payload.size());
  std::memcpy(payload.data() + sizeof(bool), &invalidRegionCount, sizeof(invalidRegionCount));
  _scene->RestoreStateFromBytes(invalid, test::ExpectNotOK{});
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_TRUE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
  Step();
  EXPECT_TRUE(IsAwake(actor));
  _scene->RestoreStateFromBytes(captured, test::ExpectOK{});
  EXPECT_FALSE(IsAwake(actor));
  EXPECT_FALSE(GetRegistry().ctx<CWakeUpRequests const>().wakeAll);
}

TEST_F(SceneSleep, RestoreFromSameConstructionPreparesPendingCompounds) {
  Scene* source = _mochiContext->CreateScene("Source");
  Scene* target = _mochiContext->CreateScene("Target");
  MOCHI_DEFER(_mochiContext->DestroyScene(source));
  MOCHI_DEFER(_mochiContext->DestroyScene(target));
  ShapeHandle const shape = CreateCubeShape(0.2_r);
  auto const create = [&](Scene* scene) {
    test::SetSceneIntegrationMethod(scene, IntegrationMethod::BackwardEuler);
    scene->SetGravity(Real3{});
    scene->SetSleepParams({.canSleep = true}, test::ExpectOK{});
    RigidActorParams params;
    params.shape = shape;
    params.colliderType = ColliderType::Box;
    Actor* actor = scene->CreateRigidActor(params, test::ExpectOK{});
    WakeContext pivot{.scene = scene, .actor = actor};
    CreatePivotAtCenterOfMass(pivot);
    return actor;
  };
  Actor* a = create(source);
  Actor* b = create(target);
  auto const& targetReg = test::GetRegistry(target);
  ASSERT_FALSE(targetReg.view<TagEnsureEntityInCompound>().empty());
  DynamicArray<uint8_t> bytes;
  source->CaptureStateToBytes(bytes, test::ExpectOK{});
  DynamicArray<uint8_t> invalid = bytes;
  invalid[0] = 'x';
  target->RestoreStateFromBytes(invalid, test::ExpectNotOK{});
  EXPECT_FALSE(targetReg.view<TagEnsureEntityInCompound>().empty());
  ecs::Entity const targetActor = mochi::GetEntity(targetReg, b->GetHandle(), test::ExpectOK{});
  EXPECT_FALSE(targetReg.all_of<CGroupMemberInfo>(targetActor));
  target->RestoreStateFromBytes(bytes, test::ExpectOK{});
  EXPECT_TRUE(targetReg.view<TagEnsureEntityInCompound>().empty());
  EXPECT_TRUE(targetReg.all_of<CGroupMemberInfo>(
      mochi::GetEntity(targetReg, b->GetHandle(), test::ExpectOK{})));
  for (double dt : {0.01, 0.0075, 0.0125}) {
    source->Step(dt);
    target->Step(dt);
    auto const expected = GetAllDofValues(a);
    auto const actual = GetAllDofValues(b);
    ASSERT_EQ(expected.size(), actual.size());
    EXPECT_EQ(0, std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(real)));
    DynamicArray<uint8_t> sourceBytes, targetBytes;
    source->CaptureStateToBytes(sourceBytes, test::ExpectOK{});
    target->CaptureStateToBytes(targetBytes, test::ExpectOK{});
    EXPECT_TRUE(capture::IsEqualState(targetReg, sourceBytes, targetBytes));
  }
}

/***************************************************************************************************
  Static actors
*/

TEST_F(SceneSleep, CaptureCompletesCompositionAndTaggedWakeRequests) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  Actor* staticBox = CreateStaticBox(Real3{5_r, 0_r, 5_r}, 0.2_r);
  for (int entryPoint = 0; entryPoint < 3; ++entryPoint) {
    ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
    auto& reg = GetRegistry();
    ecs::Entity const island = GetIsland(actor);
    if (entryPoint != 1) {
      reg.emplace_or_replace<TagIslandCompositionChanged>(island);
    }
    if (entryPoint != 0) {
      sleep::WakeUp(reg, island);
    }
    sleep::WakeUp(reg, GetEntity(staticBox->GetHandle()));
    ASSERT_EQ(entryPoint != 0, reg.all_of<TagWakeUp>(island));
    sleep::WakeAll(reg);
    auto const numRegions = reg.ctx<CWakeUpRequests const>().regions.size();
    ASSERT_GT(numRegions, 0);
    auto const dofs = GetAllDofValues(actor);
    auto const transform = actor->GetRootTransform();
    auto const linearVelocity = actor->GetLinearVelocity(test::ExpectOK{});
    auto const angularVelocity = actor->GetAngularVelocity(test::ExpectOK{});
    double const time = _scene->GetTotalSimulationTime();
    if (entryPoint == 0) {
      StateHandle const state = _scene->CaptureState(test::ExpectOK{});
      _scene->ReleaseState(state);
    } else if (entryPoint == 1) {
      DynamicArray<uint8_t> bytes;
      _scene->CaptureStateToBytes(bytes, test::ExpectOK{});
    } else {
      capture::CaptureStateToJson(reg, false, test::ExpectOK{});
    }
    EXPECT_TRUE(reg.view<TagIslandCompositionChanged>().empty());
    EXPECT_TRUE(reg.view<TagWakeUp>().empty());
    EXPECT_TRUE(IsAwake(actor));
    EXPECT_EQ(0, reg.get<CIslandSleepState const>(island).numConsecutiveRestSteps);
    EXPECT_EQ(numRegions, reg.ctx<CWakeUpRequests const>().regions.size());
    EXPECT_TRUE(reg.ctx<CWakeUpRequests const>().wakeAll);
    EXPECT_EQ(dofs, GetAllDofValues(actor));
    EXPECT_EQ(transform.GetTranslation(), actor->GetRootTransform().GetTranslation());
    EXPECT_EQ(transform.GetRotation().ToReal4(), actor->GetRootTransform().GetRotation().ToReal4());
    EXPECT_EQ(linearVelocity, actor->GetLinearVelocity(test::ExpectOK{}));
    EXPECT_EQ(angularVelocity, actor->GetAngularVelocity(test::ExpectOK{}));
    EXPECT_EQ(time, _scene->GetTotalSimulationTime());
  }
}

TEST_F(SceneSleep, CaptureCompletesPendingCompoundCreationGrowthAndRebuilding) {
  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* a = CreateTestActor(ActorType::Rigid, 1_r);
  Actor* b = CreateTestActor(ActorType::Rigid, 1_r);
  b->SetRootTransform(TransformRT{Real3{2_r, 1_r, 0_r}}, test::ExpectOK{});
  Step(2);
  a->SetVelocity(Real3{}, Real3{0_r, 0.1_r, 0_r}, test::ExpectOK{});
  WakeContext pivot{.scene = _scene, .actor = a};
  CreatePivotAtCenterOfMass(pivot);
  pivot.constraint->SetTargetPosition(
      a->GetRootTransform().GetTranslation() + Real3{0.01_r, 0_r, 0_r}, test::ExpectOK{});
  Constraint* joint = nullptr;
  auto& reg = GetRegistry();
  for (int change = 0; change < 3; ++change) {
    if (change == 1) {
      RigidSphericalJointConstraintParams params;
      params.actorA = a->GetHandle();
      params.actorB = b->GetHandle();
      params.localPosA = a->GetRigidCenterOfMassLocal(test::ExpectOK{});
      params.localPosB = b->GetRootTransform().TransformPointInverse(
          a->GetRootTransform().TransformPoint(params.localPosA));
      joint = _scene->CreateRigidSphericalJointConstraint(params, test::ExpectOK{});
    } else if (change == 2) {
      _scene->DestroyConstraint(joint);
    }
    if (change == 2) {
      ecs::Entity const compound = reg.get<CGroupMemberInfo const>(GetEntity(a->GetHandle())).group;
      ASSERT_TRUE(reg.all_of<TagGlobalDofsChanged>(compound));
    } else {
      ASSERT_FALSE(reg.view<TagEnsureEntityInCompound>().empty());
    }
    auto const aDofs = GetAllDofValues(a);
    auto const bDofs = GetAllDofValues(b);
    ecs::Entity const pivotEntity = GetEntity(pivot.constraint->GetHandle());
    auto const oldTarget =
        reg.get<CConstraintTarget<Real3, TimeStep::StageStart> const>(pivotEntity).value;
    auto const target =
        reg.get<CConstraintTarget<Real3, TimeStep::Current> const>(pivotEntity).value;
    bool const targetApplied =
        reg.get<CConstraintPrescribedMotion const>(pivotEntity).newTargetApplied;
    double const time = _scene->GetTotalSimulationTime();
    StateHandle const before = _scene->CaptureState(test::ExpectOK{});
    EXPECT_TRUE(reg.view<TagEnsureEntityInCompound>().empty());
    EXPECT_TRUE(reg.view<TagIslandCompositionChanged>().empty());
    EXPECT_TRUE(reg.view<TagWakeUp>().empty());
    EXPECT_TRUE(reg.all_of<CGroupMemberInfo>(GetEntity(a->GetHandle())));
    EXPECT_EQ(change == 1, reg.all_of<CGroupMemberInfo>(GetEntity(b->GetHandle())));
    EXPECT_EQ(aDofs, GetAllDofValues(a));
    EXPECT_EQ(bDofs, GetAllDofValues(b));
    EXPECT_EQ(
        oldTarget,
        (reg.get<CConstraintTarget<Real3, TimeStep::StageStart> const>(pivotEntity).value));
    EXPECT_EQ(
        target, (reg.get<CConstraintTarget<Real3, TimeStep::Current> const>(pivotEntity).value));
    EXPECT_EQ(
        targetApplied, reg.get<CConstraintPrescribedMotion const>(pivotEntity).newTargetApplied);
    EXPECT_EQ(time, _scene->GetTotalSimulationTime());

    for (double dt : {0.01, 0.0075, 0.0125}) {
      _scene->Step(dt);
    }
    auto const expectedA = GetAllDofValues(a);
    auto const expectedB = GetAllDofValues(b);
    StateHandle const after = _scene->CaptureState(test::ExpectOK{});
    _scene->RestoreState(before, true, test::ExpectOK{});
    for (double dt : {0.01, 0.0075, 0.0125}) {
      _scene->Step(dt);
    }
    auto const repeatedA = GetAllDofValues(a);
    auto const repeatedB = GetAllDofValues(b);
    ASSERT_EQ(expectedA.size(), repeatedA.size());
    ASSERT_EQ(expectedB.size(), repeatedB.size());
    EXPECT_EQ(0, std::memcmp(expectedA.data(), repeatedA.data(), expectedA.size() * sizeof(real)));
    EXPECT_EQ(0, std::memcmp(expectedB.data(), repeatedB.data(), expectedB.size() * sizeof(real)));
    StateHandle const repeated = _scene->CaptureState(test::ExpectOK{});
    EXPECT_TRUE(_scene->IsEqualState(after, repeated));
    _scene->ReleaseState(after);
    _scene->ReleaseState(repeated);
  }
}

namespace {
class CapturedCompoundDifferentiability : public SceneSleep,
                                          public testing::WithParamInterface<bool> {};
} // namespace

TEST_P(CapturedCompoundDifferentiability, InitializesExistingCompound) {
  _scene->SetSleepParams({.canSleep = false}, test::ExpectOK{});
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, 1_r);
  WakeContext pivot{.scene = _scene, .actor = actor};
  CreatePivotAtCenterOfMass(pivot);
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(state));
  auto const& reg = GetRegistry();
  ecs::Entity const entity = GetEntity(actor->GetHandle());
  ecs::Entity const compound = reg.get<CGroupMemberInfo const>(entity).group;
  if (GetParam()) {
    Step();
    ASSERT_FALSE(reg.all_of<TagGlobalDofsChanged>(compound));
  }

  MakeSceneDifferentiableInternal(_scene, test::ExpectOK{});
  ASSERT_TRUE((reg.all_of<CActorDiffInputInfo, CDiffInputOffset>(compound)));
  EXPECT_EQ(
      reg.get<CActorDiffInputInfo const>(entity).dofsSize,
      reg.get<CActorDiffInputInfo const>(compound).dofsSize);
  EXPECT_TRUE(reg.all_of<TagGlobalDofsChanged>(compound));
  _scene->RestoreState(state, false, test::ExpectOK{});
  Step();
}

INSTANTIATE_TEST_SUITE_P(
    BeforeDifferentiation,
    CapturedCompoundDifferentiability,
    testing::Bool(),
    [](testing::TestParamInfo<bool> const& info) {
      return info.param ? "AfterStep" : "BeforeFirstStep";
    });

TEST_F(SceneSleep, AddingStaticActorNearbyWakesActor) {
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  // A box of the same size, just beside the actor.
  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  CreateStaticBox(Real3{aabb.GetMax()[0] + 0.001_r, 0_r, aabb.GetMin()[2]}, aabb.GetSize()[0]);
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, MovingStaticActorNearbyWakesActor) {
  Actor* farBox = CreateStaticBox(Real3{5_r, 0_r, 5_r}, 0.2_r);
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  Step();

  sleep::ForceSleep(GetRegistry(), GetIsland(actor));
  Step();
  EXPECT_FALSE(IsAwake(actor));

  // A static actor moving to be near the dynamic actor wakes it up.
  farBox->SetRootTransform(
      TransformRT{Real3{aabb.GetMax()[0] + 0.001_r, 0_r, aabb.GetMin()[2]}}, test::ExpectOK{});
  Step();
  EXPECT_TRUE(IsAwake(actor));

  sleep::ForceSleep(GetRegistry(), GetIsland(actor));
  Step();
  EXPECT_FALSE(IsAwake(actor));

  // A static actor moving away from the dynamic actor wakes it up.
  farBox->SetRootTransform(TransformRT{Real3{5_r, 0_r, 5_r}}, test::ExpectOK{});
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, ChangingDistantStaticActorLeavesActorAsleep) {
  Actor* farBox = CreateStaticBox(Real3{5_r, 0_r, 5_r}, 0.2_r);
  auto const shape = _mochiContext->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, test::ExpectOK{});
  MOCHI_DEFER(_mochiContext->ReleaseShape(shape));
  RigidActorParams params;
  params.isStatic = true;
  params.shape = shape;
  params.worldFromLocal = TransformRT{Real3{0_r, -10_r, 0_r}};
  Actor* farPlane = _scene->CreateRigidActor(params, test::ExpectOK{});
  Actor const* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  farBox->SetContactParams(farBox->GetContactParams(test::ExpectOK{}), test::ExpectOK{});
  farBox->SetRootTransform(TransformRT{Real3{6_r, 0_r, 6_r}}, test::ExpectOK{});
  Step();
  EXPECT_FALSE(IsAwake(actor));

  farPlane->SetRootTransform(
      TransformRT{Quaternion::RotationY(0.5_r), Real3{0_r, -10_r, 0_r}}, test::ExpectOK{});
  Step();
  EXPECT_FALSE(IsAwake(actor));
}

TEST_F(SceneSleep, AddingStaticArticulatedLinkNearbyWakesActor) {
  _scene->SetGravity(Real3{});
  Actor const* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));

  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  Actor* articulation = CreateStaticArticulatedBox(
      Real3{aabb.GetMax()[0] + 0.001_r, aabb.GetMin()[1], aabb.GetMin()[2]}, aabb.GetSize()[0]);
  auto const links = articulation->GetNestedLinkActors(test::ExpectOK{});
  ASSERT_EQ(1, links.size());
  Actor const* link = _scene->GetActor(links[0]);
  ASSERT_NE(nullptr, link);
  EXPECT_TRUE(link->IsStatic());
  EXPECT_EQ(GetIsland(articulation), GetIsland(link));
  EXPECT_NE(GetIsland(actor), GetIsland(link));

  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, ChangingStaticArticulatedLinkContactWakesActor) {
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  Actor* articulation = CreateStaticArticulatedBox(
      Real3{aabb.GetMax()[0] + 0.001_r, aabb.GetMin()[1], aabb.GetMin()[2]}, aabb.GetSize()[0]);
  Actor* link = _scene->GetActor(articulation->GetNestedLinkActors(test::ExpectOK{})[0]);
  ASSERT_NE(nullptr, link);
  ASSERT_TRUE(link->IsStatic());
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));

  auto params = link->GetContactParams(test::ExpectOK{});
  params.coulombFrictionCoefficient = 0_r;
  link->SetContactParams(params, test::ExpectOK{});
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, MovingStaticArticulatedLinkNearbyWakesActor) {
  _scene->SetGravity(Real3{});
  Actor* articulation = CreateStaticArticulatedBox(Real3{5_r, 1_r, 5_r}, 0.2_r);
  Actor const* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));

  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  articulation->SetRootTransform(
      TransformRT{Real3{aabb.GetMax()[0] + 0.001_r, aabb.GetMin()[1], aabb.GetMin()[2]}},
      test::ExpectOK{});
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

TEST_F(SceneSleep, DestroyingStaticArticulatedLinkWakesActor) {
  _scene->SetGravity(Real3{});
  Actor* actor = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/1_r);
  Aabb const aabb = actor->GetAabbWorld(test::ExpectOK{});
  Actor* articulation = CreateStaticArticulatedBox(
      Real3{aabb.GetMax()[0] + 0.001_r, aabb.GetMin()[1], aabb.GetMin()[2]}, aabb.GetSize()[0]);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));

  _scene->DestroyActor(articulation);
  Step();
  EXPECT_TRUE(IsAwake(actor));
}

/***************************************************************************************************
  Zero step
*/

// Step(0.0) reproduces the forces of the last step and leaves the sleep state as it found it, so
// the next step resumes as if Step(0.0) had not been called.
TEST_F(SceneSleep, ZeroStepPreservesSleepState) {
  Actor* sleeper = CreateTestActor(ActorType::Rigid);
  sleeper->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(sleeper));
  // High enough to stay awake, and in its own island, for the rest of the test.
  Actor* faller = CreateTestActor(ActorType::Rigid, /*bottomHeight=*/3_r);
  // Step(0.0) assembles forces only if a registered query requires it.
  ASSERT_TRUE(faller->IsQuerySupported(QueryType::TotalContactForce));
  faller->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  auto& reg = GetRegistry();
  std::map<ecs::Entity, ColumnVector<real>> residuals;
  std::mutex mutex;
  island::SetTestCallback_AssembledResidual(
      reg, [&](ecs::Entity island, ColumnVectorView<real const> residual) {
        std::scoped_lock lock(mutex);
        residuals[island] = residual;
      });
  MOCHI_DEFER(island::SetTestCallback_AssembledResidual(reg, {}));
  Step();
  ASSERT_FALSE(IsAwake(sleeper));
  ASSERT_TRUE(IsAwake(faller));
  ASSERT_NE(GetIsland(sleeper), GetIsland(faller));
  ASSERT_EQ(1u, residuals.count(GetIsland(faller)));
  EXPECT_EQ(0u, residuals.count(GetIsland(sleeper))) << "A step does not solve sleeping islands";

  auto const getRestSteps = [&](Actor const* actor) {
    return reg.get<CIslandSleepState const>(GetIsland(actor)).numConsecutiveRestSteps;
  };
  ColumnVector<real> const forces = residuals.at(GetIsland(faller));
  int const sleeperRestSteps = getRestSteps(sleeper);
  int const fallerRestSteps = getRestSteps(faller);
  residuals.clear();
  // Step(0.0) must recompute the sleeper's contact force, not keep the one of its last solve.
  reg.get<CQueryActorContactForces>(GetEntity(sleeper->GetHandle())).Clear();

  _scene->Step(0.0);

  ASSERT_EQ(1u, residuals.count(GetIsland(faller)));
  ColumnVector<real> const& zeroStepForces = residuals.at(GetIsland(faller));
  ASSERT_EQ(isize(forces), isize(zeroStepForces));
  for (int i = 0; i < isize(forces); ++i) {
    EXPECT_EQ(forces[i], zeroStepForces[i]) << "DOF " << i;
  }
  EXPECT_EQ(1u, residuals.count(GetIsland(sleeper))) << "Step(0.0) must evaluate sleeping islands";
  // Including the sleeper's contact with the ground, which supports its weight.
  real const weight = sleeper->GetMass(test::ExpectOK{}) * Norm(_scene->GetGravity());
  EXPECT_NEAR(weight, sleeper->GetContactForceWorld(test::ExpectOK{})[1], 0.05_r * weight);
  EXPECT_FALSE(IsAwake(sleeper));
  EXPECT_TRUE(IsAwake(faller));
  EXPECT_EQ(sleeperRestSteps, getRestSteps(sleeper));
  EXPECT_EQ(fallerRestSteps, getRestSteps(faller));
  EXPECT_FALSE(reg.ctx<CWakeUpRequests const>().wakeAll);

  Step();
  EXPECT_FALSE(IsAwake(sleeper)) << "Step(0.0) must not wake sleeping islands";
}

// The temporary capture used for force queries completes a pending wake without advancing actor
// state or time.
TEST_F(SceneSleep, ZeroStepCompletesPendingWakeRequests) {
  Actor* actor = CreateTestActor(ActorType::Rigid);
  ASSERT_NO_FATAL_FAILURE(StepUntilAsleep(actor));
  auto const query = actor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  ASSERT_TRUE(GetRegistry().all_of<TagWakeUp>(GetIsland(actor)));
  auto const dofs = GetAllDofValues(actor);
  double const time = _scene->GetTotalSimulationTime();

  _scene->Step(0.0);
  EXPECT_TRUE(IsAwake(actor));
  EXPECT_FALSE(GetRegistry().all_of<TagWakeUp>(GetIsland(actor)));
  EXPECT_EQ(
      0, GetRegistry().get<CIslandSleepState const>(GetIsland(actor)).numConsecutiveRestSteps);
  EXPECT_EQ(dofs, GetAllDofValues(actor));
  EXPECT_EQ(time, _scene->GetTotalSimulationTime());
  real const weight = actor->GetMass(test::ExpectOK{}) * Norm(_scene->GetGravity());
  EXPECT_NEAR(weight, actor->GetContactForceWorld(test::ExpectOK{})[1], 0.01_r * weight);

  Step();
  EXPECT_TRUE(IsAwake(actor));
  actor->CancelQuery(query);
}
