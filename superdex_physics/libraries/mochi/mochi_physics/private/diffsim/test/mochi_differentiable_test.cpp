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
#include <mochi_physics/diffsim/mochi_diffsim.h>
#include <mochi_physics/diffsim/mochi_gradient_conversion.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/src/mochi_articulated_body.h>
#include <mochi_physics/src/mochi_contact_anchors.h>
#include <mochi_physics/src/mochi_differentiable.h>
#include <mochi_physics/src/mochi_rigid.h>

#include <array>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

using namespace mochi;
using namespace mochi::diffsim;
using namespace mochi::test;

namespace {
struct ActorData {
  Actor* ptr{};
  ActorType type{};
  int dofsOffset{};
  int dofsSize{};
  int poseOffset{};
  int poseSize{};
  int inputOffset{};
  int inputSize{};
  DynamicArray<int> forceDofs;
};
} // namespace

using LossEvalFn = real (*)(Actor const*);
using GradientEvalFn = void (*)(Actor*);
using LossAndGradientEvalPair = std::pair<LossEvalFn, GradientEvalFn>;

namespace {
real constexpr kDt = 0.01_r;

// Single precision cannot reach the forward tolerance of TightenForwardSolver. Its gradient tests
// use these forward solver settings.
real constexpr kSinglePrecisionSolverAbsTol = 1e-3_r;
int constexpr kSolverMaxIter = MOCHI_USE_DOUBLE_PRECISION ? kGradientTestSolverMaxIter : 15;

Real3 constexpr kPosRef{1.4_r, -0.7_r, 0.5_r};

Quaternion const kRotRef = Quaternion::FromRotationVector(Real3{-0.8_r, -0.2_r, 0.3_r});

struct TestParams {
  // Test params
  real tol = 1e-2_r;
  real gradEpsFiniteDiff = kEpsFiniteDiff;
  real controlSpeed = 0_r;
  real forceSpeed = 1_r;
  Span<real const> timeSteps{};
  bool checkInitialVelocity = true;
  // Forward simulation solver params
  int solverMaxIter = kSolverMaxIter;
  VerbosityLevel simVerbosity = NonLinearSolverParams{}.verbosity;
  // Back propagation solver params
  VerbosityLevel diffVerbosity = BackPropagationSolverParams{}.verbosity;
};
} // namespace

static Real3 ActorComDisplacementToRef(Actor const* actor) {
  auto pos = actor->GetCenterOfMassTransform(test::ExpectOK{}).GetTranslation();
  return pos - kPosRef;
}

static real LastStepTranslationErrorLoss(Actor const* target) {
  auto disp = ActorComDisplacementToRef(target);
  return 0.5_r * NormSqr(disp);
}

static void LastStepTranslationErrorGradient(Actor* target) {
  auto disp = ActorComDisplacementToRef(target);
  // Gradient in output space: [disp_x, disp_y, disp_z, 0, 0, 0, 0]
  ColumnVector<real, RigidSize::kAll> gradOutput = ColumnVector<real, RigidSize::kAll>::Zero();
  gradOutput.TopRows<RigidSize::kDTrans>(RigidSize::kDTrans) = AsConstView(disp);
  GetCenterOfMassTransformBackward(target, gradOutput, test::ExpectOK{});
}

// A small loss scale. The adjoint solve stops relative to its right-hand side, so the gradient must
// match finite differences at this scale too.
real constexpr kSmallLossScale = 1e-6_r;

static real SmallLastStepTranslationErrorLoss(Actor const* target) {
  return kSmallLossScale * LastStepTranslationErrorLoss(target);
}

static void SmallLastStepTranslationErrorGradient(Actor* target) {
  auto const disp = kSmallLossScale * ActorComDisplacementToRef(target);
  ColumnVector<real, RigidSize::kAll> gradOutput = ColumnVector<real, RigidSize::kAll>::Zero();
  gradOutput.TopRows<RigidSize::kDTrans>(RigidSize::kDTrans) = AsConstView(disp);
  GetCenterOfMassTransformBackward(target, gradOutput, test::ExpectOK{});
}

static Quaternion ActorRotationToRef(Actor const* actor) {
  auto rot = actor->GetCenterOfMassTransform(test::ExpectOK{}).GetRotation();
  return rot * kRotRef.GetConjugate();
}

static real LastStepRotationErrorLoss(Actor const* target) {
  auto rot = ActorRotationToRef(target);
  return -Trace3x3(ToVMatrix3x3(rot));
}

static void LastStepRotationErrorGradient(Actor* target) {
  auto rot = ActorRotationToRef(target);
  auto rotGrad = -lie::DTrMultRotMatDRot(ToVMatrix3x3(rot));
  // Build 6D Lie gradient: [0, 0, 0, rotGrad]
  ColumnVector<real, RigidSize::kDAll> gradLie = ColumnVector<real, RigidSize::kDAll>::Zero();
  gradLie.BottomRows<RigidSize::kDRot>(RigidSize::kDRot) =
      AsColumnVectorView<RigidSize::kDRot>(rotGrad);
  // Convert Lie gradient to 7D output-space gradient (trans + quaternion)
  ColumnVector<real, RigidSize::kAll> gradOutput;
  auto const transform = target->GetCenterOfMassTransform(test::ExpectOK{});
  ConvertRigidGradientLieToQuaternion(transform, gradLie, gradOutput, test::ExpectOK{});
  GetCenterOfMassTransformBackward(target, gradOutput, test::ExpectOK{});
}

static void
ControlAddEps(ActorData const& actor, int dof, real eps, ColumnVectorView<real> outControl) {
  auto actorControl = outControl.MiddleRows(actor.inputOffset, actor.inputSize);
  // Directly perturb rotation vector representation (not Lie delta)
  actorControl[dof] += eps;
}

static DynamicArray<int> GetForceDofs(Actor const* actor, ActorType type, int /* numDofs */) {
  DynamicArray<int> result;
  if (type == ActorType::Articulated) {
    auto const shapeInfo = actor->GetArticulatedShapeInfo(test::ExpectOK{});
    for (auto const& dofs : shapeInfo.dofInfo) {
      if (dofs.GetSize() == 1) {
        result.push_back(dofs.offset);
      }
    }
  }
  return result;
}

Real3 constexpr kContactTorqueWeights{1_r, -2_r, 3_r};

static real LastStepContactTorqueLoss(Actor const* target) {
  return Dot(kContactTorqueWeights, target->GetContactTorqueWorld(test::ExpectOK{}));
}

static void LastStepContactTorqueGradient(Actor* target) {
  GetContactTorqueWorldBackward(target, kContactTorqueWeights, test::ExpectOK{});
}

namespace {
LossAndGradientEvalPair lastStepTranslationError =
    std::make_pair(LastStepTranslationErrorLoss, LastStepTranslationErrorGradient);

LossAndGradientEvalPair lastStepRotationError =
    std::make_pair(LastStepRotationErrorLoss, LastStepRotationErrorGradient);

LossAndGradientEvalPair lastStepContactTorque =
    std::make_pair(LastStepContactTorqueLoss, LastStepContactTorqueGradient);

LossAndGradientEvalPair smallLastStepTranslationError =
    std::make_pair(SmallLastStepTranslationErrorLoss, SmallLastStepTranslationErrorGradient);

// Test fixture for differentiable tests
struct MochiDifferentiableTestParam {
  int numWorkerThreads = 0;
};

// Various parameter combinations
constexpr MochiDifferentiableTestParam kThreadingParams[] = {
    {.numWorkerThreads = 0}, // Single-threaded
#if MOCHI_HAS_THREADS
    {.numWorkerThreads = -1} // Multi-threaded with all available cores.
#endif
};

enum class InitialHistory { PoseOnly, ZeroStepQuery, Quasistatic };

// Class to handle the differentiable Mochi scene
class MochiDifferentiable : public MochiSceneTestBase,
                            public ::testing::WithParamInterface<MochiDifferentiableTestParam> {
 public:
  void SetUp() override {
    // Setup number of worker threads.
    _numWorkerThreads = GetParam().numWorkerThreads;

    // Call down
    MochiSceneTestBase::SetUp();

    // Back-propagation requires backward Euler.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  }

 protected:
  // Helper function for debugging
  void SetVerbosity(VerbosityLevel verbosity) {
    auto solver = _scene->GetSolverParams();
    solver.nonLinearSolver.verbosity = verbosity;
    _scene->SetSolverParams(solver, test::ExpectOK{});
  }

  // Run a simulation and collect pre- and post-step states.
  void RunSimulation(
      Span<ActorData const> actors,
      int numSteps,
      MatrixView<real const> control,
      MatrixView<real const> externalForces,
      DynamicArray<StateHandle>* statesPre,
      DynamicArray<StateHandle>* statesPost,
      Span<real const> timeSteps = {}) {
    // Initialize the control at step 0
    for (auto const& actor : actors) {
      if (actor.inputSize > 0) {
        ColumnVector<real> targetVel = ColumnVector<real>::Zero(actor.inputSize);
        actor.ptr->SetArticulatedTargetVelocity(targetVel, test::ExpectOK{});
      }
    }

    // Run the simulation, applying control and external forces on each step
    for (int i = 0; i < numSteps; ++i) {
      // Apply control and forces for step i
      for (auto const& actor : actors) {
        if (actor.inputSize > 0) {
          actor.ptr->SetArticulatedTargetPose(
              control.Col(i).MiddleRows(actor.inputOffset, actor.inputSize), test::ExpectOK{});
        }
        if (!actor.forceDofs.empty() && isize(externalForces) > 0) {
          auto forceCol = externalForces.Col(i);
          DynamicArray<real> forceValues(isize(actor.forceDofs));
          for (int d = 0; d < isize(actor.forceDofs); ++d) {
            forceValues[d] = forceCol[actor.dofsOffset + actor.forceDofs[d]];
          }
          actor.ptr->SetExternalForcesOnDofs(actor.forceDofs, forceValues, test::ExpectOK{});
        }
      }
      // If required, capture state AFTER applying control, BEFORE Step()
      if (statesPre) {
        statesPre->push_back(_scene->CaptureState(test::ExpectOK{}));
      }
      _scene->Step(timeSteps.empty() ? kDt : timeSteps[i % isize(timeSteps)]);
      // If required, capture state AFTER Step()
      if (statesPost) {
        statesPost->push_back(_scene->CaptureState(test::ExpectOK{}));
      }
    }
  }

  // Run a gradient consistency test
  void RunGradientConsistencyTest(
      Span<LossAndGradientEvalPair const> lossAndGradientEvalPair,
      Actor* target,
      int numSteps,
      TestParams const& params = {}) {
    // Make the scene differentiable (in case it's not already)
    MakeSceneDifferentiableForPrecision(_scene);

    // Tighten the forward solve. MakeSceneDifferentiable applied DiffSim's other settings.
    if constexpr (MOCHI_USE_DOUBLE_PRECISION) {
      TightenForwardSolver(_scene, params.solverMaxIter);
    } else {
      auto simParams = _scene->GetSolverParams();
      simParams.nonLinearSolver.maxIter = params.solverMaxIter;
      simParams.nonLinearSolver.absTol = kSinglePrecisionSolverAbsTol;
      _scene->SetSolverParams(simParams, test::ExpectOK{});
    }
    // Set the back-propagation solver settings, and validate the finite differences.
    auto diffParams = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
    diffParams.verbosity = params.diffVerbosity;
    diffParams.validateFiniteDiff = true;
    SetBackPropagationSolverParams(_scene, diffParams, test::ExpectOK{});

    // Initialize the actor data
    DynamicArray<ActorData> actors;
    actors.reserve(_scene->GetNumActors());
    int totalDofs = 0;
    int totalPose = 0;
    int totalInput = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (!actor->IsStatic() && !actor->IsNestedLinkActor()) {
        int actorDofs = actor->GetNumDofs();
        int actorPose = actor->GetType() == ActorType::Rigid ? RigidSize::kAll : actorDofs;
        bool const hasController = actor->GetType() == ActorType::Articulated &&
            actor->HasArticulatedPoseController(test::ExpectOK{});
        int actorInput = hasController ? actorDofs : 0;
        auto forceDofs = GetForceDofs(actor, actor->GetType(), actorDofs);
        actors.push_back(
            ActorData{
                actor,
                actor->GetType(),
                totalDofs,
                actorDofs,
                totalPose,
                actorPose,
                totalInput,
                actorInput,
                std::move(forceDofs)});
        totalDofs += actorDofs;
        totalPose += actorPose;
        totalInput += actorInput;
      }
    });

    // Define the control trajectory. Take the initial pose and then perturb.
    Matrix<real> control(totalInput, numSteps);
    for (auto const& actor : actors) {
      if (actor.inputSize > 0) {
        actor.ptr->GetArticulatedPose(
            control.Col(0).MiddleRows(actor.inputOffset, actor.inputSize), test::ExpectOK{});
      }
    }
    for (int j = 0; j < numSteps; ++j) {
      auto amplitude = params.controlSpeed * kDt * static_cast<real>(j);
      control.Col(j) = control.Col(0) + amplitude * ColumnVector<real>::Ones(totalInput);
    }

    // Define the external force trajectory (zero-initialized, then perturb valid force DOFs).
    Matrix<real> externalForces;
    externalForces = Matrix<real>::Zero(totalDofs, numSteps);
    for (int j = 0; j < numSteps; ++j) {
      auto amplitude = params.forceSpeed * kDt * static_cast<real>(j);
      for (auto const& actor : actors) {
        for (int const d : actor.forceDofs) {
          externalForces(actor.dofsOffset + d, j) = amplitude;
        }
      }
    }

    // Capture initial state before any control is applied.
    StateHandle stateInit = _scene->CaptureState(test::ExpectOK{});

    // Run the simulation and collect the states (pre- and post-step)
    DynamicArray<StateHandle> statesPre;
    statesPre.reserve(numSteps);
    DynamicArray<StateHandle> statesPost;
    statesPost.reserve(numSteps);
    auto oldVerbosity = _scene->GetSolverParams().nonLinearSolver.verbosity;
    SetVerbosity(params.simVerbosity);
    RunSimulation(
        actors, numSteps, control, externalForces, &statesPre, &statesPost, params.timeSteps);
    SetVerbosity(oldVerbosity);

    // Prepare for back-propagation.
    ResetBackPropagation(_scene, test::ExpectOK{});

    // Prepare and evaluate the loss gradient at the last step via output backward functions.
    PrepareBackPropagate(
        _scene, statesPost[numSteps - 1], statesPre[numSteps - 1], test::ExpectOK{});
    for (auto const& lossTerm : lossAndGradientEvalPair) {
      lossTerm.second(target);
    }

    // Run back-propagation.
    Matrix<real> gradControl = Matrix<real>::Zero(totalInput, numSteps);
    Matrix<real> gradForce = Matrix<real>::Zero(totalDofs, numSteps);
    for (int i = numSteps; i > 0; --i) {
      if (i != numSteps) {
        PrepareBackPropagate(_scene, statesPost[i - 1], statesPre[i - 1], test::ExpectOK{});
      }
      BackPropagate(_scene, test::ExpectOK{});

      // Extract control gradient via SetArticulatedTargetPoseBackward.
      for (auto const& actor : actors) {
        if (actor.inputSize > 0) {
          auto controlGrad = gradControl.Col(i - 1).MiddleRows(actor.inputOffset, actor.inputSize);
          SetArticulatedTargetPoseBackward(actor.ptr, controlGrad, test::ExpectOK{});
        }
      }

      // Extract force gradient via SetExternalForcesOnDofsBackward.
      for (auto const& actor : actors) {
        if (!actor.forceDofs.empty()) {
          DynamicArray<real> forceGradValues(isize(actor.forceDofs));
          SetExternalForcesOnDofsBackward(
              actor.ptr, actor.forceDofs, forceGradValues, test::ExpectOK{});
          for (int d = 0; d < isize(actor.forceDofs); ++d) {
            gradForce(actor.dofsOffset + actor.forceDofs[d], i - 1) = forceGradValues[d];
          }
        }
      }
    }

    // Extract gradients wrt initial state and velocity via backward functions.
    ColumnVector<real> gradInitState(totalPose);
    ColumnVector<real> gradInitVel(totalDofs);
    for (auto const& actor : actors) {
      auto stateGrad = gradInitState.MiddleRows(actor.poseOffset, actor.poseSize);
      if (actor.type == ActorType::Articulated) {
        auto velGrad = gradInitVel.MiddleRows(actor.dofsOffset, actor.dofsSize);
        SetArticulatedPoseFromJointsBackward(actor.ptr, stateGrad, test::ExpectOK{});
        SetArticulatedJointVelocitiesBackward(actor.ptr, velGrad, test::ExpectOK{});
      } else {
        auto gradLin = gradInitVel.MiddleRows(actor.dofsOffset, RigidSize::kDTrans);
        auto gradAng =
            gradInitVel.MiddleRows(actor.dofsOffset + RigidSize::kDTrans, RigidSize::kDRot);
        SetCenterOfMassTransformBackward(actor.ptr, stateGrad, test::ExpectOK{});
        SetVelocityBackward(actor.ptr, gradLin, gradAng, test::ExpectOK{});
      }
    }

    auto evalObjective = [&]() -> real {
      real objective = 0_r;
      for (auto const& lossTerm : lossAndGradientEvalPair) {
        objective += lossTerm.first(target);
      }
      return objective;
    };

    auto compare = [&](ColumnVectorView<real const> a, ColumnVectorView<real const> b) {
      if (a.empty()) {
        return;
      }
      auto normA = a.Norm();
      auto normB = b.Norm();
      ColumnVector<real> diff = a - b;
      auto normDiff = diff.Norm();
      EXPECT_NEAR(normDiff / Max(normA, normB), 0_r, params.tol);
    };

    MakeSceneNotDifferentiable(_scene, test::ExpectOK{});

    // Obtain gradient wrt initial state by finite differences
    [[maybe_unused]] real objective = evalObjective();
    ColumnVector<real> testGradientInitialState(totalPose);
    for (auto const& actor : actors) {
      auto actorAddEpsFn = GetActorAddEpsFn(actor.type);
      for (int j = 0; j < actor.poseSize; ++j) {
        _scene->RestoreState(stateInit, false, test::ExpectOK{});
        actorAddEpsFn(actor.ptr, j, params.gradEpsFiniteDiff);
        RunSimulation(
            actors, numSteps, control, externalForces, nullptr, nullptr, params.timeSteps);
        real objectiveP = evalObjective();
        _scene->RestoreState(stateInit, false, test::ExpectOK{});
        actorAddEpsFn(actor.ptr, j, -params.gradEpsFiniteDiff);
        RunSimulation(
            actors, numSteps, control, externalForces, nullptr, nullptr, params.timeSteps);
        real objectiveM = evalObjective();
        testGradientInitialState[actor.poseOffset + j] =
            (objectiveP - objectiveM) / (2_r * params.gradEpsFiniteDiff);
      }
    }
    compare(gradInitState, testGradientInitialState);

    // Obtain gradient wrt initial velocity by finite differences
    ColumnVector<real> testGradientInitialVelocity(totalDofs);
    for (auto const& actor : actors) {
      if (!params.checkInitialVelocity) {
        continue;
      }
      auto actorAddVelEpsFn = GetActorAddVelEpsFn(actor.type);
      for (int j = 0; j < actor.dofsSize; ++j) {
        _scene->RestoreState(stateInit, false, test::ExpectOK{});
        actorAddVelEpsFn(actor.ptr, j, params.gradEpsFiniteDiff);
        RunSimulation(
            actors, numSteps, control, externalForces, nullptr, nullptr, params.timeSteps);
        real objectiveP = evalObjective();
        _scene->RestoreState(stateInit, false, test::ExpectOK{});
        actorAddVelEpsFn(actor.ptr, j, -params.gradEpsFiniteDiff);
        RunSimulation(
            actors, numSteps, control, externalForces, nullptr, nullptr, params.timeSteps);
        real objectiveM = evalObjective();
        testGradientInitialVelocity[actor.dofsOffset + j] =
            (objectiveP - objectiveM) / (2_r * params.gradEpsFiniteDiff);
      }
    }
    if (params.checkInitialVelocity) {
      compare(gradInitVel, testGradientInitialVelocity);
    }

    // Obtain gradient wrt control by finite differences
    int const numStepsGradControl = MOCHI_DEBUG ? 1 : numSteps;
    ColumnVector<real> testGradientControl(totalInput);
    for (int i = 0; i < numStepsGradControl; ++i) {
      testGradientControl.SetZero();
      auto controlRef = control.Col(i).Duplicate();
      for (auto const& actor : actors) {
        if (actor.inputSize <= 0) {
          continue;
        }
        for (int j = 0; j < actor.inputSize; ++j) {
          _scene->RestoreState(stateInit, false, test::ExpectOK{});
          ControlAddEps(actor, j, params.gradEpsFiniteDiff, control.Col(i));
          RunSimulation(
              actors, numSteps, control, externalForces, nullptr, nullptr, params.timeSteps);
          real objectiveP = evalObjective();
          _scene->RestoreState(stateInit, false, test::ExpectOK{});
          control.Col(i) = controlRef;
          ControlAddEps(actor, j, -params.gradEpsFiniteDiff, control.Col(i));
          RunSimulation(
              actors, numSteps, control, externalForces, nullptr, nullptr, params.timeSteps);
          real objectiveM = evalObjective();
          testGradientControl(actor.inputOffset + j) =
              (objectiveP - objectiveM) / (2_r * params.gradEpsFiniteDiff);
          control.Col(i) = controlRef;
        }
      }
      compare(gradControl.Col(i), testGradientControl);
    }

    // Obtain gradient wrt external force by finite differences (only for valid force DOFs)
    int const numStepsGradForce = MOCHI_DEBUG ? 1 : numSteps;
    for (int i = 0; i < numStepsGradForce; ++i) {
      // Collect all valid force DOF global indices and their finite-difference gradients
      DynamicArray<int> allForceDofIndices;
      for (auto const& actor : actors) {
        for (int const d : actor.forceDofs) {
          allForceDofIndices.push_back(actor.dofsOffset + d);
        }
      }
      ColumnVector<real> testGradientForceFiltered(isize(allForceDofIndices));
      auto forceRef = externalForces.Col(i).Duplicate();
      for (int fi = 0; fi < isize(allForceDofIndices); ++fi) {
        int const globalDof = allForceDofIndices[fi];
        _scene->RestoreState(stateInit, false, test::ExpectOK{});
        externalForces.Col(i)[globalDof] += params.gradEpsFiniteDiff;
        RunSimulation(
            actors, numSteps, control, externalForces, nullptr, nullptr, params.timeSteps);
        real objectiveP = evalObjective();
        _scene->RestoreState(stateInit, false, test::ExpectOK{});
        externalForces.Col(i) = forceRef;
        externalForces.Col(i)[globalDof] -= params.gradEpsFiniteDiff;
        RunSimulation(
            actors, numSteps, control, externalForces, nullptr, nullptr, params.timeSteps);
        real objectiveM = evalObjective();
        testGradientForceFiltered[fi] =
            (objectiveP - objectiveM) / (2_r * params.gradEpsFiniteDiff);
        externalForces.Col(i) = forceRef;
      }
      // Extract corresponding entries from analytical gradient
      ColumnVector<real> gradForceFiltered(isize(allForceDofIndices));
      for (int fi = 0; fi < isize(allForceDofIndices); ++fi) {
        gradForceFiltered[fi] = gradForce.Col(i)[allForceDofIndices[fi]];
      }
      compare(gradForceFiltered, testGradientForceFiltered);
    }

    _scene->ReleaseAllStates();
  }

  // Sum over islands of a counter of the back-propagation stats of the last step.
  int SumIslandBackPropCounter(int CIslandBackPropSolverStats::* counter) {
    int sum = 0;
    GetRegistry().view<CIslandBackPropSolverStats const>().each(
        [&](CIslandBackPropSolverStats const& islandStats) { sum += islandStats.*counter; });
    return sum;
  }

  // Without a relative tolerance, whether PCG breaks down at the accuracy floor of the
  // finite-difference products before its budget runs out depends on rounding. After a
  // breakdown, the solve falls back to MINRES. Either way, each step stops below 1e-4 relative,
  // and the rollout gives the gradient of a default solve.
  void RunMinresFallbackCase(int forwardMaxIter) {
    auto* target =
        LoadScenePrefab(_scene, "rigid_cube_on_plane_coulomb_friction.mochi_scene", "Cube");
    ASSERT_NE(target, nullptr);
    MakeSceneDifferentiable(_scene, test::ExpectOK{});
    TightenForwardSolver(_scene, forwardMaxIter);

    int constexpr kNumSteps = 3;
    DynamicArray<StateHandle> states{_scene->CaptureState(test::ExpectOK{})};
    for (int i = 0; i < kNumSteps; ++i) {
      _scene->Step(kDt);
      states.push_back(_scene->CaptureState(test::ExpectOK{}));
    }

    auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
    params.verbosity = VerbosityLevel::Silent;
    auto backPropagate = [&](auto const& checkStep) {
      SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
      ResetBackPropagation(_scene, test::ExpectOK{});
      for (int i = kNumSteps; i > 0; --i) {
        PrepareBackPropagate(_scene, states[i], states[i - 1], test::ExpectOK{});
        if (i == kNumSteps) {
          ColumnVector<real, RigidSize::kAll> seed = ColumnVector<real, RigidSize::kAll>::Zero();
          seed[0] = 1_r;
          seed[1] = -0.5_r;
          GetCenterOfMassTransformBackward(target, seed, test::ExpectOK{});
        }
        BackPropagate(_scene, test::ExpectOK{});
        checkStep(GetBackPropagationSceneStats(_scene, test::ExpectOK{}));
      }
      ColumnVector<real, RigidSize::kAll> grad;
      SetCenterOfMassTransformBackward(target, grad, test::ExpectOK{});
      return grad;
    };
    // Some default solves stop at the floor, below 1e-4 relative.
    auto const reference = backPropagate([](BackPropagationSceneStats const& stats) {
      EXPECT_NE(stats.convergenceStatus, ConvergenceStatus::Diverged);
      EXPECT_LT(stats.maxRelativeResidualNorm, 1e-4);
    });

    params.outerSolverRelTol = 0_r;
    params.outerSolverMaxIter = 1000;
    int numMinresFallbacks = 0;
    auto const viaMinres = backPropagate([&](BackPropagationSceneStats const& stats) {
      int const stepFallbacks =
          SumIslandBackPropCounter(&CIslandBackPropSolverStats::numMinresFallbacks);
      EXPECT_LE(stepFallbacks, 1);
      numMinresFallbacks += stepFallbacks;
      EXPECT_EQ(stats.convergenceStatus, ConvergenceStatus::Stopped);
      EXPECT_GT(stats.maxRelativeResidualNorm, 0.0);
      EXPECT_LT(stats.maxRelativeResidualNorm, 1e-4);
    });
    EXPECT_GE(numMinresFallbacks, 1);
    EXPECT_TRUE(NearEqualMatrices(viaMinres, reference, 1e-4_r * reference.Norm()));
    _scene->ReleaseAllStates();
  }

  void RunInitialHistoryCase(InitialHistory kind) {
    // Set a nonidentity spherical pose and the velocity that produces the history.
    auto* target = LoadScenePrefab(
        _scene,
        "articulated_actor_free_motion.mochi_scene",
        "ArticulatedActor/ArticulatedActor/Link2_Horizontal");
    auto* actor = _scene->GetActor(target->GetArticulatedActor(ExpectOK{}));
    ASSERT_NE(actor, nullptr);
    auto const info = actor->GetArticulatedShapeInfo(ExpectOK{});
    DynamicArray<real> pose(actor->GetNumDofs()), velocity(actor->GetNumDofs());
    actor->GetArticulatedPose(pose, ExpectOK{});
    int sphericalJoint = -1;
    for (int joint = 0; joint < isize(info.jointTypes); ++joint) {
      if (info.jointTypes[joint] == ArticulatedJointType::Spherical) {
        pose[info.dofInfo[joint].GetRotOffset()] = 0.3_r;
        sphericalJoint = joint;
      }
    }
    ASSERT_GE(sphericalJoint, 0);
    actor->SetArticulatedPoseFromJoints(pose, ExpectOK{});
    actor->SetArticulatedJointVelocities(std::array{0.5_r, -1.2_r, 9_r, 3_r, -6_r}, ExpectOK{});
    actor->GetArticulatedJointVelocities(velocity, ExpectOK{});

    // Produce history before enabling differentiation.
    auto const solverParams = _scene->GetSolverParams();
    if (kind == InitialHistory::Quasistatic) {
      _scene->SetGravity({});
      auto solver = solverParams;
      solver.linearSolver.solverType = LinearSolverType::MINRES;
      solver.linearSolver.preconditionerType = PreconditionerType::None;
      _scene->SetSolverParams(solver, ExpectOK{});
    }
    _scene->Step(
        kind == InitialHistory::Quasistatic ? std::numeric_limits<double>::infinity() : 0.02);
    ASSERT_EQ(_scene->GetSolverStats().convergenceStatus, ConvergenceStatus::Converged);
    _scene->SetSolverParams(solverParams, ExpectOK{});

    // Pose-only inputs retain the produced joint velocity.
    MakeSceneDifferentiable(_scene, ExpectOK{});
    if (kind != InitialHistory::PoseOnly) {
      actor->SetArticulatedJointVelocities(velocity, ExpectOK{});
    }
    actor->SetArticulatedPoseFromJoints(pose, ExpectOK{});
    if (kind == InitialHistory::ZeroStepQuery) {
      auto const query = target->RegisterQuery(QueryType::TotalContactForce, ExpectOK{});
      _scene->Step(0.0);
      EXPECT_TRUE(
          GetRegistry()
              .get<CArticulatedJointVels<TimeStep::Current>>(GetEntity(actor))
              .value[sphericalJoint]
              .IsVSymDirty());
      (void)target->GetContactForceWorld(ExpectOK{});
      target->CancelQuery(query);
    }

    std::array const steps{0.04_r, 0.02_r};
    TestParams params{.tol = 5e-3_r, .forceSpeed = 0_r};
    params.timeSteps = steps;
    params.checkInitialVelocity = kind != InitialHistory::PoseOnly;
    RunGradientConsistencyTest(MakeSingletonConstSpan(lastStepRotationError), target, 4, params);
  }
};
} // namespace

TEST_P(MochiDifferentiable, SingleRigidActor_LastStepTranslationError) {
  auto* target = LoadScenePrefab(_scene, "rigid_cube_free.mochi_scene", "Cube");
  RunGradientConsistencyTest(MakeSingletonConstSpan(lastStepTranslationError), target, 10);
}

TEST_P(MochiDifferentiable, SingleRigidActor_LastStepRotationError) {
  auto* target = LoadScenePrefab(_scene, "rigid_cube_free.mochi_scene", "Cube");
  target->SetVelocity(
      target->GetLinearVelocity(test::ExpectOK{}),
      50_r * target->GetAngularVelocity(test::ExpectOK{}),
      test::ExpectOK{});
  // Float needs a resolvable perturbation at this angular speed.
  TestParams params{.gradEpsFiniteDiff = MOCHI_USE_DOUBLE_PRECISION ? kEpsFiniteDiff : 1e-2_r};
  RunGradientConsistencyTest(MakeSingletonConstSpan(lastStepRotationError), target, 10, params);
}

// The cube is penetrating the incline at initialization, with no friction.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    SingleRigidActorContactFrictionless_LastStepError) {
  auto* target = LoadScenePrefab(_scene, "rigid_cube_on_plane_frictionless.mochi_scene", "Cube");
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, TestParams{.gradEpsFiniteDiff = 1e-5_r});
}

// The cube is penetrating the incline at initialization, with viscous friction.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    SingleRigidActorContactViscousFriction_LastStepError) {
  auto* target =
      LoadScenePrefab(_scene, "rigid_cube_on_plane_viscous_friction.mochi_scene", "Cube");
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  TestParams params{.gradEpsFiniteDiff = 1e-4_r};
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

// The cube is penetrating the incline at initialization, with Coulomb friction.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    SingleRigidActorContactCoulombFriction_LastStepError) {
  auto* target =
      LoadScenePrefab(_scene, "rigid_cube_on_plane_coulomb_friction.mochi_scene", "Cube");
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  TestParams params{.gradEpsFiniteDiff = 1e-6_r, .forceSpeed = 0.1_r};
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

// Same, with a small loss gradient. The adjoint solve stops relative to its right-hand side, so it
// iterates and gives the gradient.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    SingleRigidActorContactCoulombFriction_SmallLossScale) {
  auto* target =
      LoadScenePrefab(_scene, "rigid_cube_on_plane_coulomb_friction.mochi_scene", "Cube");
  TestParams params{.gradEpsFiniteDiff = 1e-6_r, .forceSpeed = 0.1_r};
  RunGradientConsistencyTest(
      MakeSingletonConstSpan(smallLastStepTranslationError), target, 10, params);
}

// Same, with velocity-regularized friction.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    SingleRigidActorContactCoulombVelocityRegularizedFriction_LastStepError) {
  auto* target =
      LoadScenePrefab(_scene, "rigid_cube_on_plane_coulomb_friction.mochi_scene", "Cube");
  test::PreferVelocityRegularizedFriction(_scene);
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  TestParams params{.gradEpsFiniteDiff = 1e-6_r, .forceSpeed = 0.1_r};
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

// The contact torque on the cube, with the friction anchors of elasto-plastic friction. Its contact
// with the static incline is async.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    SingleRigidActorContactCoulombFriction_LastStepContactTorque) {
  auto* target =
      LoadScenePrefab(_scene, "rigid_cube_on_plane_coulomb_friction.mochi_scene", "Cube");
  target->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  TestParams params{.gradEpsFiniteDiff = 1e-6_r, .forceSpeed = 0.1_r};
  RunGradientConsistencyTest(MakeSingletonConstSpan(lastStepContactTorque), target, 10, params);
}

// The cube falls on the incline on step 10, then it slides for 10 more steps.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    SingleRigidActorContactAfterNSteps_LastStepError) {
  auto* target = LoadScenePrefab(_scene, "rigid_cube_falling_on_plane.mochi_scene", "Cube");
  target->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  TestParams params{.gradEpsFiniteDiff = 1e-6_r, .forceSpeed = 0.1_r};
  RunGradientConsistencyTest(lossTerms, target, 20, params);
  // Confirm that there are contact forces at the end of the simulation
  Real3 force = target->GetContactForceWorld(test::ExpectOK{});
  EXPECT_NE(force, Real3{});
}

// One cube is penetrating the incline at initialization, the other one is on top. There is no
// friction.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    TwoRigidActorsContactFrictionless_LastStepError) {
  auto* target =
      LoadScenePrefab(_scene, "two_rigid_cubes_on_plane_frictionless.mochi_scene", "BottomCube");
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10);
}

// One cube is penetrating the incline at initialization, the other one is on top. Coulomb friction.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    TwoRigidActorsContactCoulombFriction_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene, "two_rigid_cubes_on_plane_coulomb_friction.mochi_scene", "BottomCube");
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, TestParams{.solverMaxIter = 50});
}

// Same, with velocity-regularized friction.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    TwoRigidActorsContactCoulombVelocityRegularizedFriction_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene, "two_rigid_cubes_on_plane_coulomb_friction.mochi_scene", "BottomCube");
  // A contact query without a total contact force query must not change the gradient.
  target->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
  test::PreferVelocityRegularizedFriction(_scene);
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10);
}

// These tests are too slow for CI in non-optimized builds.
// Modify the following line if you ever need to debug them locally.
#if MOCHI_USE_DOUBLE_PRECISION && MOCHI_USE_HDF5 && MOCHI_OPTIMIZED
#define MOCHI_TEST_ARTICULATED_DOUBLE 1
#else
#define MOCHI_TEST_ARTICULATED_DOUBLE 0
#endif

// An articulated body in free motion.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActor_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene,
      "articulated_actor_free_motion.mochi_scene",
      "ArticulatedActor/ArticulatedActor/Link2_Horizontal");
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  std::array const steps{0.02_r, 0.04_r};
  TestParams params{.tol = 5e-3_r};
  params.timeSteps = steps;
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActor_InitialHistory_PoseOnly) {
  RunInitialHistoryCase(InitialHistory::PoseOnly);
}

TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActor_InitialHistory_ZeroStepQuery) {
  RunInitialHistoryCase(InitialHistory::ZeroStepQuery);
}

TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActor_InitialHistory_Quasistatic) {
  RunInitialHistoryCase(InitialHistory::Quasistatic);
}

// The same articulated body, actuated by a damped spatial tendon routed over its three links and
// its root joint. The target displacement keeps the rope in tension.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActorSpatialTendon_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene,
      "articulated_actor_free_motion.mochi_scene",
      "ArticulatedActor/ArticulatedActor/Link2_Horizontal");
  Actor* actor = FindActorByName(_scene, "ArticulatedActor/ArticulatedActor");
  experimental::SpatialTendonParams tendon;
  tendon.routingElements = {
      {.type = RoutingElementType::LinearJoint, .index = 0, .coefficient = 0.1_r},
      {.type = RoutingElementType::Waypoint, .index = 0, .localPosition = {0.2_r, 0.5_r, 0.1_r}},
      {.type = RoutingElementType::Waypoint, .index = 1, .localPosition = {0.2_r, 0.3_r, 0.1_r}},
      {.type = RoutingElementType::Waypoint, .index = 2, .localPosition = {0.1_r, 0.3_r, 0.2_r}}};
  int const tendonIndex = experimental::AddSpatialTendon(actor, tendon, test::ExpectOK{});
  experimental::AttachDisplacementControlActuator(
      actor,
      tendonIndex,
      {.targetDisplacement = -0.5_r, .stiffness = 200_r, .damping = 20_r},
      test::ExpectOK{});
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10);
}

// An articulated body in contact with the ground.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActorContact_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene, "articulated_actor_on_plane.mochi_scene", "ArticulatedActor/Link2_Horizontal");
  TestParams params{.gradEpsFiniteDiff = 1e-6_r, .forceSpeed = 0.1_r};
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

// Same, with velocity-regularized friction.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActorContactVelocityRegularizedFriction_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene, "articulated_actor_on_plane.mochi_scene", "ArticulatedActor/Link2_Horizontal");
  test::PreferVelocityRegularizedFriction(_scene);
  TestParams params{.gradEpsFiniteDiff = 1e-6_r, .forceSpeed = 0.1_r};
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

// Contact between a rigid body and an articulated body.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    RigidAndArticulatedActorContact_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene,
      "articulated_and_rigid_actor_contact.mochi_scene",
      "ArticulatedActor/Link2_Horizontal");

  TestParams params{.gradEpsFiniteDiff = 1e-8_r, .forceSpeed = 0.1_r};
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

// An articulated body with joint friction, whose joints slide: their friction anchors are dragged.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActorJointFriction_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene, "articulated_actor_joint_friction.mochi_scene", "ArticulatedActor/Link2_Horizontal");
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, TestParams{.tol = 2e-2_r});
}

// Scales the dry friction of the joints of the articulated actors of a scene.
static void ScaleJointDryFriction(Scene* scene, real scale) {
  scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() != ActorType::Articulated) {
      return;
    }
    DynamicArray<ArticulatedJointFrictionParams> friction(
        actor->GetArticulatedJointFrictionParams(test::ExpectOK{}));
    for (auto& params : friction) {
      params.coulomb *= scale;
    }
    actor->SetArticulatedJointFrictionParams(friction, test::ExpectOK{});
  });
}

// An articulated body whose joints stick: their friction anchors never move.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    SingleArticulatedActorStickingJointFriction_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene, "articulated_actor_joint_friction.mochi_scene", "ArticulatedActor/Link2_Horizontal");
  ScaleJointDryFriction(_scene, 1e3_r);
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, TestParams{.tol = 2e-2_r});
}

// An articulated body with joint limits.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    ArticulatedActorJointLimits_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene, "articulated_actor_joint_limits.mochi_scene", "ArticulatedActor/Link2_Horizontal");
  _scene->ForEachConstraint([](Constraint* constraint) {
    constraint->RegisterQuery(QueryType::ConstraintForce, test::ExpectOK{});
  });
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10);
  // Confirm that some constraint (joint limit) is active
  real forceTotal{};
  _scene->ForEachConstraint([&forceTotal](Constraint* constraint) {
    auto force = constraint->GetForce(test::ExpectOK{});
    forceTotal += AsConstView(force).Norm();
  });
  EXPECT_NE(forceTotal, 0_r);
}

// An articulated body with pose controller and fixed control.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    ArticulatedActorPoseController_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene,
      "articulated_actor_controller.mochi_scene",
      "ArticulatedActor/ArticulatedActor/Link2_Horizontal");
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10);
}

// An articulated body with pose controller and a control trajectory.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    ArticulatedActorPoseControllerTrajectory_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene,
      "articulated_actor_controller.mochi_scene",
      "ArticulatedActor/ArticulatedActor/Link2_Horizontal");
  TestParams params{.gradEpsFiniteDiff = 1e-6_r, .controlSpeed = 10_r};
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

// Mixed scene with 2 rigid actors and 3 articulated actors (2 with pose controllers), all in
// contact.
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    MixedRigidAndArticulatedContact_LastStepError) {
#if MOCHI_DEBUG
  if (GetParam().numWorkerThreads == 0) {
    // Skip single-threaded variant in debug builds due to timeout.
    return;
  }
#endif
  auto* target = LoadScenePrefab(
      _scene,
      "mixed_rigid_and_articulated_contact.mochi_scene",
      "ArticulatedActor1/ArticulatedActor/Link2_Horizontal");
  TestParams params{.tol = 3e-2_r, .controlSpeed = 5_r};
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(lossTerms, target, 10, params);
}

// Mixed rigid/articulated contact with high damping and pose control, with Coulomb friction on the
// articulated links too, so that contacts on them keep elasto-plastic friction anchors (the
// prefab's links are frictionless, so that MixedRigidAndArticulatedContact_LastStepError has no
// anchors).
TEST_IF_P(
    MOCHI_TEST_ARTICULATED_DOUBLE,
    MochiDifferentiable,
    MixedRigidAndArticulatedFrictionContact_LastStepError) {
  auto* target = LoadScenePrefab(
      _scene,
      "mixed_rigid_and_articulated_contact_high_damping_control.mochi_scene",
      "ArticulatedActor1/ArticulatedActor/Link2_Horizontal");
  // Every rigid actor, including the articulated links.
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Rigid) {
      auto contactParams = actor->GetContactParams(test::ExpectOK{});
      contactParams.coulombFrictionCoefficient = 1_r;
      actor->SetContactParams(contactParams, test::ExpectOK{});
    }
  });
  std::array<LossAndGradientEvalPair, 2> lossTerms = {
      lastStepTranslationError, lastStepRotationError};
  RunGradientConsistencyTest(
      lossTerms, target, 5, TestParams{.tol = 3e-2_r, .controlSpeed = 0.5_r});
  bool hasAnchors = false;
  GetRegistry().view<CFrictionAnchors<AnchorSet::Active> const>().each(
      [&](auto const& anchors) { hasAnchors |= !anchors.anchors.empty(); });
  EXPECT_TRUE(hasAnchors);
}

/***************************************************************************************************
  Differentiability Settings Test
*/

// Not parameterized: PrepareBackPropagate logs each settings warning once per process.
using MochiDifferentiableSettings = MochiSceneTestBase;

TEST_F(MochiDifferentiableSettings, SetBackPropagationSolverParams_RejectsInvalidValues) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  using Params = BackPropagationSolverParams;
  auto const before = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  for (auto const& [field, value] :
       {std::pair{&Params::outerSolverAbsTol, std::numeric_limits<real>::quiet_NaN()},
        std::pair{&Params::outerSolverRelTol, -1_r},
        std::pair{&Params::innerSolverAbsTol, std::numeric_limits<real>::infinity()},
        std::pair{&Params::epsFiniteDiff, 0_r}}) {
    auto params = before;
    params.*field = value;
    SetBackPropagationSolverParams(_scene, params, test::ExpectNotOK{});
    EXPECT_EQ(GetBackPropagationSolverParams(_scene, test::ExpectOK{}).*field, before.*field);
  }
  auto params = before;
  params.outerSolverMaxIter = -1;
  SetBackPropagationSolverParams(_scene, params, test::ExpectNotOK{});
  EXPECT_EQ(
      GetBackPropagationSolverParams(_scene, test::ExpectOK{}).outerSolverMaxIter,
      before.outerSolverMaxIter);
}

// Copies DiffSim's deviations from Mochi's default solver settings, as GetDefaultSolverParams lists
// them.
static void CopyDiffSimDeviations(SolverParams const& from, SolverParams& outTo) {
  outTo.nonLinearSolver.maxIter = from.nonLinearSolver.maxIter;
  outTo.nonLinearSolver.relTol = from.nonLinearSolver.relTol;
  outTo.nonLinearSolver.convergenceMode = from.nonLinearSolver.convergenceMode;
  outTo.experimentalEval.fittedSaturationHessian = from.experimentalEval.fittedSaturationHessian;
}

// GetDefaultSolverParams is Mochi's default with the improved convergence settings and DiffSim's
// deviations, and each listed deviation differs from Mochi's default.
TEST_F(MochiDifferentiableSettings, GetDefaultSolverParams_DeviatesOnlyInTheListedSettings) {
  experimental::ApplyImprovedConvergenceSettings(_scene, test::ExpectOK{});
  auto expected = _scene->GetSolverParams();
  SolverParams const diffSimDefaults = GetDefaultSolverParams();
  CopyDiffSimDeviations(diffSimDefaults, expected);
  EXPECT_EQ(diffSimDefaults, expected);

  SolverParams const mochiDefaults{};
  EXPECT_NE(diffSimDefaults.nonLinearSolver.maxIter, mochiDefaults.nonLinearSolver.maxIter);
  EXPECT_NE(diffSimDefaults.nonLinearSolver.relTol, mochiDefaults.nonLinearSolver.relTol);
  EXPECT_NE(
      diffSimDefaults.nonLinearSolver.convergenceMode,
      mochiDefaults.nonLinearSolver.convergenceMode);
  EXPECT_NE(
      diffSimDefaults.experimentalEval.fittedSaturationHessian,
      mochiDefaults.experimentalEval.fittedSaturationHessian);
}

// MakeSceneDifferentiable applies DiffSim's deviations without warnings and keeps the user's other
// solver settings. Turning differentiability back on keeps the settings changed afterwards.
TEST_F(MochiDifferentiableSettings, MakeSceneDifferentiable_AppliesDiffSimSolverDefaults) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  experimental::ApplyImprovedConvergenceSettings(_scene, test::ExpectOK{});
  auto userParams = _scene->GetSolverParams();
  userParams.nonLinearSolver.absTol = 2e-3_r;
  userParams.linearSolver.relTol = 1e-6_r;
  userParams.nonLinearSolver.maxIter = 40;
  _scene->SetSolverParams(userParams, test::ExpectOK{});

  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  auto expected = userParams;
  CopyDiffSimDeviations(GetDefaultSolverParams(), expected);
  EXPECT_EQ(_scene->GetSolverParams(), expected);
  EXPECT_EQ(_scene->GetSolverParams().nonLinearSolver.absTol, 2e-3_r);

  auto changed = expected;
  changed.nonLinearSolver.maxIter = 30;
  _scene->SetSolverParams(changed, test::ExpectOK{});
  MakeSceneNotDifferentiable(_scene, test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  EXPECT_EQ(_scene->GetSolverParams(), changed);
}

// A failed restore leaves no prepared pair; it does not roll back the partially restored state.
TEST_F(MochiDifferentiableSettings, PrepareBackPropagateRejectsInvalidStatePair) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  _scene->CreateRigidActor(params, test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  StateHandle const stateOld = _scene->CaptureState(test::ExpectOK{});
  params.isStatic = true;
  auto* extra = _scene->CreateRigidActor(params, test::ExpectOK{});
  StateHandle const stateNew = _scene->CaptureState(test::ExpectOK{});
  _scene->DestroyActor(extra);
  MOCHI_DEFER({
    _scene->ReleaseState(stateOld);
    _scene->ReleaseState(stateNew);
  });

  PrepareBackPropagate(_scene, stateNew, stateOld, test::ExpectNotOK{});

  EXPECT_EQ(GetRegistry().ctx<CBackPropagationPhase>().value, BackPropagationPhase::Idle);
}

TEST_F(MochiDifferentiableSettings, RejectsStateSettersAfterFirstStep) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  auto* actor = _scene->CreateRigidActor(params, test::ExpectOK{});
  params.isStatic = true;
  params.worldFromLocal = TransformRT{Real3{3_r, 0_r, 0_r}};
  auto* staticActor = _scene->CreateRigidActor(params, test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectOK{});

  _scene->Step(0.0);
  actor->SetVelocity({1_r, 0_r, 0_r}, {}, test::ExpectOK{});
  auto const callback = _scene->RegisterPreStepCallback(
      "ResetBackPropagation",
      [&](StepInfo const&) { ResetBackPropagation(_scene, test::ExpectOK{}); });
  _scene->Step(kDt);
  _scene->CancelCallback(callback);
  actor->SetVelocity({}, {}, test::ExpectNotOK{});
  // The tensor is not physically valid, but a rejected call does not warn about it.
  actor->SetInertiaProperties(
      1_r, Real3{}, Real6{1_r, 0_r, 0_r, 1_r, 0_r, 3_r}, test::ExpectNotOK{});
  // Setting the current inertia changes nothing, so it is allowed.
  actor->SetInertiaProperties(
      actor->GetMass(ErrorAssert{}),
      actor->GetRigidCenterOfMassLocal(ErrorAssert{}),
      actor->GetRigidMomentOfInertiaLocal(ErrorAssert{}),
      test::ExpectOK{});
  staticActor->SetVelocity({}, {}, test::ExpectOK{});
  staticActor->SetRootTransform(staticActor->GetRootTransform(), test::ExpectOK{});

  ResetBackPropagation(_scene, test::ExpectOK{});
  actor->SetVelocity({}, {}, test::ExpectOK{});
  _scene->Step(kDt);
  MakeSceneNotDifferentiable(_scene, test::ExpectOK{});
  actor->SetVelocity({}, {}, test::ExpectOK{});
}

// While differentiability is enabled, boundary conditions cannot be added in post-step callbacks.
TEST_F(MochiDifferentiableSettings, RejectsBoundaryConditionsInPostStepCallbacks) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  auto* box = _scene->CreateRigidActor(params, test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  bool isRefused = true;
  auto const callback =
      _scene->RegisterPostStepCallback("AddBoundaryCondition", [&](StepInfo const&) {
        Error error;
        box->AddBoundaryConditionDofsWorld(std::array{0}, std::array{0_r}, error);
        EXPECT_EQ(error.IsOK(), !isRefused);
      });
  _scene->Step(kDt);
  EXPECT_TRUE(box->GetBoundaryConditionDofIndices().empty());
  MakeSceneNotDifferentiable(_scene, test::ExpectOK{});
  isRefused = false;
  _scene->Step(kDt);
  EXPECT_EQ(box->GetBoundaryConditionDofIndices().size(), 1);
  _scene->CancelCallback(callback);
}

// MakeSceneDifferentiable keeps ContactParams.frictionWithColliderNormal = false, and
// PrepareBackPropagate warns about it. SetSolverParams rejects implicitNormalForceForDissipation =
// true, even with explicitNormals = false, and other integrators while differentiability is on.
// MakeSceneDifferentiable rejects them when turning it back on.
TEST_F(MochiDifferentiableSettings, HandlesUnsupportedSettings) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  params.contact.frictionWithColliderNormal = false;
  Actor* actor = _scene->CreateRigidActor(params, test::ExpectOK{});
  MakeSceneDifferentiableForPrecision(_scene);
  EXPECT_FALSE(actor->GetContactParams(test::ExpectOK{}).frictionWithColliderNormal);

  SolverParams const before = _scene->GetSolverParams();
  SolverParams solverParams = before;
  solverParams.experimentalEval.explicitNormals = false;
  solverParams.experimentalEval.implicitNormalForceForDissipation = true;
  _scene->SetSolverParams(solverParams, test::ExpectNotOK{});
  EXPECT_EQ(before, _scene->GetSolverParams());

  StateHandle const stateOld = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  StateHandle const stateNew = _scene->CaptureState(test::ExpectOK{});
  ResetBackPropagation(_scene, test::ExpectOK{});
  solverParams = before;
  solverParams.integrationMethod = IntegrationMethod::BDF2;
  _scene->SetSolverParams(solverParams, test::ExpectNotOK{});
  EXPECT_EQ(before, _scene->GetSolverParams());
  MakeSceneNotDifferentiable(_scene, test::ExpectOK{});
  _scene->SetSolverParams(solverParams, test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectNotOK{});
  _scene->SetSolverParams(before, test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  {
    test::ExpectLoggingInScope expectWarning(_mochiContext, LogChannel::Warning);
    PrepareBackPropagate(_scene, stateNew, stateOld, test::ExpectOK{});
  }
  BackPropagate(_scene, test::ExpectOK{});
}

// Creation rejects unsupported actors, also with differentiability turned off. The same params
// succeed in a non-differentiable scene.
TEST_F(MochiDifferentiableSettings, DifferentiableSceneRejectsUnsupportedActors) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  _scene->CreateRigidActor(params, test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectOK{});

  auto [coordinates, connectivity] = test::CreateMinimalTriMeshUnitCube(Real3{1_r, 1_r, 1_r});
  ShellActorParams shellParams;
  shellParams.shape = _mochiContext->CreateTriMeshShape(
      Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
  Real3 const rodNodes[] = {Real3{}, Real3{1_r, 0_r, 0_r}};
  Real3 const rodAxes[] = {Real3{0_r, 1_r, 0_r}};
  RodActorParams rodParams;
  rodParams.shape = experimental::CreatePolylineShape(
      _mochiContext, rodNodes, rodAxes, /*isClosedLoop*/ false, test::ExpectOK{});
  SoftActorParams softParams;
  softParams.shape = params.shape;
  SoftSkinnedActorParams softSkinnedParams;
  softSkinnedParams.skeletonParams.joints = {{.type = ArticulatedJointType::Free}};
  softSkinnedParams.skeletonParams.links = {
      {.parentLink = -1, .shape = params.shape, .colliderType = ColliderType::None}};
  auto& nestedSoftParams = softSkinnedParams.softParams.push_back();
  nestedSoftParams.shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
  ArticulatedActorParams skinnedParams = softSkinnedParams.skeletonParams;
  skinnedParams.skin.emplace().shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
  auto createUnsupported = [&](Scene* scene) {
    std::array<Error, 5> errors;
    scene->CreateSoftActor(softParams, errors[0]);
    scene->CreateShellActor(shellParams, errors[1]);
    scene->CreateRodActor(rodParams, errors[2]);
    scene->CreateSoftSkinnedActor(softSkinnedParams, errors[3]);
    scene->CreateArticulatedActor(skinnedParams, errors[4]);
    std::array<std::string, 5> messages;
    for (int i = 0; i < 5; ++i) {
      messages[i] = errors[i].IsOK() ? "" : errors[i].ToString();
    }
    return messages;
  };
  for (bool const differentiable : {true, false}) {
    if (!differentiable) {
      MakeSceneNotDifferentiable(_scene, test::ExpectOK{});
    }
    auto const messages = createUnsupported(_scene);
    for (int i = 0; i < 4; ++i) {
      EXPECT_NE(std::string::npos, messages[i].find("only support rigid and articulated actors"));
    }
    EXPECT_NE(std::string::npos, messages[4].find("do not support skinning"));
    EXPECT_EQ(1, _scene->GetNumActors());
  }
  Scene* plainScene = _mochiContext->CreateScene("plain");
  MOCHI_DEFER(_mochiContext->DestroyScene(plainScene));
  for (auto const& message : createUnsupported(plainScene)) {
    EXPECT_EQ("", message);
  }
}

// A quasistatic step in a differentiable scene logs an error and leaves the state unchanged.
TEST_F(MochiDifferentiableSettings, StepRejectsQuasistaticStep) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  _scene->CreateRigidActor(params, test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  _scene->Step(kDt);
  StateHandle const before = _scene->CaptureState(test::ExpectOK{});
  {
    test::ExpectLoggingInScope expectError(_mochiContext, LogChannel::Error);
    _scene->Step(std::numeric_limits<double>::infinity());
  }
  StateHandle const after = _scene->CaptureState(test::ExpectOK{});
  EXPECT_TRUE(_scene->IsEqualState(before, after));
  _scene->ReleaseState(before);
  _scene->ReleaseState(after);
}

// PrepareBackPropagate rejects a pair whose step was quasistatic, here taken before
// MakeSceneDifferentiable.
TEST_F(MochiDifferentiableSettings, PrepareBackPropagateRejectsQuasistaticStep) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  _scene->SetGravity(Real3{});
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  _scene->CreateRigidActor(params, test::ExpectOK{});
  StateHandle const stateOld = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(std::numeric_limits<double>::infinity());
  StateHandle const stateNew = _scene->CaptureState(test::ExpectOK{});
  MakeSceneDifferentiable(_scene, test::ExpectOK{});

  ResetBackPropagation(_scene, test::ExpectOK{});
  PrepareBackPropagate(_scene, stateNew, stateOld, test::ExpectNotOK{});
  _scene->ReleaseState(stateOld);
  _scene->ReleaseState(stateNew);
}

// The actors of a compound follow its differentiable-input offset, also when the island changes
// only that offset.
TEST_F(MochiDifferentiableSettings, CompoundActorsFollowDiffInputOffset) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  _scene->SetForceSingleIsland(true);
  _scene->SetGravity({});

  auto cube = test::CreateUnitCubeTetMeshShape(_mochiContext);

  ArticulatedActorParams artParams;
  artParams.joints = {{.type = ArticulatedJointType::Free}};
  artParams.links = {{.parentLink = -1, .shape = cube}};
  Actor* art = _scene->CreateArticulatedActor(artParams, test::ExpectOK{});

  RigidActorParams rParams;
  rParams.shape = cube;
  rParams.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{5_r, 0_r, 0_r}};
  Actor* r1 = _scene->CreateRigidActor(rParams, test::ExpectOK{});
  rParams.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{7_r, 0_r, 0_r}};
  Actor* r2 = _scene->CreateRigidActor(rParams, test::ExpectOK{});

  RigidSphericalJointConstraintParams jointParams;
  jointParams.actorA = r1->GetHandle();
  jointParams.actorB = r2->GetHandle();
  jointParams.localPosA = {1_r, 0_r, 0_r};
  jointParams.localPosB = {-1_r, 0_r, 0_r};
  _scene->CreateRigidSphericalJointConstraint(jointParams, test::ExpectOK{});

  // The island sorts its members by full entity value, version included. Recycling a slot makes the
  // automatic compound C of r1 and r2, created on the first step, sort after the automatic compound
  // that the pose controller below creates.
  _scene->DestroyActor(_scene->CreateRigidActor(rParams, test::ExpectOK{}));

  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  _scene->Step(kDt);

  // Expect the offsets of C, and that r1, its first actor, has them too. A free articulation has 6
  // DoFs and, with a pose controller, 6 inputs.
  auto& reg = GetRegistry();
  entt::entity const eR1 = GetEntity(r1);
  entt::entity const eC = reg.get<CGroupMemberInfo const>(eR1).group;
  auto expectOffsets = [&](int dofsOffset, int diffInputOffset) {
    for (entt::entity const e : {eC, eR1}) {
      EXPECT_EQ(reg.get<CDofOffset const>(e).dofsOffset, dofsOffset);
      EXPECT_EQ(reg.get<CDiffInputOffset const>(e).dofsOffset, diffInputOffset);
    }
  };
  expectOffsets(6, 0);

  // A pose controller on art changes only the input offset of C.
  art->AddArticulatedPoseController({}, test::ExpectOK{});
  _scene->Step(kDt);
  expectOffsets(6, 6);
}

// Turning differentiability off keeps the forward steps and rejects back-propagation. Turning it
// back on back-propagates again.
TEST_F(MochiDifferentiableSettings, MakeSceneNotDifferentiable) {
  test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
  Actor* link = LoadScenePrefab(
      _scene,
      "mixed_rigid_and_articulated_contact_high_damping_control.mochi_scene",
      "ArticulatedActor1/ArticulatedActor/Link2_Horizontal");
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Rigid) {
      auto contactParams = actor->GetContactParams(test::ExpectOK{});
      contactParams.coulombFrictionCoefficient = 1_r;
      actor->SetContactParams(contactParams, test::ExpectOK{});
    }
  });
  MakeSceneDifferentiableForPrecision(_scene);
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  auto rollout = [&](int numSteps) {
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    for (int i = 0; i < numSteps; ++i) {
      _scene->Step(kDt);
    }
    return _scene->CaptureState(test::ExpectOK{});
  };
  StateHandle const endOn = rollout(5);

  MakeSceneNotDifferentiable(_scene, test::ExpectOK{});
  StateHandle const endOff = rollout(5);
  EXPECT_TRUE(_scene->IsEqualState(endOn, endOff));
  StateHandle const stepOff = rollout(1);
  auto const& reg = GetRegistry();
  PrepareBackPropagate(_scene, stepOff, start, test::ExpectNotOK{});
  EXPECT_EQ(reg.ctx<CBackPropagationPhase>().value, BackPropagationPhase::Idle);
  real const gradOutput[7] = {};
  GetRootTransformBackward(link, gradOutput, test::ExpectNotOK{});

  // A rejected BackPropagate keeps the prepared pair.
  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  PrepareBackPropagate(_scene, stepOff, start, test::ExpectOK{});
  MakeSceneNotDifferentiable(_scene, test::ExpectOK{});
  BackPropagate(_scene, test::ExpectNotOK{});
  EXPECT_EQ(reg.ctx<CBackPropagationPhase>().value, BackPropagationPhase::Prepared);

  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  PrepareBackPropagate(_scene, stepOff, start, test::ExpectOK{});
  BackPropagate(_scene, test::ExpectOK{});
  for (StateHandle const state : {start, endOn, endOff, stepOff}) {
    _scene->ReleaseState(state);
  }
}

/***************************************************************************************************
  BackPropagationSceneStats Tests
*/

// Test that GetBackPropagationSceneStats returns valid initial values before any back-propagation
TEST_P(MochiDifferentiable, BackPropagationSceneStats_InitialStatsAreZero) {
  // Make the scene differentiable
  MakeSceneDifferentiable(_scene, test::ExpectOK{});

  auto stats = GetBackPropagationSceneStats(_scene, test::ExpectOK{});

  EXPECT_EQ(stats.totalDurationSec, 0.0);
  EXPECT_EQ(stats.solveDurationSec, 0.0);
  EXPECT_EQ(stats.maxOuterIters, 0);
  EXPECT_EQ(stats.residualNorm, 0.0);
  EXPECT_EQ(stats.maxRelativeResidualNorm, 0.0);
}

// Test that GetBackPropagationSceneStats returns correct values after back-propagation
TEST_P(MochiDifferentiable, BackPropagationSceneStats_StatsAfterBackPropagate) {
  // Load a simple rigid actor scene
  auto* target = LoadScenePrefab(_scene, "rigid_cube_free.mochi_scene", "Cube");
  ASSERT_NE(target, nullptr);

  // Make the scene differentiable
  MakeSceneDifferentiableForPrecision(_scene);

  // Disable gravity for deterministic behavior
  _scene->SetGravity({});

  // Run forward simulation
  auto state0 = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  auto state1 = _scene->CaptureState(test::ExpectOK{});

  // Run back-propagation with a random output gradient. Output duals go between
  // PrepareBackPropagate and BackPropagate. Input duals go after BackPropagate.
  ResetBackPropagation(_scene, test::ExpectOK{});
  ColumnVector<real, RigidSize::kAll> gradOutput;
  gradOutput.SetRandom(1, -1_r, 1_r);
  ColumnVector<real, RigidSize::kAll> gradInput;
  GetCenterOfMassTransformBackward(target, gradOutput, test::ExpectNotOK{});
  PrepareBackPropagate(_scene, state1, state0, test::ExpectOK{});
  SetCenterOfMassTransformBackward(target, gradInput, test::ExpectNotOK{});
  GetCenterOfMassTransformBackward(target, gradOutput, test::ExpectOK{});
  BackPropagate(_scene, test::ExpectOK{});
  GetCenterOfMassTransformBackward(target, gradOutput, test::ExpectNotOK{});
  SetCenterOfMassTransformBackward(target, gradInput, test::ExpectOK{});

  // Get the stats
  auto stats = GetBackPropagationSceneStats(_scene, test::ExpectOK{});

  // Verify stats are populated and valid
  EXPECT_GE(stats.totalDurationSec, 0.0);
  EXPECT_GE(stats.solveDurationSec, 0.0);
  EXPECT_GE(stats.maxOuterIters, 1);
  EXPECT_GE(stats.residualNorm, 0.0);
  EXPECT_TRUE(std::isfinite(stats.residualNorm));

  // Total duration should be at least as long as solve duration
  EXPECT_GE(stats.totalDurationSec, stats.solveDurationSec);

  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  ColumnVector<real, RigidSize::kAll> translationGrad;
  auto solveTranslationAdjoint = [&](real seed = 1_r) {
    SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
    ResetBackPropagation(_scene, test::ExpectOK{});
    PrepareBackPropagate(_scene, state1, state0, test::ExpectOK{});
    ColumnVector<real, RigidSize::kAll> grad = ColumnVector<real, RigidSize::kAll>::Zero();
    grad[0] = seed;
    GetCenterOfMassTransformBackward(target, grad, test::ExpectOK{});
    BackPropagate(_scene, test::ExpectOK{});
    SetCenterOfMassTransformBackward(target, translationGrad, test::ExpectOK{});
    return GetBackPropagationSceneStats(_scene, test::ExpectOK{});
  };

  // Without solver iterations, the residual is exactly the translation seed.
  params.outerSolverMaxIter = 0;
  auto const starved = solveTranslationAdjoint();
  EXPECT_EQ(starved.maxOuterIters, 0);
  EXPECT_DOUBLE_EQ(starved.residualNorm, 1.0);
  EXPECT_DOUBLE_EQ(starved.maxRelativeResidualNorm, 1.0);
  EXPECT_EQ(starved.convergenceStatus, ConvergenceStatus::Stopped);

  params.outerSolverMaxIter = 10;
  auto const solved = solveTranslationAdjoint();
  EXPECT_EQ(solved.convergenceStatus, ConvergenceStatus::Converged);
  EXPECT_GE(solved.maxOuterIters, 1);
  EXPECT_LE(solved.maxRelativeResidualNorm, params.outerSolverRelTol);
  EXPECT_DOUBLE_EQ(solved.maxRelativeResidualNorm, solved.residualNorm);
  // A healthy solve takes central differences only.
  EXPECT_EQ(SumIslandBackPropCounter(&CIslandBackPropSolverStats::numMinresFallbacks), 0);
  EXPECT_EQ(
      SumIslandBackPropCounter(&CIslandBackPropSolverStats::numOneSidedHessianVectorProducts), 0);
  ColumnVector<real, RigidSize::kAll> const unitGrad = translationGrad;

  // The test is relative, so a small seed iterates and gives the scaled gradient.
  auto const smallSeedStats = solveTranslationAdjoint(kSmallLossScale);
  EXPECT_EQ(smallSeedStats.convergenceStatus, ConvergenceStatus::Converged);
  EXPECT_EQ(smallSeedStats.maxOuterIters, solved.maxOuterIters);
  ColumnVector<real, RigidSize::kAll> const scaledUnitGrad = kSmallLossScale * unitGrad;
  EXPECT_TRUE(NearEqualMatrices(
      translationGrad,
      scaledUnitGrad,
      10_r * params.outerSolverRelTol * kSmallLossScale * unitGrad.Norm()));

  // An absolute floor above the right-hand side norm does not accept the zero adjoint. The
  // threshold is at most half the right-hand side norm.
  params.outerSolverAbsTol = 1_r;
  auto const capped = solveTranslationAdjoint(kSmallLossScale);
  EXPECT_EQ(capped.convergenceStatus, ConvergenceStatus::Converged);
  EXPECT_GE(capped.maxOuterIters, 1);
  EXPECT_LE(capped.maxRelativeResidualNorm, 0.5);
  params.outerSolverAbsTol = 0_r;

  // A failed operator application must not look like a finite residual at z = 0.
  params.outerSolverMaxIter = 1;
  params.epsFiniteDiff = std::numeric_limits<real>::denorm_min();
  params.validateFiniteDiff = true;
  auto const failed = solveTranslationAdjoint();
  EXPECT_FALSE(failed.finiteDiffValid);
  EXPECT_TRUE(std::isinf(failed.residualNorm));
  EXPECT_TRUE(std::isinf(failed.maxRelativeResidualNorm));
  EXPECT_EQ(failed.convergenceStatus, ConvergenceStatus::Diverged);

  // Clean up states
  _scene->ReleaseState(state0);
  _scene->ReleaseState(state1);
}

// A solve that stops above its tolerance is Stopped, and its stats report its relative residual.
// With contact, the finite-difference products are not exactly linear, so the residual has a floor
// above 0.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    BackPropagationSceneStats_ReportStoppedSolvesWithTheirResidual) {
  auto* target =
      LoadScenePrefab(_scene, "rigid_cube_on_plane_coulomb_friction.mochi_scene", "Cube");
  ASSERT_NE(target, nullptr);
  MakeSceneDifferentiable(_scene, test::ExpectOK{});
  auto const state0 = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  auto const state1 = _scene->CaptureState(test::ExpectOK{});

  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  auto solve = [&] {
    SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
    ResetBackPropagation(_scene, test::ExpectOK{});
    PrepareBackPropagate(_scene, state1, state0, test::ExpectOK{});
    ColumnVector<real, RigidSize::kAll> grad = ColumnVector<real, RigidSize::kAll>::Zero();
    grad[0] = 1_r;
    grad[1] = -0.5_r;
    GetCenterOfMassTransformBackward(target, grad, test::ExpectOK{});
    BackPropagate(_scene, test::ExpectOK{});
    return GetBackPropagationSceneStats(_scene, test::ExpectOK{});
  };
  auto const defaults = params;

  // Without a relative tolerance, the solve runs until it makes no progress, at the floor.
  params.outerSolverRelTol = 0_r;
  auto const atFloor = solve();
  EXPECT_EQ(atFloor.convergenceStatus, ConvergenceStatus::Stopped);
  EXPECT_GT(atFloor.maxRelativeResidualNorm, 0.0);
  EXPECT_LT(atFloor.maxRelativeResidualNorm, 1e-4);

  // A solve out of iterations is Stopped above its tolerance.
  params = defaults;
  params.outerSolverMaxIter = 1;
  auto const oneIteration = solve();
  EXPECT_EQ(oneIteration.maxOuterIters, 1);
  EXPECT_EQ(oneIteration.convergenceStatus, ConvergenceStatus::Stopped);
  EXPECT_GT(oneIteration.maxRelativeResidualNorm, params.outerSolverRelTol);

  _scene->ReleaseAllStates();
}

// Coulomb friction, with stick-slip transitions in the rollout.
TEST_IF_P(MOCHI_USE_DOUBLE_PRECISION, MochiDifferentiable, AdjointSolve_FallsBackToMinres) {
  RunMinresFallbackCase(kSolverMaxIter);
}

// Same, from forward states that stop after one Newton iteration, far from convergence.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    AdjointSolve_FallsBackToMinresOnUnconvergedForwardStates) {
  RunMinresFallbackCase(1);
  EXPECT_EQ(_scene->GetSolverStats().convergenceStatus, ConvergenceStatus::Stopped);
}

// The adjoint solve stops relative to its right-hand side, so a scaled loss takes the same
// iterations in every step, and gives the scaled gradient. Contact and friction make
// the finite-difference products nonlinear in the perturbation. Power-of-two scales are exact, so
// rounding can't change the iterations.
TEST_IF_P(
    MOCHI_USE_DOUBLE_PRECISION,
    MochiDifferentiable,
    BackPropagationSceneStats_DoNotDependOnTheLossScale) {
  auto* target =
      LoadScenePrefab(_scene, "rigid_cube_on_plane_coulomb_friction.mochi_scene", "Cube");
  ASSERT_NE(target, nullptr);
  MakeSceneDifferentiable(_scene, test::ExpectOK{});

  int constexpr kNumSteps = 5;
  DynamicArray<StateHandle> states{_scene->CaptureState(test::ExpectOK{})};
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kDt);
    states.push_back(_scene->CaptureState(test::ExpectOK{}));
  }

  struct Rollout {
    DynamicArray<BackPropagationSceneStats> stats;
    DynamicArray<int> numOneSided;
    ColumnVector<real, RigidSize::kAll> grad;
  };
  auto backPropagate = [&](real scale) {
    Rollout rollout;
    ResetBackPropagation(_scene, test::ExpectOK{});
    for (int i = kNumSteps; i > 0; --i) {
      PrepareBackPropagate(_scene, states[i], states[i - 1], test::ExpectOK{});
      if (i == kNumSteps) {
        ColumnVector<real, RigidSize::kAll> seed = ColumnVector<real, RigidSize::kAll>::Zero();
        seed[0] = scale;
        seed[1] = -0.5_r * scale;
        GetCenterOfMassTransformBackward(target, seed, test::ExpectOK{});
      }
      BackPropagate(_scene, test::ExpectOK{});
      rollout.stats.push_back(GetBackPropagationSceneStats(_scene, test::ExpectOK{}));
      rollout.numOneSided.push_back(
          SumIslandBackPropCounter(&CIslandBackPropSolverStats::numOneSidedHessianVectorProducts));
    }
    SetCenterOfMassTransformBackward(target, rollout.grad, test::ExpectOK{});
    return rollout;
  };

  auto const params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  auto const reference = backPropagate(1_r);
  // Some steps stop at the finite-difference floor, still well below 1e-4.
  for (auto const& stats : reference.stats) {
    EXPECT_NE(stats.convergenceStatus, ConvergenceStatus::Diverged);
    EXPECT_LT(stats.maxRelativeResidualNorm, 1e-4);
    EXPECT_GE(stats.maxOuterIters, 1);
  }
  for (real const scale : {128_r, 1_r / 128_r, 1_r / 8192_r}) {
    SCOPED_TRACE(testing::Message() << "scale " << scale);
    auto const scaled = backPropagate(scale);
    for (int k = 0; k < kNumSteps; ++k) {
      auto const& stats = scaled.stats[k];
      auto const& referenceStats = reference.stats[k];
      EXPECT_EQ(stats.convergenceStatus, referenceStats.convergenceStatus);
      EXPECT_EQ(stats.maxOuterIters, referenceStats.maxOuterIters);
      EXPECT_EQ(scaled.numOneSided[k], 0);
      EXPECT_NEAR(
          stats.maxRelativeResidualNorm,
          referenceStats.maxRelativeResidualNorm,
          1e-2 * referenceStats.maxRelativeResidualNorm);
    }
    ColumnVector<real, RigidSize::kAll> const unscaled = (1_r / scale) * scaled.grad;
    EXPECT_TRUE(NearEqualMatrices(
        unscaled, reference.grad, 10_r * params.outerSolverRelTol * reference.grad.Norm()));
  }
  _scene->ReleaseAllStates();
}

// Test that GetBackPropagationSceneStats fails for non-differentiable scenes
TEST_P(MochiDifferentiable, BackPropagationSceneStats_FailsForNonDifferentiableScene) {
  // Do NOT make the scene differentiable
  Error error;
  [[maybe_unused]] auto stats = GetBackPropagationSceneStats(_scene, error);

  // Should return an error for non-differentiable scene
  EXPECT_FALSE(error.IsOK());
}

/***************************************************************************************************
  Mid-back-propagation Capture / Restore Test
*/

// Verify that bisecting a backward pass with @ref Scene::CaptureState / @ref Scene::RestoreState
// yields gradients that are bit-identical to a single-shot reference back-propagation. This
// confirms that:
//   (a) the capture buffer carries the persistent adjoint state alongside forward state on
//       differentiable scenes, and
//   (b) @ref BackPropagate's per-step internal restores do not clobber that live adjoint state.
TEST_IF_P(MOCHI_TEST_ARTICULATED_DOUBLE, MochiDifferentiable, CaptureRestoreAdjoints) {
  Actor* target = LoadScenePrefab(
      _scene,
      "articulated_actor_controller.mochi_scene",
      "ArticulatedActor/ArticulatedActor/Link2_Horizontal");
  MakeSceneDifferentiable(_scene, test::ExpectOK{});

  Actor* articulated = _scene->GetActor(target->GetArticulatedActor(test::ExpectOK{}));
  ASSERT_NE(articulated, nullptr);
  EXPECT_TRUE(articulated->HasArticulatedPoseController(test::ExpectOK{}));
  int const numDofs = articulated->GetNumDofs();

  constexpr int kNumSteps = 6;
  constexpr int kCheckpoint = 3;

  // Initialize controller (zero target velocity).
  ColumnVector<real> initialTargetVel = ColumnVector<real>::Zero(numDofs);
  articulated->SetArticulatedTargetVelocity(initialTargetVel, test::ExpectOK{});

  // Build a control trajectory: starting from the initial pose, drift the target by
  // `controlSpeed * dt * i` on every step.
  DynamicArray<real> initPose(numDofs);
  articulated->GetArticulatedPose(initPose, test::ExpectOK{});
  Matrix<real> control(numDofs, kNumSteps);
  real constexpr kControlSpeed = 5_r;
  for (int j = 0; j < kNumSteps; ++j) {
    real const amplitude = kControlSpeed * kDt * static_cast<real>(j);
    for (int d = 0; d < numDofs; ++d) {
      control(d, j) = initPose[d] + amplitude;
    }
  }

  // Run forward simulation: apply control each step, capture pre/post states.
  DynamicArray<StateHandle> statesPre;
  DynamicArray<StateHandle> statesPost;
  statesPre.reserve(kNumSteps);
  statesPost.reserve(kNumSteps);
  for (int i = 0; i < kNumSteps; ++i) {
    articulated->SetArticulatedTargetPose(control.Col(i), test::ExpectOK{});
    statesPre.push_back(_scene->CaptureState(test::ExpectOK{}));
    _scene->Step(kDt);
    statesPost.push_back(_scene->CaptureState(test::ExpectOK{}));
  }
  MOCHI_DEFER({ _scene->ReleaseAllStates(); });

  // Initial-state gradient extractors.
  auto extractInitialGradients = [&]() {
    ColumnVector<real> gradPose(numDofs);
    ColumnVector<real> gradVel(numDofs);
    SetArticulatedPoseFromJointsBackward(articulated, gradPose, test::ExpectOK{});
    SetArticulatedJointVelocitiesBackward(articulated, gradVel, test::ExpectOK{});
    return std::make_tuple(gradPose, gradVel);
  };

  // Loss: combined translation + rotation error of the link target at the last step.
  auto applyLossGradient = [&]() {
    LastStepTranslationErrorGradient(target);
    LastStepRotationErrorGradient(target);
  };

  // Backward step plus per-step control-gradient extraction.
  auto backPropStep = [&](int i, MatrixView<real> outControlGrads) {
    PrepareBackPropagate(_scene, statesPost[i - 1], statesPre[i - 1], test::ExpectOK{});
    if (i == kNumSteps) {
      applyLossGradient();
    }
    BackPropagate(_scene, test::ExpectOK{});
    SetArticulatedTargetPoseBackward(articulated, outControlGrads.Col(i - 1), test::ExpectOK{});
  };

  // -- Reference run: full backward pass, with a state checkpoint captured mid-way. --
  ResetBackPropagation(_scene, test::ExpectOK{});
  Matrix<real> refControlGrads = Matrix<real>::Zero(numDofs, kNumSteps);
  // Walk back from the last step down to the checkpoint.
  for (int i = kNumSteps; i > kCheckpoint; --i) {
    backPropStep(i, refControlGrads);
  }
  // Capture the full state (forward + adjoints) at the checkpoint.
  StateHandle checkpoint = _scene->CaptureState(test::ExpectOK{});
  // Continue back-propagation through to step 0 to obtain reference gradients.
  for (int i = kCheckpoint; i > 0; --i) {
    backPropStep(i, refControlGrads);
  }
  // Snapshot the post-backward state (forward + accumulated adjoints) for comparison.
  StateHandle refFinalState = _scene->CaptureState(test::ExpectOK{});
  auto [refPose, refVel] = extractInitialGradients();

  // -- Replay run: restore the checkpoint and re-run only the suffix back-propagation. --
  _scene->RestoreState(checkpoint, /*releaseImmediately=*/false, test::ExpectOK{});
  Matrix<real> replayControlGrads = Matrix<real>::Zero(numDofs, kNumSteps);
  for (int i = kCheckpoint; i > 0; --i) {
    backPropStep(i, replayControlGrads);
  }
  // Snapshot the post-backward state for comparison with the reference.
  StateHandle replayFinalState = _scene->CaptureState(test::ExpectOK{});
  auto [replayPose, replayVel] = extractInitialGradients();

  // Replay must reproduce the reference gradients exactly.
  EXPECT_SPAN_EQ(refPose, replayPose);
  EXPECT_SPAN_EQ(refVel, replayVel);
  // Per-step control gradients: the replay only re-ran steps [0, kCheckpoint), so compare those.
  for (int i = 0; i < kCheckpoint; ++i) {
    EXPECT_SPAN_EQ(refControlGrads.Col(i), replayControlGrads.Col(i));
  }
  // The full post-backward snapshots (forward state + all live adjoints) must also match.
  EXPECT_TRUE(_scene->IsEqualState(refFinalState, replayFinalState));
}

/***************************************************************************************************
  Back-propagation Solve State Test
*/

// The back-propagation solve evaluates finite-difference Hessian-vector products at perturbed
// poses. It must leave the state at the solution, because the rest of the backward step reads it.
static void ExpectSolveLeavesStateUnchanged(Scene* scene) {
  MakeSceneDifferentiableForPrecision(scene);
  MOCHI_DEFER({ scene->ReleaseAllStates(); });
  StateHandle const statePre = scene->CaptureState(test::ExpectOK{});
  scene->Step(kDt);
  StateHandle const statePost = scene->CaptureState(test::ExpectOK{});
  ResetBackPropagation(scene, test::ExpectOK{});
  PrepareBackPropagate(scene, statePost, statePre, test::ExpectOK{});

  // Seed a nonzero pose adjoint, the right-hand side of the solve.
  auto& reg = test::GetRegistry(scene);
  for (auto [e, rhs] : reg.view<CDiffContainerState>().each()) {
    for (int i = 0; i < rhs.Rows(); ++i) {
      rhs[i] = 0.1_r * Sin(static_cast<real>(i + 1));
    }
  }

  StateHandle const stateBefore = scene->CaptureState(test::ExpectOK{});
  {
    ScopedSchedulerBinding binding(assert_cast<SceneImpl*>(scene));
    BackPropagationSolve(reg);
  }
  StateHandle const stateAfter = scene->CaptureState(test::ExpectOK{});
  EXPECT_TRUE(scene->IsEqualState(stateBefore, stateAfter));
}

TEST_P(MochiDifferentiable, RigidSolveLeavesStateUnchanged) {
  LoadScenePrefab(_scene, "rigid_cube_free.mochi_scene");
  ExpectSolveLeavesStateUnchanged(_scene);
}

#if MOCHI_USE_HDF5
TEST_P(MochiDifferentiable, ArticulatedSolveLeavesStateUnchanged) {
  LoadScenePrefab(_scene, "articulated_actor_free_motion.mochi_scene");
  ExpectSolveLeavesStateUnchanged(_scene);
}
#endif // MOCHI_USE_HDF5

INSTANTIATE_TEST_SUITE_P(
    ThreadingVariations,
    MochiDifferentiable,
    testing::ValuesIn(kThreadingParams));

#undef MOCHI_TEST_ARTICULATED_DOUBLE
