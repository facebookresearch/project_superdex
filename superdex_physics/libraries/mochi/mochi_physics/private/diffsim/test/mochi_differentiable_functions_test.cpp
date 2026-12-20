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

#include <mochi_core/utils/container_utils.h>

#include <mochi_physics/diffsim/mochi_diffsim.h>
#include <mochi_physics/src/mochi_differentiable.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <array>
#include <limits>
#include <string_view>

using namespace mochi;
using namespace mochi::diffsim;
using namespace mochi::test;

namespace {

real constexpr kDt = 0.01_r;
int constexpr kNumSteps = 3;
int constexpr kNumRuns = 2;

// These tests are too slow for CI in non-optimized builds.
// Modify the following line if you ever need to debug them locally.
#if MOCHI_USE_DOUBLE_PRECISION && MOCHI_USE_HDF5 && MOCHI_OPTIMIZED
#define MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS 1
#else
#define MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS 0
#endif

using StepSchedule = std::array<real, kNumSteps>;
StepSchedule constexpr kUniformDts = {kDt, kDt, kDt};
StepSchedule constexpr kDistinctDts = {0.004_r, 0.013_r, 0.007_r};

struct TestParams {
  real tol = 1e-2_r;
  // Large enough to keep the forward solve's noise out of the central differences, small enough to
  // keep discontinuous contact changes out of them.
  real epsFiniteDiff = 1e-6_r;
  StepSchedule timeSteps = kUniformDts;
  int normBlockSize = 0; // Zero compares the whole input gradient.
  // Weight of each output value in the loss, by index.
  std::function<real(int)> outputWeight = [](int) { return 1_r; };
};

bool IsStandaloneDynamicRigid(Actor const* actor) {
  return actor->GetType() == ActorType::Rigid && !actor->IsStatic() && !actor->IsNestedLinkActor();
}

bool IsArticulated(Actor const* actor) {
  return actor->GetType() == ActorType::Articulated;
}

// Takes one step and prepares it for back-propagation, so that a test can call the duals directly:
// output duals, BackPropagate, then input duals. Releases the states of the step at destruction.
class PreparedStep {
 public:
  explicit PreparedStep(Scene* scene) : _scene(scene) {
    _stateOld = scene->CaptureState(ExpectOK{});
    scene->Step(kDt);
    _stateNew = scene->CaptureState(ExpectOK{});
    ResetBackPropagation(scene, ExpectOK{});
    PrepareBackPropagate(scene, _stateNew, _stateOld, ExpectOK{});
  }
  PreparedStep(PreparedStep const&) = delete;
  PreparedStep& operator=(PreparedStep const&) = delete;
  ~PreparedStep() {
    _scene->ReleaseState(_stateOld);
    _scene->ReleaseState(_stateNew);
  }

 private:
  Scene* _scene;
  StateHandle _stateOld;
  StateHandle _stateNew;
};

// Weighs the translations of flat transforms by 1, 3 and 5, so their gradient is not parallel to
// the center-of-mass offsets.
real TranslationWeight(int index) {
  int const entry = index % RigidSize::kAll;
  return entry < RigidSize::kTrans ? static_cast<real>(2 * entry + 1) : 1_r;
}

// Distinct weights in [1, 3) for the outputSize output values, so that the gradients of two values
// with opposite contributions do not cancel in the loss.
std::function<real(int)> DistinctWeights(int outputSize) {
  return [outputSize](int index) {
    return 1_r + 2_r * static_cast<real>(index) / static_cast<real>(outputSize);
  };
}

/// @brief Base fixture for gradient consistency tests of differentiable I/O backward functions.
///
/// Loads the shared mixed scene (rigid + articulated + contact), makes it differentiable,
/// and provides RunFunctionTest() for finite-difference comparison.
/// Always runs kNumSteps forward steps to exercise velocity-dependent gradient paths.
class DifferentiableFunctionsTest : public MochiSceneTestBase {
 protected:
  int _totalDofs = 0;
  int _totalInput = 0;
  int _defaultOutputSize = 0;
  Matrix<real, krylov::kDynamic, kNumSteps> _defaultControl;

  void SetUp() override {
    MochiSceneTestBase::SetUp();

    // Back-propagation requires backward Euler.
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);

    // Load test scene and make it differentiable
    auto const* const kAssetPath =
        "diffsim_tests/mixed_rigid_and_articulated_contact_high_damping_control.mochi_scene";
    prefab::PrefabParams params{.applySceneSettings = false};
    prefab::AddToScene(GetAssetPath(kAssetPath), GetAssetPath(""), _scene, params, ExpectOK{});
    MakeSceneDifferentiable(_scene, ExpectOK{});
    TightenForwardSolver(_scene);

    CollectActorData();
    BuildDefaultControl();
  }

  /// Called at each forward step to apply input to the scene.
  using InputFn = std::function<void(int step)>;
  /// Called after each BackPropagate to accumulate gradients for the given step.
  using InputBackwardFn = std::function<void(int step, ColumnVectorView<real> outGrad)>;
  /// Reads the output function values into a pre-allocated buffer (e.g., calls GetFoo for each
  /// actor).
  using OutputFn = std::function<void(Span<real> output)>;
  /// Called at each step (reverse) to invoke the output dual with the given gradOutput.
  using OutputBackwardFn = std::function<void(Span<real const> gradOutput)>;

  /// Calls fn(actor, inputOffset, numDofs) for each articulated actor with a pose controller.
  /// inputOffset is the offset of its DoFs in a column of _defaultControl.
  template <typename Fn>
  void ForEachControlledActor(Fn const& fn) {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (IsArticulated(actor) && actor->HasArticulatedPoseController(ExpectOK{})) {
        int const numDofs = actor->GetNumDofs();
        fn(actor, inputOffset, numDofs);
        inputOffset += numDofs;
      }
    });
  }

  /// Calls fn(actor, index) for each standalone dynamic rigid actor, counting them by index.
  template <typename Fn>
  void ForEachStandaloneRigidActor(Fn const& fn) {
    int index = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (IsStandaloneDynamicRigid(actor)) {
        fn(actor, index++);
      }
    });
  }

  /// Default input: SetArticulatedTargetPose using _defaultControl.
  void DefaultInputFn(int step) {
    ForEachControlledActor([&](Actor* actor, int inputOffset, int numDofs) {
      actor->SetArticulatedTargetPose(
          _defaultControl.Col(step).MiddleRows(inputOffset, numDofs), ExpectOK{});
    });
  }

  /// Default input backward: SetArticulatedTargetPoseBackward.
  void DefaultInputBackwardFn(int step, ColumnVectorView<real> outGrad) {
    ForEachControlledActor([&](Actor const* actor, int inputOffset, int numDofs) {
      DynamicArray<real> grad(numDofs, 0_r);
      SetArticulatedTargetPoseBackward(actor, grad, ExpectOK{});
      outGrad.MiddleRows(step * _totalInput + inputOffset, numDofs) += AsConstView(grad);
    });
  }

  /// Default output: GetCenterOfMassTransform for all rigid actors.
  void DefaultOutputFn(Span<real> out) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (!actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
        auto transform = actor->GetCenterOfMassTransform(ExpectOK{});
        auto pos = transform.GetTranslation();
        for (int j = 0; j < 3; ++j) {
          out[offset++] = pos[j];
        }
        auto rot = transform.GetRotation().ToReal4();
        for (int j = 0; j < 4; ++j) {
          out[offset++] = rot[j];
        }
      }
    });
  }

  /// Default output backward: GetCenterOfMassTransformBackward for all rigid actors.
  void DefaultOutputBackwardFn(Span<real const> gradOutput) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (!actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
        GetCenterOfMassTransformBackward(
            actor, gradOutput.subspan(offset, RigidSize::kAll), ExpectOK{});
        offset += RigidSize::kAll;
      }
    });
  }

  /// Finite-difference gradient consistency test for backward functions.
  ///
  /// Tests the full chain: input → Step → output → sum loss → BackPropagate → input gradient.
  /// The loss is the sum of output values across all simulation steps. Each callback has a
  /// default:
  /// - Input default: SetArticulatedTargetPose with an internally built control matrix.
  /// - Input backward default: SetArticulatedTargetPoseBackward.
  /// - Output default: GetCenterOfMassTransform for all rigid actors.
  /// - Output backward default: GetCenterOfMassTransformBackward for all rigid actors.
  ///
  /// To test an **input** function, override inputVals/inputFn/inputBackwardFn and leave
  /// output defaults. To test an **output** function, override outputFn/outputBackwardFn and
  /// leave input defaults.
  ///
  /// @param input Values wrt gradient must be compared.
  /// @param inputFn Applies the input function at each step.
  /// @param inputBackwardFn Accumulates input gradients after each BackPropagate.
  /// @param outputSize Number of output values produced by outputFn.
  /// @param outputFn Reads output values into a pre-allocated buffer.
  /// @param outputBackwardFn Invokes the output dual with gradOutput.
  void RunFunctionTest(
      Span<real> input,
      InputFn const& inputFn,
      InputBackwardFn const& inputBackwardFn,
      int outputSize,
      OutputFn const& outputFn,
      OutputBackwardFn const& outputBackwardFn,
      TestParams const& params) {
    int const inputSize = isize(input);
    int const blockSize = params.normBlockSize != 0 ? params.normBlockSize : inputSize;
    ASSERT_GT(blockSize, 0);
    ASSERT_EQ(inputSize % blockSize, 0);

    // Capture initial scene state before any runs.
    StateHandle initialSceneState = _scene->CaptureState(ExpectOK{});
    MOCHI_DEFER(_scene->ReleaseState(initialSceneState));

    bool const distinctSteps = params.timeSteps == kDistinctDts;
    ColumnVector<real> uninterrupted(distinctSteps ? inputSize : 0);

    DynamicArray<real> outputWeights(outputSize);
    for (int i = 0; i < outputSize; ++i) {
      outputWeights[i] = params.outputWeight(i);
    }

    // --- Finite differences, once: the forward is deterministic ---
    MakeSceneNotDifferentiable(_scene, ExpectOK{});
    ColumnVector<real> fdGrad = ColumnVector<real>::Zero(inputSize);
    for (int j = 0; j < inputSize; ++j) {
      auto evalLoss = [&]() {
        real loss = 0_r;
        DynamicArray<real> out(outputSize, 0_r);
        _scene->RestoreState(initialSceneState, false, ExpectOK{});
        for (int s = 0; s < kNumSteps; ++s) {
          inputFn(s);
          _scene->Step(params.timeSteps[s]);
          outputFn(out);
          for (int i = 0; i < outputSize; ++i) {
            loss += outputWeights[i] * out[i];
          }
        }
        return loss;
      };

      real const original = input[j];
      input[j] = original + params.epsFiniteDiff;
      real lossP = evalLoss();

      input[j] = original - params.epsFiniteDiff;
      real lossM = evalLoss();

      fdGrad[j] = (lossP - lossM) / (2_r * params.epsFiniteDiff);

      input[j] = original;
    }

    MakeSceneDifferentiable(_scene, ExpectOK{});

    // Run twice to check reset and checkpoint resume of the analytical pass.
    for (int run = 0; run < kNumRuns; ++run) {
      // Restore scene to initial state before each run.
      _scene->RestoreState(initialSceneState, false, ExpectOK{});

      // Reset backprop containers before each run.
      diffsim::ResetBackPropagation(_scene, ExpectOK{});

      // --- Forward simulation, capturing states ---
      DynamicArray<StateHandle> statesPre(kNumSteps);
      DynamicArray<StateHandle> statesPost(kNumSteps);
      for (int i = 0; i < kNumSteps; ++i) {
        inputFn(i);
        statesPre[i] = _scene->CaptureState(ExpectOK{});
        _scene->Step(params.timeSteps[i]);
        statesPost[i] = _scene->CaptureState(ExpectOK{});
      }

      // --- Backward: prepare each step, apply output backward, then BackPropagate ---
      ColumnVector<real> analyticalGrad = ColumnVector<real>::Zero(inputSize);

      for (int i = kNumSteps - 1; i >= 0; --i) {
        PrepareBackPropagate(_scene, statesPost[i], statesPre[i], ExpectOK{});
        outputBackwardFn(MakeConstSpan(outputWeights));

        BackPropagate(_scene, ExpectOK{});

        if (distinctSteps) {
          GetRegistry().ctx<CSceneTime>().Advance(0.137);
        }
        inputBackwardFn(i, analyticalGrad);
        if (distinctSteps && run == 1 && i == kNumSteps / 2) {
          StateHandle const checkpoint = _scene->CaptureState(ExpectOK{});
          ResetBackPropagation(_scene, ExpectOK{});
          _scene->RestoreState(checkpoint, true, ExpectOK{});
        }
      }
      if (distinctSteps) {
        if (run == 0) {
          uninterrupted = analyticalGrad;
        } else {
          EXPECT_EQ(ColumnVector<real>(analyticalGrad - uninterrupted).Norm(), 0_r);
        }
      }

      // Compare
      for (int offset = 0; offset < inputSize; offset += blockSize) {
        auto ad = analyticalGrad.MiddleRows(offset, blockSize);
        auto fd = fdGrad.MiddleRows(offset, blockSize);
        auto normDiff = ColumnVector<real>(ad - fd).Norm();
        auto maxNorm = Max(ad.Norm(), fd.Norm());
        EXPECT_NE(maxNorm, 0_r);
        EXPECT_NEAR(normDiff / maxNorm, 0_r, params.tol);
      }

      for (auto& state : statesPre) {
        _scene->ReleaseState(state);
      }
      for (auto& state : statesPost) {
        _scene->ReleaseState(state);
      }
    }
  }

  void RunInputFunctionTest(
      Span<real> input,
      InputFn const& inputFn,
      InputBackwardFn const& inputBackwardFn,
      TestParams const& params = {}) {
    RunFunctionTest(
        input,
        inputFn,
        inputBackwardFn,
        _defaultOutputSize,
        [&](Span<real> out) { DefaultOutputFn(out); },
        [&](Span<real const> g) { DefaultOutputBackwardFn(g); },
        params);
  }

  void RunOutputFunctionTest(
      int outputSize,
      OutputFn const& outputFn,
      OutputBackwardFn const& outputBackwardFn,
      TestParams const& params = {}) {
    RunFunctionTest(
        _defaultControl,
        [&](int step) { DefaultInputFn(step); },
        [&](int step, ColumnVectorView<real> outGrad) { DefaultInputBackwardFn(step, outGrad); },
        outputSize,
        outputFn,
        outputBackwardFn,
        params);
  }

  void ExpectStep0TargetVelocityDiscarded(ColumnVector<real>& velocity, InputFn const& inputFn) {
    StateHandle initialSceneState = _scene->CaptureState(ExpectOK{});
    MOCHI_DEFER(_scene->ReleaseState(initialSceneState));

    ResetBackPropagation(_scene, ExpectOK{});

    DynamicArray<StateHandle> statesPre(kNumSteps);
    DynamicArray<StateHandle> statesPost(kNumSteps);
    for (int i = 0; i < kNumSteps; ++i) {
      inputFn(i);
      statesPre[i] = _scene->CaptureState(ExpectOK{});
      _scene->Step(kDt);
      statesPost[i] = _scene->CaptureState(ExpectOK{});
    }

    DynamicArray<real> gradOutput(_defaultOutputSize, 1_r);
    for (int i = kNumSteps - 1; i >= 0; --i) {
      PrepareBackPropagate(_scene, statesPost[i], statesPre[i], ExpectOK{});
      DefaultOutputBackwardFn(MakeConstSpan(gradOutput));
      BackPropagate(_scene, ExpectOK{});

      if (i == 0) {
        _scene->ForEachActor([&](Actor const* actor) {
          if (actor->GetType() == ActorType::Articulated &&
              actor->HasArticulatedPoseController(ExpectOK{})) {
            int const numDofs = actor->GetNumDofs();
            DynamicArray<real> grad(numDofs, 1_r);
            SetArticulatedTargetVelocityBackward(actor, grad, ExpectOK{});
            for (int j = 0; j < numDofs; ++j) {
              EXPECT_EQ(grad[j], 0_r);
            }
          }
        });
      }
    }

    for (auto& state : statesPre) {
      _scene->ReleaseState(state);
    }
    for (auto& state : statesPost) {
      _scene->ReleaseState(state);
    }

    MakeSceneNotDifferentiable(_scene, ExpectOK{});
    auto evalLoss = [&]() {
      real loss = 0_r;
      DynamicArray<real> out(_defaultOutputSize, 0_r);
      _scene->RestoreState(initialSceneState, false, ExpectOK{});
      for (int s = 0; s < kNumSteps; ++s) {
        inputFn(s);
        _scene->Step(kDt);
        DefaultOutputFn(out);
        for (auto v : out) {
          loss += v;
        }
      }
      return loss;
    };

    real const lossBaseline = evalLoss();
    for (int j = 0; j < _totalInput; ++j) {
      velocity(j) += 10_r;
    }
    real const lossPerturbed = evalLoss();
    EXPECT_EQ(lossBaseline, lossPerturbed);
  }

  enum class TargetSequence { PoseFirst, VelocityFirst, InheritedPose };
  void RunTargetVelocityIntegrationTest(
      TestParams const& params,
      TargetSequence sequence = TargetSequence::PoseFirst);

  void RunExternalForcesTest(bool inheritForces);

  void RunControllerForceTest(bool firstActorOnly = false, TestParams const& params = {});

  void RunInitialVelocityTest(
      std::function<bool(Actor const*)> const& hasInitialVelocity,
      real velocityScale,
      int outputSize,
      OutputFn const& outputFn,
      OutputBackwardFn const& outputBackwardFn,
      TestParams const& params);

  void RunVelocityOutputTest(
      int outputSize,
      OutputFn const& outputFn,
      OutputBackwardFn const& outputBackwardFn,
      StepSchedule const& timeSteps);

  void RunRigidVelocityOutputTest(bool isAngular, StepSchedule const& timeSteps);

  // Adds an articulated actor with a free joint, without gravity or contact with the objects.
  void AddFreeArticulatedActor() {
    ArticulatedActorParams freeParams;
    freeParams.joints = {{.type = ArticulatedJointType::Free}};
    freeParams.links = {
        {.shape = CreateUnitCubeTetMeshShape(_mochiContext),
         .layer = "FreeTorque",
         .hasGravity = false,
         .mass = 1_r,
         .centerOfMass = Real3{},
         .momentOfInertia = Real6{0.1_r, 0_r, 0_r, 0.14_r, 0_r, 0.18_r}}};
    _scene->CreateArticulatedActor(freeParams, ExpectOK{});
    _scene->EnableLayerContactSymmetric("FreeTorque", "Object", false, ExpectOK{});
  }

  void RunSetRigidTransformTest(bool isRootTransform);

  // Boundary conditions that a test adds on DoFs of an actor before some steps.
  struct FixedDofs {
    std::string_view actorName;
    DynamicArray<int> dofs;
    DynamicArray<int> addSteps;
    bool isPermanent = false;
  };
  void RunBoundaryConditionsTest(Span<FixedDofs const> fixedDofs, Span<int const> clearSteps);
  void RunControllerForceWithBoundaryConditionsTest(
      Span<FixedDofs const> fixedDofs,
      bool fixedDofsOnly);

 private:
  void BuildDefaultControl() {
    _defaultControl.Resize(_totalInput, kNumSteps);
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        actor->GetArticulatedPose(
            _defaultControl.Col(0).MiddleRows(inputOffset, numDofs), ExpectOK{});
        inputOffset += numDofs;
      }
    });
    for (int i = 1; i < kNumSteps; ++i) {
      _defaultControl.Col(i) = _defaultControl.Col(0);
    }
    for (int j = 0; j < _totalInput; ++j) {
      for (int k = 0; k < kNumSteps; ++k) {
        _defaultControl(j, k) += 0.01_r * static_cast<real>(j + k + 1);
      }
    }
  }

  void CollectActorData() {
    _scene->ForEachActor([&](Actor* actor) {
      if (!actor->IsStatic() && !actor->IsNestedLinkActor()) {
        int numDofs = actor->GetNumDofs();
        bool hasController = actor->GetType() == ActorType::Articulated &&
            actor->HasArticulatedPoseController(ExpectOK{});
        _totalDofs += numDofs;
        _totalInput += hasController ? numDofs : 0;
      }
      if (!actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
        _defaultOutputSize += RigidSize::kAll;
      }
    });
  }
};

// Test with inherited targets: set control target only at the first and last step.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetArticulatedTargetPoseBackwardInheritedTarget) {
  int constexpr kLastStep = kNumSteps - 1;

  Matrix<real, krylov::kDynamic, 2> control(_totalInput, 2);
  control.Col(0) = _defaultControl.Col(0);
  control.Col(1) = _defaultControl.Col(kLastStep);

  // Set target pose only at the first and last step.
  auto inputFn = [&](int step) {
    if (step == 0 || step == kLastStep) {
      int const trueStep = step == kLastStep;
      int colOffset = 0; // Offset within the column (each column has _totalInput rows)
      _scene->ForEachActor([&](Actor* actor) {
        if (actor->GetType() == ActorType::Articulated &&
            actor->HasArticulatedPoseController(ExpectOK{})) {
          int numDofs = actor->GetNumDofs();
          auto targetPose = control.Col(trueStep).MiddleRows(colOffset, numDofs);
          actor->SetArticulatedTargetPose(targetPose, ExpectOK{});
          colOffset += numDofs;
        }
      });
    }
    // else: do nothing — target is inherited from previous step
  };

  // Extract gradient only at the first and last step, where the target was explicitly set.
  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    if (step == 0 || step == kLastStep) {
      int const trueStep = step == kLastStep;
      int colOffset = 0; // Offset within the column
      int gradOffset = trueStep * _totalInput; // Offset in flattened outGrad
      _scene->ForEachActor([&](Actor const* actor) {
        if (actor->GetType() == ActorType::Articulated &&
            actor->HasArticulatedPoseController(ExpectOK{})) {
          int numDofs = actor->GetNumDofs();
          DynamicArray<real> grad(numDofs, 0_r);
          SetArticulatedTargetPoseBackward(actor, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j) {
            outGrad[gradOffset + colOffset + j] += grad[j];
          }
          colOffset += numDofs;
        }
      });
    }
  };

  RunInputFunctionTest(control, inputFn, inputBackwardFn);
}

class MixedSceneStepSchedule : public DifferentiableFunctionsTest,
                               public ::testing::WithParamInterface<StepSchedule> {};

INSTANTIATE_TEST_SUITE_P(
    StepSchedules,
    MixedSceneStepSchedule,
    ::testing::Values(kUniformDts, kDistinctDts),
    [](auto const& info) { return info.index == 0 ? "Uniform" : "Distinct"; });

// Test SetArticulatedPoseFromJointsBackward with control applied at steps 1+.
// At step 0, set initial pose via SetArticulatedPoseFromJoints; at steps 1+, apply default control.
TEST_IF_P(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    MixedSceneStepSchedule,
    SetArticulatedPoseFromJointsBackwardWithControl) {
  // Collect initial poses for all articulated actors.
  int totalArticulatedDofs = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      totalArticulatedDofs += actor->GetNumDofs();
    }
  });

  DynamicArray<real> initialPose(totalArticulatedDofs);
  int offset = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      int numDofs = actor->GetNumDofs();
      actor->GetArticulatedPose(MakeSpan(initialPose).subspan(offset, numDofs), ExpectOK{});
      offset += numDofs;
    }
  });

  // Apply SetArticulatedPoseFromJoints at step 0 (initial pose, before simulation).
  // Apply default control otherwise, so the initial pose is not propagated to other steps.
  auto inputFn = [&](int step) {
    if (step == 0) {
      int off = 0;
      _scene->ForEachActor([&](Actor* actor) {
        if (actor->GetType() == ActorType::Articulated) {
          int numDofs = actor->GetNumDofs();
          DynamicArray<real> velocity(numDofs, 0.1_r);
          actor->SetArticulatedJointVelocities(velocity, ExpectOK{});
          actor->SetArticulatedPoseFromJoints(
              MakeConstSpan(initialPose).subspan(off, numDofs), ExpectOK{});
          off += numDofs;
        }
      });
    } else {
      DefaultInputFn(step);
    }
  };

  // Accumulate initial pose gradient only at step 0.
  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    if (step == 0) {
      int off = 0;
      _scene->ForEachActor([&](Actor const* actor) {
        if (actor->GetType() == ActorType::Articulated) {
          int numDofs = actor->GetNumDofs();
          DynamicArray<real> grad(numDofs, 0_r);
          SetArticulatedPoseFromJointsBackward(actor, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j) {
            outGrad[off + j] += grad[j];
          }
          off += numDofs;
        }
      });
    }
  };

  RunInputFunctionTest(initialPose, inputFn, inputBackwardFn, TestParams{.timeSteps = GetParam()});
}

// Test SetArticulatedPoseFromJointsBackward with no control applied at any step.
// At step 0, set initial pose via SetArticulatedPoseFromJoints; at all steps, no control is
// applied. The controller targets are inherited from the initial pose.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetArticulatedPoseFromJointsBackwardNoControl) {
  // Collect initial poses for all articulated actors.
  int totalArticulatedDofs = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      totalArticulatedDofs += actor->GetNumDofs();
    }
  });

  DynamicArray<real> initialPose(totalArticulatedDofs);
  int offset = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      int numDofs = actor->GetNumDofs();
      actor->GetArticulatedPose(MakeSpan(initialPose).subspan(offset, numDofs), ExpectOK{});
      offset += numDofs;
    }
  });

  // Apply SetArticulatedPoseFromJoints at step 0 only. No control at any step.
  auto inputFn = [&](int step) {
    if (step == 0) {
      int off = 0;
      _scene->ForEachActor([&](Actor* actor) {
        if (actor->GetType() == ActorType::Articulated) {
          int numDofs = actor->GetNumDofs();
          actor->SetArticulatedPoseFromJoints(
              MakeConstSpan(initialPose).subspan(off, numDofs), ExpectOK{});
          off += numDofs;
        }
      });
    }
    // No control applied at any step — targets inherited from initial pose.
  };

  // Accumulate initial pose gradient only at step 0.
  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    if (step == 0) {
      int off = 0;
      _scene->ForEachActor([&](Actor const* actor) {
        if (actor->GetType() == ActorType::Articulated) {
          int numDofs = actor->GetNumDofs();
          DynamicArray<real> grad(numDofs, 0_r);
          SetArticulatedPoseFromJointsBackward(actor, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j) {
            outGrad[off + j] += grad[j];
          }
          off += numDofs;
        }
      });
    }
  };

  RunInputFunctionTest(initialPose, inputFn, inputBackwardFn, TestParams{.tol = 1e-5_r});
}

// The input is the initial velocity of the selected actors, velocityScale * (j + 1) for input j. It
// is set at step 0, with SetVelocity on standalone rigid actors and SetArticulatedJointVelocities
// on articulated actors. The default control is set at every step.
void DifferentiableFunctionsTest::RunInitialVelocityTest(
    std::function<bool(Actor const*)> const& hasInitialVelocity,
    real velocityScale,
    int outputSize,
    OutputFn const& outputFn,
    OutputBackwardFn const& outputBackwardFn,
    TestParams const& params) {
  int inputSize = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (hasInitialVelocity(actor)) {
      inputSize += actor->GetNumDofs();
    }
  });
  ColumnVector<real> velocity(inputSize);
  for (int j = 0; j < inputSize; ++j) {
    velocity(j) = velocityScale * static_cast<real>(j + 1);
  }

  auto inputFn = [&](int step) {
    if (step == 0) {
      int offset = 0;
      _scene->ForEachActor([&](Actor* actor) {
        if (!hasInitialVelocity(actor)) {
          return;
        }
        int const numDofs = actor->GetNumDofs();
        auto const actorVelocity = velocity.MiddleRows(offset, numDofs);
        if (IsArticulated(actor)) {
          actor->SetArticulatedJointVelocities(actorVelocity, ExpectOK{});
        } else {
          actor->SetVelocity(
              Real3{actorVelocity[0], actorVelocity[1], actorVelocity[2]},
              Real3{actorVelocity[3], actorVelocity[4], actorVelocity[5]},
              ExpectOK{});
        }
        offset += numDofs;
      });
    }
    DefaultInputFn(step);
  };

  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    if (step != 0) {
      return;
    }
    int offset = 0;
    _scene->ForEachActor([&](Actor const* actor) {
      if (!hasInitialVelocity(actor)) {
        return;
      }
      int const numDofs = actor->GetNumDofs();
      DynamicArray<real> grad(numDofs, 0_r);
      if (IsArticulated(actor)) {
        SetArticulatedJointVelocitiesBackward(actor, grad, ExpectOK{});
      } else {
        auto const gradSpan = MakeSpan(grad);
        SetVelocityBackward(
            actor,
            gradSpan.subspan(0, RigidSize::kDTrans),
            gradSpan.subspan(RigidSize::kDTrans, RigidSize::kDRot),
            ExpectOK{});
      }
      for (int j = 0; j < numDofs; ++j) {
        outGrad[offset + j] += grad[j];
      }
      offset += numDofs;
    });
  };

  RunFunctionTest(
      velocity, inputFn, inputBackwardFn, outputSize, outputFn, outputBackwardFn, params);
}

TEST_IF_P(MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS, MixedSceneStepSchedule, SetVelocityBackward) {
  RunInitialVelocityTest(
      IsStandaloneDynamicRigid,
      1e-1_r,
      _defaultOutputSize,
      [&](Span<real> out) { DefaultOutputFn(out); },
      [&](Span<real const> g) { DefaultOutputBackwardFn(g); },
      TestParams{.timeSteps = GetParam(), .normBlockSize = GetParam() == kUniformDts ? 1 : 0});
}

// Sets the center-of-mass or root transform of the standalone rigid actors at step 0. The centers
// of mass are offset from the roots, and the actors are rotated, so a rotation moves the center of
// mass by R * com_local.
void DifferentiableFunctionsTest::RunSetRigidTransformTest(bool isRootTransform) {
  int numActors = 0;
  ForEachStandaloneRigidActor([&](Actor* actor, int) {
    actor->SetInertiaProperties(
        actor->GetMass(ExpectOK{}),
        Real3{0.06_r, -0.04_r, 0.08_r},
        actor->GetRigidMomentOfInertiaLocal(ExpectOK{}),
        ExpectOK{});
    TransformRT transform = actor->GetRootTransform();
    transform.SetRotation(Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, 0.2_r));
    actor->SetRootTransform(transform, ExpectOK{});
    ++numActors;
  });

  // The input is [trans(3), quaternion(4)] per actor, from the current transforms.
  ColumnVector<real> transforms(RigidSize::kAll * numActors);
  auto transformRows = [&](int index) {
    return transforms.MiddleRows<RigidSize::kAll>(RigidSize::kAll * index, RigidSize::kAll);
  };
  ForEachStandaloneRigidActor([&](Actor* actor, int index) {
    TransformToRawPose(
        isRootTransform ? actor->GetRootTransform() : actor->GetCenterOfMassTransform(ExpectOK{}),
        transformRows(index));
  });

  // Apply the setter at step 0 only (initial pose), and default control at all steps. The
  // normalization projects the finite differences onto the unit quaternions, which the dual
  // differentiates.
  auto inputFn = [&](int step) {
    if (step == 0) {
      ForEachStandaloneRigidActor([&](Actor* actor, int index) {
        TransformRT transform = TransformFromRawPose(transformRows(index));
        transform.SetRotation(Normalize(transform.GetRotation()));
        if (isRootTransform) {
          actor->SetRootTransform(transform, ExpectOK{});
        } else {
          actor->SetCenterOfMassTransform(transform, ExpectOK{});
        }
      });
    }
    DefaultInputFn(step);
  };

  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    if (step == 0) {
      ForEachStandaloneRigidActor([&](Actor const* actor, int index) {
        NdArray<real, RigidSize::kAll> grad = {};
        if (isRootTransform) {
          SetRootTransformBackward(actor, grad, ExpectOK{});
        } else {
          SetCenterOfMassTransformBackward(actor, grad, ExpectOK{});
        }
        outGrad.MiddleRows(RigidSize::kAll * index, RigidSize::kAll) += AsConstView(grad);
      });
    }
  };

  RunInputFunctionTest(
      transforms, inputFn, inputBackwardFn, TestParams{.normBlockSize = RigidSize::kAll});
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetCenterOfMassTransformBackward) {
  RunSetRigidTransformTest(/*isRootTransform*/ false);
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetRootTransformBackward) {
  RunSetRigidTransformTest(/*isRootTransform*/ true);
}

TEST_IF_P(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    MixedSceneStepSchedule,
    SetArticulatedJointVelocitiesBackward) {
  // Use a non-identity chart in the uncontrolled articulation.
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated &&
        !actor->HasArticulatedPoseController(ExpectOK{})) {
      auto const info = actor->GetArticulatedShapeInfo(ExpectOK{});
      int sphericalDofOffset = -1;
      for (int joint = 0; joint < isize(info.jointTypes); ++joint) {
        if (info.jointTypes[joint] == ArticulatedJointType::Spherical) {
          sphericalDofOffset = info.dofInfo[joint].GetRotOffset();
          break;
        }
      }
      ASSERT_GE(sphericalDofOffset, 0);
      DynamicArray<real> pose(actor->GetNumDofs());
      actor->GetArticulatedPose(pose, ExpectOK{});
      pose[sphericalDofOffset] = 0.3_r;
      actor->SetArticulatedPoseFromJoints(pose, ExpectOK{});
    }
  });

  RunInitialVelocityTest(
      IsArticulated,
      1e-1_r,
      _defaultOutputSize,
      [&](Span<real> out) { DefaultOutputFn(out); },
      [&](Span<real const> g) { DefaultOutputBackwardFn(g); },
      TestParams{
          .tol = GetParam() == kUniformDts ? 1e-3_r : 1e-2_r,
          .epsFiniteDiff = 1e-4_r,
          .timeSteps = GetParam(),
          .normBlockSize = GetParam() == kUniformDts ? 1 : 0});
}

TEST_IF_P(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    MixedSceneStepSchedule,
    SetArticulatedTargetPoseBackward) {
  RunInputFunctionTest(
      _defaultControl,
      [&](int step) { DefaultInputFn(step); },
      [&](int step, ColumnVectorView<real> outGrad) { DefaultInputBackwardFn(step, outGrad); },
      TestParams{.timeSteps = GetParam()});
}

void DifferentiableFunctionsTest::RunTargetVelocityIntegrationTest(
    TestParams const& params,
    TargetSequence sequence) {
  // Build combined control input: target poses + velocities for all steps.
  // Layout: rows = DOFs, columns = [pose_step0, ..., pose_stepN-1, vel_step0, ..., vel_stepN-1].
  Matrix<real, krylov::kDynamic, 2 * kNumSteps> combinedControl(_totalInput, 2 * kNumSteps);

  // Fill poses from _defaultControl
  auto poseControl = combinedControl.LeftCols(kNumSteps);
  poseControl = _defaultControl;

  // Fill velocity columns with non-zero values
  auto velocityControl = combinedControl.RightCols(kNumSteps);
  for (int j = 0; j < _totalInput; ++j) {
    for (int k = 0; k < kNumSteps; ++k) {
      velocityControl(j, k) =
          (params.timeSteps == kUniformDts ? 1_r : 1e-1_r) * static_cast<real>(j + k + 1);
    }
  }

  auto ownsPose = [&](int step) { return sequence != TargetSequence::InheritedPose || step == 0; };
  auto inputFn = [&](int step) {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        auto setVelocity = [&]() {
          actor->SetArticulatedTargetVelocity(
              velocityControl.Col(step).MiddleRows(inputOffset, numDofs), ExpectOK{});
        };
        if (sequence == TargetSequence::VelocityFirst) {
          setVelocity();
        }
        if (ownsPose(step)) {
          actor->SetArticulatedTargetPose(
              poseControl.Col(step).MiddleRows(inputOffset, numDofs), ExpectOK{});
        }
        if (sequence != TargetSequence::VelocityFirst) {
          setVelocity();
        }
        inputOffset += numDofs;
      }
    });
  };

  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor const* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        // Read target pose gradient only where its setter ran.
        if (ownsPose(step)) {
          int const offset = step * _totalInput + inputOffset;
          DynamicArray<real> grad(numDofs, 0_r);
          SetArticulatedTargetPoseBackward(actor, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j) {
            outGrad[offset + j] += grad[j];
          }
        }
        // Read target velocity gradient.
        {
          int const offset = (kNumSteps + step) * _totalInput + inputOffset;
          DynamicArray<real> grad(numDofs, 0_r);
          SetArticulatedTargetVelocityBackward(actor, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j) {
            outGrad[offset + j] += grad[j];
          }
        }
        inputOffset += numDofs;
      }
    });
  };

  RunInputFunctionTest(combinedControl, inputFn, inputBackwardFn, params);
}

TEST_IF_P(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    MixedSceneStepSchedule,
    SetArticulatedTargetVelocityBackward) {
  RunTargetVelocityIntegrationTest(
      TestParams{
          .tol = GetParam() == kUniformDts ? 1e-3_r : 1e-2_r,
          .timeSteps = GetParam(),
          .normBlockSize = _totalInput * kNumSteps});
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    TargetVelocityBeforePose) {
  RunTargetVelocityIntegrationTest(
      TestParams{.tol = 1e-3_r, .normBlockSize = _totalInput * kNumSteps},
      TargetSequence::VelocityFirst);
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    TargetVelocityWithInheritedPose) {
  RunTargetVelocityIntegrationTest(
      TestParams{.tol = 1e-3_r, .normBlockSize = _totalInput * kNumSteps},
      TargetSequence::InheritedPose);
}

/// Test mixed usage: SetArticulatedTargetPose + SetArticulatedTargetVelocity at step 0,
/// then only SetArticulatedTargetPose at remaining steps.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetArticulatedTargetVelocityBackwardFirstStep) {
  // Build combined control input: target poses for all steps + velocity for step 0.
  // Layout: rows = DOFs, columns = [pose_step0, ..., pose_stepN-1, velocity].
  Matrix<real, krylov::kDynamic, kNumSteps + 1> combinedControl(_totalInput, kNumSteps + 1);

  // Fill poses from _defaultControl
  auto poseControl = combinedControl.LeftCols(kNumSteps);
  poseControl = _defaultControl;

  // Fill velocity column with non-zero values
  auto velocityControl = combinedControl.Col(kNumSteps);
  for (int j = 0; j < _totalInput; ++j) {
    velocityControl(j) = 1e-1_r * static_cast<real>(j + 1);
  }

  auto inputFn = [&](int step) {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        // Set target pose at every step.
        actor->SetArticulatedTargetPose(
            poseControl.Col(step).MiddleRows(inputOffset, numDofs), ExpectOK{});
        // At step 0, also set target velocity.
        if (step == 0) {
          actor->SetArticulatedTargetVelocity(
              velocityControl.MiddleRows(inputOffset, numDofs), ExpectOK{});
        }
        inputOffset += numDofs;
      }
    });
  };

  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor const* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        // Read target pose gradient.
        {
          int const offset = step * _totalInput + inputOffset;
          DynamicArray<real> grad(numDofs, 0_r);
          SetArticulatedTargetPoseBackward(actor, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j) {
            outGrad[offset + j] += grad[j];
          }
        }
        // At step 0, also read target velocity gradient.
        if (step == 0) {
          int const offset = kNumSteps * _totalInput + inputOffset;
          DynamicArray<real> grad(numDofs, 0_r);
          SetArticulatedTargetVelocityBackward(actor, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j) {
            outGrad[offset + j] += grad[j];
          }
        }
        inputOffset += numDofs;
      }
    });
  };

  RunInputFunctionTest(combinedControl, inputFn, inputBackwardFn);
}

/// Test mixed usage: SetArticulatedPoseFromJoints at step 0, then SetArticulatedTargetPose
/// at all steps. Tests gradients for both the initial pose and target poses.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetArticulatedPoseFromJointsAndTargetPoseBackward) {
  // Build combined control: [initialPose, pose_step0, ..., pose_stepN-1]
  // Layout: rows = DOFs, columns = [initialPose, targetPose_step0, ..., targetPose_stepN-1].
  Matrix<real, krylov::kDynamic, 1 + kNumSteps> combinedControl(_totalInput, 1 + kNumSteps);

  // Fill initial pose (column 0) from current articulated poses, perturbed slightly.
  auto initialPoseControl = combinedControl.Col(0);
  {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        actor->GetArticulatedPose(initialPoseControl.MiddleRows(inputOffset, numDofs), ExpectOK{});
        inputOffset += numDofs;
      }
    });
  }
  for (int j = 0; j < _totalInput; ++j) {
    initialPoseControl(j) += 0.01_r * static_cast<real>(j + 1);
  }

  // Fill target poses (columns 1 to kNumSteps) from _defaultControl.
  auto poseControl = combinedControl.RightCols(kNumSteps);
  poseControl = _defaultControl;

  // Step 0: SetArticulatedPoseFromJoints (sets state + both targets), then SetArticulatedTargetPose
  // (overwrites target_current).
  // Other steps: only SetArticulatedTargetPose.
  auto inputFn = [&](int step) {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        if (step == 0) {
          actor->SetArticulatedPoseFromJoints(
              initialPoseControl.MiddleRows(inputOffset, numDofs), ExpectOK{});
        }
        actor->SetArticulatedTargetPose(
            poseControl.Col(step).MiddleRows(inputOffset, numDofs), ExpectOK{});
        inputOffset += numDofs;
      }
    });
  };

  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor const* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        DynamicArray<real> grad(numDofs, 0_r);
        // At step 0, read initial-pose gradient (column 0).
        if (step == 0) {
          SetArticulatedPoseFromJointsBackward(actor, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j) {
            outGrad[inputOffset + j] += grad[j];
          }
        }
        // Read target-pose gradient (columns 1 to kNumSteps).
        int const offset = (1 + step) * _totalInput + inputOffset;
        SetArticulatedTargetPoseBackward(actor, grad, ExpectOK{});
        for (int j = 0; j < numDofs; ++j) {
          outGrad[offset + j] += grad[j];
        }
        inputOffset += numDofs;
      }
    });
  };

  RunInputFunctionTest(combinedControl, inputFn, inputBackwardFn);
}

/// Test mixed usage: ResetArticulatedTargetPose followed by SetArticulatedTargetVelocity at
/// step 0. Reset assigns the velocity target to the controller (zeroing any pending velocity), so
/// the subsequent SetArticulatedTargetVelocity must reclaim velocity ownership for its gradient to
/// flow. The velocity moves the old target back from the reset pose by dt * velocity. Tests the
/// gradients of both the reset pose and the velocity.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    ResetArticulatedTargetPoseThenTargetVelocityBackward) {
  // Layout: rows = DOFs, columns = [reset pose, velocity], both applied at step 0.
  Matrix<real, krylov::kDynamic, 2> combinedControl(_totalInput, 2);
  combinedControl.Col(0) = _defaultControl.Col(0);
  auto const resetPose = combinedControl.Col(0);
  auto velocity = combinedControl.Col(1);
  for (int j = 0; j < _totalInput; ++j) {
    velocity(j) = 1e-1_r * static_cast<real>(j + 1);
  }

  // Step 0: reset the target pose, then set the target velocity (which must reclaim velocity
  // ownership from the reset). Remaining steps: default target pose.
  auto inputFn = [&](int step) {
    if (step != 0) {
      DefaultInputFn(step);
      return;
    }
    ForEachControlledActor([&](Actor* actor, int inputOffset, int numDofs) {
      actor->ResetArticulatedTargetPose(resetPose.MiddleRows(inputOffset, numDofs), ExpectOK{});
      actor->SetArticulatedTargetVelocity(velocity.MiddleRows(inputOffset, numDofs), ExpectOK{});
    });
  };

  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    if (step != 0) {
      return;
    }
    ForEachControlledActor([&](Actor const* actor, int inputOffset, int numDofs) {
      DynamicArray<real> grad(numDofs, 0_r);
      ResetArticulatedTargetPoseBackward(actor, grad, ExpectOK{});
      outGrad.MiddleRows(inputOffset, numDofs) += AsConstView(grad);
      SetArticulatedTargetVelocityBackward(actor, grad, ExpectOK{});
      outGrad.MiddleRows(_totalInput + inputOffset, numDofs) += AsConstView(grad);
    });
  };

  RunInputFunctionTest(
      combinedControl, inputFn, inputBackwardFn, TestParams{.normBlockSize = _totalInput});
}

// Target pose ownership, in one call list:
// - Step 0: a reset at the start of the rollout, after a set in the same step.
// - Step 1: a set after a reset in the same step.
// - Step 2: a reset after the set of step 1.
// Each call sets the targets of the controlled actors to its own input column. The columns of the
// overwritten calls have zero gradient. A dual claims the gradient when its setter made the last
// target pose call of the step, so it cannot tell two calls of the same setter apart. Each setter
// is called at most once per step.
TEST_IF_P(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    MixedSceneStepSchedule,
    ResetArticulatedTargetPoseBackward) {
  struct TargetCall {
    int step;
    bool isReset;
  };
  std::array<TargetCall, 5> const calls = {
      TargetCall{.step = 0, .isReset = false},
      TargetCall{.step = 0, .isReset = true},
      TargetCall{.step = 1, .isReset = true},
      TargetCall{.step = 1, .isReset = false},
      TargetCall{.step = 2, .isReset = true}};
  Matrix<real, krylov::kDynamic, krylov::kDynamic> control(_totalInput, isize(calls));
  for (int k = 0; k < isize(calls); ++k) {
    control.Col(k) = _defaultControl.Col(calls[k].step);
    for (int j = 0; j < _totalInput; ++j) {
      control(j, k) += 0.02_r * static_cast<real>(k + 1);
    }
  }

  auto inputFn = [&](int step) {
    for (int k = 0; k < isize(calls); ++k) {
      if (calls[k].step == step) {
        ForEachControlledActor([&](Actor* actor, int inputOffset, int numDofs) {
          auto const pose = control.Col(k).MiddleRows(inputOffset, numDofs);
          if (calls[k].isReset) {
            actor->ResetArticulatedTargetPose(pose, ExpectOK{});
          } else {
            actor->SetArticulatedTargetPose(pose, ExpectOK{});
          }
        });
      }
    }
  };

  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    for (int k = 0; k < isize(calls); ++k) {
      if (calls[k].step == step) {
        ForEachControlledActor([&](Actor const* actor, int inputOffset, int numDofs) {
          DynamicArray<real> grad(numDofs, 0_r);
          if (calls[k].isReset) {
            ResetArticulatedTargetPoseBackward(actor, grad, ExpectOK{});
          } else {
            SetArticulatedTargetPoseBackward(actor, grad, ExpectOK{});
          }
          outGrad.MiddleRows(k * _totalInput + inputOffset, numDofs) += AsConstView(grad);
        });
      }
    }
  };

  RunInputFunctionTest(control, inputFn, inputBackwardFn, TestParams{.timeSteps = GetParam()});
}

/// Test mixed usage: SetArticulatedPoseFromJoints followed by SetArticulatedTargetVelocity at
/// step 0. SetArticulatedPoseFromJoints resets the controller targets and zeroes the target
/// velocity, so the subsequent SetArticulatedTargetVelocity must reclaim velocity ownership. Tests
/// gradients for both the initial pose and the target velocity.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetArticulatedPoseFromJointsThenTargetVelocityBackward) {
  // Build combined control, both columns applied at step 0.
  // Layout: rows = DOFs, columns = [pose, velocity].
  Matrix<real, krylov::kDynamic, 2> combinedControl(_totalInput, 2);

  // Fill pose (column 0) from the current articulated poses, perturbed slightly.
  auto poseControl = combinedControl.Col(0);
  {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        actor->GetArticulatedPose(poseControl.MiddleRows(inputOffset, numDofs), ExpectOK{});
        inputOffset += numDofs;
      }
    });
  }
  for (int j = 0; j < _totalInput; ++j) {
    poseControl(j) += 0.01_r * static_cast<real>(j + 1);
  }

  // Fill velocity (column 1) with non-zero values.
  auto velocityControl = combinedControl.Col(1);
  for (int j = 0; j < _totalInput; ++j) {
    velocityControl(j) = 1e-1_r * static_cast<real>(j + 1);
  }

  // Step 0: SetArticulatedPoseFromJoints (sets state + both targets, zeroes target velocity), then
  // SetArticulatedTargetVelocity (reclaims velocity ownership). Remaining steps: default target
  // pose.
  auto inputFn = [&](int step) {
    if (step != 0) {
      DefaultInputFn(step);
      return;
    }
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        actor->SetArticulatedPoseFromJoints(
            poseControl.MiddleRows(inputOffset, numDofs), ExpectOK{});
        actor->SetArticulatedTargetVelocity(
            velocityControl.MiddleRows(inputOffset, numDofs), ExpectOK{});
        inputOffset += numDofs;
      }
    });
  };

  auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
    if (step != 0) {
      return;
    }
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor const* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        DynamicArray<real> grad(numDofs, 0_r);
        // Pose gradient (column 0).
        SetArticulatedPoseFromJointsBackward(actor, grad, ExpectOK{});
        for (int j = 0; j < numDofs; ++j) {
          outGrad[inputOffset + j] += grad[j];
        }
        // Target velocity gradient (column 1).
        int const velOffset = _totalInput + inputOffset;
        SetArticulatedTargetVelocityBackward(actor, grad, ExpectOK{});
        for (int j = 0; j < numDofs; ++j) {
          outGrad[velOffset + j] += grad[j];
        }
        inputOffset += numDofs;
      }
    });
  };

  RunInputFunctionTest(combinedControl, inputFn, inputBackwardFn);
}

/// Test the reverse ordering: set a target velocity, then reset the target pose in the same step.
/// The reset overwrites the pending velocity with zero, so the velocity input is fully discarded:
/// no gradient may flow to it (the reset, not the velocity setter, owns the velocity target), and
/// perturbing it must not change the loss.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetTargetVelocityThenResetArticulatedTargetPoseBackward) {
  // Target velocity applied (then discarded by the reset) at step 0.
  ColumnVector<real> velocity(_totalInput);
  for (int j = 0; j < _totalInput; ++j) {
    velocity(j) = 1e-1_r * static_cast<real>(j + 1);
  }

  // Reset pose: the current articulated pose (constant, not differentiated).
  ColumnVector<real> resetPose(_totalInput);
  {
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        actor->GetArticulatedPose(resetPose.MiddleRows(inputOffset, numDofs), ExpectOK{});
        inputOffset += numDofs;
      }
    });
  }

  // Step 0: set the target velocity, THEN reset the target pose (which overwrites the pending
  // velocity with zero). Remaining steps: default target pose.
  auto inputFn = [&](int step) {
    if (step != 0) {
      DefaultInputFn(step);
      return;
    }
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int numDofs = actor->GetNumDofs();
        actor->SetArticulatedTargetVelocity(velocity.MiddleRows(inputOffset, numDofs), ExpectOK{});
        actor->ResetArticulatedTargetPose(resetPose.MiddleRows(inputOffset, numDofs), ExpectOK{});
        inputOffset += numDofs;
      }
    });
  };

  ExpectStep0TargetVelocityDiscarded(velocity, inputFn);
}

/// Test the reverse ordering: set a target velocity, then reset target link transforms in the same
/// step. The reset overwrites the pending velocity with zero, so the velocity input is fully
/// discarded.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetTargetVelocityThenResetArticulatedTargetLinkTransformsBackward) {
  ColumnVector<real> velocity(_totalInput);
  for (int j = 0; j < _totalInput; ++j) {
    velocity(j) = 1e-1_r * static_cast<real>(j + 1);
  }

  auto inputFn = [&](int step) {
    if (step != 0) {
      DefaultInputFn(step);
      return;
    }
    int inputOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated &&
          actor->HasArticulatedPoseController(ExpectOK{})) {
        int const numDofs = actor->GetNumDofs();
        auto const numLinks = actor->GetNestedLinkActors(ExpectOK{}).size();
        DynamicArray<TransformRT> resetLinkTransforms(numLinks);
        actor->GetArticulatedLinkTransforms(resetLinkTransforms, ExpectOK{});
        actor->SetArticulatedTargetVelocity(velocity.MiddleRows(inputOffset, numDofs), ExpectOK{});
        actor->ResetArticulatedTargetLinkTransforms(resetLinkTransforms, ExpectOK{});
        inputOffset += numDofs;
      }
    });
  };

  ExpectStep0TargetVelocityDiscarded(velocity, inputFn);
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetCenterOfMassTransformBackward) {
  RunOutputFunctionTest(
      _defaultOutputSize,
      [&](Span<real> out) { DefaultOutputFn(out); },
      [&](Span<real const> g) { DefaultOutputBackwardFn(g); });
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetContactForceWorldBackward) {
  // Select only every other actor, to prevent a trivial zero loss (i.e. forces add up to zero)
  int outputSize = 0;
  bool selectSize = true;
  _scene->ForEachActor([&](Actor* actor) {
    if (selectSize && !actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
      actor->RegisterQuery(QueryType::TotalContactForce, ExpectOK{});
      outputSize += RigidSize::kDTrans;
    }
    selectSize = !selectSize;
  });

  auto outputFn = [&](Span<real> out) {
    int offset = 0;
    bool select = true;
    _scene->ForEachActor([&](Actor* actor) {
      if (select && !actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
        auto const force = actor->GetContactForceWorld(ExpectOK{});
        for (int j = 0; j < RigidSize::kDTrans; ++j) {
          out[offset++] = force[j];
        }
      }
      select = !select;
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    bool select = true;
    _scene->ForEachActor([&](Actor* actor) {
      if (select && !actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
        GetContactForceWorldBackward(
            actor, gradOutput.subspan(offset, RigidSize::kDTrans), ExpectOK{});
        offset += RigidSize::kDTrans;
      }
      select = !select;
    });
  };

  RunOutputFunctionTest(outputSize, outputFn, outputBackwardFn, TestParams{.tol = 2e-2_r});
}

// The standalone rigid actors touch links, dynamic colliders, which turn the world forces.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetContactForceWorldBackwardDynamicColliders) {
  int outputSize = 0;
  ForEachStandaloneRigidActor([&](Actor* actor, int) {
    actor->RegisterQuery(QueryType::TotalContactForce, ExpectOK{});
    outputSize += RigidSize::kDTrans;
  });

  auto outputFn = [&](Span<real> out) {
    ForEachStandaloneRigidActor([&](Actor* actor, int index) {
      auto const force = actor->GetContactForceWorld(ExpectOK{});
      for (int j = 0; j < RigidSize::kDTrans; ++j) {
        out[RigidSize::kDTrans * index + j] = force[j];
      }
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    ForEachStandaloneRigidActor([&](Actor* actor, int index) {
      GetContactForceWorldBackward(
          actor, gradOutput.subspan(RigidSize::kDTrans * index, RigidSize::kDTrans), ExpectOK{});
    });
  };

  RunOutputFunctionTest(outputSize, outputFn, outputBackwardFn, TestParams{.tol = 1e-3_r});
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetContactForceFromActorWorldBackward) {
  struct ActorPair {
    Actor* actor = nullptr;
    Actor* other = nullptr;
  };

  DynamicArray<ActorPair> pairs;
  bool selectSize = true;
  _scene->ForEachActor([&](Actor* actor) {
    if (selectSize && !actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
      actor->RegisterQuery(QueryType::TotalContactForce, ExpectOK{});
      _scene->ForEachActor([&](Actor* other) {
        if (actor != other) {
          pairs.push_back({actor, other});
        }
      });
    }
    selectSize = !selectSize;
  });

  int const outputSize = RigidSize::kDTrans * isize(pairs);

  auto outputFn = [&](Span<real> out) {
    int offset = 0;
    bool hasNonZeroPairForce = false;
    for (auto const& pair : pairs) {
      auto const force = pair.actor->GetContactForceFromActorWorld(pair.other, ExpectOK{});
      hasNonZeroPairForce |= Norm(force) > 0_r;
      for (int j = 0; j < RigidSize::kDTrans; ++j) {
        out[offset++] = force[j];
      }
    }
    EXPECT_TRUE(hasNonZeroPairForce);
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    for (auto const& pair : pairs) {
      GetContactForceFromActorWorldBackward(
          pair.actor, pair.other, gradOutput.subspan(offset, RigidSize::kDTrans), ExpectOK{});
      offset += RigidSize::kDTrans;
    }
  };

  // With equal weights, the forces between two selected actors would cancel in the loss.
  RunOutputFunctionTest(
      outputSize,
      outputFn,
      outputBackwardFn,
      TestParams{.tol = 2e-2_r, .outputWeight = DistinctWeights(outputSize)});
}

// The torques of all rigid actors, links included, whose contacts act on other actors too.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetContactTorqueWorldBackward) {
  auto isSelected = [](Actor const* actor) {
    return !actor->IsStatic() && actor->GetType() == ActorType::Rigid;
  };
  int outputSize = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (isSelected(actor)) {
      actor->RegisterQuery(QueryType::TotalContactForce, ExpectOK{});
      outputSize += RigidSize::kDRot;
    }
  });

  auto outputFn = [&](Span<real> out) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (isSelected(actor)) {
        auto const torque = actor->GetContactTorqueWorld(ExpectOK{});
        for (int j = 0; j < RigidSize::kDRot; ++j) {
          out[offset++] = torque[j];
        }
      }
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (isSelected(actor)) {
        GetContactTorqueWorldBackward(
            actor, gradOutput.subspan(offset, RigidSize::kDRot), ExpectOK{});
        offset += RigidSize::kDRot;
      }
    });
  };

  // With equal weights, the lever arms of a contact between two selected actors would cancel in
  // the loss.
  RunOutputFunctionTest(
      outputSize,
      outputFn,
      outputBackwardFn,
      TestParams{.tol = 1e-3_r, .outputWeight = DistinctWeights(outputSize)});
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetRootTransformBackward) {
  int outputSize = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (!actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
      outputSize += RigidSize::kAll;
    }
  });

  auto outputFn = [&](Span<real> out) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (!actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
        TransformToRawPose(
            actor->GetRootTransform(),
            ColumnVectorView<real, RigidSize::kAll>(&out[offset], RigidSize::kAll));
        offset += RigidSize::kAll;
      }
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (!actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
        GetRootTransformBackward(actor, gradOutput.subspan(offset, RigidSize::kAll), ExpectOK{});
        offset += RigidSize::kAll;
      }
    });
  };

  RunOutputFunctionTest(
      outputSize, outputFn, outputBackwardFn, TestParams{.outputWeight = TranslationWeight});
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedLinkTransformsBackward) {
  int outputSize = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      outputSize += RigidSize::kAll * isize(actor->GetNestedLinkActors(ExpectOK{}));
    }
  });

  auto outputFn = [&](Span<real> out) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated) {
        DynamicArray<TransformRT> transforms(actor->GetNestedLinkActors(ExpectOK{}).size());
        actor->GetArticulatedLinkTransforms(transforms, ExpectOK{});
        for (auto const& transform : transforms) {
          TransformToRawPose(
              transform, ColumnVectorView<real, RigidSize::kAll>(&out[offset], RigidSize::kAll));
          offset += RigidSize::kAll;
        }
      }
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated) {
        int const size = RigidSize::kAll * isize(actor->GetNestedLinkActors(ExpectOK{}));
        GetArticulatedLinkTransformsBackward(actor, gradOutput.subspan(offset, size), ExpectOK{});
        offset += size;
      }
    });
  };

  RunOutputFunctionTest(
      outputSize, outputFn, outputBackwardFn, TestParams{.outputWeight = TranslationWeight});
}

// The duals of GetArticulatedLinkTransforms, SetRootTransform and ResetArticulatedTargetPose refuse
// unsupported actors, wrong sizes and non-finite gradients.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    DualsRejectInvalidArguments) {
  Actor* rigid = nullptr;
  Actor* link = nullptr;
  Actor* controlled = nullptr;
  Actor* uncontrolled = nullptr;
  _scene->ForEachActor([&](Actor* actor) {
    if (IsStandaloneDynamicRigid(actor)) {
      rigid = actor;
    } else if (actor->IsNestedLinkActor()) {
      link = actor;
    } else if (IsArticulated(actor)) {
      (actor->HasArticulatedPoseController(ExpectOK{}) ? controlled : uncontrolled) = actor;
    }
  });
  ASSERT_TRUE(rigid && link && controlled && uncontrolled);

  PreparedStep const step(_scene);

  DynamicArray<real> linkGrad(
      RigidSize::kAll * isize(controlled->GetNestedLinkActors(ExpectOK{})), 0_r);
  GetArticulatedLinkTransformsBackward(rigid, MakeConstSpan(linkGrad), ExpectNotOK{});
  GetArticulatedLinkTransformsBackward(
      controlled, MakeConstSpan(linkGrad).subspan(1), ExpectNotOK{});
  linkGrad[0] = std::numeric_limits<real>::quiet_NaN();
  GetArticulatedLinkTransformsBackward(controlled, MakeConstSpan(linkGrad), ExpectNotOK{});
  BackPropagate(_scene, ExpectOK{});

  NdArray<real, RigidSize::kAll> transformGrad = {};
  SetRootTransformBackward(rigid, transformGrad, ExpectOK{});
  SetRootTransformBackward(link, transformGrad, ExpectNotOK{});
  SetRootTransformBackward(controlled, transformGrad, ExpectNotOK{});
  DynamicArray<real> poseGrad(uncontrolled->GetNumDofs(), 0_r);
  ResetArticulatedTargetPoseBackward(uncontrolled, poseGrad, ExpectNotOK{});
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedPoseBackward) {
  // Compute total output size for GetArticulatedPose across all articulated actors.
  int outputSize = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      outputSize += actor->GetNumDofs();
    }
  });

  auto outputFn = [&](Span<real> out) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated) {
        int numDofs = actor->GetNumDofs();
        actor->GetArticulatedPose(out.subspan(offset, numDofs), ExpectOK{});
        offset += numDofs;
      }
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated) {
        int numDofs = actor->GetNumDofs();
        GetArticulatedPoseBackward(actor, gradOutput.subspan(offset, numDofs), ExpectOK{});
        offset += numDofs;
      }
    });
  };

  RunOutputFunctionTest(outputSize, outputFn, outputBackwardFn, TestParams{.tol = 2e-2_r});
}

// The input is the initial velocity of every dynamic actor and the default control, so that each
// velocity output depends directly on the input.
void DifferentiableFunctionsTest::RunVelocityOutputTest(
    int outputSize,
    OutputFn const& outputFn,
    OutputBackwardFn const& outputBackwardFn,
    StepSchedule const& timeSteps) {
  RunInitialVelocityTest(
      [](Actor const* actor) { return IsStandaloneDynamicRigid(actor) || IsArticulated(actor); },
      5e-2_r,
      outputSize,
      outputFn,
      outputBackwardFn,
      TestParams{
          .tol = 1e-3_r,
          .epsFiniteDiff = 1e-5_r,
          .timeSteps = timeSteps,
          .normBlockSize = timeSteps == kUniformDts ? 1 : 0});
}

// Tests GetLinearVelocityBackward or GetAngularVelocityBackward on standalone rigid actors and
// links.
void DifferentiableFunctionsTest::RunRigidVelocityOutputTest(
    bool isAngular,
    StepSchedule const& timeSteps) {
  auto forEachRigid = [&](auto const& fn) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (!actor->IsStatic() && actor->GetType() == ActorType::Rigid) {
        fn(actor, offset);
        offset += RigidSize::kDTrans;
      }
    });
    return offset;
  };
  int const outputSize = forEachRigid([](Actor*, int) {});

  auto outputFn = [&](Span<real> out) {
    forEachRigid([&](Actor* actor, int offset) {
      Real3 const velocity =
          isAngular ? actor->GetAngularVelocity(ExpectOK{}) : actor->GetLinearVelocity(ExpectOK{});
      for (int j = 0; j < RigidSize::kDTrans; ++j) {
        out[offset + j] = velocity[j];
      }
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    forEachRigid([&](Actor* actor, int offset) {
      auto const grad = gradOutput.subspan(offset, RigidSize::kDTrans);
      if (isAngular) {
        GetAngularVelocityBackward(actor, grad, ExpectOK{});
      } else {
        GetLinearVelocityBackward(actor, grad, ExpectOK{});
      }
    });
  };

  RunVelocityOutputTest(outputSize, outputFn, outputBackwardFn, timeSteps);
}

TEST_IF_P(MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS, MixedSceneStepSchedule, GetLinearVelocityBackward) {
  RunRigidVelocityOutputTest(/*isAngular*/ false, GetParam());
}

TEST_IF_P(MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS, MixedSceneStepSchedule, GetAngularVelocityBackward) {
  RunRigidVelocityOutputTest(/*isAngular*/ true, GetParam());
}

TEST_IF_P(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    MixedSceneStepSchedule,
    GetArticulatedJointVelocitiesBackward) {
  // The shared scene has revolute and spherical joints. Add a free joint.
  AddFreeArticulatedActor();
  int outputSize = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      outputSize += actor->GetNumDofs();
    }
  });

  auto outputFn = [&](Span<real> out) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated) {
        int const numDofs = actor->GetNumDofs();
        actor->GetArticulatedJointVelocities(out.subspan(offset, numDofs), ExpectOK{});
        offset += numDofs;
      }
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->GetType() == ActorType::Articulated) {
        int const numDofs = actor->GetNumDofs();
        GetArticulatedJointVelocitiesBackward(
            actor, gradOutput.subspan(offset, numDofs), ExpectOK{});
        offset += numDofs;
      }
    });
  };

  RunVelocityOutputTest(outputSize, outputFn, outputBackwardFn, GetParam());
}

// The velocity duals refuse static actors, actors of the other kind and wrong sizes.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    VelocityBackwardRejectsUnsupportedActors) {
  RigidActorParams staticParams;
  staticParams.shape = CreateUnitCubeTetMeshShape(_mochiContext);
  staticParams.worldFromLocal = TransformRT{Quaternion::Identity(), Real3{10_r, 0_r, 0_r}};
  staticParams.isStatic = true;
  Actor* staticActor = _scene->CreateRigidActor(staticParams, ExpectOK{});
  PreparedStep const step(_scene);

  real const grad2[2] = {};
  real const grad3[3] = {};
  GetLinearVelocityBackward(staticActor, grad3, ExpectNotOK{});
  GetAngularVelocityBackward(staticActor, grad3, ExpectNotOK{});
  _scene->ForEachActor([&](Actor* actor) {
    if (actor->GetType() == ActorType::Articulated) {
      GetLinearVelocityBackward(actor, grad3, ExpectNotOK{});
      GetAngularVelocityBackward(actor, grad3, ExpectNotOK{});
      DynamicArray<real> const wrongSize(actor->GetNumDofs() + 1, 0_r);
      GetArticulatedJointVelocitiesBackward(actor, wrongSize, ExpectNotOK{});
    } else if (!actor->IsStatic()) {
      GetLinearVelocityBackward(actor, grad2, ExpectNotOK{});
      GetArticulatedJointVelocitiesBackward(actor, grad3, ExpectNotOK{});
    }
  });

  BackPropagate(_scene, ExpectOK{});
}

// GetDofValues of the standalone dynamic rigid actors, with all their DoFs, and of the links and
// articulated actors, with their last and first DoFs, the first twice for links.
TEST_IF_F(MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS, DifferentiableFunctionsTest, GetDofValuesBackward) {
  auto dofIndices = [](Actor const* actor) {
    int const numDofs = actor->GetNumDofs();
    if (actor->IsNestedLinkActor()) {
      return DynamicArray<int>{numDofs - 1, 0, 0};
    }
    return actor->GetType() == ActorType::Articulated ? DynamicArray<int>{numDofs - 1, 0}
                                                      : DynamicArray<int>{};
  };
  auto numValues = [&](Actor const* actor) {
    auto const indices = dofIndices(actor);
    return indices.empty() ? actor->GetNumDofs() : isize(indices);
  };
  auto isDynamic = [](Actor const* actor) {
    return !actor->IsStatic() &&
        (actor->GetType() == ActorType::Rigid || actor->GetType() == ActorType::Articulated);
  };

  int outputSize = 0;
  _scene->ForEachActor([&](Actor* actor) {
    if (isDynamic(actor)) {
      outputSize += numValues(actor);
    }
  });

  auto outputFn = [&](Span<real> out) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (isDynamic(actor)) {
        int const size = numValues(actor);
        actor->GetDofValues(dofIndices(actor), out.subspan(offset, size), ExpectOK{});
        offset += size;
      }
    });
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (isDynamic(actor)) {
        int const size = numValues(actor);
        GetDofValuesBackward(
            actor, dofIndices(actor), gradOutput.subspan(offset, size), ExpectOK{});
        offset += size;
      }
    });
  };

  RunOutputFunctionTest(outputSize, outputFn, outputBackwardFn);
}

// The loss is the controller force of the controlled actors, or of the first one only.
void DifferentiableFunctionsTest::RunControllerForceTest(
    bool firstActorOnly,
    TestParams const& params) {
  DynamicArray<Actor*> actors;
  ForEachControlledActor([&](Actor* actor, int /*offset*/, int /*numDofs*/) {
    if (!firstActorOnly || actors.empty()) {
      actors.push_back(actor);
    }
  });
  int outputSize = 0;
  for (Actor* actor : actors) {
    actor->RegisterQuery(QueryType::ArticulatedControllerForce, ExpectOK{});
    outputSize += actor->GetNumDofs();
  }

  auto outputFn = [&](Span<real> out) {
    auto* outIt = out.begin();
    for (Actor* actor : actors) {
      outIt = std::ranges::copy(actor->GetArticulatedControllerForce(ExpectOK{}), outIt).out;
    }
  };

  auto outputBackwardFn = [&](Span<real const> gradOutput) {
    int offset = 0;
    for (Actor* actor : actors) {
      int const numDofs = actor->GetNumDofs();
      GetArticulatedControllerForceBackward(actor, gradOutput.subspan(offset, numDofs), ExpectOK{});
      offset += numDofs;
    }
  };

  RunOutputFunctionTest(outputSize, outputFn, outputBackwardFn, params);
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedControllerForceBackward) {
  RunControllerForceTest();
}

// The back-propagation assembles the controllers of the actors in the loss only.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedControllerForceBackwardOfOneActor) {
  RunControllerForceTest(/*firstActorOnly*/ true);
}

// Boundary conditions fix DoFs of the controlled actors, and the loss is their controller force,
// with distinct weights on all their DoFs, or on the fixed DoFs only.
void DifferentiableFunctionsTest::RunControllerForceWithBoundaryConditionsTest(
    Span<FixedDofs const> fixedDofs,
    bool fixedDofsOnly) {
  DynamicArray<bool> isFixed;
  ForEachControlledActor([&](Actor* actor, int /*offset*/, int numDofs) {
    int const offset = isize(isFixed);
    isFixed.resize(offset + numDofs, false);
    for (auto const& fixed : fixedDofs) {
      if (FindActorByName(_scene, fixed.actorName) == actor) {
        for (int i : fixed.dofs) {
          isFixed[offset + i] = true;
        }
      }
    }
  });
  for (auto const& fixed : fixedDofs) {
    Actor* actor = FindActorByName(_scene, fixed.actorName);
    ColumnVector<real> values(isize(fixed.dofs));
    actor->GetDofValues(fixed.dofs, values, ExpectOK{});
    actor->AddBoundaryConditionDofsWorldPermanent(fixed.dofs, values, ExpectOK{});
  }
  auto const weights = DistinctWeights(isize(isFixed));
  RunControllerForceTest(
      /*firstActorOnly*/ false, TestParams{.outputWeight = [&](int i) {
        return !fixedDofsOnly || isFixed[i] ? weights(i) : 0_r;
      }});
}

// The root revolute joint of the first controlled actor.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedControllerForceBackwardWithBoundaryConditions) {
  FixedDofs const fixedDofs[] = {{.actorName = "ArticulatedActor1/ArticulatedActor", .dofs = {0}}};
  RunControllerForceWithBoundaryConditionsTest(fixedDofs, /*fixedDofsOnly*/ false);
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedControllerForceBackwardWithBoundaryConditionsOnFixedDofs) {
  FixedDofs const fixedDofs[] = {{.actorName = "ArticulatedActor1/ArticulatedActor", .dofs = {0}}};
  RunControllerForceWithBoundaryConditionsTest(fixedDofs, /*fixedDofsOnly*/ true);
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedControllerForceBackwardWithBoundaryConditionsSpherical) {
  // A revolute joint of the first controlled actor, and the root revolute joint and the spherical
  // joint (3D rotation) of the second.
  FixedDofs const fixedDofs[] = {
      {.actorName = "ArticulatedActor1/ArticulatedActor", .dofs = {1}},
      {.actorName = "ArticulatedActor2/ArticulatedActor", .dofs = {0, 2, 3, 4}}};
  RunControllerForceWithBoundaryConditionsTest(fixedDofs, /*fixedDofsOnly*/ false);
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedControllerForceBackwardWithBoundaryConditionsSphericalOnFixedDofs) {
  FixedDofs const fixedDofs[] = {
      {.actorName = "ArticulatedActor1/ArticulatedActor", .dofs = {1}},
      {.actorName = "ArticulatedActor2/ArticulatedActor", .dofs = {0, 2, 3, 4}}};
  RunControllerForceWithBoundaryConditionsTest(fixedDofs, /*fixedDofsOnly*/ true);
}

// The controller force excludes the other constraints of the island: a spherical joint between the
// last link of a controlled actor and a rigid actor, at the midpoint of their origins.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    GetArticulatedControllerForceBackwardWithJoint) {
  Actor* link = nullptr;
  ForEachControlledActor([&](Actor* actor, int /*offset*/, int /*numDofs*/) {
    link = _scene->GetActor(actor->GetNestedLinkActors(ExpectOK{}).back());
  });
  Actor* cube = nullptr;
  ForEachStandaloneRigidActor([&](Actor* actor, int /*index*/) { cube = actor; });
  TransformRT const linkTransform = link->GetRootTransform();
  TransformRT const cubeTransform = cube->GetRootTransform();
  Real3 const anchor = 0.5_r * (linkTransform.GetTranslation() + cubeTransform.GetTranslation());
  RigidSphericalJointConstraintParams params;
  params.actorA = link->GetHandle();
  params.actorB = cube->GetHandle();
  params.localPosA = linkTransform.TransformPointInverse(anchor);
  params.localPosB = cubeTransform.TransformPointInverse(anchor);
  _scene->CreateRigidSphericalJointConstraint(params, ExpectOK{});
  RunControllerForceTest();
}

void DifferentiableFunctionsTest::RunExternalForcesTest(bool inheritForces) {
  AddFreeArticulatedActor();
  _defaultOutputSize += RigidSize::kAll;

  StateHandle const initialState = _scene->CaptureState(ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(initialState));
  for (ActorType forceType : {ActorType::Articulated, ActorType::Rigid}) {
    _scene->RestoreState(initialState, false, ExpectOK{});
    int totalForceInput = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (!actor->IsStatic() && !actor->IsNestedLinkActor() && actor->GetType() == forceType) {
        totalForceInput += actor->GetNumDofs();
      }
    });

    // With inherited forces, they are written only at the first and last step, so the middle step
    // inherits those of the first. Its column of the control is unused.
    auto isWriteStep = [&](int step) {
      return !inheritForces || step == 0 || step == kNumSteps - 1;
    };
    Matrix<real, krylov::kDynamic, kNumSteps> forceControl(totalForceInput, kNumSteps);
    for (int j = 0; j < totalForceInput; ++j) {
      for (int k = 0; k < kNumSteps; ++k) {
        forceControl(j, k) = 1e-1_r * static_cast<real>(j + k + 1);
      }
    }

    int forceOffset = 0;
    _scene->ForEachActor([&](Actor* actor) {
      if (actor->IsStatic() || actor->IsNestedLinkActor() || actor->GetType() != forceType) {
        return;
      }
      DynamicArray<int> rotationalDofs;
      if (actor->GetType() == ActorType::Rigid) {
        rotationalDofs = {3, 4, 5};
      } else {
        auto const info = actor->GetArticulatedShapeInfo(ExpectOK{});
        for (auto const& dof : info.dofInfo) {
          if (dof.rotSize == 3) {
            for (int i = 0; i < 3; ++i) {
              rotationalDofs.push_back(dof.GetRotOffset() + i);
            }
          }
        }
      }
      for (int i = 0; i < isize(rotationalDofs); ++i) {
        real const sign = i % 3 == 1 ? -1_r : 1_r;
        forceControl.Row(forceOffset + rotationalDofs[i]) *=
            sign * (actor->GetType() == ActorType::Rigid ? 10_r : 100_r);
      }
      forceOffset += actor->GetNumDofs();
    });

    auto inputFn = [&](int step) {
      if (!isWriteStep(step)) {
        return;
      }
      int offset = 0;
      _scene->ForEachActor([&](Actor* actor) {
        if (!actor->IsStatic() && !actor->IsNestedLinkActor() && actor->GetType() == forceType) {
          int numDofs = actor->GetNumDofs();
          DynamicArray<int> dofs;
          dofs.resize_noinit(numDofs);
          std::iota(dofs.begin(), dofs.end(), 0);
          actor->SetExternalForcesOnDofs(
              dofs, forceControl.Col(step).MiddleRows(offset, numDofs), ExpectOK{});
          offset += numDofs;
        }
      });
    };

    auto inputBackwardFn = [&](int step, ColumnVectorView<real> outGrad) {
      if (!isWriteStep(step)) {
        return;
      }
      int offset = step * totalForceInput;
      _scene->ForEachActor([&](Actor const* actor) {
        if (!actor->IsStatic() && !actor->IsNestedLinkActor() && actor->GetType() == forceType) {
          int numDofs = actor->GetNumDofs();
          DynamicArray<int> dofs;
          dofs.resize_noinit(numDofs);
          std::iota(dofs.begin(), dofs.end(), 0);
          DynamicArray<real> grad(numDofs, 0_r);
          SetExternalForcesOnDofsBackward(actor, dofs, grad, ExpectOK{});
          for (int j = 0; j < numDofs; ++j, ++offset) {
            outGrad[offset] += grad[j];
          }
        }
      });
    };

    RunInputFunctionTest(forceControl, inputFn, inputBackwardFn);
  }
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetExternalForcesOnDofsBackward) {
  RunExternalForcesTest(/*inheritForces*/ false);
}

// Test with inherited forces: the gradient of a write includes that of the steps that inherit it.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    SetExternalForcesOnDofsBackwardInheritedForces) {
  RunExternalForcesTest(/*inheritForces*/ true);
}

// Tests the default input and output with boundary conditions, whose values are constants: those
// of the initial state, plus a drift for clearable ones. The steps in clearSteps clear the
// conditions of the actors before the adds.
void DifferentiableFunctionsTest::RunBoundaryConditionsTest(
    Span<FixedDofs const> fixedDofs,
    Span<int const> clearSteps) {
  DynamicArray<Actor*> actors;
  DynamicArray<Matrix<real, krylov::kDynamic, kNumSteps>> values;
  for (auto const& fixed : fixedDofs) {
    Actor* actor = FindActorByName(_scene, fixed.actorName);
    actors.push_back(actor);
    int const numFixed = isize(fixed.dofs);
    ColumnVector<real> initial(numFixed);
    actor->GetDofValues(fixed.dofs, initial, ExpectOK{});
    values.emplace_back(numFixed, kNumSteps);
    auto& actorValues = values.back();
    real const drift = fixed.isPermanent ? 0_r : 1e-3_r;
    for (int j = 0; j < numFixed; ++j) {
      for (int k = 0; k < kNumSteps; ++k) {
        actorValues(j, k) = initial[j] + drift * static_cast<real>(j + k + 1);
      }
    }
  }

  auto inputFn = [&](int step) {
    if (Contains(clearSteps, step)) {
      for (Actor* actor : actors) {
        actor->ClearBoundaryConditions();
      }
    }
    for (int i = 0; i < isize(fixedDofs); ++i) {
      auto const& fixed = fixedDofs[i];
      if (!Contains(fixed.addSteps, step)) {
        continue;
      }
      if (fixed.isPermanent) {
        actors[i]->AddBoundaryConditionDofsWorldPermanent(
            fixed.dofs, values[i].Col(step), ExpectOK{});
      } else {
        actors[i]->AddBoundaryConditionDofsWorld(fixed.dofs, values[i].Col(step), ExpectOK{});
      }
    }
    DefaultInputFn(step);
  };
  RunInputFunctionTest(_defaultControl, inputFn, [&](int step, ColumnVectorView<real> outGrad) {
    // The output has gradients wrt fixed DoFs, which the adjoint solve must drop to converge.
    EXPECT_EQ(
        GetBackPropagationSceneStats(_scene, ExpectOK{}).convergenceStatus,
        ConvergenceStatus::Converged);
    DefaultInputBackwardFn(step, outGrad);
  });
}

// The steps of a test, in order.
int constexpr kEachStep[] = {0, 1, 2};
static_assert(std::size(kEachStep) == kNumSteps);

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    BoundaryConditionsRigidTranslation) {
  FixedDofs const fixedDofs[] = {
      {.actorName = "RigidCube1", .dofs = {0, 1, 2}, .addSteps = {0, 1, 2}}};
  RunBoundaryConditionsTest(fixedDofs, kEachStep);
}

TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    BoundaryConditionsRigidRotation) {
  FixedDofs const fixedDofs[] = {
      {.actorName = "RigidCube2", .dofs = {3, 4, 5}, .addSteps = {0, 1, 2}}};
  RunBoundaryConditionsTest(fixedDofs, kEachStep);
}

// Revolute joints and the 3D rotation of a spherical joint, with a pose controller (actors 1 and 2)
// and without (actor 3).
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    BoundaryConditionsArticulated) {
  FixedDofs const fixedDofs[] = {
      {.actorName = "ArticulatedActor1/ArticulatedActor", .dofs = {1}, .addSteps = {0, 1, 2}},
      {.actorName = "ArticulatedActor2/ArticulatedActor", .dofs = {2, 3, 4}, .addSteps = {0, 1, 2}},
      {.actorName = "ArticulatedActor3/ArticulatedActor",
       .dofs = {0, 2, 3, 4},
       .addSteps = {0, 1, 2}}};
  RunBoundaryConditionsTest(fixedDofs, kEachStep);
}

// Added before the first step and kept, clearable and permanent.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    BoundaryConditionsHeldAndPermanent) {
  FixedDofs const fixedDofs[] = {
      {.actorName = "RigidCube1", .dofs = {0, 1, 2, 3, 4, 5}, .addSteps = {0}},
      {.actorName = "ArticulatedActor1/ArticulatedActor",
       .dofs = {0},
       .addSteps = {0},
       .isPermanent = true}};
  RunBoundaryConditionsTest(fixedDofs, {});
}

// A clearable condition overrides a permanent one until a clear, which keeps the permanent one.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    BoundaryConditionsPermanentAfterClear) {
  FixedDofs const fixedDofs[] = {
      {.actorName = "RigidCube2", .dofs = {0, 1, 2}, .addSteps = {0}, .isPermanent = true},
      {.actorName = "RigidCube2", .dofs = {0, 1, 2}, .addSteps = {0}}};
  int const clearSteps[] = {1};
  RunBoundaryConditionsTest(fixedDofs, clearSteps);
}

// Forces on fixed DoFs have no effect, so their gradients are zero.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    BoundaryConditionsExternalForces) {
  auto fixDofs = [&](std::string_view actorName, Span<int const> dofs) {
    Actor* actor = FindActorByName(_scene, actorName);
    ColumnVector<real> values(isize(dofs));
    actor->GetDofValues(dofs, values, ExpectOK{});
    actor->AddBoundaryConditionDofsWorldPermanent(dofs, values, ExpectOK{});
  };
  fixDofs("RigidCube1", std::array{0, 1, 2});
  fixDofs("ArticulatedActor1/ArticulatedActor", std::array{0});
  fixDofs("ArticulatedActor3/ArticulatedActor", std::array{2, 3, 4});
  RunExternalForcesTest(/*inheritForces*/ false);
}

// The fixed DoFs change during the rollout.
TEST_IF_F(
    MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS,
    DifferentiableFunctionsTest,
    BoundaryConditionsAddedClearedAndAddedAgain) {
  FixedDofs const fixedDofs[] = {
      {.actorName = "RigidCube1", .dofs = {0, 1, 2, 3, 4, 5}, .addSteps = {0, 2}},
      {.actorName = "ArticulatedActor3/ArticulatedActor", .dofs = {2, 3, 4}, .addSteps = {0, 2}}};
  int const clearSteps[] = {1};
  RunBoundaryConditionsTest(fixedDofs, clearSteps);
}

#undef MOCHI_TEST_DIFFERENTIABLE_FUNCTIONS

} // namespace
