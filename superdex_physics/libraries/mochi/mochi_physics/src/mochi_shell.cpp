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

#include "mochi_shell.h"

#include "mochi_contact.h"
#include "mochi_core/contact/dmap.h"
#include "mochi_core/element_operations/element_assembler.h"
#include "mochi_core/utils/quaternion_utils.h"
#include "mochi_deformable.h"
#include "mochi_ecs.h"
#include "mochi_integration.h"

#include <mochi_core/utils/batch_config.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>
#include <optional>

using namespace mochi;

// Call once on startup
namespace mochi::shell {
void InitializeOnce(entt::registry& reg) {
  ecs::RegisterComponent<CShellExportParams>(reg);
  ecs::RegisterComponent<CShellPlasticState>(reg);
}

real GetActorMass(entt::registry const& reg, entt::entity actor) {
  MOCHI_ASSERT(ecs::Has<TagShellActor>(reg, actor), "Expected shell actor.");
  auto const& material = ecs::Get<CShellMaterialParams const>(reg, actor);
  auto const& mesh = ecs::Get<CTriangularMesh const>(reg, actor);
  real const area = mesh.mesh->GetTotalMeasure();
  return material.arealDensity * area;
}
} // namespace mochi::shell

ShellMaterialParams mochi::experimental::ShellMaterialParamsFrom3dIsotropic(
    real youngsModulus3d,
    real poissonsRatio3d,
    real density3d,
    real thickness,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(youngsModulus3d) && (youngsModulus3d > 0_r),
      error,
      "Invalid shell material params (3D isotropic inputs): youngsModulus3d must be finite and "
      "positive.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(poissonsRatio3d) && (poissonsRatio3d > -1_r) && (poissonsRatio3d < 0.5_r),
      error,
      "Invalid shell material params (3D isotropic inputs): poissonsRatio3d must be finite and in "
      "(-1, 0.5).");
  MOCHI_ERROR_IF_NOT(
      IsFinite(density3d) && (density3d > 0_r),
      error,
      "Invalid shell material params (3D isotropic inputs): density3d must be finite and "
      "positive.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(thickness) && (thickness > 0_r),
      error,
      "Invalid shell material params (3D isotropic inputs): thickness must be finite and "
      "positive.");
  MOCHI_ERROR_RETURN(error, {});

  // Compute bending stiffness factors from plate bending theory.
  real const bendingFactor =
      (Pow(thickness, 3_r) / 12_r) * youngsModulus3d / (1_r - poissonsRatio3d * poissonsRatio3d);
  // Membrane Lamé parameters from the plane-stress reduction of 3D isotropic linear elasticity,
  // integrated through the thickness (units: [Pa*m] = [N/m]).
  real const membraneMu = thickness * youngsModulus3d / (2_r * (1_r + poissonsRatio3d));
  real const membraneLambda =
      thickness * youngsModulus3d * poissonsRatio3d / (1_r - Sqr(poissonsRatio3d));
  return ShellMaterialParams{
      .membraneLambda = membraneLambda,
      .membraneMu = membraneMu,
      .bendingAlpha = bendingFactor * poissonsRatio3d,
      .bendingBeta = bendingFactor * (1_r - poissonsRatio3d),
      .arealDensity = thickness * density3d};
}

void mochi::shell::ValidateShellMaterialParams(ShellMaterialParams const& params, Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.membraneLambda) && IsFinite(params.membraneMu) &&
          IsFinite(params.bendingAlpha) && IsFinite(params.bendingBeta) &&
          IsFinite(params.arealDensity) && IsFinite(params.massDampingCoefficient) &&
          IsFinite(params.stiffnessDampingCoefficient) &&
          IsFinite(params.membraneCollapseBarrierScale) &&
          IsFinite(params.membraneStrainStiffeningScale) &&
          IsFinite(params.bendingYieldEnergyDensity.value_or(1_r)) &&
          IsFinite(params.bendingPostYieldStiffnessFraction) &&
          IsFinite(params.membraneYieldEnergyDensity.value_or(1_r)) &&
          IsFinite(params.membranePostYieldStiffnessFraction),
      error,
      "Invalid shell material params: All fields must be finite.");
  MOCHI_ERROR_IF_NOT(
      params.membraneMu > 0_r,
      error,
      "Invalid shell material params: membraneMu must be positive.");
  MOCHI_ERROR_IF_NOT(
      params.membraneLambda > -params.membraneMu,
      error,
      "Invalid shell material params: membraneLambda must be greater than -membraneMu "
      "(positive 2D bulk modulus membraneLambda + membraneMu).");
  MOCHI_ERROR_IF_NOT(
      params.bendingBeta > 0_r,
      error,
      "Invalid shell material params: bendingBeta must be positive.");
  MOCHI_ERROR_IF_NOT(
      params.bendingAlpha > -params.bendingBeta / 2_r,
      error,
      "Invalid shell material params: bendingAlpha must be greater than -bendingBeta / 2.");
  MOCHI_ERROR_IF_NOT(
      params.arealDensity > 0_r,
      error,
      "Invalid shell material params: arealDensity must be positive.");
  MOCHI_ERROR_IF_NOT(
      params.massDampingCoefficient >= 0_r,
      error,
      "Invalid shell material params: massDampingCoefficient must be non-negative.");
  MOCHI_ERROR_IF_NOT(
      params.stiffnessDampingCoefficient >= 0_r,
      error,
      "Invalid shell material params: stiffnessDampingCoefficient must be non-negative.");
  MOCHI_ERROR_IF_NOT(
      params.membraneCollapseBarrierScale >= 0_r,
      error,
      "Invalid shell material params: membraneCollapseBarrierScale must be non-negative.");
  MOCHI_ERROR_IF_NOT(
      params.membraneStrainStiffeningScale >= 0_r,
      error,
      "Invalid shell material params: membraneStrainStiffeningScale must be non-negative.");
  MOCHI_ERROR_IF_NOT(
      params.bendingYieldEnergyDensity.value_or(1_r) > 0_r,
      error,
      "Invalid shell material params: bendingYieldEnergyDensity must be positive if set.");
  MOCHI_ERROR_IF_NOT(
      params.bendingPostYieldStiffnessFraction >= 0_r &&
          params.bendingPostYieldStiffnessFraction < 1_r,
      error,
      "Invalid shell material params: bendingPostYieldStiffnessFraction must be in [0, 1).");
  MOCHI_ERROR_IF_NOT(
      params.membraneYieldEnergyDensity.value_or(1_r) > 0_r,
      error,
      "Invalid shell material params: membraneYieldEnergyDensity must be positive if set.");
  MOCHI_ERROR_IF_NOT(
      params.membranePostYieldStiffnessFraction >= 0_r &&
          params.membranePostYieldStiffnessFraction < 1_r,
      error,
      "Invalid shell material params: membranePostYieldStiffnessFraction must be in [0, 1).");
  MOCHI_ERROR_RETURN(error);
}

void mochi::shell::EntityIncrementStep(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagShellActor>,
    CDisplacementSlice<real, TimeStep::Current> const& currDispl,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CDisplacementSlice<real, TimeStep::Previous>& prevDispl,
    CVelocitySlice<real, TimeStep::Previous>& prevVel) {
  prevDispl.CopyFrom(currDispl); // Copy previous displacement
  prevVel.CopyFrom(currVel); // Copy previous velocity
  currVel.value.SetZero(); // Reset current velocity to zero
}

void mochi::shell::RecenterSolutionUsingPivotNode(
    ecs::Included<TagShellActor>,
    CRecenteringParams const& params,
    CRecenteringPivotNode const& pivot,
    CRootTransform& root,
    CDisplacementSlice<real, TimeStep::Current>& currDispl,
    CDisplacementSlice<real, TimeStep::Previous>& prevDispl,
    CIntegrationDisplacementSlices& intDispls,
    CBoundingVolume& bounds) {
  MOCHI_PROFILE_SCOPE();
  std::optional<Real3> const shift = deformable::TranslateRootForRecentering(
      params, Unflatten<Real3 const>(currDispl.value.GetConstSpan())[pivot.index], root, bounds);
  if (!shift) {
    return;
  }
  currDispl.ApplyTranslation(*shift);
  prevDispl.ApplyTranslation(*shift);
  for (auto& prev : intDispls.prevSteps) {
    prev.ApplyTranslation(*shift);
  }
}

void mochi::shell::AddExternalForces(
    CExternalForces const& externalForces,
    TransformRT const& worldFromLocal,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> stageStartDisplacements,
    double* outObj,
    ColumnVectorView<real>* outRes) {
  if (!outObj && !outRes) {
    return;
  }
  constexpr int kNumFields = 3;
  int const numForces = isize(externalForces.dofs);
  VMatrix3x3r const worldFromLocalR = ToVMatrix3x3(worldFromLocal.GetRotation());
  for (int i = 0; i < numForces; ++i) {
    int const dof = externalForces.dofs[i];
    int const component = dof % kNumFields;
    int const nodeStartIndex = dof - component;
    i += deformable::details::AddTranslationalExternalForceEntry(
        externalForces,
        i,
        component,
        nodeStartIndex,
        worldFromLocalR,
        displacements,
        stageStartDisplacements,
        outObj,
        outRes);
  }
}

static ShellPlasticity GetPlasticity(
    std::optional<real> yieldEnergyDensity,
    real postYieldStiffnessFraction,
    DynamicArray<Real3> const& plasticStrain,
    DynamicArray<real> const& accumulatedPlasticStrain) {
  if (!yieldEnergyDensity) {
    return {};
  }
  return {
      .yieldEnergyDensity = *yieldEnergyDensity,
      .postYieldStiffnessFraction = postYieldStiffnessFraction,
      .plasticStrain = MakeConstSpan(plasticStrain),
      .accumulatedPlasticStrain = MakeConstSpan(accumulatedPlasticStrain)};
}

static ShellPlasticity GetMembranePlasticity(
    ShellMaterialParams const& materialParams,
    CShellPlasticState const* plasticState) {
  return plasticState ? GetPlasticity(
                            materialParams.membraneYieldEnergyDensity,
                            materialParams.membranePostYieldStiffnessFraction,
                            plasticState->plasticMembraneStrain,
                            plasticState->accumulatedPlasticMembraneStrain)
                      : ShellPlasticity{};
}

static ShellPlasticity GetBendingPlasticity(
    ShellMaterialParams const& materialParams,
    CShellPlasticState const* plasticState) {
  return plasticState ? GetPlasticity(
                            materialParams.bendingYieldEnergyDensity,
                            materialParams.bendingPostYieldStiffnessFraction,
                            plasticState->plasticCurvatureStrain,
                            plasticState->accumulatedPlasticCurvatureStrain)
                      : ShellPlasticity{};
}

// Scatters the plastic state of a batch of elements [begin, begin + count).
template <int kBatchSize>
static void ScatterShellPlasticity(
    fem::BatchShellPlasticity<kBatchSize> const& batch,
    int begin,
    int count,
    DynamicArray<Real3>& outPlasticStrain,
    DynamicArray<real>& outAccumulatedPlasticStrain) {
  BatchSymMatrix2x2<kBatchSize> const& plasticStrain = batch.plasticStrain;
  for (int b = 0; b < count; ++b) {
    outPlasticStrain[begin + b] =
        Real3{plasticStrain[0][b], plasticStrain[1][b], plasticStrain[2][b]};
    outAccumulatedPlasticStrain[begin + b] = batch.accumulatedPlasticStrain[b];
  }
}

void mochi::shell::CommitPendingPlasticity(entt::registry& reg, entt::entity actor) {
  auto const* state = ecs::TryGet<CShellPlasticState const>(reg, actor);
  if (state && state->hasPendingReturn) {
    ecs::InvokeOnEntity(&AdvanceShellPlasticity, reg, actor);
  }
}

void mochi::shell::AdvanceShellPlasticity(
    ecs::Included<TagShellActor>,
    CLocal2GlobalMap const& l2g,
    CTriangularMesh const& triMesh,
    CShellMaterialParams const& materialParams,
    CDisplacementSlice<real, TimeStep::Current> const& currDispl,
    CShellPlasticState& inOutPlasticState) {
  inOutPlasticState.hasPendingReturn = false;
  ShellPlasticity const membrane = GetMembranePlasticity(materialParams, &inOutPlasticState);
  ShellPlasticity const bending = GetBendingPlasticity(materialParams, &inOutPlasticState);
  if (!membrane.IsPlastic() && !bending.IsPlastic()) {
    return;
  }
  MOCHI_PROFILE_SCOPE();
  constexpr int kBatchSize = kDefaultFemBatchSize;
  int const numElements = l2g.GetNumElements();
  MOCHI_ASSERT_VERBOSE(
      membrane.HasOneEntryPerElement(numElements) && bending.HasOneEntryPerElement(numElements),
      "The plastic states have one entry per element.");
  MOCHI_ASSERT_VERBOSE(l2g.HasPaddedIndices(), "Shell L2G maps must have padded indices.");
  Span<int const> const indicesFlat = l2g.GetPaddedGlobalIndices();
  Span<Real3 const> const meshNodes = triMesh.mesh->GetNodeCoordinates();

  // Each batch reads and writes only its own elements.
  int const numBatches = (numElements + kBatchSize - 1) / kBatchSize;
  constexpr int kMinBatchesPerTask = 32;
  ParallelForN("AdvanceShellPlasticity", numBatches, kMinBatchesPerTask, [&](int batch) {
    // Tail lanes repeat the last element, and are not written.
    int const begin = batch * kBatchSize;
    int const count = Min(kBatchSize, numElements - begin);
    NdArray<int, kBatchSize> elemIndices MOCHI_NO_INIT;
    for (int b = 0; b < kBatchSize; ++b) {
      elemIndices[b] = begin + Min(b, count - 1);
    }
    fem::BatchElementVector<kBatchSize, ShellStencilElement> disp MOCHI_NO_INIT;
    fem::GatherBatchElementVector<
        kBatchSize,
        ShellStencilElement,
        fem::kSpaceDim3,
        fem::kBendingStencilDofs>(indicesFlat, elemIndices, currDispl.value.GetConstSpan(), disp);
    fem::BatchShellPlasticity<kBatchSize> membraneBatch MOCHI_NO_INIT;
    fem::BatchShellPlasticity<kBatchSize> bendingBatch MOCHI_NO_INIT;
    fem::ReturnShellPlasticity<kBatchSize>(
        GatherStencilGlobalNodes<kBatchSize>(indicesFlat, elemIndices),
        meshNodes,
        disp,
        materialParams.membraneLambda,
        materialParams.membraneMu,
        materialParams.bendingAlpha,
        materialParams.bendingBeta,
        GatherShellPlasticity<kBatchSize>(membrane, elemIndices, membraneBatch),
        GatherShellPlasticity<kBatchSize>(bending, elemIndices, bendingBatch));
    if (membrane.IsPlastic()) {
      ScatterShellPlasticity<kBatchSize>(
          membraneBatch,
          begin,
          count,
          inOutPlasticState.plasticMembraneStrain,
          inOutPlasticState.accumulatedPlasticMembraneStrain);
    }
    if (bending.IsPlastic()) {
      ScatterShellPlasticity<kBatchSize>(
          bendingBatch,
          begin,
          count,
          inOutPlasticState.plasticCurvatureStrain,
          inOutPlasticState.accumulatedPlasticCurvatureStrain);
    }
  });
}

void mochi::shell::AssembleBody(
    AssemblyParams const& params, // external parameter
    ecs::Included<TagShellActor>,
    ecs::CtxGlobal<CSceneGravity const> sceneGravity,
    ecs::OptionalTag<TagUseGravity> hasGravityTag,
    CLocal2GlobalMap const& l2g,
    CNodalBasedStructure const& nbs,
    CTriangularMesh const& triMesh,
    CFemSurfaceDiscretizationP1Q1 const& femSurfDisc,
    CRootTransform const& rootTransform,
    CShellMaterialParams const& materialParams,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::Current> const& currDispl,
    CDisplacementSlice<real, TimeStep::StageStart> const& stageStartDispl,
    CVelocitySlice<real, TimeStep::StageStart> const& stageStartVel,
    CExternalForces const& externalForces,
    CShellPlasticState const* plasticState,
    CActorSnle& outActorSnle) {
  bool const hasGravity = hasGravityTag;

  // Inertia vanishes in quasistatic steps, whose time step is infinite.
  bool const hasInertia = IsFinite(intState.dtStage);

  bool const hasMassDamping = materialParams.massDampingCoefficient > 0_r;
  bool const hasStiffnessDamping = materialParams.stiffnessDampingCoefficient > 0_r;
  real const massDampingScale =
      hasMassDamping ? materialParams.massDampingCoefficient / intState.dtStage : 0_r;
  real const stiffnessDampingFactor =
      hasStiffnessDamping ? materialParams.stiffnessDampingCoefficient / intState.dtStage : 0_r;

  // Clear SNLE data
  if (params.assemObj) {
    outActorSnle.ResetObjective();
  }
  if (params.assemRes) {
    outActorSnle.fullResidual.SetZero();
  }
  if (params.assemDRes) {
    MOCHI_PROFILE_SCOPE_N("InitShellDResidual");
    auto const numValues = GetNumValues(outActorSnle.fullDResidual);
    constexpr int kMinValuesPerTask = 150000;
    ParallelForRange(
        "InitShellDResidual", 0, numValues, kMinValuesPerTask, INT_MAX, [&](int rBegin, int rEnd) {
          MOCHI_ASSERT_VERBOSE(rBegin >= 0 && rBegin <= rEnd && rEnd <= numValues);
          AsView(GetValues(outActorSnle.fullDResidual)).MiddleRows(rBegin, rEnd - rBegin).SetZero();
        });
  }

  if (params.assemObj || params.assemRes || params.assemDRes) {
    auto const gravity =
        ToReal3(rootTransform.GetWorldFromLocal().TransformDirectionInverse(sceneGravity->accel));

    // The elements gather the predicted target u₀ + dt·v₀, computed once per assembly.
    ColumnVector<real> predTarget;
    if (hasInertia && (params.assemObj || params.assemRes)) {
      predTarget = stageStartDispl.value + intState.dtStage * stageStartVel.value;
    }

    MOCHI_ASSERT_VERBOSE(
        l2g.GetNumElements() == isize(femSurfDisc.femElements),
        "L2G element count must match the discretization.");
    auto bodyOp = MakeBatchedBodyOp(
        MakeConstSpan(femSurfDisc.femElements),
        triMesh.mesh->GetNodeCoordinates(),
        hasGravity,
        materialParams.membraneLambda,
        materialParams.membraneMu,
        materialParams.bendingAlpha,
        materialParams.bendingBeta,
        2_r * materialParams.membraneCollapseBarrierScale * materialParams.membraneMu,
        materialParams.membraneStrainStiffeningScale * materialParams.membraneMu,
        gravity,
        materialParams.arealDensity,
        predTarget.GetConstSpan(),
        stageStartDispl.value.GetConstSpan(),
        intState.dtStage,
        massDampingScale,
        stiffnessDampingFactor,
        GetMembranePlasticity(materialParams, plasticState),
        GetBendingPlasticity(materialParams, plasticState));

    AssembleObjResDRes<ShellStencilElement>(
        l2g,
        nbs,
        bodyOp,
        currDispl.value,
        AssemblyResults<real>{
            .outObj = &outActorSnle.objective,
            .outRes = AsView(outActorSnle.fullResidual),
            .outDRes = AsView(outActorSnle.fullDResidual),
            .params = params});
  }

  if (!externalForces.Empty()) {
    ColumnVectorView<real> resView = AsView(outActorSnle.fullResidual);
    AddExternalForces(
        externalForces,
        rootTransform.GetWorldFromLocal(),
        AsConstView(currDispl.value),
        AsConstView(stageStartDispl.value),
        params.assemObj ? &outActorSnle.objective : nullptr,
        params.assemRes ? &resView : nullptr);
  }
}

void mochi::shell::EntityReconstructPreviousStep(
    ecs::Included<TagShellActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CDisplacementSlice<real, TimeStep::Current> const& currDispl,
    CVelocitySlice<real, TimeStep::Current> const& currVel,
    CIntegrationDisplacementSlices const& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default> const& intVels,
    CDisplacementSlice<real, TimeStep::Previous>& outPrevDispl,
    CVelocitySlice<real, TimeStep::Previous>& outPrevVel) {
  // Displacements and velocities are both differential variables.
  auto const method = simParams->integrationMethod;
  integration::ReconstructPreviousPoseFromHistoryOrExtrapolate(
      method, time.value, intDispls, currDispl, currVel, outPrevDispl);
  integration::ReconstructPreviousVelocityFromHistoryOrCopy(method, intVels, currVel, outPrevVel);
}

void mochi::shell::EntityPreFirstStage(
    ecs::Included<TagShellActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::Previous> const& prevDispl,
    CVelocitySlice<real, TimeStep::Previous> const& prevVel,
    CIntegrationDisplacementSlices& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels) {
  // Displacement and velocity are differential variables. Compute their values at the beginning
  // of the step using integration utilities.
  integration::ApplyTimeIntegrationStepStart(
      !preserveHistory, intState, intDispls, prevDispl, intDispls.stepStart);
  integration::ApplyTimeIntegrationStepStart(
      !preserveHistory, intState, intVels, prevVel, intVels.stepStart);
}

void mochi::shell::EntityPreStage(
    ecs::Included<TagShellActor>,
    CTimeIntegratorState const& intState,
    CIntegrationDisplacementSlices& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CDisplacementSlice<real, TimeStep::StageStart>& stageStartDispl,
    CVelocitySlice<real, TimeStep::StageStart>& stageStartVel) {
  MOCHI_PROFILE_SCOPE();
  // Displacement and velocity are differential variables. Compute their values at the beginning
  // of the stage using integration utilities.
  integration::ApplyTimeIntegration<TimeTarget::StageStart>(intState, intDispls, stageStartDispl);
  integration::ApplyTimeIntegration<TimeTarget::StageStart>(intState, intVels, stageStartVel);
}

void mochi::shell::EntityPostStage(
    ecs::Included<TagShellActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::StageStart> const& stageStartDispl,
    CDisplacementSlice<real, TimeStep::Current>& currDispl,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CIntegrationDisplacementSlices& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels) {
  MOCHI_PROFILE_SCOPE();
  // Velocity is a differential variable but it's not explicitly solved for to reduce the number
  // of DoFs in the solver. Velocity at the end of the stage is recovered via finite differences
  // of the displacements at the beginning and at the end of the stage.
  currVel.value = (currDispl.value - stageStartDispl.value) * (1_r / intState.dtStage);

  // If the solver diverged, reset the displacements and velocities to zero.
  if (convergence.stageStatus == ConvergenceStatus::Diverged) {
    currDispl.value.SetZero();
    currVel.value.SetZero();
  }

  // Displacement and velocity are differential variables. Push them to the vectors containing the
  // displacements and velocities at the end of each time integration stage.
  intDispls.stages[intState.currentStage].value = currDispl.value;
  intVels.stages[intState.currentStage].value = currVel.value;
}

void mochi::shell::EntityPostLastStage(
    ecs::Included<TagShellActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CDisplacementSlice<real, TimeStep::Current>& currDispl,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CIntegrationDisplacementSlices& intDispls,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CShellPlasticState* plasticState) {
  if (plasticState) {
    // A zeroed stage need not give a zero endpoint (e.g. midpoint extrapolates to −u₀).
    // Never return to such an endpoint or extrapolate the next step from the failed history.
    if (convergence.stepStatus == ConvergenceStatus::Diverged) {
      currDispl.value.SetZero();
      currVel.value.SetZero();
      intDispls.prevSteps.clear();
      intVels.prevSteps.clear();
      plasticState->SetZero();
      return;
    }
    plasticState->hasPendingReturn = true;
  }
  // Displacement and velocity are differential variables. Compute their values at the end of
  // the time step using integration utilities.
  integration::ApplyTimeIntegration<TimeTarget::StepEnd>(intState, intDispls, currDispl);
  integration::ApplyTimeIntegration<TimeTarget::StepEnd>(intState, intVels, currVel);
}

void mochi::shell::EntityPostNewSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagShellActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& actorDofInfo,
    CDisplacementSlice<real, TimeStep::Current>& currSol) {
  MOCHI_PROFILE_SCOPE();
  currSol.value = solution.MiddleRows(dofOffset.poseOffset, actorDofInfo.poseSize);
}

void mochi::shell::EntityPostNewIncrement(
    ColumnVectorView<real const> reference,
    ColumnVectorView<real const> increment,
    ecs::Included<TagShellActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& actorDofInfo,
    CDisplacementSlice<real, TimeStep::Current>& currSol) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(actorDofInfo.dofsSize == actorDofInfo.poseSize, "Unexpected DoF info");
  currSol.value = reference.MiddleRows(dofOffset.poseOffset, actorDofInfo.poseSize) +
      increment.MiddleRows(dofOffset.dofsOffset, actorDofInfo.dofsSize);
}

void mochi::shell::EntityGetSolution(
    ColumnVectorView<real> outSolution,
    ecs::Included<TagShellActor>,
    CDisplacementSlice<real, TimeStep::Current> const& currSol) {
  MOCHI_PROFILE_SCOPE();
  outSolution = currSol.value; // copy values
}

void mochi::shell::EntitySetSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagShellActor>,
    CDisplacementSlice<real, TimeStep::Current>& currSol) {
  MOCHI_PROFILE_SCOPE();
  currSol.value = solution; // copy values
}
