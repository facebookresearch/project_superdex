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

#include "mochi_rod.h"

#include "mochi_actor_convergence.h"
#include "mochi_contact_filter.h"
#include "mochi_deformable.h"
#include "mochi_discretization_functions.h"
#include "mochi_ecs.h"
#include "mochi_integration.h"
#include "mochi_island.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_rod_pose.h"
#include "mochi_shape.h"
#include "mochi_simulation.h"
#include "mochi_snle.h"

#include <mochi_core/element_operations/element_assembler.h>
#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/mesh_data.h>
#include <mochi_core/geometry/mesh_data_utils.h>
#include <mochi_core/geometry/model_data.h>
#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/linear_algebra/any_matrix.h>
#include <mochi_core/linear_algebra/block_sparse_matrix.h>
#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/linear_algebra/sparse_matrix.h>
#include <mochi_core/linear_algebra/utils/assembly.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/batch_config.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/graph_utils.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/vmatrix.h>

#include <algorithm>
#include <array>
#include <optional>

using namespace mochi;

// Initialize an (up-to-)3-node stencil starting at each node.
std::pair<Graph<int, int>, Graph<int, int>> mochi::GenerateRodConnectivityAndStencil(
    int numNodes,
    bool isClosedLoop) {
  int constexpr kNumStencilNodes = fem::kNumRodStencilNodes;
  int const maxConnectivitySize = kNumStencilNodes * numNodes;
  GraphBuilder<int, int> connectivityBuilder(numNodes, maxConnectivitySize);
  GraphBuilder<int, int> stencilBuilder(numNodes, maxConnectivitySize);
  for (int i = 0; i < numNodes; i++) {
    DynamicArray<int> connectivityRow;
    connectivityRow.reserve(kNumStencilNodes);
    DynamicArray<int> stencilRow;
    stencilRow.reserve(kNumStencilNodes);

    int const maxStep = isClosedLoop ? 2 : Min(2, numNodes - 1 - i);
    for (int s = 0; s <= maxStep; ++s) {
      connectivityRow.push_back((i + s) % numNodes);
      stencilRow.push_back(s);
    }

    connectivityBuilder.append(connectivityRow);
    stencilBuilder.append(stencilRow);
  }
  return {connectivityBuilder.Build(), stencilBuilder.Build()};
}

namespace mochi::rod {
void InitializeOnce(ecs::Registry& reg) {
  ecs::RegisterComponent<CPolylineMesh>(reg);
  ecs::RegisterComponent<CNodalMasses>(reg);
  ecs::RegisterComponent<CElementRotationalInertias>(reg);
  ecs::RegisterComponent<CReferenceElementFrameAxes>(reg);
  ecs::RegisterComponent<CRodReferenceBendTwist>(reg);
  ecs::RegisterComponent<CReferenceNodeCurvatureBinormal>(reg);
  ecs::RegisterComponent<CRodMaterialParams>(reg);
  ecs::RegisterComponent<CRodPlasticState>(reg);
  ecs::RegisterComponent<CRodExportParams>(reg);
  ecs::RegisterComponent<CIntegrationRodPoses>(reg);
  ecs::RegisterComponent<CRodPose<TimeStep::Current>>(reg);
  ecs::RegisterComponent<CRodPose<TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CRodPose<TimeStep::Previous>>(reg);
  ecs::RegisterComponent<CRodVisualMeshEmbedding>(reg);
  ecs::RegisterComponent<CRodContactSkinEmbedding>(reg);
}

// Serializes frame axes to the packed pose vector layout [displacement_twist | axes].
static void SerializeFrameAxes(
    Span<Real3 const> frameAxes,
    int axesOffset,
    ColumnVectorView<real> outSolution) {
  int const numElements = isize(frameAxes);
  MOCHI_ASSERT_VERBOSE(
      isize(outSolution) >= axesOffset + 3 * numElements,
      "Size mismatch in frame axis serialization.");
  for (int i = 0; i < numElements; ++i) {
    int const base = axesOffset + 3 * i;
    outSolution[base + 0] = frameAxes[i][0];
    outSolution[base + 1] = frameAxes[i][1];
    outSolution[base + 2] = frameAxes[i][2];
  }
}

// Deserializes frame axes from the packed pose vector layout [displacement_twist | axes].
static void DeserializeFrameAxes(
    ColumnVectorView<real const> solution,
    int axesOffset,
    Span<Real3> outFrameAxes) {
  int const numElements = isize(outFrameAxes);
  MOCHI_ASSERT_VERBOSE(
      isize(solution) >= axesOffset + 3 * numElements,
      "Size mismatch in frame axis deserialization.");
  for (int i = 0; i < numElements; ++i) {
    int const base = axesOffset + 3 * i;
    outFrameAxes[i] = Real3{solution[base], solution[base + 1], solution[base + 2]};
  }
}

void EntityGetSolution(
    ColumnVectorView<real> outSolution,
    ecs::Included<TagRodActor>,
    CRodPose<TimeStep::Current> const& currPose) {
  MOCHI_PROFILE_SCOPE();
  int const dofsSize = isize(currPose.value.displacements);
  outSolution.MiddleRows(0, dofsSize) = currPose.value.displacements;
  SerializeFrameAxes(MakeConstSpan(currPose.value.frameAxes), dofsSize, outSolution);
}

void EntitySetSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagRodActor>,
    CRodPose<TimeStep::Current>& currPose) {
  MOCHI_PROFILE_SCOPE();
  int const dofsSize = isize(currPose.value.displacements);
  currPose.value.displacements = solution.MiddleRows(0, dofsSize);
  DeserializeFrameAxes(solution, dofsSize, MakeSpan(currPose.value.frameAxes));
}

void EntityPostNewSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagRodActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& actorDofInfo,
    CRodPose<TimeStep::Current>& currPose) {
  MOCHI_PROFILE_SCOPE();
  currPose.value.displacements = solution.MiddleRows(dofOffset.poseOffset, actorDofInfo.dofsSize);
  int const axesOffset = dofOffset.poseOffset + actorDofInfo.dofsSize;
  DeserializeFrameAxes(solution, axesOffset, MakeSpan(currPose.value.frameAxes));
}

void EntityPostNewIncrement(
    ColumnVectorView<real const> reference,
    ColumnVectorView<real const> increment,
    ecs::Included<TagRodActor>,
    CDofOffset const& dofOffset,
    CActorDofInfo const& actorDofInfo,
    CPolylineMesh const& mesh,
    CRodPose<TimeStep::Current>& currPose) {
  MOCHI_PROFILE_SCOPE();
  auto const refPose = reference.MiddleRows(dofOffset.poseOffset, actorDofInfo.poseSize);
  auto const refDisplacement = refPose.MiddleRows(0, actorDofInfo.dofsSize);
  auto const dofDelta = increment.MiddleRows(dofOffset.dofsOffset, actorDofInfo.dofsSize);

  // Reference axes are stored contiguously after displacement DoFs in the packed pose vector,
  // with the same memory layout as Real3. Unflatten directly to avoid copying.
  int const numElements = mesh.NumElements();
  int const axesOffset = actorDofInfo.dofsSize;
  auto const refAxes = Unflatten<Real3 const>(
      Span<real const>{&refPose[axesOffset], static_cast<size_t>(3 * numElements)});

  rod::ApplyLieDeltaToPose(
      mesh.nodes,
      refDisplacement,
      refAxes,
      dofDelta,
      currPose.value.displacements,
      MakeSpan(currPose.value.frameAxes));
}

void EntityIncrementStep(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRodActor>,
    CRodPose<TimeStep::Current>& currPose,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CVelocitySlice<real, TimeStep::Previous>& prevVel,
    CRodPose<TimeStep::Previous>& prevPose,
    CIntegrationRodPoses& intPoses) {
  // Recenter twist DoFs: zero the current twist and shift all previous-step twist values by the
  // same amount, preserving differences used by multi-step integrators (analogous to translational
  // recentering for soft actors).
  int const numDisplacementDofs = isize(currPose.value.displacements);
  for (int i = fem::kRodThetaDofOffset; i < numDisplacementDofs; i += fem::kNumRodFields) {
    real const theta = currPose.value.displacements[i];
    currPose.value.displacements[i] = 0_r;
    for (auto& prev : intPoses.prevSteps) {
      prev.value.displacements[i] -= theta;
    }
  }
  prevPose.value = currPose.value;
  prevVel.CopyFrom(currVel);
  currVel.value.SetZero();
}

void EntityReconstructPreviousStep(
    ecs::Included<TagRodActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CPolylineMesh const& mesh,
    CRodPose<TimeStep::Current> const& currPose,
    CVelocitySlice<real, TimeStep::Current> const& currVel,
    CIntegrationRodPoses const& intPoses,
    CIntegrationVelocitySlices<DisplacementLayer::Default> const& intVels,
    CRodPose<TimeStep::Previous>& outPrevPose,
    CVelocitySlice<real, TimeStep::Previous>& outPrevVel) {
  auto const method = simParams->integrationMethod;
  integration::ReconstructPreviousPoseFromHistoryOrExtrapolate(
      mesh.nodes, method, time.value, intPoses, currPose, currVel, outPrevPose);
  integration::ReconstructPreviousVelocityFromHistoryOrCopy(method, intVels, currVel, outPrevVel);
}

void RecenterSolutionUsingPivotNode(
    ecs::Included<TagRodActor>,
    CPolylineMesh const& mesh,
    CRecenteringParams const& params,
    CRecenteringPivotNode const& pivot,
    CRootTransform& root,
    CRodPose<TimeStep::Current>& currPose,
    CRodPose<TimeStep::Previous>& prevPose,
    CIntegrationRodPoses& intPoses,
    CBoundingVolume& bounds) {
  MOCHI_PROFILE_SCOPE();
  static_assert(fem::kNumRodFields == 4);
  Real4 const u = Unflatten<Real4 const>(currPose.value.displacements.GetConstSpan())[pivot.index];
  std::optional<Real3> const shift =
      deformable::TranslateRootForRecentering(params, Real3{u[0], u[1], u[2]}, root, bounds);
  if (!shift) {
    return;
  }

  TranslatePose(mesh.nodes, *shift, currPose.value);
  TranslatePose(mesh.nodes, *shift, prevPose.value);
  for (auto& prev : intPoses.prevSteps) {
    TranslatePose(mesh.nodes, *shift, prev.value);
  }
}

void EntityPreFirstStage(
    ecs::Included<TagRodActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CTimeIntegratorState const& intState,
    CPolylineMesh const& mesh,
    CVelocitySlice<real, TimeStep::Previous> const& prevVel,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CRodPose<TimeStep::Previous> const& prevPose,
    CIntegrationRodPoses& intPoses) {
  mochi::integration::ApplyTimeIntegrationStepStart(
      !preserveHistory, intState, intVels, prevVel, intVels.stepStart);
  mochi::integration::ApplyTimeIntegrationStepStart(
      MakeConstSpan(mesh.nodes),
      !preserveHistory,
      intState,
      intPoses,
      prevPose,
      intPoses.stepStart);
}

void EntityPreStage(
    ecs::Included<TagRodActor>,
    CTimeIntegratorState const& intState,
    CPolylineMesh const& mesh,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CVelocitySlice<real, TimeStep::StageStart>& stageStartVel,
    CIntegrationRodPoses& intPoses,
    CRodPose<TimeStep::StageStart>& stageStartPose) {
  MOCHI_PROFILE_SCOPE();
  mochi::integration::ApplyTimeIntegration<TimeTarget::StageStart>(
      intState, intVels, stageStartVel);
  mochi::integration::ApplyTimeIntegration<TimeTarget::StageStart>(
      MakeConstSpan(mesh.nodes), intState, intPoses, stageStartPose);
}

static void ResetRodMotion(
    CRodPose<TimeStep::Current>& pose,
    CVelocitySlice<real, TimeStep::Current>& velocity,
    CReferenceElementFrameAxes const& referenceAxes) {
  pose.value.displacements.SetZero();
  pose.value.frameAxes = referenceAxes.axes;
  velocity.value.SetZero();
}

void EntityPostStage(
    ecs::Included<TagRodActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CRodPose<TimeStep::StageStart> const& stageStartPose,
    CRodPose<TimeStep::Current>& currPose,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CIntegrationRodPoses& intPoses,
    CReferenceElementFrameAxes const& referenceAxes) {
  MOCHI_PROFILE_SCOPE();
  currVel.value = (currPose.value.displacements - stageStartPose.value.displacements) *
      (1_r / intState.dtStage);
  if (convergence.stageStatus == ConvergenceStatus::Diverged) {
    ResetRodMotion(currPose, currVel, referenceAxes);
  }
  intPoses.stages[intState.currentStage].value = currPose.value;
  intVels.stages[intState.currentStage].value = currVel.value;
}

void EntityPostLastStage(
    ecs::Included<TagRodActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CPolylineMesh const& mesh,
    CRodPose<TimeStep::Current>& currPose,
    CVelocitySlice<real, TimeStep::Current>& currVel,
    CIntegrationVelocitySlices<DisplacementLayer::Default>& intVels,
    CIntegrationRodPoses& intPoses,
    CReferenceElementFrameAxes const& referenceAxes,
    CRodPlasticState* plasticState) {
  if (plasticState) {
    // Recombining zeroed stages can reintroduce bend or twist from the step start. Don't
    // turn that motion into permanent deformation, even via a subsequent multistep solve.
    if (convergence.stepStatus == ConvergenceStatus::Diverged) {
      ResetRodMotion(currPose, currVel, referenceAxes);
      intPoses.prevSteps.clear();
      intVels.prevSteps.clear();
      plasticState->SetZero();
      return;
    }
    plasticState->hasPendingReturn = true;
  }
  mochi::integration::ApplyTimeIntegration<TimeTarget::StepEnd>(
      MakeConstSpan(mesh.nodes), intState, intPoses, currPose);
  mochi::integration::ApplyTimeIntegration<TimeTarget::StepEnd>(intState, intVels, currVel);
}

real GetActorMass(ecs::Registry const& reg, ecs::Entity actor) {
  MOCHI_ASSERT(ecs::Has<TagRodActor>(reg, actor), "Expected rod actor.");
  auto const& nodalMasses = ecs::Get<CNodalMasses const>(reg, actor);
  real totalMass = 0_r;
  for (auto const& m : nodalMasses.values) {
    totalMass += m;
  }
  return totalMass;
}

static void ValidatePoseSizes(
    CPolylineMesh const& mesh,
    int numDisplacements,
    int numElementFrameAxes,
    Error& error) {
  MOCHI_ERROR_IF(
      numDisplacements != kSpaceDim3 * isize(mesh.nodes),
      error,
      "Rod displacements must have 3 values per node.");
  MOCHI_ERROR_IF(
      numElementFrameAxes != kSpaceDim3 * mesh.NumElements(),
      error,
      "Rod element frame axes must have 3 values per element.");
}

void GetPose(
    ecs::Registry const& reg,
    ecs::Entity actor,
    Span<real> outDisplacements,
    Span<real> outElementFrameAxes,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ASSERT(ecs::Has<TagRodActor>(reg, actor), "Expected rod actor.");
  ValidatePoseSizes(
      ecs::Get<CPolylineMesh const>(reg, actor),
      isize(outDisplacements),
      isize(outElementFrameAxes),
      error);
  MOCHI_ERROR_RETURN(error);

  auto const& pose = ecs::Get<CRodPose<TimeStep::Current> const>(reg, actor).value;
  auto const displacements = Unflatten<Real4 const>(pose.displacements.GetConstSpan());
  auto const out = Unflatten<Real3>(outDisplacements);
  for (int i = 0; i < isize(out); ++i) {
    Real4 const& d = displacements[i];
    out[i] = Real3{d[0], d[1], d[2]};
  }
  std::ranges::copy(Flatten(MakeConstSpan(pose.frameAxes)), outElementFrameAxes.begin());
}

void SetPose(
    ecs::Registry& reg,
    ecs::Entity actor,
    Span<real const> displacements,
    Span<real const> elementFrameAxes,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ASSERT(ecs::Has<TagRodActor>(reg, actor), "Expected rod actor.");
  auto const& mesh = ecs::Get<CPolylineMesh const>(reg, actor);
  int const numNodes = isize(mesh.nodes);
  ValidatePoseSizes(mesh, isize(displacements), isize(elementFrameAxes), error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      IsFinite(displacements) && IsFinite(elementFrameAxes), error, "Rod pose must be finite.");
  MOCHI_ERROR_RETURN(error);

  auto const nodalDisplacements = Unflatten<Real3 const>(displacements);
  // Shape tolerances are advisory: captured simulation poses must remain restorable.
  if (IsLogChannelEnabled(LogChannel::Warning)) {
    auto const frameAxes = Unflatten<Real3 const>(elementFrameAxes);
    int const numElements = mesh.NumElements();
    auto const computeEdge = [&](int element) MOCHI_FORCE_INLINE_LAMBDA {
      Int2 const en = mesh.ElementNodes(element);
      return fem::ComputeRodElementEdge(
          mesh.nodes[en[0]],
          mesh.nodes[en[1]],
          nodalDisplacements[en[0]],
          nodalDisplacements[en[1]]);
    };
    // Check each element and the previous one relative to the node between them, because rounding
    // the positions would tilt the axes in the check.
    Error diagnostic;
    Real3 previousEdge = computeEdge(mesh.isClosedLoop ? numElements - 1 : 0);
    for (int e = 0; e < numElements; ++e) {
      Real3 const edge = computeEdge(e);
      std::array<Real3, 3> const nodes{-previousEdge, Real3{}, edge};
      model::ValidatePolylineGeometry(nodes, /*isClosedLoop=*/false, diagnostic);
      model::ValidatePolylineElementFrameAxes(
          frameAxes.subspan(e, 1),
          MakeConstSpan(nodes).subspan(1),
          /*isClosedLoop=*/false,
          diagnostic);
      previousEdge = edge;
    }
    if (!diagnostic.IsOK()) {
      MOCHI_LOG_WARNING(
          "SetRodPose: pose exceeds shape-creation tolerances (%s). Setting it as given.",
          diagnostic.GetDescription());
    }
  }
  auto const* state = ecs::TryGet<CRodPlasticState const>(reg, actor);
  if (state && state->hasPendingReturn) {
    ecs::InvokeOnEntity(&AdvanceRodPlasticity, reg, actor);
  }
  auto& pose = ecs::Get<CRodPose<TimeStep::Current>>(reg, actor).value;
  auto const poseDisplacements = Unflatten<Real4>(pose.displacements.GetSpan());
  for (int i = 0; i < numNodes; ++i) {
    Real3 const& d = nodalDisplacements[i];
    poseDisplacements[i] = Real4{d[0], d[1], d[2], 0_r};
  }
  std::ranges::copy(elementFrameAxes, Flatten(MakeSpan(pose.frameAxes)).begin());
}

void ComputeRodNodeCurvatureBinormals(
    Span<Real3 const> nodes,
    bool isClosedLoop,
    Span<Real3> outCurvatureBinormals) {
  int const numNodes = isize(nodes);
  MOCHI_ASSERT_VERBOSE(
      isize(outCurvatureBinormals) == numNodes,
      "outCurvatureBinormals must be sized to match nodes.");
  MOCHI_ASSERT_VERBOSE(
      numNodes >= (isClosedLoop ? 3 : 2),
      "Need at least 3 nodes for a closed-loop polyline, or 2 for an open polyline.");

  // Open: skip endpoints (no interior angle defined). Closed: visit every node with wraparound.
  int const firstNode = isClosedLoop ? 0 : 1;
  int const lastNode = isClosedLoop ? numNodes : numNodes - 1; // exclusive
  if (!isClosedLoop) {
    outCurvatureBinormals[0] = {};
    outCurvatureBinormals[numNodes - 1] = {};
  }
  for (int i = firstNode; i < lastNode; ++i) {
    int const iPrev = isClosedLoop ? ((i - 1 + numNodes) % numNodes) : (i - 1);
    int const iNext = isClosedLoop ? ((i + 1) % numNodes) : (i + 1);
    auto const e0 = Load<3, Vec4r>(nodes[i].data()) - Load<3, Vec4r>(nodes[iPrev].data());
    auto const e1 = Load<3, Vec4r>(nodes[iNext].data()) - Load<3, Vec4r>(nodes[i].data());
    real const L = 0.5_r * (Norm<3>(e0) + Norm<3>(e1));
    MOCHI_ASSERT_VERBOSE(L > 0_r, "Rod nodes must not be coincident (zero-length edges).");
    Vec4r const K = fem::IntegratedCurvatureBinormal(Normalize<3>(e0), Normalize<3>(e1)) / L;
    outCurvatureBinormals[i] = ToReal3(K);
  }
}

// Compute deformed triangular-surface node positions from a rod pose.
// Writes either every surface node or the requested node subset to outPositions (must be
// pre-sized). outputNodeIndices uses full-mesh node indices and preserves its input ordering.
//
// Implementation: two passes, with SIMD-friendly per-element transforms.
//   Pass 1 (per element, with periodic wrap): cache the per-element affine map
//     [scaledTDef | dDef | bDef | midDef] as the **transpose** of a 4x4 (VMatrix4x4r), with each
//     row holding one column of the affine. scaledTDef = (x1 - x0) / referenceLength is the
//     stretched unit tangent. Lane 3 of each stored row is intentionally unconstrained; it
//     would correspond to the affine's bottom row, which never reaches outPositions.
//   Pass 2 (per surface node × per weight): evaluate affine · [xi[0], xi[1], xi[2], 1] via
//     DotVecMat4x4 and accumulate the weighted contribution from each contributing element.
//     The meaningless homogeneous-output lane is discarded by Store<3>.
static void ComputeDeformedSurfaceNodePositions(
    TriangularMesh const& surfaceMesh,
    RodSurfaceEmbeddingData const& embedding,
    CPolylineMesh const& polylineMesh,
    RodPose const& rodPose,
    Span<real> outPositions) {
  int const numSurfaceNodes = surfaceMesh.GetNumNodes();
  int const K = embedding.weightsPerNode;
  int const numElements = polylineMesh.NumElements();
  auto const centerlineNodes = polylineMesh.nodes;
  auto const& displacements = rodPose.displacements;
  auto const& frameAxes = rodPose.frameAxes;

  MOCHI_ASSERT_VERBOSE(
      isize(outPositions) == kSpaceDim3 * numSurfaceNodes, "outPositions must be pre-sized");
  MOCHI_ASSERT_VERBOSE(
      isize(embedding.invReferenceLengths) == numElements,
      "invReferenceLengths size must match number of elements");

  // Pass 1: per-element affine transform stored as the transpose of a 4x4 (VMatrix4x4r).
  // Each VMatrix4x4r's rows are the four columns of the affine map
  // [scaledTDef | dDef | bDef | midDef]. The stack page is sized for ~64 elements; the
  // FiloAllocator transparently allocates additional heap pages on overflow.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 64 * sizeof(VMatrix4x4r));
  DynamicArray<VMatrix4x4r> elemTransforms(&allocator);
  elemTransforms.resize_noinit(numElements);
  for (int e = 0; e < numElements; ++e) {
    Int2 const en = polylineMesh.ElementNodes(e);
    auto const X0 = Load<3, Vec4r>(centerlineNodes[en[0]].data());
    auto const X1 = Load<3, Vec4r>(centerlineNodes[en[1]].data());
    auto const u0 = Load<Vec4r>(&displacements[fem::kNumRodFields * en[0]]);
    auto const u1 = Load<Vec4r>(&displacements[fem::kNumRodFields * en[1]]);
    Vec4r const tDef = fem::ComputeRodElementEdge(X0, X1, u0, u1);
    Vec4r const eHat = Normalize<3>(tDef);
    Vec4r const dDef = ToSimd(frameAxes[e], 0_r);
    Vec4r const bDef = Cross3(eHat, dDef);
    Vec4r const scaledTDef = embedding.invReferenceLengths[e] * tDef;
    Vec4r const midDef = (X0 + u0) + 0.5_r * tDef;
    elemTransforms[e] = VMatrix4x4r{scaledTDef, dDef, bDef, midDef};
  }

  // Pass 2: per-surface-node skinning. Evaluate affine · [xi, 1] via DotVecMat4x4 on the
  // transposed transform; lane 3 of the result is meaningless and discarded by Store<3>.
  for (int i = 0; i < numSurfaceNodes; ++i) {
    Vec4r xSurface{};
    for (int m = 0; m < K; ++m) {
      int const idx = i * K + m;
      int const elemIdx = embedding.elementIndices[idx];
      real const w = embedding.weights[idx];
      Real3 const xi = embedding.localCoordinates[idx];

      Vec4r const localHom{xi[0], xi[1], xi[2], 1_r};
      Vec4r const xElem = DotVecMat4x4(localHom, elemTransforms[elemIdx]);
      xSurface += w * xElem;
    }
    Store<3>(&outPositions[kSpaceDim3 * i], xSurface);
  }
}

template <TimeStep kStep>
void UpdateContactSkinNodes(
    ecs::Included<TagRodActor>,
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<kStep> const& rodPose,
    CDeformedContactSkinNodes& outNodes) {
  MOCHI_PROFILE_SCOPE();
  ComputeDeformedSurfaceNodePositions(
      *contactSkin.mesh,
      *rodEmbedding.data,
      polylineMesh,
      rodPose.value,
      MakeSpan(outNodes.positions));
}

template void UpdateContactSkinNodes<TimeStep::Current>(
    ecs::Included<TagRodActor>,
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CDeformedContactSkinNodes& outNodes);

template void UpdateContactSkinNodes<TimeStep::StageStart>(
    ecs::Included<TagRodActor>,
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::StageStart> const& rodPose,
    CDeformedContactSkinNodes& outNodes);

template <TimeStep kStep>
void UpdateSurfaceContactBounds(
    ecs::Included<TagRodActor>,
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CPolylineMesh const& polylineMesh,
    CRodPose<kStep> const& rodPose,
    CDeformedContactSkinNodes const& deformedNodes,
    CPointCloudColliderParams const* pointCloudColliderParams,
    CBoundingVolume& outBounds) {
  static_assert(kStep == TimeStep::Current || kStep == TimeStep::StageStart);
  MOCHI_PROFILE_SCOPE();

  auto const deformedNodesView = Unflatten<Real3 const>(MakeConstSpan(deformedNodes.positions));
  MOCHI_ASSERT_VERBOSE(
      !deformedNodesView.empty(), "TagUseDeformableContactSkin requires a non-empty contact skin.");

  Aabb bounds = CalcAabb(deformedNodesView);
  if (pointCloudColliderParams) {
    Aabb const pointCloudBounds = ExpandShape(
        CalcDeformedRodCenterlineAabb(polylineMesh.nodes, rodPose.value.displacements),
        pointCloudColliderParams->radius);
    bounds = GetAabb(bounds, pointCloudBounds);
  }
  outBounds.localShape = GetObb(bounds);
}

template void UpdateSurfaceContactBounds<TimeStep::Current>(
    ecs::Included<TagRodActor>,
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CDeformedContactSkinNodes const& deformedNodes,
    CPointCloudColliderParams const* pointCloudColliderParams,
    CBoundingVolume& outBounds);

template void UpdateSurfaceContactBounds<TimeStep::StageStart>(
    ecs::Included<TagRodActor>,
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::StageStart> const& rodPose,
    CDeformedContactSkinNodes const& deformedNodes,
    CPointCloudColliderParams const* pointCloudColliderParams,
    CBoundingVolume& outBounds);

// Compute max speed of skin vertices using finite-step twist velocities, not just instantaneous
// tangent velocities.
static real ComputeMaxSkinSpeed(
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    RodPose const& rodPose,
    ColumnVectorView<real const> dofVelocity,
    real timeStep) {
  static_assert(fem::kNumRodFields == 4);

  auto const& surfaceMesh = *contactSkin.mesh;
  auto const& embedding = *rodEmbedding.data;
  int const numSurfaceNodes = surfaceMesh.GetNumNodes();
  int const numElements = polylineMesh.NumElements();
  int const K = embedding.weightsPerNode;
  auto const centerlineNodes = polylineMesh.nodes;
  auto const& displacements = rodPose.displacements;
  auto const& frameAxes = rodPose.frameAxes;

  MOCHI_ASSERT_VERBOSE(
      dofVelocity.Rows() == fem::kNumRodFields * isize(centerlineNodes),
      "Rod velocity size must match the rod node count");
  MOCHI_ASSERT_VERBOSE(
      isize(embedding.invReferenceLengths) == numElements,
      "invReferenceLengths size must match number of elements");

  // Stack memory for 256 rod elements
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(VMatrix4x4r));
  DynamicArray<VMatrix4x4r> elemVelocityTransforms(&allocator);
  elemVelocityTransforms.resize_noinit(numElements);
  real const invTimeStep = timeStep != 0_r ? 1_r / timeStep : 0_r;
  for (int e = 0; e < numElements; ++e) {
    Int2 const en = polylineMesh.ElementNodes(e);
    int const node0Offset = fem::kNumRodFields * en[0];
    int const node1Offset = fem::kNumRodFields * en[1];
    Vec4r const edge = fem::ComputeRodElementEdge(
        Load<3, Vec4r>(centerlineNodes[en[0]].data()),
        Load<3, Vec4r>(centerlineNodes[en[1]].data()),
        Load<Vec4r>(&displacements[node0Offset]),
        Load<Vec4r>(&displacements[node1Offset]));
    Vec4r const frameAxis = ToSimd(frameAxes[e], 0_r);
    auto const differential = fem::ComputeRodElementFrameDifferential(edge, frameAxis);

    auto const velocity0 = Load<Vec4r>(&dofVelocity[node0Offset]);
    auto const velocity1 = Load<Vec4r>(&dofVelocity[node1Offset]);
    Vec4r const edgeVelocity = velocity1 - velocity0;
    real const twistVelocity = velocity0[fem::kRodThetaDofOffset];
    real finiteTwistRate = twistVelocity;
    real finiteTwistContractionRate = 0_r;
    if (timeStep != 0_r) {
      real const twistAngle = timeStep * twistVelocity;
      finiteTwistRate = Sin(twistAngle) * invTimeStep;
      finiteTwistContractionRate = -2_r * Sqr(Sin(0.5_r * twistAngle)) * invTimeStep;
    }
    Vec4r const frameAxisVelocity = DotMatVec3x3(differential.dFrameAxisDEdge, edgeVelocity) +
        finiteTwistRate * differential.binormal + finiteTwistContractionRate * frameAxis;
    Vec4r const binormalVelocity = DotMatVec3x3(differential.dBinormalDEdge, edgeVelocity) -
        finiteTwistRate * frameAxis + finiteTwistContractionRate * differential.binormal;
    Vec4r const scaledTangentVelocity = embedding.invReferenceLengths[e] * edgeVelocity;
    Vec4r const midpointVelocity = 0.5_r * (velocity0 + velocity1);
    elemVelocityTransforms[e] =
        VMatrix4x4r{scaledTangentVelocity, frameAxisVelocity, binormalVelocity, midpointVelocity};
  }

  real maxSpeedSqr = 0_r;
  for (int i = 0; i < numSurfaceNodes; ++i) {
    Vec4r surfaceVelocity{};
    for (int m = 0; m < K; ++m) {
      int const idx = i * K + m;
      int const elemIdx = embedding.elementIndices[idx];
      real const w = embedding.weights[idx];
      Real3 const xi = embedding.localCoordinates[idx];
      surfaceVelocity +=
          w * DotVecMat4x4(Vec4r{xi[0], xi[1], xi[2], 1_r}, elemVelocityTransforms[elemIdx]);
    }
    maxSpeedSqr = Max(maxSpeedSqr, NormSqr<3>(surfaceVelocity));
  }
  return Sqrt(maxSpeedSqr);
}

void UpdateMaxGeometrySpeed(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRodActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CVelocitySlice<real, TimeStep::Current> const& velocity,
    ecs::OptionalTag<TagUseDeformableContactSkin> usesContactSkin,
    CContactSkinMesh const* contactSkin,
    CRodContactSkinEmbedding const* rodEmbedding,
    CPointCloudColliderParams const* pointCloudColliderParams,
    CConservativeStepBounds& outStepBounds) {
  ColumnVectorView<real const> dofVelocity = velocity.value;

  // Centerline speed bounds, if there's no surface contact or there's a point-cloud collider.
  auto const centerlineMaxSpeed = (pointCloudColliderParams || !usesContactSkin)
      ? MaxPackedVector3Norm<fem::kNumRodFields>(dofVelocity.GetConstSpan())
      : 0_r;

  // Surface speed bounds.
  real skinMaxSpeed = 0_r;
  if (usesContactSkin) {
    MOCHI_ASSERT_VERBOSE(contactSkin && rodEmbedding, "Contact skin components are missing.");
    skinMaxSpeed = ComputeMaxSkinSpeed(
        *contactSkin,
        *rodEmbedding,
        polylineMesh,
        rodPose.value,
        dofVelocity,
        static_cast<real>(time->DeltaTime()));
  }
  outStepBounds.maxGeometrySpeed = Max(centerlineMaxSpeed, skinMaxSpeed);
}

} // namespace mochi::rod

RodSurfaceEmbeddingData mochi::ComputeRodSurfaceEmbedding(
    Span<Real3 const> nodes,
    Span<Real3 const> frameAxes,
    TriangularMesh const& surfaceMesh,
    SkinningData&& skinning,
    bool isClosedLoop) {
  int const weightsPerNode = skinning.weightsPerNode;
  int const numSurfaceNodes = surfaceMesh.GetNumNodes();
  int const numNodes = isize(nodes);
  int const numElements = isClosedLoop ? numNodes : numNodes - 1;
  MOCHI_ASSERT(
      isize(frameAxes) == numElements,
      "frameAxes must have one entry per polyline element (caller should generate if needed)");

  RodSurfaceEmbeddingData embedding;
  embedding.weightsPerNode = weightsPerNode;
  embedding.elementIndices = std::move(skinning.indices);
  embedding.weights = std::move(skinning.weights);
  embedding.localCoordinates.resize(numSurfaceNodes * weightsPerNode);

  // Precompute reciprocal reference lengths once per element, so the per-(surface node, element)
  // ξ solve below builds a unit-reference-tangent basis that is well conditioned independent of
  // edge length.
  embedding.invReferenceLengths.resize_noinit(numElements);
  for (int e = 0; e < numElements; ++e) {
    real const referenceLength = Norm(nodes[(e + 1) % numNodes] - nodes[e]);
    MOCHI_ASSERT_VERBOSE(referenceLength > 0_r, "Rod element has zero reference length");
    embedding.invReferenceLengths[e] = 1_r / referenceLength;
  }

  auto const surfaceCoordinates = surfaceMesh.GetNodeCoordinates();
  for (int i = 0; i < numSurfaceNodes; ++i) {
    for (int m = 0; m < weightsPerNode; ++m) {
      int const idx = i * weightsPerNode + m;
      int const elemIdx = embedding.elementIndices[idx];
      MOCHI_ASSERT_VERBOSE(elemIdx >= 0 && elemIdx < numElements);

      Int2 const en = {elemIdx, (elemIdx + 1) % numNodes};
      Real3 const x0 = nodes[en[0]];
      Real3 const x1 = nodes[en[1]];
      Real3 const mid = 0.5_r * (x0 + x1);
      // Use a *unit* reference tangent so xi[0] is in arc-length units. This makes the local solve
      // independent of the element edge length and keeps the runtime skinning frame well
      // conditioned under stretch (cf. xi[0] is rescaled by invReferenceLengths at runtime).
      Real3 const unitReferenceT = embedding.invReferenceLengths[elemIdx] * (x1 - x0);
      Real3 const d = frameAxes[elemIdx];
      Real3 const b = Cross(unitReferenceT, d);

      Real3 const rhs = surfaceCoordinates[i] - mid;
      // Solve [unitReferenceT | d | b] * xi = rhs. Since (unitReferenceT, d, b) form an
      // orthonormal basis, the matrix is a rotation and its inverse equals its transpose.
      Real3 const xi = DotMatVec(Matrix3x3r{unitReferenceT, d, b}, rhs);
      embedding.localCoordinates[idx] = xi;
    }
  }
  return embedding;
}

// Compute deformed node positions and (optionally) normals of an auxiliary (visual or contact skin)
// mesh embedded in a rod.
static void UpdateAuxiliaryMeshNodePositionsAndNormals(
    TriangularMesh const& mesh,
    RodSurfaceEmbeddingData const& embedding,
    CPolylineMesh const& polylineMesh,
    RodPose const& rodPose,
    DynamicArray<real>& outPositions,
    DynamicArray<real>* outNormals) {
  MOCHI_PROFILE_SCOPE();

  outPositions.resize(static_cast<size_t>(kSpaceDim3) * mesh.GetNumNodes());
  rod::ComputeDeformedSurfaceNodePositions(
      mesh, embedding, polylineMesh, rodPose, MakeSpan(outPositions));

  if (outNormals) {
    UpdateAuxiliaryMeshNodeNormals(false, mesh, MakeConstSpan(outPositions), *outNormals);
  }
}

void mochi::rod::UpdateQueryVisualNodePositionsAndNormals(
    CVisualMesh const& visualMesh,
    CRodVisualMeshEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CQueryVisualNodePositions& outVisPosQuery,
    CQueryVisualNodeNormals* outVisNormQuery) {
  UpdateAuxiliaryMeshNodePositionsAndNormals(
      *visualMesh.mesh,
      *rodEmbedding.data,
      polylineMesh,
      rodPose.value,
      outVisPosQuery.nodePositions,
      outVisNormQuery ? &outVisNormQuery->nodeNormals : nullptr);
}

void mochi::rod::UpdateQueryContactSkinNodePositionsAndNormals(
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CQueryContactSkinNodePositions& outPosQuery,
    CQueryContactSkinNodeNormals* outNormQuery) {
  UpdateAuxiliaryMeshNodePositionsAndNormals(
      *contactSkin.mesh,
      *rodEmbedding.data,
      polylineMesh,
      rodPose.value,
      outPosQuery.nodePositions,
      outNormQuery ? &outNormQuery->nodeNormals : nullptr);
}

// Returns whether sorted, unique DoFs form whole node blocks: kNumRodFields consecutive DoFs
// starting at a multiple of kNumRodFields.
[[maybe_unused]] static bool IsWholeNodeBlocks(Span<int const> dofs) {
  if (isize(dofs) % fem::kNumRodFields != 0) {
    return false;
  }
  for (int b = 0; b < isize(dofs); b += fem::kNumRodFields) {
    if (dofs[b] % fem::kNumRodFields != 0 ||
        dofs[b + fem::kNumRodFields - 1] != dofs[b] + fem::kNumRodFields - 1) {
      return false;
    }
  }
  return true;
}

void mochi::rod::InitializeContactSkinningJacobian(
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CContactSkinningData& outSkinning) {
  auto const& embData = *rodEmbedding.data;
  int const numContactSkinNodes = contactSkin.mesh->GetNumNodes();
  int const K = embData.weightsPerNode;
  int const numNodes = isize(polylineMesh.nodes);
  int const numDofs = numNodes * fem::kNumRodFields;

  // Collect unique, sorted DOF indices per contact-skin node, deduplicating overlapping elements.
  DynamicArray<DynamicArray<int>> dofIndicesPerNode(numContactSkinNodes);

  int const numRows = numContactSkinNodes;
  DynamicArray<int> rowPtrs;
  rowPtrs.resize_noinit(numRows + 1);
  rowPtrs[0] = 0;

  for (int i = 0; i < numContactSkinNodes; ++i) {
    auto& nodeDofs = dofIndicesPerNode[i];
    nodeDofs.reserve(K * 2 * fem::kNumRodFields);

    for (int m = 0; m < K; ++m) {
      int const idx = i * K + m;
      if (embData.weights[idx] == 0_r) {
        continue; // A slot without weight can name any element.
      }
      int const elemIdx = embData.elementIndices[idx];

      Int2 const en = polylineMesh.ElementNodes(elemIdx);
      int const node0Start = en[0] * fem::kNumRodFields;
      int const node1Start = en[1] * fem::kNumRodFields;

      // The 4 DoFs of a rod node are always pushed together, so checking only the first
      // suffices to dedup the whole block.
      for (int nodeStart : {node0Start, node1Start}) {
        if (!Contains(nodeDofs, nodeStart)) {
          for (int d = 0; d < fem::kNumRodFields; ++d) {
            nodeDofs.push_back(nodeStart + d);
          }
        }
      }
    }

    std::ranges::sort(nodeDofs);
    MOCHI_ASSERT_VERBOSE(
        IsWholeNodeBlocks(MakeConstSpan(nodeDofs)),
        "ResolveContactSkinningJacobian steps over whole node blocks");
    rowPtrs[i + 1] = rowPtrs[i] + isize(nodeDofs);
  }

  int const totalNnz = rowPtrs[numRows];
  DynamicArray<int> colIndices(totalNnz);
  for (int i = 0; i < numContactSkinNodes; ++i) {
    auto const& nodeDofs = dofIndicesPerNode[i];
    std::copy_n(nodeDofs.data(), isize(nodeDofs), &colIndices[rowPtrs[i]]);
  }

  DynamicArray<Real3> values(totalNnz, Real3{});
  outSkinning.jacobian =
      SparseMatrix<Real3>(numDofs, std::move(rowPtrs), std::move(colIndices), std::move(values));
}

void mochi::rod::ResolveContactSkinningJacobian(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CContactSkinMesh const& contactSkin,
    CRodContactSkinEmbedding const& rodEmbedding,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& rodPose,
    CContactSkinningData& outSkinning) {
  MOCHI_PROFILE_SCOPE();

  auto const& embData = *rodEmbedding.data;
  int const numContactSkinNodes = contactSkin.mesh->GetNumNodes();
  int const K = embData.weightsPerNode;
  int const numElements = polylineMesh.NumElements();
  auto const centerlineNodes = polylineMesh.nodes;
  auto const& displacements = rodPose.value.displacements;
  auto const& frameAxes = rodPose.value.frameAxes;

  // Stack memory for 256 rod elements
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(fem::RodElementFrameDifferential));
  DynamicArray<fem::RodElementFrameDifferential> elementDifferentials(&allocator);
  elementDifferentials.reserve(numElements);
  for (int e = 0; e < numElements; ++e) {
    Int2 const en = polylineMesh.ElementNodes(e);
    int const node0Start = en[0] * fem::kNumRodFields;
    int const node1Start = en[1] * fem::kNumRodFields;
    Vec4r const edge = fem::ComputeRodElementEdge(
        Load<3, Vec4r>(centerlineNodes[en[0]].data()),
        Load<3, Vec4r>(centerlineNodes[en[1]].data()),
        Load<Vec4r>(&displacements[node0Start]),
        Load<Vec4r>(&displacements[node1Start]));
    elementDifferentials.emplace_back(
        fem::ComputeRodElementFrameDifferential(edge, ToSimd(frameAxes[e], 0_r)));
  }

  auto& jac = outSkinning.jacobian;

  auto const resolve = [&]<bool kSingleInfluence>() MOCHI_FORCE_INLINE_LAMBDA {
    int const numInfluences = kSingleInfluence ? 1 : K;
    for (int i = 0; i < numContactSkinNodes; ++i) {
      auto const colIndices = jac.Indices(i);
      auto values = jac.Values(i);

      for (int m = 0; m < numInfluences; ++m) {
        int const idx = i * numInfluences + m;
        int const elemIdx = embData.elementIndices[idx];
        real const w = embData.weights[idx];
        if (!kSingleInfluence && w == 0_r) {
          continue; // Its element may not be in the sparsity pattern. Single weights are one.
        }
        Real3 const xi = embData.localCoordinates[idx];

        Int2 const en = polylineMesh.ElementNodes(elemIdx);
        int const node0Start = en[0] * fem::kNumRodFields;

        NdArray<real, 3, 8> elemJac;
        fem::ComputeEmbeddedPointElementJacobian(
            xi, embData.invReferenceLengths[elemIdx], elementDifferentials[elemIdx], elemJac);

        if constexpr (kSingleInfluence) {
          // The two endpoint blocks fill the row, in reverse order at the closed-loop seam.
          static_assert(Vec4r::kSize == fem::kNumRodFields);
          MOCHI_ASSERT_VERBOSE(isize(values) == 2 * fem::kNumRodFields);

          auto const storeNode = [&](int localCol, int elemCol) MOCHI_FORCE_INLINE_LAMBDA {
            StoreTransposed(
                &values[localCol][0],
                w * Load<Vec4r>(&elemJac[0][elemCol]),
                w * Load<Vec4r>(&elemJac[1][elemCol]),
                w * Load<Vec4r>(&elemJac[2][elemCol]));
          };

          int const localCol0 = elemIdx + 1 == isize(centerlineNodes) ? fem::kNumRodFields : 0;
          int const localCol1 = fem::kNumRodFields - localCol0;
          MOCHI_ASSERT_VERBOSE(colIndices[localCol0] == node0Start);
          MOCHI_ASSERT_VERBOSE(colIndices[localCol1] == en[1] * fem::kNumRodFields);

          storeNode(localCol0, /*elemCol=*/0);
          storeNode(localCol1, fem::kNumRodFields);
          continue;
        }

        // Rows hold whole node blocks of the elements with weight (asserted at setup), so only node
        // starts are compared.
        int localCol0 = 0;
        while (colIndices[localCol0] != node0Start) {
          localCol0 += fem::kNumRodFields;
          MOCHI_ASSERT_VERBOSE(localCol0 < isize(colIndices), "node0Start not in sparsity pattern");
        }
        // Second node of rod element may wrap around to zero for closed-loop rod.
        int const localCol1 = (localCol0 + fem::kNumRodFields) % isize(colIndices);
        MOCHI_ASSERT_VERBOSE(
            colIndices[localCol1] == en[1] * fem::kNumRodFields,
            "node1Start DOF must be present (possibly wrapped) in sparsity pattern");

        for (int d = 0; d < fem::kNumRodFields; ++d) {
          for (int r = 0; r < 3; ++r) {
            values[localCol0 + d][r] += w * elemJac[r][d];
            values[localCol1 + d][r] += w * elemJac[r][fem::kNumRodFields + d];
          }
        }
      }
    }
  };

  if (K == 1) {
    resolve.template operator()</*kSingleInfluence*/ true>();
  } else {
    jac.SetZero();
    resolve.template operator()</*kSingleInfluence*/ false>();
  }
}

ModelData mochi::experimental::GenerateTubularRodModelData(
    Span<Real3 const> nodes,
    Span<Real3 const> elementFrameAxes,
    real radius,
    int numCrossSectionSegments,
    bool isClosedLoop,
    Error& error) {
  model::ValidateTubularSkinMeshParameters(
      nodes, isClosedLoop, radius, numCrossSectionSegments, error);
  MOCHI_ERROR_RETURN(error, {});
  // Validate caller-supplied frame axes (if any). Empty means auto-generate via Bishop frame.
  if (!elementFrameAxes.empty()) {
    model::ValidatePolylineElementFrameAxes(elementFrameAxes, nodes, isClosedLoop, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  DynamicArray<Real3> bishopAxes;
  if (elementFrameAxes.empty()) {
    bishopAxes = model::GenerateDiscreteBishopFrame(nodes, isClosedLoop);
  }
  Span<Real3 const> const frameAxes =
      elementFrameAxes.empty() ? MakeConstSpan(bishopAxes) : elementFrameAxes;
  MeshData contactSkin = model::GenerateTubularSkinMesh(
      nodes, frameAxes, isClosedLoop, radius, numCrossSectionSegments);

  ModelData model;
  model.mesh.emplace(MeshData{});
  model.mesh->nodesPerElement = 2;
  model.mesh->coordinates = Flatten(nodes);
  // Emit explicit sequential connectivity to make the topology self-describing through the public
  // API (a closed loop needs it for its wrap-around segment).
  model.mesh->connectivity = MakeSequentialPolylineConnectivity(isize(nodes), isClosedLoop);
  model.elementFrameAxes = Flatten(frameAxes);
  model.contactSkinMesh = std::move(contactSkin);
  mochi::model::Validate(model, error);
  MOCHI_ERROR_RETURN(error, {});
  return model;
}

// Largest cyclic distance along the rod, in nodes, between the nodes of one contact-skin element.
[[nodiscard]] static int MaxElementNodeSpan(
    ContactSkinElementColumns const& columns,
    int numNodes) {
  int constexpr kNumDofs = fem::kNumRodFields; // Per node.
  int maxSpan = 0;
  for (int e = 0; e < columns.NumElements(); ++e) {
    // The shortest stretch of the rod with all the nodes leaves out the largest gap between them,
    // which may be the one between the last and the first node.
    auto const dofs = columns.ElementDofIndices(e);
    MOCHI_ASSERT_VERBOSE(IsWholeNodeBlocks(dofs));
    int maxGap = dofs.front() / kNumDofs + numNodes - dofs.back() / kNumDofs;
    for (int i = kNumDofs; i < isize(dofs); i += kNumDofs) {
      maxGap = Max(maxGap, (dofs[i] - dofs[i - kNumDofs]) / kNumDofs);
    }
    maxSpan = Max(maxSpan, numNodes - maxGap);
  }
  return maxSpan;
}

// Root mean square distance of the skin's vertices from the lines through the elements that they
// follow, weighted by the absolute skinning weights.
[[nodiscard]] static real RmsSkinRadius(RodSurfaceEmbeddingData const& embedding) {
  real weightedRadiusSqr = 0_r;
  real totalWeight = 0_r;
  for (int i = 0; i < isize(embedding.weights); ++i) {
    real const weight = Abs(embedding.weights[i]); // Weights can be negative.
    Real3 const xi = embedding.localCoordinates[i]; // Along the tangent and two normals.
    weightedRadiusSqr += weight * (Sqr(xi[1]) + Sqr(xi[2]));
    totalWeight += weight;
  }
  return Sqrt(weightedRadiusSqr / totalWeight);
}

static void EmplaceRodActorContact(
    ecs::Registry& reg,
    ecs::Entity e,
    RodActorParams const& params,
    PolylineShape const& shape,
    CFemSegmentDiscretization const& segmentDisc,
    Error& error) {
  Obb const meshObb = CalcObb(MakeConstSpan(shape.GetNodes()));
  reg.emplace<CBoundingVolume>(e, meshObb);

  ColliderType const colliderType = rod::ResolveColliderType(params.colliderType);

  auto& collider = reg.emplace<CColliderInfo>(e);
  collider.type = colliderType;

  reg.emplace<CContactParams>(e, params.contact);

  // Components to detect and compute contact against other actors
  deformable::EmplaceContactComponents(reg, e, /*numContactPartitions*/ 1);
  reg.emplace<CDeformableAsyncContactResponses>(e);

  reg.emplace<CActorAsyncContactSemaphore>(e);

  // Conservative bounds used for island formation.
  reg.emplace<CConservativeStepBounds>(e);

  if (colliderType == ColliderType::None) {
    return;
  }

  MOCHI_ERROR_IF_NOT(
      colliderType == ColliderType::PointCloud,
      error,
      "Collider type not supported for rod actors.");
  MOCHI_ERROR_RETURN(error);

  reg.emplace<TagUsePointCloudContact>(e);
  reg.emplace<CCollJacs<CollRole::Collider>>(e);

  ValidatePointCloudColliderParams(params.pointCloudCollider, params.contact, error);
  MOCHI_ERROR_RETURN(error);
  auto& pcComponent = reg.emplace<CPointCloudColliderParams>(e, params.pointCloudCollider);
  pcComponent.integralDim = 1;

  // Create collider point cloud discretization from the segment element type.
  auto const& nodes = shape.GetNodes();
  CColliderPointCloudDiscretization colliderDisc = [&]() -> CColliderPointCloudDiscretization {
    if (!params.pointCloudCollider.colliderSegmentElementType.has_value()) {
      // Nodal collider: one point per node, weighted by lumped segment lengths assembled from the
      // contact discretization (mirroring the shell pattern with InitializeNodalWeights).
      int const numNodes = isize(nodes);
      DynamicArray<real> nodalWeights;
      segmentDisc.Visit(
          [&](auto const& disc) { nodalWeights = InitializeNodalWeights(disc, numNodes); });
      NodalColliderDiscretization nodalDisc;
      nodalDisc.femElements.reserve(numNodes);
      for (int i = 0; i < numNodes; ++i) {
        nodalDisc.femElements.emplace_back(i, MakeConstSpan(nodes), nodalWeights[i]);
      }
      return CColliderPointCloudDiscretization(std::move(nodalDisc), fem::kNumRodFields);
    }
    return CColliderPointCloudDiscretization(
        CFemSegmentDiscretization::Create(
            *params.pointCloudCollider.colliderSegmentElementType, shape),
        fem::kNumRodFields);
  }();
  auto& colliderDiscRef =
      reg.emplace<CColliderPointCloudDiscretization>(e, std::move(colliderDisc));

  reg.emplace<CSpatialHashTable>(
      e,
      CreateSpatialHashTable(
          params.pointCloudCollider,
          colliderDiscRef,
          params.contact.GetPenaltyThresholdDist(true)));

  if (params.pointCloudCollider.selfContact) {
    reg.emplace<CPointCloudSelfContactReferencePositions>(
        e,
        params.useContactSkin
            ? CreatePointCloudSelfContactReferencePositions(
                  colliderDiscRef, ecs::Get<CFemSurfaceDiscretization const>(reg, e))
            : CreatePointCloudSelfContactReferencePositions(colliderDiscRef, segmentDisc));
  }
}

static bool IsValidPostYieldStiffnessFraction(real fraction) {
  return IsFinite(fraction) && fraction >= 0_r && fraction < 1_r;
}

void mochi::InitRodActor(
    ecs::Registry& reg,
    ecs::Entity e,
    RodActorParams const& params,
    std::shared_ptr<PolylineShape const> shapePtr,
    Error& error) {
  // Validate material parameters for actor creation
  // (Geometry validation is done in model::Validate)
  MOCHI_ERROR_IF(
      !IsFinite(params.material.axialStiffness) || params.material.axialStiffness <= 0_r,
      error,
      "Axial stiffness must be positive and finite.");
  // Deliberately allow zero torsional or flexural stiffnesses, to turn off torsion and/or bending
  // in cable-like rods.
  MOCHI_ERROR_IF(
      !IsFinite(params.material.torsionalStiffness) || params.material.torsionalStiffness < 0_r,
      error,
      "Torsional stiffness must be non-negative and finite.");
  for (auto const& flexuralStiffnessComponent : params.material.flexuralStiffness) {
    MOCHI_ERROR_IF(
        !IsFinite(flexuralStiffnessComponent) || flexuralStiffnessComponent < 0_r,
        error,
        "Flexural stiffness components must be non-negative and finite.");
  }
  MOCHI_ERROR_IF(
      !IsFinite(params.material.linearDensity) || params.material.linearDensity <= 0_r,
      error,
      "Linear density must be positive and finite.");
  MOCHI_ERROR_IF(
      !IsFinite(params.material.linearRotationalInertia) ||
          params.material.linearRotationalInertia <= 0_r,
      error,
      "Linear rotational inertia must be positive and finite.");
  MOCHI_ERROR_IF(
      !IsFinite(params.material.massDampingCoefficient) ||
          params.material.massDampingCoefficient < 0_r,
      error,
      "Mass damping coefficient must be non-negative and finite.");
  MOCHI_ERROR_IF(
      !IsFinite(params.material.stiffnessDampingCoefficient) ||
          params.material.stiffnessDampingCoefficient < 0_r,
      error,
      "Stiffness damping coefficient must be non-negative and finite.");
  MOCHI_ERROR_IF(
      !IsFinite(params.material.axialCollapseBarrierScale) ||
          params.material.axialCollapseBarrierScale < 0_r,
      error,
      "Axial collapse barrier scale must be non-negative and finite.");
  if (auto const yieldEnergyDensity = params.material.bendingYieldEnergyDensity) {
    MOCHI_ERROR_IF(
        !IsFinite(*yieldEnergyDensity) || *yieldEnergyDensity <= 0_r,
        error,
        "Bending yield energy density must be positive and finite if set.");
    MOCHI_ERROR_IF(
        !(Min(params.material.flexuralStiffness) > 0_r),
        error,
        "Bending plasticity requires positive flexural stiffness components.");
  }
  MOCHI_ERROR_IF_NOT(
      IsValidPostYieldStiffnessFraction(params.material.bendingPostYieldStiffnessFraction),
      error,
      "Bending post-yield stiffness fraction must be in [0, 1).");
  if (auto const yieldEnergyDensity = params.material.torsionYieldEnergyDensity) {
    MOCHI_ERROR_IF(
        !IsFinite(*yieldEnergyDensity) || *yieldEnergyDensity <= 0_r,
        error,
        "Torsion yield energy density must be positive and finite if set.");
    MOCHI_ERROR_IF(
        !(params.material.torsionalStiffness > 0_r),
        error,
        "Torsion plasticity requires a positive torsional stiffness.");
  }
  MOCHI_ERROR_IF_NOT(
      IsValidPostYieldStiffnessFraction(params.material.torsionPostYieldStiffnessFraction),
      error,
      "Torsion post-yield stiffness fraction must be in [0, 1).");
  ValidateContactParams(params.contact, error);
  MOCHI_ERROR_RETURN(error);

  auto const& visualMesh = shapePtr->GetVisualMesh();
  auto const& visualEmbedding = shapePtr->GetRodVisualEmbedding();
  bool const hasUsableVisualMesh = visualMesh && visualEmbedding;
  auto const& shapeContactSkinMesh = shapePtr->GetContactSkin();
  MOCHI_ERROR_IF(
      params.useContactSkin && !shapeContactSkinMesh,
      error,
      "useContactSkin requires a rod shape with a contact skin.");
  MOCHI_ERROR_RETURN(error);

  // Get nodes and element frame axes from the shape
  DynamicArray<Real3> const& elementFrameAxes = shapePtr->GetElementFrameAxes();

  // Identification
  reg.emplace<TagRodActor>(e);
  reg.emplace<TagDeformableActor>(e);
  reg.emplace<CActorInfo>(e, std::string(params.name), ActorType::Rod);
  reg.emplace<CDofOffset>(e);

  EmplaceContactLayer(reg, e, params.layer);

  reg.emplace<CRootTransform>(e, params.worldFromLocal);
  reg.emplace<CTimeIntegratorState>(e);
  reg.emplace<CConvergenceStatus>(e);
  reg.emplace<CRecenteringParams>(e);
  reg.emplace<CRecenteringPivotNode>(
      e, deformable::FindRecenteringPivotNode(MakeConstSpan(shapePtr->GetNodes())));

  // Mesh geometry (const span of shape's nodes)
  bool const isClosedLoop = shapePtr->IsClosedLoop();
  auto const& mesh = reg.emplace<CPolylineMesh>(
      e, MakeConstSpan(shapePtr->GetNodes()), shapePtr->GetFlatConnectivity(), isClosedLoop);
  reg.emplace<CReferenceElementFrameAxes>(e, MakeConstSpan(shapePtr->GetElementFrameAxes()));

  // Store the shape
  reg.emplace<CShape>(e, shapePtr);

  // The contact skin is exposed independently of which geometry is selected for contact.
  if (shapeContactSkinMesh) {
    reg.emplace<CContactSkinMesh>(e, shapeContactSkinMesh);
    reg.emplace<CRodContactSkinEmbedding>(e, shapePtr->GetRodContactSkinEmbedding());
  }

  // Set up DoF information
  // Each node has 4 DoFs: 3 displacement + 1 twist
  int const numNodes = isize(mesh.nodes);
  int const numElements = mesh.NumElements();
  int constexpr kNumDofsPerNode = fem::kNumRodFields;
  int const totalDofs = numNodes * kNumDofsPerNode;

  CActorDofInfo& dofInfo = reg.emplace<CActorDofInfo>(e);
  // Pose layout: [displacement_twist (numNodes*4) | axes (numElements*3)]
  dofInfo.poseSize = totalDofs + numElements * 3;
  dofInfo.dofsSize = totalDofs;

  // Rod pose components — single source of truth for displacements + frame axes
  auto& rodPoseCurr = reg.emplace<CRodPose<TimeStep::Current>>(e, numNodes, mesh.isClosedLoop);
  auto& rodPoseStageStart =
      reg.emplace<CRodPose<TimeStep::StageStart>>(e, numNodes, mesh.isClosedLoop);
  auto& rodPosePrev = reg.emplace<CRodPose<TimeStep::Previous>>(e, numNodes, mesh.isClosedLoop);

  // Rod pose integration (displacement-twist + frame axes, tracked across time levels)
  reg.emplace<CIntegrationRodPoses>(e, numNodes, mesh.isClosedLoop);

  // Initialize frame axes for all time steps from the shape
  rodPoseCurr.value.frameAxes = elementFrameAxes;
  rodPoseStageStart.value.frameAxes = elementFrameAxes;
  rodPosePrev.value.frameAxes = elementFrameAxes;

  // Velocity slices
  reg.emplace<CVelocitySlice<real, TimeStep::Current>>(e, totalDofs);
  reg.emplace<CVelocitySlice<real, TimeStep::Previous>>(e, totalDofs);
  reg.emplace<CVelocitySlice<real, TimeStep::StageStart>>(e, totalDofs);
  reg.emplace<CIntegrationVelocitySlices<DisplacementLayer::Default>>(e, totalDofs);

  // Set displacement references to point into rod pose data
  reg.emplace<CFinalDisplacementRef<TimeStep::Current>>(e, rodPoseCurr.value.displacements);
  reg.emplace<CFinalDisplacementRef<TimeStep::StageStart>>(
      e, rodPoseStageStart.value.displacements);

  // External forces
  reg.emplace<CExternalForces>(e);

  // Rod body assembly uses an up-to-3-node stencil. Open-rod boundary stencils can be shorter, so
  // L2G stores raw connectivity plus stencil positions and then pads to fem::kNumRodStencilNodes *
  // kNumDofsPerNode DoFs for FEM assembly.
  CLocal2GlobalMap* l2g = &reg.emplace<CLocal2GlobalMap>(e);
  auto const connectivityAndStencil =
      GenerateRodConnectivityAndStencil(isize(mesh.nodes), mesh.isClosedLoop);
  auto const& connectivity = connectivityAndStencil.first;
  auto const& stencilGraph = connectivityAndStencil.second;
  l2g->InitializeFromElementNodeConnectivity(connectivity, kNumDofsPerNode);
  l2g->InitializeStencilIndices(stencilGraph);
  l2g->InitializePaddedIndices(fem::kNumRodStencilNodes * kNumDofsPerNode);

  auto& referenceBendTwist = reg.emplace<CRodReferenceBendTwist>(e).values;
  referenceBendTwist.reserve(numNodes);
  for (int i = 0; i < numNodes; ++i) {
    referenceBendTwist.push_back(
        fem::ComputeRodReferenceBendTwist(
            mesh.nodes, MakeConstSpan(elementFrameAxes), i, l2g->GetPaddedGlobalIndices()));
  }

  // Nodal based structure for FEM assembly. Uses padded stencil connectivity so every element
  // exposes fem::kNumRodStencilNodes nodes to the FEM assembler, while sparse indices are computed
  // from the original (unpadded) N-to-N graph to preserve the correct DResidual sparsity pattern.
  auto const& nbs = reg.emplace<CNodalBasedStructure>(
      e, BuildPaddedNodalBasedStructure<fem::kNumRodStencilNodes>(connectivity, stencilGraph));

  // Actor SNLE data
  auto const& actorSnle = reg.emplace<CActorSnle>(
      e,
      BlockSparseMatrix<real, kNumDofsPerNode>(numNodes, nbs.GetNToN()),
      // O(n), and exact unless contact couples more distant nodes: otherwise, each node is only
      // coupled to the two before and after it, cyclically in closed rods.
      PreconditionerType::IC0);

  // For open rods, the last twist DoF is artificial padding for the block structure, so it is
  // permanently fixed to zero. For closed-loop rods, all twist DoFs are physical.
  auto& dirichletBC = reg.emplace<CDirichletBC<real>>(e);
  if (!mesh.isClosedLoop) {
    int const paddingDofIndex = totalDofs - 1;
    dirichletBC.dofIndices.push_back(paddingDofIndex);
    dirichletBC.poseIndices.push_back(paddingDofIndex);
    dirichletBC.poseValues.push_back(0_r);
    AppendColValueIndexCache(
        AsConstView(actorSnle.fullDResidual),
        MakeSingletonConstSpan(paddingDofIndex),
        dirichletBC.colValueIndices);
  }

  // Non-linear solver convergence weights (lazily initialized).
  reg.emplace<CActorConvergenceWeights>(e);

  auto& exportParams = reg.emplace<CRodExportParams>(e);
  exportParams.contactElementType = params.contactElementType;
  exportParams.contactSkinElementType = params.contactSkinElementType;

  // FEM discretization for contact
  auto segmentDisc = CFemSegmentDiscretization::Create(params.contactElementType, *shapePtr);

  auto& compensationParams =
      reg.emplace<CActorPreconditionerParams>(e).addNearbyAbsToDiagonalParams;
  int contactNodeSpan = 1; // Two consecutive nodes.
  if (params.useContactSkin) {
    auto const& surfaceDisc = reg.emplace<CFemSurfaceDiscretization>(
        e, CFemSurfaceDiscretization::Create(params.contactSkinElementType, *shapeContactSkinMesh));

    auto& skinningData = reg.emplace<CContactSkinningData>(e);
    rod::InitializeContactSkinningJacobian(
        ecs::Get<CContactSkinMesh const>(reg, e),
        ecs::Get<CRodContactSkinEmbedding const>(reg, e),
        mesh,
        skinningData);
    InitializeContactSkinElementColumns(
        surfaceDisc, AsConstView(skinningData.jacobian), skinningData.elementColumns);
    contactNodeSpan = MaxElementNodeSpan(skinningData.elementColumns, numNodes);
    // Zero for a skin on the centerline, which doesn't move with the twist.
    if (real const skinRadius = RmsSkinRadius(*shapePtr->GetRodContactSkinEmbedding());
        skinRadius > 0_r) {
      compensationParams.dofScales[fem::kRodThetaDofOffset] = skinRadius;
    }
    reg.emplace<TagUseDeformableContactSkin>(e);
    reg.emplace<CSkinnedContactSnle>(e);
    reg.emplace<TagSkinnedContact>(e);

    auto& deformedNodes = reg.emplace<CDeformedContactSkinNodes>(e);
    deformedNodes.positions.resize(
        static_cast<size_t>(kSpaceDim3) * shapeContactSkinMesh->GetNumNodes());
  }

  // Self-contact couples the nodes of a contact element with those of a collider segment. They are
  // at most contactNodeSpan + kColliderNodeSpan farther apart than the closest pair of them. If the
  // body's sparsity pattern has that pair, discarding the others can make the preconditioner
  // indefinite, so compensate up to there. Without that pair, all of them can be discarded. But
  // compensate the contacts right outside the pattern too, whose entries can cancel others.
  //
  // With a contact skin, this is no strict guarantee: along a chain of contacts from the pattern to
  // beyond this distance, twist entries can cancel each other, and then too little is compensated.
  int constexpr kColliderNodeSpan = 1;
  compensationParams.maxBlockDistance =
      fem::kNumRodStencilNodes + contactNodeSpan + kColliderNodeSpan;

  // The point-cloud collider remains discretized on the centerline. Only centerline contact keeps
  // the segment discretization, which the contact components read, so emplace it first.
  auto const& centerlineDisc = params.useContactSkin
      ? segmentDisc
      : reg.emplace<CFemSegmentDiscretization>(e, std::move(segmentDisc));
  EmplaceRodActorContact(reg, e, params, *shapePtr, centerlineDisc, error);
  MOCHI_ERROR_RETURN(error);

  if (params.useContactSkin) {
    ecs::InvokeOnEntity(&rod::UpdateContactSkinNodes<TimeStep::Current>, reg, e);
    ecs::InvokeOnEntity(&rod::UpdateSurfaceContactBounds<TimeStep::Current>, reg, e);
  } else {
    // Centerline contact assembly uses rod segments as the assembly elements. The contact-skin
    // path uses the skinned-contact subsystem instead.
    deformable::EmplaceDirectContactAssembly(
        reg, e, shapePtr->GetElementConnectivity(), kNumDofsPerNode, nbs.GetNToN());
  }

  // Assemble nodal lumped masses; just add these directly to the DResidual diagonal during
  // problem assembly instead of precomputing a mass matrix with a larger sparsity pattern.
  DynamicArray<real> nodalMasses(numNodes);
  DynamicArray<real> elementRotationalInertias(numElements);
  for (int i = 0; i < numElements; i++) {
    Int2 const en = mesh.ElementNodes(i);
    real const elementLength = Norm(mesh.nodes[en[1]] - mesh.nodes[en[0]]);
    real const halfElementMass = 0.5_r * params.material.linearDensity * elementLength;
    nodalMasses[en[0]] += halfElementMass;
    nodalMasses[en[1]] += halfElementMass;
    elementRotationalInertias[i] = params.material.linearRotationalInertia * elementLength;
  }
  reg.emplace<CNodalMasses>(e, std::move(nodalMasses));
  reg.emplace<CElementRotationalInertias>(e, std::move(elementRotationalInertias));

  // Compute per-node reference curvature binormals from the rest configuration. For open rods,
  // endpoints have zero curvature (no interior angle defined at boundary nodes). For closed-loop
  // rods, every node has well-defined curvature via wraparound neighbors.
  DynamicArray<Real3> refCurvatureBinormals(numNodes, Real3{});
  rod::ComputeRodNodeCurvatureBinormals(
      mesh.nodes, mesh.isClosedLoop, MakeSpan(refCurvatureBinormals));
  reg.emplace<CReferenceNodeCurvatureBinormal>(e, std::move(refCurvatureBinormals));

  // Emplace the rod material parameters
  reg.emplace<CRodMaterialParams>(e, params.material);
  bool const hasBendingPlasticity = params.material.bendingYieldEnergyDensity.has_value();
  bool const hasTorsionPlasticity = params.material.torsionYieldEnergyDensity.has_value();
  if (hasBendingPlasticity || hasTorsionPlasticity) {
    reg.emplace<CRodPlasticState>(e).Resize(numNodes, hasBendingPlasticity, hasTorsionPlasticity);
  }

  if (params.hasGravity) {
    reg.emplace<TagUseGravity>(e);
  }

  // Visual components are independent of the selected contact representation.
  if (hasUsableVisualMesh) {
    reg.emplace<CVisualMesh>(e, visualMesh, nullptr);
    reg.emplace<CRodVisualMeshEmbedding>(e, visualEmbedding);
  } else if (visualMesh) {
    MOCHI_LOG_WARNING(
        "Creating rod actor \"%s\" with an unskinned visual mesh. The visual mesh will be ignored.",
        params.name.c_str());
  }
}

namespace mochi::rod {

// The energies are relative to the stage start.
static void AddExternalForces(
    CExternalForces const& externalForces,
    TransformRT const& worldFromLocal,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> stageStartDisplacements,
    double* outObj,
    ColumnVectorView<real>* outRes) {
  if (!outObj && !outRes) {
    return;
  }
  int const numForces = isize(externalForces.dofs);
  VMatrix3x3r const worldFromLocalR = ToVMatrix3x3(worldFromLocal.GetRotation());
  for (int i = 0; i < numForces; i++) {
    int const dof = externalForces.dofs[i];
    int const component = dof % fem::kNumRodFields;
    if (component == fem::kRodThetaDofOffset) {
      // Treat external twisting forces as scalars in the local frame.
      real const force = externalForces.forces[i];
      if (outObj) {
        *outObj -= StaticCast<double>((displacements[dof] - stageStartDisplacements[dof]) * force);
      }
      if (outRes) {
        (*outRes)[dof] -= force;
      }
    } else {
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
}

static RodPlasticity GetBendingPlasticity(
    RodMaterialParams const& materialParams,
    CRodPlasticState const* plasticState) {
  if (!plasticState || !materialParams.bendingYieldEnergyDensity) {
    return {};
  }
  return {
      .yieldEnergyDensity = *materialParams.bendingYieldEnergyDensity,
      .postYieldStiffnessFraction = materialParams.bendingPostYieldStiffnessFraction,
      .plasticStrain = Flatten(MakeConstSpan(plasticState->plasticCurvature)),
      .accumulatedPlasticStrain = MakeConstSpan(plasticState->accumulatedPlasticCurvature)};
}

static RodPlasticity GetTorsionPlasticity(
    RodMaterialParams const& materialParams,
    CRodPlasticState const* plasticState) {
  if (!plasticState || !materialParams.torsionYieldEnergyDensity) {
    return {};
  }
  return {
      .yieldEnergyDensity = *materialParams.torsionYieldEnergyDensity,
      .postYieldStiffnessFraction = materialParams.torsionPostYieldStiffnessFraction,
      .plasticStrain = MakeConstSpan(plasticState->plasticTwist),
      .accumulatedPlasticStrain = MakeConstSpan(plasticState->accumulatedPlasticTwist)};
}

// Gathers the plasticity of a batch of stencils into @p outBatch, and returns it, or null if
// elastic.
template <int kBatchSize, int kDim>
[[nodiscard]] static fem::BatchPlasticity<kBatchSize, kDim>* GatherBatchRodPlasticity(
    RodPlasticity const& plasticity,
    NdArray<int, kBatchSize> const& elemIndices,
    Span<int const> l2gFlat,
    fem::BatchPlasticity<kBatchSize, kDim>& outBatch) {
  if (!plasticity.IsPlastic()) {
    return nullptr;
  }
  outBatch = fem::GatherRodPlasticity<kBatchSize, kDim>(
      plasticity.yieldEnergyDensity,
      plasticity.postYieldStiffnessFraction,
      plasticity.plasticStrain,
      plasticity.accumulatedPlasticStrain,
      elemIndices,
      l2gFlat);
  return &outBatch;
}

// Scatters the plastic state of the valid stencils [begin, begin + count) of a batch to their
// center nodes.
template <int kBatchSize, int kDim>
static void ScatterBatchRodPlasticity(
    fem::BatchPlasticity<kBatchSize, kDim> const& batch,
    Span<int const> l2gFlat,
    int begin,
    int count,
    Span<real> outPlasticStrain,
    Span<real> outAccumulatedPlasticStrain) {
  for (int b = 0; b < count; ++b) {
    int const node = fem::details::RodStencilNodeIndex(l2gFlat, begin + b, 1);
    for (int c = 0; c < kDim; ++c) {
      outPlasticStrain[kDim * node + c] = batch.plasticStrain[c][b];
    }
    outAccumulatedPlasticStrain[node] = batch.accumulatedPlasticStrain[b];
  }
}

void AdvanceRodPlasticity(
    ecs::Included<TagRodActor>,
    CLocal2GlobalMap const& l2g,
    CPolylineMesh const& mesh,
    CRodReferenceBendTwist const& referenceBendTwist,
    CRodMaterialParams const& materialParams,
    CRodPose<TimeStep::Current> const& currPose,
    CRodPlasticState& inOutPlasticState) {
  inOutPlasticState.hasPendingReturn = false;
  RodPlasticity const bending = GetBendingPlasticity(materialParams, &inOutPlasticState);
  RodPlasticity const torsion = GetTorsionPlasticity(materialParams, &inOutPlasticState);
  // Stencil i starts at node i. Those of an open rod's last two nodes are incomplete.
  int const numNodes = isize(mesh.nodes);
  int const numStencils = mesh.isClosedLoop ? numNodes : numNodes - 2;
  if ((!bending.IsPlastic() && !torsion.IsPlastic()) || numStencils <= 0) {
    return;
  }
  MOCHI_PROFILE_SCOPE();
  constexpr int kBatchSize = kDefaultFemBatchSize;
  MOCHI_ASSERT_VERBOSE(l2g.HasPaddedIndices(), "Rod L2G maps must have padded indices.");
  Span<int const> const indicesFlat = l2g.GetPaddedGlobalIndices();

  // Each batch reads and writes only the center nodes of its own stencils.
  int const numBatches = (numStencils + kBatchSize - 1) / kBatchSize;
  constexpr int kMinBatchesPerTask = 32;
  ParallelForN("AdvanceRodPlasticity", numBatches, kMinBatchesPerTask, [&](int batch) {
    // Tail lanes repeat the last stencil, and are not written.
    int const begin = batch * kBatchSize;
    int const count = Min(kBatchSize, numStencils - begin);
    NdArray<int, kBatchSize> elemIndices MOCHI_NO_INIT;
    for (int b = 0; b < kBatchSize; ++b) {
      elemIndices[b] = begin + Min(b, count - 1);
    }
    fem::BatchRodVector<kBatchSize> disp MOCHI_NO_INIT;
    fem::GatherBatchElementVector<kBatchSize, fem::RodStencilElement, fem::kNumRodFields>(
        indicesFlat, elemIndices, currPose.value.displacements.GetConstSpan(), disp);
    fem::BatchRodBendingPlasticity<kBatchSize> bendingBatch MOCHI_NO_INIT;
    fem::BatchRodTorsionPlasticity<kBatchSize> torsionBatch MOCHI_NO_INIT;
    fem::ReturnRodPlasticity<kBatchSize>(
        mesh.nodes,
        MakeConstSpan(currPose.value.frameAxes),
        MakeConstSpan(referenceBendTwist.values),
        disp,
        elemIndices,
        indicesFlat,
        materialParams.flexuralStiffness,
        materialParams.torsionalStiffness,
        GatherBatchRodPlasticity<kBatchSize>(bending, elemIndices, indicesFlat, bendingBatch),
        GatherBatchRodPlasticity<kBatchSize>(torsion, elemIndices, indicesFlat, torsionBatch));
    if (bending.IsPlastic()) {
      ScatterBatchRodPlasticity<kBatchSize>(
          bendingBatch,
          indicesFlat,
          begin,
          count,
          Flatten(MakeSpan(inOutPlasticState.plasticCurvature)),
          MakeSpan(inOutPlasticState.accumulatedPlasticCurvature));
    }
    if (torsion.IsPlastic()) {
      ScatterBatchRodPlasticity<kBatchSize>(
          torsionBatch,
          indicesFlat,
          begin,
          count,
          MakeSpan(inOutPlasticState.plasticTwist),
          MakeSpan(inOutPlasticState.accumulatedPlasticTwist));
    }
  });
}

[[nodiscard]] ElOpFnType<fem::RodStencilElement, fem::kNumRodFields> MakeBatchedBodyOp(
    Span<Real3 const> meshNodes,
    bool hasGravity,
    Span<real const> nodalMasses,
    Span<real const> elementRotationalInertias,
    Span<Real3 const> frameAxes,
    Span<Real3 const> referenceBendTwist,
    RodMaterialParams const& materialParams,
    Real3 gravity,
    Span<real const> stageStartDispl,
    Span<real const> stageStartVel,
    Span<Real3 const> stageStartFrameAxes,
    real dtStage,
    RodPlasticity const& bendingPlasticity,
    RodPlasticity const& torsionPlasticity) {
  constexpr int kBatchSize = kDefaultFemBatchSize;
  constexpr int kStencilDofs = fem::kNumRodStencilDofs;
  real const dtfi2 = 1_r / Sqr(dtStage);

  // Inertia vanishes in quasistatic steps, whose time step is infinite.
  bool const hasInertia = IsFinite(dtStage);

  bool const hasMassDamping = hasInertia && materialParams.massDampingCoefficient > 0_r;
  real const massDampingScale =
      hasMassDamping ? materialParams.massDampingCoefficient / dtStage : 0_r;
  real const stiffnessDampingFactor = materialParams.stiffnessDampingCoefficient / dtStage;
  bool const hasStiffnessDamping = stiffnessDampingFactor > 0_r;
  bool const hasBendTwist =
      Max(materialParams.flexuralStiffness) > 0_r || materialParams.torsionalStiffness > 0_r;
  real const axialCollapseBarrierStiffness =
      materialParams.axialCollapseBarrierScale * materialParams.axialStiffness;

  return [= /*All copies are inexpensive*/](
             NdArray<int, kBatchSize> const& elemIndices,
             Span<int const> indicesFlat,
             fem::BatchRodVector<kBatchSize> const& displ,
             BatchDouble<kBatchSize>* outEnergy,
             fem::BatchRodVector<kBatchSize>* outRes,
             fem::BatchRodMatrix<kBatchSize>* outDRes,
             bool projectPsd) -> bool {
    using V = BatchReal<kBatchSize>;
    bool out = false;

    // GenerateRodConnectivityAndStencil starts stencil i at node i, even on closed loops.
    auto const& nodeIndices = elemIndices;
#if MOCHI_ASSERT_VERBOSE_ENABLED
    for (int b = 0; b < kBatchSize; ++b) {
      MOCHI_ASSERT_VERBOSE(
          fem::details::RodStencilNodeIndex(indicesFlat, elemIndices[b], 0) == nodeIndices[b]);
    }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

    using NodeVector = NdArray<V, fem::kNumRodFields>;
    auto const gatherNode = [&](Span<real const> src, NodeVector& dst) MOCHI_FORCE_INLINE_LAMBDA {
      fem::GatherBatchElementVector<
          kBatchSize,
          fem::RodNodeElement,
          fem::kNumRodFields,
          kStencilDofs>(indicesFlat, elemIndices, src, dst);
    };

    // Stiffness damping needs the full stencil, including for the axial tangent. Gravity,
    // inertia and mass damping share the first node's stage-start displacement.
    bool const needsPrediction = hasInertia && (outEnergy || outRes);
    fem::BatchRodVector<kBatchSize> stageStartDispBatch MOCHI_NO_INIT;
    NodeVector nodeStageStartDispBatch MOCHI_NO_INIT;
    Span<V const> nodeStageStartDisp;
    if (hasStiffnessDamping) {
      fem::GatherBatchElementVector<kBatchSize, fem::RodStencilElement, fem::kNumRodFields>(
          indicesFlat, elemIndices, stageStartDispl, stageStartDispBatch);
      nodeStageStartDisp = MakeConstSpan(stageStartDispBatch).subspan(0, fem::kNumRodFields);
    } else if ((hasGravity && outEnergy) || needsPrediction) {
      gatherNode(stageStartDispl, nodeStageStartDispBatch);
      nodeStageStartDisp = MakeConstSpan(nodeStageStartDispBatch);
    }

    if (hasGravity && (outEnergy || outRes)) {
      out |= fem::RodGravity<kBatchSize>(
          nodalMasses, displ, nodeStageStartDisp, nodeIndices, outEnergy, outRes, gravity);
    }

    if (hasInertia) {
      NodeVector predTarget MOCHI_NO_INIT;
      if (needsPrediction) {
        NodeVector nodeVel MOCHI_NO_INIT;
        gatherNode(stageStartVel, nodeVel);
        for (int f = 0; f < fem::kNumRodFields; ++f) {
          predTarget[f] = nodeStageStartDisp[f] + dtStage * nodeVel[f];
        }
      }

      out |= fem::RodInertia<kBatchSize>(
          nodalMasses,
          elementRotationalInertias,
          displ,
          MakeConstSpan(predTarget),
          nodeIndices,
          outEnergy,
          outRes,
          outDRes,
          dtfi2);
    }

    if (hasMassDamping) {
      // Mass damping is a second inertia term with no velocity extrapolation.
      out |= fem::RodInertia<kBatchSize>(
          nodalMasses,
          elementRotationalInertias,
          displ,
          nodeStageStartDisp,
          nodeIndices,
          outEnergy,
          outRes,
          outDRes,
          massDampingScale);
    }

    // --- Stress (axial + bend-twist) on the full stencil ---
    auto const* stageStartDispPtr = hasStiffnessDamping ? &stageStartDispBatch : nullptr;

    out |= fem::RodAxialStress<kBatchSize>(
        meshNodes,
        displ,
        elemIndices,
        indicesFlat,
        outEnergy,
        outRes,
        outDRes,
        materialParams.axialStiffness,
        axialCollapseBarrierStiffness,
        projectPsd,
        stiffnessDampingFactor,
        stageStartDispPtr);

    if (hasBendTwist) {
      fem::BatchRodBendingPlasticity<kBatchSize> bendingBatch MOCHI_NO_INIT;
      fem::BatchRodTorsionPlasticity<kBatchSize> torsionBatch MOCHI_NO_INIT;
      out |= fem::RodBendTwistStress<kBatchSize>(
          meshNodes,
          frameAxes,
          referenceBendTwist,
          displ,
          elemIndices,
          indicesFlat,
          outEnergy,
          outRes,
          outDRes,
          materialParams.flexuralStiffness,
          materialParams.torsionalStiffness,
          stiffnessDampingFactor,
          stageStartDispPtr,
          hasStiffnessDamping ? stageStartFrameAxes : Span<Real3 const>{},
          GatherBatchRodPlasticity<kBatchSize>(
              bendingPlasticity, elemIndices, indicesFlat, bendingBatch),
          GatherBatchRodPlasticity<kBatchSize>(
              torsionPlasticity, elemIndices, indicesFlat, torsionBatch));
    }

    return out;
  };
}

void AssembleBody(
    AssemblyParams const& params,
    ecs::Included<TagRodActor>,
    ecs::CtxGlobal<CSceneGravity const> sceneGravity,
    ecs::OptionalTag<TagUseGravity> hasGravityTag,
    CLocal2GlobalMap const& l2g,
    CPolylineMesh const& polylineMesh,
    CRodPose<TimeStep::Current> const& currPose,
    CRodReferenceBendTwist const& referenceBendTwist,
    CNodalMasses const& nodalMasses,
    CElementRotationalInertias const& elementRotationalInertias,
    CRootTransform const& rootTransform,
    CRodMaterialParams const& materialParams,
    CTimeIntegratorState const& intState,
    CRodPose<TimeStep::StageStart> const& stageStartPose,
    CVelocitySlice<real, TimeStep::StageStart> const& stageStartVel,
    CExternalForces const& externalForces,
    CRodPlasticState const* plasticState,
    CActorSnle& outActorSnle,
    CNodalBasedStructure const& nbs) {
  MOCHI_PROFILE_SCOPE();
  bool const hasGravity = hasGravityTag;

  // Clear SNLE data
  if (params.assemObj) {
    outActorSnle.ResetObjective();
  }
  if (params.assemRes) {
    outActorSnle.fullResidual.SetZero();
  }
  if (params.assemDRes) {
    MOCHI_PROFILE_SCOPE_N("InitRodDResidual");
    auto const numValues = GetNumValues(outActorSnle.fullDResidual);
    constexpr int kMinValuesPerTask = 150000;
    ParallelForRange(
        "InitRodDResidual", 0, numValues, kMinValuesPerTask, INT_MAX, [&](int rBegin, int rEnd) {
          MOCHI_ASSERT_VERBOSE(rBegin >= 0 && rBegin <= rEnd && rEnd <= numValues);
          ColumnVectorView<real> dresValues = AsView(GetValues(outActorSnle.fullDResidual));
          dresValues.MiddleRows(rBegin, rEnd - rBegin).SetZero();
        });
  }

  if (params.assemObj || params.assemRes || params.assemDRes) {
    // Assemble volume terms.
    auto const gravity =
        ToReal3(rootTransform.GetWorldFromLocal().TransformDirectionInverse(sceneGravity->accel));

    auto bodyOp = MakeBatchedBodyOp(
        polylineMesh.nodes,
        hasGravity,
        MakeConstSpan(nodalMasses.values),
        MakeConstSpan(elementRotationalInertias.values),
        MakeConstSpan(currPose.value.frameAxes),
        MakeConstSpan(referenceBendTwist.values),
        materialParams,
        gravity,
        stageStartPose.value.displacements,
        stageStartVel.value,
        MakeConstSpan(stageStartPose.value.frameAxes),
        intState.dtStage,
        GetBendingPlasticity(materialParams, plasticState),
        GetTorsionPlasticity(materialParams, plasticState));

    AssembleObjResDRes<fem::RodStencilElement, fem::kNumRodFields>(
        l2g,
        nbs,
        bodyOp,
        currPose.value.displacements,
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
        AsConstView(currPose.value.displacements),
        AsConstView(stageStartPose.value.displacements),
        params.assemObj ? &outActorSnle.objective : nullptr,
        params.assemRes ? &resView : nullptr);
  }
}

} // namespace mochi::rod
