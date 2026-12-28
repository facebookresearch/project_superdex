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

#pragma once

#include "mochi_common_components.h"

#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/linear_algebra/matrix.h>

namespace mochi {

// A rod pose consisting of displacement-twist DOFs and element frame axes.
struct RodPose {
  ColumnVector<real> displacements; // 4 * numNodes (3 position + 1 twist per node)
  // TODO: Consider double precision. In single precision, rounding loses very slow turns.
  DynamicArray<Real3> frameAxes; // numElements

  MOCHI_STRUCT_BEGIN(mochi::RodPose);
  MOCHI_FIELD(displacements);
  MOCHI_FIELD(frameAxes);
  MOCHI_STRUCT_END();
};

// Container wrapping a RodPose value for use with IntegrationBundle.
struct RodPoseContainer {
 private:
  static RodPose CreateValue(int numNodes, bool isClosedLoop) {
    MOCHI_ASSERT_VERBOSE(
        numNodes >= (isClosedLoop ? 3 : 2),
        "A rod requires at least 2 nodes, or 3 nodes for a closed loop.");
    return {
        ColumnVector<real>::Zero(numNodes * fem::kNumRodFields),
        DynamicArray<Real3>(isClosedLoop ? numNodes : numNodes - 1)};
  }

 public:
  RodPoseContainer() = default;
  explicit RodPoseContainer(int numNodes, bool isClosedLoop)
      : value(CreateValue(numNodes, isClosedLoop)) {}
  explicit RodPoseContainer(RodPose const& v) : value(v) {}
  explicit RodPoseContainer(RodPose&& v) : value(std::move(v)) {}

  RodPose value;

  MOCHI_STRUCT_BEGIN(mochi::RodPoseContainer);
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

// Component for time integration of rod poses (displacement-twist + frame axes).
MOCHI_DEFINE_INTEGRATION_COMPONENT(CIntegrationRodPoses, RodPoseContainer);

// Component holding the rod pose at a given time level, following the CRigidState<kStep> pattern.
// CRodPose<Current> is the single source of truth for displacements + frame axes during the solve.
// CRodPose<StageStart> holds the stage-start pose computed from integration.
// CRodPose<Previous> holds the previous time step's pose for integration history.
template <TimeStep kStep>
struct CRodPose : public RodPoseContainer, NoCopy {
  using RodPoseContainer::RodPoseContainer;

  MOCHI_TEMPLATE_BEGIN(mochi::CRodPose, kStep);
  MOCHI_ATTRIBUTE_IF(kStep == TimeStep::Current, CaptureState);
  MOCHI_BASE_CLASS(RodPoseContainer);
  MOCHI_TEMPLATE_END();
};

namespace rod {

// Compute the axis-aligned bounds of the deformed rod centerline.
[[nodiscard]] Aabb CalcDeformedRodCenterlineAabb(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> displacements);

// Translate a pose and follow any change in edge direction caused by rounding.
void TranslatePose(Span<Real3 const> meshNodes, Real3 const& shift, RodPose& pose);

// Compute the deformed edge vector of a rod element.
[[nodiscard]] Real3 ComputeRodElementEdge(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> displacement,
    int elementIndex);

// Parallel-transport an element's frame axis from the reference to the output centerline, then
// rotate it by the element's twist increment. outDisplacement must not alias refDisplacement.
[[nodiscard]] Real3 TransportRodElementFrameAxis(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> refDisplacement,
    ColumnVectorView<real const> outDisplacement,
    Real3 const& refAxis,
    real twist,
    int elementIndex);

// TransportRodElementFrameAxis for every element at once, with each twist increment taken as the
// change in the element's twist DoF. outDisplacement must not alias refDisplacement.
void TransportRodFrameAxes(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> refDisplacement,
    ColumnVectorView<real const> outDisplacement,
    Span<Real3 const> refAxes,
    Span<Real3> outAxes);

// Apply a Lie-algebra increment to a rod pose: adds dofDelta to refDisplacement for all
// 4 DOFs per node (including twist), and updates frame axes via parallel transport followed
// by twist rotation. outDisplacement must not alias refDisplacement.
void ApplyLieDeltaToPose(
    Span<Real3 const> meshNodes,
    ColumnVectorView<real const> refDisplacement,
    Span<Real3 const> refAxes,
    ColumnVectorView<real const> dofDelta,
    ColumnVectorView<real> outDisplacement,
    Span<Real3> outAxes);

} // namespace rod
} // namespace mochi
