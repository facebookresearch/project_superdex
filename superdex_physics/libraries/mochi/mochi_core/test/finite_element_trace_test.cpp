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

#include <mochi_core/elements/tetrahedral/finite_element_trace.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/test/mochi_test_helpers.h>

#include <gtest/gtest.h>

using namespace mochi;

TEST(TetrahedralFiniteElementTrace, CreateBoundaryTraces) {
  using VolumeElement = tetrahedral::Pk3DElement<1, 1>;
  using BoundaryElement = tetrahedral::Pk3DElementTrace<VolumeElement, 6>;
  TetrahedralMesh const mesh{test::CreateMinimalTetMeshTwoShareFace()};
  auto const traces = BoundaryElement::CreateBoundaryTraces(mesh);

  ASSERT_EQ(traces.size(), mesh.GetNumBoundaryFaces());
  for (int e = 0; e < isize(traces); ++e) {
    auto const& trace = traces[e];
    auto const face = mesh.GetBoundaryFaces()[e];
    auto const& tet = mesh.GetElementConnectivity()[face.element];
    EXPECT_EQ(trace.GetElementIndex(), face.element);
    EXPECT_EQ(trace.LocalNodes(), TetFaces::kIndices[face.faceNum]);
    for (int i = 0; i < BoundaryElement::kNumNodes; ++i) {
      EXPECT_EQ(trace.Nodes()[i], tet[trace.LocalNodes()[i]]);
    }

    for (int q = 0; q < BoundaryElement::kNumQuadPoints; ++q) {
      Real3 onFace{};
      for (int i = 0; i < BoundaryElement::kNumNodes; ++i) {
        EXPECT_EQ(trace.GetNodeBasis()[q][i], trace.GetBasisEvaluated()[q][trace.LocalNodes()[i]]);
        onFace += trace.GetNodeBasis()[q][i] * mesh.GetNodeCoordinates()[trace.Nodes()[i]];
      }
      EXPECT_NEAR_EQ(onFace, trace.mapEvaluated[q]);
    }
    EXPECT_NEAR_EQ(mesh.GetBoundaryMesh()->GetElementMeasure(e), Sum(trace.quadWeights));
  }
}
