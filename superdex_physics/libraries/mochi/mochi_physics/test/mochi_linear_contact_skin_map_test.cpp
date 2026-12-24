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

#include <mochi_physics/src/mochi_contact.h>
#include <mochi_physics/src/mochi_discretization_functions.h>
#include <mochi_physics/src/mochi_linear_contact_skin.h>

#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/mesh_embedding.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <tuple>
#include <utility>

using namespace mochi;

namespace {

// Elements 1 and 2 have the same physics nodes. Skin node 1 pads its only physics node with a zero
// weight on physics node 0, which element 1 doesn't otherwise use, and skin node 2 repeats its only
// physics node.
struct LinearMapFixture {
  std::array<Real3, 5> coordinates = {
      Real3{0_r, 0_r, 0_r},
      Real3{1_r, 0_r, 0_r},
      Real3{0_r, 1_r, 0_r},
      Real3{1_r, 1_r, 0_r},
      Real3{2_r, 2_r, 0_r}};
  std::array<Int3, 3> connectivity = {Int3{0, 1, 2}, Int3{2, 1, 3}, Int3{2, 3, 4}};
  TriangularMesh mesh{MakeConstSpan(coordinates), MakeConstSpan(connectivity)};
  LinearMeshEmbedding embedding{
      /*entriesPerValue=*/2,
      MakeConstSpan(std::array{0, 1, 1, 0, 2, 2, 3, 4, 1, 4}),
      MakeConstSpan(
          std::array{0.5_r, 0.5_r, 1_r, 0_r, 0.5_r, 0.5_r, 0.25_r, 0.75_r, 0.5_r, 0.5_r})};

  CLinearContactSkinElementMap Build(ActorBoundaryElementType elementType) const {
    auto surfaceDisc = CFemSurfaceDiscretization::Create(elementType, mesh);
    CLinearContactSkinElementMap map;
    linear_contact_skin::InitializeElementMap(surfaceDisc, embedding, /*numPhysicsNodes=*/5, map);
    return map;
  }
};

void ExpectWeights(Span<Real3 const> actual, std::initializer_list<Real3> expected) {
  ASSERT_EQ(expected.size(), actual.size());
  int i = 0;
  for (Real3 const& value : expected) {
    EXPECT_NEAR_EQ(value, actual[i]);
    ++i;
  }
}

void ExpectGraphRow(Graph<int, int> const& graph, int row, std::initializer_list<int> expected) {
  Span<int const> const expectedSpan{expected.begin(), expected.size()};
  EXPECT_SPAN_EQ(expectedSpan, graph[row]);
}

} // namespace

TEST(CLinearContactSkinElementMap, BuildsOverlappingVariableWidthMapsForSupportedQuadrature) {
  LinearMapFixture fixture;
  for (auto const& [elementType, samplesPerElement] :
       {std::pair{ActorBoundaryElementType::P1Q1, 1},
        std::pair{ActorBoundaryElementType::P1Q3, 3},
        std::pair{ActorBoundaryElementType::P1Q6, 6}}) {
    CLinearContactSkinElementMap const map = fixture.Build(elementType);

    EXPECT_EQ(samplesPerElement, map.samplesPerElement);
    EXPECT_SPAN_EQ(MakeConstSpan(std::array{0, 3, 7, 11}), map.weights.Pointers());
    EXPECT_EQ(5, map.weights.Cols());
    EXPECT_SPAN_EQ(MakeConstSpan(std::array{0, 1, 2}), map.PhysicsNodeIndices(0));
    EXPECT_SPAN_EQ(MakeConstSpan(std::array{1, 2, 3, 4}), map.PhysicsNodeIndices(1));
    EXPECT_SPAN_EQ(MakeConstSpan(std::array{1, 2, 3, 4}), map.PhysicsNodeIndices(2));
    ExpectWeights(
        map.SkinNodeWeights(0),
        {Real3{0.5_r, 0_r, 0_r}, Real3{0.5_r, 1_r, 0_r}, Real3{0_r, 0_r, 1_r}});
    ExpectWeights(
        map.SkinNodeWeights(1),
        {Real3{0_r, 1_r, 0_r},
         Real3{1_r, 0_r, 0_r},
         Real3{0_r, 0_r, 0.25_r},
         Real3{0_r, 0_r, 0.75_r}});
    ExpectWeights(
        map.SkinNodeWeights(2),
        {Real3{0_r, 0_r, 0.5_r},
         Real3{1_r, 0_r, 0_r},
         Real3{0_r, 0.25_r, 0_r},
         Real3{0_r, 0.75_r, 0.5_r}});
    EXPECT_DOUBLE_EQ(11.0, map.AverageDofsPerElement());
    EXPECT_SPAN_EQ(MakeConstSpan(std::array{0, 1, 1}), MakeConstSpan(map.nodeSetIndices));
    EXPECT_EQ(2, map.numNodeSets);
  }
}

TEST(CLinearContactSkinElementMap, AppliesDofOffsetOnlyWhenBuildingScalarAndBsr3Graphs) {
  LinearMapFixture fixture;
  CLinearContactSkinElementMap map = fixture.Build(ActorBoundaryElementType::P1Q3);
  EXPECT_SPAN_EQ(MakeConstSpan(std::array{0, 1, 2}), map.PhysicsNodeIndices(0));

  entt::registry reg;
  entt::entity const actor = reg.create();
  reg.emplace<CLinearContactSkinElementMap>(actor, std::move(map));
  auto& dofOffset = reg.emplace<CDofOffset>(actor);
  dofOffset.dofsOffset = 9;
  auto& collisions = reg.emplace<CActiveCollisions</*kIsSync*/ false, TimeStep::Current>>(actor, 1);
  entt::entity const collider = entt::null;
  collisions.SetUp(MakeSingletonConstSpan(collider));

  auto const expectGraphs = [&] {
    Graph<int, int> const scalar =
        MakeContactGraph<1, /*kIsSync*/ false>(reg, MakeSingletonConstSpan(actor));
    EXPECT_EQ(24, scalar.size());
    for (int row = 0; row < 9; ++row) {
      EXPECT_TRUE(scalar[row].empty());
    }
    for (int row = 9; row < 12; ++row) {
      ExpectGraphRow(scalar, row, {9, 10, 11, 12, 13, 14, 15, 16, 17});
    }
    for (int row = 12; row < 18; ++row) {
      ExpectGraphRow(scalar, row, {9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
    }
    for (int row = 18; row < 24; ++row) {
      ExpectGraphRow(scalar, row, {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
    }

    Graph<int, int> const bsr3 =
        MakeContactGraph<3, /*kIsSync*/ false>(reg, MakeSingletonConstSpan(actor));
    EXPECT_EQ(8, bsr3.size());
    for (int row = 0; row < 3; ++row) {
      EXPECT_TRUE(bsr3[row].empty());
    }
    ExpectGraphRow(bsr3, 3, {3, 4, 5});
    ExpectGraphRow(bsr3, 4, {3, 4, 5, 6, 7});
    ExpectGraphRow(bsr3, 5, {3, 4, 5, 6, 7});
    ExpectGraphRow(bsr3, 6, {4, 5, 6, 7});
    ExpectGraphRow(bsr3, 7, {4, 5, 6, 7});
  };

  // One contact per element. Elements 1 and 2 have the same physics nodes, so only the first of
  // their contacts adds a row.
  collisions.front().collisionResult.sampleIndices = {0, 6, 3};
  expectGraphs();

  // With three samples per element, this repeats element 0 in adjacent contacts, which collapse
  // into one row, and again after element 1. The coupled DoFs must not change.
  collisions.front().collisionResult.sampleIndices = {0, 1, 2, 3, 0};
  expectGraphs();
}

// Each pair contacts elements 1 and 2, which have the same physics nodes. The first two colliders
// have one DoF block each for both contacts, and the third one a DoF block per contact.
TEST(CLinearContactSkinElementMap, CouplesEachSyncContactWithItsColliderDofs) {
  LinearMapFixture fixture;
  entt::registry reg;
  entt::entity const actor = reg.create();
  reg.emplace<CLinearContactSkinElementMap>(actor, fixture.Build(ActorBoundaryElementType::P1Q1));
  reg.emplace<CDofOffset>(actor);
  std::array const colliders = {reg.create(), reg.create(), reg.create()};
  auto& collisions = reg.emplace<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(actor, 1);
  collisions.SetUp(MakeConstSpan(colliders));
  ASSERT_EQ(isize(colliders), isize(collisions));

  // The collider DoFs of the two contacts of each pair, after the 15 DoFs of the actor.
  std::array<std::array<int, 2>, 3> const colliderDofs = {{{15, 15}, {18, 18}, {21, 24}}};
  for (int pair = 0; pair < isize(collisions); ++pair) {
    ActiveCollision& collision = collisions[pair];
    collision.collisionResult.sampleIndices = {1, 2};
    auto& jacs = reg.emplace<CCollJacs<CollRole::Collider>>(collision.colliderEntity);
    jacs.emplace_back(
        /*isSync*/ true, &collision.collisionResult, /*useContactSums*/ false, actor, 0);
    ContactJac& jac = jacs[0].PrepareJacs(1)[0];
    auto const [firstDof, secondDof] = colliderDofs[pair];
    jac.Resize(/*sharedDoFs*/ firstDof == secondDof, /*sharedJacs*/ false, 1, 2);
    jac.Inds(0)[0] = firstDof;
    jac.Inds(1)[0] = secondDof;
  }

  Graph<int, int> const bsr3 =
      MakeContactGraph<3, /*kIsSync*/ true>(reg, MakeSingletonConstSpan(actor));
  ASSERT_EQ(9, bsr3.size());
  EXPECT_TRUE(bsr3[0].empty());
  for (int row = 1; row < 5; ++row) {
    ExpectGraphRow(bsr3, row, {1, 2, 3, 4, 5, 6, 7, 8});
  }
  for (int row = 5; row < 9; ++row) {
    ExpectGraphRow(bsr3, row, {1, 2, 3, 4, row});
  }
}

// The update unrolls up to 12 weights per node, and treats the last node of a range apart.
TEST(LinearContactSkin, EmbedsNodesWithAnyNumberOfWeights) {
  std::array const displacements{
      Real3{1_r, -2_r, 3_r}, Real3{-4_r, 5_r, 6_r}, Real3{7_r, 8_r, -9_r}};

  for (int numSkinNodes : {1, 5}) {
    for (int weightsPerNode = 1; weightsPerNode <= 13; ++weightsPerNode) {
      DynamicArray<int> indices;
      DynamicArray<real> weights;
      DynamicArray<Real3> referencePositions;
      DynamicArray<Real3> expected;
      for (int node = 0; node < numSkinNodes; ++node) {
        referencePositions.push_back(Real3{0.5_r, 1_r, -1.5_r} * static_cast<real>(node + 1));
        expected.push_back(referencePositions.back());
        for (int influence = 0; influence < weightsPerNode; ++influence) {
          indices.push_back((node + influence) % isize(displacements));
          weights.push_back(0.125_r * static_cast<real>(node + influence + 1));
          expected.back() += weights.back() * displacements[indices.back()];
        }
      }

      // The entry after the last node must not change. No expected position has these values.
      Real3 const guard{0.1_r, 0.2_r, 0.3_r};
      expected.push_back(guard);
      DynamicArray<Real3> positions(numSkinNodes + 1, guard);
      UpdateLinearEmbeddedNodePositionsFromDisplacements(
          LinearMeshEmbedding{static_cast<size_t>(weightsPerNode), indices, weights},
          MakeConstSpan(referencePositions),
          MakeConstSpan(displacements),
          MakeSpan(positions).subspan(0, numSkinNodes));
      for (int node = 0; node <= numSkinNodes; ++node) {
        EXPECT_NEAR_EQ(expected[node], positions[node]);
      }
    }
  }
}

// Elements 1 and 2 have the same physics nodes, and element 0 as many but other ones. The contacts
// lie on elements 0, 0, 0, 1, 2, 1, 0, with collider DoFs A, A, B, B, B, A, B: in one range, a run
// continues within element 0 and from element 1 into element 2, and stops where the collider DoFs,
// the physics nodes, or both change. Ranges ending at 1, 4 and 7 also cut a run within an element
// and one across elements. Either way, the contacts match each contact assembled alone.
TEST(LinearContactSkin, AssemblesContactRunsLikeSingleContacts) {
  LinearMapFixture fixture;
  // Skin node 0 maps to physics nodes 0 and 3 instead of 0 and 1, so that element 0 has as many
  // physics nodes as elements 1 and 2, but other ones.
  fixture.embedding = LinearMeshEmbedding(
      /*entriesPerValue=*/2,
      MakeConstSpan(std::array{0, 3, 1, 0, 2, 2, 3, 4, 1, 4}),
      fixture.embedding.GetWeights());
  int constexpr kNumDofs = 21;
  int constexpr kNumContacts = 7;
  std::array<real, 9> const sampleWeights{
      0.5_r, 2_r, 1.5_r, 0.75_r, 1.25_r, 1_r, 0.8_r, 1.2_r, 0.6_r};
  std::array<int, 3> const dofsA{15, 16, 17};
  std::array<int, 3> const dofsB{18, 19, 20};
  std::array const colliderDofs{dofsA, dofsA, dofsB, dofsB, dofsB, dofsA, dofsB};
  std::array<Matrix<real, 3, 3>, kNumContacts> responses;
  std::array<Matrix<real, 3, 3>, kNumContacts> colliderJacs;
  for (int c = 0; c < kNumContacts; ++c) {
    responses[c].SetRandom(c + 1, -1_r, 1_r);
    colliderJacs[c].SetRandom(c + kNumContacts + 1, -1_r, 1_r);
  }

  for (auto const& [elementType, contactSamples] :
       {std::pair{ActorBoundaryElementType::P1Q1, std::array{0, 0, 0, 1, 2, 1, 0}},
        std::pair{ActorBoundaryElementType::P1Q3, std::array{0, 2, 1, 3, 8, 5, 1}}}) {
    CLinearContactSkinElementMap const elementMap = fixture.Build(elementType);
    CFemSurfaceDiscretization const surfaceDisc =
        CFemSurfaceDiscretization::Create(elementType, fixture.mesh);
    ContactDetectionResult query;
    query.jacColliderFromWorld = {
        ToVMatrix3x3(Quaternion::FromRotationVector(Real3{0.1_r, 0_r, 0_r}))};
    CollisionResponseResult response;
    ContactJac colliderJac;
    colliderJac.Resize(/*sharedDoFs*/ false, /*sharedJacs*/ false, 3, kNumContacts);
    for (int c = 0; c < kNumContacts; ++c) {
      Matrix<real, 3, 3> const& mat = responses[c];
      query.sampleIndices.push_back(contactSamples[c]);
      response.energy.push_back(static_cast<real>(c + 1));
      response.force.push_back(Real3{mat(0, 0), mat(1, 1), mat(2, 2)});
      AsMatrixView(response.dforce.push_back()) = mat + mat.Transpose();
      colliderJac.Jac(c) = colliderJacs[c];
      std::ranges::copy(colliderDofs[c], colliderJac.Inds(c).begin());
    }
    colliderJac.CompressIndices();
    ContactJac const* jac = &colliderJac;

    // Assembles the contacts by consecutive ranges that end at rangeEnds.
    auto const assemble = [&](std::initializer_list<int> rangeEnds) {
      double obj = 0.0;
      auto res = ColumnVector<real>::Zero(kNumDofs);
      auto dres = Matrix<real>::Zero(kNumDofs, kNumDofs);
      int first = 0;
      for (int end : rangeEnds) {
        linear_contact_skin::AssembleContactResponseRange(
            query,
            elementMap,
            surfaceDisc,
            CRootTransform{},
            sampleWeights,
            /*dofOffset*/ 0,
            Interval<int>{first, end},
            response,
            MakeSingletonSpan(jac),
            GetDefaultAllocator(),
            AssemblyResults<real>{.outObj = &obj, .outRes = AsView(res), .outDRes = AsView(dres)});
        first = end;
      }
      return std::tuple{obj, std::move(res), std::move(dres)};
    };
    auto const singles = assemble({1, 2, 3, 4, 5, 6, 7});
    auto const expectNear = [&](auto const& runs) {
      auto const& [obj, res, dres] = singles;
      auto const& [runsObj, runsRes, runsDRes] = runs;
      EXPECT_NEAR(runsObj, obj, 1e-12 * Abs(obj));
      EXPECT_TRUE(test::NearEqualMatrices(runsRes, res));
      EXPECT_TRUE(test::NearEqualMatrices(runsDRes, dres));
    };
    expectNear(assemble({7}));
    expectNear(assemble({1, 4, 7}));
  }
}
