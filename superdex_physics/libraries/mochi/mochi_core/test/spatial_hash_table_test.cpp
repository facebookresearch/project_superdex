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

#include <gtest/gtest.h>
#include <mochi_core/geometry/spatial_hash_table.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/rand_utils.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <set>

using namespace mochi;
using namespace mochi::test;

class SpatialHashTableTest : public ::testing::Test {
 protected:
  static DynamicArray<Real3>
  GenerateRandomPoints(unsigned int seed, int numPoints, real minCoordinate, real maxCoordinate) {
    mochi_default_random_engine randomGenerator = RandomGenerator(seed);
    DynamicArray<Real3> points(numPoints);
    SetRandom(randomGenerator, minCoordinate, maxCoordinate, MakeSpan(points));
    return points;
  }

  static void Fill(SpatialHashTable& spatialHashTable, Span<Real3 const> points) {
    spatialHashTable.Fill(isize(points), [&](Span<Real3> positions) {
      std::ranges::copy(points, positions.begin());
    });
  }

  // The fine cell, of edge the query range, that holds the given point.
  static Int3 GetFineCell(SpatialHashTable const& spatialHashTable, Real3 const& point) {
    return StaticCast<Int3>(Floor(point * (1_r / spatialHashTable.GetQueryRange())));
  }

  // The octant of the given fine cell: bit d is the parity of its coordinate d.
  static int GetOctant(Int3 const& fineCell) {
    return (fineCell[0] & 1) | ((fineCell[1] & 1) << 1) | ((fineCell[2] & 1) << 2);
  }

  // The points that GetPointsNearQueryBin must return for the given query cell, in order: the 2x2x2
  // cells from it, x outermost and z innermost, and in the bin of each, the points by octant, then
  // in index order. With a fine cell's octant, the points that GetPointsNearFineCell must return:
  // those of the octants in the 3x3x3 fine cells around that fine cell.
  static DynamicArray<int> ExpectedPointsNearCell(
      SpatialHashTable const& spatialHashTable,
      DynamicArray<Real3> const& points,
      Int3 const& queryCell,
      int fineCellOctant = -1) {
    DynamicArray<int> expectedPoints;
    for (int dx = 0; dx <= 1; ++dx) {
      for (int dy = 0; dy <= 1; ++dy) {
        for (int dz = 0; dz <= 1; ++dz) {
          Int3 const offset{dx, dy, dz};
          int const binIndex = spatialHashTable.GetBinIndex(queryCell + offset);
          for (int octant = 0; octant < SpatialHashTable::kNumOctants; ++octant) {
            // Along each axis, the 3x3x3 fine cells around a fine cell of octant bit b take both
            // halves of the cell at offset 1 - b, and the half 1 - b of the other cell.
            bool isNear = true;
            for (int d = 0; d < 3 && fineCellOctant >= 0; ++d) {
              int const octantBit = (fineCellOctant >> d) & 1;
              isNear &= offset[d] != octantBit || ((octant >> d) & 1) != octantBit;
            }
            if (!isNear) {
              continue;
            }

            for (int pointIndex = 0; pointIndex < isize(points); ++pointIndex) {
              Int3 const fineCell = GetFineCell(spatialHashTable, points[pointIndex]);
              Int3 const pointCell{fineCell[0] >> 1, fineCell[1] >> 1, fineCell[2] >> 1};
              if (spatialHashTable.GetBinIndex(pointCell) == binIndex &&
                  GetOctant(fineCell) == octant) {
                expectedPoints.push_back(pointIndex);
              }
            }
          }
        }
      }
    }
    return expectedPoints;
  }

  static void CompareHashingAndBruteForce(
      SpatialHashTable& spatialHashTable,
      DynamicArray<Real3> const& points) {
    int const numPoints = isize(points);
    real const queryRange = spatialHashTable.GetQueryRange();

    Fill(spatialHashTable, points);
    EXPECT_SPAN_EQ(points, spatialHashTable.GetPointPositions());

    // GetQueryBinIndices agrees with GetQueryBinIndex, and gives the octants of the fine cells.
    using V = Simd<real>;
    for (int first = 0; first + V::kSize <= numPoints; first += V::kSize) {
      NdArray<V, 3> positions MOCHI_NO_INIT;
      LoadTransposed(&points[first][0], positions);
      int binIndices[V::kSize] MOCHI_NO_INIT;
      uint8_t octants[V::kSize] MOCHI_NO_INIT;
      spatialHashTable.GetQueryBinIndices(positions, binIndices, octants);
      for (int lane = 0; lane < V::kSize; ++lane) {
        EXPECT_EQ(spatialHashTable.GetQueryBinIndex(points[first + lane]), binIndices[lane]);
        EXPECT_EQ(GetOctant(GetFineCell(spatialHashTable, points[first + lane])), octants[lane]);
      }
    }

    DynamicArray<int> candidateBuffer;
    for (int pointIndex = 0; pointIndex < numPoints; pointIndex++) {
      Real3 const& currentPoint = points[pointIndex];

      // The query cell, by its definition: along each axis, the point's own cell, or the cell below
      // it if the point lies in the lower half of its own cell.
      Real3 const scaledPoint = currentPoint * (1_r / spatialHashTable.GetCellSize());
      Int3 queryCell = spatialHashTable.GetCellCoordinates(currentPoint);
      for (int d = 0; d < 3; ++d) {
        if (scaledPoint[d] - static_cast<real>(queryCell[d]) < 0.5_r) {
          --queryCell[d];
        }
      }
      int const queryBinIndex = spatialHashTable.GetQueryBinIndex(currentPoint);
      EXPECT_EQ(spatialHashTable.GetBinIndex(queryCell), queryBinIndex);

      // Count the points within the query range (in the infinity norm) of the current point by
      // brute force.
      int numPointsWithinQueryRangeBruteForce = 0;
      for (Real3 const& otherPoint : points) {
        if (Max(Abs(otherPoint - currentPoint)) <= queryRange) {
          ++numPointsWithinQueryRangeBruteForce;
        }
      }

      // Both queries return the expected points, which include every point within the query range.
      int const octant = GetOctant(GetFineCell(spatialHashTable, currentPoint));
      for (int const fineCellOctant : {-1, octant}) {
        Span<int const> const nearbyPointIndices = fineCellOctant < 0
            ? spatialHashTable.GetPointsNearQueryBin(queryBinIndex, candidateBuffer)
            : spatialHashTable.GetPointsNearFineCell(
                  queryBinIndex, fineCellOctant, candidateBuffer);
        EXPECT_SPAN_EQ(
            ExpectedPointsNearCell(spatialHashTable, points, queryCell, fineCellOctant),
            nearbyPointIndices);
        int numPointsWithinQueryRange = 0;
        for (int const nearbyPointIndex : nearbyPointIndices) {
          if (Max(Abs(points[nearbyPointIndex] - currentPoint)) <= queryRange) {
            ++numPointsWithinQueryRange;
          }
        }
        EXPECT_EQ(numPointsWithinQueryRangeBruteForce, numPointsWithinQueryRange);
      }
    } // loop over points
  }
};

// Loop over multiple sets of random points to emulate expected usage within time steping.
TEST_F(SpatialHashTableTest, RefillingWithRandomPoints) {
  int const numPoints = 123;
  int const minNumBins = 456;
  real const queryRange = 1.1725_r;
  real const minCoordinate = -4.321_r;
  real const maxCoordinate = 5.678_r;

  // Construct a single spatial hash table with a fixed capacity and minimum number of bins. The
  // requested bin count is intentionally not a power of two; construction rounds it internally.
  SpatialHashTable spatialHashTable(queryRange, numPoints, minNumBins);

  // Repeatedly refill the hash table with different sets of points generated from different random
  // seeds, which reflects expected usage for contact queries. Each set has fewer points than the
  // last, which leaves stale points in the slots past the current ones.
  for (unsigned int seed = 0; seed < 8; seed++) {
    int const numSeedPoints = numPoints - 10 * static_cast<int>(seed);
    CompareHashingAndBruteForce(
        spatialHashTable, GenerateRandomPoints(seed, numSeedPoints, minCoordinate, maxCoordinate));
  } // loop over random seeds
} // test

// Specifically test a high-load-factor case where there are guaranteed hash collisions.
TEST_F(SpatialHashTableTest, HighLoadFactor) {
  int const numPoints = 456;
  // Rounded up to SpatialHashTable::kMinNumBins. The points occupy far more of the 10x10x10 cells
  // than there are bins.
  int const minNumBins = 1;
  real const queryRange = 141_r / 256_r;
  real const cellSize = 2_r * queryRange;
  real const minCoordinate = -4.5_r * cellSize;
  real const maxCoordinate = 4.5_r * cellSize;
  unsigned int const seed = 0;
  SpatialHashTable spatialHashTable(queryRange, numPoints, minNumBins);
  DynamicArray<Real3> points = GenerateRandomPoints(seed, numPoints, minCoordinate, maxCoordinate);

  // At z / cellSize near 2^23, where float fine coordinates are 2 apart, the first point's fine
  // cell rounds up into the next cell in FP32, and a query from it still finds it: the query
  // computes the fine cell as the fill does. The cell size is dyadic, so z is exact.
  points.front() = Real3{
      0_r, 0_r, static_cast<real>(1 << (std::numeric_limits<float>::digits - 1)) * cellSize + 1_r};

  // The last point's own cell is (0, 0, kMinNumBins), in bin 0, and its query cell takes the last
  // bin, so its query finds it only through the column that wraps.
  int constexpr kLastBin = SpatialHashTable::kMinNumBins - 1;
  EXPECT_EQ(kLastBin, spatialHashTable.GetBinIndex(Int3{0, 0, kLastBin}));
  points.back() = cellSize * Real3{0.75_r, 0.75_r, kLastBin + 1.25_r};
  CompareHashingAndBruteForce(spatialHashTable, points);
}

// Actors are built around their origin, so the cells around it must not share bins, here in the
// table of a 4096-point actor at the default load factor.
TEST_F(SpatialHashTableTest, CellsAroundTheOriginGetDistinctBins) {
  SpatialHashTable const spatialHashTable(1_r, 1, 1 << 16);
  int constexpr kRadius = 8;
  std::set<int> bins;
  for (int x = -kRadius; x <= kRadius; ++x) {
    for (int y = -kRadius; y <= kRadius; ++y) {
      for (int z = -kRadius; z <= kRadius; ++z) {
        bins.insert(spatialHashTable.GetBinIndex(Int3{x, y, z}));
      }
    }
  }
  int constexpr kCellsPerAxis = 2 * kRadius + 1;
  EXPECT_EQ(kCellsPerAxis * kCellsPerAxis * kCellsPerAxis, isize(bins));
}

TEST_F(SpatialHashTableTest, OccupiedPointBoundsTrackRefills) {
  SpatialHashTable spatialHashTable(1_r, 3, 4);
  DynamicArray<int> candidateBuffer;
  auto const expectNoCandidates = [&] {
    EXPECT_TRUE(
        spatialHashTable
            .GetPointsNearQueryBin(
                spatialHashTable.GetQueryBinIndex(Real3{-7.25_r, 8.25_r, 9.25_r}), candidateBuffer)
            .empty());
  };

  // A new table is empty.
  EXPECT_EQ(0, spatialHashTable.GetNumPoints());
  expectNoCandidates();

  Fill(
      spatialHashTable, std::array{Real3{0.25_r, 1.25_r, -2.25_r}, Real3{3.25_r, -4.25_r, 5.25_r}});

  Aabb occupiedPointBounds = spatialHashTable.GetOccupiedPointBounds();
  EXPECT_NEAR_EQ((Real3{0.25_r, -4.25_r, -2.25_r}), occupiedPointBounds.GetMin());
  EXPECT_NEAR_EQ((Real3{3.25_r, 1.25_r, 5.25_r}), occupiedPointBounds.GetMax());

  Fill(spatialHashTable, std::array{Real3{-7.25_r, 8.25_r, 9.25_r}});
  occupiedPointBounds = spatialHashTable.GetOccupiedPointBounds();
  EXPECT_NEAR_EQ((Real3{-7.25_r, 8.25_r, 9.25_r}), occupiedPointBounds.GetMin());
  EXPECT_NEAR_EQ((Real3{-7.25_r, 8.25_r, 9.25_r}), occupiedPointBounds.GetMax());

  // A refill without points leaves no candidates.
  Fill(spatialHashTable, {});
  EXPECT_EQ(0, spatialHashTable.GetNumPoints());
  expectNoCandidates();
}

// Sweep through different point distributions, from all in one bin, to all in separate bins, by
// progressively scaling up a stencil of points.
TEST_F(SpatialHashTableTest, DensitySweep) {
  // Form a cluster of points in the unit cube.
  DynamicArray<Real3> points;
  int const n = 3;
  auto const getCoord = [](int i) { return ((real)i + 0.5_r) / ((real)n); };
  for (int i = 0; i < n; i++) {
    real const x = getCoord(i);
    for (int j = 0; j < n; j++) {
      real const y = getCoord(j);
      for (int k = 0; k < n; k++) {
        real const z = getCoord(k);
        points.emplace_back(x, y, z);
      }
    }
  }

  // Set up a hash table with unit cell size, such that all points are initially in a single cell.
  real constexpr kUnitCellSize = 1_r;
  int const numPoints = isize(points);
  int const minNumBins = 128 * numPoints; // Low load factor, collisions checked in other tests.
  SpatialHashTable spatialHashTable(0.5_r * kUnitCellSize, numPoints, minNumBins);

  // Progressively scale up the points until they are all guaranteed to be in separate cells,
  // checking for correctness at each scale.
  int constexpr kNumLevels = 16;
  real constexpr kLevelScale = 1.25_r;
  for (int level = 0; level < kNumLevels; level++) {
    // Check correcntess
    CompareHashingAndBruteForce(spatialHashTable, points);
    // Scale up points
    for (Real3& point : points) {
      point = kLevelScale * point;
    }
  }
}
