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

#include "config.h"

#include <mochi_core/geometry/spatial_hash_table.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>

#include <algorithm>
#include <cstdint>

using namespace mochi;

namespace mochi_benchmark {

// Shape of the populated cells within the 2x2x2 cells of a query whose query cell is (0, 0, 0).
enum class OccupiedQueryCells {
  OneCell,
  XAxisCells,
  XYPlaneCells,
  All2x2x2Cells,
};

static DynamicArray<Int3> MakeOccupiedCells(OccupiedQueryCells occupiedQueryCells) {
  DynamicArray<Int3> cells;
  cells.reserve(2 * 2 * 2);
  switch (occupiedQueryCells) {
    case OccupiedQueryCells::OneCell:
      cells.push_back(Int3{0, 0, 0});
      break;
    case OccupiedQueryCells::XAxisCells:
      for (int x = 0; x <= 1; ++x) {
        cells.push_back(Int3{x, 0, 0});
      }
      break;
    case OccupiedQueryCells::XYPlaneCells:
      for (int x = 0; x <= 1; ++x) {
        for (int y = 0; y <= 1; ++y) {
          cells.push_back(Int3{x, y, 0});
        }
      }
      break;
    case OccupiedQueryCells::All2x2x2Cells:
      for (int x = 0; x <= 1; ++x) {
        for (int y = 0; y <= 1; ++y) {
          for (int z = 0; z <= 1; ++z) {
            cells.push_back(Int3{x, y, z});
          }
        }
      }
      break;
  }
  return cells;
}

static Real3 GetCellPoint(Int3 const& cell) {
  return Real3{
      (static_cast<real>(cell[0]) + 0.25_r),
      (static_cast<real>(cell[1]) + 0.25_r),
      (static_cast<real>(cell[2]) + 0.25_r)};
}

static void SpatialHashTableGetPointsNearQueryBin(
    benchmark::State& state,
    OccupiedQueryCells occupiedQueryCells,
    int numBins,
    int pointsPerCell) {
  DynamicArray<Int3> const cells = MakeOccupiedCells(occupiedQueryCells);
  int const numPoints = isize(cells) * pointsPerCell;
  SpatialHashTable spatialHashTable(0.5_r, numPoints, numBins); // Unit cells.
  spatialHashTable.Fill(numPoints, [&](Span<Real3> positions) {
    for (int pointIndex = 0; pointIndex < numPoints; ++pointIndex) {
      positions[pointIndex] = GetCellPoint(cells[pointIndex / pointsPerCell]);
    }
  });

  Real3 const queryPosition{0.75_r, 0.75_r, 0.75_r}; // Its query cell is (0, 0, 0).
  DynamicArray<int> candidateBuffer;
  std::int64_t totalPointsVisited = 0;
  std::int64_t pointIndexChecksum = 0;
  for (auto _ : state) {
    Span<int const> const nearbyPointIndices = spatialHashTable.GetPointsNearQueryBin(
        spatialHashTable.GetQueryBinIndex(queryPosition), candidateBuffer);
    int pointIndexSum = 0;
    for (int const nearbyPointIndex : nearbyPointIndices) {
      pointIndexSum += nearbyPointIndex + 1;
    }
    totalPointsVisited += isize(nearbyPointIndices);
    pointIndexChecksum += pointIndexSum;
    benchmark::DoNotOptimize(pointIndexChecksum);
  }

  state.counters["Queries/second"] =
      benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
  state.counters["Visited/Query"] =
      benchmark::Counter(totalPointsVisited, benchmark::Counter::kAvgIterations);
}

#define MOCHI_SPATIAL_HASH_TABLE_BENCHMARK(OccupiedCells, NumBins, PointsPerCell)            \
  BENCHMARK_CAPTURE(                                                                         \
      SpatialHashTableGetPointsNearQueryBin,                                                 \
      OccupiedCells##_##NumBins##Bins_##PointsPerCell##PointsPerCell,                        \
      OccupiedQueryCells::OccupiedCells,                                                     \
      NumBins,                                                                               \
      PointsPerCell)                                                                         \
      ->Name(                                                                                \
          "Geometry/SpatialHashTable/GetPointsNearQueryBin/" #OccupiedCells "/Bins" #NumBins \
          "/PointsPerCell" #PointsPerCell)

MOCHI_SPATIAL_HASH_TABLE_BENCHMARK(OneCell, 4096, 1);
MOCHI_SPATIAL_HASH_TABLE_BENCHMARK(XAxisCells, 4096, 1);
MOCHI_SPATIAL_HASH_TABLE_BENCHMARK(XYPlaneCells, 4096, 1);
MOCHI_SPATIAL_HASH_TABLE_BENCHMARK(All2x2x2Cells, 4096, 1);
MOCHI_SPATIAL_HASH_TABLE_BENCHMARK(All2x2x2Cells, 4096, 8);

#undef MOCHI_SPATIAL_HASH_TABLE_BENCHMARK

namespace {

// A sphere shell whose points are about 0.45 query ranges apart, like cloth contact, and their
// table, with 16 bins per point: the default PointCloudColliderParams::spatialHashLoadFactor is
// 1/16.
struct SphereShell {
  static int constexpr kNumPoints = 4096;
  DynamicArray<Real3> points;
  SpatialHashTable spatialHashTable{1_r, kNumPoints, 16 * kNumPoints};

  SphereShell() {
    real constexpr kShellRadius = 8_r; // [query ranges]
    real const kGoldenAngle = kPI * (3_r - Sqrt(5_r)); // [rad]
    // A golden-angle spiral from pole to pole: evenly spaced z gives each point the same area.
    points.reserve(kNumPoints);
    for (int i = 0; i < kNumPoints; ++i) {
      real const z = 1_r - 2_r * (StaticCast<real>(i) + 0.5_r) / StaticCast<real>(kNumPoints);
      real const ringRadius = Sqrt(1_r - z * z);
      real const angle = kGoldenAngle * StaticCast<real>(i);
      points.push_back(kShellRadius * Real3{ringRadius * Cos(angle), ringRadius * Sin(angle), z});
    }
  }

  void Fill() {
    spatialHashTable.Fill(
        kNumPoints, [&](Span<Real3> positions) { std::ranges::copy(points, positions.begin()); });
  }
};

} // namespace

// Queries every point of the sphere shell, so the sizes of the slot ranges change from query to
// query. The cases above repeat one query, so their branches always predict.
static void SpatialHashTableGetPointsNearSphereShell(benchmark::State& state) {
  SphereShell sphereShell;
  sphereShell.Fill();
  SpatialHashTable const& spatialHashTable = sphereShell.spatialHashTable;
  DynamicArray<int> candidateBuffer;
  std::int64_t pointIndexChecksum = 0;
  for (auto _ : state) {
    for (Real3 const& point : sphereShell.points) {
      Span<int const> const nearbyPointIndices = spatialHashTable.GetPointsNearQueryBin(
          spatialHashTable.GetQueryBinIndex(point), candidateBuffer);
      for (int const nearbyPointIndex : nearbyPointIndices) {
        pointIndexChecksum += nearbyPointIndex + 1;
      }
    }
    benchmark::DoNotOptimize(pointIndexChecksum);
  }

  state.counters["Queries/second"] =
      benchmark::Counter(state.iterations() * SphereShell::kNumPoints, benchmark::Counter::kIsRate);
}

BENCHMARK(SpatialHashTableGetPointsNearSphereShell)
    ->Name("Geometry/SpatialHashTable/GetPointsNearQueryBin/SphereShell");

static void SpatialHashTableFillSphereShell(benchmark::State& state) {
  SphereShell sphereShell;
  for (auto _ : state) {
    sphereShell.Fill();
    benchmark::ClobberMemory();
  }

  state.counters["Points/second"] =
      benchmark::Counter(state.iterations() * SphereShell::kNumPoints, benchmark::Counter::kIsRate);
}

BENCHMARK(SpatialHashTableFillSphereShell)->Name("Geometry/SpatialHashTable/Fill/SphereShell");

} // namespace mochi_benchmark
