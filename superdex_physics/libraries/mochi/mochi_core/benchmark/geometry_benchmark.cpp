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

#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/test/batch_helpers.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/rand_utils.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/string_utils.h>

#include <array>
#include <functional>
#include <numeric>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

using namespace mochi;

namespace mochi_benchmark {

template <typename T>
T GetExample();

template <>
Sphere GetExample<Sphere>() {
  return {Vec4r{1.0_r, 2.0_r, 3.0_r}, 2.0_r};
}

template <>
Aabb GetExample<Aabb>() {
  return {Vec4r{-1.0_r, -1.0_r, -1.0_r}, Vec4r{2.0_r, 2.0_r, 2.0_r}};
}

template <>
Plane GetExample<Plane>() {
  return {Vec4r{0.0_r, 1.0_r, 0.0_r}, 0.0_r};
}

template <>
Obb GetExample<Obb>() {
  return {TransformRT{Real3{0.0_r, 0.5_r, 0.0_r}}, Real3{1.0_r, 2.0_r, 3.0_r}};
}

template <typename ObjectT, typename TargetT, int kBatchSize>
static void HasOverlap(benchmark::State& state) {
  std::vector<ObjectT> objects(kBatchSize, GetExample<ObjectT>());
  TargetT target = GetExample<TargetT>();
  bool results[kBatchSize] = {false};

  std::function<void()> fn = [&]() {
    for (int i = 0; i < kBatchSize; i++) {
      results[i] = HasOverlap(objects[i], target);
    }
  };

  for (auto _ : state) {
    CallNoInline(fn);
  }

  state.counters["Checks/second"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
  benchmark::DoNotOptimize(results);
}

// NOTE: These benchmarks measure performance of overlap tests with fixed geometries. Since most
// tested functions have no conditional branches based on geometry configuration, we don't need
// separate benchmarks for intersecting vs non-intersecting cases. The scalar Obb tests are the
// exception: see the ObbVsBoxes benchmarks below.
// NOTE: Timings include function call overhead.
BENCHMARK_TEMPLATE(HasOverlap, Sphere, Sphere, 1)
    ->Name("Geometry/HasOverlap/SphereVsSphere/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Sphere, Sphere, 16)
    ->Name("Geometry/HasOverlap/SphereVsSphere/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Sphere, Aabb, 1)->Name("Geometry/HasOverlap/SphereVsAabb/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Sphere, Aabb, 16)->Name("Geometry/HasOverlap/SphereVsAabb/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Sphere, Obb, 1)->Name("Geometry/HasOverlap/SphereVsObb/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Sphere, Obb, 16)->Name("Geometry/HasOverlap/SphereVsObb/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Sphere, Plane, 1)->Name("Geometry/HasOverlap/SphereVsPlane/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Sphere, Plane, 16)
    ->Name("Geometry/HasOverlap/SphereVsPlane/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Aabb, Aabb, 1)->Name("Geometry/HasOverlap/AabbVsAabb/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Aabb, Aabb, 16)->Name("Geometry/HasOverlap/AabbVsAabb/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Aabb, Sphere, 1)->Name("Geometry/HasOverlap/AabbVsSphere/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Aabb, Sphere, 16)->Name("Geometry/HasOverlap/AabbVsSphere/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Aabb, Obb, 1)->Name("Geometry/HasOverlap/AabbVsObb/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Aabb, Obb, 16)->Name("Geometry/HasOverlap/AabbVsObb/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Aabb, Plane, 1)->Name("Geometry/HasOverlap/AabbVsPlane/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Aabb, Plane, 16)->Name("Geometry/HasOverlap/AabbVsPlane/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Obb, Obb, 1)->Name("Geometry/HasOverlap/ObbVsObb/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Obb, Obb, 16)->Name("Geometry/HasOverlap/ObbVsObb/Batch16");
BENCHMARK_TEMPLATE(HasOverlap, Obb, Plane, 1)->Name("Geometry/HasOverlap/ObbVsPlane/Batch1");
BENCHMARK_TEMPLATE(HasOverlap, Obb, Plane, 16)->Name("Geometry/HasOverlap/ObbVsPlane/Batch16");

// kBatchSize boxes of a few sizes along the diagonal from (-4, -4, -4) to (4, 4, 4), or their
// bounding spheres. Each target below overlaps some of them, so the scalar Obb test takes its early
// exits on the others.
template <typename ElementT, int kBatchSize>
static std::array<ElementT, kBatchSize> GetDiagonalElements() {
  std::array<ElementT, kBatchSize> elements;
  for (int i = 0; i < kBatchSize; ++i) {
    real const x = -4_r + 8_r * (static_cast<real>(i) + 0.5_r) / kBatchSize;
    real const halfSize = 0.25_r + 0.05_r * static_cast<real>(i % 4);
    if constexpr (std::is_same_v<ElementT, Aabb>) {
      elements[i] = Aabb{Real3{x, x, x} - halfSize, Real3{x, x, x} + halfSize};
    } else {
      elements[i] = Sphere{Real3{x, x, x}, Sqrt(3_r) * halfSize};
    }
  }
  return elements;
}

template <typename ElementT, int kBatchSize>
static auto LoadPacket(std::array<ElementT, kBatchSize> const& elements) {
  if constexpr (std::is_same_v<ElementT, Aabb>) {
    return test::LoadBatchAabb<kBatchSize>(MakeConstSpan(elements));
  } else {
    return test::LoadBatchSphere<kBatchSize>(MakeConstSpan(elements));
  }
}

// The examples above, except for a rotated Obb.
template <typename T>
static T GetDiagonalBoxesTarget() {
  if constexpr (std::is_same_v<T, Obb>) {
    return {
        TransformRT{
            Quaternion::FromAxisAngle(Normalize(Real3{1.0_r, 1.0_r, 0.0_r}), 0.5_r),
            Real3{0.0_r, 0.5_r, 0.0_r}},
        Real3{1.0_r, 2.0_r, 3.0_r}};
  } else {
    return GetExample<T>();
  }
}

// The scalar HasOverlap on each of the diagonal elements.
template <typename TargetT, typename ElementT, int kBatchSize>
static void HasOverlapLoop(benchmark::State& state) {
  std::array<ElementT, kBatchSize> const elements = GetDiagonalElements<ElementT, kBatchSize>();
  auto const target = GetDiagonalBoxesTarget<TargetT>();
  bool results[kBatchSize] = {false};

  std::function<void()> fn = [&]() {
    for (int i = 0; i < kBatchSize; i++) {
      results[i] = HasOverlap(target, elements[i]);
    }
  };

  for (auto _ : state) {
    CallNoInline(fn);
  }

  state.counters["Checks/second"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
  benchmark::DoNotOptimize(results);
}

// One batched HasOverlap on a packet of the same elements.
template <typename TargetT, typename ElementT, int kBatchSize>
static void HasOverlapPacket(benchmark::State& state) {
  auto const packet = LoadPacket<ElementT, kBatchSize>(GetDiagonalElements<ElementT, kBatchSize>());
  auto const target = GetDiagonalBoxesTarget<TargetT>();
  BatchReal<kBatchSize> result{};

  std::function<void()> fn = [&]() { result = HasOverlap(target, packet); };

  for (auto _ : state) {
    CallNoInline(fn);
  }

  state.counters["Checks/second"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
  benchmark::DoNotOptimize(result);
}

// The rotated Obb target, moved [offset] from where it overlaps some of the diagonal boxes. An
// offset of kObbMissOffset misses all of them.
static Obb GetObbTarget(Real3 const& offset) {
  return TransformShape(TransformRT{offset}, GetDiagonalBoxesTarget<Obb>());
}

Real3 constexpr kObbMissOffset{20_r, 0_r, 0_r};

// HasOverlapLoop and HasOverlapPacket for the Obb target moved by kObbMissOffset (kMissesAll) or
// not.
template <int kBatchSize, bool kMissesAll>
static void HasOverlapObbLoop(benchmark::State& state) {
  std::array<Aabb, kBatchSize> const elements = GetDiagonalElements<Aabb, kBatchSize>();
  Obb const target = GetObbTarget(kMissesAll ? kObbMissOffset : Real3{});
  bool results[kBatchSize] = {false};

  std::function<void()> fn = [&]() {
    for (int i = 0; i < kBatchSize; i++) {
      results[i] = HasOverlap(target, elements[i]);
    }
  };

  for (auto _ : state) {
    CallNoInline(fn);
  }

  state.counters["Checks/second"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
  benchmark::DoNotOptimize(results);
}

template <int kBatchSize, bool kMissesAll>
static void HasOverlapObbPacket(benchmark::State& state) {
  auto const packet = LoadPacket<Aabb, kBatchSize>(GetDiagonalElements<Aabb, kBatchSize>());
  Obb const target = GetObbTarget(kMissesAll ? kObbMissOffset : Real3{});
  BatchReal<kBatchSize> result{};

  std::function<void()> fn = [&]() { result = HasOverlap(target, packet); };

  for (auto _ : state) {
    CallNoInline(fn);
  }

  state.counters["Checks/second"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
  benchmark::DoNotOptimize(result);
}

BENCHMARK_TEMPLATE(HasOverlapLoop, Aabb, Aabb, 8)->Name("Geometry/HasOverlap/AabbVsBoxes/Loop8");
BENCHMARK_TEMPLATE(HasOverlapPacket, Aabb, Aabb, 8)
    ->Name("Geometry/HasOverlap/AabbVsBoxes/Packet8");
BENCHMARK_TEMPLATE(HasOverlapLoop, Aabb, Aabb, 16)->Name("Geometry/HasOverlap/AabbVsBoxes/Loop16");
BENCHMARK_TEMPLATE(HasOverlapPacket, Aabb, Aabb, 16)
    ->Name("Geometry/HasOverlap/AabbVsBoxes/Packet16");
BENCHMARK_TEMPLATE(HasOverlapLoop, Sphere, Aabb, 8)
    ->Name("Geometry/HasOverlap/SphereVsBoxes/Loop8");
BENCHMARK_TEMPLATE(HasOverlapPacket, Sphere, Aabb, 8)
    ->Name("Geometry/HasOverlap/SphereVsBoxes/Packet8");
BENCHMARK_TEMPLATE(HasOverlapLoop, Sphere, Aabb, 16)
    ->Name("Geometry/HasOverlap/SphereVsBoxes/Loop16");
BENCHMARK_TEMPLATE(HasOverlapPacket, Sphere, Aabb, 16)
    ->Name("Geometry/HasOverlap/SphereVsBoxes/Packet16");
BENCHMARK_TEMPLATE(HasOverlapLoop, Plane, Aabb, 8)->Name("Geometry/HasOverlap/PlaneVsBoxes/Loop8");
BENCHMARK_TEMPLATE(HasOverlapPacket, Plane, Aabb, 8)
    ->Name("Geometry/HasOverlap/PlaneVsBoxes/Packet8");
BENCHMARK_TEMPLATE(HasOverlapLoop, Plane, Aabb, 16)
    ->Name("Geometry/HasOverlap/PlaneVsBoxes/Loop16");
BENCHMARK_TEMPLATE(HasOverlapPacket, Plane, Aabb, 16)
    ->Name("Geometry/HasOverlap/PlaneVsBoxes/Packet16");
BENCHMARK_TEMPLATE(HasOverlapLoop, Obb, Aabb, 8)->Name("Geometry/HasOverlap/ObbVsBoxes/Loop8");
BENCHMARK_TEMPLATE(HasOverlapPacket, Obb, Aabb, 8)->Name("Geometry/HasOverlap/ObbVsBoxes/Packet8");
BENCHMARK_TEMPLATE(HasOverlapLoop, Obb, Aabb, 16)->Name("Geometry/HasOverlap/ObbVsBoxes/Loop16");
BENCHMARK_TEMPLATE(HasOverlapPacket, Obb, Aabb, 16)
    ->Name("Geometry/HasOverlap/ObbVsBoxes/Packet16");
BENCHMARK_TEMPLATE(HasOverlapObbLoop, 8, /*kMissesAll*/ true)
    ->Name("Geometry/HasOverlap/ObbVsBoxesAllMiss/Loop8");
BENCHMARK_TEMPLATE(HasOverlapObbPacket, 8, /*kMissesAll*/ true)
    ->Name("Geometry/HasOverlap/ObbVsBoxesAllMiss/Packet8");
BENCHMARK_TEMPLATE(HasOverlapObbLoop, 16, /*kMissesAll*/ true)
    ->Name("Geometry/HasOverlap/ObbVsBoxesAllMiss/Loop16");
BENCHMARK_TEMPLATE(HasOverlapObbPacket, 16, /*kMissesAll*/ true)
    ->Name("Geometry/HasOverlap/ObbVsBoxesAllMiss/Packet16");
BENCHMARK_TEMPLATE(HasOverlapLoop, Aabb, Sphere, 8)
    ->Name("Geometry/HasOverlap/AabbVsSpheres/Loop8");
BENCHMARK_TEMPLATE(HasOverlapPacket, Aabb, Sphere, 8)
    ->Name("Geometry/HasOverlap/AabbVsSpheres/Packet8");
BENCHMARK_TEMPLATE(HasOverlapLoop, Aabb, Sphere, 16)
    ->Name("Geometry/HasOverlap/AabbVsSpheres/Loop16");
BENCHMARK_TEMPLATE(HasOverlapPacket, Aabb, Sphere, 16)
    ->Name("Geometry/HasOverlap/AabbVsSpheres/Packet16");
BENCHMARK_TEMPLATE(HasOverlapLoop, Sphere, Sphere, 8)
    ->Name("Geometry/HasOverlap/SphereVsSpheres/Loop8");
BENCHMARK_TEMPLATE(HasOverlapPacket, Sphere, Sphere, 8)
    ->Name("Geometry/HasOverlap/SphereVsSpheres/Packet8");
BENCHMARK_TEMPLATE(HasOverlapLoop, Sphere, Sphere, 16)
    ->Name("Geometry/HasOverlap/SphereVsSpheres/Loop16");
BENCHMARK_TEMPLATE(HasOverlapPacket, Sphere, Sphere, 16)
    ->Name("Geometry/HasOverlap/SphereVsSpheres/Packet16");
BENCHMARK_TEMPLATE(HasOverlapLoop, Plane, Sphere, 8)
    ->Name("Geometry/HasOverlap/PlaneVsSpheres/Loop8");
BENCHMARK_TEMPLATE(HasOverlapPacket, Plane, Sphere, 8)
    ->Name("Geometry/HasOverlap/PlaneVsSpheres/Packet8");
BENCHMARK_TEMPLATE(HasOverlapLoop, Plane, Sphere, 16)
    ->Name("Geometry/HasOverlap/PlaneVsSpheres/Loop16");
BENCHMARK_TEMPLATE(HasOverlapPacket, Plane, Sphere, 16)
    ->Name("Geometry/HasOverlap/PlaneVsSpheres/Packet16");
BENCHMARK_TEMPLATE(HasOverlapLoop, Obb, Sphere, 8)->Name("Geometry/HasOverlap/ObbVsSpheres/Loop8");
BENCHMARK_TEMPLATE(HasOverlapPacket, Obb, Sphere, 8)
    ->Name("Geometry/HasOverlap/ObbVsSpheres/Packet8");
BENCHMARK_TEMPLATE(HasOverlapLoop, Obb, Sphere, 16)
    ->Name("Geometry/HasOverlap/ObbVsSpheres/Loop16");
BENCHMARK_TEMPLATE(HasOverlapPacket, Obb, Sphere, 16)
    ->Name("Geometry/HasOverlap/ObbVsSpheres/Packet16");

#if MOCHI_USE_DOUBLE_PRECISION
// A packet's lane vectors as single-precision arrays, as SphereTree stores node packets.
template <int kBatchSize, int kNumLaneVectors>
struct FloatLanes {
  alignas(64) std::array<std::array<float, kBatchSize>, kNumLaneVectors> lanes;
};

template <int kBatchSize, int kNumLaneVectors>
static FloatLanes<kBatchSize, kNumLaneVectors> ToFloatLanes(
    std::array<BatchReal<kBatchSize>, kNumLaneVectors> const& lanes) {
  FloatLanes<kBatchSize, kNumLaneVectors> storage;
  for (int v = 0; v < kNumLaneVectors; ++v) {
    Store(storage.lanes[v].data(), StaticCast<Simd<float, kBatchSize>>(lanes[v]));
  }
  return storage;
}

// Widens lane vector [v] of [storage] to real, as SphereTree's query does.
template <int kBatchSize, int kNumLaneVectors>
static MOCHI_FORCE_INLINE BatchReal<kBatchSize> LoadLane(
    FloatLanes<kBatchSize, kNumLaneVectors> const& storage,
    int v) {
  return StaticCast<BatchReal<kBatchSize>>(Load<Simd<float, kBatchSize>>(storage.lanes[v].data()));
}

template <int kBatchSize>
static FloatLanes<kBatchSize, 6> ToFloatStorage(BatchAabb<kBatchSize> const& p) {
  return ToFloatLanes<kBatchSize, 6>({p.min[0], p.min[1], p.min[2], p.max[0], p.max[1], p.max[2]});
}

template <int kBatchSize>
static FloatLanes<kBatchSize, 4> ToFloatStorage(BatchSphere<kBatchSize> const& p) {
  return ToFloatLanes<kBatchSize, 4>({p.center[0], p.center[1], p.center[2], p.radius});
}

template <int kBatchSize>
static MOCHI_FORCE_INLINE BatchAabb<kBatchSize> FromFloatStorage(
    FloatLanes<kBatchSize, 6> const& s) {
  return {
      .min = {LoadLane(s, 0), LoadLane(s, 1), LoadLane(s, 2)},
      .max = {LoadLane(s, 3), LoadLane(s, 4), LoadLane(s, 5)}};
}

template <int kBatchSize>
static MOCHI_FORCE_INLINE BatchSphere<kBatchSize> FromFloatStorage(
    FloatLanes<kBatchSize, 4> const& s) {
  return {.center = {LoadLane(s, 0), LoadLane(s, 1), LoadLane(s, 2)}, .radius = LoadLane(s, 3)};
}

// HasOverlapPacket with the packet loaded each iteration from single-precision storage and widened
// to real, as the trees load their node packets.
template <typename TargetT, typename ElementT, int kBatchSize>
static void HasOverlapPacketFromStorage(benchmark::State& state) {
  auto const storage =
      ToFloatStorage(LoadPacket<ElementT, kBatchSize>(GetDiagonalElements<ElementT, kBatchSize>()));
  auto const target = GetDiagonalBoxesTarget<TargetT>();
  BatchReal<kBatchSize> result{};

  std::function<void()> fn = [&]() { result = HasOverlap(target, FromFloatStorage(storage)); };

  for (auto _ : state) {
    CallNoInline(fn);
  }

  state.counters["Checks/second"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
  benchmark::DoNotOptimize(result);
}

BENCHMARK_TEMPLATE(HasOverlapPacketFromStorage, Aabb, Aabb, 16)
    ->Name("Geometry/HasOverlap/AabbVsBoxes/PacketFromStorage16");
BENCHMARK_TEMPLATE(HasOverlapPacketFromStorage, Sphere, Aabb, 16)
    ->Name("Geometry/HasOverlap/SphereVsBoxes/PacketFromStorage16");
BENCHMARK_TEMPLATE(HasOverlapPacketFromStorage, Plane, Aabb, 16)
    ->Name("Geometry/HasOverlap/PlaneVsBoxes/PacketFromStorage16");
BENCHMARK_TEMPLATE(HasOverlapPacketFromStorage, Obb, Aabb, 16)
    ->Name("Geometry/HasOverlap/ObbVsBoxes/PacketFromStorage16");
BENCHMARK_TEMPLATE(HasOverlapPacketFromStorage, Aabb, Sphere, 8)
    ->Name("Geometry/HasOverlap/AabbVsSpheres/PacketFromStorage8");
BENCHMARK_TEMPLATE(HasOverlapPacketFromStorage, Sphere, Sphere, 8)
    ->Name("Geometry/HasOverlap/SphereVsSpheres/PacketFromStorage8");
BENCHMARK_TEMPLATE(HasOverlapPacketFromStorage, Plane, Sphere, 8)
    ->Name("Geometry/HasOverlap/PlaneVsSpheres/PacketFromStorage8");
BENCHMARK_TEMPLATE(HasOverlapPacketFromStorage, Obb, Sphere, 8)
    ->Name("Geometry/HasOverlap/ObbVsSpheres/PacketFromStorage8");
#endif

static void RunBoundingSphereBenchmark(
    benchmark::State& state,
    Span<Real3 const> coordinates,
    BoundingSphereAlgorithm algorithm) {
  Sphere sphere{};
  for (auto _ : state) {
    sphere = mochi::CalcBoundingSphere(coordinates, algorithm);
    MOCHI_NO_DISCARD_IN_LOOP(sphere);
  }
  state.counters["points_per_second"] = benchmark::Counter(
      static_cast<double>(coordinates.size()), benchmark::Counter::kIsIterationInvariantRate);
}

static void CalcBoundingSphereRandomPoints(
    benchmark::State& state,
    BoundingSphereAlgorithm algorithm,
    size_t numPoints) {
  DynamicArray<Real3> coordinates(numPoints);
  auto random = RandomGenerator(42);
  SetRandom(random, -1_r, 1_r, MakeSpan(coordinates));
  RunBoundingSphereBenchmark(state, MakeConstSpan(coordinates), algorithm);
}

static void CalcBoundingSphereMesh(
    benchmark::State& state,
    BoundingSphereAlgorithm algorithm,
    std::string_view meshPath) {
  ModelData const modelData =
      model::LoadFromFile(GetAssetPath(std::string{meshPath}), ErrorAssert{});
  if (!modelData.mesh.has_value()) {
    state.SkipWithError("Model does not contain mesh coordinates.");
    return;
  }

  auto const coordinates = Unflatten<Real3 const>(MakeConstSpan(modelData.mesh->coordinates));
  RunBoundingSphereBenchmark(state, coordinates, algorithm);
}

[[maybe_unused]] static bool const kBoundingSphereBenchmarksRegistered = [] {
  constexpr size_t kBoundingSphereRandomPointCounts[] = {10, 100, 1000, 10000};
  constexpr char const* kBoundingSphereMeshes[] = {
      "cube/cube_fine_mesh.mochi.json",
      "duck/duck_1899.mochi.h5",
  };
  constexpr char const* kNamePrefix = "Geometry/CalcBoundingSphere";

  for (int iAlgorithm = 0; iAlgorithm < static_cast<int>(BoundingSphereAlgorithm::Count);
       ++iAlgorithm) {
    auto const algorithm = static_cast<BoundingSphereAlgorithm>(iAlgorithm);
    char const* algorithmName = SReflect::EnumToString(algorithm);
    for (size_t numPoints : kBoundingSphereRandomPointCounts) {
      benchmark::RegisterBenchmark(
          Format("%s/Random/%s/Points%zu", kNamePrefix, algorithmName, numPoints).c_str(),
          CalcBoundingSphereRandomPoints,
          algorithm,
          numPoints);
    }

    for (char const* meshPath : kBoundingSphereMeshes) {
      if (!MOCHI_USE_HDF5 && std::string_view{meshPath}.ends_with(".h5")) {
        continue;
      }
      benchmark::RegisterBenchmark(
          Format("%s/Mesh/%s/%s", kNamePrefix, algorithmName, meshPath).c_str(),
          CalcBoundingSphereMesh,
          algorithm,
          meshPath);
    }
  }
  return true;
}();

static void CalcAabb(benchmark::State& state, size_t numPoints) {
  std::vector<Real3> points(numPoints);
  auto pointsSpan = MakeConstSpan(points);
  Aabb aabb = {};
  for (auto _ : state) {
    aabb = CalcAabb(pointsSpan);
  }
  benchmark::DoNotOptimize(aabb);
}

BENCHMARK_CAPTURE(CalcAabb, 10, 10);
BENCHMARK_CAPTURE(CalcAabb, 100, 100);
BENCHMARK_CAPTURE(CalcAabb, 1000, 1000);
BENCHMARK_CAPTURE(CalcAabb, 10000, 10000);
BENCHMARK_CAPTURE(CalcAabb, 100000, 100000);

static void CalcAabbWithDisplacements(benchmark::State& state, size_t numPoints) {
  std::vector<Real3> points(numPoints);
  std::vector<Real3> displacements(numPoints);
  auto pointsSpan = MakeConstSpan(points);
  auto displacementsSpan = MakeConstSpan(displacements);
  Aabb aabb = {};
  for (auto _ : state) {
    aabb = CalcAabbWithDisplacements(pointsSpan, displacementsSpan);
  }
  benchmark::DoNotOptimize(aabb);
}

BENCHMARK_CAPTURE(CalcAabbWithDisplacements, 10, 10);
BENCHMARK_CAPTURE(CalcAabbWithDisplacements, 100, 100);
BENCHMARK_CAPTURE(CalcAabbWithDisplacements, 1000, 1000);
BENCHMARK_CAPTURE(CalcAabbWithDisplacements, 10000, 10000);
BENCHMARK_CAPTURE(CalcAabbWithDisplacements, 100000, 100000);

static void CalcAabbWithDisplacementsAndSortedIndices(
    benchmark::State& state,
    std::string const& meshPath) {
  // This overload of CalcAabb takes points, displacements, and indices. In practice, it is used to
  // find the bounds of a deformed soft actor. We load a real mesh to ensure a realistic
  // distribution of boundary indices.
  auto mesh = LoadTetrahedralMesh(GetAssetPath(meshPath), ErrorAssert{});
  auto points = mesh->GetNodeCoordinates();
  auto indices = mesh->GetBoundaryNodes();
  std::vector<Real3> displacements(points.size());
  auto displacementsSpan = MakeConstSpan(displacements);

  Aabb aabb = {};
  for (auto _ : state) {
    aabb = CalcAabbWithDisplacementsAndSortedIndices(points, displacementsSpan, indices);
  }
  benchmark::DoNotOptimize(aabb);
}

// clang-format off
BENCHMARK_CAPTURE(CalcAabbWithDisplacementsAndSortedIndices, icosphere_3subdiv, "sphere/icosphere_3subdiv.1.mochi.json");
BENCHMARK_CAPTURE(CalcAabbWithDisplacementsAndSortedIndices, icosphere_4subdiv, "sphere/icosphere_4subdiv.1.mochi.json");
// The 5-subdivision sphere is not shipped externally.
#if MOCHI_INTERNAL
BENCHMARK_CAPTURE(CalcAabbWithDisplacementsAndSortedIndices, icosphere_5subdiv, "sphere/icosphere_5subdiv.1.mochi.json");
#endif
// clang-format on

} // namespace mochi_benchmark
