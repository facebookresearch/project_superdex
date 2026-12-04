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

#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/mochi_config.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/lagrange_polynomials.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/vmatrix.h>

#include <limits>
#include <type_traits>

namespace mochi {

template <typename T>
DenseGrid3D<T>::DenseGrid3D(
    Int3 const& gridDims,
    Aabb const& gridBounds,
    Aabb const& negativeValueBounds,
    DynamicArray<T> optionalValues) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(
      (gridDims[0] >= 2) && (gridDims[1] >= 2) && (gridDims[2] >= 2),
      "Invalid grid dimensions. The smallest grid has 8 samples for the corners of one voxel.");
  MOCHI_ASSERT(
      static_cast<double>(gridDims[0]) * gridDims[1] * gridDims[2] <=
          std::numeric_limits<int>::max(),
      "Invalid grid dimensions. The grid can have at most INT_MAX samples.");
  _bounds = gridBounds;
  // Clamp negativeValueBounds to always be contained within gridBounds
  _negativeValueBounds = Aabb{
      Max(gridBounds.VGetMin(), negativeValueBounds.VGetMin()),
      Min(gridBounds.VGetMax(), negativeValueBounds.VGetMax())};
  _shape = gridDims;
  _maxLowerIndex = gridDims - 2;
  using D3 = NdArray<double, 3>;
  auto delta = StaticCast<D3>(gridBounds.GetSize()) / StaticCast<D3>(gridDims - 1);
  _delta = StaticCast<Real3>(delta);
  _deltaInv = StaticCast<Real3>(1.0 / delta);

  auto dataSize = gridDims[0] * gridDims[1] * gridDims[2];
  if (!optionalValues.empty()) {
    MOCHI_ASSERT(optionalValues.size() == dataSize, "Array size mismatch");
    _data = std::move(optionalValues);
  } else {
    _data.resize(dataSize);
  }
}

// Get the parametric coordinates and lower grid indices of 'kBatchSize' sample points. The upper
// indices of their cells are the lower ones plus 1.
//   outParametric has range (0,0,0) to (1,1,1)
//   outLowerIndex has range (0,0,0) to (_shape - 2)
template <typename T>
template <int kBatchSize, GridExtrapolation kExtrapolationType>
MOCHI_FORCE_INLINE void DenseGrid3D<T>::GetClampedParametricCoordsAt(
    NdArray<Simd<real, kBatchSize>, 3> const& points,
    NdArray<Simd<T, kBatchSize>, 3>& outParametric,
    NdArray<IndexVec<kBatchSize>, 3>& outLowerIndex) const {
  using TVec = Simd<T, kBatchSize>;
  using IVec = IndexVec<kBatchSize>;
  static_assert(
      TVec::kIsSupported && IVec::kIsSupported,
      "GetClampedParametricCoordsAt requires a type with SIMD support");
  static_assert(std::is_same_v<T const, real const>, "Configuration not supported");

  // Converts to int exactly and exceeds the last cell index of any grid, since a grid has at most
  // INT_MAX samples in total and at least 2 along each axis.
  constexpr T kMaxCoord = T(1 << 30);

  Real3 const minBound = _bounds.GetMin();
  for (int i = 0; i < 3; ++i) {
    TVec coord = (points[i] - minBound[i]) * _deltaInv[i];

    // Clamp to the grid in case the points are outside or within floating point error of the
    // boundary. The lower clamp is only needed if extrapolation is supported. The upper clamp of
    // the index is always needed (for the case points[i] == maxBound[i]). The conversion to int
    // truncates the non-negative coordinate to its floor.
    if constexpr (kExtrapolationType != GridExtrapolation::Unsupported) {
      // Comparisons are false for NaN, so NaN also maps to the first sample. The cap keeps the
      // conversion in range.
      coord = Min(Select(coord > TVec{0}, coord, TVec{0}), TVec{kMaxCoord});
    } else {
      MOCHI_ASSERT_VERBOSE(AllTrue(coord >= TVec{0}), "Negative grid coordinate.");
    }

    outLowerIndex[i] = Min(StaticCast<IVec>(coord), IVec{_maxLowerIndex[i]});
    outParametric[i] = Min(coord - StaticCast<TVec>(outLowerIndex[i]), TVec{1});
  }
}

template <typename T>
MOCHI_FORCE_INLINE Int3 DenseGrid3D<T>::GetNearestVoxelIndexAt(Real3 const& point) const {
  return ClampIndex(StaticCast<Int3>(Round((point - _bounds.GetMin()) * _deltaInv)));
}

template <typename T>
MOCHI_FORCE_INLINE Int3 DenseGrid3D<T>::ClampIndex(Int3 const& index) const {
  return mochi::Clamp(index, Int3{0, 0, 0}, _shape - Int3{1, 1, 1});
}

template <typename T>
template <typename Idx>
MOCHI_FORCE_INLINE Idx DenseGrid3D<T>::GetOffsetForIndex(Idx x, Idx y, Idx z) const {
  MOCHI_ASSERT_VERBOSE(AllTrue(x >= 0) && AllTrue(x < _shape[0]), "Coordinates out of bounds");
  MOCHI_ASSERT_VERBOSE(AllTrue(y >= 0) && AllTrue(y < _shape[1]), "Coordinates out of bounds");
  MOCHI_ASSERT_VERBOSE(AllTrue(z >= 0) && AllTrue(z < _shape[2]), "Coordinates out of bounds");

  int const strideY = _shape[2];
  int const strideX = _shape[1] * strideY;
  return x * strideX + y * strideY + z;
}

template <typename T>
MOCHI_FORCE_INLINE int DenseGrid3D<T>::GetOffsetForIndex(Int3 const& index) const {
  return GetOffsetForIndex(index[0], index[1], index[2]);
}

template <typename T>
MOCHI_FORCE_INLINE T& DenseGrid3D<T>::operator()(Int3 const& index) {
  return _data[GetOffsetForIndex(index)];
}

template <typename T>
MOCHI_FORCE_INLINE T const& DenseGrid3D<T>::operator()(Int3 const& index) const {
  return _data[GetOffsetForIndex(index)];
}

template <typename T>
MOCHI_FORCE_INLINE T& DenseGrid3D<T>::operator()(int x, int y, int z) {
  return _data[GetOffsetForIndex(x, y, z)];
}

template <typename T>
MOCHI_FORCE_INLINE T const& DenseGrid3D<T>::operator()(int x, int y, int z) const {
  return _data[GetOffsetForIndex(x, y, z)];
}

template <typename T>
template <int kBatchSize>
MOCHI_FORCE_INLINE Simd<T, kBatchSize> DenseGrid3D<T>::operator()(
    Simd<IType, kBatchSize> x,
    Simd<IType, kBatchSize> y,
    Simd<IType, kBatchSize> z) const {
  using TVec = Simd<T, kBatchSize>;
  return LoadIndexed<TVec>(_data.data(), GetOffsetForIndex(x, y, z));
}

template <typename T>
MOCHI_FORCE_INLINE Real3 DenseGrid3D<T>::GetPointOf(Int3 const& index) const {
  return _bounds.GetMin() + (StaticCast<Real3>(index) * _delta);
}

template <typename T>
MOCHI_FORCE_INLINE bool DenseGrid3D<T>::Contains(Real3 const& point) const {
  return ContainsPoint(_bounds, point);
}

template <typename T>
template <
    int kBatchSize,
    GridExtrapolation kExtrapolationType,
    bool kComputeValues,
    bool kComputeGradients>
MOCHI_FORCE_INLINE void DenseGrid3D<T>::TrilinearSampleBatch(
    NdArray<Simd<real, kBatchSize>, 3> const& points,
    Simd<T, kBatchSize>* outValues,
    NdArray<Simd<T, kBatchSize>, 3>* outGradients) const {
  using TVec = Simd<T, kBatchSize>;
  using IVec = IndexVec<kBatchSize>;
  using TVec3 = NdArray<TVec, 3>;
  using IVec3 = NdArray<IVec, 3>;

  static_assert(
      std::is_floating_point_v<T> && TVec::kIsSupported && IVec::kIsSupported,
      "Trilinear sampler only supported for floating point types with SIMD support");
  static_assert(std::is_same_v<T const, real const>, "Configuration not supported");
  static_assert(kComputeValues || kComputeGradients, "Must compute something");

  if constexpr (
      (kExtrapolationType == GridExtrapolation::Unsupported) && MOCHI_ASSERT_VERBOSE_ENABLED) {
    for (int i = 0; i < 3; ++i) {
      MOCHI_ASSERT_VERBOSE(
          AllTrue((points[i] >= _bounds.GetMin()[i]) && (points[i] <= _bounds.GetMax()[i])),
          "Point falls outside grid.");
    }
  }

  // Get grid indices and parametric coordinates in the range (0,0,0) to (1,1,1).
  TVec3 param;
  IVec3 indexLo;
  GetClampedParametricCoordsAt<kBatchSize, kExtrapolationType>(points, param, indexLo);

  // Get values at voxel coordinates. Indexing: v[x][y][z] with x,y,z ∈ {0,1}. The two corners of
  // each edge along z are adjacent in memory, so they are loaded together.
  IVec const offset = GetOffsetForIndex(indexLo[0], indexLo[1], indexLo[2]);
  T const* const data = _data.data();
  IType const strideY = _shape[2];
  IType const strideX = _shape[1] * strideY;

  TVec v000 MOCHI_NO_INIT;
  TVec v001 MOCHI_NO_INIT;
  TVec v010 MOCHI_NO_INIT;
  TVec v011 MOCHI_NO_INIT;
  TVec v100 MOCHI_NO_INIT;
  TVec v101 MOCHI_NO_INIT;
  TVec v110 MOCHI_NO_INIT;
  TVec v111 MOCHI_NO_INIT;
  LoadIndexedPairs(data, offset, v000, v001);
  LoadIndexedPairs(data + strideY, offset, v010, v011);
  LoadIndexedPairs(data + strideX, offset, v100, v101);
  LoadIndexedPairs(data + strideX + strideY, offset, v110, v111);

  // Z-direction differences. Reused for both interpolation and gradient.
  TVec const dv00dz = v001 - v000;
  TVec const dv01dz = v011 - v010;
  TVec const dv10dz = v101 - v100;
  TVec const dv11dz = v111 - v110;

  // First, interpolate along Z to get edge values.
  TVec const v00 = v000 + param[2] * dv00dz;
  TVec const v01 = v010 + param[2] * dv01dz;
  TVec const v10 = v100 + param[2] * dv10dz;
  TVec const v11 = v110 + param[2] * dv11dz;

  // Then interpolate along Y to get face values.
  TVec const v0 = v00 + param[1] * (v01 - v00);
  TVec const v1 = v10 + param[1] * (v11 - v10);

  // UpperBound and LowerBound extrapolation use each point's offset from its closest point in the
  // grid bounds, which is zero inside them. UpperBound adds the offset's norm to the values, and
  // the offset's direction gives the gradient along the axes where the point is outside the bounds.
  [[maybe_unused]] TVec3 exteriorOffset MOCHI_NO_INIT;
  [[maybe_unused]] TVec exteriorDistSqr MOCHI_NO_INIT;
  [[maybe_unused]] TVec exteriorDist MOCHI_NO_INIT;
  if constexpr (
      kExtrapolationType == GridExtrapolation::UpperBound ||
      kExtrapolationType == GridExtrapolation::LowerBound) {
    auto const minBounds = BroadcastEach<TVec>(_bounds.GetMin());
    auto const maxBounds = BroadcastEach<TVec>(_bounds.GetMax());
    exteriorOffset = points - Clamp(points, minBounds, maxBounds);
    exteriorDistSqr = NormSqr(exteriorOffset);
  }
  if constexpr (kExtrapolationType == GridExtrapolation::UpperBound) {
    exteriorDist = Sqrt(exteriorDistSqr);
  }

  if constexpr (kComputeValues) {
    // Finally interpolate along X.
    TVec values = v0 + param[0] * (v1 - v0);

    // Extrapolation outside of the grid bounds
    if constexpr (
        kExtrapolationType == GridExtrapolation::UpperBound ||
        kExtrapolationType == GridExtrapolation::LowerBound) {
      // Add additional term comprising of the distance of the point to the boundary of the grid
      MOCHI_ASSERT_VERBOSE(
          AllTrue((values >= TVec{}) || VEqual(exteriorDistSqr, TVec{})),
          "Clamped extrapolated point has negative signed distance.");

      if constexpr (kExtrapolationType == GridExtrapolation::UpperBound) {
        values += exteriorDist;
      } else {
        /**
        NOTE: A tighter lower bound is given by:

        TVec const extrDist0 = Abs(exteriorOffset[0]);
        TVec const extrDist1 = Abs(exteriorOffset[1]);
        TVec const extrDist2 = Abs(exteriorOffset[2]);
        values = Select(
            values < TVec{},
            values,
            Sqrt(
                Sqr(values) + Sqr(extrDist0) + Sqr(extrDist1) + Sqr(extrDist2) +
                TVec(2) * values * Min(extrDist0, extrDist1, extrDist2)));

        This is slightly more expensive and doesn't seem to reduce the number of culled points in
        practice.
        */

        values = Select(values < TVec{}, values, Sqrt(Sqr(values) + exteriorDistSqr));
      }
    } else {
      static_assert(
          kExtrapolationType == GridExtrapolation::Unsupported ||
              kExtrapolationType == GridExtrapolation::Clamp,
          "Extrapolation type not implemented");
    }

    MOCHI_ASSERT_VERBOSE(outValues != nullptr, "Null output values.");
    *outValues = values;
  } else {
    MOCHI_ASSERT_VERBOSE(
        outValues == nullptr, "To return values, kComputeValues must be true at compile time.");
  }

  if constexpr (kComputeGradients) {
    // Gradient computation using chain rule:
    // For f(x,y,z) = lerp_x(v0(y,z), v1(y,z), x):
    // df/dx = v1 - v0 (since v0, v1 are independent of x)
    // df/dy = (1-x) * dv0/dy + x * dv1/dy = (1-x) * (v01 - v00) + x * (v11 - v10)
    // df/dz = (1-x) * dv0/dz + x * dv1/dz
    //       = (1-x) * [(1-y) * (v001-v000) + y * (v011-v010)]
    //           + x * [(1-y) * (v101-v100) + y * (v111-v110)]

    // Gradient in parametric space (then scale by deltaInv).
    TVec const one = TVec{1};
    TVec const dfdx = v1 - v0;
    TVec const dfdy = (one - param[0]) * (v01 - v00) + param[0] * (v11 - v10);

    TVec const dfdz = (one - param[0]) * ((one - param[1]) * dv00dz + param[1] * dv01dz) +
        param[0] * ((one - param[1]) * dv10dz + param[1] * dv11dz);

    TVec3 grad = {dfdx * _deltaInv[0], dfdy * _deltaInv[1], dfdz * _deltaInv[2]};

    if constexpr (
        kExtrapolationType == GridExtrapolation::Clamp ||
        kExtrapolationType == GridExtrapolation::UpperBound) {
      // This sampler is using extrapolation.
      auto const bounds = GetBounds();
      auto const minBounds = bounds.GetMin();
      auto const maxBounds = bounds.GetMax();

      // Indicator per coordinate of the set on which to evaluate the gradient using the grid.
      TVec3 const interiorIndicator = {
          (points[0] >= minBounds[0]) & (points[0] <= maxBounds[0]),
          (points[1] >= minBounds[1]) & (points[1] <= maxBounds[1]),
          (points[2] >= minBounds[2]) & (points[2] <= maxBounds[2])};

      if constexpr (kExtrapolationType == GridExtrapolation::Clamp) {
        grad = {
            Select(interiorIndicator[0], grad[0], SimdZero<TVec>()),
            Select(interiorIndicator[1], grad[1], SimdZero<TVec>()),
            Select(interiorIndicator[2], grad[2], SimdZero<TVec>())};

      } else if constexpr (kExtrapolationType == GridExtrapolation::UpperBound) {
        // Direction from the closest point in the grid bounds. Flooring the distance at
        // kSqrtMinNormal keeps the direction's components within [-1, 1] when the squared norm of a
        // tiny offset underflows.
        TVec const exteriorDistInv = one / Max(exteriorDist, TVec{kSqrtMinNormal<T>});
        grad = {
            Select(interiorIndicator[0], grad[0], exteriorOffset[0] * exteriorDistInv),
            Select(interiorIndicator[1], grad[1], exteriorOffset[1] * exteriorDistInv),
            Select(interiorIndicator[2], grad[2], exteriorOffset[2] * exteriorDistInv)};
      }
    } else {
      static_assert(
          kExtrapolationType == GridExtrapolation::Unsupported, "Unimplemented extrapolation type");
    }

    MOCHI_ASSERT_VERBOSE(outGradients != nullptr, "Null output gradients.");
    *outGradients = grad;
  } else {
    MOCHI_ASSERT_VERBOSE(
        outGradients == nullptr,
        "To return gradients, kComputeGradients must be true at compile time.");
  }
}

} // namespace mochi
