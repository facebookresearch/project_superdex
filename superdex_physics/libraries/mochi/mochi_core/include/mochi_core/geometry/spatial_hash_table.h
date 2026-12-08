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

#include <mochi_core/geometry/aabb.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/span.h>

#include <bit>
#include <cstdint>
#include <type_traits>

namespace mochi {

class SpatialHashTable {
 public:
  // This is the only dynamic memory allocation for SpatialHashTable. minNumBins is rounded up to
  // the next power of two, and to at least kMinNumBins. As long as the maximum point capacity and
  // rounded number of bins don't need to change, the structure can be reset and repopulated with no
  // new dynamic allocations.
  SpatialHashTable(real cellSize, int pointCapacity, int minNumBins);

  // The fewest bins of a table, the smallest power of two above the 27 cells of a 3x3x3 stencil.
  // The cells of a stencil take distinct bins (see the static_assert after kHashZ).
  static constexpr int kMinNumBins = 32;
  static_assert(IsPowerOfTwo(kMinNumBins));

  // This maintains the original memory allocation for the pointCapacity given at construction, but
  // resets the state to contain no points. The cost is bounded by the number of points, and is
  // independent of the number of bins (i.e., this operation remains efficient at arbitrarily-small
  // load factors).
  void Reset();

  // This adds a point, with the assumption that no other point with the given pointIndex is
  // contained. The pointIndex must be less than the point capacity. This only checks whether
  // capacity is exceeded in debug builds. This operation is always O(1), even if many points hash
  // to the same bin. The point's position is kept: see @ref GetPointPositions.
  void AddPoint(int pointIndex, Real3 const& point);

  // This iterates over a collection of points that contains AT LEAST all points within a distance
  // _cellSize (in the infinity norm) of the given position.  It is possible that some points it
  // iterates over are further away (and possibly much further in the case of hash collisions), but
  // it is left to the callback to decide what to do with those. The callback must leave the table
  // unchanged.
  template <typename CallbackType>
  void IteratePointsNearPosition(Real3 const& position, CallbackType&& callback) const {
    IteratePointsNearCell(GetCellCoordinates(position), callback);
  }

  // This iterates over the same points, in the same order, as @ref IteratePointsNearPosition does
  // for any position in the given cell, and has the same requirement on the callback.
  template <typename CallbackType>
  MOCHI_FORCE_INLINE void IteratePointsNearCell(
      Int3 const& centerCellCoordinates,
      CallbackType&& callback) const {
    IteratePointsNearBin(GetBinIndex(centerCellCoordinates), callback);
  }

  // The bin index is linear in the cell coordinates, so cells that share a bin share the bins of
  // their stencils. This iterates over the same points, in the same order, as
  // @ref IteratePointsNearCell does for any cell in the given bin, an index from @ref GetBinIndex,
  // and has the same requirement on the callback.
  template <typename CallbackType>
  void IteratePointsNearBin(int centerBinIndex, CallbackType&& callback) const {
    // Iterate the 3x3x3 grid-cell stencil centered at a cell of the given bin: the bin of each
    // stencil cell is the center bin plus the hash of the cell's offset from the center.
    auto const centerBin = static_cast<unsigned int>(centerBinIndex);
    unsigned int constexpr kXOffsetHashes[3] = {0u - kHashX, 0u, kHashX};
    unsigned int constexpr kYOffsetHashes[3] = {0u - kHashY, 0u, kHashY};
    unsigned int constexpr kZOffsetHashes[3] = {0u - kHashZ, 0u, kHashZ};

    // The 27 cells take distinct bins (see the static_assert after kHashZ), so no point is visited
    // twice. Read the head of each of the 27 bins (its first point, or kSentinelIndex if it is
    // empty) and set a bit per non-empty bin, then walk only those bins, lowest bit first, i.e. in
    // stencil order. Whether a bin is empty is hard to predict, so a branch per bin would often
    // mispredict.
    //
    // TODO: Explore loading each stencil column's 3 consecutive bin heads with one vector.
    int stencilBinHeads[3 * 3 * 3] MOCHI_NO_INIT;
    uint32_t nonEmptyBinMask = 0; // Bit i is set when the bin of stencil cell i holds points.
    int stencilIndex = 0;
    for (unsigned int const xOffsetHash : kXOffsetHashes) {
      for (unsigned int const yOffsetHash : kYOffsetHashes) {
        for (unsigned int const zOffsetHash : kZOffsetHashes) {
          int const binHead =
              _binHeads[GetBinIndexOfHash(centerBin + xOffsetHash + yOffsetHash + zOffsetHash)];
          stencilBinHeads[stencilIndex] = binHead;
          nonEmptyBinMask |= static_cast<uint32_t>(binHead != kSentinelIndex) << stencilIndex;
          ++stencilIndex;
        }
      }
    }

    // Read _binLists.data() once: the compiler can't tell that the callback leaves the table
    // unchanged.
    int const* const binLists = _binLists.data();
    for (uint32_t bits = nonEmptyBinMask; bits != 0; bits &= bits - 1) {
      for (int pointIndex = stencilBinHeads[std::countr_zero(bits)]; pointIndex != kSentinelIndex;
           pointIndex = binLists[pointIndex]) {
        callback(pointIndex);
      }
    }
  }

  // Integer coordinates of the grid cell, a cube of edge @ref GetCellSize, that contains the given
  // position.
  MOCHI_FORCE_INLINE Int3 GetCellCoordinates(Real3 const& point) const {
    return StaticCast<Int3>(Floor(point / _cellSize));
  }

  // Index of the hash bin that holds the points of the given cell. Different cells can share a bin.
  MOCHI_FORCE_INLINE int GetBinIndex(Int3 const& cellCoordinates) const {
    return GetBinIndexOfHash(
        HashCellCoordinate(cellCoordinates[0], kHashX) +
        HashCellCoordinate(cellCoordinates[1], kHashY) +
        HashCellCoordinate(cellCoordinates[2], kHashZ));
  }

  // Stores to binIndices[lane] the @ref GetBinIndex of the @ref GetCellCoordinates of each lane's
  // position.
  template <int N>
  MOCHI_FORCE_INLINE void GetBinIndices(NdArray<Simd<real, N>, 3> const& positions, int* binIndices)
      const {
    // Cells are ints, as in Int3: converted in int lanes where the vector width has them, and
    // otherwise lane by lane, as in GetCellCoordinates.
    using Cell = std::conditional_t<Simd<int, N>::kIsSupported, int, real>;
    NdArray<Simd<Cell, N>, 3> const cells = StaticCast<NdArray<Simd<Cell, N>, 3>>(
        Floor(positions / Broadcast<Simd<real, N>>(_cellSize)));
    Cell laneCells[3][N] MOCHI_NO_INIT;
    for (int d = 0; d < 3; ++d) {
      Store(laneCells[d], cells[d]);
    }

    // TODO: Explore hashing a vector of cells at a time, which needs the SIMD library to guarantee
    // that integer lanes wrap on overflow.
    for (int lane = 0; lane < N; ++lane) {
      binIndices[lane] = GetBinIndex(
          Int3{
              static_cast<int>(laneCells[0][lane]),
              static_cast<int>(laneCells[1][lane]),
              static_cast<int>(laneCells[2][lane])});
    }
  }

  // Current number of points contained in the table.
  int GetNumPoints() const {
    return _numPoints;
  }

  // This is the number of points that can be added.
  int GetCapacity() const {
    return _pointCapacity;
  }

  real GetCellSize() const {
    return _cellSize;
  }

  // The position of each point added since the last @ref Reset, indexed by point index.
  Span<Real3 const> GetPointPositions() const {
    return _pointPositions;
  }

  // AABB for the points currently in the table. The table must be non-empty.
  Aabb GetOccupiedPointBounds() const {
    MOCHI_ASSERT(_numPoints > 0, "Spatial hash table is empty.");
    return {_occupiedPointMin, _occupiedPointMax};
  }

 private:
  void AddPointToBin(int pointIndex, int binIndex);

  MOCHI_FORCE_INLINE static unsigned int HashCellCoordinate(
      int cellCoordinate,
      unsigned int multiplier) {
    return static_cast<unsigned int>(cellCoordinate) * multiplier;
  }

  // The bin index of a sum of hashes, which makes it linear in the cell coordinates, modulo the
  // number of bins: the stencil walk of IteratePointsNearBin relies on this (see the static_assert
  // after kHashZ).
  MOCHI_FORCE_INLINE int GetBinIndexOfHash(unsigned int hash) const {
    return static_cast<int>(hash & _binIndexMask);
  }

  MOCHI_FORCE_INLINE void ExpandOccupiedPointBounds(Real3 const& point) {
    _occupiedPointMin = Min(_occupiedPointMin, point);
    _occupiedPointMax = Max(_occupiedPointMax, point);
  }

  // Teschner et al.'s multipliers 73856093, 19349663 and 83492791, times the inverse of 83492791
  // modulo 2^32, which relabels the bins without changing which cells share them. With kHashZ = 1,
  // the z-neighbors of a cell take consecutive bins modulo the number of bins, whose heads usually
  // share a cache line.
  static constexpr unsigned int kHashX = 2888287371u;
  static constexpr unsigned int kHashY = 2056877657u;
  static constexpr unsigned int kHashZ = 1u;

  // The bin indices of two cells of a stencil differ by dx * kHashX + dy * kHashY + dz * kHashZ
  // modulo the number of bins, for some dx, dy and dz in [-2, 2], not all zero. That's never a
  // multiple of kMinNumBins, so with a power of two of at least kMinNumBins bins, the cells of a
  // stencil take distinct bins.
  static_assert([] {
    for (int dx = -2; dx <= 2; ++dx) {
      for (int dy = -2; dy <= 2; ++dy) {
        for (int dz = -2; dz <= 2; ++dz) {
          unsigned int const binDifference = static_cast<unsigned int>(dx) * kHashX +
              static_cast<unsigned int>(dy) * kHashY + static_cast<unsigned int>(dz) * kHashZ;
          if ((dx != 0 || dy != 0 || dz != 0) && binDifference % kMinNumBins == 0) {
            return false;
          }
        }
      }
    }
    return true;
  }());

  real _cellSize = {};
  int _pointCapacity = 0;
  int _numPoints = 0;
  int _numBins = 0;
  unsigned int _binIndexMask = 0;
  Real3 _occupiedPointMin = kInf3;
  Real3 _occupiedPointMax = -kInf3;
  DynamicArray<int> _binHeads;
  DynamicArray<int> _binLists;
  DynamicArray<int> _activeBins;
  DynamicArray<Real3> _pointPositions;
};

} // namespace mochi
