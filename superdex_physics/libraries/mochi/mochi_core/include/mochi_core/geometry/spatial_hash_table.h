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
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>

#include <bit>
#include <cstdint>

namespace mochi {

/// A spatial hash of points, whose grid cells, cubes of edge @ref GetCellSize (twice the query
/// range) split into 2x2x2 fine cells, hash to bins. A query position's candidates are the points
/// of the 2x2x2 cells nearest it: along each axis, its own cell and the neighbor on the side of the
/// half it lies in. Its query cell is the lowest of them. The positions of a query cell fill a cube
/// of the cell size offset by half a cell, and share its 2x2x2 cells, which extend at least the
/// query range around each of them. So the candidates include every point at the position itself,
/// whose fine cell a query computes as @ref Fill does, and every point within the query range (in
/// the infinity norm) of it, except possibly one short of the range by up to about an ulp of the
/// coordinates: positions scale to fine cells by the range's rounded reciprocal.
///
/// A query can also take only the points of the 3x3x3 fine cells around a position's fine cell,
/// which lie in its 2x2x2 cells and also cover its query range (see @ref GetPointsNearFineCell).
/// Either way, hash collisions add other candidates, possibly much further.
///
/// This design was chosen over a 3x3x3 search over cells of the query range, on per-bin linked
/// lists (its predecessor) or on compact bins like these (D137930376), because sharing each 2x2x2
/// group's lookups made contact search notably faster on x86, at the cost of more code. Revisit it
/// if the tradeoffs change, e.g. if culling is introduced or if platforms or precisions with fewer
/// SIMD lanes, such as ARM or FP64, become a priority: a simpler design may then be as fast.
class SpatialHashTable {
 public:
  /// Allocates all of the table's memory, O(pointCapacity + numBins / 64), so that fills don't
  /// allocate. minNumBins is rounded up to a power of two of at least kMinNumBins. The table starts
  /// empty.
  SpatialHashTable(real queryRange, int pointCapacity, int minNumBins);

  /// The fewest bins of a table: a word of the occupancy bitmap (see kBinsPerWord), which also
  /// keeps a query's 2x2x2 cells in distinct bins (see the static_assert after kHashZ).
  static constexpr int kMinNumBins = 64;
  static_assert(IsPowerOfTwo(kMinNumBins));

  /// The fine cells of a cell, numbered by octant: bit d of a fine cell's octant is the parity of
  /// its coordinate d.
  static constexpr int kNumOctants = 2 * 2 * 2;

  /// Empties the table, keeping its memory, and fills it with numPoints points, with point indices
  /// 0 to numPoints - 1, whose positions writePositions(positions) must all write to its
  /// `Span<Real3>` positions. numPoints must not exceed the point capacity, which only debug builds
  /// check. Besides writePositions, a fill costs O(numPoints + numBins / 64).
  template <typename WritePositions>
  void Fill(int numPoints, WritePositions const& writePositions) {
    MOCHI_ASSERT_VERBOSE(
        numPoints >= 0 && numPoints <= _pointCapacity, "Exceeded capacity of spatial hash table");
    writePositions(MakeSpan(_pointPositions).subspan(0, static_cast<size_t>(numPoints)));
    _numPoints = numPoints;
    SortPoints();
  }

  /// The @ref GetBinIndex of the query cell of the given position: along each axis, the position's
  /// own cell, or the cell below it if its fine cell is the lower half.
  [[nodiscard]] MOCHI_FORCE_INLINE int GetQueryBinIndex(Real3 const& position) const {
    return GetBinOfFineCell</*kShift*/ 1>(StaticCast<Int3>(Floor(position * _inverseFineCellSize)));
  }

  /// Stores to binIndices[lane] the @ref GetQueryBinIndex of each lane's position, and to
  /// octants[lane] the octant of its fine cell.
  template <int N>
  MOCHI_FORCE_INLINE void GetQueryBinIndices(
      NdArray<Simd<real, N>, 3> const& positions,
      int* binIndices,
      uint8_t* octants) const {
    int intOctants[N] MOCHI_NO_INIT;
    GetBins</*kShift*/ 1>(positions, binIndices, intOctants);
    for (int lane = 0; lane < N; ++lane) {
      octants[lane] = static_cast<uint8_t>(intOctants[lane]);
    }
  }

  /// Returns the candidates of any position whose query cell takes the given bin, an index from
  /// @ref GetQueryBinIndex: the bin index is linear in the cell coordinates, so such cells share
  /// the bins of their 2x2x2 cells. Those 8 bins are distinct (see the static_assert after kHashZ),
  /// so each candidate appears once. The candidates are ordered by column of the 2x2x2 cells, x
  /// outer and y inner, then by bin, the lower z first, then by octant and point index. They are
  /// the first elements of buffer, which grows as needed.
  [[nodiscard]] MOCHI_FORCE_INLINE Span<int const> GetPointsNearQueryBin(
      int queryBinIndex,
      DynamicArray<int>& buffer) const {
    // A column's cells take consecutive bins (see kHashZ), so its occupied bins have consecutive
    // ranks and their points one range of slots, which a word of the occupancy bitmap gives, unless
    // the column's lower bin ends its word, as the last bin does (see kBinsPerWord). Such a column
    // takes a range per occupied bin. The others take their range even when empty, without a
    // branch: whether a column is empty is hard to predict, and the copies then loop a fixed number
    // of times.
    static_assert(kHashZ == 1);
    int begins[2 * 2 * 2] MOCHI_NO_INIT;
    int ends[2 * 2 * 2] MOCHI_NO_INIT;
    int numRanges = 0;
    auto const addRange = [&](int beginRank, int endRank) MOCHI_FORCE_INLINE_LAMBDA {
      begins[numRanges] = _binSlotBegins[beginRank];
      ends[numRanges] = _binSlotBegins[endRank];
      ++numRanges;
    };

    auto const queryBin = static_cast<unsigned int>(queryBinIndex);
    for (int dx = 0; dx < 2; ++dx) {
      for (int dy = 0; dy < 2; ++dy) {
        auto const lowerBin = static_cast<unsigned int>(GetBinIndexOfHash(
            queryBin + HashCellCoordinate(dx, kHashX) + HashCellCoordinate(dy, kHashY)));
        BinWord const& lowerBinWord = _binWords[lowerBin / kBinsPerWord];
        unsigned int const lowerBit = lowerBin % kBinsPerWord;
        if (lowerBit < kBinsPerWord - 1) {
          auto const columnOccupancy = static_cast<int>((lowerBinWord.occupancy >> lowerBit) & 3);
          int const rank = GetRank(lowerBinWord, lowerBit);
          addRange(rank, rank + (columnOccupancy & 1) + (columnOccupancy >> 1));
        } else {
          for (unsigned int const bin :
               {lowerBin, static_cast<unsigned int>(GetBinIndexOfHash(lowerBin + 1))}) {
            BinWord const& binWord = _binWords[bin / kBinsPerWord];
            if (((binWord.occupancy >> (bin % kBinsPerWord)) & 1) != 0) {
              int const rank = GetRank(binWord, bin % kBinsPerWord);
              addRange(rank, rank + 1);
            }
          }
        }
      }
    }
    return CopySlots(begins, ends, numRanges, buffer);
  }

  /// Returns the points of the 3x3x3 fine cells around the fine cell of any position with the
  /// given query bin and octant (see @ref GetQueryBinIndices): a subset of the candidates of
  /// @ref GetPointsNearQueryBin, in the same order. Along each axis, those fine cells are both
  /// halves of the 2x2x2 cell on the fine cell's side of the middle, and the half of the other cell
  /// next to the middle. They are the first elements of buffer, which grows as needed.
  [[nodiscard]] MOCHI_FORCE_INLINE Span<int const>
  GetPointsNearFineCell(int queryBinIndex, int octant, DynamicArray<int>& buffer) const {
    // The octants each of the 2x2x2 cells contributes, as a mask: along each axis, both halves
    // where the cell's offset differs from the given octant's bit, and otherwise the half next to
    // the middle. With the octant bits ordered x, y, z from the lowest, the lower halves along x, y
    // and z hold the octants 0x55, 0x33 and 0x0F. Each run of consecutive octants of a mask takes
    // one range of slots, and contiguous ranges merge, also across a column's two bins, z being the
    // highest bit. Each range holds at least one of the 27 fine cells, so there are at most 27.
    auto const getAxisOctants =
        [](int offset, int octantBit, unsigned int lowerHalf) MOCHI_FORCE_INLINE_LAMBDA {
          return offset != octantBit ? 0xFFu : (octantBit == 1 ? lowerHalf : 0xFFu & ~lowerHalf);
        };

    int begins[3 * 3 * 3] MOCHI_NO_INIT;
    int ends[3 * 3 * 3] MOCHI_NO_INIT;
    int numRanges = 0;
    auto const queryBin = static_cast<unsigned int>(queryBinIndex);
    for (int dx = 0; dx < 2; ++dx) {
      for (int dy = 0; dy < 2; ++dy) {
        for (int dz = 0; dz < 2; ++dz) {
          auto const bin = static_cast<unsigned int>(GetBinIndexOfHash(
              queryBin + HashCellCoordinate(dx, kHashX) + HashCellCoordinate(dy, kHashY) +
              HashCellCoordinate(dz, kHashZ)));
          BinWord const& binWord = _binWords[bin / kBinsPerWord];
          if (((binWord.occupancy >> (bin % kBinsPerWord)) & 1) == 0) {
            continue;
          }

          int const* const octantBegins =
              &_octantSlotBegins[kNumOctants * GetRank(binWord, bin % kBinsPerWord)];
          unsigned int const binOctants = getAxisOctants(dx, octant & 1, 0x55u) &
              getAxisOctants(dy, (octant >> 1) & 1, 0x33u) &
              getAxisOctants(dz, (octant >> 2) & 1, 0x0Fu);
          for (unsigned int bits = binOctants; bits != 0;) {
            int const firstOctant = std::countr_zero(bits);
            int const endOctant = firstOctant + std::countr_one(bits >> firstOctant);
            bits &= ~0u << endOctant;
            int const begin = octantBegins[firstOctant];
            int const end = octantBegins[endOctant];
            if (begin == end) {
              continue;
            }

            if (numRanges > 0 && ends[numRanges - 1] == begin) {
              ends[numRanges - 1] = end;
            } else {
              begins[numRanges] = begin;
              ends[numRanges] = end;
              ++numRanges;
            }
          }
        }
      }
    }
    return CopySlots(begins, ends, numRanges, buffer);
  }

  /// Integer coordinates of the grid cell, a cube of edge @ref GetCellSize, that contains the given
  /// position, as @ref Fill bins it.
  MOCHI_FORCE_INLINE Int3 GetCellCoordinates(Real3 const& point) const {
    auto const fineCell = StaticCast<Int3>(Floor(point * _inverseFineCellSize));
    return {fineCell[0] >> 1, fineCell[1] >> 1, fineCell[2] >> 1};
  }

  /// Index of the hash bin that holds the points of the given cell. Different cells can share a
  /// bin.
  MOCHI_FORCE_INLINE int GetBinIndex(Int3 const& cellCoordinates) const {
    return GetBinIndexOfHash(
        HashCellCoordinate(cellCoordinates[0], kHashX) +
        HashCellCoordinate(cellCoordinates[1], kHashY) +
        HashCellCoordinate(cellCoordinates[2], kHashZ));
  }

  /// Current number of points contained in the table.
  int GetNumPoints() const {
    return _numPoints;
  }

  /// The most points the table can hold.
  int GetCapacity() const {
    return _pointCapacity;
  }

  /// Every point within this distance (in the infinity norm) of a query position is a candidate, up
  /// to rounding (see the class comment).
  [[nodiscard]] real GetQueryRange() const {
    return _queryRange;
  }

  real GetCellSize() const {
    return 2_r * _queryRange;
  }

  /// The position of each point of the last fill, indexed by point index.
  Span<Real3 const> GetPointPositions() const {
    return MakeConstSpan(_pointPositions).subspan(0, static_cast<size_t>(_numPoints));
  }

  /// AABB for the points currently in the table. The table must be non-empty.
  Aabb GetOccupiedPointBounds() const {
    MOCHI_ASSERT(_numPoints > 0, "Spatial hash table is empty.");
    return {_occupiedPointMin, _occupiedPointMax};
  }

 private:
  /// A table's bins fill whole words of the occupancy bitmap, so its last bin ends a word.
  static constexpr unsigned int kBinsPerWord = 64;
  static_assert(kMinNumBins % kBinsPerWord == 0);

  /// Word w of the occupancy bitmap, for bins 64 w to 64 w + 63: bit i of occupancy is set when bin
  /// 64 w + i holds points, and firstRank is the number of occupied bins below bin 64 w. The rank
  /// of an occupied bin, the number of occupied bins below it, indexes the first slots of its
  /// octants.
  struct BinWord {
    uint64_t occupancy;
    int firstRank;
  };

  /// A point's bin and octant, which SortPoints replaces, once it has ranked the occupied bins,
  /// with its key, kNumOctants times its bin's rank plus its octant, and its offset among the
  /// points of its key: the number of them with lower point indices.
  struct BinnedPoint {
    int key;
    int offset;
  };

  /// The point indices CopySlots copies at a time, a register of them, and so the padding of the
  /// slots and of its output.
  static constexpr int kCopySize = Simd<int>::kSize;

  /// Bounds and bins the points whose positions Fill wrote, and sorts them into the slots by bin,
  /// then by octant, then by point index.
  void SortPoints();

  /// The @ref GetBinIndex of the cell that holds the fine cell kShift fine cells below the given
  /// one along each axis: coordinates (fineCell - kShift) >> 1, computed so that they don't
  /// overflow.
  template <int kShift>
  MOCHI_FORCE_INLINE int GetBinOfFineCell(Int3 const& fineCell) const {
    static_assert(kShift == 0 || kShift == 1);
    auto const cell = [&](int d) MOCHI_FORCE_INLINE_LAMBDA {
      return (fineCell[d] >> 1) - (kShift & ~fineCell[d] & 1);
    };
    return GetBinIndex(Int3{cell(0), cell(1), cell(2)});
  }

  /// Stores to bins[lane] the @ref GetBinIndex of the cell that holds the fine cell kShift fine
  /// cells below the one of each lane's position: the lane's own cell with kShift = 0, and its
  /// query cell with kShift = 1. Stores to octants[lane] the octant of the lane's fine cell, of
  /// half the cell size.
  template <int kShift, int N>
  MOCHI_FORCE_INLINE void
  GetBins(NdArray<Simd<real, N>, 3> const& positions, int* bins, int* octants) const {
    static_assert(kShift == 0 || kShift == 1);
    NdArray<Simd<real, N>, 3> const fineCells =
        Floor(positions * Broadcast<Simd<real, N>>(_inverseFineCellSize));
    using VI = Simd<int, N>;
    if constexpr (VI::kIsSupported && !VI::kIsEmulated) {
      // Native int lanes wrap on overflow, like GetBinIndex's unsigned ints, so the cells of a
      // vector hash at once. The emulator's lanes are C++ ints, whose overflow is undefined.
      auto const intFineCells = StaticCast<NdArray<VI, 3>>(fineCells);
      auto const cell = [&](int d) MOCHI_FORCE_INLINE_LAMBDA {
        return ShiftRight<1>(intFineCells[d] - Broadcast<VI>(kShift));
      };

      static_assert(kHashZ == 1);
      Store(
          bins,
          (cell(0) * Broadcast<VI>(std::bit_cast<int>(kHashX)) +
           cell(1) * Broadcast<VI>(std::bit_cast<int>(kHashY)) + cell(2)) &
              Broadcast<VI>(static_cast<int>(_binIndexMask)));

      VI const one = Broadcast<VI>(1);
      Store(
          octants,
          (intFineCells[0] & one) | ((intFineCells[1] & one) << 1) |
              ((intFineCells[2] & one) << 2));
    } else {
      // Without native int lanes, the fine cells are converted lane by lane, as Int3 does.
      real laneFineCells[3][N] MOCHI_NO_INIT;
      for (int d = 0; d < 3; ++d) {
        Store(laneFineCells[d], fineCells[d]);
      }
      for (int lane = 0; lane < N; ++lane) {
        Int3 const fineCell{
            static_cast<int>(laneFineCells[0][lane]),
            static_cast<int>(laneFineCells[1][lane]),
            static_cast<int>(laneFineCells[2][lane])};
        bins[lane] = GetBinOfFineCell<kShift>(fineCell);
        octants[lane] = (fineCell[0] & 1) | ((fineCell[1] & 1) << 1) | ((fineCell[2] & 1) << 2);
      }
    }
  }

  /// Copies the point indices in the given slot ranges, in order, to the first elements of buffer,
  /// which grows as needed, and returns them.
  MOCHI_FORCE_INLINE Span<int const>
  CopySlots(int const* begins, int const* ends, int numRanges, DynamicArray<int>& buffer) const {
    int numPoints = 0;
    for (int k = 0; k < numRanges; ++k) {
      numPoints += ends[k] - begins[k];
    }

    // Copy each range kCopySize point indices at a time, at least once: a copy covers a range of up
    // to kCopySize points. Copies can read past a range's slots, into the next ones or the slots'
    // padding, and write past a range's points, onto the next range's, which its copies then
    // overwrite, or into the buffer's padding. The buffer's contents are dead, so it grows without
    // copying them.
    if (isize(buffer) < numPoints + kCopySize) {
      buffer.clear();
      buffer.resize_noinit(numPoints + kCopySize);
    }
    int* const points = buffer.data();
    int numCopied = 0;
    for (int k = 0; k < numRanges; ++k) {
      int const* const slots = _slotPointIndices.data() + begins[k];
      int const count = ends[k] - begins[k];
      int copied = 0;
      do {
        Store(points + numCopied + copied, Load<Simd<int>>(slots + copied));
        copied += kCopySize;
      } while (copied < count);
      numCopied += count;
    }
    return {points, static_cast<size_t>(numPoints)};
  }

  MOCHI_FORCE_INLINE static unsigned int HashCellCoordinate(
      int cellCoordinate,
      unsigned int multiplier) {
    return static_cast<unsigned int>(cellCoordinate) * multiplier;
  }

  /// The bin index of a sum of hashes, which makes it linear in the cell coordinates, modulo the
  /// number of bins: the queries rely on this (see the static_assert after kHashZ).
  MOCHI_FORCE_INLINE int GetBinIndexOfHash(unsigned int hash) const {
    return static_cast<int>(hash & _binIndexMask);
  }

  /// The number of occupied bins below the bin of the given bit of a word: its rank if it is
  /// occupied.
  MOCHI_FORCE_INLINE static int GetRank(BinWord const& binWord, unsigned int bit) {
    return binWord.firstRank + std::popcount(binWord.occupancy & ((uint64_t{1} << bit) - 1));
  }

  /// Teschner et al.'s multipliers 73856093, 19349663 and 83492791, times the inverse of 83492791
  /// modulo 2^32, which relabels the bins without changing which cells share them. With kHashZ = 1,
  /// the z-neighbors of a cell take consecutive bins modulo the number of bins, which
  /// GetPointsNearQueryBin gathers a column at a time.
  static constexpr unsigned int kHashX = 2888287371u;
  static constexpr unsigned int kHashY = 2056877657u;
  static constexpr unsigned int kHashZ = 1u;

  // The bin indices of two of a query's 2x2x2 cells differ by dx * kHashX + dy * kHashY +
  // dz * kHashZ modulo the number of bins, for some dx, dy and dz in [-1, 1], not all zero. That's
  // never a multiple of kMinNumBins, so with a power of two of at least kMinNumBins bins, the 2x2x2
  // cells take distinct bins.
  static_assert([] {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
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

  real _queryRange = {};
  real _inverseFineCellSize = {};
  int _pointCapacity = 0;
  int _numPoints = 0;
  unsigned int _binIndexMask = 0;
  Real3 _occupiedPointMin = kInf3;
  Real3 _occupiedPointMax = -kInf3;
  DynamicArray<BinWord> _binWords;

  /// Entry kNumOctants r + o is the first slot of octant o of the occupied bin of rank r, and the
  /// entry after the last occupied bin's is the number of points.
  DynamicArray<int> _octantSlotBegins;

  /// Entry r is the first slot of the occupied bin of rank r, entry kNumOctants r of
  /// _octantSlotBegins, in an array of its own so that a 2x2x2 gather reads nearby entries.
  DynamicArray<int> _binSlotBegins;

  /// The point index in each slot, padded by kCopySize. Zeroed at construction, so that the copies
  /// of CopySlots past the points read initialized slots.
  DynamicArray<int> _slotPointIndices;

  /// Indexed by point index.
  DynamicArray<BinnedPoint> _binnedPoints;
  DynamicArray<Real3> _pointPositions;
};

} // namespace mochi
