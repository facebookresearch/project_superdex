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

#include <mochi_core/geometry/spatial_hash_table.h>

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/vmatrix.h>

#include <algorithm>
#include <numeric>

namespace mochi {

[[nodiscard]] static int RoundNumBins(int minNumBins) {
  MOCHI_ASSERT_VERBOSE(minNumBins > 0, "Minimum number of bins must be positive.");
  return NextPowerOfTwo(Max(minNumBins, SpatialHashTable::kMinNumBins));
}

SpatialHashTable::SpatialHashTable(real queryRange, int pointCapacity, int minNumBins)
    : _queryRange(queryRange),
      _inverseFineCellSize(1_r / queryRange),
      _pointCapacity(pointCapacity),
      _numPoints(0),
      _binIndexMask(RoundNumBins(minNumBins) - 1),
      _slotPointIndices(_pointCapacity + kCopySize, 0) {
  int const numBins = static_cast<int>(_binIndexMask) + 1;
  int const maxNumOccupiedBins = Min(_pointCapacity, numBins);
  _binWords.resize_noinit(numBins / kBinsPerWord);
  _octantSlotBegins.resize_noinit(kNumOctants * maxNumOccupiedBins + 1);
  _binSlotBegins.resize_noinit(maxNumOccupiedBins + 1);
  _binnedPoints.resize_noinit(_pointCapacity);
  _pointPositions.resize_noinit(_pointCapacity);
  Fill(0, [](Span<Real3> /*positions*/) {});
}

void SpatialHashTable::SortPoints() {
  for (BinWord& binWord : _binWords) {
    binWord.occupancy = 0;
  }

  // Bound the points a vector at a time, and bin and mark them by their fine cells, which give both
  // their cells and their octants. The last vector's lanes past the points repeat the last point.
  using V = Simd<real>;
  int const numPoints = _numPoints;
  NdArray<V, 3> lower = BroadcastEach<V>(kInf3);
  NdArray<V, 3> upper = BroadcastEach<V>(-kInf3);
  for (int first = 0; first < numPoints; first += V::kSize) {
    NdArray<V, 3> positions MOCHI_NO_INIT;
    if (first + V::kSize <= numPoints) {
      LoadTransposed(&_pointPositions[first][0], positions);
    } else {
      NdArray<real, V::kSize, 3> lastPoints MOCHI_NO_INIT;
      for (int lane = 0; lane < V::kSize; ++lane) {
        lastPoints[lane] = _pointPositions[Min(first + lane, numPoints - 1)];
      }
      LoadTransposed(&lastPoints[0][0], positions);
    }
    lower = Min(lower, positions);
    upper = Max(upper, positions);

    int bins[V::kSize] MOCHI_NO_INIT;
    int octants[V::kSize] MOCHI_NO_INIT;
    GetBins</*kShift*/ 0>(positions, bins, octants);
    int const numLanes = Min(V::kSize, numPoints - first);
    for (int lane = 0; lane < numLanes; ++lane) {
      auto const bin = static_cast<unsigned int>(bins[lane]);
      // Its bin and octant, which the counting below replaces with its key and offset.
      _binnedPoints[first + lane] = {bins[lane], octants[lane]};
      _binWords[bin / kBinsPerWord].occupancy |= uint64_t{1} << (bin % kBinsPerWord);
    }
  }
  for (int d = 0; d < 3; ++d) {
    _occupiedPointMin[d] = HMin(lower[d]);
    _occupiedPointMax[d] = HMax(upper[d]);
  }

  int numOccupiedBins = 0;
  for (BinWord& binWord : _binWords) {
    binWord.firstRank = numOccupiedBins;
    numOccupiedBins += std::popcount(binWord.occupancy);
  }

  // Count the points of each key, recording each point's offset among them, then give the keys
  // consecutive slots in key order: bin order, then octant order. A point's offset is its key's
  // count of points before it, so the scatter writes each slot independently.
  int const numKeys = kNumOctants * numOccupiedBins;
  int* const slotBegins = _octantSlotBegins.data();
  std::fill_n(slotBegins, numKeys + 1, 0);
  for (BinnedPoint& binnedPoint :
       MakeSpan(_binnedPoints).subspan(0, static_cast<size_t>(numPoints))) {
    auto const bin = static_cast<unsigned int>(binnedPoint.key);
    int const octant = binnedPoint.offset;
    binnedPoint.key =
        kNumOctants * GetRank(_binWords[bin / kBinsPerWord], bin % kBinsPerWord) + octant;
    binnedPoint.offset = slotBegins[binnedPoint.key + 1]++;
  }
  std::partial_sum(slotBegins, slotBegins + numKeys + 1, slotBegins);
  for (int rank = 0; rank <= numOccupiedBins; ++rank) {
    _binSlotBegins[rank] = slotBegins[kNumOctants * rank];
  }

  for (int pointIndex = 0; pointIndex < numPoints; ++pointIndex) {
    BinnedPoint const& binnedPoint = _binnedPoints[pointIndex];
    _slotPointIndices[slotBegins[binnedPoint.key] + binnedPoint.offset] = pointIndex;
  }
}

} // namespace mochi
