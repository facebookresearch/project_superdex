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

// Reverse include for intellisense
#include "array_utils.h"

#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/hash_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/profile.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

namespace mochi {

// NOTE: Many of the vertical operations in this header are simple enough that using scalar
// arithmetic and letting the compiler optimize them is faster than using explicit SIMD instructions
// (even with batching to hide latency), both with MSVC and Clang.

// Minimum number of values to compute per task for operations that are FAST (add, sub, etc...).
// This number is relatively large so that each task has a meaningful amount of work to do (shooting
// for at least 50 microseconds each)
int constexpr kMinPerTaskFast = 8 * 1024; // TODO: Current value is smaller than optimal.

template <typename T, typename SZ>
inline void ArrayPlusEquals(Span<T, SZ> dst, Span<T const, SZ> valuesToAddToDst) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(dst.size() == valuesToAddToDst.size(), "Inconsistent sizes.");
  ParallelForRange(
      "PlusEquals", 0, dst.size(), kMinPerTaskFast, INT_MAX, [&](int iBegin, int iEnd) {
        for (int i = iBegin; i < iEnd; ++i) {
          dst[i] += valuesToAddToDst[i];
        }
      });
}

template <typename T, typename SZ>
inline void ArrayMinusEquals(Span<T, SZ> dst, Span<T const, SZ> valuesToSubToDst) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(dst.size() == valuesToSubToDst.size(), "Inconsistent sizes.");
  ParallelForRange(
      "MinusEquals", 0, dst.size(), kMinPerTaskFast, INT_MAX, [&](int iBegin, int iEnd) {
        for (int i = iBegin; i < iEnd; ++i) {
          dst[i] -= valuesToSubToDst[i];
        }
      });
}

template <typename T, typename SZ>
inline void ArrayMulEquals(Span<T, SZ> dst, Span<T const, SZ> valuesToMulToDst) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(dst.size() == valuesToMulToDst.size(), "Inconsistent sizes.");
  ParallelForRange("MulEquals", 0, dst.size(), kMinPerTaskFast, INT_MAX, [&](int iBegin, int iEnd) {
    for (int i = iBegin; i < iEnd; ++i) {
      dst[i] *= valuesToMulToDst[i];
    }
  });
}

template <typename T, typename SZ>
inline void ArrayMulEquals(Span<T, SZ> dst, T alpha) {
  MOCHI_PROFILE_SCOPE();
  ParallelForRange(
      "MulAlphaEquals", 0, dst.size(), kMinPerTaskFast, INT_MAX, [&](int iBegin, int iEnd) {
        for (int i = iBegin; i < iEnd; ++i) {
          dst[i] *= alpha;
        }
      });
}

template <typename T, typename SZ>
inline void ArrayInverts(Span<T, SZ> dst) {
  MOCHI_PROFILE_SCOPE();
  ParallelForRange("Inverts", 0, isize(dst), kMinPerTaskFast, INT_MAX, [&](int iBegin, int iEnd) {
    for (int i = iBegin; i < iEnd; ++i) {
      dst[i] = T(1) / dst[i];
    }
  });
}

template <typename T, typename SZ>
inline void ArrayAdd(Span<T, SZ> dst, Span<T const, SZ> a, Span<T const, SZ> b) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(dst.size() == a.size() && dst.size() == b.size(), "Inconsistent sizes.");
  ParallelForRange("Add", 0, isize(dst), kMinPerTaskFast, INT_MAX, [&](int iBegin, int iEnd) {
    for (int i = iBegin; i < iEnd; ++i) {
      dst[i] = a[i] + b[i];
    }
  });
}

template <typename T>
inline void ArrayAdd(Span<NdArray<T, 3>> dst, Span<NdArray<T, 3> const> a, NdArray<T, 3> const& b) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(dst.size() == a.size());
  if (dst.size() == 0) {
    return;
  }
  // Instead of adding 3 values at a time, we add blocks of 12 values (4 NdArray<T, 3> packed into a
  // Simd<T,12>). For the right-hand size, we pack 4 copies of b into a Simd<T, 12>.
  using V = Simd<T, 12>;
  V vb = {b[0], b[1], b[2], b[0], b[1], b[2], b[0], b[1], b[2], b[0], b[1], b[2]};
  int constexpr kCoordsPerBlock = 4;
  int const numBlocks = isize(dst) / kCoordsPerBlock;
  T* out = dst[0].data();
  T const* in = a[0].data();
  ParallelForN("Add", numBlocks, kMinPerTaskFast, [&](int i) {
    int offset = i * V::kSize;
    Store(out + offset, Load<V>(in + offset) + vb);
  });
  for (int i = numBlocks * kCoordsPerBlock; i < isize(dst); ++i) {
    dst[i] = a[i] + b;
  }
}

template <typename T, typename SZ>
inline void ArraySub(Span<T, SZ> dst, Span<T const, SZ> a, Span<T const, SZ> b) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(dst.size() == a.size() && dst.size() == b.size(), "Inconsistent sizes.");
  ParallelForRange("Sub", 0, dst.size(), kMinPerTaskFast, INT_MAX, [&](int iBegin, int iEnd) {
    for (int i = iBegin; i < iEnd; ++i) {
      dst[i] = a[i] - b[i];
    }
  });
}

template <int N, typename T>
inline void ArrayGetTriples(T const* src, Span<int const> const& indices, T* dst) {
  if constexpr (N != krylov::kDynamic) {
    int const* indicesData = indices.data();
    static_assert(N >= 0, "Requires a non-negative number of values");
    static_assert((N % 3) == 0, "Requires value triples");
#if MOCHI_ASSERT_VERBOSE_ENABLED
    for (int i = 0; i < N; i += 3) {
      MOCHI_ASSERT_VERBOSE(
          indicesData[i + 1] == indicesData[i] + 1, "Requires consecutive indices in groups of 3");
      MOCHI_ASSERT_VERBOSE(
          indicesData[i + 2] == indicesData[i] + 2, "Requires consecutive indices in groups of 3");
    }
#endif
    using V = Simd<T, 4>;
    if constexpr (N == 12) {
      // Special case for 3D tetrahedrons
      Store(dst + 0, Load<3, V>(src + indicesData[0]));
      Store(dst + 3, Load<3, V>(src + indicesData[3]));
      Store(dst + 6, Load<3, V>(src + indicesData[6]));
      Store<3>(dst + 9, Load<3, V>(src + indicesData[9]));
    } else {
      for (int i = 0; i < N; i += 3) {
        int const ii = indicesData[i];
        Store<3>(dst, Load<3, V>(src + ii));
        dst += 3;
      }
    }
  } else {
    int const n = isize(indices);
    MOCHI_ASSERT_VERBOSE((n % 3) == 0, "Requires value triples");
    for (int i = 0; i < n; i += 3) {
      Store<3>(dst, Load<3, Simd<T, 4>>(src + indices[i]));
      dst += 3;
    }
  }
}

namespace details {

// Return x * c0 + y * c1 + z * c2. The compiler cannot contract an explicit MulAdd or a product
// that feeds one, so this rounds the same in every loop, call site, and element type.
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE V FusedDot3(V x, V y, V z, V c0, V c1, V c2) {
  return MulAdd(z, c2, MulAdd(x, c0, y * c1));
}

} // namespace details

template <typename V>
MOCHI_FORCE_INLINE NdArray<V, 3> RotateVectorsBatch(
    NdArray<V, 3> const& src,
    NdArray<V, 3, 3> const& rotT) {
  return NdArray<V, 3>{
      details::FusedDot3(src[0], src[1], src[2], rotT[0][0], rotT[1][0], rotT[2][0]),
      details::FusedDot3(src[0], src[1], src[2], rotT[0][1], rotT[1][1], rotT[2][1]),
      details::FusedDot3(src[0], src[1], src[2], rotT[0][2], rotT[1][2], rotT[2][2])};
}

template <typename V>
MOCHI_FORCE_INLINE NdArray<V, 3> TransformPointsBatch(
    NdArray<V, 3> const& src,
    NdArray<V, 3, 3> const& rotT,
    NdArray<V, 3> const& trans) {
  return RotateVectorsBatch(src, rotT) + trans;
}

// This overload takes a TRANSPOSED 4x4 matrix
template <bool kSingleThreaded = false, typename T>
inline void ArrayTransformPoints_MatT(
    Span<NdArray<T, 3>> dst,
    Span<NdArray<T, 3> const> src,
    NdArray<Simd<T, 4>, 4> const& matT) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(dst.size() == src.size());
  int const count = isize(src);
  if (count == 0) {
    return;
  }
  auto forRange = [&](int iBegin, int iEnd) {
    using V = Simd<T>;
    // Benchmarking shows no benefit to larger-than-native batch sizes for both NEON and AVX2.
    int constexpr kBatchSize = Simd<T>::kSize;
    // Vectorize rotation and translation. Ignore the right column of the matrix.
    auto const rotT = Broadcast3x3<V>(matT); // 3x3xN
    auto const trans = Broadcast3<V>(matT[3]); // 3xN
    // Local spans stay in registers. Reading them through the captures reloads them after stores.
    auto const srcLocal = src;
    auto const dstLocal = dst;
    int i = iBegin;
    for (; i + kBatchSize <= iEnd; i += kBatchSize) {
      NdArray<V, 3> pt;
      LoadTransposed(&srcLocal[i][0], pt);
      StoreTransposed(&dstLocal[i][0], TransformPointsBatch(pt, rotT, trans));
    }
    // Process the tail as a partial batch, so every point's result is independent of its index.
    if (i < iEnd) {
      NdArray<V, 3> pt;
      LoadTransposed(&srcLocal[i][0], pt, iEnd - i);
      StoreTransposed(&dstLocal[i][0], TransformPointsBatch(pt, rotT, trans), iEnd - i);
    }
  };
  if constexpr (kSingleThreaded) {
    forRange(0, count);
  } else {
    int constexpr kMinPerTask = 8 * 1024;
    ParallelForRange("TransformPoints", 0, count, kMinPerTask, INT_MAX, forRange);
  }
}

template <bool kSingleThreaded, typename T>
inline void ArrayTransformPoints(
    Span<NdArray<T, 3>> dst,
    Span<NdArray<T, 3> const> src,
    TransformSRT const& transform) {
  using VMatrix4x4t = NdArray<Simd<T, 4>, 4>;
  ArrayTransformPoints_MatT<kSingleThreaded>(
      dst,
      src,
      StaticCast<VMatrix4x4t>(
          ToVMatrix4x4Transpose(transform))); // Cast scalars from real to T (if different)
}

// This overload takes a TRANSPOSED matrix
template <bool kSingleThreaded, typename T>
inline void ArrayTransformDisplacements_MatT(
    Span<NdArray<T, 3>> dstDisplacements,
    Span<NdArray<T, 3> const> srcDisplacements,
    Span<NdArray<T, 3> const> refCoords,
    NdArray<Simd<T, 4>, 4> const& matT) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(dstDisplacements.size() == srcDisplacements.size());
  MOCHI_ASSERT(dstDisplacements.size() == refCoords.size());
  int const count = isize(refCoords);
  if (count == 0) {
    return;
  }
  auto forRange = [&](int iBegin, int iEnd) {
    using V = Simd<T>;
    // Benchmarking shows no benefit to larger-than-native batch sizes for both NEON and AVX2.
    int constexpr kBatchSize = Simd<T>::kSize;
    // Vectorize rotation and translation. Ignore the right column of the matrix.
    auto const rotT = Broadcast3x3<V>(matT); // 3x3xN
    auto const trans = Broadcast3<V>(matT[3]); // 3xN
    // Local spans stay in registers. Reading them through the captures reloads them after stores.
    auto const refLocal = refCoords;
    auto const srcLocal = srcDisplacements;
    auto const dstLocal = dstDisplacements;
    int i = iBegin;
    for (; i + kBatchSize <= iEnd; i += kBatchSize) {
      NdArray<V, 3> ref, pt;
      LoadTransposed(&refLocal[i][0], ref);
      LoadTransposed(&srcLocal[i][0], pt);
      StoreTransposed(&dstLocal[i][0], TransformPointsBatch(pt + ref, rotT, trans) - ref);
    }
    // Process the tail as a partial batch, so every point's result is independent of its index.
    if (i < iEnd) {
      NdArray<V, 3> ref, pt;
      LoadTransposed(&refLocal[i][0], ref, iEnd - i);
      LoadTransposed(&srcLocal[i][0], pt, iEnd - i);
      StoreTransposed(&dstLocal[i][0], TransformPointsBatch(pt + ref, rotT, trans) - ref, iEnd - i);
    }
  };
  if constexpr (kSingleThreaded) {
    forRange(0, count);
  } else {
    int constexpr minPerTask = 8 * 1024;
    ParallelForRange("TransformDisplacements", 0, count, minPerTask, INT_MAX, forRange);
  }
}

// This overload takes a TRANSPOSED matrix
template <bool kSingleThreaded, typename T>
inline void ArrayTransformDisplacements_MatT(
    ColumnVectorView<T> dstDisplacements,
    ColumnVectorView<T const> srcDisplacements,
    ColumnVectorView<T const> refCoordsFlat,
    NdArray<Simd<T, 4>, 4> const& matT) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(
      (dstDisplacements.Rows() == srcDisplacements.Rows()) &&
          (dstDisplacements.Rows() == refCoordsFlat.Rows()),
      "Size mismatch");
  MOCHI_ASSERT(refCoordsFlat.Rows() % 3 == 0, "Expected 3D coordinates");
  T* dstData = dstDisplacements.data();
  T const* srcData = srcDisplacements.data();
  T const* refCoordsData = refCoordsFlat.data();
  ArrayTransformDisplacements_MatT<kSingleThreaded>(
      Unflatten<NdArray<T, 3>>(Span<T>{dstData, (size_t)dstDisplacements.Rows()}),
      Unflatten<NdArray<T, 3> const>(Span<T const>{srcData, (size_t)srcDisplacements.Rows()}),
      Unflatten<NdArray<T, 3> const>(Span<T const>{refCoordsData, (size_t)refCoordsFlat.Rows()}),
      matT);
}

template <bool kSingleThreaded, typename T>
inline void ArrayTransformDisplacements(
    Span<NdArray<T, 3>> dstDisplacements,
    Span<NdArray<T, 3> const> srcDisplacements,
    Span<NdArray<T, 3> const> refCoords,
    TransformRT const& transform) {
  using VMatrix4x4t = NdArray<Simd<T, 4>, 4>;
  ArrayTransformDisplacements_MatT<kSingleThreaded>(
      dstDisplacements,
      srcDisplacements,
      refCoords,
      StaticCast<VMatrix4x4t>(
          ToVMatrix4x4Transpose(transform))); // Cast scalars from real to T (if different)
}

// This overload takes a TRANSPOSED 3x3 rotation matrix
template <bool kSingleThreaded, typename T, size_t kNumRows>
  requires(kNumRows == 3 || kNumRows == 4)
void ArrayRotateVectors_MatT(
    Span<NdArray<T, 3>> dst,
    Span<NdArray<T, 3> const> src,
    NdArray<Simd<T, 4>, kNumRows> const& matT) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(dst.size() == src.size());
  int const count = isize(src);
  if (count == 0) {
    return;
  }
  auto forRange = [&](int iBegin, int iEnd) {
    using V = Simd<T>;
    // Benchmarking shows no benefit to larger-than-native batch sizes for both NEON and AVX2.
    int constexpr kBatchSize = Simd<T>::kSize;
    // Vectorize rotation. Ignore the right column of the matrix.
    auto const rotT = Broadcast3x3<V>(matT); // 3x3xN
    // Local spans stay in registers. Reading them through the captures reloads them after stores.
    auto const srcLocal = src;
    auto const dstLocal = dst;
    int i = iBegin;
    for (; i + kBatchSize <= iEnd; i += kBatchSize) {
      NdArray<V, 3> pt;
      LoadTransposed(&srcLocal[i][0], pt);
      StoreTransposed(&dstLocal[i][0], RotateVectorsBatch(pt, rotT));
    }
    // Process the tail as a partial batch, so every point's result is independent of its index.
    if (i < iEnd) {
      NdArray<V, 3> pt;
      LoadTransposed(&srcLocal[i][0], pt, iEnd - i);
      StoreTransposed(&dstLocal[i][0], RotateVectorsBatch(pt, rotT), iEnd - i);
    }
  };
  if constexpr (kSingleThreaded) {
    forRange(0, count);
  } else {
    int constexpr minPerTask = 8 * 1024;
    ParallelForRange("RotateVectors", 0, count, minPerTask, INT_MAX, forRange);
  }
}

// This overload takes a TRANSPOSED 3x3 rotation matrix
template <bool kSingleThreaded, typename T, size_t kNumRows>
  requires(kNumRows == 3 || kNumRows == 4)
void ArrayRotateVectors_MatT(
    ColumnVectorView<T> dst,
    ColumnVectorView<T const> src,
    NdArray<Simd<T, 4>, kNumRows> const& matT) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(dst.Rows() == src.Rows());
  MOCHI_ASSERT(dst.Rows() % 3 == 0, "Expected 3D coordinates");
  T* dstData = dst.data();
  T const* srcData = src.data();
  ArrayRotateVectors_MatT<kSingleThreaded>(
      Unflatten<NdArray<T, 3>>(Span<T>{dstData, (size_t)dst.Rows()}),
      Unflatten<NdArray<T, 3> const>(Span<T const>{srcData, (size_t)src.Rows()}),
      matT);
}

template <bool kSingleThreaded, typename T>
inline void ArrayRotateVectors(
    Span<NdArray<T, 3>> dst,
    Span<NdArray<T, 3> const> src,
    Quaternion const& rotation) {
  using VMatrix3x3t = NdArray<Simd<T, 4>, 3>;
  return ArrayRotateVectors_MatT<kSingleThreaded>(
      dst,
      src,
      StaticCast<VMatrix3x3t>(
          ToVMatrix3x3Transpose(rotation))); // Cast scalars from real to T (if different)
}

namespace details {

// Combine map(a[i]) for every element of a non-empty array. The result must not depend on the order
// of the elements or on repeating some of them, as with Min and Max. map takes a scalar or a SIMD
// vector, combine merges two results of map, and hcombine turns a SIMD result into the scalar one.
template <typename T, typename SZ, class MapT, class CombineT, class HCombineT>
MOCHI_FORCE_INLINE auto
ReduceIdempotent(Span<T const, SZ> a, MapT map, CombineT combine, HCombineT hcombine) {
  MOCHI_ASSERT_VERBOSE(!a.empty(), "Cannot reduce an empty array");
  auto const len = a.size();
  using VecT = Simd<T>;
  if constexpr (VecT::kIsSupported) {
    if (len >= VecT::kSize) {
      auto const load = [&](SZ begin)
                            MOCHI_FORCE_INLINE_LAMBDA { return map(Load<VecT>(&a[begin])); };
      // Start with the last full vector, so that the loops below don't leave any elements over.
      auto result = load(len - VecT::kSize);
      auto i = SZ(0);

      // Four vectors hide most of the latency, and are still cheap for short arrays.
      constexpr int kBlockStride = 4 * VecT::kSize;
      if (len >= kBlockStride) {
        auto result1 = result;
        auto result2 = result;
        auto result3 = result;
        for (; i + kBlockStride <= len; i += kBlockStride) {
          result = combine(result, load(i));
          result1 = combine(result1, load(i + VecT::kSize * 1));
          result2 = combine(result2, load(i + VecT::kSize * 2));
          result3 = combine(result3, load(i + VecT::kSize * 3));
        }
        result = combine(combine(result, result1), combine(result2, result3));
      }

      // Stop before the last full vector, which is already in the result.
      for (; i + VecT::kSize < len; i += VecT::kSize) {
        result = combine(result, load(i));
      }
      return hcombine(result);
    }
  }

  auto result = map(a[0]);
  for (auto i = SZ(1); i < len; ++i) {
    result = combine(result, map(a[i]));
  }
  return result;
}

} // namespace details

template <typename T, typename SZ>
T Min(Span<T const, SZ> a) {
  return mochi::details::ReduceIdempotent(
      a,
      [](auto x) MOCHI_FORCE_INLINE_LAMBDA { return x; },
      [](auto x, auto y) MOCHI_FORCE_INLINE_LAMBDA { return Min(x, y); },
      [](auto x) MOCHI_FORCE_INLINE_LAMBDA { return HMin(x); });
}

template <typename T, typename SZ>
T Max(Span<T const, SZ> a) {
  return mochi::details::ReduceIdempotent(
      a,
      [](auto x) MOCHI_FORCE_INLINE_LAMBDA { return x; },
      [](auto x, auto y) MOCHI_FORCE_INLINE_LAMBDA { return Max(x, y); },
      [](auto x) MOCHI_FORCE_INLINE_LAMBDA { return HMax(x); });
}

template <typename T, typename SZ>
std::pair<T, T> MinMax(Span<T const, SZ> a) {
  return mochi::details::ReduceIdempotent(
      a,
      [](auto x) MOCHI_FORCE_INLINE_LAMBDA { return std::pair{x, x}; },
      [](auto const& x, auto const& y) MOCHI_FORCE_INLINE_LAMBDA {
        return std::pair{Min(x.first, y.first), Max(x.second, y.second)};
      },
      [](auto const& x)
          MOCHI_FORCE_INLINE_LAMBDA { return std::pair{HMin(x.first), HMax(x.second)}; });
}

template <typename T, typename SZ>
T MaxAbs(Span<T const, SZ> a) {
  if (a.empty()) {
    return T(0);
  }
  return mochi::details::ReduceIdempotent(
      a,
      [](auto x) MOCHI_FORCE_INLINE_LAMBDA { return Abs(x); },
      [](auto x, auto y) MOCHI_FORCE_INLINE_LAMBDA { return Max(x, y); },
      [](auto x) MOCHI_FORCE_INLINE_LAMBDA { return HMax(x); });
}

template <int kStride>
inline real MaxPackedVector3Norm(Span<real const> values) {
  static_assert(kStride >= 3, "Packed 3D vector stride must be at least three.");
  MOCHI_ASSERT_VERBOSE(
      isize(values) % kStride == 0, "Packed vector size must be divisible by its stride.");
  real const* const ptr = values.data();
  int const count = isize(values) / kStride;
  if constexpr (kStride == 3) {
    using V = Simd<real>;
    V maxNormSqr = SimdZero<V>();
    NdArray<V, 3> pt MOCHI_NO_INIT;
    int i = 0;
    for (; i + V::kSize <= count; i += V::kSize) {
      LoadTransposed(ptr + 3 * i, pt);
      maxNormSqr = Max(maxNormSqr, NormSqr(pt));
    }
    // Process the tail as a partial batch, with zeros in the unused lanes.
    if (i < count) {
      LoadTransposed(ptr + 3 * i, pt, count - i);
      maxNormSqr = Max(maxNormSqr, NormSqr(pt));
    }
    return Sqrt(HMax(maxNormSqr));
  } else {
    // LoadTransposed only supports 3-tuples. Instead, load one point per vector and transpose 4
    // points at a time, ignoring the components after the 3rd.
    using V = Simd<real, 4>;
    auto loadPoint = [ptr](int iPoint)
                         MOCHI_FORCE_INLINE_LAMBDA { return Load<V>(ptr + kStride * iPoint); };
    auto normSqr4 = [](V a, V b, V c, V d) MOCHI_FORCE_INLINE_LAMBDA {
      auto const t = Transpose4x4(NdArray<V, 4>{a, b, c, d});
      return NormSqr(NdArray<V, 3>{t[0], t[1], t[2]});
    };
    V maxNormSqr = SimdZero<V>();
    int i = 0;
    for (; i + V::kSize <= count; i += V::kSize) {
      maxNormSqr = Max(
          maxNormSqr, normSqr4(loadPoint(i), loadPoint(i + 1), loadPoint(i + 2), loadPoint(i + 3)));
    }
    // Process the tail as a partial batch, with zeros in the unused lanes.
    if (i < count) {
      V const zero = SimdZero<V>();
      int const numTail = count - i;
      maxNormSqr =
          Max(maxNormSqr,
              normSqr4(
                  loadPoint(i),
                  numTail > 1 ? loadPoint(i + 1) : zero,
                  numTail > 2 ? loadPoint(i + 2) : zero,
                  zero));
    }
    return Sqrt(HMax(maxNormSqr));
  }
}

template <typename T, typename SZ>
T HSum(Span<T, SZ> a) {
  auto hsum = T{};
  auto i = SZ(0);
  auto n = a.size();
  using VT = Simd<std::remove_const_t<T>>;
  if constexpr (VT::kIsSupported) {
    int constexpr kNumBlocks = 4; // Large enough to hide latency
    int constexpr kBlockStride = VT::kSize * kNumBlocks;
    VT block[kNumBlocks] MOCHI_NO_INIT; // Required to avoid memset calls (e.g. on MSVC).
    for (int k = 0; k < kNumBlocks; ++k) {
      block[k] = SimdZero<VT>();
    }
    if (n >= kBlockStride) {
      for (; i + kBlockStride <= n; i += kBlockStride) {
        auto tmp0 = Load<VT>(&a[i + VT::kSize * 0]);
        auto tmp1 = Load<VT>(&a[i + VT::kSize * 1]);
        auto tmp2 = Load<VT>(&a[i + VT::kSize * 2]);
        auto tmp3 = Load<VT>(&a[i + VT::kSize * 3]);
        block[0] += tmp0;
        block[1] += tmp1;
        block[2] += tmp2;
        block[3] += tmp3;
      }
      block[0] += block[1] + block[2] + block[3];
    }
    for (; i + VT::kSize <= n; i += VT::kSize) {
      block[0] += Load<VT>(&a[i]);
    }
    hsum = HSum(block[0]);
  }
  for (; i < n; ++i) {
    hsum += a[i];
  }
  return hsum;
}

template <typename ContainerT>
void SortAndRemoveDuplicates(ContainerT& v) {
  bool const isSorted = std::is_sorted(v.begin(), v.end());
  if (!isSorted) {
    std::sort(v.begin(), v.end());
  }
  auto newEnd = std::unique(v.begin(), v.end());
  v.resize(static_cast<size_t>(newEnd - v.begin()));
}

namespace details {

// Return whether the integers of a non-empty array are unique, by inserting them into a hash set.
// Not inlined, to keep its stack memory out of the fast path of IsUnique.
template <typename T, typename SZ>
[[nodiscard]] MOCHI_NO_INLINE bool IsUniqueHashed(Span<T const, SZ> v) {
  // Use linear probing. Start with a small set, to find early duplicates quickly, and start over
  // with a larger one when it's half full. The first element marks the empty slots, so it isn't
  // inserted.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 4096);
  size_t const size = v.size();
  T const empty = v[0];
  for (int log2NumSlots = 6;; log2NumSlots += 2) {
    size_t const numSlots = size_t{1} << log2NumSlots;
    size_t const end = Min(size, numSlots / 2);
    DynamicArray<T> slots(numSlots, empty, &allocator);
    for (size_t i = 1; i < end; ++i) {
      T const element = v[i];
      if (element == empty) MOCHI_UNLIKELY {
        return false;
      }

      size_t slot = HashToSlot(static_cast<uint64_t>(element), log2NumSlots);
      for (; slots[slot] != empty; slot = (slot + 1) % numSlots) {
        if (slots[slot] == element) MOCHI_UNLIKELY {
          return false;
        }
      }
      slots[slot] = element;
    }
    if (end == size) {
      return true;
    }
  }
}

} // namespace details

template <typename T, typename SZ>
[[nodiscard]] bool IsUnique(Span<T const, SZ> v) {
  static_assert(std::is_integral_v<T>, "Only integers are supported.");

  // Strictly increasing elements are unique, so they don't need the hash set.
  if (std::ranges::adjacent_find(v, std::greater_equal{}) == v.end()) {
    return true;
  }
  return mochi::details::IsUniqueHashed(v);
}

template <typename IndexType, typename T>
[[nodiscard]] DynamicArray<IndexType> ArgSort(Span<T const> v) {
  DynamicArray<IndexType> indices;
  indices.resize_noinit(v.size());
  std::iota(indices.begin(), indices.end(), IndexType(0));
  std::sort(indices.begin(), indices.end(), [&](IndexType left, IndexType right) -> bool {
    return v[left] < v[right];
  });
  return indices;
}

[[nodiscard]] inline DynamicArray<int> InversePermutation(Span<int const> perm) {
  DynamicArray<int> inverse;
  inverse.resize_noinit(perm.size());
#if MOCHI_ASSERT_VERBOSE_ENABLED
  std::ranges::fill(inverse, -1);
#endif
  for (int i = 0; i < isize(perm); ++i) {
    MOCHI_ASSERT_VERBOSE(
        perm[i] >= 0 && perm[i] < isize(perm) && inverse[perm[i]] == -1,
        "perm must be a permutation of [0, perm.size()).");
    inverse[perm[i]] = i;
  }
  return inverse;
}

namespace details {

// The exponent bits of a float, or of the upper half of a double. Infinity and NaN set all of them,
// and finite values don't.
template <typename T>
  requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
inline constexpr int kExponentMask = std::is_same_v<T, float> ? 0x7F800000 : 0x7FF00000;

// Returns the exponent bits as an integer that grows with the exponent and is never negative.
template <typename T>
[[nodiscard]] MOCHI_FORCE_INLINE int GetExponentBits(T x) {
  if constexpr (std::is_same_v<T, float>) {
    return ReinterpretCast<int>(x) & kExponentMask<T>;
  } else {
    return static_cast<int>(ReinterpretCast<int64_t>(x) >> 32) & kExponentMask<T>;
  }
}

// SIMD overload. Each double yields its exponent bits and a zero.
template <typename T, int N>
[[nodiscard]] MOCHI_FORCE_INLINE auto GetExponentBits(Simd<T, N> x) {
  if constexpr (std::is_same_v<T, float>) {
    return ReinterpretCast<Simd<int, N>>(x) & Simd<int, N>{kExponentMask<T>};
  } else {
    using VecI64 = Simd<int64_t, N>;
    return ReinterpretCast<Simd<int, 2 * N>>(
        ReinterpretCast<VecI64>(x) & VecI64{int64_t{kExponentMask<T>} << 32});
  }
}

} // namespace details

template <class T, typename SizeT>
[[nodiscard]] bool IsFinite(Span<T, SizeT> const& a) {
  using ValueT = std::remove_const_t<T>;
  if constexpr (kIsNdArray<ValueT>) {
    return IsFinite(Flatten(Span<T>{a}));
  } else if constexpr (std::is_floating_point_v<ValueT>) {
    if (a.empty()) {
      return true;
    }
    // If any value isn't finite, then the largest exponent bits are those of infinity.
    int const maxExponentBits = mochi::details::ReduceIdempotent(
        Span<ValueT const>{a},
        [](auto x) MOCHI_FORCE_INLINE_LAMBDA { return mochi::details::GetExponentBits(x); },
        [](auto exponent0, auto exponent1)
            MOCHI_FORCE_INLINE_LAMBDA { return Max(exponent0, exponent1); },
        [](auto exponents) MOCHI_FORCE_INLINE_LAMBDA { return HMax(exponents); });
    return maxExponentBits != mochi::details::kExponentMask<ValueT>;
  } else {
    bool isFinite = true;
    for (auto const& x : a) {
      isFinite &= IsFinite(x);
    }
    return isFinite;
  }
}

template <class T>
void Fill(Span<T> dst, T value) {
  if constexpr (
      std::is_class_v<T> && std::is_trivially_copyable_v<T> && Simd<int>::kIsSupported &&
      (sizeof(T) % sizeof(int) == 0)) {
    // Batch size in bytes must be lowest common multiple of value size and SIMD byte size
    constexpr size_t kBatchSizeBytes =
        (sizeof(T) * sizeof(Simd<int>)) / std::gcd(sizeof(T), sizeof(Simd<int>));
    static_assert(kBatchSizeBytes % sizeof(T) == 0); // just checking
    static_assert(kBatchSizeBytes % sizeof(int) == 0); // just checking
    constexpr size_t kBatchSize = kBatchSizeBytes / sizeof(T);
    constexpr size_t kSimdIntCount = kBatchSizeBytes / sizeof(int);

    size_t const count = dst.size();
    size_t i = 0;

    if (count >= kBatchSize) {
      using V = Simd<int, kSimdIntCount>;
      // Create a buffer with kBatchSize copies of the value
      alignas(Max(alignof(V), alignof(T))) T srcBuf[kBatchSize];
      for (size_t j = 0; j < kBatchSize; ++j) {
        srcBuf[j] = value;
      }
      // Load the buffer into Simd
      auto src = Load<V>(reinterpret_cast<int const*>(srcBuf));
      // Copy batches to the destination
      for (; i + kBatchSize <= count; i += kBatchSize) {
        Store(reinterpret_cast<int*>(&dst[i]), src);
      }
    }

    // Fill remaining elements
    for (; i < count; ++i) {
      dst[i] = value;
    }
  } else {
    // Fallback for all other types
    std::fill(dst.begin(), dst.end(), value);
  }
}

// Specialized for copying NdArray<T, N> (e.g. Real3). Even faster than the generic version above.
template <class T, size_t N>
  requires(Simd<T>::kIsSupported)
void Fill(Span<NdArray<T, N>> dst, NdArray<T, N> value) {
  constexpr size_t kBatchSize = Simd<T>::kSize;
  size_t const count = dst.size();
  size_t i = 0;
  if (dst.size() >= kBatchSize) {
    // Initialize a Simd vector with kBatchSize copies of the input value
    alignas(Simd<T>) NdArray<T, N> srcBuf[kBatchSize];
    for (size_t j = 0; j < kBatchSize; ++j) {
      srcBuf[j] = value;
    }
    auto src = Load<Simd<T, kBatchSize * N>>(&srcBuf[0][0]);
    // Copy batches to the destination
    for (; i + kBatchSize <= count; i += kBatchSize) {
      Store(&dst[i][0], src);
    }
  }
  for (; i < count; ++i) {
    dst[i] = value;
  }
}

} // namespace mochi
