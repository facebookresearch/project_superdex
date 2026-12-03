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

#include "wasm_simd_inl.h" // for IntelliSense

#if MOCHI_USE_SIMD && MOCHI_ARCH_WASM_SIMD128

namespace mochi {

/***********************************************************************************************
  Simd<int, 4>
*/
template <>
class Simd<int, 4> {
 public:
  MOCHI_NATIVE_SIMD_IMPL_BOILERPLATE(int, 4, v128_t);

  MOCHI_FORCE_INLINE Simd(int a, int b, int c = 0, int d = 0) : raw{wasm_i32x4_make(a, b, c, d)} {}
  template <class U, MOCHI_REQUIRES_NON_BOOL_SCALAR(U, Scalar)>
  MOCHI_FORCE_INLINE Simd(U a) : raw{wasm_i32x4_splat(a)} {}

  template <int i>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar Get(Simd v) {
    static_assert(i >= 0 && i < 4, "Index out of range");
    return wasm_i32x4_extract_lane(v.raw, i);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Scalar operator[](int i) const {
    MOCHI_ASSERT_VERBOSE(i >= 0 && i < kSize, "Index out of range");
    alignas(NativeType) Scalar lanes[kSize];
    wasm_v128_store(lanes, raw);
    return lanes[i];
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Set(Simd v, int i, Scalar value) {
    MOCHI_ASSERT_VERBOSE(i >= 0 && i < kSize, "Index out of range");
    v128_t const lane = wasm_i32x4_eq(wasm_i32x4_make(0, 1, 2, 3), wasm_i32x4_splat(i));
    return wasm_v128_bitselect(wasm_i32x4_splat(value), v.raw, lane);
  }

  template <int i>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Set(Simd v, Scalar value) {
    static_assert(i >= 0 && i < kSize, "Index out of range");
    return wasm_i32x4_replace_lane(v.raw, i, value);
  }

  template <int N>
  [[nodiscard]] MOCHI_FORCE_INLINE static bool AllTrue(Simd v) {
    static_assert(N >= 1 && N <= kSize, "Unsupported N");
    int constexpr kLanes = (1 << N) - 1;
    return (ToMask(v) & kLanes) == kLanes;
  }

  template <int N>
  [[nodiscard]] MOCHI_FORCE_INLINE static bool AnyTrue(Simd v) {
    static_assert(N >= 1 && N <= kSize, "Unsupported N");
    int constexpr kLanes = (1 << N) - 1;
    return (ToMask(v) & kLanes) != 0;
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Broadcast(Scalar const* p) {
    return wasm_v128_load32_splat(p);
  }

  template <int i>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Broadcast(Simd v) {
    static_assert(i >= 0 && i < kSize, "Index out of range");
    return Shuffle<i, i, i, i>(v);
  }

  template <int N = 4>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar HMin(Simd a) {
    static_assert(N >= 2 && N <= 4, "Unsupported N");
    if constexpr (N == 2) {
      return Get<0>(Min(a, Broadcast<1>(a)));
    } else if constexpr (N == 3) {
      return Get<0>(Min(Min(a, Broadcast<1>(a)), Broadcast<2>(a)));
    } else {
      auto tmp = Min(a, Shuffle<1, 2, 3, 0>(a));
      return Get<0>(Min(tmp, Shuffle<2, 3, 0, 1>(tmp)));
    }
  }

  template <int N = 4>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar HMax(Simd a) {
    static_assert(N >= 2 && N <= 4, "Unsupported N");
    if constexpr (N == 2) {
      return Get<0>(Max(a, Broadcast<1>(a)));
    } else if constexpr (N == 3) {
      return Get<0>(Max(Max(a, Broadcast<1>(a)), Broadcast<2>(a)));
    } else {
      auto tmp = Max(a, Shuffle<1, 2, 3, 0>(a));
      return Get<0>(Max(tmp, Shuffle<2, 3, 0, 1>(tmp)));
    }
  }

  template <int N>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar HSum(Simd a) {
    static_assert(N >= 2 && N <= 4, "Unsupported N");
    if constexpr (N == 2) {
      return Get<0>(a) + Get<1>(a);
    } else if constexpr (N == 3) {
      return Get<0>(a) + Get<1>(a) + Get<2>(a);
    } else {
      auto const pairs = a + Shuffle<2, 3, 0, 1>(a);
      return Get<0>(pairs) + Get<1>(pairs);
    }
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd HSumEach(Simd a, Simd b, Simd c, Simd d) {
    v128_t const ab = wasm_i32x4_add(
        wasm_i32x4_shuffle(a.raw, b.raw, 0, 4, 1, 5), wasm_i32x4_shuffle(a.raw, b.raw, 2, 6, 3, 7));
    v128_t const cd = wasm_i32x4_add(
        wasm_i32x4_shuffle(c.raw, d.raw, 0, 4, 1, 5), wasm_i32x4_shuffle(c.raw, d.raw, 2, 6, 3, 7));
    return wasm_i32x4_add(
        wasm_i32x4_shuffle(ab, cd, 0, 1, 6, 7), wasm_i32x4_shuffle(ab, cd, 2, 3, 4, 5));
  }

  template <int N = kSize>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Load([[maybe_unused]] Scalar const* ptr) {
    static_assert(N >= 0 && N <= kSize);
    if constexpr (N == 0) {
      return Zero();
    } else if constexpr (N == 1) {
      return wasm_v128_load32_zero(ptr);
    } else if constexpr (N == 2) {
      return wasm_v128_load64_zero(ptr);
    } else if constexpr (N == 3) {
      return wasm_v128_load32_lane(ptr + 2, wasm_v128_load64_zero(ptr), 2);
    } else {
      return wasm_v128_load(ptr);
    }
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Load(Scalar const* ptr, int n) {
    MOCHI_ASSERT_VERBOSE(n >= 0 && n <= kSize, "Invalid size parameter");
    // clang-format off
    switch (n) {
      case 1: return Load<1>(ptr);
      case 2: return Load<2>(ptr);
      case 3: return Load<3>(ptr);
      case 4: return Load<4>(ptr);
      MOCHI_UNLIKELY default: return Zero();
    } // clang-format on
  }

  template <int kTupleCount = kSize>
  MOCHI_FORCE_INLINE static void
  LoadTransposed(Scalar const* ptr, Simd& out0, Simd& out1, Simd& out2) {
    static_assert(kTupleCount >= 1 && kTupleCount <= kSize, "Invalid kTupleCount");
    constexpr int kCount0 = Clamp(kTupleCount * 3 - 0, 0, 4);
    constexpr int kCount1 = Clamp(kTupleCount * 3 - 4, 0, 4);
    constexpr int kCount2 = Clamp(kTupleCount * 3 - 8, 0, 4);
    auto a = Load<kCount0>(ptr); // [0,1,2,3]
    auto b = Load<kCount1>(kCount1 == 0 ? ptr : ptr + 4); // [4,5,6,7]
    auto c = Load<kCount2>(kCount2 == 0 ? ptr : ptr + 8); // [8,9,10,11]
    wasm_simd::Deinterleave3I32x4(a.raw, b.raw, c.raw, out0.raw, out1.raw, out2.raw);
  }

  MOCHI_FORCE_INLINE static void
  LoadTransposed(Scalar const* ptr, Simd& out0, Simd& out1, Simd& out2, int count) {
    MOCHI_ASSERT_VERBOSE(count >= 0 && count <= kSize, "Invalid tuple count");
    int const n = count * 3;
    auto a = Load(ptr, mochi::Min(n, 4)); // [0,1,2,3]
    auto b = Load(n > 4 ? ptr + 4 : ptr, Clamp(n - 4, 0, 4)); // [4,5,6,7]
    auto c = Load(n > 8 ? ptr + 8 : ptr, Clamp(n - 8, 0, 4)); // [8,9,10,11]
    wasm_simd::Deinterleave3I32x4(a.raw, b.raw, c.raw, out0.raw, out1.raw, out2.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Min(Simd a, Simd b) {
    return wasm_i32x4_min(a.raw, b.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Max(Simd a, Simd b) {
    return wasm_i32x4_max(a.raw, b.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Select(Simd mask, Simd a, Simd b) {
    return wasm_v128_bitselect(a.raw, b.raw, mask.raw);
  }

  template <int x, int y, int z, int w>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Blend(Simd a, Simd b) {
    static_assert(
        x >= 0 && x <= 1 && y >= 0 && y <= 1 && z >= 0 && z <= 1 && w >= 0 && w <= 1,
        "invalid blend index");
    return wasm_i32x4_shuffle(a.raw, b.raw, x ? 4 : 0, y ? 5 : 1, z ? 6 : 2, w ? 7 : 3);
  }

  // return Simd{v[x], v[y], v[z], v[w]}
  template <int x = 0, int y = 1, int z = 2, int w = 3>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Shuffle(Simd v) {
    return Shuffle<x, y, z, w>(v, v);
  }

  // return Simd{a[x], a[y], b[z], b[w]}
  template <int x = 0, int y = 1, int z = 2, int w = 3>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Shuffle(Simd a, Simd b) {
    static_assert(
        x >= 0 && x < 4 && y >= 0 && y < 4 && z >= 0 && z < 4 && w >= 0 && w < 4, "Invalid index");
    return wasm_i32x4_shuffle(a.raw, b.raw, x, y, z + 4, w + 4);
  }

  template <int N = kSize>
  MOCHI_FORCE_INLINE static void Store([[maybe_unused]] Scalar* ptr, [[maybe_unused]] Simd v) {
    static_assert(N >= 0 && N <= kSize);
    if constexpr (N == 0) {
    } else if constexpr (N == 1) {
      wasm_v128_store32_lane(ptr, v.raw, 0);
    } else if constexpr (N == 2) {
      wasm_v128_store64_lane(ptr, v.raw, 0);
    } else if constexpr (N == 3) {
      wasm_v128_store64_lane(ptr, v.raw, 0);
      wasm_v128_store32_lane(ptr + 2, v.raw, 2);
    } else {
      wasm_v128_store(ptr, v.raw);
    }
  }

  MOCHI_FORCE_INLINE static void Store(Scalar* ptr, Simd v, int n) {
    MOCHI_ASSERT_VERBOSE(n >= 0 && n <= kSize, "Invalid size parameter");
    // clang-format off
    switch (n) {
      case 1: Store<1>(ptr, v); break;
      case 2: Store<2>(ptr, v); break;
      case 3: Store<3>(ptr, v); break;
      case 4: Store<4>(ptr, v); break;
      MOCHI_UNLIKELY default: break;
    } // clang-format on
  }

  MOCHI_FORCE_INLINE static int StoreSelected(Scalar* ptr, Simd condition, Simd values) {
    int const mask = ToMask(condition);
    v128_t const pattern = wasm_v128_load(wasm_simd::kStoreSelectedShuffleTableS4[mask]);
    wasm_v128_store(ptr, wasm_i8x16_swizzle(values.raw, pattern));
    return __builtin_popcount(static_cast<uint32_t>(mask));
  }

  template <int kTupleCount = kSize>
  MOCHI_FORCE_INLINE static void StoreTransposed(Scalar* ptr, Simd a, Simd b, Simd c) {
    static_assert(kTupleCount >= 1 && kTupleCount <= kSize, "Invalid kTupleCount");
    Simd x0, x1, x2;
    wasm_simd::Interleave3I32x4(a.raw, b.raw, c.raw, x0.raw, x1.raw, x2.raw);
    constexpr int kCount0 = Clamp(kTupleCount * 3 - 0, 0, 4);
    constexpr int kCount1 = Clamp(kTupleCount * 3 - 4, 0, 4);
    constexpr int kCount2 = Clamp(kTupleCount * 3 - 8, 0, 4);
    Store<kCount0>(ptr, x0);
    if constexpr (kCount1 > 0) {
      Store<kCount1>(ptr + 4, x1);
    }
    if constexpr (kCount2 > 0) {
      Store<kCount2>(ptr + 8, x2);
    }
  }

  MOCHI_FORCE_INLINE static void StoreTransposed(Scalar* ptr, Simd a, Simd b, Simd c, int count) {
    MOCHI_ASSERT_VERBOSE(count >= 0 && count <= kSize, "Invalid tuple count");
    Simd x0, x1, x2;
    wasm_simd::Interleave3I32x4(a.raw, b.raw, c.raw, x0.raw, x1.raw, x2.raw);
    int const n = count * 3;
    Store(ptr, x0, mochi::Min(n, 4));
    Store(n > 4 ? ptr + 4 : ptr, x1, Clamp(n - 4, 0, 4));
    Store(n > 8 ? ptr + 8 : ptr, x2, Clamp(n - 8, 0, 4));
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Zero() {
    return wasm_i32x4_const_splat(0);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator<(Simd rhs) const {
    return wasm_i32x4_lt(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator>(Simd rhs) const {
    return wasm_i32x4_gt(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator<=(Simd rhs) const {
    return wasm_i32x4_le(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator>=(Simd rhs) const {
    return wasm_i32x4_ge(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Equal(Simd a, Simd b) {
    return wasm_i32x4_eq(a.raw, b.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd NotEqual(Simd a, Simd b) {
    return wasm_i32x4_ne(a.raw, b.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE bool operator==(Simd rhs) const {
    return AllTrue<kSize>(Equal(*this, rhs));
  }

  [[nodiscard]] MOCHI_FORCE_INLINE bool operator!=(Simd rhs) const {
    return !(*this == rhs);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator~() const {
    return wasm_v128_not(raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator-() const {
    return wasm_i32x4_neg(raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator+(Simd rhs) const {
    return wasm_i32x4_add(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator-(Simd rhs) const {
    return wasm_i32x4_sub(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator*(Simd rhs) const {
    return wasm_i32x4_mul(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator/(Simd rhs) const {
    return Simd{
        // SIMD128 does not implement integer division
        Get<0>(*this) / Get<0>(rhs),
        Get<1>(*this) / Get<1>(rhs),
        Get<2>(*this) / Get<2>(rhs),
        Get<3>(*this) / Get<3>(rhs)};
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator&(Simd rhs) const {
    return wasm_v128_and(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator|(Simd rhs) const {
    return wasm_v128_or(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator^(Simd rhs) const {
    return wasm_v128_xor(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator<<(int shift) const {
    return wasm_i32x4_shl(raw, shift);
  }

  template <int kShift>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd ShiftRight(Simd a) {
    static_assert(kShift >= 0 && kShift < 32, "Shift amount out-of-range");
    return wasm_i32x4_shr(a.raw, kShift);
  }

 private:
  // One bit per lane, from the lane's sign bit.
  [[nodiscard]] MOCHI_FORCE_INLINE static int ToMask(Simd a) {
    return static_cast<int>(wasm_i32x4_bitmask(a.raw));
  }
};

} // namespace mochi

#endif // MOCHI_USE_SIMD && MOCHI_ARCH_WASM_SIMD128
