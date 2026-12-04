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
  Simd<double, 2>
*/
template <>
class Simd<double, 2> {
 public:
  MOCHI_NATIVE_SIMD_IMPL_BOILERPLATE(double, 2, v128_t);

  MOCHI_FORCE_INLINE Simd(double a, double b) : raw{wasm_f64x2_make(a, b)} {}
  template <class U, MOCHI_REQUIRES_NON_BOOL_SCALAR(U, Scalar)>
  MOCHI_FORCE_INLINE Simd(U a) : raw{wasm_f64x2_splat(a)} {}

  template <int i>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar Get(Simd v) {
    static_assert(i >= 0 && i < 2, "Index out of range");
    return wasm_f64x2_extract_lane(v.raw, i);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Scalar operator[](int i) const {
    MOCHI_ASSERT_VERBOSE(i >= 0 && i < kSize, "Index out of range");
    alignas(NativeType) Scalar lanes[kSize];
    wasm_v128_store(lanes, raw);
    return lanes[i];
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Set(Simd v, int i, Scalar value) {
    MOCHI_ASSERT_VERBOSE(i >= 0 && i < kSize, "Index out of range");
    v128_t const lane = wasm_i64x2_eq(wasm_i64x2_make(0, 1), wasm_i64x2_splat(i));
    return wasm_v128_bitselect(wasm_f64x2_splat(value), v.raw, lane);
  }

  template <int i>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Set(Simd v, Scalar value) {
    static_assert(i >= 0 && i < kSize, "Index out of range");
    return wasm_f64x2_replace_lane(v.raw, i, value);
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

  template <int x, int y>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Blend(Simd a, Simd b) {
    static_assert(x >= 0 && x <= 1 && y >= 0 && y <= 1, "invalid blend index");
    return wasm_i64x2_shuffle(a.raw, b.raw, x ? 2 : 0, y ? 3 : 1);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Broadcast(Scalar const* p) {
    return wasm_v128_load64_splat(p);
  }

  template <int i>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Broadcast(Simd v) {
    static_assert(i >= 0 && i < 2, "Index out of range");
    return Shuffle<i, i>(v);
  }

  template <int N = kSize>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Load([[maybe_unused]] Scalar const* ptr) {
    static_assert(N >= 0 && N <= kSize);
    if constexpr (N == 0) {
      return Zero();
    } else if constexpr (N == 1) {
      return wasm_v128_load64_zero(ptr);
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
      MOCHI_UNLIKELY default: return Zero();
    } // clang-format on
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd LoadIndexed(
      Scalar const* ptr,
      Simd<int64_t, 2> const& indices) {
    return Simd{ptr[indices[0]], ptr[indices[1]]};
  }

  MOCHI_FORCE_INLINE static void
  LoadIndexedPairs(Scalar const* ptr, Simd<int64_t, 2> const& indices, Simd& out0, Simd& out1) {
    out0 = LoadIndexed(ptr, indices);
    out1 = LoadIndexed(ptr + 1, indices);
  }

  template <int kTupleCount = kSize>
  MOCHI_FORCE_INLINE static void
  LoadTransposed(Scalar const* ptr, Simd& out0, Simd& out1, Simd& out2) {
    static_assert(kTupleCount >= 1 && kTupleCount <= kSize, "Invalid kTupleCount");
    constexpr int kCount1 = Clamp(kTupleCount * 3 - 2, 0, 2);
    constexpr int kCount2 = Clamp(kTupleCount * 3 - 4, 0, 2);
    auto a = Load<2>(ptr); // [0,1]
    auto b = Load<kCount1>(kCount1 == 0 ? ptr : ptr + 2); // [2,3]
    auto c = Load<kCount2>(kCount2 == 0 ? ptr : ptr + 4); // [4,5]
    wasm_simd::Deinterleave3I64x2(a.raw, b.raw, c.raw, out0.raw, out1.raw, out2.raw);
  }

  MOCHI_FORCE_INLINE static void
  LoadTransposed(Scalar const* ptr, Simd& out0, Simd& out1, Simd& out2, int count) {
    MOCHI_ASSERT_VERBOSE(count >= 0 && count <= kSize, "Invalid tuple count");
    int const n = count * 3;
    auto a = Load(ptr, mochi::Min(n, 2)); // [0,1]
    auto b = Load(n > 2 ? ptr + 2 : ptr, Clamp(n - 2, 0, 2)); // [2,3]
    auto c = Load(n > 4 ? ptr + 4 : ptr, Clamp(n - 4, 0, 2)); // [4,5]
    wasm_simd::Deinterleave3I64x2(a.raw, b.raw, c.raw, out0.raw, out1.raw, out2.raw);
  }

  template <int N = kSize>
  MOCHI_FORCE_INLINE static void Store([[maybe_unused]] Scalar* ptr, [[maybe_unused]] Simd v) {
    static_assert(N >= 0 && N <= kSize);
    if constexpr (N == 0) {
    } else if constexpr (N == 1) {
      wasm_v128_store64_lane(ptr, v.raw, 0);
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
      MOCHI_UNLIKELY default: break;
    } // clang-format on
  }

  MOCHI_FORCE_INLINE static int StoreSelected(Scalar* ptr, Simd condition, Simd values) {
    int const mask = ToMask(condition);
    // Swap the lanes unless the first one is selected.
    wasm_v128_store(
        ptr, (mask & 1) ? values.raw : wasm_i64x2_shuffle(values.raw, values.raw, 1, 0));
    return __builtin_popcount(static_cast<uint32_t>(mask));
  }

  template <int kTupleCount = kSize>
  MOCHI_FORCE_INLINE static void StoreTransposed(Scalar* ptr, Simd a, Simd b, Simd c) {
    static_assert(kTupleCount >= 1 && kTupleCount <= kSize, "Invalid kTupleCount");
    Simd x0, x1, x2;
    wasm_simd::Interleave3I64x2(a.raw, b.raw, c.raw, x0.raw, x1.raw, x2.raw);
    Store<2>(ptr, x0);
    constexpr int kCount1 = Clamp(kTupleCount * 3 - 2, 0, 2);
    constexpr int kCount2 = Clamp(kTupleCount * 3 - 4, 0, 2);
    if constexpr (kCount1 > 0) {
      Store<kCount1>(ptr + 2, x1);
    }
    if constexpr (kCount2 > 0) {
      Store<kCount2>(ptr + 4, x2);
    }
  }

  MOCHI_FORCE_INLINE static void StoreTransposed(Scalar* ptr, Simd a, Simd b, Simd c, int count) {
    MOCHI_ASSERT_VERBOSE(count >= 0 && count <= kSize, "Invalid tuple count");
    Simd x0, x1, x2;
    wasm_simd::Interleave3I64x2(a.raw, b.raw, c.raw, x0.raw, x1.raw, x2.raw);
    int const n = count * 3;
    Store(ptr, x0, mochi::Min(n, 2));
    Store(n > 2 ? ptr + 2 : ptr, x1, Clamp(n - 2, 0, 2));
    Store(n > 4 ? ptr + 4 : ptr, x2, Clamp(n - 4, 0, 2));
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Select(Simd mask, Simd a, Simd b) {
    return wasm_v128_bitselect(a.raw, b.raw, mask.raw);
  }

  // return Simd{v[x], v[y]}
  template <int x = 0, int y = 1>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Shuffle(Simd v) {
    static_assert(x >= 0 && x < 2, "Invalid index");
    static_assert(y >= 0 && y < 2, "Invalid index");
    return wasm_i64x2_shuffle(v.raw, v.raw, x, y);
  }

  // Broadcast the value -0.0. Use this in bitwise operations to affect just the sign bit.
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd SignBitMask() {
    return wasm_u64x2_const_splat(0x8000000000000000ULL);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Sqrt(Simd v) {
    return wasm_f64x2_sqrt(v.raw);
  }

  // SIMD128 has no reciprocal estimates.
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd RcpApprox(Simd v) {
    return Simd{1.0} / v;
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd RcpSqrtApprox(Simd v) {
    return Simd{1.0} / Sqrt(v);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Abs(Simd v) {
    return wasm_f64x2_abs(v.raw);
  }

  // pmin(b, a) is (a < b ? a : b), like x64's Min.
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Min(Simd a, Simd b) {
    return wasm_f64x2_pmin(b.raw, a.raw);
  }

  // pmax(b, a) is (a > b ? a : b), like x64's Max.
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Max(Simd a, Simd b) {
    return wasm_f64x2_pmax(b.raw, a.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Floor(Simd a) {
    return wasm_f64x2_floor(a.raw);
  }

  // Ties are rounded to even, like on x64.
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd FastRound(Simd v) {
    return wasm_f64x2_nearest(v.raw);
  }

  // SIMD128 has no fused multiply-add. See MulAdd in basic_utils.h.
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd MulAdd(Simd a, Simd b, Simd c) {
    return (a * b) + c;
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd MulSub(Simd a, Simd b, Simd c) {
    return (a * b) - c;
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd NegMulAdd(Simd a, Simd b, Simd c) {
    return -(a * b) + c;
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd NegMulSub(Simd a, Simd b, Simd c) {
    return -(a * b) - c;
  }

  template <int N = 2>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar HMin(Simd a) {
    static_assert(N == 2, "Unsupported N");
    return Get<0>(Min(a, Broadcast<1>(a)));
  }

  template <int N = 2>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar HMax(Simd a) {
    static_assert(N == 2, "Unsupported N");
    return Get<0>(Max(a, Broadcast<1>(a)));
  }

  template <int N>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar HSum(Simd a) {
    static_assert(N == 2, "Unsupported N");
    return Get<0>(a) + Get<1>(a);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd HSumEach(Simd a, Simd b) {
    return wasm_f64x2_add(
        wasm_i64x2_shuffle(a.raw, b.raw, 0, 2), wasm_i64x2_shuffle(a.raw, b.raw, 1, 3));
  }

  template <int N>
  [[nodiscard]] MOCHI_FORCE_INLINE static Scalar HProd(Simd a) {
    static_assert(N == 2, "Unsupported N");
    return Get<0>(a) * Get<1>(a);
  }

  template <int N>
  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Dot(Simd a, Simd b) {
    static_assert(N == 2, "Unsupported N");
    Simd const products = a * b;
    return products + Shuffle<1, 0>(products);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator<(Simd rhs) const {
    return wasm_f64x2_lt(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator>(Simd rhs) const {
    return wasm_f64x2_gt(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator<=(Simd rhs) const {
    return wasm_f64x2_le(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator>=(Simd rhs) const {
    return wasm_f64x2_ge(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Equal(Simd a, Simd b) {
    return wasm_f64x2_eq(a.raw, b.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd NotEqual(Simd a, Simd b) {
    return wasm_f64x2_ne(a.raw, b.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE static Simd Zero() {
    return wasm_f64x2_const_splat(0.0);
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
    return wasm_f64x2_neg(raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator+(Simd rhs) const {
    return wasm_f64x2_add(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator-(Simd rhs) const {
    return wasm_f64x2_sub(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator*(Simd rhs) const {
    return wasm_f64x2_mul(raw, rhs.raw);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Simd operator/(Simd rhs) const {
    return wasm_f64x2_div(raw, rhs.raw);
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

 private:
  // One bit per lane, from the lane's sign bit.
  [[nodiscard]] MOCHI_FORCE_INLINE static int ToMask(Simd a) {
    return static_cast<int>(wasm_i64x2_bitmask(a.raw));
  }
};

} // namespace mochi

#endif // MOCHI_USE_SIMD && MOCHI_ARCH_WASM_SIMD128
