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

#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/debug.h>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

// Reverse include for intellisense
#include "../simd.h"

namespace mochi {

namespace details {
#if MOCHI_ARCH_X64_SVML
inline constexpr bool kUseSvml = true;
#else
inline constexpr bool kUseSvml = false;
#endif
} // namespace details

/***********************************************************************************************
  Overloaded Operators for Simd<T, N>
*/

// Defines operators like += for Simd types. The right hand side can be any type as long as
// the corresponding binary operator (e.g. operator+) exists.
#define MOCHI_DEFINE_SIMD_OP_EQ(OP_EQ, OP)                                            \
  template <class T, int N, class RHS>                                                \
  MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N>& operator OP_EQ(Simd<T, N>& lhs, RHS rhs) { \
    lhs = lhs OP rhs;                                                                 \
    return lhs;                                                                       \
  }

// Defines binary operators between Simd<T, N> and T (either order).
#define MOCHI_DEFINE_MIXED_SIMD_SCALAR_OP(OP)                            \
  template <class T, int N>                                              \
  MOCHI_ANY MOCHI_FORCE_INLINE auto operator OP(Simd<T, N> lhs, T rhs) { \
    return lhs OP Simd<T, N>{rhs};                                       \
  }                                                                      \
  template <class T, int N>                                              \
  MOCHI_ANY MOCHI_FORCE_INLINE auto operator OP(T lhs, Simd<T, N> rhs) { \
    return Simd<T, N>{lhs} OP rhs;                                       \
  }

MOCHI_DEFINE_SIMD_OP_EQ(+=, +)
MOCHI_DEFINE_SIMD_OP_EQ(-=, -)
MOCHI_DEFINE_SIMD_OP_EQ(*=, *)
MOCHI_DEFINE_SIMD_OP_EQ(/=, /)
MOCHI_DEFINE_SIMD_OP_EQ(&=, &)
MOCHI_DEFINE_SIMD_OP_EQ(|=, |)
MOCHI_DEFINE_SIMD_OP_EQ(^=, ^)
#undef MOCHI_DEFINE_SIMD_OP_EQ

MOCHI_DEFINE_MIXED_SIMD_SCALAR_OP(+);
MOCHI_DEFINE_MIXED_SIMD_SCALAR_OP(-);
MOCHI_DEFINE_MIXED_SIMD_SCALAR_OP(*);
MOCHI_DEFINE_MIXED_SIMD_SCALAR_OP(/);
#undef MOCHI_DEFINE_MIXED_SIMD_SCALAR_OP

namespace details {
// Returns true if every lane is either all-bits-0 (logical false) or all-bits-1 (logical true).
template <class T, int N>
[[nodiscard]] MOCHI_ANY MOCHI_FORCE_INLINE bool IsValidLogicalMask(Simd<T, N> a) {
  static_assert(sizeof(T) == sizeof(int) || sizeof(T) == sizeof(int64_t));
  using I = std::conditional_t<sizeof(T) == sizeof(int), int, int64_t>;
  using IVec = Simd<I, N>;
  auto const ia = ReinterpretCast<IVec>(a);
  auto const zero = IVec{};
  auto const ones = ~zero;
  // The free AllTrue asserts IsValidLogicalMask, so calling it here would recurse.
  return IVec::template AllTrue<N>(VEqual(ia, zero) | VEqual(ia, ones));
}
} // namespace details

template <class T, int N>
[[nodiscard]] MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> operator&&(Simd<T, N> lhs, Simd<T, N> rhs) {
  MOCHI_ASSERT_VERBOSE(
      mochi::details::IsValidLogicalMask(lhs) && mochi::details::IsValidLogicalMask(rhs),
      "operator&& requires all lanes to have all-bits-0 or all-bits-1");
  return lhs & rhs;
}

template <class T, int N>
[[nodiscard]] MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> operator||(Simd<T, N> lhs, Simd<T, N> rhs) {
  MOCHI_ASSERT_VERBOSE(
      mochi::details::IsValidLogicalMask(lhs) && mochi::details::IsValidLogicalMask(rhs),
      "operator|| requires all lanes to have all-bits-0 or all-bits-1");
  return lhs | rhs;
}

/***********************************************************************************************
  Simd Function Definitions
*/

template <class V, MOCHI_CONCEPT_DEF(IsSimd<V>)>
MOCHI_ANY MOCHI_FORCE_INLINE V Broadcast(typename V::Scalar a) {
  return V{a};
}

// Default implementation for most vector type
template <class V, MOCHI_CONCEPT_DEF(IsSimd<V>)>
MOCHI_ANY MOCHI_FORCE_INLINE V Broadcast(typename V::Scalar const* p) {
  return V::Broadcast(p);
}

template <int i, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Broadcast(Simd<T, N> v) {
  return Simd<T, N>::template Broadcast<i>(v);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Broadcast(Simd<T, N> v, int i) {
  // TODO: Other implementations may be faster for specific vector sizes, but this covers the bases.
  return Simd<T, N>{v[i]};
}

template <class V, class... MoreBools>
MOCHI_ANY MOCHI_FORCE_INLINE V SimdMask(bool b0, bool b1, MoreBools... bs) {
  static_assert(V::kSize == sizeof...(bs) + 2, "Incorrect number of arguments");
  using I = std::conditional_t<sizeof(typename V::Scalar) == sizeof(int), int, int64_t>;
  using IVec = Simd<I, V::kSize>;
  constexpr I kSimdBool[2] = {0, -1}; // false, true
  return ReinterpretCast<V>(IVec{kSimdBool[b0], kSimdBool[b1], kSimdBool[bs]...});
}

template <class V>
MOCHI_ANY MOCHI_FORCE_INLINE V SimdZero() {
  return V::Zero();
}

template <int i, class V>
MOCHI_ANY MOCHI_FORCE_INLINE V SimdBasisVector() {
  return V::template SetBasisVector<i>();
}

template <class V>
MOCHI_ANY MOCHI_FORCE_INLINE V SimdBasisVector(int axis) {
  static_assert(V::kSize == 4, "Unsupported SIMD size");
  switch (axis) {
    case 0:
      return V::template SetBasisVector<0>();
    case 1:
      return V::template SetBasisVector<1>();
    case 2:
      return V::template SetBasisVector<2>();
    case 3:
      return V::template SetBasisVector<3>();
    default:
      MOCHI_ASSERT(axis >= 0 && axis <= 3, "Invalid component index");
      return {};
  }
}

template <class V>
MOCHI_ANY MOCHI_FORCE_INLINE V ToSimdPoint(V a) {
  return V::AsPoint(a);
}

template <class V>
MOCHI_ANY MOCHI_FORCE_INLINE V ToSimdDirection(V a) {
  return V::AsDirection(a);
}

template <class V, MOCHI_CONCEPT_DEF(IsSimd<V>)>
MOCHI_ANY MOCHI_FORCE_INLINE V Load(typename V::Scalar const* ptr) {
  return V::template Load<V::kSize>(ptr);
}

template <int N, class V, MOCHI_CONCEPT_DEF(IsSimd<V>)>
MOCHI_ANY MOCHI_FORCE_INLINE V Load(typename V::Scalar const* ptr) {
  return V::template Load<N>(ptr);
}

template <class V, MOCHI_CONCEPT_DEF(IsSimd<V>)>
MOCHI_ANY MOCHI_FORCE_INLINE V Load(typename V::Scalar const* ptr, int n) {
  return V::Load(ptr, n);
}

template <class V, class I, MOCHI_CONCEPT_DEF(IsSimd<V>)>
MOCHI_ANY MOCHI_FORCE_INLINE V
LoadIndexed(typename V::Scalar const* ptr, Simd<I, V::kSize> indices) {
  static_assert(std::is_integral_v<I>, "Requires integral type");
  return V::LoadIndexed(ptr, indices);
}

template <class V, class I, MOCHI_CONCEPT_DEF(IsSimd<V>)>
MOCHI_ANY MOCHI_FORCE_INLINE void
LoadIndexedPairs(typename V::Scalar const* ptr, Simd<I, V::kSize> indices, V& out0, V& out1) {
  static_assert(std::is_integral_v<I>, "Requires integral type");
  V::LoadIndexedPairs(ptr, indices, out0, out1);
}

template <int kTupleCount, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE void
LoadTransposed(T const* ptr, Simd<T, N>& out0, Simd<T, N>& out1, Simd<T, N>& out2) {
  constexpr int kTupleCount_ = (kTupleCount == -1) ? N : kTupleCount;
  Simd<T, N>::template LoadTransposed<kTupleCount_>(ptr, out0, out1, out2);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE void
LoadTransposed(T const* ptr, Simd<T, N>& out0, Simd<T, N>& out1, Simd<T, N>& out2, int count) {
  Simd<T, N>::LoadTransposed(ptr, out0, out1, out2, count);
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE void Store(T* ptr, Simd<T, N> a) {
  constexpr int COUNT_ = (COUNT == -1) ? N : COUNT;
  Simd<T, N>::template Store<COUNT_>(ptr, a);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE void Store(T* ptr, Simd<T, N> a, int count) {
  Simd<T, N>::Store(ptr, a, count);
}

template <class T, int N, class MaskT>
MOCHI_ANY MOCHI_FORCE_INLINE int
StoreSelected(T* ptr, Simd<MaskT, N> condition, Simd<T, N> values) {
  MOCHI_ASSERT_VERBOSE(
      mochi::details::IsValidLogicalMask(condition),
      "Not a valid logical mask. Each lane must be all-bits-0 or all-bits-1.");
  if constexpr (sizeof(MaskT) == 8 && sizeof(T) == 4) { // Example: MaskT = double, T = int
    auto conditionI64 = ReinterpretCast<Simd<int64_t, N>>(condition);
    auto conditionI32 = StaticCast<Simd<int, N>>(conditionI64);
    MOCHI_ASSERT_VERBOSE(
        (conditionI32 == StaticCast<Simd<int, N>>(conditionI64 & int64_t(0x00000000FFFFFFFFLL))),
        "Expected StaticCast from int64_t to int32_t to return the lower 32 bits. This is not guaranteed by the C++ standard for static_cast, "
        "but it is guaranteed by the x64 and ARM implementations. Your new CPU architecture behaves differenty. Therefore, this code will "
        "need to perform a masking operation, or use Simd<uint64_t, N> and Simd<uint32_t, N> (not supported at the time of writing).");
    return Simd<T, N>::StoreSelected(ptr, ReinterpretCast<Simd<T, N>>(conditionI32), values);
  } else {
    return Simd<T, N>::StoreSelected(ptr, ReinterpretCast<Simd<T, N>>(condition), values);
  }
}

template <int kTupleCount, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE void
StoreTransposed(T* ptr, Simd<T, N> a, Simd<T, N> b, Simd<T, N> c) {
  constexpr int kTupleCount_ = (kTupleCount == -1) ? N : kTupleCount;
  Simd<T, N>::template StoreTransposed<kTupleCount_>(ptr, a, b, c);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE void
StoreTransposed(T* ptr, Simd<T, N> a, Simd<T, N> b, Simd<T, N> c, int count) {
  Simd<T, N>::StoreTransposed(ptr, a, b, c, count);
}

template <class T, int N, class MaskT>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N>
Select(Simd<MaskT, N> conditionMask, Simd<T, N> a, Simd<T, N> b) {
  MOCHI_ASSERT_VERBOSE(
      mochi::details::IsValidLogicalMask(conditionMask),
      "Not a valid logical mask. Each lane must be all-bits-0 or all-bits-1.");
  return Simd<T, N>::Select(ReinterpretCast<Simd<T, N>>(conditionMask), a, b);
}

template <int kShift, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> ShiftRight(Simd<T, N> a) {
  static_assert(
      Simd<T, N>::kIsSupported && std::is_integral_v<T> && std::is_signed_v<T>,
      "ShiftRight requires a supported signed integer Simd type");
  static_assert(kShift >= 0 && kShift < (8 * sizeof(T)), "Shift amount out-of-range");
  if constexpr (kShift == 0) {
    return a;
  } else {
    return Simd<T, N>::template ShiftRight<kShift>(a);
  }
}

template <int x, int y, class T>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, 2> Shuffle(Simd<T, 2> a) {
  return Simd<T, 2>::template Shuffle<x, y>(a);
}

template <int x, int y, int z, int w, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Shuffle(Simd<T, N> a) {
  return Simd<T, N>::template Shuffle<x, y, z, w>(a);
}

template <int x, int y, int z, int w, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Shuffle(Simd<T, N> a, Simd<T, N> b) {
  return Simd<T, N>::template Shuffle<x, y, z, w>(a, b);
}

template <int x, int y, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Blend(Simd<T, N> a, Simd<T, N> b) {
  return Simd<T, N>::template Blend<x, y>(a, b);
}

template <int x, int y, int z, int w, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Blend(Simd<T, N> a, Simd<T, N> b) {
  return Simd<T, N>::template Blend<x, y, z, w>(a, b);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE T Get0(Simd<T, N> v) {
  return Simd<T, N>::template Get<0>(v);
}

template <int i, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE T Get(Simd<T, N> v) {
  return Simd<T, N>::template Get<i>(v);
}

template <int iHalf, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N / 2> GetHalf(Simd<T, N> a) {
  return Simd<T, N>::template GetHalf<iHalf>(a);
}

template <int i, class T, int N>
[[nodiscard]] Simd<T, N> Set(Simd<T, N> a, T value) {
  return Simd<T, N>::template Set<i>(a, value);
}

template <class T, int N>
[[nodiscard]] MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Set(Simd<T, N> a, int i, T value) {
  return Simd<T, N>::Set(a, i, value);
}

template <class V>
[[nodiscard]] MOCHI_ANY MOCHI_FORCE_INLINE V Sequence() {
  using T = typename V::Scalar;
  static_assert(V::kIsSupported && std::is_integral_v<T>, "Must be a supported integral Simd type");
  if constexpr (V::kIsComposite) {
    return V::Sequence();
  } else {
    alignas(V) T constexpr kSequence[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static_assert(
        std::size(kSequence) >= V::kSize,
        "Vector size is too large. Size of kSequence must be increased.");
    return V::template Load<V::kSize>(kSequence);
  }
}

template <bool x, bool y, bool z, bool w, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Neg(Simd<T, N> a) {
  static_assert(
      std::is_floating_point_v<T> && (N == 4),
      "This implementation is intended for Vec4f or Vec4d only");
  return Blend<x, y, z, w>(a, -a);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Sqrt(Simd<T, N> a) {
  static_assert(std::is_floating_point_v<T>, "Requires float or double");
  return Simd<T, N>::Sqrt(a);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> RcpApprox(Simd<T, N> a) {
  return Simd<T, N>::RcpApprox(a);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> RcpSqrtApprox(Simd<T, N> a) {
  return Simd<T, N>::RcpSqrtApprox(a);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Abs(Simd<T, N> a) {
  return Simd<T, N>::Abs(a);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Min(Simd<T, N> a, Simd<T, N> b) {
  return Simd<T, N>::Min(a, b);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Max(Simd<T, N> a, Simd<T, N> b) {
  return Simd<T, N>::Max(a, b);
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE T HSum(Simd<T, N> a) {
  constexpr int COUNT_ = (COUNT == -1) ? N : COUNT;
  if constexpr (COUNT_ == 1) {
    return Get0(a);
  } else {
    return Simd<T, N>::template HSum<COUNT_>(a);
  }
}

template <class T>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, 2> HSumEach(Simd<T, 2> a, Simd<T, 2> b) {
  return Simd<T, 2>::HSumEach(a, b);
}

namespace details {
// True if V has its own HSumEach of four vectors, which the generic HSumEach then prefers. A vector
// that declares HSumEach at sizes it doesn't support must constrain it in the declaration, as the
// composite and emulated vectors do: this detection can't see a static_assert in the body.
template <class V, class = void>
inline constexpr bool kHasOwnHSumEach = false;
template <class V>
inline constexpr bool kHasOwnHSumEach<
    V,
    std::void_t<decltype(V::HSumEach(
        std::declval<V>(),
        std::declval<V>(),
        std::declval<V>(),
        std::declval<V>()))>> = true;
} // namespace details

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, 4>
HSumEach(Simd<T, N> a, Simd<T, N> b, Simd<T, N> c, Simd<T, N> d) {
  static_assert(kHasHSumEach<Simd<T, N>>, "Unsupported N");
  if constexpr (N == 4) {
    return Simd<T, 4>::HSumEach(a, b, c, d);
  } else if constexpr (details::kHasOwnHSumEach<Simd<T, N>>) {
    // Wider vectors with their own reduction (x64 Vec8f, and Vec8d with AVX-512) reduce at full
    // width, in fewer instructions than adding the halves of each vector first.
    return Simd<T, N>::HSumEach(a, b, c, d);
  } else {
    return HSumEach(
        GetHalf<0>(a) + GetHalf<1>(a),
        GetHalf<0>(b) + GetHalf<1>(b),
        GetHalf<0>(c) + GetHalf<1>(c),
        GetHalf<0>(d) + GetHalf<1>(d));
  }
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE T HProd(Simd<T, N> a) {
  constexpr int COUNT_ = (COUNT == -1) ? N : COUNT;
  if constexpr (COUNT_ == 1) {
    return Get0(a);
  } else {
    return Simd<T, N>::template HProd<COUNT_>(a);
  }
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE T HMin(Simd<T, N> a) {
  constexpr int COUNT_ = (COUNT == -1) ? N : COUNT;
  if constexpr (COUNT_ == 1) {
    return Get0(a);
  } else {
    return Simd<T, N>::template HMin<COUNT_>(a);
  }
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE T HMax(Simd<T, N> a) {
  constexpr int COUNT_ = (COUNT == -1) ? N : COUNT;
  if constexpr (COUNT_ == 1) {
    return Get0(a);
  } else {
    return Simd<T, N>::template HMax<COUNT_>(a);
  }
}

#define MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, FN, inVec) \
  ([&]() {                                              \
    alignas(alignof(Simd<T, N>)) T buf[N];              \
    Store(buf, inVec);                                  \
    for (int i = 0; i < N; ++i) {                       \
      buf[i] = FN(buf[i]);                              \
    }                                                   \
    return Load<Simd<T, N>>(buf);                       \
  }())

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Floor(Simd<T, N> a) {
  return Simd<T, N>::Floor(a);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> FastRound(Simd<T, N> a) {
  return Simd<T, N>::FastRound(a);
}

namespace details {
// We have a custom SIMD implementation of single-precision sine and cosine. These are computed by
// summing the first few terms of the Taylor series. The problem is that precision decreases as
// abs(x) increases. Therefore, the first step is to reduce the range of x. Depending on the
// quadrant, we may return either the sine or the cosine, and we may need to flip the sign. All of
// this can be done quickly with branchless SIMD instructions.
//
// Some details of this implementation were inspired by code provided by ARM Software:
// https://github.com/ARM-software/optimized-routines
//
template <int N>
MOCHI_ANY MOCHI_FORCE_INLINE void
SinCosImpl(Simd<float, N> xf, Simd<float, N>& outSin, Simd<float, N>& outCos, Simd<int, N>& outN) {
  // Convert to double precision
  auto x = StaticCast<Simd<double, N>>(xf);

  // Reduce x to [-pi/4, pi/4] in quadrant n
  auto r = FastRound(x * 0x1.45f306dc9c883p-1); // round(x * (2/pi))
  outN = StaticCast<Simd<int, N>>(r);
  x = x - r * 0x1.921fb54442d18p0; // x - n * (pi/2)

  // Compute Taylor series for both sin and cos
  auto x2 = x * x; // x^2
  auto x3 = x * x2; // x^3
  auto x4 = x2 * x2; // x^4
  auto s1 = 0x1.1107605230bc4p-7 - x2 * 0x1.994eb3774cf24p-13; // 1/5! - (x^2)/7!
  auto c1 = 1.0 - x2 * 0.5;
  auto c2 = -0x1.6c087e89a359dp-10 + x2 * 0x1.99343027bf8c3p-16; // -1/6! + (x^2)/8!
  auto x5 = x3 * x2; // x^5
  auto x6 = x4 * x2; // x^6
  auto s0 = x - x3 * 0x1.555545995a603p-3; // x - (x^3)/3!
  auto c0 = c1 + x4 * 0x1.55553e1068f19p-5; // 1 - (x^2)/2! + (x^4)/4!

  // outSin = x - (x^3)/3! + (x^5)/5! - (x^7)/7!
  outSin = StaticCast<Simd<float, N>>(s0 + x5 * s1);

  // outCos = 1 - (x^2)/2! + (x^4)/4! - (x^6)/6! + (x^8)/8!
  outCos = StaticCast<Simd<float, N>>(c0 + x6 * c2);
}

// Preserve the documented accuracy bound and keep the quadrant index
// representable by falling back for larger inputs.
inline constexpr float kMaxFastSinCosInput = 1e6f;

template <int N>
MOCHI_ANY MOCHI_FORCE_INLINE bool IsFastSinCosInput(Simd<float, N> a) {
  return AllTrue(Abs(a) <= Simd<float, N>{kMaxFastSinCosInput});
}
} // namespace details

template <class T, int N>
inline Simd<T, N> Cos(Simd<T, N> a) {
  // TODO: When C++20 syntax in this header is legal, gate based on whether Simd<T, N>::Cos() is
  // implemented. Same for all other functions with a SIMD memberwise fallback.
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // There are x64 intrinsics if SVML extension is available
    return Simd<T, N>::Cos(a);
  } else if constexpr (std::is_same_v<T, float>) {
    if (!details::IsFastSinCosInput(a)) MOCHI_UNLIKELY {
      return MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, std::cos, a);
    }
    // Reduce x to [-pi/4, pi/4) in quadrant n and compute Taylor series
    Simd<float, N> sin, cos;
    Simd<int, N> n;
    details::SinCosImpl(a, sin, cos, n);
    // Use bitwise ops to select cos for (n == 0) || (n == 2). Else select sin.
    auto result = Select((n & 1) - 1, cos, sin);
    // Then flip the sign if (n == 1) || (n == 2).
    return result ^ ReinterpretCast<Simd<float, N>>((n ^ ShiftRight<1>(n)) << 31);
  } else {
    return MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, std::cos, a); // Fallback
  }
}

template <class T, int N>
inline Simd<T, N> Sin(Simd<T, N> a) {
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // There are x64 intrinsics if SVML extension is available
    return Simd<T, N>::Sin(a);
  } else if constexpr (std::is_same_v<T, float>) {
    if (!details::IsFastSinCosInput(a)) MOCHI_UNLIKELY {
      return MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, std::sin, a);
    }
    // Reduce x to [-pi/4, pi/4) in quadrant n and compute Taylor series
    Simd<T, N> sin, cos;
    Simd<int, N> n;
    details::SinCosImpl(a, sin, cos, n);
    // Use bitwise ops to select sin for (n == 0) || (n == 2). Else select cos.
    auto result = Select((n & 1) - 1, sin, cos);
    // Then flip the sign if (n == 2) || (n == 3).
    return result ^ ReinterpretCast<Simd<T, N>>(ShiftRight<1>(n) << 31);
  } else {
    return MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, std::sin, a);
  }
}

template <class T, int N>
inline std::pair<Simd<T, N>, Simd<T, N>> SinCos(Simd<T, N> a) {
  // Our custom single-precision implementation can efficiently compute sin and cos at the same
  // time. However, we still use call Sin and Cos separately when they are implemented with SVML, so
  // that the results will be exactly the same.
  if constexpr (!MOCHI_ARCH_X64_SVML && std::is_same_v<T, float>) {
    if (!details::IsFastSinCosInput(a)) MOCHI_UNLIKELY {
      return {Sin(a), Cos(a)};
    }
    Simd<float, N> sin, cos;
    Simd<int, N> n;
    details::SinCosImpl(a, sin, cos, n);
    auto mask = ReinterpretCast<Simd<float, N>>((n & 1) - 1);
    auto nr = ShiftRight<1>(n);
    auto sresult = Select(mask, sin, cos) ^ ReinterpretCast<Simd<float, N>>(nr << 31);
    auto cresult = Select(mask, cos, sin) ^ ReinterpretCast<Simd<float, N>>((n ^ nr) << 31);
    return {sresult, cresult};
  } else {
    return {Sin(a), Cos(a)};
  }
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Tan(Simd<T, N> a) {
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // Simd<T, N>::Tan only implemented in this case.
    return Simd<T, N>::Tan(a);
  } else {
    return MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, std::tan, a);
  }
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> ACos(Simd<T, N> a) {
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // Simd<T, N>::ACos only implemented in this case.
    return Simd<T, N>::ACos(a);
  } else {
    return MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, std::acos, a);
  }
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> ASin(Simd<T, N> a) {
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // Simd<T, N>::ASin only implemented in this case.
    return Simd<T, N>::ASin(a);
  } else {
    return MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, std::asin, a);
  }
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> ATan(Simd<T, N> a) {
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // Simd<T, N>::ATan only implemented in this case.
    return Simd<T, N>::ATan(a);
  } else {
    return MOCHI_SIMD_MEMBERWISE_FALLBACK(T, N, std::atan, a);
  }
}

namespace details {
// P(x), where 1 + x + x^2 P(x) is Exp's minimax approximation of exp(x) for |x| <= ln(2) / 2.
template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> ExpPolynomial(Simd<T, N> x) {
  using V = Simd<T, N>;
  V const z = x * x;
  if constexpr (std::is_same_v<T, float>) {
    V const p01 = x * T(1.6666521e-1) + T(4.9999994e-1);
    V const p23 = x * T(8.36871e-3) + T(4.166839e-2);
    return p01 + z * (p23 + z * T(1.3814613e-3));
  } else {
    static_assert(std::is_same_v<T, double>);
    V const z2 = z * z;
    V const p01 = x * T(1.6666666666666413e-1) + T(5.000000000000011e-1);
    V const p23 = x * T(8.33333333349434e-3) + T(4.166666666653026e-2);
    V const p45 = x * T(1.98412695067651e-4) + T(1.3888888943598715e-3);
    V const p67 = x * T(2.755758627776603e-6) + T(2.4801493135021792e-5);
    V const p89 = x * T(2.500006925707656e-8) + T(2.763023436834589e-7);
    return (p23 * z + p01) + z2 * ((p67 * z + p45) + z2 * p89);
  }
}
} // namespace details

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Exp(Simd<T, N> a) {
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // Simd<T, N>::Exp only implemented in this case.
    return Simd<T, N>::Exp(a);
  } else {
    // exp(a) = 2^n exp(x), with n = round(a / ln(2)) and |x| <= ln(2) / 2. On that interval,
    // 1 + x + x^2 P(x) is a minimax approximation of exp(x), with P of degree 4 for float and 9 for
    // double, and relative errors of 3.8e-9 and 1.1e-17.
    using V = Simd<T, N>;
    using VI = Simd<std::conditional_t<std::is_same_v<T, float>, int32_t, int64_t>, N>;
    using I = typename VI::Scalar;
    constexpr int kMantissaBits = std::numeric_limits<T>::digits - 1;
    constexpr int kExponentBias = std::numeric_limits<T>::max_exponent - 1;
    constexpr T kInvLn2 = T(1) / kLn2<T>;

    // Clamping `a` to [-kExponentBias ln(2), (kExponentBias + 1) ln(2)] bounds `n` to
    // [-kExponentBias, kExponentBias + 1], at whose ends the 2^n built below is 0 and inf. A NaN
    // `a` fails both comparisons, so it propagates.
    V const lo(T(-kExponentBias) * kLn2<T>);
    V const hi(T(kExponentBias + 1) * kLn2<T>);
    V clamped = Select(a < lo, lo, a);
    clamped = Select(clamped > hi, hi, clamped);

    // Adding 1.5 * 2^kMantissaBits + kExponentBias rounds `clamped` / ln(2) to the integer `n` and
    // leaves n + kExponentBias, the biased exponent of 2^n, in the low mantissa bits of `t`. ln(2)
    // is split into a short high part, whose product with `n` is exact, and a small low part.
    V const shift(T(1.5) * static_cast<T>(I{1} << kMantissaBits) + T(kExponentBias));
    V const t = clamped * kInvLn2 + shift;
    V const n = t - shift;
    V x = clamped - n * T(0.693145751953125);
    x -= n * T(1.42860682030941723212e-6);

    V const z = x * x;
    V const p = details::ExpPolynomial(x);

    // 2^n, from its biased exponent in the low bits of `t`.
    V const scale = ReinterpretCast<V>(ReinterpretCast<VI>(t) << kMantissaBits);
    return (p * z + x + T(1)) * scale;
  }
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Ln(Simd<T, N> a) {
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // Simd<T, N>::Ln only implemented in this case.
    return Simd<T, N>::Ln(a);
  } else {
    // Cephes logf.c (float) and log.c (double,
    // https://github.com/jeremybarnes/cephes/blob/master/cmath/log.c): for a = m 2^e with m in
    // [sqrt(1/2), sqrt(2)), ln(a) = ln(1 + x) + e ln(2), where x = m - 1 and
    // ln(1 + x) = x - x^2 / 2 + x^3 R(x). Cephes log switches to another approximation for
    // |e| > 2; this one serves every e. ln(2) is split into a short high part, whose product with
    // e is exact, and a small low part.
    using V = Simd<T, N>;
    using VI = Simd<std::conditional_t<std::is_same_v<T, float>, int32_t, int64_t>, N>;
    using I = typename VI::Scalar;
    constexpr int kMantissaBits = std::numeric_limits<T>::digits - 1;
    constexpr int kExponentBias = std::numeric_limits<T>::max_exponent - 1;
    V const one(T(1));

    // Scale denormals into the normal range.
    V const twoToMantissaBits(static_cast<T>(I{1} << kMantissaBits));
    V const isDenormal = a < V(std::numeric_limits<T>::min());
    VI const bits = ReinterpretCast<VI>(a * Select(isDenormal, twoToMantissaBits, one));

    // m and e from the bits of a > 0 minus those of sqrt(1/2): their exponent field is e plus the
    // bias, and their mantissa field, added to the bits of sqrt(1/2), gives m. OR-ing the exponent
    // field into the mantissa of 2^kMantissaBits turns it into a value of T without an integer
    // conversion.
    VI const sqrtHalfBits = ReinterpretCast<VI>(V(T(0.707106781186547524)));
    VI const reducedBits = bits - (sqrtHalfBits - VI(I{kExponentBias} << kMantissaBits));
    V const x =
        ReinterpretCast<V>((reducedBits & VI((I{1} << kMantissaBits) - 1)) + sqrtHalfBits) - one;
    V e = ReinterpretCast<V>(
              ShiftRight<kMantissaBits>(reducedBits) | ReinterpretCast<VI>(twoToMantissaBits)) -
        (twoToMantissaBits + T(kExponentBias));
    e -= isDenormal & V(T(kMantissaBits));

    V const z = x * x;
    V y;
    if constexpr (std::is_same_v<T, float>) {
      y = x * T(7.0376836292e-2) - T(1.1514610310e-1);
      y = y * x + T(1.1676998740e-1);
      y = y * x - T(1.2420140846e-1);
      y = y * x + T(1.4249322787e-1);
      y = y * x - T(1.6668057665e-1);
      y = y * x + T(2.0000714765e-1);
      y = y * x - T(2.4999993993e-1);
      y = y * x + T(3.3333331174e-1);
      y = y * x * z;
    } else {
      static_assert(std::is_same_v<T, double>);
      V p = x * T(1.01875663804580931796e-4) + T(4.97494994976747001425e-1);
      p = p * x + T(4.70579119878881725854e0);
      p = p * x + T(1.44989225341610930846e1);
      p = p * x + T(1.79368678507819816313e1);
      p = p * x + T(7.70838733755885391666e0);

      V q = x + T(1.12873587189167450590e1);
      q = q * x + T(4.52279145837532221105e1);
      q = q * x + T(8.29875266912776603211e1);
      q = q * x + T(7.11544750618563894466e1);
      q = q * x + T(2.31251620126765340583e1);
      y = x * (z * p / q);
    }

    y -= e * T(2.121944400546905827679e-4);
    y -= z * T(0.5);
    V const result = x + y + e * T(0.693359375);

    // ln(0) = -inf, ln(inf) = inf, and ln(a) is NaN for a < 0 and a NaN.
    V const infinity(std::numeric_limits<T>::infinity());
    return Select(
        a >= V(T(0)),
        Select(VEqual(a, V(T(0))), -infinity, Select(VEqual(a, infinity), infinity, result)),
        V(std::numeric_limits<T>::quiet_NaN()));
  }
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Tanh(Simd<T, N> a) {
  if constexpr (details::kUseSvml || Simd<T, N>::kIsEmulated) {
    // Simd<T, N>::Tanh only implemented in this case.
    return Simd<T, N>::Tanh(a);
  } else {
    // tanh(|a|) = num / (2 - num), with num = 1 - exp(-2|a|), and exp(-2|a|) = 2^n (1 + e) as in
    // Exp: n = round(-2|a| / ln(2)) and e = exp(r) - 1 = r + r^2 P(r), where r = -2|a| - n ln(2).
    // num = (1 - 2^n) - 2^n e keeps its relative accuracy for small |a|, where 2^n = 1. XOR
    // restores the sign, so tanh(-0) = -0.
    using V = Simd<T, N>;
    using VI = Simd<std::conditional_t<std::is_same_v<T, float>, int32_t, int64_t>, N>;
    using I = typename VI::Scalar;
    constexpr int kMantissaBits = std::numeric_limits<T>::digits - 1;
    constexpr int kExponentBias = std::numeric_limits<T>::max_exponent - 1;
    constexpr T kTwoOverLn2 = T(2) / kLn2<T>;
    V const signBit = a & V(T(-0.0));

    // -|a|, clamped to -20, past which tanh rounds to 1, so n >= -58. Doubling -|a| by addition
    // leaves `y - n ln(2)` a single product to contract. A NaN fails the comparison, so it
    // propagates.
    V const negAbs = a | V(T(-0.0));
    V const x = Select(negAbs < V(T(-20)), V(T(-20)), negAbs);

    // Adding 1.5 * 2^kMantissaBits + kExponentBias rounds 2x / ln(2) to `n` and leaves
    // n + kExponentBias, the biased exponent of 2^n, in the low mantissa bits of `t`. Double splits
    // ln(2) as Exp does. Float needs only one constant: its error, n (ln(2) - kLn2), reaches num
    // scaled by 2^n, which keeps it below 0.07 ulp.
    V const shift(T(1.5) * static_cast<T>(I{1} << kMantissaBits) + T(kExponentBias));
    V const t = x * kTwoOverLn2 + shift;
    V const n = t - shift;
    V const scale = ReinterpretCast<V>(ReinterpretCast<VI>(t) << kMantissaBits);
    V const y = x + x;
    V r;
    if constexpr (std::is_same_v<T, float>) {
      r = y - n * kLn2<T>;
    } else {
      static_assert(std::is_same_v<T, double>);
      r = y - n * T(0.693145751953125) - n * T(1.42860682030941723212e-6);
    }

    V const e = details::ExpPolynomial(r) * (r * r) + r;
    V const num = (T(1) - scale) - scale * e;
    return (num / (T(2) - num)) ^ signBit;
  }
}

#undef MOCHI_SIMD_MEMBERWISE_FALLBACK

template <class V>
MOCHI_ANY MOCHI_FORCE_INLINE V VEqual(V a, V b) {
  return V::Equal(a, b);
}

template <class V>
MOCHI_ANY MOCHI_FORCE_INLINE V VNotEqual(V a, V b) {
  return V::NotEqual(a, b);
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE bool Equal(Simd<T, N> a, Simd<T, N> b) {
  if constexpr (COUNT == 1) {
    return Get0(a) == Get0(b);
  } else {
    return AllTrue<COUNT>(VEqual(a, b));
  }
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE bool NotEqual(Simd<T, N> a, Simd<T, N> b) {
#if MOCHI_PLATFORM_MACOS && MOCHI_ARCH_X64 && MOCHI_OPTIMIZED
  // Work-around for a compiler bug in optimized builds on Intel macOS.
  return !Equal<COUNT>(a, b);
#else
  if constexpr (COUNT == 1) {
    return Get0(a) != Get0(b);
  } else {
    return AnyTrue<COUNT>(VNotEqual(a, b));
  }
#endif
}

template <class V>
MOCHI_ANY MOCHI_FORCE_INLINE V VNearEqual(V a, V b, V epsilon) {
  return Abs(a - b) <= epsilon;
}

template <class V>
MOCHI_ANY MOCHI_FORCE_INLINE V VNearZero(V a, V epsilon) {
  return Abs(a) <= epsilon;
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE bool AllTrue(Simd<T, N> a) {
  constexpr int COUNT_ = (COUNT == -1) ? N : COUNT; // -1 means "all"
  // IsValidLogicalMask needs 4- or 8-byte lanes, so Simd<Half, N> masks go unchecked.
  if constexpr (sizeof(T) == sizeof(int) || sizeof(T) == sizeof(int64_t)) {
    MOCHI_ASSERT_VERBOSE(
        mochi::details::IsValidLogicalMask(a),
        "Not a valid logical mask. Each lane must be all-bits-0 or all-bits-1.");
  }
  return Simd<T, N>::template AllTrue<COUNT_>(a);
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE bool AnyTrue(Simd<T, N> a) {
  constexpr int COUNT_ = (COUNT == -1) ? N : COUNT; // -1 means "all"
  // IsValidLogicalMask needs 4- or 8-byte lanes, so Simd<Half, N> masks go unchecked.
  if constexpr (sizeof(T) == sizeof(int) || sizeof(T) == sizeof(int64_t)) {
    MOCHI_ASSERT_VERBOSE(
        mochi::details::IsValidLogicalMask(a),
        "Not a valid logical mask. Each lane must be all-bits-0 or all-bits-1.");
  }
  return Simd<T, N>::template AnyTrue<COUNT_>(a);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> VIsFinite(Simd<T, N> a) {
  if constexpr (std::is_same_v<T, float>) {
    constexpr int kMask = 0x7F800000; // These bits set for inf and NaN variants
    auto mask = Simd<int, N>{kMask};
    return ReinterpretCast<Simd<T, N>>(VNotEqual(ReinterpretCast<Simd<int, N>>(a) & mask, mask));
  } else {
    static_assert(std::is_same_v<T, double>, "VIsFinite only supports float and double.");
    constexpr int kMask = 0x7FF00000; // These bits set for inf and NaN variants
    if constexpr (N == 2 && Simd<int, 4>::kIsSupported) {
      // Use an Int4 mask. Result comes from the 2 that correspond to the high bits of each
      // double.
      auto mask = Simd<int, 4>{kMask};
      auto temp4i32 = VNotEqual(ReinterpretCast<Simd<int, 4>>(a) & mask, mask);
      auto temp2i64 = Shuffle<1, 1, 3, 3>(temp4i32);
      return ReinterpretCast<Simd<double, 2>>(temp2i64);
    } else if constexpr (N == 4 && Simd<int, 8>::kIsSupported) {
      // Use an int8 mask. Result comes from the 4 that correspond to the high bits of each
      // double.
      auto mask = Simd<int, 8>{kMask};
      auto temp8i32 = VNotEqual(ReinterpretCast<Simd<int, 8>>(a) & mask, mask);
      auto low2i64 = Shuffle<1, 1, 3, 3>(GetHalf<0>(temp8i32)); // no 8-way shuffle currently
      auto high2i64 = Shuffle<1, 1, 3, 3>(GetHalf<1>(temp8i32));
      auto temp4i64 = Simd<int, 8>(low2i64, high2i64);
      return ReinterpretCast<Simd<double, 4>>(temp4i64);
    } else if constexpr (N == 8 && Simd<int64_t, 8>::kIsSupported) {
      auto mask = Simd<int64_t, 8>{INT64_C(0x7FF0000000000000)};
      auto bits = ReinterpretCast<Simd<int64_t, 8>>(a);
      return ReinterpretCast<Simd<double, 8>>(VNotEqual(bits & mask, mask));
    } else if constexpr (Simd<T, N>::kIsComposite) {
      return Simd<T, N>{VIsFinite(a.first), VIsFinite(a.second)};
    } else if constexpr (!MOCHI_USE_SIMD) {
      // Simd Emulated
      Simd<T, N> result;
      for (int i = 0; i < N; ++i) {
        uint64_t isFinite = -static_cast<uint64_t>(IsFinite(a.raw[i])); // true = -1, false = 0
        memcpy(&result.raw[i], &isFinite, sizeof(T));
      }
      return result;
    } else {
      static_assert(std::is_void_v<T>, "Unsupported type or size");
    }
  }
}

template <int i, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE int IsTrue(Simd<T, N> mask) {
  // The bits of mask[i] should be all zeros for "false", or all ones for "true". Therefore we can
  // test any byte(s) within mask[i]. We never return a floating-point type so that the caller
  // doesn't have to worry about comparisons with NaN.
  constexpr int kNumInts{(sizeof(T) * N) / sizeof(int)};
  constexpr int kStride = kNumInts / N;
  return Get<i * kStride>(ReinterpretCast<Simd<int, kNumInts>>(mask));
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> MulAdd(Simd<T, N> a, Simd<T, N> b, Simd<T, N> c) {
  return Simd<T, N>::MulAdd(a, b, c);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> MulSub(Simd<T, N> a, Simd<T, N> b, Simd<T, N> c) {
  return Simd<T, N>::MulSub(a, b, c);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> NegMulAdd(Simd<T, N> a, Simd<T, N> b, Simd<T, N> c) {
  return Simd<T, N>::NegMulAdd(a, b, c);
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> NegMulSub(Simd<T, N> a, Simd<T, N> b, Simd<T, N> c) {
  return Simd<T, N>::NegMulSub(a, b, c);
}

template <int COUNT, class V>
MOCHI_ANY MOCHI_FORCE_INLINE V VDot(V a, V b) {
  constexpr int COUNT_ = (COUNT == -1) ? V::kSize : COUNT;
  if constexpr (COUNT_ == 1) {
    return Broadcast<0>(a * b);
  } else {
    return V::template Dot<COUNT_>(a, b);
  }
}

template <class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Cross3(Simd<T, N> a, Simd<T, N> b) {
  return Shuffle<1, 2, 0, 3>(MulSub(a, Shuffle<1, 2, 0, 3>(b), b * Shuffle<1, 2, 0, 3>(a)));
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> VNormSqr(Simd<T, N> a) {
  static_assert(COUNT == -1 || COUNT >= 2, "Unsupported COUNT");
  static_assert(std::is_floating_point_v<T>, "Requires float or double");
  return VDot<COUNT>(a, a);
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> VNorm(Simd<T, N> a) {
  return Sqrt(VNormSqr<COUNT>(a));
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE T NormSqr(Simd<T, N> a) {
  return Get0(VNormSqr<COUNT>(a));
}

template <int COUNT, class T, int N>
MOCHI_ANY MOCHI_FORCE_INLINE T Norm(Simd<T, N> a) {
  return Sqrt(NormSqr<COUNT>(a));
}

template <int COUNT, class T, int N>
[[nodiscard]] MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Normalize(Simd<T, N> a) {
  // By adding the smallest possible scalar we prevent divide-by-zero and get a zero vector result
  // There is no change in result for any vector longer than.... something very very very small
  return a / (VNorm<COUNT>(a) + std::numeric_limits<T>::min());
}

template <class T, int N>
[[nodiscard]] MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Normalize(Simd<T, N> a, Simd<T, N> normSqr) {
  // By adding the smallest possible scalar we prevent divide-by-zero and get a zero vector result
  // There is no change in result for any vector longer than.... something very very very small
  return a / (Sqrt(normSqr) + std::numeric_limits<T>::min());
}

template <class T, int N>
[[nodiscard]] MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, N> Normalize(Simd<T, N> a, T normSqr) {
  return Normalize(a, Simd<T, N>{normSqr});
}

template <class T>
MOCHI_ANY MOCHI_FORCE_INLINE Simd<T, 4> OrthogonalVector3(Simd<T, 4> a) {
  static_assert(std::is_floating_point_v<T>, "Requires float or double");

  // Project the coordinate of the minimum absolute value
  // then build the orthogonal vector in that subspace

  // Compute mask selecting the minimum absolute value(s)
  auto abs = Abs(a);
  auto absMin = HMin<3>(abs);

  // Build possible orthogonal vectors and select them according to the mask.
  a = ToSimdDirection(a);
  if (absMin == Get<0>(abs)) { // abs(v[0]) was the smallest value (or tied for smallest)
    a = Neg<false, false, true, false>(Shuffle<3, 2, 1, 3>(a));
  } else if (absMin == Get<1>(abs)) { // abs(v[1]) was the smallest value (or tied for smallest)
    a = Neg<true, false, false, false>(Shuffle<2, 3, 0, 3>(a));
  } else { // abs(v[2]) was the smallest value
    a = Neg<false, true, false, false>(Shuffle<1, 0, 3, 3>(a));
  }
  return a;
}

namespace details {

/**
  Determines the smallest supported SIMD size that uses the minimum possible number of native
  registers for the requested lane count.
*/
template <typename T, int kSize, bool kExceedsNativeSize = (kSize > kSimdDefaultSize<T>)>
struct NextSupportedSimdSizeHelper;

template <typename T, int kSize>
struct NextSupportedSimdSizeHelper<T, kSize, true> {
  static_assert(kSize > 0, "SIMD size must be positive.");
  static_assert(Simd<T>::kIsSupported, "Type T is not supported for any size N.");
  static constexpr int value =
      kSimdDefaultSize<T> + NextSupportedSimdSizeHelper<T, kSize - kSimdDefaultSize<T>>::value;
};

template <typename T, int kSize>
struct NextSupportedSimdSizeHelper<T, kSize, false> {
  static_assert(kSize > 0, "SIMD size must be positive.");
  static_assert(Simd<T>::kIsSupported, "Type T is not supported for any size N.");
  static constexpr bool kIsSingleRegister =
      Simd<T, kSize>::kIsSupported && !Simd<T, kSize>::kIsComposite;
  static constexpr int value = std::conditional_t<
      kIsSingleRegister,
      std::integral_constant<int, kSize>,
      NextSupportedSimdSizeHelper<T, kSize + 1>>::value;
};

template <typename T, int kSize>
inline constexpr int kNextSupportedSimdSize = NextSupportedSimdSizeHelper<T, kSize>::value;

} // namespace details

} // namespace mochi

/************************************************************************************
  Reflection support for Simd<T, N>
  Serializes like std::array<T, N>.
*/
#if MOCHI_USE_REFLECTION
template <typename T, int N>
struct SReflectTypeTraits<mochi::Simd<T, N>> {
  static constexpr SReflect::CoreType coreType = SReflect::CoreType::CT_array;
  static SReflect::ArrayTypeInfo const& GetTypeInfo() {
    static auto* s_typeInfo =
        SReflect::MakeFixedArrayTypeInfo<mochi::Simd<T, N>, T, N>("mochi::Simd", true);
    return *s_typeInfo;
  }
};
#endif // MOCHI_USE_REFLECTION
