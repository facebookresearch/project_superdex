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

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/half.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/simd.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__AVX2__)
#error For better performance, please enable AVX2 support. Use MSVC flag = "/arch:AVX2", GCC/Clang flag = "-mavx2".
#endif

namespace mochi::simd_test {

// Short hand
inline constexpr real kEps = kDefaultNearEqualEpsilon<real>;

// Return true if (a == b) or if a and b have the same bits (in case of nan)
template <class T>
bool EqualValueOrBits(T a, T b) {
  return (a == b) || (0 == memcmp(&a, &b, sizeof(T)));
}

// Return true if NearEqual(a, b, eps) or if a and b have the same bits (in case of nan)
template <class T>
bool NearEqualValueOrBits(T a, T b, T eps) {
  return NearEqual(a, b, eps) || (0 == memcmp(&a, &b, sizeof(T)));
}

// Unlike Pow, this works at compile time.
[[nodiscard]] constexpr int IntPow(int base, int exponent) {
  return exponent == 0 ? 1 : base * IntPow(base, exponent - 1);
}

// Calls fn with the digits of kPattern in base kNumValues as template arguments.
template <int kNumValues, int kPattern, class Fn, int... kDigits>
void CallWithPattern(Fn const& fn, std::integer_sequence<int, kDigits...>) {
  fn.template operator()<(kPattern / IntPow(kNumValues, kDigits) % kNumValues)...>();
}

// Calls fn.operator()<i0, i1, ...>() for every pattern of kNumIndices indices in [0, kNumValues).
template <int kNumValues, int kNumIndices, class Fn>
void ForEachPattern(Fn const& fn) {
  [&]<int... kPatterns>(std::integer_sequence<int, kPatterns...>) {
    (CallWithPattern<kNumValues, kPatterns>(fn, std::make_integer_sequence<int, kNumIndices>{}),
     ...);
  }(std::make_integer_sequence<int, IntPow(kNumValues, kNumIndices)>{});
}

// Returns {first, first + 1, first + 2, ...}.
template <class V>
[[nodiscard]] V ConsecutiveFrom(double first) {
  std::array<typename V::Scalar, V::kSize> values{};
  for (int i = 0; i < V::kSize; ++i) {
    values[i] = static_cast<typename V::Scalar>(first + i);
  }
  return Load<V>(values.data());
}

template <class V>
void TestShuffle() {
  using T = typename V::Scalar;
  constexpr int kNumIndices = Min(V::kSize, 4); // With 8 lanes, both halves use the same indices.
  V const a = ConsecutiveFrom<V>(1);
  V const b = ConsecutiveFrom<V>(1 + V::kSize);

  ForEachPattern<kNumIndices, kNumIndices>([&]<int... kIndices>() {
    std::array<int, kNumIndices> const indices = {kIndices...};
    std::array<T, V::kSize> one{};
    std::array<T, V::kSize> two{};
    for (int i = 0; i < V::kSize; ++i) {
      int const lane = i % kNumIndices;
      int const source = i - lane + indices[lane];
      one[i] = a[source];
      two[i] = lane < kNumIndices / 2 ? a[source] : b[source];
    }

    EXPECT_EQ(Load<V>(one.data()), Shuffle<kIndices...>(a));
    if constexpr (kNumIndices == 4) { // 2-lane types only shuffle one vector.
      EXPECT_EQ(Load<V>(two.data()), Shuffle<kIndices...>(a, b));
    }
  });
}

template <class V>
void TestBlend() {
  using T = typename V::Scalar;
  V const a = ConsecutiveFrom<V>(1);
  V const b = ConsecutiveFrom<V>(1 + V::kSize);

  ForEachPattern<2, V::kSize>([&]<int... kFromB>() {
    std::array<int, V::kSize> const fromB = {kFromB...};
    std::array<T, V::kSize> expected{};
    for (int i = 0; i < V::kSize; ++i) {
      expected[i] = fromB[i] ? b[i] : a[i];
    }
    EXPECT_EQ(Load<V>(expected.data()), Blend<kFromB...>(a, b));
  });
}

template <class V>
void TestBroadcast() {
  using T = typename V::Scalar;
  V const v = ConsecutiveFrom<V>(1.1); // Not integers in floating-point types.
  ForEachPattern<V::kSize, 1>([&]<int i>() {
    T const scalar = T(i + 1.1);
    std::array<T, V::kSize> expected{};
    expected.fill(scalar);
    EXPECT_EQ(Load<V>(expected.data()), Broadcast<V>(scalar));
    EXPECT_EQ(Load<V>(expected.data()), Broadcast<V>(&scalar));
    EXPECT_EQ(Load<V>(expected.data()), Broadcast<i>(v));
    EXPECT_EQ(Load<V>(expected.data()), Broadcast(v, i));
  });
}

template <class V>
void TestGet() {
  using T = typename V::Scalar;
  for (int first = -V::kSize; first <= 1; ++first) { // All signs, in every lane.
    V const v = ConsecutiveFrom<V>(first);
    EXPECT_EQ(T(first), Get0(v));
    ForEachPattern<V::kSize, 1>([&]<int i>() {
      EXPECT_EQ(T(first + i), Get<i>(v));
      EXPECT_EQ(T(first + i), v[i]);
    });
  }
}

template <class V>
void TestGetHalf() {
  using T = typename V::Scalar;
  using HalfV = Simd<T, V::kSize / 2>;
  V const v = ConsecutiveFrom<V>(1);
  ForEachPattern<2, 1>([&]<int iHalf>() {
    EXPECT_EQ(ConsecutiveFrom<HalfV>(1 + iHalf * HalfV::kSize), GetHalf<iHalf>(v));
  });
}

template <class V>
void TestSet() {
  using T = typename V::Scalar;
  V const v = ConsecutiveFrom<V>(1);
  for (T const value : {T(99), T(-99)}) {
    ForEachPattern<V::kSize, 1>([&]<int i>() {
      std::array<T, V::kSize> expected{};
      Store(expected.data(), v);
      expected[i] = value;
      EXPECT_EQ(Load<V>(expected.data()), Set<i>(v, value));
      EXPECT_EQ(Load<V>(expected.data()), Set(v, i, value));
    });
  }
}

// Builds every mask with SimdMask, and checks IsTrue<i> for each lane.
template <class V>
void TestSimdMaskAndIsTrue() {
  for (int bits = 0; bits < 1 << V::kSize; ++bits) {
    auto const isLaneTrue = [bits](int lane) { return ((bits >> lane) & 1) != 0; };
    V const mask = [&]<int... kLanes>(std::integer_sequence<int, kLanes...>) {
      return SimdMask<V>(isLaneTrue(kLanes)...);
    }(std::make_integer_sequence<int, V::kSize>{});
    ForEachPattern<V::kSize, 1>([&]<int i>() { EXPECT_EQ(isLaneTrue(i), IsTrue<i>(mask) != 0); });
  }
}

template <class T, class VecType>
void TestUnaryFunction(
    std::function<T(T)> scalarFn,
    std::function<VecType(VecType)> vectorFn,
    std::function<bool(T, T)> compareFn,
    T min = T(-VecType::kSize),
    T max = T(VecType::kSize)) {
  ASSERT_GE(max, min);
  constexpr double kOriginalFractions[] = {0.05, 0.95, 0.4, 0.6, 0.3, 0.7, 0.45, 0.55};
  std::array<T, VecType::kSize> values{};
  for (int i = 0; i < VecType::kSize; ++i) {
    double const fraction = i < 8
        ? kOriginalFractions[i]
        : static_cast<double>(i - 7) / static_cast<double>(VecType::kSize - 7);
    values[i] = T(min + fraction * (max - min));
  }
  auto result = vectorFn(Load<VecType>(values.data()));
  for (int i = 0; i < VecType::kSize; ++i) {
    T expected = scalarFn(values[i]);
    T actual = result[i];
    EXPECT_TRUE(compareFn(expected, actual)) << "exepcted " << expected << ", but got " << actual;
  }
  // Also test +/- zero
  T const kZeros[] = {T(0), -T(0)};
  for (auto const& val : kZeros) {
    result = vectorFn(VecType{val});
    T expected = scalarFn(val);
    for (int i = 0; i < VecType::kSize; ++i) {
      T actual = result[i];
      EXPECT_TRUE(compareFn(expected, actual));
    }
  }
}

// Expects vectorFn to match scalarFn, evaluated in double, at values: within maxUlps where the
// result is finite, and exactly where it is inf or NaN.
template <class VecType, class ScalarFn, class VectorFn>
void ExpectMatchesDoubleFn(
    ScalarFn scalarFn,
    VectorFn vectorFn,
    DynamicArray<typename VecType::Scalar> values,
    int maxUlps) {
  using T = typename VecType::Scalar;
  values.resize(RoundUp(isize(values), VecType::kSize), T(1));

  for (int i = 0; i < isize(values); i += VecType::kSize) {
    VecType const result = vectorFn(Load<VecType>(&values[i]));
    for (int j = 0; j < VecType::kSize; ++j) {
      T const expected = static_cast<T>(scalarFn(static_cast<double>(values[i + j])));
      if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(result[j]));
      } else if (std::isinf(expected)) {
        EXPECT_EQ(expected, result[j]);
      } else {
        T const ulp =
            std::nextafter(Abs(expected), std::numeric_limits<T>::infinity()) - Abs(expected);
        EXPECT_LE(Abs(result[j] - expected), maxUlps * ulp);
      }
    }
  }
}

// Test Ln against std::log over positive normal and denormal values of every exponent, every 2^-16
// in [1/2, 2), values near 1 and special values, each special value next to a regular one.
template <class VecType>
void TestLn() {
  using T = typename VecType::Scalar;
  constexpr T kInf = std::numeric_limits<T>::infinity();
  constexpr int kMaxUlps = details::kUseSvml ? 5 : 2; // SVML's Ln is off by up to 4 ulp in float.
  DynamicArray<T> values = {std::numeric_limits<T>::max()};
  for (T power = std::numeric_limits<T>::denorm_min(); power <= std::numeric_limits<T>::max() / 2;
       power *= 2) {
    for (T factor : {T(1), T(1.1), T(1.4142), T(1.5), T(1.99)}) {
      values.push_back(power * factor);
    }
  }
  for (int i = 0; i < 3 << 15; ++i) {
    values.push_back(T(0.5) + T(i) / T(1 << 16));
  }
  for (T delta : {T(1e-6), T(1e-3), T(0.1)}) {
    values.push_back(1 + delta);
    values.push_back(1 - delta);
  }
  for (T special :
       {T(0),
        -T(0),
        kInf,
        -kInf,
        T(-1),
        -std::numeric_limits<T>::denorm_min(),
        std::numeric_limits<T>::quiet_NaN()}) {
    values.push_back(special);
    values.push_back(T(2));
  }

  ExpectMatchesDoubleFn<VecType>(
      [](double a) { return std::log(a); },
      [](VecType a) { return Ln(a); },
      std::move(values),
      kMaxUlps);
}

// Test Exp against std::exp at small values, special values (each next to a regular one), and every
// 2^-16 of the range of normal results except its top 0.6 ln(2), where Exp may overflow early.
template <class VecType>
void TestExp() {
  using T = typename VecType::Scalar;
  constexpr T kInf = std::numeric_limits<T>::infinity();
  constexpr int kMaxUlps = details::kUseSvml ? 4 : 1; // SVML's Exp is off by up to 3 ulp.
  // std::log can round log(min) down, to an input whose result is denormal.
  T const lo = std::nextafter(std::log(std::numeric_limits<T>::min()), T(0));
  T const hi = std::log(std::numeric_limits<T>::max()) - T(0.6) * kLn2<T>;
  DynamicArray<T> values;
  for (int i = 0; i <= 1 << 16; ++i) {
    values.push_back(lo + (hi - lo) * T(i) / T(1 << 16));
  }
  for (T delta : {T(1e-6), T(1e-3)}) {
    values.push_back(delta);
    values.push_back(-delta);
  }
  for (T special :
       {T(0), -T(0), kInf, -kInf, T(1000), T(-1000), std::numeric_limits<T>::quiet_NaN()}) {
    values.push_back(special);
    values.push_back(T(1));
  }

  ExpectMatchesDoubleFn<VecType>(
      [](double a) { return std::exp(a); },
      [](VecType a) { return Exp(a); },
      std::move(values),
      kMaxUlps);
}

// Test Tanh against std::tanh over values of both signs and every exponent including denormals,
// every 2^-16 in [-1, 1], 2^16 steps across [-20, 20], adjacent values around every switch of the
// range reduction's exponent and special values, each special value next to a regular one.
template <class VecType>
void TestTanh() {
  using T = typename VecType::Scalar;
  constexpr T kInf = std::numeric_limits<T>::infinity();
  constexpr T kMax = std::numeric_limits<T>::max();
  constexpr T kNaN = std::numeric_limits<T>::quiet_NaN();
  // SVML's Tanh is off by up to 3.6 ulp and ours by up to 2.6: up to 3 ulp from the reference,
  // which on Windows and macOS is the platform's double tanh (within 1.3 ulp). On wasm, it is
  // musl's double tanh, whose error of up to 2 ulp can add a fourth.
  constexpr bool kImpreciseReference = std::is_same_v<T, double> && MOCHI_PLATFORM_WEB;
  constexpr int kMaxUlps = details::kUseSvml || kImpreciseReference ? 4 : 3;
  DynamicArray<T> sweep;
  DynamicArray<T> values;
  for (int i = 0; i <= 1 << 16; ++i) {
    T const v = T(-20) + T(40) * T(i) / T(1 << 16);
    sweep.push_back(v);
    values.push_back(v);
  }
  sweep.resize(RoundUp(isize(sweep), VecType::kSize), T(20));
  for (T power = std::numeric_limits<T>::denorm_min(); power <= kMax / 2; power *= 2) {
    for (T factor : {T(1), T(1.1), T(1.4142), T(1.5), T(1.99)}) {
      values.push_back(power * factor);
      values.push_back(-power * factor);
    }
  }
  for (int i = -(1 << 16); i <= 1 << 16; ++i) {
    values.push_back(T(i) / T(1 << 16));
  }
  for (T special : {T(0), -T(0), kInf, -kInf, kMax, -kMax, kNaN, -kNaN}) {
    values.push_back(special);
    values.push_back(T(1));
  }

  // Adjacent values around each |a| = (k + 1/2) ln(2) / 2 below the clamp at 20, where the exponent
  // n of exp(-2|a|) = 2^n exp(r) switches.
  DynamicArray<T> seams;
  for (int k = 0; k < 58; ++k) {
    T p = static_cast<T>((k + 0.5) * kLn2<double> / 2);
    for (int i = 0; i < 16; ++i) {
      p = std::nextafter(p, T(0));
    }
    for (int i = 0; i < 32; ++i) {
      seams.push_back(p);
      values.push_back(p);
      values.push_back(-p);
      p = std::nextafter(p, kInf);
    }
  }

  // Evaluated in long double: glibc's double tanh is off by up to 2.2 ulp.
  ExpectMatchesDoubleFn<VecType>(
      [](double a) { return static_cast<double>(std::tanh(static_cast<long double>(a))); },
      [](VecType a) { return Tanh(a); },
      std::move(values),
      kMaxUlps);

  // Check |tanh(x)| <= 1 on [-20, 20] and around the switches of n (plus non-decreasing order on
  // non-SVML builds; SVML's approximation is not monotonic).
  auto checkMonotonic = [](DynamicArray<T> const& sorted) {
    [[maybe_unused]] T prev = T(-1);
    for (int i = 0; i + VecType::kSize <= isize(sorted); i += VecType::kSize) {
      VecType const res = Tanh(Load<VecType>(&sorted[i]));
      for (int j = 0; j < VecType::kSize; ++j) {
        if constexpr (!details::kUseSvml) {
          EXPECT_GE(res[j], prev);
          prev = res[j];
        }
        EXPECT_LE(Abs(res[j]), T(1));
      }
    }
  };
  checkMonotonic(sweep);
  checkMonotonic(seams);

  // Verify +-0 sign preservation and exact +-inf saturation.
  VecType const posZero = Tanh(VecType(T(0)));
  VecType const negZero = Tanh(VecType(-T(0)));
  VecType const posInf = Tanh(VecType(kInf));
  VecType const negInf = Tanh(VecType(-kInf));
  for (int j = 0; j < VecType::kSize; ++j) {
    EXPECT_EQ(T(0), posZero[j]);
    EXPECT_FALSE(std::signbit(posZero[j]));
    EXPECT_EQ(T(0), negZero[j]);
    EXPECT_TRUE(std::signbit(negZero[j]));
    EXPECT_EQ(T(1), posInf[j]);
    EXPECT_EQ(T(-1), negInf[j]);
  }
}

// Test a unary Simd function by comparing it to a known scalar function, for a list of user-defined
// test values. Usef ro
template <class SimdT>
inline void TestSimdTrigFunction(
    std::function<double(double)> expectedScalarFn,
    std::function<SimdT(SimdT)> actualSimdFn,
    Span<double const> values) {
  constexpr double kEpsilonSingle =
      1.2e-7; // Our custom implementation of sin/cos could use a smaller tolerance, but not SVML.
  constexpr double kEpsilonDouble = 1.0e-15;
  constexpr double kEpsilon =
      std::is_same_v<double, typename SimdT::Scalar> ? kEpsilonDouble : kEpsilonSingle;
  [[maybe_unused]] double maxDiffValue = 0_r;
  [[maybe_unused]] double maxDiffAngle = 0_r;
  for (int i = 0; i + SimdT::kSize <= isize(values); ++i) {
    auto inputAngles = Load<Simd<double, SimdT::kSize>>(&values[i]);
    double expectedVec[SimdT::kSize];
    for (int j = 0; j < SimdT::kSize; ++j) {
      expectedVec[j] = expectedScalarFn(inputAngles[j]);
    }
    SimdT actualVec = actualSimdFn(StaticCast<SimdT>(inputAngles));
    for (int j = 0; j < SimdT::kSize; ++j) {
      double angle = inputAngles[j];
      double expected = expectedVec[j];
      double actual = actualVec[j];
      EXPECT_NEAR(expected, actual, kEpsilon) << "At value: " << angle;
      double diff = Abs(expected - actual);
      if (diff > maxDiffValue) {
        maxDiffValue = diff;
        maxDiffAngle = angle;
      }
    }
  }

  // Uncommnet to print the max error
  // printf("Max error = %.17g, at value %.17g\n", maxDiffValue, maxDiffAngle);
}

template <class T, class VecType>
void TestBinaryFunction(
    std::function<T(T, T)> const& scalarFn,
    std::function<VecType(VecType, VecType)> vectorFn,
    std::function<bool(T, T)> compareFn) {
  std::array<T, VecType::kSize> valuesA{};
  std::array<T, VecType::kSize> valuesB{};
  for (int i = 0; i < VecType::kSize; ++i) {
    valuesA[i] = T((i % 2 == 0 ? 1.0 : -1.0) * (i + 1.25));
    valuesB[i] = T((i % 3 == 0 ? -1.0 : 1.0) * (i + 2.5));
  }
  auto va = Load<VecType>(valuesA.data());
  auto vb = Load<VecType>(valuesB.data());
  auto result = vectorFn(va, vb);
  for (int i = 0; i < VecType::kSize; ++i) {
    T expected = scalarFn(valuesA[i], valuesB[i]);
    T actual = result[i];
    EXPECT_TRUE(compareFn(expected, actual));
  }
}

template <class T, class VecType>
void TestTernaryFunction(
    std::function<T(T, T, T)> const& scalarFn,
    std::function<VecType(VecType, VecType, VecType)> vectorFn,
    std::function<bool(T, T)> compareFn) {
  std::array<T, VecType::kSize> valuesA{};
  std::array<T, VecType::kSize> valuesB{};
  std::array<T, VecType::kSize> valuesC{};
  for (int i = 0; i < VecType::kSize; ++i) {
    valuesA[i] = T((i % 2 == 0 ? 1.0 : -1.0) * (i + 1.25));
    valuesB[i] = T((i % 3 == 0 ? -1.0 : 1.0) * (i + 2.5));
    valuesC[i] = T((i % 4 < 2 ? 1.0 : -1.0) * (VecType::kSize - i + 0.75));
  }
  auto va = Load<VecType>(valuesA.data());
  auto vb = Load<VecType>(valuesB.data());
  auto vc = Load<VecType>(valuesC.data());
  auto result = vectorFn(va, vb, vc);
  for (int i = 0; i < VecType::kSize; ++i) {
    T expected = scalarFn(valuesA[i], valuesB[i], valuesC[i]);
    T actual = result[i];
    EXPECT_TRUE(compareFn(expected, actual));
  }
}

#define MOCHI_SIMD_TEST_UNARY_FN_NEAR(VecType, VecFn, ScalarFn, eps)                      \
  TEST(VecType, VecFn) {                                                                  \
    TestUnaryFunction<VecType::Scalar, VecType>(                                          \
        [](auto a) { return ScalarFn(a); },                                               \
        [](auto a) { return VecFn(a); },                                                  \
        [](auto a, auto b) { return NearEqualValueOrBits(a, b, VecType::Scalar(eps)); }); \
  }

#define MOCHI_SIMD_TEST_LIMIT_RANGE_UNARY_FN_NEAR(VecType, VecFn, ScalarFn, min, max, eps) \
  TEST(VecType, VecFn) {                                                                   \
    TestUnaryFunction<VecType::Scalar, VecType>(                                           \
        [](auto a) { return ScalarFn(a); },                                                \
        [](auto a) { return VecFn(a); },                                                   \
        [](auto a, auto b) { return NearEqualValueOrBits(a, b, VecType::Scalar(eps)); },   \
        VecType::Scalar(min),                                                              \
        VecType::Scalar(max));                                                             \
  }

#define MOCHI_SIMD_TEST_UNARY_FN_EXACT(VecType, VecFn, ScalarFn) \
  TEST(VecType, VecFn) {                                         \
    TestUnaryFunction<VecType::Scalar, VecType>(                 \
        [](auto a) { return ScalarFn(a); },                      \
        [](auto a) { return VecFn(a); },                         \
        [](auto a, auto b) { return EqualValueOrBits(a, b); });  \
  }

// Test binary function. Expact approximate results.
#define MOCHI_SIMD_TEST_BINARY_FN_NEAR(VecType, VecFn, ScalarFn, eps)                     \
  TEST(VecType, VecFn) {                                                                  \
    TestBinaryFunction<VecType::Scalar, VecType>(                                         \
        [](auto a, auto b) { return ScalarFn(a, b); },                                    \
        [](auto a, auto b) { return VecFn(a, b); },                                       \
        [](auto a, auto b) { return NearEqualValueOrBits(a, b, VecType::Scalar(eps)); }); \
  }

// Test binary function. Expect exact results.
#define MOCHI_SIMD_TEST_BINARY_FN_EXACT(VecType, VecFn, ScalarFn) \
  TEST(VecType, VecFn) {                                          \
    TestBinaryFunction<VecType::Scalar, VecType>(                 \
        [](auto a, auto b) { return ScalarFn(a, b); },            \
        [](auto a, auto b) { return VecFn(a, b); },               \
        [](auto a, auto b) { return EqualValueOrBits(a, b); });   \
  }

// Test ternary function. Expact approximate results.
#define MOCHI_SIMD_TEST_TERNARY_FN_NEAR(VecType, VecFn, ScalarFn, eps)                    \
  TEST(VecType, VecFn) {                                                                  \
    TestTernaryFunction<VecType::Scalar, VecType>(                                        \
        [](auto a, auto b, auto c) { return ScalarFn(a, b, c); },                         \
        [](auto a, auto b, auto c) { return VecFn(a, b, c); },                            \
        [](auto a, auto b) { return NearEqualValueOrBits(a, b, VecType::Scalar(eps)); }); \
  }

// Test unary bitwise operator. Expect exact bitwise results.
#define MOCHI_SIMD_TEST_UNARY_BITWISE_OP(VecType, OpName, Op)           \
  TEST(VecType, OpName) {                                               \
    TestUnaryFunction<VecType::Scalar, VecType>(                        \
        [](auto a) {                                                    \
          uint64_t ia;                                                  \
          memcpy(&ia, &a, sizeof(a));                                   \
          uint64_t ix = Op ia;                                          \
          VecType::Scalar result;                                       \
          memcpy(&result, &ix, sizeof(result));                         \
          return result;                                                \
        },                                                              \
        [](auto a) { return Op a; },                                    \
        [](auto a, auto b) { return memcmp(&a, &b, sizeof(a)) == 0; }); \
  }

// Test binary bitwise operator. Expect exact bitwise results.
#define MOCHI_SIMD_TEST_BINARY_BITWISE_OP(VecType, OpName, Op)          \
  TEST(VecType, OpName) {                                               \
    TestBinaryFunction<VecType::Scalar, VecType>(                       \
        [](auto a, auto b) {                                            \
          uint64_t ia, ib;                                              \
          memcpy(&ia, &a, sizeof(a));                                   \
          memcpy(&ib, &b, sizeof(b));                                   \
          uint64_t ix = ia Op ib;                                       \
          VecType::Scalar result;                                       \
          memcpy(&result, &ix, sizeof(result));                         \
          return result;                                                \
        },                                                              \
        [](auto a, auto b) { return a Op b; },                          \
        [](auto a, auto b) { return memcmp(&a, &b, sizeof(a)) == 0; }); \
  }

// Test binary logical operator on SIMD masks. Verifies that for the four broadcast combinations
// of true (all-bits-1) and false (all-bits-0) operands, LogicalOp produces the same bits as the
// corresponding BitwiseOp.
#define MOCHI_SIMD_TEST_BINARY_LOGICAL_OP(VecType, OpName, LogicalOp, BitwiseOp) \
  TEST(VecType, OpName) {                                                        \
    auto const vFalse = SimdZero<VecType>();                                     \
    auto const vTrue = ~vFalse;                                                  \
    auto const checkOp = [](VecType a, VecType b) {                              \
      VecType const logical = a LogicalOp b;                                     \
      VecType const bitwise = a BitwiseOp b;                                     \
      EXPECT_TRUE(memcmp(&logical, &bitwise, sizeof(VecType)) == 0);             \
    };                                                                           \
    checkOp(vTrue, vTrue);                                                       \
    checkOp(vTrue, vFalse);                                                      \
    checkOp(vFalse, vTrue);                                                      \
    checkOp(vFalse, vFalse);                                                     \
  }

// Tests details::IsValidLogicalMask: returns true for all-bits-0 and all-bits-1 masks
// (per lane), false for any lane with a partial bit pattern.
#define MOCHI_SIMD_TEST_IS_VALID_LOGICAL_MASK(VecType)                                        \
  TEST(VecType, IsValidLogicalMask) {                                                         \
    auto const vFalse = SimdZero<VecType>();                                                  \
    auto const vTrue = ~vFalse;                                                               \
    EXPECT_TRUE(mochi::details::IsValidLogicalMask(vFalse));                                  \
    EXPECT_TRUE(mochi::details::IsValidLogicalMask(vTrue));                                   \
    /* Corrupt one lane at a time and verify the per-lane reduction catches it.            */ \
    /* Use memcpy (not reinterpret_cast<Scalar*>) to side-step strict-aliasing UB:         */ \
    for (int i = 0; i < VecType::kSize; ++i) {                                                \
      auto vMixed = vFalse;                                                                   \
      typename VecType::Scalar const laneValue{1};                                            \
      memcpy(                                                                                 \
          reinterpret_cast<char*>(&vMixed) + i * sizeof(laneValue),                           \
          &laneValue,                                                                         \
          sizeof(laneValue));                                                                 \
      EXPECT_FALSE(mochi::details::IsValidLogicalMask(vMixed));                               \
    }                                                                                         \
  }

// Test unary operator. Expect exact results.
#define MOCHI_SIMD_TEST_UNARY_OP_EXACT(VecType, OpName, Op)     \
  TEST(VecType, OpName) {                                       \
    TestUnaryFunction<VecType::Scalar, VecType>(                \
        [](auto a) { return Op a; },                            \
        [](auto a) { return Op a; },                            \
        [](auto a, auto b) { return EqualValueOrBits(a, b); }); \
  }

// Test binary operator. Expact approximate results.
#define MOCHI_SIMD_TEST_BINARY_OP_NEAR(VecType, OpName, Op, eps)                          \
  TEST(VecType, OpName) {                                                                 \
    TestBinaryFunction<VecType::Scalar, VecType>(                                         \
        [](auto a, auto b) { return a Op b; },                                            \
        [](auto a, auto b) { return a Op b; },                                            \
        [](auto a, auto b) { return NearEqualValueOrBits(a, b, VecType::Scalar(eps)); }); \
  }

// Test binary operator. Expect exact results.
#define MOCHI_SIMD_TEST_BINARY_OP_EXACT(VecType, OpName, Op)    \
  TEST(VecType, OpName) {                                       \
    TestBinaryFunction<VecType::Scalar, VecType>(               \
        [](auto a, auto b) { return a Op b; },                  \
        [](auto a, auto b) { return a Op b; },                  \
        [](auto a, auto b) { return EqualValueOrBits(a, b); }); \
  }

#define MOCHI_SIMD_TEST_SCALAR_CONVERSIONS(VecType)                                 \
  /* Conversion from bool is explicitly disallowed */                               \
  static_assert(!std::is_constructible_v<VecType, bool>);                           \
  static_assert(!std::is_assignable_v<VecType&, bool>);                             \
  /* Other conversions are allowed (consistent with C++ scalar conversion rules) */ \
  static_assert(std::is_constructible_v<VecType, Half>);                            \
  static_assert(std::is_constructible_v<VecType, int>);                             \
  static_assert(std::is_constructible_v<VecType, int64_t>);                         \
  static_assert(std::is_constructible_v<VecType, float>);                           \
  static_assert(std::is_constructible_v<VecType, double>);                          \
  static_assert(std::is_assignable_v<VecType&, Half>);                              \
  static_assert(std::is_assignable_v<VecType&, int>);                               \
  static_assert(std::is_assignable_v<VecType&, int64_t>);                           \
  static_assert(std::is_assignable_v<VecType&, float>);                             \
  static_assert(std::is_assignable_v<VecType&, double>);

#define MOCHI_SIMD_TEST_SCALAR_CONVERSIONS_TO_HALF(VecType)  \
  /* Conversion from bool is explicitly disallowed */        \
  static_assert(!std::is_constructible_v<VecType, bool>);    \
  static_assert(!std::is_assignable_v<VecType&, bool>);      \
  /* Conversion from Half is OK (broadcast) */               \
  static_assert(std::is_constructible_v<VecType, Half>);     \
  static_assert(std::is_assignable_v<VecType&, Half>);       \
  /* Other conversions require an explicit cast to Half */   \
  static_assert(!std::is_constructible_v<VecType, int>);     \
  static_assert(!std::is_constructible_v<VecType, int64_t>); \
  static_assert(!std::is_constructible_v<VecType, float>);   \
  static_assert(!std::is_constructible_v<VecType, double>);  \
  static_assert(!std::is_assignable_v<VecType&, int>);       \
  static_assert(!std::is_assignable_v<VecType&, int64_t>);   \
  static_assert(!std::is_assignable_v<VecType&, float>);     \
  static_assert(!std::is_assignable_v<VecType&, double>);

// Test Equal<N>/NotEqual<N> on a SIMD vector pair, plus the operator forms when N == V::kSize.
// NotEqual<N> for N > 1 routes through V::AnyTrue<N>, which is not implemented for Simd<int64_t,N>
// (Vec2l, Vec4l). For Vec4l (composite) the failure is deep inside AnyTrue's body, so a
// `requires` SFINAE check cannot detect it. Use an explicit scalar-type gate that matches the
// original int64x2/int64x4 special-case.
template <int N, class V>
void ExpectEqual(bool expect, V a, V b) {
  EXPECT_EQ(expect, Equal<N>(a, b));
  if constexpr (N == 1 || !std::is_same_v<typename V::Scalar, int64_t>) {
    EXPECT_EQ(!expect, NotEqual<N>(a, b));
  }
  if constexpr (N == V::kSize) {
    EXPECT_EQ(expect, (a == b));
    EXPECT_EQ(!expect, (a != b));
  }
}

// Expects store(ptr), with ptr in a buffer of 911s, to write 1, 2, ..., n to the first n
// elements of ptr and nothing else.
template <class V, class StoreFn>
void ExpectStoresFirstLanes(int n, StoreFn store) {
  using Scalar = typename V::Scalar;
  // NOTE: A vector rather than an array on the stack, to work around an MSVC optimizer bug.
  std::vector<Scalar> result(V::kSize + 2, Scalar(911));
  auto expected = result;
  for (int i = 1; i <= n; ++i) {
    expected[i] = Scalar(i);
  }
  store(result.data() + 1);
  EXPECT_EQ(expected, result);
}

template <int N, class V>
void ExpectStoreN(V v) {
  ExpectStoresFirstLanes<V>(N, [&](auto* ptr) { Store<N>(ptr, v); });
}

template <class V, size_t... Is>
void ExpectStoreNForEachN(V v, std::index_sequence<Is...>) {
  (ExpectStoreN<static_cast<int>(Is)>(v), ...);
}

// Tests Store<N> for every N, Store with a runtime count, and the full Store, on a vector v that
// holds 1, 2, 3, ...
template <class V>
void TestStore(V v) {
  Store<0>(static_cast<typename V::Scalar*>(nullptr), v);
  ExpectStoreNForEachN(v, std::make_index_sequence<V::kSize + 1>{});
  for (int n = 0; n <= V::kSize; ++n) {
    ExpectStoresFirstLanes<V>(n, [&](auto* ptr) { Store(ptr, v, n); });
  }
  ExpectStoresFirstLanes<V>(V::kSize, [&](auto* ptr) { Store(ptr, v); });
}

// Build a list of values useful for testing functions like sin and cos.
inline DynamicArray<double> GetTrigTestValues() {
  DynamicArray<double> vals;
  vals.reserve((32 + static_cast<int>(6 * kPI / 0.001)) * 2);

  // Start with angles on exact 45 degree boundaries
  for (int i = 0; i < 32; ++i) {
    vals.push_back((kPI * 0.25) * i);
  }

  // Add many more angles at fine subdivisions
  for (double r = 0_r; r < 4 * kPI; r += 0.001) {
    vals.push_back(r);
  }

  // Some large values
  constexpr double kLargeValue = 1.0e6;
  for (double r = 0_r; r < 2 * kPI; r += 0.001) {
    vals.push_back(r + kLargeValue);
  }

  // Duplicate all values and flip the sign
  int n = isize(vals);
  vals.reserve(2 * n);
  for (int i = 0; i < n; ++i) {
    vals.push_back(-vals[i]);
  }

  return vals;
}

} // namespace mochi::simd_test
