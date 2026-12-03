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

/**
  This file contains Simd specializations for WebAssembly with the SIMD128 extension.
  Clang declares v128_t as four int32_t lanes, so never subscript `raw`.
*/

#include "../../simd.h" // for IntelliSense

#if MOCHI_USE_SIMD && MOCHI_ARCH_WASM_SIMD128

#include <wasm_simd128.h>

#include <cstdint>

namespace mochi::wasm_simd {

// Byte shuffle pattern lookup table for StoreSelected. Used by Simd<float, 4>, Simd<int, 4>.
MOCHI_CONSERVATIVE_CACHE_ALIGN inline constexpr uint8_t kStoreSelectedShuffleTableS4[16][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15},
    {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15},
    {4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
    {0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 10, 11},
    {4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11},
    {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11},
    {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7},
    {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};

// Splits 12 consecutive 32-bit lanes {a, b, c} into 3 vectors of every third lane.
MOCHI_FORCE_INLINE void
Deinterleave3I32x4(v128_t a, v128_t b, v128_t c, v128_t& out0, v128_t& out1, v128_t& out2) {
  out0 = wasm_i32x4_shuffle(wasm_i32x4_shuffle(a, b, 0, 3, 6, 0), c, 0, 1, 2, 5); // [0,3,6,9]
  out1 = wasm_i32x4_shuffle(wasm_i32x4_shuffle(a, b, 1, 4, 7, 0), c, 0, 1, 2, 6); // [1,4,7,10]
  out2 = wasm_i32x4_shuffle(wasm_i32x4_shuffle(a, b, 2, 5, 0, 0), c, 0, 1, 4, 7); // [2,5,8,11]
}

// Inverse of Deinterleave3I32x4: out0, out1, out2 are the 12 interleaved lanes in memory order.
MOCHI_FORCE_INLINE void
Interleave3I32x4(v128_t a, v128_t b, v128_t c, v128_t& out0, v128_t& out1, v128_t& out2) {
  // a = [0,3,6,9], b = [1,4,7,10], c = [2,5,8,11]
  out0 = wasm_i32x4_shuffle(wasm_i32x4_shuffle(a, b, 0, 4, 1, 0), c, 0, 1, 4, 2); // [0,1,2,3]
  out1 = wasm_i32x4_shuffle(wasm_i32x4_shuffle(b, c, 1, 5, 2, 6), a, 0, 1, 6, 2); // [4,5,6,7]
  out2 = wasm_i32x4_shuffle(wasm_i32x4_shuffle(a, b, 3, 7, 0, 0), c, 6, 0, 1, 7); // [8,9,10,11]
}

// Splits 6 consecutive 64-bit lanes {a, b, c} into 3 vectors of every third lane.
MOCHI_FORCE_INLINE void
Deinterleave3I64x2(v128_t a, v128_t b, v128_t c, v128_t& out0, v128_t& out1, v128_t& out2) {
  out0 = wasm_i64x2_shuffle(a, b, 0, 3); // [0,3]
  out1 = wasm_i64x2_shuffle(a, c, 1, 2); // [1,4]
  out2 = wasm_i64x2_shuffle(b, c, 0, 3); // [2,5]
}

// Inverse of Deinterleave3I64x2: out0, out1, out2 are the 6 interleaved lanes in memory order.
MOCHI_FORCE_INLINE void
Interleave3I64x2(v128_t a, v128_t b, v128_t c, v128_t& out0, v128_t& out1, v128_t& out2) {
  // a = [0,3], b = [1,4], c = [2,5]
  out0 = wasm_i64x2_shuffle(a, b, 0, 2); // [0,1]
  out1 = wasm_i64x2_shuffle(c, a, 0, 3); // [2,3]
  out2 = wasm_i64x2_shuffle(b, c, 1, 3); // [4,5]
}

} // namespace mochi::wasm_simd

/***********************************************************************************************
  Simd Specializations for WebAssembly
*/

// NOTE: Order of these headers matters in some cases. Do not sort alphabetically.

#include "wasm_simd_int_4_inl.h"

#include "wasm_simd_int64_2_inl.h"

#include "wasm_simd_double_2_inl.h"

#include "wasm_simd_float_4_inl.h"

/***********************************************************************************************
  Simd Utilities for WebAssembly
*/

namespace mochi {

// clang-format off
template<> MOCHI_FORCE_INLINE Simd<float, 4> StaticCast<Simd<float, 4>, Simd<int,   4>>(Simd<int,   4> const& a) { return wasm_f32x4_convert_i32x4(a.raw); }
template<> MOCHI_FORCE_INLINE Simd<int,   4> StaticCast<Simd<int,   4>, Simd<float, 4>>(Simd<float, 4> const& a) { return wasm_i32x4_trunc_sat_f32x4(a.raw); }

template<> MOCHI_FORCE_INLINE Simd<double,  2> ReinterpretCast<Simd<double,  2>, Simd<int64_t, 2>>(Simd<int64_t, 2> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<double,  2> ReinterpretCast<Simd<double,  2>, Simd<float,   4>>(Simd<float,   4> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<double,  2> ReinterpretCast<Simd<double,  2>, Simd<int,     4>>(Simd<int,     4> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<int64_t, 2> ReinterpretCast<Simd<int64_t, 2>, Simd<double,  2>>(Simd<double,  2> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<int64_t, 2> ReinterpretCast<Simd<int64_t, 2>, Simd<float,   4>>(Simd<float,   4> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<int64_t, 2> ReinterpretCast<Simd<int64_t, 2>, Simd<int,     4>>(Simd<int,     4> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<float,   4> ReinterpretCast<Simd<float,   4>, Simd<double,  2>>(Simd<double,  2> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<float,   4> ReinterpretCast<Simd<float,   4>, Simd<int64_t, 2>>(Simd<int64_t, 2> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<float,   4> ReinterpretCast<Simd<float,   4>, Simd<int,     4>>(Simd<int,     4> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<int,     4> ReinterpretCast<Simd<int,     4>, Simd<double,  2>>(Simd<double,  2> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<int,     4> ReinterpretCast<Simd<int,     4>, Simd<int64_t, 2>>(Simd<int64_t, 2> const& a) { return a.raw; }
template<> MOCHI_FORCE_INLINE Simd<int,     4> ReinterpretCast<Simd<int,     4>, Simd<float,   4>>(Simd<float,   4> const& a) { return a.raw; }
// clang-format on

} // namespace mochi

#endif // MOCHI_USE_SIMD && MOCHI_ARCH_WASM_SIMD128
