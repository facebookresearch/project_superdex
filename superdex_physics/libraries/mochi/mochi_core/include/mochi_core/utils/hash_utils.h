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

#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/debug.h>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <type_traits>

namespace mochi {

// The splitmix64 finalizer, a bijective mix of the bits of x.
[[nodiscard]] constexpr uint64_t MixBits(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Hash of the integer or enum values in a range, independent of their order: the sum of their mixed
// bits.
template <typename Range>
[[nodiscard]] constexpr uint64_t HashUnordered(Range const& values) {
  using Value = std::decay_t<decltype(*std::begin(values))>;
  static_assert(
      std::is_integral_v<Value> || std::is_enum_v<Value>, "Values must be integers or enums.");
  uint64_t hash = 0;
  for (auto const value : values) {
    // Add the splitmix64 increment first so that 0 counts too, since MixBits(0) is 0.
    hash += MixBits(static_cast<uint64_t>(value) + kGoldenRatio64);
  }
  return hash;
}

// Slot of an integer in a hash table with 2^log2NumSlots slots. Faster than MixBits, which also
// mixes the low bits.
[[nodiscard]] MOCHI_FORCE_INLINE constexpr size_t HashToSlot(uint64_t x, int log2NumSlots) {
  MOCHI_ASSERT_VERBOSE(log2NumSlots > 0 && log2NumSlots < 64);

  // Multiply twice. Once can put many evenly spaced integers in neighboring slots, for example if
  // they are a large Fibonacci number apart.
  x *= kGoldenRatio64;
  x = (x ^ (x >> 32)) * kGoldenRatio64;
  return static_cast<size_t>(x >> (64 - log2NumSlots));
}

} // namespace mochi
