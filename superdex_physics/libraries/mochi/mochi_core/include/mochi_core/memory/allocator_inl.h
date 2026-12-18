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

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/debug.h>

#include "allocator.h" // Reverse include for Intellisense

namespace mochi {

/*********************************************************************************************
  Macros
*/

#if MOCHI_ALLOCATOR_DEBUG
#if MOCHI_HAS_VA_OPT
#define MOCHI_ALLOCATOR_ASSERT(condition_without_side_effects, ...) \
  MOCHI_ASSERT(condition_without_side_effects __VA_OPT__(, ) __VA_ARGS__)
#else
// Strict C++17 compatibility requires __VA_ARGS__ to be non-empty, to prevent a trailing comma.
// Therefore, MOCHI_ALLOCATOR_ASSERT must always have a message string in C++17 limited headers,
// even if the information in that string is redundant.
#define MOCHI_ALLOCATOR_ASSERT(condition_without_side_effects, ...) \
  MOCHI_ASSERT(condition_without_side_effects, __VA_ARGS__)
#endif
#else
#define MOCHI_ALLOCATOR_ASSERT(...)
#endif

/*********************************************************************************************
  Allocator
*/

inline void* Allocator::allocate(std::size_t sizeInBytes, std::size_t alignment) {
  MOCHI_ALLOCATOR_ASSERT(IsPowerOfTwo(alignment), "Alignment must be a power of two");
  void* ptr = do_allocate(sizeInBytes, alignment);
  MOCHI_ALLOCATOR_ASSERT(
      ptr != nullptr || sizeInBytes == 0, "Allocation failed without throwing an exception");
  MOCHI_ALLOCATOR_ASSERT(
      !(reinterpret_cast<intptr_t>(ptr) & (alignment - 1)),
      "Address does not have the requested alignment of %zu bytes",
      alignment);
  return ptr;
}

inline void Allocator::deallocate(void* ptr, std::size_t sizeInBytes, std::size_t alignment) {
  MOCHI_ALLOCATOR_ASSERT(IsPowerOfTwo(alignment), "Alignment must be a power of two");
  MOCHI_ALLOCATOR_ASSERT(
      !(reinterpret_cast<intptr_t>(ptr) & (alignment - 1)),
      "Address does not have the stated alignment");
  return do_deallocate(ptr, sizeInBytes, alignment);
}

inline bool Allocator::is_equal(Allocator const& other) const noexcept {
  return this == &other || do_is_equal(other);
}

/*********************************************************************************************
  Default Allocator
*/

namespace details {

// Plain operator new(n) only guarantees the alignment of objects of size n: alignments of at most
// __STDCPP_DEFAULT_NEW_ALIGNMENT__ that divide n, and none for n = 0.
[[nodiscard]] MOCHI_FORCE_INLINE constexpr bool NeedsAlignedNew(
    size_t sizeInBytes,
    size_t alignment) {
  return alignment > __STDCPP_DEFAULT_NEW_ALIGNMENT__ || sizeInBytes == 0 ||
      (sizeInBytes & (alignment - 1)) != 0;
}

} // namespace details

inline void* DefaultAllocator::do_allocate(size_t sizeInBytes, size_t alignment) {
  if (details::NeedsAlignedNew(sizeInBytes, alignment)) {
    // Unreal's Binned3 can return 8-byte slots even when asked for 16-byte alignment.
    return ::operator new(Max(sizeInBytes, alignment), std::align_val_t(alignment));
  }

  return ::operator new(sizeInBytes);
}

inline void DefaultAllocator::do_deallocate(void* ptr, size_t sizeInBytes, size_t alignment) {
  if (details::NeedsAlignedNew(sizeInBytes, alignment)) {
    ::operator delete(ptr, std::align_val_t(alignment));
    return;
  }

  ::operator delete(ptr);
}

inline bool DefaultAllocator::do_is_equal(Allocator const& other) const noexcept {
  // We can't assume that two DefaultAllocators with different addresses are compatible, beause they
  // might be compiled into different dynamic libraries with incompatible system allocators. Mochi
  // code always uses GetDefaultAllocator() which always returns a consistent address within
  // statically linked libraries (e.g. all Mochi libraries compiled into one DLL). Therefore Mochi
  // containers using DefaultAllocator can move their allocations efficiently within Mochi code, but
  // may need to perform a deep copy when crossing DLL-boundaries.
  return (&other == this);
}

/*********************************************************************************************
  Utilities
*/

[[nodiscard]] MOCHI_FORCE_INLINE Allocator* GetDefaultAllocator() {
  static DefaultAllocator s_allocator;
  return &s_allocator;
}

} // namespace mochi
