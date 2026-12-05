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

// Replaces every form of operator new and delete with mimalloc's, for the lab's executables,
// which allocate on many simulation threads at once. malloc and free stay the C runtime's.
// mimalloc's own mimalloc-new-delete.h does not build against every libstdc++, hence these
// definitions.

#if SUPERDEX_LAB_USE_MIMALLOC

#include <mimalloc.h>

#include <cstddef>
#include <new>

void* operator new(std::size_t n) {
  return mi_new(n);
}

void* operator new[](std::size_t n) {
  return mi_new(n);
}

void* operator new(std::size_t n, std::nothrow_t const& /*unused*/) noexcept {
  return mi_new_nothrow(n);
}

void* operator new[](std::size_t n, std::nothrow_t const& /*unused*/) noexcept {
  return mi_new_nothrow(n);
}

void* operator new(std::size_t n, std::align_val_t alignment) {
  return mi_new_aligned(n, static_cast<std::size_t>(alignment));
}

void* operator new[](std::size_t n, std::align_val_t alignment) {
  return mi_new_aligned(n, static_cast<std::size_t>(alignment));
}

void* operator new(
    std::size_t n,
    std::align_val_t alignment,
    std::nothrow_t const& /*unused*/) noexcept {
  return mi_new_aligned_nothrow(n, static_cast<std::size_t>(alignment));
}

void* operator new[](
    std::size_t n,
    std::align_val_t alignment,
    std::nothrow_t const& /*unused*/) noexcept {
  return mi_new_aligned_nothrow(n, static_cast<std::size_t>(alignment));
}

void operator delete(void* p) noexcept {
  mi_free(p);
}

void operator delete[](void* p) noexcept {
  mi_free(p);
}

void operator delete(void* p, std::nothrow_t const& /*unused*/) noexcept {
  mi_free(p);
}

void operator delete[](void* p, std::nothrow_t const& /*unused*/) noexcept {
  mi_free(p);
}

void operator delete(void* p, std::size_t n) noexcept {
  mi_free_size(p, n);
}

void operator delete[](void* p, std::size_t n) noexcept {
  mi_free_size(p, n);
}

void operator delete(void* p, std::align_val_t alignment) noexcept {
  mi_free_aligned(p, static_cast<std::size_t>(alignment));
}

void operator delete[](void* p, std::align_val_t alignment) noexcept {
  mi_free_aligned(p, static_cast<std::size_t>(alignment));
}

void operator delete(
    void* p,
    std::align_val_t alignment,
    std::nothrow_t const& /*unused*/) noexcept {
  mi_free_aligned(p, static_cast<std::size_t>(alignment));
}

void operator delete[](
    void* p,
    std::align_val_t alignment,
    std::nothrow_t const& /*unused*/) noexcept {
  mi_free_aligned(p, static_cast<std::size_t>(alignment));
}

void operator delete(void* p, std::size_t n, std::align_val_t alignment) noexcept {
  mi_free_size_aligned(p, n, static_cast<std::size_t>(alignment));
}

void operator delete[](void* p, std::size_t n, std::align_val_t alignment) noexcept {
  mi_free_size_aligned(p, n, static_cast<std::size_t>(alignment));
}

#endif // SUPERDEX_LAB_USE_MIMALLOC
