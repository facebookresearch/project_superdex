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

#include <atomic>
#include <cstddef>
#include <vector>

namespace superdex::control {

/* @brief Bounded single-producer/single-consumer queue.
 *
 * Slots are allocated once at construction. TryPush copy-assigns into an existing slot, so for
 * types holding Eigen vectors it does not allocate as long as every pushed value has the same
 * sizes as the prototype. That keeps pushes real-time safe; the consumer drains on another
 * thread. A full queue rejects the push instead of blocking or overwriting. */
template <typename T>
class SpscQueue {
 public:
  SpscQueue(size_t capacity, T const& prototype) : _slots(capacity + 1, prototype) {}

  ~SpscQueue() = default;
  SpscQueue(SpscQueue const&) = delete;
  SpscQueue& operator=(SpscQueue const&) = delete;
  SpscQueue(SpscQueue&&) = delete;
  SpscQueue& operator=(SpscQueue&&) = delete;

  /* @brief Producer side. Returns false when the queue is full. */
  bool TryPush(T const& value) {
    size_t const tail = _tail.load(std::memory_order_relaxed);
    size_t const next = Next(tail);
    if (next == _head.load(std::memory_order_acquire)) {
      return false;
    }
    _slots[tail] = value;
    _tail.store(next, std::memory_order_release);
    return true;
  }

  /* @brief Consumer side. Returns false when the queue is empty. */
  bool TryPop(T& out) {
    size_t const head = _head.load(std::memory_order_relaxed);
    if (head == _tail.load(std::memory_order_acquire)) {
      return false;
    }
    out = _slots[head];
    _head.store(Next(head), std::memory_order_release);
    return true;
  }

  [[nodiscard]] size_t Capacity() const {
    return _slots.size() - 1;
  }

 private:
  [[nodiscard]] size_t Next(size_t index) const {
    return index + 1 == _slots.size() ? 0 : index + 1;
  }

  std::vector<T> _slots;
  alignas(64) std::atomic<size_t> _head{0};
  alignas(64) std::atomic<size_t> _tail{0};
};

} // namespace superdex::control
