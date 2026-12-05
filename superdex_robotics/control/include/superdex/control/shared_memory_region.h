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

#include <cstddef>
#include <memory>
#include <string>

namespace superdex::control {

/* @brief A named POSIX shared-memory object mapped into this process, for a SharedReferenceChannel
 * between processes (Linux only). The mapping is prefaulted and stays until
 * destruction; the name persists until Unlink, so a restarted party maps the same block. */
class SharedMemoryRegion {
 public:
  /* @brief Opens (creating it, zero-filled, when absent) and maps bytes of the object name (with a
   * leading '/'). The writer, the channel's one solver, also takes the object's exclusive lock
   * until destruction, failing when another process holds it, and replaces an object of another
   * size; others fail on another size. Returns null and sets error on failure. Not real-time. */
  [[nodiscard]] static std::unique_ptr<SharedMemoryRegion>
  Open(std::string const& name, size_t bytes, bool writer, std::string& error);
  /* @brief Removes the name; existing mappings stay valid. */
  static void Unlink(std::string const& name);

  ~SharedMemoryRegion();
  SharedMemoryRegion(SharedMemoryRegion const&) = delete;
  SharedMemoryRegion& operator=(SharedMemoryRegion const&) = delete;
  SharedMemoryRegion(SharedMemoryRegion&&) = delete;
  SharedMemoryRegion& operator=(SharedMemoryRegion&&) = delete;

  [[nodiscard]] void* Data() const {
    return _data;
  }
  [[nodiscard]] size_t Size() const {
    return _size;
  }
  /* @brief Whether the mapping is locked in memory (mlock); false when RLIMIT_MEMLOCK refused it,
   * and a control thread may then take a page fault on it. */
  [[nodiscard]] bool Locked() const {
    return _locked;
  }

 private:
  SharedMemoryRegion(void* data, size_t size, int fd, bool locked)
      : _data{data}, _size{size}, _fd{fd}, _locked{locked} {}
  void* _data;
  size_t _size;
  int _fd;
  bool _locked;
};

} // namespace superdex::control
