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

#include <superdex/control/shared_memory_region.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <system_error>
#include <thread>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace superdex::control {
namespace {

std::string ErrnoText() {
  return std::system_category().message(errno);
}

} // namespace

std::unique_ptr<SharedMemoryRegion>
SharedMemoryRegion::Open(std::string const& name, size_t bytes, bool writer, std::string& error) {
  // Only the party that creates the object sizes it, so parties of different sizes never resize it
  // under each other.
  int fd = shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0660);
  bool const created = fd >= 0;
  if (!created && errno == EEXIST) {
    fd = shm_open(name.c_str(), O_RDWR, 0660);
  }
  if (fd < 0) {
    error = "shm_open(" + name + "): " + ErrnoText();
    return nullptr;
  }
  if (writer && flock(fd, LOCK_EX | LOCK_NB) != 0) {
    error = name + " is locked by another writer (is a shared reference solver already running?)";
    close(fd);
    return nullptr;
  }
  struct stat status{};
  bool ok = !created || ftruncate(fd, static_cast<off_t>(bytes)) == 0;
  // An object just created by another party is empty until its creator sizes it.
  for (int32_t wait = 0; ok; ++wait) {
    ok = fstat(fd, &status) == 0;
    if (!ok || status.st_size != 0 || wait == 1000) {
      break;
    }
    // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for): polls another process, at configuration only
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (!ok) {
    error = name + ": " + ErrnoText();
    close(fd);
    return nullptr;
  }
  if (static_cast<size_t>(status.st_size) != bytes) {
    if (!writer) {
      close(fd);
      error = name + " exists with " + std::to_string(status.st_size) + " bytes, expected " +
          std::to_string(bytes) + " (another layout; the solver replaces it on start)";
      return nullptr;
    }
    // A stale block: unlinked while its lock is still held, so no other writer takes it meanwhile,
    // and replaced by a new object of the name.
    if (shm_unlink(name.c_str()) != 0) {
      error = "shm_unlink(" + name + "): " + ErrnoText();
      close(fd);
      return nullptr;
    }
    close(fd);
    return Open(name, bytes, writer, error);
  }
  void* const data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (data == MAP_FAILED) {
    error = "mmap(" + name + "): " + ErrnoText();
    close(fd);
    return nullptr;
  }
  // Fault every page in now, not on the control thread.
  auto const page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  for (size_t offset = 0; offset < bytes; offset += page) {
    (void)static_cast<volatile unsigned char const*>(data)[offset];
  }
  bool const locked = mlock(data, bytes) == 0;
  return std::unique_ptr<SharedMemoryRegion>(new SharedMemoryRegion(data, bytes, fd, locked));
}

void SharedMemoryRegion::Unlink(std::string const& name) {
  shm_unlink(name.c_str());
}

SharedMemoryRegion::~SharedMemoryRegion() {
  munmap(_data, _size);
  close(_fd);
}

} // namespace superdex::control
