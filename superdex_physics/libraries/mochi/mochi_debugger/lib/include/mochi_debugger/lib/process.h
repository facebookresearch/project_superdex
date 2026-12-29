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
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/error.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

namespace mochi {

/// Returns the calling process's ID on Windows and POSIX platforms.
/// On WebAssembly, returns the ID supplied by the Emscripten runtime.
[[nodiscard]] int64_t CurrentProcessId();

/**
 * @brief Which child stream a captured output line came from.
 */
enum class ChildOutputStream {
  Stdout,
  Stderr,
};

/**
 * @brief Receives one captured child output line.
 *
 * @details Invoked on internal reader threads, so it must be thread-safe and must not throw. An
 * exception escaping a reader thread terminates the host process. Lines include the trailing
 * newline when the child wrote one. A final partial line is delivered at end of stream.
 * Lines longer than 64 KiB are split into successive chunks, with up to five extra bytes for a
 * UTF-8 character and trailing newline. There is no ordering guarantee between the two streams. It
 * must not call back into the owning ChildProcess (Kill, WaitForExit, destruction): the owner joins
 * these threads, so re-entering would self-join and deadlock. Slow callbacks apply backpressure to
 * the child, like a terminal would.
 */
using ChildOutputCallback = std::function<void(ChildOutputStream stream, std::string line)>;

/**
 * @brief Options for @ref SpawnChildProcess.
 */
struct ChildProcessOptions {
  /// Executable path, absolute or relative to the parent's current directory.
  /// PATH is not searched.
  /// On POSIX, executable scripts with a valid shebang can be launched directly.
  /// Windows batch files (.bat and .cmd) cannot be launched directly.
  std::filesystem::path executable;
  /// Arguments passed after argv[0]. Windows expects UTF-8.
  DynamicArray<std::string> arguments;
  /// Working directory for the child. Empty inherits the current process directory.
  std::filesystem::path workingDirectory;
  /// Inherit standard input. False gives the child the null device instead.
  bool inheritStdin = true;
  /// Overrides for the inherited environment. Windows expects UTF-8 names and values.
  std::unordered_map<std::string, std::string> environment;
  /// Receives the child's stdout and stderr line by line. If empty, the child inherits both streams
  /// from the parent.
  ///
  /// Capture uses pipes, so buffering in the child can delay output. On Windows, capture also
  /// prevents a child console window when the parent has no console.
  ///
  /// On teardown, capture drains up to 256 KiB per stream and discards any remainder.
  ChildOutputCallback outputCallback;
#if MOCHI_PLATFORM_WINDOWS
  /// Leave descendants running if the child has already exited, regardless of its exit code.
  /// A Buck build can start a shared daemon even when the build fails. On Windows the daemon
  /// stays in the build's job. On Linux and macOS it calls setsid() to leave the process group.
  /// Destroying a running child or calling Kill or Terminate still stops the whole job.
  bool preserveDescendantsOnExit = false;
#endif
};

/**
 * @brief A launched child whose lifetime follows the ChildProcess object lifetime.
 *
 * @par Ownership and cleanup
 * Destroying a ChildProcess joins any output readers and by default terminates the POSIX process
 * group or Windows job even after the leader exits. POSIX descendants can escape cleanup by leaving
 * the group. The leader remains owned even if it changes groups. Abrupt host exit can orphan POSIX
 * children. The Windows job still terminates its members.
 *
 * @par Standard I/O and interrupts
 * See @ref ChildProcessOptions::inheritStdin and @ref ChildProcessOptions::outputCallback for
 * standard I/O settings. On POSIX, reading from the controlling terminal stops the background
 * child. The next @ref IsRunning or @ref WaitForExit terminates it and records a signal-style exit
 * code. Ctrl-C in the parent's terminal does not reach the child. To stop it on Ctrl-C, call
 * @ref Terminate from the interrupt handler and leave reaping to the owning thread.
 *
 * @par Host requirements
 * Only @ref Terminate may run concurrently with the owning thread's operations. Keep the object
 * alive until all calls return. POSIX hosts must leave child reaping to this object and keep
 * SIGCHLD auto-reaping disabled. When the Linux libc lacks a close-from spawn action, mark
 * unrelated file descriptors close-on-exec.
 */
class ChildProcess {
 public:
  virtual ~ChildProcess() = default;

  MOCHI_DECLARE_NO_COPY_NO_MOVE(ChildProcess);

  /// True if the child has not exited yet.
  [[nodiscard]] virtual bool IsRunning() = 0;

  /// Wait up to timeoutSec seconds for an exit code, or return nullopt on timeout. Zero polls.
  /// Negative or nonfinite timeouts wait indefinitely, as do Windows waits of 0xFFFFFFFF ms or
  /// longer after rounding up. A normal exit leaves descendants alive. POSIX reserves the leader
  /// PID until Kill or destruction.
  [[nodiscard]] virtual std::optional<int> WaitForExit(double timeoutSec) = 0;

  /// Wait for the child to finish unconditionally. Returns the exit code.
  [[nodiscard]] virtual int WaitForExit() = 0;

  /// Terminate the child and its process group or job, then wait for it to finish. Waits without a
  /// deadline, including during destruction. On Windows, if job termination fails, tries to
  /// terminate the child directly. If both requests fail, polls for an exit and returns
  /// immediately. Also terminates surviving group or job members after the main process exits. Not
  /// async-signal-safe: interrupt handlers should use @ref Terminate instead.
  virtual void Kill() = 0;

  /// Request termination of the leader and its original process group (POSIX) or job (Windows)
  /// without waiting or reaping. Safe in POSIX signal handlers. Best effort during teardown.
  virtual void Terminate() noexcept = 0;

  /// OS-assigned process ID. The OS may reuse it after the child is reaped.
  [[nodiscard]] virtual int64_t GetProcessId() const = 0;

 protected:
  ChildProcess() = default;
};

/**
 * @brief Launch a child process with tied lifetime.
 *
 * @param[in] options Executable, arguments, working directory, and environment.
 * @param[out] error Set when the child could not be launched (missing executable, invalid working
 * directory, an OS error, or an unsupported platform).
 * @return Owning pointer to the launched child, or nullptr on failure.
 * Supported on Linux, macOS, and Windows 10 or later. On POSIX, avoid modifying the parent's
 * environment concurrently with launch.
 */
[[nodiscard]] std::unique_ptr<ChildProcess> SpawnChildProcess(
    ChildProcessOptions const& options,
    Error& error);

} // namespace mochi
