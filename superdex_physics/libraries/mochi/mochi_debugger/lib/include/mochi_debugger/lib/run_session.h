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
#include <mochi_core/net/server_list.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/error.h>
#include <mochi_debugger/lib/process.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace mochi::dbg {

class DebugClient;

/**
 * @brief Launch a debuggable target as a child process and connect a debug client to it.
 *
 * @details A Buck run command such as `buck2 run //path:target -- args` builds first, with the same
 * Buck binary, directory and target configuration. Only the run takes `--chdir` and the arguments
 * after `--`. Any other command starts a program directly.
 *
 * The target starts with the MOCHI_DBG_* auto-start variables. It holds its initialization until a
 * client connects, and its server listens on an OS-assigned port under a unique discovery label.
 * The session finds that server, connects the client and waits for the Welcome handshake.
 *
 * The session owns the build and the target. It terminates them when the client disconnects or
 * connects elsewhere, and on destruction. It never blocks. Call @ref Poll from one thread at a
 * time, such as a console loop or once per GUI frame.
 */
class RunSession final {
 public:
  enum class State {
    Building, // The warmup Buck build is running
    Discovering, // The target is running, but its server has not appeared yet
    Connecting, // Waiting for the Welcome handshake
    Connected,
    Failed, // The target never connected. See GetError
    Ended, // The target exited, or the connection was lost and the target did not exit in time
    Detached, // The client disconnected or connected elsewhere
  };

  /// How long a target may keep running after its connection is lost
  static constexpr std::chrono::seconds kExitGracePeriod{1};

  struct Options {
    DynamicArray<std::string> runArgs; // The command and its arguments
    std::string runCwd; // Working directory for the build and the target. Empty inherits.
    std::string labelPrefix; // The discovery label looks like `prefix-pid-time`
    ChildOutputCallback buildOutput; // Empty inherits stdout and stderr
    ChildOutputCallback targetOutput; // Empty inherits stdout and stderr
    /// Starts each process. Empty uses @ref SpawnChildProcess.
    std::function<std::unique_ptr<ChildProcess>(ChildProcessOptions const&, Error&)> spawn;
    /// Runs before the session destroys a process.
    std::function<void(ChildProcess&)> release;
  };

  /// Disconnect the client and start the build, or the target if there is no build.
  RunSession(DebugClient& client, Options options);
  ~RunSession();
  MOCHI_DECLARE_NO_COPY_NO_MOVE(RunSession);

  /// Advance the session without blocking and return its state.
  State Poll();

  [[nodiscard]] State GetState() const {
    return _state;
  }
  [[nodiscard]] std::string const& GetLabel() const {
    return _label;
  }
  [[nodiscard]] std::string const& GetError() const {
    return _error;
  }

  /// Wait up to the given time for the target to exit. Return its exit code, or nullopt if it is
  /// still running or the session no longer owns it.
  std::optional<int> WaitForExit(double seconds);

 private:
  std::unique_ptr<ChildProcess> Spawn(ChildProcessOptions const& options, Error& error) const;
  void Release(std::unique_ptr<ChildProcess>& process) const;
  bool OwnsConnection() const;
  void StartTarget();
  State Finish(State state, std::string error = {});

  DebugClient& _client;
  Options _options;
  ChildProcessOptions _targetOptions;
  std::string _label;
  State _state = State::Building;
  std::unique_ptr<ChildProcess> _build;
  std::unique_ptr<ChildProcess> _target;
  std::optional<net::ServerList> _servers;
  std::chrono::steady_clock::time_point _nextProbe{};
  std::string _address;
  uint16_t _port = 0;
  std::optional<std::chrono::steady_clock::time_point> _lostAt;
  std::string _error;
};

} // namespace mochi::dbg
