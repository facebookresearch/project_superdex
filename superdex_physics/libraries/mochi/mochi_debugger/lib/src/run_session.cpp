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

#include <mochi_debugger/lib/run_session.h>

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/string_utils.h>
#include <mochi_debugger/lib/debug_client.h>
#include <mochi_debugger/lib/executable_path.h>
#include <mochi_physics/dbg/debug_server_env.h>
#include <mochi_physics/dbg/protocol.h>

#include <filesystem>
#include <string_view>
#include <utility>

using namespace mochi;
using namespace mochi::dbg;

RunSession::RunSession(DebugClient& client, Options options)
    : _client(client), _options(std::move(options)) {
  _client.Disconnect();
  // The pid is unique among live processes. The timestamp disambiguates against a stale server
  // from a dead session if the pid was reused.
  int64_t const nowNs = std::chrono::steady_clock::now().time_since_epoch().count();
  _label = Format(
      "%s-%lld-%lld",
      _options.labelPrefix.c_str(),
      static_cast<long long>(CurrentProcessId()),
      static_cast<long long>(nowNs));

  auto const& args = _options.runArgs;
  if (args.empty()) {
    Finish(State::Failed, "No command to launch.");
    return;
  }
  Error error;
  auto const executable = ResolveLaunchExecutable(args[0], error);
  if (!error.IsOK()) {
    Finish(
        State::Failed, Format("Cannot launch '%s': %s", args[0].c_str(), error.GetDescription()));
    return;
  }
  auto& target = _targetOptions;
  target.executable = std::filesystem::u8path(executable);
  target.workingDirectory = std::filesystem::u8path(_options.runCwd);
  target.inheritStdin = false;
  std::optional<ChildProcessOptions> build;
  if (IsBuckExecutable(args[0])) {
    if (auto const reason = BuckRunCommandError(args); !reason.empty()) {
      Finish(State::Failed, std::string{reason});
      return;
    }
    build = target;
#if MOCHI_PLATFORM_WINDOWS
    // Only the warmup may leave a shared Buck daemon running. The run owns the target tree.
    build->preserveDescendantsOnExit = true;
#endif
    build->outputCallback = _options.buildOutput;
    build->arguments = {"--client-metadata", "id=mdb", "build", "--no-interactive-console"};
    target.arguments = {"--client-metadata", "id=mdb", "run", "--no-interactive-console"};
    for (int i = 2; i < isize(args); ++i) {
      auto const& arg = args[i];
      if (arg == "--") {
        target.arguments.append(args.begin() + i, args.end());
        break;
      }
      if (arg == "--no-interactive-console") {
        continue;
      }
      target.arguments.push_back(arg);
      if (arg == "--chdir") {
        if (i + 1 < isize(args)) {
          target.arguments.push_back(args[++i]);
        }
      } else if (!arg.starts_with("--chdir=")) {
        build->arguments.push_back(arg);
      }
    }
  } else {
    target.arguments.assign(args.begin() + 1, args.end());
  }
  target.outputCallback = _options.targetOutput;
  target.environment[std::string{kDebugServerStartEnvVar}] = "1";
  target.environment[std::string{kDebugServerIsChildProcessEnvVar}] = "1";
  target.environment[std::string{kDebugServerLabelEnvVar}] = _label;
  // Discovery finds the OS-assigned port under the child's unique label.
  target.environment[std::string{kDebugServerPortEnvVar}] = "0";
  // Hold the child's Context::Initialize until a client connects: a fast program (e.g. an example
  // gated on a GUI attach) would otherwise exit before discovery.
  target.environment[std::string{kDebugServerWaitEnvVar}] = "-1";
  if (!build) {
    StartTarget();
    return;
  }
  _build = Spawn(*build, error);
  if (!_build) {
    Finish(State::Failed, Format("Cannot start Buck build: %s", error.GetDescription()));
  }
}

RunSession::~RunSession() {
  if (OwnsConnection()) {
    _client.Disconnect();
  }
  Release(_build);
  Release(_target);
}

RunSession::State RunSession::Poll() {
  if (_state == State::Building) {
    auto const code = _build->WaitForExit(0);
    if (!code) {
      return _state;
    }
    Release(_build);
    if (*code != 0) {
      return Finish(
          State::Failed,
          Format(
              "Build failed with exit code %d\nPut -- before arguments passed to a Buck target.",
              *code));
    }
    StartTarget();
  }

  if (_state == State::Discovering) {
    if (auto const code = _target->WaitForExit(0)) {
      return Finish(
          State::Failed, Format("The launched program exited with code %d before serving.", *code));
    }
    std::string address;
    uint16_t port = 0;
    _client.GetAddress(address, port);
    if (!address.empty()) {
      return Finish(State::Detached);
    }
    DynamicArray<net::ServerInfo> servers;
    _servers->GetServers(servers);
    for (auto const& server : servers) {
      if (std::string_view{server.label.data(), server.label.size()} != _label) {
        continue;
      }
      if (server.version != _client.GetVersion()) {
        return Finish(
            State::Failed, "The launched server uses a different debugger protocol version.");
      }
      _servers.reset();
      _address = std::string{server.address};
      _port = server.port;
      _client.Connect(_address, _port);
      _state = State::Connecting;
      return _state;
    }
    // Refresh clears previous responses, so inspect them before sending another probe.
    auto const now = std::chrono::steady_clock::now();
    if (now >= _nextProbe) {
      _servers->Refresh();
      _nextProbe = now + std::chrono::milliseconds(250);
    }
    return _state;
  }

  if (_state == State::Connecting || _state == State::Connected) {
    auto const status = _client.GetStatus();
    if (!OwnsConnection()) {
      return Finish(State::Detached);
    }
    bool const connected = _state == State::Connected;
    if (auto const code = _target->WaitForExit(0)) {
      return connected
          ? Finish(State::Ended)
          : Finish(
                State::Failed,
                Format("The launched program exited with code %d before connecting.", *code));
    }
    if (status == net::SocketStatus::Lost) {
      if (!connected) {
        return Finish(
            State::Failed, "The connection failed before the debugger handshake completed.");
      }
      // DestroyContext stops the server before the target finishes its cleanup, so give the target
      // a moment to exit.
      auto const now = std::chrono::steady_clock::now();
      if (!_lostAt) {
        _lostAt = now;
      }
      if (now - *_lostAt >= kExitGracePeriod) {
        return Finish(State::Ended);
      }
    }
    if (status == net::SocketStatus::Connected) {
      _state = State::Connected;
    }
  }
  return _state;
}

std::optional<int> RunSession::WaitForExit(double seconds) {
  return _target ? _target->WaitForExit(seconds) : std::nullopt;
}

std::unique_ptr<ChildProcess> RunSession::Spawn(ChildProcessOptions const& options, Error& error)
    const {
  return _options.spawn ? _options.spawn(options, error) : SpawnChildProcess(options, error);
}

void RunSession::Release(std::unique_ptr<ChildProcess>& process) const {
  if (process && _options.release) {
    _options.release(*process);
  }
  process.reset();
}

bool RunSession::OwnsConnection() const {
  if (_state != State::Connecting && _state != State::Connected) {
    return false;
  }
  std::string address;
  uint16_t port = 0;
  _client.GetAddress(address, port);
  return address == _address && port == _port;
}

void RunSession::StartTarget() {
  Error error;
  _target = Spawn(_targetOptions, error);
  if (!_target) {
    auto const executable = _targetOptions.executable.u8string();
    Finish(
        State::Failed,
        Format(
            "Cannot launch '%s': %s",
            std::string{executable.begin(), executable.end()}.c_str(),
            error.GetDescription()));
    return;
  }
  _servers.emplace(kDiscoveryPort);
  _nextProbe = {};
  _state = State::Discovering;
}

RunSession::State RunSession::Finish(State state, std::string error) {
  if (OwnsConnection()) {
    _client.Disconnect();
  }
  Release(_build);
  // Keep a target that ended, so the caller can wait for its exit code.
  if (state != State::Ended) {
    Release(_target);
  }
  _servers.reset();
  _error = std::move(error);
  _state = state;
  return _state;
}
