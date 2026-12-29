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

#include "run.h"

#include "agent_session.h"

#include <mochi_debugger/lib/debug_client.h>
#include <mochi_debugger/lib/terminal.h>

#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/string_utils.h>
#include <mochi_debugger/lib/process.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#if MOCHI_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace mochi;
using namespace mochi::dbg;

namespace {

bool IsTerminal(std::FILE* stream) {
#if MOCHI_PLATFORM_WINDOWS
  DWORD mode = 0;
  return GetConsoleMode(reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream))), &mode) != FALSE;
#else
  return isatty(fileno(stream)) != 0;
#endif
}

struct RunOutput {
  Terminal* terminal = nullptr;
  AgentSession* agent = nullptr;

  void Print(std::string_view message) const {
    if (agent) {
      agent->CaptureLog("mdb", LogChannel::Info, message, nullptr, 0);
    } else {
      terminal->Print(message);
    }
  }

  ChildOutputCallback Capture(std::string_view source) const {
    if (agent) {
      return [session = agent, source](ChildOutputStream stream, std::string line) {
        session->CaptureOutput(
            source, stream == ChildOutputStream::Stdout ? "stdout" : "stderr", std::move(line));
      };
    }
    // Capture redirects both streams, so preserve inheritance if either is redirected.
    if (!IsTerminal(stdin) || !IsTerminal(stdout) || !IsTerminal(stderr)) {
      return {};
    }
    return [terminal = terminal](ChildOutputStream, std::string line) {
      if (!line.ends_with('\n')) {
        line += '\n';
      }
      terminal->Print(line);
    };
  }
};

} // namespace

// Register the child before delivering any termination signal that arrived during launch.
static std::unique_ptr<ChildProcess> Launch(ChildProcessOptions const& options, Error& error) {
  ScopedTerminationSignalBlock signals;
  auto child = SpawnChildProcess(options, error);
  if (child) {
    SetRunChildProcessGroup(*child);
  }
  return child;
}

// On POSIX, stop the group before unregistering it from the signal handler.
// On Windows, leave job cleanup to the process destructor.
static void Release(ChildProcess& child) {
  if constexpr (!MOCHI_PLATFORM_WINDOWS) {
    ScopedTerminationSignalBlock block;
    child.Kill();
    ClearRunChildProcessGroup();
  }
}

std::string dbg::StartRunSession(
    MdbCommandLine const& cli,
    DebugClient& client,
    Terminal* terminal,
    AgentSession* agent,
    std::unique_ptr<RunSession>& session) {
  RunOutput const output{.terminal = terminal, .agent = agent};
  if constexpr (!MOCHI_DBG_ALLOW_AUTO_START) {
    return "--run requires opting in to child-process debugging with "
           "MOCHI_DBG_ALLOW_AUTO_START=1 (CMake: -DMOCHI_DBG_ALLOW_AUTO_START=ON).";
  }
  output.Print(Format("Launching %s\n", cli.runArgs[0].c_str()));
  session = std::make_unique<RunSession>(
      client,
      RunSession::Options{
          .runArgs = cli.runArgs,
          .runCwd = cli.runCwd,
          .labelPrefix = "mdb",
          .buildOutput = output.Capture("build"),
          .targetOutput = output.Capture("target"),
          .spawn = &Launch,
          .release = &Release,
      });

  using Clock = std::chrono::steady_clock;
  using Seconds = std::chrono::duration<double>;
  std::optional<RunSession::State> phase;
  auto phaseStart = Clock::now();
  for (;;) {
    auto const state = session->Poll();
    if (state != phase) {
      phase = state;
      phaseStart = Clock::now();
      std::string address;
      uint16_t port = 0;
      switch (state) {
        case RunSession::State::Building:
          output.Print("Building...\n");
          break;
        case RunSession::State::Discovering:
          if (cli.waitSeconds.has_value()) {
            output.Print(Format(
                "Waiting up to %g seconds for %s\n",
                *cli.waitSeconds,
                session->GetLabel().c_str()));
          } else {
            output.Print(Format("Waiting for %s (Ctrl-C to stop)\n", session->GetLabel().c_str()));
          }
          break;
        case RunSession::State::Connecting:
          client.GetAddress(address, port);
          output.Print(Format("Connecting to %s:%u\n", address.c_str(), port));
          break;
        case RunSession::State::Connected:
          return {};
        case RunSession::State::Failed:
          return session->GetError();
        case RunSession::State::Ended:
        case RunSession::State::Detached:
          return "The client disconnected from the launched program.";
      }
    }
    if (cli.waitSeconds && Clock::now() - phaseStart >= Seconds(*cli.waitSeconds)) {
      if (phase == RunSession::State::Discovering) {
        return "Timed out waiting for the launched program to appear.";
      }
      if (phase == RunSession::State::Connecting) {
        std::string address;
        uint16_t port = 0;
        client.GetAddress(address, port);
        return Format(
            "Could not connect to %s:%u within %g seconds",
            address.c_str(),
            port,
            *cli.waitSeconds);
      }
    }
    // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}
