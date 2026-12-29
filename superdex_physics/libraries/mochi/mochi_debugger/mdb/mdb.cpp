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

#include <mochi_debugger/lib/terminal.h>

#include <mochi_core/net/client_socket.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/log.h>
#include <mochi_debugger/lib/address.h>
#include <mochi_debugger/lib/auto_completer.h>
#include <mochi_debugger/lib/command_line.h>
#include <mochi_debugger/lib/debug_client.h>
#include <mochi_physics/dbg/protocol.h>

#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

using namespace mochi;

static constexpr Color kErrorColor = MakeColor(0xE06C75FF);
static constexpr Color kWarningColor = MakeColor(0xE5C07BFF);

static constexpr char const* kUsage =
#if MOCHI_DBG_ALLOW_AUTO_START
    R"(Usage: mdb [options] [buck run TARGET [ARGS...]]
       mdb [options] --run COMMAND [ARGS...]
)"
#else
    "Usage: mdb [options]\n"
#endif
    R"(
Options:
  --connect [address][:port]  Connect to this debug server instead of 127.0.0.1:7333.
  --no-connect                Start disconnected. Use the console's connect command to attach.
  --list-servers              List available debug servers and exit without attaching.
                              Use either option without --connect or --wait.
  --wait [seconds]            Wait for a connection before reading input. Exit with code 1 on
                              timeout. Omit seconds to wait indefinitely.
  --agent                     Enter one console command per line. Each reply is a JSON object
                              with a value or error. Use logs for buffered output. Waits up to
                              30 seconds per startup phase unless overridden with --wait.
                              Use without --list-servers.
)"
#if MOCHI_DBG_ALLOW_AUTO_START
    R"(  --cwd [dir]                 Run the command and its warmup build from dir. Defaults to mdb's
                              current working directory.
  --run COMMAND [ARGS...]     Launch a program and connect to it. Exiting mdb, disconnecting or
                              connecting elsewhere stops the program.
                              Put mdb options first. You can omit --run for buck run or buck2 run.
                              Put -- before arguments passed to a Buck target.
                              The build has no timeout. --wait limits discovery and the handshake
                              separately. Text mode waits indefinitely by default.
)"
#endif
    R"(  --help                      Show this help.

With redirected stdin, the text console reads complete commands and prints a transcript.
)";

static std::string WaitForConnection(
    dbg::DebugClient const& client,
    std::optional<double> waitSeconds) {
  auto const start = std::chrono::steady_clock::now();
  for (;;) {
    auto const status = client.GetStatus();
    if (status == net::SocketStatus::Connected) {
      return {};
    }
    if (status == net::SocketStatus::Lost) {
      return "The connection failed before the debugger handshake completed.";
    }
    std::chrono::duration<double> const elapsed = std::chrono::steady_clock::now() - start;
    if (waitSeconds && elapsed.count() >= *waitSeconds) {
      std::string address;
      uint16_t port = 0;
      client.GetAddress(address, port);
      return Format(
          "Could not connect to %s:%u within %g seconds", address.c_str(), port, *waitSeconds);
    }
    // The client reports no event when it connects, so poll its status.
    // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

#if MOCHI_PLATFORM_WINDOWS
// The narrow CRT entry point would lose arguments outside the active Windows code page.
int wmain(int argc, wchar_t** argv) {
  DynamicArray<std::string> args;
  for (int i = 1; i < argc; ++i) {
    int const size = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
    std::string arg(size, '\0');
    if (size == 0 ||
        !WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, arg.data(), size, nullptr, nullptr)) {
      std::fputs("Cannot convert command line to UTF-8.\n", stderr);
      return 2;
    }
    arg.pop_back();
    args.push_back(std::move(arg));
  }
#else
int main(int argc, char** argv) {
  auto const args = dbg::CommandLine::ArgsFromMain(argc, argv);
#endif
  auto [cli, cliError] = dbg::MdbCommandLine::Parse(args);
  if (!cliError.empty()) {
    std::fprintf(stderr, "%s\n\n%s", cliError.c_str(), kUsage);
    return 2;
  }
  if (cli.help) {
    std::fputs(kUsage, stdout);
    return 0;
  }
  if (cli.listServers) {
    std::puts(dbg::DebugClient{}.ListServers().c_str());
    return 0;
  }

  constexpr double kAgentWaitSeconds = 30;
  std::optional<dbg::AgentSession> agentSession;
  if (cli.agent) {
    agentSession.emplace();
    if (!cli.wait) {
      cli.waitSeconds = kAgentWaitSeconds;
    }
  }
  auto* agent = agentSession ? &*agentSession : nullptr;
  dbg::ScopedTerminationSignalBlock initializing;
  // Agent requests use stdin's normal line input, including on a console.
  std::optional<dbg::Terminal> terminal;
  std::optional<dbg::ScopedRunSignalHandlers> runSignalHandlers;
  if (!agent) {
    terminal.emplace();
    terminal->Print("Mochi Debugger CLI\n");
    terminal->Print("Type 'help' for more information\n\n");
  } else if (cli.run) {
    runSignalHandlers.emplace();
  }

  // Hook logging
  SetLogCallback([&](LogChannel channel, char const* message, char const* file, int line) {
    MOCHI_ASSERT_VERBOSE(message != nullptr);
    if (agent) {
      agent->CaptureLog("mdb", channel, message, file, line);
      return;
    }
    std::optional<Color> color;
    if (channel == LogChannel::Error) {
      color = kErrorColor;
    } else if (channel == LogChannel::Warning) {
      color = kWarningColor;
    }
    if (file && *file) {
      terminal->Print(Format("%s:%d: %s", file, line, message), color);
    } else {
      terminal->Print(message, color); // Without file and line
    }
  });
  MOCHI_DEFER(SetLogCallback(nullptr)); // Restore default logging

  // Create client
  dbg::DebugClient client;
  client.SetSettings({.autoSelectScene = false});
  if (agent) {
    client.SetPrintFunction(
        [agent](LogChannel channel, char const* message, char const* file, int line) {
          agent->CaptureLog("mochi", channel, message, file, line);
        });
  }
  initializing.Restore();

  // Tab completion. Replies arrive on a network thread, so they update the suggestion directly.
  // Reading the view and showing it happen under one lock, so a view read before a reply arrived
  // cannot replace the newer view that the reply shows.
  std::optional<dbg::AutoCompleter> completer;
  std::mutex suggestionMutex;
  auto const showSuggestion = [&] {
    std::lock_guard const lock(suggestionMutex);
    auto const view = completer->GetView();
    terminal->SetSuggestion(view.text, view.preview, view.annotations);
  };
  if (terminal) {
    completer.emplace(dbg::AutoCompleter::MakeHost(client));
    client.Register<dbg::protocol::AutoCompleteReply>(
        [&](dbg::protocol::AutoCompleteReply&& reply) {
          if (completer->OnReply(std::move(reply))) {
            showSuggestion();
          }
        });
    terminal->SetCompletion(
        [&](std::string_view text, bool isCursorAtEnd) {
          completer->SetInput(text, isCursorAtEnd);
          showSuggestion();
        },
        [&](bool backward) { return completer->Cycle(backward); });
  }

  std::unique_ptr<dbg::RunSession> runSession;
  std::string startupError;
  MOCHI_DEFER({
    dbg::ScopedTerminationSignalBlock block;
    client.ShutDown();
    runSession.reset();
    // Include the child's last diagnostic, even a partial line, in the startup log tail.
    if (agent && !startupError.empty()) {
      agent->StartupFailed(startupError);
    }
  });

  if (cli.run) {
    startupError =
        dbg::StartRunSession(cli, client, terminal ? &*terminal : nullptr, agent, runSession);
  } else if (!cli.noConnect) {
    std::string const address = cli.address.empty() ? std::string(dbg::kLocalHost) : cli.address;
    client.Connect(address, cli.address.empty() ? dbg::kDefaultDebugServerPort : cli.port);
    if (cli.wait || agent) {
      startupError = WaitForConnection(client, cli.waitSeconds);
    }
  }
  if (!startupError.empty()) {
    if (!agent) {
      terminal->Print(startupError + "\n", kErrorColor);
    }
    return 1;
  }
  if (agent) {
    agent->Ready(client.GetStatus() == net::SocketStatus::Connected);
  }

  // The session ends mdb when its target exits or the connection is lost. Connecting elsewhere or
  // disconnecting stops the target but keeps mdb running.
  std::function<bool()> runEnded;
  if (runSession) {
    runEnded = [&] { return runSession && runSession->Poll() == dbg::RunSession::State::Ended; };
  }
  auto const releaseDetachedRun = [&] {
    if (runSession && runSession->Poll() == dbg::RunSession::State::Detached) {
      runSession.reset();
    }
  };

  if (agent) {
    while (auto command = agent->ReadCommand(runEnded)) {
      dbg::protocol::CommandReply reply;
      try {
        reply = client.ExecuteCommandAndWait(*command);
      } catch (std::exception const& error) {
        reply.error = error.what();
      } catch (...) {
        reply.error = "Unknown command exception";
      }
      agent->Reply(reply);
      if (client.WasExitRequested()) {
        break;
      }
      releaseDetachedRun();
    }
  } else {
    std::string input;
    for (;;) {
      terminal->SetPrompt(client.GetCommandPrompt());
      if (!terminal->ReadLine(input, runEnded) || (runEnded && runEnded())) {
        break;
      }
      client.SetConsoleLineWidth(terminal->GetColumnCount());
      client.QueueCommand(input);
      client.WaitForQueuedCommands();
      if (client.WasExitRequested()) {
        break;
      }
      releaseDetachedRun();
    }
  }

  if (!client.WasExitRequested() && runEnded && runEnded()) {
    if (auto const code = runSession->WaitForExit(0)) {
      std::fprintf(stderr, "The launched program exited with code %d.\n", *code);
    } else {
      std::fputs(
          "Lost connection to the launched program. Stopping it after one second.\n", stderr);
    }
    return 1;
  }
  return 0;
}
