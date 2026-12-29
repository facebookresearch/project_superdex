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
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

using namespace mochi;

static constexpr Color kErrorColor = MakeColor(0xE06C75FF);
static constexpr Color kWarningColor = MakeColor(0xE5C07BFF);

static constexpr char const* kUsage = R"(Usage: mdb [options]

Options:
  --connect [address][:port]  Connect to this debug server instead of 127.0.0.1:7333.
  --no-connect                Start disconnected. Use the console's connect command to attach.
  --list-servers              List available debug servers and exit without attaching.
                              Use either option without --connect or --wait.
  --wait [seconds]            Wait for the connection before reading input. If it takes
                              longer than the given number of seconds, exit with code 1.
  --help                      Show this help.

With redirected stdin, mdb reads complete commands and prints a plain-text transcript.
)";

int main(int argc, char** argv) {
  auto const [cli, cliError] =
      dbg::MdbCommandLine::Parse(dbg::CommandLine::ArgsFromMain(argc, argv));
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

  // Create terminal
  dbg::Terminal terminal;
  terminal.Print("Mochi Debugger CLI\n");
  terminal.Print("Type 'help' for more information\n\n");

  // Hook logging
  SetLogCallback([&](LogChannel channel, char const* message, char const* file, int line) {
    MOCHI_ASSERT_VERBOSE(message != nullptr);
    std::optional<Color> color;
    if (channel == LogChannel::Error) {
      color = kErrorColor;
    } else if (channel == LogChannel::Warning) {
      color = kWarningColor;
    }
    if (file && *file) {
      terminal.Print(Format("%s:%d: %s", file, line, message), color);
    } else {
      terminal.Print(message, color); // Without file and line
    }
  });
  MOCHI_DEFER(SetLogCallback(nullptr)); // Restore default logging

  // Create client
  dbg::DebugClient client;
  client.SetSettings({.autoSelectScene = false});

  // Tab completion. Replies arrive on a network thread, so they update the suggestion directly.
  // Reading the view and showing it happen under one lock, so a view read before a reply arrived
  // cannot replace the newer view that the reply shows.
  dbg::AutoCompleter completer(dbg::AutoCompleter::MakeHost(client));
  std::mutex suggestionMutex;
  auto const showSuggestion = [&] {
    std::lock_guard const lock(suggestionMutex);
    auto const view = completer.GetView();
    terminal.SetSuggestion(view.text, view.preview, view.annotations);
  };
  client.Register<dbg::protocol::AutoCompleteReply>([&](dbg::protocol::AutoCompleteReply&& reply) {
    if (completer.OnReply(std::move(reply))) {
      showSuggestion();
    }
  });
  MOCHI_DEFER(client.ShutDown());
  terminal.SetCompletion(
      [&](std::string_view text, bool isCursorAtEnd) {
        completer.SetInput(text, isCursorAtEnd);
        showSuggestion();
      },
      [&](bool backward) { return completer.Cycle(backward); });

  std::string const address = cli.address.empty() ? std::string(dbg::kLocalHost) : cli.address;
  uint16_t const port = cli.address.empty() ? dbg::kDefaultDebugServerPort : cli.port;
  if (!cli.noConnect) {
    client.Connect(address, port);
  }

  if (cli.wait) {
    auto const start = std::chrono::steady_clock::now();
    while (client.GetStatus() != net::SocketStatus::Connected) {
      if (client.GetStatus() == net::SocketStatus::Lost) {
        terminal.Print(
            "The connection failed before the debugger handshake completed.\n", kErrorColor);
        return 1;
      }
      std::chrono::duration<double> const elapsed = std::chrono::steady_clock::now() - start;
      if (cli.waitSeconds && elapsed.count() >= *cli.waitSeconds) {
        terminal.Print(
            Format(
                "Could not connect to %s:%u within %g seconds\n",
                address.c_str(),
                port,
                *cli.waitSeconds),
            kErrorColor);
        return 1;
      }
      // The client reports no event when it connects, so poll its status.
      // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

  // Main loop
  std::string input;
  for (;;) {
    terminal.SetPrompt(client.GetCommandPrompt());
    if (!terminal.ReadLine(input)) {
      break;
    }
    client.SetConsoleLineWidth(terminal.GetColumnCount());
    client.QueueCommand(input);
    client.WaitForQueuedCommands();
    if (client.WasExitRequested()) {
      break;
    }
  }

  return 0;
}
