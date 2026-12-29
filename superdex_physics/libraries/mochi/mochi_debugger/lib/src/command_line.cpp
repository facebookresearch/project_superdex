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

#include <mochi_debugger/lib/command_line.h>

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_debugger/lib/address.h>
#include <mochi_debugger/lib/executable_path.h>

#include <cmath>
#include <cstdlib>
#include <utility>

using namespace mochi;
using namespace mochi::dbg;

// An optional --connect or --wait value must not consume the start of a launch command.
static std::optional<std::string>
TakeOptionalValue(Span<std::string const> args, int& i, bool allowLaunch = false) {
  if (i + 1 == isize(args)) {
    return std::nullopt;
  }
  auto const& next = args[i + 1];
  if (next.starts_with("--") || (allowLaunch && (next == "run" || IsBuckExecutable(next)))) {
    return std::nullopt;
  }
  return args[++i];
}

static std::string
ParseConnect(std::optional<std::string> const& value, std::string& outAddress, uint16_t& outPort) {
  Error error;
  auto [address, port] = ParseAddressAndPort(value.value_or(""), error);
  if (!error.IsOK()) {
    return error.GetDescription();
  }
  outAddress = std::move(address);
  outPort = port;
  return {};
}

std::pair<CommandLine, std::string> CommandLine::Parse(Span<std::string const> args) {
  CommandLine cli;
  for (int i = 0; i < isize(args); ++i) {
    if (args[i] == kConnectArg) {
      if (auto error = ParseConnect(TakeOptionalValue(args, i), cli.address, cli.port);
          !error.empty()) {
        return {{}, std::move(error)};
      }
    } else if (args[i] == kSingletonArg) {
      cli.singleton = true;
    } else {
      return {{}, Format("Unknown argument: %s", args[i].c_str())};
    }
  }
  return {std::move(cli), std::string{}};
}

std::pair<MdbCommandLine, std::string> MdbCommandLine::Parse(Span<std::string const> args) {
  MdbCommandLine cli;
  for (int i = 0; i < isize(args); ++i) {
    if (args[i] == kConnectArg) {
      auto const value = TakeOptionalValue(args, i, /*allowLaunch=*/true);
      if (auto error = ParseConnect(value, cli.address, cli.port); !error.empty()) {
        return {{}, std::move(error)};
      }
    } else if (args[i] == kNoConnectArg) {
      cli.noConnect = true;
    } else if (args[i] == kListServersArg) {
      cli.listServers = true;
    } else if (args[i] == kWaitArg) {
      cli.wait = true;
      cli.waitSeconds.reset();
      if (auto const value = TakeOptionalValue(args, i, /*allowLaunch=*/true)) {
        char* end = nullptr;
        double const seconds = std::strtod(value->c_str(), &end);
        bool const isWholeValue = end == value->c_str() + value->size();
        if (value->empty() || !isWholeValue || !std::isfinite(seconds) || seconds <= 0) {
          return {{}, Format("Invalid wait time: %s", value->c_str())};
        }
        cli.waitSeconds = seconds;
      }
    } else if (args[i] == kAgentArg) {
      cli.agent = true;
    } else if (args[i] == kCwdArg) {
      auto const value = TakeOptionalValue(args, i);
      if (!value || value->empty()) {
        return {{}, "--cwd needs a directory"};
      }
      cli.runCwd = *value;
    } else if (args[i] == kHelpArg) {
      cli.help = true;
    } else if (args[i] == kRunArg || args[i] == "run" || IsBuckExecutable(args[i])) {
      // `--run` consumes the rest of the command line, so it must come last.
      cli.run = true;
      int const first = args[i] == kRunArg || args[i] == "run" ? i + 1 : i;
      cli.runArgs.assign(args.begin() + first, args.end());
      break;
    } else {
      return {{}, Format("Unknown argument: %s", args[i].c_str())};
    }
  }
  if (cli.agent && cli.listServers) {
    return {{}, "--agent cannot be combined with --list-servers"};
  }
  if (cli.listServers && (cli.noConnect || !cli.address.empty() || cli.wait)) {
    return {{}, "--list-servers cannot be combined with --no-connect, --connect or --wait"};
  }
  if (cli.noConnect && (!cli.address.empty() || cli.wait)) {
    return {{}, "--no-connect cannot be combined with --connect or --wait"};
  }
  if (cli.run && (cli.listServers || cli.noConnect)) {
    return {{}, "--run cannot be combined with --list-servers or --no-connect"};
  }
  if (!cli.run && !cli.runCwd.empty()) {
    return {{}, "--cwd requires a launch command"};
  }
  if (cli.run && cli.runArgs.empty()) {
    return {{}, "--run needs a command to launch"};
  }
  if (cli.run && !cli.address.empty()) {
    return {{}, "--connect cannot be combined with --run"};
  }
  if (cli.run && IsBuckExecutable(cli.runArgs[0])) {
    if (auto const error = BuckRunCommandError(cli.runArgs); !error.empty()) {
      return {{}, std::string{error}};
    }
  }
  return {std::move(cli), std::string{}};
}

DynamicArray<std::string> CommandLine::ArgsFromMain(int argc, char** argv) {
  // Skip first arg (the program path)
  if (argc > 1) {
    return DynamicArray<std::string>{argv + 1, argv + argc};
  } else {
    return {};
  }
}
