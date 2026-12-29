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

#include <cmath>
#include <cstdlib>
#include <utility>

using namespace mochi;
using namespace mochi::dbg;

// Returns the argument after args[i] and advances i past it, or returns nothing if the next
// argument is missing or is another option.
static std::optional<std::string> TakeOptionalValue(Span<std::string const> args, int& i) {
  if (i + 1 < isize(args) && !args[i + 1].starts_with("--")) {
    return args[++i];
  }
  return std::nullopt;
}

// Parses the optional address and port after a --connect at args[i]. Returns an error string.
static std::string
ParseConnect(Span<std::string const> args, int& i, std::string& outAddress, uint16_t& outPort) {
  Error error;
  auto [address, port] = ParseAddressAndPort(TakeOptionalValue(args, i).value_or(""), error);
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
      if (auto error = ParseConnect(args, i, cli.address, cli.port); !error.empty()) {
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
      if (auto error = ParseConnect(args, i, cli.address, cli.port); !error.empty()) {
        return {{}, std::move(error)};
      }
    } else if (args[i] == kNoConnectArg) {
      cli.noConnect = true;
    } else if (args[i] == kListServersArg) {
      cli.listServers = true;
    } else if (args[i] == kWaitArg) {
      cli.wait = true;
      cli.waitSeconds.reset();
      if (auto const value = TakeOptionalValue(args, i)) {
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
    } else if (args[i] == kHelpArg) {
      cli.help = true;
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
