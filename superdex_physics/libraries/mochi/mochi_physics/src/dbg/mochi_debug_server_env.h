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

#include <mochi_physics/dbg/protocol.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace mochi {
class Error;
} // namespace mochi

namespace mochi::dbg {

class DebugServerInternal;
using DebugServerEnvLookup = std::function<char const*(char const*)>;

// Start the server if requested by the process environment and wait if configured.
void AutoStartDebugServerFromEnv(DebugServerInternal& server);

// Parsed startup settings. See mochi_physics/dbg/debug_server_env.h for variable behavior.
struct DebugServerEnvConfig {
  bool start = false; // MOCHI_DBG_START
  std::string label; // MOCHI_DBG_LABEL
  uint16_t port = kDefaultDebugServerPort; // MOCHI_DBG_PORT
  std::optional<double> waitTimeoutSec; // MOCHI_DBG_WAIT
};

// Read the debug server environment configuration. getEnv behaves like std::getenv and
// exists so tests can supply values without touching process state.
DebugServerEnvConfig ParseDebugServerEnv(DebugServerEnvLookup const& getEnv, Error& error);

} // namespace mochi::dbg
