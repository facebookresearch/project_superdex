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

#include <string_view>

namespace mochi::dbg {

// Environment variables that auto-start a loopback debug server during Context initialization.
// They are ignored unless MOCHI_DBG_ALLOW_AUTO_START is enabled at build time.
// Invalid settings log an error and skip auto-start. Context initialization continues except
// for debugger-owned launches (see kDebugServerIsChildProcessEnvVar).
// Launchers like `mdb --run` set these variables in the child's environment.
// Every new Context rereads these settings, including in descendant processes.
// Preserve them through Buck and other wrappers that launch the intended runtime.
// Omit these variables from environments passed to auxiliary children that must
// not start a server or wait for their own debugger connection.

/// Set to `1` to auto-start. Unset, empty, or `0` disables startup and ignores the other settings.
constexpr std::string_view kDebugServerStartEnvVar = "MOCHI_DBG_START";

/// Overrides the discovery label. When unset or empty, the label is derived from scenes.
constexpr std::string_view kDebugServerLabelEnvVar = "MOCHI_DBG_LABEL";

/// Set to `0` to let the OS choose a TCP port. For a preferred port (1 through 65535),
/// the server may choose a later port if the preferred one is taken. Unset uses the default port.
constexpr std::string_view kDebugServerPortEnvVar = "MOCHI_DBG_PORT";

/// Waits for a connection after startup. A positive finite number sets the timeout in seconds.
/// On timeout, an error is logged, initialization continues, and the server keeps listening.
/// Use `-1` to wait indefinitely.
/// Unset or empty means no wait.
constexpr std::string_view kDebugServerWaitEnvVar = "MOCHI_DBG_WAIT";

/// Set to `1` for a debugger-owned launch. The host exits if auto-start fails or the
/// debugger disconnects after the server sends its welcome. An explicit Stop() is safe.
constexpr std::string_view kDebugServerIsChildProcessEnvVar = "MOCHI_DBG_IS_CHILD_PROCESS";

} // namespace mochi::dbg
