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

#include <mochi_debugger/lib/command_line.h>
#include <mochi_debugger/lib/run_session.h>

#include <memory>
#include <string>

namespace mochi::dbg {

class AgentSession;
class DebugClient;
class Terminal;

/**
 * @brief Launch cli.runArgs in a run session and wait until the client connects to it.
 *
 * @details Reports progress to the terminal or the agent log. The --wait limit applies separately
 * to discovery and the handshake. The build has no limit.
 * @param terminal Text output for human sessions. Required when agent is null.
 * @return Empty on success, or the failure reason.
 */
std::string StartRunSession(
    MdbCommandLine const& cli,
    DebugClient& client,
    Terminal* terminal,
    AgentSession* agent,
    std::unique_ptr<RunSession>& session);

} // namespace mochi::dbg
