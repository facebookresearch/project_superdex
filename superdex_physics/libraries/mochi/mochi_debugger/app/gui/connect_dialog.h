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

#include <mochi_core/net/server_list.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_physics/dbg/protocol.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace mochi::dbg {

struct UiState;

enum class ConnectDialogTab { Connect, RunBuck, RunExecutable };

// Modal dialog to connect to a server or, when auto-start is allowed, run a target
struct ConnectDialogState {
  bool shouldOpen = false; // Setting this to true triggers the dialog to open
  std::optional<ConnectDialogTab> tabToSelect; // Selected on the next draw. nullopt: no change
  bool shouldCancel = false; // Setting this to true triggers the dialog to cancel
  bool startPaused = true; // Option to automatically pause the scene(s)
  std::array<char, 64> address = {}; // filled with defaults when the dialog opens
  std::array<char, 6> port = {}; // room for 5 digits + null terminator
  net::ServerList serverList{kDiscoveryPort};
  DynamicArray<net::ServerInfo> servers; // discovered servers (polled while open)
};

// Stop any launched target and clear the previous connection's scene.
void ClearConnection(UiState& state);

// Clear the connection, store the address and port, and initiate a connection.
void ConnectTo(UiState& state, std::string_view address, uint16_t port);

void BuildConnectDialog(UiState& state);

} // namespace mochi::dbg
