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

#include <mochi_core/utils/guarded.h>
#include <mochi_debugger/lib/run_session.h>

#include <chrono>
#include <deque>
#include <memory>
#include <optional>
#include <string>

namespace mochi::dbg {

struct UiState;

// Run tab state. The run session owns the launched target, like `mdb --run`.
struct RunDialogState {
  // Form fields persist across dialog openings.
  std::string program;
  std::string programArgs;
  std::string workingDir;
  std::string target;
  std::string targetArgs;
  std::string mode;
  std::string buckWorkingDir;
  bool fieldsInitialized = false;
  bool runBuckTab = false;
  std::string status; // Why the last launch failed

  std::chrono::steady_clock::time_point buildStarted{};
  // Keep the last few lines on failure. After connection, only the terminal needs the output.
  Guarded<std::optional<std::deque<std::string>>> launchOutput;
  std::unique_ptr<RunSession> session;
};

// The Run tabs of the connect dialog
void OpenRunTabs(UiState& state);
void BuildRunTab(UiState& state, bool buck, bool appearing);
// Stop a launch that has not connected. A connected session continues.
void CancelRunLaunch(RunDialogState& dialog);
// Advance the run session once per frame. Return true when a launch connects.
bool UpdateRunSession(UiState& state);

} // namespace mochi::dbg
