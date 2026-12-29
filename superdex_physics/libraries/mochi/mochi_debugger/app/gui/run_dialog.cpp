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

#include "run_dialog.h"

#include "connect_dialog.h"
#include "gui.h"
#include "ui_helpers.h"

#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/string_utils.h>
#include <mochi_debugger/lib/debug_client.h>
#include <mochi_debugger/lib/executable_path.h>
#include <simple_reflection/simple_reflection_console.h>
#include <tinyfiledialogs.h>

#include <imguios/imguios.h>
#include <misc/cpp/imgui_stdlib.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace mochi::dbg {

static std::filesystem::path PathFromUtf8(std::string_view text) {
  return std::filesystem::path{std::u8string{text.begin(), text.end()}};
}

static std::string PathToUtf8(std::filesystem::path const& path) {
  auto const text = path.u8string();
  return {text.begin(), text.end()};
}

// Split arguments with the reflection console's quoting rules.
static DynamicArray<std::string> TokenizeArguments(std::string_view text, std::string& error) {
  size_t offset = 0;
  DynamicArray<std::string> args;
  // The reflection console exposes its tokenizer only in detail.
  // NOLINTNEXTLINE(facebook-hte-DetailCall)
  for (auto& token : SReflect::detail::ConsoleTokenize(text, error, &offset)) {
    args.push_back(std::move(token.text));
  }
  if (!error.empty()) {
    error = Format("At byte %zu: %s", offset, error.c_str());
  }
  return args;
}

// tinyfiledialogs reads UTF-8 and expects native separators in the default path.
static std::string NativeDefaultPath(std::string_view field) {
  auto path = PathFromUtf8(field);
  path.make_preferred();
  return PathToUtf8(path);
}

// The dialog disables other tab stops, so Tab cycles through the text fields. Enter submits.
static void InputField(char const* id, std::string& text, bool& submit) {
  ImGui::PushItemFlag(ImGuiItemFlags_NoTabStop, false);
  MOCHI_DEFER(ImGui::PopItemFlag());
  submit |= ImGui::InputText(id, &text, ImGuiInputTextFlags_EnterReturnsTrue);
}

static bool BrowseButton(char const* label, std::string& path, bool& submit) {
  ImGui::PushID(label);
  MOCHI_DEFER(ImGui::PopID());
  ImGui::TextUnformatted(label);
  auto const& style = ImGui::GetStyle();
  float const width = ImGui::CalcTextSize("Browse...").x + 2 * style.FramePadding.x;
  ImGui::SetNextItemWidth(-width - style.ItemSpacing.x);
  InputField("##path", path, submit);
  ImGui::SameLine();
  return ImGui::Button("Browse...");
}

static void DirectoryField(char const* label, std::string& path, bool& submit) {
  if (BrowseButton(label, path, submit)) {
    if (auto const* picked = tinyfd_selectFolderDialog(
            "Pick a working directory", NativeDefaultPath(path).c_str())) {
      path = picked;
    }
  }
}

static void ProgramField(RunDialogState& dialog, bool& submit) {
  if (!BrowseButton("Program", dialog.program, submit)) {
    return;
  }
  auto const path = NativeDefaultPath(dialog.program);
#if MOCHI_PLATFORM_WINDOWS
  char const* filters[] = {"*.exe"};
  auto const* picked = tinyfd_openFileDialog(
      "Pick a program to run", path.c_str(), 1, filters, "Executable files", 0);
  if (picked && !EndsWithCaseInsensitive(picked, ".exe")) {
    dialog.status = "Choose an .exe program.";
    return;
  }
#else
  auto const* picked =
      tinyfd_openFileDialog("Pick a program to run", path.c_str(), 0, nullptr, nullptr, 0);
#endif
  if (picked) {
    dialog.program = picked;
  }
}

static void TextField(char const* label, std::string& text, bool& submit) {
  ImGui::TextUnformatted(label);
  ImGui::SetNextItemWidth(-1);
  ImGui::PushID(label);
  MOCHI_DEFER(ImGui::PopID());
  InputField("##text", text, submit);
}

static void StartRun(UiState& state) {
  auto& dialog = state.runDialog;
  dialog.launchOutput = std::nullopt;
  bool const buck = dialog.runBuckTab;
  std::string error;
  auto const arguments = TokenizeArguments(buck ? dialog.targetArgs : dialog.programArgs, error);
  if (!error.empty()) {
    dialog.status = "Arguments: " + error;
    return;
  }
  std::string runCwd;
  if (auto const& cwd = buck ? dialog.buckWorkingDir : dialog.workingDir; !cwd.empty()) {
    std::error_code code;
    auto const directory = std::filesystem::absolute(PathFromUtf8(cwd), code);
    if (code || !std::filesystem::is_directory(directory, code)) {
      dialog.status = "The working directory must name an existing directory.";
      return;
    }
    runCwd = PathToUtf8(directory);
  } else if (buck) {
    dialog.status = "Choose the Buck project working directory.";
    return;
  }

  DynamicArray<std::string> runArgs;
  if (buck) {
    auto mode = TokenizeArguments(dialog.mode, error);
    if (!error.empty()) {
      dialog.status = "Mode/options: " + error;
      return;
    }
    if (!mode.empty() && !mode.front().empty() && !mode.front().starts_with('@') &&
        !mode.front().starts_with('-')) {
      mode.front().insert(mode.front().begin(), '@');
    }
    // The log view is append-only, so Buck prints plain text.
    runArgs = {"buck2", "run", "--console=simplenotty"};
    runArgs.append(mode);
    runArgs.push_back(dialog.target);
    if (!arguments.empty()) {
      runArgs.push_back("--");
      runArgs.append(arguments);
    }
  } else {
    runArgs = {dialog.program};
    runArgs.append(arguments);
  }

  ClearConnection(state);
  state.connection.address.clear();
  state.connection.port = 0;
  state.client->SetSceneStepMode(StepMode::Pause);
  dialog.status.clear();
  dialog.launchOutput.Mutate([](auto& lines) { lines.emplace(); });
  dialog.buildStarted = std::chrono::steady_clock::now();
  RunSession::Options options;
  options.runArgs = std::move(runArgs);
  options.runCwd = std::move(runCwd);
  options.labelPrefix = "dbg";
  // Buck writes progress to stderr, even when launched from the Run Executable tab.
  options.targetOutput = [&log = state.logView,
                          &output = dialog.launchOutput,
                          isBuckCommand = IsBuckExecutable(options.runArgs[0])](
                             ChildOutputStream stream, std::string line) {
    // An embedded NUL would truncate the terminal's entire text buffer in ImGui.
    std::ranges::replace(line, '\0', '?');
    output.Mutate([&](auto& lines) {
      if (!lines) {
        return;
      }
      constexpr size_t kOutputTailLines = 40;
      if (lines->size() == kOutputTailLines) {
        lines->pop_front();
      }
      lines->push_back(line);
    });
    bool const error = !isBuckCommand && stream == ChildOutputStream::Stderr;
    log.AddLine(error ? LogChannel::Error : LogChannel::Info, std::move(line), "", 0);
  };
  options.buildOutput = options.targetOutput;
  dialog.session = std::make_unique<RunSession>(*state.client, std::move(options));
}

static void BuildRunStatus(RunDialogState const& dialog) {
  bool const visible = ImGui::BeginChild(
      "##runStatus",
      ImVec2(0, -ImGui::GetFrameHeightWithSpacing()),
      true,
      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
  MOCHI_DEFER(ImGui::EndChild());
  if (!visible) {
    return;
  }

  switch (dialog.session ? dialog.session->GetState() : RunSession::State::Failed) {
    case RunSession::State::Building: {
      auto const elapsed = std::chrono::steady_clock::now() - dialog.buildStarted;
      auto const seconds =
          static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(elapsed).count());
      ImGui::Text("Building Buck target... %lldm %02llds", seconds / 60, seconds % 60);
      break;
    }
    case RunSession::State::Discovering:
      ImGui::Text("Waiting for %s", dialog.session->GetLabel().c_str());
      break;
    case RunSession::State::Connecting:
      ImGui::TextUnformatted("Connecting...");
      break;
    case RunSession::State::Connected:
    case RunSession::State::Failed:
    case RunSession::State::Ended:
    case RunSession::State::Detached:
      if (!dialog.status.empty()) {
        ImGui::TextWrapped("%s", dialog.status.c_str());
      }
      break;
  }

  auto const lines = dialog.launchOutput.Load();
  if (!lines || lines->empty()) {
    return;
  }
  ImGui::Separator();
  bool const outputVisible = ImGui::BeginChild("##launchOutput");
  MOCHI_DEFER(ImGui::EndChild());
  if (!outputVisible) {
    return;
  }
  bool const followOutput = ImGui::GetScrollY() >= ImGui::GetScrollMaxY();
  ImGui::PushTextWrapPos(0);
  MOCHI_DEFER(ImGui::PopTextWrapPos());
  for (std::string_view line : *lines) {
    if (line.ends_with('\n')) {
      line.remove_suffix(1);
    }
    if (line.ends_with('\r')) {
      line.remove_suffix(1);
    }
    ImGui::TextUnformatted(line.data(), line.data() + line.size());
  }
  if (followOutput) {
    ImGui::SetScrollHereY(1.0f);
  }
}

void OpenRunTabs(UiState& state) {
  auto& dialog = state.runDialog;
  dialog.status.clear();
  if (!dialog.session) {
    dialog.launchOutput = std::nullopt;
  }
#if MOCHI_INTERNAL
  if (!dialog.fieldsInitialized) {
    dialog.fieldsInitialized = true;
    std::error_code error;
    auto const cwd = std::filesystem::current_path(error);
    if (!error) {
      dialog.buckWorkingDir = PathToUtf8(cwd);
    }
  }
#endif
}

void BuildRunTab(UiState& state, bool buck, bool appearing) {
  auto& dialog = state.runDialog;
  dialog.runBuckTab = buck;
  if (appearing) {
    ImGui::SetKeyboardFocusHere();
  }
  bool submit = false;
  if (buck) {
    // Fields follow the order of `buck2 run @mode target -- args`.
    TextField("Buck Mode", dialog.mode, submit);
    TextField("Buck Target", dialog.target, submit);
    TextField("Target Arguments", dialog.targetArgs, submit);
    DirectoryField("Working Directory", dialog.buckWorkingDir, submit);
  } else {
    ProgramField(dialog, submit);
    TextField("Target Arguments", dialog.programArgs, submit);
    DirectoryField("Working Directory", dialog.workingDir, submit);
  }
  BuildRunStatus(dialog);

  auto const& style = ImGui::GetStyle();
  float const buttonsWidth = ImGui::CalcTextSize("Run").x + ImGui::CalcTextSize("Cancel").x +
      4 * style.FramePadding.x + style.ItemSpacing.x;
  ImGui::SetCursorPosX(
      std::max(ImGui::GetCursorPosX(), ImGui::GetContentRegionMax().x - buttonsWidth));
  auto const& target = buck ? dialog.target : dialog.program;
  bool const launching =
      dialog.session && dialog.session->GetState() != RunSession::State::Connected;
  bool const canRun = !launching && !target.empty();
  if (UiButton("Run", "Launch the program and connect to it", canRun) || (submit && canRun)) {
    StartRun(state);
  }
  ImGui::SameLine();
  if (ImGui::Button("Cancel")) {
    CancelRunLaunch(dialog);
    ImGui::CloseCurrentPopup();
  }
}

void CancelRunLaunch(RunDialogState& dialog) {
  if (dialog.session && dialog.session->GetState() != RunSession::State::Connected) {
    dialog.session.reset();
  }
}

bool UpdateRunSession(UiState& state) {
  auto& dialog = state.runDialog;
  if (!dialog.session) {
    return false;
  }
  bool const wasConnected = dialog.session->GetState() == RunSession::State::Connected;
  switch (dialog.session->Poll()) {
    case RunSession::State::Building:
    case RunSession::State::Discovering:
    case RunSession::State::Connecting:
      return false;
    case RunSession::State::Connected:
      if (!wasConnected) {
        dialog.launchOutput = std::nullopt;
      }
      return !wasConnected;
    case RunSession::State::Failed:
      dialog.status = dialog.session->GetError();
      state.logView.AddLine(LogChannel::Error, dialog.status, "", 0);
      break;
    case RunSession::State::Ended:
    case RunSession::State::Detached:
      break;
  }
  dialog.session.reset();
  return false;
}

} // namespace mochi::dbg
