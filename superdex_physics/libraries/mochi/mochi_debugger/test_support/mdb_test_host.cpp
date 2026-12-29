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

#include <mochi_core/net/message_server.h>
#include <mochi_core/utils/defer.h>
#include <mochi_physics/dbg/debug_server_env.h>
#include <mochi_physics/dbg/protocol.h>
#include <mochi_physics/mochi_physics.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>

#if MOCHI_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <unistd.h>
#endif

using namespace mochi;

#if MOCHI_PLATFORM_WINDOWS
static BOOL WINAPI KeepConsoleControllerAlive(DWORD) {
  return TRUE;
}

static bool SendConsoleInput(HANDLE input, int action) {
  if (action < 2) {
    return GenerateConsoleCtrlEvent(action == 0 ? CTRL_C_EVENT : CTRL_BREAK_EVENT, 0) != FALSE;
  }
  INPUT_RECORD key{};
  key.EventType = KEY_EVENT;
  key.Event.KeyEvent.bKeyDown = TRUE;
  key.Event.KeyEvent.wRepeatCount = 1;
  for (wchar_t ch : std::wstring_view{action == 2 ? L"quit\r" : L"\x04"}) {
    key.Event.KeyEvent.uChar.UnicodeChar = ch;
    key.Event.KeyEvent.wVirtualKeyCode = ch == L'\r' ? VK_RETURN : 0;
    DWORD written = 0;
    if (!WriteConsoleInputW(input, &key, 1, &written) || written != 1) {
      return false;
    }
  }
  return true;
}

static int CheckConsoleModes(wchar_t const* executable) {
  if (!SetConsoleCtrlHandler(KeepConsoleControllerAlive, TRUE) ||
      !SetConsoleCtrlHandler(nullptr, FALSE)) {
    return __LINE__;
  }
  HANDLE const input = GetStdHandle(STD_INPUT_HANDLE);
  HANDLE const output = GetStdHandle(STD_OUTPUT_HANDLE);
  DWORD inMode, outMode;
  if (!GetConsoleMode(input, &inMode) || !GetConsoleMode(output, &outMode)) {
    return __LINE__;
  }
  inMode = (inMode | ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT) &
      ~ENABLE_VIRTUAL_TERMINAL_INPUT;
  outMode &= ~ENABLE_VIRTUAL_TERMINAL_PROCESSING;
  if (!SetConsoleMode(input, inMode) || !SetConsoleMode(output, outMode)) {
    return __LINE__;
  }
  for (int action = 0; action < 4; ++action) {
    // MDB must share this console and receive its control events.
    wchar_t command[] = L"mdb --no-connect";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION mdb{};
    if (!FlushConsoleInputBuffer(input) ||
        !CreateProcessW(
            executable, command, nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &mdb)) {
      return __LINE__;
    }
    CloseHandle(mdb.hThread);
    MOCHI_DEFER(CloseHandle(mdb.hProcess));
    DWORD in, out;
    auto const deadline = GetTickCount64() + 10000;
    do {
      if (!GetConsoleMode(input, &in) || !GetConsoleMode(output, &out) ||
          GetTickCount64() >= deadline || WaitForSingleObject(mdb.hProcess, 1) != WAIT_TIMEOUT) {
        return __LINE__;
      }
    } while ((in & (ENABLE_ECHO_INPUT | ENABLE_LINE_INPUT)) ||
             !(out & ENABLE_VIRTUAL_TERMINAL_PROCESSING));
    if (!SendConsoleInput(input, action) ||
        WaitForSingleObject(mdb.hProcess, 10000) != WAIT_OBJECT_0) {
      return __LINE__;
    }
    DWORD code = 0;
    if (!GetExitCodeProcess(mdb.hProcess, &code) || code != (action < 2 ? 0xC000013Au : 0u)) {
      return __LINE__;
    }
    if (!GetConsoleMode(input, &in) || in != inMode || !GetConsoleMode(output, &out) ||
        out != outMode) {
      return __LINE__;
    }
  }
  return 0;
}
#endif

// These modes simulate slow builds, unavailable servers, and later connection loss.
// NOLINTBEGIN(facebook-hte-BadCall-sleep_for)
int main(int argc, char** argv) {
#if MOCHI_PLATFORM_WINDOWS
  // The controller receives the full native path as the rest of the command line.
  constexpr std::wstring_view prefix = L"mdb_test_host --console ";
  std::wstring_view const command{GetCommandLineW()};
  if (command.starts_with(prefix)) {
    return CheckConsoleModes(command.data() + prefix.size());
  }
#endif
  bool build = false;
  bool noServer = false;
  bool mismatch = false;
  bool stopServer = false;
  for (int i = 1; i < argc; ++i) {
    std::string_view const arg{argv[i]};
    build |= arg == "build";
    noServer |= arg == "no-server";
    mismatch |= arg == "mismatch";
    stopServer |= arg == "stop-server";
    if (build && arg.starts_with("--chdir")) {
      return 2;
    }
  }
  if (build) {
    std::puts("MDB_WARMUP");
    std::fflush(stdout);
    if (std::string_view{argv[argc - 1]} == "fail-build") {
      return 17;
    }
    std::this_thread::sleep_for(std::chrono::seconds(2));
    return 0;
  }
#if MOCHI_PLATFORM_WINDOWS
  std::printf("MDB_TARGET_PID %lu\n", GetCurrentProcessId());
#else
  std::printf("MDB_TARGET_PID %ld\n", static_cast<long>(getpid()));
#endif
  std::fflush(stdout);
  if (argc > 1 && std::string_view{argv[argc - 1]} == "echo-env") {
    auto env = [](std::string_view key) -> std::string_view {
      char const* value = std::getenv(key.data());
      return value ? value : "";
    };
    if (env(dbg::kDebugServerStartEnvVar) == "1" && env(dbg::kDebugServerPortEnvVar) == "0" &&
        env(dbg::kDebugServerWaitEnvVar) == "-1" && !env(dbg::kDebugServerLabelEnvVar).empty()) {
      // Exercise the startup-error tail, including a last line without a newline.
      std::fputs("MDB_ENV_OK", stderr);
    }
    return 17;
  }
  if (noServer) {
    std::this_thread::sleep_for(std::chrono::seconds(30));
    return 0;
  }
  if (mismatch) {
    net::MessageServer server;
    server.SetVersion(0);
    server.SetDiscoveryPort(dbg::kDiscoveryPort);
    server.Start(dbg::kDefaultDebugServerPort, 1, std::getenv("MOCHI_DBG_LABEL"));
    std::this_thread::sleep_for(std::chrono::seconds(30));
    return 0;
  }
  Context* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  std::puts("MDB_TARGET_READY");
  std::fflush(stdout);
  if (stopServer) {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    context->GetDebugServer().Stop();
  }
  std::this_thread::sleep_for(std::chrono::seconds(30));
}
// NOLINTEND(facebook-hte-BadCall-sleep_for)
