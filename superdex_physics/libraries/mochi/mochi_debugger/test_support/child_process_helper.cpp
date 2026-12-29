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

#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <string>
#include <string_view>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

static void PrintPid() {
#ifdef _WIN32
  std::printf("%lu\n", GetCurrentProcessId());
#else
  std::printf("%ld\n", static_cast<long>(getpid()));
#endif
  std::fflush(stdout);
}

// The test owns the pipe writer. EOF also releases a helper if the test process exits.
static int WaitForRelease() {
  int const byte = std::getchar();
  return byte == EOF ? 0 : byte;
}

int main(int argc, char** argv) {
#ifdef _WIN32
  _setmode(_fileno(stdout), _O_BINARY);
  _setmode(_fileno(stderr), _O_BINARY);
#endif
  if (argc < 2) {
    return 1;
  }
  std::string_view const mode = argv[1];
  if (mode == "partial") {
    std::fwrite("no-newline", 1, 10, stdout);
  } else if (mode == "long-line") {
    std::string const text(128 * 1024 + 17, 'x');
    std::fwrite(text.data(), 1, text.size(), stdout);
  } else if (mode == "input-eof") {
    return std::getchar() == EOF && std::feof(stdin) && !std::ferror(stdin) ? 0 : 1;
#ifndef _WIN32
  } else if (mode == "fd-closed" && argc == 3) {
    return fcntl(std::atoi(argv[2]), F_GETFD) == -1 ? 0 : 1;
#endif
  } else if (mode == "exit" && argc == 3) {
    return std::atoi(argv[2]);
  } else if (mode == "streams") {
    std::fputs("out-line\n", stdout);
    std::fputs("err-line\n", stderr);
  } else if (mode == "streams-partial") {
    std::fputs("out-partial", stdout);
    std::fputs("err-partial", stderr);
  } else if (mode == "environment") {
    char const* value = std::getenv("MOCHI_PROCESS_TEST_VAR");
    return value != nullptr && std::string_view{value} == "banana" ? 0 : 1;
  } else if (mode == "directory") {
    FILE* file = std::fopen("marker.txt", "r");
    if (file == nullptr) {
      return 1;
    }
    std::fclose(file);
#ifdef _WIN32
  } else if (mode == "wide-state") {
    wchar_t value[64]{};
    if (GetEnvironmentVariableW(L"MOCHI_PROCESS_WIDE_VAR", value, 64) == 0 ||
        std::wcscmp(value, L"directory 世界") != 0) {
      return 2;
    }
    FILE* file = std::fopen("marker.txt", "r");
    if (file == nullptr) {
      return 3;
    }
    char marker[16]{};
    bool const correctDirectory = argc == 3 &&
        std::fgets(marker, sizeof(marker), file) != nullptr && std::string_view{marker} == argv[2];
    std::fclose(file);
    if (!correctDirectory) {
      return 4;
    }
#endif
  } else if (mode == "args") {
    for (int i = 2; i < argc; ++i) {
      std::puts(argv[i]);
    }
#ifdef _WIN32
  } else if (mode == "descendant") {
    std::wstring executable(32768, L'\0');
    auto const length =
        GetModuleFileNameW(nullptr, executable.data(), static_cast<DWORD>(executable.size()));
    if (length == 0 || length == executable.size()) {
      return 2;
    }
    wchar_t command[] = L"helper hold";
    STARTUPINFOW startup = {};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION child = {};
    if (!CreateProcessW(
            executable.c_str(),
            command,
            nullptr,
            nullptr,
            TRUE,
            CREATE_NO_WINDOW,
            nullptr,
            nullptr,
            &startup,
            &child)) {
      return 2;
    }
    CloseHandle(child.hThread);
    CloseHandle(child.hProcess);
    if (argc == 3 && std::string_view{argv[2]} == "hold") {
      return WaitForRelease();
    }
    return argc == 3 ? std::atoi(argv[2]) : 0;
#else
  } else if (mode == "descendant" || mode == "escaped-writer") {
    // NOLINTNEXTLINE(facebook-hte-UncheckedFork)
    pid_t const child = fork();
    if (child != 0) {
      return child < 0 ? 2 : 0;
    }
    if (mode == "escaped-writer" && setsid() < 0) {
      return 2;
    }
    PrintPid();
    return WaitForRelease();
#endif
  } else if (mode == "hold") {
#ifndef _WIN32
    if (argc == 3 && std::string_view{argv[2]} == "join-parent-group") {
      auto const group = getpgid(getppid());
      if (group < 0 || setpgid(0, group) != 0) {
        return 2;
      }
    }
#endif
    PrintPid();
    return WaitForRelease();
  } else {
    return 1;
  }
  return 0;
}
