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

#include "child_input.h"

#include <mochi_core/net/message_server.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/test/wait_until.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/guarded.h>
#include <mochi_debugger/lib/process.h>

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#if MOCHI_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <signal.h>
#include <unistd.h>
#endif

using namespace mochi;

#ifndef MOCHI_ENABLE_TCP_TESTS
#define MOCHI_ENABLE_TCP_TESTS 0
#endif

static std::string TestProgram(char const* variable) {
  auto const* path = std::getenv(variable);
  EXPECT_NE(nullptr, path) << variable;
  return path ? path : "";
}

static std::string HostPath() {
  return TestProgram("MOCHI_MDB_TEST_HOST");
}

#if MOCHI_PLATFORM_WINDOWS
// Test runners stage the runtime next to the test executable. Make it available to its children.
static std::filesystem::path TestDirectory() {
  std::wstring path(32768, L'\0');
  auto const length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
  EXPECT_GT(length, 0);
  EXPECT_LT(length, path.size());
  path.resize(length);
  return std::filesystem::path(path).parent_path();
}
#endif

static ChildProcessOptions MdbOptions(
    DynamicArray<std::string> args,
    Guarded<std::string>& output) {
  ChildProcessOptions options;
  options.executable = std::filesystem::u8path(TestProgram("MOCHI_MDB_TEST_EXE"));
  options.arguments = std::move(args);
#if MOCHI_PLATFORM_WINDOWS
  auto const runtime = TestDirectory().u8string();
  options.environment["PATH"].assign(runtime.begin(), runtime.end());
#endif
  options.outputCallback = [&](ChildOutputStream, std::string line) {
    output.Mutate([&](auto& text) { text += line; });
  };
  return options;
}

#if MOCHI_PLATFORM_LINUX
// The test runner can list shared-library directories relative to its own working directory.
static void UseAbsoluteLibraryPath(ChildProcessOptions& options) {
  char const* value = std::getenv("LD_LIBRARY_PATH");
  if (value == nullptr) {
    return;
  }
  std::string absolute;
  std::string_view entries = value;
  while (true) {
    auto const end = entries.find(':');
    std::filesystem::path const entry{std::string{entries.substr(0, end)}};
    absolute += std::filesystem::absolute(entry.empty() ? "." : entry).string();
    if (end == std::string_view::npos) {
      break;
    }
    absolute += ':';
    entries.remove_prefix(end + 1);
  }
  options.environment["LD_LIBRARY_PATH"] = std::move(absolute);
}
#endif

#if MOCHI_ENABLE_TCP_TESTS
static bool TargetRunning(int pid) {
#if MOCHI_PLATFORM_WINDOWS
  HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
  if (process == nullptr) {
    return false;
  }
  bool const running = WaitForSingleObject(process, 0) != WAIT_OBJECT_0;
  CloseHandle(process);
  return running;
#elif MOCHI_PLATFORM_LINUX
  std::ifstream file{"/proc/" + std::to_string(pid) + "/stat"};
  std::string status;
  std::getline(file, status);
  auto const end = status.rfind(") ");
  return end != std::string::npos && status[end + 2] != 'Z';
#else
  return kill(pid, 0) == 0;
#endif
}

static int TargetPid(Guarded<std::string>& output) {
  return output.Read([](auto const& text) {
    constexpr std::string_view prefix = "MDB_TARGET_PID ";
    auto const begin = text.find(prefix);
    int pid = 0;
    if (begin != std::string::npos) {
      auto const* end = text.data() + text.size();
      auto const result = std::from_chars(text.data() + begin + prefix.size(), end, pid);
      if (result.ec == std::errc{} && pid > 1 && result.ptr != end &&
          (*result.ptr == '\n' || *result.ptr == '\r')) {
        return pid;
      }
    }
    return 0;
  });
}

#endif

#if !MOCHI_DBG_ALLOW_AUTO_START
TEST(MdbRun, DisabledAutoStartRejectsLaunchCommands) {
  for (DynamicArray<std::string> const& args :
       {DynamicArray<std::string>{"--run", HostPath()},
        DynamicArray<std::string>{"run", HostPath()},
        DynamicArray<std::string>{"buck", "run", "target"},
        DynamicArray<std::string>{"buck2", "run", "target"}}) {
    Guarded<std::string> output;
    auto options = MdbOptions(args, output);
    options.inheritStdin = false;
    auto child = SpawnChildProcess(options, test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    EXPECT_EQ(1, child->WaitForExit(5));
    child.reset();
    auto const text = output.Load();
    EXPECT_NE(std::string::npos, text.find("MOCHI_DBG_ALLOW_AUTO_START=1"));
    EXPECT_EQ(std::string::npos, text.find("Launching"));
    EXPECT_EQ(std::string::npos, text.find("MDB_TARGET_PID"));
  }
}
#endif

#if MOCHI_ENABLE_TCP_TESTS
TEST(MdbRun, RejectedInitialHandshakeEndsBoundedAndUnlimitedWaits) {
  net::MessageServer server;
  server.SetVersion(0);
  server.Start(0, 2, "mdb-test-incompatible");
  std::string const address = "127.0.0.1:" + std::to_string(server.GetPort());
  for (bool bounded : {false, true}) {
    Guarded<std::string> output;
    auto options = MdbOptions({"--connect", address, "--wait"}, output);
    if (bounded) {
      options.arguments.push_back("5");
    }
    test::ChildInput input;
    ASSERT_TRUE(input.IsOpen());
    auto child = SpawnChildProcess(options, test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    EXPECT_EQ(1, child->WaitForExit(10));
    child.reset();
    EXPECT_NE(0, server.GetPort());
    EXPECT_NE(std::string::npos, output.Read([](auto const& text) { return text.find("failed"); }));
  }
}
#endif

#if MOCHI_PLATFORM_WINDOWS
TEST(MdbRun, WindowsConsoleTerminationRestoresModes) {
  // Ctrl+C goes to every process on the console. Isolate the controller and its MDB
  // children in a hidden console, with a job to clean up the whole tree on timeout.
  HANDLE const job = CreateJobObjectW(nullptr, nullptr);
  ASSERT_NE(nullptr, job);
  MOCHI_DEFER(CloseHandle(job));
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  ASSERT_TRUE(
      SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)));
  auto const host = std::filesystem::u8path(HostPath());
  auto const mdb =
      std::filesystem::absolute(std::filesystem::u8path(TestProgram("MOCHI_MDB_TEST_EXE")));
  std::wstring command = L"mdb_test_host --console " + mdb.native();
  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  startup.dwFlags = STARTF_USESHOWWINDOW;
  startup.wShowWindow = SW_HIDE;
  PROCESS_INFORMATION controller{};
  ASSERT_TRUE(CreateProcessW(
      host.c_str(),
      command.data(),
      nullptr,
      nullptr,
      FALSE,
      CREATE_NEW_CONSOLE | CREATE_SUSPENDED,
      nullptr,
      TestDirectory().c_str(),
      &startup,
      &controller))
      << GetLastError();
  MOCHI_DEFER({
    TerminateProcess(controller.hProcess, 1);
    CloseHandle(controller.hThread);
    CloseHandle(controller.hProcess);
  });
  ASSERT_TRUE(AssignProcessToJobObject(job, controller.hProcess));
  ASSERT_NE(static_cast<DWORD>(-1), ResumeThread(controller.hThread));
  ASSERT_EQ(WAIT_OBJECT_0, WaitForSingleObject(controller.hProcess, 90000));
  DWORD code = 1;
  ASSERT_TRUE(GetExitCodeProcess(controller.hProcess, &code));
  EXPECT_EQ(0, code) << "Console check failed at mdb_test_host.cpp:" << code;
}
#endif

#if MOCHI_ENABLE_TCP_TESTS
TEST_IF(MOCHI_DBG_ALLOW_AUTO_START, MdbRun, OwnedIncompatibleServerEndsUnlimitedWait) {
  Guarded<std::string> output;
  auto options = MdbOptions({"--run", HostPath(), "mismatch"}, output);
  test::ChildInput input;
  ASSERT_TRUE(input.IsOpen());
  auto child = SpawnChildProcess(options, test::ExpectOK{});
  ASSERT_NE(nullptr, child);
  ASSERT_TRUE(test::WaitUntil([&] { return TargetPid(output) > 0; }, 5, false));
  int const target = TargetPid(output);
  auto const exitCode = child->WaitForExit(10);
  EXPECT_EQ(1, exitCode);
  EXPECT_TRUE(test::WaitUntil([&] { return !TargetRunning(target); }, 5, false));
  child.reset();
  EXPECT_NE(std::string::npos, output.Load().find("protocol version")) << output.Load();
}
#endif

TEST_IF(MOCHI_DBG_ALLOW_AUTO_START, MdbRun, BuckPathWarmupAndTargetDiagnostics) {
  auto dir = CreateTempDirectory("mdb_buck_test", test::ExpectOK{});
  auto const work = dir.Path() / "project";
  ASSERT_TRUE(std::filesystem::create_directory(work));
  ASSERT_TRUE(std::ofstream(work / "BUCK").good());
#if MOCHI_PLATFORM_WINDOWS
  auto const buck = dir.Path() / "BUCK2.EXE";
  std::filesystem::copy_file(std::filesystem::u8path(HostPath()), buck);
#else
  auto const buck = dir.Path() / "buck2";
  // Keep the original binary's location for relative shared-library lookup.
  std::filesystem::create_symlink(std::filesystem::absolute(HostPath()), buck);
#endif
  Guarded<std::string> output;
  // A failed warmup exercises the launcher's PATH lookup without starting discovery.
  auto options = MdbOptions({"--agent", "buck", "run", "--chdir", ".", "fail-build"}, output);
  options.workingDirectory = work;
#if MOCHI_PLATFORM_LINUX
  UseAbsoluteLibraryPath(options);
#endif
  auto const path = dir.Path().u8string();
  auto& searchPath = options.environment["PATH"];
#if MOCHI_PLATFORM_WINDOWS
  searchPath.insert(0, ";");
#endif
  searchPath.insert(searchPath.begin(), path.begin(), path.end());
  options.inheritStdin = false;
  auto child = SpawnChildProcess(options, test::ExpectOK{});
  ASSERT_NE(nullptr, child);
  EXPECT_EQ(1, child->WaitForExit(15));
  child.reset();
  auto const text = output.Exchange();
  SCOPED_TRACE(text);
  EXPECT_NE(std::string::npos, text.find("startup-error"));
  EXPECT_NE(std::string::npos, text.find("MDB_WARMUP"));
  EXPECT_NE(std::string::npos, text.find("Build failed with exit code 17"));
  EXPECT_EQ(std::string::npos, text.find("MDB_TARGET_PID"));
#if MOCHI_ENABLE_TCP_TESTS
  options.arguments = {
      "--agent", "--wait", "1", "buck2", "run", "--chdir", ".", "target", "--", "echo-env"};
  child = SpawnChildProcess(options, test::ExpectOK{});
  ASSERT_NE(nullptr, child);
  EXPECT_EQ(1, child->WaitForExit(15));
  child.reset();
  auto const result = output.Load();
  EXPECT_NE(std::string::npos, result.find("MDB_ENV_OK")) << result;
  EXPECT_NE(std::string::npos, result.find("exited with code 17")) << result;
#endif
}

#if MOCHI_ENABLE_TCP_TESTS
#if !MOCHI_PLATFORM_WINDOWS
TEST_IF(MOCHI_DBG_ALLOW_AUTO_START, MdbRun, SignalsCleanUpOwnedChildWithPipedInput) {
  for (int signal : {SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGPIPE}) {
    Guarded<std::string> output;
    auto options = MdbOptions({"--run", HostPath(), "no-server"}, output);
    test::ChildInput input;
    ASSERT_TRUE(input.IsOpen());
    auto child = SpawnChildProcess(options, test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    ASSERT_TRUE(test::WaitUntil([&] { return TargetPid(output) > 0; }, 5));
    int const target = TargetPid(output);
    ASSERT_EQ(0, kill(static_cast<pid_t>(child->GetProcessId()), signal));
    EXPECT_EQ(128 + signal, child->WaitForExit(5));
    EXPECT_TRUE(test::WaitUntil([&] { return !TargetRunning(target); }, 5, false));
  }
}
#endif

TEST_IF(MOCHI_DBG_ALLOW_AUTO_START, MdbRun, ConnectedQuitDisconnectAndEofCleanUpOwnedChild) {
  for (std::string_view command : {"quit\n", "disconnect\n", "\"disconnect\"\n", ""}) {
    SCOPED_TRACE(command);
    Guarded<std::string> output;
    auto options = MdbOptions({"--run", HostPath()}, output);
    test::ChildInput input;
    ASSERT_TRUE(input.IsOpen());
    auto child = SpawnChildProcess(options, test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    bool const ready = test::WaitUntil(
        [&] {
          return output.Read(
              [](auto const& text) { return text.find("MDB_TARGET_READY") != std::string::npos; });
        },
        5,
        false);
    if (!ready) {
      child.reset();
    }
    ASSERT_TRUE(ready) << output.Load();
    int const target = TargetPid(output);
    ASSERT_GT(target, 0);
    // Disconnecting stops the target but keeps mdb running until EOF.
    if (!command.empty()) {
      input.Write(command);
    }
    if (command.find("disconnect") != std::string_view::npos) {
      EXPECT_TRUE(test::WaitUntil([&] { return !TargetRunning(target); }, 5, false));
      EXPECT_FALSE(child->WaitForExit(0).has_value());
    }
    input.Close();
    auto const exitCode = child->WaitForExit(5);
    if (exitCode != 0) {
      child.reset();
    }
    EXPECT_EQ(0, exitCode) << output.Load();
    EXPECT_TRUE(test::WaitUntil([&] { return !TargetRunning(target); }, 5, false));
  }
}

TEST_IF(MOCHI_DBG_ALLOW_AUTO_START, MdbRun, ConnectionLossEndsIdleSession) {
  for (bool agent : {false, true}) {
    SCOPED_TRACE(agent);
    Guarded<std::string> output;
    auto options = agent ? MdbOptions({"--agent", "--run", HostPath(), "stop-server"}, output)
                         : MdbOptions({"--run", HostPath(), "stop-server"}, output);
    test::ChildInput input;
    ASSERT_TRUE(input.IsOpen());
    auto child = SpawnChildProcess(options, test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    // Keep stdin open. The host stops its server but stays alive until MDB terminates it.
    EXPECT_EQ(1, child->WaitForExit(10));
    child.reset();
    auto const text = output.Load();
    SCOPED_TRACE(text);
    EXPECT_NE(std::string::npos, text.find("Lost connection to the launched program"));
    if (agent) {
      EXPECT_NE(std::string::npos, text.find(R"("type":"ready")"));
    } else {
      int const target = TargetPid(output);
      ASSERT_GT(target, 0);
      EXPECT_TRUE(test::WaitUntil([&] { return !TargetRunning(target); }, 5, false));
    }
  }
}
#endif // MOCHI_ENABLE_TCP_TESTS
