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

#include <mochi_core/mochi_platform.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_debugger/lib/process.h>

#if MOCHI_PLATFORM_MACOS
#include <TargetConditionals.h>
#endif

// The child fixture needs a test environment that can execute a separate binary.
#if MOCHI_PLATFORM_LINUX || MOCHI_PLATFORM_WINDOWS || (MOCHI_PLATFORM_MACOS && TARGET_OS_OSX)

#include "child_input.h"
#include "process_output.h"

#include <mochi_core/test/wait_until.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/guarded.h>
#include <mochi_debugger/lib/debug_client.h>
#include <mochi_debugger/lib/executable_path.h>
#include <mochi_debugger/lib/run_session.h>

#include <barrier>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#if MOCHI_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace mochi;

// A backstop for a stuck child. Successful waits return as soon as the child makes progress.
static constexpr int kChildTimeoutSec = 60;

#if MOCHI_PLATFORM_WINDOWS || MOCHI_PLATFORM_MACOS || \
    (defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 29)))
static constexpr bool kSupportsChildWorkingDirectory = true;
#else
static constexpr bool kSupportsChildWorkingDirectory = false;
#endif

static std::filesystem::path HelperPath() {
#ifdef MOCHI_CHILD_TEST_HELPER_PATH
  return std::filesystem::u8path(MOCHI_CHILD_TEST_HELPER_PATH);
#elif MOCHI_PLATFORM_WINDOWS
  std::wstring path(GetEnvironmentVariableW(L"MOCHI_CHILD_TEST_HELPER", nullptr, 0), L'\0');
  path.resize(GetEnvironmentVariableW(
      L"MOCHI_CHILD_TEST_HELPER", path.data(), static_cast<DWORD>(path.size())));
  return path;
#else
  char const* path = std::getenv("MOCHI_CHILD_TEST_HELPER");
  return path ? path : "";
#endif
}

// Makes the helper runnable from `destination`.
static void PlaceHelper(std::filesystem::path const& destination) {
#if MOCHI_PLATFORM_WINDOWS
  std::filesystem::copy_file(HelperPath(), destination);
#else
  // Keep the original binary's location for relative shared-library lookup.
  std::filesystem::create_symlink(std::filesystem::absolute(HelperPath()), destination);
#endif
}

static ChildProcessOptions MakeRunOptions(std::string mode, DynamicArray<std::string> args = {}) {
  ChildProcessOptions options;
  options.executable = HelperPath();
#if MOCHI_PLATFORM_WINDOWS
  // The test runner stages the runtime DLLs beside the test executable. The helper and its
  // descendants also need them when launched from a temporary directory.
  std::wstring path(32768, L'\0');
  auto const length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
  EXPECT_GT(length, 0);
  EXPECT_LT(length, path.size());
  path.resize(length);
  auto const runtime = std::filesystem::path(path).parent_path().u8string();
  options.environment["PATH"].assign(runtime.begin(), runtime.end());

  // Capture keeps helper processes from opening a console when the test runner has none.
  if (GetConsoleCP() == 0) {
    options.outputCallback = [](ChildOutputStream, std::string) {};
  }
#endif
  options.arguments.push_back(std::move(mode));
  for (auto& arg : args) {
    options.arguments.push_back(std::move(arg));
  }
  return options;
}

static std::optional<int> RunHelper(ChildProcessOptions const& options) {
  auto child = SpawnChildProcess(options, test::ExpectOK{});
  return child ? child->WaitForExit(kChildTimeoutSec) : std::nullopt;
}

namespace {

struct Output {
  DynamicArray<std::string> out;
  DynamicArray<std::string> err;
};

} // namespace

static ChildOutputCallback Capture(Guarded<Output>& output) {
  return [&output](ChildOutputStream stream, std::string line) {
    output.Mutate([&](Output& lines) {
      (stream == ChildOutputStream::Stdout ? lines.out : lines.err).push_back(std::move(line));
    });
  };
}

static Output RunCaptured(ChildProcessOptions options) {
  Guarded<Output> output;
  options.outputCallback = Capture(output);
  EXPECT_EQ(0, RunHelper(options));
  return output.Exchange();
}

template <typename Pid>
static bool WaitForPid(Guarded<Output> const& output, Pid& pid) {
  if (!test::WaitUntil([&] { return !output.Load().out.empty(); })) {
    return false;
  }
  auto const lines = output.Load();
  auto const& line = lines.out.front();
  if (lines.out.size() != 1 || line.empty() || line.back() != '\n') {
    return false;
  }
  auto const* end = line.data() + line.size() - 1;
  auto const result = std::from_chars(line.data(), end, pid);
  return result.ec == std::errc{} && result.ptr == end && pid > 1;
}

TEST(ChildProcess, InvalidOptionsSetError) {
  auto options = MakeRunOptions("exit", {"0"});
  options.executable = "mochi-definitely-not-a-real-binary-xyz";
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));

  options.executable = HelperPath();
  options.workingDirectory = "/mochi-definitely-not-a-real-directory-xyz";
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));

  std::string const withNull{"a\0b", 3};
  auto directory = std::filesystem::path{"."}.native();
  directory.push_back(std::filesystem::path::value_type{});
  options.workingDirectory = directory;
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));

  options = MakeRunOptions("exit", {withNull});
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));

  options = MakeRunOptions("exit", {"0"});
  options.environment = {{"has=equals", "value"}};
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));
  options.environment = {{withNull, "value"}};
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));
  options.environment = {{"MOCHI_CHILD_TEST_VALUE", withNull}};
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));
}

TEST(ChildProcess, ExitStatusSurvivesRepeatedWaitsAndKill) {
#if MOCHI_PLATFORM_WINDOWS
  constexpr int nonzero = STILL_ACTIVE;
#else
  constexpr int nonzero = 3;
#endif
  for (int code : {0, nonzero}) {
    SCOPED_TRACE(code);
    auto child =
        SpawnChildProcess(MakeRunOptions("exit", {std::to_string(code)}), test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    if (code == 0) {
      ASSERT_EQ(code, child->WaitForExit());
    } else {
      ASSERT_TRUE(test::WaitUntil([&] { return !child->IsRunning(); }));
      EXPECT_EQ(code, child->WaitForExit(0));
    }
    EXPECT_FALSE(child->IsRunning());
    child->Kill();
    EXPECT_EQ(code, child->WaitForExit());
  }
}

TEST(ChildProcess, NullInputIsImmediateEof) {
  auto options = MakeRunOptions("input-eof");
  options.inheritStdin = false;
  EXPECT_EQ(0, RunHelper(options));
}

TEST(ChildProcess, LongCapturedLineIsSplitWithoutLosingBytes) {
  auto const lines = RunCaptured(MakeRunOptions("long-line"));
  std::string const full(64 * 1024, 'x');
  EXPECT_EQ((DynamicArray<std::string>{full, full, std::string(17, 'x')}), lines.out);
}

TEST(ChildProcess, CaptureBoundaryKeepsUnicodeAndTrailingNewlinesTogether) {
  constexpr size_t limit = 64 * 1024;
  for (std::string const& line :
       {std::string(limit, 'x') + "\n",
        std::string(limit - 1, 'y') + "\xF0\x9F\x98\x80\n",
        std::string(limit, 'a') + "\r\n",
        std::string(limit - 1, 'b') + "\xF0\x9F\x98\x80\r\n",
        std::string(limit - 1, 'c') + "\r\r\n",
        std::string(limit - 1, 'x') + std::string(2 * limit, '\xF0') + "\n"}) {
    std::string pending;
    std::string joined;
    int count = 0;
    auto collect = [&](ChildOutputStream, std::string chunk) {
      EXPECT_LE(chunk.size(), limit + 5);
      joined += chunk;
      ++count;
    };
    std::string_view const text{line};
    auto const tail = text.substr(limit);
    for (auto part :
         {text.substr(0, limit), tail.substr(0, tail.size() - 1), tail.substr(tail.size() - 1)}) {
      mochi::detail::DeliverOutputChunk(pending, part, ChildOutputStream::Stdout, collect);
    }
    EXPECT_TRUE(pending.empty());
    EXPECT_EQ(line, joined);
    EXPECT_EQ(line.size() <= limit + 5 ? 1 : 3, count);
  }
}

#if !MOCHI_PLATFORM_WINDOWS
TEST(ChildProcess, UnrelatedDescriptorsAreNotInherited) {
#if !MOCHI_PLATFORM_MACOS
#if !defined(__GLIBC__)
  GTEST_SKIP() << "This libc has no close-from spawn action; hosts must use close-on-exec.";
#elif !__GLIBC_PREREQ(2, 34)
  GTEST_SKIP() << "This glibc has no close-from spawn action; hosts must use close-on-exec.";
#endif
#endif
  int const input = open("/dev/null", O_RDONLY);
  ASSERT_GE(input, 0);
  MOCHI_DEFER(close(input));
  int const descriptor = fcntl(input, F_DUPFD, 3);
  ASSERT_GE(descriptor, 3);
  MOCHI_DEFER(close(descriptor));
  auto options = MakeRunOptions("fd-closed", {std::to_string(descriptor)});
  EXPECT_EQ(0, RunHelper(options));
}

TEST(ChildProcess, DestroyingObservedExitReapsLeader) {
  pid_t leader = 0;
  {
    auto child = SpawnChildProcess(MakeRunOptions("exit", {"0"}), test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    leader = static_cast<pid_t>(child->GetProcessId());
    ASSERT_GT(leader, 0);
    ASSERT_EQ(0, child->WaitForExit(kChildTimeoutSec));
  }
  int status = 0;
  auto const result = waitpid(leader, &status, WNOHANG);
  auto const savedErrno = errno;
  EXPECT_EQ(-1, result);
  EXPECT_EQ(ECHILD, savedErrno);
}

TEST(ChildProcess, ObservedExitKeepsDescendantsUntilCleanup) {
  test::ChildInput input;
  ASSERT_TRUE(input.IsOpen());
  for (bool escapes : {false, true}) {
    SCOPED_TRACE(escapes);
    Guarded<Output> output;
    auto options = MakeRunOptions(escapes ? "escaped-writer" : "descendant");
    options.outputCallback = Capture(output);
    auto child = SpawnChildProcess(options, test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    ASSERT_EQ(0, child->WaitForExit(kChildTimeoutSec));
    auto const leader = static_cast<pid_t>(child->GetProcessId());
    pid_t descendant = 0;
    ASSERT_TRUE(WaitForPid(output, descendant));
    auto running = [&] {
#if MOCHI_PLATFORM_LINUX
      std::ifstream stat{"/proc/" + std::to_string(descendant) + "/stat"};
      std::string text;
      std::getline(stat, text);
      auto const position = text.rfind(") ");
      return position != std::string::npos && text[position + 2] != 'Z';
#else
      return kill(descendant, 0) == 0;
#endif
    };
    EXPECT_FALSE(child->IsRunning());
    EXPECT_EQ(0, child->WaitForExit(0));
    EXPECT_TRUE(running());
    siginfo_t exited{};
    ASSERT_EQ(0, waitid(P_PID, static_cast<id_t>(leader), &exited, WEXITED | WNOHANG | WNOWAIT));
    EXPECT_EQ(leader, exited.si_pid);
    child->Kill();
    auto const result =
        waitid(P_PID, static_cast<id_t>(leader), &exited, WEXITED | WNOHANG | WNOWAIT);
    auto const savedErrno = errno;
    EXPECT_EQ(-1, result);
    EXPECT_EQ(ECHILD, savedErrno);
    EXPECT_EQ(0, child->WaitForExit(0));
    if (escapes) {
      EXPECT_TRUE(running());
    } else {
      EXPECT_TRUE(test::WaitUntil([&] { return !running(); }, kChildTimeoutSec, false));
    }
    child.reset();
  }
}
#endif

TEST(ChildProcess, OutputCallbackCapturesBothStreams) {
  auto const lines = RunCaptured(MakeRunOptions("streams"));
  EXPECT_EQ((DynamicArray<std::string>{"out-line\n"}), lines.out);
  EXPECT_EQ((DynamicArray<std::string>{"err-line\n"}), lines.err);
}

TEST(ChildProcess, OutputCallbackFlushesPartialFinalLine) {
  auto const lines = RunCaptured(MakeRunOptions("partial"));
  EXPECT_EQ((DynamicArray<std::string>{"no-newline"}), lines.out);
  EXPECT_TRUE(lines.err.empty());
}

TEST(ChildProcess, CapturedChildCanBeInterruptedWhileRunning) {
  test::ChildInput input;
  ASSERT_TRUE(input.IsOpen());
  Guarded<Output> output;
  auto options = MakeRunOptions("hold");
#if !MOCHI_PLATFORM_WINDOWS
  options.arguments.push_back("join-parent-group");
#endif
  options.outputCallback = Capture(output);
  auto child = SpawnChildProcess(options, test::ExpectOK{});
  ASSERT_NE(nullptr, child);
  int64_t pid = 0;
  ASSERT_TRUE(WaitForPid(output, pid));
  EXPECT_EQ(child->GetProcessId(), pid);
  ASSERT_TRUE(child->IsRunning());
  child->Terminate();
  EXPECT_TRUE(child->WaitForExit(kChildTimeoutSec).has_value());
}

TEST(ChildProcess, ArgumentBytesReachNativeChild) {
  DynamicArray<std::string> const arguments = {
      "",
      "two words",
      "a\"b",
      "a\\\"b",
      R"(a\\"b)",
      R"(a\\\"b)",
      "ordinary\\path",
      "trailing\\",
      "trailing two\\\\",
      "[]",
      "last"};
  auto dir = CreateTempDirectory("process_test", test::ExpectOK{});
  auto helper = dir.Path() / std::filesystem::path{u8"helper with spaces \u00e9"};
  helper += HelperPath().extension();
  PlaceHelper(helper);
  auto options = MakeRunOptions("args", arguments);
  options.executable = helper;
  auto const lines = RunCaptured(std::move(options));
  ASSERT_EQ(arguments.size(), lines.out.size());
  for (int i = 0; i < isize(arguments); ++i) {
    EXPECT_EQ(arguments[i] + '\n', lines.out[i]);
  }
  EXPECT_TRUE(lines.err.empty());
}

#if MOCHI_PLATFORM_WINDOWS
TEST(ChildProcess, NativeWideDirectoriesAndEnvironment) {
  auto const originalDirectory = std::filesystem::current_path();
  auto const helper = std::filesystem::absolute(HelperPath());
  auto dir = CreateTempDirectory("process_wide_test", test::ExpectOK{});
  auto const parentDirectory = dir.Path() / L"parent 世界";
  auto const childDirectory = dir.Path() / L"child 世界";
  for (auto const& path : {parentDirectory, childDirectory}) {
    ASSERT_TRUE(std::filesystem::create_directory(path));
    std::ofstream marker{path / "marker.txt"};
    ASSERT_TRUE(marker.good());
    marker << (path == parentDirectory ? "parent" : "child");
  }
  std::filesystem::copy_file(helper, parentDirectory / "helper.exe");
  std::filesystem::current_path(parentDirectory);
  MOCHI_DEFER(std::filesystem::current_path(originalDirectory));
  for (bool separateDirectory : {false, true}) {
    SCOPED_TRACE(separateDirectory);
    auto options = MakeRunOptions("wide-state", {separateDirectory ? "child" : "parent"});
    options.executable = ".\\helper.exe";
    options.environment["MOCHI_PROCESS_WIDE_VAR"] = "directory \xe4\xb8\x96\xe7\x95\x8c";
    if (separateDirectory) {
      options.workingDirectory = childDirectory;
    }
    EXPECT_EQ(0, RunHelper(options));
  }
  ChildProcessOptions missingDirectory;
  missingDirectory.executable = ".\\helper.exe";
  missingDirectory.workingDirectory = dir.Path() / L"missing 世界";
  ChildProcessOptions missingExecutable;
  missingExecutable.executable = L"missing.\u4e16\u754c"; // "World" in Chinese.
  for (auto const& options : {missingDirectory, missingExecutable}) {
    Error error;
    EXPECT_NO_THROW(EXPECT_EQ(nullptr, SpawnChildProcess(options, error)));
    EXPECT_FALSE(error.IsOK());
  }
}

TEST(ChildProcess, PreserveDescendantsOnExit) {
  auto directory = CreateTempDirectory("process_test", test::ExpectOK{});
  auto const nested = directory.Path() / L"folder 世界";
  ASSERT_TRUE(std::filesystem::create_directory(nested));
  auto const helper = nested / "helper.exe";
  std::filesystem::copy_file(HelperPath(), helper);
  struct Case {
    bool preserve;
    std::optional<int> exitCode; // No exit code means cancel while the child is running.
    bool survives;
  };
  for (auto const& [preserve, exitCode, survives] :
       {Case{false, 0, false}, Case{true, 0, true}, Case{true, 17, true}, Case{true, {}, false}}) {
    SCOPED_TRACE(::testing::Message() << preserve << ", " << exitCode.value_or(-1));
    test::ChildInput input;
    ASSERT_TRUE(input.IsOpen());
    Guarded<Output> output;
    auto options = MakeRunOptions("descendant", {exitCode ? std::to_string(*exitCode) : "hold"});
    options.executable = helper;
    if (preserve) {
      options.preserveDescendantsOnExit = true;
    }
    options.outputCallback = Capture(output);
    auto child = SpawnChildProcess(options, test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    ASSERT_EQ(exitCode, child->WaitForExit(exitCode ? kChildTimeoutSec : 0));
    DWORD pid = 0;
    ASSERT_TRUE(WaitForPid(output, pid));
    HANDLE const descendant =
        OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    ASSERT_NE(nullptr, descendant);
    MOCHI_DEFER(CloseHandle(descendant));
    ASSERT_EQ(WAIT_TIMEOUT, WaitForSingleObject(descendant, 0));
    child.reset();
    if (survives) {
      // Only a descendant that reads this byte after teardown can return it as its exit code.
      input.Write("K");
    }
    ASSERT_EQ(WAIT_OBJECT_0, WaitForSingleObject(descendant, kChildTimeoutSec * 1000));
    DWORD code = 0;
    ASSERT_TRUE(GetExitCodeProcess(descendant, &code));
    EXPECT_EQ(survives, code == 'K');
  }
}

TEST(ChildProcess, CaptureLaunchFailureDoesNotLeakHandles) {
  auto dir = CreateTempDirectory("process_test", test::ExpectOK{});
  auto const invalidExe = dir.Path() / "invalid.exe";
  std::ofstream{invalidExe} << "not an executable";
  auto options = MakeRunOptions("partial");
  options.executable = invalidExe;
  options.outputCallback = [](ChildOutputStream, std::string) {};
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));
  DWORD before = 0;
  ASSERT_TRUE(GetProcessHandleCount(GetCurrentProcess(), &before));
  for (int i = 0; i < 20; ++i) {
    EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));
  }
  DWORD after = 0;
  ASSERT_TRUE(GetProcessHandleCount(GetCurrentProcess(), &after));
  EXPECT_EQ(before, after);
}
#endif

TEST(ChildProcess, PollReportsRunningUntilKilled) {
  test::ChildInput input;
  ASSERT_TRUE(input.IsOpen());
  auto child = SpawnChildProcess(MakeRunOptions("hold"), test::ExpectOK{});
  ASSERT_NE(nullptr, child);
  EXPECT_TRUE(child->IsRunning());
  EXPECT_FALSE(child->WaitForExit(0).has_value());
  EXPECT_TRUE(child->IsRunning());
  child->Kill();
  EXPECT_FALSE(child->IsRunning());
}

#if !MOCHI_PLATFORM_WINDOWS
TEST(ChildProcess, OnlyTerminalStopsEndTheChild) {
  test::ChildInput input;
  ASSERT_TRUE(input.IsOpen());
  for (int signal : {SIGSTOP, SIGTTIN, SIGTTOU}) {
    SCOPED_TRACE(signal);
    auto child = SpawnChildProcess(MakeRunOptions("hold"), test::ExpectOK{});
    ASSERT_NE(nullptr, child);
    auto const leader = static_cast<pid_t>(child->GetProcessId());
    ASSERT_GT(leader, 0);
    ASSERT_EQ(0, kill(leader, signal));
    if (signal == SIGSTOP) {
      siginfo_t stopped{};
      ASSERT_TRUE(
          test::WaitUntil(
              [&] {
                return waitid(
                           P_PID,
                           static_cast<id_t>(leader),
                           &stopped,
                           WSTOPPED | WEXITED | WNOHANG | WNOWAIT) == 0 &&
                    stopped.si_pid != 0;
              },
              kChildTimeoutSec));
      ASSERT_EQ(CLD_STOPPED, stopped.si_code);
      EXPECT_TRUE(child->IsRunning());
      child->Kill();
    } else {
      ASSERT_EQ(128 + signal, child->WaitForExit(kChildTimeoutSec));
      EXPECT_EQ(128 + signal, child->WaitForExit());
    }
    EXPECT_FALSE(child->IsRunning());
  }
}
#endif

TEST(ChildProcess, PathDoesNotLocateExecutable) {
  auto dir = CreateTempDirectory("process_test", test::ExpectOK{});
  auto tool = dir.Path() / "path-test";
  tool += HelperPath().extension();
  PlaceHelper(tool);
  auto options = MakeRunOptions("exit", {"7"});
  options.executable = tool.filename();
  auto const path = dir.Path().u8string();
  auto& searchPath = options.environment["PATH"];
#if MOCHI_PLATFORM_WINDOWS
  searchPath.insert(0, ";");
#endif
  searchPath.insert(searchPath.begin(), path.begin(), path.end());
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));
  options.executable = tool;
  EXPECT_EQ(7, RunHelper(options));
}

TEST(ChildProcess, RelativeExecutableAnchorsToParentDirectory) {
  if constexpr (!kSupportsChildWorkingDirectory) {
    GTEST_SKIP() << "This libc cannot set a child working directory during launch.";
  }
  auto dir = CreateTempDirectory("process_test", test::ExpectOK{});
  auto options = MakeRunOptions("exit", {"7"});
  options.workingDirectory = std::filesystem::absolute(dir.Path());
  auto const originalDirectory = std::filesystem::current_path();
  auto const helper = std::filesystem::absolute(HelperPath());
  MOCHI_DEFER(std::filesystem::current_path(originalDirectory));
  std::filesystem::current_path(helper.parent_path());
  options.executable = std::filesystem::path{"."} / helper.filename();
  EXPECT_EQ(7, RunHelper(options));
}

TEST(ChildProcess, EnvironmentOverrideReachesChild) {
  auto options = MakeRunOptions("environment");
  options.environment["MOCHI_PROCESS_TEST_VAR"] = "banana";
  EXPECT_EQ(0, RunHelper(options));
}

TEST(ChildProcess, WorkingDirectoryIsHonored) {
  if constexpr (!kSupportsChildWorkingDirectory) {
    GTEST_SKIP() << "This libc cannot set a child working directory during launch.";
  }
  auto dir = CreateTempDirectory("process_test", test::ExpectOK{});
  std::ofstream{dir.Path() / "marker.txt"} << "marker";
  auto options = MakeRunOptions("directory");
  options.workingDirectory = dir.Path();
  EXPECT_EQ(0, RunHelper(options));
}

TEST(ChildProcess, ConcurrentLaunchesDoNotShareCaptureWriters) {
  test::ChildInput input;
  ASSERT_TRUE(input.IsOpen());
  for (bool captureOther : {false, true}) {
    auto sleeperOptions = MakeRunOptions("hold");
    if (captureOther) {
      sleeperOptions.outputCallback = [](ChildOutputStream, std::string) {};
    } else if (sleeperOptions.outputCallback) {
      continue; // Headless Windows always captures.
    }
    for (int iteration = 0; iteration < 8; ++iteration) {
      Guarded<Output> output;
      auto fastOptions = MakeRunOptions("streams-partial");
      fastOptions.outputCallback = Capture(output);
      std::barrier start{2};
      auto launch = std::async(std::launch::async, [&] {
        start.arrive_and_wait();
        return SpawnChildProcess(sleeperOptions, test::ExpectOK{});
      });
      start.arrive_and_wait();
      auto fast = SpawnChildProcess(fastOptions, test::ExpectOK{});
      auto sleeper = launch.get();
      ASSERT_NE(nullptr, fast);
      ASSERT_NE(nullptr, sleeper);
      ASSERT_EQ(0, fast->WaitForExit(kChildTimeoutSec));
      // Partial lines are delivered only at EOF. A leaked writer would delay EOF until
      // the sleeper exits.
      ASSERT_TRUE(
          test::WaitUntil(
              [&] {
                auto const captured = output.Load();
                return !captured.out.empty() && !captured.err.empty();
              },
              kChildTimeoutSec));
      fast.reset();
      EXPECT_TRUE(sleeper->IsRunning());
      auto const lines = output.Load();
      EXPECT_EQ((DynamicArray<std::string>{"out-partial"}), lines.out);
      EXPECT_EQ((DynamicArray<std::string>{"err-partial"}), lines.err);
    }
  }
}

TEST(ChildProcess, OutputReaderStartupFailureSetsError) {
  test::ChildInput input;
  ASSERT_TRUE(input.IsOpen());
  struct FailSecondCopy {
    int& copies;

    explicit FailSecondCopy(int& count) : copies(count) {}
    FailSecondCopy(FailSecondCopy&&) = default;
    FailSecondCopy(FailSecondCopy const& other) : copies(other.copies) {
      if (++copies == 2) {
        throw std::runtime_error("second reader failed");
      }
    }
    MOCHI_DECLARE_NO_ASSIGN(FailSecondCopy);
    void operator()(ChildOutputStream, std::string) const {}
  };
  int copies = 0;
  auto options = MakeRunOptions("hold");
  options.outputCallback = FailSecondCopy{copies};
  EXPECT_EQ(nullptr, SpawnChildProcess(options, test::ExpectNotOK{}));
  EXPECT_EQ(2, copies);
}

TEST(RunSession, BuckBuildsWithTheRunConfigurationAndStopsOnFailure) {
  DynamicArray<DynamicArray<std::string>> spawned;
  int released = 0;
  dbg::DebugClient client;
  dbg::RunSession::Options options;
  options.runArgs = {"/bin/buck2", "run", "@mode/opt", "--chdir", "dir", "//x:y", "--", "arg"};
  options.labelPrefix = "test";
  options.spawn = [&](ChildProcessOptions const& build, Error& error) {
#if MOCHI_PLATFORM_WINDOWS
    EXPECT_TRUE(build.preserveDescendantsOnExit);
#endif
    spawned.push_back(build.arguments);
    return SpawnChildProcess(MakeRunOptions("exit", {"17"}), error);
  };
  options.release = [&](ChildProcess&) { ++released; };
  dbg::RunSession session(client, std::move(options));
  using State = dbg::RunSession::State;
  ASSERT_TRUE(test::WaitUntil([&] { return session.Poll() != State::Building; }));
  EXPECT_EQ(State::Failed, session.Poll());
  EXPECT_NE(std::string::npos, session.GetError().find("Build failed with exit code 17"));
  DynamicArray<DynamicArray<std::string>> const expected = {
      {"--client-metadata", "id=mdb", "build", "--no-interactive-console", "@mode/opt", "//x:y"}};
  EXPECT_EQ(expected, spawned);
  EXPECT_EQ(1, released);
}

TEST(RunSession, CancellingDuringDiscoveryStopsOwnedTarget) {
  test::ChildInput input;
  ASSERT_TRUE(input.IsOpen());
  Guarded<Output> output;
  int64_t releasedPid = 0;
  dbg::DebugClient client;
  dbg::RunSession::Options options;
  options.runArgs = {"./target"};
  options.labelPrefix = "test";
  options.spawn = [&](ChildProcessOptions const&, Error& error) {
    auto helper = MakeRunOptions("hold");
    helper.outputCallback = Capture(output);
    return SpawnChildProcess(helper, error);
  };
  options.release = [&](ChildProcess& child) { releasedPid = child.GetProcessId(); };
  std::optional<dbg::RunSession> session(std::in_place, client, std::move(options));
  ASSERT_EQ(dbg::RunSession::State::Discovering, session->GetState()) << session->GetError();
  int64_t pid = 0;
  ASSERT_TRUE(WaitForPid(output, pid));
  ASSERT_FALSE(session->WaitForExit(0).has_value());
#if MOCHI_PLATFORM_WINDOWS
  HANDLE const process = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
  ASSERT_NE(nullptr, process);
  MOCHI_DEFER(CloseHandle(process));
#endif

  // Cancel before the first Poll sends a UDP probe. The input pipe stays open throughout.
  session.reset();
  EXPECT_EQ(pid, releasedPid);
#if MOCHI_PLATFORM_WINDOWS
  EXPECT_EQ(WAIT_OBJECT_0, WaitForSingleObject(process, 0));
#else
  auto const result = waitpid(static_cast<pid_t>(pid), nullptr, WNOHANG);
  auto const savedErrno = errno;
  EXPECT_EQ(-1, result);
  EXPECT_EQ(ECHILD, savedErrno);
#endif
}

TEST(RunSession, BuckCommandsMustRunTheTarget) {
  EXPECT_FALSE(dbg::IsBuckExecutable("tools/buck.py"));
  int spawned = 0;
  dbg::DebugClient client;
  dbg::RunSession::Options options;
  options.runArgs = {"/bin/buck2", "build", "//x:y"};
  options.spawn = [&](ChildProcessOptions const&, Error& error) {
    ++spawned;
    return SpawnChildProcess(MakeRunOptions("exit", {"0"}), error);
  };
  dbg::RunSession session(client, std::move(options));
  EXPECT_EQ(dbg::RunSession::State::Failed, session.GetState());
  EXPECT_TRUE(session.GetError().starts_with("Only buck run")) << session.GetError();
  EXPECT_EQ(0, spawned);
}

#endif // Desktop child-process tests

TEST(ChildProcess, EmptyExecutableSetsError) {
  mochi::ChildProcessOptions options;
  EXPECT_EQ(nullptr, mochi::SpawnChildProcess(options, mochi::test::ExpectNotOK{}));
}
