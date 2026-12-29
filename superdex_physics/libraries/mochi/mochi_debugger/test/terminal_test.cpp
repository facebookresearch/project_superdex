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

#include <mochi_debugger/lib/terminal.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#if MOCHI_PLATFORM_MACOS
#include <TargetConditionals.h>
#endif

// The POSIX terminal tests need a PTY and termios. Limit them to desktop Linux and macOS,
// then check PTY availability in the fixture. MOCHI_PLATFORM_MACOS also matches iOS.
#if MOCHI_PLATFORM_LINUX || (defined(TARGET_OS_OSX) && TARGET_OS_OSX)
#define MOCHI_TERMINAL_TEST_POSIX_DESKTOP 1
#else
#define MOCHI_TERMINAL_TEST_POSIX_DESKTOP 0
#endif

#if MOCHI_PLATFORM_WINDOWS
#include <Windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#if MOCHI_TERMINAL_TEST_POSIX_DESKTOP
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <termios.h>
#include <cerrno>
#endif

using namespace mochi;
using namespace mochi::dbg;

namespace {

using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

} // namespace

static std::string ReadOutput(FILE* file) {
  std::fflush(file);
  std::rewind(file);
  std::string text;
  char buffer[4096];
  while (auto const count = std::fread(buffer, 1, sizeof(buffer), file)) {
    text.append(buffer, count);
  }
  return text;
}

#if MOCHI_TERMINAL_TEST_POSIX_DESKTOP
namespace {

class TerminalPty : public ::testing::Test {
 protected:
  void SetUp() override {
    _master = posix_openpt(O_RDWR | O_NOCTTY);
    if (_master < 0) {
      int const error = errno;
      if (error == EPERM || error == EACCES || error == ENOENT || error == ENODEV ||
          error == ENOSYS) {
        GTEST_SKIP() << "Pseudo-terminals are unavailable: " << std::strerror(error);
      }
      FAIL() << "posix_openpt failed: " << std::strerror(error);
    }
    int const flags = fcntl(_master, F_GETFL);
    ASSERT_GE(flags, 0);
    ASSERT_EQ(0, fcntl(_master, F_SETFL, flags | O_NONBLOCK));
    ASSERT_EQ(0, grantpt(_master));
    ASSERT_EQ(0, unlockpt(_master));
    char const* const name = ptsname(_master);
    ASSERT_NE(nullptr, name);
    int const slave = open(name, O_RDWR | O_NOCTTY);
    ASSERT_GE(slave, 0) << std::strerror(errno);
    _input.reset(fdopen(slave, "rb"));
    if (!_input) {
      close(slave);
      FAIL() << "fdopen failed for the PTY slave";
    }
    _output.reset(std::tmpfile());
    ASSERT_NE(nullptr, _output);
  }

  void TearDown() override {
    if (_master >= 0) {
      close(_master);
    }
  }

  std::string ReadPty(std::string_view text, bool expectLine = true, bool plain = true) {
    if (_master < 0 || tcflush(fileno(_input.get()), TCIFLUSH) != 0) {
      ADD_FAILURE() << "Could not reset PTY input";
      return {};
    }
    Terminal terminal(plain, _input.get(), _output.get());
    std::promise<void> finished;
    auto done = finished.get_future();
    std::thread writer([&] {
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      size_t offset = 0;
      while (offset < text.size() && std::chrono::steady_clock::now() < deadline) {
        ssize_t const n = write(_master, text.data() + offset, text.size() - offset);
        if (n > 0) {
          offset += static_cast<size_t>(n);
        } else if (errno != EAGAIN && errno != EINTR) {
          break;
        } else {
          pollfd fd{.fd = _master, .events = POLLOUT, .revents = 0};
          (void)poll(&fd, 1, 20);
        }
      }
      if (done.wait_until(deadline) != std::future_status::ready) {
        ADD_FAILURE() << "Timed out reading PTY input";
        close(std::exchange(_master, -1));
      }
    });
    MOCHI_DEFER({
      finished.set_value();
      writer.join();
    });
    std::string result;
    EXPECT_EQ(expectLine, terminal.ReadLine(result));
    return result;
  }

  void ExpectRestoredSettings(termios const& before) {
    termios after{};
    ASSERT_EQ(0, tcgetattr(fileno(_input.get()), &after));
    EXPECT_EQ(before.c_iflag, after.c_iflag);
    EXPECT_EQ(before.c_oflag, after.c_oflag);
    EXPECT_EQ(before.c_cflag, after.c_cflag);
#if MOCHI_PLATFORM_MACOS
    // PENDIN tracks pending input retyping on Darwin.
    EXPECT_EQ(before.c_lflag & ~PENDIN, after.c_lflag & ~PENDIN);
#else
    EXPECT_EQ(before.c_lflag, after.c_lflag);
#endif
    EXPECT_EQ(cfgetispeed(&before), cfgetispeed(&after));
    EXPECT_EQ(cfgetospeed(&before), cfgetospeed(&after));
    EXPECT_EQ(0, std::memcmp(before.c_cc, after.c_cc, sizeof(before.c_cc)));
  }

  int _master = -1;
  File _input{nullptr, std::fclose};
  File _output{nullptr, std::fclose};
};

TEST_F(TerminalPty, RepeatedTerminalsRestoreDefaultSignalHandler) {
  struct sigaction action{}, previous{};
  action.sa_handler = SIG_DFL;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(0, sigaction(SIGINT, &action, &previous));
  MOCHI_DEFER(sigaction(SIGINT, &previous, nullptr));

  for (bool plain : {false, true}) {
    {
      Terminal terminal(plain, _input.get(), _output.get());
    }
    struct sigaction actual{};
    ASSERT_EQ(0, sigaction(SIGINT, nullptr, &actual));
    EXPECT_EQ(SIG_DFL, actual.sa_handler);
  }
}

TEST_F(TerminalPty, PreservesCustomSignalHandlers) {
  int const signals[] = {SIGINT, SIGTERM};
  struct sigaction actions[2]{}, previous[2]{}, expected[2]{};
  actions[0].sa_handler = +[](int) {};
  actions[0].sa_flags = SA_RESTART;
  actions[1].sa_sigaction = +[](int, siginfo_t*, void*) {};
  actions[1].sa_flags = SA_RESTART | SA_SIGINFO;
  int installed = 0;
  MOCHI_DEFER(
      for (int i = 0; i < installed; ++i) { sigaction(signals[i], &previous[i], nullptr); });
  for (int i = 0; i < 2; ++i) {
    sigemptyset(&actions[i].sa_mask);
    sigaddset(&actions[i].sa_mask, SIGUSR1);
    ASSERT_EQ(0, sigaction(signals[i], &actions[i], &previous[i]));
    ++installed;
    ASSERT_EQ(0, sigaction(signals[i], nullptr, &expected[i]));
  }
  auto const checkHandlers = [&] {
    for (int i = 0; i < 2; ++i) {
      struct sigaction actual{};
      ASSERT_EQ(0, sigaction(signals[i], nullptr, &actual));
      ASSERT_EQ(expected[i].sa_flags & SA_SIGINFO, actual.sa_flags & SA_SIGINFO);
      EXPECT_EQ(expected[i].sa_flags, actual.sa_flags);
      if ((actual.sa_flags & SA_SIGINFO) != 0) {
        EXPECT_EQ(expected[i].sa_sigaction, actual.sa_sigaction);
      } else {
        EXPECT_EQ(expected[i].sa_handler, actual.sa_handler);
      }
      for (int signal : {SIGUSR1, SIGINT, SIGTERM}) {
        EXPECT_EQ(sigismember(&expected[i].sa_mask, signal), sigismember(&actual.sa_mask, signal));
      }
    }
  };
  for (bool plain : {false, true}) {
    {
      Terminal terminal(plain, _input.get(), _output.get());
      checkHandlers();
    }
    checkHandlers();
  }
}

TEST_F(TerminalPty, RestoresTerminalSettings) {
  int const inputFd = fileno(_input.get());
  termios before{};
  ASSERT_EQ(0, tcgetattr(inputFd, &before));
  for (bool plain : {false, true}) {
    SCOPED_TRACE(plain);
    {
      Terminal terminal(plain, _input.get(), _output.get());
      termios during{};
      ASSERT_EQ(0, tcgetattr(inputFd, &during));
      EXPECT_EQ(0, during.c_lflag & (ICANON | ECHO));
      EXPECT_EQ(before.c_lflag & ISIG, during.c_lflag & ISIG);
      EXPECT_EQ(1, during.c_cc[VMIN]);
      EXPECT_EQ(0, during.c_cc[VTIME]);
    }
    ExpectRestoredSettings(before);
  }
}

// The parent needs to survive the signal to verify the child's exit status and terminal settings.
TEST_F(TerminalPty, SignalExitRestoresSettingsWithUnavailableOutput) {
  struct Case {
    char const* name = "";
    int signal = 0;
    bool plain = false;
    bool closedOutput = false;
  };
  Case const cases[] = {
      {.name = "Ctrl+C with a full output pipe",
       .signal = SIGINT,
       .plain = false,
       .closedOutput = false},
      {.name = "SIGTERM with a closed output pipe",
       .signal = SIGTERM,
       .plain = true,
       .closedOutput = true},
  };
  int const inputFd = fileno(_input.get());
  termios before{};
  ASSERT_EQ(0, tcgetattr(inputFd, &before));
  for (auto const& test : cases) {
    SCOPED_TRACE(test.name);
    int outputPipe[2];
    ASSERT_EQ(0, pipe(outputPipe));
    MOCHI_DEFER(for (int fd : outputPipe) {
      if (fd >= 0) {
        close(fd);
      }
    });
    File output{fdopen(outputPipe[1], "wb"), std::fclose};
    ASSERT_NE(nullptr, output);
    outputPipe[1] = -1;
    int const outputFd = fileno(output.get());
    if (test.closedOutput) {
      close(std::exchange(outputPipe[0], -1));
    } else {
      int const flags = fcntl(outputFd, F_GETFL);
      ASSERT_GE(flags, 0);
      ASSERT_EQ(0, fcntl(outputFd, F_SETFL, flags | O_NONBLOCK));
      char buffer[4096]{};
      for (size_t count : {sizeof(buffer), size_t{1}}) {
        ssize_t written = -1;
        do {
          written = write(outputFd, buffer, count);
        } while (written >= 0 || errno == EINTR);
        ASSERT_EQ(EAGAIN, errno);
      }
      ASSERT_EQ(0, fcntl(outputFd, F_SETFL, flags));
    }

    int lifetimePipe[2];
    ASSERT_EQ(0, pipe(lifetimePipe));
    MOCHI_DEFER(for (int fd : lifetimePipe) {
      if (fd >= 0) {
        close(fd);
      }
    });
    pid_t child = fork();
    if (child < 0) {
      int const error = errno;
      if (error == EPERM || error == EACCES || error == ENOSYS) {
        GTEST_SKIP() << "Child processes are unavailable: " << std::strerror(error);
      }
      FAIL() << "fork failed: " << std::strerror(error);
    }
    if (child == 0) {
      close(lifetimePipe[0]);
      struct sigaction action{};
      action.sa_handler = SIG_DFL;
      sigemptyset(&action.sa_mask);
      if (sigaction(test.signal, &action, nullptr) != 0 ||
          sigaction(SIGPIPE, &action, nullptr) != 0) {
        _exit(1);
      }
      sigset_t unblocked;
      sigemptyset(&unblocked);
      sigaddset(&unblocked, test.signal);
      sigaddset(&unblocked, SIGPIPE);
      if (sigprocmask(SIG_UNBLOCK, &unblocked, nullptr) != 0) {
        _exit(1);
      }
      Terminal terminal(test.plain, _input.get(), output.get());
      termios during{};
      if (tcgetattr(inputFd, &during) != 0 || (during.c_lflag & (ICANON | ECHO)) != 0) {
        _exit(1);
      }
      raise(test.signal);
      _exit(1);
    }
    MOCHI_DEFER({
      if (child > 0) {
        kill(child, SIGKILL);
        while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
        }
      }
    });
    close(std::exchange(lifetimePipe[1], -1));
    pollfd lifetime{.fd = lifetimePipe[0], .events = POLLIN, .revents = 0};
    ASSERT_GT(poll(&lifetime, 1, 5000), 0) << "Child did not terminate after the signal";
    int status = 0;
    pid_t waited = -1;
    do {
      waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    ASSERT_EQ(child, waited);
    child = -1;
    ASSERT_TRUE(WIFSIGNALED(status));
    EXPECT_EQ(test.signal, WTERMSIG(status));
    ExpectRestoredSettings(before);
  }
}
} // namespace
#endif

// Redirected input only needs a pipe, so this test also runs without a terminal device.
TEST(Terminal, PipeInputEchoPromptUtf8AndEof) {
  int fds[2];
#if MOCHI_PLATFORM_WINDOWS
  ASSERT_EQ(0, _pipe(fds, 4096, _O_BINARY));
  File input{_fdopen(fds[0], "rb"), std::fclose};
  File writer{_fdopen(fds[1], "wb"), std::fclose};
#else
  ASSERT_EQ(0, pipe(fds));
  File input{fdopen(fds[0], "rb"), std::fclose};
  File writer{fdopen(fds[1], "wb"), std::fclose};
#endif
  File output{std::tmpfile(), std::fclose};
  ASSERT_NE(nullptr, input);
  ASSERT_NE(nullptr, writer);
  ASSERT_NE(nullptr, output);
  // "Hello world" with an accented e and the Chinese characters for "world".
  std::fputs("héllo 世界\r\npartial", writer.get());
  writer.reset();
  {
    Terminal terminal(false, input.get(), output.get());
    terminal.SetPrompt("p");
    EXPECT_EQ(0, terminal.GetColumnCount());
    std::string line;
    ASSERT_TRUE(terminal.ReadLine(line));
    EXPECT_EQ("héllo 世界", line);
    ASSERT_TRUE(terminal.ReadLine(line));
    EXPECT_EQ("partial", line);
    EXPECT_FALSE(terminal.ReadLine(line));
    terminal.Print(std::string(20000, 'x'), MakeColor(0xFF0000FF));
  }
  EXPECT_EQ("p> héllo 世界\np> partial\np> \n" + std::string(20000, 'x'), ReadOutput(output.get()));
}

TEST(Terminal, LongRedirectedInputIsComplete) {
  File input{std::tmpfile(), std::fclose};
  File output{std::tmpfile(), std::fclose};
  ASSERT_NE(nullptr, input);
  ASSERT_NE(nullptr, output);
  // The UTF-8 suffix means "world".
  std::string const command = std::string(16000, 'a') + "世界";
  ASSERT_EQ(command.size(), std::fwrite(command.data(), 1, command.size(), input.get()));
  std::rewind(input.get());
  Terminal terminal(false, input.get(), output.get());
  std::string line;
  ASSERT_TRUE(terminal.ReadLine(line));
  EXPECT_EQ(command, line);
  EXPECT_FALSE(terminal.ReadLine(line));
}

// A PTY lets the editing tests exercise raw input and send individual keystrokes.
#if MOCHI_TERMINAL_TEST_POSIX_DESKTOP
TEST_F(TerminalPty, PlainPtyKeepsLongUtf8Lines) {
  // End each line with the mixed-script greeting "hello world".
  for (size_t count : {4094, 4095, 4096, 16384}) {
    std::string const expected = std::string(count, 'x') + "héllo 世界";
    std::string const actual = ReadPty(expected + "\n");
    EXPECT_EQ(expected.size(), actual.size());
    EXPECT_TRUE(expected == actual);
  }
  EXPECT_EQ(std::string::npos, ReadOutput(_output.get()).find('\x1b'));
}

TEST_F(TerminalPty, PlainPtyBackspaceAndCtrlD) {
  // Backspace erases the accented e as one character.
  EXPECT_EQ(
      "abc",
      ReadPty(
          "aé\x7f"
          "b\x04"
          "c\n"));
  EXPECT_EQ("", ReadPty("\x04", false));
  EXPECT_EQ(
      "cd /scenes",
      ReadPty(
          "ls\x15"
          "cd /scenes\n"));
  // "scènes" is French for "scenes".
  EXPECT_EQ(
      "cd /actors",
      ReadPty(
          "cd /scènes \x17"
          "/actors\n"));
  EXPECT_EQ("ls", ReadPty("ls\x01\x02\x05\x06\x1b[A\x1b[3~\n"));
  EXPECT_EQ("help\tfoo", ReadPty("help\tfoo\n"));
}

TEST_F(TerminalPty, InteractivePtyEditingStillWorks) {
  // Backspace erases the accented e as one character in interactive mode too.
  EXPECT_EQ(
      "ab",
      ReadPty(
          "aé\x7f"
          "b\n",
          true,
          false));
  EXPECT_EQ("ac", ReadPty("abc\x01\x06\x04\n", true, false));
  EXPECT_EQ("", ReadPty("\x04", false, false));
}

TEST_F(TerminalPty, InteractivePtyErasesBeforeCursor) {
  struct Case {
    char const* keys = "";
    char const* expected = "";
  };
  Case const cases[] = {
      {.keys = "\x15\x17\n", .expected = ""},
      {.keys = "discard\x15"
               "keep\n",
       .expected = "keep"},
      {.keys = "discard keep\x02\x02\x02\x02\x15"
               "new \n",
       .expected = "new keep"},
      {.keys = "keep\x01\x15\x17\n", .expected = "keep"},
      {.keys = "hello world   \x17\n", .expected = "hello "},
      {.keys = "hello world tail\x02\x02\x02\x02\x17"
               "new \n",
       .expected = "hello new tail"},
      {.keys = "hello world\x02\x02\x17"
               "new\n",
       .expected = "hello newld"},
      {.keys = "hello /path/to_file\x17\n", .expected = "hello "},
      {.keys = "   \x17\n", .expected = ""},
      {.keys = "world\x17\n", .expected = ""},
      // Both cases encode an accented e followed by the characters for "world" in UTF-8.
      {.keys = "hello \xC3\xA9\xE4\xB8\x96\xE7\x95\x8C \x17"
               "new\n",
       .expected = "hello new"},
      {.keys = "\xC3\xA9\xE4\xB8\x96\xE7\x95\x8C keep\x02\x02\x02\x02\x15\n", .expected = "keep"},
  };
  for (auto const& test : cases) {
    SCOPED_TRACE(test.keys);
    EXPECT_EQ(test.expected, ReadPty(test.keys, true, false));
  }
}

TEST_F(TerminalPty, EscapeDoesNotConsumeLineBoundaries) {
  for (bool plain : {false, true}) {
    for (std::string const prefix : {"\x1b", "\x1b[1;", "\x1bO"}) {
      EXPECT_EQ("ls", ReadPty("ls" + prefix + "\nnext\n", true, plain));
      EXPECT_EQ("", ReadPty(prefix + "\x04next\n", false, plain));
    }
  }
}

#endif

// These opt-in tests require an exclusive Win32 console supplied by the launcher.
#ifndef MOCHI_TEST_NATIVE_CONSOLE
#define MOCHI_TEST_NATIVE_CONSOLE 0
#endif

#if MOCHI_PLATFORM_WINDOWS && MOCHI_TEST_NATIVE_CONSOLE
namespace {

struct NativeConsole {
  FILE* input = nullptr;
  FILE* output = nullptr;
  HANDLE inputHandle = INVALID_HANDLE_VALUE;
  HANDLE outputHandle = INVALID_HANDLE_VALUE;
};

} // namespace

static void WithNativeConsole(void (*test)(NativeConsole const&)) {
  ASSERT_EQ(nullptr, GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_get_version"));
  DWORD consoleProcesses[2]{};
  if (GetConsoleProcessList(consoleProcesses, 2) != 1 ||
      consoleProcesses[0] != GetCurrentProcessId()) {
    GTEST_SKIP() << "Run this test in a private Windows console.";
  }
  File input{std::fopen("CONIN$", "r+b"), std::fclose};
  ASSERT_NE(nullptr, input);
  HANDLE const in = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(input.get())));
  HANDLE const previousScreen = CreateFileA(
      "CONOUT$",
      GENERIC_READ | GENERIC_WRITE,
      FILE_SHARE_READ | FILE_SHARE_WRITE,
      nullptr,
      OPEN_EXISTING,
      0,
      nullptr);
  ASSERT_NE(INVALID_HANDLE_VALUE, previousScreen);
  MOCHI_DEFER(CloseHandle(previousScreen));
  HANDLE const out = CreateConsoleScreenBuffer(
      GENERIC_READ | GENERIC_WRITE,
      FILE_SHARE_READ | FILE_SHARE_WRITE,
      nullptr,
      CONSOLE_TEXTMODE_BUFFER,
      nullptr);
  ASSERT_NE(INVALID_HANDLE_VALUE, out);
  int const outFd = _open_osfhandle(reinterpret_cast<intptr_t>(out), _O_RDWR | _O_BINARY);
  if (outFd < 0) {
    CloseHandle(out);
    FAIL() << "_open_osfhandle failed";
  }
  File output{_fdopen(outFd, "wb"), std::fclose};
  if (!output) {
    _close(outFd);
    FAIL() << "_fdopen failed for the console screen buffer";
  }
  ASSERT_TRUE(SetConsoleActiveScreenBuffer(out));
  MOCHI_DEFER(SetConsoleActiveScreenBuffer(previousScreen));

  DWORD inputMode = 0, outputMode = 0;
  ASSERT_TRUE(GetConsoleMode(in, &inputMode));
  ASSERT_TRUE(GetConsoleMode(out, &outputMode));
  UINT const inputCodePage = GetConsoleCP();
  UINT const outputCodePage = GetConsoleOutputCP();
  MOCHI_DEFER({
    SetConsoleMode(in, inputMode);
    SetConsoleMode(out, outputMode);
    SetConsoleCP(inputCodePage);
    SetConsoleOutputCP(outputCodePage);
  });
  // Some remote native consoles support only UTF-8.
  if (!SetConsoleCP(437)) {
    ASSERT_EQ(ERROR_NOT_SUPPORTED, GetLastError());
  }
  if (!SetConsoleOutputCP(437)) {
    ASSERT_EQ(ERROR_NOT_SUPPORTED, GetLastError());
  }
  ASSERT_TRUE(SetConsoleMode(in, inputMode & ~ENABLE_VIRTUAL_TERMINAL_INPUT));
  ASSERT_TRUE(SetConsoleMode(
      out, outputMode | ENABLE_VIRTUAL_TERMINAL_PROCESSING | DISABLE_NEWLINE_AUTO_RETURN));
  test({.input = input.get(), .output = output.get(), .inputHandle = in, .outputHandle = out});
}

static void WriteConsoleKeys(HANDLE input, std::wstring_view keys) {
  DynamicArray<INPUT_RECORD> records;
  for (wchar_t ch : keys) {
    INPUT_RECORD record{};
    record.EventType = KEY_EVENT;
    record.Event.KeyEvent.bKeyDown = TRUE;
    record.Event.KeyEvent.wRepeatCount = 1;
    record.Event.KeyEvent.uChar.UnicodeChar = ch;
    record.Event.KeyEvent.wVirtualKeyCode = ch == L'\r' ? VK_RETURN : 0;
    records.push_back(record);
  }
  DWORD written = 0;
  ASSERT_TRUE(
      WriteConsoleInputW(input, records.data(), static_cast<DWORD>(records.size()), &written));
  ASSERT_EQ(records.size(), written);
}

static void ExpectConsoleText(HANDLE output, SHORT row, std::wstring_view expected) {
  CHAR_INFO cells[80]{};
  SMALL_RECT region{0, row, 79, row};
  ASSERT_TRUE(ReadConsoleOutputW(output, cells, COORD{80, 1}, COORD{0, 0}, &region))
      << GetLastError();
  std::wstring screen;
  for (auto const& cell : cells) {
    if (!(cell.Attributes & COMMON_LVB_TRAILING_BYTE)) {
      screen += cell.Char.UnicodeChar;
    }
  }
  EXPECT_NE(std::wstring::npos, screen.find(expected)) << screen;
}

TEST(Terminal, NativeConsoleUnicodeInputAndModes) {
  WithNativeConsole([](NativeConsole const& console) {
    DWORD inputMode = 0, outputMode = 0;
    ASSERT_TRUE(GetConsoleMode(console.inputHandle, &inputMode));
    ASSERT_TRUE(GetConsoleMode(console.outputHandle, &outputMode));
    UINT const inputCodePage = GetConsoleCP();
    UINT const outputCodePage = GetConsoleOutputCP();
    MOCHI_DEFER(FlushConsoleInputBuffer(console.inputHandle));

    struct Case {
      bool plain = false;
      std::wstring_view keys{};
      std::string_view expected{};
    };
    // The greeting reads "hello world" with an accented e and a grinning face emoji.
    // In plain mode, unpaired UTF-16 surrogates become U+FFFD (replacement character).
    // The final Enter lets the second read return a line if it misses Ctrl+D.
    Case const cases[] = {
        {.plain = true,
         .keys = L"discard\x15word 世界 \x17\x15\x01\x1b[A"
                 L"héllo 世界😀\xDC00x\xD800y\xD800世界\xD800\x04\x1b\r\x1b\x04\r",
         .expected = "héllo 世界😀�x�y�世界�"},
        {.plain = false,
         .keys = L"discard keep\x02\x02\x02\x02\x15\x05\x15word 世界 \x17\x15\x01\x15\x17"
                 L"héllo 世界😀\x04\x1b\r\x1b\x04\r",
         .expected = "héllo 世界😀"},
    };
    for (auto const& test : cases) {
      SCOPED_TRACE(test.plain);
      ASSERT_TRUE(FlushConsoleInputBuffer(console.inputHandle));
      ASSERT_TRUE(SetConsoleCursorPosition(console.outputHandle, COORD{0, 0}));
      {
        Terminal terminal(test.plain, console.input, console.output);
        DWORD activeInputMode = 0;
        ASSERT_TRUE(GetConsoleMode(console.inputHandle, &activeInputMode));
        EXPECT_EQ(!test.plain, (activeInputMode & ENABLE_VIRTUAL_TERMINAL_INPUT) != 0);
        EXPECT_EQ(inputCodePage, GetConsoleCP());
        EXPECT_EQ(outputCodePage, GetConsoleOutputCP());
        terminal.SetPrompt("p");
        ASSERT_NO_FATAL_FAILURE(WriteConsoleKeys(console.inputHandle, test.keys));

        std::string line;
        ASSERT_TRUE(terminal.ReadLine(line));
        EXPECT_EQ(test.expected, line);
        EXPECT_FALSE(terminal.ReadLine(line));
        ExpectConsoleText(console.outputHandle, 0, L"p> héllo 世界");
      }
      DWORD mode = 0;
      ASSERT_TRUE(GetConsoleMode(console.inputHandle, &mode));
      EXPECT_EQ(inputMode, mode);
      ASSERT_TRUE(GetConsoleMode(console.outputHandle, &mode));
      EXPECT_EQ(outputMode, mode);
      EXPECT_EQ(inputCodePage, GetConsoleCP());
      EXPECT_EQ(outputCodePage, GetConsoleOutputCP());
    }
  });
}

TEST(Terminal, PipeInputToNativeConsole) {
  WithNativeConsole([](NativeConsole const& console) {
    int fds[2];
    ASSERT_EQ(0, _pipe(fds, 4096, _O_BINARY | _O_NOINHERIT));
    MOCHI_DEFER(for (int fd : fds) {
      if (fd >= 0) {
        _close(fd);
      }
    });
    // Send the same "hello world" greeting and grinning face emoji through a pipe.
    std::string const text = "héllo 世界😀\n";
    ASSERT_EQ(text.size(), _write(fds[1], text.data(), static_cast<unsigned>(text.size())));
    _close(std::exchange(fds[1], -1));
    File input{_fdopen(fds[0], "rb"), std::fclose};
    ASSERT_NE(nullptr, input);
    fds[0] = -1;
    ASSERT_TRUE(SetConsoleCursorPosition(console.outputHandle, COORD{0, 2}));
    UINT const outputCodePage = GetConsoleOutputCP();
    {
      Terminal terminal(true, input.get(), console.output);
      terminal.SetPrompt("pipe");
      std::string line;
      ASSERT_TRUE(terminal.ReadLine(line));
      EXPECT_EQ("héllo 世界😀", line);
    }
    ExpectConsoleText(console.outputHandle, 2, L"pipe> héllo 世界");
    EXPECT_EQ(outputCodePage, GetConsoleOutputCP());
    CONSOLE_SCREEN_BUFFER_INFO info{};
    ASSERT_TRUE(GetConsoleScreenBufferInfo(console.outputHandle, &info));
    EXPECT_EQ(0, info.dwCursorPosition.X);
    EXPECT_EQ(3, info.dwCursorPosition.Y);
  });
}
#endif
