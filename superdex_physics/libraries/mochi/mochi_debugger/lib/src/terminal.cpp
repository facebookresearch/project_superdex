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

#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/defer.h>
#include <mochi_debugger/lib/process.h>
#include <mochi_debugger/lib/terminal_text.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#if MOCHI_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <io.h>
#include <iostream>
#else
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace mochi::dbg {

static size_t GetTerminalColumnCount(FILE* output) {
#if MOCHI_PLATFORM_WINDOWS
  CONSOLE_SCREEN_BUFFER_INFO info{};
  if (GetConsoleScreenBufferInfo(
          reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(output))), &info)) {
    return static_cast<size_t>(info.srWindow.Right - info.srWindow.Left + 1);
  }
  return 0;
#else
  winsize size{};
  return ioctl(fileno(output), TIOCGWINSZ, &size) == 0 ? size.ws_col : 0;
#endif
}

size_t Terminal::GetColumnCount() const {
  return _plain ? 0 : GetTerminalColumnCount(_output);
}

// VT escape: carriage-return + erase-to-end-of-line. Used to overwrite the current input line.
static constexpr std::string_view kClearLine = "\r\x1b[K";

// VT escape: reset all text attributes (including foreground color) back to the terminal default.
static constexpr std::string_view kColorReset = "\x1b[0m";

// Faint text, which follows the terminal's color scheme. The Windows console host does not support
// it, so outside Windows Terminal (WT_SESSION) and VS Code (TERM_PROGRAM) Windows uses dark gray.
static std::string_view GetSuggestionStyle() {
#if MOCHI_PLATFORM_WINDOWS
  if (GetEnvironmentVariableA("WT_SESSION", nullptr, 0) == 0 &&
      GetEnvironmentVariableA("TERM_PROGRAM", nullptr, 0) == 0) {
    return "\x1b[90m";
  }
#endif
  return "\x1b[2m";
}

static void TerminateRunChild();

// Writes text to stdout without flushing. Callers flush once per logical operation (see Flush).
void Terminal::WriteRaw(std::string_view text) const {
  if (!text.empty()) {
#if MOCHI_PLATFORM_WINDOWS
    HANDLE const handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(_output)));
    DWORD mode = 0;
    if (GetConsoleMode(handle, &mode)) {
      std::string consoleText;
      consoleText.reserve(text.size());
      for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\n' && (i == 0 || text[i - 1] != '\r')) {
          consoleText += '\r';
        }
        consoleText += text[i];
      }
      text = consoleText;
      int const count =
          MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
      if (count > 0) {
        std::wstring wide(count, L'\0');
        MultiByteToWideChar(
            CP_UTF8, 0, text.data(), static_cast<int>(text.size()), wide.data(), count);
        size_t offset = 0;
        while (offset < wide.size()) {
          size_t length = std::min<size_t>(16 * 1024, wide.size() - offset);
          if (offset + length < wide.size() && wide[offset + length - 1] >= 0xD800 &&
              wide[offset + length - 1] <= 0xDBFF) {
            --length;
          }
          DWORD written = 0;
          if (!WriteConsoleW(
                  handle, wide.data() + offset, static_cast<DWORD>(length), &written, nullptr) ||
              written == 0) {
            break;
          }
          offset += written;
        }
      }
      return;
    }
#endif
    if (std::fwrite(text.data(), 1, text.size(), _output) != text.size() && errno == EPIPE) {
      TerminateRunChild();
    }
  }
}

// Flushes buffered stdout so pending output becomes visible.
void Terminal::Flush() const {
  if (std::fflush(_output) != 0 && errno == EPIPE) {
    TerminateRunChild();
  }
}

// Emits a 24-bit (truecolor) foreground escape for the given RGBA color (alpha is ignored).
void Terminal::WriteColorOn(Color const& color) const {
  char buf[32];
  int const n = std::snprintf(
      buf,
      sizeof(buf),
      "\x1b[38;2;%u;%u;%um",
      static_cast<unsigned>(color[0]),
      static_cast<unsigned>(color[1]),
      static_cast<unsigned>(color[2]));
  if (n > 0) {
    WriteRaw(std::string_view(buf, static_cast<size_t>(n)));
  }
}

namespace {
struct Key;
} // namespace

struct Terminal::InputReader {
  InputReader(FILE* input, FILE* output) {
#if MOCHI_PLATFORM_WINDOWS
    inputFd = _fileno(input);
    outputFd = _fileno(output);
    DWORD mode = 0;
    isConsole = GetConsoleMode(InputHandle(), &mode) != FALSE;
#else
    inputFd = fileno(input);
    outputFd = fileno(output);
#endif
  }
  int inputFd = -1;
  int outputFd = -1;
#if MOCHI_PLATFORM_WINDOWS
  bool isConsole = false;
  HANDLE InputHandle() const {
    return reinterpret_cast<HANDLE>(_get_osfhandle(inputFd));
  }
  HANDLE OutputHandle() const {
    return reinterpret_cast<HANDLE>(_get_osfhandle(outputFd));
  }
#endif
  std::mutex readMutex;
  int pending = -1;
#if MOCHI_PLATFORM_WINDOWS
  DWORD originalInputMode = 0;
  DWORD originalOutputMode = 0;
  char readBuffer[4]{};
  DWORD readBegin = 0;
  DWORD readEnd = 0;
  std::optional<wchar_t> pendingUnit{};
#else
  termios originalTermios{};
#endif

  bool EnableRawMode();
  void DisableRawMode();
  // Restore the original terminal settings before re-raising a terminating signal.
  void RestoreOnSignals(bool restoreTerminal) const;

  // Read unbuffered input without terminal echo. Fails when input is not a terminal.
  bool DisableEcho();
  void RestoreEcho();

  // The caller holds readMutex while reading.
  int ReadChar(std::function<bool()> const& shouldStop);
  Key ReadKey(std::function<bool()> const& shouldStop);
};

#if !MOCHI_PLATFORM_WINDOWS
// Clearing the registration waits for callers that may still be using the child.
static std::atomic<ChildProcess*> gRunChildProcess{nullptr};
static std::atomic<unsigned> gRunChildUsers{0};
static_assert(std::atomic<ChildProcess*>::is_always_lock_free);
static_assert(std::atomic<unsigned>::is_always_lock_free);

static sigset_t TerminationSignals() {
  sigset_t signals;
  sigemptyset(&signals);
  for (int signal : {SIGHUP, SIGINT, SIGQUIT, SIGTERM, SIGPIPE}) {
    sigaddset(&signals, signal);
  }
  return signals;
}
#endif

ScopedTerminationSignalBlock::ScopedTerminationSignalBlock() {
#if !MOCHI_PLATFORM_WINDOWS
  sigset_t const signals = TerminationSignals();
  _blocked = pthread_sigmask(SIG_BLOCK, &signals, &_previousMask) == 0;
#endif
}

ScopedTerminationSignalBlock::~ScopedTerminationSignalBlock() {
  Restore();
}

void ScopedTerminationSignalBlock::Restore() {
#if !MOCHI_PLATFORM_WINDOWS
  if (_blocked) {
    pthread_sigmask(SIG_SETMASK, &_previousMask, nullptr);
    _blocked = false;
  }
#endif
}

void ClearRunChildProcessGroup() {
#if MOCHI_PLATFORM_WINDOWS
  // No hook exists on Windows.
#else
  gRunChildProcess.store(nullptr);
  while (gRunChildUsers.load() != 0) {
    std::this_thread::yield();
  }
#endif
}

void SetRunChildProcessGroup(ChildProcess& child) {
#if MOCHI_PLATFORM_WINDOWS
  // No hook needed: the job object reaps the child tree when this process dies.
  (void)child;
#else
  gRunChildProcess.store(&child);
#endif
}

static void TerminateRunChild() {
#if !MOCHI_PLATFORM_WINDOWS
  gRunChildUsers.fetch_add(1);
  if (auto* child = gRunChildProcess.load()) {
    child->Terminate();
  }
  gRunChildUsers.fetch_sub(1);
#endif
}

#if MOCHI_PLATFORM_WINDOWS

namespace {

struct ConsoleModeRestore {
  HANDLE handle = nullptr;
  DWORD mode = 0;

  void Restore() {
    if (handle != nullptr) {
      SetConsoleMode(handle, mode);
      handle = nullptr;
    }
  }
};

SRWLOCK gConsoleRestoreLock = SRWLOCK_INIT;
struct {
  ConsoleModeRestore input;
  ConsoleModeRestore output;
  bool registered = false;
  bool interrupted = false;
} gConsoleRestore;

} // namespace

static BOOL WINAPI RestoreConsoleOnControlEvent(DWORD event) {
  if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) {
    AcquireSRWLockExclusive(&gConsoleRestoreLock);
    MOCHI_DEFER(ReleaseSRWLockExclusive(&gConsoleRestoreLock));
    gConsoleRestore.interrupted = true;
    gConsoleRestore.input.Restore();
    gConsoleRestore.output.Restore();
  }
  return FALSE;
}

bool Terminal::InputReader::EnableRawMode() {
  AcquireSRWLockExclusive(&gConsoleRestoreLock);
  MOCHI_DEFER(ReleaseSRWLockExclusive(&gConsoleRestoreLock));
  if (!gConsoleRestore.registered || gConsoleRestore.interrupted) {
    return false;
  }
  HANDLE const in = InputHandle();
  HANDLE const out = OutputHandle();
  if (in == INVALID_HANDLE_VALUE || out == INVALID_HANDLE_VALUE) {
    return false;
  }
  if (!GetConsoleMode(in, &originalInputMode) || !GetConsoleMode(out, &originalOutputMode)) {
    return false;
  }
  // Disable line buffering and echo, and enable VT input so arrow keys arrive as the same escape
  // sequences (ESC [ A/B/...) that POSIX terminals emit.
  DWORD const inMode = (originalInputMode & ~(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT)) |
      ENABLE_VIRTUAL_TERMINAL_INPUT;
  if (!SetConsoleMode(in, inMode)) {
    return false;
  }
  gConsoleRestore.input = ConsoleModeRestore{.handle = in, .mode = originalInputMode};
  if (!SetConsoleMode(out, originalOutputMode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
    // Roll back the input mode we just changed so a partial failure doesn't leave the console
    // altered.
    if (SetConsoleMode(in, originalInputMode)) {
      gConsoleRestore.input.handle = nullptr;
    }
    return false;
  }
  gConsoleRestore.output = ConsoleModeRestore{.handle = out, .mode = originalOutputMode};
  return true;
}

void Terminal::InputReader::DisableRawMode() {
  AcquireSRWLockExclusive(&gConsoleRestoreLock);
  MOCHI_DEFER(ReleaseSRWLockExclusive(&gConsoleRestoreLock));
  gConsoleRestore.input.Restore();
  gConsoleRestore.output.Restore();
}

void Terminal::InputReader::RestoreOnSignals(bool) const {
  AcquireSRWLockExclusive(&gConsoleRestoreLock);
  MOCHI_DEFER(ReleaseSRWLockExclusive(&gConsoleRestoreLock));
  gConsoleRestore = {};
  gConsoleRestore.registered = SetConsoleCtrlHandler(RestoreConsoleOnControlEvent, TRUE) != FALSE;
}

static void StopRestoringOnSignals() {
  bool registered = false;
  {
    AcquireSRWLockExclusive(&gConsoleRestoreLock);
    MOCHI_DEFER(ReleaseSRWLockExclusive(&gConsoleRestoreLock));
    gConsoleRestore.input.Restore();
    gConsoleRestore.output.Restore();
    registered = std::exchange(gConsoleRestore.registered, false);
  }
  if (registered) {
    SetConsoleCtrlHandler(RestoreConsoleOnControlEvent, FALSE);
  }
}

bool Terminal::InputReader::DisableEcho() {
  AcquireSRWLockExclusive(&gConsoleRestoreLock);
  MOCHI_DEFER(ReleaseSRWLockExclusive(&gConsoleRestoreLock));
  if (!gConsoleRestore.registered || gConsoleRestore.interrupted) {
    return false;
  }
  HANDLE const in = InputHandle();
  if (gConsoleRestore.input.handle != nullptr) {
    originalInputMode = gConsoleRestore.input.mode;
  } else if (!GetConsoleMode(in, &originalInputMode)) {
    return false;
  }
  if (!SetConsoleMode(in, originalInputMode & ~(ENABLE_ECHO_INPUT | ENABLE_LINE_INPUT))) {
    return false;
  }
  gConsoleRestore.input = {in, originalInputMode};
  return true;
}

void Terminal::InputReader::RestoreEcho() {
  AcquireSRWLockExclusive(&gConsoleRestoreLock);
  gConsoleRestore.input.Restore();
  ReleaseSRWLockExclusive(&gConsoleRestoreLock);
}

// Read a UTF-8 byte, blocking. The console read buffer can hold a complete code point.
int Terminal::InputReader::ReadChar(std::function<bool()> const&) {
  HANDLE const in = InputHandle();
  if (readBegin == readEnd) {
    DWORD bytesRead = 0;
    if (isConsole) {
      auto readUnit = [&](wchar_t& unit) {
        DWORD count = 0;
        return ReadConsoleW(in, &unit, 1, &count, nullptr) && count != 0;
      };
      wchar_t text[2]{};
      DWORD units = 1;
      if (pendingUnit) {
        text[0] = *pendingUnit;
        pendingUnit.reset();
      } else if (!readUnit(text[0])) {
        return -1;
      }
      if (text[0] >= 0xD800 && text[0] <= 0xDBFF) {
        if (!readUnit(text[1])) {
          return -1;
        }
        if (text[1] >= 0xDC00 && text[1] <= 0xDFFF) {
          ++units;
        } else {
          pendingUnit = text[1];
        }
      }
      bytesRead = static_cast<DWORD>(WideCharToMultiByte(
          CP_UTF8,
          0,
          text,
          static_cast<int>(units),
          readBuffer,
          static_cast<int>(sizeof(readBuffer)),
          nullptr,
          nullptr));
      if (bytesRead == 0) {
        return -1;
      }
    } else {
      if (!ReadFile(in, readBuffer, static_cast<DWORD>(sizeof(readBuffer)), &bytesRead, nullptr) ||
          bytesRead == 0) {
        return -1;
      }
    }
    readBegin = 0;
    readEnd = bytesRead;
  }
  return static_cast<unsigned char>(readBuffer[readBegin++]);
}

#else

bool Terminal::InputReader::EnableRawMode() {
  if (tcgetattr(inputFd, &originalTermios) != 0) {
    return false;
  }
  termios raw = originalTermios;
  raw.c_lflag &= ~(static_cast<tcflag_t>(ICANON | ECHO));
  raw.c_cc[VMIN] = 1;
  raw.c_cc[VTIME] = 0;
  return tcsetattr(inputFd, TCSANOW, &raw) == 0;
}

void Terminal::InputReader::DisableRawMode() {
  tcsetattr(inputFd, TCSANOW, &originalTermios);
}

namespace {

struct SignalRestore {
  int signal = 0;
  struct sigaction previous{};
  bool isInstalled = false;
};

// Signal handlers can only reach globals. Both are written before the handlers are installed.
SignalRestore gSignalRestores[] = {
    {.signal = SIGHUP},
    {.signal = SIGINT},
    {.signal = SIGQUIT},
    {.signal = SIGTERM},
    {.signal = SIGPIPE}};
struct TerminalRestore {
  int inputFd = STDIN_FILENO;
  termios settings{};
  bool enabled = false;
};
TerminalRestore gTermiosToRestore{};

} // namespace

// Uses only async-signal-safe calls.
static void RestoreTerminalAndReraise(int signal) {
  TerminateRunChild();
  if (gTermiosToRestore.enabled) {
    tcsetattr(gTermiosToRestore.inputFd, TCSANOW, &gTermiosToRestore.settings);
  }
  raise(signal); // SA_RESETHAND restored the default action, which ends the process.
}

static void InstallTerminationSignalHandlers() {
  struct sigaction action{};
  action.sa_handler = RestoreTerminalAndReraise;
  action.sa_flags = SA_RESETHAND;
  action.sa_mask = TerminationSignals();
  for (auto& restore : gSignalRestores) {
    struct sigaction previous{};
    // A signal the parent ignores, such as SIGHUP under nohup, stays ignored.
    if (sigaction(restore.signal, nullptr, &previous) == 0 &&
        (previous.sa_flags & SA_SIGINFO) == 0 && previous.sa_handler == SIG_DFL) {
      restore.isInstalled = sigaction(restore.signal, &action, &restore.previous) == 0;
    }
  }
}

void Terminal::InputReader::RestoreOnSignals(bool restoreTerminal) const {
  gTermiosToRestore.inputFd = inputFd;
  gTermiosToRestore.settings = originalTermios;
  gTermiosToRestore.enabled = restoreTerminal;
  InstallTerminationSignalHandlers();
}

static void StopRestoringOnSignals() {
  for (auto& restore : gSignalRestores) {
    if (restore.isInstalled) {
      sigaction(restore.signal, &restore.previous, nullptr);
      restore.isInstalled = false;
    }
  }
}

bool Terminal::InputReader::DisableEcho() {
  return EnableRawMode();
}

void Terminal::InputReader::RestoreEcho() {
  DisableRawMode();
}

// Read a single character, blocking. Returns -1 on EOF/error.
int Terminal::InputReader::ReadChar(std::function<bool()> const& shouldStop) {
  for (;;) {
    if (shouldStop) {
      if (shouldStop() || inputFd < 0) {
        return -1;
      }
      pollfd input{.fd = inputFd, .events = POLLIN, .revents = 0};
      int const ready = poll(&input, 1, 100);
      if (ready == 0 || (ready < 0 && errno == EINTR)) {
        continue;
      }
      if (ready < 0) {
        return -1;
      }
    }
    unsigned char c = 0;
    ssize_t const n = read(inputFd, &c, 1);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return n == 1 ? c : -1;
  }
}

#endif

namespace {

// A single decoded keypress. Multi-byte escape sequences (arrow keys) are collapsed into one Key.
enum class KeyType {
  Eof, // input closed (EOF / error)
  Enter, // submit the current line
  Backspace, // delete the character before the cursor
  Delete, // delete the character at the cursor
  DeleteOrEof, // Ctrl+D: delete, or close an empty input line
  EraseLine,
  EraseWord,
  Up, // previous (older) history entry
  Down, // next (newer) history entry
  Left, // previous character
  Right, // next character
  WordLeft,
  WordRight,
  Home,
  End,
  Tab, // complete the input
  BackTab, // Shift+Tab: complete the input, cycling backward
  Printable, // text to insert (see Key::text)
  Ignored, // an unhandled key or control character
};

struct Key {
  KeyType type{KeyType::Ignored};
  std::string text;

  Key(KeyType keyType, char ch) : type(keyType), text(ch == 0 ? 0 : 1, ch) {}
  Key(KeyType keyType, std::string keyText) : type(keyType), text(std::move(keyText)) {}
};

} // namespace

static bool IsUtf8ContinuationByte(int byte) {
  return (static_cast<unsigned char>(byte) & 0xC0) == 0x80;
}

// Reads and decodes one keypress, blocking. Performs no locking, so async output (Print) may
// run between keystrokes. Terminal escape sequences may include modifier parameters.
Key Terminal::InputReader::ReadKey(std::function<bool()> const& shouldStop) {
  int const c = pending >= 0 ? std::exchange(pending, -1) : ReadChar(shouldStop);
  if (c < 0) {
    return {KeyType::Eof, 0};
  }
  if (c == '\r' || c == '\n') {
    return {KeyType::Enter, 0};
  }
  if (c == 127 || c == 8) { // DEL / backspace
    return {KeyType::Backspace, 0};
  }
  if (c == '\t') {
    return {KeyType::Tab, 0};
  }
  if (c == 4) { // Ctrl+D
    return {KeyType::DeleteOrEof, 0};
  }
  if (c == 21) { // Ctrl+U
    return {KeyType::EraseLine, 0};
  }
  if (c == 23) { // Ctrl+W
    return {KeyType::EraseWord, 0};
  }
  if (c == 1) { // Ctrl+A
    return {KeyType::Home, 0};
  }
  if (c == 2) { // Ctrl+B
    return {KeyType::Left, 0};
  }
  if (c == 5) { // Ctrl+E
    return {KeyType::End, 0};
  }
  if (c == 6) { // Ctrl+F
    return {KeyType::Right, 0};
  }
  if (c == 27) { // ESC: Meta key or terminal escape sequence
    int const c1 = ReadChar(shouldStop);
    if (c1 < 0) {
      return {KeyType::Eof, 0};
    }
    if (c1 == 'b' || c1 == 'B') {
      return {KeyType::WordLeft, 0};
    }
    if (c1 == 'f' || c1 == 'F') {
      return {KeyType::WordRight, 0};
    }
    if (c1 < 0x20 || c1 == 127) {
      pending = c1;
      return {KeyType::Ignored, 0};
    }
    if (c1 != '[' && c1 != 'O') {
      return {KeyType::Ignored, 0};
    }
    std::string params;
    while (params.size() < 32) {
      int const c2 = ReadChar(shouldStop);
      if (c2 < 0) {
        return {KeyType::Eof, 0};
      }
      if (c2 < 0x20 || c2 == 127) {
        pending = c2;
        return {KeyType::Ignored, 0};
      }
      if (c2 >= 0x40 && c2 <= 0x7E) {
        bool const word = params.size() == 3 && params[0] == '1' && params[1] == ';' &&
            params[2] >= '3' && params[2] <= '8';
        switch (c2) {
          case 'A':
            return {KeyType::Up, 0};
          case 'B':
            return {KeyType::Down, 0};
          case 'C':
            return {word ? KeyType::WordRight : KeyType::Right, 0};
          case 'D':
            return {word ? KeyType::WordLeft : KeyType::Left, 0};
          case 'H':
            return {KeyType::Home, 0};
          case 'F':
            return {KeyType::End, 0};
          case 'Z':
            return {KeyType::BackTab, 0};
          case '~':
            if (params == "1" || params == "7") {
              return {KeyType::Home, 0};
            }
            if (params == "4" || params == "8") {
              return {KeyType::End, 0};
            }
            if (params == "3") {
              return {KeyType::Delete, 0};
            }
            return {KeyType::Ignored, 0};
          default:
            return {KeyType::Ignored, 0};
        }
      }
      params += static_cast<char>(c2);
    }
    return {KeyType::Ignored, 0}; // unrecognized escape sequence
  }
  if (c >= 32 && c < 127) { // printable ASCII
    return {KeyType::Printable, static_cast<char>(c)};
  }
  if (c >= 0xC2 && c <= 0xF4) {
    std::string text(1, static_cast<char>(c));
    size_t const bytes = c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    while (text.size() < bytes) {
      int const byte = ReadChar(shouldStop);
      if (byte < 0) {
        return {KeyType::Eof, 0};
      }
      if (!IsUtf8ContinuationByte(byte)) {
        pending = byte;
        return {KeyType::Ignored, 0};
      }
      text += static_cast<char>(byte);
    }
    auto const second = static_cast<unsigned char>(text[1]);
    if ((c == 0xE0 && second < 0xA0) || (c == 0xED && second >= 0xA0) ||
        (c == 0xF0 && second < 0x90) || (c == 0xF4 && second >= 0x90)) {
      return {KeyType::Ignored, 0};
    }
    return {KeyType::Printable, std::move(text)};
  }
  return {KeyType::Ignored, 0}; // other control characters
}

static bool IsWordCharacter(char c) {
  auto const byte = static_cast<unsigned char>(c);
  return byte >= 0x80 || std::isalnum(byte) || c == '_';
}

static size_t PreviousCharacter(std::string_view text, size_t cursor) {
  if (cursor > 0) {
    --cursor;
    while (cursor > 0 && IsUtf8ContinuationByte(text[cursor])) {
      --cursor;
    }
  }
  return cursor;
}

static size_t NextCharacter(std::string_view text, size_t cursor) {
  if (cursor < text.size()) {
    ++cursor;
    while (cursor < text.size() && IsUtf8ContinuationByte(text[cursor])) {
      ++cursor;
    }
  }
  return cursor;
}

ScopedRunSignalHandlers::ScopedRunSignalHandlers() {
#if !MOCHI_PLATFORM_WINDOWS
  gTermiosToRestore.enabled = false;
  InstallTerminationSignalHandlers();
#endif
}

ScopedRunSignalHandlers::~ScopedRunSignalHandlers() {
#if !MOCHI_PLATFORM_WINDOWS
  StopRestoringOnSignals();
#endif
}

Terminal::Terminal(bool plain, FILE* input, FILE* output)
    : _output(output),
      _input(std::make_unique<InputReader>(input, output)),
      _suggestionStyle(GetSuggestionStyle()) {
#if MOCHI_PLATFORM_WINDOWS
  _input->RestoreOnSignals(false);
#endif
  bool const enabled = !plain && _input->EnableRawMode();
  _plain = !enabled;
  // Plain mode echoes each line after its prompt, so a terminal must not echo it as it is typed.
  _isEchoDisabled = _plain && _input->DisableEcho();
#if !MOCHI_PLATFORM_WINDOWS
  _input->RestoreOnSignals(enabled || _isEchoDisabled);
#endif
  _state.Mutate([enabled](State& state) { state.rawModeEnabled = enabled; });
}

Terminal::~Terminal() {
#if !MOCHI_PLATFORM_WINDOWS
  if (!_plain) {
    _input->DisableRawMode();
  }
  if (_isEchoDisabled) {
    _input->RestoreEcho();
  }
  StopRestoringOnSignals();
#endif
  if (_state.LoadMemberObject(&State::rawModeEnabled)) {
    // The cursor is on the pinned prompt, which output printed during shutdown has redrawn.
    WriteRaw(kClearLine);
    Flush();
#if MOCHI_PLATFORM_WINDOWS
    _input->DisableRawMode();
#endif
  }
#if MOCHI_PLATFORM_WINDOWS
  if (_isEchoDisabled) {
    _input->RestoreEcho();
  }
  StopRestoringOnSignals();
#endif
}

void Terminal::Redraw(State const& state) const {
  WriteRaw(kClearLine);
  std::string const text = state.prompt + "> " + state.buffer;
  size_t const cursor = state.prompt.size() + 2 + state.cursorPos;
  size_t const columns = GetTerminalColumnCount(_output);
  auto const view = MakeTerminalTextView(text, cursor, columns);
  WriteRaw(view.text);
  size_t end = CountTerminalCells(view.text);
  if (state.cursorPos == state.buffer.size() && state.suggestionText == state.buffer) {
    // Like the input, the suggestion stops before the last column, so the line never wraps.
    size_t const width = columns == 0 ? SIZE_MAX : std::max(size_t{1}, columns - 1);
    std::string const suggestion = FitSuggestion(
        state.buffer, state.suggestion, state.annotations, width > end ? width - end : 0);
    if (!suggestion.empty()) {
      WriteRaw(_suggestionStyle);
      WriteRaw(suggestion);
      WriteRaw(kColorReset);
      end += CountTerminalCells(suggestion);
    }
  }
  if (view.cursorColumn < end) {
    WriteRaw("\x1b[" + std::to_string(end - view.cursorColumn) + "D");
  }
}

void Terminal::HistoryUp(State& state) const {
  if (state.history.empty() || state.historyPos == 0) {
    return; // no history, or already at the oldest entry
  }
  if (state.historyPos == state.history.size()) {
    state.stashedInput = state.buffer; // leaving the live line: remember it for the trip back down
    state.stashedCursorPos = state.cursorPos;
  }
  --state.historyPos;
  state.buffer = state.history[state.historyPos];
  state.cursorPos = state.buffer.size();
  Redraw(state);
}

void Terminal::HistoryDown(State& state) const {
  if (state.historyPos == state.history.size()) {
    return; // already on the live line
  }
  ++state.historyPos;
  if (state.historyPos == state.history.size()) {
    state.buffer = state.stashedInput; // returned to the live line
    state.cursorPos = state.stashedCursorPos;
  } else {
    state.buffer = state.history[state.historyPos];
    state.cursorPos = state.buffer.size();
  }
  Redraw(state);
}

void Terminal::Print(std::string_view text, std::optional<Color> color) {
  if (_plain) {
    PrintPlain(text);
    return;
  }
  _state.Mutate([&](State& state) {
    WriteRaw(kClearLine);
    if (color) {
      WriteColorOn(*color);
    }
    WriteRaw(text);
    if (color) {
      WriteRaw(kColorReset);
    }
    Redraw(state);
    Flush();
  });
}

void Terminal::PrintPlain(std::string_view text) {
  _state.Mutate([&](State& state) {
    // Output that arrives while the prompt waits, such as "Connected", goes on its own lines,
    // and the prompt is shown again after it.
    if (state.isPromptShown) {
      WriteRaw("\n");
    }
    WriteRaw(text);
    if (state.isPromptShown) {
      if (!text.ends_with('\n')) {
        WriteRaw("\n");
      }
      WriteRaw(state.prompt + "> ");
    }
    Flush();
  });
}

void Terminal::SetPrompt(std::string_view prompt) {
  _state.Mutate([&](State& state) {
    if (state.prompt != prompt) {
      state.prompt = prompt;
      if (!_plain) {
        Redraw(state);
        Flush();
      }
    }
  });
}

void Terminal::SetCompletion(InputFn onInput, TabFn onTab) {
  _onInput = std::move(onInput);
  _onTab = std::move(onTab);
}

void Terminal::SetSuggestion(
    std::string_view text,
    std::string_view preview,
    Span<std::string const> annotations) {
  if (_plain) {
    return;
  }
  _state.Mutate([&](State& state) {
    // A suggestion computed for an earlier input, for example by a reply racing a keystroke,
    // changes nothing on screen.
    if (text != state.buffer ||
        (state.suggestionText == text && state.suggestion == preview &&
         MakeConstSpan(state.annotations) == annotations)) {
      return;
    }
    state.suggestionText = text;
    state.suggestion = preview;
    state.annotations.assign(annotations.begin(), annotations.end());
    Redraw(state);
    Flush();
  });
}

bool Terminal::ReadPlainLine(std::string& line, std::function<bool()> const& shouldStop) {
  std::lock_guard const inputLock(_input->readMutex);
  _state.Mutate([&](State& state) {
    WriteRaw(state.prompt + "> ");
    state.isPromptShown = true;
    Flush();
  });

  // The state lock is not held while reading, so async Print can run.
  std::string text;
  int c = 0;
  while (true) {
    if (_isEchoDisabled) {
      Key const key = _input->ReadKey(shouldStop);
      if (key.type == KeyType::Eof || key.type == KeyType::Enter ||
          (key.type == KeyType::DeleteOrEof && text.empty())) {
        c = key.type == KeyType::Eof ? -1 : key.type == KeyType::DeleteOrEof ? 4 : '\n';
        break;
      }
      switch (key.type) {
        case KeyType::Backspace:
          text.resize(PreviousCharacter(text, text.size()));
          break;
        case KeyType::EraseLine:
          text.clear();
          break;
        case KeyType::EraseWord:
          while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
            text.pop_back();
          }
          while (!text.empty() && text.back() != ' ' && text.back() != '\t') {
            text.resize(PreviousCharacter(text, text.size()));
          }
          break;
        case KeyType::Tab:
          text += '\t';
          break;
        case KeyType::Printable:
          text += key.text;
          break;
        case KeyType::Eof:
        case KeyType::Enter:
        case KeyType::Delete:
        case KeyType::DeleteOrEof:
        case KeyType::Up:
        case KeyType::Down:
        case KeyType::Left:
        case KeyType::Right:
        case KeyType::WordLeft:
        case KeyType::WordRight:
        case KeyType::Home:
        case KeyType::End:
        case KeyType::BackTab:
        case KeyType::Ignored:
          break;
      }
      continue;
    }
    c = _input->ReadChar(shouldStop);
    if (c < 0 || c == '\n') {
      break;
    }
    text += static_cast<char>(c);
  }
  if (text.ends_with('\r')) {
    text.pop_back();
  }
  bool const isLine = (c >= 0 && c != 4) || !text.empty();

  _state.Mutate([&](State& state) {
    WriteRaw(text);
    WriteRaw("\n");
    state.isPromptShown = false;
    Flush();
  });
  line = std::move(text);
  return isLine;
}

// ReadConsoleW can block on a partial line even when its console handle is ready.
template <class Read>
static bool ReadWithCancellation(std::function<bool()> const& shouldStop, Read read) {
#if MOCHI_PLATFORM_WINDOWS
  if (shouldStop) {
    HANDLE thread = nullptr;
    HANDLE const process = GetCurrentProcess();
    if (DuplicateHandle(
            process, GetCurrentThread(), process, &thread, THREAD_TERMINATE, FALSE, 0)) {
      MOCHI_DEFER(CloseHandle(thread));
      HANDLE const finished = CreateEventW(nullptr, TRUE, FALSE, nullptr);
      if (!finished) {
        return read();
      }
      MOCHI_DEFER(CloseHandle(finished));
      std::thread watcher([&] {
        bool canceled = false;
        do {
          canceled = canceled || shouldStop();
          if (canceled) {
            // Retry if the reader had not yet entered the OS call.
            CancelSynchronousIo(thread);
          }
        } while (WaitForSingleObject(finished, 100) == WAIT_TIMEOUT);
      });
      MOCHI_DEFER({
        SetEvent(finished);
        watcher.join();
      });
      return read();
    }
  }
#else
  (void)shouldStop;
#endif
  return read();
}

bool Terminal::ReadInputLine(std::string& line, std::function<bool()> const& shouldStop) {
#if MOCHI_PLATFORM_WINDOWS
  bool const gotLine =
      ReadWithCancellation(shouldStop, [&] { return bool(std::getline(std::cin, line)); });
  return gotLine && (!shouldStop || !shouldStop());
#else
  InputReader input(stdin, stdout);
  line.clear();
  for (int c = input.ReadChar(shouldStop); c >= 0; c = input.ReadChar(shouldStop)) {
    if (c == '\n') {
      return true;
    }
    line += static_cast<char>(c);
  }
  return !line.empty() && (!shouldStop || !shouldStop());
#endif
}

bool Terminal::ReadLine(std::string& line, std::function<bool()> const& shouldStop) {
  return ReadWithCancellation(shouldStop, [&] {
    return _plain ? ReadPlainLine(line, shouldStop) : ReadEditedLine(line, shouldStop);
  });
}

bool Terminal::ReadEditedLine(std::string& line, std::function<bool()> const& shouldStop) {
  std::lock_guard const inputLock(_input->readMutex);
  _state.Mutate([&](State& state) {
    state.buffer.clear();
    state.cursorPos = 0;
    state.historyPos = state.history.size();
    state.stashedInput.clear();
    state.stashedCursorPos = 0;
    state.suggestion.clear();
    state.annotations.clear();
    Redraw(state);
    Flush();
  });
  if (_onInput) {
    _onInput("", true);
  }

  while (true) {
    // The state lock is not held while reading, so async Print can run.
    Key const key = _input->ReadKey(shouldStop);
    if (key.type == KeyType::Eof ||
        (key.type == KeyType::DeleteOrEof &&
         _state.Read([](State const& state) { return state.buffer.empty(); }))) {
      return false;
    }

    std::string submitted;
    bool didSubmit = false;
    _state.Mutate([&](State& state) {
      switch (key.type) {
        case KeyType::Enter: {
          // The submitted line keeps no suggestion.
          state.suggestion.clear();
          state.annotations.clear();
          WriteRaw(kClearLine);
          WriteRaw(state.prompt + "> " + state.buffer);
          WriteRaw("\r\n");
          submitted = state.buffer;
          // Record non-empty commands, suppressing consecutive duplicates.
          if (!state.buffer.empty() &&
              (state.history.empty() || state.history.back() != state.buffer)) {
            state.history.push_back(state.buffer);
          }
          state.buffer.clear();
          state.cursorPos = 0;
          state.historyPos = state.history.size();
          state.stashedInput.clear();
          state.stashedCursorPos = 0;
          didSubmit = true;
          break;
        }
        case KeyType::Backspace: {
          if (state.cursorPos > 0) {
            size_t const previous = PreviousCharacter(state.buffer, state.cursorPos);
            state.buffer.erase(previous, state.cursorPos - previous);
            state.cursorPos = previous;
            Redraw(state);
          }
          break;
        }
        case KeyType::EraseLine:
          if (state.cursorPos > 0) {
            state.buffer.erase(0, state.cursorPos);
            state.cursorPos = 0;
            Redraw(state);
          }
          break;
        case KeyType::EraseWord: {
          size_t previous = state.cursorPos;
          while (previous > 0 &&
                 (state.buffer[previous - 1] == ' ' || state.buffer[previous - 1] == '\t')) {
            previous = PreviousCharacter(state.buffer, previous);
          }
          while (previous > 0 && state.buffer[previous - 1] != ' ' &&
                 state.buffer[previous - 1] != '\t') {
            previous = PreviousCharacter(state.buffer, previous);
          }
          if (previous < state.cursorPos) {
            state.buffer.erase(previous, state.cursorPos - previous);
            state.cursorPos = previous;
            Redraw(state);
          }
          break;
        }
        case KeyType::DeleteOrEof:
        case KeyType::Delete:
          if (state.cursorPos < state.buffer.size()) {
            state.buffer.erase(
                state.cursorPos, NextCharacter(state.buffer, state.cursorPos) - state.cursorPos);
            Redraw(state);
          }
          break;
        case KeyType::Up:
          HistoryUp(state);
          break;
        case KeyType::Down:
          HistoryDown(state);
          break;
        case KeyType::Left:
          if (state.cursorPos > 0) {
            state.cursorPos = PreviousCharacter(state.buffer, state.cursorPos);
            Redraw(state);
          }
          break;
        case KeyType::Right:
          if (state.cursorPos < state.buffer.size()) {
            state.cursorPos = NextCharacter(state.buffer, state.cursorPos);
            Redraw(state);
          }
          break;
        case KeyType::WordLeft:
          while (state.cursorPos > 0 && !IsWordCharacter(state.buffer[state.cursorPos - 1])) {
            state.cursorPos = PreviousCharacter(state.buffer, state.cursorPos);
          }
          while (state.cursorPos > 0 && IsWordCharacter(state.buffer[state.cursorPos - 1])) {
            state.cursorPos = PreviousCharacter(state.buffer, state.cursorPos);
          }
          Redraw(state);
          break;
        case KeyType::WordRight:
          while (state.cursorPos < state.buffer.size() &&
                 !IsWordCharacter(state.buffer[state.cursorPos])) {
            state.cursorPos = NextCharacter(state.buffer, state.cursorPos);
          }
          while (state.cursorPos < state.buffer.size() &&
                 IsWordCharacter(state.buffer[state.cursorPos])) {
            state.cursorPos = NextCharacter(state.buffer, state.cursorPos);
          }
          Redraw(state);
          break;
        case KeyType::Home:
          state.cursorPos = 0;
          Redraw(state);
          break;
        case KeyType::End:
          state.cursorPos = state.buffer.size();
          Redraw(state);
          break;
        case KeyType::Printable: {
          state.buffer.insert(state.cursorPos, key.text);
          state.cursorPos += key.text.size();
          Redraw(state);
          break;
        }
        case KeyType::Tab:
        case KeyType::BackTab:
        case KeyType::Eof:
        case KeyType::Ignored:
          break;
      }
    });
    if (didSubmit) {
      Flush();
      line = std::move(submitted);
      return true;
    }
    if (key.type == KeyType::Tab || key.type == KeyType::BackTab) {
      if (auto const text = _onTab ? _onTab(key.type == KeyType::BackTab) : std::nullopt) {
        _state.Mutate([&](State& state) {
          state.buffer = *text;
          state.cursorPos = state.buffer.size();
          Redraw(state);
        });
      }
    }
    if (_onInput && key.type != KeyType::Ignored) {
      auto const [text, isCursorAtEnd] = _state.Read([](State const& state) {
        return std::pair{state.buffer, state.cursorPos == state.buffer.size()};
      });
      _onInput(text, isCursorAtEnd);
    }
    // One flush shows the keystroke with its suggestion, so the faint text does not flicker.
    Flush();
  }
}

} // namespace mochi::dbg
