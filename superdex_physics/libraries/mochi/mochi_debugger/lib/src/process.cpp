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

#include <mochi_debugger/lib/process.h>

#include <mochi_core/mochi_platform.h>

#if MOCHI_PLATFORM_WINDOWS
#include <process.h>
#else
#include <unistd.h>
#endif

#if MOCHI_PLATFORM_MACOS
#include <TargetConditionals.h>
#endif

#define MOCHI_CHILD_PROCESS_SUPPORTED \
  (MOCHI_PLATFORM_LINUX || MOCHI_PLATFORM_WINDOWS || (MOCHI_PLATFORM_MACOS && TARGET_OS_OSX))

#if MOCHI_CHILD_PROCESS_SUPPORTED

#include "process_output.h"

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#if MOCHI_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <map>
#else
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#endif

#if MOCHI_PLATFORM_MACOS
#include <crt_externs.h> // _NSGetEnviron
#include <mutex>
#endif

namespace mochi {

#if !MOCHI_PLATFORM_WINDOWS
static_assert(std::atomic<unsigned>::is_always_lock_free);
static_assert(std::atomic<pid_t>::is_always_lock_free);
#endif

namespace {

#if MOCHI_PLATFORM_WINDOWS
using PipeHandle = HANDLE;
constexpr PipeHandle kInvalidPipe = nullptr;
#else
using PipeHandle = int;
constexpr PipeHandle kInvalidPipe = -1;
#endif

class NativeChildProcess final : public ChildProcess {
 public:
  NativeChildProcess() = default;
  ~NativeChildProcess() override;

  MOCHI_DECLARE_NO_COPY_NO_MOVE(NativeChildProcess);

  void Start(ChildProcessOptions const& options, Error& error);

  [[nodiscard]] bool IsRunning() override {
    return !WaitForExit(0).has_value();
  }

  [[nodiscard]] std::optional<int> WaitForExit(double timeoutSec) override;

  [[nodiscard]] int WaitForExit() override {
    return WaitForExit(-1.0).value_or(1);
  }

  void Kill() override;
  void Terminate() noexcept override;

  [[nodiscard]] int64_t GetProcessId() const override {
    return _pid;
  }

 private:
  void Launch(
      ChildProcessOptions const& options,
      std::filesystem::path const& executable,
      PipeHandle (&readEnds)[2],
      Error& error);
  void PumpOutput(PipeHandle pipe, ChildOutputStream stream, ChildOutputCallback callback);

#if MOCHI_PLATFORM_WINDOWS
  DWORD _pid = 0;
  HANDLE _process = nullptr;
  HANDLE _job = nullptr;
  std::atomic<bool> _preserveDescendantsOnExit{false};
#else
  void DisarmTermination() noexcept;

  pid_t _pid = 0;
  // The original PID also names the process group until the leader is reaped.
  std::atomic<pid_t> _signalPid{0};
  std::atomic<unsigned> _terminationsInFlight{0};
#endif
  std::optional<int> _exitCode;
  std::thread _outputThreads[2];
  std::atomic<bool> _stopOutput{false};
};

} // namespace

NativeChildProcess::~NativeChildProcess() {
#if MOCHI_PLATFORM_WINDOWS
  // The child may have exited since the last poll. Keep kill-on-close armed during cancellation.
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  bool const preserve = _preserveDescendantsOnExit.load() && !IsRunning() &&
      SetInformationJobObject(_job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
  if (!preserve) {
    Kill();
  }
  if (_process != nullptr) {
    CloseHandle(_process);
  }
  if (_job != nullptr) {
    // KILL_ON_JOB_CLOSE also covers a failed explicit job termination.
    CloseHandle(_job);
  }
#else
  Kill();
#endif
  _stopOutput.store(true);
  for (auto& thread : _outputThreads) {
    if (thread.joinable()) {
      thread.join();
    }
  }
}

static std::filesystem::path ResolveExecutable(
    std::filesystem::path const& executable,
    Error& error) {
#if MOCHI_PLATFORM_WINDOWS
  auto const filename = executable.filename().native();
  // Win32 paths can end in spaces or periods that are ignored when opening the file.
  std::wstring_view const name =
      std::wstring_view{filename}.substr(0, filename.find_last_not_of(L" .") + 1);
  if (name.size() >= 4) {
    wchar_t const* suffix = name.data() + name.size() - 4;
    MOCHI_ERROR_IF(
        CompareStringOrdinal(suffix, 4, L".bat", 4, TRUE) == CSTR_EQUAL ||
            CompareStringOrdinal(suffix, 4, L".cmd", 4, TRUE) == CSTR_EQUAL,
        error,
        "Windows batch files are not supported as child executables.");
    MOCHI_ERROR_RETURN(error, {});
  }
#endif
  std::error_code code;
  auto path = std::filesystem::absolute(executable, code);
  bool runnable = !code && std::filesystem::is_regular_file(path, code);
#if !MOCHI_PLATFORM_WINDOWS
  runnable = runnable && ::access(path.c_str(), X_OK) == 0;
#endif
  MOCHI_ERROR_IF_NOT(
      runnable, error, "The child executable must be a runnable relative or absolute path.");
  return path;
}

std::unique_ptr<ChildProcess> SpawnChildProcess(ChildProcessOptions const& options, Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  auto containsNull = [](auto const& text) {
    return std::find(text.begin(), text.end(), '\0') != text.end();
  };
  MOCHI_ERROR_IF(options.executable.empty(), error, "Empty child executable path.");
  MOCHI_ERROR_IF(containsNull(options.executable.native()), error, "NUL in child executable path.");
  MOCHI_ERROR_IF(
      containsNull(options.workingDirectory.native()), error, "NUL in child working directory.");
  for (auto const& arg : options.arguments) {
    MOCHI_ERROR_IF(containsNull(arg), error, "NUL in child process argument.");
  }
  for (auto const& [name, value] : options.environment) {
    MOCHI_ERROR_IF(
        name.empty() || name.find('=') != std::string::npos || containsNull(name),
        error,
        "Invalid child environment variable name.");
    MOCHI_ERROR_IF(containsNull(value), error, "NUL in child environment variable value.");
  }
  MOCHI_ERROR_RETURN(error, nullptr);

  std::error_code code;
  MOCHI_ERROR_IF(
      !options.workingDirectory.empty() &&
          !std::filesystem::is_directory(options.workingDirectory, code),
      error,
      "Child process working directory does not exist or is not a directory.");
  MOCHI_ERROR_RETURN(error, nullptr);
  auto child = std::make_unique<NativeChildProcess>();
  child->Start(options, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  return child;
}

void detail::DeliverOutputChunk(
    std::string& pending,
    std::string_view chunk,
    ChildOutputStream stream,
    ChildOutputCallback const& callback) {
  constexpr size_t kMaxLineBytes = 64 * 1024;
  auto incompleteCharacter = [](std::string_view text) {
    size_t start = text.size();
    while (start > 0 && text.size() - start < 3 &&
           (static_cast<unsigned char>(text[start - 1]) & 0xC0) == 0x80) {
      --start;
    }
    if (start == 0) {
      return false;
    }
    auto const lead = static_cast<unsigned char>(text[start - 1]);
    size_t const length = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    return text.size() - start + 1 < length;
  };
  while (!chunk.empty()) {
    bool const extendCharacter = pending.size() >= kMaxLineBytes &&
        (static_cast<unsigned char>(chunk.front()) & 0xC0) == 0x80 && incompleteCharacter(pending);
    bool const extendEnding =
        chunk.front() == '\n' || (chunk.front() == '\r' && pending.size() <= kMaxLineBytes + 3);
    if (pending.size() >= kMaxLineBytes && !extendCharacter && !extendEnding) {
      callback(stream, std::move(pending));
      pending.clear();
    }
    size_t const newline = chunk.find('\n');
    size_t const count = std::min(
        newline == std::string_view::npos ? chunk.size() : newline + 1,
        pending.size() < kMaxLineBytes ? kMaxLineBytes - pending.size() : size_t{1});
    pending.append(chunk.data(), count);
    chunk.remove_prefix(count);
    if (pending.back() == '\n' || pending.size() >= kMaxLineBytes + 5) {
      callback(stream, std::move(pending));
      pending.clear();
    }
  }
}

static void ClosePipe(PipeHandle pipe) {
#if MOCHI_PLATFORM_WINDOWS
  CloseHandle(pipe);
#else
  ::close(pipe);
#endif
}

// A positive count delivers bytes, zero retries, and a negative result ends the stream.
static int ReadOutput(PipeHandle pipe, char* buffer, int capacity, bool stopping) {
#if MOCHI_PLATFORM_WINDOWS
  DWORD available = 0;
  if (!PeekNamedPipe(pipe, nullptr, 0, nullptr, &available, nullptr)) {
    return -1;
  }
  if (available == 0) {
    if (stopping) {
      return -1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return 0;
  }
  DWORD count = 0;
  if (!ReadFile(pipe, buffer, std::min<DWORD>(available, capacity), &count, nullptr) ||
      count == 0) {
    return -1;
  }
  return static_cast<int>(count);
#else
  pollfd ready{.fd = pipe, .events = POLLIN, .revents = 0};
  int const result = ::poll(&ready, 1, stopping ? 0 : 100);
  if (result < 0) {
    return errno == EINTR ? 0 : -1;
  }
  if (result == 0) {
    return stopping ? -1 : 0;
  }
  ssize_t const count = ::read(pipe, buffer, capacity);
  if (count < 0 && errno == EINTR) {
    return 0;
  }
  return count > 0 ? static_cast<int>(count) : -1;
#endif
}

void NativeChildProcess::PumpOutput(
    PipeHandle pipe,
    ChildOutputStream stream,
    ChildOutputCallback callback) {
  MOCHI_DEFER(ClosePipe(pipe));
  std::string pending;
  char buffer[4096];
  // An escaped descendant can hold the writer indefinitely, even after the leader exits.
  int drainReads = 256 * 1024 / sizeof(buffer);
  for (;;) {
    bool const stopping = _stopOutput.load();
    if (stopping && drainReads-- == 0) {
      break;
    }
    int const count = ReadOutput(pipe, buffer, sizeof(buffer), stopping);
    if (count < 0) {
      break;
    }
    if (count > 0) {
      detail::DeliverOutputChunk(pending, {buffer, static_cast<size_t>(count)}, stream, callback);
    }
  }
  if (!pending.empty()) {
    callback(stream, std::move(pending));
  }
}

void NativeChildProcess::Start(ChildProcessOptions const& options, Error& error) {
  auto const executable = ResolveExecutable(options.executable, error);
  MOCHI_ERROR_RETURN(error);
  PipeHandle readEnds[2] = {kInvalidPipe, kInvalidPipe};
  MOCHI_DEFER(for (auto pipe : readEnds) {
    if (pipe != kInvalidPipe) {
      ClosePipe(pipe);
    }
  });
  Launch(options, executable, readEnds, error);
  MOCHI_ERROR_RETURN(error);
  if (options.outputCallback) {
    try {
      for (int i = 0; i < 2; ++i) {
        auto const stream = i == 0 ? ChildOutputStream::Stdout : ChildOutputStream::Stderr;
        _outputThreads[i] = std::thread(
            &NativeChildProcess::PumpOutput, this, readEnds[i], stream, options.outputCallback);
        readEnds[i] = kInvalidPipe;
      }
    } catch (...) {
      MOCHI_ERROR_SET(error, "Failed to start child process output readers.");
      return;
    }
  }
#if MOCHI_PLATFORM_WINDOWS
  _preserveDescendantsOnExit.store(options.preserveDescendantsOnExit);
#endif
}

#if MOCHI_PLATFORM_WINDOWS

void NativeChildProcess::Terminate() noexcept {
  // Both handles remain valid until destruction, after the caller has stopped interrupt handlers.
  _preserveDescendantsOnExit.store(false);
  (void)TerminateJobObject(_job, 1);
}

std::optional<int> NativeChildProcess::WaitForExit(double timeoutSec) {
  if (_exitCode) {
    return _exitCode;
  }
  // INFINITE is reserved. Check before converting to DWORD, including for NaN and infinity.
  double const waitMs = std::ceil(timeoutSec * 1000.0);
  DWORD const timeoutMs = timeoutSec >= 0 && waitMs < static_cast<double>(INFINITE)
      ? static_cast<DWORD>(waitMs)
      : INFINITE;
  // A signaled handle also distinguishes an exit code of 259 from STILL_ACTIVE.
  if (WaitForSingleObject(_process, timeoutMs) != WAIT_OBJECT_0) {
    return std::nullopt;
  }
  DWORD code = 0;
  _exitCode = GetExitCodeProcess(_process, &code) ? static_cast<int>(code) : 1;
  return _exitCode;
}

void NativeChildProcess::Kill() {
  if (_process == nullptr) {
    return;
  }
  // The job may still have live descendants after the leader exits.
  _preserveDescendantsOnExit.store(false);
  bool const terminated = TerminateJobObject(_job, 1) != FALSE;
  if (!_exitCode) {
    bool const requested = terminated || TerminateProcess(_process, 1);
    (void)WaitForExit(requested ? -1.0 : 0.0);
  }
}

static std::wstring Utf8ToWide(std::string_view text, Error& error) {
  if (text.empty()) {
    return {};
  }
  MOCHI_ERROR_IF(
      text.size() > static_cast<size_t>(std::numeric_limits<int>::max()),
      error,
      "Child process launch text is too long.");
  MOCHI_ERROR_RETURN(error, {});
  int const length = static_cast<int>(text.size());
  int const count =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), length, nullptr, 0);
  MOCHI_ERROR_IF(count == 0, error, "Child process launch text is not valid UTF-8.");
  MOCHI_ERROR_RETURN(error, {});
  std::wstring wide(count, L'\0');
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), length, wide.data(), count) !=
      count) {
    MOCHI_ERROR_SET(error, "Failed to convert child process launch text.");
    return {};
  }
  return wide;
}

// Double trailing backslashes and those preceding a literal quote under CRT parsing rules.
static void AppendQuotedArgument(std::wstring& command, std::wstring_view arg) {
  if (!command.empty()) {
    command += L' ';
  }
  command += L'"';
  size_t backslashes = 0;
  for (wchar_t c : arg) {
    if (c == L'\\') {
      ++backslashes;
    } else {
      command.append(c == L'"' ? 2 * backslashes + 1 : backslashes, L'\\');
      command += c;
      backslashes = 0;
    }
  }
  command.append(2 * backslashes, L'\\');
  command += L'"';
}

static std::wstring BuildEnvironment(ChildProcessOptions const& options, Error& error) {
  if (options.environment.empty()) {
    return {};
  }
  LPWCH const inherited = GetEnvironmentStringsW();
  MOCHI_ERROR_IF(
      inherited == nullptr, error, "Failed to read child process inherited environment.");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_DEFER(FreeEnvironmentStringsW(inherited));
  // Windows environment names are case-insensitive and the block must be sorted by name.
  auto less = [](std::wstring const& a, std::wstring const& b) {
    return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
  };
  std::map<std::wstring, std::wstring, decltype(less)> entries(less);
  for (wchar_t const* p = inherited; *p;) {
    std::wstring_view const entry{p};
    p += entry.size() + 1;
    // Per-drive working directories have names such as "=D:".
    size_t const split = entry.find(L'=', 1);
    if (split != std::wstring_view::npos) {
      entries.emplace(entry.substr(0, split), entry.substr(split + 1));
    }
  }
  for (auto const& [name, value] : options.environment) {
    auto wideName = Utf8ToWide(name, error);
    auto wideValue = Utf8ToWide(value, error);
    MOCHI_ERROR_RETURN(error, {});
    entries.insert_or_assign(std::move(wideName), std::move(wideValue));
  }
  std::wstring block;
  for (auto const& [name, value] : entries) {
    block.append(name).append(L"=").append(value);
    block += L'\0';
  }
  // std::wstring supplies the second NUL.
  return block;
}

void NativeChildProcess::Launch(
    ChildProcessOptions const& options,
    std::filesystem::path const& executable,
    PipeHandle (&readEnds)[2],
    Error& error) {
  std::wstring command;
  AppendQuotedArgument(command, options.executable.native());
  for (auto const& arg : options.arguments) {
    auto const wide = Utf8ToWide(arg, error);
    MOCHI_ERROR_RETURN(error);
    AppendQuotedArgument(command, wide);
  }
  auto environment = BuildEnvironment(options, error);
  MOCHI_ERROR_RETURN(error);

  _job = CreateJobObjectW(nullptr, nullptr);
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  if (!_job ||
      !SetInformationJobObject(_job, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
    DWORD const code = GetLastError();
    MOCHI_LOG_VERBOSE("Child process job object: %lu", code);
    MOCHI_ERROR_SET(error, "Failed to configure the child process job object.");
    return;
  }

  SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  HANDLE streams[3]{};
  MOCHI_DEFER(for (HANDLE handle : streams) {
    if (handle != nullptr && handle != INVALID_HANDLE_VALUE) {
      CloseHandle(handle);
    }
  });
  DynamicArray<HANDLE> handles;
  DWORD const ids[] = {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
  for (int i = 0; i < 3; ++i) {
    if (i == 0 && !options.inheritStdin) {
      streams[i] = CreateFileW(
          L"NUL",
          GENERIC_READ,
          FILE_SHARE_READ | FILE_SHARE_WRITE,
          &inheritable,
          OPEN_EXISTING,
          FILE_ATTRIBUTE_NORMAL,
          nullptr);
      if (streams[i] == INVALID_HANDLE_VALUE) {
        MOCHI_ERROR_SET(error, "Failed to open the child process null input device.");
        return;
      }
    } else if (i > 0 && options.outputCallback) {
      HANDLE readEnd;
      HANDLE writeEnd;
      if (!CreatePipe(&readEnd, &writeEnd, &inheritable, 0)) {
        MOCHI_ERROR_SET(error, "Failed to create child process output pipes.");
        return;
      }
      readEnds[i - 1] = readEnd;
      streams[i] = writeEnd;
      if (!SetHandleInformation(readEnd, HANDLE_FLAG_INHERIT, 0)) {
        MOCHI_ERROR_SET(error, "Failed to configure child process output pipes.");
        return;
      }
    } else {
      HANDLE const source = GetStdHandle(ids[i]);
      if (source == nullptr || source == INVALID_HANDLE_VALUE) {
        continue;
      }
      if (!DuplicateHandle(
              GetCurrentProcess(),
              source,
              GetCurrentProcess(),
              &streams[i],
              0,
              TRUE,
              DUPLICATE_SAME_ACCESS)) {
        MOCHI_ERROR_SET(error, "Failed to duplicate child process standard streams.");
        return;
      }
    }
    handles.push_back(streams[i]);
  }

  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  startup.StartupInfo.hStdInput = streams[0];
  startup.StartupInfo.hStdOutput = streams[1];
  startup.StartupInfo.hStdError = streams[2];

  // Assign the job at creation so host death cannot strand an unassigned child.
  // The handle allowlist keeps concurrently launched children from sharing pipe writers.
  SIZE_T bytes = 0;
  (void)InitializeProcThreadAttributeList(nullptr, 2, 0, &bytes);
  DynamicArray<uint64_t> storage((bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
  auto* attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
  if (!InitializeProcThreadAttributeList(attributes, 2, 0, &bytes)) {
    MOCHI_ERROR_SET(error, "Failed to initialize child process attributes.");
    return;
  }
  MOCHI_DEFER(DeleteProcThreadAttributeList(attributes));
  startup.lpAttributeList = attributes;
  if (!UpdateProcThreadAttribute(
          attributes, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, &_job, sizeof(_job), nullptr, nullptr) ||
      (!handles.empty() &&
       !UpdateProcThreadAttribute(
           attributes,
           0,
           PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
           handles.data(),
           handles.size() * sizeof(HANDLE),
           nullptr,
           nullptr))) {
    MOCHI_ERROR_SET(error, "Failed to configure child process attributes.");
    return;
  }
  DWORD flags =
      CREATE_NEW_PROCESS_GROUP | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT;
  if (options.outputCallback && GetConsoleCP() == 0) {
    flags |= CREATE_NO_WINDOW;
  }
  PROCESS_INFORMATION info{};
  if (!CreateProcessW(
          executable.c_str(),
          command.data(),
          nullptr,
          nullptr,
          !handles.empty(),
          flags,
          environment.empty() ? nullptr : environment.data(),
          options.workingDirectory.empty() ? nullptr : options.workingDirectory.c_str(),
          &startup.StartupInfo,
          &info)) {
    DWORD const code = GetLastError();
    MOCHI_LOG_VERBOSE("CreateProcessW: %lu", code);
    MOCHI_ERROR_SET(error, "Windows failed to start the child process.");
    return;
  }
  _process = info.hProcess;
  _pid = info.dwProcessId;
  CloseHandle(info.hThread);
}

#else // POSIX (Linux and macOS)

void NativeChildProcess::Terminate() noexcept {
  int const savedErrno = errno;
  _terminationsInFlight.fetch_add(1);
  pid_t const pid = _signalPid.load();
  if (pid > 0) {
    // The leader can leave the original group. Never target its new group.
    (void)kill(-pid, SIGKILL);
    (void)kill(pid, SIGKILL);
  }
  _terminationsInFlight.fetch_sub(1);
  errno = savedErrno;
}

void NativeChildProcess::DisarmTermination() noexcept {
  _signalPid.store(0);
  // A signal handler that saw the reserved PID must finish before it can be reused.
  while (_terminationsInFlight.load() != 0) {
    std::this_thread::yield();
  }
}

static bool WaitForEvent(pid_t pid, int flags, siginfo_t& info) {
  int result = 0;
  do {
    info = {};
    result = waitid(P_PID, static_cast<id_t>(pid), &info, flags);
  } while (result < 0 && errno == EINTR);
  return result == 0;
}

static int ExitCode(siginfo_t const& info) {
  return info.si_code == CLD_EXITED ? info.si_status : 128 + info.si_status;
}

std::optional<int> NativeChildProcess::WaitForExit(double timeoutSec) {
  if (_exitCode) {
    return _exitCode;
  }
  using Clock = std::chrono::steady_clock;
  using Seconds = std::chrono::duration<double>;
  bool const timed = timeoutSec >= 0;
  auto const deadline = Clock::now() + Seconds(timeoutSec);
  // WNOWAIT reserves the leader's PID until Kill has retired the whole group.
  int const flags = WEXITED | WSTOPPED | WNOWAIT | (timed ? WNOHANG : 0);
  for (;;) {
    siginfo_t info{};
    if (!WaitForEvent(_pid, flags, info)) {
      DisarmTermination();
      _exitCode = 1;
      return _exitCode;
    }
    if (info.si_pid != 0) {
      if (info.si_code != CLD_STOPPED) {
        _exitCode = ExitCode(info);
        return _exitCode;
      }
      // A resume and a new stop can race with the peek. Act on the stop actually consumed.
      if (WaitForEvent(_pid, WSTOPPED | WNOHANG, info) && info.si_pid != 0 &&
          (info.si_status == SIGTTIN || info.si_status == SIGTTOU)) {
        Kill();
        _exitCode = 128 + info.si_status;
        return _exitCode;
      }
    }
    if (timed) {
      auto const remaining = deadline - Clock::now();
      if (remaining <= Seconds::zero()) {
        return std::nullopt;
      }
      // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
      std::this_thread::sleep_for(std::min<Seconds>(remaining, std::chrono::milliseconds(5)));
    }
  }
}

void NativeChildProcess::Kill() {
  if (_signalPid.load() == 0) {
    return;
  }
  Terminate();
  if (!_exitCode) {
    siginfo_t info{};
    if (!WaitForEvent(_pid, WEXITED | WNOWAIT, info)) {
      DisarmTermination();
      _exitCode = 1;
      return;
    }
    _exitCode = ExitCode(info);
  }
  DisarmTermination();
  // Sweep once more after the leader can no longer spawn descendants, then release its PID.
  (void)kill(-_pid, SIGKILL);
  while (waitpid(_pid, nullptr, 0) < 0 && errno == EINTR) {
  }
}

static bool CreateOutputPipe(int& readEnd, int& writeEnd) {
  int fds[2];
#if MOCHI_PLATFORM_MACOS
  if (::pipe(fds) != 0) {
#else
  if (::pipe2(fds, O_CLOEXEC) != 0) {
#endif
    return false;
  }
  // Keep pipe ends above stdio even when the parent has closed one of its standard streams.
  for (int& fd : fds) {
    if (fd < 3) {
      int const replacement = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
      ::close(fd);
      fd = replacement;
    }
#if MOCHI_PLATFORM_MACOS
    else if (::fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) {
      ::close(fd);
      fd = -1;
    }
#endif
  }
  readEnd = fds[0];
  writeEnd = fds[1];
  return readEnd >= 0 && writeEnd >= 0;
}

void NativeChildProcess::Launch(
    ChildProcessOptions const& options,
    std::filesystem::path const& executable,
    PipeHandle (&readEnds)[2],
    Error& error) {
  // posix_spawn takes mutable pointers but does not modify the argument strings.
  DynamicArray<char*> argv;
  argv.reserve(isize(options.arguments) + 2);
  argv.push_back(const_cast<char*>(options.executable.c_str()));
  for (auto const& arg : options.arguments) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

#if MOCHI_PLATFORM_MACOS
  char** envp = *_NSGetEnviron();
#else
  char** envp = environ;
#endif
  DynamicArray<std::string> overrides;
  DynamicArray<char*> environment;
  if (!options.environment.empty()) {
    for (char** entry = envp; entry && *entry; ++entry) {
      std::string_view const value{*entry};
      auto const name = value.substr(0, value.find('='));
      if (options.environment.count(std::string{name}) == 0) {
        environment.push_back(*entry);
      }
    }
    overrides.reserve(isize(options.environment));
    for (auto const& [name, value] : options.environment) {
      auto& entry = overrides.push_back();
      entry.reserve(name.size() + 1 + value.size());
      entry.append(name).append("=").append(value);
      environment.push_back(entry.data());
    }
    environment.push_back(nullptr);
    envp = environment.data();
  }

  // Reset inherited signal dispositions and masks and start a separate process group.
  posix_spawnattr_t attr;
  MOCHI_ERROR_IF(
      posix_spawnattr_init(&attr) != 0, error, "Failed to initialize child process attributes.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_DEFER(posix_spawnattr_destroy(&attr));
  sigset_t defaultSignals;
  sigset_t emptyMask;
  short flags = POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK;
#if MOCHI_PLATFORM_MACOS
  flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
  if (sigfillset(&defaultSignals) != 0 || sigemptyset(&emptyMask) != 0 ||
      posix_spawnattr_setpgroup(&attr, 0) != 0 ||
      posix_spawnattr_setsigdefault(&attr, &defaultSignals) != 0 ||
      posix_spawnattr_setsigmask(&attr, &emptyMask) != 0 ||
      posix_spawnattr_setflags(&attr, flags) != 0) {
    MOCHI_ERROR_SET(error, "Failed to configure child process attributes.");
    return;
  }

  posix_spawn_file_actions_t actions;
  MOCHI_ERROR_IF(
      posix_spawn_file_actions_init(&actions) != 0,
      error,
      "Failed to initialize child process file actions.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_DEFER(posix_spawn_file_actions_destroy(&actions));
  bool actionsOk = true;
#if MOCHI_PLATFORM_MACOS
  // Another launch's pipe() can briefly occupy a closed standard descriptor.
  static std::mutex spawnMutex;
  std::lock_guard lock(spawnMutex);
  for (int fd : {STDIN_FILENO, STDOUT_FILENO, STDERR_FILENO}) {
    int const fdFlags = ::fcntl(fd, F_GETFD);
    if (fdFlags >= 0 && (fdFlags & FD_CLOEXEC) == 0) {
      actionsOk = actionsOk && posix_spawn_file_actions_addinherit_np(&actions, fd) == 0;
    }
  }
#endif
  if (!options.inheritStdin) {
    actionsOk = actionsOk &&
        posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) == 0;
  }
  int writeEnds[2] = {-1, -1};
  MOCHI_DEFER(for (int fd : writeEnds) {
    if (fd >= 0) {
      ::close(fd);
    }
  });
  if (options.outputCallback) {
    for (int i = 0; i < 2; ++i) {
      if (!CreateOutputPipe(readEnds[i], writeEnds[i])) {
        MOCHI_ERROR_SET(error, "Failed to create child process output pipes.");
        return;
      }
      int const target = i == 0 ? STDOUT_FILENO : STDERR_FILENO;
      actionsOk = actionsOk &&
          posix_spawn_file_actions_adddup2(&actions, writeEnds[i], target) == 0 &&
          posix_spawn_file_actions_addclose(&actions, readEnds[i]) == 0 &&
          posix_spawn_file_actions_addclose(&actions, writeEnds[i]) == 0;
    }
  }
  if (actionsOk && !options.workingDirectory.empty()) {
#if defined(__APPLE__) || \
    (defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 29)))
    actionsOk =
        posix_spawn_file_actions_addchdir_np(&actions, options.workingDirectory.c_str()) == 0;
#else
    // This libc has no addchdir action: refuse rather than silently ignoring the
    // requested directory.
    MOCHI_ERROR_SET(error, "Child process working directory is not supported on this platform.");
    return;
#endif
  }
#if defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 34)
  actionsOk = actionsOk && posix_spawn_file_actions_addclosefrom_np(&actions, 3) == 0;
#endif
#endif
  MOCHI_ERROR_IF_NOT(actionsOk, error, "Failed to configure the child process launch.");
  MOCHI_ERROR_RETURN(error);
  pid_t pid = -1;
  int const spawnResult = posix_spawn(&pid, executable.c_str(), &actions, &attr, argv.data(), envp);
  if (spawnResult != 0) {
    MOCHI_LOG_VERBOSE(
        "posix_spawn: %s", std::error_code(spawnResult, std::generic_category()).message().c_str());
    MOCHI_ERROR_SET(error, "The OS failed to start the child process.");
    return;
  }
  _pid = pid;
  _signalPid.store(pid);
}

#endif // MOCHI_PLATFORM_WINDOWS

} // namespace mochi

#else // !MOCHI_CHILD_PROCESS_SUPPORTED

std::unique_ptr<mochi::ChildProcess> mochi::SpawnChildProcess(
    ChildProcessOptions const&,
    Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_SET(error, "Launching child processes is unsupported on this platform.");
  return nullptr;
}

#endif // MOCHI_CHILD_PROCESS_SUPPORTED

int64_t mochi::CurrentProcessId() {
#if MOCHI_PLATFORM_WINDOWS
  return _getpid();
#else
  return getpid();
#endif
}
