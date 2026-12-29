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

#include <mochi_debugger/lib/executable_path.h>

#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>

#include <cstdlib>
#include <filesystem>
#include <system_error>

#if MOCHI_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace mochi::dbg {

bool IsBuckExecutable(std::string_view executable) {
  auto const name = std::filesystem::u8path(executable).filename();
  auto const stem = name.stem();
  auto const extension = name.extension();
#if MOCHI_PLATFORM_WINDOWS
  auto const same = [](std::filesystem::path const& path, wchar_t const* text) {
    return CompareStringOrdinal(path.c_str(), -1, text, -1, TRUE) == CSTR_EQUAL;
  };
  return (same(stem, L"buck") || same(stem, L"buck2")) &&
      (extension.empty() || same(extension, L".exe"));
#else
  return (stem == "buck" || stem == "buck2") && (extension.empty() || extension == ".exe");
#endif
}

std::string_view BuckRunCommandError(Span<std::string const> args) {
  if (args.size() < 2 || args[1] != "run") {
    return "Only buck run or buck2 run can be used to launch a Buck target";
  }
  for (int i = 2; i < isize(args) && args[i] != "--"; ++i) {
    if (args[i] == "--emit-shell" || args[i] == "--command-args-file" ||
        args[i].starts_with("--command-args-file=")) {
      return "Buck must execute the target to debug it. Command export options are unsupported";
    }
  }
  return {};
}

static std::filesystem::path FindRunnable(std::filesystem::path const& path) {
  std::error_code code;
  auto candidate = std::filesystem::absolute(path, code);
  if (code || !std::filesystem::is_regular_file(candidate, code)) {
    return {};
  }
#if !MOCHI_PLATFORM_WINDOWS
  if (::access(candidate.c_str(), X_OK) != 0) {
    return {};
  }
#endif
  return candidate;
}

static std::filesystem::path FindOnPath(std::filesystem::path const& name) {
#if MOCHI_PLATFORM_WINDOWS
  auto const* path = _wgetenv(L"PATH");
  constexpr wchar_t separator = L';';
#else
  auto const* path = std::getenv("PATH");
  constexpr char separator = ':';
#endif
  if (!path) {
    return {};
  }

  using PathView = std::basic_string_view<std::filesystem::path::value_type>;
  PathView remaining{path};
  while (!remaining.empty()) {
    auto const end = remaining.find(separator);
    auto directory = remaining.substr(0, end);
#if MOCHI_PLATFORM_WINDOWS
    if (directory.size() >= 2 && directory.front() == L'"' && directory.back() == L'"') {
      directory = directory.substr(1, directory.size() - 2);
    }
#endif
    if (!directory.empty()) {
      auto candidate = FindRunnable(std::filesystem::path{directory} / name);
      if (!candidate.empty()) {
        return candidate;
      }
    }
    if (end == PathView::npos) {
      break;
    }
    remaining.remove_prefix(end + 1);
  }
  return {};
}

std::string ResolveLaunchExecutable(std::string const& executable, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  auto name = std::filesystem::u8path(executable);
  if (name.empty() || name.has_parent_path()) {
    return executable;
  }
#if MOCHI_PLATFORM_WINDOWS
  // A regular file such as BUCK can match an extensionless name on Windows.
  if (name.extension().empty()) {
    name += L".exe";
  }
  bool const isBuckAlias =
      CompareStringOrdinal(name.c_str(), -1, L"buck.exe", -1, TRUE) == CSTR_EQUAL;
#else
  bool const isBuckAlias = name == "buck";
#endif

  auto resolved = FindRunnable(name);
  if (resolved.empty()) {
    resolved = FindOnPath(name);
  }
  if (resolved.empty() && isBuckAlias) {
#if MOCHI_PLATFORM_WINDOWS
    resolved = FindOnPath(L"buck2.exe");
#else
    resolved = FindOnPath("buck2");
#endif
  }
  if (resolved.empty()) {
    MOCHI_ERROR_SET(error, "Executable was not found in the current directory or on PATH.");
    return {};
  }
  auto const utf8 = resolved.u8string();
  return {utf8.begin(), utf8.end()};
}

} // namespace mochi::dbg
