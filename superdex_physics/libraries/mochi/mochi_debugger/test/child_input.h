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

#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/defer.h>

#include <gtest/gtest.h>

#include <fcntl.h>
#include <cerrno>
#include <string_view>
#include <utility>

#if MOCHI_PLATFORM_WINDOWS
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace mochi::test {

// Redirect stdin for the scope of a test so children inherit only the read end of a pipe.
// Set up the redirect before starting any concurrent launches.
class ChildInput {
 public:
  ChildInput() : _redirected(Redirect()) {}
  MOCHI_DECLARE_NO_COPY_NO_MOVE(ChildInput);

  ~ChildInput() {
    Close();
#if MOCHI_PLATFORM_WINDOWS
    if (_reader >= 0) {
      SetStdHandle(STD_INPUT_HANDLE, _previous);
      _close(_reader);
    }
#else
    if (_previous >= 0) {
      if (_redirected) {
        EXPECT_EQ(STDIN_FILENO, dup2(_previous, STDIN_FILENO));
        EXPECT_EQ(0, fcntl(STDIN_FILENO, F_SETFD, _flags));
      }
      close(_previous);
    } else if (_redirected) {
      close(STDIN_FILENO);
    }
#endif
  }

  bool IsOpen() const {
    return _redirected && _writer >= 0;
  }

  void Write(std::string_view text) const {
#if MOCHI_PLATFORM_WINDOWS
    EXPECT_EQ(text.size(), _write(_writer, text.data(), static_cast<unsigned>(text.size())));
#else
    EXPECT_EQ(text.size(), write(_writer, text.data(), text.size()));
#endif
  }

  void Close() {
    if (_writer >= 0) {
#if MOCHI_PLATFORM_WINDOWS
      _close(std::exchange(_writer, -1));
#else
      close(std::exchange(_writer, -1));
#endif
    }
  }

 private:
  bool Redirect() {
#if MOCHI_PLATFORM_WINDOWS
    int fds[2];
    if (_pipe(fds, 4096, _O_BINARY | _O_NOINHERIT) != 0) {
      return false;
    }
    _reader = fds[0];
    _writer = fds[1];
    _previous = GetStdHandle(STD_INPUT_HANDLE);
    return SetStdHandle(STD_INPUT_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(_reader))) !=
        FALSE;
#else
    _flags = fcntl(STDIN_FILENO, F_GETFD);
    if (_flags >= 0) {
      _previous = fcntl(STDIN_FILENO, F_DUPFD_CLOEXEC, 3);
      if (_previous < 0) {
        return false;
      }
    } else if (errno != EBADF) {
      return false;
    }
    int fds[2];
    if (pipe(fds) != 0) {
      return false;
    }
    _writer = fds[1];
    if (fcntl(_writer, F_SETFD, FD_CLOEXEC) < 0) {
      close(fds[0]);
      return false;
    }
    if (fds[0] == STDIN_FILENO) {
      return true;
    }
    MOCHI_DEFER(close(fds[0]));
    return dup2(fds[0], STDIN_FILENO) == STDIN_FILENO;
#endif
  }

  int _writer = -1;
#if MOCHI_PLATFORM_WINDOWS
  int _reader = -1;
  HANDLE _previous = nullptr;
#else
  int _previous = -1;
  int _flags = -1;
#endif
  bool const _redirected;
};

} // namespace mochi::test
