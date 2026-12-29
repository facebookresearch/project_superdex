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

#include <mochi_core/utils/guarded.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/dbg/protocol.h>
#include <picojson/picojson.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace mochi::dbg {

class AgentSession {
 public:
  void CaptureLog(
      std::string_view source,
      LogChannel level,
      std::string_view text,
      char const* file,
      int line);
  void CaptureOutput(std::string_view source, std::string_view stream, std::string text);
  void Ready(bool connected);
  void StartupFailed(std::string_view reason);
  std::optional<std::string> ReadCommand(std::function<bool()> const& shouldStop = {});
  void Reply(protocol::CommandReply const& reply);

 private:
  struct LogRecord {
    uint64_t sequence = 0;
    std::string source;
    std::string text;
    std::string file{};
    int line = 0;
    std::optional<LogChannel> level = std::nullopt;
    std::string stream{};
    bool truncated = false;
  };

  struct LogHistory {
    std::deque<LogRecord> records;
    uint64_t nextSequence = 1;
    size_t bytes = 0;
  };

  struct LogQuery {
    std::optional<uint64_t> after{};
    uint64_t limit = 30;
    std::string_view source{};
    std::string_view stream{};
  };

  void Capture(LogRecord record);
  picojson::object ReadLogs(LogQuery const& query) const;
  void ReplyToLogs(std::string_view args) const;
  Guarded<LogHistory> _history;
};

} // namespace mochi::dbg
