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

#include "agent_session.h"

#include <mochi_core/utils/string_utils.h>
#include <mochi_debugger/lib/terminal.h>
#include <simple_reflection/simple_reflection_console.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace mochi;
using namespace mochi::dbg;

static constexpr size_t kHistoryBytes = 1024 * 1024;
static constexpr uint64_t kMaxJsonInteger = (uint64_t{1} << 53) - 1;

static picojson::value JsonText(std::string_view text) {
  return {std::string(text)};
}

static picojson::value JsonNumber(uint64_t number) {
  return {static_cast<double>(number)};
}

// Child streams can contain arbitrary bytes. Replace invalid UTF-8 before writing the record.
static std::string AsValidUtf8(std::string_view text) {
  std::string output;
  output.reserve(text.size());
  while (!text.empty()) {
    auto const lead = static_cast<unsigned char>(text[0]);
    size_t const count = lead < 0x80 ? 1
        : lead < 0xC2                ? 0
        : lead < 0xE0                ? 2
        : lead < 0xF0                ? 3
        : lead <= 0xF4               ? 4
                                     : 0;
    bool valid = count != 0 && count <= text.size();
    if (valid && count >= 2) {
      auto const second = static_cast<unsigned char>(text[1]);
      valid = (lead != 0xE0 || second >= 0xA0) && (lead != 0xED || second < 0xA0) &&
          (lead != 0xF0 || second >= 0x90) && (lead != 0xF4 || second < 0x90);
      for (size_t i = 1; valid && i < count; ++i) {
        valid = (static_cast<unsigned char>(text[i]) & 0xC0) == 0x80;
      }
    }
    if (valid) {
      output += text.substr(0, count);
      text.remove_prefix(count);
    } else {
      output += "\xEF\xBF\xBD";
      text.remove_prefix(1);
    }
  }
  return output;
}

static void WriteRecord(picojson::object const& record) {
  auto const line = AsValidUtf8(picojson::value(record).serialize());
  std::fwrite(line.data(), 1, line.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

static void WriteReply(picojson::value value, std::string_view error = {}) {
  picojson::object reply;
  if (error.empty() || !value.is<picojson::null>()) {
    reply.emplace("value", std::move(value));
  }
  if (!error.empty()) {
    reply.emplace("error", JsonText(error));
  }
  WriteRecord(reply);
}

static bool ParseJson(std::string_view text, picojson::value& value) {
  try {
    picojson::default_parse_context context(&value);
    picojson::input input(text.begin(), text.end());
    if (!picojson::_parse(context, input)) {
      return false;
    }
    input.skip_ws();
    return input.getc() == -1;
  } catch (std::overflow_error const&) {
    return false;
  }
}

static std::optional<uint64_t> ParseCursorOrLimit(std::string_view text) {
  uint64_t number = 0;
  auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
  if (error != std::errc{} || end != text.data() + text.size() || number > kMaxJsonInteger) {
    return std::nullopt;
  }
  return number;
}

void AgentSession::CaptureLog(
    std::string_view source,
    LogChannel level,
    std::string_view text,
    char const* file,
    int line) {
  Capture(
      {.source = std::string(source),
       .text = std::string(text),
       .file = file ? file : "",
       .line = line,
       .level = level});
}

void AgentSession::CaptureOutput(
    std::string_view source,
    std::string_view stream,
    std::string text) {
  Capture({.source = std::string(source), .text = std::move(text), .stream = std::string(stream)});
}

void AgentSession::Capture(LogRecord record) {
  auto const size = [](LogRecord const& value) {
    return sizeof(LogRecord) + value.source.size() + value.text.size() + value.file.size() +
        value.stream.size();
  };
  if (size(record) > kHistoryBytes) {
    record.text =
        record.text.substr(record.text.size() - std::min(record.text.size(), kHistoryBytes / 2));
    record.file = record.file.substr(0, std::min(record.file.size(), kHistoryBytes / 4));
    record.truncated = true;
  }
  _history.Mutate([&](LogHistory& history) {
    record.sequence = history.nextSequence++;
    auto const bytes = size(record);
    while (history.bytes + bytes > kHistoryBytes) {
      history.bytes -= size(history.records.front());
      history.records.pop_front();
    }
    history.bytes += bytes;
    history.records.push_back(std::move(record));
  });
}

picojson::object AgentSession::ReadLogs(LogQuery const& query) const {
  uint64_t const after = query.after.value_or(0);
  std::deque<LogRecord> records;
  uint64_t cursor = after;
  bool evicted = false;
  _history.Read([&](LogHistory const& history) {
    evicted = !history.records.empty() && history.records.front().sequence > after + 1;
    for (auto const& record : history.records) {
      if (record.sequence <= after) {
        continue;
      }
      cursor = record.sequence;
      if ((!query.source.empty() && record.source != query.source) ||
          (!query.stream.empty() && record.stream != query.stream)) {
        continue;
      }
      if (records.size() == query.limit) {
        records.pop_front();
      }
      records.push_back(record);
      if (query.after && records.size() == query.limit) {
        break;
      }
    }
  });

  picojson::array items;
  for (auto const& record : records) {
    picojson::object item{
        {"sequence", JsonNumber(record.sequence)},
        {"source", JsonText(record.source)},
        {"text", JsonText(record.text)}};
    if (record.level) {
      item["level"] = JsonText(SReflect::EnumToString(*record.level));
    }
    if (!record.stream.empty()) {
      item["stream"] = JsonText(record.stream);
    }
    if (record.truncated) {
      item["truncated"] = picojson::value(true);
    }
    if (!record.file.empty()) {
      item["file"] = JsonText(record.file);
      item["line"] = picojson::value(static_cast<double>(record.line));
    }
    items.emplace_back(item);
  }
  return {
      {"records", picojson::value(items)},
      {"cursor", JsonNumber(cursor)},
      {"evicted", picojson::value(evicted)}};
}

void AgentSession::ReplyToLogs(std::string_view args) const {
  auto const tokens = Split(args, " \t\r\n");
  if (tokens.size() % 2 != 0) {
    WriteReply({}, "Usage: logs [--source NAME] [--stream NAME] [--after CURSOR] [--limit N]");
    return;
  }
  LogQuery query;
  for (size_t i = 0; i < tokens.size(); i += 2) {
    auto const name = tokens[i];
    auto const value = tokens[i + 1];
    if (name == "--source") {
      query.source = value;
    } else if (name == "--stream") {
      query.stream = value;
    } else if (name == "--after") {
      query.after = ParseCursorOrLimit(value);
      if (!query.after) {
        WriteReply({}, "--after must be a nonnegative JSON-safe integer");
        return;
      }
    } else if (name == "--limit") {
      query.limit = ParseCursorOrLimit(value).value_or(0);
      if (query.limit == 0 || query.limit > 1000) {
        WriteReply({}, "--limit must be between 1 and 1000");
        return;
      }
    } else {
      WriteReply({}, "Unknown logs option: " + std::string(name));
      return;
    }
  }
  WriteReply(picojson::value(ReadLogs(query)));
}

void AgentSession::Ready(bool connected) {
  WriteRecord(
      {{"type", JsonText("ready")},
       {"version", JsonNumber(1)},
       {"connected", picojson::value(connected)}});
}

void AgentSession::StartupFailed(std::string_view reason) {
  auto logs = ReadLogs({.limit = 10});
  auto& tail = logs.at("records").get<picojson::array>();
  constexpr size_t kStartupRecordBytes = 512;
  for (auto& record : tail) {
    auto& object = record.get<picojson::object>();
    auto& text = object.at("text").get<std::string>();
    if (text.size() > kStartupRecordBytes) {
      text.erase(0, text.size() - kStartupRecordBytes);
      object["truncated"] = picojson::value(true);
    }
  }
  WriteRecord(
      {{"type", JsonText("startup-error")},
       {"message", JsonText(reason)},
       {"logs", picojson::value(tail)}});
}

std::optional<std::string> AgentSession::ReadCommand(std::function<bool()> const& shouldStop) {
  std::string line;
  while (shouldStop ? Terminal::ReadInputLine(line, shouldStop)
                    : bool(std::getline(std::cin, line))) {
    auto const text = Trim(line);
    auto const firstWord = text.substr(0, text.find_first_of(" \t\r\n"));
    if (firstWord != "logs") {
      return line;
    }
    ReplyToLogs(text.substr(firstWord.size()));
  }
  return std::nullopt;
}

void AgentSession::Reply(protocol::CommandReply const& reply) {
  picojson::value value;
  if (reply.listing) {
    picojson::value entries;
    auto const listing = SReflect::ToJsonString(*reply.listing, false);
    if (!ParseJson(listing, entries) || !entries.is<picojson::array>()) {
      WriteReply({}, "Could not encode the directory listing");
      return;
    }
    value = picojson::value(
        picojson::object{{"path", JsonText(reply.path)}, {"entries", std::move(entries)}});
  } else if (!reply.output.empty()) {
    if (!ParseJson(reply.output, value)) {
      value = JsonText(reply.output);
    }
  }
  WriteReply(std::move(value), reply.error);
}
