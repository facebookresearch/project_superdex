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

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_physics/dbg/protocol.h>

#include <picojson/picojson.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

using namespace mochi;
using namespace mochi::dbg;

static DynamicArray<std::string> SplitLines(std::string const& text) {
  DynamicArray<std::string> lines;
  std::string current;
  std::istringstream stream(text);
  while (std::getline(stream, current)) {
    lines.push_back(current);
  }
  return lines;
}

static picojson::value ParseJsonLine(std::string const& line) {
  picojson::value value;
  std::istringstream stream(line);
  std::string const error = picojson::parse(value, stream);
  EXPECT_TRUE(error.empty()) << error << ": " << line;
  return value;
}

static std::optional<std::string>
ReadCommandWithInput(AgentSession& session, std::string const& input, std::string& captured) {
  std::istringstream fake(input);
  auto* previous = std::cin.rdbuf(fake.rdbuf());
  ::testing::internal::CaptureStdout();
  auto command = session.ReadCommand();
  captured = ::testing::internal::GetCapturedStdout();
  std::cin.rdbuf(previous);
  std::cin.clear();
  return command;
}

static picojson::object ReadLogs(AgentSession& session, std::string const& command = "logs\n") {
  std::string captured;
  EXPECT_FALSE(ReadCommandWithInput(session, command, captured).has_value());
  EXPECT_EQ(1, std::ranges::count(captured, '\n'));
  auto reply = ParseJsonLine(captured);
  return std::move(reply.get<picojson::object>().at("value").get<picojson::object>());
}

TEST(AgentSession, ReadyWritesReadyRecord) {
  AgentSession session;
  ::testing::internal::CaptureStdout();
  session.Ready(true);
  std::string const output = ::testing::internal::GetCapturedStdout();

  auto const lines = SplitLines(output);
  ASSERT_EQ(1, lines.size());
  picojson::value const value = ParseJsonLine(lines[0]);
  auto const& record = value.get<picojson::object>();
  EXPECT_EQ("ready", record.at("type").get<std::string>());
  EXPECT_EQ(1, record.at("version").get<double>());
  EXPECT_TRUE(record.at("connected").get<bool>());
}

TEST(AgentSession, LogsRoundTripFiltersAndLimits) {
  AgentSession session;
  session.CaptureLog("a", LogChannel::Info, "first\nline two", "f.cpp", 10);
  session.CaptureOutput("a", "out", "streamed");
  session.CaptureLog("b", LogChannel::Warning, "second", "", 0);

  std::string captured;
  auto command = ReadCommandWithInput(session, "logs\nnext\n", captured);
  ASSERT_TRUE(command.has_value());
  EXPECT_EQ("next", *command);
  auto const lines = SplitLines(captured);
  ASSERT_EQ(1, lines.size());
  auto const reply = ParseJsonLine(lines[0]);
  auto const& logs = reply.get<picojson::object>().at("value").get<picojson::object>();
  auto const& records = logs.at("records").get<picojson::array>();
  ASSERT_EQ(3, records.size());
  auto const& first = records[0].get<picojson::object>();
  auto const& second = records[1].get<picojson::object>();
  EXPECT_EQ("first\nline two", first.at("text").get<std::string>());
  EXPECT_EQ("Info", first.at("level").get<std::string>());
  EXPECT_EQ("f.cpp", first.at("file").get<std::string>());
  EXPECT_EQ("streamed", second.at("text").get<std::string>());
  EXPECT_EQ("out", second.at("stream").get<std::string>());
  EXPECT_EQ(3, logs.at("cursor").get<double>());
  EXPECT_FALSE(logs.at("evicted").get<bool>());

  auto const filtered = ReadLogs(session, "logs --source a\n");
  EXPECT_EQ(2, filtered.at("records").get<picojson::array>().size());

  auto const paged = ReadLogs(session, "logs --after 1 --limit 1\n");
  auto const& page = paged.at("records").get<picojson::array>();
  ASSERT_EQ(1, page.size());
  EXPECT_EQ(2, page[0].get<picojson::object>().at("sequence").get<double>());
  EXPECT_EQ(2, paged.at("cursor").get<double>());
}

TEST(AgentSession, LogsRejectsBadOptions) {
  AgentSession session;
  std::string captured;
  auto command = ReadCommandWithInput(
      session,
      "logs --source\n"
      "logs --bogus x\n"
      "logs --after xyz\n"
      "logs --after 9007199254740993\n"
      "logs --limit 0\n"
      "logs --limit 5000\n"
      "logs --limit abc\n"
      "next\n",
      captured);
  ASSERT_TRUE(command.has_value());
  EXPECT_EQ("next", *command);

  auto const lines = SplitLines(captured);
  ASSERT_EQ(7, lines.size());
  char const* fragments[] = {
      "Usage: logs",
      "Unknown logs option: --bogus",
      "--after must be a nonnegative JSON-safe integer",
      "--after must be a nonnegative JSON-safe integer",
      "--limit must be between 1 and 1000",
      "--limit must be between 1 and 1000",
      "--limit must be between 1 and 1000",
  };
  for (size_t i = 0; i < lines.size(); ++i) {
    picojson::value const reply = ParseJsonLine(lines[i]);
    auto const& object = reply.get<picojson::object>();
    ASSERT_TRUE(object.contains("error")) << lines[i];
    std::string const message = object.at("error").get<std::string>();
    EXPECT_NE(std::string::npos, message.find(fragments[i])) << lines[i];
  }
}

TEST(AgentSession, InvalidUtf8IsSanitized) {
  AgentSession session;
  std::string const text = std::string("caf\xC3\xA9 ok \xFF\xFE \xC3\x28 end \xE2\x82");
  session.CaptureOutput("s", "", text);

  auto const logs = ReadLogs(session);
  auto const& records = logs.at("records").get<picojson::array>();
  ASSERT_EQ(1, records.size());
  auto const& entry = records[0].get<picojson::object>();
  std::string const roundTripped = entry.at("text").get<std::string>();
  // Keep the valid UTF-8 in "café" (coffee) and replace each invalid byte.
  EXPECT_EQ(
      "caf\xC3\xA9 ok \xEF\xBF\xBD\xEF\xBF\xBD \xEF\xBF\xBD( end \xEF\xBF\xBD\xEF\xBF\xBD",
      roundTripped);
}

TEST(AgentSession, TruncatesOversizedRecord) {
  AgentSession session;
  session.CaptureOutput("s", "", std::string(1200 * 1024, 'y'));

  auto const logs = ReadLogs(session);
  auto const& records = logs.at("records").get<picojson::array>();
  ASSERT_EQ(1, records.size());
  auto const& record = records[0].get<picojson::object>();
  EXPECT_TRUE(record.at("truncated").get<bool>());
  size_t const textSize = record.at("text").get<std::string>().size();
  EXPECT_EQ(static_cast<size_t>(512) * 1024, textSize);
}

TEST(AgentSession, EvictsOldestWhenHistoryExceedsLimit) {
  AgentSession session;
  for (int i = 0; i < 150; ++i) {
    session.CaptureOutput("s", "", std::string(8 * 1024, static_cast<char>('a' + i % 26)));
  }

  auto const logs = ReadLogs(session, "logs --limit 5\n");
  auto const& records = logs.at("records").get<picojson::array>();
  ASSERT_EQ(5, records.size());
  EXPECT_TRUE(logs.at("evicted").get<bool>());
  EXPECT_EQ(150, logs.at("cursor").get<double>());
  auto const& oldest = records.front().get<picojson::object>();
  EXPECT_EQ(146, oldest.at("sequence").get<double>());
}

TEST(AgentSession, StartupFailedTruncatesLongTail) {
  AgentSession session;
  session.CaptureLog("svc", LogChannel::Error, std::string(600, 'a'), "file.cpp", 7);

  ::testing::internal::CaptureStdout();
  session.StartupFailed("boom");
  std::string const output = ::testing::internal::GetCapturedStdout();

  auto const lines = SplitLines(output);
  ASSERT_EQ(1, lines.size());
  picojson::value const value = ParseJsonLine(lines[0]);
  auto const& record = value.get<picojson::object>();
  EXPECT_EQ("startup-error", record.at("type").get<std::string>());
  EXPECT_EQ("boom", record.at("message").get<std::string>());
  auto const& logs = record.at("logs").get<picojson::array>();
  ASSERT_EQ(1, logs.size());
  auto const& entry = logs[0].get<picojson::object>();
  size_t const textSize = entry.at("text").get<std::string>().size();
  EXPECT_EQ(static_cast<size_t>(512), textSize);
  EXPECT_TRUE(entry.at("truncated").get<bool>());
}

TEST(AgentSession, ReplyEncodesValueOrError) {
  AgentSession session;
  ::testing::internal::CaptureStdout();
  {
    protocol::CommandReply reply;
    reply.output = "{\"a\": 1}";
    session.Reply(reply);
  }
  {
    protocol::CommandReply reply;
    reply.output = "plain";
    session.Reply(reply);
  }
  {
    protocol::CommandReply reply;
    reply.output = "{\"a\": 1} trailing";
    session.Reply(reply);
  }
  {
    protocol::CommandReply reply;
    reply.error = "bad";
    session.Reply(reply);
  }
  {
    protocol::CommandReply reply;
    reply.error = "bad";
    reply.output = "partial output";
    session.Reply(reply);
  }
  {
    protocol::CommandReply reply;
    reply.path = "/scenes";
    reply.listing.emplace();
    session.Reply(reply);
  }
  std::string const output = ::testing::internal::GetCapturedStdout();

  auto const lines = SplitLines(output);
  ASSERT_EQ(6, lines.size());

  picojson::value jsonReply = ParseJsonLine(lines[0]);
  auto const& jsonValue = jsonReply.get<picojson::object>().at("value");
  double const a = jsonValue.get<picojson::object>().at("a").get<double>();
  EXPECT_EQ(1, a);

  picojson::value textReply = ParseJsonLine(lines[1]);
  auto const& textObject = textReply.get<picojson::object>();
  EXPECT_EQ("plain", textObject.at("value").get<std::string>());

  picojson::value trailingReply = ParseJsonLine(lines[2]);
  auto const& trailingObject = trailingReply.get<picojson::object>();
  std::string const trailing = trailingObject.at("value").get<std::string>();
  EXPECT_EQ("{\"a\": 1} trailing", trailing);

  picojson::value errorReply = ParseJsonLine(lines[3]);
  auto const& errorObject = errorReply.get<picojson::object>();
  EXPECT_EQ("bad", errorObject.at("error").get<std::string>());
  EXPECT_FALSE(errorObject.contains("value"));

  auto const partialReply = ParseJsonLine(lines[4]);
  auto const& partial = partialReply.get<picojson::object>();
  EXPECT_EQ("bad", partial.at("error").get<std::string>());
  EXPECT_EQ("partial output", partial.at("value").get<std::string>());

  auto const listingReply = ParseJsonLine(lines[5]);
  auto const& listing = listingReply.get<picojson::object>().at("value").get<picojson::object>();
  EXPECT_EQ("/scenes", listing.at("path").get<std::string>());
  EXPECT_TRUE(listing.at("entries").get<picojson::array>().empty());
}

TEST(AgentSession, ReadCommandPassesThroughAndEndsAtEof) {
  AgentSession session;
  std::string captured;
  auto command = ReadCommandWithInput(session, "hello\n", captured);
  ASSERT_TRUE(command.has_value());
  EXPECT_EQ("hello", *command);
  EXPECT_TRUE(captured.empty());

  command = ReadCommandWithInput(session, "", captured);
  EXPECT_FALSE(command.has_value());
}
