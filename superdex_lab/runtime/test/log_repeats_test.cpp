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

#include <superdex_lab/log_repeats.h>

#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

using namespace superdex::lab;

namespace {

/* Collects the messages that reach the log callback for the scope, and leaves log repeats
   unlimited after it. */
class CapturedLogs {
 public:
  CapturedLogs() : _previous(mochi::GetLogCallback()) {
    mochi::SetLogCallback([this](mochi::LogChannel, char const* message, char const*, int) {
      _messages.emplace_back(message);
    });
  }
  ~CapturedLogs() {
    LimitLogRepeats(0);
    (void)TakeSuppressedLogs();
    mochi::SetLogCallback(_previous);
  }
  CapturedLogs(CapturedLogs const&) = delete;
  CapturedLogs& operator=(CapturedLogs const&) = delete;

  std::vector<std::string> const& Messages() const {
    return _messages;
  }

 private:
  mochi::LogFn _previous;
  std::vector<std::string> _messages;
};

int64_t Suppressed(std::vector<SuppressedLogs> const& taken) {
  int64_t count = 0;
  for (SuppressedLogs const& site : taken) {
    count += site.count;
  }
  return count;
}

} // namespace

TEST(LogRepeats, EachSitePrintsItsFirstWarningsAndCountsTheRest) {
  CapturedLogs const logs;
  LimitLogRepeats(2);
  for (int i = 0; i < 5; ++i) {
    MOCHI_LOG_WARNING("explosion %d", i);
  }
  MOCHI_LOG_WARNING("elsewhere");

  std::vector<std::string> const printed{"explosion 0\n", "explosion 1\n", "elsewhere\n"};
  EXPECT_EQ(logs.Messages(), printed);
  std::vector<SuppressedLogs> const taken = TakeSuppressedLogs();
  ASSERT_EQ(taken.size(), 1u);
  EXPECT_EQ(taken[0].file, __FILE__);
  EXPECT_EQ(taken[0].count, 3);
  EXPECT_EQ(taken[0].message, "explosion 4\n");
  EXPECT_TRUE(TakeSuppressedLogs().empty());
}

TEST(LogRepeats, EachLimitStartsThePrintedCountsAgain) {
  CapturedLogs const logs;
  for (int const round : {0, 1}) {
    LimitLogRepeats(1);
    for (int i = 0; i < 2; ++i) {
      MOCHI_LOG_WARNING("round %d, %d", round, i);
    }
  }

  std::vector<std::string> const printed{"round 0, 0\n", "round 1, 0\n"};
  EXPECT_EQ(logs.Messages(), printed);
  EXPECT_EQ(Suppressed(TakeSuppressedLogs()), 2);
}

TEST(LogRepeats, AWarningWithoutAFileIsLimitedToo) {
  CapturedLogs const logs;
  LimitLogRepeats(1);
  for (int i = 0; i < 2; ++i) {
    mochi::Log(mochi::LogChannel::Warning, "no file", nullptr, 0, /*newline=*/true);
  }

  std::vector<std::string> const printed{"no file\n"};
  EXPECT_EQ(logs.Messages(), printed);
  std::vector<SuppressedLogs> const taken = TakeSuppressedLogs();
  ASSERT_EQ(taken.size(), 1u);
  EXPECT_EQ(taken[0].file, "");
  EXPECT_EQ(taken[0].count, 1);
}

TEST(LogRepeats, OnlyWarningsAreLimited) {
  CapturedLogs const logs;
  LimitLogRepeats(1);
  for (int i = 0; i < 2; ++i) {
    MOCHI_LOG("info %d", i);
    MOCHI_LOG_ERROR("error %d", i);
  }

  std::vector<std::string> const printed{"info 0\n", "error 0\n", "info 1\n", "error 1\n"};
  EXPECT_EQ(logs.Messages(), printed);
  EXPECT_TRUE(TakeSuppressedLogs().empty());
}

TEST(LogRepeats, ZeroPrintsEveryWarningAgain) {
  CapturedLogs const logs;
  for (int const repeats : {1, 0}) {
    LimitLogRepeats(repeats);
    for (int i = 0; i < 3; ++i) {
      MOCHI_LOG_WARNING("%d of limit %d", i, repeats);
    }
  }

  std::vector<std::string> const printed{
      "0 of limit 1\n", "0 of limit 0\n", "1 of limit 0\n", "2 of limit 0\n"};
  EXPECT_EQ(logs.Messages(), printed);
  EXPECT_EQ(Suppressed(TakeSuppressedLogs()), 2);
}

TEST(LogRepeats, TheMochiPhysicsLibrarysWarningsAreLimitedToo) {
  CapturedLogs const logs;
  std::unique_ptr<mochi::Context, void (*)(mochi::Context*)> const context{
      mochi::CreateContext(0), mochi::DestroyContext};
  mochi::Scene* const scene = context->CreateScene("log_repeats");
  LimitLogRepeats(1);
  // A callback handle of another scene: the scene warns that it ignores it, from one site.
  mochi::CallbackHandle const foreign{(0xFFFFFFull << 40) | 1};
  for (int i = 0; i < 3; ++i) {
    scene->CancelCallback(foreign);
  }

  EXPECT_EQ(Suppressed(TakeSuppressedLogs()), 2);
}
