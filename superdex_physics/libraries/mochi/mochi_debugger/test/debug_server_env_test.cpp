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

#include <mochi_core/utils/error.h>
#include <mochi_physics/dbg/debug_server_env.h>
#include <mochi_physics/dbg/protocol.h>
#include <mochi_physics/src/dbg/mochi_debug_server_env.h>

#include <gtest/gtest.h>

#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

using namespace mochi;
using mochi::dbg::DebugServerEnvConfig;
using mochi::dbg::DebugServerEnvLookup;
using mochi::dbg::kDebugServerLabelEnvVar;
using mochi::dbg::kDebugServerPortEnvVar;
using mochi::dbg::kDebugServerStartEnvVar;
using mochi::dbg::kDebugServerWaitEnvVar;
using mochi::dbg::ParseDebugServerEnv;

using TestEnvMap = std::unordered_map<std::string_view, std::string>;

static DebugServerEnvLookup TestEnv(std::initializer_list<TestEnvMap::value_type> values) {
  return [env = TestEnvMap{values}](char const* name) -> char const* {
    auto const it = env.find(name);
    return it == env.end() ? nullptr : it->second.c_str();
  };
}

TEST(DebugServerEnvTest, UnsetStartMeansNoAutoStart) {
  Error error;
  DebugServerEnvConfig const config = ParseDebugServerEnv(TestEnv({}), error);
  EXPECT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(config.start);
  EXPECT_EQ(std::nullopt, config.waitTimeoutSec);
}

TEST(DebugServerEnvTest, OnlyOneEnablesAutoStart) {
  for (char const* value : {"", "0"}) {
    Error error;
    EXPECT_FALSE(ParseDebugServerEnv(TestEnv({{kDebugServerStartEnvVar, value}}), error).start);
    EXPECT_TRUE(error.IsOK()) << error.GetDescription();
  }
  for (char const* value : {"2", "true", "yes", "anything", "01"}) {
    Error error;
    EXPECT_FALSE(ParseDebugServerEnv(TestEnv({{kDebugServerStartEnvVar, value}}), error).start);
    EXPECT_TRUE(std::string_view{error.GetDescription()}.starts_with(kDebugServerStartEnvVar))
        << value;
  }
}

TEST(DebugServerEnvTest, StartupDefaults) {
  Error error;
  DebugServerEnvConfig const config =
      ParseDebugServerEnv(TestEnv({{kDebugServerStartEnvVar, "1"}}), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(config.start);
  EXPECT_EQ(std::nullopt, config.waitTimeoutSec);
  EXPECT_EQ(dbg::kDefaultDebugServerPort, config.port);
  EXPECT_TRUE(config.label.empty());
}

TEST(DebugServerEnvTest, LabelAndPortAreRead) {
  for (int const port : {0, 7340}) {
    Error error;
    DebugServerEnvConfig const config = ParseDebugServerEnv(
        TestEnv(
            {{kDebugServerStartEnvVar, "1"},
             {kDebugServerLabelEnvVar, "sim-42"},
             {kDebugServerPortEnvVar, std::to_string(port)}}),
        error);
    ASSERT_TRUE(error.IsOK()) << error.GetDescription();
    EXPECT_TRUE(config.start);
    EXPECT_EQ("sim-42", config.label);
    EXPECT_EQ(port, config.port);
  }
}

TEST(DebugServerEnvTest, InvalidPortReportsError) {
  for (char const* value : {"65536", "-1", "abc", "73a3", ""}) {
    Error error;
    DebugServerEnvConfig const config = ParseDebugServerEnv(
        TestEnv({{kDebugServerStartEnvVar, "1"}, {kDebugServerPortEnvVar, value}}), error);
    EXPECT_FALSE(config.start);
    EXPECT_TRUE(std::string_view{error.GetDescription()}.starts_with(kDebugServerPortEnvVar))
        << value;
  }
}

TEST(DebugServerEnvTest, PositiveWaitSetsTimeout) {
  Error error;
  DebugServerEnvConfig const config = ParseDebugServerEnv(
      TestEnv({{kDebugServerStartEnvVar, "1"}, {kDebugServerWaitEnvVar, "2.5"}}), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_EQ(std::optional{2.5}, config.waitTimeoutSec);
}

TEST(DebugServerEnvTest, MinusOneWaitsIndefinitely) {
  Error error;
  DebugServerEnvConfig const config = ParseDebugServerEnv(
      TestEnv({{kDebugServerStartEnvVar, "1"}, {kDebugServerWaitEnvVar, "-1"}}), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_EQ(std::optional{-1.0}, config.waitTimeoutSec);
}

TEST(DebugServerEnvTest, WaitWithoutStartDoesNothing) {
  Error error;
  DebugServerEnvConfig const config =
      ParseDebugServerEnv(TestEnv({{kDebugServerWaitEnvVar, "ignored"}}), error);
  EXPECT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(config.start);
  EXPECT_EQ(std::nullopt, config.waitTimeoutSec);
}

TEST(DebugServerEnvTest, InvalidWaitReportsError) {
  for (char const* value : {"0", "-2", "inf", "infinite", "abc", "nan", "1x", "-5s"}) {
    Error error;
    DebugServerEnvConfig const config = ParseDebugServerEnv(
        TestEnv({{kDebugServerStartEnvVar, "1"}, {kDebugServerWaitEnvVar, value}}), error);
    EXPECT_FALSE(config.start);
    EXPECT_TRUE(std::string_view{error.GetDescription()}.starts_with(kDebugServerWaitEnvVar))
        << value;
  }
}
