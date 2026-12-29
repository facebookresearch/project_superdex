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

#include <mochi_debugger/lib/command_line.h>

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_physics/dbg/protocol.h>

#include <gtest/gtest.h>

#include <string>

using namespace mochi;
using namespace mochi::dbg;

static auto Parse(DynamicArray<std::string> args) {
  return CommandLine::Parse(args);
}

TEST(CommandLine, NoArgs) {
  auto [cli, error] = Parse({});
  EXPECT_EQ(CommandLine{}, cli);
  EXPECT_STREQ("", error.c_str());
}

TEST(CommandLine, Connect) {
  // --connect <empty>
  {
    auto [cli, error] = Parse({"--connect"});
    EXPECT_STREQ("127.0.0.1", cli.address.c_str());
    EXPECT_EQ(kDefaultDebugServerPort, cli.port);
    EXPECT_STREQ("", error.c_str());
  }

  // --connect <address>
  {
    auto [cli, error] = Parse({"--connect", "127.0.0.1"});
    EXPECT_STREQ("127.0.0.1", cli.address.c_str());
    EXPECT_EQ(kDefaultDebugServerPort, cli.port);
    EXPECT_STREQ("", error.c_str());
  }

  // --connect <address:port>
  {
    auto [cli, error] = Parse({"--connect", "127.0.0.1:1234"});
    EXPECT_STREQ("127.0.0.1", cli.address.c_str());
    EXPECT_EQ(1234, cli.port);
    EXPECT_STREQ("", error.c_str());
  }

  // --connect <port>
  {
    auto [cli, error] = Parse({"--connect", "1234"});
    EXPECT_STREQ("127.0.0.1", cli.address.c_str());
    EXPECT_EQ(1234, cli.port);
    EXPECT_STREQ("", error.c_str());
  }

  // --connect --connect
  {
    auto [cli, error] = Parse({"--connect", "--connect"});
    EXPECT_STREQ("127.0.0.1", cli.address.c_str());
    EXPECT_EQ(kDefaultDebugServerPort, cli.port);
    EXPECT_STREQ("", error.c_str());
  }
}

TEST(CommandLine, Singleton) {
  {
    auto [cli, error] = Parse({});
    EXPECT_FALSE(cli.singleton);
    EXPECT_STREQ("", error.c_str());
  }

  {
    auto [cli, error] = Parse({"--singleton"});
    EXPECT_TRUE(cli.singleton);
    EXPECT_STREQ("", error.c_str());
  }
}

TEST(CommandLine, RedundantArgs) {
  // --connect --connect <address>
  {
    auto [cli, error] = Parse({"--connect", "--connect", "127.0.0.1"});
    EXPECT_STREQ("127.0.0.1", cli.address.c_str());
    EXPECT_EQ(kDefaultDebugServerPort, cli.port);
    EXPECT_STREQ("", error.c_str());
  }

  // --connect <address> --connect
  {
    auto [cli, error] = Parse({"--connect", "127.0.0.1", "--connect"});
    EXPECT_STREQ("127.0.0.1", cli.address.c_str());
    EXPECT_EQ(kDefaultDebugServerPort, cli.port);
    EXPECT_STREQ("", error.c_str());
  }
}

TEST(CommandLine, InvalidConnectAddress) {
  auto [cli, error] = Parse({"--connect", "localhost"});
  EXPECT_EQ(CommandLine{}, cli);
  EXPECT_STREQ("Invalid address", error.c_str());
}

TEST(CommandLine, UnknownArg) {
  auto [cli, error] = Parse({"--connect", "127.0.0.1", "--monkey"});
  EXPECT_EQ(CommandLine{}, cli);
  EXPECT_STREQ("Unknown argument: --monkey", error.c_str());
}

TEST(CommandLine, ArgsFromMain) {
  // Build argv with non-const points (like main)
  std::string args[] = {"skip_me", "--connect", "127.0.0.1"};
  char* argv[] = {args[0].data(), args[1].data(), args[2].data()};
  int argc = isize(args);
  auto list = CommandLine::ArgsFromMain(argc, argv);
  ASSERT_EQ(2, list.size());
  EXPECT_STREQ("--connect", list[0].c_str());
  EXPECT_STREQ("127.0.0.1", list[1].c_str());
}

static auto ParseMdb(DynamicArray<std::string> args) {
  return MdbCommandLine::Parse(args);
}

TEST(MdbCommandLine, NoArgs) {
  auto [cli, error] = ParseMdb({});
  EXPECT_EQ(MdbCommandLine{}, cli);
  EXPECT_STREQ("", error.c_str());
}

TEST(MdbCommandLine, Connect) {
  auto [cli, error] = ParseMdb({"--connect", "127.0.0.1:1234"});
  EXPECT_STREQ("127.0.0.1", cli.address.c_str());
  EXPECT_EQ(1234, cli.port);
  EXPECT_STREQ("", error.c_str());

  auto [invalid, invalidError] = ParseMdb({"--connect", "localhost"});
  EXPECT_EQ(MdbCommandLine{}, invalid);
  EXPECT_STREQ("Invalid address", invalidError.c_str());
}

TEST(MdbCommandLine, Wait) {
  {
    auto [cli, error] = ParseMdb({"--wait"});
    EXPECT_TRUE(cli.wait);
    EXPECT_FALSE(cli.waitSeconds);
    EXPECT_STREQ("", error.c_str());
  }
  {
    auto [cli, error] = ParseMdb({"--wait", "2.5"});
    EXPECT_TRUE(cli.wait);
    EXPECT_EQ(2.5, cli.waitSeconds);
    EXPECT_STREQ("", error.c_str());
  }
  {
    // The last occurrence wins, so a later --wait without a time removes the limit.
    auto [cli, error] = ParseMdb({"--wait", "3", "--wait"});
    EXPECT_TRUE(cli.wait);
    EXPECT_FALSE(cli.waitSeconds);
    EXPECT_STREQ("", error.c_str());
  }
  for (std::string const time : {"0", "-1", "abc", "1s", "inf", "nan", ""}) {
    auto [cli, error] = ParseMdb({"--wait", time});
    EXPECT_EQ(MdbCommandLine{}, cli) << time;
    EXPECT_EQ("Invalid wait time: " + time, error) << time;
  }
}

TEST(MdbCommandLine, ImplicitBuckRunConsumesRemainingArguments) {
  for (std::string const buck : {"buck", "buck2", "/tools/buck2", "buck2.exe"}) {
    DynamicArray<std::string> const command{
        buck, "run", "@mode/opt", "examples:soft_duck", "--", "", "--wait"};
    auto [cli, error] = ParseMdb(command);
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_TRUE(cli.run);
    EXPECT_EQ(command, cli.runArgs);
  }
}

TEST(MdbCommandLine, WaitBeforeLaunch) {
  for (auto const& command :
       {DynamicArray<std::string>{"buck", "run", "target"},
        DynamicArray<std::string>{"buck2", "run", "target"},
        DynamicArray<std::string>{"run", "program"},
        DynamicArray<std::string>{"--run", "program"}}) {
    for (bool bounded : {false, true}) {
      DynamicArray<std::string> args{"--wait"};
      if (bounded) {
        args.push_back("2.5");
      }
      args.append(command);
      auto [cli, error] = ParseMdb(args);
      EXPECT_TRUE(error.empty()) << error;
      EXPECT_TRUE(cli.run);
      EXPECT_TRUE(cli.wait);
      EXPECT_EQ(bounded ? std::optional{2.5} : std::nullopt, cli.waitSeconds);
    }
  }
}

TEST(MdbCommandLine, ConnectConflictsWithLaunch) {
  for (auto const& args :
       {DynamicArray<std::string>{"--connect", "buck", "run", "target"},
        DynamicArray<std::string>{"--connect", "1234", "buck2", "run", "target"},
        DynamicArray<std::string>{"--connect", "--run", "program"},
        DynamicArray<std::string>{"--connect", "127.0.0.1:1234", "--run", "program"}}) {
    auto [cli, error] = ParseMdb(args);
    EXPECT_EQ(MdbCommandLine{}, cli);
    EXPECT_EQ("--connect cannot be combined with --run", error);
  }
}

TEST(MdbCommandLine, BuckRequiresRunSubcommand) {
  for (auto const& args :
       {DynamicArray<std::string>{"buck"},
        DynamicArray<std::string>{"buck", "build", "target"},
        DynamicArray<std::string>{"--run", "buck2", "test", "target"}}) {
    auto [cli, error] = ParseMdb(args);
    EXPECT_EQ(MdbCommandLine{}, cli);
    EXPECT_EQ("Only buck run or buck2 run can be used to launch a Buck target", error);
  }
}

TEST(MdbCommandLine, Cwd) {
  {
    auto [cli, error] = ParseMdb({"--cwd", "/tmp/proj", "--run", "prog"});
    EXPECT_EQ("/tmp/proj", cli.runCwd);
    EXPECT_TRUE(cli.run);
    EXPECT_STREQ("", error.c_str());
  }
  {
    // Last occurrence wins.
    auto [cli, error] = ParseMdb({"--cwd", "/a", "--cwd", "/b", "--run", "prog"});
    EXPECT_EQ("/b", cli.runCwd);
    EXPECT_STREQ("", error.c_str());
  }
  for (auto const& args :
       {DynamicArray<std::string>{"--cwd"}, DynamicArray<std::string>{"--cwd", "--help"}}) {
    auto [cli, error] = ParseMdb(args);
    EXPECT_EQ(MdbCommandLine{}, cli);
    EXPECT_EQ("--cwd needs a directory", error);
  }
}

TEST(MdbCommandLine, Help) {
  auto [cli, error] = ParseMdb({"--help"});
  EXPECT_TRUE(cli.help);
  EXPECT_STREQ("", error.c_str());
}

TEST(MdbCommandLine, Agent) {
  auto [cli, error] = ParseMdb({"--agent"});
  EXPECT_TRUE(cli.agent);
  EXPECT_STREQ("", error.c_str());
}

TEST(MdbCommandLine, AgentCannotCombineWithListServers) {
  auto [cli, error] = ParseMdb({"--agent", "--list-servers"});
  EXPECT_EQ(MdbCommandLine{}, cli);
  EXPECT_STREQ("--agent cannot be combined with --list-servers", error.c_str());
}

TEST(MdbCommandLine, UnknownArg) {
  auto [cli, error] = ParseMdb({"--singleton"});
  EXPECT_EQ(MdbCommandLine{}, cli);
  EXPECT_STREQ("Unknown argument: --singleton", error.c_str());
}

TEST(MdbCommandLine, RunConsumesTheRest) {
  for (auto const& command :
       {DynamicArray<std::string>{"my prog", "--weird", "", "--wait"},
        DynamicArray<std::string>{"my_prog", "--connect", "1.2.3.4", "--wait", "3"},
        DynamicArray<std::string>{
            "buck2", "run", "@mode/opt", "//some:target", "--", "--scene", "foo"}}) {
    for (auto const* spelling : {"--run", "run"}) {
      DynamicArray<std::string> args{spelling};
      args.append(command);
      auto [cli, error] = ParseMdb(args);
      EXPECT_TRUE(error.empty()) << error;
      EXPECT_TRUE(cli.run);
      EXPECT_FALSE(cli.wait);
      EXPECT_TRUE(cli.address.empty());
      EXPECT_TRUE(cli.runCwd.empty());
      EXPECT_EQ(command, cli.runArgs);
    }
  }
}

TEST(MdbCommandLine, RunNeedsATarget) {
  for (std::string const option : {"--run", "run"}) {
    auto [cli, error] = ParseMdb({option});
    EXPECT_EQ(MdbCommandLine{}, cli);
    EXPECT_STREQ("--run needs a command to launch", error.c_str());
  }
}

TEST(MdbCommandLine, BuckMustExecuteTarget) {
  for (char const* option :
       {"--emit-shell", "--command-args-file", "--command-args-file=command.txt"}) {
    auto [cli, error] =
        MdbCommandLine::Parse(DynamicArray<std::string>{"buck2", "run", option, "target"});
    EXPECT_FALSE(error.empty());
    auto [forwarded, forwardError] =
        MdbCommandLine::Parse(DynamicArray<std::string>{"buck2", "run", "target", "--", option});
    EXPECT_TRUE(forwardError.empty());
    EXPECT_TRUE(forwarded.run);
  }
}
