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

#include "mochi_bots_test_helpers.h"

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <system_error>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

BotPrefab MakeBot(std::string_view name) {
  BotPrefab bot;
  bot.name = name;
  BotJointPrefab joint;
  joint.name = "world_joint";
  joint.type = ArticulatedJointType::Hard;
  bot.joints.push_back(joint);
  BotLinkPrefab link;
  link.name = "root";
  link.parentLink = kIndexNone;
  bot.links.push_back(link);
  return bot;
}

ModBotPrefab MakeModBot(std::string_view name, std::string_view base) {
  ModBotPrefab modBot;
  modBot.name = name;
  modBot.base = base;
  return modBot;
}

AttachBot MakeAttachBot(std::string_view name, std::string_view path, std::string_view prefix) {
  AttachBot mod;
  mod.name = name;
  mod.parentLinkName = "root";
  mod.joint.name = std::string(prefix) + "mount";
  mod.joint.type = ArticulatedJointType::Hard;
  mod.prefix = prefix;
  mod.path = path;
  return mod;
}

struct ComposeResult {
  BotPrefab bot;
  std::string errorDescription;
  std::string errorMessage;
};

ComposeResult Compose(std::string_view path, IBotLoader const& loader) {
  ComposeResult result;
  ComposeBotResults results;
  Error error;
  result.bot = ComposeBot(path, loader, /*validate=*/false, &results, error);
  result.errorDescription = error.GetDescription();
  result.errorMessage = results.errorMessage;
  return result;
}

DynamicArray<std::string> LinkNames(BotPrefab const& bot) {
  DynamicArray<std::string> names;
  for (auto const& link : bot.links) {
    names.emplace_back(link.name);
  }
  return names;
}

constexpr std::string_view kCycleError = "Bot files reference each other in a cycle";

} // namespace

TEST(ComposeBotTest, BaseOnItselfIsCycle) {
  MemoryBotLoader loader;
  loader.files["/bots/a.superdex_bot"] = MakeModBot("a", "/bots/a.superdex_bot");

  ComposeResult const result = Compose("/bots/a.superdex_bot", loader);

  EXPECT_EQ(result.errorDescription, kCycleError);
  EXPECT_EQ(
      result.errorMessage,
      "Bot files reference each other in a cycle: /bots/a.superdex_bot -> (base) "
      "/bots/a.superdex_bot");
}

TEST(ComposeBotTest, BasesReferencingEachOtherIsCycle) {
  MemoryBotLoader loader;
  loader.files["/bots/a.superdex_bot"] = MakeModBot("a", "/bots/b.superdex_bot");
  loader.files["/bots/b.superdex_bot"] = MakeModBot("b", "/bots/a.superdex_bot");

  ComposeResult const result = Compose("/bots/a.superdex_bot", loader);

  EXPECT_EQ(result.errorDescription, kCycleError);
  EXPECT_EQ(
      result.errorMessage,
      "Bot files reference each other in a cycle: /bots/a.superdex_bot -> (base) "
      "/bots/b.superdex_bot -> (base) /bots/a.superdex_bot");
}

TEST(ComposeBotTest, AttachedBotBasedOnTheBotItIsAttachedToIsCycle) {
  MemoryBotLoader loader;
  loader.files["/bots/arm.superdex_bot"] = MakeBot("arm");
  ModBotPrefab a = MakeModBot("a", "/bots/arm.superdex_bot");
  a.modifications.push_back(MakeAttachBot("hand", "/bots/b.superdex_bot", "hand_"));
  loader.files["/bots/a.superdex_bot"] = a;
  loader.files["/bots/b.superdex_bot"] = MakeModBot("b", "/bots/a.superdex_bot");

  ComposeResult const result = Compose("/bots/a.superdex_bot", loader);

  EXPECT_EQ(result.errorDescription, kCycleError);
  EXPECT_EQ(
      result.errorMessage,
      "Bot files reference each other in a cycle: /bots/a.superdex_bot -> (AttachBot [0] "
      "\"hand\") /bots/b.superdex_bot -> (base) /bots/a.superdex_bot");
}

// The file loader resolves a @tag through a symlinked directory to a different absolute path than
// the file's own; the cycle must still be caught when the file first re-enters itself.
TEST(ComposeBotTest, TwoSpellingsOfOneFileAreOneFile) {
  TempDirCleanup const tempDir = CreateTempDirectory("compose_bot_test", ExpectOK{});
  std::filesystem::path const root = tempDir.Path() / "root";
  std::filesystem::path const alias = tempDir.Path() / "alias";
  std::filesystem::create_directory(root);
  std::error_code symlinkError;
  std::filesystem::create_directory_symlink(root, alias, symlinkError);
  if (symlinkError) {
    GTEST_SKIP() << "Symlinks unavailable: " << symlinkError.message();
  }
  WriteFile(root / ".superdex_root", std::string_view(R"({"@alias": "../alias"})"), ExpectOK{});
  std::string const path = (root / "a.superdex_bot").generic_string();
  WriteFile(
      path, std::string_view(R"({"name": "a", "base": "@alias/a.superdex_bot"})"), ExpectOK{});

  ComposeResult const result = Compose(path, FileBotLoader{});

  EXPECT_EQ(result.errorDescription, kCycleError);
  EXPECT_EQ(
      result.errorMessage,
      "Bot files reference each other in a cycle: " + path + " -> (base) " +
          (alias / "a.superdex_bot").generic_string());
}

// A recipe composed from memory with the path it came from is part of cycle detection.
TEST(ComposeBotTest, RecipeBasedOnItsOwnPathIsCycle) {
  MemoryBotLoader const loader;
  ComposeBotResults results;
  Error error;

  (void)ComposeBot(
      MakeModBot("a", "/bots/a.superdex_bot"),
      "/bots/a.superdex_bot",
      loader,
      /*validate=*/false,
      &results,
      error);

  EXPECT_EQ(std::string(error.GetDescription()), kCycleError);
  EXPECT_EQ(
      results.errorMessage,
      "Bot files reference each other in a cycle: /bots/a.superdex_bot -> (base) "
      "/bots/a.superdex_bot");
}

// A recipe with no file (Studio's unsaved bot) attaching a bot with no path yet gets the loader's
// error, not a cycle.
TEST(ComposeBotTest, AttachWithEmptyPathInRecipeWithoutFileIsNoCycle) {
  MemoryBotLoader loader;
  loader.files["/bots/arm.superdex_bot"] = MakeBot("arm");
  ModBotPrefab recipe = MakeModBot("unsaved", "/bots/arm.superdex_bot");
  recipe.modifications.push_back(MakeAttachBot("hand", "", "hand_"));
  auto const suppressError = SuppressLogError();
  Error error;

  (void)BuildBot(recipe, loader, /*validate=*/false, error);

  EXPECT_STREQ(error.GetDescription(), "No such bot file");
}

TEST(ComposeBotTest, NestingDeeperThanLimitFails) {
  auto makeChain = [](int numFiles) {
    MemoryBotLoader loader;
    for (int i = 0; i + 1 < numFiles; ++i) {
      loader.files[Format("/bots/%d.superdex_bot", i)] =
          MakeModBot("bot", Format("/bots/%d.superdex_bot", i + 1));
    }
    loader.files[Format("/bots/%d.superdex_bot", numFiles - 1)] = MakeBot("bot");
    return loader;
  };

  EXPECT_EQ(Compose("/bots/0.superdex_bot", makeChain(kMaxBotFileNesting)).errorDescription, "");
  EXPECT_EQ(
      Compose("/bots/0.superdex_bot", makeChain(kMaxBotFileNesting + 1)).errorDescription,
      "Bot files nest too deeply");
}

// A file reused from the cache still counts its own nesting, whichever reference composes it first.
TEST(ComposeBotTest, NestingLimitHoldsForCachedFiles) {
  // "top" attaches "shared" directly and through a chain of files that puts it past the limit.
  MemoryBotLoader loader;
  loader.files["/bots/arm.superdex_bot"] = MakeBot("arm");
  loader.files["/bots/shared.superdex_bot"] = MakeModBot("shared", "/bots/arm.superdex_bot");
  int const chainLength = kMaxBotFileNesting - 2;
  for (int i = 0; i < chainLength; ++i) {
    loader.files[Format("/bots/%d.superdex_bot", i)] = MakeModBot(
        "chain",
        i + 1 < chainLength ? Format("/bots/%d.superdex_bot", i + 1)
                            : std::string("/bots/shared.superdex_bot"));
  }
  for (bool const directFirst : {true, false}) {
    SCOPED_TRACE(directFirst ? "direct first" : "chain first");
    ModBotPrefab top = MakeModBot("top", "/bots/arm.superdex_bot");
    AttachBot const direct = MakeAttachBot("direct", "/bots/shared.superdex_bot", "a_");
    AttachBot const chained = MakeAttachBot("chained", "/bots/0.superdex_bot", "b_");
    top.modifications.push_back(directFirst ? direct : chained);
    top.modifications.push_back(directFirst ? chained : direct);
    loader.files["/bots/top.superdex_bot"] = top;

    EXPECT_EQ(
        Compose("/bots/top.superdex_bot", loader).errorDescription, "Bot files nest too deeply");
  }
}

// A file referenced several times in one load is loaded and composed once.
TEST(ComposeBotTest, BotAttachedTwiceIsLoadedOnce) {
  MemoryBotLoader loader;
  loader.files["/bots/arm.superdex_bot"] = MakeBot("arm");
  loader.files["/bots/finger.superdex_bot"] = MakeBot("finger");
  loader.files["/bots/hand.superdex_bot"] = MakeModBot("hand", "/bots/finger.superdex_bot");
  ModBotPrefab combo = MakeModBot("combo", "/bots/arm.superdex_bot");
  combo.modifications.push_back(MakeAttachBot("left", "/bots/hand.superdex_bot", "l_"));
  combo.modifications.push_back(MakeAttachBot("right", "/bots/hand.superdex_bot", "r_"));
  loader.files["/bots/combo.superdex_bot"] = combo;

  ComposeResult const result = Compose("/bots/combo.superdex_bot", loader);

  EXPECT_EQ(result.errorDescription, "");
  DynamicArray<std::string> const expectedLinks = {"root", "l_root", "r_root"};
  EXPECT_EQ(LinkNames(result.bot), expectedLinks);
  std::map<std::string, int, std::less<>> const expectedLoads = {
      {"/bots/arm.superdex_bot", 1},
      {"/bots/combo.superdex_bot", 1},
      {"/bots/finger.superdex_bot", 1},
      {"/bots/hand.superdex_bot", 1},
  };
  EXPECT_EQ(loader.loadCounts, expectedLoads);
}

// A bad link is reported before the bot attached at it is loaded, as before ComposeBot.
TEST(ComposeBotTest, BadLinkIsReportedBeforeAttachedBotLoads) {
  MemoryBotLoader loader;
  loader.files["/bots/arm.superdex_bot"] = MakeBot("arm");
  loader.files["/bots/hand.superdex_bot"] = MakeBot("hand");
  ModBotPrefab attachToMissingLink = MakeModBot("a", "/bots/arm.superdex_bot");
  AttachBot attach = MakeAttachBot("hand", "/bots/hand.superdex_bot", "hand_");
  attach.parentLinkName = "palm";
  attachToMissingLink.modifications.push_back(attach);
  loader.files["/bots/a.superdex_bot"] = attachToMissingLink;
  ModBotPrefab replaceRoot = MakeModBot("b", "/bots/arm.superdex_bot");
  ReplaceLinkWithBot replace;
  replace.linkToReplace = "root";
  replace.path = "/bots/hand.superdex_bot";
  replaceRoot.modifications.push_back(replace);
  loader.files["/bots/b.superdex_bot"] = replaceRoot;

  EXPECT_EQ(Compose("/bots/a.superdex_bot", loader).errorDescription, "Parent link not found");
  EXPECT_EQ(Compose("/bots/b.superdex_bot", loader).errorDescription, "Cannot replace root link");
  EXPECT_FALSE(loader.loadCounts.contains("/bots/hand.superdex_bot"));
}

TEST(ComposeBotTest, NestedErrorNamesFileModificationAndChain) {
  MemoryBotLoader loader;
  loader.files["/bots/arm.superdex_bot"] = MakeBot("arm");
  ModBotPrefab a = MakeModBot("a", "/bots/arm.superdex_bot");
  a.modifications.push_back(MakeAttachBot("hand", "/bots/b.superdex_bot", "hand_"));
  loader.files["/bots/a.superdex_bot"] = a;
  ModBotPrefab b = MakeModBot("b", "/bots/arm.superdex_bot");
  AttachLink finger;
  finger.name = "finger";
  finger.parentLinkName = "palm";
  b.modifications.push_back(finger);
  loader.files["/bots/b.superdex_bot"] = b;

  ComposeResult const result = Compose("/bots/a.superdex_bot", loader);

  EXPECT_EQ(result.errorDescription, "Parent link not found");
  EXPECT_EQ(
      result.errorMessage,
      "/bots/b.superdex_bot: AttachLink [0] \"finger\": Parent link not found\n"
      "  chain: /bots/a.superdex_bot -> (AttachBot [0] \"hand\") /bots/b.superdex_bot");
}

TEST(ComposeBotTest, MalformedBotFileIsRefusedNotCached) {
  auto const tempDir = CreateTempDirectory("compose_bot_malformed", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
  WriteFile(
      dir / "bad.superdex_bot",
      R"({"name": "bad", "joints": "not-an-array", "links": []})",
      ExpectOK{});
  std::string const path = (dir / "bad.superdex_bot").generic_string();

  auto const suppressWarnings = SuppressLogWarning();
  auto const suppressErrors = SuppressLogError();
  FileBotLoader const loader;
  Error firstErr;
  ComposeBotResults firstResults;
  (void)ComposeBot(path, loader, /*validate=*/true, &firstResults, firstErr);
  EXPECT_FALSE(firstErr.IsOK());
}

TEST(ComposeBotTest, UnknownFieldWarnsWithoutFailingLoad) {
  auto const tempDir = CreateTempDirectory("compose_bot_unknown_field", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
  WriteFile(
      dir / "legacy.superdex_bot",
      R"({"name": "legacy_bot", "links": [{"name": "base", "parentLink": -1, "mass": 1.0, "unknownLegacyField": 123}], "joints": [{"name": "base_joint", "type": "Hard"}]})",
      ExpectOK{});
  std::string const path = (dir / "legacy.superdex_bot").generic_string();

  // Capture both SetLogCallback (static builds) and stdout/stderr (shared-library CMake builds
  // where libsuperdex_robotics carries its own default log callback).
  std::vector<std::string> warnings;
  LogFn const prev = GetLogCallback();
  SetLogCallback([&](LogChannel channel, char const* message, char const* file, int line) {
    if (channel == LogChannel::Warning) {
      warnings.emplace_back(message != nullptr ? message : "");
      return;
    }
    if (prev) {
      prev(channel, message, file, line);
    }
  });
  MOCHI_DEFER(SetLogCallback(prev));

  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  FileBotLoader const loader;
  BotPrefab const bot = ComposeBot(path, loader, /*validate=*/true, nullptr, ExpectOK{});
  std::string const capturedStdout = testing::internal::GetCapturedStdout();
  std::string const capturedStderr = testing::internal::GetCapturedStderr();
  EXPECT_EQ(std::string(bot.name), "legacy_bot");
  ASSERT_EQ(bot.links.size(), 1u);
  bool sawUnknownFieldWarning = capturedStdout.find("unknownLegacyField") != std::string::npos ||
      capturedStderr.find("unknownLegacyField") != std::string::npos;
  for (std::string const& w : warnings) {
    if (w.find("unknownLegacyField") != std::string::npos) {
      sawUnknownFieldWarning = true;
    }
  }
  EXPECT_TRUE(sawUnknownFieldWarning);
}

TEST(ComposeBotTest, TypeMismatchFailsLoad) {
  auto const tempDir = CreateTempDirectory("compose_bot_type_mismatch", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
  WriteFile(
      dir / "bad_type.superdex_bot",
      R"({"name": "bad_bot", "links": [{"name": "base", "parentLink": -1, "mass": "heavy"}], "joints": [{"name": "base_joint", "type": "Hard"}]})",
      ExpectOK{});
  std::string const path = (dir / "bad_type.superdex_bot").generic_string();

  auto const quiet = SuppressLogWarning();
  FileBotLoader const loader;
  Error err;
  (void)ComposeBot(path, loader, /*validate=*/true, nullptr, err);
  EXPECT_FALSE(err.IsOK());
}
