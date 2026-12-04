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

// The test site's scene settings (examples/site/scenes.json): every scene and variant they name is
// a tuner file or prefab under the assets that loads, every variant has settings with a label, and
// every poster is there.

#include "tuner_scene.h"

#include <mochi_core/test/mochi_test_helpers.h>

#include <gtest/gtest.h>
#include <picojson/picojson.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace superdex::web {
namespace {

TEST(SiteScenes, EverySceneLoadsWithItsVariantsAndPoster) {
  // The site's files, from the test target's environment (buck2 test sets it).
  char const* const files = std::getenv("SUPERDEX_WEB_SITE");
  if (files == nullptr) {
    GTEST_SKIP() << "SUPERDEX_WEB_SITE is not set: run with buck2 test";
  }
  std::filesystem::path const site = std::filesystem::path(files) / "examples" / "site";
  std::ifstream stream(site / "scenes.json");
  picojson::value root;
  std::string const parseError = picojson::parse(root, stream);
  ASSERT_TRUE(parseError.empty() && root.is<picojson::object>()) << parseError;
  picojson::object const& scenes = root.get<picojson::object>();
  ASSERT_FALSE(scenes.empty());
  for (auto const& [scene, value] : scenes) {
    SCOPED_TRACE(scene);
    ASSERT_TRUE(value.is<picojson::object>());
    picojson::object const& settings = value.get<picojson::object>();
    std::string error;
    EXPECT_NE(TunerScene::Load(mochi::test::GetAssetPath(scene), {}, error), nullptr) << error;
    if (auto const poster = settings.find("poster"); poster != settings.end()) {
      EXPECT_TRUE(std::filesystem::is_regular_file(site / poster->second.to_str()))
          << poster->second.to_str();
    }
    if (auto const variants = settings.find("variants"); variants != settings.end()) {
      for (picojson::value const& variant : variants->second.get<picojson::array>()) {
        auto const entry = scenes.find(variant.to_str());
        ASSERT_NE(entry, scenes.end()) << variant.to_str() << " has no settings";
        picojson::object const& variantSettings = entry->second.get<picojson::object>();
        auto const label = variantSettings.find("label");
        EXPECT_TRUE(label != variantSettings.end() && !label->second.to_str().empty())
            << variant.to_str();
      }
    }
  }
}

} // namespace
} // namespace superdex::web
