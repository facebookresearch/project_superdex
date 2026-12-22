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

#include <superdex/control/robot_urdf_stamp.h>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace superdex::control {
namespace {

TEST(RobotUrdfStampTest, ParsesValidStampAndDetectsBodyHashMismatch) {
  std::string const body = "<robot name=\"bench_station_real_robot\"/>\n";
  std::string const expectedSha = ComputeRobotUrdfBodyHash(body);
  ASSERT_EQ(expectedSha.size(), 7u + 64u);
  EXPECT_EQ(expectedSha.substr(0, 7), "sha256:");

  std::string const urdf =
      "<?xml version=\"1.0\"?>\n"
      "<!-- superdex-robot-urdf/1 REAL ROBOT - DO NOT EDIT BY HAND\n"
      "Regenerate with: superdex_export_real_robot_urdf\n"
      "source: assets/stations/bench/station.superdex_scene\n"
      "source_hash: xxh3_64:0123456789abcdef\n"
      "name_map: assets/stations/bench/station.real_robot_names.json\n"
      "name_map_hash: xxh3_64:fedcba9876543210\n"
      "bot: left_arm physics_hash: xxh3_64:1111111111111111\n"
      "part: left_arm role: golden file: bots/arm.superdex_bot "
      "physics_hash: xxh3_64:2222222222222222\n"
      "part: left_arm role: fitted file: bots/arm_fit.superdex_bot "
      "fit_base_hash: xxh3_64:2222222222222222\n"
      "body_hash: " +
      expectedSha +
      "\n"
      "-->\n" +
      body;

  RobotUrdfStamp stamp;
  std::string_view bodyAfterStamp;
  std::string error;
  ASSERT_TRUE(ParseRobotUrdfStamp(urdf, stamp, &bodyAfterStamp, error)) << error;
  EXPECT_EQ(stamp.source, "assets/stations/bench/station.superdex_scene");
  EXPECT_EQ(stamp.sourceHash, "xxh3_64:0123456789abcdef");
  EXPECT_EQ(stamp.nameMap, "assets/stations/bench/station.real_robot_names.json");
  EXPECT_EQ(stamp.nameMapHash, "xxh3_64:fedcba9876543210");
  ASSERT_EQ(stamp.bots.size(), 1u);
  EXPECT_EQ(stamp.bots[0].name, "left_arm");
  EXPECT_EQ(stamp.bots[0].physicsHash, "xxh3_64:1111111111111111");
  ASSERT_EQ(stamp.parts.size(), 2u);
  EXPECT_EQ(stamp.parts[0].role, "golden");
  EXPECT_EQ(stamp.parts[1].role, "fitted");
  EXPECT_EQ(stamp.bodyHash, expectedSha);
  EXPECT_EQ(ComputeRobotUrdfBodyHash(bodyAfterStamp), expectedSha);

  // Independent FIPS 180-4 SHA-256 test vectors (not derived from ComputeRobotUrdfBodyHash).
  EXPECT_EQ(
      ComputeRobotUrdfBodyHash(""),
      "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(
      ComputeRobotUrdfBodyHash("abc"),
      "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  // Hand-edited body must compute a distinct SHA-256 hash so callers detect edits reliably.
  EXPECT_NE(
      ComputeRobotUrdfBodyHash("<robot name=\"bench_station_real_robot_tampered\"/>\n"),
      expectedSha);
}

TEST(RobotUrdfStampTest, RejectsUnstampedUnterminatedWrongVersionDoubleHyphenAndIncomplete) {
  struct BadStampCase {
    char const* label;
    char const* xml;
    char const* expectedSubstr;
  };
  constexpr BadStampCase kCases[] = {
      {"unstamped", "<robot name=\"legacy\"/>", "provenance comment"},
      {"unterminated", "<!-- superdex-robot-urdf/1\n<robot name=\"x\"/>", "Unterminated"},
      {"wrong_version",
       "<?xml version=\"1.0\"?>\n<!-- superdex-robot-urdf/10 REAL ROBOT\nsource: x\nsource_hash: xxh3_64:1\nbot: a physics_hash: xxh3_64:2\nbody_hash: sha256:3\n-->\n<robot name=\"x\"/>\n",
       "exact superdex-robot-urdf/1"},
      {"double_hyphen",
       "<?xml version=\"1.0\"?>\n<!-- superdex-robot-urdf/1 REAL ROBOT --flag\nsource: x\nsource_hash: xxh3_64:1\nbot: a physics_hash: xxh3_64:2\nbody_hash: sha256:3\n-->\n<robot name=\"x\"/>\n",
       "'--'"},
      {"incomplete",
       "<?xml version=\"1.0\"?>\n<!-- superdex-robot-urdf/1 REAL ROBOT\nsource: x\n-->\n<robot name=\"x\"/>\n",
       "Incomplete"},
  };
  for (auto const& c : kCases) {
    RobotUrdfStamp stamp;
    std::string error;
    EXPECT_FALSE(ParseRobotUrdfStamp(c.xml, stamp, nullptr, error)) << c.label;
    EXPECT_NE(error.find(c.expectedSubstr), std::string::npos) << c.label << ": " << error;
  }
}

} // namespace
} // namespace superdex::control
