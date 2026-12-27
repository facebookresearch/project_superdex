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

#include "lab_files.h"
#include "test_helpers.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

/* A lab in a folder of its own whose policy reads only `feature`, as `name`. */
std::filesystem::path PrivateLab(
    std::string const& name,
    std::string const& feature,
    std::string const& base = "tasks/reach/reach_fr3_2f85.superdex_lab") {
  // A lab's warning comes once in a process, so each one is a new file.
  static int count = 0;
  return test::WriteLabFile(
      "private_" + std::to_string(++count) + "/private.superdex_lab",
      R"({"base": ")" + test::Assets(base).generic_string() + R"(", "observations": [{"name": ")" +
          name + R"(", "feature": ")" + feature + R"("}]})");
}

void ExpectSays(std::string const& said, std::string const& expected) {
  EXPECT_NE(said.find(expected), std::string::npos)
      << "expected: " << expected << "\nsaid: " << said;
}

/* Expects that loading `lab` says nothing about names. */
void ExpectQuiet(std::filesystem::path const& lab) {
  std::string const said = test::SaidWhenLoading(lab);
  EXPECT_EQ(said.find("official"), std::string::npos) << said;
}

} // namespace

TEST(OfficialNamesTest, APrivateLabHearsOfAnOfficialNameForSomethingElse) {
  std::string const said =
      test::SaidWhenLoading(PrivateLab("joint_pos_norm", "arm.joints.normalized"));

  ExpectSays(
      said,
      "observation `joint_pos_norm` reads `arm.joints.normalized`, but that's the official name for "
      "something else (`end_effector.joints.normalized`)");
  ExpectSays(said, "What this lab reads is called `arm_joints`.");
}

TEST(OfficialNamesTest, APrivateLabHearsOfAMisspelledOfficialName) {
  ExpectSays(
      test::SaidWhenLoading(PrivateLab("arm_jonits", "arm.joints.normalized")),
      "observation `arm_jonits` isn't an official name. Did you mean `arm_joints`, which reads the "
      "same?");
}

TEST(OfficialNamesTest, OfficialAndNewNamesSayNothing) {
  ExpectQuiet(PrivateLab("arm_joints", "arm.joints.normalized"));
  ExpectQuiet(PrivateLab("elbow_and_wrist", "arm.joints.normalized"));
  // One more of a series, not a misspelled `obstacle_0_position`.
  ExpectQuiet(PrivateLab(
      "obstacle_9_position",
      "cube.translation_from_base",
      "tasks/yam_lift_cube/yam_lift_cube.superdex_lab"));
}

// A list only gives advice, so a bad one mustn't stop a lab or hide what the good ones say.
TEST(OfficialNamesTest, ABadListIsReportedAndLeftOut) {
  std::filesystem::path const lab = PrivateLab("joint_pos_norm", "arm.joints.normalized");
  std::ofstream{lab.parent_path() / "observation_names.json"}
      << R"({"observations": {"joint_pos_norm": {"reads": {"arm.joints.normalized": )"
      << R"({"what": "The arm.", "unit": "none"}}}}})";
  std::filesystem::create_directories(lab.parent_path() / "internal" / "observation_names.json");

  std::string const said = test::SaidWhenLoading(lab);

  ExpectSays(said, "observation_names.json: needs `critic`, an object of names");
  ExpectSays(said, "the official name for something else");
}

TEST(OfficialNamesTest, AListThatCannotBeParsedIsReportedAndLeftOut) {
  for (auto const& [version, problem] : std::vector<std::pair<std::string, std::string>>{
           {"1e999", "has a number that is too large"},
           {std::string(101, '[') + std::string(101, ']'), "syntax error"},
           {R"(1, "version": 2)", "sets `version` twice"}}) {
    std::filesystem::path const lab = PrivateLab("joint_pos_norm", "arm.joints.normalized");
    std::ofstream{lab.parent_path() / "observation_names.json"}
        << R"({"observations": {}, "critic": {}, "version": )" << version << "}";

    std::string const said = test::SaidWhenLoading(lab);

    ExpectSays(said, "observation_names.json: " + problem);
    ExpectSays(said, "the official name for something else");
  }
}
