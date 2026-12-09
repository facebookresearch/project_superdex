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

#include <superdex_lab/standard_kinds.h>

#include <gtest/gtest.h>
#include <picojson/picojson.h>

#include <sstream>

namespace superdex::lab {
namespace {

void TestRegistrar(robotics::RoboticsContext& /*robotics*/) {}

TEST(KindNamesTextTest, DescribesTheGivenRegistryAndEscapesNames) {
  LabKinds kinds;
  kinds.Register(TermKind{.name = "quoted\"term"});
  kinds.Register(TermKind{.name = "next"});
  kinds.Register(ComponentKind{.name = "component"});
  kinds.Register(CurriculumKind{.name = "curriculum"});
  kinds.Register(ScriptedPolicyKind{.name = "script"});
  kinds.Register(&TestRegistrar);

  picojson::value result;
  std::istringstream input{KindNamesText(kinds)};
  ASSERT_TRUE(picojson::parse(result, input).empty());
  ASSERT_TRUE(result.is<picojson::object>());
  auto const& names = result.get<picojson::object>();
  EXPECT_EQ(names.at("terms").serialize(), "[\"quoted\\\"term\",\"next\"]");
  EXPECT_EQ(names.at("components").serialize(), "[\"component\"]");
  EXPECT_EQ(names.at("curricula").serialize(), "[\"curriculum\"]");
  EXPECT_EQ(names.at("scripted_policies").serialize(), "[\"script\"]");
  EXPECT_EQ(names.at("controller_registrars").get<double>(), 1.0);
}

TEST(KindNamesTextTest, EmptyRegistryHasEmptyLists) {
  picojson::value result;
  std::istringstream input{KindNamesText(LabKinds{})};
  ASSERT_TRUE(picojson::parse(result, input).empty());
  auto const& names = result.get<picojson::object>();
  for (char const* const key : {"components", "terms", "curricula", "scripted_policies"}) {
    EXPECT_TRUE(names.at(key).get<picojson::array>().empty());
  }
  EXPECT_EQ(names.at("controller_registrars").get<double>(), 0.0);
}

} // namespace
} // namespace superdex::lab
