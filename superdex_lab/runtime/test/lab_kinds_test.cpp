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

#include <superdex_lab/lab_kinds.h>

#include <gtest/gtest.h>

#include <memory>

namespace superdex::lab {
namespace {

std::unique_ptr<Term> First(TermBind& /*bind*/) {
  return nullptr;
}

std::unique_ptr<Term> Second(TermBind& /*bind*/) {
  return nullptr;
}

// Kinds are found by name; a second kind of a name already registered is ignored.
TEST(LabKindsTest, FindsKindsByNameAndKeepsTheFirstOfAName) {
  LabKinds kinds;
  kinds.Register(TermKind{.name = "a", .make = &First});
  kinds.Register(TermKind{.name = "b", .make = &First});
  kinds.Register(TermKind{.name = "a", .make = &Second});

  ASSERT_NE(kinds.Terms().Find("a"), nullptr);
  EXPECT_EQ(kinds.Terms().Find("a")->make, &First);
  EXPECT_EQ(kinds.Terms().Find("c"), nullptr);
  EXPECT_EQ(kinds.Curricula().Find("a"), nullptr);
  EXPECT_EQ(kinds.Terms().Names(), "a, b");
}

void RegisterNone(robotics::RoboticsContext& /*robotics*/) {}

// A controller registrar registered twice is kept once.
TEST(LabKindsTest, KeepsEachControllerRegistrarOnce) {
  LabKinds kinds;
  kinds.Register(&RegisterNone);
  kinds.Register(&RegisterNone);

  ASSERT_EQ(kinds.ControllerRegistrars().size(), 1U);
  EXPECT_EQ(kinds.ControllerRegistrars()[0], &RegisterNone);
}

} // namespace
} // namespace superdex::lab
