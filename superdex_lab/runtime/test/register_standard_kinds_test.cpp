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

#include <superdex_lab/controllers/lab_joint_pd.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/log_broadcaster.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string_view>
#include <thread>
#include <vector>

namespace superdex::lab {
namespace {

template <typename Kind>
std::vector<std::string_view> Names(KindList<Kind> const& kinds) {
  std::vector<std::string_view> names;
  for (Kind const& kind : kinds.All()) {
    names.push_back(kind.name);
  }
  return names;
}

int RegisterAndCountDuplicates(LabKinds& kinds) {
  int duplicates = 0;
  auto const registrationThread = std::this_thread::get_id();
  auto const capture = mochi::AddLogBroadcastCallback(
      [&](mochi::LogChannel channel, char const* message, char const*, int) {
        if (std::this_thread::get_id() != registrationThread ||
            channel != mochi::LogChannel::Warning) {
          return;
        }
        std::string_view const text{message};
        if (text.starts_with("LabKinds: '") && text.ends_with("' is registered already\n")) {
          ++duplicates;
        }
      });
  MOCHI_DEFER(mochi::RemoveLogBroadcastCallback(capture));
  RegisterStandardKinds(kinds);
  return duplicates;
}

TEST(RegisterStandardKindsTest, FreshRegistryHasNoDuplicateRegistrationAttempts) {
  LabKinds kinds;
  EXPECT_EQ(RegisterAndCountDuplicates(kinds), 0) << "See the duplicate LabKinds warnings above.";
}

TEST(RegisterStandardKindsTest, IncludesEveryCoreTerm) {
  LabKinds core;
  RegisterCoreKinds(core);
  LabKinds all;
  RegisterStandardKinds(all);

  ASSERT_FALSE(core.Terms().All().empty());
  for (TermKind const& term : core.Terms().All()) {
    SCOPED_TRACE(term.name);
    TermKind const* const found = all.Terms().Find(term.name);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->make, term.make);
  }
}

TEST(RegisterStandardKindsTest, SupportsTaskFamiliesScriptsAndControllers) {
  LabKinds kinds;
  RegisterStandardKinds(kinds);

  EXPECT_NE(kinds.Components().Find("position_command"), nullptr);
  EXPECT_NE(kinds.Components().Find("pose_command"), nullptr);
  EXPECT_NE(kinds.Terms().Find("track_linear_velocity"), nullptr);
  EXPECT_NE(kinds.Components().Find("orientation_goal"), nullptr);
  EXPECT_NE(kinds.ScriptedPolicies().Find("reachDls"), nullptr);
  EXPECT_NE(kinds.Curricula().Find("reorient_success_curriculum"), nullptr);
  auto const registrars = kinds.ControllerRegistrars();
  EXPECT_NE(
      std::find(registrars.begin(), registrars.end(), &RegisterLabControllers), registrars.end());
}

TEST(RegisterStandardKindsTest, RepeatedRegistrationKeepsNamesFactoriesAndControllerRegistrars) {
  LabKinds kinds;
  RegisterStandardKinds(kinds);
  LabKinds const before = kinds;

  RegisterStandardKinds(kinds);

  ASSERT_EQ(Names(kinds.Components()), Names(before.Components()));
  for (ComponentKind const& kind : before.Components().All()) {
    EXPECT_EQ(kinds.Components().Find(kind.name)->make, kind.make);
    EXPECT_EQ(kinds.Components().Find(kind.name)->event, kind.event);
  }
  ASSERT_EQ(Names(kinds.Terms()), Names(before.Terms()));
  for (TermKind const& kind : before.Terms().All()) {
    EXPECT_EQ(kinds.Terms().Find(kind.name)->make, kind.make);
  }
  ASSERT_EQ(Names(kinds.Curricula()), Names(before.Curricula()));
  for (CurriculumKind const& kind : before.Curricula().All()) {
    EXPECT_EQ(kinds.Curricula().Find(kind.name)->make, kind.make);
  }
  ASSERT_EQ(Names(kinds.ScriptedPolicies()), Names(before.ScriptedPolicies()));
  for (ScriptedPolicyKind const& kind : before.ScriptedPolicies().All()) {
    EXPECT_EQ(kinds.ScriptedPolicies().Find(kind.name)->load, kind.load);
  }
  auto const afterRegistrars = kinds.ControllerRegistrars();
  auto const beforeRegistrars = before.ControllerRegistrars();
  EXPECT_EQ(
      (std::vector<LabKinds::ControllerRegistrar>{afterRegistrars.begin(), afterRegistrars.end()}),
      (std::vector<LabKinds::ControllerRegistrar>{
          beforeRegistrars.begin(), beforeRegistrars.end()}));
}

std::unique_ptr<Term> CustomFeature(TermBind& /*bind*/) {
  return nullptr;
}

TEST(RegisterStandardKindsTest, PreservesExistingKindsWithTheSameName) {
  LabKinds kinds;
  kinds.Register(TermKind{.name = "feature", .make = &CustomFeature});

  EXPECT_EQ(RegisterAndCountDuplicates(kinds), 1);

  ASSERT_NE(kinds.Terms().Find("feature"), nullptr);
  EXPECT_EQ(kinds.Terms().Find("feature")->make, &CustomFeature);
}

} // namespace
} // namespace superdex::lab
