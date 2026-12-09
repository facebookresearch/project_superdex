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
#include <superdex_lab/tasks/dexhand.h>
#include <superdex_lab/term.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

using namespace superdex::lab;

namespace {

constexpr int64_t kWindowSteps = 24;

/* dexpbt_tolerance_curriculum's pooled scale after one window of kWindowSteps decisions per env
   that ended at common step `step`, from `scale`, its ended episodes summing `sum` (successes
   less minMeanSuccesses, plus the margin), bound afresh as the runtime binds it for each window. */
double PoolOnce(double scale, int64_t step, double sum) {
  LabKinds kinds;
  RegisterDexhandKinds(kinds);
  CurriculumKind const* kind = kinds.Curricula().Find("dexpbt_tolerance_curriculum");
  EXPECT_NE(kind, nullptr);
  TermBind bind{
      R"({"successes": "goal.successes", "minMeanSuccesses": 1.0, "intervalSteps": 3000,
          "shrink": 0.9, "min": 1.0})",
      [](std::string_view, int& width, std::string&) {
        width = 1;
        return 0;
      },
      0.02};
  std::unique_ptr<Curriculum> const curriculum = kind->make(bind);
  EXPECT_NE(curriculum, nullptr) << bind.Error();
  std::vector<double> stepSums(kWindowSteps, 0.0);
  stepSums.back() = sum;
  return curriculum->Pool(scale, {stepSums.data(), stepSums.size()}, {.commonStep = step});
}

} // namespace

// Two consecutive qualifying windows inside one interval shrink the scale once, not twice.
TEST(DexpbtToleranceCurriculumTest, ShrinksOncePerInterval) {
  double scale = 2.5;
  scale = PoolOnce(scale, 3000, 5.0);
  scale = PoolOnce(scale, 3000 + kWindowSteps, 5.0);

  EXPECT_DOUBLE_EQ(scale, 2.5 * 0.9);
}

// A qualifying window that crosses a multiple of the interval shrinks the scale; one that ends
// short of it, or one whose episodes average below minMeanSuccesses, does not.
TEST(DexpbtToleranceCurriculumTest, ShrinksOnlyWhenAQualifyingWindowCrossesTheInterval) {
  EXPECT_DOUBLE_EQ(PoolOnce(2.5, 2999, 5.0), 2.5);
  EXPECT_DOUBLE_EQ(PoolOnce(2.5, 6010, 5.0), 2.5 * 0.9);
  EXPECT_DOUBLE_EQ(PoolOnce(2.5, 6010, -3.0), 2.5);
}

// The tuning constants have no defaults: a curriculum without them is refused, naming each one.
TEST(DexpbtToleranceCurriculumTest, RefusesMissingConstants) {
  LabKinds kinds;
  RegisterDexhandKinds(kinds);
  TermBind bind{
      R"({"successes": "goal.successes", "shrink": 0.9})",
      [](std::string_view, int& width, std::string&) {
        width = 1;
        return 0;
      },
      0.02};

  EXPECT_EQ(kinds.Curricula().Find("dexpbt_tolerance_curriculum")->make(bind), nullptr);
  EXPECT_EQ(bind.Error(), "needs minMeanSuccesses, intervalSteps, min (required, no defaults)");
}

// The scale stops at min.
TEST(DexpbtToleranceCurriculumTest, StopsAtMin) {
  EXPECT_DOUBLE_EQ(PoolOnce(1.05, 3000, 5.0), 1.0);
  EXPECT_DOUBLE_EQ(PoolOnce(1.0, 6000, 5.0), 1.0);
}
