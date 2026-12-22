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

#include "terminations.h"

#include <superdex_lab/task_env_config.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

TerminationSpec Spec(
    std::string name,
    std::string feature,
    TerminationCompare compare,
    float threshold,
    bool substeps = false) {
  return {
      .name = std::move(name),
      .feature = std::move(feature),
      .compare = compare,
      .threshold = threshold,
      .substeps = substeps};
}

// Binds terminations whose features "a" and "b" read the fixture's values.
class TerminationsTest : public testing::Test {
 protected:
  void Bind(Terminations& terminations, std::vector<TerminationSpec> const& specs) {
    std::string error;
    EXPECT_TRUE(terminations.Bind(
        specs,
        [this](std::string_view feature, std::string&) { return Feature(feature == "a" ? a : b); },
        error))
        << error;
  }

  /* Samples after a decision's physics: the termination that holds, or "" for none. */
  static std::string Held(Terminations& terminations) {
    EXPECT_TRUE(terminations.Sample());
    std::string const* const held = terminations.Held();
    return held != nullptr ? *held : "";
  }

  std::vector<float> a{0.0f, 0.0f};
  std::vector<float> b{0.0f};

 private:
  static FeatureReader Feature(std::vector<float> const& values) {
    return {static_cast<int>(values.size()), [&values](mochi::Span<float> out) {
              std::copy(values.begin(), values.end(), out.begin());
            }};
  }
};

// Above and Below are strict, AtLeast is not; any value of the feature may hold.
TEST_F(TerminationsTest, ComparesEveryValueWithTheThreshold) {
  Terminations above;
  Terminations below;
  Terminations atLeast;
  Bind(above, {Spec("above", "a", TerminationCompare::Above, 1.0f)});
  Bind(below, {Spec("below", "a", TerminationCompare::Below, -1.0f)});
  Bind(atLeast, {Spec("at_least", "a", TerminationCompare::AtLeast, 1.0f)});

  a = {-1.0f, 1.0f};
  EXPECT_EQ(Held(above), "");
  EXPECT_EQ(Held(below), "");
  EXPECT_EQ(Held(atLeast), "at_least");

  a = {-1.5f, 1.5f};
  EXPECT_EQ(Held(above), "above");
  EXPECT_EQ(Held(below), "below");
}

// A NaN value is not finite and holds no comparison: TaskEnv ends the episode as NonFinite.
TEST_F(TerminationsTest, NanIsNotFiniteAndHoldsNoComparison) {
  for (TerminationSpec const& spec :
       {Spec("above", "a", TerminationCompare::Above, 1.0f),
        Spec("below", "a", TerminationCompare::Below, -1.0f),
        Spec("at_least", "a", TerminationCompare::AtLeast, 1.0f)}) {
    Terminations terminations;
    Bind(terminations, {spec});
    a = {0.0f, std::numeric_limits<float>::quiet_NaN()};

    EXPECT_FALSE(terminations.Sample());
    EXPECT_EQ(terminations.Held(), nullptr);
  }
}

// A NaN value at any substep of a substep termination makes the decision non-finite, also when the
// feature is finite again at its end.
TEST_F(TerminationsTest, NanAtAnySubstepIsNotFinite) {
  Terminations terminations;
  Bind(terminations, {Spec("touched", "a", TerminationCompare::Above, 1.0f, /*substeps*/ true)});
  terminations.BeginStep();
  a = {std::numeric_limits<float>::quiet_NaN(), 0.0f};
  terminations.SampleSubstep();
  a = {0.0f, 0.0f};
  terminations.SampleSubstep();
  EXPECT_FALSE(terminations.Sample());

  terminations.BeginStep();
  terminations.SampleSubstep();
  EXPECT_TRUE(terminations.Sample());
}

// The first termination in order that holds names the failure.
TEST_F(TerminationsTest, FirstThatHoldsNamesTheFailure) {
  Terminations terminations;
  Bind(
      terminations,
      {Spec("first", "a", TerminationCompare::Above, 0.0f),
       Spec("second", "b", TerminationCompare::Above, 0.0f)});
  EXPECT_EQ(Held(terminations), "");
  b = {1.0f};
  EXPECT_EQ(Held(terminations), "second");
  a = {0.0f, 1.0f};
  EXPECT_EQ(Held(terminations), "first");
}

// A time-out termination is reported apart from the others: Held names only terminations that
// fail the episode, HeldTimeOut only the time-outs, each the first in order that holds.
TEST_F(TerminationsTest, TimeOutTerminationsAreReportedApart) {
  TerminationSpec ranOut = Spec("ran_out", "b", TerminationCompare::Above, 0.0f);
  ranOut.timeOut = true;
  Terminations terminations;
  Bind(terminations, {Spec("failed", "a", TerminationCompare::Above, 0.0f), ranOut});

  EXPECT_EQ(Held(terminations), "");
  EXPECT_EQ(terminations.HeldTimeOut(), nullptr);
  b = {1.0f};
  EXPECT_EQ(Held(terminations), "");
  ASSERT_NE(terminations.HeldTimeOut(), nullptr);
  EXPECT_EQ(*terminations.HeldTimeOut(), "ran_out");
  a = {1.0f, 0.0f};
  EXPECT_EQ(Held(terminations), "failed");
  ASSERT_NE(terminations.HeldTimeOut(), nullptr);
  EXPECT_EQ(*terminations.HeldTimeOut(), "ran_out");
}

// A success termination is reported apart from the others too: HeldSuccess names only the
// successes, each the first in order that holds, and Held and HeldTimeOut never name one.
TEST_F(TerminationsTest, SuccessTerminationsAreReportedApart) {
  TerminationSpec won = Spec("won", "b", TerminationCompare::Above, 0.0f);
  won.success = true;
  TerminationSpec ranOut = Spec("ran_out", "b", TerminationCompare::Above, 0.0f);
  ranOut.timeOut = true;
  Terminations terminations;
  Bind(terminations, {Spec("failed", "a", TerminationCompare::Above, 0.0f), won, ranOut});

  EXPECT_EQ(terminations.HeldSuccess(), nullptr);
  b = {1.0f};
  EXPECT_EQ(Held(terminations), "");
  ASSERT_NE(terminations.HeldSuccess(), nullptr);
  EXPECT_EQ(*terminations.HeldSuccess(), "won");
  ASSERT_NE(terminations.HeldTimeOut(), nullptr);
  EXPECT_EQ(*terminations.HeldTimeOut(), "ran_out");
  a = {1.0f, 0.0f};
  EXPECT_EQ(Held(terminations), "failed");
  ASSERT_NE(terminations.HeldSuccess(), nullptr);
  EXPECT_EQ(*terminations.HeldSuccess(), "won");
}

// A substep termination holds after a decision when it held at any substep; one checked once
// reads only the feature now.
TEST_F(TerminationsTest, SubstepTerminationsHoldWhenAnySubstepHeld) {
  Terminations terminations;
  Bind(
      terminations,
      {Spec("touched", "a", TerminationCompare::Above, 0.0f, /*substeps*/ true),
       Spec("now", "b", TerminationCompare::Above, 0.0f)});
  terminations.BeginStep();
  a = {1.0f, 0.0f};
  b = {1.0f};
  terminations.SampleSubstep();
  a = {0.0f, 0.0f};
  b = {0.0f};
  terminations.SampleSubstep();
  EXPECT_EQ(Held(terminations), "touched");

  terminations.BeginStep();
  terminations.SampleSubstep();
  EXPECT_EQ(Held(terminations), "");
}

// A feature that does not resolve refuses the binding, naming the termination.
TEST_F(TerminationsTest, UnknownFeatureNamesTheTermination) {
  Terminations terminations;
  std::string error;
  EXPECT_FALSE(terminations.Bind(
      std::vector<TerminationSpec>{Spec("lost", "c", TerminationCompare::Above, 0.0f)},
      [](std::string_view, std::string& failure) -> FeatureReader {
        failure = "no feature 'c'";
        return {};
      },
      error));
  EXPECT_EQ(error, "termination lost: no feature 'c'");
}

// With `thresholds` each value has its own (the manipulation tasks' outside_box: a box's half
// extent per axis), and their count must be the feature's.
TEST_F(TerminationsTest, ThresholdsCompareEachValueWithItsOwn) {
  TerminationSpec spec = Spec("outside", "a", TerminationCompare::AtLeast, 0.0f);
  spec.thresholds = {0.3f, 0.4f};
  Terminations terminations;
  Bind(terminations, {spec});

  a = {0.29f, 0.39f};
  EXPECT_EQ(Held(terminations), "");
  a = {0.29f, 0.4f};
  EXPECT_EQ(Held(terminations), "outside");
  a = {0.3f, 0.0f};
  EXPECT_EQ(Held(terminations), "outside");

  spec.thresholds = {0.3f, 0.4f, 0.5f};
  Terminations mismatched;
  std::string error;
  EXPECT_FALSE(mismatched.Bind(
      std::vector<TerminationSpec>{spec},
      [this](std::string_view, std::string&) {
        return FeatureReader{
            2, [this](mochi::Span<float> out) { std::copy(a.begin(), a.end(), out.begin()); }};
      },
      error));
  EXPECT_EQ(error, "termination outside: thresholds holds 3 values for a feature of 2");
}

TEST_F(TerminationsTest, ThresholdScaleFeatureMultipliesThresholdsAndRejectsNonScalarOrNan) {
  TerminationSpec spec = Spec("lifted", "a", TerminationCompare::Above, 2.0f);
  spec.thresholdScaleFeature = "b";
  Terminations terminations;
  Bind(terminations, {spec});

  b = {0.1f}; // effective threshold = 0.2
  a = {0.19f, 0.0f};
  EXPECT_EQ(Held(terminations), "");
  a = {0.21f, 0.0f};
  EXPECT_EQ(Held(terminations), "lifted");

  b = {0.2f}; // effective threshold = 0.4
  EXPECT_EQ(Held(terminations), "");
  a = {0.41f, 0.0f};
  EXPECT_EQ(Held(terminations), "lifted");

  b = {std::numeric_limits<float>::quiet_NaN()};
  EXPECT_FALSE(terminations.Sample());

  TerminationSpec nonScalar = spec;
  nonScalar.thresholdScaleFeature = "a"; // width 2
  Terminations bad;
  std::string error;
  EXPECT_FALSE(bad.Bind(
      std::vector<TerminationSpec>{nonScalar},
      [this](std::string_view name, std::string&) {
        auto& src = name == "a" ? a : b;
        return FeatureReader{static_cast<int>(src.size()), [&src](mochi::Span<float> out) {
                               std::copy(src.begin(), src.end(), out.begin());
                             }};
      },
      error));
  EXPECT_NE(error.find("must have width 1"), std::string::npos) << error;
}

} // namespace
