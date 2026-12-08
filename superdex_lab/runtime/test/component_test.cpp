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

#include "component_test_bed.h"
#include "component_test_kinds.h"
#include "frame_banks.h"
#include "lab_files.h"
#include "lift_lab.h"
#include "superdex_assets.h"
#include "test_kinds.h"

#include <mochi_physics/mochi_physics.h>
#include <superdex_lab/component.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_recorder/frame_bank.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace superdex::lab;
using superdex::lab::test::kTestKinds;
using superdex::lab::test::Spec;

namespace {

class ComponentTest : public testing::Test {
 protected:
  void SetUp() override {
    config = test::LiftLab();
  }

  LabConfig config;
};

// A component that lifts the cube in Advance: the record shows the cube where the step left it,
// the critic and observation where Advance put it.
// A component left without a required param refuses the lab, naming the component, its kind and
// the key.
TEST_F(ComponentTest, AMissingRequiredParamNamesTheComponentKindAndKey) {
  config.commands = {Spec("aim_cube", "aim", "{}")};
  ComponentTestBed bed{config, kTestKinds};

  EXPECT_FALSE(bed.Built());
  EXPECT_NE(
      bed.BuildError().find("command aim_cube (aim): params: missing key 'object'"),
      std::string::npos)
      << bed.BuildError();
}

TEST_F(ComponentTest, RecordsSeeTheStateBeforeAdvanceAndObservationsAfter) {
  config.record = {"cube.translation_from_base"};
  config.critic = {"cube.translation_from_base"};
  config.commands = {Spec("lift", "lifter", R"({"dz": 0.1})")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  bed.Step();

  std::vector<float> const recorded = bed.Record("cube.translation_from_base");
  std::vector<float> const critic = bed.Critic("cube.translation_from_base");
  EXPECT_NEAR(critic[2] - recorded[2], 0.1f, 1e-5f);
  EXPECT_NEAR(critic[0], recorded[0], 1e-5f);
  EXPECT_EQ(bed.Observation("cube.translation_from_base"), critic);
}

// A record of what Sense derives from the step's physics shows the previous step's value by default
// under senseTiming "previous" (records read before Sense) and this step's by default ("live"); the
// cube, lifted in each Advance, is at a new height every step.
TEST_F(ComponentTest, SenseTimingDecidesWhichStepARecordOfASenseOutputShows) {
  config.record = {"cube.translation_from_base", "height.z"};
  config.commands = {
      Spec("lift", "lifter", R"({"dz": 0.1})"), Spec("height", "height_sensor", "{}")};
  // The cube's recorded height and the recorded Sense output after each of three steps.
  auto const heights = [](LabConfig const& lab) {
    ComponentTestBed bed{lab, kTestKinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    std::vector<std::pair<float, float>> rows;
    for (int step = 0; step < 3; ++step) {
      bed.Step();
      rows.emplace_back(bed.Record("cube.translation_from_base")[2], bed.Record("height.z")[0]);
    }
    return rows;
  };
  LabConfig live = config;
  config.senseTiming = "previous";

  std::vector<std::pair<float, float>> const before = heights(config);
  std::vector<std::pair<float, float>> const now = heights(live);

  ASSERT_EQ(before.size(), 3u);
  ASSERT_EQ(now.size(), 3u);
  for (std::size_t k = 1; k < 3; ++k) {
    EXPECT_GT(std::abs(before[k].first - before[k - 1].first), 0.05f) << k;
    EXPECT_FLOAT_EQ(before[k].second, before[k - 1].first) << k;
    EXPECT_FLOAT_EQ(now[k].second, now[k].first) << k;
  }
}

// A termination on a Sense output ends the episode one decision earlier by default ("live") than
// under "previous": with the threshold between the cube's heights after the first and second
// decisions, the default order sees the second decision's height only at the third.
TEST_F(ComponentTest, UnderLiveSenseTimingATerminationOnASenseOutputEndsADecisionEarlier) {
  config.record = {"cube.translation_from_base"};
  config.commands = {
      Spec("lift", "lifter", R"({"dz": 0.1})"), Spec("height", "height_sensor", "{}")};
  std::vector<float> heights;
  {
    ComponentTestBed bed{config, kTestKinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    for (int step = 0; step < 2; ++step) {
      bed.Step();
      heights.push_back(bed.Record("cube.translation_from_base")[2]);
    }
  }
  ASSERT_GT(heights[1], heights[0] + 0.05f);
  config.terminations = {TerminationSpec{
      .name = "high", .feature = "height.z", .threshold = (heights[0] + heights[1]) / 2}};
  // The decision at which the episode ends, and its failure.
  auto const ending = [](LabConfig const& lab) {
    ComponentTestBed bed{lab, kTestKinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    TaskEpisodeResult const result = bed.RunToEnd();
    return std::make_pair(result.steps, result.failure);
  };
  LabConfig live = config;
  config.senseTiming = "previous";

  auto const [previousSteps, previousFailure] = ending(config);
  auto const [liveSteps, liveFailure] = ending(live);

  EXPECT_EQ(liveFailure, "high");
  EXPECT_EQ(previousFailure, "high");
  EXPECT_EQ(previousSteps, liveSteps + 1);
}

// Records snapshot outputs before Advance and Update, as the reset's Update left them;
// observations sample them after.
TEST_F(ComponentTest, RecordsSnapshotOutputsBeforeAdvanceAndUpdate) {
  config.observation = {"lift.updates", "lift.advances"};
  config.record = {"lift.updates", "lift.advances"};
  config.commands = {Spec("lift", "lifter", "{}")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  bed.Step();

  EXPECT_EQ(bed.Record("lift.updates"), std::vector<float>{1});
  EXPECT_EQ(bed.Record("lift.advances"), std::vector<float>{0});
  EXPECT_EQ(bed.Observation("lift.updates"), std::vector<float>{2});
  EXPECT_EQ(bed.Observation("lift.advances"), std::vector<float>{1});
}

// A `feature` term `name` on the one-wide feature `feature`, of weight `weight` as a reward.
TermSpec FeatureTermOn(std::string name, std::string const& feature, double weight = 1.0) {
  return {
      .name = std::move(name),
      .kind = "feature",
      .params = R"({"feature": ")" + feature + R"("})",
      .weight = weight};
}

// The tests check which decision's value each reader of a component's outputs sees. The
// decision_counter "count" writes the index k of each decision (1, 2, ... after a reset) to
// count.sensed in its Sense and to count.updated in its Update. A reset runs no Sense and writes
// 0 to both. Under "live" (the default), Sense runs before the runtime reads the decision's
// records and terminations. Under "previous", it runs after them.
class DecisionCounterTest : public ComponentTest {
 protected:
  // The count the terminations hold at, and the decisions the per-decision tests take.
  static constexpr int kDecisions = 3;
  static constexpr double kWeight = 2.0;

  void SetUp() override {
    ComponentTest::SetUp();
    config.commands = {Spec("count", "decision_counter", "{}")};
    kinds = kTestKinds;
    RegisterCoreKinds(kinds);
  }

  // `config` under the default sense timing, "live", and under "previous".
  [[nodiscard]] std::vector<std::pair<std::string, LabConfig>> Timings() const {
    LabConfig previous = config;
    previous.senseTiming = "previous";
    return {{"live", config}, {"previous", std::move(previous)}};
  }

  // If `substeps` is true, the termination samples `feature` at every physics substep. If not,
  // it samples at the decision.
  [[nodiscard]] static TerminationSpec Counted(std::string feature, bool substeps) {
    return {
        "counted",
        std::move(feature),
        TerminationSpec::Compare::AtLeast,
        static_cast<float>(kDecisions),
        substeps};
  }

  // The decision at which an episode of `lab` ends, and the termination that ended it.
  [[nodiscard]] std::pair<int, std::string> Ending(LabConfig const& lab) const {
    ComponentTestBed bed{lab, kinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    if (!bed.Built()) {
      return {};
    }
    bed.Reset();
    TaskEpisodeResult const result = bed.RunToEnd();
    return {static_cast<int>(result.steps), result.failure};
  }

  LabKinds kinds;
};

// In either timing, the runtime evaluates terms after the decision's Sense. So terms read the
// Sense output of their own decision.
TEST_F(DecisionCounterTest, TermsReadTheirOwnDecisionsSenseOutput) {
  config.metrics = {FeatureTermOn("sensed_metric", "count.sensed")};
  config.rewards = {FeatureTermOn("sensed_reward", "count.sensed", kWeight)};
  for (auto const& [timing, lab] : Timings()) {
    ComponentTestBed bed{lab, kinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    double const dt = bed.Env().Spec().controlDt;
    for (int k = 1; k <= kDecisions; ++k) {
      bed.Step();

      ComponentTestBed::Written const terms = bed.Terms();
      EXPECT_EQ(terms.metrics, std::vector<float>{static_cast<float>(k)}) << timing << ", " << k;
      ASSERT_EQ(terms.rewards.size(), 1u);
      EXPECT_FLOAT_EQ(terms.rewards[0], static_cast<float>(kWeight * k * dt))
          << timing << ", " << k;
    }
  }
}

// Under "live", a record reads the Sense output of its own decision. Under "previous", it reads
// the Sense output of the previous decision.
TEST_F(DecisionCounterTest, RecordsReadTheirOwnDecisionsSenseOutputOnlyUnderLiveTiming) {
  config.record = {"count.sensed"};
  for (auto const& [timing, lab] : Timings()) {
    int const lag = timing == "live" ? 0 : 1;
    ComponentTestBed bed{lab, kinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    EXPECT_EQ(bed.Record("count.sensed"), std::vector<float>{0.0f}) << timing;
    for (int k = 1; k <= kDecisions; ++k) {
      bed.Step();

      EXPECT_EQ(bed.Record("count.sensed"), std::vector<float>{static_cast<float>(k - lag)})
          << timing << ", " << k;
    }
  }
}

// Under "live", a termination sampled at the decision reads the Sense output of its own
// decision. Under "previous", it reads the Sense output of the previous decision.
TEST_F(
    DecisionCounterTest,
    DecisionTerminationsReadTheirOwnDecisionsSenseOutputOnlyUnderLiveTiming) {
  config.terminations = {Counted("count.sensed", /*substeps*/ false)};
  for (auto const& [timing, lab] : Timings()) {
    int const ends = timing == "live" ? kDecisions : kDecisions + 1;

    EXPECT_EQ(Ending(lab), (std::pair{ends, std::string{"counted"}})) << timing;
  }
}

// A decision's substeps run before its Sense. This is true in either timing. So a termination
// sampled at every physics substep reads the Sense output of the previous decision.
TEST_F(DecisionCounterTest, SubstepTerminationsReadThePreviousDecisionsSenseOutput) {
  config.terminations = {Counted("count.sensed", /*substeps*/ true)};
  for (auto const& [timing, lab] : Timings()) {
    EXPECT_EQ(Ending(lab), (std::pair{kDecisions + 1, std::string{"counted"}})) << timing;
  }
}

// In either timing, a decision's Update runs after its records, terminations and terms. So every
// reader sees an Update output one decision late. At the first decision, readers see the 0 that
// the reset's Update wrote.
TEST_F(DecisionCounterTest, EveryReaderSeesAnUpdateOutputOneDecisionLate) {
  config.record = {"count.updated"};
  config.metrics = {FeatureTermOn("updated_metric", "count.updated")};
  config.rewards = {FeatureTermOn("updated_reward", "count.updated", kWeight)};
  for (auto const& [timing, lab] : Timings()) {
    ComponentTestBed bed{lab, kinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    double const dt = bed.Env().Spec().controlDt;
    for (int k = 1; k <= kDecisions; ++k) {
      bed.Step();

      std::vector<float> const previous{static_cast<float>(k - 1)};
      ComponentTestBed::Written const terms = bed.Terms();
      EXPECT_EQ(bed.Record("count.updated"), previous) << timing << ", " << k;
      EXPECT_EQ(terms.metrics, previous) << timing << ", " << k;
      ASSERT_EQ(terms.rewards.size(), 1u);
      EXPECT_FLOAT_EQ(terms.rewards[0], static_cast<float>(kWeight * (k - 1) * dt))
          << timing << ", " << k;
    }
  }
  for (bool const substeps : {false, true}) {
    config.terminations = {Counted("count.updated", substeps)};
    for (auto const& [timing, lab] : Timings()) {
      EXPECT_EQ(Ending(lab), (std::pair{kDecisions + 1, std::string{"counted"}}))
          << timing << (substeps ? ", every substep" : ", at the decision");
    }
  }
}

// A non-finite action ends the episode before any component runs (but the reset's Update) or any
// sensor samples.
TEST_F(ComponentTest, NonFiniteStepRunsNoComponentAndSamplesNothing) {
  config.record = {"cube.translation_from_base", "lift.updates"};
  config.commands = {Spec("lift", "lifter", R"({"dz": 0.1})")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  std::vector<float> const before = bed.Record("cube.translation_from_base");

  bed.Step(
      std::vector<float>(bed.Env().Spec().action.Dim(), std::numeric_limits<float>::quiet_NaN()));

  EXPECT_EQ(bed.Env().Result().outcome, TaskOutcome::NonFinite);
  EXPECT_EQ(bed.Output("lift.updates"), std::vector<float>{1});
  EXPECT_EQ(bed.Output("lift.advances"), std::vector<float>{0});
  EXPECT_EQ(bed.Record("cube.translation_from_base"), before);
}

// A physics state that goes non-finite (here the cube's pose, written into Mochi between
// decisions) ends the next decision as NonFinite before the physics steps with it, naming the
// value, without an error; the next reset starts a fresh episode.
TEST_F(ComponentTest, ANonFiniteObjectStateEndsTheEpisodeCleanlyAndNamesIt) {
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  bed.Step();
  mochi::Actor* actor = nullptr;
  for (auto const& [handle, object] : bed.Env().TaskObjectActors()) {
    if (object == "cube") {
      actor = bed.Env().PhysicsScene().GetActor(handle);
    }
  }
  ASSERT_NE(actor, nullptr);
  std::string const cube{actor->GetName()};
  constexpr mochi::real kNan = std::numeric_limits<mochi::real>::quiet_NaN();
  actor->SetRootTransform(
      mochi::TransformRT{mochi::Quaternion::Identity(), mochi::Real3{kNan, 0_r, 0_r}},
      mochi::ErrorAssert{});

  bed.Step();

  // The root pose is the rotation's xyzw, then x y z: its x is value 4.
  EXPECT_EQ(bed.Env().Result().outcome, TaskOutcome::NonFinite);
  EXPECT_EQ(bed.Env().Result().nonFinite, "state: " + cube + " root pose[4]");
  EXPECT_DOUBLE_EQ(bed.Env().Result().advancedSeconds, bed.Env().Spec().controlDt);
  bed.Reset(1);
  EXPECT_EQ(bed.Env().Result().nonFinite, "");
  bed.Step();
  EXPECT_EQ(bed.Env().Result().outcome, TaskOutcome::Running);
}

// A component effect given a non-finite value does not apply; the next decision ends the episode
// as NonFinite naming the component and effect, without stepping.
TEST_F(ComponentTest, ANonFiniteEffectEndsTheEpisodeAtTheNextDecision) {
  config.commands = {Spec("poison", "poison", "{}")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  bed.Step();
  ASSERT_EQ(bed.Env().Result().outcome, TaskOutcome::Running);

  bed.Step();

  EXPECT_EQ(bed.Env().Result().outcome, TaskOutcome::NonFinite);
  EXPECT_EQ(bed.Env().Result().nonFinite, "effect: poison push");
  EXPECT_DOUBLE_EQ(bed.Env().Result().advancedSeconds, bed.Env().Spec().controlDt);
  bed.Reset(1);
  bed.Step();
  EXPECT_EQ(bed.Env().Result().outcome, TaskOutcome::Running);
}

// Advance and Update also run on an episode's last step, and a reset runs Update once.
TEST_F(ComponentTest, HooksRunOnTheLastStepAndResetRunsUpdateOnce) {
  config.maxSteps = 2;
  config.commands = {Spec("lift", "lifter", "{}")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  EXPECT_EQ(bed.RunToEnd().outcome, TaskOutcome::TimeLimit);
  EXPECT_EQ(bed.Output("lift.advances"), std::vector<float>{2});
  EXPECT_EQ(bed.Output("lift.updates"), std::vector<float>{3});
  bed.Reset(1);

  EXPECT_EQ(bed.Output("lift.updates"), std::vector<float>{4});
}

// A reset restores every output, so an episode's first observation does not depend on the episodes
// the env ran before.
TEST_F(ComponentTest, ResetClearsOutputs) {
  config.observation.emplace_back("clock.time");
  config.commands = {Spec("clock", "clock", "{}")};
  auto const firstObservation = [this](bool runEpisodeFirst) {
    ComponentTestBed bed{config, kTestKinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    if (!bed.Built()) {
      return std::vector<float>{};
    }
    if (runEpisodeFirst) {
      bed.Reset(3);
      bed.RunToEnd();
    }
    bed.Reset(7);
    std::vector<float> observation(bed.Env().Spec().observation.Dim());
    bed.Env().WriteObservation(observation, mochi::ErrorAssert{});
    return observation;
  };

  std::vector<float> const fresh = firstObservation(false);
  std::vector<float> const used = firstObservation(true);

  EXPECT_EQ(fresh, used);
}

TEST_F(ComponentTest, TerminationFailsWithItsName) {
  config.terminations = {
      {"too_low", "cube.translation_from_base", TerminationSpec::Compare::Below, 100.0f}};
  ComponentTestBed bed{config, LabKinds{}};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  bed.Step();

  EXPECT_EQ(bed.Env().Result().outcome, TaskOutcome::Failure);
  EXPECT_EQ(bed.Env().Result().failure, "too_low");
}

// A time-out termination (mjlab's time_out=True) ends the episode as a truncation: TimeLimit with
// its name, before the episode's own limit, which learners bootstrap as they do the time limit. A
// termination that fails the episode, holding at the same decision, wins: the episode failed.
TEST_F(ComponentTest, ATimeOutTerminationEndsTheEpisodeAsATruncation) {
  auto const run = [this](bool alsoFailing) {
    config.terminations = {
        {"ran_out", "cube.translation_from_base", TerminationSpec::Compare::Below, 100.0f}};
    config.terminations[0].timeOut = true;
    if (alsoFailing) {
      config.terminations.push_back(
          {"too_low", "cube.translation_from_base", TerminationSpec::Compare::Below, 100.0f});
    }
    ComponentTestBed bed{config, LabKinds{}};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    if (!bed.Built()) {
      return TaskEpisodeResult{};
    }
    bed.Reset();
    bed.Step();
    EXPECT_TRUE(bed.Env().Done());
    EXPECT_LT(bed.Env().Result().steps, bed.Env().Spec().maxSteps);
    return bed.Env().Result();
  };

  TaskEpisodeResult const truncated = run(false);
  TaskEpisodeResult const failed = run(true);

  EXPECT_EQ(truncated.outcome, TaskOutcome::TimeLimit);
  EXPECT_EQ(truncated.failure, "ran_out");
  EXPECT_EQ(truncated.steps, 1);
  EXPECT_EQ(failed.outcome, TaskOutcome::Failure);
  EXPECT_EQ(failed.failure, "too_low");
}

// A termination checked at every substep holds when its comparison held after any physics substep
// of the decision. Each Advance lifts the cube 3 mm; it falls back within the next decision,
// passing 0.15 m/s downward about 15 ms in and coming to rest on the table before the decision
// ends.
TEST_F(ComponentTest, TerminationAtEverySubstepHoldsWhenAnySubstepHeld) {
  config.commands = {Spec("lift", "lifter", R"({"dz": 0.003})")};
  auto const run = [this](bool substeps) {
    config.terminations = {
        {"falling",
         "cube.linear_velocity_from_base",
         TerminationSpec::Compare::Below,
         -0.15f,
         substeps}};
    ComponentTestBed bed{config, kTestKinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    if (!bed.Built()) {
      return TaskEpisodeResult{};
    }
    bed.Reset();
    return bed.RunToEnd();
  };

  TaskEpisodeResult const lastSubstep = run(false);
  TaskEpisodeResult const everySubstep = run(true);

  EXPECT_EQ(lastSubstep.outcome, TaskOutcome::TimeLimit);
  EXPECT_EQ(everySubstep.outcome, TaskOutcome::Failure);
  EXPECT_EQ(everySubstep.failure, "falling");
}

// A NaN value is a bug, not a failure: it ends the episode as NonFinite, as a non-finite state
// does, before any component runs after the step's physics.
TEST_F(ComponentTest, TerminationOnANanOutputEndsTheEpisodeAsNonFinite) {
  config.commands = {Spec("nan", "nan", "{}"), Spec("lift", "lifter", "{}")};
  config.terminations = {{"broken", "nan.value", TerminationSpec::Compare::Above, 0.0f}};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  bed.Step();

  EXPECT_EQ(bed.Env().Result().outcome, TaskOutcome::NonFinite);
  EXPECT_EQ(bed.Env().Result().failure, "termination");
  EXPECT_EQ(bed.Env().Result().steps, 1);
  EXPECT_EQ(bed.Output("lift.updates"), std::vector<float>{1});
  EXPECT_EQ(bed.Output("lift.advances"), std::vector<float>{0});
}

// A peak feature is each value's largest over the decision's physics substeps: the cube, lifted
// 3 mm by the last Advance, is highest after the second decision's first substep and back on the
// table when the decision ends.
TEST_F(ComponentTest, PeakFeatureIsEachValuesLargestOverTheDecisionsSubsteps) {
  config.commands = {Spec("lift", "lifter", R"({"dz": 0.003})")};
  config.record = {"cube.translation_from_base", "peak:cube.translation_from_base"};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  bed.Step();
  bed.Step();

  std::vector<float> const end = bed.Record("cube.translation_from_base");
  std::vector<float> const peak = bed.Record("peak:cube.translation_from_base");
  ASSERT_EQ(peak.size(), 3);
  EXPECT_GT(peak[2] - end[2], 0.002f);
  EXPECT_NEAR(peak[0], end[0], 1e-4f);
  EXPECT_NEAR(peak[1], end[1], 1e-4f);
}

// A termination reads a component's output as the previous Update left it: the reset's counts.
TEST_F(ComponentTest, TerminationReadsAComponentsOutputBeforeTheStepsUpdate) {
  config.commands = {Spec("lift", "lifter", "{}")};
  config.terminations = {{"enough", "lift.updates", TerminationSpec::Compare::AtLeast, 3.0f}};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  TaskEpisodeResult const result = bed.RunToEnd();

  EXPECT_EQ(result.outcome, TaskOutcome::Failure);
  EXPECT_EQ(result.failure, "enough");
  EXPECT_EQ(result.steps, 3);
}

TEST_F(ComponentTest, PoseOutputIsAnObjectOfTheGrammar) {
  config.observation = {"cube.translation_from_lift.goal"};
  config.commands = {Spec("lift", "lifter", "{}")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  bed.Reset();

  std::vector<float> const offset = bed.Observation("cube.translation_from_lift.goal");
  EXPECT_NEAR(offset[0], 0.0f, 1e-5f);
  EXPECT_NEAR(offset[1], 0.0f, 1e-5f);
  EXPECT_NEAR(offset[2], -0.2f, 1e-5f);
}

TEST_F(ComponentTest, UnknownParamsKindsAndFeaturesRefuseTheEnvFile) {
  config.commands = {Spec("lift", "lifter", R"({"dzz": 1})")};
  {
    ComponentTestBed misspelt{config, kTestKinds};
    EXPECT_FALSE(misspelt.Built());
    EXPECT_NE(misspelt.BuildError().find("params: unknown key 'dzz'"), std::string::npos)
        << misspelt.BuildError();
  }
  config.commands = {Spec("lift", "lifter", R"({"dz": "up"})")};
  {
    ComponentTestBed mistyped{config, kTestKinds};
    EXPECT_FALSE(mistyped.Built());
    EXPECT_NE(mistyped.BuildError().find("params: values do not fit"), std::string::npos)
        << mistyped.BuildError();
  }
  config.commands = {Spec("x", "nope", "{}")};
  {
    ComponentTestBed unknown{config, LabKinds{}};
    EXPECT_NE(unknown.BuildError().find("unknown command kind 'nope'"), std::string::npos)
        << unknown.BuildError();
  }
  // A command kind listed as an event.
  config.commands = {};
  config.events = {{.name = "x", .kind = "lifter"}};
  {
    ComponentTestBed misplaced{config, kTestKinds};
    EXPECT_NE(misplaced.BuildError().find("unknown event kind 'lifter'"), std::string::npos)
        << misplaced.BuildError();
  }
  config.events = {};
  config.terminations = {{"t", "lift.updates", TerminationSpec::Compare::Above, 1.0f}};
  {
    ComponentTestBed missing{config, kTestKinds};
    EXPECT_FALSE(missing.Built());
  }
}

// A config built in code gets the lab file's checks: an unknown delta mode, two components of one
// name and a record with history are refused.
TEST_F(ComponentTest, CreateChecksConfigsBuiltInCode) {
  // One test bed at a time (see ComponentTestBed).
  auto const refusal = [](LabConfig const& refused) {
    ComponentTestBed bed{refused, kTestKinds};
    EXPECT_FALSE(bed.Built());
    return bed.BuildError();
  };
  LabConfig action = config;
  action.actions.back().deltaFrom = "start";
  LabConfig named = config;
  named.commands = {Spec("c", "idle", "{}"), Spec("c", "idle", "{}")};
  LabConfig recorded = config;
  FeatureSpec history{"cube.translation_from_base"};
  history.history = 2;
  recorded.record = {history};

  std::string const badAction = refusal(action);
  std::string const badNames = refusal(named);
  std::string const badRecord = refusal(recorded);

  EXPECT_NE(badAction.find("deltaFrom must be"), std::string::npos) << badAction;
  EXPECT_NE(badNames.find("another event or command is named 'c'"), std::string::npos) << badNames;
  EXPECT_NE(badRecord.find("cannot have noise or history"), std::string::npos) << badRecord;
}

// Terminations read soft limits with the robot's factor, as terms do.
TEST_F(ComponentTest, TerminationsUseTheRobotsSoftLimits) {
  config.slots.at("right").softLimitFactor = 0.01;
  config.terminations = {
      {"limits", "arm.joints.soft_limit_violation", TerminationSpec::Compare::Above, 0.0f}};
  ComponentTestBed bed{config, LabKinds{}};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  bed.Step();

  EXPECT_EQ(bed.Env().Result().outcome, TaskOutcome::Failure);
  EXPECT_EQ(bed.Env().Result().failure, "limits");
}

// Components read features after effects may have moved the scene, so not record features.
TEST_F(ComponentTest, ComponentsCannotReadRecordFeatures) {
  config.commands = {Spec("lift", "lifter", R"({"read": "end_effector.effort"})")};
  ComponentTestBed bed{config, kTestKinds};

  EXPECT_FALSE(bed.Built());
  EXPECT_NE(bed.BuildError().find("record feature"), std::string::npos) << bed.BuildError();
}

TEST_F(ComponentTest, PoseClassWithoutAnObjectFailsTheBind) {
  config.commands = {Spec("p", "objectless", "{}")};
  ComponentTestBed bed{config, kTestKinds};

  EXPECT_FALSE(bed.Built());
  EXPECT_NE(bed.BuildError().find("pose class 'x' needs an object"), std::string::npos)
      << bed.BuildError();
}

// Effects apply at once and features read the world live: a component's Advance sees the cube
// where an earlier component's Advance put it.
TEST_F(ComponentTest, EffectsApplyAtOnceAndLaterHooksSeeThem) {
  config.record = {"cube.translation_from_base"};
  config.commands = {
      Spec("lift", "lifter", R"({"dz": 0.1})"),
      Spec("watch", "lifter", R"({"read": "cube.translation_from_base", "index": 2})")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  bed.Step();

  EXPECT_NEAR(
      bed.Output("watch.read")[0] - bed.Record("cube.translation_from_base")[2], 0.1f, 1e-5f);
}

TEST_F(ComponentTest, EnvFileReadsFeatureObjectsComponentsAndGlobals) {
  mochi::Error status;
  std::filesystem::path const base =
      test::SuperdexAssets(status) / "tasks/lift/lift_fr3_2f85.superdex_lab";
  std::filesystem::path const file =
      std::filesystem::temp_directory_path() / "superdex_component.superdex_lab";
  auto const load = [&](std::string const& changes, LabConfig& loaded, std::string& error) {
    return LoadLabFile(test::WriteLabFrom(base, changes, file).string(), loaded, error);
  };
  LabConfig loaded;
  std::string error;
  ASSERT_TRUE(load(
      R"("critic": [{"feature": "arm.joints"}, {"name": "b",
          "feature": "cube.translation_from_base", "noise": "Gaussian", "noiseStd": 0.5,
          "history": 3, "scale": [1, 2, 3]}],
         "commands": [{"name": "lift", "kind": "lifter", "params": {"dz": 0}}],
         "terminations": [{"name": "low", "feature": "cube.translation_from_base",
                           "compare": "Below", "threshold": 0}],
         "globals": [{"name": "gain", "default": 1, "eval": 2}])",
      loaded,
      error))
      << error;
  FeatureSpec expected{"cube.translation_from_base"};
  expected.name = "b";
  expected.noise = FeatureSpec::Noise::Gaussian;
  expected.noiseStd = 0.5;
  expected.history = 3;
  expected.scale = {1, 2, 3};
  EXPECT_EQ(loaded.critic, (std::vector<FeatureSpec>{"arm.joints", expected}));
  ASSERT_EQ(loaded.commands.size(), 1u);
  EXPECT_EQ(loaded.commands[0].kind, "lifter");
  ASSERT_EQ(loaded.terminations.size(), 1u);
  EXPECT_EQ(loaded.terminations[0].compare, TerminationSpec::Compare::Below);
  EXPECT_EQ(loaded.terminations[0].threshold, 0.0f);
  ASSERT_EQ(loaded.globals.size(), 1u);
  EXPECT_EQ(loaded.globals[0].evalValue, 2.0f);

  LabConfig refused;
  EXPECT_FALSE(load(
      R"("records": [{"feature": "cube.translation_from_base", "noise": "Uniform",
          "noiseLow": 0, "noiseHigh": 1}])",
      refused,
      error));
  EXPECT_NE(error.find("cannot have noise"), std::string::npos) << error;
  std::filesystem::remove(file);
}

} // namespace
