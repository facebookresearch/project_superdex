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
#include "test_helpers.h"
#include "test_kinds.h"

#include <mochi_physics/mochi_physics.h>
#include <superdex_lab/component.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_recorder/frame_bank.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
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

// Writes one rotation, off unit length by a rounding error, to two pose outputs.
class AlmostUnit final : public superdex::lab::Component {
 public:
  static std::unique_ptr<superdex::lab::Component> Make(BindContext& ctx) {
    auto poses = std::make_unique<AlmostUnit>();
    poses->_outputs = {
        ctx.Output("any", 7, /*isPose*/ true),
        ctx.Output("unit", 7, /*isPose*/ true, /*inFrameOf*/ {}, /*isUnit*/ true)};
    return poses;
  }
  void Reset(StepContext& ctx) override {
    for (int const output : _outputs) {
      std::ranges::copy(kRotation, ctx.Output(output).begin() + 3);
    }
  }
  static constexpr std::array<float, 4> kRotation{0.5f, 0.5f, 0.5f, 0.5000004f};

 private:
  std::array<int, 2> _outputs{};
};

// A pose that a component passes on isn't rounded a second time.
TEST_F(ComponentTest, AUnitPoseOutputStaysAsItWasWritten) {
  config.observation = {"poses.any.rotation_from_base.quat", "poses.unit.rotation_from_base.quat"};
  config.commands = {Spec("poses", "almost_unit", "{}")};
  LabKinds kinds = kTestKinds;
  kinds.Register(ComponentKind{.name = "almost_unit", .make = &AlmostUnit::Make});
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  std::vector<float> const written{AlmostUnit::kRotation.begin(), AlmostUnit::kRotation.end()};
  EXPECT_EQ(bed.Observation("poses.unit.rotation_from_base.quat"), written);
  EXPECT_NE(bed.Observation("poses.any.rotation_from_base.quat"), written);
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

// A success termination ends the episode as Success with its name, terminal, before the episode's
// own limit, and the task_success term counts it as it counts the task's success. A termination
// that fails the episode, holding at the same decision, wins; a success beats a time-out.
TEST_F(ComponentTest, ASuccessTerminationEndsTheEpisodeAsASuccess) {
  LabKinds kinds;
  RegisterCoreKinds(kinds);
  config.metrics = {{.name = "won", .kind = "task_success"}};
  auto const run = [&](std::vector<TerminationSpec> const& also) {
    config.terminations = {
        {"plan_won", "cube.translation_from_base", TerminationSpec::Compare::Below, 100.0f}};
    config.terminations[0].success = true;
    config.terminations.insert(config.terminations.end(), also.begin(), also.end());
    ComponentTestBed bed{config, kinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    if (!bed.Built()) {
      return std::pair{TaskEpisodeResult{}, std::vector<float>{}};
    }
    bed.Reset();
    bed.Step();
    EXPECT_TRUE(bed.Env().Done());
    return std::pair{bed.Env().Result(), bed.Terms().metrics};
  };
  TerminationSpec ranOut{
      "ran_out", "cube.translation_from_base", TerminationSpec::Compare::Below, 100.0f};
  ranOut.timeOut = true;
  TerminationSpec const tooLow{
      "too_low", "cube.translation_from_base", TerminationSpec::Compare::Below, 100.0f};

  auto const [won, wonMetrics] = run({});
  auto const [failed, failedMetrics] = run({tooLow});
  auto const [beforeTimeOut, beforeTimeOutMetrics] = run({ranOut});

  EXPECT_EQ(won.outcome, TaskOutcome::Success);
  EXPECT_EQ(won.failure, "plan_won");
  EXPECT_EQ(won.steps, 1);
  EXPECT_EQ(wonMetrics, std::vector<float>{1.0f});
  EXPECT_EQ(failed.outcome, TaskOutcome::Failure);
  EXPECT_EQ(failed.failure, "too_low");
  EXPECT_EQ(failedMetrics, std::vector<float>{0.0f});
  EXPECT_EQ(beforeTimeOut.outcome, TaskOutcome::Success);
  EXPECT_EQ(beforeTimeOut.failure, "plan_won");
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

// A substep termination sees each substep's peak count, including the last one.
TEST_F(ComponentTest, SubstepTerminationSeesCurrentSubstepsPeakCapture) {
  int substeps = 0;
  {
    LabConfig probe = config;
    probe.record = {"substeps_above:-100:cube.translation_from_base"};
    ComponentTestBed bed{probe, kTestKinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    bed.Step();
    substeps = static_cast<int>(bed.Record("substeps_above:-100:cube.translation_from_base")[0]);
  }
  ASSERT_GT(substeps, 1);
  config.terminations = {
      {"all_substeps",
       "substeps_above:-100:cube.translation_from_base",
       TerminationSpec::Compare::AtLeast,
       static_cast<float>(substeps),
       /*substeps*/ true}};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  TaskEpisodeResult const result = bed.RunToEnd();

  EXPECT_EQ(result.outcome, TaskOutcome::Failure);
  EXPECT_EQ(result.failure, "all_substeps");
  EXPECT_EQ(result.steps, 1);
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

TEST_F(ComponentTest, RigidEntityFeaturesSeePoseOutputsAddedAfterAnEarlierEntityRead) {
  config.entities = {{"cube_proxy", "cube"}};
  config.observation = {
      "cube_proxy.translation_from_base", "cube_proxy.translation_from_lift.goal"};
  config.events = {Spec(
      "before", "dr_reader", R"({"feature": "cube_proxy.translation_from_base", "width": 3})")};
  config.commands = {Spec("lift", "lifter", "{}")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  bed.Reset();

  std::vector<float> const fromBase = bed.Observation("cube_proxy.translation_from_base");
  std::vector<float> const goal = bed.Output("lift.goal");
  std::vector<float> const offset = bed.Observation("cube_proxy.translation_from_lift.goal");
  ASSERT_EQ(fromBase.size(), 3u);
  ASSERT_GE(goal.size(), 3u);
  ASSERT_EQ(offset.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(offset[i], fromBase[i] - goal[i], 1e-5f) << i;
  }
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

// A component reaches a robot controller by its scene entry name, whatever its input: the Lift
// robot's arm drives as many DOFs as its joint group has joints.
TEST_F(ComponentTest, AComponentReachesARobotControllerByName) {
  config.commands = {Spec("probe", "controller_probe", R"({"controller": "arm"})")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  bed.Reset();

  EXPECT_EQ(bed.Output("probe.dofs")[0], static_cast<float>(bed.Observation("arm.joints").size()));
}

TEST_F(ComponentTest, AnUnknownControllerRefusesTheLab) {
  config.commands = {Spec("probe", "controller_probe", R"({"controller": "nope"})")};
  ComponentTestBed bed{config, kTestKinds};

  EXPECT_FALSE(bed.Built());
  EXPECT_NE(bed.BuildError().find("the robot has no controller nope"), std::string::npos)
      << bed.BuildError();
}

// The finger tip link the contact pair tests pair with the cube.
constexpr char const* kTip = "2f_85_left_finger_tip_link";

// The scene actor named `name` or ending in "/<name>", a robot link's (`link`) or not.
mochi::Actor* ActorNamed(mochi::Scene& scene, std::string const& name, bool link) {
  mochi::Actor* found = nullptr;
  scene.ForEachActor([&](mochi::Actor* actor) {
    std::string_view const actorName = actor->GetName();
    if (found == nullptr && actor->IsNestedLinkActor() == link &&
        (actorName == name || actorName.ends_with("/" + name))) {
      found = actor;
    }
  });
  return found;
}

// The contact override of the cube and the finger tip now, none for no override.
std::optional<mochi::ContactPairParamsOverride> CubeTipOverride(TaskEnv& env) {
  mochi::Scene& scene = env.PhysicsScene();
  mochi::Actor const* const cube = ActorNamed(scene, "cube", /*link*/ false);
  mochi::Actor const* const tip = ActorNamed(scene, kTip, /*link*/ true);
  EXPECT_NE(cube, nullptr);
  EXPECT_NE(tip, nullptr);
  if (cube == nullptr || tip == nullptr) {
    return std::nullopt;
  }
  mochi::Error error;
  if (!scene.HasContactPairParamsOverride(cube->GetHandle(), tip->GetHandle(), error)) {
    return std::nullopt;
  }
  return scene.GetContactPairParamsOverride(cube->GetHandle(), tip->GetHandle(), error);
}

std::string PairSwitchParams(std::string const& more = {}) {
  return R"({"other": "link:)" + std::string{kTip} + R"(")" + more + "}";
}

// A pair a component sets holds its fields through the episode; the next reset returns it to no
// override, as the env was built.
TEST_F(ComponentTest, AContactPairAComponentSetsHoldsUntilTheNextReset) {
  config.commands = {Spec("pairs", "pair_switch", PairSwitchParams())};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  ASSERT_FALSE(CubeTipOverride(bed.Env()));
  mochi::ContactPairParamsOverride expected;
  expected.coulombFrictionCoefficient = static_cast<mochi::real>(0.25);
  expected.frictionFalloffVel = static_cast<mochi::real>(1e-3);

  bed.Reset(0);
  bed.Step();
  std::optional<mochi::ContactPairParamsOverride> const during = CubeTipOverride(bed.Env());
  bed.Reset(1);

  EXPECT_EQ(during, expected);
  EXPECT_FALSE(CubeTipOverride(bed.Env()));
}

// A pair with a lab contactPairs override keeps the lab's fields under the component's, and the
// next reset returns it to the lab's.
TEST_F(ComponentTest, AContactPairReturnsToTheLabsOverrideAtTheNextReset) {
  ContactPairSpec lab{.pair = std::string{"pair/spawn/cube|bot/fr3_2f85/links/"} + kTip};
  lab.params.penaltyCoefficient = static_cast<mochi::real>(2e5);
  config.contactPairs = {lab};
  config.commands = {Spec("pairs", "pair_switch", PairSwitchParams())};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  mochi::ContactPairParamsOverride set = lab.params;
  set.coulombFrictionCoefficient = static_cast<mochi::real>(0.25);
  set.frictionFalloffVel = static_cast<mochi::real>(1e-3);

  bed.Reset(0);
  std::optional<mochi::ContactPairParamsOverride> const during = CubeTipOverride(bed.Env());
  bed.Reset(1);

  EXPECT_EQ(during, set);
  EXPECT_EQ(CubeTipOverride(bed.Env()), lab.params);
}

// Clearing a pair returns it to the lab's override at once.
TEST_F(ComponentTest, ClearingAContactPairReturnsItToTheLabsOverride) {
  ContactPairSpec lab{.pair = std::string{"pair/spawn/cube|bot/fr3_2f85/links/"} + kTip};
  lab.params.penaltyCoefficient = static_cast<mochi::real>(2e5);
  config.contactPairs = {lab};
  config.commands = {Spec("pairs", "pair_switch", PairSwitchParams(R"(, "clear": true)"))};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  bed.Reset(0);

  EXPECT_EQ(CubeTipOverride(bed.Env()), lab.params);
}

TEST_F(ComponentTest, AContactPairNeedsTwoKnownBodies) {
  {
    config.commands = {Spec("pairs", "pair_switch", R"({"other": "nope"})")};
    ComponentTestBed unknown{config, kTestKinds};

    EXPECT_FALSE(unknown.Built());
    EXPECT_NE(unknown.BuildError().find("the task has no object 'nope'"), std::string::npos)
        << unknown.BuildError();
  }
  {
    config.commands = {Spec("pairs", "pair_switch", R"({"same": true})")};
    ComponentTestBed same{config, kTestKinds};
    ASSERT_TRUE(same.Built()) << same.BuildError();

    mochi::Error error;
    same.Env().Reset(0, error);

    EXPECT_FALSE(error.IsOK());
  }

  // Two separate ContactBody("cube") bindings must deduplicate to the same body ID and fail.
  LabConfig dupConfig = config;
  dupConfig.commands = {Spec("pairs", "pair_switch", R"({"body": "cube", "other": "cube"})")};
  ComponentTestBed dup{dupConfig, kTestKinds};
  ASSERT_TRUE(dup.Built()) << dup.BuildError();

  mochi::Error dupError;
  dup.Env().Reset(0, dupError);

  EXPECT_FALSE(dupError.IsOK());
}

// builtPairs is snapshotted at build time (before episodic DR), so ClearContactPair and
// RestoreContactPairs restore the build-time override instead of freezing and leaking episode 0's
// episodic pair_contact DR draw.
TEST_F(ComponentTest, AContactPairClearAndResetDoNotLeakEpisodicPairContactDr) {
  std::string const pairTarget = std::string{"pair/spawn/cube|bot/fr3_2f85/links/"} + kTip;
  ContactPairSpec lab{.pair = pairTarget};
  lab.params.penaltyCoefficient = static_cast<mochi::real>(2e5);
  config.contactPairs = {lab};
  config.events = {
      {"ep_friction",
       "randomize_field",
       R"({"field": "pair_contact.coulombFrictionCoefficient", "target": ")" + pairTarget +
           R"(", "temporal": "reset", "distribution": ["uniform", 0.5, 0.9]})"}};
  // On episode 0 decision 1, SetContactPair then ClearContactPair; build-time override has no
  // coulombFrictionCoefficient, so ClearContactPair must restore lab.params rather than ep 0's DR.
  config.commands = {
      Spec("pairs", "pair_switch", PairSwitchParams(R"(, "clear": true, "decision": 1)"))};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  bed.Reset(0);
  std::optional<mochi::ContactPairParamsOverride> const afterReset0 = CubeTipOverride(bed.Env());
  ASSERT_TRUE(afterReset0.has_value());
  ASSERT_TRUE(afterReset0->coulombFrictionCoefficient.has_value());
  mochi::real const ep0Friction = *afterReset0->coulombFrictionCoefficient;
  EXPECT_GE(ep0Friction, static_cast<mochi::real>(0.5));
  EXPECT_LE(ep0Friction, static_cast<mochi::real>(0.9));

  bed.Step();
  EXPECT_EQ(CubeTipOverride(bed.Env()), lab.params);

  // Across a reset, episode 1 gets its own fresh episodic DR draw on top of build-time lab.params.
  bed.Reset(1);
  std::optional<mochi::ContactPairParamsOverride> const afterReset1 = CubeTipOverride(bed.Env());
  ASSERT_TRUE(afterReset1.has_value());
  EXPECT_EQ(afterReset1->penaltyCoefficient, lab.params.penaltyCoefficient);
  EXPECT_FALSE(afterReset1->frictionFalloffVel.has_value());
  ASSERT_TRUE(afterReset1->coulombFrictionCoefficient.has_value());
  EXPECT_NE(*afterReset1->coulombFrictionCoefficient, ep0Friction);
}

// A startup DR entry's values are the feature "dr.<entry name>", whole and from the first reset's
// events on: a per-axis scale of the cube's prefab reads back as drawn.
TEST_F(ComponentTest, AComponentReadsAStartupDrEntrysValuesByItsName) {
  config.events = {
      {"cube_size",
       "randomize_field",
       R"({"field": "body.shape_scale", "target": "spawn/cube", "temporal": "startup",
           "distribution": ["uniform_box", [0.9, 1.0, 1.2], [0.9, 1.0, 1.2]]})"},
      Spec("size", "dr_reader", R"({"feature": "dr.cube_size", "width": 3})")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  bed.Reset();

  std::vector<float> const values = bed.Output("size.values");
  ASSERT_EQ(values.size(), 3u);
  EXPECT_FLOAT_EQ(values[0], 0.9f);
  EXPECT_FLOAT_EQ(values[1], 1.0f);
  EXPECT_FLOAT_EQ(values[2], 1.2f);
}

/* The Lift lab's gripper slice: absolute, its offset `offset`, its clipEach `clipEach`. */
void SetGripperSlice(
    LabConfig& config,
    std::string const& offset,
    std::vector<mochi::real> const& clipEach) {
  for (ActionSpec& action : config.actions) {
    if (action.controller == "end_effector") {
      action.offset = offset;
      action.scale = {0.4};
      action.clipEach = clipEach;
    }
  }
}

// A slice whose offset is a command's output adds its clipped and scaled action to that output as
// the decision reads it: what the previous decision's Update wrote (the clock's time, 0 after the
// reset's Update). The action feature stays the policy's action.
TEST_F(ComponentTest, AnActionSlicesOffsetOutputIsTheCommandsOutputAtEachDecision) {
  config.commands = {Spec("clock", "clock", "{}")};
  config.observation.push_back(FeatureSpec{"action"});
  SetGripperSlice(config, "clock.time", {0.5});
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  mochi::Error error;

  for (float const a : {1.0f, -2.0f, 0.25f}) {
    float const time = bed.Output("clock.time")[0];
    std::vector<float> const action{0.0f, 0.0f, 0.0f, a};
    bed.Step(action);

    float const clipped = std::clamp(a, -0.5f, 0.5f);
    std::vector<mochi::real> const expected{
        std::clamp<mochi::real>(time + 0.4 * clipped, 0.0, 1.0)};
    std::vector<mochi::real> const input = bed.Env().Input("end_effector", error);
    ASSERT_EQ(input.size(), 1u);
    EXPECT_NEAR(input[0], expected[0], 1e-6) << a;
    EXPECT_EQ(bed.Observation("action"), action);
  }
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_GT(bed.Output("clock.time")[0], 0.0f);
}

// An offset output must be a component output as wide as the slice's input, not a pose, of an
// absolute joint or closure slice; clipEach takes one bound per action value.
TEST_F(ComponentTest, AnActionSlicesOffsetOutputAndClipEachAreChecked) {
  struct Case {
    std::string offset;
    std::vector<mochi::real> clipEach;
    std::string refusal;
  };
  for (Case const& c : std::vector<Case>{
           {"clock.nope", {}, "offset 'clock.nope' is not a component output"},
           {"outcome.seen",
            {},
            "offset 'outcome.seen' holds 2 values, not the slice's input width 1"},
           {"lift.goal", {}, "offset 'lift.goal' is a pose output, which an offset cannot be"},
           {"clock.time", {0.5, 0.5}, "clipEach takes 1 values"}}) {
    LabConfig refused = config;
    refused.commands = {
        Spec("clock", "clock", "{}"),
        Spec("outcome", "outcome", "{}"),
        Spec("lift", "lifter", "{}")};
    SetGripperSlice(refused, c.offset, c.clipEach);
    ComponentTestBed bed{refused, kTestKinds};

    EXPECT_FALSE(bed.Built()) << c.offset;
    EXPECT_NE(bed.BuildError().find(c.refusal), std::string::npos) << bed.BuildError();
  }
  // A pose input takes one only as a delta that's held around the start, and none by name.
  for (auto const& [deltaFrom, offset, refusal] : std::vector<std::array<std::string, 3>>{
           {"", "clock.time", "offset for joint and closure inputs"},
           {"target", "clock.time", "from the target with frame, workspace or maxTilt"},
           {"target", "zero", "offset for joint and closure inputs"}}) {
    LabConfig pose = config;
    pose.commands = {Spec("clock", "clock", "{}")};
    ActionSpec& arm = *std::ranges::find(pose.actions, "arm", &ActionSpec::controller);
    arm.deltaFrom = deltaFrom;
    arm.translationOnly = false;
    arm.offset = offset;
    ComponentTestBed bed{pose, kTestKinds};
    EXPECT_FALSE(bed.Built());
    EXPECT_NE(bed.BuildError().find(refusal), std::string::npos) << bed.BuildError();
  }
}

/* Asks for 1 mm along x at each decision. */
class Stepper final : public superdex::lab::Component {
 public:
  static std::unique_ptr<superdex::lab::Component> Make(BindContext& ctx) {
    auto stepper = std::make_unique<Stepper>();
    stepper->_output = ctx.Output("step", 6);
    return stepper;
  }
  void Update(StepContext& ctx) override {
    ctx.Output(_output)[0] = 0.001f;
  }

 private:
  int _output = -1;
};

// A component's steps move the arm's target together with the policy's own.
TEST_F(ComponentTest, APoseDeltaAddsAComponentsStepToThePolicys) {
  config.commands = {Spec("stepper", "stepper", "{}")};
  ActionSpec& arm = *std::ranges::find(config.actions, "arm", &ActionSpec::controller);
  arm = {
      .controller = "arm",
      .deltaFrom = "target",
      .scale = {0.002},
      .offset = "stepper.step",
      .clip = 1.0,
      .workspace = {1.0}};
  LabKinds kinds = kTestKinds;
  kinds.Register(ComponentKind{.name = "stepper", .make = &Stepper::Make});
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  mochi::Error error;
  std::vector<mochi::real> const start = bed.Env().Input("arm", error);

  for (int step = 0; step < 3; ++step) {
    bed.Step({1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
  }

  std::vector<mochi::real> const moved = bed.Env().Input("arm", error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_NEAR(moved[0] - start[0], 3 * (0.002 + 0.001), 1e-6);
  EXPECT_NEAR(moved[1] - start[1], 3 * 0.002, 1e-6);
  EXPECT_NEAR(moved[2] - start[2], 0.0, 1e-6);
}

// The contact force on the cube from the table, as a vector in base axes, read in a component's
// Sense: the resting cube's weight, against gravity, as the record reads it.
TEST_F(ComponentTest, AComponentSensesAContactForceVectorInBaseAxes) {
  constexpr char const* kForce = "cube.contact_force_from_base.scene/table/table";
  config.commands = {
      Spec("force", "sense_reader", std::string{R"({"width": 3, "feature": ")"} + kForce + "\"}")};
  config.record = {
      FeatureSpec{kForce},
      FeatureSpec{"cube.contact_force.scene/table/table"},
      FeatureSpec{"gravity_from_base"}};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  for (int i = 0; i < 5; ++i) {
    bed.Step();
  }

  std::vector<float> const sensed = bed.Output("force.values");
  std::vector<float> const recorded = bed.Record(kForce);
  float const norm = bed.Record("cube.contact_force.scene/table/table")[0];
  std::vector<float> const gravity = bed.Record("gravity_from_base");
  float const g = std::hypot(gravity[0], gravity[1], gravity[2]);
  EXPECT_EQ(sensed, recorded);
  EXPECT_NEAR(std::hypot(sensed[0], sensed[1], sensed[2]), norm, 1e-4f * norm);
  // The cube's 0.1 kg rests on the table: the force is its weight, against gravity.
  for (int k = 0; k < 3; ++k) {
    EXPECT_NEAR(sensed[k], -0.1f * gravity[k], 0.02f * 0.1f * g) << k;
  }
}

// A reset starts a new episode, so its record shows no contact until a step has solved one: not
// the last episode's.
TEST_F(ComponentTest, AResetForgetsTheLastEpisodesContacts) {
  config.record = {
      "cube.contact_force.scene/table/table",
      "cube.contact_force_from_base.scene/table/table",
      "cube.contact.any.scene/table/table"};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  for (int i = 0; i < 5; ++i) {
    bed.Step();
  }
  ASSERT_EQ(bed.Record("cube.contact.any.scene/table/table")[0], 1.0f);

  bed.Reset(1);

  EXPECT_EQ(bed.Record("cube.contact.any.scene/table/table")[0], 0.0f);
  EXPECT_EQ(bed.Record("cube.contact_force.scene/table/table")[0], 0.0f);
  EXPECT_EQ(
      bed.Record("cube.contact_force_from_base.scene/table/table"), std::vector<float>(3, 0.0f));
}

/* JSON file `path`'s value. */
picojson::value ReadJson(std::filesystem::path const& path) {
  std::ifstream file{path};
  picojson::value json;
  std::string const error = picojson::parse(json, file);
  EXPECT_TRUE(error.empty()) << path << ": " << error;
  return json;
}

/* The Lift lab (test::LiftLab) whose task also spawns "plate", a static 0.2 x 0.2 x 0.02 m box on
   the table, its corner at (-0.1, 0.05, 0) in the scene's task root, with the cube resting on its
   middle. Its scene and task files go to this process's own temp directory, with a root marker
   whose tags name the assets' bots and tasks. */
LabConfig LiftLabWithAPlate() {
  mochi::Error status;
  std::filesystem::path const assets = test::SuperdexAssets(status);
  std::filesystem::path const lift = assets / "tasks/lift";
  std::string const dir = "lift_plate/";
  test::WriteLabFile(
      dir + ".superdex_root",
      picojson::value{picojson::object{
                          {"@bots", picojson::value{(assets / "bots").string()}},
                          {"@tasks", picojson::value{(assets / "tasks").string()}}}}
          .serialize());
  std::stringstream mesh;
  mesh << std::ifstream{assets / "prefabs/simple_shapes/cube/collision/cube_mesh.mochi.json"}
              .rdbuf();
  test::WriteLabFile(dir + "cube_mesh.mochi.json", mesh.str());
  test::WriteLabFile(dir + "plate.superdex_prefab", R"({"actors": {"rigid": [{
      "name": "plate", "shape": "./cube_mesh.mochi.json", "scale": [0.2, 0.2, 0.02],
      "colliderType": "Box", "isStatic": true, "layer": "Environment",
      "contact": {"coulombFrictionCoefficient": 1.0}}]}})");

  picojson::value scene = ReadJson(lift / "scene/fr3_tabletop_floor.superdex_scene");
  picojson::object& fields = scene.get<picojson::object>()["scene"].get<picojson::object>();
  fields["baseScene"] = picojson::value{"@tasks/lift/scene/lift_tabletop.mochi_scene"};
  fields["spawnablePrefabs"].get<picojson::array>().push_back(
      picojson::value{picojson::object{
          {"name", picojson::value{"plate"}},
          {"path", picojson::value{"./plate.superdex_prefab"}}}});
  LabConfig config = test::LiftLab();
  config.botScene =
      test::WriteLabFile(dir + "lift.superdex_scene", scene.serialize(/*prettify*/ true)).string();
  config.task.clear();
  config.objects.clear();
  {
    superdex::robotics::SpawnEntry plate;
    plate.name = "plate";
    plate.prefabName = "plate";
    plate.parentFromSpawn.SetTranslation(mochi::Real3{-0.1_r, 0.05_r, 0.0_r});
    superdex::robotics::SpawnEntry cube;
    cube.name = "cube";
    cube.prefabName = "cube_50mm";
    cube.parentFromSpawn.SetTranslation(mochi::Real3{-0.025_r, 0.125_r, 0.02_r});
    config.objects.push_back(std::move(plate));
    config.objects.push_back(std::move(cube));
  }
  return config;
}

// An object placed with a velocity starts at it, in the axes of a base turned in the world and at
// its own frame's origin rather than its center of mass.
TEST_F(ComponentTest, AnObjectPlacedWithAVelocityStartsAtIt) {
  config.basePose.rotation = {1.0, 1.0};
  config.events = {
      {"cube_mass",
       "randomize_field",
       R"({"field": "body.mass_com", "target": "spawn/cube", "temporal": "startup",
           "distribution": ["uniform_box", [1.0, 0.01, 0.0, 0.0], [1.0, 0.01, 0.0, 0.0]]})"}};
  struct MovingStart final : superdex::lab::Component {
    explicit MovingStart(int object) : object{object} {}
    void Reset(StepContext& ctx) override {
      ctx.Place(
          object,
          mochi::TransformRT{mochi::Quaternion(0_r, 0_r, 0_r, 1_r), mochi::Real3{0_r, 0_r, 1_r}},
          {.velocity = Twist{.linear = {0.25_r, 0_r, 0.5_r}, .angular = {0_r, 3_r, 0_r}}});
    }
    int object;
  };
  LabKinds kinds = kTestKinds;
  kinds.Register(
      ComponentKind{
          .name = "moving_start",
          .make = [](BindContext& ctx) -> std::unique_ptr<superdex::lab::Component> {
            return std::make_unique<MovingStart>(ctx.Object("cube"));
          }});
  config.commands = {Spec("start", "moving_start", "{}")};
  config.record = {"cube.linear_velocity_from_base", "cube.angular_velocity_from_base"};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  // The drawn mass changes the cube's body, not its prefab. A recorder reads each edit as JSON.
  EXPECT_FALSE(bed.Env().ObjectEdits().contains("cube"));

  bed.Reset();

  std::vector<float> const linear = bed.Record("cube.linear_velocity_from_base");
  std::vector<float> const angular = bed.Record("cube.angular_velocity_from_base");
  for (int k = 0; k < 3; ++k) {
    EXPECT_NEAR(linear[k], (std::array{0.25f, 0.0f, 0.5f})[k], 1e-5f) << k;
    EXPECT_NEAR(angular[k], (std::array{0.0f, 3.0f, 0.0f})[k], 1e-5f) << k;
  }
}

// A static object placed with PlaceOptions::staticAtRest is there at rest at the next step: the
// cube resting on the plate stays where it was. Placed by default, the plate sweeps 2 cm during
// one physics step, and friction drags the cube along.
TEST_F(ComponentTest, AStaticObjectPlacedAtRestLeavesWhatRestsOnItInPlace) {
  auto const run = [](bool atRest) {
    LabConfig lab = LiftLabWithAPlate();
    lab.record = {
        FeatureSpec{"cube.translation_from_base"}, FeatureSpec{"plate.translation_from_base"}};
    lab.commands = {Spec(
        "slide",
        "slider",
        std::string{R"({"object": "plate", "decision": 2, "dx": 0.02, "atRest": )"} +
            (atRest ? "true" : "false") + "}")};
    ComponentTestBed bed{lab, kTestKinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    if (!bed.Built()) {
      return std::pair{0.0f, 0.0f};
    }
    bed.Reset();
    bed.Step();
    bed.Step();
    std::vector<float> const cube = bed.Record("cube.translation_from_base");
    std::vector<float> const plate = bed.Record("plate.translation_from_base");
    for (int k = 0; k < 3; ++k) {
      bed.Step();
    }
    return std::pair{
        bed.Record("cube.translation_from_base")[0] - cube[0],
        bed.Record("plate.translation_from_base")[0] - plate[0]};
  };

  auto const [atRestCube, atRestPlate] = run(true);
  auto const [sweptCube, sweptPlate] = run(false);

  EXPECT_NEAR(atRestPlate, 0.02f, 1e-5f);
  EXPECT_NEAR(sweptPlate, 0.02f, 1e-5f);
  EXPECT_LT(std::abs(atRestCube), 5e-5f);
  EXPECT_GT(sweptCube, 3e-4f);
}

// A contact pair a component sets mid-episode, on a cube resting on the plate, acts from the next
// physics step: under gravity tilted 4 m/s² along the base's x axis the cube sticks on friction 1
// and slides off at once on friction 0.1.
TEST_F(ComponentTest, AContactPairSetMidEpisodeActsAtTheNextStepOnABodyAtRest) {
  constexpr int kSwitch = 6;
  auto const run = [](int decision) {
    LabConfig lab = LiftLabWithAPlate();
    lab.record = {FeatureSpec{"cube.translation_from_base"}};
    lab.commands = {
        Spec("tilt", "tilt", R"({"gravity": [4.0, 0.0, -9.81]})"),
        Spec(
            "pairs",
            "pair_switch",
            R"({"other": "plate", "friction": 0.1, "decision": )" + std::to_string(decision) +
                "}")};
    ComponentTestBed bed{lab, kTestKinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    std::vector<float> x;
    if (!bed.Built()) {
      return x;
    }
    bed.Reset();
    for (int k = 1; k <= kSwitch + 1; ++k) {
      bed.Step();
      x.push_back(bed.Record("cube.translation_from_base")[0]);
    }
    return x;
  };

  std::vector<float> const switched = run(kSwitch);
  std::vector<float> const kept = run(1000);

  ASSERT_EQ(switched.size(), static_cast<std::size_t>(kSwitch + 1));
  ASSERT_EQ(kept.size(), switched.size());
  // At rest before the switch (decisions 3 to kSwitch).
  EXPECT_LT(std::abs(switched[kSwitch - 1] - switched[2]), 1e-3f);
  // The decision after it: (4 - 0.1 * 9.81) m/s² for 0.05 s moves the cube about 4 mm.
  EXPECT_GT(switched[kSwitch] - switched[kSwitch - 1], 2e-3f);
  EXPECT_LT(std::abs(kept[kSwitch] - kept[kSwitch - 1]), 5e-4f);
}

// The contact force vector is in base axes also when the task frame is turned: with the task frame
// turned 90° about z (taskFrameRotation) and gravity tilted along its x axis, the cube resting on
// the table feels its weight against gravity in those axes, the tilt's sign included.
TEST_F(ComponentTest, AContactForceVectorIsInTheAxesOfATurnedTaskFrame) {
  constexpr char const* kForce = "cube.contact_force_from_base.scene/table/table";
  ASSERT_EQ(config.slots.size(), 1u);
  mochi::real const half = std::sqrt(mochi::real{0.5});
  config.slots.begin()->second.taskFrameRotation = mochi::Quaternion(0, 0, half, half);
  config.commands = {Spec("tilt", "tilt", R"({"gravity": [2.5, 0.0, -9.81]})")};
  config.record = {FeatureSpec{kForce}, FeatureSpec{"gravity_from_base"}};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();

  for (int i = 0; i < 5; ++i) {
    bed.Step();
  }

  std::vector<float> const force = bed.Record(kForce);
  std::vector<float> const gravity = bed.Record("gravity_from_base");
  mochi::Real3 const world = bed.Env().PhysicsScene().GetGravity();
  ASSERT_EQ(force.size(), 3u);
  ASSERT_EQ(gravity.size(), 3u);
  // The task frame's x axis is the world's y axis.
  EXPECT_NEAR(world[0], 0.0f, 1e-5f);
  EXPECT_NEAR(world[1], 2.5f, 1e-5f);
  EXPECT_NEAR(gravity[0], 2.5f, 1e-5f);
  float const g = std::hypot(gravity[0], gravity[1], gravity[2]);
  for (int k = 0; k < 3; ++k) {
    EXPECT_NEAR(force[k], -0.1f * gravity[k], 0.02f * 0.1f * g) << k;
  }
}

TEST_F(ComponentTest, ADrFeatureOfNoEntryRefusesTheLab) {
  config.events = {Spec("size", "dr_reader", R"({"feature": "dr.cube_size"})")};
  ComponentTestBed bed{config, kTestKinds};

  EXPECT_FALSE(bed.Built());
  EXPECT_NE(bed.BuildError().find("event size (dr_reader)"), std::string::npos) << bed.BuildError();
}

// A reset event's replayed actions (StepContext::ReplayActions) replace the policy's at the
// episode's first decisions, one row each, and the observed actions follow them; then the policy's
// actions apply again. Each reset replays from the first row.
TEST_F(ComponentTest, ReplayedActionsReplaceThePolicysFirstActionsAfterEachReset) {
  int width = 0;
  {
    ComponentTestBed probe{config, kTestKinds};
    ASSERT_TRUE(probe.Built()) << probe.BuildError();
    width = probe.Env().Spec().action.Dim();
  }
  ASSERT_GT(width, 0);
  config.observation.push_back(FeatureSpec{"action"});
  config.observation.push_back(FeatureSpec{"action.previous"});
  config.events = {Spec("replay", "replayer", "{\"width\": " + std::to_string(width) + "}")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  std::vector<float> const policy(width, 0.75f);
  auto const all = [width](float v) { return std::vector<float>(width, v); };

  for (int episode = 0; episode < 2; ++episode) {
    bed.Reset(episode);
    EXPECT_EQ(bed.Observation("action"), all(0.0f));
    bed.Step(policy);
    EXPECT_EQ(bed.Observation("action"), all(0.25f));
    EXPECT_EQ(bed.Observation("action.previous"), all(0.0f));
    bed.Step(policy);
    EXPECT_EQ(bed.Observation("action"), all(0.5f));
    EXPECT_EQ(bed.Observation("action.previous"), all(0.25f));
    bed.Step(policy);
    EXPECT_EQ(bed.Observation("action"), all(0.75f));
    EXPECT_EQ(bed.Observation("action.previous"), all(0.5f));
  }
}

TEST_F(ComponentTest, ReplayLastAppliedActionReportsPreClipTapeMatchingPolicyContract) {
  int width = 0;
  {
    ComponentTestBed probe{config, kTestKinds};
    ASSERT_TRUE(probe.Built()) << probe.BuildError();
    width = probe.Env().Spec().action.Dim();
  }
  ASSERT_GT(width, 0);
  config.clipActions = 0.2;
  config.observation.emplace_back("action");
  config.events = {Spec("replay", "replayer", "{\"width\": " + std::to_string(width) + "}")};
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  std::vector<float> const policy(width, 0.75f);
  auto const all = [width](float v) { return std::vector<float>(width, v); };

  bed.Reset(0);
  bed.Step(policy);
  StepAppliedAction const s0 = bed.Env().LastAppliedAction();
  EXPECT_TRUE(s0.replayed);
  EXPECT_EQ(std::vector<float>(s0.action.begin(), s0.action.end()), all(0.25f));
  EXPECT_EQ(bed.Observation("action"), all(0.2f));

  bed.Step(policy);
  StepAppliedAction const s1 = bed.Env().LastAppliedAction();
  EXPECT_TRUE(s1.replayed);
  EXPECT_EQ(std::vector<float>(s1.action.begin(), s1.action.end()), all(0.5f));
  EXPECT_EQ(bed.Observation("action"), all(0.2f));

  bed.Step(policy);
  StepAppliedAction const s2 = bed.Env().LastAppliedAction();
  EXPECT_FALSE(s2.replayed);
  EXPECT_TRUE(s2.action.empty());
  EXPECT_EQ(bed.Observation("action"), all(0.2f));
}

// Without a replaying event the policy's actions apply from the first decision.
TEST_F(ComponentTest, WithoutReplayedActionsThePolicysFirstActionApplies) {
  config.observation.push_back(FeatureSpec{"action"});
  ComponentTestBed bed{config, kTestKinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  int const width = bed.Env().Spec().action.Dim();
  bed.Reset();
  bed.Step(std::vector<float>(width, 0.75f));
  EXPECT_EQ(bed.Observation("action"), std::vector<float>(width, 0.75f));
}

// Replayed actions that are not whole rows of the action's width fail the reset; a command (not a
// reset event) cannot replay.
TEST_F(ComponentTest, ReplayedActionsMustBeWholeRowsAndComeFromAResetEvent) {
  int width = 0;
  {
    ComponentTestBed probe{config, kTestKinds};
    ASSERT_TRUE(probe.Built()) << probe.BuildError();
    width = probe.Env().Spec().action.Dim();
  }
  {
    LabConfig lab = config;
    lab.events = {Spec("replay", "replayer", "{\"width\": " + std::to_string(width + 1) + "}")};
    ComponentTestBed bed{lab, kTestKinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    mochi::Error error;
    bed.Env().Reset(0, error);
    EXPECT_FALSE(error.IsOK());
  }
  {
    LabConfig lab = config;
    lab.commands = {
        Spec("replay", "replaying_command", "{\"width\": " + std::to_string(width) + "}")};
    ComponentTestBed bed{lab, kTestKinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    mochi::Error error;
    bed.Env().Reset(0, error);
    EXPECT_FALSE(error.IsOK());
  }
}

} // namespace
