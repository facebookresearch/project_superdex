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

// A batched policy (BatchedPolicy) acts on parked envs from its own threads; the records must be
// those of the same policy run inline, whatever its batching, the threads or a stop.

#include "collector_batched.h"
#include "countdown_env.h"
#include "fake_batched_policy.h"
#include "policy_files.h"
#include "same_record.h"
#include "superdex_assets.h"
#include "test_kinds.h"

#include <superdex_lab/batched_policy.h>
#include <superdex_lab/collector.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/scripted_policy.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/guarded.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace superdex::lab;
using test::FakeBatchedPolicy;

namespace {

using test::Batched;
using test::Collected;
using test::Drain;
using test::RandomMlp;
using test::RandomPolicy;
using test::WaitFor;

// An MLP teacher (MlpScriptedPolicy) acts on the critic group when the MLP's inputs are the
// critic's names and widths, else on the observation; an MLP that fits neither, or that
// was trained on something else than the critic reads, is refused.
TEST(MlpScriptedPolicyTest, AnMlpTeacherActsOnTheCriticGroupWhenItsInputsAreTheCritics) {
  mochi::Error error;
  std::filesystem::path const assets = test::SuperdexAssets(error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  LabConfig config;
  std::string detail;
  ASSERT_TRUE(LoadLabFile(
      (assets / "tasks/yam_lift_cube/yam_lift_cube.superdex_lab").string(), config, detail))
      << detail;
  // A critic group of two of the observation's names, one at another scale.
  config.critic = {config.observation[0], config.observation[1]};
  config.critic[1].scale = {0.5f};
  mochi::Context* const context = mochi::CreateContext(0);
  MOCHI_DEFER(mochi::DestroyContext(context));
  std::unique_ptr<TaskEnv> const env =
      TaskEnv::Create(context, config, test::AllKinds(), mochi::ErrorAssert{});
  env->Reset(0, mochi::ErrorAssert{});
  EnvSpec const& spec = env->Spec();
  ASSERT_EQ(spec.critic.names.size(), 2u);
  // Whether the MLP's scripted policy takes the action the MLP infers from the critic group or the
  // observation.
  auto const actsOn = [&](std::shared_ptr<MlpPolicy const> const& mlp, bool critic) {
    std::vector<float> inputs(mlp->InputDim());
    if (critic) {
      env->WriteCritic({inputs.data(), inputs.size()}, mochi::ErrorAssert{});
    } else {
      env->WriteObservation({inputs.data(), inputs.size()}, mochi::ErrorAssert{});
    }
    std::vector<float> expected(spec.action.Dim());
    std::vector<float> scratch;
    mlp->Infer(
        {inputs.data(), inputs.size()},
        {expected.data(), expected.size()},
        scratch,
        mochi::ErrorAssert{});
    std::vector<float> actual(spec.action.Dim());
    MlpScriptedPolicy(mlp)
        ->Bind(*env, mochi::ErrorAssert{})
        ->Act(*env, {actual.data(), actual.size()}, mochi::ErrorAssert{});
    return actual == expected;
  };

  EXPECT_TRUE(actsOn(RandomMlp(spec.critic, spec.action), true));
  EXPECT_TRUE(actsOn(RandomMlp(spec.observation, spec.action), false));
  Features trained = spec.critic;
  trained.readings[1] = spec.observation.readings[1];
  mochi::Error otherScale;
  EXPECT_EQ(MlpScriptedPolicy(RandomMlp(trained, spec.action))->Bind(*env, otherScale), nullptr);
  mochi::Error refused;
  EXPECT_EQ(
      MlpScriptedPolicy(RandomMlp({.names = {"nothing"}, .widths = {3}}, spec.action))
          ->Bind(*env, refused),
      nullptr);
  EXPECT_FALSE(refused.IsOK());
}

// A decision that began an episode cannot be dropped, since its reset sampled the state with the
// window's globals: a stop while it is parked lets it finish in its window. Dropped, the next
// window would start the episode with the stopped window's globals in its first row.
TEST(CollectorBatchedGlobals, AStopKeepsADecisionThatBeganAnEpisode) {
  mochi::Error error;
  std::filesystem::path const assets = test::SuperdexAssets(error);
  LabConfig config;
  std::string detail;
  ASSERT_TRUE(LoadLabFile(
      (assets / "tasks/yam_lift_cube/yam_lift_cube.superdex_lab").string(), config, detail))
      << detail;
  config.maxSteps = 12;
  config.randomInitialStep = false;
  config.record = {"global.joint_vel_hinge_weight"};
  auto collector = Collector::Create(config, test::AllKinds(), 2, 9, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  CollectorPolicy const policy = Batched({.mlp = RandomPolicy(collector->Spec())}, {.held = true});
  auto* const stage = static_cast<FakeBatchedPolicy*>(policy.batched.get());
  collector->OpenStream(100, 4, error);
  collector->SetPolicy(policy, error);

  std::map<int64_t, float> weights;
  std::vector<Collected> windows;
  for (auto const [weight, steps] : {std::pair{-0.25f, 1000}, std::pair{-0.5f, 3}}) {
    collector->SetGlobals({{"joint_vel_hinge_weight", weight}}, error);
    int64_t const window = collector->StartWindow(steps, error);
    weights[window] = weight;
    if (window == 1) {
      WaitFor([&] { return stage->Queued() == 4; });
      EXPECT_TRUE(collector->StopWindow(error));
      stage->Hold(false);
    }
    windows.push_back(Drain(*collector));
  }

  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(windows[0].complete.decisions, 4);
  EXPECT_EQ(windows[1].complete.decisions, 12);
  for (Collected const& window : windows) {
    for (auto const& piece : window.pieces) {
      if (piece->t0 == 0) {
        EXPECT_EQ(piece->record[0], weights.at(piece->window)) << "episode " << piece->episode;
      }
    }
  }
}

/* A one-layer policy of the countdown env's features. */
std::shared_ptr<MlpPolicy const> TinyPolicy() {
  picojson::object const file{
      {"inputs", test::Features({"a", "b"}, {4, 2})},
      {"outputs", test::Features({"act"}, {3})},
      {"layers",
       picojson::value{
           picojson::array{test::Dense(std::vector<float>(18, 0.1f), {0.0f, 0.1f, -0.1f})}}}};
  std::string detail;
  std::shared_ptr<MlpPolicy const> policy =
      MlpPolicy::Parse(picojson::value{file}.serialize(), detail);
  EXPECT_NE(policy, nullptr) << detail;
  return policy;
}

TEST(BatchedPolicyContract, MeanOnlyPolicyNeedsNoNewOverrides) {
  mochi::Error error;
  test::CountdownEnv env({});
  env.Reset(0, error);
  std::promise<int> ready;
  FakeBatchedPolicy stage(TinyPolicy(), {});
  BatchedPolicy& policy = stage;
  policy.Bind(1, env, [&](int slot) { ready.set_value(slot); }, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  std::vector<float> const observation(6, 0.0f);
  policy.Capture(0, env, observation, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  policy.Submit(0);
  auto slot = ready.get_future();
  ASSERT_EQ(slot.wait_for(std::chrono::seconds{10}), std::future_status::ready);
  ASSERT_EQ(slot.get(), 0);
  EXPECT_EQ(policy.Action(0).size(), 3u);
  EXPECT_TRUE(policy.ActionStd(0).empty());
  EXPECT_TRUE(policy.MemoryPrev(0).empty());
  EXPECT_TRUE(policy.MemoryNext(0).empty());
  EXPECT_FALSE(policy.ParameterGeneration(0).has_value());
}

std::unique_ptr<Collector>
Countdowns(CollectorPolicy policy, int threads, int streams, int maxSteps = 100'000) {
  mochi::Error error;
  std::unique_ptr<Collector> collector =
      Collector::Create(test::Countdowns({.maxSteps = maxSteps}), LabKinds{}, threads, 7, error);
  collector->OpenStream(0, streams, error);
  collector->SetPolicy(std::move(policy), error);
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  return collector;
}

TEST(CollectorBatched, CloseWithParkedEnvsCancelsTheWindow) {
  auto const stage =
      std::make_shared<FakeBatchedPolicy>(TinyPolicy(), FakeBatchedPolicy::Options{.held = true});
  std::unique_ptr<Collector> collector = Countdowns({.batched = stage}, 2, 6);
  mochi::Error error;
  EXPECT_GE(collector->StartWindow(100, error), 0);
  WaitFor([&] { return stage->Queued() == 6; });

  collector->Close();
  Collected const result = Drain(*collector);

  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_TRUE(collector->Closed());
  EXPECT_EQ(result.complete.status, CollectorStatus::Cancelled);
  EXPECT_EQ(result.complete.decisions, 0);
  EXPECT_TRUE(result.pieces.empty());
}

TEST(CollectorBatched, CloseWhileEnvsSteppedAndParkedEndsEveryPiece) {
  auto const stage = std::make_shared<FakeBatchedPolicy>(
      TinyPolicy(), FakeBatchedPolicy::Options{.batchUs = 200.0});
  std::unique_ptr<Collector> collector = Countdowns({.batched = stage}, 2, 8);
  mochi::Error error;
  EXPECT_GE(collector->StartWindow(100000, error), 0);
  WaitFor([&] { return collector->WindowDecisions() >= 40; });

  collector->Close();
  Collected const result = Drain(*collector);

  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(result.complete.status, CollectorStatus::Cancelled);
  int64_t decisions = 0;
  for (auto const& piece : result.pieces) {
    EXPECT_EQ(piece->observation.size(), static_cast<std::size_t>((piece->steps + 1) * 6));
    EXPECT_EQ(piece->policyMean.size(), static_cast<std::size_t>(piece->steps * 3));
    decisions += piece->steps;
  }
  EXPECT_EQ(result.complete.decisions, decisions);
  EXPECT_GE(decisions, 40);
}

/// Answers each slot inside Submit, on the worker's thread, with the MLP's action; counts its
/// binds and records the episodes it captured on each slot.
class InlineBatchedPolicy final : public BatchedPolicy {
 public:
  explicit InlineBatchedPolicy(std::shared_ptr<MlpPolicy const> mlp) : _mlp(std::move(mlp)) {}
  void Bind(int slots, Env const& /*prototype*/, Ready ready, mochi::Error& error) override {
    MOCHI_ERROR_RETURN(error);
    _ready = std::move(ready);
    _observations.resize(slots, std::vector<float>(_mlp->InputDim()));
    _actions.resize(slots, std::vector<float>(_mlp->OutputDim()));
    ++binds;
    boundSlots = slots;
  }
  void SetActiveSlots(int first, int count) override {
    activeRanges.emplace_back(first, count);
  }
  void Capture(int slot, Env const& env, std::span<float const> observation, mochi::Error&)
      override {
    _observations[slot].assign(observation.begin(), observation.end());
    episodes.Mutate([&](auto& e) { e[slot].insert(env.Result().episode); });
  }
  void Submit(int slot) override {
    std::vector<float> scratch;
    _mlp->Infer(
        {_observations[slot].data(), _observations[slot].size()},
        {_actions[slot].data(), _actions[slot].size()},
        scratch,
        mochi::ErrorAssert{});
    _ready(slot);
  }
  [[nodiscard]] std::span<float const> Action(int slot) const override {
    return _actions[slot];
  }
  void Drain() override {}

  int binds = 0;
  int boundSlots = 0;
  std::vector<std::pair<int, int>> activeRanges;
  mochi::Guarded<std::map<int, std::set<int64_t>>> episodes;

 private:
  std::shared_ptr<MlpPolicy const> _mlp;
  Ready _ready;
  std::vector<std::vector<float>> _observations;
  std::vector<std::vector<float>> _actions;
};

TEST(CollectorBatched, APolicyMayAnswerInsideSubmit) {
  auto const answering = std::make_shared<InlineBatchedPolicy>(TinyPolicy());
  std::unique_ptr<Collector> parked = Countdowns({.batched = answering}, 2, 4);
  std::unique_ptr<Collector> inline_;
  mochi::Error error;

  EXPECT_GE(parked->StartWindow(20, error), 0);
  Collected const actual = Drain(*parked);
  parked.reset();
  inline_ = Countdowns({.mlp = TinyPolicy()}, 2, 4);
  EXPECT_GE(inline_->StartWindow(20, error), 0);
  Collected const expected = Drain(*inline_);

  EXPECT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_EQ(actual.pieces.size(), expected.pieces.size());
  for (std::size_t i = 0; i < actual.pieces.size(); ++i) {
    EXPECT_TRUE(test::SameRecord(*actual.pieces[i], *expected.pieces[i]));
  }
}

// Training stream s is slot s, and evaluation env i slot S + i, where S is the most streams opened.
// Bind learns the slot count before any capture and again when more streams open (two threads
// leave two evaluation slots after the streams).
TEST(CollectorBatched, SlotsNumberTrainingStreamsThenEvaluationEnvs) {
  auto const policy = std::make_shared<InlineBatchedPolicy>(TinyPolicy());
  std::unique_ptr<Collector> collector = Countdowns({.batched = policy}, 2, 4, 3);
  mochi::Error error;
  std::pair const first{policy->binds, policy->boundSlots};

  collector->OpenStream(100, 3, error);
  int const fewerBinds = policy->binds;
  collector->OpenStream(200, 6, error);
  EXPECT_GE(collector->StartWindow(1, error), 0);
  Drain(*collector);
  collector->Start(1000, 2, error);
  Drain(*collector);

  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(first, std::pair(1, 6));
  EXPECT_EQ(fewerBinds, 1);
  EXPECT_EQ(std::pair(policy->binds, policy->boundSlots), std::pair(2, 8));
  EXPECT_EQ(policy->activeRanges, (std::vector<std::pair<int, int>>{{0, 6}, {6, 2}}));
  std::map<int, std::set<int64_t>> const expected{
      {0, {200}},
      {1, {201}},
      {2, {202}},
      {3, {203}},
      {4, {204}},
      {5, {205}},
      {6, {1000}},
      {7, {1001}}};
  EXPECT_EQ(policy->episodes.Read([](auto const& e) { return e; }), expected);
}

TEST(CollectorBatched, EvaluationEnvsCanOutnumberWorkersWithoutAddingTrainingStreams) {
  auto const stage =
      std::make_shared<FakeBatchedPolicy>(TinyPolicy(), FakeBatchedPolicy::Options{.held = true});
  mochi::Error error;
  auto collector = Collector::Create(test::Countdowns({.maxSteps = 3}), LabKinds{}, 2, 7, error);
  ASSERT_NE(collector, nullptr) << error.ToString();
  collector->SetEvaluationEnvs(5, error);
  collector->OpenStream(0, 3, error);
  collector->SetPolicy({.batched = stage}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->Start(100, 7, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  WaitFor([&] { return stage->Queued() == 5; });
  EXPECT_EQ(stage->Queued(), 5u);
  stage->Hold(false);
  Collected const eval = Drain(*collector);
  std::vector<int64_t> ids;
  for (auto const& record : eval.pieces) {
    ids.push_back(record->episode);
  }
  EXPECT_EQ(ids, (std::vector<int64_t>{100, 101, 102, 103, 104, 105, 106}));
  EXPECT_EQ(eval.complete.status, CollectorStatus::Complete);
  EXPECT_EQ(eval.complete.episodes, 7);

  EXPECT_GE(collector->StartWindow(1, error), 0);
  Collected const window = Drain(*collector);
  EXPECT_EQ(window.complete.status, CollectorStatus::Complete);
  EXPECT_EQ(window.complete.decisions, 3);
  EXPECT_EQ(window.complete.allocatedTrainingEpisodeHighwater, 2);
}

TEST(CollectorBatched, DisabledEvaluationDoesNotReserveSlotsOrDispatch) {
  auto const policy = std::make_shared<InlineBatchedPolicy>(TinyPolicy());
  mochi::Error error;
  auto collector = Collector::Create(test::Countdowns({.maxSteps = 3}), LabKinds{}, 4, 7, error);
  ASSERT_NE(collector, nullptr) << error.ToString();
  collector->SetEvaluationEnvs(-1, error);
  collector->OpenStream(0, 2, error);
  collector->SetPolicy({.batched = policy}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(policy->boundSlots, 2);
  mochi::Error rejected;
  collector->Start(100, 1, rejected);
  EXPECT_FALSE(rejected.IsOK());
  collector->Start(100, 0, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(Drain(*collector).complete.episodes, 0);
  EXPECT_GE(collector->StartWindow(1, error), 0);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(Drain(*collector).complete.decisions, 2);
  EXPECT_EQ(policy->activeRanges, (std::vector<std::pair<int, int>>{{0, 2}}));
}

TEST(CollectorBatched, RejectsSlotOverflowBeforeUpdatingEitherCapacity) {
  constexpr int kMax = std::numeric_limits<int>::max();
  mochi::Error error;
  auto collector = Collector::Create(test::Countdowns({.maxSteps = 3}), LabKinds{}, 2, 7, error);
  ASSERT_NE(collector, nullptr) << error.ToString();

  collector->SetEvaluationEnvs(kMax, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->OpenStream(0, 1, error);
  ASSERT_FALSE(error.IsOK());
  EXPECT_NE(error.ToString().find("combined training and evaluation"), std::string::npos);

  error = {};
  collector->SetEvaluationEnvs(kMax, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->SetEvaluationEnvs(3, error);
  collector->OpenStream(0, 1, error);
  collector->SetEvaluationEnvs(kMax - 1, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->SetEvaluationEnvs(3, error);
  collector->SetEvaluationEnvs(kMax, error);
  ASSERT_FALSE(error.IsOK());
  EXPECT_NE(error.ToString().find("combined training and evaluation"), std::string::npos);

  error = {};
  auto const policy = std::make_shared<InlineBatchedPolicy>(TinyPolicy());
  collector->SetPolicy({.batched = policy}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(policy->boundSlots, 4);
}

// The per-worker wakes under load: 192 streams on 16 workers and a two-shard stage, window after
// window, never lose a stream.
TEST(CollectorBatched, ManyStreamsCompleteEveryWindow) {
  auto const stage =
      std::make_shared<FakeBatchedPolicy>(TinyPolicy(), FakeBatchedPolicy::Options{.shards = 2});
  std::unique_ptr<Collector> collector = Countdowns({.batched = stage}, 16, 192);
  mochi::Error error;

  int complete = 0;
  for (int window = 0; window < 200; ++window) {
    EXPECT_GE(collector->StartWindow(2, error), 0);
    Collected const result = Drain(*collector);
    complete +=
        result.complete.status == CollectorStatus::Complete && result.complete.decisions == 2 * 192
        ? 1
        : 0;
  }

  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(complete, 200);
}

// An action of another size fails the window, also while other envs are parked: they are dropped
// as they return, and the window completes.
TEST(CollectorBatched, AnActionOfAnotherSizeFailsTheWindow) {
  auto const stage = std::make_shared<FakeBatchedPolicy>(
      TinyPolicy(), FakeBatchedPolicy::Options{.shards = 2, .emptyActions = true});
  std::unique_ptr<Collector> collector = Countdowns({.batched = stage}, 2, 8);
  mochi::Error error;

  EXPECT_GE(collector->StartWindow(20, error), 0);
  Collected const result = Drain(*collector);

  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(result.complete.status, CollectorStatus::Failed);
  EXPECT_NE(result.complete.failure.find("action of another size"), std::string::npos);
}

/// Refuses every Bind.
class UnbindablePolicy final : public BatchedPolicy {
 public:
  void Bind(int, Env const&, Ready, mochi::Error& error) override {
    MOCHI_ERROR_SET(error, "This policy does not bind.");
  }
  void Capture(int, Env const&, std::span<float const>, mochi::Error&) override {}
  void Submit(int) override {}
  [[nodiscard]] std::span<float const> Action(int) const override {
    return {};
  }
  void Drain() override {}
};

TEST(CollectorBatched, SetPolicyReportsAFailedBindAndKeepsThePolicyBefore) {
  std::unique_ptr<Collector> collector = Countdowns({.mlp = TinyPolicy()}, 2, 2);
  mochi::Error error;

  collector->SetPolicy({.batched = std::make_shared<UnbindablePolicy>()}, error);
  mochi::Error later;
  EXPECT_GE(collector->StartWindow(3, later), 0);
  Collected const window = Drain(*collector);

  EXPECT_STREQ(error.GetDescription(), "This policy does not bind.");
  EXPECT_TRUE(later.IsOK()) << later.ToString();
  EXPECT_EQ(window.complete.decisions, 6);
  EXPECT_EQ(window.pieces[0]->driver, std::vector<Driver>(3, Driver::Policy));
}

// SetPolicy refuses a policy it cannot run, and the policy before keeps acting.
TEST(CollectorBatched, SetPolicyRefusesWhatItCannotRun) {
  std::unique_ptr<Collector> collector = Countdowns({.mlp = TinyPolicy()}, 2, 2);
  auto const stage =
      std::make_shared<FakeBatchedPolicy>(TinyPolicy(), FakeBatchedPolicy::Options{});
  auto const refused = [&](CollectorPolicy policy) {
    mochi::Error error;
    collector->SetPolicy(std::move(policy), error);
    return !error.IsOK();
  };

  EXPECT_TRUE(refused({.mlp = TinyPolicy(), .batched = stage}));
  EXPECT_TRUE(refused({.batched = stage, .teacherEpisodeFraction = 1.5}));
  // Teacher episodes without a teacher.
  EXPECT_TRUE(refused({.batched = stage, .teacherEpisodeFraction = 0.5}));
  EXPECT_TRUE(refused({.batched = stage, .tanhScale = {1.0f, 1.0f}}));
  EXPECT_TRUE(refused({.batched = stage, .tanhScale = {1.0f, 0.0f, 1.0f}}));
  EXPECT_TRUE(refused({.batched = stage, .tanhScale = {1.0f, std::nanf(""), 1.0f}}));
  EXPECT_TRUE(refused({.batched = stage, .tanhOffset = {0.1f, 0.2f, 0.3f}}));
  EXPECT_TRUE(
      refused({.batched = stage, .tanhScale = {1.0f, 1.0f, 1.0f}, .tanhOffset = {0.1f, 0.2f}}));
  EXPECT_TRUE(refused(
      {.batched = stage,
       .tanhScale = {1.0f, 1.0f, 1.0f},
       .tanhOffset = {0.1f, std::nanf(""), 0.3f}}));
  EXPECT_TRUE(refused(
      {.batched = stage,
       .tanhScale = {1.0f, 1.0f, 1.0f},
       .tanhOffset = {0.1f, std::numeric_limits<float>::infinity(), 0.3f}}));
  EXPECT_TRUE(refused({.batched = stage, .noiseHoldMax = 0}));
  EXPECT_TRUE(refused({.batched = stage, .noiseHoldMax = CollectorPolicy::kMaxNoiseHold + 1}));
  EXPECT_TRUE(refused({.batched = stage, .noiseHoldMax = std::numeric_limits<int>::max()}));
  EXPECT_TRUE(refused({.batched = stage, .noiseHoldZeta = -1.0f}));
  EXPECT_TRUE(refused({.batched = stage, .noiseHoldZeta = std::nanf("")}));
  EXPECT_TRUE(refused({.batched = stage, .sample = true, .actionStd = {0.1f, 0.1f, 0.1f}}));
  mochi::Error none;
  collector->SetScheduling({.consecutiveDecisions = 0}, none);
  EXPECT_FALSE(none.IsOK());
  mochi::Error later;
  EXPECT_GE(collector->StartWindow(3, later), 0);
  mochi::Error busy;
  collector->SetScheduling({}, busy);
  EXPECT_FALSE(busy.IsOK());
  Collected const window = Drain(*collector);

  EXPECT_TRUE(later.IsOK()) << later.ToString();
  EXPECT_EQ(window.complete.decisions, 6);
  EXPECT_EQ(window.pieces[0]->driver, std::vector<Driver>(3, Driver::Policy));

  mochi::Error atLimit;
  collector->SetPolicy(
      {.mlp = TinyPolicy(), .noiseHoldMax = CollectorPolicy::kMaxNoiseHold}, atLimit);
  EXPECT_TRUE(atLimit.IsOK()) << atLimit.ToString();
}

} // namespace
