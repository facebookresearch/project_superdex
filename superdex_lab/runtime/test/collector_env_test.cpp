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

#include "countdown_env.h"

#include <superdex_lab/batched_policy.h>
#include <superdex_lab/collector.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/scripted_policy.h>
#include <superdex_lab/task_env.h>

#include "policy_files.h"
#include "test_kinds.h"

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/guarded.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace superdex::lab;
using test::CountdownEnv;
using test::Countdowns;
using test::StepGate;

namespace {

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

std::unique_ptr<Collector> Driven(EnvFactory factory, int threads, int streams) {
  mochi::Error error;
  std::unique_ptr<Collector> collector =
      Collector::Create(std::move(factory), LabKinds{}, threads, 7, error);
  if (streams > 0) {
    collector->OpenStream(0, streams, error);
  }
  collector->SetPolicy({.mlp = TinyPolicy()}, error);
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  return collector;
}

struct Drained {
  std::vector<std::unique_ptr<EpisodeRecord>> pieces;
  CollectorComplete complete;
  /// Decisions per episode.
  std::map<int64_t, int> decisions;
};

Drained Drain(Collector& collector) {
  Drained drained;
  for (;;) {
    mochi::Error error;
    std::unique_ptr<CollectorEvent> event = collector.Pop(std::chrono::seconds{60}, error);
    if (!error.IsOK() || event == nullptr) {
      ADD_FAILURE() << "No event: " << error.ToString();
      return drained;
    }
    if (event->complete) {
      drained.complete = *event->complete;
      return drained;
    }
    drained.decisions[event->record->episode] += event->record->steps;
    drained.pieces.push_back(std::move(event->record));
  }
}

/// Waits until `done` holds, failing the test after a minute.
void WaitFor(std::function<bool()> const& done) {
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::minutes{1};
  while (!done()) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "Timed out waiting.";
    std::this_thread::yield();
  }
}

class NoScript final : public ScriptedPolicyFactory {
 public:
  std::unique_ptr<ScriptedPolicy> Bind(TaskEnv const& /*env*/, mochi::Error& /*error*/)
      const override {
    return nullptr;
  }
};

} // namespace

TEST(CollectorEnv, DrivesAnyEnvFromItsFactory) {
  std::unique_ptr<Collector> collector = Driven(Countdowns(), 2, 2);
  mochi::Error error;
  EXPECT_EQ(collector->StartWindow(3, error), 1);
  Drained const drained = Drain(*collector);

  std::vector<std::vector<float>> records;
  for (auto const& piece : drained.pieces) {
    EXPECT_EQ(piece->outcome, TaskOutcome::TimeLimit);
    records.push_back(piece->record);
  }
  std::sort(records.begin(), records.end());
  std::vector<std::vector<float>> const expected{
      {0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0}, {1, 0, 0, 1, 1, 0, 1, 2, 0, 1, 3, 0}};
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(records, expected);
  EXPECT_EQ(drained.complete.status, CollectorStatus::Complete);
  EXPECT_EQ(drained.complete.decisions, 6);
  EXPECT_DOUBLE_EQ(collector->Spec().controlDt, 0.125);
}

// A factory env's spec must allow a decision per episode and give each global a default.
TEST(CollectorEnv, RefusesASpecItCannotDrive) {
  for (CountdownEnv::Options const& options :
       {CountdownEnv::Options{.maxSteps = 0}, CountdownEnv::Options{.globalNames = {"g"}}}) {
    mochi::Error error;

    std::unique_ptr<Collector> const collector =
        Collector::Create(Countdowns(options), LabKinds{}, 1, 7, error);

    EXPECT_EQ(collector, nullptr);
    EXPECT_STREQ(
        error.GetDescription(),
        "Collector env spec needs a positive step limit and one default per global.");
  }
}

TEST(CollectorEnv, RefusesTaskEnvFeaturesForOtherEnvs) {
  std::unique_ptr<Collector> collector = Driven(Countdowns(), 1, 0);

  mochi::Error scripted;
  collector->SetPolicy({.scripted = std::make_shared<NoScript>()}, scripted);
  mochi::Error teacher;
  collector->SetPolicy({.mlp = TinyPolicy(), .teacher = std::make_shared<NoScript>()}, teacher);

  EXPECT_NE(std::string{scripted.GetDescription()}.find("TaskEnvs"), std::string::npos);
  EXPECT_NE(std::string{teacher.GetDescription()}.find("TaskEnvs"), std::string::npos);
}

TEST(CollectorEnv, EvaluationBuildsAFreshEnvForEachEpisodeOfEnvsThatCarryState) {
  auto earlier = [](bool carriesEpisodeState) {
    std::unique_ptr<Collector> collector =
        Driven(Countdowns({.maxSteps = 2, .carriesEpisodeState = carriesEpisodeState}), 2, 0);
    mochi::Error error;
    collector->Start(0, 8, error);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    float most = 0.0f;
    for (auto const& piece : Drain(*collector).pieces) {
      most = std::max(most, piece->record[2]);
    }
    return most;
  };

  // The evaluation runs 8 episodes on 2 envs; reused envs remember earlier episodes.
  EXPECT_EQ(earlier(true), 0.0f);
  EXPECT_GT(earlier(false), 0.0f);
}

TEST(CollectorEnv, ALeaseKeepsAnEnvOnOneWorkerForEightDecisions) {
  mochi::Guarded<std::vector<std::shared_ptr<std::vector<std::thread::id>>>> envThreads;
  EnvFactory const factory = [&](mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
    auto threads = std::make_shared<std::vector<std::thread::id>>();
    envThreads.Mutate([&](auto& all) { all.push_back(threads); });
    return std::make_unique<CountdownEnv>(
        CountdownEnv::Options{.maxSteps = 1000, .threads = threads});
  };
  std::unique_ptr<Collector> collector = Driven(factory, 4, 8);
  mochi::Error error;
  EXPECT_EQ(collector->StartWindow(48, error), 1);
  Drain(*collector);
  collector->Close();

  // The startup env never steps; each of the 8 training envs takes 48 decisions in 6 leases.
  int stepping = 0;
  auto const allThreads = envThreads.Read([](auto const& all) { return all; });
  for (auto const& threads : allThreads) {
    if (threads->empty()) {
      continue;
    }
    ++stepping;
    ASSERT_EQ(threads->size(), 48u);
    for (std::size_t i = 1; i < threads->size(); ++i) {
      if (i % 8 != 0) {
        EXPECT_EQ((*threads)[i], (*threads)[i - 1]) << "decision " << i;
      }
    }
  }
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(stepping, 8);
}

// A worker takes up to CollectorScheduling::consecutiveDecisions decisions in a row on one env: on
// one worker, two streams take turns of that many decisions.
TEST(CollectorEnv, AWorkerTakesItsConsecutiveDecisionsOnOneEnv) {
  for (int const consecutive : {1, 3, 8}) {
    auto const steps = std::make_shared<mochi::Guarded<std::vector<int>>>();
    std::atomic<int> built{0};
    EnvFactory const factory = [&](mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
      return std::make_unique<CountdownEnv>(
          CountdownEnv::Options{.maxSteps = 1000, .steps = steps, .id = built++});
    };
    mochi::Error error;
    std::unique_ptr<Collector> collector = Collector::Create(factory, LabKinds{}, 1, 7, error);
    collector->SetScheduling({.consecutiveDecisions = consecutive}, error);
    collector->OpenStream(0, 2, error);
    collector->SetPolicy({.mlp = TinyPolicy()}, error);
    EXPECT_GE(collector->StartWindow(12, error), 0);
    Drain(*collector);

    // The startup env (id 0) never steps; the streams' envs (1, 2) take turns.
    std::vector<int> expected;
    for (int done = 0; done < 12; done += consecutive) {
      int const turn = std::min(consecutive, 12 - done);
      expected.insert(expected.end(), turn, 1);
      expected.insert(expected.end(), turn, 2);
    }
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    EXPECT_EQ(steps->Read([](auto const& s) { return s; }), expected) << consecutive;
  }
}

TEST(CollectorEnv, StableReopenReusesAnEnvWithoutEpisodeState) {
  std::atomic<int> built{0};
  EnvFactory const factory = [&](mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
    ++built;
    return std::make_unique<CountdownEnv>(CountdownEnv::Options{.maxSteps = 8});
  };
  auto collector = Driven(factory, 1, 0);
  ASSERT_NE(collector, nullptr);
  mochi::Error error;
  TrainingEpisodes const stable{.logicalStreams = 2};
  collector->OpenStream(0, 1, stable, error);
  EXPECT_GE(collector->StartWindow(1, error), 0);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(Drain(*collector).complete.status, CollectorStatus::Complete);
  EXPECT_EQ(built.load(), 2);

  collector->OpenStream(100, 1, stable, error);
  EXPECT_GE(collector->StartWindow(1, error), 0);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  auto const reopened = Drain(*collector);
  ASSERT_EQ(reopened.pieces.size(), 1u);
  EXPECT_EQ(reopened.pieces.front()->episode, 100);
  EXPECT_EQ(built.load(), 2);
}

TEST(CollectorEnv, StopWindowEndsEachStreamWhereItIsAndTheNextWindowContinues) {
  // The first training env built is slow: its first step waits until the gate opens.
  auto const slow = std::make_shared<StepGate>();
  slow->Allow(0);
  auto const started = std::make_shared<std::atomic<int>>(0);
  std::atomic<int> built{0};
  EnvFactory const factory = [&](mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
    // The startup env is built first and never steps.
    bool const first = ++built == 2;
    return std::make_unique<CountdownEnv>(CountdownEnv::Options{
        .maxSteps = 100000, .gate = first ? slow : nullptr, .started = started});
  };
  std::unique_ptr<Collector> collector = Driven(factory, 3, 6);
  mochi::Error error;
  EXPECT_EQ(collector->StartWindow(1000, error), 1);
  // Stop once every stream has begun a decision, the slow one is inside its first, and the others
  // have run. A stream leased but not yet stepping would end the window at no decisions.
  WaitFor([&] { return slow->Waiting() && *started == 6 && collector->WindowDecisions() >= 60; });
  bool const stopped = collector->StopWindow(error);
  bool const again = collector->StopWindow(error);
  slow->Open();
  Drained const window = Drain(*collector);
  EXPECT_EQ(collector->StartWindow(2, error), 2);
  Drained const next = Drain(*collector);

  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_TRUE(stopped);
  EXPECT_FALSE(again);
  ASSERT_EQ(window.decisions.size(), 6u);
  // The slow stream ends after its one decision in flight; no stream catches up to another.
  int64_t total = 0;
  int slowest = 1000;
  int fastest = 0;
  for (auto const& [episode, count] : window.decisions) {
    total += count;
    slowest = std::min(slowest, count);
    fastest = std::max(fastest, count);
  }
  EXPECT_EQ(slowest, 1);
  EXPECT_GE(fastest, 12);
  for (auto const& piece : window.pieces) {
    EXPECT_EQ(piece->outcome, TaskOutcome::Running);
  }
  EXPECT_EQ(window.complete.status, CollectorStatus::Complete);
  EXPECT_EQ(window.complete.decisions, total);
  EXPECT_EQ(window.complete.admittedDecisions, total);
  ASSERT_EQ(next.pieces.size(), 6u);
  for (auto const& piece : next.pieces) {
    int const t0 = window.decisions.at(piece->episode);
    EXPECT_EQ(piece->t0, t0);
    EXPECT_EQ(piece->steps, 2);
    std::vector<float> const continued{static_cast<float>(piece->episode), static_cast<float>(t0)};
    EXPECT_EQ(std::vector<float>(piece->record.begin(), piece->record.begin() + 2), continued);
  }
  EXPECT_EQ(collector->WindowDecisions(), 12);
}

TEST(CollectorEnv, StopWindowCountsEveryDecisionWhenStepsAreInstant) {
  // Steps are instant until a window's permits run out; there are fewer than its 120'000
  // decisions, so the window is still open however late the stop comes.
  auto const gate = std::make_shared<StepGate>();
  std::unique_ptr<Collector> collector =
      Driven(Countdowns({.maxSteps = 100000, .gate = gate}), 8, 24);
  mochi::Error error;
  // Each stream's decisions so far, by its episode; every window continues where it stopped.
  std::map<int64_t, int> taken;
  for (int64_t window = 1; window <= 20; ++window) {
    gate->Allow(24'000);
    EXPECT_EQ(collector->StartWindow(5000, error), window);
    WaitFor([&] { return collector->WindowDecisions() >= 13 * window; });
    EXPECT_TRUE(collector->StopWindow(error));
    gate->Open();
    Drained const drained = Drain(*collector);
    ASSERT_EQ(drained.complete.status, CollectorStatus::Complete);
    ASSERT_EQ(drained.complete.decisions, drained.complete.admittedDecisions);
    for (auto const& piece : drained.pieces) {
      ASSERT_EQ(piece->t0, taken[piece->episode]) << "window " << window;
      taken[piece->episode] += piece->steps;
    }
  }
  EXPECT_TRUE(error.IsOK()) << error.ToString();
}

TEST(CollectorEnv, ABalancePointKeepsTheStreamsWithinOneDecision) {
  // One worker, so that leases run in FIFO order: with more, streams past the balance point keep
  // taking leases while another worker is still in a lease below it, and how far they get depends
  // on thread timing.
  auto const gate = std::make_shared<StepGate>();
  gate->Allow(4 * 5 + 2);
  std::unique_ptr<Collector> collector =
      Driven(Countdowns({.maxSteps = 100000, .gate = gate}), 1, 4);
  mochi::Error error;
  EXPECT_EQ(collector->StartWindow(100, 5, error), 1);
  WaitFor([&] { return collector->WindowDecisions() == 22; });
  EXPECT_TRUE(collector->StopWindow(error));
  gate->Open();
  Drained const drained = Drain(*collector);

  // Each stream's first lease stops at 5 decisions and past that a lease takes one, so the stop
  // finds streams 0 and 1 at 6, stream 3 at 5 and stream 2 at 5, or at 6 with its sixth decision
  // in flight. 8-decision leases would have left streams 0 and 1 at 8 and stream 3 at 0.
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  ASSERT_EQ(drained.decisions.size(), 4u);
  EXPECT_EQ(drained.decisions.at(0), 6);
  EXPECT_EQ(drained.decisions.at(1), 6);
  EXPECT_GE(drained.decisions.at(2), 5);
  EXPECT_LE(drained.decisions.at(2), 6);
  EXPECT_EQ(drained.decisions.at(3), 5);
  EXPECT_EQ(drained.complete.decisions, 17 + drained.decisions.at(2));
  EXPECT_EQ(drained.complete.admittedDecisions, drained.complete.decisions);
}

TEST(CollectorEnv, StopWindowEndsAnOpenWindowButNoEvaluation) {
  // The gate holds the budget window and the evaluation open while StopWindow is called on them.
  auto const gate = std::make_shared<StepGate>();
  std::unique_ptr<Collector> collector = Driven(Countdowns({.gate = gate}), 2, 2);
  mochi::Error error;
  bool const beforeAnyWindow = collector->StopWindow(error);
  EXPECT_EQ(collector->StartWindow(3, error), 1);
  Drain(*collector);
  bool const afterComplete = collector->StopWindow(error);
  gate->Allow(0);
  EXPECT_EQ(collector->StartWindow(2, error), 2);
  mochi::Error budget;
  bool const budgetStopped = collector->StopWindow(budget);
  gate->Open();
  Drained const stopped = Drain(*collector);
  gate->Allow(0);
  collector->Start(100, 1, error);
  mochi::Error evaluation;
  collector->StopWindow(evaluation);
  gate->Open();
  collector->Close();

  EXPECT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_FALSE(beforeAnyWindow);
  EXPECT_FALSE(afterComplete);
  EXPECT_TRUE(budget.IsOK()) << budget.ToString();
  EXPECT_TRUE(budgetStopped);
  EXPECT_EQ(stopped.complete.status, CollectorStatus::Complete);
  EXPECT_EQ(stopped.complete.admittedDecisions, stopped.complete.decisions);
  EXPECT_NE(std::string{evaluation.GetDescription()}.find("evaluation"), std::string::npos);
}

TEST(CollectorEnv, StopWindowAfterCloseBeganReturnsFalse) {
  auto const gate = std::make_shared<StepGate>();
  std::unique_ptr<Collector> collector = Driven(Countdowns({.maxSteps = 1000, .gate = gate}), 2, 2);
  mochi::Error error;
  gate->Allow(0);
  EXPECT_EQ(collector->StartWindow(100, error), 1);
  WaitFor([&] { return gate->Waiting(); });
  std::thread closer([&] { collector->Close(); });
  // Close has begun once it refuses new work.
  WaitFor([&] {
    mochi::Error refused;
    (void)collector->StartWindow(1, refused);
    return std::string{refused.GetDescription()}.find("closed") != std::string::npos;
  });
  mochi::Error stopError;
  bool const stopped = collector->StopWindow(stopError);
  gate->Open();
  closer.join();
  Drained const drained = Drain(*collector);

  EXPECT_TRUE(stopError.IsOK()) << stopError.ToString();
  EXPECT_FALSE(stopped);
  EXPECT_EQ(drained.complete.status, CollectorStatus::Cancelled);
}

TEST(CollectorEnv, StopWindowRacingTheNaturalEndCountsEveryDecisionOnce) {
  std::unique_ptr<Collector> collector = Driven(Countdowns({.maxSteps = 5}), 8, 16);
  mochi::Error error;
  std::map<int64_t, int> taken;
  for (int64_t window = 1; window <= 400; ++window) {
    ASSERT_EQ(collector->StartWindow(1 + window % 3, error), window);
    for (int spin = 0; spin < window % 7; ++spin) {
      std::this_thread::yield();
    }
    collector->StopWindow(error);
    Drained const drained = Drain(*collector);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    ASSERT_EQ(drained.complete.status, CollectorStatus::Complete);
    ASSERT_EQ(drained.complete.decisions, drained.complete.admittedDecisions);
    int64_t total = 0;
    for (auto const& piece : drained.pieces) {
      ASSERT_GT(piece->steps, 0) << "window " << window;
      ASSERT_EQ(piece->t0, taken[piece->episode]) << "window " << window;
      taken[piece->episode] += piece->steps;
      total += piece->steps;
    }
    ASSERT_EQ(total, drained.complete.decisions);
    mochi::Error popError;
    EXPECT_EQ(collector->Pop(std::chrono::microseconds{0}, popError), nullptr);
  }
}

/* One-layer policy for the countdown env with zero mean and std = 1. */
static std::shared_ptr<MlpPolicy const> StochasticUnitPolicy() {
  picojson::object const file{
      {"inputs", test::Features({"a", "b"}, {4, 2})},
      {"outputs", test::Features({"act"}, {3})},
      {"layers",
       picojson::value{picojson::array{
           test::Dense(std::vector<float>(36, 0.0f), {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f})}}},
      {"std",
       picojson::value{picojson::object{
           {"kind", picojson::value{"clampedStd"}},
           {"min", picojson::value{1.0}},
           {"max", picojson::value{1.0}}}}}};
  std::string detail;
  std::shared_ptr<MlpPolicy const> policy =
      MlpPolicy::Parse(picojson::value{file}.serialize(), detail);
  EXPECT_NE(policy, nullptr) << detail;
  return policy;
}

TEST(CollectorEnv, NoiseHoldMaxOneIsBitIdenticalToBaseline) {
  auto collect = [](CollectorPolicy policy) {
    mochi::Error error;
    std::unique_ptr<Collector> collector =
        Collector::Create(Countdowns({.maxSteps = 6}), LabKinds{}, 2, 13, error);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    collector->OpenStream(0, 2, error);
    collector->SetPolicy(std::move(policy), error);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    EXPECT_EQ(collector->StartWindow(12, error), 1);
    Drained drained = Drain(*collector);
    std::sort(drained.pieces.begin(), drained.pieces.end(), [](auto const& a, auto const& b) {
      return a->episode < b->episode;
    });
    return drained;
  };

  auto const stoch = StochasticUnitPolicy();
  Drained const baseSample = collect({.mlp = stoch, .sample = true});
  Drained const explicitSample =
      collect({.mlp = stoch, .sample = true, .noiseHoldMax = 1, .noiseHoldZeta = 2.0f});
  ASSERT_EQ(baseSample.pieces.size(), explicitSample.pieces.size());
  for (std::size_t i = 0; i < baseSample.pieces.size(); ++i) {
    EXPECT_EQ(baseSample.pieces[i]->action, explicitSample.pieces[i]->action);
  }

  auto const det = TinyPolicy();
  Drained const baseStd = collect({.mlp = det, .actionStd = {0.2f, 0.3f, 0.4f}});
  Drained const explicitStd = collect(
      {.mlp = det, .actionStd = {0.2f, 0.3f, 0.4f}, .noiseHoldMax = 1, .noiseHoldZeta = 2.0f});
  ASSERT_EQ(baseStd.pieces.size(), explicitStd.pieces.size());
  for (std::size_t i = 0; i < baseStd.pieces.size(); ++i) {
    EXPECT_EQ(baseStd.pieces[i]->action, explicitStd.pieces[i]->action);
  }
}

TEST(CollectorEnv, NoiseHoldGreaterThanOneHoldsAcrossStepsAndResetsOnEpisodeBoundary) {
  mochi::Error error;
  auto const stoch = StochasticUnitPolicy();
  std::unique_ptr<Collector> collector =
      Collector::Create(Countdowns({.maxSteps = 6}), LabKinds{}, 1, 29, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->OpenStream(0, 1, error);
  collector->SetPolicy(
      {.mlp = stoch, .sample = true, .noiseHoldMax = 6, .noiseHoldZeta = 0.5f}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(36, error), 1);
  Drained const drained = Drain(*collector);
  ASSERT_EQ(drained.complete.status, CollectorStatus::Complete);
  ASSERT_EQ(drained.pieces.size(), 6u);

  int repeatedSteps = 0;
  for (std::size_t ep = 0; ep < drained.pieces.size(); ++ep) {
    auto const& piece = *drained.pieces[ep];
    ASSERT_EQ(piece.steps, 6);
    for (int t = 1; t < piece.steps; ++t) {
      std::span<float const> const prev{
          piece.action.data() + static_cast<std::size_t>(t - 1) * 3, 3};
      std::span<float const> const cur{piece.action.data() + static_cast<std::size_t>(t) * 3, 3};
      if (std::equal(prev.begin(), prev.end(), cur.begin())) {
        ++repeatedSteps;
      }
    }
    if (ep > 0) {
      // Episode boundary resets hold state so step 0 does not reuse the last draw.
      auto const& prevPiece = *drained.pieces[ep - 1];
      std::span<float const> const prevLast{
          prevPiece.action.data() + static_cast<std::size_t>(prevPiece.steps - 1) * 3, 3};
      std::span<float const> const curFirst{piece.action.data(), 3};
      EXPECT_FALSE(std::equal(prevLast.begin(), prevLast.end(), curFirst.begin()));
    }
  }
  EXPECT_GT(repeatedSteps, 0);

  // Episode 1 matches a fresh collector starting at episode 1 with no hold leak.
  collector->Close();
  collector.reset();
  std::unique_ptr<Collector> fresh =
      Collector::Create(Countdowns({.maxSteps = 6}), LabKinds{}, 1, 29, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  fresh->OpenStream(1, 1, error);
  fresh->SetPolicy({.mlp = stoch, .sample = true, .noiseHoldMax = 6, .noiseHoldZeta = 0.5f}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(fresh->StartWindow(6, error), 1);
  Drained const freshDrained = Drain(*fresh);
  ASSERT_EQ(freshDrained.pieces.size(), 1u);
  EXPECT_EQ(freshDrained.pieces[0]->action, drained.pieces[1]->action);
}

TEST(CollectorEnv, NoiseHoldResetsWhenNoiseConfigChangesMidEpisode) {
  auto const stoch = StochasticUnitPolicy();
  auto rowAt = [](EpisodeRecord const& piece, int t) {
    return std::span<float const>{piece.action.data() + static_cast<std::size_t>(t) * 3, 3};
  };
  auto rowsEqual = [](std::span<float const> a, std::span<float const> b) {
    return std::equal(a.begin(), a.end(), b.begin());
  };

  // Pick a seed where a hold is still active across the window boundary.
  uint64_t chosenSeed = 0;
  std::vector<float> keptW1;
  for (uint64_t seed = 1; seed <= 64; ++seed) {
    mochi::Error error;
    std::unique_ptr<Collector> probe =
        Collector::Create(Countdowns({.maxSteps = 40}), LabKinds{}, 1, seed, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    probe->OpenStream(0, 1, error);
    probe->SetPolicy(
        {.mlp = stoch, .sample = true, .noiseHoldMax = 40, .noiseHoldZeta = 0.0f}, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    EXPECT_EQ(probe->StartWindow(2, error), 1);
    Drained const w1 = Drain(*probe);
    ASSERT_EQ(w1.pieces.size(), 1u);
    EXPECT_EQ(probe->StartWindow(6, error), 2);
    Drained const w2 = Drain(*probe);
    ASSERT_EQ(w2.pieces.size(), 1u);
    if (rowsEqual(rowAt(*w1.pieces[0], 0), rowAt(*w1.pieces[0], 1)) &&
        rowsEqual(rowAt(*w1.pieces[0], 1), rowAt(*w2.pieces[0], 0)) &&
        rowsEqual(rowAt(*w2.pieces[0], 0), rowAt(*w2.pieces[0], 3))) {
      chosenSeed = seed;
      keptW1 = w1.pieces[0]->action;
      break;
    }
  }
  ASSERT_GT(chosenSeed, 0u);

  // SetPolicy with unchanged noise hold settings keeps held noise across windows.
  {
    mochi::Error error;
    std::unique_ptr<Collector> persistCollector =
        Collector::Create(Countdowns({.maxSteps = 40}), LabKinds{}, 1, chosenSeed, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    persistCollector->OpenStream(0, 1, error);
    persistCollector->SetPolicy(
        {.mlp = stoch, .sample = true, .version = 1, .noiseHoldMax = 40, .noiseHoldZeta = 0.0f},
        error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    EXPECT_EQ(persistCollector->StartWindow(2, error), 1);
    Drained const pw1 = Drain(*persistCollector);
    ASSERT_EQ(pw1.pieces.size(), 1u);
    EXPECT_EQ(pw1.pieces[0]->action, keptW1);

    persistCollector->SetPolicy(
        {.mlp = stoch, .sample = true, .version = 2, .noiseHoldMax = 40, .noiseHoldZeta = 0.0f},
        error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    EXPECT_EQ(persistCollector->StartWindow(4, error), 2);
    Drained const pw2 = Drain(*persistCollector);
    ASSERT_EQ(pw2.pieces.size(), 1u);
    EXPECT_TRUE(rowsEqual(rowAt(*pw1.pieces[0], 1), rowAt(*pw2.pieces[0], 0)));
    EXPECT_TRUE(rowsEqual(rowAt(*pw2.pieces[0], 0), rowAt(*pw2.pieces[0], 3)));
  }

  // Lowering noiseHoldMax mid-episode resets the held draw right away.
  mochi::Error error;
  std::unique_ptr<Collector> collector =
      Collector::Create(Countdowns({.maxSteps = 40}), LabKinds{}, 1, chosenSeed, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->OpenStream(0, 1, error);
  collector->SetPolicy(
      {.mlp = stoch, .sample = true, .noiseHoldMax = 40, .noiseHoldZeta = 0.0f}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(2, error), 1);
  Drained const w1 = Drain(*collector);
  ASSERT_EQ(w1.pieces.size(), 1u);
  EXPECT_EQ(w1.pieces[0]->action, keptW1);

  collector->SetPolicy(
      {.mlp = stoch, .sample = true, .noiseHoldMax = 2, .noiseHoldZeta = 0.0f}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(20, error), 2);
  Drained const w2 = Drain(*collector);
  ASSERT_EQ(w2.pieces.size(), 1u);
  ASSERT_EQ(w2.pieces[0]->steps, 20);

  EXPECT_FALSE(rowsEqual(rowAt(*w1.pieces[0], 1), rowAt(*w2.pieces[0], 0)));

  int maxRun = 1;
  int curRun = 1;
  for (int t = 1; t < w2.pieces[0]->steps; ++t) {
    if (rowsEqual(rowAt(*w2.pieces[0], t - 1), rowAt(*w2.pieces[0], t))) {
      ++curRun;
      maxRun = std::max(maxRun, curRun);
    } else {
      curRun = 1;
    }
  }
  EXPECT_LE(maxRun, 2);
}

TEST(CollectorEnv, EvaluationBetweenTrainingWindowsPreservesHeldNoiseState) {
  auto runSequence = [](bool runEvalBetween) {
    mochi::Error error;
    auto const stoch = StochasticUnitPolicy();
    std::unique_ptr<Collector> collector =
        Collector::Create(Countdowns({.maxSteps = 12}), LabKinds{}, 1, 47, error);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    collector->OpenStream(0, 1, error);
    CollectorPolicy const trainPolicy{
        .mlp = stoch, .sample = true, .version = 1, .noiseHoldMax = 12, .noiseHoldZeta = 0.0f};
    collector->SetPolicy(trainPolicy, error);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    EXPECT_EQ(collector->StartWindow(4, error), 1);
    Drained const w1 = Drain(*collector);
    EXPECT_EQ(w1.complete.status, CollectorStatus::Complete);

    if (runEvalBetween) {
      collector->SetPolicy({.mlp = stoch, .sample = false, .version = -1}, error);
      EXPECT_TRUE(error.IsOK()) << error.ToString();
      collector->Start(0, 1, error);
      EXPECT_TRUE(error.IsOK()) << error.ToString();
      EXPECT_EQ(Drain(*collector).complete.status, CollectorStatus::Complete);
      collector->SetPolicy(trainPolicy, error);
      EXPECT_TRUE(error.IsOK()) << error.ToString();
    }

    EXPECT_EQ(collector->StartWindow(8, error), 2);
    Drained const w2 = Drain(*collector);
    EXPECT_EQ(w2.complete.status, CollectorStatus::Complete);
    return w2.pieces[0]->action;
  };

  EXPECT_EQ(runSequence(/*runEvalBetween=*/false), runSequence(/*runEvalBetween=*/true));
}

TEST(CollectorEnv, PositionalAggregateInitializerPreservesVersionAndNoiseDefaults) {
  mochi::Error error;
  auto const det = TinyPolicy();
  CollectorPolicy const legacy{det, nullptr, nullptr, nullptr, false, {}, 0.0, 0.0, {}, 7};
  EXPECT_EQ(legacy.version, 7);
  EXPECT_EQ(legacy.noiseHoldMax, 1);
  EXPECT_FLOAT_EQ(legacy.noiseHoldZeta, 2.0f);
  EXPECT_TRUE(legacy.tanhOffset.empty());

  std::unique_ptr<Collector> collector =
      Collector::Create(Countdowns({.maxSteps = 4}), LabKinds{}, 1, 11, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->OpenStream(0, 1, error);
  collector->SetPolicy(legacy, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(2, error), 1);
  Drained const drained = Drain(*collector);
  ASSERT_EQ(drained.complete.status, CollectorStatus::Complete);
  ASSERT_EQ(drained.pieces.size(), 1u);
  EXPECT_EQ(drained.pieces[0]->policyVersion, 7);
}

namespace {

class StatefulStdBatchedPolicy final : public BatchedPolicy {
 public:
  StatefulStdBatchedPolicy(
      bool emitStd,
      bool emitMemory,
      std::optional<int64_t> paramGen = std::nullopt,
      int toggleGenAfterStep = -1,
      std::optional<float> overrideStd = std::nullopt)
      : _emitStd(emitStd),
        _emitMemory(emitMemory),
        _paramGen(paramGen),
        _toggleGenAfterStep(toggleGenAfterStep),
        _overrideStd(overrideStd) {}

  void Bind(int slots, Env const& prototype, Ready ready, mochi::Error& error) override {
    MOCHI_ERROR_RETURN(error);
    _actionDim = prototype.Spec().action.Dim();
    _ready = std::move(ready);
    _actions.assign(static_cast<std::size_t>(slots) * _actionDim, 0.0f);
    _stds.assign(static_cast<std::size_t>(slots) * _actionDim, 0.0f);
    _memPrev.assign(static_cast<std::size_t>(slots) * 2, 0.0f);
    _memNext.assign(static_cast<std::size_t>(slots) * 2, 0.0f);
    _state.assign(static_cast<std::size_t>(slots), 0.0f);
    _slotStep.assign(static_cast<std::size_t>(slots), 0);
  }

  void Capture(
      int slot,
      Env const& env,
      std::span<float const> /*observation*/,
      mochi::Error& error) override {
    MOCHI_ERROR_RETURN(error);
    auto const s = static_cast<std::size_t>(slot);
    if (env.Result().steps == 0) {
      _state[s] = 0.0f;
    }
    _slotStep[s] = env.Result().steps;
    float const prev = _state[s];
    float const next = prev + 1.0f;
    _state[s] = next;
    for (int i = 0; i < _actionDim; ++i) {
      _actions[s * _actionDim + i] = 0.02f * static_cast<float>(i + 1);
      _stds[s * _actionDim + i] =
          _overrideStd.has_value() ? *_overrideStd : 0.1f * static_cast<float>(i + 1);
    }
    _memPrev[s * 2 + 0] = prev;
    _memPrev[s * 2 + 1] = static_cast<float>(slot);
    _memNext[s * 2 + 0] = next;
    _memNext[s * 2 + 1] = static_cast<float>(slot);
  }

  void Submit(int slot) override {
    _ready(slot);
  }

  std::span<float const> Action(int slot) const override {
    return {
        _actions.data() + static_cast<std::size_t>(slot) * _actionDim,
        static_cast<std::size_t>(_actionDim)};
  }

  std::span<float const> ActionStd(int slot) const override {
    if (!_emitStd) {
      return {};
    }
    return {
        _stds.data() + static_cast<std::size_t>(slot) * _actionDim,
        static_cast<std::size_t>(_actionDim)};
  }

  std::span<float const> MemoryPrev(int slot) const override {
    if (!_emitMemory) {
      return {};
    }
    return {_memPrev.data() + static_cast<std::size_t>(slot) * 2, 2};
  }

  std::span<float const> MemoryNext(int slot) const override {
    if (!_emitMemory) {
      return {};
    }
    return {_memNext.data() + static_cast<std::size_t>(slot) * 2, 2};
  }

  std::optional<int64_t> ParameterGeneration(int slot) const override {
    if (_toggleGenAfterStep >= 0 &&
        _slotStep[static_cast<std::size_t>(slot)] > _toggleGenAfterStep) {
      return _paramGen.has_value() ? std::nullopt : std::optional<int64_t>{9};
    }
    return _paramGen;
  }

  void Drain() override {}

 private:
  bool _emitStd = false;
  bool _emitMemory = false;
  std::optional<int64_t> _paramGen;
  int _toggleGenAfterStep = -1;
  std::optional<float> _overrideStd;
  int _actionDim = 0;
  Ready _ready;
  std::vector<float> _actions;
  std::vector<float> _stds;
  std::vector<float> _memPrev;
  std::vector<float> _memNext;
  std::vector<float> _state;
  std::vector<int> _slotStep;
};

} // namespace

TEST(CollectorEnv, BatchedPolicyActionStdMemoryAndParameterGenerationHandoff) {
  mochi::Error error;
  std::unique_ptr<Collector> collector =
      Collector::Create(Countdowns({.maxSteps = 4}), LabKinds{}, 1, 71, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->OpenStream(0, 1, error);

  auto fullPolicy = std::make_shared<StatefulStdBatchedPolicy>(
      /*emitStd=*/true, /*emitMemory=*/true, /*paramGen=*/7);

  // sample=true with policy action_std + affine tanh keeps policyMean and records memory/gen.
  collector->SetPolicy(
      {.batched = fullPolicy,
       .sample = true,
       .tanhScale = {0.5f, 0.5f, 0.5f},
       .tanhOffset = {0.01f, -0.02f, 0.03f}},
      error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(4, error), 1);
  Drained const sampled = Drain(*collector);
  ASSERT_EQ(sampled.complete.status, CollectorStatus::Complete);
  ASSERT_EQ(sampled.pieces.size(), 1u);
  EpisodeRecord const& rec = *sampled.pieces[0];
  ASSERT_EQ(rec.steps, 4);
  ASSERT_EQ(rec.memoryDim, 2);
  ASSERT_EQ(rec.memoryPrev.size(), 8u);
  ASSERT_EQ(rec.memoryNext.size(), 8u);
  EXPECT_EQ(rec.parameterGeneration, (std::vector<int64_t>{7, 7, 7, 7}));
  std::vector<float> const offset{0.01f, -0.02f, 0.03f};
  bool anyDiff = false;
  for (int t = 0; t < rec.steps; ++t) {
    for (int i = 0; i < 3; ++i) {
      float const mean = rec.policyMean[static_cast<std::size_t>(t) * 3 + i];
      float const act = rec.action[static_cast<std::size_t>(t) * 3 + i];
      EXPECT_FLOAT_EQ(mean, 0.02f * static_cast<float>(i + 1));
      EXPECT_GT(act, offset[i] - 0.5f);
      EXPECT_LT(act, offset[i] + 0.5f);
      if (std::abs(act - mean) > 1e-4f) {
        anyDiff = true;
      }
    }
    EXPECT_FLOAT_EQ(rec.memoryPrev[static_cast<std::size_t>(t) * 2 + 0], static_cast<float>(t));
    EXPECT_FLOAT_EQ(rec.memoryNext[static_cast<std::size_t>(t) * 2 + 0], static_cast<float>(t + 1));
  }
  EXPECT_TRUE(anyDiff);

  // sample=false keeps deterministic actions while keeping memory and generation.
  collector->SetPolicy({.batched = fullPolicy, .sample = false}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(4, error), 2);
  Drained const det = Drain(*collector);
  ASSERT_EQ(det.complete.status, CollectorStatus::Complete);
  ASSERT_EQ(det.pieces.size(), 1u);
  EXPECT_EQ(det.pieces[0]->action, det.pieces[0]->policyMean);
  EXPECT_EQ(det.pieces[0]->memoryDim, 2);
  EXPECT_EQ(det.pieces[0]->parameterGeneration, (std::vector<int64_t>{7, 7, 7, 7}));

  // Plain BatchedPolicy without std or memory stays backwards compatible.
  auto plainPolicy =
      std::make_shared<StatefulStdBatchedPolicy>(/*emitStd=*/false, /*emitMemory=*/false);
  collector->SetPolicy({.batched = plainPolicy, .sample = false}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(4, error), 3);
  Drained const plain = Drain(*collector);
  ASSERT_EQ(plain.complete.status, CollectorStatus::Complete);
  ASSERT_EQ(plain.pieces.size(), 1u);
  EXPECT_EQ(plain.pieces[0]->memoryDim, 0);
  EXPECT_TRUE(plain.pieces[0]->memoryPrev.empty());
  EXPECT_TRUE(plain.pieces[0]->memoryNext.empty());
  EXPECT_TRUE(plain.pieces[0]->parameterGeneration.empty());

  // Starting or stopping parameter_generation mid-piece fails closed.
  auto stopGenPolicy = std::make_shared<StatefulStdBatchedPolicy>(
      /*emitStd=*/false, /*emitMemory=*/false, /*paramGen=*/7, /*toggleGenAfterStep=*/0);
  collector->SetPolicy({.batched = stopGenPolicy, .sample = false}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(4, error), 4);
  EXPECT_EQ(Drain(*collector).complete.status, CollectorStatus::Failed);
  collector->Close();
  collector.reset();

  // Starting parameter_generation mid-piece fails closed too.
  std::unique_ptr<Collector> startCollector =
      Collector::Create(Countdowns({.maxSteps = 4}), LabKinds{}, 1, 73, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  startCollector->OpenStream(0, 1, error);
  auto startGenPolicy = std::make_shared<StatefulStdBatchedPolicy>(
      /*emitStd=*/false,
      /*emitMemory=*/false,
      /*paramGen=*/std::nullopt,
      /*toggleGenAfterStep=*/0);
  startCollector->SetPolicy({.batched = startGenPolicy, .sample = false}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(startCollector->StartWindow(4, error), 1);
  EXPECT_EQ(Drain(*startCollector).complete.status, CollectorStatus::Failed);
  startCollector->Close();
  startCollector.reset();

  // Negative per-step action_std fails closed under sample=true.
  std::unique_ptr<Collector> badStdCollector =
      Collector::Create(Countdowns({.maxSteps = 4}), LabKinds{}, 1, 79, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  badStdCollector->OpenStream(0, 1, error);
  auto negStdPolicy = std::make_shared<StatefulStdBatchedPolicy>(
      /*emitStd=*/true,
      /*emitMemory=*/false,
      /*paramGen=*/std::nullopt,
      /*toggleGenAfterStep=*/-1,
      /*overrideStd=*/-0.1f);
  badStdCollector->SetPolicy({.batched = negStdPolicy, .sample = true}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(badStdCollector->StartWindow(4, error), 1);
  EXPECT_EQ(Drain(*badStdCollector).complete.status, CollectorStatus::Failed);
}

namespace {

class NonFiniteMemoryBatchedPolicy final : public BatchedPolicy {
 public:
  void Bind(int slots, Env const& prototype, Ready ready, mochi::Error& error) override {
    MOCHI_ERROR_RETURN(error);
    _actionDim = prototype.Spec().action.Dim();
    _ready = std::move(ready);
    _actions.assign(static_cast<std::size_t>(slots) * _actionDim, 0.1f);
  }
  void Capture(
      int /*slot*/,
      Env const& /*env*/,
      std::span<float const> /*observation*/,
      mochi::Error& error) override {
    MOCHI_ERROR_RETURN(error);
  }
  void Submit(int slot) override {
    _ready(slot);
  }
  std::span<float const> Action(int slot) const override {
    return {
        _actions.data() + static_cast<std::size_t>(slot) * _actionDim,
        static_cast<std::size_t>(_actionDim)};
  }
  std::span<float const> MemoryPrev(int /*slot*/) const override {
    return _badMem;
  }
  std::span<float const> MemoryNext(int /*slot*/) const override {
    return _goodMem;
  }
  void Drain() override {}

 private:
  int _actionDim = 0;
  Ready _ready;
  std::vector<float> _actions;
  std::vector<float> _badMem{std::numeric_limits<float>::quiet_NaN(), 0.0f};
  std::vector<float> _goodMem{1.0f, 0.0f};
};

class ReplayingCountdownEnv final : public Env {
 public:
  ReplayingCountdownEnv(
      int maxSteps,
      std::vector<std::vector<float>> replayRows,
      bool markReplayed = true)
      : _inner({.maxSteps = maxSteps}),
        _replayRows(std::move(replayRows)),
        _markReplayed(markReplayed) {}

  void Reset(int64_t episode, mochi::Error& error) override {
    _inner.Reset(episode, error);
    _replayNext = 0;
    _lastOverridden = false;
    _lastApplied.clear();
  }

  void Step(mochi::Span<float const> action, mochi::Error& error) override {
    _lastOverridden = false;
    _lastApplied.clear();
    if (_replayNext < _replayRows.size()) {
      _lastApplied = _replayRows[_replayNext++];
      _lastOverridden = true;
      std::vector<float> const valid(3, 0.0f);
      mochi::Span<float const> const toStep = _lastApplied.size() == 3
          ? mochi::Span<float const>{_lastApplied.data(), 3}
          : mochi::Span<float const>{valid.data(), 3};
      _inner.Step(toStep, error);
      return;
    }
    _inner.Step(action, error);
  }

  [[nodiscard]] StepAppliedAction LastAppliedAction() const override {
    if (!_lastOverridden) {
      return {};
    }
    return {.action = {_lastApplied.data(), _lastApplied.size()}, .replayed = _markReplayed};
  }

  void WriteObservation(mochi::Span<float> out, mochi::Error& error) const override {
    _inner.WriteObservation(out, error);
  }
  void WriteRecord(mochi::Span<float> out, mochi::Error& error) const override {
    _inner.WriteRecord(out, error);
  }
  [[nodiscard]] bool Done() const override {
    return _inner.Done();
  }
  [[nodiscard]] TaskEpisodeResult const& Result() const override {
    return _inner.Result();
  }
  [[nodiscard]] EnvSpec const& Spec() const override {
    return _inner.Spec();
  }

 private:
  CountdownEnv _inner;
  std::vector<std::vector<float>> _replayRows;
  bool _markReplayed = true;
  std::size_t _replayNext = 0;
  bool _lastOverridden = false;
  std::vector<float> _lastApplied;
};

} // namespace

TEST(CollectorEnv, NonFiniteMemoryFromBatchedPolicyFailsClosed) {
  mochi::Error error;
  std::unique_ptr<Collector> collector =
      Collector::Create(Countdowns({.maxSteps = 4}), LabKinds{}, 1, 31, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->OpenStream(0, 1, error);
  auto badMem = std::make_shared<NonFiniteMemoryBatchedPolicy>();
  collector->SetPolicy({.batched = badMem}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(collector->StartWindow(2, error), 1);
  EXPECT_EQ(Drain(*collector).complete.status, CollectorStatus::Failed);
}

TEST(CollectorEnv, AppliedActionReplayProvenanceAndSlotAreRecorded) {
  std::vector<std::vector<float>> const tape{{0.7f, -0.8f, 0.9f}, {-0.2f, 0.3f, -0.4f}};
  EnvFactory const factory = [tape](mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
    return std::make_unique<ReplayingCountdownEnv>(4, tape);
  };
  mochi::Error error;
  std::unique_ptr<Collector> collector = Collector::Create(factory, LabKinds{}, 2, 19, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  collector->OpenStream(0, 2, error);
  collector->SetPolicy({.mlp = TinyPolicy(), .version = 5}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();

  EXPECT_EQ(collector->StartWindow(4, error), 1);
  Drained const drained = Drain(*collector);
  ASSERT_EQ(drained.complete.status, CollectorStatus::Complete);
  ASSERT_EQ(drained.pieces.size(), 2u);
  std::set<int> slots;
  for (auto const& piece : drained.pieces) {
    slots.insert(piece->slot);
    EXPECT_EQ(piece->policyVersion, 5);
    ASSERT_EQ(piece->steps, 4);
    EXPECT_EQ(
        piece->driver,
        (std::vector<Driver>{Driver::Replay, Driver::Replay, Driver::Policy, Driver::Policy}));
    // Replayed rows record the tape actions rather than the policy means.
    for (int t = 0; t < 2; ++t) {
      for (int i = 0; i < 3; ++i) {
        EXPECT_FLOAT_EQ(piece->action[static_cast<std::size_t>(t) * 3 + i], tape[t][i]);
      }
    }
    for (int t = 2; t < 4; ++t) {
      for (int i = 0; i < 3; ++i) {
        EXPECT_FLOAT_EQ(
            piece->action[static_cast<std::size_t>(t) * 3 + i],
            piece->policyMean[static_cast<std::size_t>(t) * 3 + i]);
      }
    }
  }
  EXPECT_EQ(slots, (std::set<int>{0, 1}));
  collector->Close();
  collector.reset();

  // Wrong-sized replayed action fails closed.
  EnvFactory const badFactory = [](mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
    return std::make_unique<ReplayingCountdownEnv>(4, std::vector<std::vector<float>>{{1.0f}});
  };
  std::unique_ptr<Collector> badCollector = Collector::Create(badFactory, LabKinds{}, 1, 23, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  badCollector->OpenStream(0, 1, error);
  badCollector->SetPolicy({.mlp = TinyPolicy()}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(badCollector->StartWindow(2, error), 1);
  EXPECT_EQ(Drain(*badCollector).complete.status, CollectorStatus::Failed);
  badCollector->Close();
  badCollector.reset();

  // Replayed flag with empty action span fails closed.
  EnvFactory const emptyReplayFactory = [](mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
    return std::make_unique<ReplayingCountdownEnv>(4, std::vector<std::vector<float>>{{}});
  };
  std::unique_ptr<Collector> emptyReplayCollector =
      Collector::Create(emptyReplayFactory, LabKinds{}, 1, 25, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  emptyReplayCollector->OpenStream(0, 1, error);
  emptyReplayCollector->SetPolicy({.mlp = TinyPolicy()}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(emptyReplayCollector->StartWindow(2, error), 1);
  EXPECT_EQ(Drain(*emptyReplayCollector).complete.status, CollectorStatus::Failed);
  emptyReplayCollector->Close();
  emptyReplayCollector.reset();

  // Non-replay action override logs override action while keeping Driver::Policy.
  std::vector<std::vector<float>> const overrideRows{{0.4f, -0.5f, 0.6f}};
  EnvFactory const overrideFactory = [overrideRows](
                                         mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
    return std::make_unique<ReplayingCountdownEnv>(4, overrideRows, /*markReplayed=*/false);
  };
  std::unique_ptr<Collector> overrideCollector =
      Collector::Create(overrideFactory, LabKinds{}, 1, 27, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  overrideCollector->OpenStream(0, 1, error);
  overrideCollector->SetPolicy({.mlp = TinyPolicy()}, error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  EXPECT_EQ(overrideCollector->StartWindow(2, error), 1);
  Drained const over = Drain(*overrideCollector);
  ASSERT_EQ(over.complete.status, CollectorStatus::Complete);
  ASSERT_EQ(over.pieces.size(), 1u);
  EXPECT_EQ(over.pieces[0]->driver, (std::vector<Driver>{Driver::Policy, Driver::Policy}));
  for (int i = 0; i < 3; ++i) {
    EXPECT_FLOAT_EQ(over.pieces[0]->action[i], overrideRows[0][i]);
    EXPECT_FLOAT_EQ(over.pieces[0]->action[3 + i], over.pieces[0]->policyMean[3 + i]);
  }
}
