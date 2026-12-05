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

#include <superdex/control/shared_reference.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) && !defined(__ANDROID__)
#include <superdex/control/shared_memory_region.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace superdex::control {
namespace {

constexpr int32_t kJoints = 7;
constexpr int64_t kPeriodNs = 5'000'000;
constexpr int64_t kTickNs = 1'000'000;
constexpr double kMaxAcceleration = 10.0;
constexpr double kMaxJerk = 5000.0;

SharedReferenceLayout TwoArms() {
  SharedReferenceLayout layout;
  layout.arms = 2;
  layout.joints = {kJoints, kJoints, 0, 0};
  layout.periodNs = kPeriodNs;
  return layout;
}

/* A zero-filled, 64-byte aligned block for a channel inside this process. */
struct LocalBlock {
  LocalBlock() : storage(SharedReferenceChannel::Bytes() / 64 + 1) {}
  void* Data() {
    return storage.data();
  }
  struct alignas(64) Line {
    std::array<unsigned char, 64> bytes{};
  };
  std::vector<Line> storage;
};

std::unique_ptr<SharedReferenceChannel> AttachOrFail(void* memory) {
  std::string error;
  auto channel = SharedReferenceChannel::Attach(memory, TwoArms(), false, 1'000'000'000, error);
  EXPECT_NE(channel, nullptr) << error;
  return channel;
}

/* The publisher's clock in the tests at fake time. */
int64_t fakeNowNs = 0;
int64_t FakeNow() {
  return fakeNowNs;
}

Eigen::VectorXd Limit(double value) {
  return Eigen::VectorXd::Constant(kJoints, value);
}

/* Stand-in for the IK: a jerk per period within the limits, its command state chained exactly from
 * segment to segment, restartable at any state. */
class ChainSolver {
 public:
  explicit ChainSolver(uint32_t seed)
      : _rng{seed},
        _position(Eigen::VectorXd::Zero(kJoints)),
        _velocity(Eigen::VectorXd::Zero(kJoints)),
        _acceleration(Eigen::VectorXd::Zero(kJoints)),
        _jerk(Eigen::VectorXd::Zero(kJoints)) {}

  void Restart(
      Eigen::VectorXd const& position,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& acceleration) {
    _position = position;
    _velocity = velocity;
    _acceleration = acceleration;
  }

  /* The segment from startNs; the command state then advances to its end. */
  SharedSegment Next(int64_t startNs) {
    double const dt = static_cast<double>(kPeriodNs) * 1e-9;
    std::uniform_real_distribution<double> noise(-4.0, 4.0);
    for (int32_t joint = 0; joint < kJoints; ++joint) {
      double const target = -2.0 * _velocity[joint] - 0.5 * _position[joint] + noise(_rng);
      double const bounded = std::clamp(target, -0.8 * kMaxAcceleration, 0.8 * kMaxAcceleration);
      _jerk[joint] = std::clamp((bounded - _acceleration[joint]) / dt, -kMaxJerk, kMaxJerk);
    }
    SharedSegment segment;
    EXPECT_EQ(
        BuildSharedSegment(
            _position,
            _velocity,
            _acceleration,
            _jerk,
            startNs,
            kPeriodNs,
            Limit(kMaxAcceleration),
            Limit(kMaxJerk),
            segment),
        Status::Ok);
    _position += dt * (_velocity + dt * (_acceleration / 2.0 + dt * _jerk / 6.0));
    _velocity += dt * (_acceleration + dt * _jerk / 2.0);
    _acceleration += dt * _jerk;
    return segment;
  }

 private:
  std::mt19937 _rng;
  Eigen::VectorXd _position;
  Eigen::VectorXd _velocity;
  Eigen::VectorXd _acceleration;
  Eigen::VectorXd _jerk;
};

JointReference MakeReference() {
  return {
      .position = Limit(0.0),
      .velocity = Limit(0.0),
      .acceleration = Limit(0.0),
      .trajectoryId = {}};
}

/* The knot state reached by integrating knot from over duration. */
SharedKnot Advance(SharedKnot const& from, double duration) {
  SharedKnot to = from;
  for (int32_t joint = 0; joint < kJoints; ++joint) {
    auto const j = static_cast<size_t>(joint);
    double const t = duration;
    to.position[j] = from.position[j] +
        t * (from.velocity[j] + t * (from.acceleration[j] / 2.0 + t * from.jerk[j] / 6.0));
    to.velocity[j] = from.velocity[j] + t * (from.acceleration[j] + t * from.jerk[j] / 2.0);
    to.acceleration[j] = from.acceleration[j] + t * from.jerk[j];
  }
  return to;
}

TEST(SharedSegmentTest, StopIsContinuousWithinLimitsAndEndsAtRest) {
  std::mt19937 rng{7};
  std::uniform_real_distribution<double> velocity(-3.0, 3.0);
  std::uniform_real_distribution<double> acceleration(-kMaxAcceleration, kMaxAcceleration);
  std::uniform_real_distribution<double> jerk(-kMaxJerk, kMaxJerk);
  for (int trial = 0; trial < 500; ++trial) {
    Eigen::VectorXd v(kJoints);
    Eigen::VectorXd a(kJoints);
    Eigen::VectorXd j(kJoints);
    for (int32_t joint = 0; joint < kJoints; ++joint) {
      v[joint] = trial % 5 == 0 ? 0.0 : velocity(rng);
      a[joint] = acceleration(rng);
      // The solved piece keeps the acceleration within its limit, as the IK does.
      double const dt = static_cast<double>(kPeriodNs) * 1e-9;
      j[joint] = std::clamp(
          jerk(rng), (-kMaxAcceleration - a[joint]) / dt, (kMaxAcceleration - a[joint]) / dt);
    }
    SharedSegment segment;
    ASSERT_EQ(
        BuildSharedSegment(
            Limit(0.3),
            v,
            a,
            j,
            1000,
            kPeriodNs,
            Limit(kMaxAcceleration),
            Limit(kMaxJerk),
            segment),
        Status::Ok);
    ASSERT_GE(segment.knotCount, 2);
    ASSERT_LE(segment.knotCount, kSharedReferenceMaxKnots);
    EXPECT_EQ(segment.knots[0].offset, 0.0);
    for (int32_t k = 1; k < segment.knotCount; ++k) {
      SharedKnot const& previous = segment.knots[static_cast<size_t>(k - 1)];
      SharedKnot const& knot = segment.knots[static_cast<size_t>(k)];
      SharedKnot const reached = Advance(previous, knot.offset - previous.offset);
      for (int32_t joint = 0; joint < kJoints; ++joint) {
        auto const i = static_cast<size_t>(joint);
        EXPECT_NEAR(reached.position[i], knot.position[i], 1e-9) << "trial " << trial;
        EXPECT_NEAR(reached.velocity[i], knot.velocity[i], 1e-9) << "trial " << trial;
        EXPECT_NEAR(reached.acceleration[i], knot.acceleration[i], 1e-7) << "trial " << trial;
        if (k > 1) {
          EXPECT_NEAR(knot.jerk[i], 0.0, kMaxJerk);
          EXPECT_NEAR(knot.acceleration[i], 0.0, kMaxAcceleration + 1e-9);
        }
      }
    }
    SharedKnot const& hold = segment.knots[static_cast<size_t>(segment.knotCount - 1)];
    for (int32_t joint = 0; joint < kJoints; ++joint) {
      auto const i = static_cast<size_t>(joint);
      EXPECT_EQ(hold.velocity[i], 0.0);
      EXPECT_EQ(hold.acceleration[i], 0.0);
      EXPECT_EQ(hold.jerk[i], 0.0);
    }
  }
}

TEST(SharedSegmentTest, StopsFromBeyondTheAccelerationLimit) {
  // Decelerating harder than the limit, the stop eases back to it and still ends at rest.
  Eigen::VectorXd const velocity = Limit(2.0);
  Eigen::VectorXd const acceleration = Limit(-1.5 * kMaxAcceleration);
  SharedSegment segment;
  ASSERT_EQ(
      BuildSharedSegment(
          Limit(0.3),
          velocity,
          acceleration,
          Limit(0.0),
          1000,
          kPeriodNs,
          Limit(kMaxAcceleration),
          Limit(kMaxJerk),
          segment),
      Status::Ok);
  for (int32_t k = 1; k < segment.knotCount; ++k) {
    SharedKnot const& previous = segment.knots[static_cast<size_t>(k - 1)];
    SharedKnot const& knot = segment.knots[static_cast<size_t>(k)];
    SharedKnot const reached = Advance(previous, knot.offset - previous.offset);
    EXPECT_NEAR(reached.velocity[0], knot.velocity[0], 1e-9) << "knot " << k;
    EXPECT_NEAR(reached.acceleration[0], knot.acceleration[0], 1e-7) << "knot " << k;
  }
}

TEST(SharedSegmentTest, RejectsBadLimitsAndValues) {
  SharedSegment segment;
  Eigen::VectorXd const zero = Limit(0.0);
  EXPECT_EQ(
      BuildSharedSegment(zero, zero, zero, zero, 0, kPeriodNs, zero, Limit(kMaxJerk), segment),
      Status::InvalidConfig);
  EXPECT_EQ(
      BuildSharedSegment(
          Limit(std::nan("")), zero, zero, zero, 0, kPeriodNs, Limit(1.0), Limit(1.0), segment),
      Status::InvalidState);
}

TEST(SharedReferenceChannelTest, RoundTripsSegmentsAndStates) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  ChainSolver solver{1};
  SharedSegment published = solver.Next(5 * kPeriodNs);
  published.session = 3;
  published.id = 9;
  channel->PublishSegment(1, published);
  SharedSegment read;
  ASSERT_TRUE(channel->ReadSegment(1, read));
  EXPECT_EQ(read.id, published.id);
  EXPECT_EQ(read.knotCount, published.knotCount);
  EXPECT_EQ(
      std::memcmp(
          read.knots.data(),
          published.knots.data(),
          sizeof(SharedKnot) * static_cast<size_t>(published.knotCount)),
      0);
  ASSERT_TRUE(channel->ReadSegment(0, read));
  EXPECT_EQ(read.id, 0U);

  SharedArmState state;
  state.tickNs = 42;
  state.joints = kJoints;
  state.position[3] = 1.5;
  channel->PublishArmState(0, state);
  SharedArmState readState;
  ASSERT_TRUE(channel->ReadArmState(0, readState));
  EXPECT_EQ(std::memcmp(&readState, &state, sizeof(state)), 0);
}

TEST(SharedReferenceChannelTest, SecondPartyJoinsAndOtherLayoutsAreRejected) {
  LocalBlock block;
  auto first = AttachOrFail(block.Data());
  auto second = AttachOrFail(block.Data());
  EXPECT_EQ(first->BeginSession(1), 1U);
  EXPECT_EQ(second->Session(), 1U);
  SharedReferenceLayout other = TwoArms();
  other.joints[1] = 6;
  std::string error;
  EXPECT_EQ(SharedReferenceChannel::Attach(block.Data(), other, false, 0, error), nullptr);
  EXPECT_NE(error.find("layout"), std::string::npos);
}

TEST(SharedReferenceChannelTest, TheOwnerReformatsAStaleLayout) {
  LocalBlock block;
  SharedReferenceLayout old = TwoArms();
  old.periodNs = 2 * kPeriodNs;
  std::string error;
  ASSERT_NE(SharedReferenceChannel::Attach(block.Data(), old, false, 0, error), nullptr);
  auto owner = SharedReferenceChannel::Attach(block.Data(), TwoArms(), true, 1'000'000'000, error);
  ASSERT_NE(owner, nullptr) << error;
  EXPECT_NE(AttachOrFail(block.Data()), nullptr);
}

TEST(SharedReferenceChannelTest, TheOwnerFormatsABlockLeftMidFormat) {
  LocalBlock block;
  // The format word leads the block: a party died between marking it formatting and ready.
  std::atomic_ref<uint32_t>(*static_cast<uint32_t*>(block.Data())).store(1);
  std::string error;
  EXPECT_EQ(
      SharedReferenceChannel::Attach(block.Data(), TwoArms(), false, 1'000'000, error), nullptr);
  EXPECT_NE(error.find("never formatted"), std::string::npos);
  EXPECT_NE(
      SharedReferenceChannel::Attach(block.Data(), TwoArms(), true, 1'000'000, error), nullptr)
      << error;
  EXPECT_NE(AttachOrFail(block.Data()), nullptr);
}

TEST(SharedReferenceChannelTest, AnArmNamedByOtherJointsFailsWhileItsPartyRuns) {
  LocalBlock block;
  SharedReferenceLayout solver = TwoArms();
  solver.armIds = {SharedArmId({"right_1"}), SharedArmId({"left_1"}), 0, 0};
  std::string error;
  auto channel = SharedReferenceChannel::Attach(block.Data(), solver, true, 1'000'000'000, error);
  ASSERT_NE(channel, nullptr) << error;
  channel->Heartbeat(SharedReferenceNowNs());
  SharedReferenceLayout arm = TwoArms();
  arm.armIds[0] = SharedArmId({"left_1"});
  EXPECT_EQ(
      SharedReferenceChannel::Attach(block.Data(), arm, false, 1'000'000'000, error), nullptr);
  EXPECT_NE(error.find("arm 0"), std::string::npos);
  arm.armIds = {0, SharedArmId({"left_1"}), 0, 0};
  EXPECT_NE(
      SharedReferenceChannel::Attach(block.Data(), arm, false, 1'000'000'000, error), nullptr);
  // Once the solver is stale, the claim is a stale block's and is replaced.
  channel->Heartbeat(SharedReferenceNowNs() - 2'000'000'000);
  arm.armIds = {SharedArmId({"left_1"}), 0, 0, 0};
  EXPECT_NE(
      SharedReferenceChannel::Attach(block.Data(), arm, false, 1'000'000'000, error), nullptr);
}

TEST(SharedReferenceChannelTest, ArmsSeeACommitWholeOrNotAtAll) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  ChainSolver solver{11};
  SharedSegment segment = solver.Next(kPeriodNs);
  segment.id = 1;
  channel->StageSegment(0, segment);
  segment.id = 2;
  channel->StageSegment(1, segment);
  SharedSegment read;
  EXPECT_FALSE(channel->ReadSegment(0, read));
  EXPECT_FALSE(channel->ReadSegment(1, read));
  channel->CommitSegments();
  ASSERT_TRUE(channel->ReadSegment(0, read));
  EXPECT_EQ(read.id, 1U);
  ASSERT_TRUE(channel->ReadSegment(1, read));
  EXPECT_EQ(read.id, 2U);
  // A dropped stage is never committed: the next commit gives its arm none.
  segment.id = 3;
  channel->StageSegment(0, segment);
  channel->DropStaged();
  segment.id = 4;
  channel->StageSegment(1, segment);
  channel->CommitSegments();
  ASSERT_TRUE(channel->ReadSegment(0, read));
  EXPECT_EQ(read.id, 0U);
  ASSERT_TRUE(channel->ReadSegment(1, read));
  EXPECT_EQ(read.id, 4U);
}

TEST(SharedReferenceChannelTest, TheLastCommitsStayReadableWhileOneIsStaged) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  ChainSolver solver{12};
  SharedSegment segment = solver.Next(kPeriodNs);
  for (uint64_t id = 1; id <= static_cast<uint64_t>(SharedReferenceChannel::kSegmentSlots); ++id) {
    segment.id = id;
    channel->PublishSegment(0, segment);
  }
  channel->StageSegment(0, segment);
  SharedSegment read;
  ASSERT_TRUE(channel->ReadSegment(0, 1, read));
  EXPECT_EQ(read.id, 1U);
  channel->DropStaged();
  ASSERT_TRUE(channel->ReadSegment(0, 1, read));
  EXPECT_EQ(read.id, 1U);
}

std::unique_ptr<SharedReferenceFollower> FollowerOrFail(
    SharedReferenceChannel& channel,
    int32_t arm) {
  std::string error;
  auto follower = SharedReferenceFollower::Create(channel, {.arm = arm}, error);
  EXPECT_NE(follower, nullptr) << error;
  return follower;
}

std::unique_ptr<SharedReferencePublisher> PublisherOrFail(SharedReferenceChannel& channel) {
  std::string error;
  auto publisher = SharedReferencePublisher::Create(channel, {.clock = &FakeNow}, error);
  EXPECT_NE(publisher, nullptr) << error;
  return publisher;
}

TEST(SharedReferenceFollowerTest, HoldsUntilAContinuousSegmentStarts) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  channel->BeginSession(0);
  auto follower = FollowerOrFail(*channel, 0);
  Eigen::VectorXd const start = Limit(0.25);
  ASSERT_EQ(follower->Reset(start, 0), Status::Ok);
  ChainSolver solver{2};
  solver.Restart(start, Limit(0.0), Limit(0.0));
  SharedSegment segment = solver.Next(3 * kTickNs);
  segment.session = 1;
  segment.id = 1;
  channel->PublishSegment(0, segment);

  JointReference reference = MakeReference();
  ASSERT_EQ(follower->Update(kTickNs, start, Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->CurrentMode(), SharedReferenceFollower::Mode::Holding);
  EXPECT_EQ(reference.position, start);
  ASSERT_EQ(follower->Update(4 * kTickNs, start, Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->CurrentMode(), SharedReferenceFollower::Mode::Tracking);
  EXPECT_EQ(follower->Diagnostics().adopted, 1U);
  EXPECT_EQ(follower->Diagnostics().refused, 0U);
  SharedArmState state;
  ASSERT_TRUE(channel->ReadArmState(0, state));
  EXPECT_EQ(state.segmentId, 1U);
  EXPECT_EQ(state.referencePosition[2], reference.position[2]);
}

TEST(SharedReferenceFollowerTest, RefusesADiscontinuousSegment) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  channel->BeginSession(0);
  auto follower = FollowerOrFail(*channel, 1);
  ASSERT_EQ(follower->Reset(Limit(0.0), 0), Status::Ok);
  ChainSolver solver{3};
  solver.Restart(Limit(0.01), Limit(0.0), Limit(0.0));
  SharedSegment segment = solver.Next(kTickNs);
  segment.session = 1;
  segment.id = 1;
  channel->PublishSegment(1, segment);
  JointReference reference = MakeReference();
  ASSERT_EQ(follower->Update(2 * kTickNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->Diagnostics().refused, 1U);
  EXPECT_EQ(reference.position, Limit(0.0));
}

TEST(SharedReferenceFollowerTest, RefusesASegmentDiscontinuousBetweenKnots) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  channel->BeginSession(0);
  auto follower = FollowerOrFail(*channel, 0);
  ASSERT_EQ(follower->Reset(Limit(0.0), 0), Status::Ok);
  ChainSolver solver{12};
  SharedSegment segment = solver.Next(kTickNs);
  segment.session = 1;
  segment.id = 1;
  // Continuous with the hold at its start, but its stop begins 1 mm away from where the cubic ends.
  segment.knots[1].position[0] += 1e-3;
  channel->PublishSegment(0, segment);
  JointReference reference = MakeReference();
  ASSERT_EQ(follower->Update(2 * kTickNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->Diagnostics().refused, 1U);
  EXPECT_EQ(follower->Diagnostics().adopted, 0U);
}

TEST(SharedReferenceFollowerTest, RefusesSegmentsOfAnotherSession) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  channel->BeginSession(0);
  channel->BeginSession(0);
  auto follower = FollowerOrFail(*channel, 0);
  ASSERT_EQ(follower->Reset(Limit(0.0), 0), Status::Ok);
  ChainSolver solver{13};
  SharedSegment segment = solver.Next(kTickNs);
  // An earlier solver's segment, continuous with the hold.
  segment.session = 1;
  segment.id = 1;
  channel->PublishSegment(0, segment);
  JointReference reference = MakeReference();
  ASSERT_EQ(follower->Update(2 * kTickNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->Diagnostics().refused, 1U);
  EXPECT_EQ(follower->CurrentMode(), SharedReferenceFollower::Mode::Holding);
}

TEST(SharedReferenceFollowerTest, FollowsTheSolverOfABlockReformattedUnderIt) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  channel->BeginSession(0);
  auto follower = FollowerOrFail(*channel, 0);
  ASSERT_EQ(follower->Reset(Limit(0.0), 0), Status::Ok);
  ChainSolver solver{14};
  JointReference reference = MakeReference();
  int64_t now = 0;
  for (uint64_t id = 1; id <= 3; ++id) {
    now = static_cast<int64_t>(id) * kPeriodNs;
    SharedSegment segment = solver.Next(now);
    segment.session = 1;
    segment.id = id;
    channel->PublishSegment(0, segment);
    ASSERT_EQ(follower->Update(now, Limit(0.0), Limit(0.0), reference), Status::Ok);
  }
  ASSERT_EQ(follower->Tracked().id, 3U);
  for (int32_t tick = 0;
       tick < 1000 && follower->CurrentMode() != SharedReferenceFollower::Mode::Holding;
       ++tick) {
    now += kTickNs;
    ASSERT_EQ(follower->Update(now, Limit(0.0), Limit(0.0), reference), Status::Ok);
  }
  ASSERT_EQ(follower->CurrentMode(), SharedReferenceFollower::Mode::Holding);
  // A restarted solver reformats the block (as after a crash mid-format): commits and sessions
  // start over, so its first segment is again session 1, id 1.
  std::atomic_ref<uint32_t>(*static_cast<uint32_t*>(block.Data())).store(1);
  std::string error;
  ASSERT_NE(
      SharedReferenceChannel::Attach(block.Data(), TwoArms(), true, 1'000'000, error), nullptr)
      << error;
  ASSERT_EQ(channel->BeginSession(now), 1U);
  solver.Restart(reference.position, Limit(0.0), Limit(0.0));
  SharedSegment segment = solver.Next(now + kPeriodNs);
  segment.session = 1;
  segment.id = 1;
  channel->PublishSegment(0, segment);
  ASSERT_EQ(follower->Update(now + kPeriodNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->Tracked().id, 1U);
  EXPECT_EQ(follower->CurrentMode(), SharedReferenceFollower::Mode::Tracking);
}

TEST(SharedReferenceFollowerTest, AdoptsAStartedSegmentBeforeTheNextOneReplacesIt) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  channel->BeginSession(0);
  auto follower = FollowerOrFail(*channel, 0);
  ASSERT_EQ(follower->Reset(Limit(0.0), 0), Status::Ok);
  ChainSolver solver{9};
  JointReference reference = MakeReference();
  SharedSegment first = solver.Next(kPeriodNs);
  first.session = 1;
  first.id = 1;
  channel->PublishSegment(0, first);
  ASSERT_EQ(follower->Update(kTickNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  // The next segment is published before the arm's first tick past the first one's start.
  SharedSegment second = solver.Next(2 * kPeriodNs);
  second.session = 1;
  second.id = 2;
  channel->PublishSegment(0, second);
  ASSERT_EQ(follower->Update(kPeriodNs + kTickNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->Tracked().id, 1U);
  ASSERT_EQ(follower->Update(2 * kPeriodNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->Tracked().id, 2U);
  EXPECT_EQ(follower->Diagnostics().refused, 0U);
}

TEST(SharedReferenceFollowerTest, ALateArmAdoptsEverySegmentItMissedInOrder) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  channel->BeginSession(0);
  auto follower = FollowerOrFail(*channel, 0);
  ASSERT_EQ(follower->Reset(Limit(0.0), 0), Status::Ok);
  ChainSolver solver{10};
  JointReference reference = MakeReference();
  ASSERT_EQ(follower->Update(kTickNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  for (uint64_t id = 1; id <= 3; ++id) {
    SharedSegment segment = solver.Next(static_cast<int64_t>(id) * kPeriodNs);
    segment.session = 1;
    segment.id = id;
    channel->PublishSegment(0, segment);
  }
  // The arm's next tick comes after all three have started.
  ASSERT_EQ(
      follower->Update(3 * kPeriodNs + kTickNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
  EXPECT_EQ(follower->Tracked().id, 3U);
  EXPECT_EQ(follower->Diagnostics().adopted, 3U);
  EXPECT_EQ(follower->Diagnostics().refused, 0U);
}

TEST(SharedReferenceFollowerTest, StopsThenHoldsWhenSegmentsStop) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  channel->BeginSession(0);
  auto follower = FollowerOrFail(*channel, 0);
  ASSERT_EQ(follower->Reset(Limit(0.0), 0), Status::Ok);
  ChainSolver solver{4};
  SharedSegment segment = solver.Next(0);
  segment.session = 1;
  segment.id = 1;
  channel->PublishSegment(0, segment);
  JointReference reference = MakeReference();
  JointReference previous = MakeReference();
  ASSERT_EQ(follower->Update(0, Limit(0.0), Limit(0.0), previous), Status::Ok);
  bool stopped = false;
  for (int64_t tick = 1; tick < 2000; ++tick) {
    ASSERT_EQ(follower->Update(tick * kTickNs / 10, Limit(0.0), Limit(0.0), reference), Status::Ok);
    stopped = stopped || follower->CurrentMode() == SharedReferenceFollower::Mode::Stopping;
    // 0.1 ms ticks: the acceleration moves by at most j_max dt.
    EXPECT_LE(
        (reference.acceleration - previous.acceleration).cwiseAbs().maxCoeff(),
        kMaxJerk * 1e-4 + 1e-9);
    previous = reference;
  }
  EXPECT_TRUE(stopped);
  EXPECT_EQ(follower->CurrentMode(), SharedReferenceFollower::Mode::Holding);
  EXPECT_EQ(reference.velocity, Limit(0.0));
}

/* One solver period at fake time: the arm ticks every millisecond, the solver predicts, solves and
 * publishes at lead before each start (unless skipped). */
struct Rig {
  explicit Rig(uint32_t seed) : solver{seed} {
    channel = AttachOrFail(block.Data());
    follower = FollowerOrFail(*channel, 0);
    publisher = PublisherOrFail(*channel);
  }

  /* Ticks the arm up to (not including) untilNs. */
  void TickArm(int64_t untilNs) {
    for (; armNs < untilNs; armNs += kTickNs) {
      ASSERT_EQ(follower->Update(armNs, Limit(0.0), Limit(0.0), reference), Status::Ok);
    }
  }

  SharedArmLink Solve(int64_t startNs, int64_t nowNs, bool publish) {
    SharedArmState state;
    SharedArmLink const link = publisher->Predict(0, startNs, nowNs, q, v, a, state);
    if (link == SharedArmLink::Resync) {
      solver.Restart(q, v, a);
    }
    SharedSegment segment = solver.Next(startNs);
    publisher->Stage(0, segment, nowNs);
    fakeNowNs = publish ? nowNs : startNs;
    EXPECT_EQ(publisher->Commit(), publish);
    return link;
  }

  LocalBlock block;
  std::unique_ptr<SharedReferenceChannel> channel;
  std::unique_ptr<SharedReferenceFollower> follower;
  std::unique_ptr<SharedReferencePublisher> publisher;
  ChainSolver solver;
  JointReference reference = MakeReference();
  int64_t armNs = 0;
  Eigen::VectorXd q = Limit(0.0);
  Eigen::VectorXd v = Limit(0.0);
  Eigen::VectorXd a = Limit(0.0);
};

TEST(SharedReferencePublisherTest, ChainsAndResyncsAfterAMissedDeadline) {
  Rig rig{5};
  ASSERT_EQ(rig.follower->Reset(Limit(0.0), 0), Status::Ok);
  rig.publisher->BeginSession(0);
  constexpr int64_t kLead = 2'000'000;
  std::vector<SharedArmLink> links;
  for (int64_t k = 1; k <= 12; ++k) {
    int64_t const start = k * kPeriodNs;
    rig.TickArm(start - kLead + 1);
    links.push_back(rig.Solve(start, start - kLead, /*publish=*/k != 6));
  }
  rig.TickArm(14 * kPeriodNs);
  // The first solve starts from the arm's hold; the one after the missed deadline from the stop the
  // arm then entered; every other one continues the last.
  std::vector<SharedArmLink> expected(12, SharedArmLink::Chained);
  expected[0] = SharedArmLink::Resync;
  expected[6] = SharedArmLink::Resync;
  EXPECT_EQ(links, expected);
  EXPECT_EQ(rig.follower->Diagnostics().refused, 0U);
  EXPECT_EQ(rig.follower->Diagnostics().adopted, 11U);
  EXPECT_EQ(rig.publisher->Diagnostics().deadlineMisses, 1U);
}

TEST(SharedReferencePublisherTest, ChainsWithALeadLongerThanThePeriod) {
  Rig rig{7};
  ASSERT_EQ(rig.follower->Reset(Limit(0.0), 0), Status::Ok);
  rig.publisher->BeginSession(0);
  // Each solve starts while the arm still tracks the segment two before the latest.
  constexpr int64_t kLead = 2 * kPeriodNs + 2 * kTickNs;
  std::vector<SharedArmLink> links;
  for (int64_t k = 3; k <= 14; ++k) {
    int64_t const start = k * kPeriodNs;
    rig.TickArm(start - kLead + 1);
    links.push_back(rig.Solve(start, start - kLead, /*publish=*/true));
  }
  rig.TickArm(16 * kPeriodNs);
  std::vector<SharedArmLink> expected(12, SharedArmLink::Chained);
  expected[0] = SharedArmLink::Resync;
  EXPECT_EQ(links, expected);
  EXPECT_EQ(rig.follower->Diagnostics().refused, 0U);
  EXPECT_EQ(rig.follower->Diagnostics().adopted, 12U);
}

TEST(SharedReferencePublisherTest, ARestartedSolverContinuesFromTheArmsHold) {
  Rig rig{6};
  ASSERT_EQ(rig.follower->Reset(Limit(0.1), 0), Status::Ok);
  rig.publisher->BeginSession(0);
  rig.TickArm(kPeriodNs - 2 * kTickNs);
  EXPECT_EQ(rig.Solve(kPeriodNs, rig.armNs, true), SharedArmLink::Resync);
  // The solver dies; the arm stops and holds.
  rig.TickArm(400 * kPeriodNs);
  ASSERT_EQ(rig.follower->CurrentMode(), SharedReferenceFollower::Mode::Holding);
  rig.publisher = PublisherOrFail(*rig.channel);
  rig.publisher->BeginSession(rig.armNs);
  int64_t const start = 402 * kPeriodNs;
  EXPECT_EQ(rig.Solve(start, rig.armNs, true), SharedArmLink::Resync);
  EXPECT_EQ(rig.q, rig.reference.position);
  rig.TickArm(start + 2 * kTickNs);
  EXPECT_EQ(rig.follower->Diagnostics().adopted, 2U);
  EXPECT_EQ(rig.follower->Diagnostics().refused, 0U);
  EXPECT_EQ(rig.follower->Tracked().session, 2U);
}

/* Every value of segment id is derived from id and its position, so a mix of two writes shows. */
SharedSegment Pattern(uint64_t id) {
  SharedSegment segment;
  segment.id = id;
  segment.session = id * 3;
  segment.startNs = static_cast<int64_t>(id) * 7;
  segment.joints = kJoints;
  segment.knotCount = 1 + static_cast<int32_t>(id % kSharedReferenceMaxKnots);
  for (int32_t k = 0; k < segment.knotCount; ++k) {
    SharedKnot& knot = segment.knots[static_cast<size_t>(k)];
    knot.offset = static_cast<double>(id) + k;
    for (int32_t joint = 0; joint < kJoints; ++joint) {
      double const value = static_cast<double>(id) * 1000.0 + k * 10.0 + joint;
      auto const j = static_cast<size_t>(joint);
      knot.position[j] = value;
      knot.velocity[j] = -value;
      knot.acceleration[j] = 2.0 * value;
      knot.jerk[j] = value + 0.5;
    }
  }
  return segment;
}

bool MatchesPattern(SharedSegment const& read) {
  SharedSegment const expected = Pattern(read.id);
  return read.session == expected.session && read.startNs == expected.startNs &&
      read.knotCount == expected.knotCount &&
      std::memcmp(
          read.knots.data(),
          expected.knots.data(),
          sizeof(SharedKnot) * static_cast<size_t>(expected.knotCount)) == 0;
}

/* Reads segments while another party writes them; counts reads, torn reads and ids going back. */
struct StressResult {
  uint64_t reads = 0;
  uint64_t torn = 0;
  uint64_t backwards = 0;
  uint64_t failures = 0;
  uint64_t lastId = 0;
};

void ReadOnce(SharedReferenceChannel const& channel, SharedSegment& read, StressResult& result) {
  if (!channel.ReadSegment(0, read)) {
    ++result.failures;
    return;
  }
  ++result.reads;
  result.torn += MatchesPattern(read) ? 0 : 1;
  result.backwards += read.id < result.lastId ? 1 : 0;
  result.lastId = std::max(result.lastId, read.id);
}

/* The writer starts once the reader runs and goes on past kWrites until the reader has read
 * kReads times, so the reads overlap the writes however the threads are scheduled. A reader first
 * scheduled after the writer finished would otherwise read only the last segment. */
TEST(SharedReferenceStressTest, ThreadsNeverSeeATornSegment) {
  LocalBlock block;
  auto channel = AttachOrFail(block.Data());
  constexpr uint64_t kWrites = 200'000;
  constexpr uint64_t kReads = 1'000;
  // Bounds both loops, so a channel that never reads back fails the test instead of hanging it.
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  std::atomic<bool> started = false;
  std::atomic<uint64_t> reads = 0;
  std::atomic<uint64_t> finalId = 0; // the last id published, once the writer is done
  StressResult result;
  std::thread reader([&] {
    started = true;
    SharedSegment read;
    while ((finalId == 0 || result.lastId < finalId) &&
           std::chrono::steady_clock::now() < deadline) {
      ReadOnce(*channel, read, result);
      reads = result.reads;
    }
  });
  while (!started) {
    std::this_thread::yield();
  }
  uint64_t id = 0;
  while (id < kWrites || (reads < kReads && std::chrono::steady_clock::now() < deadline)) {
    channel->PublishSegment(0, Pattern(++id));
  }
  finalId = id;
  reader.join();
  EXPECT_GE(result.reads, kReads);
  EXPECT_EQ(result.lastId, id);
  EXPECT_EQ(result.torn, 0U);
  EXPECT_EQ(result.backwards, 0U);
}

#if defined(__linux__) && !defined(__ANDROID__)
/* A unique name per test process, unlinked on scope exit. */
struct ScopedRegion {
  ScopedRegion()
      : name(
            "/superdex_shared_reference_test_" + std::to_string(getpid()) + "_" +
            std::to_string(counter++)) {
    std::string error;
    region = SharedMemoryRegion::Open(name, SharedReferenceChannel::Bytes(), false, error);
    EXPECT_NE(region, nullptr) << error;
  }
  ~ScopedRegion() {
    SharedMemoryRegion::Unlink(name);
  }
  static inline int counter = 0;
  std::string name;
  std::unique_ptr<SharedMemoryRegion> region;
};

/* Runs child in a forked process (which maps name itself) and returns its exit status. */
template <typename Child>
int RunChild(Child child, int& pipeRead) {
  std::array<int, 2> fds{};
  EXPECT_EQ(pipe(fds.data()), 0);
  pid_t const pid = fork();
  if (pid < 0) {
    close(fds[0]);
    close(fds[1]);
    return -1;
  }
  if (pid == 0) {
    close(fds[0]);
    _exit(child(fds[1]));
  }
  close(fds[1]);
  pipeRead = fds[0];
  return pid;
}

int WaitChild(int pid) {
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

TEST(SharedMemoryRegionTest, OneWriterAtATime) {
  ScopedRegion shared;
  std::string error;
  auto writer = SharedMemoryRegion::Open(shared.name, SharedReferenceChannel::Bytes(), true, error);
  ASSERT_NE(writer, nullptr) << error;
  EXPECT_EQ(
      SharedMemoryRegion::Open(shared.name, SharedReferenceChannel::Bytes(), true, error), nullptr);
  EXPECT_NE(error.find("another writer"), std::string::npos);
  EXPECT_NE(
      SharedMemoryRegion::Open(shared.name, SharedReferenceChannel::Bytes(), false, error),
      nullptr);
  writer.reset();
  EXPECT_NE(
      SharedMemoryRegion::Open(shared.name, SharedReferenceChannel::Bytes(), true, error), nullptr);
}

TEST(SharedMemoryRegionTest, TheWriterReplacesAnObjectOfAnotherSize) {
  ScopedRegion shared;
  std::string error;
  EXPECT_EQ(SharedMemoryRegion::Open(shared.name, 4096, false, error), nullptr);
  auto writer = SharedMemoryRegion::Open(shared.name, 4096, true, error);
  ASSERT_NE(writer, nullptr) << error;
  EXPECT_EQ(writer->Size(), 4096U);
}

TEST(SharedMemoryRegionTest, AnObjectItsCreatorNeverSizedIsTheWritersToReplace) {
  std::string const name = "/superdex_shared_reference_test_unsized_" + std::to_string(getpid());
  int const fd = shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0660);
  ASSERT_GE(fd, 0);
  close(fd);
  std::string error;
  EXPECT_EQ(SharedMemoryRegion::Open(name, 4096, false, error), nullptr);
  EXPECT_NE(error.find("exists with 0 bytes"), std::string::npos);
  auto writer = SharedMemoryRegion::Open(name, 4096, true, error);
  EXPECT_NE(writer, nullptr) << error;
  SharedMemoryRegion::Unlink(name);
}

TEST(SharedReferenceStressTest, ProcessesNeverSeeATornSegment) {
  ScopedRegion shared;
  ASSERT_NE(shared.region, nullptr);
  auto channel = AttachOrFail(shared.region->Data());
  constexpr uint64_t kWrites = 200'000;
  std::string const name = shared.name;
  int pipeRead = -1;
  int const pid = RunChild(
      [&](int pipeWrite) {
        std::string error;
        auto region = SharedMemoryRegion::Open(name, SharedReferenceChannel::Bytes(), false, error);
        auto own = region == nullptr ? nullptr
                                     : SharedReferenceChannel::Attach(
                                           region->Data(), TwoArms(), false, 1'000'000'000, error);
        if (own == nullptr) {
          return 2;
        }
        StressResult result;
        SharedSegment read;
        while (result.lastId < kWrites) {
          ReadOnce(*own, read, result);
        }
        return write(pipeWrite, &result, sizeof(result)) == sizeof(result) ? 0 : 3;
      },
      pipeRead);
  ASSERT_GT(pid, 0) << "fork failed";
  for (uint64_t id = 1; id <= kWrites; ++id) {
    channel->PublishSegment(0, Pattern(id));
  }
  StressResult result;
  ASSERT_EQ(read(pipeRead, &result, sizeof(result)), static_cast<ssize_t>(sizeof(result)));
  close(pipeRead);
  ASSERT_EQ(WaitChild(pid), 0);
  EXPECT_GT(result.reads, 1000U);
  EXPECT_EQ(result.torn, 0U);
  EXPECT_EQ(result.backwards, 0U);
}

/* What the arm process reports after following the solver for a while. */
struct FollowResult {
  uint64_t ticks = 0;
  uint64_t adopted = 0;
  uint64_t refused = 0;
  uint64_t stoppingTicks = 0;
  double maxAccelerationStep = 0.0;
  double maxVelocityStep = 0.0;
  int64_t maxReadNs = 0;
};

TEST(SharedReferenceStressTest, ArmProcessFollowsASolverProcessInRealTime) {
  ScopedRegion shared;
  ASSERT_NE(shared.region, nullptr);
  auto channel = AttachOrFail(shared.region->Data());
  std::string const name = shared.name;
  constexpr int64_t kDurationNs = 1'000'000'000;
  constexpr int64_t kLead = 2'000'000;
  int64_t const begin = SharedReferenceNowNs() + 20'000'000;
  int pipeRead = -1;
  int const pid = RunChild(
      [&](int pipeWrite) {
        std::string error;
        auto region = SharedMemoryRegion::Open(name, SharedReferenceChannel::Bytes(), false, error);
        auto own = region == nullptr ? nullptr
                                     : SharedReferenceChannel::Attach(
                                           region->Data(), TwoArms(), false, 1'000'000'000, error);
        auto follower =
            own == nullptr ? nullptr : SharedReferenceFollower::Create(*own, {.arm = 1}, error);
        if (follower == nullptr ||
            follower->Reset(Limit(0.0), SharedReferenceNowNs()) != Status::Ok) {
          return 2;
        }
        FollowResult result;
        JointReference reference = MakeReference();
        JointReference previous = MakeReference();
        int64_t previousNs = SharedReferenceNowNs();
        for (int64_t tick = begin; tick < begin + kDurationNs + 3 * kPeriodNs; tick += kTickNs) {
          // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_until): paces the arm's 1 kHz loop
          std::this_thread::sleep_until(
              std::chrono::steady_clock::time_point(std::chrono::nanoseconds(tick)));
          int64_t const now = SharedReferenceNowNs();
          if (follower->Update(now, Limit(0.0), Limit(0.0), reference) != Status::Ok) {
            return 3;
          }
          result.maxReadNs = std::max(result.maxReadNs, SharedReferenceNowNs() - now);
          double const dt = static_cast<double>(now - previousNs) * 1e-9;
          // Continuous with bounded jerk: the steps are those of the limits over the tick.
          result.maxAccelerationStep = std::max(
              result.maxAccelerationStep,
              (reference.acceleration - previous.acceleration).cwiseAbs().maxCoeff() /
                  std::max(kMaxJerk * dt, 1e-9));
          result.maxVelocityStep = std::max(
              result.maxVelocityStep,
              (reference.velocity - previous.velocity).cwiseAbs().maxCoeff() /
                  std::max(kMaxAcceleration * dt, 1e-9));
          previous = reference;
          previousNs = now;
          ++result.ticks;
        }
        result.adopted = follower->Diagnostics().adopted;
        result.refused = follower->Diagnostics().refused;
        result.stoppingTicks = follower->Diagnostics().stoppingTicks;
        return write(pipeWrite, &result, sizeof(result)) == sizeof(result) ? 0 : 4;
      },
      pipeRead);
  ASSERT_GT(pid, 0) << "fork failed";

  std::string error;
  auto publisher = SharedReferencePublisher::Create(*channel, {}, error);
  ASSERT_NE(publisher, nullptr) << error;
  publisher->BeginSession(SharedReferenceNowNs());
  ChainSolver solver{8};
  Eigen::VectorXd q = Limit(0.0);
  Eigen::VectorXd v = Limit(0.0);
  Eigen::VectorXd a = Limit(0.0);
  for (int64_t start = begin + kPeriodNs; start < begin + kDurationNs; start += kPeriodNs) {
    // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_until): paces the solver
    std::this_thread::sleep_until(
        std::chrono::steady_clock::time_point(std::chrono::nanoseconds(start - kLead)));
    SharedArmState state;
    SharedArmLink const link = publisher->Predict(1, start, SharedReferenceNowNs(), q, v, a, state);
    if (link == SharedArmLink::Lost || link == SharedArmLink::Wait) {
      continue;
    }
    if (link == SharedArmLink::Resync) {
      solver.Restart(q, v, a);
    }
    SharedSegment segment = solver.Next(start);
    publisher->Stage(1, segment, SharedReferenceNowNs());
    publisher->Commit();
  }
  FollowResult result;
  ASSERT_EQ(read(pipeRead, &result, sizeof(result)), static_cast<ssize_t>(sizeof(result)));
  close(pipeRead);
  ASSERT_EQ(WaitChild(pid), 0);
  SharedReferencePublisherDiagnostics const& diagnostics = publisher->Diagnostics();
  // How many solves make their deadline depends on the host's scheduling; whatever happened, the
  // arm followed the solver and its reference moved within the jerk and acceleration limits.
  EXPECT_GT(result.adopted, 0U);
  EXPECT_LE(result.adopted + result.refused, diagnostics.published);
  EXPECT_LE(result.maxAccelerationStep, 1.0 + 1e-6);
  EXPECT_LE(result.maxVelocityStep, 1.0 + 1e-6);
  std::printf(
      "arm process: %llu ticks, %llu adopted, %llu refused, %llu stopping ticks, max update %lld "
      "ns; solver: %llu published, %llu deadline misses, %llu resyncs\n",
      static_cast<unsigned long long>(result.ticks),
      static_cast<unsigned long long>(result.adopted),
      static_cast<unsigned long long>(result.refused),
      static_cast<unsigned long long>(result.stoppingTicks),
      static_cast<long long>(result.maxReadNs),
      static_cast<unsigned long long>(diagnostics.published),
      static_cast<unsigned long long>(diagnostics.deadlineMisses),
      static_cast<unsigned long long>(diagnostics.resyncs));
}
#endif

} // namespace
} // namespace superdex::control
