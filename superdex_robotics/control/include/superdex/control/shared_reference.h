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

#pragma once

#include <superdex/control/reference.h>
#include <superdex/control/status.h>

#include <Eigen/Core>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace superdex::control {

/* @brief The joint references of one solver, handed to the control loops of several arms that may
 * run in other processes: the solver publishes, per arm, a short piecewise constant-jerk segment
 * (the solved cubic, then a stop to rest within the jerk and acceleration limits, then a hold), and
 * each arm samples the newest one at its own tick time. Each arm publishes its measured state and
 * the reference it tracks back to the solver.
 *
 * Times are CLOCK_MONOTONIC (std::chrono::steady_clock on Linux) nanoseconds, shared by every
 * process on the host. */
inline constexpr int32_t kSharedReferenceMaxArms = 4;
inline constexpr int32_t kSharedReferenceMaxJoints = 8;
/* The solved piece, at most 4 stop pieces per joint, and the hold. */
inline constexpr int32_t kSharedReferenceMaxKnots = 2 + 4 * kSharedReferenceMaxJoints;

using SharedJointArray = std::array<double, kSharedReferenceMaxJoints>;

/* @brief Now on CLOCK_MONOTONIC [ns] (steady_clock). */
[[nodiscard]] int64_t SharedReferenceNowNs();

/* @brief One constant-jerk piece, from offset [s] after the segment's start to the next knot's (the
 * last knot holds forever). */
struct SharedKnot {
  double offset = 0.0;
  SharedJointArray position{};
  SharedJointArray velocity{};
  SharedJointArray acceleration{};
  SharedJointArray jerk{};
};

/* @brief One arm's reference from one solve. Knot 0 is the solved cubic, starting at startNs;
 * later knots stop every joint; the last holds with zero velocity, acceleration and jerk. */
struct SharedSegment {
  /* The solver run that published it (SharedReferenceChannel::Session); a restarted solver has a
   * new one. */
  uint64_t session = 0;
  /* Increases with every solve of a session; 0 is no segment. */
  uint64_t id = 0;
  int64_t startNs = 0;
  /* End of the solved piece, after which the stop begins. */
  int64_t solvedEndNs = 0;
  int64_t publishNs = 0;
  int32_t joints = 0;
  int32_t knotCount = 0;
  std::array<SharedKnot, kSharedReferenceMaxKnots> knots{};
};

/* @brief What an arm publishes every tick. */
struct SharedArmState {
  int64_t tickNs = 0;
  int32_t joints = 0;
  /* SharedReferenceFollower::Mode. */
  int32_t mode = 0;
  /* The segment the arm tracks (session and id), and how many it refused. */
  uint64_t session = 0;
  uint64_t segmentId = 0;
  uint64_t refused = 0;
  SharedJointArray position{};
  SharedJointArray velocity{};
  SharedJointArray referencePosition{};
  SharedJointArray referenceVelocity{};
  SharedJointArray referenceAcceleration{};
};

/* @brief The reference at nowNs (before startNs: the start state). Writes the first joints entries
 * of position, velocity and acceleration. */
void SampleSharedSegment(
    SharedSegment const& segment,
    int64_t nowNs,
    Eigen::Ref<Eigen::VectorXd> position,
    Eigen::Ref<Eigen::VectorXd> velocity,
    Eigen::Ref<Eigen::VectorXd> acceleration);

/* @brief segment = the cubic (position, velocity, acceleration, jerk at startNs) over periodNs,
 * then every joint's time-optimal stop to rest within maxAcceleration and maxJerk (a ramp of the
 * acceleration to a peak, a hold, and a ramp back to zero, landing at zero velocity), then a hold.
 * Sets every field but session, id and publishNs, which are the caller's. Returns InvalidConfig
 * when the sizes or limits do not fit (joints in 1..kSharedReferenceMaxJoints, positive finite
 * limits) and InvalidState when a value is not finite; out is then unchanged. */
[[nodiscard]] Status BuildSharedSegment(
    Eigen::Ref<Eigen::VectorXd const> position,
    Eigen::Ref<Eigen::VectorXd const> velocity,
    Eigen::Ref<Eigen::VectorXd const> acceleration,
    Eigen::Ref<Eigen::VectorXd const> jerk,
    int64_t startNs,
    int64_t periodNs,
    Eigen::Ref<Eigen::VectorXd const> maxAcceleration,
    Eigen::Ref<Eigen::VectorXd const> maxJerk,
    SharedSegment& out);

/* @brief The shape of a channel; every party must agree on it. */
struct SharedReferenceLayout {
  int32_t arms = 0;
  std::array<int32_t, kSharedReferenceMaxArms> joints{};
  int64_t periodNs = 0;
  /* Per arm, the SharedArmId of its joints, or 0 for an arm this party does not know. */
  std::array<uint64_t, kSharedReferenceMaxArms> armIds{};
};

/* @brief A nonzero hash of an arm's joint names, in order: two parties name the same arm only when
 * they agree on it. */
[[nodiscard]] uint64_t SharedArmId(std::vector<std::string> const& jointNames);

/* @brief The handoff between one solver and its arms in one block of memory (shared memory, or any
 * buffer for threads of one process). Fixed size, no pointers, no allocation.
 *
 * Per arm, two rings of slots, each with a single writer: the segment ring (the solver writes, the
 * arm reads) and the state ring (the arm writes, the solver reads). A slot is a sequence lock: the
 * writer makes its sequence odd, writes, makes it even, then publishes the slot. The segment rings
 * are published together: a solve writes every arm's next slot, then one store of the commit count
 * makes them all visible, so arms see a solve whole or not at all. A read copies the newest slot
 * and retries (at most kReadAttempts times) when the writer touched it meanwhile, which with three
 * or more slots needs the reader to stall for two writes. Reads never block or write a ring they
 * read, and any number of readers may read. Wait-free on the writer, bounded on the reader. */
class SharedReferenceChannel {
 public:
  static constexpr int32_t kReadAttempts = 4;
  /* Segments per arm's ring: a reader can still read each of the last this many. */
  static constexpr int32_t kSegmentSlots = 3;

  /* @brief Bytes of the block. */
  [[nodiscard]] static size_t Bytes();

  /* @brief Formats memory (Bytes() of it, 64-byte aligned, zero-filled or formatted before), or
   * joins a block another party formats concurrently or formatted with the same layout, and claims
   * each arm whose armId the layout gives. Returns null and sets error when memory holds a
   * different layout, when an arm is claimed by other joints, or when a formatter did not finish
   * within timeoutNs (the owner then formats it). A claim by other joints is replaced when neither
   * that arm nor (unless this party is the owner) the solver was heard from within timeoutNs: a
   * stale block's. The owner, the one solver (SharedMemoryRegion's writer), also reformats a block
   * of another format or layout unless an arm was heard from within timeoutNs. Not real-time: call
   * at configuration. */
  [[nodiscard]] static std::unique_ptr<SharedReferenceChannel> Attach(
      void* memory,
      SharedReferenceLayout const& layout,
      bool owner,
      int64_t timeoutNs,
      std::string& error);

  [[nodiscard]] SharedReferenceLayout const& Layout() const {
    return _layout;
  }

  /* @brief Solver: starts a new session (the previous one's segments are no longer adopted as its
   * own) and returns it. */
  uint64_t BeginSession(int64_t nowNs);
  [[nodiscard]] uint64_t Session() const;
  /* @brief Solver: the time of its last solve, for staleness checks. */
  void Heartbeat(int64_t nowNs);
  [[nodiscard]] int64_t HeartbeatNs() const;

  /* @brief Solver, one thread: writes segment for arm into the next commit, unseen until
   * CommitSegments. Wait-free. */
  void StageSegment(int32_t arm, SharedSegment const& segment);
  /* @brief Solver: makes the segments staged since the last commit visible, all with one store; the
   * arms not staged get none in this commit. Wait-free. */
  void CommitSegments();
  /* @brief Solver: forgets the staged segments; the next commit gives their arms none unless staged
   * again. */
  void DropStaged();
  /* @brief Solver: segment for arm alone, staged and committed. */
  void PublishSegment(int32_t arm, SharedSegment const& segment);
  /* @brief Arm: the number of commits so far; changes when a new one is made. */
  [[nodiscard]] uint64_t SegmentsPublished() const;
  /* @brief Arm: copies arm's segment of the newest commit (its knots up to knotCount); id 0 when
   * that commit has none for arm. False when nothing was committed or every attempt was
   * overwritten. */
  [[nodiscard]] bool ReadSegment(int32_t arm, SharedSegment& out) const;
  /* @brief Arm: as above, of the number-th commit (1 for the first). False when it is not made yet,
   * was overwritten (more than kSegmentSlots ago), or every attempt was. */
  [[nodiscard]] bool ReadSegment(int32_t arm, uint64_t number, SharedSegment& out) const;

  /* @brief Arm, from its control thread only: publishes its state. Wait-free. */
  void PublishArmState(int32_t arm, SharedArmState const& state);
  /* @brief Solver: the newest state of arm; false when none or every attempt was overwritten. */
  [[nodiscard]] bool ReadArmState(int32_t arm, SharedArmState& out) const;

  ~SharedReferenceChannel() = default;
  SharedReferenceChannel(SharedReferenceChannel const&) = delete;
  SharedReferenceChannel& operator=(SharedReferenceChannel const&) = delete;
  SharedReferenceChannel(SharedReferenceChannel&&) = delete;
  SharedReferenceChannel& operator=(SharedReferenceChannel&&) = delete;

 private:
  struct Block;
  SharedReferenceChannel(Block* block, SharedReferenceLayout layout);

  Block* _block;
  SharedReferenceLayout _layout;
  std::array<bool, kSharedReferenceMaxArms> _staged{};
};

struct SharedReferenceFollowerConfig {
  int32_t arm = 0;
  /* A new segment is adopted only when, at the switch, its reference matches the one tracked within
   * these [rad], [rad/s], [rad/s^2], and each of its knots continues the one before within them:
   * the reference stays continuous whatever is published. */
  double positionTolerance = 1e-6;
  double velocityTolerance = 1e-4;
  double accelerationTolerance = 1e-2;
  /* A segment starting further than this after the tick it is read at is refused [ns]. */
  int64_t maxLeadNs = 1'000'000'000;
};

struct SharedReferenceFollowerDiagnostics {
  uint64_t adopted = 0;
  /* Refused: discontinuous at the switch or between knots, wrong shape, not finite, too far ahead,
   * from another session than the channel's, or older than the one tracked. */
  uint64_t refused = 0;
  /* Of those, the ones refused for a discontinuity at the switch; the last one's switch time,
   * segment start and publication [ns], and its largest position, velocity and acceleration
   * mismatch. */
  uint64_t discontinuities = 0;
  int64_t lastDiscontinuitySwitchNs = 0;
  int64_t lastDiscontinuityStartNs = 0;
  int64_t lastDiscontinuityPublishNs = 0;
  std::array<double, 3> lastDiscontinuity{};
  /* Copies abandoned because the solver overwrote every attempt. */
  uint64_t readFailures = 0;
  /* Ticks sampled past the solved piece (stopping), and in the final hold. */
  uint64_t stoppingTicks = 0;
  uint64_t holdingTicks = 0;
};

/* @brief An arm's side of a SharedReferenceChannel, for its control thread: every tick it adopts
 * the newest segment of the channel's session once its start time has come (if continuous),
 * samples the tracked segment at
 * the tick time, and publishes the arm's state. Without a segment, after a stop, or when the solver
 * dies, it holds the last position with zero velocity. Real-time safe and allocation-free after
 * Create. */
class SharedReferenceFollower {
 public:
  enum class Mode : int32_t {
    /* Not reset yet. */
    Idle = 0,
    /* In a segment's solved piece. */
    Tracking = 1,
    /* In a segment's stop. */
    Stopping = 2,
    /* In a hold: a segment's last knot, or the reset position. */
    Holding = 3,
  };

  /* @brief channel must outlive the follower. Returns null and sets error unless config.arm is one
   * of channel's arms. */
  [[nodiscard]] static std::unique_ptr<SharedReferenceFollower> Create(
      SharedReferenceChannel& channel,
      SharedReferenceFollowerConfig const& config,
      std::string& error);
  ~SharedReferenceFollower();
  SharedReferenceFollower(SharedReferenceFollower const&) = delete;
  SharedReferenceFollower& operator=(SharedReferenceFollower const&) = delete;
  SharedReferenceFollower(SharedReferenceFollower&&) = delete;
  SharedReferenceFollower& operator=(SharedReferenceFollower&&) = delete;

  /* @brief Holds position (the arm's joint count) from nowNs, forgetting the tracked segment; only
   * segments published after the reset are considered, and adopted when continuous with the hold.
   */
  [[nodiscard]] Status Reset(Eigen::Ref<Eigen::VectorXd const> position, int64_t nowNs);

  /* @brief Every tick, nowNs nondecreasing: the reference at nowNs (out's vectors sized to the
   * arm's joints), then the arm's state (measured position and velocity) is published. Returns
   * InvalidState, leaving out untouched, when not reset or a size does not fit. */
  [[nodiscard]] Status Update(
      int64_t nowNs,
      Eigen::Ref<Eigen::VectorXd const> measuredPosition,
      Eigen::Ref<Eigen::VectorXd const> measuredVelocity,
      JointReference& out);

  [[nodiscard]] Mode CurrentMode() const;
  [[nodiscard]] SharedSegment const& Tracked() const;
  [[nodiscard]] SharedReferenceFollowerDiagnostics const& Diagnostics() const;

 private:
  struct Impl;
  explicit SharedReferenceFollower(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> _impl;
};

struct SharedReferencePublisherConfig {
  /* A solve is committed only this long [ns] or more before its start, so that an arm whose tick
   * reads the clock at or after the start finds it. */
  int64_t deadlineMarginNs = 200'000;
  /* An arm whose last state is older than this [ns] is lost. */
  int64_t armStaleNs = 20'000'000;
  /* The time of the deadline check; tests substitute their own. */
  int64_t (*clock)() = &SharedReferenceNowNs;
};

/* @brief How an arm's reference continues at the start of the next segment (Predict). */
enum class SharedArmLink : uint8_t {
  /* It follows the last segment published, which ends exactly there: the solver's own command
   * state is its state. */
  Chained,
  /* It follows a segment published for it (into that segment's stop, after a missed deadline or a
   * refusal) or holds: the solver must restart from the predicted state. */
  Resync,
  /* It moves along a segment the solver does not know (an earlier solver's stop); publish nothing
   * until it holds. */
  Wait,
  /* No recent state: the arm is not running a follower. */
  Lost,
};

struct SharedReferencePublisherDiagnostics {
  /* Segments published. */
  uint64_t published = 0;
  /* Solves not committed because their start was too close (the solve was late). */
  uint64_t deadlineMisses = 0;
  uint64_t resyncs = 0;
};

/* @brief The solver's side of a SharedReferenceChannel: per arm, it predicts the reference the arm
 * will be at when the next segment starts (from the segments it published and the arm's reported
 * state), and commits each solve's segments together with their deadline checked. A missed
 * deadline, a refused segment or a restarted arm becomes a Resync from the state the arm will
 * really be at, so the next segment continues it. After a solver restart an arm still moving along
 * the earlier solver's segment is Wait until it holds, then Resync from its hold. Real-time safe
 * and allocation-free after Create; one thread. */
class SharedReferencePublisher {
 public:
  [[nodiscard]] static std::unique_ptr<SharedReferencePublisher> Create(
      SharedReferenceChannel& channel,
      SharedReferencePublisherConfig const& config,
      std::string& error);
  ~SharedReferencePublisher();
  SharedReferencePublisher(SharedReferencePublisher const&) = delete;
  SharedReferencePublisher& operator=(SharedReferencePublisher const&) = delete;
  SharedReferencePublisher(SharedReferencePublisher&&) = delete;
  SharedReferencePublisher& operator=(SharedReferencePublisher&&) = delete;

  /* @brief Starts a new session on the channel and forgets what was published. */
  uint64_t BeginSession(int64_t nowNs);

  /* @brief The link of arm at startNs and, unless Wait or Lost, its reference there (vectors sized
   * to its joints); state is the arm's newest report. Records what the next Publish for arm
   * continues. */
  [[nodiscard]] SharedArmLink Predict(
      int32_t arm,
      int64_t startNs,
      int64_t nowNs,
      Eigen::Ref<Eigen::VectorXd> position,
      Eigen::Ref<Eigen::VectorXd> velocity,
      Eigen::Ref<Eigen::VectorXd> acceleration,
      SharedArmState& state);

  /* @brief Stages segment for arm (setting its session, id and publishNs) into the next Commit. */
  void Stage(int32_t arm, SharedSegment& segment, int64_t nowNs);
  /* @brief Publishes every staged segment at once unless the clock is within the deadline margin
   * of their start; false (a missed deadline, none published) then. */
  bool Commit();

  [[nodiscard]] SharedReferencePublisherDiagnostics const& Diagnostics() const;

 private:
  struct Impl;
  explicit SharedReferencePublisher(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::control
