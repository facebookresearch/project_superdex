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
#include <superdex/control/trajectory_id.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>
#include <type_traits>
#include <utility>

namespace superdex::control {
namespace {

static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t));
static_assert(std::is_trivially_copyable_v<SharedSegment>);
static_assert(std::is_trivially_copyable_v<SharedArmState>);
static_assert(sizeof(SharedSegment) % sizeof(uint64_t) == 0);
static_assert(sizeof(SharedKnot) % sizeof(uint64_t) == 0);
static_assert(offsetof(SharedSegment, knots) % sizeof(uint64_t) == 0);
static_assert(sizeof(SharedArmState) % sizeof(uint64_t) == 0);

constexpr uint64_t kMagic = 0x314B494853584453ULL; // "SDXSHIK1"
/* Bumped whenever Block or a payload changes shape. */
constexpr uint32_t kLayoutVersion = 4;
constexpr uint32_t kBlank = 0;
constexpr uint32_t kFormatting = 1;
constexpr uint32_t kReady = 2;
constexpr int32_t kStateSlots = 4;
constexpr size_t kWord = sizeof(uint64_t);
constexpr size_t kSegmentHeaderWords = offsetof(SharedSegment, knots) / kWord;
constexpr size_t kKnotWords = sizeof(SharedKnot) / kWord;
constexpr size_t kSegmentWords = sizeof(SharedSegment) / kWord;
constexpr size_t kStateWords = sizeof(SharedArmState) / kWord;
/* Rest: no stop pieces below these [rad/s], [rad/s^2]. */
constexpr double kRestVelocity = 1e-12;
constexpr double kRestAcceleration = 1e-9;
/* Stop breakpoints closer than this [s] are merged. */
constexpr double kMergeTime = 1e-12;

template <size_t Words>
struct alignas(64) Slot {
  std::atomic<uint64_t> sequence;
  /* Which write of the ring (1 for the first) the slot holds, written under the sequence. */
  std::atomic<uint64_t> number;
  std::array<std::atomic<uint64_t>, Words> words;
};

template <size_t Words, int32_t Count>
using Slots = std::array<Slot<Words>, static_cast<size_t>(Count)>;

template <size_t Words, int32_t Count>
struct alignas(64) Ring {
  alignas(64) std::atomic<uint64_t> published;
  Slots<Words, Count> slots;
};

/* Writes write number of a ring into its slot; the single writer, wait-free. A sequence left odd
 * by a writer that died mid-write is stepped past. */
template <size_t Words, size_t Count>
void WriteSlot(
    std::array<Slot<Words>, Count>& slots,
    uint64_t number,
    void const* source,
    size_t words) {
  Slot<Words>& slot = slots[(number - 1) % Count];
  uint64_t const begin = (slot.sequence.load(std::memory_order_relaxed) + 1) | 1U;
  slot.sequence.store(begin, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  slot.number.store(number, std::memory_order_relaxed);
  auto const* bytes = static_cast<unsigned char const*>(source);
  for (size_t index = 0; index < words; ++index) {
    uint64_t word = 0;
    std::copy_n(bytes + index * kWord, kWord, reinterpret_cast<unsigned char*>(&word));
    slot.words[index].store(word, std::memory_order_relaxed);
  }
  slot.sequence.store(begin + 1, std::memory_order_release);
}

template <size_t Words, int32_t Count>
void WriteRing(Ring<Words, Count>& ring, void const* source, size_t words) {
  uint64_t const number = ring.published.load(std::memory_order_relaxed) + 1;
  WriteSlot(ring.slots, number, source, words);
  ring.published.store(number, std::memory_order_release);
}

template <size_t Words, size_t Count>
void ClearSlots(std::array<Slot<Words>, Count>& slots) {
  for (Slot<Words>& slot : slots) {
    slot.sequence.store(0, std::memory_order_relaxed);
    slot.number.store(0, std::memory_order_relaxed);
  }
}

/* Copies words [first, last) of slot into destination. */
template <size_t Words>
void CopyWords(Slot<Words> const& slot, void* destination, size_t first, size_t last) {
  auto* bytes = static_cast<unsigned char*>(destination);
  for (size_t index = first; index < last; ++index) {
    uint64_t const word = slot.words[index].load(std::memory_order_relaxed);
    std::copy_n(reinterpret_cast<unsigned char const*>(&word), kWord, bytes + index * kWord);
  }
}

/* Copies write number of slots, of which published are published, (the newest when 0) into
 * destination: header words, then the further words extraWords(destination) asks for once the
 * header is in, retrying when the writer touched the slot meanwhile. The slot after the newest's is
 * the writer's next (staged or being written), so the last Count - 1 writes are readable. False
 * when that write is not published yet or was overwritten. */
template <size_t Words, size_t Count, typename ExtraWords>
bool ReadSlots(
    std::atomic<uint64_t> const& publishedCount,
    std::array<Slot<Words>, Count> const& slots,
    uint64_t number,
    void* destination,
    size_t headerWords,
    ExtraWords extraWords) {
  for (int32_t attempt = 0; attempt < SharedReferenceChannel::kReadAttempts; ++attempt) {
    uint64_t const published = publishedCount.load(std::memory_order_acquire);
    uint64_t const wanted = number == 0 ? published : number;
    if (wanted == 0 || wanted > published ||
        published - wanted >= static_cast<uint64_t>(Count) - 1) {
      return false;
    }
    Slot<Words> const& slot = slots[(wanted - 1) % Count];
    uint64_t const before = slot.sequence.load(std::memory_order_acquire);
    if ((before & 1U) != 0) {
      continue;
    }
    if (slot.number.load(std::memory_order_relaxed) != wanted) {
      if (number != 0) {
        return false;
      }
      continue;
    }
    CopyWords(slot, destination, 0, headerWords);
    size_t const extra = std::min(extraWords(destination), Words - headerWords);
    CopyWords(slot, destination, headerWords, headerWords + extra);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (slot.sequence.load(std::memory_order_relaxed) == before) {
      return true;
    }
  }
  return false;
}

double Cubic(double p, double v, double a, double j, double t) {
  return p + t * (v + t * (a / 2.0 + t * j / 6.0));
}

/* One joint's constant-jerk piece of a stop. */
struct StopPiece {
  double duration = 0.0;
  double jerk = 0.0;
};

struct StopPieces {
  std::array<StopPiece, 4> pieces{};
  int32_t count = 0;
  void Push(double duration, double jerk) {
    if (duration > 0.0 && count < static_cast<int32_t>(pieces.size())) {
      pieces[static_cast<size_t>(count++)] = {.duration = duration, .jerk = jerk};
    }
  }
};

/* The time-optimal stop from (velocity, acceleration) to rest with |j| <= maxJerk and |a| <=
 * maxAcceleration: the acceleration ramps to -peak (against the motion), holds, and ramps back to
 * zero as the velocity reaches zero. When even ramping straight back to zero overshoots zero
 * velocity, it does that and stops the overshoot. */
void AppendStop(
    double velocity,
    double acceleration,
    double maxAcceleration,
    double maxJerk,
    StopPieces& out) {
  if (std::abs(velocity) <= kRestVelocity && std::abs(acceleration) <= kRestAcceleration) {
    return;
  }
  double const side = std::abs(velocity) > kRestVelocity ? std::copysign(1.0, velocity)
                                                         : std::copysign(1.0, acceleration);
  double const v0 = side * velocity;
  double const a0 = side * acceleration;
  double const jerk = maxJerk;
  if (a0 < 0.0 && v0 < a0 * a0 / (2.0 * jerk)) {
    double const ramp = -a0 / jerk;
    out.Push(ramp, side * jerk);
    AppendStop(side * (v0 - a0 * a0 / (2.0 * jerk)), 0.0, maxAcceleration, maxJerk, out);
    return;
  }
  double peak = std::sqrt(jerk * std::max(v0, 0.0) + a0 * a0 / 2.0);
  double hold = 0.0;
  if (peak > maxAcceleration) {
    peak = maxAcceleration;
    // The first ramp, from a0 to -peak, may ease an acceleration beyond the limit back to it.
    double const rampVelocity = (a0 - peak) * std::abs(a0 + peak) / (2.0 * jerk);
    hold = std::max((v0 + rampVelocity - peak * peak / (2.0 * jerk)) / peak, 0.0);
  }
  out.Push(std::abs(a0 + peak) / jerk, a0 + peak >= 0.0 ? -side * jerk : side * jerk);
  out.Push(hold, 0.0);
  out.Push(peak / jerk, side * jerk);
}

bool AllFinite(SharedJointArray const& values, int32_t joints) {
  return std::all_of(
      values.begin(), values.begin() + joints, [](double value) { return std::isfinite(value); });
}

/* The segment's shape and values can be sampled: joints of the arm, finite knots in order from
 * offset 0, the second at the end of the solved piece, each continuing the one before within the
 * tolerances, the last a hold. */
bool WellFormed(
    SharedSegment const& segment,
    int32_t joints,
    SharedReferenceFollowerConfig const& tolerance) {
  if (segment.joints != joints || segment.knotCount < 1 ||
      segment.knotCount > kSharedReferenceMaxKnots || segment.solvedEndNs < segment.startNs ||
      segment.knots[0].offset != 0.0) {
    return false;
  }
  if (segment.knotCount > 1 &&
      std::abs(
          segment.knots[1].offset -
          static_cast<double>(segment.solvedEndNs - segment.startNs) * 1e-9) > 1e-9) {
    return false;
  }
  for (int32_t index = 0; index < segment.knotCount; ++index) {
    SharedKnot const& knot = segment.knots[static_cast<size_t>(index)];
    if (!std::isfinite(knot.offset) || !AllFinite(knot.position, joints) ||
        !AllFinite(knot.velocity, joints) || !AllFinite(knot.acceleration, joints) ||
        !AllFinite(knot.jerk, joints)) {
      return false;
    }
    if (index == 0) {
      continue;
    }
    SharedKnot const& previous = segment.knots[static_cast<size_t>(index - 1)];
    double const t = knot.offset - previous.offset;
    if (t < 0.0) {
      return false;
    }
    for (int32_t joint = 0; joint < joints; ++joint) {
      auto const j = static_cast<size_t>(joint);
      double const p = previous.position[j];
      double const v = previous.velocity[j];
      double const a = previous.acceleration[j];
      double const jerk = previous.jerk[j];
      if (std::abs(Cubic(p, v, a, jerk, t) - knot.position[j]) > tolerance.positionTolerance ||
          std::abs(v + t * (a + t * jerk / 2.0) - knot.velocity[j]) > tolerance.velocityTolerance ||
          std::abs(a + t * jerk - knot.acceleration[j]) > tolerance.accelerationTolerance) {
        return false;
      }
    }
  }
  SharedKnot const& last = segment.knots[static_cast<size_t>(segment.knotCount - 1)];
  for (int32_t joint = 0; joint < joints; ++joint) {
    auto const j = static_cast<size_t>(joint);
    if (last.velocity[j] != 0.0 || last.acceleration[j] != 0.0 || last.jerk[j] != 0.0) {
      return false;
    }
  }
  return true;
}

} // namespace

uint64_t SharedArmId(std::vector<std::string> const& jointNames) {
  // FNV-1a over the names, each ended by a zero byte.
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (std::string const& name : jointNames) {
    for (char const character : name) {
      hash = (hash ^ static_cast<unsigned char>(character)) * 0x100000001b3ULL;
    }
    hash *= 0x100000001b3ULL;
  }
  return hash == 0 ? 1 : hash;
}

int64_t SharedReferenceNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void SampleSharedSegment(
    SharedSegment const& segment,
    int64_t nowNs,
    Eigen::Ref<Eigen::VectorXd> position,
    Eigen::Ref<Eigen::VectorXd> velocity,
    Eigen::Ref<Eigen::VectorXd> acceleration) {
  double const tau = static_cast<double>(std::max<int64_t>(nowNs - segment.startNs, 0)) * 1e-9;
  int32_t index = std::max(segment.knotCount - 1, 0);
  while (index > 0 && segment.knots[static_cast<size_t>(index)].offset > tau) {
    --index;
  }
  SharedKnot const& knot = segment.knots[static_cast<size_t>(index)];
  double const t = tau - knot.offset;
  for (int32_t joint = 0; joint < segment.joints; ++joint) {
    auto const j = static_cast<size_t>(joint);
    double const p = knot.position[j];
    double const v = knot.velocity[j];
    double const a = knot.acceleration[j];
    double const jerk = knot.jerk[j];
    position[joint] = Cubic(p, v, a, jerk, t);
    velocity[joint] = v + t * (a + t * jerk / 2.0);
    acceleration[joint] = a + t * jerk;
  }
}

Status BuildSharedSegment(
    Eigen::Ref<Eigen::VectorXd const> position,
    Eigen::Ref<Eigen::VectorXd const> velocity,
    Eigen::Ref<Eigen::VectorXd const> acceleration,
    Eigen::Ref<Eigen::VectorXd const> jerk,
    int64_t startNs,
    int64_t periodNs,
    Eigen::Ref<Eigen::VectorXd const> maxAcceleration,
    Eigen::Ref<Eigen::VectorXd const> maxJerk,
    SharedSegment& out) {
  Eigen::Index const joints = position.size();
  if (joints < 1 || joints > kSharedReferenceMaxJoints || velocity.size() != joints ||
      acceleration.size() != joints || jerk.size() != joints || maxAcceleration.size() != joints ||
      maxJerk.size() != joints || periodNs <= 0 || !maxAcceleration.allFinite() ||
      !maxJerk.allFinite() || (maxAcceleration.array() <= 0.0).any() ||
      (maxJerk.array() <= 0.0).any()) {
    return Status::InvalidConfig;
  }
  if (!position.allFinite() || !velocity.allFinite() || !acceleration.allFinite() ||
      !jerk.allFinite()) {
    return Status::InvalidState;
  }
  double const period = static_cast<double>(periodNs) * 1e-9;
  std::array<StopPieces, kSharedReferenceMaxJoints> stops{};
  SharedKnot solved;
  SharedKnot end;
  for (Eigen::Index joint = 0; joint < joints; ++joint) {
    auto const j = static_cast<size_t>(joint);
    solved.position[j] = position[joint];
    solved.velocity[j] = velocity[joint];
    solved.acceleration[j] = acceleration[joint];
    solved.jerk[j] = jerk[joint];
    end.position[j] =
        Cubic(position[joint], velocity[joint], acceleration[joint], jerk[joint], period);
    end.velocity[j] = velocity[joint] + period * (acceleration[joint] + period * jerk[joint] / 2.0);
    end.acceleration[j] = acceleration[joint] + period * jerk[joint];
    AppendStop(
        end.velocity[j], end.acceleration[j], maxAcceleration[joint], maxJerk[joint], stops[j]);
  }

  // Every joint's stop breakpoints on one timeline (relative to the end of the solved piece).
  std::array<double, 1 + 4 * kSharedReferenceMaxJoints> times{};
  size_t timeCount = 1;
  for (Eigen::Index joint = 0; joint < joints; ++joint) {
    StopPieces const& stop = stops[static_cast<size_t>(joint)];
    double elapsed = 0.0;
    for (int32_t piece = 0; piece < stop.count; ++piece) {
      elapsed += stop.pieces[static_cast<size_t>(piece)].duration;
      times[timeCount++] = elapsed;
    }
  }
  std::sort(times.begin(), times.begin() + static_cast<std::ptrdiff_t>(timeCount));
  size_t unique = 1;
  for (size_t index = 1; index < timeCount; ++index) {
    if (times[index] - times[unique - 1] > kMergeTime) {
      times[unique++] = times[index];
    }
  }

  SharedSegment& segment = out;
  segment.startNs = startNs;
  segment.solvedEndNs = startNs + periodNs;
  segment.joints = static_cast<int32_t>(joints);
  segment.knots[0] = solved;
  segment.knotCount = static_cast<int32_t>(1 + unique);
  SharedKnot state = end;
  for (size_t index = 0; index < unique; ++index) {
    double const begin = times[index];
    bool const last = index + 1 == unique;
    double const duration = last ? 0.0 : times[index + 1] - begin;
    double const middle = begin + duration / 2.0;
    SharedKnot& knot = segment.knots[index + 1];
    knot = state;
    knot.offset = period + begin;
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      auto const j = static_cast<size_t>(joint);
      StopPieces const& stop = stops[j];
      double pieceEnd = 0.0;
      double pieceJerk = 0.0;
      for (int32_t piece = 0; piece < stop.count && !last; ++piece) {
        pieceEnd += stop.pieces[static_cast<size_t>(piece)].duration;
        if (middle < pieceEnd) {
          pieceJerk = stop.pieces[static_cast<size_t>(piece)].jerk;
          break;
        }
      }
      knot.jerk[j] = pieceJerk;
      if (last) {
        knot.velocity[j] = 0.0;
        knot.acceleration[j] = 0.0;
      }
      state.position[j] =
          Cubic(knot.position[j], knot.velocity[j], knot.acceleration[j], pieceJerk, duration);
      state.velocity[j] =
          knot.velocity[j] + duration * (knot.acceleration[j] + duration * pieceJerk / 2.0);
      state.acceleration[j] = knot.acceleration[j] + duration * pieceJerk;
    }
  }
  return Status::Ok;
}

struct SharedReferenceChannel::Block {
  struct alignas(64) Arm {
    Slots<kSegmentWords, kSegmentSlots + 1> segments;
    Ring<kStateWords, kStateSlots> states;
  };

  alignas(64) std::atomic<uint32_t> format;
  uint32_t layoutVersion;
  uint64_t magic;
  uint64_t bytes;
  int32_t arms;
  std::array<int32_t, kSharedReferenceMaxArms> joints;
  int64_t periodNs;
  std::array<std::atomic<uint64_t>, kSharedReferenceMaxArms> armIds;
  alignas(64) std::atomic<uint64_t> session;
  std::atomic<int64_t> heartbeatNs;
  /* Solves committed: the segment slots published, for every arm at once. */
  alignas(64) std::atomic<uint64_t> commits;
  std::array<Arm, kSharedReferenceMaxArms> arm;

  /* Writes the header and clears every counter, claim and slot. */
  void Format(SharedReferenceLayout const& layout) {
    layoutVersion = kLayoutVersion;
    magic = kMagic;
    bytes = sizeof(Block);
    arms = layout.arms;
    joints = layout.joints;
    periodNs = layout.periodNs;
    for (std::atomic<uint64_t>& id : armIds) {
      id.store(0, std::memory_order_relaxed);
    }
    session.store(0, std::memory_order_relaxed);
    heartbeatNs.store(0, std::memory_order_relaxed);
    commits.store(0, std::memory_order_relaxed);
    for (Arm& each : arm) {
      ClearSlots(each.segments);
      each.states.published.store(0, std::memory_order_relaxed);
      ClearSlots(each.states.slots);
    }
  }

  [[nodiscard]] bool Fits(SharedReferenceLayout const& layout) const {
    return magic == kMagic && layoutVersion == kLayoutVersion && bytes == sizeof(Block) &&
        arms == layout.arms && joints == layout.joints && periodNs == layout.periodNs;
  }
};

size_t SharedReferenceChannel::Bytes() {
  return sizeof(Block);
}

SharedReferenceChannel::SharedReferenceChannel(Block* block, SharedReferenceLayout layout)
    : _block{block}, _layout{layout} {}

std::unique_ptr<SharedReferenceChannel> SharedReferenceChannel::Attach(
    void* memory,
    SharedReferenceLayout const& layout,
    bool owner,
    int64_t timeoutNs,
    std::string& error) {
  if (memory == nullptr || reinterpret_cast<uintptr_t>(memory) % alignof(Block) != 0) {
    error = "shared reference memory must be 64-byte aligned";
    return nullptr;
  }
  if (layout.arms < 1 || layout.arms > kSharedReferenceMaxArms || layout.periodNs <= 0) {
    error = "shared reference layout needs 1-" + std::to_string(kSharedReferenceMaxArms) +
        " arms and a positive period";
    return nullptr;
  }
  for (int32_t arm = 0; arm < kSharedReferenceMaxArms; ++arm) {
    int32_t const joints = layout.joints[static_cast<size_t>(arm)];
    if (arm < layout.arms ? (joints < 1 || joints > kSharedReferenceMaxJoints) : joints != 0) {
      error = "shared reference layout: every arm needs 1-" +
          std::to_string(kSharedReferenceMaxJoints) + " joints, and unused arms none";
      return nullptr;
    }
  }
  auto* block = static_cast<Block*>(memory);
  auto const format = [&] {
    block->Format(layout);
    block->format.store(kReady, std::memory_order_release);
  };
  uint32_t expected = kBlank;
  if (block->format.compare_exchange_strong(expected, kFormatting, std::memory_order_acq_rel)) {
    format();
  }
  int64_t const deadline = SharedReferenceNowNs() + timeoutNs;
  while (block->format.load(std::memory_order_acquire) != kReady) {
    if (SharedReferenceNowNs() > deadline) {
      if (!owner) {
        error = "shared reference memory was never formatted (a party died while formatting it?)";
        return nullptr;
      }
      // A party died mid-format; the owner is the one writer and starts over.
      block->format.store(kFormatting, std::memory_order_release);
      format();
      break;
    }
    // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for): polls another process, at configuration only
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  auto channel = std::unique_ptr<SharedReferenceChannel>(new SharedReferenceChannel(block, layout));
  int64_t const nowNs = SharedReferenceNowNs();
  auto const armLive = [&](int32_t arm) {
    SharedArmState state;
    return arm < block->arms && arm < kSharedReferenceMaxArms &&
        channel->ReadArmState(arm, state) && nowNs - state.tickNs < timeoutNs;
  };
  auto const anyArmLive = [&] {
    for (int32_t arm = 0; arm < kSharedReferenceMaxArms; ++arm) {
      if (armLive(arm)) {
        return true;
      }
    }
    return false;
  };
  if (!block->Fits(layout)) {
    if (!owner || anyArmLive()) {
      error =
          "shared reference memory holds another format or layout (arms, joints or period) than "
          "this party's; the solver reformats it on start when no arm is attached";
      return nullptr;
    }
    block->format.store(kFormatting, std::memory_order_release);
    format();
  }
  int64_t const heartbeat = channel->HeartbeatNs();
  bool const solverLive = !owner && heartbeat != 0 && nowNs - heartbeat < timeoutNs;
  for (int32_t arm = 0; arm < layout.arms; ++arm) {
    uint64_t const id = layout.armIds[static_cast<size_t>(arm)];
    std::atomic<uint64_t>& claim = block->armIds[static_cast<size_t>(arm)];
    uint64_t held = 0;
    if (id == 0 || claim.compare_exchange_strong(held, id, std::memory_order_acq_rel) ||
        held == id) {
      continue;
    }
    if (solverLive || armLive(arm)) {
      error = "shared reference arm " + std::to_string(arm) +
          " is another arm's: its joints differ from those a running party gave it (check the arm "
          "index and the solver's arm order)";
      return nullptr;
    }
    claim.store(id, std::memory_order_release);
  }
  return channel;
}

uint64_t SharedReferenceChannel::BeginSession(int64_t nowNs) {
  _block->heartbeatNs.store(nowNs, std::memory_order_relaxed);
  return _block->session.fetch_add(1, std::memory_order_acq_rel) + 1;
}

uint64_t SharedReferenceChannel::Session() const {
  return _block->session.load(std::memory_order_acquire);
}

void SharedReferenceChannel::Heartbeat(int64_t nowNs) {
  _block->heartbeatNs.store(nowNs, std::memory_order_release);
}

int64_t SharedReferenceChannel::HeartbeatNs() const {
  return _block->heartbeatNs.load(std::memory_order_acquire);
}

void SharedReferenceChannel::StageSegment(int32_t arm, SharedSegment const& segment) {
  size_t const knots =
      static_cast<size_t>(std::clamp(segment.knotCount, 0, kSharedReferenceMaxKnots));
  WriteSlot(
      _block->arm[static_cast<size_t>(arm)].segments,
      _block->commits.load(std::memory_order_relaxed) + 1,
      &segment,
      kSegmentHeaderWords + knots * kKnotWords);
  _staged[static_cast<size_t>(arm)] = true;
}

void SharedReferenceChannel::CommitSegments() {
  uint64_t const number = _block->commits.load(std::memory_order_relaxed) + 1;
  SharedSegment const none;
  for (int32_t arm = 0; arm < _layout.arms; ++arm) {
    if (!_staged[static_cast<size_t>(arm)]) {
      WriteSlot(_block->arm[static_cast<size_t>(arm)].segments, number, &none, kSegmentHeaderWords);
    }
  }
  _staged.fill(false);
  _block->commits.store(number, std::memory_order_release);
}

void SharedReferenceChannel::DropStaged() {
  _staged.fill(false);
}

void SharedReferenceChannel::PublishSegment(int32_t arm, SharedSegment const& segment) {
  StageSegment(arm, segment);
  CommitSegments();
}

uint64_t SharedReferenceChannel::SegmentsPublished() const {
  return _block->commits.load(std::memory_order_acquire);
}

bool SharedReferenceChannel::ReadSegment(int32_t arm, SharedSegment& out) const {
  return ReadSegment(arm, 0, out);
}

bool SharedReferenceChannel::ReadSegment(int32_t arm, uint64_t number, SharedSegment& out) const {
  return ReadSlots(
      _block->commits,
      _block->arm[static_cast<size_t>(arm)].segments,
      number,
      &out,
      kSegmentHeaderWords,
      [](void const* destination) {
        auto const* segment = static_cast<SharedSegment const*>(destination);
        return static_cast<size_t>(std::clamp(segment->knotCount, 0, kSharedReferenceMaxKnots)) *
            kKnotWords;
      });
}

void SharedReferenceChannel::PublishArmState(int32_t arm, SharedArmState const& state) {
  WriteRing(_block->arm[static_cast<size_t>(arm)].states, &state, kStateWords);
}

bool SharedReferenceChannel::ReadArmState(int32_t arm, SharedArmState& out) const {
  Ring<kStateWords, kStateSlots> const& states = _block->arm[static_cast<size_t>(arm)].states;
  return ReadSlots(
      states.published, states.slots, 0, &out, kStateWords, [](void const*) { return size_t{0}; });
}

struct SharedReferenceFollower::Impl {
  Impl(SharedReferenceChannel& c, SharedReferenceFollowerConfig const& configValue)
      : channel(c),
        config(configValue),
        joints(c.Layout().joints[static_cast<size_t>(configValue.arm)]),
        trackedPosition(Eigen::VectorXd::Zero(joints)),
        trackedVelocity(Eigen::VectorXd::Zero(joints)),
        trackedAcceleration(Eigen::VectorXd::Zero(joints)),
        incomingPosition(Eigen::VectorXd::Zero(joints)),
        incomingVelocity(Eigen::VectorXd::Zero(joints)),
        incomingAcceleration(Eigen::VectorXd::Zero(joints)) {}

  SharedSegment& Tracked() {
    return segments[tracked];
  }
  SharedSegment& Incoming() {
    return segments[1 - tracked];
  }

  /* Takes the segments published since the last one read, in order: each becomes pending, and is
   * adopted (or refused) once its start has come, before the next is read. One that fell out of
   * the ring is skipped for the oldest still in it. */
  void Advance(int64_t nowNs) {
    for (int32_t step = 0; step < 2 * SharedReferenceChannel::kSegmentSlots + 2; ++step) {
      if (pending) {
        if (Incoming().startNs > nowNs) {
          return;
        }
        Adopt();
        continue;
      }
      if (!Poll(nowNs)) {
        return;
      }
    }
  }

  /* Reads the next segment into Incoming (pending until its start); false when none is new. */
  bool Poll(int64_t nowNs) {
    uint64_t const published = channel.SegmentsPublished();
    if (published < seenPublished) {
      // The owner reformatted the block while this arm went unheard: its commits and sessions start
      // over, and the tracked segment is from none of them.
      seenPublished = 0;
      Tracked().session = 0;
    }
    if (published == seenPublished) {
      return false;
    }
    auto constexpr kSlots = static_cast<uint64_t>(SharedReferenceChannel::kSegmentSlots);
    uint64_t const number =
        published - seenPublished > kSlots ? published - kSlots + 1 : seenPublished + 1;
    seenPublished = number;
    if (!channel.ReadSegment(config.arm, number, Incoming())) {
      ++diagnostics.readFailures;
      pending = false;
      return true;
    }
    SharedSegment const& incoming = Incoming();
    if (incoming.id == 0) {
      pending = false;
      return true;
    }
    SharedSegment const& current = Tracked();
    bool const newer = incoming.session != current.session || incoming.id > current.id;
    pending = newer && incoming.session == channel.Session() &&
        WellFormed(incoming, joints, config) && incoming.startNs - nowNs <= config.maxLeadNs;
    if (!pending) {
      ++diagnostics.refused;
    }
    return true;
  }

  /* Switches to Incoming, whose start has come, if it continues the tracked reference at the
   * switch. */
  void Adopt() {
    SharedSegment const& incoming = Incoming();
    pending = false;
    int64_t const switchNs = std::max(incoming.startNs, lastSampleNs);
    SampleSharedSegment(Tracked(), switchNs, trackedPosition, trackedVelocity, trackedAcceleration);
    SampleSharedSegment(
        incoming, switchNs, incomingPosition, incomingVelocity, incomingAcceleration);
    std::array<double, 3> const mismatch{
        (trackedPosition - incomingPosition).cwiseAbs().maxCoeff(),
        (trackedVelocity - incomingVelocity).cwiseAbs().maxCoeff(),
        (trackedAcceleration - incomingAcceleration).cwiseAbs().maxCoeff()};
    if (mismatch[0] > config.positionTolerance || mismatch[1] > config.velocityTolerance ||
        mismatch[2] > config.accelerationTolerance) {
      ++diagnostics.refused;
      ++diagnostics.discontinuities;
      diagnostics.lastDiscontinuitySwitchNs = switchNs;
      diagnostics.lastDiscontinuityStartNs = incoming.startNs;
      diagnostics.lastDiscontinuityPublishNs = incoming.publishNs;
      diagnostics.lastDiscontinuity = mismatch;
      return;
    }
    tracked = 1 - tracked;
    ++diagnostics.adopted;
  }

  SharedReferenceChannel& channel;
  SharedReferenceFollowerConfig config;
  int32_t joints;
  std::array<SharedSegment, 2> segments{};
  size_t tracked = 0;
  bool pending = false;
  uint64_t seenPublished = 0;
  int64_t lastSampleNs = 0;
  Mode mode = Mode::Idle;
  SharedReferenceFollowerDiagnostics diagnostics;
  SharedArmState state;
  TrajectoryId trajectoryId = TrajectoryIdGenerator{}.Next();
  Eigen::VectorXd trackedPosition;
  Eigen::VectorXd trackedVelocity;
  Eigen::VectorXd trackedAcceleration;
  Eigen::VectorXd incomingPosition;
  Eigen::VectorXd incomingVelocity;
  Eigen::VectorXd incomingAcceleration;
};

std::unique_ptr<SharedReferenceFollower> SharedReferenceFollower::Create(
    SharedReferenceChannel& channel,
    SharedReferenceFollowerConfig const& config,
    std::string& error) {
  if (config.arm < 0 || config.arm >= channel.Layout().arms) {
    error = "shared reference arm " + std::to_string(config.arm) + " is not one of the channel's " +
        std::to_string(channel.Layout().arms);
    return nullptr;
  }
  if (!(config.positionTolerance >= 0.0) || !(config.velocityTolerance >= 0.0) ||
      !(config.accelerationTolerance >= 0.0) || config.maxLeadNs < 0) {
    error = "shared reference tolerances and lead must be nonnegative";
    return nullptr;
  }
  return std::unique_ptr<SharedReferenceFollower>(
      new SharedReferenceFollower(std::make_unique<Impl>(channel, config)));
}

SharedReferenceFollower::SharedReferenceFollower(std::unique_ptr<Impl> impl)
    : _impl{std::move(impl)} {}

SharedReferenceFollower::~SharedReferenceFollower() = default;

Status SharedReferenceFollower::Reset(Eigen::Ref<Eigen::VectorXd const> position, int64_t nowNs) {
  Impl& impl = *_impl;
  if (position.size() != impl.joints || !position.allFinite()) {
    return Status::InvalidState;
  }
  SharedSegment& hold = impl.Tracked();
  hold.session = 0;
  hold.id = 0;
  hold.startNs = nowNs;
  hold.solvedEndNs = nowNs;
  hold.publishNs = nowNs;
  hold.joints = impl.joints;
  hold.knotCount = 1;
  hold.knots[0] = SharedKnot{};
  for (int32_t joint = 0; joint < impl.joints; ++joint) {
    hold.knots[0].position[static_cast<size_t>(joint)] = position[joint];
  }
  // Segments published before the reset cannot continue its hold.
  impl.pending = false;
  impl.seenPublished = impl.channel.SegmentsPublished();
  impl.lastSampleNs = nowNs;
  impl.mode = Mode::Holding;
  return Status::Ok;
}

Status SharedReferenceFollower::Update(
    int64_t nowNs,
    Eigen::Ref<Eigen::VectorXd const> measuredPosition,
    Eigen::Ref<Eigen::VectorXd const> measuredVelocity,
    JointReference& out) {
  Impl& impl = *_impl;
  Eigen::Index const joints = impl.joints;
  if (impl.mode == Mode::Idle || out.position.size() != joints || out.velocity.size() != joints ||
      out.acceleration.size() != joints || measuredPosition.size() != joints ||
      measuredVelocity.size() != joints) {
    return Status::InvalidState;
  }
  nowNs = std::max(nowNs, impl.lastSampleNs);
  impl.Advance(nowNs);
  SharedSegment const& tracked = impl.Tracked();
  SampleSharedSegment(tracked, nowNs, out.position, out.velocity, out.acceleration);
  out.trajectoryId = impl.trajectoryId;
  double const tau = static_cast<double>(nowNs - tracked.startNs) * 1e-9;
  if (nowNs < tracked.solvedEndNs) {
    impl.mode = Mode::Tracking;
  } else if (tau < tracked.knots[static_cast<size_t>(tracked.knotCount - 1)].offset) {
    impl.mode = Mode::Stopping;
    ++impl.diagnostics.stoppingTicks;
  } else {
    impl.mode = Mode::Holding;
    ++impl.diagnostics.holdingTicks;
  }
  impl.lastSampleNs = nowNs;

  SharedArmState& state = impl.state;
  state.tickNs = nowNs;
  state.joints = impl.joints;
  state.mode = static_cast<int32_t>(impl.mode);
  state.session = tracked.session;
  state.segmentId = tracked.id;
  state.refused = impl.diagnostics.refused;
  for (Eigen::Index joint = 0; joint < joints; ++joint) {
    auto const j = static_cast<size_t>(joint);
    state.position[j] = measuredPosition[joint];
    state.velocity[j] = measuredVelocity[joint];
    state.referencePosition[j] = out.position[joint];
    state.referenceVelocity[j] = out.velocity[joint];
    state.referenceAcceleration[j] = out.acceleration[joint];
  }
  impl.channel.PublishArmState(impl.config.arm, state);
  return Status::Ok;
}

SharedReferenceFollower::Mode SharedReferenceFollower::CurrentMode() const {
  return _impl->mode;
}

SharedSegment const& SharedReferenceFollower::Tracked() const {
  return _impl->Tracked();
}

SharedReferenceFollowerDiagnostics const& SharedReferenceFollower::Diagnostics() const {
  return _impl->diagnostics;
}

struct SharedReferencePublisher::Impl {
  static constexpr int32_t kHistory = 4;

  struct Entry {
    SharedSegment segment;
    /* The (session, id) of the segment it continues. */
    uint64_t parentSession = 0;
    uint64_t parentId = 0;
  };

  struct Arm {
    std::array<Entry, kHistory> history{};
    int32_t count = 0;
    int32_t newest = 0;
    uint64_t nextParentSession = 0;
    uint64_t nextParentId = 0;
    /* The segment staged for the next Commit. */
    Entry staged;
    bool hasStaged = false;

    [[nodiscard]] Entry const* Latest() const {
      return count > 0 ? &history[static_cast<size_t>(newest)] : nullptr;
    }
    [[nodiscard]] Entry const* Find(uint64_t id) const {
      for (int32_t index = 0; index < count; ++index) {
        if (history[static_cast<size_t>(index)].segment.id == id) {
          return &history[static_cast<size_t>(index)];
        }
      }
      return nullptr;
    }
  };

  Impl(SharedReferenceChannel& c, SharedReferencePublisherConfig const& configValue)
      : channel(c), config(configValue) {}

  SharedReferenceChannel& channel;
  SharedReferencePublisherConfig config;
  uint64_t session = 0;
  uint64_t nextId = 1;
  std::array<Arm, kSharedReferenceMaxArms> arms{};
  SharedReferencePublisherDiagnostics diagnostics;
};

std::unique_ptr<SharedReferencePublisher> SharedReferencePublisher::Create(
    SharedReferenceChannel& channel,
    SharedReferencePublisherConfig const& config,
    std::string& error) {
  if (config.deadlineMarginNs < 0 || config.armStaleNs <= 0 || config.clock == nullptr) {
    error =
        "shared reference publisher: the deadline margin must be nonnegative, the stale time "
        "positive, and the clock set";
    return nullptr;
  }
  return std::unique_ptr<SharedReferencePublisher>(
      new SharedReferencePublisher(std::make_unique<Impl>(channel, config)));
}

SharedReferencePublisher::SharedReferencePublisher(std::unique_ptr<Impl> impl)
    : _impl{std::move(impl)} {}

SharedReferencePublisher::~SharedReferencePublisher() = default;

uint64_t SharedReferencePublisher::BeginSession(int64_t nowNs) {
  Impl& impl = *_impl;
  impl.session = impl.channel.BeginSession(nowNs);
  impl.nextId = 1;
  for (Impl::Arm& arm : impl.arms) {
    arm.count = 0;
    arm.newest = 0;
  }
  return impl.session;
}

SharedArmLink SharedReferencePublisher::Predict(
    int32_t arm,
    int64_t startNs,
    int64_t nowNs,
    Eigen::Ref<Eigen::VectorXd> position,
    Eigen::Ref<Eigen::VectorXd> velocity,
    Eigen::Ref<Eigen::VectorXd> acceleration,
    SharedArmState& state) {
  Impl& impl = *_impl;
  Impl::Arm& history = impl.arms[static_cast<size_t>(arm)];
  int32_t const joints = impl.channel.Layout().joints[static_cast<size_t>(arm)];
  if (!impl.channel.ReadArmState(arm, state) || state.joints != joints ||
      nowNs - state.tickNs > impl.config.armStaleNs) {
    return SharedArmLink::Lost;
  }
  auto const resync = [&](SharedSegment const& from) {
    SampleSharedSegment(from, startNs, position, velocity, acceleration);
    history.nextParentSession = impl.session;
    history.nextParentId = from.id;
  };
  Impl::Entry const* latest = history.Latest();
  bool const tracksLatest =
      latest != nullptr && state.session == impl.session && state.segmentId == latest->segment.id;
  // The arm reaches the latest when it tracks an ancestor of it along the published chain and has
  // not passed the start of that ancestor's child (the follower adopts segments in order).
  bool adoptsLatest = false;
  for (Impl::Entry const* entry = latest; entry != nullptr;) {
    if (state.session == entry->parentSession && state.segmentId == entry->parentId) {
      adoptsLatest = state.tickNs < entry->segment.startNs;
      break;
    }
    entry = entry->parentSession == impl.session ? history.Find(entry->parentId) : nullptr;
  }
  if (tracksLatest || adoptsLatest) {
    resync(latest->segment);
    if (latest->segment.solvedEndNs == startNs) {
      return SharedArmLink::Chained;
    }
    ++impl.diagnostics.resyncs;
    return SharedArmLink::Resync;
  }
  Impl::Entry const* tracked =
      state.session == impl.session ? history.Find(state.segmentId) : nullptr;
  if (tracked != nullptr) {
    resync(tracked->segment);
    ++impl.diagnostics.resyncs;
    return SharedArmLink::Resync;
  }
  if (state.mode == static_cast<int32_t>(SharedReferenceFollower::Mode::Holding)) {
    for (int32_t joint = 0; joint < joints; ++joint) {
      position[joint] = state.referencePosition[static_cast<size_t>(joint)];
    }
    velocity.setZero();
    acceleration.setZero();
    history.nextParentSession = state.session;
    history.nextParentId = state.segmentId;
    ++impl.diagnostics.resyncs;
    return SharedArmLink::Resync;
  }
  return SharedArmLink::Wait;
}

void SharedReferencePublisher::Stage(int32_t arm, SharedSegment& segment, int64_t nowNs) {
  Impl& impl = *_impl;
  segment.session = impl.session;
  segment.id = impl.nextId++;
  segment.publishNs = nowNs;
  impl.channel.StageSegment(arm, segment);
  Impl::Arm& history = impl.arms[static_cast<size_t>(arm)];
  history.staged = {
      .segment = segment,
      .parentSession = history.nextParentSession,
      .parentId = history.nextParentId};
  history.hasStaged = true;
}

bool SharedReferencePublisher::Commit() {
  Impl& impl = *_impl;
  int64_t startNs = std::numeric_limits<int64_t>::max();
  for (Impl::Arm const& arm : impl.arms) {
    if (arm.hasStaged) {
      startNs = std::min(startNs, arm.staged.segment.startNs);
    }
  }
  int64_t const nowNs = impl.config.clock();
  bool const inTime = nowNs + impl.config.deadlineMarginNs <= startNs;
  if (inTime) {
    impl.channel.CommitSegments();
    impl.channel.Heartbeat(nowNs);
  } else {
    impl.channel.DropStaged();
    ++impl.diagnostics.deadlineMisses;
  }
  for (Impl::Arm& history : impl.arms) {
    if (!std::exchange(history.hasStaged, false) || !inTime) {
      continue;
    }
    ++impl.diagnostics.published;
    history.newest = history.count == 0 ? 0 : (history.newest + 1) % Impl::kHistory;
    history.count = std::min(history.count + 1, Impl::kHistory);
    history.history[static_cast<size_t>(history.newest)] = history.staged;
  }
  return inTime;
}

SharedReferencePublisherDiagnostics const& SharedReferencePublisher::Diagnostics() const {
  return _impl->diagnostics;
}

} // namespace superdex::control
