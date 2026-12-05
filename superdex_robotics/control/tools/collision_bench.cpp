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

// Replays a recorded bimanual run through a pose-driven joint-space controller (DiffIk or the jerk
// formulation, as its logged setup says) and times every update: wall time, user-space
// instructions (perf_event_open, Linux), and the IK's collision and QP timers and counts.
// Prints a digest of every command and collision row, so two builds can be checked for identical
// outputs, and writes one CSV line per solve.
//
//   collision_bench <setup.json> <trace.bin> <out.csv> [repeats]
//
// The trace (bag_replay/scratch_primcoll/trace_dump.py) holds per 1 kHz tick: t, q, dq, passive q,
// passive dq, and both task targets (position, quaternion x y z w) in the model root.

#include <superdex/control/controller_setup.h>
#include <superdex/control/joint_space_controller.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__GLIBC__)
// Counts heap allocations during updates (replaces glibc's malloc family; the probe in main checks
// that it took effect).
extern "C" {
void* __libc_malloc(size_t size);
void __libc_free(void* pointer);
void* __libc_calloc(size_t count, size_t size);
void* __libc_realloc(void* pointer, size_t size);
void* __libc_memalign(size_t alignment, size_t size);
}
namespace {
bool gCounting = false;
uint64_t gAllocations = 0;
void Count() {
  if (gCounting) {
    ++gAllocations;
  }
}
} // namespace
extern "C" {
void* malloc(size_t size) {
  Count();
  return __libc_malloc(size);
}
void free(void* pointer) {
  __libc_free(pointer);
}
void* calloc(size_t count, size_t size) {
  Count();
  return __libc_calloc(count, size);
}
void* realloc(void* pointer, size_t size) {
  Count();
  return __libc_realloc(pointer, size);
}
void* memalign(size_t alignment, size_t size) {
  Count();
  return __libc_memalign(alignment, size);
}
void* aligned_alloc(size_t alignment, size_t size) {
  Count();
  return __libc_memalign(alignment, size);
}
int posix_memalign(void** out, size_t alignment, size_t size) {
  Count();
  void* const pointer = __libc_memalign(alignment, size);
  if (pointer == nullptr) {
    return 12; // ENOMEM
  }
  *out = pointer;
  return 0;
}
}
#else
namespace {
bool gCounting = false;
uint64_t gAllocations = 0;
} // namespace
#endif

using namespace superdex::control;

namespace {

class InstructionCounter {
 public:
  InstructionCounter(InstructionCounter const&) = delete;
  InstructionCounter& operator=(InstructionCounter const&) = delete;
  InstructionCounter(InstructionCounter&&) = delete;
  InstructionCounter& operator=(InstructionCounter&&) = delete;
  InstructionCounter() {
#ifdef __linux__
    perf_event_attr attr{};
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_HW_INSTRUCTIONS;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    _fd = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));
#endif
  }
  ~InstructionCounter() {
#ifdef __linux__
    if (_fd >= 0) {
      close(_fd);
    }
#endif
  }
  [[nodiscard]] bool Available() const {
    return _fd >= 0;
  }
  void Start() {
#ifdef __linux__
    if (_fd >= 0) {
      ioctl(_fd, PERF_EVENT_IOC_RESET, 0);
      ioctl(_fd, PERF_EVENT_IOC_ENABLE, 0);
    }
#endif
  }
  [[nodiscard]] uint64_t Stop() {
    uint64_t count = 0;
#ifdef __linux__
    if (_fd >= 0) {
      ioctl(_fd, PERF_EVENT_IOC_DISABLE, 0);
      if (read(_fd, &count, sizeof(count)) != sizeof(count)) {
        count = 0;
      }
    }
#endif
    return count;
  }

 private:
  int _fd = -1;
};

struct Digest {
  uint64_t value = 1469598103934665603ULL;
  void Add(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    for (int byte = 0; byte < 8; ++byte) {
      value ^= (bits >> (8 * byte)) & 0xff;
      value *= 1099511628211ULL;
    }
  }
  void Add(Eigen::VectorXd const& v) {
    for (double i : v) {
      Add(i);
    }
  }
};

double Percentile(std::vector<double> values, double p) {
  if (values.empty()) {
    return 0.0;
  }
  std::ranges::sort(values);
  auto const index = static_cast<size_t>(std::llround(p * static_cast<double>(values.size() - 1)));
  return values[std::min(index, values.size() - 1)];
}

std::string ReadFile(char const* path) {
  std::ifstream file(path);
  std::stringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: collision_bench <setup.json> <trace.bin> <out.csv> [repeats]\n";
    return 2;
  }
  int const repeats = argc > 4 ? std::atoi(argv[4]) : 1;
  std::string error;
  std::optional<ControllerSetup> setup = ParseControllerSetup(ReadFile(argv[1]), error);
  if (!setup) {
    std::cerr << "setup: " << error << "\n";
    return 1;
  }
  std::unique_ptr<ControllerBase> base = CreateController(*setup, error);
  auto* controller = dynamic_cast<JointSpaceController*>(base.get());
  if (controller == nullptr || controller->Ik() == nullptr) {
    std::cerr << "controller: " << error << " (needs a pose-driven joint-space spec)\n";
    return 1;
  }
  std::ifstream trace(argv[2], std::ios::binary);
  std::array<int32_t, 3> header{0, 0, 0};
  trace.read(reinterpret_cast<char*>(header.data()), sizeof(header));
  int32_t const ticks = header[0];
  int32_t const nq = header[1];
  int32_t const np = header[2];
  int32_t const stride = 1 + 2 * nq + 2 * np + 14;
  std::vector<double> data(static_cast<size_t>(ticks) * stride);
  trace.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * 8));
  if (!trace) {
    std::cerr << "trace: short read\n";
    return 1;
  }

  RobotState state;
  state.q.resize(nq);
  state.dq.resize(nq);
  state.qPassive.resize(np);
  state.dqPassive.resize(np);
  RobotCommand command(nq);
  auto const load = [&](int32_t tick) {
    double const* row = data.data() + static_cast<size_t>(tick) * stride;
    state.time = row[0];
    state.q = Eigen::Map<Eigen::VectorXd const>(row + 1, nq);
    state.dq = Eigen::Map<Eigen::VectorXd const>(row + 1 + nq, nq);
    state.qPassive = Eigen::Map<Eigen::VectorXd const>(row + 1 + 2 * nq, np);
    state.dqPassive = Eigen::Map<Eigen::VectorXd const>(row + 1 + 2 * nq + np, np);
    return row + 1 + 2 * nq + 2 * np;
  };

  InstructionCounter counter;
  gAllocations = 0;
  gCounting = true;
  // volatile keeps the compiler from eliding the probe's malloc/free pair.
  void* volatile probe = std::malloc(16); // NOLINT(facebook-hte-Volatile)
  std::free(probe);
  gCounting = false;
  bool const countsAllocations = gAllocations == 1;
  std::FILE* csv = std::fopen(argv[3], "w");
  std::fprintf(
      csv,
      "repeat,tick,solve,ns,instructions,collision_us,qp_us,active,dropped,fast,min_distance,distances,"
      "frame_jacobians,point_jacobians\n");
  DiffIk const& ik = controller->Ik()->Ik();
  for (int repeat = 0; repeat < repeats; ++repeat) {
    load(0);
    if (base->Reset(state) != Status::Ok) {
      std::cerr << "reset failed\n";
      return 1;
    }
    Digest digest;
    uint64_t solves = ik.Diagnostics().solves;
    std::vector<double> solveNs, contactNs, otherNs, solveInstructions, contactInstructions;
    double worst = 0.0;
    uint64_t allocations = 0;
    for (int32_t tick = 0; tick < ticks; ++tick) {
      double const* targets = load(tick);
      for (int32_t task = 0; task < 2; ++task) {
        double const* pose = targets + 7 * task;
        pinocchio::SE3 const goal(
            Eigen::Quaterniond(pose[6], pose[3], pose[4], pose[5]).normalized().toRotationMatrix(),
            Eigen::Vector3d(pose[0], pose[1], pose[2]));
        (void)controller->SetTaskGoal(task, goal, state.time);
      }
      gAllocations = 0;
      gCounting = tick > 0;
      counter.Start();
      auto const start = std::chrono::steady_clock::now();
      Status const status = base->Update(state, command);
      auto const stop = std::chrono::steady_clock::now();
      uint64_t const instructions = counter.Stop();
      gCounting = false;
      allocations += gAllocations;
      double const ns = std::chrono::duration<double, std::nano>(stop - start).count();
      worst = std::max(worst, ns);
      digest.Add(static_cast<double>(status));
      digest.Add(command.position);
      digest.Add(command.velocity);
      digest.Add(command.acceleration);
      digest.Add(command.effort);
      DiffIkDiagnostics const& d = ik.Diagnostics();
      bool const solved = d.solves != solves;
      solves = d.solves;
      if (!solved) {
        otherNs.push_back(ns);
        continue;
      }
      for (int32_t row = 0; row < d.collision.activePairs; ++row) {
        DiffIkCollisionRow const& r = ik.CollisionRows()[static_cast<size_t>(row)];
        digest.Add(static_cast<double>(r.pair));
        digest.Add(r.distance.distance);
        digest.Add(r.rate);
        digest.Add(r.passiveRate);
        digest.Add(r.lower);
      }
      solveNs.push_back(ns);
      solveInstructions.push_back(static_cast<double>(instructions));
      if (d.collision.activePairs > 0) {
        contactNs.push_back(ns);
        contactInstructions.push_back(static_cast<double>(instructions));
      }
      std::fprintf(
          csv,
          "%d,%d,%llu,%.0f,%llu,%.2f,%.2f,%d,%d,%d,%.6f,%d,%d,%d\n",
          repeat,
          tick,
          static_cast<unsigned long long>(d.solves),
          ns,
          static_cast<unsigned long long>(instructions),
          1e6 * d.collision.seconds,
          1e6 * d.qpSeconds,
          d.collision.activePairs,
          d.collision.pairsDropped,
          d.collision.fastApproachPairs,
          d.collision.minDistance,
          d.collision.distancesEvaluated,
          d.collision.frameJacobians,
          d.collision.pointJacobians);
    }
    std::printf(
        "repeat %d: digest %016llx solves %zu | solve us p50 %.1f p90 %.1f p99 %.1f p99.9 %.1f max "
        "%.1f over1ms %zu | contact us p50 %.1f p99 %.1f (%zu) | other us p50 %.1f p99 %.1f | solve "
        "Minstr p50 %.3f p99 %.3f max %.3f | "
        "contact Minstr p99 %.3f | total ms solve %.1f other %.1f | allocations after tick 0 %s%s\n",
        repeat,
        static_cast<unsigned long long>(digest.value),
        solveNs.size(),
        Percentile(solveNs, 0.5) / 1e3,
        Percentile(solveNs, 0.9) / 1e3,
        Percentile(solveNs, 0.99) / 1e3,
        Percentile(solveNs, 0.999) / 1e3,
        worst / 1e3,
        static_cast<size_t>(
            std::count_if(solveNs.begin(), solveNs.end(), [](double ns) { return ns > 1e6; })),
        Percentile(contactNs, 0.5) / 1e3,
        Percentile(contactNs, 0.99) / 1e3,
        contactNs.size(),
        Percentile(otherNs, 0.5) / 1e3,
        Percentile(otherNs, 0.99) / 1e3,
        Percentile(solveInstructions, 0.5) / 1e6,
        Percentile(solveInstructions, 0.99) / 1e6,
        solveInstructions.empty() ? 0.0 : *std::ranges::max_element(solveInstructions) / 1e6,
        Percentile(contactInstructions, 0.99) / 1e6,
        std::accumulate(solveNs.begin(), solveNs.end(), 0.0) / 1e6,
        std::accumulate(otherNs.begin(), otherNs.end(), 0.0) / 1e6,
        countsAllocations ? std::to_string(allocations).c_str() : "not counted",
        counter.Available() ? "" : " (no instruction counter)");
  }
  std::fclose(csv);
  return 0;
}
