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

#include <superdex_lab/math/pose.h>
#include <superdex_lab/task_env.h>

#include <mochi_core/utils/span.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace superdex::lab {

/// The start and goal pools of pose-reaching tasks: arm configurations drawn uniformly over the
/// joint limits, each placed kinematically in a lab's scene for its TCP pose and its collision
/// labels. PolicyIK's own sampler and labels are not in its archive; this replaces them.

/// One placed configuration. `sceneContact`: a robot link sinks more than the labelling depth into
/// another actor (the table), or a link that starts above the table-top plane reaches below it
/// (PolicyIK's floor_contact, our table's plane standing in for their z = 0 floor).
/// `selfCollision`: two robot links the scene lets touch (not adjacent ones) interpenetrate by
/// more than the depth.
struct ArmPlacement {
  mochi::TransformRT tcp;
  bool sceneContact = false;
  bool selfCollision = false;
  /// The first offending pair ("<link>|<actor>", or "<link>|table plane"), for audits.
  std::string contact;
};

/// Places a joint controller's joints in a TaskEnv (TaskEnv::SetJoints) and labels the placement.
class ArmPoser {
 public:
  /// Null with `error` set for a controller the env cannot set, or a scene without the table
  /// actor `table` (TaskEnv::FindActor) or whose arm base is not upright.
  [[nodiscard]] static std::unique_ptr<ArmPoser> Create(
      TaskEnv& env,
      std::string controller,
      std::string const& table,
      double depth,
      std::string& error);

  /// The controller's joint limits [lo, hi] per joint, and the table top's height in the arm base
  /// frame (m).
  [[nodiscard]] std::vector<std::array<double, 2>> const& Limits() const {
    return _limits;
  }
  [[nodiscard]] double TableTop() const {
    return _tableTop;
  }

  [[nodiscard]] TaskEnv& Env() const {
    return *_env;
  }

  [[nodiscard]] ArmPlacement Place(mochi::Span<mochi::real const> joints, mochi::Error& error);

 private:
  struct Link {
    mochi::Actor const* actor = nullptr;
    std::vector<mochi::Real3> surface;
    /// A sphere about the surface, in the link's frame: while it is clear of the table-top plane,
    /// so is the link.
    mochi::Real3 center{};
    double radius = 0.0;
  };
  [[nodiscard]] double LowestPoint(Link const& link) const;
  [[nodiscard]] bool BelowTableTop(Link const& link) const;

  TaskEnv* _env = nullptr;
  std::string _controller;
  double _depth = 0.001;
  double _tableTop = 0.0;
  std::vector<std::array<double, 2>> _limits;
  /// The robot links above the table-top plane at the scene's start pose, which must stay above it.
  std::vector<Link> _links;
};

/// Builds pools on Mochi's task scheduler: one TaskEnv and ArmPoser per worker, and each job's
/// indices spread over them. A job's result for index i must depend on i alone (not on the poser,
/// nor on what it placed before), so that results do not depend on the worker count.
class PoserPool {
 public:
  /// `workers` posers of `config`'s env (reset to episode 0) on `context`, each built and run on a
  /// thread of its own; null with `error` set when the env or the poser cannot be built. While it
  /// lives the pool binds the calling thread to the context's scheduler (use it there) and makes
  /// the context single-threaded.
  [[nodiscard]] static std::unique_ptr<PoserPool> Create(
      mochi::Context* context,
      LabConfig const& config,
      LabKinds const& kinds,
      std::string const& controller,
      std::string const& table,
      double depth,
      int workers,
      std::string& error);

  PoserPool(PoserPool const&) = delete;
  PoserPool(PoserPool&&) = delete;
  PoserPool& operator=(PoserPool const&) = delete;
  PoserPool& operator=(PoserPool&&) = delete;
  ~PoserPool();

  [[nodiscard]] int Workers() const {
    return static_cast<int>(_posers.size());
  }
  [[nodiscard]] ArmPoser& Poser(int worker) const {
    return *_posers[worker];
  }
  /// Calls `job(poser, i)` for each i in [0, n), each worker taking `chunk` indices at a time.
  void Run(int64_t n, int64_t chunk, std::function<void(ArmPoser&, int64_t)> const& job) const;

 private:
  PoserPool() = default;

  mochi::Context* _context = nullptr;
  bool _wasSingleThreaded = false;
  std::vector<std::unique_ptr<TaskEnv>> _envs;
  std::vector<std::unique_ptr<ArmPoser>> _posers;
};

/// One draw of a stream (RunStreams): its row when kept, else empty, and the job's reason code.
struct PoolDraw {
  std::vector<float> row;
  int reason = 0;
};

/// A stream of draws 0, 1, ... that keeps the first `count` rows its job keeps, within `budget`
/// draws.
struct DrawStream {
  int count = 0;
  int64_t budget = 0;
};

/// Each stream's draws in order, up to and including the one that keeps its `count`-th row (or its
/// `budget` draws), from `job(poser, stream, draw)` on the pool. Draws run in rounds across every
/// stream still short; draws past a stream's last kept row are discarded.
[[nodiscard]] std::vector<std::vector<PoolDraw>> RunStreams(
    PoserPool const& pool,
    std::vector<DrawStream> const& streams,
    int64_t chunk,
    std::function<PoolDraw(ArmPoser&, int, int64_t)> const& job);

/// Where goals may lie (PolicyIK's workspace filter), in the arm base frame: a cylinder about the
/// base z axis, `radius` (0.9 of the farthest TCP radius sampled) outside a keep-out of radius
/// `keepOut` (0.15 m) around the base column, and z in [zLow, zHigh] (5 cm above the table top to
/// half the reach above it).
struct PoolWorkspace {
  double reach = 0.0;
  double radius = 0.0;
  double keepOut = 0.15;
  double zLow = 0.0;
  double zHigh = 0.0;

  [[nodiscard]] static PoolWorkspace Derive(double tableTop, double reach);
  [[nodiscard]] bool Contains(mochi::Real3 const& p) const;
};

/// PolicyIK's splits (splits.py) of the labelled rows: `evalGoals` rows valid and inside the
/// workspace; `evalStarts` other valid rows; the train starts every valid row in neither, the train
/// goals those inside the workspace. Each eval set is drawn without replacement from its own
/// stream of `seed`; fewer rows than asked leaves the split short.
struct PoolSplits {
  std::vector<int> evalGoals;
  std::vector<int> evalStarts;
  std::vector<int> trainStarts;
  std::vector<int> trainGoals;

  [[nodiscard]] static PoolSplits Make(
      std::vector<bool> const& valid,
      std::vector<bool> const& inWorkspace,
      int evalCount,
      uint64_t seed);
};

/// The state of the pool tool's random stream (seed, salt, index): each key mixed in through
/// SplitMix64, so the streams of nearby indices do not overlap (configuration i is stream
/// (seed, joint salt, i)).
[[nodiscard]] uint64_t PoolStreamState(uint64_t seed, uint64_t salt, int64_t index);

/// The angle between unit quaternions a and b (x y z w) [rad], as pose_command measures it.
[[nodiscard]] double QuatAngle(float const* a, float const* b);

/// The train goals within `meters` and `degrees` of some eval goal (both rows of 7: position and a
/// quaternion), which the leak check requires to be none.
[[nodiscard]] int NearEvalGoals(
    std::vector<std::array<float, 7>> const& train,
    std::vector<std::array<float, 7>> const& eval,
    double meters,
    double degrees);

} // namespace superdex::lab
