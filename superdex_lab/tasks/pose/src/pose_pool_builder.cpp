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

#include "pose_pool_builder.h"

#include <superdex_lab/names.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <mochi_core/utils/defer.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <thread>
#include <utility>
#include <vector>

namespace superdex::lab {
namespace {

using mochi::Real3;
using mochi::TransformRT;

/* The vertices of `actor`'s surface, in its own frame. */
std::vector<Real3> Surface(mochi::Actor const& actor) {
  mochi::Span<mochi::real const> const nodes = actor.GetSurfaceMesh().coordinates;
  std::vector<Real3> points;
  for (std::size_t n = 0; n + 2 < nodes.size(); n += 3) {
    points.emplace_back(nodes[n], nodes[n + 1], nodes[n + 2]);
  }
  return points;
}

/* Of the table-top plane test's 1 mm margins, far more than the float rounding of a point's height
   (about 1e-7 m): a link whose bounding sphere clears the threshold by this has no surface point
   below it, as Place computes the points. */
constexpr double kSphereMargin = 1e-4;

/* `rows` shuffled by Fisher-Yates from random state `state`. */
std::vector<int> Shuffled(std::vector<int> rows, uint64_t state) {
  for (std::size_t i = rows.size(); i > 1; --i) {
    std::size_t const j =
        static_cast<std::size_t>(robotics::Uniform(state, 0.0, 1.0) * static_cast<double>(i));
    std::swap(rows[i - 1], rows[std::min(j, i - 1)]);
  }
  return rows;
}

} // namespace

uint64_t PoolStreamState(uint64_t seed, uint64_t salt, int64_t index) {
  uint64_t state = seed ^ salt;
  state ^= robotics::SplitMix64(state) + static_cast<uint64_t>(index);
  state ^= robotics::SplitMix64(state);
  return state;
}

double QuatAngle(float const* a, float const* b) {
  double const w =
      double{a[3]} * b[3] + double{a[0]} * b[0] + double{a[1]} * b[1] + double{a[2]} * b[2];
  double const x =
      double{a[3]} * b[0] - double{a[0]} * b[3] - double{a[1]} * b[2] + double{a[2]} * b[1];
  double const y =
      double{a[3]} * b[1] - double{a[1]} * b[3] - double{a[2]} * b[0] + double{a[0]} * b[2];
  double const z =
      double{a[3]} * b[2] - double{a[2]} * b[3] - double{a[0]} * b[1] + double{a[1]} * b[0];
  return 2.0 * std::atan2(std::sqrt(x * x + y * y + z * z), std::abs(w));
}

std::unique_ptr<ArmPoser> ArmPoser::Create(
    TaskEnv& env,
    std::string controller,
    std::string const& table,
    double depth,
    std::string& error) {
  mochi::Error status;
  auto poser = std::unique_ptr<ArmPoser>(new ArmPoser);
  poser->_env = &env;
  poser->_controller = std::move(controller);
  poser->_depth = depth;
  poser->_limits = env.JointLimits(poser->_controller, status);
  mochi::Actor const* const tableActor = env.FindActor(table, status);
  if (!status.IsOK()) {
    error = "cannot pose '" + poser->_controller + "' on table '" + table +
        "': " + status.GetDescription();
    return nullptr;
  }
  TransformRT const baseFromWorld = Invert(env.WorldFromBase());
  Real3 baseZ{};
  baseZ[2] = 1;
  Real3 const up = env.WorldFromBase().GetRotation() * baseZ;
  if (!(up[2] > std::cos(std::numbers::pi / 180.0))) {
    error = "the arm base is not upright (its z axis is more than 1 degree from the world's)";
    return nullptr;
  }
  TransformRT const baseFromTable = baseFromWorld * tableActor->GetRootTransform();
  poser->_tableTop = -std::numeric_limits<double>::infinity();
  for (Real3 const& p : Surface(*tableActor)) {
    poser->_tableTop = std::max<double>(poser->_tableTop, baseFromTable.TransformPoint(p)[2]);
  }
  env.PhysicsScene().ForEachActor([&](mochi::Actor* actor) {
    if (!actor->IsNestedLinkActor() || actor->GetSurfaceMesh().coordinates.size() < 3) {
      return;
    }
    Link link{actor, Surface(*actor)};
    mochi::Real3 low = link.surface.front();
    mochi::Real3 high = low;
    for (Real3 const& p : link.surface) {
      for (int k = 0; k < 3; ++k) {
        low[k] = std::min(low[k], p[k]);
        high[k] = std::max(high[k], p[k]);
      }
    }
    for (int k = 0; k < 3; ++k) {
      link.center[k] = static_cast<mochi::real>(0.5) * (low[k] + high[k]);
    }
    for (Real3 const& p : link.surface) {
      link.radius = std::max(
          link.radius,
          std::hypot(
              double{p[0]} - link.center[0],
              double{p[1]} - link.center[1],
              double{p[2]} - link.center[2]));
    }
    if (poser->LowestPoint(link) > poser->_tableTop + depth) {
      poser->_links.push_back(std::move(link));
    }
  });
  return poser;
}

double ArmPoser::LowestPoint(Link const& link) const {
  TransformRT const baseFromLink = Invert(_env->WorldFromBase()) * link.actor->GetRootTransform();
  double lowest = std::numeric_limits<double>::infinity();
  for (Real3 const& p : link.surface) {
    lowest = std::min<double>(lowest, baseFromLink.TransformPoint(p)[2]);
  }
  return lowest;
}

bool ArmPoser::BelowTableTop(Link const& link) const {
  double const threshold = _tableTop - _depth;
  TransformRT const baseFromLink = Invert(_env->WorldFromBase()) * link.actor->GetRootTransform();
  if (baseFromLink.TransformPoint(link.center)[2] - link.radius - kSphereMargin >= threshold) {
    return false;
  }
  return LowestPoint(link) < threshold;
}

ArmPlacement ArmPoser::Place(mochi::Span<mochi::real const> joints, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  _env->SetJoints(_controller, joints, error);
  ArmPlacement placed;
  placed.tcp = _env->PoseFromBase(names::FeatureOf(_controller, names::kTcp), error);
  RobotInterpenetrations const found = _env->Interpenetrations(_depth, error);
  placed.selfCollision = !found.self.empty();
  placed.sceneContact = !found.scene.empty();
  placed.contact =
      !found.scene.empty() ? found.scene.front() : (!found.self.empty() ? found.self.front() : "");
  for (Link const& link : _links) {
    if (placed.sceneContact) {
      break;
    }
    if (BelowTableTop(link)) {
      placed.sceneContact = true;
      placed.contact = std::string{link.actor->GetName()} + "|table plane";
    }
  }
  return placed;
}

namespace {

/* Runs job(w) for each w in [first, last), each on a thread of its own bound to `context`. Not
   Mochi's ParallelForRange: in a shared build Lab's code links a Mochi core of its own, beside the
   physics library's, so it does not see the scheduler Context::BindThisThread binds and would run
   the jobs one after another. */
void OnThreads(mochi::Context* context, int first, int last, std::function<void(int)> const& job) {
  std::vector<std::thread> threads;
  // Also when a thread fails to start: the ones started must finish first.
  MOCHI_DEFER(for (std::thread& thread : threads) { thread.join(); });
  threads.reserve(static_cast<std::size_t>(std::max(0, last - first)));
  for (int w = first; w < last; ++w) {
    threads.emplace_back([context, &job, w] {
      context->BindThisThread();
      job(w);
      context->UnbindThisThread();
    });
  }
}

} // namespace

std::unique_ptr<PoserPool> PoserPool::Create(
    mochi::Context* context,
    LabConfig const& config,
    LabKinds const& kinds,
    std::string const& controller,
    std::string const& table,
    double depth,
    int workers,
    std::string& error) {
  auto pool = std::unique_ptr<PoserPool>(new PoserPool);
  pool->_context = context;
  context->BindThisThread();
  // The workers run on threads of their own, each env's Mochi work inline on its worker's thread.
  pool->_wasSingleThreaded = context->IsSingleThreaded();
  context->SetIsSingleThreaded(true);
  pool->_envs.resize(static_cast<std::size_t>(workers));
  pool->_posers.resize(static_cast<std::size_t>(workers));
  std::vector<std::string> errors(static_cast<std::size_t>(workers));
  auto const build = [&](int w) {
    mochi::Error built;
    std::unique_ptr<TaskEnv>& env = pool->_envs[w];
    env = TaskEnv::Create(context, config, kinds, built);
    if (env == nullptr) {
      errors[w] = "cannot build the env: " + built.ToString();
      return;
    }
    env->Reset(0, built);
    pool->_posers[w] =
        built.IsOK() ? ArmPoser::Create(*env, controller, table, depth, errors[w]) : nullptr;
    if (!built.IsOK()) {
      errors[w] = "cannot reset the env: " + built.ToString();
    }
  };
  // The first env fills the shared caches (the controller model file); the others read them.
  build(0);
  if (pool->_posers[0] != nullptr) {
    OnThreads(context, 1, workers, build);
  }
  for (int w = 0; w < workers; ++w) {
    if (pool->_posers[w] == nullptr) {
      error = errors[w].empty() ? errors[0] : errors[w];
      return nullptr;
    }
  }
  return pool;
}

PoserPool::~PoserPool() {
  _context->SetIsSingleThreaded(_wasSingleThreaded);
  _context->UnbindThisThread();
}

void PoserPool::Run(int64_t n, int64_t chunk, std::function<void(ArmPoser&, int64_t)> const& job)
    const {
  std::atomic<int64_t> next{0};
  OnThreads(_context, 0, Workers(), [&](int w) {
    for (int64_t first = next.fetch_add(chunk); first < n; first = next.fetch_add(chunk)) {
      for (int64_t i = first; i < std::min(n, first + chunk); ++i) {
        job(*_posers[w], i);
      }
    }
  });
}

std::vector<std::vector<PoolDraw>> RunStreams(
    PoserPool const& pool,
    std::vector<DrawStream> const& streams,
    int64_t chunk,
    std::function<PoolDraw(ArmPoser&, int, int64_t)> const& job) {
  std::size_t const count = streams.size();
  std::vector<std::vector<PoolDraw>> draws(count);
  std::vector<int> kept(count, 0);
  std::vector<bool> done(count, false);
  std::vector<int64_t> roundStart(count, 0);
  for (;;) {
    // A round: each short stream's next draws, as many as its keep rate so far says its missing
    // rows take (a tenth more, and at least one per worker), within its budget.
    std::vector<std::pair<int, int64_t>> work;
    for (std::size_t s = 0; s < count; ++s) {
      auto const drawn = static_cast<int64_t>(draws[s].size());
      done[s] = done[s] || kept[s] >= streams[s].count || drawn >= streams[s].budget;
      if (done[s]) {
        continue;
      }
      double const rate = (kept[s] + 1.0) / (static_cast<double>(drawn) + 2.0);
      auto const wanted = static_cast<int64_t>(
          std::ceil(1.1 * static_cast<double>(streams[s].count - kept[s]) / rate));
      int64_t const size =
          std::min(std::max<int64_t>(wanted, pool.Workers()), streams[s].budget - drawn);
      for (int64_t d = drawn; d < drawn + size; ++d) {
        work.emplace_back(static_cast<int>(s), d);
      }
      roundStart[s] = drawn;
      draws[s].resize(static_cast<std::size_t>(drawn + size));
    }
    if (work.empty()) {
      return draws;
    }
    pool.Run(static_cast<int64_t>(work.size()), chunk, [&](ArmPoser& poser, int64_t w) {
      auto const [s, d] = work[w];
      draws[s][d] = job(poser, s, d);
    });
    // Each stream keeps its draws up to the one that completes its count.
    for (std::size_t s = 0; s < count; ++s) {
      if (done[s]) {
        continue;
      }
      for (std::size_t d = roundStart[s]; d < draws[s].size(); ++d) {
        kept[s] += draws[s][d].row.empty() ? 0 : 1;
        if (kept[s] == streams[s].count) {
          draws[s].resize(d + 1);
          break;
        }
      }
    }
  }
}

PoolWorkspace PoolWorkspace::Derive(double tableTop, double reach) {
  PoolWorkspace w;
  w.reach = reach;
  w.radius = 0.9 * reach;
  w.zLow = tableTop + 0.05;
  w.zHigh = tableTop + 0.5 * reach;
  return w;
}

bool PoolWorkspace::Contains(mochi::Real3 const& p) const {
  double const r = std::hypot(p[0], p[1]);
  return r <= radius && r >= keepOut && p[2] >= zLow && p[2] <= zHigh;
}

PoolSplits PoolSplits::Make(
    std::vector<bool> const& valid,
    std::vector<bool> const& inWorkspace,
    int evalCount,
    uint64_t seed) {
  std::vector<int> goalCandidates;
  for (int i = 0; i < static_cast<int>(valid.size()); ++i) {
    if (valid[i] && inWorkspace[i]) {
      goalCandidates.push_back(i);
    }
  }
  PoolSplits splits;
  splits.evalGoals = Shuffled(std::move(goalCandidates), PoolStreamState(seed, 0x676f616c, 0));
  splits.evalGoals.resize(std::min<std::size_t>(splits.evalGoals.size(), evalCount));
  std::vector<bool> taken(valid.size(), false);
  for (int const i : splits.evalGoals) {
    taken[i] = true;
  }
  std::vector<int> startCandidates;
  for (int i = 0; i < static_cast<int>(valid.size()); ++i) {
    if (valid[i] && !taken[i]) {
      startCandidates.push_back(i);
    }
  }
  splits.evalStarts = Shuffled(std::move(startCandidates), PoolStreamState(seed, 0x7374617274, 0));
  splits.evalStarts.resize(std::min<std::size_t>(splits.evalStarts.size(), evalCount));
  for (int const i : splits.evalStarts) {
    taken[i] = true;
  }
  for (int i = 0; i < static_cast<int>(valid.size()); ++i) {
    if (valid[i] && !taken[i]) {
      splits.trainStarts.push_back(i);
      if (inWorkspace[i]) {
        splits.trainGoals.push_back(i);
      }
    }
  }
  return splits;
}

int NearEvalGoals(
    std::vector<std::array<float, 7>> const& train,
    std::vector<std::array<float, 7>> const& eval,
    double meters,
    double degrees) {
  std::vector<std::array<float, 7>> sorted = eval;
  std::sort(sorted.begin(), sorted.end(), [](auto const& a, auto const& b) { return a[0] < b[0]; });
  double const radians = degrees * std::numbers::pi / 180.0;
  int nearCount = 0;
  for (std::array<float, 7> const& t : train) {
    auto it =
        std::lower_bound(sorted.begin(), sorted.end(), t[0] - meters, [](auto const& e, double x) {
          return e[0] < x;
        });
    for (; it != sorted.end() && (*it)[0] <= t[0] + meters; ++it) {
      double const d = std::hypot((*it)[0] - t[0], (*it)[1] - t[1], (*it)[2] - t[2]);
      if (d <= meters && QuatAngle(it->data() + 3, t.data() + 3) <= radians) {
        ++nearCount;
        break;
      }
    }
  }
  return nearCount;
}

} // namespace superdex::lab
