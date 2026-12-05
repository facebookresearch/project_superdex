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

#include "collision_pairs.h"

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/skew.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <utility>

namespace superdex::control {
namespace {

constexpr char const* kWorldFrame = "world";

/* A body's extreme points, each with the body's radius: a capsule's ends, or a box's corners. */
std::vector<Eigen::Vector3d> BodyPoints(CollisionPairs::Body const& body) {
  if (!body.localBox) {
    return {body.local.start, body.local.end};
  }
  std::vector<Eigen::Vector3d> corners;
  for (int32_t corner = 0; corner < 8; ++corner) {
    Eigen::Vector3d const sign(
        (corner & 1) != 0 ? 1.0 : -1.0,
        (corner & 2) != 0 ? 1.0 : -1.0,
        (corner & 4) != 0 ? 1.0 : -1.0);
    corners.emplace_back(
        body.localBox->center +
        body.localBox->rotation * sign.cwiseProduct(body.localBox->halfExtents));
  }
  return corners;
}

/* The distance between two placed bodies; Resolve rejects pairs of two boxes. */
PrimitiveDistance BodyDistance(
    CollisionPairs::Body const& a,
    CollisionPairs::Body const& b,
    Eigen::Vector3d const& fallback) {
  if (b.worldBox) {
    return SweptSphereBoxDistance(a.world, *b.worldBox);
  }
  if (a.worldBox) {
    PrimitiveDistance swapped = SweptSphereBoxDistance(b.world, *a.worldBox);
    std::swap(swapped.closestA, swapped.closestB);
    swapped.normal = -swapped.normal;
    return swapped;
  }
  return PrimitiveDistanceBetween(a.world, b.world, fallback);
}

/* A lower bound on two placed bodies' distance (Resolve rejects pairs of two boxes). */
double PairBound(CollisionPairs::Body const& a, CollisionPairs::Body const& b) {
  if (a.worldBox || b.worldBox) {
    CollisionPairs::Body const& capsule = a.worldBox ? b : a;
    return SweptSphereBoxDistanceBound(
        0.5 * (capsule.world.start + capsule.world.end),
        capsule.extent,
        a.worldBox ? *a.worldBox : *b.worldBox);
  }
  return SweptSphereDistanceBound(
      0.5 * (a.world.start + a.world.end), a.extent, 0.5 * (b.world.start + b.world.end), b.extent);
}

/* PairBound's margin over rounding [m], and how far from degenerate (core separation below
 * kDegenerateSeparation) a pair must be bounded to go unmeasured. */
constexpr double kBoundSlack = 1e-9;
constexpr double kBoundCoreSeparation = 1e-6;

} // namespace

/* One bounding sphere per frame the bodies use: centered on their bounding box, reaching every
 * body's farthest point. Sets each body's sphere. */
std::vector<CollisionPairs::FrameSphere> CollisionPairs::FrameSpheres(std::vector<Body>& bodies) {
  std::vector<FrameSphere> spheres;
  std::map<int64_t, int32_t> index;
  for (Body& body : bodies) {
    int64_t const key = body.frame ? static_cast<int64_t>(*body.frame) : -1;
    auto const [entry, added] = index.try_emplace(key, static_cast<int32_t>(spheres.size()));
    if (added) {
      spheres.push_back({body.frame});
    }
    body.sphere = entry->second;
  }
  Eigen::Vector3d const infinity =
      Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  std::vector<Eigen::Vector3d> low(spheres.size(), infinity);
  std::vector<Eigen::Vector3d> high(spheres.size(), -infinity);
  // Boxes are left out: a pair with a box is bounded by the box itself.
  for (Body const& body : bodies) {
    if (body.localBox) {
      continue;
    }
    Eigen::Vector3d const reach = Eigen::Vector3d::Constant(body.local.radius);
    for (Eigen::Vector3d const& point : BodyPoints(body)) {
      Eigen::Vector3d& lowest = low.at(static_cast<size_t>(body.sphere));
      Eigen::Vector3d& highest = high.at(static_cast<size_t>(body.sphere));
      lowest = lowest.cwiseMin(point - reach);
      highest = highest.cwiseMax(point + reach);
    }
  }
  for (size_t sphere = 0; sphere < spheres.size(); ++sphere) {
    spheres.at(sphere).center = (low.at(sphere) + high.at(sphere)) / 2.0;
  }
  for (Body const& body : bodies) {
    if (body.localBox) {
      continue;
    }
    FrameSphere& sphere = spheres.at(static_cast<size_t>(body.sphere));
    for (Eigen::Vector3d const& point : BodyPoints(body)) {
      sphere.radius = std::max(sphere.radius, (point - sphere.center).norm() + body.local.radius);
    }
  }
  return spheres;
}

void CollisionPairs::FitSphere(
    std::vector<Body> const& bodies,
    int32_t index,
    FrameSphere& sphere) {
  Eigen::Vector3d low = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector3d high = -low;
  for (Body const& body : bodies) {
    if (body.sphere != index || body.localBox) {
      continue;
    }
    Eigen::Vector3d const reach = Eigen::Vector3d::Constant(body.local.radius);
    for (Eigen::Vector3d const* point : {&body.local.start, &body.local.end}) {
      low = low.cwiseMin(*point - reach);
      high = high.cwiseMax(*point + reach);
    }
  }
  sphere.center = (low + high) / 2.0;
  sphere.radius = 0.0;
  for (Body const& body : bodies) {
    if (body.sphere != index || body.localBox) {
      continue;
    }
    for (Eigen::Vector3d const* point : {&body.local.start, &body.local.end}) {
      sphere.radius = std::max(sphere.radius, (*point - sphere.center).norm() + body.local.radius);
    }
  }
}

std::string CollisionPairs::Resolve(
    DiffIkCollisionConfig const& config,
    RobotModel const& model,
    CollisionPairs& out,
    bool closePairRows) {
  out._config = config;
  out._closePairRows = closePairRows;
  if (config.mode == DiffIkCollisionMode::Off) {
    return {};
  }
  std::vector<Body>& bodies = out._bodies;
  CollisionGeometry const& geometry = config.geometry;
  for (CollisionBody const& body : geometry.bodies) {
    Body& resolved = bodies.emplace_back();
    resolved.local = {.start = body.start, .end = body.end, .radius = body.radius};
    if (body.shape == CollisionShape::Box) {
      resolved.localBox = OrientedBox{
          .center = body.start,
          .rotation = body.rotation.toRotationMatrix(),
          .halfExtents = body.halfExtents};
      resolved.worldBox = resolved.localBox;
    }
    resolved.declared = resolved.local;
    resolved.declaredBox = resolved.localBox;
    resolved.jacobian.setZero(6, model.ControlledCount());
    resolved.passiveJacobian.setZero(6, model.PassiveCount());
    resolved.linearNorms.setZero(model.ControlledCount());
    resolved.angularNorms.setZero(model.ControlledCount());
    resolved.extent = 0.5 * (body.end - body.start).norm() + body.radius;
    if (body.frame != kWorldFrame) {
      resolved.frame = model.FindFrame(body.frame);
      if (!resolved.frame) {
        return "Unknown frame '" + body.frame + "' of collision body '" + body.name + "'";
      }
    }
  }
  // Each body's passive (at most one hand's) and controlled columns: those of the joints supporting
  // its frame.
  pinocchio::Model const& pin = model.PinocchioModel();
  std::vector<std::string> const& passiveNames = model.PassiveJointNames();
  std::vector<std::string> const& controlledNames = model.ControlledJointNames();
  for (Body& body : bodies) {
    if (!body.frame) {
      continue;
    }
    std::vector<pinocchio::JointIndex> const& support =
        pin.supports[pin.frames[*body.frame].parentJoint];
    int32_t first = -1;
    int32_t last = -1;
    for (size_t column = 0; column < passiveNames.size(); ++column) {
      pinocchio::JointIndex const joint = pin.getJointId(passiveNames[column]);
      if (std::ranges::find(support, joint) != support.end()) {
        first = first < 0 ? static_cast<int32_t>(column) : first;
        last = static_cast<int32_t>(column);
      }
    }
    body.passiveBegin = std::max(first, 0);
    body.passiveCount = first < 0 ? 0 : last - first + 1;
    first = -1;
    last = -1;
    for (size_t column = 0; column < controlledNames.size(); ++column) {
      pinocchio::JointIndex const joint = pin.getJointId(controlledNames[column]);
      if (std::ranges::find(support, joint) != support.end()) {
        first = first < 0 ? static_cast<int32_t>(column) : first;
        last = static_cast<int32_t>(column);
      }
    }
    body.controlledBegin = std::max(first, 0);
    body.controlledCount = first < 0 ? 0 : last - first + 1;
  }
  auto const find = [&geometry](std::string const& name) -> std::optional<int32_t> {
    for (size_t index = 0; index < geometry.bodies.size(); ++index) {
      if (geometry.bodies[index].name == name) {
        return static_cast<int32_t>(index);
      }
    }
    return std::nullopt;
  };
  std::set<std::pair<int32_t, int32_t>> seen;
  // Frames by index, the world as -1.
  auto const frameKey = [&](int32_t body) -> int64_t {
    return bodies[body].frame ? static_cast<int64_t>(*bodies[body].frame) : -1;
  };
  std::map<std::pair<int64_t, int64_t>, int32_t> frameIndex;
  for (CollisionPair const& pair : geometry.pairs) {
    std::optional<int32_t> const first = find(pair.first);
    std::optional<int32_t> const second = find(pair.second);
    std::string const name = "DiffIk collision pair (" + pair.first + ", " + pair.second + ")";
    if (!first || !second) {
      return name + " names an unknown body";
    }
    if (*first < 0 || *second < 0 || static_cast<size_t>(*first) >= bodies.size() ||
        static_cast<size_t>(*second) >= bodies.size()) {
      return name + " names an unknown body";
    }
    // Bodies on one frame never move apart, so their row could only take a slot from a real pair.
    if (bodies.at(static_cast<size_t>(*first)).frame ==
        bodies.at(static_cast<size_t>(*second)).frame) {
      return name + " has both bodies on one frame";
    }
    if (!seen.insert(std::minmax(*first, *second)).second) {
      return name + " repeats";
    }
    Pair& resolved = out._pairs.emplace_back();
    resolved.first = *first;
    resolved.second = *second;
    // Without rowPerFramePair, every pair is its own group: the pair's index is a unique key.
    auto const key = config.rowPerFramePair
        ? std::pair<int64_t, int64_t>(std::minmax(frameKey(*first), frameKey(*second)))
        : std::pair<int64_t, int64_t>(-2, static_cast<int64_t>(out._pairs.size()) - 1);
    auto const [entry, added] =
        frameIndex.try_emplace(key, static_cast<int32_t>(out._framePairs.size()));
    if (added) {
      out._framePairs.emplace_back();
    }
    resolved.framePair = entry->second;
    ++out._framePairs.at(static_cast<size_t>(entry->second)).pairCount;
  }
  out._spheres = FrameSpheres(bodies);
  out._measuredBodies = bodies;
  out._measuredSpheres = out._spheres;
  out._queryBodies = bodies;
  out._querySpheres = out._spheres;
  // With closePairRows, room for the largest frame pair's body pairs, still at most maxActivePairs.
  int32_t largest = 0;
  for (FramePair const& framePair : out._framePairs) {
    largest = std::max(largest, framePair.pairCount);
  }
  out._rowCount = std::min<Eigen::Index>(
      config.maxActivePairs,
      std::max<Eigen::Index>(
          static_cast<Eigen::Index>(out._framePairs.size()), closePairRows ? largest : 0));
  int32_t begin = 0;
  for (FramePair& framePair : out._framePairs) {
    framePair.begin = begin;
    begin += framePair.pairCount;
  }
  out._framePairPairs.assign(out._pairs.size(), -1);
  std::vector<int32_t> filled(out._framePairs.size(), 0);
  for (size_t index = 0; index < out._pairs.size(); ++index) {
    auto const framePair = static_cast<size_t>(out._pairs[index].framePair);
    size_t const member = static_cast<size_t>(out._framePairs.at(framePair).begin) +
        static_cast<size_t>(filled.at(framePair)++);
    out._framePairPairs.at(member) = static_cast<int32_t>(index);
  }
  out._candidates.resize(out._pairs.size());
  size_t const keys = closePairRows ? out._pairs.size() : out._framePairs.size();
  out._keySlots.assign(keys, -1);
  out._keySelected.assign(keys, 0);
  out._slotKeys.assign(static_cast<size_t>(out._rowCount), -1);
  out._selected.reserve(static_cast<size_t>(out._rowCount));
  out._freedSlots.reserve(static_cast<size_t>(out._rowCount));
  out._farPairs.reserve(out._framePairs.size());
  out._shared.reserve(out._pairs.size());
  out._bounds.assign(out._pairs.size(), 0.0);
  return {};
}

/* Places every body, and with culling every frame sphere, at a workspace's configuration. */
void CollisionPairs::PlaceBodies(
    ModelWorkspace const& at,
    std::vector<Body>& placed,
    std::vector<FrameSphere>& spheres) const {
  for (Body& body : placed) {
    body.jacobianCurrent = false;
    body.biasCurrent = false;
    body.twistCurrent = false;
    body.normsCurrent = false;
    if (!body.frame) {
      body.world = body.local;
      continue;
    }
    pinocchio::SE3 const& pose = at.FramePose(*body.frame);
    body.world = {
        .start = pose.act(body.local.start),
        .end = pose.act(body.local.end),
        .radius = body.local.radius};
    body.origin = pose.translation();
    if (body.localBox) {
      body.worldBox = OrientedBox{
          .center = body.world.start,
          .rotation = pose.rotation() * body.localBox->rotation,
          .halfExtents = body.localBox->halfExtents};
    }
  }
  if (_config.cullByFrameSpheres) {
    for (FrameSphere& sphere : spheres) {
      sphere.world = sphere.frame ? at.FramePose(*sphere.frame).act(sphere.center) : sphere.center;
    }
  }
}

/* A lower bound on a pair's gap: between its frames' spheres, or from the other body's frame
 * sphere to the box. */
double CollisionPairs::CullBound(
    Body const& first,
    Body const& second,
    std::vector<FrameSphere> const& spheres) {
  if (first.worldBox || second.worldBox) {
    FrameSphere const& other = spheres[first.worldBox ? second.sphere : first.sphere];
    return SphereBoxDistance(
        other.world, other.radius, first.worldBox ? *first.worldBox : *second.worldBox);
  }
  FrameSphere const& a = spheres[first.sphere];
  FrameSphere const& b = spheres[second.sphere];
  return (a.world - b.world).norm() - a.radius - b.radius;
}

void CollisionPairs::MeasurePair(Pair& pair, DiffIkCollisionDiagnostics& collision) {
  Body const& first = _bodies[pair.first];
  Body const& second = _bodies[pair.second];
  Eigen::Vector3d const fallback =
      pair.hasNormal ? pair.distance.normal : Eigen::Vector3d(first.origin - second.origin);
  pair.atMeasured = false;
  if (_config.rowsAtMeasured) {
    pair.distance = BodyDistance(first, second, fallback);
    PrimitiveDistance const measuredDistance =
        BodyDistance(_measuredBodies[pair.first], _measuredBodies[pair.second], fallback);
    _work.distances += 2;
    pair.gap = pair.distance.distance;
    if (measuredDistance.distance < pair.gap) {
      pair.gap = measuredDistance.distance;
      pair.atMeasured = true;
    }
  } else {
    pair.distance = BodyDistance(first, second, fallback);
    ++_work.distances;
    pair.gap = pair.distance.distance;
  }
  pair.hasNormal = true;
  collision.degenerateNormal = collision.degenerateNormal || pair.distance.degenerate;
  collision.minDistance = std::min(collision.minDistance, pair.gap);
}

void CollisionPairs::Measure(
    ModelWorkspace const& commanded,
    ModelWorkspace const& measured,
    DiffIkCollisionDiagnostics& collision) {
  _work = {};
  PlaceBodies(commanded, _bodies, _spheres);
  PlaceBodies(measured, _measuredBodies, _measuredSpheres);
  // The tracking monitor: how far any body is from where q_d puts it.
  collision.trackingError = 0.0;
  for (size_t index = 0; index < _bodies.size(); ++index) {
    collision.trackingError = std::max(
        {collision.trackingError,
         (_bodies[index].world.start - _measuredBodies[index].world.start).norm(),
         (_bodies[index].world.end - _measuredBodies[index].world.end).norm()});
  }
  collision.trackingExceedsSafety = collision.trackingError > _config.safetyDistance;
  bool const cull = _config.cullByFrameSpheres;
  bool const both = _config.rowsAtMeasured;
  double const reach =
      _config.fastApproachRows ? _config.fastApproachDistance : _config.influenceDistance;
  collision.minDistance = std::numeric_limits<double>::infinity();
  collision.degenerateNormal = false;
  // A pair whose frame pair has another pair measured closer than its lower bound cannot be the
  // frame pair's closest, the only one Select and FarPairs read: it is left unmeasured, as culled.
  // Each frame pair's pair with the smallest bound is measured first.
  _shared.clear();
  for (FramePair& framePair : _framePairs) {
    framePair.first = -1;
    framePair.unculled = 0;
    framePair.best = std::numeric_limits<double>::infinity();
  }
  for (size_t index = 0; index < _pairs.size(); ++index) {
    Pair& pair = _pairs[index];
    Body const& first = _bodies[pair.first];
    Body const& second = _bodies[pair.second];
    if (cull && CullBound(first, second, _spheres) >= reach &&
        (!both ||
         CullBound(_measuredBodies[pair.first], _measuredBodies[pair.second], _measuredSpheres) >=
             reach)) {
      // Not measured; the stale normal stays for the fallback.
      pair.distance.distance = std::numeric_limits<double>::infinity();
      pair.gap = pair.distance.distance;
      continue;
    }
    FramePair& framePair = _framePairs[pair.framePair];
    if (framePair.pairCount == 1) {
      MeasurePair(pair, collision);
      continue;
    }
    ++framePair.unculled;
    _shared.push_back(static_cast<int32_t>(index));
  }
  // Bounds only where two or more pairs of a frame pair are left; a lone one is measured first.
  for (int32_t const index : _shared) {
    Pair const& pair = _pairs[index];
    FramePair& framePair = _framePairs[pair.framePair];
    if (framePair.unculled == 1) {
      framePair.first = index;
      continue;
    }
    double bound = PairBound(_bodies[pair.first], _bodies[pair.second]);
    if (both) {
      bound = std::min(bound, PairBound(_measuredBodies[pair.first], _measuredBodies[pair.second]));
    }
    _bounds[index] = bound;
    if (framePair.first < 0 || bound < _bounds[framePair.first]) {
      framePair.first = index;
    }
  }
  for (int32_t const index : _shared) {
    FramePair& framePair = _framePairs[_pairs[index].framePair];
    if (framePair.first == index) {
      MeasurePair(_pairs[index], collision);
      framePair.best = _pairs[index].gap;
    }
  }
  for (int32_t const index : _shared) {
    Pair& pair = _pairs[index];
    FramePair& framePair = _framePairs[pair.framePair];
    if (framePair.first == index) {
      continue;
    }
    double const bound = _bounds[index];
    double const radii = _bodies[pair.first].world.radius + _bodies[pair.second].world.radius;
    // With closePairRows every pair that may be within phi_i is measured, for its own row.
    if (bound > framePair.best + kBoundSlack && bound > kBoundCoreSeparation - radii &&
        (!_closePairRows || bound >= _config.influenceDistance)) {
      pair.distance.distance = std::numeric_limits<double>::infinity();
      pair.gap = pair.distance.distance;
      ++_work.pairsBounded;
      continue;
    }
    MeasurePair(pair, collision);
    framePair.best = std::min(framePair.best, pair.gap);
  }
  collision.marginViolated = collision.minDistance < _config.safetyDistance;
  for (FramePair& framePair : _framePairs) {
    framePair.closest = -1;
  }
  for (size_t index = 0; index < _pairs.size(); ++index) {
    FramePair& framePair = _framePairs[_pairs[index].framePair];
    if (framePair.closest < 0 || _pairs[index].gap < _pairs[framePair.closest].gap) {
      framePair.closest = static_cast<int32_t>(index);
    }
  }
  _farPairs.clear();
  if (_config.fastApproachRows) {
    for (FramePair const& framePair : _framePairs) {
      Pair& closest = _pairs[framePair.closest];
      closest.approach = 0.0;
      closest.admitted = false;
      if (closest.gap >= _config.influenceDistance && closest.gap < _config.fastApproachDistance) {
        _farPairs.push_back(framePair.closest);
      }
    }
  }
}

/* A frame pair takes part in the selection: within phi_i, or beyond it and admitted. */
bool CollisionPairs::Candidate(int32_t framePair) const {
  Pair const& pair = _pairs[_framePairs[framePair].closest];
  if (pair.gap < _config.influenceDistance) {
    return true;
  }
  return _config.fastApproachRows && pair.gap < _config.fastApproachDistance && pair.admitted;
}

std::vector<CollisionPairs::Selected> const& CollisionPairs::Select(
    DiffIkCollisionDiagnostics& collision) {
  size_t frameRows = 0;
  for (size_t index = 0; index < _framePairs.size(); ++index) {
    if (Candidate(static_cast<int32_t>(index))) {
      _candidates[frameRows++] = _framePairs[index].closest;
    }
  }
  // Each candidate frame pair's closest ranks ahead of every fill row, so the fill takes only rows
  // no frame pair needs.
  size_t close = frameRows;
  for (size_t index = 0; _closePairRows && index < frameRows; ++index) {
    FramePair const& framePair = _framePairs[_pairs[_candidates[index]].framePair];
    for (int32_t member = 0; member < framePair.pairCount; ++member) {
      int32_t const pair =
          _framePairPairs[static_cast<size_t>(framePair.begin) + static_cast<size_t>(member)];
      if (pair != framePair.closest && _pairs[pair].gap < _config.influenceDistance) {
        _candidates[close++] = pair;
      }
    }
  }
  size_t const used = std::min(close, static_cast<size_t>(_rowCount));
  auto const at = [this](size_t index) {
    return _candidates.begin() + static_cast<std::ptrdiff_t>(index);
  };
  auto const closer = [this](int32_t left, int32_t right) {
    return _pairs[left].gap < _pairs[right].gap;
  };
  std::partial_sort(at(0), at(std::min(used, frameRows)), at(frameRows), closer);
  if (used > frameRows) {
    std::partial_sort(at(frameRows), at(used), at(close), closer);
  }
  // Rows that stay selected keep their slots; the others free theirs for the newly selected.
  std::ranges::fill(_keySelected, 0);
  for (FramePair& framePair : _framePairs) {
    framePair.hadRow = false;
  }
  for (size_t index = 0; index < used; ++index) {
    _keySelected[static_cast<size_t>(RowKey(_candidates[index]))] = 1;
    _framePairs[_pairs[_candidates[index]].framePair].hadRow = true;
  }
  _freedSlots.clear();
  for (size_t slot = 0; slot < _slotKeys.size(); ++slot) {
    int32_t const key = _slotKeys[slot];
    if (key >= 0 && _keySelected[static_cast<size_t>(key)] == 0) {
      _keySlots[static_cast<size_t>(key)] = -1;
      _slotKeys[slot] = -1;
      _freedSlots.push_back(static_cast<int32_t>(slot));
    }
  }
  _selected.clear();
  size_t freeSlot = 0;
  for (size_t index = 0; index < used; ++index) {
    int32_t const pair = _candidates[index];
    int32_t& slot = _keySlots[static_cast<size_t>(RowKey(pair))];
    bool const newSlot = slot < 0;
    if (newSlot) {
      while (_slotKeys[freeSlot] >= 0) {
        ++freeSlot;
      }
      slot = static_cast<int32_t>(freeSlot);
      _slotKeys[freeSlot] = RowKey(pair);
    }
    _selected.push_back({pair, slot, newSlot});
  }
  collision.activePairs = static_cast<int32_t>(used);
  collision.fastApproachPairs = static_cast<int32_t>(std::count_if(
      _candidates.begin(),
      _candidates.begin() + static_cast<std::ptrdiff_t>(used),
      [this](int32_t pair) { return _pairs[pair].gap >= _config.influenceDistance; }));
  collision.pairsDropped = static_cast<int32_t>(close - used);
  collision.droppedBelowSafety = static_cast<int32_t>(std::count_if(
      _candidates.begin() + static_cast<std::ptrdiff_t>(used),
      _candidates.begin() + static_cast<std::ptrdiff_t>(close),
      [this](int32_t pair) { return _pairs[pair].gap < _config.safetyDistance; }));
  return _selected;
}

void CollisionPairs::ForgetSlots() {
  std::ranges::fill(_slotKeys, -1);
  std::ranges::fill(_keySlots, -1);
  for (FramePair& framePair : _framePairs) {
    framePair.hadRow = false;
  }
}

void CollisionPairs::ForgetNormals() {
  for (Pair& pair : _pairs) {
    pair.hasNormal = false;
  }
}

std::optional<int32_t> CollisionPairs::FindBody(std::string_view name) const {
  std::vector<CollisionBody> const& declared = _config.geometry.bodies;
  for (size_t index = 0; index < _bodies.size() && index < declared.size(); ++index) {
    if (declared[index].name == name) {
      return static_cast<int32_t>(index);
    }
  }
  return std::nullopt;
}

bool CollisionPairs::SetBodyPose(int32_t index, pinocchio::SE3 const& pose) {
  if (index < 0 || static_cast<size_t>(index) >= _bodies.size() ||
      _bodies[static_cast<size_t>(index)].frame || !pose.translation().allFinite() ||
      !pose.rotation().allFinite()) {
    return false;
  }
  for (std::vector<Body>* placed : {&_bodies, &_measuredBodies}) {
    Body& body = (*placed)[static_cast<size_t>(index)];
    body.local = {
        .start = pose.act(body.declared.start),
        .end = pose.act(body.declared.end),
        .radius = body.declared.radius};
    body.world = body.local;
    if (body.declaredBox) {
      body.localBox = OrientedBox{
          .center = body.local.start,
          .rotation = pose.rotation() * body.declaredBox->rotation,
          .halfExtents = body.declaredBox->halfExtents};
      body.worldBox = body.localBox;
    }
  }
  int32_t const sphere = _bodies[static_cast<size_t>(index)].sphere;
  FitSphere(_bodies, sphere, _spheres[static_cast<size_t>(sphere)]);
  FitSphere(_measuredBodies, sphere, _measuredSpheres[static_cast<size_t>(sphere)]);
  return true;
}

void CollisionPairs::DistancesAt(ModelWorkspace const& at, std::vector<double>& out) {
  for (size_t index = 0; index < _bodies.size(); ++index) {
    Body const& now = _bodies[index];
    Body& query = _queryBodies[index];
    query.local = now.local;
    query.localBox = now.localBox;
    query.worldBox = now.worldBox;
  }
  PlaceBodies(at, _queryBodies, _querySpheres);
  out.resize(_pairs.size());
  for (size_t index = 0; index < _pairs.size(); ++index) {
    Body const& first = _queryBodies[_pairs[index].first];
    Body const& second = _queryBodies[_pairs[index].second];
    out[index] = BodyDistance(first, second, first.origin - second.origin).distance;
  }
}

std::vector<std::pair<std::string, std::string>> CollisionPairs::PairNames() const {
  std::vector<CollisionBody> const& declared = _config.geometry.bodies;
  std::vector<std::pair<std::string, std::string>> names;
  names.reserve(_pairs.size());
  for (Pair const& pair : _pairs) {
    names.emplace_back(declared[pair.first].name, declared[pair.second].name);
  }
  return names;
}

void CollisionPairs::Witnesses(Pair const& pair, Eigen::Vector3d& first, Eigen::Vector3d& second)
    const {
  PrimitiveDistance const& distance = pair.distance;
  first = distance.closestA - _bodies[pair.first].world.radius * distance.normal;
  second = distance.closestB + _bodies[pair.second].world.radius * distance.normal;
}

void CollisionPairs::PointJacobian(
    ModelWorkspace& commanded,
    int32_t index,
    Eigen::Vector3d const& point,
    Eigen::Ref<Eigen::Matrix3Xd> controlled,
    Eigen::Ref<Eigen::Matrix3Xd> passive) {
  Body& body = _bodies[index];
  if (!body.frame) {
    controlled.setZero();
    passive.setZero();
    return;
  }
  ++_work.pointJacobians;
  if (!body.jacobianCurrent) {
    commanded.FrameJacobian(*body.frame, body.jacobian, body.passiveJacobian);
    body.jacobianCurrent = true;
    ++_work.frameJacobians;
  }
  // LOCAL_WORLD_ALIGNED: J_v is the frame origin's velocity, so J_P = J_v - [p - p_frame]x J_w.
  Eigen::Matrix3d const skew = pinocchio::skew(Eigen::Vector3d(point - body.origin));
  controlled = body.jacobian.topRows<3>();
  controlled.noalias() -= skew * body.jacobian.bottomRows<3>();
  // Outside the frame's supporting joints the Jacobian's columns are zero, and so are these.
  passive.setZero();
  if (body.passiveCount > 0) {
    auto block = passive.middleCols(body.passiveBegin, body.passiveCount);
    block = body.passiveJacobian.topRows<3>().middleCols(body.passiveBegin, body.passiveCount);
    block.noalias() -= skew *
        body.passiveJacobian.bottomRows<3>().middleCols(body.passiveBegin, body.passiveCount);
  }
}

void CollisionPairs::PointJacobian(
    ModelWorkspace& commanded,
    int32_t index,
    Eigen::Vector3d const& point,
    Eigen::Ref<Eigen::Matrix3Xd> controlled) {
  Body& body = _bodies[index];
  if (!body.frame) {
    controlled.setZero();
    return;
  }
  ++_work.pointJacobians;
  if (!body.jacobianCurrent) {
    commanded.FrameJacobian(*body.frame, body.jacobian, body.passiveJacobian);
    body.jacobianCurrent = true;
    ++_work.frameJacobians;
  }
  Eigen::Matrix3d const skew = pinocchio::skew(Eigen::Vector3d(point - body.origin));
  controlled.setZero();
  if (body.controlledCount > 0) {
    auto block = controlled.middleCols(body.controlledBegin, body.controlledCount);
    block = body.jacobian.topRows<3>().middleCols(body.controlledBegin, body.controlledCount);
    block.noalias() -=
        skew * body.jacobian.bottomRows<3>().middleCols(body.controlledBegin, body.controlledCount);
  }
}

void CollisionPairs::AddNormalRate(
    ModelWorkspace& commanded,
    int32_t index,
    Eigen::Vector3d const& point,
    Eigen::Vector3d const& direction,
    Eigen::Ref<Eigen::VectorXd> rate,
    Eigen::Ref<Eigen::VectorXd> scale) {
  Body& body = _bodies[index];
  if (!body.frame || body.controlledCount == 0) {
    return;
  }
  if (!body.jacobianCurrent) {
    commanded.FrameJacobian(*body.frame, body.jacobian, body.passiveJacobian);
    body.jacobianCurrent = true;
    ++_work.frameJacobians;
  }
  Eigen::Vector3d const offset = point - body.origin;
  Eigen::Vector3d const moment = direction.cross(offset);
  double const distance = offset.norm();
  Eigen::Index const end = body.controlledBegin + body.controlledCount;
  for (Eigen::Index column = body.controlledBegin; column < end; ++column) {
    auto const j = body.jacobian.col(column);
    if (!body.normsCurrent) {
      body.linearNorms[column] = std::abs(j[0]) + std::abs(j[1]) + std::abs(j[2]);
      body.angularNorms[column] = std::abs(j[3]) + std::abs(j[4]) + std::abs(j[5]);
    }
    rate[column] += direction[0] * j[0] + direction[1] * j[1] + direction[2] * j[2] -
        (moment[0] * j[3] + moment[1] * j[4] + moment[2] * j[5]);
    scale[column] += body.linearNorms[column] + distance * body.angularNorms[column];
  }
  body.normsCurrent = true;
}

Eigen::Vector3d CollisionPairs::PointVelocity(
    ModelWorkspace const& commanded,
    int32_t index,
    Eigen::Vector3d const& point) {
  Body& body = _bodies[index];
  if (!body.frame) {
    return Eigen::Vector3d::Zero();
  }
  if (!body.twistCurrent) {
    body.twist = commanded.FrameVelocity(*body.frame);
    body.twistCurrent = true;
  }
  return body.twist.head<3>() + body.twist.tail<3>().cross(point - body.origin);
}

Eigen::Vector3d CollisionPairs::PointKinematics(
    ModelWorkspace& commanded,
    int32_t index,
    Eigen::Vector3d const& point,
    Eigen::VectorXd const& velocity,
    Eigen::VectorXd const& passiveVelocity,
    Eigen::Ref<Eigen::Matrix3Xd> controlled,
    Eigen::Ref<Eigen::Matrix3Xd> passive) {
  PointJacobian(commanded, index, point, controlled, passive);
  Body& body = _bodies[index];
  if (!body.frame) {
    return Eigen::Vector3d::Zero();
  }
  if (!body.biasCurrent) {
    body.bias = commanded.FrameBiasAcceleration(*body.frame);
    body.angularVelocity = body.jacobian.bottomRows<3>() * velocity +
        body.passiveJacobian.bottomRows<3>() * passiveVelocity;
    body.biasCurrent = true;
  }
  Eigen::Vector3d const r = point - body.origin;
  Eigen::Vector3d const& omega = body.angularVelocity;
  return body.bias.head<3>() + body.bias.tail<3>().cross(r) + omega.cross(omega.cross(r));
}

} // namespace superdex::control
