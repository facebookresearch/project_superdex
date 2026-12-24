/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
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

// Portions adapted from mjlab_hand (https://github.com/ruoyiqiao/mjlab_hand, commit 28427c4),
// src/mjlab_hand/palm_tasks.py (SpinCommand), licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0).
// mjlab_hand's NOTICE: "mjlab_hand, Copyright 2026 Ruoyi Qiao".
// Modified by Meta Platforms, Inc. and affiliates.

#include "dexhand_components.h"

#include <superdex_lab/component.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

constexpr std::string_view kPairSpin = "pair_spin";
constexpr std::string_view kDirectionKey = "direction";
// How far above the rest point the spin-direction indicator sits (m), clear of the balls.
constexpr double kIndicatorHeight = 0.06;

using Vec3 = std::array<double, 3>;

Vec3 Read(mochi::Span<float const> v) {
  return {v[0], v[1], v[2]};
}
Vec3 Sub(Vec3 const& a, Vec3 const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
double Dot(Vec3 const& a, Vec3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Vec3 Cross(Vec3 const& a, Vec3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double Norm(Vec3 const& a) {
  return std::sqrt(Dot(a, a));
}
Vec3 Scaled(Vec3 const& a, double s) {
  return {a[0] * s, a[1] * s, a[2] * s};
}

} // namespace

namespace dexhand {
namespace {

/* pair_spin's params (see dexhand_components.h). */
struct PairSpinParams {
  std::vector<std::string> objects;
  std::optional<double> maxRate;
  std::optional<double> dropRadius;
  std::optional<double> dropBelow;
  std::optional<double> minPlanarSeparation;
  std::optional<double> directionBalanceMax;
  std::optional<double> directionBalanceDecay;
  std::optional<bool> balanceNewTurnsOnly;
  std::optional<double> stackedPlanar;
  std::optional<double> stackedVertical;

  MOCHI_STRUCT_BEGIN(superdex::lab::dexhand::PairSpinParams)
  MOCHI_FIELD(objects)
  MOCHI_FIELD(maxRate)
  MOCHI_FIELD(dropRadius)
  MOCHI_FIELD(dropBelow)
  MOCHI_FIELD(minPlanarSeparation)
  MOCHI_FIELD(directionBalanceMax)
  MOCHI_FIELD(directionBalanceDecay)
  MOCHI_FIELD(balanceNewTurnsOnly)
  MOCHI_FIELD(stackedPlanar)
  MOCHI_FIELD(stackedVertical)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace dexhand

namespace {

double NewTurnRate(double turns, double dt, double guarded, double& furthest) {
  double const advance = std::max(0.0, turns - furthest);
  furthest = std::max(furthest, turns);
  return dt > 0.0 ? std::min(std::max(0.0, guarded), advance * (2.0 * std::numbers::pi) / dt) : 0.0;
}

class PairSpin final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<dexhand::PairSpinParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.objects.size() != 2 || !p.maxRate || !(*p.maxRate > 0.0) || !p.dropRadius ||
        !(*p.dropRadius > 0.0) || !p.dropBelow || !(*p.dropBelow > 0.0)) {
      ctx.Fail("needs two objects and a maxRate, dropRadius and dropBelow, each above 0");
      return nullptr;
    }
    if (p.minPlanarSeparation && !(*p.minPlanarSeparation >= 0.0)) {
      ctx.Fail("minPlanarSeparation must be at least 0");
      return nullptr;
    }
    if (p.directionBalanceMax && !(*p.directionBalanceMax >= 1.0)) {
      ctx.Fail("directionBalanceMax must be at least 1");
      return nullptr;
    }
    if (p.directionBalanceDecay &&
        (!p.directionBalanceMax || !(*p.directionBalanceDecay >= 0.0) ||
         !(*p.directionBalanceDecay < 1.0))) {
      ctx.Fail("directionBalanceDecay needs directionBalanceMax and must be in [0, 1)");
      return nullptr;
    }
    if (p.balanceNewTurnsOnly.value_or(false) && !p.directionBalanceMax) {
      ctx.Fail("balanceNewTurnsOnly needs directionBalanceMax");
      return nullptr;
    }
    if (p.stackedPlanar.has_value() != p.stackedVertical.has_value() ||
        (p.stackedPlanar && (!(*p.stackedPlanar > 0.0) || !(*p.stackedVertical >= 0.0)))) {
      ctx.Fail("needs both stackedPlanar (above 0) and stackedVertical (at least 0), or neither");
      return nullptr;
    }
    auto spin = std::make_unique<PairSpin>();
    spin->_maxRate = *p.maxRate;
    spin->_dropRadius = *p.dropRadius;
    spin->_dropBelow = *p.dropBelow;
    spin->_minPlanarSeparation = p.minPlanarSeparation.value_or(0.0);
    spin->_balanceMax = p.directionBalanceMax.value_or(1.0);
    spin->_balanceDecay = p.directionBalanceDecay.value_or(kDefaultBalanceDecay);
    spin->_balanceNewTurnsOnly = p.balanceNewTurnsOnly.value_or(false);
    spin->_stacked = p.stackedPlanar.has_value();
    spin->_stackedPlanar = p.stackedPlanar.value_or(0.0);
    spin->_stackedVertical = p.stackedVertical.value_or(0.0);
    for (std::size_t i = 0; i < 2; ++i) {
      (void)ctx.Object(p.objects[i]); // Refuses a robot's part, which may be in another frame.
      spin->_positions[i] =
          ctx.Feature(names::FeatureOf(p.objects[i], names::kTranslationFromBase));
    }
    spin->_gravity = ctx.Feature(names::kGravityFromBase);
    spin->_directionKey = ctx.Random(kDirectionKey);
    spin->_directionOut = ctx.Output("direction", 1);
    spin->_rateOut = ctx.Output("rate", 1);
    spin->_turnsOut = ctx.Output("turns", 1);
    spin->_centerOut = ctx.Output("center_distance", 1);
    spin->_droppedOut = ctx.Output("dropped", 1);
    spin->_relativeOut = ctx.Output("relative_positions", 6);
    spin->_restOut = ctx.Output("rest", 7, /*isPose*/ true);
    spin->_indicatorOut = ctx.Output("indicator", 7, /*isPose*/ true);
    spin->_guardedRateOut = ctx.Output("guarded_rate", 1);
    spin->_balancedRateOut = ctx.Output("balanced_rate", 1);
    spin->_stackedOut = ctx.Output("stacked", 1);
    return ctx.Failed() ? nullptr : std::move(spin);
  }

  void Reset(StepContext& ctx) override {
    FoldEpisodeIntoBalance();
    uint64_t state = ctx.Random(_directionKey, 0);
    _direction = robotics::Uniform(state, 0.0, 1.0) < 0.5 ? 1.0 : -1.0;
    _balanceWeight = BalanceWeight();

    Vec3 const gravity = Read(ctx.Feature(_gravity));
    double const g = Norm(gravity);
    _up = g > 0.0 ? Scaled(gravity, -1.0 / g) : Vec3{0.0, 0.0, 1.0};
    // Any unit vector in the palm plane: the base axis least along the normal, made orthogonal.
    int least = 0;
    for (int i = 1; i < 3; ++i) {
      if (std::abs(_up[i]) < std::abs(_up[least])) {
        least = i;
      }
    }
    Vec3 axis{};
    axis[least] = 1.0;
    Vec3 const along = Sub(axis, Scaled(_up, Dot(axis, _up)));
    _along = Scaled(along, 1.0 / Norm(along));
    _across = Cross(_up, _along);

    ctx.Output(_directionOut)[0] = static_cast<float>(_direction);
    Anchor(ctx);
  }

  void Settled(StepContext& ctx) override {
    Anchor(ctx);
  }

  void Sense(StepContext& ctx) override {
    auto const [a, b] = Positions(ctx);
    double const heading = Heading(a, b);
    double const turn = std::remainder(heading - _heading, 2.0 * std::numbers::pi); // in [-pi, pi]
    _heading = heading;
    double const progress = _direction * turn;
    _turns += progress / (2.0 * std::numbers::pi);
    double const dt = ctx.Dt();
    double const rate = dt > 0.0 ? std::clamp(progress / dt, -_maxRate, _maxRate) : 0.0;
    double const guarded = Guarded(a, b, rate);
    _balanceScore =
        _balanceNewTurnsOnly ? NewTurnRate(_turns, dt, guarded, _furthestTurns) : guarded;
    _episodeGuardedSum += _balanceScore;
    ++_episodeSteps;
    Write(ctx, a, b, rate);
  }

 private:
  static constexpr double kDefaultBalanceDecay = 0.9;
  // Added to both directions' means in the balance ratio (rad/s), so a direction near 0 cannot
  // drive the ratio up alone.
  static constexpr double kBalanceFloor = 0.1;

  [[nodiscard]] static int DirectionIndex(double direction) {
    return direction > 0.0 ? 0 : 1;
  }

  /* Folds the ending episode's mean guarded rate into its direction's moving average. */
  void FoldEpisodeIntoBalance() {
    if (_episodeSteps > 0) {
      double const mean = _episodeGuardedSum / _episodeSteps;
      int const i = DirectionIndex(_direction);
      _directionMean[i] = _directionSeen[i]
          ? _balanceDecay * _directionMean[i] + (1.0 - _balanceDecay) * mean
          : mean;
      _directionSeen[i] = true;
    }
    _episodeGuardedSum = 0.0;
    _episodeSteps = 0;
  }

  /* The episode's balanced_rate factor: the other direction's mean guarded rate over this
     direction's (each floored at 0, plus kBalanceFloor), clamped to [1, directionBalanceMax]; 1
     until both directions have a mean. */
  [[nodiscard]] double BalanceWeight() const {
    int const self = DirectionIndex(_direction);
    int const other = 1 - self;
    if (!(_balanceMax > 1.0) || !_directionSeen[self] || !_directionSeen[other]) {
      return 1.0;
    }
    double const ratio = (std::max(_directionMean[other], 0.0) + kBalanceFloor) /
        (std::max(_directionMean[self], 0.0) + kBalanceFloor);
    return std::clamp(ratio, 1.0, _balanceMax);
  }

  /* The balls' separation (m) in the palm plane. */
  [[nodiscard]] double PlanarSeparation(Vec3 const& a, Vec3 const& b) const {
    Vec3 const apart = Sub(b, a);
    return Norm(Sub(apart, Scaled(_up, Dot(apart, _up))));
  }

  [[nodiscard]] double Guarded(Vec3 const& a, Vec3 const& b, double rate) const {
    return PlanarSeparation(a, b) >= _minPlanarSeparation ? rate : 0.0;
  }

  [[nodiscard]] std::array<Vec3, 2> Positions(StepContext& ctx) const {
    return {Read(ctx.Feature(_positions[0])), Read(ctx.Feature(_positions[1]))};
  }

  /* The rest pose: the rest point, oriented by the episode's palm frame (x along, y across, z the
     palm normal), as a quaternion (x, y, z, w). */
  void WriteRest(StepContext& ctx) const {
    // Rotation matrix columns: along, across, up; m[row][col].
    double const m[3][3] = {
        {_along[0], _across[0], _up[0]},
        {_along[1], _across[1], _up[1]},
        {_along[2], _across[2], _up[2]}};
    std::array<double, 4> q{}; // x, y, z, w
    double const trace = m[0][0] + m[1][1] + m[2][2];
    if (trace > 0.0) {
      double const s = 2.0 * std::sqrt(trace + 1.0);
      q = {(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s};
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
      double const s = 2.0 * std::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]);
      q = {0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s};
    } else if (m[1][1] > m[2][2]) {
      double const s = 2.0 * std::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]);
      q = {(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s};
    } else {
      double const s = 2.0 * std::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]);
      q = {(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s};
    }
    mochi::Span<float> const rest = ctx.Output(_restOut);
    for (int i = 0; i < 3; ++i) {
      rest[i] = static_cast<float>(_rest[i]);
    }
    for (int i = 0; i < 4; ++i) {
      rest[3 + i] = static_cast<float>(q[i]);
    }
  }

  /* Starts the episode's measurement from the balls where they are now: the rest point at their
     centroid, the heading, and no turns yet. */
  void Anchor(StepContext& ctx) {
    auto const [a, b] = Positions(ctx);
    _rest = Scaled({a[0] + b[0], a[1] + b[1], a[2] + b[2]}, 0.5);
    _heading = Heading(a, b);
    _turns = 0.0;
    _furthestTurns = 0.0;
    _balanceScore = 0.0;
    WriteRest(ctx);
    WriteIndicator(ctx);
    Write(ctx, a, b, 0.0);
  }

  /* The heading (rad) of the vector from `a` to `b` in the palm plane. */
  [[nodiscard]] double Heading(Vec3 const& a, Vec3 const& b) const {
    Vec3 const v = Sub(b, a);
    return std::atan2(Dot(v, _across), Dot(v, _along));
  }

  /* The indicator pose: kIndicatorHeight above the rest point, its z axis along the commanded spin
     axis by the right-hand rule (the palm normal for counter-clockwise, against it for clockwise).
   */
  void WriteIndicator(StepContext& ctx) const {
    Vec3 const axis = Scaled(_up, _direction);
    // The shortest rotation taking +z to `axis`, (x, y, z, w); half a turn about x when opposite.
    std::array<double, 4> q{-axis[1], axis[0], 0.0, 1.0 + axis[2]};
    if (q[3] < 1e-9) {
      q = {1.0, 0.0, 0.0, 0.0};
    }
    double const n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    mochi::Span<float> const out = ctx.Output(_indicatorOut);
    for (int i = 0; i < 3; ++i) {
      out[i] = static_cast<float>(_rest[i] + kIndicatorHeight * _up[i]);
    }
    for (int i = 0; i < 4; ++i) {
      out[3 + i] = static_cast<float>(q[i] / n);
    }
  }

  /* Writes every output but direction, rest and indicator. */
  void Write(StepContext& ctx, Vec3 const& a, Vec3 const& b, double rate) const {
    ctx.Output(_rateOut)[0] = static_cast<float>(rate);
    double const guarded = Guarded(a, b, rate);
    ctx.Output(_guardedRateOut)[0] = static_cast<float>(guarded);
    ctx.Output(_balancedRateOut)[0] = static_cast<float>(_balanceScore * _balanceWeight);
    Vec3 const apart = Sub(b, a);
    bool const stacked = _stacked && PlanarSeparation(a, b) < _stackedPlanar &&
        std::abs(Dot(apart, _up)) >= _stackedVertical;
    ctx.Output(_stackedOut)[0] = stacked ? 1.0f : 0.0f;
    ctx.Output(_turnsOut)[0] = static_cast<float>(_turns);
    Vec3 const centroid = Scaled({a[0] + b[0], a[1] + b[1], a[2] + b[2]}, 0.5);
    ctx.Output(_centerOut)[0] = static_cast<float>(Norm(Sub(centroid, _rest)));
    bool dropped = false;
    mochi::Span<float> const relative = ctx.Output(_relativeOut);
    for (int k = 0; k < 2; ++k) {
      Vec3 const offset = Sub(k == 0 ? a : b, _rest);
      double const height = Dot(offset, _up);
      double const planar = Norm(Sub(offset, Scaled(_up, height)));
      dropped = dropped || planar > _dropRadius || height < -_dropBelow;
      for (int i = 0; i < 3; ++i) {
        relative[3 * k + i] = static_cast<float>(offset[i]);
      }
    }
    ctx.Output(_droppedOut)[0] = dropped ? 1.0f : 0.0f;
  }

  double _maxRate = 0.0;
  double _dropRadius = 0.0;
  double _dropBelow = 0.0;
  double _minPlanarSeparation = 0.0;
  double _balanceMax = 1.0;
  double _balanceDecay = kDefaultBalanceDecay;
  bool _balanceNewTurnsOnly = false;
  bool _stacked = false;
  double _stackedPlanar = 0.0;
  double _stackedVertical = 0.0;
  std::array<int, 2> _positions{-1, -1};
  int _gravity = -1;
  int _directionKey = -1;
  int _directionOut = -1;
  int _rateOut = -1;
  int _guardedRateOut = -1;
  int _balancedRateOut = -1;
  int _stackedOut = -1;
  int _turnsOut = -1;
  int _centerOut = -1;
  int _droppedOut = -1;
  int _relativeOut = -1;
  int _restOut = -1;
  int _indicatorOut = -1;
  // This episode's state.
  double _direction = 1.0;
  Vec3 _up{};
  Vec3 _along{};
  Vec3 _across{};
  Vec3 _rest{};
  double _heading = 0.0;
  double _turns = 0.0;
  double _furthestTurns = 0.0;
  double _balanceScore = 0.0;
  double _episodeGuardedSum = 0.0;
  int64_t _episodeSteps = 0;
  double _balanceWeight = 1.0;
  // Across this env's episodes: each direction's moving average of the episode mean guarded rate
  // (+1 first).
  std::array<double, 2> _directionMean{0.0, 0.0};
  std::array<bool, 2> _directionSeen{false, false};
};

} // namespace

void RegisterDexhandComponents(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = kPairSpin, .make = &PairSpin::Make});
}

} // namespace superdex::lab
