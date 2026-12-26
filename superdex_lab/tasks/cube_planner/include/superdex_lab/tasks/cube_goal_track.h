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

#include <superdex_lab/tasks/cube_math.h>
#include <superdex_lab/tasks/cube_plan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <vector>

namespace superdex::lab {

/// A 2x2 for CubeGoalTrack: eight corners, read relative to the first one.
struct Cube2Rules {
  using State = cube::State;
  using Reading = cube::Reading;
  using TurnTracker = cube::TurnTracker;
  static constexpr int kPieces = cube::kCorners;
  static constexpr int kReference = 0;

  struct Params {
    double latticeTol = 0.2; ///< with every piece this near to its place, the cube is snapped [rad]
    double turnTol = 0.2; ///< a turn is done this near to its goal [rad]
    double orientTol = 0.3; ///< and a reorientation this near [rad]
    int holdSteps = 3; ///< for as many steps in a row
    double goalTimeoutS = 0.0; ///< 0: none
    double turnMarkDeg = 0.0; ///< the spacing of the marks along a turn, 0: none
    bool recover = false; ///< a goal may start with a layer off the lattice
  };

  static Reading Read(cube::Mat3 const& /*frame*/, std::array<cube::Mat3, kPieces> const& corners) {
    return cube::Read(corners, kReference, cube::plan::kDiagonal);
  }
  template <typename Params>
  static TurnTracker StartTurn(
      Params const& /*p*/,
      Reading const& start,
      cube::Mat3 const& /*cubeFromBase*/,
      int axis,
      double angle,
      int /*side*/) {
    return {start, kReference, axis, angle, cube::plan::kDiagonal};
  }
  static bool IsGoal(TurnTracker const& turn, State const& state) {
    return state == turn.Goal();
  }
  /// The half without the reference, which is on the axis' positive side.
  static int TurnLayer(TurnTracker const& /*turn*/) {
    return -1;
  }
  template <typename Params>
  static bool CanStartOffLattice(Params const& p, Reading const& reading) {
    std::array<int, kPieces> slots = reading.slot;
    std::ranges::sort(slots);
    return p.recover && std::ranges::adjacent_find(slots) == slots.end();
  }
  /// The half twisted furthest off the lattice may settle into either neighbouring detent.
  template <typename Params>
  static std::vector<State> MaySettle(Params const& p, Reading const& reading) {
    if (!p.recover) {
      return {};
    }
    cube::Vec3 const twist = Twists(reading);
    int axis = 0;
    for (int a = 1; a < 3; ++a) {
      axis = std::abs(twist[a]) > std::abs(twist[axis]) ? a : axis;
    }
    std::vector<State> states;
    for (double const angle : {0.5 * std::numbers::pi, -0.5 * std::numbers::pi}) {
      states.push_back(cube::Turned(reading.state, kReference, axis, angle, cube::plan::kDiagonal));
    }
    return states;
  }
  static cube::Vec3 Twists(Reading const& reading) {
    return cube::LayerTwists(reading, kReference);
  }
};

/// One goal after another, followed on one reading of a cube: whether it is reached, or a wrong
/// move happened. For each goal, call Begin once and Step for each new reading, until `status`
/// isn't Pending any more, then Rest. Set `reading` and `rotation` to the cube as it is now before
/// each Begin and Step.
///
/// `Cube` is a size's rules, such as Cube2Rules. A lab's own Params have the same members.
template <typename Cube>
class CubeGoalTrack {
 public:
  using Params = typename Cube::Params;
  using State = typename Cube::State;
  using Reading = typename Cube::Reading;
  enum class Skill : uint8_t { Turn, Reorient, Hold };
  enum class GoalStatus : uint8_t { Pending, Reached, WrongMove, Timeout };

  struct Goal {
    Skill skill = Skill::Hold;
    /// A turn's cube axis, 0 to 2, and angle [rad], a quarter turn either way or a half one, and a
    /// reorientation's orientation in the base frame.
    int axis = 0;
    double angle = 0.0;
    cube::Mat3 orientation{};
    /// A move of the lab's list: its index, the layer that turns against the rest (0: a turn of any
    /// that the params allow), and how the cube's frame turns meanwhile, as a multiple of `angle`.
    int move = -1;
    int side = 0;
    int frame = 0;
  };

  /// What the last step gave.
  GoalStatus status = GoalStatus::Pending;
  double progress = 0.0;
  int newMarks = 0;
  /// This episode's.
  int reachCount = 0;
  int wrongCount = 0;

  Reading reading;
  /// The cube's frame in the base frame.
  cube::Mat3 rotation{};

  [[nodiscard]] bool IsSnapped(Params const& p) const {
    return reading.maxLatticeError < p.latticeTol;
  }

  /// `rebase`: the goal starts again from the first snapped state, as it starts off the lattice
  /// now, and a layer settling either way is no wrong move.
  void Begin(Params const& p, Goal const& goal, bool rebase) {
    _goal = goal;
    _rebase = rebase;
    _settle = IsSnapped(p) ? std::vector<State>{} : Cube::MaySettle(p, reading);
    _start = reading.state;
    _startOrientation = rotation;
    _turn.reset();
    if (goal.skill == Skill::Turn) {
      _turn.emplace(Cube::StartTurn(p, reading, rotation, goal.axis, goal.angle, goal.side));
    }
    _target = goal.skill == Skill::Reorient ? goal.orientation : FrameAfter(goal.angle);
    _error = _turn ? _turn->Error() : goal.skill == Skill::Reorient ? AngleTo(goal.orientation) : 0;
    _hold = 0;
    _elapsed = 0.0;
    // A turn that has begun already has passed its first marks before this goal.
    _marks = MarksReached(p);
  }

  /// One step further, `dt` [s] after the last one; `status` then says how the goal stands.
  /// `isReady`: it may count as reached, such as with the fingers back in the hold.
  void Step(Params const& p, double dt, bool isReady) {
    bool const snapped = IsSnapped(p);
    if (_rebase && snapped) {
      if (_goal.skill == Skill::Hold) {
        _rebase = false;
        _start = reading.state;
      } else {
        Begin(p, _goal, /*rebase*/ false);
      }
    }
    double const error = Score();
    progress = _error - error;
    _error = error;
    _elapsed += dt;
    int const marks = MarksReached(p);
    newMarks = std::max(0, marks - _marks);
    _marks = std::max(_marks, marks);

    bool const settled = std::ranges::find(_settle, reading.state) != _settle.end();
    if (settled && snapped && !_turn) {
      _start = reading.state;
    }
    bool const allowed =
        settled || (_turn ? _turn->Allowed(reading.state) : reading.state == _start);
    bool const atState = _turn ? Cube::IsGoal(*_turn, reading.state) : reading.state == _start;
    if (snapped) {
      _settle.clear();
    }
    double const tolerance = _goal.skill == Skill::Turn ? p.turnTol : p.orientTol;
    // A move of the list also says how the cube lies afterwards: the other hand's side stays.
    bool const lies = _goal.move < 0 || AngleTo(_target) < p.orientTol;
    _hold = snapped && atState && lies && isReady && error < tolerance ? _hold + 1 : 0;
    status = GoalStatus::Pending;
    if (snapped && !allowed) {
      status = GoalStatus::WrongMove;
      ++wrongCount;
    } else if (_goal.skill != Skill::Hold && _hold >= p.holdSteps) {
      status = GoalStatus::Reached;
      ++reachCount;
    } else if (p.goalTimeoutS > 0.0 && _elapsed > p.goalTimeoutS + 1e-9) {
      status = GoalStatus::Timeout;
    }
  }

  /// Between two goals: nothing to score.
  void Rest() {
    status = GoalStatus::Pending;
    progress = 0.0;
    newMarks = 0;
  }

  /// Whether the cube shown now is seen to come from the one in `last` by this goal's turn, with
  /// the whole cube turned by less than 0.7 rad besides. False doesn't prove another cube: halfway
  /// between two detents, the pieces' nearest places may be no cube, and it's false, too. Spends
  /// the turn's tracker, so ask a copy.
  [[nodiscard]] bool Follows(CubeGoalTrack const& last) {
    if (!_turn) {
      return reading.state == _start &&
          std::min(
              cube::Angle(cube::Multiply(cube::Transpose(last.rotation), rotation)),
              AngleTo(_target)) < kSameCube;
    }
    _turn->Update(reading);
    return _turn->Allowed(reading.state) &&
        AngleTo(cube::Multiply(last.Moved(), FrameAfter(_turn->Turn()))) < kSameCube;
  }
  /// The goal is still `last`'s: its time and the steps that it has held go on.
  void KeepTime(CubeGoalTrack const& last) {
    _elapsed = last._elapsed;
    _hold = last._hold;
  }

  /// The goal in 16 values, as a policy sees it: which kind (turn, reorientation, hold), a turn's
  /// axis in the base frame, sine and cosine of its angle and of what is left of it, and the
  /// rotation from the cube to its orientation at the goal (Rot6d).
  [[nodiscard]] std::array<float, 16> Features() const {
    std::array<float, 16> out{};
    out[static_cast<int>(_goal.skill)] = 1.0f;
    if (_goal.skill == Skill::Turn) {
      for (int i = 0; i < 3; ++i) {
        out[3 + i] = static_cast<float>(rotation[3 * i + _goal.axis]);
      }
      double const remaining = _goal.angle - Turned();
      out[6] = static_cast<float>(std::sin(_goal.angle));
      out[7] = static_cast<float>(std::cos(_goal.angle));
      out[8] = static_cast<float>(std::sin(remaining));
      out[9] = static_cast<float>(std::cos(remaining));
    }
    std::array<double, 6> const r6 =
        cube::Rot6d(cube::Multiply(_target, cube::Transpose(rotation)));
    std::ranges::transform(r6, out.begin() + 10, [](double x) { return static_cast<float>(x); });
    return out;
  }

  [[nodiscard]] bool IsRebasing() const {
    return _rebase;
  }
  [[nodiscard]] Goal const& Current() const {
    return _goal;
  }
  [[nodiscard]] double Error() const {
    return _error;
  }
  [[nodiscard]] double OffAxis() const {
    return _offAxis;
  }
  [[nodiscard]] double Turned() const {
    return _turn ? _turn->Turn() : 0.0;
  }
  [[nodiscard]] int TurnLayer() const {
    return _turn ? Cube::TurnLayer(*_turn) : 0;
  }
  /// How far the whole cube has turned since a turn goal started, other than with the turn [rad].
  [[nodiscard]] double Drift() const {
    return _turn ? AngleTo(FrameAfter(_turn->Turn())) : 0.0;
  }
  /// The cube's orientation when the goal started.
  [[nodiscard]] cube::Mat3 const& Start() const {
    return _startOrientation;
  }
  /// How the whole cube has turned since the goal started, in the base frame, other than with a
  /// layer's turn.
  [[nodiscard]] cube::Mat3 Moved() const {
    return cube::Multiply(
        rotation, cube::Transpose(_turn ? FrameAfter(_turn->Turn()) : _startOrientation));
  }
  /// The cube's orientation at the goal.
  [[nodiscard]] cube::Mat3 const& Target() const {
    return _target;
  }
  /// Where the cube, as it lies now, is once the goal is reached.
  [[nodiscard]] cube::Mat3 GoalPose() const {
    if (_goal.skill == Skill::Reorient) {
      return _goal.orientation;
    }
    return _goal.frame == 0
        ? rotation
        : cube::Multiply(
              rotation,
              cube::AxisRotation(_goal.axis, _goal.frame * (_goal.angle - _turn->Turn())));
  }

 private:
  /* The whole cube turns less than this from one look to the next, besides by its goal [rad]. */
  static constexpr double kSameCube = 0.7;

  /* The cube's frame once the turn has come to `turn` [rad]. */
  [[nodiscard]] cube::Mat3 FrameAfter(double turn) const {
    return _goal.frame == 0
        ? _startOrientation
        : cube::Multiply(_startOrientation, cube::AxisRotation(_goal.axis, _goal.frame * turn));
  }

  [[nodiscard]] double AngleTo(cube::Mat3 const& orientation) const {
    return cube::Angle(cube::Multiply(cube::Transpose(orientation), rotation));
  }

  /* The goal's error now [rad]; also tracks the turn and the off-axis rotation. */
  double Score() {
    if (_turn) {
      _turn->Update(reading);
      _offAxis = _turn->OffAxis();
      return _turn->Error();
    }
    _offAxis = 0.0;
    for (int k = 0; k < Cube::kPieces; ++k) {
      cube::Mat3 const moved = cube::Multiply(
          reading.relative[k], cube::Transpose(cube::Rotations()[_start.orientation[k]]));
      _offAxis = std::max(_offAxis, cube::Angle(moved));
    }
    return _goal.skill == Skill::Reorient ? AngleTo(_goal.orientation) : 0.0;
  }

  /* The marks every turnMarkDeg toward the turn goal that the measured turn has passed (a half
     turn's either way), short of the goal (whose reward is success's); 0 without a turn goal or
     marks. */
  [[nodiscard]] int MarksReached(Params const& p) const {
    double const step = p.turnMarkDeg * std::numbers::pi / 180.0;
    if (!_turn || step <= 0.0) {
      return 0;
    }
    double const goal = std::abs(_turn->GoalAngle());
    double const toward = goal > 0.75 * std::numbers::pi
        ? std::abs(_turn->Turn())
        : std::copysign(1.0, _turn->GoalAngle()) * _turn->Turn();
    int const marks = static_cast<int>(std::floor(std::max(toward, 0.0) / step + 1e-9));
    return std::min(marks, static_cast<int>(std::ceil(goal / step - 1e-9)) - 1);
  }

  Goal _goal;
  bool _rebase = false;
  State _start;
  cube::Mat3 _startOrientation{};
  cube::Mat3 _target{};
  std::optional<typename Cube::TurnTracker> _turn;
  double _error = 0.0;
  double _offAxis = 0.0;
  int _hold = 0;
  double _elapsed = 0.0; // [s]
  int _marks = 0;
  /* For a goal started off the lattice, until the cube first snaps: the states that are no wrong
     move, and that a reorientation or hold takes as its own. */
  std::vector<State> _settle;
};

} // namespace superdex::lab
