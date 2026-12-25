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

#include "reorient_math.h"

#include <superdex_lab/component.h>
#include <superdex_lab/names.h>
#include <superdex_lab/tasks/cube_planner.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/* The goal and the solve loop of a puzzle cube, for both sizes. `Cube` says what differs, such as
   Cube2 in cube_2x2.h. */
namespace superdex::lab {

/* What both sizes' goals take; see cube_skill_goal.h. */
struct CubeGoalParams {
  std::string object;
  std::string mode{"sequence"};
  std::array<double, 3> skillWeights{1.0, 0.0, 0.0};
  std::vector<std::array<double, 3>> turnAxes;
  std::vector<double> turnAnglesDeg{90.0, -90.0, 180.0};
  std::string reorientGoals{"quarter"};
  double latticeTol = 0.2;
  double turnTol = 0.2;
  double orientTol = 0.3;
  int holdSteps = 3;
  double goalTimeoutS = 0.0;
  std::optional<std::string> externalGoal;

  MOCHI_STRUCT_BEGIN(superdex::lab::CubeGoalParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(mode)
  MOCHI_FIELD(skillWeights)
  MOCHI_FIELD(turnAxes)
  MOCHI_FIELD(turnAnglesDeg)
  MOCHI_FIELD(reorientGoals)
  MOCHI_FIELD(latticeTol)
  MOCHI_FIELD(turnTol)
  MOCHI_FIELD(orientTol)
  MOCHI_FIELD(holdSteps)
  MOCHI_FIELD(goalTimeoutS)
  MOCHI_FIELD(externalGoal)
  MOCHI_STRUCT_END()
};

/* A cube read from the poses that a lab names for its pieces. */
template <typename Cube>
class CubeReader {
 public:
  void Bind(BindContext& ctx, typename Cube::Params const& p) {
    auto const rotation = [&ctx](std::string const& pose) {
      return ctx.Feature(names::FeatureOf(pose, names::kRotationFromBaseQuat));
    };
    _frame = rotation(Cube::Frame(p));
    for (std::string const& piece : Cube::Pieces(p)) {
      _pieces.push_back(rotation(piece));
    }
  }

  /* Also sets `rotation`, the cube's frame in the base frame. */
  typename Cube::Reading Read(StepContext& ctx, cube::Mat3& rotation) const {
    auto const read = [&ctx](int feature) {
      mochi::Span<float const> const q = ctx.Feature(feature);
      return cube::FromQuaternion({q[0], q[1], q[2], q[3]});
    };
    std::array<cube::Mat3, Cube::kPieces> pieces{};
    std::ranges::transform(_pieces, pieces.begin(), read);
    rotation = read(_frame);
    return Cube::Read(rotation, pieces);
  }

 private:
  int _frame = -1;
  std::vector<int> _pieces;
};

/* The goal command, such as cube_skill_goal. */
template <typename Cube>
class CubeGoal final : public Component {
 public:
  using Params = typename Cube::Params;
  using State = typename Cube::State;
  using Reading = typename Cube::Reading;
  enum class Status : uint8_t { None, Success, WrongMove, Timeout };

  static constexpr int kTurns = cube::kTurns;
  static constexpr int kMoves = cube::kTurns + cube::kRotations;

  static std::unique_ptr<Component> Make(BindContext& ctx) {
    return Bind(ctx, ctx.Params<Params>(), /*planned*/ false);
  }

  /* `planned`: a solve loop names the moves (SetMove) instead of a feature. */
  static std::unique_ptr<CubeGoal> Bind(BindContext& ctx, Params const& p, bool planned) {
    if (ctx.Failed()) {
      return nullptr;
    }
    double const weights = p.skillWeights[0] + p.skillWeights[1] + p.skillWeights[2];
    bool const external = planned || p.mode == "external";
    if (p.object.empty() || Cube::Pieces(p).size() != Cube::kPieces) {
      ctx.Fail(std::string{"needs an object and "} + Cube::kPieceList);
    } else if (p.mode != "sequence" && p.mode != "single" && !external) {
      ctx.Fail("mode is sequence, single or external");
    } else if (!planned && external != p.externalGoal.has_value()) {
      ctx.Fail("an externalGoal feature goes with mode external, and only with it");
    } else if (!external && (!(weights > 0.0) || std::ranges::min(p.skillWeights) < 0.0)) {
      ctx.Fail("skillWeights must be non-negative with a positive sum");
    } else if (p.skillWeights[0] > 0.0 && p.turnAnglesDeg.empty()) {
      ctx.Fail("turn goals need turnAnglesDeg");
    } else if (p.reorientGoals != "quarter" && p.reorientGoals != "uniform") {
      ctx.Fail("reorientGoals is quarter or uniform");
    } else if (p.holdSteps < 1 || p.goalTimeoutS < 0.0) {
      ctx.Fail("holdSteps must be at least 1, and goalTimeoutS not negative");
    }
    for (double const angle : p.turnAnglesDeg) {
      double const quarters = angle / 90.0;
      if (std::abs(quarters - std::round(quarters)) > 1e-9 || std::round(quarters) == 0.0 ||
          std::abs(angle) > 180.0) {
        ctx.Fail("turnAnglesDeg are +-90 or +-180");
      }
    }
    if (std::string const problem = Cube::Problem(p); !problem.empty()) {
      ctx.Fail(problem);
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto goal = std::make_unique<CubeGoal>();
    goal->_p = p;
    goal->_external = external;
    goal->_reader.Bind(ctx, p);
    (void)ctx.Object(p.object); // Refuses a robot's part, which may be in another frame.
    goal->_translation = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
    if (external && !planned) {
      goal->_moveFeature = ctx.Feature(*p.externalGoal);
    }
    goal->_random = ctx.Random("goal");
    goal->_dt = ctx.ControlDt();
    Slots& s = goal->_slots;
    s.goal = ctx.Output("goal", 16);
    s.error = ctx.Output("error", 1);
    s.progress = ctx.Output("progress", 1);
    s.success = ctx.Output("success", 1);
    s.wrongMove = ctx.Output("wrong_move", 1);
    s.status = ctx.Output("status", 1);
    s.offAxis = ctx.Output("off_axis", 1);
    s.drift = ctx.Output("drift", 1);
    s.latticeError = ctx.Output("lattice_error", 1);
    s.twist = ctx.Output("twist", 3);
    s.turn = ctx.Output("turn", 1);
    s.turnLayer = ctx.Output("turn_layer", 1);
    s.state = ctx.Output("state", Cube::kStateWidth);
    s.reachCount = ctx.Output("reach_count", 1);
    s.wrongCount = ctx.Output("wrong_count", 1);
    s.marks = ctx.Output("marks", 1);
    s.pose = ctx.Output("pose", 7, /*isPose*/ true);
    return ctx.Failed() ? nullptr : std::move(goal);
  }

  void SetMove(int move) {
    _move = move;
  }
  [[nodiscard]] Status LastStatus() const {
    return _status;
  }
  CubeReader<Cube> const& Reader() const {
    return _reader;
  }
  /* Writes `pose`: the cube where it is, turned to `rotation`. */
  void WritePose(StepContext& ctx, cube::Mat3 const& rotation) const {
    mochi::Span<float> const pose = ctx.Output(_slots.pose);
    std::ranges::copy(ctx.Feature(_translation), pose.begin());
    std::array<double, 4> const q = cube::ToQuaternion(rotation);
    std::ranges::transform(q, pose.begin() + 3, [](double x) { return static_cast<float>(x); });
  }

  void Reset(StepContext& ctx) override {
    _offAxis = 0.0;
    _goals = 0;
    _reachCount = 0;
    _wrongCount = 0;
    _lastMove = -1;
    Reading const reading = _reader.Read(ctx, _cubeFromBase);
    if (_external) {
      StartHold(reading);
      TakeMove(ctx, reading);
    } else {
      StartDrawn(ctx, reading);
    }
    Write(ctx, reading, 0.0, 0, Status::None);
  }

  void Update(StepContext& ctx) override {
    Reading const reading = _reader.Read(ctx, _cubeFromBase);
    if (ctx.Dt() <= 0.0 || (_external && TakeMove(ctx, reading))) {
      Write(ctx, reading, 0.0, 0, Status::None);
      return;
    }
    bool const snapped = reading.maxLatticeError < _p.latticeTol;
    if (_pending) {
      // The last goal ended off the lattice: the next starts from the first snapped state, so a
      // layer settling either way is not scored against a goal the policy has not seen.
      if (snapped) {
        _pending = false;
        StartNext(ctx, reading);
      }
      Write(ctx, reading, 0.0, 0, Status::None);
      return;
    }
    if (_rebase && snapped) {
      _rebase = false;
      if (IsMove(_rebaseMove)) {
        StartMove(reading, _rebaseMove);
      } else {
        _start = reading.state;
      }
    }
    double const error = Score(reading);
    double const progress = _previousError - error;
    _previousError = error;
    ++_goalSteps;
    int const marks = MarksReached();
    int const newMarks = std::max(0, marks - _marks);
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
    _hold = snapped && atState && error < Tolerance() ? _hold + 1 : 0;
    Status status = Status::None;
    if (snapped && !allowed) {
      status = Status::WrongMove;
      ++_wrongCount;
    } else if (_skill != Skill::Hold && _hold >= _p.holdSteps) {
      status = Status::Success;
      ++_reachCount;
    } else if (_p.goalTimeoutS > 0.0 && _goalSteps * _dt > _p.goalTimeoutS + 1e-9) {
      status = Status::Timeout;
    }
    Write(ctx, reading, progress, newMarks, status);
    if (status == Status::None) {
      return;
    }
    if (snapped || _external || Cube::CanStartOffLattice(_p, reading)) {
      StartNext(ctx, reading);
      // An external goal's hold takes the state that the cube first snaps into, so a layer
      // settling either way is no wrong move.
      _rebase = _external && !snapped;
    } else {
      _pending = true;
    }
  }

 private:
  enum class Skill : uint8_t { Turn, Reorient, Hold };

  struct Slots {
    int goal = -1;
    int error = -1;
    int progress = -1;
    int success = -1;
    int wrongMove = -1;
    int status = -1;
    int offAxis = -1;
    int drift = -1;
    int latticeError = -1;
    int twist = -1;
    int turn = -1;
    int turnLayer = -1;
    int state = -1;
    int reachCount = -1;
    int wrongCount = -1;
    int marks = -1;
    int pose = -1;
  };

  /* Whether external `move` is a turn or a reorientation (else a hold). */
  static bool IsMove(int move) {
    return move >= 0 && move < kMoves;
  }

  /* The marks every turnMarkDeg toward the turn goal that the measured turn has passed (a half
     turn's either way), short of the goal (whose reward is success's); 0 without a turn goal or
     marks. */
  [[nodiscard]] int MarksReached() const {
    double const step = Cube::TurnMarkDeg(_p) * std::numbers::pi / 180.0;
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

  [[nodiscard]] double Tolerance() const {
    return _skill == Skill::Turn ? _p.turnTol : _p.orientTol;
  }

  /* The goal's error now [rad]; also tracks the turn and the off-axis rotation. */
  double Score(Reading const& reading) {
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
    return _skill == Skill::Reorient ? AngleTo(_goalOrientation) : 0.0;
  }

  [[nodiscard]] double AngleTo(cube::Mat3 const& orientation) const {
    return cube::Angle(cube::Multiply(cube::Transpose(orientation), _cubeFromBase));
  }

  /* Starts a goal drawn from the params' distributions. */
  void StartDrawn(StepContext& ctx, Reading const& reading) {
    uint64_t state = ctx.Random(_random, _goals);
    auto const index = [&state](std::size_t count) {
      int const n = static_cast<int>(count);
      return std::min(n - 1, static_cast<int>(std::floor(robotics::Uniform(state, 0.0, n))));
    };
    double const total = _p.skillWeights[0] + _p.skillWeights[1] + _p.skillWeights[2];
    double const pick = robotics::Uniform(state, 0.0, total);
    if (pick < _p.skillWeights[0]) {
      std::vector<int> const axes = ReachableAxes();
      int const axis = axes[index(axes.size())];
      StartTurn(
          reading,
          axis,
          _p.turnAnglesDeg[index(_p.turnAnglesDeg.size())] * std::numbers::pi / 180.0);
    } else if (pick < _p.skillWeights[0] + _p.skillWeights[1]) {
      if (_p.reorientGoals == "uniform") {
        mochi::Quaternion const q = reorient::UniformRotation(state);
        StartReorient(reading, cube::FromQuaternion({q.data[0], q.data[1], q.data[2], q.data[3]}));
      } else {
        int const axis = index(3);
        double const sign = index(2) == 0 ? 1.0 : -1.0;
        cube::Mat3 quarter = cube::AxisRotation(axis, sign * 0.5 * std::numbers::pi);
        for (double& v : quarter) {
          v = std::round(v);
        }
        cube::Mat3 const& aligned = cube::Rotations()[cube::NearestRotation(_cubeFromBase)];
        StartReorient(reading, cube::Multiply(quarter, aligned));
      }
    } else {
      StartHold(reading);
    }
    ++_goals;
  }

  /* Starts the external goal when it names a new move; returns whether it did. */
  bool TakeMove(StepContext& ctx, Reading const& reading) {
    int const move =
        _moveFeature < 0 ? _move : static_cast<int>(std::lround(ctx.Feature(_moveFeature)[0]));
    if (move == _lastMove) {
      return false;
    }
    _lastMove = move;
    // A move that arrives before the cube snaps after an outcome off the lattice restarts at the
    // first snapped state, as the hold it replaces would have taken that state.
    bool const rebase = _rebase && reading.maxLatticeError >= _p.latticeTol;
    if (IsMove(move)) {
      StartMove(reading, move);
    } else {
      StartHold(reading);
    }
    _rebase = rebase;
    _rebaseMove = rebase ? move : -1;
    ++_goals;
    return true;
  }

  /* The goal after an outcome: a hold for an external goal (until it names a new move), else a
     drawn one. */
  void StartNext(StepContext& ctx, Reading const& reading) {
    if (_external) {
      StartHold(reading);
    } else {
      StartDrawn(ctx, reading);
    }
    WriteGoal(ctx);
  }

  void StartMove(Reading const& reading, int move) {
    if (move < kTurns) {
      StartTurn(reading, move / 3, cube::TurnAngle(move));
    } else {
      StartReorient(reading, cube::Rotations()[move - kTurns]);
    }
  }

  void StartTurn(Reading const& reading, int axis, double angle) {
    Begin(Skill::Turn, reading);
    _turn.emplace(Cube::StartTurn(_p, reading, _cubeFromBase, axis, angle));
    _previousError = _turn->Error();
  }

  void StartReorient(Reading const& reading, cube::Mat3 const& goal) {
    Begin(Skill::Reorient, reading);
    _goalOrientation = goal;
    _previousError = AngleTo(goal);
  }

  void StartHold(Reading const& reading) {
    Begin(Skill::Hold, reading);
    _previousError = 0.0;
  }

  void Begin(Skill skill, Reading const& reading) {
    _pending = false;
    _rebase = false;
    _rebaseMove = -1;
    _settle = reading.maxLatticeError < _p.latticeTol ? std::vector<State>{}
                                                      : Cube::MaySettle(_p, reading);
    _skill = skill;
    _start = reading.state;
    _startOrientation = _cubeFromBase;
    _goalOrientation = _cubeFromBase;
    _turn.reset();
    _hold = 0;
    _goalSteps = 0;
    _marks = 0;
  }

  /* The cube axes a turn may be about: each best aligned with one of turnAxes, or all three. */
  [[nodiscard]] std::vector<int> ReachableAxes() const {
    if (_p.turnAxes.empty()) {
      return {0, 1, 2};
    }
    std::vector<int> axes;
    for (std::array<double, 3> const& direction : _p.turnAxes) {
      cube::Vec3 const inCube = cube::Apply(cube::Transpose(_cubeFromBase), direction);
      int best = 0;
      for (int a = 1; a < 3; ++a) {
        best = std::abs(inCube[a]) > std::abs(inCube[best]) ? a : best;
      }
      if (std::ranges::find(axes, best) == axes.end()) {
        axes.push_back(best);
      }
    }
    return axes;
  }

  void WriteGoal(StepContext& ctx) {
    mochi::Span<float> const out = ctx.Output(_slots.goal);
    std::ranges::fill(out, 0.0f);
    out[static_cast<int>(_skill)] = 1.0f;
    ctx.Output(_slots.turnLayer)[0] = _turn ? static_cast<float>(Cube::TurnLayer(*_turn)) : 0.0f;
    if (_turn) {
      for (int i = 0; i < 3; ++i) {
        out[3 + i] = static_cast<float>(_cubeFromBase[3 * i + _turn->Axis()]);
      }
      double const remaining = _turn->GoalAngle() - _turn->Turn();
      out[6] = static_cast<float>(std::sin(_turn->GoalAngle()));
      out[7] = static_cast<float>(std::cos(_turn->GoalAngle()));
      out[8] = static_cast<float>(std::sin(remaining));
      out[9] = static_cast<float>(std::cos(remaining));
    }
    cube::Mat3 const& target = _skill == Skill::Reorient ? _goalOrientation : _startOrientation;
    std::array<double, 6> const r6 =
        cube::Rot6d(cube::Multiply(target, cube::Transpose(_cubeFromBase)));
    std::ranges::transform(r6, out.begin() + 10, [](double x) { return static_cast<float>(x); });
    WritePose(ctx, _skill == Skill::Reorient ? _goalOrientation : _cubeFromBase);
  }

  void Write(StepContext& ctx, Reading const& reading, double progress, int marks, Status status) {
    auto const one = [&ctx](int slot, double value) {
      ctx.Output(slot)[0] = static_cast<float>(value);
    };
    _status = status;
    one(_slots.error, _previousError);
    one(_slots.progress, progress);
    one(_slots.success, status == Status::Success ? 1.0 : 0.0);
    one(_slots.wrongMove, status == Status::WrongMove ? 1.0 : 0.0);
    one(_slots.status, static_cast<double>(status));
    one(_slots.offAxis, _offAxis);
    one(_slots.drift, _turn ? AngleTo(_startOrientation) : 0.0);
    one(_slots.latticeError, reading.maxLatticeError);
    one(_slots.turn, _turn ? _turn->Turn() : 0.0);
    one(_slots.reachCount, _reachCount);
    one(_slots.wrongCount, _wrongCount);
    one(_slots.marks, marks);
    cube::Vec3 const twist = Cube::Twists(reading);
    std::ranges::transform(
        twist, ctx.Output(_slots.twist).begin(), [](double x) { return static_cast<float>(x); });
    Cube::WriteState(reading, ctx.Output(_slots.state));
    WriteGoal(ctx);
  }

  Params _p;
  Slots _slots;
  CubeReader<Cube> _reader;
  int _translation = -1;
  bool _external = false;
  int _moveFeature = -1;
  int _move = -1;
  int _random = -1;
  double _dt = 0.0;

  Skill _skill = Skill::Hold;
  Status _status = Status::None;
  State _start;
  cube::Mat3 _cubeFromBase{};
  cube::Mat3 _startOrientation{};
  cube::Mat3 _goalOrientation{};
  std::optional<typename Cube::TurnTracker> _turn;
  double _previousError = 0.0;
  double _offAxis = 0.0;
  int _hold = 0;
  int _goalSteps = 0;
  int _marks = 0;
  int64_t _goals = 0;
  int _reachCount = 0;
  int _wrongCount = 0;
  int _lastMove = -1;
  /* An outcome off the lattice: the next goal waits for a snapped state. */
  bool _pending = false;
  /* An external hold started off the lattice: its puzzle state is the first snapped one, from which
     _rebaseMove restarts, if a move came in between. */
  bool _rebase = false;
  int _rebaseMove = -1;
  /* For a goal started off the lattice, until the cube first snaps: the states that are no wrong
     move, and that a reorientation or hold takes as its own. */
  std::vector<State> _settle;
};

} // namespace superdex::lab
