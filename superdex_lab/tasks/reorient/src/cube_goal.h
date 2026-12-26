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
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/* The goal and the solve loop of a puzzle cube, for both sizes. `Cube` says what differs, such as
   Cube2 in cube_2x2.h. */
namespace superdex::lab {

/* A quarter turn that the hands can make; see cube_skill_goal.h. */
struct CubeMove {
  std::string name;
  int axis = 0;
  std::vector<int> layers;
  int quarters = 1;
  double weight = 1.0;
  int cost = 1;

  MOCHI_STRUCT_BEGIN(superdex::lab::CubeMove)
  MOCHI_FIELD(name)
  MOCHI_FIELD(axis)
  MOCHI_FIELD(layers)
  MOCHI_FIELD(quarters)
  MOCHI_FIELD(weight)
  MOCHI_FIELD(cost)
  MOCHI_STRUCT_END()

  [[nodiscard]] cube::HandMove InHand() const {
    return {.axis = axis, .layers = layers, .quarters = quarters, .cost = cost};
  }
};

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
  std::string state;
  /* The solve loop's: how long `state` may be unsure between two steps before the try is stuck. It
     may be without any estimate (not `valid`) for 1 s only. */
  double maxUnsureS = 1.0;
  std::vector<CubeMove> moves;
  std::array<std::array<double, 3>, 3> holdAxes{
      {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  std::string ready;
  double turnMarkDeg = 0.0;
  bool recover = false;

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
  MOCHI_FIELD(state)
  MOCHI_FIELD(maxUnsureS)
  MOCHI_FIELD(moves)
  MOCHI_FIELD(holdAxes)
  MOCHI_FIELD(ready)
  MOCHI_FIELD(turnMarkDeg)
  MOCHI_FIELD(recover)
  MOCHI_STRUCT_END()
};

[[nodiscard]] inline std::vector<cube::HandMove> HandMoves(CubeGoalParams const& p) {
  std::vector<cube::HandMove> moves;
  moves.reserve(p.moves.size());
  for (CubeMove const& move : p.moves) {
    moves.push_back(move.InHand());
  }
  return moves;
}

/* A cube read from poses: its frame's and its pieces'. */
template <typename Cube>
class CubeReader {
 public:
  using Reading = typename Cube::Reading;

  /* The cube as cube_state source `state` shows it, or, if empty, as the poses that `p` names. */
  void Bind(BindContext& ctx, typename Cube::Params const& p, std::string const& state) {
    std::string const prefix = state.empty() ? "" : state + ".";
    auto const rotation = [&](std::string const& pose) {
      return ctx.Feature(names::FeatureOf(prefix + pose, names::kRotationFromBaseQuat));
    };
    _frame = rotation(Cube::Frame(p));
    for (std::string const& piece : Cube::Pieces(p)) {
      _pieces.push_back(rotation(piece));
    }
  }

  /* Also sets `rotation`, the cube's frame in the base frame. */
  Reading Read(StepContext& ctx, cube::Mat3& rotation) const {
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

/* One goal after another, followed on one reading of the cube. */
template <typename Cube>
class CubeGoalTrack {
 public:
  using Params = typename Cube::Params;
  using State = typename Cube::State;
  using Reading = typename Cube::Reading;
  enum class Skill : uint8_t { Turn, Reorient, Hold };
  enum class Status : uint8_t { None, Success, WrongMove, Timeout };

  struct Goal {
    Skill skill = Skill::Hold;
    /* A turn's cube axis and angle [rad], and a reorientation's orientation in the base frame. */
    int axis = 0;
    double angle = 0.0;
    cube::Mat3 orientation{};
    /* A move of the lab's list: its index, the layer that turns against the rest (0: a turn of any
       that the params allow), and how the cube's frame turns meanwhile, as a multiple of `angle`.
     */
    int move = -1;
    int side = 0;
    int frame = 0;
  };

  /* What the last step gave. */
  Status status = Status::None;
  double progress = 0.0;
  int newMarks = 0;
  /* This episode's. */
  int reachCount = 0;
  int wrongCount = 0;

  Reading reading;
  /* The cube's frame in the base frame. */
  cube::Mat3 rotation{};

  void Look(StepContext& ctx, CubeReader<Cube> const& reader) {
    reading = reader.Read(ctx, rotation);
  }
  [[nodiscard]] bool IsSnapped(Params const& p) const {
    return reading.maxLatticeError < p.latticeTol;
  }

  /* `rebase`: the goal starts again from the first snapped state, as it starts off the lattice now,
     and a layer settling either way is no wrong move. */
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
    _steps = 0;
    // A turn that has begun already has passed its first marks before this goal.
    _marks = MarksReached(p);
  }

  /* One step further; `status` says once how the goal ended. */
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
    ++_steps;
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
    status = Status::None;
    if (snapped && !allowed) {
      status = Status::WrongMove;
      ++wrongCount;
    } else if (_goal.skill != Skill::Hold && _hold >= p.holdSteps) {
      status = Status::Success;
      ++reachCount;
    } else if (p.goalTimeoutS > 0.0 && _steps * dt > p.goalTimeoutS + 1e-9) {
      status = Status::Timeout;
    }
  }

  /* Whether the cube shown now comes from the one in `last` by this goal's turn, however far it has
     got since. Spends the turn's tracker, so ask a copy. */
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
  /* The order is still `last`'s: its time and the steps that it has held go on. */
  void KeepTime(CubeGoalTrack const& last) {
    _steps = last._steps;
    _hold = last._hold;
  }

  /* No step: nothing to score. */
  void Rest() {
    status = Status::None;
    progress = 0.0;
    newMarks = 0;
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
  /* How far the whole cube has turned since a turn goal started, other than with the turn [rad]. */
  [[nodiscard]] double Drift() const {
    return _turn ? AngleTo(FrameAfter(_turn->Turn())) : 0.0;
  }
  /* The cube's orientation when the goal started. */
  [[nodiscard]] cube::Mat3 const& Start() const {
    return _startOrientation;
  }
  /* How the whole cube has turned since the goal started, in the base frame, other than with a
     layer's turn. */
  [[nodiscard]] cube::Mat3 Moved() const {
    return cube::Multiply(
        rotation, cube::Transpose(_turn ? FrameAfter(_turn->Turn()) : _startOrientation));
  }
  /* The cube's orientation at the goal. */
  [[nodiscard]] cube::Mat3 const& Target() const {
    return _target;
  }
  /* Where the cube, as it lies now, is once the goal is reached. */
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
  int _steps = 0;
  int _marks = 0;
  /* For a goal started off the lattice, until the cube first snaps: the states that are no wrong
     move, and that a reorientation or hold takes as its own. */
  std::vector<State> _settle;
};

/* The goal command, such as cube_skill_goal. The policy and the goals' order follow the cube as the
   lab's source shows it (`state`); rewards and metrics are scored on the true cube. */
template <typename Cube>
class CubeGoal final : public Component {
 public:
  using Params = typename Cube::Params;
  using Track = CubeGoalTrack<Cube>;
  using Skill = typename Track::Skill;
  using Status = typename Track::Status;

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
    } else if (
        !external && p.moves.empty() &&
        (!(weights > 0.0) || std::ranges::min(p.skillWeights) < 0.0)) {
      ctx.Fail("skillWeights must be non-negative with a positive sum");
    } else if (p.turnMarkDeg < 0.0) {
      ctx.Fail("turnMarkDeg must not be negative");
    } else if (p.moves.empty() && p.skillWeights[0] > 0.0 && p.turnAnglesDeg.empty()) {
      ctx.Fail("turn goals need turnAnglesDeg");
    } else if (p.reorientGoals != "quarter" && p.reorientGoals != "uniform") {
      ctx.Fail("reorientGoals is quarter or uniform");
    } else if (p.holdSteps < 1 || p.goalTimeoutS < 0.0 || p.maxUnsureS < 0.0) {
      ctx.Fail("holdSteps must be at least 1, goalTimeoutS and maxUnsureS not negative");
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
    if (std::string const problem = ProblemWithMoves(p); !problem.empty()) {
      ctx.Fail(problem);
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto goal = std::make_unique<CubeGoal>();
    goal->_p = p;
    goal->_external = external;
    goal->_isJudged = !p.state.empty();
    goal->_seenReader.Bind(ctx, p, p.state);
    goal->_trueReader.Bind(ctx, p, "");
    (void)ctx.Object(p.object); // Refuses a robot's part, which may be in another frame.
    goal->_translation = ctx.Feature(
        names::FeatureOf(
            p.state.empty() ? p.object : p.state + ".core", names::kTranslationFromBase));
    if (external && !planned) {
      goal->_moveFeature = ctx.Feature(*p.externalGoal);
    }
    if (!p.ready.empty()) {
      goal->_ready = ctx.Feature(p.ready);
    }
    goal->_baseFromHold = HoldAxes(p);
    goal->_random = ctx.Random("goal");
    goal->_dt = ctx.ControlDt();
    Slots& s = goal->_slots;
    s.goal = ctx.Output("goal", 16);
    s.error = ctx.Output("error", 1);
    s.progress = ctx.Output("progress", 1);
    s.success = ctx.Output("success", 1);
    s.seenSuccess = ctx.Output("seen_success", 1);
    s.wrongMove = ctx.Output("wrong_move", 1);
    s.status = ctx.Output("status", 1);
    s.offAxis = ctx.Output("off_axis", 1);
    s.drift = ctx.Output("drift", 1);
    s.latticeError = ctx.Output("lattice_error", 1);
    s.twist = ctx.Output("twist", 3);
    s.seenTwist = ctx.Output("seen_twist", 3);
    s.turn = ctx.Output("turn", 1);
    s.turnLayer = ctx.Output("turn_layer", 1);
    s.state = ctx.Output("state", Cube::kStateWidth);
    s.reachCount = ctx.Output("reach_count", 1);
    s.wrongCount = ctx.Output("wrong_count", 1);
    s.marks = ctx.Output("marks", 1);
    s.pose = ctx.Output("pose", 7, /*isPose*/ true);
    s.started = ctx.Output("started", 1);
    if (!planned && !p.moves.empty()) {
      s.skill = ctx.Output("skill", 1);
    }
    return ctx.Failed() ? nullptr : std::move(goal);
  }

  void SetMove(int move) {
    _move = move;
  }
  /* Whether the source may now take the cube for another one than before, and whether it says that
     it does. */
  void AllowAnother(bool allow, bool isSaid) {
    _mayBeAnother = allow;
    _isSaidToBe = isSaid;
  }
  /* How the cube, as shown, lies in the hold. */
  [[nodiscard]] cube::Mat3 InHold(cube::Mat3 const& rotation) const {
    return _p.moves.empty() ? rotation : cube::Multiply(cube::Transpose(_baseFromHold), rotation);
  }
  /* The cube as shown, and as it is; the same without a source. */
  [[nodiscard]] Track const& Seen() const {
    return _seen;
  }
  [[nodiscard]] Track const& True() const {
    return _isJudged ? _true : _seen;
  }
  /* Whether the cube is shown just as it is. */
  [[nodiscard]] bool IsExact() const {
    return !_isJudged ||
        (_seen.rotation == _true.rotation && _seen.reading.relative == _true.reading.relative);
  }
  CubeReader<Cube> const& TrueReader() const {
    return _trueReader;
  }
  /* Writes `pose`: the cube where it is, turned to `rotation`. */
  void WritePose(StepContext& ctx, cube::Mat3 const& rotation) const {
    mochi::Span<float> const pose = ctx.Output(_slots.pose);
    std::ranges::copy(ctx.Feature(_translation), pose.begin());
    std::array<double, 4> const q = cube::ToQuaternion(rotation);
    std::ranges::transform(q, pose.begin() + 3, [](double x) { return static_cast<float>(x); });
  }
  void Look(StepContext& ctx) {
    if (_mayBeAnother && _seen.Current().move >= 0) {
      Track const last = _seen;
      _seen.Look(ctx, _seenReader);
      if (IsAnother(last)) {
        Carry(last);
      }
    } else {
      _seen.Look(ctx, _seenReader);
    }
    if (_isJudged) {
      _true.Look(ctx, _trueReader);
    }
  }

  void Reset(StepContext& ctx) override {
    _seen = {};
    _true = {};
    _goals = 0;
    _lastMove = -1;
    _pending = false;
    Look(ctx);
    if (_external) {
      Begin({}, /*rebase*/ false);
      TakeMove(ctx);
    } else {
      BeginDrawn(ctx);
    }
    Write(ctx);
  }

  void Update(StepContext& ctx) override {
    Look(ctx);
    _started = _started && ctx.Dt() <= 0.0;
    if (ctx.Dt() <= 0.0 || (_external && TakeMove(ctx))) {
      _seen.Rest();
      _true.Rest();
      Write(ctx);
      return;
    }
    if (_pending) {
      // The last goal ended off the lattice: the next starts from the first snapped state, so a
      // layer settling either way is not scored against a goal the policy has not seen.
      if (_seen.IsSnapped(_p)) {
        BeginDrawn(ctx);
      }
      _seen.Rest();
      _true.Rest();
      Write(ctx);
      return;
    }
    bool const isReady = _ready < 0 || ctx.Feature(_ready)[0] >= 0.5f;
    _seen.Step(_p, _dt, isReady);
    if (_isJudged) {
      _true.Step(_p, _dt, isReady);
    }
    Write(ctx);
    if (_seen.status == Status::None) {
      if (_isJudged && _true.status != Status::None) {
        // The goal has ended, and the source has yet to show it: what the cube does until then is
        // judged from here.
        _true.Begin(_p, {}, /*rebase*/ !_true.IsSnapped(_p));
      }
      return;
    }
    bool const snapped = _seen.IsSnapped(_p);
    if (_external) {
      Begin({}, /*rebase*/ !snapped);
    } else if (snapped || Cube::CanStartOffLattice(_p, _seen.reading)) {
      BeginDrawn(ctx);
    } else {
      _pending = true;
    }
    WriteGoal(ctx);
  }

 private:
  struct Slots {
    int goal = -1;
    int error = -1;
    int progress = -1;
    int success = -1;
    int seenSuccess = -1;
    int wrongMove = -1;
    int status = -1;
    int offAxis = -1;
    int drift = -1;
    int latticeError = -1;
    int twist = -1;
    int seenTwist = -1;
    int turn = -1;
    int turnLayer = -1;
    int state = -1;
    int reachCount = -1;
    int wrongCount = -1;
    int marks = -1;
    int pose = -1;
    int started = -1;
    int skill = -1;
  };

  /* What's wrong with the list of moves, or nothing. */
  static std::string ProblemWithMoves(Params const& p) {
    cube::Mat3 const hold = HoldAxes(p);
    cube::Mat3 const square = cube::Multiply(cube::Transpose(hold), hold);
    double const volume = hold[0] * (hold[4] * hold[8] - hold[5] * hold[7]) -
        hold[1] * (hold[3] * hold[8] - hold[5] * hold[6]) +
        hold[2] * (hold[3] * hold[7] - hold[4] * hold[6]);
    bool isFrame = volume > 0.0;
    for (int i = 0; i < 9; ++i) {
      isFrame = isFrame && std::abs(square[i] - (i % 4 == 0 ? 1.0 : 0.0)) < 1e-3;
    }
    if (!isFrame) {
      return "holdAxes are three unit directions in the base frame, at right angles, right-handed";
    }
    if (std::string const problem = cube::ProblemWith(HandMoves(p), Cube::kSize);
        !problem.empty()) {
      return problem;
    }
    double weights = 0.0;
    for (CubeMove const& move : p.moves) {
      if (move.name.empty() || move.weight < 0.0) {
        return "each move needs a name and a weight from 0 on";
      }
      weights += move.weight;
    }
    return p.moves.empty() || weights > 0.0 ? "" : "one of the moves needs a weight";
  }

  /* The hold's axes in the base frame, as the columns of a rotation. */
  static cube::Mat3 HoldAxes(Params const& p) {
    cube::Mat3 baseFromHold{};
    for (int i = 0; i < 3; ++i) {
      for (int a = 0; a < 3; ++a) {
        baseFromHold[3 * i + a] = p.holdAxes[a][i];
      }
    }
    return baseFromHold;
  }

  /* Move `index` of the list, for a cube that lies in `rotation`. */
  [[nodiscard]] typename Track::Goal GoalOf(int index, cube::Mat3 const& rotation) const {
    cube::HandMove const move = _p.moves[index].InHand();
    int const held =
        cube::NearestRotation(cube::Multiply(cube::Transpose(_baseFromHold), rotation));
    cube::FrameTurn const turn = cube::InCube(move, Cube::kSize, held).value();
    if (turn.layer == 0) {
      return {
          .skill = Skill::Reorient,
          .orientation = cube::Multiply(_baseFromHold, cube::Rotations()[turn.orientation]),
          .move = index};
    }
    double const angle = cube::StepOf(move, Cube::kSize, held).angle;
    return {
        .skill = Skill::Turn,
        .axis = turn.axis,
        .angle = angle,
        .move = index,
        .side = turn.layer,
        .frame = angle > 0.0 ? turn.frame : -turn.frame};
  }

  void Begin(typename Track::Goal const& goal, bool rebase) {
    _seen.Begin(_p, goal, rebase);
    if (_isJudged) {
      // Also if only the source shows a snapped cube already.
      _true.Begin(
          _p,
          goal.move >= 0 ? GoalOf(goal.move, _true.rotation) : OnTrueCube(goal),
          rebase || (_seen.IsSnapped(_p) && !_true.IsSnapped(_p)));
    }
    _pending = false;
    _started = goal.skill != Skill::Hold;
  }

  /* Whether the source shows a cube that `last`'s can't have become by the move on now. Unless it
     says so, only with the layers near their detents, as in a fast turn a piece may be misread. */
  [[nodiscard]] bool IsAnother(Track const& last) const {
    constexpr double kNear = 0.35;
    if (!_isSaidToBe &&
        std::max(last.reading.maxLatticeError, _seen.reading.maxLatticeError) > kNear) {
      return false;
    }
    Track now = _seen;
    return !now.Follows(last);
  }

  /* The cube at rest before the layer at `side` had turned by about `turn` [rad, as
     TurnTracker::Turn]. In the middle of a turn, the pieces' own nearest places are no cube. */
  static typename Cube::Reading
  BeforeTurn(typename Cube::Reading const& now, int axis, int side, double turn) {
    cube::Mat3 const back = cube::AxisRotation(axis, side * turn);
    typename Cube::State state = now.state;
    for (int k = 0; k < Cube::kPieces; ++k) {
      if (side * cube::Apply(now.relative[k], Cube::Home(k))[axis] > 0.5) {
        state.orientation[k] = cube::NearestRotation(cube::Multiply(back, now.relative[k]));
      }
    }
    return Cube::AtRest(state);
  }

  /* `last`'s move goes on, as if it had begun on the cube that the source shows now. That cube lay
     in the hold as askew as the last one did then, but maybe another way round: the way that fits
     how it lies now best. */
  void Carry(Track const& last) {
    // It has rather gone on than back since the last look: decides at 45 deg.
    constexpr double kGoesOn = 0.08;
    Track const now = _seen;
    auto const inBase = [this](cube::Mat3 const& r) { return cube::Multiply(_baseFromHold, r); };
    cube::Mat3 const askew = cube::Multiply(
        last.Start(),
        cube::Transpose(inBase(cube::Rotations()[cube::NearestRotation(InHold(last.Start()))])));
    cube::Mat3 moved = last.Moved();
    if (last.Current().skill == Skill::Reorient) {
      cube::HandMove const move = _p.moves[last.Current().move].InHand();
      double const on = move.quarters * std::min(kGoesOn, last.Error());
      moved = cube::Multiply(
          cube::Multiply(inBase(cube::AxisRotation(move.axis, on)), cube::Transpose(_baseFromHold)),
          moved);
    }
    typename Track::Goal goal;
    double least = std::numeric_limits<double>::max();
    for (cube::Mat3 const& before : cube::Rotations()) {
      typename Track::Goal const from = GoalOf(last.Current().move, inBase(before));
      typename Cube::Reading reading = Cube::AtRest(now.reading.state);
      cube::Mat3 const start = cube::Multiply(askew, inBase(before));
      double turn = 0.0;
      if (from.side != 0) {
        double const about =
            last.Turned() + std::clamp(from.angle - last.Turned(), -kGoesOn, kGoesOn);
        reading = BeforeTurn(now.reading, from.axis, from.side, about);
        typename Cube::TurnTracker tracker =
            Cube::StartTurn(_p, reading, start, from.axis, from.angle, from.side);
        tracker.Update(now.reading);
        turn = tracker.Turn();
      }
      cube::Mat3 const expected = cube::Multiply(
          cube::Multiply(moved, start), cube::AxisRotation(from.axis, from.frame * turn));
      double const off = cube::Angle(cube::Multiply(cube::Transpose(expected), now.rotation));
      if (off < least) {
        least = off;
        goal = from;
        _seen.reading = reading;
        _seen.rotation = start;
      }
    }
    _seen.Begin(_p, goal, /*rebase*/ false);
    _seen.KeepTime(last);
    _seen.reading = now.reading;
    _seen.rotation = now.rotation;
  }

  /* The same goal for the true cube, in case the source takes its frame for another one: a turn
     about the same direction, and the same change of how the cube lies. */
  [[nodiscard]] typename Track::Goal OnTrueCube(typename Track::Goal goal) const {
    int const other =
        cube::NearestRotation(cube::Multiply(cube::Transpose(_seen.rotation), _true.rotation));
    if (other == 0) {
      return goal;
    }
    cube::Mat3 const& seenFromTrue = cube::Rotations()[other];
    if (goal.skill == Skill::Turn) {
      int const seenAxis = goal.axis;
      goal.axis = 0;
      while (std::abs(seenFromTrue[3 * seenAxis + goal.axis]) < 0.5) {
        ++goal.axis;
      }
      // If the axis points the other way, the sides change places, and their turn against each
      // other stays the same.
    }
    goal.orientation = cube::Multiply(goal.orientation, seenFromTrue);
    return goal;
  }

  /* Starts a goal drawn from the params' distributions. */
  void BeginDrawn(StepContext& ctx) {
    uint64_t state = ctx.Random(_random, _goals++);
    auto const index = [&state](std::size_t count) {
      int const n = static_cast<int>(count);
      return std::min(n - 1, static_cast<int>(std::floor(robotics::Uniform(state, 0.0, n))));
    };
    if (!_p.moves.empty()) {
      double total = 0.0;
      for (CubeMove const& move : _p.moves) {
        total += move.weight;
      }
      double left = robotics::Uniform(state, 0.0, total);
      int move = -1;
      for (std::size_t m = 0; m < _p.moves.size() && (move < 0 || left >= 0.0); ++m) {
        if (_p.moves[m].weight > 0.0) {
          move = static_cast<int>(m);
          left -= _p.moves[m].weight;
        }
      }
      Begin(GoalOf(move, _seen.rotation), /*rebase*/ false);
      return;
    }
    double const total = _p.skillWeights[0] + _p.skillWeights[1] + _p.skillWeights[2];
    double const pick = robotics::Uniform(state, 0.0, total);
    typename Track::Goal goal;
    if (pick < _p.skillWeights[0]) {
      std::vector<int> const axes = ReachableAxes();
      goal.skill = Skill::Turn;
      goal.axis = axes[index(axes.size())];
      goal.angle = _p.turnAnglesDeg[index(_p.turnAnglesDeg.size())] * std::numbers::pi / 180.0;
    } else if (pick < _p.skillWeights[0] + _p.skillWeights[1]) {
      goal.skill = Skill::Reorient;
      if (_p.reorientGoals == "uniform") {
        mochi::Quaternion const q = reorient::UniformRotation(state);
        goal.orientation = cube::FromQuaternion({q.data[0], q.data[1], q.data[2], q.data[3]});
      } else {
        int const axis = index(3);
        double const sign = index(2) == 0 ? 1.0 : -1.0;
        cube::Mat3 quarter = cube::AxisRotation(axis, sign * 0.5 * std::numbers::pi);
        for (double& v : quarter) {
          v = std::round(v);
        }
        goal.orientation =
            cube::Multiply(quarter, cube::Rotations()[cube::NearestRotation(_seen.rotation)]);
      }
    }
    Begin(goal, /*rebase*/ false);
  }

  /* Starts the external goal when it names a new move; returns whether it did. */
  bool TakeMove(StepContext& ctx) {
    int const move =
        _moveFeature < 0 ? _move : static_cast<int>(std::lround(ctx.Feature(_moveFeature)[0]));
    if (move == _lastMove) {
      return false;
    }
    _lastMove = move;
    typename Track::Goal goal;
    if (!_p.moves.empty()) {
      if (move >= static_cast<int>(_p.moves.size())) {
        ctx.Fail("externalGoal names move " + std::to_string(move) + ", which the list lacks");
        return false;
      }
      goal = move >= 0 ? GoalOf(move, _seen.rotation) : goal;
    } else if (move >= kTurns && move < kMoves) {
      goal = {.skill = Skill::Reorient, .orientation = cube::Rotations()[move - kTurns]};
    } else if (move >= 0 && move < kTurns) {
      goal = {.skill = Skill::Turn, .axis = move / 3, .angle = cube::TurnAngle(move)};
    }
    // A move that arrives before the cube snaps after an outcome off the lattice restarts at the
    // first snapped state, as the hold it replaces would have taken that state.
    Begin(goal, /*rebase*/ _seen.IsRebasing() && !_seen.IsSnapped(_p));
    return true;
  }

  /* The cube axes a turn may be about: each best aligned with one of turnAxes, or all three. */
  [[nodiscard]] std::vector<int> ReachableAxes() const {
    if (_p.turnAxes.empty()) {
      return {0, 1, 2};
    }
    std::vector<int> axes;
    for (std::array<double, 3> const& direction : _p.turnAxes) {
      cube::Vec3 const inCube = cube::Apply(cube::Transpose(_seen.rotation), direction);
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

  /* What the policy sees of the goal. */
  void WriteGoal(StepContext& ctx) {
    typename Track::Goal const& goal = _seen.Current();
    mochi::Span<float> const out = ctx.Output(_slots.goal);
    std::ranges::fill(out, 0.0f);
    out[static_cast<int>(goal.skill)] = 1.0f;
    ctx.Output(_slots.turnLayer)[0] = static_cast<float>(_seen.TurnLayer());
    if (goal.skill == Skill::Turn) {
      for (int i = 0; i < 3; ++i) {
        out[3 + i] = static_cast<float>(_seen.rotation[3 * i + goal.axis]);
      }
      double const remaining = goal.angle - _seen.Turned();
      out[6] = static_cast<float>(std::sin(goal.angle));
      out[7] = static_cast<float>(std::cos(goal.angle));
      out[8] = static_cast<float>(std::sin(remaining));
      out[9] = static_cast<float>(std::cos(remaining));
    }
    std::array<double, 6> const r6 =
        cube::Rot6d(cube::Multiply(_seen.Target(), cube::Transpose(_seen.rotation)));
    std::ranges::transform(r6, out.begin() + 10, [](double x) { return static_cast<float>(x); });
    WritePose(ctx, _seen.GoalPose());
    ctx.Output(_slots.started)[0] = _started ? 1.0f : 0.0f;
    if (_slots.skill >= 0) {
      ctx.Output(_slots.skill)[0] = static_cast<float>(_pending ? -1 : goal.move);
    }
  }

  void Write(StepContext& ctx) {
    auto const one = [&ctx](int slot, double value) {
      ctx.Output(slot)[0] = static_cast<float>(value);
    };
    Track const& scored = True();
    one(_slots.error, scored.Error());
    one(_slots.progress, scored.progress);
    one(_slots.success, scored.status == Status::Success ? 1.0 : 0.0);
    one(_slots.seenSuccess, _seen.status == Status::Success ? 1.0 : 0.0);
    one(_slots.wrongMove, scored.status == Status::WrongMove ? 1.0 : 0.0);
    one(_slots.status, static_cast<double>(scored.status));
    one(_slots.offAxis, scored.OffAxis());
    one(_slots.drift, scored.Drift());
    one(_slots.latticeError, scored.reading.maxLatticeError);
    one(_slots.turn, scored.Turned());
    one(_slots.reachCount, scored.reachCount);
    one(_slots.wrongCount, scored.wrongCount);
    one(_slots.marks, scored.newMarks);
    Cube::WriteState(scored.reading, ctx.Output(_slots.state));
    auto const write = [&ctx](int slot, cube::Vec3 const& twist) {
      std::ranges::transform(
          twist, ctx.Output(slot).begin(), [](double x) { return static_cast<float>(x); });
    };
    write(_slots.twist, Cube::Twists(scored.reading));
    write(_slots.seenTwist, Cube::Twists(_seen.reading));
    WriteGoal(ctx);
  }

  Params _p;
  Slots _slots;
  CubeReader<Cube> _seenReader;
  CubeReader<Cube> _trueReader;
  int _translation = -1;
  bool _external = false;
  int _moveFeature = -1;
  int _ready = -1;
  cube::Mat3 _baseFromHold{};
  int _move = -1;
  int _random = -1;
  double _dt = 0.0;

  Track _seen;
  /* The same goals on the true cube, when a source shows another one. */
  Track _true;
  bool _isJudged = false;
  bool _mayBeAnother = false;
  bool _isSaidToBe = false;
  /* Whether a turn or reorientation began in this step. */
  bool _started = false;
  int64_t _goals = 0;
  int _lastMove = -1;
  /* An outcome off the lattice: the next goal waits for a snapped state. */
  bool _pending = false;
};

} // namespace superdex::lab
