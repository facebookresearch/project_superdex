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

#include <superdex_lab/tasks/cube_math.h>
#include <superdex_lab/tasks/cube_skill_goal.h>
#include "reorient_math.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

constexpr std::string_view kCubeSkillGoal = "cube_skill_goal";
constexpr std::string_view kGoalKey = "goal";

constexpr std::string_view kSequence = "sequence";
constexpr std::string_view kSingle = "single";
constexpr std::string_view kExternal = "external";
constexpr std::string_view kQuarter = "quarter";
constexpr std::string_view kUniform = "uniform";

constexpr int kGoalWidth = 16;
constexpr int kReference = 0;
constexpr double kPi = std::numbers::pi;

enum class Skill : uint8_t { Turn, Reorient, Hold };
enum class Status : uint8_t { None, Success, WrongMove, Timeout };

struct CubeSkillGoalParams {
  std::string object;
  std::vector<std::string> corners;
  std::array<double, 3> diagonal{1.0, 1.0, 1.0};
  std::string mode{kSequence};
  std::array<double, 3> skillWeights{1.0, 0.0, 0.0};
  std::vector<std::array<double, 3>> turnAxes;
  std::vector<double> turnAnglesDeg{90.0, -90.0, 180.0};
  std::string reorientGoals{kQuarter};
  double latticeTol = 0.2;
  double turnTol = 0.2;
  double orientTol = 0.3;
  int holdSteps = 3;
  double goalTimeoutS = 0.0;
  double turnMarkDeg = 0.0;
  std::optional<std::string> externalGoal;
  bool recover = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::CubeSkillGoalParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(corners)
  MOCHI_FIELD(diagonal)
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
  MOCHI_FIELD(turnMarkDeg)
  MOCHI_FIELD(externalGoal)
  MOCHI_FIELD(recover)
  MOCHI_STRUCT_END()
};

/* Each output's slot. */
struct Slots {
  int goal = -1;
  int error = -1;
  int progress = -1;
  int success = -1;
  int wrongMove = -1;
  int status = -1;
  int offAxis = -1;
  int latticeError = -1;
  int twist = -1;
  int turn = -1;
  int state = -1;
  int reachable = -1;
  int reachCount = -1;
  int wrongCount = -1;
  int marks = -1;
  int pose = -1;
};

class CubeSkillGoal final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<CubeSkillGoalParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    double const weights = p.skillWeights[0] + p.skillWeights[1] + p.skillWeights[2];
    bool const external = p.mode == kExternal;
    if (p.object.empty() || p.corners.size() != cube::kCorners) {
      ctx.Fail("needs an object and 8 corners, the reference first");
    } else if (p.mode != kSequence && p.mode != kSingle && !external) {
      ctx.Fail("mode is sequence, single or external");
    } else if (external != p.externalGoal.has_value()) {
      ctx.Fail("an externalGoal feature goes with mode external, and only with it");
    } else if (
        !external &&
        (!(weights > 0.0) ||
         std::any_of(
             p.skillWeights.begin(), p.skillWeights.end(), [](double w) { return w < 0.0; }))) {
      ctx.Fail("skillWeights must be non-negative with a positive sum");
    } else if (p.skillWeights[0] > 0.0 && p.turnAnglesDeg.empty()) {
      ctx.Fail("turn goals need turnAnglesDeg");
    } else if (p.reorientGoals != kQuarter && p.reorientGoals != kUniform) {
      ctx.Fail("reorientGoals is quarter or uniform");
    } else if (p.holdSteps < 1 || p.goalTimeoutS < 0.0 || !(p.turnMarkDeg >= 0.0)) {
      ctx.Fail("holdSteps must be at least 1, and goalTimeoutS and turnMarkDeg not negative");
    }
    for (double const angle : p.turnAnglesDeg) {
      double const quarters = angle / 90.0;
      if (std::abs(quarters - std::round(quarters)) > 1e-9 || std::round(quarters) == 0.0 ||
          std::abs(angle) > 180.0) {
        ctx.Fail("turnAnglesDeg are +-90 or +-180");
      }
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto goal = std::make_unique<CubeSkillGoal>();
    goal->_p = p;
    for (std::string const& corner : p.corners) {
      goal->_corners.push_back(ctx.Feature(names::FeatureOf(corner, names::kRotationFromBaseQuat)));
    }
    (void)ctx.Object(p.object); // Refuses a robot's part, which may be in another frame.
    goal->_translation = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
    if (p.externalGoal) {
      goal->_external = ctx.Feature(*p.externalGoal);
    }
    goal->_random = ctx.Random(kGoalKey);
    goal->_dt = ctx.ControlDt();
    Slots& s = goal->_slots;
    s.goal = ctx.Output("goal", kGoalWidth);
    s.error = ctx.Output("error", 1);
    s.progress = ctx.Output("progress", 1);
    s.success = ctx.Output("success", 1);
    s.wrongMove = ctx.Output("wrong_move", 1);
    s.status = ctx.Output("status", 1);
    s.offAxis = ctx.Output("off_axis", 1);
    s.latticeError = ctx.Output("lattice_error", 1);
    s.twist = ctx.Output("twist", 3);
    s.turn = ctx.Output("turn", 1);
    s.state = ctx.Output("state", 2 * cube::kCorners);
    s.reachable = ctx.Output("reachable", cube::kTurns + cube::kRotations);
    s.reachCount = ctx.Output("reach_count", 1);
    s.wrongCount = ctx.Output("wrong_count", 1);
    s.marks = ctx.Output("marks", 1);
    s.pose = ctx.Output("pose", 7, /*isPose*/ true);
    return ctx.Failed() ? nullptr : std::move(goal);
  }

  void Reset(StepContext& ctx) override {
    _offAxis = 0.0;
    _goals = 0;
    _reachCount = 0;
    _wrongCount = 0;
    _lastExternal = -1;
    cube::Reading const reading = Read(ctx);
    if (_external >= 0) {
      StartHold(ctx, reading);
      TakeExternal(ctx, reading);
    } else {
      StartDrawn(ctx, reading);
    }
    Write(ctx, reading, 0.0, 0, Status::None);
  }

  void Update(StepContext& ctx) override {
    cube::Reading const reading = Read(ctx);
    if (ctx.Dt() <= 0.0) {
      Write(ctx, reading, 0.0, 0, Status::None);
      return;
    }
    if (_external >= 0 && TakeExternal(ctx, reading)) {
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
        WriteGoal(ctx, reading);
      } else {
        _start = reading.state;
        _goalState = reading.state;
      }
    }
    double const error = Score(ctx, reading);
    double const progress = _previousError - error;
    _previousError = error;
    ++_goalSteps;
    int const marks = MarksReached();
    int const newMarks = std::max(0, marks - _marks);
    _marks = std::max(_marks, marks);

    bool const settled = IsSettled(reading.state);
    if (settled && snapped && !_turn) {
      _start = reading.state;
      _goalState = reading.state;
    }
    bool const allowed =
        settled || (_turn ? _turn->Allowed(reading.state) : reading.state == _start);
    if (snapped) {
      _settle.clear();
    }
    bool const atGoal = snapped && reading.state == _goalState && error < Tolerance();
    _hold = atGoal ? _hold + 1 : 0;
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
    if (status != Status::None) {
      if (snapped || (_p.recover && _external < 0 && IsPuzzleState(reading))) {
        StartNext(ctx, reading);
      } else if (_external >= 0) {
        // An external goal holds at once, as after a snapped outcome; the hold takes the puzzle
        // state the cube first snaps into, so a layer settling either way is no wrong move.
        StartNext(ctx, reading);
        _rebase = true;
      } else {
        _pending = true;
      }
    }
  }

 private:
  cube::Reading Read(StepContext& ctx) {
    std::array<cube::Mat3, cube::kCorners> corners{};
    for (int k = 0; k < cube::kCorners; ++k) {
      mochi::Span<float const> const q = ctx.Feature(_corners[k]);
      corners[k] = cube::FromQuaternion({q[0], q[1], q[2], q[3]});
    }
    _cubeFromBase = corners[kReference];
    return cube::Read(corners, kReference, _p.diagonal);
  }

  /* The marks every turnMarkDeg toward the turn goal that the measured turn has passed (a half
     turn's either way), short of the goal (whose reward is success's); 0 without a turn goal or
     marks. */
  [[nodiscard]] int MarksReached() const {
    if (!_turn || _p.turnMarkDeg <= 0.0) {
      return 0;
    }
    double const goal = std::abs(_turn->GoalAngle());
    double const toward = goal > 0.75 * kPi
        ? std::abs(_turn->Turn())
        : std::copysign(1.0, _turn->GoalAngle()) * _turn->Turn();
    double const step = _p.turnMarkDeg * kPi / 180.0;
    int const marks = static_cast<int>(std::floor(std::max(toward, 0.0) / step + 1e-9));
    return std::min(marks, static_cast<int>(std::ceil(goal / step - 1e-9)) - 1);
  }

  [[nodiscard]] double Tolerance() const {
    return _skill == Skill::Turn ? _p.turnTol : _p.orientTol;
  }

  /* The goal's error now [rad]; also tracks the turn and the off-axis rotation. */
  double Score(StepContext& /*ctx*/, cube::Reading const& reading) {
    _offAxis = 0.0;
    if (_turn) {
      _turn->Update(reading);
      _offAxis = _turn->OffAxis();
      return _turn->Error();
    }
    for (int k = 0; k < cube::kCorners; ++k) {
      cube::Mat3 const moved = cube::Multiply(
          reading.relative[k], cube::Transpose(cube::Rotations()[_start.orientation[k]]));
      _offAxis = std::max(_offAxis, cube::Angle(moved));
    }
    return _skill == Skill::Reorient
        ? cube::Angle(cube::Multiply(cube::Transpose(_goalOrientation), _cubeFromBase))
        : 0.0;
  }

  /* Starts a goal drawn from the params' distributions. */
  void StartDrawn(StepContext& ctx, cube::Reading const& reading) {
    uint64_t state = ctx.Random(_random, _goals);
    double const total = _p.skillWeights[0] + _p.skillWeights[1] + _p.skillWeights[2];
    double const pick = robotics::Uniform(state, 0.0, total);
    if (pick < _p.skillWeights[0]) {
      std::vector<int> const axes = ReachableAxes();
      int const axis = axes[DrawIndex(state, static_cast<int>(axes.size()))];
      double const degrees =
          _p.turnAnglesDeg[DrawIndex(state, static_cast<int>(_p.turnAnglesDeg.size()))];
      StartTurn(reading, axis, degrees * kPi / 180.0);
    } else if (pick < _p.skillWeights[0] + _p.skillWeights[1]) {
      cube::Mat3 goal{};
      if (_p.reorientGoals == kUniform) {
        mochi::Quaternion const q = reorient::UniformRotation(state);
        goal = cube::FromQuaternion({q.data[0], q.data[1], q.data[2], q.data[3]});
      } else {
        int const axis = DrawIndex(state, 3);
        double const sign = DrawIndex(state, 2) == 0 ? 1.0 : -1.0;
        cube::Mat3 quarter = cube::AxisRotation(axis, sign * 0.5 * kPi);
        for (double& v : quarter) {
          v = std::round(v);
        }
        goal = cube::Multiply(quarter, Aligned());
      }
      StartReorient(reading, goal);
    } else {
      StartHold(ctx, reading);
    }
    ++_goals;
  }

  /* Starts the external goal when its feature names a new move; returns whether it did. */
  bool TakeExternal(StepContext& ctx, cube::Reading const& reading) {
    int const move = static_cast<int>(std::lround(ctx.Feature(_external)[0]));
    if (move == _lastExternal) {
      return false;
    }
    _lastExternal = move;
    bool const rebase = _rebase && reading.maxLatticeError >= _p.latticeTol;
    if (IsMove(move)) {
      StartMove(reading, move);
    } else {
      StartHold(ctx, reading);
    }
    if (rebase) {
      // A move that arrives before the cube snaps after an outcome off the lattice restarts at the
      // first snapped state, as the hold it replaces would have taken that state.
      _rebase = true;
      _rebaseMove = move;
    }
    ++_goals;
    WriteGoal(ctx, reading);
    return true;
  }

  /* The goal after an outcome: a hold for an external goal (until its feature changes), else a
     drawn one. */
  void StartNext(StepContext& ctx, cube::Reading const& reading) {
    if (_external >= 0) {
      StartHold(ctx, reading);
    } else {
      StartDrawn(ctx, reading);
    }
    WriteGoal(ctx, reading);
  }

  /* Whether external `move` is a turn or a reorientation (else a hold). */
  static bool IsMove(int move) {
    return move >= 0 && move < cube::kTurns + cube::kRotations;
  }

  /* Starts external turn or reorientation `move` from `reading`. */
  void StartMove(cube::Reading const& reading, int move) {
    if (move < cube::kTurns) {
      StartTurn(reading, move / 3, cube::TurnAngle(move));
    } else {
      StartReorient(reading, cube::Rotations()[move - cube::kTurns]);
    }
  }

  /* Whether `state` is one a goal started off the lattice may settle into (see recover). */
  [[nodiscard]] bool IsSettled(cube::State const& state) const {
    return std::find(_settle.begin(), _settle.end(), state) != _settle.end();
  }

  /* Whether the corners' nearest lattice rotations put one corner in each slot. */
  static bool IsPuzzleState(cube::Reading const& reading) {
    std::array<bool, cube::kCorners> taken{};
    for (int const slot : reading.slot) {
      if (taken[slot]) {
        return false;
      }
      taken[slot] = true;
    }
    return true;
  }

  void Begin(Skill skill, cube::Reading const& reading) {
    _pending = false;
    _rebase = false;
    _rebaseMove = -1;
    _settle.clear();
    if (_p.recover && reading.maxLatticeError >= _p.latticeTol) {
      // The half twisted furthest off the lattice may settle into either neighbouring detent.
      cube::Vec3 const twist = cube::LayerTwists(reading, kReference);
      int axis = 0;
      for (int a = 1; a < 3; ++a) {
        axis = std::abs(twist[a]) > std::abs(twist[axis]) ? a : axis;
      }
      for (double const angle : {0.5 * kPi, -0.5 * kPi}) {
        _settle.push_back(cube::Turned(reading.state, kReference, axis, angle, _p.diagonal));
      }
    }
    _skill = skill;
    _start = reading.state;
    _goalState = reading.state;
    _startOrientation = _cubeFromBase;
    _goalOrientation = _cubeFromBase;
    _turn.reset();
    _hold = 0;
    _goalSteps = 0;
    _marks = 0;
  }

  void StartTurn(cube::Reading const& reading, int axis, double angle) {
    Begin(Skill::Turn, reading);
    _turn.emplace(reading, kReference, axis, angle, _p.diagonal);
    _goalState = _turn->Goal();
    _previousError = _turn->Error();
  }

  void StartReorient(cube::Reading const& reading, cube::Mat3 const& goal) {
    Begin(Skill::Reorient, reading);
    _goalOrientation = goal;
    _previousError = cube::Angle(cube::Multiply(cube::Transpose(goal), _cubeFromBase));
  }

  void StartHold(StepContext& /*ctx*/, cube::Reading const& reading) {
    Begin(Skill::Hold, reading);
    _previousError = 0.0;
  }

  /* The cube's orientation in the base frame snapped to the nearest frame-aligned one. */
  [[nodiscard]] cube::Mat3 Aligned() const {
    return cube::Rotations()[cube::NearestRotation(_cubeFromBase)];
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
      if (std::find(axes.begin(), axes.end(), best) == axes.end()) {
        axes.push_back(best);
      }
    }
    return axes;
  }

  static int DrawIndex(uint64_t& state, int count) {
    return std::min(count - 1, static_cast<int>(std::floor(robotics::Uniform(state, 0.0, count))));
  }

  void WriteGoal(StepContext& ctx, cube::Reading const& /*reading*/) {
    mochi::Span<float> const out = ctx.Output(_slots.goal);
    std::fill(out.begin(), out.end(), 0.0f);
    out[static_cast<int>(_skill)] = 1.0f;
    if (_turn) {
      int const a = _turn->Axis();
      for (int i = 0; i < 3; ++i) {
        out[3 + i] = static_cast<float>(_cubeFromBase[3 * i + a]);
      }
      double const remaining = _turn->GoalAngle() - _turn->Turn();
      out[6] = static_cast<float>(std::sin(_turn->GoalAngle()));
      out[7] = static_cast<float>(std::cos(_turn->GoalAngle()));
      out[8] = static_cast<float>(std::sin(remaining));
      out[9] = static_cast<float>(std::cos(remaining));
    }
    cube::Mat3 const target = _skill == Skill::Reorient ? _goalOrientation : _startOrientation;
    std::array<double, 6> const r6 =
        cube::Rot6d(cube::Multiply(target, cube::Transpose(_cubeFromBase)));
    for (int i = 0; i < 6; ++i) {
      out[10 + i] = static_cast<float>(r6[i]);
    }
    mochi::Span<float> const pose = ctx.Output(_slots.pose);
    mochi::Span<float const> const t = ctx.Feature(_translation);
    std::array<double, 4> const q =
        cube::ToQuaternion(_skill == Skill::Reorient ? _goalOrientation : _cubeFromBase);
    for (int i = 0; i < 3; ++i) {
      pose[i] = t[i];
    }
    for (int i = 0; i < 4; ++i) {
      pose[3 + i] = static_cast<float>(q[i]);
    }
  }

  void
  Write(StepContext& ctx, cube::Reading const& reading, double progress, int marks, Status status) {
    auto const one = [&ctx](int slot, double value) {
      ctx.Output(slot)[0] = static_cast<float>(value);
    };
    one(_slots.error, _previousError);
    one(_slots.progress, progress);
    one(_slots.success, status == Status::Success ? 1.0 : 0.0);
    one(_slots.wrongMove, status == Status::WrongMove ? 1.0 : 0.0);
    one(_slots.status, static_cast<double>(status));
    one(_slots.offAxis, _offAxis);
    one(_slots.latticeError, reading.maxLatticeError);
    one(_slots.turn, _turn ? _turn->Turn() : 0.0);
    one(_slots.reachCount, _reachCount);
    one(_slots.wrongCount, _wrongCount);
    one(_slots.marks, marks);
    cube::Vec3 const twist = cube::LayerTwists(reading, kReference);
    mochi::Span<float> const twistOut = ctx.Output(_slots.twist);
    for (int i = 0; i < 3; ++i) {
      twistOut[i] = static_cast<float>(twist[i]);
    }
    mochi::Span<float> const state = ctx.Output(_slots.state);
    for (int k = 0; k < cube::kCorners; ++k) {
      state[k] = static_cast<float>(reading.slot[k]);
      state[cube::kCorners + k] = static_cast<float>(reading.state.orientation[k]);
    }
    mochi::Span<float> const reachable = ctx.Output(_slots.reachable);
    std::fill(reachable.begin(), reachable.end(), 0.0f);
    bool const turns = _external >= 0 || _p.skillWeights[0] > 0.0;
    bool const reorients = _external >= 0 || _p.skillWeights[1] > 0.0;
    if (turns) {
      for (int const axis : ReachableAxes()) {
        for (int a = 0; a < 3; ++a) {
          reachable[3 * axis + a] = 1.0f;
        }
      }
    }
    for (int g = 0; reorients && g < cube::kRotations; ++g) {
      reachable[cube::kTurns + g] = 1.0f;
    }
    WriteGoal(ctx, reading);
  }

  CubeSkillGoalParams _p;
  Slots _slots;
  std::vector<int> _corners;
  int _translation = -1;
  int _external = -1;
  int _random = -1;
  double _dt = 0.0;

  Skill _skill = Skill::Hold;
  cube::State _start;
  cube::State _goalState;
  cube::Mat3 _cubeFromBase{};
  cube::Mat3 _startOrientation{};
  cube::Mat3 _goalOrientation{};
  std::optional<cube::TurnTracker> _turn;
  double _previousError = 0.0;
  double _offAxis = 0.0;
  int _hold = 0;
  int _goalSteps = 0;
  int _marks = 0;
  int64_t _goals = 0;
  int _reachCount = 0;
  int _wrongCount = 0;
  int _lastExternal = -1;
  /// An outcome off the lattice: the next goal waits for a snapped state.
  bool _pending = false;
  /// An external hold started off the lattice: its puzzle state is the first snapped one.
  bool _rebase = false;
  /// The external turn or reorientation to restart at the first snapped state, with _rebase.
  int _rebaseMove = -1;
  /// With recover, for a goal started off the lattice until the cube first snaps: the states its
  /// most twisted half may settle into, which are no wrong move (and a reorientation or hold
  /// takes as its own).
  std::vector<cube::State> _settle;
};

} // namespace

void RegisterCubeSkillGoal(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = kCubeSkillGoal, .make = &CubeSkillGoal::Make});
}

} // namespace superdex::lab
