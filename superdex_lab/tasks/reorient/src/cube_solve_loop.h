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

#include "cube_goal.h"

#include <mochi_core/utils/quaternion.h>
#include <mochi_core/utils/transform_rt.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab {

/* A drawn scramble. */
template <typename Cube>
struct CubeScramble {
  typename Cube::State state;
  /* What the `depth` output says of it. */
  int depth = 0;
  /* Whether its depth is scramble_depth's, not a random share's. */
  bool isCurriculums = false;
};

/* The solve loop, such as cube_solve_plan: scrambles the cube at each reset, then has the planner
   name the goal's moves, one at a time, each from the cube as the last one left it. It plans from
   the cube as the lab's source shows it (`state`), and says "solved" by what that shows; the
   scramble and the score are the true cube's. */
template <typename Cube>
class CubeSolveLoop final : public Component {
 public:
  using Params = typename Cube::Params;
  using State = typename Cube::State;
  using Reading = typename Cube::Reading;

  static std::unique_ptr<CubeSolveLoop> Bind(BindContext& ctx, typename Cube::Planning planning) {
    auto const p = ctx.Params<Params>();
    auto loop = std::make_unique<CubeSolveLoop>();
    loop->_goal = CubeGoal<Cube>::Bind(ctx, p, /*planned*/ true);
    if (!loop->_goal) {
      return nullptr;
    }
    loop->_planning = std::move(planning);
    loop->_scrambles.Bind(ctx, p);
    loop->_object = ctx.Object(p.object);
    std::vector<std::string> const links =
        loop->_object >= 0 ? ctx.Links(loop->_object) : std::vector<std::string>{};
    for (std::size_t l = 0; l < links.size(); ++l) {
      loop->_center = links[l] == "center_link" ? static_cast<int>(l) : loop->_center;
      loop->_frame = links[l] == Cube::kFrameLink ? static_cast<int>(l) : loop->_frame;
      loop->_linkPiece.push_back(Cube::PieceOfLink(links[l]));
    }
    if (!ctx.Failed() && (loop->_center < 0 || loop->_frame < 0)) {
      ctx.Fail(std::string{"the cube has no center_link or "} + Cube::kFrameLink);
    }
    loop->_dt = 1.0 / std::round(1.0 / ctx.ControlDt());
    loop->_p = p;
    if (!p.state.empty()) {
      loop->_valid = ctx.Feature(p.state + ".valid");
      loop->_confident = ctx.Feature(p.state + ".confident");
      loop->_revision = ctx.Feature(p.state + ".revision");
      loop->_look = ctx.Feature(p.state + ".look");
    }
    Slots& s = loop->_slots;
    s.move = ctx.Output("move", 1);
    s.skill = ctx.Output("skill", 1);
    s.phase = ctx.Output("phase", 1);
    s.left = ctx.Output("left", 1);
    s.leftLow = ctx.Output("left_low", 1);
    s.solved = ctx.Output("solved", 1);
    s.falseSolved = ctx.Output("false_solved", 1);
    s.stuck = ctx.Output("stuck", 1);
    s.stuckReason = ctx.Output("stuck_reason", 1);
    s.startSnapped = ctx.Output("start_snapped", 1);
    s.endSnapped = ctx.Output("end_snapped", 1);
    s.depth = ctx.Output("depth", 1);
    s.curriculumDraw = ctx.Output("curriculum_draw", 1);
    s.fault = ctx.Output("fault", 1);
    s.turnAxis = ctx.Output("turn_axis", 1);
    s.settleTwist = ctx.Output("settle_twist", 1);
    return ctx.Failed() ? nullptr : std::move(loop);
  }

  void Reset(StepContext& ctx) override {
    _phase = Phase::Deciding;
    _step = {};
    _steps = 0;
    _holdingSince = -1.0;
    _held = false;
    _solved = false;
    _planRevision = 0.0f;
    _stuck = Stuck::No;
    _endedOff = 0;
    _startSnapped = true;
    _endSnapped = true;
    _leftMin = -1;
    _isLow = false;
    _failed.clear();
    _blindSteps = 0;
    _unsureSteps = 0;
    _isLook = false;
    _hasEnded = false;
    _scramble = {};
    if (_planner) {
      _planner->Reset();
      _judge->Reset();
    }
    _goal->SetMove(-1);
    _goal->Reset(ctx);
    // Now, not in the first Update: by then, a source shows the scrambled cube.
    Scramble(ctx);
    Write(ctx);
  }

  void Update(StepContext& ctx) override {
    if (ctx.Dt() <= 0.0) {
      _goal->Look(ctx);
      Decide(ctx);
      Write(ctx);
      return;
    }
    ++_steps;
    _isLow = false;
    bool const isRevised = _revision >= 0 && ctx.Feature(_revision)[0] != _planRevision;
    if (isRevised && _phase == Phase::Starting) {
      _phase = Phase::Gap; // Nobody must hear of a move that has just become pointless.
    }
    if (_phase == Phase::Gap) {
      _goal->SetMove(-1);
    } else if (_phase == Phase::Starting) {
      _goal->SetMove(Move());
    }
    _goal->AllowAnother(HasList() && (_isLook || isRevised), isRevised);
    _goal->Update(ctx);
    bool const ended = _phase == Phase::Running && _goal->Seen().status != Status::Pending;
    _hasEnded = _hasEnded || ended;
    if (ended) {
      _unsureSteps = 0;
      if (_goal->Seen().status == Status::Reached) {
        _failed.clear();
      } else if (HasList()) {
        _failed.push_back(_step.skill);
      }
    }
    if (_hasEnded && IsSure(ctx)) {
      CountEnding();
    }
    if (isRevised) {
      // The step was planned for a cube that isn't there, or it was called solved.
      _planRevision = ctx.Feature(_revision)[0];
      if (_planner) {
        _planner->Reset();
      }
      _solved = false;
      if (_phase != Phase::Running || !HasList()) {
        _goal->SetMove(-1);
        _phase = Phase::Deciding;
      } // Else the hands finish the move first, as without an order they may not get back.
    }
    _blindSteps = _valid >= 0 && ctx.Feature(_valid)[0] < 0.5f ? _blindSteps + 1 : 0;
    if (_blindSteps * _dt > kUnseenS && !IsSolved() && _stuck == Stuck::No) {
      _stuck = Stuck::Unseen;
    }
    switch (_phase) {
      case Phase::Gap:
        _phase = Phase::Starting;
        break;
      case Phase::Starting:
        _phase = Phase::Running;
        break;
      case Phase::Running:
        if (ended) {
          _phase = Phase::Deciding;
          Decide(ctx);
        }
        break;
      case Phase::Deciding:
      case Phase::Holding:
        Decide(ctx);
        break;
    }
    Write(ctx);
  }

 private:
  using Kind = cube::CubeStep::Kind;
  using Status = typename CubeGoal<Cube>::Status;
  enum class Phase : uint8_t { Deciding, Gap, Starting, Running, Holding };
  /* Why an attempt is stuck: held off the lattice for too long, too many steps in a row that ended
     off it, no plan from here, or no arrangement from the source for too long. */
  enum class Stuck : uint8_t { No, Unsnapped, OffLatticeEndings, NoPlan, Unseen };

  static constexpr int kStuckEndings = 3;
  static constexpr double kUnseenS = 1.0;

  struct Slots {
    int move = -1;
    int skill = -1;
    int phase = -1;
    int left = -1;
    int leftLow = -1;
    int solved = -1;
    int falseSolved = -1;
    int stuck = -1;
    int stuckReason = -1;
    int startSnapped = -1;
    int endSnapped = -1;
    int depth = -1;
    int curriculumDraw = -1;
    int fault = -1;
    int turnAxis = -1;
    int settleTwist = -1;
  };

  [[nodiscard]] bool HasList() const {
    return !_p.moves.empty();
  }

  /* The decided step as the goal's external move, or -1. */
  [[nodiscard]] int Move() const {
    if (HasList()) {
      return _step.kind == Kind::Turn || _step.kind == Kind::Reorient ? _step.skill : -1;
    }
    switch (_step.kind) {
      case Kind::Turn:
        return 3 * _step.axis + (_step.angle < 0.0 ? 1 : 0);
      case Kind::Reorient:
        return cube::kTurns + _step.orientation;
      case Kind::Unknown:
      case Kind::Solved:
        break;
    }
    return -1;
  }

  /* Puts the cube in a drawn state by turning each piece's links about the center from its place
     now, solved, to its place there. */
  void Scramble(StepContext& ctx) {
    Reading const& now = _goal->True().reading;
    if (now.maxLatticeError > cube::kAtRest) {
      ctx.Fail("the cube is off the lattice at reset");
      return;
    }
    if (!_planner) {
      // The solved state is the one that the asset rests in; every reset starts there.
      _solvedState = now.state;
      try {
        _planner = Cube::MakePlanner(ctx, _p, _planning, _solvedState);
        _judge = Cube::MakePlanner(ctx, _p, _planning, _solvedState);
      } catch (std::invalid_argument const& e) {
        ctx.Fail(e.what()); // The list's moves can't solve the cube.
      }
      if (!_judge) {
        _planner = nullptr;
        return;
      }
    } else if (now.state != _solvedState) {
      ctx.Fail("the cube is not solved at reset");
      return;
    }
    std::optional<CubeScramble<Cube>> const drawn = _scrambles.Draw(ctx, _solvedState);
    if (!drawn) {
      return;
    }
    _scramble = *drawn;
    if (_scramble.state == _solvedState) {
      return;
    }
    std::vector<mochi::TransformRT> links = ctx.LinkTransforms(_object);
    if (links.size() != _linkPiece.size()) {
      ctx.Fail("cannot read the cube's links");
      return;
    }
    auto const& q = links[_frame].GetRotation().data;
    cube::Mat3 const frame = cube::FromQuaternion({q[0], q[1], q[2], q[3]});
    mochi::Real3 const center = links[_center].GetTranslation();
    for (std::size_t l = 0; l < links.size(); ++l) {
      int const k = _linkPiece[l];
      if (k < 0) {
        continue;
      }
      cube::Mat3 const inCube = cube::Multiply(
          cube::Rotations()[_scramble.state.orientation[k]],
          cube::Transpose(cube::Rotations()[now.state.orientation[k]]));
      std::array<double, 4> const r =
          cube::ToQuaternion(cube::Multiply(cube::Multiply(frame, inCube), cube::Transpose(frame)));
      auto const real = [](double x) { return static_cast<mochi::real>(x); };
      mochi::Quaternion const turn{real(r[0]), real(r[1]), real(r[2]), real(r[3])};
      links[l] = mochi::TransformRT{
          turn * links[l].GetRotation(), center + turn * (links[l].GetTranslation() - center)};
    }
    ctx.SetLinkTransforms(_object, {links.data(), links.size()});
    cube::Mat3 rotation{};
    if (_goal->TrueReader().Read(ctx, rotation).state != _scramble.state) {
      ctx.Fail("the scramble did not read back");
    }
  }

  [[nodiscard]] bool IsSure(StepContext& ctx) const {
    return _confident < 0 || ctx.Feature(_confident)[0] >= 0.5f;
  }

  /* How the last step left the cube, at the first sure look after it. */
  void CountEnding() {
    _hasEnded = false;
    _endSnapped = _goal->Seen().reading.maxLatticeError <= cube::kAtRest;
    _endedOff = _endSnapped ? 0 : _endedOff + 1;
    if (Cube::CountsEndings(_p) && _endedOff >= kStuckEndings) {
      _stuck = Stuck::OffLatticeEndings;
    }
  }

  /* Between steps: plans the next one from the cube as it lies, or finds it solved. While a layer
     is off the lattice, it holds, and it's stuck once that takes too long. */
  void Decide(StepContext& ctx) {
    // A source may change its mind about a solved cube; without one, solved stays solved.
    if ((_solved && _confident < 0) || _stuck != Stuck::No || !_planner) {
      return;
    }
    _isLook = !IsSure(ctx);
    if (_isLook) {
      _phase = Phase::Holding;
      if (_unsureSteps++ * _dt > _p.maxUnsureS && !IsSolved()) {
        _stuck = Stuck::Unseen;
        return;
      }
      int const look = HasList() && ctx.Feature(_valid)[0] >= 0.5f
          ? static_cast<int>(std::lround(ctx.Feature(_look)[0]))
          : -1;
      if (look >= 0 && look < static_cast<int>(_p.moves.size())) {
        // The source asks for a move that shows it more.
        _solved = false;
        _step = {.kind = Kind::Turn, .skill = look, .left = _step.left};
        _phase = Phase::Gap;
      }
      return;
    }
    _unsureSteps = 0;
    Reading const& reading = _goal->Seen().reading;
    cube::HeldCube held = Held(_goal->Seen());
    held.avoid = _failed;
    bool const snapped = reading.maxLatticeError <= cube::kAtRest;
    cube::CubeStep step;
    if (snapped || Cube::PlansOffLattice(_p)) {
      step = _planner->Next(held);
    }
    if (!snapped && (step.kind == Kind::Unknown || step.kind == Kind::Solved)) {
      if (Cube::HeldTooLong(Hold()) && !_held) {
        _held = true;
        _stuck =
            Cube::kWaitsWhileSolvable && _planner->CanSolve(held) ? Stuck::No : Stuck::Unsnapped;
      }
      return;
    }
    _holdingSince = -1.0;
    _held = false;
    _startSnapped = snapped;
    _solved = step.kind == Kind::Solved;
    switch (step.kind) {
      case Kind::Unknown:
        _stuck = Stuck::NoPlan;
        break;
      case Kind::Solved:
        _step.left = 0;
        _phase = Phase::Deciding;
        break;
      case Kind::Turn:
      case Kind::Reorient:
        _step = step;
        _phase = Phase::Gap;
        break;
    }
    // Progress is the true cube's, and counts only here, when a step is planned.
    int const left = step.kind == Kind::Unknown ? -1 : _goal->IsExact() ? _step.left : TrueLeft();
    if (left >= 0) {
      _isLow = _leftMin >= 0 && left < _leftMin;
      _leftMin = _leftMin < 0 || _isLow ? left : _leftMin;
    }
  }

  /* The steps that the true cube has left to solved, or -1 if they can't be planned. */
  int TrueLeft() {
    typename CubeGoal<Cube>::Track const& cube = _goal->True();
    if (cube.reading.maxLatticeError > cube::kAtRest && !Cube::PlansOffLattice(_p)) {
      return -1;
    }
    cube::CubeStep const step = _judge->Next(Held(cube));
    return step.kind == Kind::Unknown ? -1 : step.left;
  }

  [[nodiscard]] cube::HeldCube Held(typename CubeGoal<Cube>::Track const& cube) const {
    auto const& pieces = cube.reading.state.orientation;
    return {.pieces = {pieces.begin(), pieces.end()}, .rotation = _goal->InHold(cube.rotation)};
  }

  /* Waits another step; for how long now [s]. */
  double Hold() {
    double const now = static_cast<double>(_steps) * _dt;
    _holdingSince = _holdingSince < 0.0 ? now : _holdingSince;
    _phase = Phase::Holding;
    return now - _holdingSince;
  }

  /* Whether the planner says so, and it's true. */
  [[nodiscard]] bool IsSolved() const {
    Reading const& reading = _goal->True().reading;
    return _solved && reading.maxLatticeError <= cube::kAtRest &&
        Cube::IsSolved(reading.state, _solvedState);
  }

  void Write(StepContext& ctx) {
    auto const one = [&ctx](int slot, double value) {
      ctx.Output(slot)[0] = static_cast<float>(value);
    };
    // The next step's physics and terms see the goal that is set in this update.
    typename CubeGoal<Cube>::Track const& scored = _goal->True();
    bool const turning = _phase == Phase::Running && scored.TurnLayer() != 0;
    one(_slots.move, Move());
    // With a list, the move that is on now, which a script plays.
    one(_slots.skill, HasList() ? _goal->Seen().Current().move : _step.skill);
    one(_slots.phase, static_cast<double>(_phase));
    one(_slots.left, _step.left);
    one(_slots.leftLow, _isLow ? 1.0 : 0.0);
    one(_slots.solved, IsSolved() ? 1.0 : 0.0);
    one(_slots.falseSolved, _solved && !IsSolved() ? 1.0 : 0.0);
    one(_slots.stuck, _stuck != Stuck::No ? 1.0 : 0.0);
    one(_slots.stuckReason, static_cast<double>(_stuck));
    one(_slots.startSnapped, _startSnapped ? 1.0 : 0.0);
    one(_slots.endSnapped, _endSnapped ? 1.0 : 0.0);
    one(_slots.depth, _scramble.depth);
    one(_slots.curriculumDraw, _scramble.isCurriculums ? 1.0 : 0.0);
    // The goal's first hold starts on the solved cube, so its first step flags the scramble itself.
    one(_slots.fault, _steps > 1 && scored.status == Status::WrongMove ? 1.0 : 0.0);
    int const turnAxis = turning ? scored.Current().axis : -1;
    one(_slots.turnAxis, turnAxis);
    one(_slots.settleTwist, Cube::SettleTwist(scored.reading, turnAxis, scored.TurnLayer()));
    if (Cube::kPoseFromMove && !HasList()) {
      _goal->WritePose(
          ctx,
          _step.kind == Kind::Reorient ? cube::Rotations()[_step.orientation]
                                       : _goal->Seen().rotation);
    }
  }

  Params _p;
  typename Cube::Planning _planning;
  std::unique_ptr<CubeGoal<Cube>> _goal;
  std::unique_ptr<cube::CubePlanner> _planner;
  /* Counts the true cube's steps to solved, when the source shows another one. */
  std::unique_ptr<cube::CubePlanner> _judge;
  typename Cube::Scrambles _scrambles;
  Slots _slots;
  int _object = -1;
  int _center = -1;
  int _frame = -1;
  /* Each link's piece when the scramble turns it, else -1. */
  std::vector<int> _linkPiece;
  double _dt = 0.05;
  State _solvedState;
  /* The source's, or -1 without one. */
  int _valid = -1;
  int _confident = -1;
  int _revision = -1;
  int _look = -1;

  Phase _phase = Phase::Deciding;
  cube::CubeStep _step;
  int64_t _steps = 0;
  double _holdingSince = -1.0;
  /* The source's `revision` when it was last planned from. */
  float _planRevision = 0.0f;
  /* Whether this hold has been judged. */
  bool _held = false;
  bool _solved = false;
  Stuck _stuck = Stuck::No;
  int _endedOff = 0;
  bool _startSnapped = true;
  bool _endSnapped = true;
  int _leftMin = -1;
  bool _isLow = false;
  /* The moves of the list that have failed since the last one that worked, the latest last. */
  std::vector<int> _failed;
  /* How long the source has shown nothing at all. */
  int64_t _blindSteps = 0;
  /* How long it hasn't been sure since the last step, or since it last was. */
  int64_t _unsureSteps = 0;
  /* The step on now, if any, is one that the source asked for, to see more. */
  bool _isLook = false;
  /* A step has ended, and the source hasn't been sure since of how it left the cube. */
  bool _hasEnded = false;
  CubeScramble<Cube> _scramble;
};

} // namespace superdex::lab
