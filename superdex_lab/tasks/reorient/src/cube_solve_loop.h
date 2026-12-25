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
   name the goal's moves, one at a time, each from the cube as the last one left it. */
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
    Slots& s = loop->_slots;
    s.move = ctx.Output("move", 1);
    s.skill = ctx.Output("skill", 1);
    s.phase = ctx.Output("phase", 1);
    s.left = ctx.Output("left", 1);
    s.leftLow = ctx.Output("left_low", 1);
    s.solved = ctx.Output("solved", 1);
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
    _unsnappedSince = -1.0;
    _held = false;
    _solved = false;
    _stuck = Stuck::No;
    _endedOff = 0;
    _startSnapped = true;
    _endSnapped = true;
    _leftMin = -1;
    _scramble = {};
    if (_planner) {
      _planner->Reset();
    }
    _goal->SetMove(-1);
    _goal->Reset(ctx);
    Write(ctx);
  }

  void Update(StepContext& ctx) override {
    if (ctx.Dt() <= 0.0) {
      // The reset's update: the goal reads the solved cube, then the scramble and the first
      // decision.
      _goal->Update(ctx);
      Scramble(ctx);
      Decide(ctx);
      Write(ctx);
      return;
    }
    ++_steps;
    if (_phase == Phase::Gap) {
      _goal->SetMove(-1);
    } else if (_phase == Phase::Starting) {
      _goal->SetMove(Move());
    }
    _goal->Update(ctx);
    switch (_phase) {
      case Phase::Gap:
        _phase = Phase::Starting;
        break;
      case Phase::Starting:
        _phase = Phase::Running;
        break;
      case Phase::Running:
        if (_goal->LastStatus() != CubeGoal<Cube>::Status::None) {
          _phase = Phase::Deciding;
          Decide(ctx, /*ended*/ true);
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
  enum class Phase : uint8_t { Deciding, Gap, Starting, Running, Holding };
  /* Why an attempt is stuck: held off the lattice for too long, too many steps in a row that ended
     off it, or no way to solve the cube from here. */
  enum class Stuck : uint8_t { No, Unsnapped, OffLatticeEndings, NoPlan };

  /* Between steps, a layer this far off the lattice holds the last goal [rad]. */
  static constexpr double kLatticeTol = 0.2;
  static constexpr int kStuckEndings = 3;

  struct Slots {
    int move = -1;
    int skill = -1;
    int phase = -1;
    int left = -1;
    int leftLow = -1;
    int solved = -1;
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

  /* The decided step as the goal's external move, or -1. */
  [[nodiscard]] int Move() const {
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
    cube::Mat3 rotation{};
    Reading const now = _goal->Reader().Read(ctx, rotation);
    if (now.maxLatticeError > kLatticeTol) {
      ctx.Fail("the cube is off the lattice at reset");
      return;
    }
    if (!_planner) {
      // The solved state is the one that the asset rests in; every reset starts there.
      _solvedState = now.state;
      _planner = Cube::MakePlanner(ctx, _p, _planning, _solvedState);
      if (!_planner) {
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
    if (_goal->Reader().Read(ctx, rotation).state != _scramble.state) {
      ctx.Fail("the scramble did not read back");
    }
  }

  /* Between steps: plans the next one from the cube as it lies, or finds it solved. While a layer
     is off the lattice, it holds, and it's stuck once that takes too long. */
  void Decide(StepContext& ctx, bool ended = false) {
    if (_solved || _stuck != Stuck::No || !_planner) {
      return;
    }
    cube::HeldCube held;
    Reading const reading = _goal->Reader().Read(ctx, held.rotation);
    held.pieces.assign(reading.state.orientation.begin(), reading.state.orientation.end());
    bool const snapped = reading.maxLatticeError <= kLatticeTol;
    if (ended) {
      _endSnapped = snapped;
      _endedOff = snapped ? 0 : _endedOff + 1;
      if (Cube::CountsEndings(_p) && _endedOff >= kStuckEndings) {
        _stuck = Stuck::OffLatticeEndings;
        return;
      }
    }
    cube::CubeStep step;
    if (snapped || Cube::PlansOffLattice(_p)) {
      step = _planner->Next(held);
    }
    if (!snapped && (step.kind == Kind::Unknown || step.kind == Kind::Solved)) {
      Hold(held);
      return;
    }
    _unsnappedSince = -1.0;
    _held = false;
    _startSnapped = snapped;
    switch (step.kind) {
      case Kind::Unknown:
        _stuck = Stuck::NoPlan;
        break;
      case Kind::Solved:
        _solved = true;
        _step.left = 0;
        _phase = Phase::Deciding;
        break;
      case Kind::Turn:
      case Kind::Reorient:
        _step = step;
        _phase = Phase::Gap;
        break;
    }
  }

  void Hold(cube::HeldCube const& cube) {
    double const now = static_cast<double>(_steps) * _dt;
    _unsnappedSince = _unsnappedSince < 0.0 ? now : _unsnappedSince;
    _phase = Phase::Holding;
    if (!_held && Cube::HeldTooLong(now - _unsnappedSince)) {
      _held = true;
      _stuck = Cube::kWaitsWhileSolvable && _planner->CanSolve(cube) ? Stuck::No : Stuck::Unsnapped;
    }
  }

  void Write(StepContext& ctx) {
    auto const one = [&ctx](int slot, double value) {
      ctx.Output(slot)[0] = static_cast<float>(value);
    };
    // The next step's physics and terms see the goal that is set in this update.
    bool const turning = _phase == Phase::Running && _step.kind == Kind::Turn;
    one(_slots.move, Move());
    one(_slots.skill, _step.skill);
    one(_slots.phase, static_cast<double>(_phase));
    one(_slots.left, _step.left);
    // 1 when `left` reaches a new low for the episode, below its first value.
    one(_slots.leftLow, _leftMin >= 0 && _step.left < _leftMin ? 1.0 : 0.0);
    if ((_solved || _step.kind != Kind::Unknown) && (_leftMin < 0 || _step.left < _leftMin)) {
      _leftMin = _step.left;
    }
    one(_slots.solved, _solved ? 1.0 : 0.0);
    one(_slots.stuck, _stuck != Stuck::No ? 1.0 : 0.0);
    one(_slots.stuckReason, static_cast<double>(_stuck));
    one(_slots.startSnapped, _startSnapped ? 1.0 : 0.0);
    one(_slots.endSnapped, _endSnapped ? 1.0 : 0.0);
    one(_slots.depth, _scramble.depth);
    one(_slots.curriculumDraw, _scramble.isCurriculums ? 1.0 : 0.0);
    // The goal's first hold starts on the solved cube, so its first step flags the scramble itself.
    one(_slots.fault,
        _steps > 1 && _goal->LastStatus() == CubeGoal<Cube>::Status::WrongMove ? 1.0 : 0.0);
    one(_slots.turnAxis, turning ? _step.axis : -1.0);
    cube::Mat3 rotation{};
    Reading const reading = _goal->Reader().Read(ctx, rotation);
    one(_slots.settleTwist,
        Cube::SettleTwist(reading, turning ? _step.axis : -1, turning ? _step.layer : 0));
    if (Cube::kPoseFromMove) {
      _goal->WritePose(
          ctx, _step.kind == Kind::Reorient ? cube::Rotations()[_step.orientation] : rotation);
    }
  }

  Params _p;
  typename Cube::Planning _planning;
  std::unique_ptr<CubeGoal<Cube>> _goal;
  std::unique_ptr<cube::CubePlanner> _planner;
  typename Cube::Scrambles _scrambles;
  Slots _slots;
  int _object = -1;
  int _center = -1;
  int _frame = -1;
  /* Each link's piece when the scramble turns it, else -1. */
  std::vector<int> _linkPiece;
  double _dt = 0.05;
  State _solvedState;

  Phase _phase = Phase::Deciding;
  cube::CubeStep _step;
  int64_t _steps = 0;
  double _unsnappedSince = -1.0;
  /* Whether this hold has been judged. */
  bool _held = false;
  bool _solved = false;
  Stuck _stuck = Stuck::No;
  int _endedOff = 0;
  bool _startSnapped = true;
  bool _endSnapped = true;
  int _leftMin = -1;
  CubeScramble<Cube> _scramble;
};

} // namespace superdex::lab
