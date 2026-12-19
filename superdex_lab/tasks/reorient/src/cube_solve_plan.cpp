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

#include "cube_plan_cache.h"

#include <superdex_lab/tasks/cube_math.h>
#include <superdex_lab/tasks/cube_plan.h>
#include <superdex_lab/tasks/cube_skill_goal.h>
#include <superdex_lab/tasks/cube_solve_plan.h>

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

namespace {

constexpr std::string_view kCubeSolvePlan = "cube_solve_plan";
constexpr std::string_view kCubeSolvePlanArms = "cube_solve_plan_arms";
constexpr std::string_view kCubeSkillGoal = "cube_skill_goal";
constexpr std::string_view kScrambleKey = "scramble";
constexpr std::string_view kShareKey = "random_share";
/* Between primitives, a layer this far off the lattice holds the last goal (the driver's rule). */
constexpr double kLatticeTol = 0.2;
/* Holding off the lattice for longer than this is stuck. */
constexpr double kStuckS = 1.0;
/* With recover: this many primitives in a row ending off the lattice is stuck. */
constexpr int kStuckEndings = 3;

/* Why an attempt is stuck (the `stuck` output). */
enum class Stuck : uint8_t { No, Unsnapped, OffLatticeEndings };

/* Whether the corners' nearest lattice rotations put one corner in each slot. */
bool IsPuzzleState(cube::State const& state) {
  std::array<bool, cube::kCorners> taken{};
  for (int const o : state.orientation) {
    int const slot = cube::SlotOf(o, cube::plan::kDiagonal);
    if (taken[slot]) {
      return false;
    }
    taken[slot] = true;
  }
  return true;
}

/* cube_skill_goal's params, read here for the corners (the wrapped goal reads the same text). */
struct GoalParams {
  std::string object;
  std::vector<std::string> corners;
  std::array<double, 3> diagonal{1.0, 1.0, 1.0};
  std::string mode;
  std::array<double, 3> skillWeights{1.0, 0.0, 0.0};
  std::vector<std::array<double, 3>> turnAxes;
  std::vector<double> turnAnglesDeg{90.0, -90.0, 180.0};
  std::string reorientGoals;
  double latticeTol = 0.2;
  double turnTol = 0.2;
  double orientTol = 0.3;
  int holdSteps = 3;
  double goalTimeoutS = 0.0;
  double turnMarkDeg = 0.0;
  std::optional<std::string> externalGoal;
  bool recover = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::GoalParams)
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

enum class Phase : uint8_t { Deciding, Gap, Starting, Running, Holding };

struct Slots {
  int planMove = -1;
  int move = -1;
  int skill = -1;
  int phase = -1;
  int left = -1;
  int solved = -1;
  int stuck = -1;
  int scramble = -1;
  int depth = -1;
  int fault = -1;
  int turnAxis = -1;
  int curriculumDraw = -1;
  int startSnapped = -1;
  int endSnapped = -1;
  int stuckReason = -1;
};

/* The goal command's make, from a registry of its own (cube_skill_goal registers no other way). */
ComponentKind const& GoalKind() {
  static LabKinds const kinds = [] {
    LabKinds k;
    RegisterCubeSkillGoal(k);
    return k;
  }();
  return *kinds.Components().Find(kCubeSkillGoal);
}

mochi::Quaternion ToMochi(std::array<double, 4> const& q) {
  return mochi::Quaternion(
      static_cast<mochi::real>(q[0]),
      static_cast<mochi::real>(q[1]),
      static_cast<mochi::real>(q[2]),
      static_cast<mochi::real>(q[3]));
}

cube::Mat3 FromMochi(mochi::Quaternion const& q) {
  return cube::FromQuaternion({q.data[0], q.data[1], q.data[2], q.data[3]});
}

class CubeSolvePlan final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    return MakePlan(ctx, /*arms*/ false);
  }
  /* cube_solve_plan_arms: planner v2 over the per-move arms of global `plan_arms` (a bit mask,
     cube::plan::ArmsOfMask), read at the first reset. */
  static std::unique_ptr<Component> MakeArms(BindContext& ctx) {
    return MakePlan(ctx, /*arms*/ true);
  }

  static std::unique_ptr<Component> MakePlan(BindContext& ctx, bool arms) {
    auto const p = ctx.Params<GoalParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    std::string_view constexpr kPlanMove = ".plan_move";
    if (p.mode != "external" || !p.externalGoal || !p.externalGoal->ends_with(kPlanMove) ||
        p.corners.size() != cube::kCorners) {
      ctx.Fail(
          "needs cube_skill_goal's params in mode external, its externalGoal this command's "
          "plan_move output, and 8 corners");
      return nullptr;
    }
    if (p.diagonal != std::array<double, 3>{1.0, 1.0, 1.0}) {
      ctx.Fail("the planner's corners have diagonal [1, 1, 1]");
      return nullptr;
    }
    auto plan = std::make_unique<CubeSolvePlan>();
    Slots& s = plan->_slots;
    // The goal's input first, so that the wrapped goal binds it.
    s.planMove = ctx.Output("plan_move", 1);
    plan->_goal = GoalKind().make(ctx);
    if (!plan->_goal) {
      return nullptr;
    }
    // This command's name, from its plan_move output that the goal reads.
    std::string const instance =
        p.externalGoal->substr(0, p.externalGoal->size() - kPlanMove.size());
    plan->_status = ctx.Feature(instance + ".status");
    for (std::string const& corner : p.corners) {
      plan->_corners.push_back(ctx.Feature(names::FeatureOf(corner, names::kRotationFromBaseQuat)));
    }
    plan->_scrambleDepth = ctx.Feature("global.scramble_depth");
    plan->_scrambleSeed = ctx.Feature("global.scramble_seed");
    plan->_randomShare = ctx.Feature("global.scramble_random_share");
    if (arms) {
      plan->_planArms = ctx.Feature("global.plan_arms");
    }
    plan->_random = ctx.Random(kScrambleKey);
    plan->_shareRandom = ctx.Random(kShareKey);
    plan->_object = ctx.Object(p.object);
    std::vector<std::string> const links =
        plan->_object >= 0 ? ctx.Links(plan->_object) : std::vector<std::string>{};
    for (std::size_t l = 0; l < links.size(); ++l) {
      if (links[l] == "center_link") {
        plan->_centerLink = static_cast<int>(l);
      } else if (links[l] == "corner1_shell_link") {
        plan->_referenceLink = static_cast<int>(l);
      }
      plan->_linkCorner.push_back(-1);
      for (int k = 1; k < cube::kCorners; ++k) {
        if (links[l].starts_with("corner" + std::to_string(k + 1) + "_")) {
          plan->_linkCorner.back() = k;
        }
      }
    }
    if (!ctx.Failed() && (plan->_centerLink < 0 || plan->_referenceLink < 0)) {
      ctx.Fail("the cube has no center_link or corner1_shell_link to scramble about");
    }
    // The driver's clock: steps times 1 / control rate.
    plan->_dt = 1.0 / std::round(1.0 / ctx.ControlDt());
    s.move = ctx.Output("move", 1);
    s.skill = ctx.Output("skill", 1);
    s.phase = ctx.Output("phase", 1);
    s.left = ctx.Output("left", 1);
    s.solved = ctx.Output("solved", 1);
    s.stuck = ctx.Output("stuck", 1);
    s.scramble = ctx.Output("scramble", 1);
    s.depth = ctx.Output("depth", 1);
    s.fault = ctx.Output("fault", 1);
    s.turnAxis = ctx.Output("turn_axis", 1);
    s.curriculumDraw = ctx.Output("curriculum_draw", 1);
    s.startSnapped = ctx.Output("start_snapped", 1);
    s.stuckReason = ctx.Output("stuck_reason", 1);
    s.endSnapped = ctx.Output("end_snapped", 1);
    plan->_recover = p.recover;
    plan->_wrongMove = ctx.Feature(instance + ".wrong_move");
    return ctx.Failed() ? nullptr : std::move(plan);
  }

  void Reset(StepContext& ctx) override {
    _phase = Phase::Deciding;
    _pendingMove = -1;
    _steps = 0;
    _unsnappedSince = -1.0;
    _skill = 0;
    _left = 0;
    _solved = false;
    _stuck = Stuck::No;
    _endedOff = 0;
    _startSnapped = true;
    _endSnapped = true;
    _scramble = -1;
    _depth = 0;
    _curriculumDraw = false;
    One(ctx, _slots.planMove, -1.0);
    _goal->Reset(ctx);
    WriteState(ctx);
  }

  void Update(StepContext& ctx) override {
    if (ctx.Dt() <= 0.0) {
      // The reset's update: the goal reads the solved cube, then the scramble and the first
      // decision, as the driver did after its reset.
      _goal->Update(ctx);
      Scramble(ctx);
      Decide(ctx);
      WriteState(ctx);
      return;
    }
    ++_steps;
    if (_phase == Phase::Gap) {
      One(ctx, _slots.planMove, -1.0);
    } else if (_phase == Phase::Starting) {
      One(ctx, _slots.planMove, _pendingMove);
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
        if (std::lround(ctx.Feature(_status)[0]) != 0) {
          _phase = Phase::Deciding;
          _endSnapped = Read(ctx).maxLatticeError <= kLatticeTol;
          _endedOff = _endSnapped ? 0 : _endedOff + 1;
          if (_recover && _endedOff >= kStuckEndings) {
            _stuck = Stuck::OffLatticeEndings;
          }
          Decide(ctx);
        }
        break;
      case Phase::Deciding:
      case Phase::Holding:
        Decide(ctx);
        break;
    }
    WriteState(ctx);
  }

 private:
  static void One(StepContext& ctx, int slot, double value) {
    ctx.Output(slot)[0] = static_cast<float>(value);
  }

  cube::Reading Read(StepContext& ctx, cube::Mat3* reference = nullptr) {
    std::array<cube::Mat3, cube::kCorners> corners{};
    for (int k = 0; k < cube::kCorners; ++k) {
      mochi::Span<float const> const q = ctx.Feature(_corners[k]);
      corners[k] = cube::FromQuaternion({q[0], q[1], q[2], q[3]});
    }
    if (reference != nullptr) {
      *reference = corners[0];
    }
    return cube::Read(corners, 0, cube::plan::kDiagonal);
  }

  /* Puts the puzzle in a drawn state by turning each corner's links about the cube's center from
     its slot and orientation now (solved) to the drawn one's, as superdex_cube_solve did. */
  void Scramble(StepContext& ctx) {
    _scramble = -1;
    _depth = 0;
    _curriculumDraw = false;
    // The integer part (a depth curriculum keeps its progress in the fraction); negative: uniform.
    float const depthValue = ctx.Feature(_scrambleDepth)[0];
    int depth = depthValue < 0.0f ? -1 : static_cast<int>(std::floor(depthValue));
    cube::Reading const now = Read(ctx);
    if (now.maxLatticeError > kLatticeTol) {
      ctx.Fail("the cube is off the lattice at reset");
      return;
    }
    // The tables are built at the first reset, from the solved state as the asset reads at rest
    // (as the driver built them); every reset starts there.
    int const solved = cube::plan::Indexer{}.Encode(now.state);
    if (_tables == nullptr) {
      if (_planArms >= 0) {
        int const mask = static_cast<int>(std::lround(ctx.Feature(_planArms)[0]));
        if (mask <= 0 || mask > cube::plan::kFullArmMask) {
          ctx.Fail("global plan_arms is not a mask of arms (1..63)");
          return;
        }
        _tables = cube::plan::SharedScrambleTables(solved);
        _armTables = cube::plan::SharedArmTables(*_tables, mask);
      } else {
        _tables = cube::plan::SharedTables(solved, /*neg*/ false);
      }
    } else if (solved != _tables->solved) {
      ctx.Fail("the cube is not solved at reset");
      return;
    }
    if (depth == 0) {
      _scramble = _tables->solved;
      return;
    }
    double const seed = ctx.Feature(_scrambleSeed)[0];
    if (seed < 0.0 && depth > 0) {
      // A share of the episodes draws a uniform scramble whatever the curriculum's depth.
      std::mt19937_64 share{ctx.Random(_shareRandom, 0)};
      bool const uniform =
          std::uniform_real_distribution<double>{0.0, 1.0}(share) < ctx.Feature(_randomShare)[0];
      depth = uniform ? -1 : depth;
      _curriculumDraw = !uniform;
    }
    if (seed >= 0.0) {
      _scramble =
          _tables->DrawScramble(depth, static_cast<uint64_t>(std::llround(seed)), ctx.Episode());
    } else {
      std::shared_ptr<std::vector<int> const> const held = _tables->AtDepth(depth);
      std::vector<int> const& states = *held;
      std::mt19937_64 rng{ctx.Random(_random, 0)};
      _scramble = states.empty()
          ? -1
          : states[std::uniform_int_distribution<std::size_t>{0, states.size() - 1}(rng)];
    }
    if (_scramble < 0) {
      ctx.Fail("no puzzle state at scramble_depth " + std::to_string(depth));
      return;
    }
    _depth = _tables->halfTurns[_scramble];
    cube::State const goal = _tables->indexer.Decode(_scramble);
    std::vector<mochi::TransformRT> links = ctx.LinkTransforms(_object);
    if (links.size() != _linkCorner.size()) {
      ctx.Fail("cannot read the cube's links");
      return;
    }
    cube::Mat3 const reference = FromMochi(links[_referenceLink].GetRotation());
    mochi::Real3 const center = links[_centerLink].GetTranslation();
    for (std::size_t l = 0; l < links.size(); ++l) {
      int const k = _linkCorner[l];
      if (k < 0) {
        continue;
      }
      cube::Mat3 const inCube = cube::Multiply(
          cube::Rotations()[goal.orientation[k]],
          cube::Transpose(cube::Rotations()[now.state.orientation[k]]));
      mochi::Quaternion const rotation = ToMochi(
          cube::ToQuaternion(
              cube::Multiply(cube::Multiply(reference, inCube), cube::Transpose(reference))));
      mochi::TransformRT const old = links[l];
      links[l] = mochi::TransformRT{
          rotation * old.GetRotation(), center + rotation * (old.GetTranslation() - center)};
    }
    ctx.SetLinkTransforms(_object, {links.data(), links.size()});
    if (_tables->indexer.Encode(Read(ctx).state) != _scramble) {
      ctx.Fail("the scramble did not read back");
    }
  }

  /* Between primitives: hold while off the lattice (stuck after kStuckS), else plan the next
     primitive, or report solved. */
  void Decide(StepContext& ctx) {
    if (_solved || _stuck != Stuck::No) {
      return;
    }
    double const now = static_cast<double>(_steps) * _dt;
    cube::Mat3 cubeInBase{};
    cube::Reading const reading = Read(ctx, &cubeInBase);
    bool const snapped = reading.maxLatticeError <= kLatticeTol;
    // With recover, a primitive may start off the lattice from the corners' nearest lattice
    // rotations when they form a puzzle state the planner can solve from.
    auto const reachable = [&](int state) {
      return _armTables != nullptr
          ? _armTables->Primitives(state, cube::plan::PermOf(cubeInBase)) != cube::plan::kUnseen
          : _tables->Primitives(state, cube::plan::VerticalAxis(cubeInBase).first) !=
              cube::plan::kUnseen;
    };
    bool const plannable = snapped ||
        (_recover && IsPuzzleState(reading.state) &&
         _tables->indexer.Encode(reading.state) != _tables->solved &&
         reachable(_tables->indexer.Encode(reading.state)));
    if (!plannable) {
      _unsnappedSince = _unsnappedSince < 0.0 ? now : _unsnappedSince;
      _phase = Phase::Holding;
      _stuck = now - _unsnappedSince > kStuckS ? Stuck::Unsnapped : Stuck::No;
      return;
    }
    _unsnappedSince = -1.0;
    _startSnapped = snapped;
    int const state = _tables->indexer.Encode(reading.state);
    if (state == _tables->solved) {
      _solved = true;
      _left = 0;
      _phase = Phase::Deciding;
      return;
    }
    cube::plan::Step const step = _armTables != nullptr
        ? cube::plan::NextArmStep(*_armTables, state, cubeInBase)
        : cube::plan::NextStep(*_tables, state, cubeInBase);
    _pendingMove = step.move;
    _skill = step.skill;
    _left = step.left;
    _phase = Phase::Gap;
  }

  void WriteState(StepContext& ctx) {
    One(ctx, _slots.move, _pendingMove);
    One(ctx, _slots.skill, _skill);
    One(ctx, _slots.phase, static_cast<double>(_phase));
    One(ctx, _slots.left, _left);
    One(ctx, _slots.solved, _solved ? 1.0 : 0.0);
    One(ctx, _slots.stuck, _stuck != Stuck::No ? 1.0 : 0.0);
    One(ctx, _slots.stuckReason, static_cast<double>(_stuck));
    One(ctx, _slots.startSnapped, _startSnapped ? 1.0 : 0.0);
    One(ctx, _slots.endSnapped, _endSnapped ? 1.0 : 0.0);
    One(ctx, _slots.scramble, _scramble);
    One(ctx, _slots.depth, _depth);
    One(ctx, _slots.curriculumDraw, _curriculumDraw ? 1.0 : 0.0);
    // A wrong move, except the goal's at the first step: its hold started on the solved cube before
    // the scramble (as the driver's did), so it flags the scramble itself.
    One(ctx, _slots.fault, _steps > 1 && ctx.Feature(_wrongMove)[0] > 0.5f ? 1.0 : 0.0);
    // Running: the goal set in this update (or before) is the one the next step's physics and
    // terms see.
    bool const turning =
        _phase == Phase::Running && _pendingMove >= 0 && _pendingMove < cube::kTurns;
    int const axis = _pendingMove / 3;
    One(ctx, _slots.turnAxis, turning ? static_cast<double>(axis) : -1.0);
  }

  std::unique_ptr<Component> _goal;
  std::shared_ptr<cube::plan::Tables const> _tables;
  /* cube_solve_plan_arms: planner v2's table (null for cube_solve_plan). */
  std::shared_ptr<cube::plan::ArmTables const> _armTables;
  int _planArms = -1;
  Slots _slots;
  std::vector<int> _corners;
  int _status = -1;
  int _wrongMove = -1;
  int _scrambleDepth = -1;
  int _scrambleSeed = -1;
  int _random = -1;
  int _randomShare = -1;
  int _shareRandom = -1;
  int _object = -1;
  int _centerLink = -1;
  int _referenceLink = -1;
  /* Each link's corner (1..7) when the scramble turns it, else -1. */
  std::vector<int> _linkCorner;
  double _dt = 0.05;

  Phase _phase = Phase::Deciding;
  int _pendingMove = -1;
  int64_t _steps = 0;
  double _unsnappedSince = -1.0;
  int _skill = 0;
  int _left = 0;
  bool _solved = false;
  Stuck _stuck = Stuck::No;
  bool _recover = false;
  int _endedOff = 0;
  bool _startSnapped = true;
  bool _endSnapped = true;
  int _scramble = -1;
  int _depth = 0;
  bool _curriculumDraw = false;
};

} // namespace

void RegisterCubeSolvePlan(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = kCubeSolvePlan, .make = &CubeSolvePlan::Make});
  kinds.Register(ComponentKind{.name = kCubeSolvePlanArms, .make = &CubeSolvePlan::MakeArms});
}

} // namespace superdex::lab
