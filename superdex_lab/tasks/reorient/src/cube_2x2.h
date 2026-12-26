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

#include "cube_solve_loop.h"

#include <superdex_lab/tasks/cube_plan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace superdex::lab {

struct Cube2Params : CubeGoalParams {
  std::vector<std::string> corners{
      "corner1",
      "corner2",
      "corner3",
      "corner4",
      "corner5",
      "corner6",
      "corner7",
      "corner8"};

  MOCHI_STRUCT_BEGIN(superdex::lab::Cube2Params)
  MOCHI_BASE_CLASS(superdex::lab::CubeGoalParams)
  MOCHI_FIELD(corners)
  MOCHI_STRUCT_END()
};

/* A 2x2: eight corners, read relative to the first one. */
struct Cube2 {
  using Params = Cube2Params;
  using State = cube::State;
  using Reading = cube::Reading;
  using TurnTracker = cube::TurnTracker;
  static constexpr int kPieces = cube::kCorners;
  static constexpr int kReference = 0;
  static constexpr char const* kPieceList = "8 corners, the reference first";
  static constexpr int kSize = 2;

  /* The goal. */
  static std::vector<std::string> const& Pieces(Params const& p) {
    return p.corners;
  }
  static std::string const& Frame(Params const& p) {
    return p.corners[kReference];
  }
  static std::string Problem(Params const& /*p*/) {
    return "";
  }
  static Reading Read(cube::Mat3 const& /*frame*/, std::array<cube::Mat3, kPieces> const& corners) {
    return cube::Read(corners, kReference, cube::plan::kDiagonal);
  }
  static TurnTracker StartTurn(
      Params const& /*p*/,
      Reading const& start,
      cube::Mat3 const& /*cubeFromBase*/,
      int axis,
      double angle,
      int /*side*/) {
    return {start, kReference, axis, angle, cube::plan::kDiagonal};
  }
  /* Where a piece sits in its own frame, and the cube at rest in `state`. */
  static cube::Vec3 Home(int /*piece*/) {
    return cube::plan::kDiagonal;
  }
  static Reading AtRest(State const& state) {
    std::array<cube::Mat3, kPieces> corners{};
    std::ranges::transform(
        state.orientation, corners.begin(), [](int o) { return cube::Rotations()[o]; });
    return cube::Read(corners, kReference, cube::plan::kDiagonal);
  }
  static bool IsGoal(TurnTracker const& turn, State const& state) {
    return state == turn.Goal();
  }
  /* The half without the reference, which is on the axis' positive side. */
  static int TurnLayer(TurnTracker const& /*turn*/) {
    return -1;
  }
  static bool CanStartOffLattice(Params const& p, Reading const& reading) {
    std::array<int, kPieces> slots = reading.slot;
    std::ranges::sort(slots);
    return p.recover && std::ranges::adjacent_find(slots) == slots.end();
  }
  /* The half twisted furthest off the lattice may settle into either neighbouring detent. */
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
  /* The corners' slots, then their orientations. */
  static constexpr int kStateWidth = 2 * kPieces;
  static void WriteState(Reading const& reading, mochi::Span<float> out) {
    for (int k = 0; k < kPieces; ++k) {
      out[k] = static_cast<float>(reading.slot[k]);
      out[kPieces + k] = static_cast<float>(reading.state.orientation[k]);
    }
  }

  /* The solve loop. */
  static constexpr char const* kFrameLink = "corner1_shell_link";
  static constexpr bool kPoseFromMove = false;
  static constexpr bool kWaitsWhileSolvable = false;

  /* The global with the hand's turns (cube::plan::ArmsOfMask), or -1 for the planner that turns
     only by +90 deg about the vertical axis. */
  struct Planning {
    int arms = -1;
  };
  static std::unique_ptr<cube::CubePlanner>
  MakePlanner(StepContext& ctx, Params const& p, Planning planning, State const& solved) {
    std::vector<int> const pieces{solved.orientation.begin(), solved.orientation.end()};
    if (!p.moves.empty()) {
      return cube::MakeCube2Planner(pieces, HandMoves(p));
    }
    int const arms =
        planning.arms < 0 ? 0 : static_cast<int>(std::lround(ctx.Feature(planning.arms)[0]));
    if (planning.arms >= 0 && (arms < 1 || arms > cube::plan::kFullArmMask)) {
      ctx.Fail("global plan_arms is not a mask of arms (1..63)");
      return nullptr;
    }
    return cube::MakeCube2Planner(pieces, arms);
  }
  static int PieceOfLink(std::string const& link) {
    for (int k = 1; k < kPieces; ++k) {
      if (link.starts_with("corner" + std::to_string(k + 1) + "_")) {
        return k;
      }
    }
    return -1; // Corner 1 is the reference, which stays.
  }
  static bool IsSolved(State const& state, State const& solved) {
    return state == solved;
  }
  static bool PlansOffLattice(Params const& p) {
    return p.recover;
  }
  static bool CountsEndings(Params const& p) {
    return p.recover;
  }
  static bool HeldTooLong(double seconds) {
    return seconds > 1.0;
  }
  static double SettleTwist(Reading const& reading, int turnAxis, int /*turnLayer*/) {
    cube::Vec3 twist = Twists(reading);
    if (turnAxis >= 0) {
      twist[turnAxis] = 0.0;
    }
    return std::abs(twist[0]) + std::abs(twist[1]) + std::abs(twist[2]);
  }

  /* Scrambles by the globals: see cube_solve_plan.h. */
  class Scrambles {
   public:
    void Bind(BindContext& ctx, Params const& /*p*/) {
      _depth = ctx.Feature("global.scramble_depth");
      _seed = ctx.Feature("global.scramble_seed");
      _randomShare = ctx.Feature("global.scramble_random_share");
      _random = ctx.Random("scramble");
      _shareRandom = ctx.Random("random_share");
      _index = ctx.Output("scramble", 1);
    }

    std::optional<CubeScramble<Cube2>> Draw(StepContext& ctx, State const& solved) {
      if (_tables == nullptr) {
        _tables = cube::plan::SharedScrambleTables(cube::plan::Indexer{}.Encode(solved));
      }
      // The integer part (a depth curriculum keeps its progress in the fraction); negative:
      // uniform.
      float const value = ctx.Feature(_depth)[0];
      int depth = value < 0.0f ? -1 : static_cast<int>(std::floor(value));
      double const seed = ctx.Feature(_seed)[0];
      bool isCurriculums = false;
      if (seed < 0.0 && depth > 0) {
        std::mt19937_64 share{ctx.Random(_shareRandom, 0)};
        isCurriculums =
            std::uniform_real_distribution<double>{0.0, 1.0}(share) >= ctx.Feature(_randomShare)[0];
        depth = isCurriculums ? depth : -1;
      }
      int index = _tables->solved;
      if (depth != 0 && seed >= 0.0) {
        index =
            _tables->DrawScramble(depth, static_cast<uint64_t>(std::llround(seed)), ctx.Episode());
      } else if (depth != 0) {
        std::shared_ptr<std::vector<int> const> const states = _tables->AtDepth(depth);
        std::mt19937_64 rng{ctx.Random(_random, 0)};
        index = states->empty()
            ? -1
            : (*states)[std::uniform_int_distribution<std::size_t>{0, states->size() - 1}(rng)];
      }
      if (index < 0) {
        ctx.Fail("no puzzle state at scramble_depth " + std::to_string(depth));
        return std::nullopt;
      }
      ctx.Output(_index)[0] = static_cast<float>(index);
      return CubeScramble<Cube2>{
          .state = _tables->indexer.Decode(index),
          .depth = _tables->halfTurns[index],
          .isCurriculums = isCurriculums};
    }

   private:
    std::shared_ptr<cube::plan::Tables const> _tables;
    int _depth = -1;
    int _seed = -1;
    int _randomShare = -1;
    int _random = -1;
    int _shareRandom = -1;
    int _index = -1;
  };
};

} // namespace superdex::lab
