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

#include <superdex_lab/tasks/cube_planner.h>

#include <superdex_lab/tasks/cube_plan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace superdex::lab::cube {
namespace {

constexpr int kMaxCost = 1000;

int QuarterTurn(int axis, int quarters) {
  return NearestRotation(AxisRotation(axis, 0.5 * std::numbers::pi * quarters));
}

int Inverted(int rotation) {
  return NearestRotation(Transpose(Rotations()[rotation]));
}

/* A 2x2 in the hold, up to how it lies when solved: the corner that sits on the positive sides of
   all axes takes the first corner's name, and the others the names that go with it. So the states
   are those of a 2x2 whose first corner stays, 3.7 million instead of 24 times as many. */
class HeldStates {
 public:
  HeldStates() {
    _home = _indexer.Decode(0).orientation;
    for (int r = 0; r < kRotations; ++r) {
      _slot[r] = SlotOf(r, plan::kDiagonal);
    }
    for (int k = 0; k < kCorners; ++k) {
      _cornerAt[_slot[_home[k]]] = k;
      _fromHome[k] = Inverted(_home[k]);
    }
    for (int r = 0; r < kRotations; ++r) {
      for (int k = 0; k < kCorners; ++k) {
        // The first corner's name is taken by the one that a rotation `r` brought there.
        _name[r][k] = _cornerAt[_slot[Composed(r, _home[k])]];
        _toNamed[r][k] = Composed(Inverted(r), _home[_name[r][k]]);
      }
    }
  }

  /* `placed`: by which rotation each corner, named by its slot in the solved cube, got from there
     to where it is. */
  [[nodiscard]] int Encode(std::array<int, kCorners> const& placed) const {
    State now;
    for (int k = 0; k < kCorners; ++k) {
      now.orientation[k] = Composed(placed[k], _home[k]);
    }
    return Named(now);
  }

  /* `state` after a turn takes each orientation of a corner in the hold to `turned`. */
  [[nodiscard]] int Turned(int state, std::array<int, kRotations> const& turned) const {
    State now = _indexer.Decode(state);
    for (int& orientation : now.orientation) {
      orientation = turned[orientation];
    }
    return now.orientation[0] == 0 ? _indexer.Encode(now) : Named(now);
  }

  /* What a turn of `move`'s layers takes each orientation of a corner to. */
  [[nodiscard]] std::array<int, kRotations> TurnOf(HandMove const& move) const {
    int const rotation =
        NearestRotation(AxisRotation(move.axis, 0.5 * std::numbers::pi * move.quarters));
    std::array<int, kRotations> turned{};
    for (int r = 0; r < kRotations; ++r) {
      int const layer = (_slot[r] >> move.axis & 1) != 0 ? 1 : -1;
      turned[r] = std::ranges::count(move.layers, layer) > 0 ? Composed(rotation, r) : r;
    }
    return turned;
  }

  /* The corner's name by its slot in the solved cube. */
  [[nodiscard]] int CornerAt(int slot) const {
    return _cornerAt[slot];
  }

 private:
  [[nodiscard]] int Named(State const& now) const {
    int first = 0;
    for (int k = 0; k < kCorners; ++k) {
      if (_slot[now.orientation[k]] == _slot[0]) {
        first = Composed(now.orientation[k], _fromHome[k]);
      }
    }
    State named;
    for (int k = 0; k < kCorners; ++k) {
      int const placed = Composed(now.orientation[k], _fromHome[k]);
      named.orientation[_name[first][k]] = Composed(placed, _toNamed[first][k]);
    }
    return _indexer.Encode(named);
  }

  plan::Indexer _indexer;
  std::array<int, kCorners> _home{};
  std::array<int, kCorners> _fromHome{};
  std::array<int, kRotations> _slot{};
  std::array<int, kCorners> _cornerAt{};
  std::array<std::array<int, kCorners>, kRotations> _name{};
  std::array<std::array<int, kCorners>, kRotations> _toNamed{};
};

/* The lowest cost to solved for every state, by one list of moves. */
struct CostTable {
  static constexpr uint16_t kNever = std::numeric_limits<uint16_t>::max();

  explicit CostTable(std::vector<HandMove> const& moves) : costs(plan::kStates, kNever) {
    int highest = 1;
    for (HandMove const& move : moves) {
      HandMove back = move;
      back.quarters = -move.quarters;
      turns.push_back({states.TurnOf(move), states.TurnOf(back), move.cost});
      highest = std::max(highest, move.cost);
    }
    // Backwards from the solved cube, state 0, in the order of the costs.
    std::vector<std::vector<int>> open(highest + 1);
    open[0].push_back(0);
    costs[0] = 0;
    std::size_t waiting = 1;
    for (int cost = 0; waiting > 0; ++cost) {
      std::vector<int> const now = std::exchange(open[cost % (highest + 1)], {});
      waiting -= now.size();
      for (int const state : now) {
        if (costs[state] != cost) {
          continue;
        }
        for (Turn const& turn : turns) {
          int const before = states.Turned(state, turn.back);
          if (cost + turn.cost < costs[before]) {
            costs[before] = static_cast<uint16_t>(cost + turn.cost);
            open[(cost + turn.cost) % (highest + 1)].push_back(before);
            ++waiting;
          }
        }
      }
    }
  }

  [[nodiscard]] int After(int state, int move) const {
    return states.Turned(state, turns[move].forth);
  }
  /* The move that `state` is solved with at the lowest cost, without those in `avoid`, or -1. */
  [[nodiscard]] int Best(int state, std::vector<int> const& avoid) const {
    int best = -1;
    int lowest = kNever;
    for (int m = 0; m < static_cast<int>(turns.size()); ++m) {
      int const rest = costs[After(state, m)];
      if (rest != kNever && rest + turns[m].cost < lowest &&
          std::ranges::find(avoid, m) == avoid.end()) {
        best = m;
        lowest = rest + turns[m].cost;
      }
    }
    return best;
  }

  struct Turn {
    std::array<int, kRotations> forth{};
    std::array<int, kRotations> back{};
    int cost = 1;
  };
  HeldStates states;
  std::vector<Turn> turns;
  std::vector<uint16_t> costs;
};

/* The table for `moves`, built once and kept for as long as a planner uses it. */
std::shared_ptr<CostTable const> SharedCosts(std::vector<HandMove> const& moves) {
  using Key = std::vector<std::tuple<int, std::vector<int>, int, int>>;
  static std::mutex mutex;
  static std::map<Key, std::weak_ptr<CostTable const>> tables;
  Key key;
  for (HandMove const& move : moves) {
    key.emplace_back(move.axis, move.layers, move.quarters, move.cost);
  }
  std::scoped_lock const lock{mutex};
  std::shared_ptr<CostTable const> table = tables[key].lock();
  if (!table) {
    table = std::make_shared<CostTable const>(moves);
    tables[key] = table;
  }
  return table;
}

class ListedCube2Planner final : public CubePlanner {
 public:
  ListedCube2Planner(std::vector<int> const& solved, std::vector<HandMove> moves)
      : _moves{std::move(moves)} {
    std::array<bool, kCorners> taken{};
    bool isCube = solved.size() == kCorners && solved[0] == 0;
    for (int k = 0; isCube && k < kCorners; ++k) {
      isCube = solved[k] >= 0 && solved[k] < kRotations &&
          !std::exchange(taken[SlotOf(solved[k], plan::kDiagonal)], true);
    }
    if (!isCube) {
      throw std::invalid_argument("needs a 2x2's pieces");
    }
    for (int k = 0; k < kCorners; ++k) {
      _unsolved[k] = Inverted(solved[k]);
      _homeSlot[k] = SlotOf(solved[k], plan::kDiagonal);
    }
    if (std::string const problem = ProblemWith(_moves, 2); !problem.empty()) {
      throw std::invalid_argument(problem);
    }
    _table = SharedCosts(_moves);
  }

  CubeStep Next(HeldCube const& held) override {
    std::optional<int> const state = Encode(held);
    if (!state || _table->costs[*state] == CostTable::kNever) {
      return {};
    }
    if (_table->costs[*state] == 0) {
      return {.kind = CubeStep::Kind::Solved};
    }
    int move = _table->Best(*state, held.avoid);
    if (move < 0) {
      move = _table->Best(*state, {held.avoid.back()});
    }
    if (move < 0) {
      return {};
    }
    CubeStep step = StepOf(_moves[move], 2, NearestRotation(held.rotation));
    step.skill = move;
    for (int s = *state; _table->costs[s] > 0; s = _table->After(s, move)) {
      move = step.left == 0 ? move : _table->Best(s, {});
      ++step.left;
    }
    return step;
  }

  [[nodiscard]] bool CanSolve(HeldCube const& held) const override {
    std::optional<int> const state = Encode(held);
    return state && _table->costs[*state] != CostTable::kNever;
  }

 private:
  [[nodiscard]] std::optional<int> Encode(HeldCube const& held) const {
    if (held.pieces.size() != kCorners || held.pieces[0] != 0) {
      return std::nullopt;
    }
    int const hold = NearestRotation(held.rotation);
    std::array<bool, kCorners> taken{};
    std::array<int, kCorners> placed{};
    for (int k = 0; k < kCorners; ++k) {
      int const orientation = held.pieces[k];
      if (orientation < 0 || orientation >= kRotations ||
          std::exchange(taken[SlotOf(orientation, plan::kDiagonal)], true)) {
        return std::nullopt;
      }
      placed[_table->states.CornerAt(_homeSlot[k])] =
          Composed(hold, Composed(orientation, _unsolved[k]));
    }
    int const state = _table->states.Encode(placed);
    return state;
  }

  std::vector<HandMove> _moves;
  std::array<int, kCorners> _unsolved{};
  std::array<int, kCorners> _homeSlot{};
  std::shared_ptr<CostTable const> _table;
};

} // namespace

std::optional<FrameTurn> InCube(HandMove const& move, int size, int orientation) {
  if (move.axis < 0 || move.axis > 2 || std::abs(move.quarters) != 1 || size < 2 || size > 3 ||
      orientation < 0 || orientation >= kRotations) {
    return std::nullopt;
  }
  Mat3 const& holdFromCube = Rotations()[orientation];
  FrameTurn turn{.orientation = orientation};
  while (std::abs(holdFromCube[3 * move.axis + turn.axis]) < 0.5) {
    ++turn.axis;
  }
  // The cube's axis may point the other way.
  int const sign = holdFromCube[3 * move.axis + turn.axis] > 0.0 ? 1 : -1;
  std::vector<int> stay;
  bool isFrames = false;
  for (int const layer : {-1, 0, 1}) {
    if (layer == 0 && size == 2) {
      continue;
    }
    auto const named = std::ranges::count(move.layers, sign * layer);
    if (named > 1) {
      return std::nullopt;
    }
    if (named == 0) {
      stay.push_back(layer);
    } else if (layer == (size == 2 ? 1 : 0)) {
      isFrames = true;
    }
  }
  if (move.layers.size() + stay.size() != static_cast<std::size_t>(size) || move.layers.empty() ||
      (isFrames ? stay.size() : move.layers.size()) > 1) {
    return std::nullopt;
  }
  if (isFrames) {
    // Seen from the frame, the layer that stays in the hold turns backwards.
    turn.frame = sign * move.quarters;
    turn.layer = stay.empty() ? 0 : stay[0];
    turn.quarters = stay.empty() ? 0 : -turn.frame;
    turn.orientation = Composed(QuarterTurn(move.axis, move.quarters), orientation);
  } else {
    turn.layer = sign * move.layers[0];
    turn.quarters = sign * move.quarters;
  }
  return turn;
}

CubeStep StepOf(HandMove const& move, int size, int orientation) {
  FrameTurn const turn = InCube(move, size, orientation).value();
  if (turn.layer == 0) {
    return {.kind = CubeStep::Kind::Reorient, .orientation = turn.orientation};
  }
  return {
      .kind = CubeStep::Kind::Turn,
      .axis = turn.axis,
      .angle = -0.5 * std::numbers::pi * turn.layer * turn.quarters,
      .layer = turn.layer};
}

std::string ProblemWith(std::vector<HandMove> const& moves, int size) {
  for (std::size_t m = 0; m < moves.size(); ++m) {
    HandMove const& move = moves[m];
    std::string const at = "move " + std::to_string(m) + ": ";
    if (!InCube(move, size, 0)) {
      return at + "needs axis 0 to 2, quarters -1 or 1, and layers that can turn together";
    }
    if (move.cost < 1 || move.cost > kMaxCost) {
      return at + "needs a cost from 1 to " + std::to_string(kMaxCost);
    }
    if (std::any_of(moves.begin(), moves.begin() + m, [&](HandMove const& other) {
          return other.axis == move.axis && other.quarters == move.quarters &&
              std::ranges::is_permutation(other.layers, move.layers);
        })) {
      return at + "is in the list twice";
    }
  }
  return "";
}

std::unique_ptr<CubePlanner> MakeCube2Planner(
    std::vector<int> const& solved,
    std::vector<HandMove> const& moves) {
  return std::make_unique<ListedCube2Planner>(solved, moves);
}

} // namespace superdex::lab::cube
