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

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <fstream>
#endif

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <random>

namespace superdex::lab::cube::plan {

namespace {

// One third of the encodings are reachable: the last corner's twist is fixed by the others.
constexpr int kReachableStates = kStates / 3;

enum class PlanTable { HalfTurn, Primitive, Arms };

class TableProgress {
 public:
  TableProgress([[maybe_unused]] PlanTable table, [[maybe_unused]] int total) {
#ifdef __EMSCRIPTEN__
    _table = table;
    _total = total;
    Report();
#endif
  }

  void Visit() {
#ifdef __EMSCRIPTEN__
    ++_visited;
    if (_visited % 262'144 == 0 || _visited == _total) {
      Report();
    }
#endif
  }

 private:
#ifdef __EMSCRIPTEN__
  void Report() const {
    EM_ASM(
        {
          if (Module['onCubePlanProgress']) {
            Module['onCubePlanProgress']($0, $1, $2);
          }
        },
        static_cast<int>(_table),
        _visited,
        _total);
  }

  PlanTable _table = PlanTable::HalfTurn;
  int _total = 0;
  int _visited = 0;
#endif
};

#ifdef __EMSCRIPTEN__
// The optional web pack contains one byte per state. Only the solved state has distance zero.
std::vector<uint8_t> LoadDistances(char const* file, int solved, int maxDistance) {
  std::ifstream input(file, std::ios::binary | std::ios::ate);
  if (input.tellg() != kStates) {
    return {};
  }
  std::vector<uint8_t> distances(kStates);
  if (!input.seekg(0).read(reinterpret_cast<char*>(distances.data()), kStates)) {
    return {};
  }
  int reachable = 0;
  for (int state = 0; state < kStates; ++state) {
    int const d = distances[state];
    if ((d == 0) != (state == solved) || (d != kUnseen && d > maxDistance)) {
      return {};
    }
    reachable += d != kUnseen;
  }
  if (reachable != kReachableStates) {
    return {};
  }
  return distances;
}
#endif

/* Half-turn-metric distance to solved for every state. */
std::vector<uint8_t> HalfTurnTable(Indexer const& indexer, int solved) {
  std::vector<uint8_t> dist(kStates, kUnseen);
  std::deque<int> queue{solved};
  dist[solved] = 0;
  TableProgress progress(PlanTable::HalfTurn, kReachableStates);
  while (!queue.empty()) {
    int const s = queue.front();
    queue.pop_front();
    for (int t = 0; t < kTurns; ++t) {
      int const n = Turn(indexer, s, t);
      if (dist[n] == kUnseen) {
        dist[n] = static_cast<uint8_t>(dist[s] + 1);
        queue.push_back(n);
      }
    }
    progress.Visit();
  }
  return dist;
}

/* Primitives to solved for every (state, vertical axis). */
std::vector<uint8_t> PrimitiveTable(Indexer const& indexer, int solved, bool neg) {
  std::vector<uint8_t> dist(static_cast<std::size_t>(kStates) * 3, kUnseen);
  std::deque<int> queue;
  for (int u = 0; u < 3; ++u) {
    dist[static_cast<std::size_t>(solved) * 3 + u] = 0;
    queue.push_back(solved * 3 + u);
  }
  std::vector<int> previous;
  previous.reserve(4);
  TableProgress progress(PlanTable::Primitive, kReachableStates * 3);
  while (!queue.empty()) {
    int const node = queue.front();
    queue.pop_front();
    int const s = node / 3;
    int const u = node % 3;
    uint8_t const d = dist[node];
    // Predecessors: the inverse turn about u, and the other vertical axes.
    previous.assign(1, Turn(indexer, s, u * 3 + 1) * 3 + u);
    if (neg) {
      previous.push_back(Turn(indexer, s, u * 3 + 0) * 3 + u);
    }
    for (int v = 0; v < 3; ++v) {
      if (v != u) {
        previous.push_back(s * 3 + v);
      }
    }
    for (int const p : previous) {
      if (dist[p] == kUnseen) {
        dist[p] = static_cast<uint8_t>(d + 1);
        queue.push_back(p);
      }
    }
    progress.Visit();
  }
  return dist;
}

/* Perm `p` with the cube axes along base axes `r1` and `r2` swapped. */
int PermIndex(std::array<int, 3> const& p) {
  for (int i = 0; i < 6; ++i) {
    if (kRolePerms[i] == p) {
      return i;
    }
  }
  return -1;
}

int Swapped(int p, int r1, int r2) {
  std::array<int, 3> q = kRolePerms[p];
  std::swap(q[r1], q[r2]);
  return PermIndex(q);
}

constexpr std::array<std::pair<int, int>, 3> kSwaps{{{0, 1}, {0, 2}, {1, 2}}};

/* Primitives to solved for every (state, perm): a turn by any arm, or a swap of the cube axes along
   two base axes, each counting one (superdex_cube_solve's PermPlanTable). */
std::vector<uint8_t>
PermPlanTable(Indexer const& indexer, int solved, std::vector<Arm> const& arms) {
  std::vector<uint8_t> dist(static_cast<std::size_t>(kStates) * 6, kUnseen);
  std::deque<int> queue;
  for (int p = 0; p < 6; ++p) {
    dist[static_cast<std::size_t>(solved) * 6 + p] = 0;
    queue.push_back(solved * 6 + p);
  }
  std::vector<int> previous;
  previous.reserve(arms.size() + std::size(kSwaps));
  TableProgress progress(PlanTable::Arms, kReachableStates * 6);
  while (!queue.empty()) {
    int const node = queue.front();
    queue.pop_front();
    int const s = node / 6;
    int const p = node % 6;
    uint8_t const d = dist[node];
    previous.clear();
    for (Arm const& arm : arms) {
      previous.push_back(Turn(indexer, s, kRolePerms[p][arm.role] * 3 + (1 - arm.sign)) * 6 + p);
    }
    for (auto const [r1, r2] : kSwaps) {
      previous.push_back(s * 6 + Swapped(p, r1, r2));
    }
    for (int const q : previous) {
      if (dist[q] == kUnseen) {
        dist[q] = static_cast<uint8_t>(d + 1);
        queue.push_back(q);
      }
    }
    progress.Visit();
  }
  return dist;
}

/* The frame-aligned orientation (external index 9..32) with perm `perm` nearest `cubeInBase`. */
int ReorientToPerm(Mat3 const& cubeInBase, int perm) {
  int best = -1;
  double bestAngle = 1e9;
  for (int r = 0; r < kRotations; ++r) {
    Mat3 const& goal = Rotations()[r];
    double alignment = 0.0;
    if (CurrentPerm(goal, alignment) != perm) {
      continue;
    }
    double const angle = Angle(Multiply(Transpose(goal), cubeInBase));
    if (angle < bestAngle) {
      bestAngle = angle;
      best = r;
    }
  }
  return kTurns + best;
}

/* Values built once per key and shared. The lock covers only finding a key's entry; each entry's
   value is built once, outside it, and published by its std::call_once. */
template <typename Key, typename Value>
class OnceCache {
 public:
  template <typename Build>
  std::shared_ptr<Value const> Get(Key const& key, Build const& build) {
    std::shared_ptr<Entry> entry;
    {
      std::scoped_lock const lock{_mutex};
      std::shared_ptr<Entry>& found = _entries[key];
      if (found == nullptr) {
        found = std::make_shared<Entry>();
      }
      entry = found;
    }
    std::call_once(entry->once, [&] { entry->value = build(); });
    return entry->value;
  }

 private:
  struct Entry {
    std::once_flag once;
    std::shared_ptr<Value const> value;
  };
  std::mutex _mutex;
  std::map<Key, std::shared_ptr<Entry>> _entries;
};

} // namespace

Indexer::Indexer() {
  std::array<int, kCorners> seen{};
  for (int o = 0; o < kRotations; ++o) {
    _slot[o] = SlotOf(o, kDiagonal);
    _twist[o] = seen[_slot[o]]++;
    _orientation[_slot[o]][_twist[o]] = o;
  }
  _referenceSlot = _slot[0];
  for (int s = 0, r = 0; s < kCorners; ++s) {
    _rank[s] = s == _referenceSlot ? -1 : r++;
    if (s != _referenceSlot) {
      _slotOfRank[_rank[s]] = s;
    }
  }
}

int Indexer::Encode(State const& state) const {
  std::array<int, 7> ranks{};
  int twist = 0;
  for (int k = 6; k >= 0; --k) {
    int const o = state.orientation[k + 1];
    ranks[k] = _rank[_slot[o]];
    twist = twist * 3 + _twist[o];
  }
  int perm = 0;
  for (int i = 0; i < 7; ++i) {
    int smaller = 0;
    for (int j = i + 1; j < 7; ++j) {
      smaller += ranks[j] < ranks[i] ? 1 : 0;
    }
    perm = perm * (7 - i) + smaller;
  }
  return perm * kTwists + twist;
}

State Indexer::Decode(int index) const {
  int perm = index / kTwists;
  int twist = index % kTwists;
  std::array<int, 7> lehmer{};
  for (int i = 6; i >= 0; --i) {
    lehmer[i] = perm % (7 - i);
    perm /= 7 - i;
  }
  std::vector<int> left{0, 1, 2, 3, 4, 5, 6};
  State state;
  state.orientation[0] = 0;
  for (int i = 0; i < 7; ++i) {
    int const rank = left[lehmer[i]];
    left.erase(left.begin() + lehmer[i]);
    state.orientation[i + 1] = _orientation[_slotOfRank[rank]][twist % 3];
    twist /= 3;
  }
  return state;
}

namespace {

/* Turn by lookups: a turn moves each corner to a slot that depends only on the turn and the
   corner's slot, and gives it a twist that depends only on the turn, its slot and its twist. */
class TurnTable {
 public:
  explicit TurnTable(Indexer const& indexer) {
    // Each corner's slot in each slot order, and each order turned (twists do not move corners).
    std::array<std::array<int, 3>, kCorners> orientationOf{};
    std::array<int, kRotations> twistOf{};
    for (int p = 0; p < kPerms; ++p) {
      State const state = indexer.Decode(p * kTwists);
      for (int k = 0; k < 7; ++k) {
        _slots[static_cast<std::size_t>(p) * 7 + k] =
            static_cast<uint8_t>(SlotOf(state.orientation[k + 1], kDiagonal));
      }
      for (int t = 0; t < kTurns; ++t) {
        State const turned = Turned(state, 0, t / 3, TurnAngle(t), kDiagonal);
        _perms[static_cast<std::size_t>(p) * kTurns + t] =
            static_cast<int16_t>(indexer.Encode(turned) / kTwists);
      }
      // The orientation of each (slot, twist), and the twist of each orientation.
      for (int k = 0, power = 1; k < 7; ++k, power *= 3) {
        for (int twist = 0; twist < 3; ++twist) {
          int const o = indexer.Decode(p * kTwists + twist * power).orientation[k + 1];
          orientationOf[SlotOf(o, kDiagonal)][twist] = o;
          twistOf[o] = twist;
        }
      }
    }
    // A turn moves each corner on its own; corner 0, the reference, never moves.
    State one = indexer.Decode(0);
    for (int t = 0; t < kTurns; ++t) {
      for (int slot = 0; slot < kCorners; ++slot) {
        for (int twist = 0; twist < 3; ++twist) {
          one.orientation[1] = orientationOf[slot][twist];
          int const turned = Turned(one, 0, t / 3, TurnAngle(t), kDiagonal).orientation[1];
          _twists[t][slot][twist] = static_cast<uint8_t>(twistOf[turned]);
        }
      }
    }
  }

  [[nodiscard]] int Turn(int index, int turn) const {
    int const p = index / kTwists;
    int twists = index % kTwists;
    uint8_t const* slots = &_slots[static_cast<std::size_t>(p) * 7];
    int turned = 0;
    for (int k = 0, power = 1; k < 7; ++k, power *= 3) {
      turned += _twists[turn][slots[k]][twists % 3] * power;
      twists /= 3;
    }
    return _perms[static_cast<std::size_t>(p) * kTurns + turn] * kTwists + turned;
  }

 private:
  std::vector<uint8_t> _slots = std::vector<uint8_t>(static_cast<std::size_t>(kPerms) * 7);
  std::vector<int16_t> _perms = std::vector<int16_t>(static_cast<std::size_t>(kPerms) * kTurns);
  std::array<std::array<std::array<uint8_t, 3>, kCorners>, kTurns> _twists{};
};

} // namespace

int Turn(Indexer const& indexer, int index, int turn) {
  // Every Indexer encodes alike.
  static TurnTable const table{indexer};
  return table.Turn(index, turn);
}

std::shared_ptr<Tables const> SharedTables(int solved, bool neg) {
  static OnceCache<std::pair<int, bool>, Tables> tables;
  return tables.Get({solved, neg}, [&] {
    auto built = std::make_shared<Tables>();
    built->solved = solved;
    built->neg = neg;
    built->halfTurns = HalfTurnTable(built->indexer, built->solved);
    built->primitives = PrimitiveTable(built->indexer, built->solved, neg);
    return built;
  });
}

std::shared_ptr<Tables const> SharedScrambleTables(int solved) {
  static OnceCache<int, Tables> tables;
  return tables.Get(solved, [&] {
    auto built = std::make_shared<Tables>();
    built->solved = solved;
#ifdef __EMSCRIPTEN__
    built->halfTurns = LoadDistances("/assets/cube-planner/v1/half-turns.bin", solved, 11);
#endif
    if (built->halfTurns.empty()) {
      built->halfTurns = HalfTurnTable(built->indexer, solved);
    }
    return built;
  });
}

std::shared_ptr<std::vector<int> const> Tables::AtDepth(int depth) const {
  static OnceCache<std::pair<Tables const*, int>, std::vector<int>> byDepth;
  return byDepth.Get({this, depth < 0 ? -1 : depth}, [&] {
    auto states = std::make_shared<std::vector<int>>();
    for (int s = 0; s < kStates; ++s) {
      if (halfTurns[s] != kUnseen && (depth < 0 || halfTurns[s] == depth)) {
        states->push_back(s);
      }
    }
    return states;
  });
}

int Tables::DrawScramble(int depth, uint64_t seed, int64_t episode) const {
  std::shared_ptr<std::vector<int> const> const held = AtDepth(depth);
  std::vector<int> const& states = *held;
  if (states.empty()) {
    return -1;
  }
  std::mt19937_64 rng{seed * 1000003ull + static_cast<uint64_t>(episode)};
  return states[std::uniform_int_distribution<std::size_t>{0, states.size() - 1}(rng)];
}

std::pair<int, double> VerticalAxis(Mat3 const& cubeInBase) {
  int best = 0;
  for (int a = 1; a < 3; ++a) {
    best = std::abs(cubeInBase[3 + a]) > std::abs(cubeInBase[3 + best]) ? a : best;
  }
  return {best, std::abs(cubeInBase[3 + best])};
}

int ReorientMove(Mat3 const& cubeInBase, int axis) {
  int best = -1;
  double bestAngle = 1e9;
  for (int r = 0; r < kRotations; ++r) {
    Mat3 const& goal = Rotations()[r];
    if (std::abs(goal[3 + axis]) < 0.5) {
      continue;
    }
    double const angle = Angle(Multiply(Transpose(goal), cubeInBase));
    if (angle < bestAngle) {
      bestAngle = angle;
      best = r;
    }
  }
  return kTurns + best;
}

Step NextStep(Tables const& tables, int state, Mat3 const& cubeInBase) {
  auto const [axis, alignment] = VerticalAxis(cubeInBase);
  Step step;
  step.left = tables.Primitives(state, axis);
  bool const vertical = alignment >= kVertical;
  auto const lowers = [&](int turn) {
    return tables.Primitives(Turn(tables.indexer, state, turn), axis) + 1 == step.left;
  };
  if (vertical && lowers(axis * 3)) {
    step = {.kind = 2, .move = axis * 3, .skill = 1, .left = step.left};
  } else if (tables.neg && vertical && lowers(axis * 3 + 1)) {
    step = {.kind = 2, .move = axis * 3 + 1, .skill = 2, .left = step.left};
  } else {
    int bestAxis = -1;
    for (int v = 0; v < 3; ++v) {
      if ((v != axis || !vertical) &&
          (bestAxis < 0 || tables.Primitives(state, v) < tables.Primitives(state, bestAxis))) {
        bestAxis = v;
      }
    }
    step = {.kind = 1, .move = ReorientMove(cubeInBase, bestAxis), .skill = 0, .left = step.left};
  }
  return step;
}

int ArmSkill(Arm const& arm) {
  constexpr std::array<int, 3> kFirst{3, 1, 5}; // x, y, z
  return kFirst[arm.role] + arm.sign;
}

std::vector<Arm> ArmsOfMask(int mask) {
  std::vector<Arm> arms;
  for (int role : {1, 0, 2}) {
    for (int sign = 0; sign < 2; ++sign) {
      Arm const arm{.role = role, .sign = sign};
      if ((mask >> (ArmSkill(arm) - 1)) & 1) {
        arms.push_back(arm);
      }
    }
  }
  return arms;
}

int CurrentPerm(Mat3 const& cubeInBase, double& alignment) {
  std::array<int, 3> p{};
  alignment = 1.0;
  for (int b = 0; b < 3; ++b) {
    int best = 0;
    for (int a = 1; a < 3; ++a) {
      best = std::abs(cubeInBase[3 * b + a]) > std::abs(cubeInBase[3 * b + best]) ? a : best;
    }
    p[b] = best;
    alignment = std::min(alignment, std::abs(cubeInBase[3 * b + best]));
  }
  return PermIndex(p);
}

int PermOf(Mat3 const& cubeInBase) {
  double alignment = 0.0;
  int const p = CurrentPerm(cubeInBase, alignment);
  return p >= 0 ? p : CurrentPerm(Rotations()[NearestRotation(cubeInBase)], alignment);
}

std::shared_ptr<ArmTables const> SharedArmTables(Tables const& base, int mask) {
  static OnceCache<std::pair<Tables const*, int>, ArmTables> tables;
  return tables.Get({&base, mask}, [&] {
    auto built = std::make_shared<ArmTables>();
    built->base = &base;
    built->mask = mask;
    built->arms = ArmsOfMask(mask);
#ifdef __EMSCRIPTEN__
    if (mask == kFullArmMask) {
      // With all six turns available, every orientation has the same distance.
      auto const distances =
          LoadDistances("/assets/cube-planner/v1/full-arms.bin", base.solved, 14);
      if (!distances.empty()) {
        built->plan.resize(kStates * kRolePerms.size());
        auto out = built->plan.begin();
        for (uint8_t d : distances) {
          out = std::fill_n(out, kRolePerms.size(), d);
        }
        return built;
      }
    }
#endif
    built->plan = PermPlanTable(base.indexer, base.solved, built->arms);
    return built;
  });
}

Step NextArmStep(ArmTables const& tables, int state, Mat3 const& cubeInBase) {
  Indexer const& indexer = tables.base->indexer;
  double aligned = 0.0;
  int const p = CurrentPerm(cubeInBase, aligned);
  int const q = PermOf(cubeInBase);
  Step step;
  step.left = tables.Primitives(state, q);
  bool reseat = p < 0;
  if (p >= 0) {
    for (Arm const& arm : tables.arms) {
      int const turn = kRolePerms[p][arm.role] * 3 + arm.sign;
      if (tables.Primitives(Turn(indexer, state, turn), p) + 1 != step.left) {
        continue;
      }
      double const along = std::abs(cubeInBase[3 * arm.role + kRolePerms[p][arm.role]]);
      if (along >= (arm.role == 1 ? kVertical : kInPalm)) {
        return {.kind = 2, .move = turn, .skill = ArmSkill(arm), .left = step.left};
      }
      reseat = true;
    }
  }
  // A swap of two cube axes, or a re-seat in the nearest perm.
  std::vector<int> candidates;
  if (reseat) {
    candidates.push_back(q);
  }
  for (auto const [r1, r2] : kSwaps) {
    candidates.push_back(Swapped(q, r1, r2));
  }
  int best = candidates[0];
  for (int const c : candidates) {
    best = tables.Primitives(state, c) < tables.Primitives(state, best) ? c : best;
  }
  return {.kind = 1, .move = ReorientToPerm(cubeInBase, best), .skill = 0, .left = step.left};
}

} // namespace superdex::lab::cube::plan
