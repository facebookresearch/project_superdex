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

#include <superdex_lab/tasks/cube_plan.h>

#include <array>
#include <fstream>
#include <iostream>

using namespace superdex::lab::cube;

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: generate_cube_cache HALF_TURNS FULL_ARMS < corner_quaternions.txt\n";
    return 2;
  }
  std::array<Mat3, kCorners> corners{};
  for (auto& corner : corners) {
    std::array<double, 4> q{};
    for (double& x : q) {
      if (!(std::cin >> x)) {
        return 2;
      }
    }
    corner = FromQuaternion(q);
  }
  auto const resting = Read(corners, 0, plan::kDiagonal);
  if (resting.maxLatticeError > 1e-4) {
    std::cerr << "cube rest pose is not on the lattice\n";
    return 1;
  }
  int const solved = plan::Indexer{}.Encode(resting.state);
  auto const base = plan::SharedScrambleTables(solved);
  auto const moves = plan::SharedArmTables(*base, plan::kFullArmMask);
  std::vector<uint8_t> distances(plan::kStates);
  for (int state = 0; state < plan::kStates; ++state) {
    distances[state] = moves->Primitives(state, 0);
    for (int perm = 1; perm < 6; ++perm) {
      if (moves->Primitives(state, perm) != distances[state]) {
        std::cerr << "arm distances depend on orientation at state " << state << '\n';
        return 1;
      }
    }
  }
  auto const write = [](char const* path, std::vector<uint8_t> const& table) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<char const*>(table.data()), table.size());
    output.close();
    return output.good();
  };
  return write(argv[1], base->halfTurns) && write(argv[2], distances) ? 0 : 1;
}
