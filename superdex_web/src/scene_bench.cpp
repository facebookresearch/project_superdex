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

// Steps a tuner file or prefab without rendering and reports its speed and how far its bodies
// moved, natively or in WebAssembly under node.
//
// Usage: scene_bench <file> [duration in s, by default the tuner file's]

#include "tuner_scene.h"

#include <mochi_core/mochi_init.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

// Each body's position, so that the bench can report the largest move.
std::vector<mochi::Real3> Positions(superdex::web::TunerScene const& scene) {
  std::vector<mochi::Real3> positions;
  for (int i = 0; i < static_cast<int>(scene.GetBodies().size()); ++i) {
    positions.push_back(scene.GetBodyPose(i).GetTranslation());
  }
  return positions;
}

int Run(std::string const& path, char const* durationArg) {
  std::string error;
  std::unique_ptr<superdex::web::TunerScene> scene =
      superdex::web::TunerScene::Load(path, {}, error);
  if (scene == nullptr) {
    std::printf("%s\n", error.c_str());
    return 1;
  }
  double const duration = durationArg != nullptr ? std::atof(durationArg) : scene->GetDuration();
  if (duration <= 0.0) {
    std::printf("give a duration: %s has none\n", path.c_str());
    return 2;
  }
  long const steps = std::lround(duration / scene->GetTimeStep());
  std::vector<mochi::Real3> const start = Positions(*scene);
  auto const begin = std::chrono::steady_clock::now();
  for (long i = 0; i < steps; ++i) {
    scene->Step();
  }
  double const wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  std::vector<mochi::Real3> const end = Positions(*scene);
  mochi::real largestMove = 0;
  for (size_t i = 0; i < start.size(); ++i) {
    largestMove = std::max(largestMove, mochi::Norm(end[i] - start[i]));
  }
  std::printf(
      "%ld steps in %.2f s: %.0f steps/s, %.1fx real time, largest body move %.2f mm\n",
      steps,
      wall,
      steps / wall,
      duration / wall,
      largestMove * 1000.0);
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: scene_bench <file> [duration in s]\n");
    return 2;
  }
  mochi::Initialize();
  int const result = Run(argv[1], argc > 2 ? argv[2] : nullptr);
  mochi::ShutDown();
  return result;
}
