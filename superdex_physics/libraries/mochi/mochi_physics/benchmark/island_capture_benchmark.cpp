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

#include "config.h"

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/src/mochi_ecs_utils.h>
#include <mochi_physics/src/mochi_island.h>
#include <mochi_physics/src/mochi_scene.h>

using namespace mochi;

static void IslandState(benchmark::State& state, bool restore, bool canSleep = true) {
  Context* context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = assert_cast<SceneImpl*>(context->CreateScene("Island capture benchmark"));
  scene->SetGravity(Real3{});
  experimental::SetSleepParams(scene, {.canSleep = canSleep}, ErrorAssert{});
  real const coordinates[] = {0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r};
  int const triangles[] = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
  ShapeHandle const shape = context->CreateTriMeshShape(
      MakeConstSpan(coordinates), MakeConstSpan(triangles), ErrorAssert{});
  auto& reg = scene->GetRegistry();
  DynamicArray<entt::entity> actors;
  int const numActors = StaticCast<int>(state.range(0));
  RigidActorParams params;
  params.shape = shape;
  params.colliderType = ColliderType::None;
  for (int i = 0; i < numActors; ++i) {
    Actor* actor = scene->CreateRigidActor(params, ErrorAssert{});
    actors.push_back(GetEntity(reg, actor->GetHandle(), ErrorAssert{}));
  }
  DynamicArray<uint8_t> captured;
  scene->CaptureStateToBytes(captured, ErrorAssert{});
  int const numChangedActors = restore ? numActors * StaticCast<int>(state.range(1)) / 100 : 0;
  for (auto _ : state) {
    if (restore) {
      if (numChangedActors > 1) {
        state.PauseTiming();
        entt::entity const destination = reg.get<CIslandMemberInfo const>(actors[0]).island;
        for (int i = 1; i < numChangedActors; ++i) {
          island::RemoveActor(reg, actors[i]);
          island::AddActor(reg, destination, actors[i]);
        }
        state.ResumeTiming();
      }
      scene->RestoreStateFromBytes(captured, ErrorAssert{});
    } else {
      captured.clear();
      scene->CaptureStateToBytes(captured, ErrorAssert{});
    }
    benchmark::DoNotOptimize(captured.data());
  }
  state.counters["capture_bytes"] = captured.size();
}

BENCHMARK_CAPTURE(IslandState, Capture, false)->Arg(100)->Arg(1000)->Arg(10000);
BENCHMARK_CAPTURE(IslandState, Restore, true)->ArgsProduct({{100, 1000, 10000}, {0, 10, 100}});
BENCHMARK_CAPTURE(IslandState, CaptureWithoutSleep, false, false)->Arg(100)->Arg(1000)->Arg(10000);
BENCHMARK_CAPTURE(IslandState, RestoreWithoutSleep, true, false)
    ->ArgsProduct({{100, 1000, 10000}, {0}});
