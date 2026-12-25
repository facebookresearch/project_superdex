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

#include <superdex_lab/tasks/cube_solve_plan.h>
#include "cube_2x2.h"

#include <superdex_lab/lab_kinds.h>

#include <memory>

namespace superdex::lab {
namespace {

std::unique_ptr<Component> MakeSolvePlan(BindContext& ctx) {
  return CubeSolveLoop<Cube2>::Bind(ctx, {});
}

std::unique_ptr<Component> MakeSolvePlanArms(BindContext& ctx) {
  return CubeSolveLoop<Cube2>::Bind(ctx, {.arms = ctx.Feature("global.plan_arms")});
}

} // namespace

void RegisterCubeSolvePlan(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = "cube_solve_plan", .make = &MakeSolvePlan});
  kinds.Register(ComponentKind{.name = "cube_solve_plan_arms", .make = &MakeSolvePlanArms});
}

} // namespace superdex::lab
