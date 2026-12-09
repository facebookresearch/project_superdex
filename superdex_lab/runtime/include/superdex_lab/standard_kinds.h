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

#include <superdex_lab/lab_kinds.h>

#include <string>

namespace superdex::lab {

/// Registers the kinds every Lab binary offers: the core kinds (RegisterCoreKinds), the lift, pose,
/// locomotion, reorient, reach and dexterous-hand task families' kinds, the 2x2 puzzle cube's kinds
/// (RegisterCubeSkillGoal, RegisterCubeSolvePlan, RegisterCubeChainKinds), the lab controllers
/// (RegisterLabControllers) and, in internal builds, the internal kinds (RegisterInternalKinds).
void RegisterStandardKinds(LabKinds& kinds);

/// Lists kind names in the order they were added. Returns JSON with `components`, `terms`,
/// `curricula`, and `scripted_policies` lists and a `controller_registrars` count.
/// Does not load a lab, scene, or engine.
[[nodiscard]] std::string KindNamesText(LabKinds const& kinds);

} // namespace superdex::lab
