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

#include <superdex_robotics/superdex_robotics.h>

#include <mochi_core/utils/dynamic_array.h>

#include <utility>
#include <variant>

namespace superdex::studio {

// Move Override blocks to the end of modifications, where they must stay, keeping the relative
// order of non-override modifications and of any Override blocks. Avoid std::stable_partition:
// BotMod is 16-byte aligned and MSVC's std::stable_partition temporary buffer rejects extended
// alignment without a macro override.
inline void KeepOverrideLast(superdex::robotics::ModBotPrefab& modBotPrefab) {
  auto& mods = modBotPrefab.modifications;
  mochi::DynamicArray<superdex::robotics::BotMod> ordered;
  ordered.reserve(mods.size());
  for (auto& mod : mods) {
    if (!std::holds_alternative<superdex::robotics::Override>(mod)) {
      ordered.push_back(std::move(mod));
    }
  }
  for (auto& mod : mods) {
    if (std::holds_alternative<superdex::robotics::Override>(mod)) {
      ordered.push_back(std::move(mod));
    }
  }
  mods = std::move(ordered);
}

} // namespace superdex::studio
