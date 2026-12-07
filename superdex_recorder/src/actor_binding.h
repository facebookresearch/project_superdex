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

#include <superdex_recorder/episode_restorer.h>
#include <superdex_recorder/frame_bank.h>

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/error.h>
#include <mochi_physics/cpp_api/mochi_actor.h>
#include <mochi_physics/cpp_api/mochi_scene.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Binding recorded actors to scene actors, which the restorer (superdex_recorder_banks) and the
// recording reader (superdex_recorder_physics) share.
namespace superdex::recorder::detail {

/* The actor type a recording names: "rigid", "articulated", "soft" or "rod". */
[[nodiscard]] std::optional<mochi::ActorType> ParseActorType(std::string_view name);

/* Calls visit(name, actor) for each scene actor that is not nested in another. */
template <typename Visit>
void ForEachTopLevelActor(mochi::Scene& scene, Visit visit) {
  scene.ForEachActor([&](mochi::Actor* actor) {
    if (actor != nullptr && !actor->IsNestedLinkActor() && !actor->IsNestedSoftActor()) {
      char const* const name = actor->GetName();
      visit(std::string{name == nullptr ? "" : name}, *actor);
    }
  });
}

/* Binds bank actors to scene actors, as BindRecordedActors does. */
[[nodiscard]] std::vector<RecordedActor>
BindActors(mochi::Scene& scene, mochi::DynamicArray<BankActor> const& actors, mochi::Error& error);

} // namespace superdex::recorder::detail
