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

#include "mochi_ecs_init.h"
#include "mochi_ecs_registry.h"

#include "mochi_materials.h" // material::InitializeOnce is declared inline

namespace mochi {

// clang-format off
// Having function declarations here avoids header dependencies.
namespace actor { void InitializeOnce(ecs::Registry& reg); }
namespace articulated { void InitializeOnce(ecs::Registry& reg); }
namespace blended { void InitializeOnce(ecs::Registry& reg); }
namespace capture { void InitializeOnce(ecs::Registry& reg); }
namespace common_components { void InitializeOnce(ecs::Registry& reg); }
namespace compound { void InitializeOnce(ecs::Registry& reg); }
namespace constraint { void InitializeOnce(ecs::Registry& reg); }
namespace contact { void InitializeOnce(ecs::Registry& reg); }
namespace contact_filter { void InitializeOnce(ecs::Registry& reg); }
namespace controller { void InitializeOnce(ecs::Registry& reg); }
namespace debug_draw_systems { void InitializeOnce(ecs::Registry& reg); }
namespace differentiable { void InitializeOnce(ecs::Registry& reg); }
namespace discretization { void InitializeOnce(ecs::Registry& reg); }
namespace group { void InitializeOnce(ecs::Registry& reg); }
namespace island { void InitializeOnce(ecs::Registry& reg); }
namespace profiler { void InitializeOnce(ecs::Registry& reg); }
namespace query { void InitializeOnce(ecs::Registry& reg); }
namespace rigid { void InitializeOnce(ecs::Registry& reg); }
namespace rom { void InitializeOnce(ecs::Registry& reg); }
namespace rom::hyper { void InitializeOnce(ecs::Registry& reg); }
namespace rom::jacobian { void InitializeOnce(ecs::Registry& reg); }
namespace scene_recorder { void InitializeOnce(ecs::Registry& reg); }
namespace shape { void InitializeOnce(ecs::Registry& reg); }
namespace simulation { void InitializeOnce(ecs::Registry& reg); }
namespace skinned { void InitializeOnce(ecs::Registry& reg); }
namespace sleep { void InitializeOnce(ecs::Registry& reg); }
namespace snle { void InitializeOnce(ecs::Registry& reg); }
namespace soft { void InitializeOnce(ecs::Registry& reg); }
namespace shell { void InitializeOnce(ecs::Registry& reg); }
namespace point_cloud_contact { void InitializeOnce(ecs::Registry& reg); }
namespace rod { void InitializeOnce(ecs::Registry& reg); }
namespace step { void InitializeOnce(ecs::Registry& reg); }
// clang-format on

void ecs::InitializeOnce(ecs::Registry& reg) {
  actor::InitializeOnce(reg);
  articulated::InitializeOnce(reg);
  blended::InitializeOnce(reg);
  capture::InitializeOnce(reg);
  common_components::InitializeOnce(reg);
  compound::InitializeOnce(reg);
  constraint::InitializeOnce(reg);
  contact::InitializeOnce(reg);
  contact_filter::InitializeOnce(reg);
  controller::InitializeOnce(reg);
  debug_draw_systems::InitializeOnce(reg);
  differentiable::InitializeOnce(reg);
  discretization::InitializeOnce(reg);
  group::InitializeOnce(reg);
  island::InitializeOnce(reg);
  material::InitializeOnce(reg);
  profiler::InitializeOnce(reg);
  query::InitializeOnce(reg);
  rigid::InitializeOnce(reg);
  rom::hyper::InitializeOnce(reg);
  rom::InitializeOnce(reg);
  rom::jacobian::InitializeOnce(reg);
  scene_recorder::InitializeOnce(reg);
  shape::InitializeOnce(reg);
  simulation::InitializeOnce(reg);
  skinned::InitializeOnce(reg);
  sleep::InitializeOnce(reg);
  snle::InitializeOnce(reg);
  soft::InitializeOnce(reg);
  shell::InitializeOnce(reg);
  point_cloud_contact::InitializeOnce(reg);
  rod::InitializeOnce(reg);

  // Must come last: its post-restore systems read derived state rebuilt by other post-restore
  // systems, and post-restore systems run in registration order.
  step::InitializeOnce(reg);
}

} // namespace mochi
