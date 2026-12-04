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

#include <mochi_physics/mochi_physics.h>

namespace superdex::web {

/* @brief The Mochi context every scene shares, one per process, so that a scene can be created
 * before the old one is destroyed: two contexts alive on one thread hang in marl when either is
 * destroyed. */
inline mochi::Context* GetSceneContext() {
  static mochi::Context* const context = mochi::CreateContext(0);
  return context;
}

} // namespace superdex::web
