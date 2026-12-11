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

#include "CoreMinimal.h"
#include "Logging/LogMacros.h"
#include "Modules/ModuleInterface.h"
#include "Modules/ModuleManager.h"

/**
 * Exported (not just extern) so sibling plugins (e.g. SuperDexRobotics) that were split out of this
 * module can keep logging to the shared "Mochi" category without needing their own.
 */
SUPERDEXPHYSICS_API DECLARE_LOG_CATEGORY_EXTERN(LogMochiPhysics, Log, All);

#define SDPH_LOG(Verbosity, Format, ...) \
  UE_CLOG(                               \
      true,                              \
      LogMochiPhysics,                   \
      Verbosity,                         \
      TEXT("[%hs::%d] ") Format,         \
      __FUNCTION__,                      \
      __LINE__,                          \
      ##__VA_ARGS__)

// forward declarations
namespace mochi {
class Context;
} // namespace mochi

/** Module interface providing the native physics context. */
class IMochiPhysicsModule : public IModuleInterface {
 public:
  /**
   * Get the physics module, loading it if needed.
   *
   * @return The requested physics module.
   */
  static inline IMochiPhysicsModule* Get() {
    return FModuleManager::LoadModulePtr<IMochiPhysicsModule>("SuperDexPhysics");
  }

  /**
   * Get whether the physics module is already loaded.
   *
   * @return Whether the module is already loaded.
   */
  static inline bool IsLoaded() {
    return FModuleManager::Get().IsModuleLoaded("SuperDexPhysics");
  }

  /**
   * IMochiPhysicsModule Interface
   *
   * @return The native context supplied by the physics module.
   */
  virtual mochi::Context* GetMochiContext() = 0;
};
