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

#include "Logging/LogMacros.h"
#include "Modules/ModuleManager.h"

DECLARE_LOG_CATEGORY_EXTERN(LogSuperDexTeleop, Log, All);

#define SDT_LOG(Verbosity, Format, ...) \
  UE_CLOG(                              \
      true,                             \
      LogSuperDexTeleop,                \
      Verbosity,                        \
      TEXT("[%hs::%d] ") Format,        \
      __FUNCTION__,                     \
      __LINE__,                         \
      ##__VA_ARGS__)

/** The SuperDexTeleop module. */
class FSuperDexTeleopModule : public IModuleInterface {
 public:
  /** IModuleInterface implementation */
  virtual void StartupModule() override;
  virtual void ShutdownModule() override;
};
