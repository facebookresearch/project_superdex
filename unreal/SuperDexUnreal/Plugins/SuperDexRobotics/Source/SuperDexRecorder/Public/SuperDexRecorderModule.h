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

DECLARE_LOG_CATEGORY_EXTERN(LogSuperDexRecorder, Log, All);

#define SDREC_LOG(Verbosity, Format, ...) \
  UE_CLOG(                                \
      true,                               \
      LogSuperDexRecorder,                \
      Verbosity,                          \
      TEXT("[%hs::%d] ") Format,          \
      __FUNCTION__,                       \
      __LINE__,                           \
      ##__VA_ARGS__)

/** The SuperDexRecorder module; loads the native recorder library. */
class FSuperDexRecorderModule final : public IModuleInterface {
 public:
  void StartupModule() override;
  void ShutdownModule() override;

 private:
  void* RecorderDllHandle = nullptr;
};
