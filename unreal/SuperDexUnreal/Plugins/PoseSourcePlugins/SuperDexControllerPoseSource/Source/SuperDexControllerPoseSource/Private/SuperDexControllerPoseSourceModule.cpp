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

#include "SuperDexControllerPoseSource.h"
#include "SuperDexControllerPoseSourceSettings.h"

#include "Modules/ModuleManager.h"
#include "UObject/UObjectGlobals.h"

/** Applies the controller pose source's settings when they change in the editor. */
class FSuperDexControllerPoseSourceModule : public IModuleInterface {
 public:
  virtual void StartupModule() override {
#if WITH_EDITOR
    SettingsChangedHandle =
        GetMutableDefault<USuperDexControllerPoseSourceSettings>()->OnSettingChanged().AddLambda(
            [](UObject* Settings, FPropertyChangedEvent& Event) {
              USuperDexControllerPoseSource::ReloadAll();
            });
#endif
  }

  virtual void ShutdownModule() override {
#if WITH_EDITOR
    if (SettingsChangedHandle.IsValid() && UObjectInitialized()) {
      if (USuperDexControllerPoseSourceSettings* Settings =
              Cast<USuperDexControllerPoseSourceSettings>(
                  USuperDexControllerPoseSourceSettings::StaticClass()->GetDefaultObject(false))) {
        Settings->OnSettingChanged().Remove(SettingsChangedHandle);
      }
    }
    SettingsChangedHandle.Reset();
#endif
  }

 private:
#if WITH_EDITOR
  FDelegateHandle SettingsChangedHandle;
#endif
};

IMPLEMENT_MODULE(FSuperDexControllerPoseSourceModule, SuperDexControllerPoseSource)
