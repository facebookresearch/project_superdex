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

using UnrealBuildTool;

public class SuperDexControllerPoseSource : ModuleRules
{
    public SuperDexControllerPoseSource(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = ModuleRules.PCHUsageMode.UseExplicitOrSharedPCHs;

        // The settings hold FKey inputs (InputCore) and an EXRControllerPoseType
        // (HeadMountedDisplay).
        PublicDependencyModuleNames.AddRange(new string[] {
            "Core",
            "CoreUObject",
            "DeveloperSettings",
            "HeadMountedDisplay",
            "InputCore",
            "SuperDexPose",
        });

        // Only engine modules that every Unreal Engine has: controllers are read through
        // IXRTrackingSystem (HeadMountedDisplay) and the player's input, so this module needs no XR
        // plugin. SuperDexPhysics' headers come through SuperDexPose, but its symbols
        // (UMochiArticulationBase) only link with a direct dependency.
        PrivateDependencyModuleNames.AddRange(new string[] {
            "Engine",
            "Json",
            "JsonUtilities",
            "SuperDexPhysics",
        });
    }
}
