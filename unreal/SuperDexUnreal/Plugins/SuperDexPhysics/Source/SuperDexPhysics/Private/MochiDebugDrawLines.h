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

#include "MochiConversions.h"
#include "MochiDebugDrawComponent.h"

#include <mochi_physics/mochi_physics.h>

/**
 * Convert Mochi debug-draw data to an Unreal line list. Each sphere becomes three axis-aligned
 * circles.
 *
 * @param DrawData Debug-draw data gathered from the native scene.
 * @param M2u Native-to-Unreal coordinate converter.
 * @param LineLengthMultiplier Scale applied to every line about its start.
 * @return The converted lines.
 */
TSharedRef<const FMochiDebugDrawLines> ToUnrealDebugDrawLines(
    const mochi::DebugDrawData& DrawData,
    const FMochiToUnrealConverter_float& M2u,
    float LineLengthMultiplier);

/**
 * Drop a reference to lines on a worker thread, so that freeing a large snapshot never stalls the
 * calling thread.
 *
 * @param Lines Reference to release.
 */
void ReleaseDebugDrawLinesAsync(TSharedPtr<const FMochiDebugDrawLines>&& Lines);
