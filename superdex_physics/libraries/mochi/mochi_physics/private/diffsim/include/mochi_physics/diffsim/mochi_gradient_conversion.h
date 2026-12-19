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

#include <mochi_core/utils/transform_rt.h>

namespace mochi::diffsim {

// Rigid gradients start with three translation entries, followed by three Lie or four
// quaternion (XYZW) entries. The rotation gradient is converted at the given state.
MOCHI_API void ConvertRigidGradientLieToQuaternion(
    TransformRT const& state,
    Span<real const> inGrad,
    Span<real> outGrad,
    Error& error);

MOCHI_API void ConvertRigidGradientQuaternionToLie(
    TransformRT const& state,
    Span<real const> inGrad,
    Span<real> outGrad,
    Error& error);

// Both pose and outGrad have one entry per DoF. Only the 3D rotation blocks of outGrad are
// converted in place. The pose uses rotation vectors in both directions.
MOCHI_API void ConvertArticulatedGradientLieToRotationVector(
    Actor const* actor,
    Span<real const> pose,
    Span<real> outGrad,
    Error& error);

MOCHI_API void ConvertArticulatedGradientRotationVectorToLie(
    Actor const* actor,
    Span<real const> pose,
    Span<real> outGrad,
    Error& error);

} // namespace mochi::diffsim
