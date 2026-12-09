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

/* What a replay draws for a recording's bodies, beyond the collision meshes (Mesh3D) that
 * PhysicsRecorder records and Rerun draws. Written once, as static components; files are named by
 * detail::PortableAssetPath, and poses are a translation and an xyzw quaternion.
 * - PhysicsRecorder writes, on the world/ entity of each rigid body and articulated link whose
 *   actor has a render model (mochi::Actor::GetRenderModel): superdex.render.model_file, the
 *   model's pose in the body (superdex.render.model_translation_xyz,
 *   superdex.render.model_quaternion_xyzw) and its scale (superdex.render.model_scale_xyz). Any
 *   other body draws its collision mesh. Soft and rod actors have no render model, and replays do
 *   not draw them yet.
 * - RoboticsRecorder writes, on its robot's data/robotics/robots/<id> entity,
 *   superdex.render.hidden_links: the robot's links that draw nothing, as in Studio, which are
 *   those its skin covers and those without a render model. For a robot whose skin has a render
 *   model, it also writes superdex.render.skin_file, the model's pose in the robot's root frame at
 *   rest (superdex.render.skin_translation_xyz, superdex.render.skin_quaternion_xyzw), its scale
 *   (superdex.render.skin_scale_xyz), and per bone its link (superdex.render.skin_bones, empty for
 *   a bone without one) and that link's pose in the root frame at rest
 *   (superdex.render.skin_bone_translations_xyz and superdex.render.skin_bone_quaternions_xyzw, 3
 *   and 4 values per bone). Links are named by their superdex.physics.link_name.
 * - An overlay (see WriteOverlay) writes superdex.render.body on its own entity. */

#pragma once

#include <superdex_recorder/export.h>

#include <mochi_core/utils/error.h>

#include <string>
#include <string_view>

namespace superdex::recorder {

class Episode;

/* @brief Makes @p entityPath an overlay: a drawing of the recorded body @p bodyEntityPath (with its
 * links) at @p entityPath's own poses, which nothing simulates, such as the Lab's goal ghost at the
 * goal pose. @p entityPath lies outside world/ and has a transform series; its parent path (e.g.
 * lab/goals) is a layer that viewers can toggle and videos can hide. */
SUPERDEX_RECORDER_API void WriteOverlay(
    Episode& episode,
    std::string_view entityPath,
    std::string_view bodyEntityPath,
    mochi::Error& error);

namespace detail {
/* @p file relative to the folder that holds its assets root ("assets/..."), so that it reads the
 * same in every checkout: the outermost folder named assets on its path whose subfolder on the path
 * holds a .superdex_root. Outermost, as an asset can hold assets roots of its own; with a marker,
 * as a SuperDex folder can itself sit in a folder named assets. A file outside one keeps its path.
 * Not exported: it returns std::string. */
std::string PortableAssetPath(std::string_view file);
} // namespace detail

} // namespace superdex::recorder
