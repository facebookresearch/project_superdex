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

#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>

#ifndef SUPERDEX_ROBOTICS_WITHOUT_CONTROL
#include <superdex/control/golden_collision.h>
#include <superdex/control/robot_description.h>

#include <Eigen/Core>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#endif

namespace superdex::robotics {

#ifndef SUPERDEX_ROBOTICS_WITHOUT_CONTROL

/* @brief Computes the canonical 16-char lowercase hex XXH3-64 source mesh fingerprint for a single
 * BotLinkPrefab (length-prefixed shapeFile bytes followed by length-prefixed renderModelFile
 * bytes), matching tools/fit_controller_collision.py provenance.sourceMeshHash. */
[[nodiscard]] MOCHI_API mochi::DynamicString ComputeLinkSourceMeshHash(
    BotLinkPrefab const& link,
    mochi::Error& error);

/* @brief Verify that no declared abstract path targets a field consumed by @ref DescribeForControl
 * (root scale/name, link mass/CoM/inertia/tree/density, or joint type/axis/kinematics/limits/
 * manufacturerArmature). Fails @p error if any abstract path could reach the controller. */
MOCHI_API void ValidateNoAbstractPathsReachController(
    mochi::Span<mochi::DynamicString const> declaredAbstractPaths,
    mochi::Error& error);

/* @brief Lowers a composed .superdex_bot (BotPrefab) directly into a Mochi-free, friction-free
 * superdex::control::RobotDescription for Pinocchio RobotModel construction (zero URDF XML I/O).
 *
 * Pure Golden lowering: reads an explicit list of kinematic, inertial, and mechanical limit fields,
 * explicitly ignoring plant-only fields (joint friction, joint inertia/armature, limitStiffness,
 * limitDamping, and link/skin contact materials). When @p declaredAbstractPaths is non-empty,
 * asserts via @ref ValidateNoAbstractPathsReachController that no abstract path reaches any field
 * read by this lowering. */
[[nodiscard]] MOCHI_API superdex::control::RobotDescription DescribeForControl(
    BotPrefab const& bot,
    mochi::Error& error,
    mochi::Span<mochi::DynamicString const> declaredAbstractPaths = {});

/* @brief Resolves controlled-joint controller armature from an explicit
 * ControllerInertialCalibration.
 *
 * Accepts only mode == "vetted_calibration" (requiring finite non-negative entries for every
 * controlled joint: bounded above by OEM manufacturerArmature when declared on desc, or backed by
 * a pinned, versioned superdex_controller_calibration/1 artifact bound to the robot family by
 * authorityArtifact + authorityHash when OEM manufacturerArmature is absent) or mode == "zero".
 * Refuses "fitted_nominal" and any unknown mode. */
[[nodiscard]] MOCHI_API Eigen::VectorXd ResolveControllerArmature(
    superdex::control::RobotDescription const& desc,
    superdex::control::ControllerInertialCalibration const& calibration,
    std::vector<std::string> const& controlledJoints,
    mochi::Error& error);

/* @brief Resolves, verifies, and merges *.golden_collision.json (golden_collision/1) across a
 * .superdex_bot file and its composed sub-bots (base, AttachBot, ReplaceLinkWithBot, RemoveLink,
 * RenameLinks, and Override scoped replace/with).
 *
 * Verifies provenance.sourceMeshHash (via ComputeLinkSourceMeshHash) and provenance.linkTransforms
 * for every declared collision file, refuses partial coverage on meshed combos, and returns
 * std::nullopt (with OK error) when no bot in the tree declares controllerCollision. */
[[nodiscard]] MOCHI_API std::optional<superdex::control::GoldenCollisionSet>
LoadGoldenCollisionForBot(std::string_view botFilePath, mochi::Error& error);

/* @brief Like @ref LoadGoldenCollisionForBot, composing from a @ref BotEntry (honoring
 * `BotEntry::overrides`, including `replace`/`with` leaf substitution, and `BotEntry::weldRoot`).
 */
[[nodiscard]] MOCHI_API std::optional<superdex::control::GoldenCollisionSet>
LoadGoldenCollisionForBotEntry(
    BotEntry const& botEntry,
    std::string_view scenePath,
    mochi::Error& error);

/* @brief Like @ref LoadGoldenCollisionForBot, verifying retained collision sources directly against
 * a final composed @ref BotPrefab (including any post-composition slot overrides) without
 * re-reading the original entry. */
[[nodiscard]] MOCHI_API std::optional<superdex::control::GoldenCollisionSet>
LoadGoldenCollisionForComposedBot(
    BotPrefab const& effectiveBot,
    ComposeBotResults const& composeResults,
    std::string_view label,
    mochi::Error& error);

#endif

} // namespace superdex::robotics
