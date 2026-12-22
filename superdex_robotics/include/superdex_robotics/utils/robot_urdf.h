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

#include <superdex_robotics/utils/file_utils.h>

#include <string_view>

namespace superdex::robotics {

/* @brief One composed bot line inside a `superdex-robot-urdf/1` provenance stamp comment. */
struct RobotUrdfBotStamp {
  DynamicString name;
  DynamicString physicsHash;
};

/* @brief One golden or fitted part line inside a `superdex-robot-urdf/1` provenance stamp. */
struct RobotUrdfPartStamp {
  DynamicString bot;
  /* @brief "golden" (physics_hash of golden bot) or "fitted" (Override::fit.baseHash). */
  DynamicString role;
  DynamicString file;
  DynamicString hash;
};

/* @brief Parsed `superdex-robot-urdf/1` provenance stamp from a stamped robot URDF. */
struct RobotUrdfStamp {
  DynamicString headerLine;
  DynamicString regenerateCommand;
  DynamicString source;
  DynamicString sourceHash;
  DynamicString nameMap;
  DynamicString nameMapHash;
  DynamicArray<RobotUrdfBotStamp> bots;
  DynamicArray<RobotUrdfPartStamp> parts;
  DynamicString bodyHash;
};

/* @brief Renames all links and joints in the URDF subtree rooted at @ref rootLink whose names start
 * with @ref oldPrefix to start with @ref newPrefix (e.g., renaming a Wuji hand subtree rooted at
 * `left_real_mount` from `left_real_*` to `l_*` for real-robot ROS controller compatibility). */
struct RobotUrdfSubtreePrefixRename {
  DynamicString rootLink;
  DynamicString oldPrefix;
  DynamicString newPrefix;
};

/* @brief Options for exporting a robot-ready URDF stamped with golden physics hashes. */
struct RobotUrdfExportOptions {
  /* @brief Explicit URDF `<robot name="...">`. When @ref realRobotHeader is true, automatically
   * ensures the name ends in `_real_robot` (avoiding double suffix). */
  DynamicString robotName;
  /* @brief Options forwarded to @ref SaveBotSceneToUrdfString when exporting a scene (and whose
   * @ref SceneUrdfOptions::jointVelocityLimits also override single-bot joint velocity limits). */
  SceneUrdfOptions sceneOptions;
  /* @brief Optional post-export subtree prefix renames (e.g. hand links/joints to `l_`/`r_`). */
  DynamicArray<RobotUrdfSubtreePrefixRename> subtreePrefixRenames;
  /* @brief Optional per-station name-map JSON path whose settings were loaded (recorded in stamp).
   */
  DynamicString nameMapPath;
  /* @brief Optional mesh writer. Null omits `<visual>` and `<collision>` elements. */
  SceneUrdfMeshWriter meshWriter;
  /* @brief Optional override for the stamp's `source:` field. When empty, a repo-relative
   * `arvr/...` path (or `.superdex_root`-relative path) is computed automatically. */
  DynamicString sourceLabel;
  /* @brief Optional command appended to the stamp header line as `Regenerate with: <command>`.
   * Must not contain `--` (forbidden inside XML comments); prefer a Buck target with baked args. */
  DynamicString regenerateCommand;
  /* @brief When true (default), emit the explicit `REAL ROBOT: generated from golden + fitted
   * SuperDex assets for the physical station. Do not edit.` first line and ensure `<robot name>`
   * ends in `_real_robot`. */
  bool realRobotHeader = true;
};

enum class RobotUrdfCheckStatus {
  Ok,
  Edited,
  Stale,
  Error,
};

struct RobotUrdfCheckResult {
  RobotUrdfCheckStatus status = RobotUrdfCheckStatus::Error;
  DynamicString message;
  RobotUrdfStamp stamp;
  DynamicArray<DynamicString> staleBots;
};

/* @brief Load per-station URDF export naming settings (`robotName`, `instanceName`,
 * `stripIndexPrefixes`, `linkAliases`, `subtreePrefixRenames`) from a JSON name-map file into
 * @p options (and set `options.nameMapPath`). */
MOCHI_API void LoadRobotUrdfNameMapFile(
    std::string_view nameMapPath,
    RobotUrdfExportOptions& options,
    superdex::Error& error);

/* @brief Parse the leading `<!-- superdex-robot-urdf/1 ... -->` comment from a URDF string
 * (delegates to the single authoritative parser in `superdex/control/robot_urdf_stamp.h`). */
[[nodiscard]] MOCHI_API bool ParseRobotUrdfStamp(
    std::string_view urdfXml,
    RobotUrdfStamp& outStamp,
    std::string_view* outBodyAfterStamp,
    superdex::Error& error);

/* @brief Export a spawnable `.superdex_bot`, `.superdex_bot_archive`, `.superdex_scene`, or
 * `.superdex_scene_archive` to a deterministic robot-ready URDF XML string stamped with its
 * `superdex-robot-urdf/1` provenance comment. Refuses abstract bots/scenes, movable
 * joints with no velocity limit, and any `--` sequence inside the XML comment. */
[[nodiscard]] MOCHI_API DynamicString ExportRobotUrdfString(
    std::string_view sourcePath,
    RobotUrdfExportOptions const& options,
    superdex::Error& error,
    DynamicString* detail = nullptr);

/* @brief Export a robot-ready stamped URDF to @p outputPath (creating parent directories as
 * needed). */
MOCHI_API void ExportRobotUrdfFile(
    std::string_view sourcePath,
    std::string_view outputPath,
    RobotUrdfExportOptions const& options,
    superdex::Error& error,
    DynamicString* detail = nullptr);

/* @brief Check a stamped robot URDF XML string against its `body_hash` (catching hand edits as
 * @ref RobotUrdfCheckStatus::Edited) and, when @p sourcePath is non-empty, against the current
 * composed source (`source_hash`, `name_map_hash`, every bot's `physics_hash`, every golden/fitted
 * part hash, AND exact byte-for-byte regeneration to catch exporter/option changes). */
[[nodiscard]] MOCHI_API RobotUrdfCheckResult CheckRobotUrdfString(
    std::string_view urdfXml,
    std::string_view sourcePath,
    RobotUrdfExportOptions const& options = {});

/* @brief Check a stamped robot URDF file on disk against its `body_hash` and optional
 * @p sourcePath. */
[[nodiscard]] MOCHI_API RobotUrdfCheckResult CheckRobotUrdfFile(
    std::string_view urdfPath,
    std::string_view sourcePath = {},
    RobotUrdfExportOptions const& options = {});

} // namespace superdex::robotics
