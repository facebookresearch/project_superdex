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

#include <superdex_lab/task_env_config.h>

#include <superdex/control/collision_geometry.h>
#include <superdex/control/controller_spec.h>
#include <superdex/control/golden_collision.h>
#include <superdex/control/robot_description.h>
#include <superdex/control/robot_model.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>

#include <mochi_core/utils/transform_rt.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

/* @brief Structured audit record for a lab-level override (sceneOverrides or golden-deviation
 * botOverrides) applied before spawning and control lowering. */
struct GoldenOverrideRecord {
  std::string scope;
  std::string target;
  std::string patchJson;
};

/* @brief Resolved immutable controller model and calibration/limits for one composed slot. */
struct ComposedSlotModel {
  std::string slot;
  std::string bot;
  control::RobotDescription description;
  control::ControllerInertialCalibration calibration;
  control::ControllerLimits limits;
  std::shared_ptr<control::RobotModel const> model;
  /* @brief Same immutable RobotModel with GravityCompensation::Full, for driver.gravity / firmware
   * gravity on slots whose arm controller runs with GravityCompensation::None. */
  std::shared_ptr<control::RobotModel const> gravityModel;
  /* @brief Optional lowered controller collision geometry (`golden_collision/1`) and solver flags.
   */
  std::optional<control::CollisionGeometry> collisionGeometry;
  bool collisionRowPerLinkPair = true;
  bool collisionCullByLinkSpheres = true;
  /* @brief Nominal scene placement (`parentFromBot`) for this slot's bot before any mount DR. */
  std::optional<mochi::TransformRT> nominalWorldFromRoot;
};

/* @brief Result of resolving a unified composed lab (native .superdex_scene & .superdex_bot). */
struct ComposedLabResolution {
  bool isComposed = false;
  bool isBundleReload = false;
  robotics::BotScenePrefab scenePrefab;
  std::string botsRoot;
  /* @brief Pre-composed BotPrefabs keyed by BotEntry::path (per-entry key when overrides apply). */
  std::map<std::string, robotics::BotPrefab, std::less<>> composedBots;
  std::map<std::string, ComposedSlotModel> slotModels;
  /* @brief Parsed collision policy (`golden_collision/1`) and optional pre-merged multi-slot
   * RobotDescription and CollisionGeometry (sharedIk / cross_arm diff_ik) computed at resolve. */
  std::optional<control::CollisionPolicy> collisionPolicy;
  bool collisionPolicyDisabled = false;
  std::optional<control::RobotDescription> sharedDescription;
  std::optional<control::CollisionGeometry> sharedCollisionGeometry;
  bool sharedCollisionRowPerLinkPair = true;
  bool sharedCollisionCullByLinkSpheres = true;
  std::vector<GoldenOverrideRecord> goldenOverrides;
  /* @brief When true before calling @ref ResolveComposedLab, bad entries in `sceneOverrides` (and
   * scene-file `overrides`) are reported in @ref sceneOverrideIssues / @ref sceneOverrideEntries
   * and skipped instead of failing resolution (same report mode as
   * @ref robotics::ComposeBotResults::reportOverrides). */
  bool reportSceneOverrides = false;
  /* @brief Structured issues from scene-file and lab-level `sceneOverrides`. */
  mochi::DynamicArray<robotics::BotComposeIssue> sceneOverrideIssues;
  /* @brief Per-entry outcomes for lab-level `sceneOverrides` (in entry order). */
  mochi::DynamicArray<robotics::BotOverrideEntryResult> sceneOverrideEntries;
  std::vector<std::string> inputFiles;
  /* @brief Non-zero nominal joint encoder zero offsets [rad or m] per active bot
   * (botName -> jointName -> offset). */
  std::map<std::string, std::map<std::string, double>> botNominalEncoderOffsets;

  /* @brief Lookup callback passing pre-composed BotPrefabs to LoadBotScene without re-reading disk.
   * Lifetime: captures `this`; the returned callback must not outlive this `ComposedLabResolution`,
   * and this object must not be moved while the callback is in use. */
  [[nodiscard]] robotics::BotPrefabLookup BotLookup() const {
    return [this](std::string_view key) -> robotics::BotPrefab const* {
      auto const it = composedBots.find(key);
      return it == composedBots.end() ? nullptr : &it->second;
    };
  }
};

/* @brief Resolve a unified composed lab from native .superdex_scene and .superdex_bot files:
 * applies reflection sceneOverrides and slot botOverrides, enforces CheckSpawnable (refusing
 * abstract or partially-fitted bots at spawn while Studio opens them freely), audits golden
 * deviations in goldenOverrides, lowers Golden RobotDescription via DescribeForControl
 * (skipFitBlocks + asserting no abstract path reaches controller fields), builds immutable shared
 * RobotModels (vetted_calibration or zero only), and lowers `golden_collision/1` +
 * sceneCollision + collisionPolicy. Leaves non-composed labs untouched (out.isComposed == false)
 * and returns true. */
[[nodiscard]] bool
ResolveComposedLab(LabConfig& config, ComposedLabResolution& out, std::string& error);

/* @brief Compile a composed lab into a self-contained deterministic offline bundle directory:
 *   - .superdex_root
 *   - compiled.superdex_scene + bots/<bot>.superdex_bot + assets/<hash>_<name>
 *   - controller_bundle/<slot>.json (+ controller_bundle/shared.json when multi-slot)
 *   - compiled.resolved.superdex_lab (flat, zero base/embodimentBase/controlBase; slots use
 *     controllerModelSource = "golden_bundle")
 *   - run_config.json ("schema": "superdex_run/2", xxh3_64 hashes, goldenOverrides audit). */
[[nodiscard]] bool CompileLabBundle(
    std::string const& labPath,
    std::string const& outputDir,
    std::string& resolvedLabOut,
    std::string& runConfigOut,
    std::string& error);

} // namespace superdex::lab
