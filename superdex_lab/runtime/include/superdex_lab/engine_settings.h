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

#include <string>
#include <vector>

namespace superdex::lab {

class TaskEnv;
struct LabConfig;

/// An engine value in effect in an env (see EngineSettings): its dotted key, its value as JSON
/// text, where it comes from, and the lab field or `randomize_field` family that sets it (empty
/// when none does). Sources: "lab" (the lab sets it), "lab default" (a lab field left at its
/// default), "asset" (the bot scene, task or a prefab sets it) and "Mochi default" (Mochi's
/// default; an asset that sets a value equal to it reads as this); an arm's effort scale has
/// TaskEnv::ArmEffortScale's.
/// Contact defaults and the Newton step tolerance name their "basePhysicsProfile <version>", or
/// "lab" for an explicit override.
/// "domain randomization" identifies an applied draw even when the value did not change.
struct EngineSetting {
  std::string key;
  std::string value;
  std::string source;
  std::string settable;

  bool operator==(EngineSetting const&) const = default;
};

/// `config` with its DR at nominal: its startup DR dropped (LabConfig::dropStartupDr) and no given
/// values, so that an env built from it, before its first reset (which draws the reset DR), holds
/// the values the lab's files give. Its DR entries stay bound, so the features that read them
/// still build.
[[nodiscard]] LabConfig NominalConfig(LabConfig config);

/// Every engine value in effect in `env`, built from `config`, sorted by key: the scene's solver
/// settings (`mochi.scene.solver.*`) and gravity, each actor's contact parameters and mass
/// (`mochi.actor.<actor>.*`), the scene's contact pair overrides (`mochi.pair.<a>|<b>.*`), the
/// env's rates, episode length, settle steps and when it checks the task's criteria
/// (`superdex.control.*`), ArmEffortSettings, BuiltControllerSettings and each of the lab's
/// TaskEnv::InertKeys (`superdex.<key>`, value "inactive", its source saying why). For
/// an env built from NominalConfig and not reset, the values are the
/// lab's defaults.
[[nodiscard]] std::vector<EngineSetting> EngineSettings(TaskEnv& env, LabConfig const& config);

/// The effort scale of each slot's arm that takes one (TaskEnv::ArmEffortScales), sorted by key:
/// `superdex.slots.<slot>.armEffortLimitScale`, settable as `slots.<slot>.armEffortLimitScale`
/// where the lab may set that. Where only a joint_qp filter's effort rows take it (an arm without
/// a JSC_V3), its source says so, and `superdex.slots.<slot>.armServoEffortLimit` lists the effort
/// each arm joint's actuator clips at (N m; "unbounded" for none).
[[nodiscard]] std::vector<EngineSetting> ArmEffortSettings(TaskEnv const& env);

/// Each slot robot's built controllers (TaskEnv::BuiltControllers), sorted by key:
/// `superdex.slots.<slot>.controllers.<name>`, a JSON object of its "type" and, for a LAB_JOINT_PD,
/// per joint ("joints") its "stiffness", "damping" and "effortLimit" (null: none), or for a
/// LAB_JOINT_ACTUATORS its "actuators"; the source is the controller's, settable as
/// `slots.<slot>.controllers.<name>` for a registry robot's part.
[[nodiscard]] std::vector<EngineSetting> BuiltControllerSettings(TaskEnv const& env);

/// `settings` as a flat JSON object, one key per line:
/// {"<key>": {"settable": <lab field or null>, "source": ..., "value": ...}}.
[[nodiscard]] std::string EngineSettingsText(std::vector<EngineSetting> const& settings);

} // namespace superdex::lab
