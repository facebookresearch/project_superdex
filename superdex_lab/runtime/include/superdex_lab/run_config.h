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

#include <mochi_core/utils/error.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::robotics {
struct BotScenePrefab;
} // namespace superdex::robotics

namespace superdex::lab {

struct LabConfig;

/// The resolved lab a run writes under `stem` (see WriteRunConfig): `<stem>.resolved.superdex_lab`,
/// or `<stem>resolved.superdex_lab` when `stem` names a directory (ends in a separator).
[[nodiscard]] std::string ResolvedLabPath(std::string const& stem);

/// The run file beside it: `<stem>.run.json`, or `<stem>run.json` when `stem` names a directory.
[[nodiscard]] std::string RunFilePath(std::string const& stem);

/// Writes what a run ran beside its outputs, each file whole or not at all (a temporary file
/// renamed over it): `config`, the exact LabConfig the program hands to Collector::Create or
/// TaskEnv::Create, as DumpLabConfig to ResolvedLabPath(`stem`), and to RunFilePath(`stem`) the
/// JSON object `provenance`, which the caller fills (e.g. "program", "argv", "variant",
/// "revision": the caller's, or null, "seed", "globals": StartGlobals, "drValues"), with "format"
/// ("superdex_run/1"), "lab" (`config.source`), "physicsDefaults" (the base profile,
/// its resolved contact and Newton tolerance values and their sources) and "files" (the scene and
/// either the legacy task file or the native episode_spec digest, each {"path", "xxh3_64"} / hash)
/// set. Sets `error` when cannot be hashed or written.
void WriteRunConfig(
    std::string const& stem,
    LabConfig const& config,
    std::string const& provenance,
    mochi::Error& error);

/// The values a tool's run (superdex_eval, superdex_clip, superdex_lab_cli,
/// superdex_record_episodes) starts the globals at, its --globals: each global's "eval" value,
/// every tool's default, or its "default", where training starts.
inline constexpr char const* kGlobalsEval = "eval";
inline constexpr char const* kGlobalsDefault = "default";

/// Applies a tool's --globals `from` to `config`: "default" sets each global's eval value to its
/// default, so the run and its resolved lab start every global where training does; "eval" leaves
/// `config` as it is. Returns false for any other value.
[[nodiscard]] bool ApplyGlobals(std::string_view from, LabConfig& config);

/// What a program says of its run in the run file (see RunProvenance).
struct RunFields {
  std::string program;
  std::vector<std::string> argv;
  std::string variant;
  std::string policy;
  int64_t first = 0;
  int64_t episodes = 0;
  /// The revision the program was built from, as its caller gives it; empty for none.
  std::string revision;
  /// The executable the run file names and hashes ("binary"); empty for the running program's
  /// own, where the platform names it (Linux): its path, and the hash of the running image, which
  /// stays the build that runs when its file is rebuilt in place.
  std::string binary;
  /// A DR values file the run replays (LabConfig::drValues); empty for none.
  std::string drValues;
  /// The tool's --globals (see ApplyGlobals).
  std::string globalsFrom{kGlobalsEval};
};

/// WriteRunConfig's provenance for a run of `config`: `fields`, the revision and the DR values
/// file null when empty, the DR values file as {"path", "xxh3_64"}, with "seed" (config.seed),
/// "globals" (StartGlobals(config, `training`)) and "globalsFrom" (the tool's --globals). Also
/// "binary", the executable as {"path", "xxh3_64"} (null where it cannot be named or read), so two
/// runs show whether one build made them, and "policyRevision", PolicyRunRevision of the policy
/// (null for none); a RevisionMismatch between it and the revision is logged as a warning. Sets
/// `error` when the DR values file cannot be hashed.
[[nodiscard]] std::string
RunProvenance(RunFields const& fields, LabConfig const& config, bool training, mochi::Error& error);

/// The revision of the training run a policy file comes from: the "revision" of the run file
/// params/run.json in the policy's directory, where train.py writes it; empty when there is none.
[[nodiscard]] std::string PolicyRunRevision(std::string const& policy);

/// A warning when a program built at `revision` runs a policy trained at `policyRevision`, each a
/// commit hash, full or short, with a trailing "+" for a modified checkout: empty when either is
/// empty or one is a prefix of the other (ignoring the "+"), else a sentence naming both.
[[nodiscard]] std::string RevisionMismatch(
    std::string_view revision,
    std::string_view policyRevision);

/// Each declared global's value at the start of a run of `config`, as a JSON object: its default
/// for a Collector's training streams (`training`), else its eval value, which eval streams and a
/// TaskEnv on its own run.
[[nodiscard]] std::string StartGlobals(LabConfig const& config, bool training);

/// superdex_lab_cli step's warning for its --seed, which seeds only the noise it adds to the
/// policy's actions (--action-std, or --policy random): empty unless the flag is given
/// (`seedGiven`) while no noise is added (`actionStd` 0, or `actionRows`, actions read from a
/// file).
[[nodiscard]] std::string StepSeedWarning(bool seedGiven, double actionStd, bool actionRows);

struct VerifiedValue {
  std::string path, status, rawStatus, valueHash, downgradeReason, sourceFile, data, report, note;
};

struct LabVerificationReport {
  std::string station;
  bool hasStation = false;
  bool hasTags = false;
  int total = 0, golden = 0, measured = 0, placeholder = 0;
  std::vector<VerifiedValue> values;
};

[[nodiscard]] LabVerificationReport EvaluateLabVerification(LabConfig const& config);
[[nodiscard]] std::string FormatVerificationWarning(
    LabVerificationReport const& report,
    std::string_view labPath);
[[nodiscard]] std::string FormatVerificationJson(
    LabVerificationReport const& report,
    std::string_view labPath,
    bool includeValues = false);
[[nodiscard]] std::string FormatVerificationTable(
    LabVerificationReport const& report,
    std::string_view labPath);
void LogVerificationOnce(LabConfig const& config);

} // namespace superdex::lab
