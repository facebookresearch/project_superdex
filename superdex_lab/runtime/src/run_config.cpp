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

#include <superdex_lab/run_config.h>

#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/log.h>

#include <picojson/picojson.h>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <array>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>

namespace superdex::lab {

namespace {

constexpr char const* kRunFormat = "superdex_run/1";

bool NamesADirectory(std::string const& stem) {
  return !stem.empty() && (stem.back() == '/' || stem.back() == '\\');
}

/* Writes `text` to `path` through a temporary file renamed over it. */
void WriteWhole(std::filesystem::path const& path, std::string const& text, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::error_code status;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), status);
  }
  std::filesystem::path const temporary = path.string() + ".tmp";
  {
    std::ofstream out{temporary, std::ios::binary};
    out << text;
    if (!out) {
      MOCHI_LOG_ERROR("WriteRunConfig: cannot write %s", temporary.string().c_str());
      MOCHI_ERROR_SET(error, "WriteRunConfig: a run file cannot be written");
      return;
    }
  }
  std::filesystem::rename(temporary, path, status);
  if (status) {
    MOCHI_LOG_ERROR(
        "WriteRunConfig: cannot write %s: %s", path.string().c_str(), status.message().c_str());
    MOCHI_ERROR_SET(error, "WriteRunConfig: a run file cannot be written");
  }
}

/* {"path", "xxh3_64"} of the file `path`, its content read from `contents` when that is given. */
picojson::value
HashedFile(std::string const& path, mochi::Error& error, std::string const& contents = {}) {
  DynamicString const hash = robotics::HashGenericFile(contents.empty() ? path : contents, error);
  picojson::object file;
  file["path"] = picojson::value{path};
  file["xxh3_64"] = picojson::value{std::string{hash.c_str(), hash.size()}};
  return picojson::value{file};
}

/* The running program's executable as {"path", "xxh3_64"}: the path its running image resolves to,
   and that image's content, which stays the build that runs when its file is rebuilt in place,
   replaced or removed; null where the platform does not name it (only Linux does here) or it
   cannot be read. */
picojson::value ThisExecutableHashed() {
#if defined(__linux__)
  constexpr char const* kRunningImage = "/proc/self/exe";
  std::error_code status;
  std::filesystem::path const path = std::filesystem::read_symlink(kRunningImage, status);
  if (status) {
    return picojson::value{};
  }
  mochi::Error unread;
  picojson::value const hashed = HashedFile(path.string(), unread, kRunningImage);
  return unread.IsOK() ? hashed : picojson::value{};
#else
  return picojson::value{};
#endif
}

/* `revision` without the trailing "+" of a modified checkout. */
std::string_view Commit(std::string_view revision) {
  return revision.ends_with('+') ? revision.substr(0, revision.size() - 1) : revision;
}

} // namespace

std::string ResolvedLabPath(std::string const& stem) {
  return stem + (NamesADirectory(stem) ? "" : ".") + "resolved.superdex_lab";
}

std::string RunFilePath(std::string const& stem) {
  return stem + (NamesADirectory(stem) ? "" : ".") + "run.json";
}

void WriteRunConfig(
    std::string const& stem,
    LabConfig const& config,
    std::string const& provenance,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  picojson::value run;
  std::string const text = provenance.empty() ? std::string{"{}"} : provenance;
  std::string problem;
  picojson::parse(run, text.begin(), text.end(), &problem);
  MOCHI_ERROR_IF(
      !problem.empty() || !run.is<picojson::object>(),
      error,
      "WriteRunConfig: the provenance is not a JSON object");
  MOCHI_ERROR_RETURN(error);
  picojson::object& fields = run.get<picojson::object>();
  fields["format"] = picojson::value{kRunFormat};
  fields["lab"] = config.source.empty() ? picojson::value{} : picojson::value{config.source};
  picojson::object files;
  files["scene"] = config.botScene.empty() ? picojson::value{} : HashedFile(config.botScene, error);
  if (!config.task.empty()) {
    files["task"] = HashedFile(config.task, error);
  } else {
    files["task"] = picojson::value{};
    std::string specJson;
    std::string specErr;
    if (!DumpCanonicalEpisodeSpec(config, specJson, specErr)) {
      MOCHI_LOG_ERROR("WriteRunConfig: failed to build canonical episodeSpec: %s", specErr.c_str());
      MOCHI_ERROR_SET(error, "failed to build canonical episodeSpec");
      return;
    }
    XXH64_hash_t const h = XXH3_64bits(specJson.data(), specJson.size());
    std::array<char, 17> buf{};
    std::snprintf(buf.data(), buf.size(), "%016" PRIx64, h);
    picojson::object ep;
    ep["xxh3_64"] = picojson::value{std::string{buf.data()}};
    files["episodeSpec"] = picojson::value{ep};
  }
  MOCHI_ERROR_RETURN(error);
  fields["files"] = picojson::value{files};
  PhysicsProfileSettings const physics = ResolvePhysicsProfile(config);
  picojson::object const sources{
      {"penaltySmoothingHalfDistance",
       picojson::value{config.penaltySmoothingHalfDistance ? "lab" : "basePhysicsProfile"}},
      {"penaltyThresholdDefault",
       picojson::value{config.penaltyThresholdDefault ? "lab" : "basePhysicsProfile"}},
      {"newtonRelStepTol",
       picojson::value{
           config.newtonRelStepTol        ? "lab"
               : physics.newtonRelStepTol ? "physicsProfile"
                                          : "basePhysicsProfile"}}};
  fields["physicsDefaults"] = picojson::value{picojson::object{
      {"basePhysicsProfile", picojson::value{config.basePhysicsProfile}},
      {"sources", picojson::value{sources}},
      {"penaltySmoothingHalfDistance",
       picojson::value{static_cast<double>(physics.contact.penaltySmoothingHalfDistance)}},
      {"penaltyThresholdDefault",
       picojson::value{static_cast<double>(physics.contact.penaltyThresholdDefault)}},
      {"newtonRelStepTol",
       picojson::value{
           static_cast<double>(physics.newtonRelStepTol.value_or(physics.baseRelStepTol))}}}};
  picojson::value statusVal;
  std::string const statusJson = FormatVerificationJson(
      EvaluateLabVerification(config), config.source, /*includeValues=*/true);
  std::string statusErr;
  picojson::parse(statusVal, statusJson.begin(), statusJson.end(), &statusErr);
  if (statusErr.empty()) {
    fields["valueStatus"] = statusVal;
  }
  WriteWhole(ResolvedLabPath(stem), DumpLabConfig(config), error);
  WriteWhole(RunFilePath(stem), run.serialize(true), error);
}

std::string RunProvenance(
    RunFields const& fields,
    LabConfig const& config,
    bool training,
    mochi::Error& error) {
  picojson::array argv;
  for (std::string const& arg : fields.argv) {
    argv.emplace_back(arg);
  }
  picojson::value globals;
  std::string const globalsText = StartGlobals(config, training);
  std::string ignored;
  picojson::parse(globals, globalsText.begin(), globalsText.end(), &ignored);
  auto const nullable = [](std::string const& text) {
    return text.empty() ? picojson::value{} : picojson::value{text};
  };
  picojson::object run;
  run["program"] = picojson::value{fields.program};
  run["argv"] = picojson::value{argv};
  run["variant"] = picojson::value{fields.variant};
  run["policy"] = nullable(fields.policy);
  run["first"] = picojson::value{fields.first};
  run["episodes"] = picojson::value{fields.episodes};
  run["revision"] = nullable(fields.revision);
  if (fields.binary.empty()) {
    run["binary"] = ThisExecutableHashed();
  } else {
    mochi::Error unread;
    picojson::value const hashed = HashedFile(fields.binary, unread);
    run["binary"] = unread.IsOK() ? hashed : picojson::value{};
  }
  std::string const policyRevision =
      fields.policy.empty() ? std::string{} : PolicyRunRevision(fields.policy);
  run["policyRevision"] = nullable(policyRevision);
  if (std::string const mismatch = RevisionMismatch(fields.revision, policyRevision);
      !mismatch.empty()) {
    MOCHI_LOG_WARNING("%s: %s", fields.program.c_str(), mismatch.c_str());
  }
  run["seed"] = picojson::value{static_cast<int64_t>(config.seed)};
  run["globals"] = globals;
  run["globalsFrom"] = picojson::value{fields.globalsFrom};
  run["drValues"] =
      fields.drValues.empty() ? picojson::value{} : HashedFile(fields.drValues, error);
  return picojson::value{run}.serialize();
}

std::string PolicyRunRevision(std::string const& policy) {
  std::filesystem::path const runFile =
      std::filesystem::path{policy}.parent_path() / "params" / "run.json";
  std::ifstream in{runFile, std::ios::binary};
  if (!in) {
    return {};
  }
  std::string const text{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
  picojson::value run;
  std::string problem;
  picojson::parse(run, text.begin(), text.end(), &problem);
  if (!problem.empty() || !run.is<picojson::object>()) {
    return {};
  }
  picojson::object const& fields = run.get<picojson::object>();
  auto const revision = fields.find("revision");
  return revision != fields.end() && revision->second.is<std::string>()
      ? revision->second.get<std::string>()
      : std::string{};
}

std::string RevisionMismatch(std::string_view revision, std::string_view policyRevision) {
  std::string_view const tool = Commit(revision);
  std::string_view const policy = Commit(policyRevision);
  if (tool.empty() || policy.empty() || tool.starts_with(policy) || policy.starts_with(tool)) {
    return {};
  }
  return "built at " + std::string{revision} + ", but its policy was trained at " +
      std::string{policyRevision} + "; a policy replayed by another build can take another path";
}

bool ApplyGlobals(std::string_view from, LabConfig& config) {
  if (from == kGlobalsDefault) {
    for (GlobalSpec& global : config.globals) {
      global.evalValue = global.defaultValue;
    }
    return true;
  }
  return from == kGlobalsEval;
}

std::string StartGlobals(LabConfig const& config, bool training) {
  picojson::object globals;
  for (GlobalSpec const& global : config.globals) {
    globals[global.name] =
        picojson::value{static_cast<double>(training ? global.defaultValue : *global.evalValue)};
  }
  return picojson::value{globals}.serialize();
}

std::string StepSeedWarning(bool seedGiven, double actionStd, bool actionRows) {
  if (!seedGiven || (actionStd > 0.0 && !actionRows)) {
    return {};
  }
  return "--seed seeds only step's action noise (--action-std, or --policy random), and this run "
         "adds none, so it changes nothing: the episode's draws come from --episode and the lab's "
         "seed (superdex_eval's --seed sets that one)";
}

} // namespace superdex::lab
