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

#include <superdex_robotics/utils/robot_urdf.h>
#include "urdf_utils.h"

#include <superdex/control/robot_urdf_stamp.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <utils/urdf_utils.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>

#include <picojson/picojson.h>
#include <tinyxml2.h>
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>

namespace superdex::robotics {
namespace {

namespace fs = std::filesystem;
namespace tx = tinyxml2;

constexpr std::string_view kRealRobotSuffix = "_real_robot";

std::string FormatXxh3Hex(XXH64_hash_t hash) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "xxh3_64:%016llx", static_cast<unsigned long long>(hash));
  return std::string(buf);
}

std::string HashBytesXxh3Hex(std::string_view bytes) {
  return FormatXxh3Hex(XXH3_64bits(bytes.data(), bytes.size()));
}

std::string NormalizeFileKey(fs::path const& path) {
  std::error_code ec;
  fs::path const canon = fs::weakly_canonical(path, ec);
  return (ec ? path.lexically_normal() : canon).generic_string();
}

/* Compute a portable repo-relative label by walking upward from @p sourcePath to the repository
 * root (a directory carrying `.sl`/`.hg`/`.git`/`.buckconfig`), falling back to the SuperDex
 * assets tree (`arvr/projects/superdex/assets/<rel>` under Buck RE sandboxes where no VCS root is
 * materialized), `.superdex_root`-relative, or filename so stamps never leak host paths and stay
 * identical across devserver, Linux RE, macOS RE, and Windows RE. */
std::string ComputePortableSourceLabel(std::string_view sourcePath) {
  std::error_code ec;
  fs::path const canonical = fs::weakly_canonical(fs::path(std::string(sourcePath)), ec);
  fs::path const target = ec ? fs::path(std::string(sourcePath)).lexically_normal() : canonical;

  for (fs::path cur = target.parent_path(); !cur.empty() && cur != cur.root_path();
       cur = cur.parent_path()) {
    bool const isRepoRoot = fs::exists(cur / ".sl", ec) || fs::exists(cur / ".hg", ec) ||
        fs::exists(cur / ".git", ec) ||
        (fs::is_regular_file(cur / ".buckconfig", ec) &&
         (fs::is_directory(cur / "arvr", ec) || fs::is_directory(cur / "fbcode", ec)));
    if (isRepoRoot) {
      fs::path const rel = fs::relative(target, cur, ec);
      if (!ec && !rel.empty()) {
        return rel.generic_string();
      }
      break;
    }
  }
  // Under Buck RE sandboxes (Linux/macOS/Windows RE), `//arvr/projects/superdex:assets` is
  // materialized without a VCS root above it. Detect the SuperDex assets root directory directly
  // (contains bots/ plus scenes/, tasks/, prefabs/, or real_robot/) so portable provenance labels
  // match checkout labels (`arvr/projects/superdex/assets/...`) byte-for-byte on every platform.
  for (fs::path cur = target.parent_path(); !cur.empty() && cur != cur.root_path();
       cur = cur.parent_path()) {
    bool const isSuperdexAssetsTree = fs::is_directory(cur / "bots", ec) &&
        (fs::is_directory(cur / "scenes", ec) || fs::is_directory(cur / "tasks", ec) ||
         fs::is_directory(cur / "prefabs", ec) || fs::is_directory(cur / "real_robot", ec));
    if (isSuperdexAssetsTree) {
      fs::path const rel = fs::relative(target, cur, ec);
      if (!ec && !rel.empty()) {
        return "arvr/projects/superdex/assets/" + rel.generic_string();
      }
      break;
    }
  }
  if (auto const rootDir = FindRootMarker(target)) {
    fs::path const rel = fs::relative(target, *rootDir, ec);
    if (!ec && !rel.empty()) {
      return rel.generic_string();
    }
  }
  return target.filename().generic_string();
}

std::string EnsureRealRobotName(std::string const& baseName, RobotUrdfExportOptions const& opts) {
  std::string name = !opts.robotName.empty() ? std::string(opts.robotName)
      : baseName.empty()                     ? std::string("robot")
                                             : baseName;
  if (opts.realRobotHeader && !std::string_view(name).ends_with(kRealRobotSuffix)) {
    name.append(kRealRobotSuffix);
  }
  return name;
}

std::string ResolveBotRefPath(std::string_view ref, std::string_view declaringFile) {
  if (ref.empty()) {
    return {};
  }
  if (!ref.starts_with("//") && !ref.starts_with("@")) {
    fs::path const direct{std::string(ref)};
    if (direct.is_absolute()) {
      return NormalizeFileKey(direct);
    }
    if (!declaringFile.empty()) {
      fs::path const rel = fs::path(std::string(declaringFile)).parent_path() / direct;
      if (fs::is_regular_file(rel)) {
        return NormalizeFileKey(rel);
      }
    }
  }
  Error err;
  fs::path const resolved = ResolveBotPath(ref, declaringFile, kBotPathMaxParentDepth, err);
  if (err.IsOK() && !resolved.empty()) {
    return NormalizeFileKey(resolved);
  }
  fs::path const p{std::string(ref)};
  if (!declaringFile.empty()) {
    return NormalizeFileKey(fs::path(std::string(declaringFile)).parent_path() / p);
  }
  return NormalizeFileKey(p);
}

/* Emit provenance parts directly from BotComposer's effective partLineage (honoring scoped
 * replacements and cache hits without a second replacement interpreter). Concrete standalone bots
 * with zero abstract/fitted declarations fall back to one golden part using @p fallbackPath /
 * @p fallbackHash. */
void AppendPartLineage(
    std::string const& botName,
    std::string const& fallbackPath,
    DynamicString const& fallbackHash,
    Span<BotPartLineage const> lineage,
    std::vector<RobotUrdfPartStamp>& outParts) {
  if (lineage.empty()) {
    if (!fallbackPath.empty() && !fallbackHash.empty()) {
      RobotUrdfPartStamp goldenPart;
      goldenPart.bot = DynamicString(botName);
      goldenPart.role = DynamicString("golden");
      goldenPart.file = DynamicString(ComputePortableSourceLabel(fallbackPath));
      goldenPart.hash = fallbackHash;
      outParts.push_back(std::move(goldenPart));
    }
    return;
  }
  for (BotPartLineage const& part : lineage) {
    if (part.file.empty() || part.hash.empty()) {
      continue;
    }
    RobotUrdfPartStamp stampPart;
    stampPart.bot = DynamicString(botName);
    stampPart.role = part.role;
    stampPart.file = DynamicString(ComputePortableSourceLabel(std::string(part.file)));
    stampPart.hash = part.hash;
    outParts.push_back(std::move(stampPart));
  }
}

void DeduplicateAndSortParts(std::vector<RobotUrdfPartStamp>& parts) {
  auto const keyOf = [](RobotUrdfPartStamp const& p) {
    return std::tuple<std::string_view, std::string_view, std::string_view, std::string_view>(
        p.bot, p.role, p.file, p.hash);
  };
  std::sort(parts.begin(), parts.end(), [&](auto const& a, auto const& b) {
    return keyOf(a) < keyOf(b);
  });
  parts.erase(
      std::unique(
          parts.begin(),
          parts.end(),
          [&](auto const& a, auto const& b) { return keyOf(a) == keyOf(b); }),
      parts.end());
}

/* Deterministic content hash of a scene and every file it references (sorted relative paths +
 * bytes). */
std::string HashSceneSource(std::string_view scenePath, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string effectivePath(scenePath);
  if (IsSceneArchivePath(scenePath) && fs::is_regular_file(effectivePath)) {
    DynamicString const extracted = ExtractBotSceneArchiveToCache(scenePath, error);
    MOCHI_ERROR_RETURN(error, {});
    DynamicString const target = GetExtractedBotSceneArchiveTarget(extracted, error);
    MOCHI_ERROR_RETURN(error, {});
    effectivePath = std::string(target);
  }
  auto const files = CollectBotSceneFiles(fs::path(effectivePath), error);
  MOCHI_ERROR_RETURN(error, {});
  std::error_code ec;
  fs::path const baseDir = fs::weakly_canonical(fs::path(effectivePath), ec).parent_path();

  std::vector<std::pair<std::string, fs::path>> sortedFiles;
  sortedFiles.reserve(files.size());
  for (fs::path const& f : files) {
    fs::path const rel = fs::relative(f, baseDir, ec);
    std::string key = (!ec && !rel.empty()) ? rel.generic_string() : f.filename().generic_string();
    sortedFiles.emplace_back(std::move(key), f);
  }
  std::sort(sortedFiles.begin(), sortedFiles.end(), [](auto const& a, auto const& b) {
    return a.first < b.first;
  });

  XXH3_state_t* state = XXH3_createState();
  MOCHI_DEFER(XXH3_freeState(state));
  XXH3_64bits_reset(state);
  for (auto const& [key, path] : sortedFiles) {
    XXH3_64bits_update(state, key.data(), key.size());
    char const sep = '\0';
    XXH3_64bits_update(state, &sep, 1);
    auto const data = mochi::ReadFileBytes(path, error);
    MOCHI_ERROR_RETURN(error, {});
    XXH3_64bits_update(state, data.data(), data.size());
  }
  return FormatXxh3Hex(XXH3_64bits_digest(state));
}

bool IsMovableJointType(ArticulatedJointType type) {
  return type == ArticulatedJointType::Revolute || type == ArticulatedJointType::Prismatic;
}

std::string StripIndexPrefixLocal(std::string_view name) {
  for (std::string_view const prefix : {std::string_view("link_"), std::string_view("joint_")}) {
    if (!name.starts_with(prefix)) {
      continue;
    }
    size_t i = prefix.size();
    while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) {
      ++i;
    }
    if (i > prefix.size() && i + 1 < name.size() && name[i] == '_') {
      return std::string(name.substr(i + 1));
    }
  }
  return std::string(name);
}

/* Apply post-export subtree prefix renames (e.g. `left_real_*` -> `l_*` below `left_real_mount`)
 * cleanly in the URDF XML DOM while keeping all link inertials and joint kinematics intact. */
std::string ApplySubtreePrefixRenames(
    std::string const& urdfXml,
    Span<RobotUrdfSubtreePrefixRename const> renames,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  if (renames.empty()) {
    return urdfXml;
  }
  tx::XMLDocument doc;
  tx::XMLError const parseRes = doc.Parse(urdfXml.data(), urdfXml.size());
  MOCHI_ERROR_IF(parseRes != tx::XML_SUCCESS, error, "Failed to parse exported URDF for renaming");
  MOCHI_ERROR_RETURN(error, {});
  tx::XMLElement* robot = doc.RootElement();
  MOCHI_ERROR_IF(robot == nullptr, error, "Exported URDF missing <robot> root");
  MOCHI_ERROR_RETURN(error, {});

  for (RobotUrdfSubtreePrefixRename const& rule : renames) {
    std::string const rootLink(rule.rootLink);
    std::string const oldPrefix(rule.oldPrefix);
    std::string const newPrefix(rule.newPrefix);
    std::unordered_map<std::string, std::vector<tx::XMLElement*>> childrenByParent;
    bool rootExists = false;
    for (tx::XMLElement* link = robot->FirstChildElement("link"); link != nullptr;
         link = link->NextSiblingElement("link")) {
      char const* const n = link->Attribute("name");
      if (n != nullptr && rootLink == n) {
        rootExists = true;
      }
    }
    MOCHI_ERROR_IF(
        !rootExists, error, "RobotUrdfSubtreePrefixRename: rootLink not found in exported URDF");
    MOCHI_ERROR_RETURN(error, {});

    for (tx::XMLElement* joint = robot->FirstChildElement("joint"); joint != nullptr;
         joint = joint->NextSiblingElement("joint")) {
      tx::XMLElement const* parentEl = joint->FirstChildElement("parent");
      if (parentEl != nullptr && parentEl->Attribute("link") != nullptr) {
        childrenByParent[parentEl->Attribute("link")].push_back(joint);
      }
    }

    std::set<std::string> subtreeLinks;
    std::set<tx::XMLElement*> subtreeJoints;
    std::vector<std::string> stack = {rootLink};
    while (!stack.empty()) {
      std::string cur = std::move(stack.back());
      stack.pop_back();
      if (!subtreeLinks.insert(cur).second) {
        continue;
      }
      if (auto const it = childrenByParent.find(cur); it != childrenByParent.end()) {
        for (tx::XMLElement* j : it->second) {
          subtreeJoints.insert(j);
          tx::XMLElement const* childEl = j->FirstChildElement("child");
          if (childEl != nullptr && childEl->Attribute("link") != nullptr) {
            stack.emplace_back(childEl->Attribute("link"));
          }
        }
      }
    }

    std::unordered_map<std::string, std::string> linkRenameMap;
    for (std::string const& ln : subtreeLinks) {
      if (std::string_view(ln).starts_with(oldPrefix)) {
        linkRenameMap[ln] = newPrefix + ln.substr(oldPrefix.size());
      }
    }

    for (tx::XMLElement* link = robot->FirstChildElement("link"); link != nullptr;
         link = link->NextSiblingElement("link")) {
      char const* const n = link->Attribute("name");
      if (n != nullptr) {
        if (auto const it = linkRenameMap.find(n); it != linkRenameMap.end()) {
          link->SetAttribute("name", it->second.c_str());
        }
      }
    }
    for (tx::XMLElement* joint = robot->FirstChildElement("joint"); joint != nullptr;
         joint = joint->NextSiblingElement("joint")) {
      tx::XMLElement const* childEl = joint->FirstChildElement("child");
      bool const isPlacementToRoot = childEl != nullptr && childEl->Attribute("link") != nullptr &&
          rootLink == childEl->Attribute("link");
      if (subtreeJoints.contains(joint) || isPlacementToRoot) {
        if (char const* const jn = joint->Attribute("name");
            jn != nullptr && std::string_view(jn).starts_with(oldPrefix)) {
          std::string const renamed = newPrefix + std::string(jn).substr(oldPrefix.size());
          joint->SetAttribute("name", renamed.c_str());
        }
      }
      for (char const* const tag : {"parent", "child"}) {
        if (tx::XMLElement* el = joint->FirstChildElement(tag);
            el != nullptr && el->Attribute("link") != nullptr) {
          if (auto const it = linkRenameMap.find(el->Attribute("link"));
              it != linkRenameMap.end()) {
            el->SetAttribute("link", it->second.c_str());
          }
        }
      }
    }
  }
  return PrintUrdf(doc);
}

void ValidateFinalUrdfGraph(std::string const& xmlText, std::string* detail, Error& error);

std::optional<double> LookupJointVelocityLimit(
    BotJointPrefab const& joint,
    std::string_view strippedName,
    SceneUrdfOptions const& sceneOptions) {
  for (auto const& ov : sceneOptions.jointVelocityLimits) {
    if (std::string_view(ov.joint) == strippedName ||
        std::string_view(ov.joint) == std::string_view(joint.name)) {
      return static_cast<double>(ov.velocity);
    }
  }
  if (joint.velocityLimit.has_value()) {
    return static_cast<double>(*joint.velocityLimit);
  }
  return std::nullopt;
}

void ValidateRobotUrdfLimits(
    BotPrefab const& bot,
    SceneUrdfOptions const& sceneOptions,
    std::string* detail,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const fail = [&](std::string const& msg, char const* literal) {
    MOCHI_LOG_ERROR("%s", msg.c_str());
    if (detail != nullptr) {
      *detail = msg;
    }
    error.SetFirstError(literal, __FILE__, __LINE__);
  };
  std::vector<std::string> missingVel;
  for (size_t i = 1; i < bot.joints.size(); ++i) {
    BotJointPrefab const& j = bot.joints[i];
    if (!IsMovableJointType(j.type)) {
      continue;
    }
    std::string const name =
        sceneOptions.stripIndexPrefixes ? StripIndexPrefixLocal(j.name) : std::string(j.name);
    double const effort = static_cast<double>(j.effortLimit);
    float const effortEmitted = static_cast<float>(effort);
    if (!std::isfinite(effort) || effort < 0.0 || !std::isfinite(effortEmitted) ||
        effortEmitted < 0.0f || (effort > 0.0 && effortEmitted == 0.0f)) {
      fail(
          "Robot URDF export refused: bot '" + std::string(bot.name) + "' joint '" + name +
              "' has invalid, overflowing, or underflowing effortLimit " + std::to_string(effort) +
              " (must be finite and >= 0 without losing actuation at emitted float32 width)",
          "Robot URDF export refused: joint has invalid effortLimit");
      return;
    }
    if (j.minLimit.has_value() != j.maxLimit.has_value()) {
      fail(
          "Robot URDF export refused: bot '" + std::string(bot.name) + "' joint '" + name +
              "' sets only one of minLimit/maxLimit (paired finite bounds required)",
          "Robot URDF export refused: joint sets only one position bound");
      return;
    }
    if (j.type == ArticulatedJointType::Prismatic &&
        (!j.minLimit.has_value() || !j.maxLimit.has_value())) {
      fail(
          "Robot URDF export refused: prismatic joint '" + name + "' on bot '" +
              std::string(bot.name) + "' is missing required position bounds",
          "Robot URDF export refused: prismatic joint missing position bounds");
      return;
    }
    double const ax = static_cast<double>(j.axis[0]);
    double const ay = static_cast<double>(j.axis[1]);
    double const az = static_cast<double>(j.axis[2]);
    double const axisNorm = std::sqrt(ax * ax + ay * ay + az * az);
    if (!std::isfinite(axisNorm) || axisNorm <= 1e-12) {
      fail(
          "Robot URDF export refused: bot '" + std::string(bot.name) + "' joint '" + name +
              "' has zero or non-finite axis",
          "Robot URDF export refused: joint has invalid axis");
      return;
    }
    if (j.minLimit.has_value() && j.maxLimit.has_value()) {
      double const nax = ax / axisNorm;
      double const nay = ay / axisNorm;
      double const naz = az / axisNorm;
      double const lo = static_cast<double>((*j.minLimit)[0]) * nax +
          static_cast<double>((*j.minLimit)[1]) * nay + static_cast<double>((*j.minLimit)[2]) * naz;
      double const hi = static_cast<double>((*j.maxLimit)[0]) * nax +
          static_cast<double>((*j.maxLimit)[1]) * nay + static_cast<double>((*j.maxLimit)[2]) * naz;
      float const loEmitted = static_cast<float>(lo);
      float const hiEmitted = static_cast<float>(hi);
      if (!std::isfinite(lo) || !std::isfinite(hi) || lo >= hi || !std::isfinite(loEmitted) ||
          !std::isfinite(hiEmitted) || loEmitted >= hiEmitted) {
        fail(
            "Robot URDF export refused: bot '" + std::string(bot.name) + "' joint '" + name +
                "' has invalid or collapsed position limits [" + std::to_string(lo) + ", " +
                std::to_string(hi) + "] (must be finite with lower < upper at emitted width)",
            "Robot URDF export refused: joint has invalid position bounds");
        return;
      }
    }
    std::optional<double> const vel = LookupJointVelocityLimit(j, name, sceneOptions);
    if (!vel.has_value()) {
      missingVel.push_back(name);
      continue;
    }
    float const velEmitted = static_cast<float>(*vel);
    if (!std::isfinite(*vel) || *vel <= 0.0 || !std::isfinite(velEmitted) || velEmitted <= 0.0f) {
      fail(
          "Robot URDF export refused: bot '" + std::string(bot.name) + "' joint '" + name +
              "' has non-positive, underflowing, or non-finite velocityLimit at emitted width",
          "Robot URDF export refused: joint has invalid velocityLimit");
      return;
    }
  }
  if (!missingVel.empty()) {
    std::string msg = "Robot URDF export refused: bot '" + std::string(bot.name) +
        "' has movable joint(s) missing velocityLimit: [";
    for (size_t i = 0; i < missingVel.size(); ++i) {
      if (i > 0) {
        msg += ", ";
      }
      msg += missingVel[i];
    }
    msg += "]";
    fail(msg, "Robot URDF export refused: movable joint(s) missing velocityLimit");
  }
}

std::string ExportSingleBotUrdfBody(
    BotPrefab const& bot,
    std::string const& robotName,
    RobotUrdfExportOptions const& options,
    std::string* detail,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  ValidateRobotUrdfLimits(bot, options.sceneOptions, detail, error);
  MOCHI_ERROR_RETURN(error, {});
  tx::XMLDocument doc;
  tx::XMLElement* robotXml = doc.NewElement("robot");
  robotXml->SetAttribute("name", robotName.c_str());
  doc.InsertEndChild(robotXml);

  // Single-bot exports have no scene slots (SceneUrdfOptions::instanceName defaults to "real" for
  // slot-prefixed scene bots), so keep link/joint names unprefixed while still honoring
  // stripIndexPrefixes and explicit linkAliases.
  auto const baseName = [&](std::string_view n) {
    return options.sceneOptions.stripIndexPrefixes ? StripIndexPrefixLocal(n) : std::string(n);
  };

  UrdfBotWriter writer;
  writer.canonicalFloat = true;
  writer.includeDynamics = false;
  writer.strictLimits = true;
  if (options.sceneOptions.stripIndexPrefixes) {
    writer.rename = baseName;
  }
  if (options.meshWriter) {
    writer.mesh = [&](BotLinkPrefab const& link, bool visual, Error& meshErr) {
      std::string const urdfLink =
          writer.rename ? writer.rename(link.name) : std::string(link.name);
      SceneUrdfMesh const m = options.meshWriter(link, urdfLink, visual, meshErr);
      return UrdfMeshReference{.filename = std::string(m.filename), .rgba = m.rgba};
    };
  }
  writer.velocity = [&](BotJointPrefab const& joint, Error& velErr) -> std::optional<double> {
    std::optional<double> const vel =
        LookupJointVelocityLimit(joint, baseName(joint.name), options.sceneOptions);
    if (!vel.has_value() || !std::isfinite(*vel) || *vel <= 0.0) {
      MOCHI_ERROR_SET(
          velErr, "Robot URDF export refused: joint has invalid or missing velocityLimit");
      return std::nullopt;
    }
    return *vel;
  };

  AppendBotToUrdf(robotXml, bot, writer, error);
  MOCHI_ERROR_RETURN(error, {});
  for (auto const& link : bot.links) {
    for (auto const& alias : options.sceneOptions.linkAliases) {
      if (baseName(link.name) == std::string_view(alias.link)) {
        std::string const aliasName(alias.alias);
        AppendUrdfLink(robotXml, aliasName);
        AppendUrdfFixedJoint(
            robotXml, aliasName + "_alias", baseName(link.name), aliasName, {}, true);
      }
    }
  }
  return PrintUrdf(doc);
}

std::string StripLeadingXmlDeclaration(std::string_view xml) {
  size_t pos = 0;
  while (pos < xml.size() &&
         (xml[pos] == ' ' || xml[pos] == '\t' || xml[pos] == '\r' || xml[pos] == '\n')) {
    ++pos;
  }
  if (xml.substr(pos).starts_with("<?xml")) {
    size_t const end = xml.find("?>", pos);
    if (end != std::string_view::npos) {
      pos = end + 2;
      while (pos < xml.size() && (xml[pos] == '\r' || xml[pos] == '\n')) {
        ++pos;
      }
    }
  }
  return std::string(xml.substr(pos));
}

struct ComputedProvenance {
  std::string sourceLabel;
  std::string sourceHash;
  std::string nameMapLabel;
  std::string nameMapHash;
  std::vector<RobotUrdfBotStamp> bots;
  std::vector<RobotUrdfPartStamp> parts;
  std::string urdfBody; // Only populated when exportBody is true.
};

ComputedProvenance ComputeSourceProvenance(
    std::string_view sourcePath,
    RobotUrdfExportOptions const& options,
    bool exportBody,
    std::string* detail,
    Error& error) {
  ComputedProvenance out;
  MOCHI_ERROR_RETURN(error, out);
  if (sourcePath.empty()) {
    MOCHI_ERROR_SET(error, "ExportRobotUrdf: sourcePath must not be empty");
    return out;
  }

  out.sourceLabel = options.sourceLabel.empty() ? ComputePortableSourceLabel(sourcePath)
                                                : std::string(options.sourceLabel);
  if (!options.nameMapPath.empty()) {
    out.nameMapLabel = ComputePortableSourceLabel(std::string_view(options.nameMapPath));
    auto const nmBytes = mochi::ReadFileBytes(fs::path(std::string(options.nameMapPath)), error);
    MOCHI_ERROR_RETURN(error, out);
    out.nameMapHash = HashBytesXxh3Hex(
        std::string_view(reinterpret_cast<char const*>(nmBytes.data()), nmBytes.size()));
  }
  FileBotLoader const loader;

  bool const isScene = IsBotScenePath(sourcePath) || IsSceneArchivePath(sourcePath);
  bool const isBot = IsBotPath(sourcePath) || IsBotArchivePath(sourcePath);
  if (!isScene && !isBot) {
    MOCHI_ERROR_SET(
        error,
        "ExportRobotUrdf: sourcePath must be a .superdex_bot/.superdex_bot_archive or "
        ".superdex_scene/.superdex_scene_archive");
    return out;
  }

  if (isBot) {
    std::string effectiveBotPath(sourcePath);
    if (IsBotArchivePath(sourcePath) && fs::is_regular_file(effectiveBotPath)) {
      DynamicString const extracted = ExtractBotArchiveToCache(sourcePath, error);
      MOCHI_ERROR_RETURN(error, out);
      DynamicString const target = GetExtractedBotArchiveTarget(extracted, error);
      MOCHI_ERROR_RETURN(error, out);
      effectiveBotPath = std::string(target);
    }
    ComposeBotResults composeRes;
    composeRes.collectPartLineage = true;
    BotPrefab const composed =
        ComposeBot(effectiveBotPath, loader, /*validate=*/true, &composeRes, error);
    if (!error.IsOK()) {
      if (detail != nullptr && !composeRes.errorMessage.empty()) {
        *detail = std::string(composeRes.errorMessage);
      }
      return out;
    }
    std::string spawnDetail;
    CheckSpawnable(composeRes, spawnDetail, error);
    if (!error.IsOK()) {
      if (detail != nullptr && !spawnDetail.empty()) {
        *detail = spawnDetail;
      }
      return out;
    }

    DynamicString const srcHash = HashBotFile(effectiveBotPath, error);
    MOCHI_ERROR_RETURN(error, out);
    DynamicString const physHash = ComputePhysicsBotHash(composed, error);
    MOCHI_ERROR_RETURN(error, out);

    out.sourceHash = std::string_view(srcHash).starts_with("xxh3_64:")
        ? std::string(srcHash)
        : ("xxh3_64:" + std::string(srcHash));
    RobotUrdfBotStamp bs;
    bs.name = composed.name.empty()
        ? DynamicString(fs::path(std::string(sourcePath)).stem().string())
        : composed.name;
    bs.physicsHash = physHash;
    AppendPartLineage(
        std::string(bs.name),
        effectiveBotPath,
        physHash,
        MakeConstSpan(composeRes.partLineage),
        out.parts);
    DeduplicateAndSortParts(out.parts);
    out.bots.push_back(std::move(bs));

    if (exportBody) {
      std::string const robotName = EnsureRealRobotName(std::string(out.bots[0].name), options);
      std::string xml = ExportSingleBotUrdfBody(composed, robotName, options, detail, error);
      MOCHI_ERROR_RETURN(error, out);
      xml = ApplySubtreePrefixRenames(xml, MakeConstSpan(options.subtreePrefixRenames), error);
      MOCHI_ERROR_RETURN(error, out);
      ValidateFinalUrdfGraph(xml, detail, error);
      MOCHI_ERROR_RETURN(error, out);
      out.urdfBody = StripLeadingXmlDeclaration(xml);
    }
    return out;
  }

  // Scene source (.superdex_scene or .superdex_scene_archive).
  std::string effectiveScenePath(sourcePath);
  if (IsSceneArchivePath(sourcePath) && fs::is_regular_file(effectiveScenePath)) {
    DynamicString const extracted = ExtractBotSceneArchiveToCache(sourcePath, error);
    MOCHI_ERROR_RETURN(error, out);
    DynamicString const target = GetExtractedBotSceneArchiveTarget(extracted, error);
    MOCHI_ERROR_RETURN(error, out);
    effectiveScenePath = std::string(target);
  }

  BotSceneComposeResults sceneRes;
  BotScenePrefab const scenePrefab = ComposeBotScenePrefab(effectiveScenePath, &sceneRes, error);
  MOCHI_ERROR_RETURN(error, out);
  std::string sceneSpawnDetail;
  CheckSpawnable(sceneRes, sceneSpawnDetail, error);
  if (!error.IsOK()) {
    if (detail != nullptr && !sceneSpawnDetail.empty()) {
      *detail = sceneSpawnDetail;
    }
    return out;
  }

  for (BotEntry const& entry : scenePrefab.bots) {
    ComposeBotResults botRes;
    botRes.collectPartLineage = true;
    BotPrefab const composed =
        ComposeBotEntry(entry, effectiveScenePath, loader, /*validate=*/true, &botRes, error);
    if (!error.IsOK()) {
      if (detail != nullptr && !botRes.errorMessage.empty()) {
        *detail = "Bot '" + std::string(entry.name) + "': " + std::string(botRes.errorMessage);
      }
      return out;
    }
    std::string botDetail;
    CheckSpawnable(botRes, botDetail, error);
    if (!error.IsOK()) {
      if (detail != nullptr) {
        *detail = "Bot '" + std::string(entry.name) + "' cannot be exported: " +
            (botDetail.empty() ? std::string(error.GetDescription()) : botDetail);
      }
      return out;
    }
    ValidateRobotUrdfLimits(composed, options.sceneOptions, detail, error);
    MOCHI_ERROR_RETURN(error, out);
    DynamicString const physHash = ComputePhysicsBotHash(composed, error);
    MOCHI_ERROR_RETURN(error, out);
    std::string const bname =
        entry.name.empty() ? std::string(composed.name) : std::string(entry.name);
    RobotUrdfBotStamp bs;
    bs.name = DynamicString(bname);
    bs.physicsHash = physHash;
    out.bots.push_back(std::move(bs));

    std::string const entryBotPath =
        ResolveBotRefPath(std::string_view(entry.path), effectiveScenePath);
    AppendPartLineage(bname, entryBotPath, physHash, MakeConstSpan(botRes.partLineage), out.parts);
  }
  DeduplicateAndSortParts(out.parts);

  out.sourceHash = HashSceneSource(sourcePath, error);
  MOCHI_ERROR_RETURN(error, out);

  if (exportBody) {
    SceneUrdfOptions sceneOpts = options.sceneOptions;
    sceneOpts.requireVelocityLimits = true;
    sceneOpts.includeDynamics = false;
    std::string const defaultName = scenePrefab.metadata.name.empty()
        ? fs::path(effectiveScenePath).stem().string()
        : std::string(scenePrefab.metadata.name);
    sceneOpts.robotName = DynamicString(EnsureRealRobotName(defaultName, options));
    std::string const rootPath =
        GetBotSceneBaseRoot(effectiveScenePath, std::string_view(scenePrefab.scene.baseScene));
    DynamicString const xml = SaveBotSceneToUrdfStringCanonicalFloat(
        scenePrefab, rootPath, sceneOpts, options.meshWriter, error, effectiveScenePath);
    MOCHI_ERROR_RETURN(error, out);
    std::string renamedXml = ApplySubtreePrefixRenames(
        std::string(xml), MakeConstSpan(options.subtreePrefixRenames), error);
    MOCHI_ERROR_RETURN(error, out);
    ValidateFinalUrdfGraph(renamedXml, detail, error);
    MOCHI_ERROR_RETURN(error, out);
    out.urdfBody = StripLeadingXmlDeclaration(renamedXml);
  }
  return out;
}

/* Validate the final emitted URDF graph after all link aliases and subtree prefix renames: every
 * <link> and <joint> must have a unique non-empty name and every <parent>/<child> must reference a
 * declared link. */
void ValidateFinalUrdfGraph(std::string const& xmlText, std::string* detail, Error& error) {
  MOCHI_ERROR_RETURN(error);
  tx::XMLDocument doc;
  if (doc.Parse(xmlText.c_str(), xmlText.size()) != tx::XML_SUCCESS) {
    MOCHI_ERROR_SET(error, "Robot URDF export produced malformed XML");
    return;
  }
  tx::XMLElement const* robot = doc.RootElement();
  if (robot == nullptr || std::string_view(robot->Name()) != "robot") {
    MOCHI_ERROR_SET(error, "Robot URDF export missing <robot> root element");
    return;
  }
  std::set<std::string> linkNames;
  for (tx::XMLElement const* lk = robot->FirstChildElement("link"); lk != nullptr;
       lk = lk->NextSiblingElement("link")) {
    char const* n = lk->Attribute("name");
    if (n == nullptr || *n == '\0') {
      MOCHI_ERROR_SET(error, "Robot URDF export emitted <link> without name");
      return;
    }
    if (!linkNames.emplace(n).second) {
      std::string const msg = std::string("Robot URDF export refused: duplicate <link name=\"") +
          n + "\"> after applying linkAliases / subtreePrefixRenames";
      MOCHI_LOG_ERROR("%s", msg.c_str());
      if (detail != nullptr) {
        *detail = msg;
      }
      MOCHI_ERROR_SET(error, "Robot URDF export produced duplicate link name");
      return;
    }
  }
  std::set<std::string> jointNames;
  for (tx::XMLElement const* jt = robot->FirstChildElement("joint"); jt != nullptr;
       jt = jt->NextSiblingElement("joint")) {
    char const* n = jt->Attribute("name");
    if (n == nullptr || *n == '\0') {
      MOCHI_ERROR_SET(error, "Robot URDF export emitted <joint> without name");
      return;
    }
    if (!jointNames.emplace(n).second) {
      std::string const msg = std::string("Robot URDF export refused: duplicate <joint name=\"") +
          n + "\"> after applying linkAliases / subtreePrefixRenames";
      MOCHI_LOG_ERROR("%s", msg.c_str());
      if (detail != nullptr) {
        *detail = msg;
      }
      MOCHI_ERROR_SET(error, "Robot URDF export produced duplicate joint name");
      return;
    }
    tx::XMLElement const* parentEl = jt->FirstChildElement("parent");
    tx::XMLElement const* childEl = jt->FirstChildElement("child");
    char const* pLink = parentEl != nullptr ? parentEl->Attribute("link") : nullptr;
    char const* cLink = childEl != nullptr ? childEl->Attribute("link") : nullptr;
    if (pLink == nullptr || !linkNames.contains(pLink) || cLink == nullptr ||
        !linkNames.contains(cLink)) {
      std::string const msg = std::string("Robot URDF export refused: joint '") + n +
          "' references unknown parent/child link after renames";
      MOCHI_LOG_ERROR("%s", msg.c_str());
      if (detail != nullptr) {
        *detail = msg;
      }
      MOCHI_ERROR_SET(error, "Robot URDF export produced dangling joint link reference");
      return;
    }
  }
}

bool ValidateXmlCommentText(std::string_view text, Error& error, DynamicString* detail) {
  if (text.find("--") != std::string_view::npos || (!text.empty() && text.back() == '-')) {
    std::string const msg =
        "ExportRobotUrdf refused: provenance XML comment must not contain '--' or end with '-' "
        "(invalid XML 1.0 comment; use a zero-flag Buck target for regenerateCommand)";
    MOCHI_LOG_ERROR("%s", msg.c_str());
    if (detail != nullptr) {
      *detail = DynamicString(msg);
    }
    MOCHI_ERROR_SET(error, "Provenance XML comment contains forbidden '--'");
    return false;
  }
  return true;
}

} // namespace

void LoadRobotUrdfNameMapFile(
    std::string_view nameMapPath,
    RobotUrdfExportOptions& options,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::string const text = mochi::ReadFileString(fs::path(std::string(nameMapPath)), error);
  MOCHI_ERROR_RETURN(error);
  picojson::value root;
  std::string parseErr;
  picojson::parse(root, text.begin(), text.end(), &parseErr);
  MOCHI_ERROR_IF(!parseErr.empty() || !root.is<picojson::object>(), error, "Invalid name-map JSON");
  MOCHI_ERROR_RETURN(error);
  auto const& obj = root.get<picojson::object>();

  if (auto const it = obj.find("robotName"); it != obj.end() && it->second.is<std::string>()) {
    options.robotName = DynamicString(it->second.get<std::string>());
  }
  if (auto const it = obj.find("instanceName"); it != obj.end() && it->second.is<std::string>()) {
    options.sceneOptions.instanceName = DynamicString(it->second.get<std::string>());
  }
  if (auto const it = obj.find("stripIndexPrefixes"); it != obj.end() && it->second.is<bool>()) {
    options.sceneOptions.stripIndexPrefixes = it->second.get<bool>();
  }
  if (auto const it = obj.find("linkAliases");
      it != obj.end() && it->second.is<picojson::array>()) {
    options.sceneOptions.linkAliases.clear();
    for (picojson::value const& item : it->second.get<picojson::array>()) {
      MOCHI_ERROR_IF(
          !item.is<picojson::object>(), error, "name-map linkAliases entries must be objects");
      MOCHI_ERROR_RETURN(error);
      auto const& lo = item.get<picojson::object>();
      MOCHI_ERROR_IF(
          !lo.contains("link") || !lo.at("link").is<std::string>() || !lo.contains("alias") ||
              !lo.at("alias").is<std::string>(),
          error,
          "name-map linkAliases entry requires string 'link' and 'alias'");
      MOCHI_ERROR_RETURN(error);
      options.sceneOptions.linkAliases.push_back(
          SceneUrdfLinkAlias{
              .link = DynamicString(lo.at("link").get<std::string>()),
              .alias = DynamicString(lo.at("alias").get<std::string>())});
    }
  }
  if (auto const it = obj.find("subtreePrefixRenames");
      it != obj.end() && it->second.is<picojson::array>()) {
    options.subtreePrefixRenames.clear();
    for (picojson::value const& item : it->second.get<picojson::array>()) {
      MOCHI_ERROR_IF(
          !item.is<picojson::object>(),
          error,
          "name-map subtreePrefixRenames entries must be objects");
      MOCHI_ERROR_RETURN(error);
      auto const& ro = item.get<picojson::object>();
      MOCHI_ERROR_IF(
          !ro.contains("rootLink") || !ro.at("rootLink").is<std::string>() ||
              !ro.contains("oldPrefix") || !ro.at("oldPrefix").is<std::string>() ||
              !ro.contains("newPrefix") || !ro.at("newPrefix").is<std::string>(),
          error,
          "name-map subtreePrefixRenames entry requires string rootLink, oldPrefix, newPrefix");
      MOCHI_ERROR_RETURN(error);
      options.subtreePrefixRenames.push_back(
          RobotUrdfSubtreePrefixRename{
              .rootLink = DynamicString(ro.at("rootLink").get<std::string>()),
              .oldPrefix = DynamicString(ro.at("oldPrefix").get<std::string>()),
              .newPrefix = DynamicString(ro.at("newPrefix").get<std::string>())});
    }
  }
  options.nameMapPath = DynamicString(nameMapPath);
}

bool ParseRobotUrdfStamp(
    std::string_view urdfXml,
    RobotUrdfStamp& outStamp,
    std::string_view* outBodyAfterStamp,
    Error& error) {
  outStamp = RobotUrdfStamp{};
  MOCHI_ERROR_RETURN(error, false);
  superdex::control::RobotUrdfStamp parsed;
  std::string errStr;
  if (!superdex::control::ParseRobotUrdfStamp(urdfXml, parsed, outBodyAfterStamp, errStr)) {
    MOCHI_LOG_ERROR("ParseRobotUrdfStamp: %s", errStr.c_str());
    MOCHI_ERROR_SET(error, "Invalid or missing superdex-robot-urdf/1 provenance stamp");
    return false;
  }
  outStamp.headerLine = DynamicString(parsed.headerLine);
  outStamp.regenerateCommand = DynamicString(parsed.regenerateCommand);
  outStamp.source = DynamicString(parsed.source);
  outStamp.sourceHash = DynamicString(parsed.sourceHash);
  outStamp.nameMap = DynamicString(parsed.nameMap);
  outStamp.nameMapHash = DynamicString(parsed.nameMapHash);
  outStamp.bodyHash = DynamicString(parsed.bodyHash);
  for (auto const& b : parsed.bots) {
    outStamp.bots.push_back(
        RobotUrdfBotStamp{
            .name = DynamicString(b.name), .physicsHash = DynamicString(b.physicsHash)});
  }
  for (auto const& p : parsed.parts) {
    outStamp.parts.push_back(
        RobotUrdfPartStamp{
            .bot = DynamicString(p.bot),
            .role = DynamicString(p.role),
            .file = DynamicString(p.file),
            .hash = DynamicString(p.hash)});
  }
  return true;
}

DynamicString ExportRobotUrdfString(
    std::string_view sourcePath,
    RobotUrdfExportOptions const& options,
    Error& error,
    DynamicString* detail) {
  MOCHI_ERROR_RETURN(error, {});
  std::string detailStr;
  ComputedProvenance const prov = ComputeSourceProvenance(
      sourcePath, options, /*exportBody=*/true, detail != nullptr ? &detailStr : nullptr, error);
  if (detail != nullptr && !detailStr.empty()) {
    *detail = DynamicString(detailStr);
  }
  MOCHI_ERROR_RETURN(error, {});

  std::string const bodyHash = superdex::control::ComputeRobotUrdfBodyHash(prov.urdfBody);
  std::ostringstream commentStream;
  commentStream << " " << superdex::control::kRobotUrdfStampPrefix;
  if (options.realRobotHeader) {
    commentStream
        << " REAL ROBOT: generated from golden + fitted SuperDex assets for the physical station. "
           "Do not edit.";
    if (!options.regenerateCommand.empty()) {
      commentStream << " " << superdex::control::kRobotUrdfRegenerateMarker
                    << options.regenerateCommand.c_str();
    }
  }
  commentStream << "\n";
  commentStream << "source: " << prov.sourceLabel << "\n";
  commentStream << "source_hash: " << prov.sourceHash << "\n";
  if (!prov.nameMapLabel.empty()) {
    commentStream << "name_map: " << prov.nameMapLabel << "\n";
    commentStream << "name_map_hash: " << prov.nameMapHash << "\n";
  }
  auto const hasWhitespace = [](std::string_view s) {
    return s.find_first_of(" \t\r\n") != std::string_view::npos;
  };
  auto const checkStampToken = [&](std::string_view fieldName, std::string_view tok) -> bool {
    if (tok.empty() || hasWhitespace(tok)) {
      std::string const msg = "ExportRobotUrdf refused: provenance stamp field '" +
          std::string(fieldName) + "' value '" + std::string(tok) +
          "' is empty or contains whitespace (cannot round-trip tokenized stamp)";
      MOCHI_LOG_ERROR("%s", msg.c_str());
      if (detail != nullptr) {
        *detail = DynamicString(msg);
      }
      MOCHI_ERROR_SET(error, "ExportRobotUrdf provenance stamp token contains whitespace");
      return false;
    }
    return true;
  };
  if (!checkStampToken("source_hash", prov.sourceHash)) {
    return {};
  }
  if (!prov.nameMapLabel.empty() && !checkStampToken("name_map_hash", prov.nameMapHash)) {
    return {};
  }
  for (RobotUrdfBotStamp const& bot : prov.bots) {
    if (!checkStampToken("bot", std::string_view(bot.name.c_str(), bot.name.size())) ||
        !checkStampToken(
            "bot.physics_hash",
            std::string_view(bot.physicsHash.c_str(), bot.physicsHash.size()))) {
      return {};
    }
    commentStream << "bot: " << bot.name.c_str() << " physics_hash: " << bot.physicsHash.c_str()
                  << "\n";
  }
  for (RobotUrdfPartStamp const& part : prov.parts) {
    if (!checkStampToken("part.bot", std::string_view(part.bot.c_str(), part.bot.size())) ||
        !checkStampToken("part.role", std::string_view(part.role.c_str(), part.role.size())) ||
        !checkStampToken("part.file", std::string_view(part.file.c_str(), part.file.size())) ||
        !checkStampToken("part.hash", std::string_view(part.hash.c_str(), part.hash.size()))) {
      return {};
    }
    char const* const hashKey =
        std::string_view(part.role) == "fitted" ? "fit_base_hash" : "physics_hash";
    commentStream << "part: " << part.bot.c_str() << " role: " << part.role.c_str()
                  << " file: " << part.file.c_str() << " " << hashKey << ": " << part.hash.c_str()
                  << "\n";
  }
  commentStream << "body_hash: " << bodyHash << "\n";
  std::string const commentBody = commentStream.str();
  if (!ValidateXmlCommentText(commentBody, error, detail)) {
    return {};
  }

  std::ostringstream os;
  os << "<?xml version=\"1.0\"?>\n";
  os << "<!--" << commentBody << "-->\n";
  os << prov.urdfBody;
  std::string const full = os.str();

  // Verify the complete stamped document parses cleanly as XML AND its provenance stamp
  // round-trips cleanly (catching embedded whitespace/newlines or unreadable stamp tokens).
  tx::XMLDocument checkDoc;
  if (checkDoc.Parse(full.data(), full.size()) != tx::XML_SUCCESS) {
    MOCHI_ERROR_SET(error, "ExportRobotUrdf produced invalid XML");
    return {};
  }
  {
    RobotUrdfStamp roundTripStamp;
    std::string_view roundTripBody;
    Error stampErr;
    if (!ParseRobotUrdfStamp(full, roundTripStamp, &roundTripBody, stampErr)) {
      if (detail != nullptr) {
        *detail = DynamicString(
            std::string("ExportRobotUrdf refused: provenance stamp failed round-trip parse: ") +
            stampErr.GetDescription());
      }
      MOCHI_ERROR_SET(error, "ExportRobotUrdf produced unparseable provenance stamp");
      return {};
    }
    bool exactMatch = roundTripStamp.bots.size() == prov.bots.size() &&
        roundTripStamp.parts.size() == prov.parts.size();
    for (size_t i = 0; exactMatch && i < prov.bots.size(); ++i) {
      exactMatch = roundTripStamp.bots[i].name == prov.bots[i].name &&
          roundTripStamp.bots[i].physicsHash == prov.bots[i].physicsHash;
    }
    for (size_t i = 0; exactMatch && i < prov.parts.size(); ++i) {
      exactMatch = roundTripStamp.parts[i].bot == prov.parts[i].bot &&
          roundTripStamp.parts[i].role == prov.parts[i].role &&
          roundTripStamp.parts[i].file == prov.parts[i].file &&
          roundTripStamp.parts[i].hash == prov.parts[i].hash;
    }
    if (!exactMatch) {
      if (detail != nullptr) {
        *detail = DynamicString(
            "ExportRobotUrdf refused: round-tripped provenance stamp identities/hashes diverged "
            "from intended export records");
      }
      MOCHI_ERROR_SET(error, "ExportRobotUrdf provenance stamp round-trip mismatch");
      return {};
    }
  }
  return DynamicString(full.c_str(), full.size());
}

void ExportRobotUrdfFile(
    std::string_view sourcePath,
    std::string_view outputPath,
    RobotUrdfExportOptions const& options,
    Error& error,
    DynamicString* detail) {
  MOCHI_ERROR_RETURN(error);
  DynamicString const xml = ExportRobotUrdfString(sourcePath, options, error, detail);
  MOCHI_ERROR_RETURN(error);
  fs::path const finalPath{std::string(outputPath)};
  fs::path const srcFs{std::string(sourcePath)};
  std::error_code ec;
  if (fs::weakly_canonical(finalPath, ec) == fs::weakly_canonical(srcFs, ec) ||
      (fs::exists(finalPath, ec) && fs::exists(srcFs, ec) &&
       fs::equivalent(finalPath, srcFs, ec))) {
    MOCHI_ERROR_SET(error, "ExportRobotUrdfFile: outputPath must not alias sourcePath");
    return;
  }
  if (finalPath.has_parent_path()) {
    fs::create_directories(finalPath.parent_path(), ec);
  }
  static std::atomic<uint64_t> s_urdfTmpCounter{0};
  fs::path const tmpPath = finalPath.string() + ".tmp." +
      std::to_string(static_cast<uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count())) +
      "." + std::to_string(s_urdfTmpCounter.fetch_add(1, std::memory_order_relaxed));
  mochi::WriteFile(tmpPath, std::string(xml), error);
  if (!error.IsOK()) {
    fs::remove(tmpPath, ec);
    return;
  }
  fs::rename(tmpPath, finalPath, ec);
  if (ec) {
    fs::remove(tmpPath, ec);
    MOCHI_ERROR_SET(error, "ExportRobotUrdfFile: failed to atomically replace output file");
  }
}

RobotUrdfCheckResult CheckRobotUrdfString(
    std::string_view urdfXml,
    std::string_view sourcePath,
    RobotUrdfExportOptions const& options) {
  RobotUrdfCheckResult result;
  std::string_view bodyAfterStamp;
  Error parseErr;
  if (!ParseRobotUrdfStamp(urdfXml, result.stamp, &bodyAfterStamp, parseErr)) {
    result.status = RobotUrdfCheckStatus::Error;
    result.message = DynamicString(parseErr.GetDescription());
    return result;
  }

  // 1) Check body_hash first to catch manual edits to the URDF body.
  std::string const actualBodyHash = superdex::control::ComputeRobotUrdfBodyHash(bodyAfterStamp);
  if (actualBodyHash != std::string_view(result.stamp.bodyHash)) {
    result.status = RobotUrdfCheckStatus::Edited;
    result.message = DynamicString(
        "EDITED: body_hash mismatch (stamped " + std::string(result.stamp.bodyHash) + ", actual " +
        actualBodyHash + ")");
    return result;
  }

  // 2) If sourcePath is omitted, body_hash verification alone suffices.
  if (sourcePath.empty()) {
    result.status = RobotUrdfCheckStatus::Ok;
    result.message = DynamicString("OK");
    return result;
  }

  // 3) Recompute provenance from sourcePath and verify source label, regenerate command (when
  //    supplied), source_hash, name_map_hash, every bot's physics_hash, every golden/fitted part
  //    hash, AND full regenerated bytes (catches exporter or option drift even when inputs match).
  RobotUrdfExportOptions effectiveOpts = options;
  std::string const expectedSourceLabel = effectiveOpts.sourceLabel.empty()
      ? ComputePortableSourceLabel(sourcePath)
      : std::string(effectiveOpts.sourceLabel);
  if (std::string_view(result.stamp.source) != expectedSourceLabel) {
    result.status = RobotUrdfCheckStatus::Stale;
    result.message = DynamicString(
        "STALE: stamped source label mismatch (stamped '" + std::string(result.stamp.source) +
        "', expected '" + expectedSourceLabel + "')");
    return result;
  }
  if (!effectiveOpts.regenerateCommand.empty() &&
      std::string_view(result.stamp.regenerateCommand) !=
          std::string_view(effectiveOpts.regenerateCommand)) {
    result.status = RobotUrdfCheckStatus::Stale;
    result.message = DynamicString(
        "STALE: stamped regenerate command mismatch (stamped '" +
        std::string(result.stamp.regenerateCommand) + "', expected '" +
        std::string(effectiveOpts.regenerateCommand) + "')");
    return result;
  }
  if (effectiveOpts.regenerateCommand.empty() && !result.stamp.regenerateCommand.empty()) {
    // Callers without an expected regenerateCommand still verify the header line reproduces
    // cleanly.
    effectiveOpts.regenerateCommand = result.stamp.regenerateCommand;
  }
  if (effectiveOpts.nameMapPath.empty() && !result.stamp.nameMap.empty()) {
    // Resolve portable name_map path relative to repo root if present.
    fs::path nmCandidate(std::string(result.stamp.nameMap));
    if (!fs::is_regular_file(nmCandidate)) {
      std::error_code ec;
      fs::path cur = fs::weakly_canonical(fs::path(std::string(sourcePath)), ec).parent_path();
      while (!cur.empty() && cur != cur.root_path()) {
        if (fs::is_regular_file(cur / nmCandidate)) {
          nmCandidate = cur / nmCandidate;
          break;
        }
        cur = cur.parent_path();
      }
    }
    if (fs::is_regular_file(nmCandidate)) {
      Error nmErr;
      LoadRobotUrdfNameMapFile(nmCandidate.generic_string(), effectiveOpts, nmErr);
      if (!nmErr.IsOK()) {
        result.status = RobotUrdfCheckStatus::Error;
        result.message = DynamicString(
            "ERROR: failed to load name_map '" + nmCandidate.generic_string() +
            "': " + std::string(nmErr.GetDescription()));
        return result;
      }
    }
  }

  Error provErr;
  ComputedProvenance const current =
      ComputeSourceProvenance(sourcePath, effectiveOpts, /*exportBody=*/false, nullptr, provErr);
  if (!provErr.IsOK()) {
    result.status = RobotUrdfCheckStatus::Error;
    result.message = DynamicString(
        "ERROR: failed to inspect source '" + std::string(sourcePath) +
        "': " + std::string(provErr.GetDescription()));
    return result;
  }

  std::map<std::string, std::string> stampedBots;
  for (RobotUrdfBotStamp const& b : result.stamp.bots) {
    stampedBots[std::string(b.name)] = std::string(b.physicsHash);
  }
  std::map<std::string, std::string> currentBots;
  for (RobotUrdfBotStamp const& b : current.bots) {
    currentBots[std::string(b.name)] = std::string(b.physicsHash);
  }

  std::vector<std::string> staleDetails;
  for (auto const& [name, curHash] : currentBots) {
    auto const it = stampedBots.find(name);
    if (it == stampedBots.end()) {
      result.staleBots.push_back(DynamicString(name));
      staleDetails.push_back(name + " (added in source)");
    } else if (it->second != curHash) {
      result.staleBots.push_back(DynamicString(name));
      staleDetails.push_back(name + " (physics_hash " + it->second + " -> " + curHash + ")");
    }
  }
  for (auto const& [name, _] : stampedBots) {
    if (!currentBots.contains(name)) {
      result.staleBots.push_back(DynamicString(name));
      staleDetails.push_back(name + " (removed from source)");
    }
  }

  // Compare every golden/fitted part hash line-by-line.
  using PartKey = std::tuple<std::string, std::string, std::string>;
  std::map<PartKey, std::string> stampedParts;
  for (RobotUrdfPartStamp const& p : result.stamp.parts) {
    stampedParts[{std::string(p.bot), std::string(p.role), std::string(p.file)}] =
        std::string(p.hash);
  }
  std::map<PartKey, std::string> currentParts;
  for (RobotUrdfPartStamp const& p : current.parts) {
    currentParts[{std::string(p.bot), std::string(p.role), std::string(p.file)}] =
        std::string(p.hash);
  }
  for (auto const& [k, curHash] : currentParts) {
    auto const it = stampedParts.find(k);
    if (it == stampedParts.end()) {
      staleDetails.push_back(
          std::get<0>(k) + ":" + std::get<1>(k) + ":" + std::get<2>(k) + " (added)");
    } else if (it->second != curHash) {
      staleDetails.push_back(
          std::get<0>(k) + ":" + std::get<1>(k) + ":" + std::get<2>(k) + " (" + it->second +
          " -> " + curHash + ")");
    }
  }
  for (auto const& [k, _] : stampedParts) {
    if (!currentParts.contains(k)) {
      staleDetails.push_back(
          std::get<0>(k) + ":" + std::get<1>(k) + ":" + std::get<2>(k) + " (removed)");
    }
  }

  bool const sourceHashChanged = current.sourceHash != std::string_view(result.stamp.sourceHash);
  bool const nameMapChanged = current.nameMapHash != std::string_view(result.stamp.nameMapHash);
  if (!staleDetails.empty() || sourceHashChanged || nameMapChanged) {
    result.status = RobotUrdfCheckStatus::Stale;
    std::string msg = "STALE:";
    if (!staleDetails.empty()) {
      msg += " changed bot/part(s): ";
      for (size_t i = 0; i < staleDetails.size(); ++i) {
        if (i > 0) {
          msg += ", ";
        }
        msg += staleDetails[i];
      }
    }
    if (sourceHashChanged) {
      if (!staleDetails.empty()) {
        msg += ";";
      }
      msg += " source_hash " + std::string(result.stamp.sourceHash) + " -> " + current.sourceHash;
    }
    if (nameMapChanged) {
      msg +=
          "; name_map_hash " + std::string(result.stamp.nameMapHash) + " -> " + current.nameMapHash;
    }
    result.message = DynamicString(msg);
    return result;
  }

  // 4) Full byte-for-byte regeneration check catches exporter or formatting drift even when all
  //    input hashes match.
  Error regenErr;
  DynamicString const regenerated = ExportRobotUrdfString(sourcePath, effectiveOpts, regenErr);
  if (!regenErr.IsOK()) {
    result.status = RobotUrdfCheckStatus::Error;
    result.message = DynamicString(
        "ERROR: failed to regenerate URDF during --check: " +
        std::string(regenErr.GetDescription()));
    return result;
  }
  if (std::string_view(regenerated) != urdfXml) {
    result.status = RobotUrdfCheckStatus::Stale;
    result.message = DynamicString(
        "STALE: regenerated URDF bytes differ from checked-in file (exporter or options changed)");
    return result;
  }

  result.status = RobotUrdfCheckStatus::Ok;
  result.message = DynamicString("OK");
  return result;
}

RobotUrdfCheckResult CheckRobotUrdfFile(
    std::string_view urdfPath,
    std::string_view sourcePath,
    RobotUrdfExportOptions const& options) {
  Error readErr;
  std::string const urdfXml = mochi::ReadFileString(fs::path(std::string(urdfPath)), readErr);
  if (!readErr.IsOK()) {
    RobotUrdfCheckResult res;
    res.status = RobotUrdfCheckStatus::Error;
    res.message = DynamicString(
        "ERROR: failed to read '" + std::string(urdfPath) +
        "': " + std::string(readErr.GetDescription()));
    return res;
  }
  return CheckRobotUrdfString(urdfXml, sourcePath, options);
}

} // namespace superdex::robotics
