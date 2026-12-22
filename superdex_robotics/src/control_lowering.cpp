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

#include <superdex_robotics/control_lowering.h>

#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/log.h>
#include <simple_reflection/simple_reflection_path.h>

#include <picojson/picojson.h>
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace superdex::robotics {
namespace {

using namespace mochi;

std::string ToStdString(DynamicString const& s) {
  return {s.c_str(), s.size()};
}

void UpdateXxh3LengthPrefixedFile(
    XXH3_state_t* state,
    DynamicString const& filePath,
    DynamicString const& linkName,
    char const* fieldLabel,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto writeLen = [state](uint64_t n) {
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) {
      le[i] = static_cast<uint8_t>((n >> (8 * i)) & 0xFFu);
    }
    XXH3_64bits_update(state, le, sizeof(le));
  };
  if (filePath.empty()) {
    writeLen(0);
    return;
  }
  std::filesystem::path const p(ToStdString(filePath));
  std::error_code ec;
  if (!std::filesystem::is_regular_file(p, ec)) {
    MOCHI_LOG_ERROR(
        "ComputeLinkSourceMeshHash: link '%s' %s file not found: '%s'",
        linkName.c_str(),
        fieldLabel,
        filePath.c_str());
    MOCHI_ERROR_SET(error, "ComputeLinkSourceMeshHash: source mesh file not found");
    return;
  }
  auto const bytes = mochi::ReadFileBytes(p, error);
  MOCHI_ERROR_RETURN(error);
  writeLen(static_cast<uint64_t>(bytes.size()));
  if (!bytes.empty()) {
    XXH3_64bits_update(state, bytes.data(), bytes.size());
  }
}

#ifndef SUPERDEX_ROBOTICS_WITHOUT_CONTROL

Eigen::Vector3d ToEigen3(Real3 const& v) {
  return {static_cast<double>(v[0]), static_cast<double>(v[1]), static_cast<double>(v[2])};
}

pinocchio::SE3 ToPinocchioSE3(TransformRT const& xf) {
  Real4 const q = xf.GetRotation().ToReal4();
  Eigen::Quaterniond const eq(
      static_cast<double>(q[3]),
      static_cast<double>(q[0]),
      static_cast<double>(q[1]),
      static_cast<double>(q[2]));
  return {eq.normalized().toRotationMatrix(), ToEigen3(xf.GetTranslation())};
}

Eigen::Matrix3d Real6ToInertiaMatrix(Real6 const& m) {
  Eigen::Matrix3d out;
  out << static_cast<double>(m[0]), static_cast<double>(m[1]), static_cast<double>(m[2]),
      static_cast<double>(m[1]), static_cast<double>(m[3]), static_cast<double>(m[4]),
      static_cast<double>(m[2]), static_cast<double>(m[4]), static_cast<double>(m[5]);
  return out;
}

std::string_view StripXxh3Prefix(std::string_view hash) {
  constexpr std::string_view kPrefix = "xxh3_64:";
  return hash.starts_with(kPrefix) ? hash.substr(kPrefix.size()) : hash;
}

int FindLinkByName(BotPrefab const& bot, std::string_view name) {
  for (int i = 0; i < isize(bot.links); ++i) {
    if (std::string_view(bot.links[i].name) == name) {
      return i;
    }
  }
  return kIndexNone;
}

bool Vec3Near(Real3 const& actual, Eigen::Vector3d const& expected, double tol) {
  return std::abs(static_cast<double>(actual[0]) - expected[0]) <= tol &&
      std::abs(static_cast<double>(actual[1]) - expected[1]) <= tol &&
      std::abs(static_cast<double>(actual[2]) - expected[2]) <= tol;
}

bool QuatNear(Quaternion const& actual, Eigen::Vector4d const& expected, double tol) {
  Real4 const q = actual.ToReal4();
  double const dot = static_cast<double>(q[0]) * expected[0] +
      static_cast<double>(q[1]) * expected[1] + static_cast<double>(q[2]) * expected[2] +
      static_cast<double>(q[3]) * expected[3];
  double const sign = dot < 0.0 ? -1.0 : 1.0;
  for (int i = 0; i < 4; ++i) {
    if (std::abs(static_cast<double>(q[i]) - sign * expected[i]) > tol) {
      return false;
    }
  }
  return true;
}

void VerifyAndRemapCollisionSource(
    BotPrefab const& composedBot,
    BotCollisionSource const& source,
    std::filesystem::path const& colPath,
    control::GoldenCollisionSet& colSet,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::string const colStr = colPath.generic_string();

  std::unordered_map<std::string, std::string> leafToComposed;
  leafToComposed.reserve(source.linkMap.size());
  for (BotRename const& r : source.linkMap) {
    leafToComposed.emplace(ToStdString(r.from), ToStdString(r.to));
  }
  std::unordered_set<std::string> removedLeafLinks;
  removedLeafLinks.reserve(source.removedLeafLinks.size());
  for (DynamicString const& removed : source.removedLeafLinks) {
    removedLeafLinks.insert(ToStdString(removed));
  }

  auto findComposedLinkIdx = [&](std::string const& leafName) -> int {
    auto const it = leafToComposed.find(leafName);
    if (it == leafToComposed.end()) {
      return kIndexNone;
    }
    return FindLinkByName(composedBot, it->second);
  };

  std::set<std::string> hashedLeafLinks;
  for (auto const& [leafName, recordedHash] : colSet.provenance.sourceMeshHash) {
    if (removedLeafLinks.contains(leafName)) {
      continue;
    }
    int const linkIdx = findComposedLinkIdx(leafName);
    if (linkIdx == kIndexNone) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': provenance.sourceMeshHash references unknown link '%s'",
          colStr.c_str(),
          leafName.c_str());
      MOCHI_ERROR_SET(error, "Golden collision provenance.sourceMeshHash references unknown link");
      return;
    }
    DynamicString const actualHash = ComputeLinkSourceMeshHash(composedBot.links[linkIdx], error);
    MOCHI_ERROR_RETURN(error);
    if (StripXxh3Prefix(recordedHash) != std::string_view(actualHash)) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': stale sourceMeshHash for link '%s' (expected '%s', actual "
          "'xxh3_64:%s'); re-run superdex_fit_controller_collision",
          colStr.c_str(),
          leafName.c_str(),
          recordedHash.c_str(),
          actualHash.c_str());
      MOCHI_ERROR_SET(error, "Golden collision sourceMeshHash mismatch (stale collision geometry)");
      return;
    }
    hashedLeafLinks.insert(leafName);
  }

  for (control::GoldenCollisionPrimitive const& body : colSet.bodies) {
    if (removedLeafLinks.contains(body.link)) {
      continue;
    }
    if (findComposedLinkIdx(body.link) == kIndexNone) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': body '%s' references unknown link '%s'",
          colStr.c_str(),
          body.name.c_str(),
          body.link.c_str());
      MOCHI_ERROR_SET(error, "Golden collision body references unknown link on BotPrefab");
      return;
    }
    if (!hashedLeafLinks.contains(body.link)) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': missing provenance.sourceMeshHash entry for body link '%s'",
          colStr.c_str(),
          body.link.c_str());
      MOCHI_ERROR_SET(
          error, "Golden collision is missing provenance.sourceMeshHash entry for a body link");
      return;
    }
  }

  for (auto const& [leafName, composedName] : leafToComposed) {
    int const linkIdx = FindLinkByName(composedBot, composedName);
    if (linkIdx != kIndexNone && !composedBot.links[linkIdx].shapeFile.empty() &&
        !hashedLeafLinks.contains(leafName)) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': missing provenance.sourceMeshHash entry for meshed link '%s'",
          colStr.c_str(),
          leafName.c_str());
      MOCHI_ERROR_SET(
          error, "Golden collision is missing provenance.sourceMeshHash entry for a meshed link");
      return;
    }
  }

  // Verify recorded link mesh transforms (and absence of unrecorded non-default transforms).
  constexpr double kLinkTransformTol = 1e-6;
  std::set<std::string> linksToCheck = hashedLeafLinks;
  for (auto const& [leafName, _] : colSet.provenance.linkTransforms) {
    if (removedLeafLinks.contains(leafName)) {
      continue;
    }
    if (findComposedLinkIdx(leafName) == kIndexNone) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': provenance.linkTransforms references unknown link '%s'",
          colStr.c_str(),
          leafName.c_str());
      MOCHI_ERROR_SET(error, "Golden collision provenance.linkTransforms references unknown link");
      return;
    }
    linksToCheck.insert(leafName);
  }

  for (std::string const& leafName : linksToCheck) {
    BotLinkPrefab const& link = composedBot.links[findComposedLinkIdx(leafName)];
    auto const it = colSet.provenance.linkTransforms.find(leafName);
    control::LinkTransformRecord const rec =
        it != colSet.provenance.linkTransforms.end() ? it->second : control::LinkTransformRecord{};
    bool const ok = Vec3Near(link.shapeScale, rec.shapeScale, kLinkTransformTol) &&
        Vec3Near(link.shapeTranslation, rec.shapeTranslation, kLinkTransformTol) &&
        QuatNear(link.shapeRotation, rec.shapeRotation, kLinkTransformTol) &&
        Vec3Near(link.renderModelScale, rec.renderModelScale, kLinkTransformTol) &&
        Vec3Near(link.renderModelTranslation, rec.renderModelTranslation, kLinkTransformTol) &&
        QuatNear(link.renderModelRotation, rec.renderModelRotation, kLinkTransformTol);
    if (!ok) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': link '%s' mesh transform disagrees with provenance.linkTransforms; "
          "re-run superdex_fit_controller_collision",
          colStr.c_str(),
          leafName.c_str());
      MOCHI_ERROR_SET(error, "Golden collision linkTransforms mismatch (stale collision geometry)");
      return;
    }
  }

  // Verify fixed-chain relative poses for mergedLinks and ownership for omittedLinks.
  for (auto const& [childLeaf, info] : colSet.mergedLinks) {
    if (removedLeafLinks.contains(childLeaf)) {
      if (!removedLeafLinks.contains(info.parent) &&
          findComposedLinkIdx(info.parent) != kIndexNone) {
        MOCHI_LOG_ERROR(
            "Golden collision '%s': merged child link '%s' was removed while parent link '%s' "
            "survives with baked child geometry; re-run superdex_fit_controller_collision",
            colStr.c_str(),
            childLeaf.c_str(),
            info.parent.c_str());
        MOCHI_ERROR_SET(
            error,
            "Golden collision merged child link removed while surviving parent holds baked "
            "geometry");
        return;
      }
      continue;
    }
    int const childIdx = findComposedLinkIdx(childLeaf);
    int const parentIdx = findComposedLinkIdx(info.parent);
    if (childIdx == kIndexNone || parentIdx == kIndexNone) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': mergedLinks '%s' -> '%s' references unknown link on BotPrefab",
          colStr.c_str(),
          childLeaf.c_str(),
          info.parent.c_str());
      MOCHI_ERROR_SET(error, "Golden collision mergedLinks references unknown link");
      return;
    }
    pinocchio::SE3 acc = pinocchio::SE3::Identity();
    int cur = childIdx;
    int hops = 0;
    while (cur != parentIdx && cur != kIndexNone && hops < isize(composedBot.links)) {
      if (cur < 0 || cur >= isize(composedBot.joints) ||
          composedBot.joints[cur].type != ArticulatedJointType::Hard) {
        MOCHI_LOG_ERROR(
            "Golden collision '%s': mergedLinks '%s' -> '%s' is not connected by a fixed (Hard) "
            "joint chain",
            colStr.c_str(),
            childLeaf.c_str(),
            info.parent.c_str());
        MOCHI_ERROR_SET(error, "Golden collision mergedLinks chain is not fixed (Hard)");
        return;
      }
      BotJointPrefab const& j = composedBot.joints[cur];
      BotLinkPrefab const& lk = composedBot.links[cur];
      pinocchio::SE3 const parentFromChild =
          ToPinocchioSE3(j.parentLinkFromJoint) * ToPinocchioSE3(lk.parentJointFromLink);
      acc = parentFromChild * acc;
      cur = composedBot.links[cur].parentLink;
      ++hops;
    }
    if (cur != parentIdx) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': mergedLinks '%s' does not descend from '%s'",
          colStr.c_str(),
          childLeaf.c_str(),
          info.parent.c_str());
      MOCHI_ERROR_SET(error, "Golden collision mergedLinks parent is not an ancestor");
      return;
    }
    constexpr double kMergedPoseTol = 1e-4;
    if ((acc.translation() - info.parentFromChild.translation()).norm() > kMergedPoseTol ||
        (acc.rotation() - info.parentFromChild.rotation()).norm() > kMergedPoseTol) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': mergedLinks '%s' -> '%s' fixed-chain pose disagrees with "
          "BotPrefab; re-run superdex_fit_controller_collision",
          colStr.c_str(),
          childLeaf.c_str(),
          info.parent.c_str());
      MOCHI_ERROR_SET(error, "Golden collision mergedLinks fixed-chain pose mismatch");
      return;
    }
  }
  for (auto const& [omittedLeaf, _] : colSet.omittedLinks) {
    if (removedLeafLinks.contains(omittedLeaf)) {
      continue;
    }
    if (findComposedLinkIdx(omittedLeaf) == kIndexNone) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': omittedLinks references unknown link '%s'",
          colStr.c_str(),
          omittedLeaf.c_str());
      MOCHI_ERROR_SET(error, "Golden collision omittedLinks references unknown link");
      return;
    }
  }

  // Prune removed links and remap surviving leaf link/body names to composed names.
  std::string const prefix = ToStdString(source.linkPrefix);
  auto remapRequired = [&](std::string const& leafName, char const* kind) -> std::string {
    auto const it = leafToComposed.find(leafName);
    if (it == leafToComposed.end()) {
      MOCHI_LOG_ERROR(
          "Golden collision '%s': unpruned %s references missing leaf link '%s'",
          colStr.c_str(),
          kind,
          leafName.c_str());
      MOCHI_ERROR_SET(error, "Golden collision references unmapped leaf link");
      return {};
    }
    return it->second;
  };
  std::erase_if(colSet.bodies, [&](control::GoldenCollisionPrimitive const& b) {
    return removedLeafLinks.contains(b.link);
  });
  for (control::GoldenCollisionPrimitive& b : colSet.bodies) {
    b.name = prefix + b.name;
    b.link = remapRequired(b.link, "body");
    MOCHI_ERROR_RETURN(error);
  }
  std::erase_if(colSet.selfExclusions, [&](std::array<std::string, 2> const& p) {
    return removedLeafLinks.contains(p[0]) || removedLeafLinks.contains(p[1]);
  });
  for (std::array<std::string, 2>& p : colSet.selfExclusions) {
    p[0] = remapRequired(p[0], "selfExclusions");
    MOCHI_ERROR_RETURN(error);
    p[1] = remapRequired(p[1], "selfExclusions");
    MOCHI_ERROR_RETURN(error);
  }
  for (auto& grp : colSet.selfExcludedGroups) {
    std::erase_if(grp, [&](std::string const& l) { return removedLeafLinks.contains(l); });
    for (std::string& l : grp) {
      l = remapRequired(l, "selfExcludedGroups");
      MOCHI_ERROR_RETURN(error);
    }
  }
  std::erase_if(colSet.selfExcludedGroups, [](auto const& grp) { return grp.size() < 2; });

  auto remapMap = [&](auto& targetMap, char const* fieldName) {
    std::decay_t<decltype(targetMap)> remapped;
    for (auto const& [k, v] : targetMap) {
      if (!removedLeafLinks.contains(k)) {
        std::string const mapped = remapRequired(k, fieldName);
        MOCHI_ERROR_RETURN(error);
        remapped[mapped] = v;
      }
    }
    targetMap = std::move(remapped);
  };
  remapMap(colSet.provenance.sourceMeshHash, "sourceMeshHash");
  MOCHI_ERROR_RETURN(error);
  remapMap(colSet.provenance.linkTransforms, "linkTransforms");
}

std::optional<control::GoldenCollisionSet> LoadAndVerifyCollisionSource(
    BotPrefab const& composedBot,
    BotCollisionSource const& source,
    Error& error) {
  MOCHI_ERROR_RETURN(error, std::nullopt);
  if (source.controllerCollision.empty()) {
    return std::nullopt;
  }
  std::string const refStr = ToStdString(source.controllerCollision);
  std::filesystem::path const refPath(refStr);
  bool const isOsAbs = !refStr.starts_with("//") && refPath.is_absolute();
  std::filesystem::path const colPath = isOsAbs
      ? refPath
      : ResolveBotPath(
            refStr,
            std::filesystem::path(ToStdString(source.botPath)),
            kBotPathMaxParentDepth,
            error);
  MOCHI_ERROR_RETURN(error, std::nullopt);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(colPath, ec)) {
    MOCHI_LOG_ERROR(
        "LoadGoldenCollisionForBot: controllerCollision file not found: '%s'",
        colPath.generic_string().c_str());
    MOCHI_ERROR_SET(error, "Golden controller collision file not found");
    return std::nullopt;
  }
  std::string const text = mochi::ReadFileString(colPath, error);
  MOCHI_ERROR_RETURN(error, std::nullopt);
  std::string parseErr;
  std::optional<control::GoldenCollisionSet> parsed =
      control::ParseGoldenCollisionJson(text, parseErr);
  if (!parsed.has_value()) {
    MOCHI_LOG_ERROR(
        "LoadGoldenCollisionForBot: failed to parse '%s': %s",
        colPath.generic_string().c_str(),
        parseErr.c_str());
    MOCHI_ERROR_SET(error, "Failed to parse *.golden_collision.json");
    return std::nullopt;
  }
  VerifyAndRemapCollisionSource(composedBot, source, colPath, *parsed, error);
  MOCHI_ERROR_RETURN(error, std::nullopt);
  return parsed;
}

#endif // SUPERDEX_ROBOTICS_WITHOUT_CONTROL

} // namespace

DynamicString ComputeLinkSourceMeshHash(BotLinkPrefab const& link, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  XXH3_state_t* const state = XXH3_createState();
  MOCHI_DEFER(XXH3_freeState(state));
  XXH3_64bits_reset(state);

  UpdateXxh3LengthPrefixedFile(state, link.shapeFile, link.name, "shapeFile", error);
  MOCHI_ERROR_RETURN(error, {});
  UpdateXxh3LengthPrefixedFile(state, link.renderModelFile, link.name, "renderModelFile", error);
  MOCHI_ERROR_RETURN(error, {});

  XXH64_hash_t const digest = XXH3_64bits_digest(state);
  std::array<char, 17> hex{};
  std::snprintf(hex.data(), hex.size(), "%016" PRIx64, digest);
  return DynamicString{hex.data()};
}

#ifndef SUPERDEX_ROBOTICS_WITHOUT_CONTROL

void ValidateNoAbstractPathsReachController(
    Span<DynamicString const> declaredAbstractPaths,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  constexpr std::array<std::string_view, 7> kControllerLinkFields = {
      "name",
      "parentLink",
      "parentJointFromLink",
      "mass",
      "centerOfMass",
      "momentOfInertia",
      "density",
  };
  constexpr std::array<std::string_view, 9> kControllerJointFields = {
      "name",
      "type",
      "axis",
      "parentLinkFromJoint",
      "minLimit",
      "maxLimit",
      "effortLimit",
      "velocityLimit",
      "manufacturerArmature",
  };
  for (DynamicString const& raw : declaredAbstractPaths) {
    std::string_view const path(raw.c_str(), raw.size());
    std::vector<SReflect::PathStep> steps;
    if (!SReflect::ParsePath(path, steps) || steps.empty()) {
      MOCHI_LOG_ERROR(
          "DescribeForControl: invalid abstract path '%.*s'",
          static_cast<int>(path.size()),
          path.data());
      MOCHI_ERROR_SET(error, "DescribeForControl: invalid declared abstract path");
      return;
    }
    std::string_view const root = steps[0].name;
    bool reachesController = false;
    if (root == "scale" || root == "name") {
      reachesController = true;
    } else if (root == "links") {
      reachesController = steps.size() < 3 ||
          std::ranges::find(kControllerLinkFields, std::string_view(steps[2].name)) !=
              kControllerLinkFields.end();
    } else if (root == "joints") {
      reachesController = steps.size() < 3 ||
          std::ranges::find(kControllerJointFields, std::string_view(steps[2].name)) !=
              kControllerJointFields.end();
    }
    if (reachesController) {
      MOCHI_LOG_ERROR(
          "DescribeForControl: declared abstract path '%.*s' reaches a controller-consumed field",
          static_cast<int>(path.size()),
          path.data());
      MOCHI_ERROR_SET(
          error, "DescribeForControl: declared abstract path reaches a controller-consumed field");
      return;
    }
  }
}

superdex::control::RobotDescription DescribeForControl(
    BotPrefab const& bot,
    Error& error,
    Span<DynamicString const> declaredAbstractPaths) {
  MOCHI_ERROR_RETURN(error, {});
  if (!declaredAbstractPaths.empty()) {
    ValidateNoAbstractPathsReachController(declaredAbstractPaths, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  MOCHI_ERROR_IF(
      !IsFinite(bot.scale) || std::abs(static_cast<double>(bot.scale) - 1.0) > 1e-6,
      error,
      "DescribeForControl: BotPrefab scale must equal 1");
  int const numLinks = isize(bot.links);
  MOCHI_ERROR_IF(numLinks == 0, error, "DescribeForControl: BotPrefab has no links");
  MOCHI_ERROR_IF(
      isize(bot.joints) != numLinks,
      error,
      "DescribeForControl: joint count must equal link count");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(
      bot.links[0].parentLink >= 0,
      error,
      "DescribeForControl: links[0] must be the root link (parentLink < 0)");
  MOCHI_ERROR_RETURN(error, {});

  control::RobotDescription desc;
  desc.name = ToStdString(bot.name);
  desc.rootLink = ToStdString(bot.links[0].name);
  desc.links.reserve(static_cast<size_t>(numLinks));
  desc.joints.reserve(static_cast<size_t>(numLinks - 1));

  // Pure Golden link lowering: ignores plant-only contact materials completely.
  for (int i = 0; i < numLinks; ++i) {
    BotLinkPrefab const& bl = bot.links[i];
    if (bl.density.has_value() && !bl.mass.has_value()) {
      MOCHI_LOG_ERROR(
          "DescribeForControl: link '%s' specifies density without explicit mass", bl.name.c_str());
      MOCHI_ERROR_SET(
          error,
          "DescribeForControl: link specifies density without explicit mass (cannot compute mass "
          "without mesh geometry)");
      return {};
    }
    control::LinkDescription ld;
    ld.name = ToStdString(bl.name);
    if (!bl.mass.has_value()) {
      if (bl.centerOfMass.has_value() || bl.momentOfInertia.has_value()) {
        MOCHI_LOG_ERROR(
            "DescribeForControl: link '%s' specifies centerOfMass or momentOfInertia without "
            "explicit mass",
            bl.name.c_str());
        MOCHI_ERROR_SET(
            error,
            "DescribeForControl: link specifies centerOfMass or momentOfInertia without explicit "
            "mass");
        return {};
      }
    } else {
      if (!IsFinite(*bl.mass) || *bl.mass < 0_r) {
        MOCHI_LOG_ERROR(
            "DescribeForControl: link '%s' has non-finite or negative mass", bl.name.c_str());
        MOCHI_ERROR_SET(error, "DescribeForControl: link mass must be finite and non-negative");
        return {};
      }
      if (*bl.mass > 0_r && (!bl.centerOfMass.has_value() || !bl.momentOfInertia.has_value())) {
        MOCHI_LOG_ERROR(
            "DescribeForControl: link '%s' with positive mass must specify both centerOfMass and "
            "momentOfInertia",
            bl.name.c_str());
        MOCHI_ERROR_SET(
            error,
            "DescribeForControl: link with positive mass is missing centerOfMass or "
            "momentOfInertia");
        return {};
      }
      if (bl.centerOfMass.has_value() && !IsFinite(*bl.centerOfMass)) {
        MOCHI_LOG_ERROR(
            "DescribeForControl: link '%s' has non-finite centerOfMass", bl.name.c_str());
        MOCHI_ERROR_SET(error, "DescribeForControl: link centerOfMass must be finite");
        return {};
      }
      if (bl.momentOfInertia.has_value() && !IsFinite(*bl.momentOfInertia)) {
        MOCHI_LOG_ERROR(
            "DescribeForControl: link '%s' has non-finite momentOfInertia", bl.name.c_str());
        MOCHI_ERROR_SET(error, "DescribeForControl: link momentOfInertia must be finite");
        return {};
      }
      ld.mass = static_cast<double>(*bl.mass);
      if (bl.centerOfMass.has_value()) {
        ld.centerOfMass = ToEigen3(*bl.centerOfMass);
      }
      if (bl.momentOfInertia.has_value()) {
        ld.inertia = Real6ToInertiaMatrix(*bl.momentOfInertia);
      }
    }
    desc.links.push_back(std::move(ld));
  }

  // Pure Golden joint lowering (joints 1..N-1; index 0 is root/world joint):
  // explicitly ignores plant-only joint fields (friction, inertia, limitStiffness,
  // limitDamping).
  for (int i = 1; i < numLinks; ++i) {
    BotJointPrefab const& bj = bot.joints[i];
    BotLinkPrefab const& bl = bot.links[i];
    MOCHI_ERROR_IF(
        bl.parentLink < 0 || bl.parentLink >= numLinks,
        error,
        "DescribeForControl: link has out-of-range parentLink");
    MOCHI_ERROR_RETURN(error, {});

    control::JointDescription jd;
    jd.name = ToStdString(bj.name);
    jd.parentLink = ToStdString(bot.links[bl.parentLink].name);
    jd.childLink = ToStdString(bl.name);

    if (bj.minLimit.has_value() && !IsFinite(*bj.minLimit)) {
      MOCHI_LOG_ERROR("DescribeForControl: joint '%s' has non-finite minLimit", bj.name.c_str());
      MOCHI_ERROR_SET(error, "DescribeForControl: movable joint has non-finite minLimit");
      return {};
    }
    if (bj.maxLimit.has_value() && !IsFinite(*bj.maxLimit)) {
      MOCHI_LOG_ERROR("DescribeForControl: joint '%s' has non-finite maxLimit", bj.name.c_str());
      MOCHI_ERROR_SET(error, "DescribeForControl: movable joint has non-finite maxLimit");
      return {};
    }
    bool const hasFiniteMin = bj.minLimit.has_value();
    bool const hasFiniteMax = bj.maxLimit.has_value();
    if (bj.type != ArticulatedJointType::Hard && hasFiniteMin != hasFiniteMax) {
      MOCHI_LOG_ERROR(
          "DescribeForControl: joint '%s' has half-bounded limits (only one of minLimit/maxLimit "
          "is set)",
          bj.name.c_str());
      MOCHI_ERROR_SET(
          error,
          "DescribeForControl: movable joint has half-bounded limits (minLimit and maxLimit must "
          "both be finite or both unset)");
      return {};
    }
    bool const hasFiniteLimits = hasFiniteMin && hasFiniteMax;
    switch (bj.type) {
      case ArticulatedJointType::Hard:
        jd.kind = control::JointKind::Fixed;
        break;
      case ArticulatedJointType::Revolute:
        jd.kind = hasFiniteLimits ? control::JointKind::Revolute : control::JointKind::Continuous;
        break;
      case ArticulatedJointType::Prismatic:
        jd.kind = control::JointKind::Prismatic;
        break;
      case ArticulatedJointType::Free:
      case ArticulatedJointType::Spherical:
      case ArticulatedJointType::Cycle:
      case ArticulatedJointType::Count:
        MOCHI_LOG_ERROR(
            "DescribeForControl: unsupported joint type on joint '%s'", bj.name.c_str());
        MOCHI_ERROR_SET(error, "DescribeForControl supports only Hard, Revolute, and Prismatic");
        return {};
    }

    pinocchio::SE3 const pFromJ = ToPinocchioSE3(bj.parentLinkFromJoint);
    pinocchio::SE3 const jFromL = ToPinocchioSE3(bl.parentJointFromLink);
    jd.parentFromJoint = pFromJ * jFromL;

    Eigen::Vector3d const rawAxis = ToEigen3(bj.axis);
    double const axisNorm = rawAxis.norm();
    if (jd.kind != control::JointKind::Fixed) {
      MOCHI_ERROR_IF(
          !rawAxis.allFinite() || axisNorm <= 1e-12,
          error,
          "DescribeForControl: movable joint has zero or non-finite axis");
      MOCHI_ERROR_RETURN(error, {});
      Eigen::Vector3d const unitAxis = rawAxis / axisNorm;
      Eigen::Vector3d const& offset = jFromL.translation();
      Eigen::Vector3d const offAxis = offset - offset.dot(unitAxis) * unitAxis;
      if (offAxis.norm() > 1e-9) {
        MOCHI_LOG_ERROR(
            "DescribeForControl: joint '%s' has off-axis parentJointFromLink translation",
            bj.name.c_str());
        MOCHI_ERROR_SET(
            error,
            "DescribeForControl: movable joint has off-axis parentJointFromLink translation");
        return {};
      }
      jd.axis = jFromL.rotation().transpose() * unitAxis;
      if (hasFiniteLimits) {
        jd.posLower = ToEigen3(*bj.minLimit).dot(unitAxis);
        jd.posUpper = ToEigen3(*bj.maxLimit).dot(unitAxis);
        if (jd.posLower >= jd.posUpper) {
          MOCHI_LOG_ERROR(
              "DescribeForControl: joint '%s' must have strictly ordered limits (lower=%g >= upper=%g along axis)",
              bj.name.c_str(),
              jd.posLower,
              jd.posUpper);
          MOCHI_ERROR_SET(
              error,
              "DescribeForControl: joint must have strictly ordered limits (minLimit < maxLimit)");
          return {};
        }
      }
    } else {
      jd.axis = Eigen::Vector3d::UnitZ();
    }

    if (bj.velocityLimit.has_value()) {
      auto const v = static_cast<double>(*bj.velocityLimit);
      if (!std::isfinite(v) || v <= 0.0) {
        MOCHI_LOG_ERROR(
            "DescribeForControl: joint '%s' velocityLimit must be finite and > 0 (got %g)",
            bj.name.c_str(),
            v);
        MOCHI_ERROR_SET(error, "DescribeForControl: joint velocityLimit must be finite and > 0");
        return {};
      }
      jd.velocityLimit = v;
    }
    auto const effort = static_cast<double>(bj.effortLimit);
    if (!std::isfinite(effort) || (effort < 0.0 && bj.effortLimit != kEffortUnbounded)) {
      MOCHI_LOG_ERROR(
          "DescribeForControl: joint '%s' effortLimit must be finite and >= 0 or "
          "kEffortUnbounded (got %g)",
          bj.name.c_str(),
          effort);
      MOCHI_ERROR_SET(
          error, "DescribeForControl: joint effortLimit must be finite and >= 0 or unbounded");
      return {};
    }
    if (effort >= 0.0) {
      jd.effortLimit = effort;
    }
    if (bj.manufacturerArmature.has_value()) {
      auto const a = static_cast<double>(*bj.manufacturerArmature);
      if (!std::isfinite(a) || a < 0.0) {
        MOCHI_LOG_ERROR(
            "DescribeForControl: joint '%s' manufacturerArmature must be finite and >= 0 (got %g)",
            bj.name.c_str(),
            a);
        MOCHI_ERROR_SET(
            error, "DescribeForControl: joint manufacturerArmature must be finite and >= 0");
        return {};
      }
      jd.manufacturerArmature = a;
    }

    desc.joints.push_back(std::move(jd));
  }

  return desc;
}

Eigen::VectorXd ResolveControllerArmature(
    superdex::control::RobotDescription const& desc,
    superdex::control::ControllerInertialCalibration const& calibration,
    std::vector<std::string> const& controlledJoints,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  if (calibration.mode == "fitted_nominal") {
    MOCHI_LOG_ERROR(
        "ResolveControllerArmature: mode 'fitted_nominal' is removed in the unified architecture; "
        "use 'vetted_calibration' or 'zero'");
    MOCHI_ERROR_SET(
        error,
        "ResolveControllerArmature: fitted_nominal is not supported; use vetted_calibration or "
        "zero");
    return {};
  }
  if (calibration.mode != "vetted_calibration" && calibration.mode != "zero") {
    MOCHI_LOG_ERROR(
        "ResolveControllerArmature: unsupported calibration mode '%s'", calibration.mode.c_str());
    MOCHI_ERROR_SET(error, "ResolveControllerArmature: mode must be vetted_calibration or zero");
    return {};
  }

  Eigen::VectorXd armature =
      Eigen::VectorXd::Zero(static_cast<Eigen::Index>(controlledJoints.size()));
  if (calibration.mode == "zero") {
    return armature;
  }

  std::unordered_map<std::string, control::JointDescription const*> jointByName;
  for (control::JointDescription const& j : desc.joints) {
    jointByName.emplace(j.name, &j);
  }

  bool authorityLoaded = false;
  std::map<std::string, double> authorityArmature;
  auto ensureAuthorityLoaded = [&]() -> bool {
    if (authorityLoaded) {
      return true;
    }
    if (calibration.authorityArtifact.empty() || calibration.authorityHash.empty()) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: vetted_calibration on joints without OEM "
          "manufacturerArmature requires a pinned calibration artifact (authorityArtifact + "
          "authorityHash) or mode=\"zero\"");
      MOCHI_ERROR_SET(
          error,
          "ResolveControllerArmature: vetted_calibration requires manufacturerArmature or pinned "
          "calibration artifact");
      return false;
    }
    constexpr std::string_view kHashPrefix = "xxh3_64:";
    if (calibration.authorityHash.size() != kHashPrefix.size() + 16 ||
        !std::string_view(calibration.authorityHash).starts_with(kHashPrefix)) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: invalid authorityHash '%s' (expected xxh3_64:<16-hex>)",
          calibration.authorityHash.c_str());
      MOCHI_ERROR_SET(error, "ResolveControllerArmature: invalid authorityHash format");
      return false;
    }
    std::ifstream ifs(calibration.authorityArtifact, std::ios::binary);
    if (!ifs.is_open()) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: cannot open pinned calibration artifact '%s'",
          calibration.authorityArtifact.c_str());
      MOCHI_ERROR_SET(
          error, "ResolveControllerArmature: pinned calibration artifact missing or unreadable");
      return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
      MOCHI_ERROR_SET(
          error, "ResolveControllerArmature: failed reading pinned calibration artifact");
      return false;
    }
    std::string const rawBytes = oss.str();
    uint64_t const digest = XXH3_64bits(rawBytes.data(), rawBytes.size());
    char actualHex[32];
    std::snprintf(actualHex, sizeof(actualHex), "xxh3_64:%016" PRIx64, digest);
    if (calibration.authorityHash != actualHex) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: pinned calibration artifact '%s' digest mismatch (expected "
          "%s, actual %s)",
          calibration.authorityArtifact.c_str(),
          calibration.authorityHash.c_str(),
          actualHex);
      MOCHI_ERROR_SET(
          error, "ResolveControllerArmature: pinned calibration artifact digest mismatch");
      return false;
    }
    picojson::value root;
    std::string parseErr;
    picojson::parse(root, rawBytes.begin(), rawBytes.end(), &parseErr);
    if (!parseErr.empty() || !root.is<picojson::object>()) {
      MOCHI_ERROR_SET(
          error, "ResolveControllerArmature: pinned calibration artifact is not valid JSON object");
      return false;
    }
    auto const& obj = root.get<picojson::object>();
    auto const reqStr = [&](char const* key) -> std::string {
      auto const it = obj.find(key);
      if (it == obj.end() || !it->second.is<std::string>()) {
        return {};
      }
      return it->second.get<std::string>();
    };
    std::string const schema = reqStr("schema");
    std::string const artifactRobot = reqStr("robot");
    std::string const artifactVersion = reqStr("version");
    std::string const artifactAuthority = reqStr("authority");
    auto const armIt = obj.find("apparentArmature");
    if (schema != "superdex_controller_calibration/1" || artifactRobot.empty() ||
        artifactVersion.empty() || artifactAuthority.empty() || armIt == obj.end() ||
        !armIt->second.is<picojson::object>()) {
      MOCHI_ERROR_SET(
          error,
          "ResolveControllerArmature: pinned calibration artifact missing required "
          "schema/robot/version/authority/apparentArmature");
      return false;
    }
    if (!calibration.authorityVersion.empty() && artifactVersion != calibration.authorityVersion) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: pinned calibration artifact version '%s' does not match "
          "expected '%s'",
          artifactVersion.c_str(),
          calibration.authorityVersion.c_str());
      MOCHI_ERROR_SET(
          error, "ResolveControllerArmature: pinned calibration artifact version mismatch");
      return false;
    }
    auto const familyMatches = [](std::string_view expected, std::string_view actual) -> bool {
      if (expected.empty() || actual.empty()) {
        return false;
      }
      if (expected == actual) {
        return true;
      }
      if (expected.size() > actual.size() && expected.starts_with(actual)) {
        char const sep = expected[actual.size()];
        return sep == '_' || sep == '-' || sep == '/';
      }
      return false;
    };
    std::string_view const expectedIdentity = !desc.robotFamily.empty()
        ? std::string_view(desc.robotFamily)
        : std::string_view(desc.name);
    if (!familyMatches(expectedIdentity, artifactRobot)) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: pinned calibration artifact robot '%s' does not match "
          "expected robot family '%.*s'",
          artifactRobot.c_str(),
          static_cast<int>(expectedIdentity.size()),
          expectedIdentity.data());
      MOCHI_ERROR_SET(
          error, "ResolveControllerArmature: pinned calibration artifact robot family mismatch");
      return false;
    }
    for (auto const& [jn, jv] : armIt->second.get<picojson::object>()) {
      if (!jv.is<double>() || !std::isfinite(jv.get<double>()) || jv.get<double>() < 0.0) {
        MOCHI_ERROR_SET(
            error,
            "ResolveControllerArmature: pinned calibration artifact has invalid apparentArmature "
            "value");
        return false;
      }
      authorityArmature.emplace(jn, jv.get<double>());
    }
    authorityLoaded = true;
    return true;
  };

  for (size_t i = 0; i < controlledJoints.size(); ++i) {
    std::string const& jName = controlledJoints[i];
    auto const calIt = calibration.apparentArmature.find(jName);
    if (calIt == calibration.apparentArmature.end()) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: vetted_calibration is missing apparentArmature for '%s'",
          jName.c_str());
      MOCHI_ERROR_SET(
          error, "ResolveControllerArmature: vetted_calibration missing joint apparentArmature");
      return {};
    }
    double const val = calIt->second;
    if (!std::isfinite(val) || val < 0.0) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: apparentArmature for '%s' must be finite and >= 0 (got %g)",
          jName.c_str(),
          val);
      MOCHI_ERROR_SET(error, "ResolveControllerArmature: apparentArmature must be finite and >= 0");
      return {};
    }
    auto const jIt = jointByName.find(jName);
    if (jIt == jointByName.end()) {
      MOCHI_LOG_ERROR(
          "ResolveControllerArmature: controlled joint '%s' not found in RobotDescription",
          jName.c_str());
      MOCHI_ERROR_SET(error, "ResolveControllerArmature: controlled joint not in RobotDescription");
      return {};
    }
    if (!jIt->second->manufacturerArmature.has_value()) {
      if (!ensureAuthorityLoaded()) {
        return {};
      }
      auto const pinIt = authorityArmature.find(jName);
      if (pinIt == authorityArmature.end()) {
        MOCHI_LOG_ERROR(
            "ResolveControllerArmature: pinned calibration artifact '%s' has no entry for joint "
            "'%s'",
            calibration.authorityArtifact.c_str(),
            jName.c_str());
        MOCHI_ERROR_SET(
            error, "ResolveControllerArmature: pinned calibration artifact missing joint entry");
        return {};
      }
      if (std::abs(val - pinIt->second) > 1e-6) {
        MOCHI_LOG_ERROR(
            "ResolveControllerArmature: apparentArmature %g for '%s' disagrees with pinned "
            "calibration artifact value %g",
            val,
            jName.c_str(),
            pinIt->second);
        MOCHI_ERROR_SET(
            error, "ResolveControllerArmature: apparentArmature disagrees with pinned artifact");
        return {};
      }
    } else {
      double const mfg = *jIt->second->manufacturerArmature;
      if (!std::isfinite(mfg) || mfg < 0.0) {
        MOCHI_LOG_ERROR(
            "ResolveControllerArmature: manufacturerArmature for '%s' must be finite and >= 0 (got %g)",
            jName.c_str(),
            mfg);
        MOCHI_ERROR_SET(
            error, "ResolveControllerArmature: manufacturerArmature must be finite and >= 0");
        return {};
      }
      if (val > mfg + 1e-12) {
        MOCHI_LOG_ERROR(
            "ResolveControllerArmature: apparentArmature %g for '%s' exceeds manufacturerArmature %g",
            val,
            jName.c_str(),
            mfg);
        MOCHI_ERROR_SET(
            error, "ResolveControllerArmature: apparentArmature exceeds manufacturerArmature");
        return {};
      }
    }
    armature[static_cast<Eigen::Index>(i)] = val;
  }
  return armature;
}

namespace {

std::optional<superdex::control::GoldenCollisionSet> LoadGoldenCollisionFromComposeResults(
    BotPrefab const& composed,
    ComposeBotResults const& composeRes,
    std::string const& label,
    Error& error) {
  MOCHI_ERROR_RETURN(error, std::nullopt);
  std::optional<control::GoldenCollisionSet> merged;
  bool anyHasCollision = false;
  bool anyMeshedMissingCollision = false;

  for (BotCollisionSource const& source : composeRes.controllerCollisionSources) {
    bool hasSurvivingMeshed = false;
    for (BotRename const& r : source.linkMap) {
      int const idx = FindLinkByName(composed, std::string_view(r.to));
      if (idx != kIndexNone && !composed.links[idx].shapeFile.empty()) {
        hasSurvivingMeshed = true;
        break;
      }
    }
    if (source.controllerCollision.empty()) {
      if (hasSurvivingMeshed) {
        anyMeshedMissingCollision = true;
      }
      continue;
    }
    std::optional<control::GoldenCollisionSet> part =
        LoadAndVerifyCollisionSource(composed, source, error);
    MOCHI_ERROR_RETURN(error, std::nullopt);
    if (!part.has_value()) {
      continue;
    }
    anyHasCollision = true;
    if (!merged.has_value()) {
      merged = std::move(part);
    } else {
      std::string mergeErr;
      control::GoldenCollisionSet combined =
          control::MergeComboGoldenCollisions(*merged, *part, /*prefix=*/"", mergeErr);
      if (!mergeErr.empty()) {
        MOCHI_LOG_ERROR(
            "LoadGoldenCollisionForBot '%s': MergeComboGoldenCollisions failed: %s",
            label.c_str(),
            mergeErr.c_str());
        MOCHI_ERROR_SET(error, "Failed to merge combo GoldenCollisionSet");
        return std::nullopt;
      }
      merged = std::move(combined);
    }
  }

  if (anyHasCollision && anyMeshedMissingCollision) {
    MOCHI_LOG_ERROR(
        "LoadGoldenCollisionForBot '%s': meshed sub-bot or base is missing controllerCollision "
        "while another sub-bot declares one",
        label.c_str());
    MOCHI_ERROR_SET(
        error, "Combo bot has partial controllerCollision coverage across meshed sub-bots");
    return std::nullopt;
  }
  if (anyHasCollision && !composeRes.uncoveredMeshedLinks.empty()) {
    MOCHI_LOG_ERROR(
        "LoadGoldenCollisionForBot '%s': meshed inline link '%s' added by AttachLink/ReplaceLink "
        "has no controllerCollision while the combo declares one",
        label.c_str(),
        composeRes.uncoveredMeshedLinks[0].c_str());
    MOCHI_ERROR_SET(
        error, "Combo bot has partial controllerCollision coverage across meshed links");
    return std::nullopt;
  }
  return merged;
}

} // namespace

std::optional<superdex::control::GoldenCollisionSet> LoadGoldenCollisionForBot(
    std::string_view botFilePath,
    Error& error) {
  MOCHI_ERROR_RETURN(error, std::nullopt);
  std::string const remapped = RemapBotFilePath(botFilePath, error);
  MOCHI_ERROR_RETURN(error, std::nullopt);

  ComposeBotResults composeRes;
  BotPrefab const composed =
      ComposeBot(remapped, FileBotLoader{}, /*validate=*/true, &composeRes, error);
  MOCHI_ERROR_RETURN(error, std::nullopt);
  return LoadGoldenCollisionFromComposeResults(composed, composeRes, remapped, error);
}

std::optional<superdex::control::GoldenCollisionSet>
LoadGoldenCollisionForBotEntry(BotEntry const& botEntry, std::string_view scenePath, Error& error) {
  MOCHI_ERROR_RETURN(error, std::nullopt);
  ComposeBotResults composeRes;
  BotPrefab const composed =
      ComposeBotEntry(botEntry, scenePath, FileBotLoader{}, /*validate=*/true, &composeRes, error);
  MOCHI_ERROR_RETURN(error, std::nullopt);
  return LoadGoldenCollisionFromComposeResults(
      composed, composeRes, ToStdString(botEntry.path), error);
}

std::optional<superdex::control::GoldenCollisionSet> LoadGoldenCollisionForComposedBot(
    BotPrefab const& effectiveBot,
    ComposeBotResults const& composeResults,
    std::string_view label,
    Error& error) {
  return LoadGoldenCollisionFromComposeResults(
      effectiveBot, composeResults, std::string(label), error);
}

#endif // SUPERDEX_ROBOTICS_WITHOUT_CONTROL

} // namespace superdex::robotics
