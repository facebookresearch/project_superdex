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

#include <superdex/control/golden_collision.h>

#include "json_fields.h"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace superdex::control {
namespace {

using detail::Fields;
using detail::Json;
using detail::SpecError;

constexpr char const* kSchemaVersion = "golden_collision/1";
constexpr char const* kWorldFrame = "world";
constexpr double kUnitQuatTol = 1e-6;
constexpr double kRotationOrthoTol = 1e-5;

bool IsValidGroup(std::string_view g) {
  return g == "fixed" || g == "arm" || g == "palm" || g == "finger" || g == "mount" ||
      g == "scene" || g == "stand" || g == "dynamic";
}

bool IsValidSe3(pinocchio::SE3 const& xf) {
  Eigen::Matrix3d const& r = xf.rotation();
  return xf.translation().allFinite() && r.allFinite() &&
      (r.transpose() * r - Eigen::Matrix3d::Identity()).norm() <= kRotationOrthoTol &&
      r.determinant() > 0.0;
}

std::string NonEmpty(Fields& f, std::string_view k) {
  std::string s = f.String(k);
  return !s.empty() ? s : throw SpecError(f.Path(k) + " must be non-empty");
}

std::string ReadGroup(Fields& f, std::string_view def) {
  std::string g = (def.empty() || f.Has("group")) ? NonEmpty(f, "group") : std::string(def);
  return IsValidGroup(g) ? g : throw SpecError(f.Path("group") + " has invalid group '" + g + "'");
}

double Positive(Fields& f, std::string_view k) {
  double const v = f.Number(k);
  return v > 0.0 ? v : throw SpecError(f.Path(k) + " must be positive");
}

Eigen::Vector4d UnitQuat(Fields& f, std::string_view k) {
  Eigen::Vector4d const q = f.Fixed(k, 4);
  if (std::abs(q.norm() - 1.0) > kUnitQuatTol) {
    throw SpecError(f.Path(k) + " must be a [x,y,z,w] unit quaternion");
  }
  return q;
}

Eigen::Vector3d PositiveVec3(Fields& f, std::string_view k) {
  Eigen::Vector3d const v = f.Fixed(k, 3);
  return v.minCoeff() > 0.0 ? v : throw SpecError(f.Path(k) + " must be positive");
}

pinocchio::SE3 ReadPose(Fields p) {
  Eigen::Vector3d const t =
      p.Has("translation") ? Eigen::Vector3d(p.Fixed("translation", 3)) : Eigen::Vector3d::Zero();
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  if (p.Has("rotation")) {
    Eigen::Vector4d const w = UnitQuat(p, "rotation");
    q = Eigen::Quaterniond(w[3], w[0], w[1], w[2]).normalized();
  }
  p.Finish();
  return {q.toRotationMatrix(), t};
}

std::vector<std::array<std::string, 2>>
ReadStringPairs(Json const& val, std::string const& path, bool distinct) {
  if (!val.is_array()) {
    throw SpecError(path + " must be an array");
  }
  std::vector<std::array<std::string, 2>> out;
  for (size_t i = 0; i < val.size(); ++i) {
    if (!val[i].is_array() || val[i].size() != 2 || !val[i][0].is_string() ||
        !val[i][1].is_string()) {
      throw SpecError(path + "[" + std::to_string(i) + "] must be a pair of strings");
    }
    std::string a = val[i][0].get<std::string>();
    std::string b = val[i][1].get<std::string>();
    if (a.empty() || b.empty()) {
      throw SpecError(path + "[" + std::to_string(i) + "] needs non-empty strings");
    }
    if (distinct && a == b) {
      throw SpecError(path + "[" + std::to_string(i) + "] must name distinct links");
    }
    out.push_back({std::move(a), std::move(b)});
  }
  return out;
}

std::pair<std::string, std::string> PairKey(std::string_view a, std::string_view b) {
  return a <= b ? std::pair{std::string(a), std::string(b)}
                : std::pair{std::string(b), std::string(a)};
}

template <typename T, typename Fn>
std::optional<T> ParseJsonDoc(std::string_view json, char const* tag, std::string& err, Fn fn) {
  try {
    T out = fn(Json::parse(json));
    err.clear();
    return out;
  } catch (SpecError const& ex) {
    err = std::string(tag) + " JSON: " + ex.what();
  } catch (Json::exception const& ex) {
    err = std::string(tag) + " JSON parse error: " + ex.what();
  }
  return std::nullopt;
}

struct GroupSelector {
  std::string group;
  std::vector<std::string> globs;
};

bool ParseGroupSelector(std::string_view raw, GroupSelector& out, std::string& error) {
  size_t const colon = raw.find(':');
  std::string_view const g = raw.substr(0, colon);
  if (raw.empty() || !IsValidGroup(g)) {
    error = "invalid group in selector '" + std::string(raw) + "'";
    return false;
  }
  out = {.group = std::string(g), .globs = {}};
  if (colon == std::string_view::npos) {
    return true;
  }
  std::string_view const rest = raw.substr(colon + 1);
  if (rest.empty()) {
    error = "selector '" + std::string(raw) + "' has trailing ':' without globs";
    return false;
  }
  for (size_t s = 0;;) {
    size_t const c = rest.find(',', s);
    std::string_view const tok = rest.substr(s, c == std::string_view::npos ? c : c - s);
    if (tok.empty()) {
      error = "selector '" + std::string(raw) + "' has an empty glob";
      return false;
    }
    out.globs.emplace_back(tok);
    if (c == std::string_view::npos) {
      return true;
    }
    s = c + 1;
  }
}

bool GlobMatch(std::string_view pat, std::string_view txt) {
  size_t p = 0, t = 0, star = std::string_view::npos, match = 0;
  while (t < txt.size()) {
    if (p < pat.size() && pat[p] == '*') {
      star = p++, match = t;
    } else if (p < pat.size() && (pat[p] == '?' || pat[p] == txt[t])) {
      ++p, ++t;
    } else if (star != std::string_view::npos) {
      p = star + 1, t = ++match;
    } else {
      return false;
    }
  }
  while (p < pat.size() && pat[p] == '*') {
    ++p;
  }
  return p == pat.size();
}

GoldenCollisionProvenance ReadProvenance(Fields obj) {
  GoldenCollisionProvenance prov;
  auto str = [&](char const* k, std::string& dst) {
    if (obj.Has(k)) {
      dst = obj.String(k);
    }
  };
  str("generatorVersion", prov.generatorVersion);
  str("goldenBot", prov.goldenBot);
  str("goldenBotHash", prov.goldenBotHash);
  if (obj.Has("sourceMeshHash")) {
    Json const& h = obj.Raw("sourceMeshHash");
    if (!h.is_object()) {
      throw SpecError("provenance.sourceMeshHash must be an object");
    }
    for (auto const& [link, val] : h.items()) {
      if (link.empty() || !val.is_string() || val.get<std::string>().empty()) {
        throw SpecError("provenance.sourceMeshHash." + link + " must be non-empty string");
      }
      prov.sourceMeshHash[link] = val.get<std::string>();
    }
  }
  if (obj.Has("linkTransforms")) {
    Json const& m = obj.Raw("linkTransforms");
    if (!m.is_object()) {
      throw SpecError("provenance.linkTransforms must be an object");
    }
    for (auto const& [link, val] : m.items()) {
      if (link.empty()) {
        throw SpecError("provenance.linkTransforms link key must be non-empty");
      }
      Fields trObj(val, "provenance.linkTransforms." + link);
      LinkTransformRecord tr;
      auto v3 = [&](char const* k, Eigen::Vector3d& dst) {
        if (trObj.Has(k)) {
          dst = trObj.Fixed(k, 3);
        }
      };
      auto q4 = [&](char const* k, Eigen::Vector4d& dst) {
        if (trObj.Has(k)) {
          dst = UnitQuat(trObj, k);
        }
      };
      v3("shapeScale", tr.shapeScale);
      v3("shapeTranslation", tr.shapeTranslation);
      v3("renderModelScale", tr.renderModelScale);
      v3("renderModelTranslation", tr.renderModelTranslation);
      q4("shapeRotation", tr.shapeRotation);
      q4("renderModelRotation", tr.renderModelRotation);
      trObj.Finish();
      prov.linkTransforms[link] = tr;
    }
  }
  obj.Finish();
  return prov;
}

std::vector<DynamicObstacleSlot> ReadDynamicObstacles(Fields& parent, std::string_view key) {
  std::vector<DynamicObstacleSlot> out;
  std::unordered_set<std::string> names;
  for (Fields& o : parent.Objects(key)) {
    DynamicObstacleSlot s{NonEmpty(o, "name"), NonEmpty(o, "shape"), ReadGroup(o, "dynamic")};
    if (s.shape == "box") {
      s.halfExtents = PositiveVec3(o, "halfExtents");
    } else if (s.shape == "sphere" || s.shape == "capsule") {
      s.radius = Positive(o, "radius");
      if (s.shape == "capsule") {
        s.length = Positive(o, "length");
      }
    } else {
      throw SpecError(o.Path("shape") + R"( must be "sphere", "capsule", or "box")");
    }
    o.Finish();
    if (!names.insert(s.name).second) {
      throw SpecError(parent.Path(key) + " duplicate name '" + s.name + "'");
    }
    out.push_back(std::move(s));
  }
  return out;
}

CollisionPolicy ReadPolicyFields(Fields& obj) {
  CollisionPolicy pol;
  if (obj.Has("include")) {
    std::unordered_set<std::string> seen;
    for (std::string const& e : obj.Strings("include")) {
      if ((e != "self" && e != "cross_arm" && e != "scene") || !seen.insert(e).second) {
        throw SpecError(obj.Path("include") + " invalid/duplicate '" + e + "'");
      }
      pol.include.push_back(e);
    }
  }
  if (obj.Has("includeFingers")) {
    Json const& f = obj.Raw("includeFingers");
    pol.includeFingers = f.is_boolean() ? (f.get<bool>() ? "true" : "false")
        : f.is_string()                 ? f.get<std::string>()
                                        : throw SpecError("includeFingers must be string or bool");
    if (pol.includeFingers != "auto" && pol.includeFingers != "true" &&
        pol.includeFingers != "false") {
      throw SpecError(R"(includeFingers must be "auto", "true", or "false")");
    }
  }
  if (obj.Has("excludeGroupPairs")) {
    pol.excludeGroupPairs =
        ReadStringPairs(obj.Raw("excludeGroupPairs"), "excludeGroupPairs", false);
    GroupSelector parsed;
    std::string selErr;
    for (auto const& pair : pol.excludeGroupPairs) {
      for (std::string const& side : pair) {
        if (!ParseGroupSelector(side, parsed, selErr)) {
          throw SpecError("excludeGroupPairs: " + selErr);
        }
      }
    }
  }
  if (obj.Has("dynamicObstacles")) {
    pol.dynamicObstacles = ReadDynamicObstacles(obj, "dynamicObstacles");
  }
  pol.rowPerLinkPair = obj.Has("rowPerLinkPair") ? obj.Bool("rowPerLinkPair") : true;
  pol.cullByLinkSpheres = obj.Has("cullByLinkSpheres") ? obj.Bool("cullByLinkSpheres") : true;
  obj.Finish();
  return pol;
}

/* Maps reachable links to kinematic group IDs. When activeJointNames is non-empty, validates every
 * named joint against robot.joints and treats only non-Fixed joints in activeJointNames as group
 * boundaries (Fixed, passive, and uncommanded joints collapse into their parent's group); when
 * empty, every non-Fixed joint is a boundary. Group 0 is the root/static group. */
bool ComputeRigidBodyGroups(
    RobotDescription const& robot,
    std::vector<std::string> const& activeJointNames,
    std::unordered_set<std::string_view>& activeSet,
    std::unordered_map<std::string, int32_t>& rigidGroup,
    std::string& error) {
  if (robot.links.empty()) {
    error = "ComposeCollisionGeometry: RobotDescription has no links";
    return false;
  }
  std::string const root = robot.rootLink.empty() ? robot.links.front().name : robot.rootLink;
  if (std::ranges::any_of(robot.links, [](LinkDescription const& l) { return l.name.empty(); }) ||
      std::ranges::find(robot.links, root, &LinkDescription::name) == robot.links.end()) {
    error = "ComposeCollisionGeometry: invalid link list or missing rootLink '" + root + "'";
    return false;
  }
  std::unordered_map<std::string, std::vector<JointDescription const*>> children;
  std::unordered_set<std::string_view> knownJoints;
  knownJoints.reserve(robot.joints.size());
  for (JointDescription const& j : robot.joints) {
    children[j.parentLink].push_back(&j);
    knownJoints.insert(j.name);
  }
  activeSet.clear();
  for (std::string const& name : activeJointNames) {
    if (!knownJoints.contains(name)) {
      error = "ComposeCollisionGeometry: activeJointNames references unknown joint '" + name + "'";
      return false;
    }
    activeSet.insert(name);
  }
  rigidGroup.emplace(root, 0);
  int32_t nextGroup = 1;
  std::vector<std::string> q = {root};
  for (size_t h = 0; h < q.size(); ++h) {
    int32_t const pg = rigidGroup.at(q[h]);
    for (JointDescription const* j : children[q[h]]) {
      bool const isBoundary =
          j->kind != JointKind::Fixed && (activeSet.empty() || activeSet.contains(j->name));
      if (!rigidGroup.emplace(j->childLink, isBoundary ? nextGroup++ : pg).second) {
        error = "ComposeCollisionGeometry: cycle at link '" + j->childLink + "'";
        return false;
      }
      q.push_back(j->childLink);
    }
  }
  return true;
}

bool ValidateJointQpChain(
    RobotDescription const& robot,
    std::unordered_set<std::string_view> const& activeSet,
    std::string& error) {
  for (JointDescription const& j : robot.joints) {
    if (!activeSet.empty() && !activeSet.contains(j.name)) {
      continue;
    }
    switch (j.kind) {
      case JointKind::Fixed:
        break;
      case JointKind::Continuous:
        error = "JointQp requires revolute or bounded prismatic; '" + j.name + "' is continuous";
        return false;
      case JointKind::Revolute:
      case JointKind::Prismatic:
        if (!std::isfinite(j.posLower) || !std::isfinite(j.posUpper) || j.posLower > j.posUpper) {
          error = std::string("JointQp requires bounded ") +
              (j.kind == JointKind::Prismatic ? "prismatic" : "revolute") + " '" + j.name + "'";
          return false;
        }
        break;
    }
  }
  return true;
}

std::optional<CollisionGeometry> ComposeCollisionGeometryImpl(
    RobotDescription const& robot,
    std::vector<SlotCollisionInput> const& slots,
    SceneCollisionSet const* sceneCollision,
    pinocchio::SE3 const& worldFromRoot,
    CollisionPolicy const& policy,
    bool allowCrossArm,
    bool forJointQp,
    std::string& error,
    std::vector<std::string> const& activeJointNames) {
  error.clear();
  auto fail = [&](std::string msg) -> std::nullopt_t {
    error = "ComposeCollisionGeometry: " + std::move(msg);
    return std::nullopt;
  };
  if (!IsValidSe3(worldFromRoot)) {
    return fail("invalid worldFromRoot SE(3)");
  }
  if (slots.empty()) {
    return fail("slots must not be empty");
  }
  bool includeSelf = false, includeCrossArm = false, includeScene = false;
  for (std::string const& inc : policy.include) {
    if (inc == "cross_arm") {
      if (!allowCrossArm) {
        return fail("policy.include 'cross_arm' requires multi-slot composition");
      }
      includeCrossArm = true;
    } else if (inc == "self") {
      includeSelf = true;
    } else if (inc == "scene") {
      includeScene = true;
    } else {
      return fail("unknown policy.include entry '" + inc + "'");
    }
  }
  if (policy.includeFingers != "auto" && policy.includeFingers != "true" &&
      policy.includeFingers != "false") {
    return fail("invalid policy.includeFingers '" + policy.includeFingers + "'");
  }

  std::vector<std::array<GroupSelector, 2>> excludeRules;
  for (auto const& rule : policy.excludeGroupPairs) {
    std::array<GroupSelector, 2> parsed;
    for (size_t s = 0; s < 2; ++s) {
      std::string selErr;
      if (!ParseGroupSelector(rule[s], parsed[s], selErr)) {
        return fail("invalid excludeGroupPairs selector: " + selErr);
      }
    }
    excludeRules.push_back(std::move(parsed));
  }

  std::unordered_set<std::string_view> activeSet;
  std::unordered_map<std::string, int32_t> rigidGroup;
  if (!ComputeRigidBodyGroups(robot, activeJointNames, activeSet, rigidGroup, error) ||
      (forJointQp && !ValidateJointQpChain(robot, activeSet, error))) {
    return std::nullopt;
  }

  struct Meta {
    std::string name, frame, localLink, group;
    int32_t rigidGroup = -1;
    int32_t slotIdx = -1;
    bool isRobot = false;
  };
  struct SlotExclusions {
    bool excludeAll = false;
    std::set<std::pair<std::string, std::string>> selfExcl;
    std::vector<std::unordered_set<std::string_view>> exclGroups;
  };
  CollisionGeometry geometry;
  std::vector<Meta> robotBodies, worldBodies;
  std::vector<SlotExclusions> slotExclusions(slots.size());
  std::unordered_set<std::string> allNames, seenPrefixes;
  auto addBody = [&](Meta m, CollisionBody b) {
    geometry.bodies.push_back(std::move(b));
    (m.isRobot ? robotBodies : worldBodies).push_back(std::move(m));
  };
  auto checkName = [&](std::string const& name) {
    if (name.empty() || !allNames.insert(name).second) {
      error = "ComposeCollisionGeometry: empty or duplicate body name '" + name + "'";
      return false;
    }
    return true;
  };

  for (size_t slotIdx = 0; slotIdx < slots.size(); ++slotIdx) {
    SlotCollisionInput const& slot = slots[slotIdx];
    if (slot.collision == nullptr) {
      return fail("slot '" + slot.slotName + "' has null collision set");
    }
    if (!seenPrefixes.insert(slot.framePrefix).second) {
      return fail("duplicate slot framePrefix '" + slot.framePrefix + "'");
    }
    GoldenCollisionSet const& col = *slot.collision;
    if (col.selfExclusionMode != "pairs" && col.selfExclusionMode != "all") {
      return fail("invalid selfExclusionMode '" + col.selfExclusionMode + "'");
    }
    SlotExclusions& ex = slotExclusions[slotIdx];
    ex.excludeAll = (col.selfExclusionMode == "all");
    for (auto const& pair : col.selfExclusions) {
      ex.selfExcl.insert(PairKey(pair[0], pair[1]));
    }
    for (auto const& grp : col.selfExcludedGroups) {
      ex.exclGroups.emplace_back(grp.begin(), grp.end());
    }
    bool const includeFingers = policy.includeFingers == "true" ||
        (policy.includeFingers == "auto" && slot.hasPassiveFingers);
    for (GoldenCollisionPrimitive const& prim : col.bodies) {
      if (prim.name.empty() || prim.link.empty()) {
        return fail("robot body has empty name or link");
      }
      std::string const bodyName = slot.framePrefix + prim.name;
      std::string const frameName = slot.framePrefix + prim.link;
      if (!checkName(bodyName)) {
        return std::nullopt;
      }
      auto const gIt = rigidGroup.find(frameName);
      if (frameName == kWorldFrame || gIt == rigidGroup.end()) {
        return fail("robot body '" + bodyName + "' unknown/unreachable link '" + frameName + "'");
      }
      if (prim.shape == "box") {
        return fail("robot body '" + bodyName + "' cannot use shape 'box' (box-box forbidden)");
      }
      if ((prim.shape != "sphere" && prim.shape != "capsule") || !(prim.radius > 0.0) ||
          !std::isfinite(prim.radius) || !prim.p0.allFinite() || !prim.p1.allFinite()) {
        return fail("robot body '" + bodyName + "' has invalid shape or dims");
      }
      if (prim.group != "finger" || includeFingers) {
        Eigen::Vector3d const end = (prim.shape == "sphere") ? prim.p0 : prim.p1;
        addBody(
            {bodyName,
             frameName,
             prim.link,
             prim.group,
             gIt->second,
             static_cast<int32_t>(slotIdx),
             true},
            {bodyName, frameName, prim.p0, end, prim.radius});
      }
    }
  }

  if (includeScene) {
    pinocchio::SE3 const rootFromWorld = worldFromRoot.inverse();
    if (sceneCollision != nullptr) {
      for (SceneCollisionBody const& sc : sceneCollision->bodies) {
        if (!checkName(sc.name)) {
          return std::nullopt;
        }
        CollisionBody b{.name = sc.name, .frame = kWorldFrame};
        if (sc.shape == "box") {
          pinocchio::SE3 const rfBox = rootFromWorld * sc.pose;
          b.shape = CollisionShape::Box;
          b.start = b.end = rfBox.translation();
          b.rotation = Eigen::Quaterniond(rfBox.rotation()).normalized();
          b.halfExtents = sc.halfExtents;
        } else if (sc.shape == "capsule" || sc.shape == "sphere") {
          Eigen::Vector3d const p0 =
              (sc.shape == "sphere" && sc.p0.isZero(0.0)) ? sc.pose.translation() : sc.p0;
          b.start = rootFromWorld.act(p0);
          b.end = (sc.shape == "sphere") ? b.start : rootFromWorld.act(sc.p1);
          b.radius = sc.radius;
        } else {
          return fail("scene body '" + sc.name + "' invalid shape '" + sc.shape + "'");
        }
        addBody({sc.name, kWorldFrame, "", sc.group, -1, -1, false}, std::move(b));
      }
    }
  }
  for (DynamicObstacleSlot const& obs : policy.dynamicObstacles) {
    if (!checkName(obs.name)) {
      return std::nullopt;
    }
    CollisionBody b{.name = obs.name, .frame = kWorldFrame};
    if (obs.shape == "box") {
      b.shape = CollisionShape::Box;
      b.halfExtents = obs.halfExtents;
    } else if (obs.shape == "sphere" || obs.shape == "capsule") {
      if (obs.shape == "capsule") {
        b.start = {0.0, 0.0, -0.5 * obs.length};
        b.end = {0.0, 0.0, 0.5 * obs.length};
      }
      b.radius = obs.radius;
    } else {
      return fail("dynamic obstacle '" + obs.name + "' invalid shape '" + obs.shape + "'");
    }
    addBody({obs.name, kWorldFrame, "", obs.group, -1, -1, false}, std::move(b));
  }

  auto isExcluded = [&](Meta const& a, Meta const& b) {
    auto match = [](GroupSelector const& s, Meta const& m) {
      if (m.group != s.group) {
        return false;
      }
      if (s.globs.empty()) {
        return true;
      }
      if (!m.isRobot) {
        return std::ranges::any_of(
            s.globs, [&](std::string const& g) { return GlobMatch(g, m.name); });
      }
      return std::ranges::any_of(s.globs, [&](std::string const& g) {
        return GlobMatch(g, m.frame) || GlobMatch(g, m.localLink);
      });
    };
    return std::ranges::any_of(excludeRules, [&](auto const& r) {
      return (match(r[0], a) && match(r[1], b)) || (match(r[0], b) && match(r[1], a));
    });
  };

  std::set<std::pair<std::string, std::string>> pairSet;
  if (includeSelf || includeCrossArm) {
    for (size_t i = 0; i < robotBodies.size(); ++i) {
      for (size_t j = i + 1; j < robotBodies.size(); ++j) {
        Meta const &a = robotBodies[i], &b = robotBodies[j];
        if (a.rigidGroup == b.rigidGroup || isExcluded(a, b)) {
          continue;
        }
        if (a.slotIdx == b.slotIdx) {
          SlotExclusions const& ex = slotExclusions[static_cast<size_t>(a.slotIdx)];
          if (!includeSelf || ex.excludeAll ||
              ex.selfExcl.contains(PairKey(a.localLink, b.localLink)) ||
              std::ranges::any_of(ex.exclGroups, [&](auto const& g) {
                return g.contains(a.localLink) && g.contains(b.localLink);
              })) {
            continue;
          }
        } else if (!includeCrossArm) {
          continue;
        }
        pairSet.insert(PairKey(a.name, b.name));
      }
    }
  }
  if (!worldBodies.empty()) {
    for (Meta const& r : robotBodies) {
      for (Meta const& w : worldBodies) {
        if (r.rigidGroup != 0 && !isExcluded(r, w)) {
          pairSet.insert(PairKey(r.name, w.name));
        }
      }
    }
  }
  if (pairSet.empty()) {
    return fail("policy produced zero collision pairs");
  }
  for (auto const& [first, second] : pairSet) {
    geometry.pairs.push_back({first, second});
  }
  return geometry;
}

} // namespace

std::optional<GoldenCollisionSet> ParseGoldenCollisionJson(
    std::string_view json,
    std::string& error) {
  return ParseJsonDoc<GoldenCollisionSet>(json, "golden collision", error, [](Json const& doc) {
    Fields root(doc, "");
    GoldenCollisionSet set;
    set.schemaVersion = NonEmpty(root, "schemaVersion");
    if (set.schemaVersion != kSchemaVersion) {
      throw SpecError("unsupported schemaVersion '" + set.schemaVersion + "'");
    }
    set.goldenBot = root.Has("goldenBot") ? root.String("goldenBot") : "";
    std::optional<std::string> recipeMode;
    std::optional<std::vector<std::array<std::string, 2>>> recipeExcl;
    if (root.Has("recipe")) {
      Json const& r = root.Raw("recipe");
      if (!r.is_object()) {
        throw SpecError("recipe must be an object");
      }
      if (auto const it = r.find("selfExclusionMode"); it != r.end()) {
        if (!it->is_string() || (*it != "pairs" && *it != "all")) {
          throw SpecError(R"(recipe.selfExclusionMode must be "pairs" or "all")");
        }
        recipeMode = it->get<std::string>();
      }
      if (auto const it = r.find("selfExclusions"); it != r.end()) {
        recipeExcl = ReadStringPairs(*it, "recipe.selfExclusions", true);
      }
      set.recipeJson = r.dump();
    }
    if (root.Has("provenance")) {
      set.provenance = ReadProvenance(root.Object("provenance"));
    }
    std::unordered_set<std::string> names;
    for (Fields& o : root.Objects("bodies")) {
      GoldenCollisionPrimitive p{
          NonEmpty(o, "name"), NonEmpty(o, "link"), ReadGroup(o, ""), NonEmpty(o, "shape")};
      if (p.shape == "sphere") {
        p.p0 = p.p1 = o.Fixed("center", 3);
      } else if (p.shape == "capsule") {
        p.p0 = o.Fixed("p0", 3);
        p.p1 = o.Fixed("p1", 3);
      } else {
        throw SpecError(o.Path("shape") + R"( must be "sphere" or "capsule")");
      }
      p.radius = Positive(o, "radius");
      o.Finish();
      if (!names.insert(p.name).second) {
        throw SpecError("duplicate body name '" + p.name + "'");
      }
      set.bodies.push_back(std::move(p));
    }
    if (root.Has("selfExclusionMode")) {
      set.selfExclusionMode = NonEmpty(root, "selfExclusionMode");
      if ((set.selfExclusionMode != "pairs" && set.selfExclusionMode != "all") ||
          (recipeMode && *recipeMode != set.selfExclusionMode)) {
        throw SpecError("invalid or conflicting selfExclusionMode");
      }
    } else if (recipeMode) {
      set.selfExclusionMode = *recipeMode;
    }
    auto canonicalPairs = [](std::vector<std::array<std::string, 2>> const& pairs) {
      std::set<std::pair<std::string, std::string>> out;
      for (auto const& pair : pairs) {
        out.insert(PairKey(pair[0], pair[1]));
      }
      return out;
    };
    std::optional<std::vector<std::array<std::string, 2>>> topExcl;
    if (root.Has("selfExclusions")) {
      topExcl = ReadStringPairs(root.Raw("selfExclusions"), "selfExclusions", true);
    }
    if (topExcl && recipeExcl && canonicalPairs(*topExcl) != canonicalPairs(*recipeExcl)) {
      throw SpecError("conflicting selfExclusions and recipe.selfExclusions");
    }
    std::set<std::pair<std::string, std::string>> seen;
    if (auto* chosen = topExcl ? &*topExcl : (recipeExcl ? &*recipeExcl : nullptr)) {
      for (auto& pair : *chosen) {
        if (seen.insert(PairKey(pair[0], pair[1])).second) {
          set.selfExclusions.push_back(std::move(pair));
        }
      }
    }
    if (root.Has("mergedLinks")) {
      Json const& m = root.Raw("mergedLinks");
      if (!m.is_object()) {
        throw SpecError("mergedLinks must be an object");
      }
      std::set<std::string> bodyLinks;
      for (GoldenCollisionPrimitive const& b : set.bodies) {
        bodyLinks.insert(b.link);
      }
      for (auto const& [child, val] : m.items()) {
        if (child.empty()) {
          throw SpecError("mergedLinks child link key must be non-empty");
        }
        Fields entry(val, "mergedLinks." + child);
        std::string const parent = NonEmpty(entry, "parent");
        if (parent == child) {
          throw SpecError("mergedLinks." + child + " cannot parent a link to itself");
        }
        Fields tf = entry.Object("parentFromChild");
        Eigen::Vector3d const t = tf.Fixed("translation", 3);
        Eigen::Vector4d const qv = UnitQuat(tf, "rotation");
        Eigen::Quaterniond const q(qv[3], qv[0], qv[1], qv[2]);
        tf.Finish();
        entry.Finish();
        set.mergedLinks.emplace(
            child,
            MergedCollisionLink{
                .parent = parent, .parentFromChild = pinocchio::SE3(q.toRotationMatrix(), t)});
      }
      for (auto const& [child, info] : set.mergedLinks) {
        if (!bodyLinks.contains(info.parent) && !set.mergedLinks.contains(info.parent)) {
          throw SpecError(
              "mergedLinks." + child + " references unknown parent link '" + info.parent + "'");
        }
      }
    }
    if (root.Has("omittedLinks")) {
      Json const& m = root.Raw("omittedLinks");
      if (!m.is_object()) {
        throw SpecError("omittedLinks must be an object");
      }
      for (auto const& [link, val] : m.items()) {
        if (link.empty() || !val.is_string()) {
          throw SpecError("omittedLinks." + link + " must be a non-empty reason string");
        }
        std::string const reason = val.get<std::string>();
        bool const hasNonWs =
            std::ranges::any_of(reason, [](unsigned char c) { return !std::isspace(c); });
        if (!hasNonWs) {
          throw SpecError("omittedLinks." + link + " reason must not be blank/whitespace-only");
        }
        set.omittedLinks.emplace(link, reason);
      }
    }
    root.Finish();
    return set;
  });
}

std::optional<CollisionPolicy> ParseCollisionPolicyJson(std::string_view json, std::string& error) {
  return ParseJsonDoc<CollisionPolicy>(json, "collision policy", error, [](Json const& doc) {
    Fields root(doc, "");
    if (!root.Has("collisionPolicy")) {
      return ReadPolicyFields(root);
    }
    Fields inner = root.Object("collisionPolicy");
    bool const innerHasDyn = inner.Has("dynamicObstacles");
    CollisionPolicy pol = ReadPolicyFields(inner);
    if (root.Has("dynamicObstacles")) {
      if (innerHasDyn) {
        throw SpecError("dynamicObstacles specified both inside collisionPolicy and at top level");
      }
      pol.dynamicObstacles = ReadDynamicObstacles(root, "dynamicObstacles");
    }
    root.Finish();
    return pol;
  });
}

std::optional<SceneCollisionSet> ParseSceneCollisionJson(
    std::string_view json,
    std::string& error) {
  return ParseJsonDoc<SceneCollisionSet>(json, "scene collision", error, [](Json const& doc) {
    if (!doc.is_array()) {
      throw SpecError("sceneCollision must be an array");
    }
    SceneCollisionSet set;
    std::unordered_set<std::string> names;
    for (size_t i = 0; i < doc.size(); ++i) {
      Fields o(doc[i], "sceneCollision[" + std::to_string(i) + "]");
      SceneCollisionBody b{NonEmpty(o, "name"), ReadGroup(o, "scene"), NonEmpty(o, "shape")};
      if (b.shape == "box") {
        b.pose = ReadPose(o.Object("pose"));
        b.halfExtents = PositiveVec3(o, "halfExtents");
      } else if (b.shape == "capsule") {
        b.p0 = o.Fixed("p0", 3);
        b.p1 = o.Fixed("p1", 3);
        b.radius = Positive(o, "radius");
      } else if (b.shape == "sphere") {
        b.p0 = b.p1 = o.Fixed("center", 3);
        b.pose = pinocchio::SE3(Eigen::Matrix3d::Identity(), b.p0);
        b.radius = Positive(o, "radius");
      } else {
        throw SpecError(o.Path("shape") + R"( must be "box", "sphere", or "capsule")");
      }
      o.Finish();
      if (!names.insert(b.name).second) {
        throw SpecError("sceneCollision duplicate name '" + b.name + "'");
      }
      set.bodies.push_back(std::move(b));
    }
    return set;
  });
}

GoldenCollisionSet MergeComboGoldenCollisions(
    GoldenCollisionSet const& base,
    GoldenCollisionSet const& attached,
    std::string_view prefix,
    std::string& error) {
  error.clear();
  auto fail = [&](std::string msg) -> GoldenCollisionSet {
    error = "MergeComboGoldenCollisions: " + std::move(msg);
    return {};
  };
  if ((base.selfExclusionMode != "pairs" && base.selfExclusionMode != "all") ||
      (attached.selfExclusionMode != "pairs" && attached.selfExclusionMode != "all")) {
    return fail("invalid selfExclusionMode");
  }
  std::string const pfx(prefix);
  GoldenCollisionSet merged{
      .schemaVersion = base.schemaVersion.empty() ? kSchemaVersion : base.schemaVersion,
      .goldenBot = base.goldenBot,
      .provenance = base.provenance};

  std::unordered_set<std::string> names;
  std::set<std::pair<std::string, std::string>> seen;
  for (auto const& [src, p] :
       std::array{std::pair{&base, std::string{}}, std::pair{&attached, pfx}}) {
    for (GoldenCollisionPrimitive b : src->bodies) {
      b.name = p + b.name;
      b.link = p + b.link;
      if (!names.insert(b.name).second) {
        return fail("duplicate body name '" + b.name + "'");
      }
      merged.bodies.push_back(std::move(b));
    }
    for (auto const& pair : src->selfExclusions) {
      std::string a = p + pair[0], b = p + pair[1];
      if (seen.insert(PairKey(a, b)).second) {
        merged.selfExclusions.push_back({std::move(a), std::move(b)});
      }
    }
    for (std::vector<std::string> const& g : src->selfExcludedGroups) {
      std::vector<std::string> pg;
      pg.reserve(g.size());
      for (std::string const& l : g) {
        pg.push_back(p + l);
      }
      merged.selfExcludedGroups.push_back(std::move(pg));
    }
    if (src->selfExclusionMode == "all" && !src->bodies.empty()) {
      std::set<std::string> links;
      for (GoldenCollisionPrimitive const& b : src->bodies) {
        links.insert(p + b.link);
      }
      merged.selfExcludedGroups.emplace_back(links.begin(), links.end());
    }
  }
  auto mergeMap = [&](auto& dst, auto const& src, char const* tag) {
    for (auto const& [link, val] : src) {
      auto const [it, ok] = dst.emplace(pfx + link, val);
      if (!ok && it->second != val) {
        error = std::string("MergeComboGoldenCollisions: conflicting ") + tag + " for '" + pfx +
            link + "'";
        return false;
      }
    }
    return true;
  };
  if (!mergeMap(merged.provenance.sourceMeshHash, attached.provenance.sourceMeshHash, "meshHash") ||
      !mergeMap(
          merged.provenance.linkTransforms, attached.provenance.linkTransforms, "transforms")) {
    return {};
  }
  return merged;
}

std::optional<CollisionGeometry> ComposeCollisionGeometry(
    RobotDescription const& robot,
    GoldenCollisionSet const& botCollisions,
    SceneCollisionSet const& sceneCollision,
    pinocchio::SE3 const& worldFromRoot,
    CollisionPolicy const& policy,
    bool hostStreamsPassiveHandDofs,
    bool forJointQp,
    std::string& error,
    std::vector<std::string> const& activeJointNames) {
  std::vector<SlotCollisionInput> const slots = {
      {.slotName = "",
       .framePrefix = "",
       .collision = &botCollisions,
       .hasPassiveFingers = hostStreamsPassiveHandDofs}};
  return ComposeCollisionGeometryImpl(
      robot,
      slots,
      &sceneCollision,
      worldFromRoot,
      policy,
      /*allowCrossArm=*/false,
      forJointQp,
      error,
      activeJointNames);
}

std::optional<CollisionGeometry> ComposeCollisionGeometry(
    RobotDescription const& mergedWorldRobot,
    std::vector<SlotCollisionInput> const& slots,
    SceneCollisionSet const* scene,
    CollisionPolicy const& policy,
    std::string& error,
    bool forJointQp,
    std::vector<std::string> const& activeJointNames) {
  return ComposeCollisionGeometryImpl(
      mergedWorldRobot,
      slots,
      scene,
      pinocchio::SE3::Identity(),
      policy,
      /*allowCrossArm=*/true,
      forJointQp,
      error,
      activeJointNames);
}

} // namespace superdex::control
