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
constexpr double kUnitQuatTol = 1e-6;

bool IsValidGroup(std::string_view g) {
  return g == "fixed" || g == "arm" || g == "palm" || g == "finger" || g == "mount" ||
      g == "scene" || g == "stand" || g == "dynamic";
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

} // namespace superdex::control
