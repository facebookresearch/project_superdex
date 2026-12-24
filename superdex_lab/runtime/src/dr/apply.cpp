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

#include "dr/apply.h"

#include <superdex_lab/controllers/lab_joint_actuators.h>

#include <superdex_robotics/controllers/controller_base.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/domain_randomization/random.h>
#include <superdex_robotics/scene/bot_scene.h>

#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/log.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace superdex::lab::dr {

using namespace superdex::robotics;

namespace {

/* `value`'s member `key`, or null when it has none or is not an object. */
picojson::value const& Member(picojson::value const& value, char const* key) {
  static picojson::value const none;
  if (!value.is<picojson::object>()) {
    return none;
  }
  picojson::object const& object = value.get<picojson::object>();
  auto const found = object.find(key);
  return found == object.end() ? none : found->second;
}

bool IsNumber(picojson::value const& v) {
  return v.is<double>() && std::isfinite(v.get<double>());
}

/* The finite numbers of a non-empty JSON array, or false. */
bool ReadNumbers(picojson::value const& v, DynamicArray<double>& out) {
  if (!v.is<picojson::array>() || v.get<picojson::array>().empty()) {
    return false;
  }
  out.clear();
  for (picojson::value const& x : v.get<picojson::array>()) {
    if (!IsNumber(x)) {
      return false;
    }
    out.push_back(x.get<double>());
  }
  return true;
}

std::string_view View(DynamicString const& s) {
  return {s.c_str(), s.size()};
}

/* The text after the last '/' of an actor name: a bot link actor is named "<bot>/<link>". */
std::string_view LinkName(Actor const& actor) {
  char const* const raw = actor.GetName();
  std::string_view const name = raw != nullptr ? raw : "";
  std::size_t const slash = name.rfind('/');
  return slash == std::string_view::npos ? name : name.substr(slash + 1);
}

/* Splits "<head>/<rest>" at the first '/'. */
std::pair<std::string_view, std::string_view> SplitFirst(std::string_view s) {
  std::size_t const slash = s.find('/');
  if (slash == std::string_view::npos) {
    return {s, {}};
  }
  return {s.substr(0, slash), s.substr(slash + 1)};
}

/* Names the entry at fault, the error and the unknown name at fault, if any, in `detail`, or logs
   it when `detail` is null. */
void Describe(
    std::string* detail,
    std::size_t index,
    DynamicString const& key,
    DynamicString const& target,
    Error const& error,
    std::string const& unknown = {}) {
  std::string const message = "entry " + std::to_string(index) + " '" + key.c_str() + "' target '" +
      target.c_str() + "': " + error.GetDescription() +
      (unknown.empty() ? "" : " ('" + unknown + "')");
  if (detail != nullptr) {
    *detail = message;
  } else {
    MOCHI_LOG_WARNING("DR: %s", message.c_str());
  }
}

/* A field entry's family and path: its field split at the first '.'. */
std::pair<std::string_view, std::string_view> FamilyAndPath(Entry const& entry) {
  std::string_view const field = View(entry.field);
  std::size_t const dot = field.find('.');
  return {
      field.substr(0, dot),
      dot == std::string_view::npos ? std::string_view{} : field.substr(dot + 1)};
}

DREpisodeEntry const* FindValue(DREpisode const& values, std::string_view key) {
  for (DREpisodeEntry const& entry : values.values) {
    if (View(entry.key) == key) {
      return &entry;
    }
  }
  return nullptr;
}

} // namespace

Selector ParseSelector(std::string_view target) {
  Selector selector;
  auto const [root, rest] = SplitFirst(target);
  selector.root = root;
  selector.glob = rest;
  auto const [owner, part] = SplitFirst(rest);
  auto const [what, glob] = SplitFirst(part);
  if (root == "bot" || (root == "spawn" && (what == "links" || what == "joints"))) {
    selector.bot = owner;
    selector.what = what;
    selector.glob = glob;
  }
  return selector;
}

bool GlobMatch(std::string_view pattern, std::string_view name) {
  std::size_t const open = pattern.find('{');
  std::size_t const close = pattern.find('}', open);
  if (close != std::string_view::npos) {
    std::string_view alternatives = pattern.substr(open + 1, close - open - 1);
    while (true) {
      std::size_t const comma = alternatives.find(',');
      std::string const expanded = std::string{pattern.substr(0, open)} +
          std::string{alternatives.substr(0, comma)} + std::string{pattern.substr(close + 1)};
      if (GlobMatch(expanded, name)) {
        return true;
      }
      if (comma == std::string_view::npos) {
        return false;
      }
      alternatives.remove_prefix(comma + 1);
    }
  }
  std::size_t p = 0;
  std::size_t n = 0;
  std::size_t star = std::string_view::npos;
  std::size_t resume = 0;
  while (n < name.size()) {
    if (p < pattern.size() && pattern[p] == '*') {
      star = p++;
      resume = n;
    } else if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == name[n])) {
      ++p;
      ++n;
    } else if (star != std::string_view::npos) {
      p = star + 1;
      n = ++resume;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') {
    ++p;
  }
  return p == pattern.size();
}

/* Distribution */

Distribution Distribution::Parse(std::string_view spec, Error& error, std::string* unknown) {
  MOCHI_ERROR_RETURN(error, {});
  picojson::value root;
  std::string parseError;
  picojson::parse(root, spec.begin(), spec.end(), &parseError);
  picojson::array args = parseError.empty() && root.is<picojson::array>()
      ? root.get<picojson::array>()
      : picojson::array{};
  if (args.empty() || !args.begin()->is<std::string>()) {
    MOCHI_ERROR_SET(error, "DR distribution: a spec tuple is a JSON array starting with its kind");
    return {};
  }
  std::string const kind = args.begin()->get<std::string>();
  args.erase(args.begin());

  Distribution d;
  if (!args.empty() && args.back().is<picojson::object>()) {
    for (auto const& [name, value] : args.back().get<picojson::object>()) {
      if (name != "power" && name != "clipSigma") {
        if (unknown != nullptr) {
          *unknown = name;
        }
        MOCHI_ERROR_SET(
            error, "DR distribution: the only modifiers are \"power\" and \"clipSigma\"");
      }
      MOCHI_ERROR_IF(
          !IsNumber(value), error, "DR distribution: a modifier's value must be a finite number");
      MOCHI_ERROR_RETURN(error, {});
      (name == "power" ? d._power : d._clipSigma) = value.get<double>();
    }
    args.pop_back();
  }

  auto const number = [&](std::size_t i) { return i < args.size() && IsNumber(args[i]); };
  auto const count = [&](std::size_t i) {
    return number(i) && args[i].get<double>() >= 1.0 &&
        args[i].get<double>() == std::floor(args[i].get<double>());
  };
  auto const repeat = [](double value, std::size_t n) { return DynamicArray<double>(n, value); };
  bool ok = false;
  if (kind == "uniform" || kind == "log_uniform") {
    ok = args.size() == 2 && number(0) && number(1);
    if (ok) {
      d._kind = kind == "uniform" ? Kind::Uniform : Kind::LogUniform;
      d._a = {args[0].get<double>()};
      d._b = {args[1].get<double>()};
    }
  } else if (kind == "uniform_vec" || kind == "log_uniform_vec") {
    ok = args.size() == 3 && number(0) && number(1) && count(2);
    if (ok) {
      auto const n = static_cast<std::size_t>(args[2].get<double>());
      d._kind = kind == "uniform_vec" ? Kind::Uniform : Kind::LogUniform;
      d._scalar = false;
      d._a = repeat(args[0].get<double>(), n);
      d._b = repeat(args[1].get<double>(), n);
    }
  } else if (kind == "uniform_box" || kind == "gaussian_vec") {
    ok = args.size() == 2 && ReadNumbers(args[0], d._a) && ReadNumbers(args[1], d._b) &&
        d._a.size() == d._b.size();
    d._kind = kind == "uniform_box" ? Kind::Uniform : Kind::Gaussian;
    d._scalar = false;
  } else if (kind == "gaussian") {
    ok = args.size() == 2 && number(0) && number(1);
    if (ok) {
      d._kind = Kind::Gaussian;
      d._a = {args[0].get<double>()};
      d._b = {args[1].get<double>()};
    }
  } else if (kind == "uniform_direction") {
    ok = args.size() == 2 && number(0) && number(1);
    if (ok) {
      d._kind = Kind::UniformDirection;
      d._scalar = false;
      d._a = repeat(args[0].get<double>(), 3);
      d._b = repeat(args[1].get<double>(), 3);
    }
  } else if (kind == "uniform_int") {
    auto const integer = [&](std::size_t i) {
      return number(i) && args[i].get<double>() == std::floor(args[i].get<double>());
    };
    ok = args.size() == 2 && integer(0) && integer(1);
    if (ok) {
      d._kind = Kind::UniformInt;
      d._a = {args[0].get<double>()};
      d._b = {args[1].get<double>()};
    }
  } else if (kind == "constant") {
    ok = args.size() == 1 && number(0);
    if (ok) {
      d._kind = Kind::Constant;
      d._a = {args[0].get<double>()};
      d._b = {args[0].get<double>()};
    }
  } else {
    if (unknown != nullptr) {
      *unknown = kind;
    }
    MOCHI_ERROR_SET(error, "DR distribution: unknown kind");
    return {};
  }
  MOCHI_ERROR_IF(!ok, error, "DR distribution: wrong arguments for its kind");
  MOCHI_ERROR_IF(
      d._clipSigma != std::numeric_limits<double>::infinity() &&
          (d._kind != Kind::Gaussian || !(d._clipSigma > 0.0)),
      error,
      "DR distribution: clipSigma bounds a gaussian's draws, and must be positive");
  MOCHI_ERROR_RETURN(error, {});

  bool const integerPower = d._power == std::floor(d._power);
  for (std::size_t i = 0; i < d._a.size(); ++i) {
    double const a = d._a[i];
    double const b = d._b[i];
    switch (d._kind) {
      case Kind::Uniform:
        MOCHI_ERROR_IF(a > b, error, "DR distribution: a uniform range has lo > hi");
        MOCHI_ERROR_IF(
            !integerPower && a < 0.0,
            error,
            "DR distribution: a fractional power needs non-negative draws");
        break;
      case Kind::LogUniform:
        MOCHI_ERROR_IF(
            !(0.0 < a && a <= b), error, "DR distribution: a log-uniform range needs 0 < lo <= hi");
        break;
      case Kind::Gaussian:
        MOCHI_ERROR_IF(b < 0.0, error, "DR distribution: a gaussian std is negative");
        MOCHI_ERROR_IF(
            !integerPower || d._power < 0.0,
            error,
            "DR distribution: a gaussian's power must be a non-negative integer");
        break;
      case Kind::UniformDirection:
        MOCHI_ERROR_IF(
            !(0.0 <= a && a <= b) || d._power != 1.0,
            error,
            "DR distribution: a uniform_direction's lengths need 0 <= lo <= hi, and no power");
        break;
      case Kind::UniformInt:
        MOCHI_ERROR_IF(a > b, error, "DR distribution: a uniform_int range has lo > hi");
        [[fallthrough]];
      case Kind::Constant:
        MOCHI_ERROR_IF(
            !integerPower && a < 0.0,
            error,
            "DR distribution: a fractional power needs non-negative draws");
        break;
    }
    MOCHI_ERROR_IF(
        d._power < 0.0 && d._kind != Kind::LogUniform && a <= 0.0 && 0.0 <= b,
        error,
        "DR distribution: a negative power needs draws that exclude 0");
  }
  MOCHI_ERROR_RETURN(error, {});
  return d;
}

int32_t Distribution::Width() const {
  return static_cast<int32_t>(_a.size());
}

bool Distribution::IsScalar() const {
  return _scalar;
}

namespace {

/* A direction uniform on the sphere times a length uniform in [lo, hi]: three normal draws scaled
   to unit length, then the length. */
void SampleDirection(uint64_t& state, double lo, double hi, Span<real> out) {
  std::array<double, 3> normal{};
  double norm = 0.0;
  while (norm == 0.0) {
    for (double& component : normal) {
      component = robotics::Normal(state);
    }
    norm = std::hypot(normal[0], normal[1], normal[2]);
  }
  double const length = robotics::Uniform(state, lo, hi);
  for (std::size_t i = 0; i < normal.size(); ++i) {
    out[i] = static_cast<real>(normal[i] / norm * length);
  }
}

} // namespace

bool Distribution::SameDraws(Distribution const& other) const {
  return _kind == other._kind && _scalar == other._scalar && _power == other._power &&
      _clipSigma == other._clipSigma && std::ranges::equal(_a, other._a) &&
      std::ranges::equal(_b, other._b);
}

bool Distribution::IsConstant() const {
  return _kind == Kind::Constant;
}

double Distribution::Largest(int32_t component) const {
  auto const c = static_cast<std::size_t>(component);
  double low = _a[c];
  double high = _b[c];
  switch (_kind) {
    case Kind::Gaussian:
      high = _a[c];
      if (_b[c] > 0.0) {
        if (_clipSigma == std::numeric_limits<double>::infinity()) {
          return std::numeric_limits<double>::infinity();
        }
        low = _a[c] - _clipSigma * _b[c];
        high = _a[c] + _clipSigma * _b[c];
      }
      break;
    case Kind::Constant:
      high = _a[c];
      break;
    case Kind::UniformDirection:
      // Each component of a direction times a length in [lo, hi] lies in [-hi, hi].
      low = -_b[0];
      high = _b[0];
      break;
    case Kind::Uniform:
    case Kind::LogUniform:
    case Kind::UniformInt:
      break;
  }
  // A power of a value in [low, high] is largest at one end.
  return _power == 1.0 ? high : std::fmax(std::pow(low, _power), std::pow(high, _power));
}

void Distribution::Sample(uint64_t subSeed, DynamicArray<real>& out) const {
  uint64_t state = subSeed;
  out.resize(_a.size());
  if (_kind == Kind::UniformDirection) {
    SampleDirection(state, _a[0], _b[0], {out.data(), out.size()});
    return;
  }
  for (std::size_t i = 0; i < _a.size(); ++i) {
    double x = 0.0;
    switch (_kind) {
      case Kind::Uniform:
        x = robotics::Uniform(state, _a[i], _b[i]);
        break;
      case Kind::LogUniform:
        x = std::exp(robotics::Uniform(state, std::log(_a[i]), std::log(_b[i])));
        break;
      case Kind::Gaussian:
        // An infinite clipSigma (none) leaves every normal draw as it is.
        x = _a[i] + _b[i] * std::clamp(robotics::Normal(state), -_clipSigma, _clipSigma);
        break;
      case Kind::UniformInt:
        x = std::min(std::floor(robotics::Uniform(state, _a[i], _b[i] + 1.0)), _b[i]);
        break;
      case Kind::Constant:
        x = _a[i];
        break;
      case Kind::UniformDirection: // drawn whole, above
        break;
    }
    out[i] = static_cast<real>(_power == 1.0 ? x : std::pow(x, _power));
  }
}

/* Entries */

namespace {

/* Parses one entry of the "dr" array; `entry` takes its key and target before any check, and
   `unknown` the unknown name at fault, if any. */
void ParseEntry(picojson::value const& item, Entry& entry, Error& error, std::string& unknown) {
  MOCHI_ERROR_IF(!item.is<picojson::object>(), error, "DR entries: an entry is not an object");
  MOCHI_ERROR_RETURN(error);
  picojson::object const& o = item.get<picojson::object>();
  auto const text = [&](char const* name) -> std::string {
    auto const found = o.find(name);
    return found != o.end() && found->second.is<std::string>() ? found->second.get<std::string>()
                                                               : std::string{};
  };
  std::string const key = text("key");
  std::string const temporal = text("temporal");
  std::string const target = text("target");
  bool const fleet = key.starts_with("dr/fleet/");
  entry.key = DynamicString(key);
  entry.target = DynamicString(target);
  entry.stream = DynamicString(text("stream"));
  for (auto const& [name, value] : o) {
    bool const fleetField = fleet && (name == "field" || name == "operation");
    if (name != "key" && name != "distribution" && name != "temporal" && name != "target" &&
        name != "stream" && !fleetField) {
      unknown = name;
      MOCHI_ERROR_SET(error, "DR entries: an entry has an unknown field");
      return;
    }
  }
  if (fleet) {
    if (o.contains("field")) {
      std::string const field = text("field");
      MOCHI_ERROR_IF(field.empty(), error, "DR entries: fleet entry \"field\" must be non-empty");
      entry.field = DynamicString(field);
    }
    if (o.contains("operation")) {
      std::string const op = text("operation");
      if (op == "abs") {
        entry.operation = Operation::Abs;
      } else if (op == "scale") {
        entry.operation = Operation::Scale;
      } else if (op == "add") {
        entry.operation = Operation::Add;
      } else {
        unknown = op;
        MOCHI_ERROR_SET(error, "DR entries: \"operation\" must be \"abs\", \"scale\" or \"add\"");
        return;
      }
    }
  }
  auto const distribution = o.find("distribution");
  MOCHI_ERROR_IF(key.empty(), error, "DR entries: an entry has no \"key\" string");
  MOCHI_ERROR_IF(
      o.contains("stream") && entry.stream.empty(),
      error,
      "DR entries: an entry's \"stream\" is a non-empty string");
  MOCHI_ERROR_IF(target.empty(), error, "DR entries: an entry has no \"target\" string");
  bool const knownTemporal = temporal == "startup" || temporal == "reset";
  if (!knownTemporal && error.IsOK()) {
    unknown = temporal;
  }
  MOCHI_ERROR_IF(
      !knownTemporal, error, "DR entries: \"temporal\" must be \"startup\" or \"reset\"");
  MOCHI_ERROR_IF(distribution == o.end(), error, "DR entries: an entry has no \"distribution\"");
  MOCHI_ERROR_RETURN(error);
  entry.distribution = Distribution::Parse(distribution->second.serialize(), error, &unknown);
  entry.temporal = temporal == "startup" ? Temporal::Startup : Temporal::Reset;
}

} // namespace

DynamicArray<Entry> ParseEntries(std::string_view json, Error& error, std::string* detail) {
  MOCHI_ERROR_RETURN(error, {});
  picojson::value root;
  std::string parseError;
  picojson::parse(root, json.begin(), json.end(), &parseError);
  MOCHI_ERROR_IF(
      !parseError.empty() || !root.is<picojson::array>(),
      error,
      "DR entries: \"dr\" must be a JSON array");
  MOCHI_ERROR_RETURN(error, {});
  picojson::array const& items = root.get<picojson::array>();
  DynamicArray<Entry> entries;
  for (std::size_t i = 0; i < items.size(); ++i) {
    Entry entry;
    std::string unknown;
    ParseEntry(items[i], entry, error, unknown);
    if (!error.IsOK()) {
      Describe(detail, i, entry.key, entry.target, error, unknown);
      return {};
    }
    entries.push_back(std::move(entry));
  }
  return entries;
}

void NameEntries(Span<Entry> entries) {
  std::map<std::string_view, int> keyed;
  for (Entry const& entry : entries) {
    if (entry.field.empty()) {
      ++keyed[View(entry.key)];
    }
  }
  for (Entry& entry : entries) {
    if (entry.field.empty() && entry.name.empty() && keyed[View(entry.key)] > 1) {
      entry.name =
          DynamicString(std::string{View(entry.key)} + "@" + std::string{View(entry.target)});
    }
  }
}

std::string_view NameOf(Entry const& entry) {
  return entry.name.empty() ? View(entry.key) : View(entry.name);
}

/* Targets */

namespace {

/* Selects the links or joints (`what`) of `articulated` whose names match `glob`, as a `links` or
   `joints` target. */
void SelectArticulatedParts(
    Actor& articulated,
    std::string_view what,
    std::string_view glob,
    Scene& scene,
    Target& target,
    Error& error) {
  target.articulated = &articulated;
  if (what == "links") {
    target.kind = Target::Kind::Links;
    for (ActorHandle const handle : articulated.GetNestedLinkActors(error)) {
      Actor* const link = scene.GetActor(handle);
      if (link != nullptr && GlobMatch(glob, LinkName(*link))) {
        target.actors.push_back(link);
      }
    }
    MOCHI_ERROR_IF(target.actors.empty(), error, "DR target: a links selector selects nothing");
    return;
  }
  target.kind = Target::Kind::Joints;
  ArticulatedShapeInfo const info = articulated.GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error);
  for (std::size_t j = 0; j < info.jointNames.size(); ++j) {
    ArticulatedDofInfo const& dofs = info.dofInfo[j];
    if (dofs.transSize + dofs.rotSize > 0 &&
        GlobMatch(glob, std::string_view{info.jointNames[j]})) {
      target.joints.push_back(static_cast<int32_t>(j));
      for (int32_t d = 0; d < dofs.transSize + dofs.rotSize; ++d) {
        target.dofs.push_back(dofs.offset + d);
      }
    }
  }
  MOCHI_ERROR_IF(target.dofs.empty(), error, "DR target: a joints selector selects nothing");
}

Target ResolveTarget(
    std::string_view selector,
    BotScene const& world,
    HostLookup const& hosts,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  Scene* const scene = world.GetScene();
  RoboticsContext const* const robotics = world.GetRoboticsContext();
  if (scene == nullptr || robotics == nullptr) {
    MOCHI_ERROR_SET(error, "DR target: the bot scene has no scene");
    return {};
  }
  Target target;
  target.scene = scene;
  target.selector = selector;
  Selector const parsed = ParseSelector(selector);
  auto const forEachSpawnInstance = [&](std::string_view logicalName, auto&& fn) -> std::size_t {
    std::size_t poolCount = 0;
    for (std::size_t k = 0;; ++k) {
      std::string const poolName = std::string(logicalName) + "__pool_" + std::to_string(k);
      Span<ActorHandle const> const poolHandles = world.GetPrefabInstanceActors(poolName);
      if (poolHandles.empty()) {
        break;
      }
      ++poolCount;
      if (!fn(poolHandles, poolCount)) {
        return poolCount;
      }
    }
    if (poolCount == 0) {
      Span<ActorHandle const> const handles = world.GetPrefabInstanceActors(logicalName);
      if (!handles.empty()) {
        (void)fn(handles, 0);
      }
    }
    return poolCount;
  };
  if (void* const host = hosts ? hosts(selector) : nullptr) {
    target.kind = Target::Kind::Host;
    target.host = host;
  } else if (selector == "scene") {
    target.kind = Target::Kind::Scene;
  } else if (parsed.root == "filter") {
    target.kind = Target::Kind::Filter;
  } else if (parsed.root == "pair") {
    target.kind = Target::Kind::Pairs;
    std::size_t const bar = parsed.glob.find('|');
    if (bar == std::string_view::npos) {
      MOCHI_ERROR_SET(error, "DR target: a pair selector is pair/<selector>|<selector>");
      return {};
    }
    Target const a = ResolveTarget(parsed.glob.substr(0, bar), world, hosts, error);
    Target const b = ResolveTarget(parsed.glob.substr(bar + 1), world, hosts, error);
    MOCHI_ERROR_RETURN(error, {});
    MOCHI_ERROR_IF(
        a.actors.empty() || b.actors.empty(),
        error,
        "DR target: each side of a pair selector selects links, spawns or fixtures");
    MOCHI_ERROR_RETURN(error, {});
    for (Actor* const first : a.actors) {
      for (Actor* const second : b.actors) {
        target.pairs.emplace_back(first, second);
      }
    }
  } else if (parsed.root == "scene") {
    target.kind = Target::Kind::Fixtures;
    std::set<Actor const*> taken;
    for (DynamicString const& name : world.GetPrefabInstanceNames()) {
      forEachSpawnInstance(View(name), [&](Span<ActorHandle const> handles, std::size_t) {
        for (ActorHandle const handle : handles) {
          taken.insert(scene->GetActor(handle));
        }
        return true;
      });
    }
    DynamicArray<Actor*> all(static_cast<std::size_t>(scene->GetNumActors()));
    scene->GetActors({all.data(), all.size()}, error);
    MOCHI_ERROR_RETURN(error, {});
    for (Actor* const actor : all) {
      // The bot scene names its base scene's actors "scene/<name>".
      char const* const raw = actor->GetName();
      std::string_view name = raw != nullptr ? raw : "";
      if (name.starts_with("scene/")) {
        name.remove_prefix(std::string_view{"scene/"}.size());
      }
      if (actor->GetType() == ActorType::Rigid && !actor->IsNestedLinkActor() &&
          !taken.contains(actor) && GlobMatch(parsed.glob, name)) {
        target.actors.push_back(actor);
      }
    }
    MOCHI_ERROR_IF(target.actors.empty(), error, "DR target: a scene selector selects no fixture");
  } else if (parsed.root == "spawn" && !parsed.what.empty()) {
    bool foundArticulated = false;
    auto const selectOne = [&](Span<ActorHandle const> handles) -> bool {
      for (ActorHandle const handle : handles) {
        if (!error.IsOK()) {
          return false;
        }
        Actor* const actor = scene->GetActor(handle);
        if (actor != nullptr && actor->GetType() == ActorType::Articulated) {
          foundArticulated = true;
          std::size_t const actorsBefore = target.actors.size();
          SelectArticulatedParts(*actor, parsed.what, parsed.glob, *scene, target, error);
          if (error.IsOK() && parsed.what == "links" && target.actors.size() == actorsBefore) {
            MOCHI_ERROR_SET(
                error,
                "DR target: spawn/<object>/links/<glob> matched no link on an articulated "
                "candidate");
          }
          return true;
        }
      }
      return false;
    };
    (void)forEachSpawnInstance(
        parsed.bot, [&](Span<ActorHandle const> handles, std::size_t poolCount) -> bool {
          if (parsed.what == "joints" && poolCount > 1) {
            MOCHI_ERROR_SET(
                error,
                "DR target: spawn/<object>/joints/<glob> is unsupported on multi-candidate pooled "
                "PrefabSelection objects (candidates have independent DOF spaces); use per_env "
                "mode");
            return false;
          }
          if (!selectOne(handles) && poolCount > 0) {
            MOCHI_ERROR_SET(
                error,
                "DR target: spawn/<object>/links/<glob> requires every pooled PrefabSelection "
                "candidate to be articulated");
            return false;
          }
          return error.IsOK();
        });
    MOCHI_ERROR_RETURN(error, {});
    MOCHI_ERROR_IF(
        !foundArticulated,
        error,
        "DR target: spawn/<object>/{links,joints}/<glob> names no articulated task object");
    MOCHI_ERROR_RETURN(error, {});
  } else if (parsed.root == "spawn") {
    target.kind = Target::Kind::Spawn;
    for (DynamicString const& name : world.GetPrefabInstanceNames()) {
      if (!GlobMatch(parsed.glob, View(name))) {
        continue;
      }
      forEachSpawnInstance(View(name), [&](Span<ActorHandle const> handles, std::size_t) {
        for (ActorHandle const handle : handles) {
          if (Actor* const actor = scene->GetActor(handle)) {
            target.actors.push_back(actor);
          }
        }
        return true;
      });
    }
    MOCHI_ERROR_IF(target.actors.empty(), error, "DR target: a spawn selector selects nothing");
  } else if (parsed.root == "controller") {
    target.kind = Target::Kind::Controller;
    ControllerHandle const handle = world.GetControllerHandle(parsed.glob);
    ControllerBase* const controller = handle.IsValid() ? robotics->GetController(handle) : nullptr;
    if (controller == nullptr) {
      MOCHI_ERROR_SET(
          error, "DR target: no controller \"<bot>/<name>\" matches a controller selector");
      return {};
    }
    target.controller = controller;
    target.articulated = controller->GetActor();
  } else if (parsed.root == "actuator") {
    target.kind = Target::Kind::Actuator;
    auto const [botName, name] = SplitFirst(parsed.glob);
    Bot const* const bot = world.GetBot(botName);
    DynamicArray<ControllerHandle> const handles =
        bot != nullptr ? bot->GetControllerHandles() : DynamicArray<ControllerHandle>{};
    for (ControllerHandle const handle : handles) {
      ControllerBase* const controller = robotics->GetController(handle);
      auto const* const lab = dynamic_cast<LabJointActuators const*>(controller);
      if (lab == nullptr || target.controller != nullptr) {
        continue;
      }
      picojson::value params;
      std::string const json = lab->GetParamsJson();
      std::string parseError;
      picojson::parse(params, json.begin(), json.end(), &parseError);
      if (!params.is<picojson::object>() || !Member(params, "actuators").is<picojson::array>()) {
        continue;
      }
      for (picojson::value const& actuator : Member(params, "actuators").get<picojson::array>()) {
        if (Member(actuator, "name").is<std::string>() &&
            Member(actuator, "name").get<std::string>() == name) {
          target.controller = controller;
          target.actuator = std::string{name};
          for (picojson::value const& dof : Member(actuator, "dofs").get<picojson::array>()) {
            target.dofs.push_back(static_cast<int32_t>(dof.get<double>()));
          }
        }
      }
    }
    if (target.controller == nullptr) {
      MOCHI_ERROR_SET(
          error, "DR target: no actuator \"<bot>/<name>\" matches an actuator selector");
      return {};
    }
    target.articulated = target.controller->GetActor();
  } else if (parsed.root == "bot") {
    Bot const* const bot = world.GetBot(parsed.bot);
    Actor* const actor = bot != nullptr ? bot->GetArticulatedActor() : nullptr;
    if (actor == nullptr) {
      MOCHI_ERROR_SET(error, "DR target: a bot selector names no bot");
      return {};
    }
    target.bot = bot;
    target.articulated = actor;
    for (ControllerHandle const handle : bot->GetControllerHandles()) {
      if (ControllerBase* const controller = robotics->GetController(handle)) {
        target.controllers.push_back(controller);
      }
    }
    if (parsed.what == "links" || parsed.what == "joints") {
      SelectArticulatedParts(*actor, parsed.what, parsed.glob, *scene, target, error);
    } else if (parsed.what.empty() && parsed.glob.empty()) {
      target.kind = Target::Kind::Bot;
    } else {
      MOCHI_ERROR_SET(
          error, "DR target: a bot selector is bot/<bot> or bot/<bot>/{links,joints}/<glob>");
    }
  } else {
    MOCHI_ERROR_SET(
        error,
        "DR target: a selector is scene or starts with bot/, spawn/, controller/ or actuator/");
  }
  MOCHI_ERROR_RETURN(error, {});
  return target;
}

/* The random stream `entry` draws from (see Entry::stream). */
std::string_view StreamOf(Entry const& entry) {
  return entry.stream.empty() ? NameOf(entry) : View(entry.stream);
}

/* What is wrong with the streams of `entries` (named, see NameEntries): entries that draw from one
   stream with different distributions or temporals, an interval entry on a shared stream, or a
   stream that names a key several entries declare, whose entries draw from their own names; empty
   when nothing is. */
std::string CheckStreams(Span<Entry const> entries) {
  for (std::size_t i = 0; i < entries.size(); ++i) {
    Entry const& entry = entries[i];
    if (entry.stream.empty()) {
      continue;
    }
    for (std::size_t j = 0; j < entries.size(); ++j) {
      Entry const& other = entries[j];
      if (!other.name.empty() && View(other.key) == View(entry.stream)) {
        return "'" + std::string{View(entry.key)} + "' draws from stream '" +
            std::string{View(entry.stream)} +
            "', a key several entries declare: name one of their streams, <key>@<target>";
      }
      if (j == i || StreamOf(other) != StreamOf(entry)) {
        continue;
      }
      if (entry.temporal == Temporal::Interval || other.temporal == Temporal::Interval) {
        return "'" + std::string{View(entry.key)} + "' shares stream '" +
            std::string{StreamOf(entry)} + "' with '" + std::string{View(other.key)} +
            "', and an interval entry draws on its own";
      }
      if (other.temporal != entry.temporal || !other.distribution.SameDraws(entry.distribution)) {
        return "'" + std::string{View(entry.key)} + "' and '" + std::string{View(other.key)} +
            "' share stream '" + std::string{StreamOf(entry)} +
            "' but differ in distribution or temporal";
      }
    }
  }
  return {};
}

} // namespace

DynamicArray<std::pair<Actor*, Actor*>>
ResolvePairs(std::string_view selector, BotScene const& world, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(
      ParseSelector(selector).root != "pair",
      error,
      "DR target: a pair selector is pair/<selector>|<selector>");
  MOCHI_ERROR_RETURN(error, {});
  return ResolveTarget(selector, world, {}, error).pairs;
}

bool NamesLink(std::string_view name) {
  std::size_t const slash = name.find('/');
  return slash != std::string_view::npos && name.substr(slash).starts_with("/links/");
}

DynamicArray<Actor*>
ResolveLinks(std::string_view selector, BotScene const& world, superdex::Error& error) {
  return ResolveTarget(selector, world, {}, error).actors;
}

/* Randomizer */

struct Randomizer::Impl {
  struct Bound {
    /* The entry, a key's field and operation set from its alias. */
    Entry entry;
    FieldFamily const* family = nullptr;
    std::unique_ptr<Applier> applier;
    Actor const* skin = nullptr;
    bool resetApplied = false;
    /* An interval entry's clock: the time left before its next draw [s] and its draws so far. */
    double timeLeft = 0.0;
    uint64_t draws = 0;
  };
  DynamicArray<Bound> bound;
  uint64_t episodeSeed = 0;
  bool hasStartup = false;
  bool hasRandomStartup = false;
  bool bindDone = false;
  bool startupDone = false;
  DREpisode startup;

  /* The value of `entry` in `values`, or null (with a logged detail) when absent or of the wrong
   * width. */
  static DREpisodeEntry const* Value(DREpisode const& values, Entry const& entry) {
    std::string const name{NameOf(entry)};
    DREpisodeEntry const* const value = FindValue(values, name);
    if (value == nullptr) {
      MOCHI_LOG_WARNING("DR: no value for '%s'", name.c_str());
      return nullptr;
    }
    if (static_cast<int32_t>(value->value.size()) != entry.distribution.Width()) {
      MOCHI_LOG_WARNING("DR: the value of '%s' has the wrong width", name.c_str());
      return nullptr;
    }
    return value;
  }

  /* Whether `b` is a startup entry that edits the prefab of task object `object`. */
  static bool EditsObject(Bound const& b, std::string_view object) {
    Selector const selector = ParseSelector(View(b.entry.target));
    return b.family->editObject != nullptr && b.entry.temporal == Temporal::Startup &&
        selector.root == "spawn" && selector.what.empty() && GlobMatch(selector.glob, object);
  }

  /* An interval entry's next interval: its k-th of the episode, uniform in its range. */
  [[nodiscard]] double Interval(Bound const& b) const {
    std::string const stream = std::string{NameOf(b.entry)} + "/interval";
    uint64_t state = Derive(episodeSeed, stream, b.draws);
    return robotics::Uniform(state, b.entry.intervalS[0], b.entry.intervalS[1]);
  }
};

Randomizer::Randomizer(std::unique_ptr<Impl> impl) : _impl{std::move(impl)} {}

Randomizer::~Randomizer() = default;

std::unique_ptr<Randomizer> Randomizer::Create(
    Span<Entry const> entries,
    Span<KeyAlias const> keys,
    Error& error,
    std::string* detail,
    Span<FieldFamily const> families) {
  MOCHI_ERROR_RETURN(error, nullptr);
  auto impl = std::make_unique<Impl>();
  DynamicArray<Entry> named;
  for (Entry const& entry : entries) {
    named.push_back(entry);
  }
  NameEntries({named.data(), named.size()});
  std::set<std::string_view> names;
  for (std::size_t i = 0; i < named.size(); ++i) {
    Entry entry = named[i];
    MOCHI_ERROR_IF(
        !names.insert(NameOf(named[i])).second,
        error,
        "DR: two entries share a name (a key declared twice for one target)");
    if (!error.IsOK()) {
      Describe(detail, i, entry.key, entry.target, error);
      return nullptr;
    }
    impl->hasStartup = impl->hasStartup || entry.temporal == Temporal::Startup;
    impl->hasRandomStartup = impl->hasRandomStartup ||
        (entry.temporal == Temporal::Startup && !entry.distribution.IsConstant());
    if (entry.field.empty()) {
      auto const matches = std::ranges::count_if(keys, [&](KeyAlias const& alias) {
        return GlobMatch(alias.keyPattern, View(entry.key));
      });
      if (matches != 1) {
        MOCHI_LOG_WARNING(
            "DR: key '%s' matches %d registered keys",
            entry.key.c_str(),
            static_cast<int>(matches));
        MOCHI_ERROR_SET(error, "DR: a key matches no registered key, or several");
        Describe(detail, i, entry.key, entry.target, error);
        return nullptr;
      }
      KeyAlias const& alias = *std::ranges::find_if(
          keys, [&](KeyAlias const& a) { return GlobMatch(a.keyPattern, View(entry.key)); });
      entry.field = DynamicString(alias.field);
      entry.operation = alias.operation;
    }
    if (std::string const problem = CheckField(entry, families); !problem.empty()) {
      MOCHI_LOG_WARNING("DR: %s: %s", entry.key.c_str(), problem.c_str());
      MOCHI_ERROR_SET(error, "DR: a field entry names no field of a family");
      Describe(detail, i, entry.key, entry.target, error);
      return nullptr;
    }
    std::string_view const family = FamilyAndPath(entry).first;
    FieldFamily const& found = *std::ranges::find(families, family, &FieldFamily::name);
    impl->bound.push_back({.entry = std::move(entry), .family = &found});
  }
  if (std::string const problem = CheckStreams({named.data(), named.size()}); !problem.empty()) {
    MOCHI_LOG_WARNING("DR: %s", problem.c_str());
    MOCHI_ERROR_SET(error, "DR: entries that share a stream do not draw alike");
    if (detail != nullptr) {
      *detail = problem;
    }
    return nullptr;
  }
  return std::unique_ptr<Randomizer>(new Randomizer(std::move(impl)));
}

namespace {

/* Warns, log only, when `contact.<field>` entry `entry` on links of skinned bot `bot` changes only
   the links: Mochi builds the skin from the bot's prefab, and the skin carries the links' contacts
   with its own ContactParams, which only `skin_contact.<field>` (e.g.
   `dr/robot/skin_friction_scale`) randomizes. Silent when an entry in `skinFields` (bot, field)
   sets the skin's field, and for a startup normalViscousDampingCoefficient, which also damps the
   skin (EditSkinDamping); once per process for each message. */
void WarnSkinMissed(
    Entry const& entry,
    Bot const& bot,
    std::set<std::pair<Bot const*, std::string_view>> const& skinFields) {
  std::string_view const field = FamilyAndPath(entry).second;
  if (skinFields.contains({&bot, field}) ||
      (field == "normalViscousDampingCoefficient" && entry.temporal == Temporal::Startup)) {
    return;
  }
  std::string const path{field};
  std::string const message = std::string{NameOf(entry)} + ": contact." + path +
      " on links of the skinned bot " + bot.GetName() +
      " changes only the links; the skin carries their contacts with its own value, which only "
      "skin_contact." +
      path + " (e.g. dr/robot/skin_friction_scale for the friction) randomizes";
  // Once per process: every env of a lab binds the same entries.
  static std::mutex mutex;
  static std::set<std::string> warned;
  std::scoped_lock const lock{mutex};
  if (warned.insert(message).second) {
    MOCHI_LOG_WARNING("DR: %s", message.c_str());
  }
}

} // namespace

void Randomizer::Bind(BotScene& world, Error& error, std::string* detail, HostLookup const& hosts) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  MOCHI_ERROR_IF(s.bindDone, error, "DR: Bind runs once");
  MOCHI_ERROR_RETURN(error);
  std::set<std::tuple<void const*, std::string_view, int32_t>> written;
  // The `contact.<field>` entries on a skinned bot's links, and the skin_contact fields each bot's
  // entries set, for WarnSkinMissed.
  std::vector<std::pair<std::size_t, Bot const*>> skinnedLinks;
  std::set<std::pair<Bot const*, std::string_view>> skinFields;
  for (std::size_t i = 0; i < s.bound.size(); ++i) {
    Impl::Bound& b = s.bound[i];
    Target const target = ResolveTarget(View(b.entry.target), world, hosts, error);
    if (error.IsOK()) {
      b.applier = b.family->make(b.entry, FamilyAndPath(b.entry).second, target, error);
    }
    if (error.IsOK() && target.kind == Target::Kind::Links && target.bot != nullptr &&
        target.bot->GetBotPrefab().skin) {
      if (b.family->name == "contact" && !target.bot->GetBotPrefab().skin->shapeFile.empty()) {
        skinnedLinks.emplace_back(i, target.bot);
      } else if (b.family->name == "skin_contact") {
        b.skin = target.bot->GetArticulatedActor();
        skinFields.emplace(target.bot, FamilyAndPath(b.entry).second);
      }
    }
    MOCHI_ERROR_IF(b.applier == nullptr, error, "DR: an entry cannot bind to its target");
    if (error.IsOK()) {
      for (Field const& field : b.applier->Writes()) {
        MOCHI_ERROR_IF(
            !written.insert({field.object, field.name, field.index}).second,
            error,
            "DR: two entries write the same field");
      }
    }
    if (!error.IsOK()) {
      Describe(detail, i, b.entry.key, b.entry.target, error);
      return;
    }
  }
  for (auto const& [i, bot] : skinnedLinks) {
    WarnSkinMissed(s.bound[i].entry, *bot, skinFields);
  }
  s.bindDone = true;
}

DREpisode Randomizer::Draw(Temporal temporal, int64_t index, uint64_t episodeSeed) const {
  DREpisode values;
  values.index = index;
  values.episodeSeed = DynamicString(std::to_string(episodeSeed));
  for (Impl::Bound const& b : _impl->bound) {
    Entry const& entry = b.entry;
    if (entry.temporal != temporal) {
      continue;
    }
    DREpisodeEntry value;
    value.key = DynamicString(NameOf(entry));
    value.scalar = entry.distribution.IsScalar();
    entry.distribution.Sample(Derive(episodeSeed, StreamOf(entry)), value.value);
    values.values.push_back(std::move(value));
  }
  return values;
}

bool Randomizer::WroteContact(Actor const* actor, std::string_view field) const {
  for (auto const& b : _impl->bound) {
    if (b.entry.temporal == Temporal::Reset && !b.resetApplied) {
      continue;
    }
    if (b.entry.temporal == Temporal::Interval && b.draws == 0) {
      continue;
    }
    auto const [family, path] = FamilyAndPath(b.entry);
    if (path != field) {
      continue;
    }
    if (family == "skin_contact" && b.skin == actor) {
      return true;
    }
    if (family == "contact" && std::ranges::any_of(b.applier->Writes(), [actor](Field const& f) {
          return f.object == actor;
        })) {
      return true;
    }
  }
  return false;
}

void Randomizer::ApplyStartup(DREpisode const& values, Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  MOCHI_ERROR_IF(!s.bindDone, error, "DR: ApplyStartup needs Bind");
  MOCHI_ERROR_IF(s.startupDone, error, "DR: ApplyStartup runs once");
  MOCHI_ERROR_RETURN(error);
  DREpisode startup;
  startup.index = values.index;
  startup.episodeSeed = values.episodeSeed;
  for (Impl::Bound const& b : s.bound) {
    if (b.entry.temporal != Temporal::Startup) {
      continue;
    }
    DREpisodeEntry const* const value = Impl::Value(values, b.entry);
    MOCHI_ERROR_IF(
        value == nullptr, error, "DR: a startup value is missing or has the wrong width");
    MOCHI_ERROR_RETURN(error);
    startup.values.push_back(*value);
  }
  std::size_t next = 0;
  for (Impl::Bound const& b : s.bound) {
    if (b.entry.temporal == Temporal::Startup) {
      auto const& value = startup.values[next++].value;
      b.applier->Apply({value.data(), value.size()}, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
  s.startup = std::move(startup);
  s.startupDone = true;
}

void Randomizer::ApplyReset(DREpisode const& values, Error& error) {
  ApplyResetKeeping(values, {}, error);
}

void Randomizer::ApplyResetKeeping(
    DREpisode const& values,
    Span<std::string_view const> kept,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  MOCHI_ERROR_IF(!s.bindDone, error, "DR: ApplyReset needs Bind");
  MOCHI_ERROR_IF(s.hasStartup && !s.startupDone, error, "DR: ApplyReset needs ApplyStartup");
  MOCHI_ERROR_RETURN(error);
  std::string_view const seed = View(values.episodeSeed);
  bool const seeded =
      std::from_chars(seed.data(), seed.data() + seed.size(), s.episodeSeed).ec == std::errc{};
  // Every value is checked before any is written.
  DynamicArray<std::pair<Impl::Bound*, DREpisodeEntry const*>> chosen;
  for (Impl::Bound& b : s.bound) {
    if (b.entry.temporal == Temporal::Interval) {
      MOCHI_ERROR_IF(!seeded, error, "DR: interval entries need the episode's seed");
      MOCHI_ERROR_RETURN(error);
      continue;
    }
    if (std::ranges::find(kept, View(b.entry.field)) != kept.end()) {
      continue;
    }
    DREpisodeEntry const* const value = b.entry.temporal == Temporal::Startup
        ? FindValue(s.startup, NameOf(b.entry))
        : Impl::Value(values, b.entry);
    MOCHI_ERROR_IF(value == nullptr, error, "DR: a reset value is missing or has the wrong width");
    MOCHI_ERROR_RETURN(error);
    chosen.push_back({&b, value});
  }
  for (auto const& [b, value] : chosen) {
    b->applier->Apply({value->value.data(), value->value.size()}, error);
    MOCHI_ERROR_RETURN(error);
    b->resetApplied = true;
  }
  for (Impl::Bound& b : s.bound) {
    if (b.entry.temporal == Temporal::Interval) {
      b.applier->Restore(error);
      MOCHI_ERROR_RETURN(error);
      b.draws = 0;
      b.timeLeft = s.Interval(b);
    }
  }
}

void Randomizer::ApplyResetOf(
    DREpisode const& values,
    Span<std::string_view const> only,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  MOCHI_ERROR_IF(!s.bindDone, error, "DR: ApplyResetOf needs Bind");
  MOCHI_ERROR_RETURN(error);
  DynamicArray<std::pair<Impl::Bound*, DREpisodeEntry const*>> chosen;
  for (Impl::Bound& b : s.bound) {
    if (b.entry.temporal != Temporal::Reset ||
        std::ranges::find(only, View(b.entry.field)) == only.end()) {
      continue;
    }
    DREpisodeEntry const* const value = Impl::Value(values, b.entry);
    MOCHI_ERROR_IF(value == nullptr, error, "DR: a reset value is missing or has the wrong width");
    MOCHI_ERROR_RETURN(error);
    chosen.push_back({&b, value});
  }
  for (auto const& [b, value] : chosen) {
    b->applier->Apply({value->value.data(), value->value.size()}, error);
    MOCHI_ERROR_RETURN(error);
    b->resetApplied = true;
  }
}

DynamicArray<DREpisodeEntry> Randomizer::Advance(double dt, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  Impl& s = *_impl;
  DynamicArray<DREpisodeEntry> drawn;
  for (Impl::Bound& b : s.bound) {
    if (b.entry.temporal != Temporal::Interval) {
      continue;
    }
    // As mjlab's event manager: an entry fires once its time is up, within a microsecond.
    b.timeLeft -= dt;
    if (b.timeLeft >= 1e-6) {
      continue;
    }
    DREpisodeEntry value;
    value.key = DynamicString(NameOf(b.entry));
    value.scalar = b.entry.distribution.IsScalar();
    b.entry.distribution.Sample(Derive(s.episodeSeed, NameOf(b.entry), b.draws), value.value);
    b.applier->Apply({value.value.data(), value.value.size()}, error);
    MOCHI_ERROR_RETURN(error, {});
    ++b.draws;
    b.timeLeft = s.Interval(b);
    drawn.push_back(std::move(value));
  }
  return drawn;
}

void Randomizer::EditBotPrefab(
    DREpisode const& startup,
    std::string_view bot,
    BotPrefab& prefab,
    mochi::Context& context,
    Error& error) const {
  for (Impl::Bound const& b : _impl->bound) {
    Selector const selector = ParseSelector(View(b.entry.target));
    if (b.family->editBot == nullptr || b.entry.temporal != Temporal::Startup ||
        selector.root != "bot" || selector.bot != bot || selector.what != "links") {
      continue;
    }
    DREpisodeEntry const* const value = Impl::Value(startup, b.entry);
    MOCHI_ERROR_IF(
        value == nullptr, error, "DR: a startup value is missing or has the wrong width");
    MOCHI_ERROR_RETURN(error);
    b.family->editBot(
        b.entry,
        FamilyAndPath(b.entry).second,
        {value->value.data(), value->value.size()},
        prefab,
        context,
        error);
    MOCHI_ERROR_RETURN(error);
  }
}

void Randomizer::EditObjectPrefab(
    DREpisode const& startup,
    std::string_view object,
    mochi::prefab::ScenePrefab& prefab,
    Error& error) const {
  for (Impl::Bound const& b : _impl->bound) {
    if (!Impl::EditsObject(b, object)) {
      continue;
    }
    DREpisodeEntry const* const value = Impl::Value(startup, b.entry);
    MOCHI_ERROR_IF(
        value == nullptr, error, "DR: a startup value is missing or has the wrong width");
    MOCHI_ERROR_RETURN(error);
    b.family->editObject(
        b.entry,
        FamilyAndPath(b.entry).second,
        {value->value.data(), value->value.size()},
        prefab,
        error);
    MOCHI_ERROR_RETURN(error);
  }
}

bool Randomizer::EditsObject(std::string_view object) const {
  return std::any_of(_impl->bound.begin(), _impl->bound.end(), [object](Impl::Bound const& b) {
    return Impl::EditsObject(b, object);
  });
}

bool Randomizer::HasStartup() const {
  return _impl->hasStartup;
}

bool Randomizer::HasRandomStartup() const {
  return _impl->hasRandomStartup;
}

DREpisode const& Randomizer::Startup() const {
  return _impl->startup;
}

} // namespace superdex::lab::dr
