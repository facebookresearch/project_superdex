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

#include <superdex_robotics/utils/bot_overrides.h>

#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/rigid_body_size.h>

#include <simple_reflection/simple_reflection_path.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <map>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;

using SReflect::ArrayTypeInfo;
using SReflect::CoreType;
using SReflect::FieldTypeInfo;
using SReflect::OptionalTypeInfo;
using SReflect::PathStep;
using SReflect::StructTypeInfo;
using SReflect::TypeInfo;

namespace {

// Reads JSON text with SimpleReflection's parser, as bot files are read (it keeps -0 as -0.0).
bool ParseJson(std::string const& text, picojson::value& out, std::string& problem) {
  std::vector<SReflect::IssueReport> issues;
  if (!SReflect::FromJsonString(out, text, SReflect::DeserializeFlags::Default, &issues)) {
    problem = issues.empty() ? "invalid JSON" : issues.front().ToString();
    return false;
  }
  return true;
}

// Empty text is an absent value and writes as null, like text that is not valid JSON.
class BotJsonValueTypeInfo final : public TypeInfo {
 protected:
  bool IsValidInner(void const* /*src*/, AttributeList const& /*attribs*/) const override {
    return true;
  }
  void SetInner(void const* src, void* dst) const override {
    *static_cast<BotJsonValue*>(dst) = *static_cast<BotJsonValue const*>(src);
  }
  void SerializeInner(void const* src, picojson::value& dst) const override {
    std::string problem;
    if (auto const& text = static_cast<BotJsonValue const*>(src)->text;
        text.empty() || !ParseJson(std::string(text), dst, problem)) {
      dst = {};
    }
  }
  void DeserializeInner(
      picojson::value const& src,
      void* dst,
      SReflect::DeserializeContext& /*context*/) const override {
    static_cast<BotJsonValue*>(dst)->text = DynamicString(src.serialize());
  }
  bool SerializeToBytesInner(void const* src, SReflect::StreamWriter& dst) const override {
    auto const& text = static_cast<BotJsonValue const*>(src)->text;
    return SReflect::GetTypeInfo<DynamicString>().SerializeToBytes(&text, dst);
  }
  bool DeserializeFromBytesInner(SReflect::StreamReader& src, void* dst) const override {
    auto& text = static_cast<BotJsonValue*>(dst)->text;
    return SReflect::GetTypeInfo<DynamicString>().DeserializeFromBytes(src, &text);
  }
  [[nodiscard]] bool IsMemCopySafe() const override {
    return false;
  }
};

// The member key of an object, or null.
picojson::value const& Member(picojson::value const& json, std::string const& key) {
  static picojson::value const s_null;
  return json.contains(key) ? json.get<picojson::object>().at(key) : s_null;
}

std::string Quoted(std::string_view name) {
  return "\"" + std::string(name) + "\"";
}

bool IsIndexStep(PathStep const& step) {
  return !step.isQuoted && step.name.size() > 1 && step.name[0] == '#' &&
      step.name.find_first_not_of("0123456789", 1) == std::string::npos;
}

bool IsGlob(PathStep const& step) {
  return !step.isQuoted && step.name.find_first_of("*?{") != std::string::npos;
}

// Expand the {a,b} groups (not nested) of a glob into its patterns, or say why it is invalid.
DynamicArray<std::string> ExpandGlob(std::string_view glob, std::string& problem) {
  DynamicArray<std::string> patterns(1);
  if (isize(glob) > kMaxOverrideGlobBytes) {
    problem = "a glob is at most " + std::to_string(kMaxOverrideGlobBytes) + " bytes";
    return {};
  }
  for (size_t i = 0; i < glob.size();) {
    size_t const open = glob.find_first_of("{}", i);
    for (auto& pattern : patterns) {
      pattern += glob.substr(i, open - i);
    }
    if (open == std::string_view::npos) {
      break;
    }
    size_t const close = glob.find('}', open);
    std::string_view const body = glob.substr(open + 1, close - open - 1);
    if (glob[open] == '}' || close == std::string_view::npos ||
        body.find('{') != std::string_view::npos) {
      problem = "invalid glob: unmatched brace";
      return {};
    }
    DynamicArray<std::string> expanded;
    for (auto const& pattern : patterns) {
      for (size_t start = 0, comma = 0; comma != std::string_view::npos; start = comma + 1) {
        comma = body.find(',', start);
        expanded.push_back(pattern + std::string(body.substr(start, comma - start)));
      }
    }
    if (isize(expanded) > kMaxOverrideGlobAlternatives) {
      problem =
          "a glob has at most " + std::to_string(kMaxOverrideGlobAlternatives) + " alternatives";
      return {};
    }
    patterns = std::move(expanded);
    i = close + 1;
  }
  return patterns;
}

// '*' and '?' wildcards, backtracking only to the last '*': at most pattern x name steps.
bool WildcardMatch(std::string_view pattern, std::string_view name) {
  size_t p = 0;
  size_t n = 0;
  size_t star = std::string_view::npos;
  size_t mark = 0;
  while (n < name.size()) {
    if (p < pattern.size() && pattern[p] == '*') {
      star = p++;
      mark = n;
    } else if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == name[n])) {
      ++p;
      ++n;
    } else if (star != std::string_view::npos) {
      p = star + 1;
      n = ++mark;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') {
    ++p;
  }
  return p == pattern.size();
}

bool GlobMatch(DynamicArray<std::string> const& patterns, std::string_view name) {
  return !name.empty() && std::ranges::any_of(patterns, [&](auto const& pattern) {
    return WildcardMatch(pattern, name);
  });
}

size_t EditDistance(std::string_view a, std::string_view b) {
  DynamicArray<size_t> row(b.size() + 1);
  std::iota(row.begin(), row.end(), size_t{0});
  for (size_t i = 1; i <= a.size(); ++i) {
    size_t diagonal = row[0];
    row[0] = i;
    for (size_t j = 1; j <= b.size(); ++j) {
      size_t const above = row[j];
      row[j] = std::min({row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] != b[j - 1] ? 1 : 0)});
      diagonal = above;
    }
  }
  return row[b.size()];
}

// Up to three candidates within edit distance 2 of name, closest first, then ones ending with a
// name of 4 or more characters (a prefixed name, e.g. "fr3_link8" for "link8").
std::string SuggestNames(std::string_view name, DynamicArray<std::string> const& candidates) {
  DynamicArray<std::pair<size_t, std::string_view>> similar;
  for (auto const& candidate : candidates) {
    size_t const distance = EditDistance(name, candidate);
    if (distance <= 2 || (name.size() >= 4 && std::string_view(candidate).ends_with(name))) {
      similar.emplace_back(std::min<size_t>(distance, 3), candidate);
    }
  }
  std::ranges::sort(similar);
  std::string hint;
  for (size_t i = 0; i < std::min<size_t>(similar.size(), 3); ++i) {
    hint += (i == 0 ? "did you mean " : ", ") + Quoted(similar[i].second);
  }
  return hint;
}

FieldTypeInfo const* FindMember(StructTypeInfo const& type, std::string_view name) {
  if (auto const* field = type.FindField(name)) {
    return field;
  }
  for (FieldTypeInfo const* field : type._fields) {
    auto const* previous = field->GetAttribute<SReflect::Attribute_PreviouslyKnownAs>();
    if (previous != nullptr &&
        std::ranges::find(previous->_previousNames, name) != previous->_previousNames.end()) {
      return field;
    }
  }
  return nullptr;
}

// The value an optional or variant holds (null if empty/valueless), and its type.
void const* Unwrap(TypeInfo const*& type, void const* value) {
  while (value != nullptr) {
    if (type->_coreType == CoreType::CT_optional) {
      auto const& optional = static_cast<OptionalTypeInfo const&>(*type);
      value = optional.GetOptionalValue(value);
      type = optional._innerTypeInfo;
    } else if (type->_coreType == CoreType::CT_variant) {
      auto const& variant = static_cast<SReflect::VariantTypeInfo const&>(*type);
      size_t const index = variant.GetInnerTypeIndex(value);
      if (index >= variant._innerTypes.size()) {
        return nullptr;
      }
      value = variant.GetInnerObject(value);
      type = variant._innerTypes[index];
    } else {
      break;
    }
  }
  return value;
}

ArrayTypeInfo const* AsKeyedArray(TypeInfo const& type) {
  auto const* array =
      type._coreType == CoreType::CT_array ? static_cast<ArrayTypeInfo const*>(&type) : nullptr;
  return array && array->CanResize() && SReflect::GetArrayKey(*array) ? array : nullptr;
}

SReflect::MapTypeInfo const* AsStringMap(TypeInfo const& type) {
  auto const* map = type._coreType == CoreType::CT_map
      ? static_cast<SReflect::MapTypeInfo const*>(&type)
      : nullptr;
  return map && map->_keyTypeInfo->_coreType == CoreType::CT_string ? map : nullptr;
}

template <typename Attribute>
bool Has(FieldTypeInfo const* field) {
  return field != nullptr && field->HasAttribute<Attribute>();
}

bool IsInsertable(FieldTypeInfo const* field) {
  return Has<attribute::OverrideInsertable>(field);
}

bool IsPairKeyed(FieldTypeInfo const* field) {
  return Has<attribute::OverridePairKeyed>(field);
}

// The canonical key of a contact pair: its parties sorted.
std::string PairKey(std::string a, std::string b) {
  return a < b ? a + "|" + b : b + "|" + a;
}

using Keys = DynamicArray<std::string>;

bool IsPrefix(Keys const& prefix, Keys const& keys) {
  return prefix.size() <= keys.size() && std::equal(prefix.begin(), prefix.end(), keys.begin());
}

// The name of Struct's field that holds a T, for paths the checks build.
template <typename Struct, typename T>
std::string FieldName() {
  for (FieldTypeInfo const* field :
       static_cast<StructTypeInfo const&>(SReflect::GetTypeInfo<Struct>())._fields) {
    if (field->_innerTypeInfo == &SReflect::GetTypeInfo<T>()) {
      return field->_name;
    }
  }
  return {};
}

size_t DofCount(BotPoseByJoint const& pose, std::string const& joint) {
  auto const found = pose.find(joint);
  return found == pose.end() ? 0 : found->second.size();
}

// RebuildBotData's layout.
bool IsRebuilt(BotPrefab const& bot) {
  size_t dofs = 0;
  for (auto const& joint : bot.joints) {
    dofs += GetBotJointNumDofs(joint.type);
  }
  return bot.defaultPose.size() == dofs && bot._dofIndices.size() == dofs &&
      std::ranges::all_of(bot._dofIndices, [&](int j) { return j >= 0 && j < isize(bot.joints); });
}

// Every sensor, as "<link>/<sensor>".
std::set<std::string> SensorNames(BotPrefab const& bot) {
  std::set<std::string> names;
  for (auto const& link : bot.links) {
    for (auto const& sensor : link.sensors) {
      names.insert(std::string(link.name) + "/" + std::string(sensor.name));
    }
  }
  return names;
}

std::string FormatKeys(Keys const& keys) {
  std::string path;
  for (auto const& key : keys) {
    path += (path.empty() ? "" : "/") + SReflect::QuotePathStep(key);
  }
  return path;
}

// Elements of a keyed array whose key is key.
size_t CountKey(ArrayTypeInfo const& array, void const* value, std::string const& key) {
  size_t count = 0;
  for (size_t i = 0; i < array.GetNumElements(value); ++i) {
    count += SReflect::GetArrayElementKey(array, value, i) == key ? 1 : 0;
  }
  return count;
}

// Call visit with every value in json and the type and field that hold it, through structs,
// arrays and optionals. Stops when visit returns false.
template <typename Visit>
bool WalkJson(
    TypeInfo const& type,
    FieldTypeInfo const* field,
    picojson::value& json,
    Visit& visit) {
  TypeInfo const* inner = &type;
  while (inner->_coreType == CoreType::CT_optional && !json.is<picojson::null>()) {
    inner = static_cast<OptionalTypeInfo const*>(inner)->_innerTypeInfo;
  }
  if (!visit(*inner, field, json)) {
    return false;
  } else if (inner->_coreType == CoreType::CT_struct && json.is<picojson::object>()) {
    auto const& structType = static_cast<StructTypeInfo const&>(*inner);
    for (auto& [name, member] : json.get<picojson::object>()) {
      auto const* memberField = FindMember(structType, name);
      if (memberField && !WalkJson(*memberField->_innerTypeInfo, memberField, member, visit)) {
        return false;
      }
    }
  } else if (inner->_coreType == CoreType::CT_variant && json.is<picojson::object>()) {
    auto& obj = json.get<picojson::object>();
    if (obj.size() == 1) {
      auto const& variant = static_cast<SReflect::VariantTypeInfo const&>(*inner);
      auto const& [altName, altVal] = *obj.begin();
      for (TypeInfo const* altType : variant._innerTypes) {
        if (std::string_view(altType->_name) == altName) {
          return WalkJson(*altType, field, obj.begin()->second, visit);
        }
      }
    }
  } else if (inner->_coreType == CoreType::CT_array && json.is<picojson::array>()) {
    for (auto& element : json.get<picojson::array>()) {
      if (!WalkJson(
              *static_cast<ArrayTypeInfo const*>(inner)->_innerTypeInfo, field, element, visit)) {
        return false;
      }
    }
  } else if (inner->_coreType == CoreType::CT_map && json.is<picojson::object>()) {
    auto const& map = static_cast<SReflect::MapTypeInfo const&>(*inner);
    for (auto& [_, element] : json.get<picojson::object>()) {
      if (!WalkJson(*map._valueTypeInfo, field, element, visit)) {
        return false;
      }
    }
  } else if (inner->_coreType == CoreType::CT_variant && json.is<picojson::object>()) {
    auto const& var = static_cast<SReflect::VariantTypeInfo const&>(*inner);
    auto& obj = json.get<picojson::object>();
    if (obj.size() == 1) {
      auto it = obj.begin();
      for (TypeInfo const* alt : var._innerTypes) {
        if (alt != nullptr && alt->_name == it->first) {
          return WalkJson(*alt, nullptr, it->second, visit);
        }
      }
    }
  }
  return true;
}

// The file path a JSON value holds, if its field is a FilePath and it is not inline JSON.
std::string const*
FilePathIn(TypeInfo const& type, FieldTypeInfo const* field, picojson::value const& json) {
  auto const* filePath = field ? field->GetAttribute<mochi::attribute::FilePath>() : nullptr;
  bool const isPath = filePath && type._coreType == CoreType::CT_string && json.is<std::string>() &&
      !json.get<std::string>().empty() &&
      !(filePath->_allowsInlineJson && IsInlineJson(json.get<std::string>()));
  return isPath ? &json.get<std::string>() : nullptr;
}

// Parses an entry's value into value and calls rewrite with each file path it names, typed from
// the entry's path alone; a non-empty result replaces the path. Returns whether one was replaced.
template <typename Rewrite>
bool WalkOverrideFilePaths(
    BotOverrideEntry const& entry,
    TypeInfo const& rootType,
    picojson::value& value,
    Rewrite const& rewrite) {
  std::vector<PathStep> steps;
  std::string problem;
  if (entry.op == BotOverrideOp::Remove || entry.value.text.empty() ||
      !SReflect::ParsePath(entry.at, steps) ||
      !ParseJson(std::string(entry.value.text), value, problem)) {
    return false;
  }
  if (steps.empty()) {
    return false;
  }
  // Fields by name or alias, keyed elements by any key (quoted keys with '/' included).
  TypeInfo const* type = &rootType;
  StructTypeInfo const* owner = nullptr;
  FieldTypeInfo const* field = nullptr;
  for (PathStep const& step : steps) {
    while (type->_coreType == CoreType::CT_optional) {
      type = static_cast<OptionalTypeInfo const*>(type)->_innerTypeInfo;
    }
    if (type->_coreType == CoreType::CT_struct) {
      owner = static_cast<StructTypeInfo const*>(type);
      field = FindMember(*owner, step.name);
      if (field == nullptr) {
        return false;
      }
      type = field->_innerTypeInfo;
    } else if (type->_coreType == CoreType::CT_array) {
      type = static_cast<ArrayTypeInfo const*>(type)->_innerTypeInfo;
    } else if (type->_coreType == CoreType::CT_map) {
      type = static_cast<SReflect::MapTypeInfo const*>(type)->_valueTypeInfo;
    } else if (type->_coreType == CoreType::CT_variant) {
      auto const* var = static_cast<SReflect::VariantTypeInfo const*>(type);
      TypeInfo const* next = nullptr;
      for (TypeInfo const* alt : var->_innerTypes) {
        if (alt != nullptr && alt->_name == step.name) {
          next = alt;
          break;
        }
      }
      if (next == nullptr) {
        return false;
      }
      type = next;
    } else {
      return false;
    }
  }
  if (field == nullptr || type == nullptr || owner == nullptr) {
    return false;
  }
  bool rewritten = false;
  auto visit =
      [&](TypeInfo const& valueType, FieldTypeInfo const* valueField, picojson::value& json) {
        if (valueField != nullptr) {
          if (std::string const* path = FilePathIn(valueType, valueField, json)) {
            if (std::string replacement = rewrite(*path, *valueField); !replacement.empty()) {
              json = picojson::value(replacement);
              rewritten = true;
            }
          }
        }
        return true;
      };
  WalkJson(*type, field, value, visit);
  return rewritten;
}

// One edit at a path of canonical step names (JSON field names and element keys).
struct Edit {
  int entry = 0;
  BotOverrideOp op = BotOverrideOp::Set;
  Keys keys;
  picojson::value value;
  bool glob = false;
  std::optional<DynamicArray<real>> pose; // A joint's default pose.
  std::string pair; // The contact pair the edit is in, if any.
  bool dropped = false; // Not applied: a literal shadows this glob edit, or the pose does not fit.
};

// Owning copy of any reflected root type using SReflect::TypeInfo copy/destroy hooks.
struct TypeErasedCopy {
  TypeInfo const& type;
  void* ptr = nullptr;

  TypeErasedCopy(TypeInfo const& t, void const* src) : type(t) {
    MOCHI_ASSERT(t._constructInPlaceByCopy != nullptr && t._destructInPlace != nullptr);
    ptr = ::operator new(t._sizeInBytes, std::align_val_t{t._alignment});
    t._constructInPlaceByCopy(ptr, src);
  }

  ~TypeErasedCopy() {
    if (ptr != nullptr) {
      type._destructInPlace(ptr);
      ::operator delete(ptr, std::align_val_t{type._alignment});
    }
  }

  TypeErasedCopy(TypeErasedCopy const&) = delete;
  TypeErasedCopy& operator=(TypeErasedCopy const&) = delete;
  TypeErasedCopy(TypeErasedCopy&&) = delete;
  TypeErasedCopy& operator=(TypeErasedCopy&&) = delete;

  // Commit or roll back without destroying dst before a potentially throwing copy: move-assigns
  // known root types directly (avoiding a second deep copy) and falls back to reflected in-place
  // Set for other reflected roots.
  void MoveOrCopyTo(void* dst) {
    if (&type == &SReflect::GetTypeInfo<BotPrefab>()) {
      *static_cast<BotPrefab*>(dst) = std::move(*static_cast<BotPrefab*>(ptr));
      return;
    }
    if (&type == &SReflect::GetTypeInfo<BotScenePrefab>()) {
      *static_cast<BotScenePrefab*>(dst) = std::move(*static_cast<BotScenePrefab*>(ptr));
      return;
    }
    type.Set(ptr, dst);
  }
};

// Plans every entry into edits against any reflected root before the block, then applies them to a
// copy. Bot-specific hooks (RebuildBotData, defaultPose/<joint>, contact pairs, IndexRef names,
// fit provenance) run only when bot != nullptr.
class OverrideBlock {
 public:
  // Generic reflected root constructor (scenes, prefabs, labs, or any reflected struct).
  OverrideBlock(
      void const* root,
      void* target,
      TypeInfo const& rootType,
      Span<BotOverrideEntry const> entries,
      std::string_view file,
      ComposeBotResults& out,
      OverrideOptions const& options = {})
      : _root(root),
        _target(target),
        _rootType(rootType),
        _entries(entries),
        _file(file),
        _out(out),
        _options(options) {}

  // BotPrefab constructor (enables bot-specific hooks on top of the same engine).
  OverrideBlock(
      BotPrefab const& bot,
      BotPrefab* target,
      Span<BotOverrideEntry const> entries,
      std::string_view file,
      Span<BotContactOverride const> legacyContactOverrides,
      ComposeBotResults& out,
      bool replacementsHandled = false,
      BotFitProvenance const* fit = nullptr,
      Span<DynamicString const> declaredAbstractPaths = {},
      Span<DynamicString const> unsatisfiedAbstractPaths = {},
      bool allowPreResolvedFilePaths = false)
      : _root(&bot),
        _target(target),
        _rootType(SReflect::GetTypeInfo<BotPrefab>()),
        _bot(&bot),
        _entries(entries),
        _file(file),
        _legacy(legacyContactOverrides),
        _out(out),
        _fit(fit),
        _declaredAbstractPaths(declaredAbstractPaths),
        _unsatisfiedAbstractPaths(unsatisfiedAbstractPaths),
        _options(OverrideOptions{.callerHandlesReplace = replacementsHandled}),
        _allowPreResolvedFilePaths(allowPreResolvedFilePaths),
        _replacementsHandled(replacementsHandled) {}

  static bool IsPathUnderAbstractSet(std::string_view path, Span<DynamicString const> abstractSet) {
    for (DynamicString const& absPath : abstractSet) {
      if (IsPathAtOrUnder(path, std::string_view(absPath.c_str(), absPath.size()))) {
        return true;
      }
    }
    return false;
  }

  void Run() {
    _out.overrideEntries.clear();
    _out.overrideEntries.resize(_entries.size());
    _steps.resize(_entries.size());
    for (int i = 0; i < isize(_entries); ++i) {
      _out.overrideEntries[i].status =
          _entries[i].enabled ? BotOverrideStatus::Applied : BotOverrideStatus::Disabled;
    }
    if (isize(_entries) > kMaxOverrideEntries) {
      return FailBlock(
          "an Override has at most " + std::to_string(kMaxOverrideEntries) + " entries");
    } else if (_root == nullptr || _target == nullptr) {
      return FailBlock("override root is null");
    } else if (
        _rootType._constructInPlaceByCopy == nullptr || _rootType._destructInPlace == nullptr) {
      return FailBlock("override root type is not copyable via reflection");
    } else if (_bot != nullptr && !IsRebuilt(*_bot)) {
      return FailBlock("the bot is not rebuilt (see RebuildBotData)");
    }
    if (_bot != nullptr && _fit != nullptr) {
      if (_fit->method.empty() || _fit->baseHash.empty()) {
        return FailBlock("fit override requires non-empty fit.method and fit.baseHash");
      }
      Error hashErr;
      DynamicArray<std::string> absStrs;
      absStrs.reserve(_declaredAbstractPaths.size());
      for (DynamicString const& p : _declaredAbstractPaths) {
        absStrs.emplace_back(p.c_str(), p.size());
      }
      DynamicString const actualHash = ComputePhysicsBotHash(*_bot, absStrs, hashErr);
      if (!hashErr.IsOK()) {
        return FailBlock(
            std::string("failed to compute physics baseHash: ") + hashErr.GetDescription());
      }
      if (actualHash != _fit->baseHash) {
        return FailBlock(
            "fit baseHash mismatch: fit expects " + Quoted(std::string(_fit->baseHash)) +
            ", base bot physics hash is " + Quoted(std::string(actualHash)));
      }
    }
    if (_bot != nullptr) {
      _pose = GetBotPoseByJoint(*_bot);
    }
    for (int i = 0; i < isize(_entries) && !Stopped(); ++i) {
      PlanEntry(i);
    }
    if (_bot != nullptr && _fit != nullptr) {
      std::vector<int> editCountByEntry(_entries.size(), 0);
      for (Edit const& edit : _edits) {
        if (EntryFailed(edit.entry)) {
          continue;
        }
        ++editCountByEntry[static_cast<size_t>(edit.entry)];
        std::string const path = FormatKeys(edit.keys);
        if (edit.op != BotOverrideOp::Set || edit.pose.has_value() || !edit.pair.empty() ||
            !IsPathUnderAbstractSet(path, _unsatisfiedAbstractPaths)) {
          FailEntry(
              edit.entry,
              -1,
              "fit override may only set unsatisfied abstract paths of its base: " + Quoted(path) +
                  " is not an unsatisfied abstract path");
        } else if (edit.value.is<picojson::null>()) {
          FailEntry(
              edit.entry,
              -1,
              "fit override entry cannot set abstract path " + Quoted(path) +
                  " to null (must supply a concrete value)");
        }
      }
      // Reject no-op fit entries (e.g. `{"at": "joints/j1", "value": {}}`) and empty fit blocks.
      int activeFitEntries = 0;
      for (int i = 0; i < isize(_entries); ++i) {
        if (_entries[i].enabled && _entries[i].replace.empty() && !EntryFailed(i)) {
          ++activeFitEntries;
          if (editCountByEntry[static_cast<size_t>(i)] == 0) {
            FailEntry(i, -1, "fit override entry sets no fields");
          }
        }
      }
      if (activeFitEntries == 0 && !Stopped()) {
        return FailBlock("fit override block must contain at least one enabled entry");
      }
    }
    CheckDangling();
    if (_bot != nullptr) {
      CheckLegacyPairs();
    }
    _order.resize(_edits.size());
    std::iota(_order.begin(), _order.end(), size_t{0});
    std::ranges::sort(_order, [&](size_t a, size_t b) {
      return _edits[a].keys == _edits[b].keys
          ? _edits[a].entry < _edits[b].entry
          : std::ranges::lexicographical_compare(_edits[a].keys, _edits[b].keys);
    });
    // A failure while applying can be caused by another entry, so report mode applies the block
    // again without the entries a pass rejects, until a pass rejects none.
    size_t const plannedIssues = _out.issues.size();
    DynamicArray<BotOverrideEntryResult> start = _out.overrideEntries;
    auto const failed = [](auto const& results, int i) {
      return results[i].status == BotOverrideStatus::Failed;
    };
    for (bool rejected = true; rejected && !Stopped();) {
      auto* const kept = std::remove_if(
          _out.issues.begin() + plannedIssues,
          _out.issues.end(),
          [&](BotComposeIssue const& issue) {
            return issue.entry >= 0 && !failed(start, issue.entry);
          });
      _out.issues.resize(kept - _out.issues.begin());
      _out.overrideEntries = start;
      for (Edit& edit : _edits) {
        edit.dropped = false;
      }
      TypeErasedCopy work(_rootType, _root);
      ResolveOverlaps(/*pose=*/false);
      auto const beforeApply = _out.overrideEntries;
      if (!Apply(work.ptr)) {
        return;
      }
      _applied = _out.overrideEntries;
      size_t const issuesBeforeChecks = _out.issues.size();
      if (_bot != nullptr) {
        CheckResult(*static_cast<BotPrefab const*>(work.ptr));
      }
      if (_blockFailed) {
        return;
      }
      // When the checks fail entries, reject those but not what failed while applying: the
      // rejected changes may be its cause.
      bool const checksFailed = _out.issues.size() != issuesBeforeChecks;
      rejected = false;
      for (int i = 0; i < isize(_entries); ++i) {
        if (!failed(start, i) && failed(_out.overrideEntries, i) &&
            (failed(beforeApply, i) || !checksFailed || !failed(_applied, i))) {
          start[i].status = BotOverrideStatus::Failed;
          rejected = true;
        }
      }
      if (!rejected) {
        WarnAfterCommit(work.ptr);
        work.MoveOrCopyTo(_target);
      }
    }
  }

  // The concrete paths the one entry targets, as planning resolves them (see
  // ResolveBotOverrideTargets).
  DynamicArray<std::string> Targets(std::string& problem) {
    if (_bot != nullptr && !IsRebuilt(*_bot)) {
      problem = "the bot is not rebuilt (see RebuildBotData)";
      return {};
    }
    _out.overrideEntries.resize(1);
    _steps.resize(1);
    PlanEntry(0);
    auto const error =
        std::ranges::find(_out.issues, BotComposeSeverity::Error, &BotComposeIssue::severity);
    problem = error != _out.issues.end() ? std::string(error->message)
        : !_dangling.empty()             ? _dangling.front().message
                                         : "";
    bool const posed = _bot != nullptr &&
        std::ranges::any_of(_edits, [](Edit const& edit) { return edit.pose.has_value(); });
    BotPoseByJoint const pose = posed ? GetBotPoseByJoint(*_bot) : BotPoseByJoint();
    std::set<std::string> paths;
    for (Edit const& edit : _edits) {
      size_t const dofs = edit.pose ? DofCount(pose, edit.keys.back()) : 0;
      if (!edit.pose || (dofs > 0 && dofs == edit.pose->size())) {
        paths.insert(FormatKeys(edit.keys));
      } else if (!edit.glob && problem.empty()) {
        problem = dofs == 0
            ? "joint " + Quoted(edit.keys.back()) + " has no degrees of freedom"
            : FormatKeys(edit.keys) + " takes an array of " + std::to_string(dofs) + " numbers";
      }
    }
    return {paths.begin(), paths.end()};
  }

  struct ProbedPath {
    std::string canonical;
    std::string addressable;
  };

  // Walks steps as planning does, without a value: the path in canonical form, empty if a step does
  // not resolve, and the longest prefix an entry may target, empty if the policy refuses it.
  ProbedPath Probe(std::vector<PathStep> const& steps) {
    if (std::ranges::any_of(steps, IsGlob)) {
      return {};
    }
    _out.overrideEntries.resize(1);
    _depth = steps.size();
    Keys keys;
    return ProbeAt(steps, 0, keys, {_root, &_rootType, nullptr}, {}, false);
  }

  bool Failed() const {
    return _failed;
  }

 private:
  struct Node {
    void const* value = nullptr;
    TypeInfo const* type = nullptr;
    FieldTypeInfo const* field = nullptr; // The field that holds the value; null for an element.
  };

  // The keyed array element a path is in, for the rules on the element's own fields.
  struct ElementContext {
    FieldTypeInfo const* arrayField = nullptr;
    SReflect::Attribute_ArrayKey const* key = nullptr;
  };

  ProbedPath ProbeAt(
      std::vector<PathStep> const& steps,
      size_t k,
      Keys& keys,
      Node node,
      ElementContext context,
      bool refused) {
    auto const stop = [&](size_t at, bool isRefused) {
      std::string const prefix = FormatKeys(keys);
      std::vector<PathStep> const rest(steps.begin() + at, steps.end());
      return ProbedPath{
          prefix + (rest.empty() ? "" : "/" + SReflect::FormatPath(rest)), isRefused ? "" : prefix};
    };
    if (k == steps.size()) {
      refused |= IsMembersOnly(node.field, *node.type);
      return stop(steps.size(), refused);
    }
    TypeInfo const* type = node.type;
    void const* held = Unwrap(type, node.value);
    ArrayTypeInfo const* array = AsKeyedArray(*type);
    SReflect::MapTypeInfo const* map = AsStringMap(*type);
    if (held == nullptr) {
      // An entry may end at an unset optional, never pass through it.
      refused |= IsMembersOnly(node.field, *node.type);
      return {"", refused ? "" : FormatKeys(keys)};
    } else if (array && IsIndexStep(steps[k])) {
      return {};
    } else if (IsSetWhole(*type, array, map)) {
      return stop(k, refused);
    }
    bool const pairs = array && IsPairKeyed(node.field);
    keys.push_back(pairs ? PairStepKey(steps[k].name) : steps[k].name);
    if (keys.back().empty()) {
      keys.pop_back();
      return {};
    }
    SReflect::PathError error;
    ProbedPath result;
    bool const found = WithResolved(
        keys,
        [&](Node next) {
          if (array) {
            result = ProbeAt(
                steps, k + 1, keys, next, {node.field, SReflect::GetArrayKey(*array)}, refused);
            return;
          } else if (map) {
            result = ProbeAt(steps, k + 1, keys, next, {}, refused);
            return;
          }
          keys.back() = next.field->_name;
          bool nextRefused = refused || !FieldRefusal(*next.field, context).empty();
          if (_bot != nullptr && next.field->HasAttribute<attribute::OverridePerJoint>()) {
            // Set per joint with degrees of freedom, as <field>/<joint>.
            auto const* const joint = k + 1 < steps.size() && !IsIndexStep(steps[k + 1])
                ? std::ranges::find(
                      _bot->joints,
                      std::string_view(steps[k + 1].name),
                      [](auto const& j) { return std::string_view(j.name); })
                : _bot->joints.end();
            bool const named = joint != _bot->joints.end();
            if (k + 1 < steps.size() && !named) {
              result = {};
              return;
            }
            nextRefused |= !named || GetBotJointNumDofs(joint->type) == 0;
            if (named) {
              keys.push_back(steps[k + 1].name);
              result = stop(std::min(k + 2, steps.size()), nextRefused);
              keys.pop_back();
            } else {
              result = stop(std::min(k + 2, steps.size()), nextRefused);
            }
            return;
          }
          result = ProbeAt(steps, k + 1, keys, next, {}, nextRefused);
        },
        error);
    if (!found) {
      // A pair the block would create, set whole or by one member.
      bool const creatable =
          pairs && error.step == k && k + 2 >= steps.size() && MissingParty(keys.back()).empty();
      auto const* member =
          creatable && k + 2 == steps.size() ? PairMember(*array, steps[k + 1].name) : nullptr;
      if (!creatable || (k + 2 == steps.size() && member == nullptr)) {
        result = {};
      } else {
        bool nextRefused = refused;
        if (member) {
          keys.push_back(member->_name);
          nextRefused |=
              !FieldRefusal(*member, {node.field, SReflect::GetArrayKey(*array)}).empty();
          result = stop(steps.size(), nextRefused);
          keys.pop_back();
        } else {
          result = stop(steps.size(), nextRefused);
        }
      }
    }
    keys.pop_back();
    return result;
  }

  bool Stopped() const {
    return _failed && !_out.reportOverrides;
  }

  bool EntryFailed(int entry) const {
    return entry < 0 ? Stopped() : _out.overrideEntries[entry].status == BotOverrideStatus::Failed;
  }

  bool Planning() const {
    return !EntryFailed(_entry) && !Stopped();
  }

  void AddIssue(
      BotComposeSeverity severity,
      int entry,
      int step,
      std::string message,
      std::string hint = {},
      int offset = -1) {
    BotComposeIssue issue{
        .severity = severity,
        .file = DynamicString(_file),
        .entry = entry,
        .step = step,
        .offset = offset};
    if (entry >= 0) {
      issue.path = _entries[entry].at;
      if (offset < 0 && step >= 0 && step < isize(_steps[entry])) {
        issue.offset = static_cast<int>(_steps[entry][step].offset);
      }
    }
    issue.message = message;
    issue.hint = hint;
    _out.issues.push_back(std::move(issue));
  }

  void FailEntry(int entry, int step, std::string message, std::string hint = {}, int offset = -1) {
    if (!Stopped() && !EntryFailed(entry)) {
      _failed = true;
      AddIssue(BotComposeSeverity::Error, entry, step, std::move(message), std::move(hint), offset);
      if (entry >= 0) {
        _out.overrideEntries[entry].status = BotOverrideStatus::Failed;
      }
    }
  }

  // A failure of the block as a whole: no entry applies.
  void FailBlock(std::string message) {
    FailEntry(-1, -1, std::move(message));
    for (auto& entry : _out.overrideEntries) {
      entry.status =
          entry.status == BotOverrideStatus::Disabled ? entry.status : BotOverrideStatus::Failed;
    }
    _blockFailed = true;
  }

  // Fail the entry being planned. Steps beyond its path are members of its struct value.
  void Fail(
      std::vector<PathStep> const& steps,
      size_t step,
      std::string message,
      std::string hint = {}) {
    if (step >= _depth) {
      Keys members;
      for (size_t i = _depth; i <= std::min(step, steps.size() - 1); ++i) {
        members.push_back(steps[i].name);
      }
      message = "value member " + Quoted(FormatKeys(members)) + ": " + message;
      step = _depth - 1;
    }
    FailEntry(_entry, static_cast<int>(step), std::move(message), std::move(hint));
  }

  void PlanEntry(int i) {
    BotOverrideEntry const& entry = _entries[i];
    SReflect::PathError error;
    picojson::value value;
    std::string problem;
    if (!entry.enabled) {
      return;
    } else if (std::string const checkProblem =
                   superdex::robotics::details::CheckOverrideEntry(entry);
               !checkProblem.empty()) {
      FailEntry(i, -1, checkProblem);
      return;
    } else if (!entry.replace.empty()) {
      if (_options.applyReplace) {
        _replaceEntries.push_back(i);
      } else if (!_options.callerHandlesReplace && !_replacementsHandled) {
        FailEntry(i, -1, "replace/with entries are not supported without a caller replace handler");
      }
      return;
    } else if (entry.at.size() > kMaxOverridePathBytes) {
      FailEntry(i, -1, "a path is at most " + std::to_string(kMaxOverridePathBytes) + " bytes");
    } else if (!SReflect::ParsePath(entry.at, _steps[i], &error)) {
      FailEntry(i, static_cast<int>(error.step), error.message, {}, static_cast<int>(error.offset));
    } else if (_steps[i].empty()) {
      FailEntry(i, -1, "the path is empty");
    } else if (isize(_steps[i]) > kMaxOverridePathSteps) {
      FailEntry(
          i,
          kMaxOverridePathSteps,
          "a path has at most " + std::to_string(kMaxOverridePathSteps) + " steps");
    } else if (entry.op != BotOverrideOp::Remove && entry.value.text.empty()) {
      FailEntry(i, -1, "missing \"value\"");
    } else if (
        entry.op != BotOverrideOp::Remove &&
        !ParseJson(std::string(entry.value.text), value, problem)) {
      FailEntry(i, -1, "value: " + problem);
    } else {
      _entry = i;
      _op = entry.op;
      _depth = _steps[i].size();
      _glob = std::ranges::any_of(_steps[i], IsGlob);
      _globEntries.push_back(_glob ? i : -1);
      size_t const firstEdit = _edits.size();
      if (_glob && _op == BotOverrideOp::Insert) {
        return FailEntry(i, -1, "an insert's path cannot hold a glob");
      }
      PlanPath(_steps[i], value);
      if (EntryFailed(i)) {
        _edits.resize(firstEdit);
      }
    }
  }

  // Resolve keys inside VisitPath's callback so any by-value getter storage stays live for fn.
  template <typename Fn>
  bool WithResolved(Keys const& keys, Fn&& fn, SReflect::PathError& error) const {
    return SReflect::VisitPath(
        _root,
        _rootType,
        FormatKeys(keys),
        [&](void const* value, TypeInfo const& type, FieldTypeInfo const* field) {
          fn(Node{value, &type, field});
        },
        &error);
  }

  // Why the override policy refuses a field, or empty.
  static std::string FieldRefusal(FieldTypeInfo const& field, ElementContext const& context) {
    auto const* indexRef = field.GetAttribute<mochi::attribute::IndexRef>();
    if (field.HasAttribute<attribute::NotOverridable>()) {
      return Quoted(field._name) + " cannot be overridden";
    } else if (
        context.key &&
        (field._name == context.key->_member || field._name == context.key->_pairedMember)) {
      return Quoted(field._name) + " is the element's key and cannot be overridden";
    } else if (indexRef && context.arrayField && indexRef->_array == context.arrayField->_name) {
      return Quoted(field._name) + " is a tree edge and cannot be overridden";
    }
    return {};
  }

  bool CheckField(
      FieldTypeInfo const& field,
      ElementContext const& context,
      std::vector<PathStep> const& steps,
      size_t step) {
    if (std::string refusal = FieldRefusal(field, context); !refusal.empty()) {
      Fail(steps, step, std::move(refusal));
    }
    return Planning();
  }

  // A value an entry sets whole: a path cannot go into it.
  static bool IsSetWhole(
      TypeInfo const& type,
      ArrayTypeInfo const* keyedArray,
      SReflect::MapTypeInfo const* stringMap) {
    return type._coreType != CoreType::CT_struct && keyedArray == nullptr && stringMap == nullptr;
  }

  // A value never set whole: a struct value there sets its members, a pose is set per joint.
  static bool IsMembersOnly(FieldTypeInfo const* field, TypeInfo const& type) {
    return field &&
        (field->HasAttribute<attribute::OverrideMembersOnly>() ||
         field->HasAttribute<attribute::OverridePerJoint>() ||
         (AsKeyedArray(type) && !IsInsertable(field)));
  }

  // A member of a pair-keyed array's element.
  static FieldTypeInfo const* PairMember(ArrayTypeInfo const& array, std::string_view name) {
    return FindMember(static_cast<StructTypeInfo const&>(*array._innerTypeInfo), name);
  }

  // A party of a pair key that is neither a link nor the skin, or empty.
  std::string_view MissingParty(std::string_view pair) const {
    if (_bot == nullptr) {
      return {};
    }
    for (std::string_view const party :
         {pair.substr(0, pair.find('|')), pair.substr(pair.find('|') + 1)}) {
      bool const isNestedSoft = std::ranges::any_of(_bot->nestedSoftActors, [&](auto const& soft) {
        return std::string_view(soft.name) == party;
      });
      if (FindLinkIndexByName(*_bot, party) == kIndexNone && party != GetBotSkinName(*_bot) &&
          !isNestedSoft) {
        return party;
      }
    }
    return {};
  }

  void AddEdit(BotOverrideOp op, Keys const& keys, picojson::value value) {
    _edits.push_back({_entry, op, keys, value, _glob, std::nullopt, _pair});
  }

  // Similar names in the value a step failed in: members of a struct, keys of an array.
  static std::string Hint(TypeInfo const& type, void const* value, std::string const& name) {
    Keys names;
    if (type._coreType == CoreType::CT_struct) {
      for (FieldTypeInfo const* field : static_cast<StructTypeInfo const&>(type)._fields) {
        names.emplace_back(field->_name);
      }
    } else if (ArrayTypeInfo const* array = AsKeyedArray(type)) {
      for (size_t i = 0; i < array->GetNumElements(value); ++i) {
        names.push_back(SReflect::GetArrayElementKey(*array, value, i));
      }
    } else if (SReflect::MapTypeInfo const* map = AsStringMap(type)) {
      map->Enumerate(value, [&](void const* key, void const*) -> bool {
        picojson::value keyJson;
        map->_keyTypeInfo->Serialize(key, keyJson);
        if (keyJson.is<std::string>()) {
          names.push_back(keyJson.get<std::string>());
        }
        return true;
      });
    }
    return SuggestNames(name, names);
  }

  // A pair step's canonical key, or empty if it is not <a>|<b> with @skin on a skinned bot.
  std::string PairStepKey(std::string_view name) const {
    if (_bot == nullptr) {
      return {};
    }
    size_t const bar = name.find('|');
    return bar == std::string_view::npos
        ? ""
        : BotContactPairKey(*_bot, name.substr(0, bar), name.substr(bar + 1));
  }

  std::string PlanPairKey(std::vector<PathStep> const& steps, size_t k) {
    std::string key = PairStepKey(steps[k].name);
    if (key.empty()) {
      Fail(steps, k, "a pair is <link>|<link>, with @skin for the skin of a bot that has one");
    }
    return key;
  }

  // A glob step matches element keys; a pair glob matches its parties in either order. A match
  // the rest of the path does not resolve in is skipped.
  void PlanGlob(
      std::vector<PathStep> const& steps,
      size_t k,
      ArrayTypeInfo const& array,
      FieldTypeInfo const* field,
      void const* held,
      picojson::value const& value) {
    std::string_view const name = steps[k].name;
    bool const pairs = IsPairKeyed(field);
    size_t const bar = name.find('|');
    if (pairs && bar == std::string_view::npos) {
      return Fail(steps, k, "a pair is <link>|<link>");
    }
    // One side of a step: a glob, or @skin, which is the skin's name exactly.
    std::string problem;
    std::string const skin = _bot != nullptr ? std::string(GetBotSkinName(*_bot)) : std::string();
    auto const side = [&](std::string_view part) {
      return [isSkin = part == "@skin", &skin, patterns = ExpandGlob(part, problem)](
                 std::string_view key) {
        return isSkin ? !key.empty() && key == skin : GlobMatch(patterns, key);
      };
    };
    auto const first = side(pairs ? name.substr(0, bar) : name);
    auto const second = side(pairs ? name.substr(bar + 1) : "");
    if (!problem.empty()) {
      return Fail(steps, k, problem);
    }
    auto const matches = [&](std::string_view key) {
      size_t const keyBar = key.find('|');
      if (!pairs || keyBar == std::string_view::npos) {
        return !pairs && first(key);
      }
      std::string_view const a = key.substr(0, keyBar);
      std::string_view const b = key.substr(keyBar + 1);
      return (first(a) && second(b)) || (first(b) && second(a));
    };
    std::map<std::string, int> keys;
    for (size_t j = 0; j < array.GetNumElements(held); ++j) {
      std::string const key = SReflect::GetArrayElementKey(array, held, j);
      keys[key] += matches(key) ? 1 : 0;
    }
    for (auto const& [key, count] : keys) {
      if (count > 1) {
        return Fail(steps, k, "several elements are named " + Quoted(key));
      } else if (count == 1 && Planning()) {
        std::vector<PathStep> concrete = steps;
        concrete[k] = {.name = key, .isQuoted = true};
        ++_globDepth;
        PlanPath(concrete, value);
        --_globDepth;
      }
    }
  }

  // A set on a pair that does not exist inserts it with the members the entry sets.
  void PlanNewPair(
      std::vector<PathStep> const& steps,
      size_t k,
      ArrayTypeInfo const& array,
      ElementContext const& context,
      Keys const& keys,
      picojson::value const& value) {
    if (std::string_view const party = MissingParty(keys.back()); !party.empty()) {
      return Fail(steps, k, "no link named " + Quoted(party));
    }
    picojson::value const element = k + 2 == steps.size()
        ? picojson::value(picojson::object{{steps[k + 1].name, value}})
        : value;
    if (k + 2 < steps.size() || !element.is<picojson::object>()) {
      return Fail(steps, steps.size() - 1, "a new pair is set by its members");
    }
    for (auto const& [name, member] : element.get<picojson::object>()) {
      auto const* field = PairMember(array, name);
      if (field == nullptr) {
        return Fail(steps, steps.size() - 1, "a contact pair has no member " + Quoted(name));
      } else if (!CheckField(*field, context, steps, steps.size() - 1)) {
        return;
      }
    }
    ++_out.overrideEntries[_entry].matches;
    AddEdit(BotOverrideOp::Insert, keys, element);
  }

  // defaultPose/<joint>: values decoded as reals; a glob names joints, and applies to those with
  // as many DOFs as it has values once the block's other edits are applied.
  void
  PlanPose(std::vector<PathStep> const& steps, size_t k, Keys keys, picojson::value const& value) {
    std::string problem;
    DynamicArray<std::string> const patterns =
        IsGlob(steps[k]) ? ExpandGlob(steps[k].name, problem) : DynamicArray<std::string>{};
    DynamicArray<real> values;
    std::vector<SReflect::IssueReport> issues;
    if (k + 1 != steps.size() || _op != BotOverrideOp::Set) {
      return Fail(steps, k, "the default pose is only set, per joint, as defaultPose/<joint>");
    } else if (!problem.empty()) {
      return Fail(steps, k, problem);
    } else if (!SReflect::FromJsonValue(
                   values, value, SReflect::DeserializeFlags::Default, &issues)) {
      return Fail(
          steps,
          k,
          "a joint's pose is an array of numbers" +
              (issues.empty() ? "" : ": " + issues.front().ToString()));
    }
    bool const glob = IsGlob(steps[k]);
    std::map<std::string, int> joints;
    for (auto const& joint : _bot->joints) {
      if (glob ? GlobMatch(patterns, joint.name) : std::string_view(joint.name) == steps[k].name) {
        ++joints[std::string(joint.name)];
      }
    }
    for (auto const& [joint, count] : joints) {
      if (count > 1) {
        return Fail(steps, k, "several joints are named " + Quoted(joint));
      }
      keys.push_back(joint);
      AddEdit(BotOverrideOp::Set, keys, {});
      _edits.back().pose = values;
      keys.pop_back();
    }
    if (!glob && joints.empty()) {
      Fail(
          steps,
          k,
          Quoted(steps[k].name) + " not found",
          Hint(
              SReflect::GetTypeInfo<DynamicArray<BotJointPrefab>>(), &_bot->joints, steps[k].name));
    }
    _out.overrideEntries[_entry].matches += glob ? 0 : 1;
  }

  void PlanPath(std::vector<PathStep> const& steps, picojson::value const& value) {
    Keys keys;
    _pair.clear();
    PlanPathAt(steps, 0, keys, {_root, &_rootType, nullptr}, {}, value);
  }

  void PlanPathAt(
      std::vector<PathStep> const& steps,
      size_t k,
      Keys& keys,
      Node node,
      ElementContext context,
      picojson::value const& value) {
    if (k == steps.size()) {
      if (steps.size() == _depth) {
        _out.overrideEntries[_entry].matches += 1;
      }
      SetValue(node, keys, steps, value);
      return;
    }
    TypeInfo const* type = node.type;
    void const* held = Unwrap(type, node.value);
    ArrayTypeInfo const* array = AsKeyedArray(*type);
    SReflect::MapTypeInfo const* map = AsStringMap(*type);
    if (held && (IsSetWhole(*type, array, map) || (array && IsIndexStep(steps[k])))) {
      return Fail(
          steps,
          k,
          array ? "elements are named by key, not by index"
                : Quoted(keys.back()) + " is set whole; a path cannot go into it");
    } else if (array && held && IsGlob(steps[k])) {
      return PlanGlob(steps, k, *array, node.field, held, value);
    } else if (array && IsPairKeyed(node.field)) {
      _pair = PlanPairKey(steps, k);
    }
    keys.push_back(_pair.empty() || !array ? steps[k].name : _pair);
    if (!Planning()) {
      keys.pop_back();
      return;
    }
    SReflect::PathError error;
    bool const found = WithResolved(
        keys,
        [&](Node next) {
          if (array && k + 1 == steps.size() && _op != BotOverrideOp::Set) {
            PlanElement(node.field, *array, keys, true, value, steps);
            return;
          } else if (map && k + 1 == steps.size() && _op != BotOverrideOp::Set) {
            PlanMapElement(node.field, *map, keys, true, value, steps);
            return;
          }
          ElementContext nextContext{};
          if (array) {
            nextContext = {node.field, SReflect::GetArrayKey(*array)};
          } else if (map) {
            nextContext = {};
          } else {
            keys.back() = next.field->_name;
            if (!CheckField(*next.field, context, steps, k)) {
              return;
            } else if (
                _bot != nullptr && next.field->HasAttribute<attribute::OverridePerJoint>() &&
                k + 1 < steps.size()) {
              PlanPose(steps, k + 1, keys, value);
              return;
            }
          }
          PlanPathAt(steps, k + 1, keys, next, nextContext, value);
        },
        error);
    if (!found) {
      if (array && held && error.step == k && CountKey(*array, held, keys.back()) > 1) {
        Fail(steps, k, "several elements are named " + Quoted(keys.back()));
      } else if (array && k + 1 == steps.size() && _op != BotOverrideOp::Set && error.step == k) {
        PlanElement(node.field, *array, keys, false, value, steps);
      } else if (map && k + 1 == steps.size() && _op != BotOverrideOp::Set && error.step == k) {
        PlanMapElement(node.field, *map, keys, false, value, steps);
      } else if (_globDepth > 0 && error.step < _depth && (array || map || !held)) {
        // A glob match without the element or optional the rest of the path needs.
      } else if (array && IsPairKeyed(node.field) && _op == BotOverrideOp::Set && error.step == k) {
        PlanNewPair(steps, k, *array, {node.field, SReflect::GetArrayKey(*array)}, keys, value);
      } else if ((array || map) && held && error.step == k && _globDepth == 0) {
        // The block may insert the element: decided once every entry is planned.
        _dangling.push_back(
            {_entry, keys, static_cast<int>(k), error.message, Hint(*type, held, steps[k].name)});
        _out.overrideEntries[_entry].status = BotOverrideStatus::Failed;
      } else {
        Fail(
            steps,
            error.step,
            error.message,
            error.step == k && held ? Hint(*type, held, steps[k].name) : "");
      }
    }
    keys.pop_back();
  }

  void PlanElement(
      FieldTypeInfo const* arrayField,
      ArrayTypeInfo const& array,
      Keys const& keys,
      bool found,
      picojson::value const& value,
      std::vector<PathStep> const& steps) {
    size_t const last = steps.size() - 1;
    picojson::value element = _op == BotOverrideOp::Insert ? value : picojson::value();
    if (IsPairKeyed(arrayField) && _op == BotOverrideOp::Insert) {
      Fail(steps, last, "a set creates a pair; insert is for keyed elements");
    } else if (!IsInsertable(arrayField) && !IsPairKeyed(arrayField)) {
      Fail(
          steps,
          last,
          "elements of " + Quoted(arrayField ? arrayField->_name : "") +
              " cannot be inserted or removed");
    } else if (_op == BotOverrideOp::Insert && found) {
      Fail(steps, last, Quoted(keys.back()) + " already exists");
    } else if (_op == BotOverrideOp::Remove && !found) {
      // A glob entry only reports matching nothing.
      if (!_glob) {
        AddIssue(
            BotComposeSeverity::Warning,
            _entry,
            static_cast<int>(last),
            Quoted(keys.back()) + " is already absent");
      }
    } else if (_op == BotOverrideOp::Insert && !element.is<picojson::object>()) {
      Fail(steps, last, "an insert's value is the whole element, an object");
    } else if (
        _op == BotOverrideOp::Remove || Convert(*array._innerTypeInfo, nullptr, element, steps)) {
      ++_out.overrideEntries[_entry].matches;
      AddEdit(_op, keys, element);
    }
  }

  void PlanMapElement(
      FieldTypeInfo const* mapField,
      SReflect::MapTypeInfo const& map,
      Keys const& keys,
      bool found,
      picojson::value const& value,
      std::vector<PathStep> const& steps) {
    size_t const last = steps.size() - 1;
    picojson::value element = _op == BotOverrideOp::Insert ? value : picojson::value();
    if (!IsInsertable(mapField)) {
      Fail(
          steps,
          last,
          "entries of " + Quoted(mapField ? mapField->_name : "") +
              " cannot be inserted or removed");
    } else if (_op == BotOverrideOp::Insert && found) {
      Fail(steps, last, Quoted(keys.back()) + " already exists");
    } else if (_op == BotOverrideOp::Remove && !found) {
      if (!_glob) {
        AddIssue(
            BotComposeSeverity::Warning,
            _entry,
            static_cast<int>(last),
            Quoted(keys.back()) + " is already absent");
      }
    } else if (
        _op == BotOverrideOp::Remove || Convert(*map._valueTypeInfo, nullptr, element, steps)) {
      ++_out.overrideEntries[_entry].matches;
      AddEdit(_op, keys, element);
    }
  }

  // Set the value at node; a struct value sets the members it lists.
  void SetValue(
      Node node,
      Keys const& keys,
      std::vector<PathStep> const& steps,
      picojson::value const& value) {
    size_t const last = steps.size() - 1;
    FieldTypeInfo const* field = node.field;
    TypeInfo const* type = node.type;
    void const* held = Unwrap(type, node.value);
    bool const membersOnly =
        IsMembersOnly(field, *type) && !field->HasAttribute<attribute::OverridePerJoint>();
    picojson::value converted = value;
    if (_op != BotOverrideOp::Set) {
      Fail(steps, last, "an insert or remove names an element of a keyed array");
    } else if (
        held && type->_coreType == CoreType::CT_struct && value.is<picojson::object>() &&
        !(field && field->HasAttribute<SReflect::Attribute_JsonString>())) {
      for (auto const& [name, member] : value.get<picojson::object>()) {
        std::vector<PathStep> memberSteps = steps;
        memberSteps.push_back({.name = name, .isQuoted = true});
        PlanPath(memberSteps, member);
        if (!Planning()) {
          return;
        }
      }
    } else if (field && field->HasAttribute<attribute::OverridePerJoint>()) {
      Fail(steps, last, "the default pose is only set, per joint, as defaultPose/<joint>");
    } else if (membersOnly) {
      Fail(steps, last, Quoted(keys.back()) + " is set member by member");
    } else if (value.is<picojson::null>() && node.type->_coreType != CoreType::CT_optional) {
      Fail(steps, last, "null only clears an optional value");
    } else if (Convert(*node.type, field, converted, steps)) {
      AddEdit(BotOverrideOp::Set, keys, converted);
    }
  }

  // Write index references as indices and resolve file paths against the declaring file.
  bool Convert(
      TypeInfo const& type,
      FieldTypeInfo const* field,
      picojson::value& json,
      std::vector<PathStep> const& steps) {
    auto const fail = [&](std::string message) {
      Fail(steps, steps.size() - 1, std::move(message));
    };
    auto visit = [&](TypeInfo const& valueType,
                     FieldTypeInfo const* valueField,
                     picojson::value& value) {
      std::string const* text = value.is<std::string>() ? &value.get<std::string>() : nullptr;
      if (valueField && valueField != field &&
          valueField->HasAttribute<attribute::NotOverridable>()) {
        fail("value member " + Quoted(valueField->_name) + " cannot be overridden");
      } else if (
          _bot != nullptr && valueField &&
          valueField->GetAttribute<mochi::attribute::IndexRef>() != nullptr &&
          valueType._coreType >= CoreType::CT_uint8 && valueType._coreType <= CoreType::CT_int64) {
        // Links and joints share names: joint i belongs to link i.
        int const index = text ? FindLinkIndexByName(*_bot, *text) : kIndexNone;
        auto const joint = std::ranges::find_if(
            _bot->joints, [&](auto const& j) { return text && std::string_view(j.name) == *text; });
        if (!text) {
          fail(Quoted(valueField->_name) + " is written as link or joint names, not indices");
        } else if (index == kIndexNone && joint == _bot->joints.end()) {
          fail("no link or joint named " + Quoted(*text));
        }
        value = picojson::value(
            static_cast<int64_t>(index != kIndexNone ? index : joint - _bot->joints.begin()));
      } else if (std::string const* path = FilePathIn(valueType, valueField, value);
                 path && !_file.empty()) {
        if (_allowPreResolvedFilePaths && !path->starts_with("//") && !path->starts_with("@") &&
            std::filesystem::path(*path).is_absolute()) {
          // Pre-validated and absolutized against the declaring scene by ResolvePaths.
          return Planning();
        }
        DynamicString resolved(*path);
        Error error;
        MakePathAbsolute(
            resolved, std::filesystem::path(std::string(_file)), kBotPathMaxParentDepth, error);
        if (!error.IsOK()) {
          fail("file " + Quoted(*path) + ": " + error.GetDescription());
        }
        value = picojson::value(std::string(resolved));
      }
      return Planning();
    };
    return WalkJson(type, field, json, visit);
  }

  // A path through a missing element fails, as an overlap when the block inserts that element.
  // Every insert of that element fails with it, whatever the file order.
  void CheckDangling() {
    for (Dangling const& dangling : _dangling) {
      if (Stopped()) {
        return;
      }
      _out.overrideEntries[dangling.entry].status = BotOverrideStatus::Applied;
      std::string message;
      for (Edit const& edit : _edits) {
        if (edit.op == BotOverrideOp::Insert && edit.keys == dangling.keys) {
          message = "entries " + std::to_string(std::min(edit.entry, dangling.entry)) + " and " +
              std::to_string(std::max(edit.entry, dangling.entry)) + " both edit " +
              Quoted(FormatKeys(dangling.keys));
          FailEntry(edit.entry, -1, message);
        }
      }
      FailEntry(
          dangling.entry,
          message.empty() ? dangling.step : -1,
          message.empty() ? dangling.message : message,
          message.empty() ? dangling.hint : "");
    }
  }

  void CheckLegacyPairs() {
    std::set<std::string> legacy;
    for (auto const& pair : _legacy) {
      legacy.insert(PairKey(std::string(pair.linkA), std::string(pair.linkB)));
    }
    for (Edit const& edit : _edits) {
      if (legacy.contains(edit.pair)) {
        FailEntry(edit.entry, -1, "the recipe's contactOverrides also set " + Quoted(edit.pair));
      }
    }
  }

  // Call f with each two edits of different entries where one's path holds the other's.
  template <typename F>
  void ForEachOverlap(bool pose, F const& f) {
    for (size_t a = 0; a < _order.size(); ++a) {
      Edit& x = _edits[_order[a]];
      if (x.pose.has_value() != pose || EntryFailed(x.entry)) {
        continue;
      }
      for (size_t b = a + 1; b < _order.size() && IsPrefix(x.keys, _edits[_order[b]].keys); ++b) {
        Edit& y = _edits[_order[b]];
        if (x.entry != y.entry && !EntryFailed(y.entry)) {
          f(x, y);
        }
      }
    }
  }

  // A literal entry shadows glob edits on the same value, its parts and what holds it. Every other
  // entry with two opinions on one value fails, whatever the file order.
  void ResolveOverlaps(bool pose) {
    ForEachOverlap(pose, [](Edit& x, Edit& y) {
      if (x.glob != y.glob) {
        (x.glob ? x : y).dropped = true;
      }
    });
    std::map<int, std::string> conflicts;
    ForEachOverlap(pose, [&](Edit const& x, Edit const& y) {
      if (!x.dropped && !y.dropped &&
          !(conflicts.contains(x.entry) && conflicts.contains(y.entry))) {
        std::string const message = "entries " + std::to_string(std::min(x.entry, y.entry)) +
            " and " + std::to_string(std::max(x.entry, y.entry)) + " both edit " +
            Quoted(FormatKeys(y.keys));
        conflicts.emplace(x.entry, message);
        conflicts.emplace(y.entry, message);
      }
    });
    for (auto const& [entry, message] : conflicts) {
      FailEntry(entry, -1, message);
    }
  }

  // Apply an entry's edits with op, all or none.
  void ApplyEntry(void* work, size_t begin, size_t end, BotOverrideOp op) {
    auto const applies = [&](Edit const& edit) {
      return edit.op == op && !edit.pose && !edit.dropped;
    };
    auto const edits = Span<Edit const>(_edits.data() + begin, end - begin);
    size_t const count = std::ranges::count_if(edits, applies);
    if (count == 0 || EntryFailed(edits[0].entry)) {
      return;
    }
    std::optional<TypeErasedCopy> undo;
    if (_out.reportOverrides && count > 1) {
      undo.emplace(_rootType, work);
    }
    for (Edit const& edit : edits) {
      if (!applies(edit)) {
        continue;
      }
      std::string const path = FormatKeys(edit.keys);
      SReflect::PathError pathError;
      std::vector<SReflect::IssueReport> issues;
      bool const applied = op == BotOverrideOp::Remove
          ? SReflect::RemoveAtPath(work, _rootType, path, &pathError)
          : op == BotOverrideOp::Insert
          ? SReflect::InsertAtPath(work, _rootType, path, edit.value, &pathError, &issues)
          : SReflect::SetJsonAtPath(work, _rootType, path, edit.value, &pathError, &issues);
      if (!applied) {
        FailEntry(edit.entry, -1, issues.empty() ? pathError.message : issues.front().ToString());
        if (undo) {
          undo->MoveOrCopyTo(work);
        }
        return;
      }
    }
  }

  // Call f(begin, end) for each entry's edits, in entry order.
  template <typename F>
  void ForEachEntry(F const& f) {
    for (size_t begin = 0, end = 0; begin < _edits.size() && !Stopped(); begin = end) {
      while (end < _edits.size() && _edits[end].entry == _edits[begin].entry) {
        ++end;
      }
      f(begin, end);
    }
  }

  bool Rebuild(BotPrefab& work) {
    Error error;
    RebuildBotData(work, error);
    if (!error.IsOK()) {
      FailBlock(std::string("the overridden bot does not rebuild: ") + error.GetDescription());
    }
    return error.IsOK();
  }

  // Default poses follow their joints by name, with zeros for a joint whose DOF count changed.
  // Then the pose entries apply; a glob only to the joints it fits.
  void RestorePose(BotPrefab& work) {
    SetBotPoseByJoint(work, _pose);
    BotPoseByJoint pose = GetBotPoseByJoint(work);
    for (Edit& edit : _edits) {
      if (edit.pose && edit.glob && !EntryFailed(edit.entry)) {
        edit.dropped = DofCount(pose, edit.keys.back()) != edit.pose->size();
        _out.overrideEntries[edit.entry].matches += edit.dropped ? 0 : 1;
      }
    }
    ResolveOverlaps(/*pose=*/true);
    for (Edit const& edit : _edits) {
      size_t const dofs = DofCount(pose, edit.keys.back());
      if (!edit.pose || edit.dropped || EntryFailed(edit.entry)) {
        continue;
      } else if (dofs == 0) {
        FailEntry(
            edit.entry, -1, "joint " + Quoted(edit.keys.back()) + " has no degrees of freedom");
      } else if (edit.pose->size() != dofs) {
        FailEntry(
            edit.entry,
            -1,
            FormatKeys(edit.keys) + " takes an array of " + std::to_string(dofs) + " numbers");
      } else {
        pose[edit.keys.back()] = *edit.pose;
      }
    }
    if (Stopped()) {
      return;
    }
    SetBotPoseByJoint(work, pose);
  }

  // Return false if the block failed as a whole. Replace hooks (when supplied) run first; removes
  // and sets apply per entry; inserts apply in key order so file order never leaks into the output.
  // For BotPrefab roots, rebuild and pose clamping run after edits.
  bool Apply(void* work) {
    for (int const entryIdx : _replaceEntries) {
      if (Stopped()) {
        return false;
      }
      if (EntryFailed(entryIdx)) {
        continue;
      }
      std::optional<TypeErasedCopy> undo;
      if (_out.reportOverrides) {
        undo.emplace(_rootType, work);
      }
      std::string problem;
      int const matched = _options.applyReplace(work, _entries[entryIdx], problem);
      if (!problem.empty() || matched <= 0) {
        FailEntry(
            entryIdx, -1, problem.empty() ? "replace entry matched nothing" : std::move(problem));
        if (undo) {
          undo->MoveOrCopyTo(work);
        }
      } else {
        _out.overrideEntries[entryIdx].matches += matched;
      }
    }
    ForEachEntry(
        [&](size_t begin, size_t end) { ApplyEntry(work, begin, end, BotOverrideOp::Remove); });
    for (size_t const i : _order) {
      ApplyEntry(work, i, i + 1, BotOverrideOp::Insert);
    }
    ForEachEntry(
        [&](size_t begin, size_t end) { ApplyEntry(work, begin, end, BotOverrideOp::Set); });
    if (Stopped()) {
      return false;
    }
    if (_bot != nullptr) {
      auto& workBot = *static_cast<BotPrefab*>(work);
      if (!Rebuild(workBot)) {
        return false;
      }
      RestorePose(workBot);
      return !Stopped() && Rebuild(workBot);
    }
    return true;
  }

  // Fail the entries whose applied edits hold path, else the block.
  void Blame(Keys const& path, std::string const& message, bool includeInsert = false) {
    bool blamed = false;
    for (Edit const& edit : _edits) {
      if (!edit.dropped && (includeInsert || edit.op != BotOverrideOp::Insert) &&
          IsPrefix(edit.keys, path) && _applied[edit.entry].status == BotOverrideStatus::Applied) {
        blamed = true;
        FailEntry(edit.entry, -1, message);
      }
    }
    if (!blamed) {
      FailBlock(message);
    }
  }

  // What overrides can newly break: transmissions and tendons on a joint whose DOF count changed,
  // and sensors reading a removed sensor.
  void CheckResult(BotPrefab const& work) {
    BotPoseByJoint const pose = GetBotPoseByJoint(work);
    auto const check = [&](DynamicString const& user, int joint) {
      std::string const name =
          joint >= 0 && joint < isize(work.joints) ? std::string(work.joints[joint].name) : "";
      if (_pose.contains(name) && DofCount(_pose, name) != DofCount(pose, name)) {
        Blame(
            {FieldName<BotPrefab, DynamicArray<BotJointPrefab>>(),
             name,
             FieldName<BotJointPrefab, ArticulatedJointType>()},
            Quoted(user) + " uses joint " + Quoted(name) +
                ", whose number of degrees of freedom changed");
      }
    };
    for (auto const& transmission : work.linearTransmissions) {
      for (int const joint : transmission.jointIndices) {
        check(transmission.name, joint);
      }
    }
    for (auto const& tendon : work.spatialTendons) {
      for (auto const& element : tendon.routingElements) {
        if (element.type == RoutingElementType::LinearJoint) {
          check(tendon.name, element.index);
        }
      }
    }
    std::set<std::string> const before = SensorNames(*_bot);
    std::set<std::string> const after = SensorNames(work);
    std::set<std::pair<std::string, std::string>> beforeLocalRefs;
    for (auto const& link : _bot->links) {
      for (auto const& sensor : link.sensors) {
        std::string const owner = std::string(link.name) + "/" + std::string(sensor.name);
        for (std::string_view const input : sensor.inputs) {
          if (input.starts_with("./")) {
            beforeLocalRefs.emplace(
                owner, std::string(link.name) + "/" + std::string(input.substr(2)));
          } else if (input.starts_with("../")) {
            beforeLocalRefs.emplace(owner, std::string(input.substr(3)));
          }
        }
      }
    }
    for (auto const& link : work.links) {
      for (auto const& sensor : link.sensors) {
        std::string const owner = std::string(link.name) + "/" + std::string(sensor.name);
        for (std::string_view const input : sensor.inputs) {
          std::string const read = input.starts_with("./")
              ? std::string(link.name) + "/" + std::string(input.substr(2))
              : input.starts_with("../") ? std::string(input.substr(3))
                                         : "";
          if (read.empty() || after.contains(read)) {
            continue;
          }
          size_t const slash = read.find('/');
          if (before.contains(read)) {
            Blame(
                {FieldName<BotPrefab, DynamicArray<BotLinkPrefab>>(),
                 read.substr(0, slash),
                 FieldName<BotLinkPrefab, DynamicArray<BotSensorPrefab>>(),
                 read.substr(slash + 1)},
                "sensor " + Quoted(owner) + " reads the removed sensor " + Quoted(read));
          } else if (!beforeLocalRefs.contains({owner, read})) {
            // Newly introduced dangling local sensor reference (e.g. ./missing). Blame the inserted
            // sensor or its `inputs` writer directly so report mode keeps unrelated valid writes.
            Blame(
                {FieldName<BotPrefab, DynamicArray<BotLinkPrefab>>(),
                 std::string(link.name),
                 FieldName<BotLinkPrefab, DynamicArray<BotSensorPrefab>>(),
                 std::string(sensor.name),
                 "inputs"},
                "sensor " + Quoted(owner) + " reads missing local sensor " + Quoted(read),
                /*includeInsert=*/true);
          }
        }
      }
    }
    if (_fit != nullptr) {
      std::string const jointsField = FieldName<BotPrefab, DynamicArray<BotJointPrefab>>();
      for (BotJointPrefab const& joint : work.joints) {
        bool const inertiaEdited = std::ranges::any_of(_edits, [&](Edit const& edit) {
          return !edit.dropped && !EntryFailed(edit.entry) && edit.keys.size() >= 2 &&
              edit.keys[0] == jointsField && edit.keys[1] == std::string_view(joint.name) &&
              (edit.keys.size() == 2 || edit.keys[2] == "inertia");
        });
        if (inertiaEdited && joint.manufacturerArmature.has_value() && joint.inertia.has_value() &&
            (*joint.inertia < 0_r || *joint.inertia > *joint.manufacturerArmature)) {
          Blame(
              {jointsField, std::string(joint.name), "inertia"},
              "fitted inertia (" + std::to_string(static_cast<double>(*joint.inertia)) +
                  ") must be within [0, manufacturerArmature=" +
                  std::to_string(static_cast<double>(*joint.manufacturerArmature)) + "]");
        }
      }
    }
  }

  // Warnings about the committed result: globs that matched nothing (all roots) and bot-specific
  // clamped poses / provenance path tracking.
  void WarnAfterCommit(void const* work) {
    for (int const entry : _globEntries) {
      if (entry >= 0 && _out.overrideEntries[entry].status == BotOverrideStatus::Applied &&
          _out.overrideEntries[entry].matches == 0) {
        AddIssue(BotComposeSeverity::Warning, entry, -1, "the glob matches nothing");
        _out.issues.back().reason = BotComposeIssueReason::GlobMatchesNothing;
      }
    }
    if (_bot == nullptr) {
      for (Edit const& edit : _edits) {
        if (!edit.dropped && !EntryFailed(edit.entry)) {
          _out.appliedPaths.push_back(DynamicString(FormatKeys(edit.keys)));
        }
      }
      return;
    }
    auto const& workBot = *static_cast<BotPrefab const*>(work);
    BotPoseByJoint const pose = GetBotPoseByJoint(workBot);
    for (Edit const& edit : _edits) {
      if (edit.pose && !edit.dropped && !EntryFailed(edit.entry) &&
          *edit.pose != pose.at(edit.keys.back())) {
        AddIssue(
            BotComposeSeverity::Warning,
            edit.entry,
            -1,
            FormatKeys(edit.keys) + " is clamped to the joint's limits");
      }
      if (!edit.dropped && !EntryFailed(edit.entry)) {
        std::string const path = FormatKeys(edit.keys);
        _out.appliedPaths.push_back(DynamicString(path));
        if (_fit != nullptr) {
          _out.fittedPaths.push_back(DynamicString(path));
        } else if (!IsPathUnderAbstractSet(path, _declaredAbstractPaths)) {
          _out.goldenDeviations.push_back(DynamicString(path));
        }
      }
    }
  }

  void const* const _root;
  void* const _target;
  TypeInfo const& _rootType;
  BotPrefab const* const _bot = nullptr;
  Span<BotOverrideEntry const> const _entries;
  std::string_view const _file;
  Span<BotContactOverride const> const _legacy;
  ComposeBotResults& _out;
  BotFitProvenance const* const _fit = nullptr;
  Span<DynamicString const> const _declaredAbstractPaths;
  Span<DynamicString const> const _unsatisfiedAbstractPaths;
  OverrideOptions const _options;
  bool _allowPreResolvedFilePaths = false;
  DynamicArray<int> _replaceEntries;
  DynamicArray<std::vector<PathStep>> _steps;
  DynamicArray<Edit> _edits; // In entry order.
  DynamicArray<size_t> _order; // Edits by path, then entry.
  BotPoseByJoint _pose; // The default pose before the block.
  DynamicArray<int> _globEntries; // Each planned entry, or -1 when it holds no glob.
  // A literal path through a missing keyed element.
  struct Dangling {
    int entry = 0;
    Keys keys;
    int step = 0;
    std::string message;
    std::string hint;
  };
  DynamicArray<Dangling> _dangling;
  DynamicArray<BotOverrideEntryResult> _applied; // Entry results before the checks of a pass.
  bool _blockFailed = false;
  bool _failed = false;
  // The entry being planned.
  int _entry = 0;
  BotOverrideOp _op = BotOverrideOp::Set;
  size_t _depth = 0; // Steps of its path.
  bool _glob = false;
  int _globDepth = 0; // Glob steps the path being planned is under.
  std::string _pair;
  bool _replacementsHandled = false;
};

} // namespace

SReflect::TypeInfo const& superdex::robotics::details::GetBotJsonValueTypeInfo() {
  static TypeInfo const* const s_typeInfo = [] {
    static constexpr char const* kName = "superdex::robotics::BotJsonValue";
    auto* info = new BotJsonValueTypeInfo;
    info->_coreType = CoreType::CT_other;
    info->_name = "BotJsonValue";
    info->_nameWithNamespace = kName;
    info->_typeId = SReflect::ComputeTypeId(kName);
    info->_sizeInBytes = sizeof(BotJsonValue);
    info->_alignment = alignof(BotJsonValue);
    SReflect::InitTypeInfoFunctionPointers<BotJsonValue>(info);
    return info;
  }();
  return *s_typeInfo;
}

std::string superdex::robotics::FormatBotComposeIssue(BotComposeIssue const& issue) {
  std::string text = issue.file.empty() ? "" : std::string(issue.file) + ": ";
  if (issue.entry < 0) {
    text += issue.message;
  } else if (issue.offset < 0) {
    text += "entry " + std::to_string(issue.entry) + ": " + std::string(issue.message) + "\n  | " +
        std::string(issue.path);
  } else {
    text += "entry " + std::to_string(issue.entry) + ": " +
        SReflect::FormatPathError(
                issue.path,
                {std::string(issue.message),
                 static_cast<size_t>(std::max(issue.step, 0)),
                 static_cast<size_t>(issue.offset)});
  }
  text += issue.hint.empty() ? "" : "\n  hint: " + std::string(issue.hint);
  return issue.chainLinks.empty() ? text : text + "\n  chain: " + FormatBotChain(issue.chainLinks);
}

void superdex::robotics::ApplyOverrides(
    void* root,
    SReflect::TypeInfo const& rootType,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    Error& error,
    OverrideOptions const& options) {
  MOCHI_ERROR_RETURN(error);
  ComposeBotResults local;
  ComposeBotResults& out = results != nullptr ? *results : local;
  OverrideBlock block(root, root, rootType, entries, file, out, options);
  block.Run();
  if (results == nullptr) {
    for (BotComposeIssue const& issue : out.issues) {
      details::ReportIssue(issue, nullptr);
    }
  }
  MOCHI_ERROR_IF(block.Failed() && !out.reportOverrides, error, "Overrides failed");
}

namespace {
void ApplyBotOverridesImpl(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    Error& error,
    Span<BotContactOverride const> legacyContactOverrides,
    bool replacementsHandled,
    BotFitProvenance const* fit,
    Span<DynamicString const> declaredAbstractPaths,
    Span<DynamicString const> unsatisfiedAbstractPaths,
    bool allowPreResolvedFilePaths) {
  MOCHI_ERROR_RETURN(error);
  ComposeBotResults local;
  ComposeBotResults& out = results != nullptr ? *results : local;
  OverrideBlock block(
      botPrefab,
      &botPrefab,
      entries,
      file,
      legacyContactOverrides,
      out,
      replacementsHandled,
      fit,
      declaredAbstractPaths,
      unsatisfiedAbstractPaths,
      allowPreResolvedFilePaths);
  block.Run();
  if (results == nullptr) {
    for (BotComposeIssue const& issue : out.issues) {
      superdex::robotics::details::ReportIssue(issue, nullptr);
    }
  }
  MOCHI_ERROR_IF(block.Failed() && !out.reportOverrides, error, "Bot overrides failed");
}
} // namespace

void superdex::robotics::ApplyBotOverrides(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    Error& error,
    Span<BotContactOverride const> legacyContactOverrides,
    BotFitProvenance const* fit,
    Span<DynamicString const> declaredAbstractPaths,
    Span<DynamicString const> unsatisfiedAbstractPaths) {
  ApplyBotOverridesImpl(
      botPrefab,
      entries,
      file,
      results,
      error,
      legacyContactOverrides,
      /*replacementsHandled=*/false,
      fit,
      declaredAbstractPaths,
      unsatisfiedAbstractPaths,
      /*allowPreResolvedFilePaths=*/false);
}

void superdex::robotics::details::ApplyComposedBotOverrides(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    Error& error,
    Span<BotContactOverride const> legacyContactOverrides,
    BotFitProvenance const* fit,
    Span<DynamicString const> declaredAbstractPaths,
    Span<DynamicString const> unsatisfiedAbstractPaths) {
  ApplyBotOverridesImpl(
      botPrefab,
      entries,
      file,
      results,
      error,
      legacyContactOverrides,
      /*replacementsHandled=*/true,
      fit,
      declaredAbstractPaths,
      unsatisfiedAbstractPaths,
      /*allowPreResolvedFilePaths=*/false);
}

void superdex::robotics::details::ApplyBotOverridesPreResolved(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    Error& error,
    Span<BotContactOverride const> legacyContactOverrides,
    BotFitProvenance const* fit,
    Span<DynamicString const> declaredAbstractPaths,
    Span<DynamicString const> unsatisfiedAbstractPaths) {
  ApplyBotOverridesImpl(
      botPrefab,
      entries,
      file,
      results,
      error,
      legacyContactOverrides,
      /*replacementsHandled=*/true,
      fit,
      declaredAbstractPaths,
      unsatisfiedAbstractPaths,
      /*allowPreResolvedFilePaths=*/true);
}

bool superdex::robotics::IsBotOverrideGlob(std::string_view at) {
  std::vector<PathStep> steps;
  return SReflect::ParsePath(at, steps) && std::ranges::any_of(steps, IsGlob);
}

std::string superdex::robotics::BotContactPairKey(
    BotPrefab const& bot,
    std::string_view a,
    std::string_view b) {
  auto const party = [&](std::string_view p) {
    return std::string(p == "@skin" ? GetBotSkinName(bot) : p);
  };
  std::string first = party(a);
  std::string second = party(b);
  return first.empty() || second.empty() ? "" : PairKey(std::move(first), std::move(second));
}

DynamicArray<std::string> superdex::robotics::ResolveBotOverrideTargets(
    BotPrefab const& botPrefab,
    BotOverrideEntry const& entry,
    std::string& problem) {
  problem.clear();
  if (!entry.replace.empty()) {
    return {};
  }
  BotOverrideEntry enabled = entry;
  enabled.enabled = true;
  ComposeBotResults out{.reportOverrides = true};
  return OverrideBlock(botPrefab, nullptr, {&enabled, 1}, "", {}, out).Targets(problem);
}

namespace {

// The path planning would walk for at, in a planning-only block.
template <typename F>
std::string ProbeBotOverridePath(BotPrefab const& bot, std::string_view at, F const& pick) {
  std::vector<PathStep> steps;
  if (!SReflect::ParsePath(at, steps) || steps.empty() || isize(steps) > kMaxOverridePathSteps) {
    return {};
  }
  BotOverrideEntry const entry{.at = DynamicString(at)};
  ComposeBotResults out{.reportOverrides = true};
  return pick(OverrideBlock(bot, nullptr, {&entry, 1}, "", {}, out).Probe(steps));
}

} // namespace

std::string superdex::robotics::CanonicalBotOverridePath(
    BotPrefab const& bot,
    std::string_view path) {
  return ProbeBotOverridePath(bot, path, [](auto const& probed) { return probed.canonical; });
}

std::string superdex::robotics::AddressableBotOverridePath(
    BotPrefab const& bot,
    std::string_view path) {
  return ProbeBotOverridePath(bot, path, [](auto const& probed) { return probed.addressable; });
}

DynamicArray<BotOverrideEntry> superdex::robotics::DiffBotOverrides(
    BotPrefab const& nominal,
    BotPrefab const& edited,
    std::string_view declaringFile,
    DynamicArray<BotComposeIssue>* issues) {
  auto const report = [&](BotComposeSeverity severity, std::string message) {
    details::ReportIssue(
        {.severity = severity,
         .file = DynamicString(declaringFile),
         .message = DynamicString(message)},
        issues);
  };
  if (!IsRebuilt(nominal) || !IsRebuilt(edited) || nominal.scale != 1_r) {
    report(
        BotComposeSeverity::Error,
        nominal.scale != 1_r ? "a scaled bot cannot be a parent"
                             : "the bot is not rebuilt (see RebuildBotData)");
    return {};
  }
  // Compare the bots as a child holds them: it records a flat skinned bot's bone bindings by link
  // name.
  BotPrefab inherited = nominal;
  details::InheritAsChild(inherited, edited.name);
  BotPrefab target = edited;
  details::InheritAsChild(target, edited.name);

  auto const& botType = static_cast<StructTypeInfo const&>(SReflect::GetTypeInfo<BotPrefab>());
  std::string const skin(edited.skin.has_value() ? GetBotSkinName(edited) : "");
  std::filesystem::path const declaring = declaringFile.empty()
      ? std::filesystem::path{}
      : std::filesystem::absolute(std::filesystem::path{std::string(declaringFile)});
  // Index references as names the engine reads back (a link's before a joint's), file paths
  // relative to the declaring file.
  std::string problem;
  auto convert = [&](TypeInfo const& type, FieldTypeInfo const* field, picojson::value& json) {
    auto const* indexRef = field ? field->GetAttribute<mochi::attribute::IndexRef>() : nullptr;
    if (indexRef && json.is<double>() && type._coreType >= CoreType::CT_uint8 &&
        type._coreType <= CoreType::CT_int64) {
      double const raw = json.get<double>();
      if (raw < 0.0) {
        json = picojson::value(std::string{});
      } else {
        auto const i = static_cast<size_t>(raw);
        std::string const joint(i < edited.joints.size() ? edited.joints[i].name : "");
        bool const byJoint =
            indexRef->_array == FieldName<BotPrefab, DynamicArray<BotJointPrefab>>() &&
            !joint.empty() && FindLinkIndexByName(edited, joint) == kIndexNone;
        json = picojson::value(
            byJoint ? joint : std::string(i < edited.links.size() ? edited.links[i].name : ""));
      }
    } else if (std::string const* path = FilePathIn(type, field, json);
               path && !declaringFile.empty()) {
      DynamicString relative(*path);
      std::string_view const pathView(relative.c_str(), relative.size());
      if (!pathView.empty() && !pathView.starts_with("//") && !pathView.starts_with("@") &&
          !std::filesystem::path(relative.c_str()).is_absolute()) {
        relative = DynamicString(
            std::filesystem::absolute(std::filesystem::path(relative.c_str())).generic_string());
      }
      Error error;
      MakePathRelative(relative, declaring, kBotPathMaxParentDepth, error);
      problem = error.IsOK() ? "" : "file " + Quoted(*path) + ": " + error.GetDescription();
      json = picojson::value(std::string(relative));
    }
    return problem.empty();
  };
  DynamicArray<BotOverrideEntry> entries;
  SReflect::Diff(
      SReflect::GetTypeInfo<BotPrefab>(),
      &inherited,
      &target,
      [&](std::string const& path, SReflect::EditOp op, picojson::value const& value) {
        std::vector<PathStep> steps;
        FieldTypeInfo const* top = SReflect::ParsePath(path, steps) && !steps.empty()
            ? botType.FindField(steps.front().name)
            : nullptr;
        if (top == nullptr || Has<attribute::OverridePerJoint>(top)) {
          return; // The pose goes per joint, below.
        }
        picojson::value json = value;
        if (op != SReflect::EditOp::Remove) {
          SReflect::VisitPath(
              &target,
              botType,
              path,
              [&](void const*, TypeInfo const& type, FieldTypeInfo const* f) {
                std::ignore = WalkJson(type, f, json, convert);
              });
        }
        if (IsPairKeyed(top) && steps.size() > 1) {
          std::string& pair = steps[1].name;
          size_t const bar = pair.find('|');
          auto const party = [&](std::string p) { return p == skin ? std::string("@skin") : p; };
          pair = party(pair.substr(0, bar)) + "|" + party(pair.substr(bar + 1));
          // A pair is set by its members: a new one, or one whose parties swapped order.
          auto const* key =
              SReflect::GetArrayKey(static_cast<ArrayTypeInfo const&>(*top->_innerTypeInfo));
          auto const members = [&](picojson::value& element) {
            element.get<picojson::object>().erase(key->_member);
            element.get<picojson::object>().erase(key->_pairedMember);
          };
          if (picojson::value before; steps.size() == 2 && json.is<picojson::object>()) {
            members(json);
            if (op == SReflect::EditOp::Set &&
                SReflect::GetJsonAtPath(&inherited, botType, path, before)) {
              members(before);
              if (before == json) {
                return;
              }
            }
            op = SReflect::EditOp::Set;
          }
        }
        BotOverrideEntry entry{
            .at = DynamicString(SReflect::FormatPath(steps)),
            .op = op == SReflect::EditOp::Set    ? BotOverrideOp::Set
                : op == SReflect::EditOp::Insert ? BotOverrideOp::Insert
                                                 : BotOverrideOp::Remove};
        if (!problem.empty()) {
          report(BotComposeSeverity::Error, std::string(entry.at) + ": " + problem);
          problem.clear();
          return;
        }
        entry.value.text = op == SReflect::EditOp::Remove ? "" : DynamicString(json.serialize());
        entries.push_back(std::move(entry));
      });

  // The engine restores each joint's pose by name, with zeros for a joint whose DOF count changed.
  auto const poseField = std::ranges::find_if(botType._fields, Has<attribute::OverridePerJoint>);
  BotPoseByJoint const before = GetBotPoseByJoint(inherited);
  for (auto const& [joint, values] : GetBotPoseByJoint(target)) {
    bool const kept = DofCount(before, joint) == values.size();
    if (kept ? before.at(joint) != values
             : std::ranges::any_of(values, [](real v) { return v != 0_r; })) {
      picojson::array const json(values.begin(), values.end());
      entries.push_back(
          {.at = DynamicString(
               std::string((*poseField)->_name) + "/" + SReflect::QuotePathStep(joint)),
           .value = {DynamicString(picojson::value(json).serialize())}});
    }
  }
  std::ranges::sort(entries, {}, [](BotOverrideEntry const& e) { return std::string_view(e.at); });

  // Leave out what the engine refuses.
  BotPrefab applied = inherited;
  ComposeBotResults results{.reportOverrides = true};
  Error applyErr;
  ApplyBotOverrides(applied, entries, declaringFile, &results, applyErr);
  for (BotComposeIssue const& issue : results.issues) {
    if (issue.severity == BotComposeSeverity::Error) {
      report(
          BotComposeSeverity::Error,
          (issue.path.empty() ? "" : std::string(issue.path) + ": ") + std::string(issue.message));
    }
  }
  if (!applyErr.IsOK() && results.issues.empty()) {
    report(BotComposeSeverity::Error, std::string(applyErr.GetDescription()));
  }
  DynamicArray<BotOverrideEntry> kept;
  if (applyErr.IsOK() && results.overrideEntries.size() == entries.size()) {
    for (size_t i = 0; i < entries.size(); ++i) {
      if (results.overrideEntries[i].status != BotOverrideStatus::Failed) {
        kept.push_back(std::move(entries[i]));
      }
    }
  }
  if (!SReflect::Equal(SReflect::GetTypeInfo<BotPrefab>(), &applied, &target)) {
    report(BotComposeSeverity::Warning, "the entries do not make the edited bot");
  }
  return kept;
}

void superdex::robotics::details::ReportIssue(
    BotComposeIssue issue,
    DynamicArray<BotComposeIssue>* issues) {
  if (issues != nullptr) {
    issues->push_back(std::move(issue));
  } else if (issue.severity == BotComposeSeverity::Error) {
    MOCHI_LOG_ERROR("%s", FormatBotComposeIssue(issue).c_str());
  } else {
    MOCHI_LOG_WARNING("%s", FormatBotComposeIssue(issue).c_str());
  }
}

std::string superdex::robotics::details::CheckOverrideEntry(BotOverrideEntry const& entry) {
  if (entry.replace.empty() && entry.with.empty()) {
    if (!entry.scope.empty()) {
      return "\"scope\" is only valid on a replace/with entry";
    }
    return entry.at.empty() ? R"(an entry needs "at" or "replace")" : "";
  } else if (entry.replace.empty() || entry.with.empty()) {
    return R"(a replace entry needs both "replace" and "with")";
  } else if (
      !entry.at.empty() || !entry.value.text.empty() || !entry.was.text.empty() ||
      entry.op != BotOverrideOp::Set) {
    return R"(a replace entry takes no "at", "value", "op" or "was")";
  } else if (IsGlob(PathStep{.name = std::string(entry.replace)})) {
    return "\"replace\" names one file, not a glob";
  }
  return {};
}

std::string superdex::robotics::CheckModBotJson(picojson::value const& modBotJson) {
  picojson::value const& modsJson = Member(modBotJson, "modifications");
  if (modsJson.contains(SReflect::GetTypeInfo<Override>()._name)) {
    return "modifications is an array of modifications, not an object";
  } else if (!modsJson.is<picojson::array>()) {
    return {};
  }
  auto const& modTypes =
      static_cast<SReflect::VariantTypeInfo const&>(SReflect::GetTypeInfo<BotMod>())._innerTypes;
  auto const& entryType =
      static_cast<StructTypeInfo const&>(SReflect::GetTypeInfo<BotOverrideEntry>());
  auto const& opType =
      static_cast<SReflect::EnumTypeInfo const&>(SReflect::GetTypeInfo<BotOverrideOp>());
  for (picojson::value const& mod : modsJson.get<picojson::array>()) {
    if (!mod.is<picojson::object>() || mod.get<picojson::object>().size() != 1) {
      continue; // Reflection reports it.
    }
    std::string const& type = mod.get<picojson::object>().begin()->first;
    picojson::value const& body = mod.get<picojson::object>().begin()->second;
    if (std::ranges::none_of(modTypes, [&](TypeInfo const* t) { return t->_name == type; })) {
      return Format("unknown modification type '%s'", type.c_str());
    } else if (type != SReflect::GetTypeInfo<Override>()._name) {
      continue;
    }
    // Reflection only logs what it cannot read; in an Override block that fails the load.
    Override block;
    std::vector<SReflect::IssueReport> issues;
    SReflect::FromJsonValue(block, body, SReflect::DeserializeFlags::Default, &issues);
    picojson::value const& entriesJson = Member(body, "entries");
    auto const* entries =
        entriesJson.is<picojson::array>() ? &entriesJson.get<picojson::array>() : nullptr;
    for (size_t j = 0; entries && j < entries->size(); ++j) {
      if (!(*entries)[j].is<picojson::object>()) {
        return Format("Override entry %zu is not an object", j);
      }
      auto const& keys = (*entries)[j].get<picojson::object>();
      if ((keys.contains("replace") || keys.contains("with")) &&
          std::ranges::any_of(std::array{"at", "value", "op", "was"}, [&](char const* key) {
            return keys.contains(key);
          })) {
        return Format(
            R"(Override entry %zu: a replace entry takes no "at", "value", "op" or "was")", j);
      }
      for (auto const& [key, value] : keys) {
        FieldTypeInfo const* field = entryType.FindField(key);
        if (field == nullptr) {
          return Format("Override entry %zu: unknown key '%s'", j, key.c_str());
        } else if (
            field->_innerTypeInfo == &opType &&
            !(value.is<std::string>() && opType.FindItemByName(value.get<std::string>()))) {
          return Format("Override entry %zu: unknown op %s", j, value.serialize().c_str());
        }
      }
    }
    if (!issues.empty()) {
      return "Override: " + issues.front().ToString();
    }
    for (size_t j = 0; j < block.entries.size(); ++j) {
      if (std::string const problem = details::CheckOverrideEntry(block.entries[j]);
          !problem.empty()) {
        return Format("Override entry %zu: %s", j, problem.c_str());
      }
    }
  }
  return {};
}

void superdex::robotics::ForEachOverrideFilePath(
    BotOverrideEntry const& entry,
    SReflect::detail::FunctionRef<void(std::string const& path, FieldTypeInfo const& field)>
        visit) {
  picojson::value value;
  WalkOverrideFilePaths(
      entry,
      SReflect::GetTypeInfo<BotPrefab>(),
      value,
      [&](std::string const& path, FieldTypeInfo const& field) {
        visit(path, field);
        return std::string();
      });
}

void superdex::robotics::RewriteOverrideFilePaths(
    BotOverrideEntry& entry,
    SReflect::detail::FunctionRef<std::string(std::string const& path, FieldTypeInfo const& field)>
        rewrite) {
  RewriteOverrideFilePaths(entry, SReflect::GetTypeInfo<BotPrefab>(), rewrite);
}

void superdex::robotics::RewriteOverrideFilePaths(
    BotOverrideEntry& entry,
    TypeInfo const& rootType,
    SReflect::detail::FunctionRef<std::string(std::string const& path, FieldTypeInfo const& field)>
        rewrite) {
  picojson::value value;
  if (WalkOverrideFilePaths(entry, rootType, value, rewrite)) {
    entry.value.text = DynamicString(value.serialize());
  }
}

bool superdex::robotics::IsPathAtOrUnder(std::string_view candidate, std::string_view prefix) {
  if (prefix.empty() || candidate.size() < prefix.size()) {
    return false;
  }
  if (!candidate.starts_with(prefix)) {
    return false;
  }
  return candidate.size() == prefix.size() || candidate[prefix.size()] == '/';
}

std::string superdex::robotics::ValidateAbstractPathNotStructural(
    TypeInfo const& rootType,
    std::string_view canonicalPath) {
  std::vector<PathStep> steps;
  if (!SReflect::ParsePath(canonicalPath, steps) || steps.empty()) {
    return "abstract path must be a non-empty valid path";
  }
  // Compare TypeInfo by reflected name rather than pointer identity so this holds across
  // shared-library / DLL boundaries (standalone CMake builds with -fvisibility=hidden).
  if (rootType._name != nullptr &&
      std::string_view(rootType._name) ==
          std::string_view(SReflect::GetTypeInfo<BotPrefab>()._name)) {
    std::string_view const top = steps[0].name;
    if (top == "name" || top == "abstract" || top == "controllerCollision" ||
        top == "skinBoneLinks" || top == "nestedSoftBoneLinks" || top == "selfContactFilter" ||
        top == "cycles" || top == "worldFromRoot" || top == "scale") {
      return Format(
          "abstract path '%.*s' targets structural root field '%.*s'",
          static_cast<int>(canonicalPath.size()),
          canonicalPath.data(),
          static_cast<int>(top.size()),
          top.data());
    }
    if ((top == "joints" || top == "links") && steps.size() < 3) {
      return Format(
          "abstract path '%.*s' must target a parameter under '%.*s/<name>/...', not the "
          "structural tree",
          static_cast<int>(canonicalPath.size()),
          canonicalPath.data(),
          static_cast<int>(top.size()),
          top.data());
    }
    if (top == "joints" && steps.size() >= 3) {
      std::string_view const member = steps[2].name;
      for (char const* blocked :
           {"name",
            "type",
            "axis",
            "parentLinkFromJoint",
            "minLimit",
            "maxLimit",
            "effortLimit",
            "velocityLimit",
            "manufacturerArmature"}) {
        if (member == blocked) {
          return Format(
              "abstract path '%.*s' targets structural joint field '%s' (limits, axes and joint "
              "kinematics must stay concrete)",
              static_cast<int>(canonicalPath.size()),
              canonicalPath.data(),
              blocked);
        }
      }
    } else if (top == "links" && steps.size() >= 3) {
      std::string_view const member = steps[2].name;
      for (char const* blocked :
           {"name",
            "parentLink",
            "parentJointFromLink",
            "shape",
            "shapeScale",
            "shapeRotation",
            "shapeTranslation",
            "colliderType",
            "renderModel",
            "renderModelScale",
            "renderModelRotation",
            "renderModelTranslation"}) {
        if (member == blocked) {
          return Format(
              "abstract path '%.*s' targets structural link field '%s' (link tree, shapes and "
              "render models must stay concrete)",
              static_cast<int>(canonicalPath.size()),
              canonicalPath.data(),
              blocked);
        }
      }
    } else if (top == "skin") {
      if (steps.size() < 2) {
        return Format(
            "abstract path '%.*s' must target a parameter under 'skin/...', not the structural "
            "skin block",
            static_cast<int>(canonicalPath.size()),
            canonicalPath.data());
      }
      std::string_view const member = steps[1].name;
      for (char const* blocked :
           {"name",
            "shape",
            "shapeScale",
            "shapeRotation",
            "shapeTranslation",
            "flow",
            "renderModel",
            "renderModelScale",
            "renderModelRotation",
            "renderModelTranslation",
            "boneLinks"}) {
        if (member == blocked) {
          return Format(
              "abstract path '%.*s' targets structural skin field '%s' (skin meshes, transforms "
              "and bindings must stay concrete)",
              static_cast<int>(canonicalPath.size()),
              canonicalPath.data(),
              blocked);
        }
      }
    } else if (top == "nestedSoftActors") {
      if (steps.size() < 3) {
        return Format(
            "abstract path '%.*s' must target a parameter under 'nestedSoftActors/<index>/...', "
            "not the structural soft-actor tree",
            static_cast<int>(canonicalPath.size()),
            canonicalPath.data());
      }
      std::string_view const member = steps[2].name;
      for (char const* blocked :
           {"name",
            "shape",
            "shapeScale",
            "shapeRotation",
            "shapeTranslation",
            "flow",
            "renderModel",
            "renderModelScale",
            "renderModelRotation",
            "renderModelTranslation",
            "boneLinks"}) {
        if (member == blocked) {
          return Format(
              "abstract path '%.*s' targets structural soft-actor field '%s'",
              static_cast<int>(canonicalPath.size()),
              canonicalPath.data(),
              blocked);
        }
      }
    }
  }
  return {};
}

DynamicArray<std::string> superdex::robotics::ResolveAbstractPatterns(
    void const* root,
    TypeInfo const& rootType,
    Span<DynamicString const> patterns,
    std::string& problem) {
  problem.clear();
  if (root == nullptr) {
    problem = "root is null";
    return {};
  }
  std::set<std::string> resolved;

  auto walk = [&](auto& self,
                  void const* value,
                  TypeInfo const* type,
                  FieldTypeInfo const* field,
                  std::vector<PathStep> const& steps,
                  size_t depth,
                  Keys& keys,
                  std::vector<std::string>& out) -> bool {
    if (depth == steps.size()) {
      out.push_back(FormatKeys(keys));
      return true;
    }
    TypeInfo const* curType = type;
    void const* held = value != nullptr ? Unwrap(curType, value) : nullptr;
    if (value == nullptr) {
      while (curType->_coreType == CoreType::CT_optional) {
        curType = static_cast<OptionalTypeInfo const*>(curType)->_innerTypeInfo;
      }
    }
    PathStep const& step = steps[depth];
    if (ArrayTypeInfo const* array = AsKeyedArray(*curType)) {
      if (held == nullptr) {
        return true;
      }
      if (IsIndexStep(step)) {
        problem = Format(
            "abstract pattern step '%s' must name elements by key, not index", step.name.c_str());
        return false;
      }
      DynamicArray<std::string> globPats;
      bool const isGlob = IsGlob(step);
      if (isGlob) {
        globPats = ExpandGlob(step.name, problem);
        if (!problem.empty()) {
          return false;
        }
      }
      auto const* arrayKey = SReflect::GetArrayKey(*array);
      bool const paired = arrayKey != nullptr && !arrayKey->_pairedMember.empty();
      auto const swapPair = [](std::string_view key) -> std::string {
        size_t const bar = key.find('|');
        if (bar == std::string_view::npos) {
          return {};
        }
        return std::string(key.substr(bar + 1)) + "|" + std::string(key.substr(0, bar));
      };
      size_t const n = array->GetNumElements(held);
      for (size_t i = 0; i < n; ++i) {
        std::string const elemKey = SReflect::GetArrayElementKey(*array, held, i);
        std::string const swapped = paired ? swapPair(elemKey) : std::string{};
        bool matched = false;
        if (isGlob) {
          matched =
              GlobMatch(globPats, elemKey) || (!swapped.empty() && GlobMatch(globPats, swapped));
        } else {
          matched = (elemKey == step.name) || (!swapped.empty() && swapped == step.name);
        }
        if (!matched) {
          continue;
        }
        keys.push_back(elemKey);
        bool const ok = self(
            self,
            array->GetElement(held, i),
            array->_innerTypeInfo,
            field,
            steps,
            depth + 1,
            keys,
            out);
        keys.pop_back();
        if (!ok) {
          return false;
        }
      }
      return true;
    }
    if (curType->_coreType == CoreType::CT_struct) {
      if (IsGlob(step)) {
        problem =
            Format("abstract pattern glob '%s' is only valid on keyed arrays", step.name.c_str());
        return false;
      }
      auto const& st = static_cast<StructTypeInfo const&>(*curType);
      FieldTypeInfo const* member = FindMember(st, step.name);
      if (member == nullptr) {
        return true;
      }
      if (member->HasAttribute<attribute::NotOverridable>()) {
        problem =
            Format("abstract pattern cannot target non-overridable field '%s'", member->_name);
        return false;
      }
      keys.push_back(member->_name);
      bool const ok = self(
          self,
          held != nullptr ? member->GetFieldPtr(held) : nullptr,
          member->_innerTypeInfo,
          member,
          steps,
          depth + 1,
          keys,
          out);
      keys.pop_back();
      return ok;
    }
    return true;
  };

  for (DynamicString const& raw : patterns) {
    std::string_view const pat(raw.c_str(), raw.size());
    std::vector<PathStep> steps;
    SReflect::PathError pe;
    if (pat.empty() || !SReflect::ParsePath(pat, steps, &pe) || steps.empty()) {
      problem = Format(
          "invalid abstract pattern '%.*s': %s",
          static_cast<int>(pat.size()),
          pat.data(),
          pe.message.empty() ? "path is empty" : pe.message.c_str());
      return {};
    }
    if (static_cast<int>(steps.size()) > kMaxOverridePathSteps) {
      problem = Format(
          "abstract pattern '%.*s' exceeds max path steps",
          static_cast<int>(pat.size()),
          pat.data());
      return {};
    }
    Keys keys;
    std::vector<std::string> matches;
    if (!walk(walk, root, &rootType, nullptr, steps, 0, keys, matches)) {
      return {};
    }
    if (matches.empty()) {
      problem = Format(
          "abstract pattern '%.*s' matched no paths", static_cast<int>(pat.size()), pat.data());
      return {};
    }
    for (std::string const& canonical : matches) {
      if (std::string const structuralErr = ValidateAbstractPathNotStructural(rootType, canonical);
          !structuralErr.empty()) {
        problem = structuralErr;
        return {};
      }
      resolved.insert(canonical);
    }
  }
  return {resolved.begin(), resolved.end()};
}

namespace {

void CollectReflectedStructLeaves(
    void const* root,
    SReflect::TypeInfo const& rootType,
    std::string_view path,
    std::set<std::string>& outLeaves) {
  (void)SReflect::VisitPath(
      root, rootType, path, [&](void const*, TypeInfo const& type, FieldTypeInfo const*) {
        TypeInfo const* ti = &type;
        while (ti != nullptr && ti->_coreType == CoreType::CT_optional) {
          ti = static_cast<OptionalTypeInfo const*>(ti)->_innerTypeInfo;
        }
        if (ti == nullptr || ti->_coreType != CoreType::CT_struct) {
          return;
        }
        auto const* st = static_cast<StructTypeInfo const*>(ti);
        for (FieldTypeInfo const* field : st->_fields) {
          if (field == nullptr || field->_name == nullptr || field->_name[0] == '\0' ||
              field->_name[0] == '_') {
            continue;
          }
          std::string child(path);
          child.push_back('/');
          child.append(field->_name);
          TypeInfo const* childType = field->_innerTypeInfo;
          while (childType != nullptr && childType->_coreType == CoreType::CT_optional) {
            childType = static_cast<OptionalTypeInfo const*>(childType)->_innerTypeInfo;
          }
          if (childType != nullptr && childType->_coreType == CoreType::CT_struct) {
            size_t const before = outLeaves.size();
            CollectReflectedStructLeaves(root, rootType, child, outLeaves);
            if (outLeaves.size() == before) {
              outLeaves.insert(std::move(child));
            }
          } else {
            outLeaves.insert(std::move(child));
          }
        }
      });
}

} // namespace

void superdex::robotics::details::UpdateAbstractCoverage(
    void const* root,
    SReflect::TypeInfo const& rootType,
    Span<DynamicString const> appliedPaths,
    std::set<std::string>& unresolvedPaths,
    std::map<std::string, std::set<std::string>>& pendingAggregateLeaves) {
  if (appliedPaths.empty() || unresolvedPaths.empty()) {
    return;
  }
  for (auto it = unresolvedPaths.begin(); it != unresolvedPaths.end();) {
    std::string const& pending = *it;
    bool directSatisfied = false;
    bool hasChildWrite = false;
    for (DynamicString const& raw : appliedPaths) {
      std::string_view const w(raw.c_str(), raw.size());
      if (IsPathAtOrUnder(pending, w)) {
        directSatisfied = true;
        break;
      }
      if (w.size() > pending.size() && w.starts_with(pending) && w[pending.size()] == '/') {
        hasChildWrite = true;
      }
    }
    if (directSatisfied) {
      pendingAggregateLeaves.erase(pending);
      it = unresolvedPaths.erase(it);
      continue;
    }
    if (hasChildWrite) {
      auto leafIt = pendingAggregateLeaves.find(pending);
      if (leafIt == pendingAggregateLeaves.end()) {
        std::set<std::string> leaves;
        CollectReflectedStructLeaves(root, rootType, pending, leaves);
        if (!leaves.empty()) {
          leafIt = pendingAggregateLeaves.emplace(pending, std::move(leaves)).first;
        }
      }
      if (leafIt != pendingAggregateLeaves.end()) {
        std::erase_if(leafIt->second, [&](std::string const& leaf) {
          for (DynamicString const& raw : appliedPaths) {
            if (IsPathAtOrUnder(leaf, std::string_view(raw.c_str(), raw.size()))) {
              return true;
            }
          }
          return false;
        });
        if (leafIt->second.empty()) {
          pendingAggregateLeaves.erase(leafIt);
          it = unresolvedPaths.erase(it);
          continue;
        }
      }
    }
    ++it;
  }
}
