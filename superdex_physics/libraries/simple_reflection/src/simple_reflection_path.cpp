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

#include <simple_reflection/simple_reflection_path.h>

#if SIMPLE_REFLECTION_ENABLE

#include <simple_reflection/simple_reflection_console.h>
#include "simple_reflection_path_walk.h"
#include "simple_reflection_utils.h"

SR_WARNING_PUSH()
SR_WARNING_IGNORE_MSVC(4459) // declaration of 'last' hides global declaration
SR_WARNING_IGNORE_MSVC(4706) // assignment within conditional expression
#include <picojson/picojson.h> // picojson (third-party)
SR_WARNING_POP()

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace SReflect {

using namespace detail;

static std::optional<size_t> ParseIndex(std::string_view text) {
  size_t index = 0;
  char const* const end = text.data() + text.size();
  auto const [indexEnd, indexError] = std::from_chars(text.data(), end, index);
  return indexError == std::errc{} && indexEnd == end ? std::optional{index} : std::nullopt;
}

// An unquoted step of '#' and decimal digits is an explicit index into an array.
static std::optional<size_t> ExplicitIndex(PathStep const& step) {
  return !step.isQuoted && step.name.starts_with('#')
      ? ParseIndex(std::string_view{step.name}.substr(1))
      : std::nullopt;
}

bool ParsePath(std::string_view path, std::vector<PathStep>& outSteps, PathError* outError) {
  auto const fail = [&](size_t step, size_t offset, std::string message) {
    if (outError != nullptr) {
      *outError = {.message = std::move(message), .step = step, .offset = offset};
    }
    return false;
  };
  std::string error;
  size_t offset = 0;
  if (!SplitConsolePath(path, outSteps, &error, &offset)) {
    return fail(outSteps.size(), offset, std::move(error));
  }
  for (size_t i = 0; i < outSteps.size(); ++i) {
    PathStep const& step = outSteps[i];
    if (step.isQuoted) {
      continue;
    } else if (step.name.empty()) {
      return fail(i, std::min(step.offset, path.size() - 1), "Unexpected \"/\" after empty string");
    } else if (step.name == "." || step.name == "..") {
      return fail(i, step.offset, "Unsupported " + Quoted(step.name) + " in path");
    }
  }
  return true;
}

// detail::FormatPathStep keeps the older rule for issue paths and map keys.
std::string QuotePathStep(std::string_view name) {
  bool const needsQuotes =
      name.starts_with('#') || name.find_first_of(" \x7F*?{},") != std::string_view::npos;
  return needsQuotes ? Quoted(name) : FormatPathStep(name);
}

std::string FormatPath(std::vector<PathStep> const& steps) {
  std::string path;
  for (PathStep const& step : steps) {
    if (!path.empty()) {
      path += '/';
    }
    path += ExplicitIndex(step) ? step.name : QuotePathStep(step.name);
  }
  return path;
}

std::string FormatPathError(std::string_view path, PathError const& error) {
  return FormatConsoleError(error.message, path, error.offset);
}

// The key text of a pair, in either order
static std::string PairKey(std::string_view a, std::string_view b) {
  return std::string{std::min(a, b)} + "|" + std::string{std::max(a, b)};
}

constexpr std::string_view kVariantTypeArrayKey = "$type";

Attribute_ArrayKey const* GetArrayKey(ArrayTypeInfo const& type) {
  if (type._innerTypeInfo->_coreType == CoreType::CT_struct) {
    return type._innerTypeInfo->GetAttribute<Attribute_ArrayKey>();
  }
  if (type._innerTypeInfo->_coreType == CoreType::CT_variant) {
    auto const& variant = static_cast<VariantTypeInfo const&>(*type._innerTypeInfo);
    if (variant._innerTypes.empty()) {
      return nullptr;
    }
    Attribute_ArrayKey const* common = nullptr;
    for (TypeInfo const* alt : variant._innerTypes) {
      if (alt->_coreType != CoreType::CT_struct) {
        return nullptr;
      }
      auto const* key = alt->GetAttribute<Attribute_ArrayKey>();
      if (key == nullptr) {
        return nullptr;
      }
      if (key->_member == kVariantTypeArrayKey && !key->_pairedMember.empty()) {
        return nullptr;
      }
      if (common == nullptr) {
        common = key;
      } else if (common->_member != key->_member || common->_pairedMember != key->_pairedMember) {
        return nullptr;
      }
    }
    return common;
  }
  return nullptr;
}

namespace {

struct ArrayKeyConfigError final : std::logic_error {
  using std::logic_error::logic_error;
};

} // namespace

// The value of key member of element, a struct of elementType
static std::string
ReadKeyMember(StructTypeInfo const& elementType, std::string const& member, void const* element) {
  FieldTypeInfo const* const field = elementType.FindField(member);
  if (field == nullptr || field->_innerTypeInfo->_coreType != CoreType::CT_string) {
    throw ArrayKeyConfigError(
        "Array key " + Quoted(member) + " is not a string member of " +
        std::string{elementType._name});
  }
  std::string value;
  field->VisitValue(element, [&](void const* text) {
    value = static_cast<StringTypeInfo const&>(*field->_innerTypeInfo).GetString(text);
  });
  return value;
}

static std::string
ElementKey(Attribute_ArrayKey const& key, StructTypeInfo const& elementType, void const* element) {
  std::string first = ReadKeyMember(elementType, key._member, element);
  if (key._pairedMember.empty()) {
    return first;
  }
  std::string const second = ReadKeyMember(elementType, key._pairedMember, element);
  if (first.empty() || second.empty() || first.find('|') != std::string::npos ||
      second.find('|') != std::string::npos) {
    return {};
  }
  return PairKey(first, second);
}

static std::string
ElementKeyForType(Attribute_ArrayKey const& key, TypeInfo const& elementType, void const* element) {
  if (elementType._coreType == CoreType::CT_variant) {
    auto const& variant = static_cast<VariantTypeInfo const&>(elementType);
    size_t const idx = variant.GetInnerTypeIndex(element);
    if (idx >= variant._innerTypes.size()) {
      return {};
    }
    if (key._member == kVariantTypeArrayKey) {
      return std::string{variant._innerTypes[idx]->_name};
    }
    return ElementKey(
        key,
        static_cast<StructTypeInfo const&>(*variant._innerTypes[idx]),
        variant.GetInnerObject(element));
  }
  return ElementKey(key, static_cast<StructTypeInfo const&>(elementType), element);
}

std::string GetArrayElementKey(ArrayTypeInfo const& type, void const* array, size_t index) {
  Attribute_ArrayKey const* const key = GetArrayKey(type);
  assert(key != nullptr);
  return ElementKeyForType(*key, *type._innerTypeInfo, type.GetElement(array, index));
}

// The key a step names in a keyed array. A pair's names may be in either order.
static std::string StepKey(Attribute_ArrayKey const& key, std::string_view name) {
  size_t const bar = name.find('|');
  return !key._pairedMember.empty() && bar != std::string_view::npos
      ? PairKey(name.substr(0, bar), name.substr(bar + 1))
      : std::string{name};
}

/////////////////////////////////////////////////////////////////////////////
// Walking
/////////////////////////////////////////////////////////////////////////////

std::string detail::Quoted(std::string_view name) {
  return picojson::value{std::string{name}}.serialize();
}

std::string detail::MapKeyText(MapTypeInfo const& mapType, void const* key) {
  picojson::value json;
  mapType._keyTypeInfo->SerializeInner(key, json);
  return json.is<std::string>() ? json.get<std::string>() : json.serialize();
}

std::vector<std::string> detail::ArrayStepNames(ArrayTypeInfo const& type, void const* array) {
  size_t const size = type.GetNumElements(array);
  std::vector<std::string> names;
  if (GetArrayKey(type) == nullptr) {
    for (size_t i = 0; i < size; ++i) {
      names.push_back(std::to_string(i));
    }
    return names;
  }
  std::map<std::string, size_t> counts;
  for (size_t i = 0; i < size; ++i) {
    std::string key;
    try {
      key = GetArrayElementKey(type, array, i);
    } catch (ArrayKeyConfigError const&) {
      throw;
    } catch (...) {
      // Fall back to "#<index>" below so one throwing key getter never hides sibling elements.
    }
    ++counts[names.emplace_back(std::move(key))];
  }
  for (size_t i = 0; i < size; ++i) {
    names[i] = !names[i].empty() && counts[names[i]] == 1 ? QuotePathStep(names[i])
                                                          : "#" + std::to_string(i);
  }
  return names;
}

bool detail::Unwrap(WalkNode& node) {
  for (;;) {
    if (node.type->_coreType == CoreType::CT_optional) {
      auto const& optional = static_cast<OptionalTypeInfo const&>(*node.type);
      void const* const inner = optional.GetOptionalValue(node.constValue);
      if (inner == nullptr) {
        return false;
      }
      void* const value = node.value != nullptr ? optional.GetOptionalValue(node.value) : nullptr;
      node = {.value = value, .constValue = inner, .type = optional._innerTypeInfo};
    } else if (node.type->_coreType == CoreType::CT_variant) {
      auto const& variant = static_cast<VariantTypeInfo const&>(*node.type);
      size_t const index = variant.GetInnerTypeIndex(node.constValue);
      if (index >= variant._innerTypes.size()) {
        return false;
      }
      void* const value = node.value != nullptr ? variant.GetInnerObject(node.value) : nullptr;
      node = {
          .value = value,
          .constValue = variant.GetInnerObject(node.constValue),
          .type = variant._innerTypes[index]};
    } else {
      return true;
    }
  }
}

bool detail::FailUnwrap(PathWalk& walk, size_t step, WalkNode const& node) {
  bool const isOptional = node.type->_coreType == CoreType::CT_optional;
  return walk.FailAtStep(
      step,
      std::string{isOptional ? "Optional " : "Variant "} + walk.StepName(step) + " has no value");
}

// The field previously known as name, if any
static FieldTypeInfo const* FindRenamedField(StructTypeInfo const& type, std::string const& name) {
  for (FieldTypeInfo const* field : type._fields) {
    auto const* const previous = field->GetAttribute<Attribute_PreviouslyKnownAs>();
    if (previous != nullptr &&
        std::ranges::find(previous->_previousNames, name) != previous->_previousNames.end()) {
      return field;
    }
  }
  return nullptr;
}

// Find the element of a keyed array that step i names, and pin the step to its index, so a walk
// that runs the path again reaches it even if its key changed, as when the console reads back a
// set. Return false if several elements match.
static bool FindKey(
    PathWalk& walk,
    ArrayTypeInfo const& type,
    void const* array,
    size_t i,
    std::optional<size_t>& outIndex) {
  if (i >= walk.steps.size()) {
    return false;
  }
  PathStep& step = walk.steps[i];
  std::string const key = StepKey(*GetArrayKey(type), step.name);
  if (key.empty()) {
    return true;
  }
  for (size_t j = 0; j < type.GetNumElements(array); ++j) {
    std::string elementKey;
    try {
      elementKey = GetArrayElementKey(type, array, j);
    } catch (ArrayKeyConfigError const&) {
      throw;
    } catch (...) {
      // Isolate throwing key getters per element, matching ArrayStepNames, so healthy siblings
      // remain reachable by key.
      continue;
    }
    if (elementKey != key) {
      continue;
    } else if (outIndex) {
      return walk.FailAtStep(
          i,
          "Ambiguous key " + Quoted(step.name) + ": elements #" + std::to_string(*outIndex) +
              " and #" + std::to_string(j) + " have it");
    }
    outIndex = j;
  }
  if (outIndex) {
    step = {
        .name = "#" + std::to_string(*outIndex),
        .offset = step.offset,
        .length = step.length,
        .isQuoted = false};
  }
  return true;
}

bool detail::FindMember(PathWalk& walk, WalkNode node, size_t i, PathMember& out) {
  walk.step = i;
  if (!Unwrap(node)) {
    return FailUnwrap(walk, i > 0 ? i - 1 : kNoStep, node);
  }
  out.parent = node;
  assert(i < walk.steps.size());
  PathStep const& step = walk.steps[i];
  TypeInfo const& type = *node.type;
  if (type._coreType == CoreType::CT_struct) {
    auto const& structType = static_cast<StructTypeInfo const&>(type);
    out.field = structType.FindField(step.name);
    if (out.field == nullptr && walk.findMethods) {
      out.method = structType.FindMethod(step.name);
    }
    if (out.field == nullptr && out.method == nullptr) {
      out.field = FindRenamedField(structType, step.name);
    }
    if (out.field != nullptr || out.method != nullptr) {
      return true;
    }
  } else if (type._coreType == CoreType::CT_array) {
    auto const& arrayType = static_cast<ArrayTypeInfo const&>(type);
    std::optional<size_t> index = ExplicitIndex(step);
    if (!index && GetArrayKey(arrayType) == nullptr) {
      index = ParseIndex(step.name);
    } else if (!index && !FindKey(walk, arrayType, node.constValue, i, index)) {
      return false;
    }
    if (index && *index < arrayType.GetNumElements(node.constValue)) {
      void* const value =
          node.value != nullptr ? arrayType.GetElement(node.value, *index) : nullptr;
      out.element = {
          .value = value,
          .constValue = arrayType.GetElement(node.constValue, *index),
          .type = arrayType._innerTypeInfo};
      return true;
    }
  } else if (type._coreType == CoreType::CT_map) {
    auto const& mapType = static_cast<MapTypeInfo const&>(type);
    // Enumerate may ignore the callback's request to stop, so later keys must not undo a match.
    bool found = false;
    auto const find = [&](void const* key, auto* value) {
      if (!found && MapKeyText(mapType, key) == step.name) {
        found = true;
        if constexpr (std::is_same_v<decltype(value), void*>) {
          out.element = {value, value, mapType._valueTypeInfo};
        } else {
          out.element = {nullptr, value, mapType._valueTypeInfo};
        }
      }
      return !found;
    };
    if (node.value != nullptr) {
      mapType.Enumerate(node.value, find);
    } else {
      mapType.Enumerate(node.constValue, find);
    }
    if (found) {
      return true;
    }
  } else if (i > 0) {
    return walk.FailAt(i, step.offset - 1, "Unexpected \"/\" after value " + walk.StepName(i - 1));
  }
  return walk.FailAtStep(i, Quoted(step.name) + " not found");
}

bool detail::Walk(PathWalk& walk, WalkNode const& node, size_t i, size_t end, OnWalkEnd onEnd) {
  if (i == end) {
    return onEnd(node);
  }
  PathMember member;
  if (!FindMember(walk, node, i, member)) {
    return false;
  }
  if (member.method != nullptr) {
    if (i + 1 >= walk.steps.size()) {
      return false;
    }
    return walk.FailAt(
        i + 1,
        walk.steps[i + 1].offset - 1,
        "Unexpected \"/\" after method " + Quoted(member.method->_name));
  } else if (member.field == nullptr) {
    return Walk(walk, member.element, i + 1, end, onEnd);
  }
  FieldTypeInfo const& field = *member.field;
  TypeInfo const* const type = field._innerTypeInfo;
  bool ok = false;
  if (member.parent.value != nullptr && !walk.IsReadOnly(field)) {
    field.ModifyValue(member.parent.value, [&](void* value) {
      ok = Walk(
          walk,
          {.value = value, .constValue = value, .type = type, .field = &field},
          i + 1,
          end,
          onEnd);
      walk.step = i; // An exception from the setter is reported at this step
      return walk.modified;
    });
  } else {
    if (walk.readOnlyStep == kNoStep && walk.IsReadOnly(field)) {
      walk.readOnlyStep = i;
    }
    field.VisitValue(member.parent.constValue, [&](void const* value) {
      ok = Walk(
          walk,
          {.value = nullptr, .constValue = value, .type = type, .field = &field},
          i + 1,
          end,
          onEnd);
    });
  }
  return ok;
}

/////////////////////////////////////////////////////////////////////////////
// VisitPath and ModifyPath
/////////////////////////////////////////////////////////////////////////////

// Parse path, then walk it from root, leaving its last unwalked steps.
static bool WalkPath(
    PathWalk& walk,
    WalkNode const& root,
    std::string_view path,
    PathError* outError,
    OnWalkEnd onEnd,
    size_t unwalked = 0) {
  walk.rootType = root.type;
  bool const ok = ParsePath(path, walk.steps, &walk.error) &&
      (walk.steps.size() >= unwalked || walk.FailAt(0, 0, "Path names no element")) &&
      Walk(walk, root, 0, walk.steps.size() - unwalked, onEnd);
  if (!ok && outError != nullptr) {
    *outError = std::move(walk.error);
  }
  return ok;
}

static bool FailReadOnly(PathWalk& walk) {
  return walk.FailAtStep(
      walk.readOnlyStep,
      "Cannot modify value because " + walk.StepName(walk.readOnlyStep) + " is read-only");
}

bool VisitPath(
    void const* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    FunctionRef<void(void const* value, TypeInfo const& type, FieldTypeInfo const* field)> callback,
    PathError* outError) {
  PathWalk walk;
  return WalkPath(
      walk,
      {.value = nullptr, .constValue = obj, .type = &typeInfo},
      path,
      outError,
      [&](WalkNode const& node) {
        callback(node.constValue, *node.type, node.field);
        return true;
      });
}

bool ModifyPath(
    void* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    FunctionRef<bool(void* value, TypeInfo const& type, FieldTypeInfo const* field)> callback,
    PathError* outError) {
  PathWalk walk;
  return WalkPath(
      walk,
      {.value = obj, .constValue = obj, .type = &typeInfo},
      path,
      outError,
      [&](WalkNode const& node) {
        if (node.value == nullptr) {
          return FailReadOnly(walk);
        }
        walk.modified = callback(node.value, *node.type, node.field);
        return true;
      });
}

/////////////////////////////////////////////////////////////////////////////
// Values at a path
/////////////////////////////////////////////////////////////////////////////

// Write each empty optional member of value as null into json, its serialization, which leaves
// them out, so that reading json into a default value empties them.
static void AddNulls(TypeInfo const& type, void const* value, picojson::value& json) {
  if (type._coreType == CoreType::CT_struct && json.is<picojson::object>()) {
    picojson::object& members = json.get<picojson::object>();
    void* defaults = nullptr;
    SR_DEFER(type.Delete(defaults));
    for (FieldTypeInfo const* field : static_cast<StructTypeInfo const&>(type)._fields) {
      if (field->HasAttribute<Attribute_DoNotSerialize>() || field->IsReadOnly()) {
        continue;
      }
      // A missing member is empty, or equal to its default under Attribute_DoNotSerializeDefaults
      field->VisitValue(value, [&](void const* member) {
        auto const found = members.find(field->_name);
        if (found != members.end()) {
          AddNulls(*field->_innerTypeInfo, member, found->second);
        } else if (
            field->_innerTypeInfo->_coreType == CoreType::CT_optional &&
            !static_cast<OptionalTypeInfo const&>(*field->_innerTypeInfo)
                 .GetOptionalValue(member)) {
          members.emplace(field->_name, picojson::value{});
        } else if (defaults != nullptr || (defaults = type.New()) != nullptr) {
          // Pruned as equal to its default by serialization, which can hide nested empty optionals
          field->VisitValue(defaults, [&](void const* defaultMember) {
            if (!Equal(*field->_innerTypeInfo, member, defaultMember)) {
              picojson::value full;
              field->SerializeValue(member, full);
              AddNulls(*field->_innerTypeInfo, member, full);
              members.emplace(field->_name, std::move(full));
            }
          });
        }
      });
    }
  } else if (type._coreType == CoreType::CT_optional) {
    auto const& optional = static_cast<OptionalTypeInfo const&>(type);
    if (void const* const inner = optional.GetOptionalValue(value)) {
      AddNulls(*optional._innerTypeInfo, inner, json);
    }
  } else if (type._coreType == CoreType::CT_variant && json.is<picojson::object>()) {
    auto const& variant = static_cast<VariantTypeInfo const&>(type);
    size_t const index = variant.GetInnerTypeIndex(value);
    if (index < variant._innerTypes.size()) {
      AddNulls(
          *variant._innerTypes[index],
          variant.GetInnerObject(value),
          json.get<picojson::object>().begin()->second);
    }
  } else if (type._coreType == CoreType::CT_array && json.is<picojson::array>()) {
    auto const& array = static_cast<ArrayTypeInfo const&>(type);
    picojson::array& elements = json.get<picojson::array>();
    for (size_t i = 0; i < elements.size() && array._innerTypeInfo->_coreType != CoreType::CT_bool;
         ++i) {
      AddNulls(*array._innerTypeInfo, array.GetElement(value, i), elements[i]);
    }
  } else if (type._coreType == CoreType::CT_map && json.is<picojson::object>()) {
    auto const& map = static_cast<MapTypeInfo const&>(type);
    map.Enumerate(value, [&](void const* key, void const* entry) {
      AddNulls(*map._valueTypeInfo, entry, json.get<picojson::object>()[MapKeyText(map, key)]);
      return true;
    });
  }
}

// Write value, of type, as JSON, through field if it holds the value, with empty optionals as null.
static void WriteJson(
    TypeInfo const& type,
    FieldTypeInfo const* field,
    void const* value,
    picojson::value& out) {
  if (field != nullptr) {
    field->SerializeValue(value, out);
  } else {
    type.SerializeInner(value, out);
  }
  AddNulls(type, value, out);
}

// Read json into value, a default value of type, through field if it holds the value. Add json's
// issues to issues, with path prepended. Return false if it had any.
static bool ReadJson(
    TypeInfo const& type,
    FieldTypeInfo const* field,
    picojson::value const& json,
    void* value,
    std::string_view path,
    std::vector<IssueReport>& issues) {
  if (value == nullptr) {
    issues.push_back({std::string{path}, Format("Cannot construct a %s", type._name)});
    return false;
  }
  DeserializeContext context{DeserializeFlags::Default};
  context.DeserializeValue(field != nullptr ? *field : type, json, value);
  std::vector<IssueReport> found = context.TakeIssues();
  for (IssueReport& issue : found) {
    if (!path.empty()) {
      issue._path = issue._path.empty() ? std::string{path} : std::string{path} + "/" + issue._path;
    }
    issues.push_back(std::move(issue));
  }
  return found.empty();
}

// Give issues to outIssues, or log them if it is null. Return whether there were none.
static bool ReturnIssues(std::vector<IssueReport>& issues, std::vector<IssueReport>* outIssues) {
  bool const none = issues.empty();
  if (outIssues != nullptr) {
    *outIssues = std::move(issues);
  } else {
    for (IssueReport const& issue : issues) {
      SR_LOG("%s", issue.ToString().c_str());
      (void)issue;
    }
  }
  return none;
}

bool GetJsonAtPath(
    void const* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    picojson::value& outJson,
    PathError* outError) {
  return VisitPath(
      obj,
      typeInfo,
      path,
      [&](void const* value, TypeInfo const& type, FieldTypeInfo const* field) {
        WriteJson(type, field, value, outJson);
      },
      outError);
}

bool SetJsonAtPath(
    void* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    picojson::value const& json,
    PathError* outError,
    std::vector<IssueReport>* outIssues) {
  std::vector<IssueReport> issues;
  bool const resolved = ModifyPath(
      obj,
      typeInfo,
      path,
      [&](void* value, TypeInfo const& type, FieldTypeInfo const* field) {
        void* const read = type.New();
        SR_DEFER(type.Delete(read));
        if (!ReadJson(type, field, json, read, path, issues)) {
          return false;
        }
        type.Set(read, value);
        return true;
      },
      outError);
  return ReturnIssues(issues, outIssues) && resolved;
}

using OnArray =
    FunctionRef<bool(PathWalk& walk, ArrayTypeInfo const& type, void* array, size_t step)>;
using OnMap = FunctionRef<bool(PathWalk& walk, MapTypeInfo const& type, void* map, size_t step)>;

// Walk to the resizable keyed array (or string-keyed map when onMap is provided) that holds the
// element path's last step names, and invoke the callback with it and the index of that step.
static bool ModifyArrayAt(
    void* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    PathError* outError,
    OnArray onArray,
    OnMap onMap) {
  PathWalk walk;
  auto const onEnd = [&](WalkNode const& end) {
    size_t const last = walk.steps.size() - 1;
    size_t const containerStep = last > 0 ? last - 1 : kNoStep;
    WalkNode node = end;
    if (!Unwrap(node)) {
      return FailUnwrap(walk, containerStep, node);
    }
    if (node.type->_coreType == CoreType::CT_map) {
      auto const& mapType = static_cast<MapTypeInfo const&>(*node.type);
      if (mapType._keyTypeInfo->_coreType != CoreType::CT_string) {
        return walk.FailAtStep(
            containerStep, walk.StepName(containerStep) + " is not a string-keyed map");
      } else if (node.value == nullptr) {
        return FailReadOnly(walk);
      }
      walk.modified = onMap(walk, mapType, node.value, last);
      return walk.modified;
    }
    auto const* const type = node.type->_coreType == CoreType::CT_array
        ? static_cast<ArrayTypeInfo const*>(node.type)
        : nullptr;
    if (type == nullptr || !type->CanResize() || GetArrayKey(*type) == nullptr) {
      return walk.FailAtStep(
          containerStep, walk.StepName(containerStep) + " is not a resizable keyed array");
    } else if (node.value == nullptr) {
      return FailReadOnly(walk);
    }
    walk.modified = onArray(walk, *type, node.value, last);
    return walk.modified;
  };
  return WalkPath(
      walk, {.value = obj, .constValue = obj, .type = &typeInfo}, path, outError, onEnd, 1);
}

static bool FailElementOps(PathWalk& walk, size_t step) {
  size_t const arrayStep = step > 0 ? step - 1 : kNoStep;
  return walk.FailAtStep(arrayStep, walk.StepName(arrayStep) + " cannot insert or erase elements");
}

bool InsertAtPath(
    void* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    picojson::value const& json,
    PathError* outError,
    std::vector<IssueReport>* outIssues) {
  std::vector<IssueReport> issues;
  bool const ok = ModifyArrayAt(
      obj,
      typeInfo,
      path,
      outError,
      [&](PathWalk& walk, ArrayTypeInfo const& type, void* array, size_t i) {
        PathStep const& step = walk.steps[i];
        Attribute_ArrayKey const& key = *GetArrayKey(type);
        if (step.name.empty() || ExplicitIndex(step)) {
          return walk.FailAtStep(i, "Expected the key of the new element");
        }
        std::string const expected = StepKey(key, step.name);
        for (size_t j = 0; j < type.GetNumElements(array); ++j) {
          if (GetArrayElementKey(type, array, j) == expected) {
            return walk.FailAtStep(i, "Key " + Quoted(step.name) + " already exists");
          }
        }
        picojson::value withKey = json;
        auto const injectKey = [&](picojson::object& members) {
          size_t const bar = key._pairedMember.empty() ? std::string::npos : step.name.find('|');
          members.emplace(key._member, step.name.substr(0, bar));
          if (bar != std::string::npos) {
            members.emplace(key._pairedMember, step.name.substr(bar + 1));
          }
        };
        if (withKey.is<picojson::object>()) {
          auto& members = withKey.get<picojson::object>();
          if (type._innerTypeInfo->_coreType == CoreType::CT_variant) {
            if (key._member == kVariantTypeArrayKey) {
              auto const& variant = static_cast<VariantTypeInfo const&>(*type._innerTypeInfo);
              bool const alreadyWrapped = members.size() == 1 &&
                  std::ranges::any_of(variant._innerTypes, [&](TypeInfo const* alt) {
                                            return alt->_name == members.begin()->first;
                                          });
              if (!alreadyWrapped) {
                picojson::object wrapped;
                wrapped.emplace(step.name, withKey);
                withKey = picojson::value{wrapped};
              }
            } else if (members.size() == 1 && members.begin()->second.is<picojson::object>()) {
              injectKey(members.begin()->second.get<picojson::object>());
            }
          } else {
            injectKey(members);
          }
        }
        TypeInfo const& elementType = *type._innerTypeInfo;
        void* const element = elementType.New();
        SR_DEFER(elementType.Delete(element));
        if (!ReadJson(elementType, nullptr, withKey, element, path, issues)) {
          return false;
        }
        std::string const actual = ElementKeyForType(key, elementType, element);
        if (actual != expected) {
          issues.push_back(
              {std::string{path}, "Key " + Quoted(actual) + " does not match the path"});
          return false;
        }
        return type.InsertElement(array, type.GetNumElements(array), element) ||
            FailElementOps(walk, i);
      },
      [&](PathWalk& walk, MapTypeInfo const& type, void* map, size_t i) {
        PathStep const& step = walk.steps[i];
        if (step.name.empty()) {
          return walk.FailAtStep(i, "Expected the key of the new map entry");
        }
        bool exists = false;
        type.Enumerate(const_cast<void const*>(map), [&](void const* key, void const*) -> bool {
          if (detail::MapKeyText(type, key) == step.name) {
            exists = true;
            return false;
          }
          return true;
        });
        if (exists) {
          return walk.FailAtStep(i, "Key " + Quoted(step.name) + " already exists");
        }
        TypeInfo const& keyType = *type._keyTypeInfo;
        TypeInfo const& valType = *type._valueTypeInfo;
        void* const keyObj = keyType.New();
        SR_DEFER(keyType.Delete(keyObj));
        void* const valObj = valType.New();
        SR_DEFER(valType.Delete(valObj));
        if (!ReadJson(keyType, nullptr, picojson::value{step.name}, keyObj, path, issues) ||
            !ReadJson(valType, nullptr, json, valObj, path, issues)) {
          return false;
        }
        return type.Insert(map, keyObj, valObj) || FailElementOps(walk, i);
      });
  return ReturnIssues(issues, outIssues) && ok;
}

bool RemoveAtPath(void* obj, TypeInfo const& typeInfo, std::string_view path, PathError* outError) {
  return ModifyArrayAt(
      obj,
      typeInfo,
      path,
      outError,
      [&](PathWalk& walk, ArrayTypeInfo const& type, void* array, size_t i) {
        if (walk.steps[i].name.empty()) {
          return walk.FailAtStep(i, "Expected an element key or index");
        }
        // FindMember rewrites a key to "#<index>"
        PathMember member;
        if (!FindMember(walk, {.value = array, .constValue = array, .type = &type}, i, member)) {
          return false;
        }
        std::optional<size_t> const index = ExplicitIndex(walk.steps[i]);
        if (!index) {
          return walk.FailAtStep(i, "Expected an element key or index");
        }
        return type.EraseElement(array, *index) || FailElementOps(walk, i);
      },
      [&](PathWalk& walk, MapTypeInfo const& type, void* map, size_t i) {
        PathStep const& step = walk.steps[i];
        if (step.name.empty()) {
          return walk.FailAtStep(i, "Expected a map entry key");
        }
        TypeInfo const& keyType = *type._keyTypeInfo;
        void* const keyObj = keyType.New();
        SR_DEFER(keyType.Delete(keyObj));
        std::vector<IssueReport> issues;
        if (!ReadJson(keyType, nullptr, picojson::value{step.name}, keyObj, path, issues)) {
          return walk.FailAtStep(i, "Key " + Quoted(step.name) + " not found");
        }
        if (!type.Remove(map, keyObj)) {
          return walk.FailAtStep(i, "Key " + Quoted(step.name) + " not found");
        }
        return true;
      });
}

/////////////////////////////////////////////////////////////////////////////
// Diff and Equal
/////////////////////////////////////////////////////////////////////////////

namespace {

using OnEdit = FunctionRef<void(std::string const& path, EditOp op, picojson::value const& value)>;

struct DiffStep {
  std::string_view name;
  bool isKey = false;
};

// The value at a path, as a set there writes it
struct PathValue {
  TypeInfo const* type;
  FieldTypeInfo const* field; // Holds the value, if any
  void const* value;
};

// Compares two values of a type. Without onEdit, it only finds whether they differ, and stops at
// the first difference.
class Differ {
 public:
  explicit Differ(OnEdit const* onEdit) : _onEdit(onEdit) {}

  // at is b's value at the current path, which holds b in optionals and variants
  void Compare(TypeInfo const& type, void const* a, void const* b, PathValue const& at);

  [[nodiscard]] bool Differs() const {
    return _differs;
  }

 private:
  [[nodiscard]] bool Stopped() const {
    return _differs && _onEdit == nullptr;
  }

  void CompareStruct(StructTypeInfo const& type, void const* a, void const* b);
  bool
  CompareKeyed(ArrayTypeInfo const& type, void const* a, void const* b, FieldTypeInfo const* field);
  void Emit(EditOp op, PathValue const* at);

  OnEdit const* _onEdit;
  std::vector<DiffStep> _steps;
  std::vector<StructTypeInfo const*> _enclosingStructs;
  bool _differs = false;
};

} // namespace

bool Equal(TypeInfo const& typeInfo, void const* a, void const* b) {
  Differ differ{nullptr};
  differ.Compare(typeInfo, a, b, {.type = &typeInfo, .field = nullptr, .value = b});
  return !differ.Differs();
}

void Diff(TypeInfo const& typeInfo, void const* a, void const* b, OnEdit onEdit) {
  Differ{&onEdit}.Compare(typeInfo, a, b, {.type = &typeInfo, .field = nullptr, .value = b});
}

template <typename T>
static bool NumbersEqual(void const* a, void const* b) {
  T const x = *static_cast<T const*>(a);
  T const y = *static_cast<T const*>(b);
  return x == y || (std::isnan(x) && std::isnan(y));
}

// Fallback equality for CT_bool vectors and opaque CT_other custom types (ordinary floats/doubles,
// structs, arrays, optionals, variants, and maps are compared structurally via NumbersEqual where
// NaN == NaN). Because picojson::value::serialize() throws on non-finite floats, catch and treat
// non-serializable opaque values as unequal rather than crashing Equal().
static bool JsonEqual(TypeInfo const& type, void const* a, void const* b) {
  try {
    picojson::value x;
    picojson::value y;
    type.SerializeInner(a, x);
    type.SerializeInner(b, y);
    return x.serialize() == y.serialize();
  } catch (std::runtime_error const&) {
    return false;
  }
}

static std::string MapKeyForEqual(MapTypeInfo const& mapType, void const* key) {
  if (mapType._keyTypeInfo->_coreType == CoreType::CT_float) {
    float const v = *static_cast<float const*>(key);
    if (std::isnan(v)) {
      return "nan";
    }
    if (std::isinf(v)) {
      return v < 0 ? "-inf" : "inf";
    }
  } else if (mapType._keyTypeInfo->_coreType == CoreType::CT_double) {
    double const v = *static_cast<double const*>(key);
    if (std::isnan(v)) {
      return "nan";
    }
    if (std::isinf(v)) {
      return v < 0 ? "-inf" : "inf";
    }
  }
  return MapKeyText(mapType, key);
}

// Fields with Attribute_JsonString compare as the JSON they hold
static bool JsonStringsEqual(FieldTypeInfo const& field, void const* a, void const* b) {
  picojson::value x;
  picojson::value y;
  field.SerializeValue(a, x);
  field.SerializeValue(b, y);
  return x.serialize() == y.serialize();
}

static bool ArraysEqual(ArrayTypeInfo const& type, void const* a, void const* b) {
  size_t const size = type.GetNumElements(a);
  if (size != type.GetNumElements(b)) {
    return false;
  } else if (type._innerTypeInfo->_coreType == CoreType::CT_bool) {
    return JsonEqual(type, a, b); // std::vector<bool> has no element addresses
  }
  for (size_t i = 0; i < size; ++i) {
    if (!Equal(*type._innerTypeInfo, type.GetElement(a, i), type.GetElement(b, i))) {
      return false;
    }
  }
  return true;
}

static bool MatricesEqual(MatrixTypeInfo const& type, void const* a, void const* b) {
  MatrixTypeInfo::Layout const layout = type.GetLayout(a);
  MatrixTypeInfo::Layout const layoutB = type.GetLayout(b);
  if (layout._numRows != layoutB._numRows || layout._numColumns != layoutB._numColumns) {
    return false;
  }
  for (size_t row = 0; row < layout._numRows; ++row) {
    for (size_t column = 0; column < layout._numColumns; ++column) {
      if (!Equal(
              *type._innerTypeInfo,
              type.GetElement(a, row, column),
              type.GetElement(b, row, column))) {
        return false;
      }
    }
  }
  return true;
}

static bool MapsEqual(MapTypeInfo const& type, void const* a, void const* b) {
  if (type.GetNumKeys(a) != type.GetNumKeys(b)) {
    return false;
  }
  std::map<std::string, void const*> valuesB;
  type.Enumerate(b, [&](void const* key, void const* value) {
    valuesB.emplace(MapKeyForEqual(type, key), value);
    return true;
  });
  // Enumerate may ignore the callback's request to stop
  bool equal = true;
  type.Enumerate(a, [&](void const* key, void const* value) {
    auto const found = equal ? valuesB.find(MapKeyForEqual(type, key)) : valuesB.end();
    equal = found != valuesB.end() && Equal(*type._valueTypeInfo, value, found->second);
    return equal;
  });
  return equal;
}

// Whether a and b, which Differ compares as whole values, are equal
static bool LeafEqual(TypeInfo const& type, void const* a, void const* b) {
  switch (type._coreType) {
    case CoreType::CT_string: {
      auto const& stringType = static_cast<StringTypeInfo const&>(type);
      return stringType.GetString(a) == stringType.GetString(b);
    }
    case CoreType::CT_bool:
    case CoreType::CT_uint8:
    case CoreType::CT_int8:
    case CoreType::CT_uint16:
    case CoreType::CT_int16:
    case CoreType::CT_uint32:
    case CoreType::CT_int32:
    case CoreType::CT_uint64:
    case CoreType::CT_int64:
      return type.ToUInt64(a) == type.ToUInt64(b);
    case CoreType::CT_float:
      return NumbersEqual<float>(a, b);
    case CoreType::CT_double:
      return NumbersEqual<double>(a, b);
    case CoreType::CT_enum: {
      auto const& enumType = static_cast<EnumTypeInfo const&>(type);
      return enumType.GetValue(a) == enumType.GetValue(b);
    }
    case CoreType::CT_array:
      return ArraysEqual(static_cast<ArrayTypeInfo const&>(type), a, b);
    case CoreType::CT_matrix:
      return MatricesEqual(static_cast<MatrixTypeInfo const&>(type), a, b);
    case CoreType::CT_map:
      return MapsEqual(static_cast<MapTypeInfo const&>(type), a, b);
    case CoreType::CT_optional: {
      // Differ compares the values of two optionals that have one
      auto const& optional = static_cast<OptionalTypeInfo const&>(type);
      return optional.GetOptionalValue(a) == nullptr && optional.GetOptionalValue(b) == nullptr;
    }
    case CoreType::CT_variant: {
      // Differ compares the values of two variants that hold the same alternative
      auto const& variant = static_cast<VariantTypeInfo const&>(type);
      return variant.GetInnerTypeIndex(a) >= variant._innerTypes.size() &&
          variant.GetInnerTypeIndex(b) >= variant._innerTypes.size();
    }
    case CoreType::CT_struct:
    case CoreType::CT_field:
    case CoreType::CT_other:
    case CoreType::X_Invalid:
    case CoreType::X_Count:
      break;
  }
  return JsonEqual(type, a, b);
}

// The keys of the elements of a keyed array, or nullopt if one is empty or shared
static std::optional<std::vector<std::string>> UniqueKeys(
    ArrayTypeInfo const& type,
    void const* array) {
  std::vector<std::string> keys;
  for (size_t i = 0; i < type.GetNumElements(array); ++i) {
    if (keys.emplace_back(GetArrayElementKey(type, array, i)).empty()) {
      return std::nullopt;
    }
  }
  std::vector<std::string_view> sorted(keys.begin(), keys.end());
  std::ranges::sort(sorted);
  if (std::ranges::adjacent_find(sorted) != sorted.end()) {
    return std::nullopt;
  }
  return keys;
}

// Whether any serializable field inside enclosing carries Attribute_IndexRef naming arrayName
// (without crossing a nested struct that declares its own field of the same name).
static bool TypeHasDirectArrayAlternative(TypeInfo const* type) {
  if (type == nullptr) {
    return false;
  }
  if (type->_coreType == CoreType::CT_array) {
    return true;
  }
  if (type->_coreType == CoreType::CT_optional) {
    return TypeHasDirectArrayAlternative(
        static_cast<OptionalTypeInfo const*>(type)->_innerTypeInfo);
  }
  if (type->_coreType == CoreType::CT_variant) {
    auto const& v = static_cast<VariantTypeInfo const&>(*type);
    return std::ranges::any_of(
        v._innerTypes, [](TypeInfo const* inner) { return TypeHasDirectArrayAlternative(inner); });
  }
  return false;
}

static bool TypeReferencesArrayByIndex(
    TypeInfo const& type,
    std::string_view arrayName,
    bool isRoot,
    std::unordered_set<TypeInfo const*>& visited) {
  if (!visited.insert(&type).second) {
    return false;
  }
  switch (type._coreType) {
    case CoreType::CT_struct: {
      auto const& s = static_cast<StructTypeInfo const&>(type);
      if (!isRoot) {
        if (FieldTypeInfo const* const shadow = s.FindField(arrayName);
            shadow != nullptr && TypeHasDirectArrayAlternative(shadow->_innerTypeInfo)) {
          return false;
        }
      }
      for (FieldTypeInfo const* f : s._fields) {
        if (f->HasAttribute<Attribute_DoNotSerialize>() || f->IsReadOnly()) {
          continue;
        }
        if (auto const* const ref = f->GetAttribute<Attribute_IndexRef>();
            ref != nullptr && ref->_array == arrayName) {
          return true;
        }
        if (TypeReferencesArrayByIndex(*f->_innerTypeInfo, arrayName, false, visited)) {
          return true;
        }
      }
      return false;
    }
    case CoreType::CT_array:
      return TypeReferencesArrayByIndex(
          *static_cast<ArrayTypeInfo const&>(type)._innerTypeInfo, arrayName, false, visited);
    case CoreType::CT_optional:
      return TypeReferencesArrayByIndex(
          *static_cast<OptionalTypeInfo const&>(type)._innerTypeInfo, arrayName, false, visited);
    case CoreType::CT_map:
      return TypeReferencesArrayByIndex(
          *static_cast<MapTypeInfo const&>(type)._valueTypeInfo, arrayName, false, visited);
    case CoreType::CT_variant: {
      auto const& v = static_cast<VariantTypeInfo const&>(type);
      return std::ranges::any_of(v._innerTypes, [&](TypeInfo const* inner) {
        return TypeReferencesArrayByIndex(*inner, arrayName, false, visited);
      });
    }
    case CoreType::CT_matrix:
      return TypeReferencesArrayByIndex(
          *static_cast<MatrixTypeInfo const&>(type)._innerTypeInfo, arrayName, false, visited);
    case CoreType::CT_bool:
    case CoreType::CT_uint8:
    case CoreType::CT_int8:
    case CoreType::CT_uint16:
    case CoreType::CT_int16:
    case CoreType::CT_uint32:
    case CoreType::CT_int32:
    case CoreType::CT_uint64:
    case CoreType::CT_int64:
    case CoreType::CT_float:
    case CoreType::CT_double:
    case CoreType::CT_string:
    case CoreType::CT_enum:
    case CoreType::CT_field:
    case CoreType::CT_other:
    case CoreType::X_Invalid:
    case CoreType::X_Count:
      break;
  }
  return false;
}

static bool FieldOwnsArray(TypeInfo const* fieldType, TypeInfo const& arrayType) {
  if (fieldType == nullptr) {
    return false;
  }
  if (fieldType == &arrayType) {
    return true;
  }
  if (fieldType->_coreType == CoreType::CT_optional) {
    return FieldOwnsArray(
        static_cast<OptionalTypeInfo const*>(fieldType)->_innerTypeInfo, arrayType);
  }
  if (fieldType->_coreType == CoreType::CT_variant) {
    auto const& v = static_cast<VariantTypeInfo const&>(*fieldType);
    return std::ranges::any_of(
        v._innerTypes, [&](TypeInfo const* inner) { return FieldOwnsArray(inner, arrayType); });
  }
  return false;
}

static bool StructReferencesArrayByIndex(
    StructTypeInfo const& enclosing,
    std::string_view arrayName) {
  std::unordered_set<TypeInfo const*> visited;
  return TypeReferencesArrayByIndex(enclosing, arrayName, true, visited);
}

void Differ::Compare(TypeInfo const& type, void const* a, void const* b, PathValue const& at) {
  if (type._coreType == CoreType::CT_struct) {
    CompareStruct(static_cast<StructTypeInfo const&>(type), a, b);
    return;
  } else if (type._coreType == CoreType::CT_array) {
    FieldTypeInfo const* const field = FieldOwnsArray(at.type, type) ? at.field : nullptr;
    if (CompareKeyed(static_cast<ArrayTypeInfo const&>(type), a, b, field)) {
      return;
    }
  } else if (type._coreType == CoreType::CT_optional) {
    auto const& optional = static_cast<OptionalTypeInfo const&>(type);
    void const* const valueA = optional.GetOptionalValue(a);
    void const* const valueB = optional.GetOptionalValue(b);
    if (valueA != nullptr && valueB != nullptr) {
      Compare(*optional._innerTypeInfo, valueA, valueB, at);
      return;
    }
  } else if (type._coreType == CoreType::CT_variant) {
    auto const& variant = static_cast<VariantTypeInfo const&>(type);
    size_t const index = variant.GetInnerTypeIndex(a);
    if (index < variant._innerTypes.size() && index == variant.GetInnerTypeIndex(b)) {
      Compare(
          *variant._innerTypes[index], variant.GetInnerObject(a), variant.GetInnerObject(b), at);
      return;
    }
  }
  bool const isJsonString =
      &type == at.type && at.field != nullptr && at.field->HasAttribute<Attribute_JsonString>();
  if (!(isJsonString ? JsonStringsEqual(*at.field, a, b) : LeafEqual(type, a, b))) {
    Emit(EditOp::Set, &at);
  }
}

void Differ::CompareStruct(StructTypeInfo const& type, void const* a, void const* b) {
  _enclosingStructs.push_back(&type);
  SR_DEFER(_enclosingStructs.pop_back());
  for (FieldTypeInfo const* field : type._fields) {
    if (Stopped()) {
      return;
    } else if (field->HasAttribute<Attribute_DoNotSerialize>() || field->IsReadOnly()) {
      continue;
    }
    _steps.push_back({.name = field->_name});
    field->VisitValue(a, [&](void const* valueA) {
      field->VisitValue(b, [&](void const* valueB) {
        Compare(
            *field->_innerTypeInfo,
            valueA,
            valueB,
            {.type = field->_innerTypeInfo, .field = field, .value = valueB});
      });
    });
    _steps.pop_back();
  }
}

// Compare a resizable keyed array per key. Return false if its elements cannot all be named by key,
// or if an Attribute_IndexRef on the enclosing struct depends on element positions that keyed
// remove-and-append edits would not preserve.
bool Differ::CompareKeyed(
    ArrayTypeInfo const& type,
    void const* a,
    void const* b,
    FieldTypeInfo const* field) {
  Attribute_ArrayKey const* const key = GetArrayKey(type);
  if (key == nullptr || !type.CanResize()) {
    return false;
  }
  std::optional<std::vector<std::string>> const keysA = UniqueKeys(type, a);
  std::optional<std::vector<std::string>> const keysB = UniqueKeys(type, b);
  if (!keysA || !keysB) {
    return false;
  }
  std::map<std::string_view, size_t> unmatchedB;
  for (size_t j = 0; j < keysB->size(); ++j) {
    unmatchedB.emplace((*keysB)[j], j);
  }
  if (field != nullptr && !_enclosingStructs.empty() &&
      StructReferencesArrayByIndex(*_enclosingStructs.back(), field->_name)) {
    std::unordered_set<std::string_view> const setA(keysA->begin(), keysA->end());
    std::vector<std::string_view> postKeys;
    postKeys.reserve(keysB->size());
    for (std::string const& k : *keysA) {
      if (unmatchedB.contains(k)) {
        postKeys.push_back(k);
      }
    }
    for (std::string const& k : *keysB) {
      if (!setA.contains(k)) {
        postKeys.push_back(k);
      }
    }
    if (postKeys.size() != keysB->size() ||
        !std::equal(postKeys.begin(), postKeys.end(), keysB->begin())) {
      return false;
    }
  }
  TypeInfo const& elementType = *type._innerTypeInfo;
  if (!key->_pairedMember.empty() && elementType._coreType != CoreType::CT_struct) {
    return false;
  }
  for (size_t i = 0; i < keysA->size() && !Stopped(); ++i) {
    _steps.push_back({.name = (*keysA)[i], .isKey = true});
    auto const found = unmatchedB.find((*keysA)[i]);
    if (found == unmatchedB.end()) {
      Emit(EditOp::Remove, nullptr);
    } else {
      void const* const elementA = type.GetElement(a, i);
      void const* const elementB = type.GetElement(b, found->second);
      unmatchedB.erase(found);
      // Members of a pair may be swapped, and setting one would change the key mid-edit
      bool const swapped = !key->_pairedMember.empty() &&
          ReadKeyMember(static_cast<StructTypeInfo const&>(elementType), key->_member, elementA) !=
              ReadKeyMember(
                  static_cast<StructTypeInfo const&>(elementType), key->_member, elementB);
      PathValue const at{.type = &elementType, .field = nullptr, .value = elementB};
      if (swapped) {
        Emit(EditOp::Set, &at);
      } else {
        Compare(elementType, elementA, elementB, at);
      }
    }
    _steps.pop_back();
  }
  for (size_t j = 0; j < keysB->size() && !Stopped(); ++j) {
    if (unmatchedB.contains((*keysB)[j])) {
      _steps.push_back({.name = (*keysB)[j], .isKey = true});
      PathValue const at{.type = &elementType, .field = nullptr, .value = type.GetElement(b, j)};
      Emit(EditOp::Insert, &at);
      _steps.pop_back();
    }
  }
  return true;
}

void Differ::Emit(EditOp op, PathValue const* at) {
  _differs = true;
  if (_onEdit == nullptr) {
    return;
  }
  std::vector<PathStep> steps;
  steps.reserve(_steps.size());
  for (DiffStep const& step : _steps) {
    steps.push_back(
        {.name = std::string{step.name}, .offset = 0, .length = 0, .isQuoted = step.isKey});
  }
  picojson::value json;
  if (at != nullptr) {
    WriteJson(*at->type, at->field, at->value, json);
  }
  (*_onEdit)(FormatPath(steps), op, json);
}

} // namespace SReflect

#endif // SIMPLE_REFLECTION_ENABLE
