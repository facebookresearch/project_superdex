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

SR_WARNING_PUSH()
SR_WARNING_IGNORE_MSVC(4459) // declaration of 'last' hides global declaration
SR_WARNING_IGNORE_MSVC(4706) // assignment within conditional expression
#include <picojson/picojson.h> // picojson (third-party)
SR_WARNING_POP()

#include <algorithm>
#include <cassert>
#include <charconv>
#include <map>
#include <stdexcept>
#include <type_traits>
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

Attribute_ArrayKey const* GetArrayKey(ArrayTypeInfo const& type) {
  return type._innerTypeInfo->_coreType == CoreType::CT_struct
      ? type._innerTypeInfo->GetAttribute<Attribute_ArrayKey>()
      : nullptr;
}

namespace {

struct ArrayKeyConfigError final : std::logic_error {
  using std::logic_error::logic_error;
};

} // namespace

std::string GetArrayElementKey(ArrayTypeInfo const& type, void const* array, size_t index) {
  Attribute_ArrayKey const* const key = GetArrayKey(type);
  assert(key != nullptr);
  auto const& elementType = static_cast<StructTypeInfo const&>(*type._innerTypeInfo);
  auto const read = [&](std::string const& member) {
    FieldTypeInfo const* const field = elementType.FindField(member);
    if (field == nullptr || field->_innerTypeInfo->_coreType != CoreType::CT_string) {
      throw ArrayKeyConfigError(
          "Array key " + Quoted(member) + " is not a string member of " +
          std::string{elementType._name});
    }
    std::string value;
    field->VisitValue(type.GetElement(array, index), [&](void const* text) {
      value = static_cast<StringTypeInfo const&>(*field->_innerTypeInfo).GetString(text);
    });
    return value;
  };
  std::string first = read(key->_member);
  if (key->_pairedMember.empty()) {
    return first;
  }
  std::string const second = read(key->_pairedMember);
  if (first.empty() || second.empty() || first.find('|') != std::string::npos ||
      second.find('|') != std::string::npos) {
    return {};
  }
  return PairKey(first, second);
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
  size_t const bar = step.name.find('|');
  std::string const key = !GetArrayKey(type)->_pairedMember.empty() && bar != std::string::npos
      ? PairKey(
            std::string_view{step.name}.substr(0, bar), std::string_view{step.name}.substr(bar + 1))
      : step.name;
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

// Parse path, then walk it from root to its end.
static bool WalkPath(
    PathWalk& walk,
    WalkNode const& root,
    std::string_view path,
    PathError* outError,
    OnWalkEnd onEnd) {
  walk.rootType = root.type;
  if (!ParsePath(path, walk.steps, &walk.error) || !Walk(walk, root, 0, walk.steps.size(), onEnd)) {
    if (outError != nullptr) {
      *outError = std::move(walk.error);
    }
    return false;
  }
  return true;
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
          return walk.FailAtStep(
              walk.readOnlyStep,
              "Cannot modify value because " + walk.StepName(walk.readOnlyStep) + " is read-only");
        }
        walk.modified = callback(node.value, *node.type, node.field);
        return true;
      });
}

} // namespace SReflect

#endif // SIMPLE_REFLECTION_ENABLE
