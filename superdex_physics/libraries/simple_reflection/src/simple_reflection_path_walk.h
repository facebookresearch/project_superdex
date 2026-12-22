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

#include <simple_reflection/simple_reflection_path.h>

#include <cassert>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Internal to the simple_reflection library: the path walker shared by VisitPath, ModifyPath and
// the console.
namespace SReflect::detail {

constexpr size_t kNoStep = std::numeric_limits<size_t>::max();

// A value reached by walking a path. value is null when the walk is const. field is the field or
// property holding the value, if any.
struct WalkNode {
  void* value = nullptr;
  void const* constValue = nullptr;
  TypeInfo const* type = nullptr;
  FieldTypeInfo const* field = nullptr;
};

// What a path step names
struct PathMember {
  WalkNode parent; // Holds the member, with optionals and variants unwrapped
  FieldTypeInfo const* field = nullptr;
  MethodInfo const* method = nullptr;
  WalkNode element; // An array element or map value, when there is no field or method
};

// A name as a JSON string, for messages
[[nodiscard]] std::string Quoted(std::string_view name);

// Read-only for the console, which also respects the editor hint Attribute_ReadOnly
[[nodiscard]] inline bool IsReadOnlyMember(FieldTypeInfo const& field) {
  return field.IsReadOnly() || field.HasAttribute<Attribute_ReadOnly>();
}

struct PathWalk {
  std::vector<PathStep> steps;
  TypeInfo const* rootType = nullptr;
  std::optional<PathStep> rootStep; // The step that reached the root, if any
  size_t rootOffset = 0; // Where errors about the root point if there is no rootStep
  bool findMethods = false;
  bool readOnlyAttribute = false; // Members with Attribute_ReadOnly are read-only
  size_t step = kNoStep; // The step being processed, which exceptions are reported at
  // The first read-only member on the path. A mutable walk is const after it.
  size_t readOnlyStep = kNoStep;
  bool modified = false; // The value was modified, so setters on the path run
  PathError error;

  bool FailAt(size_t i, size_t offset, std::string message) {
    error = {.message = std::move(message), .step = i == kNoStep ? 0 : i, .offset = offset};
    return false;
  }

  // Step i, or for kNoStep the step that reached the root, if any.
  [[nodiscard]] PathStep const* Step(size_t i) const {
    if (i != kNoStep) {
      assert(i < steps.size());
      return &steps[i];
    }
    return rootStep ? &*rootStep : nullptr;
  }

  // Report an error at step i, or at the root itself for kNoStep.
  bool FailAtStep(size_t i, std::string message) {
    PathStep const* const pathStep = Step(i);
    return FailAt(i, pathStep != nullptr ? pathStep->offset : rootOffset, std::move(message));
  }

  // The root is named by its type when no step reached it.
  [[nodiscard]] std::string StepName(size_t i) const {
    PathStep const* const pathStep = Step(i);
    return pathStep != nullptr ? Quoted(pathStep->name) : std::string{rootType->_name};
  }

  [[nodiscard]] bool IsReadOnly(FieldTypeInfo const& field) const {
    return readOnlyAttribute ? IsReadOnlyMember(field) : field.IsReadOnly();
  }
};

// The text that names a map key in a path: its JSON text, as in MapTypeInfo::SerializeInner.
[[nodiscard]] std::string MapKeyText(MapTypeInfo const& mapType, void const* key);

// The path step that names each element of an array. Elements of a keyed array are named by key,
// or by "#<index>" when their key is empty or shared with another element.
[[nodiscard]] std::vector<std::string> ArrayStepNames(ArrayTypeInfo const& type, void const* array);

// Replace node with the value inside its optionals and variants. Return false, with node at the
// optional or variant, if an optional is empty or a variant is valueless.
bool Unwrap(WalkNode& node);

// Report that step reached node, an empty optional or a valueless variant.
bool FailUnwrap(PathWalk& walk, size_t step, WalkNode const& node);

// Unwrap node, then find what step i names in it. A keyed step is rewritten to the element's index.
bool FindMember(PathWalk& walk, WalkNode node, size_t i, PathMember& out);

using OnWalkEnd = FunctionRef<bool(WalkNode const& node)>;

// Walk steps [i, end) from node, then call onEnd with the value reached. Each member is stepped
// into inside the previous member's callback, so property values stay alive for the rest of the
// walk. A writable property is written back after the rest of the walk only if walk.modified.
bool Walk(PathWalk& walk, WalkNode const& node, size_t i, size_t end, OnWalkEnd onEnd);

} // namespace SReflect::detail
