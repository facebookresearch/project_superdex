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

#include <simple_reflection/simple_reflection.h>

#if SIMPLE_REFLECTION_ENABLE

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace SReflect {

/**
One step of a path (see ParsePath).
*/
struct PathStep {
  std::string name; // Decoded name: a quoted step's string value, otherwise the text as written
  size_t offset = 0; // Position of the step's first character in the path
  size_t length = 0; // Length of the step as written, including quotes
  bool isQuoted = false;
};

/**
Where and why a path failed to parse or resolve.
*/
struct PathError {
  std::string message;
  size_t step = 0; // Index of the failing step
  size_t offset = 0; // Byte offset of the problem in the path
};

/**
Split a path into steps. Steps are separated by '/', and a step that starts with '"' is a JSON
string, so it can hold any name. An empty path has no steps and names the root.

Return false if a quoted step is unterminated, is not a valid JSON string, or is followed by
anything but '/', or if an unquoted step is empty, "." or "..". Then outError describes the
problem and outSteps is unspecified.
*/
[[nodiscard]] bool
ParsePath(std::string_view path, std::vector<PathStep>& outSteps, PathError* outError = nullptr);

/**
Write a name as one path step: as it is, or as a JSON string if it is empty, is "." or "..", starts
with '#', or contains '/', '"', whitespace, a control character, or one of "*?{},".
*/
[[nodiscard]] std::string QuotePathStep(std::string_view name);

/**
Write steps as a path that ParsePath reads back as the same names. Each name is written as a
literal, so its quoting may change: a caller whose quoting carries meaning, such as glob
characters, formats those steps itself. An unquoted step of '#' and decimal digits is an explicit
index and is written as it is; set isQuoted for a name that looks like one.
*/
[[nodiscard]] std::string FormatPath(std::vector<PathStep> const& steps);

/**
The error as three lines: the message, the path, and a '^' under the problem.
*/
[[nodiscard]] std::string FormatPathError(std::string_view path, PathError const& error);

/**
Resolve path in obj, described by typeInfo, and call callback with the value it names, its type,
and the field or property it is, if any. The callback runs while property values are alive.

Steps:
  - A struct field or property by name, or by a name in its Attribute_PreviouslyKnownAs.
  - An array element by decimal index. If the element type has Attribute_ArrayKey, by key instead,
    and the key of a pair matches in either order. An element whose key is empty is reachable
    only by index. "#<n>", unquoted, is index n in any array.
  - A map value by key, written as the key's JSON text, or as the string for a string key.
  - Optionals and variants add no step: the next step applies to the held value, and an empty
    optional or valueless variant before a step is an error. A path that ends at an optional or
    variant names it.

Return false if the path does not parse or resolve, setting outError if non-null. Exceptions from
getters, setters and the callback propagate.
*/
bool VisitPath(
    void const* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    detail::FunctionRef<void(void const* value, TypeInfo const& type, FieldTypeInfo const* field)>
        callback,
    PathError* outError = nullptr);

/**
VisitPath for a mutable value. The callback returns whether it modified the value: only then are
the setters of properties on the path called, innermost first. Fails without calling the callback
if a getter-only property is on the path. Attribute_ReadOnly, an editor hint, does not block it.
*/
bool ModifyPath(
    void* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    detail::FunctionRef<bool(void* value, TypeInfo const& type, FieldTypeInfo const* field)>
        callback,
    PathError* outError = nullptr);

// Uses GetFinalTypeInfo(*obj)
template <typename T>
bool VisitPath(
    T const* obj,
    std::string_view path,
    detail::FunctionRef<void(void const* value, TypeInfo const& type, FieldTypeInfo const* field)>
        callback,
    PathError* outError = nullptr) {
  return VisitPath(static_cast<void const*>(obj), GetFinalTypeInfo(*obj), path, callback, outError);
}

// Uses GetFinalTypeInfo(*obj)
template <typename T>
bool ModifyPath(
    T* obj,
    std::string_view path,
    detail::FunctionRef<bool(void* value, TypeInfo const& type, FieldTypeInfo const* field)>
        callback,
    PathError* outError = nullptr) {
  return ModifyPath(static_cast<void*>(obj), GetFinalTypeInfo(*obj), path, callback, outError);
}

// The Attribute_ArrayKey of the array's element type, or nullptr if its elements are not keyed.
[[nodiscard]] Attribute_ArrayKey const* GetArrayKey(ArrayTypeInfo const& type);

/**
The key of element index of a keyed array: its key member, or a pair's two members sorted and
joined by '|'. Empty if a member is empty or a pair's member contains '|'. Throws std::logic_error
if Attribute_ArrayKey names a member that is not a string field or property.
*/
[[nodiscard]] std::string
GetArrayElementKey(ArrayTypeInfo const& type, void const* array, size_t index);

/**
Write the value at path as it appears in a file, except that empty optionals, which a file leaves
out, are null. A field with Attribute_JsonString is the JSON its string holds. Return false if the
path does not resolve.
*/
bool GetJsonAtPath(
    void const* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    picojson::value& outJson,
    PathError* outError = nullptr);

/**
Replace the value at path with json: read json into a default value of its type, then assign it, so
members and elements json omits get their defaults. At an optional, null clears it and any other
value gives it one.

json's issues (see FromJsonString), with path prepended to theirs, go to outIssues, or are logged if
it is null. Return false, leaving obj unchanged, if the path does not resolve or json has issues.
*/
bool SetJsonAtPath(
    void* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    picojson::value const& json,
    PathError* outError = nullptr,
    std::vector<IssueReport>* outIssues = nullptr);

/**
Append an element to the resizable keyed array that holds path's last step, a key no element has.
The element is read from json as SetJsonAtPath reads it, with the key members json omits taken from
the step. Fails if an element has the key, or if json's key differs from the step.
*/
bool InsertAtPath(
    void* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    picojson::value const& json,
    PathError* outError = nullptr,
    std::vector<IssueReport>* outIssues = nullptr);

/**
Erase the element of a resizable keyed array that path's last step names, by key or "#<n>", keeping
the order of the others.
*/
bool RemoveAtPath(
    void* obj,
    TypeInfo const& typeInfo,
    std::string_view path,
    PathError* outError = nullptr);

enum class EditOp {
  Set, // SetJsonAtPath
  Insert, // InsertAtPath
  Remove, // RemoveAtPath
};

/**
Call onEdit with each edit that turns a into b, both of type typeInfo: its path, operation and
value, which is null for Remove and writes empty optionals as null. Applying the removes, then the
inserts, then the sets to a makes it equal to b, with inserted elements at the end of their arrays.

  - A struct differs per field, skipping fields with Attribute_DoNotSerialize and read-only
    properties.
  - A resizable keyed array differs per key, in any order: elements whose key only a has are
    removed, elements whose key only b has are inserted, and common keys differ per element. If an
    element of a or b has an empty or shared key, the array is one value.
  - An optional or variant whose presence or alternative differs is one value. Otherwise the value
    it holds differs, with no step of its own.
  - Anything else is one value: numbers, strings, enums, fixed-size and unkeyed arrays, matrices
    and maps. Numbers are equal if their values are, so -0 equals 0, and NaN equals NaN.

Inserts and removes apply only to arrays that support element insert and erase (see
ArrayTypeInfo::InsertElement). Values write as JSON, so an engaged optional holding an empty
optional writes as null, and types without their own TypeInfo kind, such as std::pair, write and
compare by their JSON. Throws if a value to write holds NaN or infinity, which JSON cannot show.
Equal does not.
*/
void Diff(
    TypeInfo const& typeInfo,
    void const* a,
    void const* b,
    detail::FunctionRef<void(std::string const& path, EditOp op, picojson::value const& value)>
        onEdit);

// Whether Diff finds no edits between a and b, both of type typeInfo. Stops at the first
// difference.
[[nodiscard]] bool Equal(TypeInfo const& typeInfo, void const* a, void const* b);

} // namespace SReflect

#endif // SIMPLE_REFLECTION_ENABLE
