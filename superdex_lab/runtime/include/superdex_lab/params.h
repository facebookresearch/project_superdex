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

#include <mochi_core/utils/reflection.h>

#include <exception>
#include <initializer_list>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace superdex::lab {

/// What every kind's `make` binds through (see BindContext, TermBind): its params, read into the
/// kind's reflected params struct, and its failure, which refuses the lab file.
class KindBind {
 public:
  /// `params`: a JSON object as text, empty for none.
  explicit KindBind(std::string params) : _params{std::move(params)} {}

  /// The params as `T`, a reflected struct whose fields are the keys (see ReadParams); a problem
  /// fails the bind. A kind that reads no params takes none: a key given to it fails the bind.
  template <typename T>
  [[nodiscard]] T Params();
  /// As Params(), and each of `required` must be a key of the params with a value other than null:
  /// a kind's constant that has no default. A missing key fails the bind ("params: missing key
  /// 'x'"), as do a null one and a required name that is no field of `T`. A key given under a
  /// field's PreviouslyKnownAs name counts as missing.
  template <typename T>
  [[nodiscard]] T Params(std::initializer_list<std::string_view> required);
  /// A key of the params that no Params call read (non-object params whole), or empty.
  [[nodiscard]] std::string UnreadParam() const;

  /// Refuses the lab file; the first message is kept.
  void Fail(std::string message);
  [[nodiscard]] bool Failed() const {
    return !_error.empty();
  }
  [[nodiscard]] std::string const& Error() const {
    return _error;
  }

 private:
  std::string _params;
  bool _paramsRead = false;
  std::string _error;
};

// Reading params needs Mochi reflection, which Mochi's own targets turn on (MOCHI_USE_REFLECTION).
#if MOCHI_USE_REFLECTION

/// The first key of `json`, JSON text read as `type`, that has no field, or the first enum value
/// that names no item (an empty one included), as a problem naming it with its path, e.g.
/// "unknown key 'actions[1].clampToSoftLimit'"; empty for none. Values of other types are not
/// checked, nor variants, matrices, DoNotSerialize fields or PreviouslyKnownAs names.
[[nodiscard]] std::string UnknownName(SReflect::TypeInfo const& type, std::string const& json);

/// Reads `json`, a JSON object as text (empty text is the empty object), into `out`, a reflected
/// struct whose fields are the keys, as the lab file's loader reads it and robotics controllers
/// read their init args: an unknown key (named, see UnknownName) or a value of the wrong type is
/// refused, and absent keys keep `out`'s values. Returns the problem, or empty.
template <typename T>
[[nodiscard]] std::string ReadParams(std::string const& json, T& out) {
  std::string const text = json.empty() ? std::string{"{}"} : json;
  SReflect::IssueList issues;
  try {
    SReflect::FromJsonString(out, text, SReflect::DeserializeFlags::Default, &issues);
  } catch (std::exception const& e) {
    return std::string{"a value does not fit its field: "} + e.what();
  }
  std::string unknown = UnknownName(SReflect::GetTypeInfo<T>(), text);
  if (!unknown.empty()) {
    return unknown;
  }
  return !issues.empty() ? std::string{"values do not fit their fields"} : std::string{};
}

/// The first of `required` that is no field of `type`, a reflected struct, or else the first that
/// is no key of `json`, a JSON object as text (empty text is the empty object), as a problem naming
/// it; empty for none.
[[nodiscard]] std::string MissingKey(
    SReflect::TypeInfo const& type,
    std::string const& json,
    std::initializer_list<std::string_view> required);

template <typename T>
T KindBind::Params() {
  T params{};
  _paramsRead = true;
  if (std::string problem = ReadParams(_params, params); !problem.empty()) {
    Fail("params: " + problem);
  }
  return params;
}

template <typename T>
T KindBind::Params(std::initializer_list<std::string_view> required) {
  static_assert(std::is_class_v<T>, "a kind's params are a reflected struct");
  T params = Params<T>();
  if (std::string problem = MissingKey(SReflect::GetTypeInfo<T>(), _params, required);
      !problem.empty()) {
    Fail("params: " + problem);
  }
  return params;
}

#endif

} // namespace superdex::lab
