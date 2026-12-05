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

#include <superdex_lab/params.h>

#include <mochi_core/utils/json_utils.h>

#include <picojson/picojson.h>

#include <cctype>
#include <cstddef>

namespace superdex::lab {

#if MOCHI_USE_REFLECTION

namespace {

/* UnknownName for `json`, read as `type`, at `path` ("" for the root). */
std::string
FindUnknown(SReflect::TypeInfo const& type, picojson::value const& json, std::string const& path) {
  using SReflect::CoreType;
  CoreType const core = type._coreType;
  if (core == CoreType::CT_struct && json.is<picojson::object>()) {
    auto const& structType = static_cast<SReflect::StructTypeInfo const&>(type);
    bool const strict = !structType.HasAttribute<SReflect::Attribute_IgnoreExtraneousFields>();
    for (auto const& [key, value] : json.get<picojson::object>()) {
      std::string const at = path.empty() ? key : path + "." + key;
      SReflect::FieldTypeInfo const* const field = structType.FindField(key);
      if (field == nullptr) {
        if (strict) {
          return "unknown key '" + at + "'";
        }
        continue;
      }
      if (std::string problem = FindUnknown(*field->_innerTypeInfo, value, at); !problem.empty()) {
        return problem;
      }
    }
  } else if (core == CoreType::CT_optional) {
    return FindUnknown(
        *static_cast<SReflect::OptionalTypeInfo const&>(type)._innerTypeInfo, json, path);
  } else if (core == CoreType::CT_array && json.is<picojson::array>()) {
    auto const& inner = *static_cast<SReflect::ArrayTypeInfo const&>(type)._innerTypeInfo;
    picojson::array const& items = json.get<picojson::array>();
    for (std::size_t i = 0; i < items.size(); ++i) {
      std::string problem = FindUnknown(inner, items[i], path + "[" + std::to_string(i) + "]");
      if (!problem.empty()) {
        return problem;
      }
    }
  } else if (core == CoreType::CT_map && json.is<picojson::object>()) {
    auto const& inner = *static_cast<SReflect::MapTypeInfo const&>(type)._valueTypeInfo;
    for (auto const& [key, value] : json.get<picojson::object>()) {
      if (std::string problem = FindUnknown(inner, value, path + "." + key); !problem.empty()) {
        return problem;
      }
    }
  } else if (core == CoreType::CT_enum && json.is<std::string>()) {
    // Simple Reflection reads a value starting with a digit as the item's number, and leaves the
    // field as it was for an empty one.
    std::string const& name = json.get<std::string>();
    if (name.empty() ||
        (std::isdigit(static_cast<unsigned char>(name[0])) == 0 &&
         static_cast<SReflect::EnumTypeInfo const&>(type).FindItemByName(name) == nullptr)) {
      return "unknown value '" + name + "' for '" + path + "'";
    }
  }
  return {};
}

} // namespace

std::string UnknownName(SReflect::TypeInfo const& type, std::string const& json) {
  mochi::Error error;
  picojson::value const value = mochi::ParseJsonFromString(json, error);
  return error.IsOK() ? FindUnknown(type, value, {}) : std::string{};
}

std::string MissingKey(
    SReflect::TypeInfo const& type,
    std::string const& json,
    std::initializer_list<std::string_view> required) {
  auto const& structType = static_cast<SReflect::StructTypeInfo const&>(type);
  for (std::string_view const name : required) {
    if (structType.FindField(name) == nullptr) {
      return "required key '" + std::string{name} + "' is no field of the params";
    }
  }
  mochi::Error error;
  picojson::value const value =
      json.empty() ? picojson::value{picojson::object{}} : mochi::ParseJsonFromString(json, error);
  if (!value.is<picojson::object>()) {
    return "params are no object";
  }
  picojson::object const& keys = value.get<picojson::object>();
  for (std::string_view const name : required) {
    auto const found = keys.find(std::string{name});
    if (found == keys.end()) {
      return "missing key '" + std::string{name} + "'";
    }
    // A null would leave an optional field unset, the kind's own fallback.
    if (found->second.is<picojson::null>()) {
      return "required key '" + std::string{name} + "' is null";
    }
  }
  return {};
}

#endif

std::string KindBind::UnreadParam() const {
  if (_paramsRead || _params.empty()) {
    return {};
  }
  mochi::Error error;
  picojson::value const value = mochi::ParseJsonFromString(_params, error);
  if (!value.is<picojson::object>()) {
    return _params;
  }
  picojson::object const& keys = value.get<picojson::object>();
  return keys.empty() ? std::string{} : keys.begin()->first;
}

void KindBind::Fail(std::string message) {
  if (_error.empty()) {
    _error = std::move(message);
  }
}

} // namespace superdex::lab
