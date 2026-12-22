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

#include <Eigen/Core>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::control::detail {

using Json = nlohmann::json;

class SpecError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/* Reads one JSON object, tracking which keys were read so leftovers can be rejected. */
class Fields {
 public:
  Fields(Json const& json, std::string path) : _json(json), _path(std::move(path)) {
    if (!_json.is_object()) {
      throw SpecError((_path.empty() ? std::string("spec") : _path) + " must be an object");
    }
  }

  [[nodiscard]] bool Has(std::string_view key) const {
    return _json.contains(key);
  }

  /* Accepts key, if present, without reading it. */
  void Skip(std::string_view key) {
    if (Has(key)) {
      _read.emplace(key);
    }
  }

  Fields Object(std::string_view key) {
    return {Get(key), Name(key)};
  }

  double Number(std::string_view key) {
    Json const& value = Get(key);
    if (!value.is_number()) {
      throw SpecError(Name(key) + " must be a number");
    }
    return value.get<double>();
  }

  int32_t Integer(std::string_view key) {
    Json const& value = Get(key);
    if (!value.is_number_integer()) {
      throw SpecError(Name(key) + " must be an integer");
    }
    return value.get<int32_t>();
  }

  int64_t NonnegativeInteger(std::string_view key) {
    Json const& value = Get(key);
    if (!value.is_number_integer() || value.get<int64_t>() < 0) {
      throw SpecError(Name(key) + " must be a nonnegative integer");
    }
    return value.get<int64_t>();
  }

  std::string String(std::string_view key) {
    Json const& value = Get(key);
    if (!value.is_string()) {
      throw SpecError(Name(key) + " must be a string");
    }
    return value.get<std::string>();
  }

  std::vector<std::string> Strings(std::string_view key) {
    Json const& value = Get(key);
    std::vector<std::string> strings;
    if (value.is_array()) {
      for (Json const& item : value) {
        if (!item.is_string()) {
          break;
        }
        strings.push_back(item.get<std::string>());
      }
    }
    if (!value.is_array() || strings.size() != value.size()) {
      throw SpecError(Name(key) + " must be an array of strings");
    }
    return strings;
  }

  /* An array of objects, each read with its own Fields. */
  std::vector<Fields> Objects(std::string_view key) {
    Json const& value = Get(key);
    if (!value.is_array()) {
      throw SpecError(Name(key) + " must be an array of objects");
    }
    std::vector<Fields> objects;
    objects.reserve(value.size());
    for (size_t index = 0; index < value.size(); ++index) {
      objects.emplace_back(value[index], Name(key) + "[" + std::to_string(index) + "]");
    }
    return objects;
  }

  bool Bool(std::string_view key) {
    Json const& value = Get(key);
    if (!value.is_boolean()) {
      throw SpecError(Name(key) + " must be true or false");
    }
    return value.get<bool>();
  }

  /* Exactly size numbers. */
  Eigen::VectorXd Fixed(std::string_view key, Eigen::Index size) {
    Json const& value = Get(key);
    if (!value.is_array() || static_cast<Eigen::Index>(value.size()) != size) {
      throw SpecError(Name(key) + " must be an array of " + std::to_string(size) + " numbers");
    }
    return Numbers(key, value);
  }

  /* One number per controlled joint, or one number for every joint. */
  Eigen::VectorXd PerJoint(std::string_view key, Eigen::Index joints) {
    Json const& value = Get(key);
    if (value.is_number()) {
      return Eigen::VectorXd::Constant(joints, value.get<double>());
    }
    if (!value.is_array() || static_cast<Eigen::Index>(value.size()) != joints) {
      throw SpecError(
          Name(key) + " must be a number or an array of " + std::to_string(joints) +
          " numbers (one per controlled joint)");
    }
    return Numbers(key, value);
  }

  /* PerJoint, or empty when the key is absent. */
  Eigen::VectorXd OptionalPerJoint(std::string_view key, Eigen::Index joints) {
    return Has(key) ? PerJoint(key, joints) : Eigen::VectorXd();
  }

  /* Marks key as read and returns its raw JSON value. */
  Json const& Raw(std::string_view key) {
    return Get(key);
  }

  Eigen::VectorXd Vector(std::string_view key) {
    Json const& value = Get(key);
    if (!value.is_array()) {
      throw SpecError(Name(key) + " must be an array of numbers");
    }
    return Numbers(key, value);
  }

  /* Qualified path for error messages. */
  [[nodiscard]] std::string Path(std::string_view key) const {
    return Name(key);
  }

  /* Rejects any key that was not read. */
  void Finish() const {
    for (auto const& item : _json.items()) {
      if (_read.count(item.key()) == 0) {
        throw SpecError("unknown key " + Name(item.key()));
      }
    }
  }

 private:
  Json const& Get(std::string_view key) {
    auto const found = _json.find(key);
    if (found == _json.end()) {
      throw SpecError(Name(key) + " is required");
    }
    _read.emplace(key);
    return *found;
  }

  [[nodiscard]] Eigen::VectorXd Numbers(std::string_view key, Json const& array) const {
    Eigen::VectorXd values(static_cast<Eigen::Index>(array.size()));
    for (size_t index = 0; index < array.size(); ++index) {
      if (!array[index].is_number()) {
        throw SpecError(Name(key) + " must contain only numbers");
      }
      values[static_cast<Eigen::Index>(index)] = array[index].get<double>();
    }
    return values;
  }

  [[nodiscard]] std::string Name(std::string_view key) const {
    return _path.empty() ? std::string(key) : _path + "." + std::string(key);
  }

  Json const& _json;
  std::string _path;
  std::set<std::string, std::less<>> _read;
};

} // namespace superdex::control::detail
