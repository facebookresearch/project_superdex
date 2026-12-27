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

#include <picojson/picojson.h>

#include <cstddef>
#include <optional>
#include <string>

namespace superdex::lab {

/* picojson's parse context, stopping at the first key an object repeats (`repeated`), whose later
   value picojson would otherwise keep. */
class UniqueKeys : public picojson::default_parse_context {
 public:
  // The vendored and standalone builds need the same nesting bound, even on picojson versions
  // without a default depth limit. Children share the parent's remaining container budget.
  static constexpr unsigned int kMaxContainerDepth = 100;

  UniqueKeys(
      picojson::value* out,
      std::optional<std::string>& repeated,
      unsigned int containersLeft = kMaxContainerDepth)
      : default_parse_context(out), _repeated(repeated), _containersLeft(containersLeft) {}

  bool parse_array_start() {
    return _containersLeft != 0 && default_parse_context::parse_array_start();
  }

  bool parse_object_start() {
    return _containersLeft != 0 && default_parse_context::parse_object_start();
  }

  template <typename Iter>
  bool parse_array_item(picojson::input<Iter>& in, size_t /*index*/) {
    picojson::array& items = out_->get<picojson::array>();
    items.emplace_back();
    UniqueKeys item{&items.back(), _repeated, _containersLeft - 1};
    return picojson::_parse(item, in);
  }

  template <typename Iter>
  bool parse_object_item(picojson::input<Iter>& in, std::string const& key) {
    picojson::object& fields = out_->get<picojson::object>();
    if (fields.contains(key)) {
      _repeated = key;
      return false;
    }
    UniqueKeys field{&fields[key], _repeated, _containersLeft - 1};
    return picojson::_parse(field, in);
  }

 private:
  std::optional<std::string>& _repeated;
  unsigned int _containersLeft;
};

} // namespace superdex::lab
