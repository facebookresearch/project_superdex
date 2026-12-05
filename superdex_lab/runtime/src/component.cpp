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

#include <superdex_lab/component.h>

#include <algorithm>
#include <utility>

namespace superdex::lab {

int Outputs::Declare(std::string name, int width, bool isPose) {
  if (width < 1 || (isPose && width != 7) || Find(name) >= 0) {
    return -1;
  }
  _names.push_back(std::move(name));
  _offsets.push_back(static_cast<int>(_values.size()));
  _widths.push_back(width);
  _poses.push_back(isPose);
  _values.resize(_values.size() + width);
  Restore(Size() - 1);
  return Size() - 1;
}

void Outputs::Clear() {
  for (int slot = 0; slot < Size(); ++slot) {
    Restore(slot);
  }
}

void Outputs::Restore(int slot) {
  mochi::Span<float> const values = Write(slot);
  std::fill(values.begin(), values.end(), 0.0f);
  if (_poses[slot]) {
    values.back() = 1.0f; // the identity quaternion's w
  }
}

int Outputs::Find(std::string_view name) const {
  auto const found = std::find(_names.begin(), _names.end(), name);
  return found == _names.end() ? -1 : static_cast<int>(found - _names.begin());
}

mochi::Span<float> Outputs::Write(int slot) {
  return {_values.data() + _offsets[slot], static_cast<std::size_t>(_widths[slot])};
}

mochi::Span<float const> Outputs::Read(int slot) const {
  return {_values.data() + _offsets[slot], static_cast<std::size_t>(_widths[slot])};
}

std::string const& Outputs::Name(int slot) const {
  return _names[slot];
}

bool Outputs::IsPose(int slot) const {
  return _poses[slot];
}

} // namespace superdex::lab
