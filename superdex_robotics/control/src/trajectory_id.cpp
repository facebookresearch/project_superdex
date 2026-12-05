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

#include <superdex/control/trajectory_id.h>

#include <array>

namespace superdex::control {

namespace {

std::mt19937_64 SeededEngine() {
  std::random_device device;
  std::seed_seq seed{device(), device(), device(), device()};
  return std::mt19937_64{seed};
}

} // namespace

TrajectoryIdGenerator::TrajectoryIdGenerator() : _engine(SeededEngine()) {}

TrajectoryId TrajectoryIdGenerator::Next() {
  TrajectoryId id{_engine(), _engine()};
  // RFC 4122: version 4 in the high word, variant 10xx in the low word.
  id.high = (id.high & ~uint64_t{0xF000}) | uint64_t{0x4000};
  id.low = (id.low & ~(uint64_t{0xC} << 60)) | (uint64_t{0x8} << 60);
  return id;
}

std::string TrajectoryId::ToString() const {
  constexpr std::array<char, 16> kHex{
      '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
  std::string text;
  text.reserve(36);
  auto appendNibbles = [&](uint64_t value, int firstNibble, int lastNibble) {
    for (int nibble = firstNibble; nibble <= lastNibble; ++nibble) {
      text.push_back(kHex[(value >> (60 - 4 * nibble)) & 0xF]);
    }
  };
  appendNibbles(high, 0, 7);
  text.push_back('-');
  appendNibbles(high, 8, 11);
  text.push_back('-');
  appendNibbles(high, 12, 15);
  text.push_back('-');
  appendNibbles(low, 0, 3);
  text.push_back('-');
  appendNibbles(low, 4, 15);
  return text;
}

} // namespace superdex::control
