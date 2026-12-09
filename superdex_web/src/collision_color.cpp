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

#include "collision_color.h"

#include <algorithm>
#include <cstdint>

namespace superdex::web {

filament::math::float3 CollisionColor(std::string_view key) {
  // CRC-32 (reflected, polynomial 0xEDB88320), as ImHashStr's table computes it with seed 0.
  uint32_t crc = 0xFFFFFFFFU;
  for (unsigned char const character : key) {
    crc ^= character;
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ (0xEDB88320U & (0U - (crc & 1U)));
    }
  }
  crc = ~crc;
  filament::math::float3 rgb;
  for (int k = 0; k < 3; ++k) {
    rgb[k] = static_cast<float>((crc >> (8 * k)) & 0xFFU) / 255.0f;
  }
  return rgb;
}

filament::math::float3 CollisionEdgeColor(filament::math::float3 const& surface) {
  float const value = std::max({surface.x, surface.y, surface.z});
  float const edges = value < 0.5f ? value + 0.5f : value - 0.5f;
  return value > 0.0f ? surface * (edges / value) : filament::math::float3{0.5f};
}

} // namespace superdex::web
