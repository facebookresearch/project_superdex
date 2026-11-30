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

#include "image_transform_golden.h"

#include <mochi_core/test/mochi_test_helpers.h>
#include <superdex_robotics/sensors/image_transform.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

/* The goldens' input: x <- (1103515245 x + 12345) mod 2^31, byte = (x >> 16) & 255. */
std::vector<uint8_t> LcgBytes(std::size_t count, uint32_t seed) {
  std::vector<uint8_t> bytes(count);
  uint32_t x = seed;
  for (uint8_t& byte : bytes) {
    x = (1'103'515'245u * x + 12'345u) & 0x7FFF'FFFFu;
    byte = static_cast<uint8_t>((x >> 16) & 255u);
  }
  return bytes;
}

/* The reference against torchvision's chain in float on CUDA: the same bytes but for a few sums
 * within float error of a half, which torch weighs and adds in another order (at most 0.5%, by
 * one). */
void ExpectTorchvisionBytes(
    ImageTransformParams const& params,
    int width,
    int height,
    real sigma,
    uint32_t seed,
    Span<uint8_t const> golden) {
  ImageTransformGeometry const g = ResolveImageTransform(params, width, height, ExpectOK{});
  std::vector<uint8_t> const render = LcgBytes(static_cast<std::size_t>(width) * height * 3, seed);
  std::vector<uint8_t> out(static_cast<std::size_t>(g.outputWidth) * g.outputHeight * 3);
  ASSERT_EQ(out.size(), golden.size());
  ApplyImageTransform(g, MakeConstSpan(render), sigma, MakeSpan(out), ExpectOK{});
  std::size_t differ = 0;
  int largest = 0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    int const d = std::abs(static_cast<int>(out[i]) - static_cast<int>(golden[i]));
    differ += d > 0 ? 1 : 0;
    largest = std::max(largest, d);
  }
  EXPECT_LE(largest, 1);
  EXPECT_LE(differ * 200, out.size()) << differ << " of " << out.size() << " bytes differ";
}

TEST(ImageTransformGoldenTest, UpscaleThenBlurAsTorchvision) {
  ImageTransformParams p;
  p.resize = {31, 50};
  p.blur.sigma = {0.64_r, 0.64_r};
  ExpectTorchvisionBytes(p, 37, 23, 0.64_r, 1, MakeConstSpan(golden::kUpscaleBlur));
}

TEST(ImageTransformGoldenTest, ShortSideResizePadThenBlurAsTorchvision) {
  ImageTransformParams p;
  p.resizeShortSide = 25;
  p.pad = {25, 41};
  p.blur.sigma = {0.41_r, 0.41_r};
  ExpectTorchvisionBytes(p, 64, 48, 0.41_r, 2, MakeConstSpan(golden::kShortSidePadBlur));
}

TEST(ImageTransformGoldenTest, ShrinkAsTorchvision) {
  ImageTransformParams p;
  p.resize = {32, 32};
  ExpectTorchvisionBytes(p, 96, 72, 0_r, 3, MakeConstSpan(golden::kShrink));
}

} // namespace
