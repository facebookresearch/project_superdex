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

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <superdex_robotics/sensors/image_transform.h>
#include <superdex_robotics/sensors/sensor_camera.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

/* The v112 bev_left camera: a crop of the 896x504 rectified frame at sensor density, resized to the
 * policy image, blurred. */
ImageTransformParams BevLeft() {
  ImageTransformParams p;
  p.crop = {141, 161, 442, 345};
  p.resize = {256, 410};
  p.blur.sigma = {0.6_r, 0.68_r};
  return p;
}

/* The wrist camera: the 640x480 frame resized to a 256-pixel short side and padded to 410 wide. */
ImageTransformParams Wrist() {
  ImageTransformParams p;
  p.resizeShortSide = 256;
  p.pad = {256, 410};
  p.blur.sigma = {0.38_r, 0.43_r};
  return p;
}

ImageTransformGeometry Resolve(ImageTransformParams const& p, int width, int height) {
  return ResolveImageTransform(p, width, height, ExpectOK{});
}

/* A geometry that renders width x height and outputs it unchanged. */
ImageTransformGeometry Plain(int width, int height) {
  ImageTransformParams p;
  return Resolve(p, width, height);
}

std::vector<uint8_t>
Apply(ImageTransformGeometry const& g, std::vector<uint8_t> const& rgb, real sigma) {
  std::vector<uint8_t> out(static_cast<std::size_t>(g.outputWidth) * g.outputHeight * 3);
  ApplyImageTransform(g, MakeConstSpan(rgb), sigma, MakeSpan(out), ExpectOK{});
  return out;
}

TEST(ImageTransformTest, ResolvesACropResizedAtSensorDensity) {
  ImageTransformGeometry const g = Resolve(BevLeft(), 896, 504);
  EXPECT_EQ(g.window, (std::array<int, 4>{141, 161, 442, 345}));
  EXPECT_EQ(g.renderWidth, 301);
  EXPECT_EQ(g.renderHeight, 184);
  EXPECT_EQ(g.resizedWidth, 410);
  EXPECT_EQ(g.resizedHeight, 256);
  EXPECT_EQ(g.outputWidth, 410);
  EXPECT_EQ(g.outputHeight, 256);
  EXPECT_EQ(g.kernel, 7);
}

TEST(ImageTransformTest, ResolvesAShortSideResizeAndAPad) {
  ImageTransformGeometry const g = Resolve(Wrist(), 640, 480);
  // 256 * 640 / 480 = 341.33, floored; the 69 columns of padding split 34 left, 35 right.
  EXPECT_EQ(g.resizedWidth, 341);
  EXPECT_EQ(g.resizedHeight, 256);
  EXPECT_EQ(g.renderWidth, 640);
  EXPECT_EQ(g.outputWidth, 410);
  EXPECT_EQ(g.padLeft, 34);
  EXPECT_EQ(g.padTop, 0);
}

TEST(ImageTransformTest, ResolvesAShortSideResizeOfATallWindow) {
  ImageTransformParams p = Wrist();
  p.pad = {};
  ImageTransformGeometry const g = Resolve(p, 480, 640);
  // 256 * 640 / 480 = 341.33, floored, now along the height.
  EXPECT_EQ(g.resizedWidth, 256);
  EXPECT_EQ(g.resizedHeight, 341);
}

TEST(ImageTransformTest, DensityZeroRendersAtTheResizedSize) {
  ImageTransformParams p = Wrist();
  p.density = 0_r;
  ImageTransformGeometry const g = Resolve(p, 640, 480);
  EXPECT_EQ(g.renderWidth, 341);
  EXPECT_EQ(g.renderHeight, 256);
}

TEST(ImageTransformTest, DensityScalesTheRender) {
  ImageTransformParams p = BevLeft();
  p.density = 4_r;
  ImageTransformGeometry const g = Resolve(p, 896, 504);
  EXPECT_EQ(g.renderWidth, 1204);
  EXPECT_EQ(g.renderHeight, 736);
}

TEST(ImageTransformTest, RefusesImpossibleRecords) {
  auto const quiet = SuppressLogError();
  auto const refused = [](ImageTransformParams const& p) {
    Error error;
    (void)ResolveImageTransform(p, 896, 504, error);
    return !error.IsOK();
  };
  ImageTransformParams p = BevLeft();
  p.crop = {800, 0, 900, 100};
  EXPECT_TRUE(refused(p)) << "crop past the frame";
  p = BevLeft();
  p.pad = {100, 100};
  EXPECT_TRUE(refused(p)) << "pad smaller than the resized image";
  p = ImageTransformParams{};
  p.density = 0_r;
  EXPECT_TRUE(refused(p)) << "density 0 without a resize";
  p = BevLeft();
  p.resizeShortSide = 256;
  EXPECT_TRUE(refused(p)) << "resize and resizeShortSide";
  p = BevLeft();
  p.blur.kernel = 8;
  EXPECT_TRUE(refused(p)) << "even kernel";
  p = BevLeft();
  p.blur.sigma = {0.7_r, 0.6_r};
  EXPECT_TRUE(refused(p)) << "inverted sigma";
  p = BevLeft();
  p.format = 2;
  EXPECT_TRUE(refused(p)) << "unknown format";
  p = ImageTransformParams{};
  p.resize = {2, 2};
  p.pad = {3, 3};
  p.blur.sigma = {0.5_r, 0.5_r};
  EXPECT_TRUE(refused(p)) << "blur reaching past the image";
}

TEST(ImageTransformTest, RefusesDimensionsThatCannotBeRepresented) {
  auto const quiet = SuppressLogError();
  ImageTransformParams p;
  p.density = std::numeric_limits<real>::max();
  Error densityError;
  (void)ResolveImageTransform(p, 64, 32, densityError);
  EXPECT_FALSE(densityError.IsOK());

  p.density = 0_r;
  p.resizeShortSide = std::numeric_limits<int>::max();
  Error resizeError;
  (void)ResolveImageTransform(p, 2, 1, resizeError);
  EXPECT_FALSE(resizeError.IsOK());
}

// A hand-built geometry that ResolveImageTransform would refuse reads past its buffers, so the
// reference refuses it too.
TEST(ImageTransformTest, ApplyRefusesGeometriesThatDoNotFit) {
  auto const quiet = SuppressLogError();
  auto const refused = [](ImageTransformGeometry const& g, std::size_t outBytes) {
    std::vector<uint8_t> const rgb(
        static_cast<std::size_t>(std::max(g.renderWidth, 0)) * std::max(g.renderHeight, 0) * 3);
    std::vector<uint8_t> out(outBytes);
    Error error;
    ApplyImageTransform(g, MakeConstSpan(rgb), 1_r, MakeSpan(out), error);
    return !error.IsOK();
  };
  ImageTransformGeometry const plain = Plain(20, 20);
  std::size_t const bytes = 20 * 20 * 3;
  EXPECT_FALSE(refused(plain, bytes));
  EXPECT_TRUE(refused(plain, bytes - 1)) << "output too short";
  ImageTransformGeometry g = plain;
  g.kernel = kImageBlurMaxKernel + 2;
  EXPECT_TRUE(refused(g, bytes)) << "more taps than the reference holds";
  g = Plain(4, 4);
  g.kernel = 9;
  EXPECT_TRUE(refused(g, 4 * 4 * 3)) << "blur reaching past the image";
  g = plain;
  g.kernel = 4;
  EXPECT_TRUE(refused(g, bytes)) << "even kernel";
  g = plain;
  g.padLeft = 1;
  EXPECT_TRUE(refused(g, bytes)) << "pad pushes the image out";
  g = plain;
  g.resizedHeight = 0;
  EXPECT_TRUE(refused(g, bytes)) << "empty resized image";
}

// Density 0 renders bev_left's 301 x 184 crop at its 410 x 256 resize: unequal scales per axis.
TEST(ImageTransformTest, RenderedCameraScalesIntrinsicsPerAxis) {
  SensorCameraParams sensor{
      .width = 896,
      .height = 504,
      .fx = 490_r,
      .fy = 480_r,
      .cx = 448_r,
      .cy = 252_r,
      .nearClip = 0.01_r,
      .farClip = 10_r};
  ImageTransformParams p = BevLeft();
  p.density = 0_r;
  SensorCameraParams const camera = RenderedCameraParams(sensor, Resolve(p, 896, 504));
  EXPECT_EQ(camera.width, 410);
  EXPECT_EQ(camera.height, 256);
  EXPECT_FLOAT_EQ(camera.fx, 490.0f * 410.0f / 301.0f);
  EXPECT_FLOAT_EQ(camera.fy, 480.0f * 256.0f / 184.0f);
  EXPECT_FLOAT_EQ(camera.cx, (448.0f - 141.0f) * 410.0f / 301.0f);
  EXPECT_FLOAT_EQ(camera.cy, (252.0f - 161.0f) * 256.0f / 184.0f);
}

TEST(ImageTransformTest, EncodesSrgbBytes) {
  EXPECT_EQ(EncodeSrgb8(0.0f), 0);
  EXPECT_EQ(EncodeSrgb8(1.0f), 255);
  EXPECT_EQ(EncodeSrgb8(-1.0f), 0);
  EXPECT_EQ(EncodeSrgb8(2.0f), 255);
  EXPECT_EQ(EncodeSrgb8(std::numeric_limits<float>::quiet_NaN()), 0);
  // sRGB(0.5) = 0.73536 -> 187.52 -> 188.
  EXPECT_EQ(EncodeSrgb8(0.5f), 188);
  // Code 1 starts at linear (0.5 / 255) / 12.92 = 1.5176e-4.
  EXPECT_EQ(EncodeSrgb8(1.5e-4f), 0);
  EXPECT_EQ(EncodeSrgb8(1.53e-4f), 1);
}

// The table defines the bytes; on any libm it stays within a few ulps of the curve.
TEST(ImageTransformTest, Srgb8ThresholdsFollowTheInverseSrgbTransfer) {
  std::array<float, 255> const& t = Srgb8Thresholds();
  for (int k = 1; k <= 255; ++k) {
    double const s = (k - 0.5) / 255.0;
    double const linear = s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
    EXPECT_FLOAT_EQ(t[static_cast<std::size_t>(k - 1)], static_cast<float>(linear)) << "code " << k;
  }
}

TEST(ImageTransformTest, PlainTransformCopiesIntoPlanes) {
  std::vector<uint8_t> const rgb = {1, 2, 3, 4, 5, 6};
  std::vector<uint8_t> const expected = {1, 4, 2, 5, 3, 6};
  EXPECT_EQ(Apply(Plain(2, 1), rgb, 0_r), expected);
}

TEST(ImageTransformTest, ResizesAsTheTriangleFilter) {
  ImageTransformParams p;
  p.resize = {1, 2};
  std::vector<uint8_t> rgb;
  for (uint8_t const v : {0, 70, 140, 210}) {
    rgb.insert(rgb.end(), {v, v, v});
  }
  // 3/7 * 0 + 3/7 * 70 + 1/7 * 140 = 50; 1/7 * 70 + 3/7 * 140 + 3/7 * 210 = 160.
  std::vector<uint8_t> const expected = {50, 160, 50, 160, 50, 160};
  EXPECT_EQ(Apply(Resolve(p, 4, 1), rgb, 0_r), expected);
}

TEST(ImageTransformTest, PadsWithZerosAndBlursThePaddedImage) {
  ImageTransformParams p;
  p.pad = {5, 5};
  p.blur.kernel = 3;
  p.blur.sigma = {1_r, 1_r};
  std::vector<uint8_t> const out = Apply(Resolve(p, 1, 1), {100, 100, 100}, 1_r);
  // A centered 100 blurred by the taps above: 100 * 0.45186^2 = 20.4, 100 * 0.27407 * 0.45186 =
  // 12.4, 100 * 0.27407^2 = 7.5; two pixels away nothing reaches.
  EXPECT_EQ(out[12], 20);
  EXPECT_EQ(out[11], 12);
  EXPECT_EQ(out[7], 12);
  EXPECT_EQ(out[6], 8);
  EXPECT_EQ(out[0], 0);
  EXPECT_EQ(out[25 + 12], 20);
}

TEST(ImageTransformTest, BlurSigmaIsKeyedAndInRange) {
  ImageTransformGeometry const g = Resolve(BevLeft(), 896, 504);
  real const a = ImageBlurSigma(g, "image.bev_left", 7, 3);
  EXPECT_EQ(a, ImageBlurSigma(g, "image.bev_left", 7, 3));
  EXPECT_NE(a, ImageBlurSigma(g, "image.bev_left", 8, 3));
  EXPECT_NE(a, ImageBlurSigma(g, "image.bev_left", 7, 4));
  EXPECT_NE(a, ImageBlurSigma(g, "image.superego", 7, 3));
  EXPECT_GE(a, 0.6_r);
  EXPECT_LE(a, 0.68_r);
  EXPECT_EQ(ImageBlurSigma(Plain(4, 4), "image.bev_left", 7, 3), 0_r);
}

TEST(ImageTransformTest, CanonicalTextAndFingerprint) {
  std::string const bev = CanonicalImageTransform("image.bev_left", Resolve(BevLeft(), 896, 504));
  EXPECT_EQ(
      bev,
      "camera=image.bev_left;sensor=896x504;window=141,161,442,345;render=301x184;"
      "resized=410x256;output=410x256;pad=0,0;blur=7,600000,680000");
  std::string const wrist =
      CanonicalImageTransform("image.wrist_right", Resolve(Wrist(), 640, 480));
  EXPECT_EQ(
      wrist,
      "camera=image.wrist_right;sensor=640x480;window=0,0,640,480;render=640x480;"
      "resized=341x256;output=410x256;pad=34,0;blur=7,380000,430000");
  // Golden values from an independent FNV-1a over the texts (also in the Python importer's test).
  std::vector<std::string> const one = {bev};
  std::vector<std::string> const two = {bev, wrist};
  EXPECT_EQ(ImageTransformFingerprint(MakeConstSpan(one)), "superdex-image-1:90cee02fab371e66");
  EXPECT_EQ(ImageTransformFingerprint(MakeConstSpan(two)), "superdex-image-1:695e31163422e565");
}

TEST(ImageTransformTest, SamePixelsSameFingerprint) {
  ImageTransformParams sized = Wrist();
  sized.resizeShortSide = 0;
  sized.resize = {256, 341};
  EXPECT_EQ(
      CanonicalImageTransform("w", Resolve(sized, 640, 480)),
      CanonicalImageTransform("w", Resolve(Wrist(), 640, 480)));
}

/* A one-tap blur kernel leaves the pixels as they are: it is no blur, fingerprint included. */
TEST(ImageTransformTest, OneTapBlurIsNoBlur) {
  ImageTransformParams oneTap = Wrist();
  oneTap.blur.kernel = 1;
  oneTap.blur.sigma = {0.5_r, 1.5_r};
  ImageTransformParams unblurred = Wrist();
  unblurred.blur.sigma = {};
  EXPECT_EQ(Resolve(oneTap, 640, 480).kernel, 0);
  EXPECT_EQ(
      CanonicalImageTransform("w", Resolve(oneTap, 640, 480)),
      CanonicalImageTransform("w", Resolve(unblurred, 640, 480)));
}

} // namespace
