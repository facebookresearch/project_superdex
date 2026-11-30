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

#include <superdex_physics.h>

#include <mochi_core/utils/reflection.h>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace superdex::robotics {

struct SensorCameraParams;

/* @brief The image transform record format this library reads; a record of another format is
 * refused. */
inline constexpr int kImageTransformFormat = 1;

/* @brief The largest Gaussian blur kernel [px]. */
inline constexpr int kImageBlurMaxKernel = 15;

/* @brief A sim-only Gaussian blur of a camera's policy image (its realism; a real camera's image is
 * not blurred again), in output pixels, over the whole padded image with reflected borders. Each
 * capture draws its sigma uniformly in [sigma[0], sigma[1]] (see ImageBlurSigma). */
struct ImageBlurParams {
  /* Taps per axis: odd, at most kImageBlurMaxKernel. */
  int kernel = 7;
  /* [low, high] [px]; empty: no blur. */
  DynamicArray<real> sigma;

  MOCHI_STRUCT_BEGIN(superdex::robotics::ImageBlurParams)
  MOCHI_FIELD(kernel) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(sigma) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_STRUCT_END()
};

/* @brief How a camera's image becomes the uint8 [3, H, W] image a policy takes, in a fixed order:
 * render the crop of the camera's sensor frame at `density` rendered pixels per sensor pixel,
 * encode it to sRGB bytes once, resize it (antialiased bilinear, as torchvision's Resize with
 * antialias), pad it (centered, zeros), blur it (sim only), and round once to bytes.
 *
 * A record is versioned (`format`) and grows by optional fields whose defaults change nothing.
 * Sizes are [height, width], as torchvision's. */
struct ImageTransformParams {
  int format = kImageTransformFormat;
  /* [x0, y0, x1, y1) [px] of the sensor frame; empty: the whole frame. */
  DynamicArray<int32_t> crop;
  /* Rendered pixels per sensor pixel of the crop; 0: render at the resize's size. */
  real density = 1_r;
  /* [height, width] [px] the crop is resized to; empty: no resize. */
  DynamicArray<int32_t> resize;
  /* The crop is resized so its shorter side has this many pixels, the longer side
   * floor(resizeShortSide * longer / shorter) (torchvision's Resize(int)); 0: none. Not with
   * `resize`. */
  int resizeShortSide = 0;
  /* [height, width] [px] the resized image is centered in, padded with zeros; empty: no pad. */
  DynamicArray<int32_t> pad;
  ImageBlurParams blur;

  MOCHI_STRUCT_BEGIN(superdex::robotics::ImageTransformParams)
  MOCHI_FIELD(format)
  MOCHI_FIELD(crop) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(density) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(resize) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(resizeShortSide) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(pad) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(blur) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief An image transform resolved for a sensor frame: every stage's sizes [px]. */
struct ImageTransformGeometry {
  int sensorWidth = 0;
  int sensorHeight = 0;
  /* The crop: x0, y0, x1, y1 of the sensor frame. */
  std::array<int, 4> window{};
  int renderWidth = 0;
  int renderHeight = 0;
  int resizedWidth = 0;
  int resizedHeight = 0;
  int outputWidth = 0;
  int outputHeight = 0;
  /* The resized image's top-left corner in the output. */
  int padLeft = 0;
  int padTop = 0;
  /* 0: no blur, which a one-tap kernel also is. */
  int kernel = 0;
  real sigmaLow = 0_r;
  real sigmaHigh = 0_r;
};

/* @brief Check a record's own fields (format, sizes, blur), without a sensor frame. */
MOCHI_API void ValidateImageTransform(ImageTransformParams const& params, superdex::Error& error);

/* @brief Resolve a record for a sensor frame of sensorWidth x sensorHeight. Sets `error` for a
 * crop outside the frame, a pad smaller than the resized image, a blur kernel not smaller than the
 * output, and the record errors of ValidateImageTransform. */
[[nodiscard]] MOCHI_API ImageTransformGeometry ResolveImageTransform(
    ImageTransformParams const& params,
    int sensorWidth,
    int sensorHeight,
    superdex::Error& error);

/* @brief The camera that renders `geometry`'s crop: `sensor` with the render's size and its
 * intrinsics scaled per axis, so rendered pixel centers fall where the resize samples. */
[[nodiscard]] MOCHI_API SensorCameraParams
RenderedCameraParams(SensorCameraParams const& sensor, ImageTransformGeometry const& geometry);

/* @brief The sRGB 8-bit code of a linear value, clamped to [0, 1] (NaN is 0): the number of
 * Srgb8Thresholds() at or below it. A table, so every implementation agrees bit for bit. */
[[nodiscard]] MOCHI_API uint8_t EncodeSrgb8(float linear);

/* @brief Code k's lowest linear value, for k in [1, 255] at index k - 1: the sRGB transfer's
 * inverse at (k - 0.5) / 255. */
[[nodiscard]] MOCHI_API std::array<float, 255> const& Srgb8Thresholds();

/* @brief One axis of an antialiased bilinear resize of inputSize pixels to outputSize: output
 * pixel o reads count[o] pixels from first[o] on, with weights[o * taps + i] summing to 1. */
struct ImageResampleAxis {
  int taps = 0;
  DynamicArray<int32_t> first;
  DynamicArray<int32_t> count;
  DynamicArray<float> weights;
};

/* @brief The resize's weights along one axis (torchvision's antialiased bilinear: a triangle
 * filter as wide as the scale when shrinking, one input pixel wide when growing; taps outside the
 * input dropped and the weights renormalized). */
[[nodiscard]] MOCHI_API ImageResampleAxis MakeResampleAxis(int inputSize, int outputSize);

/* @brief The blur's normalized taps exp(-x^2 / (2 sigma^2)), x = -kernel / 2 .. kernel / 2. */
[[nodiscard]] MOCHI_API std::array<float, kImageBlurMaxKernel> GaussianTaps(int kernel, real sigma);

/* @brief The blur sigma of `camera`'s capture at `captureStep` in the episode with seed
 * `episodeSeed`: uniform in [sigmaLow, sigmaHigh], drawn from Derive(episodeSeed,
 * "image/<camera>/blur", captureStep), as noise sensors draw. 0 without a blur. */
[[nodiscard]] MOCHI_API real ImageBlurSigma(
    ImageTransformGeometry const& geometry,
    std::string_view camera,
    uint64_t episodeSeed,
    int64_t captureStep);

/* @brief The reference transform, which defines the bytes: the policy image (uint8 planes [3,
 * outputHeight, outputWidth]) of one capture's rendered crop, already encoded (`render`: sRGB
 * bytes, renderHeight rows of renderWidth RGB pixels, top row first), with blur sigma `sigma`.
 * Refuses a geometry whose sizes, pad or blur ResolveImageTransform would refuse. */
MOCHI_API void ApplyImageTransform(
    ImageTransformGeometry const& geometry,
    Span<uint8_t const> render,
    real sigma,
    Span<uint8_t> out,
    superdex::Error& error);

/* @brief What of a camera's transform changes its pixels, as canonical text: its name, sensor
 * size, crop, render, resized and output sizes, pad corner, and blur kernel and sigma range (in
 * millionths of a pixel). */
[[nodiscard]] MOCHI_API std::string CanonicalImageTransform(
    std::string_view camera,
    ImageTransformGeometry const& geometry);

/* @brief The fingerprint of a policy's camera images: "superdex-image-1:" and 16 hex digits of
 * FNV-1a (64 bits) over the cameras' canonical texts in the policy's camera order, each followed
 * by a newline. Two transforms that make the same pixels have the same fingerprint, however they
 * are written. */
[[nodiscard]] MOCHI_API std::string ImageTransformFingerprint(
    Span<std::string const> canonicalTexts);

} // namespace superdex::robotics
