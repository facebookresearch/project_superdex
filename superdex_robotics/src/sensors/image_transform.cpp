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

#include <superdex_robotics/sensors/image_transform.h>

#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/domain_randomization/random.h>
#include <superdex_robotics/sensors/sensor_camera.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

/* The reference defines the bytes: every step of a weighted sum is one fused multiply-add
 * (std::fma, correctly rounded), as the GPU kernels' are, so neither compiler contraction flags nor
 * the device change them. */

using namespace mochi;
using namespace superdex::robotics;

namespace {

/* torch's reflect padding: the border pixel is not repeated. Needs n > the reach. */
int Reflect(int i, int n) {
  i = i < 0 ? -i : i;
  return i >= n ? 2 * (n - 1) - i : i;
}

uint8_t RoundToByte(float v) {
  return static_cast<uint8_t>(std::clamp(std::nearbyint(v), 0.0f, 255.0f));
}

/* `channel` of the resized image at (ox, oy): each row's taps summed first, then the rows. */
float Resampled(
    ImageTransformGeometry const& g,
    ImageResampleAxis const& ax,
    ImageResampleAxis const& ay,
    Span<uint8_t const> render,
    int ox,
    int oy,
    int channel) {
  float sum = 0.0f;
  for (int j = 0; j < ay.count[oy]; ++j) {
    int const y = ay.first[oy] + j;
    float row = 0.0f;
    for (int i = 0; i < ax.count[ox]; ++i) {
      int const x = ax.first[ox] + i;
      float const s = render[(static_cast<std::size_t>(y) * g.renderWidth + x) * 3 + channel];
      row = std::fma(ax.weights[ox * ax.taps + i], s, row);
    }
    sum = std::fma(ay.weights[oy * ay.taps + j], row, sum);
  }
  return sum;
}

/* Code k's lowest linear value at index k - 1: (k - 0.5) / 255 through the inverse sRGB transfer
 * (s / 12.92 up to 0.04045, else ((s + 0.055) / 1.055)^2.4) in double, rounded to float. Data, not
 * computed at startup, so that no libm's pow can change a byte. */
constexpr std::array<float, 255> kSrgb8Thresholds = {
    0.000151763496f, 0.000455290487f, 0.000758817478f, 0.00106234441f, 0.0013658714f,
    0.00166939839f,  0.00197292538f,  0.00227645249f,  0.00257997937f, 0.00288350624f,
    0.00318830088f,  0.00350925932f,  0.00384831498f,  0.00420574797f, 0.00458183279f,
    0.00497683743f,  0.00539102405f,  0.00582465064f,  0.00627796957f, 0.00675122766f,
    0.00724466844f,  0.00775853032f,  0.00829304848f,  0.00884845294f, 0.00942497049f,
    0.0100228256f,   0.010642237f,    0.011283421f,    0.0119465925f,  0.0126319602f,
    0.0133397318f,   0.0140701123f,   0.0148233026f,   0.0155995032f,  0.0163989104f,
    0.0172217153f,   0.0180681143f,   0.0189382937f,   0.0198324434f,  0.0207507443f,
    0.0216933824f,   0.0226605386f,   0.0236523896f,   0.0246691145f,  0.0257108882f,
    0.0267778821f,   0.0278702695f,   0.0289882198f,   0.0301319025f,  0.0313014798f,
    0.0324971229f,   0.0337189883f,   0.0349672437f,   0.0362420455f,  0.0375435539f,
    0.0388719253f,   0.04022732f,     0.041609887f,    0.0430197865f,  0.0444571637f,
    0.0459221713f,   0.0474149622f,   0.0489356853f,   0.0504844859f,  0.0520615056f,
    0.0536668971f,   0.055300802f,    0.0569633618f,   0.0586547181f,  0.0603750125f,
    0.0621243827f,   0.0639029741f,   0.0657109171f,   0.0675483495f,  0.0694154128f,
    0.0713122338f,   0.0732389539f,   0.0751957074f,   0.0771826133f,  0.0791998208f,
    0.0812474415f,   0.0833256245f,   0.085434489f,    0.0875741541f,  0.089744769f,
    0.091946438f,    0.0941793025f,   0.0964434743f,   0.098739095f,   0.101066269f,
    0.10342513f,     0.105815805f,    0.108238399f,    0.110693045f,   0.113179862f,
    0.115698971f,    0.118250482f,    0.120834522f,    0.123451203f,   0.126100644f,
    0.128782958f,    0.131498262f,    0.134246677f,    0.137028307f,   0.13984327f,
    0.142691687f,    0.145573661f,    0.148489311f,    0.151438728f,   0.15442206f,
    0.157439381f,    0.160490826f,    0.163576499f,    0.166696489f,   0.169850931f,
    0.173039913f,    0.176263571f,    0.179521978f,    0.182815254f,   0.186143503f,
    0.189506829f,    0.192905352f,    0.196339145f,    0.199808344f,   0.203313038f,
    0.206853345f,    0.210429341f,    0.214041144f,    0.217688844f,   0.22137256f,
    0.225092396f,    0.228848428f,    0.232640758f,    0.236469507f,   0.240334779f,
    0.244236633f,    0.248175204f,    0.252150565f,    0.256162852f,   0.260212123f,
    0.264298469f,    0.268422037f,    0.272582889f,    0.276781112f,   0.281016797f,
    0.285290092f,    0.289601028f,    0.293949723f,    0.298336297f,   0.30276081f,
    0.30722335f,     0.311724037f,    0.31626296f,     0.32084018f,    0.325455844f,
    0.330109984f,    0.334802747f,    0.339534163f,    0.344304383f,   0.349113464f,
    0.353961498f,    0.358848572f,    0.363774776f,    0.368740231f,   0.373744965f,
    0.378789127f,    0.383872777f,    0.388996005f,    0.3941589f,     0.399361521f,
    0.404604018f,    0.40988642f,     0.415208817f,    0.420571357f,   0.425974041f,
    0.431417018f,    0.436900347f,    0.442424119f,    0.447988421f,   0.453593314f,
    0.459238917f,    0.464925289f,    0.470652521f,    0.476420701f,   0.482229918f,
    0.488080233f,    0.493971765f,    0.499904543f,    0.505878687f,   0.511894286f,
    0.517951429f,    0.524050117f,    0.530190527f,    0.536372721f,   0.542596757f,
    0.548862696f,    0.555170655f,    0.561520696f,    0.567912877f,   0.574347317f,
    0.580824137f,    0.587343335f,    0.593904972f,    0.600509226f,   0.607156098f,
    0.613845706f,    0.62057811f,     0.62735337f,     0.634171605f,   0.641032875f,
    0.647937238f,    0.654884815f,    0.661875665f,    0.668909788f,   0.675987363f,
    0.683108449f,    0.690273106f,    0.697481334f,    0.704733372f,   0.712029159f,
    0.719368815f,    0.72675246f,     0.734180033f,    0.741651773f,   0.749167681f,
    0.756727815f,    0.764332294f,    0.77198112f,     0.779674411f,   0.787412286f,
    0.795194745f,    0.803021908f,    0.810893834f,    0.818810523f,   0.826772213f,
    0.834778786f,    0.842830479f,    0.850927293f,    0.859069228f,   0.867256522f,
    0.875489056f,    0.883767068f,    0.892090559f,    0.900459588f,   0.908874214f,
    0.917334557f,    0.925840616f,    0.934392571f,    0.942990363f,   0.951634169f,
    0.960324049f,    0.969060004f,    0.977842152f,    0.986670554f,   0.995545268f,
};

std::string Hex16(uint64_t value) {
  char text[17];
  std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
  return text;
}

} // namespace

void superdex::robotics::ValidateImageTransform(ImageTransformParams const& p, Error& error) {
  MOCHI_ERROR_IF_NOT(
      p.format == kImageTransformFormat,
      error,
      "image transform: unknown format (this library reads format 1)");
  MOCHI_ERROR_IF_NOT(
      p.crop.empty() ||
          (p.crop.size() == 4 && p.crop[0] >= 0 && p.crop[1] >= 0 && p.crop[2] > p.crop[0] &&
           p.crop[3] > p.crop[1]),
      error,
      "image transform: crop must be empty or [x0, y0, x1, y1] with 0 <= x0 < x1 and 0 <= y0 < y1");
  MOCHI_ERROR_IF_NOT(
      IsFinite(p.density) && p.density >= 0_r, error, "image transform: density must be >= 0");
  MOCHI_ERROR_IF_NOT(
      p.resize.empty() || (p.resize.size() == 2 && p.resize[0] > 0 && p.resize[1] > 0),
      error,
      "image transform: resize must be empty or a positive [height, width]");
  MOCHI_ERROR_IF_NOT(
      p.resizeShortSide >= 0 && (p.resizeShortSide == 0 || p.resize.empty()),
      error,
      "image transform: resizeShortSide must be >= 0 and is not given with resize");
  MOCHI_ERROR_IF_NOT(
      p.density > 0_r || !p.resize.empty() || p.resizeShortSide > 0,
      error,
      "image transform: density 0 renders at the resize's size, so it needs a resize");
  MOCHI_ERROR_IF_NOT(
      p.pad.empty() || (p.pad.size() == 2 && p.pad[0] > 0 && p.pad[1] > 0),
      error,
      "image transform: pad must be empty or a positive [height, width]");
  MOCHI_ERROR_IF_NOT(
      p.blur.sigma.empty() ||
          (p.blur.sigma.size() == 2 && IsFinite(p.blur.sigma[0]) && IsFinite(p.blur.sigma[1]) &&
           p.blur.sigma[0] >= 0_r && p.blur.sigma[0] <= p.blur.sigma[1]),
      error,
      "image transform: blur sigma must be empty or [low, high] with 0 <= low <= high");
  MOCHI_ERROR_IF_NOT(
      p.blur.kernel >= 1 && p.blur.kernel <= kImageBlurMaxKernel && p.blur.kernel % 2 == 1,
      error,
      "image transform: blur kernel must be odd and in [1, 15]");
}

ImageTransformGeometry superdex::robotics::ResolveImageTransform(
    ImageTransformParams const& p,
    int sensorWidth,
    int sensorHeight,
    Error& error) {
  ValidateImageTransform(p, error);
  MOCHI_ERROR_IF_NOT(
      sensorWidth > 0 && sensorHeight > 0, error, "image transform: the sensor frame is empty");
  MOCHI_ERROR_RETURN(error, {});
  ImageTransformGeometry g;
  g.sensorWidth = sensorWidth;
  g.sensorHeight = sensorHeight;
  g.window = p.crop.empty() ? std::array<int, 4>{0, 0, sensorWidth, sensorHeight}
                            : std::array<int, 4>{p.crop[0], p.crop[1], p.crop[2], p.crop[3]};
  MOCHI_ERROR_IF_NOT(
      g.window[2] <= sensorWidth && g.window[3] <= sensorHeight,
      error,
      "image transform: the crop leaves the sensor frame");
  MOCHI_ERROR_RETURN(error, {});
  int const windowWidth = g.window[2] - g.window[0];
  int const windowHeight = g.window[3] - g.window[1];
  if (!p.resize.empty()) {
    g.resizedHeight = p.resize[0];
    g.resizedWidth = p.resize[1];
  } else if (p.resizeShortSide > 0) {
    // torchvision's Resize(int): the longer side is floor(short * longer / shorter).
    bool const wide = windowWidth >= windowHeight;
    int const shorter = wide ? windowHeight : windowWidth;
    int const longer = wide ? windowWidth : windowHeight;
    int64_t const resizedLonger = static_cast<int64_t>(p.resizeShortSide) * longer / shorter;
    MOCHI_ERROR_IF_NOT(
        resizedLonger <= std::numeric_limits<int>::max(),
        error,
        "image transform: the resized dimension exceeds the supported range");
    MOCHI_ERROR_RETURN(error, {});
    g.resizedWidth = wide ? static_cast<int>(resizedLonger) : p.resizeShortSide;
    g.resizedHeight = wide ? p.resizeShortSide : static_cast<int>(resizedLonger);
  }
  if (p.density > 0_r) {
    double const width = std::round(windowWidth * static_cast<double>(p.density));
    double const height = std::round(windowHeight * static_cast<double>(p.density));
    MOCHI_ERROR_IF_NOT(
        width <= std::numeric_limits<int>::max() && height <= std::numeric_limits<int>::max(),
        error,
        "image transform: the render dimension exceeds the supported range");
    MOCHI_ERROR_RETURN(error, {});
    g.renderWidth = static_cast<int>(width);
    g.renderHeight = static_cast<int>(height);
  } else {
    g.renderWidth = g.resizedWidth;
    g.renderHeight = g.resizedHeight;
  }
  if (g.resizedWidth == 0) {
    g.resizedWidth = g.renderWidth;
    g.resizedHeight = g.renderHeight;
  }
  MOCHI_ERROR_IF_NOT(
      g.renderWidth > 0 && g.renderHeight > 0 && g.resizedWidth > 0 && g.resizedHeight > 0,
      error,
      "image transform: the render or the resized image is empty");
  g.outputWidth = p.pad.empty() ? g.resizedWidth : p.pad[1];
  g.outputHeight = p.pad.empty() ? g.resizedHeight : p.pad[0];
  MOCHI_ERROR_IF_NOT(
      g.outputWidth >= g.resizedWidth && g.outputHeight >= g.resizedHeight,
      error,
      "image transform: the pad is smaller than the resized image");
  MOCHI_ERROR_RETURN(error, {});
  g.padLeft = (g.outputWidth - g.resizedWidth) / 2;
  g.padTop = (g.outputHeight - g.resizedHeight) / 2;
  // A one-tap kernel is the identity: no blur, and the same fingerprint as no blur.
  if (p.blur.sigma.size() == 2 && p.blur.sigma[1] > 0_r && p.blur.kernel > 1) {
    g.kernel = p.blur.kernel;
    g.sigmaLow = p.blur.sigma[0];
    g.sigmaHigh = p.blur.sigma[1];
    MOCHI_ERROR_IF_NOT(
        g.kernel / 2 < std::min(g.outputWidth, g.outputHeight),
        error,
        "image transform: the blur reaches past the image (reflected borders need a larger image)");
  }
  return g;
}

SensorCameraParams superdex::robotics::RenderedCameraParams(
    SensorCameraParams const& sensor,
    ImageTransformGeometry const& g) {
  double const sx =
      static_cast<double>(g.renderWidth) / static_cast<double>(g.window[2] - g.window[0]);
  double const sy =
      static_cast<double>(g.renderHeight) / static_cast<double>(g.window[3] - g.window[1]);
  SensorCameraParams camera = sensor;
  camera.width = g.renderWidth;
  camera.height = g.renderHeight;
  camera.fx = static_cast<real>(sensor.fx * sx);
  camera.fy = static_cast<real>(sensor.fy * sy);
  camera.cx = static_cast<real>((sensor.cx - g.window[0]) * sx);
  camera.cy = static_cast<real>((sensor.cy - g.window[1]) * sy);
  return camera;
}

std::array<float, 255> const& superdex::robotics::Srgb8Thresholds() {
  return kSrgb8Thresholds;
}

uint8_t superdex::robotics::EncodeSrgb8(float linear) {
  std::array<float, 255> const& t = Srgb8Thresholds();
  // The GPU kernels search the same way; NaN compares false everywhere and becomes 0.
  int lo = 0;
  int hi = 255;
  while (lo < hi) {
    int const mid = (lo + hi) / 2;
    if (t[static_cast<std::size_t>(mid)] <= linear) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return static_cast<uint8_t>(lo);
}

ImageResampleAxis superdex::robotics::MakeResampleAxis(int inputSize, int outputSize) {
  ImageResampleAxis axis;
  double const scale = static_cast<double>(inputSize) / outputSize;
  double const support = scale >= 1.0 ? scale : 1.0;
  double const invScale = scale >= 1.0 ? 1.0 / scale : 1.0;
  auto const center = [scale](int o) { return scale * (o + 0.5); };
  axis.first.resize(outputSize);
  axis.count.resize(outputSize);
  for (int o = 0; o < outputSize; ++o) {
    int const lo = std::max(static_cast<int>(center(o) - support + 0.5), 0);
    int const hi = std::min(static_cast<int>(center(o) + support + 0.5), inputSize);
    axis.first[o] = lo;
    axis.count[o] = hi - lo;
    axis.taps = std::max(axis.taps, hi - lo);
  }
  axis.weights.resize(static_cast<std::size_t>(outputSize) * axis.taps, 0.0f);
  DynamicArray<double> w(static_cast<std::size_t>(axis.taps));
  for (int o = 0; o < outputSize; ++o) {
    double total = 0.0;
    for (int i = 0; i < axis.count[o]; ++i) {
      w[i] = std::max(0.0, 1.0 - std::abs((axis.first[o] + i - center(o) + 0.5) * invScale));
      total += w[i];
    }
    for (int i = 0; i < axis.count[o]; ++i) {
      axis.weights[static_cast<std::size_t>(o) * axis.taps + i] =
          static_cast<float>(total > 0.0 ? w[i] / total : 0.0);
    }
  }
  return axis;
}

std::array<float, kImageBlurMaxKernel> superdex::robotics::GaussianTaps(int kernel, real sigma) {
  std::array<float, kImageBlurMaxKernel> taps{};
  if (kernel < 1 || kernel > kImageBlurMaxKernel || !(sigma > 0_r)) {
    return taps;
  }
  std::array<double, kImageBlurMaxKernel> w{};
  double total = 0.0;
  for (int i = 0; i < kernel; ++i) {
    double const x = (i - kernel / 2) / static_cast<double>(sigma);
    w[static_cast<std::size_t>(i)] = std::exp(-0.5 * x * x);
    total += w[static_cast<std::size_t>(i)];
  }
  for (int i = 0; i < kernel; ++i) {
    taps[static_cast<std::size_t>(i)] = static_cast<float>(w[static_cast<std::size_t>(i)] / total);
  }
  return taps;
}

real superdex::robotics::ImageBlurSigma(
    ImageTransformGeometry const& g,
    std::string_view camera,
    uint64_t episodeSeed,
    int64_t captureStep) {
  if (g.kernel == 0) {
    return 0_r;
  }
  std::string key = "image/";
  key += camera;
  key += "/blur";
  uint64_t state = Derive(episodeSeed, key, static_cast<uint64_t>(captureStep));
  return static_cast<real>(Uniform(state, g.sigmaLow, g.sigmaHigh));
}

void superdex::robotics::ApplyImageTransform(
    ImageTransformGeometry const& g,
    Span<uint8_t const> render,
    real sigma,
    Span<uint8_t> out,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      g.renderWidth > 0 && g.renderHeight > 0 && g.resizedWidth > 0 && g.resizedHeight > 0 &&
          g.padLeft >= 0 && g.padTop >= 0 && g.padLeft + g.resizedWidth <= g.outputWidth &&
          g.padTop + g.resizedHeight <= g.outputHeight,
      error,
      "ApplyImageTransform: the geometry's sizes and pad do not fit (see ResolveImageTransform)");
  MOCHI_ERROR_IF_NOT(
      g.kernel == 0 ||
          (g.kernel % 2 == 1 && g.kernel <= kImageBlurMaxKernel &&
           g.kernel / 2 < std::min(g.outputWidth, g.outputHeight)),
      error,
      "ApplyImageTransform: the blur does not fit the geometry (see ResolveImageTransform)");
  MOCHI_ERROR_RETURN(error);
  std::size_t const renderBytes = static_cast<std::size_t>(g.renderWidth) * g.renderHeight * 3;
  std::size_t const plane = static_cast<std::size_t>(g.outputWidth) * g.outputHeight;
  MOCHI_ERROR_IF_NOT(
      render.size() == renderBytes && out.size() == plane * 3,
      error,
      "ApplyImageTransform: the render or the output has the wrong size");
  MOCHI_ERROR_RETURN(error);
  ImageResampleAxis const ax = MakeResampleAxis(g.renderWidth, g.resizedWidth);
  ImageResampleAxis const ay = MakeResampleAxis(g.renderHeight, g.resizedHeight);
  std::array<float, kImageBlurMaxKernel> const taps = GaussianTaps(g.kernel, sigma);
  bool const blur = g.kernel > 0 && sigma > 0_r;
  int const reach = g.kernel / 2;
  DynamicArray<float> padded(plane);
  DynamicArray<float> rows(plane);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < g.outputHeight; ++y) {
      for (int x = 0; x < g.outputWidth; ++x) {
        int const rx = x - g.padLeft;
        int const ry = y - g.padTop;
        bool const inside = rx >= 0 && ry >= 0 && rx < g.resizedWidth && ry < g.resizedHeight;
        padded[static_cast<std::size_t>(y) * g.outputWidth + x] =
            inside ? Resampled(g, ax, ay, render, rx, ry, c) : 0.0f;
      }
    }
    uint8_t* const target = out.data() + c * plane;
    if (!blur) {
      for (std::size_t i = 0; i < plane; ++i) {
        target[i] = RoundToByte(padded[i]);
      }
      continue;
    }
    for (int y = 0; y < g.outputHeight; ++y) {
      for (int x = 0; x < g.outputWidth; ++x) {
        float sum = 0.0f;
        for (int d = 0; d < g.kernel; ++d) {
          int const sx = Reflect(x + d - reach, g.outputWidth);
          sum = std::fma(
              taps[static_cast<std::size_t>(d)],
              padded[static_cast<std::size_t>(y) * g.outputWidth + sx],
              sum);
        }
        rows[static_cast<std::size_t>(y) * g.outputWidth + x] = sum;
      }
    }
    for (int y = 0; y < g.outputHeight; ++y) {
      for (int x = 0; x < g.outputWidth; ++x) {
        float sum = 0.0f;
        for (int d = 0; d < g.kernel; ++d) {
          int const sy = Reflect(y + d - reach, g.outputHeight);
          sum = std::fma(
              taps[static_cast<std::size_t>(d)],
              rows[static_cast<std::size_t>(sy) * g.outputWidth + x],
              sum);
        }
        target[static_cast<std::size_t>(y) * g.outputWidth + x] = RoundToByte(sum);
      }
    }
  }
}

std::string superdex::robotics::CanonicalImageTransform(
    std::string_view camera,
    ImageTransformGeometry const& g) {
  auto const micro = [](real v) { return std::llround(static_cast<double>(v) * 1e6); };
  char text[512];
  std::snprintf(
      text,
      sizeof(text),
      "sensor=%dx%d;window=%d,%d,%d,%d;render=%dx%d;resized=%dx%d;output=%dx%d;pad=%d,%d;"
      "blur=%d,%lld,%lld",
      g.sensorWidth,
      g.sensorHeight,
      g.window[0],
      g.window[1],
      g.window[2],
      g.window[3],
      g.renderWidth,
      g.renderHeight,
      g.resizedWidth,
      g.resizedHeight,
      g.outputWidth,
      g.outputHeight,
      g.padLeft,
      g.padTop,
      g.kernel,
      static_cast<long long>(micro(g.sigmaLow)),
      static_cast<long long>(micro(g.sigmaHigh)));
  return "camera=" + std::string(camera) + ";" + text;
}

std::string superdex::robotics::ImageTransformFingerprint(Span<std::string const> canonicalTexts) {
  uint64_t hash = 0xcbf29ce484222325ull;
  auto const add = [&hash](char c) {
    hash ^= static_cast<unsigned char>(c);
    hash *= 0x100000001b3ull;
  };
  for (std::string const& text : canonicalTexts) {
    for (char const c : text) {
      add(c);
    }
    add('\n');
  }
  return "superdex-image-1:" + Hex16(hash);
}
