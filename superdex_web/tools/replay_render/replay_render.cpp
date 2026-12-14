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

// superdex_replay_render: a replay bundle to videos, offscreen. Each shot becomes
// DIR/NAME_SHOT.mp4, drawn as the browser viewer draws the replay, at exact playlist times t =
// start + i / fps, both ends included (see replay/README.md).
//
// It draws with Vulkan through the system's loader: on a machine without a GPU, Mesa's lavapipe
// (set VK_ICD_FILENAMES to its lvp_icd.*.json).

// Must be first: cleans up the Windows macros that clash with Filament before its headers.
#include <mochi_renderer/windows_compat.h>

#include "lighting.h"
#include "replay_scene.h"

#include <superdex_replay/bundle.h>

#include <mochi_core/mochi_init.h>
#include <mochi_core/utils/coordinate_space.h>
#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_renderer/camera.h>
#include <mochi_renderer/debug.h>
#include <mochi_renderer/mochi_renderer.h>
#include <mochi_renderer/render_space.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/type_conversions.h>

#include <filament/Renderer.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using superdex::web::ReplayScene;

// Frames drawn at the start before the first frame kept, once models, textures and shaders load.
constexpr int kWarmUpFrames = 5;
// How long to sleep between deliveries of Filament's readback callbacks while waiting for one.
constexpr std::chrono::microseconds kPumpInterval{100};
constexpr float kNearPlane = 0.01f; // [m]
constexpr float kFarPlane = 50.0f; // [m]
constexpr char const* kIbl = "superdex_studio/assets/ibl/studio_small_08_1k.hdr";
// rrd_video's encoding, which browsers play: sRGB frames as BT.709, limited range.
constexpr char const* kEncoding =
    "-vf scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
    "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709 "
    "-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv "
    "-c:v libx264 -crf 18 -preset slow -movflags +faststart";

struct Options {
  std::string manifest;
  std::string out = ".";
  std::string name;
  std::vector<std::string> shots;
  int width = 1920;
  int height = 1080;
  int fps = 60;
  double start = 0.0;
  double end = -1.0; // the playlist's end
  std::vector<std::string> hiddenLayers;
  std::string show = "render";
  std::string superdexRoot;
  std::string ffmpeg = "ffmpeg";
  /* The "scene" option (replay README.md, Scenes): auto, none or a scene name. */
  std::string scene = "auto";
};

// @p text as one shell word: single-quoted for sh, double-quoted for cmd.exe (a Windows path
// cannot hold a double quote).
std::string ShellQuote(std::string const& text) {
#ifdef _WIN32
  return "\"" + text + "\"";
#else
  std::string quoted = "'";
  for (char const c : text) {
    quoted += c == '\'' ? std::string("'\\''") : std::string(1, c);
  }
  return quoted + "'";
#endif
}

// Runs @p command in the shell with a pipe to its standard input that passes bytes unchanged.
FILE* OpenWritePipe(std::string const& command) {
#ifdef _WIN32
  // cmd.exe /c drops the first and last quote of its line, so the line gets a pair of its own.
  return _popen(("\"" + command + "\"").c_str(), "wb");
#else
  return popen(command.c_str(), "w");
#endif
}

// The command's exit code, or -1 when it did not exit normally.
int ClosePipe(FILE* pipe) {
#ifdef _WIN32
  return _pclose(pipe);
#else
  int const status = pclose(pipe);
  return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

// A renderer lit as Studio is, the replay, and an offscreen camera.
class Host {
 public:
  bool SetUp(Options const& o, std::string const& ibl, std::string& error) {
    _scene = ReplayScene::Load(o.manifest, error, o.scene);
    if (_scene == nullptr) {
      return false;
    }
    for (std::string const& layer : o.hiddenLayers) {
      if (!_scene->ShowLayer(layer, false)) {
        error = o.manifest + " has no layer " + layer;
        return false;
      }
    }
    if (!_scene->SetShow(o.show)) {
      error = "--show takes render, collision or both, not " + o.show;
      return false;
    }
    // A replay in a render-only room is lit for the room (README.md, Scenes).
    bool const room = !_scene->GetRenderScene().empty();
    superdex::web::LightingPreset const& lighting =
        room ? superdex::web::RoomLighting() : superdex::web::StudioLighting();
    mochi_renderer::MochiRenderer::Config config;
    config.backend = filament::Engine::Backend::VULKAN;
    config.viewSettings = lighting.view;
    _renderer = mochi_renderer::MochiRenderer::Create(config);
    if (_renderer == nullptr) {
      error = "could not create the Vulkan renderer";
      return false;
    }
    filament::Renderer::ClearOptions clear;
    clear.clearColor = lighting.background;
    clear.clear = true;
    _renderer->GetFilamentRenderer()->setClearOptions(clear);
    mochi_renderer::Scene* scene = _renderer->GetScene();
    superdex::web::SetUpLighting(lighting, *scene);
    if (!superdex::web::SetEnvironmentLight(
            lighting, *scene, *_renderer->GetResourceManager(), ibl)) {
      error = "could not load the environment light " + ibl;
      return false;
    }
    _toRender = mochi::CoordinateSpaceConverter(
        mochi::CoordinateSpace{mochi::CoordinateSpaceAxes::FLU, 1.0},
        mochi_renderer::RenderSpace());
    _render.scene = scene;
    _render.resources = _renderer->GetResourceManager();
    _render.debugDraw = scene->CreateDebugDraw();
    _render.toRender = &_toRender;
    if (!_scene->SetUpRendering(_render)) {
      error = "could not set up the replay's rendering";
      return false;
    }
    _camera = _renderer->CreateObservationCamera("replay", o.width, o.height);
    _camera->SetClipPlanes(kNearPlane, kFarPlane);
    if (room) {
      _camera->ApplyViewSettings(lighting.view);
    }
    _aspect = static_cast<double>(o.width) / o.height;
    return true;
  }

  // Starts drawing shot @p shot at playlist time @p time; StartReadback() then reads it back.
  void Draw(int shot, double time) {
    Pose(shot, time);
    _camera->RenderFrame();
    _renderer->GetEngine()->flush();
  }

  // Whether the replay draws a deforming surface (see ReplayScene::HasSurfaces).
  [[nodiscard]] bool HasSurfaces() const {
    return _scene->HasSurfaces();
  }

  // Starts reading back the frame drawn last; Collect() returns it.
  std::future<mochi_renderer::RenderResult> StartReadback() {
    std::future<mochi_renderer::RenderResult> frame = _camera->ReadPixelsAsync();
    _renderer->GetEngine()->flush();
    return frame;
  }

  // Waits for @p frame, delivering Filament's readback callbacks meanwhile.
  mochi_renderer::RenderResult Collect(std::future<mochi_renderer::RenderResult>& frame) {
    while (frame.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      _renderer->GetEngine()->pumpMessageQueues();
      std::this_thread::sleep_for(kPumpInterval);
    }
    return frame.get();
  }

 private:
  // Poses the replay and the camera for shot @p shot at playlist time @p time.
  void Pose(int shot, double time) {
    _scene->Seek(time);
    superdex::replay::Camera const c = _scene->GetShotCamera(shot);
    _camera->SetFov(static_cast<float>(superdex::web::FitShotFieldOfView(c.fovDeg, _aspect)));
    _camera->LookAt(
        filament::math::double3(superdex::web::ToRender(_render, c.eye)),
        filament::math::double3(superdex::web::ToRender(_render, c.target)),
        filament::math::double3(
            mochi_renderer::ToFilament<float>(
                _toRender.DirectionToOutput(mochi::Real3{0.0f, 0.0f, 1.0f}))));
    _render.debugDraw->Clear();
    _scene->UpdateRendering(_render);
    _render.debugDraw->Commit();
  }

  std::unique_ptr<mochi_renderer::MochiRenderer> _renderer;
  mochi::CoordinateSpaceConverter _toRender;
  superdex::web::RenderContext _render;
  mochi_renderer::ObservationCamera* _camera = nullptr;
  double _aspect = 16.0 / 9.0;
  // Destroyed before the renderer (members go in reverse), since it holds objects made through it.
  std::unique_ptr<ReplayScene> _scene;
};

// Draws shot @p shot from @p start for @p frames frames into @p stem.mp4, or returns false after
// printing why it failed. Each frame renders while the one before it is read back, and is written
// to ffmpeg while the next one renders.
bool RenderShot(
    Options const& o,
    Host& host,
    int shot,
    double start,
    int frames,
    std::string const& stem) {
#ifdef _WIN32
  // cmd.exe expands %NAME% even inside double quotes.
  if ((o.ffmpeg + stem).find('%') != std::string::npos) {
    std::fprintf(stderr, "FAILED: cmd.exe cannot pass a path holding %% (%s)\n", stem.c_str());
    return false;
  }
#endif
  for (int i = 0; i < kWarmUpFrames; ++i) {
    host.Draw(shot, start);
    std::future<mochi_renderer::RenderResult> frame = host.StartReadback();
    (void)host.Collect(frame);
  }
  std::ostringstream command;
  command << ShellQuote(o.ffmpeg)
          << " -hide_banner -loglevel error -y -f rawvideo -pix_fmt rgba -s " << o.width << "x"
          << o.height << " -framerate " << o.fps << " -i - " << kEncoding << " "
          << ShellQuote(stem + ".mp4");
  FILE* pipe = OpenWritePipe(command.str());
  if (pipe == nullptr) {
    std::fprintf(stderr, "FAILED: cannot start %s\n", o.ffmpeg.c_str());
    return false;
  }
  // The previous frame's write; a frame waits for it, so frames reach ffmpeg in order.
  std::future<bool> writing;
  auto const write = [&](mochi_renderer::RenderResult frame) {
    bool const written = !writing.valid() || writing.get();
    writing = std::async(std::launch::async, [pipe, frame = std::move(frame)] {
      return frame.IsValid() &&
          std::fwrite(frame.pixels.data(), 1, frame.pixels.size(), pipe) == frame.pixels.size();
    });
    return written;
  };
  // A frame renders into the camera's one render target while the previous frame's readback,
  // issued before it, completes; Vulkan runs that readback before the frame's pass. Only one
  // readback is in flight: Filament's Vulkan backend frees a finished readback's command buffer on
  // its own thread, from the pool that the driver thread allocates the next readback's from, so two
  // readbacks in flight corrupt the pool. A frame's readback starts once the previous frame's has
  // been delivered, which also keeps Filament from skipping a frame (a skipped frame would repeat
  // the previous image). A replay with a deforming surface draws a frame only once the previous one
  // is delivered: drawing refills the surface's vertex buffers, which the previous frame's upload
  // may still be reading.
  bool const oneAtATime = host.HasSurfaces();
  std::future<mochi_renderer::RenderResult> reading;
  bool ok = true;
  for (int f = 0; ok && f < frames; ++f) {
    if (oneAtATime && reading.valid()) {
      ok = write(host.Collect(reading));
    }
    host.Draw(shot, start + static_cast<double>(f) / o.fps);
    if (!oneAtATime && reading.valid()) {
      ok = write(host.Collect(reading));
    }
    reading = host.StartReadback();
  }
  mochi_renderer::RenderResult last = host.Collect(reading);
  ok = write(std::move(last)) && ok;
  ok = writing.get() && ok;
  int const status = ClosePipe(pipe);
  if (!ok || status != 0) {
    std::fprintf(
        stderr,
        "FAILED: %s: %s, and ffmpeg exited with %d\n",
        stem.c_str(),
        ok ? "every frame reached ffmpeg" : "a frame did not render or reach ffmpeg",
        status);
    return false;
  }
  return true;
}

int Render(Options const& o) {
  std::string const root = superdex::replay::FindSuperdexRoot(o.superdexRoot);
  if (root.empty()) {
    std::fprintf(
        stderr,
        "FAILED: no SuperDex folder (one whose assets/ holds a .superdex_root marker) above the "
        "working directory or in its %s; pass --superdex-root\n",
        superdex::replay::kSuperdexInCheckout);
    return 1;
  }
  std::string const ibl = (fs::path(root) / kIbl).string();
  if (!fs::exists(ibl)) {
    std::fprintf(stderr, "FAILED: no environment light at %s (see --superdex-root)\n", ibl.c_str());
    return 1;
  }
  std::string error;
  superdex::replay::Bundle bundle;
  if (!superdex::replay::ReadBundle(o.manifest, bundle, error)) {
    std::fprintf(stderr, "FAILED: %s\n", error.c_str());
    return 1;
  }
  superdex::replay::ApplySceneOption(bundle, o.scene);
  for (std::string const& wanted : o.shots) {
    if (std::none_of(bundle.shots.begin(), bundle.shots.end(), [&wanted](auto const& shot) {
          return shot.name == wanted;
        })) {
      std::fprintf(stderr, "FAILED: %s has no shot %s\n", o.manifest.c_str(), wanted.c_str());
      return 1;
    }
  }
  // In the bundle's order, each once.
  std::vector<int> shots;
  for (size_t i = 0; i < bundle.shots.size(); ++i) {
    if (o.shots.empty() ||
        std::find(o.shots.begin(), o.shots.end(), bundle.shots[i].name) != o.shots.end()) {
      shots.push_back(static_cast<int>(i));
    }
  }
  if (shots.empty()) {
    std::fprintf(stderr, "FAILED: %s lacks a shot asked for\n", o.manifest.c_str());
    return 1;
  }
  std::error_code directoryError;
  fs::create_directories(o.out, directoryError);
  if (directoryError) {
    std::fprintf(stderr, "FAILED: cannot make %s\n", o.out.c_str());
    return 1;
  }
  std::string const name = o.name.empty()
      ? fs::absolute(o.manifest).lexically_normal().parent_path().filename().string()
      : o.name;
  double const duration = superdex::replay::GetDuration(bundle);
  double const start = std::clamp(o.start, 0.0, duration);
  double const end = o.end < 0.0 ? duration : std::clamp(o.end, start, duration);
  int const frames = static_cast<int>(std::floor((end - start) * o.fps + 1e-9)) + 1;
  for (int const shot : shots) {
    // A renderer per shot, so that each video is the same however many shots are drawn.
    Host host;
    if (!host.SetUp(o, ibl, error)) {
      std::fprintf(stderr, "FAILED: %s\n", error.c_str());
      return 1;
    }
    std::string const stem = (fs::path(o.out) / (name + "_" + bundle.shots[shot].name)).string();
    if (!RenderShot(o, host, shot, start, frames, stem)) {
      return 1;
    }
    std::printf("%s.mp4: %d frames at %d fps\n", stem.c_str(), frames, o.fps);
  }
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  mochi::Initialize();
#ifndef _WIN32
  // A failed ffmpeg closes the pipe: the write fails and says so, rather than the process dying.
  std::signal(SIGPIPE, SIG_IGN);
#endif
  Options o;
  bool sized = true;
  for (int i = 1; i < argc; ++i) {
    std::string const arg = argv[i];
    bool const hasValue = i + 1 < argc;
    if (arg == "--out" && hasValue) {
      o.out = argv[++i];
    } else if (arg == "--name" && hasValue) {
      o.name = argv[++i];
    } else if (arg == "--shot" && hasValue) {
      o.shots.emplace_back(argv[++i]);
    } else if (arg == "--size" && hasValue) {
      sized = std::sscanf(argv[++i], "%dx%d", &o.width, &o.height) == 2;
    } else if (arg == "--fps" && hasValue) {
      o.fps = std::atoi(argv[++i]);
    } else if (arg == "--start" && hasValue) {
      o.start = std::atof(argv[++i]);
    } else if (arg == "--end" && hasValue) {
      o.end = std::atof(argv[++i]);
    } else if (arg == "--hide-layer" && hasValue) {
      o.hiddenLayers.emplace_back(argv[++i]);
    } else if (arg == "--show" && hasValue) {
      o.show = argv[++i];
    } else if (arg == "--superdex-root" && hasValue) {
      o.superdexRoot = argv[++i];
    } else if (arg == "--scene" && hasValue) {
      o.scene = argv[++i];
    } else if (arg == "--ffmpeg" && hasValue) {
      o.ffmpeg = argv[++i];
    } else if (arg.starts_with("--") || !o.manifest.empty()) {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    } else {
      o.manifest = arg;
    }
  }
  // yuv420p needs an even width and height.
  bool const even = o.width % 2 == 0 && o.height % 2 == 0;
  if (o.manifest.empty() || !sized || o.width <= 0 || o.height <= 0 || !even || o.fps <= 0) {
    std::fprintf(
        stderr,
        "usage: superdex_replay_render BUNDLE/manifest.json [--out DIR] [--name NAME] "
        "[--shot NAME]... [--size WxH, both even] [--fps N] [--start S] [--end S] "
        "[--hide-layer LAYER]... [--show render|collision|both] [--superdex-root DIR] "
        "[--scene auto|none|NAME] [--ffmpeg FFMPEG]\n"
        "  --scene: auto (default) draws the bundle's render-only room; none draws it barebones\n"
        "    (no room, ground grid, studio light; README.md, Scenes)\n"
        "  --superdex-root DIR: the SuperDex folder, for its environment light (default: the\n"
        "    outermost one above the working directory whose assets/ holds a .superdex_root\n"
        "    marker, else, from the monorepo root, its SuperDex folder)\n");
    return 2;
  }
  return Render(o);
}
