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

// superdex_replay_export: recorded episodes (.rrd) to a replay bundle (see README.md).

#include <superdex_replay/exporter.h>

#include <mochi_core/mochi_init.h>

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

constexpr char const* kUsage =
    "usage: superdex_replay_export --out DIR [--superdex-root DIR] [--shots FILE.json] "
    "[--max-rate HZ] [--scene auto|none|NAME] [--scene-table FILE] EPISODE.rrd...\n"
    "  --superdex-root DIR: the folder recorded files are relative to (default: the outermost one\n"
    "    above the working directory whose assets/ holds a .superdex_root marker, else, from an\n"
    "    monorepo root, its SuperDex folder)\n"
    "  --max-rate HZ: samples at least 1/HZ apart (default 60; 0 keeps every row)\n"
    "  --scene auto|none|NAME: the render-only scene to draw in: auto (default) the one the scene\n"
    "    table gives the recorded lab, none, or the table's scene NAME (README.md, Scenes)\n"
    "  --scene-table FILE: the scene table (default: the SuperDex folder's\n"
    "    assets/prefabs/internal/r3_lab_dressing/render_scenes.json)\n";

} // namespace

int main(int argc, char** argv) {
  mochi::Initialize();
  superdex::replay::ExportOptions options;
  for (int i = 1; i < argc; ++i) {
    std::string const arg = argv[i];
    bool const hasValue = i + 1 < argc;
    if (arg == "--out" && hasValue) {
      options.out = argv[++i];
    } else if (arg == "--superdex-root" && hasValue) {
      options.superdexRoot = argv[++i];
    } else if (arg == "--max-rate" && hasValue) {
      char const* const text = argv[++i];
      char const* const end = text + std::strlen(text);
      auto const [at, error] = std::from_chars(text, end, options.maxRateHz);
      if (error != std::errc() || at != end || !std::isfinite(options.maxRateHz) ||
          options.maxRateHz < 0.0) {
        std::fprintf(stderr, "--max-rate takes a number of Hz, not %s\n%s", text, kUsage);
        return 2;
      }
    } else if (arg == "--scene" && hasValue) {
      options.scene = argv[++i];
    } else if (arg == "--scene-table" && hasValue) {
      options.sceneTable = argv[++i];
    } else if (arg == "--shots" && hasValue) {
      options.shotsFile = argv[++i];
    } else if (arg.starts_with("--")) {
      std::fprintf(stderr, "unknown option %s\n%s", arg.c_str(), kUsage);
      return 2;
    } else {
      options.recordings.push_back(arg);
    }
  }
  if (options.out.empty() || options.recordings.empty()) {
    std::fprintf(stderr, "%s", kUsage);
    return 2;
  }
  std::string summary;
  std::string error;
  if (!superdex::replay::Export(options, summary, error)) {
    std::fprintf(stderr, "FAILED: %s\n", error.c_str());
    return 1;
  }
  std::printf("%s\n", summary.c_str());
  return 0;
}
