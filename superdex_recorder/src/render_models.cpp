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

#include <superdex_recorder/render_models.h>

#include <superdex_recorder/recorder.h>

#include <filesystem>

namespace superdex::recorder {

void WriteOverlay(
    Episode& episode,
    std::string_view entityPath,
    std::string_view bodyEntityPath,
    mochi::Error& error) {
  episode.WriteConstantText(
      entityPath,
      {"superdex.archetypes.RenderOverlay", "superdex.render.body"},
      bodyEntityPath,
      error);
}

std::string detail::PortableAssetPath(std::string_view file) {
  std::filesystem::path const path = std::filesystem::path{file}.lexically_normal();
  std::filesystem::path root;
  std::filesystem::path child;
  for (std::filesystem::path dir = path.parent_path(); dir.has_relative_path();
       child = dir, dir = dir.parent_path()) {
    // The marker superdex_robotics' FindRootMarker looks for.
    if (dir.filename() == "assets" && !child.empty() &&
        std::filesystem::exists(child / ".superdex_root")) {
      root = dir.parent_path();
    }
  }
  return (root.empty() ? path : path.lexically_relative(root)).generic_string();
}

} // namespace superdex::recorder
