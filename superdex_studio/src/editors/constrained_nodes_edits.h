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

// The constrained node edits of nested soft actors, which rewrite their models: they stay pending
// until Rebuild Models writes them into the models.

#include "editors/nested_soft_actors.h"
#include "ui/reorderable_list.h"

#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_core/utils/error.h>
#include <mochi_physics/utils/mochi_prefab.h>
#include <mochi_renderer/path.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace mochi {
class Actor;
class Scene;
} // namespace mochi

namespace mochi_renderer {
class Scene;
} // namespace mochi_renderer

namespace superdex::studio {

class AssetManager;
class SuperDexStudio;
struct StagedActor;

// The constrained node edits of the nested soft actors of a prefab or bot, each keyed by a name
// unique in it, with the UI that makes and rebuilds them.
class ConstrainedNodesEdits {
 public:
  // Runs a function on a scratch copy of the articulated actor, without its nested soft actors, at
  // the zero pose.
  using WithScratch = std::function<
      void(mochi::Error&, std::function<void(mochi::Scene const&, mochi::Actor const&)> const&)>;

  explicit ConstrainedNodesEdits(SuperDexStudio* studio) : _studio(studio) {}

  // The constrained node sets nested soft actor @p key (@p soft) shows: pending, or as built, with
  // its model's skinning bones named by @p linkNames.
  std::vector<ConstrainedNodeSet> Shown(
      std::string const& key,
      mochi::prefab::NestedSoftActorPrefab const& soft,
      std::vector<std::string> const& linkNames = {});

  // The Constrained Nodes section of @p key, picking among @p linkNames. Auto-Select measures the
  // links
  // @p canMeasure accepts on @p withScratch, whose actor has @p scale. Returns true when an edit
  // becomes pending.
  bool Show(
      std::string const& key,
      mochi::prefab::NestedSoftActorPrefab const& soft,
      std::vector<std::string> const& linkNames,
      std::function<bool(std::string const& link)> const& canMeasure,
      WithScratch const& withScratch,
      mochi::real scale);

  // Draws the open set's nodes of @p key, staged as @p staged, over @p scene.
  void Draw(
      std::string const& key,
      mochi::prefab::NestedSoftActorPrefab const& soft,
      StagedActor const& staged,
      mochi_renderer::Scene& scene,
      mochi::CoordinateSpaceConverter const& editorToRenderer);

  // Sets the nested soft actors of the asset, each key with its model path, and drops the pending
  // edits of any other, or of one whose model changed, or whose model file changed since it was
  // staged.
  void Keep(std::map<std::string, std::string> users);

  // The Rebuild Models button and its popup, for the asset at @p self. A rebuild has @p setBones
  // set each set's skinning bone, writes the sets into the models, then has @p setLink move each
  // nested soft actor it rebuilt to the link it is constrained to (none when several do). It writes
  // no model unless it can write them all, and refuses several links on a model that a nested soft
  // actor a skin blends (@p blended) uses. Returns true once it rebuilt one.
  bool ShowRebuildButton(
      mochi::Path const& self,
      std::function<void(std::string const& key, ConstrainedNodeSet& set)> const& setBones,
      std::function<void(std::string const& key, std::string const& link)> const& setLink,
      std::function<bool(std::string const& key)> const& blended);

  // Moves the edits of @p from to @p to, or drops them if @p to is empty.
  void Rename(std::string const& from, std::string const& to);

  // Whether any edits are pending.
  bool HasPending() const;

 private:
  struct Pending {
    std::string modelPath;
    std::vector<ConstrainedNodeSet> sets;
    // The model file's modification time and size when the edit was staged
    std::pair<std::filesystem::file_time_type, std::uintmax_t> stamp;

    bool operator==(Pending const&) const = default;
  };
  // The pending edits as the Rebuild Models popup resolved them
  struct Resolved {
    std::map<std::string, Pending> from; // the pending edits resolved
    std::map<std::string, Pending> edits; // with their sets' bones
    std::string problem; // why they cannot be rebuilt, or empty
  };
  // The Constrained Nodes section's own state.
  struct NodesState {
    int hoveredNode = -1; // the node of the row under the mouse, or -1
    bool showAll = false; // also draw the nodes that are not constrained
    float distanceMm = 2.0f; // the Auto-Select distance
    std::string error; // why the open set's last auto-selection failed, or empty
  };

  bool ShowNodes(
      std::vector<int>& nodes,
      int numNodes,
      std::function<std::vector<int>(mochi::real, mochi::Error&)> const& selectNear);
  std::string Problem(
      std::map<std::string, Pending> const& resolved,
      mochi::Path const& self,
      std::function<bool(std::string const& key)> const& blended) const;
  std::vector<std::string> Rebuild(
      std::map<std::string, Pending> const& resolved,
      mochi::Error& error);

  AssetManager& Assets() const;

  SuperDexStudio* _studio;
  std::map<std::string, Pending> _pending;
  std::map<std::string, std::string> _users;
  DragReorderState _drag;
  int _openSet = 0;
  NodesState _state;
  Resolved _resolved;
};

} // namespace superdex::studio
