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

// The render-only scene table (README.md, "Scenes") and the placement of a scene's room and a lab's
// props, which the exporter draws in replays and the browser viewer in live lab scenes. Nothing
// here changes what is simulated.

#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/transform_rt.h>

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace superdex::replay {

/* @brief The scene table under the assets folder (the exporter's kSceneTable is under the SuperDex
 * folder). */
inline constexpr char const* kSceneTableInAssets =
    "prefabs/internal/r3_lab_dressing/render_scenes.json";

/* @brief A render-only stand-in (README.md, "Scenes"): the recorded bodies whose ids start with
 * `bodies` (one rigid fixture a lab draws from its collision meshes) draw nothing, and a stand-in
 * draws in their place on their own simulated pose, carried by the first of them:
 * - fit "exact": their collision triangles as one model in `color` (the sim's shape, styled);
 * - fit "tabletop": `model` (bounds modelLo..modelHi in its frame, Z up [m]) with its top on their
 *   top, over their footprint, its legs down to the room floor; one static body only, and no
 *   moving body may ever enter the space under it;
 * - fit "bounds": `model` fitted to their bounds (one scale across, one up, on their bottom). */
struct SceneStandIn {
  std::string bodies;
  std::string fit = "bounds";
  std::string model;
  std::vector<double> modelLo;
  std::vector<double> modelHi;
  std::vector<double> color;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneStandIn)
  MOCHI_FIELD(bodies)
  MOCHI_FIELD(fit)
  MOCHI_FIELD(model)
  MOCHI_FIELD(modelLo)
  MOCHI_FIELD(modelHi)
  MOCHI_FIELD(color)
  MOCHI_STRUCT_END()
};

/* @brief A scene: its prefab, relative to the table, and its stand-ins. */
struct SceneSpec {
  std::string name;
  std::string prefab;
  std::vector<SceneStandIn> standIns;
  /* The room floor over the ground, so that the ground's shadow catcher does not fight it [m]. */
  double floorAboveGround = 0.001;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneSpec)
  MOCHI_FIELD(name)
  MOCHI_FIELD(prefab)
  MOCHI_FIELD(standIns)
  MOCHI_FIELD(floorAboveGround)
  MOCHI_STRUCT_END()
};

/* @brief A render-only prop of a lab's staging: `model` (relative to the table) at a pose in the
 * lab's world (Z up [m]), at one scale. */
struct SceneProp {
  std::string name;
  std::string model;
  std::vector<double> translation;
  std::vector<double> rotation;
  double scale = 1.0;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneProp)
  MOCHI_FIELD(name)
  MOCHI_FIELD(model)
  MOCHI_FIELD(translation)
  MOCHI_FIELD(rotation)
  MOCHI_FIELD(scale)
  MOCHI_STRUCT_END()
};

/* @brief A lab's entry, by its path under assets/: its scene and, optionally, its staging: the room
 * floor at floorZ and the room's origin at roomOrigin (both in the lab's world, Z up [m]; the lab
 * itself never moves), and props such as a table. Without staging a replay's room stands on the
 * robot's base and the stage's ground (lowered by floorBelowGround). */
struct SceneLab {
  std::string lab;
  std::string scene;
  double floorBelowGround = 0.0;
  std::optional<double> floorZ;
  std::vector<double> roomOrigin;
  std::vector<SceneProp> props;
  /* Bodies, by id prefix, that draw nothing (a lab table a prop replaces); their collision meshes
   * stay for the collision view. */
  std::vector<std::string> hide;
  bool dropPedestals = false;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneLab)
  MOCHI_FIELD(lab)
  MOCHI_FIELD(scene)
  MOCHI_FIELD(floorBelowGround)
  MOCHI_FIELD(floorZ)
  MOCHI_FIELD(roomOrigin)
  MOCHI_FIELD(props)
  MOCHI_FIELD(hide)
  MOCHI_FIELD(dropPedestals)
  MOCHI_STRUCT_END()
};

struct SceneTable {
  std::string comment;
  std::vector<SceneSpec> scenes;
  std::vector<SceneLab> labs;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneTable)
  MOCHI_FIELD_NAME(comment, "_comment")
  MOCHI_FIELD(scenes)
  MOCHI_FIELD(labs)
  MOCHI_STRUCT_END()
};

/* @brief What a scene's prefab may hold: fixed actors of one link that only draws (no collider),
 * each placed in the room's frame and drawn with its render model at its scale. */
struct SceneJoint {
  std::string type;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneJoint)
  MOCHI_FIELD(type)
  MOCHI_STRUCT_END()
};

struct SceneLink {
  std::string name;
  int parentLink = -1;
  std::string colliderType;
  std::string renderModel;
  std::vector<double> renderModelScale;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneLink)
  MOCHI_FIELD(name)
  MOCHI_FIELD(parentLink)
  MOCHI_FIELD(colliderType)
  MOCHI_FIELD(renderModel)
  MOCHI_FIELD(renderModelScale)
  MOCHI_STRUCT_END()
};

struct SceneActor {
  std::string name;
  std::vector<double> translation;
  std::vector<double> rotation;
  std::vector<SceneJoint> joints;
  std::vector<SceneLink> links;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneActor)
  MOCHI_FIELD(name)
  MOCHI_FIELD(translation)
  MOCHI_FIELD(rotation)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(links)
  MOCHI_STRUCT_END()
};

struct SceneActors {
  std::vector<SceneActor> articulated;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneActors)
  MOCHI_FIELD(articulated)
  MOCHI_STRUCT_END()
};

struct ScenePrefab {
  std::string comment;
  SceneActors actors;

  MOCHI_STRUCT_BEGIN(superdex::replay::ScenePrefab)
  MOCHI_FIELD_NAME(comment, "_comment")
  MOCHI_FIELD(actors)
  MOCHI_STRUCT_END()
};

/* @brief A model of a scene, placed: its file (resolved against the table or the prefab), its
 * pose in the lab's world turned Z up, and its scale (unset: the model's own). */
struct SceneModel {
  std::string id;
  std::string file;
  mochi::TransformRT pose = mochi::TransformRT::Identity();
  std::optional<mochi::Real3> scale;
};

/* @brief Loads the scene table at @p path, or returns false with @p outError set. */
bool LoadSceneTable(std::string const& path, SceneTable& outTable, std::string& outError);

/* @brief Loads a scene's prefab at @p path, or returns false with @p outError set. */
bool LoadScenePrefab(std::string const& path, ScenePrefab& outPrefab, std::string& outError);

/* @brief Whether @p lab (a path as given, from anywhere) is the table's @p tableLab (a path under
 * assets/): the same path, or one ending in "/" + it. */
bool IsSceneLab(std::string const& lab, std::string const& tableLab);

/* @brief The table's entry for @p lab, or null. */
SceneLab const* FindSceneLab(SceneTable const& table, std::string const& lab);

/* @brief Places scene @p name's models, ids "render_scene.<name>/...": @p staging's props (null:
 * none) as given, then each of @p prefab's actors with the room's origin at @p origin. Files are
 * resolved against @p tableDir (props) and @p prefabDir (actors); @p readable says whether one can
 * be read. Returns false with @p outNote set if any prop or actor cannot be drawn, in which case
 * the scene is not drawn at all. */
bool PlaceSceneModels(
    std::string const& name,
    SceneLab const* staging,
    ScenePrefab const& prefab,
    std::string const& tableDir,
    std::string const& prefabDir,
    mochi::Real3 const& origin,
    std::function<bool(std::string const&)> const& readable,
    std::vector<SceneModel>& outModels,
    std::string& outNote);

} // namespace superdex::replay
