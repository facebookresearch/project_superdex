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

#include <superdex_replay/scene_table.h>

#include <filesystem>

namespace superdex::replay {

namespace {

namespace fs = std::filesystem;

// Loads @p path as a T, or returns false with @p error set.
template <typename T>
bool LoadJson(std::string const& path, T& out, std::string& error) {
  std::vector<SReflect::IssueReport> issues;
  if (!SReflect::LoadFromJsonFile(
          out, path.c_str(), SReflect::DeserializeFlags::Default, &issues) ||
      !issues.empty()) {
    error = "cannot read " + path + (issues.empty() ? "" : ": " + issues[0].ToString());
    return false;
  }
  return true;
}

mochi::TransformRT ToPose(std::vector<double> const& t, std::vector<double> const& q) {
  return mochi::TransformRT(
      mochi::Quaternion{
          static_cast<mochi::real>(q[0]),
          static_cast<mochi::real>(q[1]),
          static_cast<mochi::real>(q[2]),
          static_cast<mochi::real>(q[3])},
      mochi::Real3{
          static_cast<mochi::real>(t[0]),
          static_cast<mochi::real>(t[1]),
          static_cast<mochi::real>(t[2])});
}

} // namespace

bool LoadSceneTable(std::string const& path, SceneTable& outTable, std::string& outError) {
  return LoadJson(path, outTable, outError);
}

bool LoadScenePrefab(std::string const& path, ScenePrefab& outPrefab, std::string& outError) {
  return LoadJson(path, outPrefab, outError);
}

bool IsSceneLab(std::string const& lab, std::string const& tableLab) {
  std::string const path = fs::path(lab).lexically_normal().generic_string();
  return !tableLab.empty() &&
      (path == tableLab ||
       (path.size() > tableLab.size() && path.ends_with(tableLab) &&
        path[path.size() - tableLab.size() - 1] == '/'));
}

SceneLab const* FindSceneLab(SceneTable const& table, std::string const& lab) {
  for (SceneLab const& entry : table.labs) {
    if (!lab.empty() && IsSceneLab(lab, entry.lab)) {
      return &entry;
    }
  }
  return nullptr;
}

bool PlaceSceneModels(
    std::string const& name,
    SceneLab const* staging,
    ScenePrefab const& prefab,
    std::string const& tableDir,
    std::string const& prefabDir,
    mochi::Real3 const& origin,
    std::function<bool(std::string const&)> const& readable,
    std::vector<SceneModel>& outModels,
    std::string& outNote) {
  std::vector<SceneModel> models;
  for (size_t i = 0; staging != nullptr && i < staging->props.size(); ++i) {
    SceneProp const& prop = staging->props[i];
    std::string const model = (fs::path(tableDir) / prop.model).lexically_normal().generic_string();
    if (!readable(model) || prop.translation.size() != 3 || prop.rotation.size() != 4 ||
        !(prop.scale > 0.0)) {
      outNote = "scene " + name + ": prop " + prop.name + " cannot be drawn: scene not drawn";
      return false;
    }
    auto const s = static_cast<mochi::real>(prop.scale);
    models.push_back(
        {"render_scene." + name + "/prop/" + prop.name,
         model,
         ToPose(prop.translation, prop.rotation),
         mochi::Real3{s, s, s}});
  }
  for (SceneActor const& actor : prefab.actors.articulated) {
    bool const drawOnly = actor.links.size() == 1 && actor.joints.size() == 1 &&
        actor.joints[0].type == "Hard" && actor.links[0].colliderType == "None" &&
        actor.links[0].parentLink == -1 && !actor.links[0].renderModel.empty() &&
        actor.translation.size() == 3 && actor.rotation.size() == 4 &&
        (actor.links[0].renderModelScale.empty() || actor.links[0].renderModelScale.size() == 3);
    if (!drawOnly) {
      outNote = "scene " + name + ": " + actor.name +
          " is not a fixed actor of one link that only draws: scene not drawn";
      return false;
    }
    SceneLink const& link = actor.links[0];
    std::string const model =
        (fs::path(prefabDir) / link.renderModel).lexically_normal().generic_string();
    if (!readable(model)) {
      outNote = "scene " + name + ": cannot read " + model + ": scene not drawn";
      return false;
    }
    SceneModel placed{
        "render_scene." + name + "/" + actor.name,
        model,
        ToPose(
            {origin[0] + actor.translation[0],
             origin[1] + actor.translation[1],
             origin[2] + actor.translation[2]},
            actor.rotation),
        std::nullopt};
    if (!link.renderModelScale.empty()) {
      placed.scale = mochi::Real3{
          static_cast<mochi::real>(link.renderModelScale[0]),
          static_cast<mochi::real>(link.renderModelScale[1]),
          static_cast<mochi::real>(link.renderModelScale[2])};
    }
    models.push_back(std::move(placed));
  }
  outModels = std::move(models);
  return true;
}

} // namespace superdex::replay
