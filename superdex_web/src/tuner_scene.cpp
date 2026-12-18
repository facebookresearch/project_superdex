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

#include "tuner_scene.h"
#include "scene_context.h"

#include <mochi_physics/utils/mochi_prefab.h>
#include <superdex_asset_tuner/tuner_runner.h>
#include <superdex_asset_tuner/tuner_session.h>
#include <superdex_asset_tuner/tuner_spec.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace superdex::web {

namespace {

using mochi::real;
using mochi::Real3;

// The drag, like Studio's Physics Drag, uses Mochi constraints, which the solver integrates
// implicitly, so it is stable at any time step: a spring of stiffness m (2π f)² and damping
// 2 m (2π f), whose pull saturates at m times a maximum acceleration, and one that holds the
// orientation the body had when grabbed. Unlike Studio's, the spring pulls the center of mass, not
// the grabbed point, so that light, thin bodies such as playing cards don't whirl around it.
constexpr real kDragResponseHz = 6_r;
constexpr real kDragMaxAcceleration = 100_r; // [m/s²], enough to pull a loaded card free
constexpr real kDragRotationResponseHz = 4_r;
constexpr real kDragMaxAngularAcceleration = 300_r; // [rad/s²]
// The hand chases the target at a bounded speed and stays within reach of the body, so that a fast
// pointer can't fling the body through thin parts or wind up the spring of a stuck one.
constexpr real kDragMaxHandSpeed = 2_r; // [m/s]
constexpr real kDragMaxStretch = 0.25_r; // [m]
// A soft actor is grabbed by up to this many nodes, within this fraction of its size of the grabbed
// node, so that one node doesn't pinch its mesh. A rod takes a point load fine.
constexpr int kSoftGrabMaxNodes = 32;
constexpr real kSoftGrabRadiusFraction = 0.15_r;

Real3 ClampNorm(Real3 const& v, real maxNorm) {
  real const norm = mochi::Norm(v);
  return norm > maxNorm ? v * (maxNorm / norm) : v;
}

// Render models of the prefab's actors, and of its nested prefabs', and its rods' radii, by full
// actor name.
void CollectRenderModels(
    mochi::prefab::ScenePrefab const& prefab,
    std::string const& prefabPath,
    std::string const& assetsRoot,
    std::string const& namePrefix,
    real scale,
    std::unordered_map<std::string, TunerBody>& outBodies,
    std::unordered_map<std::string, real>& outRodRadii) {
  auto const fullName = [&](std::string_view name) {
    return namePrefix.empty() ? std::string(name) : namePrefix + "/" + std::string(name);
  };
  auto const renderModel = [&](auto const& part, real partScale, TunerBody& body) {
    if (!part.renderModelFile.empty()) {
      body.renderModelFile =
          mochi::prefab::GetPrefabFullPath(part.renderModelFile.c_str(), assetsRoot, prefabPath)
              .c_str();
    }
    mochi::prefab::ModelPlacement const placement =
        mochi::prefab::GetRenderModelPlacement(part, partScale);
    body.actorFromRenderModel = placement.transform;
    body.renderModelScale = placement.scale;
  };
  auto const addActors = [&](auto const& actors) {
    for (auto const& actor : actors) {
      TunerBody body;
      body.name = fullName(actor.name.c_str());
      renderModel(actor, scale, body);
      outBodies[body.name] = body;
    }
  };
  addActors(prefab.actors.rigid);
  addActors(prefab.actors.soft);
  addActors(prefab.actors.rod);
  for (mochi::prefab::RodActorPrefab const& actor : prefab.actors.rod) {
    outRodRadii[fullName(actor.name.c_str())] =
        scale * mochi::Abs(actor.scale[0]) * actor.pointCloudCollider.radius;
  }
  // Links by "<actor>#<link>", and a soft-skinned actor's nested soft actors by "<actor>/<soft>",
  // their names in the scene.
  auto const addArticulated = [&](mochi::prefab::ArticulatedActorPrefab const& actor,
                                  mochi::Span<mochi::prefab::NestedSoftActorPrefab const> softs) {
    real const actorScale = scale * actor.scale;
    for (mochi::prefab::ArticulatedLinkPrefab const& link : actor.links) {
      TunerBody body;
      body.name = fullName(actor.name.c_str()) + "/" + link.name.c_str();
      renderModel(link, actorScale, body);
      outBodies[fullName(actor.name.c_str()) + "#" + link.name.c_str()] = body;
    }
    for (mochi::prefab::NestedSoftActorPrefab const& soft : softs) {
      TunerBody body;
      body.name = fullName(actor.name.c_str()) + "/" + soft.name.c_str();
      renderModel(soft, actorScale, body);
      outBodies[body.name] = body;
    }
  };
  for (mochi::prefab::ArticulatedActorPrefab const& actor : prefab.actors.articulated) {
    addArticulated(actor, {});
  }
  for (mochi::prefab::SoftSkinnedActorPrefab const& actor : prefab.actors.softSkinned) {
    addArticulated(actor.skeletonParams, mochi::MakeConstSpan(actor.softParams));
  }
  for (mochi::prefab::PrefabReference const& nested : prefab.prefabs) {
    if (nested.prefab == nullptr) {
      continue;
    }
    std::string const nestedPath =
        mochi::prefab::GetPrefabFullPath(nested.path.c_str(), assetsRoot, prefabPath).c_str();
    CollectRenderModels(
        *nested.prefab,
        nestedPath,
        assetsRoot,
        fullName(nested.name.c_str()),
        scale * nested.scale,
        outBodies,
        outRodRadii);
  }
}

// A bot scene's actors (its base scene's, its prefab instances' and its bots'), and their render
// models and their links', by name as CollectRenderModels gives them. A bot's links that are not
// rendered have none.
void CollectBotSceneActors(
    robotics::BotScene const& bots,
    mochi::Scene& scene,
    std::vector<mochi::Actor*>& outActors,
    std::unordered_map<std::string, TunerBody>& outBodies) {
  auto const renderModel = [&](mochi::ActorHandle part, TunerBody& body) {
    if (robotics::ActorRenderModel const* model = bots.FindRenderModel(part)) {
      body.renderModelFile = model->file.c_str();
      body.actorFromRenderModel = model->actorFromModel;
      body.renderModelScale = model->scale;
    }
  };
  auto const add = [&](mochi::ActorHandle handle) {
    mochi::Actor* actor = scene.GetActor(handle);
    // The viewer draws its own ground: a plane without a render model would be drawn as its
    // unbounded bounds.
    if (actor == nullptr ||
        (actor->GetColliderType() == mochi::ColliderType::Plane &&
         bots.FindRenderModel(handle) == nullptr)) {
      return;
    }
    outActors.push_back(actor);
    std::string const name = actor->GetName();
    if (actor->GetType() != mochi::ActorType::Articulated) {
      TunerBody body;
      body.name = name;
      renderModel(handle, body);
      outBodies[name] = body;
      return;
    }
    mochi::Error error;
    auto const linkNames = actor->GetArticulatedShapeInfo(error).linkNames;
    mochi::Span<mochi::ActorHandle const> const links = actor->GetNestedLinkActors(error);
    for (size_t link = 0; error.IsOK() && link < links.size() && link < linkNames.size(); ++link) {
      TunerBody body;
      body.name = name + "/" + linkNames[link].c_str();
      renderModel(links[link], body);
      outBodies[name + "#" + linkNames[link].c_str()] = body;
    }
  };
  for (mochi::ActorHandle const handle : bots.GetBaseSceneActorHandles()) {
    add(handle);
  }
  for (mochi::DynamicString const& instance : bots.GetPrefabInstanceNames()) {
    for (mochi::ActorHandle const handle : bots.GetPrefabInstanceActors(instance)) {
      add(handle);
    }
  }
  for (robotics::BotEntry const& entry : bots.GetBotScenePrefab().bots) {
    if (robotics::Bot const* bot = bots.GetBot(entry.name)) {
      add(bot->GetArticulatedActor()->GetHandle());
    }
  }
}

// The skins of a bot scene's bots, each posed by its links, with its actor's collision surface. The
// links whose collision a skin covers stop colliding in @p renderModels, as SuperDex Studio draws
// them.
void CollectBotSceneSkins(
    robotics::BotScene const& bots,
    std::unordered_map<std::string, TunerBody>& renderModels,
    std::vector<TunerSkin>& outSkins) {
  for (robotics::BotEntry const& entry : bots.GetBotScenePrefab().bots) {
    robotics::Bot const* bot = bots.GetBot(entry.name);
    mochi::Actor* actor = bot != nullptr ? bot->GetArticulatedActor() : nullptr;
    robotics::ActorSkinRenderModel const* model =
        actor != nullptr ? bots.FindSkinRenderModel(actor->GetHandle()) : nullptr;
    if (model == nullptr || model->file.empty()) {
      continue;
    }
    mochi::ErrorLog error;
    std::string const name = actor->GetName();
    auto const linkNames = actor->GetArticulatedShapeInfo(error).linkNames;
    mochi::Span<mochi::ActorHandle const> const links = actor->GetNestedLinkActors(error);
    auto const linkIndex = [&](mochi::ActorHandle handle) {
      auto const* it = std::find(links.begin(), links.end(), handle);
      return it == links.end() ? -1 : static_cast<int>(it - links.begin());
    };
    auto const linkBody = [&](int link) {
      return link >= 0 && link < static_cast<int>(linkNames.size())
          ? renderModels.find(name + "#" + linkNames[link].c_str())
          : renderModels.end();
    };
    mochi::DynamicArray<bool> const covered =
        robotics::ComputeSkinCoveredLinks(bot->GetBotPrefab(), linkNames);
    for (int link = 0; link < static_cast<int>(covered.size()); ++link) {
      if (auto const it = linkBody(link); covered[link] && it != renderModels.end()) {
        it->second.collides = false;
      }
    }
    TunerSkin skin;
    skin.name = name + "/skin";
    skin.actor = actor->GetHandle();
    skin.renderModelFile = model->file.c_str();
    skin.rootFromModel = model->rootFromModel;
    skin.renderModelScale = model->scale;
    for (mochi::ActorHandle const bone : model->boneLinks) {
      skin.boneLinks.push_back(linkIndex(bone));
    }
    skin.rootFromBoneRest.assign(model->rootFromBoneRest.begin(), model->rootFromBoneRest.end());
    mochi::MeshDataView const surface = actor->GetSurfaceMesh();
    if (!surface.IsEmpty()) {
      skin.triangles.assign(surface.connectivity.begin(), surface.connectivity.end());
      actor->RegisterQuery(mochi::QueryType::SurfaceNodePositions, error);
      actor->RegisterQuery(mochi::QueryType::SurfaceNodeNormals, error);
    }
    outSkins.push_back(std::move(skin));
  }
}

// A rod's centerline nodes in its frame: the rest nodes plus the pose's displacements.
std::vector<real> GetRodNodesLocal(mochi::Actor const& rod, mochi::Error& error) {
  mochi::MeshDataView const mesh = rod.GetMesh();
  int const numElements =
      mesh.connectivity.empty() ? std::max(0, mesh.GetNumNodes() - 1) : mesh.GetNumElements();
  std::vector<real> nodes(mesh.coordinates.size());
  std::vector<real> frameAxes(static_cast<size_t>(numElements) * 3);
  rod.GetRodPose(mochi::MakeSpan(nodes), mochi::MakeSpan(frameAxes), error);
  for (size_t i = 0; i < nodes.size(); ++i) {
    nodes[i] += mesh.coordinates[i];
  }
  return nodes;
}

// The mesh a deformable actor is drawn with, its triangles or segments, and the queries that report
// its nodes.
TunerDeformable
MakeDeformable(mochi::Actor& actor, std::string const& renderModelFile, real rodRadius) {
  TunerDeformable deformable;
  deformable.name = actor.GetName();
  deformable.actor = actor.GetHandle();
  deformable.isRod = actor.GetType() == mochi::ActorType::Rod;
  mochi::MeshDataView const visual = actor.GetVisualMesh();
  mochi::MeshDataView const contactSkin = actor.GetContactSkinMesh();
  // A soft actor's visual mesh deforms only with an embedding in its simulation mesh; Mochi embeds
  // a rod's visual mesh itself.
  if (!visual.IsEmpty() && (deformable.isRod || visual.skinning.has_value())) {
    deformable.surface = DeformableSurface::Visual;
  } else if (!contactSkin.IsEmpty()) {
    deformable.surface = DeformableSurface::ContactSkin;
  } else {
    deformable.surface =
        deformable.isRod ? DeformableSurface::Centerline : DeformableSurface::Surface;
  }
  // A query that fails to register leaves the actor drawn at rest: log why.
  mochi::ErrorLog error;
  if (!deformable.isRod) {
    // For picking and dragging it.
    actor.RegisterQuery(mochi::QueryType::NodePositions, error);
  }
  auto const registerQueries = [&](mochi::QueryType positions, mochi::QueryType normals) {
    actor.RegisterQuery(positions, error);
    actor.RegisterQuery(normals, error);
  };
  mochi::MeshDataView mesh;
  switch (deformable.surface) {
    case DeformableSurface::Visual:
      mesh = visual;
      registerQueries(mochi::QueryType::VisualNodePositions, mochi::QueryType::VisualNodeNormals);
      deformable.renderModelFile = renderModelFile;
      break;
    case DeformableSurface::ContactSkin:
      mesh = contactSkin;
      registerQueries(
          mochi::QueryType::ContactSkinNodePositions, mochi::QueryType::ContactSkinNodeNormals);
      break;
    case DeformableSurface::Surface:
      mesh = actor.GetSurfaceMesh();
      registerQueries(mochi::QueryType::SurfaceNodePositions, mochi::QueryType::SurfaceNodeNormals);
      break;
    case DeformableSurface::Centerline: {
      mesh = actor.GetMesh();
      if (mesh.connectivity.empty()) {
        for (int node = 0; node + 1 < mesh.GetNumNodes(); ++node) {
          deformable.indices.insert(deformable.indices.end(), {node, node + 1});
        }
      }
      break;
    }
  }
  deformable.indices.insert(
      deformable.indices.end(), mesh.connectivity.begin(), mesh.connectivity.end());
  deformable.radius = rodRadius;
  return deformable;
}

// The world positions of @p actor's nodes of @p surface after the last step, or of its rest mesh
// before the first, and their normals if they are reported.
void ReadDeformableNodes(
    mochi::Actor const& actor,
    DeformableSurface surface,
    std::vector<real>& outPositions,
    std::vector<real>& outNormals) {
  mochi::Error error;
  mochi::Error normalsError; // without normals, the positions still count
  mochi::Span<real const> positions;
  mochi::Span<real const> normals;
  std::vector<real> centerline;
  switch (surface) {
    case DeformableSurface::Visual:
      positions = actor.GetVisualMeshNodePositionsLocal(error);
      normals = actor.GetVisualMeshNodeNormalsLocal(normalsError);
      break;
    case DeformableSurface::ContactSkin:
      positions = actor.GetContactSkinMeshNodePositionsLocal(error);
      normals = actor.GetContactSkinMeshNodeNormalsLocal(normalsError);
      break;
    case DeformableSurface::Surface:
      positions = actor.GetSurfaceMeshNodePositionsLocal(error);
      normals = actor.GetSurfaceMeshNodeNormalsLocal(normalsError);
      break;
    case DeformableSurface::Centerline:
      centerline = GetRodNodesLocal(actor, error);
      positions = mochi::MakeConstSpan(centerline);
      break;
  }
  if (!normalsError.IsOK()) {
    normals = {};
  }
  // Before the first step the queries have reported nothing: the rest mesh, without normals.
  if (!error.IsOK() || positions.empty()) {
    error = {};
    switch (surface) {
      case DeformableSurface::Visual:
        positions = actor.GetVisualMesh().coordinates;
        break;
      case DeformableSurface::ContactSkin:
        positions = actor.GetContactSkinMesh().coordinates;
        break;
      case DeformableSurface::Surface:
        positions = actor.GetSurfaceMesh().coordinates;
        break;
      case DeformableSurface::Centerline:
        break;
    }
    normals = {};
  }
  mochi::TransformRT const worldFromLocal = actor.GetRootTransform();
  size_t const numNodes = error.IsOK() ? positions.size() / 3 : 0;
  bool const hasNormals = normals.size() == positions.size();
  outPositions.resize(numNodes * 3);
  outNormals.resize(hasNormals ? numNodes * 3 : 0);
  for (size_t node = 0; node < numNodes; ++node) {
    Real3 const p = worldFromLocal.TransformPoint(
        Real3{positions[3 * node], positions[3 * node + 1], positions[3 * node + 2]});
    std::copy(p.begin(), p.end(), outPositions.begin() + 3 * node);
    if (hasNormals) {
      Real3 const n = worldFromLocal.TransformDirection(
          Real3{normals[3 * node], normals[3 * node + 1], normals[3 * node + 2]});
      std::copy(n.begin(), n.end(), outNormals.begin() + 3 * node);
    }
  }
}

// A hand's skin, with its rest pose and collision surface, and the queries that report the surface.
TunerSkin MakeSkin(mochi::Actor& actor, HandSkin const& hand) {
  TunerSkin skin;
  skin.name = hand.name;
  skin.actor = hand.actor;
  skin.renderModelFile = hand.renderModelFile;
  skin.renderModelScale = hand.renderModelScale;
  skin.boneLinks = hand.boneLinks;
  mochi::ErrorLog error;
  mochi::Span<mochi::TransformRT const> const rest =
      actor.GetArticulatedShapeInfo(error).rootFromLinksAtRest;
  for (int const link : skin.boneLinks) {
    skin.rootFromBoneRest.push_back(
        link >= 0 && link < static_cast<int>(rest.size()) ? rest[link]
                                                          : mochi::TransformRT::Identity());
  }
  if (!skin.rootFromBoneRest.empty()) {
    skin.rootFromModel = skin.rootFromBoneRest.front() * hand.boneFromModel;
  }
  mochi::MeshDataView const surface = actor.GetSurfaceMesh();
  if (!surface.IsEmpty()) {
    skin.triangles.assign(surface.connectivity.begin(), surface.connectivity.end());
    actor.RegisterQuery(mochi::QueryType::SurfaceNodePositions, error);
    actor.RegisterQuery(mochi::QueryType::SurfaceNodeNormals, error);
  }
  return skin;
}

// The largest magnitude a load's script applies.
double GetScriptedMagnitude(tuner::LoadSpec const& load) {
  if (load.profile.kind != tuner::ProfileKind::Keyframes) {
    return std::abs(load.profile.offset) + std::abs(load.profile.magnitude);
  }
  double magnitude = 0.0;
  for (tuner::ProfileKey const& key : load.profile.keys) {
    magnitude = std::max(magnitude, static_cast<double>(std::abs(key.value)));
  }
  return magnitude;
}

// The prefab files Mochi loads.
bool IsPrefabPath(std::string_view path) {
  return path.ends_with(robotics::kPrefabExtension) || path.ends_with(".mochi_prefab") ||
      path.ends_with(".mochi_scene");
}

// Adds @p actors' bodies, their links included, and their soft and rod actors, with their render
// models by name (see CollectRenderModels and CollectBotSceneActors).
void AddActors(
    std::vector<mochi::Actor*> const& actors,
    std::unordered_map<std::string, TunerBody> const& renderModels,
    std::unordered_map<std::string, real> const& rodRadii,
    std::vector<TunerBody>& outBodies,
    std::vector<TunerDeformable>& outDeformables) {
  mochi::Error error;
  for (mochi::Actor* actor : actors) {
    std::string const name = actor->GetName();
    if (actor->GetType() == mochi::ActorType::Rigid) {
      auto const it = renderModels.find(name);
      TunerBody body = it != renderModels.end() ? it->second : TunerBody{};
      body.name = name;
      body.actor = actor->GetHandle();
      outBodies.push_back(body);
    } else if (actor->GetType() == mochi::ActorType::Articulated) {
      auto const linkNames = actor->GetArticulatedShapeInfo(error).linkNames;
      for (int link = 0; link < static_cast<int>(linkNames.size()); ++link) {
        auto const it = renderModels.find(name + "#" + linkNames[link].c_str());
        if (it != renderModels.end()) {
          TunerBody body = it->second;
          body.actor = actor->GetHandle();
          body.link = link;
          outBodies.push_back(body);
        }
      }
      for (mochi::ActorHandle const handle : actor->GetNestedSoftActors(error)) {
        mochi::Actor& soft = *actor->GetScene()->GetActor(handle);
        auto const model = renderModels.find(soft.GetName());
        outDeformables.push_back(MakeDeformable(
            soft,
            model != renderModels.end() ? model->second.renderModelFile : std::string(),
            TunerDeformable{}.radius));
      }
    } else if (
        actor->GetType() == mochi::ActorType::Soft || actor->GetType() == mochi::ActorType::Rod) {
      auto const model = renderModels.find(name);
      auto const radius = rodRadii.find(name);
      outDeformables.push_back(MakeDeformable(
          *actor,
          model != renderModels.end() ? model->second.renderModelFile : std::string(),
          radius != rodRadii.end() ? radius->second : TunerDeformable{}.radius));
    }
  }
}

} // namespace

int FindLoad(std::vector<TunerLoad> const& loads, std::string_view name, std::string& outError) {
  for (size_t i = 0; i < loads.size(); ++i) {
    if (loads[i].name == name) {
      return static_cast<int>(i);
    }
  }
  outError = "no load named '" + std::string(name) + "'";
  return -1;
}

int FindDrivableLoad(
    std::vector<TunerLoad> const& loads,
    std::string_view name,
    bool toPosition,
    std::string& outError) {
  int const index = FindLoad(loads, name, outError);
  if (index < 0) {
    return -1;
  }
  tuner::LoadType const type = loads[index].type;
  if (type == tuner::LoadType::ControllerInput) {
    outError = "'" + std::string(name) + "' drives a controller: it plays only as scripted";
    return -1;
  }
  if (toPosition && type != tuner::LoadType::PosePath) {
    outError = "'" + std::string(name) + "' is not a pose path: drive it with a magnitude";
    return -1;
  }
  if (!toPosition && type == tuner::LoadType::PosePath) {
    outError = "'" + std::string(name) + "' is a pose path: drive it to a position";
    return -1;
  }
  return index;
}

int PickBody(
    std::vector<bool> const& draggable,
    std::vector<mochi::Aabb> const& boundsLocal,
    std::vector<mochi::TransformRT> const& poses,
    Real3 const& origin,
    Real3 const& direction,
    real& outDistance,
    Real3& outLocalPoint) {
  int best = -1;
  real bestDistance = 0_r;
  for (int i = 0; i < static_cast<int>(poses.size()); ++i) {
    if (!draggable[i]) {
      continue;
    }
    // Slab test against the body's bounds, in its frame.
    mochi::Aabb const& bounds = boundsLocal[i];
    mochi::TransformRT const& pose = poses[i];
    Real3 const o = pose.TransformPointInverse(origin);
    Real3 const d = pose.TransformDirectionInverse(direction);
    real tNear = -1e30_r;
    real tFar = 1e30_r;
    bool hit = true;
    for (int axis = 0; axis < 3 && hit; ++axis) {
      real const lo = bounds.GetMin()[axis];
      real const hi = bounds.GetMax()[axis];
      if (std::abs(d[axis]) < 1e-9_r) {
        hit = o[axis] >= lo && o[axis] <= hi;
        continue;
      }
      real const t0 = (lo - o[axis]) / d[axis];
      real const t1 = (hi - o[axis]) / d[axis];
      tNear = std::max(tNear, std::min(t0, t1));
      tFar = std::min(tFar, std::max(t0, t1));
      hit = tNear <= tFar;
    }
    // Where the ray enters the bounds, or leaves them if it starts inside.
    real const distance = tNear >= 0_r ? tNear : tFar;
    if (hit && tFar > 0_r && (best < 0 || distance < bestDistance)) {
      best = i;
      bestDistance = distance;
    }
  }
  if (best >= 0) {
    outDistance = bestDistance;
    outLocalPoint = poses[best].TransformPointInverse(origin + bestDistance * direction);
  }
  return best;
}

TunerScene::TunerScene() = default;

std::unique_ptr<TunerScene>
TunerScene::Load(std::string const& path, TunerSceneOptions const& options, std::string& outError) {
  tuner::TunerSpec spec;
  // A prefab or SuperDex scene stands in for a tuner file beside it.
  std::string const beside = "./" + std::filesystem::path(path).filename().string();
  if (std::string_view(path).ends_with(tuner::kTunerFileExtension)) {
    if (!tuner::LoadTunerSpecFromFile(path, {}, spec, outError)) {
      return nullptr;
    }
  } else if (robotics::IsBotScenePath(path)) {
    // Without a tuner file's task, overrides would have nothing to apply to.
    if (!options.prefabOverrides.empty()) {
      outError = path + ": a SuperDex scene on its own takes no prefab overrides.";
      return nullptr;
    }
    spec.scene = beside.c_str();
  } else if (IsPrefabPath(path)) {
    spec.prefab = beside.c_str();
  } else {
    outError = path +
        ": not a tuner file (.superdex_tuner), prefab (.superdex_prefab, .mochi_prefab, "
        ".mochi_scene) or SuperDex scene (.superdex_scene).";
    return nullptr;
  }
  for (auto const& [overridePath, value] : options.prefabOverrides) {
    tuner::PrefabOverride prefabOverride;
    prefabOverride.path = overridePath.c_str();
    prefabOverride.value = value.c_str();
    spec.prefabOverrides.push_back(prefabOverride);
  }
  if (options.timeStep > 0.0) {
    spec.run.dt = options.timeStep;
  }

  std::unique_ptr<TunerScene> result(new TunerScene());
  result->_timeStep = spec.run.dt;
  result->_duration = spec.run.duration;
  result->_scriptedLoads = spec.loads;
  result->_loads = spec.loads;
  for (tuner::LoadSpec const& load : spec.loads) {
    result->_loadInfo.push_back(
        {load.name.c_str(), load.type, load.target.c_str(), GetScriptedMagnitude(load)});
  }
  result->_driven.resize(spec.loads.size());
  result->_context = GetSceneContext();
  result->_scene = result->_context->CreateScene(std::filesystem::path(path).stem().string());
  mochi::Scene& scene = *result->_scene;

  // The actors to draw, and their render models and their links' by name.
  std::vector<mochi::Actor*> actors;
  std::unordered_map<std::string, TunerBody> renderModels;
  std::unordered_map<std::string, real> rodRadii;
  mochi::Error error;
  if (spec.scene.empty()) {
    tuner::PrepareScene(scene);
    mochi::prefab::ScenePrefab prefab;
    if (!tuner::LoadTunerPrefab(spec, path, result->_context, prefab, outError)) {
      return nullptr;
    }
    mochi::prefab::AddToSceneResult const added = mochi::prefab::AddToScene(prefab, &scene, error);
    if (!error.IsOK()) {
      outError = std::string("Failed to add the prefab to the scene: ") + error.GetDescription();
      return nullptr;
    }
    tuner::AddGroundPlane(scene, spec.run, mochi::MakeConstSpan(added.actors));
    tuner::ApplyRunSpecOverrides(scene, spec.run);
    actors.assign(added.actors.begin(), added.actors.end());
    std::string const prefabPath = tuner::ResolvePrefabPath(spec, path).string();
    std::string const assetsRoot = tuner::ResolveAssetsRoot(spec, path, prefabPath).string();
    CollectRenderModels(prefab, prefabPath, assetsRoot, "", 1_r, renderModels, rodRadii);
  } else {
    // A bot scene, its robots and their controllers, built as superdex_asset_tuner builds them.
    result->_bots = std::make_unique<tuner::TunerBots>();
    std::optional<real> groundHeight;
    mochi::DynamicArray<mochi::Actor*> taskActors;
    if (!tuner::BuildTunerScene(
            spec,
            path,
            result->_context,
            scene,
            *result->_bots,
            groundHeight,
            taskActors,
            outError)) {
      return nullptr;
    }
    CollectBotSceneActors(*result->_bots->Get(), scene, actors, renderModels);
    CollectBotSceneSkins(*result->_bots->Get(), renderModels, result->_skins);
    result->_duration = tuner::GetRunDuration(spec, result->_bots->GetTaskTimeLimit());
  }

  // Probes are for the tuner's plots; the scene only needs the loads.
  spec.probes.clear();
  spec.stopConditions.clear();
  auto session = std::make_unique<tuner::TunerSession>();
  if (!session->Bind(
          scene, spec, outError, result->_bots != nullptr ? result->_bots->Get() : nullptr)) {
    return nullptr;
  }
  result->_session = std::move(session);
  result->_trackingErrors.resize(spec.loads.size());
  tuner::TunerSession* boundSession = result->_session.get();
  TunerScene* self = result.get();
  result->_preStep = scene.RegisterPreStepCallback(
      "superdex_web::Loads",
      [boundSession](mochi::StepInfo const& info) { boundSession->OnPreStep(info); });
  result->_postStep = scene.RegisterPostStepCallback(
      "superdex_web::Time", [boundSession, self](mochi::StepInfo const& info) {
        tuner::Sample sample;
        boundSession->OnPostStep(info, sample);
        for (size_t i = 0; i < sample.loads.size() && i < self->_trackingErrors.size(); ++i) {
          self->_trackingErrors[i] = sample.loads[i].trackingError;
        }
      });

  AddActors(actors, renderModels, rodRadii, result->_bodies, result->_deformables);

  if (!options.hands.empty()) {
    result->_hands =
        ProxyHands::Create(&scene, options.hands, HandMotion(options.handMotion), outError);
    if (result->_hands == nullptr) {
      return nullptr;
    }
    for (HandLink const& link : result->_hands->GetLinks()) {
      TunerBody body;
      body.name = link.name;
      body.actor = link.actor;
      body.link = link.link;
      body.renderModelFile = link.renderModelFile;
      body.actorFromRenderModel = link.linkFromRenderModel;
      body.renderModelScale = link.renderModelScale;
      body.collides = link.collides;
      result->_bodies.push_back(body);
    }
    for (HandSkin const& hand : result->_hands->GetSkins()) {
      result->_skins.push_back(MakeSkin(*scene.GetActor(hand.actor), hand));
    }
  }
  return result;
}

std::unique_ptr<TunerScene> TunerScene::Attach(
    robotics::BotScene const& bots,
    double timeStep,
    std::function<void(TunerScene&)> step) {
  std::unique_ptr<TunerScene> result(new TunerScene());
  result->_attached = true;
  result->_attachedStep = std::move(step);
  result->_scene = bots.GetScene();
  result->_timeStep = timeStep;
  std::vector<mochi::Actor*> actors;
  std::unordered_map<std::string, TunerBody> renderModels;
  CollectBotSceneActors(bots, *result->_scene, actors, renderModels);
  CollectBotSceneSkins(bots, renderModels, result->_skins);
  AddActors(actors, renderModels, {}, result->_bodies, result->_deformables);
  return result;
}

void TunerScene::RecordContacts(mochi::Error& error, bool selfContacts) {
  _selfContacts = selfContacts;
  if (!_contactQueries.empty()) {
    return;
  }
  std::vector<mochi::Actor*> actors(_scene->GetNumActors());
  _scene->GetActors(mochi::MakeSpan(actors), error);
  MOCHI_ERROR_RETURN(error);
  for (auto* actor : actors) {
    if (actor->GetType() == mochi::ActorType::Articulated) {
      for (auto const link : actor->GetNestedLinkActors(error)) {
        _bodyOf[link] = actor->GetHandle();
      }
      for (auto const skin : actor->GetNestedSoftActors(error)) {
        _bodyOf[skin] = actor->GetHandle();
      }
      MOCHI_ERROR_RETURN(error);
    }
    if (actor->IsQuerySupported(mochi::QueryType::ContactPoints)) {
      auto const query = actor->RegisterQuery(mochi::QueryType::ContactPoints, error);
      MOCHI_ERROR_RETURN(error);
      _contactQueries.emplace_back(actor->GetHandle(), query);
    }
  }
}

TunerScene::~TunerScene() {
  for (auto const& [handle, query] : _contactQueries) {
    if (auto* actor = _scene->GetActor(handle)) {
      actor->CancelQuery(query);
    }
  }
  if (_recordFrame.IsValid()) {
    _scene->CancelCallback(_recordFrame);
  }
  if (_attached) {
    ClearDrag();
  }
  _hands.reset();
  if (_session != nullptr) {
    _scene->CancelCallback(_preStep);
    _scene->CancelCallback(_postStep);
    _session->Unbind(*_scene);
  }
  // The bots and their controllers go while their scene is alive.
  _bots.reset();
  if (_scene != nullptr && !_attached) {
    _context->DestroyScene(_scene);
  }
}

void TunerScene::Step() {
  if (_hands != nullptr && _scriptEnabled) {
    _hands->Update(GetSimulationTime());
  }
  MoveDragHand();
  if (_attached) {
    _attachedTime += _timeStep;
    _attachedStep(*this);
  } else {
    _scene->Step(_timeStep);
  }
}

double TunerScene::GetTimeStep() const {
  return _timeStep;
}

bool TunerScene::SetTimeStep(double timeStep) {
  if (_attached) {
    return false;
  }
  _timeStep = timeStep;
  return true;
}

double TunerScene::GetSimulationTime() const {
  return _attached ? _attachedTime : _session->GetTime();
}

double TunerScene::GetDuration() const {
  return _hands != nullptr ? std::max(_duration, _hands->GetDuration()) : _duration;
}

std::vector<TunerBody> const& TunerScene::GetBodies() const {
  return _bodies;
}

mochi::TransformRT TunerScene::GetBodyPose(int body) const {
  mochi::Actor const* actor = _scene->GetActor(_bodies[body].actor);
  if (_bodies[body].link < 0) {
    return actor->GetRootTransform();
  }
  mochi::ErrorAssert error;
  std::vector<mochi::TransformRT> links(actor->GetArticulatedShapeInfo(error).linkNames.size());
  actor->GetArticulatedLinkTransforms(mochi::MakeSpan(links), error);
  return _bodies[body].link < static_cast<int>(links.size()) ? links[_bodies[body].link]
                                                             : actor->GetRootTransform();
}

void TunerScene::GetBodyPoses(std::vector<mochi::TransformRT>& outPoses) const {
  outPoses.resize(_bodies.size());
  std::vector<mochi::TransformRT> links;
  mochi::ActorHandle linksActor;
  for (size_t i = 0; i < _bodies.size(); ++i) {
    mochi::Actor const* actor = _scene->GetActor(_bodies[i].actor);
    if (_bodies[i].link < 0) {
      outPoses[i] = actor->GetRootTransform();
      continue;
    }
    if (!(linksActor == _bodies[i].actor)) {
      mochi::ErrorAssert error;
      links.resize(actor->GetArticulatedShapeInfo(error).linkNames.size());
      actor->GetArticulatedLinkTransforms(mochi::MakeSpan(links), error);
      linksActor = _bodies[i].actor;
    }
    outPoses[i] = _bodies[i].link < static_cast<int>(links.size()) ? links[_bodies[i].link]
                                                                   : actor->GetRootTransform();
  }
}

mochi::Aabb TunerScene::GetBodyBoundsLocal(int body) const {
  mochi::Error error;
  mochi::Actor const* actor =
      _bodies[body].link < 0 ? _scene->GetActor(_bodies[body].actor) : GetLinkActor(body);
  return actor != nullptr ? actor->GetAabbLocal(error) : mochi::Aabb{};
}

void TunerScene::GetBodyCollisionMesh(
    int body,
    std::vector<real>& outPositions,
    std::vector<int>& outTriangles) const {
  mochi::Actor const* actor =
      _bodies[body].link < 0 ? _scene->GetActor(_bodies[body].actor) : GetLinkActor(body);
  mochi::MeshDataView const mesh =
      actor != nullptr ? actor->GetSurfaceMesh() : mochi::MeshDataView{};
  outPositions.assign(mesh.coordinates.begin(), mesh.coordinates.end());
  outTriangles.assign(mesh.connectivity.begin(), mesh.connectivity.end());
}

mochi::Actor* TunerScene::GetLinkActor(int body) const {
  mochi::Error error;
  mochi::Span<mochi::ActorHandle const> const links =
      _scene->GetActor(_bodies[body].actor)->GetNestedLinkActors(error);
  int const link = _bodies[body].link;
  return error.IsOK() && link < static_cast<int>(links.size()) ? _scene->GetActor(links[link])
                                                               : nullptr;
}

mochi::TransformRT TunerScene::GetZUpFromWorld() const {
  Real3 const gravity = _scene->GetGravity();
  if (gravity[1] >= 0_r || -gravity[1] <= std::max(std::abs(gravity[0]), std::abs(gravity[2]))) {
    return mochi::TransformRT::Identity();
  }
  // +Y to +Z, as superdex_replay_export turns these scenes' recordings.
  real const half = std::sqrt(0.5_r);
  return mochi::TransformRT(mochi::Quaternion(half, 0_r, 0_r, half), Real3{0_r, 0_r, 0_r});
}

SceneDescription TunerScene::Describe() const {
  SceneDescription description;
  description.bodies = _bodies;
  for (int i = 0; i < static_cast<int>(_bodies.size()); ++i) {
    description.draggable.push_back(IsDraggable(i));
    description.boundsLocal.push_back(GetBodyBoundsLocal(i));
    TunerMesh& mesh = description.collisionMeshes.emplace_back();
    if (_bodies[i].collides) {
      GetBodyCollisionMesh(i, mesh.positions, mesh.triangles);
    }
  }
  description.room = _room;
  description.deformables = _deformables;
  description.skins = _skins;
  description.loads = _loadInfo;
  description.zUpFromWorld = GetZUpFromWorld();
  description.bounds = GetBounds();
  description.goalBody = _goalBody;
  description.followBody = _followBody;
  description.timeStep = _timeStep;
  description.stepAhead = _stepAhead;
  description.timeStepChanges = !_attached;
  description.duration = GetDuration();
  description.hasHands = HasHands();
  return description;
}

void TunerScene::SetFrameSink(std::function<void(SceneFrame&&)> sink) {
  _frameSink = std::move(sink);
  if (!_frameSink) {
    return;
  }
  if (!_recordFrame.IsValid()) {
    _recordFrame = _scene->RegisterPostStepCallback(
        "superdex_web::Frames", [this](mochi::StepInfo const& info) {
          _frameClock += info.timeStepSec;
          _contacts.clear();
          auto const bodyOf = [this](mochi::ActorHandle actor) {
            auto const it = _bodyOf.find(actor);
            return it == _bodyOf.end() ? actor : it->second;
          };
          for (auto const& entry : _contactQueries) {
            auto const* actor = _scene->GetActor(entry.first);
            if (actor == nullptr) {
              continue;
            }
            mochi::ErrorLog error;
            for (auto const& point : actor->GetContactPointsWorld(error)) {
              // Both sides can report this sample. Keep the sampling side only.
              if (point.actorA == entry.first &&
                  (_selfContacts || bodyOf(point.actorA) != bodyOf(point.actorB))) {
                _contacts.push_back(
                    {point.posA, point.force, point.pointVelocityA - point.pointVelocityB});
              }
            }
          }
          RecordFrame();
        });
  }
  if (!_attached) {
    _frameClock = GetSimulationTime();
  }
  RecordFrame();
}

void TunerScene::RecordSteps(double time, bool reset) {
  if (reset) {
    _contacts.clear();
  }
  _frameClock = time;
  RecordFrame();
}

void TunerScene::SetRecordSkinCollision(bool record) {
  _recordSkinCollision = record;
}

void TunerScene::RecordFrame() {
  if (!_frameSink) {
    return;
  }
  SceneFrame frame;
  frame.time = _frameClock;
  frame.sceneTime = _frameClock;
  GetBodyPoses(frame.bodies);
  frame.skinRoots.resize(_skins.size());
  frame.skinBones.resize(_skins.size());
  frame.skinNodes.resize(_skins.size());
  std::vector<real> normals;
  for (int i = 0; i < static_cast<int>(_skins.size()); ++i) {
    GetSkinPose(i, frame.skinRoots[i], frame.skinBones[i]);
    if (_recordSkinCollision && !_skins[i].triangles.empty()) {
      GetSkinCollisionNodes(i, frame.skinNodes[i], normals);
    }
  }
  frame.deformableNodes.resize(_deformables.size());
  frame.deformableNormals.resize(_deformables.size());
  for (int i = 0; i < static_cast<int>(_deformables.size()); ++i) {
    GetDeformableNodes(i, frame.deformableNodes[i], frame.deformableNormals[i]);
  }
  frame.hasGoal = GetGoal(frame.goal);
  frame.contacts = _contacts;
  GetTrackedHandBones(frame.trackedBones);
  frame.hasDrag = GetDrag(frame.dragAttachment, frame.dragHand);
  _frameSink(std::move(frame));
}

void TunerScene::SetGoal(std::function<bool(mochi::TransformRT&)> pose, int body) {
  _goal = std::move(pose);
  _goalBody = body;
}

bool TunerScene::GetGoal(mochi::TransformRT& outPose) const {
  return _goal && _goal(outPose);
}

int TunerScene::GetGoalBody() const {
  return _goalBody;
}

void TunerScene::SetRoom(std::vector<TunerRoomModel> models, std::vector<int> const& hiddenBodies) {
  _room = std::move(models);
  for (int const body : hiddenBodies) {
    if (body >= 0 && body < static_cast<int>(_bodies.size())) {
      _bodies[body].hidden = true;
    }
  }
}

std::vector<TunerRoomModel> const& TunerScene::GetRoom() const {
  return _room;
}

void TunerScene::SetFollowBody(int body) {
  _followBody = body;
}

void TunerScene::SetStepAhead(double time) {
  _stepAhead = time;
}

int TunerScene::GetFollowBody() const {
  return _followBody;
}

mochi::Aabb TunerScene::GetBounds() const {
  // Articulated actors have no bounds query: a link counts as a box this size around its origin.
  constexpr real kLinkHalfSize = 0.05_r; // [m]
  Real3 lo{1e30_r, 1e30_r, 1e30_r};
  Real3 hi{-1e30_r, -1e30_r, -1e30_r};
  std::vector<mochi::TransformRT> poses;
  GetBodyPoses(poses);
  for (size_t i = 0; i < _bodies.size(); ++i) {
    // A body that draws nothing, such as a lab table a room's prop replaces, is not framed.
    if (_bodies[i].hidden) {
      continue;
    }
    Real3 bodyLo = poses[i].GetTranslation() - Real3{kLinkHalfSize, kLinkHalfSize, kLinkHalfSize};
    Real3 bodyHi = poses[i].GetTranslation() + Real3{kLinkHalfSize, kLinkHalfSize, kLinkHalfSize};
    if (_bodies[i].link < 0) {
      mochi::Error error;
      mochi::Aabb const bounds = _scene->GetActor(_bodies[i].actor)->GetAabbWorld(error);
      bodyLo = bounds.GetMin();
      bodyHi = bounds.GetMax();
    }
    for (int axis = 0; axis < 3; ++axis) {
      lo[axis] = std::min(lo[axis], bodyLo[axis]);
      hi[axis] = std::max(hi[axis], bodyHi[axis]);
    }
  }
  // The goal's copy, as replays frame the lab's goal ghosts, so that the goal shows.
  if (mochi::TransformRT worldFromGoal; _goalBody >= 0 && GetGoal(worldFromGoal)) {
    mochi::Aabb const local = GetBodyBoundsLocal(_goalBody);
    for (int corner = 0; corner < 8; ++corner) {
      Real3 const point = worldFromGoal.TransformPoint(
          Real3{
              (corner & 1) != 0 ? local.GetMax()[0] : local.GetMin()[0],
              (corner & 2) != 0 ? local.GetMax()[1] : local.GetMin()[1],
              (corner & 4) != 0 ? local.GetMax()[2] : local.GetMin()[2]});
      for (int axis = 0; axis < 3; ++axis) {
        lo[axis] = std::min(lo[axis], point[axis]);
        hi[axis] = std::max(hi[axis], point[axis]);
      }
    }
  }
  for (int i = 0; i < static_cast<int>(_deformables.size()); ++i) {
    mochi::Aabb const bounds = GetDeformableBounds(i);
    for (int axis = 0; axis < 3; ++axis) {
      lo[axis] = std::min(lo[axis], bounds.GetMin()[axis]);
      hi[axis] = std::max(hi[axis], bounds.GetMax()[axis]);
    }
  }
  if (lo[0] > hi[0]) {
    return mochi::Aabb(Real3{-0.5_r, -0.5_r, 0_r}, Real3{0.5_r, 0.5_r, 0.5_r});
  }
  return mochi::Aabb(lo, hi);
}

bool TunerScene::IsDraggable(int body) const {
  if (_bodies[body].link < 0) {
    return !_scene->GetActor(_bodies[body].actor)->IsStatic();
  }
  // A link moves when a joint between it and the world is not a weld.
  mochi::Error error;
  mochi::ArticulatedShapeInfo const info =
      _scene->GetActor(_bodies[body].actor)->GetArticulatedShapeInfo(error);
  for (int link = _bodies[body].link; error.IsOK() && link >= 0; link = info.parents[link]) {
    if (info.jointTypes[link] != mochi::ArticulatedJointType::Hard) {
      return GetLinkActor(body) != nullptr;
    }
  }
  return false;
}

void TunerScene::GetSimulationNodes(int deformable, std::vector<Real3>& outNodes) const {
  mochi::Actor const& actor = *_scene->GetActor(_deformables[deformable].actor);
  mochi::Error error;
  std::vector<real> rodNodes;
  mochi::Span<real const> local;
  if (_deformables[deformable].isRod) {
    rodNodes = GetRodNodesLocal(actor, error);
    local = mochi::MakeConstSpan(rodNodes);
  } else {
    local = actor.GetNodePositionsLocal(error);
    // Before the first step the query has reported nothing: the rest mesh.
    if (!error.IsOK() || local.empty()) {
      local = actor.GetMesh().coordinates;
    }
  }
  mochi::TransformRT const worldFromLocal = actor.GetRootTransform();
  outNodes.resize(local.size() / 3);
  for (size_t i = 0; i < outNodes.size(); ++i) {
    outNodes[i] =
        worldFromLocal.TransformPoint(Real3{local[3 * i], local[3 * i + 1], local[3 * i + 2]});
  }
}

int TunerScene::FindNearestNode(int deformable, Real3 const& point) const {
  if (deformable < 0 || deformable >= static_cast<int>(_deformables.size())) {
    return -1;
  }
  std::vector<Real3> nodes;
  GetSimulationNodes(deformable, nodes);
  int best = -1;
  for (int node = 0; node < static_cast<int>(nodes.size()); ++node) {
    if (best < 0 || mochi::Norm(nodes[node] - point) < mochi::Norm(nodes[best] - point)) {
      best = node;
    }
  }
  return best;
}

void TunerScene::SetDrag(int body, Real3 const& localPoint, Real3 const& target) {
  if (body < 0 || body >= static_cast<int>(_bodies.size())) {
    ClearDrag();
    return;
  }
  if (_drag.body != body) {
    ClearDrag();
    StartDrag(body, localPoint);
  }
  _drag.target = target;
}

void TunerScene::SetDeformableDrag(int deformable, int node, Real3 const& target) {
  if (deformable < 0 || deformable >= static_cast<int>(_deformables.size())) {
    ClearDrag();
    return;
  }
  if (_drag.deformable != deformable || _drag.node != node) {
    ClearDrag();
    StartDeformableDrag(deformable, node);
  }
  _drag.target = target;
}

void TunerScene::StartDeformableDrag(int deformable, int node) {
  mochi::Actor const* actor = _scene->GetActor(_deformables[deformable].actor);
  std::vector<Real3> nodes;
  GetSimulationNodes(deformable, nodes);
  if (node < 0 || node >= static_cast<int>(nodes.size())) {
    return;
  }
  // The grabbed node, then the nearest others within the radius.
  std::vector<int> cluster = {node};
  if (!_deformables[deformable].isRod) {
    Real3 lo = nodes[0];
    Real3 hi = nodes[0];
    std::vector<std::pair<real, int>> byDistance;
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
      lo = mochi::Min(lo, nodes[i]);
      hi = mochi::Max(hi, nodes[i]);
      if (i != node) {
        byDistance.emplace_back(mochi::Norm(nodes[i] - nodes[node]), i);
      }
    }
    std::sort(byDistance.begin(), byDistance.end());
    real const radius = kSoftGrabRadiusFraction * mochi::Norm(hi - lo);
    for (auto const& [distance, i] : byDistance) {
      if (static_cast<int>(cluster.size()) >= kSoftGrabMaxNodes || distance > radius) {
        break;
      }
      cluster.push_back(i);
    }
  }
  // The actor's mass, split across the nodes, with the rigid drag's response.
  mochi::Error error;
  real const mass = actor->GetMass(error) / static_cast<real>(cluster.size());
  real const omega = 2_r * mochi::kPI * kDragResponseHz;
  Drag drag;
  drag.deformable = deformable;
  drag.node = node;
  drag.hand = nodes[node];
  for (int const i : cluster) {
    mochi::DeformableNodePositionConstraintParams params;
    params.actor = actor->GetHandle();
    params.nodeIndex = i;
    params.position = nodes[i];
    params.stiffness = mass * omega * omega;
    params.damping = 2_r * mass * omega;
    params.saturation = kDragMaxAcceleration / (omega * omega); // a distance [m]
    if (mochi::Constraint* constraint =
            _scene->CreateDeformableNodePositionConstraint(params, error)) {
      drag.nodes.push_back(constraint->GetHandle());
      drag.nodeOffsets.push_back(nodes[i] - nodes[node]);
    }
  }
  if (!drag.nodes.empty()) {
    _drag = drag;
  }
}

void TunerScene::StartLinkDrag(int body, Real3 const& localPoint) {
  mochi::Actor const* link = GetLinkActor(body);
  if (link == nullptr) {
    return;
  }
  // The whole articulation's mass, so that a light link moves the chain behind it.
  mochi::Error error;
  real mass = 0_r;
  for (mochi::ActorHandle const handle :
       _scene->GetActor(_bodies[body].actor)->GetNestedLinkActors(error)) {
    mass += _scene->GetActor(handle)->GetMass(error);
  }
  real const omega = 2_r * mochi::kPI * kDragResponseHz;
  Drag drag;
  drag.body = body;
  drag.localPoint = localPoint;
  drag.pivotLocal = localPoint;
  drag.hand = GetBodyPose(body).TransformPoint(localPoint);
  mochi::RigidPivotPositionConstraintParams position;
  position.actor = link->GetHandle();
  position.localPosition = localPoint;
  position.targetPosition = drag.hand;
  position.stiffness = mass * omega * omega;
  position.damping = 2_r * mass * omega;
  position.saturation = kDragMaxAcceleration / (omega * omega); // a distance [m]
  if (mochi::Constraint* constraint = _scene->CreateRigidPivotPositionConstraint(position, error)) {
    drag.position = constraint->GetHandle();
    _drag = drag;
  }
}

void TunerScene::StartDrag(int body, Real3 const& localPoint) {
  if (_bodies[body].link >= 0) {
    StartLinkDrag(body, localPoint);
    return;
  }
  mochi::Actor const* actor = _scene->GetActor(_bodies[body].actor);
  mochi::Error error;
  real const mass = actor->GetMass(error);
  mochi::Real6 const inertia = actor->GetRigidMomentOfInertiaLocal(error);
  // Real6 is [ixx, ixy, ixz, iyy, iyz, izz]: the mean of the diagonal.
  real const meanInertia = (inertia[0] + inertia[3] + inertia[5]) / 3_r;
  mochi::TransformRT const pose = actor->GetRootTransform();
  Drag drag;
  drag.body = body;
  drag.localPoint = localPoint;
  drag.pivotLocal = actor->GetRigidCenterOfMassLocal(error);
  drag.rotation = pose.GetRotation();
  drag.hand = pose.TransformPoint(localPoint);

  real const omega = 2_r * mochi::kPI * kDragResponseHz;
  mochi::RigidPivotPositionConstraintParams position;
  position.actor = actor->GetHandle();
  position.localPosition = drag.pivotLocal;
  position.targetPosition = pose.TransformPoint(drag.pivotLocal);
  position.stiffness = mass * omega * omega;
  position.damping = 2_r * mass * omega;
  position.saturation = kDragMaxAcceleration / (omega * omega); // a distance [m]
  mochi::Constraint* positionConstraint =
      _scene->CreateRigidPivotPositionConstraint(position, error);

  real const omegaRotation = 2_r * mochi::kPI * kDragRotationResponseHz;
  mochi::RigidPivotRotationConstraintParams orientation;
  orientation.actor = actor->GetHandle();
  orientation.targetRotation = drag.rotation.ToRotationVector();
  orientation.stiffness = meanInertia * omegaRotation * omegaRotation;
  orientation.damping = 2_r * meanInertia * omegaRotation;
  orientation.saturation = kDragMaxAngularAcceleration / (omegaRotation * omegaRotation); // [rad]
  mochi::Constraint* orientationConstraint = positionConstraint != nullptr
      ? _scene->CreateRigidPivotRotationConstraint(orientation, error)
      : nullptr;
  if (orientationConstraint == nullptr) {
    if (positionConstraint != nullptr) {
      _scene->DestroyConstraint(positionConstraint);
    }
    return;
  }
  drag.position = positionConstraint->GetHandle();
  drag.orientation = orientationConstraint->GetHandle();
  _drag = drag;
}

void TunerScene::MoveDragHand() {
  if (_drag.body < 0 && _drag.deformable < 0) {
    return;
  }
  auto const step = static_cast<real>(_timeStep);
  Real3 const attachment = GetDragAttachment();
  _drag.hand += ClampNorm(_drag.target - _drag.hand, kDragMaxHandSpeed * step);
  _drag.hand = attachment + ClampNorm(_drag.hand - attachment, kDragMaxStretch);
  mochi::Error error;
  if (_drag.deformable >= 0) {
    // The grabbed nodes move together.
    for (size_t i = 0; i < _drag.nodes.size(); ++i) {
      _scene->GetConstraint(_drag.nodes[i])
          ->SetTargetPosition(_drag.hand + _drag.nodeOffsets[i], error);
    }
  } else if (_bodies[_drag.body].link >= 0) {
    _scene->GetConstraint(_drag.position)->SetTargetPosition(_drag.hand, error);
  } else {
    // With the orientation held, the center of mass goes where it puts the grabbed point at the
    // hand.
    _scene->GetConstraint(_drag.position)
        ->SetTargetPosition(
            _drag.hand - _drag.rotation * (_drag.localPoint - _drag.pivotLocal), error);
  }
}

Real3 TunerScene::GetDragAttachment() const {
  if (_drag.deformable >= 0) {
    std::vector<Real3> nodes;
    GetSimulationNodes(_drag.deformable, nodes);
    return _drag.node < static_cast<int>(nodes.size()) ? nodes[_drag.node] : _drag.hand;
  }
  return GetBodyPose(_drag.body).TransformPoint(_drag.localPoint);
}

void TunerScene::ClearDrag() {
  if (_drag.body >= 0) {
    _scene->DestroyConstraint(_drag.position);
    if (_bodies[_drag.body].link < 0) {
      _scene->DestroyConstraint(_drag.orientation);
    }
  }
  for (mochi::ConstraintHandle const node : _drag.nodes) {
    _scene->DestroyConstraint(node);
  }
  _drag = {};
}

bool TunerScene::GetDrag(Real3& outAttachment, Real3& outHand) const {
  if (_drag.body < 0 && _drag.deformable < 0) {
    return false;
  }
  outAttachment = GetDragAttachment();
  outHand = _drag.hand;
  return true;
}

bool TunerScene::HasHands() const {
  return _hands != nullptr;
}

void TunerScene::GetTrackedHandBones(std::vector<std::pair<Real3, Real3>>& outBones) const {
  outBones.clear();
  if (_hands != nullptr) {
    _hands->GetTrackedBones(outBones);
  }
}

mochi::Span<tuner::LoadSpec const> TunerScene::GetLoads() const {
  return mochi::MakeConstSpan(_scriptedLoads);
}

mochi::real TunerScene::GetLoadTrackingError(int load) const {
  return _trackingErrors[load];
}

bool TunerScene::DriveLoad(std::string_view name, mochi::real magnitude, std::string& outError) {
  int const index = FindDrivableLoad(_loadInfo, name, /*toPosition=*/false, outError);
  if (index < 0) {
    return false;
  }
  tuner::LoadSpec& load = _loads[index];
  load.enabled = true;
  load.profile = {};
  load.profile.magnitude = magnitude;
  _driven[index] = true;
  return _session->UpdateLoads(mochi::MakeConstSpan(_loads), outError);
}

bool TunerScene::DriveLoadTo(
    std::string_view name,
    mochi::Real3 const& position,
    std::string& outError) {
  int const index = FindDrivableLoad(_loadInfo, name, /*toPosition=*/true, outError);
  if (index < 0) {
    return false;
  }
  tuner::LoadSpec& load = _loads[index];
  tuner::PoseWaypoint waypoint;
  waypoint.position = position;
  waypoint.interpolation = tuner::Interpolation::Step;
  waypoint.drive = tuner::PathDriveMode::PositionOnly;
  load.enabled = true;
  load.waypoints.clear();
  load.waypoints.push_back(waypoint);
  _driven[index] = true;
  return _session->UpdateLoads(mochi::MakeConstSpan(_loads), outError);
}

bool TunerScene::ReleaseLoad(std::string_view name, std::string& outError) {
  int const index = FindLoad(_loadInfo, name, outError);
  if (index < 0) {
    return false;
  }
  _loads[index] = ScriptedLoad(index);
  _driven[index] = false;
  return _session->UpdateLoads(mochi::MakeConstSpan(_loads), outError);
}

bool TunerScene::SetScriptEnabled(bool enabled, std::string& outError) {
  _scriptEnabled = enabled;
  for (int i = 0; i < static_cast<int>(_loads.size()); ++i) {
    if (!_driven[i]) {
      _loads[i] = ScriptedLoad(i);
    }
  }
  // An attached scene has no loads.
  return _session == nullptr || _session->UpdateLoads(mochi::MakeConstSpan(_loads), outError);
}

bool TunerScene::IsScriptEnabled() const {
  return _scriptEnabled;
}

tuner::LoadSpec TunerScene::ScriptedLoad(int index) const {
  tuner::LoadSpec load = _scriptedLoads[index];
  load.enabled = load.enabled && _scriptEnabled;
  return load;
}

std::vector<TunerDeformable> const& TunerScene::GetDeformables() const {
  return _deformables;
}

mochi::Aabb TunerScene::GetDeformableBounds(int deformable) const {
  mochi::Error error;
  return _scene->GetActor(_deformables[deformable].actor)->GetAabbWorld(error);
}

void TunerScene::GetDeformableNodes(
    int deformable,
    std::vector<real>& outPositions,
    std::vector<real>& outNormals) const {
  TunerDeformable const& info = _deformables[deformable];
  ReadDeformableNodes(*_scene->GetActor(info.actor), info.surface, outPositions, outNormals);
}

std::vector<TunerSkin> const& TunerScene::GetSkins() const {
  return _skins;
}

void TunerScene::GetSkinPose(
    int skin,
    mochi::TransformRT& outWorldFromRoot,
    std::vector<mochi::TransformRT>& outRootFromBones) const {
  TunerSkin const& info = _skins[skin];
  mochi::Actor const& actor = *_scene->GetActor(info.actor);
  mochi::ErrorAssert error;
  std::vector<mochi::TransformRT> links(actor.GetArticulatedShapeInfo(error).linkNames.size());
  actor.GetArticulatedLinkTransforms(mochi::MakeSpan(links), error);
  outWorldFromRoot = actor.GetRootTransform();
  mochi::TransformRT const rootFromWorld = mochi::Invert(outWorldFromRoot);
  outRootFromBones.resize(info.boneLinks.size());
  for (size_t b = 0; b < info.boneLinks.size(); ++b) {
    int const link = info.boneLinks[b];
    outRootFromBones[b] = link >= 0 && link < static_cast<int>(links.size())
        ? rootFromWorld * links[link]
        : info.rootFromBoneRest[b];
  }
}

void TunerScene::GetSkinCollisionNodes(
    int skin,
    std::vector<real>& outPositions,
    std::vector<real>& outNormals) const {
  ReadDeformableNodes(
      *_scene->GetActor(_skins[skin].actor), DeformableSurface::Surface, outPositions, outNormals);
}

} // namespace superdex::web
