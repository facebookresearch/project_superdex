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

// TaskEnv::Impl: the feature graph: observation, critic and record features, measurements and
// cameras.
#include "feature_reading.h"
#include "task_env_impl.h"

namespace superdex::lab {

using robotics::Bot;
using robotics::BotLinkPrefab;
using robotics::BotSensorPrefab;
using robotics::CriteriaGroup;
using robotics::SceneSensorEntry;
using robotics::SensorCameraParams;
using robotics::SensorFormat;
using robotics::SensorHandle;
using robotics::SensorSample;
using robotics::StepTime;

namespace {

// Each control::Status's name in snake_case, by its value, for a joint_qp filter's
// `.filter.failed_solves_<status>`. It mirrors control::SnakeName and moves to it once both stacks
// land.
constexpr std::array<std::string_view, control::kJointQpStatusCount> kStatusSnakeNames{
    "ok",
    "invalid_config",
    "invalid_state",
    "invalid_goal",
    "model_failure",
    "planning_failed",
    "infeasible",
    "solver_failed",
    "limit_violation",
    "fault_latched"};
static_assert(!kStatusSnakeNames.back().empty(), "one name per control::Status");
// The suffix before a status's name in a joint_qp filter's failed-solve counts.
constexpr std::string_view kFailedSolvesSuffix = ".filter.failed_solves_";
// The task's record features (see LabConfig::record).
constexpr std::string_view kTaskOutcome = "task.outcome";

/// A free-root articulated object's anchor pose feature: "<object>.anchor".
constexpr std::string_view kTaskSuccessCriteria = "task.success.criteria";

constexpr std::string_view kTaskFailureCriteria = "task.failure.criteria";

// Prefixes a noise key for the draws of the feature's outliers.
constexpr std::string_view kOutlierKeyPrefix = "outliers/";

// Its first failed update's status and IK status, "<controller>.fault_status" and
// "<controller>.fault_ik_status" (see RobotControllers::FaultStatus).
constexpr std::array<std::string_view, 2> kFaultStatusSuffixes{".fault_status", ".fault_ik_status"};

// A spec-solver diff_ik arm's IK solves since the episode's start that its limits left no
// admissible jerk, each a stop and not a fault: "<controller>.ik_infeasible_solves"
// (DiffIkDiagnostics::infeasibleSolves; zero outside the jerk formulation; mjlab arms have none).
constexpr std::string_view kIkInfeasibleSuffix = ".ik_infeasible_solves";

// The shared IK's diagnostics (LabConfig::sharedIk): "shared_ik.<value>".
constexpr std::string_view kSharedIkPrefix = "shared_ik.";

// A registry robot's collision links as a link set: "collision_links.<link feature>".
constexpr std::string_view kCollisionLinks = "collision_links.";

// In a lab of several slots, "<slot>.collision_links." + this + "<other slot>.collision_links": the
// contact forces on a robot's collision links from another's.
constexpr std::string_view kContactForcePrefix = "contact_force.";

// The registry TCP feature beside a pose controller's tool (see AddToolFeatures).
constexpr std::string_view kRegistryTcp = "registry_tcp";

/* Whether the bot scene declares the sensor `handle` with graph inputs, as a camera behind a
   capture clock. */
bool HasInputs(BotScene const& botScene, SensorHandle handle, SensorBase const& sensor) {
  std::string_view const name = sensor.GetName();
  if (Bot const* const bot = sensor.GetOwningBot()) {
    char const* const linkName = bot->GetSensorLinkName(handle, ErrorAssert{});
    for (BotLinkPrefab const& link : bot->GetBotPrefab().links) {
      if (linkName == nullptr || link.name != linkName) {
        continue;
      }
      for (BotSensorPrefab const& entry : link.sensors) {
        if (std::string_view{entry.name.c_str(), entry.name.size()} == name) {
          return !entry.inputs.empty();
        }
      }
    }
    return false;
  }
  for (SceneSensorEntry const& entry : botScene.GetBotScenePrefab().sensors) {
    if (std::string_view{entry.name.c_str(), entry.name.size()} == name) {
      return !entry.inputs.empty();
    }
  }
  return false;
}

/* Adds pose `name`, which `pose` reads in `unit`'s base frame, unless the scene has the name. */
bool AddPoseOf(
    RobotUnit const& unit,
    std::string const& name,
    std::function<TransformRT()> pose,
    FeatureScene& featureScene) {
  bool const added = featureScene.poses.emplace(name, std::move(pose)).second;
  if (added) {
    featureScene.poseFrames[name] = {&unit, [u = &unit] { return u->WorldFromFrame(); }};
  }
  return added;
}

} // namespace

std::vector<std::vector<Actor const*>> RobotUnit::SkinBoneLinks(
    ArticulatedShapeInfo const& shape,
    Span<ActorHandle const> links,
    std::vector<std::pair<Actor const*, Actor const*>>& bones,
    std::size_t& leaves) const {
  bool const everyLink = bones.empty();
  std::size_t const count = std::min(links.size(), shape.parents.size());
  if (bones.empty()) {
    for (std::size_t l = 0; l < count; ++l) {
      int const parent = shape.parents[l];
      if (parent >= 0 && parent < static_cast<int>(l)) {
        bones.emplace_back(scene->GetActor(links[parent]), scene->GetActor(links[l]));
      }
    }
  }
  // Each link's weld group by its topmost link reached through Hard joints. Mochi's
  // ArticulatedShapeInfo puts a parent before its child (parents[l] < l) and link l's own joint
  // at jointTypes[l] (cycle joints come after the links'); a link that breaks either is left
  // unwelded.
  std::vector<std::size_t> group(count);
  for (std::size_t l = 0; l < count; ++l) {
    int const parent = shape.parents[l];
    bool const welded = parent >= 0 && parent < static_cast<int>(l) &&
        l < shape.jointTypes.size() && shape.jointTypes[l] == ArticulatedJointType::Hard;
    group[l] = welded ? group[parent] : l;
  }
  std::vector<std::vector<Actor const*>> boneLinks;
  for (auto const& bone : bones) {
    std::vector<Actor const*>& counted = boneLinks.emplace_back();
    for (std::size_t l = 0; l < count; ++l) {
      if (scene->GetActor(links[l]) != bone.first) {
        continue;
      }
      for (std::size_t m = 0; m < count; ++m) {
        if (group[m] == group[l]) {
          counted.push_back(scene->GetActor(links[m]));
        }
      }
    }
  }
  leaves = 0;
  if (everyLink) {
    std::vector<bool> hasChild(count);
    for (std::size_t l = 0; l < count; ++l) {
      int const parent = shape.parents[l];
      if (parent >= 0 && static_cast<std::size_t>(parent) < l) {
        hasChild[parent] = true;
      }
    }
    // A leaf not welded to its parent is a weld group of its own, credited by its own bone.
    for (std::size_t l = 0; l < count; ++l) {
      int const parent = shape.parents[l];
      if (!hasChild[l] && parent >= 0 && static_cast<std::size_t>(parent) < l && group[l] == l) {
        bones.emplace_back(scene->GetActor(links[parent]), scene->GetActor(links[l]));
        boneLinks.push_back({scene->GetActor(links[l])});
        ++leaves;
      }
    }
  }
  return boneLinks;
}

FeatureScene TaskEnv::Impl::Features() {
  FeatureScene featureScene;
  featureScene.taskRobot = TaskFrameUnit();
  for (RobotUnit const* unit : units) {
    AddToolFeatures(*unit, featureScene);
  }
  for (TaskObject const& object : objects) {
    featureScene.poses.erase(object.name); // a robot's tool of the same name
    AddPoseOf(
        *TaskFrameUnit(),
        object.name,
        [this, &object] { return ObjectFromBase(object); },
        featureScene);
    if (!ObjectBodies(object).empty()) {
      featureScene.kineticEnergies[object.name] = [this, &object] {
        std::vector<Actor const*> const bodies = ObjectBodies(object);
        return ReadKineticEnergy({bodies.data(), bodies.size()});
      };
    }
    Actor const* const first = object.actors.front();
    if ((first->GetType() == ActorType::Rigid || !object.links.empty()) && !first->IsStatic()) {
      featureScene.velocities[object.name] = [this, &object] {
        return TaskFrameUnit()->TwistFromBase(
            FrameActor(object), object.actorFromObject.GetTranslation());
      };
    }
    // Mochi-derived fixed-width object descriptors (zero hand-copied JSON; follow active pooled
    // candidate on every reset).
    int const oneHotWidth = static_cast<int>(std::max<std::size_t>(1, object.candidateCount));
    auto const addVector = [&featureScene, &object](
                               std::string const& suffix, FeatureReader reader) {
      reader.owner = object.name;
      featureScene.vectors.emplace(object.name + suffix, std::move(reader));
    };
    addVector(".bbox_extents", {3, [&object](mochi::Span<float> out) {
                                  out[0] = object.derivedBboxExtents[0];
                                  out[1] = object.derivedBboxExtents[1];
                                  out[2] = object.derivedBboxExtents[2];
                                }});
    for (int axis = 0; axis < 3; ++axis) {
      char const suffix[3] = {'x', 'y', 'z'};
      addVector(
          std::string{".bbox_"} + suffix[axis],
          {1, [&object, axis](mochi::Span<float> out) {
             out[0] = object.derivedBboxExtents[static_cast<std::size_t>(axis)];
           }});
    }
    addVector(
        ".bbox_max", {1, [&object](mochi::Span<float> out) {
                        auto const& e = object.derivedBboxExtents;
                        out[0] = (std::isfinite(e[0]) && std::isfinite(e[1]) && std::isfinite(e[2]))
                            ? std::max({e[0], e[1], e[2]})
                            : std::numeric_limits<float>::quiet_NaN();
                      }});
    addVector(".mass", {1, [&object](mochi::Span<float> out) { out[0] = object.derivedMass; }});
    auto const writeOneHot = [&object, oneHotWidth](mochi::Span<float> out) {
      std::fill(out.begin(), out.begin() + oneHotWidth, 0.0f);
      if (object.activeIndex < static_cast<std::size_t>(oneHotWidth)) {
        out[object.activeIndex] = 1.0f;
      }
    };
    addVector(".prefab_one_hot", {oneHotWidth, writeOneHot});
    addVector(
        ".descriptor",
        {oneHotWidth + 4, [&object, oneHotWidth, writeOneHot](mochi::Span<float> out) {
           writeOneHot(out);
           out[static_cast<std::size_t>(oneHotWidth)] = object.derivedBboxExtents[0];
           out[static_cast<std::size_t>(oneHotWidth) + 1] = object.derivedBboxExtents[1];
           out[static_cast<std::size_t>(oneHotWidth) + 2] = object.derivedBboxExtents[2];
           out[static_cast<std::size_t>(oneHotWidth) + 3] = object.derivedMass;
         }});
  }
  // The task root is the world.
  AddPoseOf(
      *TaskFrameUnit(),
      std::string{names::kTaskRoot},
      [this] { return TaskFrameUnit()->FromFrame(TransformRT{}); },
      featureScene);
  for (RobotUnit const* unit : units) {
    AddLinkFeatures(*unit, featureScene);
  }
  // A task object's contact features are its first actor's, an articulated object's its links',
  // and a pooled object's the union across all K candidates (inactive candidates have contacts
  // disabled, so only the active candidate reports live contacts).
  for (TaskObject const& object : objects) {
    Actor* const keyActor =
        !object.pool.empty() ? object.pool.front().actors.front() : object.actors.front();
    if (keyActor->GetType() == ActorType::Rigid || !object.links.empty() || !object.pool.empty()) {
      featureScene.objects.emplace_back(object.name, keyActor);
    }
    if (!object.pool.empty()) {
      std::vector<Actor*> poolContactActors;
      for (TaskObject::PooledCandidate const& cand : object.pool) {
        if (!cand.links.empty()) {
          poolContactActors.insert(poolContactActors.end(), cand.links.begin(), cand.links.end());
        } else if (!cand.actors.empty() && cand.actors.front()->GetType() == ActorType::Rigid) {
          poolContactActors.push_back(cand.actors.front());
        }
      }
      if (!poolContactActors.empty()) {
        featureScene.objectLinks.emplace(keyActor, std::move(poolContactActors));
      }
    } else if (!object.links.empty()) {
      featureScene.objectLinks.emplace(keyActor, object.links);
    }
  }
  for (HeldBot const& bot : held) {
    Actor* const heldRobot = bot.controllers->Robot();
    featureScene.heldLinks.emplace_back(bot.name + "/articulation", heldRobot);
    Error status;
    ArticulatedShapeInfo const shape = heldRobot->GetArticulatedShapeInfo(status);
    Span<ActorHandle const> const heldLinks = heldRobot->GetNestedLinkActors(status);
    for (std::size_t l = 0; status.IsOK() && l < heldLinks.size() && l < shape.linkNames.size();
         ++l) {
      featureScene.heldLinks.emplace_back(
          bot.name + "/" + std::string{std::string_view{shape.linkNames[l]}},
          scene->GetActor(heldLinks[l]));
    }
  }
  // A contact feature's actor: an articulated or pooled task object by name, else a scene
  // actor.
  featureScene.actor = [this](std::string_view name) -> Actor* {
    for (TaskObject const& object : objects) {
      if (object.name == name && (!object.links.empty() || !object.pool.empty())) {
        return !object.pool.empty() ? object.pool.front().actors.front() : object.actors.front();
      }
    }
    std::string unused;
    return FindActor(name, unused);
  };
  featureScene.solved = &solved;
  featureScene.action = &lastAction;
  featureScene.previousAction = &previousAction;
  featureScene.worldFromBase = [this] { return TaskFrameUnit()->WorldFromFrame(); };
  featureScene.progress = [this] { return static_cast<double>(result.steps) / maxSteps; };
  featureScene.steps = [this] { return result.steps; };
  featureScene.gravity = [this] {
    return TaskFrameUnit()->WorldFromFrame().TransformDirectionInverse(scene->GetGravity());
  };
  featureScene.drKeys = drKeys;
  featureScene.drWidths = drWidths;
  featureScene.drValues = [this](std::string_view key) -> Span<float const> {
    auto const found = drValues.find(key);
    return found != drValues.end() ? Span<float const>{found->second.data(), found->second.size()}
                                   : Span<float const>{};
  };
  for (RobotUnit const* unit : units) {
    AddJointGroups(*unit, featureScene);
  }
  rigidEntities.clear();
  for (auto const& [role, actor] : entityActors) {
    if (actor->GetType() == ActorType::Rigid) {
      rigidEntities.emplace_back(role, actor);
      if (!actor->IsStatic()) {
        featureScene.velocities.emplace(
            role, [this, a = actor] { return TaskFrameUnit()->TwistFromBase(a, Real3{}); });
      }
    }
    if (featureScene.jointGroups.contains(role) ||
        !AddPoseOf(
            *TaskFrameUnit(),
            role,
            [this, a = actor] { return TaskFrameUnit()->FromFrame(a->GetRootTransform()); },
            featureScene)) {
      entityClash = role;
    }
  }
  featureScene.atEpisodeStart = [this](std::function<TransformRT()> pose) {
    startPoses.push_back(
        std::make_unique<StartPose>(StartPose{.pose = std::move(pose), .value = {}}));
    return std::function<TransformRT()>{[start = startPoses.back().get()] { return start->value; }};
  };
  featureScene.entity = [this](std::string_view role) -> Actor const* {
    for (auto const& [name, actor] : entityActors) {
      if (name == role) {
        return actor;
      }
    }
    return nullptr;
  };
  return featureScene;
}

bool TaskEnv::Impl::BindEntities(std::string& error) {
  std::vector<std::string> roles;
  roles.reserve(config.entities.size());
  for (auto const& [role, name] : config.entities) {
    roles.push_back(role);
  }
  std::sort(roles.begin(), roles.end());
  for (std::string const& role : roles) {
    std::string problem;
    Actor* const actor = FindActor(config.entities.at(role), problem);
    if (role.empty() || actor == nullptr) {
      return Refuse(
          error, "entities: '" + role + "': " + (role.empty() ? "a role needs a name" : problem));
    }
    entityActors.emplace_back(role, actor);
  }
  return true;
}

void TaskEnv::Impl::AddToolFeatures(RobotUnit const& unit, FeatureScene& featureScene) {
  RobotUnit const* const u = &unit;
  for (std::size_t c = 0; c < u->inputs.size(); ++c) {
    RobotControllers::Controller const& controller = u->controllers->Controllers()[c];
    if (u->inputKinds[c] != kPose) {
      continue;
    }
    int const index = static_cast<int>(c);
    AddPoseOf(
        unit,
        u->prefix + names::FeatureOf(controller.name, names::kTcp),
        [u, index] { return u->BaseToFrame(u->ToolFromBase(index)); },
        featureScene);
    AddPoseOf(
        unit,
        u->prefix + names::FeatureOf(controller.name, names::kTcpTarget),
        [u, index] {
          return u->BaseToFrame(
              u->FromRootToBase(PoseFromInput({u->inputs[index].data(), u->inputs[index].size()})));
        },
        featureScene);
  }
  if (u->registryTcp) {
    int const arm = u->controllers->Find(kArmController);
    std::string const tcp = u->prefix + names::FeatureOf(kArmController, names::kTcp);
    std::string unused;
    if (Actor const* const link =
            arm >= 0 ? u->FindRobotLink(u->registryTcp->link, unused) : nullptr;
        link != nullptr && !featureScene.poses.contains(tcp)) {
      TransformRT const linkFromTcp{u->registryTcp->rotation, u->registryTcp->offset};
      AddPoseOf(
          unit,
          tcp,
          [u, link, linkFromTcp] { return u->FromFrame(link->GetRootTransform() * linkFromTcp); },
          featureScene);
    }
    // Where a pose controller's tool is `arm.tcp` (measured: the model's at the measured joints),
    // the registry's TCP on the simulated links as `arm.registry_tcp`.
    if (Actor const* const link =
            arm >= 0 ? u->FindRobotLink(u->registryTcp->link, unused) : nullptr;
        link != nullptr && featureScene.poses.contains(tcp) &&
        u->inputKinds[static_cast<std::size_t>(arm)] == kPose) {
      TransformRT const linkFromTcp{u->registryTcp->rotation, u->registryTcp->offset};
      AddPoseOf(
          unit,
          u->prefix + names::FeatureOf(kArmController, kRegistryTcp),
          [u, link, linkFromTcp] { return u->FromFrame(link->GetRootTransform() * linkFromTcp); },
          featureScene);
    }
    // The registry TCP's velocity on the simulated links, as `arm.tcp`'s and
    // `arm.registry_tcp`'s, also where `arm.tcp`'s pose is a model's.
    if (Actor const* const link =
            arm >= 0 ? u->FindRobotLink(u->registryTcp->link, unused) : nullptr;
        link != nullptr) {
      auto const twist = [u, link, point = u->registryTcp->offset] {
        return u->TwistFromBase(link, point);
      };
      featureScene.velocities.emplace(tcp, twist);
      std::string const registry = u->prefix + names::FeatureOf(kArmController, kRegistryTcp);
      if (featureScene.poses.contains(registry)) {
        featureScene.velocities.emplace(registry, twist);
      }
    }
  }
}

void TaskEnv::Impl::AddLinkFeatures(RobotUnit const& unit, FeatureScene& featureScene) const {
  RobotUnit const* const u = &unit;
  Error status;
  ArticulatedShapeInfo const shape = u->robot->GetArticulatedShapeInfo(status);
  Span<ActorHandle const> const links = u->robot->GetNestedLinkActors(status);
  for (std::size_t l = 0; status.IsOK() && l < links.size() && l < shape.linkNames.size(); ++l) {
    Actor* const link = scene->GetActor(links[l]);
    std::string const name = u->prefix + std::string{std::string_view{shape.linkNames[l]}};
    featureScene.links.emplace_back(name, link);
    featureScene.linkWorldFromBase.emplace(link, [u] { return u->WorldFromFrame(); });
    AddPoseOf(
        unit, name, [u, link] { return u->FromFrame(link->GetRootTransform()); }, featureScene);
    featureScene.velocities.emplace(name, [u, link] { return u->TwistFromBase(link, {}); });
  }
  // Skin features read the skin of the first robot that has one. A skin without a shape is only
  // drawn, so the links carry their own contacts.
  if (Bot const* const bot = botScene->GetBot(u->robotChoice.bot); status.IsOK() &&
      featureScene.skin == nullptr && bot != nullptr && bot->GetBotPrefab().skin &&
      !bot->GetBotPrefab().skin->shapeFile.empty()) {
    featureScene.skin = u->robot;
    featureScene.skinBones = u->FingerBones(shape, links);
    if (u->robotChoice.skinContactBones) {
      featureScene.skinBoneLinks =
          u->SkinBoneLinks(shape, links, featureScene.skinBones, featureScene.skinBoneLeaves);
    }
  }
}

void TaskEnv::Impl::AddConditioning(
    std::string const& group,
    ActionFilter const& filter,
    FeatureScene& featureScene) {
  using Part = Span<double const> IkConditioning::*;
  std::optional<IkConditioning> const now = filter.Conditioning();
  for (auto const& [suffix, part] :
       {std::pair<char const*, Part>{"sigma", &IkConditioning::sigma},
        {"null_speed", &IkConditioning::nullSpeed},
        {"self_motion", &IkConditioning::selfMotion},
        {"velocity", &IkConditioning::velocity},
        {"posture_offset", &IkConditioning::postureOffset},
        {"limit_margin", &IkConditioning::margin}}) {
    featureScene.vectors[group + ".ik." + suffix] = {
        static_cast<int>(((*now).*part).size()), [&filter, part](Span<float> out) {
          std::optional<IkConditioning> const values = filter.Conditioning();
          Span<double const> const v = (*values).*part;
          std::transform(
              v.begin(), v.end(), out.begin(), [](double x) { return static_cast<float>(x); });
        }};
  }
}

void TaskEnv::Impl::AddTcpReference(
    RobotUnit const& unit,
    std::string const& group,
    ActionFilter const& filter,
    FeatureScene& featureScene) {
  RobotUnit const* const u = &unit;
  ActionFilter const* const f = &filter;
  featureScene.vectors[group + ".filter.tcp_pose"] = {
      7, [u, f](Span<float> out) {
        std::optional<TcpReference> const reference = f->CartesianReference();
        std::array<real, 7> pose{};
        if (reference) {
          std::copy(reference->pose.begin(), reference->pose.end(), pose.begin());
        } else {
          pose[6] = 1;
        }
        TransformRT const inFrame =
            u->BaseToFrame(u->FromRootToBase(PoseFromInput({pose.data(), pose.size()})));
        WritePoseInput(inFrame, pose);
        std::copy(pose.begin(), pose.end(), out.begin());
      }};
  using Part = std::array<double, 6> TcpReference::*;
  for (auto const& [suffix, part] :
       {std::pair<char const*, Part>{".filter.tcp_twist", &TcpReference::twist},
        {".filter.tcp_acceleration", &TcpReference::acceleration}}) {
    featureScene.vectors[group + suffix] = {
        6, [u, f, part](Span<float> out) {
          std::optional<TcpReference> const reference = f->CartesianReference();
          TransformRT const frameFromRoot = u->BaseToFrame(u->FromRootToBase(TransformRT{}));
          for (int k = 0; k < 2; ++k) {
            Real3 v{0_r, 0_r, 0_r};
            for (int i = 0; reference && i < 3; ++i) {
              v[i] = static_cast<real>(((*reference).*part)[3 * k + i]);
            }
            Real3 const turned = frameFromRoot.TransformDirection(v);
            for (int i = 0; i < 3; ++i) {
              out[3 * k + i] = static_cast<float>(turned[i]);
            }
          }
        }};
  }
}

void TaskEnv::Impl::AddJointGroups(RobotUnit const& unit, FeatureScene& featureScene) {
  RobotUnit const* const u = &unit;
  std::vector<real> const initial = u->RobotPose();
  for (auto const& [name, dofs] : u->groups) {
    std::vector<real> const groupInitial = GroupJoints(initial, dofs);
    // Only a joint-position input holds its joints' targets.
    int const c = u->controllers->Find(name);
    std::string_view const kind = u->inputKinds[c];
    bool const joints = kind == kJointPositions || kind == kJointReference;
    featureScene.jointGroups[u->prefix + name] = {
        .actor = u->robot,
        .dofs = dofs,
        .targets = joints ? &u->inputs[c] : nullptr,
        .initial = groupInitial,
        .efforts = [u, c] { return u->controllers->NetEfforts(c); },
        .effortLimit = [u](int dof) { return u->controllers->EffortLimit(dof); },
        .effortClip = [u](int dof) { return u->controllers->EffortClip(dof); },
        .effortRating = [u](int dof) { return u->controllers->EffortRating(dof); }};
    // A joint arm behind diff_ik takes a pose input too, but its controller reads joints.
    if (kind == kPose && u->controllers->Controllers()[c].kind == kPose) {
      featureScene.jointGroups[u->prefix + name].poseError = [u, c] {
        std::vector<real> const& target = u->inputs[c];
        return u->controllers->PoseTrackingError(c, {target.data(), target.size()});
      };
    }
    ActionFilter const* const filter = u->actionManager.FilterOf(c);
    if (filter != nullptr) {
      featureScene.jointGroups[u->prefix + name].reference = [u, c] {
        return u->actionManager.FilteredReference(c);
      };
    }
    if (filter != nullptr && filter->Conditioning()) {
      AddConditioning(u->prefix + name, *filter, featureScene);
    }
    if (filter != nullptr && !filter->State().positions.empty()) {
      featureScene.jointGroups[u->prefix + name].filter = [filter] {
        ActionFilterState const state = filter->State();
        return std::array{state.positions, state.velocities, state.accelerations, state.stop};
      };
    }
    if (filter != nullptr && filter->CartesianReference()) {
      AddTcpReference(*u, u->prefix + name, *filter, featureScene);
    }
  }
  // The whole robot, by its bot name: every joint of it (mjlab's entity-wide joint features).
  std::string const whole = u->prefix + u->robotChoice.bot;
  if (!featureScene.jointGroups.contains(whole) && !featureScene.poses.contains(whole)) {
    std::vector<int> all(initial.size());
    std::iota(all.begin(), all.end(), 0);
    featureScene.jointGroups[whole] = {
        .actor = u->robot,
        .dofs = std::move(all),
        .targets = nullptr,
        .initial = initial,
        .efforts = {}};
  }
}

float* TaskEnv::Impl::Scaled(Span<float const> values, Feature const& feature, float* out) {
  for (std::size_t i = 0; i < values.size(); ++i) {
    float const v = std::clamp(values[i], feature.clipLow, feature.clipHigh);
    float const scaled =
        feature.scale.empty() ? v : v * feature.scale[feature.scale.size() == 1 ? 0 : i];
    *out++ = feature.tanh ? std::tanh(scaled) : scaled;
  }
  return out;
}

void TaskEnv::Impl::Write(std::vector<Feature> const& written, float* out) {
  for (Feature const& feature : written) {
    if (feature.output == nullptr) {
      continue;
    }
    Span<float const> const frames = feature.output->Latest().Floats();
    std::size_t const width = frames.size() / static_cast<std::size_t>(feature.history);
    for (int h = 0; h < feature.history; ++h) {
      out = Scaled(frames.subspan(static_cast<std::size_t>(h) * width, width), feature, out);
    }
  }
}

void TaskEnv::Impl::ReadRecords() {
  float* out = recordStage.data();
  for (Feature const& feature : record) {
    // A feature with no values reads nothing.
    if (feature.reader.width == 0) {
      continue;
    }
    Span<float> const values{out, static_cast<std::size_t>(feature.reader.width)};
    feature.reader.read(values);
    out = Scaled(values, feature, out);
  }
}

void TaskEnv::Impl::SampleObservations(Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::optional<StepTime> const now = botScene->GetSensorGraph()->LastStep();
  if (!now || now->step != step) {
    MOCHI_LOG_ERROR(
        "TaskEnv: the measurement graph is at physics step %s, the env at %lld",
        now ? std::to_string(now->step).c_str() : "none",
        static_cast<long long>(step));
    MOCHI_ERROR_SET(error, "the measurement graph is not at the current physics step");
    return;
  }
  std::optional<StepTime> const last = observationGraph.LastStep();
  observationGraph.Step(
      {.t = now->t, .dt = last ? now->t - last->t : 0.0, .step = now->step}, error);
}

void TaskEnv::Impl::StartMeasurements(Error& error) {
  botScene->CheckSensorGraph(error);
  MOCHI_ERROR_RETURN(error);
  botScene->GetSensorGraph()->SetEpisodeSeed(episodeSeed);
  botScene->ResetSensors(error);
  botScene->GetSensorGraph()->Step({.t = 0.0, .dt = 0.0, .step = 0}, error);
}

void TaskEnv::Impl::SnapshotRecord() {
  recordRow = recordStage;
}

FeatureReader TaskEnv::Impl::GlobalReader(std::string_view name, std::string& error) const {
  auto const found = std::find(globalNames.begin(), globalNames.end(), name);
  if (found == globalNames.end()) {
    error = "the lab declares no global '" + std::string{name} + "'";
    return {};
  }
  int const id = static_cast<int>(found - globalNames.begin());
  globalsRead[id] = true;
  return {1, [this, id](Span<float> out) { out[0] = globals[id]; }};
}

FeatureReader TaskEnv::Impl::TermStateReader(std::string_view name) const {
  if (!terms || !name.ends_with(kTermStateSuffix) ||
      !terms->Has(name.substr(0, name.size() - kTermStateSuffix.size()))) {
    return {};
  }
  Span<float const> const state =
      terms->State(name.substr(0, name.size() - kTermStateSuffix.size()));
  return {static_cast<int>(state.size()), [state](Span<float> out) {
            std::copy(state.begin(), state.end(), out.begin());
          }};
}

FeatureReader TaskEnv::Impl::ReaderOf(
    std::string_view name,
    FeatureOptions const& options,
    std::string& error) const {
  if (name.starts_with(kGlobalPrefix)) {
    return GlobalReader(name.substr(kGlobalPrefix.size()), error);
  }
  if (constexpr std::string_view kPeak = "peak:"; name.starts_with(kPeak)) {
    return PeakReader(name.substr(kPeak.size()), options, error);
  }
  if (constexpr std::string_view kAbove = "substeps_above:"; name.starts_with(kAbove)) {
    return SubstepsAboveReader(name, name.substr(kAbove.size()), options, error);
  }
  if (name == names::kStationAlpha && stationBounds[0]) {
    return {1, [this](Span<float> out) { out[0] = stationAlpha; }};
  }
  if (name == names::kBasePoseOffset && !mounts.empty()) {
    return {6, [this](Span<float> out) {
              std::copy(basePoseOffset.begin(), basePoseOffset.end(), out.begin());
            }};
  }
  if (constexpr std::string_view kSubsteps = "substeps:"; name.starts_with(kSubsteps)) {
    return SubstepsReader(name.substr(kSubsteps.size()), options, error);
  }
  if (constexpr std::string_view kJointWrench = ".joint_wrench"; name.ends_with(kJointWrench)) {
    return JointWrenchReader(
        name, name.substr(0, name.size() - kJointWrench.size()), options, error);
  }
  if (FeatureReader reader = TermStateReader(name)) {
    return reader;
  }
  int const slot = components->Values().Find(name);
  if (slot >= 0) {
    Outputs const* const outputs = &components->Values();
    return {static_cast<int>(outputs->Read(slot).size()), [outputs, slot](Span<float> out) {
              Span<float const> const values = outputs->Read(slot);
              std::copy(values.begin(), values.end(), out.begin());
            }};
  }
  std::string_view controller;
  if (RobotUnit const* const unit = UnitOf(name, controller);
      unit != nullptr && name.ends_with(".bound_targets")) {
    int const c = unit->controllers->Find(
        controller.substr(0, controller.size() - std::string_view{".bound_targets"}.size()));
    if (c >= 0 && unit->actionManager.HasShapedSlice(c)) {
      error = std::string{name} +
          ": the legacy action path (a slice with noiseStd, targetConstraints or a pose's ema) "
          "counts no bound targets";
      return {};
    }
  }
  if (FeatureReader reader = TaskReader(name)) {
    return reader;
  }
  std::string_view rest;
  if (RobotUnit const* const unit = UnitOf(name, rest)) {
    std::string problem;
    if (FeatureReader reader = RobotReader(*unit, name, rest, options, problem)) {
      return reader;
    }
    if (!problem.empty()) {
      error = problem;
      return {};
    }
  }
  for (auto const& entity : rigidEntities) {
    std::string_view const role = entity.first;
    if (name.size() > role.size() && name.starts_with(role) && name[role.size()] == '.') {
      FeatureScene entityScene = features;
      entityScene.objects.insert(
          entityScene.objects.end(), rigidEntities.begin(), rigidEntities.end());
      return MakeFeatureReader(name, entityScene, options, error);
    }
  }
  return MakeFeatureReader(name, features, options, error);
}

FeatureReader TaskEnv::Impl::PeakReader(
    std::string_view name,
    FeatureOptions const& options,
    std::string& error) const {
  FeatureReader reader = ReaderOf(name, options, error);
  if (!reader) {
    return {};
  }
  auto const width = static_cast<std::size_t>(reader.width);
  auto peak = std::make_unique<Peak>();
  std::string const owner = reader.owner;
  peak->reader = std::move(reader);
  peak->values.resize(width);
  peak->peak.resize(width);
  Peak const* const p = peak.get();
  int64_t const* const now = &step;
  peaks.push_back(std::move(peak));
  return {
      static_cast<int>(width),
      [p, now](Span<float> out) {
        if (p->step != *now) {
          p->reader.read(out);
          return;
        }
        std::copy(p->peak.begin(), p->peak.end(), out.begin());
      },
      owner};
}

float TaskEnv::Impl::SubstepHit(std::vector<float> const& values, float threshold) {
  float hit = 0.0f;
  for (float const value : values) {
    if (std::isnan(value)) {
      return value;
    }
    if (value > threshold) {
      hit = 1.0f;
    }
  }
  return hit;
}

FeatureReader TaskEnv::Impl::SubstepsAboveReader(
    std::string_view full,
    std::string_view rest,
    FeatureOptions const& options,
    std::string& error) const {
  std::size_t const colon = rest.find(':');
  float threshold = 0.0f;
  if (colon == std::string_view::npos || !ParseFloat(rest.substr(0, colon), threshold) ||
      !std::isfinite(threshold)) {
    error = "'" + std::string{full} +
        "': takes substeps_above:<threshold>:<feature>, a finite threshold";
    return {};
  }
  FeatureReader reader = ReaderOf(rest.substr(colon + 1), options, error);
  if (!reader) {
    return {};
  }
  auto counter = std::make_unique<Peak>();
  std::string const owner = reader.owner;
  counter->reader = std::move(reader);
  counter->values.resize(static_cast<std::size_t>(counter->reader.width));
  counter->peak.resize(1);
  counter->above = threshold;
  Peak const* const p = counter.get();
  int64_t const* const now = &step;
  peaks.push_back(std::move(counter));
  return {
      1,
      [p, now](Span<float> out) {
        if (p->step != *now) {
          std::vector<float> values(p->values.size());
          p->reader.read({values.data(), values.size()});
          out[0] = SubstepHit(values, *p->above);
          return;
        }
        out[0] = p->peak[0];
      },
      owner};
}

FeatureReader TaskEnv::Impl::SubstepsReader(
    std::string_view name,
    FeatureOptions const& options,
    std::string& error) const {
  FeatureReader reader = ReaderOf(name, options, error);
  if (!reader) {
    return {};
  }
  auto const width = static_cast<std::size_t>(reader.width);
  auto feature = std::make_unique<Substeps>();
  std::string const owner = reader.owner;
  feature->reader = std::move(reader);
  feature->values.resize(width * static_cast<std::size_t>(substeps));
  Substeps const* const f = feature.get();
  int64_t const* const now = &step;
  substepFeatures.push_back(std::move(feature));
  // The substeps the decision sampled, then the feature now for any it did not run (all of them
  // before an episode's first step or after a decision that ran no physics).
  return {
      static_cast<int>(f->values.size()),
      [f, now, width](Span<float> out) {
        std::size_t const sampled =
            f->step == *now ? static_cast<std::size_t>(f->count) * width : 0;
        std::copy_n(f->values.begin(), sampled, out.begin());
        for (std::size_t i = sampled; i < out.size(); i += width) {
          f->reader.read(out.subspan(i, width));
        }
      },
      owner};
}

FeatureReader TaskEnv::Impl::JointWrenchReader(
    std::string_view name,
    std::string_view link,
    FeatureOptions const& options,
    std::string& error) const {
  if (!options.record) {
    error = "'" + std::string{name} + "' is a record feature";
    return {};
  }
  for (RobotUnit const* unit : units) {
    Error status;
    ArticulatedShapeInfo const shape = unit->robot->GetArticulatedShapeInfo(status);
    for (std::size_t l = 0; status.IsOK() && l < shape.linkNames.size(); ++l) {
      if (unit->prefix + std::string{std::string_view{shape.linkNames[l]}} != link) {
        continue;
      }
      Actor* const robot = unit->robot;
      robot->RegisterQuery(QueryType::ArticulatedJointWrenches, status);
      if (!status.IsOK()) {
        error = "'" + std::string{name} + "': " + status.GetDescription();
        return {};
      }
      int const joint = static_cast<int>(l);
      return {6, [this, robot, joint](Span<float> out) {
                Error unsolved = SolveError(&solved);
                Real3 const force = robot->GetArticulatedJointForce(joint, unsolved);
                Real3 const torque = robot->GetArticulatedJointTorque(joint, unsolved);
                for (int i = 0; i < 3; ++i) {
                  out[i] = unsolved.IsOK() ? static_cast<float>(force[i]) : 0.0f;
                  out[3 + i] = unsolved.IsOK() ? static_cast<float>(torque[i]) : 0.0f;
                }
              }};
    }
  }
  error = "'" + std::string{name} + "' names no robot link";
  return {};
}

FeatureReader TaskEnv::Impl::RobotReader(
    RobotUnit const& unit,
    std::string_view name,
    std::string_view rest,
    FeatureOptions const& options,
    std::string& error) const {
  if (!unit.prefix.empty() && rest == names::kAction) {
    auto const* const action = &lastAction;
    auto const offset = static_cast<std::size_t>(unit.actionOffset);
    auto const width = static_cast<std::size_t>(unit.actionWidth);
    return {static_cast<int>(width), [action, offset, width](Span<float> out) {
              std::copy_n(
                  action->begin() + static_cast<std::ptrdiff_t>(offset), width, out.begin());
            }};
  }
  // A registry robot's collision links are the link set `collision_links`.
  if (rest.starts_with(kCollisionLinks) && !unit.collisionLinks.empty()) {
    std::string_view const feature = rest.substr(kCollisionLinks.size());
    for (RobotUnit const* other : units) {
      if (other != &unit &&
          feature == std::string{kContactForcePrefix} + other->prefix + "collision_links") {
        return CrossContactReader(unit, *other, name, options, error);
      }
    }
    return MakeFeatureReader(
        std::string{names::kLinksPrefix} +
            Alternatives(Prefixed(unit.prefix, unit.collisionLinks)) + "." + std::string{feature},
        features,
        options,
        error);
  }
  if (rest.starts_with("end_effector.groups.") || rest.starts_with("end_effector.fingers.")) {
    std::string_view const member = rest.substr(std::string_view{"end_effector."}.size());
    for (auto const& [set, links] : unit.linkSets) {
      if (member.size() > set.size() && member.starts_with(set) && member[set.size()] == '.') {
        return MakeFeatureReader(
            std::string{names::kLinksPrefix} + Alternatives(Prefixed(unit.prefix, links)) +
                std::string{member.substr(set.size())},
            features,
            options,
            error);
      }
    }
    error = "the robot has no link set for feature '" + std::string{name} + "'";
    return {};
  }
  return {};
}

std::vector<std::string> TaskEnv::Impl::Prefixed(
    std::string const& prefix,
    std::vector<std::string> const& names) {
  std::vector<std::string> out;
  out.reserve(names.size());
  for (std::string const& name : names) {
    out.push_back(prefix + name);
  }
  return out;
}

FeatureReader TaskEnv::Impl::CrossContactReader(
    RobotUnit const& unit,
    RobotUnit const& other,
    std::string_view name,
    FeatureOptions const& options,
    std::string& error) const {
  if (!options.record) {
    error = "'" + std::string{name} + "' is a record feature";
    return {};
  }
  std::vector<Actor*> links;
  links.reserve(unit.collisionLinks.size());
  std::vector<Actor const*> touching;
  touching.reserve(other.collisionLinks.size());
  for (std::string const& link : unit.collisionLinks) {
    links.push_back(unit.FindRobotLink(link, error));
  }
  for (std::string const& link : other.collisionLinks) {
    touching.push_back(other.FindRobotLink(link, error));
  }
  if (!error.empty()) {
    return {};
  }
  Error status;
  for (Actor* link : links) {
    link->RegisterQuery(QueryType::TotalContactForce, status);
  }
  if (!status.IsOK()) {
    error = "'" + std::string{name} + "': " + status.GetDescription();
    return {};
  }
  // Zero until a step since the scene's state was captured or restored has solved.
  return {static_cast<int>(links.size()), [this, links, touching](Span<float> out) {
            for (std::size_t i = 0; i < links.size(); ++i) {
              float sum = 0.0f;
              for (Actor const* actor : touching) {
                Error unsolved = SolveError(&solved);
                Real3 const force = links[i]->GetContactForceFromActorWorld(actor, unsolved);
                sum += unsolved.IsOK() ? static_cast<float>(Norm(force)) : 0.0f;
              }
              out[i] = sum;
            }
          }};
}

void TaskEnv::Impl::AddChain(
    std::string_view chain,
    FeatureSpec const& entry,
    FeatureReader reader,
    std::string_view noiseKey,
    Feature& feature,
    Error& error) {
  std::string const node = std::string{chain} + "/" + entry.name;
  featureSources.push_back(
      std::make_unique<SensorFunction>(
          SensorFunction::ValuesFormat(reader.width),
          [read = std::move(reader.read)](Span<float> out) -> std::optional<SensorSample> {
            read(out);
            return std::nullopt;
          },
          error));
  observationGraph.Add(node, featureSources.back().get(), error);
  SensorBase const* last = featureSources.back().get();
  std::string name = node;
  // Appends `sensor` to the chain: it reads the chain's last sensor and becomes it.
  auto const append = [&](SensorBase* sensor, std::string_view suffix) {
    DynamicArray<DynamicString> const upstream{DynamicString{name}};
    name = node + std::string{suffix};
    observationGraph.Add(name, sensor, MakeConstSpan(upstream), error);
    last = sensor;
  };
  std::string const key = std::string{noiseKey} + entry.name;
  if (entry.noise == FeatureSpec::Noise::Uniform) {
    uniformNoises.push_back(
        std::make_unique<SensorUniformNoise>(
            SensorUniformNoise::Params{
                .low = entry.noiseLow,
                .high = entry.noiseHigh,
                .random = {.processKey = DynamicString{key}}},
            error));
    append(uniformNoises.back().get(), "/noise");
  } else if (entry.noise == FeatureSpec::Noise::Gaussian) {
    gaussianNoises.push_back(
        std::make_unique<SensorGaussianNoise>(
            SensorGaussianNoise::Params{
                .std = {static_cast<real>(entry.noiseStd)},
                .random = {.processKey = DynamicString{key}}},
            error));
    append(gaussianNoises.back().get(), "/noise");
  }
  if (entry.noiseInjectProb > 0.0) {
    outlierInjections.push_back(
        std::make_unique<SensorOutlierInjection>(
            SensorOutlierInjection::Params{
                .probability = entry.noiseInjectProb,
                .range = entry.noiseInjectUniform,
                .rotation = entry.noiseInjectSo3,
                .random = {.processKey = DynamicString{std::string{kOutlierKeyPrefix} + key}}},
            error));
    append(outlierInjections.back().get(), "/outliers");
  }
  if (entry.history > 1) {
    featureWindows.push_back(
        std::make_unique<SensorTemporalWindow>(
            SensorTemporalWindow::Params{.historyLength = entry.history, .padWithFirst = true},
            error));
    append(featureWindows.back().get(), "/history");
  }
  observationGraph.SetOutputEnabled(name, true, error);
  feature.output = last;
}

bool TaskEnv::Impl::AddFeatures(
    std::vector<FeatureSpec> const& specs,
    bool isRecord,
    std::string_view chain,
    std::string_view noiseKey,
    std::vector<Feature>& written,
    lab::Features& group,
    std::string& error) {
  // One factor for every robot's joints, the first robot's.
  double const softLimitFactor = robotChoice.softLimitFactor;
  for (FeatureSpec const& entry : specs) {
    Feature feature{
        .history = entry.history,
        .scale = entry.scale,
        .clipLow = entry.clip ? static_cast<float>((*entry.clip)[0])
                              : -std::numeric_limits<float>::infinity(),
        .clipHigh = entry.clip ? static_cast<float>((*entry.clip)[1])
                               : std::numeric_limits<float>::infinity(),
        .tanh = entry.tanh};
    FeatureReader reader = ReaderOf(
        entry.feature,
        {.record = isRecord,
         .softLimitFactor = softLimitFactor,
         .measured = true,
         .keys = entry.keys,
         .normalizedClip = entry.normalizedClip,
         .normalizedHardLimits = entry.normalizedLimits == names::kHardLimits},
        error);
    if (!reader) {
      return Refuse(
          error,
          std::string{isRecord ? "record" : "observation"} + " feature '" + entry.feature +
              "': " + error);
    }
    int const width = reader.width;
    bool const isObjects = std::ranges::any_of(
        objects, [&reader](TaskObject const& object) { return object.name == reader.owner; });
    std::string const object = isObjects ? reader.owner : std::string{};
    if (entry.noiseInjectSo3 && width != 6) {
      return Refuse(error, "feature " + entry.name + " injects rotations but is not 6 wide");
    }
    Error status;
    // A feature with no values has no sensors and writes nothing.
    if (isRecord) {
      feature.reader = std::move(reader);
    } else if (width > 0) {
      AddChain(chain, entry, std::move(reader), noiseKey, feature, status);
    }
    if (!status.IsOK()) {
      return Refuse(error, "feature " + entry.name + ": " + status.GetDescription());
    }
    if (entry.scale.size() > 1 && static_cast<int>(entry.scale.size()) != width) {
      return Refuse(
          error, "feature " + entry.name + " has " + std::to_string(width) + " values to scale");
    }
    group.names.push_back(entry.name);
    group.widths.push_back(width * feature.history);
    group.signatures.resize(group.names.size() - 1);
    group.signatures.push_back(FeatureSignature(entry));
    group.readings.push_back(ReadingOf(entry, config, object, softLimitFactor));
    written.push_back(std::move(feature));
  }
  return true;
}

std::string TaskEnv::Impl::FeatureSignature(FeatureSpec const& entry) {
  std::string signature;
  if (entry.normalizedLimits != names::kSoftLimits) {
    signature = "normalizedLimits=" + entry.normalizedLimits;
  }
  if (!entry.normalizedClip) {
    signature += std::string{signature.empty() ? "" : ","} + "normalizedClip=false";
  }
  return signature;
}

FeatureReader TaskEnv::Impl::TaskReader(std::string_view name) const {
  std::string_view controller;
  if (RobotUnit const* const unit = UnitOf(name, controller);
      unit != nullptr && name.ends_with(kFaultSuffix)) {
    RobotControllers const* const controllers = unit->controllers.get();
    int const c = controllers->Find(controller.substr(0, controller.size() - kFaultSuffix.size()));
    if (c >= 0) {
      return {1, [controllers, c](mochi::Span<float> out) {
                out[0] = controllers->Faulted(c) ? 1.0f : 0.0f;
              }};
    }
  }
  for (std::size_t k = 0; k < kFaultStatusSuffixes.size(); ++k) {
    std::string_view const suffix = kFaultStatusSuffixes[k];
    if (RobotUnit const* const unit = UnitOf(name, controller);
        unit != nullptr && name.ends_with(suffix)) {
      RobotControllers const* const controllers = unit->controllers.get();
      int const c = controllers->Find(controller.substr(0, controller.size() - suffix.size()));
      if (c >= 0 && controllers->CanFault(c)) {
        return {1, [controllers, c, k](mochi::Span<float> out) {
                  out[0] = static_cast<float>(controllers->FaultStatus(c)[k]);
                }};
      }
    }
  }
  if (RobotUnit const* const unit = UnitOf(name, controller); unit != nullptr &&
      unit->diffIk != nullptr && name.ends_with(kIkInfeasibleSuffix) &&
      unit->controllers->Find(
          controller.substr(0, controller.size() - kIkInfeasibleSuffix.size())) == unit->ikArm) {
    control::IkReferenceGenerator const* const ik = unit->diffIk;
    return {1, [ik](mochi::Span<float> out) {
              out[0] = static_cast<float>(ik->Ik().Diagnostics().infeasibleSolves);
            }};
  }
  // The shared IK's last solve (robotics::JointSpaceIkDiagnostics): the smallest gap over its
  // collision pairs (m), its collision rows in use, 1 when a gap was under the safety distance,
  // and how many below-safety pairs were dropped by the active-pair cap.
  if (sharedIk != nullptr && name.starts_with(kSharedIkPrefix)) {
    std::string const value{name.substr(kSharedIkPrefix.size())};
    robotics::JointSpaceIkController const* const ik = &sharedIk->Controller();
    if (value == "min_collision_distance") {
      return {1, [ik](mochi::Span<float> out) {
                out[0] = static_cast<float>(ik->GetIkDiagnostics().minCollisionDistance);
              }};
    }
    if (value == "active_pairs") {
      return {1, [ik](mochi::Span<float> out) {
                out[0] = static_cast<float>(ik->GetIkDiagnostics().activePairs);
              }};
    }
    if (value == "margin_violated") {
      return {1, [ik](mochi::Span<float> out) {
                out[0] = ik->GetIkDiagnostics().collisionMarginViolated ? 1.0f : 0.0f;
              }};
    }
    if (value == "dropped_below_safety") {
      return {1, [ik](mochi::Span<float> out) {
                out[0] = static_cast<float>(ik->GetIkDiagnostics().droppedBelowSafety);
              }};
    }
  }
  // The robot driver's gravity, load and capacity fault (see RobotControllers::DriverGravity,
  // DriverLoad).
  if (RobotUnit const* const unit = UnitOf(name, controller); unit != nullptr &&
      (controller == "arm.driver_gravity" || controller == "arm.driver_load" ||
       controller == "arm.driver_fault")) {
    RobotControllers const* const controllers = unit->controllers.get();
    std::size_t const joints = controllers->DriverGravity().size();
    if (joints == 0) {
      return {};
    }
    if (controller == "arm.driver_gravity") {
      return {static_cast<int>(joints), [controllers](mochi::Span<float> out) {
                Span<float const> const gravity = controllers->DriverGravity();
                std::copy(gravity.begin(), gravity.end(), out.begin());
              }};
    }
    bool const fault = controller == "arm.driver_fault";
    return {fault ? 1 : static_cast<int>(joints), [controllers, fault](mochi::Span<float> out) {
              Span<float const> const load = controllers->DriverLoad();
              if (fault) {
                out[0] = load.back();
              } else {
                std::copy(load.begin(), load.end() - 1, out.begin());
              }
            }};
  }
  // One kind of an actuator's violation, as a termination reads it alone.
  constexpr std::array<std::string_view, 4> kViolationKinds{
      ".constraint_violation.position",
      ".constraint_violation.velocity",
      ".constraint_violation.effort",
      ".constraint_violation.fault"};
  for (std::size_t k = 0; k < kViolationKinds.size(); ++k) {
    std::string_view const suffix = kViolationKinds[k];
    RobotUnit const* const unit = UnitOf(name, controller);
    if (unit == nullptr || !name.ends_with(suffix)) {
      continue;
    }
    RobotControllers* const controllers = unit->controllers.get();
    int const t = controllers->TrackLimits(controller.substr(0, controller.size() - suffix.size()));
    if (t < 0) {
      return {};
    }
    return {
        1, [controllers, t, k](mochi::Span<float> out) { out[0] = controllers->Violation(t)[k]; }};
  }
  for (std::string_view const suffix :
       {".constraint_violation", ".constraint_margins", ".qp_limits"}) {
    RobotUnit const* const unit = UnitOf(name, controller);
    if (unit == nullptr || !name.ends_with(suffix)) {
      continue;
    }
    RobotControllers* const controllers = unit->controllers.get();
    std::string_view const part = controller.substr(0, controller.size() - suffix.size());
    bool const margins = suffix == ".constraint_margins";
    int const t =
        suffix == ".qp_limits" ? controllers->TrackQpLimits(part) : controllers->TrackLimits(part);
    if (t < 0) {
      return {};
    }
    Span<float const> const values = margins ? controllers->Margins(t) : controllers->Violation(t);
    return {static_cast<int>(values.size()), [controllers, t, margins](mochi::Span<float> out) {
              Span<float const> const values =
                  margins ? controllers->Margins(t) : controllers->Violation(t);
              std::copy(values.begin(), values.end(), out.begin());
            }};
  }
  // Whether a filter found no admissible reference since the reset (ActionFilter::Failed).
  if (RobotUnit const* const unit = UnitOf(name, controller);
      unit != nullptr && name.ends_with(".filter.fault")) {
    int const c = unit->controllers->Find(
        controller.substr(0, controller.size() - std::string_view{".filter.fault"}.size()));
    ActionFilter const* const filter = c >= 0 ? unit->actionManager.FilterOf(c) : nullptr;
    if (filter != nullptr) {
      return {1, [filter](mochi::Span<float> out) { out[0] = filter->Failed() ? 1.0f : 0.0f; }};
    }
  }
  // A filter's fallback solves since the reset (ActionFilter::Fallbacks), and the
  // share of the decision's solves that fell back or braked (ActionFilter::DecisionFallbacks; 0
  // before the decision's first solve); its brake steps since the reset, those in a row up to its
  // last solve, and its brake steps that predicted an overlap; its infeasible solves with
  // obstacleInfeasible "fault", by cause; its solves whose effort rows were dropped, and those
  // that faulted on them with effortInfeasible "fault"; and its solves that found a pair inside
  // the safety distance at the reset.
  struct FallbackFeature {
    std::string_view suffix;
    uint64_t ActionFilterFallbacks::* count;
    bool share = false;
  };
  for (FallbackFeature const feature :
       {FallbackFeature{".filter.unsafe_pairs", &ActionFilterFallbacks::unsafePairs},
        FallbackFeature{".filter.relaxed", &ActionFilterFallbacks::relaxed},
        FallbackFeature{
            ".filter.relaxation_fallbacks", &ActionFilterFallbacks::relaxationFallbacks},
        FallbackFeature{".filter.unsafe_pair_share", &ActionFilterFallbacks::unsafePairs, true},
        FallbackFeature{".filter.relaxed_share", &ActionFilterFallbacks::relaxed, true},
        FallbackFeature{".filter.brake_share", &ActionFilterFallbacks::brakes, true},
        FallbackFeature{".filter.brakes", &ActionFilterFallbacks::brakes},
        FallbackFeature{".filter.consecutive_brakes", &ActionFilterFallbacks::consecutiveBrakes},
        FallbackFeature{".filter.brake_overlaps", &ActionFilterFallbacks::brakeOverlaps},
        FallbackFeature{".filter.unsafe_pair_faults", &ActionFilterFallbacks::unsafePairFaults},
        FallbackFeature{".filter.conflict_faults", &ActionFilterFallbacks::conflictFaults},
        FallbackFeature{".filter.effort_dropped", &ActionFilterFallbacks::effortDropped},
        FallbackFeature{".filter.effort_faults", &ActionFilterFallbacks::effortFaults},
        FallbackFeature{
            ".filter.start_inside_safety", &ActionFilterFallbacks::startInsideSafety}}) {
    RobotUnit const* const unit = UnitOf(name, controller);
    if (unit == nullptr || !name.ends_with(feature.suffix)) {
      continue;
    }
    int const c =
        unit->controllers->Find(controller.substr(0, controller.size() - feature.suffix.size()));
    ActionFilter const* const filter = c >= 0 ? unit->actionManager.FilterOf(c) : nullptr;
    if (filter != nullptr) {
      return {1, [filter, count = feature.count, share = feature.share](mochi::Span<float> out) {
                if (!share) {
                  out[0] = static_cast<float>(filter->Fallbacks().*count);
                  return;
                }
                ActionFilterFallbacks const decision = filter->DecisionFallbacks();
                out[0] = decision.solves == 0 ? 0.0f
                                              : static_cast<float>(
                                                    static_cast<double>(decision.*count) /
                                                    static_cast<double>(decision.solves));
              }};
    }
  }
  // A joint_qp filter's failed solves since the reset with one status other than Ok
  // (ActionFilterFallbacks::failedSolves): `<controller>.filter.failed_solves_<status>`.
  if (RobotUnit const* const unit = UnitOf(name, controller); unit != nullptr) {
    std::size_t const at = controller.rfind(kFailedSolvesSuffix);
    // 0, Ok's, for none: Ok is no failure.
    std::size_t status = 0;
    if (at != std::string_view::npos) {
      auto const named =
          std::ranges::find(kStatusSnakeNames, controller.substr(at + kFailedSolvesSuffix.size()));
      if (named != kStatusSnakeNames.end()) {
        status = static_cast<std::size_t>(named - kStatusSnakeNames.begin());
      }
    }
    int const c = status > 0 ? unit->controllers->Find(controller.substr(0, at)) : -1;
    ActionFilter const* const filter = c >= 0 ? unit->actionManager.FilterOf(c) : nullptr;
    if (filter != nullptr) {
      return {1, [filter, status](mochi::Span<float> out) {
                out[0] = static_cast<float>(filter->Fallbacks().failedSolves[status]);
              }};
    }
  }
  // How many of a controller's targets the decision's actions moved onto a bound
  // (ActionManager::BoundTargets).
  if (RobotUnit const* const unit = UnitOf(name, controller);
      unit != nullptr && name.ends_with(".bound_targets")) {
    int const c = unit->controllers->Find(
        controller.substr(0, controller.size() - std::string_view{".bound_targets"}.size()));
    if (c >= 0) {
      ActionManager const* const actions = &unit->actionManager;
      return {1, [actions, c](mochi::Span<float> out) {
                out[0] = static_cast<float>(actions->BoundTargets(c));
              }};
    }
  }
  // A filtered reference's largest |jerk| per DOF over the decision (ActionManager::FilterJerk).
  if (RobotUnit const* const unit = UnitOf(name, controller);
      unit != nullptr && name.ends_with(".filter.jerk")) {
    int const c = unit->controllers->Find(
        controller.substr(0, controller.size() - std::string_view{".filter.jerk"}.size()));
    ActionManager const* const actions = &unit->actionManager;
    if (c >= 0 && actions->FilterOf(c) != nullptr) {
      return {
          static_cast<int>(actions->FilterJerk(c).size()), [actions, c](mochi::Span<float> out) {
            Span<double const> const jerk = actions->FilterJerk(c);
            std::transform(jerk.begin(), jerk.end(), out.begin(), [](double value) {
              return static_cast<float>(value);
            });
          }};
    }
  }
  // A filtered controller's joints' largest excess past their position limits over the decision
  // (ActionManager::FilterLimitExcess).
  if (RobotUnit const* const unit = UnitOf(name, controller);
      unit != nullptr && name.ends_with(".filter.limit_excess")) {
    int const c = unit->controllers->Find(
        controller.substr(0, controller.size() - std::string_view{".filter.limit_excess"}.size()));
    ActionManager const* const actions = &unit->actionManager;
    if (c >= 0 && actions->FilterOf(c) != nullptr) {
      return {
          static_cast<int>(actions->FilterLimitExcess(c).size()),
          [actions, c](mochi::Span<float> out) {
            Span<double const> const excess = actions->FilterLimitExcess(c);
            std::transform(excess.begin(), excess.end(), out.begin(), [](double value) {
              return static_cast<float>(value);
            });
          }};
    }
  }
  // A joint_qp filter's smallest collision-pair distance at the measured joints over the
  // decision (ActionManager::FilterMinDistance); binding the feature turns the measurement on.
  if (RobotUnit* const unit = UnitOf(name, controller);
      unit != nullptr && name.ends_with(".filter.min_distance")) {
    int const c = unit->controllers->Find(
        controller.substr(0, controller.size() - std::string_view{".filter.min_distance"}.size()));
    ActionManager* const actions = &unit->actionManager;
    if (c >= 0 && actions->TrackMinDistance(c)) {
      return {1, [actions, c](mochi::Span<float> out) {
                out[0] = static_cast<float>(actions->FilterMinDistance(c));
              }};
    }
  }
  // The same one solve period after each of the decision's solves
  // (ActionManager::FilterPredictedMinDistance); binding the feature turns the prediction on.
  if (RobotUnit* const unit = UnitOf(name, controller);
      unit != nullptr && name.ends_with(".filter.predicted_min_distance")) {
    int const c = unit->controllers->Find(controller.substr(
        0, controller.size() - std::string_view{".filter.predicted_min_distance"}.size()));
    ActionManager* const actions = &unit->actionManager;
    if (c >= 0 && actions->TrackPredictedMinDistance(c)) {
      return {1, [actions, c](mochi::Span<float> out) {
                out[0] = static_cast<float>(actions->FilterPredictedMinDistance(c));
              }};
    }
  }
  if (name == kTaskOutcome) {
    return {2, [this](mochi::Span<float> out) {
              TerminationOutcome const outcome = CriteriaOutcome();
              out[0] = outcome.successAuthored && outcome.success ? 1.0f : 0.0f;
              out[1] = outcome.failureAuthored && outcome.failure ? 1.0f : 0.0f;
            }};
  }
  CriteriaGroup const* group = nullptr;
  if (name == kTaskSuccessCriteria) {
    group = &task.terminationCriteria.success;
  } else if (name == kTaskFailureCriteria) {
    group = &task.terminationCriteria.failure;
  } else {
    return {};
  }
  return {static_cast<int>(group->criteria.size()), [this, group](mochi::Span<float> out) {
            TaskObjectPoseLookup const lookup = PoseLookup();
            for (std::size_t i = 0; i < group->criteria.size(); ++i) {
              out[i] = EvaluateTerminationCriterion(group->criteria[i], lookup) ? 1.0f : 0.0f;
            }
          }};
}

FeatureReader TaskEnv::Impl::Resolve(std::string_view name, bool isRecord, std::string& error)
    const {
  return ReaderOf(
      name, {.record = isRecord, .softLimitFactor = robotChoice.softLimitFactor}, error);
}

bool TaskEnv::Impl::BindJointGroups(std::string& error) {
  for (auto const& [name, group] : config.jointGroups) {
    auto const source = features.jointGroups.find(group);
    if (source == features.jointGroups.end() || config.jointGroups.contains(group)) {
      return Refuse(
          error,
          "jointGroups: '" + name + "' copies '" + group +
              "', which is no controller's or robot's joint group");
    }
    if (features.jointGroups.contains(name) || features.poses.contains(name)) {
      return Refuse(error, "jointGroups: '" + name + "' already names a joint group or a pose");
    }
    FeatureScene::JointGroup copy = source->second;
    features.jointGroups.emplace(name, std::move(copy));
  }
  return true;
}

bool TaskEnv::Impl::BindMeasurements(std::string& error) {
  for (auto const& [name, sensorName] : config.measurements) {
    auto const group = features.jointGroups.find(name);
    if (group == features.jointGroups.end()) {
      return Refuse(error, "measurements: the lab has no joint group '" + name + "'");
    }
    FeatureScene::JointGroup& g = group->second;
    auto const unit = std::find_if(
        units.begin(), units.end(), [&g](RobotUnit const* u) { return u->robot == g.actor; });
    if (unit == units.end() || botScene->GetBot((*unit)->robotChoice.bot) == nullptr) {
      return Refuse(error, "measurements: joint group '" + name + "' belongs to no bot");
    }
    std::string const& entry = (*unit)->robotChoice.bot;
    Bot const& bot = *botScene->GetBot(entry);
    Error status;
    SensorBase const* sensor = nullptr;
    for (SensorHandle const handle : bot.GetSensorHandles()) {
      SensorBase const* const own = bot.GetSensor(handle, status);
      if (own == nullptr || own->GetName() != sensorName) {
        continue;
      }
      if (sensor != nullptr) {
        return Refuse(
            error, "measurements: bot " + entry + " has two sensors named '" + sensorName + "'");
      }
      sensor = own;
    }
    if (sensor == nullptr) {
      return Refuse(error, "measurements: bot " + entry + " has no sensor '" + sensorName + "'");
    }
    SensorGraph const& graph = *botScene->GetSensorGraph();
    DynamicString output;
    for (std::string_view const node : graph.GetNodeNames()) {
      if (graph.Find(node) == sensor) {
        output = DynamicString{node};
      }
    }
    botScene->AddSensorOutputs({&output, 1}, status);
    if (!status.IsOK()) {
      return Refuse(error, "measurements: " + sensorName + ": " + status.GetDescription());
    }
    SensorFormat const& format = sensor->GetFormat();
    Span<DynamicString const> const labels = MeasuredJoints(format);
    if (format.shape.size() != 2 || format.shape[0] != 2 ||
        std::cmp_not_equal(format.shape[1], labels.size())) {
      return Refuse(
          error,
          "measurements: " + sensorName +
              " publishes no joint states: its samples must be {2, joints}, positions then "
              "velocities");
    }
    g.measurement = sensor;
    for (int const dof : g.dofs) {
      std::string const joint = JointOfDof(*g.actor, dof);
      auto const* const at =
          std::find_if(labels.begin(), labels.end(), [&joint](auto const& label) {
            return View(label) == joint;
          });
      if (at == labels.end()) {
        return Refuse(
            error,
            "measurements: " + sensorName + " measures no joint " + joint + " of group '" + name +
                "'");
      }
      g.measuredIndices.push_back(static_cast<int>(at - labels.begin()));
    }
  }
  return true;
}

void TaskEnv::Impl::BindCameras(Error& error) {
  if (!config.cameras) {
    return;
  }
  RoboticsContext const* const context = botScene->GetRoboticsContext();
  for (SensorHandle const handle : botScene->FindSensorsByType(SensorCamera::TypeName())) {
    auto const* const camera = static_cast<SensorCamera const*>(context->GetSensor(handle));
    if (HasInputs(*botScene, handle, *camera)) {
      botScene->GetSensorGraph()->SetOutputEnabled(handle, true, error);
      cameras.push_back(camera);
    }
  }
}

int TaskEnv::Impl::CameraId(std::string_view name, std::string& error) {
  for (SensorHandle const handle : botScene->FindSensorsByType(SensorCamera::TypeName())) {
    auto const* const camera =
        static_cast<SensorCamera const*>(botScene->GetRoboticsContext()->GetSensor(handle));
    if (camera->GetName() == name && HasInputs(*botScene, handle, *camera)) {
      Error status;
      botScene->GetSensorGraph()->SetOutputEnabled(handle, true, status);
      if (!status.IsOK()) {
        error = status.GetDescription();
        return -1;
      }
      boundCameras.push_back(camera);
      return static_cast<int>(boundCameras.size()) - 1;
    }
  }
  error = "the bot scene has no camera '" + std::string{name} + "' with a capture clock";
  return -1;
}

bool TaskEnv::Impl::ResolveImages(std::string& error) {
  RoboticsContext const* const context = botScene->GetRoboticsContext();
  std::map<std::string, SensorCamera const*, std::less<>> cameraByName;
  for (SensorHandle const handle : botScene->FindSensorsByType(SensorCamera::TypeName())) {
    auto const* const camera = static_cast<SensorCamera const*>(context->GetSensor(handle));
    cameraByName.emplace(std::string{camera->GetName()}, camera);
  }
  for (CameraImageSpec const& image : config.images) {
    auto const found = cameraByName.find(image.camera);
    if (found == cameraByName.end()) {
      return Refuse(error, "images: the bot scene has no camera '" + image.camera + "'");
    }
    SensorCameraParams const& params = found->second->GetParams();
    superdex::Error status;
    robotics::ImageTransformGeometry const geometry =
        robotics::ResolveImageTransform(image, params.width, params.height, status);
    if (!status.IsOK()) {
      return Refuse(error, "images: " + image.name + ": " + status.GetDescription());
    }
    spec.images.push_back(
        {.name = image.name,
         .camera = image.camera,
         .width = geometry.outputWidth,
         .height = geometry.outputHeight,
         .history = image.history});
  }
  return true;
}

bool TaskEnv::HasCameraClock(std::string_view name) const {
  BotScene const& bots = *_impl->botScene;
  RoboticsContext const* const context = bots.GetRoboticsContext();
  for (SensorHandle const handle : bots.FindSensorsByType(SensorCamera::TypeName())) {
    auto const* const camera = static_cast<SensorCamera const*>(context->GetSensor(handle));
    if (camera->GetName() == name) {
      return HasInputs(bots, handle, *camera);
    }
  }
  return false;
}

} // namespace superdex::lab
