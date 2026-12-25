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

// TaskEnv::Impl: the ComponentHost a component calls.
#include "task_env_impl.h"

#include <algorithm>

namespace superdex::lab {

using robotics::DREpisodeEntry;
using robotics::ResolvedSpawn;

void TaskEnv::Impl::RejectNonFinite(std::string what) {
  if (rejectedEffect.empty()) {
    rejectedEffect = std::move(what);
  }
}

int TaskEnv::Impl::ObjectId(std::string_view name, std::string& error) {
  for (std::size_t i = 0; i < objects.size(); ++i) {
    if (objects[i].name == name) {
      return static_cast<int>(i);
    }
  }
  error = "the task has no object '" + std::string{name} + "'";
  return -1;
}

bool TaskEnv::Impl::HasPoseClass(int object, std::string_view name, std::string& error) const {
  Error status;
  (void)SamplePoseClass(object, name, 0, status);
  if (!status.IsOK()) {
    error = "cannot place " + objects[object].name + " from pose class '" + std::string{name} + "'";
  }
  return status.IsOK();
}

FeatureReader TaskEnv::Impl::LiveFeature(std::string_view feature, std::string& error) const {
  return Resolve(feature, /*isRecord*/ false, error);
}

FeatureReader TaskEnv::Impl::SenseFeature(std::string_view feature, std::string& error) const {
  return Resolve(feature, /*isRecord*/ true, error);
}

std::function<Span<float const>()> TaskEnv::Impl::ComponentOutput(std::string name) const {
  return [this, name = std::move(name), slot = -1]() mutable {
    Outputs const& outputs = components->Values();
    if (slot < 0) {
      slot = outputs.Find(name);
    }
    return slot < 0 ? Span<float const>{} : outputs.Read(slot);
  };
}

bool TaskEnv::Impl::AddPose(int slot, std::string_view inFrameOf, bool isUnit) {
  Outputs const* const outputs = &components->Values();
  features.poses[outputs->Name(slot)] = [outputs, slot, isUnit] {
    Span<float const> const v = outputs->Read(slot);
    auto const r = [&v](int i) { return static_cast<real>(v[i]); };
    Quaternion const q{r(3), r(4), r(5), r(6)};
    return TransformRT(isUnit ? q : Normalize(q), Real3{r(0), r(1), r(2)});
  };
  auto& frames = features.poseFrames;
  bool const taskFrame = inFrameOf.empty() || units.size() == 1; // One robot has one base.
  auto const own = frames.find(taskFrame ? names::kTaskRoot : inFrameOf);
  std::string_view part;
  if (own != frames.end()) {
    frames[outputs->Name(slot)] = own->second;
  } else if (RobotUnit const* const unit = UnitOf(inFrameOf, part)) { // Such as its tip links.
    frames[outputs->Name(slot)] = {unit, [unit] { return unit->WorldFromFrame(); }};
  } else {
    return false;
  }
  return true;
}

double TaskEnv::Impl::ControlDt() const {
  return physicsDt * substeps;
}

std::string TaskEnv::Impl::LabDirectory() const {
  return lab::LabDirectory(config);
}

int64_t TaskEnv::Impl::CurrentEpisode() const {
  return result.episode;
}

uint64_t TaskEnv::Impl::CurrentEpisodeSeed() const {
  return episodeSeed;
}

void TaskEnv::Impl::Place(
    int object,
    TransformRT const& fromBase,
    PlaceOptions const& options,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  TaskObject& o = objects[object];
  if (options.velocity) {
    MOCHI_ERROR_IF(
        std::ranges::any_of(
            o.actors, [](Actor const* a) { return a->GetType() != ActorType::Rigid; }),
        error,
        "Place: velocity needs an object of rigid actors");
    MOCHI_ERROR_RETURN(error);
  }
  if (options.staticAtRest) {
    for (Actor const* const actor : o.actors) {
      if (actor->IsStatic() && actor->GetType() == ActorType::Articulated) {
        MOCHI_LOG_ERROR(
            "TaskEnv: Place: staticAtRest cannot stop static articulated actor %s of task object %s",
            actor->GetName(),
            o.name.c_str());
        MOCHI_ERROR_SET(error, "Place: staticAtRest cannot stop a static articulated actor");
        return;
      }
    }
  }
  TransformRT const worldFromObject = TaskFrameUnit()->WorldFromFrame() * fromBase;
  TransformRT const worldFromSpawn = SpawnAt(o, worldFromObject);
  for (std::size_t a = 0; a < o.actors.size(); ++a) {
    o.actors[a]->SetRootTransform(worldFromSpawn * o.spawnFromActor[a], error);
    if (o.actors[a]->IsStatic() && o.actors[a]->GetType() != ActorType::Articulated) {
      // Without a velocity of its own, a moved static actor sweeps there during the next step.
      if (options.staticAtRest) {
        o.actors[a]->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
      }
      continue;
    }
    if (o.actors[a]->GetType() == ActorType::Articulated) {
      std::vector<real> const rest(static_cast<std::size_t>(o.actors[a]->GetNumDofs()), 0_r);
      o.actors[a]->SetArticulatedJointVelocities(Span<real const>{rest.data(), rest.size()}, error);
    } else if (options.velocity) {
      // Mochi takes the velocity of the center of mass, in world axes.
      TransformRT const pose = o.actors[a]->GetRootTransform();
      Real3 const com = o.actors[a]->GetRigidCenterOfMassLocal(error);
      Real3 const lever =
          pose.GetTranslation() - worldFromObject.GetTranslation() + pose.TransformDirection(com);
      Real3 const angular =
          TaskFrameUnit()->WorldFromFrame().TransformDirection(options.velocity->angular);
      o.actors[a]->SetVelocity(
          TaskFrameUnit()->WorldFromFrame().TransformDirection(options.velocity->linear) +
              mochi::Cross(angular, lever),
          angular,
          error);
    } else {
      o.actors[a]->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
    }
    // A free-root articulated object sits at its root: its joints, the free root's included,
    // at zero and at rest.
    if (o.actors[a]->GetType() == ActorType::Articulated && !o.actors[a]->IsStatic()) {
      std::vector<real> const zeros(static_cast<std::size_t>(o.actors[a]->GetNumDofs()), 0_r);
      o.actors[a]->SetArticulatedPoseFromJoints({zeros.data(), zeros.size()}, error);
      o.actors[a]->SetArticulatedJointVelocities({zeros.data(), zeros.size()}, error);
    }
  }
  o.resetWorld = worldFromObject;
  RestartCriteriaProgress();
}

void TaskEnv::Impl::Place(
    int object,
    std::string_view poseClass,
    uint64_t random,
    PlaceOptions const& options,
    Error& error) {
  TransformRT const pose = SamplePoseClass(object, poseClass, random, error);
  Place(object, pose, options, error);
}

void TaskEnv::Impl::Raise(int object, double dz, Error& error) {
  MOCHI_ERROR_RETURN(error);
  TaskObject& o = objects[object];
  for (Actor* const actor : o.actors) {
    TransformRT pose = actor->GetRootTransform();
    Real3 translation = pose.GetTranslation();
    translation[2] += static_cast<real>(dz);
    pose.SetTranslation(translation);
    actor->SetRootTransform(pose, error);
  }
  // The reset rotation keeps its sign (see ResetRotation).
  Quaternion const rotation = o.resetWorld.GetRotation();
  o.resetWorld = WorldFromObject(o);
  o.resetWorld.SetRotation(rotation);
  botScene->RestartTerminationProgress();
}

Quaternion TaskEnv::Impl::ResetRotation(int object) const {
  return objects[object].resetWorld.GetRotation();
}

TransformRT TaskEnv::Impl::StationMove() const {
  return EpisodeWorldFromTask() * Invert(worldFromTask);
}

namespace {

/* Adds `linear` and `angular` [world axes] to the velocity of `actor`'s free root. */
void PushFreeRoot(Actor& actor, Real3 const& linear, Real3 const& angular, Error& error) {
  ArticulatedShapeInfo const shape = actor.GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      shape.dofInfo.empty() || shape.dofInfo[0].offset != 0 || shape.dofInfo[0].GetSize() != 6,
      error,
      "only a robot or an object with a free root can be pushed");
  MOCHI_ERROR_RETURN(error);
  // A free root's DOF velocities (linear, then angular) are in its joint's parent frame: the
  // actor's placement times the joint's frame, not the root link's current axes.
  TransformRT const jointFrame = shape.parentLinkFromJoint.empty()
      ? actor.GetRootTransform()
      : actor.GetRootTransform() * shape.parentLinkFromJoint[0];
  std::vector<real> velocities(static_cast<std::size_t>(actor.GetNumDofs()));
  actor.GetArticulatedJointVelocities(Span<real>{velocities.data(), velocities.size()}, error);
  MOCHI_ERROR_RETURN(error);
  Real3 const linearInJoint = jointFrame.TransformDirectionInverse(linear);
  Real3 const angularInJoint = jointFrame.TransformDirectionInverse(angular);
  for (int i = 0; i < 3; ++i) {
    velocities[i] += linearInJoint[i];
    velocities[i + 3] += angularInJoint[i];
  }
  actor.SetArticulatedJointVelocities(
      Span<real const>{velocities.data(), velocities.size()}, error);
}

} // namespace

void TaskEnv::Impl::Push(int object, Real3 const& velocityChange, Error& error) {
  MOCHI_ERROR_RETURN(error);
  Actor* const actor = objects[object].actors.front();
  TransformRT const worldFromFrame = TaskFrameUnit()->WorldFromFrame();
  if (actor->GetType() == ActorType::Articulated) {
    PushFreeRoot(*actor, worldFromFrame.TransformDirection(velocityChange), {}, error);
    return;
  }
  Real3 const linear =
      worldFromFrame.TransformDirectionInverse(actor->GetLinearVelocity(error)) + velocityChange;
  actor->SetVelocity(
      worldFromFrame.TransformDirection(linear), actor->GetAngularVelocity(error), error);
}

void TaskEnv::Impl::PushRobot(Real3 const& linear, Real3 const& angular, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(units.size() != 1, error, "push_robot needs a lab of one robot");
  MOCHI_ERROR_RETURN(error);
  PushFreeRoot(*units.front()->robot, linear, angular, error);
}

void TaskEnv::Impl::Support(int object, double fraction, Error& error) {
  MOCHI_ERROR_RETURN(error);
  TaskObject& o = objects[object];
  Actor* const actor = o.actors.front();
  MOCHI_ERROR_IF(
      actor->GetType() != ActorType::Rigid || actor->IsStatic(),
      error,
      "only a dynamic rigid object can be supported");
  MOCHI_ERROR_RETURN(error);
  if (fraction <= 0.0) {
    if (o.supported) {
      actor->ClearExternalForces();
      o.supported = false;
    }
    return;
  }
  Real3 const g = scene->GetGravity();
  real const weight = actor->GetMass(error) * static_cast<real>(fraction);
  std::array<int, 3> constexpr kTranslation{0, 1, 2};
  std::array<real, 3> const force{-g[0] * weight, -g[1] * weight, -g[2] * weight};
  actor->SetExternalForcesOnDofs(
      {kTranslation.data(), kTranslation.size()}, {force.data(), force.size()}, error);
  o.supported = true;
}

void TaskEnv::Impl::ScaleConstraints(int object, double scale, Error& error) {
  MOCHI_ERROR_IF(
      scale <= 0.0 || !std::isfinite(scale), error, "a constraint scale must be positive");
  MOCHI_ERROR_RETURN(error);
  TaskObject& o = objects[object];
  auto& constraints = o.pool.empty() ? o.constraints : o.pool[o.activeIndex].constraints;
  if (!constraints) {
    auto const owns = [&o](Actor const* actor) {
      return std::ranges::find(o.actors, actor) != o.actors.end() ||
          std::ranges::find(o.links, actor) != o.links.end();
    };
    constraints.emplace();
    scene->ForEachConstraint([&](Constraint* c) {
      if (c->GetNumActors() == 2 && owns(c->GetActor(0)) && owns(c->GetActor(1))) {
        constraints->emplace_back(c, c->GetStiffness());
      }
    });
  }
  MOCHI_ERROR_IF(constraints->empty(), error, "the task object has no constraints to scale");
  for (auto const& [c, built] : *constraints) {
    c->SetStiffness(built * static_cast<real>(scale), error);
  }
}

std::vector<std::string> TaskEnv::Impl::Links(int object, std::string& error) {
  Actor* const actor = objects[object].actors.front();
  if (objects[object].links.empty()) {
    error = "task object " + objects[object].name + " is not articulated";
    return {};
  }
  Error status;
  ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(status);
  if (!status.IsOK()) {
    error = status.GetDescription();
    return {};
  }
  return {shape.linkNames.begin(), shape.linkNames.end()};
}

std::vector<TransformRT> TaskEnv::Impl::LinkTransforms(int object, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  TaskObject const& o = objects[object];
  MOCHI_ERROR_IF(o.links.empty(), error, "the task object is not articulated");
  MOCHI_ERROR_RETURN(error, {});
  std::vector<TransformRT> out(o.links.size());
  o.actors.front()->GetArticulatedLinkTransforms(Span<TransformRT>{out.data(), out.size()}, error);
  return out;
}

void TaskEnv::Impl::SetLinkTransforms(
    int object,
    Span<TransformRT const> worldFromLinks,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  TaskObject const& o = objects[object];
  MOCHI_ERROR_IF(
      o.links.empty() || worldFromLinks.size() != o.links.size(),
      error,
      "set_link_transforms needs an articulated object and one transform per link");
  MOCHI_ERROR_RETURN(error);
  Actor* const actor = o.actors.front();
  actor->SetArticulatedPoseFromLinks(worldFromLinks, error);
  std::vector<real> const rest(static_cast<std::size_t>(actor->GetNumDofs()), 0_r);
  actor->SetArticulatedJointVelocities(Span<real const>{rest.data(), rest.size()}, error);
}

void TaskEnv::Impl::SetGravity(Real3 const& fromBase, Error& error) {
  MOCHI_ERROR_RETURN(error);
  scene->SetGravity(TaskFrameUnit()->WorldFromFrame().TransformDirection(fromBase));
  gravityChanged = true;
}

int TaskEnv::Impl::BindFrames(
    std::shared_ptr<superdex::recorder::FrameBank const> bank,
    bool expectDifferentDr,
    bool skipPoseDr,
    std::string& error) {
  std::optional<BoundFrames> bound = BindBank(std::move(bank), std::nullopt, error);
  if (!bound) {
    return -1;
  }
  bound->expectDifferentDr = expectDifferentDr;
  bound->skipPoseDr = skipPoseDr;
  frameBanks.push_back(std::move(*bound));
  return static_cast<int>(frameBanks.size()) - 1;
}

void TaskEnv::Impl::Restore(int bank, int64_t episode, int64_t frame, Error& error) {
  RestoreFrame(frameBanks[bank], episode, frame, error);
}

void TaskEnv::Impl::ReplayActions(Span<float const> actions, Error& error) {
  std::size_t const width = lastAction.size();
  if (width == 0 || actions.size() % width != 0) {
    MOCHI_ERROR_SET(error, "replayed actions are not whole rows of the action's width");
    return;
  }
  replayActions.assign(actions.begin(), actions.end());
  replayNext = 0;
}

bool TaskEnv::Impl::Restored() const {
  return bankRestored;
}

std::optional<Real3> TaskEnv::Impl::RestoredGravity() const {
  if (!restoredGravity) {
    return std::nullopt;
  }
  return TaskFrameUnit()->WorldFromFrame().TransformDirectionInverse(*restoredGravity);
}

int TaskEnv::Impl::JointGroup(std::string_view name, int& width, std::string& error) {
  auto const [unit, c] = JointController(name, error, /*ikArm*/ true);
  width = unit != nullptr ? static_cast<int>(unit->controllers->Controllers()[c].dofs.size()) : 0;
  if (unit == nullptr) {
    return -1;
  }
  settableGroups.emplace_back(unit, c);
  return static_cast<int>(settableGroups.size()) - 1;
}

std::vector<std::array<double, 2>> TaskEnv::Impl::JointLimits(int group, std::string& error) {
  auto const [unit, c] = settableGroups[group];
  std::vector<Real2> all(unit->robot->GetNumDofs());
  Error status;
  unit->robot->GetArticulatedDofLimits(Span<Real2>{all.data(), all.size()}, status);
  if (!status.IsOK()) {
    error = "cannot read the joint limits of the robot";
    return {};
  }
  std::vector<std::array<double, 2>> limits;
  for (int const dof : unit->controllers->Controllers()[c].dofs) {
    limits.push_back({all[dof][0], all[dof][1]});
  }
  return limits;
}

std::vector<double> TaskEnv::Impl::FilterMargins(int group, std::string& /*error*/) {
  auto const [unit, c] = settableGroups[group];
  auto const margins = unit->filterMargins.find(c);
  return margins != unit->filterMargins.end()
      ? margins->second
      : std::vector<double>(unit->controllers->Controllers()[c].dofs.size(), 0.0);
}

void TaskEnv::Impl::SetJoints(
    int group,
    Span<real const> positions,
    Span<real const> velocities,
    Error& error) {
  auto const [unit, c] = settableGroups[group];
  SetJoints(*unit, c, positions, error, velocities);
}

int TaskEnv::Impl::ControllerId(std::string_view name, std::string& error) {
  std::string_view controller;
  RobotUnit* const unit = UnitOf(name, controller);
  int const c = unit != nullptr ? unit->controllers->Find(controller) : -1;
  if (c < 0) {
    error = "the robot has no controller " + std::string{name};
    return -1;
  }
  boundControllers.emplace_back(unit, c);
  return static_cast<int>(boundControllers.size()) - 1;
}

robotics::ControllerBase* TaskEnv::Impl::Controller(int id) {
  auto const [unit, c] = boundControllers[id];
  return unit->controllers->Controllers()[c].controller;
}

int TaskEnv::Impl::ContactBody(std::string_view name, std::string& error) {
  constexpr std::string_view kLinkPrefix = "link:";
  std::vector<Actor*> actors;
  if (name.starts_with(kLinkPrefix)) {
    std::string_view link;
    RobotUnit const* const unit = UnitOf(name.substr(kLinkPrefix.size()), link);
    error = "no robot has a link " + std::string{name.substr(kLinkPrefix.size())};
    Actor* const actor = unit != nullptr ? unit->FindRobotLink(std::string{link}, error) : nullptr;
    if (actor == nullptr) {
      return -1;
    }
    actors.push_back(actor);
  } else {
    int const object = ObjectId(name, error);
    if (object < 0) {
      return -1;
    }
    TaskObject const& o = objects[object];
    // An articulated object collides through its links.
    for (Actor* const actor : o.actors) {
      if (actor->GetType() != ActorType::Articulated) {
        actors.push_back(actor);
      }
    }
    actors.insert(actors.end(), o.links.begin(), o.links.end());
  }
  // Only an actor with a collider has contact parameters, which a pair override needs.
  std::erase_if(actors, [](Actor const* actor) {
    Error status;
    (void)actor->GetContactParams(status);
    return !status.IsOK();
  });
  if (actors.empty()) {
    error = std::string{name} + " has no actor with contact parameters";
    return -1;
  }
  std::sort(actors.begin(), actors.end(), [](Actor const* a, Actor const* b) {
    return a->GetHandle() < b->GetHandle();
  });
  actors.erase(std::unique(actors.begin(), actors.end()), actors.end());
  for (std::size_t i = 0; i < contactBodies.size(); ++i) {
    if (contactBodies[i] == actors) {
      return static_cast<int>(i);
    }
  }
  contactBodies.push_back(std::move(actors));
  return static_cast<int>(contactBodies.size()) - 1;
}

void TaskEnv::Impl::SnapshotContactPairs(Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < contactBodies.size(); ++i) {
    for (std::size_t j = i + 1; j < contactBodies.size(); ++j) {
      for (Actor const* const x : contactBodies[i]) {
        for (Actor const* const y : contactBodies[j]) {
          if (x == y) {
            continue;
          }
          ActorHandle const hx = x->GetHandle();
          ActorHandle const hy = y->GetHandle();
          std::pair<ActorHandle, ActorHandle> const pair =
              hx < hy ? std::pair{hx, hy} : std::pair{hy, hx};
          if (builtPairs.contains(pair)) {
            continue;
          }
          std::optional<ContactPairParamsOverride> built;
          if (scene->HasContactPairParamsOverride(pair.first, pair.second, error)) {
            built = scene->GetContactPairParamsOverride(pair.first, pair.second, error);
          }
          MOCHI_ERROR_RETURN(error);
          builtPairs.emplace(pair, built);
        }
      }
    }
  }
}

std::vector<std::pair<ActorHandle, ActorHandle>>
TaskEnv::Impl::ChangedPairs(int a, int b, Error& error) {
  MOCHI_ERROR_IF(a == b, error, "a contact pair needs two bodies");
  MOCHI_ERROR_RETURN(error, {});
  std::vector<std::pair<ActorHandle, ActorHandle>> pairs;
  for (Actor const* const x : contactBodies[a]) {
    for (Actor const* const y : contactBodies[b]) {
      if (x == y) {
        continue;
      }
      ActorHandle const hx = x->GetHandle();
      ActorHandle const hy = y->GetHandle();
      std::pair<ActorHandle, ActorHandle> const pair =
          hx < hy ? std::pair{hx, hy} : std::pair{hy, hx};
      MOCHI_ERROR_IF(
          !builtPairs.contains(pair),
          error,
          "contact pair baseline was not snapshotted at env build time");
      MOCHI_ERROR_RETURN(error, {});
      changedPairs.insert(pair);
      pairs.push_back(pair);
    }
  }
  return pairs;
}

void TaskEnv::Impl::SetContactPair(
    int a,
    int b,
    ContactPairParamsOverride const& params,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (auto const& [low, high] : ChangedPairs(a, b, error)) {
    ContactPairParamsOverride pair = scene->HasContactPairParamsOverride(low, high, error)
        ? scene->GetContactPairParamsOverride(low, high, error)
        : ContactPairParamsOverride{};
    Overlay(params, pair);
    dr::WritePairOverride(*scene, low, high, pair, error);
  }
}

void TaskEnv::Impl::ClearContactPair(int a, int b, Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (std::pair<ActorHandle, ActorHandle> const& pair : ChangedPairs(a, b, error)) {
    dr::WritePairOverride(
        *scene,
        pair.first,
        pair.second,
        builtPairs.at(pair).value_or(ContactPairParamsOverride{}),
        error);
  }
}

void TaskEnv::Impl::RestoreContactPairs(Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (std::pair<ActorHandle, ActorHandle> const& pair : changedPairs) {
    dr::WritePairOverride(
        *scene,
        pair.first,
        pair.second,
        builtPairs.at(pair).value_or(ContactPairParamsOverride{}),
        error);
  }
  changedPairs.clear();
}

std::pair<RobotUnit*, int>
TaskEnv::Impl::JointController(std::string_view name, std::string& error, bool ikArm) const {
  std::string_view controller;
  RobotUnit* const unit = UnitOf(name, controller);
  int const c = unit != nullptr ? unit->controllers->Find(controller) : -1;
  if (c < 0 ||
      (unit->inputKinds[c] != kJointPositions && unit->inputKinds[c] != kJointReference &&
       (!ikArm || c != unit->ikArm))) {
    error = "the robot has no joint controller " + std::string{name} +
        " (one taking joint position targets)";
    return {nullptr, -1};
  }
  return {unit, c};
}

void TaskEnv::Impl::SetJoints(
    RobotUnit& unit,
    int c,
    Span<real const> positions,
    Error& error,
    Span<real const> jointVelocities) {
  MOCHI_ERROR_RETURN(error);
  std::vector<int> const& dofs = unit.controllers->Controllers()[c].dofs;
  MOCHI_ERROR_IF(
      positions.size() != dofs.size() ||
          (!jointVelocities.empty() && jointVelocities.size() != dofs.size()),
      error,
      "the joints do not fit the group");
  MOCHI_ERROR_RETURN(error);
  auto const n = static_cast<std::size_t>(unit.robot->GetNumDofs());
  std::vector<real> pose(n);
  std::vector<real> velocities(n);
  unit.robot->GetArticulatedPose(Span<real>{pose.data(), n}, error);
  unit.robot->GetArticulatedJointVelocities(Span<real>{velocities.data(), n}, error);
  for (std::size_t i = 0; i < dofs.size(); ++i) {
    pose[dofs[i]] = positions[i];
    velocities[dofs[i]] = jointVelocities.empty() ? 0_r : jointVelocities[i];
  }
  unit.robot->SetArticulatedPoseFromJoints(Span<real const>{pose.data(), n}, error);
  unit.robot->SetArticulatedJointVelocities(Span<real const>{velocities.data(), n}, error);
  MOCHI_ERROR_RETURN(error);
  // As a frame restore: the controllers reset, the inputs start as after a reset (unless a
  // restore set them already) with this group's at the new positions, and the filters restart
  // there; the next decision's control applies them.
  unit.controllers->Reset();
  if (!inputsRestored) {
    SetInitialInputs();
    inputsRestored = true;
  }
  SeedFilters(unit);
  if (c == unit.ikArm) {
    unit.CurrentInput(c, unit.inputs[c]);
  } else {
    // The controller's reading there, so that it holds the joints at `positions`.
    Span<real const> const offsets = unit.controllers->MeasurementOffsets(c);
    for (std::size_t i = 0; i < dofs.size(); ++i) {
      real const offset = offsets.empty() ? 0_r : offsets[static_cast<std::size_t>(dofs[i])];
      unit.inputs[c][i] = offset != 0_r ? positions[i] + offset : positions[i];
    }
  }
  unit.ResetActions();
}

TransformRT TaskEnv::Impl::SamplePoseClass(
    int object,
    std::string_view poseClass,
    uint64_t stream,
    Error& error) const {
  TaskObject const& o = objects[object];
  PoseDraw const draw{.object = o.name, .poseClass = std::string{poseClass}};
  DynamicArray<DREpisodeEntry> offsets;
  std::string detail;
  if (!SampleResetValues(stream, {&draw, 1}, config.poseClasses, offsets, detail)) {
    MOCHI_LOG_ERROR("TaskEnv: %s", detail.c_str());
    MOCHI_ERROR_SET(error, "the pose class is not defined");
    return {};
  }
  // At the episode's task root, where its reset placed the task.
  DynamicArray<ResolvedSpawn> const declared = ResolveObjects({}, EpisodeWorldFromTask(), error);
  MOCHI_ERROR_RETURN(error, {});
  auto const* const spawn = std::find_if(declared.begin(), declared.end(), [&o](auto const& entry) {
    return o.name == entry.name.c_str();
  });
  auto const& v = offsets.front().value;
  // As ResolveResetState applies an offset: translation added, rotation pre-multiplied.
  TransformRT const parentFromSpawn{
      Quaternion(v[3], v[4], v[5], v[6]) * spawn->parentFromSpawn.GetRotation(),
      spawn->parentFromSpawn.GetTranslation() + Real3{v[0], v[1], v[2]}};
  TransformRT const worldFromParent = spawn->worldFromSpawn * Invert(spawn->parentFromSpawn);
  return TaskFrameUnit()->FromFrame(ObjectAt(o, worldFromParent * parentFromSpawn));
}

} // namespace superdex::lab
