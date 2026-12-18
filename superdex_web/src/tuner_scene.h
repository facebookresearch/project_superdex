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

#include "proxy_hands.h"

#include <mochi_physics/mochi_physics.h>
#include <superdex_asset_tuner/tuner_spec.h>
#include <superdex_physics.h>

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace superdex::robotics {
class BotScene;
} // namespace superdex::robotics

namespace superdex::tuner {
class TunerBots;
class TunerSession;
} // namespace superdex::tuner

namespace superdex::web {

/* @brief How to load a @ref TunerScene. */
struct TunerSceneOptions {
  /* @brief Replaces the tuner file's time step [s] when positive. */
  double timeStep = 0.0;
  /* @brief Prefab overrides applied after the tuner file's own: (JSON path, value), as in a
   * `.superdex_tuner` file's `prefabOverrides`. */
  std::vector<std::pair<std::string, std::string>> prefabOverrides;
  /* @brief Simulated hands that follow @ref handMotion, added to the scene: see @ref ProxyHands. */
  std::vector<HandSpec> hands;
  std::vector<HandKey> handMotion;
};

/* @brief A rigid body, or a link of an articulated actor, and its render model. */
struct TunerBody {
  std::string name;
  mochi::ActorHandle actor;
  /* @brief The link of an articulated actor, or -1 for a rigid body. */
  int link = -1;
  /* @brief Absolute path of the render model, or empty. */
  std::string renderModelFile;
  mochi::TransformRT actorFromRenderModel = mochi::TransformRT::Identity();
  mochi::Real3 renderModelScale = {1_r, 1_r, 1_r};
  /* @brief False for a link whose collision a skin stands in for: a collision view leaves it out.
   */
  bool collides = true;
  /* @brief Draws no render model, such as a lab table a room's prop replaces (see @ref
   * TunerScene::SetRoom); its collision surface stays for a collision view. */
  bool hidden = false;
};

/* @brief A render-only model of a room around the scene: never simulated, at a fixed pose in the
 * view's frame (the scene's world turned Z up, see @ref TunerScene::GetZUpFromWorld). */
struct TunerRoomModel {
  std::string name;
  std::string renderModelFile;
  mochi::TransformRT viewPose = mochi::TransformRT::Identity();
  mochi::Real3 scale = {1_r, 1_r, 1_r};
};

/* @brief An articulated actor's skin: a render model skinned over its links, and the surface it
 * collides with. Bone b carries the model's vertices from their rest pose by
 * rootFromBone_b * inverse(rootFromBoneRest[b]), in the actor's root frame, as Studio and
 * `BotScene` pose it; the model's own inverse-bind matrices are not used. */
struct TunerSkin {
  std::string name;
  mochi::ActorHandle actor;
  /* @brief Absolute path of the skinned render model. */
  std::string renderModelFile;
  /* @brief The model's pose in the actor's root frame at the rest pose, and its scale. */
  mochi::TransformRT rootFromModel = mochi::TransformRT::Identity();
  mochi::Real3 renderModelScale = {1_r, 1_r, 1_r};
  /* @brief Per bone of the model's skin: the link it follows, or -1. */
  std::vector<int> boneLinks;
  /* @brief Per bone: its link's pose in the actor's root frame at the zero pose. */
  std::vector<mochi::TransformRT> rootFromBoneRest;
  /* @brief The collision surface's triangles (3 node indices each), or empty. */
  std::vector<int> triangles;
};

/* @brief Which of a deformable actor's meshes is drawn. */
enum class DeformableSurface {
  /* @brief Its visual mesh, which Mochi deforms with the simulation mesh. */
  Visual,
  /* @brief Its contact skin. */
  ContactSkin,
  /* @brief The boundary of a soft actor's tetrahedral mesh. */
  Surface,
  /* @brief A rod's centerline: line segments, no triangles. */
  Centerline,
};

/* @brief A soft or rod actor, drawn with one of its meshes. */
struct TunerDeformable {
  std::string name;
  mochi::ActorHandle actor;
  bool isRod = false;
  /* @brief A soft actor draws its visual mesh when Mochi deforms it, else its contact skin, else
   * its boundary. A rod draws its visual mesh, else its contact skin, else its centerline. */
  DeformableSurface surface = DeformableSurface::Surface;
  /* @brief The surface's triangles (3 node indices each), or the centerline's segments (2 each). */
  std::vector<int> indices;
  /* @brief Absolute path of the actor's render model, or empty. A renderer can draw it deformed
   * in place of the visual mesh when its vertices are the visual mesh's nodes. */
  std::string renderModelFile;
  /* @brief The centerline's radius [m]: its point-cloud collider's. */
  mochi::real radius = 0.005_r;
};

/* @brief One of a tuner file's loads, as a host can drive it (see @ref TunerScene::DriveLoad). */
struct TunerLoad {
  std::string name;
  tuner::LoadType type = tuner::LoadType::Force;
  std::string target;
  /* @brief The largest magnitude its script applies: what a host's control for it presses with. */
  double magnitude = 0.0;
};

/* @brief A surface in a body's frame: node positions (3 per node) and triangles (3 node indices
 * each). */
struct TunerMesh {
  std::vector<mochi::real> positions;
  std::vector<int> triangles;
};

/* @brief What a scene is drawn with that stays as it loaded: everything a view reads of it but its
 * frames (see @ref TunerScene::Describe). */
struct SceneDescription {
  std::vector<TunerBody> bodies;
  /* @brief Per body: whether it can be dragged (see @ref TunerScene::IsDraggable), its bounds in
   * its frame, and the surface it collides with (see @ref TunerScene::GetBodyCollisionMesh). */
  std::vector<bool> draggable;
  std::vector<mochi::Aabb> boundsLocal;
  std::vector<TunerMesh> collisionMeshes;
  std::vector<TunerRoomModel> room;
  std::vector<TunerDeformable> deformables;
  std::vector<TunerSkin> skins;
  std::vector<TunerLoad> loads;
  mochi::TransformRT zUpFromWorld = mochi::TransformRT::Identity();
  /* @brief The world bounds of what is drawn, as it loaded (see @ref TunerScene::GetBounds). */
  mochi::Aabb bounds;
  int goalBody = -1;
  int followBody = -1;
  double timeStep = 0.0; // [s]
  /* @brief How far a step can simulate ahead of the scene's time, such as a lab's decision (see
   * @ref TunerScene::SetStepAhead), or 0 for a scene that steps a time step at a time [s]. */
  double stepAhead = 0.0;
  /* @brief False for an attached scene, which steps at its owner's rate (see @ref
   * TunerScene::Attach). */
  bool timeStepChanges = true;
  double duration = 0.0; // [s]
  bool hasHands = false;
};

// World-space contact on the sampling actor, including friction.
struct ContactSample {
  mochi::Real3 position = {}; // [m]
  mochi::Real3 force = {}; // [N]
  // Of the sampled surface relative to the one it touches: zero while it sticks.
  mochi::Real3 velocity = {}; // [m/s]
};

/* @brief A scene's state after a physics step: what a view draws of it then, in the scene's world
 * (see @ref TunerScene::SetFrameSink). */
struct SceneFrame {
  double time = 0.0; // [s]
  /* @brief The scene's own simulation time, which starts over when a loop loads the scene again
   * (see SceneSimulation); @ref time runs on. */
  double sceneTime = 0.0; // [s]
  /* @brief As @ref TunerScene::GetBodyPoses gives them. */
  std::vector<mochi::TransformRT> bodies;
  /* @brief Per skin: its root's pose and its bones, as @ref TunerScene::GetSkinPose gives them, and
   * its collision surface's nodes while they are recorded (see @ref
   * TunerScene::SetRecordSkinCollision), else none. */
  std::vector<mochi::TransformRT> skinRoots;
  std::vector<std::vector<mochi::TransformRT>> skinBones;
  std::vector<std::vector<mochi::real>> skinNodes;
  /* @brief Per soft or rod actor, its drawn nodes and their normals, as @ref
   * TunerScene::GetDeformableNodes gives them. */
  std::vector<std::vector<mochi::real>> deformableNodes;
  std::vector<std::vector<mochi::real>> deformableNormals;
  /* @brief The goal copy's pose, if there is a goal (see @ref TunerScene::GetGoal). */
  bool hasGoal = false;
  mochi::TransformRT goal = mochi::TransformRT::Identity();
  /* @brief As @ref TunerScene::GetTrackedHandBones gives them. */
  std::vector<std::pair<mochi::Real3, mochi::Real3>> trackedBones;
  std::vector<ContactSample> contacts;
  /* @brief Where a drag holds its body and where its hand is, if there is a drag (see @ref
   * TunerScene::GetDrag). */
  bool hasDrag = false;
  mochi::Real3 dragAttachment = {};
  mochi::Real3 dragHand = {};
};

/* @brief The load named @p name in @p loads, or -1 with @p outError set. */
[[nodiscard]] int
FindLoad(std::vector<TunerLoad> const& loads, std::string_view name, std::string& outError);

/* @brief The load @p name in @p loads that a host can drive with a magnitude, or to a position for
 * @p toPosition (a pose path's), or -1 with @p outError set. */
[[nodiscard]] int FindDrivableLoad(
    std::vector<TunerLoad> const& loads,
    std::string_view name,
    bool toPosition,
    std::string& outError);

/* @brief The body whose bounds a ray hits first, among those that can be dragged, with the bodies'
 * bounds in their frames and their poses (one each), or -1. Returns how far along the unit
 * @p direction it hit and where, in the body's frame. */
[[nodiscard]] int PickBody(
    std::vector<bool> const& draggable,
    std::vector<mochi::Aabb> const& boundsLocal,
    std::vector<mochi::TransformRT> const& poses,
    mochi::Real3 const& origin,
    mochi::Real3 const& direction,
    mochi::real& outDistance,
    mochi::Real3& outLocalPoint);

/* @brief A `.superdex_tuner` file, a prefab or a SuperDex scene (`.superdex_scene`), simulated step
 * by step the way SuperDex Studio and `superdex_asset_tuner` set it up: the prefab, or the
 * SuperDex scene with its robots and their controllers, with the tuner's overrides, a ground plane
 * and the tuner's loads. A prefab or SuperDex scene plays as a tuner file with no loads. Any
 * dynamic rigid body can be dragged. Hands that follow scripted tracked-hand motion can be added.
 */
class TunerScene {
 public:
  /* @return The scene, or null with @p outError set. */
  static std::unique_ptr<TunerScene>
  Load(std::string const& path, TunerSceneOptions const& options, std::string& outError);

  /* @brief The SuperDex scene @p bots that something else owns and steps, such as a SuperDex Lab
   * env's, drawn and dragged as a loaded SuperDex scene is. @ref Step moves the drag's hand,
   * advances the simulation time by @p timeStep and calls @p step, which steps the scene to that
   * time. The bots and their scene must outlive the result, which lets go of its drag and its
   * callbacks; the queries its skins register stay. */
  static std::unique_ptr<TunerScene>
  Attach(robotics::BotScene const& bots, double timeStep, std::function<void(TunerScene&)> step);

  ~TunerScene();
  TunerScene(TunerScene const&) = delete;
  TunerScene& operator=(TunerScene const&) = delete;
  TunerScene(TunerScene&&) = delete;
  TunerScene& operator=(TunerScene&&) = delete;

  /* @brief Moves the drag's hand, if any; the tuner's loads apply during the step. */
  void Step();

  [[nodiscard]] double GetTimeStep() const;
  /* @return False for an attached scene, which steps at its owner's rate (see @ref Attach). */
  bool SetTimeStep(double timeStep);
  [[nodiscard]] double GetSimulationTime() const;
  /* @brief The tuner file's run duration [s], or its task's time limit if sooner: its loads, and
   * the hands' motion, are scripted over this time. */
  [[nodiscard]] double GetDuration() const;

  [[nodiscard]] std::vector<TunerBody> const& GetBodies() const;
  [[nodiscard]] mochi::TransformRT GetBodyPose(int body) const;
  /* @brief Every body's pose, in the order of @ref GetBodies. */
  void GetBodyPoses(std::vector<mochi::TransformRT>& outPoses) const;
  /* @brief A rigid body's bounds in its frame. */
  [[nodiscard]] mochi::Aabb GetBodyBoundsLocal(int body) const;
  /* @brief The triangle surface @p body collides with, in its frame: node positions (3 per node)
   * and triangles (3 node indices each). Empty for a body with no mesh shape. */
  void GetBodyCollisionMesh(
      int body,
      std::vector<mochi::real>& outPositions,
      std::vector<int>& outTriangles) const;
  /* @brief World bounds of the bodies, static ones included but not hidden ones, of the goal's copy
   * (see @ref SetGoal), and of the deformable actors. */
  [[nodiscard]] mochi::Aabb GetBounds() const;
  /* @brief The rotation that turns the scene's world Z up, as the viewer draws: a quarter turn
   * about X when its gravity points down its Y axis, as in SuperDex Lab's hand tasks, else none. */
  [[nodiscard]] mochi::TransformRT GetZUpFromWorld() const;

  /* @brief What a view draws the scene with, as it is now. */
  [[nodiscard]] SceneDescription Describe() const;
  /* @brief Hands @p sink the scene's frame now, and one after each physics step from then on; null
   * stops it. A loaded scene's frames are at its simulation time; an attached scene's keep the
   * clock @ref RecordSteps sets. */
  void SetFrameSink(std::function<void(SceneFrame&&)> sink);
  /* @brief For an attached scene that steps ahead of the time it is drawn at, such as a lab's,
   * which steps a decision at a time: the frames' clock is @p time now, and the frame of the state
   * now follows at that time. Call it as each decision starts; a frame earlier than the last ones
   * replaces them, such as the steps of an episode reset (see FrameQueue). */
  void RecordSteps(double time, bool reset = false);
  /* @brief Records contact samples with each frame. Register before the first step so even a paused
   * frame can show them. A body's contacts with itself, such as between the links or skin of one
   * articulation, are left out unless @p selfContacts. */
  void RecordContacts(mochi::Error& error, bool selfContacts = false);
  /* @brief Records each skin's collision surface in the frames too, which only a collision view
   * draws. */
  void SetRecordSkinCollision(bool record);
  /* @brief Hands the sink a frame of the scene now, at the frames' clock, as after an input that
   * changes what is drawn without a step, such as a drag (see @ref SetFrameSink). */
  void RecordFrame();

  /* @brief A goal to draw as a copy of body @p body, such as a lab's: @p pose gives the copy's
   * world pose, or false when there is none. */
  void SetGoal(std::function<bool(mochi::TransformRT&)> pose, int body);
  /* @brief The goal copy's pose (see @ref SetGoal), or false when there is none. */
  [[nodiscard]] bool GetGoal(mochi::TransformRT& outPose) const;
  /* @brief The body the goal is a copy of, or -1 without a goal (see @ref SetGoal). */
  [[nodiscard]] int GetGoalBody() const;
  /* @brief The body the camera follows across the ground, such as a walking robot's root, or -1. */
  void SetFollowBody(int body);
  /* @brief How far ahead of its simulation time a step can simulate, such as an attached lab's,
   * which takes a decision at a time [s]: a view simulated elsewhere asks for frames that far
   * ahead (see StreamSource). */
  void SetStepAhead(double time);
  [[nodiscard]] int GetFollowBody() const;
  /* @brief A render-only room to draw around the scene, such as the one replays of its lab are
   * drawn in, and the bodies it hides (by index); nothing simulated changes. */
  void SetRoom(std::vector<TunerRoomModel> models, std::vector<int> const& hiddenBodies);
  [[nodiscard]] std::vector<TunerRoomModel> const& GetRoom() const;

  [[nodiscard]] std::vector<TunerDeformable> const& GetDeformables() const;
  /* @brief A soft or rod actor's world bounds. */
  [[nodiscard]] mochi::Aabb GetDeformableBounds(int deformable) const;
  /* @brief The world positions of @p deformable's drawn nodes after the last step (3 per node), and
   * for a triangle surface their normals, which are empty before the first step. */
  void GetDeformableNodes(
      int deformable,
      std::vector<mochi::real>& outPositions,
      std::vector<mochi::real>& outNormals) const;

  /* @brief Whether @p body can be picked and dragged: a dynamic rigid body, or a link not welded to
   * the world. */
  [[nodiscard]] bool IsDraggable(int body) const;
  /* @brief The simulation node of soft or rod actor @p deformable nearest the world @p point, or
   * -1: the node a drag grabbed there holds it by. */
  [[nodiscard]] int FindNearestNode(int deformable, mochi::Real3 const& point) const;

  /* @brief Drags @p body by @p localPoint toward the world point @p target, until @ref ClearDrag.
   * Like Studio's Physics Drag, a hand chases the target and pulls the body with a stiff, damped
   * spring scaled by its mass. A rigid body keeps the orientation it had when grabbed; a link is
   * pulled by the grabbed point, with the mass of its whole articulation. A @p body that is not
   * one, such as -1 from a missed pick, ends the drag. */
  void SetDrag(int body, mochi::Real3 const& localPoint, mochi::Real3 const& target);
  /* @brief Drags soft or rod actor @p deformable by simulation node @p node toward @p target, like
   * @ref SetDrag: a rod by that node, a soft actor by the nodes around it, so as not to pinch it.
   */
  void SetDeformableDrag(int deformable, int node, mochi::Real3 const& target);
  void ClearDrag();
  /* @brief Where the drag holds its body and where its hand is, in the world frame, if there is a
   * drag. */
  [[nodiscard]] bool GetDrag(mochi::Real3& outAttachment, mochi::Real3& outHand) const;

  /* @brief The skins of the scene's articulated actors: its hands' and its bots'. */
  [[nodiscard]] std::vector<TunerSkin> const& GetSkins() const;
  /* @brief @p skin's actor's root in the world, and each bone's link in the root's frame. */
  void GetSkinPose(
      int skin,
      mochi::TransformRT& outWorldFromRoot,
      std::vector<mochi::TransformRT>& outRootFromBones) const;
  /* @brief The world positions and normals of @p skin's collision surface after the last step, as
   * @ref GetDeformableNodes gives them. */
  void GetSkinCollisionNodes(
      int skin,
      std::vector<mochi::real>& outPositions,
      std::vector<mochi::real>& outNormals) const;

  /* @brief Whether the scene has hands: see @ref TunerSceneOptions::hands. */
  [[nodiscard]] bool HasHands() const;
  /* @brief The bones of the tracked hand each hand follows, as line segments in the world. */
  void GetTrackedHandBones(std::vector<std::pair<mochi::Real3, mochi::Real3>>& outBones) const;

  /* @brief The tuner file's loads, as scripted. */
  [[nodiscard]] mochi::Span<tuner::LoadSpec const> GetLoads() const;
  /* @brief How far load @p load's target was from where it is after the last step: for a
   * Controller Input load of a tool pose, the tool's distance from its waypoint path [m]; of joint
   * positions, the largest joint's from its keys [rad or m]; for a PosePath load, the point's from
   * its path [m]; 0 for other loads. */
  [[nodiscard]] mochi::real GetLoadTrackingError(int load) const;
  /* @brief Applies load @p name with a constant @p magnitude from now on instead of its script,
   * until @ref ReleaseLoad: a force [N], torque [N m] or joint effort along the load's direction.
   * Fails for a PosePath or Controller Input load. */
  bool DriveLoad(std::string_view name, mochi::real magnitude, std::string& outError);
  /* @brief Drives PosePath load @p name's point to the world @p position from now on, leaving the
   * orientation free, until @ref ReleaseLoad. */
  bool DriveLoadTo(std::string_view name, mochi::Real3 const& position, std::string& outError);
  /* @brief Puts load @p name back on its script. */
  bool ReleaseLoad(std::string_view name, std::string& outError);
  /* @brief Turns the tuner file's script off, or back on: with it off, a load acts only while
   * driven. Loads being driven stay driven. */
  bool SetScriptEnabled(bool enabled, std::string& outError);
  [[nodiscard]] bool IsScriptEnabled() const;

 private:
  // Load @p index as the script has it now: off while the script is off.
  [[nodiscard]] tuner::LoadSpec ScriptedLoad(int index) const;

  struct Drag {
    // The dragged body and the point grabbed in its frame, or the dragged deformable and node.
    int body = -1;
    mochi::Real3 localPoint = {};
    int deformable = -1;
    int node = -1;
    // Where the position constraint holds a body, in its frame: a rigid body's center of mass,
    // whose orientation the orientation constraint holds, or a link's grabbed point.
    mochi::Real3 pivotLocal = {};
    mochi::Quaternion rotation;
    mochi::Real3 target = {};
    mochi::Real3 hand = {};
    mochi::ConstraintHandle position;
    mochi::ConstraintHandle orientation;
    // A deformable's node constraints, and each node's offset from the grabbed node.
    std::vector<mochi::ConstraintHandle> nodes;
    std::vector<mochi::Real3> nodeOffsets;
  };

  TunerScene();
  void StartDrag(int body, mochi::Real3 const& localPoint);
  void StartDeformableDrag(int deformable, int node);
  void StartLinkDrag(int body, mochi::Real3 const& localPoint);
  void MoveDragHand();
  [[nodiscard]] mochi::Real3 GetDragAttachment() const;
  // A link's own actor, which constraints and bounds take.
  [[nodiscard]] mochi::Actor* GetLinkActor(int body) const;
  // The world positions of a soft actor's simulation nodes or a rod's centerline nodes.
  void GetSimulationNodes(int deformable, std::vector<mochi::Real3>& outNodes) const;

  // What steps an attached scene (see Attach), declared first so that what it holds goes last, the
  // attached scene's time, and whether the scene is attached.
  std::function<void(TunerScene&)> _attachedStep;
  double _attachedTime = 0.0;
  bool _attached = false;
  std::function<bool(mochi::TransformRT&)> _goal;
  int _goalBody = -1;
  int _followBody = -1;
  double _stepAhead = 0.0;
  mochi::Context* _context = nullptr;
  mochi::Scene* _scene = nullptr;
  // A bot scene's robots and controllers, or null.
  std::unique_ptr<tuner::TunerBots> _bots;
  std::unique_ptr<tuner::TunerSession> _session;
  std::unique_ptr<ProxyHands> _hands;
  mochi::CallbackHandle _preStep;
  mochi::CallbackHandle _postStep;
  // Where the frames go (see SetFrameSink), the clock they keep to, and whether they carry the
  // skins' collision surfaces.
  std::function<void(SceneFrame&&)> _frameSink;
  double _frameClock = 0.0;
  mochi::CallbackHandle _recordFrame;
  bool _recordSkinCollision = false;
  std::vector<std::pair<mochi::ActorHandle, mochi::QueryHandle>> _contactQueries;
  std::vector<ContactSample> _contacts;
  bool _selfContacts = false;
  // The articulation each nested link or skin actor belongs to, to tell self-contacts apart.
  std::unordered_map<mochi::ActorHandle, mochi::ActorHandle> _bodyOf;
  double _timeStep = 0.0;
  double _duration = 0.0;
  std::vector<TunerBody> _bodies;
  std::vector<TunerRoomModel> _room;
  std::vector<TunerDeformable> _deformables;
  std::vector<TunerSkin> _skins;
  Drag _drag;
  mochi::DynamicArray<tuner::LoadSpec> _scriptedLoads;
  std::vector<TunerLoad> _loadInfo;
  // The loads as applied: scripted, or driven.
  mochi::DynamicArray<tuner::LoadSpec> _loads;
  // Whether each load is being driven.
  mochi::DynamicArray<bool> _driven;
  // Each load's tracking error after the last step.
  std::vector<mochi::real> _trackingErrors;
  bool _scriptEnabled = true;
};

} // namespace superdex::web
