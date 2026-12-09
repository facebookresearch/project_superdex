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

/* PhysicsRecorder records a Mochi scene's actors at every Record, so that EpisodeRestorer can
 * restore the scene to any recorded frame:
 * - Rigid actors: root pose, velocities and center of mass. A static actor is recorded at rest:
 *   its pose, at the first Record and whenever it moves.
 * - Articulated actors: root pose, joint positions and velocities, pose-controller targets, and
 *   link transforms. A skinned one's collision skin, once, on its world/<id> entity
 *   (superdex.archetypes.ArticulatedSkin): the skin's surface in the actor's frame at rest
 *   (superdex.physics.skin_rest_positions_xyz, skin_triangle_indices), each vertex's bones and
 *   weights (skin_vertex_bones, skin_vertex_weights, as many per vertex), and each bone's link
 *   (skin_bones, entity paths) and its pose in the actor's frame at rest
 *   (skin_bone_rest_translations_xyz, skin_bone_rest_quaternions_xyzw). A vertex is at the sum over
 *   its bones of weight * worldFromLink * inverse(rest pose) * rest position. Triangle skins
 *   only.
 * - Soft actors: root pose, displacements and node velocities, and surface vertices for viewing.
 * - Rod actors: root pose, node displacements, element frame axes, node velocities with twist
 *   rates, and contact-skin vertices, if any, for viewing.
 * - Once: each body's contact parameters, a dynamic body's density and mass, and a dynamic rigid
 *   body's or link's center of mass and moment of inertia, as domain randomization may have set
 *   them; and the scene's gravity.
 * RecordTransforms records only the actors' and links' transforms, e.g. at the physics steps
 * between two Records.
 *
 * Not supported:
 * - Shell actors are skipped with a warning, and the episode cannot be restored.
 * - Nested soft actors, such as soft pads on an articulated actor, move with their articulated
 *   actor; their own deformation is not recorded.
 * - Actors created after the recorder are not recorded.
 * - Contact recording supports only rigid, articulated and rod actors, and fails on a scene with
 *   others.
 */

#pragma once

#include <superdex_recorder/contact_collector.h>
#include <superdex_recorder/link_kinematics.h>
#include <superdex_recorder/recorder.h>

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/transform_rt.h>
#include <mochi_physics/cpp_api/mochi_actor.h>
#include <mochi_physics/cpp_api/mochi_scene.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace superdex::recorder {

/* @brief Optional physics channels recorded alongside kinematics. */
struct PhysicsRecorderConfig {
  /* @brief Record contact-point forces, in the layout of ContactColumns, and Rerun force arrows. */
  bool recordContactForces = false;
  /* @brief Arrow length per newton [m/N]. */
  mochi::real contactForceVisualizationScaleMetersPerNewton = static_cast<mochi::real>(0.002);
  /* @brief The task spawn name of each actor that a scene task spawned.
   *
   * Each named actor records its spawn name, which a rebuilt scene uses to find the matching body.
   * Like the legacy teleop recorder, a spawn's only body is recorded under the spawn name. Bodies
   * of a spawn with several are recorded as "<spawn name>.<Mochi name>". A `/` in a spawn or Mochi
   * name becomes `.` in the recorded actor ID; `spawn_name` and `runtime_name` keep the originals.
   */
  std::vector<std::pair<mochi::ActorHandle, std::string>> spawnNames;
};

/* @brief A body a PhysicsRecorder records: an actor, or a link of an articulated actor. */
struct RecordedBody {
  /* @brief Its entity path: world/<actor ID>, or world/<actor ID>/links/<nested link path>. */
  std::string entityPath;
  /* @brief The actor, or the link's articulated actor. */
  mochi::ActorHandle actor{};
  /* @brief The link, or an invalid handle for an actor. */
  mochi::ActorHandle link{};
  /* @brief The link's name, or empty for an actor. */
  std::string linkName;
};

/* Records all supported actors of a Mochi scene, as described at the top of this file.
 * The episode and scene must outlive this recorder. Record fails if a recorded actor is
 * destroyed. */
class SUPERDEX_RECORDER_API PhysicsRecorder final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(PhysicsRecorder)

 private:
  struct Link {
    Link(std::string name, TransformSeries& transformSeries);

    std::string name;
    TransformSeries& transformSeries;
  };

  struct Actor {
    Actor(
        std::string id,
        std::string dataPath,
        mochi::ActorHandle handle,
        ScalarSeries& stateSeries,
        TransformSeries& transformSeries);

    std::string id;
    std::string dataPath;
    mochi::ActorHandle handle;
    ScalarSeries& stateSeries;
    TransformSeries& transformSeries;
    std::vector<Link> links;
    mochi::DynamicArray<mochi::real> positions;
    mochi::DynamicArray<mochi::real> velocities;
    mochi::DynamicArray<mochi::real> controllerTargets;
    bool hasPoseController = false;
    std::optional<detail::LinkKinematics> linkKinematics;
    /* Rod actors: buffers for GetRodPose. */
    mochi::DynamicArray<mochi::real> displacements;
    mochi::DynamicArray<mochi::real> elementFrameAxes;
    /* Static actors: the pose last recorded. */
    std::optional<mochi::TransformRT> staticPose;
    /* Soft and rod actors. */
    DeformableMeshSeries* surfaceSeries = nullptr;
    /* Mochi queries this recorder registered on the actor; the destructor cancels them. */
    std::vector<mochi::QueryHandle> queries;
  };

 public:
  PhysicsRecorder(Episode& episode, mochi::Scene& scene, mochi::Error& error);
  PhysicsRecorder(
      Episode& episode,
      mochi::Scene& scene,
      PhysicsRecorderConfig const& config,
      mochi::Error& error);
  ~PhysicsRecorder();

  /* Records the scene at `time`. Each Record's frame must be later than the previous one's, so
   * that each frame holds one state: record each frame once, and the physics steps between frames
   * with RecordTransforms. */
  void Record(SampleTime time, mochi::Error& error);

  /* @brief Records the actors' and links' world/ transforms only, as Record does, e.g. after each
   * physics step between two Records, at the next Record's frame and the step's simulation time. */
  void RecordTransforms(SampleTime time, mochi::Error& error);

  /* @brief The bodies this recorder records, in the order it registered them: each actor, then
   * an articulated actor's links. */
  [[nodiscard]] std::vector<RecordedBody> const& GetBodies() const {
    return _bodies;
  }

 private:
  void RegisterActor(std::string id, mochi::Actor& actor, mochi::Error& error);
  void RegisterContactBody(std::string path, mochi::Actor& actor);
  void RecordContacts(SampleTime time, mochi::Error& error);
  /* Appends an articulated actor's link transforms at its joint positions. */
  void AppendLinkTransforms(Actor& registered, SampleTime time, mochi::Error& error);
  void WriteGeometry(std::string_view entityPath, mochi::Actor const& actor, mochi::Error& error);
  /* Writes an articulated actor's collision skin, if it has one, with its links' entity paths and
   * rest poses (in link order). */
  void WriteSkin(
      std::string const& entityPath,
      mochi::Actor const& actor,
      std::vector<std::string> const& linkPaths,
      mochi::Span<mochi::TransformRT const> rootFromLinksAtRest,
      mochi::Error& error);
  void
  WritePhysicalParameters(std::string_view path, mochi::Actor const& actor, mochi::Error& error);

  Episode& _episode;
  mochi::Scene& _scene;
  PhysicsRecorderConfig _config;
  double _contactRegistrationTimeSec = 0.0;
  ScalarSeries* _frameSeries = nullptr;
  ScalarSeries* _contactSeries = nullptr;
  Arrow3DSeries* _contactArrowSeries = nullptr;
  std::vector<Actor> _actors;
  std::vector<RecordedBody> _bodies;
  std::vector<ContactBody> _contactBodies;
  std::unique_ptr<ContactCollector> _contactCollector;
  ContactColumns _contactColumns;
  /* The frame of the last Record that succeeded. */
  std::optional<uint64_t> _lastFrame;
};

} // namespace superdex::recorder
