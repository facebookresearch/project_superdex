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
 * - Nested soft actors, such as soft pads on an articulated actor: root pose, the displacements of
 *   their own deformation (before skinning), and surface vertices for viewing. Mochi exposes no
 *   velocities of that deformation, so they are not recorded.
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

/** @brief Optional physics channels and actor binding names. */
struct PhysicsRecorderConfig {
  /** @brief Records world-space contact forces [N] and viewer arrows.
   * Enabling this fails for unsupported contact bodies, including soft actors; only rigid,
   * articulated and rod bodies are supported. */
  bool recordContactForces = false;
  /** @brief Arrow length per newton [m/N].
   * Must be finite and positive when contacts are enabled. */
  mochi::real contactForceVisualizationScaleMetersPerNewton = static_cast<mochi::real>(0.002);
  /** @brief Non-empty task spawn name associated with each scene actor handle.
   * Records binding names for scene rebuilding. A single-body spawn uses its spawn name as actor
   * ID; a multi-body spawn adds a dot and the runtime actor name. Slashes become dots in IDs, while
   * the stored spawn and runtime names retain their original spelling. */
  std::vector<std::pair<mochi::ActorHandle, std::string>> spawnNames;
  /** @brief Scene actor handles to omit completely from the recording (e.g. parked pooled
   * candidates). Excluded actors emit no entities, transforms, geometry, or contact bodies. */
  std::vector<mochi::ActorHandle> excludedActors;
};

/** @brief A recorded actor or articulated link. */
struct RecordedBody {
  /** @brief Viewer entity path for the actor or its nested link. */
  std::string entityPath;
  /** @brief The actor, or the link's owning articulated actor. */
  mochi::ActorHandle actor{};
  /** @brief The link, or an invalid handle for an actor. */
  mochi::ActorHandle link{};
  /** @brief The link's name, or empty for an actor. */
  std::string linkName;
};

/** @brief Records supported scene actors, their geometry and physical parameters.
 * The actor set is fixed at construction. The episode and scene must outlive this recorder;
 * @ref Record fails if a recorded actor is destroyed. */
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
    /* Rod actors: buffers for GetRodPose. Nested soft actors: displacements for GetDofValues. */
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
  /** @brief Registers the scene's current actors using default channels. */
  PhysicsRecorder(Episode& episode, mochi::Scene& scene, mochi::Error& error);

  /** @brief Registers actors and configured channels, buffering geometry and parameters.
   * Initialization failures set error; do not record with a failed recorder. */
  PhysicsRecorder(
      Episode& episode,
      mochi::Scene& scene,
      PhysicsRecorderConfig const& config,
      mochi::Error& error);

  /** @brief Cancels queries registered for actor surfaces and contacts. */
  ~PhysicsRecorder();

  /** @brief Samples the current actor state and scene's last time-step duration [s].
   * Call after the step, or once before the first step for the initial state. Frame numbers must
   * increase; use @ref RecordTransforms for visual samples between state frames. Current contact
   * queries may precede the end-of-step pose; recording does not refresh them. */
  void Record(SampleTime time, mochi::Error& error);

  /** @brief Records only actor and link transforms for viewing, not restorable state.
   * To sample between state frames, use the next @ref Record frame number and each step's
   * simulation time. Static actors are skipped after their first transform sample. */
  void RecordTransforms(SampleTime time, mochi::Error& error);

  /** @brief Returns the recorder-owned bodies in registration order: each actor followed by
   * its articulated links, if any. */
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
