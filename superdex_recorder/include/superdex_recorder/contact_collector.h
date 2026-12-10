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

#include <superdex_recorder/export.h>

#include <mochi_core/utils/error.h>
#include <mochi_physics/cpp_api/mochi_scene.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace superdex::recorder {

/** @brief Contact points of consecutive frames in the recorded contact layout.
 * Each contact appears once, body A is the lower body index, the force acts on body A, and
 * contacts are sorted by body pair. Positions [m] and forces [N] are world-space XYZ triples. */
struct ContactColumns {
  /** @brief Number of contacts collected for each frame. */
  std::vector<uint32_t> frameLengths;
  /** @brief Indices into @ref ContactCollector::GetBodies for each contact's body A. */
  std::vector<mochi::real> bodyA;
  /** @brief Indices into @ref ContactCollector::GetBodies for each contact's body B. */
  std::vector<mochi::real> bodyB;
  /** @brief Contact positions on body A [m], XYZ per contact. */
  std::vector<mochi::real> positionA;
  /** @brief Contact positions on body B [m], XYZ per contact. */
  std::vector<mochi::real> positionB;
  /** @brief Force on body A [N], XYZ per contact. */
  std::vector<mochi::real> forceOnA;

  /** @brief Removes collected frames and values while retaining vector capacity. */
  void Clear();
};

/** @brief A scene body named by its recorded entity path. */
struct ContactBody {
  /** @brief Entity path used to sort and index contact bodies. */
  std::string path;
  /** @brief Scene actor handle whose contact points are queried. */
  mochi::ActorHandle handle;
};

/** @brief Reads current contact queries for a fixed set of bodies.
 * Bodies are indexed in path order. The scene must outlive the collector. */
class SUPERDEX_RECORDER_API ContactCollector final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(ContactCollector)

 public:
  /** @brief Sorts the supplied bodies and registers supported contact-point queries. */
  ContactCollector(mochi::Scene& scene, std::vector<ContactBody> bodies, mochi::Error& error);

  /** @brief Cancels this collector's queries on bodies that still exist. */
  ~ContactCollector();

  /** @brief Appends current contact-query results as one frame, including an empty frame.
   * Results may reflect the last integrator stage rather than the end-of-step pose; see the query
   * timing contract of mochi::Scene::Step and mochi::Scene::UpdateQueries. This does not refresh
   * queries. Fails if a queried body was destroyed or a contact refers to a body outside this set.
   */
  void Collect(ContactColumns& output, mochi::Error& error) const;

  /** @brief Returns the collector-owned bodies in contact-index order. */
  [[nodiscard]] std::vector<ContactBody> const& GetBodies() const;

 private:
  size_t FindBody(mochi::ActorHandle handle, mochi::Error& error) const;

  mochi::Scene& _scene;
  std::vector<ContactBody> _bodies;
  std::vector<mochi::QueryHandle> _queries;
  std::map<mochi::ActorHandle, size_t> _indices;
};

} // namespace superdex::recorder
