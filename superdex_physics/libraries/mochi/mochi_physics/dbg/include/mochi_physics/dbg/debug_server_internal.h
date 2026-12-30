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

#include <mochi_physics/cpp_api/mochi_debug_server.h>

#include <memory>
#include <string_view>

// Forwards
namespace mochi {
class Context;
class Scene;
} // namespace mochi

// Forwards
namespace mochi::net {
class MessageServer;
} // namespace mochi::net

namespace SReflect {
class TypeInfo;
} // namespace SReflect

namespace mochi::dbg {

/** @brief Extends DebugServer API for internal use within mochi_physics and tests.  */
class DebugServerInternal : public DebugServer {
 public:
  virtual ~DebugServerInternal() = default;

  /** @brief Start accepting in-process connections (for unit tests) */
  virtual void StartInProc() = 0;

  /// Start a loopback server for a debugger-owned process.
  virtual void StartOwned(uint16_t preferredPort) = 0;

  /**
   * @brief Override the human-readable label advertised over UDP discovery.
   *
   * @details Takes effect immediately for the current label and replaces the scene-derived
   * label on later scene changes. An empty label clears the override and restores the
   * scene-derived label. Used with environment auto-start so a launcher can find its own
   * server among several on the same host.
   */
  virtual void SetLabelOverride(std::string_view label) = 0;

  /**
   * @brief Called by @ref Context when a new scene is being added to the context.
   *
   * @note See @ref protocol::SceneAddRemove for callback restrictions.
   */
  virtual void OnAddScene(Scene* scene) = 0;

  /**
   * @brief Called by @ref Context when a scene is being removed from the context.
   *
   * @note See @ref protocol::SceneAddRemove for callback restrictions.
   */
  virtual void OnRemoveScene(Scene* scene) = 0;

  /**
   * @brief FOR UNIT TESTS ONLY: Get the internal @ref net::MessageServer so that clients can
   * connect to this server after @ref StartInProc.
   *
   * @note See @ref protocol::SceneAddRemove for restrictions on scene-add/remove notifications.
   */
  virtual net::MessageServer& GetMessageServer_ForTestingOnly() = 0;

  /**
   * @brief Supply a reflected console root for tests. The built-in scenes route remains available.
   *
   * @note Call while the server is stopped. The object and type information are borrowed and
   * must outlive the server. A null object restores the server's reflected root.
   */
  virtual void SetConsoleRoot_ForTestingOnly(void* object, SReflect::TypeInfo const& typeInfo) = 0;
};

/**
 * @brief Create a DebugServer implementation.
 *
 * @param[in] context Pointer to the context. Must remain valid for the lifetime of the debug
 * server.
 * @return A new instance of DebugServerInternal.
 */
std::unique_ptr<DebugServerInternal> CreateDebugServer(Context* context);

} // namespace mochi::dbg
