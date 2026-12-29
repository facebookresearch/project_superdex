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

#include <mochi_core/mochi_platform.h>
#include <mochi_core/net/message_server.h>
#include <mochi_core/net/server_list.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/span_utils.h>
#include <mochi_core/utils/string_utils.h>
#include <mochi_debugger/lib/address.h>
#include <mochi_debugger/lib/console_utils.h>
#include <mochi_debugger/lib/debug_client.h>
#include <mochi_physics/dbg/console_path.h>
#include <mochi_physics/dbg/protocol.h>
#include <simple_reflection/simple_reflection_console.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

using namespace mochi;
using namespace mochi::dbg;

uint64_t StepProfileHistory::GetBeginSequence() const {
  return empty() ? 0 : front().sequence;
}

uint64_t StepProfileHistory::GetEndSequence() const {
  return empty() ? 0 : back().sequence + 1;
}

void StepProfileHistory::Append(DynamicArray<protocol::StepProfileData> const& profiles) {
  for (auto const& profile : profiles) {
    _profiles.push_back(profile);
  }
}

void StepProfileHistory::Trim(int maxSize) {
  int const excess = isize(_profiles) - maxSize;
  if (excess > 0) {
    _profiles.erase(_profiles.begin(), _profiles.begin() + excess);
  }
}

void StepProfileHistory::Clear() {
  _profiles.clear();
}

void DebugClient::SetPrintFunction(LogFn fn) {
  MOCHI_ASSERT(
      _socket.GetStatus() == net::SocketStatus::None,
      "You must set the print function before attempting to connect");
  _printFn = std::move(fn);
}

void DebugClient::Print(
    std::string message,
    LogChannel channel,
    char const* file,
    int line,
    bool newline) {
  if (_printFn) {
    if (newline) {
      message += '\n';
    }
    _printFn(channel, message.c_str(), file, line);
  } else {
    Log(channel, std::move(message), file, line, newline);
  }
}

void DebugClient::PrintError(std::string const& message) {
  Print(message, LogChannel::Error);
}

DebugClient::DebugClient() {
  InitProtocol();
  InitCommands();

  _socket.SetStatusCallback([this](auto status) { OnStatusChange(status); });
  _worker = std::thread([this] { ProcessQueuedCommands(); });
}

DebugClient::~DebugClient() {
  ShutDown();
}

void DebugClient::ShutDown() {
  std::call_once(_shutDownOnce, [this] {
    std::deque<std::function<void()>> dropped;
    {
      // Connect and ConnectInProc check the flag under this lock, so none can connect after it.
      // The socket is shut down under the same lock, because a running command may be
      // disconnecting it at the same time.
      std::scoped_lock lock(_connectionMutex);
      _commandQueue.Mutate([&](auto& state) {
        state.isShuttingDown = true;
        dropped.swap(state.commands);
      });
      _socket.ShutDown(); // Also cancels the request a running command may be waiting for
    }
    _commandsChanged.notify_all();
    dropped.clear(); // Outside the locks, which a command's destructor may need
    _worker.join(); // Outside the lock, which a running command may need
    Disconnect();
  });
}

void DebugClient::Connect(std::string_view address, uint16_t port) {
  std::scoped_lock lock(_connectionMutex);
  if (_commandQueue.Read([](auto const& state) { return state.isShuttingDown; })) {
    return;
  }
  DisconnectLocked();
  _socket.Connect(address, port);
}

void DebugClient::ConnectInProc(net::MessageServer& server) {
  std::scoped_lock lock(_connectionMutex);
  if (_commandQueue.Read([](auto const& state) { return state.isShuttingDown; })) {
    return;
  }
  DisconnectLocked();
  _isInProc = true; // Remember that we are using an in-process connection.
  _socket.ConnectInProc(server);
}

void DebugClient::Disconnect() {
  std::scoped_lock lock(_connectionMutex);
  DisconnectLocked();
}

void DebugClient::DisconnectLocked() {
  _socket.Disconnect();
  _isInProc = false;

  // An explicit disconnect may not emit a Lost status change, so reset per-connection state here.
  ResetConnectionState();
}

uint64_t DebugClient::GetVersion() const {
  return _protocolVersion;
}

net::SocketStatus DebugClient::GetStatus() const {
  auto const status = _socket.GetStatus();
  if (status == net::SocketStatus::Connected && !_isFullyConnected.load()) {
    // The socket is up but the handshake is not complete yet.
    return net::SocketStatus::Pending;
  }
  return status;
}

void DebugClient::GetAddress(std::string& outAddress, uint16_t& outPort) const {
  _socket.GetAddress(outAddress, outPort);
}

void DebugClient::GetSceneList(DynamicArray<SceneInfo>& out) const {
  _state.Read([&](auto& state) {
    out = state.scenes; // copy
  });
}

bool DebugClient::Send(net::Message const& msg) {
  return _socket.Send(msg);
}

void DebugClient::OnStatusChange(net::SocketStatus status) {
  if (status == net::SocketStatus::Lost) {
    Print("Disconnected");
    ResetConnectionState();
  }
}

void DebugClient::ResetConnectionState() {
  _state.Mutate([&](auto& state) {
    // _isFullyConnected is modified while _state is locked to keep things in sync.
    _isFullyConnected = false;
    ++state.connectionGeneration;

    state.scenes.clear();
    state.coordinateSpace.reset();
    state.selectedScene = {};
    state.meshCache.clear();
    if (state.syncData != SceneSyncData{}) {
      state.syncData = {};
      state.syncData.counter = ++state.syncCounter; // Indicates it was changed
    }
    state.sleepParams.reset();
    state.profileHistory.Clear();

    // Keep settings: it is a user preference that persists across connections.
  });
}

static protocol::CommandReply CommandError(std::string_view error) {
  protocol::CommandReply result;
  result.error = error;
  return result;
}

DebugClient::ConsoleCommandResult DebugClient::CommandOutput(std::string_view output) {
  ConsoleCommandResult result;
  result.reply.output = output;
  result.presentation = ConsoleCommandResult::Presentation::Text;
  return result;
}

void DebugClient::QueueCommand(std::string_view str) {
  QueueCommand([this, command = std::string{str}] { PrintCommandResult(ExecuteCommand(command)); });
}

protocol::CommandReply DebugClient::ExecuteCommandAndWait(std::string_view command) {
  MOCHI_ASSERT(
      std::this_thread::get_id() != _worker.get_id(), "A queued task cannot wait for itself");
  auto task = std::make_shared<std::packaged_task<protocol::CommandReply()>>(
      [this, text = std::string(command)] {
        auto result = ExecuteCommand(text);
        using Presentation = ConsoleCommandResult::Presentation;
        if (result.presentation == Presentation::Text) {
          result.reply.output = SReflect::ToJsonString(result.reply.output, false);
        }
        return std::move(result.reply);
      });
  auto result = task->get_future();
  QueueCommand([task = std::move(task)] { (*task)(); });
  return result.get();
}

void DebugClient::QueueCommand(std::function<void()> fn) {
  MOCHI_ASSERT_VERBOSE(fn, "Null task");
  _commandQueue.Mutate([&](auto& state) {
    if (state.isShuttingDown) {
      return;
    }
    state.commands.push_back(std::move(fn));
  });
  _commandsChanged.notify_all();
}

void DebugClient::WaitForQueuedCommands() {
  MOCHI_ASSERT(
      std::this_thread::get_id() != _worker.get_id(), "A queued task cannot wait for itself");
  auto completed = std::make_shared<std::promise<void>>();
  auto ready = completed->get_future();
  QueueCommand([completed = std::move(completed)] { completed->set_value(); });
  ready.wait(); // A discarded completion command makes the future ready with a broken promise
}

void DebugClient::ProcessQueuedCommands() {
  for (;;) {
    auto command = _commandQueue.MutateWithLock(
        [&](auto& lock, auto& state) -> std::optional<std::function<void()>> {
          _commandsChanged.wait(
              lock, [&] { return state.isShuttingDown || !state.commands.empty(); });
          if (state.isShuttingDown) {
            return std::nullopt;
          }
          auto next = std::move(state.commands.front());
          state.commands.pop_front();
          return next;
        });
    if (!command) {
      return;
    }
    try {
      (*command)();
    } catch (std::exception const& e) {
      PrintError(Format("Exception: %s", e.what()));
    } catch (...) {
      PrintError("Unknown exception");
    }
  }
}

DebugClient::ConsoleCommandResult DebugClient::ExecuteCommand(std::string_view str) {
  std::string error;
  size_t errorOffset = 0;
  DynamicArray<std::string> tokens;
  for (auto& token : SReflect::detail::ConsoleTokenize(str, error, &errorOffset)) {
    tokens.push_back(std::move(token.text));
  }
  if (!error.empty()) {
    // NOLINTNEXTLINE(facebook-hte-DetailCall): Share the reflection console's caret diagnostics.
    return {.reply = CommandError(SReflect::detail::FormatConsoleError(error, str, errorOffset))};
  }
  if (tokens.empty()) {
    return {};
  }

  // The server interprets commands that have no client-side handler.
  auto const it = _commands.find(tokens[0]);
  if (it == _commands.end()) {
    return {.reply = ExecuteRemoteCommandAndWait(str)};
  }

  auto const& cmd = it->second;
  if (cmd.numArgsAllowed >= 0 && cmd.numArgsAllowed != isize(tokens) - 1) {
    return {.reply = CommandError("Invalid number of arguments")};
  }
  return cmd.fn(tokens);
}

bool DebugClient::IsConnected() const {
  return GetStatus() == net::SocketStatus::Connected;
}

protocol::CommandReply DebugClient::ExecuteRemoteCommandAndWait(std::string_view command) {
  MOCHI_ASSERT(
      std::this_thread::get_id() == _worker.get_id(),
      "Remote commands must run on the command worker");
  auto const status = GetStatus();
  if (status != net::SocketStatus::Connected) {
    return CommandError(
        status == net::SocketStatus::Lost ? "Disconnected from the target" : "No connection");
  }
  Error error;
  protocol::CommandRequest request;
  request.command = command;
  request.workingDirectory = GetWorkingDirectory();

  double const timeout =
      _state.Read([](auto const& state) { return state.settings.commandTimeout; });
  auto reply = SendAndAwaitReply(std::move(request), timeout, error);
  if (!error.IsOK()) {
    if (_socket.GetStatus() == net::SocketStatus::Lost) {
      return CommandError("Disconnected from the target");
    }
    return CommandError(Format("No reply from the server: %s", error.GetDescription()));
  }
  return reply;
}

// Find a scene by handle. Return index or -1 if not found.
static int FindSceneIndex(Span<SceneInfo const> scenes, SceneHandle handle) {
  for (int i = 0; i < isize(scenes); ++i) {
    if (scenes[i].handle == handle) {
      return i;
    }
  }
  return -1;
}

static protocol::DbgDrawFeatures ReconcileDebugDrawFeatures(
    protocol::DbgDrawFeatures newState,
    protocol::DbgDrawFeatures const& oldState) {
  newState.masterEnabled = oldState.masterEnabled;
  for (auto& newFeature : newState.features) {
    auto const* oldFeature =
        std::ranges::find(oldState.features, newFeature.name, &protocol::DbgDrawFeature::name);
    newFeature.enabled = oldFeature != oldState.features.end() ? oldFeature->enabled : false;
  }
  return newState;
}

void DebugClient::InitProtocol() {
  _socket.Register<protocol::AutoCompleteReply>();
  _socket.Register<protocol::AutoCompleteRequest>();
  _socket.Register<protocol::CommandReply>();
  _socket.Register<protocol::CommandRequest>();
  _socket.Register<protocol::DebugDrawReply>(
      [this](auto&& msg) { OnDebugDrawReply(std::forward<decltype(msg)>(msg)); });
  _socket.Register<protocol::DebugDrawRequest>();
  _socket.Register<protocol::LogMessage>(
      [this](auto&& msg) { OnLogMessage(std::forward<decltype(msg)>(msg)); });
  _socket.Register<protocol::SceneAddRemove>(
      [this](auto&& msg) { OnSceneAddRemove(std::forward<decltype(msg)>(msg)); });
  _socket.Register<protocol::SceneSettingsReply>(
      [this](auto&& msg) { OnSceneSettingsReply(std::forward<decltype(msg)>(msg)); });
  _socket.Register<protocol::SceneSettingsRequest>();
  _socket.Register<protocol::SceneStepReply>(
      [this](auto&& msg) { OnSceneStepReply(std::forward<decltype(msg)>(msg)); });
  _socket.Register<protocol::SceneStepRequest>();
  _socket.Register<protocol::SceneSyncReply>(
      [this](auto&& msg) { OnSceneSyncReply(std::forward<decltype(msg)>(msg)); });
  _socket.Register<protocol::SceneSyncRequest>();
  _socket.Register<protocol::SleepParamsReply>(
      [this](auto&& msg) { OnSleepParamsReply(std::forward<decltype(msg)>(msg)); });
  _socket.Register<protocol::SleepParamsRequest>();
  _socket.Register<protocol::CoordinateSpaceMessage>([this](auto&& msg) {
    Error error;
    msg.space.Validate(error);
    if (!error.IsOK()) {
      MOCHI_LOG_WARNING(
          "Invalid coordinate space convention received from the server: %s",
          error.GetDescription());
      return;
    }
    _state.Mutate([&](auto& state) { state.coordinateSpace = msg.space; });
  });
  _socket.Register<protocol::WelcomeMessage>(
      [this](auto&& msg) { OnWelcomeMessage(std::forward<decltype(msg)>(msg)); });

  // Set version so connection will be refused if the server does not register exactly the
  // same collection of messages.
  _protocolVersion = _socket.CalcProtocolVersionHash();
  _socket.SetVersion(_protocolVersion);
}

void DebugClient::OnWelcomeMessage(protocol::WelcomeMessage&& msg) {
  auto const& scenes = msg.scenes;
  if (scenes.handles.size() != scenes.names.size()) {
    MOCHI_ASSERT(false, "Invalid WelcomeMessage received from server. Scene array size mismatch.");
    return;
  }

  bool const isFirstWelcome = _state.Mutate([&](auto& state) {
    ++state.connectionGeneration;
    // The server sends exactly one WelcomeMessage per connection. It includes information about
    // current scenes, so the client can join in progress. After this point, scenes are tracked
    // individually via SceneAddRemove.
    if (_isFullyConnected) {
      return false;
    }

    MOCHI_ASSERT_VERBOSE(
        state.scenes.empty(), "We should not track scenes until the WelcomeMessage arrives.");
    state.debugDraw = ReconcileDebugDrawFeatures(std::move(msg.debugDraw), state.debugDraw);
    state.scenes.reserve(scenes.handles.size());
    for (int i = 0; i < isize(scenes.handles); ++i) {
      // Store information about the scene
      SceneInfo info;
      info.handle = scenes.handles[i];
      info.name = scenes.names[i];
      state.scenes.emplace_back(std::move(info));

      // Scenes start paused on the server. Update the remote StepMode if necessary.
      if (state.stepMode != StepMode::Pause) {
        protocol::SceneStepRequest req;
        req.scene = scenes.handles[i];
        req.mode = state.stepMode;
        Send(req);
      }
    }

    // Maybe auto-select a scene.
    SetSelectedScene(
        state,
        state.settings.autoSelectScene ? FindAutoSelectableScene(state.scenes) : SceneHandle{});
    return true;
  });

  if (!isFirstWelcome) {
    MOCHI_LOG_WARNING("Redundant WelcomeMessage received from the server. Ignoring.");
    return;
  }

  // Print a message now that this client is considered to be fully connected.
  std::string address;
  uint16_t port = 0;
  _socket.GetAddress(address, port);
  if (address.empty()) {
    Print("Connected to in-process server");
  } else {
    Print(Format("Connected to %s:%u", address.c_str(), port));
  }

  _isFullyConnected = true;
}

void DebugClient::OnSceneAddRemove(protocol::SceneAddRemove&& msg) {
  _state.Mutate([&](auto& state) {
    // Ignore deltas until the WelcomeMessage arrives. Pre-welcome deltas are already
    // reflected in the snapshot (which the server takes, in lock order, after them).
    if (!_isFullyConnected) {
      return;
    }

    int sceneIndex = FindSceneIndex(state.scenes, msg.scene);
    if (msg.wasAdded) {
      if (sceneIndex >= 0) {
        MOCHI_ASSERT_VERBOSE(
            false, "Redundant SceneAddRemove message received from server. Scene already added.");
        return;
      }

      // Scenes start paused on the server. Update the remote StepMode if necessary.
      if (state.stepMode != StepMode::Pause) {
        protocol::SceneStepRequest req;
        req.scene = msg.scene;
        req.mode = state.stepMode;
        Send(req);
      }

      bool const hadSelectableScene = FindAutoSelectableScene(state.scenes).IsValid();

      SceneInfo info;
      info.handle = msg.scene;
      info.name = msg.name;
      state.scenes.emplace_back(std::move(info));

      // If there is no current selection and this is the first auto-selectable scene,
      // then select it now.
      if (state.settings.autoSelectScene && !state.selectedScene.IsValid() && !hadSelectableScene &&
          IsAutoSelectableScene(state.scenes.back())) {
        SetSelectedScene(state, msg.scene);
      }
    } else {
      if (sceneIndex >= 0) {
        state.scenes.erase(state.scenes.begin() + sceneIndex);
      } else {
        MOCHI_ASSERT_VERBOSE(
            false, "Redundant SceneAddRemove message received from server. Scene already removed.");
      }

      // Deselect the scene and maybe select another one.
      if (msg.scene == state.selectedScene) {
        SetSelectedScene(
            state,
            state.settings.autoSelectScene ? FindAutoSelectableScene(state.scenes) : SceneHandle{});
      }
    }
  });
}

// Receive incoming data from SceneSyncReply to update our local mesh cache.
void DebugClient::UpdateActorMeshes(
    protocol::SceneSyncReply const& reply,
    std::unordered_map<ActorHandle, MeshInfo>& meshCache,
    DynamicArray<MeshSyncDataView>& outActorMeshes) {
  // All three data fields are required
  MOCHI_ASSERT_VERBOSE(reply.actors && reply.meshData && reply.actorMeshRanges);

  auto const& actors = *reply.actors;
  auto const& actorMeshRanges = *reply.actorMeshRanges;
  auto const& meshData = *reply.meshData;
  int const numActors = isize(actors);
  MOCHI_ASSERT_VERBOSE(isize(actorMeshRanges) == numActors, "Size mismatch");

  // Clear previous view of meshes
  outActorMeshes.clear();

  // Unmark all meshes in the cache
  for (auto&& [handle, info] : meshCache) {
    info.visited = false;
  }

  // Update the cache from this reply, tracking which actors were present.
  for (int i = 0; i < numActors; ++i) {
    auto const& actor = actors[i];
    Int2 const& coordinatesRange = actorMeshRanges[i].coordinatesRange;
    Int2 const& connectivityRange = actorMeshRanges[i].connectivityRange;
    int const coordinatesSize = coordinatesRange[1] - coordinatesRange[0];
    int const connectivitySize = connectivityRange[1] - connectivityRange[0];

    // Validation
    MOCHI_ASSERT_VERBOSE(
        (coordinatesSize >= 0) && (coordinatesSize % 3 == 0), "Expected 3 per vertex");
    MOCHI_ASSERT_VERBOSE(
        (connectivitySize >= 0) && (connectivitySize % 3 == 0), "Expected 3 per triangle");
    MOCHI_ASSERT_VERBOSE(
        (coordinatesRange[0] >= 0) && (coordinatesRange[1] <= isize(meshData.coordinates)),
        "Range out-of-bounds");
    MOCHI_ASSERT_VERBOSE(
        (connectivityRange[0] >= 0) && (connectivityRange[1] <= isize(meshData.connectivity)),
        "Range out-of-bounds");

    // Find or insert in cache
    auto& entry = meshCache[actor.handle];
    entry.visited = true;

    // Clear old mesh data if the version counter has changed.
    if (entry.versionCounter != reply.meshVersionCounter) {
      entry.mesh.coordinates.clear();
      entry.mesh.connectivity.clear();
      entry.versionCounter = reply.meshVersionCounter;
    }

    // Copy new mesh data
    if (coordinatesSize > 0) {
      entry.mesh.coordinates.assign(
          meshData.coordinates.begin() + coordinatesRange[0],
          meshData.coordinates.begin() + coordinatesRange[1]);
    }
    if (connectivitySize > 0) {
      entry.mesh.connectivity.assign(
          meshData.connectivity.begin() + connectivityRange[0],
          meshData.connectivity.begin() + connectivityRange[1]);

#if MOCHI_ASSERT_VERBOSE_ENABLED
      auto const [min, max] = MinMax(MakeConstSpan(entry.mesh.connectivity));
      int const numCoords = isize(entry.mesh.coordinates) / 3;
      MOCHI_ASSERT_VERBOSE(min >= 0 && max < numCoords, "Vertex index out-of-range");
#endif
    }

    // Add an entry to the actorMeshes array (1:1 with actors)
    MeshSyncDataView view;
    if (!entry.mesh.coordinates.empty() && !entry.mesh.connectivity.empty()) {
      view.coordinates = MakeConstSpan(entry.mesh.coordinates);
      view.connectivity = MakeConstSpan(entry.mesh.connectivity);
      view.versionCounter = entry.versionCounter;
    }
    outActorMeshes.push_back(view);
  }

  // Prune cache entries for actors that were not present in this reply (no longer in the scene).
  std::erase_if(meshCache, [](auto const& kv) { return !kv.second.visited; });
}

void DebugClient::OnSceneStepReply(protocol::SceneStepReply&& reply) {
  if (!reply.error.empty()) {
    Print(Format("Scene step request failed: %s", reply.error.c_str()), LogChannel::Warning);
  }
}

void DebugClient::OnSceneSyncReply(protocol::SceneSyncReply&& reply) {
  _state.Mutate([&](auto& state) {
    // Ignore replies for a scene that is no longer selected (stale or from another scene).
    if (reply.scene != state.selectedScene) {
      return;
    }

    // If syncing is disabled, ignore any in-flight replies that arrive after the disable request
    // was sent. This prevents resurrecting data that was just cleared in SetSceneSyncParams.
    if (!state.settings.sync.enabled) {
      return;
    }

    bool hasDataChanged = false;

    // Filter by the current params so the cached copy stays consistent with them, even if an
    // in-flight reply predates a params change.
    if (state.settings.sync.syncActors && reply.actors) {
      // Update our local mesh cache with new data from this reply
      if (state.settings.sync.syncMeshes && reply.meshData && reply.actorMeshRanges) {
        UpdateActorMeshes(reply, state.meshCache, state.syncData.actorMeshes);
      } else {
        state.syncData.actorMeshes.clear();
      }

      state.syncData.actors = std::move(*reply.actors);
      hasDataChanged = true;
    }

    if (state.settings.sync.syncDebugDraw && reply.debugDraw) {
      state.syncData.debugDraw = std::move(*reply.debugDraw);
      hasDataChanged = true;
    }

    if (state.settings.sync.syncPerformance && reply.performance) {
      state.profileHistory.Append(*reply.performance);
      state.profileHistory.Trim(state.settings.maxProfileHistory);
    }
    if (hasDataChanged) {
      state.syncData.counter = ++state.syncCounter;
    }
  });
}

void DebugClient::SelectScene(SceneHandle handle) {
  _state.Mutate([&](auto& state) { SetSelectedScene(state, handle); });
}

SceneHandle DebugClient::GetSelectedScene() const {
  return _state.Read(&State::selectedScene);
}

std::optional<CoordinateSpace> DebugClient::GetCoordinateSpace() const {
  return _state.Read(&State::coordinateSpace);
}

void DebugClient::ClearProfileHistory() {
  _state.Mutate([](auto& state) { state.profileHistory.Clear(); });
}

void DebugClient::SetSceneSyncParams(State& state, SceneSyncParams const& params) {
  auto newParams = params;
  newParams.syncInterval = Max(0.0f, newParams.syncInterval); // clamp
  if (state.settings.sync == newParams) {
    return; // No change
  }

  // Clear cached data for any category that is being turned off, immediately.
  bool hasDataChanged = false;
  if (!newParams.enabled || !newParams.syncActors) {
    if (!state.syncData.actors.empty()) {
      state.syncData.actors.clear();
      hasDataChanged = true;
    }
  }
  if (!newParams.enabled || !newParams.syncDebugDraw) {
    if (state.syncData.debugDraw != protocol::DbgDrawData{}) {
      state.syncData.debugDraw = {};
      hasDataChanged = true;
    }
  }
  if (!newParams.enabled || !newParams.syncActors || !newParams.syncMeshes) {
    if (!state.syncData.actorMeshes.empty()) {
      state.syncData.actorMeshes.clear();
      hasDataChanged = true;
    }
  }
  if (hasDataChanged) {
    state.syncData.counter = ++state.syncCounter;
  }

  MOCHI_ASSERT_VERBOSE(
      state.syncData.actorMeshes.empty() ||
          state.syncData.actorMeshes.size() == state.syncData.actors.size(),
      "Size mismatch");

  // Store new parameters
  state.settings.sync = newParams;

  // Update syncing
  if (state.selectedScene.IsValid()) {
    Send(MakeSyncRequest(state));
  }
}

DebugClientSettings DebugClient::GetSettings() const {
  return _state.Read(&State::settings);
}

void DebugClient::SetSettings(DebugClientSettings const& settings) {
  _state.Mutate([&](auto& state) {
    SetSceneSyncParams(state, settings.sync);

    // Send only the changed scene settings to the selected scene.
    SceneSettings const& oldScene = state.settings.scene;
    SceneSettings const& newScene = settings.scene;
    if (state.selectedScene.IsValid() && oldScene != newScene) {
      protocol::SceneSettingsRequest req;
      req.scene = state.selectedScene;
      if (oldScene.forceSingleThreaded != newScene.forceSingleThreaded) {
        req.forceSingleThreaded = newScene.forceSingleThreaded;
      }
      if (oldScene.forceSingleIsland != newScene.forceSingleIsland) {
        req.forceSingleIsland = newScene.forceSingleIsland;
      }
      Send(req);
    }

    // Store settings except for SceneSyncParams, which SetSceneSyncParams has already stored.
    auto sync = state.settings.sync;
    state.settings = settings;
    state.settings.sync = sync;
    state.settings.maxProfileHistory = Max(0, settings.maxProfileHistory);
    state.profileHistory.Trim(state.settings.maxProfileHistory);
  });
}

protocol::SceneSyncRequest DebugClient::MakeSyncRequest(State const& state) {
  auto const& sync = state.settings.sync;
  protocol::SceneSyncRequest req;
  req.scene = state.selectedScene;
  req.enableAutoSync = sync.enabled;
  // A request that disables syncing asks for no data, so that its reply has nothing to apply if it
  // arrives after syncing is enabled again.
  if (sync.enabled) {
    req.syncInterval = sync.syncInterval;
    req.syncActors = sync.syncActors;
    req.syncDebugDraw = sync.syncDebugDraw;
    req.syncMeshes = sync.syncActors && sync.syncMeshes;
    req.useVisualMesh = sync.useVisualMesh;
    req.syncPerformance = sync.syncPerformance;
  }
  return req;
}

bool DebugClient::IsAutoSelectableScene(SceneInfo const& scene) {
  // By convention, we do not auto-select scenes with a leading underscore in the
  // name. These scenes are used for implementation details such as IK scenes, or
  // editor staging scenes.
  return scene.handle.IsValid() && !scene.name.starts_with("_");
}

SceneHandle DebugClient::FindAutoSelectableScene(Span<SceneInfo const> scenes) {
  // Pick a scene from the list to select. If there are multiple valid candidates, then pick the one
  // with the greatest handle value. This will be the scene that was created most recently since
  // handle values are assigned sequentially.
  SceneHandle best;
  for (SceneInfo const& scene : scenes) {
    if (IsAutoSelectableScene(scene) && (scene.handle.value > best.value)) {
      best = scene.handle;
    }
  }
  return best;
}

void DebugClient::SetSelectedScene(State& state, SceneHandle handle) {
  SceneHandle newSelection;
  if (FindSceneIndex(state.scenes, handle) >= 0) {
    newSelection = handle;
  }

  if (newSelection == state.selectedScene) {
    return; // No change
  }

  SceneHandle const prevSelection = state.selectedScene;
  bool const prevSceneExists = FindSceneIndex(state.scenes, prevSelection) >= 0;
  state.selectedScene = newSelection;

  // Debug draw follows the selection: stop the previous scene and apply the client's complete
  // state to the new one, including an all-disabled state.
  if (prevSceneExists) {
    protocol::DebugDrawRequest req;
    req.scene = prevSelection;
    req.featureEnable.resize(state.debugDraw.features.size(), false);
    Send(req);
  }
  if (newSelection.IsValid()) {
    Send(MakeDebugDrawRequest(state));
  }

  // Scene settings follow the selection too: release the previous scene's overrides and apply the
  // client's settings to the new one.
  if (prevSceneExists) {
    Send(MakeSceneSettingsRequest(prevSelection, SceneSettings{}));
  }
  if (newSelection.IsValid()) {
    Send(MakeSceneSettingsRequest(newSelection, state.settings.scene));
  }

  if (state.settings.sync.enabled) {
    // Stop syncing the previous scene (if any)
    if (prevSceneExists) {
      protocol::SceneSyncRequest req;
      req.scene = prevSelection;
      req.enableAutoSync = false;
      Send(req);
    }

    // Start syncing the new scene (if any)
    if (newSelection.IsValid()) {
      Send(MakeSyncRequest(state));
    }
  }

  state.meshCache.clear();
  state.profileHistory.Clear();
  state.syncData = {};
  state.syncData.scene = newSelection;
  state.syncData.counter = ++state.syncCounter;

  // Read the sleep params of the new scene. They may differ between scenes.
  state.sleepParams.reset();
  if (newSelection.IsValid()) {
    protocol::SleepParamsRequest req;
    req.scene = newSelection;
    Send(req);
  }
}

void DebugClient::GetSceneSyncData(std::function<void(SceneSyncData const& data)> const& fn) const {
  MOCHI_ASSERT_VERBOSE(fn);
  _state.Read([&](auto const& state) { fn(state.syncData); });
}

void DebugClient::SetSceneStepMode(StepMode mode) {
  _state.Mutate([&](auto& state) { SetSceneStepMode(state, mode); });
}

void DebugClient::SetSceneStepMode(State& state, StepMode mode) {
  if (state.stepMode == mode) {
    return; // No change
  }
  state.stepMode = mode;
  for (auto const& scene : state.scenes) {
    protocol::SceneStepRequest req;
    req.scene = scene.handle;
    req.mode = mode;
    Send(req);
  }
}

StepMode DebugClient::GetSceneStepMode() const {
  return _state.Read(&State::stepMode);
}

void DebugClient::StepScene() {
  _state.Mutate([&](auto& state) {
    // Pause first
    SetSceneStepMode(state, StepMode::Pause);

    // Then send a message to the selected scene (only)
    if (FindSceneIndex(state.scenes, state.selectedScene) >= 0) {
      protocol::SceneStepRequest req;
      req.scene = state.selectedScene;
      req.stepForward = true;
      Send(req);
    }
  });
}

void DebugClient::RestoreSceneState() {
  _state.Read([&](auto const& state) {
    if (FindSceneIndex(state.scenes, state.selectedScene) >= 0) {
      protocol::SceneStepRequest req;
      req.scene = state.selectedScene;
      req.restoreInitialState = true;
      Send(req);
    }
  });
}

DynamicArray<protocol::DbgDrawFeature> DebugClient::GetDebugDrawFeatures() const {
  return _state.Read([](auto const& state) { return state.debugDraw.features; });
}

bool DebugClient::IsDebugDrawEnabled() const {
  return _state.Read([](auto const& state) { return state.debugDraw.masterEnabled; });
}

protocol::DebugDrawRequest DebugClient::MakeDebugDrawRequest(State const& state) {
  protocol::DebugDrawRequest req;
  req.scene = state.selectedScene;
  req.masterEnable = state.debugDraw.masterEnabled;
  req.featureEnable.reserve(state.debugDraw.features.size());
  for (auto const& feature : state.debugDraw.features) {
    req.featureEnable.push_back(feature.enabled);
  }
  return req;
}

protocol::SceneSettingsRequest DebugClient::MakeSceneSettingsRequest(
    SceneHandle scene,
    SceneSettings const& settings) {
  protocol::SceneSettingsRequest req;
  req.scene = scene;
  req.forceSingleThreaded = settings.forceSingleThreaded;
  req.forceSingleIsland = settings.forceSingleIsland;
  return req;
}

void DebugClient::OnSceneSettingsReply(protocol::SceneSettingsReply&& reply) {
  if (!reply.error.empty()) {
    Print(Format("Scene settings request failed: %s", reply.error.c_str()), LogChannel::Warning);
  }
}

void DebugClient::EnableDebugDraw(bool enable) {
  _state.Mutate([&](auto& state) {
    if (state.debugDraw.masterEnabled == enable) {
      return; // No change
    }
    state.debugDraw.masterEnabled = enable;
    if (state.selectedScene.IsValid()) {
      Send(MakeDebugDrawRequest(state));
    }
  });
}

void DebugClient::EnableDebugDrawFeature(std::string_view featureName, bool enable) {
  _state.Mutate([&](auto& state) {
    for (auto& feature : state.debugDraw.features) {
      if (feature.name == featureName) {
        bool const enableMaster = enable && !state.debugDraw.masterEnabled;
        if ((feature.enabled == enable) && !enableMaster) {
          return; // No change
        }
        feature.enabled = enable;
        if (enableMaster) {
          state.debugDraw.masterEnabled = true;
        }
        if (state.selectedScene.IsValid()) {
          Send(MakeDebugDrawRequest(state));
        }
        return;
      }
    }
  });
}

void DebugClient::OnDebugDrawReply(protocol::DebugDrawReply&& reply) {
  if (!reply.error.empty()) {
    Print(Format("Debug draw request failed: %s", reply.error.c_str()), LogChannel::Warning);
  }
}

std::optional<SleepParams> DebugClient::GetSleepParams() const {
  return _state.Read(&State::sleepParams);
}

void DebugClient::SetSleepParams(SleepParams const& params) {
  _state.Mutate([&](auto& state) {
    if (!state.sleepParams) {
      return; // Not received from the server yet
    }
    if (*state.sleepParams == params) {
      return; // No change
    }
    state.sleepParams = params;
    protocol::SleepParamsRequest req;
    req.scene = state.selectedScene;
    req.params = params;
    Send(req);
  });
}

void DebugClient::OnSleepParamsReply(protocol::SleepParamsReply&& reply) {
  if (!reply.error.empty()) {
    Print(Format("Sleep params request failed: %s", reply.error.c_str()), LogChannel::Warning);
  }
  _state.Mutate([&](auto& state) {
    // Only the first reply after selecting a scene is used. After that, the client's copy is
    // authoritative, so later replies cannot make the UI jump back to an older value.
    if (reply.scene == state.selectedScene && !state.sleepParams) {
      state.sleepParams = reply.params;
    }
  });
}

void DebugClient::OnLogMessage(protocol::LogMessage&& msg) {
  // If there is no user-installed print function and we are connected to an in-proc server,
  // then do not print anything. It has already been printed by the server, in the same process.
  if (_isInProc && !_printFn) {
    return;
  }

  // The message already ends with a newline, so don't add a redundant one.
  Print(
      std::string{msg.message},
      msg.channel,
      msg.file.c_str(),
      msg.line,
      /*newline*/ false);
}

static std::string_view ConsoleHelp();

void DebugClient::InitCommands() {
  // Register each command that will be handled on this client. Others will be forwarded to the
  // server directly. numArgsAllowed == -1 means "any number".
  auto addCommand =
      [this](std::string const& name, int numArgsAllowed, CommandFn fn, bool takesPath = false) {
        auto& cmd = _commands[name];
        cmd.fn = std::move(fn);
        cmd.numArgsAllowed = numArgsAllowed;
        cmd.takesPath = takesPath;
      };
  addCommand("connect", -1, [this](auto tokens) { return CmdConnect(tokens.subspan(1)); });
  addCommand("disconnect", 0, [this](auto) {
    Disconnect();
    return ConsoleCommandResult{};
  });
  addCommand("echo", -1, [](auto tokens) { return CommandOutput(Join(tokens.subspan(1), " ")); });
  addCommand("help", -1, [](auto) { return CommandOutput(ConsoleHelp()); });
  addCommand("cd", 1, [this](auto tokens) { return CmdCd(tokens.subspan(1)); }, /*takesPath*/ true);
  addCommand("pwd", 0, [this](auto) { return CommandOutput(GetWorkingDirectory()); });
  addCommand(
      "ls", -1, [this](auto tokens) { return CmdLs(tokens.subspan(1)); }, /*takesPath*/ true);
  addCommand("ping", 0, [this](auto) { return CmdPing(); });
  addCommand("servers", 0, [this](auto) { return CommandOutput(ListServers()); });
  addCommand("quit", -1, [this](auto) {
    CmdQuit();
    return ConsoleCommandResult{};
  });
}

bool DebugClient::WasExitRequested() const {
  return _state.Read(&State::exitRequested);
}

std::string DebugClient::GetWorkingDirectory() const {
  return _state.Read(&State::cmdPath);
}

uint64_t DebugClient::GetConnectionGeneration() const {
  return _state.Read(&State::connectionGeneration);
}

ConsoleCommandKind DebugClient::GetCommandKind(std::string_view word) const {
  auto const it = _commands.find(std::string{word});
  if (it == _commands.end()) {
    return ConsoleCommandKind::Remote;
  }
  return it->second.takesPath ? ConsoleCommandKind::LocalWithPath : ConsoleCommandKind::Local;
}

std::string DebugClient::GetCommandPrompt() const {
  return GetWorkingDirectory();
}

void DebugClient::SetConsoleLineWidth(size_t width) {
  _state.Mutate([&](auto& state) { state.consoleLineWidth = width; });
}

DebugClient::ConsoleCommandResult DebugClient::CmdCd(Span<std::string const> args) {
  std::string const cwd = GetWorkingDirectory();
  std::string path;
  std::string error;
  size_t errorOffset = 0;
  if (!ResolveConsolePath(cwd, args[0], path, error, errorOffset)) {
    return {
        .reply = CommandError(
            SReflect::detail::FormatConsoleError(
                error, "cd", {args.data(), args.size()}, 1, errorOffset))};
  }
  // Changing to an ancestor needs no remote validation.
  if (path != "/" && !cwd.starts_with(path + "/")) {
    auto reply = ExecuteRemoteCommandAndWait("ls " + SReflect::ToJsonString(path, false));
    if (!reply.error.empty()) {
      return {.reply = std::move(reply)};
    }
  }
  _state.Mutate([&](auto& state) { state.cmdPath = std::move(path); });
  return {};
}

DebugClient::ConsoleCommandResult DebugClient::CmdLs(Span<std::string const> args) {
  bool detailed = false;
  bool options = true;
  std::string const* path = nullptr;
  for (auto const& arg : args) {
    if (options && arg == "--") {
      options = false;
      continue;
    }
    if (options && arg.size() > 1 && arg[0] == '-') {
      for (char flag : std::string_view{arg}.substr(1)) {
        switch (flag) {
          case 'l':
            detailed = true;
            break;
          default:
            return {.reply = CommandError("Usage: ls [<path>] [-l]")};
        }
      }
    } else if (path == nullptr) {
      path = &arg;
    } else {
      return {.reply = CommandError("Usage: ls [<path>] [-l]")};
    }
  }
  std::string command = "ls";
  if (path != nullptr) {
    command += " " + SReflect::ToJsonString(*path, false);
  }
  return {.reply = ExecuteRemoteCommandAndWait(command), .showListingTypes = detailed};
}

void DebugClient::PrintCommandResult(ConsoleCommandResult const& result) {
  using Presentation = ConsoleCommandResult::Presentation;
  auto const& reply = result.reply;
  if (reply.listing && !reply.listing->empty()) {
    ConsoleFormatParams params;
    params._showTypes = result.showListingTypes;
    params._maxLineWidth = result.showListingTypes ? 0 : _state.Read(&State::consoleLineWidth);
    Print(FormatConsoleList(*reply.listing, params) + "\n");
  } else if (!reply.output.empty() || result.presentation == Presentation::Text) {
    Print(std::string{reply.output});
  }
  if (!reply.error.empty()) {
    PrintError(std::string{reply.error});
  }
}

static std::string_view ConsoleHelp() {
  return R"(Inspect and modify simulation state in the connected application while it runs:
call methods, tune parameters live, pause and step scenes, and more.

Like a debugger, this can change state in ways the application doesn't expect,
which may cause it to malfunction or crash. What the console exposes is not part
of the public API and can change without notice, so use it for debugging, not in
code or tests that you keep.

Getting started:
  Everything is organized into paths, like a file system. Use "ls" to list what
  a directory contains and "cd" to step into one. Each scene's state is under
  /scenes/<name>, so try "cd /scenes", "ls", then cd into a scene and its actors.

  A path can end at:
    a property   "<path>" prints its value and "<path> <value>" sets it
    a method     "<path> <args...>" calls it
    an object    "<path>" prints it as JSON and "<path> {...}" sets it from JSON

  Values and arguments use JSON syntax. Press Tab to complete paths and to see
  the arguments a method expects.

Commands:
  help               Show this help.
  servers            List available servers.
  connect            Connect to localhost on the default port.
  connect <ip>       Connect to <ip> on the default port.
  connect <port>     Connect to localhost on <port>.
  connect <ip:port>  Connect to <ip> on <port>.
  cd <path>          Change current working directory.
  pwd                Print current working directory.
  ls                 List current directory methods and properties.
  ls <path>          List methods and properties of specified directory.
  ls [<path>] -l     List with property types.
  <path>             Print the value at <path>.
  <path> <value>     Set the value at <path>, for example: gravity [0, -9.81, 0]
  <path> [args...]   Call the method at <path>.
  ping               Measure round-trip time to the server.
  echo <message>     Print message to the console.
  Tab                Complete the path step or argument at the end of the line.
                     Press again to cycle through the alternatives.
  Shift+Tab          Cycle through the alternatives in reverse.
  disconnect         Disconnect from the current server.
  quit               Exit.
)";
}

DebugClient::ConsoleCommandResult DebugClient::CmdConnect(Span<std::string const> args) {
  if (args.size() > 1) {
    return {.reply = CommandError("Invalid number of arguments")};
  }
  Error error;
  auto const [address, port] =
      ParseAddressAndPort(args.empty() ? std::string_view{} : args[0], error);
  if (!error.IsOK()) {
    return {.reply = CommandError(error.GetDescription())};
  }
  Connect(address, port);
  return {};
}

DebugClient::ConsoleCommandResult DebugClient::CmdPing() {
  using clock = std::chrono::steady_clock;
  auto const start = clock::now();
  auto reply = ExecuteRemoteCommandAndWait("");
  if (reply.error.empty()) {
    auto const elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - start);
    reply.output = Format(R"({"roundTripMs":%lld})", static_cast<long long>(elapsed.count()));
  }
  return {.reply = std::move(reply)};
}

std::string DebugClient::ListServers() const {
  // Discover servers
  net::ServerList serverList(kDiscoveryPort);
  serverList.Refresh();
  // UDP discovery is asynchronous with no completion signal; wait briefly for responses to arrive.
  // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  DynamicArray<net::ServerInfo> servers;
  serverList.GetServers(servers);

  // Sort by address, then by port
  std::ranges::sort(servers, [](auto const& a, auto const& b) {
    return std::tie(a.address, a.port) < std::tie(b.address, b.port);
  });

  if (servers.empty()) {
    return "No servers found.";
  }
  std::string text = "Servers:";
  for (auto const& s : servers) {
    std::string addrPort = Format("%s:%u", s.address.c_str(), static_cast<unsigned>(s.port));
    std::string suffix;
    if (s.version != _protocolVersion) {
      suffix = " (incompatible)";
    } else if (s.numClients == s.maxClients) {
      suffix = " (busy)";
    }
    text += Format("\n  %.21s  %s%s", addrPort.c_str(), s.label.c_str(), suffix.c_str());
  }
  return text;
}

void DebugClient::CmdQuit() {
  _state.Mutate([](auto& state) { state.exitRequested = true; });
}
