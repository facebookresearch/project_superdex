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

#include "mochi_debugger_test.h"

#include <mochi_core/net/client_socket.h> // for net::SocketStatus
#include <mochi_core/test/wait_until.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/defer.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <string>
#include <string_view>

using namespace mochi;
using namespace mochi::dbg;

TEST_F(MochiDebuggerTest, ServerStartStop) {
  EXPECT_EQ(_server->HasStarted(), false);
  EXPECT_FALSE(_server->HasConnection());
  EXPECT_EQ(_server->GetPort(), 0);
  StartServer();
  EXPECT_EQ(_server->HasStarted(), true);
  EXPECT_EQ(_server->GetPort(), 0); // Still zero because we are using an in-process connection.
  StopServer();
  EXPECT_EQ(_server->HasStarted(), false);
  EXPECT_FALSE(_server->HasConnection());
  EXPECT_EQ(_server->GetPort(), 0);
}

TEST_F(MochiDebuggerTest, ClientConnectDisconnect) {
  StartServer();
  constexpr int kNumReconnects = 5;
  for (int i = 0; i < kNumReconnects; ++i) {
    EXPECT_EQ(_client->GetStatus(), net::SocketStatus::None);
    EXPECT_FALSE(_server->HasConnection());
    ConnectClient();
    EXPECT_EQ(_client->GetStatus(), net::SocketStatus::Connected);
    EXPECT_TRUE(_server->HasConnection());
    DisconnectClient();
    EXPECT_EQ(_client->GetStatus(), net::SocketStatus::None);
    EXPECT_FALSE(_server->HasConnection());
  }
}

TEST_F(MochiDebuggerTest, ServerStopWithClientConnected) {
  StartServer();
  ConnectClient();
  EXPECT_EQ(_client->GetStatus(), net::SocketStatus::Connected);
  EXPECT_TRUE(_server->HasConnection());
  StopServer();
  EXPECT_EQ(_client->GetStatus(), net::SocketStatus::Lost);
  DisconnectClient();
  EXPECT_EQ(_client->GetStatus(), net::SocketStatus::None);
  EXPECT_FALSE(_server->HasConnection());

  // Restart server and reconnect client
  StartServer();
  ConnectClient();
  EXPECT_EQ(_client->GetStatus(), net::SocketStatus::Connected);
  EXPECT_TRUE(_server->HasConnection());
}

TEST_F(MochiDebuggerTest, ServerForwardsLogsWithoutReplacingLogCallback) {
  Guarded<DynamicArray<std::string>> hostLogs;
  LogFn const prevLogCallback = GetLogCallback();
  MOCHI_DEFER(SetLogCallback(prevLogCallback));
  LogFn const hostLogCallback = [&](LogChannel, char const* message, char const*, int) {
    hostLogs.Mutate([&](auto& logs) { logs.emplace_back(message); });
  };
  SetLogCallback(hostLogCallback);
  auto hostLogged = [&](std::string const& message) {
    return hostLogs.Read([&](auto const& logs) { return Contains(logs, message); });
  };
  auto clientLogCount = [&](std::string_view message) {
    return _clientLogs.Read([&](auto const& logs) {
      return std::ranges::count_if(
          logs, [&](auto const& log) { return std::string_view{log.message} == message; });
    });
  };

  StartServer();
  ConnectClient();
  // Setting the log callback while a client is connected does not stop forwarding.
  SetLogCallback(hostLogCallback);
  MOCHI_LOG("While connected");
  EXPECT_TRUE(test::WaitUntil([&] { return clientLogCount("While connected\n") > 0; }));
  EXPECT_TRUE(hostLogged("While connected\n"));

  StopServer();
  MOCHI_LOG("After stop");
  EXPECT_TRUE(hostLogged("After stop\n"));

  // Each message reaches a client of the restarted server once, so stopping removed the first
  // forwarder. A second forwarder would send its copy before the marker, so waiting for the marker
  // is enough.
  DisconnectClient();
  StartServer();
  ConnectClient();
  MOCHI_LOG("After restart");
  MOCHI_LOG("Marker");
  EXPECT_TRUE(test::WaitUntil([&] { return clientLogCount("Marker\n") > 0; }));
  EXPECT_EQ(clientLogCount("After restart\n"), 1);
  EXPECT_TRUE(hostLogged("After restart\n"));
}

TEST_F(MochiDebuggerTest, ShutDownWaitsForCallbacks) {
  std::atomic<int> callbackCount = 0;
  std::promise<void> entered;
  auto hasEntered = entered.get_future();
  std::promise<void> release;
  auto mayReturn = release.get_future().share();
  std::future<void> delivery;
  std::future<void> shutdown;
  bool released = false;
  MOCHI_DEFER({
    if (!released) {
      release.set_value();
    }
    _client->ShutDown();
  });
  _client->Register<protocol::CommandReply>([&](protocol::CommandReply&&) {
    if (callbackCount.fetch_add(1) == 0) {
      entered.set_value();
    }
    mayReturn.wait();
  });
  StartServer();
  ConnectClient();
  auto& server = _server->GetMessageServer_ForTestingOnly();
  delivery = std::async(std::launch::async, [&] { server.Broadcast(protocol::CommandReply{}); });
  ASSERT_EQ(hasEntered.wait_for(std::chrono::seconds(60)), std::future_status::ready);
  shutdown = std::async(std::launch::async, [&] { _client->ShutDown(); });
  // Without waiting for the blocked callback, ShutDown would return well within this time.
  EXPECT_EQ(shutdown.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
  released = true;
  release.set_value();
  delivery.get();
  shutdown.get();

  _client->ShutDown();
  server.Broadcast(protocol::CommandReply{});
  EXPECT_EQ(callbackCount.load(), 1);
  EXPECT_FALSE(_client->Send(protocol::CommandReply{}));
  _client->ConnectInProc(server);
  EXPECT_EQ(_client->GetStatus(), net::SocketStatus::None);
  bool commandRan = false;
  _client->QueueCommand([&] { commandRan = true; });
  _client->WaitForQueuedCommands();
  EXPECT_FALSE(commandRan);
}

// A command that is already running when ShutDown starts may still call Disconnect. That call must
// wait until ShutDown has disconnected the socket, because the socket is not thread safe. ShutDown
// disconnects while holding the connection lock, and a blocked receive callback holds it there.
TEST_F(MochiDebuggerTest, ShutDownSerializesARunningDisconnectCommand) {
  std::promise<void> callbackEntered;
  auto hasCallbackEntered = callbackEntered.get_future();
  std::promise<void> releaseCallback;
  auto mayReturn = releaseCallback.get_future().share();
  std::promise<void> commandStarted;
  auto hasCommandStarted = commandStarted.get_future();
  std::promise<void> allowDisconnect;
  auto mayDisconnect = allowDisconnect.get_future().share();
  std::atomic<bool> commandDisconnected = false;
  std::future<void> shutdown;
  bool released = false;
  MOCHI_DEFER({
    if (!released) {
      allowDisconnect.set_value();
      releaseCallback.set_value();
    }
    _client->ShutDown();
  });
  _client->Register<protocol::CommandReply>([&](protocol::CommandReply&&) {
    callbackEntered.set_value();
    mayReturn.wait();
  });
  StartServer();
  ConnectClient();
  _server->GetMessageServer_ForTestingOnly().Broadcast(protocol::CommandReply{});
  ASSERT_EQ(hasCallbackEntered.wait_for(std::chrono::seconds(60)), std::future_status::ready);
  _client->QueueCommand([&] {
    commandStarted.set_value();
    mayDisconnect.wait();
    _client->Disconnect();
    commandDisconnected = true;
  });
  ASSERT_EQ(hasCommandStarted.wait_for(std::chrono::seconds(60)), std::future_status::ready);

  // ShutDown waits for the blocked callback while it holds the connection lock.
  shutdown = std::async(std::launch::async, [&] { _client->ShutDown(); });
  EXPECT_EQ(shutdown.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

  // The command's Disconnect waits for the lock.
  allowDisconnect.set_value();
  EXPECT_FALSE(test::WaitUntil([&] { return commandDisconnected.load(); }, 0.05f, false));

  released = true;
  releaseCallback.set_value();
  shutdown.get();
  EXPECT_TRUE(commandDisconnected.load());
}

// Scene requests are served only for the client that the server tracks as active. Stop() clears it
// and releases the scene debuggers while the transport can still deliver requests, which must then
// be ignored.
TEST_F(MochiDebuggerTest, SceneRequestsFromInactiveClient) {
  Scene* scene = _context->CreateScene("test");
  ASSERT_NE(scene, nullptr);
  protocol::SceneSyncRequest existingScene;
  existingScene.scene = scene->GetHandle();
  protocol::SceneSyncRequest const missingScene{};
  auto& server = _server->GetMessageServer_ForTestingOnly();

  // The active client gets an error reply for a missing scene.
  StartServer();
  ConnectClient();
  auto const reply =
      _client->SendAndAwaitReply(missingScene, /*timeoutSeconds*/ 60.0, test::ExpectOK{});
  EXPECT_FALSE(reply.error.empty());

  // A client that the server does not track, as after Stop(): a request for an existing scene must
  // not reach its null scene debugger, and a request for a missing scene gets no reply.
  _server->Stop();
  StartServer();
  server.SetClientCallback(nullptr);
  _client->ConnectInProc(server);
  // The server answers a console request from any client, but it never sends the welcome that
  // completes the handshake. Retry until the socket is connected.
  test::WaitUntil([&] {
    Error error;
    _client->SendAndAwaitReply(protocol::CommandRequest{}, /*timeoutSeconds*/ 60.0, error);
    return error.IsOK();
  });
  EXPECT_EQ(_client->GetStatus(), net::SocketStatus::Pending);
  EXPECT_TRUE(_client->Send(existingScene));
  _client->SendAndAwaitReply(missingScene, /*timeoutSeconds*/ 0.1, test::ExpectNotOK{});
}
