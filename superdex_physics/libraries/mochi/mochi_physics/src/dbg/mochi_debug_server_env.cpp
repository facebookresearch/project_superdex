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

#include "mochi_debug_server_env.h"

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/dbg/debug_server_env.h>
#include <mochi_physics/dbg/debug_server_internal.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>

using namespace mochi;

#if MOCHI_DBG_ALLOW_AUTO_START
static bool IsDebuggerChildProcess() {
  auto const* value = std::getenv(dbg::kDebugServerIsChildProcessEnvVar.data());
  return value && std::string_view{value} == "1";
}

static void ReportAutoStartError(bool owned, std::string const& message) {
  if (owned) {
    std::fprintf(stderr, "%s\n", message.c_str());
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
  }
  MOCHI_LOG_ERROR("%s", message.c_str());
}
#endif

dbg::DebugServerEnvConfig dbg::ParseDebugServerEnv(
    DebugServerEnvLookup const& getEnv,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  char const* start = getEnv(kDebugServerStartEnvVar.data());
  if (start == nullptr || *start == '\0' || std::string_view{start} == "0") {
    return {};
  }
  if (std::string_view{start} != "1") {
    MOCHI_ERROR_SET(error, "MOCHI_DBG_START must be 1 to enable auto-start or 0 to disable it.");
    return {};
  }
  DebugServerEnvConfig config;
  config.start = true;
  if (char const* label = getEnv(kDebugServerLabelEnvVar.data())) {
    config.label = label;
  }
  if (char const* port = getEnv(kDebugServerPortEnvVar.data())) {
    char* end = nullptr;
    long const value = std::strtol(port, &end, 10);
    if (end == nullptr || end == port || *end != '\0' || value < 0 || value > 65535) {
      MOCHI_ERROR_SET(error, "MOCHI_DBG_PORT must be an integer from 0 to 65535.");
      return {};
    }
    config.port = static_cast<uint16_t>(value);
  }
  if (char const* wait = getEnv(kDebugServerWaitEnvVar.data()); wait != nullptr && *wait != '\0') {
    if (std::string_view{wait} == "-1") {
      config.waitTimeoutSec = -1;
    } else {
      char* end = nullptr;
      double const seconds = std::strtod(wait, &end);
      if (end == nullptr || end == wait || *end != '\0' || !std::isfinite(seconds) ||
          seconds <= 0) {
        MOCHI_ERROR_SET(
            error, "MOCHI_DBG_WAIT must be positive seconds or -1 to wait indefinitely.");
        return {};
      }
      config.waitTimeoutSec = seconds;
    }
  }
  return config;
}

void dbg::AutoStartDebugServerFromEnv([[maybe_unused]] DebugServerInternal& server) {
#if MOCHI_DBG_ALLOW_AUTO_START
  bool const owned = IsDebuggerChildProcess();
  Error error;
  DebugServerEnvConfig const env = ParseDebugServerEnv(std::getenv, error);
  if (!error.IsOK()) {
    ReportAutoStartError(
        owned, Format("Cannot auto-start the Mochi debug server: %s", error.GetDescription()));
    return;
  }
  if (!env.start) {
    return;
  }
  if (!env.label.empty()) {
    server.SetLabelOverride(env.label);
  }
  if (owned) {
    server.StartOwned(env.port);
  } else {
    server.Start(env.port, /*allowRemoteConnection=*/false);
  }
  uint16_t const port = server.GetPort();
  if (port == 0) {
    server.Stop();
    ReportAutoStartError(
        owned,
        Format(
            "Failed to auto-start the Mochi debug server on loopback (preferred port %u).",
            unsigned{env.port}));
    return;
  }
  MOCHI_LOG("Automatically started Mochi debug server at 127.0.0.1:%u.", unsigned{port});
  if (!env.waitTimeoutSec) {
    return;
  }
  double const timeoutSec = *env.waitTimeoutSec;
  auto const deadline =
      std::chrono::steady_clock::now() + std::chrono::duration<double>(timeoutSec);
  while (!server.HasConnection()) {
    if (timeoutSec > 0 && std::chrono::steady_clock::now() >= deadline) {
      MOCHI_LOG_ERROR(
          "MOCHI_DBG_WAIT timed out after %g seconds. The Mochi debug server is still listening "
          "at 127.0.0.1:%u.",
          timeoutSec,
          unsigned{port});
      return;
    }
    // HasConnection exposes polling rather than a waitable notification.
    // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
#endif
}
