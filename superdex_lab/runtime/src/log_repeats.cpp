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

#include <superdex_lab/log_repeats.h>

#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <map>
#include <mutex>
#include <utility>

namespace superdex::lab {
namespace {

struct Site {
  int64_t printed = 0;
  int64_t suppressed = 0;
  std::string message;
};

struct LogRepeats {
  std::mutex mutex;
  int repeats = 0;
  bool installed = false;
  /* The callbacks before LimitLogRepeats installed the filters, this library's and the Mochi
     physics library's; kept after, since a log call may still run a filter it copied. In a shared
     build each library has its own Mochi core, so its own callback, and the solvers log in the
     physics library. */
  mochi::LogFn next;
  mochi::LogFn physicsNext;
  std::map<std::pair<std::string, int>, Site> sites;
};

/* Never destroyed, so a warning logged while the process exits still finds it. */
LogRepeats& State() {
  static auto* const state = new LogRepeats();
  return *state;
}

void Forward(
    bool physics,
    mochi::LogChannel channel,
    char const* message,
    char const* file,
    int line) {
  LogRepeats& state = State();
  mochi::LogFn next;
  {
    std::scoped_lock const lock(state.mutex);
    if (channel == mochi::LogChannel::Warning && state.repeats > 0) {
      Site& site = state.sites[{file != nullptr ? file : "", line}];
      if (site.printed >= state.repeats) {
        ++site.suppressed;
        site.message = message;
        return;
      }
      ++site.printed;
    }
    next = physics ? state.physicsNext : state.next;
  }
  next(channel, message, file, line);
}

void Filter(mochi::LogChannel channel, char const* message, char const* file, int line) {
  Forward(/*physics=*/false, channel, message, file, line);
}

void PhysicsFilter(mochi::LogChannel channel, char const* message, char const* file, int line) {
  Forward(/*physics=*/true, channel, message, file, line);
}

} // namespace

void LimitLogRepeats(int repeats) {
  LogRepeats& state = State();
  std::scoped_lock const lock(state.mutex);
  // Context::SetLogCallback sets both callbacks, then this library's is set again: where the two
  // are one (a static build), it ends up with Filter alone.
  if (repeats > 0 && !state.installed) {
    state.next = mochi::GetLogCallback();
    state.physicsNext = mochi::Context::GetLogCallback();
    mochi::Context::SetLogCallback(&PhysicsFilter);
    mochi::SetLogCallback(&Filter);
  } else if (repeats <= 0 && state.installed) {
    mochi::Context::SetLogCallback(state.physicsNext);
    mochi::SetLogCallback(state.next);
  }
  state.installed = repeats > 0;
  state.repeats = repeats > 0 ? repeats : 0;
  for (auto& [where, site] : state.sites) {
    site.printed = 0;
  }
}

std::vector<SuppressedLogs> TakeSuppressedLogs() {
  LogRepeats& state = State();
  std::scoped_lock const lock(state.mutex);
  std::vector<SuppressedLogs> taken;
  for (auto& [where, site] : state.sites) {
    if (site.suppressed > 0) {
      taken.push_back({where.first, where.second, site.suppressed, std::move(site.message)});
      site.suppressed = 0;
      site.message.clear();
    }
  }
  return taken;
}

} // namespace superdex::lab
