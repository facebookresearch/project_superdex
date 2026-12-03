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

#include <mochi_core/utils/log_broadcaster.h>

#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/guarded.h>

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <utility>

namespace mochi {

namespace {

struct Listener {
  Listener(uint64_t id, LogFn fn) : id{id}, fn{std::move(fn)} {}

  uint64_t const id;
  LogFn const fn;
  // Only accessed while State is locked. Broadcasts reach it through pointers that can outlive the
  // listener's place in State::listeners, so Guarded cannot enforce that.
  int activeCalls = 0;
};

struct State {
  DynamicArray<std::unique_ptr<Listener>> listeners;
  uint64_t nextId = 1;
};

struct Broadcaster {
  Guarded<State> state;
  std::condition_variable callFinished;
};

} // namespace

// Number of broadcasts in progress on this thread, counting nested ones from callbacks that log.
static thread_local int t_broadcastDepth = 0;

static Broadcaster& GetBroadcaster() {
  // Never destroyed, because the broadcast hook in log.h stays installed and messages may still be
  // logged during static destruction.
  static auto* const s_broadcaster = new Broadcaster;
  return *s_broadcaster;
}

static void
BroadcastLogMessage(LogChannel channel, char const* message, char const* file, int line) {
  auto& broadcaster = GetBroadcaster();
  constexpr int kMaxListenersOnStack = 16;
  MOCHI_FILO_STACK_ALLOCATOR(alloc, kMaxListenersOnStack * sizeof(Listener*));
  DynamicArray<Listener*> listeners(&alloc);
  broadcaster.state.Mutate([&](State& state) {
    listeners.reserve(state.listeners.size());
    for (auto const& listener : state.listeners) {
      ++listener->activeCalls;
      listeners.push_back(listener.get());
    }
  });
  if (listeners.empty()) {
    return;
  }
  MOCHI_DEFER({
    broadcaster.state.Mutate([&](State&) {
      for (Listener* listener : listeners) {
        --listener->activeCalls;
      }
    });
    broadcaster.callFinished.notify_all();
  });

  ++t_broadcastDepth;
  MOCHI_DEFER(--t_broadcastDepth);
  for (Listener const* listener : listeners) {
    listener->fn(channel, message, file, line);
  }
}

LogBroadcastHandle AddLogBroadcastCallback(LogFn fn) {
  if (!fn) {
    return {};
  }
  LogBroadcastHandle const handle = GetBroadcaster().state.Mutate([&](State& state) {
    LogBroadcastHandle const added{state.nextId++};
    state.listeners.push_back(std::make_unique<Listener>(added.value, std::move(fn)));
    return added;
  });
  log_impl::SetLogBroadcastFn(&BroadcastLogMessage);
  return handle;
}

void RemoveLogBroadcastCallback(LogBroadcastHandle handle) {
  if (handle.value == 0) {
    return;
  }
  MOCHI_ASSERT(
      t_broadcastDepth == 0,
      "RemoveLogBroadcastCallback must not be called from a broadcast callback");
  auto& broadcaster = GetBroadcaster();
  // Destroyed after unlocking, in case its destructor logs
  auto const removed = broadcaster.state.MutateWithLock([&](auto& lock, State& state) {
    std::unique_ptr<Listener> listener;
    auto const it = std::ranges::find(state.listeners, handle.value, &Listener::id);
    if (it != state.listeners.end()) {
      listener = std::move(*it);
      state.listeners.erase_unordered(it);
      broadcaster.callFinished.wait(lock, [&] { return listener->activeCalls == 0; });
    }
    return listener;
  });
}

} // namespace mochi
