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

// SuperDex Profiler scopes, meant to stay in the code for good, one line per site:
//
//   SUPERDEX_PROFILER_SCOPE("lab/reset");
//   SUPERDEX_PROFILER_SCOPE_ARG("vision/render", views.size()); // a number shown with the scope
//
// A scope lasts until the end of the enclosing block. Nothing is linked: the first scope looks the
// profiler's functions up in the process (`superdex_profiler record` loads them). Without them, or
// while nothing records, a scope is two loads and a branch. Defining
// SUPERDEX_PROFILER_DISABLE_SCOPES, or building for anything but Linux, compiles scopes out.
#pragma once

#include <stdint.h>

#if defined(__linux__) && !defined(__ANDROID__) && !defined(__EMSCRIPTEN__) && \
    !defined(SUPERDEX_PROFILER_DISABLE_SCOPES)

#include <dlfcn.h>

namespace superdex::profiler::scopes {

// The profiler's scope functions, from its C ABI (libsuperdex_profiler.so).
struct Api {
  uint32_t (*intern)(const char*) = nullptr;
  uint64_t (*begin_at)(uint32_t, uint32_t, uint64_t, uint32_t) = nullptr;
  void (*end_at)(uint32_t, uint64_t, uint64_t) = nullptr;
  const volatile uint32_t* session_gen = nullptr;
};

inline constexpr int kOff = 0;
inline constexpr int kNotLookedUp = 1;
inline Api g_api;
// The profiler's "recording" flag once looked up, kOff without the profiler.
inline const volatile int* g_recording = &kNotLookedUp;

// Atomic: the recorder's attach and detach write the flag from another thread.
[[gnu::always_inline]] inline bool Recording() {
  return __atomic_load_n(__atomic_load_n(&g_recording, __ATOMIC_ACQUIRE), __ATOMIC_RELAXED) != 0;
}

// One call site: its name and the name's id in the profiler's current session.
struct Site {
  const char* name = nullptr;
  uint32_t id = 0;
  uint32_t gen = 0; // the session the id belongs to
};

inline void LookUp() {
  static const bool done = [] {
    Api api;
    api.intern = reinterpret_cast<uint32_t (*)(const char*)>(
        dlsym(RTLD_DEFAULT, "superdex_profiler_intern"));
    api.begin_at = reinterpret_cast<uint64_t (*)(uint32_t, uint32_t, uint64_t, uint32_t)>(
        dlsym(RTLD_DEFAULT, "superdex_profiler_begin_at"));
    api.end_at = reinterpret_cast<void (*)(uint32_t, uint64_t, uint64_t)>(
        dlsym(RTLD_DEFAULT, "superdex_profiler_end_at"));
    api.session_gen =
        static_cast<const volatile uint32_t*>(dlsym(RTLD_DEFAULT, "superdex_profiler_session_gen"));
    const auto* recording =
        static_cast<const volatile int*>(dlsym(RTLD_DEFAULT, "superdex_profiler_active_flag"));
    const bool found = api.intern != nullptr && api.begin_at != nullptr && api.end_at != nullptr &&
        api.session_gen != nullptr && recording != nullptr;
    if (found) {
      g_api = api;
    }
    __atomic_store_n(&g_recording, found ? recording : &kOff, __ATOMIC_RELEASE);
    return true;
  }();
  static_cast<void>(done);
}

// Records the BEGIN; returns its time (0: nothing recorded) and sets id.
[[gnu::noinline, gnu::cold]] inline uint64_t
Begin(Site& site, uint32_t arg, const void* frame, uint32_t& id) {
  LookUp();
  if (__atomic_load_n(__atomic_load_n(&g_recording, __ATOMIC_ACQUIRE), __ATOMIC_ACQUIRE) == 0) {
    return 0;
  }
  // Interned again in each session, so a process the profiler attaches to later records too.
  const uint32_t gen = __atomic_load_n(g_api.session_gen, __ATOMIC_ACQUIRE);
  if (__atomic_load_n(&site.gen, __ATOMIC_ACQUIRE) == gen) {
    id = __atomic_load_n(&site.id, __ATOMIC_RELAXED);
  } else {
    id = g_api.intern(site.name);
    __atomic_store_n(&site.id, id, __ATOMIC_RELAXED);
    __atomic_store_n(&site.gen, gen, __ATOMIC_RELEASE);
  }
  // Anchored to the function that opened the scope: its frame's CFA (x86-64: frame + 16).
  return id == 0 ? 0 : g_api.begin_at(id, arg, reinterpret_cast<uint64_t>(frame) + 16, 1);
}

[[gnu::noinline, gnu::cold]] inline void End(uint32_t id, uint64_t begin_t) {
  g_api.end_at(id, begin_t, 0);
}

class Scope {
 public:
  [[gnu::always_inline]] Scope(Site& site, uint32_t arg, const void* frame) {
    if (Recording()) [[unlikely]] {
      begin_t_ = Begin(site, arg, frame, id_);
    }
  }
  [[gnu::always_inline]] ~Scope() {
    if (begin_t_ != 0) [[unlikely]] {
      End(id_, begin_t_);
    }
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  uint32_t id_ = 0;
  uint64_t begin_t_ = 0;
};

} // namespace superdex::profiler::scopes

#define SUPERDEX_PROFILER_CAT2(a, b) a##b
#define SUPERDEX_PROFILER_CAT(a, b) SUPERDEX_PROFILER_CAT2(a, b)
#define SUPERDEX_PROFILER_SCOPE_ARG(name, arg)                     \
  static ::superdex::profiler::scopes::Site SUPERDEX_PROFILER_CAT( \
      superdex_profiler_site_, __LINE__){name ""};                 \
  const ::superdex::profiler::scopes::Scope SUPERDEX_PROFILER_CAT( \
      superdex_profiler_scope_, __LINE__)(                         \
      SUPERDEX_PROFILER_CAT(superdex_profiler_site_, __LINE__),    \
      static_cast<uint32_t>(arg),                                  \
      __builtin_frame_address(0))

#else

#define SUPERDEX_PROFILER_SCOPE_ARG(name, arg) static_cast<void>(sizeof(name "") + sizeof(arg))

#endif

#define SUPERDEX_PROFILER_SCOPE(name) SUPERDEX_PROFILER_SCOPE_ARG(name, 0)
