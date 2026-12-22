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

#include <iostream>
#include <string>
#include <string_view>
#include <utility>

// Internal to the simple_reflection library. Not installed with the public headers.
namespace SReflect::detail {

#if defined(__has_cpp_attribute)
#if __has_cpp_attribute(gnu::format)
[[gnu::format(printf, 1, 2)]]
#endif
#endif
std::string Format(char const* format, ...);

// Keep scopes after template arguments, such as vector<int>::iterator.
[[nodiscard]] std::string StripNamespaces(std::string_view typeName);

template <class F>
class Defer final {
 public:
  Defer() = delete;
  Defer(const Defer&) = delete;
  Defer(Defer&&) = delete;
  Defer& operator=(const Defer&) = delete;
  Defer& operator=(Defer&&) = delete;

  explicit Defer(F&& f) : _fun(std::move(f)) {}

  ~Defer() {
    _fun();
  }

 private:
  F _fun;
};

} // namespace SReflect::detail

#define SR_PP_CAT_IMPL(a, b) a##b
#define SR_PP_CAT(a, b) SR_PP_CAT_IMPL(a, b)
// Run code when the enclosing scope exits
#define SR_DEFER(code) ::SReflect::detail::Defer SR_PP_CAT(_defer, __LINE__)([&]() { code; })

// Logging is enabled by default
#ifndef SR_LOG_ENABLE
#define SR_LOG_ENABLE 1
#endif
#if SR_LOG_ENABLE
// Log using std::cout because it is easier to intercept/redirect if people want to do that.
// Every line ends with std::endl, which causes a flush which is considered to be appropriate
// because this macro is generally used for errors/warnings which should appear immediately.
#define SR_LOG(...) \
  std::cout << "[Simple Reflection] " << ::SReflect::detail::Format(__VA_ARGS__) << std::endl;
#else
#define SR_LOG(...)
#endif
