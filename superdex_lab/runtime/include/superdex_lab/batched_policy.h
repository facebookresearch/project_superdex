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

#include <mochi_core/utils/error.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace superdex::lab {

class Env;

/// A policy the Collector's workers do not run inline: it acts on batches of parked envs on its own
/// threads (a GPU image policy, for one). After an env's newest observation row is written, its
/// worker captures what inference needs and submits the env's slot, then takes another ready env;
/// the env is parked until the policy calls ready(slot), and its next lease applies Action(slot).
///
/// Slots number the Collector's envs: training stream s is slot s, and evaluation env i is slot
/// S + i, where S is the most streams the Collector has opened. A slot keeps its env, except that
/// an env is rebuilt for a new episode when it carries episode state (EnvSpec::carriesEpisodeState:
/// evaluations build one per episode, reopened streams one per stream); `env.Result().episode`
/// changes whenever a slot's env starts an episode, rebuilt or not.
///
/// By default, batching and timing do not affect the mean. It depends only on what Capture copied.
/// A policy that swaps weights within a window must also report which weights it used for each
/// slot.
class BatchedPolicy {
 public:
  /// Called by the policy, from its own thread, when slot's action is written.
  using Ready = std::function<void(int slot)>;
  virtual ~BatchedPolicy() = default;
  /// Gives the slot count, before any Capture and again whenever it grows, and the Collector's
  /// ready callback. `prototype` is a built env (for a TaskEnv: its scene, for building render
  /// worlds). Called on a Collector worker with the Mochi context bound, from SetPolicy (whose
  /// error it sets) or OpenStream; a drained policy may be bound again.
  virtual void Bind(int slots, Env const& prototype, Ready ready, mochi::Error& error) = 0;
  /// At operation admission, with no captures in flight, gives the contiguous active slot range.
  /// Implementations may tune batching without reallocating their bound slots. Must not call Ready.
  virtual void SetActiveSlots(int /*first*/, int /*count*/) {}
  /// On the worker holding slot's env, right after the env's newest observation row is written
  /// (after a reset, or after a step): copies what inference needs out of `env` and `observation`.
  /// The env is not touched again until ready(slot).
  virtual void
  Capture(int slot, Env const& env, std::span<float const> observation, mochi::Error& error) = 0;
  /// Queues slot for inference and returns at once. It may also call ready(slot) itself, before it
  /// returns, on the calling worker's thread.
  virtual void Submit(int slot) = 0;
  /// slot's deterministic action (the policy mean, Spec().action.Dim() values), valid from
  /// ready(slot) until its next Submit. A span of another size fails the Collector's operation.
  [[nodiscard]] virtual std::span<float const> Action(int slot) const = 0;
  /// These outputs share the lifetime of Action(slot). To sample, supply one finite, nonnegative
  /// standard deviation per action. An empty span means the policy supplies none.
  [[nodiscard]] virtual std::span<float const> ActionStd(int /*slot*/) const {
    return {};
  }
  /// State just before the decision. Both state rows are empty for a stateless policy.
  /// Keep their widths equal and fixed for the whole episode piece.
  [[nodiscard]] virtual std::span<float const> MemoryPrev(int /*slot*/) const {
    return {};
  }
  /// State just after the same decision.
  [[nodiscard]] virtual std::span<float const> MemoryNext(int /*slot*/) const {
    return {};
  }
  /// The weight generation used for this decision, not the one current when the slot is read.
  /// Return std::nullopt when the policy keeps one weight set throughout a window.
  [[nodiscard]] virtual std::optional<int64_t> ParameterGeneration(int /*slot*/) const {
    return std::nullopt;
  }
  /// Stops the policy's threads after every queued slot is answered or dropped: after it returns,
  /// ready is never called. The Collector calls it at Close, before destroying envs.
  virtual void Drain() = 0;
};

} // namespace superdex::lab
