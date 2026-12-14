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

// A scene simulated in one runtime instance and drawn in another, such as the browser runtime's
// worker that simulates and the one that draws (see embed/superdex-embed.js): the simulation's
// description and frames, and the view's inputs, as bytes that an instance of the same build reads.

#include "scene_simulation.h"

#include <mochi_core/utils/span.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

namespace superdex::web {

[[nodiscard]] std::vector<uint8_t> WriteDescription(SceneDescription const& description);
/* @return False if @p bytes are not a description. */
[[nodiscard]] bool ReadDescription(
    mochi::Span<uint8_t const> bytes,
    SceneDescription& outDescription);

/* @brief @p frames, oldest first, as bytes. */
[[nodiscard]] std::vector<uint8_t> WriteFrames(std::deque<SceneFrame> const& frames);
/* @return False if @p bytes are not frames. */
[[nodiscard]] bool ReadFrames(mochi::Span<uint8_t const> bytes, std::vector<SceneFrame>& outFrames);

[[nodiscard]] std::vector<uint8_t> WriteInput(SceneInput const& input);
/* @return False if @p bytes are not an input. */
[[nodiscard]] bool ReadInput(mochi::Span<uint8_t const> bytes, SceneInput& outInput);

/* @brief A view's scene simulated elsewhere. Its frames come in with @ref PushFrames, and the
 * view's time moves only as far as they reach: in slow motion while the simulation falls behind.
 * Each step asks the simulation for the frames up to a lead ahead of the view's time through
 * @p requestUntil: what a step simulates at once (SceneDescription::stepAhead) and two time steps,
 * one more each time the view waits although the simulation handed over all it asked for when it
 * last waited, as when a slow frame draws more than that, and less over time when it does not
 * wait. The view's inputs go to @p send. */
class StreamSource : public SceneSource {
 public:
  StreamSource(
      SceneDescription description,
      std::function<void(double until)> requestUntil,
      std::function<void(std::vector<uint8_t> const& input)> send);

  /* @brief Adds the frames in @p bytes (see @ref WriteFrames), or returns false if they don't read
   * or don't fit the description, such as another scene's. */
  bool PushFrames(mochi::Span<uint8_t const> bytes);
  /* @brief How many steps waited for frames. */
  [[nodiscard]] int64_t GetWaits() const;
  /* @brief How far ahead of the view's time it asks for frames [s]. */
  [[nodiscard]] double GetLead() const;

  [[nodiscard]] SceneDescription const& GetDescription() const override;
  void Step() override;
  [[nodiscard]] double GetTimeStep() const override;
  [[nodiscard]] double GetTime() const override;
  [[nodiscard]] double GetSceneTime() const override;
  [[nodiscard]] SceneFrame const* FindFrame(double time) const override;
  void Send(SceneInput const& input) override;
  /* @brief The waits and the lead. */
  [[nodiscard]] std::string GetStatus() const override;

 private:
  // Whether @p frame has what the description draws: as many bodies, skins, bones and soft and rod
  // actors, and the nodes their surfaces reach.
  [[nodiscard]] bool Fits(SceneFrame const& frame) const;
  // What a step simulates at once and two time steps.
  [[nodiscard]] double GetMinLead() const;

  SceneDescription _description;
  std::function<void(double)> _requestUntil;
  std::function<void(std::vector<uint8_t> const&)> _send;
  FrameQueue _frames;
  std::vector<SceneFrame> _pushed;
  // The view's time starts at the first frame's.
  bool _started = false;
  double _time = 0.0;
  double _timeStep = 0.0;
  double _lead = 0.0;
  // The time the view asked for frames until when it last waited for them.
  double _askedAtWait = 0.0;
  int64_t _waits = 0;
  // Per soft or rod actor, and per skin's collision surface, how many nodes its indices reach.
  std::vector<size_t> _deformableNodeCounts;
  std::vector<size_t> _skinNodeCounts;
};

} // namespace superdex::web
