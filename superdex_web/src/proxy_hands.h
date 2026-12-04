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

#include "hand_motion.h"

#include <mochi_physics/mochi_physics.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace superdex::robotics {
class RoboticsContext;
} // namespace superdex::robotics

namespace superdex::web {

/* @brief A simulated hand that follows a tracked hand. */
struct HandSpec {
  /* @brief The OpenXR hand bot (in `bots/hands/openxr/right`), which follows the
   * tracked joints as a proxy hand, or a `.superdex_ik` file that retargets the OpenXR hand onto a
   * robot hand, which follows the retargeted joints. An absolute path. */
  std::string file;
  /* @brief Replaces the `.superdex_ik` file's robot hand with a bot of the same joints, such as its
   * skinned variant. An absolute path, or empty. */
  std::string bot;
  /* @brief Moves the tracked hand for this hand, so that several hands follow it side by side. */
  mochi::TransformRT worldFromTrack = mochi::TransformRT::Identity();
};

/* @brief A link of a hand's bot, and its render model. */
struct HandLink {
  std::string name;
  mochi::ActorHandle actor;
  int link = -1;
  /* @brief Absolute path of the render model, or empty. */
  std::string renderModelFile;
  mochi::TransformRT linkFromRenderModel = mochi::TransformRT::Identity();
  mochi::Real3 renderModelScale = {1_r, 1_r, 1_r};
  /* @brief False for a link whose collision the hand's skin stands in for. */
  bool collides = true;
};

/* @brief A hand's skin render model, skinned over its links (see `ArticulatedSkinPrefab`). The
 * links it covers have no render model of their own. */
struct HandSkin {
  std::string name;
  mochi::ActorHandle actor;
  /* @brief Absolute path of the skinned render model. */
  std::string renderModelFile;
  /* @brief The model's pose in the frame of the link its first bone follows, and its scale. */
  mochi::TransformRT boneFromModel = mochi::TransformRT::Identity();
  mochi::Real3 renderModelScale = {1_r, 1_r, 1_r};
  /* @brief Per bone of the model's skin, in order: the link it follows, or -1. */
  std::vector<int> boneLinks;
};

/* @brief Simulated hands that follow scripted tracked-hand motion, the way a proxy hand follows a
 * hand-tracking headset in VR: a pose controller pulls each hand toward its target with finite
 * gains, so a hand stops at what it touches instead of passing through it. A robot hand's target
 * is the tracked hand retargeted onto it by inverse kinematics, as its `.superdex_ik` file says.
 * The hands carry no gravity, as a tracked hand holds itself up. */
class ProxyHands {
 public:
  /* @return The hands, added to @p scene, or null with @p outError set. */
  static std::unique_ptr<ProxyHands> Create(
      mochi::Scene* scene,
      std::vector<HandSpec> const& specs,
      HandMotion motion,
      std::string& outError);

  ~ProxyHands();
  ProxyHands(ProxyHands const&) = delete;
  ProxyHands& operator=(ProxyHands const&) = delete;
  ProxyHands(ProxyHands&&) = delete;
  ProxyHands& operator=(ProxyHands&&) = delete;

  /* @brief Sets each hand's target to the tracked hand at @p time [s]. */
  void Update(double time);

  /* @brief The motion's duration [s]. */
  [[nodiscard]] double GetDuration() const;

  /* @brief Every hand's links, hand by hand. */
  [[nodiscard]] std::vector<HandLink> const& GetLinks() const;

  /* @brief The skins of the hands that have one. */
  [[nodiscard]] std::vector<HandSkin> const& GetSkins() const;

  /* @brief The bones of the tracked hand as each hand follows it, as line segments in the world:
   * where a hand would be if nothing stopped it. */
  void GetTrackedBones(std::vector<std::pair<mochi::Real3, mochi::Real3>>& outBones) const;

 private:
  struct Hand;

  ProxyHands() = default;
  bool AddHand(HandSpec const& spec, std::string& outError);

  mochi::Scene* _scene = nullptr;
  robotics::RoboticsContext* _robotics = nullptr;
  HandMotion _motion;
  std::vector<std::unique_ptr<Hand>> _hands;
  std::vector<HandLink> _links;
  std::vector<HandSkin> _skins;
  TrackedHand _tracked;
};

} // namespace superdex::web
