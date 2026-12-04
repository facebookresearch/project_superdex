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

#include "proxy_hands.h"

#include <mochi_core/utils/math_utils.h>
#include <superdex_robotics/controllers/controller_mochi_articulated_pose.h>
#include <superdex_robotics/ik/bot_ik.h>
#include <superdex_robotics/ik/bot_ik_config.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <algorithm>
#include <cmath>
#include <string_view>
#include <vector>

namespace superdex::web {

namespace sdr = superdex::robotics;
using mochi::real;
using mochi::Real3;
using mochi::TransformRT;

namespace {

constexpr std::string_view kIKExtension = ".superdex_ik";
// Pose controller gains per kilogram of hand, so that hands of any size respond alike: about 7 Hz
// for the wrist's position, saturated so a hand presses on what stops it with a bounded force, and
// softer joints, as a tracked hand's fingers give when they press.
constexpr real kPositionStiffnessPerKg = 2'000_r; // [N/m/kg]
constexpr real kPositionSaturation = 0.03_r; // [m]
constexpr real kRotationStiffnessPerKg = 25_r; // [N m/rad/kg]
constexpr real kRotationSaturation = 0.6_r; // [rad]
constexpr real kJointStiffnessPerKg = 25_r; // [N m/rad/kg]
constexpr real kJointDampingRatio = 0.02_r; // [s]: joint damping over stiffness
constexpr real kDefaultHandMass = 0.5_r; // [kg]

mochi::PoseControllerParams HandControllerParams(sdr::BotPrefab const& bot, real mass) {
  int const numLinks = static_cast<int>(bot.links.size());
  mochi::PoseControllerParams params(numLinks);
  real const position = kPositionStiffnessPerKg * mass;
  // Critically damped for the hand's mass; the rotation for a hand-sized inertia.
  params.linkPosTracking[0] = {position, 2_r * std::sqrt(position * mass), kPositionSaturation};
  real const rotation = kRotationStiffnessPerKg * mass;
  real const inertia = mass * 0.05_r * 0.05_r;
  params.linkRotTracking[0] = {rotation, 2_r * std::sqrt(rotation * inertia), kRotationSaturation};
  real const joint = kJointStiffnessPerKg * mass;
  for (int link = 1; link < numLinks; ++link) {
    if (bot.joints[link].type != mochi::ArticulatedJointType::Hard) {
      params.jointTracking[link] = {joint, kJointDampingRatio * joint};
    }
  }
  return params;
}

} // namespace

struct ProxyHands::Hand {
  HandSpec spec;
  mochi::Scene* scene = nullptr;
  // Destroyed with the hand.
  sdr::Bot* bot = nullptr;
  sdr::ControllerMochiArticulatedPose* controller = nullptr;
  // The OpenXR hand bot: the hand itself, or what a robot hand is retargeted from.
  sdr::BotPrefab openXR;
  // A robot hand's retargeting.
  sdr::BotIK* ik = nullptr;
  sdr::BotIKConfig config;
  TransformRT outputBaseFromInputBase = TransformRT::Identity();

  Hand() = default;
  Hand(Hand const&) = delete;
  Hand& operator=(Hand const&) = delete;
  Hand(Hand&&) = delete;
  Hand& operator=(Hand&&) = delete;
  ~Hand() {
    if (bot != nullptr) {
      sdr::DestroyBot(scene, bot);
    }
    sdr::BotIK::Destroy(ik);
  }

  // The hand's target for the tracked hand: the bot's root in the world and its joint positions.
  bool Target(TrackedHand const& tracked, sdr::ControllerMochiArticulatedPoseTarget& outTarget) {
    TransformRT const worldFromWrist = spec.worldFromTrack * tracked.worldFromWrist;
    if (ik == nullptr) {
      outTarget.worldFromRoot = worldFromWrist;
      outTarget.poseDofs.assign(tracked.joints.begin(), tracked.joints.end());
      return true;
    }
    // The IK bot's base stays at the origin, and the tracked wrist sits where the retargeting
    // places the OpenXR hand's base relative to it; the robot's root then follows the wrist.
    mochi::ErrorLog error;
    ik->SetInputBotConfiguration(
        openXR,
        mochi::MakeConstSpan(tracked.joints),
        outputBaseFromInputBase,
        config.inputBotScale,
        mochi::MakeConstSpan(config.goals),
        error);
    (void)ik->SolveIK(error);
    if (!error.IsOK()) {
      return false;
    }
    outTarget.worldFromRoot = worldFromWrist * mochi::Invert(outputBaseFromInputBase);
    auto const joints = ik->GetJointPositions();
    outTarget.poseDofs.assign(joints.begin(), joints.end());
    return true;
  }
};

std::unique_ptr<ProxyHands> ProxyHands::Create(
    mochi::Scene* scene,
    std::vector<HandSpec> const& specs,
    HandMotion motion,
    std::string& outError) {
  std::unique_ptr<ProxyHands> hands(new ProxyHands());
  hands->_scene = scene;
  hands->_robotics = sdr::CreateRoboticsContext();
  hands->_motion = std::move(motion);
  hands->_motion.Sample(0.0, hands->_tracked);
  for (HandSpec const& spec : specs) {
    if (!hands->AddHand(spec, outError)) {
      return nullptr;
    }
  }
  return hands;
}

bool ProxyHands::AddHand(HandSpec const& spec, std::string& outError) {
  auto hand = std::make_unique<Hand>();
  hand->scene = _scene;
  hand->spec = spec;
  mochi::Error error;
  sdr::BotPrefab bot;
  if (std::string_view(spec.file).ends_with(kIKExtension)) {
    mochi::DynamicString diagnostic;
    if (!sdr::LoadIKConfig(spec.file, hand->config, diagnostic)) {
      outError = spec.file + ": " + diagnostic.c_str();
      return false;
    }
    hand->openXR = sdr::LoadBotPrefabFromFile(
        sdr::ResolveIKBotPath(spec.file, hand->config.inputBot).c_str(), error);
    if (!error.IsOK()) {
      outError = spec.file + ": " + error.GetDescription();
      return false;
    }
    std::string const botFile = !spec.bot.empty()
        ? spec.bot
        : std::string(sdr::ResolveIKBotPath(spec.file, hand->config.outputBot).c_str());
    bot = sdr::LoadBotPrefabFromFile(botFile, error);
    if (!error.IsOK()) {
      outError = botFile + ": " + error.GetDescription();
      return false;
    }
    hand->outputBaseFromInputBase = hand->config.outputBaseFrameFromInputBaseFrame;
    sdr::BotPrefab ikBot = bot;
    ikBot.worldFromRoot = TransformRT::Identity();
    hand->ik = sdr::BotIK::Create(
        _scene->GetContext(),
        ikBot,
        hand->config.createParams,
        mochi::MakeConstSpan(
            sdr::ToBotIKJointCouplingParams(mochi::MakeConstSpan(hand->config.jointCouplings))),
        error);
    if (hand->ik == nullptr) {
      outError = spec.file + ": " + error.GetDescription();
      return false;
    }
  } else {
    bot = sdr::LoadBotPrefabFromFile(spec.file, error);
    if (!error.IsOK()) {
      outError = spec.file + ": " + error.GetDescription();
      return false;
    }
    hand->openXR = bot;
  }

  // Start where the tracked hand starts.
  sdr::ControllerMochiArticulatedPoseTarget target;
  if (!hand->Target(_tracked, target)) {
    outError = spec.file + ": could not retarget the tracked hand";
    return false;
  }
  // At the origin: a free root's DOFs, which the pose controller targets, are its offset from
  // where the bot is created.
  bot.worldFromRoot = TransformRT::Identity();
  bot.defaultPose.assign(target.poseDofs.begin(), target.poseDofs.end());
  for (auto& link : bot.links) {
    link.hasGravity = false;
  }
  // Bots need distinct names. A bot's skin goes by the bot's name in its contact overrides.
  std::string const name = bot.name.c_str();
  bool const taken = std::any_of(_hands.begin(), _hands.end(), [&](auto const& other) {
    return name == other->bot->GetBotPrefab().name.c_str();
  });
  if (taken) {
    mochi::DynamicString const distinct = (name + "_" + std::to_string(_hands.size())).c_str();
    for (auto& override : bot.contactOverrides) {
      for (mochi::DynamicString* party : {&override.linkA, &override.linkB}) {
        if (*party == bot.name) {
          *party = distinct;
        }
      }
    }
    bot.name = distinct;
  }
  hand->bot = sdr::CreateBot(_scene, bot, _robotics, error);
  if (!error.IsOK()) {
    outError = spec.file + ": " + error.GetDescription();
    return false;
  }
  mochi::Actor* actor = hand->bot->GetArticulatedActor();
  Real3 const translation = target.worldFromRoot.GetTranslation();
  Real3 const rotation = target.worldFromRoot.GetRotation().ToRotationVector();
  std::vector<real> pose = {
      translation[0], translation[1], translation[2], rotation[0], rotation[1], rotation[2]};
  pose.insert(pose.end(), target.poseDofs.begin(), target.poseDofs.end());
  actor->SetArticulatedPoseFromJoints(mochi::MakeConstSpan(pose), error);
  mochi::Error massError;
  real mass = actor->GetMass(massError);
  if (!massError.IsOK() || !(mass > 0_r)) {
    mass = kDefaultHandMass;
  }
  hand->controller = static_cast<sdr::ControllerMochiArticulatedPose*>(hand->bot->CreateController(
      sdr::ControllerMochiArticulatedPose::TypeName(), "proxy_hand", error));
  if (hand->controller == nullptr) {
    outError = spec.file + ": " + error.GetDescription();
    return false;
  }
  sdr::ControllerMochiArticulatedPoseParams params;
  params.poseControllerParams = HandControllerParams(hand->bot->GetBotPrefab(), mass);
  hand->controller->SetParams(params, error);
  hand->controller->Initialize(/*removeExisting=*/true, error);
  if (!error.IsOK()) {
    outError = spec.file + ": " + error.GetDescription();
    return false;
  }

  sdr::BotPrefab const& created = hand->bot->GetBotPrefab();
  mochi::DynamicArray<mochi::DynamicString> linkNames;
  for (auto const& link : created.links) {
    linkNames.push_back(link.name);
  }
  mochi::DynamicArray<bool> const hidden =
      sdr::ComputeSkinHiddenLinks(created, mochi::MakeConstSpan(linkNames));
  mochi::DynamicArray<bool> const covered =
      sdr::ComputeSkinCoveredLinks(created, mochi::MakeConstSpan(linkNames), nullptr);
  for (int link = 0; link < static_cast<int>(created.links.size()); ++link) {
    auto const& prefabLink = created.links[link];
    HandLink handLink;
    handLink.name = std::string(created.name.c_str()) + "/" + prefabLink.name.c_str();
    handLink.actor = actor->GetHandle();
    handLink.link = link;
    if (!hidden[link]) {
      handLink.renderModelFile = prefabLink.renderModelFile.c_str();
    }
    handLink.linkFromRenderModel =
        TransformRT(prefabLink.renderModelRotation, prefabLink.renderModelTranslation);
    handLink.renderModelScale = prefabLink.renderModelScale;
    handLink.collides = !covered[link];
    _links.push_back(handLink);
  }
  if (created.skin.has_value() && !created.skin->renderModelFile.empty()) {
    HandSkin skin;
    skin.name = std::string(created.name.c_str()) + "/skin";
    skin.actor = actor->GetHandle();
    skin.renderModelFile = created.skin->renderModelFile.c_str();
    skin.boneFromModel =
        TransformRT(created.skin->renderModelRotation, created.skin->renderModelTranslation);
    skin.renderModelScale = created.skin->renderModelScale;
    for (int const link :
         sdr::ComputeSkinBoneLinkIndices(created, mochi::MakeConstSpan(linkNames))) {
      skin.boneLinks.push_back(link == sdr::kIndexNone ? -1 : link);
    }
    _skins.push_back(skin);
  }
  _hands.push_back(std::move(hand));
  return true;
}

ProxyHands::~ProxyHands() {
  _hands.clear();
  sdr::DestroyRoboticsContext(_robotics);
}

void ProxyHands::Update(double time) {
  _motion.Sample(time, _tracked);
  sdr::ControllerMochiArticulatedPoseTarget target;
  for (auto& hand : _hands) {
    // A hand whose retargeting fails, which it logs, keeps its last target.
    if (hand->Target(_tracked, target)) {
      mochi::ErrorLog error;
      (void)hand->controller->ComputeOutput({}, target, error);
    }
  }
}

double ProxyHands::GetDuration() const {
  return _motion.GetDuration();
}

std::vector<HandLink> const& ProxyHands::GetLinks() const {
  return _links;
}

std::vector<HandSkin> const& ProxyHands::GetSkins() const {
  return _skins;
}

void ProxyHands::GetTrackedBones(std::vector<std::pair<Real3, Real3>>& outBones) const {
  outBones.clear();
  mochi::DynamicArray<TransformRT> rootFromLinks;
  for (auto const& hand : _hands) {
    mochi::ErrorLog error;
    sdr::ComputeLinkTransformsFromPose(
        hand->openXR,
        mochi::MakeConstSpan(_tracked.joints),
        rootFromLinks,
        sdr::LinkTransformSpace::RootFromParent,
        error);
    if (!error.IsOK()) {
      continue;
    }
    TransformRT const worldFromWrist = hand->spec.worldFromTrack * _tracked.worldFromWrist;
    for (int link = 0; link < static_cast<int>(rootFromLinks.size()); ++link) {
      Real3 const from = worldFromWrist.TransformPoint(rootFromLinks[link].GetTranslation());
      for (int const child : hand->openXR.links[link]._childrenIndices) {
        outBones.emplace_back(
            from, worldFromWrist.TransformPoint(rootFromLinks[child].GetTranslation()));
      }
    }
  }
}

} // namespace superdex::web
