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

#include <superdex_lab/lab_authoring.h>
#include <superdex_lab/task_env_config.h>

#include "dr/apply.h"
#include "robot_setup.h"

#include <superdex/control/golden_collision.h>

#include <superdex_lab/names.h>
#include <superdex_lab/params.h>
#include <superdex_lab/robots.h>

#include <superdex_robotics/utils/bot_overrides.h>

#include <mochi_core/solvers/nonlinear_solver_params.h>
#include <mochi_core/utils/json_utils.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

// The lab file's maps, which the loader reads entry by entry.
constexpr std::string_view kSlotsKey = "slots";
constexpr std::string_view kPoseClassesKey = "poseClasses";
constexpr std::string_view kObjectFramesKey = "objectFrames";
constexpr std::string_view kVariantsKey = "variants";

/* Whether `name` can name a lab image (CameraImageSpec::name). */
bool IsImageName(std::string_view name) {
  auto const word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
  return !name.empty() && !std::isdigit(static_cast<unsigned char>(name.front())) &&
      std::all_of(name.begin(), name.end(), word) && name != "actor" && name != "critic";
}

/* Whether `params` is a JSON object; empty params are the empty object. */
bool IsObject(std::string const& params) {
  mochi::Error error;
  return params.empty() || mochi::ParseJsonFromString(params, error).is<picojson::object>();
}

/* Reads the map `key` of `root` entry by entry, each into a fresh value: Simple Reflection reads
   every entry of a map into one value, so an entry would keep the keys it lacks from the entry
   before it. Returns the entries' issues. */
template <typename T>
int ReadMapEntries(
    picojson::value const& root,
    std::string_view key,
    std::unordered_map<std::string, T>& out) {
  picojson::object const& fields = root.get<picojson::object>();
  auto const found = fields.find(std::string{key});
  if (found == fields.end()) {
    return 0;
  }
  out.clear();
  int issues = 0;
  for (auto const& [name, value] : found->second.get<picojson::object>()) {
    T entry;
    SReflect::IssueList entryIssues;
    SReflect::FromJsonString(
        entry, value.serialize(), SReflect::DeserializeFlags::Default, &entryIssues);
    issues += static_cast<int>(entryIssues.size());
    out.emplace(name, std::move(entry));
  }
  return issues;
}

bool InRange(std::array<double, 2> const& range) {
  return range[0] <= range[1];
}

bool ValidRelStepTol(std::optional<mochi::real> const& tolerance) {
  return !tolerance || (*tolerance >= 0 && std::isfinite(*tolerance));
}

/* A problem with a contactPairs entry, or empty. Mochi checks each field's own range when the env
   sets it. */
std::string CheckContactPair(ContactPairSpec const& spec) {
  if (!spec.pair.starts_with("pair/") || spec.pair.find('|') == std::string::npos) {
    return "pair is pair/<selector>|<selector>";
  }
  mochi::ContactPairParamsOverride const& p = spec.params;
  if (p == mochi::ContactPairParamsOverride{}) {
    return "params sets no field";
  }
  for (std::optional<mochi::real> const* value :
       {&p.penaltyCoefficient,
        &p.frictionFalloffVel,
        &p.preslidingDisplacement,
        &p.viscousFrictionCoefficient,
        &p.coulombFrictionCoefficient,
        &p.normalViscousDampingCoefficient}) {
    if (*value && (**value < 0 || !std::isfinite(**value))) {
      return "each field is finite and not negative";
    }
  }
  return {};
}

/* A problem with one feature list's entries (see LoadLabFile), or empty. Names default to the
   features. */
std::string
CheckFeatures(std::vector<FeatureSpec>& features, std::string const& list, bool record) {
  std::set<std::string, std::less<>> names;
  for (size_t i = 0; i < features.size(); ++i) {
    FeatureSpec& f = features[i];
    std::string const at = list + "[" + std::to_string(i) + "]: ";
    if (f.feature.empty()) {
      return at + "a feature needs a \"feature\"";
    }
    if (f.name.empty()) {
      f.name = f.feature;
    }
    using Noise = FeatureSpec::Noise;
    bool const noiseFits = std::isfinite(f.noiseLow) && std::isfinite(f.noiseHigh) &&
        std::isfinite(f.noiseStd) &&
        ((f.noise == Noise::Uniform && f.noiseLow <= f.noiseHigh && f.noiseStd == 0.0) ||
         (f.noise == Noise::Gaussian && f.noiseStd >= 0.0 && f.noiseLow == 0.0 &&
          f.noiseHigh == 0.0) ||
         (f.noise == Noise::None && f.noiseLow == 0.0 && f.noiseHigh == 0.0 && f.noiseStd == 0.0));
    if (!noiseFits) {
      return at +
          "noise values are finite; Uniform takes noiseLow <= noiseHigh, Gaussian noiseStd >= 0";
    }
    bool const injects = f.noiseInjectProb > 0.0;
    if (injects && f.noise == Noise::None) {
      return at + "feature '" + f.name + "' injects outliers (noiseInjectProb) but has no noise";
    }
    if (f.noiseInjectProb < 0.0 || f.noiseInjectProb > 1.0 || f.noiseInjectUniform < 0.0 ||
        !std::isfinite(f.noiseInjectUniform) ||
        (!injects && (f.noiseInjectSo3 || f.noiseInjectUniform > 0.0)) ||
        (f.noiseInjectSo3 && f.noiseInjectUniform > 0.0)) {
      return at +
          "noise injection takes noiseInjectProb in (0, 1] and either noiseInjectUniform >= 0 or "
          "noiseInjectSo3";
    }
    if (f.noiseInjectSo3 && !f.feature.ends_with(names::kRot6dMjlabSuffix)) {
      return at + "feature '" + f.name + "' injects rotations but is no rot6d_mjlab";
    }
    if (f.normalizedLimits != names::kSoftLimits && f.normalizedLimits != names::kHardLimits) {
      return at + "feature '" + f.name + R"(': normalizedLimits must be "soft" or "hard")";
    }
    if ((!f.normalizedClip || f.normalizedLimits != names::kSoftLimits) &&
        !f.feature.ends_with(std::string{"."} + std::string{names::kJointsNormalized}) &&
        !f.feature.ends_with(std::string{"."} + std::string{names::kTargetErrorNormalized})) {
      return at + "feature '" + f.name +
          "': normalizedClip and normalizedLimits are for <group>.joints.normalized and "
          "<group>.target_error.normalized";
    }
    if (f.keys.empty() == (f.feature == names::kDr)) {
      return at + "feature '" + f.name + R"(': "dr", and only it, takes "keys")";
    }
    if (f.history < 1 || (f.clip && !InRange(*f.clip)) ||
        !std::all_of(f.scale.begin(), f.scale.end(), [](float s) { return std::isfinite(s); })) {
      return at + "history must be at least 1, clip [low, high] and scale finite";
    }
    if (record && (f.noise != Noise::None || f.history != 1)) {
      return at + "record '" + f.name + "' cannot have noise or history";
    }
    if (!names.insert(f.name).second) {
      return at + "two features are named '" + f.name + "'";
    }
  }
  return {};
}

/* A problem with the action slices that needs no scene, or empty; TaskEnv checks the rest against
   each controller's input. */
std::string CheckActions(std::vector<ActionSpec> const& actions) {
  std::set<std::string, std::less<>> controllers;
  for (size_t i = 0; i < actions.size(); ++i) {
    ActionSpec const& a = actions[i];
    std::string const at = "actions[" + std::to_string(i) + "]: ";
    if (a.controller.empty()) {
      return at + "an action slice needs a \"controller\"";
    }
    if (!a.command.empty() && a.command != names::kCommandVelocity &&
        a.command != names::kCommandEffort) {
      return at + R"(command must be "velocity" or "effort")";
    }
    std::string const part = !a.posture.empty() ? "posture"
        : !a.stream.empty()                     ? "stream"
                                                : a.command;
    if (!controllers.insert(a.controller + "." + part).second) {
      return at + "two action slices drive controller " + a.controller +
          (part.empty() ? "" : "'s " + part);
    }
    if (!a.posture.empty() && a.posture != "delta" && a.posture != "absolute") {
      return at + R"(posture must be "delta" or "absolute")";
    }
    // Any option of an input slice or a command beyond its controller and scale.
    bool const options = !a.command.empty() || !a.deltaFrom.empty() ||
        a.offset != names::kOffsetInitial || a.clip || !a.clipEach.empty() || !a.maxStep.empty() ||
        !a.maxLead.empty() || JointTargetClampOf(a) != names::kJointTargetClampNone || a.ema ||
        a.warmupS != 0.0 || a.substeps || !a.closureMode.empty() || a.translationOnly ||
        !a.frame.empty() || !a.workspace.empty() || a.maxTilt || !a.gainCommand.empty() ||
        !a.gainPositionRamp.empty() || !a.gainRotationRampDeg.empty() || !a.actionMap.empty();
    if (!a.stream.empty() && a.posture.empty() &&
        (options || a.scale != std::vector<mochi::real>{1.0})) {
      return at + "a stream takes no action values";
    }
    if (!a.posture.empty() && (options || a.stream.empty())) {
      return at + "a posture slice takes a scale and needs a stream";
    }
    if (!a.command.empty() &&
        (!a.deltaFrom.empty() || a.offset != names::kOffsetInitial || !a.maxStep.empty() ||
         !a.maxLead.empty() || JointTargetClampOf(a) != names::kJointTargetClampNone || a.ema ||
         a.warmupS != 0.0 || a.substeps || !a.closureMode.empty() || a.translationOnly ||
         !a.gainCommand.empty() || a.noiseStd != 0 || a.targetConstraints)) {
      return at + "a " + a.command + " command takes scale and clip or clipEach only";
    }
    if (!a.jointTargetClamp.empty() && a.jointTargetClamp != names::kJointTargetClampNone &&
        a.jointTargetClamp != names::kJointTargetClampLimits &&
        a.jointTargetClamp != names::kJointTargetClampSoftLimits) {
      return at + R"(jointTargetClamp must be "none", "limits" or "soft_limits")";
    }
    if (!a.jointTargetClamp.empty() && (a.clampToSoftLimits || a.clampToLimits)) {
      return at +
          "jointTargetClamp replaces the deprecated clampToSoftLimits and clampToLimits: set "
          "jointTargetClamp alone";
    }
    bool const fromTarget = a.deltaFrom == names::kDeltaFromTarget ||
        a.deltaFrom == names::kDeltaFromFilter || a.deltaFrom == names::kDeltaFromStop;
    if (!a.deltaFrom.empty() && !fromTarget && a.deltaFrom != names::kDeltaFromMeasured) {
      return at + R"(deltaFrom must be "target", "measured", "filter" or "stop")";
    }
    bool const outputOffset = !OffsetOutputOf(a).empty();
    if (a.offset != names::kOffsetInitial && a.offset != names::kOffsetZero &&
        a.offset != names::kOffsetMidRange && !outputOffset) {
      return at +
          R"(offset must be "initial", "zero", "mid_range" or a component output "<instance>.<output>")";
    }
    if (a.offset == names::kOffsetMidRange && !a.deltaFrom.empty()) {
      return at + R"(offset "mid_range" is for absolute slices, without deltaFrom)";
    }
    bool const heldPose = a.deltaFrom == names::kDeltaFromTarget &&
        (!a.frame.empty() || !a.workspace.empty() || a.maxTilt);
    if (outputOffset && ((!a.deltaFrom.empty() && !heldPose) || !a.closureMode.empty())) {
      return at + "offset '" + a.offset +
          "', a component output, is for absolute slices without closureMode, and for pose deltas "
          "from the target with frame, workspace or maxTilt";
    }
    if (a.scale.empty() || !std::all_of(a.scale.begin(), a.scale.end(), [](mochi::real s) {
          return std::isfinite(s);
        })) {
      return at + "scale needs finite values";
    }
    auto const fraction = [](std::optional<mochi::real> v) { return !v || (*v > 0 && *v <= 1); };
    if ((a.clip && !(*a.clip > 0)) || !fraction(a.ema) || !(a.warmupS >= 0.0)) {
      return at + "clip must be positive, ema in (0, 1], warmupS not negative";
    }
    if (!a.clipEach.empty() &&
        (a.clip ||
         !std::all_of(a.clipEach.begin(), a.clipEach.end(), [](mochi::real c) { return c > 0; }))) {
      return at + "clipEach takes positive values, and replaces clip: set one of them";
    }
    if (!(a.noiseStd >= 0 && std::isfinite(a.noiseStd))) {
      return at + "noiseStd must be non-negative and finite";
    }
    auto const bound = [](std::vector<mochi::real> const& v) {
      return v.empty() || (v.size() == 2 && std::all_of(v.begin(), v.end(), [](mochi::real x) {
                             return x > 0 && std::isfinite(x);
                           }));
    };
    if (!bound(a.maxStep) || !std::all_of(a.maxLead.begin(), a.maxLead.end(), [](mochi::real x) {
          return x > 0 && std::isfinite(x);
        })) {
      return at + "maxStep is [translation, rotation], positive; maxLead's values are positive";
    }
    if (!a.maxStep.empty() && a.deltaFrom != names::kDeltaFromMeasured &&
        a.deltaFrom != names::kDeltaFromTarget) {
      return at + "maxStep bounds deltas from the measured pose or the target";
    }
    if (!a.frame.empty() && a.frame != names::kBaseFrame && a.frame != names::kWorldFrame) {
      return at + R"(frame must be "base" or "world")";
    }
    if (!(a.workspace.empty() || a.workspace.size() == 1 || a.workspace.size() == 3) ||
        !std::all_of(a.workspace.begin(), a.workspace.end(), [](mochi::real w) { return w > 0; }) ||
        (a.maxTilt && !(*a.maxTilt > 0))) {
      return at + "workspace takes 1 or 3 positive half extents and maxTilt is positive";
    }
    if (!a.actionMap.empty() &&
        (!fromTarget || (a.actionMap != "linear" && a.actionMap != "square"))) {
      return at +
          "actionMap is for deltas from the target (deltaFrom \"target\", \"filter\" or "
          "\"stop\"), \"linear\" or \"square\"";
    }
    if (!a.maxLead.empty() && !fromTarget) {
      return at +
          R"(maxLead bounds deltas from the target (deltaFrom "target", "filter" or "stop"))";
    }
    if (a.substeps && (a.deltaFrom != names::kDeltaFromMeasured || a.ema || a.noiseStd != 0)) {
      return at +
          "substeps is for deltas from the measured input (deltaFrom \"measured\"), without ema "
          "or noiseStd";
    }
    if (!a.closureMode.empty() &&
        ((a.closureMode != names::kClosureBinary && a.closureMode != names::kClosureSigned) ||
         !a.deltaFrom.empty())) {
      return at + R"(closureMode is "binary" or "signed", of an absolute closure)";
    }
    if (a.closureCenter &&
        (a.closureMode != names::kClosureSigned || !std::isfinite(*a.closureCenter) ||
         *a.closureCenter <= 0 || *a.closureCenter >= 1)) {
      return at + "closureCenter is in (0, 1), of a signed closure";
    }
    if (a.translationOnly && (a.deltaFrom.empty() || a.ema || a.noiseStd != 0)) {
      return at + "translationOnly is for pose deltas, without ema or noiseStd";
    }
    auto const ramp = [](std::vector<double> const& r) {
      return r.size() == 2 && r[0] >= 0.0 && r[0] < r[1];
    };
    if (a.gainCommand.empty()
            ? (!a.gainPositionRamp.empty() || !a.gainRotationRampDeg.empty() || a.gainMin != 0.1)
            : (!fromTarget || !(a.gainMin > 0.0 && a.gainMin <= 1.0) || !ramp(a.gainPositionRamp) ||
               !ramp(a.gainRotationRampDeg))) {
      return at +
          "gainCommand is for deltas from the target (deltaFrom \"target\", \"filter\" or \"stop\"), with gainMin in (0, 1] "
          "and gainPositionRamp and gainRotationRampDeg each [lo, hi], 0 <= lo < hi";
    }
  }
  return {};
}

/* A problem with the legacy action path in a lab that is not a legacy-parity lab, or empty. */
std::string CheckLegacyParity(LabConfig const& config) {
  if (config.legacyParity) {
    return {};
  }
  if (config.actionHoldProbability != 0.0 ||
      std::any_of(config.actions.begin(), config.actions.end(), [](ActionSpec const& a) {
        return a.noiseStd != 0 || a.targetConstraints;
      })) {
    return "actionHoldProbability, noiseStd and targetConstraints are the legacy action path, for "
           "legacyParity labs only";
  }
  if (config.deskLoad.mass != 0.0) {
    return "deskLoad is the legacy Desk load, for legacyParity labs only";
  }
  return {};
}

/* A problem with the shared IK (LabConfig::sharedIk), or empty. */
std::string CheckSharedIk(LabConfig const& config) {
  SharedIk const& shared = config.sharedIk;
  std::size_t sharedArms = 0;
  for (auto const& [slot, choice] : config.slots) {
    auto const arm = choice.controllers.find("arm");
    sharedArms += arm != choice.controllers.end() && arm->second == "shared_ik" ? 1 : 0;
  }
  if (shared.spec.empty()) {
    return sharedArms == 0 ? std::string{} : "an arm controller shared_ik needs sharedIk's spec";
  }
  if (config.slots.empty() || sharedArms != config.slots.size()) {
    return R"(sharedIk drives the arm of every slot: give each slot "arm": "shared_ik")";
  }
  if (!IsObject(shared.specOverrides)) {
    return "sharedIk's specOverrides is an object";
  }
  if (shared.gravityCompensation != "full" && shared.gravityCompensation != "none") {
    return R"(sharedIk's gravityCompensation is "full" or "none")";
  }
  if (shared.targetFilter != "spec" && shared.targetFilter != "none") {
    return R"(sharedIk's targetFilter is "spec" or "none")";
  }
  if (shared.targetFilter == "none" &&
      shared.specOverrides.find("\"target_filter\"") != std::string::npos) {
    return "sharedIk's targetFilter none removes the spec's target_filter: set it there or drop it";
  }
  if (std::any_of(config.actionFilters.begin(), config.actionFilters.end(), [](auto const& f) {
        return f.controller == "arm" || f.controller.ends_with(".arm");
      })) {
    return "a shared_ik arm takes no action filter: its controller shapes its own targets";
  }
  return {};
}

/* A problem with the action filters, or empty. */
std::string CheckActionFilters(LabConfig const& config) {
  std::set<std::string, std::less<>> controllers;
  for (size_t i = 0; i < config.actionFilters.size(); ++i) {
    ActionFilterSpec const& f = config.actionFilters[i];
    std::string const at = "actionFilters[" + std::to_string(i) + "]: ";
    if (f.kind != "ruckig" && f.kind != "diff_ik" && f.kind != "joint_qp") {
      return at + "unknown action filter '" + f.kind + "'";
    }
    bool const jointQp = f.kind == "joint_qp";
    bool const drivesArm = f.controller == "arm" ||
        (NamesSlots(config) && f.controller.ends_with(".arm") &&
         config.slots.contains(f.controller.substr(0, f.controller.size() - 4)));
    if (!jointQp &&
        (!f.positionMargin.empty() || !f.collisionGeometry.empty() ||
         !f.collisionRelaxation.empty())) {
      return at + "positionMargin, collisionGeometry and collisionRelaxation are joint_qp's";
    }
    if (jointQp &&
        ((!f.collisionRelaxation.empty() && f.collisionRelaxation != "brake_every_joint" &&
          f.collisionRelaxation != "brake" && f.collisionRelaxation != "minimum_violation") ||
         !drivesArm ||
         !std::all_of(f.positionMargin.begin(), f.positionMargin.end(), [](mochi::real m) {
           return std::isfinite(m) && m >= 0;
         }))) {
      return at +
          R"(joint_qp drives controller arm; its collisionRelaxation is "brake_every_joint" (old spelling "brake" accepted) or "minimum_violation" and its positionMargin finite and not negative)";
    }
    if (jointQp && !f.collisionGeometry.empty() && IsComposedLab(config) &&
        !config.collisionPolicy.empty()) {
      return at + "joint_qp collisionGeometry conflicts with composed collisionPolicy";
    }
    bool const hasCollision =
        !f.collisionGeometry.empty() || (IsComposedLab(config) && !config.collisionPolicy.empty());
    if (!f.collisionObjects.empty() && (!jointQp || !hasCollision)) {
      return at + "collisionObjects is joint_qp's, with a collisionGeometry";
    }
    if (f.faultOnPredictedOverlap && (!jointQp || !hasCollision)) {
      return at + "faultOnPredictedOverlap is joint_qp's, with a collisionGeometry";
    }
    if (!f.obstacleInfeasible.empty() && (!jointQp || !hasCollision)) {
      return at + "obstacleInfeasible is joint_qp's, with a collisionGeometry";
    }
    if (!f.obstacleInfeasible.empty() && f.obstacleInfeasible != "relax" &&
        f.obstacleInfeasible != "brake" && f.obstacleInfeasible != "fault") {
      return at + R"(obstacleInfeasible is "relax", "brake" or "fault")";
    }
    if (f.obstacleInfeasible == "fault" && !f.collisionRelaxation.empty()) {
      return at + R"(collisionRelaxation is unused with obstacleInfeasible "fault")";
    }
    bool const brake = f.obstacleInfeasible == "brake";
    if (brake && (!f.obstacleMaxBrakes || !f.obstacleFloorSlackM)) {
      return at + R"(obstacleInfeasible "brake" needs obstacleMaxBrakes and obstacleFloorSlackM)";
    }
    if (f.obstacleMaxBrakes && (!brake || *f.obstacleMaxBrakes <= 0)) {
      return at + R"(obstacleMaxBrakes is a positive count, with obstacleInfeasible "brake")";
    }
    if (f.obstacleFloorSlackM &&
        (!brake || !std::isfinite(*f.obstacleFloorSlackM) || *f.obstacleFloorSlackM < 0.0 ||
         *f.obstacleFloorSlackM >= kJointQpSafetyDistance)) {
      return at +
          R"(obstacleFloorSlackM is a finite slack of at least 0 m, below the 0.005 m safety distance, with obstacleInfeasible "brake")";
    }
    if (!f.solveFailure.empty() && !jointQp) {
      return at + "solveFailure is joint_qp's";
    }
    if (!f.solveFailure.empty() && f.solveFailure != "brake_and_fault" &&
        f.solveFailure != "fault") {
      return at + R"(solveFailure is "brake_and_fault" or "fault")";
    }
    if (!f.effortInfeasible.empty() && !jointQp) {
      return at + "effortInfeasible is joint_qp's";
    }
    if (!f.effortInfeasible.empty() && f.effortInfeasible != "drop" &&
        f.effortInfeasible != "fault") {
      return at + R"(effortInfeasible is "drop" or "fault")";
    }
    if (!f.startInsideSafety.empty() && (!jointQp || !hasCollision)) {
      return at + "startInsideSafety is joint_qp's, with a collisionGeometry";
    }
    if (!f.startInsideSafety.empty() && f.startInsideSafety != "hold_gap" &&
        f.startInsideSafety != "fault") {
      return at + R"(startInsideSafety is "hold_gap" or "fault")";
    }
    if (!f.seedCommand.empty() && f.kind != "diff_ik") {
      return at + "seedCommand is diff_ik's";
    }
    if (f.controller.empty() || !controllers.insert(f.controller).second) {
      return at + "an action filter needs a \"controller\" no other filter shapes";
    }
    if (std::any_of(config.actions.begin(), config.actions.end(), [&f](ActionSpec const& a) {
          return a.command == names::kCommandVelocity && a.controller == f.controller;
        })) {
      return at + "the filter and a velocity command both set " + f.controller +
          "'s velocity targets";
    }
    if (f.kind == "diff_ik") {
      if (!f.maxVelocity.empty() || !f.maxAcceleration.empty() || !f.maxJerk.empty() ||
          !drivesArm || !IsObject(f.specOverrides)) {
        return at +
            "diff_ik drives controller arm, takes no limits, and its specOverrides is an object";
      }
      bool const mjlab = f.solver == names::kDiffIkMjlabSolver;
      if ((!mjlab && !f.solver.empty() && f.solver != names::kDiffIkSpecSolver) ||
          (mjlab && !f.specOverrides.empty()) || !(f.damping >= 0.0) || !(f.maxDq > 0.0) ||
          !(f.jointLimitWeight >= 0.0) ||
          (!mjlab && (f.damping != 0.05 || f.maxDq != 0.5 || f.jointLimitWeight != 0.0))) {
        return at +
            "diff_ik's solver is \"spec\" or \"mjlab\"; damping, maxDq (above 0) and "
            "jointLimitWeight, not negative, are mjlab's, which takes no specOverrides";
      }
      if (f.targetFilter != "spec" &&
          (f.targetFilter != "none" || mjlab || !f.seedCommand.empty() ||
           f.specOverrides.find("\"target_filter\"") != std::string::npos)) {
        return at +
            "diff_ik's targetFilter is \"spec\" or \"none\", and none is the spec solver's, "
            "without a seedCommand or a target_filter in its specOverrides";
      }
      continue;
    }
    if (f.targetFilter != "spec") {
      return at + "targetFilter is diff_ik's";
    }
    if (!f.specOverrides.empty() || !f.solver.empty() || f.damping != 0.05 || f.maxDq != 0.5 ||
        f.jointLimitWeight != 0.0) {
      return at + "specOverrides, solver, damping, maxDq and jointLimitWeight are diff_ik's";
    }
    if (f.maxVelocity.empty() && f.maxAcceleration.empty() && f.maxJerk.empty()) {
      continue;
    }
    for (std::vector<mochi::real> const* limits :
         {&f.maxVelocity, &f.maxAcceleration, &f.maxJerk}) {
      if (limits->empty() || !std::all_of(limits->begin(), limits->end(), [](mochi::real v) {
            return std::isfinite(v) && v > 0;
          })) {
        return at +
            "maxVelocity, maxAcceleration and maxJerk need finite, positive values, or none of them";
      }
    }
  }
  return {};
}

enum class TermList : uint8_t { Rewards, Metrics, Curricula };

/* A problem with a reward, metric or curriculum list (`list` says which, `listName` names it), or
   empty. `names` holds the names of the terms checked before: names are unique over all lists. */
std::string CheckTerms(
    std::vector<TermSpec> const& terms,
    TermList list,
    std::string const& listName,
    std::set<std::string, std::less<>>& names) {
  for (size_t i = 0; i < terms.size(); ++i) {
    TermSpec const& t = terms[i];
    std::string const at = listName + "[" + std::to_string(i) + "]: ";
    if (t.name.empty() || t.kind.empty() || !IsObject(t.params)) {
      return at + R"(a term needs a "name", a "kind" and params that are an object)";
    }
    using Reduce = TermSpec::Reduce;
    bool const ownSettings = list == TermList::Rewards
        ? t.reduce == Reduce::Mean && t.global.empty()
        : list == TermList::Metrics
        ? t.weight == 1.0 && t.weightGlobal.empty() && t.global.empty()
        : t.weight == 1.0 && t.weightGlobal.empty() && t.reduce == Reduce::Mean;
    if (!ownSettings) {
      return at +
          "weight and weightGlobal are a reward's, reduce a metric's and global a "
          "curriculum's";
    }
    // A weight of 1 is the default: the reward's weight then comes from its global alone.
    if (!t.weightGlobal.empty() && t.weight != 1.0) {
      return at + "a reward takes a weight or a weightGlobal, not both";
    }
    if (!names.insert(t.name).second) {
      return at + "another reward, metric or curriculum is named '" + t.name + "'";
    }
  }
  return {};
}

/* Whether `field` is a `controller.spec.*` path targeting model-owned armature or joint limits
   forbidden on composed slots. */
bool IsForbiddenComposedControllerSpecField(std::string_view field) {
  constexpr std::string_view kPrefix = "controller.spec.";
  if (!field.starts_with(kPrefix)) {
    return false;
  }
  std::string_view const rest = field.substr(kPrefix.size());
  std::size_t const dot = rest.find('.');
  std::string_view const topKey = dot == std::string_view::npos ? rest : rest.substr(0, dot);
  return topKey == "armature" || topKey == "effort_limits" || topKey == "velocity_limits" ||
      topKey == "position_lower" || topKey == "position_upper" || topKey == "velocity_envelope";
}

std::string CheckCollisionPolicyAndObstacles(LabConfig const& config) {
  if (config.collisionPolicy.empty() && config.dynamicObstacles.empty()) {
    return {};
  }
  control::CollisionPolicy pol;
  std::string colErr;
  if (!ParseLabCollisionPolicy(config.collisionPolicy, config.dynamicObstacles, pol, colErr)) {
    return colErr;
  }
  if (!pol.dynamicObstacles.empty()) {
    if (!config.sharedIk.spec.empty()) {
      return "dynamicObstacles is not supported with sharedIk";
    }
    if (std::any_of(
            config.actionFilters.begin(),
            config.actionFilters.end(),
            [](ActionFilterSpec const& f) { return f.kind == "diff_ik"; })) {
      return "dynamicObstacles is not supported with diff_ik";
    }
    std::set<std::string> boundBodies;
    for (ActionFilterSpec const& f : config.actionFilters) {
      if (f.kind == "joint_qp") {
        for (auto const& [bodyName, _] : f.collisionObjects) {
          boundBodies.insert(bodyName);
        }
      }
    }
    for (control::DynamicObstacleSlot const& obs : pol.dynamicObstacles) {
      if (!boundBodies.contains(obs.name)) {
        return "dynamicObstacles: slot '" + obs.name +
            "' is not bound by any joint_qp collisionObjects entry";
      }
    }
  }
  return {};
}

/* A problem with the events, commands, terminations, globals or pose classes, or empty. */
std::string CheckParts(LabConfig const& config) {
  std::set<std::string, std::less<>> names;
  auto const check = [&names](
                         std::string const& at,
                         std::string const& name,
                         std::string const& kind,
                         std::string const& params) -> std::string {
    if (name.empty() || kind.empty() || name.find('.') != std::string::npos || !IsObject(params)) {
      return at + R"(: needs a "kind", a "name" without dots and params that are an object)";
    }
    // Its random streams are "<name>/<key>" (StepContext::Random); these prefix other streams.
    if (name == "collector" || name == "cli" || name == "dr") {
      return at + ": '" + name + "' names the Collector's, the CLI's or DR's random streams";
    }
    if (!names.insert(name).second) {
      return at + ": another event or command is named '" + name + "'";
    }
    return {};
  };
  for (size_t i = 0; i < config.events.size(); ++i) {
    EventSpec const& e = config.events[i];
    std::string const at = "events[" + std::to_string(i) + "]";
    if (std::string problem = check(at, e.name, e.kind, e.params); !problem.empty()) {
      return problem;
    }
    if (e.kind == kRandomizeField) {
      std::string problem;
      dr::Entry const entry = RandomizeFieldEntry(e, problem);
      if (!problem.empty()) {
        return at + " (" + e.name + "): " + problem;
      }
      if (IsComposedLab(config) &&
          IsForbiddenComposedControllerSpecField(
              std::string_view{entry.field.c_str(), entry.field.size()})) {
        return at + " (" + e.name + "): '" + std::string{entry.field.c_str()} +
            "' cannot randomize model-owned armature/limits on a composed slot";
      }
    }
  }
  for (size_t i = 0; i < config.commands.size(); ++i) {
    CommandSpec const& c = config.commands[i];
    std::string problem = check("commands[" + std::to_string(i) + "]", c.name, c.kind, c.params);
    if (!problem.empty()) {
      return problem;
    }
  }
  for (size_t i = 0; i < config.terminations.size(); ++i) {
    TerminationSpec const& t = config.terminations[i];
    if (t.name.empty() || t.feature.empty()) {
      return "terminations[" + std::to_string(i) + "]: a termination needs a name and a feature";
    }
    if (t.timeOut && t.success) {
      return "terminations[" + std::to_string(i) + "] (" + t.name +
          "): a termination ends the episode one way: timeOut or success, not both";
    }
  }
  names.clear();
  for (GlobalSpec const& global : config.globals) {
    if (global.name.empty() || !names.insert(global.name).second) {
      return "globals: each global needs a name of its own ('" + global.name + "')";
    }
    if (!global.evalValue) {
      return "globals: '" + global.name +
          "' needs an \"eval\" value, the value evaluations run at (its \"default\" is where "
          "training starts)";
    }
  }
  for (auto const& [name, c] : config.poseClasses) {
    constexpr std::array<double, 2> kNone{};
    if (!InRange(c.posX) || !InRange(c.posY) || !InRange(c.posZ) || !InRange(c.yaw) ||
        !InRange(c.roll) || !InRange(c.pitch)) {
      return std::string{kPoseClassesKey} + "." + name +
          ": each range is [low, high] with low <= high";
    }
    if (c.uniformRotation && (c.yaw != kNone || c.roll != kNone || c.pitch != kNone)) {
      return std::string{kPoseClassesKey} + "." + name +
          ": uniformRotation replaces yaw, roll and pitch";
    }
  }
  auto const range = [](std::array<double, 2> const& r) {
    return std::isfinite(r[0]) && std::isfinite(r[1]) && 0.0 <= r[0] && r[0] <= r[1];
  };
  if (!range(config.basePose.radius) || !range(config.basePose.rotation)) {
    return "basePose: radius and rotation are ranges [lo, hi] with 0 <= lo <= hi";
  }
  return {};
}

/* A problem with the scalar settings, the slots or the DR entries, or empty. */
bool IsFilesystemRelativePath(std::string_view p) {
  if (p.empty() || p.starts_with("//") || p.starts_with("@")) {
    return false;
  }
  return std::filesystem::path{p}.is_relative();
}

void RebasePathString(
    std::filesystem::path const& parentDir,
    std::filesystem::path const& leafDir,
    std::string& value) {
  if (!IsFilesystemRelativePath(value)) {
    return;
  }
  std::filesystem::path const resolved = (parentDir / value).lexically_normal();
  std::filesystem::path const fromLab = resolved.lexically_relative(leafDir.lexically_normal());
  value = (fromLab.empty() ? resolved : fromLab).generic_string();
}

void ResolvePathString(std::filesystem::path const& directory, std::string& value) {
  if (!IsFilesystemRelativePath(value)) {
    return;
  }
  value = std::filesystem::absolute(directory / value).lexically_normal().generic_string();
}

/* Makes the path of the file that `calibration` names absolute. The lab file that names it is in
   `directory`, and the lab in `labDirectory`. */
void ResolveCalibrationPath(
    std::filesystem::path const& directory,
    std::filesystem::path const& labDirectory,
    picojson::object& calibration) {
  auto const file = calibration.find("authorityArtifact");
  if (file != calibration.end() && file->second.is<std::string>()) {
    std::filesystem::path const here = std::filesystem::current_path();
    file->second = picojson::value{ResolveAuthorityArtifactPath(
        file->second.get<std::string>(),
        (here / directory).string(),
        (here / labDirectory).string())};
  }
}

void TransformSpawnablePrefabsPaths(
    picojson::value& value,
    std::function<void(std::string&)> const& fn) {
  auto const transformElem = [&fn](picojson::value& elem) {
    if (elem.is<std::string>()) {
      std::string s = elem.get<std::string>();
      fn(s);
      elem = picojson::value{s};
    } else if (elem.is<picojson::object>()) {
      picojson::object& obj = elem.get<picojson::object>();
      if (auto const it = obj.find("path"); it != obj.end() && it->second.is<std::string>()) {
        std::string s = it->second.get<std::string>();
        fn(s);
        it->second = picojson::value{s};
      }
    }
  };
  if (value.is<picojson::array>()) {
    for (picojson::value& elem : value.get<picojson::array>()) {
      transformElem(elem);
    }
  } else if (value.is<picojson::object>()) {
    for (auto& [_, elem] : value.get<picojson::object>()) {
      transformElem(elem);
    }
  }
}

std::string CheckActionInterface(LabConfig const& config) {
  if (config.actionInterface.empty()) {
    return {};
  }
  picojson::value parsed;
  std::string parseError;
  picojson::parse(
      parsed, config.actionInterface.begin(), config.actionInterface.end(), &parseError);
  if (!parseError.empty() || !parsed.is<picojson::object>()) {
    return "actionInterface must be a JSON object";
  }
  for (auto const& [slot, specVal] : parsed.get<picojson::object>()) {
    auto const slotIt = config.slots.find(slot);
    if (slotIt == config.slots.end()) {
      return "actionInterface names unknown slot '" + slot + "'";
    }
    if (!specVal.is<picojson::object>()) {
      return "actionInterface." + slot + " must be an object";
    }
    picojson::object const& spec = specVal.get<picojson::object>();
    for (auto const& [k, _] : spec) {
      if (k != "arm" && k != "end_effector") {
        return "actionInterface." + slot + " has unknown key '" + k + "'";
      }
    }
    SlotBot const& choice = slotIt->second;
    if (auto const armReqIt = spec.find("arm"); armReqIt != spec.end()) {
      if (!armReqIt->second.is<std::string>()) {
        return "actionInterface." + slot + ".arm must be a string";
      }
      std::string const& req = armReqIt->second.get<std::string>();
      if (req != "pose" && req != "joint_positions" && req != "none") {
        return "actionInterface." + slot + R"(.arm must be "pose", "joint_positions" or "none")";
      }
      std::string armCtrl;
      if (auto const cIt = choice.controllers.find("arm"); cIt != choice.controllers.end()) {
        armCtrl = cIt->second;
      }
      std::vector<std::string> armFilters;
      for (ActionFilterSpec const& f : config.actionFilters) {
        if (f.controller == slot + ".arm" || (config.slots.size() == 1 && f.controller == "arm")) {
          armFilters.push_back(f.kind);
        }
      }
      std::string const filterKind = armFilters.empty() ? std::string{} : armFilters.front();
      if (armFilters.size() > 1) {
        return "actionInterface." + slot + ".arm: multiple actionFilters on arm";
      }
      if (req == "none") {
        if (!armCtrl.empty() || !filterKind.empty()) {
          return "actionInterface." + slot +
              ".arm is \"none\", which forbids an arm controller or arm actionFilter";
        }
      } else if (req == "pose") {
        bool const ok =
            ((armCtrl == "jsc_v3" || armCtrl == "idc_jsc") && filterKind == "diff_ik") ||
            ((armCtrl == "osc_v3" || armCtrl == "shared_ik") && filterKind.empty());
        if (!ok) {
          return "actionInterface." + slot +
              ".arm requires \"pose\", incompatible with "
              "controllers.arm='" +
              armCtrl + "' and actionFilter='" + filterKind + "'";
        }
      } else if (req == "joint_positions") {
        bool const ok =
            ((armCtrl == "jsc_v3" || armCtrl == "idc_jsc") &&
             (filterKind.empty() || filterKind == "ruckig" || filterKind == "joint_qp")) ||
            (armCtrl == "actuator" && (filterKind.empty() || filterKind == "ruckig"));
        if (!ok) {
          return "actionInterface." + slot +
              ".arm requires \"joint_positions\", incompatible with "
              "controllers.arm='" +
              armCtrl + "' and actionFilter='" + filterKind + "'";
        }
      }
    }
    if (auto const eeReqIt = spec.find("end_effector"); eeReqIt != spec.end()) {
      if (!eeReqIt->second.is<std::string>()) {
        return "actionInterface." + slot + ".end_effector must be a string";
      }
      std::string const& req = eeReqIt->second.get<std::string>();
      if (req != "joint_positions" && req != "closure" && req != "none") {
        return "actionInterface." + slot +
            R"(.end_effector must be "joint_positions", "closure" or "none")";
      }
      std::string eeCtrl;
      if (auto const cIt = choice.controllers.find("end_effector");
          cIt != choice.controllers.end()) {
        eeCtrl = cIt->second;
      }
      bool const isWidth = eeCtrl == "width" || eeCtrl.starts_with("width:");
      if (req == "none" && !eeCtrl.empty()) {
        return "actionInterface." + slot +
            ".end_effector is \"none\", which forbids an end_effector controller";
      }
      if (req == "closure" && (eeCtrl.empty() || !isWidth)) {
        return "actionInterface." + slot +
            ".end_effector requires \"closure\", incompatible with controllers.end_effector='" +
            eeCtrl + "'";
      }
      if (req == "joint_positions" && (eeCtrl.empty() || isWidth)) {
        return "actionInterface." + slot +
            ".end_effector requires \"joint_positions\", incompatible with "
            "controllers.end_effector='" +
            eeCtrl + "'";
      }
    }
  }
  return {};
}

bool MaterializeNativeTaskPrefab(
    LabConfig const& config,
    robotics::BotTaskPrefab& out,
    std::string& error,
    char const* validatePrefix = "") {
  for (robotics::SpawnEntry const& sp : config.objects) {
    if (sp._legacyTranslation != mochi::Real3{} || sp._legacyRotation != mochi::Quaternion{} ||
        !sp._legacyDomainRandomizationClass.empty()) {
      error = "objects." + std::string(sp.name) +
          ": native lab objects do not accept legacy 'translation', 'rotation', or "
          "'domainRandomizationClass'; use 'parentFromSpawn' and 'randomization'";
      return false;
    }
    if (dr::NamesLink(sp.name)) {
      error = "objects." + std::string(sp.name) + ": such a name is a robot's link's";
      return false;
    }
  }
  out.resetState = config.objects;
  out.terminationCriteria = config.criteria;
  out.physicsHz = config.physicsHz;
  out.timeLimitS = static_cast<mochi::real>(config.episodeS);
  // A parent that is a robot's link is the env's to find (BindLinkParents).
  robotics::BotTaskPrefab checked = out;
  for (robotics::SpawnEntry& spawn : checked.resetState) {
    spawn.parent = dr::NamesLink(spawn.parent) ? mochi::DynamicString{} : spawn.parent;
  }
  mochi::Error status;
  robotics::ValidateBotTaskPrefab(checked, status);
  if (!status.IsOK()) {
    error = std::string{validatePrefix} + status.GetDescription();
    return false;
  }
  return true;
}

bool HasNativeTaskFields(LabConfig const& config) {
  return !config.objects.empty() || robotics::IsAuthored(config.criteria);
}

std::string CheckSettings(LabConfig const& config) {
  if (config.botScene.empty()) {
    return "scene is required";
  }
  bool const hasNativeTask = HasNativeTaskFields(config);
  if (!config.task.empty() && hasNativeTask) {
    return "lab sets both legacy 'task' and native 'objects'/'criteria'; use only one";
  }
  bool const composedLab = IsComposedLab(config);
  if (!composedLab) {
    if (!config.sceneOverrides.empty()) {
      return "sceneOverrides is only supported on composed labs";
    }
    if (!config.taskSpawnablePrefabs.empty()) {
      return "taskSpawnablePrefabs is only supported on composed labs";
    }
    if (!config.sensorConfig.empty()) {
      return "sensorConfig is only supported on composed labs";
    }
    if (!config.collisionPolicy.empty()) {
      return "collisionPolicy is only supported on composed labs";
    }
    if (!config.dynamicObstacles.empty()) {
      return "dynamicObstacles is only supported on composed labs";
    }
    for (auto const& [slot, choice] : config.slots) {
      if (!choice.botOverrides.empty()) {
        return "slots." + slot + ".botOverrides is only supported on composed labs";
      }
      if (!choice.controllerCalibration.empty()) {
        return "slots." + slot + ".controllerCalibration is only supported on composed labs";
      }
      if (!choice.controllerLimits.empty()) {
        return "slots." + slot + ".controllerLimits is only supported on composed labs";
      }
    }
  }
  if (config.multiAxis) {
    if (config.physicsHz <= 0) {
      return "multi-axis lab requires positive physicsHz";
    }
    if (!(config.episodeS > 0.0)) {
      return "multi-axis lab requires positive episodeS";
    }
  }
  if (config.controlHz < 1 || config.physicsHz < 0 || !(config.episodeS >= 0.0) ||
      config.maxSteps < 0 || config.settleSteps < 0 || config.resetSettleSteps < 0) {
    return "controlHz must be positive, and physicsHz, episodeS, maxSteps, settleSteps and "
           "resetSettleSteps not negative";
  }
  if (config.task.empty()) {
    if (config.physicsHz <= 0) {
      return "physicsHz must be positive on a native lab (without a legacy task file)";
    }
    if (config.physicsHz % config.controlHz != 0) {
      return "physicsHz must be a positive multiple of controlHz";
    }
    if (!(config.episodeS > 0.0) && config.maxSteps <= 0) {
      return "episodeS (or maxSteps) must be positive on a native lab (without a legacy task file)";
    }
    robotics::BotTaskPrefab synth;
    std::string nativeErr;
    if (!MaterializeNativeTaskPrefab(config, synth, nativeErr, "objects/criteria: ")) {
      return nativeErr;
    }
  }
  if (config.clipActions && !(*config.clipActions > 0)) {
    return "clipActions must be positive";
  }
  if (!config.successMetric.empty() &&
      std::none_of(config.metrics.begin(), config.metrics.end(), [&config](TermSpec const& m) {
        return m.name == config.successMetric;
      })) {
    return "successMetric '" + config.successMetric + "' names none of the lab's metrics";
  }
  if (!config.integrationMethod.empty() && config.integrationMethod != names::kBackwardEuler &&
      config.integrationMethod != names::kBdf2) {
    return R"(integrationMethod: "backward_euler" or "bdf2")";
  }
  if (config.basePhysicsProfile != names::kSuperDex202612 &&
      config.basePhysicsProfile != names::kSuperDexPre202612) {
    return R"(basePhysicsProfile: "superdex_2026_12" or "superdex_pre_2026_12")";
  }
  if (config.penaltySmoothingHalfDistance &&
      (!std::isfinite(*config.penaltySmoothingHalfDistance) ||
       *config.penaltySmoothingHalfDistance <= 0)) {
    return "penaltySmoothingHalfDistance must be positive and finite";
  }
  if (config.penaltyThresholdDefault && !std::isfinite(*config.penaltyThresholdDefault)) {
    return "penaltyThresholdDefault must be finite";
  }
  if (!config.physicsProfile.empty() && config.physicsProfile != names::kMochiRecommended202611) {
    return "physicsProfile: empty or \"mochi_recommended_2026_11\"";
  }
  if (config.contactDamping &&
      (*config.contactDamping < 0 || !std::isfinite(*config.contactDamping))) {
    return "contactDamping must be non-negative and finite";
  }
  if (!config.senseTiming.empty() && config.senseTiming != names::kSenseTimingPrevious &&
      config.senseTiming != names::kSenseTimingLive) {
    return R"(senseTiming: "previous" or "live")";
  }
  if (!config.taskCriteriaAt.empty() && config.taskCriteriaAt != names::kTaskCriteriaAtSubstep &&
      config.taskCriteriaAt != names::kTaskCriteriaAtDecision) {
    return R"(taskCriteriaAt: empty, "substep" or "decision")";
  }
  if (config.faultPolicy != names::kFaultHoldPosition &&
      config.faultPolicy != names::kFaultEndEpisode) {
    return R"(faultPolicy: "hold_position" or "end_episode")";
  }
  if (!ValidRelStepTol(config.newtonRelStepTol)) {
    return "newtonRelStepTol must be non-negative and finite";
  }
  for (ContactPairSpec const& spec : config.contactPairs) {
    if (std::string const problem = CheckContactPair(spec); !problem.empty()) {
      return "contactPairs: " + spec.pair + ": " + problem;
    }
  }
  if (!(config.actionHoldProbability >= 0.0 && config.actionHoldProbability <= 1.0)) {
    return "actionHoldProbability must be in [0, 1]";
  }
  if (!(config.deskLoad.mass >= 0.0 && std::isfinite(config.deskLoad.mass)) ||
      !std::all_of(config.deskLoad.center.begin(), config.deskLoad.center.end(), [](double c) {
        return std::isfinite(c);
      })) {
    return "deskLoad takes a non-negative mass and a finite center";
  }
  if (config.lineSearchMaxIter && *config.lineSearchMaxIter < 1) {
    return "lineSearchMaxIter must be at least 1";
  }
  if (config.newtonMaxIter && *config.newtonMaxIter < 1) {
    return "newtonMaxIter must be at least 1";
  }
  // A lab of several slots drives one robot per slot: each action slice names its slot's.
  bool const slotted =
      config.slots.size() > 1 && !config.actions.empty() &&
      std::all_of(config.actions.begin(), config.actions.end(), [&](ActionSpec const& a) {
        std::size_t const dot = a.controller.find('.');
        return dot != std::string::npos && config.slots.contains(a.controller.substr(0, dot));
      });
  if (config.slots.size() != 1 && !slotted) {
    return "slots: the env drives one robot, so a lab chooses one slot";
  }
  // A composed lab of one slot may name it too (NamesSlots), but no other.
  if (config.slots.size() == 1 && IsComposedLab(config)) {
    std::string const& slot = config.slots.begin()->first;
    for (ActionSpec const& a : config.actions) {
      if (a.controller.find('.') != std::string::npos && !a.controller.starts_with(slot + ".")) {
        return "actions: '" + a.controller + "' names another slot than the lab's, '" + slot + "'";
      }
    }
  }
  for (auto const& [slot, choice] : config.slots) {
    if (slot.empty() || choice.bot.empty()) {
      return "slots: a slot and its bot need names";
    }
    if (config.slots.size() > 1 && slot.find('.') != std::string::npos) {
      return "slots." + slot + ": in a lab of several slots, a slot's name has no '.'";
    }
    if (!choice.linkGroupsFrom.empty()) {
      return "slots." + slot + ".linkGroupsFrom: must be expanded by LoadLabFile";
    }
    if (choice.softLimitFactor <= 0.0 || choice.softLimitFactor > 1.0) {
      return "slots." + slot + ".softLimitFactor: must be in (0, 1]";
    }
    if (choice.armEffortLimitFactor && !(*choice.armEffortLimitFactor > 0)) {
      return "slots." + slot + ".armEffortLimitFactor: must be positive";
    }
    if (choice.armEffortLimitScale &&
        (std::isnan(*choice.armEffortLimitScale) || *choice.armEffortLimitScale <= 0 ||
         *choice.armEffortLimitScale > 1)) {
      return "slots." + slot + ".armEffortLimitScale: must be in (0, 1]";
    }
    if (choice.jointInputsAtReset != "initial" && choice.jointInputsAtReset != "measured") {
      return "slots." + slot + R"(.jointInputsAtReset: "initial" or "measured")";
    }
    bool const registry = !choice.robot.empty() || !choice.required.empty() ||
        choice.armFilter != "spec" || !choice.armSpecOverrides.empty() ||
        choice.armEffortLimitScale.has_value() || !choice.tcpFrame.empty() ||
        !choice.armature.empty() || !choice.friction.empty() || !choice.controllerModel.empty();
    if (registry && config.robots.empty()) {
      return "slots." + slot +
          ": robot, requires, armFilter, armSpecOverrides, armEffortLimitScale, tcpFrame, "
          "armature, friction and controllerModel need a robots registry";
    }
    bool const composedModelSource = choice.controllerModelSource == "golden_ir" ||
        choice.controllerModelSource == "golden_bundle";
    if (!choice.controllerModelSource.empty() && choice.controllerModelSource != "legacy" &&
        !composedModelSource) {
      return "slots." + slot +
          R"(.controllerModelSource: empty, "legacy", "golden_ir" or "golden_bundle")";
    }
    bool const composedSlot = composedLab;
    if (composedSlot) {
      if (!composedModelSource) {
        return "slots." + slot +
            R"(.controllerModelSource is required on composed labs ("golden_ir" or "golden_bundle"))";
      }
      if (!choice.hasExplicitGravityCompensated) {
        return "slots." + slot + ".gravityCompensated must be explicitly set on composed labs";
      }
      if (!choice.hasExplicitEndEffectorGravity) {
        return "slots." + slot + ".endEffectorGravity must be explicitly set on composed labs";
      }
      if (choice.controllerModelSource == "golden_bundle") {
        if (choice.controllerBundle.empty()) {
          return "slots." + slot +
              R"(.controllerBundle is required when controllerModelSource is "golden_bundle")";
        }
      } else {
        if (choice.controllerCalibration.empty()) {
          return "slots." + slot + ".controllerCalibration is required on composed labs";
        }
        {
          picojson::value calVal;
          std::string calErr;
          picojson::parse(
              calVal,
              choice.controllerCalibration.begin(),
              choice.controllerCalibration.end(),
              &calErr);
          if (!calErr.empty() || !calVal.is<picojson::object>()) {
            return "slots." + slot + ".controllerCalibration must be an object";
          }
          picojson::object const& calObj = calVal.get<picojson::object>();
          auto const modeIt = calObj.find("mode");
          if (modeIt == calObj.end() || !modeIt->second.is<std::string>() ||
              modeIt->second.get<std::string>().empty()) {
            return "slots." + slot + ".controllerCalibration requires a non-empty \"mode\"";
          }
          std::string const& mode = modeIt->second.get<std::string>();
          if (mode != "zero" && mode != "vetted_calibration") {
            return "slots." + slot + ".controllerCalibration.mode '" + mode +
                R"(' must be "zero" or "vetted_calibration")";
          }
        }
        if (choice.controllerLimits.empty()) {
          return "slots." + slot + ".controllerLimits is required on composed labs";
        }
      }
    } else {
      if (!choice.botOverrides.empty()) {
        return "slots." + slot + ".botOverrides is only supported on composed labs";
      }
      if (!choice.controllerCalibration.empty()) {
        return "slots." + slot + ".controllerCalibration is only supported on composed labs";
      }
      if (!choice.controllerLimits.empty()) {
        return "slots." + slot + ".controllerLimits is only supported on composed labs";
      }
      if (!choice.controllerBundle.empty()) {
        return "slots." + slot + ".controllerBundle is only supported on composed labs";
      }
    }
    if (!composedSlot && choice.endEffectorGravity &&
        (!choice.gravityCompensated || config.robots.empty())) {
      return "slots." + slot +
          ".endEffectorGravity: for a gravityCompensated robot of a robots registry, whose arm's "
          "links stay weightless";
    }
    RobotDriverConfig const& driver = choice.driver;
    if (driver.gravity != "none" && driver.gravity != "robot") {
      return "slots." + slot + R"(.driver.gravity: "none" or "robot")";
    }
    if (!std::all_of(driver.totalLimit.begin(), driver.totalLimit.end(), [](mochi::real v) {
          return std::isfinite(v) && v > 0;
        })) {
      return "slots." + slot + ".driver: its totalLimit must be finite and positive";
    }
    if (driver.gravity == "none" && !driver.totalLimit.empty()) {
      return "slots." + slot + ".driver: its totalLimit needs its gravity";
    }
    if (driver.gravity != "none" && choice.gravityCompensated) {
      return "slots." + slot +
          ".driver.gravity: needs gravityCompensated false (the driver's torque cancels the "
          "links' gravity)";
    }
    if (!choice.tcpFrame.empty() && choice.tcpFrame != "flange") {
      return "slots." + slot + ".tcpFrame: empty or \"flange\"";
    }
    if (choice.endEffectorJoints != "actuators" && choice.endEffectorJoints != "bot") {
      return "slots." + slot + R"(.endEffectorJoints: "actuators" or "bot")";
    }
    if (choice.actuatorMode != "builtin" && choice.actuatorMode != "explicit") {
      return "slots." + slot + R"(.actuatorMode: "builtin" or "explicit")";
    }
    mochi::Quaternion const& turn = choice.taskFrameRotation;
    if (!(turn.data[0] * turn.data[0] + turn.data[1] * turn.data[1] + turn.data[2] * turn.data[2] +
              turn.data[3] * turn.data[3] >
          1e-6)) {
      return "slots." + slot + ".taskFrameRotation: not a rotation";
    }
    if (!IsObject(choice.controllerCalibration)) {
      return "slots." + slot + ".controllerCalibration must be an object";
    }
    if (!IsObject(choice.controllerLimits)) {
      return "slots." + slot + ".controllerLimits must be an object";
    }
    if (composedSlot) {
      if (!choice.controllerModel.empty()) {
        return "slots." + slot + ".controllerModel is forbidden when controllerModelSource is " +
            choice.controllerModelSource;
      }
      if (choice.pinnedRoot) {
        return "slots." + slot + ".pinnedRoot is forbidden on composed slots";
      }
      if (choice.armEffortLimitFactor.has_value()) {
        return "slots." + slot + ".armEffortLimitFactor is forbidden on composed slots";
      }
      if (!choice.armature.empty() || !choice.friction.empty()) {
        return "slots." + slot + ".armature and .friction are forbidden on composed slots";
      }
      if (config.robots.empty() && choice.gravityCompensated && choice.endEffectorGravity) {
        return "slots." + slot +
            ": gravityCompensated=true with endEffectorGravity=true requires a robots registry to "
            "resolve the end-effector tool link";
      }
    }
    for (auto const& [part, type] : choice.controllers) {
      if (!composedSlot && config.robots.empty() && type != "actuator" &&
          !(type.starts_with("actuator:") && type.size() > 9)) {
        return "slots." + slot + ".controllers." + part +
            ": without a robots registry, a scene controller can only become an actuator part "
            "(\"actuator\", or \"actuator:<scene controller>\" under another name)";
      }
    }
    if (!IsObject(choice.armSpecOverrides)) {
      return "slots." + slot + ".armSpecOverrides must be an object";
    }
    std::vector<RobotActuator> actuators;
    if (std::string problem; !ParseActuators(choice.actuators, actuators, problem)) {
      return "slots." + slot + "." + problem;
    }
    if (choice.armEffortLimitScale) {
      picojson::value patch;
      std::string parseError;
      picojson::parse(
          patch, choice.armSpecOverrides.begin(), choice.armSpecOverrides.end(), &parseError);
      bool const motorScale = std::any_of(actuators.begin(), actuators.end(), [](auto const& a) {
        return a.params.type == robotics::JointActuatorType::Motor &&
            (!a.effortScale.empty() || a.effortScaleFromSpec);
      });
      if (motorScale ||
          (patch.is<picojson::object>() &&
           patch.get<picojson::object>().contains("effort_limit_scale"))) {
        return "slots." + slot +
            ".armEffortLimitScale: the arm's motors' effortScale or armSpecOverrides also sets "
            "the effort limit scale";
      }
    }
    if (auto const arm = choice.controllers.find("arm"); arm != choice.controllers.end() &&
        arm->second == "osc_v3" && !choice.controllerLimits.empty()) {
      picojson::value limVal;
      std::string limErr;
      picojson::parse(
          limVal, choice.controllerLimits.begin(), choice.controllerLimits.end(), &limErr);
      if (limErr.empty() && limVal.is<picojson::object>()) {
        picojson::object const& limObj = limVal.get<picojson::object>();
        if (auto const cIt = limObj.find("couplings"); cIt != limObj.end() &&
            cIt->second.is<picojson::array>() && !cIt->second.get<picojson::array>().empty()) {
          return "slots." + slot + ": joint coupling not supported by osc_v3";
        }
      }
    }
    if (auto const arm = choice.controllers.find("arm"); !choice.armSpecOverrides.empty() &&
        (arm == choice.controllers.end() || (arm->second != "jsc_v3" && arm->second != "osc_v3")) &&
        !ExplicitJscV3Arm(choice.controllers, choice.actuatorMode, choice.actuators)) {
      return "slots." + slot +
          ".armSpecOverrides needs the arm's controller to be jsc_v3 or osc_v3, or an idc_jsc arm "
          "under actuatorMode explicit";
    }
    if (choice.armFilter != "spec" && choice.armFilter != "none") {
      return "slots." + slot + ".armFilter must be spec or none";
    }
    if (choice.armFeedForward != "spec" && choice.armFeedForward != "off") {
      return "slots." + slot + ".armFeedForward must be spec or off";
    }
    if (auto const arm = choice.controllers.find("arm"); choice.armFeedForward == "off" &&
        (arm == choice.controllers.end() ||
         (arm->second != "jsc_v3" && arm->second != "idc_jsc"))) {
      return "slots." + slot + ".armFeedForward needs the arm's controller to be jsc_v3 or idc_jsc";
    }
    if (choice.armFeedForward == "off" &&
        (choice.actuators.find("\"velocityFeedForward\"") != std::string::npos ||
         choice.actuators.find("\"accelerationFeedForward\"") != std::string::npos)) {
      return "slots." + slot +
          ".armFeedForward off: an actuator sets its own feed-forward; set it there or drop it";
    }
    if (auto const arm = choice.controllers.find("arm"); choice.armFilter != "spec" &&
        (arm == choice.controllers.end() || arm->second != "jsc_v3")) {
      return "slots." + slot + ".armFilter needs the arm's controller to be jsc_v3";
    }
    if (!config.robots.empty() && !choice.baseLink.empty()) {
      return "slots." + slot + ".baseLink: the robots registry gives the base link";
    }
    if (!config.robots.empty() && !choice.linkGroups.empty()) {
      return "slots." + slot + ".linkGroups: the robots registry gives the link groups";
    }
  }
  if (config.deskLoad.mass != 0.0 &&
      (config.slots.size() != 1 || !config.slots.begin()->second.endEffectorGravity)) {
    return "deskLoad carries an end effector that feels gravity: a lab of one slot with "
           "endEffectorGravity";
  }
  if (!config.dr.empty()) {
    superdex::Error status;
    std::string detail;
    mochi::DynamicArray<dr::Entry> const parsedDr = dr::ParseEntries(config.dr, status, &detail);
    if (!status.IsOK()) {
      return "dr: " + (detail.empty() ? std::string{status.GetDescription()} : detail);
    }
    for (dr::Entry const& entry : parsedDr) {
      std::string_view const fieldView{entry.field.c_str(), entry.field.size()};
      if (composedLab && IsForbiddenComposedControllerSpecField(fieldView)) {
        return "dr: '" + std::string{fieldView} +
            "' cannot randomize model-owned armature/limits on a composed slot";
      }
      if (!fieldView.empty()) {
        if (std::string const fieldErr = dr::CheckField(entry, LabFields()); !fieldErr.empty()) {
          return "dr: '" + std::string{entry.key.c_str()} + "': " + fieldErr;
        }
      }
    }
  }
  StationSpec const& station = config.station;
  double const norm = std::hypot(
      std::hypot(station.rotation[0], station.rotation[1]),
      std::hypot(station.rotation[2], station.rotation[3]));
  if (!station.alpha.empty() &&
      (station.alpha.size() != 2 || !(norm > 0.0) || !std::isfinite(norm) ||
       !std::all_of(station.translation.begin(), station.translation.end(), [](double t) {
         return std::isfinite(t);
       }))) {
    return "station: alpha names two features, translation is finite and rotation a nonzero "
           "quaternion";
  }
  std::set<std::string, std::less<>> cameras;
  std::set<std::string, std::less<>> imageNames;
  for (CameraImageSpec const& image : config.images) {
    if (image.camera.empty() || !cameras.insert(image.camera).second) {
      return "images: each entry names a camera, at most once ('" + image.camera + "')";
    }
    if (!IsImageName(image.name) || !imageNames.insert(image.name).second) {
      return "images: " + image.camera +
          ": each entry has a name, an identifier other than actor and critic, unique ('" +
          image.name + "')";
    }
    if (image.history < 1) {
      return "images: " + image.camera + ": history is at least 1";
    }
    superdex::Error status;
    robotics::ValidateImageTransform(image, status);
    if (!status.IsOK()) {
      return "images: " + image.camera + ": " + status.GetDescription();
    }
  }
  if (!config.sensorConfig.empty() && config.sensorConfig != "from_station") {
    return R"(sensorConfig must be "from_station" (or omitted); "none" is not supported)";
  }
  if (std::string const colProblem = CheckCollisionPolicyAndObstacles(config);
      !colProblem.empty()) {
    return colProblem;
  }
  if (std::string const ifaceProblem = CheckActionInterface(config); !ifaceProblem.empty()) {
    return ifaceProblem;
  }
  return {};
}

/* A problem with the globals terms name, or empty: each reward's weight global and each
   curriculum's global is declared, no two curricula set the same one, and no logged-only curriculum
   is named like a global. */
std::string CheckTermGlobals(LabConfig const& config) {
  auto const declared = [&config](std::string const& name) {
    return std::any_of(config.globals.begin(), config.globals.end(), [&name](GlobalSpec const& g) {
      return g.name == name;
    });
  };
  for (TermSpec const& r : config.rewards) {
    if (!r.weightGlobal.empty() && !declared(r.weightGlobal)) {
      return "rewards: " + r.name + ": no global '" + r.weightGlobal + "' is declared";
    }
  }
  std::set<std::string, std::less<>> set;
  for (TermSpec const& c : config.curricula) {
    std::string const at = "curricula: " + c.name + ": ";
    if (c.global.empty()) {
      if (declared(c.name)) {
        return at + "a logged-only curriculum cannot be named like a global";
      }
    } else if (!declared(c.global)) {
      return at + "no global '" + c.global + "' is declared";
    } else if (!set.insert(c.global).second) {
      return at + "another curriculum sets global '" + c.global + "'";
    }
  }
  return {};
}

/* Applies the variant `name` of `config` (see LabVariant); a problem, or empty. */
std::string ApplyVariant(std::string const& name, LabConfig& config) {
  if (config.variants.contains(kTrainVariant)) {
    return "variants: \"train\" is the lab as written";
  }
  for (auto const& [variantName, v] : config.variants) {
    if (!v.integrationMethod.empty() && v.integrationMethod != names::kBackwardEuler &&
        v.integrationMethod != names::kBdf2) {
      return "variants." + variantName + R"(.integrationMethod: "backward_euler" or "bdf2")";
    }
    if (!ValidRelStepTol(v.newtonRelStepTol)) {
      return "variants." + variantName + ".newtonRelStepTol must be non-negative and finite";
    }
    if (!v.actuatorMode.empty() && v.actuatorMode != "builtin" && v.actuatorMode != "explicit") {
      return "variants." + variantName + R"(.actuatorMode: "builtin" or "explicit")";
    }
    picojson::value dr;
    std::string parseError;
    if (!v.dr.empty()) {
      picojson::parse(dr, v.dr.begin(), v.dr.end(), &parseError);
    }
    if (!v.dr.empty() && (!parseError.empty() || !dr.is<picojson::array>())) {
      return "variants." + variantName + ".dr must be a list of DR entries";
    }
    // TaskEnv drops startup entries after the variant is applied, the variant's own included.
    if (v.dropStartupDr && !v.dr.empty()) {
      for (picojson::value const& entry : dr.get<picojson::array>()) {
        if (!entry.is<picojson::object>()) {
          continue;
        }
        picojson::object const& fields = entry.get<picojson::object>();
        auto const temporal = fields.find("temporal");
        if (temporal != fields.end() && temporal->second.to_str() == "startup") {
          return "variants." + variantName +
              ": dropStartupDr would drop its own startup dr entries";
        }
      }
    }
  }
  if (name == kTrainVariant) {
    return {};
  }
  auto const found = config.variants.find(name);
  if (found == config.variants.end()) {
    std::set<std::string> known{kTrainVariant};
    for (auto const& entry : config.variants) {
      known.insert(entry.first);
    }
    std::string list;
    for (std::string const& k : known) {
      list += (list.empty() ? "" : ", ") + k;
    }
    return "no variant '" + name + "' (the lab has " + list + ")";
  }
  LabVariant const& variant = found->second;
  if (variant.randomInitialStep) {
    config.randomInitialStep = *variant.randomInitialStep;
  }
  if (variant.episodeS) {
    if (!(*variant.episodeS >= 0.0)) {
      return "variant '" + name + "': episodeS must not be negative";
    }
    config.episodeS = *variant.episodeS;
  }
  for (std::string const& event : variant.dropEvents) {
    auto const dropped =
        std::find_if(config.events.begin(), config.events.end(), [&](EventSpec const& e) {
          return e.name == event;
        });
    if (dropped == config.events.end()) {
      return "variant '" + name + "' drops event '" + event + "', which the lab does not have";
    }
    dropped->enabled = false;
  }
  if (variant.physicsHz) {
    config.physicsHz = *variant.physicsHz;
  }
  if (!variant.integrationMethod.empty()) {
    if (!config.physicsProfile.empty()) {
      return "variant '" + name + "' sets integrationMethod under physicsProfile '" +
          config.physicsProfile +
          "', which would keep the profile's other settings with another integrator";
    }
    config.integrationMethod = variant.integrationMethod;
  }
  if (variant.newtonRelStepTol) {
    if (!config.physicsProfile.empty()) {
      return "variant '" + name + "' sets newtonRelStepTol under physicsProfile '" +
          config.physicsProfile + "', which sets it as one of the profile's settings";
    }
    config.newtonRelStepTol = variant.newtonRelStepTol;
  }
  if (!variant.actuatorMode.empty()) {
    for (auto& [slot, choice] : config.slots) {
      choice.actuatorMode = variant.actuatorMode;
    }
  }
  if (variant.dropNoise) {
    for (std::vector<FeatureSpec>* list : {&config.observation, &config.critic}) {
      for (FeatureSpec& f : *list) {
        f.noise = FeatureSpec::Noise::None;
        f.noiseLow = f.noiseHigh = f.noiseStd = f.noiseInjectProb = f.noiseInjectUniform = 0.0;
        f.noiseInjectSo3 = false;
      }
    }
  }
  config.dropStartupDr = config.dropStartupDr || variant.dropStartupDr;
  if (!variant.dr.empty()) {
    std::string const labText = config.dr.empty() ? std::string{"[]"} : config.dr;
    picojson::value lab;
    picojson::value added;
    std::string parseError;
    picojson::parse(lab, labText.begin(), labText.end(), &parseError);
    picojson::parse(added, variant.dr.begin(), variant.dr.end(), &parseError);
    if (!lab.is<picojson::array>()) {
      return "dr must be a list of DR entries";
    }
    picojson::array entries = lab.get<picojson::array>();
    for (picojson::value const& entry : added.get<picojson::array>()) {
      entries.push_back(entry);
    }
    config.dr = picojson::value{entries}.serialize();
  }
  return {};
}

} // namespace

PhysicsProfileSettings ResolvePhysicsProfile(LabConfig const& config) {
  PhysicsProfileSettings settings;
  // Versions are immutable: a new calibration gets a new name, not new values here.
  bool const pre202612 = config.basePhysicsProfile == names::kSuperDexPre202612;
  settings.contact =
      pre202612 ? LabContactDefaults{0.005_r, 0.001_r} : LabContactDefaults{0.0001_r, 0.0001_r};
  // A literal, not mochi::kDefaultRelStepTol, so a change of Mochi's default leaves it alone.
  settings.baseRelStepTol = 1.1920929e-6_r;
  if (config.penaltySmoothingHalfDistance) {
    settings.contact.penaltySmoothingHalfDistance = *config.penaltySmoothingHalfDistance;
  }
  if (config.penaltyThresholdDefault) {
    settings.contact.penaltyThresholdDefault = *config.penaltyThresholdDefault;
  }
  if (config.physicsProfile == names::kMochiRecommended202611) {
    settings.integrationMethod = names::kBdf2;
    settings.contactDamping = 1;
    settings.implicitNormalForceForDissipation = true;
    settings.fittedContactFrictionHessian = false;
    settings.newtonRelStepTol = mochi::kDefaultRelStepTol;
  }
  if (!config.integrationMethod.empty()) {
    settings.integrationMethod = config.integrationMethod;
  }
  if (config.contactDamping) {
    settings.contactDamping = config.contactDamping;
  }
  if (config.implicitNormalForceForDissipation) {
    settings.implicitNormalForceForDissipation = config.implicitNormalForceForDissipation;
  }
  if (config.fittedContactFrictionHessian) {
    settings.fittedContactFrictionHessian = config.fittedContactFrictionHessian;
  }
  if (config.newtonRelStepTol) {
    settings.newtonRelStepTol = config.newtonRelStepTol;
  }
  if (pre202612 && settings.integrationMethod != names::kBdf2) {
    settings.baseRelStepTol = 1e-12_r;
    settings.baseRelStepTolReplacesScene = true;
  }
  return settings;
}

std::string_view JointTargetClampOf(ActionSpec const& slice) {
  if (!slice.jointTargetClamp.empty()) {
    return slice.jointTargetClamp;
  }
  if (slice.clampToSoftLimits) {
    return names::kJointTargetClampSoftLimits;
  }
  return slice.clampToLimits && !slice.deltaFrom.empty() ? names::kJointTargetClampLimits
                                                         : names::kJointTargetClampNone;
}

std::string_view OffsetOutputOf(ActionSpec const& slice) {
  std::string_view const offset = slice.offset;
  std::size_t const dot = offset.find('.');
  return dot == std::string_view::npos || dot == 0 || dot + 1 == offset.size() ? std::string_view{}
                                                                               : offset;
}

std::string CheckLabConfig(LabConfig& config) {
  std::string problem = CheckSettings(config);
  for (auto [list, name, record] :
       {std::tuple{&config.observation, "observations", false},
        std::tuple{&config.critic, "critic", false},
        std::tuple{&config.record, "records", true}}) {
    if (problem.empty()) {
      problem = CheckFeatures(*list, name, record);
    }
  }
  std::set<std::string, std::less<>> termNames;
  for (auto [terms, list, name] :
       {std::tuple{&config.rewards, TermList::Rewards, "rewards"},
        std::tuple{&config.metrics, TermList::Metrics, "metrics"},
        std::tuple{&config.curricula, TermList::Curricula, "curricula"}}) {
    if (problem.empty()) {
      problem = CheckTerms(*terms, list, name, termNames);
    }
  }
  for (auto const& check :
       {CheckActions(config.actions),
        CheckLegacyParity(config),
        CheckActionFilters(config),
        CheckSharedIk(config),
        CheckParts(config),
        CheckTermGlobals(config)}) {
    if (problem.empty()) {
      problem = check;
    }
  }
  return problem;
}

namespace {

/* picojson's parse context, stopping at the first key an object repeats (`repeated`), whose later
   value picojson would otherwise keep. */
class UniqueKeys : public picojson::default_parse_context {
 public:
  // The vendored and standalone builds need the same nesting bound, even on picojson versions
  // without a default depth limit. Children share the parent's remaining container budget.
  static constexpr unsigned int kMaxContainerDepth = 100;

  UniqueKeys(
      picojson::value* out,
      std::optional<std::string>& repeated,
      unsigned int containersLeft = kMaxContainerDepth)
      : default_parse_context(out), _repeated(repeated), _containersLeft(containersLeft) {}

  bool parse_array_start() {
    return _containersLeft != 0 && default_parse_context::parse_array_start();
  }

  bool parse_object_start() {
    return _containersLeft != 0 && default_parse_context::parse_object_start();
  }

  template <typename Iter>
  bool parse_array_item(picojson::input<Iter>& in, size_t /*index*/) {
    picojson::array& items = out_->get<picojson::array>();
    items.emplace_back();
    UniqueKeys item{&items.back(), _repeated, _containersLeft - 1};
    return picojson::_parse(item, in);
  }

  template <typename Iter>
  bool parse_object_item(picojson::input<Iter>& in, std::string const& key) {
    picojson::object& fields = out_->get<picojson::object>();
    if (fields.contains(key)) {
      _repeated = key;
      return false;
    }
    UniqueKeys field{&fields[key], _repeated, _containersLeft - 1};
    return picojson::_parse(field, in);
  }

 private:
  std::optional<std::string>& _repeated;
  unsigned int _containersLeft;
};

template <typename T>
SReflect::StructTypeInfo const& StructInfo() {
  return static_cast<SReflect::StructTypeInfo const&>(SReflect::GetTypeInfo<T>());
}

/* The authoring sections' ownership, independent of which keys a file sets. */
auto SectionTypes() {
  return std::array{
      std::pair{std::string_view{"embodiment"}, &StructInfo<LabEmbodimentSection>()},
      std::pair{std::string_view{"control"}, &StructInfo<LabControlSection>()},
      std::pair{std::string_view{"integration"}, &StructInfo<LabIntegrationSection>()},
      std::pair{std::string_view{"reset"}, &StructInfo<LabResetSection>()},
      std::pair{std::string_view{"outputs"}, &StructInfo<LabOutputsSection>()}};
}

/* Flattens only the keys present in this file, before any base can replace or hide them. */
std::string FlattenSections(picojson::object& fields, std::string const& at, bool variant) {
  for (auto const& [name, type] : SectionTypes()) {
    auto const section = fields.find(std::string{name});
    if (section == fields.end()) {
      continue;
    }
    std::string const path = at + std::string{name};
    if (!section->second.is<picojson::object>()) {
      return path + " must be an object";
    }
    for (auto const& [key, value] : section->second.get<picojson::object>()) {
      bool const variantExtra = variant &&
          ((name == "embodiment" && key == "actuatorMode") ||
           (name == "outputs" && (key == "dropNoise" || key == "dropEvents")));
      if (type->FindField(key) == nullptr && !variantExtra) {
        return "unknown or wrong-section key '" + path + "." + key + "'";
      }
      if (variant && StructInfo<LabVariant>().FindField(key) == nullptr) {
        return "unsupported variant key '" + path + "." + key + "'";
      }
      if (fields.contains(key)) {
        return at + key + " is set both flat and in " + path;
      }
      fields.emplace(key, value);
    }
    fields.erase(section);
  }
  if (!variant) {
    auto const variants = fields.find(std::string{kVariantsKey});
    if (variants != fields.end()) {
      if (!variants->second.is<picojson::object>()) {
        return at + "variants must be an object";
      }
      for (auto& [name, entry] : variants->second.get<picojson::object>()) {
        std::string const path = at + "variants." + name;
        if (!entry.is<picojson::object>()) {
          return path + " must be an object";
        }
        if (std::string problem = FlattenSections(entry.get<picojson::object>(), path + ".", true);
            !problem.empty()) {
          return problem;
        }
      }
    }
  }
  return {};
}

std::string NormalizeLabObject(picojson::value& root) {
  if (std::string problem = FlattenSections(root.get<picojson::object>(), {}, false);
      !problem.empty()) {
    return problem;
  }
  picojson::object checked = root.get<picojson::object>();
  for (char const* raw : {"base", "embodimentBase", "controlBase", "slotMap", "dropDr"}) {
    checked.erase(raw);
  }
  return UnknownName(SReflect::GetTypeInfo<LabConfig>(), picojson::value{checked}.serialize());
}

/* Reads and normalizes one lab file, never merging its sections with another file's. */
bool ReadJsonObject(std::string const& path, picojson::value& root, std::string& error) {
  std::ifstream file{path};
  if (!file.is_open()) {
    error = path + ": Unable to open file.";
    return false;
  }
  std::optional<std::string> repeated;
  UniqueKeys context{&root, repeated};
  std::string parseError;
  try {
    std::istreambuf_iterator<char> const end;
    auto const trailing =
        picojson::_parse(context, std::istreambuf_iterator<char>{file.rdbuf()}, end, &parseError);
    if (parseError.empty() && std::any_of(trailing, end, [](char c) {
          return c != ' ' && c != '\t' && c != '\r' && c != '\n';
        })) {
      parseError = "unexpected content after the lab object";
    }
  } catch (std::overflow_error const& e) {
    parseError = "JSON numeric overflow: " + std::string{e.what()};
  } catch (std::ios_base::failure const& e) {
    parseError = e.what();
  }
  if (repeated) {
    error = path + ": an object sets \"" + *repeated +
        "\" twice, and the later value would replace the earlier: " + parseError;
    return false;
  }
  if (!parseError.empty()) {
    MOCHI_LOG_WARNING("JSON parsing error: %s", parseError.c_str());
    error = path + ": Failed to parse JSON stream: " + parseError;
    return false;
  }
  if (!root.is<picojson::object>()) {
    error = path + ": not a JSON object";
    return false;
  }
  if (std::string problem = NormalizeLabObject(root); !problem.empty()) {
    error = path + ": " + problem;
    return false;
  }
  return true;
}

/* Replaces `root`, a lab file whose relative paths resolve against `directory`, by its "base" lab
   with root's keys over it (see LoadLabFile), and sets `baseFile` to the base's path; a problem,
   or empty. */
std::string AppendVerificationJson(
    picojson::object const& src,
    std::string const& file,
    char const* label,
    picojson::array& dst,
    std::vector<std::string>& sources) {
  auto const it = src.find("verification");
  if (it == src.end()) {
    return {};
  }
  if (!it->second.is<picojson::array>()) {
    return label[0] != '\0' ? std::string(label) + ": verification must be a JSON array"
                            : "verification must be a JSON array";
  }
  for (picojson::value const& item : it->second.get<picojson::array>()) {
    dst.push_back(item);
    sources.push_back(file);
  }
  return {};
}

std::string MergeBase(
    std::filesystem::path const& directory,
    std::string const& leafFile,
    picojson::value& root,
    std::string& baseFile,
    std::vector<std::string>& verificationSources) {
  picojson::object& fields = root.get<picojson::object>();
  auto const found = fields.find("base");
  if (found == fields.end()) {
    return {};
  }
  if (!found->second.is<std::string>()) {
    return "base must be a lab file's path";
  }
  std::filesystem::path basePath{found->second.get<std::string>()};
  if (basePath.is_relative()) {
    basePath = (directory / basePath).lexically_normal();
  }
  picojson::value base;
  std::string error;
  if (!ReadJsonObject(basePath.string(), base, error)) {
    return "base: " + error;
  }
  baseFile = basePath.string();
  picojson::object merged = base.get<picojson::object>();
  if (merged.contains("base")) {
    return "base " + basePath.string() + " names a base itself";
  }
  if (merged.contains("directory")) {
    return "base " + basePath.string() + " sets directory, which only the lab file may";
  }
  if (merged.contains("labOverrides")) {
    return "base " + basePath.string() + " sets labOverrides, which only the leaf lab may";
  }
  if (fields.contains("objects") || fields.contains("criteria")) {
    return "leaf lab may not author 'objects' or 'criteria' wholesale; put shared definitions in "
           "the task base and edit via 'labOverrides'";
  }
  auto const rebase = [&](picojson::object& object, char const* key) {
    auto const relative = object.find(key);
    if (relative != object.end() && relative->second.is<std::string>() &&
        !relative->second.get<std::string>().empty() &&
        std::filesystem::path{relative->second.get<std::string>()}.is_relative()) {
      // Relative to the lab's directory, as the lab's own paths, which LoadLabFile resolves; as
      // is when no relative path leads there (another drive, or a relative lab path naming an
      // absolute base).
      std::filesystem::path const resolved =
          (basePath.parent_path() / relative->second.get<std::string>()).lexically_normal();
      std::filesystem::path const fromLab =
          resolved.lexically_relative(directory.lexically_normal());
      relative->second = picojson::value{(fromLab.empty() ? resolved : fromLab).string()};
    }
  };
  for (char const* key : {"scene", "task", "robots"}) {
    rebase(merged, key);
  }
  if (auto const slots = merged.find(std::string{kSlotsKey});
      slots != merged.end() && slots->second.is<picojson::object>()) {
    for (auto& [name, slot] : slots->second.get<picojson::object>()) {
      if (slot.is<picojson::object>()) {
        auto const from = slot.get<picojson::object>().find("linkGroupsFrom");
        if (from != slot.get<picojson::object>().end() && from->second.is<picojson::object>()) {
          rebase(from->second.get<picojson::object>(), "robots");
        }
      }
    }
  }
  picojson::array baseVer;
  if (std::string err =
          AppendVerificationJson(merged, baseFile, "base", baseVer, verificationSources);
      !err.empty()) {
    return err;
  }
  if (std::string err = AppendVerificationJson(fields, leafFile, "", baseVer, verificationSources);
      !err.empty()) {
    return err;
  }
  for (auto const& [key, value] : fields) {
    if (key != "base" && key != "verification") {
      merged[key] = value;
    }
  }
  if (!baseVer.empty()) {
    merged["verification"] = picojson::value{baseVer};
  }
  root = picojson::value{merged};
  return {};
}

struct MultiAxisMergeInfo {
  std::string baseFile;
  std::string sharedBaseFile;
  std::string embodimentBaseFile;
  std::string controlBaseFile;
  bool multiAxis = false;
  std::vector<std::string> verificationSources;
};

char const* OwnerAxisName(LabFieldOwner owner) {
  switch (owner) {
    case LabFieldOwner::EmbodimentBase:
      return "embodimentBase";
    case LabFieldOwner::ControlBase:
      return "controlBase";
    case LabFieldOwner::TaskBase:
      return "base";
    case LabFieldOwner::LeafOnly:
      return "leaf-only";
    case LabFieldOwner::Merged:
      return "merged";
  }
  return "unknown";
}

void RebaseParentPaths(
    std::filesystem::path const& parentDir,
    std::filesystem::path const& leafDir,
    picojson::object& obj) {
  auto const rebaseKey = [&](picojson::object& target, char const* key) {
    auto const it = target.find(key);
    if (it != target.end() && it->second.is<std::string>()) {
      std::string s = it->second.get<std::string>();
      RebasePathString(parentDir, leafDir, s);
      it->second = picojson::value{s};
    }
  };
  for (char const* key : {"scene", "task", "robots"}) {
    rebaseKey(obj, key);
  }
  if (auto const sik = obj.find("sharedIk");
      sik != obj.end() && sik->second.is<picojson::object>()) {
    rebaseKey(sik->second.get<picojson::object>(), "spec");
  }
  if (auto const af = obj.find("actionFilters");
      af != obj.end() && af->second.is<picojson::array>()) {
    for (picojson::value& item : af->second.get<picojson::array>()) {
      if (item.is<picojson::object>()) {
        rebaseKey(item.get<picojson::object>(), "collisionGeometry");
      }
    }
  }
  if (auto const tsp = obj.find("taskSpawnablePrefabs"); tsp != obj.end()) {
    TransformSpawnablePrefabsPaths(
        tsp->second, [&](std::string& s) { RebasePathString(parentDir, leafDir, s); });
  }
  if (auto const slots = obj.find(std::string{kSlotsKey});
      slots != obj.end() && slots->second.is<picojson::object>()) {
    for (auto& [_, slotVal] : slots->second.get<picojson::object>()) {
      if (!slotVal.is<picojson::object>()) {
        continue;
      }
      picojson::object& slotObj = slotVal.get<picojson::object>();
      rebaseKey(slotObj, "controllerModel");
      if (auto const cal = slotObj.find("controllerCalibration");
          cal != slotObj.end() && cal->second.is<picojson::object>()) {
        ResolveCalibrationPath(parentDir, leafDir, cal->second.get<picojson::object>());
      }
      if (auto const lgf = slotObj.find("linkGroupsFrom");
          lgf != slotObj.end() && lgf->second.is<picojson::object>()) {
        rebaseKey(lgf->second.get<picojson::object>(), "robots");
      }
    }
  }
}

std::string ValidateParentOwnership(
    char const* axisName,
    LabFieldOwner axisOwner,
    std::string const& parentPath,
    picojson::object const& parentObj) {
  for (char const* parentRef : {"base", "embodimentBase", "controlBase"}) {
    if (parentObj.contains(parentRef)) {
      return std::string{axisName} + " " + parentPath + " names '" + parentRef +
          "' (depth 1 hard cap: parents may not inherit from another lab)";
    }
  }
  for (char const* leafRaw : {"directory", "slotMap", "dropDr"}) {
    if (parentObj.contains(leafRaw)) {
      return std::string{axisName} + " " + parentPath + " sets leaf-only key '" + leafRaw + "'";
    }
  }
  for (auto const& [key, val] : parentObj) {
    if (key == "collisionPolicy") {
      if (!val.is<picojson::object>()) {
        return std::string{axisName} + " " + parentPath + ": collisionPolicy must be a JSON object";
      }
      if (axisOwner == LabFieldOwner::ControlBase) {
        continue;
      }
      if (axisOwner == LabFieldOwner::TaskBase) {
        for (auto const& [ck, cv] : val.get<picojson::object>()) {
          if (ck != "excludeGroupPairs") {
            return std::string{axisName} + " " + parentPath +
                " may only author additive collisionPolicy.excludeGroupPairs (collisionPolicy." +
                ck + " belongs in controlBase)";
          }
          if (!cv.is<picojson::array>()) {
            return std::string{axisName} + " " + parentPath +
                ": collisionPolicy.excludeGroupPairs must be a JSON array";
          }
        }
        continue;
      }
      return std::string{axisName} + " " + parentPath +
          " sets 'collisionPolicy', which is owned by controlBase";
    }
    if (key == "dynamicObstacles") {
      if (!val.is<picojson::array>()) {
        return std::string{axisName} + " " + parentPath + ": dynamicObstacles must be a JSON array";
      }
    }
    std::optional<LabFieldOwner> const ownerOpt = LabConfigFieldOwner(key);
    LabFieldOwner const owner = ownerOpt.value_or(LabFieldOwner::LeafOnly);
    if (owner == LabFieldOwner::LeafOnly) {
      return std::string{axisName} + " " + parentPath + " sets leaf-only key '" + key + "'";
    }
    if (key == "events") {
      if (!val.is<picojson::array>()) {
        return std::string{axisName} + " " + parentPath + ": events must be an array";
      }
      if (axisOwner != LabFieldOwner::TaskBase) {
        for (picojson::value const& ev : val.get<picojson::array>()) {
          if (!ev.is<picojson::object>() || !ev.get<picojson::object>().contains("kind") ||
              !ev.get<picojson::object>().at("kind").is<std::string>() ||
              ev.get<picojson::object>().at("kind").get<std::string>() != kRandomizeField) {
            return std::string{axisName} + " " + parentPath +
                " may only author randomize_field events (other events belong in base)";
          }
        }
      }
      continue;
    }
    if (key == kSlotsKey) {
      if (!val.is<picojson::object>()) {
        return std::string{axisName} + " " + parentPath + ": slots must be an object";
      }
      for (auto const& [slotName, slotVal] : val.get<picojson::object>()) {
        if (!slotVal.is<picojson::object>()) {
          return std::string{axisName} + " " + parentPath + ": slots." + slotName +
              " must be an object";
        }
        for (auto const& [slotField, _] : slotVal.get<picojson::object>()) {
          std::optional<LabFieldOwner> const sOwnerOpt = SlotBotFieldOwner(slotField);
          LabFieldOwner const sOwner = sOwnerOpt.value_or(LabFieldOwner::LeafOnly);
          if (sOwner == LabFieldOwner::LeafOnly) {
            return std::string{axisName} + " " + parentPath + " sets leaf-only slot field 'slots." +
                slotName + "." + slotField + "'";
          }
          if (sOwner != axisOwner) {
            return std::string{axisName} + " " + parentPath + " sets 'slots." + slotName + "." +
                slotField + "', which is owned by " + OwnerAxisName(sOwner);
          }
        }
      }
      continue;
    }
    if (owner != LabFieldOwner::Merged && owner != axisOwner) {
      return std::string{axisName} + " " + parentPath + " sets '" + key + "', which is owned by " +
          OwnerAxisName(owner);
    }
  }
  return {};
}

std::string RenameSlotKeysInParent(
    char const* axisName,
    std::map<std::string, std::string> const& slotMap,
    bool stripSingleSlotPrefix,
    picojson::object& parentObj) {
  auto const renameMap = [&](char const* key) -> std::string {
    auto const it = parentObj.find(key);
    if (it == parentObj.end() || !it->second.is<picojson::object>()) {
      return {};
    }
    picojson::object renamed;
    for (auto const& [k, v] : it->second.get<picojson::object>()) {
      auto const mIt = slotMap.find(k);
      std::string const dst = mIt == slotMap.end() ? k : mIt->second;
      if (renamed.contains(dst)) {
        return std::string{axisName} + ": slotMap rename collides on " + key + "." + dst;
      }
      renamed.emplace(dst, v);
    }
    it->second = picojson::value{renamed};
    return {};
  };
  if (std::string err = renameMap("slots"); !err.empty()) {
    return err;
  }
  if (std::string err = renameMap("actionInterface"); !err.empty()) {
    return err;
  }
  if (!slotMap.empty()) {
    if (auto const vIt = parentObj.find("verification");
        vIt != parentObj.end() && vIt->second.is<picojson::array>()) {
      for (picojson::value& elem : vIt->second.get<picojson::array>()) {
        if (!elem.is<picojson::object>()) {
          continue;
        }
        auto& o = elem.get<picojson::object>();
        auto const atIt = o.find("at");
        if (atIt == o.end() || !atIt->second.is<std::string>()) {
          continue;
        }
        std::string const& s = atIt->second.get<std::string>();
        if (!s.starts_with("slots/")) {
          continue;
        }
        std::size_t const slash = s.find('/', 6);
        std::string const slot = slash == std::string::npos ? s.substr(6) : s.substr(6, slash - 6);
        if (auto const m = slotMap.find(slot); m != slotMap.end()) {
          atIt->second = picojson::value{
              "slots/" + m->second +
              (slash == std::string::npos ? std::string{} : s.substr(slash))};
        }
      }
    }
    // Rewrite `<logical>.<part>` prefixes for both single-entry and multi-entry slotMaps. When the
    // merged embodiment has only a single physical slot, normalize `<logical>.<part>` to bare
    // `<part>` to match single-slot TaskEnv controller naming (bare names without a dot stay
    // untouched).
    auto const renameControllerPrefix = [&slotMap, stripSingleSlotPrefix](picojson::array& arr) {
      for (picojson::value& elem : arr) {
        if (!elem.is<picojson::object>()) {
          continue;
        }
        picojson::object& o = elem.get<picojson::object>();
        auto const cIt = o.find("controller");
        if (cIt == o.end() || !cIt->second.is<std::string>()) {
          continue;
        }
        std::string const& ctrl = cIt->second.get<std::string>();
        std::size_t const dot = ctrl.find('.');
        if (dot == std::string::npos) {
          continue;
        }
        auto const mIt = slotMap.find(ctrl.substr(0, dot));
        if (mIt != slotMap.end()) {
          cIt->second = picojson::value{
              stripSingleSlotPrefix ? ctrl.substr(dot + 1) : (mIt->second + ctrl.substr(dot))};
        }
      }
    };
    if (auto const aIt = parentObj.find("actions");
        aIt != parentObj.end() && aIt->second.is<picojson::array>()) {
      renameControllerPrefix(aIt->second.get<picojson::array>());
    }
    if (auto const fIt = parentObj.find("actionFilters");
        fIt != parentObj.end() && fIt->second.is<picojson::array>()) {
      renameControllerPrefix(fIt->second.get<picojson::array>());
    }
  }
  // Rewrite `<logicalSlot>/<role>`, `slot/actuator/<logicalSlot>/<part>`,
  // `slot/controller/<logicalSlot>/<name>` and `filter/<logicalSlot>.<ctrl>` DR and event targets.
  auto const renameRoleTarget = [&slotMap,
                                 stripSingleSlotPrefix](std::string const& target) -> std::string {
    if (target.starts_with("filter/")) {
      std::string const ctrl = target.substr(7);
      std::size_t const dot = ctrl.find('.');
      if (dot != std::string::npos) {
        auto const mIt = slotMap.find(ctrl.substr(0, dot));
        if (mIt != slotMap.end()) {
          return "filter/" +
              (stripSingleSlotPrefix ? ctrl.substr(dot + 1) : (mIt->second + ctrl.substr(dot)));
        }
      }
      return target;
    }
    for (std::string_view const kind : {"slot/actuator/", "slot/controller/"}) {
      std::size_t const end = target.find('/', kind.size());
      if (target.starts_with(kind) && end != std::string::npos) {
        auto const mIt = slotMap.find(target.substr(kind.size(), end - kind.size()));
        return mIt == slotMap.end() ? target : std::string{kind} + mIt->second + target.substr(end);
      }
    }
    auto const renameOne = [&slotMap](std::string const& t) -> std::string {
      std::size_t const slash = t.find('/');
      if (slash == std::string::npos) {
        return t;
      }
      std::string_view const rest = std::string_view{t}.substr(slash + 1);
      bool const isRole = rest.starts_with("groups/") || rest.starts_with("fingers/") ||
          rest.starts_with("links/") || rest.starts_with("joints/") ||
          rest == "end_effector/joints";
      if (!isRole) {
        return t;
      }
      auto const mIt = slotMap.find(t.substr(0, slash));
      return mIt != slotMap.end() ? (mIt->second + t.substr(slash)) : t;
    };
    if (target.starts_with("pair/")) {
      std::size_t const bar = target.find('|', 5);
      if (bar != std::string::npos) {
        return "pair/" + renameOne(target.substr(5, bar - 5)) + "|" +
            renameOne(target.substr(bar + 1));
      }
    }
    return renameOne(target);
  };
  auto const renameDrArray = [&renameRoleTarget](picojson::array& arr) {
    for (picojson::value& elem : arr) {
      if (elem.is<picojson::object>()) {
        auto& o = elem.get<picojson::object>();
        if (auto tIt = o.find("target"); tIt != o.end() && tIt->second.is<std::string>()) {
          tIt->second = picojson::value{renameRoleTarget(tIt->second.get<std::string>())};
        }
      }
    }
  };
  if (auto const dIt = parentObj.find("dr");
      dIt != parentObj.end() && dIt->second.is<picojson::array>()) {
    renameDrArray(dIt->second.get<picojson::array>());
  }
  if (auto const vIt = parentObj.find(std::string{kVariantsKey});
      vIt != parentObj.end() && vIt->second.is<picojson::object>()) {
    for (auto& [_, vVal] : vIt->second.get<picojson::object>()) {
      if (vVal.is<picojson::object>()) {
        auto& vo = vVal.get<picojson::object>();
        if (auto vdIt = vo.find("dr"); vdIt != vo.end() && vdIt->second.is<picojson::array>()) {
          renameDrArray(vdIt->second.get<picojson::array>());
        }
      }
    }
  }
  // An object's parent may be a link, `<logicalSlot>/links/<link>`.
  if (auto const oIt = parentObj.find("objects");
      oIt != parentObj.end() && oIt->second.is<picojson::array>()) {
    for (picojson::value& elem : oIt->second.get<picojson::array>()) {
      if (!elem.is<picojson::object>()) {
        continue;
      }
      auto& object = elem.get<picojson::object>();
      auto const pIt = object.find("parent");
      if (pIt == object.end() || !pIt->second.is<std::string>()) {
        continue;
      }
      std::string const parent = pIt->second.get<std::string>();
      std::size_t const slash = parent.find('/');
      auto const mIt = slotMap.find(parent.substr(0, slash));
      if (dr::NamesLink(parent) && mIt != slotMap.end()) {
        pIt->second = picojson::value{mIt->second + parent.substr(slash)};
      }
    }
  }
  if (auto const eIt = parentObj.find("events");
      eIt != parentObj.end() && eIt->second.is<picojson::array>()) {
    for (picojson::value& elem : eIt->second.get<picojson::array>()) {
      if (elem.is<picojson::object>()) {
        auto& o = elem.get<picojson::object>();
        if (auto pIt = o.find("params"); pIt != o.end() && pIt->second.is<picojson::object>()) {
          auto& po = pIt->second.get<picojson::object>();
          if (auto tIt = po.find("target"); tIt != po.end() && tIt->second.is<std::string>()) {
            tIt->second = picojson::value{renameRoleTarget(tIt->second.get<std::string>())};
          }
        }
      }
    }
  }
  return {};
}

struct DrIdentity {
  std::string key;
  std::string target;
  auto operator<=>(DrIdentity const&) const = default;
};

std::optional<DrIdentity> IdentityOfDrEntry(picojson::value const& item, std::string& error) {
  if (!item.is<picojson::object>()) {
    error = "dr entry must be a JSON object";
    return std::nullopt;
  }
  picojson::object const& obj = item.get<picojson::object>();
  auto const kIt = obj.find("key");
  if (kIt == obj.end() || !kIt->second.is<std::string>() ||
      kIt->second.get<std::string>().empty()) {
    error = "dr entry requires non-empty string \"key\"";
    return std::nullopt;
  }
  std::string const& key = kIt->second.get<std::string>();
  if (key.starts_with("dr/fleet/")) {
    return DrIdentity{.key = key, .target = ""};
  }
  auto const tIt = obj.find("target");
  if (tIt == obj.end() || !tIt->second.is<std::string>() ||
      tIt->second.get<std::string>().empty()) {
    error = "dr entry '" + key + "' requires non-empty string \"target\"";
    return std::nullopt;
  }
  return DrIdentity{.key = key, .target = tIt->second.get<std::string>()};
}

std::string FormatDrId(DrIdentity const& id) {
  return "(" + id.key + (id.target.empty() ? "" : ", " + id.target) + ")";
}

template <typename Key>
struct KeyedMergeTable {
  struct Slot {
    Key id;
    picojson::value entry;
    std::string source;
    bool collided = false;
    std::string secondSource;
  };
  std::vector<Slot> slots;
  std::map<Key, std::size_t> indexById;

  void AddParent(Key const& id, picojson::value const& entry, std::string const& source) {
    if (auto const existing = indexById.find(id); existing != indexById.end()) {
      slots[existing->second].collided = true;
      slots[existing->second].secondSource = source;
    } else {
      indexById.emplace(id, slots.size());
      slots.push_back({.id = id, .entry = entry, .source = source});
    }
  }

  void ApplyLeaf(Key const& id, picojson::value const& entry) {
    if (auto const existing = indexById.find(id); existing != indexById.end()) {
      slots[existing->second].entry = entry;
      slots[existing->second].collided = false;
      slots[existing->second].source = "leaf";
    } else {
      indexById.emplace(id, slots.size());
      slots.push_back({.id = id, .entry = entry, .source = "leaf"});
    }
  }

  template <typename FormatCollision>
  std::string Emit(picojson::array& out, FormatCollision&& formatCollision) const {
    out.clear();
    for (Slot const& slot : slots) {
      if (slot.collided) {
        return formatCollision(slot);
      }
      out.push_back(slot.entry);
    }
    return {};
  }
};

std::string MergeDrArraysKeyed(
    std::vector<std::pair<std::string, picojson::array const*>> const& parentArrays,
    picojson::array const* leafArray,
    std::set<DrIdentity> const& droppedKeys,
    picojson::array& mergedOut) {
  KeyedMergeTable<DrIdentity> table;

  for (auto const& [axisName, arr] : parentArrays) {
    if (arr == nullptr) {
      continue;
    }
    std::set<DrIdentity> seenInParent;
    for (picojson::value const& item : *arr) {
      std::string err;
      std::optional<DrIdentity> const id = IdentityOfDrEntry(item, err);
      if (!id.has_value()) {
        return axisName + ": " + err;
      }
      if (!seenInParent.insert(*id).second) {
        return axisName + ": duplicate dr entry for " + FormatDrId(*id);
      }
      if (!droppedKeys.contains(*id)) {
        table.AddParent(*id, item, axisName);
      }
    }
  }

  if (leafArray != nullptr) {
    std::set<DrIdentity> seenInLeaf;
    for (picojson::value const& item : *leafArray) {
      std::string err;
      std::optional<DrIdentity> const id = IdentityOfDrEntry(item, err);
      if (!id.has_value()) {
        return "leaf dr: " + err;
      }
      if (!seenInLeaf.insert(*id).second) {
        return "leaf dr: duplicate dr entry for " + FormatDrId(*id);
      }
      table.ApplyLeaf(*id, item);
    }
  }

  return table.Emit(mergedOut, [](auto const& slot) {
    return "dr collision on " + FormatDrId(slot.id) + " between " + slot.source + " and " +
        slot.secondSource + " (override in leaf or drop via dropDr)";
  });
}

struct ParentAxis {
  char const* key;
  LabFieldOwner owner;
  std::string* sourceOut;
  bool present = false;
  std::filesystem::path path{};
  picojson::object obj{};
};

/* Whether `entry` of the task's list `list` is called `name`: a DR entry by its key. */
bool IsCalled(picojson::value const& entry, std::string const& list, std::string const& name) {
  if (name.empty() || !entry.is<picojson::object>()) {
    return false;
  }
  picojson::object const& fields = entry.get<picojson::object>();
  auto const called = fields.find(list == "dr" ? "key" : "name");
  return called != fields.end() && called->second.is<std::string>() &&
      called->second.get<std::string>() == name;
}

/* Fills in task base `base`, read from `path`, from the part it shares with other tasks, the file
   its own "base" names. Its keys replace that file's, each whole, and a name in one of its lists
   stands for that file's entry of the name. It has each of that file's lists itself, or a new entry
   there would change it unnoticed. Sets `sharedFile`; a problem, or empty. */
std::string FillInSharedBase(
    std::filesystem::path const& path,
    picojson::object& base,
    std::string& sharedFile) {
  auto const named = base.find("base");
  if (named == base.end()) {
    return {};
  }
  if (!named->second.is<std::string>()) {
    return path.string() + ": base must be a lab file's path";
  }
  std::filesystem::path const sharedPath =
      (path.parent_path() / named->second.get<std::string>()).lexically_normal();
  base.erase(named);
  sharedFile = sharedPath.string();
  picojson::value read;
  std::string problem;
  if (!ReadJsonObject(sharedFile, read, problem)) {
    return problem;
  }
  picojson::object& shared = read.get<picojson::object>();
  problem = ValidateParentOwnership("shared base", LabFieldOwner::TaskBase, sharedFile, shared);
  if (!problem.empty()) {
    return problem;
  }
  RebaseParentPaths(sharedPath.parent_path(), path.parent_path(), shared);
  for (auto& [key, value] : base) {
    if (!value.is<picojson::array>()) {
      continue;
    }
    picojson::array entries;
    if (auto const list = shared.find(key);
        list != shared.end() && list->second.is<picojson::array>()) {
      entries = list->second.get<picojson::array>();
    }
    for (picojson::value& item : value.get<picojson::array>()) {
      if (!item.is<std::string>()) {
        continue;
      }
      std::string const name = item.get<std::string>();
      auto const isNamed = [&](auto const& entry) { return IsCalled(entry, key, name); };
      if (auto const count = std::ranges::count_if(entries, isNamed); count != 1) {
        return path.string() + ": " + key + " names '" + name + "', which " + sharedFile +
            (count == 0 ? " doesn't have" : " has more than once");
      }
      item = *std::ranges::find_if(entries, isNamed);
    }
  }
  for (auto const& [key, value] : shared) {
    if (value.is<picojson::array>() && !base.contains(key)) {
      return path.string() + ": needs its own " + key + ", [] for none, as " + sharedFile +
          " has some";
    }
  }
  base.insert(shared.begin(), shared.end());
  return {};
}

std::string LoadMultiAxisParents(
    std::filesystem::path const& directory,
    picojson::object const& leaf,
    std::array<ParentAxis, 3>& parents,
    std::string& sharedBaseFile) {
  for (ParentAxis& parent : parents) {
    auto const it = leaf.find(parent.key);
    if (it == leaf.end()) {
      continue;
    }
    if (!it->second.is<std::string>() || it->second.get<std::string>().empty()) {
      return std::string{parent.key} + " must be a non-empty lab file path";
    }
    parent.path = std::filesystem::path{it->second.get<std::string>()};
    if (parent.path.is_relative()) {
      parent.path = (directory / parent.path).lexically_normal();
    }
    picojson::value loadedParent;
    std::string err;
    if (!ReadJsonObject(parent.path.string(), loadedParent, err)) {
      return std::string{parent.key} + ": " + err;
    }
    parent.present = true;
    parent.obj = loadedParent.get<picojson::object>();
    *parent.sourceOut = parent.path.string();
    if (parent.owner == LabFieldOwner::TaskBase) {
      if (std::string problem = FillInSharedBase(parent.path, parent.obj, sharedBaseFile);
          !problem.empty()) {
        return "base: " + problem;
      }
    }
    if (std::string ownErr =
            ValidateParentOwnership(parent.key, parent.owner, parent.path.string(), parent.obj);
        !ownErr.empty()) {
      return ownErr;
    }
    RebaseParentPaths(parent.path.parent_path(), directory, parent.obj);
  }
  return {};
}

std::string ApplyMultiAxisSlotMap(
    picojson::object const& leaf,
    std::array<ParentAxis, 3>& parents,
    bool& hasSlotMap,
    std::set<std::string>& mappedPhysicalSlots) {
  auto const smIt = leaf.find("slotMap");
  if (smIt == leaf.end()) {
    return {};
  }
  if (!smIt->second.is<picojson::object>() || smIt->second.get<picojson::object>().empty()) {
    return "slotMap must be a non-empty JSON object mapping logical to physical slot names";
  }
  hasSlotMap = true;
  std::map<std::string, std::string> slotMap;
  for (auto const& [logical, physVal] : smIt->second.get<picojson::object>()) {
    if (logical.empty() || !physVal.is<std::string>() || physVal.get<std::string>().empty()) {
      return "slotMap entries must map non-empty logical slot name to non-empty physical slot";
    }
    std::string const& phys = physVal.get<std::string>();
    if (!mappedPhysicalSlots.insert(phys).second) {
      return "slotMap maps two logical slots to the same physical slot '" + phys + "'";
    }
    slotMap.emplace(logical, phys);
  }
  ParentAxis& emb = parents[0];
  ParentAxis& ctrl = parents[1];
  ParentAxis& base = parents[2];
  picojson::object const* embSlots =
      (emb.present && emb.obj.contains("slots") && emb.obj.at("slots").is<picojson::object>())
      ? &emb.obj.at("slots").get<picojson::object>()
      : nullptr;
  picojson::object const* leafSlots =
      (leaf.contains("slots") && leaf.at("slots").is<picojson::object>())
      ? &leaf.at("slots").get<picojson::object>()
      : nullptr;
  std::set<std::string> mergedSlotNames = mappedPhysicalSlots;
  if (leafSlots != nullptr) {
    for (auto const& [s, _] : *leafSlots) {
      mergedSlotNames.insert(s);
    }
  }
  bool const stripSingleSlotPrefix = mergedSlotNames.size() == 1;
  if (ctrl.present) {
    if (std::string err =
            RenameSlotKeysInParent("controlBase", slotMap, stripSingleSlotPrefix, ctrl.obj);
        !err.empty()) {
      return err;
    }
  }
  if (base.present) {
    if (std::string err = RenameSlotKeysInParent("base", slotMap, stripSingleSlotPrefix, base.obj);
        !err.empty()) {
      return err;
    }
  }
  for (std::string const& phys : mappedPhysicalSlots) {
    bool const inEmb = embSlots != nullptr && embSlots->contains(phys);
    bool const inLeaf = leafSlots != nullptr && leafSlots->contains(phys);
    if (!inEmb && !inLeaf) {
      return "slotMap target physical slot '" + phys +
          "' does not exist in embodimentBase.slots or leaf slots";
    }
  }
  return {};
}

std::string MergeMultiAxisCollisionPolicyAndObstacles(
    ParentAxis const& ctrl,
    ParentAxis const& base,
    picojson::object const& leaf,
    picojson::object& merged) {
  auto const appendUniquePairs = [](picojson::array& dst, picojson::array const& src) {
    std::set<std::string> seen;
    for (picojson::value const& elem : dst) {
      seen.insert(elem.serialize());
    }
    for (picojson::value const& elem : src) {
      if (seen.insert(elem.serialize()).second) {
        dst.push_back(elem);
      }
    }
  };
  auto const mergeObstaclesByName =
      [](picojson::array& dst, picojson::array const& src, char const* label) -> std::string {
    std::map<std::string, std::size_t> indexByName;
    for (std::size_t i = 0; i < dst.size(); ++i) {
      if (dst[i].is<picojson::object>() && dst[i].get<picojson::object>().contains("name") &&
          dst[i].get<picojson::object>().at("name").is<std::string>()) {
        indexByName[dst[i].get<picojson::object>().at("name").get<std::string>()] = i;
      }
    }
    for (picojson::value const& item : src) {
      if (!item.is<picojson::object>()) {
        return std::string{label} + " entries must be JSON objects";
      }
      auto const& o = item.get<picojson::object>();
      auto const nIt = o.find("name");
      if (nIt != o.end() && nIt->second.is<std::string>() &&
          !nIt->second.get<std::string>().empty()) {
        std::string const& name = nIt->second.get<std::string>();
        if (auto const existing = indexByName.find(name); existing != indexByName.end()) {
          dst[existing->second] = item;
        } else {
          indexByName.emplace(name, dst.size());
          dst.push_back(item);
        }
      } else {
        dst.push_back(item);
      }
    }
    return {};
  };

  bool hasPolicy = false;
  picojson::object mergedPolicy;
  if (ctrl.present && ctrl.obj.contains("collisionPolicy")) {
    if (!ctrl.obj.at("collisionPolicy").is<picojson::object>()) {
      return "controlBase: collisionPolicy must be a JSON object";
    }
    mergedPolicy = ctrl.obj.at("collisionPolicy").get<picojson::object>();
    hasPolicy = true;
  }
  if (base.present && base.obj.contains("collisionPolicy")) {
    picojson::object const& basePol = base.obj.at("collisionPolicy").get<picojson::object>();
    if (auto const exIt = basePol.find("excludeGroupPairs");
        exIt != basePol.end() && exIt->second.is<picojson::array>()) {
      picojson::array dstPairs;
      if (auto const prev = mergedPolicy.find("excludeGroupPairs");
          prev != mergedPolicy.end() && prev->second.is<picojson::array>()) {
        dstPairs = prev->second.get<picojson::array>();
      }
      appendUniquePairs(dstPairs, exIt->second.get<picojson::array>());
      mergedPolicy["excludeGroupPairs"] = picojson::value{dstPairs};
      hasPolicy = true;
    }
  }
  if (leaf.contains("collisionPolicy")) {
    if (!leaf.at("collisionPolicy").is<picojson::object>()) {
      return "collisionPolicy must be a JSON object";
    }
    hasPolicy = true;
    for (auto const& [ck, cv] : leaf.at("collisionPolicy").get<picojson::object>()) {
      if (ck == "excludeGroupPairs" && cv.is<picojson::array>()) {
        picojson::array const& leafPairs = cv.get<picojson::array>();
        if (leafPairs.empty()) {
          mergedPolicy["excludeGroupPairs"] = picojson::value{picojson::array{}};
        } else {
          picojson::array dstPairs;
          if (auto const prev = mergedPolicy.find("excludeGroupPairs");
              prev != mergedPolicy.end() && prev->second.is<picojson::array>()) {
            dstPairs = prev->second.get<picojson::array>();
          }
          appendUniquePairs(dstPairs, leafPairs);
          mergedPolicy["excludeGroupPairs"] = picojson::value{dstPairs};
        }
      } else {
        mergedPolicy[ck] = cv;
      }
    }
  }

  bool hasDynObs = false;
  picojson::array mergedDynObs;
  if (base.present && base.obj.contains("dynamicObstacles")) {
    if (!base.obj.at("dynamicObstacles").is<picojson::array>()) {
      return "base: dynamicObstacles must be a JSON array";
    }
    mergedDynObs = base.obj.at("dynamicObstacles").get<picojson::array>();
    hasDynObs = true;
  }
  if (leaf.contains("dynamicObstacles")) {
    if (!leaf.at("dynamicObstacles").is<picojson::array>()) {
      return "dynamicObstacles must be a JSON array";
    }
    picojson::array const& leafObs = leaf.at("dynamicObstacles").get<picojson::array>();
    hasDynObs = true;
    if (leafObs.empty()) {
      mergedDynObs.clear();
    } else if (std::string err = mergeObstaclesByName(mergedDynObs, leafObs, "dynamicObstacles");
               !err.empty()) {
      return err;
    }
  }
  if (hasPolicy) {
    merged["collisionPolicy"] = picojson::value{mergedPolicy};
  }
  if (hasDynObs) {
    merged["dynamicObstacles"] = picojson::value{mergedDynObs};
  }
  return {};
}

std::string MergeMultiAxisSlots(
    std::array<ParentAxis, 3> const& parents,
    picojson::object const& leaf,
    bool hasSlotMap,
    std::set<std::string> const& mappedPhysicalSlots,
    picojson::object& merged) {
  std::set<std::string> activeSlots;
  if (hasSlotMap) {
    activeSlots = mappedPhysicalSlots;
  } else {
    for (ParentAxis const& parent : parents) {
      if (parent.present && parent.obj.contains("slots") &&
          parent.obj.at("slots").is<picojson::object>()) {
        for (auto const& [s, _] : parent.obj.at("slots").get<picojson::object>()) {
          activeSlots.insert(s);
        }
      }
    }
  }
  if (leaf.contains("slots")) {
    if (!leaf.at("slots").is<picojson::object>()) {
      return "slots must be an object";
    }
    for (auto const& [s, _] : leaf.at("slots").get<picojson::object>()) {
      activeSlots.insert(s);
    }
  }
  if (activeSlots.empty()) {
    return {};
  }
  picojson::object mergedSlots;
  for (std::string const& slotName : activeSlots) {
    picojson::object slotObj;
    std::map<std::string, std::string> fieldSource;
    picojson::object const* leafSlot = nullptr;
    if (leaf.contains("slots")) {
      picojson::object const& ls = leaf.at("slots").get<picojson::object>();
      if (auto const it = ls.find(slotName); it != ls.end()) {
        if (!it->second.is<picojson::object>()) {
          return "slots." + slotName + " must be an object";
        }
        leafSlot = &it->second.get<picojson::object>();
      }
    }
    for (ParentAxis const& parent : parents) {
      if (!parent.present || !parent.obj.contains("slots") ||
          !parent.obj.at("slots").is<picojson::object>()) {
        continue;
      }
      picojson::object const& ps = parent.obj.at("slots").get<picojson::object>();
      auto const it = ps.find(slotName);
      if (it == ps.end()) {
        continue;
      }
      for (auto const& [sf, sv] : it->second.get<picojson::object>()) {
        if (auto const prev = fieldSource.find(sf); prev != fieldSource.end()) {
          if (leafSlot == nullptr || !leafSlot->contains(sf)) {
            return "slots." + slotName + "." + sf + " is set by both " + prev->second + " and " +
                parent.key;
          }
        } else {
          fieldSource.emplace(sf, parent.key);
          slotObj[sf] = sv;
        }
      }
    }
    if (leafSlot != nullptr) {
      for (auto const& [sf, sv] : *leafSlot) {
        slotObj[sf] = sv;
      }
    }
    mergedSlots[slotName] = picojson::value{slotObj};
  }
  merged["slots"] = picojson::value{mergedSlots};
  return {};
}

std::string ParseLeafDropDr(
    picojson::object const& leaf,
    std::set<DrIdentity>& droppedDr,
    std::set<std::string>& droppedEvents) {
  auto const ddIt = leaf.find("dropDr");
  if (ddIt == leaf.end()) {
    return {};
  }
  if (!ddIt->second.is<picojson::array>()) {
    return "dropDr must be a JSON array";
  }
  for (picojson::value const& item : ddIt->second.get<picojson::array>()) {
    if (!item.is<picojson::object>()) {
      return "dropDr items must be JSON objects";
    }
    picojson::object const& o = item.get<picojson::object>();
    if (o.contains("event")) {
      if (o.size() != 1 || !o.at("event").is<std::string>() ||
          o.at("event").get<std::string>().empty()) {
        return R"(dropDr event entry must be {"event": "<non-empty name>"})";
      }
      droppedEvents.insert(o.at("event").get<std::string>());
    } else if (o.contains("key")) {
      if (!o.at("key").is<std::string>() || o.at("key").get<std::string>().empty()) {
        return R"(dropDr entry must be {"key": "...", "target": "..."})";
      }
      std::string const& key = o.at("key").get<std::string>();
      if (key.starts_with("dr/fleet/")) {
        if (o.size() == 1 ||
            (o.size() == 2 && o.contains("target") && o.at("target").is<std::string>() &&
             o.at("target").get<std::string>().empty())) {
          droppedDr.insert({.key = key, .target = ""});
        } else {
          return R"(dropDr entry for 'dr/fleet/...' must omit 'target' (fleet DR is keyed by key alone))";
        }
      } else if (
          o.size() != 2 || !o.contains("target") || !o.at("target").is<std::string>() ||
          o.at("target").get<std::string>().empty()) {
        return R"(dropDr entry must be {"key": "...", "target": "..."})";
      } else {
        droppedDr.insert({.key = key, .target = o.at("target").get<std::string>()});
      }
    } else {
      return R"(dropDr entry must specify {"key", "target"} or {"event": "..."})";
    }
  }
  return {};
}

std::string MergeMultiAxisDrAndEvents(
    std::array<ParentAxis, 3> const& parents,
    picojson::object const& leaf,
    picojson::object& merged) {
  std::set<DrIdentity> droppedDr;
  std::set<std::string> droppedEvents;
  if (std::string err = ParseLeafDropDr(leaf, droppedDr, droppedEvents); !err.empty()) {
    return err;
  }

  std::set<DrIdentity> parentDrIds;
  std::vector<std::pair<std::string, picojson::array const*>> parentDrArrays;
  for (ParentAxis const& parent : parents) {
    if (!parent.present || !parent.obj.contains("dr")) {
      continue;
    }
    if (!parent.obj.at("dr").is<picojson::array>()) {
      return std::string{parent.key} + ": dr must be a JSON array";
    }
    picojson::array const& arr = parent.obj.at("dr").get<picojson::array>();
    parentDrArrays.emplace_back(parent.key, &arr);
    for (picojson::value const& item : arr) {
      std::string err;
      std::optional<DrIdentity> const id = IdentityOfDrEntry(item, err);
      if (!id.has_value()) {
        return std::string{parent.key} + ": " + err;
      }
      parentDrIds.insert(*id);
    }
  }
  for (DrIdentity const& d : droppedDr) {
    if (!parentDrIds.contains(d)) {
      return "dropDr names " + FormatDrId(d) + " which no parent defines";
    }
  }

  picojson::array const* leafDrArr = nullptr;
  if (leaf.contains("dr")) {
    if (!leaf.at("dr").is<picojson::array>()) {
      return "dr must be a JSON array";
    }
    leafDrArr = &leaf.at("dr").get<picojson::array>();
  }
  picojson::array mergedDr;
  picojson::array const kEmptyLeafDr;
  if (std::string err = MergeDrArraysKeyed(
          parentDrArrays, leafDrArr != nullptr ? leafDrArr : &kEmptyLeafDr, droppedDr, mergedDr);
      !err.empty()) {
    return err;
  }

  KeyedMergeTable<std::string> eventTable;
  std::set<std::string> parentRandFieldNames;
  auto const readEventName = [](picojson::value const& ev) -> std::optional<std::string_view> {
    if (!ev.is<picojson::object>()) {
      return std::nullopt;
    }
    auto const& o = ev.get<picojson::object>();
    auto const it = o.find("name");
    if (it == o.end() || !it->second.is<std::string>()) {
      return std::nullopt;
    }
    return std::string_view{it->second.get<std::string>()};
  };

  for (ParentAxis const& parent : parents) {
    if (!parent.present || !parent.obj.contains("events")) {
      continue;
    }
    for (picojson::value const& ev : parent.obj.at("events").get<picojson::array>()) {
      auto const nameOpt = readEventName(ev);
      if (!nameOpt.has_value()) {
        return std::string{parent.key} + ": event requires string \"name\"";
      }
      picojson::object const& evObj = ev.get<picojson::object>();
      std::string const name(*nameOpt);
      bool const isRf = evObj.contains("kind") && evObj.at("kind").is<std::string>() &&
          evObj.at("kind").get<std::string>() == kRandomizeField;
      if (isRf) {
        parentRandFieldNames.insert(name);
        if (droppedEvents.contains(name)) {
          continue;
        }
      }
      eventTable.AddParent(name, ev, parent.key);
    }
  }
  for (std::string const& evName : droppedEvents) {
    if (!parentRandFieldNames.contains(evName)) {
      return "dropDr names event '" + evName + "' which no parent defines as randomize_field";
    }
  }
  if (leaf.contains("events")) {
    if (!leaf.at("events").is<picojson::array>()) {
      return "events must be a JSON array";
    }
    std::set<std::string> leafEventNames;
    for (picojson::value const& ev : leaf.at("events").get<picojson::array>()) {
      auto const nameOpt = readEventName(ev);
      if (!nameOpt.has_value()) {
        return "leaf events: event requires string \"name\"";
      }
      std::string const name(*nameOpt);
      if (!leafEventNames.insert(name).second) {
        return "duplicate event '" + name + "' in leaf events";
      }
      eventTable.ApplyLeaf(name, ev);
    }
  }
  picojson::array mergedEvents;
  if (std::string err = eventTable.Emit(
          mergedEvents,
          [](auto const& slot) {
            return "randomize_field event collision on '" + slot.id + "' between " + slot.source +
                " and " + slot.secondSource + " (override in leaf or drop via dropDr)";
          });
      !err.empty()) {
    return err;
  }
  if (!mergedDr.empty()) {
    merged["dr"] = picojson::value{mergedDr};
  }
  if (!mergedEvents.empty()) {
    merged["events"] = picojson::value{mergedEvents};
  }
  return {};
}

std::string MergeMultiAxisVariants(
    std::array<ParentAxis, 3> const& parents,
    picojson::object const& leaf,
    picojson::object& merged) {
  struct VariantMerge {
    picojson::object fields;
    std::map<std::string, std::string> fieldSource;
    std::map<std::string, std::pair<std::string, std::string>> collidedFields;
    std::vector<std::pair<std::string, picojson::array const*>> parentDrArrays;
  };
  std::map<std::string, VariantMerge> variantsByName;
  for (ParentAxis const& parent : parents) {
    if (!parent.present || !parent.obj.contains("variants")) {
      continue;
    }
    if (!parent.obj.at("variants").is<picojson::object>()) {
      return std::string{parent.key} + ": variants must be an object";
    }
    for (auto const& [vName, vVal] : parent.obj.at("variants").get<picojson::object>()) {
      if (!vVal.is<picojson::object>()) {
        return std::string{parent.key} + ": variants." + vName + " must be an object";
      }
      VariantMerge& vm = variantsByName[vName];
      for (auto const& [vk, vv] : vVal.get<picojson::object>()) {
        if (vk == "dr") {
          if (!vv.is<picojson::array>()) {
            return std::string{parent.key} + ": variants." + vName + ".dr must be a JSON array";
          }
          vm.parentDrArrays.emplace_back(
              std::string{parent.key} + " variants." + vName, &vv.get<picojson::array>());
          continue;
        }
        if (auto const prev = vm.fieldSource.find(vk); prev != vm.fieldSource.end()) {
          vm.collidedFields.emplace(vk, std::make_pair(prev->second, std::string{parent.key}));
        } else {
          vm.fieldSource.emplace(vk, parent.key);
          vm.fields[vk] = vv;
        }
      }
    }
  }

  std::map<std::string, picojson::object const*> leafVariants;
  if (leaf.contains("variants")) {
    if (!leaf.at("variants").is<picojson::object>()) {
      return "variants must be an object";
    }
    for (auto const& [vName, vVal] : leaf.at("variants").get<picojson::object>()) {
      if (!vVal.is<picojson::object>()) {
        return "variants." + vName + " must be an object";
      }
      leafVariants.emplace(vName, &vVal.get<picojson::object>());
      variantsByName[vName]; // ensure entry exists
    }
  }

  picojson::object mergedVariants;
  for (auto& [vName, vm] : variantsByName) {
    picojson::object const* leafObj = nullptr;
    picojson::array const* leafDr = nullptr;
    if (auto const lIt = leafVariants.find(vName); lIt != leafVariants.end()) {
      leafObj = lIt->second;
      for (auto const& [vk, vv] : *leafObj) {
        if (vk == "dr") {
          if (!vv.is<picojson::array>()) {
            return "variants." + vName + ".dr must be a JSON array";
          }
          leafDr = &vv.get<picojson::array>();
        } else {
          vm.collidedFields.erase(vk);
          vm.fields[vk] = vv;
        }
      }
    }
    if (!vm.collidedFields.empty()) {
      auto const& [fk, pair] = *vm.collidedFields.begin();
      return "variants." + vName + "." + fk + " is defined by both " + pair.first + " and " +
          pair.second + " (resolve in leaf variants)";
    }
    if (!vm.parentDrArrays.empty() || leafDr != nullptr) {
      picojson::array mergedVarDr;
      picojson::array const kEmptyVarDr;
      if (std::string err = MergeDrArraysKeyed(
              vm.parentDrArrays, leafDr != nullptr ? leafDr : &kEmptyVarDr, {}, mergedVarDr);
          !err.empty()) {
        return "variants." + vName + ".dr: " + err;
      }
      if (!mergedVarDr.empty() || leafDr != nullptr) {
        vm.fields["dr"] = picojson::value{mergedVarDr};
      }
    }
    mergedVariants[vName] = picojson::value{vm.fields};
  }
  if (!mergedVariants.empty()) {
    merged["variants"] = picojson::value{mergedVariants};
  }
  return {};
}

std::string MergeMultiAxis(
    std::filesystem::path const& directory,
    std::string const& leafFile,
    picojson::value& root,
    MultiAxisMergeInfo& info) {
  picojson::object& leaf = root.get<picojson::object>();
  info.multiAxis = true;
  if (leaf.contains("objects") || leaf.contains("criteria")) {
    return "leaf lab may not author 'objects' or 'criteria' wholesale; put shared definitions in "
           "the task base and edit via 'labOverrides'";
  }

  std::array<ParentAxis, 3> parents{{
      {.key = "embodimentBase",
       .owner = LabFieldOwner::EmbodimentBase,
       .sourceOut = &info.embodimentBaseFile},
      {.key = "controlBase",
       .owner = LabFieldOwner::ControlBase,
       .sourceOut = &info.controlBaseFile},
      {.key = "base", .owner = LabFieldOwner::TaskBase, .sourceOut = &info.baseFile},
  }};
  if (std::string err = LoadMultiAxisParents(directory, leaf, parents, info.sharedBaseFile);
      !err.empty()) {
    return err;
  }

  bool hasSlotMap = false;
  std::set<std::string> mappedPhysicalSlots;
  if (std::string err = ApplyMultiAxisSlotMap(leaf, parents, hasSlotMap, mappedPhysicalSlots);
      !err.empty()) {
    return err;
  }

  static std::set<std::string_view> const kSpecialKeys{
      "base",
      "embodimentBase",
      "controlBase",
      "slotMap",
      "dropDr",
      "collisionPolicy",
      "dynamicObstacles",
      "slots",
      "dr",
      "events",
      "variants",
      "verification"};
  picojson::object merged;
  std::map<std::string, std::string> keySource;
  for (ParentAxis const& parent : parents) {
    if (!parent.present) {
      continue;
    }
    for (auto const& [key, val] : parent.obj) {
      if (kSpecialKeys.contains(key)) {
        continue;
      }
      if (auto const prev = keySource.find(key); prev != keySource.end()) {
        if (!leaf.contains(key)) {
          return "key '" + key + "' is set by both " + prev->second + " and " + parent.key +
              " (resolve by setting it in the leaf lab)";
        }
      } else {
        keySource.emplace(key, parent.key);
        merged[key] = val;
      }
    }
  }
  for (auto const& [key, val] : leaf) {
    if (!kSpecialKeys.contains(key)) {
      merged[key] = val;
    }
  }

  if (std::string err =
          MergeMultiAxisCollisionPolicyAndObstacles(parents[1], parents[2], leaf, merged);
      !err.empty()) {
    return err;
  }
  if (std::string err = MergeMultiAxisSlots(parents, leaf, hasSlotMap, mappedPhysicalSlots, merged);
      !err.empty()) {
    return err;
  }
  if (std::string err = MergeMultiAxisDrAndEvents(parents, leaf, merged); !err.empty()) {
    return err;
  }
  if (std::string err = MergeMultiAxisVariants(parents, leaf, merged); !err.empty()) {
    return err;
  }
  picojson::array mergedVerification;
  for (ParentAxis const& parent : parents) {
    if (!parent.present) {
      continue;
    }
    if (std::string err = AppendVerificationJson(
            parent.obj,
            parent.sourceOut != nullptr ? *parent.sourceOut : std::string{},
            parent.key,
            mergedVerification,
            info.verificationSources);
        !err.empty()) {
      return err;
    }
  }
  if (std::string err =
          AppendVerificationJson(leaf, leafFile, "", mergedVerification, info.verificationSources);
      !err.empty()) {
    return err;
  }
  if (!mergedVerification.empty()) {
    merged["verification"] = picojson::value{mergedVerification};
  }

  root = picojson::value{merged};
  return {};
}

picojson::value LinkList(std::vector<std::string> const& links) {
  picojson::array list;
  for (std::string const& link : links) {
    list.emplace_back(link);
  }
  return picojson::value{list};
}

/* Adds `own`'s groups to `groups`, refusing to replace a group it already has. */
std::string
AddGroups(picojson::object const& own, std::string const& at, picojson::object& groups) {
  for (auto const& [name, value] : own) {
    if (groups.contains(name)) {
      return at + "." + name + ": the end effector already gives this group";
    }
    groups[name] = value;
  }
  return {};
}

std::string AddSlotGroups(picojson::object own, std::string const& at, picojson::object& groups) {
  if (auto const added = own.find("fingers"); added != own.end()) {
    std::string const atFingers = at + ".fingers";
    if (!added->second.is<picojson::object>()) {
      return atFingers + " must be an object";
    }
    auto const existing = groups.find("fingers");
    if (existing == groups.end() || !existing->second.is<picojson::object>()) {
      return atFingers + ": the end effector has no fingers";
    }
    picojson::object& fingers = existing->second.get<picojson::object>();
    for (auto const& [name, ownGroups] : added->second.get<picojson::object>()) {
      std::string const atFinger = atFingers + "." + name;
      auto const finger = fingers.find(name);
      if (finger == fingers.end()) {
        return atFinger + ": the end effector has no such finger";
      }
      if (!ownGroups.is<picojson::object>()) {
        return atFinger + " must be an object";
      }
      std::string problem = AddGroups(
          ownGroups.get<picojson::object>(), atFinger, finger->second.get<picojson::object>());
      if (!problem.empty()) {
        return problem;
      }
    }
    own.erase(added);
  }
  return AddGroups(own, at, groups);
}

/* Replaces each slot's linkGroupsFrom by the link groups it names (see SlotBot::linkGroupsFrom),
   paths relative to `directory`; a problem, or empty. */
std::string ExpandLinkGroupsFrom(std::filesystem::path const& directory, LabConfig& config) {
  for (auto& [slot, choice] : config.slots) {
    if (choice.linkGroupsFrom.empty()) {
      continue;
    }
    std::string const at = "slots." + slot + ".linkGroupsFrom";
    if (!config.robots.empty()) {
      return at + ": the lab's robots registry gives the link groups";
    }
    picojson::value from;
    std::string problem;
    picojson::parse(from, choice.linkGroupsFrom.begin(), choice.linkGroupsFrom.end(), &problem);
    std::string robotsFile;
    std::string endEffector;
    if (problem.empty() && from.is<picojson::object>() &&
        from.get<picojson::object>().size() == 2) {
      picojson::object const& keys = from.get<picojson::object>();
      auto const robots = keys.find("robots");
      auto const name = keys.find("endEffector");
      if (robots != keys.end() && robots->second.is<std::string>() && name != keys.end() &&
          name->second.is<std::string>()) {
        robotsFile = robots->second.get<std::string>();
        endEffector = name->second.get<std::string>();
      }
    }
    if (robotsFile.empty() || endEffector.empty()) {
      return at + R"( must be {"robots": <path>, "endEffector": <name>})";
    }
    std::filesystem::path registryPath{robotsFile};
    if (registryPath.is_relative()) {
      registryPath = (directory / registryPath).lexically_normal();
    }
    RobotRegistry registry;
    if (!LoadRobotRegistry(registryPath.string(), registry, problem)) {
      return at + ": " + problem;
    }
    auto const effector = registry.endEffectorLinkGroups.find(endEffector);
    if (effector == registry.endEffectorLinkGroups.end()) {
      return at + ": " + registryPath.string() + " has no end effector " + endEffector;
    }
    picojson::object groups;
    for (auto const& [name, links] : effector->second.linkGroups) {
      groups[name] = LinkList(links);
    }
    if (!effector->second.fingers.empty()) {
      picojson::object fingers;
      for (RobotFinger const& finger : effector->second.fingers) {
        picojson::object fingerGroups;
        for (auto const& [name, links] : finger.linkGroups) {
          fingerGroups[name] = LinkList(links);
        }
        fingerGroups.emplace("tipLink", LinkList({finger.tip}));
        fingers[finger.name] = picojson::value{fingerGroups};
      }
      groups["fingers"] = picojson::value{fingers};
    }
    if (!choice.linkGroups.empty()) {
      picojson::value own;
      picojson::parse(own, choice.linkGroups.begin(), choice.linkGroups.end(), &problem);
      if (!problem.empty() || !own.is<picojson::object>()) {
        return "slots." + slot + ".linkGroups must be an object";
      }
      problem = AddSlotGroups(own.get<picojson::object>(), "slots." + slot + ".linkGroups", groups);
      if (!problem.empty()) {
        return problem;
      }
    }
    choice.linkGroups = picojson::value{groups}.serialize();
    choice.linkGroupsFrom.clear();
    config.linkGroupSources.push_back(registryPath.string());
  }
  return {};
}

} // namespace

dr::Entry RandomizeFieldEntry(EventSpec const& event, std::string& problem) {
  problem.clear();
  picojson::value params;
  std::string const text = event.params.empty() ? std::string{"{}"} : event.params;
  picojson::parse(params, text.begin(), text.end(), &problem);
  if (!problem.empty() || !params.is<picojson::object>()) {
    problem = "params must be a JSON object";
    return {};
  }
  picojson::object& fields = params.get<picojson::object>();
  dr::Temporal temporal = dr::Temporal::Reset;
  if (auto const found = fields.find(std::string{kTemporalParam}); found != fields.end()) {
    std::string const when =
        found->second.is<std::string>() ? found->second.get<std::string>() : "";
    if (when == "startup") {
      temporal = dr::Temporal::Startup;
    } else if (when == "interval") {
      temporal = dr::Temporal::Interval;
    } else if (when != "reset") {
      problem = "\"temporal\" is startup, reset or interval";
      return {};
    }
    fields.erase(found);
  }
  dr::Entry entry = dr::ParseFieldEntry(event.name, temporal, params.serialize(), problem);
  if (problem.empty()) {
    problem = dr::CheckField(entry, LabFields());
  }
  return entry;
}

std::string FlattenLabJson(std::string const& text, std::string& error) {
  error.clear();
  picojson::value root;
  std::optional<std::string> repeated;
  UniqueKeys context{&root, repeated};
  auto const end = picojson::_parse(context, text.begin(), text.end(), &error);
  if (repeated) {
    error = "an object sets \"" + *repeated + "\" twice";
  }
  if (!error.empty() || !root.is<picojson::object>()) {
    if (error.empty()) {
      error = "not a JSON object";
    }
    return {};
  }
  if (std::any_of(end, text.end(), [](char c) {
        return c != ' ' && c != '\t' && c != '\r' && c != '\n';
      })) {
    error = "unexpected content after the lab object";
    return {};
  }
  error = NormalizeLabObject(root);
  return error.empty() ? root.serialize() : std::string{};
}

bool LoadLabFile(std::string const& path, LabConfig& config, std::string& error) {
  return LoadLabFile(path, kTrainVariant, config, error);
}

bool ParseLabCollisionPolicy(
    std::string const& collisionPolicyJson,
    std::string const& dynamicObstaclesJson,
    superdex::control::CollisionPolicy& out,
    std::string& error) {
  out = {};
  if (collisionPolicyJson.empty() && dynamicObstaclesJson.empty()) {
    return true;
  }
  picojson::object wrapper;
  if (!collisionPolicyJson.empty()) {
    picojson::value polVal;
    std::string parseErr;
    picojson::parse(polVal, collisionPolicyJson.begin(), collisionPolicyJson.end(), &parseErr);
    if (!parseErr.empty() || !polVal.is<picojson::object>()) {
      error = "collisionPolicy must be a JSON object";
      return false;
    }
    if (polVal.get<picojson::object>().contains("dynamicObstacles")) {
      error =
          "dynamicObstacles must be authored at the top level of the lab, not nested inside "
          "collisionPolicy";
      return false;
    }
    wrapper["collisionPolicy"] = polVal;
  }
  if (!dynamicObstaclesJson.empty()) {
    picojson::value obsVal;
    std::string parseErr;
    picojson::parse(obsVal, dynamicObstaclesJson.begin(), dynamicObstaclesJson.end(), &parseErr);
    if (!parseErr.empty() || !obsVal.is<picojson::array>()) {
      error = "dynamicObstacles must be a JSON array";
      return false;
    }
    wrapper["dynamicObstacles"] = obsVal;
  }
  std::string parseErr;
  std::optional<superdex::control::CollisionPolicy> parsed =
      superdex::control::ParseCollisionPolicyJson(picojson::value{wrapper}.serialize(), parseErr);
  if (!parsed.has_value()) {
    error = "collisionPolicy: " + parseErr;
    return false;
  }
  out = std::move(*parsed);
  return true;
}

bool IsComposedLab(LabConfig const& config) {
  if (config.multiAxis) {
    return true;
  }
  for (auto const& [_, choice] : config.slots) {
    if (choice.controllerModelSource == "golden_ir" ||
        choice.controllerModelSource == "golden_bundle") {
      return true;
    }
  }
  return false;
}

bool NamesSlots(LabConfig const& config) {
  if (config.slots.size() != 1 || !IsComposedLab(config)) {
    return config.slots.size() > 1;
  }
  std::string const prefix = config.slots.begin()->first + ".";
  return std::any_of(config.actions.begin(), config.actions.end(), [&prefix](ActionSpec const& a) {
    return a.controller.starts_with(prefix);
  });
}

template <typename Struct>
std::optional<LabFieldOwner> ReflectedFieldOwner(std::string_view fieldName) {
#if MOCHI_USE_REFLECTION
  auto const& structInfo =
      static_cast<SReflect::StructTypeInfo const&>(SReflect::GetTypeInfo<Struct>());
  for (SReflect::FieldTypeInfo const* field : structInfo._fields) {
    if (std::string_view{field->_name} == fieldName) {
      if (auto const* attr = field->GetAttribute<Attribute_LabFieldOwner>()) {
        return attr->owner;
      }
      return std::nullopt;
    }
  }
#endif
  return std::nullopt;
}

std::optional<LabFieldOwner> LabConfigFieldOwner(std::string_view field) {
  // Merge-only leaf directives that are consumed during MergeMultiAxis before LabConfig reflection.
  if (field == "dropDr") {
    return LabFieldOwner::LeafOnly;
  }
  return ReflectedFieldOwner<LabConfig>(field);
}

std::optional<LabFieldOwner> SlotBotFieldOwner(std::string_view field) {
  return ReflectedFieldOwner<SlotBot>(field);
}

std::string DumpLabConfig(LabConfig const& config) {
  LabConfig resolved = config;
  resolved.variants.clear();
  resolved.labOverrides.clear();
  auto const absolute = [](std::string& path) {
    if (!path.empty() && !path.starts_with("//") && !path.starts_with("@")) {
      path = std::filesystem::absolute(path).lexically_normal().string();
    }
  };
  // A config built in code, or loaded from a bare file name, resolves against the working
  // directory.
  std::string const directory = LabDirectory(config);
  resolved.directory = directory.empty() ? std::filesystem::current_path().string() : directory;
  for (std::string* path :
       {&resolved.directory,
        &resolved.botScene,
        &resolved.task,
        &resolved.robots,
        &resolved.sharedIk.spec}) {
    absolute(*path);
  }
  for (auto& [name, slot] : resolved.slots) {
    absolute(slot.controllerModel);
  }
  for (ActionFilterSpec& filter : resolved.actionFilters) {
    absolute(filter.collisionGeometry);
  }
  return SReflect::ToJsonString(resolved) + "\n";
}

LabConfig WithImplicitBinds(
    LabConfig config,
    std::vector<TerminationSpec> const& implicitTerminations,
    std::vector<std::string> const& appliedDefaults) {
  config.terminations.insert(
      config.terminations.end(), implicitTerminations.begin(), implicitTerminations.end());
  config.appliedDefaults.insert(
      config.appliedDefaults.end(), appliedDefaults.begin(), appliedDefaults.end());
  return config;
}

std::string LabDirectory(LabConfig const& config) {
  if (!config.directory.empty() || config.source.empty()) {
    return config.directory;
  }
  return std::filesystem::path{config.source}.parent_path().string();
}

std::string_view TaskCriteriaAt(LabConfig const& config) {
  return config.taskCriteriaAt.empty() ? names::kTaskCriteriaAtDecision
                                       : std::string_view{config.taskCriteriaAt};
}

bool LoadLabFile(
    std::string const& path,
    std::string const& variant,
    LabConfig& config,
    std::string& error) {
  error.clear();
  picojson::value root;
  if (!ReadJsonObject(path, root, error)) {
    return false;
  }
  std::filesystem::path directory = std::filesystem::path{path}.parent_path();
  if (auto const named = root.get<picojson::object>().find("directory");
      named != root.get<picojson::object>().end()) {
    if (!named->second.is<std::string>() || named->second.get<std::string>().empty()) {
      error = path + ": directory must be a directory's path";
      return false;
    }
    directory = (directory / named->second.get<std::string>()).lexically_normal();
  }
  MultiAxisMergeInfo mergeInfo;
  {
    picojson::object& fields = root.get<picojson::object>();
    bool const isMultiAxis = fields.contains("embodimentBase") || fields.contains("controlBase");
    if (isMultiAxis) {
      if (std::string problem = MergeMultiAxis(directory, path, root, mergeInfo);
          !problem.empty()) {
        error = path + ": " + problem;
        return false;
      }
    } else {
      if (fields.contains("slotMap")) {
        error = path + ": slotMap requires multi-axis composition (embodimentBase or controlBase)";
        return false;
      }
      if (std::string problem =
              MergeBase(directory, path, root, mergeInfo.baseFile, mergeInfo.verificationSources);
          !problem.empty()) {
        error = path + ": " + problem;
        return false;
      }
      if (root.get<picojson::object>().contains("dropDr")) {
        error = path + ": dropDr requires multi-axis composition (embodimentBase or controlBase)";
        return false;
      }
    }
  }
  {
    picojson::object const& mergedObj = root.get<picojson::object>();
    bool const hasTaskKey = mergedObj.contains("task") && mergedObj.at("task").is<std::string>() &&
        !mergedObj.at("task").get<std::string>().empty();
    if (hasTaskKey && (mergedObj.contains("objects") || mergedObj.contains("criteria"))) {
      error = path + ": lab sets both legacy 'task' and native 'objects'/'criteria'; use only one";
      return false;
    }
    if (auto const objIt = mergedObj.find("objects");
        objIt != mergedObj.end() && objIt->second.is<picojson::array>()) {
      for (picojson::value const& item : objIt->second.get<picojson::array>()) {
        if (!item.is<picojson::object>()) {
          continue;
        }
        auto const& itemObj = item.get<picojson::object>();
        for (char const* legacyKey : {"translation", "rotation", "domainRandomizationClass"}) {
          if (itemObj.contains(legacyKey)) {
            error = path + ": native lab objects do not accept legacy '" + legacyKey +
                "'; use 'parentFromSpawn' and 'randomization'";
            return false;
          }
        }
      }
    }
  }
  // Every run names its saved lab this (ResolvedLabPath) and, since the profiles, pins one in it.
  if (path.ends_with("resolved.superdex_lab") &&
      !root.get<picojson::object>().contains("basePhysicsProfile")) {
    MOCHI_LOG_WARNING(
        "%s: this resolved lab predates basePhysicsProfile, so it now runs with '%s' physics. To "
        "replay the saved run, set \"basePhysicsProfile\": \"%s\"; if its build already used "
        "Mochi's default Newton tolerance (from 23 Dec 2026), also set \"newtonRelStepTol\": "
        "1.1920929e-06",
        path.c_str(),
        std::string{names::kSuperDex202612}.c_str(),
        std::string{names::kSuperDexPre202612}.c_str());
  }
  // Simple Reflection parses the text itself: its picojson takes integers as int64. It counts an
  // unknown key, an unknown enum value or a value of the wrong type as an issue.
  LabConfig loaded;
  std::string const text = root.serialize();
  int issues = 0;
  try {
    SReflect::IssueList reports;
    SReflect::FromJsonString(loaded, text, SReflect::DeserializeFlags::Default, &reports);
    issues = static_cast<int>(reports.size());
    issues += ReadMapEntries(root, kSlotsKey, loaded.slots);
    issues += ReadMapEntries(root, kPoseClassesKey, loaded.poseClasses);
    issues += ReadMapEntries(root, kObjectFramesKey, loaded.objectFrames);
    issues += ReadMapEntries(root, kVariantsKey, loaded.variants);
  } catch (std::exception const& e) {
    error = path + ": a value does not fit the lab's fields: " + e.what();
    return false;
  }
  std::string const unknown = UnknownName(SReflect::GetTypeInfo<LabConfig>(), text);
  if (!unknown.empty() || issues > 0) {
    error = path + ": " + (unknown.empty() ? "values do not fit the lab's fields" : unknown);
    return false;
  }
  for (std::size_t idx = 0; idx < loaded.verification.size(); ++idx) {
    if (idx < mergeInfo.verificationSources.size() && !mergeInfo.verificationSources[idx].empty()) {
      loaded.verification[idx]._sourceFile =
          mochi::DynamicString(mergeInfo.verificationSources[idx]);
    } else if (loaded.verification[idx]._sourceFile.empty()) {
      loaded.verification[idx]._sourceFile = mochi::DynamicString(path);
    }
  }
  if (!loaded.labOverrides.empty()) {
    auto const checkLegacySpawnObj = [&](picojson::object const& ovObj) -> bool {
      for (char const* legacyKey : {"translation", "rotation", "domainRandomizationClass"}) {
        if (ovObj.contains(legacyKey)) {
          error = path + ": labOverrides on objects cannot set legacy '" + legacyKey +
              "'; use 'parentFromSpawn' and 'randomization'";
          return false;
        }
      }
      return true;
    };
    for (robotics::BotOverrideEntry const& ov : loaded.labOverrides) {
      if (!ov.enabled) {
        continue;
      }
      std::string_view const atView(ov.at.c_str(), ov.at.size());
      if (atView == "objects") {
        if (!ov.value.text.empty()) {
          picojson::value ovVal;
          std::string ovParseErr;
          picojson::parse(ovVal, ov.value.text.begin(), ov.value.text.end(), &ovParseErr);
          if (ovParseErr.empty() && ovVal.is<picojson::array>()) {
            for (picojson::value const& elem : ovVal.get<picojson::array>()) {
              if (elem.is<picojson::object>() &&
                  !checkLegacySpawnObj(elem.get<picojson::object>())) {
                return false;
              }
            }
          }
        }
      } else if (atView.starts_with("objects/")) {
        std::string_view const rest = atView.substr(8);
        size_t const slash = rest.find('/');
        if (slash == std::string_view::npos) {
          // Target is a SpawnEntry (`objects/<name>`): reject legacy flat keys in its object value.
          if (!ov.value.text.empty()) {
            picojson::value ovVal;
            std::string ovParseErr;
            picojson::parse(ovVal, ov.value.text.begin(), ov.value.text.end(), &ovParseErr);
            if (ovParseErr.empty() && ovVal.is<picojson::object>() &&
                !checkLegacySpawnObj(ovVal.get<picojson::object>())) {
              return false;
            }
          }
        } else {
          // Target is a direct child field of a SpawnEntry (`objects/<name>/<field>`): reject
          // legacy SpawnEntry keys while allowing legitimate nested Transforms (e.g.
          // `objects/<name>/parentFromSpawn` with `{translation, rotation}`).
          std::string_view const field = rest.substr(slash + 1);
          if (field == "translation" || field == "rotation" ||
              field == "domainRandomizationClass") {
            error = path + ": labOverrides on objects cannot set legacy '" + std::string(field) +
                "'; use 'parentFromSpawn' and 'randomization'";
            return false;
          }
        }
      }
    }
    mochi::DynamicArray<robotics::BotOverrideEntry> pending = std::move(loaded.labOverrides);
    loaded.labOverrides.clear();
    robotics::ComposeBotResults overrideRes;
    mochi::Error overrideErr;
    robotics::ApplyOverrides(
        loaded, mochi::MakeConstSpan(pending), path, &overrideRes, overrideErr);
    if (!overrideErr.IsOK() || !overrideRes.issues.empty()) {
      std::string detail = overrideErr.IsOK() ? std::string{} : overrideErr.GetDescription();
      if (!overrideRes.issues.empty()) {
        if (!detail.empty()) {
          detail += ": ";
        }
        detail += std::string(overrideRes.issues.front().message);
      }
      error = path + ": labOverrides: " + detail;
      return false;
    }
  }
  if (auto const slotsIt = root.get<picojson::object>().find(std::string{kSlotsKey});
      slotsIt != root.get<picojson::object>().end() && slotsIt->second.is<picojson::object>()) {
    picojson::object const& slotsObj = slotsIt->second.get<picojson::object>();
    for (auto& [slotName, slotCfg] : loaded.slots) {
      auto const sIt = slotsObj.find(slotName);
      if (sIt != slotsObj.end() && sIt->second.is<picojson::object>()) {
        picojson::object const& sObj = sIt->second.get<picojson::object>();
        slotCfg.hasExplicitGravityCompensated = sObj.contains("gravityCompensated");
        slotCfg.hasExplicitEndEffectorGravity = sObj.contains("endEffectorGravity");
      } else {
        slotCfg.hasExplicitGravityCompensated = false;
        slotCfg.hasExplicitEndEffectorGravity = false;
      }
    }
  }
  loaded.directory = directory.string();
  loaded.multiAxis = mergeInfo.multiAxis;
  loaded.embodimentBaseSource = std::move(mergeInfo.embodimentBaseFile);
  loaded.controlBaseSource = std::move(mergeInfo.controlBaseFile);
  for (std::string* p : {&loaded.botScene, &loaded.task, &loaded.robots}) {
    if (!p->empty() && std::filesystem::path{*p}.is_relative() && !p->starts_with("//") &&
        !p->starts_with("@")) {
      *p = (directory / *p).lexically_normal().string();
    }
  }
  for (auto& entry : loaded.slots) {
    ResolvePathString(directory, entry.second.controllerModel);
    std::string& calibration = entry.second.controllerCalibration;
    picojson::value parsed;
    picojson::parse(parsed, calibration.begin(), calibration.end(), nullptr);
    if (parsed.is<picojson::object>()) {
      ResolveCalibrationPath(directory, directory, parsed.get<picojson::object>());
      calibration = parsed.serialize();
    }
  }
  if (!loaded.taskSpawnablePrefabs.empty()) {
    picojson::value parsed;
    std::string parseError;
    picojson::parse(
        parsed,
        loaded.taskSpawnablePrefabs.begin(),
        loaded.taskSpawnablePrefabs.end(),
        &parseError);
    if (parseError.empty() && (parsed.is<picojson::array>() || parsed.is<picojson::object>())) {
      TransformSpawnablePrefabsPaths(
          parsed, [&directory](std::string& s) { ResolvePathString(directory, s); });
      loaded.taskSpawnablePrefabs = parsed.serialize();
    } else {
      ResolvePathString(directory, loaded.taskSpawnablePrefabs);
    }
  }
  if (std::string& p = loaded.sharedIk.spec; !p.empty() && std::filesystem::path{p}.is_relative()) {
    p = (directory / p).lexically_normal().string();
  }
  for (ActionFilterSpec& filter : loaded.actionFilters) {
    std::string& p = filter.collisionGeometry;
    if (!p.empty() && std::filesystem::path{p}.is_relative()) {
      p = (directory / p).lexically_normal().string();
    }
  }
  std::string problem = ExpandLinkGroupsFrom(directory, loaded);
  if (problem.empty()) {
    problem = CheckLabConfig(loaded);
  }
  loaded.source = path;
  if (problem.empty()) {
    problem = ApplyVariant(variant, loaded);
  }
  if (problem.empty() && variant != kTrainVariant) {
    problem = CheckLabConfig(loaded);
  }
  if (!problem.empty()) {
    error = path + ": " + problem;
    return false;
  }
  loaded.baseSource = std::move(mergeInfo.baseFile);
  loaded.sharedBaseSource = std::move(mergeInfo.sharedBaseFile);
  config = std::move(loaded);
  return true;
}

namespace {

void LogOnce(bool isWarning, std::string const& line) {
  static std::mutex mutex;
  static std::set<std::string, std::less<>> logged;
  std::scoped_lock const lock{mutex};
  if (logged.insert(line).second) {
    if (isWarning) {
      MOCHI_LOG_WARNING("%s", line.c_str());
    } else {
      MOCHI_LOG("%s", line.c_str());
    }
  }
}

void LogWarningOnce(std::string const& line) {
  LogOnce(true, line);
}

void LogInfoOnce(std::string const& line) {
  LogOnce(false, line);
}

void StripCriterionNames(robotics::TerminationCriteria& criteria) {
  auto const stripLeaf = [](robotics::LeafCriterion& leaf) {
    std::visit([](auto& c) { c.name.clear(); }, leaf);
  };
  auto const stripGroup = [&](robotics::CriteriaGroup& group) {
    for (robotics::TerminationCriterion& item : group.criteria) {
      std::visit(
          [&](auto& c) {
            c.name.clear();
            if constexpr (std::is_same_v<std::decay_t<decltype(c)>, robotics::Group>) {
              for (robotics::LeafCriterion& leaf : c.criteria) {
                stripLeaf(leaf);
              }
            }
          },
          item);
    }
  };
  stripGroup(criteria.success);
  stripGroup(criteria.failure);
  for (auto& [_, interim] : criteria.interimCriteria) {
    stripGroup(interim);
  }
}

} // namespace

bool ResolveLabTaskSpec(
    LabConfig const& config,
    robotics::BotTaskPrefab& out,
    int& physicsHzOut,
    double& episodeSOut,
    std::string& error) {
  error.clear();
  out = {};
  physicsHzOut = 0;
  episodeSOut = 0.0;

  bool const hasNative = HasNativeTaskFields(config);
  if (!config.task.empty() && hasNative) {
    error = "lab sets both legacy 'task' and native 'objects'/'criteria'; use only one";
    return false;
  }

  if (config.task.empty()) {
    if (config.physicsHz <= 0 || config.controlHz < 1 || config.physicsHz % config.controlHz != 0) {
      error = "the env's physicsHz must be a positive multiple of controlHz";
      return false;
    }
    if (!(config.episodeS > 0.0) && config.maxSteps <= 0) {
      error = "native lab sets neither positive episodeS nor maxSteps";
      return false;
    }
    if (!MaterializeNativeTaskPrefab(config, out, error)) {
      return false;
    }
    physicsHzOut = config.physicsHz;
    episodeSOut = config.episodeS;
    return true;
  }

  // One-way legacy .superdex_task converter (handles both `resetState` and `_legacySpawns`).
  LogInfoOnce(
      "LabConfig: legacy 'task' file '" + config.task +
      "' is deprecated; migrate to native LabConfig objects/criteria/rates");
  mochi::Error status;
  out = robotics::LoadBotTaskPrefabFromFile(config.task, status);
  if (!status.IsOK()) {
    error = status.GetDescription();
    return false;
  }
  if (out.taskRootOffset.has_value()) {
    mochi::Real3 const t = out.taskRootOffset->GetTranslation();
    mochi::Quaternion const q = out.taskRootOffset->GetRotation();
    bool const translationIsZero =
        std::abs(t[0]) <= 1e-6_r && std::abs(t[1]) <= 1e-6_r && std::abs(t[2]) <= 1e-6_r;
    bool const rotationIsIdentity = std::abs(q.data[3]) >= 1_r - 1e-5_r &&
        std::abs(q.data[0]) <= 1e-5_r && std::abs(q.data[1]) <= 1e-5_r &&
        std::abs(q.data[2]) <= 1e-5_r;
    if (!translationIsZero || !rotationIsIdentity) {
      error = "legacy task '" + config.task +
          "' sets a non-identity taskRootOffset, which has no LabConfig equivalent; "
          "bake the offset into the scene's taskRoot or spawn poses";
      return false;
    }
  }
  physicsHzOut = config.physicsHz > 0 ? config.physicsHz : out.physicsHz;
  if (config.physicsHz > 0 && out.physicsHz > 0 && config.physicsHz != out.physicsHz) {
    LogWarningOnce(
        "TaskEnv: physicsHz " + std::to_string(config.physicsHz) +
        " (the lab's, a variant's or a tool's) replaces " + config.task + "'s " +
        std::to_string(out.physicsHz));
  }
  if (physicsHzOut <= 0 || config.controlHz < 1 || physicsHzOut % config.controlHz != 0) {
    error = (config.physicsHz > 0 ? "the env's" : config.task + ":") +
        std::string{" physicsHz must be a positive multiple of controlHz"};
    return false;
  }
  episodeSOut = config.episodeS > 0.0 ? config.episodeS : static_cast<double>(out.timeLimitS);
  if (!(episodeSOut > 0.0) && config.maxSteps <= 0) {
    error = config.task + ": the task sets no timeLimitS";
    return false;
  }
  out.physicsHz = physicsHzOut;
  out.timeLimitS = static_cast<mochi::real>(episodeSOut);
  return true;
}

bool DumpCanonicalEpisodeSpec(LabConfig const& config, std::string& outJson, std::string& error) {
  robotics::BotTaskPrefab task;
  int physicsHz = 0;
  double episodeS = 0.0;
  if (!ResolveLabTaskSpec(config, task, physicsHz, episodeS, error)) {
    return false;
  }
  StripCriterionNames(task.terminationCriteria);

  auto const parseReflected = [&](std::string const& text, picojson::value& dst) -> bool {
    std::string parseErr;
    picojson::parse(dst, text.begin(), text.end(), &parseErr);
    if (!parseErr.empty()) {
      error = "DumpCanonicalEpisodeSpec: failed to parse serialized field: " + parseErr;
      return false;
    }
    return true;
  };
  picojson::value objectsVal;
  picojson::value criteriaVal;
  if (!parseReflected(SReflect::ToJsonString(task.resetState), objectsVal) ||
      !parseReflected(SReflect::ToJsonString(task.terminationCriteria), criteriaVal)) {
    return false;
  }
  picojson::object doc;
  doc["criteria"] = criteriaVal;
  doc["episodeS"] = picojson::value{episodeS};
  doc["objects"] = objectsVal;
  doc["physicsHz"] = picojson::value{static_cast<int64_t>(physicsHz)};
  doc["taskCriteriaAt"] = picojson::value{std::string{TaskCriteriaAt(config)}};
  outJson = picojson::value{doc}.serialize(/*prettify=*/true);
  return true;
}

} // namespace superdex::lab
