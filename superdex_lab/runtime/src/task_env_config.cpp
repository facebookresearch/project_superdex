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

#include <superdex_lab/names.h>
#include <superdex_lab/params.h>
#include <superdex_lab/robots.h>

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
#include <iterator>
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
    if (outputOffset && (!a.deltaFrom.empty() || !a.closureMode.empty())) {
      return at + "offset '" + a.offset +
          "', a component output, is for absolute slices, without deltaFrom or closureMode";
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
        return f.controller == "arm";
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
    if (!jointQp &&
        (!f.positionMargin.empty() || !f.collisionGeometry.empty() ||
         !f.collisionRelaxation.empty())) {
      return at + "positionMargin, collisionGeometry and collisionRelaxation are joint_qp's";
    }
    if (jointQp &&
        ((!f.collisionRelaxation.empty() && f.collisionRelaxation != "brake_every_joint" &&
          f.collisionRelaxation != "brake" && f.collisionRelaxation != "minimum_violation") ||
         f.controller != "arm" ||
         !std::all_of(f.positionMargin.begin(), f.positionMargin.end(), [](mochi::real m) {
           return std::isfinite(m) && m >= 0;
         }))) {
      return at +
          R"(joint_qp drives controller arm; its collisionRelaxation is "brake_every_joint" (old spelling "brake" accepted) or "minimum_violation" and its positionMargin finite and not negative)";
    }
    if (!f.collisionObjects.empty() && (!jointQp || f.collisionGeometry.empty())) {
      return at + "collisionObjects is joint_qp's, with a collisionGeometry";
    }
    if (f.faultOnPredictedOverlap && (!jointQp || f.collisionGeometry.empty())) {
      return at + "faultOnPredictedOverlap is joint_qp's, with a collisionGeometry";
    }
    if (!f.obstacleInfeasible.empty() && (!jointQp || f.collisionGeometry.empty())) {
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
    if (!f.startInsideSafety.empty() && (!jointQp || f.collisionGeometry.empty())) {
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
          f.controller != "arm" || !IsObject(f.specOverrides)) {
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
      (void)RandomizeFieldEntry(e, problem);
      if (!problem.empty()) {
        return at + " (" + e.name + "): " + problem;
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
std::string CheckSettings(LabConfig const& config) {
  if (config.botScene.empty() || config.task.empty()) {
    return "scene and task are required";
  }
  if (config.controlHz < 1 || config.physicsHz < 0 || !(config.episodeS >= 0.0) ||
      config.maxSteps < 0 || config.settleSteps < 0 || config.resetSettleSteps < 0) {
    return "controlHz must be positive, and physicsHz, episodeS, maxSteps, settleSteps and "
           "resetSettleSteps not negative";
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
    if (choice.endEffectorGravity && (!choice.gravityCompensated || config.robots.empty())) {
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
    for (auto const& [part, type] : choice.controllers) {
      if (config.robots.empty() && type != "actuator" &&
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
    if (auto const arm = choice.controllers.find("arm"); !choice.armSpecOverrides.empty() &&
        (arm == choice.controllers.end() || arm->second != "jsc_v3") &&
        !ExplicitJscV3Arm(choice.controllers, choice.actuatorMode, choice.actuators)) {
      return "slots." + slot +
          ".armSpecOverrides needs the arm's controller to be jsc_v3, or an idc_jsc arm under "
          "actuatorMode explicit";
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
    (void)dr::ParseEntries(config.dr, status, &detail);
    if (!status.IsOK()) {
      return "dr: " + (detail.empty() ? std::string{status.GetDescription()} : detail);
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
  checked.erase("base");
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
std::string
MergeBase(std::filesystem::path const& directory, picojson::value& root, std::string& baseFile) {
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
  auto const rebase = [&](picojson::object& object, char const* key) {
    auto const relative = object.find(key);
    if (relative != object.end() && relative->second.is<std::string>() &&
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
  for (auto const& [key, value] : fields) {
    if (key != "base") {
      merged[key] = value;
    }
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

std::string DumpLabConfig(LabConfig const& config) {
  LabConfig resolved = config;
  resolved.variants.clear();
  auto const absolute = [](std::string& path) {
    if (!path.empty()) {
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
  std::string baseFile;
  if (std::string problem = MergeBase(directory, root, baseFile); !problem.empty()) {
    error = path + ": " + problem;
    return false;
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
  loaded.directory = directory.string();
  for (std::string* p : {&loaded.botScene, &loaded.task, &loaded.robots}) {
    if (!p->empty() && std::filesystem::path{*p}.is_relative()) {
      *p = (directory / *p).lexically_normal().string();
    }
  }
  for (auto& entry : loaded.slots) {
    std::string& p = entry.second.controllerModel;
    if (!p.empty() && std::filesystem::path{p}.is_relative()) {
      p = (directory / p).lexically_normal().string();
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
  if (problem.empty()) {
    problem = ApplyVariant(variant, loaded);
  }
  if (!problem.empty()) {
    error = path + ": " + problem;
    return false;
  }
  loaded.source = path;
  loaded.baseSource = baseFile;
  config = std::move(loaded);
  return true;
}

} // namespace superdex::lab
