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

#include <superdex_lab/task_env_config.h>

namespace superdex::lab {

/// Authoring-only sections of a .superdex_lab. LoadLabFile flattens the keys present in each
/// file before base merging; these structs never supply defaults or replace the flat LabConfig.
/// Member types and reflected names match LabConfig; see the runtime README for ownership.
struct LabEmbodimentSection {
  decltype(LabConfig::slots) slots{};
  decltype(LabConfig::robots) robots{};
  decltype(LabConfig::heldBots) heldBots{};
  decltype(LabConfig::sensorConfig) sensorConfig{};
  decltype(LabConfig::sceneOverrides) sceneOverrides{};

  MOCHI_STRUCT_BEGIN(superdex::lab::LabEmbodimentSection)
  MOCHI_FIELD(slots)
  MOCHI_FIELD(robots);
  MOCHI_FIELD(heldBots) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(sensorConfig) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(sceneOverrides) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct LabControlSection {
  decltype(LabConfig::controlHz) controlHz{};
  decltype(LabConfig::actions) actions{};
  decltype(LabConfig::clipActions) clipActions{};
  decltype(LabConfig::actionHoldProbability) actionHoldProbability{};
  decltype(LabConfig::legacyParity) legacyParity{};
  decltype(LabConfig::actionFilters) actionFilters{};
  decltype(LabConfig::sharedIk) sharedIk{};
  decltype(LabConfig::faultPolicy) faultPolicy{};
  decltype(LabConfig::actionInterface) actionInterface{};

  MOCHI_STRUCT_BEGIN(superdex::lab::LabControlSection)
  MOCHI_FIELD(controlHz) MOCHI_ATTRIBUTE(Units("1/s"));
  MOCHI_FIELD(actions)
  MOCHI_FIELD(clipActions);
  MOCHI_FIELD(actionHoldProbability);
  MOCHI_FIELD(legacyParity);
  MOCHI_FIELD(actionFilters);
  MOCHI_FIELD(sharedIk);
  MOCHI_FIELD(faultPolicy);
  MOCHI_FIELD(actionInterface) MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct LabIntegrationSection {
  decltype(LabConfig::physicsHz) physicsHz{};
  decltype(LabConfig::integrationMethod) integrationMethod{};
  decltype(LabConfig::newtonRelStepTol) newtonRelStepTol{};
  decltype(LabConfig::newtonMaxIter) newtonMaxIter{};
  decltype(LabConfig::lineSearchType) lineSearchType{};
  decltype(LabConfig::lineSearchMaxIter) lineSearchMaxIter{};
  decltype(LabConfig::contactPairs) contactPairs{};
  decltype(LabConfig::elastoPlasticFriction) elastoPlasticFriction{};
  decltype(LabConfig::basePhysicsProfile) basePhysicsProfile{names::kSuperDex202612};
  decltype(LabConfig::penaltySmoothingHalfDistance) penaltySmoothingHalfDistance{};
  decltype(LabConfig::penaltyThresholdDefault) penaltyThresholdDefault{};
  decltype(LabConfig::physicsProfile) physicsProfile{};
  decltype(LabConfig::implicitNormalForceForDissipation) implicitNormalForceForDissipation{};
  decltype(LabConfig::fittedContactFrictionHessian) fittedContactFrictionHessian{};
  decltype(LabConfig::contactDamping) contactDamping{};
  decltype(LabConfig::deskLoad) deskLoad{};

  MOCHI_STRUCT_BEGIN(superdex::lab::LabIntegrationSection)
  MOCHI_FIELD(physicsHz) MOCHI_ATTRIBUTE(Units("1/s"));
  MOCHI_FIELD(integrationMethod);
  MOCHI_FIELD(newtonRelStepTol);
  MOCHI_FIELD(newtonMaxIter);
  MOCHI_FIELD(lineSearchType);
  MOCHI_FIELD(lineSearchMaxIter);
  MOCHI_FIELD(contactPairs) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(elastoPlasticFriction) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(basePhysicsProfile);
  MOCHI_FIELD(penaltySmoothingHalfDistance) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(penaltyThresholdDefault) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(physicsProfile) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(implicitNormalForceForDissipation) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(fittedContactFrictionHessian) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(contactDamping) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(deskLoad);
  MOCHI_STRUCT_END()
};

struct LabResetSection {
  decltype(LabConfig::episodeS) episodeS{};
  decltype(LabConfig::maxSteps) maxSteps{};
  decltype(LabConfig::randomInitialStep) randomInitialStep{};
  decltype(LabConfig::settleSteps) settleSteps{};
  decltype(LabConfig::resetSettleSteps) resetSettleSteps{};
  decltype(LabConfig::dr) dr{};
  decltype(LabConfig::dropStartupDr) dropStartupDr{};
  decltype(LabConfig::resetValidity) resetValidity{};
  decltype(LabConfig::resetDepenetration) resetDepenetration{};
  decltype(LabConfig::station) station{};
  decltype(LabConfig::basePose) basePose{};
  decltype(LabConfig::poseClasses) poseClasses{};
  decltype(LabConfig::seed) seed{};
  decltype(LabConfig::taskSpawnablePrefabs) taskSpawnablePrefabs{};
  decltype(LabConfig::objects) objects{};

  MOCHI_STRUCT_BEGIN(superdex::lab::LabResetSection)
  MOCHI_FIELD(episodeS) MOCHI_ATTRIBUTE(Units("s"));
  MOCHI_FIELD(maxSteps);
  MOCHI_FIELD(randomInitialStep);
  MOCHI_FIELD(settleSteps)
  MOCHI_FIELD(resetSettleSteps);
  MOCHI_FIELD(dr) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_FIELD(dropStartupDr);
  MOCHI_FIELD(resetValidity);
  MOCHI_FIELD(resetDepenetration);
  MOCHI_FIELD(station) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(basePose) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(poseClasses);
  MOCHI_FIELD(seed);
  MOCHI_FIELD(taskSpawnablePrefabs)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(objects) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct LabOutputsSection {
  decltype(LabConfig::observation) observation{};
  decltype(LabConfig::critic) critic{};
  decltype(LabConfig::measurements) measurements{};
  decltype(LabConfig::jointGroups) jointGroups{};
  decltype(LabConfig::images) images{};
  decltype(LabConfig::record) record{};
  decltype(LabConfig::events) events{};
  decltype(LabConfig::commands) commands{};
  decltype(LabConfig::terminations) terminations{};
  decltype(LabConfig::criteria) criteria{};
  decltype(LabConfig::taskCriteriaAt) taskCriteriaAt{};
  decltype(LabConfig::stateBounds) stateBounds{};
  decltype(LabConfig::appliedDefaults) appliedDefaults{};
  decltype(LabConfig::senseTiming) senseTiming{};
  decltype(LabConfig::globals) globals{};
  decltype(LabConfig::rewards) rewards{};
  decltype(LabConfig::metrics) metrics{};
  decltype(LabConfig::curricula) curricula{};
  decltype(LabConfig::successMetric) successMetric{};
  decltype(LabConfig::objectFrames) objectFrames{};
  decltype(LabConfig::entities) entities{};

  MOCHI_STRUCT_BEGIN(superdex::lab::LabOutputsSection)
  MOCHI_FIELD_NAME(observation, "observations")
  MOCHI_FIELD(critic);
  MOCHI_FIELD(measurements);
  MOCHI_FIELD(jointGroups);
  MOCHI_FIELD(images) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD_NAME(record, "records");
  MOCHI_FIELD(events);
  MOCHI_FIELD(commands);
  MOCHI_FIELD(terminations);
  MOCHI_FIELD(criteria) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(taskCriteriaAt);
  MOCHI_FIELD(stateBounds) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(appliedDefaults) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(senseTiming) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(globals);
  MOCHI_FIELD(rewards);
  MOCHI_FIELD(metrics);
  MOCHI_FIELD(curricula);
  MOCHI_FIELD(successMetric) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(objectFrames);
  MOCHI_FIELD(entities);
  MOCHI_STRUCT_END()
};

/// Flattens a single authoring or legacy flat lab JSON object, without defaults, base merging,
/// path resolution or variant application. Returns empty and sets error on invalid input.
[[nodiscard]] std::string FlattenLabJson(std::string const& text, std::string& error);

} // namespace superdex::lab
