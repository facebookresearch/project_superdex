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

// TaskEnv::Impl: terms, terminations and success criteria.
#include "task_env_impl.h"

namespace superdex::lab {

using robotics::BoundsComparator;
using robotics::CriteriaCombinator;
using robotics::CriteriaGroup;
using robotics::Group;
using robotics::IsAuthored;
using robotics::LeafCriterion;
using robotics::RelativeBounds;
using robotics::RingAround;
using robotics::SphericalProximity;
using robotics::TerminationCriteria;
using robotics::TerminationCriterion;

namespace {

/* The task-object references a leaf criterion makes. */
std::vector<std::string> LeafReferences(LeafCriterion const& criterion) {
  return std::visit(
      [](auto const& c) -> std::vector<std::string> {
        using T = std::decay_t<decltype(c)>;
        if constexpr (std::is_same_v<T, RelativeBounds>) {
          return {std::string{View(c.targetTaskObject)}, std::string{View(c.taskObject)}};
        } else if constexpr (std::is_same_v<T, RingAround>) {
          std::vector<std::string> out{std::string{View(c.ringTaskObject)}};
          for (DynamicString const& member : c.memberTaskObjects) {
            out.emplace_back(View(member));
          }
          if (c.minMemberHeightM > 0.0_r) {
            out.emplace_back(View(c.heightReferenceTaskObject));
          }
          return out;
        } else {
          return {std::string{View(c.taskObjectA)}, std::string{View(c.taskObjectB)}};
        }
      },
      criterion);
}

/* The task-object references a criterion makes (a group's: its leaves'). */
std::vector<std::string> References(TerminationCriterion const& criterion) {
  return std::visit(
      [](auto const& c) -> std::vector<std::string> {
        if constexpr (std::is_same_v<std::decay_t<decltype(c)>, Group>) {
          std::vector<std::string> out;
          for (LeafCriterion const& leaf : c.criteria) {
            std::ranges::move(LeafReferences(leaf), std::back_inserter(out));
          }
          return out;
        } else {
          return LeafReferences(c);
        }
      },
      criterion);
}

std::string Range(char axis, Real2 const& range) {
  std::array<char, 64> text{};
  std::snprintf(text.data(), text.size(), " %c [%g, %g]", axis, range[0], range[1]);
  return text.data();
}

std::string DescribeLeaf(LeafCriterion const& criterion) {
  return std::visit(
      [](auto const& c) -> std::string {
        using T = std::decay_t<decltype(c)>;
        if constexpr (std::is_same_v<T, RelativeBounds>) {
          return std::string{c.taskObject.c_str()} +
              (c.comparator == BoundsComparator::Inside ? " inside" : " outside") +
              Range('x', c.xRangeM) + Range('y', c.yRangeM) + Range('z', c.zRangeM) +
              (c.useTargetBounds ? " of the bounds of " : " of ") + c.targetTaskObject.c_str();
        } else if constexpr (std::is_same_v<T, SphericalProximity>) {
          return std::string{"distance from "} + c.taskObjectA.c_str() + " to " +
              c.taskObjectB.c_str();
        } else if constexpr (std::is_same_v<T, RingAround>) {
          std::string out = std::string{c.ringTaskObject.c_str()} +
              (c.comparator == BoundsComparator::Inside ? " around all of" : " around none of");
          for (DynamicString const& member : c.memberTaskObjects) {
            out += std::string{" "} + member.c_str();
          }
          return out;
        } else {
          return std::string{"alignment of "} + c.taskObjectA.c_str() + " with " +
              c.taskObjectB.c_str();
        }
      },
      criterion);
}

std::string Describe(TerminationCriterion const& criterion) {
  return std::visit(
      [](auto const& c) -> std::string {
        if constexpr (std::is_same_v<std::decay_t<decltype(c)>, Group>) {
          std::string out = c.combinator == CriteriaCombinator::Any ? "any of (" : "all of (";
          for (size_t i = 0; i < c.criteria.size(); ++i) {
            out += (i == 0 ? "" : "; ") + DescribeLeaf(c.criteria[i]);
          }
          return out + ")";
        } else {
          return DescribeLeaf(c);
        }
      },
      criterion);
}

} // namespace

bool TaskEnv::Impl::CheckGlobalsRead(std::string& error) const {
  for (std::size_t g = 0; g < globalNames.size(); ++g) {
    if (!globalsRead[g]) {
      return Refuse(
          error,
          "the lab declares global '" + globalNames[g] + "', which nothing reads as \"" +
              std::string{kGlobalPrefix} + globalNames[g] + "\"");
    }
  }
  return true;
}

bool TaskEnv::Impl::CheckCriteria(std::string& error) const {
  TerminationCriteria const& criteria = task.terminationCriteria;
  std::vector<CriteriaGroup const*> groups{&criteria.success, &criteria.failure};
  for (auto const& [key, group] : criteria.interimCriteria) {
    groups.push_back(&group);
  }
  for (CriteriaGroup const* group : groups) {
    for (TerminationCriterion const& criterion : group->criteria) {
      for (std::string const& ref : References(criterion)) {
        if (!botScene->ResolveTaskObjectPose(ref)) {
          return Refuse(
              error, "a termination criterion names '" + ref + "', which is not in the scene");
        }
      }
    }
  }
  return true;
}

void TaskEnv::Impl::EndNonFinite(std::string_view cause, std::string what) {
  result.outcome = TaskOutcome::NonFinite;
  result.failure = cause;
  result.nonFinite = std::move(what);
}

void TaskEnv::Impl::ObjectPositions(std::vector<Real3>& positions) const {
  positions.resize(objects.size());
  for (std::size_t i = 0; i < objects.size(); ++i) {
    positions[i] = WorldFromObject(objects[i]).GetTranslation();
  }
}

bool TaskEnv::Impl::WithinStateBounds() {
  StateBounds const& bounds = config.stateBounds;
  if (bounds.maxSpeed > 0.0 &&
      !SpeedsWithin({stateSnapshot.data(), stateSnapshot.size()}, bounds.maxSpeed)) {
    return false;
  }
  if (bounds.maxDisplacement <= 0.0) {
    return true;
  }
  ObjectPositions(objectPositions);
  return PositionsWithin(
      {objectPositions.data(), objectPositions.size()},
      {objectStarts.data(), objectStarts.size()},
      bounds.maxDisplacement);
}

void TaskEnv::Impl::Conclude(Error& error) {
  if (!senseLive) {
    components->Sense(error);
    MOCHI_ERROR_RETURN(error);
  }
  Judge();
  terms->Evaluate(result.steps, result.outcome);
  SnapshotRecord();
  AdvanceDR(error);
  MOCHI_ERROR_RETURN(error);
  components->Advance(error);
  MOCHI_ERROR_RETURN(error);
  components->Update(physicsDt * substeps, error);
  MOCHI_ERROR_RETURN(error);
  SampleObservations(error);
}

std::string TaskEnv::Impl::FailureReason() const {
  TaskObjectPoseLookup const lookup = PoseLookup();
  for (TerminationCriterion const& criterion : task.terminationCriteria.failure.criteria) {
    if (EvaluateTerminationCriterion(criterion, lookup)) {
      return Describe(criterion);
    }
  }
  return "failure criteria met";
}

void TaskEnv::Impl::StartCriteria() {
  if (!criteriaAtDecisions) {
    botScene->StartTermination(task);
    return;
  }
  TerminationCriteria const& criteria = task.terminationCriteria;
  decisionOutcome = {};
  decisionCriteria.reset();
  if (IsAuthored(criteria)) {
    decisionCriteria.emplace(criteria);
    decisionOutcome = decisionCriteria->GetOutcome();
  }
}

void TaskEnv::Impl::RestartCriteriaProgress() {
  botScene->RestartTerminationProgress();
  if (decisionCriteria) {
    decisionCriteria->Reset();
  }
}

void TaskEnv::Impl::EvaluateCriteriaAtDecision() {
  if (!decisionCriteria || decisionOutcome.success || decisionOutcome.failure) {
    return;
  }
  decisionOutcome =
      decisionCriteria->Update(PoseLookup(), static_cast<real>(result.advancedSeconds));
}

std::string TaskEnv::Impl::NonFiniteState() const {
  std::optional<NonFiniteValue> const bad =
      FirstNonFinite({stateSnapshot.data(), stateSnapshot.size()});
  if (!bad) {
    return "state: unreadable";
  }
  Actor const& actor = *trackedActors[bad->actor];
  std::string text = "state: " + std::string{actor.GetName()} + " ";
  switch (bad->part) {
    case NonFiniteValue::Part::Root:
      return text + "root pose[" + std::to_string(bad->index) + "]";
    case NonFiniteValue::Part::Velocity:
      return text + "velocity[" + std::to_string(bad->index) + "]";
    case NonFiniteValue::Part::JointPosition:
      return text + "joint " + JointOfDof(actor, bad->index) + " position";
    case NonFiniteValue::Part::JointVelocity:
      return text + "joint " + JointOfDof(actor, bad->index) + " velocity";
  }
  return text + "state";
}

void TaskEnv::Impl::Judge() {
  TerminationOutcome const outcome = CriteriaOutcome();
  if (std::string const* const termination = terminations.Held()) {
    result.outcome = TaskOutcome::Failure;
    result.failure = *termination;
  } else if (outcome.failureAuthored && outcome.failure) {
    result.outcome = TaskOutcome::Failure;
    result.failure = FailureReason();
  } else if (std::string const* const success = terminations.HeldSuccess()) {
    result.outcome = TaskOutcome::Success;
    result.failure = *success;
  } else if (outcome.successAuthored && outcome.success) {
    result.outcome = TaskOutcome::Success;
  } else if (std::string const* const timeOut = terminations.HeldTimeOut()) {
    result.outcome = TaskOutcome::TimeLimit;
    result.failure = *timeOut;
  } else if (result.steps >= maxSteps) {
    result.outcome = TaskOutcome::TimeLimit;
  }
}

bool TaskEnv::Impl::BindTerminations(std::string& error) {
  std::vector<TerminationSpec> specs = config.terminations;
  if (config.faultPolicy == names::kFaultEndEpisode) {
    for (RobotUnit const* unit : units) {
      int const arm = unit->controllers->Find(kArmController);
      if (arm < 0 || !unit->controllers->CanFault(arm)) {
        continue;
      }
      std::string const feature =
          unit->prefix + std::string{kArmController} + std::string{kFaultSuffix};
      bool read = false;
      for (TerminationSpec const& t : config.terminations) {
        if (t.feature == feature && (t.timeOut || t.success)) {
          error = "termination " + t.name + " on " + feature + " is a " +
              (t.timeOut ? "time-out" : "success") +
              ", but faultPolicy \"end_episode\" ends a fault as a failure";
          return false;
        }
        if (t.feature == feature && !t.timeOut && !t.success && t.thresholdScaleFeature.empty()) {
          float const threshold = t.thresholds.empty() ? t.threshold : t.thresholds.front();
          bool const fires =
              (t.compare == TerminationCompare::Above && threshold >= 0.0f && threshold < 1.0f) ||
              (t.compare == TerminationCompare::AtLeast && threshold > 0.0f && threshold <= 1.0f);
          if (fires) {
            read = true;
          }
        }
      }
      if (!read) {
        std::string name = feature;
        std::replace(name.begin(), name.end(), '.', '_');
        specs.push_back(
            {.name = name,
             .feature = feature,
             .threshold = 0.5f,
             .autoBound = "faultPolicy=" + std::string{names::kFaultEndEpisode}});
        implicitTerminations.push_back(specs.back());
      }
    }
  }
  return terminations.Bind(
      specs,
      [this](std::string_view name, std::string& failure) {
        return Resolve(name, /*isRecord*/ true, failure);
      },
      error);
}

bool TaskEnv::Impl::BindTerms(LabKinds const& kinds, std::string& error) {
  terms = Terms::Bind(
      config.rewards,
      config.metrics,
      config.curricula,
      kinds,
      [this](std::string_view name, std::string& failure) {
        return Resolve(name, /*isRecord*/ true, failure);
      },
      physicsDt * substeps,
      error);
  return terms != nullptr;
}

} // namespace superdex::lab
