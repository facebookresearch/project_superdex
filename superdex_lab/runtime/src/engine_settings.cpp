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

#include <superdex_lab/engine_settings.h>

#include "dr/apply.h"

#include <superdex_lab/names.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/scene/bot_scene.h>

#include <mochi_physics/mochi_physics.h>

#include <picojson/picojson.h>
#include <simple_reflection/simple_reflection.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

using namespace mochi;

constexpr char const* kFromLab = "lab";
constexpr char const* kFromLabDefault = "lab default";
constexpr char const* kFromAsset = "asset";
constexpr char const* kFromMochi = "Mochi default";
constexpr char const* kElastoPlasticField = "preferElastoPlasticFriction";
constexpr char const* kDampingField = "normalViscousDampingCoefficient";

/* `value` as JSON text: the shortest %.*g that reads back to it; "inf", "-inf" and "nan" as
   strings, which JSON numbers cannot be. */
std::string Number(double value, int digits) {
  if (std::isnan(value)) {
    return "\"nan\"";
  }
  if (std::isinf(value)) {
    return value > 0 ? "\"inf\"" : "\"-inf\"";
  }
  char text[40];
  for (int precision = 1; precision <= digits; ++precision) {
    std::snprintf(text, sizeof(text), "%.*g", precision, value);
    if ((digits <= 9 ? static_cast<double>(std::strtof(text, nullptr))
                     : std::strtod(text, nullptr)) == value) {
      break;
    }
  }
  return text;
}

/* The leaves of `object`, a value of reflected type `type`, as (`prefix` + dotted path, one-line
   JSON text): struct fields are descended into, every field written, defaults included. */
void Leaves(
    SReflect::TypeInfo const& type,
    void const* object,
    std::string const& prefix,
    std::map<std::string, std::string>& out) {
  if (type._coreType == SReflect::CoreType::CT_struct) {
    for (SReflect::FieldTypeInfo const* field :
         static_cast<SReflect::StructTypeInfo const&>(type)._fields) {
      if (field->HasAttribute<SReflect::Attribute_DoNotSerialize>()) {
        continue;
      }
      field->VisitValue(object, [&](void const* value) {
        Leaves(*field->_innerTypeInfo, value, prefix + field->_name + ".", out);
      });
    }
    return;
  }
  std::string const key = prefix.substr(0, prefix.size() - 1);
  if (type._coreType == SReflect::CoreType::CT_float) {
    out[key] = Number(*static_cast<float const*>(object), 9);
  } else if (type._coreType == SReflect::CoreType::CT_double) {
    out[key] = Number(*static_cast<double const*>(object), 17);
  } else {
    picojson::value json;
    type.Serialize(object, json);
    out[key] = json.serialize();
  }
}

/* Appends the leaves of `object` (reflected type T) under `prefix` to `out`: each from the lab
   where `labSource` names it, else Mochi's default where it equals T's default, else the asset's;
   settable as `settable` gives it. */
template <typename T>
void AddFields(
    T const& object,
    std::string const& prefix,
    std::function<std::string(std::string const& field)> const& labSource,
    std::function<std::string(std::string const& field)> const& settable,
    std::vector<EngineSetting>& out) {
  T const defaults{};
  SReflect::TypeInfo const& type = SReflect::GetTypeInfo<T>();
  std::map<std::string, std::string> nominal;
  std::map<std::string, std::string> actual;
  Leaves(type, &defaults, prefix, nominal);
  Leaves(type, &object, prefix, actual);
  for (auto& [key, value] : actual) {
    std::string const field = key.substr(prefix.size());
    std::string source = labSource(field);
    if (source.empty()) {
      auto const found = nominal.find(key);
      source = found != nominal.end() && found->second == value ? kFromMochi : kFromAsset;
    }
    out.push_back(
        {.key = key, .value = value, .source = std::move(source), .settable = settable(field)});
  }
}

std::string RealText(real value) {
  return Number(value, sizeof(real) == sizeof(float) ? 9 : 17);
}

std::string Quoted(std::string const& text) {
  return picojson::value{text}.serialize();
}

/* A lab field's source: "lab" when it differs from LabConfig's default, else "lab default". */
template <typename T>
char const* LabSource(T const& value, T const& defaultValue) {
  return value == defaultValue ? kFromLabDefault : kFromLab;
}

} // namespace

LabConfig NominalConfig(LabConfig config) {
  config.dropStartupDr = true;
  config.drValues = nullptr;
  return config;
}

std::vector<EngineSetting> EngineSettings(TaskEnv& env, LabConfig const& config) {
  LabConfig const labDefaults;
  Scene& scene = env.PhysicsScene();
  std::vector<EngineSetting> out;
  PhysicsProfileSettings const physics = ResolvePhysicsProfile(config);
  std::string const fromProfile = "physicsProfile " + config.physicsProfile;
  // A physics setting's source: the lab's key, else its profile's value, else `otherwise`.
  auto const physicsSource = [&](bool labSets, bool resolved, std::string otherwise) {
    if (labSets) {
      return std::string{kFromLab};
    }
    return resolved ? fromProfile : otherwise;
  };

  auto const baseSource = [&](bool overridden) {
    return overridden ? std::string{kFromLab} : "basePhysicsProfile " + config.basePhysicsProfile;
  };
  out.push_back(
      {.key = "superdex.basePhysicsProfile",
       .value = Quoted(config.basePhysicsProfile),
       .source = LabSource(config.basePhysicsProfile, labDefaults.basePhysicsProfile),
       .settable = "basePhysicsProfile"});
  out.push_back(
      {.key = "superdex.penaltySmoothingHalfDistance",
       .value = RealText(physics.contact.penaltySmoothingHalfDistance),
       .source = baseSource(config.penaltySmoothingHalfDistance.has_value()),
       .settable = "penaltySmoothingHalfDistance"});
  out.push_back(
      {.key = "superdex.penaltyThresholdDefault",
       .value = RealText(physics.contact.penaltyThresholdDefault),
       .source = baseSource(config.penaltyThresholdDefault.has_value()),
       .settable = "penaltyThresholdDefault"});
  out.push_back(
      {.key = "superdex.physicsProfile",
       .value = Quoted(config.physicsProfile),
       .source = LabSource(config.physicsProfile, labDefaults.physicsProfile),
       .settable = "physicsProfile"});
  SolverParams const solver = scene.GetSolverParams();
  bool const backwardEuler = solver.integrationMethod == IntegrationMethod::BackwardEuler;
  out.push_back(
      {.key = "mochi.scene.solver.integrationMethod",
       .value = Quoted(std::string{backwardEuler ? names::kBackwardEuler : names::kBdf2}),
       .source = physicsSource(
           !config.integrationMethod.empty(), !physics.integrationMethod.empty(), kFromLabDefault),
       .settable = "integrationMethod"});
  ExperimentalEvalParams const evalDefaults;
  out.push_back(
      {.key = "mochi.scene.solver.experimentalEval.implicitNormalForceForDissipation",
       .value = solver.experimentalEval.implicitNormalForceForDissipation ? "true" : "false",
       .source = physicsSource(
           config.implicitNormalForceForDissipation.has_value(),
           physics.implicitNormalForceForDissipation.has_value(),
           solver.experimentalEval.implicitNormalForceForDissipation ==
                   evalDefaults.implicitNormalForceForDissipation
               ? kFromMochi
               : kFromAsset),
       .settable = "implicitNormalForceForDissipation"});
  out.push_back(
      {.key = "mochi.scene.solver.experimentalEval.fittedSaturationHessian.contactFriction",
       .value = solver.experimentalEval.fittedSaturationHessian.contactFriction ? "true" : "false",
       .source = physicsSource(
           config.fittedContactFrictionHessian.has_value(),
           physics.fittedContactFrictionHessian.has_value(),
           solver.experimentalEval.fittedSaturationHessian.contactFriction ==
                   evalDefaults.fittedSaturationHessian.contactFriction
               ? kFromMochi
               : kFromAsset),
       .settable = "fittedContactFrictionHessian"});
  std::map<std::string, std::pair<bool, std::string>> const newtonFields{
      {"relStepTol", {config.newtonRelStepTol.has_value(), "newtonRelStepTol"}},
      {"maxIter", {config.newtonMaxIter.has_value(), "newtonMaxIter"}},
      {"lineSearchType", {config.lineSearchType.has_value(), "lineSearchType"}},
      {"lineSearchMaxIter", {config.lineSearchMaxIter.has_value(), "lineSearchMaxIter"}}};
  AddFields(
      solver.nonLinearSolver,
      "mochi.scene.solver.nonLinearSolver.",
      [&](std::string const& field) -> std::string {
        auto const found = newtonFields.find(field);
        if (found != newtonFields.end() && found->second.first) {
          return kFromLab;
        }
        if (field == "relStepTol" && physics.newtonRelStepTol) {
          return std::string{fromProfile};
        }
        if (field == "relStepTol" && solver.nonLinearSolver.relStepTol == physics.baseRelStepTol) {
          return baseSource(false);
        }
        return {};
      },
      [&](std::string const& field) -> std::string {
        auto const found = newtonFields.find(field);
        return found != newtonFields.end() ? found->second.second : "";
      },
      out);
  AddFields(
      solver.linearSolver,
      "mochi.scene.solver.linearSolver.",
      [](std::string const&) { return std::string{}; },
      [](std::string const&) { return std::string{}; },
      out);
  Real3 const gravity = scene.GetGravity();
  out.push_back(
      {.key = "mochi.scene.gravity",
       .value = "[" + RealText(gravity[0]) + ", " + RealText(gravity[1]) + ", " +
           RealText(gravity[2]) + "]",
       .source = kFromAsset,
       .settable = "randomize_field scene.gravity"});

  // The first actor of each name: keys are by name.
  std::vector<Actor const*> actors;
  std::set<std::string> named;
  scene.ForEachActor([&](Actor const* actor) {
    if (named.insert(std::string{actor->GetName()}).second) {
      actors.push_back(actor);
    }
  });
  for (Actor const* actor : actors) {
    std::string const name{actor->GetName()};
    std::string const prefix = "mochi.actor." + name + ".";
    Error status;
    ContactParams const contact = actor->GetContactParams(status);
    if (status.IsOK()) {
      auto const sources = env.ContactSmoothingSources(*actor);
      AddFields(
          contact,
          prefix + "contact.",
          [&](std::string const& field) {
            if (field == "penaltySmoothingHalfDistance" || field == "penaltyThresholdDefault") {
              auto const source =
                  field == "penaltySmoothingHalfDistance" ? sources.width : sources.threshold;
              if (source == TaskEnv::ContactSource::Randomized) {
                return std::string{"domain randomization"};
              }
              if (source == TaskEnv::ContactSource::LabDefault) {
                return baseSource(
                    field == "penaltySmoothingHalfDistance"
                        ? config.penaltySmoothingHalfDistance.has_value()
                        : config.penaltyThresholdDefault.has_value());
              }
            }
            if (field == kElastoPlasticField && config.elastoPlasticFriction) {
              return std::string{kFromLab};
            }
            if (field == kDampingField && env.DampedActors().contains(name)) {
              return physicsSource(config.contactDamping.has_value(), true, {});
            }
            return std::string{};
          },
          [](std::string const& field) {
            return field == kElastoPlasticField ? std::string{"elastoPlasticFriction"}
                                                : "randomize_field contact." + field;
          },
          out);
    }
    Error massStatus;
    real const mass = actor->GetMass(massStatus);
    if (massStatus.IsOK()) {
      out.push_back(
          {.key = prefix + "mass",
           .value = RealText(mass),
           .source = kFromAsset,
           .settable = "randomize_field body.mass"});
    }
  }
  // The lab's overrides of each pair (LabConfig::contactPairs), by its actors in address order.
  using Pair = std::pair<Actor const*, Actor const*>;
  auto const ordered = [](Actor const* a, Actor const* b) {
    return std::less<>{}(a, b) ? Pair{a, b} : Pair{b, a};
  };
  std::map<Pair, std::vector<ContactPairParamsOverride const*>> labPairs;
  for (ContactPairSpec const& spec : config.contactPairs) {
    Error status;
    for (auto const& [a, b] : dr::ResolvePairs(spec.pair, env.Bots(), status)) {
      labPairs[ordered(a, b)].push_back(&spec.params);
    }
  }
  for (std::size_t a = 0; a < actors.size(); ++a) {
    for (std::size_t b = a + 1; b < actors.size(); ++b) {
      Error status;
      if (!scene.HasContactPairParamsOverride(
              actors[a]->GetHandle(), actors[b]->GetHandle(), status) ||
          !status.IsOK()) {
        continue;
      }
      ContactPairParamsOverride const pair = scene.GetContactPairParamsOverride(
          actors[a]->GetHandle(), actors[b]->GetHandle(), status);
      if (!status.IsOK()) {
        continue;
      }
      std::string const prefix = "mochi.pair." + std::string{actors[a]->GetName()} + "|" +
          std::string{actors[b]->GetName()} + ".contact.";
      std::vector<ContactPairParamsOverride const*> const& lab =
          labPairs[ordered(actors[a], actors[b])];
      auto const add = [&](char const* field,
                           std::optional<std::string> const& value,
                           auto ContactPairParamsOverride::* member) {
        bool const fromLab = std::any_of(lab.begin(), lab.end(), [&](auto const* params) {
          return (params->*member).has_value();
        });
        if (value) {
          out.push_back(
              {.key = prefix + field,
               .value = *value,
               .source = fromLab ? kFromLab : kFromAsset,
               .settable = fromLab ? std::string{"contactPairs"}
                                   : std::string{"randomize_field pair_contact."} + field});
        }
      };
      auto const realText = [](std::optional<real> const& v) {
        return v ? std::optional<std::string>{RealText(*v)} : std::nullopt;
      };
      using P = ContactPairParamsOverride;
      add("penaltyCoefficient", realText(pair.penaltyCoefficient), &P::penaltyCoefficient);
      add("preferElastoPlasticFriction",
          pair.preferElastoPlasticFriction
              ? std::optional<std::string>{*pair.preferElastoPlasticFriction ? "true" : "false"}
              : std::nullopt,
          &P::preferElastoPlasticFriction);
      add("frictionFalloffVel", realText(pair.frictionFalloffVel), &P::frictionFalloffVel);
      add("preslidingDisplacement",
          realText(pair.preslidingDisplacement),
          &P::preslidingDisplacement);
      add("viscousFrictionCoefficient",
          realText(pair.viscousFrictionCoefficient),
          &P::viscousFrictionCoefficient);
      add("coulombFrictionCoefficient",
          realText(pair.coulombFrictionCoefficient),
          &P::coulombFrictionCoefficient);
      add("normalViscousDampingCoefficient",
          realText(pair.normalViscousDampingCoefficient),
          &P::normalViscousDampingCoefficient);
    }
  }

  int const physicsHz = env.Spec().physicsHz;
  auto const control =
      [&out](std::string key, std::string value, char const* source, std::string settable) {
        out.push_back(
            {.key = "superdex.control." + std::move(key),
             .value = std::move(value),
             .source = source,
             .settable = std::move(settable)});
      };
  control(
      "physicsHz",
      std::to_string(physicsHz),
      config.physicsHz > 0 ? kFromLab : kFromAsset,
      "physicsHz");
  control(
      "controlHz",
      std::to_string(config.controlHz),
      LabSource(config.controlHz, labDefaults.controlHz),
      "controlHz");
  control("substeps", std::to_string(physicsHz / config.controlHz), kFromLab, "");
  control("physicsDt", Number(1.0 / physicsHz, 17), kFromLab, "");
  int const maxSteps = env.Spec().maxSteps;
  char const* const lengthSource =
      config.maxSteps > 0 || config.episodeS > 0.0 ? kFromLab : kFromAsset;
  control("maxSteps", std::to_string(maxSteps), lengthSource, "maxSteps");
  control(
      "episodeS",
      Number(static_cast<double>(maxSteps) / config.controlHz, 17),
      lengthSource,
      "episodeS");
  control(
      "settleSteps",
      std::to_string(config.settleSteps),
      LabSource(config.settleSteps, labDefaults.settleSteps),
      "settleSteps");
  control(
      "resetSettleSteps",
      std::to_string(config.resetSettleSteps),
      LabSource(config.resetSettleSteps, labDefaults.resetSettleSteps),
      "resetSettleSteps");
  control(
      "taskCriteriaAt",
      Quoted(std::string{TaskCriteriaAt(config)}),
      LabSource(config.taskCriteriaAt, labDefaults.taskCriteriaAt),
      "taskCriteriaAt");
  for (EngineSetting& arm : ArmEffortSettings(env)) {
    out.push_back(std::move(arm));
  }
  for (EngineSetting& controller : BuiltControllerSettings(env)) {
    out.push_back(std::move(controller));
  }
  for (TaskEnv::InertKey const& inert : env.InertKeys()) {
    out.push_back(
        {.key = "superdex." + inert.key,
         .value = Quoted("inactive"),
         .source = "lab, without effect: " + inert.reason,
         .settable = inert.key});
  }

  std::sort(out.begin(), out.end(), [](EngineSetting const& a, EngineSetting const& b) {
    return a.key < b.key;
  });
  return out;
}

std::vector<EngineSetting> ArmEffortSettings(TaskEnv const& env) {
  std::vector<EngineSetting> out;
  for (TaskEnv::ArmEffortScale const& arm : env.ArmEffortScales()) {
    std::string const field = "slots." + arm.slot + ".armEffortLimitScale";
    out.push_back(
        {.key = "superdex." + field,
         .value = Number(arm.scale, 17),
         .source = arm.source,
         .settable = arm.settable ? field : std::string{}});
    if (!arm.servoEffortLimits.empty()) {
      std::string limits = "[";
      for (std::size_t i = 0; i < arm.servoEffortLimits.size(); ++i) {
        double const limit = arm.servoEffortLimits[i];
        limits +=
            (i == 0 ? "" : ", ") + (limit < 0 ? std::string{"\"unbounded\""} : Number(limit, 9));
      }
      out.push_back(
          {.key = "superdex.slots." + arm.slot + ".armServoEffortLimit",
           .value = limits + "]",
           .source = "the arm's actuators, which clip each joint's effort here (the scale reaches "
                     "only the joint_qp effort rows)"});
    }
  }
  std::sort(out.begin(), out.end(), [](EngineSetting const& a, EngineSetting const& b) {
    return a.key < b.key;
  });
  return out;
}

std::vector<EngineSetting> BuiltControllerSettings(TaskEnv const& env) {
  std::vector<EngineSetting> out;
  for (TaskEnv::BuiltController const& controller : env.BuiltControllers()) {
    picojson::object value;
    value["type"] = picojson::value{controller.type};
    if (!controller.joints.empty()) {
      picojson::array joints;
      picojson::array stiffness;
      picojson::array damping;
      picojson::array effortLimit;
      for (std::size_t j = 0; j < controller.joints.size(); ++j) {
        joints.emplace_back(controller.joints[j]);
        stiffness.emplace_back(controller.stiffness[j]);
        damping.emplace_back(controller.damping[j]);
        effortLimit.push_back(
            controller.effortLimit[j] < 0.0 ? picojson::value{}
                                            : picojson::value{controller.effortLimit[j]});
      }
      value["joints"] = picojson::value{joints};
      value["stiffness"] = picojson::value{stiffness};
      value["damping"] = picojson::value{damping};
      value["effortLimit"] = picojson::value{effortLimit};
    }
    if (!controller.params.empty()) {
      picojson::value params;
      std::string parseError;
      picojson::parse(params, controller.params.begin(), controller.params.end(), &parseError);
      value["actuators"] = parseError.empty() ? params : picojson::value{controller.params};
    }
    std::string const field = "slots." + controller.slot + ".controllers." + controller.name;
    out.push_back(
        {.key = "superdex." + field,
         .value = picojson::value{value}.serialize(),
         .source = controller.source,
         .settable = controller.source == "scene" ? std::string{} : field});
  }
  std::sort(out.begin(), out.end(), [](EngineSetting const& a, EngineSetting const& b) {
    return a.key < b.key;
  });
  return out;
}

std::string EngineSettingsText(std::vector<EngineSetting> const& settings) {
  std::string text = "{";
  for (EngineSetting const& setting : settings) {
    text += (text.size() == 1 ? "\n  " : ",\n  ") + Quoted(setting.key) + ": {\"settable\": " +
        (setting.settable.empty() ? std::string{"null"} : Quoted(setting.settable)) +
        ", \"source\": " + Quoted(setting.source) + ", \"value\": " + setting.value + "}";
  }
  return text + "\n}\n";
}

} // namespace superdex::lab
