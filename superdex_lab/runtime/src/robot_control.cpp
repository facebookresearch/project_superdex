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

#include "robot_control.h"

#include "robot_setup.h"

#include <superdex_lab/controllers/lab_joint_actuators.h>
#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/controllers/lab_shared_ik_arm.h>
#include <superdex_lab/controllers/target_source.h>

#include <superdex/control/controller_setup.h>
#include <superdex/control/robot_model.h>
#include <superdex_robotics/controllers/controller_osc_v3.h>
#include <superdex_robotics/superdex_robotics.h>

#include <mochi_core/utils/log.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace superdex::lab {

using namespace mochi;
using namespace superdex::robotics;
namespace control = superdex::control;

namespace {

constexpr int kPoseWidth = 7;

/* Sets `error` and returns null, for a binding the robot stops. */
std::unique_ptr<RobotControllers> Refuse(std::string& error, std::string message) {
  error = std::move(message);
  return nullptr;
}

/* The kind the lab drives `controller`'s input as, or empty. */
std::string_view KindOf(ControllerBase const& controller) {
  switch (controller.GetInputKind()) {
    case ControllerInputKind::JointPositions:
      return kJointPositions;
    case ControllerInputKind::Pose:
      return controller.GetInputSize() == kPoseWidth ? kPose : std::string_view{};
    case ControllerInputKind::Custom: {
      auto const* const pd = dynamic_cast<LabJointPd const*>(&controller);
      if (pd != nullptr && pd->IsClosure() && controller.GetInputSize() == 1) {
        return kClosure;
      }
      auto const* const actuators = dynamic_cast<LabJointActuators const*>(&controller);
      bool const reference = (actuators != nullptr && actuators->IsReference()) ||
          dynamic_cast<ControllerOscV3 const*>(&controller) != nullptr;
      return reference ? kJointReference : std::string_view{};
    }
    case ControllerInputKind::None:
    case ControllerInputKind::Count:
      break;
  }
  return {};
}

} // namespace

RobotControllers::~RobotControllers() = default;

std::unique_ptr<RobotControllers> RobotControllers::Bind(
    BotScene& bots,
    RoboticsContext& robotics,
    BotScenePrefab const& prefab,
    std::string const& botName,
    std::string& error) {
  std::unique_ptr<RobotControllers> controllers{new RobotControllers()};
  RobotControllers& c = *controllers;
  Bot* const bot = bots.GetBot(botName);
  auto const* const entry =
      std::find_if(prefab.bots.begin(), prefab.bots.end(), [&](BotEntry const& e) {
        return std::string_view{e.name} == botName;
      });
  if (bot == nullptr || entry == prefab.bots.end()) {
    return Refuse(error, "the scene needs a bot '" + botName + "'");
  }
  c._robot = bot->GetArticulatedActor();
  if (c._robot == nullptr) {
    return Refuse(error, botName + " has no articulated actor");
  }
  int const numDofs = c._robot->GetNumDofs();
  ArticulatedShapeInfo const shape = c._robot->GetArticulatedShapeInfo(ErrorAssert{});
  std::vector<std::string> jointOfDof(numDofs);
  for (std::size_t l = 0; l < shape.parents.size(); ++l) {
    if (shape.parents[l] < 0) {
      c._rootLink = std::string_view{shape.linkNames[l]};
    }
  }
  // Joints, closed-loop ones included, outnumber links.
  for (std::size_t j = 0; j < shape.dofInfo.size(); ++j) {
    ArticulatedDofInfo const& info = shape.dofInfo[j];
    for (int d = info.offset; d < info.offset + info.GetSize(); ++d) {
      jointOfDof[d] = std::string_view{shape.jointNames[j]};
    }
  }
  std::vector<real> initialPose(entry->initialPose.begin(), entry->initialPose.end());
  if (static_cast<int>(initialPose.size()) != numDofs) {
    initialPose.resize(numDofs);
    c._robot->GetArticulatedPose(Span<real>{initialPose.data(), initialPose.size()}, ErrorAssert{});
  }
  std::vector<std::string> owners(numDofs);
  for (ControllerHandle const handle : bot->GetControllerHandles()) {
    ControllerBase* const controller = robotics.GetController(handle);
    if (controller == nullptr) {
      continue;
    }
    Controller bound{
        .name = std::string{controller->GetName()},
        .type = std::string{controller->GetTypeName()},
        .controller = controller};
    bound.kind = KindOf(*controller);
    bound.width = controller->GetInputSize();
    if (bound.kind.empty() || bound.width <= 0) {
      return Refuse(
          error,
          botName + "'s controller " + bound.name + " (" + bound.type +
              ") takes no float input of a kind the lab drives, so the lab cannot drive it");
    }
    Span<int const> const dofs = controller->GetControlledDofs();
    if (dofs.empty()) {
      return Refuse(
          error,
          "the lab cannot tell which joints " + botName + "'s controller " + bound.name + " (" +
              bound.type + ") drives");
    }
    bound.dofs.assign(dofs.begin(), dofs.end());
    if (bound.kind == kJointPositions && std::cmp_not_equal(bound.dofs.size(), bound.width)) {
      return Refuse(
          error,
          "controller " + bound.name + " takes " + std::to_string(bound.width) +
              " joint positions but drives " + std::to_string(bound.dofs.size()) + " DOFs");
    }
    if (bound.kind == kJointReference && std::cmp_not_equal(4 * bound.dofs.size(), bound.width) &&
        std::cmp_not_equal(3 * bound.dofs.size(), bound.width)) {
      return Refuse(
          error,
          "controller " + bound.name + "'s reference input is not 3 or 4 values per driven DOF");
    }
    for (int const d : bound.dofs) {
      if (d < 0 || d >= numDofs) {
        return Refuse(error, "controller " + bound.name + " drives a DOF the robot lacks");
      }
      if (!owners[d].empty()) {
        return Refuse(
            error,
            "controllers " + owners[d] + " and " + bound.name + " both drive joint " +
                jointOfDof[d] + "; a DOF takes at most one controller");
      }
      owners[d] = bound.name;
    }
    if (bound.kind == kJointPositions || bound.kind == kJointReference) {
      for (int const d : bound.dofs) {
        bound.initialInput.push_back(initialPose[d]);
      }
      bound.initialInput.resize(bound.width, 0_r);
    } else if (bound.kind == kClosure) {
      bound.initialInput.assign(bound.width, 0_r);
    }
    c._controllers.push_back(std::move(bound));
  }
  if (c._controllers.empty()) {
    return Refuse(error, botName + " has no controller");
  }
  std::string passive;
  std::string_view last;
  for (int d = 0; d < numDofs; ++d) {
    if (owners[d].empty() && jointOfDof[d] != last) {
      passive += (passive.empty() ? "" : ", ") + jointOfDof[d];
      last = jointOfDof[d];
    }
  }
  if (!passive.empty()) {
    MOCHI_LOG_ONCE("RobotControllers: %s's passive joints: %s", botName.c_str(), passive.c_str());
  }
  for (Controller const& bound : c._controllers) {
    c._jointPds.push_back(dynamic_cast<LabJointPd const*>(bound.controller));
    c._jointActuators.push_back(dynamic_cast<LabJointActuators const*>(bound.controller));
    c._v3s.push_back(dynamic_cast<ControllerOscV3*>(bound.controller));
    c._sharedModels.push_back(nullptr);
    c._sharedArms.push_back(dynamic_cast<LabSharedIkArm const*>(bound.controller));
  }
  c.ReadEffortLimits(numDofs);
  c._dofIndices.resize(numDofs);
  std::iota(c._dofIndices.begin(), c._dofIndices.end(), 0);
  c._controlTypes.assign(numDofs, experimental::ControlType::Force);
  c._forces.assign(numDofs, 0_r);
  c._zeros.assign(numDofs, 0_r);
  c._outputs.assign(c._controllers.size(), c._zeros);
  c._clips.assign(c._controllers.size(), {});
  c._failed.assign(c._controllers.size(), false);
  c._faultStatus.assign(c._controllers.size(), {0, 0});
  c._efforts.assign(c._controllers.size(), Span<real const>{c._zeros.data(), c._zeros.size()});
  c._pose.resize(kPoseWidth);
  c._jointOfDof = std::move(jointOfDof);
  return controllers;
}

RobotControllers::Gains RobotControllers::GainsOf(int c) const {
  Gains gains;
  LabJointPd const* const pd = _jointPds[static_cast<std::size_t>(c)];
  if (pd == nullptr) {
    return gains;
  }
  LabJointPdParams const& params = pd->GetParams();
  for (int const d : _controllers[static_cast<std::size_t>(c)].dofs) {
    std::string const& joint = _jointOfDof[static_cast<std::size_t>(d)];
    if (!gains.joints.empty() && gains.joints.back() == joint) {
      continue;
    }
    gains.joints.push_back(joint);
    gains.stiffness.push_back(static_cast<double>(params.Kp[d]));
    gains.damping.push_back(static_cast<double>(params.Kd[d]));
    gains.effortLimit.push_back(static_cast<double>(params.saturation[d]));
  }
  return gains;
}

std::string RobotControllers::ParamsJsonOf(int c) const {
  LabJointActuators const* const actuators = _jointActuators[static_cast<std::size_t>(c)];
  return actuators != nullptr ? actuators->GetParamsJson() : std::string{};
}

void RobotControllers::SetSharedModel(std::shared_ptr<control::RobotModel const> model) {
  for (std::size_t c = 0; c < _v3s.size(); ++c) {
    if (_v3s[c] != nullptr) {
      _sharedModels[c] = model;
    }
  }
}

void RobotControllers::SetNominalWorldFromRoot(std::optional<TransformRT> nominalWorldFromRoot) {
  _nominalWorldFromRoot = nominalWorldFromRoot;
}

Real3 RobotControllers::ControllerRootGravity() const {
  // A real robot does not know its mount DR error: on composed slots, rotate world gravity by the
  // nominal parentFromBot orientation rather than live randomized actor root.
  TransformRT const root = _nominalWorldFromRoot.value_or(_robot->GetRootTransform());
  return root.TransformDirectionInverse(_robot->GetScene()->GetGravity());
}

Real3 RobotControllers::EffectiveV3WorldGravity() const {
  Real3 const g = _robot->GetScene()->GetGravity();
  if (!_nominalWorldFromRoot) {
    return g;
  }
  // ControllerOscV3 sets model gravity to R_live^T * params.worldGravity and validates R_live
  // against live baseLink at reset. Passing R_live * (R_nom^T * g) yields exact nominal gravity
  // R_nom^T * g inside the V3 controller while keeping live root-to-base validation intact.
  Real4 const nomQ = _nominalWorldFromRoot->GetRotation().ToReal4();
  TransformRT const live = _robot->GetRootTransform();
  Real4 const liveQ = live.GetRotation().ToReal4();
  if (nomQ[0] == liveQ[0] && nomQ[1] == liveQ[1] && nomQ[2] == liveQ[2] && nomQ[3] == liveQ[3]) {
    return g;
  }
  return live.TransformDirection(_nominalWorldFromRoot->TransformDirectionInverse(g));
}

void RobotControllers::Reset() {
  Real3 const gravity = EffectiveV3WorldGravity();
  for (std::size_t c = 0; c < _controllers.size(); ++c) {
    // A JSC_V3 or OSC_V3 commands its params' gravity, which reset events or mount DR may change.
    if (ControllerOscV3* const v3 = _v3s[c]) {
      ControllerOscV3::Params params = v3->GetParams();
      if (params.worldGravity[0] != gravity[0] || params.worldGravity[1] != gravity[1] ||
          params.worldGravity[2] != gravity[2]) {
        params.worldGravity = gravity;
        if (_sharedModels[c] != nullptr) {
          v3->SetParamsWithModel(params, _sharedModels[c], ErrorAssert{});
        } else {
          v3->SetParams(params, ErrorAssert{});
        }
      }
    }
    _controllers[c].controller->Reset();
    _efforts[c] = {_zeros.data(), _zeros.size()};
    _failed[c] = false;
    _faultStatus[c] = {0, 0};
  }
}

void RobotControllers::RefreshGravity() {
  Real3 const gravity = EffectiveV3WorldGravity();
  for (std::size_t c = 0; c < _controllers.size(); ++c) {
    ControllerOscV3* const v3 = _v3s[c];
    if (v3 == nullptr) {
      continue;
    }
    ControllerOscV3::Params params = v3->GetParams();
    if (params.worldGravity[0] != gravity[0] || params.worldGravity[1] != gravity[1] ||
        params.worldGravity[2] != gravity[2]) {
      params.worldGravity = gravity;
      if (_sharedModels[c] != nullptr) {
        v3->SetParamsWithModel(params, _sharedModels[c], ErrorAssert{});
      } else {
        v3->SetParams(params, ErrorAssert{});
      }
      _failed[c] = false;
      _faultStatus[c] = {0, 0};
      if (_controllers[c].controller != nullptr) {
        _controllers[c].controller->Reset();
      }
    }
  }
  for (Controller const& bound : _controllers) {
    if (auto* const actuators = dynamic_cast<LabJointActuators*>(bound.controller)) {
      actuators->RefreshGravity();
    }
  }
}

void RobotControllers::Step(Span<std::vector<real> const> inputs, double physicsDt, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      inputs.size() != _controllers.size(),
      error,
      "RobotControllers needs an input per controller");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t c = 0; c < _controllers.size(); ++c) {
    MOCHI_ERROR_IF(
        std::cmp_not_equal(inputs[c].size(), _controllers[c].width),
        error,
        "RobotControllers: an input is not as wide as its controller's");
  }
  MOCHI_ERROR_RETURN(error);
  std::fill(_forces.begin(), _forces.end(), 0_r);
  for (std::size_t c = 0; c < _controllers.size(); ++c) {
    Controller const& bound = _controllers[c];
    Span<real const> input{inputs[c].data(), inputs[c].size()};
    if (bound.kind == kPose) {
      Quaternion const rotation =
          Normalize(Quaternion(inputs[c][3], inputs[c][4], inputs[c][5], inputs[c][6]));
      for (int i = 0; i < 3; ++i) {
        _pose[i] = inputs[c][i];
      }
      for (int i = 0; i < 4; ++i) {
        _pose[3 + i] = rotation.data[i];
      }
      input = {_pose.data(), _pose.size()};
    }
    std::vector<real>& output = _outputs[c];
    bound.controller->ComputeOutputFromInput(
        input, static_cast<real>(physicsDt), Span<real>{output.data(), output.size()}, error);
    MOCHI_ERROR_RETURN(error);
    ClipOutput(c, output);
    for (std::size_t d = 0; d < _forces.size(); ++d) {
      _forces[d] += output[d];
    }
    if (!_failed[c] && _v3s[c] != nullptr && _v3s[c]->DidLastUpdateFail()) {
      auto const* const jsc = dynamic_cast<robotics::ControllerJscV3 const*>(_v3s[c]);
      _faultStatus[c] = {_v3s[c]->GetLastStatus(), jsc != nullptr ? jsc->GetLastIkStatus() : 0};
    }
    _failed[c] = _failed[c] || (_v3s[c] != nullptr && _v3s[c]->DidLastUpdateFail()) ||
        (_sharedArms[c] != nullptr && _sharedArms[c]->DidLastUpdateFail());
    if (_jointPds[c] != nullptr) {
      _efforts[c] = _jointPds[c]->NetEfforts();
    } else if (_jointActuators[c] != nullptr) {
      _efforts[c] = _jointActuators[c]->NetEfforts();
    } else {
      _efforts[c] = {output.data(), output.size()};
    }
  }
  if (_firmware) {
    ApplyFirmwareGravity(error);
    MOCHI_ERROR_RETURN(error);
  }
  if (_driver) {
    ApplyDriver(error);
    MOCHI_ERROR_RETURN(error);
  }
  experimental::SetArticulatedForceAndTargetPose(
      _robot,
      Span<real const>{_forces.data(), _forces.size()},
      Span<experimental::ControlType const>{_controlTypes.data(), _controlTypes.size()},
      Span<int const>{_dofIndices.data(), _dofIndices.size()},
      error);
}

/* The robot driver's model, limits, last gravity torques and worst loads (see SetDriver). */
struct RobotControllers::Driver {
  std::unique_ptr<control::ModelWorkspace> workspace;
  control::RobotState state;
  std::vector<int> dofs;
  std::vector<int> passiveDofs;
  std::vector<real> totalLimit;
  std::vector<float> gravity;
  /// Per joint the worst |g + u| / totalLimit, then the capacity fault flag.
  std::vector<float> load;
  std::vector<real> pose;
  std::vector<real> velocities;
  /// The firmware's gravity only: each joint's measurement offset at the last step.
  std::vector<real> offsets;
  std::vector<real> passiveOffsets;
};

std::shared_ptr<RobotControllers::Driver> RobotControllers::GravityModel(
    std::string const& modelPath,
    std::vector<std::string> const& joints,
    std::string const& who,
    std::string& error) const {
  std::ifstream file{modelPath};
  std::stringstream urdf;
  urdf << file.rdbuf();
  control::RobotModelConfig config;
  config.urdf = urdf.str();
  config.controlledJoints = joints;
  config.gravityCompensation = control::GravityCompensation::Full;
  std::string modelError;
  std::shared_ptr<control::RobotModel const> const model =
      control::RobotModel::Create(config, modelError);
  if (!file || model == nullptr || model->PassiveCount() != 0) {
    error = who + " cannot model " + modelPath + ": " + modelError;
    return nullptr;
  }
  return GravityModelFromShared(model, joints, who, error);
}

std::shared_ptr<RobotControllers::Driver> RobotControllers::GravityModelFromShared(
    std::shared_ptr<control::RobotModel const> const& model,
    std::vector<std::string> const& joints,
    std::string const& who,
    std::string& error) const {
  if (model == nullptr) {
    error = who + ": shared RobotModel is null";
    return nullptr;
  }
  std::vector<std::string> const& ctrlNames = model->ControlledJointNames();
  if (ctrlNames.size() != joints.size()) {
    error = who + ": shared RobotModel controlled joint count disagrees with arm joints";
    return nullptr;
  }
  auto f = std::make_shared<Driver>();
  for (std::string const& joint : ctrlNames) {
    auto const it = std::find(_jointOfDof.begin(), _jointOfDof.end(), joint);
    if (it == _jointOfDof.end()) {
      error = who + ": the robot has no joint " + joint;
      return nullptr;
    }
    f->dofs.push_back(static_cast<int>(it - _jointOfDof.begin()));
  }
  for (std::string const& passive : model->PassiveJointNames()) {
    auto const it = std::find(_jointOfDof.begin(), _jointOfDof.end(), passive);
    if (it == _jointOfDof.end()) {
      error = who + ": the robot has no passive joint " + passive;
      return nullptr;
    }
    f->passiveDofs.push_back(static_cast<int>(it - _jointOfDof.begin()));
  }
  f->workspace = std::make_unique<control::ModelWorkspace>(model);
  auto const n = static_cast<Eigen::Index>(ctrlNames.size());
  auto const np = static_cast<Eigen::Index>(f->passiveDofs.size());
  f->state.q.setZero(n);
  f->state.dq.setZero(n);
  f->state.qPassive.setZero(np);
  f->state.dqPassive.setZero(np);
  return f;
}

bool RobotControllers::SetFirmwareGravity(
    std::string const& modelPath,
    std::vector<std::string> const& joints,
    std::string& error) {
  _firmware = GravityModel(modelPath, joints, "the firmware's gravity", error);
  return _firmware != nullptr;
}

bool RobotControllers::SetFirmwareGravity(
    std::shared_ptr<control::RobotModel const> const& model,
    std::vector<std::string> const& joints,
    std::string& error) {
  _firmware = GravityModelFromShared(model, joints, "the firmware's gravity", error);
  return _firmware != nullptr;
}

void RobotControllers::ApplyFirmwareGravity(Error& error) {
  Driver& f = *_firmware;
  std::size_t const n = f.dofs.size();
  f.offsets.resize(n);
  f.passiveOffsets.resize(f.passiveDofs.size());
  bool offset = false;
  for (std::size_t i = 0; i < n; ++i) {
    f.offsets[i] = MeasurementOffset(f.dofs[i]);
    offset = offset || f.offsets[i] != 0_r;
  }
  for (std::size_t i = 0; i < f.passiveDofs.size(); ++i) {
    f.passiveOffsets[i] = MeasurementOffset(f.passiveDofs[i]);
    offset = offset || f.passiveOffsets[i] != 0_r;
  }
  Real3 const gLive =
      _robot->GetRootTransform().TransformDirectionInverse(_robot->GetScene()->GetGravity());
  Real3 const gNom = ControllerRootGravity();
  bool const mountDiffers = gNom[0] != gLive[0] || gNom[1] != gLive[1] || gNom[2] != gLive[2];
  if (!offset && !mountDiffers) {
    return;
  }
  f.pose.resize(_forces.size());
  _robot->GetArticulatedPose(Span<real>{f.pose.data(), f.pose.size()}, error);
  MOCHI_ERROR_RETURN(error);
  // Plant links carry no gravity under gravityCompensated, so add the firmware's residual:
  // g_nom(q_read) - g_live(q_true) (firmware model uses nominal mount; arm feels live gravity).
  for (int const read : {0, 1}) {
    Real3 const& gRoot = read != 0 ? gNom : gLive;
    f.workspace->SetGravity(Eigen::Vector3d{gRoot[0], gRoot[1], gRoot[2]});
    for (std::size_t i = 0; i < n; ++i) {
      f.state.q[static_cast<Eigen::Index>(i)] =
          f.pose[f.dofs[i]] + (read != 0 ? f.offsets[i] : 0_r);
    }
    for (std::size_t i = 0; i < f.passiveDofs.size(); ++i) {
      real const pOff = read != 0 ? f.passiveOffsets[i] : 0_r;
      f.state.qPassive[static_cast<Eigen::Index>(i)] = f.pose[f.passiveDofs[i]] + pOff;
    }
    MOCHI_ERROR_IF(
        f.workspace->Update(f.state) != control::Status::Ok,
        error,
        "the firmware's gravity: its model rejects the joints' state");
    MOCHI_ERROR_RETURN(error);
    Eigen::VectorXd const& gravity = f.workspace->Gravity();
    for (std::size_t i = 0; i < n; ++i) {
      real const gi = static_cast<real>(gravity[static_cast<Eigen::Index>(i)]);
      _forces[f.dofs[i]] += read != 0 ? gi : -gi;
    }
  }
}

bool RobotControllers::SetDriver(
    std::string const& modelPath,
    std::vector<std::string> const& joints,
    std::vector<real> totalLimit,
    std::string& error) {
  bool const fits = totalLimit.empty() ||
      (totalLimit.size() == joints.size() &&
       std::all_of(totalLimit.begin(), totalLimit.end(), [](real v) {
         return std::isfinite(v) && v > 0_r;
       }));
  if (joints.empty() || !fits) {
    error = "the robot driver's limits need one finite, positive value per arm joint (" +
        std::to_string(joints.size()) + ")";
    return false;
  }
  std::shared_ptr<Driver> f = GravityModel(modelPath, joints, "the robot driver", error);
  if (f == nullptr) {
    return false;
  }
  f->totalLimit = std::move(totalLimit);
  f->gravity.assign(joints.size(), 0.0f);
  f->load.assign(joints.size() + 1, 0.0f);
  _driver = std::move(f);
  return true;
}

bool RobotControllers::SetDriver(
    std::shared_ptr<control::RobotModel const> const& model,
    std::vector<std::string> const& joints,
    std::vector<real> totalLimit,
    std::string& error) {
  bool const fits = totalLimit.empty() ||
      (totalLimit.size() == joints.size() &&
       std::all_of(totalLimit.begin(), totalLimit.end(), [](real v) {
         return std::isfinite(v) && v > 0_r;
       }));
  if (joints.empty() || !fits) {
    error = "the robot driver's limits need one finite, positive value per arm joint (" +
        std::to_string(joints.size()) + ")";
    return false;
  }
  std::shared_ptr<Driver> f = GravityModelFromShared(model, joints, "the robot driver", error);
  if (f == nullptr) {
    return false;
  }
  if (!totalLimit.empty()) {
    // Reorder totalLimit to match model->ControlledJointNames() if joints order differs.
    std::vector<real> orderedLimit;
    orderedLimit.reserve(totalLimit.size());
    for (std::string const& name : model->ControlledJointNames()) {
      auto const it = std::find(joints.begin(), joints.end(), name);
      if (it == joints.end()) {
        error = "the robot driver: shared RobotModel joint '" + name + "' is not in arm joints";
        return false;
      }
      orderedLimit.push_back(totalLimit[static_cast<std::size_t>(it - joints.begin())]);
    }
    f->totalLimit = std::move(orderedLimit);
  }
  f->gravity.assign(joints.size(), 0.0f);
  f->load.assign(joints.size() + 1, 0.0f);
  _driver = std::move(f);
  return true;
}

Span<float const> RobotControllers::DriverGravity() const {
  return _driver ? Span<float const>{_driver->gravity.data(), _driver->gravity.size()}
                 : Span<float const>{};
}

Span<float const> RobotControllers::DriverLoad() const {
  return _driver ? Span<float const>{_driver->load.data(), _driver->load.size()}
                 : Span<float const>{};
}

std::vector<std::string> RobotControllers::PoseArmJoints() const {
  std::vector<std::string> joints;
  for (Controller const& bound : _controllers) {
    if (bound.kind == kPose) {
      for (int const d : bound.dofs) {
        joints.push_back(_jointOfDof[d]);
      }
    }
  }
  return joints;
}

void RobotControllers::ApplyDriver(Error& error) {
  Driver& f = *_driver;
  std::size_t const n = f.dofs.size();
  std::size_t const dofs = _forces.size();
  f.pose.resize(dofs);
  f.velocities.resize(dofs);
  _robot->GetArticulatedPose(Span<real>{f.pose.data(), f.pose.size()}, error);
  _robot->GetArticulatedJointVelocities(
      Span<real>{f.velocities.data(), f.velocities.size()}, error);
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < n; ++i) {
    // The firmware's gravity is at the encoders' reading; a zero offset leaves it bit-identical.
    real const offset = MeasurementOffset(f.dofs[i]);
    f.state.q[static_cast<Eigen::Index>(i)] =
        offset != 0_r ? f.pose[f.dofs[i]] + offset : f.pose[f.dofs[i]];
    f.state.dq[static_cast<Eigen::Index>(i)] = f.velocities[f.dofs[i]];
  }
  for (std::size_t i = 0; i < f.passiveDofs.size(); ++i) {
    int const pd = f.passiveDofs[i];
    real const offset = MeasurementOffset(pd);
    f.state.qPassive[static_cast<Eigen::Index>(i)] =
        offset != 0_r ? f.pose[pd] + offset : f.pose[pd];
    f.state.dqPassive[static_cast<Eigen::Index>(i)] = f.velocities[pd];
  }
  Real3 const gRoot = ControllerRootGravity();
  f.workspace->SetGravity(Eigen::Vector3d{gRoot[0], gRoot[1], gRoot[2]});
  MOCHI_ERROR_IF(
      f.workspace->Update(f.state) != control::Status::Ok,
      error,
      "the robot driver: its model rejects the joints' state");
  MOCHI_ERROR_RETURN(error);
  Eigen::VectorXd const& gravity = f.workspace->Gravity();
  for (std::size_t i = 0; i < n; ++i) {
    int const d = f.dofs[i];
    real const gi = static_cast<real>(gravity[static_cast<Eigen::Index>(i)]);
    f.gravity[i] = static_cast<float>(gi);
    if (!f.totalLimit.empty()) {
      // Builtin implicit PD/Position actuators pre-add kd*v; clamp and account load on net torque.
      real implicitDamping = 0_r;
      for (std::size_t c = 0; c < _controllers.size(); ++c) {
        implicitDamping += _outputs[c][d] - _efforts[c][d];
      }
      real const net = _forces[d] - implicitDamping;
      real const bound = f.totalLimit[i];
      f.load[i] = std::max(f.load[i], static_cast<float>(std::abs(gi + net) / bound));
      if (std::abs(gi) > bound) {
        f.load[n] = 1.0f;
      }
      real const clampedNet = std::clamp(net, -bound - gi, bound - gi);
      _forces[d] = gi + clampedNet + implicitDamping;
    } else {
      _forces[d] = gi + _forces[d];
    }
  }
}

void RobotControllers::CurrentInput(int c, std::vector<real>& input, Error& error) const {
  Controller const& bound = _controllers[c];
  input.resize(bound.width);
  bound.controller->GetCurrentInput(Span<real>{input.data(), input.size()}, error);
  // q and -q are one rotation: the input keeps w >= 0.
  if (bound.kind == kPose && input[6] < 0) {
    for (int i = 3; i < kPoseWidth; ++i) {
      input[i] = -input[i];
    }
  }
}

TransformRT
RobotControllers::WriteTargets(int c, Span<real const> input, Span<real> pose, bool plan) const {
  std::vector<int> const& dofs = _controllers[c].dofs;
  if (TargetSource const* const source = SourceOf(c)) {
    return source->WriteTargets(pose, plan);
  }
  LabJointPd const* const pd = _jointPds[c];
  if (pd == nullptr) {
    for (std::size_t i = 0; i < dofs.size(); ++i) {
      pose[dofs[i]] = input[i];
    }
    return TransformRT::Identity();
  }
  std::vector<real> targets(pose.begin(), pose.end());
  pd->WriteTargets(input, {targets.data(), targets.size()});
  Span<real const> const stiffness = pd->GetGains(LabJointPd::Gain::Stiffness);
  for (int const d : dofs) {
    if (stiffness[d] != 0_r) {
      pose[d] = targets[d];
    }
  }
  return TransformRT::Identity();
}

TargetSource const* RobotControllers::SourceOf(int c) const {
  return dynamic_cast<TargetSource const*>(_controllers[c].controller);
}

Actor* RobotControllers::Robot() const {
  return _robot;
}

std::string const& RobotControllers::RootLink() const {
  return _rootLink;
}

std::vector<RobotControllers::Controller> const& RobotControllers::Controllers() const {
  return _controllers;
}

int RobotControllers::Find(std::string_view name) const {
  for (std::size_t c = 0; c < _controllers.size(); ++c) {
    if (_controllers[c].name == name) {
      return static_cast<int>(c);
    }
  }
  return -1;
}

Span<real const> RobotControllers::NetEfforts(int c) const {
  return _efforts[c];
}

Span<real const> RobotControllers::MeasurementOffsets(int c) const {
  auto const k = static_cast<std::size_t>(c);
  if (_jointPds[k] != nullptr) {
    return _jointPds[k]->MeasurementOffsets();
  }
  if (_jointActuators[k] != nullptr) {
    return _jointActuators[k]->MeasurementOffsets();
  }
  if (_sharedArms[k] != nullptr) {
    return _sharedArms[k]->MeasurementOffsets();
  }
  if (_v3s[k] != nullptr) {
    return _v3s[k]->GetMeasurementOffsets();
  }
  return {};
}

real RobotControllers::MeasurementOffset(int dof) const {
  for (std::size_t c = 0; c < _controllers.size(); ++c) {
    std::vector<int> const& dofs = _controllers[c].dofs;
    if (std::binary_search(dofs.begin(), dofs.end(), dof)) {
      Span<real const> const offsets = MeasurementOffsets(static_cast<int>(c));
      return offsets.empty() ? 0_r : offsets[static_cast<std::size_t>(dof)];
    }
  }
  return 0_r;
}

void RobotControllers::ClipEfforts(int c, std::vector<real> limits) {
  _clips[static_cast<std::size_t>(c)] = std::move(limits);
}

void RobotControllers::ClipOutput(std::size_t c, std::vector<real>& output) const {
  std::vector<real> const& limits = _clips[c];
  std::vector<int> const& dofs = _controllers[c].dofs;
  for (std::size_t i = 0; i < limits.size(); ++i) {
    real& effort = output[static_cast<std::size_t>(dofs[i])];
    effort = std::clamp(effort, -limits[i], limits[i]);
  }
}

void RobotControllers::ReadEffortLimits(int numDofs) {
  _specClip.assign(static_cast<std::size_t>(numDofs), -1_r);
  _specRating.assign(static_cast<std::size_t>(numDofs), -1_r);
  _actuatorRating.assign(static_cast<std::size_t>(numDofs), -1_r);
  for (std::size_t c = 0; c < _controllers.size(); ++c) {
    if (ControllerOscV3 const* const v3 = _v3s[c]) {
      std::string error;
      std::optional<control::ControllerSetup> const setup =
          control::ParseControllerSetup(v3->GetSetupJson().c_str(), error);
      if (!setup) {
        continue;
      }
      Eigen::VectorXd const& effort = setup->spec.limits.effort;
      double const scale = std::visit(
          [](auto const& config) { return config.base.effortLimitScale; }, setup->spec.controller);
      Span<int const> const dofs = v3->GetControlledDofs();
      for (std::size_t i = 0; i < dofs.size() && std::cmp_less(i, effort.size()); ++i) {
        auto const d = static_cast<std::size_t>(dofs[i]);
        _specRating[d] = static_cast<real>(effort[static_cast<Eigen::Index>(i)]);
        _specClip[d] = static_cast<real>(effort[static_cast<Eigen::Index>(i)] * scale);
      }
    }
    LabJointActuators const* const actuators = _jointActuators[c];
    if (actuators == nullptr) {
      continue;
    }
    picojson::value params;
    std::string const text = actuators->GetParamsJson();
    std::string parseError;
    picojson::parse(params, text.begin(), text.end(), &parseError);
    if (!parseError.empty() || !params.is<picojson::object>() ||
        !params.get<picojson::object>().contains("actuators")) {
      continue;
    }
    for (picojson::value const& entry :
         params.get<picojson::object>().at("actuators").get<picojson::array>()) {
      if (!entry.is<picojson::object>()) {
        continue;
      }
      picojson::object const& fields = entry.get<picojson::object>();
      auto const dofsAt = fields.find("dofs");
      auto const limitsAt = fields.find("effortLimit");
      if (dofsAt == fields.end() || limitsAt == fields.end() ||
          !dofsAt->second.is<picojson::array>() || !limitsAt->second.is<picojson::array>()) {
        continue;
      }
      picojson::array const& dofs = dofsAt->second.get<picojson::array>();
      picojson::array const& limits = limitsAt->second.get<picojson::array>();
      if (limits.empty()) {
        continue;
      }
      for (std::size_t i = 0; i < dofs.size(); ++i) {
        auto const d = static_cast<std::size_t>(dofs[i].get<double>());
        double const limit =
            limits[limits.size() == 1 ? 0 : std::min(i, limits.size() - 1)].get<double>();
        if (d < _actuatorRating.size()) {
          _actuatorRating[d] = static_cast<real>(limit);
        }
      }
    }
  }
}

real RobotControllers::EffortClip(int dof) const {
  if (real const limit = EffortLimit(dof); limit != kEffortUnbounded) {
    return limit;
  }
  return _specClip[static_cast<std::size_t>(dof)];
}

real RobotControllers::EffortRating(int dof) const {
  auto const d = static_cast<std::size_t>(dof);
  return _actuatorRating[d] > 0 ? _actuatorRating[d] : _specRating[d];
}

std::array<double, 2> RobotControllers::PoseTrackingError(int c, Span<real const> target) const {
  std::vector<real> current;
  Error error;
  CurrentInput(c, current, error);
  auto const width = static_cast<std::size_t>(kPoseWidth);
  if (!error.IsOK() || current.size() < width || target.size() < width) {
    return {0.0, 0.0};
  }
  double squared = 0.0;
  for (std::size_t i = 0; i < 3; ++i) {
    auto const d = static_cast<double>(target[i] - current[i]);
    squared += d * d;
  }
  double dot = 0.0;
  double targetNorm = 0.0;
  double currentNorm = 0.0;
  for (std::size_t i = 3; i < width; ++i) {
    auto const t = static_cast<double>(target[i]);
    auto const m = static_cast<double>(current[i]);
    dot += t * m;
    targetNorm += t * t;
    currentNorm += m * m;
  }
  double const norms = std::sqrt(targetNorm * currentNorm);
  double const cosine = norms > 0.0 ? std::min(1.0, std::abs(dot) / norms) : 1.0;
  return {std::sqrt(squared), 2.0 * std::acos(cosine)};
}

real RobotControllers::EffortLimit(int dof) const {
  for (LabJointActuators const* const actuators : _jointActuators) {
    if (actuators != nullptr) {
      if (real const limit = actuators->EffortLimit(dof); limit != kEffortUnbounded) {
        return limit;
      }
    }
  }
  return kEffortUnbounded;
}

bool RobotControllers::Faulted(int c) const {
  return _failed[c];
}

std::array<int, 2> RobotControllers::FaultStatus(int c) const {
  return _faultStatus[c];
}

bool RobotControllers::CanFault(int c) const {
  return _v3s[c] != nullptr || _sharedArms[c] != nullptr;
}

void AddPointForceTorques(
    Span<real const> jacobian,
    Real3 const& com,
    Real3 const& point,
    Real3 const& force,
    Span<real> torques) {
  MOCHI_ASSERT_VERBOSE(jacobian.size() == 6 * torques.size(), "a Jacobian of 6 rows per DOF");
  Real3 const moment = Cross(point - com, force);
  std::size_t const dofs = torques.size();
  for (std::size_t d = 0; d < dofs; ++d) {
    for (std::size_t i = 0; i < 3; ++i) {
      torques[d] += jacobian[i * dofs + d] * force[i] + jacobian[(3 + i) * dofs + d] * moment[i];
    }
  }
}

void RobotControllers::SetActuatorLimits(std::vector<ActuatorLimits> actuators) {
  _actuatorLimits = std::move(actuators);
}

int RobotControllers::TrackLimits(std::string_view name) {
  for (std::size_t t = 0; t < _limits.size(); ++t) {
    if (_limits[t].name == name) {
      return static_cast<int>(t);
    }
  }
  auto const found =
      std::find_if(_actuatorLimits.begin(), _actuatorLimits.end(), [name](ActuatorLimits const& a) {
        return a.name == name;
      });
  if (found == _actuatorLimits.end()) {
    return -1;
  }
  ArticulatedShapeInfo const shape = _robot->GetArticulatedShapeInfo(ErrorAssert{});
  LimitTrack track{.name = std::string{name}};
  for (std::string const& joint : found->joints) {
    for (std::size_t j = 0; j < shape.dofInfo.size(); ++j) {
      if (std::string_view{shape.jointNames[j]} == joint) {
        ArticulatedDofInfo const& info = shape.dofInfo[j];
        for (int d = info.offset; d < info.offset + info.GetSize(); ++d) {
          track.dofs.push_back(d);
        }
      }
    }
  }
  if (track.dofs.empty()) {
    return -1;
  }
  for (std::size_t c = 0; c < _controllers.size(); ++c) {
    std::vector<int> const& owned = _controllers[c].dofs;
    if (_v3s[c] != nullptr && std::find(owned.begin(), owned.end(), track.dofs[0]) != owned.end()) {
      track.controller = static_cast<int>(c);
    }
  }
  if (found->motor) {
    track.motorEffortLimit = found->motorEffortLimit;
    track.motorEffortLimit.resize(track.dofs.size(), -1_r);
  }
  std::size_t const joints = track.dofs.size();
  RobotActuatorConstraints const* const limits =
      found->constraints ? &*found->constraints : nullptr;
  auto const perJoint = [joints](DynamicArray<real> const* values) {
    std::vector<real> out(joints, 0_r);
    for (std::size_t j = 0; values != nullptr && !values->empty() && j < joints; ++j) {
      out[j] = (*values)[values->size() > 1 ? j : 0];
    }
    return out;
  };
  track.positionMargin = perJoint(limits ? &limits->positionMargin : nullptr);
  std::vector<real> const velocityLimit = perJoint(limits ? &limits->velocityLimit : nullptr);
  std::vector<real> const velocityMargin = perJoint(limits ? &limits->velocityMargin : nullptr);
  track.velocityBound.resize(joints);
  for (std::size_t j = 0; j < joints; ++j) {
    track.velocityBound[j] = velocityLimit[j] > 0_r ? velocityLimit[j] - velocityMargin[j] : 0_r;
  }
  track.preview = limits ? limits->positionPreview.value_or(0_r) : 0_r;
  track.margins.assign(3 * joints, 0.0f);
  _limits.push_back(std::move(track));
  return static_cast<int>(_limits.size()) - 1;
}

int RobotControllers::TrackQpLimits(std::string_view name) {
  // A QP's track is named after its controller with a leading '/', apart from the actuators'.
  std::string const key = "/" + std::string{name};
  for (std::size_t t = 0; t < _limits.size(); ++t) {
    if (_limits[t].name == key) {
      return static_cast<int>(t);
    }
  }
  int const c = Find(name);
  if (c < 0 || _v3s[c] == nullptr) {
    return -1;
  }
  _limits.push_back({.name = key, .controller = c});
  return static_cast<int>(_limits.size()) - 1;
}

void RobotControllers::ClearLimits(Error& error) {
  if (_driver) {
    std::fill(_driver->load.begin(), _driver->load.end(), 0.0f);
  }
  for (LimitTrack& track : _limits) {
    track.violation = {};
    auto const velocities = track.margins.begin() + static_cast<std::ptrdiff_t>(track.dofs.size());
    std::fill(track.margins.begin(), velocities, std::numeric_limits<float>::lowest());
    std::fill(velocities, track.margins.end(), 0.0f);
  }
  TakeLimits(/*efforts=*/false, error);
}

void RobotControllers::UpdateLimits(Error& error) {
  TakeLimits(/*efforts=*/true, error);
}

real RobotControllers::NetEffortOn(int d, int c) const {
  for (LabJointActuators const* const actuators : _jointActuators) {
    if (actuators != nullptr && actuators->EffortLimit(d) != kEffortUnbounded) {
      return actuators->NetEfforts()[d];
    }
  }
  return c >= 0 ? _outputs[c][d] : 0_r;
}

void RobotControllers::TakeLimits(bool efforts, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (_limits.empty()) {
    return;
  }
  std::size_t const numDofs = _dofIndices.size();
  _limitPose.resize(numDofs);
  _velocities.resize(numDofs);
  _dofLimits.resize(numDofs);
  _robot->GetArticulatedPose(Span<real>{_limitPose.data(), _limitPose.size()}, error);
  _robot->GetArticulatedJointVelocities(Span<real>{_velocities.data(), _velocities.size()}, error);
  _robot->GetArticulatedDofLimits(Span<Real2>{_dofLimits.data(), _dofLimits.size()}, error);
  MOCHI_ERROR_RETURN(error);
  for (LimitTrack& track : _limits) {
    std::array<bool, 4> active{};
    if (efforts && track.controller >= 0) {
      ControllerOscV3 const& v3 = *_v3s[track.controller];
      active = {
          v3.GetLastPositionLimitActive(),
          v3.GetLastVelocityLimitActive(),
          v3.GetLastEffortLimitActive(),
          v3.DidLastUpdateFail()};
    }
    track.violation[3] = active[3] ? 1.0f : track.violation[3];
    if (track.dofs.empty()) {
      for (std::size_t k = 0; k < 3; ++k) {
        track.violation[k] = active[k] ? 1.0f : track.violation[k];
      }
      continue;
    }
    std::size_t const joints = track.dofs.size();
    for (std::size_t j = 0; j < joints; ++j) {
      int const d = track.dofs[j];
      real const previewed = _limitPose[d] + track.preview * _velocities[d];
      float const past = static_cast<float>(std::clamp<real>(
          std::max(
              previewed - (_dofLimits[d][1] - track.positionMargin[j]),
              (_dofLimits[d][0] + track.positionMargin[j]) - previewed),
          std::numeric_limits<float>::lowest(),
          std::numeric_limits<float>::max()));
      track.margins[j] = std::max(track.margins[j], past);
      track.violation[0] = std::max(track.violation[0], past);
      real const speed = std::abs(_velocities[d]);
      if (real const bound = track.velocityBound[j]; bound > 0_r) {
        track.margins[joints + j] =
            std::max(track.margins[joints + j], static_cast<float>(speed / bound));
        track.violation[1] = std::max(track.violation[1], static_cast<float>(speed - bound));
      }
      if (!efforts) {
        continue;
      }
      real const limit =
          track.motorEffortLimit.empty() ? EffortLimit(d) : track.motorEffortLimit[j];
      if (limit > 0_r) {
        float const ratio = static_cast<float>(std::abs(NetEffortOn(d, track.controller)) / limit);
        track.margins[2 * joints + j] = std::max(track.margins[2 * joints + j], ratio);
        // A clip stops the net effort at its limit, up to float rounding.
        track.violation[2] = ratio >= 1.0f - 1e-4f ? 1.0f : track.violation[2];
      }
    }
  }
}

Span<float const> RobotControllers::Violation(int t) const {
  return _limits[t].violation;
}

Span<float const> RobotControllers::Margins(int t) const {
  return _limits[t].margins;
}

} // namespace superdex::lab
