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

// The pose expert's (MakePoseExpert) accumulated joint targets and joint-goal approach follow
// PolicyIK (https://github.com/Tinaliu0123/PolicyIK, commit 22f3a5c): its accumulated
// joint-reference action (simulation/policyik_sim/tasks/actions.py) and scripted demonstration law
// (hardware/policyik_hw/collect_demos.py), licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Modified by Meta Platforms, Inc. and affiliates.

#include "reach_expert.h"

#include <superdex_lab/component.h>
#include <superdex_lab/math/pose.h>
#include <superdex_lab/names.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/tasks/pose_pool.h>

#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>

#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <map>
#include <numbers>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

using mochi::Error;
using mochi::real;

/* A joint of the arm chain: its link index, and its axis and the transform from its child link to
   its frame. */
struct ChainJoint {
  int link = 0;
  std::string linkName;
  bool revolute = true;
  mochi::Real3 axis{};
  mochi::TransformRT childToJoint{};
};

mochi::Real3 Cross(mochi::Real3 const& a, mochi::Real3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/* `q` divided by its norm. */
mochi::Quaternion Unit(mochi::Quaternion const& q) {
  real const n = std::sqrt(
      q.data[0] * q.data[0] + q.data[1] * q.data[1] + q.data[2] * q.data[2] +
      q.data[3] * q.data[3]);
  return mochi::Quaternion(q.data[0] / n, q.data[1] / n, q.data[2] / n, q.data[3] / n);
}

/* The chain's joint frames' axes and the TCP's lever arms, as Jacobian columns: for each joint,
   the TCP's linear velocity per unit joint velocity, then the angular one (base frame). */
std::vector<std::array<double, 6>> Jacobian(
    TaskEnv const& env,
    std::vector<ChainJoint> const& chain,
    std::string const& prefix,
    mochi::Real3 const& tcp,
    Error& error) {
  std::vector<std::array<double, 6>> columns(chain.size());
  for (std::size_t j = 0; j < chain.size(); ++j) {
    ChainJoint const& joint = chain[j];
    mochi::TransformRT const frame =
        env.PoseFromBase(prefix + joint.linkName, error) * joint.childToJoint;
    mochi::Real3 const axis = frame.TransformDirection(joint.axis);
    mochi::Real3 const lever = tcp - frame.GetTranslation();
    mochi::Real3 const linear = joint.revolute ? Cross(axis, lever) : axis;
    columns[j] = {
        linear[0],
        linear[1],
        linear[2],
        joint.revolute ? axis[0] : 0.0,
        joint.revolute ? axis[1] : 0.0,
        joint.revolute ? axis[2] : 0.0};
  }
  return columns;
}

class ReachExpert final : public ScriptedPolicy {
 public:
  /// `prefix`: the robot's names' ("<slot>." in a lab of several slots); `offset`: where its
  /// controller's joint deltas start in the action.
  ReachExpert(
      ReachExpertConfig config,
      std::vector<ChainJoint> chain,
      std::string prefix,
      std::size_t offset)
      : _config{std::move(config)},
        _chain{std::move(chain)},
        _prefix{std::move(prefix)},
        _offset{offset} {}

  void Reset(TaskEnv const& /*env*/, Error& /*error*/) override {}

  void Act(TaskEnv const& env, mochi::Span<float> action, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    mochi::Real3 const tcp =
        env.PoseFromBase(names::FeatureOf(_config.controller, names::kTcp), error).GetTranslation();
    mochi::Real3 const goal = env.PoseFromBase(_config.command + ".target", error).GetTranslation();
    MOCHI_ERROR_RETURN(error);
    std::array<double, 3> e{};
    for (int i = 0; i < 3; ++i) {
      e[i] = _config.gain * (static_cast<double>(goal[i]) - tcp[i]);
    }
    std::size_t const n = _chain.size();
    std::vector<std::array<double, 6>> const jacobian = Jacobian(env, _chain, _prefix, tcp, error);
    MOCHI_ERROR_RETURN(error);
    // dq = J^T (J J^T + damping^2 I)^-1 e.
    std::array<std::array<double, 3>, 3> m{};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        for (std::size_t j = 0; j < n; ++j) {
          m[r][c] += jacobian[j][r] * jacobian[j][c];
        }
      }
      m[r][r] += _config.damping * _config.damping;
    }
    double const det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
        m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    std::array<double, 3> y{};
    for (int r = 0; r < 3; ++r) {
      // Cramer's rule: column r of m replaced by e.
      auto at = [&](int i, int k) { return k == r ? e[i] : m[i][k]; };
      y[r] = (at(0, 0) * (at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1)) -
              at(0, 1) * (at(1, 0) * at(2, 2) - at(1, 2) * at(2, 0)) +
              at(0, 2) * (at(1, 0) * at(2, 1) - at(1, 1) * at(2, 0))) /
          det;
    }
    for (std::size_t j = 0; j < n; ++j) {
      double const step = std::clamp(
          jacobian[j][0] * y[0] + jacobian[j][1] * y[1] + jacobian[j][2] * y[2],
          -_config.maxStep,
          _config.maxStep);
      action[_offset + j] = static_cast<float>(step / _config.actionScale);
    }
  }

 private:
  ReachExpertConfig const _config;
  std::vector<ChainJoint> const _chain;
  std::string const _prefix;
  std::size_t const _offset;
};

/* The arm chain `controller`'s joint deltas ("<controller>.joint_positions_delta") drive, bound as
   the experts need it: the joints from the TCP's link up to the base link in DOF order, the robot's
   name prefix ("<slot>." in a lab of several slots) and where the deltas start in the action.
   False with `error` set when the env lacks it. */
bool BindChain(
    TaskEnv const& env,
    std::string const& controller,
    std::vector<ChainJoint>& chain,
    std::string& prefix,
    std::size_t& offset,
    Error& error) {
  MOCHI_ERROR_RETURN(error, false);
  // The controller's robot: the lab's only one, or in a lab of several slots the slot's whose
  // name the controller starts with.
  std::map<std::string, SlotBot> const slots{env.Config().slots.begin(), env.Config().slots.end()};
  std::string slot = slots.begin()->first;
  for (auto const& [name, choice] : slots) {
    if (slots.size() > 1 && controller.starts_with(name + ".")) {
      slot = name;
      prefix = name + ".";
    }
  }
  std::vector<std::string> const& actions = env.Spec().action.names;
  std::string const deltas = names::FeatureOf(controller, "joint_positions_delta");
  auto const action = std::find(actions.begin(), actions.end(), deltas);
  if (slots.size() == 1) {
    MOCHI_ERROR_IF(
        actions != std::vector<std::string>{deltas},
        error,
        "the expert needs the env's only action to be its controller's joint deltas");
  } else {
    MOCHI_ERROR_IF(
        prefix.empty() || action == actions.end(),
        error,
        "the expert needs its slot's robot's controller's joint deltas");
  }
  std::string const& tcpLink = prefix.empty() ? env.TcpLink() : env.TcpLink(slot);
  std::string const& baseLink = prefix.empty() ? env.BaseLink() : env.BaseLink(slot);
  MOCHI_ERROR_IF(tcpLink.empty(), error, "the expert needs a registry robot with a TCP link");
  MOCHI_ERROR_RETURN(error, false);
  std::vector<int> const& widths = env.Spec().action.widths;
  std::size_t const index = static_cast<std::size_t>(action - actions.begin());
  offset = static_cast<std::size_t>(
      std::accumulate(widths.begin(), widths.begin() + static_cast<std::ptrdiff_t>(index), 0));
  robotics::Bot* const bot = env.Bots().GetBot(slots.at(slot).bot);
  mochi::Actor* const actor = bot != nullptr ? bot->GetArticulatedActor() : nullptr;
  MOCHI_ERROR_IF(actor == nullptr, error, "the expert needs the robot's articulation");
  MOCHI_ERROR_RETURN(error, false);
  mochi::ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error, false);
  auto const link = [&shape](std::string const& name) {
    for (std::size_t l = 0; l < shape.linkNames.size(); ++l) {
      if (std::string_view{shape.linkNames[l]} == name) {
        return static_cast<int>(l);
      }
    }
    return -1;
  };
  int const base = link(baseLink);
  for (int l = link(tcpLink); l >= 0 && l != base; l = shape.parents[l]) {
    mochi::ArticulatedJointType const type = shape.jointTypes[l];
    if (type != mochi::ArticulatedJointType::Revolute &&
        type != mochi::ArticulatedJointType::Prismatic) {
      continue;
    }
    mochi::Real3 const a = shape.jointAxes[l];
    chain.push_back(
        {l,
         std::string{std::string_view{shape.linkNames[l]}},
         type == mochi::ArticulatedJointType::Revolute,
         {a[0], a[1], a[2]},
         mochi::Invert(shape.jointFromChildLink[l])});
  }
  std::sort(chain.begin(), chain.end(), [&shape](ChainJoint const& a, ChainJoint const& b) {
    return shape.dofInfo[a.link].offset < shape.dofInfo[b.link].offset;
  });
  MOCHI_ERROR_IF(
      static_cast<int>(chain.size()) != widths[index],
      error,
      "the expert's chain is not as wide as its controller's action");
  return error.IsOK();
}

class ReachExpertFactory final : public ScriptedPolicyFactory {
 public:
  explicit ReachExpertFactory(ReachExpertConfig config) : _config{std::move(config)} {}

  std::unique_ptr<ScriptedPolicy> Bind(TaskEnv const& env, Error& error) const override {
    std::vector<ChainJoint> chain;
    std::string prefix;
    std::size_t offset = 0;
    if (!BindChain(env, _config.controller, chain, prefix, offset, error)) {
      return nullptr;
    }
    return std::make_unique<ReachExpert>(_config, std::move(chain), std::move(prefix), offset);
  }

 private:
  ReachExpertConfig const _config;
};

class PoseExpert final : public ScriptedPolicy {
 public:
  /// `action`: the joint deltas from the target the expert writes (their scale and error gain).
  PoseExpert(
      PoseExpertConfig config,
      ActionSpec action,
      std::shared_ptr<PosePool const> jointGoals,
      std::vector<ChainJoint> chain,
      std::string prefix,
      std::size_t offset)
      : _config{std::move(config)},
        _action{std::move(action)},
        _jointGoals{std::move(jointGoals)},
        _chain{std::move(chain)},
        _prefix{std::move(prefix)},
        _offset{offset} {}

  void Reset(TaskEnv const& /*env*/, Error& /*error*/) override {
    _approaching = _jointGoals != nullptr;
  }

  void Act(TaskEnv const& env, mochi::Span<float> action, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    if (_approaching && Approach(env, action, error)) {
      return;
    }
    mochi::TransformRT const tcp =
        env.PoseFromBase(names::FeatureOf(_config.controller, names::kTcp), error);
    mochi::TransformRT const goal = env.PoseFromBase(_config.command + ".target", error);
    MOCHI_ERROR_RETURN(error);
    mochi::Quaternion turn = Unit(goal.GetRotation()) * Unit(tcp.GetRotation()).GetConjugate();
    if (turn.data[3] < 0) {
      turn = -turn;
    }
    mochi::Real3 const rotation = turn.ToRotationVector();
    std::array<double, 6> e{};
    for (int i = 0; i < 3; ++i) {
      e[i] =
          _config.rate * (static_cast<double>(goal.GetTranslation()[i]) - tcp.GetTranslation()[i]);
      e[3 + i] = _config.rate * rotation[i];
    }
    std::size_t const n = _chain.size();
    std::vector<std::array<double, 6>> const jacobian =
        Jacobian(env, _chain, _prefix, tcp.GetTranslation(), error);
    MOCHI_ERROR_RETURN(error);
    // Solve (J Jᵀ + damping² I) y = e by Gaussian elimination with partial pivoting.
    std::array<std::array<double, 7>, 6> m{};
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 6; ++c) {
        for (std::size_t j = 0; j < n; ++j) {
          m[r][c] += jacobian[j][r] * jacobian[j][c];
        }
      }
      m[r][r] += _config.damping * _config.damping;
      m[r][6] = e[r];
    }
    for (int k = 0; k < 6; ++k) {
      int pivot = k;
      for (int r = k + 1; r < 6; ++r) {
        if (std::abs(m[r][k]) > std::abs(m[pivot][k])) {
          pivot = r;
        }
      }
      std::swap(m[k], m[pivot]);
      for (int r = k + 1; r < 6; ++r) {
        double const f = m[r][k] / m[k][k];
        for (int c = k; c < 7; ++c) {
          m[r][c] -= f * m[k][c];
        }
      }
    }
    std::array<double, 6> y{};
    for (int r = 5; r >= 0; --r) {
      double sum = m[r][6];
      for (int c = r + 1; c < 6; ++c) {
        sum -= m[r][c] * y[c];
      }
      y[r] = sum / m[r][r];
    }
    std::vector<real> const joints = env.Joints(_config.controller, error);
    std::vector<real> const anchor = env.Anchor(_config.controller, error);
    double const gain = Gain(env, error);
    MOCHI_ERROR_RETURN(error);
    for (std::size_t j = 0; j < n; ++j) {
      double step = 0.0;
      for (int r = 0; r < 6; ++r) {
        step += jacobian[j][r] * y[r];
      }
      step = std::clamp(step, -_config.maxStep, _config.maxStep);
      double const target =
          std::clamp(anchor[j] + step, joints[j] - _config.maxLead, joints[j] + _config.maxLead);
      action[_offset + j] = static_cast<float>((target - anchor[j]) / (gain * Scale(j)));
    }
  }

 private:
  /* Moves the targets toward the episode's goal joints; false (and the approach over) once every
     joint is within the handover. */
  bool Approach(TaskEnv const& env, mochi::Span<float> action, Error& error) {
    std::vector<real> const joints = env.Joints(_config.controller, error);
    std::vector<real> const anchor = env.Anchor(_config.controller, error);
    double const gain = Gain(env, error);
    MOCHI_ERROR_RETURN(error, false);
    int const rows = _jointGoals->Rows();
    mochi::Span<float const> const row =
        _jointGoals->Row(static_cast<int>(env.Result().episode % rows));
    std::size_t const n = _chain.size();
    float const* const goal = row.data() + row.size() - n;
    bool atGoal = true;
    for (std::size_t j = 0; j < n; ++j) {
      atGoal = atGoal && std::abs(goal[j] - joints[j]) < _config.handover;
    }
    if (atGoal) {
      _approaching = false;
      return false;
    }
    // The targets stop at the goal joints, so this approach needs no bound on their lead.
    for (std::size_t j = 0; j < n; ++j) {
      double const step =
          std::clamp(static_cast<double>(goal[j]) - anchor[j], -_config.maxStep, _config.maxStep);
      action[_offset + j] = static_cast<float>(step / (gain * Scale(j)));
    }
    return true;
  }

  /* Joint j's action scale. */
  [[nodiscard]] double Scale(std::size_t j) const {
    return _action.scale.size() == 1 ? _action.scale[0] : _action.scale[j];
  }

  /* The action's error gain now, as the slice applies it (see ActionSpec::gainCommand); 1 without
     one. */
  double Gain(TaskEnv const& env, Error& error) const {
    MOCHI_ERROR_RETURN(error, 1.0);
    if (_action.gainCommand.empty()) {
      return 1.0;
    }
    Outputs const& outputs = env.ComponentOutputs();
    double const ep = outputs.Read(outputs.Find(_action.gainCommand + ".error"))[0];
    double const er = outputs.Read(outputs.Find(_action.gainCommand + ".rotation_error"))[0] *
        180.0 / std::numbers::pi;
    auto const ramp = [this](double x, std::vector<double> const& range) {
      return _action.gainMin +
          (1.0 - _action.gainMin) * std::clamp((x - range[0]) / (range[1] - range[0]), 0.0, 1.0);
    };
    return std::max(ramp(ep, _action.gainPositionRamp), ramp(er, _action.gainRotationRampDeg));
  }

  PoseExpertConfig const _config;
  ActionSpec const _action;
  std::shared_ptr<PosePool const> const _jointGoals;
  bool _approaching = false;
  std::vector<ChainJoint> const _chain;
  std::string const _prefix;
  std::size_t const _offset;
};

class PoseExpertFactory final : public ScriptedPolicyFactory {
 public:
  PoseExpertFactory(PoseExpertConfig config, std::shared_ptr<PosePool const> jointGoals)
      : _config{std::move(config)}, _jointGoals{std::move(jointGoals)} {}

  std::unique_ptr<ScriptedPolicy> Bind(TaskEnv const& env, Error& error) const override {
    std::vector<ChainJoint> chain;
    std::string prefix;
    std::size_t offset = 0;
    if (!BindChain(env, _config.controller, chain, prefix, offset, error)) {
      return nullptr;
    }
    std::vector<ActionSpec> const& actions = env.Config().actions;
    auto const action = std::find_if(actions.begin(), actions.end(), [this](ActionSpec const& a) {
      return a.controller == _config.controller && a.command.empty();
    });
    MOCHI_ERROR_IF(
        action == actions.end() || action->deltaFrom != names::kDeltaFromTarget,
        error,
        "the pose expert needs its controller's joint deltas from the target");
    MOCHI_ERROR_IF(
        _jointGoals != nullptr && _jointGoals->columns < static_cast<int>(chain.size()),
        error,
        "the pose expert's goal joints are narrower than its controller");
    MOCHI_ERROR_RETURN(error, nullptr);
    return std::make_unique<PoseExpert>(
        _config, *action, _jointGoals, std::move(chain), std::move(prefix), offset);
  }

 private:
  PoseExpertConfig const _config;
  std::shared_ptr<PosePool const> const _jointGoals;
};
} // namespace

std::shared_ptr<ScriptedPolicyFactory const> MakeReachExpert(ReachExpertConfig config) {
  return std::make_shared<ReachExpertFactory>(std::move(config));
}

std::shared_ptr<ScriptedPolicyFactory const>
MakePoseExpert(PoseExpertConfig config, std::string const& directory, Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  std::shared_ptr<PosePool const> jointGoals;
  if (!config.jointGoals.empty()) {
    std::filesystem::path const path{config.jointGoals};
    std::string detail;
    jointGoals = LoadPosePool(
        path.is_absolute() ? path.string() : (std::filesystem::path{directory} / path).string(),
        "",
        0,
        detail);
    if (jointGoals == nullptr) {
      MOCHI_LOG_ERROR("poseDls: %s", detail.c_str());
      MOCHI_ERROR_SET(error, "the pose expert's goal joints do not load");
      return nullptr;
    }
  }
  return std::make_shared<PoseExpertFactory>(std::move(config), std::move(jointGoals));
}

} // namespace superdex::lab
