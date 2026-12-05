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

#include <superdex/control/robot_model.h>

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace superdex::control::test {

inline std::string Link(std::string const& name, double mass, double comX) {
  return "<link name='" + name + "'><inertial><origin xyz='" + std::to_string(comX) +
      " 0 0'/><mass value='" + std::to_string(mass) +
      "'/><inertia ixx='0.01' iyy='0.02' izz='0.03' ixy='0' ixz='0' iyz='0'/></inertial></link>";
}

inline std::string Revolute(
    std::string const& name,
    std::string const& parent,
    std::string const& child,
    std::string const& xyz,
    std::string const& axis) {
  return "<joint name='" + name + "' type='revolute'><parent link='" + parent + "'/><child link='" +
      child + "'/><origin xyz='" + xyz + "' rpy='0.1 0.2 0.3'/><axis xyz='" + axis +
      "'/><limit lower='-2' upper='2' velocity='3' effort='50'/></joint>";
}

/* Small robots for unit tests; they need no assets and exercise every RobotModel feature. */

/* A 3-DOF arm with a flange, a one-joint "hand", and an auxiliary joint that must be locked. */
inline std::string ArmUrdf(bool withHand) {
  std::string urdf = "<robot name='arm'><link name='base'/>" + Link("link1", 2.0, 0.2) +
      Link("link2", 1.5, 0.3) + Link("link3", 1.0, 0.1) + Link("aux_link", 0.3, 0.1) +
      "<link name='flange'/>" + Revolute("joint1", "base", "link1", "0 0 0.1", "0 0 1") +
      Revolute("joint2", "link1", "link2", "0.3 0 0", "0 1 0") +
      Revolute("joint3", "link2", "link3", "0.4 0 0", "1 0 0") +
      Revolute("aux", "base", "aux_link", "0 0.5 0", "0 1 0") +
      "<joint name='flange_joint' type='fixed'><parent link='link3'/><child link='flange'/>"
      "<origin xyz='0.1 0 0' rpy='0 0 0'/></joint>";
  if (withHand) {
    urdf += Link("finger", 0.4, 0.05) +
        Revolute("finger_joint", "flange", "finger", "0.05 0 0", "0 1 0");
  }
  return urdf + "</robot>";
}

inline RobotModelConfig ArmConfig() {
  RobotModelConfig config;
  config.urdf = ArmUrdf(/*withHand=*/true);
  config.controlledJoints = {"joint1", "joint2", "joint3"};
  config.passiveJoints = {"finger_joint"};
  return config;
}

/* Throws on failure: gtest then fails the test with the model error instead of letting callers
 * dereference a null model. */
inline std::shared_ptr<RobotModel const> CreateOrFail(RobotModelConfig const& config) {
  std::string error;
  auto model = RobotModel::Create(config, error);
  if (model == nullptr) {
    throw std::runtime_error("RobotModel::Create failed: " + error);
  }
  return model;
}

inline RobotState
MakeState(Eigen::Vector3d const& q, Eigen::Vector3d const& dq, double qHand, double dqHand) {
  RobotState state;
  state.q = q;
  state.dq = dq;
  state.qPassive = Eigen::VectorXd::Constant(1, qHand);
  state.dqPassive = Eigen::VectorXd::Constant(1, dqHand);
  return state;
}

} // namespace superdex::control::test
