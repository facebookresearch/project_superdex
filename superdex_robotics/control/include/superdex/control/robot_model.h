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

#include <superdex/control/detail/pinocchio_warnings.h>
#include <superdex/control/robot_description.h>
#include <superdex/control/robot_types.h>
#include <superdex/control/status.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Core>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {

using FrameId = pinocchio::FrameIndex;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6Xd = Eigen::Matrix<double, 6, Eigen::Dynamic>;

/* @brief A frame rigidly attached to an existing frame, e.g. a tool point offset from a flange.
 * It becomes a Pinocchio operational frame, so its pose, Jacobian, and acceleration come from
 * Pinocchio's own SE(3) algebra. */
struct FrameConfig {
  std::string name;
  std::string parentFrame;
  /* Pose of the new frame expressed in parentFrame. */
  pinocchio::SE3 placement = pinocchio::SE3::Identity();
};

/* @brief A payload lumped into one rigid body, e.g. the values passed to libfranka `set_load`. */
struct LumpedLoad {
  /* Frame the load is rigidly attached to. */
  std::string frame;
  double mass = 0.0; /* [kg] */
  Eigen::Vector3d centerOfMass = Eigen::Vector3d::Zero(); /* [m], in frame */
  Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero(); /* [kg m^2], about the CoM, frame axes */
};

/* @brief Which part of the modeled gravity the controller commands. */
enum class GravityCompensation : uint8_t {
  /* The actuator compensates nothing, e.g. simulation with a plain torque interface. */
  Full,
  /* The actuator compensates all modeled gravity. */
  None,
  /* The actuator compensates its own model (e.g. bare FR3 plus a configured load); the controller
   * commands the remainder, g_model - g_actuator. */
  ExcludeActuatorModel,
};

/* @brief The bodies an actuator compensates internally: it adds their gravity after the command
 * (e.g. libfranka adds the bare FR3's). When urdf is set, controllers bound the command plus that
 * gravity by the effort limits, whatever the gravity mode; ExcludeActuatorModel also leaves it out
 * of the commanded gravity. Simulation adapters use it to emulate that actuator. */
struct ActuatorModelConfig {
  /* URDF of the actuator-owned bodies (legacy). Used when description is unset. */
  std::string urdf;
  /* Structured description of the actuator-owned bodies (preferred, zero XML). */
  std::optional<RobotDescription> description;
  std::optional<LumpedLoad> load;
};

/* @brief Position-dependent velocity limits, libfranka's FR3 form (rate_limiting.h): toward each
 * end of its range a joint may move only as fast as it can still stop, per joint upper(q) = min(v,
 * max(0, -offset + sqrt(max(0, gain (positionUpper - q))))) lower(q) = max(-v, min(0, offset -
 * sqrt(max(0, gain (q - positionLower))))) with v JointLimits::velocity. All four vectors empty:
 * the constant limits +-v. */
struct VelocityEnvelope {
  Eigen::VectorXd positionLower; /* [rad] */
  Eigen::VectorXd positionUpper; /* [rad] */
  Eigen::VectorXd gain; /* [rad/s^2], twice the deceleration the curve assumes */
  Eigen::VectorXd offset; /* [rad/s] */

  [[nodiscard]] bool Empty() const {
    return positionLower.size() == 0 && positionUpper.size() == 0 && gain.size() == 0 &&
        offset.size() == 0;
  }
};

/* @brief Symmetric joint limits in the controlled-joint order. */
struct JointLimits {
  Eigen::VectorXd positionLower; /* [rad or m] */
  Eigen::VectorXd positionUpper; /* [rad or m] */
  Eigen::VectorXd velocity; /* max |dq| */
  Eigen::VectorXd effort; /* max |tau| */
  VelocityEnvelope velocityEnvelope;
};

/* @brief The highest velocity joint may have at position q: the envelope's upper(q), or the
 * constant limit without one. */
[[nodiscard]] double VelocityUpper(JointLimits const& limits, Eigen::Index joint, double q);
/* @brief The lowest velocity (at most 0) joint may have at position q. */
[[nodiscard]] double VelocityLower(JointLimits const& limits, Eigen::Index joint, double q);

struct RobotModelConfig {
  /* Legacy URDF XML string; mutually exclusive with description. */
  std::string urdf;
  /* Structured kinematic/inertial description (preferred: zero XML parsing, zero friction). */
  std::optional<RobotDescription> description;
  /* Joints the controller commands, in the order used by RobotState and RobotCommand. */
  std::vector<std::string> controlledJoints;
  /* Joints that are measured and modeled but not commanded (e.g. a hand under an arm controller).
   * Every other movable joint is locked at its neutral position. URDF mimic joints are not
   * supported. */
  std::vector<std::string> passiveJoints;
  std::vector<FrameConfig> frames;
  /* Controlled-joint rotor inertia written into the model (not added to it). Empty keeps the
   * URDF value. */
  Eigen::VectorXd armature;
  /* Each empty vector keeps the URDF limits. Position overrides must lie inside the URDF limits. */
  JointLimits limitOverrides;
  /* Optional linear coupled joint limits carried by this model for downstream consumers. */
  std::vector<JointCoupling> couplings;
  GravityCompensation gravityCompensation = GravityCompensation::Full;
  ActuatorModelConfig actuator;
};

/* @brief Immutable robot description shared by controllers and adapters. All Pinocchio model
 * construction lives here; per-tick computation lives in ModelWorkspace. */
class RobotModel {
 public:
  /* @brief Builds and validates the model. Returns null and sets error on failure. */
  [[nodiscard]] static std::shared_ptr<RobotModel const> Create(
      RobotModelConfig const& config,
      std::string& error);

  [[nodiscard]] int ControlledCount() const {
    return static_cast<int>(_controlledNames.size());
  }
  [[nodiscard]] int PassiveCount() const {
    return static_cast<int>(_passiveNames.size());
  }
  [[nodiscard]] std::vector<std::string> const& ControlledJointNames() const {
    return _controlledNames;
  }
  [[nodiscard]] std::vector<std::string> const& PassiveJointNames() const {
    return _passiveNames;
  }
  [[nodiscard]] JointLimits const& Limits() const {
    return _limits;
  }
  [[nodiscard]] std::vector<JointCoupling> const& Couplings() const {
    return _couplings;
  }
  /* @brief Controlled-joint armature values stored in the reduced Pinocchio model. */
  [[nodiscard]] Eigen::VectorXd ControlledArmature() const;
  [[nodiscard]] bool HasActuatorModel() const {
    return _actuatorModel.has_value();
  }
  [[nodiscard]] GravityCompensation GetGravityCompensation() const {
    return _gravityCompensation;
  }
  /* @brief Looks the frame up by name. Allocates; resolve frames at setup, not per control step. */
  [[nodiscard]] std::optional<FrameId> FindFrame(std::string_view name) const;

  /* @brief Original RobotModelConfig used to create this model (enables lossless setup replay). */
  [[nodiscard]] RobotModelConfig const& SourceConfig() const {
    return _sourceConfig;
  }

  /* @brief The reduced Pinocchio model: controlled and passive joints only. */
  [[nodiscard]] pinocchio::Model const& PinocchioModel() const {
    return _model;
  }

 private:
  friend class ModelWorkspace;
  RobotModel() = default;

  pinocchio::Model _model;
  std::optional<pinocchio::Model> _actuatorModel;
  GravityCompensation _gravityCompensation = GravityCompensation::Full;
  std::vector<std::string> _controlledNames;
  std::vector<std::string> _passiveNames;
  std::vector<Eigen::Index> _controlledQ;
  std::vector<Eigen::Index> _controlledV;
  std::vector<Eigen::Index> _passiveQ;
  std::vector<Eigen::Index> _passiveV;
  std::vector<Eigen::Index> _actuatorQ;
  std::vector<Eigen::Index> _actuatorV;
  JointLimits _limits;
  std::vector<JointCoupling> _couplings;
  RobotModelConfig _sourceConfig;
};

/* @brief Per-controller model cache. Update runs one Pinocchio pass per tick; every query reads
 * that cache. Frame quantities use the model root frame, LOCAL_WORLD_ALIGNED, [linear; angular].
 * Update and the queries are allocation-free and real-time safe. */
class ModelWorkspace {
 public:
  explicit ModelWorkspace(std::shared_ptr<RobotModel const> model);

  /* @brief Gravity acceleration in the model root frame. Defaults to the URDF's -9.81 z; adapters
   * set it when the base is not upright (e.g. from the simulated actor's root pose). */
  void SetGravity(Eigen::Vector3d const& gravityInRoot);

  /* @brief Computes kinematics, joint Jacobians, mass matrix, bias forces, and gravity for the
   * given state. Returns InvalidState on size mismatch or non-finite input, leaving the previous
   * results in place, and ModelFailure on a non-finite mass matrix or bias, after which every
   * cached quantity is invalid until the next Ok update. */
  [[nodiscard]] Status Update(RobotState const& state);
  /* @brief Update's kinematics only (placements, velocities, zero-acceleration bias accelerations
   * and joint Jacobians), for consumers that read no dynamics (e.g. DiffIk). Returns InvalidState
   * on size mismatch or non-finite input, leaving the previous results in place. */
  [[nodiscard]] Status UpdateKinematics(RobotState const& state);

  /* @brief Pose of any frame (link, joint, or configured frame) in the model root frame. */
  [[nodiscard]] pinocchio::SE3 const& FramePose(FrameId frame) const;
  /* @brief Frame twist including passive-joint motion. */
  [[nodiscard]] Vector6d FrameVelocity(FrameId frame) const;
  /* @brief Classical frame acceleration at zero joint acceleration, i.e. Jdot * v. */
  [[nodiscard]] Vector6d FrameBiasAcceleration(FrameId frame) const;
  /* @brief Frame Jacobian restricted to the controlled joints (6 x ControlledCount). */
  void FrameJacobian(FrameId frame, Eigen::Ref<Matrix6Xd> out);
  /* @brief The same Jacobian split into its controlled (6 x ControlledCount) and passive
   * (6 x PassiveCount) columns. */
  void
  FrameJacobian(FrameId frame, Eigen::Ref<Matrix6Xd> controlled, Eigen::Ref<Matrix6Xd> passive);

  /* @brief Controlled-joint block of the joint-space inertia matrix, armature included. */
  [[nodiscard]] Eigen::MatrixXd const& MassMatrix() const {
    return _massMatrix;
  }
  /* @brief Coriolis/centrifugal effort plus the gravity effort this controller must command. */
  [[nodiscard]] Eigen::VectorXd const& Bias() const {
    return _bias;
  }
  /* @brief Gravity effort this controller must command, per GravityCompensation. */
  [[nodiscard]] Eigen::VectorXd const& Gravity() const {
    return _gravity;
  }
  /* @brief Gravity effort the actuator adds after the command; zero without an actuator model. */
  [[nodiscard]] Eigen::VectorXd const& ActuatorGravity() const {
    return _actuatorGravity;
  }

  /* @brief Computes the Coriolis matrix C(q, v) at the last updated state with
   * pinocchio::computeCoriolisMatrix, whose C makes dM/dt - 2C skew-symmetric. Call after an Ok
   * Update; it costs about one more model pass, so controllers call it only when they need C. */
  void UpdateCoriolis();
  /* @brief Controlled block of C (rows and columns), from the last UpdateCoriolis. */
  [[nodiscard]] Eigen::MatrixXd const& CoriolisMatrix() const {
    return _coriolis;
  }
  /* @brief Controlled rows of C times the measured passive-joint velocities, so that
   * CoriolisMatrix() * dq + PassiveCoriolisEffort() is the Coriolis part of Bias(). */
  [[nodiscard]] Eigen::VectorXd const& PassiveCoriolisEffort() const {
    return _passiveCoriolisEffort;
  }

  [[nodiscard]] RobotModel const& Model() const {
    return *_model;
  }

 private:
  std::shared_ptr<RobotModel const> _model;
  struct ActuatorCache {
    explicit ActuatorCache(pinocchio::Model actuatorModel);
    pinocchio::Model model;
    pinocchio::Data data;
    Eigen::VectorXd q;
  };

  /* Copies, so that each workspace can carry its own gravity vector. */
  pinocchio::Model _pinModel;
  pinocchio::Data _data;
  std::optional<ActuatorCache> _actuator;
  Eigen::VectorXd _q;
  Eigen::VectorXd _v;
  Eigen::VectorXd _zeroAcceleration;
  Matrix6Xd _fullJacobian;
  Eigen::MatrixXd _massMatrix;
  Eigen::VectorXd _bias;
  Eigen::VectorXd _gravity;
  Eigen::VectorXd _actuatorGravity;
  /* Separate from _data so that computing C leaves the per-tick cache untouched. */
  pinocchio::Data _coriolisData;
  Eigen::MatrixXd _coriolis;
  Eigen::VectorXd _passiveCoriolisEffort;
};

} // namespace superdex::control
