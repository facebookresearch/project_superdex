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

#include <superdex/control/ik_reference.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

namespace superdex::control {
namespace {

/* Whether every value of a seeded task reference is finite. */
bool IsFinite(FrameReference const& reference) {
  return reference.pose.translation().allFinite() && reference.pose.rotation().allFinite() &&
      reference.twist.allFinite() && reference.acceleration.allFinite();
}

} // namespace

void BindIkTasks(JointSpaceIkConfig& config, std::vector<std::string> const& frames) {
  DiffIkTaskConfig const shared = config.ik.tasks.empty() ? DiffIkTaskConfig{} : config.ik.tasks[0];
  config.ik.tasks.clear();
  for (std::string const& frame : frames) {
    DiffIkTaskConfig& task = config.ik.tasks.emplace_back(shared);
    task.frame = frame;
  }
}

struct IkReferenceGenerator::Impl {
  JointSpaceIkConfig config;
  std::unique_ptr<DiffIk> ik;
  /* One per task when config.targetFilter is set, with its last sample. */
  std::vector<std::unique_ptr<PoseTrajectoryFilter>> filters;
  std::vector<FrameReference> filtered;
  /* The low-passed reference velocity, primed from the first reference after a reset. */
  Eigen::VectorXd shapedVelocity;
  double lastTime = 0.0;
  bool primed = false;
  Status ikStatus = Status::Ok;
  /* The posture target's move from the configuration at reset (postureTargetSpeed), which waits
   * for a goal postureEngageDistance from the task poses at reset. */
  Eigen::VectorXd postureFrom;
  Eigen::VectorXd postureNow;
  double postureStart = 0.0;
  double postureDuration = 0.0;
  bool postureWaiting = false;
  std::vector<Eigen::Vector3d> resetPositions;

  /* Starts pursuing the posture target from postureFrom at time: at once, or along its move. */
  void EngagePosture(double time) {
    postureWaiting = false;
    double const largest = (config.postureTarget - postureFrom).cwiseAbs().maxCoeff();
    if (config.postureTargetSpeed > 0.0 && largest > 0.0) {
      // A quintic's peak speed is 15/8 of its mean.
      postureStart = time;
      postureDuration = 1.875 * largest / config.postureTargetSpeed;
      MovePostureTarget(time);
    } else {
      // Cannot fail: Create checked the target.
      (void)ik->SetPostureTarget(config.postureTarget);
    }
  }

  /* Engages the posture once the goal for a task is postureEngageDistance from its pose at reset.
   */
  void CheckPostureEngage(int32_t task, pinocchio::SE3 const& goal, double time) {
    if (postureWaiting && task >= 0 && static_cast<size_t>(task) < resetPositions.size() &&
        (goal.translation() - resetPositions[task]).norm() >= config.postureEngageDistance) {
      EngagePosture(time);
    }
  }

  /* Sets the pursued posture target along its move at time; cannot fail (sizes checked). */
  void MovePostureTarget(double time) {
    if (postureDuration <= 0.0) {
      return;
    }
    double const x = std::clamp((time - postureStart) / postureDuration, 0.0, 1.0);
    double const s = x * x * x * (10.0 + x * (-15.0 + 6.0 * x));
    postureNow = postureFrom + s * (config.postureTarget - postureFrom);
    (void)ik->SetPostureTarget(postureNow);
    if (x >= 1.0) {
      postureDuration = 0.0;
    }
  }

  Status SampleFilters(double time) {
    if (ik == nullptr || filters.size() != filtered.size()) {
      return Status::InvalidConfig;
    }
    for (size_t task = 0; task < filters.size(); ++task) {
      filters.at(task)->Sample(time, filtered.at(task));
      // Cannot fail: the filter's samples are valid poses with finite twists.
      Status const status = ik->SetTarget(
          static_cast<int32_t>(task),
          filtered.at(task).pose,
          filtered.at(task).twist,
          filtered[task].acceleration);
      if (status != Status::Ok) {
        return status;
      }
    }
    return Status::Ok;
  }

  /* Low-passes out.velocity in place and replaces out.acceleration with its derivative. */
  void ShapeVelocity(double time, JointReference& out) {
    if (!primed) {
      shapedVelocity = out.velocity;
      lastTime = time;
      primed = true;
    }
    double const dt = time - lastTime;
    if (dt > 0.0) {
      double const gain =
          1.0 - std::exp(-2.0 * std::numbers::pi * config.referenceVelocityCutoff * dt);
      out.acceleration = gain / dt * (out.velocity - shapedVelocity);
      shapedVelocity += gain * (out.velocity - shapedVelocity);
    } else {
      out.acceleration.setZero();
    }
    out.velocity = shapedVelocity;
    lastTime = time;
  }
};

std::unique_ptr<IkReferenceGenerator> IkReferenceGenerator::Create(
    std::shared_ptr<RobotModel const> model,
    JointSpaceIkConfig const& config,
    std::string& error) {
  if (model == nullptr) {
    error = "IkReferenceGenerator needs a robot model";
    return nullptr;
  }
  if (!std::isfinite(config.referenceVelocityCutoff) || config.referenceVelocityCutoff < 0.0) {
    error = "ik reference_velocity_cutoff must be finite and nonnegative";
    return nullptr;
  }
  if (config.ik.formulation == DiffIkFormulation::Jerk && config.referenceVelocityCutoff > 0.0) {
    error =
        "ik reference_velocity_cutoff must be 0 with the jerk formulation, whose reference is "
        "already the trajectory the solve checked";
    return nullptr;
  }
  if (config.postureTarget.size() != 0 &&
      (config.postureTarget.size() != model->ControlledCount() ||
       !config.postureTarget.allFinite())) {
    error = "ik posture target must be empty or one finite value per controlled joint";
    return nullptr;
  }
  if (!std::isfinite(config.postureTargetSpeed) || config.postureTargetSpeed < 0.0 ||
      !std::isfinite(config.postureEngageDistance) || config.postureEngageDistance < 0.0) {
    error = "ik posture target_speed and engage_distance must be finite and nonnegative";
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->config = config;
  impl->shapedVelocity.setZero(model->ControlledCount());
  impl->postureFrom.setZero(model->ControlledCount());
  impl->postureNow.setZero(model->ControlledCount());
  impl->resetPositions.resize(config.ik.tasks.size(), Eigen::Vector3d::Zero());
  impl->ik = DiffIk::Create(std::move(model), config.ik, error);
  if (impl->ik == nullptr) {
    return nullptr;
  }
  if (!config.targetFilterFrames.empty() &&
      config.targetFilterFrames.size() != config.ik.tasks.size()) {
    error = "ik target filter frames must be empty or one per IK task";
    return nullptr;
  }
  if (config.targetFilter) {
    for (size_t task = 0; task < config.ik.tasks.size(); ++task) {
      impl->filters.push_back(
          config.targetFilterFrames.empty()
              ? PoseTrajectoryFilter::Create(*config.targetFilter)
              : PoseTrajectoryFilter::Create(
                    *config.targetFilter, config.targetFilterFrames[task]));
      if (impl->filters.back() == nullptr) {
        error =
            "ik target_filter limits must be finite and positive, and its filter frames rotations";
        return nullptr;
      }
    }
    impl->filtered.resize(impl->filters.size());
  }
  return std::unique_ptr<IkReferenceGenerator>(new IkReferenceGenerator(std::move(impl)));
}

IkReferenceGenerator::IkReferenceGenerator(std::unique_ptr<Impl> impl) : _impl(std::move(impl)) {}

IkReferenceGenerator::~IkReferenceGenerator() = default;

Status IkReferenceGenerator::Reset(RobotState const& measured) {
  return Reset(measured, ReferenceSeed{});
}

Status IkReferenceGenerator::Reset(RobotState const& measured, ReferenceSeed const& seed) {
  Impl& impl = *_impl;
  if (impl.ik == nullptr || impl.filters.size() != impl.filtered.size()) {
    return Status::InvalidConfig;
  }
  bool const moving = seed.velocity.size() != 0;
  if ((!moving && seed.acceleration.size() != 0) ||
      (!seed.tasks.empty() && seed.tasks.size() != impl.filters.size()) ||
      !std::all_of(seed.tasks.begin(), seed.tasks.end(), IsFinite)) {
    return Status::InvalidState;
  }
  Status const reset = moving
      ? impl.ik->Reset(
            measured,
            seed.velocity,
            seed.acceleration.size() != 0 ? seed.acceleration
                                          : Eigen::VectorXd::Zero(seed.velocity.size()))
      : impl.ik->Reset(measured);
  if (reset != Status::Ok) {
    return reset;
  }
  impl.postureDuration = 0.0;
  impl.postureWaiting = false;
  for (size_t task = 0; task < impl.resetPositions.size(); ++task) {
    impl.resetPositions[task] = impl.ik->TaskPose(static_cast<int32_t>(task)).translation();
  }
  if (impl.config.postureTarget.size() != 0) {
    impl.postureFrom = measured.q;
    if (impl.config.postureEngageDistance > 0.0) {
      // The IK pursues the configuration at reset until a goal engages the target.
      impl.postureWaiting = true;
    } else {
      impl.EngagePosture(measured.time);
    }
  }
  for (size_t task = 0; task < impl.filters.size(); ++task) {
    FrameReference initial;
    if (seed.tasks.empty()) {
      initial.pose = impl.ik->TaskPose(static_cast<int32_t>(task));
    } else {
      initial = seed.tasks[task];
    }
    impl.filters.at(task)->Reset(initial, measured.time);
  }
  // A moving reset primes the velocity low-pass at the seeded velocity.
  impl.primed = moving;
  if (moving) {
    impl.shapedVelocity = seed.velocity;
    impl.lastTime = measured.time;
  }
  impl.ikStatus = Status::Ok;
  return Status::Ok;
}

Status IkReferenceGenerator::SetTaskGoal(int32_t task, pinocchio::SE3 const& pose, double time) {
  Impl& impl = *_impl;
  if (impl.ik == nullptr) {
    return Status::InvalidConfig;
  }
  if (impl.filters.empty()) {
    Status const status = impl.ik->SetTarget(task, pose);
    if (status == Status::Ok) {
      impl.CheckPostureEngage(task, pose, time);
    }
    return status;
  }
  if (task < 0 || task >= impl.ik->TaskCount()) {
    return Status::InvalidGoal;
  }
  Status const status = impl.filters.at(task)->SetGoal(pose, time);
  if (status == Status::Ok) {
    impl.CheckPostureEngage(task, pose, time);
  }
  return status;
}

Status IkReferenceGenerator::SetPostureTarget(Eigen::VectorXd const& position) {
  if (_impl->ik == nullptr) {
    return Status::InvalidConfig;
  }
  return _impl->ik->SetPostureTarget(position);
}

Status IkReferenceGenerator::SetGain(double gain) {
  Impl& impl = *_impl;
  if (impl.ik == nullptr) {
    return Status::InvalidConfig;
  }
  Status const status = impl.ik->SetGain(gain);
  if (status == Status::Ok) {
    for (DiffIkTaskConfig& task : impl.config.ik.tasks) {
      task.gain = gain;
    }
  }
  return status;
}

Status IkReferenceGenerator::RestartCommand(
    Eigen::VectorXd const& position,
    Eigen::VectorXd const& velocity,
    Eigen::VectorXd const& acceleration,
    Eigen::Array<bool, Eigen::Dynamic, 1> const& locked) {
  return _impl->ik == nullptr ? Status::InvalidConfig
                              : _impl->ik->RestartCommand(position, velocity, acceleration, locked);
}

Status IkReferenceGenerator::Update(RobotState const& measured, JointReference& out) {
  Impl& impl = *_impl;
  if (Status const status = impl.SampleFilters(measured.time); status != Status::Ok) {
    return status;
  }
  if (impl.ik == nullptr) {
    return Status::InvalidConfig;
  }
  impl.MovePostureTarget(measured.time);
  impl.ikStatus = impl.ik->Update(measured, out);
  if (impl.ikStatus == Status::InvalidState) {
    return Status::InvalidState;
  }
  if (impl.config.referenceVelocityCutoff > 0.0) {
    impl.ShapeVelocity(measured.time, out);
  }
  return Status::Ok;
}

Status IkReferenceGenerator::IkStatus() const {
  return _impl->ikStatus;
}

FrameReference const* IkReferenceGenerator::FilteredTaskReference(int32_t task) const {
  Impl const& impl = *_impl;
  return task >= 0 && static_cast<size_t>(task) < impl.filtered.size() ? &impl.filtered[task]
                                                                       : nullptr;
}

PosePlanRecord const* IkReferenceGenerator::TaskPlan(int32_t task) const {
  Impl const& impl = *_impl;
  return task >= 0 && static_cast<size_t>(task) < impl.filters.size()
      ? &impl.filters[task]->ActivePlan()
      : nullptr;
}

DiffIk const& IkReferenceGenerator::Ik() const {
  return *_impl->ik;
}

JointSpaceIkConfig const& IkReferenceGenerator::Config() const {
  return _impl->config;
}

} // namespace superdex::control
