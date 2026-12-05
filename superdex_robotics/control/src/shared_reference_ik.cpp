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

#include <superdex/control/jerk_diff_ik.h>
#include <superdex/control/shared_reference_ik.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <variant>

namespace superdex::control {

struct SharedReferenceIk::Impl {
  SharedReferenceChannel* channel = nullptr;
  std::shared_ptr<RobotModel const> model;
  std::unique_ptr<IkReferenceGenerator> ik;
  std::unique_ptr<SharedReferencePublisher> publisher;
  std::vector<SharedReferenceIkArm> arms;
  int64_t epochNs = 0;
  int64_t (*clock)() = nullptr;
  bool started = false;
  SharedReferenceIkDiagnostics diagnostics;

  /* Per arm, its newest report, and the measured position of its last one not lost. */
  std::array<SharedArmState, kSharedReferenceMaxArms> states{};
  std::array<SharedJointArray, kSharedReferenceMaxArms> lastPositions{};
  /* Per arm, the newest goal set before the first solve, applied once the IK starts. */
  struct Goal {
    bool set = false;
    pinocchio::SE3 pose = pinocchio::SE3::Identity();
  };
  std::array<Goal, kSharedReferenceMaxArms> goals{};
  /* Full-model scratch: predicted reference (q, v, a) at startNs, the IK's own command state there,
   * and the measured state predicted to startNs. */
  Eigen::VectorXd position;
  Eigen::VectorXd velocity;
  Eigen::VectorXd acceleration;
  Eigen::VectorXd commandPosition;
  Eigen::VectorXd commandVelocity;
  Eigen::VectorXd commandAcceleration;
  /* Per controlled joint, whether it belongs to a frozen arm. */
  Eigen::Array<bool, Eigen::Dynamic, 1> locked;
  RobotState measured;
  /* The state the IK is reset at, sized like measured. */
  RobotState restart;
  JointReference reference;
  std::array<SharedSegment, kSharedReferenceMaxArms> segments{};

  [[nodiscard]] double Seconds(int64_t ns) const {
    return static_cast<double>(ns - epochNs) * 1e-9;
  }

  [[nodiscard]] int32_t Joints(size_t arm) const {
    return channel->Layout().joints[arm];
  }

  /* The measured state predicted to startNs: each arm's newest report (or, for an arm without
   * one, its command), the passive joints from their sample. */
  void PredictMeasured(
      int64_t startNs,
      Eigen::Ref<Eigen::VectorXd const> passivePosition,
      Eigen::Ref<Eigen::VectorXd const> passiveVelocity,
      int64_t passiveNs) {
    for (size_t arm = 0; arm < arms.size(); ++arm) {
      SharedArmState const& state = states[arm];
      auto const first = static_cast<Eigen::Index>(arms[arm].firstJoint);
      bool const reported = diagnostics.links[arm] != SharedArmLink::Lost;
      double const tau = static_cast<double>(startNs - state.tickNs) * 1e-9;
      for (int32_t joint = 0; joint < Joints(arm); ++joint) {
        auto const j = static_cast<size_t>(joint);
        Eigen::Index const index = first + joint;
        if (reported) {
          double const a = state.referenceAcceleration[j];
          measured.q[index] = state.position[j] + tau * (state.velocity[j] + tau * a / 2.0);
          measured.dq[index] = state.velocity[j] + tau * a;
        } else {
          measured.q[index] = position[index];
          measured.dq[index] = 0.0;
        }
      }
    }
    double const tau = static_cast<double>(startNs - passiveNs) * 1e-9;
    measured.qPassive = passivePosition + tau * passiveVelocity;
    measured.dqPassive = passiveVelocity;
    measured.time = Seconds(startNs);
  }
};

std::unique_ptr<SharedReferenceIk> SharedReferenceIk::Create(
    ControllerSetup const& setup,
    std::vector<SharedReferenceIkArm> const& arms,
    SharedReferenceChannel& channel,
    SharedReferencePublisherConfig const& publisherConfig,
    int64_t epochNs,
    std::string& error) {
  auto const* spec = std::get_if<JointSpaceControllerConfig>(&setup.spec.controller);
  if (spec == nullptr || !spec->ik || spec->ik->ik.formulation != DiffIkFormulation::Jerk) {
    error = "the shared IK needs a joint-space spec with a jerk-formulation ik";
    return nullptr;
  }
  if (static_cast<int32_t>(arms.size()) != channel.Layout().arms) {
    error = "the shared IK needs one arm per channel arm";
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->model = CreateRobotModel(setup, error);
  if (impl->model == nullptr) {
    return nullptr;
  }
  ControllerBinding const& binding = setup.binding;
  JointSpaceIkConfig config = *spec->ik;
  BindIkTasks(config, binding.taskFrames);
  config.targetFilterFrames = binding.taskFilterFrames;
  if (config.ik.collision.mode != DiffIkCollisionMode::Off) {
    if (!binding.collisionGeometry) {
      error = "the spec's IK keeps bodies apart but the binding has no collision geometry";
      return nullptr;
    }
    config.ik.collision.geometry = *binding.collisionGeometry;
  }
  if (std::abs(1e9 / config.ik.solveRate - static_cast<double>(channel.Layout().periodNs)) > 1.0) {
    error = "the shared IK's solve rate must match the channel's period";
    return nullptr;
  }
  if (std::isfinite(config.ik.jerk.reanchorThreshold)) {
    error = "the shared IK cannot re-anchor (reanchor_threshold must be unset)";
    return nullptr;
  }
  int32_t const controlled = impl->model->ControlledCount();
  std::vector<char> used(static_cast<size_t>(controlled), 0);
  std::vector<char> tasks(config.ik.tasks.size(), 0);
  for (size_t arm = 0; arm < arms.size(); ++arm) {
    int32_t const joints = channel.Layout().joints[arm];
    SharedReferenceIkArm const& share = arms[arm];
    if (share.firstJoint < 0 || share.firstJoint + joints > controlled || share.task < 0 ||
        share.task >= static_cast<int32_t>(tasks.size()) ||
        std::exchange(tasks[static_cast<size_t>(share.task)], 1) != 0) {
      error = "shared IK arm " + std::to_string(arm) +
          " does not fit the model's joints, or its task is missing or another arm's";
      return nullptr;
    }
    for (int32_t joint = share.firstJoint; joint < share.firstJoint + joints; ++joint) {
      if (std::exchange(used[static_cast<size_t>(joint)], 1) != 0) {
        error = "shared IK arms share a joint";
        return nullptr;
      }
    }
  }
  if (std::ranges::find(used, 0) != used.end()) {
    error = "the shared IK's arms must cover every controlled joint";
    return nullptr;
  }
  impl->ik = IkReferenceGenerator::Create(impl->model, config, error);
  if (impl->ik == nullptr) {
    return nullptr;
  }
  impl->publisher = SharedReferencePublisher::Create(channel, publisherConfig, error);
  if (impl->publisher == nullptr) {
    return nullptr;
  }
  impl->channel = &channel;
  impl->arms = arms;
  impl->epochNs = epochNs;
  impl->clock = publisherConfig.clock;
  Eigen::Index const passive = impl->model->PassiveCount();
  impl->position.setZero(controlled);
  impl->velocity.setZero(controlled);
  impl->acceleration.setZero(controlled);
  impl->commandPosition.setZero(controlled);
  impl->commandVelocity.setZero(controlled);
  impl->commandAcceleration.setZero(controlled);
  impl->locked.setConstant(controlled, false);
  impl->measured.q.setZero(controlled);
  impl->measured.dq.setZero(controlled);
  impl->measured.qPassive.setZero(passive);
  impl->measured.dqPassive.setZero(passive);
  impl->restart = impl->measured;
  impl->reference = {
      .position = Eigen::VectorXd::Zero(controlled),
      .velocity = Eigen::VectorXd::Zero(controlled),
      .acceleration = Eigen::VectorXd::Zero(controlled),
      .trajectoryId = {}};
  impl->diagnostics.links.fill(SharedArmLink::Lost);
  impl->publisher->BeginSession(impl->clock());
  return std::unique_ptr<SharedReferenceIk>(new SharedReferenceIk(std::move(impl)));
}

SharedReferenceIk::SharedReferenceIk(std::unique_ptr<Impl> impl) : _impl{std::move(impl)} {}

SharedReferenceIk::~SharedReferenceIk() = default;

Status SharedReferenceIk::SetTaskGoal(int32_t arm, pinocchio::SE3 const& pose, int64_t nowNs) {
  Impl& impl = *_impl;
  if (arm < 0 || arm >= static_cast<int32_t>(impl.arms.size())) {
    return Status::InvalidGoal;
  }
  Status const status =
      impl.ik->SetTaskGoal(impl.arms[static_cast<size_t>(arm)].task, pose, impl.Seconds(nowNs));
  if (status == Status::Ok && !impl.started) {
    impl.goals[static_cast<size_t>(arm)] = {.set = true, .pose = pose};
  }
  return status;
}

Status SharedReferenceIk::Step(
    int64_t startNs,
    Eigen::Ref<Eigen::VectorXd const> passivePosition,
    Eigen::Ref<Eigen::VectorXd const> passiveVelocity,
    int64_t passiveNs) {
  Impl& impl = *_impl;
  if (passivePosition.size() != impl.measured.qPassive.size() ||
      passiveVelocity.size() != impl.measured.dqPassive.size()) {
    return Status::InvalidState;
  }
  ++impl.diagnostics.steps;
  int64_t const nowNs = impl.clock();
  bool chained = true;
  bool holding = true;
  for (size_t arm = 0; arm < impl.arms.size(); ++arm) {
    auto const first = static_cast<Eigen::Index>(impl.arms[arm].firstJoint);
    Eigen::Index const joints = impl.Joints(arm);
    SharedArmLink const link = impl.publisher->Predict(
        static_cast<int32_t>(arm),
        startNs,
        nowNs,
        impl.position.segment(first, joints),
        impl.velocity.segment(first, joints),
        impl.acceleration.segment(first, joints),
        impl.states[arm]);
    impl.diagnostics.links[arm] = link;
    if (link != SharedArmLink::Lost) {
      impl.lastPositions[arm] = impl.states[arm].position;
    }
    chained = chained && link == SharedArmLink::Chained;
    holding = holding && link == SharedArmLink::Resync &&
        impl.states[arm].mode == static_cast<int32_t>(SharedReferenceFollower::Mode::Holding);
  }

  if (!impl.started) {
    if (!holding) {
      ++impl.diagnostics.waiting;
      return Status::Ok;
    }
    impl.PredictMeasured(startNs, passivePosition, passiveVelocity, passiveNs);
    impl.restart = impl.measured;
    impl.restart.q = impl.position;
    impl.restart.dq.setZero();
    if (Status const status = impl.ik->Reset(impl.restart); status != Status::Ok) {
      return status;
    }
    impl.started = true;
    for (size_t arm = 0; arm < impl.arms.size(); ++arm) {
      if (std::exchange(impl.goals[arm].set, false)) {
        (void)impl.ik->SetTaskGoal(
            impl.arms[arm].task, impl.goals[arm].pose, impl.Seconds(startNs));
      }
    }
  } else if (!chained) {
    // The arms that follow the last segment continue the IK's own command state; the others
    // restart from where they will be, or freeze where they last reported.
    JerkSegment const& current = impl.ik->Ik().Jerk()->Segment();
    SampleJerkSegment(
        current,
        impl.Seconds(startNs) - current.time,
        impl.commandPosition,
        impl.commandVelocity,
        impl.commandAcceleration);
    impl.locked.setConstant(false);
    for (size_t arm = 0; arm < impl.arms.size(); ++arm) {
      auto const first = static_cast<Eigen::Index>(impl.arms[arm].firstJoint);
      Eigen::Index const joints = impl.Joints(arm);
      switch (impl.diagnostics.links[arm]) {
        case SharedArmLink::Chained:
          impl.position.segment(first, joints) = impl.commandPosition.segment(first, joints);
          impl.velocity.segment(first, joints) = impl.commandVelocity.segment(first, joints);
          impl.acceleration.segment(first, joints) =
              impl.commandAcceleration.segment(first, joints);
          break;
        case SharedArmLink::Resync:
          break;
        case SharedArmLink::Wait:
        case SharedArmLink::Lost:
          for (Eigen::Index joint = 0; joint < joints; ++joint) {
            impl.position[first + joint] = impl.lastPositions[arm][static_cast<size_t>(joint)];
          }
          impl.velocity.segment(first, joints).setZero();
          impl.acceleration.segment(first, joints).setZero();
          impl.locked.segment(first, joints).setConstant(true);
          break;
      }
    }
    if (Status const status =
            impl.ik->RestartCommand(impl.position, impl.velocity, impl.acceleration, impl.locked);
        status != Status::Ok) {
      return status;
    }
    ++impl.diagnostics.restarts;
  }

  impl.PredictMeasured(startNs, passivePosition, passiveVelocity, passiveNs);
  auto const begin = std::chrono::steady_clock::now();
  Status const status = impl.ik->Update(impl.measured, impl.reference);
  impl.diagnostics.solveSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  if (status != Status::Ok) {
    return status;
  }
  ++impl.diagnostics.solves;
  if (impl.ik->IkStatus() != Status::Ok) {
    ++impl.diagnostics.infeasibleSolves;
  }

  JerkSegment const& solved = impl.ik->Ik().Jerk()->Segment();
  DiffIkJerkConfig const& limits = impl.ik->Config().ik.jerk;
  int64_t const periodNs = impl.channel->Layout().periodNs;
  auto const published = [&](size_t arm) {
    SharedArmLink const link = impl.diagnostics.links[arm];
    return link == SharedArmLink::Chained || link == SharedArmLink::Resync;
  };
  for (size_t arm = 0; arm < impl.arms.size(); ++arm) {
    auto const first = static_cast<Eigen::Index>(impl.arms[arm].firstJoint);
    Eigen::Index const joints = impl.Joints(arm);
    if (published(arm) &&
        BuildSharedSegment(
            solved.position.segment(first, joints),
            solved.velocity.segment(first, joints),
            solved.acceleration.segment(first, joints),
            solved.jerk.segment(first, joints),
            startNs,
            periodNs,
            limits.maxAcceleration.segment(first, joints),
            limits.maxJerk.segment(first, joints),
            impl.segments[arm]) != Status::Ok) {
      ++impl.diagnostics.buildFailures;
      return Status::Ok;
    }
  }
  int64_t const stagedNs = impl.clock();
  for (size_t arm = 0; arm < impl.arms.size(); ++arm) {
    if (published(arm)) {
      impl.publisher->Stage(static_cast<int32_t>(arm), impl.segments[arm], stagedNs);
    }
  }
  impl.publisher->Commit();
  return Status::Ok;
}

IkReferenceGenerator const& SharedReferenceIk::Ik() const {
  return *_impl->ik;
}

RobotModel const& SharedReferenceIk::Model() const {
  return *_impl->model;
}

SharedReferencePublisher const& SharedReferenceIk::Publisher() const {
  return *_impl->publisher;
}

SharedReferenceIkDiagnostics const& SharedReferenceIk::Diagnostics() const {
  return _impl->diagnostics;
}

SharedArmState const& SharedReferenceIk::ArmState(int32_t arm) const {
  return _impl->states.at(static_cast<size_t>(arm));
}

} // namespace superdex::control
