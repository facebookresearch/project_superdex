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

// The 1 kHz update path must not allocate: counts heap allocations during DiffIk updates with
// collision and joint-coupling rows active, for both formulations, and during AccelerationQp
// active-set solves. It replaces glibc's malloc family, which is why it is a binary of its own.

#include "fr3_qp_captures.h"
#include "test_robots.h"

#include <superdex/control/acceleration_qp.h>
#include <superdex/control/collision_geometry.h>
#include <superdex/control/diff_ik.h>
#include <superdex/control/joint_trajectory_filter.h>
#include <superdex/control/pose_trajectory_filter.h>
#include <superdex/control/qp_capture.h>

#include <gtest/gtest.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer)
#define SUPERDEX_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define SUPERDEX_SANITIZED 1
#endif

/* Shared with the other tests of this binary. */
bool gCounting = false;
int64_t gAllocations = 0;

#if defined(__GLIBC__) && !defined(SUPERDEX_SANITIZED)
#define SUPERDEX_COUNTS_ALLOCATIONS 1

extern "C" {
void* __libc_malloc(size_t size);
void __libc_free(void* pointer);
void* __libc_calloc(size_t count, size_t size);
void* __libc_realloc(void* pointer, size_t size);
void* __libc_memalign(size_t alignment, size_t size);
}

namespace {
void Count() {
  if (gCounting) {
    ++gAllocations;
  }
}
} // namespace

extern "C" {
void* malloc(size_t size) {
  Count();
  return __libc_malloc(size);
}
void free(void* pointer) {
  __libc_free(pointer);
}
void* calloc(size_t count, size_t size) {
  Count();
  return __libc_calloc(count, size);
}
void* realloc(void* pointer, size_t size) {
  Count();
  return __libc_realloc(pointer, size);
}
void* memalign(size_t alignment, size_t size) {
  Count();
  return __libc_memalign(alignment, size);
}
void* aligned_alloc(size_t alignment, size_t size) {
  Count();
  return __libc_memalign(alignment, size);
}
int posix_memalign(void** out, size_t alignment, size_t size) {
  Count();
  void* const pointer = __libc_memalign(alignment, size);
  if (pointer == nullptr) {
    return ENOMEM;
  }
  *out = pointer;
  return 0;
}
}
#endif

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::CreateOrFail;
using test::MakeState;

#ifdef SUPERDEX_COUNTS_ALLOCATIONS
/* False when another allocator is linked, so this binary's malloc never runs. */
bool MallocIsCounted() {
  gAllocations = 0;
  gCounting = true;
  // volatile keeps the compiler from eliding the probe's malloc/free pair.
  void* volatile probe = std::malloc(16); // NOLINT(facebook-hte-Volatile)
  std::free(probe);
  gCounting = false;
  return gAllocations == 1;
}

/* Two balls on the flange (so body pairs share frame pairs), one on the passive finger, a world
 * ball where the target is and a world box below: every kind of pair the kernels and the
 * admission handle. */
DiffIkConfig CollisionIkConfig(DiffIkFormulation formulation, Eigen::Vector3d const& obstacle) {
  DiffIkConfig config;
  config.formulation = formulation;
  config.solveRate = 200.0;
  config.tasks = {{"flange", {1, 1, 1}, {1, 1, 1}, 20.0}};
  config.damping = 1e-6;
  config.jointLimits.margin = Eigen::Vector3d::Constant(0.1);
  config.jointLimits.couplings = {{1, 2, 3.9, 1.0, 0.0, 0.3, 1.0}};
  config.jerk.maxJerk = Eigen::Vector3d::Constant(400.0);
  config.jerk.maxAcceleration = Eigen::Vector3d::Constant(8.0);
  config.activeSetSolver = true;
  DiffIkCollisionConfig& collision = config.collision;
  collision.mode = DiffIkCollisionMode::Damper;
  collision.safetyDistance = 0.02;
  collision.influenceDistance = 0.1;
  collision.maxApproachSpeed = 0.5;
  collision.maxActivePairs = 4;
  collision.rowPerFramePair = true;
  collision.cullByFrameSpheres = true;
  collision.rowsAtMeasured = true;
  collision.fastApproachRows = true;
  collision.fastApproachDistance = 0.5;
  CollisionBody table{
      .name = "table",
      .frame = "world",
      .start = {0.0, 0.0, -0.6},
      .end = {0.0, 0.0, -0.6},
      .radius = 0.0};
  table.shape = CollisionShape::Box;
  table.halfExtents = {0.6, 0.6, 0.05};
  collision.geometry.bodies = {
      {.name = "ball", .frame = "flange", .radius = 0.03},
      {.name = "ball_tip", .frame = "flange", .start = {0.04, 0.0, 0.0}, .radius = 0.02},
      {.name = "finger", .frame = "finger", .end = {0.05, 0.0, 0.0}, .radius = 0.01},
      {.name = "obstacle", .frame = "world", .start = obstacle, .end = obstacle, .radius = 0.05},
      table};
  collision.geometry.pairs = {
      {"ball", "obstacle"},
      {"ball_tip", "obstacle"},
      {"finger", "obstacle"},
      {"ball", "table"},
      {"finger", "table"}};
  return config;
}

pinocchio::SE3 FlangePose(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& q) {
  ModelWorkspace workspace{model};
  EXPECT_EQ(workspace.Update(MakeState(q, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  return workspace.FramePose(*model->FindFrame("flange"));
}
#endif

class AllocationTest : public ::testing::TestWithParam<DiffIkFormulation> {};

TEST_P(AllocationTest, UpdatesWithCollisionRowsDoNotAllocate) {
#ifndef SUPERDEX_COUNTS_ALLOCATIONS
  // Sanitizer builds replace malloc, so there is nothing to count: pass rather than skip.
  SUCCEED() << "allocations are not counted in sanitizer builds";
#else
  if (!MallocIsCounted()) {
    GTEST_SKIP() << "malloc is not this binary's (another allocator is linked)";
  }
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  DiffIkConfig const config = CollisionIkConfig(GetParam(), FlangePose(model, goal).translation());
  std::string error;
  // The counter sees the library's own allocations: Create's (Eigen's included).
  gAllocations = 0;
  gCounting = true;
  auto ik = DiffIk::Create(model, config, error);
  gCounting = false;
  ASSERT_NE(ik, nullptr) << error;
  EXPECT_GT(gAllocations, 100);
  // The measured arm trails the command by a tick, with the finger moving, so the measured rows
  // and the passive columns take part.
  RobotState measured =
      MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.5);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  ASSERT_EQ(ik->SetTarget(0, FlangePose(model, goal)), Status::Ok);
  JointReference out;
  int32_t rowSolves = 0;
  int32_t farRows = 0;
  int64_t allocations = 0;
  for (int tick = 0; tick < 1500; ++tick) {
    measured.time = tick * 1e-3;
    measured.qPassive[0] = 0.5 * std::sin(measured.time);
    gAllocations = 0;
    gCounting = tick >= 10;
    Status const status = ik->Update(measured, out);
    gCounting = false;
    ASSERT_EQ(status, Status::Ok) << "tick " << tick;
    allocations += gAllocations;
    DiffIkCollisionDiagnostics const& collision = ik->Diagnostics().collision;
    rowSolves += collision.activePairs > 0 ? 1 : 0;
    farRows += collision.fastApproachPairs;
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  EXPECT_EQ(allocations, 0);
  EXPECT_GT(rowSolves, 50);
  EXPECT_GT(farRows, 0);
#endif
}

INSTANTIATE_TEST_SUITE_P(
    BothFormulations,
    AllocationTest,
    ::testing::Values(DiffIkFormulation::Velocity, DiffIkFormulation::Jerk));

TEST(AccelerationQpAllocationTest, ActiveSetSolvesDoNotAllocate) {
#ifndef SUPERDEX_COUNTS_ALLOCATIONS
  SUCCEED() << "allocations are not counted in sanitizer builds";
#else
  if (!MallocIsCounted()) {
    GTEST_SKIP() << "malloc is not this binary's (another allocator is linked)";
  }
  for (std::string_view const record : kFr3FailedCaptures) {
    std::string error;
    std::optional<QpCapture> capture = DeserializeQpCapture(record, error);
    ASSERT_TRUE(capture.has_value()) << error;
    capture->config.activeSetSolver = true;
    AccelerationQp qp;
    ASSERT_EQ(qp.Configure(capture->config), Status::Ok);
    QpOutput output{capture->config.dimensions};
    gAllocations = 0;
    gCounting = true;
    Status const status = qp.Step(capture->input, output);
    gCounting = false;
    EXPECT_EQ(status, Status::Ok);
    EXPECT_EQ(gAllocations, 0);
  }
#endif
}

// The stop point of a moving joint or pose reference is computed without allocating, as a
// controller step needs.
TEST(TrajectoryFilterAllocationTest, StopPointsDoNotAllocate) {
#ifndef SUPERDEX_COUNTS_ALLOCATIONS
  SUCCEED() << "allocations are not counted in sanitizer builds";
#else
  if (!MallocIsCounted()) {
    GTEST_SKIP() << "malloc is not this binary's (another allocator is linked)";
  }
  JointTrajectoryFilterConfig config;
  config.maxVelocity = Eigen::VectorXd::Constant(7, 2.8);
  config.maxAcceleration = Eigen::VectorXd::Constant(7, 5.4);
  config.maxJerk = Eigen::VectorXd::Constant(7, 108.0);
  auto joints = JointTrajectoryFilter::Create(config);
  ASSERT_NE(joints, nullptr);
  joints->Reset(
      {Eigen::VectorXd::Zero(7), Eigen::VectorXd::Constant(7, 1.0), Eigen::VectorXd::Zero(7), {}},
      0.0);
  auto pose = PoseTrajectoryFilter::Create(PoseTrajectoryFilterConfig{});
  ASSERT_NE(pose, nullptr);
  FrameReference moving;
  moving.twist << 0.3, 0.0, 0.1, 0.0, 0.5, 0.0;
  pose->Reset(moving, 0.0);
  Eigen::VectorXd stop = Eigen::VectorXd::Zero(7);
  pinocchio::SE3 stopPose;
  gAllocations = 0;
  gCounting = true;
  Status const jointStatus = joints->StopPosition(0.01, stop);
  Status const poseStatus = pose->StopPose(0.01, stopPose);
  gCounting = false;
  EXPECT_EQ(jointStatus, Status::Ok);
  EXPECT_EQ(poseStatus, Status::Ok);
  EXPECT_EQ(gAllocations, 0);
#endif
}

} // namespace
} // namespace superdex::control
