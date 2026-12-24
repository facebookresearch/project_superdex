/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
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

// Portions adapted from PolicyIK (https://arxiv.org/abs/2611.05372, commit 22f3a5c),
// simulation/policyik_sim/tasks/sampling.py (PoolPoseCommand), mdp.py (tolerance_error_state) and
// metrics.py, licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0).
// PolicyIK builds on openarm_isaac_lab (https://github.com/enactic/openarm_isaac_lab, commit
// bad82e23), also licensed under the Apache License, Version 2.0.
// openarm_isaac_lab: Copyright 2025 Enactic, Inc.
// Modified by Meta Platforms, Inc. and affiliates.

#include "pose_components.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/params.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/tasks/pose_pool.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <mochi_core/utils/log.h>
#include <mochi_core/utils/quaternion_utils.h>
#include <mochi_core/utils/transform_rt.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace pose {
namespace {

/* pose_command's params (see pose_components.h). */
struct PoseCommandParams {
  std::string frame;
  std::optional<std::vector<std::array<double, 7>>> goals;
  std::optional<std::string> pool;
  std::optional<std::string> poolFnv1a64;
  std::array<double, 2> periodS{4.0, 4.0};
  double strictM = 0.001;
  double strictDeg = 0.2;
  double coarseM = 0.01;
  double coarseDeg = 2.0;
  double windowS = 1.0;
  double keypointSize = 0.30;
  double historyScale = 20.0;
  std::optional<int> firstColumn;
  std::string order{"random"};
  std::optional<double> goalJointMargin;
  std::optional<std::string> goalJoints;
  std::optional<std::string> goalJointsFnv1a64;
  std::optional<std::string> goalBank;
  std::optional<std::string> goalBanks;
  std::optional<std::string> rowKey;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::PoseCommandParams)
  MOCHI_FIELD(frame)
  MOCHI_FIELD(goals)
  MOCHI_FIELD(pool)
  MOCHI_FIELD(poolFnv1a64)
  MOCHI_FIELD(periodS)
  MOCHI_FIELD(strictM)
  MOCHI_FIELD(strictDeg)
  MOCHI_FIELD(coarseM)
  MOCHI_FIELD(coarseDeg)
  MOCHI_FIELD(windowS)
  MOCHI_FIELD(keypointSize)
  MOCHI_FIELD(historyScale)
  MOCHI_FIELD(firstColumn)
  MOCHI_FIELD(order)
  MOCHI_FIELD(goalJointMargin)
  MOCHI_FIELD(goalJoints)
  MOCHI_FIELD(goalJointsFnv1a64)
  MOCHI_FIELD(goalBank)
  MOCHI_FIELD(goalBanks)
  MOCHI_FIELD(rowKey)
  MOCHI_STRUCT_END()
};

/* joint_pool_reset's params (see pose_components.h). */
struct JointPoolResetParams {
  std::string joints;
  std::string pool;
  std::optional<std::string> poolFnv1a64;
  std::optional<int> firstColumn;
  std::string order{"random"};
  std::optional<std::string> rowKey;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::JointPoolResetParams)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(pool)
  MOCHI_FIELD(poolFnv1a64)
  MOCHI_FIELD(firstColumn)
  MOCHI_FIELD(order)
  MOCHI_FIELD(rowKey)
  MOCHI_STRUCT_END()
};

/* pose_pool_objects's params (see pose_components.h). */
struct PosePoolObjectsParams {
  std::string pool;
  std::optional<std::string> poolFnv1a64;
  std::optional<int> firstColumn;
  std::string order{"random"};
  std::optional<std::string> rowKey;
  std::vector<std::string> objects;
  std::optional<std::array<double, 3>> park;
  std::optional<std::string> activeLimitGlobal;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::PosePoolObjectsParams)
  MOCHI_FIELD(pool)
  MOCHI_FIELD(poolFnv1a64)
  MOCHI_FIELD(firstColumn)
  MOCHI_FIELD(order)
  MOCHI_FIELD(rowKey)
  MOCHI_FIELD(objects)
  MOCHI_FIELD(park)
  MOCHI_FIELD(activeLimitGlobal)
  MOCHI_STRUCT_END()
};

/* pose_pool_path's params (see pose_components.h). */
struct PosePoolPathParams {
  std::string joints;
  std::string paths;
  std::optional<std::string> pathsFnv1a64;
  std::string order{"random"};
  std::optional<std::string> rowKey;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::PosePoolPathParams)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(paths)
  MOCHI_FIELD(pathsFnv1a64)
  MOCHI_FIELD(order)
  MOCHI_FIELD(rowKey)
  MOCHI_STRUCT_END()
};

/* pose_trajectory's params (see pose_components.h). */
struct PoseTrajectoryParams {
  std::string frame;
  std::string samples;
  std::optional<std::string> samplesFnv1a64;
  std::string segments;
  std::optional<std::string> segmentsFnv1a64;
  std::string order{"random"};
  std::optional<std::string> joints;
  double rewardRotationM = 0.0;
  bool causal = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::PoseTrajectoryParams)
  MOCHI_FIELD(frame)
  MOCHI_FIELD(samples)
  MOCHI_FIELD(samplesFnv1a64)
  MOCHI_FIELD(segments)
  MOCHI_FIELD(segmentsFnv1a64)
  MOCHI_FIELD(order)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(rewardRotationM)
  MOCHI_FIELD(causal)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace pose

namespace {

using Range = std::array<double, 2>;

constexpr double kDegree = std::numbers::pi / 180.0;

/* The angle between rotations a and b (xyzw) [rad], in [0, pi]: 2 atan2(|v|, |w|) of a^-1 b,
   which keeps its precision near 0, where a 0.2 degree tolerance lives (an acos of the dot
   product would not). */
double AngleBetween(std::array<double, 4> const& a, std::array<double, 4> const& b) {
  // The vector part and scalar of conj(a) * b.
  double const w = a[3] * b[3] + a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  double const x = a[3] * b[0] - a[0] * b[3] - a[1] * b[2] + a[2] * b[1];
  double const y = a[3] * b[1] - a[1] * b[3] - a[2] * b[0] + a[0] * b[2];
  double const z = a[3] * b[2] - a[2] * b[3] - a[0] * b[1] + a[1] * b[0];
  return 2.0 * std::atan2(std::sqrt(x * x + y * y + z * z), std::abs(w));
}

/* Quaternion (x, y, z, w) divided by its norm. */
mochi::Quaternion Unit(mochi::real x, mochi::real y, mochi::real z, mochi::real w) {
  mochi::real const n = std::sqrt(x * x + y * y + z * z + w * w);
  return mochi::Quaternion(x / n, y / n, z / n, w / n);
}

/* m^T v. */
mochi::Real3 TransposedTimes(mochi::Matrix3x3r const& m, mochi::Real3 const& v) {
  return {
      m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
      m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
      m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]};
}

/* The pool row a component reads for draw `index` of the episode: with `byEpisode`, row
   (episode + index) mod rows, else a uniform draw from random stream `key` at `index`. */
int PoolRow(StepContext const& ctx, int key, int64_t index, int rows, bool byEpisode) {
  if (byEpisode) {
    return static_cast<int>((ctx.Episode() + index) % rows);
  }
  uint64_t random = ctx.Random(key, index);
  return std::min(rows - 1, static_cast<int>(robotics::Uniform(random, 0.0, 1.0) * rows));
}

/* The random stream of a pool row among `rows`: rowKey's, shared with the other components that
   name it, or the component's own "row" stream; -1 after failing. */
int RowStream(
    BindContext& ctx,
    std::optional<std::string> const& rowKey,
    int rows,
    bool byEpisode) {
  if (!rowKey) {
    return ctx.Random("row");
  }
  if (rowKey->empty()) {
    ctx.Fail("rowKey names a row shared between components: a non-empty string");
    return -1;
  }
  std::string const order = byEpisode ? " rows in episode order" : " rows at random";
  return ctx.SharedRandom(*rowKey, "one of " + std::to_string(rows) + order);
}

class PoseCommand final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto p = ctx.Params<pose::PoseCommandParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.goalBank || p.goalBanks) {
      if (!p.goalBank || !p.goalBanks || p.goals || p.pool || p.poolFnv1a64 || p.goalJoints ||
          p.goalJointsFnv1a64 || p.goalJointMargin) {
        ctx.Fail(
            "goalBank and goalBanks (the robot's bank file) come together, and replace goals, pool, "
            "poolFnv1a64, goalJoints, goalJointsFnv1a64 and goalJointMargin");
        return nullptr;
      }
      GoalBank bank;
      std::string error;
      if (!LoadGoalBank(ctx.LabPath(*p.goalBanks), *p.goalBank, bank, error)) {
        ctx.Fail(error);
        return nullptr;
      }
      p.pool = bank.goals;
      p.poolFnv1a64 = bank.goalsFnv1a64;
      if (bank.goalJointMargin) {
        p.goalJoints = bank.goalJoints;
        p.goalJointsFnv1a64 = bank.goalJointsFnv1a64;
      }
      p.goalJointMargin = bank.goalJointMargin;
    }
    auto command = std::make_unique<PoseCommand>();
    if (p.goals && !p.pool) {
      auto pool = std::make_shared<PosePool>();
      pool->columns = 7;
      for (std::array<double, 7> const& goal : *p.goals) {
        for (double const v : goal) {
          pool->values.push_back(static_cast<float>(v));
        }
      }
      command->_goals = pool;
    } else if (p.pool && !p.goals) {
      std::string error;
      command->_goals = LoadPosePool(
          ctx.LabPath(*p.pool), p.poolFnv1a64.value_or(""), p.firstColumn ? 0 : 7, error);
      if (command->_goals == nullptr) {
        ctx.Fail(error);
        return nullptr;
      }
    }
    command->_first = p.firstColumn.value_or(0);
    bool const goalsOk = command->_goals != nullptr && command->_goals->Rows() > 0 &&
        command->_first >= 0 && command->_first + 7 <= command->_goals->columns &&
        (p.order == "random" || p.order == "episode") &&
        std::all_of(command->_goals->values.begin(), command->_goals->values.end(), [](float v) {
                           return std::isfinite(v);
                         });
    Range const periodS = p.periodS;
    if (p.frame.empty() || !goalsOk || !(periodS[0] > 0.0) || periodS[0] > periodS[1] ||
        !(p.strictM > 0.0) || !(p.strictDeg > 0.0) || !(p.coarseM > 0.0) || !(p.coarseDeg > 0.0) ||
        !(p.windowS > 0.0) || !(p.keypointSize > 0.0) || !(p.historyScale > 0.0) ||
        (p.poolFnv1a64 && !p.pool)) {
      ctx.Fail(
          "needs a frame, goals (a list of [x, y, z, qx, qy, qz, qw]) or a pool (a .pose_pool file "
          "whose columns from firstColumn (default 0) are the 7 of a pose; poolFnv1a64 only with a "
          "pool), an order random or episode, a periodS [lo, hi] above 0, and positive "
          "tolerances, windowS, keypointSize and historyScale");
      return nullptr;
    }
    if (p.goalJointMargin && !command->KeepGoalsInsideMargin(ctx, p)) {
      return nullptr;
    }
    if (!p.goalJointMargin && p.goalJoints) {
      ctx.Fail("goalJoints needs goalJointMargin");
      return nullptr;
    }
    double const strictM = p.strictM;
    double const strictDeg = p.strictDeg;
    double const coarseM = p.coarseM;
    double const coarseDeg = p.coarseDeg;
    double const windowS = p.windowS;
    command->_period = periodS;
    command->_strictM = strictM;
    command->_strictRad = strictDeg * kDegree;
    command->_coarseM = coarseM;
    command->_coarseRad = coarseDeg * kDegree;
    command->_window = std::max(1, static_cast<int>(std::lround(windowS / ctx.ControlDt())));
    command->_keypointSize = p.keypointSize;
    command->_historyScale = p.historyScale;
    command->_position = ctx.Feature(names::FeatureOf(p.frame, names::kTranslationFromBase));
    command->_rotation = ctx.Feature(names::FeatureOf(p.frame, names::kRotationFromBaseQuat));
    command->_target = ctx.Output("target", 7, /*isPose*/ true, p.frame);
    command->_error = ctx.Output("error", 1);
    command->_rotationError = ctx.Output("rotation_error", 1);
    command->_rho = ctx.Output("rho", 1);
    command->_rhoBefore = ctx.Output("rho_before", 1);
    command->_best = ctx.Output("best", 1);
    command->_bestBefore = ctx.Output("best_before", 1);
    command->_newGoal = ctx.Output("new_goal", 1);
    command->_windowError = ctx.Output("window_error", 1);
    command->_windowRotationError = ctx.Output("window_rotation_error", 1);
    command->_strict = ctx.Output("strict_success", 1);
    command->_coarse = ctx.Output("coarse_success", 1);
    command->_entered = ctx.Output("entered", 1);
    command->_contained = ctx.Output("contained", 1);
    command->_keypointOffsets = ctx.Output("keypoint_offsets", 9);
    command->_positionInFrame = ctx.Output("position_error_in_frame", 3);
    command->_rotationInFrame = ctx.Output("rotation_error_in_frame", 3);
    command->_errorHistory = ctx.Output("error_history", 2);
    command->_byEpisode = p.order == "episode";
    command->_goalKey = ctx.Random("goal");
    command->_periodKey = ctx.Random("period");
    if (p.rowKey) {
      command->_rowKey = RowStream(ctx, p.rowKey, command->_goals->Rows(), command->_byEpisode);
    }
    return ctx.Failed() ? nullptr : std::move(command);
  }

  void Reset(StepContext& ctx) override {
    _command = 0;
    Draw(ctx);
  }

  void Sense(StepContext& ctx) override {
    auto const [position, rotation] = Measure(ctx);
    double const rho = Rho(position, rotation);
    float const before = ctx.Output(_best)[0];
    if (_pending) {
      _pending = false;
      ctx.Output(_newGoal)[0] = 1.0f;
      ctx.Output(_rhoBefore)[0] = static_cast<float>(rho);
      ctx.Output(_bestBefore)[0] = static_cast<float>(rho);
      ctx.Output(_best)[0] = static_cast<float>(rho);
    } else {
      ctx.Output(_newGoal)[0] = 0.0f;
      ctx.Output(_rhoBefore)[0] = ctx.Output(_rho)[0];
      ctx.Output(_bestBefore)[0] = before;
      ctx.Output(_best)[0] = std::min(before, static_cast<float>(rho));
    }
    ctx.Output(_rho)[0] = static_cast<float>(rho);
    _history.emplace_back(position, rotation);
    if (static_cast<int>(_history.size()) > _window) {
      _history.pop_front();
    }
    if (rho <= 1.0) {
      ctx.Output(_entered)[0] = 1.0f;
    }
    double meanPosition = 0.0;
    double meanRotation = 0.0;
    bool inside = true;
    for (auto const& [p, r] : _history) {
      meanPosition += p;
      meanRotation += r;
      inside = inside && Rho(p, r) <= 1.0;
    }
    meanPosition /= static_cast<double>(_history.size());
    meanRotation /= static_cast<double>(_history.size());
    bool const full = static_cast<int>(_history.size()) == _window;
    ctx.Output(_windowError)[0] = static_cast<float>(meanPosition);
    ctx.Output(_windowRotationError)[0] = static_cast<float>(meanRotation);
    ctx.Output(_strict)[0] =
        full && meanPosition < _strictM && meanRotation < _strictRad ? 1.0f : 0.0f;
    ctx.Output(_coarse)[0] =
        full && meanPosition < _coarseM && meanRotation < _coarseRad ? 1.0f : 0.0f;
    ctx.Output(_contained)[0] = full && inside ? 1.0f : 0.0f;
    WriteHistory(ctx);
  }

  void Update(StepContext& ctx) override {
    _timeLeft -= ctx.Dt();
    if (_timeLeft > 1e-6) {
      return;
    }
    ++_command;
    Draw(ctx);
  }

 private:
  /* rho: the error in units of the strict tolerance. */
  [[nodiscard]] double Rho(double position, double rotation) const {
    return std::max(position / _strictM, rotation / _strictRad);
  }

  /* Writes and returns e_p and e_R. */
  std::pair<double, double> Measure(StepContext& ctx) const {
    mochi::Span<float const> const p = ctx.Feature(_position);
    mochi::Span<float const> const q = ctx.Feature(_rotation);
    mochi::Span<float const> const target = ctx.Output(_target);
    double const position = std::hypot(
        static_cast<double>(target[0]) - p[0],
        static_cast<double>(target[1]) - p[1],
        static_cast<double>(target[2]) - p[2]);
    double const rotation =
        AngleBetween({q[0], q[1], q[2], q[3]}, {target[3], target[4], target[5], target[6]});
    ctx.Output(_error)[0] = static_cast<float>(position);
    ctx.Output(_rotationError)[0] = static_cast<float>(rotation);
    mochi::Quaternion const frame = Unit(q[0], q[1], q[2], q[3]);
    mochi::Quaternion const goal = Unit(target[3], target[4], target[5], target[6]);
    mochi::Matrix3x3r const r = mochi::ToMatrix3x3(frame);
    mochi::Matrix3x3r const rGoal = mochi::ToMatrix3x3(goal);
    mochi::Real3 const offset{target[0] - p[0], target[1] - p[1], target[2] - p[2]};
    mochi::Real3 const inFrame = TransposedTimes(r, offset);
    mochi::Quaternion relative = frame.GetConjugate() * goal;
    if (relative.data[3] < 0) {
      relative = -relative;
    }
    mochi::Real3 const rotvec = relative.ToRotationVector();
    mochi::Span<float> const keypoints = ctx.Output(_keypointOffsets);
    for (int i = 0; i < 3; ++i) {
      ctx.Output(_positionInFrame)[i] = static_cast<float>(inFrame[i]);
      ctx.Output(_rotationInFrame)[i] = static_cast<float>(rotvec[i]);
      // Keypoint i: k_i = keypointSize e_i on the goal minus on the frame, base axes.
      for (int k = 0; k < 3; ++k) {
        keypoints[3 * i + k] =
            static_cast<float>(offset[k] + _keypointSize * (rGoal[k][i] - r[k][i]));
      }
    }
    return {position, rotation};
  }

  /* PolicyIK's error history from the tolerance state: [b_before, rho - b_before], each over
     historyScale and clipped to [0, 1]. */
  void WriteHistory(StepContext& ctx) const {
    double const before = ctx.Output(_bestBefore)[0];
    double const rho = ctx.Output(_rho)[0];
    ctx.Output(_errorHistory)[0] = static_cast<float>(std::clamp(before / _historyScale, 0.0, 1.0));
    ctx.Output(_errorHistory)[1] =
        static_cast<float>(std::clamp((rho - before) / _historyScale, 0.0, 1.0));
  }

  /* Draws goal `_command` and its period, and restarts the tolerance state and the window with
     the error to the new goal. */
  void Draw(StepContext& ctx) {
    // With a rowKey, every goal of the episode is the shared row's.
    int const row = _rowKey >= 0 ? PoolRow(ctx, _rowKey, 0, _goals->Rows(), _byEpisode)
                                 : PoolRow(ctx, _goalKey, _command, _goals->Rows(), _byEpisode);
    float const* const pose = _goals->Row(row).data() + _first;
    mochi::Span<float> const target = ctx.Output(_target);
    mochi::real const qx = pose[3];
    mochi::real const qy = pose[4];
    mochi::real const qz = pose[5];
    mochi::real const qw = pose[6];
    mochi::real const n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    float const sign = qw < 0 ? -1.0f : 1.0f;
    for (int i = 0; i < 3; ++i) {
      target[i] = pose[i];
    }
    target[3] = sign * static_cast<float>(qx / n);
    target[4] = sign * static_cast<float>(qy / n);
    target[5] = sign * static_cast<float>(qz / n);
    target[6] = sign * static_cast<float>(qw / n);
    uint64_t period = ctx.Random(_periodKey, _command);
    _timeLeft = robotics::Uniform(period, _period[0], _period[1]);
    auto const [position, rotation] = Measure(ctx);
    float const rho = static_cast<float>(Rho(position, rotation));
    for (int slot : {_rho, _rhoBefore, _best, _bestBefore}) {
      ctx.Output(slot)[0] = rho;
    }
    for (int slot : {_newGoal, _strict, _coarse, _entered, _contained}) {
      ctx.Output(slot)[0] = 0.0f;
    }
    ctx.Output(_windowError)[0] = static_cast<float>(position);
    ctx.Output(_windowRotationError)[0] = static_cast<float>(rotation);
    _history.clear();
    _pending = true;
    WriteHistory(ctx);
  }

  std::shared_ptr<PosePool const> _goals;

  /* Keeps the goals whose joints (row for row in pool `p.goalJoints`, from its first column) are
     all at least `p.goalJointMargin` (rad) inside joint controller "arm"'s limits; fails `ctx`
     when the pool does not fit the goals or no goal is left. */
  bool KeepGoalsInsideMargin(BindContext& ctx, pose::PoseCommandParams const& p) {
    std::string const controller = "arm";
    int width = 0;
    int const group = ctx.JointGroup(controller, width);
    if (ctx.Failed()) {
      return false;
    }
    std::vector<std::array<double, 2>> const limits = ctx.JointLimits(group);
    std::vector<double> const filterMargins = ctx.FilterMargins(group);
    if (ctx.Failed()) {
      return false;
    }
    if (limits.size() != static_cast<std::size_t>(width)) {
      ctx.Fail("goalJointMargin needs the limits of every joint of " + controller);
      return false;
    }
    double const margin = *p.goalJointMargin;
    // The tolerance absorbs a single-precision filter margin (0.1f is 1.5e-9 above 0.1).
    for (int j = 0; j < width; ++j) {
      if (filterMargins[j] > margin + 1e-6) {
        ctx.Fail(
            "goalJointMargin " + std::to_string(margin) + " is less than the " + controller +
            " filter's margin " + std::to_string(filterMargins[j]) + " on joint " +
            std::to_string(j) + ": some goals would lie where the filter keeps the joints out");
        return false;
      }
    }
    if (!p.goalJoints || !(margin >= 0.0)) {
      ctx.Fail(
          "goalJointMargin needs a margin >= 0 and goalJoints (a .pose_pool of each goal's joints, "
          "row for row)");
      return false;
    }
    std::string error;
    std::shared_ptr<PosePool const> const joints =
        LoadPosePool(ctx.LabPath(*p.goalJoints), p.goalJointsFnv1a64.value_or(""), 0, error);
    if (joints == nullptr || joints->Rows() != _goals->Rows() || width > joints->columns) {
      ctx.Fail(
          error.empty()
              ? "goalJoints must hold one row per goal, the joints of " + controller + " first"
              : error);
      return false;
    }
    auto kept = std::make_shared<PosePool>();
    kept->header = _goals->header;
    kept->columns = _goals->columns;
    for (int row = 0; row < _goals->Rows(); ++row) {
      mochi::Span<float const> const q = joints->Row(row);
      bool inside = true;
      for (int j = 0; j < width; ++j) {
        double const value = q[static_cast<std::size_t>(j)];
        inside = inside && value >= limits[j][0] + margin && value <= limits[j][1] - margin;
      }
      if (inside) {
        mochi::Span<float const> const goal = _goals->Row(row);
        kept->values.insert(kept->values.end(), goal.begin(), goal.end());
      }
    }
    if (kept->Rows() == 0) {
      ctx.Fail("goalJointMargin leaves no goal");
      return false;
    }
    MOCHI_LOG(
        "pose_command: goalJointMargin %g keeps %d of %d goals",
        margin,
        kept->Rows(),
        _goals->Rows());
    _goals = std::move(kept);
    return true;
  }
  /// The pool's column where a goal's 7 start, and whether goal k of episode e is row e + k.
  int _first = 0;
  bool _byEpisode = false;
  Range _period{};
  double _strictM = 0.0;
  double _strictRad = 0.0;
  double _coarseM = 0.0;
  double _coarseRad = 0.0;
  int _window = 1;
  int _position = -1;
  int _rotation = -1;
  int _target = -1;
  int _error = -1;
  int _rotationError = -1;
  int _rho = -1;
  int _rhoBefore = -1;
  int _best = -1;
  int _bestBefore = -1;
  int _newGoal = -1;
  int _windowError = -1;
  int _windowRotationError = -1;
  int _strict = -1;
  int _coarse = -1;
  int _entered = -1;
  int _contained = -1;
  int _keypointOffsets = -1;
  int _positionInFrame = -1;
  int _rotationInFrame = -1;
  int _errorHistory = -1;
  double _keypointSize = 0.30;
  double _historyScale = 20.0;
  int _goalKey = -1;
  int _periodKey = -1;
  /// The rowKey's shared stream, or -1 without one.
  int _rowKey = -1;
  /// This episode's goals so far, the first being 0.
  int64_t _command = 0;
  double _timeLeft = 0.0;
  /// Whether the next Sense is the goal's first.
  bool _pending = false;
  /// e_p, e_R at the goal's last steps, at most a window's.
  std::deque<std::pair<double, double>> _history;
};

class JointPoolReset final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<pose::JointPoolResetParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.joints.empty() || p.pool.empty() || p.firstColumn.value_or(0) < 0 ||
        (p.order != "random" && p.order != "episode")) {
      ctx.Fail(
          "needs \"joints\" (a joint controller), \"pool\" (a .pose_pool file), a firstColumn "
          ">= 0 and an order random or episode");
      return nullptr;
    }
    auto reset = std::make_unique<JointPoolReset>();
    int width = 0;
    reset->_group = ctx.JointGroup(p.joints, width);
    if (ctx.Failed()) {
      return nullptr;
    }
    std::string error;
    reset->_first = p.firstColumn.value_or(0);
    reset->_byEpisode = p.order == "episode";
    reset->_pool = LoadPosePool(
        ctx.LabPath(p.pool), p.poolFnv1a64.value_or(""), p.firstColumn ? 0 : width, error);
    if (reset->_pool == nullptr || reset->_pool->Rows() == 0 ||
        reset->_first + width > reset->_pool->columns) {
      ctx.Fail(error.empty() ? "the pool has no rows, or too few columns from firstColumn" : error);
      return nullptr;
    }
    reset->_row.resize(static_cast<std::size_t>(width));
    reset->_key = RowStream(ctx, p.rowKey, reset->_pool->Rows(), reset->_byEpisode);
    return ctx.Failed() ? nullptr : std::move(reset);
  }

  void Reset(StepContext& ctx) override {
    int const row = PoolRow(ctx, _key, 0, _pool->Rows(), _byEpisode);
    float const* const values = _pool->Row(row).data() + _first;
    std::copy(values, values + _row.size(), _row.begin());
    ctx.SetJoints(_group, {_row.data(), _row.size()});
  }

 private:
  std::shared_ptr<PosePool const> _pool;
  std::vector<mochi::real> _row;
  int _first = 0;
  bool _byEpisode = false;
  int _group = -1;
  int _key = -1;
};

class PosePoolObjects final : public Component {
 public:
  /// An object's columns: a point (x, y, z, base frame) and whether the object is there.
  static constexpr int kObjectColumns = 4;

  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<pose::PosePoolObjectsParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.pool.empty() || p.objects.empty() || p.firstColumn.value_or(0) < 0 ||
        (p.order != "random" && p.order != "episode")) {
      ctx.Fail(
          "needs \"pool\" (a .pose_pool file), \"objects\" (task objects, at least one), a "
          "firstColumn >= 0 and an order random or episode");
      return nullptr;
    }
    if (!p.park ||
        !std::all_of(p.park->begin(), p.park->end(), [](double v) { return std::isfinite(v); })) {
      ctx.Fail("needs \"park\", the finite [x, y, z] (base frame) where an inactive object waits");
      return nullptr;
    }
    auto placer = std::make_unique<PosePoolObjects>();
    for (std::string const& name : p.objects) {
      placer->_objects.push_back(ctx.Object(name));
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    int const width = kObjectColumns * static_cast<int>(p.objects.size());
    std::string error;
    placer->_first = p.firstColumn.value_or(0);
    placer->_byEpisode = p.order == "episode";
    placer->_pool = LoadPosePool(
        ctx.LabPath(p.pool), p.poolFnv1a64.value_or(""), p.firstColumn ? 0 : width, error);
    if (placer->_pool == nullptr) {
      ctx.Fail(error);
      return nullptr;
    }
    if (placer->_pool->Rows() == 0) {
      ctx.Fail("the pool has no rows");
      return nullptr;
    }
    if (placer->_first + width > placer->_pool->columns) {
      ctx.Fail(
          "the pool has " + std::to_string(placer->_pool->columns) + " columns, too few for " +
          std::to_string(p.objects.size()) + " objects of 4 (x, y, z, active) from firstColumn " +
          std::to_string(placer->_first));
      return nullptr;
    }
    placer->_park = mochi::Real3{
        static_cast<mochi::real>((*p.park)[0]),
        static_cast<mochi::real>((*p.park)[1]),
        static_cast<mochi::real>((*p.park)[2])};
    if (p.activeLimitGlobal) {
      if (p.activeLimitGlobal->empty()) {
        ctx.Fail("activeLimitGlobal names a lab global: a non-empty string");
        return nullptr;
      }
      placer->_limitName = *p.activeLimitGlobal;
      placer->_limit = ctx.Feature(std::string{kGlobalPrefix} + placer->_limitName);
      if (ctx.Failed()) {
        return nullptr;
      }
    }
    placer->_key = RowStream(ctx, p.rowKey, placer->_pool->Rows(), placer->_byEpisode);
    return ctx.Failed() ? nullptr : std::move(placer);
  }

  void Reset(StepContext& ctx) override {
    // The row's active objects still placed: all, or with activeLimitGlobal the first k.
    std::size_t keep = _objects.size();
    if (_limit >= 0) {
      float const k = ctx.Feature(_limit)[0];
      if (!std::isfinite(k) || k < 0.0f) {
        ctx.Fail("activeLimitGlobal '" + _limitName + "' is not a finite number at least 0");
        return;
      }
      keep = static_cast<std::size_t>(std::min(std::floor(k), static_cast<float>(_objects.size())));
    }
    int const row = PoolRow(ctx, _key, 0, _pool->Rows(), _byEpisode);
    float const* const values = _pool->Row(row).data() + _first;
    for (std::size_t i = 0; i < _objects.size(); ++i) {
      float const* const object = values + std::size_t{kObjectColumns} * i;
      bool const placed = object[3] > 0.5f && keep > 0;
      keep -= placed ? 1 : 0;
      mochi::Real3 const at = placed ? mochi::Real3{object[0], object[1], object[2]} : _park;
      ctx.Place(_objects[i], mochi::TransformRT{mochi::Quaternion(0, 0, 0, 1), at});
    }
  }

 private:
  std::shared_ptr<PosePool const> _pool;
  std::vector<int> _objects;
  mochi::Real3 _park{};
  int _first = 0;
  bool _byEpisode = false;
  int _key = -1;
  std::string _limitName;
  int _limit = -1;
};

/* A row's joint-space path: its waypoints, `width` values each, row-major, and the arc length
   (rad) from the first waypoint to each. */
struct JointPath {
  std::vector<double> points;
  std::vector<double> arc;
};

/* A pose_pool_path file's paths, row for row, of `width` joints per waypoint. */
struct JointPaths {
  std::size_t width = 0;
  std::vector<JointPath> rows;
};

/* The pose_pool_path file at `path`, read once per process and shared by every caller: line i a
   JSON object whose "row" is i and whose "path" holds at least 2 waypoints, each the same number
   of finite joint values (other keys ignored). With `fnv1a64` (empty: unchecked), the file's bytes
   must hash to it. Null with `error` set, naming the path, otherwise. */
std::shared_ptr<JointPaths const>
LoadJointPaths(std::string const& path, std::string const& fnv1a64, std::string& error) {
  struct Cached {
    std::weak_ptr<JointPaths const> paths;
    std::string hash;
  };
  static std::mutex mutex;
  static std::map<std::string, Cached> cache;
  std::scoped_lock const lock{mutex};
  Cached& cached = cache[path];
  std::shared_ptr<JointPaths const> paths = cached.paths.lock();
  if (paths == nullptr) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
      error = "cannot read paths file " + path;
      return nullptr;
    }
    std::string const bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    auto loaded = std::make_shared<JointPaths>();
    for (std::size_t start = 0; start < bytes.size();) {
      std::size_t const end = std::min(bytes.find('\n', start), bytes.size());
      std::size_t const index = loaded->rows.size();
      picojson::value line;
      std::string parseError;
      picojson::parse(
          line,
          bytes.begin() + static_cast<std::ptrdiff_t>(start),
          bytes.begin() + static_cast<std::ptrdiff_t>(end),
          &parseError);
      start = end + 1;
      picojson::object const empty;
      picojson::object const& fields =
          parseError.empty() && line.is<picojson::object>() ? line.get<picojson::object>() : empty;
      auto const row = fields.find("row");
      auto const waypoints = fields.find("path");
      bool valid = row != fields.end() && row->second.is<double>() &&
          row->second.get<double>() == static_cast<double>(index) && waypoints != fields.end() &&
          waypoints->second.is<picojson::array>() &&
          waypoints->second.get<picojson::array>().size() >= 2;
      JointPath joints;
      for (std::size_t w = 0; valid && w < waypoints->second.get<picojson::array>().size(); ++w) {
        picojson::value const& waypoint = waypoints->second.get<picojson::array>()[w];
        valid = waypoint.is<picojson::array>() && !waypoint.get<picojson::array>().empty();
        if (!valid) {
          break;
        }
        picojson::array const& values = waypoint.get<picojson::array>();
        if (loaded->width == 0) {
          loaded->width = values.size();
        }
        valid = values.size() == loaded->width;
        for (picojson::value const& value : values) {
          valid = valid && value.is<double>() && std::isfinite(value.get<double>());
          joints.points.push_back(value.is<double>() ? value.get<double>() : 0.0);
        }
      }
      if (!valid) {
        error = "paths file " + path + " line " + std::to_string(index + 1) +
            R"( is not {"row": )" + std::to_string(index) +
            R"(, "path": [[joints], ...]} with at least 2 waypoints, each of as many finite values )"
            "as the file's first";
        return nullptr;
      }
      std::size_t const count = joints.points.size() / loaded->width;
      joints.arc.assign(count, 0.0);
      for (std::size_t i = 1; i < count; ++i) {
        double squared = 0.0;
        for (std::size_t k = 0; k < loaded->width; ++k) {
          double const d =
              joints.points[i * loaded->width + k] - joints.points[(i - 1) * loaded->width + k];
          squared += d * d;
        }
        joints.arc[i] = joints.arc[i - 1] + std::sqrt(squared);
      }
      loaded->rows.push_back(std::move(joints));
    }
    if (loaded->rows.empty()) {
      error = "paths file " + path + " has no paths";
      return nullptr;
    }
    paths = loaded;
    cached = {paths, Fnv1a64Hex({bytes.data(), bytes.size()})};
  }
  if (!fnv1a64.empty() && cached.hash != fnv1a64) {
    error = "paths file " + path + " hashes to " + cached.hash + ", not " + fnv1a64;
    return nullptr;
  }
  return paths;
}

class PosePoolPath final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<pose::PosePoolPathParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.joints.empty() || p.paths.empty() || (p.order != "random" && p.order != "episode")) {
      ctx.Fail(
          "needs \"joints\" (a joint controller), \"paths\" (a paths file) and an order random or "
          "episode");
      return nullptr;
    }
    auto tracker = std::make_unique<PosePoolPath>();
    int width = 0;
    if (ctx.JointGroup(p.joints, width) < 0) {
      return nullptr;
    }
    tracker->_joints = ctx.Feature(names::FeatureOf(p.joints, "joints"));
    if (ctx.Failed()) {
      return nullptr;
    }
    std::string error;
    tracker->_paths = LoadJointPaths(ctx.LabPath(p.paths), p.pathsFnv1a64.value_or(""), error);
    if (tracker->_paths == nullptr) {
      ctx.Fail(error);
      return nullptr;
    }
    if (tracker->_paths->width != static_cast<std::size_t>(width)) {
      ctx.Fail(
          "the paths have " + std::to_string(tracker->_paths->width) +
          " joint values per waypoint, but " + p.joints + " has " + std::to_string(width) +
          " joints");
      return nullptr;
    }
    tracker->_byEpisode = p.order == "episode";
    tracker->_key = RowStream(
        ctx, p.rowKey, static_cast<int>(tracker->_paths->rows.size()), tracker->_byEpisode);
    tracker->_progress = ctx.Output("progress", 1);
    tracker->_remaining = ctx.Output("remaining", 1);
    tracker->_delta = ctx.Output("progress_delta", 1);
    return ctx.Failed() ? nullptr : std::move(tracker);
  }

  void Reset(StepContext& ctx) override {
    int const rows = static_cast<int>(_paths->rows.size());
    _row = &_paths->rows[static_cast<std::size_t>(PoolRow(ctx, _key, 0, rows, _byEpisode))];
    Measure(ctx);
    _fresh = true;
  }

  void Sense(StepContext& ctx) override {
    double const before = _remainingValue;
    Measure(ctx);
    ctx.Output(_delta)[0] = _fresh ? 0.0f : static_cast<float>(before - _remainingValue);
    _fresh = false;
  }

 private:
  /* Writes progress and remaining at the measured joints: the arc length along the row's polyline
     to its point nearest them (the first, should several be nearest), and the polyline's length
     after that point plus their distance to it. */
  void Measure(StepContext& ctx) {
    mochi::Span<float const> const q = ctx.Feature(_joints);
    std::size_t const width = _paths->width;
    double nearest = std::numeric_limits<double>::infinity();
    double progress = 0.0;
    for (std::size_t i = 0; i + 1 < _row->arc.size(); ++i) {
      double const* const a = _row->points.data() + i * width;
      double const* const b = a + width;
      double along = 0.0;
      double squared = 0.0;
      for (std::size_t k = 0; k < width; ++k) {
        along += (q[k] - a[k]) * (b[k] - a[k]);
        squared += (b[k] - a[k]) * (b[k] - a[k]);
      }
      double const t = squared > 0.0 ? std::clamp(along / squared, 0.0, 1.0) : 0.0;
      double distance = 0.0;
      for (std::size_t k = 0; k < width; ++k) {
        double const e = q[k] - (a[k] + t * (b[k] - a[k]));
        distance += e * e;
      }
      if (distance < nearest) {
        nearest = distance;
        progress = _row->arc[i] + t * (_row->arc[i + 1] - _row->arc[i]);
      }
    }
    _remainingValue = _row->arc.back() - progress + std::sqrt(nearest);
    ctx.Output(_progress)[0] = static_cast<float>(progress);
    ctx.Output(_remaining)[0] = static_cast<float>(_remainingValue);
  }

  std::shared_ptr<JointPaths const> _paths;
  JointPath const* _row = nullptr;
  bool _byEpisode = false;
  int _key = -1;
  int _joints = -1;
  int _progress = -1;
  int _remaining = -1;
  int _delta = -1;
  double _remainingValue = 0.0;
  /* No Sense since the reset yet. */
  bool _fresh = true;
};

/* Rotation vector of a^-1 b, shortest path. */
mochi::Real3 RelativeRotation(mochi::Quaternion const& a, mochi::Quaternion const& b) {
  mochi::Quaternion relative = a.GetConjugate() * b;
  if (relative.data[3] < 0) {
    relative = -relative;
  }
  return relative.ToRotationVector();
}

class PoseTrajectory final : public Component {
 public:
  static constexpr int kSampleColumns = 18;
  static constexpr int kPostureColumns = 7;
  static constexpr int kSegmentColumns = 18;
  /// A segment's mid-motion start after its 18 columns: qdd0 (7), the filter's pose (7), twist (6)
  /// and acceleration (6).
  static constexpr int kSeedColumns = 26;
  static constexpr std::array<int, 6> kLags{1, 2, 4, 8, 16, 32};
  static constexpr std::array<double, 6> kCommandLagsS{0.02, 0.04, 0.08, 0.16, 0.32, 0.64};
  static constexpr std::array<double, 6> kPreviewS{0.1, 0.2, 0.4, 0.6, 0.8, 1.0};
  /// The samples' rate, the hold after a segment's last sample and the tracking reward's scale.
  static constexpr double kGridDt = 0.01;
  static constexpr double kHoldS = 0.5;
  static constexpr double kRewardStdM = 0.02;

  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<pose::PoseTrajectoryParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.frame.empty() || p.samples.empty() || p.segments.empty() ||
        (p.order != "random" && p.order != "episode") || !(p.rewardRotationM >= 0.0)) {
      ctx.Fail(
          "needs a frame, samples and segments (.pose_pool files, see pose_components.h), an order "
          "random or episode and a rewardRotationM >= 0");
      return nullptr;
    }
    auto command = std::make_unique<PoseTrajectory>();
    std::string error;
    command->_samples =
        LoadPosePool(ctx.LabPath(p.samples), p.samplesFnv1a64.value_or(""), 0, error);
    if (command->_samples != nullptr && command->_samples->columns != kSampleColumns &&
        command->_samples->columns != kSampleColumns + kPostureColumns) {
      ctx.Fail(
          p.samples + " has " + std::to_string(command->_samples->columns) + " columns, not " +
          std::to_string(kSampleColumns) + " or " +
          std::to_string(kSampleColumns + kPostureColumns));
      return nullptr;
    }
    command->_segments = command->_samples == nullptr
        ? nullptr
        : LoadPosePool(ctx.LabPath(p.segments), p.segmentsFnv1a64.value_or(""), 0, error);
    if (command->_segments == nullptr) {
      ctx.Fail(error);
      return nullptr;
    }
    if (command->_segments->columns != kSegmentColumns &&
        command->_segments->columns != kSegmentColumns + kSeedColumns) {
      ctx.Fail(
          p.segments + " has " + std::to_string(command->_segments->columns) + " columns, not " +
          std::to_string(kSegmentColumns) + " or " +
          std::to_string(kSegmentColumns + kSeedColumns));
      return nullptr;
    }
    for (int row = 0; row < command->_segments->Rows(); ++row) {
      mochi::Span<float const> const segment = command->_segments->Row(row);
      if (!(segment[0] >= 0.0f) || !(segment[1] >= 2.0f) ||
          segment[0] + segment[1] > static_cast<float>(command->_samples->Rows())) {
        ctx.Fail("segment row " + std::to_string(row) + " points outside the samples");
        return nullptr;
      }
    }
    if (command->_segments->Rows() == 0) {
      ctx.Fail("the segments pool has no rows");
      return nullptr;
    }
    if (p.joints) {
      int width = 0;
      command->_group = ctx.JointGroup(*p.joints, width);
      if (ctx.Failed()) {
        return nullptr;
      }
      if (width != 7) {
        ctx.Fail("joints must name a 7-joint group, as the segments' q0 and qd0");
        return nullptr;
      }
    }
    command->_byEpisode = p.order == "episode";
    command->_rewardRotation = p.rewardRotationM;
    command->_causal = p.causal;
    int const streamPoses = static_cast<int>(std::ceil(ctx.ControlDt() / kGridDt - 1e-9)) + 1;
    command->_position = ctx.Feature(p.frame + ".translation_from_base");
    command->_rotation = ctx.Feature(p.frame + ".rotation_from_base.quat");
    command->_stream = ctx.Output("stream", 1 + 7 * streamPoses);
    if (command->_samples->columns > kSampleColumns) {
      command->_postureStream = ctx.Output("posture_stream", 1 + 7 * streamPoses);
    }
    if (command->_segments->columns > kSegmentColumns) {
      command->_resetSeed = ctx.Output("reset_seed", kSeedColumns);
    }
    command->_target = ctx.Output("target", 7, /*isPose*/ true, p.frame);
    command->_rawTarget = ctx.Output("raw_target", 7, /*isPose*/ true, p.frame);
    command->_error = ctx.Output("error", 1);
    command->_lateralError = ctx.Output("lateral_error", 1);
    command->_rotationError = ctx.Output("rotation_error", 1);
    command->_trackingReward = ctx.Output("tracking_reward", 1);
    command->_tracking = ctx.Output("tracking", 6);
    command->_history = ctx.Output("tracking_history", 6 * static_cast<int>(kLags.size()));
    command->_previewOut = ctx.Output("preview", 6 * static_cast<int>(kPreviewS.size()));
    command->_twist = ctx.Output("twist", 6);
    command->_accel = ctx.Output("target_accel", 6);
    command->_command = ctx.Output("command", 6);
    command->_commandTwist = ctx.Output("command_twist", 12);
    command->_commandHistory =
        ctx.Output("command_history", 6 * static_cast<int>(kCommandLagsS.size()));
    command->_singular = ctx.Output("singular", 1);
    command->_segmentSingular = ctx.Output("segment_singular", 1);
    command->_segmentIndex = ctx.Output("segment", 1);
    command->_time = ctx.Output("time", 1);
    command->_done = ctx.Output("done", 1);
    command->_key = ctx.Random("segment");
    return ctx.Failed() ? nullptr : std::move(command);
  }

  void Reset(StepContext& ctx) override {
    uint64_t random = ctx.Random(_key, 0);
    int const rows = _segments->Rows();
    int const row = _byEpisode
        ? static_cast<int>(ctx.Episode() % rows)
        : std::min(rows - 1, static_cast<int>(robotics::Uniform(random, 0.0, 1.0) * rows));
    mochi::Span<float const> const segment = _segments->Row(row);
    _first = static_cast<int>(segment[0]);
    _count = static_cast<int>(segment[1]);
    _t = 0.0;
    _tangent = {1.0, 0.0, 0.0};
    // The seed first: setting the joints restarts the diff_ik filter, which reads it.
    if (_resetSeed >= 0) {
      std::copy(segment.begin() + kSegmentColumns, segment.end(), ctx.Output(_resetSeed).begin());
    }
    if (_group >= 0) {
      std::array<mochi::real, 7> q{};
      std::array<mochi::real, 7> qd{};
      for (int j = 0; j < 7; ++j) {
        q[j] = segment[2 + j];
        qd[j] = segment[9 + j];
      }
      ctx.SetJoints(_group, {q.data(), q.size()}, {qd.data(), qd.size()});
    }
    ctx.Output(_segmentSingular)[0] = segment[16];
    ctx.Output(_segmentIndex)[0] = segment[17];
    _past.clear();
    Write(ctx);
  }

  void Update(StepContext& ctx) override {
    _t += ctx.Dt();
    Write(ctx);
  }

 private:
  /* The pose at time t (s from the segment's start; held at its last sample after it) from the 7
     columns at `column`: the position linearly interpolated, the rotation by normalized lerp. */
  [[nodiscard]] std::array<double, 7> PoseAt(double t, int column) const {
    double const x = std::clamp(t / kGridDt, 0.0, static_cast<double>(_count - 1));
    int const k = std::min(_count - 2, static_cast<int>(x));
    double const alpha = x - k;
    float const* const a = _samples->Row(_first + k).data() + column;
    float const* const b = _samples->Row(_first + k + 1).data() + column;
    double const dot = a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6];
    double const sign = dot < 0.0 ? -1.0 : 1.0;
    std::array<double, 7> out{};
    double norm = 0.0;
    for (int i = 0; i < 7; ++i) {
      out[i] = (1.0 - alpha) * a[i] + alpha * (i < 3 ? 1.0 : sign) * b[i];
      norm += i < 3 ? 0.0 : out[i] * out[i];
    }
    for (int i = 3; i < 7; ++i) {
      out[i] /= std::sqrt(norm);
    }
    return out;
  }

  /* The 7 joint values at `column` at time t, linearly interpolated, held as PoseAt. */
  [[nodiscard]] std::array<double, 7> JointsAt(double t, int column) const {
    double const x = std::clamp(t / kGridDt, 0.0, static_cast<double>(_count - 1));
    int const k = std::min(_count - 2, static_cast<int>(x));
    double const alpha = x - k;
    float const* const a = _samples->Row(_first + k).data() + column;
    float const* const b = _samples->Row(_first + k + 1).data() + column;
    std::array<double, 7> out{};
    for (int i = 0; i < 7; ++i) {
      out[i] = (1.0 - alpha) * a[i] + alpha * b[i];
    }
    return out;
  }

  /* The pose at `column` of the latest sample at or before time t (the first before the segment,
     the last after it): no later sample is read. */
  [[nodiscard]] std::array<double, 7> PoseHeld(double t, int column) const {
    int const k = std::clamp(static_cast<int>(std::floor(t / kGridDt + 1e-6)), 0, _count - 1);
    float const* const a = _samples->Row(_first + k).data() + column;
    std::array<double, 7> out{};
    for (int i = 0; i < 7; ++i) {
      out[i] = a[i];
    }
    return out;
  }

  /* The pose observations read at time t: held (causal) or interpolated. */
  [[nodiscard]] std::array<double, 7> Observed(double t, int column) const {
    return _causal ? PoseHeld(t, column) : PoseAt(t, column);
  }

  /* The velocity from pose `a` to pose `b`, `span` s later: linear then angular, base axes. */
  static std::array<double, 6>
  Velocity(std::array<double, 7> const& a, std::array<double, 7> const& b, double span) {
    mochi::Real3 const angular = Rotation(a) * RelativeRotation(Rotation(a), Rotation(b));
    return {
        (b[0] - a[0]) / span,
        (b[1] - a[1]) / span,
        (b[2] - a[2]) / span,
        angular[0] / span,
        angular[1] / span,
        angular[2] / span};
  }

  /* `pose` relative to the TCP (position `p`, rotation `r`/`tcp`), in the TCP's axes: position,
     rotation vector. */
  static void WriteRelative(
      std::array<double, 7> const& pose,
      mochi::Span<float const> p,
      mochi::Matrix3x3r const& r,
      mochi::Quaternion const& tcp,
      mochi::Span<float> out) {
    mochi::Real3 const inFrame = TransposedTimes(
        r,
        mochi::Real3{
            static_cast<mochi::real>(pose[0] - p[0]),
            static_cast<mochi::real>(pose[1] - p[1]),
            static_cast<mochi::real>(pose[2] - p[2])});
    mochi::Real3 const turn = RelativeRotation(tcp, Rotation(pose));
    for (int i = 0; i < 3; ++i) {
      out[i] = static_cast<float>(inFrame[i]);
      out[3 + i] = static_cast<float>(turn[i]);
    }
  }

  [[nodiscard]] float SampleAt(double t, int column) const {
    // The nearest sample, or with "causal" the latest at or before t.
    int const k = std::clamp(
        static_cast<int>(_causal ? std::floor(t / kGridDt + 1e-6) : std::lround(t / kGridDt)),
        0,
        _count - 1);
    return _samples->Row(_first + k)[static_cast<std::size_t>(column)];
  }

  static void WritePose(std::array<double, 7> const& pose, mochi::Span<float> out) {
    for (int i = 0; i < 7; ++i) {
      out[i] = static_cast<float>(pose[i]);
    }
  }

  static mochi::Quaternion Rotation(std::array<double, 7> const& pose) {
    return Unit(pose[3], pose[4], pose[5], pose[6]);
  }

  void Write(StepContext& ctx) {
    constexpr int kFilt = 8;
    constexpr int kRaw = 1;
    double const duration = (_count - 1) * kGridDt;
    mochi::Span<float> const stream = ctx.Output(_stream);
    stream[0] = static_cast<float>(kGridDt);
    for (int k = 0; 1 + 7 * k < static_cast<int>(stream.size()); ++k) {
      WritePose(PoseAt(_t + k * kGridDt, kRaw), stream.subspan(1 + 7 * k, 7));
    }
    if (_postureStream >= 0) {
      mochi::Span<float> const posture = ctx.Output(_postureStream);
      posture[0] = static_cast<float>(kGridDt);
      for (int k = 0; 1 + 7 * k < static_cast<int>(posture.size()); ++k) {
        WritePose(JointsAt(_t + k * kGridDt, kSampleColumns), posture.subspan(1 + 7 * k, 7));
      }
    }
    std::array<double, 7> const target = Observed(_t, kFilt);
    WritePose(target, ctx.Output(_target));
    WritePose(Observed(_t, kRaw), ctx.Output(_rawTarget));
    // The target's twist and acceleration, base axes: central differences one grid step either
    // side, or with "causal" backward differences over the held samples.
    double const g = kGridDt;
    std::array<double, 7> const before = Observed(_t - g, kFilt);
    // The step into t and the step after it (causal: the step before that).
    std::array<double, 6> const into = Velocity(before, target, g);
    std::array<double, 6> const next = _causal ? Velocity(PoseHeld(_t - 2.0 * g, kFilt), before, g)
                                               : Velocity(target, PoseAt(_t + g, kFilt), g);
    std::array<double, 6> const velocity =
        _causal ? into : Velocity(before, PoseAt(_t + g, kFilt), 2.0 * g);
    std::array<double, 3> const linear{velocity[0], velocity[1], velocity[2]};
    mochi::Span<float> const twist = ctx.Output(_twist);
    mochi::Span<float> const accel = ctx.Output(_accel);
    for (int i = 0; i < 6; ++i) {
      twist[i] = static_cast<float>(velocity[i]);
      accel[i] = static_cast<float>((_causal ? into[i] - next[i] : next[i] - into[i]) / g);
    }
    double const speed =
        std::sqrt(linear[0] * linear[0] + linear[1] * linear[1] + linear[2] * linear[2]);
    if (speed >= 0.02) {
      _tangent = {linear[0] / speed, linear[1] / speed, linear[2] / speed};
    }
    // The tracking error: the position in the path frame (along the target's direction of motion,
    // its last above 2 cm/s, then two lateral axes) and the rotation vector in the TCP's frame.
    mochi::Span<float const> const p = ctx.Feature(_position);
    mochi::Span<float const> const q = ctx.Feature(_rotation);
    mochi::Quaternion const tcp = Unit(q[0], q[1], q[2], q[3]);
    std::array<double, 3> const e{target[0] - p[0], target[1] - p[1], target[2] - p[2]};
    std::array<double, 3> const& t = _tangent;
    // u = t x z (t x x when t is near z), w = t x u.
    std::array<double, 3> u = std::abs(t[2]) < 0.9 ? std::array<double, 3>{t[1], -t[0], 0.0}
                                                   : std::array<double, 3>{0.0, t[2], -t[1]};
    double const un = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (double& v : u) {
      v /= un;
    }
    std::array<double, 3> const w{
        t[1] * u[2] - t[2] * u[1], t[2] * u[0] - t[0] * u[2], t[0] * u[1] - t[1] * u[0]};
    auto const dot3 = [](std::array<double, 3> const& a, std::array<double, 3> const& b) {
      return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    mochi::Real3 const rotation = RelativeRotation(tcp, Rotation(target));
    std::array<float, 6> const now{
        static_cast<float>(dot3(e, t)),
        static_cast<float>(dot3(e, u)),
        static_cast<float>(dot3(e, w)),
        static_cast<float>(rotation[0]),
        static_cast<float>(rotation[1]),
        static_cast<float>(rotation[2])};
    std::copy(now.begin(), now.end(), ctx.Output(_tracking).begin());
    ctx.Output(_error)[0] = static_cast<float>(std::sqrt(dot3(e, e)));
    ctx.Output(_lateralError)[0] = std::hypot(now[1], now[2]);
    double const angle = std::sqrt(
        rotation[0] * rotation[0] + rotation[1] * rotation[1] + rotation[2] * rotation[2]);
    double const turned = _rewardRotation * angle;
    double const weighted =
        std::sqrt(now[0] * now[0] + 2.0 * (now[1] * now[1] + now[2] * now[2]) + turned * turned);
    ctx.Output(_trackingReward)[0] = static_cast<float>(1.0 - std::tanh(weighted / kRewardStdM));
    ctx.Output(_rotationError)[0] = static_cast<float>(angle);
    // The history at the lags, the oldest known value before the episode has that many decisions.
    _past.push_front(now);
    if (_past.size() > static_cast<std::size_t>(kLags.back()) + 1) {
      _past.pop_back();
    }
    mochi::Span<float> const history = ctx.Output(_history);
    for (std::size_t l = 0; l < kLags.size(); ++l) {
      std::array<float, 6> const& then =
          _past[std::min(_past.size() - 1, static_cast<std::size_t>(kLags[l]))];
      std::copy(then.begin(), then.end(), history.begin() + 6 * static_cast<std::ptrdiff_t>(l));
    }
    // The preview: each future target relative to the TCP now, in the TCP's frame; zero with
    // "causal", which reads no later sample.
    mochi::Matrix3x3r const r = mochi::ToMatrix3x3(tcp);
    mochi::Span<float> const preview = ctx.Output(_previewOut);
    std::fill(preview.begin(), preview.end(), 0.0f);
    for (std::size_t k = 0; k < kPreviewS.size() && !_causal; ++k) {
      WriteRelative(PoseAt(_t + kPreviewS[k], kFilt), p, r, tcp, preview.subspan(6 * k, 6));
    }
    // The recorded command's twist, base axes: backward differences over its last 2 and last 4
    // samples, held ones (causal in either mode).
    mochi::Span<float> const commandTwist = ctx.Output(_commandTwist);
    std::array<double, 7> const raw = PoseHeld(_t, kRaw);
    for (int s = 0; s < 2; ++s) {
      int const steps = s == 0 ? 1 : 3;
      std::array<double, 6> const v = Velocity(PoseHeld(_t - steps * g, kRaw), raw, steps * g);
      for (int i = 0; i < 6; ++i) {
        commandTwist[6 * s + i] = static_cast<float>(v[i]);
      }
    }
    // The recorded command now and at the lags before, relative to the TCP now.
    WriteRelative(Observed(_t, kRaw), p, r, tcp, ctx.Output(_command));
    mochi::Span<float> const commands = ctx.Output(_commandHistory);
    for (std::size_t l = 0; l < kCommandLagsS.size(); ++l) {
      WriteRelative(Observed(_t - kCommandLagsS[l], kRaw), p, r, tcp, commands.subspan(6 * l, 6));
    }
    ctx.Output(_singular)[0] = SampleAt(_t, 15);
    ctx.Output(_time)[0] = static_cast<float>(_t);
    ctx.Output(_done)[0] = _t >= duration + kHoldS - 1e-9 ? 1.0f : 0.0f;
  }

  std::shared_ptr<PosePool const> _samples;
  std::shared_ptr<PosePool const> _segments;
  bool _byEpisode = false;
  int _group = -1;
  int _position = -1;
  int _rotation = -1;
  int _stream = -1;
  int _postureStream = -1;
  int _resetSeed = -1;
  int _target = -1;
  int _rawTarget = -1;
  int _error = -1;
  int _lateralError = -1;
  int _rotationError = -1;
  int _trackingReward = -1;
  /// Metres of tracking error per radian of rotation error in the tracking reward.
  double _rewardRotation = 0.0;
  /// Whether the observations read only samples at or before the step's time (see PoseHeld).
  bool _causal = false;
  int _tracking = -1;
  int _history = -1;
  int _previewOut = -1;
  int _twist = -1;
  int _accel = -1;
  int _command = -1;
  int _commandTwist = -1;
  int _commandHistory = -1;
  int _singular = -1;
  int _segmentSingular = -1;
  int _segmentIndex = -1;
  int _time = -1;
  int _done = -1;
  int _key = -1;
  /// The episode's segment: its first sample's row and its sample count.
  int _first = 0;
  int _count = 2;
  double _t = 0.0;
  /// The target's last direction of motion above 2 cm/s, base axes.
  std::array<double, 3> _tangent{1.0, 0.0, 0.0};
  /// The tracking error at this episode's decisions, the newest first.
  std::deque<std::array<float, 6>> _past;
};

} // namespace

void RegisterPoseComponents(LabKinds& kinds) {
  kinds.Register(ComponentKind{"pose_command", &PoseCommand::Make});
  kinds.Register(ComponentKind{"joint_pool_reset", &JointPoolReset::Make, /*event*/ true});
  kinds.Register(ComponentKind{"pose_pool_objects", &PosePoolObjects::Make, /*event*/ true});
  kinds.Register(ComponentKind{"pose_pool_path", &PosePoolPath::Make});
  kinds.Register(ComponentKind{"pose_trajectory", &PoseTrajectory::Make});
}

} // namespace superdex::lab
