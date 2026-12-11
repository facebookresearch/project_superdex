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

//
// Portions adapted from mjlab_hand (https://github.com/ruoyiqiao/mjlab_hand, commit 28427c4),
// src/mjlab_hand/tasks_common/tracker.py (DexPBTTaskCommand._update_throw, _sample_goal) and
// src/mjlab_hand/tasks_common/mdp.py (throw_failed, object_dropped, throw_stage), licensed under
// the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// mjlab_hand's NOTICE: "mjlab_hand, Copyright 2026 Ruoyi Qiao".
// Modified by Meta Platforms, Inc. and affiliates.
// mjlab_hand's throw stages follow DexPBT's throw task in IsaacGymEnvs
// (https://github.com/isaac-sim/IsaacGymEnvs, commit aeed298,
// isaacgymenvs/tasks/allegro_kuka/allegro_kuka_throw.py, BSD-3-Clause).
// IsaacGymEnvs: Copyright (c) 2018-2023, NVIDIA Corporation. All rights reserved.

#include "dexhand_throw.h"

#include <superdex_lab/component.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

constexpr std::string_view kThrowStages = "throw_stages";
constexpr std::string_view kBucketKey = "bucket";

using Vec3 = std::array<double, 3>;
using Box3 = std::array<std::array<double, 2>, 3>;
using Box2 = std::array<std::array<double, 2>, 2>;

Vec3 Read3(mochi::Span<float const> v) {
  return {v[0], v[1], v[2]};
}

bool AnyAtMost(mochi::Span<float const> values, double limit) {
  return std::any_of(values.begin(), values.end(), [limit](float v) { return v <= limit; });
}

} // namespace

namespace dexhand {
namespace {

/* throw_stages's params (see dexhand_throw.h). */
struct ThrowStagesParams {
  std::string object;
  std::array<double, 3> objectSize{0.05, 0.05, 0.05};
  std::string bucket;
  Box3 bucketBox{};
  double goalHeight = 0.05;
  std::string handDistance;
  std::vector<std::string> tipDistances;
  int thumb = 0;
  double contactDistance = 0.002;
  double tableTop = 0.0;
  Box2 tableBox{};
  double liftClearance = 0.05;
  std::optional<bool> liftRequiresGrasp;
  std::optional<int> graspMinTips;
  std::optional<double> releaseDebounceS;
  std::optional<double> minFlightS;
  std::optional<double> minFlightM;
  std::optional<double> settleSpeed;
  double bucketFloorTop = 0.010;
  double bucketFloorRadius = 0.070;
  double bucketRimRadius = 0.103;
  double bucketHeight = 0.198;
  double bucketMargin = 0.005;
  double dropBelow = 0.1;
  std::optional<double> landedHoldS;

  MOCHI_STRUCT_BEGIN(superdex::lab::dexhand::ThrowStagesParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(objectSize)
  MOCHI_FIELD(bucket)
  MOCHI_FIELD(bucketBox)
  MOCHI_FIELD(goalHeight)
  MOCHI_FIELD(handDistance)
  MOCHI_FIELD(tipDistances)
  MOCHI_FIELD(thumb)
  MOCHI_FIELD(contactDistance)
  MOCHI_FIELD(tableTop)
  MOCHI_FIELD(tableBox)
  MOCHI_FIELD(liftClearance)
  MOCHI_FIELD(liftRequiresGrasp)
  MOCHI_FIELD(graspMinTips)
  MOCHI_FIELD(releaseDebounceS)
  MOCHI_FIELD(minFlightS)
  MOCHI_FIELD(minFlightM)
  MOCHI_FIELD(settleSpeed)
  MOCHI_FIELD(bucketFloorTop)
  MOCHI_FIELD(bucketFloorRadius)
  MOCHI_FIELD(bucketRimRadius)
  MOCHI_FIELD(bucketHeight)
  MOCHI_FIELD(bucketMargin)
  MOCHI_FIELD(dropBelow)
  MOCHI_FIELD(landedHoldS)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace dexhand

namespace {

class ThrowStages final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<dexhand::ThrowStagesParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (!p.liftRequiresGrasp || !p.graspMinTips || !p.releaseDebounceS || !p.minFlightS ||
        !p.minFlightM || !p.settleSpeed || !p.landedHoldS) {
      ctx.Fail(
          "needs liftRequiresGrasp, graspMinTips, releaseDebounceS, minFlightS, minFlightM, "
          "settleSpeed and landedHoldS (no defaults)");
      return nullptr;
    }
    bool const boxesOk =
        std::all_of(
            p.bucketBox.begin(), p.bucketBox.end(), [](auto const& r) { return r[0] <= r[1]; }) &&
        std::all_of(
            p.tableBox.begin(), p.tableBox.end(), [](auto const& r) { return r[0] <= r[1]; });
    if (p.object.empty() || p.bucket.empty() || p.handDistance.empty() || p.tipDistances.empty() ||
        p.thumb < 0 || p.thumb >= static_cast<int>(p.tipDistances.size()) || *p.graspMinTips < 1 ||
        !boxesOk || !(p.contactDistance >= 0.0) || !(*p.landedHoldS >= 0.0) ||
        !(p.bucketHeight > p.bucketFloorTop) ||
        std::any_of(
            p.objectSize.begin(), p.objectSize.end(), [](double s) { return !(s > 0.0); })) {
      ctx.Fail(
          "needs an object with a size above 0, a bucket, handDistance, tipDistances with the "
          "thumb among them, graspMinTips at least 1, boxes with low <= high and a bucket taller "
          "than its floor");
      return nullptr;
    }
    auto stages = std::make_unique<ThrowStages>();
    stages->_p = p;
    stages->_bucketObject = ctx.Object(p.bucket);
    stages->_position = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
    stages->_rotation = ctx.Feature(p.object + ".rotation_from_base.quat");
    stages->_velocity = ctx.Feature(p.object + ".linear_velocity_from_base");
    stages->_hand = ctx.Feature(p.handDistance);
    for (std::string const& tip : p.tipDistances) {
      stages->_tips.push_back(ctx.Feature(tip));
    }
    stages->_bucketKey = ctx.Random(kBucketKey);
    stages->_goalOut = ctx.Output("goal", 7, /*isPose*/ true);
    stages->_bucketOut = ctx.Output("bucket", 3);
    stages->_stageOut = ctx.Output("stage", 7);
    stages->_graspedOut = ctx.Output("grasped", 1);
    stages->_liftedOut = ctx.Output("lifted", 1);
    stages->_releasedOut = ctx.Output("released", 1);
    stages->_inBucketOut = ctx.Output("in_bucket", 1);
    stages->_flightTimeOut = ctx.Output("flight_time", 1);
    stages->_landedOut = ctx.Output("landed", 1);
    stages->_failedOut = ctx.Output("throw_failed", 1);
    stages->_droppedOut = ctx.Output("dropped", 1);
    return ctx.Failed() ? nullptr : std::move(stages);
  }

  void Reset(StepContext& ctx) override {
    _goals = 0;
    ClearStages();
    DrawBucket(ctx);
    _landed = false;
    _failed = false;
    _dropped = false;
    Write(ctx);
  }

  void Sense(StepContext& ctx) override {
    Vec3 const position = Read3(ctx.Feature(_position));
    double const dt = ctx.Dt();
    double const lowest = position[2] - LowestOffset(ctx.Feature(_rotation));
    bool const onTable = lowest - _p.tableTop <= _p.contactDistance &&
        position[0] >= _p.tableBox[0][0] && position[0] <= _p.tableBox[0][1] &&
        position[1] >= _p.tableBox[1][0] && position[1] <= _p.tableBox[1][1];
    bool const anyHand = AnyAtMost(ctx.Feature(_hand), _p.contactDistance);
    int tips = 0;
    bool thumb = false;
    for (std::size_t t = 0; t < _tips.size(); ++t) {
      bool const touching = AnyAtMost(ctx.Feature(_tips[t]), _p.contactDistance);
      tips += touching ? 1 : 0;
      thumb = thumb || (touching && static_cast<int>(t) == _p.thumb);
    }
    bool const graspNow = tips >= *_p.graspMinTips && thumb && !onTable;
    _grasped = _grasped || graspNow;
    _lifted = _lifted ||
        (lowest - _p.tableTop > _p.liftClearance && (graspNow || !*_p.liftRequiresGrasp));

    _noContactS = anyHand ? 0.0 : _noContactS + dt;
    if (!_released && _grasped && _lifted && _noContactS >= *_p.releaseDebounceS) {
      _released = true;
      _releasePosition = position;
    }
    if (_released && anyHand) {
      _released = false;
    }
    if (!_released) {
      _flightS = 0.0;
    }

    Vec3 const rel{position[0] - _bucket[0], position[1] - _bucket[1], position[2] - _bucket[2]};
    double const along =
        std::clamp((rel[2] - _p.bucketFloorTop) / (_p.bucketHeight - _p.bucketFloorTop), 0.0, 1.0);
    double const innerRadius =
        _p.bucketFloorRadius + along * (_p.bucketRimRadius - _p.bucketFloorRadius);
    _inBucket = std::hypot(rel[0], rel[1]) <= innerRadius - _p.bucketMargin &&
        rel[2] >= _p.bucketFloorTop && rel[2] <= _p.bucketHeight;
    if (_released && !_inBucket && !onTable) {
      _flightS += dt;
    }
    double const across =
        std::hypot(position[0] - _releasePosition[0], position[1] - _releasePosition[1]);
    bool const validFlight = _released && _flightS >= *_p.minFlightS && across >= *_p.minFlightM;
    double const speed = std::sqrt([&] {
      Vec3 const v = Read3(ctx.Feature(_velocity));
      return v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    }());
    bool const settled = _inBucket && validFlight && !anyHand && speed <= *_p.settleSpeed;
    _settledS = settled ? _settledS + dt : 0.0;
    _landed = settled && _settledS >= *_p.landedHoldS - 1e-9;
    bool const low =
        position[2] < std::min(_bucket[2] - 0.02, _p.tableTop - 0.1) || position[2] < 0.05;
    _failed = _released && (onTable || (low && !_inBucket));
    _dropped = !_released && position[2] < _p.tableTop - _p.dropBelow;
    Write(ctx);
  }

  void Update(StepContext& ctx) override {
    if (!_landed) {
      return;
    }
    ++_goals;
    ClearStages();
    DrawBucket(ctx);
    _landed = false;
    Write(ctx);
  }

 private:
  /* How far the object's lowest point lies below its centre: half its posed box's extent along z.
   */
  [[nodiscard]] double LowestOffset(mochi::Span<float const> q) const {
    double const x = q[0];
    double const y = q[1];
    double const z = q[2];
    double const w = q[3];
    std::array<double, 3> const row{
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)};
    double offset = 0.0;
    for (int i = 0; i < 3; ++i) {
      offset += std::abs(row[i]) * 0.5 * _p.objectSize[i];
    }
    return offset;
  }

  void ClearStages() {
    _grasped = false;
    _lifted = false;
    _released = false;
    _inBucket = false;
    _noContactS = 0.0;
    _flightS = 0.0;
    _settledS = 0.0;
    _releasePosition = {};
  }

  void DrawBucket(StepContext& ctx) {
    uint64_t random = ctx.Random(_bucketKey, _goals);
    mochi::Real3 translation{};
    for (int i = 0; i < 3; ++i) {
      _bucket[i] = robotics::Uniform(random, _p.bucketBox[i][0], _p.bucketBox[i][1]);
      translation[i] = static_cast<mochi::real>(_bucket[i]);
    }
    ctx.Place(
        _bucketObject,
        mochi::TransformRT{mochi::Quaternion::FromRotationVector(mochi::Real3{}), translation});
  }

  void Write(StepContext& ctx) const {
    mochi::Span<float> const goal = ctx.Output(_goalOut);
    mochi::Span<float> const bucket = ctx.Output(_bucketOut);
    for (int i = 0; i < 3; ++i) {
      bucket[i] = static_cast<float>(_bucket[i]);
      goal[i] = static_cast<float>(_bucket[i] + (i == 2 ? _p.goalHeight : 0.0));
    }
    goal[3] = 0.0f;
    goal[4] = 0.0f;
    goal[5] = 0.0f;
    goal[6] = 1.0f;
    mochi::Span<float> const stage = ctx.Output(_stageOut);
    stage[0] = _grasped ? 1.0f : 0.0f;
    stage[1] = _released ? 1.0f : 0.0f;
    stage[2] = _inBucket ? 1.0f : 0.0f;
    stage[3] = static_cast<float>(_flightS);
    for (int i = 0; i < 3; ++i) {
      stage[4 + i] = bucket[i];
    }
    ctx.Output(_graspedOut)[0] = stage[0];
    ctx.Output(_liftedOut)[0] = _lifted ? 1.0f : 0.0f;
    ctx.Output(_releasedOut)[0] = stage[1];
    ctx.Output(_inBucketOut)[0] = stage[2];
    ctx.Output(_flightTimeOut)[0] = stage[3];
    ctx.Output(_landedOut)[0] = _landed ? 1.0f : 0.0f;
    ctx.Output(_failedOut)[0] = _failed ? 1.0f : 0.0f;
    ctx.Output(_droppedOut)[0] = _dropped ? 1.0f : 0.0f;
  }

  dexhand::ThrowStagesParams _p;
  int _bucketObject = -1;
  int _position = -1;
  int _rotation = -1;
  int _velocity = -1;
  int _hand = -1;
  std::vector<int> _tips;
  int _bucketKey = -1;
  int _goalOut = -1;
  int _bucketOut = -1;
  int _stageOut = -1;
  int _graspedOut = -1;
  int _liftedOut = -1;
  int _releasedOut = -1;
  int _inBucketOut = -1;
  int _flightTimeOut = -1;
  int _landedOut = -1;
  int _failedOut = -1;
  int _droppedOut = -1;
  // This episode's state.
  int64_t _goals = 0;
  Vec3 _bucket{};
  bool _grasped = false;
  bool _lifted = false;
  bool _released = false;
  bool _inBucket = false;
  bool _landed = false;
  bool _failed = false;
  bool _dropped = false;
  double _noContactS = 0.0;
  double _flightS = 0.0;
  double _settledS = 0.0;
  Vec3 _releasePosition{};
};

} // namespace

void RegisterDexhandThrowKinds(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = kThrowStages, .make = &ThrowStages::Make});
}

} // namespace superdex::lab
