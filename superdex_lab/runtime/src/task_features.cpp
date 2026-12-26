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

#include "task_features.h"

#include "dr/apply.h"
#include "pose_features.h"

#include <superdex_lab/names.h>

#include <superdex_robotics/sensors/sensor_base.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/quaternion_utils.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab {

using namespace names;

namespace {

// What a contact feature counts: links touching the actor, or touching anything else.
constexpr std::string_view kAnyOtherPrefix = "any.other_than.";
constexpr std::string_view kAnyPrefix = "any.";
constexpr std::string_view kCountOtherPrefix = "count.other_than.";

bool StartsWith(std::string_view text, std::string_view prefix) {
  return text.starts_with(prefix);
}

std::string NoFeature(std::string_view name) {
  return "no feature '" + std::string{name} + "'";
}

/* Yaw of a rotation's x axis about base z. */
mochi::real Yaw(mochi::Quaternion const& q) {
  mochi::Matrix3x3r const m = mochi::ToMatrix3x3(q);
  return std::atan2(m[1][0], m[0][0]);
}

/* The longest key of `map` that `name` starts with followed by '.', and the rest of `name`. */
template <typename Map>
typename Map::const_iterator
MatchPrefix(Map const& map, std::string_view name, std::string_view& rest) {
  auto best = map.end();
  for (auto it = map.begin(); it != map.end(); ++it) {
    std::string_view const key = it->first;
    if (name.size() > key.size() && StartsWith(name, key) && name[key.size()] == '.' &&
        (best == map.end() || key.size() > best->first.size())) {
      best = it;
    }
  }
  if (best != map.end()) {
    rest = name.substr(best->first.size() + 1);
  }
  return best;
}

/* The distance (m) between two points, in double, as the manipulation tasks reckon it. */
double Distance(mochi::Real3 const& a, mochi::Real3 const& b) {
  double sum = 0.0;
  for (int i = 0; i < 3; ++i) {
    double const d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    sum += d * d;
  }
  return std::sqrt(sum);
}

/* The world axis most parallel to `gravity` (in world axes). */
int VerticalAxis(mochi::Real3 const& gravity) {
  int vertical = 0;
  for (int i = 1; i < 3; ++i) {
    if (std::abs(gravity[i]) > std::abs(gravity[vertical])) {
      vertical = i;
    }
  }
  return vertical;
}

/* The distance (m) between two points in world axes over the two axes most perpendicular to
   `gravity`, in double. */
double
HorizontalDistance(mochi::Real3 const& a, mochi::Real3 const& b, mochi::Real3 const& gravity) {
  int const vertical = VerticalAxis(gravity);
  double sum = 0.0;
  for (int i = 0; i < 3; ++i) {
    double const d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    sum += i == vertical ? 0.0 : d * d;
  }
  return std::sqrt(sum);
}

using Pose = std::function<mochi::TransformRT()>;

/* The scene's pose `name` in the task's frame, if its own is known (see FeatureScene). */
Pose InTaskFrame(std::string_view name, FeatureScene const& scene) {
  Pose const& pose = scene.poses.find(name)->second;
  auto const own = scene.poseFrames.find(name);
  if (own == scene.poseFrames.end() || own->second.robot == scene.taskRobot) {
    return pose;
  }
  return [pose, worldFromOwn = own->second.worldFromBase, worldFromTask = scene.worldFromBase] {
    return mochi::Invert(worldFromTask()) * worldFromOwn() * pose();
  };
}

/* The scene's poses `a` and `b` in one frame: their own if they share it, else the task's, which
   `inWorld` needs in any case. As they are if either's frame isn't known. */
std::pair<Pose, Pose> InOneFrame(
    std::string_view a,
    std::string_view b,
    FeatureScene const& scene,
    bool inWorld = false) {
  auto const frameA = scene.poseFrames.find(a);
  auto const frameB = scene.poseFrames.find(b);
  if (frameA == scene.poseFrames.end() || frameB == scene.poseFrames.end() ||
      (frameA->second.robot == frameB->second.robot && !inWorld)) {
    return {scene.poses.find(a)->second, scene.poses.find(b)->second};
  }
  return {InTaskFrame(a, scene), InTaskFrame(b, scene)};
}

/* The reader for distance feature `rest` of pose `name` (see FeatureScene), or an empty one. */
FeatureReader
DistanceReader(std::string_view rest, std::string_view name, FeatureScene const& scene) {
  if (rest == kDisplacement && scene.atEpisodeStart) {
    Pose const& pose = scene.poses.find(name)->second;
    return {1, [pose, start = scene.atEpisodeStart(pose)](mochi::Span<float> out) {
              out[0] =
                  static_cast<float>(Distance(pose().GetTranslation(), start().GetTranslation()));
            }};
  }
  if (StartsWith(rest, kHorizontalOffsetFromPrefix)) {
    auto const frame = scene.poses.find(rest.substr(kHorizontalOffsetFromPrefix.size()));
    if (frame == scene.poses.end() || !scene.worldFromBase || !scene.gravity) {
      return {};
    }
    auto const both = InOneFrame(name, frame->first, scene, /*inWorld*/ true);
    return {
        2,
        [pose = both.first, f = both.second, base = scene.worldFromBase, gravity = scene.gravity](
            mochi::Span<float> out) {
          mochi::TransformRT const worldFromBase = base();
          mochi::Real3 const a = worldFromBase.TransformPoint(pose().GetTranslation());
          mochi::Real3 const b = worldFromBase.TransformPoint(f().GetTranslation());
          int const vertical = VerticalAxis(worldFromBase.TransformDirection(gravity()));
          std::size_t k = 0;
          for (int i = 0; i < 3; ++i) {
            if (i != vertical) {
              out[k++] = static_cast<float>(
                  std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
            }
          }
        }};
  }
  bool const horizontal = StartsWith(rest, kHorizontalDistanceFromPrefix);
  if (!horizontal && !StartsWith(rest, kDistanceFromPrefix)) {
    return {};
  }
  auto const frame = scene.poses.find(
      rest.substr((horizontal ? kHorizontalDistanceFromPrefix : kDistanceFromPrefix).size()));
  if (frame == scene.poses.end()) {
    return {};
  }
  if (!horizontal) {
    auto const both = InOneFrame(name, frame->first, scene);
    return {1, [pose = both.first, f = both.second](mochi::Span<float> out) {
              out[0] = static_cast<float>(Distance(pose().GetTranslation(), f().GetTranslation()));
            }};
  }
  if (!scene.worldFromBase || !scene.gravity) {
    return {};
  }
  auto const both = InOneFrame(name, frame->first, scene, /*inWorld*/ true);
  return {
      1,
      [pose = both.first, f = both.second, base = scene.worldFromBase, gravity = scene.gravity](
          mochi::Span<float> out) {
        mochi::TransformRT const worldFromBase = base();
        out[0] = static_cast<float>(HorizontalDistance(
            worldFromBase.TransformPoint(pose().GetTranslation()),
            worldFromBase.TransformPoint(f().GetTranslation()),
            worldFromBase.TransformDirection(gravity())));
      }};
}

/* The reader for pose feature `rest` of the scene's pose `name`, or an empty one. */
FeatureReader PoseReader(std::string_view rest, std::string_view name, FeatureScene const& scene) {
  Pose const& own = scene.poses.find(name)->second;
  for (auto const& [suffix, feature] :
       {std::pair{kTranslationFromBase, PoseFeature::Translation},
        std::pair{kRotationFromBaseQuat, PoseFeature::Quaternion},
        std::pair{kRotationFromBaseQuatUnique, PoseFeature::QuaternionUnique},
        std::pair{kRotationFromBaseRot6d, PoseFeature::Rotation6d}}) {
    if (rest == suffix) {
      return {PoseFeatureWidth(feature), [pose = own, f = feature](mochi::Span<float> out) {
                WritePoseFeature(pose(), f, out);
              }};
    }
  }
  // The pose in another pose's frame: its translation, or its rotation as a quaternion or rot6d.
  if (StartsWith(rest, kTranslationInPrefix) || StartsWith(rest, kRotationInPrefix)) {
    bool const translation = StartsWith(rest, kTranslationInPrefix);
    std::string_view frameName =
        rest.substr((translation ? kTranslationInPrefix : kRotationInPrefix).size());
    PoseFeature feature = PoseFeature::Translation;
    if (!translation) {
      std::size_t const dot = frameName.rfind('.');
      std::string_view const form =
          dot == std::string_view::npos ? std::string_view{} : frameName.substr(dot + 1);
      frameName = frameName.substr(0, dot);
      if (form == "quat") {
        feature = PoseFeature::Quaternion;
      } else if (form == "rot6d") {
        feature = PoseFeature::Rotation6d;
      } else {
        return {};
      }
    }
    auto const frame = scene.poses.find(frameName);
    if (frame == scene.poses.end()) {
      return {};
    }
    auto const both = InOneFrame(name, frameName, scene);
    return {
        PoseFeatureWidth(feature),
        [pose = both.first, f = both.second, feature](mochi::Span<float> out) {
          WritePoseFeature(mochi::Invert(f()) * pose(), feature, out);
        }};
  }
  if (StartsWith(rest, kTranslationFromPrefix)) {
    auto const frame = scene.poses.find(rest.substr(kTranslationFromPrefix.size()));
    if (frame != scene.poses.end()) {
      auto const both = InOneFrame(name, frame->first, scene);
      return {3, [pose = both.first, f = both.second](mochi::Span<float> out) {
                mochi::TransformRT const reference = f();
                mochi::TransformRT const p = pose();
                for (int i = 0; i < 3; ++i) {
                  out[i] =
                      static_cast<float>(p.GetTranslation()[i] - reference.GetTranslation()[i]);
                }
              }};
    }
  }
  if (StartsWith(rest, kRotationErrorToPrefix) && rest.ends_with(kRot6dMjlabSuffix)) {
    constexpr std::string_view kInBaseSuffix = ".in_base";
    std::string_view const goalName = rest.substr(
        kRotationErrorToPrefix.size(),
        rest.size() - kRotationErrorToPrefix.size() - kRot6dMjlabSuffix.size());
    auto goal = scene.poses.find(goalName);
    // A pose's own name may end in the suffix too, so it comes first.
    bool const inBase = goal == scene.poses.end() && goalName.ends_with(kInBaseSuffix);
    if (inBase) {
      goal = scene.poses.find(goalName.substr(0, goalName.size() - kInBaseSuffix.size()));
    }
    if (goal != scene.poses.end() && (inBase || scene.worldFromBase)) {
      auto const both = InOneFrame(name, goal->first, scene, /*inWorld*/ !inBase);
      return {
          6,
          [pose = both.first, g = both.second, base = scene.worldFromBase, inBase](
              mochi::Span<float> out) {
            mochi::Quaternion const basis = inBase ? mochi::Quaternion{} : base().GetRotation();
            mochi::Matrix3x3r const m = mochi::ToMatrix3x3(
                basis * pose().GetRotation() * (basis * g().GetRotation()).GetConjugate());
            for (int r = 1; r < 3; ++r) {
              for (int c = 0; c < 3; ++c) {
                out[3 * (r - 1) + c] = static_cast<float>(m[r][c]);
              }
            }
          }};
    }
  }
  if (StartsWith(rest, kYawFromPrefix)) {
    std::string_view const tail = rest.substr(kYawFromPrefix.size());
    std::size_t const dot = tail.rfind(kSinCosSuffix);
    if (dot != std::string_view::npos) {
      auto const frame = scene.poses.find(tail.substr(0, dot));
      std::string const fold{tail.substr(dot + kSinCosSuffix.size())};
      char* end = nullptr;
      long const n = std::strtol(fold.c_str(), &end, 10);
      if (frame != scene.poses.end() && !fold.empty() && *end == '\0' && n > 0) {
        auto const both = InOneFrame(name, frame->first, scene);
        return {2, [pose = both.first, f = both.second, n](mochi::Span<float> out) {
                  mochi::real const yaw = static_cast<mochi::real>(n) *
                      (Yaw(pose().GetRotation()) - Yaw(f().GetRotation()));
                  out[0] = static_cast<float>(std::sin(yaw));
                  out[1] = static_cast<float>(std::cos(yaw));
                }};
      }
    }
  }
  return DistanceReader(rest, name, scene);
}

/* The reader for velocity feature `rest` of `twist`, or an empty one. */
FeatureReader VelocityReader(std::string_view rest, std::function<Twist()> const& twist) {
  for (auto const& [suffix, angular] :
       {std::pair{kLinearVelocityFromBase, false}, std::pair{kAngularVelocityFromBase, true}}) {
    if (rest == suffix) {
      return {3, [twist, a = angular](mochi::Span<float> out) {
                Twist const t = twist();
                mochi::Real3 const& v = a ? t.angular : t.linear;
                for (int i = 0; i < 3; ++i) {
                  out[i] = static_cast<float>(v[i]);
                }
              }};
    }
  }
  return {};
}

/* The reader for kinetic energy feature `rest` of `energy`, or an empty one. */
FeatureReader KineticEnergyReader(
    std::string_view rest,
    std::function<KineticEnergy()> const& energy) {
  for (auto const& [suffix, part] :
       {std::pair{kKineticEnergyTranslation, &KineticEnergy::translation},
        std::pair{kKineticEnergySpin, &KineticEnergy::spin},
        std::pair{kKineticEnergyWobble, &KineticEnergy::wobble}}) {
    if (rest == suffix) {
      return {1, [energy, p = part](mochi::Span<float> out) {
                out[0] = static_cast<float>(energy().*p);
              }};
    }
  }
  return {};
}

/* Reads a group's joint positions: its joints', or with `measurement` the positions of the
   sensor's latest sample (see FeatureScene::JointGroup::measurement and MeasuredPositions). */
class JointReader {
 public:
  JointReader(FeatureScene::JointGroup const& g, robotics::SensorBase const* measurement)
      : _actor{g.actor},
        _dofs{g.dofs},
        _measurement{measurement},
        _joints{measurement != nullptr ? MeasuredJoints(measurement->GetFormat()).size() : 0},
        _indices{g.measuredIndices},
        _pose(g.actor != nullptr ? g.actor->GetNumDofs() : 0) {}

  void Read() {
    mochi::Span<float const> const positions = _measurement != nullptr
        ? MeasuredPositions(_measurement->Latest().Floats(), _joints)
        : mochi::Span<float const>{};
    if (!positions.empty()) {
      for (std::size_t i = 0; i < _dofs.size(); ++i) {
        _pose[_dofs[i]] = positions[_indices[i]];
      }
      return;
    }
    // Without a measurement, or before its first sample, the simulation's.
    _actor->GetArticulatedPose({_pose.data(), _pose.size()}, mochi::ErrorAssert{});
  }
  [[nodiscard]] mochi::real operator[](int i) const {
    return _pose[_dofs[i]];
  }

 private:
  mochi::Actor const* _actor = nullptr;
  std::vector<int> _dofs;
  robotics::SensorBase const* _measurement = nullptr;
  std::size_t _joints = 0;
  std::vector<int> _indices;
  std::vector<mochi::real> _pose;
};

/* Reads the positions of `count` consecutive DOFs of an articulated actor, starting at
   `firstDof`. */
FeatureReader JointPositionReader(mochi::Actor const* actor, int firstDof, int count) {
  return {
      count,
      [actor, firstDof, count, pose = std::vector<mochi::real>(actor->GetNumDofs())](
          mochi::Span<float> out) mutable {
        actor->GetArticulatedPose(
            mochi::Span<mochi::real>{pose.data(), pose.size()}, mochi::ErrorAssert{});
        for (int i = 0; i < count; ++i) {
          out[i] = static_cast<float>(pose[firstDof + i]);
        }
      }};
}

/* The group's joint limits, one [lower, upper] per joint. */
std::vector<mochi::Real2> Limits(FeatureScene::JointGroup const& g) {
  std::vector<mochi::Real2> all(g.actor->GetNumDofs());
  g.actor->GetArticulatedDofLimits({all.data(), all.size()}, mochi::ErrorAssert{});
  std::vector<mochi::Real2> limits(g.dofs.size());
  for (std::size_t i = 0; i < g.dofs.size(); ++i) {
    limits[i] = all[g.dofs[i]];
  }
  return limits;
}

/* Each of a group's soft limits, the middle of its range plus or minus `factor` of its half
   range. */
std::vector<mochi::Real2> SoftLimits(FeatureScene::JointGroup const& g, double factor) {
  std::vector<mochi::Real2> soft = Limits(g);
  for (mochi::Real2& limit : soft) {
    mochi::real const center = mochi::real{0.5} * (limit[0] + limit[1]);
    mochi::real const half =
        static_cast<mochi::real>(factor) * mochi::real{0.5} * (limit[1] - limit[0]);
    limit = {center - half, center + half};
  }
  return soft;
}

/* A joint mapped from `range` to [-1, 1], unclipped: past ±1 outside the range. */
mochi::real Unclipped(mochi::real q, mochi::Real2 const& range) {
  mochi::real const center = mochi::real{0.5} * (range[0] + range[1]);
  mochi::real const half = mochi::real{0.5} * (range[1] - range[0]);
  return (q - center) / (half + mochi::real{1e-6});
}

/* A joint mapped from its soft limits to [-1, 1], clipped. */
mochi::real Normalized(mochi::real q, mochi::Real2 const& soft) {
  return std::clamp(Unclipped(q, soft), mochi::real{-1}, mochi::real{1});
}

/* The ranges `.joints.normalized` and `.target_error.normalized` map to [-1, 1]: each joint's full
   range under normalizedHardLimits, its soft limits otherwise. */
std::vector<mochi::Real2> NormalizedRanges(
    FeatureScene::JointGroup const& g,
    FeatureOptions const& options) {
  return options.normalizedHardLimits ? Limits(g) : SoftLimits(g, options.softLimitFactor);
}

/* A joint mapped from `range` to [-1, 1]: clamped (Normalized) unless `clip` is false. */
mochi::real Mapped(mochi::real q, mochi::Real2 const& range, bool clip) {
  return clip ? Normalized(q, range) : Unclipped(q, range);
}

/* The reader for filter feature `rest` of `g` (`filter.<part>`, see FeatureScene), or an empty one.
 */
FeatureReader FilterReader(std::string_view rest, FeatureScene::JointGroup const& g) {
  constexpr std::string_view kFromInitial = ".from_initial";
  bool const fromInitial = rest.ends_with(kFromInitial);
  std::string_view const part =
      fromInitial ? rest.substr(0, rest.size() - kFromInitial.size()) : rest;
  constexpr std::array<std::string_view, 4> kParts{
      "filter.position", "filter.velocity", "filter.acceleration", "filter.stop"};
  auto const at = std::find(kParts.begin(), kParts.end(), part);
  int const count = static_cast<int>(g.dofs.size());
  if (at == kParts.end() ||
      (fromInitial &&
       (*at == "filter.velocity" || *at == "filter.acceleration" ||
        std::cmp_not_equal(g.initial.size(), count)))) {
    return {};
  }
  std::size_t const index = static_cast<std::size_t>(at - kParts.begin());
  std::vector<mochi::real> const offset =
      fromInitial ? g.initial : std::vector<mochi::real>(static_cast<std::size_t>(count), 0);
  return {count, [state = g.filter, index, offset](mochi::Span<float> out) {
            mochi::Span<double const> const values = state()[index];
            for (std::size_t i = 0; i < out.size(); ++i) {
              out[i] = i < values.size() ? static_cast<float>(values[i] - offset[i]) : 0.0f;
            }
          }};
}

/* The reader for joint group feature `rest` of `g`, or an empty one, with `error` set when the
   feature exists but `options` do not allow it. */
FeatureReader GroupReader(
    std::string_view rest,
    FeatureScene::JointGroup const& g,
    FeatureOptions const& options,
    std::string& error) {
  mochi::Actor const* const actor = g.actor;
  std::vector<int> const& dofs = g.dofs;
  int const count = static_cast<int>(dofs.size());
  bool const contiguous = !dofs.empty() && dofs.back() - dofs.front() + 1 == count &&
      std::is_sorted(dofs.begin(), dofs.end());
  std::vector<mochi::real> buffer(actor != nullptr ? actor->GetNumDofs() : 0);
  bool const positions = rest == kJoints || rest == kJointsFromInitial || rest == kJointsSinCos ||
      rest == kJointsSoftLimitViolation || rest == kJointsNormalized ||
      rest == kTargetErrorNormalized || rest == kTargetOffset || rest == kReferenceOffset;
  robotics::SensorBase const* const measurement =
      options.measured && positions ? g.measurement : nullptr;
  JointReader reader{g, measurement};
  if (rest == kJoints && measurement == nullptr && contiguous) {
    return JointPositionReader(actor, dofs.front(), count);
  }
  if (rest == kJoints) {
    return {count, [count, reader](mochi::Span<float> out) mutable {
              reader.Read();
              for (int i = 0; i < count; ++i) {
                out[i] = static_cast<float>(reader[i]);
              }
            }};
  }
  if (rest == kJointsFromInitial && static_cast<int>(g.initial.size()) == count) {
    return {count, [initial = g.initial, reader](mochi::Span<float> out) mutable {
              reader.Read();
              for (std::size_t i = 0; i < initial.size(); ++i) {
                out[i] = static_cast<float>(reader[static_cast<int>(i)] - initial[i]);
              }
            }};
  }
  if (rest == kJointsSinCos) {
    return {2 * count, [count, reader](mochi::Span<float> out) mutable {
              reader.Read();
              for (int i = 0; i < count; ++i) {
                out[2 * i] = static_cast<float>(std::sin(reader[i]));
                out[2 * i + 1] = static_cast<float>(std::cos(reader[i]));
              }
            }};
  }
  if (rest == kJointVelocities) {
    return {count, [actor, dofs, buffer](mochi::Span<float> out) mutable {
              actor->GetArticulatedJointVelocities(
                  {buffer.data(), buffer.size()}, mochi::ErrorAssert{});
              for (std::size_t i = 0; i < dofs.size(); ++i) {
                out[i] = static_cast<float>(buffer[dofs[i]]);
              }
            }};
  }
  if (rest == kJointsSoftLimitViolation) {
    return {
        count,
        [soft = SoftLimits(g, options.softLimitFactor), reader](mochi::Span<float> out) mutable {
          reader.Read();
          for (std::size_t i = 0; i < soft.size(); ++i) {
            mochi::real const q = reader[static_cast<int>(i)];
            out[i] = static_cast<float>(
                std::max(soft[i][0] - q, mochi::real{0}) +
                std::max(q - soft[i][1], mochi::real{0}));
          }
        }};
  }
  if (rest == kJointsNormalized) {
    return {
        count,
        [limits = NormalizedRanges(g, options), clip = options.normalizedClip, reader](
            mochi::Span<float> out) mutable {
          reader.Read();
          for (std::size_t i = 0; i < limits.size(); ++i) {
            out[i] = static_cast<float>(Mapped(reader[static_cast<int>(i)], limits[i], clip));
          }
        }};
  }
  if (rest == kTargetErrorNormalized && g.targets != nullptr) {
    return {
        count,
        [limits = NormalizedRanges(g, options),
         clip = options.normalizedClip,
         targets = g.targets,
         reader](mochi::Span<float> out) mutable {
          reader.Read();
          for (std::size_t i = 0; i < limits.size(); ++i) {
            out[i] = static_cast<float>(
                Mapped(reader[static_cast<int>(i)], limits[i], clip) -
                Mapped((*targets)[i], limits[i], clip));
          }
        }};
  }
  if (rest == "target_limit_excess" && g.targets != nullptr) {
    return {count, [limits = Limits(g), targets = g.targets](mochi::Span<float> out) {
              for (std::size_t i = 0; i < limits.size(); ++i) {
                mochi::real const z = (*targets)[i];
                out[i] = static_cast<float>(
                    std::max(limits[i][0] - z, mochi::real{0}) +
                    std::max(z - limits[i][1], mochi::real{0}));
              }
            }};
  }
  if (rest == kTargetOffset && g.targets != nullptr) {
    return {count, [targets = g.targets, count, reader](mochi::Span<float> out) mutable {
              reader.Read();
              for (int i = 0; i < count; ++i) {
                out[i] = static_cast<float>((*targets)[i] - reader[i]);
              }
            }};
  }
  if (rest == kEffort && g.efforts) {
    if (!options.record) {
      error = "it is a record feature: the effort is the last physics substep's";
      return {};
    }
    return {count, [efforts = g.efforts, dofs](mochi::Span<float> out) {
              mochi::Span<mochi::real const> const all = efforts();
              for (std::size_t i = 0; i < dofs.size(); ++i) {
                out[i] = static_cast<float>(all[dofs[i]]);
              }
            }};
  }
  if (rest == kEffortRatio && g.efforts && g.effortLimit) {
    if (!options.record) {
      error = "it is a record feature: the effort is the last physics substep's";
      return {};
    }
    return {count, [efforts = g.efforts, limit = g.effortLimit, dofs](mochi::Span<float> out) {
              mochi::Span<mochi::real const> const all = efforts();
              for (std::size_t i = 0; i < dofs.size(); ++i) {
                mochi::real const l = limit(dofs[i]);
                out[i] = l > 0 ? static_cast<float>(std::abs(all[dofs[i]]) / l) : 0.0f;
              }
            }};
  }
  if (rest == kReferenceOffset && g.reference) {
    // The reference minus the measured joints, as target_offset: the controller's tracking error.
    return {
        count, [reference = g.reference, count = count, reader](mochi::Span<float> out) mutable {
          reader.Read();
          mochi::Span<mochi::real const> const now = reference();
          for (int i = 0; i < count; ++i) {
            out[i] = static_cast<std::size_t>(i) < now.size()
                ? static_cast<float>(now[static_cast<std::size_t>(i)] - reader[i])
                : 0.0f;
          }
        }};
  }
  bool const clip = rest == kClipRatio && g.efforts && g.effortClip;
  bool const rating = rest == kEffortVsRating && g.efforts && g.effortRating;
  if (clip || rating) {
    if (!options.record) {
      error = "it is a record feature: the effort is the last physics substep's";
      return {};
    }
    return {
        count,
        [efforts = g.efforts, limit = clip ? g.effortClip : g.effortRating, dofs](
            mochi::Span<float> out) {
          mochi::Span<mochi::real const> const all = efforts();
          for (std::size_t i = 0; i < dofs.size(); ++i) {
            mochi::real const l = limit(dofs[i]);
            out[i] = l > 0 ? static_cast<float>(std::abs(all[dofs[i]]) / l) : 0.0f;
          }
        }};
  }
  if (rest.starts_with(kPoseTrackingError) && g.poseError) {
    // The pair, or one of its parts: ".position" (m) or ".rotation" (rad).
    std::string_view const part = rest.substr(kPoseTrackingError.size());
    if (part.empty()) {
      return {2, [pose = g.poseError](mochi::Span<float> out) {
                std::array<double, 2> const e = pose();
                out[0] = static_cast<float>(e[0]);
                out[1] = static_cast<float>(e[1]);
              }};
    }
    if (part == ".position" || part == ".rotation") {
      std::size_t const index = part == ".position" ? 0 : 1;
      return {1, [pose = g.poseError, index](mochi::Span<float> out) {
                out[0] = static_cast<float>(pose()[index]);
              }};
    }
  }
  if (rest == kJointTarget && g.targets != nullptr) {
    return {count, [targets = g.targets, count](mochi::Span<float> out) {
              for (int i = 0; i < count; ++i) {
                out[i] = static_cast<float>((*targets)[i]);
              }
            }};
  }
  if (g.filter) {
    return FilterReader(rest, g);
  }
  return {};
}

constexpr mochi::real kContactTolerance = 1e-6;

/* The actors whose contacts count as contacts from `actor`: an articulated task object's links,
   else the actor itself. */
std::vector<mochi::Actor const*> ContactSources(
    mochi::Actor const* actor,
    FeatureScene const& scene) {
  auto const links = scene.objectLinks.find(actor);
  if (links == scene.objectLinks.end()) {
    return {actor};
  }
  return {links->second.begin(), links->second.end()};
}

/* The actor handles whose contacts count as `actor`'s (see ContactSources). */
std::vector<mochi::ActorHandle> SourceHandles(
    mochi::Actor const* actor,
    FeatureScene const& scene) {
  std::vector<mochi::ActorHandle> handles;
  for (mochi::Actor const* const source : ContactSources(actor, scene)) {
    handles.push_back(source->GetHandle());
  }
  return handles;
}

/* The contact force [N, world axes] on `link` from any of `sources`. */
mochi::Real3 ContactForceFrom(
    mochi::Actor const* link,
    std::vector<mochi::Actor const*> const& sources,
    mochi::Error& error) {
  mochi::Real3 force{};
  for (mochi::Actor const* source : sources) {
    force += link->GetContactForceFromActorWorld(source, error);
  }
  return force;
}

/* The skin bones' segments: from each bone's link origin to its child's, and for the last `leaves`
   bones, from the child's origin on as far again (see FeatureScene::skinBoneLeaves). */
std::vector<std::pair<mochi::Real3, mochi::Real3>> BoneSegments(
    std::vector<std::pair<mochi::Actor const*, mochi::Actor const*>> const& bones,
    std::size_t leaves) {
  std::vector<std::pair<mochi::Real3, mochi::Real3>> segments;
  segments.reserve(bones.size());
  for (std::size_t b = 0; b < bones.size(); ++b) {
    mochi::Real3 const start = bones[b].first->GetRootTransform().GetTranslation();
    mochi::Real3 const end = bones[b].second->GetRootTransform().GetTranslation();
    segments.emplace_back(b + leaves < bones.size() ? start : end, end - start);
  }
  return segments;
}

/* The index of the segment nearest `p`. */
std::size_t NearestBone(
    mochi::Real3 const& p,
    std::vector<std::pair<mochi::Real3, mochi::Real3>> const& segments) {
  std::size_t nearest = 0;
  mochi::real best = std::numeric_limits<mochi::real>::infinity();
  for (std::size_t b = 0; b < segments.size(); ++b) {
    auto const& [start, along] = segments[b];
    mochi::real const t = std::clamp(
        mochi::Dot(p - start, along) / std::max(mochi::NormSqr(along), mochi::real{1e-12}),
        mochi::real{0},
        mochi::real{1});
    mochi::real const d = mochi::NormSqr(p - start - t * along);
    if (d < best) {
      best = d;
      nearest = b;
    }
  }
  return nearest;
}

/* Per skin bone, whether its points count for one of `links`: the bone's link is one, or with
   skinContactBones a link welded to it is (see FeatureScene::skinBoneLinks). */
std::vector<bool> OwnedBones(std::vector<mochi::Actor*> const& links, FeatureScene const& scene) {
  std::vector<bool> owned;
  for (std::size_t b = 0; b < scene.skinBones.size(); ++b) {
    auto const isRead = [&links](mochi::Actor const* link) {
      return std::find(links.begin(), links.end(), link) != links.end();
    };
    owned.push_back(
        scene.skinBoneLinks.empty()
            ? isRead(scene.skinBones[b].first)
            : std::any_of(scene.skinBoneLinks[b].begin(), scene.skinBoneLinks[b].end(), isRead));
  }
  return owned;
}

/* A scene actor's contact points with a robot's skin, read for some of the robot's links: whether
   one lies nearest a bone of those links (see FeatureScene::skinBones). The points are the
   object's, or the skin's own when the object has no contact sample points (an Sdf collider) or is
   no task object (with skinContactBones). */
struct SkinContacts {
  /// The actor whose contact points are read: the object, else the skin.
  mochi::Actor const* pointsOf = nullptr;
  mochi::ActorHandle skin{};
  /// When the skin's points are read, the object's actors (an articulated task object's links,
  /// else the object itself) the points must touch; empty when the object's own are read.
  std::vector<mochi::ActorHandle> sources;
  std::vector<std::pair<mochi::Actor const*, mochi::Actor const*>> bones;
  std::size_t leaves = 0;
  /// Per bone, whether its points count for the links read.
  std::vector<bool> owned;
  /// See FeatureScene::solved.
  bool const* solved = nullptr;

  [[nodiscard]] bool Touches() const {
    if (owned.empty()) {
      return false;
    }
    mochi::Error unsolved = SolveError(solved);
    mochi::Span<mochi::ContactPoint const> const points = pointsOf->GetContactPointsWorld(unsolved);
    if (!unsolved.IsOK() || points.empty()) {
      return false;
    }
    std::vector<std::pair<mochi::Real3, mochi::Real3>> const segments = BoneSegments(bones, leaves);
    for (mochi::ContactPoint const& point : points) {
      if (point.actorA != skin && point.actorB != skin) {
        continue;
      }
      mochi::ActorHandle const other = point.actorA == skin ? point.actorB : point.actorA;
      if (!sources.empty() && std::find(sources.begin(), sources.end(), other) == sources.end()) {
        continue;
      }
      if (owned[NearestBone(point.actorA == skin ? point.posA : point.posB, segments)]) {
        return true;
      }
    }
    return false;
  }
};

/* The skin contacts feature `name` of `links` reads with `actor`: none when no bone counts for the
   links, or `actor` is no task object without skinContactBones. */
SkinContacts SkinContactsOf(
    std::string_view name,
    std::vector<mochi::Actor*> const& links,
    mochi::Actor const* actor,
    FeatureScene const& scene,
    std::string& error) {
  auto const object = std::find_if(
      scene.objects.begin(), scene.objects.end(), [&](auto const& o) { return o.second == actor; });
  bool const isObject = object != scene.objects.end();
  SkinContacts skin{
      .pointsOf = actor,
      .skin = scene.skin->GetHandle(),
      .bones = scene.skinBones,
      .leaves = scene.skinBoneLeaves,
      .owned = OwnedBones(links, scene),
      .solved = scene.solved};
  bool const any = std::find(skin.owned.begin(), skin.owned.end(), true) != skin.owned.end();
  if ((!isObject && scene.skinBoneLinks.empty()) || !any) {
    return {};
  }
  mochi::Error status;
  if (isObject) {
    object->second->RegisterQuery(mochi::QueryType::ContactPoints, status);
    if (status.IsOK()) {
      return skin;
    }
  }
  mochi::Error skinStatus;
  scene.skin->RegisterQuery(mochi::QueryType::ContactPoints, skinStatus);
  if (!skinStatus.IsOK()) {
    error = "'" + std::string{name} +
        "': " + (status.IsOK() ? skinStatus.GetDescription() : status.GetDescription());
    return {};
  }
  skin.pointsOf = scene.skin;
  skin.sources = SourceHandles(actor, scene);
  return skin;
}

/* The reader for contact feature `rest` (after "contact.") of `links`, or an empty one with `error`
   set. A link set's links that cannot touch anything (no contact points) are left out. */
FeatureReader ContactReader(
    std::string_view name,
    std::vector<mochi::Actor*> links,
    bool linkSet,
    std::string_view rest,
    FeatureScene const& scene,
    FeatureOptions const& options,
    std::string& error) {
  bool const other = StartsWith(rest, kAnyOtherPrefix) || StartsWith(rest, kCountOtherPrefix);
  bool const any = StartsWith(rest, kAnyPrefix);
  if (!any && !other) {
    error = NoFeature(name);
    return {};
  }
  if (!options.record) {
    error = "'" + std::string{name} +
        "' is a record feature: after a step it describes the physics solve before the "
        "components moved the scene";
    return {};
  }
  std::size_t const prefix = StartsWith(rest, kAnyOtherPrefix) ? kAnyOtherPrefix.size()
      : any                                                    ? kAnyPrefix.size()
                                                               : kCountOtherPrefix.size();
  mochi::Actor const* const actor = scene.actor ? scene.actor(rest.substr(prefix)) : nullptr;
  if (actor == nullptr) {
    error = "'" + std::string{name} + "' names no actor of the scene";
    return {};
  }
  // On a skinned robot, a task object's contact points with the skin, at the bones of the links.
  SkinContacts skin;
  if (any && !other && scene.skin != nullptr && !scene.skinBones.empty()) {
    skin = SkinContactsOf(name, links, actor, scene, error);
    if (!error.empty()) {
      return {};
    }
  }
  std::vector<mochi::Actor*> touching;
  for (mochi::Actor* const link : links) {
    mochi::Error status;
    link->RegisterQuery(mochi::QueryType::TotalContactForce, status);
    if (status.IsOK()) {
      touching.push_back(link);
    } else if (!linkSet && skin.owned.empty()) {
      error = "'" + std::string{name} + "': " + status.GetDescription();
      return {};
    }
  }
  if (touching.empty() && skin.owned.empty()) {
    error = "'" + std::string{name} + "': none of its links can touch anything";
    return {};
  }
  links = std::move(touching);
  // No contact until a step since the scene's state was captured or restored has solved.
  return {
      1,
      [links,
       sources = ContactSources(actor, scene),
       any,
       other,
       skin = std::move(skin),
       solved = scene.solved](mochi::Span<float> out) {
        int touching = 0;
        for (mochi::Actor const* const link : links) {
          mochi::Error unsolved = SolveError(solved);
          mochi::Real3 const from = ContactForceFrom(link, sources, unsolved);
          mochi::Real3 const total = link->GetContactForceWorld(unsolved);
          if (unsolved.IsOK() &&
              (other ? mochi::NormSqr(total - from) > kContactTolerance * kContactTolerance
                     : mochi::NormSqr(from) > 0)) {
            ++touching;
          }
        }
        if (touching == 0 && skin.Touches()) {
          touching = 1;
        }
        out[0] = static_cast<float>(any ? std::min(touching, 1) : touching);
      }};
}

/* How a contact force feature reads the force: its norm, or its vector in base axes. */
enum class ForceForm { Norm, FromBase };

FeatureReader ContactForceReader(
    std::string_view name,
    std::vector<mochi::Actor*> links,
    std::string_view other,
    ForceForm form,
    FeatureScene const& scene,
    std::function<mochi::TransformRT()> base,
    FeatureOptions const& options,
    std::string& error);

constexpr std::string_view kContactForceSumPrefix = "contact_force_sum.";
constexpr std::string_view kContactForceOtherThanPrefix = "contact_force_other_than.";
constexpr std::string_view kArticulation = "articulation";

/* With skinContactBones, the contact forces between a robot's skin and some scene actors at the
   bones of some links (see FeatureScene::skinBoneLinks): each point counts once, at its nearest
   bone, for that bone's weld group (links that move as one body); per actor and group, the norm
   of the force the points carry, summed. As `contact_force_sum` sums each link's norm, pushes on
   different bodies add up rather than cancel. */
struct SkinForces {
  mochi::Actor const* skinActor = nullptr;
  mochi::ActorHandle skin{};
  /// Per actor, its handles (an articulated task object's links, else the actor itself).
  std::vector<std::vector<mochi::ActorHandle>> sources;
  std::vector<std::pair<mochi::Actor const*, mochi::Actor const*>> bones;
  std::size_t leaves = 0;
  /// Per bone, whether its points count for the links read; empty when none does.
  std::vector<bool> owned;
  /// Per bone, its weld group's index, of `groups`.
  std::vector<std::size_t> group;
  std::size_t groups = 0;
  /// See FeatureScene::solved.
  bool const* solved = nullptr;

  [[nodiscard]] double Sum() const {
    if (owned.empty()) {
      return 0.0;
    }
    mochi::Error unsolved = SolveError(solved);
    mochi::Span<mochi::ContactPoint const> const points =
        skinActor->GetContactPointsWorld(unsolved);
    if (!unsolved.IsOK() || points.empty()) {
      return 0.0;
    }
    std::vector<std::pair<mochi::Real3, mochi::Real3>> const segments = BoneSegments(bones, leaves);
    std::vector<mochi::Real3> forces(sources.size() * groups, mochi::Real3{});
    for (mochi::ContactPoint const& point : points) {
      if (point.actorA != skin && point.actorB != skin) {
        continue;
      }
      mochi::ActorHandle const other = point.actorA == skin ? point.actorB : point.actorA;
      for (std::size_t a = 0; a < sources.size(); ++a) {
        if (std::find(sources[a].begin(), sources[a].end(), other) == sources[a].end()) {
          continue;
        }
        std::size_t const b = NearestBone(point.actorA == skin ? point.posA : point.posB, segments);
        if (owned[b]) {
          forces[a * groups + group[b]] += point.force;
        }
      }
    }
    double sum = 0.0;
    for (mochi::Real3 const& force : forces) {
      sum += mochi::Norm(force);
    }
    return sum;
  }
};

/* The skin forces feature `name` of `links` reads from `actors`: none when no bone counts for the
   links. */
SkinForces SkinForcesOf(
    std::string_view name,
    std::vector<mochi::Actor*> const& links,
    std::vector<mochi::Actor const*> const& actors,
    FeatureScene const& scene,
    std::string& error) {
  SkinForces skin{
      .skinActor = scene.skin,
      .skin = scene.skin->GetHandle(),
      .bones = scene.skinBones,
      .leaves = scene.skinBoneLeaves,
      .owned = OwnedBones(links, scene),
      .solved = scene.solved};
  if (std::find(skin.owned.begin(), skin.owned.end(), true) == skin.owned.end()) {
    return {};
  }
  // A bone's links are its weld group in link order, so the first names the group.
  std::vector<mochi::Actor const*> firsts;
  for (std::vector<mochi::Actor const*> const& counted : scene.skinBoneLinks) {
    mochi::Actor const* const first = counted.empty() ? nullptr : counted.front();
    auto const at = std::find(firsts.begin(), firsts.end(), first);
    skin.group.push_back(static_cast<std::size_t>(at - firsts.begin()));
    if (at == firsts.end()) {
      firsts.push_back(first);
    }
  }
  skin.groups = firsts.size();
  mochi::Error status;
  scene.skin->RegisterQuery(mochi::QueryType::ContactPoints, status);
  if (!status.IsOK()) {
    error = "'" + std::string{name} + "': " + status.GetDescription();
    return {};
  }
  for (mochi::Actor const* const actor : actors) {
    skin.sources.push_back(SourceHandles(actor, scene));
  }
  return skin;
}

/* The reader for `links:<glob>.contact_force_sum.<others>`, or an empty one with `error` set. */
FeatureReader ContactForceSumReader(
    std::string_view name,
    std::string_view glob,
    std::string_view others,
    FeatureScene const& scene,
    FeatureOptions const& options,
    std::string& error) {
  if (!options.record) {
    error = "'" + std::string{name} + "' is a record feature";
    return {};
  }
  std::vector<mochi::Actor const*> actors;
  std::vector<mochi::Actor const*> sources;
  while (!others.empty()) {
    std::size_t const bar = others.find('|');
    std::string_view const other = others.substr(0, bar);
    mochi::Actor const* const actor = scene.actor ? scene.actor(other) : nullptr;
    if (actor == nullptr) {
      error = "'" + std::string{name} + "' names no actor '" + std::string{other} + "'";
      return {};
    }
    actors.push_back(actor);
    for (mochi::Actor const* const source : ContactSources(actor, scene)) {
      sources.push_back(source);
    }
    others = bar == std::string_view::npos ? std::string_view{} : others.substr(bar + 1);
  }
  std::vector<mochi::Actor*> touching;
  std::vector<mochi::Actor*> matched;
  auto const addIfItCanTouch = [&touching](mochi::Actor* actor) {
    mochi::Error status;
    actor->RegisterQuery(mochi::QueryType::TotalContactForce, status);
    if (status.IsOK()) {
      touching.push_back(actor);
    }
  };
  for (auto const& [link, actor] : scene.links) {
    if (dr::GlobMatch(glob, link)) {
      addIfItCanTouch(actor);
      matched.push_back(actor);
    }
  }
  for (auto const& [link, actor] : scene.heldLinks) {
    if (dr::GlobMatch(glob, link)) {
      addIfItCanTouch(actor);
    }
  }
  bool const readsSkin = scene.skin != nullptr && dr::GlobMatch(glob, kArticulation);
  if (readsSkin) {
    addIfItCanTouch(scene.skin);
  }
  // With skinContactBones, the skin's points at the bones of the matched links, unless the set
  // reads the whole skin already.
  SkinForces skinForces;
  if (!readsSkin && scene.skin != nullptr && !scene.skinBoneLinks.empty()) {
    skinForces = SkinForcesOf(name, matched, actors, scene, error);
    if (!error.empty()) {
      return {};
    }
  }
  if ((touching.empty() && skinForces.owned.empty()) || actors.empty()) {
    error = "'" + std::string{name} + "': no link of the set can touch, or no actor named";
    return {};
  }
  return {
      1,
      [touching, sources, skinForces = std::move(skinForces), solved = scene.solved](
          mochi::Span<float> out) {
        double sum = 0.0;
        for (mochi::Actor const* const link : touching) {
          for (mochi::Actor const* const source : sources) {
            mochi::Error unsolved = SolveError(solved);
            mochi::Real3 const force = link->GetContactForceFromActorWorld(source, unsolved);
            if (unsolved.IsOK()) {
              sum += mochi::Norm(force);
            }
          }
        }
        out[0] = static_cast<float>(sum + skinForces.Sum());
      }};
}

/* The reader for `links:<glob>.contact_force_other_than.<others>`, or an empty one with `error`
   set: per link of the set that can touch (held bots' links and a skinned robot's articulation
   included, as for contact_force_sum), the norm of its contact force from everything but the named
   actors (N); 0 for a link with no solved contact yet (before the first physics step). */
FeatureReader ContactForceOtherThanReader(
    std::string_view name,
    std::string_view glob,
    std::string_view others,
    FeatureScene const& scene,
    FeatureOptions const& options,
    std::string& error) {
  if (!options.record) {
    error = "'" + std::string{name} + "' is a record feature";
    return {};
  }
  std::vector<mochi::Actor const*> sources;
  while (!others.empty()) {
    std::size_t const bar = others.find('|');
    std::string_view const other = others.substr(0, bar);
    mochi::Actor const* const actor = scene.actor ? scene.actor(other) : nullptr;
    if (actor == nullptr) {
      error = "'" + std::string{name} + "' names no actor '" + std::string{other} + "'";
      return {};
    }
    for (mochi::Actor const* const source : ContactSources(actor, scene)) {
      if (std::ranges::find(sources, source) != sources.end()) {
        error = "'" + std::string{name} + "' names actor '" + std::string{other} + "' twice";
        return {};
      }
      sources.push_back(source);
    }
    others = bar == std::string_view::npos ? std::string_view{} : others.substr(bar + 1);
  }
  std::vector<mochi::Actor*> touching;
  auto const addIfItCanTouch = [&touching](mochi::Actor* actor) {
    mochi::Error status;
    actor->RegisterQuery(mochi::QueryType::TotalContactForce, status);
    if (status.IsOK()) {
      touching.push_back(actor);
    }
  };
  for (auto const& [link, actor] : scene.links) {
    if (dr::GlobMatch(glob, link)) {
      addIfItCanTouch(actor);
    }
  }
  for (auto const& [link, actor] : scene.heldLinks) {
    if (dr::GlobMatch(glob, link)) {
      addIfItCanTouch(actor);
    }
  }
  if (scene.skin != nullptr && dr::GlobMatch(glob, kArticulation)) {
    addIfItCanTouch(scene.skin);
  }
  if (touching.empty() || sources.empty()) {
    error = "'" + std::string{name} + "': no link of the set can touch, or no actor named";
    return {};
  }
  return {
      static_cast<int>(touching.size()),
      [touching, sources, solved = scene.solved](mochi::Span<float> out) {
        for (std::size_t i = 0; i < touching.size(); ++i) {
          mochi::Error unsolved = SolveError(solved);
          mochi::Real3 const from = ContactForceFrom(touching[i], sources, unsolved);
          mochi::Real3 const total = touching[i]->GetContactForceWorld(unsolved);
          out[i] = unsolved.IsOK() ? static_cast<float>(mochi::Norm(total - from)) : 0.0f;
        }
      }};
}

/* The reader for `links:<glob>.center_of_mass.<rest>` (`rest` without that prefix), or an empty one
   with `error` set. */
FeatureReader CenterOfMassReader(
    std::string_view name,
    std::string_view glob,
    std::string_view rest,
    FeatureScene const& scene,
    std::string& error) {
  bool const centroid = StartsWith(rest, kCentroidDistanceFromPrefix);
  auto const frame = scene.poses.find(
      rest.substr((centroid ? kCentroidDistanceFromPrefix : kMeanDistanceFromPrefix).size()));
  if ((!centroid && !StartsWith(rest, kMeanDistanceFromPrefix)) || frame == scene.poses.end() ||
      !scene.worldFromBase) {
    error = NoFeature(name);
    return {};
  }
  std::vector<mochi::Actor const*> links;
  for (auto const& [link, actor] : scene.links) {
    if (dr::GlobMatch(glob, link)) {
      links.push_back(actor);
    }
  }
  if (links.empty()) {
    error = "'" + std::string{name} + "' matches no link of the robot";
    return {};
  }
  return {
      1,
      [links = std::move(links),
       f = InTaskFrame(frame->first, scene),
       base = scene.worldFromBase,
       centroid](mochi::Span<float> out) {
        mochi::Real3 const target = base().TransformPoint(f().GetTranslation());
        std::array<double, 3> sum{};
        double distances = 0.0;
        for (mochi::Actor const* link : links) {
          mochi::Error unread;
          mochi::Real3 const com = link->GetCenterOfMassTransform(unread).GetTranslation();
          if (!unread.IsOK()) {
            out[0] = std::numeric_limits<float>::quiet_NaN();
            return;
          }
          distances += Distance(com, target);
          for (int i = 0; i < 3; ++i) {
            sum[i] += static_cast<double>(com[i]);
          }
        }
        double const count = static_cast<double>(links.size());
        double squares = 0.0;
        for (int i = 0; i < 3; ++i) {
          double const d = sum[i] / count - static_cast<double>(target[i]);
          squares += d * d;
        }
        out[0] = static_cast<float>(centroid ? std::sqrt(squares) : distances / count);
      }};
}

/* The reader for `links:<glob>.angular_momentum`, or an empty one with `error` set. */
FeatureReader AngularMomentumReader(
    std::string_view name,
    std::string_view glob,
    FeatureScene const& scene,
    std::string& error) {
  std::vector<mochi::Actor const*> links;
  for (auto const& [link, actor] : scene.links) {
    mochi::Error massless;
    if (dr::GlobMatch(glob, link) && actor->GetMass(massless) > 0 && massless.IsOK()) {
      links.push_back(actor);
    }
  }
  if (links.empty()) {
    error = "'" + std::string{name} + "' matches no link of the robot with mass";
    return {};
  }
  struct Body {
    double mass;
    std::array<double, 3> com, velocity, spin;
  };
  std::vector<Body> scratch;
  scratch.reserve(links.size());
  return {
      3, [links = std::move(links), bodies = std::move(scratch)](mochi::Span<float> out) mutable {
        bodies.clear();
        double mass = 0.0;
        std::array<double, 3> com{}, velocity{};
        for (mochi::Actor const* link : links) {
          mochi::Error unread;
          Body b{.mass = link->GetMass(unread)};
          mochi::TransformRT const atCom = link->GetCenterOfMassTransform(unread);
          mochi::Real3 const v = link->GetLinearVelocity(unread);
          mochi::Real3 const w = link->GetAngularVelocity(unread);
          mochi::Real6 const i = link->GetRigidMomentOfInertiaLocal(unread);
          if (!unread.IsOK()) {
            std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
            return;
          }
          // R I Rᵀ ω: ω in the link's axes, times I, back to the world.
          mochi::Real3 const local = atCom.TransformDirectionInverse(w);
          double const lx = local[0], ly = local[1], lz = local[2];
          mochi::Real3 const spinLocal{
              static_cast<mochi::real>(i[0] * lx + i[1] * ly + i[2] * lz),
              static_cast<mochi::real>(i[1] * lx + i[3] * ly + i[4] * lz),
              static_cast<mochi::real>(i[2] * lx + i[4] * ly + i[5] * lz)};
          mochi::Real3 const spin = atCom.TransformDirection(spinLocal);
          mochi::Real3 const c = atCom.GetTranslation();
          for (int k = 0; k < 3; ++k) {
            b.com[k] = c[k];
            b.velocity[k] = v[k];
            b.spin[k] = spin[k];
            com[k] += b.mass * c[k];
            velocity[k] += b.mass * v[k];
          }
          mass += b.mass;
          bodies.push_back(b);
        }
        for (int k = 0; k < 3; ++k) {
          com[k] /= mass;
          velocity[k] /= mass;
        }
        std::array<double, 3> total{};
        for (Body const& b : bodies) {
          std::array<double, 3> const r{b.com[0] - com[0], b.com[1] - com[1], b.com[2] - com[2]};
          std::array<double, 3> const p{
              b.mass * (b.velocity[0] - velocity[0]),
              b.mass * (b.velocity[1] - velocity[1]),
              b.mass * (b.velocity[2] - velocity[2])};
          total[0] += r[1] * p[2] - r[2] * p[1] + b.spin[0];
          total[1] += r[2] * p[0] - r[0] * p[2] + b.spin[1];
          total[2] += r[0] * p[1] - r[1] * p[0] + b.spin[2];
        }
        for (int k = 0; k < 3; ++k) {
          out[k] = static_cast<float>(total[k]);
        }
      }};
}

/* The reader for `links:<glob>.surface_distance_to_<entity>` (`entity` without that prefix), or
   an empty one with `error` set. */
FeatureReader SurfaceDistanceReader(
    std::string_view name,
    std::string_view glob,
    std::string_view entity,
    FeatureScene const& scene,
    std::string& error) {
  // A link keeps every n/128-th of its n surface vertices.
  constexpr int kSurfacePoints = 128;
  mochi::Actor const* const target = scene.entity ? scene.entity(entity) : nullptr;
  if (target == nullptr) {
    error = "'" + std::string{name} + "' names no entity '" + std::string{entity} + "'";
    return {};
  }
  struct Link {
    mochi::Actor const* actor = nullptr;
    std::vector<mochi::Real3> local;
  };
  std::vector<Link> links;
  for (auto const& [linkName, actor] : scene.links) {
    if (!dr::GlobMatch(glob, linkName)) {
      continue;
    }
    mochi::Span<mochi::real const> const coordinates = actor->GetSurfaceMesh().coordinates;
    int const vertices = static_cast<int>(coordinates.size() / 3);
    if (vertices == 0) {
      error = "'" + std::string{name} + "': link " + linkName + " has no surface mesh";
      return {};
    }
    Link link{.actor = actor};
    int const stride = std::max(1, vertices / kSurfacePoints);
    for (int i = 0; i < vertices; i += stride) {
      link.local.emplace_back(coordinates[3 * i], coordinates[3 * i + 1], coordinates[3 * i + 2]);
    }
    links.push_back(std::move(link));
  }
  if (links.empty()) {
    error = "'" + std::string{name} + "' matches no link of the robot";
    return {};
  }
  mochi::Real3 const probe = links.front().actor->GetRootTransform().GetTranslation();
  mochi::real probed = 0;
  mochi::Error status;
  target->GetPointsDistanceToSurface({&probe, 1}, {&probed, 1}, status);
  if (!status.IsOK()) {
    error = "'" + std::string{name} + "': entity '" + std::string{entity} +
        "' has no surface distances: " + status.GetDescription();
    return {};
  }
  int const width = static_cast<int>(links.size());
  return {
      width,
      [links = std::move(links),
       target,
       world = std::vector<mochi::Real3>{},
       distances = std::vector<mochi::real>{}](mochi::Span<float> out) mutable {
        for (std::size_t l = 0; l < links.size(); ++l) {
          mochi::TransformRT const pose = links[l].actor->GetRootTransform();
          std::vector<mochi::Real3> const& local = links[l].local;
          world.resize(local.size());
          distances.resize(local.size());
          for (std::size_t i = 0; i < local.size(); ++i) {
            world[i] = pose.TransformPoint(local[i]);
          }
          mochi::Error unread;
          target->GetPointsDistanceToSurface(
              {world.data(), world.size()}, {distances.data(), distances.size()}, unread);
          out[l] = unread.IsOK() ? static_cast<float>(*std::ranges::min_element(distances))
                                 : std::numeric_limits<float>::quiet_NaN();
        }
      }};
}

/* The reader for `links:<glob>.<rest>`, or an empty one with `error` set. */
FeatureReader LinkSetReader(
    std::string_view name,
    FeatureScene const& scene,
    FeatureOptions const& options,
    std::string& error) {
  std::string_view const set = name.substr(kLinksPrefix.size());
  // Alternatives may hold dots ("{left.link1,left.link2}"): the glob ends at the first dot after
  // them.
  std::size_t const close = set.starts_with('{') ? set.find('}') : 0;
  std::size_t const dot = set.find('.', close == std::string_view::npos ? 0 : close);
  std::string_view const glob = set.substr(0, dot);
  std::string_view const rest = dot == std::string_view::npos ? "" : set.substr(dot + 1);
  if (StartsWith(rest, kCenterOfMassPrefix)) {
    return CenterOfMassReader(name, glob, rest.substr(kCenterOfMassPrefix.size()), scene, error);
  }
  if (rest == kAngularMomentum) {
    return AngularMomentumReader(name, glob, scene, error);
  }
  if (StartsWith(rest, kSurfaceDistanceToPrefix)) {
    return SurfaceDistanceReader(
        name, glob, rest.substr(kSurfaceDistanceToPrefix.size()), scene, error);
  }
  if (StartsWith(rest, kContactForceSumPrefix)) {
    return ContactForceSumReader(
        name, glob, rest.substr(kContactForceSumPrefix.size()), scene, options, error);
  }
  if (StartsWith(rest, kContactForceOtherThanPrefix)) {
    return ContactForceOtherThanReader(
        name, glob, rest.substr(kContactForceOtherThanPrefix.size()), scene, options, error);
  }
  std::vector<mochi::Actor*> links;
  std::vector<FeatureReader> parts;
  for (auto const& [link, actor] : scene.links) {
    if (!dr::GlobMatch(glob, link)) {
      continue;
    }
    links.push_back(actor);
    if (StartsWith(rest, kContactForcePrefix) || StartsWith(rest, kContactForceFromBasePrefix)) {
      bool const fromBase = StartsWith(rest, kContactForceFromBasePrefix);
      auto const linkBase = scene.linkWorldFromBase.find(actor);
      parts.push_back(ContactForceReader(
          name,
          {actor},
          rest.substr(fromBase ? kContactForceFromBasePrefix.size() : kContactForcePrefix.size()),
          fromBase ? ForceForm::FromBase : ForceForm::Norm,
          scene,
          linkBase != scene.linkWorldFromBase.end() && linkBase->second ? linkBase->second
                                                                        : scene.worldFromBase,
          options,
          error));
      if (!parts.back()) {
        return {};
      }
      continue;
    }
    auto const pose = scene.poses.find(link);
    if (pose != scene.poses.end() && !StartsWith(rest, kContactPrefix)) {
      parts.push_back(PoseReader(rest, link, scene));
      auto const velocity = scene.velocities.find(link);
      if (!parts.back() && velocity != scene.velocities.end()) {
        parts.back() = VelocityReader(rest, velocity->second);
      }
      if (!parts.back()) {
        error = NoFeature(name);
        return {};
      }
    }
  }
  if (links.empty()) {
    error = "'" + std::string{name} + "' matches no link of the robot";
    return {};
  }
  if (StartsWith(rest, kContactPrefix)) {
    return ContactReader(
        name, links, /*linkSet*/ true, rest.substr(kContactPrefix.size()), scene, options, error);
  }
  int width = 0;
  for (FeatureReader const& part : parts) {
    width += part.width;
  }
  return {width, [parts = std::move(parts)](mochi::Span<float> out) {
            std::size_t offset = 0;
            for (FeatureReader const& part : parts) {
              auto const w = static_cast<std::size_t>(part.width);
              part.read(out.subspan(offset, w));
              offset += w;
            }
          }};
}

/* The reader for `<link>.contact_force.<actor>` (ForceForm::Norm) or
   `<link>.contact_force_from_base.<actor>` (ForceForm::FromBase), or an empty one with `error`
   set. */
FeatureReader ContactForceReader(
    std::string_view name,
    std::vector<mochi::Actor*> links,
    std::string_view other,
    ForceForm form,
    FeatureScene const& scene,
    std::function<mochi::TransformRT()> base,
    FeatureOptions const& options,
    std::string& error) {
  if (!options.record) {
    error = "'" + std::string{name} +
        "' is a record feature: after a step it describes the physics solve before the "
        "components moved the scene";
    return {};
  }
  mochi::Actor* const actor = scene.actor ? scene.actor(other) : nullptr;
  if (actor == nullptr) {
    error = "'" + std::string{name} + "' names no actor of the scene";
    return {};
  }
  std::vector<mochi::Actor*> queried;
  std::vector<mochi::Actor const*> unqueried;
  std::string linkError;
  for (mochi::Actor* const link : links) {
    mochi::Error status;
    link->RegisterQuery(mochi::QueryType::TotalContactForce, status);
    if (status.IsOK()) {
      queried.push_back(link);
    } else {
      if (linkError.empty()) {
        linkError = status.GetDescription();
      }
      unqueried.push_back(link);
    }
  }
  std::vector<mochi::Actor const*> sources = ContactSources(actor, scene);
  std::vector<mochi::Actor*> reverseSources;
  if (!unqueried.empty()) {
    // Static actors lack contact samples. Query the other side and negate the force.
    auto const otherLinks = scene.objectLinks.find(actor);
    std::vector<mochi::Actor*> const candidates = otherLinks != scene.objectLinks.end()
        ? otherLinks->second
        : std::vector<mochi::Actor*>{actor};
    for (mochi::Actor* const source : candidates) {
      mochi::Error status;
      source->RegisterQuery(mochi::QueryType::TotalContactForce, status);
      if (status.IsOK()) {
        reverseSources.push_back(source);
      }
    }
    if (reverseSources.empty()) {
      error = "'" + std::string{name} + "': " + linkError;
      return {};
    }
  }
  // Zero until a step since the scene's state was captured or restored has solved.
  auto const sum = [queried = std::move(queried),
                    unqueried = std::move(unqueried),
                    sources = std::move(sources),
                    reverseSources = std::move(reverseSources),
                    stepped = scene.solved](mochi::Real3& force) {
    bool solved = true;
    for (mochi::Actor const* const link : queried) {
      mochi::Error unsolved = SolveError(stepped);
      force += ContactForceFrom(link, sources, unsolved);
      solved = solved && unsolved.IsOK();
    }
    for (mochi::Actor const* const source : reverseSources) {
      mochi::Error unsolved = SolveError(stepped);
      force -= ContactForceFrom(source, unqueried, unsolved);
      solved = solved && unsolved.IsOK();
    }
    return solved;
  };
  if (form == ForceForm::Norm) {
    return {1, [sum](mochi::Span<float> out) {
              mochi::Real3 force{};
              out[0] = sum(force) ? static_cast<float>(mochi::Norm(force)) : 0.0f;
            }};
  }
  if (!base) {
    error = "'" + std::string{name} + "' needs the base frame, which the env does not offer";
    return {};
  }
  return {3, [sum, base = std::move(base)](mochi::Span<float> out) {
            mochi::Real3 force{};
            mochi::Real3 const fromBase =
                sum(force) ? base().GetRotation().GetConjugate() * force : mochi::Real3{};
            for (int i = 0; i < 3; ++i) {
              out[i] = static_cast<float>(fromBase[i]);
            }
          }};
}

/* A `dr` key: a DR key and, written `key[i]`, the one value it reads (-1: all). */
struct DrKey {
  std::string key;
  int index = -1;
};

std::vector<DrKey> DrKeys(std::vector<std::string> const& keys) {
  std::vector<DrKey> out;
  for (std::string const& key : keys) {
    std::size_t const open = key.rfind('[');
    char* end = nullptr;
    long const index =
        open == std::string::npos ? -1 : std::strtol(key.c_str() + open + 1, &end, 10);
    if (index >= 0 && end != nullptr && end[0] == ']' && end[1] == '\0') {
      out.push_back({key.substr(0, open), static_cast<int>(index)});
    } else {
      out.push_back({key});
    }
  }
  return out;
}

} // namespace

mochi::Error SolveError(bool const* solved) {
  mochi::Error error;
  MOCHI_ERROR_IF(solved != nullptr && !*solved, error, "no step has solved since the reset");
  return error;
}

mochi::Span<mochi::DynamicString const> MeasuredJoints(robotics::SensorFormat const& format) {
  return format.axes.empty() ? mochi::Span<mochi::DynamicString const>{}
                             : mochi::MakeConstSpan(format.axes.back().labels);
}

mochi::Span<float const> MeasuredPositions(mochi::Span<float const> values, std::size_t joints) {
  return 2 * joints <= values.size() ? values.subspan(0, joints) : mochi::Span<float const>{};
}

FeatureReader MakeFeatureReader(
    std::string_view name,
    FeatureScene const& scene,
    FeatureOptions const& options,
    std::string& error) {
  for (auto const& [feature, action] :
       {std::pair{kAction, scene.action}, std::pair{kActionPrevious, scene.previousAction}}) {
    if (name == feature && action != nullptr) {
      return {static_cast<int>(action->size()), [action](mochi::Span<float> out) {
                std::copy(action->begin(), action->end(), out.begin());
              }};
    }
  }
  if (auto const vector = scene.vectors.find(name); vector != scene.vectors.end()) {
    return vector->second;
  }
  if (name == kEpisodeProgress && scene.progress) {
    return {1, [progress = scene.progress](mochi::Span<float> out) {
              out[0] = static_cast<float>(progress());
            }};
  }
  if (name == kEpisodeStep && scene.steps) {
    return {
        1, [steps = scene.steps](mochi::Span<float> out) { out[0] = static_cast<float>(steps()); }};
  }
  if (name == kGravityFromBase && scene.gravity) {
    return {3, [gravity = scene.gravity](mochi::Span<float> out) {
              mochi::Real3 const g = gravity();
              for (int i = 0; i < 3; ++i) {
                out[i] = static_cast<float>(g[i]);
              }
            }};
  }
  // One DR entry's values; a name whose rest is no DR key is another feature's.
  if (StartsWith(name, kDrEntryPrefix) && scene.drValues) {
    std::string_view const key = name.substr(kDrEntryPrefix.size());
    if (auto const width = scene.drWidths.find(key); width != scene.drWidths.end()) {
      return {
          width->second, [key = std::string{key}, values = scene.drValues](mochi::Span<float> out) {
            // An entry that does not run (a startup entry a variant drops, a disabled event) drew
            // nothing.
            mochi::Span<float const> const drawn = values(key);
            for (std::size_t i = 0; i < out.size(); ++i) {
              out[i] = i < drawn.size() ? drawn[i] : std::numeric_limits<float>::quiet_NaN();
            }
          }};
    }
  }
  if (name == kDr && scene.drValues) {
    if (options.keys.empty()) {
      error = "'dr' needs \"keys\"";
      return {};
    }
    std::vector<DrKey> keys = DrKeys(options.keys);
    for (DrKey const& k : keys) {
      if (!k.key.empty() &&
          std::find(scene.drKeys.begin(), scene.drKeys.end(), k.key) == scene.drKeys.end()) {
        error = "'dr' reads key '" + k.key + "', which no DR entry declares";
        return {};
      }
    }
    return {
        static_cast<int>(options.keys.size()),
        [keys = std::move(keys), values = scene.drValues](mochi::Span<float> out) {
          for (std::size_t k = 0; k < keys.size(); ++k) {
            if (keys[k].key.empty()) {
              out[k] = 0.0f;
              continue;
            }
            mochi::Span<float const> drawn = values(keys[k].key);
            if (keys[k].index >= 0) {
              drawn = static_cast<std::size_t>(keys[k].index) < drawn.size()
                  ? drawn.subspan(static_cast<std::size_t>(keys[k].index), 1)
                  : mochi::Span<float const>{};
            }
            float sum = 0.0f;
            for (float const v : drawn) {
              sum += v;
            }
            out[k] = drawn.empty() ? 1.0f : sum / static_cast<float>(drawn.size());
          }
        }};
  }
  if (StartsWith(name, kLinksPrefix)) {
    return LinkSetReader(name, scene, options, error);
  }
  // A robot link's, else a task object's, contact feature.
  std::string_view linkRest;
  mochi::Actor* contactActor = nullptr;
  std::string contactOwner;
  std::function<mochi::TransformRT()> contactBase = scene.worldFromBase;
  if (auto const link = MatchPrefix(scene.links, name, linkRest); link != scene.links.end()) {
    contactActor = link->second;
    if (auto const found = scene.linkWorldFromBase.find(contactActor);
        found != scene.linkWorldFromBase.end() && found->second) {
      contactBase = found->second;
    }
  } else if (auto const object = MatchPrefix(scene.objects, name, linkRest);
             object != scene.objects.end()) {
    contactActor = object->second;
    contactOwner = object->first;
  }
  // An articulated task object's contact features are its links'.
  std::vector<mochi::Actor*> contactLinks{contactActor};
  if (auto const links = scene.objectLinks.find(contactActor); links != scene.objectLinks.end()) {
    contactLinks = links->second;
  }
  bool const linkSet = contactLinks.size() > 1;
  auto const ofContact = [&contactOwner](FeatureReader reader) {
    reader.owner = contactOwner;
    return reader;
  };
  if (contactActor != nullptr && StartsWith(linkRest, kContactForcePrefix)) {
    return ofContact(ContactForceReader(
        name,
        std::move(contactLinks),
        linkRest.substr(kContactForcePrefix.size()),
        ForceForm::Norm,
        scene,
        std::move(contactBase),
        options,
        error));
  }
  if (contactActor != nullptr && StartsWith(linkRest, kContactForceFromBasePrefix)) {
    return ofContact(ContactForceReader(
        name,
        std::move(contactLinks),
        linkRest.substr(kContactForceFromBasePrefix.size()),
        ForceForm::FromBase,
        scene,
        std::move(contactBase),
        options,
        error));
  }
  if (contactActor != nullptr && StartsWith(linkRest, kContactPrefix)) {
    return ofContact(ContactReader(
        name,
        std::move(contactLinks),
        linkSet,
        linkRest.substr(kContactPrefix.size()),
        scene,
        options,
        error));
  }
  std::string_view poseRest;
  std::string_view groupRest;
  auto const pose = MatchPrefix(scene.poses, name, poseRest);
  auto const ofPose = [&pose](FeatureReader reader) {
    reader.owner = pose->first;
    return reader;
  };
  auto const group = MatchPrefix(scene.jointGroups, name, groupRest);
  bool const groupFirst = group != scene.jointGroups.end() &&
      (pose == scene.poses.end() || group->first.size() >= pose->first.size());
  std::string refusal;
  if (groupFirst) {
    if (auto reader = GroupReader(groupRest, group->second, options, refusal)) {
      return reader;
    }
  }
  if (pose != scene.poses.end() && refusal.empty()) {
    if (auto reader = PoseReader(poseRest, pose->first, scene)) {
      return ofPose(std::move(reader));
    }
    auto const velocity = scene.velocities.find(pose->first);
    if (velocity != scene.velocities.end()) {
      if (auto reader = VelocityReader(poseRest, velocity->second)) {
        return ofPose(std::move(reader));
      }
    }
    auto const energy = scene.kineticEnergies.find(pose->first);
    if (energy != scene.kineticEnergies.end()) {
      if (FeatureReader reader = KineticEnergyReader(poseRest, energy->second)) {
        return ofPose(std::move(reader));
      }
    }
  }
  if (group != scene.jointGroups.end() && !groupFirst) {
    if (auto reader = GroupReader(groupRest, group->second, options, refusal)) {
      return reader;
    }
  }
  if (!refusal.empty()) {
    error = "'" + std::string{name} + "': " + refusal;
    return {};
  }
  error = NoFeature(name);
  return {};
}

bool ParseFloat(std::string_view text, float& value) {
  // Not std::from_chars: libc++ has the floating-point one from macOS 26 only.
  if (text.empty() || text.front() == '+' || text.find_first_of("xX") != std::string_view::npos) {
    return false;
  }
  std::istringstream in{std::string{text}};
  in.imbue(std::locale::classic());
  in >> std::noskipws >> value;
  return !in.fail() && in.eof();
}

} // namespace superdex::lab
