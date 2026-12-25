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

// TaskEnv::Impl: domain randomization, resets and restored frames.
#include "task_env_impl.h"

namespace superdex::lab {

using robotics::Bot;
using robotics::ControllerBase;
using robotics::ControllerHandle;
using robotics::Derive;
using robotics::DREpisodeEntry;
using robotics::kTaskRootParentName;
using robotics::Normal;
using robotics::ParseSeed;
using robotics::ResolvedSpawn;
using robotics::SensorHandle;
using robotics::SensorJointEncoder;
using robotics::Uniform;

namespace {

// The draw of the step an env's first episode starts at (see RandomInitialStep).
constexpr std::string_view kInitialStepKey = "initial_step";

constexpr std::string_view kStationKey = "station";

constexpr std::string_view kBasePoseKey = "base_pose";

/* An actor's surface mesh as triangles in the frame `frameFromWorld` (positions from Mochi, then
   double; polygons fanned), for the exact checks (bodyExact, selfExact). */
depen_geometry::Mesh AuditMesh(Actor const& actor, TransformRT const& frameFromWorld) {
  depen_geometry::Mesh out;
  MeshDataView const m = actor.GetSurfaceMesh();
  TransformRT const frameFromActor = frameFromWorld * actor.GetRootTransform();
  for (std::size_t n = 0; n + 2 < m.coordinates.size(); n += 3) {
    Real3 const p = frameFromActor.TransformPoint(
        Real3{m.coordinates[n], m.coordinates[n + 1], m.coordinates[n + 2]});
    out.v.push_back({p[0], p[1], p[2]});
  }
  int const per = m.nodesPerElement;
  int const nodes = static_cast<int>(out.v.size());
  for (std::size_t e = 0; per >= 3 && e + per <= m.connectivity.size(); e += per) {
    for (int k = 1; k + 1 < per; ++k) {
      std::array<int, 3> const t{
          static_cast<int>(m.connectivity[e]),
          static_cast<int>(m.connectivity[e + k]),
          static_cast<int>(m.connectivity[e + k + 1])};
      if (t[0] < nodes && t[1] < nodes && t[2] < nodes) {
        out.t.push_back(t);
      }
    }
  }
  return out;
}

/* A direction uniform on the unit sphere. */
Real3 RandomDirection(uint64_t& rng) {
  for (;;) {
    double const x = Normal(rng);
    double const y = Normal(rng);
    double const z = Normal(rng);
    double const n = std::sqrt(x * x + y * y + z * z);
    if (n > 1e-9) {
      return Real3{static_cast<real>(x / n), static_cast<real>(y / n), static_cast<real>(z / n)};
    }
  }
}

// How far beyond a DOF's limits a restored joint position may lie (rad or m), for contact.
constexpr double kJointLimitSlack = 0.02;

// The recorded controller targets a frame bank restore holds (see BindContext::Frames).
constexpr std::string_view kJointPositionTargetField = "joint_position_target";

constexpr std::string_view kTargetTranslationField = "target_translation_xyz";

constexpr std::string_view kTargetQuaternionField = "target_quaternion_xyzw";

constexpr std::string_view kClosureTargetField = "closure_target";

static_assert(names::kTaskRoot == kTaskRootParentName);

/* The reset rule's bounds of an object in its first actor's frame: its surface's, or an
   articulated object's links' surfaces' as they lie now (see ResetValidity). */
Bounds ObjectBounds(Actor const& object, std::vector<Actor*> const& links) {
  Bounds bounds;
  if (links.empty()) {
    bounds.Add(object.GetSurfaceMesh().coordinates, TransformRT{});
    return bounds;
  }
  TransformRT const objectFromWorld = Invert(object.GetRootTransform());
  for (Actor const* link : links) {
    bounds.Add(link->GetSurfaceMesh().coordinates, objectFromWorld * link->GetRootTransform());
  }
  return bounds;
}

/* Whether a vertex of a link's surface lies deeper than `depth` inside `bounds`, an object's box in
   its frame (see ResetValidity). */
bool Overlaps(
    Actor const& object,
    Bounds const& bounds,
    std::vector<Actor const*> const& links,
    double depth) {
  if (bounds.empty) {
    return false;
  }
  std::array<double, 3> center{};
  std::array<double, 3> inner{};
  for (std::size_t k = 0; k < 3; ++k) {
    center[k] = 0.5 * (bounds.lo[k] + bounds.hi[k]);
    inner[k] = 0.5 * (bounds.hi[k] - bounds.lo[k]) - depth;
    if (inner[k] <= 0.0) {
      return false;
    }
  }
  TransformRT const objectFromWorld = Invert(object.GetRootTransform());
  for (Actor const* link : links) {
    TransformRT const objectFromLink = objectFromWorld * link->GetRootTransform();
    Span<real const> const surface = link->GetSurfaceMesh().coordinates;
    for (std::size_t n = 0; n + 2 < surface.size(); n += 3) {
      Real3 const p =
          objectFromLink.TransformPoint(Real3{surface[n], surface[n + 1], surface[n + 2]});
      if (std::abs(p[0] - center[0]) < inner[0] && std::abs(p[1] - center[1]) < inner[1] &&
          std::abs(p[2] - center[2]) < inner[2]) {
        return true;
      }
    }
  }
  return false;
}

/* The step an env's first episode starts at under randomInitialStep, as RSL-RL's
   `init_at_random_ep_len`: uniform in [0, maxSteps), drawn from the episode's seed. */
int RandomInitialStep(uint64_t episodeSeed, int maxSteps) {
  uint64_t rng = Derive(episodeSeed, kInitialStepKey);
  return std::min(static_cast<int>(Uniform(rng, 0.0, maxSteps)), maxSteps - 1);
}

/* The joints' encoder offsets: each joint encoder of the target's bot in the measurement graph
   (SENSOR_JOINT_ENCODER) reads each target joint with its offset, and so does each LAB_JOINT_PD,
   LAB_JOINT_ACTUATORS, LAB_SHARED_IK_ARM or other robotics::JointMeasurementOffsets (JSC_V3,
   OSC_V3) that drives a target DOF (see their SetMeasurementOffsets), so that measured features
   and controllers see the same reading; the robot driver's gravity and the shared IK read each
   joint with its driving controller's offset (see RobotControllers::MeasurementOffset). Other
   controllers read the true positions; an encoder's other joints keep their offsets. */
class JointEncoderOffset final : public dr::Applier {
 public:
  /* A LAB_JOINT_PD, a LAB_JOINT_ACTUATORS, a LAB_SHARED_IK_ARM or another
     robotics::JointMeasurementOffsets (e.g. JSC_V3 or OSC_V3; exactly one set) and the target DOFs
     it drives, with their indices among the target's. */
  struct Driven {
    LabJointPd* controller = nullptr;
    LabJointActuators* actuators = nullptr;
    LabSharedIkArm* sharedArm = nullptr;
    robotics::JointMeasurementOffsets* osc = nullptr;
    ControllerBase const* base = nullptr;
    std::vector<int> dofs;
    std::vector<std::size_t> values;
  };
  /* A joint encoder, the number of joints it reads, and the target's joints among them: their
     indices in its output and their DOFs' indices among the target's. */
  struct Encoder {
    SensorJointEncoder* sensor = nullptr;
    std::size_t joints = 0;
    std::vector<int32_t> outputs;
    std::vector<std::size_t> values;
  };

  JointEncoderOffset(std::vector<Driven> driven, std::vector<Encoder> encoders)
      : _driven{std::move(driven)}, _encoders{std::move(encoders)} {
    for (Driven const& d : _driven) {
      for (int const dof : d.dofs) {
        _writes.push_back({.object = d.base, .name = "measurement_offset", .index = dof});
      }
    }
    for (Encoder const& e : _encoders) {
      for (int32_t const k : e.outputs) {
        _writes.push_back({.object = e.sensor, .name = "offset", .index = k});
      }
    }
  }

  void Apply(Span<real const> value, superdex::Error& error) override {
    for (Driven const& d : _driven) {
      _offsets.clear();
      for (std::size_t const i : d.values) {
        _offsets.push_back(value[value.size() == 1 ? 0 : i]);
      }
      Span<int const> const dofs{d.dofs.data(), d.dofs.size()};
      Span<real const> const offsets{_offsets.data(), _offsets.size()};
      if (d.controller != nullptr) {
        d.controller->SetMeasurementOffsets(dofs, offsets, error);
      } else if (d.actuators != nullptr) {
        d.actuators->SetMeasurementOffsets(dofs, offsets, error);
      } else if (d.sharedArm != nullptr) {
        d.sharedArm->SetMeasurementOffsets(dofs, offsets, error);
      } else {
        d.osc->SetMeasurementOffsets(dofs, offsets, error);
      }
    }
    for (Encoder const& e : _encoders) {
      SensorJointEncoder::Params params = e.sensor->GetParams();
      // Empty offsets are zeros.
      params.offset.resize(e.joints, 0_r);
      for (std::size_t j = 0; j < e.outputs.size(); ++j) {
        params.offset[static_cast<std::size_t>(e.outputs[j])] =
            value[value.size() == 1 ? 0 : e.values[j]];
      }
      e.sensor->SetParams(params, error);
    }
  }

 private:
  std::vector<Driven> const _driven;
  std::vector<Encoder> const _encoders;
  std::vector<real> _offsets;
};

/* Why DOF `dof` cannot take an encoder offset: the type of the controller among `controllers` that
   drives it, which has no model of the arm to read the offset with. */
std::string RefusedEncoderOffset(Span<ControllerBase* const> controllers, int dof) {
  for (ControllerBase const* const base : controllers) {
    Span<int const> const owned = base->GetControlledDofs();
    if (std::find(owned.begin(), owned.end(), dof) == owned.end()) {
      continue;
    }
    return "DOF " + std::to_string(dof) + "'s controller " + std::string{base->GetTypeName()} +
        " reads the simulator's kinematics and has no model to read an offset with; use a "
        "controller with a model of the arm";
  }
  return "DOF " + std::to_string(dof) + " has no controller";
}

std::unique_ptr<JointEncoderOffset> BuildJointEncoderOffset(
    dr::Target const& target,
    superdex::Error& error) {
  MOCHI_ERROR_IF(
      target.dofs.empty(),
      error,
      "DR: encoder.offset needs joints or DOFs, and one value or one per DOF");
  MOCHI_ERROR_RETURN(error, nullptr);
  std::vector<JointEncoderOffset::Driven> driven;
  std::vector<bool> reached(target.dofs.size(), false);
  for (ControllerBase* const base : target.controllers) {
    auto* const controller = dynamic_cast<LabJointPd*>(base);
    auto* const actuators = dynamic_cast<LabJointActuators*>(base);
    auto* const sharedArm = dynamic_cast<LabSharedIkArm*>(base);
    // The measurement-offset readers outside the lab's own, e.g. ControllerOscV3 (JSC_V3, OSC_V3).
    auto* const osc = dynamic_cast<robotics::JointMeasurementOffsets*>(base);
    if (controller == nullptr && actuators == nullptr && sharedArm == nullptr && osc == nullptr) {
      continue;
    }
    JointEncoderOffset::Driven d{
        .controller = controller,
        .actuators = actuators,
        .sharedArm = sharedArm,
        .osc = osc,
        .base = base,
        .dofs = {},
        .values = {}};
    Span<int const> const owned = base->GetControlledDofs();
    for (std::size_t i = 0; i < target.dofs.size(); ++i) {
      if (std::find(owned.begin(), owned.end(), target.dofs[i]) != owned.end()) {
        d.dofs.push_back(target.dofs[i]);
        d.values.push_back(i);
        reached[i] = true;
      }
    }
    if (!d.dofs.empty()) {
      driven.push_back(std::move(d));
    }
  }
  if (auto const unreached = std::find(reached.begin(), reached.end(), false);
      unreached != reached.end()) {
    int const dof = target.dofs[static_cast<std::size_t>(unreached - reached.begin())];
    MOCHI_LOG_ERROR(
        "DR: encoder.offset: %s", RefusedEncoderOffset(target.controllers, dof).c_str());
    MOCHI_ERROR_SET(
        error,
        "DR: encoder.offset needs a LAB_JOINT_PD, LAB_JOINT_ACTUATORS, LAB_SHARED_IK_ARM or "
        "another controller that reads measurement offsets (JSC_V3, OSC_V3) driving every "
        "target DOF");
    return nullptr;
  }
  // The bot's encoders the measurement graph runs that read a target joint; an encoder it does not
  // run has no joints yet.
  std::vector<JointEncoderOffset::Encoder> encoders;
  ArticulatedShapeInfo const shape = target.articulated->GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<SensorHandle> const sensors =
      target.bot != nullptr ? target.bot->GetSensorHandles() : DynamicArray<SensorHandle>{};
  for (SensorHandle const handle : sensors) {
    SensorBase* const sensor = target.bot->GetSensor(handle, error);
    if (sensor == nullptr || sensor->GetTypeName() != SensorJointEncoder::TypeName() ||
        MeasuredJoints(sensor->GetFormat()).empty()) {
      continue;
    }
    Span<DynamicString const> const labels = MeasuredJoints(sensor->GetFormat());
    JointEncoderOffset::Encoder encoder{
        .sensor = static_cast<SensorJointEncoder*>(sensor), .joints = labels.size()};
    for (std::size_t k = 0; k < labels.size(); ++k) {
      auto const* const name =
          std::find(shape.jointNames.begin(), shape.jointNames.end(), labels[k]);
      if (name == shape.jointNames.end()) {
        continue;
      }
      int const dof = shape.dofInfo[name - shape.jointNames.begin()].offset;
      auto const* const at = std::find(target.dofs.begin(), target.dofs.end(), dof);
      if (at != target.dofs.end()) {
        encoder.outputs.push_back(static_cast<int32_t>(k));
        encoder.values.push_back(static_cast<std::size_t>(at - target.dofs.begin()));
      }
    }
    if (!encoder.outputs.empty()) {
      encoders.push_back(std::move(encoder));
    }
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<JointEncoderOffset>(std::move(driven), std::move(encoders));
}

std::unique_ptr<dr::Applier>
MakeJointEncoderOffset(dr::Entry const& entry, dr::Target const& target, superdex::Error& error) {
  int32_t const width = entry.distribution.Width();
  MOCHI_ERROR_IF(
      target.dofs.empty() || (width != 1 && width != static_cast<int32_t>(target.dofs.size())),
      error,
      "DR: encoder.offset needs joints or DOFs, and one value or one per DOF");
  MOCHI_ERROR_RETURN(error, nullptr);
  return BuildJointEncoderOffset(target, error);
}

/* A delay of `value` in units of `unit` physics steps, in physics steps. */
int DelaySteps(real value, int unit, superdex::Error& error) {
  MOCHI_ERROR_IF(!(value >= 0_r), error, "DR: a delay is negative");
  return static_cast<int>(std::lround(value)) * unit;
}

std::string CheckAction(std::string_view path, dr::Temporal /*temporal*/) {
  return path == "delay" || path == "delay_decisions"
      ? std::string{}
      : "action has delay (physics steps) and delay_decisions, not '" + std::string{path} + "'";
}

std::string CheckSensor(std::string_view path, dr::Temporal temporal) {
  if (path != "delayMs" && path != "jitterMs" && path != "extrinsics") {
    return "sensor has delayMs, jitterMs and extrinsics, not '" + std::string{path} + "'";
  }
  return temporal == dr::Temporal::Interval
      ? "sensor." + std::string{path} + " draws at startup or reset"
      : std::string{};
}

std::string CheckEncoder(std::string_view path, dr::Temporal temporal) {
  if (path != "offset") {
    return "encoder has offset, not '" + std::string{path} + "'";
  }
  // Measured joints would show an interval draw a decision late.
  return temporal == dr::Temporal::Interval ? "encoder.offset draws at startup or reset"
                                            : std::string{};
}

/* `action.delay` on `robot`: every robot's controller inputs reach its controllers that many
   physics steps late (decisions with `delay_decisions`). */
std::unique_ptr<dr::Applier> MakeAction(
    dr::Entry const& entry,
    std::string_view path,
    dr::Target const& target,
    superdex::Error& error) {
  MOCHI_ERROR_IF(
      target.kind != dr::Target::Kind::Host || target.selector != "robot" ||
          entry.distribution.Width() != 1,
      error,
      "DR: action.delay targets robot, with one value");
  MOCHI_ERROR_RETURN(error, nullptr);
  auto* const delay = static_cast<ActionDelay*>(target.host);
  int const unit = path == "delay_decisions" ? delay->substeps : 1;
  return dr::MakeFieldApplier(
      entry,
      1,
      {0_r},
      [delay, unit](Span<real const> values, superdex::Error& status) {
        delay->steps = DelaySteps(values[0], unit, status);
      },
      {{.object = delay, .name = "action.delay"}});
}

/* `sensor.extrinsics` on `sensor/<glob>` or `bot/<bot>/sensor/<glob>`: perturbs each selected
   sensor's `parentFromSensor` by a parent-frame tangent-space 6-vector [dx, dy, dz, rx, ry, rz]
   matching `generate_fleet_dr`'s `_reduce_se3_poses`: t = t_nom + [dx, dy, dz],
   R = Exp([rx, ry, rz]) * R_nom. */
class SensorExtrinsics final : public dr::Applier {
 public:
  SensorExtrinsics(std::vector<SensorBase*> sensors, std::vector<TransformRT> nominals)
      : _sensors{std::move(sensors)}, _nominals{std::move(nominals)} {
    for (SensorBase const* const sensor : _sensors) {
      _writes.push_back({.object = sensor, .name = "sensor.extrinsics", .index = -1});
    }
  }

  void Apply(Span<real const> value, superdex::Error& error) override {
    for (real const v : value) {
      MOCHI_ERROR_IF(!mochi::IsFinite(v), error, "DR: sensor.extrinsics value is not finite");
    }
    MOCHI_ERROR_RETURN(error);
    for (std::size_t i = 0; i < _sensors.size(); ++i) {
      real const* const v = value.size() == 6 ? value.data() : value.data() + 6 * i;
      Real3 const offset{v[0], v[1], v[2]};
      Real3 const turn{v[3], v[4], v[5]};
      TransformRT const& nominal = _nominals[i];
      _sensors[i]->SetParentFromSensor(
          TransformRT{
              Quaternion::FromRotationVector(turn) * nominal.GetRotation(),
              nominal.GetTranslation() + offset});
    }
  }

  void Restore(superdex::Error& /*error*/) override {
    for (std::size_t i = 0; i < _sensors.size(); ++i) {
      _sensors[i]->SetParentFromSensor(_nominals[i]);
    }
  }

 private:
  std::vector<SensorBase*> const _sensors;
  std::vector<TransformRT> const _nominals;
};

std::unique_ptr<dr::Applier>
MakeSensorExtrinsics(dr::Entry const& entry, dr::Target const& target, superdex::Error& error) {
  dr::Selector const parsed = dr::ParseSelector(target.selector);
  bool const validSelector =
      target.selector.starts_with("sensor/") || (parsed.root == "bot" && parsed.what == "sensor");
  MOCHI_ERROR_IF(
      target.kind != dr::Target::Kind::Host || !validSelector,
      error,
      "DR: sensor.extrinsics targets sensor/<glob> or bot/<bot>/sensor/<glob>");
  MOCHI_ERROR_IF(
      entry.operation != dr::Operation::Add || !entry.axes.empty(),
      error,
      "DR: sensor.extrinsics takes add and all 6 components [dx, dy, dz, rx, ry, rz]");
  MOCHI_ERROR_RETURN(error, nullptr);
  SensorDelays const& resolved = *static_cast<SensorDelays*>(target.host);
  std::vector<SensorBase*> const& sensors = resolved.sensors;
  MOCHI_ERROR_IF(sensors.empty(), error, "DR: sensor.extrinsics target selects no sensor");
  int32_t const width = entry.distribution.Width();
  MOCHI_ERROR_IF(
      width != 6 && width != static_cast<int32_t>(6 * sensors.size()),
      error,
      "DR: sensor.extrinsics draw width must be 6 or 6 per sensor");
  MOCHI_ERROR_RETURN(error, nullptr);
  std::vector<TransformRT> nominals;
  nominals.reserve(sensors.size());
  for (SensorBase const* const sensor : sensors) {
    nominals.push_back(sensor->GetParentFromSensor());
  }
  return std::make_unique<SensorExtrinsics>(sensors, std::move(nominals));
}

/* `sensor.delayMs`, `sensor.jitterMs` and `sensor.extrinsics`: delay lines' latency/jitter (ms)
   on `sensor/<glob>`, or sensors' SE(3) extrinsics perturbation on `sensor/<glob>` or
   `bot/<bot>/sensor/<glob>`. */
std::unique_ptr<dr::Applier> MakeSensor(
    dr::Entry const& entry,
    std::string_view path,
    dr::Target const& target,
    superdex::Error& error) {
  if (path == "extrinsics") {
    return MakeSensorExtrinsics(entry, target, error);
  }
  MOCHI_ERROR_IF(
      target.kind != dr::Target::Kind::Host || !target.selector.starts_with("sensor/"),
      error,
      "DR: sensor.delayMs and sensor.jitterMs target sensor/<glob>");
  MOCHI_ERROR_RETURN(error, nullptr);
  SensorDelays const& delays = *static_cast<SensorDelays*>(target.host);
  std::vector<SensorDelayLine*> const& lines = delays.lines;
  int32_t const width = entry.distribution.Width();
  MOCHI_ERROR_IF(lines.empty(), error, "DR: sensor/<glob> selects no delay line");
  for (std::size_t k = 0; k < lines.size(); ++k) {
    // No active-node query exists: the graph formats only the nodes the mapped measurements need.
    if (lines[k]->GetFormat().shape.empty()) {
      MOCHI_LOG_ERROR(
          "DR: %s selects %s, which no mapped measurement runs",
          std::string{target.selector}.c_str(),
          delays.nodes[k].c_str());
      MOCHI_ERROR_SET(error, "DR: sensor/<glob> selects a delay line no mapped measurement runs");
    }
  }
  MOCHI_ERROR_IF(
      width != 1 && width != static_cast<int32_t>(lines.size()),
      error,
      "DR: the draw width is neither 1 nor the number of delay lines");
  MOCHI_ERROR_RETURN(error, nullptr);
  bool const jitter = path == "jitterMs";
  DynamicArray<real> nominal;
  DynamicArray<dr::Field> writes;
  for (std::size_t k = 0; k < lines.size(); ++k) {
    SensorDelayLine::Params const params = lines[k]->GetParams();
    double const own = jitter ? params.jitterMs : params.delayMs;
    nominal.push_back(static_cast<real>(own));
    writes.push_back({.object = lines[k], .name = jitter ? "jitterMs" : "delayMs"});
    double const drawn = entry.distribution.Largest(width == 1 ? 0 : static_cast<int32_t>(k));
    double const largest = entry.operation == dr::Operation::Abs ? drawn
        : entry.operation == dr::Operation::Add                  ? own + drawn
                                                                 : own * drawn;
    DelayBounds& bound =
        delays.bounds->try_emplace(lines[k], DelayBounds{params.delayMs, params.jitterMs})
            .first->second;
    double& field = jitter ? bound.jitterMs : bound.delayMs;
    field = std::max(field, largest);
    if (!(bound.delayMs + bound.jitterMs <= params.bufferMs)) {
      MOCHI_LOG_ERROR(
          "DR: %s can give %s delayMs + jitterMs of %g ms, beyond its bufferMs of %g ms",
          std::string{target.selector}.c_str(),
          delays.nodes[k].c_str(),
          bound.delayMs + bound.jitterMs,
          params.bufferMs);
      MOCHI_ERROR_SET(error, "DR: sensor.delayMs + sensor.jitterMs can exceed a line's bufferMs");
    }
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return dr::MakeFieldApplier(
      entry,
      1,
      std::move(nominal),
      [lines, jitter](Span<real const> values, superdex::Error& status) {
        for (std::size_t k = 0; k < lines.size(); ++k) {
          SensorDelayLine::Params params = lines[k]->GetParams();
          (jitter ? params.jitterMs : params.delayMs) = static_cast<double>(values[k]);
          lines[k]->SetParams(params, status);
        }
      },
      std::move(writes));
}

/* `encoder.offset` on joints: the joints' encoder offsets, one per DOF or one for all (see
   JointEncoderOffset). */
std::unique_ptr<dr::Applier> MakeEncoder(
    dr::Entry const& entry,
    std::string_view /*path*/,
    dr::Target const& target,
    superdex::Error& error) {
  MOCHI_ERROR_IF(
      entry.operation != dr::Operation::Abs,
      error,
      "DR: encoder.offset targets joints, with one value or one per DOF, abs");
  MOCHI_ERROR_RETURN(error, nullptr);
  return MakeJointEncoderOffset(entry, target, error);
}

/* The frame banks whose frames an env checked (see TaskEnv::Impl::BindBank), so that the envs of a
   process that share a bank check its frames once. */
mochi::Guarded<std::vector<std::weak_ptr<superdex::recorder::FrameBank const>>>& CheckedBanks() {
  static mochi::Guarded<std::vector<std::weak_ptr<superdex::recorder::FrameBank const>>> checked;
  return checked;
}

/* A frame bank a restore warned of (see TaskEnv::Impl::WarnOfOtherStartupDr). A bank given to
   TaskEnv::Reset by reference has no owner and is known by its address alone. */
struct WarnedBank {
  superdex::recorder::FrameBank const* bank = nullptr;
  std::weak_ptr<superdex::recorder::FrameBank const> owner;
  bool owned = false;
};

/* The frame banks restores warned of, so that a process warns once per bank. */
mochi::Guarded<std::vector<WarnedBank>>& WarnedBanks() {
  static mochi::Guarded<std::vector<WarnedBank>> warned;
  return warned;
}

} // namespace

Span<dr::FieldFamily const> LabFields() {
  static std::vector<dr::FieldFamily> const families = [] {
    Span<dr::FieldFamily const> const builtins = dr::BuiltinFields();
    std::vector<dr::FieldFamily> all(builtins.begin(), builtins.end());
    all.push_back({.name = "action", .check = &CheckAction, .make = &MakeAction});
    all.push_back({.name = "encoder", .check = &CheckEncoder, .make = &MakeEncoder});
    all.push_back({.name = "sensor", .check = &CheckSensor, .make = &MakeSensor});
    return all;
  }();
  return {families.data(), families.size()};
}

void TaskEnv::Impl::MoveMounts(uint64_t seed, Error& error) {
  MOCHI_ERROR_RETURN(error);
  basePoseOffset = {};
  if (mounts.empty()) {
    return;
  }
  float scale = 1.0f;
  if (basePoseScale) {
    basePoseScale.read({&scale, 1});
  }
  BasePoseSpec const& base = config.basePose;
  for (std::size_t m = 0; m < mounts.size(); ++m) {
    uint64_t rng = Derive(seed, kBasePoseKey, static_cast<uint64_t>(m));
    auto const length = static_cast<real>(scale * Uniform(rng, base.radius[0], base.radius[1]));
    Real3 const direction = RandomDirection(rng);
    auto const angle = static_cast<real>(scale * Uniform(rng, base.rotation[0], base.rotation[1]));
    Real3 const axis = RandomDirection(rng);
    Real3 offset{};
    Real3 turn{};
    for (int i = 0; i < 3; ++i) {
      offset[i] = direction[i] * length;
      turn[i] = axis[i] * angle;
    }
    auto const& [robot, scenePose] = mounts[m];
    robot->SetRootTransform(
        TransformRT{
            Quaternion::FromRotationVector(turn) * scenePose.GetRotation(),
            scenePose.GetTranslation() + offset},
        error);
    if (m == 0) {
      for (int i = 0; i < 3; ++i) {
        basePoseOffset[i] = static_cast<float>(offset[i]);
        basePoseOffset[3 + i] = static_cast<float>(turn[i]);
      }
    }
  }
}

float TaskEnv::Impl::DrawStationAlpha(uint64_t seed) const {
  if (!stationBounds[0]) {
    return 1.0f;
  }
  std::array<float, 2> bounds{};
  stationBounds[0].read({&bounds[0], 1});
  stationBounds[1].read({&bounds[1], 1});
  uint64_t rng = Derive(seed, kStationKey);
  return static_cast<float>(
      Uniform(rng, std::min(bounds[0], bounds[1]), std::max(bounds[0], bounds[1])));
}

TransformRT TaskEnv::Impl::StationTaskRoot(float alpha) const {
  real const away = 1 - static_cast<real>(alpha);
  Real3 translation = stationAtZero.GetTranslation();
  Real3 turn = stationAtZero.GetRotation().ToRotationVector();
  for (int i = 0; i < 3; ++i) {
    translation[i] *= away;
    turn[i] *= away;
  }
  return worldFromTask * TransformRT{Quaternion::FromRotationVector(turn), translation};
}

bool TaskEnv::Impl::CheckResetDraws(std::string& error) const {
  DynamicArray<DREpisodeEntry> values;
  return SampleResetValues(EpisodeSeed(config.seed, 0), draws, config.poseClasses, values, error);
}

void* TaskEnv::Impl::DelayTarget(std::string_view selector) {
  if (selector == "robot") {
    actionDelay.substeps = substeps;
    return &actionDelay;
  }
  if (selector.starts_with("sensor/")) {
    std::string_view const glob = selector.substr(std::string_view{"sensor/"}.size());
    SensorDelays resolved{.bounds = &delayBounds};
    SensorGraph const& graph = *botScene->GetSensorGraph();
    for (std::string_view const node : graph.GetNodeNames()) {
      SensorBase* const sensor = graph.Find(node);
      if (sensor == nullptr) {
        continue;
      }
      if (sensor->GetTypeName() == SensorDelayLine::TypeName()) {
        if (dr::GlobMatch(glob, node)) {
          resolved.lines.push_back(static_cast<SensorDelayLine*>(sensor));
          resolved.nodes.emplace_back(node);
        }
      } else if (dr::GlobMatch(glob, node)) {
        resolved.sensors.push_back(sensor);
      }
    }
    if (resolved.sensors.empty() && glob.find('/') == std::string_view::npos) {
      for (std::string_view const node : graph.GetNodeNames()) {
        SensorBase* const sensor = graph.Find(node);
        if (sensor != nullptr && sensor->GetOwningBot() != nullptr &&
            sensor->GetTypeName() != SensorDelayLine::TypeName() &&
            dr::GlobMatch(glob, sensor->GetName())) {
          resolved.sensors.push_back(sensor);
        }
      }
    }
    sensorDelays.push_back(std::move(resolved));
    return &sensorDelays.back();
  }
  if (selector.starts_with("bot/")) {
    dr::Selector const parsed = dr::ParseSelector(selector);
    if (parsed.what == "sensor") {
      SensorDelays resolved{.bounds = &delayBounds};
      if (Bot const* const bot = botScene->GetBot(parsed.bot);
          bot != nullptr && !parsed.glob.empty()) {
        for (SensorHandle const handle : bot->GetSensorHandles()) {
          Error status;
          SensorBase* const sensor = bot->GetSensor(handle, status);
          if (!status.IsOK() || sensor == nullptr ||
              sensor->GetTypeName() == SensorDelayLine::TypeName()) {
            continue;
          }
          char const* const linkName = bot->GetSensorLinkName(handle, status);
          std::string const linkSensor = (status.IsOK() && linkName != nullptr)
              ? (std::string{linkName} + "/" + std::string{sensor->GetName()})
              : std::string{};
          if (dr::GlobMatch(parsed.glob, sensor->GetName()) ||
              (!linkSensor.empty() && dr::GlobMatch(parsed.glob, linkSensor))) {
            resolved.sensors.push_back(sensor);
          }
        }
      }
      sensorDelays.push_back(std::move(resolved));
      return &sensorDelays.back();
    }
  }
  return nullptr;
}

void TaskEnv::Impl::AdvanceDR(Error& error) {
  DynamicArray<DREpisodeEntry> const drawn = randomizer->Advance(physicsDt * substeps, error);
  MOCHI_ERROR_RETURN(error);
  for (DREpisodeEntry const& entry : drawn) {
    drValues[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
  }
  if (!drawn.empty()) {
    RefreshObjectMassMetrics();
    for (RobotUnit* unit : units) {
      unit->controllers->RefreshGravity();
    }
  }
}

void TaskEnv::Impl::SetDrValues(DREpisode const& values) {
  drValues.clear();
  for (DREpisode const* drawn : {&randomizer->Startup(), &values}) {
    for (DREpisodeEntry const& entry : drawn->values) {
      drValues[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
    }
  }
}

void TaskEnv::Impl::ApplyDR(DREpisode const& values, Error& error) {
  SetParkedBoundaryConditions(false, error);
  MOCHI_ERROR_RETURN(error);
  if (restoredSkipPoseDr) {
    randomizer->ApplyResetKeeping(values, {kPoseFields.data(), kPoseFields.size()}, error);
  } else {
    randomizer->ApplyReset(values, error);
  }
  // Always re-pin parked candidates even if reset DR fails, returning the first error.
  Error repinErr;
  SetParkedBoundaryConditions(true, repinErr);
  if (!error.IsOK()) {
    return;
  }
  if (!repinErr.IsOK()) {
    error =
        std::move(repinErr); // NOLINT(performance-move-const-arg) -- Error copy-assign is private
    return;
  }
  // Refresh derived mass after reset events & reset DR (body.mass / body.density edits).
  RefreshObjectMassMetrics();
  if (drawsGravity) {
    // The drawn gravity is the episode's own, which a reset event's gravity replaces until the
    // next reset.
    gravity = scene->GetGravity();
    gravityChanged = false;
  }
  SetDrValues(values);
}

bool TaskEnv::Impl::ApplyNominalEncoderOffsets(std::string& error) {
  for (auto const& [botName, jointOffsets] : composed.botNominalEncoderOffsets) {
    Bot const* const bot = botScene->GetBot(botName);
    Actor* const actor = bot != nullptr ? bot->GetArticulatedActor() : nullptr;
    if (actor == nullptr || jointOffsets.empty()) {
      continue;
    }
    superdex::Error status;
    ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(status);
    if (!status.IsOK()) {
      return Refuse(
          error, "nominal encoderZeroOffsets on bot '" + botName + "': " + status.GetDescription());
    }
    dr::Target target;
    target.kind = dr::Target::Kind::Joints;
    target.bot = bot;
    target.articulated = actor;
    target.scene = scene;
    for (ControllerHandle const handle : bot->GetControllerHandles()) {
      if (ControllerBase* const ctrl = robotics->GetController(handle)) {
        target.controllers.push_back(ctrl);
      }
    }
    std::vector<real> values;
    for (auto const& [jointName, offsetVal] : jointOffsets) {
      if (offsetVal == 0.0) {
        continue;
      }
      auto const* const it = std::find_if(
          shape.jointNames.begin(), shape.jointNames.end(), [&jointName](DynamicString const& n) {
            return View(n) == jointName;
          });
      if (it == shape.jointNames.end()) {
        return Refuse(
            error,
            "nominal encoderZeroOffsets: bot '" + botName + "' has no joint '" + jointName + "'");
      }
      auto const jointIdx = static_cast<int32_t>(it - shape.jointNames.begin());
      ArticulatedDofInfo const& info = shape.dofInfo[static_cast<std::size_t>(jointIdx)];
      if (info.GetSize() == 0) {
        return Refuse(
            error,
            "nominal encoderZeroOffsets: joint '" + jointName + "' on bot '" + botName +
                "' has no DOFs");
      }
      target.joints.push_back(jointIdx);
      for (int d = 0; d < info.GetSize(); ++d) {
        target.dofs.push_back(info.offset + d);
        values.push_back(static_cast<real>(offsetVal));
      }
    }
    if (target.dofs.empty()) {
      continue;
    }
    std::unique_ptr<JointEncoderOffset> const applier = BuildJointEncoderOffset(target, status);
    if (status.IsOK() && applier != nullptr) {
      applier->Apply({values.data(), values.size()}, status);
    }
    if (!status.IsOK()) {
      return Refuse(
          error, "nominal encoderZeroOffsets on bot '" + botName + "': " + status.GetDescription());
    }
  }
  return true;
}

bool TaskEnv::Impl::SameStartup(DREpisode const& values) const {
  std::map<std::string, std::vector<real>, std::less<>> theirs;
  for (DREpisodeEntry const& entry : values.values) {
    if (!episodeKeys.contains(View(entry.key))) {
      theirs[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
    }
  }
  std::map<std::string, std::vector<real>, std::less<>> ours;
  for (DREpisodeEntry const& entry : randomizer->Startup().values) {
    ours[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
  }
  for (DREpisodeEntry const& entry : startupPrefabEntries) {
    ours[entry.key.c_str()].assign(entry.value.begin(), entry.value.end());
  }
  return theirs == ours;
}

DREpisode TaskEnv::Impl::EpisodeValues(int64_t episode, Error& error, int draw, int handDraw)
    const {
  DREpisode drawn = DrawReset(episode);
  DynamicArray<DREpisodeEntry> offsets;
  std::string detail;
  uint64_t const seed = EpisodeSeed(config.seed, episode);
  bool const redrawReset =
      depen.on ? depen.rule.redrawResetDr.value_or(false) : config.resetValidity.redrawResetDr;
  if (draw > 0 && redrawReset) {
    // The episode keeps its seed; only the reset entries' values are drawn again.
    drawn.values = randomizer
                       ->Draw(
                           dr::Temporal::Reset,
                           episode,
                           Derive(seed, "reset_validity_dr", static_cast<uint64_t>(draw)))
                       .values;
  }
  if (handDraw > 0) {
    // Reset depenetration's self redraw: only the hand-joint entries are drawn again.
    DREpisode const hand = randomizer->Draw(
        dr::Temporal::Reset,
        episode,
        Derive(seed, "reset_depenetration_hand", static_cast<uint64_t>(handDraw)));
    for (DREpisodeEntry& entry : drawn.values) {
      if (!depen.handKeys.contains(std::string{View(entry.key)})) {
        continue;
      }
      for (DREpisodeEntry const& fresh : hand.values) {
        if (View(fresh.key) == View(entry.key)) {
          entry = fresh;
        }
      }
    }
  }
  if (!SampleResetValues(
          draw == 0 ? seed : Derive(seed, "reset_validity", static_cast<uint64_t>(draw)),
          draws,
          config.poseClasses,
          offsets,
          detail)) {
    MOCHI_LOG_ERROR("TaskEnv: %s", detail.c_str());
    MOCHI_ERROR_SET(error, "the episode's reset values cannot be drawn");
    return {};
  }
  DynamicArray<DREpisodeEntry> values = randomizer->Startup().values;
  for (DREpisodeEntry const& entry : startupPrefabEntries) {
    values.push_back(entry);
  }
  for (DynamicArray<DREpisodeEntry> const* more : {&drawn.values, &offsets}) {
    for (DREpisodeEntry const& entry : *more) {
      values.push_back(entry);
    }
  }
  for (PrefabDraw const& pd : prefabDraws) {
    if (pd.mode != robotics::PrefabSelectionMode::PerEpisode) {
      continue;
    }
    DynamicString const key = robotics::SpawnPrefabDRKey(pd.object);
    uint64_t state = Derive(seed, View(key));
    std::size_t const idx = pd.prefabs.size() <= 1
        ? 0
        : std::min(
              static_cast<std::size_t>(Uniform(state, 0.0, static_cast<double>(pd.prefabs.size()))),
              pd.prefabs.size() - 1);
    DREpisodeEntry entry;
    entry.key = key;
    entry.scalar = true;
    entry.value.push_back(static_cast<real>(idx));
    values.push_back(std::move(entry));
  }
  drawn.values = std::move(values);
  if (!config.drValues) {
    return drawn;
  }
  DREpisode const* const given = GivenValues(*config.drValues, episode, config.drValuesCycle);
  if (given == nullptr) {
    MOCHI_LOG_ERROR("TaskEnv: the DR values have no episode %lld", static_cast<long long>(episode));
    MOCHI_ERROR_SET(error, "the given DR values have no entry for the episode");
    return {};
  }
  std::set<std::string_view> ours;
  for (DREpisodeEntry const& entry : drawn.values) {
    ours.insert(View(entry.key));
  }
  std::set<std::string_view> theirs;
  for (DREpisodeEntry const& entry : given->values) {
    theirs.insert(View(entry.key));
  }
  if (theirs != ours) {
    std::vector<std::string_view> extra;
    std::set_symmetric_difference(
        theirs.begin(), theirs.end(), ours.begin(), ours.end(), std::back_inserter(extra));
    MOCHI_LOG_ERROR(
        "TaskEnv: episode %lld's DR values %s key %s",
        static_cast<long long>(episode),
        theirs.contains(extra.front()) ? "hold the undeclared" : "lack the",
        std::string{extra.front()}.c_str());
    MOCHI_ERROR_SET(error, "the given DR values do not hold exactly the env's keys");
    return {};
  }
  if (!SameStartup(*given)) {
    MOCHI_LOG_ERROR(
        "TaskEnv: episode %lld's startup DR values are not the env's",
        static_cast<long long>(episode));
    MOCHI_ERROR_SET(error, "the given startup DR values are not the env's");
    return {};
  }
  if (!config.drValuesCycle) {
    return *given;
  }
  // A cycled entry gives its values only: the episode keeps its own index and seed, so its other
  // draws (events, commands, noise) stay its own (LabConfig::drValuesCycle).
  DREpisode taken = *given;
  taken.index = drawn.index;
  taken.episodeSeed = drawn.episodeSeed;
  return taken;
}

void TaskEnv::Impl::ResetEpisode(
    int64_t episode,
    BoundFrames const* restore,
    int64_t bankEpisode,
    int64_t frame,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (depen.on && restore == nullptr && !config.drValues) {
    ResetEpisodeDepenetrated(episode, error);
    return;
  }
  // The reset rule redraws only drawn starts; each draw starts the episode as the first did, its
  // random initial step included.
  int const retries = validityObject != nullptr && restore == nullptr && !config.drValues
      ? config.resetValidity.retries
      : 0;
  bool const wasStarted = started;
  for (int draw = 0; draw <= retries; ++draw) {
    started = wasStarted;
    ResetDraw(episode, draw, restore, bankEpisode, frame, error);
    MOCHI_ERROR_RETURN(error);
    resetDraws = draw + 1;
    if (!Overlapping()) {
      break;
    }
  }
  StartEpisode(error);
  if (!error.IsOK()) {
    ready = false;
  }
}

void TaskEnv::Impl::ResetEpisodeDepenetrated(int64_t episode, Error& error) {
  ResetDepenetration const& rule = depen.rule;
  int const retries = *rule.retries;
  bool const wasStarted = started;
  depen.stats = {};
  depen.stats.minSideCosine = std::numeric_limits<double>::infinity();
  int bodyDraw = 0;
  depen.handDraw = 0;
  depen.active = true;
  for (int attempt = 0; attempt <= retries; ++attempt) {
    started = wasStarted;
    ResetDraw(episode, bodyDraw, nullptr, 0, 0, error);
    if (!error.IsOK()) {
      depen.active = false;
      return;
    }
    depen.stats.draws = attempt + 1;
    depen.stats.iterations += depen.drawIterations;
    depen.stats.projectedDraws += depen.drawIterations > 0 ? 1 : 0;
    if (depen.verdict == 0) {
      break;
    }
    if (attempt == retries) {
      depen.stats.exhausted = true;
      depen.stats.pair = depen.failPair;
      depen.stats.depth = depen.failDepth;
      break;
    }
    if (depen.verdict == 1) {
      ++depen.stats.selfRedraws;
      // A unique index per attempt, so a new body draw never retries the same hand candidates.
      depen.handDraw = attempt + 1;
    } else {
      ++depen.stats.bodyRedraws;
      ++bodyDraw;
      depen.handDraw = 0;
    }
  }
  depen.active = false;
  resetDraws = depen.stats.draws;
  depen.stats.shift = depen.drawShift;
  depen.stats.shiftVector = depen.drawShiftVector;
  depen.stats.bodyDraw = bodyDraw;
  depen.stats.selfAttempt = depen.handDraw;
  depen.stats.pairs = static_cast<int>(depen.bodyPairs.size());
  depen.stats.counterpartActed = depen.drawCounterpartActed;
  depen.stats.pairActed = depen.drawPairActed;
  depen.stats.bodyMinBefore = depen.drawBodyMinBefore;
  depen.stats.pairMinBefore = depen.drawPairMinBefore;
  DepenetrationMinima(depen.stats.bodyMin, depen.stats.selfMin, depen.stats.pairMin, error);
  MOCHI_ERROR_RETURN(error);
  if (depen.stats.exhausted && *rule.onExhaust == "error") {
    std::string const message = "reset depenetration exhausted " + std::to_string(retries) +
        " retries: lab '" + std::string{config.metadata.name.c_str()} + "', env seed " +
        std::to_string(config.seed) + ", episode " + std::to_string(episode) + ", pair " +
        depen.stats.pair + ", depth " + std::to_string(depen.stats.depth * 1000.0) + " mm";
    MOCHI_LOG_ERROR("TaskEnv: %s", message.c_str());
    MOCHI_ERROR_SET(error, "reset depenetration exhausted its retries");
    ready = false;
    return;
  }
  StartEpisode(error);
  if (!error.IsOK()) {
    ready = false;
    return;
  }
  ResetDepenetrationStats const& d = depen.stats;
  result.reset = TaskEpisodeResult::ResetRow{
      .draws = d.draws,
      .bodyRedraws = d.bodyRedraws,
      .selfRedraws = d.selfRedraws,
      .bodyDraw = d.bodyDraw,
      .selfAttempt = d.selfAttempt,
      .shift = d.shiftVector,
      .exhausted = d.exhausted,
      .pair = d.pair,
      .depth = d.depth};
}

double TaskEnv::Impl::ExactBoxDepth() const {
  namespace g = depen_geometry;
  double deepest = 0.0;
  for (Depenetration::Body const& body : depen.bodies) {
    if (body.name == "robot" || body.moved->GetType() != ActorType::Rigid) {
      continue;
    }
    Bounds const box = ObjectBounds(*body.moved, {});
    g::V3 center;
    g::V3 half;
    for (int k = 0; k < 3; ++k) {
      center[k] = 0.5 * (box.lo[k] + box.hi[k]);
      half[k] = 0.5 * (box.hi[k] - box.lo[k]);
    }
    TransformRT const bodyFromWorld = Invert(body.moved->GetRootTransform());
    for (ActorHandle const counterpart : depen.counterparts) {
      Actor const* const actor = scene->GetActor(counterpart);
      if (actor->GetSurfaceMesh().coordinates.size() < 3) {
        if (auto const plane = PlaneInFrame(*actor, bodyFromWorld)) {
          deepest = std::max(deepest, g::PlaneBoxDepth(center, half, plane->first, plane->second));
        }
        continue;
      }
      g::Mesh const m = AuditMesh(*actor, bodyFromWorld);
      for (auto const& t : m.t) {
        double const depth = g::BoxDepth(center, half, m.v[t[0]], m.v[t[1]], m.v[t[2]], 0.0, 1e-6);
        deepest = std::max(deepest, depth);
      }
    }
  }
  return deepest;
}

double TaskEnv::Impl::ExactSelfDepth(Error& error) const {
  TransformRT const identity{};
  std::vector<depen_geometry::Mesh> meshes;
  meshes.reserve(depen.selfLinks.size());
  for (ActorHandle const link : depen.selfLinks) {
    meshes.push_back(AuditMesh(*scene->GetActor(link), identity));
  }
  double deepest = 0.0;
  for (std::size_t i = 0; i < depen.selfLinks.size(); ++i) {
    for (std::size_t j = i + 1; j < depen.selfLinks.size(); ++j) {
      bool const enabled = scene->IsContactEnabled(depen.selfLinks[i], depen.selfLinks[j], error) ||
          scene->IsContactEnabled(depen.selfLinks[j], depen.selfLinks[i], error);
      MOCHI_ERROR_RETURN(error, 0.0);
      if (!enabled || meshes[i].t.empty() || meshes[j].t.empty()) {
        continue;
      }
      depen_geometry::PairDepth const pd =
          depen_geometry::MeshPairDepth(meshes[i], meshes[j], 5e-5);
      deepest = std::max(deepest, pd.depth);
    }
  }
  return deepest;
}

std::optional<std::pair<depen_geometry::V3, depen_geometry::V3>> TaskEnv::Impl::PlaneInFrame(
    Actor const& actor,
    TransformRT const& frameFromWorld) const {
  if (!actor.IsStatic() || actor.GetColliderType() != ColliderType::Plane) {
    return std::nullopt;
  }
  std::string const name{actor.GetName()};
  auto const it = scenePlanes.find(name.substr(name.find_last_of('/') + 1));
  if (it == scenePlanes.end() || !it->second) {
    return std::nullopt;
  }
  depen_geometry::PlaneShape const& plane = *it->second;
  TransformRT const frameFromActor = frameFromWorld * actor.GetRootTransform();
  auto const at = [&frameFromActor](depen_geometry::V3 const& p) {
    Real3 const q = frameFromActor.TransformPoint(
        Real3{static_cast<real>(p[0]), static_cast<real>(p[1]), static_cast<real>(p[2])});
    return depen_geometry::V3{q[0], q[1], q[2]};
  };
  depen_geometry::V3 const onPlane = depen_geometry::Scale(plane.normal, plane.distance);
  depen_geometry::V3 const point = at(onPlane);
  depen_geometry::V3 const tip = at(depen_geometry::Add(onPlane, plane.normal));
  return std::pair{point, depen_geometry::Sub(tip, point)};
}

bool TaskEnv::Impl::Among(std::vector<ActorHandle> const& handles, ActorHandle handle) {
  return std::find(handles.begin(), handles.end(), handle) != handles.end();
}

std::vector<TaskEnv::Impl::DepenContact> TaskEnv::Impl::DepenetrationContacts(Error& error) {
  std::vector<std::pair<Actor*, QueryHandle>> queries;
  for (ActorHandle const handle : depen.sampled) {
    Actor* const actor = scene->GetActor(handle);
    Error noSamples;
    QueryHandle const query = actor->RegisterQuery(QueryType::ContactPoints, noSamples);
    if (noSamples.IsOK()) {
      queries.emplace_back(actor, query);
    }
  }
  scene->UpdateQueries(error);
  std::vector<DepenContact> found;
  auto const name = [this](ActorHandle h) { return std::string{scene->GetActor(h)->GetName()}; };
  auto const bodyOf = [this](ActorHandle h) {
    for (std::size_t b = 0; b < depen.bodies.size(); ++b) {
      if (Among(depen.bodies[b].own, h)) {
        return static_cast<int>(b);
      }
    }
    return -1;
  };
  auto const paired = [this](int a, int b) {
    return std::any_of(depen.bodyPairs.begin(), depen.bodyPairs.end(), [a, b](auto const& p) {
      return (p.first == a && p.second == b) || (p.first == b && p.second == a);
    });
  };
  for (auto const& [actor, query] : queries) {
    ActorHandle const own = actor->GetHandle();
    for (ContactPoint const& point : actor->GetContactPointsWorld(error)) {
      if (point.actorA != own) {
        continue; // each point once, from its sampling side
      }
      DepenContact c;
      c.distance = point.distance;
      c.normal = point.normal;
      c.weight = point.intWeight;
      c.sample = point.sampleIndex;
      c.pair = name(point.actorA) + " x " + name(point.actorB);
      int const bodyA = bodyOf(point.actorA);
      int const bodyB = bodyOf(point.actorB);
      if (bodyA >= 0 && Among(depen.counterparts, point.actorB)) {
        c.body = bodyA;
        c.counterpart = point.actorB;
        c.counterpartSide = false;
      } else if (bodyB >= 0 && Among(depen.counterparts, point.actorA)) {
        c.body = bodyB;
        c.counterpart = point.actorA;
        c.counterpartSide = true;
      } else if (
          Among(depen.selfLinks, point.actorA) && Among(depen.selfLinks, point.actorB) &&
          point.actorA != point.actorB) {
        c.body = -1;
      } else if (bodyA >= 0 && bodyB >= 0 && bodyA != bodyB && paired(bodyA, bodyB)) {
        // A listed body pair: the point counts for both bodies, as the sampling body's own sample
        // and as the other body's counterpart-side sample.
        DepenContact other = c;
        other.body = bodyB;
        other.counterpart = point.actorA;
        other.counterpartSide = true;
        other.otherBody = bodyA;
        found.push_back(std::move(other));
        c.body = bodyA;
        c.counterpart = point.actorB;
        c.counterpartSide = false;
        c.otherBody = bodyB;
      } else {
        continue;
      }
      found.push_back(std::move(c));
    }
  }
  for (auto const& [actor, query] : queries) {
    actor->CancelQuery(query);
  }
  return found;
}

std::vector<DepenetrationContactView> TaskEnv::Impl::DepenetrationBodyContacts(Error& error) {
  std::vector<DepenetrationContactView> out;
  for (DepenContact const& c : DepenetrationContacts(error)) {
    if (c.body < 0) {
      continue;
    }
    double const sign = c.counterpartSide ? -1.0 : 1.0;
    out.push_back(
        {.pair = c.pair,
         .sample = c.sample,
         .distance = c.distance,
         .out = {sign * c.normal[0], sign * c.normal[1], sign * c.normal[2]}});
  }
  return out;
}

void TaskEnv::Impl::DepenetrationMinimaOf(
    std::vector<DepenContact> const& contacts,
    double& bodyMin,
    double& pairMin) {
  bodyMin = std::numeric_limits<double>::infinity();
  pairMin = std::numeric_limits<double>::infinity();
  for (DepenContact const& c : contacts) {
    if (c.body >= 0) {
      double& deepest = c.otherBody >= 0 ? pairMin : bodyMin;
      deepest = std::min(deepest, c.distance);
    }
  }
}

void TaskEnv::Impl::DepenetrationMinima(
    double& bodyMin,
    double& selfMin,
    double& pairMin,
    Error& error) {
  std::vector<DepenContact> const contacts = DepenetrationContacts(error);
  DepenetrationMinimaOf(contacts, bodyMin, pairMin);
  selfMin = std::numeric_limits<double>::infinity();
  for (DepenContact const& c : contacts) {
    if (c.body < 0) {
      selfMin = std::min(selfMin, c.distance);
    }
  }
}

bool TaskEnv::Impl::DepenAnalytic(ActorHandle counterpart) const {
  return scene->GetActor(counterpart)->GetSurfaceMesh().coordinates.size() < 3;
}

std::array<double, 3> TaskEnv::Impl::DepenAwayFrom(
    ActorHandle counterpart,
    Depenetration::Body const& body) const {
  Actor const* const actor = scene->GetActor(counterpart);
  auto const centroid = [](Actor const* a) {
    Span<real const> const v = a->GetSurfaceMesh().coordinates;
    Real3 local{0_r, 0_r, 0_r};
    std::size_t const n = v.size() / 3;
    for (std::size_t i = 0; i + 2 < v.size(); i += 3) {
      for (int k = 0; k < 3; ++k) {
        local[k] += v[i + k] / static_cast<real>(n);
      }
    }
    return a->GetRootTransform().TransformPoint(local);
  };
  if (DepenAnalytic(counterpart)) {
    // A collision plane's outward normal, from its Mochi plane shape (bind refuses any other
    // analytic counterpart).
    if (auto const plane = PlaneInFrame(*actor, TransformRT{})) {
      return plane->second;
    }
    return {0.0, 0.0, 0.0};
  }
  Real3 const from = centroid(actor);
  Real3 const to = body.name == "robot" || body.moved->GetSurfaceMesh().coordinates.size() < 3
      ? body.moved->GetRootTransform().GetTranslation()
      : centroid(body.moved);
  return {to[0] - from[0], to[1] - from[1], to[2] - from[2]};
}

double TaskEnv::Impl::DepenMaxDepth(ActorHandle counterpart) const {
  std::string const name{scene->GetActor(counterpart)->GetName()};
  std::string const leaf = name.substr(name.find_last_of('/') + 1);
  std::optional<double> smallest;
  for (auto const& [glob, depth] : *depen.rule.maxDepth) {
    if (dr::GlobMatch(glob, name) || dr::GlobMatch(glob, leaf)) {
      smallest = smallest ? std::min(*smallest, depth) : depth;
    }
  }
  return smallest.value_or(0.0);
}

void TaskEnv::Impl::DepenetrateAfterDR(Error& error) {
  ResetDepenetration const& rule = depen.rule;
  double const trigger = *rule.trigger;
  double const margin = *rule.margin;
  double const tolerance = margin - trigger;
  depen.verdict = 0;
  depen.failPair.clear();
  depen.failDepth = 0.0;
  depen.drawShift = 0.0;
  depen.drawShiftVector = {0.0, 0.0, 0.0};
  depen.drawIterations = 0;
  depen.drawCounterpartActed = false;
  depen.drawPairActed = false;
  depen.drawBodyMinBefore = std::numeric_limits<double>::infinity();
  depen.drawPairMinBefore = std::numeric_limits<double>::infinity();
  auto const fail = [this](int verdict, DepenContact const& c) {
    depen.verdict = verdict;
    depen.failPair = c.pair;
    depen.failDepth = c.distance;
  };
  // A projection stop always fails the draw, naming its deepest pair or, failing that, the body.
  auto const stop =
      [this, &fail](
          std::optional<DepenContact> const& worst, std::string const& body, int& counter) {
        ++counter;
        if (worst) {
          fail(2, *worst);
        } else {
          depen.verdict = 2;
          depen.failPair = body + " (projection stopped)";
          depen.failDepth = 0.0;
        }
      };
  // Self check: a self pair below the margin redraws the hand draw.
  std::vector<DepenContact> contacts = DepenetrationContacts(error);
  MOCHI_ERROR_RETURN(error);
  DepenetrationMinimaOf(contacts, depen.drawBodyMinBefore, depen.drawPairMinBefore);
  for (DepenContact const& c : contacts) {
    if (c.body < 0 && c.distance < tolerance &&
        (depen.verdict == 0 || c.distance < depen.failDepth)) {
      fail(1, c);
    }
  }
  // Exact self check (selfExact "mesh"): a filter-allowed selfLinks pair deeper than the trigger
  // (triangle-triangle, then the depth inside the other closed mesh) redraws the hand draw. The
  // projection moves bodies rigidly, not the hand's links, so this is also the full check's
  // answer for these pairs.
  if (depen.verdict == 0 && *rule.selfExact == "mesh") {
    TransformRT const identity{};
    std::vector<std::optional<depen_geometry::Mesh>> meshes(depen.selfLinks.size());
    auto const mesh = [&](int i) -> depen_geometry::Mesh const& {
      if (!meshes[i]) {
        meshes[i] = AuditMesh(*scene->GetActor(depen.selfLinks[i]), identity);
      }
      return *meshes[i];
    };
    for (auto const& [i, j] : depen.selfMeshPairs) {
      depen_geometry::PairDepth const pd = depen_geometry::MeshPairDepth(mesh(i), mesh(j), 5e-5);
      if (pd.intersects && pd.depth > trigger) {
        ++depen.stats.selfMeshStops;
        depen.verdict = 1;
        depen.failPair = std::string{scene->GetActor(depen.selfLinks[i])->GetName()} + "|" +
            std::string{scene->GetActor(depen.selfLinks[j])->GetName()} + " (exact mesh)";
        depen.failDepth = -pd.depth;
        break;
      }
    }
  }
  if (depen.verdict != 0) {
    return;
  }
  // Projection, body by body.
  std::vector<double> shift(depen.bodies.size(), 0.0);
  // A body whose listed pair overlapped deeper than the tolerance is finished: from then on it
  // moves while any of its contacts is under the margin by more than a hundredth of the trigger, so
  // a later push (out of the hand, back toward its partner) that leaves the pair inside the trigger
  // is undone too.
  std::vector<bool> finishing(depen.bodies.size(), false);
  double const finish = margin - 0.01 * trigger;
  // The projection's bookkeeping, on every way out once a body may have moved: the draw's
  // shift is what was applied, and a moved task object's reset pose is where the projection
  // left it (ResetPoseFromBase, the displacement features), so a stopped draw kept on exhaust
  // starts from a consistent pose.
  auto const settle = [this, &shift]() {
    for (double const s : shift) {
      depen.drawShift += s;
    }
    if (depen.drawShift > 0.0) {
      for (TaskObject& object : objects) {
        for (Depenetration::Body const& body : depen.bodies) {
          if (!object.actors.empty() && object.actors.front() == body.moved) {
            object.resetWorld = WorldFromObject(object);
          }
        }
      }
    }
  };
  for (int iteration = 0; iteration < *rule.maxIterations; ++iteration) {
    bool moved = false;
    for (std::size_t b = 0; b < depen.bodies.size(); ++b) {
      Depenetration::Body const& body = depen.bodies[b];
      // Per counterpart: counterpart-side samples give the push; body-side samples only when the
      // counterpart has none, within its maxDepth. A listed body pair is read from both bodies'
      // samples (both are sampled rigid bodies), and each body takes half of its push.
      std::map<ActorHandle, bool> hasCounterpartSide;
      double deepest = std::numeric_limits<double>::infinity();
      double deepestCounterpart = std::numeric_limits<double>::infinity();
      double deepestPair = std::numeric_limits<double>::infinity();
      for (DepenContact const& c : contacts) {
        if (c.body != static_cast<int>(b)) {
          continue;
        }
        deepest = std::min(deepest, c.distance);
        double& deepestOfKind = c.otherBody >= 0 ? deepestPair : deepestCounterpart;
        deepestOfKind = std::min(deepestOfKind, c.distance);
        hasCounterpartSide[c.counterpart] = hasCounterpartSide[c.counterpart] || c.counterpartSide;
      }
      auto const used = [&hasCounterpartSide](DepenContact const& c) {
        return c.otherBody >= 0 || c.counterpartSide == hasCounterpartSide[c.counterpart];
      };
      auto const residualOf = [margin](DepenContact const& c) {
        return (c.otherBody >= 0 ? 0.5 : 1.0) * (margin - c.distance);
      };
      // Every iteration: act only on an overlap deeper than the tolerance (margin - trigger), so
      // resting contact a hair below the margin is never micro-moved; a finishing body on any
      // overlap deeper than `finish`.
      if (deepestPair < tolerance) {
        finishing[b] = true;
      }
      if (!(deepest < (finishing[b] ? finish : tolerance))) {
        continue;
      }
      std::array<double, 3> sum{0.0, 0.0, 0.0};
      double weights = 0.0;
      double deepestResidual = 0.0;
      std::array<double, 3> deepestDirection{0.0, 0.0, 0.0};
      std::map<ActorHandle, std::array<double, 3>> pushes;
      bool untrusted = false;
      std::optional<DepenContact> worst;
      // Sample areas as weights, or uniform weights for the body if any sample has none (no
      // mixing of units).
      bool uniform = false;
      for (DepenContact const& c : contacts) {
        if (c.body == static_cast<int>(b) && c.distance < margin && !(c.weight > 0.0)) {
          uniform = true;
        }
      }
      for (DepenContact const& c : contacts) {
        if (c.body != static_cast<int>(b) || !(c.distance < margin)) {
          continue;
        }
        if (!used(c)) {
          continue;
        }
        if (c.otherBody < 0 && !c.counterpartSide && !DepenAnalytic(c.counterpart) &&
            -c.distance > DepenMaxDepth(c.counterpart)) {
          untrusted = true;
          worst = c;
        }
        double const residual = residualOf(c);
        double const w = uniform ? 1.0 : c.weight;
        double const sideSign = c.counterpartSide ? -1.0 : 1.0;
        std::array<double, 3> const u{
            sideSign * c.normal[0], sideSign * c.normal[1], sideSign * c.normal[2]};
        for (int k = 0; k < 3; ++k) {
          sum[k] += w * residual * u[k];
          pushes[c.counterpart][k] += w * u[k];
        }
        weights += w;
        if (residual > deepestResidual) {
          deepestResidual = residual;
          deepestDirection = u;
          if (!untrusted) {
            worst = c;
          }
        }
      }
      if (untrusted) {
        stop(worst, body.name, depen.stats.maxDepthStops);
        settle();
        return;
      }
      if (weights == 0.0 || deepestResidual <= 0.0) {
        continue;
      }
      std::array<double, 3> move{sum[0] / weights, sum[1] / weights, sum[2] / weights};
      double const along = move[0] * deepestDirection[0] + move[1] * deepestDirection[1] +
          move[2] * deepestDirection[2];
      double const length = std::sqrt(move[0] * move[0] + move[1] * move[1] + move[2] * move[2]);
      double meanResidual = 0.0;
      for (DepenContact const& c : contacts) {
        if (c.body == static_cast<int>(b) && c.distance < margin && used(c)) {
          meanResidual += (uniform ? 1.0 : c.weight) * residualOf(c);
        }
      }
      meanResidual /= weights;
      // Pinch: the pushes cancel (the mean push is under a tenth of the mean residual), or the
      // mean push does not move the deepest sample out.
      if (!(along > 1e-9) || length < 0.1 * meanResidual) {
        stop(worst, body.name, depen.stats.pinchStops);
        settle();
        return;
      }
      double const alpha = deepestResidual / along;
      for (double& v : move) {
        v *= alpha;
      }
      double const moveLength = alpha * length;
      // Counted in shift[b] only once applied (after the push-through check).
      double const shifted = shift[b] + moveLength;
      if (shifted > *rule.maxShift) {
        stop(worst, body.name, depen.stats.maxShiftStops);
        settle();
        return;
      }
      // Push-through check, from the first iteration on: each contacted counterpart's mean push
      // points from the counterpart toward the body (centroid to centroid), or along an analytic
      // counterpart's (plane's) normal.
      TransformRT const root = body.moved->GetRootTransform();
      for (auto const& [counterpart, push] : pushes) {
        std::array<double, 3> const toward = DepenAwayFrom(counterpart, body);
        double const side = push[0] * toward[0] + push[1] * toward[1] + push[2] * toward[2];
        double const norms = std::sqrt(push[0] * push[0] + push[1] * push[1] + push[2] * push[2]) *
            std::sqrt(toward[0] * toward[0] + toward[1] * toward[1] + toward[2] * toward[2]);
        double const cosine = norms > 0.0 ? side / norms : 0.0;
        // Clearly toward the body passes; clearly away is a push-through; near zero is uncertain.
        // Both of the latter redraw, counted apart; neither ever passes.
        double const tau = *rule.tau;
        depen.stats.minSideCosine = std::min(depen.stats.minSideCosine, cosine);
        if (!(cosine > tau)) {
          stop(
              worst,
              body.name,
              cosine < -tau ? depen.stats.pushThroughStops : depen.stats.uncertainSideStops);
          settle();
          return;
        }
      }
      Real3 position = root.GetTranslation();
      for (int k = 0; k < 3; ++k) {
        position[k] += static_cast<real>(move[k]);
        depen.drawShiftVector[k] += move[k];
      }
      body.moved->SetRootTransform(TransformRT{root.GetRotation(), position}, error);
      if (body.moved->GetType() == ActorType::Rigid) {
        body.moved->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
      }
      MOCHI_ERROR_RETURN(error);
      shift[b] = shifted;
      moved = true;
      depen.drawCounterpartActed = depen.drawCounterpartActed || deepestCounterpart < tolerance;
      depen.drawPairActed = depen.drawPairActed || deepestPair < tolerance;
    }
    if (!moved) {
      break;
    }
    ++depen.drawIterations;
    contacts = DepenetrationContacts(error);
    MOCHI_ERROR_RETURN(error);
  }
  settle();
  // Full check: every body and self pair within the tolerance; counterpart-side samples at the
  // margin.
  for (DepenContact const& c : contacts) {
    bool const bad = c.distance < tolerance;
    if (bad && (depen.verdict == 0 || c.distance < depen.failDepth)) {
      fail(c.body < 0 ? 1 : 2, c);
    }
  }
  // Exact triangle test (bodyExact "box"): any counterpart triangle meeting a box body's exact
  // box shrunk by the trigger fails the draw; it sees thin unsampled parts and edges poking
  // between the body's samples, which the contacts miss.
  if (depen.verdict == 0 && *rule.bodyExact == "box") {
    namespace g = depen_geometry;
    for (Depenetration::Body const& body : depen.bodies) {
      Bounds const box = ObjectBounds(*body.moved, {});
      g::V3 center;
      g::V3 half;
      g::V3 shrunk;
      for (int k = 0; k < 3; ++k) {
        center[k] = 0.5 * (box.lo[k] + box.hi[k]);
        half[k] = 0.5 * (box.hi[k] - box.lo[k]);
        shrunk[k] = half[k] - trigger;
      }
      TransformRT const bodyFromWorld = Invert(body.moved->GetRootTransform());
      double deepest = -1.0;
      std::string deepestName;
      for (ActorHandle const counterpart : depen.counterparts) {
        Actor const* const actor = scene->GetActor(counterpart);
        if (actor->GetSurfaceMesh().coordinates.size() < 3) {
          if (actor->GetColliderType() == ColliderType::None) {
            continue; // a frame link: no collision geometry
          }
          // A collision plane (bind refuses any other meshless collider under box): the deepest
          // box corner below it, from its Mochi plane shape.
          if (auto const plane = PlaneInFrame(*actor, bodyFromWorld)) {
            double const below = g::PlaneBoxDepth(center, half, plane->first, plane->second);
            if (below > trigger && below > deepest) {
              deepest = below;
              deepestName = std::string{actor->GetName()};
            }
          }
          continue;
        }
        g::Mesh const m = AuditMesh(*actor, bodyFromWorld);
        for (auto const& t : m.t) {
          g::V3 const& a = m.v[t[0]];
          g::V3 const& b = m.v[t[1]];
          g::V3 const& c = m.v[t[2]];
          bool outside = false;
          for (int k = 0; k < 3 && !outside; ++k) {
            double const lo = std::min({a[k], b[k], c[k]}) - center[k];
            double const hi = std::max({a[k], b[k], c[k]}) - center[k];
            outside = lo > shrunk[k] || hi < -shrunk[k];
          }
          if (outside || !g::TriBoxOverlap(center, shrunk, a, b, c)) {
            continue;
          }
          double const depth = g::BoxDepth(center, half, a, b, c, trigger, 1e-5);
          if (depth > deepest) {
            deepest = depth;
            deepestName = std::string{actor->GetName()};
          }
        }
      }
      if (deepest >= 0.0) {
        ++depen.stats.boxStops;
        depen.verdict = 2;
        depen.failPair = deepestName + " inside " + body.name + " (exact)";
        depen.failDepth = -deepest;
        break;
      }
    }
  }
  // A self pair found only after the projection still redraws the bodies (the order is fixed).
  // The projection moves bodies rigidly, so this should never happen: counted as a canary for a
  // stale query.
  if (depen.verdict == 1) {
    depen.verdict = 2;
    ++depen.stats.selfAfterProjection;
  }
}

bool TaskEnv::Impl::BindLinkParents(std::string& error) {
  for (robotics::SpawnEntry& spawn : task.resetState) {
    std::string const object{View(spawn.name)};
    std::string parent{View(spawn.parent)};
    if (!dr::NamesLink(parent)) {
      continue;
    }
    superdex::Error status;
    DynamicArray<Actor*> links;
    if (WriteRoleTarget(parent, units, error)) {
      links = dr::ResolveLinks(parent, *botScene, status);
    }
    if (links.size() != 1) {
      return Refuse(error, "objects." + object + ": its parent " + parent + " is no robot's link");
    }
    linkParents[object] = {links[0], links[0]->GetRootTransform()};
    spawn.parent = {};
  }
  return true;
}

DynamicArray<ResolvedSpawn> TaskEnv::Impl::ResolveObjects(
    DynamicArray<DREpisodeEntry> const& values,
    TransformRT const& worldFromRoot,
    Error& error) const {
  DynamicArray<ResolvedSpawn> resolved = ResolveResetState(task, values, worldFromRoot, error);
  if (linkParents.empty()) {
    return resolved;
  }
  std::map<std::string_view, TransformRT> placed;
  for (ResolvedSpawn& spawn : resolved) { // an object comes after its parent
    if (auto const on = linkParents.find(View(spawn.name)); on != linkParents.end()) {
      spawn.worldFromSpawn = on->second.worldFromLink * spawn.parentFromSpawn;
    } else if (auto const parent = placed.find(View(spawn.parent)); parent != placed.end()) {
      spawn.worldFromSpawn = parent->second * spawn.parentFromSpawn;
    }
    placed[View(spawn.name)] = spawn.worldFromSpawn;
  }
  return resolved;
}

void TaskEnv::Impl::CheckLinkParents(Error& error) const {
  MOCHI_ERROR_RETURN(error);
  for (auto const& [object, on] : linkParents) {
    constexpr real kMoved = 1e-4_r; // [m] and [rad]
    TransformRT const moved = RelativePose(on.worldFromLink, on.link->GetRootTransform());
    if (Norm(moved.GetTranslation()) > kMoved ||
        Norm(moved.GetRotation().ToRotationVector()) > kMoved) {
      MOCHI_LOG_ERROR(
          "TaskEnv: objects.%s starts on a link that something has moved since: settling, a reset "
          "event, DR or a frame bank",
          object.c_str());
      MOCHI_ERROR_SET(error, "an object starts on a link that has left the robot's start pose");
      return;
    }
  }
}

bool TaskEnv::Impl::Overlapping() const {
  return validityObject != nullptr &&
      Overlaps(*validityObject, validityBounds, validityLinks, config.resetValidity.depth);
}

void TaskEnv::Impl::ResetDraw(
    int64_t episode,
    int draw,
    BoundFrames const* restore,
    int64_t bankEpisode,
    int64_t frame,
    Error& error) {
  ready = false;
  DREpisode values = EpisodeValues(episode, error, draw, depen.active ? depen.handDraw : 0);
  uint64_t const seed = ParseSeed(View(values.episodeSeed), error);
  MOCHI_ERROR_RETURN(error);
  // Pre-bind current episode's pooled candidate metadata before DrawStationAlpha so station bounds
  // referencing derived descriptors (e.g. cube.bbox_z) read THIS episode's selection, never the
  // previous episode's.
  if (stationBounds[0] && std::any_of(objects.begin(), objects.end(), [](TaskObject const& o) {
        return !o.pool.empty();
      })) {
    DynamicArray<ResolvedSpawn> const pre =
        ResolveResetState(task, values.values, TransformRT{}, error);
    MOCHI_ERROR_RETURN(error);
    for (ResolvedSpawn const& spawn : pre) {
      for (TaskObject& object : objects) {
        if (object.name != spawn.name.c_str() || object.pool.empty()) {
          continue;
        }
        for (std::size_t k = 0; k < object.pool.size(); ++k) {
          if (object.pool[k].prefabName == spawn.prefabName.c_str()) {
            TaskObject::PooledCandidate const& cand = object.pool[k];
            object.activeIndex = k;
            object.activePrefab = cand.prefabName;
            object.actors = cand.actors;
            object.links = cand.links;
            object.spawnFromActor = cand.spawnFromActor;
            object.actorFromObject = cand.actorFromObject;
            object.derivedMass = cand.derivedMass;
            object.derivedBboxExtents = cand.derivedBboxExtents;
            break;
          }
        }
      }
    }
  }
  stationAlpha = DrawStationAlpha(seed);
  DynamicArray<ResolvedSpawn> const resolved =
      ResolveObjects(values.values, EpisodeWorldFromTask(), error);
  MOCHI_ERROR_RETURN(error);
  scene->RestoreState(*baseline, /*releaseImmediately*/ false, error);
  MOCHI_ERROR_RETURN(error);
  solved = false;
  ResetControllers();
  for (ResolvedSpawn const& spawn : resolved) {
    for (TaskObject& object : objects) {
      if (object.name != spawn.name.c_str()) {
        continue;
      }
      if (!object.pool.empty()) {
        std::size_t activeIdx = 0;
        bool found = false;
        for (std::size_t k = 0; k < object.pool.size(); ++k) {
          if (object.pool[k].prefabName == spawn.prefabName.c_str()) {
            activeIdx = k;
            found = true;
            break;
          }
        }
        MOCHI_ERROR_IF(!found, error, "TaskEnv: pooled prefab draw matched no candidate");
        MOCHI_ERROR_RETURN(error);
        ActivatePooledCandidate(object, activeIdx, spawn.worldFromSpawn, error);
        MOCHI_ERROR_RETURN(error);
        if (validityObject != nullptr && object.name == config.resetValidity.object) {
          validityObject = FrameActor(object);
          validityBounds = ObjectBounds(*validityObject, object.links);
        }
        continue;
      }
      object.resetWorld = ObjectAt(object, spawn.worldFromSpawn);
      for (std::size_t a = 0; a < object.actors.size(); ++a) {
        Actor* const actor = object.actors[a];
        if (actor->IsStatic()) {
          if (stationBounds[0] || !linkParents.empty()) {
            // A moved static actor gets there during the next step: without velocity.
            actor->SetRootTransform(spawn.worldFromSpawn * object.spawnFromActor[a], error);
            actor->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
          }
          continue;
        }
        actor->SetRootTransform(spawn.worldFromSpawn * object.spawnFromActor[a], error);
        // The baseline holds whatever velocity the construction settle left the object with.
        if (actor->GetType() == ActorType::Rigid) {
          actor->SetVelocity(Real3{0_r, 0_r, 0_r}, Real3{0_r, 0_r, 0_r}, error);
        }
      }
    }
  }
  MOCHI_ERROR_RETURN(error);
  MoveMounts(seed, error);
  MOCHI_ERROR_RETURN(error);
  BeginEpisode(episode, seed, values, restore, bankEpisode, frame, error);
  MOCHI_ERROR_RETURN(error);
  episodeValues = std::move(values);
  ready = true;
}

std::optional<TaskEnv::Impl::BoundFrames> TaskEnv::Impl::BindBank(
    std::shared_ptr<superdex::recorder::FrameBank const> bank,
    std::optional<std::pair<int64_t, int64_t>> frame,
    std::string& error) const {
  if (units.size() > 1) {
    error = "a lab of several slots restores no frame banks yet";
    return std::nullopt;
  }
  Error status;
  std::unique_ptr<superdex::recorder::EpisodeRestorer> restorer =
      superdex::recorder::EpisodeRestorer::Create(*scene, bank, status);
  if (!status.IsOK()) {
    error = std::string{"the frame bank does not fit the scene: "} + status.GetDescription();
    return std::nullopt;
  }
  std::vector<superdex::recorder::RecordedActor> const& bound = restorer->GetActors();
  auto const boundIndex = [&bound](Actor const* actor) {
    auto const found = std::find_if(bound.begin(), bound.end(), [actor](auto const& recorded) {
      return recorded.handle == actor->GetHandle();
    });
    return found == bound.end() ? -1 : static_cast<int32_t>(found - bound.begin());
  };
  for (Actor const* actor : RequiredActors()) {
    if (boundIndex(actor) < 0) {
      error = std::string{"the frame bank does not restore "} + actor->GetName();
      return std::nullopt;
    }
  }
  int32_t const robotActor = boundIndex(robot);
  std::vector<real> target;
  for (superdex::recorder::BankEpisode const& episode : bank->episodes) {
    for (std::size_t c = 0; c < controllers->Controllers().size(); ++c) {
      if (!ReadTarget(episode, robotActor, c, 0, target)) {
        error = "the frame bank records no target of the kind controller " +
            controllers->Controllers()[c].name + " takes";
        return std::nullopt;
      }
    }
  }
  if (frame) {
    if (!CheckJoints(*bank, bound, frame->first, frame->second, error)) {
      return std::nullopt;
    }
  } else {
    bool const checked = CheckedBanks().Mutate([&bank](auto& banks) {
      std::erase_if(banks, [](auto const& b) { return b.expired(); });
      return std::any_of(
          banks.begin(), banks.end(), [&bank](auto const& b) { return b.lock() == bank; });
    });
    if (!checked) {
      if (!CheckJoints(*bank, bound, -1, -1, error)) {
        return std::nullopt;
      }
      CheckedBanks().Mutate([&bank](auto& banks) { banks.push_back(bank); });
    }
  }
  std::vector<int32_t> heldActors;
  heldActors.reserve(held.size());
  for (HeldBot const& bot : held) {
    heldActors.push_back(boundIndex(bot.controllers->Robot()));
  }
  return BoundFrames{
      .bank = std::move(bank),
      .restorer = std::move(restorer),
      .robotActor = robotActor,
      .heldActors = std::move(heldActors)};
}

bool TaskEnv::Impl::ReadTarget(
    superdex::recorder::BankEpisode const& episode,
    int32_t robotActor,
    std::size_t c,
    std::size_t frame,
    std::vector<real>& target) const {
  // A diff_ik filter's arm takes the recorded pose target of its TCP.
  return ReadTarget(
      *controllers,
      episode,
      robotActor,
      c,
      frame,
      target,
      static_cast<int>(c) == ikArm ? kPose : std::string_view{});
}

bool TaskEnv::Impl::ReadTarget(
    RobotControllers const& from,
    superdex::recorder::BankEpisode const& episode,
    int32_t robotActor,
    std::size_t c,
    std::size_t frame,
    std::vector<real>& target,
    std::string_view kind) {
  RobotControllers::Controller const& controller = from.Controllers()[c];
  std::string_view const inputKind = kind.empty() ? std::string_view{controller.kind} : kind;
  auto const* const recorded = std::find_if(
      episode.controllers.begin(), episode.controllers.end(), [&](auto const& candidate) {
        return candidate.robotActor == robotActor &&
            std::string_view{candidate.id} == controller.name;
      });
  std::size_t const frames = episode.frames.size();
  // Appends field `name` at `frame`, at `dofs` or whole; false unless it is `width` wide.
  auto const append = [&](std::string_view name, std::size_t width, std::vector<int> const* dofs) {
    if (recorded == episode.controllers.end()) {
      return false;
    }
    auto const* const field = std::find_if(
        recorded->targets.begin(), recorded->targets.end(), [name](auto const& candidate) {
          return std::string_view{candidate.name} == name;
        });
    auto const fieldWidth =
        static_cast<std::size_t>(field == recorded->targets.end() ? 0 : field->width);
    if (fieldWidth != width || field->values.size() != width * frames) {
      return false;
    }
    real const* const values = field->values.data() + frame * fieldWidth;
    if (dofs == nullptr) {
      target.insert(target.end(), values, values + width);
    } else {
      for (int const dof : *dofs) {
        target.push_back(values[dof]);
      }
    }
    return true;
  };
  target.clear();
  if (inputKind == kPose) {
    if (!append(kTargetTranslationField, 3, nullptr) ||
        !append(kTargetQuaternionField, 4, nullptr)) {
      return false;
    }
    if (target[6] < 0) {
      std::transform(target.begin() + 3, target.end(), target.begin() + 3, std::negate<>{});
    }
    return true;
  }
  if (inputKind == kClosure) {
    return append(kClosureTargetField, 1, nullptr);
  }
  // Recorded for every robot DOF, as BASIC_JSC_PD records it; a reference input's rates and
  // efforts are zero.
  if (!append(
          kJointPositionTargetField,
          static_cast<std::size_t>(from.Robot()->GetNumDofs()),
          &controller.dofs)) {
    return false;
  }
  target.resize(controller.width, 0_r);
  return true;
}

std::vector<Actor const*> TaskEnv::Impl::RequiredActors() const {
  std::vector<Actor const*> required{robot};
  for (TaskObject const& object : objects) {
    for (Actor const* actor : object.actors) {
      if (!actor->IsStatic()) {
        required.push_back(actor);
      }
    }
  }
  return required;
}

bool TaskEnv::Impl::CheckJoints(
    superdex::recorder::FrameBank const& bank,
    std::vector<superdex::recorder::RecordedActor> const& bound,
    int64_t episode,
    int64_t frame,
    std::string& error) const {
  for (std::size_t a = 0; a < bound.size(); ++a) {
    Actor const* const actor = scene->GetActor(bound[a].handle);
    if (bound[a].type != ActorType::Articulated || bound[a].isStatic) {
      continue;
    }
    auto const dofs = static_cast<std::size_t>(actor->GetNumDofs());
    std::vector<Real2> limits(dofs);
    actor->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
    std::size_t const firstEpisode = episode < 0 ? 0 : static_cast<std::size_t>(episode);
    std::size_t const endEpisode = episode < 0 ? bank.episodes.size() : firstEpisode + 1;
    for (std::size_t e = firstEpisode; e < endEpisode; ++e) {
      auto const& joints = bank.episodes[e].actors[a].jointPositions;
      std::size_t const first = episode < 0 ? 0 : static_cast<std::size_t>(frame) * dofs;
      std::size_t const end = episode < 0 ? joints.size() : first + dofs;
      for (std::size_t i = first; i < end; ++i) {
        Real2 const& limit = limits[i % dofs];
        double const q = joints[i];
        if (limit[0] <= limit[1] &&
            (q < limit[0] - kJointLimitSlack || q > limit[1] + kJointLimitSlack)) {
          std::array<char, 160> text{};
          std::snprintf(
              text.data(),
              text.size(),
              " DOF %zu at bank episode %zu, frame %zu is %g, beyond [%g, %g]",
              i % dofs,
              e,
              i / dofs,
              q,
              static_cast<double>(limit[0]),
              static_cast<double>(limit[1]));
          error = std::string{"the frame bank's "} + actor->GetName() + text.data();
          return false;
        }
      }
    }
  }
  return true;
}

void TaskEnv::Impl::WarnOfOtherStartupDr(
    std::shared_ptr<superdex::recorder::FrameBank const> const& bank,
    int64_t episode) const {
  auto const warned = [&bank](std::vector<WarnedBank>& banks) {
    std::erase_if(banks, [](WarnedBank const& b) { return b.owned && b.owner.expired(); });
    return std::any_of(
        banks.begin(), banks.end(), [&bank](WarnedBank const& b) { return b.bank == bank.get(); });
  };
  if (WarnedBanks().Mutate(warned)) {
    return;
  }
  auto const& properties = bank->episodes[episode].properties;
  auto const* const found =
      std::find_if(properties.begin(), properties.end(), [](auto const& property) {
        return std::string_view{property.key} == names::kDrValuesProperty;
      });
  if (found == properties.end()) {
    return;
  }
  DREpisode recorded;
  bool const readable = SReflect::FromJsonString(recorded, std::string{found->value});
  if (readable && SameStartup(recorded)) {
    return;
  }
  bool const first = WarnedBanks().Mutate([&](std::vector<WarnedBank>& banks) {
    if (warned(banks)) {
      return false;
    }
    banks.push_back({bank.get(), bank, bank.use_count() > 0});
    return true;
  });
  if (first && readable) {
    MOCHI_LOG_WARNING(
        "TaskEnv: frame bank episode %lld was recorded with other startup DR values than this "
        "env's (expectDifferentDr silences this)",
        static_cast<long long>(episode));
  } else if (first) {
    MOCHI_LOG_WARNING(
        "TaskEnv: frame bank episode %lld has DR values this env cannot read",
        static_cast<long long>(episode));
  }
}

void TaskEnv::Impl::RestoreFrame(
    BoundFrames const& bound,
    int64_t episode,
    int64_t frame,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const& episodes = bound.bank->episodes;
  if (episode < 0 || std::cmp_greater_equal(episode, episodes.size()) || frame < 0 ||
      std::cmp_greater_equal(frame, episodes[episode].frames.size())) {
    MOCHI_LOG_ERROR(
        "TaskEnv: episode %lld, frame %lld is not one of the bank's",
        static_cast<long long>(episode),
        static_cast<long long>(frame));
    MOCHI_ERROR_SET(error, "the frame is not in the bank");
    return;
  }
  if (!bound.expectDifferentDr) {
    WarnOfOtherStartupDr(bound.bank, episode);
  }
  auto const e = static_cast<std::size_t>(episode);
  auto const f = static_cast<std::size_t>(frame);
  bound.restorer->RestoreFrame(e, f, error);
  MOCHI_ERROR_RETURN(error);
  for (TaskObject& object : objects) {
    object.resetWorld = WorldFromObject(object);
    SignAsBanked(object, bound.bank->episodes[e], f);
  }
  RestartCriteriaProgress();
  ResetControllers();
  SetInitialInputs();
  // Nothing steps: the next decision's control applies the inputs, as after any reset.
  std::vector<real> target;
  std::vector<real> const recordedOffsets = RecordedOffsets(episodes[e]);
  for (std::size_t c = 0; c < inputs.size(); ++c) {
    if (ReadTarget(episodes[e], bound.robotActor, c, f, target) &&
        std::all_of(target.begin(), target.end(), [](real v) { return std::isfinite(v); })) {
      ShiftRecordedTarget(c, recordedOffsets, target);
      inputs[c] = target;
    }
  }
  // A held bot the bank restores holds its recorded targets; else where the restore left it.
  for (std::size_t h = 0; h < held.size(); ++h) {
    HeldBot& bot = held[h];
    for (std::size_t c = 0; c < bot.inputs.size() && bound.heldActors[h] >= 0; ++c) {
      if (ReadTarget(*bot.controllers, episodes[e], bound.heldActors[h], c, f, target) &&
          std::all_of(target.begin(), target.end(), [](real v) { return std::isfinite(v); })) {
        bot.inputs[c] = target;
      }
    }
  }
  inputsRestored = true;
  bankRestored = true;
  restoredGravity = RecordedGravity(episodes[e]);
  restoredSkipPoseDr = bound.skipPoseDr;
  ResetActions();
}

std::vector<real> TaskEnv::Impl::RecordedOffsets(
    superdex::recorder::BankEpisode const& episode) const {
  for (superdex::recorder::BankProperty const& property : episode.properties) {
    if (std::string_view{property.key} != names::kEncoderOffsetsProperty) {
      continue;
    }
    picojson::value json;
    std::string const text{property.value};
    std::string parsed;
    picojson::parse(json, text.begin(), text.end(), &parsed);
    if (!parsed.empty() || !json.is<picojson::object>()) {
      return {};
    }
    auto const& joints = json.get<picojson::object>();
    Error status;
    ArticulatedShapeInfo const shape = robot->GetArticulatedShapeInfo(status);
    std::vector<real> offsets(
        static_cast<std::size_t>(robot->GetNumDofs()), std::numeric_limits<real>::quiet_NaN());
    std::size_t const count = std::min(shape.jointNames.size(), shape.dofInfo.size());
    for (std::size_t j = 0; status.IsOK() && j < count; ++j) {
      auto const found = joints.find(std::string{std::string_view{shape.jointNames[j]}});
      if (found == joints.end() || !found->second.is<picojson::array>()) {
        continue;
      }
      auto const& values = found->second.get<picojson::array>();
      ArticulatedDofInfo const& info = shape.dofInfo[j];
      for (int i = 0; i < info.GetSize() && std::cmp_less(i, values.size()); ++i) {
        if (values[i].is<double>()) {
          offsets[static_cast<std::size_t>(info.offset) + static_cast<std::size_t>(i)] =
              static_cast<real>(values[i].get<double>());
        }
      }
    }
    return offsets;
  }
  return {};
}

void TaskEnv::Impl::ShiftRecordedTarget(
    std::size_t c,
    std::vector<real> const& recorded,
    std::vector<real>& target) const {
  if (recorded.empty()) {
    return;
  }
  RobotControllers::Controller const& controller = controllers->Controllers()[c];
  bool const joints = controller.kind == kJointPositions || controller.kind == kJointReference;
  for (std::size_t i = 0; i < controller.dofs.size(); ++i) {
    auto const dof = static_cast<std::size_t>(controller.dofs[i]);
    real const delta = dof < recorded.size() && !std::isnan(recorded[dof])
        ? controllers->MeasurementOffset(controller.dofs[i]) - recorded[dof]
        : 0_r;
    if (delta == 0_r) {
      continue;
    }
    if (!joints) {
      MOCHI_LOG_WARNING_ONCE(
          "TaskEnv: a frame bank restore keeps a pose input's recorded target although its "
          "encoder offsets differ from the recording's");
      return;
    }
    if (i < target.size()) {
      target[i] += delta;
    }
  }
}

std::optional<Real3> TaskEnv::Impl::RecordedGravity(
    superdex::recorder::BankEpisode const& episode) {
  for (superdex::recorder::BankProperty const& property : episode.properties) {
    if (std::string_view{property.key} != names::kGravityProperty) {
      continue;
    }
    picojson::value json;
    std::string const text{property.value};
    std::string parsed;
    picojson::parse(json, text.begin(), text.end(), &parsed);
    if (!parsed.empty() || !json.is<picojson::array>() || json.get<picojson::array>().size() != 3) {
      return std::nullopt;
    }
    Real3 gravity{};
    for (int i = 0; i < 3; ++i) {
      picojson::value const& v = json.get<picojson::array>()[i];
      if (!v.is<double>() || !std::isfinite(v.get<double>())) {
        return std::nullopt;
      }
      gravity[i] = static_cast<real>(v.get<double>());
    }
    return gravity;
  }
  return std::nullopt;
}

void TaskEnv::Impl::BeginEpisode(
    int64_t episode,
    uint64_t seed,
    DREpisode const& values,
    BoundFrames const* restore,
    int64_t bankEpisode,
    int64_t frame,
    Error& error) {
  for (TaskObject& object : objects) {
    if (object.supported) {
      object.actors.front()->ClearExternalForces();
      object.supported = false;
    }
  }
  // Before the reset's DR, which writes its pair fields again.
  RestoreContactPairs(error);
  MOCHI_ERROR_RETURN(error);
  result = {};
  newtonMaxIter = scene->GetSolverParams().nonLinearSolver.maxIter;
  rejectedEffect.clear();
  result.episode = episode;
  episodeSeed = seed;
  result.steps =
      started || !config.randomInitialStep ? 0 : RandomInitialStep(episodeSeed, maxSteps);
  started = true;
  inputsRestored = false;
  bankRestored = false;
  restoredGravity.reset();
  restoredSkipPoseDr = false;
  std::fill(lastAction.begin(), lastAction.end(), 0.0f);
  std::fill(previousAction.begin(), previousAction.end(), 0.0f);
  replayActions.clear();
  replayNext = 0;
  lastStepReplayed = false;
  step = 0;
  if (gravityChanged) {
    scene->SetGravity(gravity);
    gravityChanged = false;
  }
  StartCriteria();
  // The episode's encoder offsets before anything reads the joints: a restore and the reset
  // events reset the controllers and take their inputs from the readings.
  randomizer->ApplyResetOf(values, {kMeasurementFields.data(), kMeasurementFields.size()}, error);
  MOCHI_ERROR_RETURN(error);
  if (restore != nullptr) {
    RestoreFrame(*restore, bankEpisode, frame, error);
  }
  components->ResetEvents(error);
  MOCHI_ERROR_RETURN(error);
  // After the custom resets, so every reset path writes the same physics.
  ApplyDR(values, error);
  MOCHI_ERROR_RETURN(error);
  // Reset depenetration: after the reset DR (the hand's start joints are final), before anything
  // takes the start state (see ResetDepenetration).
  if (depen.active) {
    DepenetrateAfterDR(error);
    MOCHI_ERROR_RETURN(error);
  }
  // After the reset events and DR, so a pose input holds the tool where the reset left it.
  if (!inputsRestored) {
    SetInitialInputs();
  }
  components->ResetCommands(error);
  MOCHI_ERROR_RETURN(error);
  // A reset event may set the gravity (palm_tilt), after the controllers' Reset read it.
  for (RobotUnit* unit : units) {
    unit->controllers->RefreshGravity();
  }
  terms->Reset();
  // As mjlab after a reset: the commands' compute once, advancing no time.
  components->Update(0.0, error);
  MOCHI_ERROR_RETURN(error);
  ResetActions();
}

void TaskEnv::Impl::StartEpisode(Error& error) {
  SettleAfterReset(error);
  CheckLinkParents(error);
  MOCHI_ERROR_RETURN(error);
  StartMeasurements(error);
  MOCHI_ERROR_RETURN(error);
  components->Started(error);
  MOCHI_ERROR_RETURN(error);
  for (std::unique_ptr<StartPose> const& start : startPoses) {
    start->value = start->pose();
  }
  ClearLimits(error);
  MOCHI_ERROR_RETURN(error);
  ReadRecords();
  observationGraph.SetEpisodeSeed(episodeSeed);
  observationGraph.Reset(error);
  SampleObservations(error);
  MOCHI_ERROR_RETURN(error);
  SnapshotRecord();
  if (StateBoundsOn()) {
    ObjectPositions(objectStarts);
  }
}

void TaskEnv::Impl::SettleAfterReset(Error& error) {
  if (config.resetSettleSteps == 0 || inputsRestored) {
    return;
  }
  // A reset zeroes the last action.
  Span<float const> const zero{lastAction.data(), lastAction.size()};
  for (RobotUnit* unit : units) {
    unit->actionManager.SetSettling(true);
  }
  resetSettling = true;
  for (int i = 0; i < config.resetSettleSteps && error.IsOK(); ++i) {
    for (RobotUnit* unit : units) {
      unit->ProcessAction(unit->ActionOf(zero), i);
    }
    RunControlStep(/*sample*/ false, /*reapply*/ i, error);
  }
  resetSettling = false;
  for (RobotUnit* unit : units) {
    unit->actionManager.SetSettling(false);
    unit->controllers->Reset();
  }
  MOCHI_ERROR_RETURN(error);
  step = 0;
  StartCriteria();
  SetInitialInputs();
  components->Settled(error);
}

bool TaskEnv::Impl::BindResetValidity(std::string& error) {
  ResetValidity const& rule = config.resetValidity;
  if (rule.object.empty()) {
    return true;
  }
  if (!(rule.depth >= 0.0) || rule.retries < 0) {
    return Refuse(error, "resetValidity: depth and retries must not be negative");
  }
  for (TaskObject const& object : objects) {
    if (object.name == rule.object &&
        (object.actors.front()->GetType() == ActorType::Rigid || !object.links.empty())) {
      validityObject = FrameActor(object);
      validityBounds = ObjectBounds(*validityObject, object.links);
    }
  }
  if (validityObject == nullptr) {
    return Refuse(
        error, "resetValidity: '" + rule.object + "' is not a rigid or articulated task object");
  }
  std::string glob = rule.links;
  std::string_view rest;
  if (RobotUnit const* const unit = UnitOf(rule.links, rest);
      unit != nullptr && rest.starts_with("end_effector.")) {
    constexpr std::string_view kSet = "end_effector.";
    auto const set = unit->linkSets.find(std::string{rest.substr(kSet.size())});
    if (set == unit->linkSets.end()) {
      return Refuse(error, "resetValidity: the robot has no link set '" + rule.links + "'");
    }
    glob = Alternatives(Prefixed(unit->prefix, set->second));
  }
  for (auto const& [name, link] : features.links) {
    if (dr::GlobMatch(glob, name) && link->GetSurfaceMesh().coordinates.size() >= 3) {
      validityLinks.push_back(link);
    }
  }
  if (validityLinks.empty()) {
    return Refuse(error, "resetValidity: '" + rule.links + "' matches no link with a surface");
  }
  return true;
}

bool TaskEnv::Impl::BindDepenBodyPairs(ResetDepenetration const& rule, std::string& error) {
  if (!rule.bodyPairs || rule.bodyPairs->empty()) {
    return true;
  }
  if (*rule.bodyExact == "box") {
    return Refuse(
        error, R"(resetDepenetration: bodyExact "box" has no exact test for bodyPairs; list none)");
  }
  auto const indexOf = [this](std::string const& name) {
    for (std::size_t b = 0; b < depen.bodies.size(); ++b) {
      if (depen.bodies[b].name == name) {
        return static_cast<int>(b);
      }
    }
    return -1;
  };
  for (std::vector<std::string> const& names : *rule.bodyPairs) {
    std::string label;
    for (std::string const& name : names) {
      label += (label.empty() ? "" : ", ") + name;
    }
    if (names.size() != 2 || names[0] == names[1]) {
      return Refuse(
          error, "resetDepenetration: bodyPairs entry [" + label + "] is not two different bodies");
    }
    int const a = indexOf(names[0]);
    int const b = indexOf(names[1]);
    if (a < 0 || b < 0) {
      return Refuse(
          error, "resetDepenetration: bodyPairs entry [" + label + "] names a body not in bodies");
    }
    if (names[0] == "robot" || names[1] == "robot") {
      return Refuse(error, "resetDepenetration: bodyPairs takes task objects, not 'robot'");
    }
    std::pair<int, int> const pair{std::min(a, b), std::max(a, b)};
    if (std::find(depen.bodyPairs.begin(), depen.bodyPairs.end(), pair) != depen.bodyPairs.end()) {
      return Refuse(error, "resetDepenetration: bodyPairs lists [" + label + "] twice");
    }
    depen.bodyPairs.push_back(pair);
  }
  return true;
}

bool TaskEnv::Impl::DepenLinks(
    std::string const& linkSpec,
    std::vector<ActorHandle>& out,
    std::string& error) {
  if (linkSpec.empty()) {
    return true;
  }
  std::string glob = linkSpec;
  if (constexpr std::string_view kSet = "end_effector."; linkSpec.starts_with(kSet)) {
    auto const set = linkSets.find(linkSpec.substr(kSet.size()));
    if (set == linkSets.end()) {
      return Refuse(error, "resetDepenetration: the robot has no link set '" + linkSpec + "'");
    }
    glob = Alternatives(set->second);
  }
  for (auto const& [name, link] : features.links) {
    if (dr::GlobMatch(glob, name)) {
      out.push_back(link->GetHandle());
    }
  }
  if (out.empty()) {
    return Refuse(error, "resetDepenetration: '" + linkSpec + "' matches no link");
  }
  return true;
}

bool TaskEnv::Impl::BindResetDepenetration(std::string& error) {
  if (!config.resetDepenetration) {
    return true;
  }
  ResetDepenetration const& rule = *config.resetDepenetration;
  if (!config.resetValidity.object.empty()) {
    return Refuse(
        error,
        "resetDepenetration: the lab also sets resetValidity's object; one block owns the reset "
        "loop");
  }
  std::vector<std::string> missing;
  for (auto const& [present, key] : std::initializer_list<std::pair<bool, char const*>>{
           {rule.bodies.has_value(), "bodies"},
           {rule.against.has_value(), "against"},
           {rule.actors.has_value(), "actors"},
           {rule.selfLinks.has_value(), "selfLinks"},
           {rule.trigger.has_value(), "trigger"},
           {rule.margin.has_value(), "margin"},
           {rule.maxIterations.has_value(), "maxIterations"},
           {rule.maxShift.has_value(), "maxShift"},
           {rule.tau.has_value(), "tau"},
           {rule.maxDepth.has_value(), "maxDepth"},
           {rule.retries.has_value(), "retries"},
           {rule.redrawResetDr.has_value(), "redrawResetDr"},
           {rule.onExhaust.has_value(), "onExhaust"},
           {rule.bodyExact.has_value(), "bodyExact"},
           {rule.selfExact.has_value(), "selfExact"}}) {
    if (!present) {
      missing.emplace_back(key);
    }
  }
  if (!missing.empty()) {
    std::string list;
    for (std::string const& key : missing) {
      list += (list.empty() ? "" : ", ") + key;
    }
    return Refuse(error, "resetDepenetration: every key is required; missing " + list);
  }
  if (*rule.bodyExact != "box" && *rule.bodyExact != "none") {
    return Refuse(error, R"(resetDepenetration: bodyExact is "box" or "none")");
  }
  if (*rule.selfExact != "mesh" && *rule.selfExact != "none") {
    return Refuse(error, R"(resetDepenetration: selfExact is "mesh" or "none")");
  }
  if (*rule.onExhaust != "count" && *rule.onExhaust != "error") {
    return Refuse(error, R"(resetDepenetration: onExhaust is "count" or "error")");
  }
  bool const tauInRange = *rule.tau >= 0.0 && *rule.tau < 1.0;
  if (!(*rule.trigger >= 0.0) || !(*rule.margin >= 0.0) || *rule.maxIterations < 0 ||
      !(*rule.maxShift > 0.0) || *rule.retries < 0 || !tauInRange) {
    return Refuse(
        error,
        "resetDepenetration: trigger and margin must be >= 0, maxShift > 0, maxIterations and "
        "retries >= 0");
  }
  if (config.slots.size() > 1) {
    return Refuse(error, "resetDepenetration: not for a multi-slot lab");
  }
  if (config.drValues) {
    return Refuse(
        error,
        "resetDepenetration: given DR values cannot replay a depenetrated start (the projection and "
        "the redraws are not in them); replay from (seed, episode)");
  }
  // The reset event kinds checked to stay valid after a projection that follows the reset DR.
  static constexpr std::array<std::string_view, 7> kAudited = {
      "pose_from_start",
      "object_support_fadeout",
      "interval_push",
      "push_robot",
      "palm_tilt",
      "constraint_scale",
      "randomize_field"};
  for (EventSpec const& event : config.events) {
    if (std::find(kAudited.begin(), kAudited.end(), event.kind) == kAudited.end()) {
      return Refuse(
          error,
          "resetDepenetration: event '" + event.name + "' of kind '" + event.kind +
              "' is not audited against the projection");
    }
  }
  depen = {};
  depen.rule = rule;
  for (std::string const& name : *rule.bodies) {
    Depenetration::Body body;
    body.name = name;
    if (name == "robot") {
      if (units.size() != 1) {
        return Refuse(error, "resetDepenetration: body 'robot' needs exactly one robot");
      }
      Actor* const robot = units.front()->robot;
      Error linksError;
      Span<ActorHandle const> const links = robot->GetNestedLinkActors(linksError);
      if (!linksError.IsOK()) {
        return Refuse(
            error,
            "resetDepenetration: body 'robot': the robot's links cannot be read: " +
                linksError.ToString());
      }
      body.own.assign(links.begin(), links.end());
      body.own.push_back(robot->GetHandle());
      body.moved = robot;
    } else {
      for (TaskObject const& object : objects) {
        if (object.name == name) {
          if (!object.pool.empty()) {
            return Refuse(
                error,
                "resetDepenetration: pooled PrefabSelection object '" + name +
                    "' is not supported as a depenetration body (use per_env mode)");
          }
          if (object.actors.size() == 1 && object.links.empty() &&
              object.actors.front()->GetType() == ActorType::Rigid) {
            body.moved = object.actors.front();
            body.own.push_back(body.moved->GetHandle());
          }
        }
      }
      if (body.moved == nullptr) {
        return Refuse(
            error, "resetDepenetration: body '" + name + "' is not a one-actor rigid task object");
      }
    }
    depen.bodies.push_back(std::move(body));
  }
  if (!BindDepenBodyPairs(rule, error)) {
    return false;
  }
  if (!DepenLinks(*rule.against, depen.counterparts, error) ||
      !DepenLinks(*rule.selfLinks, depen.selfLinks, error)) {
    return false;
  }
  for (std::string const& name : *rule.actors) {
    bool found = false;
    int matches = 0;
    scene->ForEachActor([&](Actor* actor) {
      std::string const full{actor->GetName()};
      if (full == name || full.substr(full.find_last_of('/') + 1) == name) {
        ++matches;
        if (!found) {
          depen.counterparts.push_back(actor->GetHandle());
          found = true;
        }
      }
    });
    if (matches > 1) {
      return Refuse(
          error, "resetDepenetration: actor name '" + name + "' matches more than one actor");
    }
    if (!found) {
      std::string names;
      scene->ForEachActor([&](Actor* actor) {
        if (actor->IsStatic()) {
          names += (names.empty() ? "" : ", ") + std::string{actor->GetName()};
        }
      });
      return Refuse(
          error,
          "resetDepenetration: the scene has no actor '" + name + "' (static actors: " + names +
              ")");
    }
  }
  for (Depenetration::Body const& body : depen.bodies) {
    for (ActorHandle const counterpart : depen.counterparts) {
      if (Among(body.own, counterpart)) {
        return Refuse(
            error,
            "resetDepenetration: counterpart '" +
                std::string{scene->GetActor(counterpart)->GetName()} + "' is part of body '" +
                body.name + "', which would be pushed against itself");
      }
    }
  }
  // A counterpart that collides without a mesh must be a base-scene collision plane whose shape
  // is read: the projection's push-through direction and the exact test use that plane.
  for (ActorHandle const counterpart : depen.counterparts) {
    Actor const* const actor = scene->GetActor(counterpart);
    if (actor->GetSurfaceMesh().coordinates.size() < 3 &&
        actor->GetColliderType() != ColliderType::None && !PlaneInFrame(*actor, TransformRT{})) {
      return Refuse(
          error,
          "resetDepenetration: counterpart '" + std::string{actor->GetName()} +
              "' collides without a mesh and is not a base-scene collision plane whose shape "
              "could be read");
    }
  }
  if (*rule.bodyExact == "box") {
    for (Depenetration::Body const& body : depen.bodies) {
      if (body.name == "robot" || body.moved->GetType() != ActorType::Rigid) {
        return Refuse(
            error,
            "resetDepenetration: bodyExact box needs rigid task-object bodies; '" + body.name +
                "' is not one");
      }
      Bounds const box = ObjectBounds(*body.moved, {});
      Span<real const> const v = body.moved->GetSurfaceMesh().coordinates;
      double const extent =
          std::max({box.hi[0] - box.lo[0], box.hi[1] - box.lo[1], box.hi[2] - box.lo[2]});
      double const tolerance = 1e-3 * extent;
      // An extruded shape (a cylinder, a prism) also has every vertex on its bounding box's
      // faces; a box fills its bounding box, so its closed surface encloses the box's volume.
      double const boxVolume =
          (box.hi[0] - box.lo[0]) * (box.hi[1] - box.lo[1]) * (box.hi[2] - box.lo[2]);
      double const volume = std::abs(
          depen_geometry::MeshVolume(
              AuditMesh(*body.moved, Invert(body.moved->GetRootTransform()))));
      if (!(std::abs(volume - boxVolume) <= 1e-3 * boxVolume)) {
        return Refuse(
            error,
            "resetDepenetration: bodyExact box: body '" + body.name +
                "' is not a box (its surface does not enclose its bounding box's volume)");
      }
      for (std::size_t n = 0; n + 2 < v.size(); n += 3) {
        double nearest = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < 3; ++k) {
          nearest =
              std::min({nearest, std::abs(v[n + k] - box.lo[k]), std::abs(box.hi[k] - v[n + k])});
        }
        if (nearest > tolerance) {
          return Refuse(
              error,
              "resetDepenetration: bodyExact box: body '" + body.name +
                  "' is not a box (a surface vertex lies inside its bounding box)");
        }
      }
    }
  }
  // Which actors have sample points: a ContactPoints query registers only on those.
  std::vector<ActorHandle> all = depen.counterparts;
  all.insert(all.end(), depen.selfLinks.begin(), depen.selfLinks.end());
  for (Depenetration::Body const& body : depen.bodies) {
    all.insert(all.end(), body.own.begin(), body.own.end());
  }
  for (ActorHandle const handle : all) {
    if (Among(depen.sampled, handle)) {
      continue;
    }
    Actor* const actor = scene->GetActor(handle);
    Error noSamples;
    QueryHandle const query = actor->RegisterQuery(QueryType::ContactPoints, noSamples);
    if (noSamples.IsOK()) {
      actor->CancelQuery(query);
      depen.sampled.push_back(handle);
    }
  }
  auto const sampled = [this](ActorHandle h) { return Among(depen.sampled, h); };
  for (Depenetration::Body const& body : depen.bodies) {
    bool const bodySampled = std::any_of(body.own.begin(), body.own.end(), sampled);
    for (ActorHandle const counterpart : depen.counterparts) {
      if (!bodySampled && !sampled(counterpart)) {
        return Refuse(
            error,
            "resetDepenetration: neither body '" + body.name + "' nor '" +
                std::string{scene->GetActor(counterpart)->GetName()} +
                "' has sample points, so their contact is never seen");
      }
    }
  }
  // A listed body pair is read from both bodies' samples.
  for (auto const& [a, b] : depen.bodyPairs) {
    for (int const i : {a, b}) {
      Depenetration::Body const& body = depen.bodies[static_cast<std::size_t>(i)];
      if (!std::any_of(body.own.begin(), body.own.end(), sampled)) {
        return Refuse(
            error,
            "resetDepenetration: bodyPairs: body '" + body.name +
                "' has no sample points; a pair is read from both bodies' samples");
      }
    }
    MOCHI_LOG_WARNING(
        "TaskEnv: resetDepenetration: body pair %s|%s (each takes half of the push)",
        depen.bodies[static_cast<std::size_t>(a)].name.c_str(),
        depen.bodies[static_cast<std::size_t>(b)].name.c_str());
  }
  // A counterpart without sample points is seen only through its distance field from the body's
  // samples; a hollow (non-watertight) shell hides a corner in its cavity as d > 0, so such a
  // counterpart must be a closed solid. Every counterpart's status is logged.
  for (ActorHandle const counterpart : depen.counterparts) {
    Actor const* const actor = scene->GetActor(counterpart);
    MeshDataView const mesh = actor->GetSurfaceMesh();
    if (mesh.coordinates.size() < 3) {
      continue; // analytic (a plane)
    }
    std::map<std::pair<int, int>, int> edges;
    int const per = mesh.nodesPerElement;
    for (std::size_t e = 0; per >= 3 && e + per <= mesh.connectivity.size(); e += per) {
      for (int k = 0; k < per; ++k) {
        int const a = mesh.connectivity[e + k];
        int const b = mesh.connectivity[e + (k + 1) % per];
        ++edges[{std::min(a, b), std::max(a, b)}];
      }
    }
    bool const watertight = per >= 3 && !edges.empty() &&
        std::all_of(edges.begin(), edges.end(), [](auto const& kv) { return kv.second == 2; });
    std::string const name{actor->GetName()};
    MOCHI_LOG_WARNING(
        "TaskEnv: resetDepenetration: counterpart %s: %s, %s",
        name.c_str(),
        watertight ? "watertight" : "NOT watertight",
        sampled(counterpart) ? "sampled" : "unsampled");
    if (!watertight && !sampled(counterpart)) {
      return Refuse(
          error,
          "resetDepenetration: counterpart '" + name +
              "' has no sample points and its collision mesh is not a closed solid, so a body "
              "corner inside it would read as clear");
    }
  }
  std::string unsampledSelf;
  for (ActorHandle const link : depen.selfLinks) {
    if (!sampled(link)) {
      unsampledSelf +=
          (unsampledSelf.empty() ? "" : ", ") + std::string{scene->GetActor(link)->GetName()};
    }
  }
  if (!unsampledSelf.empty()) {
    // Their pairs with each other are never seen (nor does Mochi find contact there); their pairs
    // with sampled links are seen from the sampled side.
    MOCHI_LOG_WARNING(
        "TaskEnv: resetDepenetration: selfLinks without sample points (their pairs with each other "
        "are not checked): %s",
        unsampledSelf.c_str());
  }
  // The hand-joint draw: the reset DR entries, and the reset randomize_field
  // events, whose resolved field is joint.position (through the key alias table or an explicit
  // field) and whose target, role targets written out, selects only the end effector's joints of
  // the robot's bot.
  {
    Error jointsStatus;
    ArticulatedShapeInfo const shape = robot->GetArticulatedShapeInfo(jointsStatus);
    if (!jointsStatus.IsOK()) {
      return Refuse(
          error,
          std::string{"resetDepenetration: the robot's joints cannot be read: "} +
              jointsStatus.GetDescription());
    }
    std::string const prefix = "bot/" + robotChoice.bot + "/joints/";
    auto const handJoints = [&](std::string const& target) {
      if (!target.starts_with(prefix)) {
        return false;
      }
      std::string const selector = target.substr(prefix.size());
      int matched = 0;
      for (DynamicString const& joint : shape.jointNames) {
        std::string const name{joint.c_str()};
        if (!dr::GlobMatch(selector, name)) {
          continue;
        }
        if (!effectorJointNames.empty() &&
            std::find(effectorJointNames.begin(), effectorJointNames.end(), name) ==
                effectorJointNames.end()) {
          return false; // selects a joint outside the end effector
        }
        ++matched;
      }
      return matched > 0;
    };
    auto const consider = [&](dr::Entry const& entry, std::string target) {
      std::string problem;
      if (!WriteRoleTarget(target, units, problem)) {
        return;
      }
      // The entry's field: its own, or its key's alias (dr::BuiltinKeys, as the randomizer
      // resolves it).
      std::string field{entry.field.c_str()};
      if (field.empty()) {
        for (dr::KeyAlias const& alias : LabDrKeys()) {
          if (dr::GlobMatch(alias.keyPattern, entry.key.c_str())) {
            field = std::string{alias.field};
            break;
          }
        }
      }
      if (entry.temporal == dr::Temporal::Reset && field == "joint.position" &&
          handJoints(target)) {
        depen.handKeys.insert(std::string{entry.key.c_str()});
      }
    };
    Error parseStatus;
    mochi::DynamicArray<dr::Entry> const entries =
        dr::ParseEntries(config.dr.empty() ? "[]" : config.dr, parseStatus);
    if (parseStatus.IsOK()) {
      for (dr::Entry const& entry : entries) {
        consider(entry, std::string{entry.target.c_str()});
      }
    }
    for (EventSpec const& event : config.events) {
      if (event.kind != kRandomizeField || !event.enabled) {
        continue; // a disabled event draws nothing
      }
      std::string problem;
      dr::Entry const entry = RandomizeFieldEntry(event, problem);
      if (problem.empty()) {
        consider(entry, std::string{entry.target.c_str()});
      }
    }
  }
  std::string keys;
  for (std::string const& key : depen.handKeys) {
    keys += (keys.empty() ? "" : ", ") + key;
  }
  MOCHI_LOG_WARNING(
      "TaskEnv: resetDepenetration: hand-joint draw keys: %s",
      keys.empty() ? "(none)" : keys.c_str());
  if (*rule.selfExact == "mesh") {
    if (depen.selfLinks.empty()) {
      return Refuse(error, "resetDepenetration: selfExact mesh needs selfLinks");
    }
    for (std::size_t i = 0; i < depen.selfLinks.size(); ++i) {
      for (std::size_t j = i + 1; j < depen.selfLinks.size(); ++j) {
        Error filterError;
        bool const enabled =
            scene->IsContactEnabled(depen.selfLinks[i], depen.selfLinks[j], filterError) ||
            scene->IsContactEnabled(depen.selfLinks[j], depen.selfLinks[i], filterError);
        if (!filterError.IsOK()) {
          return Refuse(error, "resetDepenetration: selfExact mesh: " + filterError.ToString());
        }
        if (enabled &&
            scene->GetActor(depen.selfLinks[i])->GetSurfaceMesh().coordinates.size() >= 3 &&
            scene->GetActor(depen.selfLinks[j])->GetSurfaceMesh().coordinates.size() >= 3) {
          depen.selfMeshPairs.emplace_back(static_cast<int>(i), static_cast<int>(j));
        }
      }
    }
    MOCHI_LOG_WARNING(
        "TaskEnv: resetDepenetration: selfExact mesh tests %zu selfLinks pairs",
        depen.selfMeshPairs.size());
  }
  if (!depen.selfLinks.empty() && depen.handKeys.empty()) {
    return Refuse(
        error,
        "resetDepenetration: selfLinks is set, but no reset DR entry writes the end effector's joint "
        "positions, so a self overlap could never be redrawn");
  }
  depen.on = true;
  return true;
}

} // namespace superdex::lab
