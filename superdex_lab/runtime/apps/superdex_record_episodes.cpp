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

// Records a lab's episodes as superdex_recorder episodes (.rrd), one file per episode, to view or
// to start learning episodes from, driven by a policy file. The policy is a
// .superdex_policy file (an MLP acting deterministically, whose features must be the env's, as
// CheckPolicy checks) or a scripted policy file. Each frame records the scene (PhysicsRecorder)
// and each robot's controllers (RoboticsRecorder) at the end of a control step, from the reset at
// the episode's first step (later than 0 in a lab with randomInitialStep). The physics steps
// between two frames record the bodies' transforms (PhysicsRecorder::RecordTransforms): a row's
// frame is its decision's, at the physics step's simulation time. Each episode also records
// the lab's goal as an overlay, which a replay draws beside the bodies' render models: a ghost of
// the goal's object at lab/goals/<goal>, placed so that the object's pose is on the goal
// (the lab's default goal, DefaultGoalPoses; none for a lab without one). A second overlay per
// robot, at lab/commanded/<bot>, is its end effector where its controllers are told to hold it
// (TaskEnv::CommandedEndEffectors), and a third, at lab/plan/<bot>, where the plan that its policy
// corrects has it (TaskEnv::PlannedEndEffectors); --ghosts off leaves both out. --series also
// records each observation, record and action feature as a scalar series,
// data/env/{observation,record,action}/<name>; each component output, data/env/output/<name>, a
// pose output also as a point with its x axis at world/env/<name>; and the episode and its step,
// data/env/episode. Each episode's properties name the lab, its variant and its globals, the bot
// scene and task files with their content hashes (scene.archive.* and scene.task.*, as Unreal
// records them), the
// source and the episode, each slot's bot (scene.slot.<slot>, empty for a slot the lab leaves
// unchosen), the episode's DR values (lab.dr_values, see TaskEnv::DrValues) and the scene's gravity
// after its reset (scene.gravity, see StepContext::RestoredGravity). Static values hold
// the fields the env's build changed in each bot and task object prefab (gravity off, startup DR;
// superdex.scene.bot_edits and spawn_edits, JSON objects by name). superdex_recorder's
// rebuild_scene checks the hashes and reads the slots and the edits, and LabConfig::drValues takes
// the DR values to replay the episode. Episodes are kept only when they succeed (EpisodeSucceeded:
// the lab's successMetric, else the Success outcome), or all of them with --all. Open a file with
// `rerun FILE.rrd`, or on a remote machine with `rerun --serve-web FILE.rrd` and the forwarded port
// 9090.
//
//   superdex_record_episodes --lab LAB.superdex_lab --out DIR --policy POLICY [--variant train]
//       [--globals eval|default] [--episodes N] [--first E] [--threads T] [--all] [--series]
//       [--revision REV] [--viz] [--ghosts on|off]
//       [--seconds S] [--scene auto|none]
//
//   superdex_record_episodes --list-kinds
//     Prints the registered kind names as JSON, without loading a lab.
//
// --globals: the globals start at the lab's eval values (the default), or at their defaults, where
// training starts (see ApplyGlobals); the tool prints its variant and globals, and lab.globals and
// run.json record them.
//
// --viz also records the env-viz layers (VizLayers): the actuator command arm, the plan target
// (arm or end effector) and the goal end effector, as robot shadows. It adds the records they read
// to the lab (AddVizRecords; resolved.superdex_lab lists them), which do not change the episodes.
// --seconds S sets the episodes' length (maxSteps).
//
// --scene auto (the default) writes, beside each episode of a lab staged in the replay scene table
// (superdex_web/replay/README.md, "Scenes"; the table is in the SuperDex folder above the lab), the
// lab's render-only room as replays draw it: its models and props as static Asset3D entities under
// render_scene/<name>/ in the recorded world, so that a Rerun viewer shows the room. The physics,
// robotics and world/ streams do not change. --scene none writes no room.
//
// DIR also gets the config the episodes ran, resolved.superdex_lab, and its run file, run.json
// (see WriteRunConfig), REV the revision the caller gives.

#include <superdex_lab/clip_recording.h>
#include <superdex_lab/collector.h>
#include <superdex_lab/component.h>
#include <superdex_lab/eval_runner.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/policy_check.h>
#include <superdex_lab/run_config.h>
#include <superdex_lab/scripted_policy.h>
#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_recorder/link_kinematics.h>
#include <superdex_recorder/physics_recorder.h>
#include <superdex_recorder/recorder.h>
#include <superdex_recorder/render_models.h>
#include <superdex_recorder/robot_shadow.h>
#include <superdex_recorder/robotics_recorder.h>
#include <superdex_recorder/series.h>

#include <superdex_robotics/controllers/controller_base.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>
#include <picojson/picojson.h>
#include <simple_reflection/simple_reflection.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <locale>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using namespace superdex::lab;
namespace rec = superdex::recorder;
using mochi::operator""_r;

namespace {

constexpr char const* kTaskResult = "superdex.archetypes.TaskResult";
constexpr char const* kOutcome = "superdex.task.outcome";
constexpr char const* kSteps = "superdex.task.steps";
constexpr char const* kResultEntity = "episode/result";
// Rerun plots a scalar series of this archetype field on its own.
constexpr char const* kScalars = "rerun.archetypes.Scalars";
constexpr char const* kScalarsField = "Scalars:scalars";
// An episode property per slot, naming its bot, as Unreal records its ControlledBots; empty for a
// slot the lab leaves unchosen. The recorder's rebuild_scene builds none of the bots a recorded
// slot offers but did not choose.
constexpr std::string_view kSlotProperty = "scene.slot.";
constexpr char const* kVariantProperty = "lab.variant";
constexpr char const* kGlobalsProperty = "lab.globals";
// The bot scene and task files, as Unreal's recorder names them: <prefix>.filename,
// <prefix>.hash (XXH3 64-bit of the file's bytes, 16 hex digits) and <prefix>.hash_algorithm. The
// recorder's rebuild_scene refuses files with another hash.
constexpr char const* kSceneFileProperty = "scene.archive";
constexpr char const* kTaskFileProperty = "scene.task";
constexpr char const* kHashAlgorithm = "xxh3_64";
constexpr char const* kSceneEdits = "superdex.archetypes.SceneEdits";
constexpr char const* kBotEdits = "superdex.scene.bot_edits";
constexpr char const* kSpawnEdits = "superdex.scene.spawn_edits";
constexpr char const* kSceneEditsEntity = "scene/edits";
constexpr char const* kObservationSeries = "data/env/observation/";
constexpr char const* kRecordSeries = "data/env/record/";
constexpr char const* kActionSeries = "data/env/action/";
constexpr char const* kOutputSeries = "data/env/output/";
constexpr char const* kEpisodeSeries = "data/env/episode";
constexpr char const* kPoseEntities = "world/env/";
// Overlay links: rec::WriteOverlay's superdex.render.body names the body, and a link of it written
// with this component is drawn at its own pose in the overlay.
constexpr char const* kOverlayArchetype = "superdex.archetypes.RenderOverlay";
constexpr char const* kOverlayLink = "superdex.render.overlay_link";

static_assert(std::is_same_v<mochi::real, float>, "features are written as Mochi reals");

/* The kinds lab and policy files may name: the standard kinds and, in internal builds, the
   scripted policies and the recipes'. */
LabKinds const& Kinds() {
  static LabKinds const kinds = [] {
    LabKinds made;
    RegisterStandardKinds(made);
    return made;
  }();
  return kinds;
}

/* The env of `config` for episode `startupEpisode`; null with `error` set when it cannot be built.
 */
std::unique_ptr<TaskEnv> CreateEnv(
    mochi::Context* context,
    LabConfig const& config,
    int64_t startupEpisode,
    std::string& error) {
  mochi::Error status;
  std::unique_ptr<TaskEnv> env = TaskEnv::Create(context, config, Kinds(), startupEpisode, status);
  if (!env) {
    error = status.GetDescription();
  }
  return env;
}

struct Options {
  std::string lab;
  std::string variant = kTrainVariant;
  std::string globals = kGlobalsEval;
  std::string out;
  int64_t episodes = 100;
  int64_t firstEpisode = 0;
  int threads = 8;
  /// Keep every episode, not only the successful ones.
  bool all = false;
  /// Also record the env's features, component outputs and step as series.
  bool series = false;
  /// Also record the env-viz layers (see VizLayers).
  bool viz = false;
  /// Also record where the controllers are told to hold the end effectors, and where their plan has
  /// them (see EndEffectorGhosts).
  bool ghosts = true;
  /// The episodes' length (s) instead of the lab's; 0 keeps it.
  double seconds = 0.0;
  /// The policy file that drives (see LoadPolicyFile).
  std::string policy;
  /// The revision the program was built from, as the caller gives it; empty for none.
  std::string revision;
  /// The render-only room written beside the episode (see PlanRoom): "auto" or "none".
  std::string scene = "auto";
};

bool ParseOptions(int argc, char** argv, Options& o) {
  for (int i = 1; i < argc; ++i) {
    std::string const arg = argv[i];
    if (arg == "--all") {
      o.all = true;
      continue;
    }
    if (arg == "--series") {
      o.series = true;
      continue;
    }
    if (arg == "--viz") {
      o.viz = true;
      continue;
    }
    if (i + 1 >= argc) {
      return false;
    }
    std::string const value = argv[++i];
    char const* const end = value.data() + value.size();
    auto const whole = [&](auto& out) {
      auto const [at, error] = std::from_chars(value.data(), end, out);
      return error == std::errc{} && at == end;
    };
    bool parsed = true;
    if (arg == "--lab") {
      o.lab = value;
    } else if (arg == "--variant") {
      o.variant = value;
    } else if (arg == "--globals") {
      o.globals = value;
      parsed = o.globals == kGlobalsEval || o.globals == kGlobalsDefault;
    } else if (arg == "--out") {
      o.out = value;
    } else if (arg == "--episodes") {
      parsed = whole(o.episodes);
    } else if (arg == "--first") {
      parsed = whole(o.firstEpisode) && o.firstEpisode >= 0;
    } else if (arg == "--threads") {
      parsed = whole(o.threads);
    } else if (arg == "--policy") {
      o.policy = value;
    } else if (arg == "--revision") {
      o.revision = value;
    } else if (arg == "--ghosts") {
      o.ghosts = value == "on";
      parsed = o.ghosts || value == "off";
    } else if (arg == "--scene") {
      o.scene = value;
      parsed = o.scene == "auto" || o.scene == "none";
    } else if (arg == "--seconds") {
      // Read as std::from_chars reads it, in the classic locale (libc++ has the floating-point
      // from_chars from macOS 26 only). At most a million seconds, so that the episode's steps
      // fit an int.
      std::istringstream in{value};
      in.imbue(std::locale::classic());
      parsed = !value.empty() && value.front() != '+' &&
          value.find_first_of("xX") == std::string::npos &&
          !(in >> std::noskipws >> o.seconds).fail() && in.eof() && o.seconds > 0.0 &&
          o.seconds <= 1e6;
    } else {
      return false;
    }
    if (!parsed) {
      return false;
    }
  }
  return !o.lab.empty() && !o.out.empty() && !o.policy.empty() && o.episodes > 0 && o.threads > 0;
}

/* Episodes run, the successful ones, and those kept as files, across workers. */
struct Counts {
  std::atomic<int64_t> episodes{0};
  std::atomic<int64_t> successes{0};
  std::atomic<int64_t> timeLimits{0};
  std::atomic<int64_t> kept{0};
  std::atomic<int64_t> failed{0};
};

// The records VizLayers reads, named kVizRecordPrefix + their feature.
constexpr std::string_view kVizRecordPrefix = "viz/";
constexpr std::string_view kFilterPosition = ".filter.position";
constexpr std::string_view kTargetOffset = ".target_offset";
constexpr std::string_view kJointPositionAction = "joint_position";
constexpr std::string_view kTcp = "arm.tcp";
constexpr std::string_view kTcpTarget = ".tcp_target";
constexpr std::string_view kGoalSuffix = ".target";

/* Adds to `config` the records VizLayers draws from: the reference of each joint filter ("ruckig"
   and "joint_qp"; a diff_ik filter has none), `<controller>.filter.position`, and the joint targets
   less the joints of each controller a joint position action drives (`<controller>.joint_position*`
   action features), `<controller>.target_offset`. Records do not change the episodes. Sets `error`
   when an env of `config` cannot be built with them. */
void AddVizRecords(mochi::Context* context, LabConfig& config, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::string detail;
  std::unique_ptr<TaskEnv> const probe = CreateEnv(context, config, 0, detail);
  if (probe == nullptr) {
    MOCHI_LOG_ERROR("%s", detail.c_str());
    MOCHI_ERROR_SET(error, "Cannot build the lab's env.");
    return;
  }
  std::vector<std::string> features;
  for (ActionFilterSpec const& filter : config.actionFilters) {
    if (filter.kind == "ruckig" || filter.kind == "joint_qp") {
      features.push_back(filter.controller + std::string{kFilterPosition});
    }
  }
  for (std::string const& action : probe->Spec().action.names) {
    std::size_t const dot = action.find('.');
    if (dot != std::string::npos &&
        std::string_view{action}.substr(dot + 1).starts_with(kJointPositionAction)) {
      std::string feature = action.substr(0, dot) + std::string{kTargetOffset};
      if (std::ranges::find(features, feature) == features.end()) {
        features.push_back(std::move(feature));
      }
    }
  }
  for (std::string const& feature : features) {
    FeatureSpec record{feature};
    record.name = std::string{kVizRecordPrefix} + feature;
    config.record.push_back(std::move(record));
  }
  if (!features.empty() && CreateEnv(context, config, 0, detail) == nullptr) {
    MOCHI_LOG_ERROR("%s", detail.c_str());
    MOCHI_ERROR_SET(error, "The lab's env does not take the --viz records.");
  }
}

/* The env-viz layers (docs/env_viz/ENV_VIZ_SPEC.md), as robot shadows beside the measured robot:
   the actuator command, the arm at its filters' references, transparent blue ("command"); the plan
   target of joint actions, the arm at its joint targets, transparent orange ("plan_target"); and
   the end effector, from the child of the arm's last joint down, carried from the tracked TCP
   (arm.tcp) onto each goal pose (`<name>.target`), transparent green ("goal_<name>"), and onto a
   pose action's target (`<controller>.tcp_target`), transparent yellow
   ("plan_target_<controller>"). Joints a layer does not set stay at their measured values.
   Obstacles need no layer: the scene's bodies are recorded as they are. */
class VizLayers {
 public:
  VizLayers(rec::Episode& episode, TaskEnv& env, mochi::Error& error) : _env{env} {
    MOCHI_ERROR_RETURN(error);
    superdex::robotics::Bot& bot = env.Robot();
    _actor = bot.GetArticulatedActor();
    _scene = bot.GetScene();
    MOCHI_ERROR_IF(
        _actor == nullptr || _scene == nullptr, error, "The robot has no articulated actor.");
    MOCHI_ERROR_RETURN(error);
    _measured.resize(static_cast<std::size_t>(_actor->GetNumDofs()));
    _allDofs.resize(_measured.size());
    for (std::size_t i = 0; i < _allDofs.size(); ++i) {
      _allDofs[i] = static_cast<int>(i);
    }
    std::map<std::string, std::vector<int>, std::less<>> dofs;
    for (auto const handle : bot.GetControllerHandles()) {
      superdex::robotics::ControllerBase const* const controller = bot.GetController(handle, error);
      MOCHI_ERROR_RETURN(error);
      mochi::Span<int const> const controlled = controller->GetControlledDofs();
      dofs[std::string{controller->GetName()}].assign(controlled.begin(), controlled.end());
    }
    Features const& records = env.Spec().record;
    int offset = 0;
    for (std::size_t i = 0; i < records.names.size(); ++i) {
      std::string_view const name = records.names[i];
      int const width = records.widths[i];
      if (name.starts_with(kVizRecordPrefix)) {
        std::string_view const feature = name.substr(kVizRecordPrefix.size());
        bool const offsetFromMeasured = feature.ends_with(kTargetOffset);
        std::string_view const controller = feature.substr(
            0, feature.size() - (offsetFromMeasured ? kTargetOffset : kFilterPosition).size());
        auto const found = dofs.find(controller);
        MOCHI_ERROR_IF(
            found == dofs.end() || std::cmp_not_equal(found->second.size(), width),
            error,
            "No controller of the record's width for an env-viz record.");
        MOCHI_ERROR_RETURN(error);
        (offsetFromMeasured ? _targets : _references)
            .push_back(
                {.offset = offset, .dofs = found->second, .fromMeasured = offsetFromMeasured});
      }
      offset += width;
    }
    _row.resize(static_cast<std::size_t>(records.Dim()));
    if (!_references.empty()) {
      _command = std::make_unique<rec::RobotShadow>(
          episode, bot, rec::RobotShadowConfig{.id = "command", .colorRgba = kBlue}, error);
    }
    if (!_targets.empty()) {
      _planTarget = std::make_unique<rec::RobotShadow>(
          episode, bot, rec::RobotShadowConfig{.id = "plan_target", .colorRgba = kOrange}, error);
    }
    auto const shapeInfo = _actor->GetArticulatedShapeInfo(error);
    mochi::Span<mochi::ActorHandle const> const links = _actor->GetNestedLinkActors(error);
    MOCHI_ERROR_RETURN(error);
    std::size_t const numLinks = links.size();
    _links.assign(links.begin(), links.end());
    _parents.assign(shapeInfo.parents.begin(), shapeInfo.parents.begin() + numLinks);
    _kinematics.emplace(
        shapeInfo.parents.subspan(0, numLinks),
        shapeInfo.jointTypes.subspan(0, numLinks),
        shapeInfo.jointAxes.subspan(0, numLinks),
        shapeInfo.jointFromChildLink.subspan(0, numLinks),
        shapeInfo.parentLinkFromJoint.subspan(0, numLinks),
        error);
    std::optional<std::size_t> const root = EndEffectorRoot(dofs, shapeInfo.dofInfo, error);
    if (_planTarget && root) {
      // Each arm link and the end effector's root, along the plan.
      std::vector<int> const& arm = dofs.find("arm")->second;
      for (std::size_t i = 0; i < numLinks && i < shapeInfo.dofInfo.size(); ++i) {
        if (std::ranges::find(arm, shapeInfo.dofInfo[i].offset) != arm.end()) {
          _trailLinks.push_back(i);
        }
      }
      _trailLinks.push_back(*root);
      _planTrail =
          CreateTrail(episode, "plan_target_trail", _trailLinks.size(), Opaque(kOrange), error);
    }
    std::vector<std::string> const poses = env.PoseNames();
    if (!root || std::ranges::find(poses, kTcp) == poses.end()) {
      return;
    }
    _endEffectorRoot = *root;
    for (std::string const& pose : poses) {
      bool const goal = pose.ends_with(kGoalSuffix);
      bool const target = pose.ends_with(kTcpTarget);
      if (!goal && !target) {
        continue;
      }
      std::string const name =
          pose.substr(0, pose.size() - (goal ? kGoalSuffix : kTcpTarget).size());
      _endEffectors.push_back(
          {.pose = pose,
           .trail = goal
               ? nullptr
               : CreateTrail(episode, "plan_target_" + name + "_trail", 1, Opaque(kYellow), error),
           .shadow = std::make_unique<rec::RobotShadow>(
               episode,
               bot,
               rec::RobotShadowConfig{
                   .id = (goal ? "goal_" : "plan_target_") + name,
                   .subtreeRootLinkIndex = *root,
                   .colorRgba = goal ? kGreen : kYellow},
               error)});
    }
  }

  void Record(rec::SampleTime time, mochi::Error& error) {
    MOCHI_ERROR_RETURN(error);
    _actor->GetDofValues(_allDofs, _measured, error);
    _env.WriteRecord({_row.data(), _row.size()}, error);
    MOCHI_ERROR_RETURN(error);
    mochi::TransformRT const worldFromRoot = _actor->GetRootTransform();
    if (_command) {
      _command->Record(time, worldFromRoot, Joints(_references), error);
    }
    if (_planTarget) {
      mochi::Span<mochi::real const> const target = Joints(_targets);
      _planTarget->Record(time, worldFromRoot, target, error);
      if (_planTrail != nullptr) {
        _trailTo.assign(target.begin(), target.end());
        mochi::Span<mochi::real const> const from = Joints(_references);
        _trailFrom.assign(from.begin(), from.end());
        RecordJointTrail(time, worldFromRoot, error);
      }
    }
    if (_endEffectors.empty()) {
      return;
    }
    mochi::TransformRT const worldFromBase = _env.WorldFromBase();
    mochi::TransformRT const worldFromTcp = worldFromBase * _env.PoseFromBase(kTcp, error);
    mochi::TransformRT const tcpFromRoot = mochi::Invert(worldFromTcp) * LinkWorld(error);
    for (EndEffector const& endEffector : _endEffectors) {
      mochi::TransformRT const worldFromPose =
          worldFromBase * _env.PoseFromBase(endEffector.pose, error);
      endEffector.shadow->Record(time, worldFromPose * tcpFromRoot, _measured, error);
      if (endEffector.trail != nullptr) {
        mochi::Real3 const from = worldFromTcp.GetTranslation();
        mochi::Real3 const to = worldFromPose.GetTranslation();
        for (std::size_t i = 0; i < kTrailDots; ++i) {
          mochi::real const u = static_cast<mochi::real>(i) / (kTrailDots - 1);
          _dots[i] = from + u * (to - from);
        }
        endEffector.trail->Append(time, {_dots.data(), kTrailDots}, error);
      }
    }
  }

 private:
  static constexpr std::array<uint8_t, 4> kBlue{47, 111, 222, 80};
  static constexpr std::array<uint8_t, 4> kOrange{242, 140, 40, 80};
  static constexpr std::array<uint8_t, 4> kGreen{46, 173, 75, 90};
  static constexpr std::array<uint8_t, 4> kYellow{242, 183, 5, 90};
  static constexpr std::size_t kTrailDots = 64;
  static constexpr float kTrailRadius = 0.004f;

  // A record's values in the row, and the robot DOFs they set: the joints themselves, or offsets
  // from the measured joints.
  struct JointRecord {
    int offset = 0;
    std::vector<int> dofs;
    bool fromMeasured = false;
  };
  struct EndEffector {
    std::string pose;
    rec::Points3DSeries* trail = nullptr;
    std::unique_ptr<rec::RobotShadow> shadow;
  };

  /* The measured joints with each of `records` written over its DOFs. */
  mochi::Span<mochi::real const> Joints(std::vector<JointRecord> const& records) {
    _joints = _measured;
    for (JointRecord const& record : records) {
      for (std::size_t i = 0; i < record.dofs.size(); ++i) {
        mochi::real& joint = _joints[static_cast<std::size_t>(record.dofs[i])];
        joint = (record.fromMeasured ? joint : mochi::real{0}) +
            _row[static_cast<std::size_t>(record.offset) + i];
      }
    }
    return {_joints.data(), _joints.size()};
  }

  /* The link after the arm's last joint (the "arm" controller's highest DOF): the end effector's
     root; nullopt without an arm controller. */
  std::optional<std::size_t> EndEffectorRoot(
      std::map<std::string, std::vector<int>, std::less<>> const& dofs,
      mochi::Span<mochi::ArticulatedDofInfo const> dofInfo,
      mochi::Error& error) {
    MOCHI_ERROR_RETURN(error, std::nullopt);
    auto const arm = dofs.find("arm");
    if (arm == dofs.end() || arm->second.empty()) {
      return std::nullopt;
    }
    int const last = std::ranges::max(arm->second);
    std::optional<std::size_t> lastLink;
    for (std::size_t i = 0; i < dofInfo.size() && i < _links.size(); ++i) {
      if (dofInfo[i].offset == last) {
        lastLink = i;
      }
    }
    if (!lastLink) {
      return std::nullopt;
    }
    for (std::size_t i = 0; i < _parents.size(); ++i) {
      if (_parents[i] == static_cast<int>(*lastLink)) {
        return i;
      }
    }
    return lastLink;
  }

  /* Trail dots are drawn opaque: points are not shaded, so a translucent dot reads darker. */
  static constexpr std::array<uint8_t, 4> Opaque(std::array<uint8_t, 4> color) {
    return {color[0], color[1], color[2], 255};
  }

  /* A points entity beside the shadows for `count` trails of kTrailDots dots each, in `color`. */
  rec::Points3DSeries* CreateTrail(
      rec::Episode& episode,
      std::string const& id,
      std::size_t count,
      std::array<uint8_t, 4> const& color,
      mochi::Error& error) {
    std::string const path = rec::detail::ShadowEntityPath(_actor->GetName(), id, error);
    MOCHI_ERROR_RETURN(error, nullptr);
    rec::Points3DSeries* const series = episode.CreatePoints3DSeries(path, error);
    // Keypoint labels give the points one color and radius; the dots are not connected.
    std::vector<std::string> names(count * kTrailDots);
    for (std::size_t i = 0; i < names.size(); ++i) {
      names[i] = std::to_string(i);
    }
    episode.WriteKeypointSkeleton(path, id, names, {}, color, kTrailRadius, error);
    _dots.resize(std::max(_dots.size(), count * kTrailDots));
    return series;
  }

  /* Each trail link's origin at kTrailDots joint vectors evenly spaced from _trailFrom to
     _trailTo. */
  void RecordJointTrail(
      rec::SampleTime time,
      mochi::TransformRT const& worldFromRoot,
      mochi::Error& error) {
    std::vector<mochi::real>& q = _trailJoints;
    std::vector<mochi::TransformRT>& rootFromLinks = _rootFromLinks;
    q.resize(_trailFrom.size());
    rootFromLinks.resize(_parents.size());
    for (std::size_t dot = 0; dot < kTrailDots; ++dot) {
      mochi::real const u = static_cast<mochi::real>(dot) / (kTrailDots - 1);
      for (std::size_t j = 0; j < q.size(); ++j) {
        q[j] = _trailFrom[j] + u * (_trailTo[j] - _trailFrom[j]);
      }
      _kinematics->Compute(q, error);
      MOCHI_ERROR_RETURN(error);
      mochi::Span<mochi::TransformRT const> const parentFromLinks =
          _kinematics->GetParentFromLinks();
      // Mochi orders links parents first.
      for (std::size_t i = 0; i < _parents.size(); ++i) {
        rootFromLinks[i] = _parents[i] < 0
            ? parentFromLinks[i]
            : rootFromLinks[static_cast<std::size_t>(_parents[i])] * parentFromLinks[i];
      }
      for (std::size_t k = 0; k < _trailLinks.size(); ++k) {
        _dots[k * kTrailDots + dot] =
            (worldFromRoot * rootFromLinks[_trailLinks[k]]).GetTranslation();
      }
    }
    _planTrail->Append(time, {_dots.data(), _trailLinks.size() * kTrailDots}, error);
  }

  /* The end effector root link's pose in the world. */
  mochi::TransformRT LinkWorld(mochi::Error& error) const {
    mochi::Actor const* const link = _scene->GetActor(_links[_endEffectorRoot]);
    MOCHI_ERROR_IF(link == nullptr, error, "The end effector's root link is unavailable.");
    MOCHI_ERROR_RETURN(error, mochi::TransformRT::Identity());
    return link->GetRootTransform();
  }

  TaskEnv& _env;
  mochi::Actor* _actor = nullptr;
  mochi::Scene const* _scene = nullptr;
  std::vector<int> _allDofs;
  std::vector<mochi::real> _measured;
  std::vector<mochi::real> _joints;
  std::vector<float> _row;
  std::vector<JointRecord> _references;
  std::vector<JointRecord> _targets;
  std::unique_ptr<rec::RobotShadow> _command;
  std::unique_ptr<rec::RobotShadow> _planTarget;
  std::vector<mochi::ActorHandle> _links;
  std::vector<int> _parents;
  std::optional<rec::detail::LinkKinematics> _kinematics;
  std::vector<std::size_t> _trailLinks;
  rec::Points3DSeries* _planTrail = nullptr;
  std::vector<mochi::Real3> _dots;
  // Scratch for the joint trail, reused every sample.
  std::vector<mochi::real> _trailFrom;
  std::vector<mochi::real> _trailTo;
  std::vector<mochi::real> _trailJoints;
  std::vector<mochi::TransformRT> _rootFromLinks;
  std::size_t _endEffectorRoot = 0;
  std::vector<EndEffector> _endEffectors;
};

mochi::Quaternion StageFromWorld(mochi::Real3 const& gravity);

/* The lab's goal as an overlay (rec::WriteOverlay): a ghost of the goal's object, its first actor,
   at lab/goals/<goal>, placed so that the object's pose is on the goal. The goal and its object are
   the lab's default goal (DefaultGoalPoses); a lab without one records nothing. A goal on the
   object itself as the episode starts, such as an in-hand reorientation's target orientation, would
   hide the ghost inside the object: for that episode the ghost is drawn beside the object,
   kGhostSide object sizes to the right as replays' default shot sees it and kGhostUp sizes up, so
   that the target orientation shows next to the object.

   An articulated object's ghost also writes each link's pose in the ghost, at
   lab/goals/<goal>/links/... (superdex.render.overlay_link; replays draw the overlay's copy of the
   link there, and the link's model beside it draws it in a viewer of the recording itself). For a
   speed cube (a goal command on the object with cube_skill_goal's `goal` output) the
   ghost shows the goal's puzzle state, not the cube's: during a turn goal, the layer the goal turns
   is turned by the turn still to go (the command's `goal` output) about the goal's axis, so the
   ghost shows the cube as the goal wants it. The command's `goal` output is written beside it
   (lab/goals/<goal>/command) for checks. */
class GoalGhost {
 public:
  // A ghost closer than this many object sizes to its object at the start is moved ...
  static constexpr mochi::real kGhostOverlap = 1;
  // ... this many object sizes to the right (superdex_replay_export's default shot looks from
  // azimuth -45 degrees in the Z-up stage, so its right is the stage's (1, 1, 0) / sqrt 2) ...
  static constexpr mochi::real kGhostSide = 2;
  // ... and this many up, against gravity, clear of the fingers.
  static constexpr mochi::real kGhostUp = 0.5_r;

  GoalGhost(
      rec::Episode& episode,
      TaskEnv& env,
      std::vector<CommandSpec> const& commands,
      std::vector<rec::RecordedBody> const& bodies,
      mochi::Error& error)
      : _env{env} {
    MOCHI_ERROR_RETURN(error);
    std::vector<std::string> const known = env.PoseNames();
    std::tie(_goal, _object) = DefaultGoalPoses(commands, [&known](std::string const& name) {
      return std::binary_search(known.begin(), known.end(), name);
    });
    auto const actors = env.TaskObjectActors();
    auto const actor = std::find_if(actors.begin(), actors.end(), [this](auto const& entry) {
      return entry.second == _object;
    });
    auto const body = std::find_if(bodies.begin(), bodies.end(), [&](rec::RecordedBody const& b) {
      return actor != actors.end() && b.actor == actor->first && !b.link.IsValid();
    });
    if (_goal.empty() || body == bodies.end()) {
      return;
    }
    _actor = actor->first;
    for (rec::RecordedBody const& b : bodies) {
      if (b.actor == _actor && b.link.IsValid()) {
        _links.push_back(b.link);
      }
    }
    std::string const path = "lab/goals/" + _goal;
    _series = episode.CreateTransformSeries(path, error);
    rec::WriteOverlay(episode, path, body->entityPath, error);
    WriteModel(episode, path + "/model", error);
    // Each link's pose in the ghost, under the link it is recorded under (its parent's path).
    for (rec::RecordedBody const& b : bodies) {
      if (b.actor == _actor && b.link.IsValid() && b.entityPath.starts_with(body->entityPath)) {
        GhostLink link;
        link.link = b.link;
        link.path = path + b.entityPath.substr(body->entityPath.size());
        _ghostLinks.push_back(std::move(link));
      }
    }
    // Parents before their children (a parent's path is a prefix of its children's).
    std::stable_sort(_ghostLinks.begin(), _ghostLinks.end(), [](auto const& a, auto const& b) {
      return a.path.size() < b.path.size();
    });
    for (GhostLink& link : _ghostLinks) {
      for (size_t j = 0; j < _ghostLinks.size(); ++j) {
        std::string const& other = _ghostLinks[j].path;
        if (link.path.starts_with(other + "/") &&
            (link.parent < 0 ||
             other.size() > _ghostLinks[static_cast<size_t>(link.parent)].path.size())) {
          link.parent = static_cast<int>(j);
        }
      }
      link.series = episode.CreateTransformSeries(link.path, error);
      episode.WriteConstantText(link.path, {kOverlayArchetype, kOverlayLink}, "goal", error);
      WriteLinkModel(episode, link, error);
    }
    FindCubeGoal(episode, commands, path, error);
  }

  void Record(rec::SampleTime time, mochi::Error& error) {
    if (_series == nullptr) {
      return;
    }
    mochi::Actor const* const actor = _env.PhysicsScene().GetActor(_actor);
    MOCHI_ERROR_IF(actor == nullptr, error, "The goal's object was destroyed.");
    MOCHI_ERROR_RETURN(error);
    mochi::TransformRT const worldFromBase = _env.WorldFromBase();
    mochi::TransformRT const worldFromGhost = worldFromBase * _env.PoseFromBase(_goal, error) *
        mochi::Invert(worldFromBase * _env.PoseFromBase(_object, error)) *
        actor->GetRootTransform();
    MOCHI_ERROR_RETURN(error);
    if (!_lift.has_value()) {
      _lift = Lift(*actor, worldFromGhost);
    }
    mochi::TransformRT const ghost(
        worldFromGhost.GetRotation(), worldFromGhost.GetTranslation() + *_lift);
    _series->Append(time, ghost, error);
    RecordLinks(time, *actor, ghost, error);
  }

 private:
  TaskEnv& _env;
  std::string _goal;
  std::string _object;
  struct GhostLink {
    mochi::ActorHandle link{};
    std::string path;
    int parent = -1; // index in _ghostLinks, -1: the ghost itself
    rec::TransformSeries* series = nullptr;
    std::optional<mochi::Real3> centre; // its render model's centre in the link's frame
  };

  // A speed cube's goal command: its `goal` output (cube_skill_goal's layout: skill one-hot, the
  // turn axis in the base frame, sin and cos of the goal angle and of the turn still to go, ...).
  struct CubeGoal {
    int goal = -1; // the output's slot
    int layer = -1; // and that of `turn_layer`, the side of the turn's axis that turns
    rec::ScalarSeries* command = nullptr;
  };

  mochi::ActorHandle _actor{};
  rec::TransformSeries* _series = nullptr;
  std::optional<mochi::Real3> _lift; // set at the episode's first record
  std::vector<mochi::ActorHandle> _links; // an articulated object's links
  std::vector<GhostLink> _ghostLinks;
  std::optional<CubeGoal> _cube;
  // Scratch, per link: its pose in the object's frame, then in the world as the ghost draws it.
  std::vector<mochi::TransformRT> _inObject;
  std::vector<mochi::TransformRT> _ghostWorld;
  std::vector<mochi::real> _commandValues;
  std::vector<bool> _turns; // per link, whether the shown turn turns it
  std::vector<mochi::real> _along; // per link, its piece's distance from the centre, turning side +

  void FindCubeGoal(
      rec::Episode& episode,
      std::vector<CommandSpec> const& commands,
      std::string const& path,
      mochi::Error& error) {
    Outputs const& outputs = _env.ComponentOutputs();
    for (CommandSpec const& command : commands) {
      // A speed cube's goal says which of its layers turns.
      CubeGoal cube{
          .goal = outputs.Find(command.name + ".goal"),
          .layer = outputs.Find(command.name + ".turn_layer")};
      picojson::value value;
      std::string parseError;
      picojson::parse(value, command.params.begin(), command.params.end(), &parseError);
      if (!command.enabled || _ghostLinks.empty() || cube.goal < 0 || cube.layer < 0 ||
          !parseError.empty() || !value.is<picojson::object>()) {
        continue;
      }
      picojson::object const& params = value.get<picojson::object>();
      auto const object = params.find("object");
      if (object == params.end() || object->second.to_str() != _object) {
        continue;
      }
      cube.command =
          episode.CreateScalarSeries(path + "/command", {{kScalars, kScalarsField}}, error);
      _cube = cube;
      return;
    }
  }

  // The turn the ghost shows on top of the cube's state: the links on one side of the cube's
  // core, along the goal's axis, turned by the turn still to go; none outside a turn goal. In the
  // frame of the cube's root link, its core (see RecordLinks for which links are on a side).
  struct Turn {
    mochi::Real3 axis{0_r, 0_r, 1_r};
    mochi::real angle = 0_r;
    mochi::real side = 0_r; // +1 or -1: the side that turns
  };

  std::optional<Turn> CubeTurn(mochi::TransformRT const& worldFromCube) const {
    if (!_cube.has_value()) {
      return std::nullopt;
    }
    mochi::Span<float const> const g = _env.ComponentOutputs().Read(_cube->goal);
    if (g[0] < 0.5f) {
      return std::nullopt;
    }
    auto const rotation = [](mochi::TransformRT const& t) {
      return mochi::TransformRT(t.GetRotation(), mochi::Real3{0_r, 0_r, 0_r});
    };
    mochi::TransformRT const cubeFromBase =
        rotation(mochi::Invert(worldFromCube)) * rotation(_env.WorldFromBase());
    Turn turn;
    turn.axis = mochi::Normalize(cubeFromBase.TransformPoint(mochi::Real3{g[3], g[4], g[5]}));
    mochi::real const remaining = std::atan2(g[8], g[9]);
    // The side at -1 turns by the goal's angle, or the one at +1 by minus it.
    turn.side = _env.ComponentOutputs().Read(_cube->layer)[0] < 0.0f ? -1_r : 1_r;
    turn.angle = turn.side < 0_r ? remaining : -remaining;
    return turn;
  }

  // Each link's pose in the ghost: as in the object, but the layer a speed cube's turn goal turns
  // turned by the turn still to go, written relative to its parent's ghost pose.
  void RecordLinks(
      rec::SampleTime time,
      mochi::Actor const& actor,
      mochi::TransformRT const& ghost,
      mochi::Error& error) {
    if (_ghostLinks.empty()) {
      return;
    }
    mochi::TransformRT const worldFromObject = actor.GetRootTransform();
    mochi::TransformRT const objectFromWorld = mochi::Invert(worldFromObject);
    // The cube's frame: its root link (a puzzle cube's core, which its pieces turn about).
    mochi::Actor const* const core = _env.PhysicsScene().GetActor(_ghostLinks.front().link);
    MOCHI_ERROR_IF(core == nullptr, error, "A link of the goal's object was destroyed.");
    MOCHI_ERROR_RETURN(error);
    mochi::TransformRT const worldFromCube = core->GetRootTransform();
    mochi::TransformRT const cubeFromWorld = mochi::Invert(worldFromCube);
    std::optional<Turn> const turn = CubeTurn(worldFromCube);
    if (_cube.has_value() && _cube->command != nullptr) {
      mochi::Span<float const> const g = _env.ComponentOutputs().Read(_cube->goal);
      _commandValues.assign(g.begin(), g.end());
      std::array<mochi::Span<mochi::real const>, 1> const fields{
          mochi::Span<mochi::real const>{_commandValues.data(), _commandValues.size()}};
      _cube->command->Append(time, {fields.data(), fields.size()}, error);
    }
    mochi::TransformRT turned = mochi::TransformRT::Identity();
    if (turn.has_value()) {
      mochi::real const half = 0.5_r * turn->angle;
      mochi::Real3 const v = std::sin(half) * turn->axis;
      // The turn about the core, in the object's frame.
      turned =
          objectFromWorld * worldFromCube *
          mochi::TransformRT(
              mochi::Quaternion{v[0], v[1], v[2], std::cos(half)}, mochi::Real3{0_r, 0_r, 0_r}) *
          cubeFromWorld * worldFromObject;
    }
    _inObject.resize(_ghostLinks.size());
    _ghostWorld.resize(_ghostLinks.size());
    _turns.resize(_ghostLinks.size());
    _along.resize(_ghostLinks.size());
    mochi::real farthest = 0_r;
    for (size_t i = 0; i < _ghostLinks.size(); ++i) {
      mochi::Actor const* const link = _env.PhysicsScene().GetActor(_ghostLinks[i].link);
      MOCHI_ERROR_IF(link == nullptr, error, "A link of the goal's object was destroyed.");
      MOCHI_ERROR_RETURN(error);
      _inObject[i] = objectFromWorld * link->GetRootTransform();
      _along[i] = 0_r;
      if (turn.has_value() && _ghostLinks[i].centre.has_value()) {
        // Where the piece is, in the cube's frame: its render model's centre (a puzzle cube's
        // pieces all turn about the core, where their frames are). Only recorded poses are read:
        // drawing the goal never touches the simulation.
        mochi::Real3 const centre = link->GetRootTransform().TransformPoint(*_ghostLinks[i].centre);
        _along[i] = turn->side * mochi::Dot(cubeFromWorld.TransformPoint(centre), turn->axis);
        farthest = std::max(farthest, std::abs(_along[i]));
      }
    }
    // A link is on a side when its piece is at least half as far from the centre as the farthest
    // piece: a 2x2's halves, a 3x3's outer layers (its middle layer stays with the core). A link at
    // the centre, or one without a model, turns with its parent.
    mochi::real const reach = 0.5_r * farthest;
    for (size_t i = 0; i < _ghostLinks.size(); ++i) {
      int const parent = _ghostLinks[i].parent;
      _turns[i] = turn.has_value() &&
          (std::abs(_along[i]) > reach && reach > 0_r
               ? _along[i] > 0_r
               : parent >= 0 && _turns[static_cast<size_t>(parent)]);
      if (_turns[i]) {
        _inObject[i] = turned * _inObject[i];
      }
      _ghostWorld[i] = ghost * _inObject[i];
    }
    for (size_t i = 0; i < _ghostLinks.size(); ++i) {
      int const parent = _ghostLinks[i].parent;
      mochi::TransformRT const& parentWorld =
          parent < 0 ? ghost : _ghostWorld[static_cast<size_t>(parent)];
      _ghostLinks[i].series->Append(time, mochi::Invert(parentWorld) * _ghostWorld[i], error);
    }
  }

  // The centre of a binary glTF's mesh bounds (its POSITION accessors' min and max, in the file's
  // frame), or none when it cannot be read.
  static std::optional<mochi::Real3> GlbCentre(std::vector<uint8_t> const& bytes) {
    auto const u32 = [&bytes](size_t at) {
      return static_cast<uint32_t>(bytes[at]) | (static_cast<uint32_t>(bytes[at + 1]) << 8) |
          (static_cast<uint32_t>(bytes[at + 2]) << 16) |
          (static_cast<uint32_t>(bytes[at + 3]) << 24);
    };
    if (bytes.size() < 20 || u32(0) != 0x46546C67u || u32(16) != 0x4E4F534Au ||
        20 + static_cast<size_t>(u32(12)) > bytes.size()) {
      return std::nullopt;
    }
    std::string const text(bytes.begin() + 20, bytes.begin() + 20 + u32(12));
    picojson::value gltf;
    std::string parseError;
    picojson::parse(gltf, text.begin(), text.end(), &parseError);
    if (!parseError.empty() || !gltf.is<picojson::object>()) {
      return std::nullopt;
    }
    picojson::object const& root = gltf.get<picojson::object>();
    auto const meshes = root.find("meshes");
    auto const accessors = root.find("accessors");
    if (meshes == root.end() || accessors == root.end() || !meshes->second.is<picojson::array>() ||
        !accessors->second.is<picojson::array>()) {
      return std::nullopt;
    }
    picojson::array const& list = accessors->second.get<picojson::array>();
    std::array<double, 3> lo{1e30, 1e30, 1e30};
    std::array<double, 3> hi{-1e30, -1e30, -1e30};
    bool any = false;
    for (picojson::value const& mesh : meshes->second.get<picojson::array>()) {
      if (!mesh.is<picojson::object>() || !mesh.contains("primitives") ||
          !mesh["primitives"].is<picojson::array>()) {
        continue;
      }
      for (picojson::value const& primitive : mesh["primitives"].get<picojson::array>()) {
        if (!primitive.is<picojson::object>() || !primitive.contains("attributes") ||
            !primitive["attributes"].contains("POSITION") ||
            !primitive["attributes"]["POSITION"].is<double>()) {
          continue;
        }
        auto const index = static_cast<size_t>(primitive["attributes"]["POSITION"].get<double>());
        if (index >= list.size() || !list[index].contains("min") || !list[index].contains("max") ||
            !list[index]["min"].is<picojson::array>() ||
            !list[index]["max"].is<picojson::array>()) {
          continue;
        }
        picojson::array const& min = list[index]["min"].get<picojson::array>();
        picojson::array const& max = list[index]["max"].get<picojson::array>();
        if (min.size() < 3 || max.size() < 3) {
          continue;
        }
        bool numbers = true;
        for (size_t k = 0; k < 3; ++k) {
          numbers = numbers && min[k].is<double>() && max[k].is<double>();
        }
        if (!numbers) {
          continue;
        }
        for (size_t k = 0; k < 3; ++k) {
          lo[k] = std::min(lo[k], min[k].get<double>());
          hi[k] = std::max(hi[k], max[k].get<double>());
        }
        any = true;
      }
    }
    if (!any) {
      return std::nullopt;
    }
    return mochi::Real3{
        static_cast<mochi::real>(0.5 * (lo[0] + hi[0])),
        static_cast<mochi::real>(0.5 * (lo[1] + hi[1])),
        static_cast<mochi::real>(0.5 * (lo[2] + hi[2]))};
  }

  // A link's render model at its ghost link, as WriteModel writes the object's, and its centre in
  // the link's frame (GhostLink::centre).
  void WriteLinkModel(rec::Episode& episode, GhostLink& link, mochi::Error& error) const {
    mochi::Actor const* const actor = _env.PhysicsScene().GetActor(link.link);
    mochi::Error modelError;
    mochi::RenderModelParams const model =
        actor != nullptr ? actor->GetRenderModel(modelError) : mochi::RenderModelParams{};
    std::ifstream in{std::string{model.file.c_str()}, std::ios::binary};
    std::vector<uint8_t> const bytes{std::istreambuf_iterator<char>(in), {}};
    if (!modelError.IsOK() || bytes.empty()) {
      return;
    }
    auto const half = static_cast<mochi::real>(0.5 * std::numbers::sqrt2);
    mochi::TransformRT const standUp{
        mochi::Quaternion{half, 0_r, 0_r, half}, mochi::Real3{0_r, 0_r, 0_r}};
    mochi::TransformRT const pose = model.actorFromModel * standUp;
    std::array<float, 3> const scale{
        static_cast<float>(model.scale[0]),
        static_cast<float>(model.scale[1]),
        static_cast<float>(model.scale[2])};
    if (std::optional<mochi::Real3> const centre = GlbCentre(bytes)) {
      link.centre = pose.TransformPoint(
          mochi::Real3{
              static_cast<mochi::real>(scale[0]) * (*centre)[0],
              static_cast<mochi::real>(scale[1]) * (*centre)[1],
              static_cast<mochi::real>(scale[2]) * (*centre)[2]});
    }
    episode.WriteAsset3D(
        link.path + "/model",
        bytes,
        "model/gltf-binary",
        mochi::Span<mochi::TransformRT const>(&pose, 1),
        mochi::Span<std::array<float, 3> const>(&scale, 1),
        error);
  }

  // The object's size: the largest extent of its bounds, or, for an articulated object (which has
  // none of its own), of the union of its links' bounds; 0 when neither can be read.
  mochi::real Size(mochi::Actor const& actor) const {
    mochi::Error error;
    mochi::Aabb const box = actor.GetAabbLocal(error);
    mochi::Real3 lo = box.GetMin();
    mochi::Real3 hi = box.GetMax();
    if (!error.IsOK()) {
      bool any = false;
      for (mochi::ActorHandle const link : _links) {
        mochi::Actor const* const linkActor = _env.PhysicsScene().GetActor(link);
        mochi::Error linkError;
        mochi::Aabb const linkBox =
            linkActor != nullptr ? linkActor->GetAabbWorld(linkError) : mochi::Aabb{};
        if (linkActor == nullptr || !linkError.IsOK()) {
          continue;
        }
        for (int k = 0; k < 3; ++k) {
          lo[k] = any ? std::min(lo[k], linkBox.GetMin()[k]) : linkBox.GetMin()[k];
          hi[k] = any ? std::max(hi[k], linkBox.GetMax()[k]) : linkBox.GetMax()[k];
        }
        any = true;
      }
      if (!any) {
        return 0_r;
      }
    }
    mochi::Real3 const extent = hi - lo;
    return std::max({extent[0], extent[1], extent[2]});
  }

  // The object's render model on @p path, so that a viewer of the recording itself (Rerun, W&B
  // clips) draws the ghost too: replays draw it from the overlay. A glTF stands up from Y up, as
  // the replay viewers turn it. An object without a readable model writes nothing.
  void WriteModel(rec::Episode& episode, std::string const& path, mochi::Error& error) const {
    mochi::Actor const* const actor = _env.PhysicsScene().GetActor(_actor);
    mochi::Error modelError;
    mochi::RenderModelParams const model =
        actor != nullptr ? actor->GetRenderModel(modelError) : mochi::RenderModelParams{};
    std::ifstream in{std::string{model.file.c_str()}, std::ios::binary};
    std::vector<uint8_t> const bytes{std::istreambuf_iterator<char>(in), {}};
    if (!modelError.IsOK() || bytes.empty()) {
      return;
    }
    auto const half = static_cast<mochi::real>(0.5 * std::numbers::sqrt2);
    mochi::TransformRT const standUp{
        mochi::Quaternion{half, 0_r, 0_r, half}, mochi::Real3{0_r, 0_r, 0_r}};
    mochi::TransformRT const pose = model.actorFromModel * standUp;
    std::array<float, 3> const scale{
        static_cast<float>(model.scale[0]),
        static_cast<float>(model.scale[1]),
        static_cast<float>(model.scale[2])};
    episode.WriteAsset3D(
        path,
        bytes,
        "model/gltf-binary",
        mochi::Span<mochi::TransformRT const>(&pose, 1),
        mochi::Span<std::array<float, 3> const>(&scale, 1),
        error);
  }

  // The offset the ghost is drawn at this episode: beside its object (kGhostSide, kGhostUp) when
  // the ghost starts within kGhostOverlap sizes of its object, else none (also when the object's
  // bounds cannot be read: drawing the goal never fails the recording).
  mochi::Real3 Lift(mochi::Actor const& actor, mochi::TransformRT const& worldFromGhost) const {
    mochi::real const size = Size(actor);
    mochi::Real3 const apart =
        worldFromGhost.GetTranslation() - actor.GetRootTransform().GetTranslation();
    if (!(size > 0_r) || std::sqrt(mochi::Dot(apart, apart)) >= kGhostOverlap * size) {
      return mochi::Real3{0_r, 0_r, 0_r};
    }
    // The offset in the Z-up stage replays draw in, turned back into the recording's world.
    auto const half = static_cast<mochi::real>(0.5 * std::numbers::sqrt2);
    mochi::Real3 const stageOffset{kGhostSide * half, kGhostSide * half, kGhostUp};
    mochi::TransformRT const worldFromStage = mochi::Invert(
        mochi::TransformRT{
            StageFromWorld(_env.PhysicsScene().GetGravity()), mochi::Real3{0_r, 0_r, 0_r}});
    return size * worldFromStage.TransformPoint(stageOffset);
  }
};

/* Where the robots' controllers are told to hold their end effectors, as an overlay each
   (rec::WriteOverlay) at lab/commanded/<bot>, and where the plan that the policy corrects has them,
   at lab/plan/<bot>. An error ends them with a warning, not the episode. */
class EndEffectorGhosts {
 public:
  EndEffectorGhosts(
      rec::Episode& episode,
      TaskEnv const& env,
      std::vector<rec::RecordedBody> const& bodies)
      : _env{env} {
    mochi::Error error;
    for (auto const& [layer, targets] : Targets(error)) {
      for (EndEffectorTarget const& target : targets) {
        Add(episode, layer, target, bodies, error);
      }
    }
    EndOn(error);
  }

  void Record(rec::SampleTime time) {
    if (_ghosts.empty()) {
      return;
    }
    mochi::Error error;
    for (auto const& [layer, targets] : Targets(error)) {
      for (EndEffectorTarget const& target : targets) {
        auto const ghost = std::ranges::find_if(_ghosts, [&](Ghost const& g) {
          return g.layer == layer && g.first == target.links[0];
        });
        for (std::size_t l = 0; ghost != _ghosts.end() && l < target.poses.size(); ++l) {
          ghost->series[l]->Append(time, target.poses[l], error);
        }
      }
    }
    EndOn(error);
  }

 private:
  struct Ghost {
    std::string_view layer;
    mochi::ActorHandle first{}; // the end effector's first link
    std::string path;
    std::vector<rec::TransformSeries*> series; // per link
  };

  /* The end effectors now, by layer. */
  [[nodiscard]] std::array<std::pair<std::string_view, std::vector<EndEffectorTarget>>, 2> Targets(
      mochi::Error& error) const {
    return {{
        {"lab/commanded/", _env.CommandedEndEffectors(error)},
        {"lab/plan/", _env.PlannedEndEffectors(error)},
    }};
  }

  void Add(
      rec::Episode& episode,
      std::string_view layer,
      EndEffectorTarget const& target,
      std::vector<rec::RecordedBody> const& bodies,
      mochi::Error& error) {
    std::vector<rec::RecordedBody const*> links;
    for (mochi::ActorHandle const link : target.links) {
      auto const body = std::ranges::find(bodies, link, &rec::RecordedBody::link);
      MOCHI_ERROR_IF(body == bodies.end(), error, "an end effector's link is not recorded");
      MOCHI_ERROR_RETURN(error);
      links.push_back(&*body);
    }
    std::string const& drawn = links[0]->entityPath;
    auto const pathOf = [layer](std::string const& name) {
      return std::string{layer} + rec::detail::EncodeEntityPathSegment(name);
    };
    Ghost ghost{.layer = layer, .first = target.links[0], .path = pathOf(target.bot)};
    if (std::ranges::find(_ghosts, ghost.path, &Ghost::path) != _ghosts.end()) {
      // Another arm of this bot.
      ghost.path = pathOf(target.bot + "." + links[0]->linkName);
    }
    rec::WriteOverlay(episode, ghost.path, drawn, error);
    for (rec::RecordedBody const* const link : links) {
      std::string const path = ghost.path + link->entityPath.substr(drawn.size());
      if (link != links[0]) {
        episode.WriteConstantText(path, {kOverlayArchetype, kOverlayLink}, "end_effector", error);
      }
      ghost.series.push_back(episode.CreateTransformSeries(path, error));
    }
    MOCHI_ERROR_RETURN(error);
    _ghosts.push_back(std::move(ghost));
  }

  void EndOn(mochi::Error const& error) {
    if (!error.IsOK()) {
      MOCHI_LOG_WARNING(
          "superdex_record_episodes: no more copies of the end effectors in this recording: %s",
          error.GetDescription());
      _ghosts.clear();
    }
  }

  TaskEnv const& _env;
  std::vector<Ghost> _ghosts;
};

/* One episode being recorded: its file, the recorders that write the scene and the robot, and with
   series the env's features, component outputs and step beside them. The recorders and series
   refer to the episode, so they are declared after it and destroyed first. */
/* The render-only room a staged lab is drawn in (superdex_web/replay/README.md, "Scenes"), as
   superdex_replay_export draws it in replays (exporter.cpp AddScene): the scene table's room prefab
   (fixed actors of one link that only draw) at the lab's room origin and floor, and the lab's
   props, in the lab's world turned Z up. Each model file once, with its instances. */
struct RoomModel {
  std::string file;
  std::vector<char> bytes;
  std::vector<mochi::TransformRT> stagePoses; // Z up, the glTF model already stood up
  std::vector<std::array<float, 3>> scales;
};

struct RoomPlan {
  std::string name; // empty: no room
  std::vector<RoomModel> models;
  std::vector<std::string> hide; // recorded body id prefixes the room's props replace
  std::string note;
};

constexpr char const* kSceneTable = "assets/prefabs/r3_lab_dressing/render_scenes.json";
// The table for labs that stay internal, beside the public one's assets: read only when it is there
// and kSceneTable does not stage the lab (as superdex_replay_export). Its paths are relative to it.
constexpr char const* kInternalSceneTable = "assets/tasks/internal/render_scenes.json";

bool IsTableLab(std::string const& lab, std::string const& tableLab) {
  std::string const path = std::filesystem::path(lab).lexically_normal().generic_string();
  return !tableLab.empty() &&
      (path == tableLab ||
       (path.size() > tableLab.size() && path.ends_with(tableLab) &&
        path[path.size() - tableLab.size() - 1] == '/'));
}

/* `v[key]` when `v` is an object that has it, else null (picojson's const lookup does not check).
 */
picojson::value const& Field(picojson::value const& v, std::string const& key) {
  static picojson::value const kNull;
  return v.is<picojson::object>() && v.contains(key) ? v[key] : kNull;
}

bool Has(picojson::value const& v, std::string const& key) {
  return v.is<picojson::object>() && v.contains(key);
}

std::optional<picojson::value> ReadJson(std::filesystem::path const& path) {
  std::ifstream in{path, std::ios::binary};
  picojson::value value;
  std::string const error = in ? picojson::parse(value, in) : "unreadable";
  return error.empty() ? std::optional{value} : std::nullopt;
}

double Number(picojson::value const& v, char const* key, double fallback) {
  return Has(v, key) && Field(v, key).is<double>() ? Field(v, key).get<double>() : fallback;
}

/* Up to 4 numbers of `v[key]`; empty when it is not an array of numbers. */
std::vector<double> Numbers(picojson::value const& v, char const* key) {
  std::vector<double> out;
  if (!Has(v, key) || !Field(v, key).is<picojson::array>()) {
    return out;
  }
  for (picojson::value const& x : Field(v, key).get<picojson::array>()) {
    if (!x.is<double>()) {
      return {};
    }
    out.push_back(x.get<double>());
  }
  return out;
}

mochi::TransformRT Pose(std::vector<double> const& t, std::vector<double> const& q) {
  // glTF models are Y up: a quarter turn about +X stands them up, as the replay viewers do.
  double const half = 0.5 * std::numbers::sqrt2;
  mochi::TransformRT const zUpFromGltf{
      mochi::Quaternion{static_cast<mochi::real>(half), 0_r, 0_r, static_cast<mochi::real>(half)},
      mochi::Real3{0_r, 0_r, 0_r}};
  return mochi::TransformRT{
             mochi::Quaternion{
                 static_cast<mochi::real>(q[0]),
                 static_cast<mochi::real>(q[1]),
                 static_cast<mochi::real>(q[2]),
                 static_cast<mochi::real>(q[3])},
             mochi::Real3{
                 static_cast<mochi::real>(t[0]),
                 static_cast<mochi::real>(t[1]),
                 static_cast<mochi::real>(t[2])}} *
      zUpFromGltf;
}

void AddRoomModel(
    RoomPlan& plan,
    std::filesystem::path const& file,
    mochi::TransformRT const& pose,
    std::array<float, 3> const& scale) {
  std::string const key = file.lexically_normal().generic_string();
  auto found = std::find_if(
      plan.models.begin(), plan.models.end(), [&](RoomModel const& m) { return m.file == key; });
  if (found == plan.models.end()) {
    std::ifstream in{file, std::ios::binary};
    plan.models.push_back({key, {std::istreambuf_iterator<char>(in), {}}, {}, {}});
    found = std::prev(plan.models.end());
  }
  found->stagePoses.push_back(pose);
  found->scales.push_back(scale);
}

/* Whether `json` reads as a scene table: labs and scenes. */
bool IsSceneTable(std::optional<picojson::value> const& json) {
  return json && Field(*json, "labs").is<picojson::array>() &&
      Field(*json, "scenes").is<picojson::array>();
}

/* The scene table's entry for the lab at `lab`, or null. */
picojson::value const* FindTableLab(picojson::value const& json, std::string const& lab) {
  for (picojson::value const& e : Field(json, "labs").get<picojson::array>()) {
    if (Has(e, "lab") && Field(e, "lab").is<std::string>() &&
        IsTableLab(lab, Field(e, "lab").get<std::string>())) {
      return &e;
    }
  }
  return nullptr;
}

/* The room `scene` ("auto": the table's, "none": no room) of the lab at `lab`: the scene table is
   in the SuperDex folder above the lab file (else, for a lab it does not stage, the internal table
   there). Only staged labs get a room. */
RoomPlan PlanRoom(std::string const& lab, std::string const& scene) {
  RoomPlan plan;
  std::error_code ignored;
  std::filesystem::path root;
  std::filesystem::path table;
  for (std::filesystem::path dir = std::filesystem::absolute(lab, ignored).parent_path();
       table.empty() && dir.has_relative_path();
       dir = dir.parent_path()) {
    if (std::filesystem::is_regular_file(dir / kSceneTable, ignored)) {
      root = dir;
      table = dir / kSceneTable;
    }
  }
  std::optional<picojson::value> const publicJson =
      scene == "none" || table.empty() ? std::nullopt : ReadJson(table);
  if (!IsSceneTable(publicJson)) {
    plan.note = scene == "none" ? "scene none" : "no scene table above the lab";
    return plan;
  }
  picojson::value const* json = &*publicJson;
  picojson::value const* entry = FindTableLab(*json, lab);
  std::optional<picojson::value> internalJson;
  if (entry == nullptr && std::filesystem::is_regular_file(root / kInternalSceneTable, ignored)) {
    internalJson = ReadJson(root / kInternalSceneTable);
    if (IsSceneTable(internalJson) && FindTableLab(*internalJson, lab) != nullptr) {
      json = &*internalJson;
      entry = FindTableLab(*json, lab);
      table = root / kInternalSceneTable;
    }
  }
  std::vector<double> const origin = entry ? Numbers(*entry, "roomOrigin") : std::vector<double>{};
  if (entry == nullptr || !Has(*entry, "floorZ") || origin.size() != 2) {
    plan.note = entry == nullptr ? "the lab is not in the scene table" : "the lab is not staged";
    return plan;
  }
  std::string const name = Field(*entry, "scene").to_str();
  picojson::value const* spec = nullptr;
  for (picojson::value const& s : Field(*json, "scenes").get<picojson::array>()) {
    if (Has(s, "name") && Field(s, "name").to_str() == name) {
      spec = &s;
    }
  }
  std::filesystem::path const prefabPath =
      spec ? table.parent_path() / Field(*spec, "prefab").to_str() : std::filesystem::path{};
  std::optional<picojson::value> const prefab =
      spec ? ReadJson(prefabPath) : std::optional<picojson::value>{};
  if (!prefab) {
    plan.note = "scene " + name + ": no prefab";
    return plan;
  }
  double const floor = Number(*entry, "floorZ", 0.0) + Number(*spec, "floorAboveGround", 0.001);
  if (Has(*entry, "props") && Field(*entry, "props").is<picojson::array>()) {
    for (picojson::value const& prop : Field(*entry, "props").get<picojson::array>()) {
      auto const s = static_cast<float>(Number(prop, "scale", 1.0));
      AddRoomModel(
          plan,
          table.parent_path() / Field(prop, "model").to_str(),
          Pose(Numbers(prop, "translation"), Numbers(prop, "rotation")),
          {s, s, s});
    }
  }
  picojson::value const actors =
      Has(*prefab, "actors") ? Field(*prefab, "actors") : picojson::value{};
  if (Has(actors, "articulated") && Field(actors, "articulated").is<picojson::array>()) {
    for (picojson::value const& actor : Field(actors, "articulated").get<picojson::array>()) {
      picojson::array const links = Field(actor, "links").is<picojson::array>()
          ? Field(actor, "links").get<picojson::array>()
          : picojson::array{};
      std::vector<double> t = Numbers(actor, "translation");
      std::vector<double> const q = Numbers(actor, "rotation");
      if (links.size() != 1 || Field(links[0], "colliderType").to_str() != "None" ||
          t.size() != 3 || q.size() != 4) {
        plan = RoomPlan{.note = "scene " + name + ": an actor does not only draw: no room"};
        return plan;
      }
      std::vector<double> const s = Numbers(links[0], "renderModelScale");
      t = {origin[0] + t[0], origin[1] + t[1], floor + t[2]};
      AddRoomModel(
          plan,
          prefabPath.parent_path() / Field(links[0], "renderModel").to_str(),
          Pose(t, q),
          s.size() == 3
              ? std::array<
                    float,
                    3>{static_cast<float>(s[0]), static_cast<float>(s[1]), static_cast<float>(s[2])}
              : std::array<float, 3>{1.0F, 1.0F, 1.0F});
    }
  }
  if (Has(*entry, "hide") && Field(*entry, "hide").is<picojson::array>()) {
    for (picojson::value const& h : Field(*entry, "hide").get<picojson::array>()) {
      plan.hide.push_back(h.to_str());
    }
  }
  plan.name = name;
  plan.note = "scene " + name + ": " + std::to_string(plan.models.size()) + " model files";
  return plan;
}

/* The rotation taking the world axis against `gravity` (+Z, -Y, ...) to +Z, as the exporter's
   UpAxis and RotationToZUp. */
mochi::Quaternion StageFromWorld(mochi::Real3 const& gravity) {
  if (std::hypot(gravity[0], gravity[1], gravity[2]) < 1e-6) {
    return mochi::Quaternion{0_r, 0_r, 0_r, 1_r};
  }
  int axis = 0;
  for (int i = 1; i < 3; ++i) {
    axis = std::abs(gravity[i]) > std::abs(gravity[axis]) ? i : axis;
  }
  mochi::Real3 up{0_r, 0_r, 0_r};
  up[axis] = gravity[axis] > 0_r ? -1_r : 1_r;
  if (up[2] != 0_r) {
    return up[2] > 0_r ? mochi::Quaternion{0_r, 0_r, 0_r, 1_r}
                       : mochi::Quaternion{1_r, 0_r, 0_r, 0_r};
  }
  auto const half = static_cast<mochi::real>(0.5 * std::numbers::sqrt2);
  return mochi::Quaternion{up[1] * half, -up[0] * half, 0_r, half};
}

/* Writes `plan`'s room on render_scene/<name>/ (outside world/, which replays read as bodies):
   each model file once with its instances in the recorded world, and the body ids it hides. */
void WriteRoom(
    rec::Episode& episode,
    RoomPlan const& plan,
    mochi::Real3 const& gravity,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (plan.name.empty()) {
    return;
  }
  mochi::TransformRT const worldFromStage =
      mochi::Invert(mochi::TransformRT{StageFromWorld(gravity), mochi::Real3{0_r, 0_r, 0_r}});
  std::string const root = "render_scene/" + plan.name;
  for (size_t i = 0; i < plan.models.size(); ++i) {
    RoomModel const& model = plan.models[i];
    std::vector<mochi::TransformRT> poses;
    poses.reserve(model.stagePoses.size());
    for (mochi::TransformRT const& pose : model.stagePoses) {
      poses.push_back(worldFromStage * pose);
    }
    std::span<uint8_t const> const bytes{
        reinterpret_cast<uint8_t const*>(model.bytes.data()), model.bytes.size()};
    episode.WriteAsset3D(
        root + "/" + std::to_string(i) + "_" + std::filesystem::path(model.file).stem().string(),
        bytes,
        "model/gltf-binary",
        poses,
        model.scales,
        error);
  }
  episode.WriteConstantTexts(
      root, {"superdex.archetypes.RenderScene", "superdex.render.hide_bodies"}, plan.hide, error);
}

class Recording {
 public:
  Recording(
      rec::Recorder const& recorder,
      TaskEnv& env,
      std::map<std::string, std::string> properties,
      int controlHz,
      std::vector<CommandSpec> const& commands,
      bool series,
      bool viz,
      bool ghosts,
      RoomPlan const& room,
      mochi::Error& error)
      : _env{env},
        _controlHz{controlHz},
        _episode{recorder.BeginEpisode({std::move(properties)}, error)} {
    MOCHI_ERROR_IF(_episode == nullptr, error, "Cannot begin an episode.");
    EnvSpec const& spec = env.Spec();
    MOCHI_ERROR_IF(spec.physicsHz <= 0, error, "The env has no physics rate.");
    MOCHI_ERROR_RETURN(error);
    rec::PhysicsRecorderConfig config;
    config.spawnNames = env.TaskObjectActors();
    config.excludedActors = env.InactiveTaskObjectActors();
    _physics = std::make_unique<rec::PhysicsRecorder>(*_episode, env.PhysicsScene(), config, error);
    // The lab's first robot, then every other one with joints, as a replay draws a robot's skin
    // only from its own recorder. A recording tells robots apart by their actors' names.
    _robotics.push_back(std::make_unique<rec::RoboticsRecorder>(*_episode, env.Robot(), error));
    MOCHI_ERROR_RETURN(error);
    std::set<std::string> names{env.Robot().GetArticulatedActor()->GetName()};
    for (auto const& entry : env.Bots().GetBotScenePrefab().bots) {
      superdex::robotics::Bot* const bot = env.Bots().GetBot(entry.name.c_str());
      mochi::Actor const* const actor = bot != nullptr ? bot->GetArticulatedActor() : nullptr;
      if (bot == &env.Robot() || actor == nullptr || actor->GetNumDofs() == 0) {
        continue;
      }
      if (!names.emplace(actor->GetName()).second) {
        MOCHI_LOG_WARNING(
            "Bot %s is recorded without its skin and controllers: another robot's actor is named %s "
            "too.",
            entry.name.c_str(),
            actor->GetName());
        continue;
      }
      _robotics.push_back(std::make_unique<rec::RoboticsRecorder>(*_episode, *bot, error));
      MOCHI_ERROR_RETURN(error);
    }
    _goal = std::make_unique<GoalGhost>(*_episode, env, commands, _physics->GetBodies(), error);
    if (ghosts) {
      _ghosts = std::make_unique<EndEffectorGhosts>(*_episode, env, _physics->GetBodies());
    }
    WriteRoom(*_episode, room, env.PhysicsScene().GetGravity(), error);
    _physicsDt = 1.0 / spec.physicsHz;
    _decisionSteps = std::max<int64_t>(1, std::llround(spec.controlDt * spec.physicsHz));
    _callback = env.PhysicsScene().RegisterPostStepCallback(
        "superdex_record_episodes", [this](mochi::StepInfo const&) { RecordPhysicsStep(); });
    WriteEdits(kBotEdits, env.BotEdits(), error);
    WriteEdits(kSpawnEdits, env.ObjectEdits(), error);
    if (series) {
      CreateSeries(error);
    }
    if (viz) {
      _viz = std::make_unique<VizLayers>(*_episode, env, error);
    }
  }

  ~Recording() {
    _env.PhysicsScene().CancelCallback(_callback);
  }

  Recording(Recording const&) = delete;
  Recording& operator=(Recording const&) = delete;

  /* The decision the episode records at `frame` steps the scene until EndDecision. */
  void BeginDecision(int64_t frame) {
    _frame = static_cast<uint64_t>(frame);
    _substep = 0;
    _stepping = true;
  }

  void EndDecision() {
    _stepping = false;
  }

  /* Records the env's state at the end of control step `step` of episode `episode`, which `action`
     led to (none after a reset). */
  void Record(int64_t episode, int64_t step, std::span<float const> action, mochi::Error& error) {
    MOCHI_ERROR_RETURN(error);
    if (!_stepError.IsOK()) {
      MOCHI_LOG_ERROR("%s", _stepError.GetDescription());
      MOCHI_ERROR_SET(error, "A physics step's transforms were not recorded; see the log.");
      return;
    }
    rec::SampleTime const time{
        .frame = static_cast<uint64_t>(step),
        .simulationTimeSec = static_cast<double>(step) / _controlHz};
    // The whole scene is recorded here, not at the decision's last physics step: components act
    // between that step and the frame (pushes, DR), so a frame holds the state the next decision
    // starts from.
    _physics->Record(time, error);
    for (auto const& robot : _robotics) {
      robot->Record(time, error);
    }
    _goal->Record(time, error);
    if (_ghosts) {
      _ghosts->Record(time);
    }
    if (_viz) {
      _viz->Record(time, error);
    }
    if (_series) {
      RecordSeries(time, episode, step, action, error);
    }
  }

  /* Commits the episode with its outcome, or aborts it. Returns the file written, or empty. */
  std::filesystem::path End(bool keep, char const* outcome, int steps, mochi::Error& error) {
    if (_episode == nullptr) {
      return {};
    }
    _episode->WriteConstantText(
        kResultEntity, {.archetype = kTaskResult, .component = kOutcome}, outcome, error);
    std::array<double, 1> const stepCount{static_cast<double>(steps)};
    _episode->WriteConstantScalars(
        kResultEntity, {.archetype = kTaskResult, .component = kSteps}, stepCount, error);
    _physics.reset();
    _robotics.clear();
    _viz.reset();
    _goal.reset();
    _ghosts.reset();
    if (!keep || !error.IsOK()) {
      mochi::Error ignored;
      _episode->Abort(keep ? "recording failed" : outcome, ignored);
      return {};
    }
    _episode->CommitSync(error);
    return error.IsOK() ? _episode->GetOutputPath() : std::filesystem::path{};
  }

 private:
  /* After a decision's physics step, not a reset's: its transforms, but not at the decision's last
     step, which Record writes. */
  void RecordPhysicsStep() {
    if (!_stepping) {
      return;
    }
    ++_substep;
    if (_substep < _decisionSteps) {
      rec::SampleTime const time{
          .frame = _frame,
          .simulationTimeSec = static_cast<double>(_frame - 1) / _controlHz +
              static_cast<double>(_substep) * _physicsDt};
      _physics->RecordTransforms(time, _stepError);
      if (_ghosts) {
        _ghosts->Record(time);
      }
    }
  }

  // A feature's values' offset in its row, and its series.
  struct FeatureSeries {
    rec::ScalarSeries* series = nullptr;
    int offset = 0;
    int width = 0;
  };

  // A pose output drawn as a point at its position and an arrow along its x axis, in world
  // coordinates.
  struct PoseSeries {
    int slot = 0;
    rec::Points3DSeries* position = nullptr;
    rec::Arrow3DSeries* xAxis = nullptr;
  };

  /* Writes `edits`, each a JSON object, as one JSON object by name; nothing when empty. */
  void WriteEdits(
      char const* component,
      std::map<std::string, std::string> const& edits,
      mochi::Error& error) {
    MOCHI_ERROR_RETURN(error);
    if (edits.empty()) {
      return;
    }
    picojson::object byName;
    for (auto const& [name, edit] : edits) {
      byName[name] = mochi::ParseJsonFromString({edit.data(), edit.size()}, error);
    }
    _episode->WriteConstantText(
        kSceneEditsEntity,
        {.archetype = kSceneEdits, .component = component},
        picojson::value(byName).serialize(),
        error);
  }

  void CreateSeries(mochi::Error& error) {
    _series = true;
    EnvSpec const& spec = _env.Spec();
    _observation = CreateFeatureSeries(kObservationSeries, spec.observation, error);
    _record = CreateFeatureSeries(kRecordSeries, spec.record, error);
    _action = CreateFeatureSeries(kActionSeries, spec.action, error);
    _episodeStep = _episode->CreateScalarSeries(kEpisodeSeries, {{kScalars, kScalarsField}}, error);
    Outputs const& outputs = _env.ComponentOutputs();
    for (int slot = 0; slot < outputs.Size() && error.IsOK(); ++slot) {
      std::string const name = rec::detail::EncodeEntityPathSegment(outputs.Name(slot));
      _outputs.emplace_back(
          slot,
          _episode->CreateScalarSeries(kOutputSeries + name, {{kScalars, kScalarsField}}, error));
      if (outputs.IsPose(slot)) {
        _poses.push_back(
            {.slot = slot,
             .position = _episode->CreatePoints3DSeries(kPoseEntities + name, error),
             .xAxis = _episode->CreateArrow3DSeries(kPoseEntities + name + "/x_axis", error)});
      }
    }
  }

  std::vector<FeatureSeries>
  CreateFeatureSeries(std::string const& prefix, Features const& features, mochi::Error& error) {
    std::vector<FeatureSeries> out;
    int offset = 0;
    for (std::size_t i = 0; i < features.names.size() && error.IsOK(); ++i) {
      out.push_back(
          {.series = _episode->CreateScalarSeries(
               prefix + rec::detail::EncodeEntityPathSegment(features.names[i]),
               {{kScalars, kScalarsField}},
               error),
           .offset = offset,
           .width = features.widths[i]});
      offset += features.widths[i];
    }
    return out;
  }

  static void Append(
      rec::ScalarSeries& series,
      rec::SampleTime time,
      std::span<float const> values,
      mochi::Error& error) {
    std::array<mochi::Span<mochi::real const>, 1> const fields{
        mochi::Span<mochi::real const>{values.data(), values.size()}};
    series.Append(time, {fields.data(), fields.size()}, error);
  }

  static void Append(
      std::vector<FeatureSeries> const& features,
      rec::SampleTime time,
      std::span<float const> row,
      mochi::Error& error) {
    for (FeatureSeries const& feature : features) {
      Append(*feature.series, time, row.subspan(feature.offset, feature.width), error);
    }
  }

  void RecordSeries(
      rec::SampleTime time,
      int64_t episode,
      int64_t step,
      std::span<float const> action,
      mochi::Error& error) {
    EnvSpec const& spec = _env.Spec();
    _row.resize(std::max(spec.observation.Dim(), spec.record.Dim()));
    _env.WriteObservation({_row.data(), static_cast<std::size_t>(spec.observation.Dim())}, error);
    Append(_observation, time, _row, error);
    _env.WriteRecord({_row.data(), static_cast<std::size_t>(spec.record.Dim())}, error);
    Append(_record, time, _row, error);
    if (!action.empty()) {
      Append(_action, time, action, error);
    }
    std::array<float, 2> const episodeStep{static_cast<float>(episode), static_cast<float>(step)};
    Append(*_episodeStep, time, episodeStep, error);
    Outputs const& outputs = _env.ComponentOutputs();
    for (auto const& [slot, series] : _outputs) {
      mochi::Span<float const> const values = outputs.Read(slot);
      Append(*series, time, {values.data(), values.size()}, error);
    }
    mochi::TransformRT const worldFromBase = _env.WorldFromBase();
    for (PoseSeries const& pose : _poses) {
      mochi::Span<float const> const v = outputs.Read(pose.slot);
      mochi::TransformRT const world = worldFromBase *
          mochi::TransformRT(mochi::Quaternion(v[3], v[4], v[5], v[6]),
                             mochi::Real3{v[0], v[1], v[2]});
      mochi::Real3 const origin = world.GetTranslation();
      std::array<mochi::Real3, 1> const origins{origin};
      std::array<mochi::Real3, 1> const axes{
          (world * mochi::TransformRT{mochi::Real3{0.05f, 0.0f, 0.0f}}).GetTranslation() - origin};
      pose.position->Append(time, {origins.data(), origins.size()}, error);
      pose.xAxis->Append(time, {origins.data(), origins.size()}, {axes.data(), axes.size()}, error);
    }
  }

  TaskEnv& _env;
  int _controlHz = 0;
  bool _series = false;
  std::unique_ptr<rec::Episode> _episode;
  std::unique_ptr<rec::PhysicsRecorder> _physics;
  std::vector<std::unique_ptr<rec::RoboticsRecorder>> _robotics;
  std::unique_ptr<VizLayers> _viz;
  std::unique_ptr<GoalGhost> _goal;
  std::unique_ptr<EndEffectorGhosts> _ghosts;
  // The current decision's frame and physics steps so far.
  mochi::CallbackHandle _callback{};
  double _physicsDt = 0.0; // [s]
  int64_t _decisionSteps = 1;
  uint64_t _frame = 0;
  int64_t _substep = 0;
  bool _stepping = false;
  // A failure inside the physics step callback, which the next Record reports.
  mochi::Error _stepError;
  std::vector<FeatureSeries> _observation;
  std::vector<FeatureSeries> _record;
  std::vector<FeatureSeries> _action;
  rec::ScalarSeries* _episodeStep = nullptr;
  std::vector<std::pair<int, rec::ScalarSeries*>> _outputs;
  std::vector<PoseSeries> _poses;
  std::vector<float> _row;
};

/* Adds the name and content hash of the file at `path` to `properties`, as `prefix`.filename, .hash
   and .hash_algorithm. */
void AddFileProperties(
    std::string const& prefix,
    std::string const& path,
    std::map<std::string, std::string>& properties,
    mochi::Error& error) {
  auto const hash = superdex::robotics::HashGenericFile(path, error);
  MOCHI_ERROR_RETURN(error);
  properties[prefix + ".filename"] = std::filesystem::path{path}.filename().string();
  properties[prefix + ".hash"] = std::string{hash.c_str(), hash.size()};
  properties[prefix + ".hash_algorithm"] = kHashAlgorithm;
}

/* The scene's gravity now (world axes) as names::kGravityProperty holds it. */
std::string GravityJson(TaskEnv& env) {
  mochi::Real3 const g = env.PhysicsScene().GetGravity();
  return picojson::value{picojson::array{
                             picojson::value{static_cast<double>(g[0])},
                             picojson::value{static_cast<double>(g[1])},
                             picojson::value{static_cast<double>(g[2])}}}
      .serialize();
}

std::map<std::string, std::string> Properties(
    Options const& opts,
    LabConfig const& config,
    TaskEnv& env,
    std::map<std::string, std::string> const& files,
    char const* source,
    int64_t episode) {
  std::map<std::string, std::string> properties{
      {"lab", opts.lab},
      {kVariantProperty, opts.variant},
      {kGlobalsProperty, opts.globals},
      {"source", source},
      {"episode", std::to_string(episode)},
      {std::string{names::kDrValuesProperty}, SReflect::ToJsonString(env.DrValues(), false)},
      {std::string{names::kGravityProperty}, GravityJson(env)},
      {std::string{names::kEncoderOffsetsProperty}, env.EncoderOffsetsJson()}};
  properties.insert(files.begin(), files.end());
  for (superdex::robotics::SlotEntry const& slot : env.Bots().GetBotScenePrefab().slots) {
    std::string const name{slot.name};
    auto const chosen = config.slots.find(name);
    properties.emplace(
        std::string{kSlotProperty} + name, chosen == config.slots.end() ? "" : chosen->second.bot);
  }
  for (auto const& [spawnName, prefabName] : env.ActiveObjectPrefabs()) {
    properties.emplace("scene.prefab." + spawnName, prefabName);
  }
  return properties;
}

/* Sets `error` when `policy` does not fit an env of `config`: an MLP whose features are not the
   env's, or a scripted policy that does not bind to it. Returns the config that env ran
   (WithImplicitBinds), for the run's resolved lab. */
LabConfig CheckFits(
    mochi::Context* context,
    LabConfig const& config,
    CollectorPolicy const& policy,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, config);
  std::string detail;
  std::unique_ptr<TaskEnv> const probe = CreateEnv(context, config, 0, detail);
  if (probe == nullptr) {
    MOCHI_LOG_ERROR("%s", detail.c_str());
    MOCHI_ERROR_SET(error, "Cannot build the lab's env.");
    return config;
  }
  if (policy.mlp) {
    CheckPolicy(*policy.mlp, probe->Spec().observation, probe->Spec().action, error);
  } else {
    (void)policy.scripted->Bind(*probe, error);
  }
  return WithImplicitBinds(config, probe->ImplicitTerminations(), probe->AppliedDefaults());
}

/* Records episodes first + worker, first + worker + threads, ... driven by `policy`, in an env
   built for the first of them, or for each episode when the env carries episode state (startup DR).
   Each episode's properties include `files`, the bot scene and task files' (see AddFileProperties).
 */
void RecordEpisodes(
    mochi::Context* context,
    LabConfig const& config,
    CollectorPolicy const& policy,
    Options const& opts,
    std::map<std::string, std::string> const& files,
    RoomPlan const& room,
    int worker,
    Counts& counts) {
  rec::Recorder const recorder{{.outputDirectory = opts.out}};
  std::unique_ptr<TaskEnv> env;
  std::unique_ptr<ScriptedPolicy> scripted;
  std::vector<float> observation;
  std::vector<float> action;
  std::vector<float> scratch;
  char const* const source = policy.mlp ? "policy" : "scripted";
  for (int64_t e = opts.firstEpisode + worker; e < opts.firstEpisode + opts.episodes;
       e += opts.threads) {
    if (env == nullptr || env->Spec().carriesEpisodeState) {
      env.reset();
      std::string error;
      env = CreateEnv(context, config, e, error);
      mochi::Error bound;
      scripted = env && policy.scripted ? policy.scripted->Bind(*env, bound) : nullptr;
      if (!env || (policy.scripted && !scripted)) {
        MOCHI_LOG_ERROR("worker %d: %s%s", worker, error.c_str(), bound.GetDescription());
        ++counts.failed;
        return;
      }
      if (opts.ghosts) {
        env->KeepPlan();
      }
      observation.resize(env->Spec().observation.Dim());
      action.resize(env->Spec().action.Dim());
    }
    env->Reset(e, mochi::ErrorAssert{});
    if (scripted) {
      scripted->Reset(*env, mochi::ErrorAssert{});
    }
    mochi::Error status;
    Recording recording{
        recorder,
        *env,
        Properties(opts, config, *env, files, source, e),
        config.controlHz,
        config.commands,
        opts.series,
        opts.viz,
        opts.ghosts,
        room,
        status};
    recording.Record(e, env->Result().steps, {}, status);
    // With a successMetric, each decision's metrics, reduced at the episode's end as the eval does.
    bool const scoreMetric = !config.successMetric.empty();
    std::vector<float> metricValues;
    std::vector<float> rewards(scoreMetric ? env->Spec().rewards.size() : 0);
    std::vector<float> metrics(scoreMetric ? env->Spec().metrics.size() : 0);
    std::vector<float> curricula(scoreMetric ? env->Spec().curricula.size() : 0);
    while (!env->Done() && status.IsOK()) {
      if (scripted) {
        scripted->Act(*env, {action.data(), action.size()}, mochi::ErrorAssert{});
      } else {
        env->WriteObservation({observation.data(), observation.size()}, mochi::ErrorAssert{});
        policy.mlp->Infer(
            {observation.data(), observation.size()},
            {action.data(), action.size()},
            scratch,
            mochi::ErrorAssert{});
      }
      recording.BeginDecision(env->Result().steps + 1);
      env->Step({action.data(), action.size()}, mochi::ErrorAssert{});
      recording.EndDecision();
      if (scoreMetric) {
        env->WriteTerms(
            {rewards.data(), rewards.size()},
            {metrics.data(), metrics.size()},
            {curricula.data(), curricula.size()},
            mochi::ErrorAssert{});
        metricValues.insert(metricValues.end(), metrics.begin(), metrics.end());
      }
      recording.Record(e, env->Result().steps, action, status);
    }
    TaskEpisodeResult const& result = env->Result();
    bool const success = EpisodeSucceeded(
        {.outcome = result.outcome, .metrics = ReduceMetrics(config.metrics, metricValues)},
        config.successMetric);
    ++counts.episodes;
    counts.successes += success ? 1 : 0;
    counts.timeLimits += result.outcome == TaskOutcome::TimeLimit ? 1 : 0;
    bool const keep = opts.all || success;
    std::filesystem::path const file =
        recording.End(keep, ToString(result.outcome), result.steps, status);
    if (!status.IsOK()) {
      ++counts.failed;
      MOCHI_LOG_ERROR("episode %" PRId64 ": %s", e, status.ToString().c_str());
    } else if (!file.empty()) {
      ++counts.kept;
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view{argv[1]} == "--list-kinds") {
    mochi::SetLogCallback(
        [](mochi::LogChannel /*channel*/, char const* message, char const* file, int line) {
          std::fprintf(stderr, "%s(%d): %s\n", file, line, message);
        });
    std::printf("%s\n", KindNamesText(Kinds()).c_str());
    return 0;
  }
  Options opts;
  if (!ParseOptions(argc, argv, opts)) {
    MOCHI_LOG_ERROR(
        "usage: %s --lab LAB.superdex_lab --out DIR --policy (POLICY.superdex_policy | SCRIPTED.json)\n"
        "          [--variant train] [--globals eval|default] [--episodes N] [--first E] [--threads T] [--all] [--series]\n"
        "          [--revision REV] [--viz] [--ghosts on|off] [--seconds S]\n"
        "          [--scene auto|none]\n"
        "   or: %s --list-kinds",
        argv[0],
        argv[0]);
    return 2;
  }
  LabConfig config;
  std::string error;
  if (!LoadLabFile(opts.lab, opts.variant, config, error)) {
    MOCHI_LOG_ERROR("%s", error.c_str());
    return 1;
  }
  if (!ApplyGlobals(opts.globals, config)) {
    return 2;
  }
  MOCHI_LOG(
      "superdex_record_episodes: %s, variant %s, globals at their %s values",
      opts.lab.c_str(),
      opts.variant.c_str(),
      opts.globals.c_str());
  if (opts.seconds > 0.0) {
    config.maxSteps = static_cast<int>(std::lround(opts.seconds * config.controlHz));
  }
  mochi::Context* const context = mochi::CreateContext(0);
  mochi::Error status;
  if (opts.viz) {
    AddVizRecords(context, config, status);
    if (!status.IsOK()) {
      MOCHI_LOG_ERROR("%s: %s", opts.lab.c_str(), status.GetDescription());
      return 1;
    }
  }
  std::map<std::string, std::string> files;
  AddFileProperties(kSceneFileProperty, config.botScene, files, status);
  if (!config.task.empty()) {
    AddFileProperties(kTaskFileProperty, config.task, files, status);
  } else {
    files["lab.family"] = !config.baseSource.empty()
        ? config.baseSource
        : (!config.source.empty() ? config.source : opts.lab);
    if (!config.source.empty() && std::filesystem::is_regular_file(config.source)) {
      AddFileProperties("lab.file", config.source, files, status);
    }
    std::string specJson;
    std::string specErr;
    if (!DumpCanonicalEpisodeSpec(config, specJson, specErr)) {
      MOCHI_LOG_ERROR("%s: %s", opts.lab.c_str(), specErr.c_str());
      return 1;
    }
    files["scene.task.episode_spec"] = std::move(specJson);
    if (!config.taskSpawnablePrefabs.empty()) {
      files["scene.task.spawnable_prefabs"] = config.taskSpawnablePrefabs;
    }
  }
  files["lab.value_status"] = FormatVerificationJson(EvaluateLabVerification(config), opts.lab);
  if (!status.IsOK()) {
    MOCHI_LOG_ERROR("%s: %s", opts.lab.c_str(), status.GetDescription());
    return 1;
  }
  CollectorPolicy policy;
  LoadPolicyFile(opts.policy, Kinds(), policy, status);
  LabConfig const ran = CheckFits(context, config, policy, status);
  if (!status.IsOK()) {
    MOCHI_LOG_ERROR("%s: %s", opts.policy.c_str(), status.GetDescription());
    return 1;
  }
  std::filesystem::create_directories(opts.out);
  WriteRunConfig(
      (std::filesystem::path{opts.out} / "").string(),
      ran,
      RunProvenance(
          {.program = "superdex_record_episodes",
           .argv = {argv, argv + argc},
           .variant = opts.variant,
           .policy = opts.policy,
           .first = opts.firstEpisode,
           .episodes = opts.episodes,
           .revision = opts.revision,
           .globalsFrom = opts.globals},
          config,
          false,
          status),
      status);
  if (!status.IsOK()) {
    MOCHI_LOG_ERROR("%s: %s", opts.out.c_str(), status.GetDescription());
    return 1;
  }
  RoomPlan const room = PlanRoom(opts.lab, opts.scene);
  MOCHI_LOG("superdex_record_episodes: %s", room.note.c_str());
  Counts counts;
  std::vector<std::thread> workers;
  workers.reserve(opts.threads);
  for (int t = 0; t < opts.threads; ++t) {
    workers.emplace_back(
        [&, t] { RecordEpisodes(context, config, policy, opts, files, room, t, counts); });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  mochi::DestroyContext(context);
  if (counts.timeLimits == counts.episodes) {
    std::string const warning = TimeLimitSuccessWarning(
        std::vector<TaskOutcome>(
            static_cast<std::size_t>(counts.episodes.load()), TaskOutcome::TimeLimit),
        config.successMetric);
    if (!warning.empty()) {
      MOCHI_LOG_WARNING(
          "superdex_record_episodes: %s%s",
          warning.c_str(),
          opts.all ? "" : "; without --all, no episode is kept");
    }
  }
  MOCHI_LOG(
      "recorded %" PRId64 " of %" PRId64 " episodes (%" PRId64 " successful) to %s",
      counts.kept.load(),
      counts.episodes.load(),
      counts.successes.load(),
      opts.out.c_str());
  return counts.failed == 0 ? 0 : 1;
}
