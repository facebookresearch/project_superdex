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

// Records consecutive episodes of a lab driven by a policy's deterministic actions, in
// ClipRecording's format, with each episode's results. Replays of a policy come from
// superdex_record_episodes.
//
//   superdex_clip LAB.superdex_lab POLICY.superdex_policy OUT_DIR [--variant train]
//       [--globals eval|default] [--seed 0] [--episodes 4] [--first 0] [--stride 2] [--substeps N]
//       [--period S] [--seconds T]
//       [--marker goal.target]... [--tracked arm.tcp]...
//       [--within 0.05] [--tasks TASKS.pose_pool] [--actuators lab|explicit|robot]
//       [--physics-hz HZ]
//
//   superdex_clip --list-kinds
//     Prints the registered kind names as JSON, without loading a lab.
//
// Without --marker, the marker is the lab's object goal (DefaultGoalPoses: the first command whose
// params name an "object", its "<name>.pose", ".goal" or ".target", with the object tracked), else
// "goal.target" with, without --tracked, the tracked pose "arm.tcp", each only when the lab has it
// (else none); a --marker, --tracked or --pose the lab lacks is refused with the names it has
// (TaskEnv::PoseNames). meta.json's actors carry their render models (ClipRecording). Every value
// of the outputs of each marker's command (GoalScalarNames, e.g. goal.goal[0..7], goal.reach_count)
// is recorded as a --scalar too, for goal layers that read the goal's state (a turn's axis and
// angle, its reach count).
//
// A marker or a tracked pose is any name TaskEnv::PoseFromBase knows: a registry arm's "arm.tcp",
// a task object or a component's pose output; "SLOT:NAME" names a pose in the base frame of a
// lab's slot robot (see LabConfig::slots), e.g. "left:left.arm.tcp". The episode results compare
// each tracked pose with the marker in its place: an episode is within when every pair is, and its
// error is the largest pair's (null without tracked poses).
//
// OUT_DIR gets the config the clip ran, resolved.superdex_lab, and its run file, run.json (see
// WriteRunConfig), and meta.json (actors, markers, gravity, control rate, stride, per-episode
// results), mesh_<i>.bin per actor (int32 node and triangle counts, float32 local positions, int32
// triangles), poses.bin (float32 [frames][actors][7]: x y z qx qy qz qw in the world) and
// markers.bin (float32 [frames][markers][3]: positions in the world), with marker_poses.bin and
// tracked_poses.bin (float32 [frames][markers or tracked][7]: their full poses in the world, e.g.
// for an end effector drawn at its goal). A frame is taken at each
// reset and every `stride` control steps after it, or with --substeps every N physics steps. The
// episodes are [first, first + episodes), as superdex_eval's --first and --episodes, each with its
// own startup DR: like an evaluation, a lab with startup DR entries gets an env built for each
// episode (the meshes stay those of the first episode's env; where a later episode's surfaces
// differ, e.g. by a size DR, the clip warns and meta.json's "meshesFrom" names them).
//
// --period S sets every command's period (`periodS` [S, S]) and --seconds T the episodes' length,
// for one long rollout through several goals without resets (a play clip).
//
// --tasks, --actuators and --physics-hz are superdex_eval's: the episodes replay an eval's held-out
// tasks on the robot's controller at its rate. --globals is superdex_eval's too: the globals start
// at the lab's eval values, or with "default" where training starts (see ApplyGlobals). The clip
// prints its variant and globals, and meta.json and run.json record them. --variant defaults to
// train, the lab as written, as superdex_eval's, superdex_lab_cli's and superdex_record_episodes'
// do; pass --variant eval for the eval variant.
// --bank BANK.superdex_framebank --bank-episode E --frame F starts every episode at that frame of
// the bank (TaskEnv's restoring Reset; a lab without reset events keeps the frame as banked).

#include <superdex_lab/clip_recording.h>
#include <superdex_lab/component.h>
#include <superdex_lab/eval_runner.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/math/pose.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/run_config.h>
#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_recorder/frame_bank.h>

#include <superdex_robotics/scene/bot_scene.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace superdex::lab;

namespace {

/* Writes `count` values of `data` to the viewer layer `out` as raw bytes. */
template <typename T>
void Write(std::ofstream& out, T const* data, std::size_t count) {
  out.write(reinterpret_cast<char const*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

mochi::TransformRT WorldPose(TaskEnv const& env, std::string const& name) {
  std::size_t const colon = name.find(':');
  if (colon == std::string::npos) {
    return env.WorldFromBase() * env.PoseFromBase(name, mochi::ErrorAssert{});
  }
  mochi::TransformRT const worldFromBase =
      env.WorldFromBase(std::string_view{name}.substr(0, colon), mochi::ErrorAssert{});
  return worldFromBase * env.PoseFromBase(name.substr(colon + 1), mochi::ErrorAssert{});
}

/* `pose` as 7 float32 values (x y z qx qy qz qw) on `out`. */
void WritePose(std::ofstream& out, mochi::TransformRT const& pose) {
  mochi::Real3 const t = pose.GetTranslation();
  mochi::Vec4r const q = pose.GetRotation().data;
  float const values[7] = {
      static_cast<float>(t[0]),
      static_cast<float>(t[1]),
      static_cast<float>(t[2]),
      static_cast<float>(q[0]),
      static_cast<float>(q[1]),
      static_cast<float>(q[2]),
      static_cast<float>(q[3])};
  Write(out, values, 7);
}

mochi::Real3 WorldPosition(TaskEnv const& env, std::string const& name) {
  return WorldPose(env, name).GetTranslation();
}

double Distance(mochi::Real3 const& a, mochi::Real3 const& b) {
  double d = 0.0;
  for (int k = 0; k < 3; ++k) {
    d += (a[k] - b[k]) * (a[k] - b[k]);
  }
  return std::sqrt(d);
}

picojson::value Number(double value) {
  return picojson::value{value};
}

} // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view{argv[1]} == "--list-kinds") {
    mochi::SetLogCallback(
        [](mochi::LogChannel /*channel*/, char const* message, char const* file, int line) {
          std::fprintf(stderr, "%s(%d): %s\n", file, line, message);
        });
    LabKinds kinds;
    RegisterStandardKinds(kinds);
    std::cout << KindNamesText(kinds) << '\n';
    return 0;
  }
  if (argc < 4) {
    std::cerr
        << "usage: superdex_clip LAB POLICY OUT_DIR [--variant V] [--globals eval|default] [--seed S] "
           "[--episodes N] [--first E] "
           "[--stride K] [--substeps N] [--period S] [--seconds T] [--marker POSE]... "
           "[--tracked POSE]... [--within M] [--tasks TASKS] [--actuators lab|explicit|robot] "
           "[--physics-hz HZ] [--revision REV]\n"
           "   or: superdex_clip --list-kinds\n";
    return 2;
  }
  std::string const lab = argv[1];
  std::string const policyPath = argv[2];
  std::filesystem::path const out = argv[3];
  std::string variant = kTrainVariant;
  std::string globals = kGlobalsEval;
  uint64_t seed = 0;
  int episodes = 4;
  int64_t first = 0;
  int stride = 2;
  std::vector<std::string> markers;
  std::vector<std::string> tracked;
  // --pose NAME / --scalar NAME: per-frame world poses (any PoseFromBase name) and component
  // output scalars ("<instance>.<output>", or "<instance>.<output>[i]" for value i of a wider
  // output; a malformed [i], or one beyond the output's values, refuses the run), for viewer
  // layers (extra_poses.bin, scalars.bin).
  std::vector<std::string> extraPoses;
  std::vector<std::string> scalars;
  double within = 0.05;
  std::string bankPath;
  int64_t bankEpisode = 0;
  int64_t bankFrame = 0;
  int substeps = 0;
  double period = 0.0;
  double seconds = 0.0;
  std::string tasks;
  std::string actuators = "lab";
  int physicsHz = 0;
  std::string revision;
  for (int i = 4; i + 1 < argc; i += 2) {
    std::string const flag = argv[i];
    std::string const value = argv[i + 1];
    if (flag == "--variant") {
      variant = value;
    } else if (flag == "--globals") {
      globals = value;
    } else if (flag == "--seed") {
      seed = std::strtoull(value.c_str(), nullptr, 10);
    } else if (flag == "--episodes") {
      episodes = std::atoi(value.c_str());
    } else if (flag == "--first") {
      first = std::strtoll(value.c_str(), nullptr, 10);
    } else if (flag == "--stride") {
      stride = std::atoi(value.c_str());
    } else if (flag == "--substeps") {
      substeps = std::atoi(value.c_str());
    } else if (flag == "--period") {
      period = std::strtod(value.c_str(), nullptr);
    } else if (flag == "--seconds") {
      seconds = std::strtod(value.c_str(), nullptr);
    } else if (flag == "--marker") {
      markers.push_back(value);
    } else if (flag == "--tracked") {
      tracked.push_back(value);
    } else if (flag == "--pose") {
      extraPoses.push_back(value);
    } else if (flag == "--scalar") {
      scalars.push_back(value);
    } else if (flag == "--within") {
      within = std::strtod(value.c_str(), nullptr);
    } else if (flag == "--tasks") {
      tasks = value;
    } else if (flag == "--actuators") {
      actuators = value;
    } else if (flag == "--physics-hz") {
      physicsHz = std::atoi(value.c_str());
    } else if (flag == "--revision") {
      revision = value;
    } else if (flag == "--bank") {
      bankPath = value;
    } else if (flag == "--bank-episode") {
      bankEpisode = std::strtoll(value.c_str(), nullptr, 10);
    } else if (flag == "--frame") {
      bankFrame = std::strtoll(value.c_str(), nullptr, 10);
    } else {
      std::cerr << "unknown flag " << flag << "\n";
      return 2;
    }
  }
  LabConfig config;
  std::string error;
  if (!LoadLabFile(lab, variant, config, error)) {
    std::cerr << error << "\n";
    return 1;
  }
  if (!ApplyGlobals(globals, config)) {
    std::cerr << "--globals: eval or default\n";
    return 2;
  }
  std::cerr << "superdex_clip: " << lab << ", variant " << variant << ", globals at their "
            << globals << " values\n";
  config.seed = seed;
  if (!tasks.empty()) {
    int64_t rows = 0;
    if (!UseEvalTasks(config, tasks, rows, error)) {
      std::cerr << error << "\n";
      return 1;
    }
  }
  if (actuators != "lab" && actuators != "explicit" && actuators != "robot") {
    std::cerr << "--actuators: lab, explicit or robot\n";
    return 2;
  }
  for (auto& [slot, bot] : config.slots) {
    if (actuators == "robot") {
      bot.actuatorMode = "explicit";
    } else if (actuators == "explicit") {
      bot.explicitActuators = true;
    }
  }
  if (physicsHz > 0) {
    config.physicsHz = physicsHz;
  }
  if (seconds > 0.0) {
    config.maxSteps = static_cast<int>(std::lround(seconds * config.controlHz));
  }
  if (period > 0.0) {
    for (CommandSpec& command : config.commands) {
      picojson::value params;
      std::string parseError;
      picojson::parse(params, command.params.begin(), command.params.end(), &parseError);
      if (!parseError.empty() || !params.is<picojson::object>()) {
        std::cerr << "command " << command.name << ": params are not a JSON object\n";
        return 1;
      }
      params.get<picojson::object>()["periodS"] =
          picojson::value{picojson::array{Number(period), Number(period)}};
      command.params = params.serialize();
    }
  }
  std::unique_ptr<MlpPolicy> const policy = MlpPolicy::Load(policyPath, error);
  if (!policy) {
    std::cerr << error << "\n";
    return 1;
  }
  std::filesystem::create_directories(out);
  LabKinds kinds;
  RegisterStandardKinds(kinds);
  mochi::Context* const context = mochi::CreateContext(0);
  {
    std::unique_ptr<TaskEnv> env =
        TaskEnv::Create(context, config, kinds, first, mochi::ErrorAssert{});
    {
      mochi::Error status;
      WriteRunConfig(
          (out / "").string(),
          WithImplicitBinds(config, env->ImplicitTerminations(), env->AppliedDefaults()),
          RunProvenance(
              {.program = "superdex_clip",
               .argv = {argv, argv + argc},
               .variant = variant,
               .policy = policyPath,
               .first = first,
               .episodes = episodes,
               .revision = revision,
               .globalsFrom = globals},
              config,
              false,
              status),
          status);
      if (!status.IsOK()) {
        std::cerr << out.string() << ": " << status.GetDescription() << "\n";
        return 1;
      }
    }
    mochi::Scene* scene = env->Bots().GetScene();
    std::shared_ptr<superdex::recorder::FrameBank const> bank;
    if (!bankPath.empty()) {
      bank = superdex::recorder::LoadFrameBank(bankPath, mochi::ErrorAssert{});
    }
    auto const reset = [&](int64_t episode) {
      if (bank) {
        env->Reset(episode, *bank, bankEpisode, bankFrame, mochi::ErrorAssert{});
      } else {
        env->Reset(episode, mochi::ErrorAssert{});
      }
    };
    reset(first);
    std::vector<std::string> const known = env->PoseNames();
    auto const knows = [&](std::string const& name) {
      std::size_t const colon = name.find(':');
      if (colon != std::string::npos) {
        mochi::Error slot;
        (void)env->WorldFromBase(std::string_view{name}.substr(0, colon), slot);
        if (!slot.IsOK()) {
          return false;
        }
      }
      std::string const pose = colon == std::string::npos ? name : name.substr(colon + 1);
      return std::binary_search(known.begin(), known.end(), pose);
    };
    if (markers.empty()) {
      auto const [marker, object] = DefaultGoalPoses(config.commands, knows);
      if (!marker.empty()) {
        markers.push_back(marker);
        if (tracked.empty() && !object.empty()) {
          tracked.push_back(object);
        }
        std::cout << "no --marker: drawing the lab's goal " << marker
                  << (object.empty() ? "" : ", tracked " + object) << "\n";
      }
    }
    if (std::string const problem = ResolveClipPoses(knows, markers, tracked, extraPoses);
        !problem.empty()) {
      std::cerr << problem << "; the lab's poses:";
      for (std::string const& name : known) {
        std::cerr << " " << name;
      }
      std::cerr << "\n";
      env.reset();
      mochi::DestroyContext(context);
      return 2;
    }
    std::vector<ClipScalar> parsedScalars;
    Outputs const& declared = env->ComponentOutputs();
    {
      std::vector<std::pair<std::string, std::size_t>> outputs;
      for (int slot = 0; slot < declared.Size(); ++slot) {
        outputs.emplace_back(declared.Name(slot), declared.Read(slot).size());
      }
      std::size_t const given = scalars.size();
      for (std::string const& name : GoalScalarNames(markers, config.commands, outputs)) {
        if (std::find(scalars.begin(), scalars.end(), name) == scalars.end()) {
          scalars.push_back(name);
        }
      }
      if (scalars.size() > given) {
        std::cout << "recording the goal command's " << scalars.size() - given
                  << " output values as scalars\n";
      }
    }
    auto const width = [&declared](std::string const& output) -> std::optional<std::size_t> {
      int const slot = declared.Find(output);
      return slot < 0 ? std::nullopt : std::optional<std::size_t>{declared.Read(slot).size()};
    };
    for (std::string const& name : scalars) {
      ClipScalar scalar;
      if (std::string const problem = ResolveClipScalar(name, width, scalar); !problem.empty()) {
        std::cerr << problem << "; the lab's outputs:";
        for (int slot = 0; slot < declared.Size(); ++slot) {
          std::cerr << " " << declared.Name(slot) << "[" << declared.Read(slot).size() << "]";
        }
        std::cerr << "\n";
        env.reset();
        mochi::DestroyContext(context);
        return 2;
      }
      parsedScalars.push_back(scalar);
    }
    ClipRecording recording{env->Bots(), out};
    std::ofstream extraOut{out / "extra_poses.bin", std::ios::binary};
    std::ofstream scalarOut{out / "scalars.bin", std::ios::binary};
    std::ofstream markerPoses{out / "marker_poses.bin", std::ios::binary};
    std::ofstream trackedPoses{out / "tracked_poses.bin", std::ios::binary};
    auto const capture = [&] {
      for (std::string const& name : extraPoses) {
        mochi::TransformRT const world =
            env->WorldFromBase() * env->PoseFromBase(name, mochi::ErrorAssert{});
        mochi::Real3 const t = world.GetTranslation();
        mochi::Vec4r const q = world.GetRotation().data;
        float const row[7] = {
            static_cast<float>(t[0]),
            static_cast<float>(t[1]),
            static_cast<float>(t[2]),
            static_cast<float>(q[0]),
            static_cast<float>(q[1]),
            static_cast<float>(q[2]),
            static_cast<float>(q[3])};
        Write(extraOut, row, 7);
      }
      for (ClipScalar const& scalar : parsedScalars) {
        Outputs const& outputs = env->ComponentOutputs();
        int const slot = outputs.Find(scalar.output);
        float const value = slot >= 0 && scalar.index < outputs.Read(slot).size()
            ? outputs.Read(slot)[scalar.index]
            : 0.0f;
        Write(scalarOut, &value, 1);
      }
      std::vector<mochi::Real3> positions;
      for (std::string const& marker : markers) {
        mochi::TransformRT const pose = WorldPose(*env, marker);
        positions.push_back(pose.GetTranslation());
        WritePose(markerPoses, pose);
      }
      for (std::string const& name : tracked) {
        WritePose(trackedPoses, WorldPose(*env, name));
      }
      recording.Capture(positions);
    };
    // With --substeps N, a frame after every Nth physics step since the reset (physicsHz / N a
    // second); a decision's last physics step is captured after the env's Step, in the world the
    // decision leaves, unless the step ended the episode as non-finite. Each reset after the first
    // is step 0 of that cadence: a frame of its own before the episode's first frame.
    int const envPhysicsHz = env->Spec().physicsHz;
    int const decisionSubsteps =
        static_cast<int>(std::lround(env->Spec().controlDt * envPhysicsHz));
    int64_t tick = 0;
    int substep = 0;
    bool stepping = false;
    bool captureAfterStep = false;
    mochi::CallbackHandle clipCallback;
    int const hz = substeps > 0 ? envPhysicsHz / substeps : 0;
    if (substeps > 0 && hz == 0) {
      std::cerr << "--substeps is more than the " << envPhysicsHz << " physics steps a second\n";
      return 2;
    }
    // Registers the capture callback on the env's scene, again when an episode rebuilds the env.
    auto const addClipCallback = [&] {
      if (substeps > 0) {
        clipCallback =
            scene->RegisterPostStepCallback("superdex_clip", [&, hz](mochi::StepInfo const&) {
              // Only the decisions' physics steps, not a reset's settling.
              if (!stepping) {
                return;
              }
              ++tick;
              ++substep;
              if (hz < envPhysicsHz && tick * hz / envPhysicsHz == (tick - 1) * hz / envPhysicsHz) {
                return;
              }
              if (substep < decisionSubsteps) {
                capture();
              } else {
                captureAfterStep = true;
              }
            });
      }
    };
    addClipCallback();
    auto const trackedErrors = [&] {
      std::vector<double> errors;
      for (std::size_t i = 0; i < tracked.size(); ++i) {
        errors.push_back(
            Distance(WorldPosition(*env, tracked[i]), WorldPosition(*env, markers[i])));
      }
      return errors;
    };
    auto const trackedError = [&] {
      std::vector<double> const errors = trackedErrors();
      return *std::max_element(errors.begin(), errors.end());
    };
    std::vector<float> observation(env->Spec().observation.Dim());
    std::vector<float> action(env->Spec().action.Dim());
    std::vector<float> scratch;
    picojson::array results;
    for (int e = 0; e < episodes; ++e) {
      if (e > 0) {
        if (env->Spec().carriesEpisodeState) {
          if (substeps > 0) {
            scene->CancelCallback(clipCallback);
          }
          env.reset();
          env = TaskEnv::Create(context, config, kinds, first + e, mochi::ErrorAssert{});
          scene = env->Bots().GetScene();
          if (!recording.Rebind(*scene)) {
            std::cerr << "episode " << first + e << ": the rebuilt scene's actors differ\n";
            return 1;
          }
          addClipCallback();
        }
        reset(first + e);
        if (substeps > 0) {
          capture();
        }
      }
      tick = 0;
      int const firstFrame = recording.Frames();
      capture();
      int firstWithin = -1;
      std::vector<float> rewardTerms(env->Spec().rewards.size()),
          metricTerms(env->Spec().metrics.size()), curriculumTerms(env->Spec().curricula.size());
      std::vector<std::vector<double>> metricSteps(metricTerms.size());
      while (!env->Done()) {
        env->WriteObservation({observation.data(), observation.size()}, mochi::ErrorAssert{});
        policy->Infer(
            {observation.data(), observation.size()},
            {action.data(), action.size()},
            scratch,
            mochi::ErrorAssert{});
        substep = 0;
        stepping = true;
        env->Step({action.data(), action.size()}, mochi::ErrorAssert{});
        stepping = false;
        if (captureAfterStep && env->Result().outcome != TaskOutcome::NonFinite) {
          capture();
        }
        captureAfterStep = false;
        env->WriteTerms(rewardTerms, metricTerms, curriculumTerms, mochi::ErrorAssert{});
        for (std::size_t m = 0; m < metricTerms.size(); ++m) {
          metricSteps[m].push_back(metricTerms[m]);
        }
        if (firstWithin < 0 && !tracked.empty() && trackedError() < within) {
          firstWithin = env->Result().steps;
        }
        if (substeps == 0 && (env->Result().steps % stride == 0 || env->Done())) {
          capture();
        }
      }
      picojson::object result;
      result["episode"] = Number(static_cast<double>(first + e));
      result["firstFrame"] = Number(firstFrame);
      result["frames"] = Number(recording.Frames() - firstFrame);
      result["steps"] = Number(env->Result().steps);
      result["outcome"] = Number(static_cast<double>(env->Result().outcome));
      result["failure"] = picojson::value{env->Result().failure};
      result["finalError"] = tracked.empty() ? picojson::value{} : Number(trackedError());
      picojson::array finalErrors;
      for (double const finalError : trackedErrors()) {
        finalErrors.push_back(Number(finalError));
      }
      result["finalErrors"] = picojson::value{finalErrors};
      result["firstWithinStep"] = Number(firstWithin);
      picojson::object metricsByStep;
      for (std::size_t m = 0; m < metricSteps.size(); ++m) {
        picojson::array values;
        for (double const v : metricSteps[m]) {
          values.push_back(Number(v));
        }
        metricsByStep[env->Spec().metrics[m]] = picojson::value{values};
      }
      result["metricsByStep"] = picojson::value{metricsByStep};
      results.emplace_back(result);
    }
    if (substeps > 0) {
      scene->CancelCallback(clipCallback);
    }
    extraOut.close();
    scalarOut.close();
    picojson::array poseNames;
    for (std::string const& name : extraPoses) {
      poseNames.emplace_back(name);
    }
    picojson::array scalarNames;
    for (std::string const& name : scalars) {
      scalarNames.emplace_back(name);
    }
    picojson::array markerNames;
    for (std::string const& marker : markers) {
      markerNames.emplace_back(marker);
    }
    picojson::array trackedNames;
    for (std::string const& name : tracked) {
      trackedNames.emplace_back(name);
    }
    mochi::Real3 const gravity = scene->GetGravity();
    picojson::object meta;
    meta["markers"] = picojson::value{markerNames};
    meta["extraPoses"] = picojson::value{poseNames};
    meta["scalars"] = picojson::value{scalarNames};
    meta["tracked"] = picojson::value{trackedNames};
    meta["within"] = Number(within);
    meta["episodes"] = picojson::value{results};
    meta["controlHz"] = Number(config.controlHz);
    meta["stride"] = Number(stride);
    meta["fps"] = Number(
        substeps > 0 ? static_cast<double>(env->Spec().physicsHz) / substeps
                     : static_cast<double>(config.controlHz) / stride);
    meta["seed"] = Number(static_cast<double>(seed));
    meta["variant"] = picojson::value{variant};
    meta["globals"] = picojson::value{globals};
    meta["gravity"] = picojson::value{
        picojson::array{Number(gravity[0]), Number(gravity[1]), Number(gravity[2])}};
    meta["physicsHz"] = Number(static_cast<double>(env->Spec().physicsHz));
    meta["actuators"] = picojson::value{actuators};
    meta["tasks"] = picojson::value{tasks};
    if (std::vector<std::string> const& stale = recording.StaleMeshes(); !stale.empty()) {
      picojson::array staleNames;
      std::string listed;
      for (std::string const& name : stale) {
        staleNames.emplace_back(name);
        listed += (listed.empty() ? "" : ", ") + name;
      }
      picojson::object meshesFrom;
      meshesFrom["episode"] = Number(static_cast<double>(first));
      meshesFrom["differLater"] = picojson::value{staleNames};
      meta["meshesFrom"] = picojson::value{meshesFrom};
      std::cerr << "superdex_clip: warning: the clip draws every episode with episode " << first
                << "'s meshes, but a later episode's startup DR changes the surface of " << listed
                << " (meta.json meshesFrom); record one episode per clip to see each as it ran\n";
    }
    int const frames = recording.Frames();
    markerPoses.close();
    trackedPoses.close();
    recording.Finish(meta);
    std::cout << out.string() << ": " << recording.Actors() << " actors, " << frames << " frames\n";
  }
  mochi::DestroyContext(context);
  return 0;
}
