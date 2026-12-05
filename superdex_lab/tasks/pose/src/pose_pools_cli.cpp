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

// superdex_pose_pools' command line (RunPosePools), for the executable and superdex_lab_py: builds
// a robot's start and goal pools for pose-reaching tasks (PolicyIK's source sets and splits), from
// a lab file's scene and arm.
//
//   superdex_pose_pools LAB.superdex_lab OUT_DIR [--n 200000] [--seed 1] [--eval 4120]
//       [--audit 50] [--depth 0.001] [--table table] [--controller arm] [--threads N]
//
// Runs on --threads workers of Mochi's task scheduler (default: every logical processor), each
// with its own env. Every draw comes from its own random stream and is placed alone, and the
// results are gathered in draw order, so the files are byte-identical for any --threads.
//
// Draws --n arm configurations uniformly over the joint limits (configuration i from stream
// (seed, i), so the pools rebuild bit for bit), places each kinematically in the lab's scene
// (ArmPoser) and labels it. Then derives the workspace from the farthest valid TCP radius and the
// table top, splits the valid rows (PoolSplits) and checks the splits for leaks. OUT_DIR gets, for
// the lab's stem S:
// - S_source.pose_pool: every configuration, 17 columns: 7 joints, the TCP pose (x y z qx qy qz
//   qw, w >= 0, arm base frame), scene_contact, self_collision, in_workspace (0 or 1);
// - S_starts.pose_pool (7 joints) and S_goals.pose_pool (7: the TCP pose), the train splits;
// - S_eval_tasks.pose_pool, 21 columns: the eval start's joints, the eval goal's pose and joints;
// - S_audit_{labelled,valid}/: superdex_clip recordings (one frame per row, a marker at the TCP)
//   of --audit labelled and valid rows, for tools/clips/make_clip.py.
// Each header names the lab, seed, counts, label rates and workspace. A last check reloads the eval
// tasks and puts the arm at 1,000 eval goals' joints: the TCP must match the stored pose. Prints
// one JSON summary line with the files' FNV-1a hashes.
//
// With --bank above_table --z-high Z, builds an above-table goal bank instead (S_above_table_v1_*):
// goal TCP positions uniform over the table's footprint (--footprint x0,x1,y0,y1 in the arm base
// frame) outside the 0.15 m keep-out around the base, from 5 cm above the table's top to Z, each
// with a uniformly random orientation. A goal is kept only when a damped least-squares IK from up
// to
// --restarts random seeds reaches it with every joint at least --margin inside its limits and the
// placement free of scene contact and self collision; there is no radius rule. --goals train goals,
// then --eval held-out eval tasks from their own streams; starts (--starts train, --eval eval) are
// joint-uniform inside the margin and collision free. Writes
// S_above_table_v1_{goals,goals_joints,starts,eval_tasks}.pose_pool.
//
// With --bank above_table_ztop, finds Z instead: --ztop-draws goals drawn as above, with z up to
// 5 cm above the highest collision-free TCP of --n joint-uniform configurations, go through the
// same test, and the highest kept z is the highest IK-feasible TCP z over the table. Prints one
// JSON line. Both modes take --shard; the z-top of a sharded scan is the largest of its shards'.
//
// With --bank above_table, --shards K builds every shard of --shard k,K in one process and writes
// what concatenating their files in shard order, then truncating each to its count, gives: one set
// of files without the shard suffix, whose header has the shards' counts summed, "shards" and
// "sharding" in place of "shard", and every fractional number in its shortest round-trip form.
// The release pools were built so, with --shards 16.
//
// With --bank obstacle_spheres_v1 (obstacle reach O1), builds an obstacle bank instead
// (S_obstacle_spheres_v1_{train,eval}.pose_pool, 30 columns: start joints, goal TCP pose as
// above_table_v1's goals, then 4 x obstacle center x y z and active, arm base frame; inactive
// spheres sit at the park position). Each entry: a margin start, an above-table goal, 1-4 of the
// spheres (radii 0.04/0.06/0.08/0.10 m) across the straight TCP segment between them; kept when
// start and goal are at least 2 cm from every sphere, the straight joint-space segment touches one,
// and RRT-Connect finds a joint path at least 5 mm clear. Clearance comes from the joint_qp
// filter's own collision rows on --geometry (recorded with --geometry-sha256 in the header);
// planner paths go to S_obstacle_spheres_v1_{train,eval}_paths.jsonl.
//
// Exits 0 on success, 1 on failure and 2 for bad flags.

#include <superdex_lab/tasks/pose_pools_cli.h>

#include "pose_pool_builder.h"

#include <superdex_lab/clip_recording.h>
#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/tasks/lift.h>
#include <superdex_lab/tasks/pose.h>
#include <superdex_lab/tasks/pose_pool.h>
#include <superdex_lab/tasks/reach.h>
#include <superdex_lab/tasks/reorient.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <superdex/control/joint_qp.h>
#include <superdex/control/status.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_physics/mochi_physics.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

/* The above_table bank's random stream (seed, salt, index, step): with step 0, PoolStreamState. */
uint64_t BankStreamState(uint64_t seed, uint64_t salt, int64_t index, int64_t step = 0) {
  uint64_t state = seed ^ salt;
  state ^= superdex::robotics::SplitMix64(state) + static_cast<uint64_t>(index);
  state ^= superdex::robotics::SplitMix64(state) + static_cast<uint64_t>(step);
  return state;
}

constexpr uint64_t kJointSalt = 0x6a6f696e74ull;
constexpr uint64_t kGoalSalt = 0x676f616c31ull;
constexpr uint64_t kEvalGoalSalt = 0x6576676f616cull;
constexpr uint64_t kStartSalt = 0x7374617274ull;
constexpr uint64_t kEvalStartSalt = 0x65767374617274ull;
constexpr uint64_t kIkSeedSalt = 0x696b73656564ull;
constexpr uint64_t kZTopSalt = 0x7a746f70ull;

picojson::value Number(double value) {
  return picojson::value{value};
}

/* `value` as JSON: whole numbers as picojson writes them, others in Python's repr (the shortest
   digits that read back to it, in fixed notation for exponents -4 to 15). */
std::string ShortNumber(double value) {
  double whole = 0.0;
  if (std::abs(value) < 9007199254740992.0 && std::modf(value, &whole) == 0.0) {
    return picojson::value{value}.serialize();
  }
  char text[40];
  std::to_chars_result const written =
      std::to_chars(text, text + sizeof(text), value, std::chars_format::scientific);
  std::string const scientific(text, written.ptr);
  std::size_t const e = scientific.find('e');
  int const exponent = std::atoi(scientific.c_str() + e + 1);
  bool const negative = scientific[0] == '-';
  std::string digits;
  for (std::size_t i = negative ? 1 : 0; i < e; ++i) {
    if (scientific[i] != '.') {
      digits += scientific[i];
    }
  }
  std::string out = negative ? "-" : "";
  if (exponent < -4 || exponent >= 16) {
    char power[8];
    std::snprintf(power, sizeof(power), "e%c%02d", exponent < 0 ? '-' : '+', std::abs(exponent));
    out += digits.substr(0, 1) + (digits.size() > 1 ? "." + digits.substr(1) : "") + power;
  } else if (exponent < 0) {
    out += "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') + digits;
  } else {
    std::size_t const point = static_cast<std::size_t>(exponent) + 1;
    digits.resize(std::max(digits.size(), point), '0');
    std::string const fraction = digits.substr(point);
    out += digits.substr(0, point) + "." + (fraction.empty() ? "0" : fraction);
  }
  return out;
}

/* `value` serialized as picojson does (sorted keys, no spaces), numbers as ShortNumber. */
std::string ShortJson(picojson::value const& value) {
  if (value.is<double>()) {
    return ShortNumber(value.get<double>());
  }
  std::string out;
  if (value.is<picojson::array>()) {
    for (picojson::value const& item : value.get<picojson::array>()) {
      out += (out.empty() ? "[" : ",") + ShortJson(item);
    }
    return out.empty() ? "[]" : out + "]";
  }
  if (value.is<picojson::object>()) {
    for (auto const& [key, item] : value.get<picojson::object>()) {
      out += (out.empty() ? "{" : ",") + picojson::value{key}.serialize() + ":" + ShortJson(item);
    }
    return out.empty() ? "{}" : out + "}";
  }
  return value.serialize();
}

/* WritePosePool with the header as ShortJson: the file's FNV-1a hash, empty on failure. */
std::string WriteShortPosePool(std::string const& path, PosePool const& pool, std::string& error) {
  picojson::object header = pool.header;
  header["format"] = picojson::value{"superdex_pose_pool/1"};
  header["columns"] = Number(pool.columns);
  header["rows"] = Number(pool.Rows());
  std::string bytes = ShortJson(picojson::value{header}) + "\n";
  std::size_t const offset = bytes.size();
  bytes.resize(offset + pool.values.size() * sizeof(float));
  std::copy_n(
      reinterpret_cast<char const*>(pool.values.data()),
      pool.values.size() * sizeof(float),
      bytes.begin() + static_cast<std::ptrdiff_t>(offset));
  std::ofstream file{path, std::ios::binary};
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  file.close();
  if (!file) {
    error = "cannot write pose pool " + path;
    return {};
  }
  return Fnv1a64Hex({bytes.data(), bytes.size()});
}

using Clock = std::chrono::steady_clock;

/* Logs how long `count` draws of `what` took since `start`, and their rate. */
void LogRate(std::string const& what, int64_t count, Clock::time_point start) {
  double const seconds = std::chrono::duration<double>(Clock::now() - start).count();
  std::fprintf(
      stderr,
      "superdex_pose_pools: %s: %lld draws in %.2f s (%.0f/s)\n",
      what.c_str(),
      static_cast<long long>(count),
      seconds,
      static_cast<double>(count) / std::max(seconds, 1e-9));
}

struct Row {
  std::vector<float> joints;
  std::array<float, 7> pose{};
  bool scene = false;
  bool self = false;
  bool inWorkspace = false;
  std::string contact;

  [[nodiscard]] bool Valid() const {
    return !scene && !self;
  }
};

/* `rows`, each `columns` wide, as a pool. */
PosePool Pool(picojson::object header, int columns, std::vector<std::vector<float>> const& rows) {
  PosePool pool;
  pool.header = std::move(header);
  pool.columns = columns;
  for (std::vector<float> const& row : rows) {
    pool.values.insert(pool.values.end(), row.begin(), row.end());
  }
  return pool;
}

/* The pose `p` as 7 floats with w >= 0. */
std::array<float, 7> Canonical(mochi::TransformRT const& p) {
  mochi::Real3 const t = p.GetTranslation();
  mochi::Quaternion const q = p.GetRotation();
  float const sign = q.data[3] < 0 ? -1.0f : 1.0f;
  return {
      static_cast<float>(t[0]),
      static_cast<float>(t[1]),
      static_cast<float>(t[2]),
      sign * static_cast<float>(q.data[0]),
      sign * static_cast<float>(q.data[1]),
      sign * static_cast<float>(q.data[2]),
      sign * static_cast<float>(q.data[3])};
}

/* Records `rows` of `all` as one frame each, a marker at the TCP. */
void Audit(
    TaskEnv& env,
    ArmPoser& poser,
    std::vector<Row> const& all,
    std::vector<int> const& rows,
    std::filesystem::path const& out,
    std::string const& variant) {
  ClipRecording recording{env.PhysicsScene(), out};
  picojson::array episodes;
  for (int const i : rows) {
    std::vector<mochi::real> const q(all[i].joints.begin(), all[i].joints.end());
    ArmPlacement const placed = poser.Place({q.data(), q.size()}, mochi::ErrorAssert{});
    mochi::Real3 const tcp = (env.WorldFromBase() * placed.tcp).GetTranslation();
    picojson::object episode;
    episode["episode"] = Number(i);
    episode["firstFrame"] = Number(recording.Frames());
    episode["frames"] = Number(1);
    episode["steps"] = Number(0);
    episode["outcome"] = Number(0);
    episode["failure"] = picojson::value{placed.contact};
    episode["finalError"] = Number(0);
    episode["finalErrors"] = picojson::value{picojson::array{Number(0)}};
    episode["firstWithinStep"] = Number(-1);
    episodes.emplace_back(episode);
    recording.Capture({tcp});
  }
  mochi::Real3 const gravity = env.PhysicsScene().GetGravity();
  picojson::object meta;
  meta["markers"] = picojson::value{picojson::array{picojson::value{"tcp"}}};
  meta["tracked"] = picojson::value{picojson::array{picojson::value{"tcp"}}};
  meta["within"] = Number(0.05);
  meta["episodes"] = picojson::value{episodes};
  meta["controlHz"] = Number(1);
  meta["stride"] = Number(1);
  meta["fps"] = Number(1);
  meta["seed"] = Number(0);
  meta["variant"] = picojson::value{variant};
  meta["gravity"] =
      picojson::value{picojson::array{Number(gravity[0]), Number(gravity[1]), Number(gravity[2])}};
  recording.Finish(meta);
}

int Run(
    std::string const& lab,
    std::filesystem::path const& out,
    int n,
    uint64_t seed,
    int evalCount,
    int auditCount,
    double depth,
    std::string const& table,
    std::string const& controller,
    int threads) {
  constexpr char const* kVariant = "play";
  LabConfig config;
  std::string error;
  if (!LoadLabFile(lab, kVariant, config, error)) {
    std::cerr << error << "\n";
    return 1;
  }
  std::string const stem = std::filesystem::path{lab}.stem().string();
  std::filesystem::create_directories(out);
  mochi::Context* const context = mochi::CreateContext(threads - 1);
  MOCHI_DEFER(mochi::DestroyContext(context));
  int status = 0;
  {
    LabKinds kinds;
    RegisterCoreKinds(kinds);
    RegisterLiftKinds(kinds);
    RegisterPoseKinds(kinds);
    RegisterReorientKinds(kinds);
    RegisterReachKinds(kinds);
    kinds.Register(&RegisterLabControllers);
    std::unique_ptr<PoserPool> const pool =
        PoserPool::Create(context, config, kinds, controller, table, depth, threads, error);
    if (pool == nullptr) {
      std::cerr << error << "\n";
      return 1;
    }
    ArmPoser* const poser = &pool->Poser(0);
    TaskEnv* const env = &poser->Env();
    std::vector<std::array<double, 2>> const& limits = poser->Limits();
    std::vector<Row> rows(n);
    int scene = 0;
    int self = 0;
    double reach = 0.0;
    Clock::time_point const started = Clock::now();
    pool->Run(n, 16, [&](ArmPoser& worker, int64_t i) {
      uint64_t state = PoolStreamState(seed, kJointSalt, i);
      Row& row = rows[i];
      std::vector<mochi::real> q(limits.size());
      for (std::size_t j = 0; j < limits.size(); ++j) {
        row.joints.push_back(
            static_cast<float>(superdex::robotics::Uniform(state, limits[j][0], limits[j][1])));
        q[j] = row.joints.back();
      }
      ArmPlacement const placed = worker.Place({q.data(), q.size()}, mochi::ErrorAssert{});
      row.pose = Canonical(placed.tcp);
      row.scene = placed.sceneContact;
      row.self = placed.selfCollision;
      row.contact = placed.contact;
    });
    LogRate(stem + " configurations", n, started);
    for (Row const& row : rows) {
      scene += row.scene ? 1 : 0;
      self += row.self ? 1 : 0;
      if (row.Valid()) {
        reach = std::max<double>(reach, std::hypot(row.pose[0], row.pose[1]));
      }
    }
    PoolWorkspace const workspace = PoolWorkspace::Derive(poser->TableTop(), reach);
    std::vector<bool> valid(n);
    std::vector<bool> inWorkspace(n);
    for (int i = 0; i < n; ++i) {
      rows[i].inWorkspace = workspace.Contains({rows[i].pose[0], rows[i].pose[1], rows[i].pose[2]});
      valid[i] = rows[i].Valid();
      inWorkspace[i] = rows[i].inWorkspace;
    }
    PoolSplits const splits = PoolSplits::Make(valid, inWorkspace, evalCount, seed);

    // Leaks: no configuration in both an eval and a train split; no train goal within the strict
    // tolerance of an eval goal.
    std::set<std::vector<float>> evalJoints;
    for (std::vector<int> const* split : {&splits.evalGoals, &splits.evalStarts}) {
      for (int const i : *split) {
        evalJoints.insert(rows[i].joints);
      }
    }
    int shared = 0;
    for (int const i : splits.trainStarts) {
      shared += evalJoints.count(rows[i].joints) > 0 ? 1 : 0;
    }
    std::vector<std::array<float, 7>> trainGoals;
    std::vector<std::array<float, 7>> evalGoals;
    for (int const i : splits.trainGoals) {
      trainGoals.push_back(rows[i].pose);
    }
    for (int const i : splits.evalGoals) {
      evalGoals.push_back(rows[i].pose);
    }
    int const nearCount = NearEvalGoals(trainGoals, evalGoals, 0.001, 0.2);

    picojson::object header;
    header["lab"] = picojson::value{std::filesystem::path{lab}.filename().string()};
    header["controller"] = picojson::value{controller};
    header["seed"] = Number(static_cast<double>(seed));
    header["sampled"] = Number(n);
    header["labelDepthM"] = Number(depth);
    header["sceneContact"] = Number(scene);
    header["selfCollision"] = Number(self);
    header["valid"] = Number(static_cast<double>(std::count(valid.begin(), valid.end(), true)));
    picojson::object w;
    w["reachM"] = Number(workspace.reach);
    w["radiusM"] = Number(workspace.radius);
    w["keepOutM"] = Number(workspace.keepOut);
    w["zLowM"] = Number(workspace.zLow);
    w["zHighM"] = Number(workspace.zHigh);
    w["tableTopM"] = Number(poser->TableTop());
    header["workspace"] = picojson::value{w};
    picojson::object counts;
    counts["evalGoals"] = Number(static_cast<double>(splits.evalGoals.size()));
    counts["evalStarts"] = Number(static_cast<double>(splits.evalStarts.size()));
    counts["trainStarts"] = Number(static_cast<double>(splits.trainStarts.size()));
    counts["trainGoals"] = Number(static_cast<double>(splits.trainGoals.size()));
    counts["sharedConfigurations"] = Number(shared);
    counts["trainGoalsNearEval"] = Number(nearCount);
    header["splits"] = picojson::value{counts};

    std::vector<std::vector<float>> source;
    std::vector<std::vector<float>> starts;
    std::vector<std::vector<float>> goals;
    std::vector<std::vector<float>> tasks;
    for (Row const& r : rows) {
      std::vector<float> v = r.joints;
      v.insert(v.end(), r.pose.begin(), r.pose.end());
      v.push_back(r.scene ? 1.0f : 0.0f);
      v.push_back(r.self ? 1.0f : 0.0f);
      v.push_back(r.inWorkspace ? 1.0f : 0.0f);
      source.push_back(std::move(v));
    }
    for (int const i : splits.trainStarts) {
      starts.push_back(rows[i].joints);
    }
    for (int const i : splits.trainGoals) {
      goals.emplace_back(rows[i].pose.begin(), rows[i].pose.end());
    }
    std::size_t const taskCount = std::min(splits.evalStarts.size(), splits.evalGoals.size());
    for (std::size_t t = 0; t < taskCount; ++t) {
      Row const& start = rows[splits.evalStarts[t]];
      Row const& goal = rows[splits.evalGoals[t]];
      std::vector<float> v = start.joints;
      v.insert(v.end(), goal.pose.begin(), goal.pose.end());
      v.insert(v.end(), goal.joints.begin(), goal.joints.end());
      tasks.push_back(std::move(v));
    }
    int const joints = static_cast<int>(limits.size());
    picojson::object files;
    auto const write = [&](std::string const& name,
                           std::string const& content,
                           int columns,
                           std::vector<std::vector<float>> const& data) {
      picojson::object h = header;
      h["content"] = picojson::value{content};
      std::string const path = (out / (stem + "_" + name + ".pose_pool")).string();
      std::string const hash = WritePosePool(path, Pool(h, columns, data), error);
      if (hash.empty()) {
        std::cerr << error << "\n";
        status = 1;
      }
      files[name] = picojson::value{hash};
    };
    write(
        "source",
        "joints, TCP pose (x y z qx qy qz qw), scene_contact, self_collision, in_workspace",
        joints + 10,
        source);
    write("starts", "train start joints", joints, starts);
    write("goals", "train goal TCP poses (x y z qx qy qz qw)", 7, goals);
    write(
        "eval_tasks",
        "eval start joints, eval goal TCP pose, eval goal joints",
        2 * joints + 7,
        tasks);

    // FK consistency: the stored goal poses against the env's TCP at the stored goal joints.
    std::shared_ptr<PosePool const> const reloaded = LoadPosePool(
        (out / (stem + "_eval_tasks.pose_pool")).string(),
        files["eval_tasks"].to_str(),
        2 * joints + 7,
        error);
    double worstM = 0.0;
    double worstRad = 0.0;
    int const checked = reloaded != nullptr ? std::min(1000, reloaded->Rows()) : 0;
    for (int t = 0; t < checked; ++t) {
      mochi::Span<float const> const row = reloaded->Row(t);
      std::vector<mochi::real> const goalJoints(row.begin() + joints + 7, row.end());
      ArmPlacement const placed =
          poser->Place({goalJoints.data(), goalJoints.size()}, mochi::ErrorAssert{});
      std::array<float, 7> const now = Canonical(placed.tcp);
      worstM = std::max(
          worstM,
          std::hypot(
              double{now[0]} - row[joints],
              double{now[1]} - row[joints + 1],
              double{now[2]} - row[joints + 2]));
      worstRad = std::max(worstRad, QuatAngle(now.data() + 3, row.data() + joints + 3));
    }

    // The first rows of each kind: half scene contacts, then self collisions to fill.
    std::vector<int> labelled;
    std::vector<int> clear;
    for (int i = 0; i < n; ++i) {
      if (rows[i].scene && static_cast<int>(labelled.size()) < auditCount / 2) {
        labelled.push_back(i);
      }
      if (rows[i].Valid() && static_cast<int>(clear.size()) < auditCount) {
        clear.push_back(i);
      }
    }
    for (int i = 0; i < n && static_cast<int>(labelled.size()) < auditCount; ++i) {
      if (rows[i].self && !rows[i].scene) {
        labelled.push_back(i);
      }
    }
    Audit(*env, *poser, rows, labelled, out / (stem + "_audit_labelled"), kVariant);
    Audit(*env, *poser, rows, clear, out / (stem + "_audit_valid"), kVariant);

    picojson::object summary = header;
    summary["files"] = picojson::value{files};
    summary["fkCheckedRows"] = Number(checked);
    summary["fkWorstM"] = Number(worstM);
    summary["fkWorstDeg"] = Number(worstRad * 180.0 / std::numbers::pi);
    summary["auditLabelled"] = Number(static_cast<double>(labelled.size()));
    summary["auditValid"] = Number(static_cast<double>(clear.size()));
    std::cout << picojson::value{summary}.serialize() << "\n";
    if (shared > 0 || nearCount > 0 || checked == 0 || worstM > 1e-6 || worstRad > 1e-5) {
      std::cerr << "a check failed: shared " << shared << ", near " << nearCount << ", FK "
                << worstM << " m / " << worstRad << " rad over " << checked << " rows\n";
      status = 1;
    }
  }
  return status;
}

/* An above-table bank's rules: the footprint box and heights (arm base frame), the keep-out
   radius around the base, and the joint margin. */
struct BankRules {
  std::array<double, 4> footprint{};
  double zLow = 0.0;
  double zHigh = 0.0;
  double keepOut = 0.0;
  double margin = 0.0;
  int restarts = 0;
  /// Draws i with i % shards == shard only (one process's share of a sharded build).
  int shard = 0;
  int shards = 1;
};

using Quat = std::array<double, 4>;

Quat Multiply(Quat const& a, Quat const& b) {
  return {
      a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
      a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
      a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
      a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
}

/* The TCP pose (x y z qx qy qz qw, base frame) with the arm set kinematically at `q`. */
std::array<double, 7>
TcpAt(TaskEnv& env, std::string const& controller, std::vector<double> const& q) {
  std::vector<mochi::real> const joints(q.begin(), q.end());
  env.PoseJoints(controller, {joints.data(), joints.size()}, mochi::ErrorAssert{});
  mochi::TransformRT const p = env.PoseFromBase("arm.tcp", mochi::ErrorAssert{});
  mochi::Real3 const t = p.GetTranslation();
  mochi::Quaternion const r = p.GetRotation();
  return {t[0], t[1], t[2], r.data[0], r.data[1], r.data[2], r.data[3]};
}

/* The error from `now` to `goal`: the position difference, then the rotation vector of
   goal * now^-1 (base frame). */
std::array<double, 6> PoseError(
    std::array<double, 7> const& goal,
    std::array<double, 7> const& now) {
  Quat d = Multiply({goal[3], goal[4], goal[5], goal[6]}, {-now[3], -now[4], -now[5], now[6]});
  if (d[3] < 0) {
    d = {-d[0], -d[1], -d[2], -d[3]};
  }
  double const s = std::hypot(d[0], d[1], d[2]);
  double const k = s > 1e-12 ? 2.0 * std::atan2(s, d[3]) / s : 2.0;
  return {goal[0] - now[0], goal[1] - now[1], goal[2] - now[2], k * d[0], k * d[1], k * d[2]};
}

/* Solves (A + lambda^2 I) x = b for the symmetric 6 x 6 A by Gaussian elimination. */
std::array<double, 6> Solve6(std::array<std::array<double, 6>, 6> a, std::array<double, 6> b) {
  for (int c = 0; c < 6; ++c) {
    int pivot = c;
    for (int r = c + 1; r < 6; ++r) {
      pivot = std::abs(a[r][c]) > std::abs(a[pivot][c]) ? r : pivot;
    }
    std::swap(a[c], a[pivot]);
    std::swap(b[c], b[pivot]);
    for (int r = c + 1; r < 6; ++r) {
      double const f = a[r][c] / a[c][c];
      for (int k = c; k < 6; ++k) {
        a[r][k] -= f * a[c][k];
      }
      b[r] -= f * b[c];
    }
  }
  std::array<double, 6> x{};
  for (int r = 5; r >= 0; --r) {
    double v = b[r];
    for (int k = r + 1; k < 6; ++k) {
      v -= a[r][k] * x[k];
    }
    x[r] = v / a[r][r];
  }
  return x;
}

/* Damped least-squares IK from `q` toward `goal`, every iterate projected into [lo, hi] (the
   limits less the margin); central-difference Jacobian. True once within 0.1 mm and 1 mrad. */
bool SolveIk(
    TaskEnv& env,
    std::string const& controller,
    std::array<double, 7> const& goal,
    std::vector<double> const& lo,
    std::vector<double> const& hi,
    std::vector<double>& q) {
  constexpr int kIterations = 80;
  constexpr double kStep = 1e-3;
  constexpr double kDamping = 0.02;
  constexpr double kMaxStep = 0.4;
  std::size_t const n = q.size();
  std::vector<std::array<double, 6>> jacobian(n);
  for (int it = 0; it < kIterations; ++it) {
    std::array<double, 6> const e = PoseError(goal, TcpAt(env, controller, q));
    if (std::hypot(e[0], e[1], e[2]) < 1e-4 && std::hypot(e[3], e[4], e[5]) < 1e-3) {
      return true;
    }
    for (std::size_t j = 0; j < n; ++j) {
      std::vector<double> plus = q;
      std::vector<double> minus = q;
      plus[j] += kStep;
      minus[j] -= kStep;
      std::array<double, 7> const a = TcpAt(env, controller, plus);
      std::array<double, 6> const da = PoseError(a, TcpAt(env, controller, minus));
      for (int r = 0; r < 6; ++r) {
        jacobian[j][r] = da[r] / (2.0 * kStep);
      }
    }
    std::array<std::array<double, 6>, 6> m{};
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 6; ++c) {
        for (std::size_t j = 0; j < n; ++j) {
          m[r][c] += jacobian[j][r] * jacobian[j][c];
        }
      }
      m[r][r] += kDamping * kDamping;
    }
    std::array<double, 6> const y = Solve6(m, e);
    std::vector<double> step(n);
    double norm = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      for (int r = 0; r < 6; ++r) {
        step[j] += jacobian[j][r] * y[r];
      }
      norm = std::max(norm, std::abs(step[j]));
    }
    double const scale = norm > kMaxStep ? kMaxStep / norm : 1.0;
    for (std::size_t j = 0; j < n; ++j) {
      q[j] = std::clamp(q[j] + scale * step[j], lo[j], hi[j]);
    }
  }
  return false;
}

struct BankCounts {
  int draws = 0;
  int outsideWorkspace = 0;
  int unreached = 0;
  int collided = 0;
  int kept = 0;

  void Add(BankCounts const& other) {
    draws += other.draws;
    outsideWorkspace += other.outsideWorkspace;
    unreached += other.unreached;
    collided += other.collided;
    kept += other.kept;
  }
};

/* Draw i of stream `salt`, a goal over the footprint between rules.zLow and rules.zHigh with a
   uniform orientation, put through the bank's test; on a keep, `row` is 7 joints then the TCP. */
void TryGoal(
    TaskEnv& env,
    ArmPoser& poser,
    std::string const& controller,
    BankRules const& rules,
    uint64_t seed,
    uint64_t salt,
    int64_t i,
    BankCounts& counts,
    std::vector<float>& row) {
  std::vector<std::array<double, 2>> const& limits = poser.Limits();
  std::vector<double> lo;
  std::vector<double> hi;
  for (std::array<double, 2> const& l : limits) {
    lo.push_back(l[0] + rules.margin);
    hi.push_back(l[1] - rules.margin);
  }
  row.clear();
  uint64_t state = BankStreamState(seed, salt, i);
  double const x = superdex::robotics::Uniform(state, rules.footprint[0], rules.footprint[1]);
  double const y = superdex::robotics::Uniform(state, rules.footprint[2], rules.footprint[3]);
  double const z = superdex::robotics::Uniform(state, rules.zLow, rules.zHigh);
  Quat const r = superdex::robotics::UniformQuat(state);
  ++counts.draws;
  if (std::hypot(x, y) < rules.keepOut) {
    ++counts.outsideWorkspace;
    return;
  }
  std::array<double, 7> const goal{x, y, z, r[0], r[1], r[2], r[3]};
  bool reached = false;
  std::vector<double> q(limits.size());
  for (int s = 0; s < rules.restarts && row.empty(); ++s) {
    uint64_t seedState = BankStreamState(seed, kIkSeedSalt ^ salt, i, s);
    for (std::size_t j = 0; j < q.size(); ++j) {
      q[j] = superdex::robotics::Uniform(seedState, lo[j], hi[j]);
    }
    if (!SolveIk(env, controller, goal, lo, hi, q)) {
      continue;
    }
    reached = true;
    std::vector<mochi::real> const joints(q.begin(), q.end());
    ArmPlacement const placed = poser.Place({joints.data(), joints.size()}, mochi::ErrorAssert{});
    if (!placed.sceneContact && !placed.selfCollision) {
      row.assign(q.begin(), q.end());
      std::array<float, 7> const pose = Canonical(placed.tcp);
      row.insert(row.end(), pose.begin(), pose.end());
    }
  }
  counts.unreached += reached ? 0 : 1;
  counts.collided += reached && row.empty() ? 1 : 0;
  counts.kept += row.empty() ? 0 : 1;
}

/// Draws per requested row before a stream stops short: a footprint or margin that keeps almost
/// nothing fails rather than drawing forever.
constexpr int64_t kMaxDrawsPerRow = 1000;

/* Why a draw keeps no row (PoolDraw::reason), as BankCounts counts it. */
enum DrawReason : int { kKept = 0, kInsideKeepOut, kUnreached, kCollided };

/* TryGoal's draw i of stream `salt` on its own: the kept row, or why there is none. */
PoolDraw Goal(
    ArmPoser& poser,
    std::string const& controller,
    BankRules const& rules,
    uint64_t seed,
    uint64_t salt,
    int64_t i) {
  BankCounts counts;
  PoolDraw draw;
  TryGoal(poser.Env(), poser, controller, rules, seed, salt, i, counts, draw.row);
  draw.reason = counts.outsideWorkspace > 0 ? kInsideKeepOut
      : counts.unreached > 0                ? kUnreached
      : counts.collided > 0                 ? kCollided
                                            : kKept;
  return draw;
}

/* Draw i of stream `salt`, a start joint-uniform inside the margin, kept when collision free. */
PoolDraw Start(ArmPoser& poser, BankRules const& rules, uint64_t seed, uint64_t salt, int64_t i) {
  std::vector<std::array<double, 2>> const& limits = poser.Limits();
  std::vector<mochi::real> q(limits.size());
  uint64_t state = BankStreamState(seed, salt, i);
  for (std::size_t j = 0; j < limits.size(); ++j) {
    q[j] = static_cast<mochi::real>(superdex::robotics::Uniform(
        state, limits[j][0] + rules.margin, limits[j][1] - rules.margin));
  }
  PoolDraw draw;
  ArmPlacement const placed = poser.Place({q.data(), q.size()}, mochi::ErrorAssert{});
  if (!placed.sceneContact && !placed.selfCollision) {
    draw.row.assign(q.begin(), q.end());
  } else {
    draw.reason = kCollided;
  }
  return draw;
}

/* The counts of `draws`, as TryGoal counts its draws. */
BankCounts Tally(std::vector<PoolDraw> const& draws) {
  BankCounts counts;
  for (PoolDraw const& draw : draws) {
    counts.Add(
        {.draws = 1,
         .outsideWorkspace = draw.reason == kInsideKeepOut ? 1 : 0,
         .unreached = draw.reason == kUnreached ? 1 : 0,
         .collided = draw.reason == kCollided ? 1 : 0,
         .kept = draw.row.empty() ? 0 : 1});
  }
  return counts;
}

int RunAboveTable(
    std::string const& lab,
    std::filesystem::path const& out,
    int n,
    uint64_t seed,
    int evalCount,
    int goalCount,
    int startCount,
    double depth,
    std::string const& table,
    std::string const& controller,
    BankRules rules,
    bool zTopScan,
    double zHigh,
    int zTopDraws,
    bool allShards,
    int threads) {
  constexpr char const* kVariant = "play";
  constexpr char const* kBank = "above_table_v1";
  LabConfig config;
  std::string error;
  if (!LoadLabFile(lab, kVariant, config, error)) {
    std::cerr << error << "\n";
    return 1;
  }
  std::string const stem = std::filesystem::path{lab}.stem().string() + "_" + kBank +
      (rules.shards > 1 && !allShards
           ? "_shard" + std::to_string(rules.shard) + "of" + std::to_string(rules.shards)
           : "");
  // A shard keeps its share of each count; the merge concatenates the shards in order.
  auto const share = [&rules](int count) { return (count + rules.shards - 1) / rules.shards; };
  std::vector<int> shards;
  for (int k = allShards ? 0 : rules.shard; k < (allShards ? rules.shards : rules.shard + 1); ++k) {
    shards.push_back(k);
  }
  std::filesystem::create_directories(out);
  mochi::Context* const context = mochi::CreateContext(threads - 1);
  MOCHI_DEFER(mochi::DestroyContext(context));
  int status = 0;
  {
    LabKinds kinds;
    RegisterCoreKinds(kinds);
    RegisterLiftKinds(kinds);
    RegisterPoseKinds(kinds);
    RegisterReorientKinds(kinds);
    RegisterReachKinds(kinds);
    kinds.Register(&RegisterLabControllers);
    std::unique_ptr<PoserPool> const pool =
        PoserPool::Create(context, config, kinds, controller, table, depth, threads, error);
    if (pool == nullptr) {
      std::cerr << error << "\n";
      return 1;
    }
    ArmPoser* const poser = &pool->Poser(0);
    // The workspace as superdex_pose_pools derives it, from the same joint-uniform draws, and the
    // highest collision-free TCP among them.
    std::vector<std::array<double, 2>> const& limits = poser->Limits();
    std::vector<std::array<float, 7>> poses(n);
    std::vector<char> clear(n, 0);
    Clock::time_point const started = Clock::now();
    pool->Run(n, 16, [&](ArmPoser& worker, int64_t i) {
      uint64_t state = BankStreamState(seed, kJointSalt, i);
      std::vector<mochi::real> q(limits.size());
      for (std::size_t j = 0; j < limits.size(); ++j) {
        q[j] = static_cast<float>(superdex::robotics::Uniform(state, limits[j][0], limits[j][1]));
      }
      ArmPlacement const placed = worker.Place({q.data(), q.size()}, mochi::ErrorAssert{});
      clear[i] = !placed.sceneContact && !placed.selfCollision ? 1 : 0;
      poses[i] = Canonical(placed.tcp);
    });
    LogRate("workspace", n, started);
    double reach = 0.0;
    double highest = -1e9;
    for (int i = 0; i < n; ++i) {
      if (clear[i] != 0) {
        reach = std::max<double>(reach, std::hypot(poses[i][0], poses[i][1]));
        highest = std::max<double>(highest, poses[i][2]);
      }
    }
    PoolWorkspace const workspace = PoolWorkspace::Derive(poser->TableTop(), reach);
    rules.zLow = workspace.zLow;
    rules.keepOut = workspace.keepOut;
    int const joints = static_cast<int>(limits.size());
    if (zTopScan) {
      rules.zHigh = highest + 0.05;
      int64_t const count =
          rules.shard < zTopDraws ? (zTopDraws - rules.shard + rules.shards - 1) / rules.shards : 0;
      std::vector<PoolDraw> draws(count);
      Clock::time_point const scanned = Clock::now();
      pool->Run(count, 1, [&](ArmPoser& worker, int64_t d) {
        draws[d] = Goal(worker, controller, rules, seed, kZTopSalt, rules.shard + d * rules.shards);
      });
      LogRate("z-top goals", count, scanned);
      BankCounts const counts = Tally(draws);
      double top = -1e9;
      std::vector<int> bands(
          static_cast<std::size_t>(std::ceil((rules.zHigh - rules.zLow) / 0.05)));
      for (PoolDraw const& draw : draws) {
        if (!draw.row.empty()) {
          double const z = draw.row[static_cast<std::size_t>(joints) + 2];
          top = std::max(top, z);
          ++bands[std::min(
              bands.size() - 1, static_cast<std::size_t>(std::max(0.0, (z - rules.zLow) / 0.05)))];
        }
      }
      picojson::object o;
      o["lab"] = picojson::value{std::filesystem::path{lab}.filename().string()};
      o["bank"] = picojson::value{"above_table_ztop"};
      o["seed"] = Number(static_cast<double>(seed));
      o["shard"] = Number(rules.shard);
      o["shards"] = Number(rules.shards);
      o["jointMarginRad"] = Number(rules.margin);
      o["ikRestarts"] = Number(rules.restarts);
      o["tableTopM"] = Number(poser->TableTop());
      o["keepOutM"] = Number(rules.keepOut);
      o["zLowM"] = Number(rules.zLow);
      o["zScanHighM"] = Number(rules.zHigh);
      o["highestJointUniformTcpM"] = Number(highest);
      o["draws"] = Number(counts.draws);
      o["insideKeepOut"] = Number(counts.outsideWorkspace);
      o["kept"] = Number(counts.kept);
      o["zTopM"] = Number(top);
      picojson::array keptPerBand;
      for (int const b : bands) {
        keptPerBand.push_back(Number(b));
      }
      o["keptPer5cmFromZLow"] = picojson::value{keptPerBand};
      std::cout << picojson::value{o}.serialize() << "\n";
      status = counts.kept > 0 ? 0 : 1;
    } else {
      rules.zHigh = zHigh;

      // The streams of every shard built here, run together: train goals, eval goals, train
      // starts and eval starts, each shard keeping its share of the count. Each kind's rows are
      // its shards' in order, truncated to the count, and its counts their sum.
      constexpr std::array<uint64_t, 4> kSalts{
          kGoalSalt, kEvalGoalSalt, kStartSalt, kEvalStartSalt};
      std::array<int, 4> const wanted{goalCount, evalCount, startCount, evalCount};
      std::vector<DrawStream> streams;
      for (int const count : wanted) {
        for (std::size_t k = 0; k < shards.size(); ++k) {
          streams.push_back({.count = share(count), .budget = kMaxDrawsPerRow * share(count)});
        }
      }
      Clock::time_point const drawn = Clock::now();
      std::vector<std::vector<PoolDraw>> const draws =
          RunStreams(*pool, streams, 1, [&](ArmPoser& worker, int s, int64_t d) {
            std::size_t const kind = s / shards.size();
            int64_t const i = shards[s % shards.size()] + d * rules.shards;
            return kind < 2 ? Goal(worker, controller, rules, seed, kSalts[kind], i)
                            : Start(worker, rules, seed, kSalts[kind], i);
          });
      std::array<std::vector<std::vector<float>>, 4> rows;
      std::array<BankCounts, 4> tallies;
      bool complete = true;
      for (std::size_t s = 0; s < streams.size(); ++s) {
        BankCounts const shard = Tally(draws[s]);
        complete = complete && shard.kept == streams[s].count;
        tallies[s / shards.size()].Add(shard);
        for (PoolDraw const& draw : draws[s]) {
          if (!draw.row.empty()) {
            rows[s / shards.size()].push_back(draw.row);
          }
        }
      }
      for (std::size_t kind = 0; kind < rows.size(); ++kind) {
        rows[kind].resize(std::min<std::size_t>(rows[kind].size(), wanted[kind]));
      }
      int64_t const total =
          tallies[0].draws + tallies[1].draws + tallies[2].draws + tallies[3].draws;
      LogRate("goals and starts", total, drawn);
      std::vector<std::vector<float>> const& goals = rows[0];
      std::vector<std::vector<float>> const& evalGoals = rows[1];
      std::vector<std::vector<float>> const& starts = rows[2];
      std::vector<std::vector<float>> const& evalStarts = rows[3];
      BankCounts const& trainCounts = tallies[0];
      BankCounts const& evalCounts = tallies[1];
      int const startDraws = tallies[2].draws;
      int const evalStartDraws = tallies[3].draws;
      if (!complete) {
        auto const target = [&](int count) { return allShards ? count : share(count); };
        std::cerr << "above_table: the footprint and margin keep too few draws: " << goals.size()
                  << " / " << target(goalCount) << " goals, " << evalGoals.size() << " / "
                  << target(evalCount) << " eval goals, " << starts.size() << " / "
                  << target(startCount) << " starts, " << evalStarts.size() << " / "
                  << target(evalCount) << " eval starts kept within " << kMaxDrawsPerRow
                  << " draws per row\n";
        return 1;
      }

      std::vector<std::array<float, 7>> trainPoses;
      std::vector<std::array<float, 7>> evalPoses;
      std::vector<std::vector<float>> goalRows;
      std::vector<std::vector<float>> goalJointRows;
      for (std::vector<float> const& row : goals) {
        std::array<float, 7> pose{};
        std::copy(row.begin() + joints, row.end(), pose.begin());
        trainPoses.push_back(pose);
        goalRows.emplace_back(pose.begin(), pose.end());
        goalJointRows.emplace_back(row.begin(), row.begin() + joints);
      }
      std::vector<std::vector<float>> tasks;
      for (std::size_t t = 0; t < evalGoals.size(); ++t) {
        std::array<float, 7> pose{};
        std::copy(evalGoals[t].begin() + joints, evalGoals[t].end(), pose.begin());
        evalPoses.push_back(pose);
        std::vector<float> v = evalStarts[t];
        v.insert(v.end(), pose.begin(), pose.end());
        v.insert(v.end(), evalGoals[t].begin(), evalGoals[t].begin() + joints);
        tasks.push_back(std::move(v));
      }
      int const nearCount = NearEvalGoals(trainPoses, evalPoses, 0.001, 0.2);

      auto const countsJson = [](BankCounts const& c) {
        picojson::object o;
        o["draws"] = Number(c.draws);
        o["insideKeepOut"] = Number(c.outsideWorkspace);
        o["unreached"] = Number(c.unreached);
        o["collided"] = Number(c.collided);
        o["kept"] = Number(c.kept);
        o["keepRateOutsideKeepOut"] =
            Number(static_cast<double>(c.kept) / std::max(1, c.draws - c.outsideWorkspace));
        return picojson::value{o};
      };
      picojson::object header;
      header["lab"] = picojson::value{std::filesystem::path{lab}.filename().string()};
      header["bank"] = picojson::value{kBank};
      header["controller"] = picojson::value{controller};
      header["seed"] = Number(static_cast<double>(seed));
      header["labelDepthM"] = Number(depth);
      header["jointMarginRad"] = Number(rules.margin);
      header["ikRestarts"] = Number(rules.restarts);
      if (allShards) {
        header["sharding"] = picojson::value{
            "draw i of each stream in shard i % shards; shards concatenated in order, then "
            "truncated"};
      } else {
        header["shard"] = Number(rules.shard);
      }
      header["shards"] = Number(rules.shards);
      picojson::array footprint;
      for (double const f : rules.footprint) {
        footprint.push_back(Number(f));
      }
      header["footprintXYM"] = picojson::value{footprint};
      picojson::object w;
      w["reachM"] = Number(workspace.reach);
      w["radiusRule"] = picojson::value{"none: every goal over the footprint goes to the IK test"};
      w["keepOutM"] = Number(rules.keepOut);
      w["zLowM"] = Number(rules.zLow);
      w["zHighM"] = Number(rules.zHigh);
      w["zHighRule"] =
          picojson::value{"the highest IK-feasible TCP z over the table (--bank above_table_ztop)"};
      w["tableTopM"] = Number(poser->TableTop());
      w["reachSampled"] = Number(n);
      header["workspace"] = picojson::value{w};
      header["trainGoals"] = countsJson(trainCounts);
      header["evalGoals"] = countsJson(evalCounts);
      picojson::object s;
      s["trainStarts"] = Number(static_cast<double>(starts.size()));
      s["trainStartDraws"] = Number(startDraws);
      s["evalStarts"] = Number(static_cast<double>(evalStarts.size()));
      s["evalStartDraws"] = Number(evalStartDraws);
      s["trainGoalsNearEval"] = Number(nearCount);
      header["splits"] = picojson::value{s};

      picojson::object files;
      auto const write = [&](std::string const& name,
                             std::string const& content,
                             int columns,
                             std::vector<std::vector<float>> const& data) {
        picojson::object h = header;
        h["content"] = picojson::value{content};
        std::string const path = (out / (stem + "_" + name + ".pose_pool")).string();
        std::string const hash = allShards ? WriteShortPosePool(path, Pool(h, columns, data), error)
                                           : WritePosePool(path, Pool(h, columns, data), error);
        if (hash.empty()) {
          std::cerr << error << "\n";
          status = 1;
        }
        files[name] = picojson::value{hash};
      };
      write("goals", "train goal TCP poses (x y z qx qy qz qw)", 7, goalRows);
      write("goals_joints", "the joints of each train goal, row for row", joints, goalJointRows);
      write("starts", "train start joints", joints, starts);
      write(
          "eval_tasks",
          "eval start joints, eval goal TCP pose, eval goal joints",
          2 * joints + 7,
          tasks);

      picojson::object summary = header;
      summary["files"] = picojson::value{files};
      std::cout << picojson::value{summary}.serialize() << "\n";
      if (nearCount > 0) {
        std::cerr << "a check failed: " << nearCount << " train goals near an eval goal\n";
        status = 1;
      }
    }
  }
  return status;
}

// ---- Obstacle reach O1: --bank obstacle_spheres_v1 ----------------------------------------------

constexpr uint64_t kObstacleSalt = 0x6f62737431ull;
constexpr uint64_t kObstacleEvalSalt = 0x65766f627374ull;
constexpr int kObstacleSlots = 4;
constexpr std::array<double, kObstacleSlots> kObstacleRadii{0.04, 0.06, 0.08, 0.10};
constexpr std::array<double, 3> kParkPosition{0.0, 0.0, -5.0};

struct ObstacleSphere {
  std::array<double, 3> center = kParkPosition;
  bool active = false;
};
using ObstacleSet = std::array<ObstacleSphere, kObstacleSlots>;

/* The smallest signed distance (m) over the geometry's obstacle pairs with the arm set at `q` and
   the obstacle bodies at `spheres` (parked ones at kParkPosition). Supplied by the filter's own
   collision rows (TaskEnv::ArmJointQp()->CollisionDistances); infinity when none is wired. */
using ClearanceFn =
    std::function<double(TaskEnv& env, std::vector<double> const& q, ObstacleSet const& spheres)>;

struct ObstacleRules {
  BankRules bank;
  double startClearance = 0.02;
  double goalClearance = 0.02;
  double pathClearance = 0.005;
  double edgeStep = 0.02;
  int rrtIterations = 4000;
  int shortcuts = 60;
};

struct ObstacleCounts {
  int draws = 0;
  int startRejected = 0;
  int goalRejected = 0;
  int placementRejected = 0;
  int startTooClose = 0;
  int goalTooClose = 0;
  int notBlocked = 0;
  int noPath = 0;
  /* Draws dropped because a clearance query failed; they count in no rejection reason. */
  int clearanceErrors = 0;
  int kept = 0;
  std::array<int, kObstacleSlots + 1> activeCounts{};
  double pathLengthSum = 0.0;
  int waypointSum = 0;
};

/* Whether the arm at `q` is free of the table and itself (Mochi contact, as the goal bank checks)
   and at least `clearance` from every obstacle. */
bool FreeAt(
    TaskEnv& env,
    ArmPoser& poser,
    ClearanceFn const& clearanceAt,
    std::vector<double> const& q,
    ObstacleSet const& spheres,
    double clearance) {
  std::vector<mochi::real> const joints(q.begin(), q.end());
  ArmPlacement const placed = poser.Place({joints.data(), joints.size()}, mochi::ErrorAssert{});
  return !placed.sceneContact && !placed.selfCollision && clearanceAt(env, q, spheres) >= clearance;
}

/* A draw during which a clearance query failed counts only as a clearance error, not as the
   rejection it reached (`before`: the counts before the draw). */
void CountClearanceError(ObstacleCounts const& before, ObstacleCounts& counts) {
  counts = before;
  ++counts.draws;
  ++counts.clearanceErrors;
}

/* Whether a split kept fewer entries than asked (its draw budget ran out). */
bool TooFew(std::size_t kept, int asked) {
  return static_cast<int>(kept) < asked;
}

/* Writes `bytes` to `file`; false, with the reason on stderr, when it cannot be opened, written or
   closed. */
bool WriteFileBytes(std::string const& file, std::string const& bytes) {
  std::FILE* f = std::fopen(file.c_str(), "w");
  if (f == nullptr) {
    std::cerr << "cannot open " << file << "\n";
    return false;
  }
  bool const written = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
  if (std::fclose(f) != 0 || !written) {
    std::cerr << "cannot write " << file << "\n";
    return false;
  }
  return true;
}

double MaxNorm(std::vector<double> const& a, std::vector<double> const& b) {
  double m = 0.0;
  for (std::size_t j = 0; j < a.size(); ++j) {
    m = std::max(m, std::abs(a[j] - b[j]));
  }
  return m;
}

/* Every point of the straight joint-space segment a -> b, checked at most rules.edgeStep apart. */
bool EdgeFree(
    TaskEnv& env,
    ArmPoser& poser,
    ClearanceFn const& clearanceAt,
    std::vector<double> const& a,
    std::vector<double> const& b,
    ObstacleSet const& spheres,
    double clearance,
    double step) {
  int const n = std::max(1, static_cast<int>(std::ceil(MaxNorm(a, b) / step)));
  std::vector<double> q(a.size());
  for (int k = 1; k <= n; ++k) {
    double const t = static_cast<double>(k) / n;
    for (std::size_t j = 0; j < a.size(); ++j) {
      q[j] = a[j] + t * (b[j] - a[j]);
    }
    if (!FreeAt(env, poser, clearanceAt, q, spheres, clearance)) {
      return false;
    }
  }
  return true;
}

/* RRT-Connect between `start` and `goal` in [lo, hi], edges checked at rules.edgeStep against
   rules.pathClearance, then shortcut; the path (start first) or empty. Deterministic in `state`. */
std::vector<std::vector<double>> PlanPath(
    TaskEnv& env,
    ArmPoser& poser,
    ClearanceFn const& clearanceAt,
    std::vector<double> const& start,
    std::vector<double> const& goal,
    std::vector<double> const& lo,
    std::vector<double> const& hi,
    ObstacleSet const& spheres,
    ObstacleRules const& rules,
    uint64_t state) {
  constexpr double kExtend = 0.3;
  struct Tree {
    std::vector<std::vector<double>> nodes;
    std::vector<int> parent;
  };
  Tree a{{start}, {-1}};
  Tree b{{goal}, {-1}};
  auto const nearest = [](Tree const& t, std::vector<double> const& q) {
    int best = 0;
    double bestD = 1e300;
    for (std::size_t i = 0; i < t.nodes.size(); ++i) {
      double d = 0.0;
      for (std::size_t j = 0; j < q.size(); ++j) {
        d += (t.nodes[i][j] - q[j]) * (t.nodes[i][j] - q[j]);
      }
      if (d < bestD) {
        bestD = d;
        best = static_cast<int>(i);
      }
    }
    return best;
  };
  // Grows `t` from its nearest node toward `target` by up to kExtend; the new node's index or -1.
  auto const extend = [&](Tree& t, std::vector<double> const& target) {
    int const near = nearest(t, target);
    std::vector<double> q = target;
    double const d = MaxNorm(t.nodes[near], target);
    if (d > kExtend) {
      for (std::size_t j = 0; j < q.size(); ++j) {
        q[j] = t.nodes[near][j] + (target[j] - t.nodes[near][j]) * kExtend / d;
      }
    }
    if (!EdgeFree(
            env,
            poser,
            clearanceAt,
            t.nodes[near],
            q,
            spheres,
            rules.pathClearance,
            rules.edgeStep)) {
      return -1;
    }
    t.nodes.push_back(q);
    t.parent.push_back(near);
    return static_cast<int>(t.nodes.size()) - 1;
  };
  auto const branch = [](Tree const& t, int i) {
    std::vector<std::vector<double>> out;
    for (; i >= 0; i = t.parent[i]) {
      out.push_back(t.nodes[i]);
    }
    return out;
  };
  std::vector<std::vector<double>> path;
  bool swapped = false;
  std::vector<double> sample(start.size());
  for (int it = 0; it < rules.rrtIterations && path.empty(); ++it) {
    for (std::size_t j = 0; j < sample.size(); ++j) {
      sample[j] = superdex::robotics::Uniform(state, lo[j], hi[j]);
    }
    int const added = extend(a, sample);
    if (added >= 0) {
      // Connect: grow b toward the new node until it reaches it or is blocked.
      int reached = -1;
      for (int k = 0; k < 200; ++k) {
        int const c = extend(b, a.nodes[added]);
        if (c < 0) {
          break;
        }
        if (MaxNorm(b.nodes[c], a.nodes[added]) < 1e-9) {
          reached = c;
          break;
        }
      }
      if (reached >= 0) {
        std::vector<std::vector<double>> fromA = branch(a, added);
        std::vector<std::vector<double>> fromB = branch(b, reached);
        std::reverse(fromA.begin(), fromA.end());
        fromA.insert(fromA.end(), fromB.begin() + 1, fromB.end());
        path = std::move(fromA);
        if (swapped) {
          std::reverse(path.begin(), path.end());
        }
      }
    }
    std::swap(a, b);
    swapped = !swapped;
  }
  // Random shortcuts.
  for (int s = 0; s < rules.shortcuts && path.size() > 2; ++s) {
    auto const n = static_cast<double>(path.size());
    int i = static_cast<int>(superdex::robotics::Uniform(state, 0.0, n));
    int k = static_cast<int>(superdex::robotics::Uniform(state, 0.0, n));
    i = std::min(i, static_cast<int>(path.size()) - 1);
    k = std::min(k, static_cast<int>(path.size()) - 1);
    if (i > k) {
      std::swap(i, k);
    }
    if (k - i < 2) {
      continue;
    }
    if (EdgeFree(
            env,
            poser,
            clearanceAt,
            path[i],
            path[k],
            spheres,
            rules.pathClearance,
            rules.edgeStep)) {
      path.erase(path.begin() + i + 1, path.begin() + k);
    }
  }
  return path;
}

/* Entry i of stream `salt`: a margin start, an above-table goal (TryGoal's test), 1-4 active
   spheres placed across the straight TCP segment between them, and the checks: start and goal
   clearance, the straight joint-space segment blocked, a collision-free joint path. On a keep,
   `row` is the bank row (start joints, goal pose, 4 x center and active) and `path` the planner's
   path. */
void TryObstacleEntry(
    TaskEnv& env,
    ArmPoser& poser,
    std::string const& controller,
    ClearanceFn const& clearanceAt,
    ObstacleRules const& rules,
    uint64_t seed,
    uint64_t salt,
    int64_t i,
    ObstacleCounts& counts,
    std::vector<float>& row,
    std::vector<std::vector<double>>& path) {
  row.clear();
  path.clear();
  ++counts.draws;
  std::vector<std::array<double, 2>> const& limits = poser.Limits();
  std::vector<double> lo;
  std::vector<double> hi;
  for (std::array<double, 2> const& l : limits) {
    lo.push_back(l[0] + rules.bank.margin);
    hi.push_back(l[1] - rules.bank.margin);
  }
  ObstacleSet none;
  uint64_t state = BankStreamState(seed, salt, i);
  std::vector<double> start(limits.size());
  for (std::size_t j = 0; j < start.size(); ++j) {
    start[j] = superdex::robotics::Uniform(state, lo[j], hi[j]);
  }
  if (!FreeAt(env, poser, clearanceAt, start, none, 0.0)) {
    ++counts.startRejected;
    return;
  }
  BankCounts goalCounts;
  std::vector<float> goalRow;
  TryGoal(env, poser, controller, rules.bank, seed, salt ^ kGoalSalt, i, goalCounts, goalRow);
  if (goalRow.empty()) {
    ++counts.goalRejected;
    return;
  }
  std::size_t const joints = limits.size();
  std::vector<double> const goalJoints(
      goalRow.begin(), goalRow.begin() + static_cast<long>(joints));
  std::array<double, 3> const goalTcp{goalRow[joints], goalRow[joints + 1], goalRow[joints + 2]};
  std::array<double, 7> const startTcp = TcpAt(env, controller, start);

  // 1-4 active slots, chosen uniformly; each sphere's center on the TCP segment at u in
  // [0.25, 0.75], pushed off it by less than its radius, so the segment passes through it.
  ObstacleSet spheres;
  int const active = 1 +
      std::min(kObstacleSlots - 1,
               static_cast<int>(superdex::robotics::Uniform(state, 0.0, kObstacleSlots)));
  std::array<int, kObstacleSlots> order{0, 1, 2, 3};
  for (int k = kObstacleSlots - 1; k > 0; --k) {
    int const m = std::min(k, static_cast<int>(superdex::robotics::Uniform(state, 0.0, k + 1.0)));
    std::swap(order[k], order[m]);
  }
  for (int a = 0; a < active; ++a) {
    int const s = order[a];
    double const r = kObstacleRadii[s];
    double const u = superdex::robotics::Uniform(state, 0.25, 0.75);
    std::array<double, 3> c{};
    for (int d = 0; d < 3; ++d) {
      c[d] = startTcp[d] + u * (goalTcp[d] - startTcp[d]) +
          superdex::robotics::Uniform(state, -0.5 * r, 0.5 * r);
    }
    if (c[2] < poser.TableTop() + r + 0.01 || std::hypot(c[0], c[1]) < rules.bank.keepOut) {
      ++counts.placementRejected;
      return;
    }
    spheres[s] = {c, true};
  }
  if (!FreeAt(env, poser, clearanceAt, start, spheres, rules.startClearance)) {
    ++counts.startTooClose;
    return;
  }
  if (!FreeAt(env, poser, clearanceAt, goalJoints, spheres, rules.goalClearance)) {
    ++counts.goalTooClose;
    return;
  }
  // Blocked: some point of the straight joint-space segment touches an obstacle (the table and
  // self contact don't count here).
  bool blocked = false;
  {
    int const n =
        std::max(1, static_cast<int>(std::ceil(MaxNorm(start, goalJoints) / rules.edgeStep)));
    std::vector<double> q(joints);
    for (int k = 1; k < n && !blocked; ++k) {
      double const t = static_cast<double>(k) / n;
      for (std::size_t j = 0; j < joints; ++j) {
        q[j] = start[j] + t * (goalJoints[j] - start[j]);
      }
      blocked = clearanceAt(env, q, spheres) < 0.0;
    }
  }
  if (!blocked) {
    ++counts.notBlocked;
    return;
  }
  path = PlanPath(
      env,
      poser,
      clearanceAt,
      start,
      goalJoints,
      lo,
      hi,
      spheres,
      rules,
      BankStreamState(seed, salt ^ 0x727274ull, i));
  if (path.empty()) {
    ++counts.noPath;
    return;
  }
  row.assign(start.begin(), start.end());
  row.insert(row.end(), goalRow.begin() + static_cast<long>(joints), goalRow.end());
  for (ObstacleSphere const& s : spheres) {
    row.insert(
        row.end(),
        {static_cast<float>(s.center[0]),
         static_cast<float>(s.center[1]),
         static_cast<float>(s.center[2]),
         s.active ? 1.0f : 0.0f});
  }
  ++counts.kept;
  ++counts.activeCounts[static_cast<std::size_t>(active)];
  for (std::size_t k = 1; k < path.size(); ++k) {
    counts.pathLengthSum += std::sqrt(
        std::inner_product(
            path[k].begin(),
            path[k].end(),
            path[k - 1].begin(),
            0.0,
            std::plus<>(),
            [](double x, double y) { return (x - y) * (x - y); }));
  }
  counts.waypointSum += static_cast<int>(path.size());
}

int RunObstacleBank(
    std::string const& lab,
    std::filesystem::path const& out,
    uint64_t seed,
    int trainCount,
    int evalCount,
    double depth,
    std::string const& table,
    std::string const& controller,
    std::string const& geometry,
    std::string const& geometrySha256,
    ObstacleRules rules,
    double zHigh) {
  constexpr char const* kVariant = "play";
  constexpr char const* kBank = "obstacle_spheres_v1";
  LabConfig config;
  std::string error;
  if (!LoadLabFile(lab, kVariant, config, error)) {
    std::cerr << error << "\n";
    return 1;
  }
  // The lab's arm joint_qp filter measures clearance on --geometry; its collisionObjects (if any)
  // are dropped, since the bank places the obstacle bodies itself.
  int filters = 0;
  for (ActionFilterSpec& f : config.actionFilters) {
    if (f.kind == "joint_qp") {
      f.collisionGeometry = std::filesystem::absolute(geometry).string();
      f.collisionObjects.clear();
      ++filters;
    }
  }
  if (filters != 1) {
    std::cerr << "obstacle_spheres_v1: the lab needs exactly one joint_qp action filter, has "
              << filters << "\n";
    return 1;
  }
  std::string const stem = std::filesystem::path{lab}.stem().string() + "_" + kBank +
      (rules.bank.shards > 1
           ? "_shard" + std::to_string(rules.bank.shard) + "of" + std::to_string(rules.bank.shards)
           : "");
  auto const share = [&rules](int count) {
    return (count + rules.bank.shards - 1) / rules.bank.shards;
  };
  trainCount = share(trainCount);
  evalCount = share(evalCount);
  std::filesystem::create_directories(out);
  mochi::Context* const context = mochi::CreateContext(0);
  // Destroyed after everything built on it (declared before the env and the poser), on every exit.
  std::unique_ptr<mochi::Context, decltype(&mochi::DestroyContext)> const contextOwner{
      context, &mochi::DestroyContext};
  int status = 0;
  {
    mochi::Error built;
    LabKinds kinds;
    RegisterCoreKinds(kinds);
    RegisterLiftKinds(kinds);
    RegisterPoseKinds(kinds);
    RegisterReorientKinds(kinds);
    RegisterReachKinds(kinds);
    kinds.Register(&RegisterLabControllers);
    std::unique_ptr<TaskEnv> const env = TaskEnv::Create(context, config, kinds, built);
    if (env == nullptr) {
      std::cerr << "cannot build the env: " << built.ToString() << "\n";
      return 1;
    }
    env->Reset(0, mochi::ErrorAssert{});
    std::unique_ptr<ArmPoser> const poser = ArmPoser::Create(*env, controller, table, depth, error);
    if (poser == nullptr) {
      std::cerr << error << "\n";
      return 1;
    }
    PoolWorkspace const workspace = PoolWorkspace::Derive(poser->TableTop(), 1.0);
    rules.bank.zLow = workspace.zLow;
    rules.bank.keepOut = workspace.keepOut;
    rules.bank.zHigh = zHigh;
    // Clearance from the joint_qp filter's own collision rows: the obstacle bodies placed at the
    // spheres (parked ones at kParkPosition), the minimum over the pairs naming an obstacle.
    superdex::control::JointQp* const qp = env->ArmJointQp();
    if (qp == nullptr) {
      std::cerr << "obstacle_spheres_v1: the lab's arm has no joint_qp filter\n";
      return 1;
    }
    std::vector<int> obstaclePairs;
    std::vector<std::pair<std::string, std::string>> const pairNames = qp->CollisionPairNames();
    for (std::size_t k = 0; k < pairNames.size(); ++k) {
      if (pairNames[k].first.starts_with("obstacle_") ||
          pairNames[k].second.starts_with("obstacle_")) {
        obstaclePairs.push_back(static_cast<int>(k));
      }
    }
    std::array<int32_t, kObstacleSlots> bodies{};
    for (int i = 0; i < kObstacleSlots; ++i) {
      std::optional<int32_t> const b = qp->FindCollisionBody("obstacle_" + std::to_string(i));
      if (!b.has_value()) {
        std::cerr << "obstacle_spheres_v1: the filter's geometry has no world body obstacle_" << i
                  << "\n";
        return 1;
      }
      bodies[static_cast<std::size_t>(i)] = *b;
    }
    if (obstaclePairs.empty()) {
      std::cerr << "obstacle_spheres_v1: the filter's geometry pairs no obstacle\n";
      return 1;
    }
    std::vector<double> distances;
    // A failed query reads as a collision for the planner; `clearanceFailed` marks the draw so the
    // build drops it as a clearance error instead of a rejection.
    bool clearanceFailed = false;
    int64_t clearanceErrorsLogged = 0;
    auto const clearanceError = [&clearanceFailed, &clearanceErrorsLogged](
                                    char const* call, superdex::control::Status status) {
      clearanceFailed = true;
      if (clearanceErrorsLogged++ < 10) {
        std::cerr << "obstacle_spheres_v1: " << call
                  << " failed: " << superdex::control::ToString(status) << "\n";
      }
      return -std::numeric_limits<double>::infinity();
    };
    ClearanceFn const clearanceAt = [qp, bodies, obstaclePairs, &distances, &clearanceError](
                                        TaskEnv&,
                                        std::vector<double> const& q,
                                        ObstacleSet const& spheres) {
      for (int i = 0; i < kObstacleSlots; ++i) {
        std::array<double, 3> const& c = spheres[static_cast<std::size_t>(i)].center;
        pinocchio::SE3 const pose{Eigen::Matrix3d::Identity(), Eigen::Vector3d{c[0], c[1], c[2]}};
        superdex::control::Status const set =
            qp->SetCollisionBodyPose(bodies[static_cast<std::size_t>(i)], pose);
        if (set != superdex::control::Status::Ok) {
          return clearanceError("SetCollisionBodyPose", set);
        }
      }
      Eigen::VectorXd const joints =
          Eigen::Map<Eigen::VectorXd const>(q.data(), static_cast<Eigen::Index>(q.size()));
      superdex::control::Status const measured = qp->CollisionDistances(joints, distances);
      if (measured != superdex::control::Status::Ok) {
        return clearanceError("CollisionDistances", measured);
      }
      double m = std::numeric_limits<double>::infinity();
      for (int const k : obstaclePairs) {
        m = std::min(m, distances[static_cast<std::size_t>(k)]);
      }
      return m;
    };
    int const joints = static_cast<int>(poser->Limits().size());
    auto const build = [&](uint64_t salt,
                           int count,
                           ObstacleCounts& counts,
                           std::vector<std::vector<float>>& rows,
                           std::string& paths) {
      std::vector<float> row;
      std::vector<std::vector<double>> path;
      int64_t const budget = kMaxDrawsPerRow * std::max(1, count);
      for (int64_t i = rules.bank.shard, d = 0; static_cast<int>(rows.size()) < count && d < budget;
           i += rules.bank.shards, ++d) {
        ObstacleCounts const before = counts;
        clearanceFailed = false;
        TryObstacleEntry(
            *env, *poser, controller, clearanceAt, rules, seed, salt, i, counts, row, path);
        if (clearanceFailed) {
          CountClearanceError(before, counts);
          continue;
        }
        if (row.empty()) {
          continue;
        }
        rows.push_back(row);
        picojson::array waypoints;
        for (std::vector<double> const& q : path) {
          picojson::array v;
          for (double const x : q) {
            v.push_back(Number(x));
          }
          waypoints.push_back(picojson::value{v});
        }
        picojson::object line;
        line["row"] = Number(static_cast<double>(rows.size() - 1));
        line["draw"] = Number(static_cast<double>(i));
        line["path"] = picojson::value{waypoints};
        paths += picojson::value{line}.serialize() + "\n";
      }
    };
    ObstacleCounts trainCounts;
    ObstacleCounts evalCounts;
    std::vector<std::vector<float>> trainRows;
    std::vector<std::vector<float>> evalRows;
    std::string trainPaths;
    std::string evalPaths;
    build(kObstacleSalt, trainCount, trainCounts, trainRows, trainPaths);
    build(kObstacleEvalSalt, evalCount, evalCounts, evalRows, evalPaths);

    std::vector<std::array<float, 7>> trainPoses;
    std::vector<std::array<float, 7>> evalPoses;
    for (auto const& r : trainRows) {
      std::array<float, 7> p{};
      std::copy(r.begin() + joints, r.begin() + joints + 7, p.begin());
      trainPoses.push_back(p);
    }
    for (auto const& r : evalRows) {
      std::array<float, 7> p{};
      std::copy(r.begin() + joints, r.begin() + joints + 7, p.begin());
      evalPoses.push_back(p);
    }
    int const nearCount = NearEvalGoals(trainPoses, evalPoses, 0.001, 0.2);

    auto const countsJson = [](ObstacleCounts const& c) {
      picojson::object o;
      o["draws"] = Number(c.draws);
      o["startRejected"] = Number(c.startRejected);
      o["goalRejected"] = Number(c.goalRejected);
      o["placementRejected"] = Number(c.placementRejected);
      o["startTooClose"] = Number(c.startTooClose);
      o["goalTooClose"] = Number(c.goalTooClose);
      o["straightLineNotBlocked"] = Number(c.notBlocked);
      o["noPath"] = Number(c.noPath);
      o["clearanceErrors"] = Number(c.clearanceErrors);
      o["kept"] = Number(c.kept);
      picojson::array a;
      for (int const n : c.activeCounts) {
        a.push_back(Number(n));
      }
      o["keptByActiveCount"] = picojson::value{a};
      o["meanPathLengthRad"] = Number(c.kept > 0 ? c.pathLengthSum / c.kept : 0.0);
      o["meanWaypoints"] = Number(c.kept > 0 ? static_cast<double>(c.waypointSum) / c.kept : 0.0);
      return picojson::value{o};
    };
    // Too few entries (the draw budget ran out, or every clearance query failed): no pools.
    if (TooFew(trainRows.size(), trainCount) || TooFew(evalRows.size(), evalCount)) {
      std::cerr << "obstacle_spheres_v1: too few entries: " << trainRows.size() << " / "
                << trainCount << " train, " << evalRows.size() << " / " << evalCount
                << " eval kept within " << kMaxDrawsPerRow << " draws per row; train "
                << countsJson(trainCounts).serialize() << ", eval "
                << countsJson(evalCounts).serialize() << "\n";
      return 1;
    }
    picojson::array columns;
    for (int j = 0; j < joints; ++j) {
      columns.push_back(picojson::value{"start_q" + std::to_string(j)});
    }
    for (char const* c :
         {"goal_x", "goal_y", "goal_z", "goal_qx", "goal_qy", "goal_qz", "goal_qw"}) {
      columns.push_back(picojson::value{c});
    }
    for (int s = 0; s < kObstacleSlots; ++s) {
      for (char const* c : {"_cx", "_cy", "_cz", "_active"}) {
        columns.push_back(picojson::value{"obstacle_" + std::to_string(s) + c});
      }
    }
    picojson::array radii;
    for (double const r : kObstacleRadii) {
      radii.push_back(Number(r));
    }
    picojson::array park;
    for (double const x : kParkPosition) {
      park.push_back(Number(x));
    }
    picojson::object header;
    header["lab"] = picojson::value{std::filesystem::path{lab}.filename().string()};
    header["bank"] = picojson::value{kBank};
    header["controller"] = picojson::value{controller};
    header["seed"] = Number(static_cast<double>(seed));
    header["frame"] = picojson::value{
        "the arm base frame (goal as above_table_v1's goals: x y z qx qy qz qw, w >= 0)"};
    header["columnNames"] = picojson::value{columns};
    header["radiiM"] = picojson::value{radii};
    header["parkPositionM"] = picojson::value{park};
    header["collisionGeometry"] = picojson::value{geometry};
    header["collisionGeometrySha256"] = picojson::value{geometrySha256};
    header["clearanceSource"] = picojson::value{
        "the arm joint_qp filter's collision rows (JointQp::CollisionDistances), min over obstacle pairs"};
    header["jointMarginRad"] = Number(rules.bank.margin);
    header["startClearanceM"] = Number(rules.startClearance);
    header["goalClearanceM"] = Number(rules.goalClearance);
    header["pathClearanceM"] = Number(rules.pathClearance);
    header["edgeStepRad"] = Number(rules.edgeStep);
    header["planner"] =
        picojson::value{"RRT-Connect in joint space (extend 0.3 rad), random shortcuts"};
    header["rrtIterations"] = Number(rules.rrtIterations);
    header["shard"] = Number(rules.bank.shard);
    header["shards"] = Number(rules.bank.shards);
    header["train"] = countsJson(trainCounts);
    header["eval"] = countsJson(evalCounts);
    header["trainGoalsNearEval"] = Number(nearCount);
    picojson::object files;
    int const width = joints + 7 + 4 * kObstacleSlots;
    auto const write = [&](std::string const& name,
                           std::string const& content,
                           std::vector<std::vector<float>> const& rows,
                           std::string const& paths) {
      picojson::object h = header;
      h["content"] = picojson::value{content};
      std::string const path = (out / (stem + "_" + name + ".pose_pool")).string();
      std::string const hash = WritePosePool(path, Pool(h, width, rows), error);
      if (hash.empty()) {
        std::cerr << error << "\n";
        status = 1;
      }
      files[name] = picojson::value{hash};
      std::string const pathsFile = (out / (stem + "_" + name + "_paths.jsonl")).string();
      if (!WriteFileBytes(pathsFile, paths)) {
        status = 1;
      }
    };
    write("train", "obstacle reach O1 train entries", trainRows, trainPaths);
    write("eval", "obstacle reach O1 held-out eval entries", evalRows, evalPaths);
    picojson::object summary = header;
    summary["files"] = picojson::value{files};
    std::cout << picojson::value{summary}.serialize() << "\n";
    if (nearCount > 0) {
      std::cerr << "a check failed: " << nearCount << " train goals near an eval goal\n";
      status = 1;
    }
    for (auto const& [name, errors] :
         {std::pair{"train", trainCounts.clearanceErrors},
          std::pair{"eval", evalCounts.clearanceErrors}}) {
      if (errors > 0) {
        std::cerr << "obstacle_spheres_v1 " << name << ": " << errors
                  << " draws dropped on clearance errors\n";
      }
    }
  }
  return status;
}

} // namespace

int superdex::lab::RunPosePools(int argc, char const* const* argv) {
  if (argc < 3 || argc % 2 == 0) {
    std::cerr
        << "usage: superdex_pose_pools LAB OUT_DIR [--n 200000] [--seed 1] [--eval 4120] "
           "[--audit 50] [--depth 0.001] [--table table] [--controller arm] [--threads N] [--bank "
           "above_table --goals 50000 --starts 150000 --margin 0.08 --restarts 8 --footprint "
           "x0,x1,y0,y1 --shard k,K | --shards K --z-high Z] [--bank above_table_ztop --ztop-draws "
           "20000 ...] [--bank obstacle_spheres_v1 --train N --eval M --z-high Z --geometry PATH "
           "--geometry-sha256 HEX]\n";
    return 2;
  }
  int n = 200000;
  uint64_t seed = 1;
  int evalCount = 4120;
  int auditCount = 50;
  double depth = 0.001;
  std::string table = "table";
  std::string controller = "arm";
  std::string bank;
  int goalCount = 50000;
  int startCount = 150000;
  BankRules rules{.footprint = {0.15, 0.85, -0.35, 0.35}, .margin = 0.08, .restarts = 8};
  double zHigh = std::nan("");
  int zTopDraws = 20000;
  int allShards = 0;
  int threads = mochi::TaskScheduler::GetNumSupportedLogicalProcessors();
  int trainCount = 2000;
  std::string geometry;
  std::string geometrySha256;
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string const flag = argv[i];
    std::string const value = argv[i + 1];
    if (flag == "--n") {
      n = std::atoi(value.c_str());
    } else if (flag == "--seed") {
      seed = std::strtoull(value.c_str(), nullptr, 10);
    } else if (flag == "--eval") {
      evalCount = std::atoi(value.c_str());
    } else if (flag == "--audit") {
      auditCount = std::atoi(value.c_str());
    } else if (flag == "--depth") {
      depth = std::strtod(value.c_str(), nullptr);
    } else if (flag == "--table") {
      table = value;
    } else if (flag == "--controller") {
      controller = value;
    } else if (flag == "--threads") {
      threads = std::atoi(value.c_str());
    } else if (flag == "--bank") {
      bank = value;
    } else if (flag == "--goals") {
      goalCount = std::atoi(value.c_str());
    } else if (flag == "--starts") {
      startCount = std::atoi(value.c_str());
    } else if (flag == "--margin") {
      rules.margin = std::strtod(value.c_str(), nullptr);
    } else if (flag == "--restarts") {
      rules.restarts = std::atoi(value.c_str());
    } else if (flag == "--shard") {
      if (std::sscanf(value.c_str(), "%d,%d", &rules.shard, &rules.shards) != 2 ||
          rules.shards < 1 || rules.shard < 0 || rules.shard >= rules.shards) {
        std::cerr << "--shard takes k,K with 0 <= k < K\n";
        return 2;
      }
    } else if (flag == "--shards") {
      allShards = std::atoi(value.c_str());
      if (allShards < 1) {
        std::cerr << "--shards takes K >= 1\n";
        return 2;
      }
    } else if (flag == "--z-high") {
      zHigh = std::strtod(value.c_str(), nullptr);
    } else if (flag == "--train") {
      trainCount = std::atoi(value.c_str());
    } else if (flag == "--geometry") {
      geometry = value;
    } else if (flag == "--geometry-sha256") {
      geometrySha256 = value;
    } else if (flag == "--ztop-draws") {
      zTopDraws = std::atoi(value.c_str());
    } else if (flag == "--footprint") {
      std::array<double, 4>& f = rules.footprint;
      if (std::sscanf(value.c_str(), "%lf,%lf,%lf,%lf", &f[0], &f[1], &f[2], &f[3]) != 4) {
        std::cerr << "--footprint takes x0,x1,y0,y1\n";
        return 2;
      }
    } else {
      std::cerr << "unknown flag " << flag << "\n";
      return 2;
    }
  }
  if (n <= 0 || evalCount <= 0 || threads < 1 || auditCount < 0 || !(depth >= 0.0)) {
    std::cerr << "--n, --eval and --threads must be positive, --audit and --depth not negative\n";
    return 2;
  }
  if (allShards > 0 && (bank != "above_table" || rules.shards > 1)) {
    std::cerr << "--shards takes --bank above_table and no --shard\n";
    return 2;
  }
  if (allShards > 0) {
    rules.shards = allShards;
  }
  if (bank == "above_table" || bank == "above_table_ztop") {
    bool const zTopScan = bank == "above_table_ztop";
    if (goalCount <= 0 || startCount <= 0 || rules.restarts <= 0 || !(rules.margin >= 0.0)) {
      std::cerr << "--goals, --starts and --restarts must be positive, --margin not negative\n";
      return 2;
    }
    if (zTopScan ? zTopDraws <= 0 : !std::isfinite(zHigh)) {
      std::cerr
          << (zTopScan ? "--ztop-draws must be positive\n"
                       : "--bank above_table takes --z-high (from --bank above_table_ztop)\n");
      return 2;
    }
    return RunAboveTable(
        argv[1],
        argv[2],
        n,
        seed,
        evalCount,
        goalCount,
        startCount,
        depth,
        table,
        controller,
        rules,
        zTopScan,
        zHigh,
        zTopDraws,
        allShards > 0,
        threads);
  }
  if (bank == "obstacle_spheres_v1") {
    if (trainCount <= 0 || !std::isfinite(zHigh) || geometry.empty() || geometrySha256.empty()) {
      std::cerr << "--bank obstacle_spheres_v1 takes a positive --train, --z-high, --geometry and "
                   "--geometry-sha256\n";
      return 2;
    }
    ObstacleRules obstacleRules;
    obstacleRules.bank = rules;
    return RunObstacleBank(
        argv[1],
        argv[2],
        seed,
        trainCount,
        evalCount,
        depth,
        table,
        controller,
        geometry,
        geometrySha256,
        obstacleRules,
        zHigh);
  }
  if (!bank.empty()) {
    std::cerr << "unknown --bank " << bank << "\n";
    return 2;
  }
  return Run(argv[1], argv[2], n, seed, evalCount, auditCount, depth, table, controller, threads);
}
