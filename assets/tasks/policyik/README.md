# PolicyIK: full-pose reaching

PolicyIK's pose-reaching task as SuperDex Lab data, with its terms in C++ (`superdex_lab/tasks/pose`): bring the TCP to a
goal pose (position and orientation) and hold it within 1 mm and 0.2 degrees over the last second. Source: PolicyIK
(arXiv 2611.05372), on openarm_isaac_lab.

NOTICE: this task adapts code from PolicyIK (New York University) and openarm_isaac_lab (Enactic, Inc.). Both are licensed
under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). The adapted C++ files in
`superdex_lab/tasks/pose/src/` carry the license notice.

| File | What it is |
| :---- | :---- |
| `policyik.base.superdex_lab` | Everything the robots share: 12 s episodes of 600 decisions at 50 Hz (200 Hz BDF2 physics), the goal command, PolicyIK's observations and ten rewards. A robot lab gives the scene, the arm's gains and the pools |
| `policyik.superdex_task` | Physics rate and episode length |
| `policyik_fr3_2f85_gm_ft_above_table_v1_jqp_tablestop_cmdclip.superdex_lab` | FR3 v2 + Robotiq 2F-85 on `bots/lab_scenes/fr3_tabletop`: an `idc_jsc` arm at the real FR3's gains behind a `joint_qp` action filter (jerk-limited, 0.08 rad position margin, effort limits, every capsule of `jqp/fr3_2f85_table.collision_geometry.json` kept 5 mm off the table); goals above the table (`above_table_v1`), an arm or filter fault ends the episode |
| `policyik.ppo.superdex_learn` | PPO settings |
| `jqp/fr3_2f85_table.collision_geometry.json` | The FR3 + 2F-85's collision capsules and the table plane for the filter's collision rows |
| `pools/reach_fr3_2f85.goal_banks.json` | The goal bank `above_table_v1`: its train goals, their joints row for row, the joint margin, and the held-out eval tasks, with their FNV-1a 64 hashes |
| `pools/reach_fr3_2f85_above_table_v1_{starts,goals,goals_joints,eval_tasks}.pose_pool` | The train starts (joint-uniform, collision free), 50,000 train goals (TCP poses uniform over the table's footprint, from 5 cm above it, each reachable 0.08 rad inside every joint limit) with their joints, and 4,000 held-out eval tasks (see below) |
| `policyik_fr3_2f85_obstacles_jqp.superdex_lab`, `policyik_fr3_2f85_obstacles_jqp_eval.superdex_lab` | Obstacle reach, train and eval: the FR3 + 2F-85 on `bots/lab_scenes/fr3_tabletop_obstacles` reaches a goal pose past up to four static spheres, behind a `joint_qp` filter in brake mode (see [Obstacle reach](#obstacle-reach)) |
| `policyik_obstacle_spheres.superdex_task` | `policyik.superdex_task` with the four spheres, parked below the base until a reset places them |
| `jqp/fr3_2f85_obstacles_self_b.collision_geometry.json` | `jqp/fr3_2f85_table.collision_geometry.json` plus the four spheres and self pairs, for the obstacle labs' filter |
| `pools/reach_fr3_2f85_obstacles_o1_v1_{train,eval}.pose_pool`, `pools/reach_fr3_2f85_obstacles_o1_v1_train_paths.jsonl` | The obstacle labs' 2,000 train and 512 held-out eval tasks (start joints, goal pose, sphere placements) and a collision-free planner path per train task |

The robot's roles and controllers come from `../robots/lab_robots.superdex_robots`.

## The pools

The pools ship in `pools/`, 7.3 MB: the rows the release's runs trained and were evaluated on. The lab pins each file's
FNV-1a 64 hash and refuses any other file. `superdex_pose_pools` built them, from the repository root:

```bash
superdex_pose_pools assets/tasks/reach/reach_fr3_2f85.superdex_lab assets/tasks/policyik/pools \
  --bank above_table --shards 16 --z-high 1.2465 --eval 4000
```

`superdex_pose_pools` comes with the `superdex-lab` wheel and with the Lab CMake build
(`superdex_lab/tasks/pose/apps/superdex_pose_pools.cpp`). It draws from the FR3 + 2F-85 reach scene, runs on every logical
processor (`--threads N` for fewer) and writes the same 7.3 MB for any thread count. On Linux those are the shipped files,
bit for bit. On Windows and macOS the train starts and the eval tasks come out the same, but the train goals and their
joints can differ in their last digits, so the lab refuses them (see `pools/README.md`).

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed and `superdex_eval` from the Lab
CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`). `--threads` is the collector's and torch's threads: the
release's results used 88 on one host; fewer threads train the same lab but not bit for bit the same run. Pass `--iterations`: the run's
length is otherwise the learn file's `max_iterations`.

```bash
LAB=policyik_fr3_2f85_gm_ft_above_table_v1_jqp_tablestop_cmdclip
superdex-train ppo --lab assets/tasks/policyik/$LAB.superdex_lab \
  --learn assets/tasks/policyik/policyik.ppo.superdex_learn --log_dir runs/policyik_fr3 \
  --num_envs 2048 --threads 88 --stop quota --seed 1 --iterations 10000
superdex_eval --lab runs/policyik_fr3/params/$LAB.superdex_lab --variant play \
  --policy runs/policyik_fr3/model_9999.superdex_policy --episodes 256 --seed 0 \
  --out runs/policyik_fr3/eval.jsonl
```

The release trains 10,000 iterations (`policyik.ppo.superdex_learn` says 3000) on 2,048 environments, as two
`torchrun` ranks of 1,024 each (`--num_envs 1024`), and evaluates the `play` variant: 256 of the held-out `above_table_v1` tasks. Success is
`pose/coarse_success`: the TCP within 1 cm and 2 degrees of the goal over the last second, in an episode that did not end
in a fault (`pose/strict_success` is the 1 mm and 0.2 degree test). The bar: coarse success in at least 208 of 256. The
single process above trains the same 2,048 environments, though not bit for bit the same run.

## Obstacle reach

`policyik_fr3_2f85_obstacles_jqp` (train) and `policyik_fr3_2f85_obstacles_jqp_eval` reach a goal pose past up to four
static spheres (radius 4, 6, 8 and 10 cm; a task parks the inactive ones 5 m below the base), in 6 s episodes with one goal
each. The arm is the same `idc_jsc` FR3 behind a `joint_qp` filter, here in brake mode. The filter keeps every arm and
2F-85 capsule of its reference (the commanded joints) at least 4.5 mm off the table and the spheres (a 5 mm floor less
0.5 mm of slack), and the 2F-85 and arm links 5-7 off links 0-3 (`jqp/fr3_2f85_obstacles_self_b.collision_geometry.json`).
Its collision rows never relax: a step whose braking certificate goes unmet plays back the stored, collision-checked
braking tail, and 200 brake steps in a row, or a predicted overlap, fault the filter and end the episode. Four of the self
pairs use capsules inset by 14 mm, which do not enclose their meshes: a stopgap for links whose full capsules overlap at
some train starts. The policy observes the spheres' positions. The training lab adds two rewards to PolicyIK's: progress
along each train task's stored collision-free planner path (`pools/reach_fr3_2f85_obstacles_o1_v1_train_paths.jsonl`, not
observed) and a brake-share penalty.

```bash
LAB=policyik_fr3_2f85_obstacles_jqp
superdex-train ppo --lab assets/tasks/policyik/$LAB.superdex_lab \
  --learn assets/tasks/policyik/policyik.ppo.superdex_learn --log_dir runs/obstacle_reach \
  --num_envs 1024 --threads 88 --stop quota --seed 0 --iterations 10000
superdex_eval --lab assets/tasks/policyik/${LAB}_eval.superdex_lab --variant eval \
  --policy runs/obstacle_reach/model_9999.superdex_policy --episodes 512 --first 0 --seed 0 --threads 8 \
  --out runs/obstacle_reach/eval.jsonl
```

The release trains one process of 1,024 environments for 10,000 iterations (about 2 s per iteration at 88 threads) and
evaluates all 512 held-out tasks in order. Success is `pose/strict_success` (the labs' `successMetric`). The bar, over the
512 episodes, counts every episode that ends in a fault as a failure: sphere or table contact in at most 0.5%,
predicted-overlap faults at most 3%, brake faults at most 36%, other filter faults at most 1%, coarse success at least
41.02% and strict success at least 21.25%.

Known gap: a brake fault ends an episode with the arm at rest on the 4.5 mm floor, still commanding into a sphere.

The scene and the sphere prefabs are in `bots/lab_scenes` (see its README); the pools are described in `pools/README.md`.

## Provenance and license

The task's terms and constants follow PolicyIK (Apache-2.0, see the NOTICE above). The robot is
`@bots/arm_hand_combos/fr3_v2_2f_85` (see its README and LICENSE); the scene's table and cube scale `assets/prefabs/simple_shapes/cube`'s unit cube
mesh (CC-BY-4.0, Meta). The lab, task, learn, collision-geometry and pool files are original SuperDex data.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
