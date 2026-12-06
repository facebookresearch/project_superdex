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
| `pools/reach_fr3_2f85.goal_banks.json` | The goal bank `above_table_v1`: its train goals, their joints row for row, the joint margin, and the held-out eval tasks, with their FNV-1a 64 hashes (the train goals' and their joints' are your build's, see below) |
| `pools/reach_fr3_2f85_above_table_v1_{starts,goals,goals_joints,eval_tasks}.pose_pool` | Generated, not shipped (see below): the train starts (joint-uniform, collision free), 50,000 train goals (TCP poses uniform over the table's footprint, from 5 cm above it, each reachable 0.08 rad inside every joint limit) with their joints, and 4,000 held-out eval tasks |

The robot's roles and controllers come from `../robots/lab_robots.superdex_robots`.

## Generate the pools

The repository ships no pose pools. Build them once, from the repository root, before training or evaluating:

```bash
superdex_pose_pools assets/tasks/reach/reach_fr3_2f85.superdex_lab assets/tasks/policyik/pools \
  --bank above_table --shards 16 --z-high 1.2465 --eval 4000
```

`superdex_pose_pools` comes with the `superdex-lab` wheel and with the Lab CMake build
(`superdex_lab/tasks/pose/apps/superdex_pose_pools.cpp`). It draws from the FR3 + 2F-85 reach scene, runs on every logical
processor (`--threads N` for fewer) and writes the same 7.3 MB for any thread count. The lab pins the train starts' and
the eval tasks' FNV-1a 64 hashes, which Linux, Windows and macOS builds reproduce bit for bit, so it refuses those pools
if they are not the ones it was trained with. The train goals and their joints can differ in their last digits from one
platform to another, so the goal bank carries your build's hashes: copy the `goals` and `goals_joints` hashes
superdex_pose_pools prints into `pools/reach_fr3_2f85.goal_banks.json` (see `pools/README.md`). Results from such a bank
are on local train goals.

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

## Provenance and license

The task's terms and constants follow PolicyIK (Apache-2.0, see the NOTICE above). The robot is
`@bots/arm_hand_combos/fr3_v2_2f_85` (see its README and LICENSE); the scene's table and cube scale `assets/cube`'s unit cube
mesh (CC-BY-4.0, Meta). The lab, task, learn, collision-geometry and pool files are original SuperDex data.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
