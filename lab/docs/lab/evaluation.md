---
title: Evaluating a Policy
sidebar_label: Evaluating a Policy
---

# Evaluating a Policy

`superdex_eval` scores a trained policy on a task. It takes the `.superdex_policy` file the trainer
writes next to each checkpoint, and it is built with CMake (see [Getting Started](./getting_started.md#4-build-the-evaluation-tool)).
The commands on these pages call it `superdex_eval`: run it from its build path,
`build/bin/superdex_eval`, or add `build/bin` to your `PATH`.

## Scoring a Policy

```bash
superdex_eval --lab LAB.superdex_lab --variant eval \
  --policy POLICY.superdex_policy \
  --episodes 256 --seed 0 --out eval/rows.jsonl
```

| Option | What it does |
| :---- | :---- |
| `--variant` | The lab variant to run. Pass `eval`: the default is `train` |
| `--episodes`, `--first` | How many episodes, and the first episode's number |
| `--seed` | The seed for goals, placements and randomization. The same seed gives the same episodes |
| `--action-std` | Adds Gaussian noise of this standard deviation to each value of the policy's action |
| `--threads` | CPU threads |
| `--out` | The output file: one JSON line per episode |
| `--describe` | Print the lab's policy interface (observation and action sizes) instead of running |

Each output line has the episode's `outcome` (`time_limit`, `failure`, `success` or
`non_finite`), the `failure` that ended it, its number of `decisions` and its `metrics`. When the
run ends, `superdex_eval` prints a summary with each metric's mean and median over the episodes.
It also writes the exact settings it ran and a run record (command line, variant, policy, seed and
file hashes) beside the output, named after it without its extension: `--out eval/rows.jsonl`
writes `eval/rows.resolved.superdex_lab` and `eval/rows.run.json`.

### Which Number to Read

Read the task's own success metric, named on each task page or, for a task without one, in its
folder's README: `reach/episode_success` for Reach, `lift/episode_success` for Lift. Its mean in the summary is the success rate.

:::warning `successRate` reads 0 in a lab that names no `successMetric`
A lab can name one of its metrics as its `successMetric`. Then `successRate` and `successWilson95`
count the episodes in which that metric is above 0.5, and `superdex_record_episodes` keeps those
episodes. In a lab that names none, both tools count only episodes that end with the task's own
success ending, and none of the example tasks has one. In such a lab `successRate` is 0 whatever
the policy does, and `superdex_record_episodes` writes no episode files unless you pass `--all`. When every
episode of a run ends at its time limit, both tools print a warning saying so.

| Task | Labs that name a `successMetric` | Labs where `successRate` reads 0 |
| :---- | :---- | :---- |
| Reach | None | All five: `reach_fr3_industrial`, `reach_fr3_2f85_industrial`, and the FR3 and Tianji M6 Wuji Hand 2.2 labs |
| Lift | `lift_fr3_2f85_industrial` (`lift/episode_success`), `yam_lift_cube` and `yam_lift_cube_eval1cmd` (`lift_height/episode_success`) | None |
| Wuji in-hand reorientation | `wuji_arm_reorient_palm_down_wuji22_skinned_rigidtips` (`reorient_command/goal_reach_count`, so an episode counts when it reaches at least one goal) | The other six |
| Hand walking | None | All five |
| Obstacle reach | `policyik_fr3_2f85_obstacles_jqp`, `policyik_fr3_2f85_obstacles_jqp_eval` (`pose/strict_success`) | None |
| Every other environment on the [Environments](./environments.mdx) page: pose reach, grasp, regrasp, throw, object reorientation, in-hand rotation, Baoding balls, humanoid walking and the 2x2 speed cube | None | All |

The obstacle reach bar also counts coarse success and the filter faults; see the
[PolicyIK README](https://github.com/facebookresearch/project_superdex/blob/stable/assets/tasks/policyik/README.md#obstacle-reach).
Score the YAM lift on `yam_lift_cube_eval1cmd`, an evaluation-only copy of `yam_lift_cube` that
keeps the goal drawn at reset. On `yam_lift_cube` each new goal re-places the cube and the metric
reads the last goal, so a goal drawn in an episode's last second cannot be reached, which caps the
success rate near 78%.

Lab names are given without `.superdex_lab`. A lab's `_industrial` version (see
[Environments](./environments.mdx)) names the same `successMetric` as the lab.
:::

Metric names are the lab's. Some names say "success" but measure something narrower, such as being
at the goal at the last decision only. Each task page says what its metrics mean.

## Other Tools

| Tool | Job |
| :---- | :---- |
| `superdex_lab_cli` | `dump` and `engine-defaults` show a lab's settings; `files` lists the files a lab reads; `step` prints the observed values after each decision; `collect` measures collection speed |
| `superdex_record_episodes` | Runs a policy's episodes, 100 unless you pass `--episodes`, and records them as `.rrd` files for the Rerun viewer, one per episode. Without `--all`, it keeps only the successful episodes (see the warning above) |

`superdex_eval` and `superdex_record_episodes` take a policy file as `--policy`. The
`superdex_lab_cli` commands that take `--policy`, `collect` and `step`, also accept `zero`, which
acts with zero actions, and `random`, their default, which adds Gaussian noise of standard
deviation 1 to zero actions. Build these tools as in
[Getting Started](./getting_started.md#4-build-the-evaluation-tool), with
`--target superdex_lab_cli` or `--target superdex_record_episodes`; they are written to
`build/bin/`.

The [Lab runtime reference](https://github.com/facebookresearch/project_superdex/blob/stable/superdex_lab/runtime/README.md#tools) lists every option.
