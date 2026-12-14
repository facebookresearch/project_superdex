---
title: Evaluating a Policy
sidebar_label: Evaluating a Policy
---

# Evaluating a Policy

`superdex_eval` scores a trained policy on a task. It takes the `.superdex_policy` file the trainer
writes next to each checkpoint, and it is built with CMake (see [Getting Started](./getting_started.md#4-build-the-evaluation-tool)).
The commands on these pages call it `superdex_eval`: run it from its build path,
`build/superdex_lab/runtime/superdex_eval`, or add `build/superdex_lab/runtime` to your `PATH`.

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

Read the task's own success metric, named on each task page: `reach/episode_success` for Reach,
`lift/episode_success` for Lift. Its mean in the summary is the success rate.

:::warning `successRate` reads 0 in a lab that names no `successMetric`
A lab can name one of its metrics as its `successMetric`. Then `successRate` and `successWilson95`
count the episodes in which that metric is above 0.5, and `superdex_record_episodes` keeps those
episodes. In a lab that names none, both tools count only episodes that end with the task's own
success ending, and none of the example tasks has one. In such a lab `successRate` is 0 whatever
the policy does, and `superdex_record_episodes` writes no episode files unless you pass `--all`. When every
episode of a run ends at its time limit, both tools print a warning saying so.

| Task | Labs that name a `successMetric` | Labs where `successRate` reads 0 |
| :---- | :---- | :---- |
| Reach | `reach_tianji_wuji` (`reach/episode_success`) | `reach_fr3`, `reach_fr3_2f85`, `reach_fr3_wuji`, `reach_fr3_wuji_left`, `reach_tianji_wuji_side_stationy` and the three Wuji Hand 2.2 versions of these labs |
| Lift | `lift_fr3_2f85` (`lift/episode_success`) | None |
| Wuji in-hand reorientation | `wuji_reorient`, `wuji_reorient_palm_down`, `wuji_reorient_skinned`, `wuji_arm_reorient_fr3`, `wuji_arm_reorient_fr3_left`, `wuji_arm_reorient_tianji`, `wuji_arm_reorient_palm_down` (`reorient_command/goal_reach_count`, so an episode counts when it reaches at least one goal) | `wuji_arm_reorient_tianji_side` and the six Wuji Hand 2.2 labs |
| Hand walking | None | All six |
| Obstacle reach | `policyik_fr3_2f85_obstacles_jqp`, `policyik_fr3_2f85_obstacles_jqp_eval` (`pose/strict_success`) | None |

The obstacle reach bar also counts coarse success and the filter faults; see its task page.

Lab names are given without `.superdex_lab`.
:::

Metric names are the lab's. Some names say "success" but measure something narrower, such as being
at the goal at the last decision only. Each task page says what its metrics mean.

## Other Tools

| Tool | Job |
| :---- | :---- |
| `superdex_lab_cli` | `dump` and `engine-defaults` show a lab's settings; `step` prints the observed values after each decision; `collect` measures collection speed |
| `superdex_record_episodes` | Records a policy's episodes as `.rrd` files for the Rerun viewer, one per episode. Without `--all`, only the episodes that end with the task's success ending (see the warning above) |

The [Lab runtime reference](https://github.com/facebookresearch/project_superdex/blob/main/superdex_lab/runtime/README.md#tools) lists every option.
