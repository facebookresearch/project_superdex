---
title: Evaluating a policy
sidebar_label: Evaluating a policy
---

# Evaluating a policy

`superdex_eval` scores a trained policy on a task. It takes the `.superdex_policy` file the trainer
writes next to each checkpoint, and it is built with CMake (see [Getting started](./getting_started.md#4-build-the-evaluation-tool)).
The commands on these pages call it `superdex_eval`: run it from its build path,
`build/superdex_lab/runtime/superdex_eval`, or add `build/superdex_lab/runtime` to your `PATH`.

## Scoring a policy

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

### Which number to read

Read the task's own success metric, named on each task page: `reach/episode_success` for Reach,
`lift/episode_success` for Lift. Its mean in the summary is the success rate.

:::warning The summary's `successRate` reads 0 for Reach and Lift
`successRate` and `successWilson95` count only episodes that end with the task's own success
ending. Reach and Lift episodes never end that way: they run to the time limit and record success
as a metric. For these tasks `successRate` is 0 whatever the policy does.

`superdex_record_episodes` uses the same rule: without `--all` it keeps only the episodes that end
with the task's own success ending, so for Reach and Lift it writes no episode files. Pass `--all`
to record them. When every episode of a run ends at its time limit, both tools print a warning
saying so.
:::

Metric names are the lab's. Some names say "success" but measure something narrower, such as being
at the goal at the last decision only. Each task page says what its metrics mean.

## Other tools

| Tool | Job |
| :---- | :---- |
| `superdex_lab_cli` | `dump` and `engine-defaults` show a lab's settings; `step` prints the observed values after each decision; `collect` measures collection speed |
| `superdex_record_episodes` | Records a policy's episodes as `.rrd` files for the Rerun viewer, one per episode. Without `--all`, only the episodes that end with the task's success ending (see the warning above) |

The [Lab runtime reference](https://github.com/facebookresearch/project_superdex/blob/main/superdex_lab/runtime/README.md#tools) lists every option.
