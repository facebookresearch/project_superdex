---
title: Training with superdex-train
sidebar_label: Training
---

# Training with superdex-train

`superdex-train` trains a policy on a task with PPO. The simulation, the controllers,
randomization and resets run in C++ threads, and Python only runs the network update. The update
is [RSL-RL](https://github.com/leggedrobotics/rsl_rl)'s PPO update, fed a whole window of decisions
at once. With several processes, their gradients are averaged, weighted by the decisions each
collected, and advantages are normalized over the decisions of all processes.

The results quoted in the task READMEs come from runs on an earlier version of the trainer. The
current version changes some details of the PPO update (among them, how episodes cut off by the
time limit are bootstrapped), so a run with it can give different learning curves.

```bash
superdex-train --lab path/to/task.superdex_lab \
  --learn path/to/task.ppo.superdex_learn \
  --iterations 1500 --num_envs 256 --threads 16 --log_dir runs/task
```

:::note[Run length]
`--iterations` sets the length of the run. Without it, the run takes the learn file's
`max_iterations`; a run with neither is refused.
:::

## Options

| Option | What it does |
| :---- | :---- |
| `--lab` | The task's `.superdex_lab` file |
| `--learn` | The `.superdex_learn` file: RSL-RL's runner settings for PPO (networks, algorithm, steps per iteration, checkpoint interval) and run options. Without it, the trainer's default PPO settings apply |
| `--set KEY=VALUE` | Overrides one setting by its dotted key, e.g. `--set algorithm.learning_rate=3e-4` |
| `--iterations` | The length of the whole run, in iterations. A resumed run runs the iterations left |
| `--num_envs` | Simulated robots per training process (default 64). One iteration collects `num_envs` x `num_steps_per_env` decisions per process |
| `--threads` | CPU threads per process (default 8) |
| `--log_dir` | The run directory |
| `--seed` | The run's seed (default 1) |
| `--device` | Where the network update runs, e.g. `cuda`. Collection stays on the CPU |
| `--resume_from` | Start from another run's checkpoint (or its latest) |
| `--init_weights` | Start a fresh run from another run's networks only |

## Resuming and Stopping

A run directory that already holds a checkpoint resumes from the latest one, so the same command
continues an interrupted run. On SIGTERM the trainer saves a checkpoint after the iteration in
progress and exits with status 143.

## Several Processes

Several processes started with `torchrun` train one policy together: each runs its own simulated
robots, and they average gradients. With several processes, each iteration by default ends once
all processes together have collected their share of decisions (`--stop global_budget`), so faster
processes collect more. Because that depends on timing, two runs with the same seed can differ.
Pass `--stop quota` to make every simulated robot take the same number of steps per iteration.

## The Run Directory

| File | What it holds |
| :---- | :---- |
| `log.jsonl` | One JSON line per iteration: losses, episode returns, the lab's metrics, speed |
| `tensorboard/` | The same values for TensorBoard |
| `trace/` | Each process's phases as gzipped Chrome JSON traces, which [Perfetto](https://ui.perfetto.dev) opens |
| `params/` | The lab and training settings the run used, with every default filled in, and the physics values the lab built (`engine_defaults.json`) |
| `model_<iteration>.pt` | A checkpoint in RSL-RL's layout, with `model_<iteration>.json` (the environments' state) |
| `model_<iteration>.superdex_policy` | The same policy for `superdex_eval` (it acts deterministically) |

## Extending the Trainer

`superdex.learning.trainer.Training` holds the trainer's choices. Subclass it to add short names
for your labs, your own checkpoint storage, hooks into each PPO update, or other algorithms, and
pass it to `trainer.main`. The [package README](https://github.com/facebookresearch/project_superdex/blob/stable/superdex_learning/README.md) lists its
modules.
