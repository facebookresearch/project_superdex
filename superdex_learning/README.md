# SuperDex Learning

PPO training of [SuperDex Lab](../superdex_lab) tasks on Lab's C++ Collector. Physics, control,
resets, domain randomization and action noise run in C++ threads (`superdex.lab`); Python only
learns. The update is [RSL-RL](https://github.com/leggedrobotics/rsl_rl)'s PPO update, with
mjlab-based defaults, fed a whole window of decisions at once.

## Install

```sh
pip install superdex-learning
```

It needs `superdex-lab` (the C++ lab runtime, `superdex.lab`), `torch`, `rsl-rl-lib`, `tensordict`
and `tensorboardX`. Training runs on the CPU; `--device cuda` moves only the update to a GPU.

## Train

```sh
superdex-train --lab path/to/task.superdex_lab [--learn path/to/task.ppo.superdex_learn] \
  --num_envs 256 --threads 16 --iterations 200 --log_dir runs/task
```

- `--lab` is the task's `.superdex_lab`: rewards, metrics, curricula and resets are the lab's C++
  terms, read at run time.
- `--learn` is a `.superdex_learn`: RSL-RL's runner config for PPO as a JSON object (actor,
  critic, algorithm, `num_steps_per_env`, `save_interval`), plus run options (`action_scale`,
  `record`, `eval_every`, `eval_episodes`, `initial_eval`). Without it, mjlab-based PPO defaults
  apply.
- `--set KEY=VALUE` overrides any setting by dotted key, e.g. `--set algorithm.learning_rate=3e-4`.
  `algorithm.class_name=superdex.learning.ppo.kl_penalty.KLPenaltyPPO` adds a KL penalty and an
  early stop to the update.
- `superdex-train dagger_ppo` trains the same actor-critic by DAgger from a scripted teacher
  policy first, then by PPO: the learn file's `dagger` section sets the teacher (`teacher_policy`),
  the phases (`dagger_iterations`, `critic_warmup`) and the teacher's share of the decisions
  (`beta`).
- `--iterations` counts the whole run. A run directory with a checkpoint resumes from it;
  `--resume_from` starts from another run's checkpoint, `--init_weights` from its networks only.
  A run that does all its iterations exits with status 0. An early stop, on SIGTERM or a
  scheduler's preemption notice, checkpoints after the iteration in flight and exits with status
  143, so a scheduler retries it.
- Several processes under `torchrun` train one policy: each rank runs its own Collector and the
  ranks all-reduce gradients over Gloo, weighted by the decisions each collected.

A run directory holds `log.jsonl` (one JSON object per iteration: losses, episode returns and
metrics, throughput, and the iteration's seconds by phase, `time/<phase>_s`), `tensorboard/`,
`trace/` (each rank's phases as gzipped Chrome JSON traces, which https://ui.perfetto.dev opens),
`params/` (the lab and settings it ran, with provenance) and checkpoints: `model_<it>.pt` (RSL-RL's
layout), `model_<it>.json` and `model_<it>.superdex_policy`,
the deterministic policy for `superdex_eval --policy` (an app of the Lab CMake build, see
[superdex_lab](../superdex_lab)) and Lab's recorders.

`.superdex_learn` and `.superdex_lab` files are trusted inputs: a learn file's `class_name` entries
name Python classes that the trainer imports and runs.

## Extend

- `timeout_bootstrap` says what a time-limited episode's last reward bootstraps:
  `"current_state"` (the default, `gamma * V(s_t)`, RSL-RL's as mjlab and Isaac Lab train) or
  `"next_state"` (`gamma * V(s_{t+1})`, the genuine pre-reset successor); see
  `ppo/ppo.py`'s `TimeoutBootstrap`. Any other value is refused before the run starts.
- `fused_adam` says whether Adam steps with torch's fused kernel (`true`, the default) or torch's
  default Adam (`false`); set it in the learn file or with `--set fused_adam=false`. Any other value
  is refused. A different kernel rounds differently, so the same seed trains a different run. A
  resume uses the run's setting, whichever kernel wrote the checkpoint.
- Learn-file sections configure PPO without code: `std_schedule` (a scheduled action std) and
  `warm_start`, steps that steady PPO started from a trained actor (a DAgger hand-off,
  `--init_weights`, a resume): a std reset, an Adam reset, a learning-rate ramp, a BC anchor to the
  starting actor and a KL step limit (`ppo/warm_start.py`).
- `algorithm.class_name` names the update: a `RowWeightedPPO` subclass (`common/distributed.py`),
  as `superdex.learning.ppo.kl_penalty.KLPenaltyPPO` is. Warm start's BC anchor and KL limit run
  inside RSL-RL's own update, so they refuse a class that overrides `update()`.
- `superdex.learning.trainer.Training` holds the trainer's choices; subclass it and pass it to
  `trainer.main`. Its `ppo` is the `Ppo` class that PPO and DAgger into PPO run, `algorithms` the
  command line's algorithm choices and `make_algorithm()` the algorithm each builds, `setup()` and
  `config` add run recipes (a `run.Recipe` sets the lab's globals before each window) and their run
  options, `mirrors()` run-directory storage (`checkpoints.Mirror`), `log_sink()` another metrics
  destination, `preemption_notice()` a scheduler's notice, `lab_names()` short lab names,
  `revision()` the code's revision and `provenance()` keys of its own in the run file
  (`params/run.json`): rank 0 calls it once before training, its values must be JSON, and a key the
  trainer writes itself is refused.

## Layout

The modules are `superdex.learning.<module>`, under `superdex/learning/`:

| Module | What |
|---|---|
| `trainer.py` | The command line and the run: settings, ranks, resume, preemption |
| `common/run.py` | The loop every algorithm shares: collect a window, learn, curricula, evaluation, checkpoints |
| `common/timings.py` | The trainer's phases, each timed once: a log row's seconds and its `time/<phase>_s` |
| `common/episodes.py`, `common/evaluation.py`, `common/log.py` | Episode logs across windows, a fixed evaluation's success rate with its Wilson interval, metrics to `log.jsonl` and TensorBoard |
| `common/grid.py`, `common/records.py` | A window as RSL-RL's [T, N] grid and as episode pieces |
| `common/distributed.py`, `common/allreduce.py`, `common/budget.py` | Row-weighted PPO over ranks, a few-step all-reduce, a global decision budget |
| `ppo/ppo.py`, `ppo/export.py`, `ppo/kl_penalty.py`, `ppo/std_schedule.py`, `ppo/warm_start.py` | PPO on a window, the policy export, the KL-penalty update, a std schedule, the warm start |
| `dagger/dagger_ppo.py` | DAgger from a scripted teacher into PPO |
| `lab_files.py`, `common/checkpoints.py` | Lab and learn files by path; checkpoints and run-directory mirrors |

## Test

From this folder, with `superdex-lab` installed:

```sh
pip install -e . pytest
pytest test
```

The tests train on `assets/tasks/wuji_reorient` and `assets/tasks/reach`: they find the repository's `assets/` folder up
from the working directory, or the folder `MOCHI_ASSETS_PATH` names.
