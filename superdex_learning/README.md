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
  `record`, `eval_every`, `eval_episodes`, `initial_eval`, and the recording options below).
  Without it, mjlab-based PPO defaults apply.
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
- A resume from iteration k's checkpoint drops the rows after k from `log.jsonl`, writes a marker
  row `{"iteration": k, "event": "resume", "link": n, "source": DIR}` (n counts the run's resumes;
  DIR is the run directory, `--sync_dir` or `--resume_from` the checkpoint came from), and goes on
  at row k + 1. Each row after the marker carries `link`; a run that never resumes has neither.
  `total_env_steps` counts from 0 in every link. Every env starts a new episode at a resume, so
  for about 100 rows after a marker few episodes end and rates over ended episodes (terminations,
  success) are noisy; skip those rows, and marker rows, when comparing rates.
- `--set eval_envs=N` sets checkpoint eval's concurrent environments independently of training.
  By default the first rank for each resolved lab scores the full fixed episode range once;
  different names that resolve to the same loaded lab configuration share that range.
  `--set eval_shard=true` splits that same range across ranks for the lab. Qualify camera policy
  outcomes at the intended layout before enabling either control.
- `--set logical_training_streams=N` opts into layout-stable training resets for one lab or lab
  pool shared across ranks. Keep `N` and `--seed` fixed for training resume. `--eval_only` does not
  use the training allocation. Episode IDs are shared across the run; episode `e` uses startup
  randomization from logical stream `e % N`. Checkpoints keep the global allocation high-water
  mark across resumes. Repacking can rebuild envs when startup state changes; this does not
  guarantee identical policy updates or which episodes finish in a window.
- Several processes under `torchrun` train one policy: each rank runs its own Collector and the
  ranks all-reduce gradients over Gloo, weighted by the decisions each collected.
- `superdex-train` sets `OMP_WAIT_POLICY=PASSIVE` on `--device cuda` (or `cuda:N`) unless the
  environment sets it; this has no effect on results. Set `OMP_WAIT_POLICY=ACTIVE` to restore
  spinning. It is set before torch loads, so OpenMP threads that wait sleep instead of spinning on
  CPUs the Collector needs while the update runs on the GPU. CPU runs keep OpenMP's default, which
  was faster there. The training log prints the policy the run has (`OMP_WAIT_POLICY ...`).

A run directory holds `log.jsonl` (one JSON object per iteration: losses, episode returns and
metrics, throughput, and the iteration's seconds by phase, `time/<phase>_s`), `tensorboard/`,
`trace/` (each rank's phases as gzipped Chrome JSON traces, which https://ui.perfetto.dev opens),
`params/` (the lab and settings it ran, with provenance) and checkpoints: `model_<it>.pt` (RSL-RL's
layout), `model_<it>.json` and `model_<it>.superdex_policy`,
the deterministic policy for `superdex_eval --policy` (an app of the Lab CMake build, see
[superdex_lab](../superdex_lab)) and Lab's recorders.

From the first ended episode, `log.jsonl` has `Episode_Termination/<name>` (the share of the recent
ended episodes that ended there) for every failure termination of the lab, including the
`arm_fault` the runtime binds for an arm, so a missing key means that the lab has no such
termination. `Episode_Fault/any` is the share that ended on any of them that reads a controller's
or action filter's `fault` output (`fault`, `arm_fault`, `diff_ik_fault` and the like): the same
key on every lab with an arm that can fault.

## Evaluate and record

- With `eval_every` N, every N iterations (and at the last) the deterministic policy plays
  `eval_episodes` fixed episodes, and `log.jsonl` and `tensorboard/` get `eval/success_reset`: the
  share of them that succeed as `superdex_eval` counts it (the lab's `successMetric` above 0.5, or
  for a lab that names none the Success outcome), with its Wilson 95% bounds. A lab whose episodes
  cannot succeed (no `successMetric`, no termination with `success` and no success criteria in its
  task) gets no `eval/success_reset`, which would read 0 for any policy; `train.log` says so at the
  start. Runs of one lab also get the episodes scored as `superdex_eval` scores them:
  `eval/<metric>`, each metric's mean over the episodes, and, for labs that set a
  `successMetric`, `eval/success_metric_rate` (the share above 0.5). A metric whose mean is not
  finite is left out. `superdex-train --eval_only --log_dir RUN` evaluates a run's latest
  checkpoint into `RUN/eval.json`; `superdex_eval` scores any policy file, a row per episode.
- `record_every` N records every N-th checkpoint the worker takes while the run trains, in a
  low-priority process that training never waits for (common/record_worker.py). It always takes the
  newest checkpoint, so when a recording outlasts the save interval the checkpoints saved meanwhile
  are skipped (`skipped` in the results) and the recorded iterations depend on timing. It runs
  `superdex_record_episodes --viz` on the run's lab (play variant, globals at their eval values,
  `record_episodes` episodes of at most `record_seconds`, 0 for the lab's length) into
  `RUN/records/<it>/rec/`. With `record_bundle` it also writes a replay bundle (`superdex_replay_export`,
  see [superdex_web/replay](../superdex_web/replay)); with `record_video`, an mp4
  (`rrd_video`, see [superdex_recorder/tools/rrd_video](../superdex_recorder/tools/rrd_video)).
  `RUN/records/results.jsonl` has a line per recorded checkpoint, with an `error` if it failed.
  `records/` is part of the run directory, so `--sync_dir` mirrors the recordings with it (mind the
  upload volume of videos), and a resumed run does not restore them: its new recordings and
  `results.jsonl` start afresh and replace the mirrored `results.jsonl` at the next sync. A run that
  ends normally gives the worker up to 120 s to finish, before the final sync, so its last
  recordings are mirrored too; a stopped or preempted run ends it, and the tool it is running, at
  once, so recordings can be cut short on a preemption (a scheduler that
  signals every process may end the worker before the trainer's last checkpoint; training is
  unaffected).
- The tools come from `SUPERDEX_RECORD_EPISODES`, `SUPERDEX_REPLAY_EXPORT` and `RRD_VIDEO` (a
  command line) when set, else from `PATH`; `rrd_video` also runs as `python -m rrd_video` when it
  imports. `superdex_record_episodes` and `superdex_replay_export` are apps of the CMake build. The
  worker searches nowhere else. A packaged run must export `SUPERDEX_RECORD_EPISODES`, plus
  `RRD_VIDEO` for videos and `SUPERDEX_REPLAY_EXPORT` for bundles, as must a build tree outside
  `PATH`. A requested tool that is not found fails the run at startup, before its first iteration,
  with a message naming the variable to set. A package that does not ship `superdex_replay_export`
  cannot write bundles: leave `record_bundle` off there. On a machine without a GPU, `rrd_video`
  renders through Mesa's lavapipe: install it, or point `RRD_VIDEO_LAVAPIPE` at a copy (see
  [rrd_video](../superdex_recorder/tools/rrd_video)).

```bash
superdex-train --lab path/to/task.superdex_lab --learn path/to/task.ppo.superdex_learn \
  --log_dir runs/task --iterations 2000 \
  --set eval_every=500 eval_episodes=256 record_every=4 record_bundle=true record_video=true
```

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
| `entry.py` | `superdex-train`'s entry point: the environment torch reads at load (`OMP_WAIT_POLICY`), then the trainer |
| `trainer.py` | The command line and the run: settings, ranks, resume, preemption |
| `common/run.py` | The loop every algorithm shares: collect a window, learn, curricula, evaluation, checkpoints |
| `common/record_worker.py` | Recordings of a run's checkpoints, beside the run (`record_every`) |
| `common/timings.py` | The trainer's phases, each timed once: a log row's seconds and its `time/<phase>_s` |
| `common/episodes.py`, `common/evaluation.py`, `common/log.py` | Episode logs across windows, a fixed evaluation's success rate with its Wilson interval, metrics to `log.jsonl` and TensorBoard |
| `common/records.py` (with `superdex.lab.rollout.grid`) | A window as RSL-RL's [T, N] grid and as episode pieces |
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
from the working directory, or the folder `SUPERDEX_ASSETS_PATH` names.

## License

superdex_learning is Apache-2.0 licensed; see
[LICENSE](https://github.com/facebookresearch/project_superdex/blob/main/superdex_learning/LICENSE).
Some source files adapt code from RSL-RL and, through it, PFRL; each says so and keeps the copyright
notices. Their licenses and notices are in
[thirdparty_licenses](https://github.com/facebookresearch/project_superdex/blob/main/superdex_learning/thirdparty_licenses/NOTICE.md).
