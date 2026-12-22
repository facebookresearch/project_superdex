---
title: Model Predictive Control
---

# Model Predictive Control

These Python MPC tools use the [legacy SuperDex Gym interface](../superdex_gym/intro.md),
not the `.superdex_lab` task runtime. MPC controls a robot without training a
policy first. It uses the simulator to look ahead and pick actions.

![The CarDrive environment](/img/superdex_gym/envs/car_drive.webp)

*The CarDrive environment. This clip shows simple test actions, not MPC.*

## What Is MPC?

MPC repeats a few simple steps:

1. Look at the current state of the robot.
2. Make many possible plans for the next few seconds.
3. Try each plan in a copy of the simulation, and add up its rewards.
4. Keep the plan with the best score.
5. Apply the start of that plan to the robot.
6. Go back to step 1 and plan again.

MPC needs no training data and no neural network. It only needs a simulator and a reward.
The downside is cost. Each plan needs its own simulation run, so MPC does a lot of work
at every step.

## How SuperDex Lab Does It

### Plans are curves

A plan is a curve over time. The curve gives one action for each moment. A few numbers,
called parameters, set the shape of the curve. The optimizer only changes these numbers.

These curve types are available:

| Curve type | What it is |
| --- | --- |
| `bezier_curve` | A smooth curve shaped by a few control points |
| `piecewise_linear` | Straight lines between evenly spaced points |
| `piecewise_constant` | Steps that hold each value until the next point |
| `multi_sine_wave` | A sum of sine waves; the optimizer picks their size, speed and phase |
| `multi_sine_wave_fixed_frequency` | A sum of sine waves with fixed speeds; the optimizer picks their size and phase |

The parameters are usually between 0 and 1. By default, the stack clips the curve output
to the range 0 to 1. It then scales the output to the action limits of the environment.

### Two optimizers pick the numbers

A candidate is one plan that the optimizer tries. The optimizer works in rounds. In each
round, it tries a batch of candidates.

- **PSO** (particle swarm optimization) moves a group of candidates. Each candidate moves
  toward its own best plan and toward the best plan of the group.
- **MPPI** (model predictive path integral) adds random noise to the current plan to make
  new candidates. It then averages them, with more weight on the ones with higher
  rewards. With an infinite `beta`, it just keeps the best candidate.

### Candidates run in parallel

The stack keeps several copies of the environment. The copies are spread over worker
processes. Each worker is a separate Python process, so rewards written in Python run in
parallel.

To try a plan, a copy first loads a snapshot of the live environment. It then runs the
plan and returns the total reward. If there are more plans than copies, each copy tries
several plans, one after another.

### Online and offline plans

- **Online** plans are made while the robot moves. The stack plans again every few
  steps, so it can fix mistakes as they happen. By default, each search runs in the
  background while the robot plays the current plan for those steps; if the search is
  not done by then, the robot waits for it. The very first search runs before the robot
  moves. With `schedule.asynchronous: false`, the robot instead waits for every search.
- **Offline** plans are made once, before the robot moves. The stack then plays the plan
  back without changing it. This costs less while the robot moves, but the plan cannot
  react to surprises.

## Before You Start

The built-in recipes and their parser ship in the `superdex-lab` package, but the MPC
scripts in `superdex_lab/apps/mpc/` do not, like the RLlib scripts in `apps/rllib/`. You
need a source checkout.

1. Follow [Installation and Setup](../superdex_gym/setup.md). The core install is enough
   for MPC.
2. Start in the `project_superdex` root. Then go to the `superdex_lab` folder:

   ```bash
   cd superdex_lab
   ```

   Run every command on this page from this folder.

If your checkout has no `apps/mpc/` folder and you are on `stable`, switch to `main`:

```bash
git remote set-branches --add origin main && git fetch origin && git switch main
```

If you are already on `main`, update it with `git pull`. The package version alone does
not tell you whether you have MPC; check for `apps/mpc/`.

Run the script as a module, with `python -m apps.mpc.run_mpc`. Do not run `run_mpc.py`
by its file path. The MPC files import each other as a package, so the script only works
as a module.

## Quick Start

List the built-in recipes:

```bash
uv run python -m apps.mpc.run_mpc --list
```

Each line shows an environment, a recipe name and a short description.

Drive the car with MPPI, without a viewer:

```bash
uv run python -m apps.mpc.run_mpc \
  --env superdex_gym/CarDrive-v0 \
  --recipe mppi \
  --render-mode none
```

For every second of simulated time, the script logs the reward of that second and the
total so far. When an episode ends, the script resets the environment and keeps going.
It stops after `run.steps` control steps. At the end, it logs the total reward and how
many episodes ended.

The log has two more kinds of lines. `MPPI Iteration=0 Globally Best=...` (or `PSO
...`) reports each round of each search: the best reward of that search so far. `Return
over the optimized horizon` is the reward over each stretch of `curve.horizon` seconds,
to compare with what the search expected.

Make the Ant walk with an offline PSO plan:

```bash
uv run python -m apps.mpc.run_mpc \
  --env superdex_mpc/AntGait-v0 \
  --recipe pso_offline \
  --render-mode none
```

:::caution MPC needs many CPU cores
Each search simulates every plan, and the copies run in `num_envs / num_envs_per_worker`
worker processes. As a scale, on a 192-core Linux server, the full CarDrive `mppi` run
takes about 2 to 3 minutes (about 30 CPU-minutes), and the full `pso_offline` run takes
7 to 11 minutes (about 200 CPU-minutes). On a laptop, set `--num-envs` near your number
of cores and use `--steps` for shorter runs.
:::

:::caution The offline Ant recipe is slow
`pso_offline` starts all 300 candidates from one random guess, which it tries once. It
then runs 100 rounds of 300 plans. Each plan simulates 20 seconds. All of this happens
before the Ant moves, so it can take a long time. For a quick test, make the search
smaller:

```bash
uv run python -m apps.mpc.run_mpc \
  --env superdex_mpc/AntGait-v0 \
  --recipe pso_offline \
  --set optimizer.population=8 \
  --set optimizer.num_iteration=1 \
  --num-envs 4 \
  --steps 100 \
  --render-mode none
```

The Ant will not walk well with such a small search. Use it only to check your setup.
:::

## Environments and Recipes

A recipe is a JSON file that holds all the MPC settings for one environment. The built-in
recipes are:

| Environment | Recipe | Optimizer | Plan | Curve |
| --- | --- | --- | --- | --- |
| `superdex_gym/CarDrive-v0` | `mppi` | MPPI | Online, plans again every step | Bezier curve, 2 s |
| `superdex_mpc/AntGait-v0` | `pso` | PSO | Online, plans again every 2 steps | Fixed-frequency sine waves, 2 s |
| `superdex_mpc/AntGait-v0` | `pso_offline` | PSO | Offline | Fixed-frequency sine waves, 20 s |
| `superdex_mpc/AntGait-v0` | `mppi` | MPPI | Online, plans again every step | Fixed-frequency sine waves, 2 s |
| `superdex_mpc/AllegroCubeRotateLongEpisode-v0` | `mppi` | MPPI | Online, plans again every step | Bezier curve, 1.5 s |

`superdex_gym/CarDrive-v0` is the normal [CarDrive](../superdex_gym/envs/car_drive.mdx)
environment.

`superdex_mpc/AntGait-v0` is a version of [Ant](../superdex_gym/envs/ant.mdx) made for
MPC:

- Its actions set target angles for the joints, not joint forces.
- Its reward has extra penalties for tilting, for turning away from the forward
  direction and for drifting sideways. It has no control cost and no contact cost.
- The episode ends when the Ant flips over, or when its body gets too low or too high.
  Ending this way costs a penalty of 1000.

It is only for MPC, so it is not in the
[Gallery of Environments](../superdex_gym/envs/overview.mdx).

`superdex_mpc/AllegroCubeRotateLongEpisode-v0` is a version of the long-episode
[AllegroCubeRotate](../superdex_gym/envs/allegro_cube_rotate.mdx) made for MPC:

- Its actions set the joint targets directly, not changes to them, and the joints
  track their targets more stiffly.
- Its grasp and position costs are paid on every step, not only as changes. The
  position cost is the squared horizontal drift of the cube. Otherwise, a plan only pays
  for where the hand and cube end up, so they can wander in between.
- Dropping the cube costs a penalty of 3.

Its rewards are not comparable to the RL environment. It is only for MPC too.

To check progress, watch the target rather than the reward. Add `--log-info rotation_case`
and `--log-info rotation_remaining` to the command to log both once per simulated second.
`rotation_case` is the quarter-turn index (0 to 3, then back to 0). The remaining angle,
in radians, should fall as the cube approaches the target and jump up when the target
advances. A case that stays unchanged with little movement in the angle can indicate a
stall. Neither field changes the reward or the run.

:::caution The Allegro recipe takes hours
On a Linux host with 160–192 cores, a control step took about 3 seconds, or roughly
four hours for the full 5120-step episode at that rate. This uses the MPC-specific
control and rewards above. To check setup quickly, reduce both the step count and the
search size:

```bash
uv run python -m apps.mpc.run_mpc \
  --env superdex_mpc/AllegroCubeRotateLongEpisode-v0 \
  --recipe mppi \
  --steps 100 \
  --set optimizer.population=8 \
  --num-envs 4 \
  --log-info rotation_case \
  --log-info rotation_remaining \
  --render-mode none
```

Use the full search settings to measure performance. Results can vary by platform and
with `schedule.reset_seed`. The runner uses the same seed at the start and after each
drop or time limit, so it restarts from the same quarter-turn pose rather than sampling
a new one. A failing start can therefore repeat. To try a different start, run again
with `--set schedule.reset_seed=N`.
:::

## Change a Recipe

Use `--set` to change one recipe field. The format is `SECTION.FIELD=VALUE`, and the
value is JSON. Repeat `--set` to change more fields:

```bash
uv run python -m apps.mpc.run_mpc \
  --env superdex_gym/CarDrive-v0 \
  --recipe mppi \
  --set optimizer.population=32 \
  --set curve.horizon=1.5 \
  --render-mode none
```

Because the value is JSON, text needs quotes. For example:
`--set 'optimizer.beta="inf"'`.

Two fields have their own flags:

- `--steps N` sets `run.steps`, the number of control steps to run.
- `--num-envs N` sets `rollout.num_envs`, the number of environment copies.

Settings apply in this order. Later ones win.

1. Built-in defaults
2. The recipe file
3. `--set` values, in the order you give them
4. `--steps` and `--num-envs`

Unknown fields and invalid recipe values are reported as usage errors when the recipe
is loaded. Checks that depend on the environment happen later, when the runner knows
its parameter count or control time step. For example, the length of `sigma` must
divide the number of parameters it applies to, and the replan window must fit in the
horizon. `--set` cannot change `schedule.mode`, because online and offline recipes
have different fields; write a recipe file for that.

To use your own recipe, write a JSON file and pass it with `--recipe-file`. Also pass
`--algorithm` (or `--recipe`) to pick the optimizer. Fields you leave out take the built-in defaults.
These defaults are not the same as the values in the built-in recipes.

```bash
uv run python -m apps.mpc.run_mpc \
  --env superdex_mpc/AntGait-v0 \
  --algorithm mppi \
  --recipe-file my_recipe.json \
  --render-mode none
```

## Save and Reuse an Offline Plan

An offline plan can take a long time to find. Use `--params-file` to save it and use it
again:

```bash
uv run python -m apps.mpc.run_mpc \
  --env superdex_mpc/AntGait-v0 \
  --recipe pso_offline \
  --params-file output/ant_gait_offline.json \
  --render-mode none
```

- If the file does not exist, the script finds the plan and then saves it to the file.
- If the file exists and is compatible with the run, the script loads the plan and plays
  it back without optimizing again.
- If the file cannot be read or is incompatible, the script stops and leaves it alone.
  Use a new path when you change planning settings and want to save a new plan.

`--params-file` only works with offline recipes. The path is relative to the folder you
run from; `output/` is ignored by Git.

## Watch It Run

`--render-mode` picks the viewer:

| Value | What it does |
| --- | --- |
| `auto` (default) | Opens the viewer if it is available. If not, it prints a warning and runs without one. |
| `human` | Opens the viewer. It stops with an error if the viewer is not available. |
| `none` | Runs without a viewer. Use this on servers and for timing. |

The interactive viewer is not part of the open-source package, so there `auto` runs
without a viewer and `human` stops with an error. Use `--render-mode none` to skip the
warning.

## Command-Line Options

| Option | Notes |
| --- | --- |
| `--list` | Prints every built-in recipe and exits. |
| `--env ID` | The Gymnasium ID of the environment. |
| `--recipe NAME` | The recipe to run, such as `pso`, `pso_offline` or `mppi`. |
| `--algorithm {pso,mppi}` | Runs the recipe with the same name as the optimizer. Use either this or `--recipe`. |
| `--recipe-file PATH` | Uses your own recipe file instead of a built-in one. Pass `--algorithm` or `--recipe` with it to pick the optimizer. |
| `--set SECTION.FIELD=JSON` | Changes one recipe field. You can repeat it. |
| `--steps N` | Number of control steps to run. |
| `--num-envs N` | Number of environment copies that try plans. |
| `--params-file PATH` | Saves or loads an offline plan. |
| `--render-mode {auto,human,none}` | Picks the viewer. The default is `auto`. |
| `--log-info KEY` | Also logs this key of the step info every second, such as `rotation_case`. You can repeat it. |

`--env` and one of `--recipe` or `--algorithm` are required, unless you use `--list`.

## Recipe File Format

A recipe has a description and five sections. Here is the online CarDrive recipe:

```json
{
    "description": "Online predictive-sampling MPPI driving the car to successive targets around the obstacle.",
    "curve": {
        "type": "bezier_curve",
        "horizon": 2.0,
        "number_of_knots": 5,
        "max_frequency": 1.0,
        "n_wave": 5,
        "use_input_clamping": false,
        "clamp_alpha": "inf"
    },
    "optimizer": {
        "population": 64,
        "num_iteration": 1,
        "seed": 5489,
        "beta": "inf",
        "sigma": [0.4],
        "include_nominal": true,
        "clamp_parameters": true,
        "noise_curve": null
    },
    "schedule": {
        "mode": "online",
        "replan_every": 1,
        "in_opt": false,
        "warm_start": true,
        "initial_guess": 0.5,
        "reset_seed": 0
    },
    "rollout": {
        "num_envs": 32,
        "num_envs_per_worker": 2
    },
    "run": {
        "steps": 1000
    }
}
```

Each section sets one part of MPC.

### `curve`

This section sets the shape of the plan.

- `type` is one of the curve types above.
- `horizon` is the plan length in seconds. Each plan is simulated for this long.
- `number_of_knots` is the number of points in a Bezier or piecewise curve. Bezier
  curves take 3 to 9 points. Piecewise curves take at least 2.
- `n_wave` is the number of sine waves for each action. `max_frequency` is the highest
  wave speed, in Hz.
- `use_input_clamping` keeps the parameters between 0 and 1. For sine curves, it only
  limits the size of each wave.
- `clamp_alpha` sets how the curve output is clipped before it is scaled to the action
  limits. `"inf"` clips it hard. A positive number clips it smoothly, and larger numbers
  are closer to a hard clip. `0` turns clipping off.

### `optimizer`

This section sets the search.

- `population` is the number of plans in each round.
- `num_iteration` is the number of rounds. PSO evaluates its starting swarm before
  those rounds.
- `seed` makes the search repeat the same way, on the same build. Every search starts
  from this seed, so every replan tries the same random draws. These common random
  numbers are a well-known technique to remove the randomness from policy search: plans
  are compared on the same draws, so their rewards differ only because of the plans. The
  cost is that an MPPI search can only move along those draws. Recipes need a number;
  the Python API also accepts `None`, which draws from NumPy's global random stream.
- `advance_seed`: if `true`, the k-th search uses `seed + k`, so that replans try new
  draws. The default is `false`.

PSO adds three fields:

- `w` sets how much each candidate keeps its last move.
- `c1` sets how strongly a candidate moves toward its own best plan.
- `c2` sets how strongly a candidate moves toward the best plan of the group.

MPPI adds six fields:

- `beta` sets how much the average favors high rewards. `"inf"` keeps only the best
  candidate. It multiplies the summed rewards, so the right value depends on the reward
  scale of the environment.
- `sigma` is a list that sets the size of the random noise, in parameter units (the
  parameters are usually between 0 and 1). The list repeats over the parameters, so its
  length must divide the number of parameters. With a `noise_curve`, it repeats over the
  parameters of the noise curve instead.
- `include_nominal`: if `true`, each round also tries the starting plan without noise.
  The population must then be at least 2.
- `clamp_parameters`: if `true`, every candidate stays between 0 and 1. Without a noise
  curve, the noise is drawn again until the candidate is in range, so `sigma` must be at
  most 1, and candidates near 0 or 1 lean toward the middle. The phases of sine curves
  are cut off at 0 and 1 too, not wrapped around. With finite `beta`, averaging phases
  near opposite ends of that interval can give a phase far from both. Use `beta: "inf"`
  with sine curves to pick the best candidate instead.
- `noise_curve` is `null`, or a curve that shapes the noise. Fields you leave out are
  copied from `curve`, and `horizon` always is. The noise curve must be a Bezier or
  piecewise curve, and so must the main curve. Its `use_input_clamping` must be
  `false`.
- `ou_beta` links the noise of each curve point to the noise of the point before it,
  from `0` (independent noise, the default) to `1` (the same noise at every point). The
  points are `curve.horizon / (number_of_knots - 1)` seconds apart, so the same
  `ou_beta` links the noise over a longer time with fewer knots. For Bezier curves the
  points are control points, not samples of the plan. The noise of each point keeps
  the size set by `sigma`, so every point needs the same `sigma`: its length must
  divide the number of actions. It needs a Bezier or piecewise curve and no
  `noise_curve`. With `clamp_parameters`, candidates are clipped to 0 and 1 instead of
  drawn again, which would break the link; so even a tiny `ou_beta` piles candidates up
  at 0 and 1, unlike `0`.

### `schedule`

This section sets when the stack plans.

- `mode` is `online` or `pre_optimize`. `pre_optimize` means offline.
- `initial_guess` is the starting plan. Offline, the search starts from it. Online, it
  is the first plan, and each search starts from the current plan when `warm_start` is
  `true`; with `warm_start: false`, searches start without a guess. It can be one of
  these:
  - One number, used for every parameter. The default is `0.5`.
  - A list with one number per parameter.
  - A random guess, such as `{"type": "uniform", "low": -1.0, "high": 1.0, "seed": 0}`.
    Each parameter is drawn between `low` and `high`.
  - `null`, for no guess offline (PSO then starts from random positions). Online, `null`
    makes the first plan all zeros. MPPI needs a guess, so it does not accept `null`.
- `reset_seed` is the seed used to reset the live environment and its copies.

Only online recipes can set these fields:

- `replan_every` is the number of control steps between searches. With asynchronous
  planning, that interval must be shorter than `curve.horizon`. With synchronous
  planning, the interval may use all the steps rolled out over the horizon.
- `asynchronous`: if `true` (the default), each search runs while the robot keeps
  moving, and its plan is used `replan_every` steps later. If `false`, the robot waits
  for each search, which plans from where the robot is now. The run is then slower in
  wall-clock time, and each plan is played from its beginning for `replan_every` steps.
- `warm_start`: if `true`, each search starts from the current plan. Online MPPI needs
  `true`.
- `in_opt` handles the steps that pass while a search runs. If `true`, the copies play
  those steps first, so the search plans from where the robot will be. If `false`, the
  search plans from where the robot is now. When the stack uses the new plan, it skips
  the part for the steps that already passed. The requirement that `2 * replan_every`
  fit in the rolled-out steps applies only when `asynchronous: true` and `in_opt: false`.
  `in_opt` cannot be enabled with synchronous planning.

Only offline recipes can set this field:

- `restart_every_horizon`: if `true`, the script resets the environment at the end of
  each plan and plays the plan again from the start.

### `rollout`

This section sets the environment copies.

- `num_envs` is the total number of copies.
- `num_envs_per_worker` is the number of copies in each worker process.
- `num_envs` must be a multiple of `num_envs_per_worker`.
- `success_key` is `null` (the default), or the name of a step `info` flag that marks
  success. A copy then stops at its first success, and its reward is summed up to that
  step; MPPI prefers the plans that succeeded, so with positive rewards it prefers the
  later successes. Only MPPI uses it, so PSO recipes reject it. The script stops with an
  error if the first step's `info` has no such key. None of the built-in environments
  reports a success flag.
- `termination_penalty` is `null` (the default), or a reward added for each step left
  when a copy's episode ends without success. Use a negative value.

### `run`

This section sets `steps`, the number of control steps to run.

### Values

Use the string `"inf"` for an infinite value, such as `beta` or `clamp_alpha`. A recipe
never sets the environment itself. To change the environment, pick another Gymnasium ID.

## Python API

`run_mpc` builds an `MPCController` (`apps/mpc/controller.py`) from a recipe. To drive
MPC from your own code, build one directly; the docstrings describe what the recipes do
not expose: `guess_fn` for custom initial guesses, `plan_callback` and `PlanResult` to
inspect each plan and set how long a synchronous schedule commits it,
`reset(rollout_seed=...)` to reseed the copies, the `MPPIOptimizer.params` setter to
change MPPI settings between searches, and `Evaluation` for evaluators that report
successes.

## Code Layout

| Path | Contents | In the `superdex-lab` package |
| --- | --- | --- |
| `apps/mpc/curves.py` | The parametric curves | No |
| `apps/mpc/rollout.py` | The environment copies that try plans in parallel | No |
| `apps/mpc/controller.py` | The optimizer base class and the MPC controller | No |
| `apps/mpc/pso.py` | The PSO optimizer | No |
| `apps/mpc/mppi.py` | The MPPI optimizer | No |
| `apps/mpc/run_mpc.py` | The command-line runner | No |
| `superdex/lab/mpc/` | Recipe loading, the built-in recipes and the `superdex_mpc` environments | Yes |

## Your Own Environment

The controller works with any environment that can save and load snapshots and report
its control time step. All SuperDex Gym environments can do this; see
[Snapshot state](../superdex_gym/environments.mdx#snapshot-state) to add it to yours and
check it with the conformance tests. The runner also needs a continuous (`Box`) action
space. The snapshot and time-step methods must be on the unwrapped environment. Rollout
workers score the unwrapped environment, so the runner rejects action wrappers, and
changes to rewards or termination made by wrappers do not affect plan scores.

The built-in recipes only cover the environments above, so pass a recipe file. Gymnasium
can import the module that registers your environment, in the worker processes too:

```bash
uv run python -m apps.mpc.run_mpc \
  --env my_package.my_module:MyEnv-v0 \
  --algorithm mppi \
  --recipe-file my_recipe.json \
  --render-mode none
```

## Related Pages

- [Installation and Setup](../superdex_gym/setup.md)
- [Running Example Environments](../superdex_gym/running_examples.md)
- [Training with Ray/RLlib](../superdex_gym/rllib.md), which trains a policy instead of
  planning
- [CarDrive](../superdex_gym/envs/car_drive.mdx), [Ant](../superdex_gym/envs/ant.mdx)
  and [AllegroCubeRotate](../superdex_gym/envs/allegro_cube_rotate.mdx)
