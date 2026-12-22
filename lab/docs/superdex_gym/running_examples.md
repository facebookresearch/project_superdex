---
title: Running Example Environments
---

# Running Example Environments

:::caution[SuperDex Gym — Planned Deprecation]

This page documents SuperDex Gym: the earlier Gymnasium Python API and its
RLlib training scripts. SuperDex Gym is **planned to be deprecated in a future
release in favor of [SuperDex Lab](../lab/overview.mdx)**. For new projects, use
SuperDex Lab — see [SuperDex Lab vs. SuperDex Gym](../overview.mdx#superdex-lab-vs-superdex-gym).

:::

SuperDex Gym provides example scripts for running its environments, along with sample environments to try.

## Run Scripts

These scripts show how to run an environment and are located under `superdex_lab/apps/envs/`:

- `run_sample.py`: simulates a single sample environment.
- `run_with_gymnasium_vectorization.py`: runs multiple environment instances in parallel with vectorization.

After [setup](./setup.md), each script can be run with:

```bash
uv run python [path-to-script] [args]
```
Or, from the subdirectory:

```bash
cd superdex_lab/apps/envs
uv run python [script] [args]
```

The rest of this document assumes your working directory is `superdex_lab/apps/envs`.

## 1. `run_sample.py`

**Run one sample environment with a selected action-sampling strategy.**

Runs a sample SuperDex Gym environment through the command line, configurable with different action sampling strategies.

Offscreen video recording requires the native `mochi_viewer_app` binary. When it is available and `--video` or `--video_path` is set, the script records video offscreen; otherwise, it runs without rendering. Interactive viewing is not available: `--render-mode auto` (the default) falls back to no rendering with a warning, and `--render-mode human` exits with an error. Pass `--render-mode none` to run headless without the warning.

The essential logic in the script for running an environment is:

```python
episode = 0
episode_return = 0.0
env.reset()
while episode < num_episodes:
    action = action_sampler(env)
    _, reward, terminated, truncated, info = env.step(action)
    episode_return += reward
    if terminated or truncated:

        # (Handle episode results here)

        env.reset()
        episode += 1
        episode_return = 0.0
```

### Usage Examples

Here are some usage examples before we walk through the available options:

```bash
# Run CartPole with random actions for 5 episodes
uv run python run_sample.py superdex_gym/CartPole-v0 --action_sampler random --num_episodes 5

# Run Ant with sweep actions and record video
uv run python run_sample.py superdex_gym/Ant-v0 --action_sampler sweep --video

# Record at a custom resolution
uv run python run_sample.py superdex_gym/Ant-v0 --action_sampler random --video --video_size 1920x1080

# Run a config variant
uv run python run_sample.py superdex_gym/HalfCheetahFullObservation-v0 --action_sampler sweep

# Run headless (no display backend required)
uv run python run_sample.py superdex_gym/HalfCheetah-v0 --render-mode none

# Run the Allegro in-hand cube rotation (needs the bot assets; see setup)
uv run python run_sample.py superdex_gym/AllegroCubeRotate-v0 --action_sampler random --num_episodes 1

# Drive the car around the sphere obstacle
uv run python run_sample.py superdex_gym/CarDrive-v0 --action_sampler random --num_episodes 1
```

### Available Sample Environments

`uv run python run_sample.py --help` lists the canonical Gymnasium IDs registered in your current install. The repository currently provides these public IDs:

- `superdex_gym/AllegroCubeRotate-v0`
- `superdex_gym/AllegroCubeRotateLongEpisode-v0`
- `superdex_gym/Ant-v0`
- `superdex_gym/AntFullObservation-v0`
- `superdex_gym/AntNoContact-v0`
- `superdex_gym/AntRotationVector-v0`
- `superdex_gym/CarDrive-v0`
- `superdex_gym/CartPole-v0`
- `superdex_gym/CartPoleActuateOnPole-v0`
- `superdex_gym/HalfCheetah-v0`
- `superdex_gym/HalfCheetahFullObservation-v0`

Each config variant has its own registered ID. `--help` lists the base environments and registered variants present in the current build.

### Command-Line Options

The canonical environment ID is a required argument. The remaining options are:

| Option | Default | Notes |
| --- | --- | --- |
| `--action_sampler {zero,random,sweep}` | `sweep` | Action sampling strategy: `zero`, `random`, or `sweep`. |
| `--num_episodes NUM` | `10` | Number of episodes to simulate. |
| `--render-mode {auto,human,rgb_array,none}` | `auto` | `auto` records offscreen with `--video` and otherwise runs without rendering. `rgb_array` and `human` require the `mochi_viewer_app` binary and exit with an error when it is unavailable; `human` is not available. `none` runs headless and ignores any video request. |
| `--video` | off | Enables video recording and switches rendering offscreen. |
| `--video_size WIDTHxHEIGHT` | none | Sets the recorded frame resolution (e.g., `1280x720`) when `--video` or `--video_path` is used. |
| `--video_path DIR` | none (`apps/envs/output/` when `--video` is passed) | Enables video recording and saves the videos to an output directory. The default directory is resolved relative to the script, not to your working directory. |
| `--start_paused` | off | Starts the interactive simulation paused. Has no effect while interactive viewing is unavailable. |
| `--profile` | off | Toggles `cProfile` around the single run. The environment's own profiler is enabled unconditionally and always prints a summary at the end. |


### Action Samplers

These are the options for `--action_sampler`:

- `zero`: Zero action vector
- `random`: Random actions from the action space
- `sweep`: Sinusoidal sweeping actions that cycle through dimensions (default)


## 2. `run_with_gymnasium_vectorization.py`

**Run multiple environments in parallel through a vectorized API.**

Run the script with:

```bash
uv run python run_with_gymnasium_vectorization.py
```

This script shows how to run multiple SuperDex Gym environments in parallel using
the `HybridVectorEnv` wrapper, which combines asynchronous and synchronous
vectorization. See [Training with Large Batches](./batching.md) for the full
contract.

Like `run_sample.py`, it samples actions and steps the environment in a loop:

```python
for step in range(num_steps):
    action = env.action_space.sample()
    _, rewards, terminateds, truncateds, infos = env.step(action)
    returns += rewards
```

However, `env` is now a `HybridVectorEnv`. Observations, rewards, and termination
flags are batched arrays, while `infos` is a dictionary of batched values rather than
a list of per-environment dictionaries.

Notice also that the script passes a list of seeds to `env.reset()` to choose each environment's seed explicitly; a scalar seed is expanded to `seed + i` for global environment `i`.


### Key Features

- Runs multiple environment instances in parallel
- Demonstrates hybrid vectorization (async + sync)
- Automatic environment reset handling
- Shows vectorized API interaction patterns

For timing and throughput numbers, use [`benchmark.py`](./benchmarking.md) instead; this
script has no timing, FPS or profiler code.

### Configuration

This is the default configuration:

- `superdex_gym/CartPole-v0`, constructed with `cfg={"render_mode": None}`
- 9 environments
- 3 environments per worker (3 async workers total)
- 200 control steps

Modify the arguments in `main()` to change:

- Canonical environment ID (`env_id`)
- Environment configuration (`cfg`)
- Number of environments (`num_environments`)
- Environments per worker (`num_environments_per_worker`)
- Control steps (`num_steps`, the number of `env.step()` calls per environment).
  Each control step can advance multiple physics simulation steps.

## General Usage Notes

### Video Recording

- Videos are written to `apps/envs/output/` by default.
- The frame rate is set to the environment's control frequency.
- One MP4 video is written per completed episode, numbered from `video_001.mp4`.

:::caution Video encoding can fail silently
The core setup installs `imageio[ffmpeg]`. If the FFmpeg plugin is missing, `run_sample.py` may still exit successfully with no viewable MP4 video. Run `uv pip install "imageio[ffmpeg]"` to repair only the plugin.
:::


### Environment Configuration

The CLI controls action sampling, episode count, rendering and recording options,
paused startup, and `cProfile`. Other environment settings, such as worker threads,
simulation and control frequencies, and episode length, come from the environment's
config class or the registered variant `cfg` override. To change them, pick a variant,
edit the call site, or construct the environment yourself:

```python
from superdex.lab.gym.envs.benchmarks.cartpole_env import CartPoleEnv, CartPoleEnvCfg

env = CartPoleEnv(CartPoleEnvCfg(control_frequency=25, simulation_frequency=50))
```

See [Authoring a Custom Environment](./environments.mdx) for the full configuration
surface.

## Related Tools and Modules

Beyond the scripts above for running an environment, these tools and support modules are available under `superdex_lab/apps/`:

| Tool | Purpose |
| --- | --- |
| `envs/benchmark.py` | Measures initialization time, memory use, and simulation throughput. See [benchmarking](./benchmarking.md). |
| `envs/utils/dataset.py` | LeRobot dataset helpers. Requires `lerobot` and `torch`, which need to be installed separately. |
| `rllib/train_samples.py` | PPO/SAC training. See [Training with Ray/RLlib](./rllib.md). |
| `rllib/run_inference.py` | Roll out a trained checkpoint |
| `rllib/visualize_training_history.py` | Stitch checkpoint videos into a labeled montage. See [Visualizing Training History](./visualize_training_history.md). |
| `rllib/utils.py` | Environment registration helpers shared by the RLlib scripts |
