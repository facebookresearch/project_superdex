---
title: Installation and Setup
---

# Installation and Setup

:::caution[SuperDex Gym — Planned Deprecation]

This page documents SuperDex Gym: the earlier Gymnasium Python API and its
RLlib training scripts. SuperDex Gym is **planned to be deprecated in a future
release in favor of [SuperDex Lab](../lab/overview.mdx)**. For new projects, use
SuperDex Lab — see [SuperDex Lab vs. SuperDex Gym](../overview.mdx#superdex-lab-vs-superdex-gym).

:::

## Install SuperDex Gym

SuperDex Gym (`superdex-lab`) is installed as part of Project SuperDex. Its package
dependencies include SuperDex Physics (`superdex-physics`) for simulation and SuperDex
Robotics (`superdex-robotics`), which every environment imports at module load.
Ray/RLlib is an optional training-stack dependency for `apps/rllib` and is installed
separately.

Before installing, follow the
[Project SuperDex build instructions](https://github.com/facebookresearch/project_superdex/blob/main/README.md#building-from-source)
to set up the required toolchain. Use the `project_superdex` root as your working
directory.

Run the core install:

```bash
uv sync --extra core
```

This command builds physics, robotics and Gym together. The README's extras table
covers the other combinations.

On Linux and macOS, Clang 17 or newer must be on `PATH` as `clang` and `clang++`, or
set `CC` and `CXX` to it. Run `uv sync` from the repository root and do not set
`UV_NO_CONFIG`: the root `pyproject.toml` holds the uv settings the native builds
need.

:::note FP64 native simulation
Build the `fp64` extra and set `SUPERDEX_PRECISION=fp64` before importing
SuperDex to run the native Physics and Robotics simulation in FP64. SuperDex Lab
has no separate FP64 package: its shipped Gym environments retain `float32`
observation and action spaces. This is FP64 native simulation under the existing
float32 Gym interface, not an end-to-end float64 Lab API.
:::

## Verifying the Install

Complete the core install first. Use the `project_superdex` root as your working
directory, then run:

```bash
uv run python -c "import superdex.physics; print(superdex.physics.__file__)"
uv run python -c "import superdex.robotics; print('ok')"
uv run python -c "import superdex.lab.gym; print('ok')"
uv run python -c "from superdex.physics.paths import get_assets_root; print(get_assets_root())"
```

The last command prints the `assets/` directory of your checkout.

## Run an Environment

Complete the install verification first. From the `project_superdex` root, run this
headless smoke test:

On macOS, Linux, or PowerShell:

```bash
uv run python -c "
from superdex.lab.gym.envs.benchmarks.cartpole_env import CartPoleEnv, CartPoleEnvCfg

env = CartPoleEnv(CartPoleEnvCfg(render_mode=None))
try:
    env.reset()
    env.step(env.action_space.sample())
finally:
    env.close()
print('Smoke test passed')
"
```

With Windows Command Prompt:

```bat
uv run python -c "from superdex.lab.gym.envs.benchmarks.cartpole_env import CartPoleEnv, CartPoleEnvCfg; env = CartPoleEnv(CartPoleEnvCfg(render_mode=None)); exec('try:\n    env.reset()\n    env.step(env.action_space.sample())\nfinally:\n    env.close()'); print('Smoke test passed')"
```

See [Run Example Environments](./running_examples.md) for the interactive and
video-capable scripts.

## Understand Asset Discovery

Environments resolve their scenes and meshes through
`superdex.physics.paths.get_assets_root()` in this order:

1. **Precedence:** It uses `SUPERDEX_ASSETS_PATH` first when that variable points at a
   readable directory.
2. **Fallback:** Otherwise, it walks upward from the installed `superdex.physics`
   module, not from the current working directory, looking for an `assets/` directory
   in the same source workspace.
3. **Editable install:** An editable source-workspace install resolves the assets
   automatically through that fallback.
4. **Wheel install:** A wheel installed outside the checkout does not resolve a
   separate clone automatically.
5. **Corrective action:** When using a wheel with a separate clone, set
   `SUPERDEX_ASSETS_PATH=<path-to-project_superdex>/assets` for the Lab command
   only.

## Bot Assets {#bot-assets}

`superdex_gym/AllegroCubeRotate-v0` (and its variants) load the Allegro hand from a
`.superdex_bot` asset, `bots/hands/allegro_v5/right/allegro_v5_rigid_tips_right.superdex_bot`,
which lives in the Project SuperDex bot asset tree rather than the physics assets
directory. Bot assets are resolved separately, trying these roots in order:

1. The `SUPERDEX_BOTS_ASSETS_PATH` environment variable.
2. Every `assets/` directory above the installed `superdex.lab` package, nearest first.
3. The physics assets root from `get_assets_root()` (see
   [asset discovery](#understand-asset-discovery)), which in the standard layout also
   contains `bots/`.

`SUPERDEX_BOTS_ASSETS_PATH` sets the **root**: the relative `bots/...` path is appended
to it. An editable source install resolves the bundled bots automatically. With a
wheel, the `SUPERDEX_ASSETS_PATH` setting from
[asset discovery](#understand-asset-discovery) also covers the bots. Set
`SUPERDEX_BOTS_ASSETS_PATH` only if your bot tree lives elsewhere:

```bash
export SUPERDEX_BOTS_ASSETS_PATH=<path-to-project_superdex>/assets    # Linux/Mac
$env:SUPERDEX_BOTS_ASSETS_PATH="<path-to-project_superdex>\assets"  # Windows PowerShell
```

If no root contains the bot, the resolver raises `FileNotFoundError` naming the bot and
every root it tried. Verify with a headless smoke test:

```bash
uv run python -c "import gymnasium as gym, superdex.lab.gym; env = gym.make('superdex_gym/AllegroCubeRotate-v0', render_mode=None); env.reset(); env.step(env.action_space.sample()); env.close(); print('ok')"
```

## Dependencies for apps/

Complete `uv sync --extra core` first. It installs `superdex-lab` and the rest of the
workspace lock, including `imageio`, `imageio-ffmpeg`, and `pillow`, among others.
Rendering additionally requires the native Filament `mochi_viewer_app` binary, which is
built from the Project SuperDex source (see the build instructions above); `uv sync`
does not install it. When the binary is not available,
`superdex.physics.viewer.mochi_renderer.MOCHI_RENDERER_VIEWER_AVAILABLE` is `False` and
the app scripts run without rendering or recording. Interactive `render_mode="human"`
visualization is not available, so without `--video` the app scripts also run without
rendering.

The scripts under `apps/` have additional requirements. The `apps/envs` benchmarks
require `tqdm>=4.67.1`. The `apps/rllib` training and video scripts require
`torch==2.7.1`, `ray[rllib]==2.49.0`, `moviepy`, `pillow>=10.1` and `tensorboard`.
`torch==2.7.1` publishes no Python 3.14 wheels, so for `apps/rllib` create the
environment with Python 3.12 (`uv sync --python 3.12 --extra core`).
Use the `project_superdex` root as your working directory, then run:

```bash
# apps/envs benchmarks
uv pip install "tqdm>=4.67.1"

# apps/rllib training and video
uv pip install torch==2.7.1 --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install "ray[rllib]==2.49.0" "moviepy" "pillow>=10.1" "tensorboard"
```

These manual installs are not recorded as requested dependencies of the root project,
so running `uv sync` again can remove unlisted packages or restore locked versions.
The `superdex_lab` project is unmanaged by `uv`, so plain `uv run` from its directory
tree uses the existing environment without synchronizing it.

The scripts under `apps/rllib/` import their siblings by bare name. Start in the
`project_superdex` root; the first command changes the working directory to
`superdex_lab/apps/rllib`.

```bash
cd superdex_lab/apps/rllib
uv run python train_samples.py --help
```

Before training with `uv run`, set `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`; otherwise Ray 2.49
stops with a `pyproject.toml is not in the working_dir` error. See
[Training with Ray/RLlib](./rllib.md).

## Running the Tests

Complete the install first, including the [dependencies for apps/](#dependencies-for-apps):
the tests import the `apps/` scripts, so `test/apps/test_benchmark_cli.py` needs `tqdm`
and `test/rllib/test_registry_and_checkpoint.py` needs `ray[rllib]`. The tests also
require `pytest`. Use the `superdex_lab` project root, the directory holding
`pyproject.toml` and `test/`, as your working directory.

Install the test requirement:

```bash
uv pip install pytest
```

Some tests need optional dependencies. The app benchmark tests need `tqdm`, the
RLlib tests need Ray/RLlib, and the policy-export tests need PyTorch. Tests that
need a missing optional package are skipped. To run them too, install the relevant
packages for the [apps](#dependencies-for-apps) or [PyTorch](https://pytorch.org/get-started/locally/).

The packaging tests in `test/packaging/` read the `superdex_lab` project root from the
`SUPERDEX_LAB_SOURCE` environment variable and fail with `KeyError` when it is unset.
Set it to the current directory, then run the test suite from the same directory.
The command imports the installed Lab package before pytest adds the source
checkout to Python's import path. This keeps the checkout from hiding the
compiled runtime in the installed package.

On macOS or Linux:

```bash
export SUPERDEX_LAB_SOURCE="$PWD"
uv run python -I -c "import pytest, superdex.lab; raise SystemExit(pytest.main(['-o', 'pythonpath=.', 'test']))"
```

With PowerShell:

```powershell
$env:SUPERDEX_LAB_SOURCE = (Get-Location).Path
uv run python -I -c "import pytest, superdex.lab; raise SystemExit(pytest.main(['-o', 'pythonpath=.', 'test']))"
```

The batched-stepping tests check that environments sharing a scene produce the
same observations as an environment running on its own. The Allegro tests need
the [bot assets](#bot-assets) to resolve.

## Next Steps

- [Running Example Environments](./running_examples.md)
- [Benchmarking](./benchmarking.md)
- [Authoring a Custom Environment](./environments.mdx)
- [Training with Ray/RLlib](./rllib.md)
