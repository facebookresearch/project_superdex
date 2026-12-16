# SuperDex Lab

[SuperDex Lab](https://projectsuperdex.com/lab/) provides the lab runtime for learning on
Project SuperDex, and Gymnasium-based environment and benchmarking surfaces.

```bash
pip install superdex-lab
```

On a Mac its wheel needs macOS 14 or newer.

It carries the `superdex.lab` package:

- The C++ lab runtime for Python trainers: task envs built from lab files, the collector,
  policies (`superdex.lab.Collector`, `superdex.lab.MlpPolicy`, ...). The `superdex-learning`
  distribution's `superdex-train` trains on it. Its native module uses the physics and robotics
  libraries of `superdex-physics` and `superdex-robotics`; it is single precision only.
- `superdex.lab.artifacts` and `superdex.lab.tools`: writing policy files and near-limit goal pools
  (`superdex-near-limit-goals`).
- `superdex.lab.gym`: reinforcement-learning environments, reference benchmark tasks, and the
  vectorized runners built on `superdex-robotics`.

The C++ apps (`superdex_lab_cli`, `superdex_eval`, `superdex_record_episodes`, `superdex_clip`,
`superdex_pose_pools`) and the tests build with CMake from the repository root. Clips of a policy are
replays: `superdex_record_episodes` records its episodes, and superdex_web's `superdex_replay_export`
and `superdex_replay_render` turn them into embeds and videos.

```bash
cmake -S . -B build -DSUPERDEX_BUILD_LAB=ON -DMOCHI_BUILD_TESTS=ON \
  -DMOCHI_BUILD_DEBUGGER=OFF -DMOCHI_USE_PYBIND=OFF
cmake --build build
ctest --test-dir build -R superdex_lab
```

This headless build skips the Physics Debugger and Python bindings. For Studio or the debugger,
see the [GUI build prerequisites](../README.md#install-pre-requisites).

The benchmark assets are not included with `pip install superdex-lab`. Clone the
[Project SuperDex repository](https://github.com/facebookresearch/project_superdex)
and set `SUPERDEX_ASSETS_PATH=<path-to-project_superdex>/assets` before running a
benchmark environment. See the
[setup guide](https://projectsuperdex.com/lab/docs/superdex_gym/setup/) for complete
instructions.

See the [repository README](https://github.com/facebookresearch/project_superdex#readme)
for the full list of SuperDex distributions.

## License

First-party code in this distribution is Apache-2.0 licensed; see
[LICENSE](https://github.com/facebookresearch/project_superdex/blob/main/LICENSE). Third-party
dependencies retain their own terms. Some source files adapt code from mjlab, unitree_rl_mjlab,
wuji-mjlab and mjlab_hand, and follow the design of Isaac Lab and IsaacGymEnvs; each says so and
keeps the original copyright notice. Their licenses and notices are in
[thirdparty_licenses](https://github.com/facebookresearch/project_superdex/blob/main/superdex_lab/thirdparty_licenses/NOTICE.md).
