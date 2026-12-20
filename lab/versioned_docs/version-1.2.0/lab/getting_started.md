---
title: Getting Started with SuperDex Lab
sidebar_label: Getting Started
---

# Getting Started

Install the packages, train a tabletop reaching policy on your CPU, and score it
in five steps.

**Already have a pretrained policy? [Run one episode without training](./evaluation.mdx#try-a-pretrained-policy).**

## 1. Install the Packages

You need CPython 3.12 or newer (the standard build with the GIL). On a minimal Ubuntu install,
install `python3-venv` before creating the virtual environment. Training runs on the CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install superdex-lab superdex-learning
```

`superdex-learning` brings in PyTorch and RSL-RL. To run the network update on a GPU, install a
CUDA build of PyTorch first and pass `--device cuda` to the trainer later. Collection always stays
on the CPU.

## 2. Get the Task Files and Assets

The packages do not include the task files or the robot and scene assets. Clone the repository:

```bash
git clone --branch stable https://github.com/facebookresearch/project_superdex.git
cd project_superdex
```

The `stable` branch matches the latest published release, so its task files match the packages you
installed. Every example task lives in `assets/tasks/<task>/`. Reach is in `assets/tasks/reach/`.

## 3. Train

```bash
superdex-train --lab assets/tasks/reach/reach_fr3_2f85_industrial.superdex_lab \
  --learn assets/tasks/reach/reach.ppo.superdex_learn \
  --iterations 1500 --num_envs 256 --threads 16 \
  --log_dir runs/reach_fr3_2f85_industrial
```

:::note[Run length]
`--iterations` sets the length of the run. Without it, the run takes the learn file's
`max_iterations`; a run with neither is refused.
:::

`--num_envs` is the number of simulated robots each training process steps in parallel, and
`--threads` is the number of CPU threads it uses. Set `--threads` to the number of cores you want
to give the run. The run writes its log, its settings and its checkpoints to `--log_dir`. Run the
same command again to continue an interrupted run. [Training](./training.mdx) explains the run
directory and every option.

## 4. Build the Evaluation Tool

`superdex_eval` is not in the packages yet. Build it with CMake 3.26 or newer from the
repository root, with Ninja. On Linux the build needs Clang 17 or newer, which CMake finds on your
`PATH` by itself unless `CC` or `CXX` is set; if they are, point them at Clang 17 or newer.
Configuring downloads some dependencies, so it needs network access and `git`. The repository
README gives the requirements on each platform.

```bash
cmake -S . -B build -G Ninja -DSUPERDEX_BUILD_LAB=ON -DMOCHI_USE_PYBIND=OFF -DMOCHI_BUILD_DEBUGGER=OFF
cmake --build build --target superdex_eval
```

The two `OFF` options leave out the Python bindings, which `superdex_eval` does not use and which
would otherwise need the Python development headers, and the SuperDex Physics Debugger and its GUI
library, which would otherwise need the X11 development packages, so the tool also builds on a
headless machine. The program is written to `build/bin/superdex_eval`.

## 5. Score the Policy

The 1,500-iteration run above writes its final policy to `model_1499.superdex_policy`. If you
changed the run length, use the final `.superdex_policy` from your run. Score it on 256 episodes:

```bash
build/bin/superdex_eval \
  --lab assets/tasks/reach/reach_fr3_2f85_industrial.superdex_lab --variant eval \
  --policy runs/reach_fr3_2f85_industrial/model_1499.superdex_policy \
  --episodes 256 --seed 0 --out eval/reach_fr3_2f85_industrial.jsonl
```

Pass `--variant eval`: without it, `superdex_eval` runs the training settings. Each line of the
output file is one episode with its metrics. For Reach, read `reach/episode_success` (the gripper
came within 5 cm of the goal during the episode). [Evaluating a Policy](./evaluation.mdx)
explains which number to read for each task.

## Next Steps

- [Task Files](./task_files.mdx): how a task is put together, and how to customize observations, rewards, controllers, and domain randomization.
- [Training](./training.mdx): PPO, DAgger into PPO, multi-process `torchrun`, inline evaluation, and CleanRL / Ray RLlib adapters.
- [Evaluating a Policy](./evaluation.mdx): reading scores and running actuator transfer tests.
- [Extending SuperDex Lab](./extending.mdx): editing data, composing Studio assets, customizing trainers, and adding C++ kinds.
- [Environments](./environments.mdx): browse the release environments in six task families — [In-Hand Reorientation and Speed Cube](./environments/reorientation.mdx), [Walking and Locomotion](./environments/walking.mdx), [In-Hand Rotation and Baoding Balls](./environments/inhand_rotation_baoding.mdx), [Grasping and Lifting](./environments/grasping.mdx), [Throwing](./environments/throwing.mdx), and [Arm Reaching and Obstacle Avoidance](./environments/reaching.mdx).
