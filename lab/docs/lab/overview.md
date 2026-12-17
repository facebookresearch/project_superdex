---
title: SuperDex Lab
sidebar_label: Overview
---

# SuperDex Lab

SuperDex Lab is a way to train robot control policies with reinforcement learning on
SuperDex Physics. A task is written as data files, the simulation and the task logic run in C++,
and a Python trainer learns from batches of simulated episodes.

SuperDex Lab has three parts:

- **Task files.** A task is a small set of JSON files beside its assets: the scene and robots, what
  the policy observes, what its actions do, the rewards, how an episode ends, and what to
  randomize. You change a task by editing these files, not by writing code. See
  [Task Files](./task_files.md).
- **A trainer.** `superdex-train` (in the `superdex-learning` package) trains a policy with PPO on
  a task, on the CPU, with many simulated robots stepping in parallel. See
  [Training](./training.md).
- **Tools.** `superdex_eval` scores a trained policy on a task. See
  [Evaluating a Policy](./evaluation.md).

The repository includes example tasks with their task files and training settings. Each one has a
page under **Example Tasks** in the sidebar: [Reach](./tasks/reach.md), [Lift](./tasks/lift.md)
and [Wuji In-Hand Reorientation](./tasks/wuji_reorient.md); [Tianji M6 Arm](./tasks/tianji.md) covers
Reach and Wuji in-hand reorientation on a Tianji M6 arm, and [Hand Walking](./tasks/walk.md) has a
hand walk on two fingers.
[Environments](./environments.mdx) lists all 61 release environments, including grasp, regrasp,
throw, object reorientation, in-hand rotation, Baoding balls, the 2x2 speed cube and Unitree G1
walking, which have no example page yet. [Acknowledgements](./acknowledgements.md) credits the
projects the framework and tasks come from.

## What This Release Does and Does not Include

- It trains and evaluates in simulation. It makes no claim that a policy trained here works on a
  real robot.
- It ships no renderer; we will release a bespoke CUDA-based renderer in Q1 2027.
- It ships no trained policies. Train your own with `superdex-train` (see
  [Getting Started](./getting_started.md)). Results quoted in the task READMEs come from our own
  training runs; those policies are not distributed.
- Every example task page has a **Known Limitations** section. Read it before you compare a
  result with another simulator or with a published number.

The [SuperDex Gym](../superdex_gym/intro.md) pages further down the sidebar describe the earlier
Python Gymnasium interface. It is separate from the interface these pages describe.

## Packages

| Package | Install | What it holds |
| :---- | :---- | :---- |
| `superdex-lab` | `pip install superdex-lab` | The C++ task runtime for Python, and the earlier Gym interface |
| `superdex-learning` | `pip install superdex-learning` | The trainer, `superdex-train` |
| C++ tools | Build from the repository with CMake | `superdex_eval`, `superdex_lab_cli`, `superdex_record_episodes` |

The task files and robot assets are not in the packages. Clone the
[Project SuperDex repository](https://github.com/facebookresearch/project_superdex) to get them.
[Getting Started](./getting_started.md) walks through the whole setup.
