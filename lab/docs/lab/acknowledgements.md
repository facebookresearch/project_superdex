---
title: Acknowledgements
---

# Acknowledgements

## Frameworks

SuperDex Lab's task framework follows the design of [Isaac
Lab](https://github.com/isaac-sim/IsaacLab) and [mjlab](https://github.com/mujocolab/mjlab): a task
is put together from observation, action, reward, termination, event, command and curriculum terms,
and its settings live in configuration rather than code. Its example tasks include tasks first
written for mjlab-based projects, listed below. SuperDex Lab writes them as task files with their
terms in C++. A few source files adapt code from mjlab, from the projects below or, in
superdex_learning's trainer, from RSL-RL and PFRL; each names its source and keeps its copyright
notice where it has one. The license texts and notices, Isaac Lab's and IsaacGymEnvs's included, are
in `superdex_lab/thirdparty_licenses/` and `superdex_learning/thirdparty_licenses/`.

| Project | Repository | Copyright | Licence |
| :---- | :---- | :---- | :---- |
| Isaac Lab | [github.com/isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab) | The Isaac Lab Project Developers | BSD-3-Clause |
| mjlab | [github.com/mujocolab/mjlab](https://github.com/mujocolab/mjlab) | The mjlab Developers | Apache-2.0 |
| RSL-RL | [github.com/leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl) | ETH Zurich and NVIDIA CORPORATION | BSD-3-Clause |
| PFRL | [github.com/pfnet/pfrl](https://github.com/pfnet/pfrl) | Preferred Networks, Inc. | MIT |

## Task Sources

| Source | Used for | Repository | Commit | Licence |
| :---- | :---- | :---- | :---- | :---- |
| wuji-mjlab (Wuji Technology Co., Ltd.) | [Wuji In-Hand Reorientation](./tasks/wuji_reorient.md): the `WujiHand2_Reorient` and `WujiHand2_Reorient_PalmDown` tasks, their terms and constants (Wuji Hand 2 actuator gains, effort limits, rewards, the cage rule) and adapted C++ code (`superdex_lab/tasks/reorient/`); [Hand Walking](./tasks/walk.md): the Wuji labs' actuator gains and effort limits; the reorientation task that Project SuperDex's 2x2 speed cube labs (`assets/tasks/cube2x2/`) build on | [github.com/wuji-technology/wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) | Release [v2026.9.27](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.9.27) | Apache-2.0 |
| mjlab_manipulation | [Reach](./tasks/reach.md) and [Lift](./tasks/lift.md): task design (goal ranges, rewards, terminations and PPO settings); reimplemented, no code copied | [github.com/omarrayyann/mjlab_manipulation](https://github.com/omarrayyann/mjlab_manipulation) | `7564cd6` | — |
| PolicyIK (New York University), [arXiv 2611.05372](https://arxiv.org/abs/2611.05372) | The pose-reaching lab in `assets/tasks/policyik/`: terms and constants, adapted C++ code; the pose expert in `superdex_lab/tasks/reach/` | [github.com/Tinaliu0123/PolicyIK](https://github.com/Tinaliu0123/PolicyIK) | `22f3a5cd` | Apache-2.0 |
| openarm_isaac_lab (Enactic, Inc.) | The pose-reaching lab in `assets/tasks/policyik/`, through PolicyIK, which builds on it | [github.com/enactic/openarm_isaac_lab](https://github.com/enactic/openarm_isaac_lab) | `bad82e23` | Apache-2.0 |
| unitree_rl_mjlab | [Hand Walking](./tasks/walk.md): the velocity-tracking task Unitree-G1-Flat (its terms, rewards, fall ending and PPO settings), remapped to the hands; the Unitree G1 walking labs in `assets/tasks/g1_velocity_flat/`; adapted C++ code (`superdex_lab/tasks/locomotion/`), much of it mjlab's | [github.com/unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) | `1425b15` | Apache-2.0 |
| mjlab | The `mjlab` diff-IK action filter: adapted C++ code; the YAM lift-cube lab in `assets/tasks/yam_lift_cube/`: its task, terms and constants and the YAM actuator gains | [github.com/mujocolab/mjlab](https://github.com/mujocolab/mjlab) | Release [v1.6.0](https://github.com/mujocolab/mjlab/releases/tag/v1.6.0) | Apache-2.0 |
| mjlab_hand | The dexterous-hand task family in `superdex_lab/tasks/dexhand/`: adapted C++ code; its labs in `assets/tasks/` (`baoding`, `grasp`, `inhand_rotation`, `object_reorientation`, `regrasp`, `throw`, `wuji_floating`), including the Sharpa Wave labs (InHand-Rotation-Sharpa-Right, Baoding-Sharpa-Tilt) | [github.com/ruoyiqiao/mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) | `28427c4` | Apache-2.0 |
| IsaacGymEnvs (NVIDIA) | The DexPBT tracker and throw stages of the dexterous-hand task family, through mjlab_hand: re-implemented, no code copied | [github.com/isaac-sim/IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) | `aeed298` | BSD-3-Clause |

Project SuperDex's own tasks, built on the sources above: the 2x2 speed cube, hand walking,
obstacle reach, and the versions of the hand tasks on the FR3 and Tianji M6 arms.

## Robot Models

| Robot | Source | Licence |
| :---- | :---- | :---- |
| Wuji Hand 2 (Beta 1) | Wuji Technology, [github.com/wuji-technology/wuji-description](https://github.com/wuji-technology/wuji-description) @ `1407beed` | MIT |
| Sharpa Wave (wave_01) hand ([Hand Walking](./tasks/walk.md), and the hand model of mjlab_hand's Sharpa in-hand rotation and Baoding labs) | Sharpa Group, [github.com/sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) @ `d323b371`. Copyright 2025 Sharpa Group. The bot files, render and collision models were modified by Meta Platforms, Inc. and affiliates from the upstream MJCF and STL meshes and are released under the same Apache License, Version 2.0. | Apache-2.0 |
| Wuji Hand 2.2 | Wuji Technology, [github.com/wuji-technology/wuji-description](https://github.com/wuji-technology/wuji-description) @ `4feaeb69`; the skin assets of the skinned variants by Meta Platforms, Inc., under the same MIT License. | MIT |
| Tianji M6 arm ([Tianji M6 Arm](./tasks/tianji.md), and the Tianji grasp, regrasp, throw, in-hand rotation and Baoding balls labs) | Tianji arm simulation assets derived from CAD supplied by Tianji Intelligent System Co., LTD. Adapted by Meta for Project SuperDex. Licensed under CC BY 4.0. | CC BY 4.0 |
| Tianji PRO stand and shoulder (the side-mount and shoulder-mount labs) | Tianji stand simulation assets derived from CAD supplied by Tianji Intelligent System Co., LTD. Adapted by Meta for Project SuperDex. Licensed under CC BY 4.0. Tianji shoulder simulation assets derived from CAD supplied by Tianji Intelligent System Co., LTD. Adapted by Meta for Project SuperDex. Licensed under CC BY 4.0. | CC BY 4.0 |

The other robots' sources and licences are in each robot's README and LICENSE in `assets/bots/`.

## Images

The example task pages and the Environments page show renders in the
[“Modern Scandinavian Kitchen Island”](https://sketchfab.com/3d-models/modern-scandinavian-kitchen-island-a9738f4e651b4779acdddcfbb89516f6) room model by QuarizonStudio on Sketchfab, licensed
CC BY (version as stated on the model page). The model was simplified and re-textured for the
renders. The room, stands and props are illustrative and are not part of the tasks' scenes.

The renders also use these object models:

| Model | Shown in | Source | Licence |
| :---- | :---- | :---- | :---- |
| Workbench | Every render: the bench, drawn in place of the task's table | Meta Platforms, Inc. The oak texture is derived from [Oak Veneer 05](https://polyhaven.com/a/oak_veneer_05) by Jenelle van Heerden, Poly Haven (CC0 1.0). | CC BY 4.0 |
| Box and Block Test blocks | [Lift](./tasks/lift.md): the red cube | Meta Platforms, Inc. Modelled after a commercial Sammons Preston Box and Block Test kit; the geometry is Meta's own. | CC BY 4.0 |

Arm stand: Tianji stand simulation assets derived from CAD supplied by Tianji Intelligent System Co., LTD. Adapted by Meta for Project SuperDex. Licensed under CC BY 4.0. On the Environments page and the Reach, Lift and Wuji In-Hand Reorientation pages it is drawn scaled (about 15% shorter) under every arm, including the FR3; those training environments do not mount the arms on it. The side-mounted Tianji M6 labs do mount the arm on the stand and its shoulder (see [Tianji M6 Arm](./tasks/tianji.md)).

The workbench and block models' README and LICENSE are in their folders under `assets/prefabs/`.
