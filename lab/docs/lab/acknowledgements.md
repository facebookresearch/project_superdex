---
title: Acknowledgements
---

# Acknowledgements

## Frameworks

SuperDex Lab's task framework adopts and improves upon the design of [Isaac
Lab](https://github.com/isaac-sim/IsaacLab) and [mjlab](https://github.com/mujocolab/mjlab): a task
is put together from observation, action, reward, termination, event, command and curriculum terms,
and its settings live in schema-validated JSON configuration rather than code, running inside a
single C++ runtime shared with real-robot controllers. Its example tasks include tasks first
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
| mjlab_hand | The dexterous-hand task family in `superdex_lab/tasks/dexhand/`: adapted C++ code; its labs in `assets/tasks/` (`baoding`, `grasp`, `inhand_rotation`, `object_reorientation`, `regrasp`, `throw`, `wuji_floating`), including the Sharpa Wave labs (`InHand-Rotation-Sharpa-Right`, `Baoding-Sharpa-Tilt`) | [github.com/ruoyiqiao/mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) | `28427c4` | Apache-2.0 |
| IsaacGymEnvs (NVIDIA) | The DexPBT tracker and throw stages of the dexterous-hand task family, through mjlab_hand: re-implemented, no code copied | [github.com/isaac-sim/IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) | `aeed298` | BSD-3-Clause |

Project SuperDex's own tasks build on the ones above: the 2x2 speed cube (`assets/tasks/cube2x2/`), hand walking (`wuji_walk`, `sharpa_walk`, on Unitree-G1-Flat), obstacle reach (on PolicyIK), and the FR3 and Tianji M6 arm versions of the Wuji reorientation and mjlab_hand tasks.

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

The films show the first successful episode in recording order. The first
lift panel shows episodes 0–4 in order, all successful. Percentages come
from separate evaluation runs. The criterion depends on the task.
For example, the cube and ball clips report the fraction of episodes
without a drop. The pose clips use the coarse reach tolerance.

The landing video, family clips, gallery clips, and stills show simulations of the release labs, rendered in a showcase scene that is visual only. In the `_industrial` labs the lab table and the trash can are part of the physics.

| Model | Shown in | Source | Licence |
| :---- | :---- | :---- | :---- |
| Storage racks, utility bench | The room of the `_industrial` labs | NVIDIA SimReady (`simready-rack_f10`, `simready-furniture_workbench_standard_d01`) via the [Sand3D SimReady dataset](https://huggingface.co/datasets/Sandflow/sand3d-simready), retextured and rescaled | CC BY 4.0 |
| Chair, cartons | The room of the `_industrial` labs | NVIDIA SimReady (`simready_chair_surgical_a01`, `simready-box_flat_brown_b09`), rescaled | See `assets/prefabs/r3_lab_dressing/README.md` |
| Room walls and floor, lab table | The room of the `_industrial` labs | Meta Platforms, Inc. | See `assets/prefabs/r3_lab_dressing/README.md` and `assets/prefabs/lab_fixtures/README.md` |
| Trash can | Throwing video, catalog poster, and throw labs | [Trash Can](https://sketchfab.com/3d-models/trash-can-0ad3407cd8104ba58f71885c0e58ca9a) by Yury Misiyuk on Sketchfab, retextured and resized | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The side-mount and shoulder-mount Tianji M6 labs mount the arm on the Tianji PRO stand (credited under Robot Models). The palm-down reorientation lab has the arm on its own, with no stand.
