---
title: "Example task: Wuji in-hand reorientation"
sidebar_label: Wuji in-hand reorientation
---

# Wuji in-hand reorientation

A Wuji Hand 2 turns a 5.4 cm cube to a sequence of goal orientations without dropping it. Each
time the cube holds a goal, a new one follows. The task follows wuji-mjlab's `WujiHand2_Reorient`
and `WujiHand2_Reorient_PalmDown` tasks, written as SuperDex Lab data with their terms in C++.

:::info[Credits]

The task, its terms and its constants (the Wuji Hand 2 actuator gains, effort limits, rewards and
the cage rule) follow [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) by Wuji Technology
Co., Ltd., Apache-2.0, at its [v2026.9.27](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.9.27) release. The hand model is Wuji Technology's Wuji Hand 2 description (MIT). See
[Acknowledgements](../acknowledgements.md).

:::

| Lab file | Robot | Setup |
| :---- | :---- | :---- |
| `wuji_reorient.superdex_lab` | Wuji hand (right), palm up | Keeps wuji-mjlab's contact and joint settings, for comparison with it |
| `wuji_reorient_palm_down.superdex_lab` | Wuji hand (right), palm down | The cube is handed into the palm-down hand by a force that fades out over the first 10 decisions, and gravity is phased in during training |
| `wuji_reorient_skinned.superdex_lab` | Wuji hand (right) with its skin, palm up | A deformable skin stands in for the fingers' proximal, middle and tip links. Its contacts with the cube count toward the finger link whose bone lies nearest, so the hand's contact terms see them |
| `wuji_arm_reorient_fr3.superdex_lab` | FR3 arm + Wuji hand (right), palm up | The policy also moves the arm's flange, 1 cm and 0.05 rad per unit of action each decision, kept within a 10 cm box and a 0.6 rad tilt of its start. The arm's IK controller tracks it |
| `wuji_arm_reorient_fr3_left.superdex_lab` | FR3 arm + left Wuji hand | As above, for the left hand |

Every lab builds on `wuji_reorient.base.superdex_lab`, the task they share, and trains with
`wuji_reorient.ppo.superdex_learn` (5000 iterations, sized for 8,192 environments in all). The
palm-down, skinned and arm labs use the robots' own contact and joint settings. The files are in
[`assets/tasks/wuji_reorient/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/wuji_reorient).

:::note[Hand model]

These labs use the Wuji Hand 2 model.

:::

![Wuji hand, palm up](./media/wuji_reorient_wide.jpg)
![Wuji hand, palm down](./media/wuji_reorient_palm_down_wide.jpg)
![FR3 + Wuji hand](./media/wuji_arm_reorient_fr3_wide.jpg)

*Rendered in the “Modern Scandinavian Kitchen Island” room model by QuarizonStudio ([Sketchfab](https://sketchfab.com/3d-models/modern-scandinavian-kitchen-island-a9738f4e651b4779acdddcfbb89516f6)), licensed CC BY (version as stated on the model page); simplified and re-textured. The bench is the SuperDex workbench model by Meta Platforms, Inc. (CC BY 4.0), with an oak texture derived from “Oak Veneer 05” by Jenelle van Heerden (Poly Haven, CC0 1.0); it is drawn in place of the task's table. Arm stand: Tianji stand simulation assets derived from CAD supplied by Tianji Intelligent System Co., LTD. Adapted by Meta for Project SuperDex. Licensed under CC BY 4.0. Drawn here scaled (about 15% shorter) under every arm, including the FR3; the training environments do not mount the arms on it. The room, stand and props are illustrative and are not part of the task's scene.*

## On the Wuji Hand 2.2

The same tasks also run on the Wuji Hand 2.2. The labs build on the same base lab and task files,
so the task, its rewards and its metrics are as above; apart from the start check and the extra
play variant below, only the hand differs. Most labs use the 2.2 hand with its deformable skin and
five rigid fingertip pads (`_skinned_rigidtips`); one palm-down lab uses the hand without skin.

| Lab file | Robot | Hand |
| :---- | :---- | :---- |
| `wuji_reorient_wuji22_skinned_rp_rigidtips.superdex_lab` | Wuji hand (right), palm up | 2.2, skin, rigid fingertips |
| `wuji_reorient_palm_down_wuji22_skinned_rigidtips.superdex_lab` | Wuji hand (right), palm down | 2.2, skin, rigid fingertips |
| `wuji_reorient_palm_down_wuji22.superdex_lab` | Wuji hand (right), palm down | 2.2, no skin |
| `wuji_arm_reorient_fr3_wuji22_skinned_rigidtips.superdex_lab` | FR3 arm + Wuji hand (right), palm up | 2.2, skin, rigid fingertips |
| `wuji_arm_reorient_fr3_left_wuji22_skinned_rigidtips.superdex_lab` | FR3 arm + left Wuji hand | 2.2, skin, rigid fingertips |
| `wuji_arm_reorient_tianji_side_wuji22_skinned_rigidtips.superdex_lab` | Tianji M6, side mount + Wuji hand (right), palm up; the arm and mount as in the [Tianji M6](tianji.md) side-mount lab | 2.2, skin, rigid fingertips |

The palm-up hand lab adds a `play_release` variant with the `play` settings of
`wuji_reorient.superdex_lab`: 60 s episodes, with no observation noise, no randomization drawn at
startup, no pushes and no encoder offset. Its own `play` variant keeps the pushes. The three arm labs
check starts more strictly: a start with a cube corner inside any rigid hand link is redrawn (up to
100 times). The lab files are in
[`assets/tasks/wuji_reorient/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/wuji_reorient);
the shared robot files are in
[`assets/tasks/wuji22/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/wuji22).

Credit: the Wuji Hand 2.2 model is Wuji Technology's Wuji Hand 2.2 description
([wuji-description](https://github.com/wuji-technology/wuji-description) @ `4feaeb69`), MIT. The
skin assets of the skinned variants are by Meta Platforms, Inc., under the same MIT License.

## What the policy does

| Part | Setting |
| :---- | :---- |
| Physics and decisions | 200 Hz physics (BDF2), 20 decisions a second, 50 s episodes (1000 decisions). Training episodes start at a random step |
| Goal | A goal orientation counts as reached when the cube stays within 0.2 rad of it for 5 decisions. The next goal follows 20 decisions later |
| Hand control | Each action sets the 20 finger joint targets directly, as an offset from a default grasp (scale 0.5), within 0.9 of the joint limits, after a 0.4 s warm-up |
| Policy observes | Finger joint positions and target errors, the cube's position and its rotation error from the goal, and the last action, over the last 3 decisions, with noise and occasional outliers on the cube |
| Value network observes | The same without noise, plus joint speeds, fingertip positions, the cube's pose and speeds, pushes, progress and randomization settings |
| Disturbances | At each reset the palm tilts by a random pitch. From 3 s on, the cube is pushed every 0.6 to 1.8 s |
| Randomization | Friction, masses, cube size and mass, finger shape, actuator stiffness and damping, and a small joint encoder offset |
| Episode ends early | When the cube stays out of the hand's grasp area too long (wuji-mjlab's cage rule) |

## Metrics

| Metric | Meaning |
| :---- | :---- |
| `reorient_command/goal_reach_count` | Goals reached in the episode. **The result to report** |
| `reorient_command/ori_error` | The cube's rotation error from the current goal at the last decision, in rad |
| `cube_survival_steps` | The episode's running decision count, averaged over its decisions: about half the number of decisions the episode lasted, so it is lower when the cube is dropped early |
| `cage_escape_frequency` | The share of the episode's decisions in which the cage rule's counter of decisions outside the grasp area is above 0 |

## Train and evaluate

```bash
superdex-train \
  --lab assets/tasks/wuji_reorient/wuji_reorient.superdex_lab \
  --learn assets/tasks/wuji_reorient/wuji_reorient.ppo.superdex_learn \
  --iterations 5000 --num_envs 256 --threads 16 \
  --log_dir runs/wuji_reorient
superdex_eval \
  --lab assets/tasks/wuji_reorient/wuji_reorient.superdex_lab \
  --variant eval \
  --policy runs/wuji_reorient/model_<iteration>.superdex_policy \
  --episodes 256 --seed 0 --out eval/wuji_reorient.jsonl
```

Use the same learn file for the other labs. The `play` variant, for watching a policy, drops noise
and startup randomization. In `wuji_reorient.superdex_lab` it also drops pushes and runs 60 s
episodes.

## Known limitations

- **Contacts are undamped.** A dropped cube bounces. The opt-in `damped` and `eval_damped`
  variants add 1 s/m of normal contact damping on the hand and the cube; the example policies do
  not use them.
- **An IK failure does not end an episode (arm labs).** In the FR3 arm labs, the arm follows its
  flange command through a differential IK step. A failed IK step does not end the episode; an arm
  controller fault does.
- **The palm-down start differs from wuji-mjlab.** The palm tilt turns gravity but not the cube's
  spawn point, so the cube is handed into the tilted hand at a fixed point in the wrist frame. The
  reset grasp also opens wider. Both make more starts hold the cube.
- **`successRate` counts one goal, or reads 0.** The five Wuji Hand 2 (Beta 1) labs on this page
  (`wuji_reorient`, `wuji_reorient_palm_down`, `wuji_reorient_skinned`, `wuji_arm_reorient_fr3` and
  `wuji_arm_reorient_fr3_left`) name `reorient_command/goal_reach_count` as their `successMetric`,
  so `superdex_eval`'s summary `successRate` is the share of episodes that reach at least one goal.
  The six Wuji Hand 2.2 labs name none and have no success ending, so their `successRate` is always
  0. In every lab, report `reorient_command/goal_reach_count` itself.
