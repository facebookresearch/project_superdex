---
title: "Example Task: Wuji In-Hand Reorientation"
sidebar_label: Wuji In-Hand Reorientation
mdx:
  format: mdx
---

import useBaseUrl from '@docusaurus/useBaseUrl';
import {FigureRow, FigureVideo} from '@site/src/components/Figure';
import {useVideoSrc} from '@site/src/videoHost';

# Wuji In-Hand Reorientation

A Wuji Hand 2.2 turns a 5.4 cm cube to a sequence of goal orientations without dropping it. Each
time the cube holds a goal, a new one follows. The task follows wuji-mjlab's `WujiHand2_Reorient`
and `WujiHand2_Reorient_PalmDown` tasks, written as SuperDex Lab data with their terms in C++.

Sources and licences: [Acknowledgements](../acknowledgements.md).

| Lab file | Robot | Setup |
| :---- | :---- | :---- |
| `wuji_reorient_wuji22_skinned_rp_rigidtips.superdex_lab` | Wuji Hand 2.2 (right), skin, rigid fingertips, palm up | Adds a `play_release` variant (see below) |
| `wuji_reorient_palm_down_wuji22_skinned_rigidtips.superdex_lab` | Wuji Hand 2.2 (right), skin, rigid fingertips, palm down | The cube is handed into the palm-down hand by a force that fades out over the first 10 decisions, and gravity is phased in during training |
| `wuji_reorient_palm_down_wuji22.superdex_lab` | Wuji Hand 2.2 (right), no skin, palm down | As above |
| `wuji_arm_reorient_fr3_wuji22_skinned_rigidtips.superdex_lab` | FR3 arm + Wuji Hand 2.2 (right), skin, rigid fingertips, palm up | The policy also moves the arm's flange, 1 cm and 0.05 rad per unit of action each decision, kept within a 10 cm box and a 0.6 rad tilt of its start. The arm's IK controller tracks it |
| `wuji_arm_reorient_fr3_left_wuji22_skinned_rigidtips.superdex_lab` | FR3 arm + left Wuji Hand 2.2, skin, rigid fingertips | As above, for the left hand |
| `wuji_arm_reorient_tianji_side_wuji22_skinned_rigidtips.superdex_lab` | Tianji M6, side mount + Wuji Hand 2.2 (right), skin, rigid fingertips, palm up | As the FR3 arm lab; the arm and mount as in the [Tianji M6](tianji.md) side-mount lab |
| `wuji_arm_reorient_palm_down_wuji22_skinned_rigidtips.superdex_lab` | Tianji M6 arm alone + Wuji Hand 2.2 (right), skin, rigid fingertips, palm down | See [Tianji M6 Arm](tianji.md) |

Every lab builds on `wuji_reorient.base.superdex_lab`, the task they share, and trains with
`wuji_reorient.ppo.superdex_learn` (5000 iterations, sized for 8,192 environments in all). The labs
use the robots' own contact and joint settings. The files are in
[`assets/tasks/wuji_reorient/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/wuji_reorient).

<FigureRow cols={3}>
  <FigureVideo
    src={useVideoSrc(useBaseUrl('/img/gallery/'), 'L01')}
    poster={useBaseUrl('/img/gallery/L01.webp')}
    alt="Wuji Hand 2.2, palm up"
  />
  <FigureVideo
    src={useVideoSrc(useBaseUrl('/img/gallery/'), 'L02')}
    poster={useBaseUrl('/img/gallery/L02.webp')}
    alt="Wuji Hand 2.2, palm down"
  />
  <FigureVideo
    src={useVideoSrc(useBaseUrl('/img/gallery/'), 'L04')}
    poster={useBaseUrl('/img/gallery/L04.webp')}
    alt="FR3 + Wuji Hand 2.2"
  />
</FigureRow>

*Clips from simulated episodes of trained policies on the release labs. Image credits are in [Acknowledgements](../acknowledgements.md#images).*

## On the Wuji Hand 2.2

Most labs use the 2.2 hand with its deformable skin and five rigid fingertip pads
(`_skinned_rigidtips`); one palm-down lab uses the hand without skin. Apart from the start check
and the extra play variant below, the labs share the task, its rewards and its metrics.

The palm-up hand lab adds a `play_release` variant with the `play` settings of
`wuji_reorient.superdex_lab`: 60 s episodes, with no observation noise, no randomization drawn at
startup, no pushes and no encoder offset. Its own `play` variant keeps the pushes. The FR3 and
side-mount arm labs check starts more strictly: a start with a cube corner inside any rigid hand
link is redrawn (up to 100 times). The shared robot files are in
[`assets/tasks/wuji22/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/wuji22).

## What the Policy Does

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

## Train and Evaluate

```bash
superdex-train \
  --lab assets/tasks/wuji_reorient/wuji_reorient_wuji22_skinned_rp_rigidtips.superdex_lab \
  --learn assets/tasks/wuji_reorient/wuji_reorient.ppo.superdex_learn \
  --iterations 5000 --num_envs 256 --threads 16 \
  --log_dir runs/wuji_reorient_wuji22_skinned_rp_rigidtips
superdex_eval \
  --lab assets/tasks/wuji_reorient/wuji_reorient_wuji22_skinned_rp_rigidtips.superdex_lab \
  --variant eval \
  --policy runs/wuji_reorient_wuji22_skinned_rp_rigidtips/model_<iteration>.superdex_policy \
  --episodes 256 --seed 0 --out eval/wuji_reorient_wuji22_skinned_rp_rigidtips.jsonl
```

Policies were trained on internal compute; results with the listed settings may vary. See [About reproducing our results](../training.mdx#about-reproducing-our-results).

Use the same learn file for the other labs. The `play` variant, for watching a policy, drops noise
and startup randomization. The palm-up lab's `play_release` variant also drops pushes and runs 60 s
episodes.

## Known Limitations

- **Contacts are undamped.** A dropped cube bounces. The opt-in `damped` and `eval_damped`
  variants add 1 s/m of normal contact damping on the hand and the cube; the example policies do
  not use them.
- **An IK failure does not end an episode (arm labs).** In the FR3 arm labs, the arm follows its
  flange command through a differential IK step. A failed IK step does not end the episode; an arm
  controller fault does.
- **The palm-down start differs from wuji-mjlab.** The palm tilt turns gravity but not the cube's
  spawn point, so the cube is handed into the tilted hand at a fixed point in the wrist frame. The
  reset grasp also opens wider. Both make more starts hold the cube.
- **`successRate` counts one goal, or reads 0.** Of the labs on this page, only
  `wuji_arm_reorient_palm_down_wuji22_skinned_rigidtips` names `reorient_command/goal_reach_count`
  as its `successMetric`, so its `superdex_eval` summary `successRate` is the share of episodes that
  reach at least one goal. The other six name none and have no success ending, so their
  `successRate` is always 0. In every lab, report `reorient_command/goal_reach_count` itself.
