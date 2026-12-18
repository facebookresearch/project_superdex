---
title: "Example Task: Reach"
sidebar_label: Reach
mdx:
  format: mdx
---

import useBaseUrl from '@docusaurus/useBaseUrl';
import {FigureRow, FigureVideo} from '@site/src/components/Figure';
import {useVideoSrc} from '@site/src/videoHost';

# Reach

The arm brings its tool point (the gripper, the hand or the bare flange) to a goal position above a
table. One goal is drawn
per episode, and an episode lasts 1 s.

Sources and licences: [Acknowledgements](../acknowledgements.md).

| Lab file | Robot |
| :---- | :---- |
| `reach_fr3_industrial.superdex_lab` | FR3 arm, its flange as the tool point |
| `reach_fr3_2f85_industrial.superdex_lab` | FR3 arm + Robotiq 2F-85 gripper |
| `reach_fr3_wuji_wuji22_skinned_rigidtips_industrial.superdex_lab` | FR3 arm + Wuji Hand 2.2 (right), skin, rigid fingertips |
| `reach_fr3_wuji_left_wuji22_skinned_rigidtips_industrial.superdex_lab` | FR3 arm + left Wuji Hand 2.2, skin, rigid fingertips, in the scene's left slot, posed as the mirror image of the right one |

These are the release labs; each is a lab of the same name without `_industrial`, on the industrial
lab table (see [Environments](../environments.mdx)). All these labs share one task file (`reach.superdex_task`) and one learn file
(`reach.ppo.superdex_learn`). They differ only in the robot. The files are in
[`assets/tasks/reach/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/reach).

<FigureRow cols={2}>
  <FigureVideo
    src={useVideoSrc(useBaseUrl('/img/gallery/'), 'L11')}
    poster={useBaseUrl('/img/gallery/L11.webp')}
    alt="Reach on the FR3 + 2F-85"
  />
  <FigureVideo
    src={useVideoSrc(useBaseUrl('/img/gallery/'), 'L12')}
    poster={useBaseUrl('/img/gallery/L12.webp')}
    alt="Reach on the FR3 + Wuji Hand 2.2"
  />
</FigureRow>

*Clips from simulated episodes of trained policies on the release labs. Image credits are in [Acknowledgements](../acknowledgements.md#images).*

## What the Policy Does

| Part | Setting |
| :---- | :---- |
| Physics and decisions | 500 Hz physics, 50 decisions a second, 50 decisions per episode |
| Goal | One position per episode, drawn in x 0.3 to 0.55 m, y -0.25 to 0.25 m, z 0.1 to 0.35 m in the arm base's frame |
| Arm control | The arm's joint controller (JSC_V3) tracks joint targets. Each action value moves one joint's target by 0.05 rad per unit from the measured joint, clamped to the joint's range. The gripper or hand holds its start pose under its own joint controller |
| Policy observes | Arm joint positions (from the start pose) and speeds, the last action, the tool point and the goal in the arm base's frame. Joint positions and the goal carry uniform noise of ±0.01 (rad and m), joint speeds of ±1.5 rad/s |
| Value network observes | The same values, without noise |
| Rewards | Two terms that grow as the tool point nears the goal: 10 (1 - tanh(d / 0.2)) and 10 (1 - tanh(d / 0.05)) per second, d the distance to the goal |
| Episode ends early | If the arm controller faults, or an arm link presses on the table with more than 10 N |

## Metrics

| Metric | Meaning |
| :---- | :---- |
| `reach/episode_success` | 1 if the tool point came within 5 cm of the goal at any decision of the episode. **This is the success rate to report** |
| `reach/success` | 1 if the tool point is within 5 cm of the goal at the last decision |
| `reach/position_error` | The distance to the goal at the last decision, in m |

## Train and Evaluate

```bash
superdex-train --lab assets/tasks/reach/reach_fr3_2f85_industrial.superdex_lab \
  --learn assets/tasks/reach/reach.ppo.superdex_learn \
  --iterations 1500 --num_envs 256 --threads 16 \
  --log_dir runs/reach_fr3_2f85_industrial
superdex_eval --lab assets/tasks/reach/reach_fr3_2f85_industrial.superdex_lab \
  --variant eval \
  --policy runs/reach_fr3_2f85_industrial/model_<iteration>.superdex_policy \
  --episodes 256 --seed 0 --out eval/reach_fr3_2f85_industrial.jsonl
```

Policies were trained on internal compute; results with the listed settings may vary. See [About reproducing our results](../training.mdx#about-reproducing-our-results).

For the other robots, use `reach_fr3_industrial.superdex_lab` or one of the two Wuji Hand 2.2 labs
in the table above. The learn file trains for 1500 iterations.

## Known Limitations

- **Contacts are undamped.** The scene uses SuperDex Physics' default contact, which has no
  damping. MuJoCo's default contact is critically damped. Reach only touches the table by accident,
  so this mostly matters if you add objects.
- **Success is lenient.** `reach/episode_success` counts an episode if the tool point passes within
  5 cm of the goal once. `reach/success` (at the last decision) is the stricter number.
- **`successRate` reads 0.** Reach has no success ending, so `superdex_eval`'s summary
  `successRate` is always 0. Read `reach/episode_success` instead.
