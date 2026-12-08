---
title: "Example task: Lift"
sidebar_label: Lift
---

# Lift

An FR3 arm with a Robotiq 2F-85 gripper picks up a 5 cm cube from a table and brings it to a goal
in the air. An episode lasts 1 s.

:::info[Credits]

The task design follows the Lift task of mjlab_manipulation (commit `7564cd6`). It is
reimplemented; no code is copied. See [Acknowledgements](../acknowledgements.md).

:::

| Lab file | What it is |
| :---- | :---- |
| `lift_fr3_2f85.superdex_lab` | The lab, with each actor's default friction model (elasto-plastic friction on) |

It uses `lift.superdex_task` and `lift.ppo.superdex_learn`. The files are in
[`assets/tasks/lift/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/lift).

:::note[Example task]

This page shows how the Lift lab is set up, trained and scored. No trained policy comes with it,
and the commands below don't establish a success benchmark.

:::

![Lift on the FR3 + 2F-85](./media/lift_fr3_home_wide.jpg)

*Rendered in the “Modern Scandinavian Kitchen Island” room model by QuarizonStudio ([Sketchfab](https://sketchfab.com/3d-models/modern-scandinavian-kitchen-island-a9738f4e651b4779acdddcfbb89516f6)), licensed CC BY (version as stated on the model page); simplified and re-textured. The bench is the SuperDex workbench model by Meta Platforms, Inc. (CC BY 4.0), with an oak texture derived from “Oak Veneer 05” by Jenelle van Heerden (Poly Haven, CC0 1.0); it is drawn in place of the task's table. The cube is drawn with the red block model from the SuperDex Box and Block Test set by Meta Platforms, Inc. (CC BY 4.0). Arm stand: Tianji stand simulation assets derived from CAD supplied by Tianji Intelligent System Co., LTD. Adapted by Meta for Project SuperDex. Licensed under CC BY 4.0. Drawn here scaled (about 15% shorter) under every arm, including the FR3; the training environments do not mount the arms on it. The room, stand and props are illustrative and are not part of the task's scene.* The image is from a run that starts with the arm's elbow out, not from the lab above.

## What the policy does

| Part | Setting |
| :---- | :---- |
| Physics and decisions | 100 Hz backward Euler physics, 50 decisions a second, 50 decisions per episode. Variant `eval500` runs physics at 500 Hz |
| Cube | 5 cm, 0.1 kg, placed at rest in x 0.4 to 0.5 m, y -0.15 to 0.15 m with any rotation about the vertical, in the arm base's frame |
| Goal | One position for the cube's center per episode, in x 0.4 to 0.6 m, y -0.25 to 0.25 m, z 0.15 to 0.35 m |
| Arm control | Each action moves the gripper's position target by 0.05 m per unit from where the gripper is. A differential IK step turns the target into joint targets every physics step, and an inverse-dynamics joint controller tracks them with the arm's full effort limits. The gripper's closure is a separate action value, clamped to 0 to 1 |
| Policy observes | Arm joint positions and speeds, the last action, the cube's position and orientation, the goal, the gripper joints and the gripper position. Some values carry uniform noise |
| Value network observes | The same values, without noise |
| Rewards | Reaching the cube; a bonus while the cube is lifted (off the table, gripper within 6 cm); two terms that grow as the lifted cube nears the goal |
| Randomization | Each fingertip's friction coefficient is drawn between 0.3 and 1.5, once per simulated robot |
| Episode ends early | If the arm controller faults, or an arm link presses on the table with more than 10 N |

## Metrics

| Metric | Meaning |
| :---- | :---- |
| `lift/episode_success` | 1 if the cube's center came within 5 cm of the goal at any decision of the episode. **This is the success rate to report** |
| `lift/at_goal` | 1 if the cube is within 5 cm of the goal at the last decision |
| `lift/position_error` | The cube's distance to the goal at the last decision, in m |
| `lift/object_height` | The cube's mean height over the episode |

## Train and evaluate

```bash
superdex-train \
  --lab assets/tasks/lift/lift_fr3_2f85.superdex_lab \
  --learn assets/tasks/lift/lift.ppo.superdex_learn \
  --iterations 1500 --num_envs 256 --threads 16 --log_dir runs/lift
superdex_eval \
  --lab assets/tasks/lift/lift_fr3_2f85.superdex_lab \
  --variant eval \
  --policy runs/lift/model_<iteration>.superdex_policy \
  --episodes 256 --seed 0 --out eval/lift.jsonl
```

## Known limitations

- **Success is lenient.** `lift/episode_success` counts an episode if the cube passes within 5 cm
  of the goal at a single decision. `lift/at_goal` (at the last decision) is the stricter number.
- **`successRate` reads 0.** Lift has no success ending, so `superdex_eval`'s summary
  `successRate` is always 0. Read `lift/episode_success` instead.
- **No joint speed limit.** The IK step limits how far each joint target may lead the joint (0.5
  rad), not how fast the joint moves. The arm can move faster than the FR3's rated joint speeds.
- **The solver often stops at its iteration cap.** At 100 Hz with backward Euler, most physics
  steps stop at the 4-iteration Newton cap before the solver's tolerance. Raising the cap changes
  results only slightly, but it does change them.
- **Contacts are undamped,** as in every example task. MuJoCo's default contact is critically
  damped.
- **Friction randomization is narrower than it looks.** SuperDex Physics combines two surfaces'
  friction by their geometric mean, so a fingertip draw of 0.3 to 1.5 against the cube's 1.0 gives
  an effective range of about 0.55 to 1.22. Only the fingertips are randomized; the gripper's other
  finger links, which carry much of the grasp, keep their friction.
- **Friction model.** The lab uses elasto-plastic friction. MuJoCo has no elasto-plastic friction
  model, so the lab doesn't match MuJoCo's friction.
