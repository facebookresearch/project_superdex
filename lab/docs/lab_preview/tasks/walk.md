---
title: "Example task: Hand walking"
sidebar_label: Hand walking
---

# Hand walking

A free robot hand, turned upside down, walks on two fingertips at a commanded speed and heading.
The other three fingers do not touch the ground; they are carried as arms. The task is a
legged velocity-tracking task scaled down to the hand: its gait and rewards are the upstream task's,
scaled to the length of a finger. It keeps the upstream fall ending and adds one for ground contact
by any part other than the walking fingers. Two hands run it: a Wuji hand and a Sharpa Wave
hand.

:::info[Credits]

The task follows unitree_rl_mjlab, task Unitree-G1-Flat @ `1425b15`, Apache-2.0, written as
SuperDex Lab data with its terms in C++ and remapped to the hand. The Wuji labs' actuator gains
and effort limits are those of the Wuji in-hand reorientation task, from
[wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) (Apache-2.0). The hand models are Wuji Technology's Wuji Hand 2 description
([wuji-description](https://github.com/wuji-technology/wuji-description) @ `1407beed`, MIT) and
Wuji Hand 2.2 description (wuji-description @ `4feaeb69`, MIT; the skin assets of the skinned
variants by Meta Platforms, Inc., under the same MIT License), and Sharpa Group's Sharpa Wave
(wave_01) description
([sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) @ `d323b371`,
Copyright 2025 Sharpa Group, Apache-2.0). The Sharpa bot files, render and collision models were
modified by Meta Platforms, Inc. and affiliates from the upstream MJCF and STL meshes and are
released under the same Apache License, Version 2.0. See
[Acknowledgements](../acknowledgements.md).

:::

| Lab file | Robot | Setup |
| :---- | :---- | :---- |
| `wuji_walk_mr.superdex_lab` | Wuji Hand 2 (Beta 1, right), upside down | Walks on the middle and ring fingers; thumb, index and pinky are arms |
| `wuji_walk_im.superdex_lab` | Wuji Hand 2 (Beta 1, right), upside down | Walks on the index and middle fingers; thumb, ring and pinky are arms |
| `wuji_walk_mr_wuji22.superdex_lab` | Wuji Hand 2.2 (right), no skin, upside down | As `wuji_walk_mr`, on the 2.2 hand |
| `wuji_walk_mr_wuji22_skinned_skinbones_rigidtips.superdex_lab` | Wuji Hand 2.2 (right), skin, rigid fingertips, upside down | As `wuji_walk_mr`, on the skinned 2.2 hand; skin contact counts for the links under it, and the episode starts out of contact (see below) |
| `sharpa_walk_mr.superdex_lab` | Sharpa Wave (right), upside down | Walks on the middle and ring fingers; thumb, index and pinky are arms |
| `sharpa_walk_im.superdex_lab` | Sharpa Wave (right), upside down | Walks on the index and middle fingers; thumb, ring and pinky are arms |

The names say what each lab is:

- `mr` and `im`: the two walking fingers, middle and ring or index and middle.
- `wuji22`: the Wuji Hand 2.2. The labs without it use the Wuji Hand 2 (Beta 1).
- `skinned`: the 2.2 hand with its deformable skin. `rigidtips`: its five fingertip pads are rigid
  links with their own collision meshes, and the skin is cut away there.
- `skinbones`: the robot slot sets `skinContactBones`, so the skin's contact points count for the
  links under the skin in every link contact feature, such as the foot contacts and the non-foot
  contact ending below.
- `abd02`: the scene with the finger abduction effort limit at 0.2 N m. On the Wuji hand that is
  the bot's own limit (the walk scenes otherwise use 0.36 to 0.41 N m); on the Sharpa hand it is
  half the assumed 0.4 N m (see Known limitations).
- `eval`: the train lab plus the per-episode metrics below. A policy trained on the train lab runs
  on it unchanged. `eval_full_range`: the eval lab at the command range the curriculum ends on,
  with no curriculum.

Each train lab has these evaluation labs:

| Train lab | Evaluation labs |
| :---- | :---- |
| `wuji_walk_mr`, `wuji_walk_im` | `_eval`, `_eval_abd02`, `_eval_full_range` |
| `wuji_walk_mr_wuji22` | `wuji_walk_mr_wuji22_eval`, `wuji_walk_mr_wuji22_eval_abd02` |
| `wuji_walk_mr_wuji22_skinned_skinbones_rigidtips` | `wuji_walk_mr_wuji22_skinned_skinbones_eval_rigidtips`, `wuji_walk_mr_wuji22_skinned_skinbones_eval_abd02_rigidtips` |
| `sharpa_walk_mr`, `sharpa_walk_im` | `_eval`, `_eval_abd02`, `_eval_full_range` |

The Wuji labs share `wuji_walk.superdex_task` and train with `wuji_walk.ppo.superdex_learn`; the
Sharpa labs use `sharpa_walk.superdex_task` and `sharpa_walk.ppo.superdex_learn`. The two folders'
task files are the same file, and so are their learn files: byte copies of the upstream task's
port, kept in each folder so that it is self-contained. The task file's name and description are
the upstream task's. Each folder's `generate.py` writes its labs: the Wuji one writes the Wuji
Hand 2 (Beta 1) labs, and the Sharpa one also writes the walking bot,
`assets/bots/hands/sharpa_wave_01/right/sharpa_wave_01_right_walk.superdex_bot`. The files are in
[`assets/tasks/wuji_walk/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/wuji_walk)
and
[`assets/tasks/sharpa_walk/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/sharpa_walk).

The release checks load and step `wuji_walk_mr`, `wuji_walk_mr_wuji22_eval`,
`wuji_walk_mr_wuji22_eval_abd02` and `sharpa_walk_mr`, and train each for two iterations with its
folder's learn file.

## The two hands

| | Wuji hand | Sharpa Wave |
| :---- | :---- | :---- |
| Base frame | The wrist link, z up when the hand stands on its fingers | `walk_base`, a massless link the palm hangs from upside down by a fixed joint, so that the base frame is z up |
| Actuators | 20 position actuators, with the Wuji in-hand reorientation task's per-joint gains and effort limits (0.21 to 1.06 N m, from wuji-mjlab), not the hand model's own limits | 22 position actuators, with the upstream MJCF's stiffness and damping from its damping ratio of 0.9, and assumed effort limits (see Known limitations) |
| Walking direction | Along the wrist's y axis: the two legs sit side by side along its x | Along `walk_base`'s x axis, the fingers' flexion direction |
| Feet | The walking fingers' pad links, with the fingertip sites as foot points | The walking fingers' distal links and elastomer pads, with the pad links' origins, at the DIP joint, as foot points |
| Scaling | Leg length ratio 0.15 (0.106 m from knuckle to tip) | The same ratio (0.107 m); force thresholds ×2 for the weight (12.2 N against 6.1 N) |

The Wuji Hand 2.2 labs swap only the hand: they keep the Wuji Hand 2 (Beta 1) labs' actuator gains,
effort limits, action scales, start pose and wrist height. The 2.2 hand carries the Beta 1 hand's
joint and link names, and its wrist sits where the Beta 1 hand's does.

## What the policy does

| Part | Setting |
| :---- | :---- |
| Physics and decisions | 200 Hz physics, 50 decisions a second, 20 s episodes (1000 decisions). Training episodes start at a random step |
| Start | The hand stands upside down on its two legs on a flat ground plane. The longer leg is pre-flexed so that both legs touch down together; the shorter leg's tip starts 1.5 mm (Wuji Hand 2, Beta 1) or about 1 mm (Sharpa) above the floor. Each reset moves the hand up to 5 cm in x and y and turns it to a random yaw |
| Command | A speed along the walking direction of -0.1 to 0.15 m/s at the start of training, which a curriculum widens to -0.15 to 0.3 m/s; ±0.05 m/s across it. The turn rate steers toward a heading drawn in ±180° (0.5 × the heading error, within ±0.5 rad/s). A new command every 3 to 8 s; 5% of commands are to stand still, and a drawn command whose norm is 0.03 or less is set to zero |
| Hand control | Each action value sets one finger joint's position target as an offset from the start pose, scaled per joint by 0.25 × its effort limit / its stiffness. The joint-limit penalty applies beyond soft limits at 0.9 of each joint's range |
| Policy observes | The base's angular velocity (noise ±0.2 rad/s), gravity in the base's axes (noise ±0.05 m/s² before scaling by 1/9.81), the command, the gait clock (sin and cos of 2π t / 0.232 s; zeros while the command's norm is below 0.1), joint positions from the start pose (±0.01 rad) and joint speeds (±1.5 rad/s), and the last action |
| Value network observes | The same without noise, plus the base's linear velocity and each foot's height, air time, contact flag and contact force |
| Gait | The legs alternate, half a cycle apart, on a 0.232 s cycle (the upstream 0.6 s scaled by the square root of the leg length ratio), each in stance for 56% of it |
| Rewards | Tracking the commanded linear velocity (kernel width 0.112 m/s; 0.1125 m/s on the Sharpa) and turn rate (0.71 rad/s); the gait clock; a posture term with a looser width for the legs while walking; swing-foot clearance (target height 15 mm on the Wuji; on the Sharpa 42 mm, measured at the DIP joint, 27 mm above a standing tip); penalties on foot slip, landing force, body tilt, body roll and pitch rate, angular momentum, joint acceleration, joint limits, action changes, joint offsets from the start pose while told to stand, self contact above 0.2 N (Wuji) or 0.4 N (Sharpa) per physics step, and -200 on a failure ending |
| Disturbances | Every 5 to 6 s the hand is pushed: up to ±0.029 m/s horizontally, ±0.023 m/s vertically, ±0.52 rad/s about x and y and ±0.78 rad/s about z |
| Randomization | Friction of the walking feet (0.3 to 1.6), a joint encoder offset (±0.015 rad) and the center of mass of the hand's base link (the Wuji wrist, the Sharpa palm; ±5 mm), drawn at startup |
| Episode ends early | When the hand tilts more than 70° from upright, or when the other links together press on the ground with more than 1 N (Wuji) or 2 N (Sharpa); only the walking fingers' distal segments may touch it |

The skinned Wuji Hand 2.2 lab adds two reset events so that the episode starts out of contact: the
hand is lifted 3 mm, and the thumb's `joint_02_thumb_cmc_flex` is opened by 0.07 rad.

## Metrics

The train labs log no metrics of their own. The `_eval` labs add these, each reduced over the
episode's decisions:

| Metric | Meaning |
| :---- | :---- |
| `walk/track_kernel_005` | The linear-velocity tracking kernel at a width of 0.05 m/s, exp(-((cx - vx)² + (cy - vy)² + 2 vz²) / 0.05²), averaged over the episode |
| `walk/gait_match_sum` | The share of the two legs whose contact matches the gait clock's stance, summed over the episode |
| `walk/gait_stance_all_sum` | The share of the two legs in contact, summed over the episode |
| `walk/gait_swing_all_sum` | The share of the two legs in the air, summed over the episode |
| `walk/touchdowns_a` | Landings of the first walking leg (middle in `mr`, index in `im`) |
| `walk/touchdowns_b` | Landings of the second walking leg (ring in `mr`, middle in `im`) |

The three gait metrics count only decisions where the command's |(vx, vy)| + |wz| is above 0.03;
at other decisions they add 0.

## Train and evaluate

```bash
superdex-train --lab assets/tasks/wuji_walk/wuji_walk_mr.superdex_lab \
  --learn assets/tasks/wuji_walk/wuji_walk.ppo.superdex_learn \
  --iterations 10001 --num_envs 256 --threads 16 \
  --log_dir runs/wuji_walk_mr
superdex_eval --lab assets/tasks/wuji_walk/wuji_walk_mr_eval.superdex_lab \
  --variant eval \
  --policy runs/wuji_walk_mr/model_<iteration>.superdex_policy \
  --episodes 256 --seed 0 --out eval/wuji_walk_mr.jsonl
```

For the Sharpa Wave, use the files in `assets/tasks/sharpa_walk/`:

```bash
superdex-train --lab assets/tasks/sharpa_walk/sharpa_walk_mr.superdex_lab \
  --learn assets/tasks/sharpa_walk/sharpa_walk.ppo.superdex_learn \
  --iterations 10001 --num_envs 256 --threads 16 \
  --log_dir runs/sharpa_walk_mr
superdex_eval --lab assets/tasks/sharpa_walk/sharpa_walk_mr_eval.superdex_lab \
  --variant eval \
  --policy runs/sharpa_walk_mr/model_<iteration>.superdex_policy \
  --episodes 256 --seed 0 --out eval/sharpa_walk_mr.jsonl
```

Train on a train lab and evaluate on one of its evaluation labs (see the table above). The learn
file trains for 10001 iterations. The `_eval` and `_eval_abd02` labs score the command range
training starts with (-0.1 to 0.15 m/s); only `_eval_full_range` scores the full range (-0.15 to
0.3 m/s). The `eval` variant only turns off the random first step: it keeps
the observation noise, the pushes and the randomization. The `play` variant, for watching a policy,
also drops the observation noise and the randomization drawn at startup, but keeps the pushes.

## Known limitations

- **The Sharpa Wave's actuator caps are assumed.** The upstream Sharpa Wave MJCF sets no force
  range. The walk's effort limits are the Wuji Hand 2's bot limits ×2, the Sharpa/Wuji mass ratio
  at equal leg length: MCP flex 4.0, finger abduction 0.4, PIP/DIP 0.6, pinky CMC 0.6, thumb CMC
  flex/abduction 1.2, thumb MCP flex 0.6, thumb MCP abduction 0.4, thumb IP 0.6 N m.
- **The Sharpa pads' contact differs from the upstream MJCF.** The upstream pads' contact softness
  (`solref`) is not represented, and each collision model is an SDF of the mesh rather than its
  convex hull, so contact geometry differs from MuJoCo's.
- **Contacts are undamped.** The ground plane sets only friction and a contact smoothing band, and
  no walk lab sets contact damping, so every contact has SuperDex Physics' default of no damping.
  MuJoCo's default contact is critically damped.
- **The gravity observation's noise is smaller than upstream's.** The noise of ±0.05 is added
  before the 1/9.81 scale, so the policy sees about ±0.005 on the unit gravity, where the upstream
  task's is ±0.05.
- **The skinned 2.2 lab's thumb starts more open, and stays so.** Its posture and stand-still terms
  read joint offsets from the reset pose, so the thumb's 0.07 rad reset offset persists: about
  0.04 rad more open all episode under zero action (0.556 against 0.598 rad).
- **The Wuji Hand 2.2 labs keep the Beta 1 hand's settings.** Gains, effort limits, action scales
  and the start pose are the Wuji Hand 2 (Beta 1) labs'.
- **`successRate` reads 0.** The walk has no success ending, so `superdex_eval`'s summary
  `successRate` is always 0. Read the metrics above instead.
