# Grasp

A floating Wuji Hand 2.2 above a table picks up a cylinder and brings it to a goal position in the air.
The task is mjlab_hand's `Grasp-Wuji` as SuperDex Lab labs. Its observations, actions, goal, events,
rewards and terminations are in C++.

| Lab | Hand | What it is |
| :---- | :---- | :---- |
| `grasp_wuji_fixed_h2_noclip_wmap_wuji22.superdex_lab` | `../wuji22/bots/wuji_hand2_2_right_floating_grasp.superdex_bot`, skinless | The grasp task on Wuji Hand 2.2. Actions are not clipped, and the fingers use an absolute action map (below) |
| `grasp_wuji_fixed_h2_noclip_wmap_wuji22_skinned_rigidtips.superdex_lab` | `../wuji22/bots/wuji_hand2_2_right_floating_grasp_skinned_rigid_tips.superdex_bot`, skinned | The same task on the skinned Wuji Hand 2.2. The five fingertip pads are rigid tips with the skin-tip collision meshes, and the skin mesh is cut at the tips |

Both labs name `grasp.base.superdex_lab` as their `base` (the task they share). Each adds its scene,
the task file and the hand slot. `grasp.ppo.superdex_learn` holds PPO's settings (RSL-RL's runner
config), from mjlab_hand's `Grasp-Wuji` (`config/wuji/rl_cfg.py`).

| File | What it is |
| :---- | :---- |
| `grasp.base.superdex_lab` | The shared task with no hand in it: rates, actions, observations, the `goal` and `progress` commands, rewards, terminations, metrics, the object's spawn pose class and the `play` variant |
| `grasp.superdex_task` | The cylinder on the table's centre, 200 Hz physics, 10 s |
| `grasp_wuji_fixed_h2_wmap_wuji22.superdex_scene`, `grasp_wuji_fixed_h2_wmap_wuji22_skinned_rigidtips.superdex_scene` | The floating hand, its two joint PD controllers and the start pose; one spawnable cylinder |
| `scene/grasp_fixed.mochi_scene` | Z-up, gravity -9.81 m/s², the table as a scene actor (drawn with `assets/prefabs/workbench`, its top on the table's top, as in `scene/grasp_tianji_shoulder.mochi_scene`), and the filter that keeps each finger's proximal link (layer `WujiLink1`) from touching the object (layer `Object`) |
| `scene/cylinder.superdex_prefab` | The cylinder: 8 cm across, 8 cm tall, 50 g |
| `grasp.ppo.superdex_learn` | PPO's settings: 24 steps per environment, actor and critic MLPs of 512, 256, 128 (ELU), 20,000 iterations |
| `LICENSE`, `NOTICE` | Apache-2.0 for the mjlab_hand-derived files, with mjlab_hand's notice and the other origins |

The base joints use the floating base controller in `../wuji_floating/controllers/`. The finger
joints use the Wuji hand PD controller in `../wuji_reorient/controllers/`.

## The task

| Setting | Value |
| :---- | :---- |
| Rates | 50 Hz control, 200 Hz physics with Mochi's BDF2 integrator, 10 s episodes, gravity on. No settle steps at reset. Task criteria are checked once per decision |
| World | Z-up. Positions are world coordinates. The task frame is the hand's root `link_00_mount`, at the world origin |
| Table | 0.6 x 0.6 x 0.04 m, centred at (0, 0, 0.4), top at z = 0.42. There is no ground |
| Object | A cylinder 8 cm across, 8 cm tall, 50 g (ContactDB `cylinder_medium`'s size and mass). It spawns at the table's centre, offset U(±5 cm) in x and y, with roll and pitch U(±1.57) rad and yaw U(±3.14) rad. It can drop up to 1.7 cm onto the table |
| Contact | The cylinder and the table: friction 0.7, stiffness 4e9, 1 mm smoothing. Pair overrides set friction 1.0 for object-hand, object-table and hand-table contact (the hand's non-fingertip links). Normal contact damping is 0 |
| Base action | 6 values (x, y, z, roll, pitch, yaw), a delta from the held target: 4 mm and 15.7 mrad per unit action (mjlab_hand's 0.2 m/s and π/4 rad/s over 20 ms). Targets are clamped to the hard joint limits (±0.5 m, ±0.7853 rad about the start). `ema` 0.3 |
| Finger action | 20 values, absolute: the start pose + 0.5 x action. `ema` 0.3 |
| Clipping | Actions are not clipped |
| Actor | 130 values: base and finger joint positions (from the start) and velocities, the palm's pose and velocities, the object's pose and velocities in the world and in the palm frame, the goal position and distance, the five distal links' positions in the palm frame, the last action. Uniform noise on joint positions (±0.01), joint velocities (±1.5), the palm position (±0.005), the object position in both frames (±0.01) and the goal position (±0.01) |
| Critic | The actor's terms without noise |
| Goal `goal` | `position_command`: a point drawn uniformly from x, y in [-0.15, 0.15] and z in [0.5, 0.9] m, redrawn every 10 to 15 s (so once per 10 s episode). Reached within 3 cm |
| Progress `progress` | `grasp_progress`: lift threshold 5 cm, goal tolerance 3 cm, goal bonus 10, goal progress scale 500, lift bonus 10 |
| Terminations | The object falls below z = 0.2; a base or finger controller fault; the 10 s time limit |
| Events | At each reset: base joints offset U(±0.1) (m and rad) and finger joints U(±0.1 rad). At startup: fingertip friction U(0.5, 1.0). The skinned lab also sets the skin's contact friction to 1.43 at startup |
| Variants | `play`: 30 s episodes. In the skinless lab it drops the startup randomization. In the skinned lab it drops only the fingertip friction randomization |

**Rewards.** The weights are mjlab_hand's times 50 Hz, because SuperDex Lab multiplies rewards by dt
and mjlab_hand does not.

| Name | Value | Weight (mjlab_hand's) |
| :---- | :---- | :---- |
| `smoothness` | Σ\|q̇\| over all 26 joints | -0.0005 (1e-4 x -0.1) |
| `approach` | Σ over the 5 distal links of how much closer each came to the object than its closest so far (m), until the object is first lifted 5 cm | 0.5 (0.01) |
| `goal_progress` | 500 x how much closer the object came to the goal than its closest so far (m), + 10 while within 3 cm of it | 0.5 (0.01) |

**Metrics.** `grasp/success`: the object is within 3 cm of the goal at the episode's end.
`grasp/lifted`: the object was lifted 5 cm at any time. `grasp/goal_distance` and
`grasp/lift_height` at the end. `grasp/near_goal_share`: the share of the episode within 3 cm.

**The skinless Hand 2.2 lab.** Hand 2.2 has 21 colliding cover links. Each cover is welded to the
wrist or to a finger's proximal, proximal_abd or middle link. Each cover joins the link groups of the
link it is welded to, and the friction overrides that name that link also name the cover.

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed and
`superdex_eval` from the Lab CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`).
Pass `--stop quota` so a run can be repeated from its seed.

```bash
superdex-train ppo --lab assets/tasks/grasp/grasp_wuji_fixed_h2_noclip_wmap_wuji22.superdex_lab \
  --learn assets/tasks/grasp/grasp.ppo.superdex_learn --log_dir runs/grasp_wuji22 \
  --stop quota --seed 1 --iterations 20000
superdex_eval --lab runs/grasp_wuji22/params/grasp_wuji_fixed_h2_noclip_wmap_wuji22.superdex_lab \
  --variant train --policy runs/grasp_wuji22/model_19999.superdex_policy --episodes 200 --seed 0 \
  --out runs/grasp_wuji22/eval.jsonl
```

For the skinned lab, use `grasp_wuji_fixed_h2_noclip_wmap_wuji22_skinned_rigidtips.superdex_lab` in
both commands.

The scores are the means over the 200 rows of `grasp/success` and `grasp/lifted`. The knuckle check
runs 5 `play` episodes. It is the share of steps in which a finger MCP flexion joint is below -20
degrees (the knuckle bent backward).

The bar: success in at least 40% of episodes, lifted in at least 70%, and knuckles in at most 47% of
steps.

## Results

200 evaluation episodes at seed 0. Knuckles from 5 `play` episodes.

| Lab | Success | Lifted | Knuckles | Seeds that meet the bar |
| :---- | :---- | :---- | :---- | :---- |
| `grasp_wuji_fixed_h2_noclip_wmap_wuji22_skinned_rigidtips` | 85.5% | 97.5% | 6% | 3 of 3 |
| `grasp_wuji_fixed_h2_noclip_wmap_wuji22` | 95.5% | 98.0% | 3% | 2 of 5 |

- The skinless policy was trained from scratch on its lab. This line is seed-sensitive: 2 of 5
  training seeds meet the bar. The other seeds lift the cylinder but fail the success bar or the
  knuckle check.
- The skinned rigid-tips policy was trained on
  `grasp_wuji_fixed_h2_noclip_wmap_wuji22_skinned_knuckle_rigidtips.superdex_lab` (in this
  directory), which adds knuckle-posture terms to the evaluation lab: four rewards on top of the
  base's three, the squared offset from the start pose of each MCP flexion joint of the index,
  middle, ring and little fingers, weight -0.2 each. A knuckle folded backward costs far more than
  ordinary grasp flexion. To reproduce the training, train that lab; evaluate on
  `grasp_wuji_fixed_h2_noclip_wmap_wuji22_skinned_rigidtips.superdex_lab`.
- All results are in simulation only.

## Differences from mjlab_hand

| What | Here | mjlab_hand |
| :---- | :---- | :---- |
| ContactExplorer reward | Not ported. It needs a hashing network trained inside the reward and ContactDB point clouds (non-commercial third-party data) | weight 0.01 |
| Object | SuperDex's own cylinder mesh at ContactDB `cylinder_medium`'s size and mass | ContactDB mesh (convex hull) |
| Contact | Friction 0.7, stiffness 4e9, 1 mm smoothing, undamped; pair friction overrides of 1.0. Not tuned | MuJoCo soft contact; object and table friction 1.0 |
| Torsional and rolling friction | None (Mochi has no condim 6) | fingertips 5e-3 and 5e-4, randomized |
| Hand | Wuji Hand 2.2, with wider finger ranges than Hand 1 | mjlab_hand's Wuji (Hand 1) model |
| Finger PD gains | Kp 0.65 to 2.20, Kd 0.020 to 0.063, about 3 to 4 times upstream's | kp 0.18 to 0.69, kv 0.008 to 0.031 |
| Thumb start | (0.8, -0.3, 0.5, 0.4) rad on Hand 2's thumb joints | (1.5, 0, 0.5, 0.5) on Hand 1's thumb joints |
| Base joints | Along and about the world axes, with the same ranges | Along and about the palm link's axes |
| Joint limits | Mochi limit springs, 1e5 N/m and 1e4 N m/rad | Hard limits |
| Action clip | None | ±1 |
| Finger action | Absolute: start pose + 0.5 x action, with `ema` 0.3 as a low-pass on the targets | An integrated target, low-passed |
| Base action | A delta from the held target. `ema` 0.3 scales each step by 0.3; it is not a low-pass | An integrated target, low-passed |
| Object spawn | The centre 1 mm above the highest lowest point over the pose class | The lowest point 1 mm above the table for each drawn orientation |
| Progress terms | Start at reset | Start in the first step's reward |
| Terminations | Adds controller faults | No fault check |

## Known limits

- Finger targets are not clamped. The finger slice sets no clamp. A policy can drive finger targets
  past the hard limits and hold the
  joints at the stops at the actuator's effort limit.
- The base action is not bounded, because actions are not clipped.
- Nothing limits finger speed or target rate. Only the smoothness penalty and the action EMA discourage
  speed. Real Wuji control stacks cap joint targets at 3.0 rad/s, so the policies' finger speeds are
  sim-only.
- Contact is undamped. A cube with this contact rebounds with restitution about 0.9. This was not
  measured on the cylinder. MuJoCo's default contact, used by mjlab_hand, is critically damped.
- Metrics read from `progress` outputs lag one decision. Rewards are current. The terminations read
  features directly and are not affected.
- The skinless line is seed-sensitive (see Results).

## Provenance and license

The task, its terms and its constants follow mjlab_hand's `Grasp-Wuji` (`src/mjlab_hand/grasp/`:
`grasp_env_cfg.py`, `mdp/`, `config/wuji/`), at
[mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) commit 28427c4, licensed under the Apache
License, Version 2.0 ([LICENSE](./LICENSE)). mjlab_hand's own notice is in [NOTICE](./NOTICE). The C++
terms are in `superdex_lab/tasks/dexhand/` (`dexhand_grasp.cpp`, kind `grasp_progress`).

The cylinder uses Meta's simple-shapes cylinder (`assets/prefabs/simple_shapes/cylinder`), and the
table uses the cube mesh of `assets/prefabs/simple_shapes/cube`. Both are the original work of Meta Platforms, Inc. and
affiliates, distributed under the Creative Commons Attribution 4.0 International License (the LICENSE
in each of those directories). Neither is copied here.

The Wuji Hand 2.2 model is Wuji Technology's (wuji-technology/wuji-description, MIT). The hand bots
are in `assets/tasks/wuji22/bots`.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
