# Regrasp

A floating Wuji Hand 2.2 picks a 5 cm cube off a table and holds it at a goal point in the air. When
it holds the cube there for 0.5 s, the goal counts as reached. The cube then goes back on the table
at a new random pose, and a new goal is drawn. The hand keeps its state and must grasp the cube
again. The task is mjlab_hand's `Regrasp-Wuji`, itself after DexPBT's regrasping task, as SuperDex
Lab labs. Its goal, success test, rewards and curriculum are in C++.

| Lab | Hand | What it is |
| :---- | :---- | :---- |
| `regrasp_wuji_fixed_h2_wujimap_wuji22.superdex_lab` | `../wuji22/bots/wuji_hand2_2_right_floating_regrasp.superdex_bot`, skinless | The regrasp task on Wuji Hand 2.2, with the Wuji finger action map (below) |
| `regrasp_wuji_fixed_h2_wujimap_wuji22_skinned_rigidtips.superdex_lab` | `../wuji22/bots/wuji_hand2_2_right_floating_regrasp_skinned_rigid_tips.superdex_bot`, skinned | The same task on the skinned Wuji Hand 2.2. The five fingertip pads are rigid tips with the skin-tip collision meshes, and the skin mesh is cut at the tips |

Both labs name `regrasp.base.superdex_lab` as their `base` (the task they share). Each adds its
scene, the task file and the hand slot. `regrasp.ppo.superdex_learn` holds PPO's settings (RSL-RL's
runner config), from mjlab_hand's PPO settings.

| File | What it is |
| :---- | :---- |
| `regrasp.base.superdex_lab` | The shared task with no hand in it: rates, observations, the `goal` command, rewards, terminations, metrics, the tolerance curriculum, the cube's spawn pose class and the `play` variant |
| `regrasp_wuji.superdex_task` | The cube dropped onto the table, 200 Hz physics, 30 s |
| `regrasp_wuji_restpose_wuji22.superdex_scene`, `regrasp_wuji_restpose_wuji22_skinned_rigidtips.superdex_scene` | The floating hand, its two joint PD controllers and the start pose (the Wuji rest pose); one spawnable cube |
| `scene/regrasp.mochi_scene` | Z-up, gravity -9.81 m/s², a ground plane at z = 0 (`assets/prefabs/simple_shapes/plane`), the static table (`assets/prefabs/simple_shapes/cube`'s fine unit cube mesh, scaled, drawn with `assets/prefabs/workbench`, its top on the table's top), and the filter that keeps each finger's proximal link (layer `WujiLink1`) from touching the object (layer `Object`) |
| `scene/cube_50mm.superdex_prefab` | The cube: 5 cm, density 400 kg/m³ (50 g), a `Box` collider. It renders with the multi-colour cube (`scene/cube_faces.glb`, a copy of `../wuji_reorient/scene/render/wuji_cube_faces.glb`, one colour per face) at the collider's size, so its orientation shows; render only, the collider is unchanged |
| `regrasp.ppo.superdex_learn` | PPO's settings: 24 steps per environment, actor and critic MLPs of 512, 256, 128 (ELU), initial std 1.0, learning rate 3e-4 with the adaptive schedule, 10,000 iterations |
| `LICENSE`, `NOTICE` | Apache-2.0 for the mjlab_hand-derived files, with mjlab_hand's notice and the other origins |
| `scene/LICENSE`, `scene/README.md` | CC-BY-4.0 for the scene files, and their description |

`scene/` is shared. The Throw and Object-Reorientation labs also load its table and cube.

The base joints use the floating base controller in `../wuji_floating/controllers/`. The finger
joints use the Wuji hand PD controller in `../wuji_reorient/controllers/`.

## The task

| Setting | Value |
| :---- | :---- |
| Rates | 50 Hz control, 200 Hz physics with Mochi's BDF2 integrator, 30 s episodes, at most 8 s per goal, gravity on. No settle steps at reset. Task criteria are checked once per decision |
| World | Z-up. Positions are world coordinates. The task frame is the hand's root `link_00_mount`, at the world origin |
| Table | 0.6 x 0.6 x 0.04 m, centred at (0, 0, 0.40), top at z = 0.42 |
| Cube | 5 cm, 50 g. Its centre is drawn within ±5 cm of the table centre in x and y, with a uniform random rotation. It starts at z = 0.4643 m (half its diagonal plus 1 mm above the top) and drops flat within 1 s |
| Contact | The cube and the table: friction 0.7, stiffness 4e9, 1 mm smoothing. Pair overrides set friction 1.0 for object-hand, object-table and hand-table contact. Normal contact damping is 0 |
| Base action | 6 values (x, y, z, roll, pitch, yaw), a delta from the current target: 0.02 m and 0.08 rad per unit action. Targets are clamped to the hard joint limits (±0.25 m, ±1.2 rad) |
| Finger action | 20 values, absolute: the start pose + 0.5 x action (the Wuji action map). Action zero is the rest pose |
| Clipping | Actions are clipped to ±1 before scaling |
| Actor | Base and finger joint positions (scaled to [-1, 1] by the hard limits) and velocities; the palm's position, quaternion and velocities; each fingertip and the cube's centre relative to the palm; the cube's position, quaternion and velocities; the cube's centre relative to the goal; the goal; a 9-value progress vector (best distances, lifted, goal steps, successes); hand-cube contact; the last action |
| Critic | The same terms as the actor |
| Goal `goal` | `dexpbt_goal`: a point drawn uniformly from x, y in [-0.12, 0.12] m and z in [0.54, 0.72] m (12 to 30 cm above the table). Position only, no orientation |
| Lifted | The cube's lowest point is 5 cm above the table top. This stays set until the cube is re-placed. The public labs do not require a grasp for the lift |
| Success | The cube's centre stays within 3 cm x the tolerance scale of the goal for 0.5 s in a row, while lifted and touching the hand. Then the success counts, the cube is re-placed from the spawn pose class, and the next goal is drawn |
| Hand-cube contact | A hand surface within 2 mm of the cube's surface. A grasp is the thumb tip and at least one other fingertip in contact |
| Terminations | The goal not reached within 8 s (a failure); 50 successes (a time-out); the cube's centre more than 10 cm below the table top (z < 0.32); a controller fault; the 30 s time limit |
| Events | At each reset: base joints offset U(±0.02) m and U(±0.05) rad, finger joints U(±0.1) rad around the start pose. The skinned lab also sets the skin's contact friction to 1.43 at startup. No other physics randomization |
| Variants | `play`: 30 s episodes, the same as training |

**Rewards.** The weights are DexPBT's coefficients x 0.01 (rl_games' reward scale) x 50 Hz, because
SuperDex Lab multiplies rewards by dt and mjlab_hand does not.

| Name | Value | Weight (DexPBT x 0.01) |
| :---- | :---- | :---- |
| `fingertip_progress` | Σ over the five tips of clip(closest so far − distance to the cube, 0, 10), before the cube is lifted | 25 (0.5) |
| `lift_shaping` | clip(the cube's lowest point above the table, 0, 0.5), before the cube is lifted | 10 (0.2) |
| `lift_bonus` | 1 on the step the cube becomes lifted | 150 (3) |
| `grasp_contact` | 1 while grasped, before the cube is lifted (mjlab_hand's addition) | 0.25 (0.005) |
| `keypoint_progress` | clip(closest so far − distance to the goal, 0, 100), while lifted | 100 (2) |
| `goal_bonus` | 1 on the step a goal is reached | 500 (10) |
| `base_vel_penalty` | Σ\|base joint velocities\| | -0.0015 (-3e-5) |
| `finger_vel_penalty` | Σ\|finger joint velocities\| | -0.00015 (-3e-6) |

**Curriculum** `tolerance` (`dexpbt_tolerance_curriculum`). The tolerance scale (global
`tolerance_scale`) starts at 2.5. It can shrink at most once per 3,000 decisions per environment: when
a training window crosses a multiple of 3,000 decisions, and the episodes that ended in that window
reached at least 3 goals on average, the scale is multiplied by 0.9, down to 1.0. Evaluation tools
start the scale at its `eval` value, 1.0 (the final 3 cm).

**Metrics.** `goal/successes`: goals reached in the episode (its last value). `goal/lifted`,
`goal/grasp` and `goal/near_goal`: shares of the episode. `goal/pos_err`: the distance from the cube
to the goal. `goal/tol_scale`: the tolerance scale.

**The skinless Hand 2.2 lab.** Hand 2.2 has 21 colliding cover links. Each cover is welded to the
wrist or to a finger's proximal, proximal_abd or middle link. Each cover joins the link groups of the
link it is welded to, and the friction overrides that name that link also name the cover.

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed and
`superdex_eval` from the Lab CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`).
Pass `--stop quota` so a run can be repeated from its seed.

```bash
superdex-train ppo --lab assets/tasks/regrasp/regrasp_wuji_fixed_h2_wujimap_wuji22.superdex_lab \
  --learn assets/tasks/regrasp/regrasp.ppo.superdex_learn --log_dir runs/regrasp_wuji22 \
  --stop quota --seed 1 --iterations 10000
superdex_eval --lab runs/regrasp_wuji22/params/regrasp_wuji_fixed_h2_wujimap_wuji22.superdex_lab \
  --variant train --policy runs/regrasp_wuji22/model_9999.superdex_policy --episodes 200 --seed 0 \
  --out runs/regrasp_wuji22/eval.jsonl
```

For the skinned lab, use `regrasp_wuji_fixed_h2_wujimap_wuji22_skinned_rigidtips.superdex_lab` in
both commands. The command trains from scratch. The released skinned policy was fine-tuned on the
rigid-tips lab instead (see Results).

The score is goals per episode: the mean over the 200 rows of `goal/successes`. The first-goal rate
is the share of episodes with at least one goal. Drops are episodes that end on `object_dropped`.

The bar: at least 3 goals per episode, and the first goal reached in at least 70% of episodes.

## Results

200 evaluation episodes at seed 0.

| Lab | Goals per episode | First goal reached | Drops | Seeds that meet the bar |
| :---- | :---- | :---- | :---- | :---- |
| `regrasp_wuji_fixed_h2_wujimap_wuji22_skinned_rigidtips` | 29.1 | 99.5% | 10 of 200 | 3 of 3 |
| `regrasp_wuji_fixed_h2_wujimap_wuji22` | 31.955 | 100% | 4 of 200 | 3 of 3 |

- The skinless policy was trained from scratch on its lab.
- The skinned policy was fine-tuned on the rigid-tips lab, not trained from scratch.
- All results are in simulation only.

## Differences from mjlab_hand

| What | Here | mjlab_hand |
| :---- | :---- | :---- |
| Hand | Wuji Hand 2.2, with wider finger ranges than Hand 1 | mjlab_hand's Wuji (Hand 1) model |
| Finger PD gains | About 3 to 4 times upstream's (e.g. thumb CMC flexion kp 1.35) | e.g. thumb CMC flexion kp 0.41 |
| Finger action | Absolute: the rest pose + 0.5 x action. The targets are not clamped (see Known limits) | DexPBT's absolute map: each joint's mid-range + action x its half range, clamped |
| Finger start | The rest pose + U(±0.1) rad | Its home pose + U(±0.1) rad |
| Base workspace | Hard joint limits of ±0.25 m and ±1.2 rad. The base joints move along and about the world axes | Targets clamped to workspace bounds, hard limits ±0.5 m and ±1.25 rad. Base axes re-oriented to each hand's frame |
| Joint observations | Scaled by the hard limits and clipped to [-1, 1] | Scaled by the hard limits, not clipped |
| Objects | One 5 cm cube. The `object_scale` observation is dropped, since it would be constant | A cuboid per environment from DexPBT's `cube`, `small`, `big` and `sticks` sets |
| Cube spawn | Dropped from half its diagonal above the table; it settles within 1 s | The rotated box placed 1 mm above the table |
| Contact test | Geometric: a hand surface within 2 mm of the cube | Contact sensors |
| Contact | Friction 0.7, stiffness 4e9, 1 mm smoothing, undamped; pair friction overrides of 1.0. Not tuned on this task | MuJoCo contact with geom priorities |
| Terminations | Adds controller faults | No fault check |

## Known limits

- Finger targets are not clamped. The finger slice sets no clamp. A policy can drive finger targets
  past the hard limits. The action clip
  bounds the overshoot.
- Nothing limits finger speed. Only the small `finger_vel_penalty` discourages it. The action clip
  bounds the finger target rate only at about 50 rad/s. Real Wuji control stacks cap joint targets at
  3.0 rad/s, so the policies' finger speeds are sim-only.
- Contact is undamped. A dropped cube rebounds with restitution about 0.9. MuJoCo's default contact,
  used by mjlab_hand, is critically damped.
- Terminations and records that read the `goal` command's outputs (`max_successes`, `goal_timeout`,
  the `goal/*` metrics) lag one decision. Rewards are current. `object_dropped` reads the cube's pose
  directly and is not affected.
- `regrasp.base.superdex_lab` requires a grasp for the lift. Both public labs turn that off, as
  mjlab_hand does for its Wuji.

## Provenance and license

The task, its terms and its constants follow mjlab_hand's `Regrasp-Wuji`
(`src/mjlab_hand/regrasp/regrasp_env_cfg.py` and `src/mjlab_hand/tasks_common/`), at
[mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) commit 28427c4, licensed under the Apache
License, Version 2.0 ([LICENSE](./LICENSE)). mjlab_hand's own notice is in [NOTICE](./NOTICE).
mjlab_hand's task follows DexPBT (Petrenko et al., 2023) as published in
[IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) (commit aeed298,
`isaacgymenvs/tasks/allegro_kuka/allegro_kuka_regrasping.py`, BSD-3-Clause). That logic is
re-implemented here and in the C++ terms, not copied. The C++ terms are in
`superdex_lab/tasks/dexhand/` (`dexhand_dexpbt.cpp`: kinds `dexpbt_goal`,
`dexpbt_tolerance_curriculum` and `feature_l1`).

The files in `scene/` are the original work of Meta Platforms, Inc. and affiliates, distributed under
the Creative Commons Attribution 4.0 International License ([scene/LICENSE](./scene/LICENSE)). The cube
and table scale `assets/prefabs/simple_shapes/cube`'s fine unit cube mesh (CC-BY-4.0, Meta). The table's size and placement and the cube's size and
density follow mjlab_hand; no upstream file is incorporated.

The Wuji Hand 2.2 model is Wuji Technology's (wuji-technology/wuji-description, MIT). The hand bots
are in `assets/tasks/wuji22/bots`.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
