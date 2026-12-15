# Throw

A floating Wuji Hand 2.2 picks a 5 cm cube off a table and throws it into a bucket beyond the
table's edge. The task is mjlab_hand's Grasp-Throw task, itself after DexPBT's `allegro_kuka_throw`,
as SuperDex Lab labs. The throw stages, the goal, the rewards and the terminations are in C++.

| Lab | Robot | What it is |
| :---- | :---- | :---- |
| `throw_wuji_fixed_h2_wmap_wuji22.superdex_lab` | `../wuji22/bots/wuji_hand2_2_right_floating_regrasp.superdex_bot` | The rigid Wuji Hand 2.2, no skin. The bucket stands below the table top, beyond its edge |
| `throw_wuji_fixed_h2_wmap_wuji22_skinned_rigidtips.superdex_lab` | `../wuji22/bots/wuji_hand2_2_right_floating_regrasp_skinned_rigid_tips.superdex_bot` | The skinned Wuji Hand 2.2 with rigid fingertips. Same bucket placement |
| `throw_wuji_fixed_h2_wmap_ground_wuji22_skinned_rigidtips.superdex_lab` | Same as the line above | The skinned, rigid-tip lab with the bucket on the floor. This is its only change |

Every lab names `throw_post_audit.base.superdex_lab` as its `base` (the task they share). Each adds
its scene, the task file and the hand slot. `throw.ppo.superdex_learn` holds PPO's settings (RSL-RL's
runner config).

| File | What it is |
| :---- | :---- |
| `throw_post_audit.base.superdex_lab` | The shared task: observations, commands, rewards, terminations and metrics. It does not depend on the hand |
| `throw_wuji_fixed_h2_wmap_wuji22.superdex_scene`, `throw_wuji_fixed_h2_wmap_wuji22_skinned_rigidtips.superdex_scene` | The floating hand at the Wuji rest pose, on the table scene, with the cube and the bucket as spawnable prefabs. The floor-bucket lab uses the rigid-tips scene |
| `throw_wuji.superdex_task` | The cube above the table and the bucket. 200 Hz physics, 24 s |
| `scene/bucket.superdex_prefab` | mjlab_hand's DexPBT bucket (`BucketSpec`) as static boxes: a floor whose top is at 1 cm, and 24 tilted 1.4 cm box walls. Inner radius 7.0 cm at the floor and 10.3 cm at the rim, 19.8 cm tall. Its origin is the bottom centre. It is drawn as the union of its 25 boxes, split per box: `scene/bucket_floor_render.glb` on the floor and `scene/bucket_wall_render.glb` on every wall (the ring is 24-fold symmetric, so one wall's part of the union fits them all) |
| `throw.ppo.superdex_learn` | PPO settings (mjlab_hand's DexPBT preset): MLPs of 512, 256 and 128 units, 24 steps per env, 10,000 iterations |
| `LICENSE`, `NOTICE` | Apache-2.0 for the files derived from mjlab_hand, and the other origins |

The table and the cube come from `../regrasp/scene/`. The base joints' controller is in
`../wuji_floating/`, and the finger PD in `../wuji_reorient/controllers/`. The C++ for the
`throw_stages` and `dexpbt_goal` commands is in `superdex_lab/tasks/dexhand/` (`dexhand_throw.cpp`,
and the DexPBT tracker in `dexhand_dexpbt.cpp`).

## The hands

- **Wuji Hand 2.2, no skin.** The 20 finger joints have the same order, axes and limits as Wuji Hand 2.
  Hand 2.2 adds 21 cover links that collide. Each cover joins the link groups and the friction rules
  of the link it is welded to, so contacts on a cover count as contacts on that link.
- **Wuji Hand 2.2, skinned, rigid tips.** A deformable skin covers the fingers. The five fingertip pads
  are rigid, with the skin cut at the tips. Contacts on the skin count toward no link group. The pair
  friction rules do not reach the skin, so the lab sets the skin's friction to 1/0.7 at startup and
  the bucket's to 0.448 at each reset.

## The task

| Setting | Value |
| :---- | :---- |
| Rates | 50 Hz control, 200 Hz physics with Mochi's BDF2 integrator, 24 s episodes |
| Scene | Z-up. A 0.6 x 0.6 m table with its top at z = 0.42 m, and a ground plane at z = 0 |
| Cube | The 5 cm cube. At reset and after each landing it is placed above the table, within 5 cm of its centre in x and y, with a uniformly random orientation |
| Bucket | The `throw` command places the bucket's bottom centre uniformly in x ∈ [0.50, 0.66] m and y ∈ [-0.12, 0.12] m, at reset and after each landing. The table's edge is at x = 0.3 m. Height: z ∈ [0.22, 0.30] m in the two table-height labs, z = 0 (the floor) in the floor-bucket lab |
| Actions | Base: 6 deltas from the base target, up to 8 cm and 0.2 rad per decision. Fingers: 20 absolute targets, the rest pose plus 0.5 x action. Each action component is clipped to [-1, 1] before scaling, as in mjlab_hand |
| Observations | Base and finger joint positions (normalized to 0.9 of the joint range) and velocities; the palm's pose and velocities; fingertips and the cube's keypoint relative to the palm; the cube's pose and velocities; the goal and the keypoint's offset from it; progress and contact flags; the throw stage (grasped, released, in bucket, flight time, bucket position); the last action. The critic sees the same terms |
| Throw stages | `throw_stages`. Grasped: the thumb and at least one other fingertip within 2 mm of the cube, the cube off the table. Lifted: 5 cm clearance while grasped. Released: the hand off the cube for 0.06 s after both. Flight: at least 0.12 s and 0.15 m. In bucket: inside the bucket's flared inner cone, less 5 mm. Landed: in the bucket after a valid flight, the hand off the cube, at most 0.3 m/s |
| Landing | A landing counts when the cube's centre comes to rest inside the bucket's inner cone after a valid flight, with no hand contact, held for 0.1 s. Then the cube goes back on the table and the bucket moves |
| Goal | `dexpbt_goal`. The goal is 5 cm above the bucket. Its success is the throw command's landing |
| Rewards | DexPBT's coefficients x 0.01 x 50 Hz: fingertip progress (25), lift shaping (10), lift bonus (150), grasp contact (0.25), keypoint progress to the goal (100), goal bonus (500, once per landing), base velocity L1 (-0.0015), finger velocity L1 (-0.00015) |
| Terminations | A failed throw (released, then on the table or too low outside the bucket); the cube dropped below the table top less 0.1 m before a release; a controller fault. Truncations: 8 s without a landing, 50 landings, the 24 s limit |
| Randomization | At reset: the base at its anchor plus U(-0.02, 0.02) m and U(-0.05, 0.05) rad per base joint, the fingers at the rest pose plus U(-0.1, 0.1) rad. No physics randomization |
| Contact | Pair friction 1.0 for cube-hand, cube-table, cube-bucket, hand-table and fingertip-bucket, and 0.8 for the other hand links and the bucket. Contact is undamped |
| Variants | `play` (the same 24 s episodes) |

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed
and `superdex_eval` from the Lab CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`).
`--num_envs` is per rank and `--threads` is the collector's and torch's threads per rank: set both for
your host. Pass `--stop quota`: on several ranks the trainer's default (`global_budget`) cannot be
reproduced from the seed.

Train the skinless lab from scratch:

```bash
superdex-train ppo --lab assets/tasks/throw/throw_wuji_fixed_h2_wmap_wuji22.superdex_lab \
  --learn assets/tasks/throw/throw.ppo.superdex_learn --log_dir runs/throw_wuji22 \
  --num_envs <envs> --threads <threads> --stop quota --seed 1 --iterations 10000
```

The skinned rigid-tip policies are fine-tunes: the same command on a rigid-tip lab with
`--resume_from <checkpoint>` continues from an existing policy's checkpoint (`--iterations` counts the
whole run, so a fine-tune of 2,000 iterations from a checkpoint at iteration 9,999 passes
`--iterations 12000`).

Evaluate:

```bash
superdex_eval --lab runs/throw_wuji22/params/throw_wuji_fixed_h2_wmap_wuji22.superdex_lab \
  --policy runs/throw_wuji22/model_9999.superdex_policy --episodes 200 --seed 0 \
  --out runs/throw_wuji22/eval.jsonl
```

Landings per episode is the mean of `goal/successes` over the 200 rows. "At least one landing" is the
share of rows with `goal/successes` of 1 or more. The knuckle check counts the steps in which a finger
MCP flexion joint is below -20 degrees, over 5 `play` episodes.

## Results

200 evaluation episodes at seed 0; knuckle check on 5 `play` episodes. The bar: at least one landing
in at least 30% of episodes, at least 0.5 landings per episode, and knuckles at most 47%.

| Lab | At least one landing | Landings per episode | Knuckles | Seeds meeting the bar |
| :---- | :---- | :---- | :---- | :---- |
| `throw_wuji_fixed_h2_wmap_wuji22` (trained from scratch) | 92.0% | 12.685 | 0% | 3 of 3 |
| `throw_wuji_fixed_h2_wmap_wuji22_skinned_rigidtips` (fine-tuned) | 95.5% | 12.28 | 1% | 4 of 5 |
| `throw_wuji_fixed_h2_wmap_ground_wuji22_skinned_rigidtips` (floor bucket) | 90.5% | 9.15 | 9% | 4 of 4 |

On the rigid-tip lab, the seed that misses the bar starts from a base checkpoint whose finger posture
already fails the knuckle check. All results are in simulation.

## The garbage can on the room's floor

`throw_tianji_fixed_h2_wmap_armnoclip_shoulder_roomfloor_armlimits_w22rt_industrial.superdex_lab` is a Tianji M6 + Wuji Hand 2.2 lab. The arm throws the cube from the industrial lab table into
the lab garbage can, which stands on the room's floor, 0.900 m below the table top. In the `_floor_`
labs the can stands on a ground plane 0.42 m below the top, which cuts the table's legs.

The lab is the industrial armlimits floor lab with its scene raised 0.48 m. The `throw_stages` command
counts a released cube below z = 0.05 outside the bucket as a failed throw, so the floor has to be at
z = 0 of the task frame, and raising the scene keeps it there.

| File | What it is |
| :---- | :---- |
| `scene/dexpbt_tianji_shoulder_industrial_roomfloor.mochi_scene` | The industrial base scene with the table, the Tianji PRO stand and its shoulder raised 0.48 m. The table's legs stand on the ground plane and its top is at z = 0.900. The stand keeps its place under the arm's mount, so its foot is 0.111 m above the floor |
| `bots/tianji_m6_wuji22_parity_dexpbt_shoulder_roomfloor_right_skinned_rigid_tips.superdex_bot` | The dexpbt shoulder bot with its `task_origin` 0.48 m lower relative to the arm, so that the task frame stays on the floor |
| `throw_tianji_roomfloor_robots_rigidtips.superdex_robots` | A robots registry with one robot, which simulates that bot. Its arms and end effectors are those of `../wuji22/wuji22_tianji_robots_rigidtips.superdex_robots` |
| `throw_tianji_fixed_h2_wmap_shoulder_w22rt_industrial_roomfloor.superdex_scene` | The industrial throw scene on that base scene, with the robot mounted 0.48 m higher |
| `throw_wuji_roomfloor.superdex_task` | The throw task with the cube 0.48 m higher and the bucket on the floor |
| `tuning/roomfloor_drop.superdex_tuner` | A cube-drop probe for the SuperDex Asset Tuner: the cube dropped into the can or onto the floor, with or without damping |

The lab sets `tableTop` to 0.90 and raises the goal box by 0.48 m. It also damps the cube's contacts
with the can and with the floor: `contactPairs` sets Mochi's `normalViscousDampingCoefficient` to
2.5 s/m on both pairs, where the other labs leave these contacts undamped. In the drop probe, a cube
dropped flat from the table top into the can rebounds 516 mm undamped (restitution 0.76) and less than
1 mm at 2.5 s/m. The arm's DiffIK collision rows are the industrial throw labs' file,
`../mjh_arm/collision/dexpbt_shoulder_throw_industrial_table.collision_geometry.json`: it is in the arm's
base frame, and the table and the robot rise together, so its table box is still the table top.
Everything else is that of the armlimits floor lab.

Train it from scratch on 12 hosts, with the arguments of the armlimits floor line:

```bash
superdex-train ppo --lab assets/tasks/throw/throw_tianji_fixed_h2_wmap_armnoclip_shoulder_roomfloor_armlimits_w22rt_industrial.superdex_lab \
  --learn assets/tasks/throw/throw.ppo.superdex_learn --log_dir <log_dir> \
  --num_envs 512 --threads 56 --torch_threads 16 --device cuda --grad_all_reduce radix \
  --iterations 15000 --stop global_budget --seed 1 --set timeout_bootstrap=current_state \
  --set eval_every=500 --set eval_episodes=64 --set initial_eval=true
```

At about 2.4 s per iteration, as on the armlimits floor line, the run takes about 10 hours.

The bar was registered on 14 Dec 2026, before the lab had any policy data. Evaluate `model_14999` with
`MOCHI_PRECISION=single superdex_eval`, 200 episodes, `--first 0`, `--seed 0` and no `--variant`. The
policy passes with at least one landing in at least 30% of episodes and at least 0.5 landings per
episode.

## Differences from mjlab_hand

| What | Here | mjlab_hand |
| :---- | :---- | :---- |
| Hand | Wuji Hand 2.2 (Wuji Hand 2's finger ranges, wider than mjlab_hand's Wuji model) | mjlab_hand's Wuji MJCF |
| Finger actions | The Wuji rest pose plus 0.5 x action. Not upstream | The middle of each range plus action x half range |
| Contact (grasp, release, on table) | Geometric: surface distances within 2 mm, and the cube's box over the table top | Contact sensors |
| Objects | One 5 cm cube | DexPBT's throw set: the cube and small cuboids |
| Bucket | Static boxes, placed by the throw command | A mocap body of the same shape |
| Bucket and cube contact | Undamped. A cube dropped 15 cm onto the bucket floor bounces back about 12 cm, so landings settle more slowly | MuJoCo soft contact |
| Goal bonus | 500 once, on the step the landing counts | 2.0 on each step of the 0.1 s hold |
| Joint observations | Normalized to 0.9 of the joint range | Normalized to the full range |

## Damped contacts

The `_damped` labs damp the cube's contacts with the bucket and with the floor. Each one is its lab
plus `contactPairs`, which sets Mochi's `normalViscousDampingCoefficient` to 2.5 s/m on
`pair/spawn/cube|spawn/bucket` and `pair/spawn/cube|scene/ground`. The other labs leave these
contacts undamped. In SuperDex Asset Tuner drops at 200 Hz with BDF2, a cube dropped flat 0.41 m into
the lab garbage can rebounds 341 mm undamped (restitution 0.91) and less than 1 mm at 2.5 s/m, and it
stays in the can.

| Lab | Its undamped lab |
| :---- | :---- |
| `throw_wuji_fixed_h2_wmap_wuji22_skinned_rigidtips_industrial_damped.superdex_lab` | `throw_wuji_fixed_h2_wmap_wuji22_skinned_rigidtips_industrial.superdex_lab` |
| `throw_wuji_fixed_h2_wmap_ground_wuji22_skinned_rigidtips_industrial_damped.superdex_lab` | `throw_wuji_fixed_h2_wmap_ground_wuji22_skinned_rigidtips_industrial.superdex_lab` |
| `throw_wuji_fixed_h2_wmap_wuji22_industrial_damped.superdex_lab` | `throw_wuji_fixed_h2_wmap_wuji22_industrial.superdex_lab` |
| `throw_wuji_fixed_h2_wmap_wuji22_skinned_knuckle_rigidtips_industrial_damped.superdex_lab` | `throw_wuji_fixed_h2_wmap_wuji22_skinned_knuckle_rigidtips_industrial.superdex_lab` |
| `throw_tianji_fixed_h2_wmap_armnoclip_shoulder_w22rt_industrial_damped.superdex_lab` | `throw_tianji_fixed_h2_wmap_armnoclip_shoulder_w22rt_industrial.superdex_lab` |
| `throw_tianji_fixed_h2_wmap_armnoclip_shoulder_floor_w22rt_industrial_damped.superdex_lab` | `throw_tianji_fixed_h2_wmap_armnoclip_shoulder_floor_w22rt_industrial.superdex_lab` |
| `throw_tianji_fixed_h2_wmap_armnoclip_shoulder_floor_armlimits_w22rt_industrial_damped.superdex_lab` | `throw_tianji_fixed_h2_wmap_armnoclip_shoulder_floor_armlimits_w22rt_industrial.superdex_lab` |

## Known limits

- **Finger targets are not clamped.** The labs' finger slice sets no clamp. The policy can drive
  finger targets past the hard limits.
  The action clip bounds how far.
- **Finger speeds are sim-only.** Nothing caps finger speed, apart from a small velocity penalty. The
  action clip allows target rates up to about 50 rad/s, far above the 3.0 rad/s joint-target cap used on
  real Wuji hands. On a throw policy for an earlier version of the hand, some finger joint moved faster
  than 3.0 rad/s on 61% of decisions.
- **Contact is undamped.** A dropped cube rebounds with restitution near 0.9. MuJoCo's default contact,
  which the references use, is critically damped.
- **Contact steps are not fully converged at 4 Newton iterations.** On a throw policy for an earlier
  version of the hand, doubling the iteration cap lowered mean landings by about 18%.
- **Some signals lag one decision.** Terminations and metrics read from the `throw` and `goal` commands
  (`throw_failed`, `object_dropped`, `goal_timeout`, `max_successes`, `goal/successes`, ...) lag one
  decision. Rewards are current.

## Provenance and license

The task, its terms and its constants follow [mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) at
commit 28427c4: `src/mjlab_hand/grasp_throw/grasp_throw_env_cfg.py` and `src/mjlab_hand/tasks_common/`
(`tracker.py`, `mdp.py`, `env_builder.py`, `layouts.py`, `objects.py`). mjlab_hand is licensed under the
Apache License, Version 2.0; its notice is reproduced in [NOTICE](./NOTICE). mjlab_hand follows DexPBT's
`allegro_kuka_throw` (IsaacGymEnvs, BSD-3-Clause). The files in this directory are Apache-2.0
([LICENSE](./LICENSE)). The Wuji hand model is from Wuji Technology's wuji-description (MIT). The table
and the cube come from `../regrasp/scene/` under that directory's licence.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
