# In-hand rotation

A cylinder rests in a palm-up Wuji Hand 2.2. The policy turns it to a goal orientation. The task is
mjlab_hand's `InHand-Rotation-Wuji` as SuperDex Lab labs, with its observations, actions, goal,
rewards and terminations in C++.

| Lab | Robot | What it is |
| :---- | :---- | :---- |
| `inhand_rotation_wuji_fixed_h2_wmap_wuji22.superdex_lab` | `assets/tasks/wuji22/bots/wuji_hand2_2_right_parity.superdex_bot`, fixed palm up | Wuji Hand 2.2 without skin. Its 21 cover links have the friction and link groups of the links they are welded to |
| `inhand_rotation_wuji_fixed_h2_wmap_wuji22_skinned_rigidtips.superdex_lab` | `assets/tasks/wuji22/bots/wuji_hand2_2_right_parity_skinned_rigid_tips.superdex_bot`, fixed palm up | Wuji Hand 2.2 with skin. The skin is a 3k mesh cut at the fingertips. The five fingertip pads are rigid, with the skin tips' 14k collision meshes |

Both labs name `inhand_rotation.base.superdex_lab` as their `base` (the shared task, with no hand in
it) and add their scene, task and hand. `inhand_rotation.ppo.superdex_learn` holds PPO's settings
(RSL-RL's runner config), mjlab_hand's settings for this task.

| File | What it is |
| :---- | :---- |
| `inhand_rotation_wuji_wuji22.superdex_scene`, `inhand_rotation_wuji_wuji22_skinned_rigidtips.superdex_scene` | The hand fixed palm up at the origin of a Y-up world in its start pose, with the joint PD from `assets/tasks/wuji_reorient/controllers/wuji_hand_jsc.superdex_controller`, and one spawnable cylinder |
| `inhand_rotation_wuji.superdex_task` | The cylinder 8 cm above the goal point along the tilted gravity, with a uniformly random orientation; 200 Hz physics, 10 s |
| `scene/inhand_rotation.mochi_scene` | Gravity (Y-up, no ground), and the layer filter that keeps each finger's link1 (layer `WujiLink1`) from touching the cylinder (layer `Object`) |
| `scene/cylinder.superdex_prefab` | An 8 cm x 8 cm, 50 g cylinder (mjlab_hand's `cylinder_medium` size and mass) with a mesh collider: friction 0.7, contact stiffness 4e9, 1 mm smoothing |
| `scene/cylinder.glb` | The cylinder's render model: Meta's simple-shapes cylinder with patterned sides and a half-blue top cap, so its rotation shows. Its collision mesh is the simple-shapes cylinder's (`assets/prefabs/simple_shapes/cylinder`), which the prefab scales |

## The task

| Setting | Value |
| :---- | :---- |
| Rates | 20 Hz control, 200 Hz physics with Mochi's BDF2 integrator, 10 s episodes. No settle steps; success and termination are checked at each decision |
| Hand | 20 position-controlled joints. Stiffness 0.65-2.20, effort limits 0.21-1.06 (set in the lab). Start pose: fingers (0.3, 0, 0.4, 0.4) rad; thumb flexed 1.2 rad and abducted -1.3 rad, so it walls the palm |
| Action | The 20 joint targets, absolute: the start pose plus 0.5 rad per unit of action (wuji-mjlab's action map). Actions are clipped to [-1, 1] and the targets are low-passed (EMA 0.8), as in mjlab_hand. No soft-limit clamp |
| Actor (79) | Joint positions less the start pose, joint velocities, the cylinder's position, orientation and velocities (x 0.2) in the hand frame, the goal orientation, the rotation from goal to cylinder (two rows of its matrix), the previous action. Uniform noise on joint positions (±0.01 rad), joint velocities (±1.5 rad/s) and the cylinder position (±0.01 m) |
| Critic | The actor's terms without noise |
| Goal `goal` | `orientation_goal`: a uniformly random orientation at reset, held all episode; threshold 0.1 rad |
| Events | `palm_tilt`: a fixed 30° pitch about the hand's x axis. The hand stays fixed and gravity turns |
| Rewards | `rot_rew`: 1 / (rotation error + 0.1), weight 0.02. `reach_goal_bonus`: 1 while the error is within 0.1 rad, weight 1.0. `action_rate_l2`: weight -1e-6. Both rotation terms read the cylinder after the step's physics (`live_rotation_alignment`, `live_reach_goal_bonus`). Rewards are scaled by the step time, as in mjlab_hand |
| Terminations | `object_dropped`: the cylinder 24 cm or more from a fixed point near the palm (`drop`, a `fixed_point` command). `fault`: a controller fault. The time limit |
| Randomization | Each reset: hand joints start ±0.1 rad around the start pose; fingertip (distal, nail, pad) to cylinder friction U(1.0, 1.3); every other hand link to cylinder 1.0. The skinned lab sets the skin's friction to 1.43 at startup |
| Metrics | `rotation/episode_success` (1 if the error was within 0.1 rad at some decision), `rotation/at_goal` (share of steps within 0.1 rad), `rotation/rot_dist` (mean error), `rotation/final_rot_dist` |
| Variants | `play`: 30 s episodes, no observation noise |

The reward kinds `rotation_alignment`, `live_rotation_alignment` and `live_reach_goal_bonus`, and the
`fixed_point` command, are in `superdex_lab/tasks/dexhand/` (`dexhand_rotation.cpp`). The goal is the
reorient family's `orientation_goal` (`superdex_lab/tasks/reorient`).

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed and `superdex_eval` from the Lab
CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`). `--threads` is the collector's and torch's threads; fewer
threads train the same lab but not bit for bit the same run.

```bash
superdex-train ppo --lab assets/tasks/inhand_rotation/inhand_rotation_wuji_fixed_h2_wmap_wuji22.superdex_lab \
  --learn assets/tasks/inhand_rotation/inhand_rotation.ppo.superdex_learn --log_dir runs/inhand_rotation \
  --num_envs 320 --threads 15 --stop quota --seed 1 --iterations 10000
superdex_eval --lab runs/inhand_rotation/params/inhand_rotation_wuji_fixed_h2_wmap_wuji22.superdex_lab \
  --policy runs/inhand_rotation/model_9999.superdex_policy --episodes 200 --seed 0 \
  --out runs/inhand_rotation/eval.jsonl
```

The release evaluates the lab itself (no `--variant`, so with observation noise) for 200 episodes at seed 0.
Success is the share of episodes whose `rotation/episode_success` is 1. Drops are episodes that end on
`object_dropped`. The bar: success in at least 30% of episodes and drops in at most 30%.

| Lab | Policy | Success | Drops | Training seeds meeting the bar |
| :---- | :---- | :---- | :---- | :---- |
| `inhand_rotation_wuji_fixed_h2_wmap_wuji22` | Trained from scratch on this lab | 98.5% | 1.5% | 3 of 3 |
| `inhand_rotation_wuji_fixed_h2_wmap_wuji22_skinned_rigidtips` | Fine-tuned on this lab | 98.0% | 2.0% | 3 of 3 |

The commands above train from scratch. The rigid-tips policy was fine-tuned from an earlier policy; that
recipe is not given here.

## Known limits

- The finger action is absolute, so the hard-limit clamp the labs set (`clampToLimits`) has no effect. A policy can drive finger targets past the joint limits.
- Nothing in the labs caps finger speed: no joint velocity limit is enforced.
- Contact is undamped (normal contact damping 0). MuJoCo's default contact, which mjlab_hand uses, is critically damped.
- Mochi has no torsional or rolling friction. mjlab_hand uses them on the object and the fingertip pads.

## What differs from mjlab_hand

- **No ContactExplorer.** mjlab_hand adds a learned exploration reward (`contact_explorer_reward`, weight 0.02) and its reset event. These labs do not have it.
- **One goal per episode.** mjlab_hand runs 20 s episodes and redraws the goal every 8-12 s, resetting the object each time. Here each 10 s episode has one goal.
- **Action map.** mjlab_hand offsets targets to each joint's mid-range and scales by its half range. Here targets are offset to the start pose and scaled by 0.5 rad.
- **Hand.** mjlab_hand uses Wuji Hand 1. These labs use Wuji Hand 2.2, whose joint gains and effort limits are about 3-4 times mjlab_hand's.
- **Start pose.** mjlab_hand's thumb values do not map onto this hand's joint zeros, so the thumb has its own start pose (above).
- **Palm tilt.** Gravity is tilted 30°. mjlab_hand's mount puts its palm about 26° from vertical.
- **Observations** are in the hand frame. `goal_rel_rot` is two rows of the rotation matrix (6 values) where mjlab_hand uses a quaternion (4).
- **Physics** is 200 Hz BDF2 in Mochi; mjlab_hand uses 100 Hz MuJoCo.
- **Terminations.** The drop check measures from a fixed point near the palm. The `fault` termination is ours.
- **Rewards.** `reach_goal_bonus` is 1 with weight 1.0; mjlab_hand's is 100 with weight 0.01.
- **PPO budget.** mjlab_hand trains 40,000 iterations; the release trains 10,000. The rest of `inhand_rotation.ppo.superdex_learn` is mjlab_hand's.

## Sharpa Wave lab

`inhand_rotation_sharpa_wmap.superdex_lab` is mjlab_hand's `InHand-Rotation-Sharpa-Right` on the Sharpa Wave right hand (`bots/sharpa_wave_01_right_fixed.superdex_bot`, its joint PD in `controllers/sharpa_wave_01_right_jsc.superdex_controller`), with the scene `inhand_rotation_sharpa.superdex_scene`, the task `inhand_rotation_sharpa.superdex_task`, and the cylinder at 0.8 scale (`scene/cylinder_sharpa.superdex_prefab`, `scene/inhand_rotation_sharpa.mochi_scene`). Finger targets are absolute: the start pose + 0.5 rad per unit of action, with actions clipped to [-1, 1].

Release result, 200 evaluation episodes, seed 0: success in 97.0% of episodes, 3.5% drops. The Sharpa Wave hand model is in `assets/bots/hands/sharpa_wave_01`, with its LICENSE and NOTICE.

## Provenance and license

The task, its terms and its constants follow the in-hand rotation task of
[mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) at commit 28427c4
(`src/mjlab_hand/in_hand_rotation/`, task `InHand-Rotation-Wuji`), licensed under the Apache License,
Version 2.0 ([LICENSE](./LICENSE), [NOTICE](./NOTICE)). The action map follows
[wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) (Wuji Technology, Apache-2.0). The hand
bots load Wuji Technology's Wuji Hand 2.2 model from `assets/bots/hands/wuji_hand2_2` (MIT; see that
package's LICENSE and NOTICE). The cylinder's mesh and render model are copies of Meta's simple-shapes
cylinder, the original work of Meta Platforms, Inc. and affiliates, distributed under the Creative
Commons Attribution 4.0 International License ([scene/LICENSE](./scene/LICENSE); see
[scene/README.md](./scene/README.md)).

**You are responsible for ensuring your use is compatible with all applicable licenses.**
