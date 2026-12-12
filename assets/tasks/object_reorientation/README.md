# Object reorientation (DexPBT style)

A floating Wuji Hand 2.2 (right, palm down) above a table picks up a 5 cm cube and brings it to a
sequence of goal poses. Each goal is a position in a box above the table and a uniformly random
orientation. A goal counts when the cube is within 3 cm and 0.2 rad of it for 0.5 s. On each success
only the goal is redrawn; the hand keeps the cube and goes on to the next goal. The task is a SuperDex
Lab port of mjlab_hand's `Object-Reorientation` task, which follows NVIDIA's DexPBT reorientation task.

| Lab | Robot | What it is |
| :---- | :---- | :---- |
| `object_reorientation_wuji_fixed_wuji22_skinned_rigidtips.superdex_lab` | `../wuji22/bots/wuji_hand2_2_right_floating_regrasp_skinned_rigid_tips.superdex_bot` | Fixed-hand reorientation: the task with the port fixes written out, with the tolerance curriculum gated at 0.5 (below) |
| `object_reorientation_wuji_fixed_gate05_wuji22_skinned_rigidtips.superdex_lab` | The same | Fixed-hand reorientation, curriculum gate 0.5: the lab that introduced the 0.5 gate. The standard lab now has the same gate, so the two labs train and evaluate the same way (below) |

"Fixed" in the lab names means "with the port fixes", not a fixed mount: in both labs the hand's base
moves. The robot is the skinned Wuji Hand 2.2 with its five fingertips rigid, on a floating base of six
joints (x, y, z within ±0.25 m and roll, pitch, yaw within ±1.2 rad of an anchor 0.62 m up).

Both labs name `object_reorientation.base.superdex_lab` as their `base` (the hand-agnostic task) and add
the scene, the task and the hand slot. `object_reorientation.ppo.superdex_learn` holds PPO's settings
(RSL-RL's runner config).

| File | What it is |
| :---- | :---- |
| `object_reorientation.base.superdex_lab` | The shared task: actions, observations, the `dexpbt_goal` command, rewards, terminations, metrics and the tolerance curriculum |
| `object_reorientation_wuji_wuji22_skinned_rigidtips.superdex_scene` | The floating hand over the table and cube of `../regrasp/scene` (shared with the regrasp task), with its base and finger joint PD controllers |
| `object_reorientation_wuji.superdex_task` | The cube's spawn: center within ±5 cm of the table center, uniform rotation, 0.4643 m up (no rotation starts inside the table), dropped onto the table |
| `object_reorientation.ppo.superdex_learn` | mjlab_hand's PPO settings: MLP 512-256-128 (ELU) for actor and critic, learning rate 3e-4 with an adaptive KL schedule (0.01), 24 steps per environment, initial std 1.0, 10,000 iterations |
| `LICENSE`, `NOTICE` | Apache-2.0 for the mjlab_hand-derived files, with mjlab_hand's notice and the DexPBT, cube-mesh and Wuji origins. No geometry lives in this directory |

The command, curriculum and feature kinds (`dexpbt_goal`, `dexpbt_tolerance_curriculum`) are C++ in
`superdex_lab/tasks/dexhand/` (`dexhand_dexpbt.cpp`).

## The task

| Setting | Value |
| :---- | :---- |
| Rates | 50 Hz control, 200 Hz physics with Mochi's BDF2 integrator, 40 s episodes. No random initial step, no settling steps |
| Action | Base: joint deltas from the current target, 0.02 m and 0.08 rad per unit, clamped to the base's joint limits. Fingers: the 20 joint positions, absolute, offset from the episode's start pose, scale half of each joint range, clamped to the hard joint range. Each action component is clipped to [-1, 1] before scaling |
| Observations | Actor and critic are the same: base and finger joint positions (normalized) and velocities, palm pose and velocity, fingertips and cube keypoints from the palm, cube pose and velocity, keypoints from the goal, goal pose, progress, contact, the cube's rotation from the goal, the last action |
| Goal `reorient` | `dexpbt_goal`: position in [-0.12, 0.12] × [-0.12, 0.12] × [0.54, 0.72] m, uniform random orientation. Success: position error at most 0.03 × s m and angle error at most 0.2 × s^2.955 rad, with the cube lifted and touching the hand, for 0.5 s. s is the tolerance scale. Keypoints: the cube's 4 corners at 1.5 × its half size. Contact: a hand link within 2 mm of the cube's surface |
| Tolerance curriculum | `dexpbt_tolerance_curriculum` on the global `tolerance_scale`: s starts at 2.5 and shrinks by x0.9, at most once every 3000 steps, down to 1.0, once the mean successes per finished episode reach the gate. Gate: 0.5 in both labs. Evaluation runs at s = 1.0 |
| Terminations | Time-outs: 10 s on one goal, or 50 successes. Failures: the cube's center more than 0.1 m below the table top (a drop), any fingertip more than 1.5 m from the cube, a fault of either controller |
| Reset | Base joints ±0.02 m and ±0.05 rad, finger joints ±0.1 rad, around the scene's start pose |
| Contact | Coulomb friction 1.0 for cube-hand, cube-table and hand-table pairs (as mjlab_hand); skin friction coefficient set to about 1.43 at startup. Hard finger clamp (`softLimitFactor` 1.0), no gravity compensation, task criteria checked once per decision |
| Hand PD | Fingers: Wuji Hand 2's identified gains (stiffness 0.65-2.20, effort limits 0.21-1.06 N·m). Base: stiffness 300 (linear) and 60 (angular) |
| DR | None beyond the reset noise (as mjlab_hand) |
| Variants | `play` (40 s episodes) |

Rewards are DexPBT's coefficients x 0.01 (the rl_games reward scale) x 50 Hz, since SuperDex Lab
scales rewards by dt and mjlab_hand does not.

| Term | Weight |
| :---- | :---- |
| Fingertip progress (best-so-far fingertip distance to the cube), until lifted | 25 |
| Lift shaping (clearance, up to 0.5 m), until lifted | 10 |
| Lift bonus, once, when the clearance passes 5 cm | 150 |
| Grasp contact (thumb and another fingertip), until lifted | 0.25 |
| Keypoint progress (best-so-far keypoint distance to the goal), while lifted | 100 |
| Goal bonus, on each step near the goal | 20 |
| Base joint speed, L1 | -0.0015 |
| Finger joint speed, L1 | -0.00015 |

### The curriculum gate

Both labs shrink the tolerance scale once the mean successes per episode reach 0.5. Each overrides the
base lab's gate of 1.0; interval (3000 steps), shrink (x0.9) and final scale (1.0) are unchanged. The
gate05 lab introduced the 0.5 gate because seeds trained at a gate of 1.0 could stall at a tolerance
scale of 1.64 and never train at the evaluation tolerance. The standard lab took the same gate later,
for the same reason; its released policies were trained at the earlier gate of 1.0. The 0.5 gate is
not mjlab_hand's: upstream gates the curriculum at 1.0 for non-Allegro hands.

## Differences from mjlab_hand

1. Objects: the cube only. mjlab_hand trains on DexPBT's four cuboid sets.
2. Contact is geometric (a hand link within 2 mm of the cube's surface); mjlab_hand reads MuJoCo contact sensors.
3. A zero finger action holds the episode's start pose, not the middle of each joint's range.
4. Physics: Mochi with BDF2 at 200 Hz; mjlab_hand uses MuJoCo.
5. A controller fault ends the episode.
6. The curriculum check averages the episodes that ended in the window; mjlab_hand averages each environment's last finished episode. It checks once per 3000-step interval; mjlab_hand checks at every step once the interval has passed.
7. The step a goal is reached counts in that step's successes, one step earlier than in mjlab_hand.
8. The hand is Wuji Hand 2.2 with Wuji Hand 2's identified finger gains, about 3-4x the stiffness of mjlab_hand's Wuji Hand 1 PD. Its finger ranges differ from Wuji Hand 1's.
9. The curriculum gate of 0.5 in both labs (above).

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed and
`superdex_eval` from the Lab CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`). Pass
`--iterations`: the run's length is otherwise the learn file's `max_iterations`. The released policies
were trained across several hosts, and the standard lab's policies were fine-tuned on the rigid-tips
lab; this single-host command trains the same lab but does not reproduce those runs bit for bit.

```bash
superdex-train ppo \
  --lab assets/tasks/object_reorientation/object_reorientation_wuji_fixed_gate05_wuji22_skinned_rigidtips.superdex_lab \
  --learn assets/tasks/object_reorientation/object_reorientation.ppo.superdex_learn \
  --log_dir runs/object_reorientation_gate05 --num_envs 6144 --stop quota --seed 1 --iterations 10000
superdex_eval \
  --lab runs/object_reorientation_gate05/params/object_reorientation_wuji_fixed_gate05_wuji22_skinned_rigidtips.superdex_lab \
  --policy runs/object_reorientation_gate05/model_9999.superdex_policy \
  --episodes 200 --seed 0 --out runs/object_reorientation_gate05/eval.jsonl
```

For the standard lab, use `object_reorientation_wuji_fixed_wuji22_skinned_rigidtips.superdex_lab` in both
commands. The score is the share of the 200 episodes that reach at least one goal (the lab's
`reorient/successes` metric at the episode's end). Drops are episodes that end on `object_dropped`.

## Results

200 evaluation episodes of the default variant at `--seed 0`, at the final tolerance (s = 1.0).
Evaluation is deterministic. The bar: at least one goal in at least 20% of episodes. Drops are reported,
not gated.

| Lab | Episodes with at least one goal | Goals per episode | Drops (of 200) | Training seeds meeting the bar |
| :---- | :---- | :---- | :---- | :---- |
| `object_reorientation_wuji_fixed_wuji22_skinned_rigidtips` | 59.0% | 1.60 | 70 | 4 of 5 |
| `object_reorientation_wuji_fixed_gate05_wuji22_skinned_rigidtips` | 71.5% | 2.76 | 61 | 3 of 3 |

The standard lab's policies were fine-tuned on the rigid-tips lab at the earlier curriculum gate of 1.0.
Its failing seed starts from a base checkpoint that already fails the bar without fine-tuning.

## Known limits

- The cube is dropped often: in 70 and 61 of 200 evaluation episodes.
- The goal bonus is paid on every step near the goal (DexPBT's form), so a policy can earn it while
  staying near a goal without completing the 0.5 s hold.
- The labs enforce no finger joint speed limit beyond the small finger speed penalty. The policies'
  finger speeds have not been checked against a real hand's limits.

## Provenance and license

The task, its terms and its constants are ported from
[mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) at commit 28427c4 (Apache-2.0; see
[LICENSE](./LICENSE) and mjlab_hand's notice in [NOTICE](./NOTICE)). mjlab_hand re-implements, without
copying code, NVIDIA's DexPBT tasks in IsaacGymEnvs (`isaacgymenvs/tasks/allegro_kuka`, BSD-3-Clause).
This port follows mjlab_hand, not IsaacGymEnvs. The table and the 5 cm cube come from `../regrasp/scene`;
the cube mesh is the original work of Meta Platforms, Inc. and affiliates (CC-BY-4.0). The Wuji Hand 2.2
meshes load from `bots/hands/wuji_hand2_2` (Wuji Technology's hand description, MIT; see that package's
LICENSE and NOTICE).

**You are responsible for ensuring your use is compatible with all applicable licenses.**
