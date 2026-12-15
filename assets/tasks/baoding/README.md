# Baoding balls

A palm-up Wuji Hand 2.2 rolls two balls around each other in its palm. Each episode draws a
direction, counter-clockwise or clockwise about the palm normal, and the policy turns the pair that
way. The task is mjlab_hand's `Baoding-Wuji` as a SuperDex Lab lab. Its command, `pair_spin`, is in
C++ in `superdex_lab/tasks/dexhand/` (`dexhand_components.cpp`).

| Lab | Robot | What it is |
| :---- | :---- | :---- |
| `baoding_wuji_fixed_h2_wmap_bbdamp_wuji22_skinned_settled_rigidtips.superdex_lab` | `assets/tasks/wuji22/bots/wuji_hand2_2_right_parity_skinned_rigid_tips.superdex_bot`, fixed palm up | Wuji Hand 2.2 with its skin and five rigid fingertips. Absolute joint targets, damped ball-ball contact, and both balls starting at their settled rest in the hand |
| `baoding_tianji_fixed_h2_wmap_armnoclip_side_wuji22_skinned_rigidtips_settled_reset_settle.superdex_lab` | `assets/tasks/wuji22/bots/tianji_m6_wuji22_parity_right_skinned_rigid_tips.superdex_bot`, side-mounted on the Tianji PRO stand | `baoding_tianji_fixed_h2_wmap_armnoclip_side_wuji22_skinned_rigidtips_settled.superdex_lab` with 25 control steps of zero action after each reset (`resetSettleSteps`). That lab's balls start near their rest in the hand, not at it, and fall and roll into it over about 20 control steps; here the episode starts once they are at rest |

Each lab names `baoding.base.superdex_lab` as its `base` (the hand-agnostic task) and adds its scene,
task, hand slot, action map and contact events. `baoding.ppo.superdex_learn` holds PPO's settings.

| File | What it is |
| :---- | :---- |
| `baoding.base.superdex_lab` | The shared task with no hand in it: rates, observations, the `spin` command, rewards, terminations, metrics and the `eval` and `play` variants |
| `baoding_wuji_wuji22_skinned_rigidtips.superdex_scene` | The hand fixed palm up in a Y-up world, its fingers in a cup pose, its joint PD from `assets/tasks/wuji_reorient/controllers/wuji_hand_jsc.superdex_controller`, and one spawnable ball |
| `baoding_wuji_settled_wuji22_skinned.superdex_task` | Two balls at the rest they settle to in this hand at zero action, raised 1 mm so neither starts inside a collider; 200 Hz physics, 10 s |
| `scene/ball.superdex_prefab` | A 40 mm, 40 g ball: an analytic sphere collider on the icosphere mesh, friction 1.0, contact stiffness 4e9, 1 mm smoothing |
| `scene/ball_icosphere_4subdiv.mochi.json` | The ball's mesh: a level-4 subdivided unit icosphere |
| `scene/baoding.mochi_scene` | Gravity (-9.81 m/s² along -Y), no ground, and a filter that keeps each finger's first link (layer `WujiLink1`) from touching the balls (layer `Object`) |
| `baoding.ppo.superdex_learn` | PPO settings (RSL-RL runner config): actor and critic MLPs of 512, 256 and 128 units, initial action std 0.5, 24 steps per environment, 10,000 iterations |
| `LICENSE`, `NOTICE`, `scene/LICENSE`, `scene/README.md` | Apache-2.0 and mjlab_hand's notice for the task files; CC-BY-4.0 for the icosphere |

## The task

| Setting | Value |
| :---- | :---- |
| Rates | 50 Hz control, 200 Hz physics with Mochi's BDF2 integrator, 10 s episodes (30 s in `play`) |
| Action | The hand's 20 joint positions, absolute: offset from the start pose, scale 0.5. Each action component is clipped to [-1, 1], and targets are clamped to the hard joint limits |
| Observations | Actor and critic alike: joint positions normalized by the joint limits, joint velocities, each ball's position relative to the rest point, each ball's orientation, each ball's linear and angular velocity (× 0.2), the commanded direction (+1 or -1), and the last action |
| Command `spin` | `pair_spin`. At reset it draws the direction (50/50), takes the palm normal against gravity, and sets the rest point at the balls' centroid. Each step it measures the turn of the line from ball a to ball b in the palm plane. The rate is clamped to ±6 rad/s |
| Rewards | `spin` (rate in the commanded direction) 2.5, `center` (centroid's distance from the rest point, m) -25, `drop` -250, `alive` 0.5, `action_rate` (squared action change) -0.05. These are mjlab_hand's weights × 50, because SuperDex Lab scales rewards by the control period and mjlab_hand does not |
| Termination | A ball more than 12 cm from the rest point in the palm plane or more than 6 cm below it; a controller fault; the time limit |
| Metrics | `spin/turns` (turns in the commanded direction per episode), `spin/rate`, `spin/center_distance`, `spin/direction` |
| Contact events | At each reset: ball-hand contact damping 50 s/m and friction 1.0, ball-ball contact damping 50 s/m, and ball contact damping 50 s/m. At startup: skin contact damping 50 s/m |
| Start | Fixed: the hand at its start pose and both balls at their settled rest, with no settle steps |
| Randomization | Only the spin direction. No domain randomization, observation noise or action noise |
| Variants | `eval` (as training, no random initial step), `play` (30 s episodes) |

The spin score has no minimum distance between the balls. A pair stacked one on top of the other can
earn spin while the top ball circles near the bottom ball's axis. The ball-ball damping keeps the
balls apart in practice, but it does not guard the score, so the results below also check stacking.
The lab does not compute stacking; read it from the recorded ball positions.

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed
and `superdex_eval` from the Lab CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`).
`--threads` is the collector's and torch's threads; fewer threads train the same lab but not bit for
bit the same run.

```bash
superdex-train ppo --lab assets/tasks/baoding/baoding_wuji_fixed_h2_wmap_bbdamp_wuji22_skinned_settled_rigidtips.superdex_lab \
  --learn assets/tasks/baoding/baoding.ppo.superdex_learn --log_dir runs/baoding \
  --num_envs 320 --threads 15 --stop quota --seed 1 --iterations 10000
superdex_eval --lab runs/baoding/params/baoding_wuji_fixed_h2_wmap_bbdamp_wuji22_skinned_settled_rigidtips.superdex_lab \
  --variant eval --policy runs/baoding/model_9999.superdex_policy --episodes 200 --seed 0 \
  --out runs/baoding/eval.jsonl
```

The command above trains from scratch. The release policy was instead fine-tuned on this lab from a
policy trained on the skinned Wuji Hand 2.2 Baoding lab; the results below are for that policy.

## Results

The release policy, evaluated deterministically on 200 episodes (`--variant eval`, seed 0), drops 0
of 200. Its mean spin rate is 5.96 rad/s: 5.96 in counter-clockwise episodes and 5.97 in clockwise
ones.

The balls were stacked 0.0% of the time in each direction (measured over 20 episodes with action
noise 0.1).

The bar: at most 20% of episodes dropped, a mean spin rate of at least 1.5 rad/s and at least
1.0 rad/s in each direction, and the two balls stacked under 5% of the time. 3 of 3 training seeds
meet it.

## Known limits

- The spin rate is clamped to 6 rad/s per decision, so `spin/rate` cannot exceed 6. A mean near 6
  says the balls turn at least that fast, not how fast.
- The start is fixed and only the direction is random, so with a deterministic policy the 200 `eval`
  episodes repeat one rollout per direction. They are not independent samples.
- The lab enforces no joint velocity limit. A policy can move the fingers faster than the real hand.
- Differences from mjlab_hand: the hand is rigidly mounted (mjlab_hand holds a floating base still
  with a stiff PD, and its observations and actions include the 6 base joints); the hand is Wuji
  Hand 2.2, where mjlab_hand uses Wuji Hand 1; the balls start where they settle in this hand. Mochi
  has no torsional or rolling friction coefficient, where mjlab_hand's balls and fingertip pads use
  MuJoCo's 6-D contact.

## Sharpa Wave lab

`baoding_sharpa_tilt_fixed_bbdamp.superdex_lab` is mjlab_hand's `Baoding-Sharpa-Tilt` on the Sharpa Wave left hand (`bots/sharpa_wave_01_left_fixed.superdex_bot`, its joint PD in `controllers/sharpa_wave_01_left_jsc.superdex_controller`), tilted by 0.3 rad as upstream, with the scene `baoding_sharpa_tilt.superdex_scene` and the task `baoding_sharpa_tilt.superdex_task`. Ball-ball contact is damped at 50 s/m.

Release result, 200 episodes with action noise 0.1: 2.5% drops; mean spin rate 4.33 rad/s counter-clockwise and 4.06 rad/s clockwise; the balls stacked 0.0% of the time. The Sharpa Wave hand model is in `assets/bots/hands/sharpa_wave_01`, with its LICENSE and NOTICE.

## Provenance and license

The task, its terms and its PPO settings are adapted from
[mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) at commit 28427c4 (`src/mjlab_hand/palm_tasks.py`,
task `Baoding-Wuji`; ball model in `src/mjlab_hand/juggling/juggle_env_cfg.py`), licensed under the
Apache License, Version 2.0 ([LICENSE](./LICENSE)). mjlab_hand's copyright notice is reproduced in
[NOTICE](./NOTICE). The hand's joint PD gains and effort limits follow the Wuji Hand 2 reorientation configuration of
[wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) (Wuji Technology, Apache-2.0, as stated in
`assets/tasks/wuji_reorient/README.md`). The Wuji Hand 2.2 model is from Wuji Technology's
[wuji-description](https://github.com/wuji-technology/wuji-description), MIT; see
`assets/bots/hands/wuji_hand2_2` for its LICENSE and NOTICE. The icosphere mesh is the original work
of Meta Platforms, Inc. and affiliates, distributed under the Creative Commons Attribution 4.0
International License ([scene/LICENSE](./scene/LICENSE)), as in `assets/prefabs/simple_shapes/sphere`.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
