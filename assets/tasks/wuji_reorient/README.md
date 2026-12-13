# Wuji Hand 2 cube reorientation

A Wuji Hand 2 turns a 5.4 cm cube to a sequence of goal orientations: wuji-mjlab's
`WujiHand2_Reorient` task family as SuperDex Lab labs, with its observations, actions, goal,
events, rewards, curricula and domain randomization (DR) in C++.

| Lab | Robot | What it is |
| :---- | :---- | :---- |
| `wuji_reorient.superdex_lab` | `bots/wuji_hand2_beta1_right_reorient.superdex_bot`, mounted palm up | The parity lab: wuji-mjlab's contact and joint settings (friction 0.7, 4x Mochi's contact stiffness, 1 mm penalty smoothing, the proximal links colliding with nothing, mjlab's self-collision overlay, damping only from the actuators) |
| `wuji_reorient_palm_down.superdex_lab` | Registry robot `wuji_hand2_beta1_right`, mounted palm down | `WujiHand2_Reorient_PalmDown`: the cube handed over into the palm-down hand by a force that fades out over the first 10 steps, and a gravity curriculum |
| `wuji_reorient_skinned.superdex_lab` | Registry robot `wuji_hand2_beta1_skinned_right`, palm up | The palm-up task on the skinned hand: a deformable skin stands in for the fingers' proximal, middle and tip links, and its contacts count for the link whose bone lies nearest |
| `wuji_arm_reorient_fr3.superdex_lab`, `wuji_arm_reorient_fr3_left.superdex_lab` | Registry robots `fr3_v2_wuji_right` and `fr3_v2_wuji_left` | The palm-up task with the skinned hand on an FR3 v2 arm: the policy also moves the arm's flange, 1 cm and 0.05 rad per unit of action and decision (actions are not clipped), within a 10 cm box and a 0.6 rad tilt of its start, through the arm's IK-JSC |
| `wuji_arm_reorient_tianji_side.superdex_lab` | Registry robot `tianji_m6_wuji_side_right` (unskinned hand) | The same arm task on a Tianji M6, side-mounted on the Tianji PRO stand (`scene/wuji_reorient_side.mochi_scene` adds the stand and shoulder as static collision meshes from `bots/torsos/tianji_pro_stand`, `bots/torsos/tianji_pro_shoulder`), with the robots' own contact and joint settings and a reset grasp that opens 1.25x as far |
| `wuji_arm_reorient_tianji.superdex_lab` | Registry robot `tianji_m6_wuji_side_right` (unskinned hand; the registry entry names the side-mounted bot too) | The same arm task on a Tianji M6 with its base axis horizontal (the station's shoulder-mount orientation; no stand or shoulder is modeled): the arm at its palm-up start pose (every joint at least 18% of its range from a limit); IK-JSC tracks the commanded flange pose |
| `wuji_arm_reorient_palm_down.superdex_lab` | Registry robot `tianji_m6_wuji_side_right` (unskinned hand) | The palm-down task on the same horizontally mounted Tianji M6: the arm at its palm-down start pose, the cube handed over into the palm-down hand with the palm-down lab's gravity curriculum, a spawn 1.2 cm nearer the palm, the reset grasp opened 1.5x, and three arm penalties on the commanded flange (its angle and offset from the start, and its action) |
| `*_wuji22*.superdex_lab` | The Wuji Hand 2.2 robots in `../wuji22/` (`../wuji22/wuji22_robots*.superdex_robots`) | The Wuji Hand 2.2 versions: `wuji_reorient_palm_down_wuji22` (unskinned 2.2 hand), and, with the skinned 2.2 hand whose five fingertip pads are rigid, `wuji_reorient_wuji22_skinned_rp_rigidtips` (palm up), `wuji_reorient_palm_down_wuji22_skinned_rigidtips`, `wuji_arm_reorient_fr3{,_left}_wuji22_skinned_rigidtips`, `wuji_arm_reorient_tianji_side_wuji22_skinned_rigidtips` and `wuji_arm_reorient_palm_down_wuji22_skinned_rigidtips` (the arm labs, whose resets also keep the cube out of every rigid hand link) |

Every lab names `wuji_reorient.base.superdex_lab` as its `base` (the task they share) and adds its
scene, task and robot. The registry robots come from `../robots/lab_robots.superdex_robots`; their
contact and joint settings are the bots' own. `wuji_reorient.ppo.superdex_learn` holds PPO's settings
(RSL-RL's runner config), sized for 8,192 environments in all.

| File | What it is |
| :---- | :---- |
| `*.superdex_scene`, `*.superdex_task` | The hand or arm in a Y-up world, and the cube under the task root with its spawn pose class |
| `scene/wuji_reorient.mochi_scene` | Gravity, and the layer filter that keeps the fingers' proximal links (layer `WujiLink1`) from touching the cube (layer `Object`) |
| `scene/cube.superdex_prefab`, `scene/cube_default_contact.superdex_prefab` | The cube with the parity lab's contact settings, and with Mochi's defaults |
| `scene/cube_fine_mesh.mochi.h5` | The cube's mesh, a copy of `assets/cube`'s |
| `scene/render/wuji_cube_faces.glb` | Both cubes' render model: a unit cube with one colour per face and dark chamfered edges, which the prefabs scale to 5.4 cm, so viewers and clips show the cube's orientation: +X red, −X cyan, +Y green, −Y magenta, +Z blue, −Z yellow, the clip tool's goal-cube colours. Plain base colours (no textures); written by `scene/render/make_wuji_cube_faces.py` (needs numpy and trimesh) |
| `bots/wuji_hand2_beta1_right_reorient.superdex_bot`, `controllers/wuji_hand_jsc.superdex_controller` | The parity lab's hand (fixed root, default grasp, wuji-mjlab's armature, effort limits and contact) and its joint PD, written by `generate.py` (`python3 generate.py` from this directory) |

## The task

| Setting | Value |
| :---- | :---- |
| Rates | 20 Hz control, 200 Hz physics with Mochi's BDF2 integrator, 50 s episodes; training episodes start at a random step. Variant `mjlab_100hz`: wuji-mjlab's 100 Hz backward Euler |
| Action | The hand's 20 joint positions, absolute: offset from the default grasp, scale 0.5, within 0.9 of the joint limits, a 0.4 s warm-up |
| Actor | Normalized joint positions and target errors, the cube's position and rotation error, the last action; 3 frames each, with uniform and Gaussian noise and 2% outliers on the cube |
| Critic | The actor's terms without noise, plus joint velocities and offsets, fingertips, the cube's pose and velocities, the push, the goal's and the episode's progress, the cage fill, the DR ratios and the palm rotation |
| Goal `goal` | `orientation_goal`: within 0.2 rad for 5 decisions, the next goal 20 decisions later |
| Events | `palm_tilt`: at each reset, a palm pitch U(-0.4, 0.1) rad that turns gravity and the cube's spawn about the mount. `push`: every U(0.6, 1.8) s from 3 s on, up to 0.15 m/s on the cube, scaled by the push curricula |
| Termination | `cage_drop`: the `cage_escape` reward's counter reaching 10 (wuji-mjlab's cage rule) |
| Contact | Undamped: normal contact damping 0 on every actor in training and evaluation. A free cube on a rigid palm with the parity cube's contact, at the labs' 200 Hz BDF2, rebounds with restitution about 0.9; MuJoCo's default contact, which the references use, is critically damped. `damped` and `eval_damped` (below) opt into 1 s/m |
| Spawn check | A reset draws the cube's pose again while a vertex of a colliding hand link lies more than 2 mm inside the cube, up to 10 times, and keeps the last draw: about 4% of palm-up starts (81 of 2,000 resets of `wuji_reorient`) still begin with the cube slightly inside the hand. wuji-mjlab has no spawn check |
| DR | At startup: link friction, link mass and inertia, cube size, mass and center of mass, finger shape scale, actuator stiffness and damping, joint armature. Each episode: a joint encoder offset of up to 0.01 rad. The reset opens the flex joints U(-0.3, -0.1) rad from the default grasp |
| Variants | `eval`, `play` (no noise, DR, encoder offset or pushes; 60 s), `damped` and `eval_damped` (1 s/m normal contact damping on the hand and the cube), `eval500_1sm` (500 Hz and that damping) |

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed and `superdex_eval` from the Lab
CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`). `--threads` is the collector's and torch's threads: the
release's results used 88 on one host; fewer threads train the same lab but not bit for bit the same run. Pass `--iterations`: the run's
length is otherwise the learn file's `max_iterations`.

```bash
superdex-train ppo --lab assets/tasks/wuji_reorient/wuji_reorient.superdex_lab \
  --learn assets/tasks/wuji_reorient/wuji_reorient.ppo.superdex_learn --log_dir runs/wuji_reorient \
  --num_envs 8192 --threads 88 --stop quota --seed 1 --iterations 10000
superdex_eval --lab runs/wuji_reorient/params/wuji_reorient.superdex_lab --variant play \
  --policy runs/wuji_reorient/model_9999.superdex_policy --episodes 256 \
  --out runs/wuji_reorient/eval.jsonl
```

The release trains 10,000 iterations (`wuji_reorient.ppo.superdex_learn` says 5000) and evaluates the `play` variant at
the lab's own seed (no `--seed`; `--seed N` draws other episodes). The score is goals per episode: the mean over the 256
rows of `reorient_command/goal_reach_count`. The bar: at least 29.1 goals per episode. Drops are rows whose outcome is
`cage_drop`. The summary's `successRate` is the share of episodes that reach at least one goal.

## Known limits

- `wuji_reorient_palm_down`: 35 of the 256 fixed test starts (the `play` variant at the lab's seed) drop the cube for every policy tried and at zero action, each at the same decision, while the hand-over still carries half the cube's weight. They cluster at a small spawn offset across the palm and score near 0 goals for every policy.
- `wuji_arm_reorient_fr3`: a trained policy can hold the arm's joint 6 past the 0.9 soft-range edge, where its normalized observation (actor and critic) saturates at -1; one release policy did so on 92.7% of the decisions of two `eval` episodes. The other arm labs do not show this.

## Provenance and license

The task, its terms and its constants follow wuji-mjlab's `WujiHand2_Reorient` and
`WujiHand2_Reorient_PalmDown`, at [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab)'s
[v2026.9.27](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.9.27) release (Wuji
Technology, Apache-2.0); `generate.py` writes them, and `superdex_lab/tasks/reorient/` adapts
wuji-mjlab's code. wuji-mjlab's copyright and NOTICE are reproduced in [NOTICE](./NOTICE), and the
Apache License text is [LICENSE-APACHE](./LICENSE-APACHE). The parity lab's hand bot is a
modification of `@bots/hands/wuji_hand2_beta1` (Wuji Technology's Wuji Hand 2 description; see that
package's README and MIT [LICENSE](../../bots/hands/wuji_hand2_beta1/LICENSE)). The cube mesh is the
original work of Meta Platforms, Inc. and affiliates, distributed under the Creative Commons
Attribution 4.0 International License ([LICENSE](./LICENSE)), as in `assets/cube`.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
