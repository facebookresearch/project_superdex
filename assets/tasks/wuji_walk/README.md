# Wuji walk

A free Wuji Hand 2 (right) turned upside down walks on two fingertips. It uses the G1 velocity task's
MDP (`../g1_velocity_flat/g1_velocity_flat_mjlab_full_collision.superdex_lab`) remapped to the hand:
the gait, rewards and terminations are G1's, scaled to the hand's leg length. The release lab is
`wuji_walk_mr.superdex_lab` (middle and ring legs).

The G1 task's MDP follows unitree_rl_mjlab's `Unitree-G1-Flat` (Apache-2.0; see
`../g1_velocity_flat/README.md`, `../g1_velocity_flat/LICENSE` and `../g1_velocity_flat/NOTICE`).
[NOTICE](./NOTICE) lists this directory's sources and licenses.

## Files

`generate.py` writes the Wuji Hand 2 beta1 files (`wuji_walk_{im,mr}*`, the task, learn file and
`scene/`); the G1 files are read, never written. Run from this directory: `python3 generate.py`.

| File | What |
|---|---|
| `wuji_walk_mr.superdex_lab` | Variant B (the release lab): walks on the middle and ring fingers; thumb, index and pinky are arms |
| `wuji_walk_im.superdex_lab` | Variant A: walks on the index and middle fingers |
| `wuji_walk_{im,mr}.superdex_scene`, `_abd02` | The hand on the Wuji joint PD actuator (wuji_reorient/controllers/wuji_hand_jsc.superdex_controller's gains) in its start pose; `_abd02` puts the finger abduction effort at the bot's own 0.2 N m |
| `wuji_walk_{im,mr}_eval{,_abd02,_full_range}.superdex_lab` | The train lab plus the per-episode pass metrics; on the abd02 scene; at the curriculum's last command range without curricula |
| `wuji_walk_mr_wuji22.superdex_lab`, `wuji_walk_mr_wuji22_eval{,_abd02}.superdex_lab`, `wuji_walk_mr{,_abd02}_wuji22.superdex_scene` | Variant B on the Wuji Hand 2.2 (`../wuji22/bots/wuji_hand2_2_right_registry.superdex_bot`) |
| `wuji_walk_mr{,_abd02}_wuji22_skinned_rigidtips.superdex_scene` | The same scenes with the skinned Wuji Hand 2.2, its five fingertip pads rigid |
| `wuji_walk.superdex_task`, `wuji_walk.ppo.superdex_learn`, `scene/` | Byte copies of the G1 task, learn file and plane scene (kept here so the folder is self-contained) |

The hands' models, LICENSE and NOTICE are in `../../bots/hands/wuji_hand2_beta1/` and `../../bots/hands/wuji_hand2_2/`.
