# Sharpa walk

A free Sharpa Wave hand (right) turned upside down walks on two fingertips. It uses the G1 velocity
task's MDP (`../g1_velocity_flat/g1_velocity_flat_mjlab_full_collision.superdex_lab`), remapped to the
hand as `../wuji_walk/` does for Wuji Hand 2: the gait, rewards and terminations are G1's, scaled to
the hand's leg length (equal to Wuji's within 1%, so every speed, time and length setting is Wuji's;
force thresholds are ×2 for the weight). The release lab is `sharpa_walk_mr.superdex_lab`.

- **Assumed actuator caps.** The upstream Sharpa Wave MJCF sets no force range. The effort limits are
  Wuji Hand 2's bot limits ×2 (the Sharpa/Wuji mass ratio at equal leg length): MCP flex 4.0, finger
  abduction 0.4, PIP/DIP 0.6, pinky CMC 0.6, thumb CMC flex/abduction 1.2, thumb MCP flex 0.6, thumb
  MCP abduction 0.4, thumb IP 0.6 N m.
- The hand hangs from a massless `walk_base` root link (Hard joint to the palm), so the base frame is
  z up as the G1 MDP expects.

The G1 task's MDP follows unitree_rl_mjlab's `Unitree-G1-Flat` (Apache-2.0; see
`../g1_velocity_flat/README.md`, `../g1_velocity_flat/LICENSE` and `../g1_velocity_flat/NOTICE`).
[NOTICE](./NOTICE) lists this directory's sources and licenses.

## Files

`generate.py` writes every file here except this README, plus
`../../bots/hands/sharpa_wave_01/right/sharpa_wave_01_right_walk.superdex_bot`. The G1 files and the
Sharpa bot are read, never written. Run from this directory: `python3 generate.py`.

| File | What |
|---|---|
| `sharpa_walk_mr.superdex_lab` | Variant B (the release lab): walks on the middle and ring fingers; thumb, index and pinky are arms |
| `sharpa_walk_im.superdex_lab` | Variant A: walks on the index and middle fingers; thumb, ring and pinky are arms |
| `sharpa_walk_{im,mr}.superdex_scene` | `sharpa_wave_01_right_walk` on the MJCF joint PD with the assumed effort limits, upside down in its start pose on the G1 plane |
| `sharpa_walk_{im,mr}_abd02.superdex_scene` | The same with the finger abduction effort at 0.2 N m (half the assumed 0.4) |
| `sharpa_walk_{im,mr}_eval.superdex_lab` | The train lab plus the per-episode pass metrics (tracking kernel at 0.05 m/s, gait-clock match, touchdowns per leg) |
| `sharpa_walk_{im,mr}_eval_abd02.superdex_lab` | The eval lab on the abd02 scene |
| `sharpa_walk_{im,mr}_eval_full_range.superdex_lab` | The eval lab at the curriculum's last command range (-0.15 to 0.3 m/s), without curricula |
| `sharpa_walk.ppo.superdex_learn`, `scene/` | Byte copies of the G1 learn file and plane scene (kept here so the folder is self-contained; episode rates live directly in the `.superdex_lab` files) |

The hand's model, LICENSE and NOTICE are in `../../bots/hands/sharpa_wave_01/`.
