# Policy clips

Record a lab's episodes under a policy (`superdex_clip`) and turn them into a single-file meshcat page (`make_clip.py`, run as a module from `superdex_lab/runtime/tools` with NumPy installed):

```bash
superdex_clip LAB.superdex_lab POLICY.superdex_policy /tmp/rec --episodes 4 [--marker goal.target] [--tracked arm.tcp]
python -m clips.make_clip /tmp/rec clip.html --viewer VIEWER.html --title "Reach, FR3" [--checkpoint TEXT] [--bot [NAME=]BOT.superdex_bot]...
```

- Markers and the tracked poses are `TaskEnv::PoseFromBase` names. Examples: `arm.tcp` (a registry arm's TCP), a task object, or a command's `<name>.target`. Lift uses `--tracked cube`.
- `SLOT:NAME` is a pose in a slot robot's base frame. Each `--tracked` pose pairs with the `--marker` in its place. A two-arm lab uses `--marker left:left_goal.target --marker right:right_goal.target --tracked left:left.arm.tcp --tracked right:right.arm.tcp`.
- `--viewer` takes any clip page these tools made, or a meshcat `dist/index.html` export.
- Smooth play clips: `superdex_clip LAB POLICY OUT --variant play --substeps 4 --period 1.5 --seconds 8.98` records one rollout through six goals without resets, posed every 4 physics steps (125 Hz at 500 Hz physics), with no observation noise. Rendered at 120 fps and encoded at 60 fps, it plays at 0.5x speed.
- `--bot` draws the links' visual meshes instead of their collision surfaces. For several robots, give one `--bot NAME=BOT.superdex_bot` per scene bot.
- Eval replays: `superdex_clip ... --tasks TASKS.pose_pool --actuators robot --physics-hz 1000` replays superdex_eval's held-out tasks on the robot's controller at its rate, as `superdex_eval` does with the same flags (and `$SUPERDEX_ARM_SPEC_OVERRIDES`). Episode `i` is eval row `i`.
- Goal poses: the recording's `marker_poses.bin` and `tracked_poses.bin` hold the markers' and tracked frames' full poses. `make_clip --ghost REGEX` then draws the matching actors again, transparent, carried from the first tracked pose to the first marker's, e.g. `--marker goal.target --tracked tcp --ghost '/2f_85_'` for a gripper at its goal. `--note NOTE.html` replaces the computed caption.
- Walking robots (G1): `superdex_clip LAB_clip.superdex_lab POLICY OUT --variant play --episodes 1 --substeps 4 --scalar 'twist.command[0]' --scalar 'twist.command[1]' --scalar 'twist.command[2]' --pose pelvis --pose <link>...` (a `--scalar NAME[i]` reads value i of a wider output), then `python -m clips.make_clip OUT clip.html --viewer V.html --title T --note NOTE.html --locomotion /pelvis --speed 0.5 --view 1 -0.7 0.9 --pose-visuals VISUAL.superdex_bot`. `--locomotion BASE` follows the base (the world moves under a fixed camera), draws a ground grid and arrows above the base for the commanded (blue, purple: yaw rate) and measured (orange) base velocity; `--pose-visuals BOT` draws BOT's render models on the recorded `--pose` links, for links without a collision surface (a humanoid's body), and fails when none matches; `--speed 0.5` plays at half speed. The G1's clip lab is `assets/tasks/g1_velocity_flat/g1_velocity_flat_mjlab_clip.superdex_lab` (fixed commands: stand, walk, turn, arc, sidestep, stand).
