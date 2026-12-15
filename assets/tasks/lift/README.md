# Lift: FR3 V2 + 2F-85

An FR3 V2 arm with a Robotiq 2F-85 gripper lifts a 5 cm cube from a table to a goal in the air:
mjlab_manipulation's Lift as a SuperDex Lab lab, with its terms in C++.

| File | What it is |
| :---- | :---- |
| `lift_fr3_2f85.superdex_lab` | The lab. The arm is an `idc_jsc` actuator (JSC_V3's inverse-dynamics law) tracking mjlab's differential IK of the TCP's position; the action moves the TCP's position target (0.05 m per unit) and sets the gripper's closure. 1 s episodes of 50 decisions at 100 Hz backward Euler physics, rewards for reaching, lifting and bringing the cube to the goal, success within 5 cm of it. Variants `eval`, `eval500` (500 Hz physics, as upstream) and `play` |
| `lift.superdex_task` | Physics at 100 Hz, 1 s episodes; spawns the scene's `cube_50mm` |
| `lift.ppo.superdex_learn` | Upstream's Lift PPO settings (RSL-RL's runner config) |
| `scene/fr3_tabletop_floor.superdex_scene` | The FR3 + 2F-85 at its tabletop start pose (base at the origin, Z up, X toward the table) on `scene/lift_tabletop.mochi_scene` |
| `scene/lift_tabletop.mochi_scene` | The lab table, its top at z = 0 and its near edge 0.15 m ahead of the base, standing on a floor 0.5 m below its top, as upstream's table stands on mjlab's ground plane: a cube that leaves the table stays in reach of the observations |
| `scene/floor.mochi_prefab` | The floor, `assets/prefabs/simple_shapes/cube`'s unit cube mesh scaled; its frame is the box's corner |
| `@bots/lab_scenes/prefabs/lab_table.mochi_prefab`, `cube_50mm.mochi_prefab` | The 0.7 x 0.7 x 0.5 m table and the 5 cm, 0.1 kg cube, shared by the tasks' scenes: `assets/prefabs/simple_shapes/cube`'s unit cube mesh scaled, their frame the box's corner |

The robot (`fr3_v2_2f_85_right`) comes from `../robots/lab_robots.superdex_robots`.

## Train and evaluate

These commands show how to train and evaluate the lab; they don't establish a success benchmark. Run them from the
repository root with the `superdex-lab` and `superdex-learning` wheels installed and `superdex_eval` from the Lab
CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`). `--threads` sets the collector's and PyTorch's
thread counts. Training runs for 1500 iterations by default (`max_iterations` in the learn file); override it with
`--iterations`.

```bash
superdex-train ppo --lab assets/tasks/lift/lift_fr3_2f85.superdex_lab \
  --learn assets/tasks/lift/lift.ppo.superdex_learn --log_dir runs/lift \
  --num_envs 1024 --threads 88 --stop quota --seed 1
superdex_eval --lab runs/lift/params/lift_fr3_2f85.superdex_lab --variant eval \
  --policy runs/lift/model_1499.superdex_policy --episodes 256 --seed 0 \
  --out runs/lift/eval.jsonl
```

Success is `lift/episode_success`: 1 when the cube came within 5 cm of the goal at any decision of the episode (reduce Max).
Read it per row (`metrics`) or as its mean in the summary line. The lab names it as its `successMetric`, so the summary's
`successRate` is the share of episodes where it is 1.

`lift/at_goal` (`at_goal` reduced by `Last`) is the final-state version of the same test. Both are `at_goal` terms
(`superdex_lab/tasks/lift/src/lift_terms.h`).

## Contact and friction

The 2F-85's contact is Mochi's default in the lab: all nine of its collision links run penalty 1e9 with 5 mm
smoothing, a 1 mm threshold and friction 0.5. All actors use zero normal contact damping.

The lab draws the two finger tip links' friction at startup (`dr/robot/fingertip_friction`, U(0.3, 1.5)). This draw is
close to cosmetic: every 2F-85 link has a collision shape, and the undrawn ones (finger, knuckles, base) touch the cube
at friction 0.5, a contact friction of sqrt(0.5 x 1.0) = 0.71, and carry the grasp. Upstream's non-pad links don't
collide. In a Pick Up Block probe with a scripted 2F-85 grasp lifting a 0.1 kg block of friction 1.0, the lift succeeded
in every episode with the tip links' friction anywhere from 1e-4 to 2.25, and fell to 31% only with all nine gripper
links at 1e-4. A learned grasp could load the tips more than the scripted one.

## Physics solver

The lab steps contact with backward Euler and at most 4 Newton iterations per physics step (`newtonMaxIter` 4, an
absolute residual tolerance of 1e-3 and a relative step tolerance of 1e-12), with two 100 Hz physics steps per 50 Hz
decision. To distinguish steps that just miss tolerance from larger solver residuals, look at the share of steps with a
residual of 10 or more and at the largest residual.

## Provenance and license

The task, its terms and its constants follow mjlab_manipulation's Lift (`tasks/lift/env_cfgs.py`,
`rl_cfg.py`). The robot is `@bots/arm_hand_combos/fr3_v2_2f_85` (its README points to the arm's and the gripper's licenses). The
cube mesh the prefabs scale is `assets/prefabs/simple_shapes/cube`'s (CC-BY-4.0, Meta). The lab, scene, task and prefab
files are original SuperDex data.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
