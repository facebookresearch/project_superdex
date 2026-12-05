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
| `scene/floor.mochi_prefab` | The floor, `assets/cube`'s unit cube mesh scaled; its frame is the box's corner |
| `@bots/lab_scenes/prefabs/lab_table.mochi_prefab`, `cube_50mm.mochi_prefab` | The 0.7 x 0.7 x 0.5 m table and the 5 cm, 0.1 kg cube, shared by the tasks' scenes: `assets/cube`'s unit cube mesh scaled, their frame the box's corner |

The robot (`fr3_v2_2f_85_right`) comes from `../robots/lab_robots.superdex_robots`.

## Provenance and license

The task, its terms and its constants follow mjlab_manipulation's Lift (`tasks/lift/env_cfgs.py`,
`rl_cfg.py`). The robot is `@bots/arm_hand_combos/fr3_v2_2f_85` (its README points to the arm's and the gripper's licenses). The
cube mesh the prefabs scale is `assets/cube`'s (CC-BY-4.0, Meta). The lab, scene, task and prefab
files are original SuperDex data.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
