# Lift: FR3 V2 + 2F-85

An FR3 V2 arm with a Robotiq 2F-85 gripper lifts a 5 cm cube from a table to a goal in the air:
mjlab_manipulation's Lift as a SuperDex Lab lab, with its terms in C++. The release lab is `lift_fr3_2f85_epfoff`.

| File | What it is |
| :---- | :---- |
| `lift_fr3_2f85.superdex_lab` | The parity lab, with Mochi's elasto-plastic friction; the release lab is `lift_fr3_2f85_epfoff` (next row). The arm is an `idc_jsc` actuator (JSC_V3's inverse-dynamics law) tracking mjlab's differential IK of the TCP's position; the action moves the TCP's position target (0.05 m per unit) and sets the gripper's closure. 1 s episodes of 50 decisions at 100 Hz backward Euler physics, rewards for reaching, lifting and bringing the cube to the goal, success within 5 cm of it. Variants `eval`, `eval500` (500 Hz physics, as upstream) and `play` |
| `lift_fr3_2f85_epfoff.superdex_lab` | `lift_fr3_2f85` with `"elastoPlasticFriction": false`: Mochi's non-elasto-plastic friction on every actor's contacts; every other setting is `lift_fr3_2f85`'s. It learns the lift on seeds where `lift_fr3_2f85` does not, and is the lab the release's lift results use. Parity status: lift_fr3_2f85 keeps Mochi elasto-plastic friction; upstream MuJoCo has no elasto-plastic model, so neither setting is upstream. |
| `lift.superdex_task` | Physics at 100 Hz, 1 s episodes; spawns the scene's `cube_50mm` |
| `lift.ppo.superdex_learn` | Upstream's Lift PPO settings (RSL-RL's runner config) |
| `scene/fr3_tabletop_floor.superdex_scene` | The FR3 + 2F-85 at its tabletop start pose (base at the origin, Z up, X toward the table) on `scene/lift_tabletop.mochi_scene` |
| `scene/lift_tabletop.mochi_scene` | The lab table, its top at z = 0 and its near edge 0.15 m ahead of the base, standing on a floor 0.5 m below its top, as upstream's table stands on mjlab's ground plane: a cube that leaves the table stays in reach of the observations |
| `scene/floor.mochi_prefab` | The floor, `assets/cube`'s unit cube mesh scaled; its frame is the box's corner |
| `@bots/lab_scenes/prefabs/lab_table.mochi_prefab`, `cube_50mm.mochi_prefab` | The 0.7 x 0.7 x 0.5 m table and the 5 cm, 0.1 kg cube, shared by the tasks' scenes: `assets/cube`'s unit cube mesh scaled, their frame the box's corner |

The robot (`fr3_v2_2f_85_right`) comes from `../robots/lab_robots.superdex_robots`.

## Train and evaluate

The release lab is `lift_fr3_2f85_epfoff`. Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed and `superdex_eval` from the Lab
CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`). `--threads` is the collector's and torch's threads: the
release's results used 88 on one host; fewer threads train the same lab but not bit for bit the same run. Pass `--iterations`: the run's
length is otherwise the learn file's `max_iterations`.

```bash
superdex-train ppo --lab assets/tasks/lift/lift_fr3_2f85_epfoff.superdex_lab \
  --learn assets/tasks/lift/lift.ppo.superdex_learn --log_dir runs/lift_epfoff \
  --num_envs 1024 --threads 88 --stop quota --seed 1 --iterations 3000
superdex_eval --lab runs/lift_epfoff/params/lift_fr3_2f85_epfoff.superdex_lab --variant eval \
  --policy runs/lift_epfoff/model_2999.superdex_policy --episodes 256 --seed 0 \
  --out runs/lift_epfoff/eval.jsonl
```

The release trains 3000 iterations (`lift.ppo.superdex_learn` says 1500, upstream's) and scores the last checkpoint.
Success is `lift/episode_success`: 1 when the cube came within 5 cm of the goal at any decision of the episode (reduce Max).
Read it per row (`metrics`) or as its mean in the summary line. The summary's `successRate` counts only episodes that end
with the outcome `success`; Lift's labs record no `success` outcome, so it reads 0 here. The bar: `lift/episode_success` in at
least 254 of 256 episodes.

`lift/at_goal` (`at_goal` reduced by `Last`) is the final-state version of the same test. For the release policy on
`lift_fr3_2f85_epfoff` the two agree closely: 256/256 and 254/256 over 256 episodes. Both are `at_goal` terms
(`superdex_lab/tasks/lift/src/lift_terms.h`).

## Contact and friction

The 2F-85's contact is Mochi's default on both labs: all nine of its collision links run penalty 1e9 with 5 mm
smoothing, a 1 mm threshold and friction 0.5. Contacts are undamped (zero normal contact damping on every actor), but
backward Euler at 100 Hz absorbs the impact: a cube dropped 3 cm rebounds with restitution about 0.04 (0.71 under
BDF2). MuJoCo's default contact is critically damped.

The labs draw the two finger tip links' friction at startup (`dr/robot/fingertip_friction`, U(0.3, 1.5)). This draw is
close to cosmetic: every 2F-85 link has a collision shape, and the undrawn ones (finger, knuckles, base) touch the cube
at friction 0.5, a contact friction of sqrt(0.5 x 1.0) = 0.71, and carry the grasp. Upstream's non-pad links don't
collide. In a probe with a scripted 2F-85 grasp lifting a 0.1 kg block of friction 1.0, the lift succeeded in every
episode with the tip links' friction anywhere from 1e-4 to 2.25, and fell to 31% only with all nine gripper links at
1e-4. A learned grasp could load the tips more than the scripted one.

## Physics solver

The labs step contact with backward Euler and at most 4 Newton iterations per physics step (`newtonMaxIter` 4, an
absolute residual tolerance of 1e-3 and a relative step tolerance of 1e-12), with two 100 Hz physics steps per 50 Hz
decision. Most steps stop at the cap before the tolerance: the 1e-3 tolerance is below the residual these contact scenes
reach, so the share of steps with a large residual (10 or more) and the largest residual are the counters to read. In 64
eval episodes of the release policy on `lift_fr3_2f85_epfoff`, doubling the cap barely changes results
(`lift/episode_success` 100% -> 98%; cube paths agree to about 2 mm). The result is specific to 100 Hz physics: the
same policy at 200 Hz reaches 89%.

The figures in this README (success counts, restitution, the probe and the solver results) were measured at release
time on the internal build of the same labs. Aggregates carry over to a build from this tree; per-episode rows are
build-specific.

## Provenance and license

The task, its terms and its constants follow mjlab_manipulation's Lift (`tasks/lift/env_cfgs.py`,
`rl_cfg.py`). The robot is `@bots/arm_hand_combos/fr3_v2_2f_85` (its README points to the arm's and the gripper's licenses). The
cube mesh the prefabs scale is `assets/cube`'s (CC-BY-4.0, Meta). The lab, scene, task and prefab
files are original SuperDex data.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
