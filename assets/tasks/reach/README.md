# Reach

A reimplementation of mjlab_manipulation's Reach MDP as SuperDex Lab data, with its terms in C++: bring the TCP to a goal
position above the table. One lab per robot; the labs differ only in the robot the scene's slot picks.

| File | What it is |
| :---- | :---- |
| `reach.superdex_task` | Physics at 500 Hz, 1 s episodes |
| `reach_fr3.superdex_lab` | Bare FR3 v2, its flange as the TCP, on `bots/lab_scenes/fr3_tabletop` |
| `reach_fr3_2f85.superdex_lab` | FR3 v2 + Robotiq 2F-85 |
| `reach_fr3_wuji.superdex_lab` | FR3 v2 + Wuji hand |
| `reach_fr3_wuji_left.superdex_lab` | FR3 v2 + left Wuji hand, in the scene's left slot |
| `reach_tianji_wuji.superdex_lab` | Tianji M6 + unskinned Wuji hand on an upright base (`bots/lab_scenes/tianji_tabletop`), the hand under its joint PD; the goal box in the arm base's frame |
| `reach_tianji_wuji_side_stationy.superdex_lab` | Tianji M6 + unskinned Wuji hand, side-mounted on the Tianji PRO stand (`bots/lab_scenes/tianji_side_tabletop`). The task frame is the bot's `task_origin` link, at the pose an upright base would have; the goal box's y max is 0.18 m (reachable space at the side mount) |
| `reach_fr3_wuji{,_left}_wuji22_skinned_rigidtips.superdex_lab`, `reach_tianji_wuji_side_stationy_wuji22_skinned_rigidtips.superdex_lab` | The FR3 (right, left) and side-mounted Tianji labs with the skinned Wuji Hand 2.2, its five fingertip pads rigid (`../wuji22/`) |
| `reach.ppo.superdex_learn` | Upstream's Reach PPO settings (RSL-RL's runner config, 1500 iterations) |

The robots' roles (arm joints, base link, TCP, collision links) and controllers come from
`../robots/lab_robots.superdex_robots`. The arm runs JSC_V3 in setpoint mode; each action moves the
arm's joint targets from the measured joints (0.05 rad per unit). Episodes are 50 decisions at 50 Hz,
one goal per episode in x 0.3-0.55, y +-0.25, z 0.1-0.35 m (arm base frame), two `tanh` reaching
rewards (std 0.2 and 0.05), and terminations on the time limit, an arm fault, a non-finite state or a
collision link pressing on the table above 10 N. `reach/success` is the TCP within 5 cm of the goal
at the end.

Contacts are undamped (zero normal contact damping on every actor of every lab here); MuJoCo's default contact is
critically damped.

## Train and evaluate

Run these from the repository root, with the `superdex-lab` and `superdex-learning` wheels installed and `superdex_eval` from the Lab
CMake build (`-DSUPERDEX_BUILD_LAB=ON`, see `superdex_lab/README.md`). `--threads` is the collector's and torch's threads: the
release's results used 88 on one host; fewer threads train the same lab but not bit for bit the same run. Pass `--iterations`: the run's
length is otherwise the learn file's `max_iterations`.

```bash
superdex-train ppo --lab assets/tasks/reach/reach_fr3_2f85.superdex_lab \
  --learn assets/tasks/reach/reach.ppo.superdex_learn --log_dir runs/reach_fr3_2f85 \
  --num_envs 1024 --threads 88 --stop quota --seed 1 --iterations 1500
superdex_eval --lab runs/reach_fr3_2f85/params/reach_fr3_2f85.superdex_lab --variant eval \
  --policy runs/reach_fr3_2f85/model_1499.superdex_policy --episodes 256 --seed 0 \
  --out runs/reach_fr3_2f85/eval.jsonl
```

Every robot's lab trains and evaluates the same way (replace `reach_fr3_2f85`). Success is `reach/episode_success`: 1 when
the TCP came within 5 cm of the goal at any decision (reduce Max); `reach/success` is the same test at the episode's last
decision (reduce Last). Read them per row (`metrics`) or as means in the summary line. The summary's `successRate` counts
only episodes that end with the outcome `success`; Reach's labs record no `success` outcome, so it reads 0 here. The bar:
`reach/episode_success` in at least 254 of 256 episodes.

## Provenance and license

The task reimplements mjlab_manipulation's Reach MDP (its goal range, rewards, terminations and PPO
settings) as SuperDex Lab data; no code or data is copied from it. The robots are
`@bots/arms/fr3_v2`, `@bots/arm_hand_combos/fr3_v2_2f_85` and `@bots/arm_hand_combos/fr3_v2_wuji2_beta1`
(see their READMEs and LICENSEs). The scene's table and cube scale `assets/prefabs/simple_shapes/cube`'s unit cube mesh
(CC-BY-4.0, Meta). The lab, task and learn files are original SuperDex data.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
