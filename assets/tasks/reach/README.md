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
| `reach.ppo.superdex_learn` | Upstream's Reach PPO settings (RSL-RL's runner config, 1500 iterations) |

The robots' roles (arm joints, base link, TCP, collision links) and controllers come from
`../robots/lab_robots.superdex_robots`. The arm runs JSC_V3 in setpoint mode; each action moves the
arm's joint targets from the measured joints (0.05 rad per unit). Episodes are 50 decisions at 50 Hz,
one goal per episode in x 0.3-0.55, y +-0.25, z 0.1-0.35 m (arm base frame), two `tanh` reaching
rewards (std 0.2 and 0.05), and terminations on the time limit, an arm fault, a non-finite state or a
collision link pressing on the table above 10 N. `reach/success` is the TCP within 5 cm of the goal
at the end.

Contacts are undamped (zero normal contact damping on every actor of the four labs); MuJoCo's default contact is
critically damped.

## Provenance and license

The task reimplements mjlab_manipulation's Reach MDP (its goal range, rewards, terminations and PPO
settings) as SuperDex Lab data; no code or data is copied from it. The robots are
`@bots/arms/fr3_v2`, `@bots/arm_hand_combos/fr3_v2_2f_85` and `@bots/arm_hand_combos/fr3_v2_wuji2_beta1`
(see their READMEs and LICENSEs). The scene's table and cube scale `assets/cube`'s unit cube mesh
(CC-BY-4.0, Meta). The lab, task and learn files are original SuperDex data.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
