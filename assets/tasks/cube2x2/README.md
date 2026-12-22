# Wuji 2x2 speed cube

A fixed, palm-up Wuji Hand 2 (right) scrambles and solves a 51 mm 2x2 speed cube
(`../../prefabs/speed_cube_2x2`): the cube chain environment, with a planner choosing one of six turns
(x, y or z by +-90 deg) or a reorientation at a time. The C++ kinds are in
`superdex_lab/tasks/reorient` (cube skill goal, solve plan and chain kinds).

| File | What it is |
| :---- | :---- |
| `wuji_speed_cube_chain_all_be100.superdex_lab` | The release lab: all six arms, planner v2, backward Euler at 100 Hz with elasto-plastic friction, over `../wuji_reorient/wuji_reorient.base.superdex_lab` |
| `wuji_speed_cube.superdex_scene` | The palm-up reorientation hand in its default grasp with the speed cube (cube spawn authored directly in the `.superdex_lab` `objects` block, 1.5 mm lower than the 54 mm reorientation cube's) |
| `wuji_speed_cube_chain_all_be100_wuji22_skinned_rigidtips.superdex_lab` | The release lab on the skinned Wuji Hand 2.2 with rigid tips: the same chain environment on the scene below, with the Wuji Hand 2.2's link groups and per-link DR, and the slot's `skinContactBones` |
| `wuji_speed_cube_chain_all_be100_wuji22_skinned_rigidtips_train.superdex_lab` | Its training lab (scramble depth curriculum, plan progress and layer settle terms) |
| `wuji_speed_cube_wuji22_skinned_rigidtips.superdex_scene` | The same scene with the skinned Wuji Hand 2.2, its five fingertip pads rigid (`../wuji22/bots/wuji_hand2_2_right_parity_skinned_rigid_tips.superdex_bot`) |
| `scene/` | The cube prefab centered for the task, and the physics scene |
| `wuji_speed_cube_reorient_be100_wuji22_skinned_rigidtips.superdex_lab` | The reorientation teacher's training lab on the skinned Wuji Hand 2.2 with rigid tips (orientation goals, success curriculum), with `wuji_cube2x2_reorient.ppo.superdex_learn` |
| `wuji_speed_cube_turn_{x,y,z}_{pos,neg}90_be100_wuji22_skinned_rigidtips.superdex_lab` | The six layer-turn teachers' training labs on the same hand (one turn each; detent-stiffness and wrong-move curricula from step 0), with `wuji_cube2x2_turn_detent.ppo.superdex_learn` |

On the skinned Wuji Hand 2.2 with rigid tips, the student is distilled from seven teachers, one per primitive: the reorientation and six layer-turn teachers above. Each teacher lab uses that release lab's scene, task, hand link groups, per-link domain randomization and physics (backward Euler at 100 Hz with elasto-plastic friction).
