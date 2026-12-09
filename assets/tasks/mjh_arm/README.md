# Tianji M6 shoulder pieces for the dexterous-hand labs

The Tianji M6 arm with the Wuji Hand 2.2 with rigid fingertips, as the Tianji throw, regrasp and grasp labs (`tasks/throw`, `tasks/regrasp`, `tasks/grasp`, the `*_w22rt` labs) mount it at the station's shoulder.

| File | What it is |
| :---- | :---- |
| `bots/tianji_m6_wuji22_parity_dexpbt_shoulder_right_skinned_rigid_tips.superdex_bot` | The right Tianji M6 at the shoulder mount with the skinned Wuji Hand 2.2 with rigid fingertips (`tasks/wuji22/bots/`) and the `task_origin` link |
| `bots/task_origin.superdex_bot` | One massless link with no collider: the labs' task frame |
| `collision/dexpbt_shoulder_table.collision_geometry.json` | The table's collision geometry for the arm's IK action filter (the labs' `diff_ik` `collision_geometry`) |

`bots/task_origin.superdex_bot` and `collision/dexpbt_shoulder_table.collision_geometry.json` are byte-identical copies of generated files; don't edit them by hand.

## Provenance and license

The files here are written by Meta for Project SuperDex. They add no geometry of their own: the arm and the hand are the packages they name, under those packages' terms (`bots/arms/tianji_m6`, CC BY 4.0, and `bots/hands/wuji_hand2_2`, MIT: see each one's README, LICENSE and NOTICE). `NOTICE` repeats their attributions.
