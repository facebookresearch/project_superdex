# Tianji side-mount tabletop

The scene `reach_tianji_wuji_side_stationy` runs on (`assets/tasks/reach`): a Tianji M6 + unskinned Wuji Hand 2 (right) on the right side mount of the Tianji PRO stand, beside the lab table.

| File | What it is |
| :---- | :---- |
| `tianji_tabletop_side.superdex_scene` | The scene: the bot at Base_R [0.0322, -0.0378, 0.411], quat [0.707106781, 0, 0, 0.707106781] (base z = world -y), starting at an IK solution for the upright start TCP |
| `tabletop_side.mochi_scene` | The lab table (`../prefabs/lab_table.mochi_prefab`) plus the PRO stand and shoulder as static collision meshes, drawn with their render models |
| `tianji_wuji_side_right_tabletop.superdex_bot` | `arm_hand_combos/tianji_m6_wuji2_beta1`'s unskinned right bot with `task_origin` attached to Base_R |
| `task_origin.superdex_bot` | One massless link with no collider, placed where an upright base would be: the labs' task frame, so goals, boxes and `*_from_base` features keep their upright values |

## Provenance and license

The two bot files and the scenes are written by Meta for Project SuperDex. They add no geometry: the arm, hand and stand are the packages they name, under those packages' terms (`bots/arms/tianji_m6`, `bots/hands/wuji_hand2_beta1`, `bots/torsos/tianji_pro_stand`, `bots/torsos/tianji_pro_shoulder`: see each one's README and LICENSE).
