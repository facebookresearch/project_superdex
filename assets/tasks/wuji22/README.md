# Wuji Hand 2.2 robots for the SuperDex Lab labs

The Wuji Hand 2.2 versions of the labs' robots: the files here put the hand where the labs' beta1 robots
put the Wuji Hand 2 beta1. They load the hand's render and collision meshes from `bots/hands/wuji_hand2_2`
(its LICENSE and NOTICE are there).

These are the bots the released Wuji Hand 2.2 policies were trained with. They differ from the bots in
`bots/hands/wuji_hand2_2`; to reproduce a released lab, use the files here.

| File | What it is |
| :---- | :---- |
| `bots/wuji_hand2_2_{right,left}_registry.superdex_bot` | The 2.2 hand as the registry hand: the beta1 registry hand's mount, root and joint names (`wuji_hand2_2_registry_mount*`, `*_hand_root`) |
| `bots/wuji_hand2_2_{right,left}_registry_skinned_rigid_tips.superdex_bot` | The same hand with its skin, the five fingertips rigid (`*_hand_root_skinned_rigid_tips`) |
| `bots/wuji_hand2_2_right_parity*.superdex_bot`, `bots/wuji_hand2_2_parity_mount.superdex_bot` | The 2.2 hand on the parity mount (the fixed-hand tasks' mount), unskinned hand root and skinned with rigid tips |
| `bots/fr3_v2_wuji22_registry*_{right,left}.superdex_bot` | FR3 v2 with the 2.2 hand on the beta1 hand's mounts, unskinned and skinned with rigid tips |
| `bots/tianji_m6_wuji22_registry_right*.superdex_bot` | Tianji M6 with the 2.2 hand, upright, unskinned and skinned with rigid tips |
| `bots/tianji_wuji22_side_stationy_right_tabletop*.superdex_bot` | The same on the Tianji PRO stand's side mount at the station's y, with the `task_origin` link (`bots/lab_scenes/tianji_side_tabletop`) |
| `lab_scenes/*.superdex_scene` | The FR3 tabletop and the side-mounted Tianji tabletop with the skinned rigid-tips robots |
| `wuji22_robots.superdex_robots`, `wuji22_robots_rigidtips.superdex_robots`, `wuji22_tianji_robots_rigidtips.superdex_robots` | The robots registries the 2.2 labs name (`robots`) |
