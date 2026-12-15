# SuperDex Lab task scenes

SuperDex scenes (`.superdex_scene`) that SuperDex Lab's tasks build their robots from. One scene
per arm family; its `right` slot offers every robot the tasks run on that arm, each entry with its
own bot, placement and start pose (`initialPose`, every DOF). A lab picks an entry with its slot's
`bot`.

- `fr3_tabletop`: FR3 v2 with the 2F-85, the Wuji hand, and bare (`fr3`, the flange as TCP, starting
  where the 2F-85's TCP starts). Its `left` slot offers the FR3 + left Wuji hand at the
  same base, posed as the mirror image of the right entry; a lab fills one of the two slots, never both.
- `fr3_tabletop_obstacles`: `fr3_tabletop`'s FR3 + 2F-85 entry alone (same bot, base and start pose), on the same
  table, with four static spheres to spawn for the obstacle reach labs (`tasks/policyik/policyik_fr3_2f85_obstacles_jqp*`):
  `prefabs/obstacle_sphere_r40mm`, `r60mm`, `r80mm` and `r100mm`, of radius 4, 6, 8 and 10 cm.
- `tianji_tabletop`: an upright Tianji M6 + unskinned Wuji Hand 2 (right), bent with its TCP above the table (its
  straight-up home pose is a singularity).
- `tianji_side_tabletop`: a Tianji M6 + unskinned Wuji Hand 2 (right) on the side mount of the Tianji PRO
  stand (`bots/torsos/tianji_pro_stand`, `bots/torsos/tianji_pro_shoulder`), beside the lab table: its base turned 90 deg about +x, at [0.0322, -0.0378, 0.411].
  The bot carries `task_origin`, a massless link at the pose an upright base would have, for the labs'
  task frame. `tabletop_side.mochi_scene` adds the stand and shoulder to the table as static collision meshes.

Every upright base is at the origin, Z up, X toward the table. `prefabs/tabletop.mochi_scene` holds the lab
table (`lab_table.mochi_prefab`, 0.7 x 0.7 x 0.5 m, friction 1): its top at z = 0, the base's height,
its near edge 0.15 m ahead of the base. Its actor is `scene/table/table`. `cube_50mm.mochi_prefab` is
the 5 cm cube the tasks spawn. Both scale the unit cube mesh in `assets/prefabs/simple_shapes/cube` (CC-BY-4.0, Meta); their
frame is the box's corner. The cube renders with the multi-colour cube
(`prefabs/cube_faces.glb`, a copy of `assets/tasks/wuji_reorient/scene/render/wuji_cube_faces.glb`,
one colour per face) moved onto the collider; render only. Each `obstacle_sphere_r*mm.superdex_prefab` is one static sphere collider centred on its
origin (its radius in the matching `.mochi.json`), on the table's contact layer, drawn with
`assets/prefabs/simple_shapes/sphere`'s render scaled to its radius. The bots' own terms are in their READMEs and
LICENSEs.
