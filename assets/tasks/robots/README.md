# SuperDex Lab robots

`lab_robots.superdex_robots` is the robots registry that the example labs in `assets/tasks/` name as
their `robots`: each robot's arm and end effector, the roles of its links and joints (base, tool,
collision links, TCP, fingers, grasp surfaces, link groups), its actuators, and the controller specs
its parts can run. A lab's slot picks a robot by name (`slots.<slot>.robot`), or the registry
infers it from the slot's bot, and its parts' controllers by type (`slots.<slot>.controllers`, e.g.
`{"arm": "jsc_v3"}`).

| Robot | Bot | Parts |
| :---- | :---- | :---- |
| `fr3_v2_right` | `@bots/arms/fr3_v2` | FR3 v2 arm, its flange bare |
| `fr3_v2_2f_85_right` | `@bots/arm_hand_combos/fr3_v2_2f_85` | FR3 v2 arm, Robotiq 2F-85 gripper |
| `fr3_v2_wuji_right`, `fr3_v2_wuji_left` | `@bots/arm_hand_combos/fr3_v2_wuji2_beta1` | FR3 v2 arm, skinned Wuji Hand 2 |
| `tianji_m6_wuji_side_right` | `@bots/arm_hand_combos/tianji_m6_wuji2_beta1` (unskinned), `@bots/lab_scenes/tianji_side_tabletop` | Tianji M6 arm (arm `tianji_m6_ik_jsc`: the Tianji M6 with its IK-JSC), Wuji Hand 2 |
| `wuji_hand2_beta1_right` | `@bots/hands/wuji_hand2_beta1` | Wuji Hand 2 on a fixed mount |
| `wuji_hand2_beta1_skinned_right` | `@bots/hands/wuji_hand2_beta1` (skinned) | Skinned Wuji Hand 2 on a fixed mount |

Paths in the file are relative to its `assetsRoot`, the `assets/` directory. The controller specs
sit beside their bots: `@bots/arms/fr3_v2/control/{jsc,ik_jsc}.json` (the FR3's JSC_V3 and IK-JSC),
`@bots/arms/tianji_m6/control/ik_jsc.json` (the Tianji M6's IK-JSC, which its JSC_V3 also runs on), `@bots/grippers/2f_85/control/width.json` and `@bots/hands/wuji_hand2_beta1/control/`. The format
is described in SuperDex Lab's lab file reference (the `robots` key).
