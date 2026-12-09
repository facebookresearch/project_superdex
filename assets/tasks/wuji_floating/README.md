# Floating Wuji hand: base controller

The base-joint controller for a Wuji hand that floats on six base joints over a table. The dexterous-hand tabletop labs use it: `grasp`, `regrasp`, `throw` and `object_reorientation`. It is ported from [mjlab_hand](https://github.com/ruoyiqiao/mjlab_hand) at commit 28427c4 (Apache-2.0). mjlab_hand's NOTICE reads "mjlab_hand, Copyright 2026 Ruoyi Qiao".

| File | What it is |
| :---- | :---- |
| `controllers/wuji_floating_base_jsc.superdex_controller` | The base joints' PD (`LAB_JOINT_PD`, 6 DOFs): the three slides, then the three hinges |
| `LICENSE`, `NOTICE` | The Wuji hand model's MIT licence (Wuji Technology, wuji-description), and the Apache-2.0 origin of the base joints' anchors, ranges and gains |

The floating Wuji Hand 2.2 bots that this controller drives are in `../wuji22/bots/`.

## The base joints

The base joints are, in order:
- `base_x`, `base_y`, `base_z`: prismatic, along world x, y and z.
- `base_roll`, `base_pitch`, `base_yaw`: revolute, about world x, y and z, in series, pivoting at the wrist origin.

Each bot's root link `link_00_mount` is fixed at the world origin, with the world's axes (Z-up). Labs set it as the slot's `baseLink` and `taskFrame`, so goal boxes, placements and every `*_from_base` feature are in world coordinates while the hand moves. At zero base joints the wrist sits at the profile's anchor, palm down, with the fingers along world +x: mjlab_hand's floating start.

| Base joints | Kp | Kd | Effort limit |
| :---- | :---- | :---- | :---- |
| slides | 300 N/m | 40 N s/m | 200 N |
| hinges | 60 N m/rad | 8 N m s/rad | 80 N m |

The anchors, ranges, gains, damping and armature come from mjlab_hand's `src/mjlab_hand/robot/wuji/xmls/right_floating.xml`, `src/mjlab_hand/robot/wuji/__init__.py` and `src/mjlab_hand/tasks_common/layouts.py`.

Nothing compensates gravity on the hand, as in mjlab_hand. The base PD holds the hand about 2 cm below its target.

## Using it in a scene and lab

**Scene:** the bot has two `LAB_JOINT_PD` controllers:
- `base`, with `initArgs` `{"joints": ["base_x", "base_y", "base_z", "base_roll", "base_pitch", "base_yaw"]}` and params `//wuji_floating/controllers/wuji_floating_base_jsc.superdex_controller`;
- `hand`, with the finger joints and params `//wuji_reorient/controllers/wuji_hand_jsc.superdex_controller`.

**Lab slot:**
- `"baseLink": "link_00_mount", "taskFrame": "link_00_mount"`;
- controllers `{"base": "actuator", "end_effector": "actuator:hand"}`;
- actuators `base` (type `position`, the gains above) and `end_effector`;
- `jointInputsAtReset` `measured` for delta actions.

The labs in `../grasp/` and `../regrasp/` are worked examples.
