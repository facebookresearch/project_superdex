---
title: "Example Tasks on the Tianji M6 Arm"
sidebar_label: Tianji M6 Arm
---

# Tasks on the Tianji M6 Arm

Two of the example tasks also run on a Tianji M6 arm with a Wuji Hand 2 (Beta 1, right hand, without
skin); two side-mount labs use a Wuji Hand 2.2 instead. Each builds on the [Reach](reach.md) or [Wuji In-Hand Reorientation](wuji_reorient.md) task; the
robot, its scene and the differences listed below are what change.

The arm comes in two placements. On the **side mount**, the arm hangs off the side of the Tianji
PRO stand, turned 90° from upright, and the stand and its shoulder are part of the scene. The other
labs place the arm on its own, with no stand: upright at the table for Reach, and with its base
axis horizontal (the side-mount orientation) for reorientation.

Sources and licences: [Acknowledgements](../acknowledgements.md).

## Reach

| Lab file | Placement |
| :---- | :---- |
| `reach_tianji_wuji_side_stationy.superdex_lab` | Side mount, beside the lab table. Goals, the goal box and the observations are given in the frame an upright base would have; the arm's own controller works in its rotated base frame. The goal box is narrower to one side than the FR3 lab's: y from −0.25 to 0.18 m, where the side mount can reach |
| `reach_tianji_wuji.superdex_lab` | Upright, the arm's base at the table-top height, the table's near edge 0.15 m ahead. Same goal box as the FR3 lab |
| `reach_tianji_wuji_side_stationy_wuji22_skinned_rigidtips.superdex_lab` | As the side-mount lab above, with a Wuji Hand 2.2 (right), skin, rigid fingertips |

The hand holds its start pose under its own joint controller. All three labs use `reach.superdex_task`
and `reach.ppo.superdex_learn`. The files are in
[`assets/tasks/reach/`](https://github.com/facebookresearch/project_superdex/tree/v1.2.0-rc3/assets/tasks/reach).

![Reach on the Tianji M6 + Wuji hand, side-mounted on the Tianji PRO stand](./media/reach_tianji_wuji_side_stationy_wide.jpg)

*Illustrative render: the room, its props and the bench are staging for this image only. The lab has no room or bench, and its own table is hidden here. In this environment the arm is mounted on the stand and shoulder, as drawn. Image credits are in [Acknowledgements](../acknowledgements.md#images).*

## Wuji In-Hand Reorientation

| Lab file | Placement | Setup |
| :---- | :---- | :---- |
| `wuji_arm_reorient_tianji_side.superdex_lab` | Side mount | Palm up |
| `wuji_arm_reorient_tianji_side_wuji22_skinned_rigidtips.superdex_lab` | Side mount | Palm up, Wuji Hand 2.2 with skin and rigid fingertips (see [On the Wuji Hand 2.2](wuji_reorient.md#on-the-wuji-hand-22)) |
| `wuji_arm_reorient_tianji.superdex_lab` | The arm alone, base fixed in free space in the side-mount orientation; no stand or table | Palm up |
| `wuji_arm_reorient_palm_down.superdex_lab` | As above | Palm down: the cube is handed into the palm-down hand and gravity is phased in during training, as in the hand-only palm-down lab. This lab has no FR3 version. It adds three penalties on the commanded flange (−10 × its squared tilt from the start, −100 × its squared offset from the start, −0.2 × the squared flange actions), starts the cube 1.2 cm nearer the palm and opens the hand's reset grasp 1.5 times wider |

The policy also moves the arm's flange: 1 cm and 0.05 rad per unit of action each decision, kept
within a 10 cm box and a 0.6 rad tilt of its start. The arm's IK controller tracks it. There is no
random palm tilt, because the arm tilts the hand. Every lab builds on `wuji_reorient.base.superdex_lab`
and trains with `wuji_reorient.ppo.superdex_learn`. The three palm-up labs use
`wuji_arm_reorient_tianji.superdex_task`; the palm-down lab uses
`wuji_arm_reorient_palm_down.superdex_task`. The files are in
[`assets/tasks/wuji_reorient/`](https://github.com/facebookresearch/project_superdex/tree/v1.2.0-rc3/assets/tasks/wuji_reorient).

![Wuji in-hand reorientation on the Tianji M6 (lab wuji_arm_reorient_tianji)](./media/wuji_arm_reorient_tianji_wide.jpg)

*Illustrative render: the room, its props, the bench and the stand are staging for this image only. The lab has no room, bench, table or stand: in training the arm's base is fixed in free space, in this side-mount orientation. Image credits are in [Acknowledgements](../acknowledgements.md#images).*

## Known Limitations

- **One unit is not a limit.** In the reorientation labs, actions are not clipped, so one decision
  can move the flange further than 1 cm or 0.05 rad. The box and tilt limits on the commanded
  flange pose still hold.
- **An IK failure does not end an episode.** In the reorientation labs, the arm follows its flange
  command through a differential IK step. A failed IK step does not end the episode; an arm
  controller fault does.
- **`successRate` reads 0 in the four side-mount labs.** Three labs on this page name a
  `successMetric`: `reach_tianji_wuji` (`reach/episode_success`), and `wuji_arm_reorient_tianji`
  and `wuji_arm_reorient_palm_down` (`reorient_command/goal_reach_count`, so an episode counts when
  it reaches at least one goal). In these three, `superdex_eval`'s summary `successRate` is the
  share of episodes that count. The four side-mount labs (`reach_tianji_wuji_side_stationy`,
  `wuji_arm_reorient_tianji_side` and their Wuji Hand 2.2 versions) name none, so their
  `successRate` is always 0.
- The limitations of Reach and Wuji in-hand reorientation also apply, among them undamped contacts.
