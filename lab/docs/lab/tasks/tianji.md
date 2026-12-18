---
title: "Example Tasks on the Tianji M6 Arm"
sidebar_label: Tianji M6 Arm
mdx:
  format: mdx
---

import useBaseUrl from '@docusaurus/useBaseUrl';
import {FigureRow, FigureVideo} from '@site/src/components/Figure';
import {useVideoSrc} from '@site/src/videoHost';

# Tasks on the Tianji M6 Arm

Two of the example tasks also run on a Tianji M6 arm with a Wuji Hand 2.2 (right, skin, rigid fingertips). The grasp, regrasp, throw, in-hand rotation and Baoding labs on the Tianji M6 are listed on [Environments](../environments.mdx). Each lab on this page builds on the [Reach](reach.md) or [Wuji In-Hand Reorientation](wuji_reorient.md) task; the
robot, its scene and the differences listed below are what change.

The arm comes in two placements. On the **side mount**, the arm hangs off the side of the Tianji
PRO stand, turned 90° from upright, and the stand and its shoulder are part of the scene. The
palm-down reorientation lab places the arm on its own, with no stand, its base axis horizontal (the
side-mount orientation).

Sources and licences: [Acknowledgements](../acknowledgements.md).

## Reach

| Lab file | Placement |
| :---- | :---- |
| `reach_tianji_wuji_side_stationy_wuji22_skinned_rigidtips_industrial.superdex_lab` | Side mount, beside the industrial lab table. Goals, the goal box and the observations are in the frame an upright base would have. The goal box is y −0.25 to 0.18 m, where the side mount can reach |

The hand holds its start pose under its own joint controller. The lab uses `reach.superdex_task`
and `reach.ppo.superdex_learn`. The files are in
[`assets/tasks/reach/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/reach).

<FigureVideo
  src={useVideoSrc(useBaseUrl('/img/gallery/'), 'L14')}
  poster={useBaseUrl('/img/gallery/L14.webp')}
  alt="Reach on the Tianji M6 + Wuji Hand 2.2, side-mounted on the Tianji PRO stand"
/>

*Clips from simulated episodes of trained policies on the release labs. Image credits are in [Acknowledgements](../acknowledgements.md#images).*

## Wuji In-Hand Reorientation

| Lab file | Placement | Setup |
| :---- | :---- | :---- |
| `wuji_arm_reorient_tianji_side_wuji22_skinned_rigidtips.superdex_lab` | Side mount | Palm up, Wuji Hand 2.2 with skin and rigid fingertips (see [On the Wuji Hand 2.2](wuji_reorient.md#on-the-wuji-hand-22)) |
| `wuji_arm_reorient_palm_down_wuji22_skinned_rigidtips.superdex_lab` | The arm alone, base fixed in free space in the side-mount orientation; no stand or table | Palm down: the cube is handed into the palm-down hand and gravity is phased in during training, as in the hand-only palm-down lab. This lab has no FR3 version. It adds three penalties on the commanded flange (−10 × its squared tilt from the start, −100 × its squared offset from the start, −0.2 × the squared flange actions), starts the cube 1.2 cm nearer the palm and opens the hand's reset grasp 1.5 times wider. Wuji Hand 2.2 with skin and rigid fingertips |

The policy also moves the arm's flange: 1 cm and 0.05 rad per unit of action each decision, kept
within a 10 cm box and a 0.6 rad tilt of its start. The arm's IK controller tracks it. There is no
random palm tilt, because the arm tilts the hand. Every lab builds on `wuji_reorient.base.superdex_lab`
and trains with `wuji_reorient.ppo.superdex_learn`. The side-mount lab uses
`wuji_arm_reorient_tianji.superdex_task`; the palm-down lab uses
`wuji_arm_reorient_palm_down.superdex_task`. The files are in
[`assets/tasks/wuji_reorient/`](https://github.com/facebookresearch/project_superdex/tree/main/assets/tasks/wuji_reorient).

<FigureRow cols={2}>
  <FigureVideo
    src={useVideoSrc(useBaseUrl('/img/gallery/'), 'L06')}
    poster={useBaseUrl('/img/gallery/L06.webp')}
    alt="Wuji in-hand reorientation on the Tianji M6, side mount"
  />
  <FigureVideo
    src={useVideoSrc(useBaseUrl('/img/gallery/'), 'L07')}
    poster={useBaseUrl('/img/gallery/L07.webp')}
    alt="Wuji in-hand reorientation on the Tianji M6, palm down, shown on its stand above a table"
  />
</FigureRow>

*Clips from simulated episodes of trained policies on the release labs. In the palm-down render the stand and the table are visual only; that lab simulates the arm, hand and cube alone. Image credits are in [Acknowledgements](../acknowledgements.md#images).*

## Known Limitations

- **One unit is not a limit.** In the reorientation labs, actions are not clipped, so one decision
  can move the flange further than 1 cm or 0.05 rad. The box and tilt limits on the commanded
  flange pose still hold.
- **An IK failure does not end an episode.** In the reorientation labs, the arm follows its flange
  command through a differential IK step. A failed IK step does not end the episode; an arm
  controller fault does.
- **`successRate` reads 0 in the side-mount labs.** Of this page's release labs, only
  `wuji_arm_reorient_palm_down_wuji22_skinned_rigidtips` names a `successMetric`
  (`reorient_command/goal_reach_count`). `reach_tianji_wuji_side_stationy_wuji22_skinned_rigidtips_industrial`
  and `wuji_arm_reorient_tianji_side_wuji22_skinned_rigidtips` name none, so their `successRate` is
  always 0.
- The limitations of Reach and Wuji in-hand reorientation also apply, among them undamped contacts.
