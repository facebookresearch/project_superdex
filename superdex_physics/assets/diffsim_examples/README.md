# DiffSim Examples Description

## Overview

This package contains assets of the DiffSim examples. `fr3_trajectory_hi.obj` is the target path of the `fr3_trajectory` example: the word "hi", as polylines on a vertical plane. It was drawn in Blender.

Each contact example loads the `.mochi_scene` with the same name. The ramps, boxes, gripper parts and stick use the same [unit cube](../cube/cube_mesh.mochi.json) scaled along each axis. `gravity_pivot` uses one disk mesh for both pads. The U-shaped yoke turns with the wrist to show the rotation of the pads. It does not take part in contact.

`grasp_refinement_gamepad.mochi.h5` is an original gamepad model with a baked distance field. `grasp_refinement` pairs it with the [Allegro hand](../allegro/README.md).

`hand_trajectory.mochi_scene` places the [articulated right hand](../hand_prefabs/articulated_hands/right_hand_articulated.mochi_prefab) at 0.8 scale to match the recording. `hand_trajectory_tracking.npz` contains 100 frames at 60 Hz of measured hand targets (`hand`, 33 joint coordinates per frame) and cube root poses (`cube`, position in meters followed by an xyzw quaternion). The cube root is at a corner of the scaled unit cube. The example computes the finger corrections from these inputs.

## License

These assets are the original work of Meta Platforms, Inc. and affiliates and are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). You must give appropriate credit to Meta Platforms, Inc. when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
