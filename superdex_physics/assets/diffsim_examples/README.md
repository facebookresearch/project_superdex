# DiffSim Examples Description

## Overview

This package contains assets of the DiffSim examples. `fr3_trajectory_hi.obj` is the target path of the `fr3_trajectory` example: the word "hi", as polylines on a vertical plane. It was drawn in Blender.

Each contact example loads the `.mochi_scene` with the same name. The ramps, boxes, gripper parts and stick use the same [unit cube](../cube/cube_mesh.mochi.json) scaled along each axis. `gravity_pivot` uses one disk mesh for both pads. The U-shaped yoke turns with the wrist to show the rotation of the pads. It does not take part in contact.

`grasp_refinement_gamepad.mochi.h5` is an original gamepad model with a baked distance field. `grasp_refinement` pairs it with the [Allegro hand](../allegro/README.md).

## License

These assets are the original work of Meta Platforms, Inc. and affiliates and are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). You must give appropriate credit to Meta Platforms, Inc. when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
