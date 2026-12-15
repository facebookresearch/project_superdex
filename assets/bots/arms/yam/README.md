# YAM Arm Description

## Overview

This package contains a simplified robot description of the YAM arm developed by I2RT Robotics,
with its parallel-jaw gripper and wrist camera mount. It is derived from the `i2rt_yam` model
(`asset_zoo/robots/i2rt_yam/xmls/yam.xml` and its meshes) of
[mjlab](https://github.com/mujocolab/mjlab) 1.6.0.

| File | What it is |
| :---- | :---- |
| `yam_v0.superdex_bot` | The arm (joint1..joint6), the gripper's two finger slides and the camera, grasp and TCP frames |
| `render/` | Render models of the links. Their `black` and `white` base colours are mjlab yam.xml's rgba (64/255 and 230/255, display colours) linearized for glTF (0.0513 and 0.7913) |
| `collision/` | Collision geometry (Mochi models) |
| `intermediates/` | SuperDex Studio's processing settings for the collision geometry |

`assets/tasks/yam_lift_cube` runs this arm as mjlab's `Mjlab-Lift-Cube-Yam` does.

## Modifications

One or more of the following modifications were made to adapt the original assets:

- Simplified and/or re-authored collision geometry for compatibility with SuperDex Physics.
- Adjusted kinematic parameters (relative joint/link transforms, axes, and limits) for SuperDex Physics conventions.
- Adjusted visual geometry and/or materials to improve rendering fidelity.

## License

The original assets are provided by the mjlab developers under the
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) license. The derived assets in this
directory are distributed under the same [Apache-2.0](./LICENSE).

**You are responsible for ensuring your use is compatible with all third-party licenses.**
