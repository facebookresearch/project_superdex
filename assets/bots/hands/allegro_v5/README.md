# Allegro Hand V5 Description

## Overview

This package contains a simplified robot description of the [Allegro Hand V5](https://www.allegrohand.com) developed by [Wonik Robotics](https://www.wonikrobotics.com), based on model assets provided by Wonik Robotics.

## Bots

Each side (`left/`, `right/`) has three bots:

- `allegro_v5_<side>.superdex_bot`: the hand without its fingertips.
- `allegro_v5_rigid_tips_<side>.superdex_bot`: the hand with its rigid fingertips, attached by `AttachLink`.
- `allegro_v5_soft_tips_<side>.superdex_bot`: the hand with soft silicone fingertips, each added by `AttachNestedSoftActor` and constrained to its distal link at the nodes where it meets the link. `collision/Tip_soft_collision.mochi.h5` is the tip's collision model tet-meshed with `render/Tip_render.glb` embedded as its visual mesh, and its constrained nodes are the constrained ones, written into it by Studio's Rebuild Models. The thumb's tip meets its link at slightly different nodes, so it has its own copy, `collision/Tip_thumb_soft_collision.mochi.h5`.

## Modifications

One or more of the following modifications were made to adapt the original assets:

- Simplified and/or re-authored collision geometry for compatibility with SuperDex Physics.
- Adjusted kinematic parameters (relative joint/link transforms, axes, and limits) for SuperDex Physics conventions.
- Adjusted dynamics parameters (mass, inertia, friction, damping) for realistic simulated behavior.
- Adjusted visual geometry and/or materials to improve rendering fidelity.
- Added or modified actuator descriptions.
- Added or modified sensor descriptions where applicable.

## License

The Allegro Hand assets are provided by Wonik Robotics under the **Wonik Robotics Asset License** (see the [LICENSE](./LICENSE) file). This is a custom license that permits use, copying, modification, merging, and distribution **solely for non-commercial research, educational, evaluation, and internal-development purposes**; commercial use requires Wonik Robotics' prior written permission.

These assets have been modified by Meta. As required by the license, the copyright and permission notice (LICENSE) and a notice of modification ([NOTICE](./NOTICE)) must be retained in all copies or substantial portions of the assets.

**You are responsible for ensuring your use is compatible with all third-party licenses.**
