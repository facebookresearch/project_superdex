# Ground Plane

## Overview

`ground_plane.mochi.json` is an implicit plane through the origin with normal +Z: the ground that SuperDex scenes use as the shape of a static `Plane` collider (for example the G1 walking scenes, the regrasp and throw scenes and the YAM lift-cube scene). Each scene sets the collider's contact parameters itself.

`ground_plane.mochi_prefab` is the plane as a prefab, like the other simple shapes: one static `Plane` collider named `Plane` on the `Environment` layer, with the default contact parameters. It has no render model; viewers draw the ground themselves.

The definition is the original work of Meta Platforms, Inc. and affiliates.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
