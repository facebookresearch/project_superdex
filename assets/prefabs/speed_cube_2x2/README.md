# Speed Cube 2x2 Prefab

## Overview

A Meta-owned 51 mm 2x2 speed cube prefab for SuperDex simulations. The corners turn on spherical joints and detent springs snap each layer into place. The geometry is the original work of Meta Platforms, Inc. and affiliates, modeled in-house; no third-party digital source files were used.

## Modifications and Processing

- Modeled in SolidWorks 2025 (`cad/`, assembled in `speed_cube_2x2.SLDASM`) and exported as STEP files. Collision geometry was generated from them in Studio. Render models (GLB) come from the `_render` parts, with plastic materials, a faint grain, baked ambient occlusion and the dial markings added.
- Assembled as a single articulation, `speed_cube_2x2.superdex_prefab`.

## Physics Tuning

- Tuned with `superdex_asset_tuner`; the scenarios are in `tuning/`.
- The shells touch only hands and props, set with link-pair contact filters (Unreal's Blueprint import drops layer filters).

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
