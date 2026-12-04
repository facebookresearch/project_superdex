# Cylinder Prefab

## Overview

This package contains a Meta-owned painted cylinder for use in SuperDex simulations, sized to be grasped by a hand: 50 mm across and 130 mm tall. The digital geometry is the original work of Meta Platforms, Inc. and affiliates, generated from a primitive; no third-party digital source files were used.

## Contents

- `intermediates/cylinder.StudioProcessing.json`: the Studio processing pipeline that generates the collision and render models.
- `collision/`: the SuperDex Physics collision model (SDF).
- `render/`: the render model (GLB).
- `cylinder.superdex_prefab`: the prefab, one rigid actor with its bottom at its origin.

## Modifications and Processing

- Generated both models with `superdex_studio --process intermediates/cylinder.StudioProcessing.json`, from a Studio cylinder primitive (32 sides), remeshed isotropically to 4 mm triangles, keeping its rims.
- The render model is that surface with a blue, matte paint (roughness 0.5).
- The collision model's SDF has 0.75 mm voxels.

## Physics Tuning

- The cylinder weighs 0.13 kg (500 kg/m^3, a light wood or a hollow can).
- Its friction coefficient is 0.8, and its contact penalty coefficient 1e11 Pa/m, like the other SuperDex prefabs. Its contact force builds over 1 mm rather than Mochi's default 5 mm, as for the kitchen's jar, so fingers stop at its surface rather than sinking into it.

## Third-Party Material

None.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
