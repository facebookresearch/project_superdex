# Cylinder Prefabs

## Overview

This package contains two Meta-owned cylinder prefabs for use in SuperDex simulations, each named for its diameter and height in millimetres:

- `cylinder_30x250.mochi_prefab`: a chrome cylinder 30 mm across and 250 mm tall, its bottom at its origin. Task prefabs scale its collision and render models to other sizes (for example the 80 x 80 mm grasp and in-hand rotation cylinders in `assets/tasks`).
- `cylinder_50x130.superdex_prefab`: a painted cylinder sized to be grasped by a hand, 50 mm across and 130 mm tall, its bottom at its origin.

The digital geometry is the original work of Meta Platforms, Inc. and affiliates. No third-party digital source files were used.

## Contents

- `cylinder_30x250.mochi_prefab`, `cylinder_30x250.png`: the 30 x 250 mm cylinder and its preview image.
- `cad/cylinder_30x250.sldprt`, `cad/cylinder_30x250.step`: its SolidWorks source and STEP interchange model.
- `intermediates/cylinder_30x250.StudioProcessing.json`: the Studio processing pipeline for its collision model.
- `collision/cylinder_30x250.mochi.h5`: its SuperDex Physics collision model.
- `render/cylinder_30x250.glb`, `render/cylinder_30x250.obj`, `render/cylinder_30x250.mtl`, `render/cylinder_30x250_chrome.glb`: its render models; the prefab uses the chrome variant.
- `cylinder_50x130.superdex_prefab`: the 50 x 130 mm cylinder, one rigid actor.
- `intermediates/cylinder_50x130.StudioProcessing.json`: the Studio processing pipeline that generates its collision and render models.
- `collision/cylinder_50x130.mochi.h5`: its SuperDex Physics collision model (SDF).
- `render/cylinder_50x130.glb`: its render model.

## Modifications and Processing

### 30 x 250 mm cylinder

- Manually authored the cylinder geometry in SolidWorks and exported a STEP interchange model.
- Generated GLB and OBJ render geometry from the source CAD, including the chrome material variant in `cylinder_30x250_chrome.glb`.
- Generated collision geometry for SuperDex Physics.
- Assembled the asset as `cylinder_30x250.mochi_prefab`.

### 50 x 130 mm cylinder

- Generated both models with `superdex_studio --process intermediates/cylinder_50x130.StudioProcessing.json`, from a Studio cylinder primitive (32 sides), remeshed isotropically to 4 mm triangles, keeping its rims.
- The render model is that surface with a blue, matte paint (roughness 0.5).
- The collision model's SDF has 0.75 mm voxels.

## Physics Tuning

- The 30 x 250 mm cylinder weighs 0.05 kg, with friction coefficient 0.1.
- The 50 x 130 mm cylinder weighs 0.13 kg (500 kg/m^3, a light wood or a hollow can). Its friction coefficient is 0.8, and its contact penalty coefficient 1e11 Pa/m, like the other SuperDex prefabs. Its contact force builds over 1 mm rather than Mochi's default 5 mm, as for the kitchen's jar, so fingers stop at its surface rather than sinking into it.

## Third-Party Material

None.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
