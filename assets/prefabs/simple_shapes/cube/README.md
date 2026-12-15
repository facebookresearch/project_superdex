# Cube Prefab and Cube Primitives

## Overview

This package contains a Meta-owned cube prefab and two unit-cube collision primitives for use in SuperDex simulations. The digital geometry is the original work of Meta Platforms, Inc. and affiliates. It was modeled in-house; no third-party digital source files were used.

## Contents

- `cube.mochi_prefab`, `cube.png`: a static 20 mm chrome cube and its preview image.
- `cad/cube.sldprt`, `cad/cube.step`: its SolidWorks source and STEP interchange model.
- `intermediates/cube.StudioProcessing.json`: the Studio processing pipeline for its collision model.
- `collision/cube.mochi.h5`: its SuperDex Physics collision model.
- `render/cube.glb`, `render/cube.obj`, `render/cube.mtl`, `render/cube_chrome.glb`: its render models; the prefab uses the chrome variant.
- `collision/cube_mesh.mochi.json`: a unit cube spanning 0 to 1 on each axis (4 x 4 x 4 nodes). Prefabs scale it into boxes, for example the lab table (`bots/lab_scenes/prefabs/lab_table.mochi_prefab`), the 5 cm lab cube (`bots/lab_scenes/prefabs/cube_50mm.mochi_prefab`) and the lift task's floor; their frame is the box's corner.
- `collision/cube_fine_mesh.mochi.h5`: the same unit cube with a finer mesh (8 x 8 x 8 nodes), used scaled by the regrasp, throw and reorientation task objects and tables and by the puzzle and speed cube tuning rigs.

The two primitives are SuperDex Physics' own cube meshes (as in `superdex_physics/assets/cube`).

## Modifications and Processing

- Manually authored the cube geometry in SolidWorks and exported a STEP interchange model.
- Generated GLB and OBJ render geometry from the source CAD, including the chrome material variant in `cube_chrome.glb`.
- Generated collision geometry for SuperDex Physics.
- Assembled the asset as `cube.mochi_prefab`.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
