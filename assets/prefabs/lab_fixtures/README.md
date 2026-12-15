# Lab Fixtures

## Overview

This folder contains two static lab fixtures as SuperDex Prefabs, with their SuperDex Asset Tuner files:

- `lab_workbench/`: a straight workbench. Its top is 0.900 m above the floor and measures 1.3486 m x 0.700 m.
- `lab_trash_can/`: a lined trash can, used as a throw target. It has a 206.5 mm clear rim, a 140 mm interior floor diameter and a 10 mm interior floor height.

Each fixture is one static rigid actor. It has an SDF collider (`collision/*.mochi.h5`, baked from `collision/src/*_collision.glb`, using the recipe in `intermediates/`) and a render model (`render/*.glb`).

`lab_trash_can/render/lab_trash_can_on_stand.glb` is the can's render model with a render-only steel stand under it: a 40 mm post 0.80 m long, a top plate and a foot. It is for labs that place the can above the floor with nothing under it (`tasks/throw/scene/bucket_trash_can_stand.superdex_prefab`). The stand has no collision, and the prefab's collider and contact values are the can's.

`lab_workbench/render/lab_workbench_h0425.glb` and `lab_workbench_h0789.glb` are render-only copies of the workbench model, 0.425 m and 0.789 m tall. They keep the same top, with the legs and rails scaled down under it. The R3 room staging (`prefabs/r3_lab_dressing/render_staging.json`) uses them to draw a lab table whose top is lower than 0.9 m above its floor standing on that floor. They are not used for collision.

## Credits and Licenses

- **Lined trash can:** [Trash Can](https://sketchfab.com/3d-models/trash-can-0ad3407cd8104ba58f71885c0e58ca9a) by [Yury Misiyuk](https://sketchfab.com/Tim0), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the visual was retextured, resized and recentered. The collision mesh was fitted separately to the render's cross-sections and baked to an SDF.
- **Straight workbench:** cleared for public release by the project owner, 13 Dec 2026. The collision mesh and SDF were built separately. The short-leg render copies are derived from its render model.

## Physics Tuning

The `tuning/` folders hold isolated contact probes for the SuperDex Asset Tuner: cube drops into the bin, and support of the bench top.
