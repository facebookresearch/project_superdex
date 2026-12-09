# DexPBT tabletop scene

The single-hand tabletop shared by the Regrasp, Object-Reorientation and Throw ports (their `.superdex_scene` files load
`regrasp.mochi_scene` from here), after mjlab_hand's `tasks_common/layouts.py` `TABLE`. Licence: CC-BY-4.0, Meta's own work
(`LICENSE`).

| File | What |
|---|---|
| `regrasp.mochi_scene` | Z-up, gravity -9.81 m/s²; a ground plane at z = 0 and a static 0.6 x 0.6 x 0.04 m table centred at (0, 0, 0.40), top at z = 0.42; Wuji finger link1 (layer `WujiLink1`) kept from touching the object (layer `Object`), as in the Wuji Hand 2 beta1 scenes |
| `cube_50mm.superdex_prefab` | The object: a 5 cm cube, density 400 kg/m³ (50 g, DexPBT's), on a `Box` collider |
| `cube_fine_mesh.mochi.h5` | Geometry: Mochi's unit cube mesh, scaled for the table and the cube; byte-identical to `../../wuji_reorient/scene/cube_fine_mesh.mochi.h5` |
| `ground_plane.mochi.json` | Geometry: the ground plane, normal +z through the origin |

The table and the cube use the Wuji Hand 2 beta1 hand's contact settings (Coulomb friction 0.7, penalty stiffness 4e9, 1 mm
smoothing), not tuned for these tasks. Labs may override friction per contact pair (see `../README.md`).
