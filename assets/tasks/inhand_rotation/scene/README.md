# In-hand rotation scene files

| File | What | Origin and license |
|---|---|---|
| `cylinder.mochi.h5` | The cylinder's collision mesh | Copy of Meta's simple-shapes cylinder (`arvr/projects/superdex/assets/prefabs/simple_shapes/cylinder`), (c) Meta Platforms, Inc. and affiliates, CC-BY-4.0 (`LICENSE` here); unmodified |
| `cylinder.glb` | The cylinder's render model | Same origin and license as `cylinder.mochi.h5`; unmodified |
| `cylinder.superdex_prefab` | The Wuji task's cylinder: the two files above scaled to 8 cm x 8 cm, 50 g (mjlab_hand's ContactDB `cylinder_medium` size and mass) | Ours; uses the CC-BY-4.0 geometry above |
| `cylinder_sharpa.superdex_prefab` | The Sharpa task's cylinder: the same geometry at mjlab_hand's Sharpa scale 0.8 (6.4 cm x 6.4 cm) | Ours; uses the CC-BY-4.0 geometry above |
| `inhand_rotation.mochi_scene`, `inhand_rotation_sharpa.mochi_scene` | The scenes' physics: gravity, plus the Wuji link1-object contact filter (the Sharpa scene has none) | Ours |
| `LICENSE` | The CC-BY-4.0 text for the two geometry files | |

No ContactDB geometry is used: the prefabs scale the Meta cylinder to ContactDB's `cylinder_medium` size rather
than copying its mesh. The task's code and MDP license (mjlab_hand, Apache-2.0) is in `../LICENSE` and `../NOTICE`.
