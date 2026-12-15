# In-hand rotation scene files

| File | What | Origin and license |
|---|---|---|
| `cylinder.superdex_prefab` | The Wuji task's cylinder: the collision and render models of Meta's simple-shapes cylinder (`assets/prefabs/simple_shapes/cylinder`) scaled to 8 cm x 8 cm, 50 g (mjlab_hand's ContactDB `cylinder_medium` size and mass) | Ours; uses that cylinder's geometry, (c) Meta Platforms, Inc. and affiliates, CC-BY-4.0 (see the LICENSE there) |
| `cylinder_sharpa.superdex_prefab` | The Sharpa task's cylinder: the same geometry at mjlab_hand's Sharpa scale 0.8 (6.4 cm x 6.4 cm) | Ours; uses the same geometry |
| `inhand_rotation.mochi_scene`, `inhand_rotation_sharpa.mochi_scene` | The scenes' physics: gravity, plus the Wuji link1-object contact filter (the Sharpa scene has none) | Ours |

No ContactDB geometry is used: the prefabs scale the Meta cylinder to ContactDB's `cylinder_medium` size rather
than copying its mesh. The task's code and MDP license (mjlab_hand, Apache-2.0) is in `../LICENSE` and `../NOTICE`.
