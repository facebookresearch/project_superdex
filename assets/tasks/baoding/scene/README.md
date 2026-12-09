# Baoding scene files

| File | What | Origin and license |
|---|---|---|
| `ball_icosphere_4subdiv.mochi.json` | The ball's mesh: a level-4 subdivided unit icosphere | Meta's sphere primitive (`arvr/libraries/mochi/assets/sphere/icosphere_4subdiv.1.mochi.json`), (c) Meta Platforms, Inc. and affiliates, CC-BY-4.0 (`LICENSE` here); the same coordinates and connectivity, only the JSON formatting differs |
| `ball.superdex_prefab` | A 40 mm, 40 g ball: the icosphere above scaled to 2 cm radius with an analytic sphere collider, density 1204 kg/m³ on the icosphere's volume, friction 1.0, contact stiffness 4e9, 1 mm smoothing | Ours; uses the CC-BY-4.0 geometry above |
| `baoding.mochi_scene` | The scene's physics: gravity, plus the Wuji link1-ball contact filter | Ours |
| `LICENSE` | The CC-BY-4.0 text for the icosphere | |

The task's code and MDP license (mjlab_hand, Apache-2.0) is in `../LICENSE` and `../NOTICE`.
