# R3 Lab Dressing

## Overview

A furnished lab room as a SuperDex Prefab, for renders and replays: walls and floor, storage racks with cartons, a utility bench and a chair.

- `r3_lab_dressing.superdex_prefab`: the room by itself. Load it at the height of the existing floor.
- `r3_lab_dressing_example.superdex_prefab`: the room with the pickup-and-throw bench and bin from `../lab_fixtures/`, for visual review. It is not a calibrated task layout.
- `render_scenes.json`: places each release lab's replay in the room, together with the lab fixtures. Replay and video exporters read it. `render_staging.json` is its staging copy.

The room is visual only: it adds only fixed links with no collision shapes. No task, robot or rollout depends on it.

## Credits and Licenses

- `render/rack.glb` and `render/utility_bench.glb`: retextured exports of `simready-rack_f10` and `simready-furniture_workbench_standard_d01`, from NVIDIA SimReady via the [Sand3D SimReady dataset](https://huggingface.co/datasets/Sandflow/sand3d-simready/tree/ba1baf9d89ddf57433d7c47cb461f6d8883067a1), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: retextured, rescaled to meters, origins moved to floor level.
- `render/chair.glb` and `render/carton.glb`: exports of the NVIDIA SimReady assets `simready_chair_surgical_a01` and `simready-box_flat_brown_b09`. Cleared for public release by the project owner, 13 Dec 2026. Changes: rescaled to meters, origins moved to floor level. The cartons reuse one mesh at different render scales.
- `render/room.glb`: the room's walls and floor, authored for this project. The walls have a blue-gray tint and the floor a matte charcoal gray.
- The whole room is cleared for public release by the project owner, 13 Dec 2026.
