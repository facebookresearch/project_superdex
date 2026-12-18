# R3 Lab Dressing

## Overview

A furnished lab room as a SuperDex Prefab for renders and replays: four inward-facing walls, a floor, storage racks with cartons, totes and a toolbox, a utility bench with hand tools, a chair, and a wall-mounted enclosure with conduit.

- `r3_lab_dressing.superdex_prefab`: the room by itself. Load it at the height of the existing floor.
- `r3_lab_dressing_example.superdex_prefab`: the room with the pickup-and-throw bench and bin from `../lab_fixtures/`, for visual review. It is not a calibrated task layout.
- `render_scenes.json`: places each release lab's replay in the room, together with the lab fixtures. Replay and video exporters read it. `render_staging.json` is its staging copy.

The room is visual only: it adds only fixed links with no collision shapes. No task, robot or rollout depends on it.

## Credits and Licenses

- `render/rack.glb` and `render/utility_bench.glb`: retextured exports of `simready-rack_f10` and `simready-furniture_workbench_standard_d01`, from NVIDIA SimReady via the [Sand3D SimReady dataset](https://huggingface.co/datasets/Sandflow/sand3d-simready/tree/ba1baf9d89ddf57433d7c47cb461f6d8883067a1), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: retextured, rescaled to meters, origins moved to floor level.
- `render/chair.glb` and `render/carton.glb`: exports of the NVIDIA SimReady assets `simready_chair_surgical_a01` and `simready-box_flat_brown_b09`. Cleared for public release by the project owner, 13 Dec 2026. Changes: rescaled to meters, origins moved to floor level. The cartons reuse one mesh at different render scales.
- `render/room.glb`: project-authored V2 walls and floor with updated base-color, normal, and metallic/roughness maps. The four inward-facing, single-sided walls let the camera see into the room when orbiting from outside.
- `render/wall_conduit.glb`: original procedural wall conduit.
- The following decorative models are from [Poly Haven](https://polyhaven.com/) under [CC0](https://polyhaven.com/license):
  - `render/metal_toolbox.glb`, `render/plastic_container.glb`, and `render/utility_box_01.glb`: [Metal Toolbox](https://polyhaven.com/a/metal_toolbox), [Plastic Container](https://polyhaven.com/a/plastic_container), and [Utility Box 01](https://polyhaven.com/a/utility_box_01). Changes: adjusted finishes and posed the toolbox closed.
  - `render/bench_combination_wrench.glb`, `render/bench_measuring_tape_01.glb`, `render/bench_pliers.glb`, and `render/bench_screwdriver.glb`: [Combination Wrench](https://polyhaven.com/a/combination_wrench), [Measuring Tape 01](https://polyhaven.com/a/measuring_tape_01), [Pliers](https://polyhaven.com/a/pliers), and [Screwdriver](https://polyhaven.com/a/screwdriver). Changes: subdued finishes and laid the pliers and screwdriver flat on the rear utility bench.
- The initial room was cleared for public release by the project owner on 13 Dec 2026. The updated room assembly and embedded textures in this revision were cleared for open-source release on 17 Dec 2026.
