# NIST Task Board 1 Plates

## Overview

This folder contains the acrylic top plate of the NIST Task Board 1, with the peg holes (`taskboard1_top_plate.superdex_prefab`), the base plate under it, with the board's four feet (`taskboard1_base_plate.superdex_prefab`), and the kit tray (`taskboard1_kit_tray.superdex_prefab`, render only: a print of the parts' layout), as SuperDex Prefabs. `../omega_nist_taskboard1.superdex_prefab` builds the board from them, with the base plate 22.86 mm under the top plate.

## Creation and Processing

- Hand-built in SolidWorks from measurements of the real task board, specifically those of the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly).
- Exported from SolidWorks as .glb and .stp (STEP) and .superdex_prefab using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- The top plate's collision is cut into a main plate and eight inserts, one per peg hole: the hole and 3 mm of plate around it, in a frame centered on the hole (`cad/taskboard1_top_plate_main_collision.stp` and `cad/taskboard1_top_plate_hole_<peg>_collision.stp`, cut from `cad/taskboard1_top_plate_collision.stp`, with the hole walls colored for the processing recipes).
- The base plate's collision mesh is tessellated from the STEP file in SuperDex Studio (the processing recipes are within this folder), with an SDF of 2 x 2 x 0.5 mm voxels: its 3.37 mm plate needs voxels below half its thickness.

## Physics Tuning

- Contact parameters are set on the board's links (`../README.md`).
- The top plate's mass is within 2% of the total mass of the actual task board.
- The base plate's mass matches the weighed base plate (1 g scale), 439 g, with the moments of inertia scaled by the same factor (uniform density).

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
