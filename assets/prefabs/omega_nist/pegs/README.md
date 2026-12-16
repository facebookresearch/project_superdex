# NIST Task Board 1 Pegs

## Overview

This folder contains the eight pegs of the NIST Task Board 1 as SuperDex Prefabs: round 4, 8, 12 and 16 mm (0.5 mm chamfers at both ends), rectangular 8x7, 12x8 and 16x10 mm and square 4x4 mm (rounded edges), all 50 mm long.

## Creation and Processing

- Hand-built in SolidWorks from measurements of the real pegs, specifically those of the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly).
- Exported from SolidWorks as .glb and .stp (STEP) and .superdex_prefab using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- Collision meshes tessellated from STEP files in SuperDex Studio (the processing recipes are within this folder)

## Physics Tuning

- The contact parameters were tuned so that each peg's free play in its hole matches the CAD clearance (0.21-0.25 mm, 0.11 mm for the 8 mm round peg) within 30 µm per side: no detection threshold, 20 µm smoothing, a penalty of 3e11, friction 0.4 (steel on acrylic) and one sample per triangle (`P1Q1`).
- Masses of the prefabs are within 10% of the real parts measured on a scale.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
