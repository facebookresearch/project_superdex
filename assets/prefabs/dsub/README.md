# D-subminiature (DSUB) DB25 Prefabs

## Overview

This folder contains a pair of male and female DB25 connectors as SuperDex Prefabs and their SuperDex Asset Tuner files.

## Creation and Processing

- Hand-built from measurements of a real DB25 connector, specifically those used for the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly).
- Exported from SolidWorks as .glb and .stp (STEP) using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- Collision meshes tesselated from STEP files in SuperDex Studio (the processing recipes are within this folder)

## Physics Tuning

- The insertion and removal forces were approximated by measuring with a force guage to 18 Newtons. The prefab has been tuned to reach a maximum of 18 Newtons of force during both insertion and removal from a static female port with default solver settings.
- Total mass of the prefabs are within 10% of the actual parts they were modeled from.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
