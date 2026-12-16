# Waterproof Connector Pair

## Overview

This folder contains a pair of MCON-E10-SP and MCON-E10-SS connectors as SuperDex Prefabs and their SuperDex Asset Tuner files.

## Creation and Processing

- Hand-built from measurements of real MCON-E10 conenctors, specifically those used for the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly).
- Exported from SolidWorks as .glb and .stp (STEP) and .superdex_prefab using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- Collision meshes tesselated from STEP files in SuperDex Studio (the processing recipes are within this folder)

## Physics Tuning

- The insertion and removal forces and torques were approximated by measuring with a force/torque sensor during interaction with the connector.
- The prefab has been tuned to require approximately 22 Newtons of force to initially seat and approximately 6.5 N to unseat (about 5.5 N once it moves) for a static MCON-E10-SP connector and mobile MCON-E10-SS connector.
- `waterproof_connector_toss_tuner.superdex_tuner` frees the MCON-E10-SP connector, then shakes the mated pair and throws it onto the ground. The pair stays connected.
- Total mass of the prefabs are within 10% of the actual parts they were modeled from.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
