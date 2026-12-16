# BNC Connector Pair

## Overview

This folder contains a pair of male and female BNC as SuperDex Prefabs and their SuperDex Asset Tuner files.

## Creation and Processing

- Hand-built from measurements of a real BNC conenctor, specifically those used for the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly).
- Exported from SolidWorks as .glb and .stp (STEP) and .superdex_prefab using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- Collision meshes tesselated from STEP files in SuperDex Studio (the processing recipes are within this folder)

## Physics Tuning

- The insertion and removal forces and torques were approximated by measuring with a force/torque sensor during interaction with the connector.
- The prefab has been tuned to require approximately 9 Newtons of force to engage, 79 mN-m of torque to lock, 107 mN-m to unlock and 7 N to pull out once unlocked. In the locked position, the connector holds at least 50 N of force pulling up.
- Total mass of the prefabs are within 10% of the actual parts they were modeled from.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
