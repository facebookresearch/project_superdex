# Ethernet Pair Prefabs

## Overview

This folder contains a pair of male and female ethernet ports as SuperDex Prefabs and their SuperDex Asset Tuner files.

## Creation and Processing

- Hand-built from measurements of a real ethernet male/female pair, specifically those used for the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly).
- Exported from SolidWorks as .glb and .stp (STEP) using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- Collision meshes tesselated from STEP files in SuperDex Studio (the processing recipes are within this folder)

## Physics Tuning

- The stiffness of the latch of the male connector was tuned from a real-world measurement that a force of approximately 3 Newtons is required to depress fully.
- The contact parameters of male and female connectors was tuned from approximate measurements that a force of 7 Newtons is required to push in the connector fully and a retention force of 50 Newtons must be held.
- Total mass of the prefabs are within 10% of the actual parts they were modeled from.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
