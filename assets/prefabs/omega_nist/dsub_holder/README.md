#  NIST Task Board 1 DSUB Holder

## Overview

This folder contains the holder the DSUB receptacle (`../../dsub`) used in the NIST Task Board 1 as a SuperDex Prefab.

## Creation and Processing

- Hand-built in SolidWorks.
- Exported from SolidWorks as .glb and .stp (STEP) and .superdex_prefab using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- Collision mesh tessellated from the STEP file in SuperDex Studio (the processing recipe is within this folder).

## Physics Tuning

- Contact as the board's (`../README.md`): no detection threshold, 20 µm smoothing, a penalty of 3e11, friction 0.4 and one sample per triangle (`P1Q1`).
- Masses of the prefabs are within 10% of the real parts measured on a scale.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
