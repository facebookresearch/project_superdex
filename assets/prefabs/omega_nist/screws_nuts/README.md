# NIST Task Board 1 Screws and Nuts

## Overview

This folder contains the socket head cap screws of the NIST Task Board 1 with their hex nuts as SuperDex Prefabs: M4x0.7 (16 mm), M8x1.25 (18 mm), M12x1.75 (20 mm) and M16x2 (25 mm).

This folder also contains render-only screw and spacer assets used in the task board.

## Creation and Processing

- Hand-built in SolidWorks from measurements of the real screws and nuts, specifically those of the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly).
- Exported from SolidWorks as .glb and .stp (STEP) and .superdex_prefab using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- The screws and nuts keep the modeled threads.
- Collision meshes tessellated from STEP files in SuperDex Studio (the processing recipes are within this folder).
- Masses of the prefabs are within 10% of the real parts measured on a scale.

## Physics Tuning

- Screw contact: no detection threshold and 5 µm smoothing, except -30 µm on the M16 screw.
- Nut contact: a penalty of 3e11 (1e12 on the M4, whose smaller threads need it to hold a similar load).
- Friction 0.4 on the nuts and 0.025 on the screws: the threads see their geometric mean, 0.1 (oiled steel), and stay self-locking, while hands still grip the nuts with 0.4.
- The torques to turn a nut follow the textbook thread torque F (p / 2 pi ± mu d2 / (2 cos 30°)) with mu 0.1. To start turning, at a 2 ms time step (tighten / loosen):

| | M4 | M8 | M12 | M16 |
| :---- | :---- | :---- | :---- | :---- |
| Free nut | < 0.01 mN m | < 0.02 mN m | 0.04 / 0.12 mN m | 0.3 / 0.4 mN m |
| 5 N axial load | 0.55 / 1.6 mN m | 1.2 / 3.1 mN m | 1.8 / 4.9 mN m | 3.6 / 6.8 mN m |
| 20 N axial load | 1.9 / 6.3 mN m | 4.5 / 12.5 mN m | 7.5 / 18.9 mN m | 13.2 / 26.1 mN m |
| Axial load before the threads skip | about 400 N | about 1.5 kN | over 3 kN | over 3 kN |

- **NB:** These have been tuned with time step of 2 ms. Larger timesteps may require further tuning.
- Masses of the prefabs are within 10% of the real parts measured on a scale.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
