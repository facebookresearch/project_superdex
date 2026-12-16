# NIST Task Board 1 Gears

## Overview

This folder contains the module 1 spur gears of the NIST Task Board 1 (20, 40 and 60 teeth, 20° pressure angle, 10 mm face width, Ø10 mm bore), their Ø10 mm shaft and the 60 x 120 x 5 mm gear plate as SuperDex Prefabs, and their SuperDex Asset Tuner file. `gear_assembly.superdex_prefab` places three shafts on the plate, 30 and 50 mm apart as in `gear_assembly_template`, with the gears seated and in mesh.

## Creation and Processing

- Hand-built in SolidWorks from measurements of the real gears, shaft and gear plate, specifically those of the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly).
- Exported from SolidWorks as .glb and .stp (STEP) and .superdex_prefab using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- Collision meshes tessellated from STEP files in SuperDex Studio (the processing recipes are within this folder): 0.7 mm triangles on the teeth (0.4 mm on the 20-tooth gear, `Adaptive` edge sampling on the 40- and 60-tooth gears), 0.5 mm in the bore, and SDFs of 0.15 x 0.15 x 0.5 mm voxels. The teeth match the CAD involute within about 10 µm.

## Physics Tuning

- **NB:** We've noticed a large variance of tolerance of the bores of the gears. For simplicity, we model the fit/tolerance as a slip fit rather than a precision fit. Meaning that the bore diameters allow for ease of insertion with minimal force.
- Friction is 0.2 on the gears, the shafts and the plate. The CAD bore clears the shaft by 15 µm radially; shaft and plate contact has no detection threshold and 5 µm of smoothing.
- Masses of the prefabs are within 10% of the real parts measured on a scale.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
