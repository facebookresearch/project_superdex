# Omega NIST Task Boards

## Overview

![screenshot](images/omega_nist_taskboard1.jpg)
![screenshot_collision](images/omega_nist_taskboard1_collision.jpg)

This folder contains the Omega NIST Task Boards, a build of the [NIST Task Board #1](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly), and all of its parts as SuperDex Prefabs, with their SuperDex Asset Tuner files.

- `omega_nist_taskboard1.superdex_prefab`: the plain board, one articulated actor, `omega_nist_taskboard1`
- `omega_nist_taskboard1_fixtures_static.superdex_prefab` and `omega_nist_taskboard1_fixtures_articulated.superdex_prefab`: the board with everything that is mounted on it: the M4, M8, M12 and M16 screws from below, the gear plate and shafts, the BNC, Ethernet, USB-A and waterproof receptacles, and the DSUB receptacle on its holder. The static board keeps every fixture a separate static actor; the articulated board is one actor, the board with every fixture on hard joints.
- `omega_nist_taskboard1_task_static.superdex_prefab` and `omega_nist_taskboard1_task_articulated.superdex_prefab`: a fixtures prefab plus the 20 parts that go into the board, each on its outline on the kit tray to the board's right.

The `tuning/` folder holds the SuperDex Asset Tuner files:

- `omega_nist_taskboard1_task_solve` and `omega_nist_taskboard1_task_solve_articulated`: put all 20 parts into the static and the articulated board, one at a time, each the way its own tuner does.

| Folder | Contents |
| :---- | :---- |
| `boards` | The acrylic plate on top, with the peg holes, the plate under it, with the board's four feet, and the kit tray (render only). |
| `pegs` | Eight 50 mm steel pegs: round 4, 8, 12 and 16 mm, rectangular 8x7, 12x8 and 16x10 mm, square 4x4 mm. |
| `gears` | Module 1 spur gears with 20, 40 and 60 teeth, their shafts and the gear plate. |
| `screws_nuts` | M4, M8, M12 and M16 screws with their nuts, and the board's render-only hardware. |
| `dsub_holder` | The holder the DSUB receptacle stands on. |

The connectors are the shared prefabs in `../bnc`, `../usb_a`, `../ethernet`, `../dsub` and `../waterproof_connector`.

## Recommendations for Usage

- If performance is of concern, pick apart the prefab and create your own variant with only the required assets for the specific task.
- The static variant of the board may be misleading since static objects are essentially immobile and absorb large forces. Pay special attention to the amount of force you or your robot is exerting.
- The articulated variant of the board is significantly less performant that the static variant when fully populated, but provides realistic board movement under high forces.

## Creation and Processing

- Hand-built in SolidWorks from measurements of the real board and its parts.
- Exported from SolidWorks as .glb and .stp (STEP) and .superdex_prefab using [SuperDex CAD Exporter for SolidWorks](https://projectsuperdex.com/studio/docs/latest/cad_exporter/).
- Collision meshes tessellated from STEP files in SuperDex Studio (the processing recipes are within each part's folder).
- Assembled from the parts in the neighboring folders and the shared connector prefabs.
- **NB:** `omega_nist_taskboard1_fixtures_articulated` and the task prefabs carry their own copies of the fixtures, so a change to a fixture's prefab has to be made there too.

## Physics Tuning

- Each folder's README has its part's tuning.
- Fit: each peg's free play in its hole is within 30 µm per side of the CAD clearance (0.21-0.25 mm, 0.11 mm for the 8 mm round hole).
- Masses: the render-only hardware's masses are folded into the `top_plate` link, so the board's mass, center of mass and inertia include them.
- No two links of the articulated board collide with each other (one `contactFilter` entry: the actor with itself).
- On the articulated task board, contact is one-way as on the static board (`contactFilter`: the board's samples don't collide with the parts, except the USB detents and the waterproof latch tabs), and the connector pairs' penalties are pinned to the plugs' (`contactPairParamsOverrides`): the connectors were tuned against static receptacles.

## Additional Screenshots

![screenshot_closeup](images/omega_nist_taskboard1_closeup.jpg)
![screenshot_closeup_collision](images/omega_nist_taskboard1_closeup_collision.jpg)
![screenshot_kit_tray_closeup](images/omega_nist_taskboard1_kit_tray_closeup.jpg)
![screenshot_kit_tray_closeup_collision](images/omega_nist_taskboard1_kit_tray_closeup_collision.jpg)

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
