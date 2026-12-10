# Sharpa Wave bot for the in-hand rotation lab

`sharpa_wave_01_right_fixed.superdex_bot` is the Sharpa Wave right hand, fixed at its root, that `../inhand_rotation_sharpa.superdex_scene` loads; `../controllers/sharpa_wave_01_right_jsc.superdex_controller` holds its joint PD. Its collision links sample contact on a quarter of their boundary faces; each link's `penaltyCoefficient` is 4e9 times its active over total boundary area, which keeps the 4e9 stiffness the lab was tuned with. Recompute it when a collision mesh or the density changes.

## Provenance and license

Written by Meta for Project SuperDex. It adds no geometry: the hand's links, meshes and joint frames come from `bots/hands/sharpa_wave_01` (Sharpa Wave (wave_01), Copyright 2025 Sharpa Group, Apache-2.0: see its README, LICENSE and NOTICE).
