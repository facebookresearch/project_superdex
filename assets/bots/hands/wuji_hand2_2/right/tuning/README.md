# Wuji Hand 2.2 grasp tuners: soft pads vs skin and rigid tips, and the glove

Grasp scenarios for the right Wuji Hand 2.2, each written three times: for `wuji_hand2_2_soft_pads_right`, for `wuji_hand2_2_skinned_rigid_tips_right` (the 3k skin over rigid links with rigid fingertips), and for the gloved `wuji_hand2_2_soft_glove_right`. `make_tuners.py` writes every `<scenario>_<soft|skinned|glove>.superdex_tuner`; edit it, not the tuners.

| Scenario | What it does |
| :---- | :---- |
| `cylinder_power` | Power grasp of the 50 mm `@prefabs/cylinder`: the palm meets it, the fingers wrap around it and the thumb closes on it from the other side; lift 10 cm, hold. The performance benchmark. |
| `cylinder_shake` | The same grasp, then the wrist shakes +-3 cm at 4 Hz for 1.5 s. |
| `cube_power` | Palm-down power grasp of a 40 mm cube (`objects/cube`), lift, hold. |
| `rod_wrap` | Wraps an upright 12 mm rod (`objects/rod`, held until the fingers close), lifts and shakes it. |
| `palm_catch` | Drops the 30 mm `@prefabs/sphere` 30 cm onto the middle of the open palm-up hand, between the thenar and hypothenar pads. |

The hand floats without gravity: a `PosePath` load on `link_00_mount` drives the wrist and a `ControllerInput` load drives the `fingers` controller (`BASIC_JSC_PD` on the 20 finger joints). The palm-up hand of `palm_catch` holds still over no ground plane. Every tuner probes the object's pose, its pose in the wrist frame (slip), its contact force and penetration, the solver statistics and the step time; `palm_catch`, which has no ground plane, stops if the ball drops. The time step is 5 ms.

Both hands lift and hold the cylinder, which settles about 15 degrees off vertical in the wrap and slips under 1 cm; the shake slips it 2 cm more on the soft pads and 3 cm more on the skin. The dropped ball lands without bouncing on either hand and rolls about 5 cm to the base of the fingers. The gloved hand holds the cylinder and catches the ball the same way.

The soft and glove tuners cap the nonlinear solver at 2 iterations (`nonLinearSolver.maxIter`) for speed: the solver takes every iteration it is given, and the grasps behave the same with fewer. The soft pads use their mod's unposed inertia, which is cheaper than the default posed inertia.

From this folder:

```
superdex_asset_tuner run cylinder_power_soft.superdex_tuner
```

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets.
