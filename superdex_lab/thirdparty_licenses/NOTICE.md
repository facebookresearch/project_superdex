# Third-party software

This wheel incorporates the components listed below. Their license texts are in the adjacent
directories.

| Component | License | Source |
| --- | --- | --- |
| AMD (bundled with OSQP) | BSD-3-Clause | https://github.com/DrTimothyAldenDavis/SuiteSparse |
| Apache Arrow C++ | Apache-2.0 and bundled third-party terms | https://github.com/apache/arrow |
| Boost | BSL-1.0 | https://www.boost.org/ |
| console_bridge | BSD-3-Clause | https://github.com/ros/console_bridge |
| Eigen | MPL-2.0 and bundled third-party terms | https://gitlab.com/libeigen/eigen |
| JSON for Modern C++ | MIT | https://github.com/nlohmann/json |
| LZ4 | BSD-2-Clause | https://github.com/lz4/lz4 |
| nanobind | BSD-3-Clause | https://github.com/wjakob/nanobind |
| OSQP | Apache-2.0 | https://github.com/osqp/osqp |
| picojson derivative (Steven Lovegrove modifications) | BSD-2-Clause | https://github.com/kazuho/picojson |
| Pinocchio | BSD-2-Clause | https://github.com/stack-of-tasks/pinocchio |
| QDLDL | Apache-2.0 | https://github.com/osqp/qdldl |
| robin-map | MIT | https://github.com/Tessil/robin-map |
| Ruckig | MIT | https://github.com/pantor/ruckig |
| TinyXML-2 | zlib | https://github.com/leethomason/tinyxml2 |
| urdfdom | BSD-3-Clause | https://github.com/ros/urdfdom |
| urdfdom_headers | BSD-3-Clause | https://github.com/ros/urdfdom_headers |
| xsimd | BSD-3-Clause | https://github.com/xtensor-stack/xsimd |

The native module links SuperDex Lab, superdex_control, the SuperDex recorder's episode reader with
Apache Arrow and LZ4's decoder, and a few of Mochi's core sources statically, so it carries their
third-party components. It carries no Mochi physics: it uses the physics and robotics shared
libraries that the superdex-physics and superdex-robotics distributions ship, under their own
notices. The Apache Arrow build bundles xsimd. The vendored picojson header identifies Kazuho Oku's
repository as its original upstream and retains a 2014 modification notice for Steven Lovegrove.

## Adapted source code

Some SuperDex Lab source files, most of which the native module compiles in, adapt code from, or
follow the design of, the projects below. Each such file names its source after its license header,
keeps the copyright notice where the source has one and says that Meta Platforms, Inc. and
affiliates modified it. The license texts, and the NOTICE files of wuji-mjlab and mjlab_hand, are in
the adjacent directories.

| Component | License | Source | Adapted in or follows |
| --- | --- | --- | --- |
| mjlab | Apache-2.0 | https://github.com/mujocolab/mjlab | `runtime/src/action_manager.cpp`, `runtime/src/dr/inertia.cpp`, `tasks/lift/src/`, `tasks/locomotion/` |
| unitree_rl_mjlab (commit 1425b15) | Apache-2.0 | https://github.com/unitreerobotics/unitree_rl_mjlab | `tasks/locomotion/` |
| Isaac Lab | BSD-3-Clause | https://github.com/isaac-sim/IsaacLab | `tasks/locomotion/src/locomotion_components.cpp` |
| wuji-mjlab (release v2026.9.27) | Apache-2.0 | https://github.com/wuji-technology/wuji-mjlab | `tasks/reorient/src/` |
| mjlab_hand (commit 28427c4) | Apache-2.0 | https://github.com/ruoyiqiao/mjlab_hand | `tasks/dexhand/src/`, `runtime/src/feature_terms.cpp` |
| IsaacGymEnvs (commit aeed298) | BSD-3-Clause | https://github.com/isaac-sim/IsaacGymEnvs | `tasks/dexhand/src/dexhand_dexpbt.cpp`, `tasks/dexhand/src/dexhand_throw.cpp` |
| PolicyIK (commit 22f3a5c) | Apache-2.0 | https://github.com/Tinaliu0123/PolicyIK | `tasks/pose/src/pose_components.cpp`, `tasks/pose/src/pose_terms.cpp`, `tasks/reach/src/reach_expert.cpp` |
| openarm_isaac_lab (commit bad82e23) | Apache-2.0 | https://github.com/enactic/openarm_isaac_lab | `tasks/pose/src/`, through PolicyIK |

Their copyright notices:

- mjlab: Copyright 2025, The mjlab Developers.
- unitree_rl_mjlab: its license file states "Copyright 2024 The Isaac Lab Project Developers".
  Much of its velocity task is mjlab's code.
- Isaac Lab: Copyright (c) 2022-2026, The Isaac Lab Project Developers. All rights reserved. The
  velocity command in `tasks/locomotion/` follows the design of Isaac Lab's, which mjlab and
  unitree_rl_mjlab carry.
- wuji-mjlab: Copyright 2026 Wuji Technology Co., Ltd. Its NOTICE is `wuji-mjlab/NOTICE`.
- mjlab_hand: Copyright 2026 Ruoyi Qiao. Its NOTICE is `mjlab_hand/NOTICE`.
- IsaacGymEnvs: Copyright (c) 2018-2023, NVIDIA Corporation. All rights reserved. mjlab_hand's
  DexPBT tracker and throw stages, which `tasks/dexhand/` ports, re-implement its DexPBT tasks
  without copying code.
- openarm_isaac_lab: Copyright 2025 Enactic, Inc., as its source files state; its license file
  leaves the copyright placeholder unfilled.
- PolicyIK (New York University): its license file leaves the copyright placeholder unfilled and its
  sources carry no copyright line, so there is none to reproduce.
