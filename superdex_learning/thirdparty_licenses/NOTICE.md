# Third-party software

Some superdex_learning source files adapt code from the projects below. Each such file names its
source after its license header, keeps the copyright notice and says that Meta Platforms, Inc. and
affiliates modified it. The license texts are in the adjacent directories.

| Component | License | Source | Adapted in |
| --- | --- | --- | --- |
| RSL-RL (rsl-rl-lib 5.4.2) | BSD-3-Clause | https://github.com/leggedrobotics/rsl_rl | `superdex/learning/common/distributed.py`, `superdex/learning/ppo/kl_penalty.py`, `superdex/learning/dagger/dagger_ppo.py` |
| PFRL | MIT | https://github.com/pfnet/pfrl | `superdex/learning/common/distributed.py`, through RSL-RL |

Their copyright notices:

- RSL-RL: its source files state "Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION",
  and its license file "Copyright (c) 2026, ETH Zurich" and "Copyright (c) 2026, NVIDIA
  CORPORATION & AFFILIATES". All rights reserved.
- PFRL: Copyright (c) 2020 Preferred Networks, Inc. RSL-RL's `rsl_rl/modules/normalization.py`,
  which the normalizer update in `distributed.py` follows, takes that update from PFRL's
  `EmpiricalNormalization` and states the same copyright.

superdex_learning also depends on the rsl-rl-lib package, which ships its own license.
