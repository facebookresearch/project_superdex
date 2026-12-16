# Dexmate DexS Gripper Description

## Overview

This package contains a simplified robot description of the DexS gripper developed by [Dexmate](https://www.dexmate.com). It is derived from [the dexmate-urdf repository](https://github.com/dexmate-ai/dexmate-urdf/tree/ffcc62500fea1e2e7600411b4ec9f3b420bb780a/robots/hands/dexs_gripper) (v0.9.0).

## Modifications

The following modifications were made to adapt the original assets:

- Re-authored collision geometry from the visual meshes for compatibility with SuperDex Physics.
- Wrapped the visual meshes in a Z-up to Y-up root node; their geometry and materials are unchanged.
- Made the two finger joints independent: the URDF's mimic of `gripper_j2` on `gripper_j1` is not carried over.
- Set the default pose to open jaws.

## License

The original DexS gripper assets are provided by Dexmate under the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). The derived assets in this directory are distributed under the same [Apache-2.0](./LICENSE).

**You are responsible for ensuring your use is compatible with all third-party licenses.**
