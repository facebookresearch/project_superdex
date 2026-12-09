# Tianji Marvin M6-S-CCS-696-V4.0 Arms

## Overview

This package contains left and right SuperDex descriptions of the Tianji Marvin M6-S-CCS-696-V4.0 arm by Tianji Intelligent System Co., LTD., derived from CAD supplied by Tianji:

- Left: [`left/Marvin_M6_S_L_CCS_696_V40.superdex_bot`](left/Marvin_M6_S_L_CCS_696_V40.superdex_bot)
- Right: [`right/Marvin_M6_S_R_CCS_696_V40.superdex_bot`](right/Marvin_M6_S_R_CCS_696_V40.superdex_bot)

## Modifications

Kinematics, meshes, link masses and centres of mass are the vendor CAD/URDF. The following were adapted for SuperDex:

- Collision geometry re-authored from simplified CAD (`left/cad/`, `right/cad/`) for SuperDex Physics; the mesh-processing recipes are under each side's `intermediates/`.
- Visual materials authored for rendering.
- Mass properties and joint dynamics from system identification (SysID) of two physical arms (firmware 0004.07.01), mirror-averaged into one nominal arm that both sides carry: link masses at the CAD values, identified centres of mass, joint `inertia` (armature) and Coulomb and viscous `friction`. The arms are mirror builds of the same parts (Link1-4 and Link7 identical, Link5 turned 180 deg about z, Link6 about x), so each value is carried across that mirror.

## License

Tianji arm simulation assets derived from CAD supplied by Tianji Intelligent System Co., LTD. Adapted by Meta for Project SuperDex. Licensed under CC BY 4.0. See [LICENSE](./LICENSE) for the full license text.

This package includes a [NOTICE](./NOTICE) file carrying this attribution; retain it in redistributions.

**You are responsible for ensuring your use is compatible with all third-party licenses.**
