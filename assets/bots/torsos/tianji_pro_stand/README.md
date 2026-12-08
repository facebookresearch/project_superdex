# Tianji PRO Stand

## Overview

This package contains a SuperDex description of the Tianji PRO stand by Tianji Intelligent System Co., LTD., derived from CAD supplied by Tianji:

- [`Tianji_PRO_Stand.superdex_bot`](Tianji_PRO_Stand.superdex_bot)

The stand is one fixed link, `stand_base_center`, with a `shoulder_mount` frame at its top. [`../tianji_pro_shoulder`](../tianji_pro_shoulder) attaches there; [`../tianji_pro_stand_shoulder`](../tianji_pro_stand_shoulder) is the two assembled.

## Modifications

The meshes are the vendor CAD. The following were adapted for SuperDex:

- Collision geometry re-authored from simplified CAD (`cad/`) for SuperDex Physics; the mesh-processing recipe is under `intermediates/`.
- Visual materials authored for rendering.

## License

Tianji stand simulation assets derived from CAD supplied by Tianji Intelligent System Co., LTD. Adapted by Meta for Project SuperDex. Licensed under CC BY 4.0. See [LICENSE](./LICENSE) for the full license text.

This package includes a [NOTICE](./NOTICE) file carrying this attribution; retain it in redistributions.

**You are responsible for ensuring your use is compatible with all third-party licenses.**
