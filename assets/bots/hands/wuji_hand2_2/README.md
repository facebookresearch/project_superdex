# Wuji Hand 2.2 Description

## Overview

This package contains a simplified robot description of the [Wuji Hand 2.2](https://github.com/wuji-technology/wuji-description/tree/4feaeb69bac8e06325b090abfbb3d784a5a9194a/hand2/hand2_2), based on URDF and STEP assets from the upstream [wuji-description](https://github.com/wuji-technology/wuji-description) repository.

## Modifications

One or more of the following modifications were made to adapt the original assets:

- Simplified and/or re-authored collision geometry for compatibility with SuperDex Physics.
- Adjusted kinematic parameters (relative joint/link transforms, axes, and limits) for SuperDex Physics conventions.
- Adjusted visual geometry and/or materials to improve rendering fidelity.
- Added or modified actuator descriptions.
- Added or modified sensor descriptions where applicable.

## Bots

- `wuji_hand2_2_<side>.superdex_bot`: the hand without its cover pads. The OpenXR retargeting configs (`wuji_hand2_2_<side>_retarget_openxr.superdex_ik`) drive it.
- `wuji_hand2_2_pads_<side>.superdex_bot`: the hand with its 21 rigid cover pads, attached by `AttachLink`, and their contact overrides.
- `wuji_hand2_2_soft_pads_<side>.superdex_bot`: the hand with every cover pad soft, added by `AttachNestedSoftActor`. Each palm cover that overlaps a finger's or the thumb's cover is merged with it into one pad constrained to both links. A pad's constrained nodes are its model's constrained nodes, written by Studio's Rebuild Models; a pad constrained to two links also carries skinning weights from it, and is placed in the hand's root frame. Each pad is about 350 tets, with E tuned to match a finer mesh's compression: 50 kPa for the palm and proximal pads (Shore 00-10 and 00-20) and 75 kPa for the middle-phalanx pads (Shore 00-50). Every pad has unposed inertia and no gravity, which are cheaper, and the default stress mode: unposed on one link, posed on two.
- `wuji_hand2_2_soft_glove_<side>.superdex_bot`: the hand with 10 soft pads under a glove of about 4k triangles (`collision/soft_glove_collision.mochi.h5`, remeshed from the 14k skin) that blends over them. Each pad is the glove's patch over it, thickened inward into the links that constrain it; the palm is one pad, on the wrist and the thumb's first two links. Each pad's constrained nodes are its model's constrained nodes, and a pad that several links constrain carries its skinning to them; `wuji_soft_glove` generates the pads and the glove. The pads have the soft pads' materials and energy settings. It runs about 0.7 times as fast as the soft pads, since each pad has 3 tets per glove triangle and layer, 3 layers deep: 8766 tets, 5490 of them in the palm.
- `wuji_hand2_2_glove_pads_<side>.superdex_bot`: those pads without the glove, for inspection.

`right/tuning/` holds grasp tuners for the right hand that compare the soft pads, the skin over rigid links and the glove (see its [README](./right/tuning/README.md)).

## Skinned Variants

This package also provides skinned descriptions, which cover the padded hand (`wuji_hand2_2_pads_<side>`) with a deformable skin:

- `wuji_hand2_2_skinned_<side>.superdex_bot`: 3k skin collision mesh (`collision/skin_3k_collision.mochi.h5`).
- `wuji_hand2_2_skinned_14k_<side>.superdex_bot`: 14k skin collision mesh (`collision/skin_14k_collision.mochi.h5`).
- `wuji_hand2_2_skinned_rigid_tips_<side>.superdex_bot`: 3k skin collision mesh with the fingertips cut away (`collision/skin_3k_cut_tips_collision.mochi.h5`), plus rigid fingertip links (`collision/<finger>_skin_14k_tip_collision.mochi.h5`).
- `wuji_hand2_2_render_skinned_<side>.superdex_bot`: render-only skin, with no skin collision mesh.

Each lives in its side's directory (`left/` or `right/`) and attaches the skin render mesh `render/skin_render.glb` from that directory.

In the variants with a skin collision mesh, the skin is the hand's contact surface against other actors and the palm's only one. The thumb and finger links keep their rigid colliders, 1-3 mm under the skin, so the fingers collide with each other as in the unskinned hand instead of passing through one another; contact between the skin and the hand's own links stays off.

Skinned render assets were derived from 3D scans of the Wuji Hand 2.2, retopologized and bound to the skeleton by a professional technical artist.

## Mass

Every link mass of `wuji_hand2_2_{left,right}.superdex_bot` and of the cover links in `wuji_hand2_2_pads_{left,right}.superdex_bot` is scaled by the same factor (x1.2192 from the CAD 0.711 kg) to a weighed hand of 0.867 kg (screws included), and each link's moment of inertia by the same factor (uniform density); centres of mass stay at the CAD values. The skinned variants build on the pads bot, so they carry the same masses.

## License

The upstream Wuji Hand 2 assets are provided under the [MIT License](https://github.com/wuji-technology/wuji-description/blob/main/LICENSE) (Copyright (c) 2025 Wuji Technology).

The skin assets used by the skinned variants were created by Meta Platforms, Inc. and affiliates and are released under the same MIT License.

**You are responsible for ensuring your use is compatible with all third-party licenses.**
