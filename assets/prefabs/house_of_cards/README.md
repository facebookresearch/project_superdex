# House of Cards Prefab

## Overview

This package contains a house of 26 playing cards for SuperDex simulations: four levels of A-frames (4, 3, 2 and 1; the two jokers leaning together are the top one), each two cards leaning on each other, with flat cards across the lower three. The layout, card size and mass come from MuJoCo's house of cards (see Third-Party Material); the cards are relaxed into contact with SuperDex Physics, so the house starts at rest.

It stands still, with no card moving more than 0.07 mm in 5 s: SuperDex Physics' elasto-plastic friction holds a load below the friction limit without slipping.

## Contents

- `card.superdex_prefab`: one card, a 2 g rigid box with its collision mesh and render model.
- `house_of_cards.superdex_prefab`: the house, 26 instances of the card at their poses, named after the cards (`ace_of_spades/card`, ...).
- `collision/card.mochi.h5`: the card's SuperDex Physics mesh, a 94 x 64 x 0.7 mm box of 8 x 6 x 1 cells of 6 tets each.
- `render/card.glb`: the card's render model: an ace face, a red back and white edges, with the SuperDex hand on both sides.
- `tuning/`: `superdex_asset_tuner` scenarios.

## Modifications and Processing

- MuJoCo's poses are its soft-contact equilibrium, where cards overlap by about 0.1 mm. They were relaxed into contact with SuperDex Physics on a ground plane: 0.6 s in 2 ms steps from rest, with the cards' velocities zeroed after each step, so that they push apart without picking up speed. The top of the house sags about 7 mm.
- Drew the card's two textures, embedded in the render model: a classic red lattice back with the SuperDex logo in a white oval, and an ace face with the logo as its pip. Every card shows the same ace.
- Loaded into a fresh scene with the default solver settings, as Studio and the tuner do, the house stands for 5 s at 2, 4, 8 and 16.7 ms steps, no card moving more than 0.07 mm, in at most 4 Newton iterations a step.

## Physics Tuning

Run the scenarios with `superdex_asset_tuner run tuning/<name>.superdex_tuner`, or open them in Studio. They step at 8 ms on a ground plane with the cards' contact settings.

- `stand`: 5 s with no loads. No card moves.
- `pull`: pulls the middle flat card on the first level, the 10 of hearts (`10_of_hearts/card`), 15 cm straight out of the house over a second. The cards it holds up fall.

Settings, in the card's prefab: cards (`card.superdex_prefab`) are 2 g rigid boxes (`ColliderType::Box`) with friction 0.7, a 0.1 mm contact threshold and 0.05 mm contact smoothing: the default smoothing and threshold, 5 mm and 1 mm, are larger than a card is thick. Contact samples are quadrature points of the surface triangles; coarser meshes than 8 x 6 shake the apexes. The house uses the default solver settings.

## Third-Party Material

The house's layout (the cards' poses before relaxation), the card size and the card mass come from MuJoCo's `model/cards` (MuJoCo 3.13.0, https://github.com/google-deepmind/mujoco), distributed under the Apache License 2.0: see [`NOTICE`](./NOTICE) for attribution and changes, and [`LICENSE-Apache-2.0`](./LICENSE-Apache-2.0) for the license.

## License

The Meta-authored digital assets in this directory are distributed under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](./LICENSE). This license applies only to the Meta-authored digital assets in this directory. It does not grant rights in the SuperDex logo printed on the cards. You must give appropriate credit to Meta Platforms, Inc. and affiliates when you use or redistribute these assets. The third-party material above remains under the Apache License 2.0.

**You are responsible for ensuring your use is compatible with all applicable licenses.**
