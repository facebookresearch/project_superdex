# Test site posters

Each poster is a 960x600 screenshot of a scene in the SuperDex browser runtime, which a page shows
until the scene starts. `../capture_posters.mjs` recaptures them from the site's bundle, at each
scene's `posterTime` in `../scenes.json` (0.5 s by default) and with its camera.

They show assets under `assets` and carry those assets' licenses:

| Poster | Scene (under `assets/`) | Asset folder and license |
|---|---|---|
| `house_of_cards_stand.webp` | `prefabs/house_of_cards/tuning/stand.superdex_tuner` | `prefabs/house_of_cards`: CC BY 4.0, with the Apache 2.0 notice in its `NOTICE` |
| `house_of_cards_pull.webp` | `prefabs/house_of_cards/tuning/pull.superdex_tuner` | `prefabs/house_of_cards`: CC BY 4.0, with the Apache 2.0 notice in its `NOTICE` |
| `puzzle_cube_solve.webp` | `prefabs/puzzle_cube/tuning/solve.superdex_tuner` | `prefabs/puzzle_cube`: CC BY 4.0 |
| `paper_cups_rest_pyramid.webp` | `prefabs/paper_cups/tuning/rest_pyramid.superdex_tuner` | `prefabs/paper_cups`: CC BY 4.0 |
| `midi_feel.webp` | `prefabs/midi/tuning/feel.superdex_tuner` | `prefabs/midi`: CC BY 4.0 |
| `shape_box_insert_lid.webp` | `prefabs/shape_box/tuning/insert_lid.superdex_tuner` | `prefabs/shape_box`: CC BY 4.0 |
| `kitchen_sponge_lift.webp` | `prefabs/kitchen/sponge/tuning/lift.superdex_tuner` | `prefabs/kitchen/sponge`: CC BY 4.0 |
| `kitchen_sponge_pinch.webp` | `prefabs/kitchen/sponge/tuning/pinch.superdex_tuner` | `prefabs/kitchen/sponge`: CC BY 4.0 |
| `kitchen_rest.webp` | `prefabs/kitchen/tuning/rest.superdex_tuner` | `prefabs/kitchen`: CC BY 4.0 |
| `box_and_blocks_pick_place_red.webp` | `tasks/box_and_blocks/pick_place_red.superdex_tuner` | `prefabs/workbench` and `prefabs/box_and_blocks`: CC BY 4.0; `bots/arms/fr3_v2`: Apache 2.0, with its `NOTICE`; `bots/grippers/2f_85`: BSD 2-Clause |
