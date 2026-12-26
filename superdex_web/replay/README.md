# Replay bundles

A replay bundle (`superdex.replay.bundle/0`) holds recorded episodes as a playlist that a viewer
plays back without physics: each body's world pose per sample, what it is drawn with, the stage and
the camera shots. Its files are named by content hash, so bundles can share them.

| File | Holds |
|---|---|
| `manifest.json` | The bodies, episodes, stage and shots: `Bundle` in `bundle.h` as JSON, with defaults left out |
| `times.f64` | Per sample, its time in its episode [s] |
| `poses.f32` | Per sample, per moving body: x y z qx qy qz qw in the world |
| `assets/<XXH3-64>.glb` | Render models and skins |
| `assets/<XXH3-64>.f32` | Collision meshes: x y z, three vertices per triangle, in the body's frame |
| `assets/<XXH3-64>.skin` | Skinned collision meshes (`SkinnedMesh` in `bundle.h`) |
| `assets/<XXH3-64>.surface` | Soft and rod actors' surfaces, keyframed (`DeformingSurface` in `bundle.h`) |

Numbers are little-endian. A body is drawn as a `Model`, a `Skin`, its collision mesh (`Mesh`), its
recorded surface (`Surface`: a soft or rod actor) or nothing (`Frame`). It also carries its
`collision` mesh, if any, so that a viewer can draw collision meshes instead or as well. A body that
never moves is stored once (`static`). A skin that collides
(a glove) is a `collisionSkin` on its actor's root: the file and each bone's link body and rest pose.

Within an episode positions blend linearly and rotations spherically, except that a body faster
than 5 m/s jumps; an episode's last pose holds until the next episode starts.

## Export

```sh
superdex_replay_export --out bundle/ [--superdex-root DIR] [--shots shots.json] [--max-rate 60] \
  EPISODE.rrd...
```

It reads any superdex_recorder recording (Lab, tuner, teleop, ...), with bodies under `world/` as
`PhysicsRecorder` records them:

- **Bodies**: every entity under `world/` with a transform, posed by composing the transforms down
  its entity path, latest at each sample. Samples are the times of the Records
  (`data/physics/frames`), the transform rows and the surfaces' rows, at most `--max-rate` per
  second (60 by default; 0 keeps them all). The cap never drops a surface's first row, the row a
  hold starts at, the end of the hold, or the changed row after it.
- **Visuals**: the render model `PhysicsRecorder` recorded on a body, or the skin `RoboticsRecorder`
  recorded on its robot (files relative to the SuperDex folder: `--superdex-root`, else the outermost
  folder above the working directory whose `assets/` holds a `.superdex_root` marker, else, run from
  the monorepo root, its SuperDex folder), else the collision mesh. A robot is its articulated actor whose
  `superdex.physics.runtime_name` is its `superdex.robotics.robot_id`, and names links by
  `superdex.physics.link_name`: its skin draws on the actor, bound to those links, and the links it
  lists in `superdex.render.hidden_links` draw nothing. A robot two actors share a name with is
  drawn link by link, and a model missing from the checkout falls back to the collision mesh (the
  summary says both). A soft or rod actor draws the surface `PhysicsRecorder` records for it (a
  rod's contact skin), keyframed at the samples where it changes. The recorder leaves out a surface
  that repeats the last one (a sleeping actor), so a gap in its frames is a hold: the surface stays
  put until the frame before its next row and changes over that frame only. Every episode must draw
  each body the same way.
- **Overlays**: an entity outside `world/` with a transform and `superdex.render.body` is a
  see-through copy of the body it names, with its links and skin, at its own pose, in the layer of
  its parent path. An overlay of a soft or rod actor draws nothing (the summary says so).
  `lab/commanded` (green) is where the controllers are told to hold a robot's end effector, and
  `lab/plan` (blue) where the plan that a policy corrects has it. Their render models have an
  outline, and the viewer explains them in a legend.
- **Stage**: the ground is the top of a floor (a static body at least 1 m wide that everything else
  stands on, then not drawn), else under everything that is drawn; a tabletop above its stand is no
  floor. `lo` and `hi` bound every drawn body, for the ground grid. A recording whose gravity points
  along another axis (the Lab's hand tasks: -Y) is turned Z up. The summary names each
  robot whose fixed base has no support in the recording: from the ground up, bodies support what
  their bounds touch, and a scene's props don't count. Nothing is drawn under it. Episodes play one after another, each holding its last pose for 0.5 s.
- **Shots**: `--shots FILE.json` lists framing specs, which frame every drawn body and the lab's
  goal from a direction, a small subject filling about a third of the height
  (`{"name": "wide", "azimuthDeg": -45, "elevationDeg": 25, "margin": 1.15, "fovDeg": 55,
  "minWidth": 1, "subjectFill": 3, "minHeight": 0.3}`, the default: the shot is subjectFill times
  the subject's height, between minHeight metres and minWidth metres wide), or follow cameras
  (`{"name": "close", "follow": {"actor": "<body id>", "offset": [x, y, z], "smoothing": 0.5}}`).
  An unknown field is refused.

## Scenes

A replay can be drawn in a render-only scene, such as the R3 lab room: walls, floor, racks, a bench
and a chair. The scene is added after the run, as static bodies `render_scene.<name>/<actor>` and
`stage.renderScene`, so no lab file changes and no physics sees it. The exporter's `--scene`
chooses the scene:

- `auto` (the default): the scene the scene table gives the recorded lab, if the table names one.
  The lab is the recording's `lab` episode property, matched by its path under `assets/`.
- `none`: no scene.
- `NAME`: the table's scene of that name.

The scene table is `assets/prefabs/r3_lab_dressing/render_scenes.json` under the SuperDex
folder, or `--scene-table FILE`. It is generated from `superdex_lab/release_labs.txt` and the labs'
placements in `render_staging.json` beside it, and is public with the room. A scene's prefab may hold only fixed actors of one link that only
draws (`colliderType` `None`). Anything else, a missing table entry or a missing file leaves the
scene out, and the summary says why: no export fails over its scene.

The browser viewer draws the same room around a lab it plays live (`../src/lab_scene.h`), from the
same table and placement (`include/superdex_replay/scene_table.h`), with the `scene` option below:
staged labs only (`floorZ` and `roomOrigin`), with their props and `hide`, but no stand-ins.

The room is placed as follows:

- Its origin is on the base of the first robot's actor (else the first articulated actor) as the
  playlist starts, facing +X.
- Its floor is `floorAboveGround` (1 mm) over the stage's ground.
- A lab entry's `floorBelowGround` lowers the ground (and the room floor) for a hand with nothing
  under it, which then floats in the room.

A scene's `standIns` give render-only stand-ins for fixtures that a lab draws from collision
meshes, such as a throw bucket's walls or a tabletop slab. The bodies whose ids start with `bodies`
draw nothing; their collision meshes stay for the collision view. The stand-in draws in their place,
on their own simulated pose, carried by the first of them. There are three fits:

- `exact`: their collision triangles as one model in `color`. This is the sim's shape, styled.
- `tabletop`: `model` with its top on their top and over their footprint, its legs down to the room
  floor. It takes one static body only, and no moving body may ever enter the space under it.
- `bounds`: `model` fitted to their bounds: one scale across, one up, standing on their bottom.

A group whose parts move apart gets no stand-in, and the summary says so. The exporter checks after
drawing the scene that every recorded body keeps its track, static pose and samples, and fails the
export otherwise.

A lab entry can carry a staging, which places the scene around the lab without moving it:

- `floorZ` and `roomOrigin`: the room floor and the room's origin, in the lab's world (Z up).
- `props`: render-only models at given poses, at one scale (the industrial lab table, say).
- `hide`: recorded bodies, by id prefix, that draw nothing (a lab table that a prop replaces). Their
  collision meshes stay for the collision view.
- `dropPedestals`: no longer needed, since the exporter draws no pedestals.

The fits `hide` (draw nothing) and `rim` (one scale, so the model's widest half-width matches the
bodies', standing on their bottom) complete the stand-ins.

Viewers draw no ground grid in a scene, since the room has its own floor. `superdex_replay_render`
lights a scene as Studio, with exposure +0.5 EV.

### Barebones: the scene option

Every render path takes the same option, `scene`, so that a render can always leave the room out:

- `auto`, the default, draws the full scene.
- `none` draws barebones: no room, props or stand-ins, the bodies a scene hides drawn as recorded,
  the recorded ground, the ground grid and Studio light.
- `NAME` draws only the scene of that name.

| Path | Option |
|---|---|
| Export a bundle | `superdex_replay_export --scene auto\|none\|NAME` |
| Video of a bundle | `superdex_replay_render --scene auto\|none\|NAME` |
| Web replay (viewer load command) | `{"replay": ..., "scene": "none"}` |
| Video of a recording (W&B eval clips) | `rrd_video render --scene auto\|none\|NAME` (superdex_recorder/tools/rrd_video) |
| Recorded episodes (Rerun) | `superdex_record_episodes --scene auto\|none`: `auto` writes the room into each episode under `render_scene/<name>/` |
| Live lab scene (viewer load command) | `{"lab": ..., "scene": "none"}` (`../src/lab_scene.h`); `none` plays the lab with its own bodies and the viewer's own light |
| Embeds (`superdex-embed.js`) | the `scene` attribute, for replays and live labs; a lab's pack spec `"scene"` sets its page's default (`../embed/README.md`) |

A bundle with a scene also records the stage without it (`stage.sceneBase`: the ground
and what each hidden body drew). So a viewer draws it barebones without exporting it again
(`StripScene` in bundle.h). A bundle exported before `sceneBase` loses only its room bodies, so
export it again with `--scene none` for a full barebones view.

## Videos

```sh
superdex_replay_render bundle/manifest.json [--out DIR] [--shot NAME]... [--size 1920x1080] \
  [--fps 60] [--start S] [--end S] [--show render|collision|both] [--hide-layer LAYER]...
```

Each shot (every one by default) becomes `DIR/NAME_SHOT.mp4` (NAME: the bundle's folder), drawn as
the browser viewer draws the replay, in render mode unless `--show` says otherwise, at exact
playlist times t = start + i / fps, both ends included. It draws with Vulkan: on a machine without
a GPU, set `VK_ICD_FILENAMES` to Mesa lavapipe's `lvp_icd.*.json`.
