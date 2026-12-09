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

Numbers are little-endian. A body is drawn as a `Model`, a `Skin`, its collision mesh (`Mesh`) or
nothing (`Frame`). It also carries its `collision` mesh, if any, so that a viewer can draw collision
meshes instead or as well. A body that never moves is stored once (`static`). A skin that collides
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
  its entity path, latest at each sample. Samples are the transform rows' times, at most
  `--max-rate` per second (60 by default; 0 keeps them all).
- **Visuals**: the render model `PhysicsRecorder` recorded on a body, or the skin `RoboticsRecorder`
  recorded on its robot (files relative to the SuperDex folder: `--superdex-root`, else the outermost
  folder above the working directory whose `assets/` holds a `.superdex_root` marker, else, run from
  an fbsource checkout's root, its `arvr/projects/superdex`), else the collision mesh. A robot is its articulated actor whose
  `superdex.physics.runtime_name` is its `superdex.robotics.robot_id`, and names links by
  `superdex.physics.link_name`: its skin draws on the actor, bound to those links, and the links it
  lists in `superdex.render.hidden_links` draw nothing. A robot two actors share a name with is
  drawn link by link, and a model missing from the checkout falls back to the collision mesh (the
  summary says both). Every episode must draw each body the same way.
- **Overlays**: an entity outside `world/` with a transform and `superdex.render.body` is a
  see-through copy of the body it names at its own pose, in the layer of its parent path.
- **Stage**: the ground is the top of a floor (a static body at least 1 m wide that everything else
  stands on, then not drawn), else under the articulated bodies; a pedestal stands under each fixed
  articulated base that floats; `lo` and `hi` bound every drawn body, for the ground grid. A
  recording whose gravity points along another axis (the Lab's hand tasks: -Y) is turned Z up.
  Episodes play one after another, each holding its last pose for 0.5 s.
- **Shots**: `--shots FILE.json` lists framing specs, which frame every drawn body from a direction
  (`{"name": "wide", "azimuthDeg": -45, "elevationDeg": 25, "margin": 1.15, "fovDeg": 55}`, the
  default), or follow cameras
  (`{"name": "close", "follow": {"actor": "<body id>", "offset": [x, y, z], "smoothing": 0.5}}`).
  An unknown field is refused.

## Videos

```sh
superdex_replay_render bundle/manifest.json [--out DIR] [--shot NAME]... [--size 1920x1080] \
  [--fps 60] [--start S] [--end S] [--show render|collision|both] [--hide-layer LAYER]...
```

Each shot (every one by default) becomes `DIR/NAME_SHOT.mp4` (NAME: the bundle's folder), drawn as
the browser viewer draws the replay, in render mode unless `--show` says otherwise, at exact
playlist times t = start + i / fps, both ends included. It draws with Vulkan: on a machine without
a GPU, set `VK_ICD_FILENAMES` to Mesa lavapipe's `lvp_icd.*.json`.
