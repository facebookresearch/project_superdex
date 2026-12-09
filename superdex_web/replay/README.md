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
