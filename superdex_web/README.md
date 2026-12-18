# SuperDex in the browser

SuperDex scenes running live in web pages: Mochi steps the physics in single-threaded WebAssembly,
and `mochi_renderer` draws it with Filament on WebGL2, lit like SuperDex Studio's viewport. Nothing is
precomputed or streamed. A page embeds a scene with one element, `<superdex-scene>`; see
[embed/README.md](embed/README.md).

| Scene | What it shows | Interaction |
|---|---|---|
| a `.superdex_tuner` file, prefab or SuperDex scene (`.superdex_scene`) | the prefab, or the scene's robots and their controllers, set up as SuperDex Studio and `superdex_asset_tuner` set them up, with the tuner file's loads | drag a body, a moving link, or a soft or rod actor to pull it; the page can drive the loads |
| `hands_press`, `hands_cylinder`, `hands_pinch`, `hands_robots_press`, `hands_robots` | proxy hands at the workbench (`examples/proxy_hands/`): the OpenXR hand bot, and robot hands retargeted from it with their `.superdex_ik` files (the Wuji hand also with its skin, drawn as Studio draws a bot's skin), follow a scripted tracked hand with a pose controller, so they stop at what they touch and pick things up | as for a prefab; the script switch holds the hands where they are |

Any `.superdex_tuner` file, prefab or SuperDex scene under `assets` plays: rigid bodies and articulated links are
drawn with their render models. Soft and rod actors are drawn deformed as simulated, from Mochi's
node queries: a soft actor's visual mesh when Mochi deforms it (drawn with its textured render
model when that is the visual mesh, as Studio processing makes it), else its contact skin, else
its tetrahedral boundary; a rod's visual mesh, else its contact skin, else a tube along its
centerline. Rigid bodies, links not welded to the world, and soft and rod actors can be dragged.
A scene can draw what its bodies collide with instead of their render models, or both, the render
models see-through (the `show` command). A tuner file of a SuperDex scene (`.superdex_scene`), such
as `assets/tasks/box_and_blocks/pick_place_red.superdex_tuner`, plays its robots under their
controllers, which its Controller Input loads drive along waypoints or keys, as
`superdex_asset_tuner` runs them, and draws a skinned bot by its skin.
`examples/site/` is a test site for the embeds: a gallery, two scenes stepped in lockstep, a page
that plays the MIDI keyboard's loads from buttons, the proxy hand scenes and an index page, with
its scenes' settings
(`scenes.json`) and posters.

## Layout

- `src/`: the runtime, with no specific content; its entry point, `viewer_main.cpp`, builds in the
  examples' scenes.
  - `tuner_scene.*`: tuner files and prefabs as scenes, without rendering; `scene_bench.cpp` steps
    one and reports its speed and how closely its pose loads track their targets, natively or in
    WebAssembly under node. `proxy_hands.*` adds hands that follow tracked hand motion
    (`hand_motion.*`) to a tuner scene.
  - `scene_simulation.*`: what a view draws a scene from, apart from its simulation: the scene's
    description, which does not change once it loads, and the frames it records after its physics
    steps. `SceneSimulation` plays a scene for a view; `SceneSource` is where the view takes them
    from, and where its inputs go.
  - `scene_stream.*`: descriptions, frames and a view's inputs as bytes, and `StreamSource`, a view's
    source for a scene simulated in another runtime instance.
  - `viewer.*`: the runtime. It creates the WebGL2 context on its module's canvas, steps a
    `ViewerScene` in animation frames, orbits the camera, forwards pointer drags to the scene, and
    takes JSON commands from its host (see `viewer.h`). It runs in a worker on an `OffscreenCanvas`,
    or on a page's thread. A tuner file, prefab or lab simulates in a second instance, in a worker
    of its own, which streams its frames to the instance that draws (see `viewer_main.cpp`).
  - `tuner_view.cpp`: a tuner file's, prefab's or lab's rendering, from its description and
    frames, interaction and commands;
    `viewer_main.cpp` makes the scene a `load` command names: a built-in scene, a file, or a JSON
    object with a file and options (physics rate, looping, camera).
- `examples/`: what is built on it. `proxy_hands/` defines the proxy hand scenes, which
  `built_in_scenes.*` builds into the runtime as the `hands_*` scenes. `site/` is the test site,
  with `check_site.mjs`, which checks its pages through the public API, and `capture_posters.mjs`.
- `embed/`: `superdex-embed.js` (the `<superdex-scene>` element and the JavaScript API) and
  `pack_embeds.py`, which bundles the runtime with the scenes' assets for hosting, or into one
  self-contained page. File scenes and live labs default to the [Research Pavilion](embed/README.md#backgrounds);
  pass `--scene none` for a plain view.
- `tools/`: headless Chromium scripts over the DevTools protocol (Node 22, no dependencies).
- `test/`: tests, which run natively and, in SuperDex's web mode, in WebAssembly under node.

## Stepping

A scene steps with a fixed time step of at most 1/60 s, whatever the frame rate: a slow frame never
makes a longer step. Each frame steps through the wall time since the last one, up to 0.1 s. When
stepping takes more than 25 ms of a frame, the rest is dropped and the scene runs in slow motion
rather than stalling; the status shows the physics rate and how fast the scene runs against real
time. A page can also pause a scene and step it itself.

Dragging a body uses Mochi constraints, like SuperDex Studio's Physics Drag. The solver integrates
them implicitly, so the drag is stable at any time step: a spring pulls the body's center of mass
toward a hand that chases the pointer at up to 2 m/s, and a second one holds the orientation the
body had when grabbed. A link is pulled by the grabbed point with the mass of its whole
articulation, so a door swings on its hinge; a rod by its nearest node; and a soft actor by the
nodes around the grabbed one, so as not to pinch its mesh.

## Building

The runtime builds with CMake and the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html)
4.0.19 or newer (Meta's own build uses Buck2 with 4.0.19 and links with the same flags). From the
repository root, with the SDK activated:

```
emcmake cmake -G Ninja -S . -B build-web -DCMAKE_BUILD_TYPE=Release -DMOCHI_BUILD_TESTS=ON
cmake --build build-web --target superdex_viewer scene_bench_node superdex_web_test
ctest --test-dir build-web -R superdex_web_test --output-on-failure
```

`build-web/bin` then holds the runtime, `superdex_viewer.js` and `superdex_viewer.wasm`, and
`scene_bench_node.js`. `ctest` runs the tests (built with `-DMOCHI_BUILD_TESTS=ON`) under node, on
Linux and macOS hosts: on Windows, Emscripten's node file system cannot report the working
directory, which the tests need, so copy their `.js` files to a Linux or macOS host to run them. A
native build with `-DSUPERDEX_BUILD_WEB=ON` builds the scenes, `scene_bench` and the tests, without
the runtime.

The runtime needs:

- Mochi's open-source configuration (no internal sources).
- One thread: Mochi runs with no worker threads, since a page that is not cross-origin isolated
  has no `SharedArrayBuffer`, and every scene shares one Mochi context.
- WebAssembly SIMD128: Mochi runs 2 to 3.5 times slower than native single-threaded code, depending on
  the scene and the CPU.
- Filament's OpenGL backend on WebGL2, with materials compiled for OpenGL ES 3.0.

Links are fast by default (`-O1`, about a minute) for quick iteration. Pages that others use take a
full link, `-DSUPERDEX_WEB_WASM_LINK=full` (`-O3`, which also runs Binaryen's optimizer): a 12%
smaller download, with about the same physics speed in Chrome, for a link about three times as long
(3 minutes on 64 cores).

Then bundle the test site and its scenes (see [embed/README.md](embed/README.md)):

```
python3 superdex_web/embed/pack_embeds.py bundle --runtime build-web/bin --out embed_site \
  --site superdex_web/examples/site
```

`examples/site/check_site.mjs` checks the bundle in headless Chromium; set `CHROMIUM` to the browser
to run, such as Chrome. The `web` GitHub workflow does all of the above.
