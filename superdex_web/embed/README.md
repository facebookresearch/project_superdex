# SuperDex embeds

Live SuperDex scenes in web pages. Mochi steps the physics in WebAssembly and Filament draws it with
WebGL2, in a worker for each scene so the page stays responsive. A tuner file, prefab or lab
simulates in a second worker, ahead of what is drawn, and streams its frames to the one that draws:
a lab's policy decision, which simulates many physics steps at once, never holds up a frame. A drag
or a driven load reaches the simulation that far behind: a decision and two physics steps.

```html
<script src="https://projectsuperdex.com/embed/v1/superdex-embed.js"></script>
<superdex-scene src="prefabs/paper_cups/tuning/stack.superdex_tuner"></superdex-scene>
```

The scene starts when the visitor clicks it (or when it scrolls into view, with `autoplay`).

- Maximize (lower right) expands the scene and its gallery without restarting playback. If the page
  can't enter fullscreen, supported browsers expand the player within the page instead.
- Credits (upper right) opens the licenses. Use the same button, Escape, or a click outside to close.
- Mouse: drag a body (a rigid body, a moving link, or a soft or rod actor) to pull it, drag empty space to orbit; right-, middle- or Shift-drag pans; double-click resets the view; the wheel zooms once the scene has focus
  (or with Ctrl), and otherwise scrolls the page.
- Keys, once the scene has focus: arrows turn the camera, Shift+arrows pan it, Home resets the view
  (a replay's shot, or the scene's own camera).
- Touch: one finger on a body grabs it (within 16 px of it), anywhere else it scrolls the page; two
  fingers turn and zoom the camera; a double tap and a long press do what the browser does. A hint
  says so when the scene first shows.

## What a scene is

A scene is a file you already have, by its path under the assets folder: a `.superdex_tuner` file,
a prefab, or a SuperDex scene (`.superdex_scene`), whose robots and their controllers run on like a
prefab's bodies. How a site shows it is the site's: a `scenes.json` beside its pages gives a file
scene's settings, by the same path the pages use:

```json
{
  "prefabs/paper_cups/tuning/stack.superdex_tuner": {
    "label": "stack",
    "alt": "Four nested paper cups; the top one is pulled out and dropped back in.",
    "poster": "./posters/paper_cups_stack.webp",
    "camera": {"target": [0, 0, 0.08], "yaw": 25, "pitch": 18, "distance": 0.45},
    "loop": true,
    "variants": ["prefabs/paper_cups/tuning/rest_pyramid.superdex_tuner"]
  }
}
```

Every setting is optional. The variants appear in the scene's menu, each under the `label` of its
own settings; the poster is a file in the site's folder. Captions, layout and everything else on
the page belong to the page. A few scenes are C++ programs built into the runtime from the
examples (`examples/built_in_scenes.*`), such as the proxy hand scenes (`hands_press`: a hand
pressing on a workbench); their settings are their own.

## Backgrounds

File scenes and live labs default to `research_pavilion` when available, centered under the
scene. For an open floor at the world origin, choose `--scene research_pavilion_large` or set
`"scene": "research_pavilion_large"` on just that scene. Use `--scene none` to omit the background,
or pass a self-contained GLB path relative to the asset root to draw it at the world origin (Z up).
Backgrounds are render-only.

A `scene` in `scenes.json` overrides the lab spec's `scene`, which overrides `--scene`.
Set `scene="none"` on the element to hide a packed background. Built-in scenes and replays
keep their own staging.

## Standard player and preview gallery

Use the same element for one scene or a gallery. Give `src` the first scene and `gallery` the
other scene IDs, separated by spaces. Put **all** IDs in the page's pack list. For example:

```html
<meta name="superdex-scenes" content="prefabs/house_of_cards/tuning/stand.superdex_tuner prefabs/puzzle_cube/tuning/solve.superdex_tuner">
<script src="superdex-embed.js"></script>
<superdex-scene controls="full"
  src="prefabs/house_of_cards/tuning/stand.superdex_tuner"
  gallery="prefabs/puzzle_cube/tuning/solve.superdex_tuner"></superdex-scene>
```

Run `python3 pack_embeds.py bundle --runtime build --site my_site --out embed` with that page in
`my_site`. Set `label`, `poster`, `camera` and, for a tuner file, its physics `rate` per scene in
`my_site/scenes.json`. Only the index
and posters load up front. A click starts the selected scene in the same player. Two players can
share one bundle, compiled runtime and in-flight asset downloads. Each worker owns its mounted
files. Later visits use the browser's HTTP cache instead of retaining decompressed packs on the page.

A bundle whose live scenes use disjoint files can set `"streamedRenderExtensions": [".glb", ".hdr", ".ktx"]`
in its index. While streaming, only the drawing worker gets files with those suffixes (case-insensitive),
and only the simulation worker gets the rest. Leave this field out or empty if either worker can need the other's files
(for example, if a GLB supplies collision geometry). A replay or a worker doing both jobs gets the
whole packs either way.

In `SuperDex.create`, pass `gallery` as an
array of IDs. [Backgrounds](#backgrounds) are chosen at pack time, not by the gallery.

## Replays

A replay plays back recorded episodes, as `superdex_replay_export` writes them (see
`../replay/README.md`), with no physics: `<superdex-scene src="replay/lift-fr3-home">` once the
bundle has it (`pack_embeds.py ... --replay lift-fr3-home=<bundle folder>`). Its controls are play
and pause, a scrub bar with the time, and once it runs pickers for its episodes and camera shots
(the camera follows a shot until you orbit it), a toggle for each layer of overlays its recording
has (a goal's ghost, say), and Show: its render models (at first) or its collision meshes.
It loops; `R` starts it over.

## Labs

A lab plays a SuperDex Lab file live, its trained policy deciding in the page:
`<superdex-scene src="tasks/g1_velocity_flat/g1_velocity_flat_mjlab_full_collision.superdex_lab">`
once the bundle has it (`pack_embeds.py ... --lab g1.json`, see below) and its runtime is the Buck
viewer, which has SuperDex Lab. Episodes follow one another, the lab's goal shows as replays show
it (in its object's colors, lifted beside the object for an episode that starts with it there), a
walking robot keeps the camera, and visitors can drag its objects and robots. Its controls are those
of a tuner file without a script. A `--lab` JSON spec can opt into:

- `"physicsRates": [200, 100, 400]`: the first rate is the default. Choose tested rates compatible
  with the policy's control period and controller. Selecting a rate restarts the lab, changing only
  its physics rate. Playback speed changes the wall clock, not the step size.
- `"failureHoldS": {"fell_over": 2}`: keep showing the last pose for two seconds of playback
  before resetting that failure. No extra inference or physics; other endings reset normally.
- `"recordContacts": true`: collect all contact samples with each physics frame, even when hidden.
  Show their positions, or arrows for their sliding velocities or forces, also while paused. Arrow
  color and length use fixed logarithmic scales per sample: 1 µm/s to 1 m/s and 10 µN to 10 N.
  A body's contacts with itself, such as inside a puzzle cube or between a hand's fingers, are
  left out unless the spec also sets `"selfContacts": true`.

Use the same checkout for the runtime, lab file list and pack. None of these options edits the
lab or checkpoint.

## Three ways to use a scene

- **Startup**: the poster shows a loading bar until the first frame. Its label follows runtime loading,
  asset loading, and scene preparation. For the 2×2 cube solver it shows the number of states
  processed in each lookup table. Other phases do not estimate the time left.
- **Watch**: the tuner file's script plays. Visitors can still drag bodies and orbit.
- **Play**: the page drives the tuner file's loads instead of the script, e.g. a button that presses
  a key: `scene.drive("white_key", 1.5)`, then `scene.release("white_key")`.
- **Program**: anything else, from page code with the API below (two scenes stepped together, labels
  that follow bodies), or as a C++ scene built into the runtime.

The test site, `../examples/site/`, has an example of each: `gallery.html`, `play.html`,
`compare.html`, and `index.html`, and `proxy_hands.html` has a scene per proxy hand vignette.

## `<superdex-scene>` attributes

| Attribute | Meaning |
|---|---|
| `src` | the scene: a tuner file, prefab, SuperDex scene or lab path under the assets folder, or a built-in scene's name |
| `bundle` | the bundle's `index.json`; by default the one next to `superdex-embed.js` |
| `rate` | physics rate [Hz], at least 60; the tuner file's own by default (a replay plays at its recorded rate, a lab at its own) |
| `loop` | `true` or `false`: replay the run when its duration ends; the scene's settings by default |
| `script` | `off` starts with the tuner file's script off: the scene runs on, untouched until you drag a body or hold a load's button |
| `show` | `render` (the default, for replays too) draws the render models; `collision` draws what the bodies collide with, flat-lit with its triangles' edges. `both` was removed: a page that still sets it shows `render`, so set `collision` to keep showing the collision geometry |
| `camera` | JSON `{"target": [x, y, z], "yaw": deg, "pitch": deg, "distance": m}`; the scene's settings by default, else it frames the bodies and a lab's goal, at least 1 m wide as replays' shots are (a replay starts on its first shot) |
| `scene` | `auto` shows the packed room, `none` hides it. See [Backgrounds](#backgrounds). A replay can show or hide the room it was exported with. |
| `autoplay` | start when visible, without a click |
| `paused` | load with the physics paused (the page steps it); such a scene simulates where it is drawn, so that `step(n)` steps it at once |
| `controls` | `minimal` (play and pause, restart, variants, render or collision geometry, and for a tuner file with loads a script switch: with the script off, a button per force, torque or joint-effort load applies it while held), `full` (adds speed and, where supported, physics rate), or `none` |
| `status` | show the simulation time and speed |
| `label`, `poster`, `start-label` | replace the title shown over the scene, its poster image, and the start button's text |
| `worker` | `off` draws the scene on the page's thread |
| `sim-worker` | `off` simulates the scene where it is drawn, as replays and built-in scenes are. Only the drawing worker gets the background pack. Where a second worker cannot start, the scene simulates where it is drawn |

Size the element with CSS; it is 16:10 and as wide as its container by default, and at most 85% of
the window's height, so it fits a phone held sideways.

## JavaScript API

`const scene = await SuperDex.create(element, options)` makes the same scene in any element, with
the attributes as options (`autoplay: true`, `rate: 240`, ...). The element's methods are the same:

| Method | Does |
|---|---|
| `start()` | loads the scene and runs it; resolves with its loads, bodies and camera. Every command starts the scene first. |
| `play()`, `pause()`, `step(n)` | run, pause, or advance `n` steps |
| `reset()`, `load(src, {rate, loop, camera, scene})`, `setVariant(label)`, `variants()` | change the scene |
| `setRate(hz)`, `setSpeed(fraction)` | physics rate; fraction of real time |
| `getCamera()`, `setCamera({target, yaw, pitch, distance})` | the camera |
| `drive(load, value)`, `release(load)` | apply a load live (a magnitude, or `[x, y, z]` for a pose path) or put it back on its script |
| `setScript(on)` | turn the tuner file's script off, or back on (replaying it from the start); with it off, a load acts only while driven |
| `setShow(mode)` | draw the render models (`render`) or the collision geometry (`collision`); rejects the removed `both`, so pass `collision` instead |
| `poses()` | each body's name, position and rotation vector, in the viewer's world (Z up), as `project` and `camera` take them |
| `seek(time)`, `setEpisode(index)` | a replay: move playback to a time [s], or to an episode's start |
| `setShot(name)`, `setLayers({layer: shown, ...})` | a replay: the camera follows a shot; show or hide overlay layers |
| `project([x, y, z])` | where a point is on the canvas, in CSS pixels |
| `on(type, listener)` | events, also dispatched on the element as `superdex-<type>` |

Events: `ready`, `loaded` (the result of `start()` or `load()`: a replay's has its `duration`,
`episodes`, `shots`, `shot`, `layers` and the layers' `legend`), `revealed` (the first frame is
drawn), `frame` (`simTime`), `status` (`simTime`, `rate`, `realTime`), `looped`, `ended`, `error`,
`contextlost`, `log`. `SuperDex.scenes()` resolves with the bundle's scenes.

A page shows at most six running scenes (two on phones); starting another pauses the one used least
recently. A scene that scrolls out of view stops stepping and drawing.

## Bundles

`pack_embeds.py` writes a bundle: `index.json`, `superdex-embed.js`, the runtime, and the asset packs.
A pack holds the files one asset folder contributes, with its license and notices, which the scene's
credits button lists. Scenes share packs, and every file name carries a hash of its content, so
browsers can cache them for good.

```
python3 pack_embeds.py bundle --runtime <folder with superdex_viewer.js and .wasm> --out embed --site my_site
python3 pack_embeds.py page --runtime <folder> my_site/gallery.html gallery.html
```

`--site` adds a site folder's pages and its `scenes.json`; `page` makes one self-contained HTML
file, for hosts without network access, with the `scenes.json` beside the page. `--replay
NAME=FOLDER` adds a replay bundle as the scene `replay/NAME`: its render models and skins go in the
packs of the asset folders they came from, so a page with several replays of one robot downloads it
once, and its samples and collision meshes in a pack of its own. `--public` refuses replays: their
own files come from a recording, not the assets folder, so its checks (licenses, no `internal/` or
`experimental/` files) cannot vouch for them. `--lab SPEC` adds a lab as the scene of its lab file,
from a JSON file that names the lab, its variant, its policy, the list of files its env reads and
where the policy comes from (see `pack_embeds.py`):
```
superdex_lab_cli files --lab tasks/wuji_walk/wuji_walk_mr.superdex_lab --variant play > wuji_walk.files
{"lab": "tasks/wuji_walk/wuji_walk_mr.superdex_lab", "variant": "play", "policy": "model_9999.superdex_policy",
 "files": "wuji_walk.files", "source": "<training run>, model_9999, trained at <revision>"}
```
The lab's files go in their asset folders' packs and its policy in a pack of its own, whose credits
show the spec's `source`. The policy file may be outside the assets folder; for a `--public`
bundle, write `source` for visitors. A page names its
scenes in `<meta name="superdex-scenes" content="...">`; scenes on the command line are added to
them.

`--bin-url <prefix>` serves the bundle's large files, the runtime's WebAssembly and the packs (its
`.bin` files), from a host of their own, such as a CDN: `index.json` names each as the prefix, as
given, followed by its path in the bundle, so end the prefix with `/` for a folder. Upload the `.bin`
files under those paths, and host `index.json`,
`superdex-embed.js`, the runtime's script and the posters with the site. The `.bin` host must
serve them with CORS (`Access-Control-Allow-Origin`).

### Scenes of your own assets

Point the packer at your assets folder (it needs a `.superdex_root` marker) and use the hosted
runtime, so you need no build:

```
python3 pack_embeds.py bundle --assets my_assets --runtime-url https://projectsuperdex.com/embed/v1/ \
  --out my_embed prefabs/my_robot/tuning/demo.superdex_tuner
```

Add `--site <folder>` for its pages and their `scenes.json`; a folder with only a `scenes.json` gives
your scenes their settings.

Host `my_embed/` anywhere that serves files with CORS, and point the element at it:
`<superdex-scene bundle="https://example.org/my_embed/index.json" src="prefabs/my_robot/tuning/demo.superdex_tuner">`.
A page with a Content Security Policy needs:

- in `script-src`: `'wasm-unsafe-eval'`, `blob:` (the worker and the runtime's script run from blob
  URLs), and the host `superdex-embed.js` comes from;
- in `connect-src`: the bundle's host, with `--runtime-url` the runtime's host too, and with
  `--bin-url` the `.bin` files' host;
- if the policy sets `worker-src` or `child-src`: `blob:` there;
- if it sets `default-src` or `style-src`: `'unsafe-inline'` in `style-src` (the element's styles);
- if it sets `default-src` or `img-src`: the bundle's host in `img-src` (posters).

For a page that serves the script and a bundle with its own runtime (`--runtime`):

```
Content-Security-Policy: script-src 'self' 'wasm-unsafe-eval' blob:; worker-src blob:; connect-src 'self'
```

A single-file page (`pack_embeds.py page`) also needs `'unsafe-inline'` or its scripts' hashes in
`script-src`, and `blob:` in `img-src` if the policy sets `img-src` or `default-src`. A policy that
requires Trusted Types (`require-trusted-types-for`) is not supported.
