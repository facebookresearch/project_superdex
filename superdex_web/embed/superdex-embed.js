/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// SuperDex embeds: live SuperDex scenes in web pages.
//
//   <script src=".../embed/v1/superdex-embed.js"></script>
//   <superdex-scene src="prefabs/paper_cups/tuning/stack.superdex_tuner"></superdex-scene>
//
// or, from a script: const scene = await SuperDex.create(element, {src: ...}). See README.md.
//
// A scene is a tuner file or prefab path under the assets folder, the name of a scene built into
// the runtime (hands_press), a recorded replay (replay/<name>, played back with a scrub bar,
// episode and shot pickers and layer toggles), or a SuperDex Lab file played by its policy. Scenes, their assets and the runtime come from a
// bundle: the index.json next to this script, which pack_embeds.py writes, or the bundle a page
// carries inline (window.SUPERDEX_BUNDLE). Each running scene has its own runtime instance, in a
// worker drawing to an OffscreenCanvas, or on the page's thread where workers cannot draw with
// WebGL. A tuner file, prefab or lab simulates in a second instance, in a worker of its own, which
// streams its frames to the one that draws, so that a lab's decision never holds up a frame.

(function () {
  'use strict';
  if (window.SuperDex) {
    return;
  }

  const FORMAT = 1;
  const SCRIPT = document.currentScript;
  const MAX_PIXEL_RATIO = 2;
  const MOBILE =
    /Android|iPhone|iPad|iPod/.test(navigator.userAgent) ||
    (navigator.maxTouchPoints > 1 && /Mac/.test(navigator.platform));
  // Running scenes per page; starting one more suspends the least recently used.
  const MAX_LIVE = MOBILE ? 2 : 6;
  const TOUCH = navigator.maxTouchPoints > 0;
  // How far from a body a finger can land and still grab it [CSS px].
  const TOUCH_RADIUS = 16;
  // An arrow key turns or pans the camera as a drag of this many CSS pixels would.
  const KEY_STEP = 20;
  // How often a touch device refreshes where the grabbable bodies are on screen [ms].
  const TARGETS_PERIOD = 200;
  // How often a replay's scrub bar follows playback [ms].
  const SCRUB_PERIOD = 100;

  // ---------------------------------------------------------------------------------------------
  // Bundles: index.json, the runtime and the asset packs.

  function base64ToBytes(text) {
    const raw = atob(text);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; ++i) {
      bytes[i] = raw.charCodeAt(i);
    }
    return bytes;
  }

  // Gzipped bytes, unless a host already undid the gzip (Content-Encoding).
  async function gunzip(bytes) {
    if (bytes[0] !== 0x1f || bytes[1] !== 0x8b || bytes[2] !== 0x08) {
      return bytes;
    }
    if (!window.DecompressionStream) {
      throw new Error('This browser cannot unpack the viewer. Try an up-to-date browser.');
    }
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  class Bundle {
    constructor(url, index, inlineFiles) {
      if (index.format !== FORMAT) {
        throw new Error('this superdex-embed.js reads bundle format ' + FORMAT + ', not ' + index.format);
      }
      this.url = url;
      this.index = index;
      this._inline = inlineFiles;
      this._runtime = null;
      this._packs = new Map();
      this._fileURLs = new Map();
    }

    async bytes(name) {
      if (this._inline) {
        if (!(name in this._inline)) {
          throw new Error('the page carries no ' + name);
        }
        return base64ToBytes(this._inline[name]);
      }
      const response = await fetch(new URL(name, this.url));
      if (!response.ok) {
        throw new Error('could not fetch ' + name + ': ' + response.status);
      }
      return new Uint8Array(await response.arrayBuffer());
    }

    // A URL for a file of the bundle, e.g. a poster or the license notices. An inline bundle makes
    // one object URL per file and keeps it.
    async fileURL(name) {
      if (!this._inline) {
        return new URL(name, this.url).href;
      }
      if (!this._fileURLs.has(name)) {
        this._fileURLs.set(name, this.bytes(name).then(bytes => URL.createObjectURL(new Blob([bytes]))));
      }
      return this._fileURLs.get(name);
    }

    // {glueURL, module}: the runtime's JavaScript, as a URL a worker can import, and its compiled
    // WebAssembly module, shared by every instance on the page.
    // A bundle of your own assets can use a hosted runtime: its index names the bundle to take the
    // runtime from ({"from": ".../index.json"}).
    runtime() {
      if (!this._runtime) {
        this._runtime = (async () => {
          const source = await this.runtimeBundle();
          if (source !== this) {
            return source.runtime();
          }
          if (!window.WebAssembly) {
            throw new Error('WebAssembly is unavailable. Try an up-to-date browser.');
          }
          const [glue, wasm] = await Promise.all([
            this.bytes(this.index.runtime.js),
            this.bytes(this.index.runtime.wasm).then(gzipped => gunzip(gzipped)),
          ]);
          return {
            glueURL: URL.createObjectURL(new Blob([glue], {type: 'text/javascript'})),
            module: await WebAssembly.compile(wasm),
          };
        })();
        // A failure is not kept: a retry tries again.
        this._runtime.catch(() => (this._runtime = null));
      }
      return this._runtime;
    }

    // [[path, bytes], ...]: a pack's files, written under its paths in the runtime's file system.
    pack(key) {
      if (!this._packs.has(key)) {
        const entry = this.index.packs[key];
        if (!entry) {
          return Promise.reject(new Error('the bundle has no pack ' + key));
        }
        const pack = this.bytes(entry.file).then(async gzipped => {
          const data = await gunzip(gzipped);
          const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
          const headerSize = view.getUint32(0, true);
          const header = JSON.parse(new TextDecoder().decode(data.subarray(4, 4 + headerSize)));
          const start = 4 + headerSize;
          return header.files.map(([path, offset, size]) => [
            path,
            data.subarray(start + offset, start + offset + size),
          ]);
        });
        // Coalesce concurrent loads. Once mounted, the workers own their files;
        // let the browser's HTTP cache handle later visits.
        this._packs.set(key, pack.finally(() => this._packs.delete(key)));
      }
      return this._packs.get(key);
    }

    scene(src) {
      const scene = this.index.scenes[src];
      if (!scene) {
        throw new Error('the bundle has no scene ' + src);
      }
      return scene;
    }

    // The bundle the runtime comes from: this one, or the hosted bundle its index names.
    async runtimeBundle() {
      if (!this.index.runtime.from) {
        return this;
      }
      const source = await getBundle(new URL(this.index.runtime.from, this.url).href);
      return source.runtimeBundle();
    }

    // The packs a scene needs, the base pack (light, markers) first.
    packKeys(src, includeBackground = true) {
      const scene = this.scene(src);
      const packs = includeBackground ? scene.packs : scene.packs.filter(key => key !== scene.background);
      return [...new Set([...this.index.base, ...packs])];
    }
  }

  const bundles = new Map();

  function getBundle(url) {
    const inline = window.SUPERDEX_BUNDLE;
    if (inline) {
      url = 'inline:';
      if (!bundles.has(url)) {
        bundles.set(url, Promise.resolve(new Bundle(location.href, inline.index, inline.files)));
      }
      return bundles.get(url);
    }
    url = url
      ? new URL(url, location.href).href
      : new URL('index.json', (SCRIPT && SCRIPT.src) || location.href).href;
    if (!bundles.has(url)) {
      bundles.set(
        url,
        fetch(url)
          .then(response => {
            if (!response.ok) {
              throw new Error('could not fetch ' + url + ': ' + response.status);
            }
            return response.json();
          })
          .then(index => new Bundle(url, index, null)),
      );
      bundles.get(url).catch(() => bundles.delete(url));
    }
    return bundles.get(url);
  }

  // ---------------------------------------------------------------------------------------------
  // The host of one runtime instance. It runs in a worker (scope = self), or on the page with a
  // pair of local ports, and turns messages into calls to the runtime (see viewer.h).

  function hostMain(scope, loadGlue) {
    let M = null;
    const post = message => scope.postMessage(message);
    // A scene simulated in one instance and drawn in another (see viewer_main.cpp): whether this one
    // simulates, the port between the two, and the load whose frames and inputs it carries.
    let simulates = false;
    let stream = null;
    let generation = 0;
    // The instance that simulates: the time the view wants frames until, whether it simulates
    // toward it, and the description and first frames of the scene it loads.
    const SIMULATE_BUDGET = 8; // [ms] of simulation between the view's messages
    let until = 0;
    let simulating = false;
    let loaded = null;
    // A yield to the view's messages that, unlike setTimeout, waits for nothing else.
    const tick = new MessageChannel();
    tick.port1.onmessage = () => {
      const time = M ? M._superdex_sim_advance(until, SIMULATE_BUDGET) : until;
      simulating = time + 1e-9 < until;
      if (simulating) {
        tick.port2.postMessage(0);
      }
    };
    // The instance that draws takes frames; the one that simulates, inputs and requests for frames.
    const onFrames = event => {
      const data = event.data;
      if (M && data.generation === generation) {
        M.streamBytes = data.frames;
        M._superdex_stream_frames();
      }
    };
    const onRequest = event => {
      const data = event.data;
      if (!M || data.generation !== generation) {
        return;
      }
      if (data.input) {
        M.streamBytes = data.input;
        M._superdex_sim_input();
      }
      if (data.until !== undefined) {
        until = data.until;
        if (!simulating) {
          simulating = true;
          tick.port2.postMessage(0);
        }
      }
    };

    async function init(message) {
      loadGlue(message.glueURL);
      const lines = [];
      simulates = !!message.simulation;
      if (message.canvas) {
        message.canvas.addEventListener('webglcontextlost', () => post({type: 'contextlost'}));
      }
      const log = error => text => {
        lines.push(text);
        post({type: 'log', text, error});
      };
      // createSuperDexViewer never settles if instantiation fails (e.g. out of memory on a phone).
      let instantiateFailed;
      const failed = new Promise((resolve, reject) => (instantiateFailed = reject));
      const module = createSuperDexViewer({
        canvas: message.canvas,
        simulationOnly: !!message.simulation,
        running: false,
        print: log(false),
        printErr: log(true),
        onEvent: json => post({type: 'event', event: JSON.parse(json)}),
        onStatus: json => post({type: 'status', status: JSON.parse(json)}),
        onFrame: simTime => post({type: 'frame', simTime}),
        onCubePlanProgress: (table, visited, total) => post({type: 'cubePlanProgress', table, visited, total}),
        onDescription: (description, frames) => (loaded = {description, frames}),
        onFrames: bytes => stream && stream.postMessage({generation, frames: bytes}, [bytes.buffer]),
        onStreamUntil: time => stream && stream.postMessage({generation, until: time}),
        onStreamInput: bytes => stream && stream.postMessage({generation, input: bytes}, [bytes.buffer]),
        onAbort: what => post({type: 'error', message: 'the runtime stopped: ' + what}),
        instantiateWasm(imports, done) {
          WebAssembly.instantiate(message.module, imports).then(
            instance => done(instance, message.module),
            instantiateFailed,
          );
          return {};
        },
      });
      M = await Promise.race([module, failed]);
      const failure = lines.find(line => line.startsWith('FAILED'));
      if (failure) {
        throw new Error(failure.replace(/^FAILED: /, ''));
      }
    }

    const handlers = {
      files: message => {
        for (const [path, bytes] of message.files) {
          M.FS.mkdirTree(path.slice(0, path.lastIndexOf('/')));
          M.FS.writeFile(path, bytes, {canOwn: true});
        }
        return {ok: true};
      },
      command: message =>
        JSON.parse(M.ccall('superdex_command', 'string', ['string'], [JSON.stringify(message.command)])),
      running: message => {
        M.running = message.value;
      },
      pointer: message => M._superdex_pointer(message.kind, message.x, message.y),
      touch: message => M._superdex_touch(message.kind, message.x, message.y, message.radius),
      orbit: message => M._superdex_orbit(message.dx, message.dy, message.zoom),
      pan: message => M._superdex_pan(message.dx, message.dy),
      wheel: message => M._superdex_wheel(message.deltaY),
      resize: message =>
        M._superdex_resize(message.width, message.height, message.cssWidth, message.cssHeight),
      stream: message => {
        stream = message.port;
        stream.onmessage = simulates ? onRequest : onFrames;
        return {ok: true};
      },
      // A scene that fails to load leaves the one before it simulating.
      simulate: message => {
        loaded = null;
        const result = JSON.parse(
          M.ccall('superdex_sim_load', 'string', ['string'], [JSON.stringify(message.scene)]),
        );
        if (result.ok) {
          generation = message.generation;
          until = 0;
        }
        return Object.assign({result}, loaded);
      },
      // Loads the view of the scene the simulation's worker loaded, its description and first
      // frames at once: from then on the stream carries that load's frames, and drops the ones
      // before.
      streamLoad: message => {
        generation = message.generation;
        M.streamBytes = message.description;
        const result = handlers.command(message);
        if (result.ok) {
          M.streamBytes = message.frames;
          M._superdex_stream_frames();
        }
        return result;
      },
      shutdown: () => {
        if (M) {
          M._superdex_shutdown();
          M = null;
        }
      },
    };

    let started = null;
    scope.onmessage = async event => {
      const message = event.data;
      try {
        if (message.type === 'init') {
          started = init(message);
          await started;
          post({type: 'result', id: message.id, result: {ok: true}});
          return;
        }
        // A resize or a pointer can come while the runtime starts: it waits for it.
        await (started || Promise.resolve()).catch(() => {});
        if (!M) {
          if (message.id !== undefined) {
            throw new Error('the runtime is not running');
          }
          return;
        }
        const result = await handlers[message.type](message);
        if (message.id !== undefined) {
          post({type: 'result', id: message.id, result});
        }
      } catch (error) {
        post({type: 'error', id: message.id, message: String((error && error.message) || error)});
      }
    };
  }

  let workerSourceURL = null;
  let canDrawInWorkers = null;

  function workersCanDraw() {
    if (canDrawInWorkers === null) {
      canDrawInWorkers = false;
      if (typeof OffscreenCanvas !== 'undefined' && HTMLCanvasElement.prototype.transferControlToOffscreen) {
        try {
          canDrawInWorkers = !!new OffscreenCanvas(1, 1).getContext('webgl2');
        } catch (error) {
          canDrawInWorkers = false;
        }
      }
    }
    return canDrawInWorkers;
  }

  function createWorker() {
    if (!workerSourceURL) {
      const source = '(' + hostMain.toString() + ')(self, url => importScripts(url));';
      workerSourceURL = URL.createObjectURL(new Blob([source], {type: 'text/javascript'}));
    }
    return new Worker(workerSourceURL);
  }

  const glueOnPage = new Map();

  function loadGlueOnPage(url) {
    if (!glueOnPage.has(url)) {
      glueOnPage.set(
        url,
        new Promise((resolve, reject) => {
          const script = document.createElement('script');
          script.src = url;
          script.onload = resolve;
          script.onerror = () => reject(new Error('could not load the runtime'));
          document.head.appendChild(script);
        }),
      );
    }
    return glueOnPage.get(url);
  }

  // A worker-like object running hostMain on the page.
  function createPageHost() {
    const page = {onmessage: null, onerror: null};
    const host = {onmessage: null};
    page.postMessage = message => queueMicrotask(() => host.onmessage({data: message}));
    host.postMessage = message => queueMicrotask(() => page.onmessage && page.onmessage({data: message}));
    page.terminate = () => host.onmessage({data: {type: 'shutdown'}});
    hostMain(host, () => {});
    return page;
  }

  // ---------------------------------------------------------------------------------------------
  // A scene on the page: its runtime, poster, controls and API.

  const STYLE = `
    :host { display: block; position: relative; width: 100%; aspect-ratio: 16 / 10;
            background: #16171a; color: #ddd; border-radius: 8px; overflow: hidden;
            font: 13px system-ui, sans-serif; contain: content; }
    :host { max-height: 85vh; max-height: 85svh; }
    .stage { position: absolute; inset: 0; }
    .stage.expanded, .stage:fullscreen { position: fixed; inset: 0; width: 100%; height: 100%;
      max-width: none; max-height: none; margin: 0; padding: 0; border: 0; background: #16171a;
      color: inherit; overflow: hidden; }
    .frame { position: absolute; inset: 0; outline: none; user-select: none; -webkit-user-select: none;
             -webkit-touch-callout: none; -webkit-tap-highlight-color: transparent; }
    .frame:focus-visible { box-shadow: inset 0 0 0 2px #ffb347; }
    canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block;
             touch-action: pan-x pan-y; opacity: 0; transition: opacity 0.6s ease; cursor: grab; }
    .frame.revealed canvas { opacity: 1; }
    .poster { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
              background: radial-gradient(circle at 50% 40%, #2a2d35, #16171a 70%) center / cover no-repeat;
              transition: opacity 0.6s ease; }
    .frame.revealed .poster { opacity: 0; pointer-events: none; }
    .poster img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
    .start { position: relative; padding: 12px 26px; font: 600 15px system-ui, sans-serif; color: #16171a;
             background: #ffb347; border: 0; border-radius: 8px; cursor: pointer;
             box-shadow: 0 2px 12px rgba(0, 0, 0, 0.4); }
    .loading { position: relative; box-sizing: border-box; width: min(16rem, 90%); padding: 12px 16px;
               border: 1px solid #ffffff40; border-radius: 8px; background: #16171aed;
               color: white; font: 600 13px system-ui, sans-serif; text-align: center; }
    .loading progress { display: block; width: 100%; height: 8px; margin-top: 8px;
                        accent-color: #ffb347; color-scheme: dark; }
    .label { position: absolute; left: 12px; top: 10px; font-weight: 600; text-shadow: 0 1px 3px #000; }
    .message { position: absolute; left: 50%; bottom: 14px; transform: translateX(-50%); max-width: 90%;
               padding: 6px 10px; border-radius: 6px; background: rgba(22, 23, 26, 0.85); text-align: center; }
    .message:empty { display: none; }
    .bar { position: absolute; left: 10px; bottom: 10px; display: flex; gap: 6px; align-items: center;
           padding: 4px; border-radius: 8px; background: rgba(22, 23, 26, 0.75);
           opacity: 0; transition: opacity 0.3s ease; }
    .frame.revealed:hover .bar, .frame.revealed:focus-within .bar { opacity: 1; }
    .bar:empty { display: none; }
    @media (hover: none) { .frame.revealed .bar { opacity: 1; } }
    .hint { position: absolute; left: 50%; top: 12px; transform: translateX(-50%); padding: 6px 12px;
            border-radius: 14px; background: rgba(22, 23, 26, 0.8); white-space: nowrap;
            opacity: 0; transition: opacity 0.4s ease; pointer-events: none; }
    .hint.shown { opacity: 1; }
    button.icon, select { font: 13px system-ui, sans-serif; color: #ddd; background: #262930;
                          border: 1px solid #3a3d44; border-radius: 6px; padding: 4px 8px; cursor: pointer; }
    button.icon[aria-pressed="true"], button.hold.held { color: #16171a; background: #ffb347;
                                                         border-color: #ffb347; }
    button.hold { touch-action: none; user-select: none; -webkit-user-select: none; }
    .corner { position: absolute; right: 8px; display: grid; place-items: center; width: 32px;
              height: 32px; padding: 0; border: 0; background: #16171acc; color: white; cursor: pointer; }
    .corner:hover { background: #353840; }
    .corner:focus-visible { outline: 2px solid white; }
    .credits-link { top: 8px; z-index: 2; border-radius: 50%; font: 600 17px Georgia, serif; }
    .maximize { bottom: 8px; border-radius: 6px; }
    .maximize svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 2; }
    .label { max-width: calc(100% - 72px); }
    .status { position: absolute; right: 38px; bottom: 10px; font: 12px ui-monospace, monospace;
              color: #9ad; text-shadow: 0 1px 2px #000; }
    .credits { position: absolute; inset: 6px; z-index: 1; display: flex; flex-direction: column; border-radius: 8px;
               background: rgba(22, 23, 26, 0.97); line-height: 1.45; }
    .credits h3 { margin: 8px 44px 8px 14px; font-size: 14px; }
    .credits > div { overflow: auto; overscroll-behavior: contain; padding: 0 14px 12px;
                     overflow-wrap: anywhere; user-select: text; }
    .credits a { color: #ffb347; }
    .credits pre { white-space: pre-wrap; font-size: 11px; color: #aaa; }
    .bar { max-width: calc(100% - 56px); flex-wrap: wrap; }
    .bar.replay { right: 46px; }
    :host([gallery]) { aspect-ratio: 2; min-height: min(400px, 85vh); min-height: min(400px, 85svh); }
    .frame { container: frame / inline-size; }
    .deck { position: absolute; inset: 0; container: deck / inline-size; }
    .deck .frame { right: 21%; }
    .deck .frame.revealed .message { top: 50%; bottom: auto; pointer-events: none; }
    .frame:not(.revealed) .message { width: max-content; box-sizing: border-box; pointer-events: none; }
    .deck .label { padding: 3px 7px; border-radius: 4px; background: #16171a99; color: white; }
    .frame:not(.revealed) .bar { visibility: hidden; }
    .bar { bottom: 18px; left: 16px; gap: 7px; max-width: calc(100% - 72px);
                 background: none; pointer-events: none; }
    .frame.revealed .bar { opacity: 1; }
    .bar :is(button, select, input, .time) { pointer-events: auto; }
    .bar :is(button, select), .bar.replay .row:first-child {
      background: #191b20eb; color: white; border: 1px solid #ffffff61; border-radius: 8px;
      box-shadow: 0 2px 5px #0005, inset 0 1px #ffffff15; font-weight: 600; }
    .bar :is(button, select) { padding: 6px 10px; min-height: 36px; max-width: 100%; }
    .bar :is(button, select):hover { border-color: white; background: #353840; }
    .bar :focus-visible { outline: 2px solid white; outline-offset: 2px; }
    .bar :is(.playback, button[aria-pressed=true], button.held) {
      background: #ffb347; border-color: #ffcb81; color: #16171a; }
    .bar .playback:hover { background: #ffc56f; }
    .bar button:active { transform: translateY(1px); }
    .bar :is(.playback, .restart)::after { content: ' ' attr(aria-label); }
    .bar.replay .row:first-child { padding: 4px 8px 4px 4px; }
    .bar.replay input { width: 0; }
    .status { top: 42px; bottom: auto; pointer-events: none; }
    .deck[aria-busy=true] .bar { pointer-events: none; opacity: 0.4; }
    .gallery { position: absolute; inset: 0 0 0 79%; display: flex; flex-direction: column;
               gap: 5px; padding: 5px; overflow: auto; }
    .gallery button { position: relative; flex: 1; min-height: 72px; padding: 0; overflow: hidden;
                      border: 0; border-radius: 4px; background: #303338; color: white; cursor: pointer; }
    .gallery img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
    .gallery span { position: absolute; inset: auto 0 0; text-align: left; padding: 24px 9px 8px;
                    background: linear-gradient(transparent, #000c); font: 600 13px system-ui; }
    .gallery button::after { content: ''; position: absolute; inset: 0; border-radius: inherit; }
    .gallery button[aria-pressed=true]::after { box-shadow: inset 0 0 0 3px #ffb347; }
    .gallery button:hover::after, .gallery button:focus-visible::after { border: 2px solid white; }
    @container deck (max-width: 730px) {
      .deck .frame { right: 0; bottom: 92px; }
      .gallery { inset: auto 0 0; flex-direction: row; height: 82px; }
      .gallery button { min-width: 82px; }
      .gallery span { font-size: 11px; padding: 15px 5px 4px; }
      .deck .label { max-width: 48%; }
    }
    @container frame (max-width: 600px) {
      .bar { gap: 5px; bottom: 6px; left: 6px; max-width: calc(100% - 48px); }
      .bar :is(button, select) { font-size: 12px; padding: 4px 6px; min-height: 33px; }
      .bar :is(.playback, .restart) { min-width: 34px; }
      .bar :is(.playback, .restart)::after { content: none; }
      .bar.replay .row { gap: 4px; }
      .bar .time { font-size: 10px; }
      .legend { grid-auto-flow: column; }
    }
    .bar.replay .row { display: flex; gap: 6px; align-items: center; flex: 1 1 100%; flex-wrap: wrap; }
    .bar input[type=range] { flex: 1; min-width: 60px; accent-color: #ffb347; cursor: pointer; }
    .bar button.icon { white-space: nowrap; }
    .bar .time { font: 12px ui-monospace, monospace; color: #ccc; white-space: nowrap; }
    .scale { position: absolute; top: 8px; right: 46px; padding: 5px 8px; border-radius: 5px;
             background: #16171acf; color: white; font-size: 11px; pointer-events: none; }
    .legend { position: absolute; left: 12px; top: 34px; display: grid; gap: 3px 10px;
              padding: 5px 8px; border-radius: 5px; background: #16171acf; color: white; font-size: 12px; pointer-events: none; }
    .legend:empty { display: none; }
    .legend span::before { content: ''; display: inline-block; width: 10px; height: 10px; margin-right: 6px;
                           border-radius: 3px; background: var(--color); }
    .scale::before { content: ''; display: block; height: 4px; margin-bottom: 2px;
      background: linear-gradient(90deg, #296fff, #00ebff, #38fa99, #fff523, #ff830f, #ff2241, #ff30e5); }
    /* Keep the error and retry button visible even in older Android WebViews. */
    @supports not (aspect-ratio: 1) {
      :host { min-height: 220px; }
      .stage, .deck, .frame, .poster, .poster img, .gallery img, .gallery button::after {
        top: 0; right: 0; bottom: 0; left: 0; }
      .gallery { top: 0; right: 0; bottom: 0; left: 79%; }
      .gallery span { right: 0; bottom: 0; left: 0; }
      .credits { top: 6px; right: 6px; bottom: 6px; left: 6px; }
    }
    [hidden] { display: none !important; }
  `;

  const live = new Set();
  let activityClock = 0;

  function makeSlot(scene) {
    if (live.size < MAX_LIVE) {
      return;
    }
    const scenes = [...live].sort(
      (a, b) => Number(a._visible) - Number(b._visible) || a._lastActive - b._lastActive,
    );
    scenes[0].suspend('Paused to make room for another scene.');
  }

  function element(tag, className, parent) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (parent) {
      parent.appendChild(node);
    }
    return node;
  }

  class Scene {
    constructor(host, options) {
      this.host = host;
      this.options = Object.assign({controls: 'minimal'}, options);
      this.src = this.options.src;
      this.info = null;
      this.logs = [];
      this._listeners = {};
      this._runtime = null;
      // The worker a streamed scene simulates in (see _load), the packs it has, the last load it
      // simulates, and whether a worker of its own failed to start here. A scene the page steps,
      // `paused` from the start, simulates where it is drawn: step() steps it at once.
      this._simulation = null;
      this._simulationPacks = new Map();
      this._streamGeneration = 0;
      this._simulationFailed = false;
      this._physicsRates = new Map();
      this._pageSteps = !!this.options.paused;
      this._pending = new Map();
      this._nextId = 1;
      this._sentPacks = new Map();
      this._starting = null;
      // Incremented by every stop, so that a start a stop overtakes gives up.
      this._generation = 0;
      this._started = false;
      // The scene the last start loaded.
      this._startedSrc = null;
      this._visible = false;
      this._lastActive = 0;
      // The scene whose variants menu a variant chosen from it keeps.
      this._variantsOf = null;
      this._targets = [];
      this._targetsTimer = 0;
      this._hinted = false;
      // A replay's controls, and when the scrub bar last followed playback.
      this._replay = null;
      this._scrubbedAt = 0;
      // A replay that does not loop has played to its end: play starts it over.
      this._ended = false;
      // The shot a replay's view resets to: the last one chosen.
      this._homeShot = '';
      this._buildDom();
      this._ready = this._prepare();
    }

    // -- Public API ------------------------------------------------------------------------------

    on(type, listener) {
      (this._listeners[type] = this._listeners[type] || []).push(listener);
      return this;
    }

    off(type, listener) {
      this._listeners[type] = (this._listeners[type] || []).filter(l => l !== listener);
      return this;
    }

    // Loads the scene and runs it; resolves with what the runtime says about it (its loads, bodies,
    // camera, ...). Commands start the scene if it has not started.
    start() {
      if (!this._starting) {
        const generation = this._generation;
        this._starting = this._start().catch(error => {
          if (generation === this._generation) {
            this._stopRuntime();
            this._fail(error);
          }
          throw error;
        });
      }
      return this._starting;
    }

    play() {
      return this._setPaused(false);
    }

    pause() {
      return this._setPaused(true);
    }

    step(steps = 1) {
      return this.command({op: 'step', steps});
    }

    reset() {
      return this.load(this.src);
    }

    async setRate(hz) {
      const result = await this.command({op: 'rate', hz});
      this.options.rate = hz;
      if (this.info) this.info.timeStep = 1 / hz;
      return result;
    }

    async setSpeed(speed) {
      const result = await this.command({op: 'speed', speed});
      this.options.speed = speed;
      return result;
    }

    async setCamera(camera) {
      const result = await this.command(Object.assign({op: 'camera'}, camera));
      const moves = ['target', 'yaw', 'pitch', 'distance'];
      if (moves.some(key => camera && camera[key] !== undefined)) {
        this._cameraMoved();
      }
      return result.camera;
    }

    getCamera() {
      return this.command({op: 'camera'}).then(result => result.camera);
    }

    // Back to the scene's own view: a replay's last chosen shot, or the camera it loaded with.
    _resetView() {
      // Nothing to go back to before the first load.
      if (!this.info) {
        return Promise.resolve();
      }
      if (this._isReplay(this.src) && this.info.shots && this.info.shots.length) {
        return this.setShot(this._homeShot || this.info.shots[0]);
      }
      return this.setCamera(this.info.camera);
    }

    // Applies one of the scene's loads live instead of its script: a magnitude (force, torque, joint
    // effort), or a position [x, y, z] for a pose path. release() puts it back on its script.
    drive(load, value) {
      return this.command({op: 'drive', load, value});
    }

    release(load) {
      return this.command({op: 'release', load});
    }

    // Turns the tuner file's script off, or back on, which replays it from the start. With it off
    // the scene runs on, a load acts only while driven, and the controls offer a button per force,
    // torque or joint effort load to apply while held.
    async setScript(on) {
      const result = await this.command({op: 'script', on});
      if (this.info) {
        this.info.script = result.script;
      }
      this._buildBar();
      return result.script;
    }

    // Draws the scene's render models or collision geometry. Scenes loaded later keep it.
    async setShow(mode) {
      if (mode !== 'render' && mode !== 'collision') {
        throw new Error('Show mode must be render or collision');
      }
      const result = await this.command({op: 'show', mode});
      this.options.show = result.show;
      if (this.info) {
        this.info.show = result.show;
      }
      if (this._showSelect) {
        this._showSelect.value = result.show;
      }
      return result.show;
    }

    // A scene with `script="off"` starts with its tuner file's script off, and one with `show`
    // starts showing that.
    async _applySceneOptions(info) {
      const apply = async command => {
        const result = await this._send({type: 'command', command});
        if (!result.ok) {
          throw new Error(result.error);
        }
        return result;
      };
      if (this.options.script === false && ((info.loads && info.loads.length > 0) || info.hands)) {
        info.script = (await apply({op: 'script', on: false})).script;
      }
      // Pages may still ask for the removed overlay mode: warn once and show the render models.
      if (this.options.show === 'both') {
        console.warn('superdex-scene: show="both" was removed; showing render. ' +
          'Use show="collision" to see what the bodies collide with.');
        this.options.show = 'render';
      }
      if (this.options.show && info.show && this.options.show !== info.show) {
        info.show = (await apply({op: 'show', mode: this.options.show})).show;
      }
      if (this.options.speed) await apply({op: 'speed', speed: this.options.speed});
      if (info.contacts && this.options.contacts) {
        await apply({op: 'contacts', mode: this.options.contacts});
      }
      this._homeShot = info.shot;
    }

    poses() {
      return this.command({op: 'poses'}).then(result => result.bodies);
    }

    // Where a point in the scene is on the canvas, in CSS pixels: {x, y, visible}.
    project(point) {
      return this.command({op: 'project', point});
    }

    // Replays: move playback to a time [s] in the playlist, or to the start of an episode.
    seek(time) {
      this._ended = false;
      return this.command({op: 'seek', time});
    }

    setEpisode(index) {
      this._ended = false;
      return this.command({op: 'episode', index});
    }

    // Replays: the camera follows a shot ('wide', 'close', ...) until the pointer moves it.
    async setShot(name) {
      const result = await this.command({op: 'shot', name});
      if (this.info) {
        this.info.shot = result.shot;
        this._homeShot = result.shot || this._homeShot;
      }
      this._syncReplayBar();
      return result.shot;
    }

    // Replays: shows or hides overlay layers, e.g. {'lab/goals': false}; resolves with every layer.
    async setLayers(layers) {
      const result = await this.command(Object.assign({op: 'layers'}, layers));
      if (this.info) {
        this.info.layers = result.layers;
      }
      for (const button of this._bar.querySelectorAll('button[data-layer]')) {
        const shown = !!result.layers[button.dataset.layer];
        button.setAttribute('aria-pressed', String(shown));
        button.title = (shown ? 'Hide ' : 'Show ') + button.dataset.layer;
      }
      this._syncLegend();
      return result.layers;
    }

    async setVariant(label) {
      const variant = this.variants().find(v => v.label === label);
      if (!variant) {
        throw new Error('no variant ' + label);
      }
      return this.load(variant.src);
    }

    // [{label, src}]: the scene's own label and its variants, from its settings in the bundle. A
    // variant chosen from them keeps them.
    variants() {
      const list = src => {
        const scene = this._bundle && this._bundle.index.scenes[src];
        if (!scene || !scene.view || !scene.view.variants || scene.view.variants.length === 0) {
          return [];
        }
        return [{label: scene.view.label || 'default', src}, ...scene.view.variants];
      };
      const own = list(this.src);
      if (own.length > 0 || !this._variantsOf) {
        return own;
      }
      const group = list(this._variantsOf);
      return group.some(variant => variant.src === this.src) ? group : [];
    }

    // Replaces the scene. `options` can set its rate, loop, camera and scene, as create() does.
    async load(src, options) {
      for (const name of ['rate', 'loop', 'camera', 'scene']) {
        if (options && name in options) {
          this.options[name] = options[name];
        }
      }
      const variants = this.variants();
      this._variantsOf = variants.some(variant => variant.src === src) ? variants[0].src : null;
      // Until the scene has started, start() loads the newest src.
      if (!this._started) {
        this.src = src;
        this._showSceneInfo();
        const info = await this.start();
        // Done, unless the start loaded an older src. A newer load() takes over from this one.
        if (this._startedSrc === src || this.src !== src) {
          return info;
        }
      }
      const check = this._stopGuard();
      await this.start();
      check();
      const info = await this._load(src, check);
      check();
      if (!info.ok) {
        throw new Error(info.error);
      }
      this._targets = [];
      await this._applySceneOptions(info);
      check();
      this.src = src;
      this.info = info;
      this._showSceneInfo();
      this._emit('loaded', info);
      return info;
    }

    async command(command) {
      await this.start();
      const result = await this._send({type: 'command', command});
      if (!result.ok) {
        throw new Error(result.error);
      }
      return result;
    }

    // Stops the scene's runtime, keeping the poster and settings: start() runs it again.
    suspend(message) {
      this._stopRuntime();
      this._setMessage(message || '');
      this._startButton.textContent = 'Resume';
      this._startButton.disabled = false;
    }

    destroy() {
      this._stopRuntime();
      this._intersection.disconnect();
      this._resizeObserver.disconnect();
      document.removeEventListener('visibilitychange', this._onVisibility);
      this._dismissCredits();
      this._setExpanded(false);
      this._root.innerHTML = '';
    }

    // -- Setup ---------------------------------------------------------------------------------

    _buildDom() {
      this._root = this.host.shadowRoot || this.host.attachShadow({mode: 'open'});
      this._root.innerHTML = '';
      element('style', null, this._root).textContent = STYLE;
      this._stage = element('div', 'stage', this._root);
      this._deck = this.options.gallery?.length ? element('div', 'deck', this._stage) : null;
      this._frame = element('div', 'frame', this._deck || this._stage);
      this._frame.tabIndex = 0;
      this._frame.setAttribute('role', 'application');
      this._canvas = element('canvas', null, this._frame);
      this._poster = element('div', 'poster', this._frame);
      this._posterImage = element('img', null, this._poster);
      this._posterImage.hidden = true;
      this._posterImage.alt = '';
      this._startButton = element('button', 'start', this._poster);
      this._startButton.textContent = this.options.startLabel || '\u25B6 Try it live';
      this._startButton.addEventListener('click', () => this.start().catch(() => {}));
      this._loading = element('div', 'loading', this._poster);
      this._loading.hidden = true;
      this._loadingStatus = element('div', null, this._loading);
      this._loadingStatus.setAttribute('role', 'status');
      this._loadingBar = element('progress', null, this._loading);
      this._loadingBar.setAttribute('aria-label', 'Scene loading');
      this._label = element('div', 'label', this._frame);
      this._bar = element('div', 'bar', this._frame);
      this._status = element('div', 'status', this._frame);
      this._status.hidden = !this.options.status;
      this._message = element('div', 'message', this._frame);
      this._message.setAttribute('role', 'status');
      this._hint = element('div', 'hint', this._frame);
      this._hint.textContent = 'Drag objects with one finger \u00B7 turn and zoom with two';
      if (this.options.controls !== 'none') this._buildMaximize();
      this._credits = element('div', 'credits', this._frame);
      this._credits.hidden = true;
      this._creditsButton = element('button', 'corner credits-link', this._frame);
      this._creditsButton.type = 'button';
      this._setCreditsOpen(false);
      this._creditsButton.addEventListener('click', () => this._toggleCredits().catch(() => {}));
      this._outsideCredits = event => {
        const path = event.composedPath();
        if (!path.includes(this._creditsButton) && !path.includes(this._credits)) this._dismissCredits();
      };
      this._stage.addEventListener('keydown', event => {
        if (event.key === 'Escape') this._escape(event);
      });

      this._bindFrame();
      this._bindCanvas();
      this._intersection = new IntersectionObserver(entries => {
        this._visible = entries[entries.length - 1].isIntersecting;
        if (this._visible && this.options.autoplay && this.src && !this._starting) {
          this.start().catch(() => {});
        }
        this._updateRunning();
      });
      this._intersection.observe(this._frame);
      this._resizeObserver = new ResizeObserver(() => this._resize());
      this._resizeObserver.observe(this._frame);
      this._onVisibility = () => this._updateRunning();
      document.addEventListener('visibilitychange', this._onVisibility);
    }

    async _prepare() {
      try {
        this._bundle = await getBundle(this.options.bundle);
        this._showSceneInfo();
      } catch (error) {
        this._fail(error);
      }
    }

    _buildGallery() {
      const rail = element('div', 'gallery', this._deck);
      this._gallery = rail;
      for (const src of new Set([this.options.src, ...this.options.gallery])) {
        const scene = this._bundle.index.scenes[src];
        if (!scene) {
          console.warn('Skipping unpacked gallery scene:', src);
          continue;
        }
        const button = element('button', null, rail);
        button.dataset.src = src;
        const overrides = src === this.options.src ? this.options : {};
        if (overrides.poster || scene.poster) {
          const image = element('img', null, button);
          image.alt = '';
          if (overrides.poster) image.src = overrides.poster;
          else this._bundle.fileURL(scene.poster).then(url => { image.src = url; });
        }
        const label = overrides.label || scene.view?.label || scene.title || src;
        element('span', null, button).textContent = label;
        button.onclick = () => this._switchScene(src, label);
      }
    }

    async _switchScene(src, label) {
      this._dismissCredits();
      if (this._deck.getAttribute('aria-busy') === 'true') return;
      this._deck.setAttribute('aria-busy', 'true');
      this._bar.inert = true;
      this._setMessage('Loading ' + label + '…');
      try {
        if (src === this.src) await this.start();
        else await this.load(src, {rate: undefined});
        this._setMessage('');
      } catch (error) {
        // start() already displayed the startup error and enabled Retry.
        if (this._started) this._setMessage(error.message);
      } finally {
        this._bar.inert = false;
        this._deck.setAttribute('aria-busy', 'false');
      }
    }

    _showSceneInfo() {
      if (!this._bundle || !this.src) {
        return;
      }
      let scene;
      try {
        scene = this._bundle.scene(this.src);
      } catch (error) {
        this._fail(error);
        return;
      }
      if (this._deck) {
        if (!this._gallery) this._buildGallery();
        for (const button of this._gallery.children) {
          button.setAttribute('aria-pressed', String(button.dataset.src === this.src));
        }
      }
      const view = scene.view || {};
      const overrides = !this._deck || this.src === this.options.src ? this.options : {};
      const title = overrides.label ?? ((this._deck && view.label) || scene.title || '');
      this._label.textContent = this.options.controls === 'none' ? '' : title;
      this._frame.setAttribute('aria-label', [title, view.alt].filter(Boolean).join(': ') || 'SuperDex scene');
      const poster = overrides.poster || (scene.poster && new URL(scene.poster, this._bundle.url).href);
      if (poster !== this._posterSource) {
        this._posterSource = poster;
        this._posterImage.hidden = !poster;
        this._posterImage.removeAttribute('src');
        if (poster && this._bundle._inline && scene.poster && !overrides.poster) {
          this._bundle.fileURL(scene.poster).then(url => {
            if (this._posterSource === poster) {
              this._posterImage.src = url;
            }
          });
        } else if (poster) {
          this._posterImage.src = poster;
        }
      }
      this._posterImage.alt = view.alt || '';
      this._buildBar();
    }

    _buildBar() {
      this._bar.innerHTML = '';
      this._frame.querySelector('.scale')?.remove();
      this._frame.querySelector('.legend')?.remove();
      this._bar.classList.remove('replay');
      this._replay = null;
      if (this._isReplay(this.src)) {
        element('div', 'legend', this._frame);
        this._syncLegend();
      }
      if (this.options.controls === 'none') {
        return;
      }
      if (this._isReplay(this.src)) {
        this._buildReplayBar();
        return;
      }
      this._buildPauseButton();
      const reset = element('button', 'icon restart', this._bar);
      reset.textContent = '\u21BA';
      reset.title = 'Restart (R)';
      reset.setAttribute('aria-label', 'Restart');
      reset.addEventListener('click', () => this.reset().catch(() => {}));
      const variants = this.variants();
      if (variants.length > 1) {
        const select = element('select', null, this._bar);
        select.title = 'Variant';
        select.setAttribute('aria-label', 'Variant');
        for (const variant of variants) {
          const option = element('option', null, select);
          option.value = variant.src;
          option.textContent = variant.label;
        }
        select.value = this.src;
        select.addEventListener('change', () => this.load(select.value).catch(() => {}));
      }
      this._buildScriptControls();
      this._buildShowSelect(this._bar);
      if (this.info && this.info.contacts) {
        const select = element('select', null, this._bar);
        select.setAttribute('aria-label', 'Contacts');
        select.title = 'Contact samples: positions, sliding velocities or forces';
        select.add(new Option('Contacts (off)', 'off'));
        select.add(new Option('Positions', 'positions'));
        select.add(new Option('Velocities', 'velocities'));
        select.add(new Option('Forces', 'forces'));
        select.value = this.options.contacts || 'off';
        // Fixed logarithmic scales, per sample.
        const scales = {velocities: '1 µm/s　 1 mm/s　 1 m/s', forces: '10 µN　 10 mN　 10 N'};
        const legend = element('div', 'scale', this._frame);
        const showScale = () => {
          legend.textContent = scales[select.value] || '';
          legend.hidden = !scales[select.value];
        };
        showScale();
        select.onchange = async () => {
          try {
            this.options.contacts = (await this.command({op: 'contacts', mode: select.value})).mode;
            showScale();
          } catch (error) {
            select.value = this.options.contacts || 'off';
            showScale();
            this._setMessage(error.message);
          }
        };
      }
      const lab = this._bundle?.index.scenes[this.src]?.lab;
      if (this.options.controls === 'full' && !this._isBuiltIn(this.src) && (!lab || lab.physicsRates)) {
        const select = element('select', null, this._bar);
        select.title = lab ? 'Physics rate (restarts the policy)' : 'Physics rate';
        select.setAttribute('aria-label', 'Physics rate');
        let rate = lab ? this._sceneSpec(this.src).physicsHz :
          this.info ? Math.round(1 / this.info.timeStep) : this.options.rate || 0;
        const rates = lab ? lab.physicsRates : [60, 120, 240, 480, rate];
        for (const hz of [...new Set(rates.filter(Boolean))].sort((a, b) => a - b)) {
          select.add(new Option(hz + ' Hz physics', hz));
        }
        select.value = rate;
        select.onchange = async () => {
          const src = this.src;
          const hz = Number(select.value);
          select.disabled = true;
          try {
            if (lab) {
              this._physicsRates.set(src, hz);
              await this.reset();
            } else {
              await this.setRate(hz);
            }
            rate = hz;
          } catch (error) {
            if (lab) this._physicsRates.set(src, rate);
            select.value = rate;
            this._setMessage(error.message);
          } finally {
            select.disabled = false;
          }
        };
      }
    }

    // What the scene draws (see setShow), for a scene that says.
    _buildShowSelect(parent) {
      this._showSelect = null;
      if (!this.info || !this.info.show) {
        return;
      }
      const select = element('select', null, parent);
      select.title = 'Show';
      select.setAttribute('aria-label', 'Show');
      for (const [mode, label] of [['render', 'Render'], ['collision', 'Collision']]) {
        const option = element('option', null, select);
        option.value = mode;
        option.textContent = label;
      }
      select.value = this.info.show;
      select.addEventListener('change', () => this.setShow(select.value).catch(() => {}));
      this._showSelect = select;
    }

    // A replay's controls: play and pause, a scrub bar with the time, and once it runs, its episodes,
    // shots and layers (from the runtime's description of it).
    _buildReplayBar() {
      this._bar.classList.add('replay');
      const playback = element('div', 'row', this._bar);
      this._buildPauseButton(playback);
      const info = this.info && this.info.duration !== undefined ? this.info : null;
      const scene = this._bundle && this._bundle.index.scenes[this.src];
      const duration = info ? info.duration : (scene && scene.duration) || 0;
      const scrub = element('input', null, playback);
      Object.assign(scrub, {type: 'range', min: 0, max: duration, step: 0.01, value: 0});
      scrub.title = 'Scrub';
      scrub.setAttribute('aria-label', 'Playback time');
      scrub.disabled = !info;
      const time = element('span', 'time', playback);
      const choices = element('div', 'row', this._bar);
      const replay = {scrub, time, duration, episode: null, shot: null, dragging: false, seeking: null};
      this._replay = replay;
      // A seek at a time: the newest position wins while one is on its way.
      const seek = () => {
        if (replay.seeking) {
          replay.again = true;
          return;
        }
        replay.again = false;
        replay.seeking = this.seek(Number(scrub.value))
          .catch(() => {})
          .finally(() => {
            replay.seeking = null;
            if (replay.again) {
              seek();
            }
          });
      };
      scrub.addEventListener('input', () => {
        replay.dragging = true;
        this._showReplayTime(Number(scrub.value));
        seek();
      });
      scrub.addEventListener('change', () => (replay.dragging = false));
      if (info && info.episodes.length > 1) {
        const select = element('select', null, choices);
        select.title = 'Episode';
        select.setAttribute('aria-label', 'Episode');
        info.episodes.forEach((episode, i) => {
          const option = element('option', null, select);
          option.value = i;
          option.textContent = 'Episode ' + (i + 1) + (episode.outcome ? ' \u00B7 ' + episode.outcome : '');
        });
        select.addEventListener('change', () => this.setEpisode(Number(select.value)).catch(() => {}));
        replay.episode = select;
      }
      if (info && info.shots.length > 0) {
        const select = element('select', null, choices);
        select.title = 'Camera shot';
        select.setAttribute('aria-label', 'Camera shot');
        for (const name of info.shots) {
          element('option', null, select).textContent = name;
        }
        const free = element('option', null, select);
        free.value = '';
        free.textContent = 'orbit';
        free.disabled = true;
        select.addEventListener('change', () => this.setShot(select.value).catch(() => {}));
        replay.shot = select;
      }
      // A toggle per overlay layer, named by its last path segment ("lab/goals": "goals").
      for (const [name, shown] of Object.entries((info && info.layers) || {})) {
        const button = element('button', 'icon', choices);
        button.textContent = name.split('/').pop();
        button.dataset.layer = name;
        button.setAttribute('aria-pressed', String(shown));
        button.title = (shown ? 'Hide ' : 'Show ') + name;
        button.addEventListener('click', () =>
          this.setLayers({[name]: button.getAttribute('aria-pressed') !== 'true'}).catch(() => {}));
      }
      this._buildShowSelect(choices);
      if (!choices.firstChild) {
        choices.remove();
      }
      this._syncReplayBar();
    }

    // What the see-through copies that show are.
    _syncLegend() {
      const legend = this._frame.querySelector('.legend');
      if (!legend) {
        return;
      }
      const {legend: entries = [], layers} = this.info || {};
      const shown = entries.filter(entry => layers[entry.layer]);
      if (shown.length === 2) {
        shown.push({text: 'both the same', color: 'rgb(60, 190, 195)'});
      }
      legend.replaceChildren(...shown.map(({text, color}) => {
        const entry = element('span');
        entry.textContent = text;
        entry.style.setProperty('--color', color);
        return entry;
      }));
    }

    // The replay's controls follow playback: the time, its episode and the shot.
    _syncReplayBar(simTime) {
      const replay = this._replay;
      if (!replay) {
        return;
      }
      if (simTime !== undefined && !replay.dragging && !replay.seeking) {
        replay.scrub.value = simTime;
      }
      const t = Number(replay.scrub.value);
      this._showReplayTime(t);
      if (replay.episode && this.info) {
        const episodes = this.info.episodes;
        let index = 0;
        while (index + 1 < episodes.length && episodes[index + 1].start <= t + 1e-6) {
          ++index;
        }
        if (Number(replay.episode.value) !== index) {
          replay.episode.value = index;
        }
      }
      if (replay.shot && this.info) {
        replay.shot.value = this.info.shot || '';
      }
    }

    _showReplayTime(t) {
      this._replay.time.textContent = t.toFixed(1) + ' / ' + this._replay.duration.toFixed(1) + ' s';
    }

    // The pointer moved a replay's camera: it no longer follows a shot.
    _cameraMoved() {
      if (this._replay && this.info && this.info.shot) {
        this.info.shot = '';
        this._syncReplayBar();
      }
    }

    _buildPauseButton(parent = this._bar) {
      const pause = element('button', 'icon playback', parent);
      pause.textContent = this.options.paused ? '\u25B6' : '\u275A\u275A';
      pause.title = 'Play or pause (space)';
      pause.setAttribute('aria-label', this.options.paused ? 'Play' : 'Pause');
      pause.addEventListener('click', () => this._togglePause().catch(() => {}));
      this._pauseButton = pause;
      if (this.options.controls === 'full') {
        const speed = element('select', null, parent);
        speed.title = 'Playback speed';
        speed.setAttribute('aria-label', speed.title);
        for (const value of [0.1, 0.25, 0.5, 1, 1.5, 2]) {
          speed.add(new Option(value + '×', value));
        }
        speed.value = this.options.speed || 1;
        speed.onchange = () => this.setSpeed(Number(speed.value)).catch(error => {
          speed.value = this.options.speed || 1;
          this._setMessage(error.message);
        });
      }
    }

    // A switch for the tuner file's script, or its hands' motion, and with it off a hold button
    // per load it can drive with a magnitude.
    _buildScriptControls() {
      const loads = (this.info && this.info.loads) || [];
      if (loads.length === 0 && !(this.info && this.info.hands)) {
        return;
      }
      const on = this.info.script !== false;
      const script = element('button', 'icon', this._bar);
      script.textContent = on ? 'Script on' : 'Script off';
      script.setAttribute('aria-pressed', String(on));
      script.title = on
        ? 'Turn the script off to play by hand'
        : 'Turn the script back on and replay it';
      script.addEventListener('click', () => this.setScript(!on).catch(() => {}));
      if (on) {
        return;
      }
      for (const load of loads) {
        // Pose paths and controller inputs play only as scripted.
        if (load.type === 'PosePath' || load.type === 'ControllerInput' || !load.magnitude) {
          continue;
        }
        const hold = element('button', 'icon hold', this._bar);
        hold.textContent = load.name;
        hold.title = 'Hold to apply ' + load.name;
        // Held while the pointer is down, wherever it goes, or while Enter or Space is.
        const press = () => {
          if (!hold.classList.contains('held')) {
            hold.classList.add('held');
            this.drive(load.name, load.magnitude).catch(() => {});
          }
        };
        const release = () => {
          window.removeEventListener('pointerup', release);
          window.removeEventListener('pointercancel', release);
          if (hold.classList.contains('held')) {
            hold.classList.remove('held');
            // A suspended scene has nothing to release, and must not start again for it.
            if (this._started) {
              this.release(load.name).catch(() => {});
            }
          }
        };
        hold.addEventListener('pointerdown', event => {
          event.preventDefault();
          press();
          window.addEventListener('pointerup', release);
          window.addEventListener('pointercancel', release);
        });
        const isKey = event => event.key === 'Enter' || event.key === ' ';
        hold.addEventListener('keydown', event => {
          if (isKey(event)) {
            event.preventDefault();
            press();
          }
        });
        hold.addEventListener('keyup', event => {
          if (isKey(event)) {
            release();
          }
        });
        hold.addEventListener('blur', release);
      }
    }

    // The pause button and Space follow pause() and play() from the page too.
    async _setPaused(paused) {
      if (!paused && this._ended && this._isReplay(this.src)) {
        await this.seek(0);
      }
      const result = await this.command({op: paused ? 'pause' : 'play'});
      this.options.paused = paused;
      if (this._pauseButton) {
        this._pauseButton.textContent = paused ? '\u25B6' : '\u275A\u275A';
        this._pauseButton.setAttribute('aria-label', paused ? 'Play' : 'Pause');
      }
      return result;
    }

    _togglePause() {
      return this._setPaused(!this.options.paused);
    }

    _bindFrame() {
      // With focus: arrows turn the camera, Shift+arrows pan it, Home resets the view.
      const arrows = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
      this._frame.addEventListener('keydown', event => {
        // The browser keeps its own shortcuts (Alt+Left, Ctrl+R, ...).
        if (event.target !== this._frame || !this._runtime || event.altKey || event.ctrlKey ||
            event.metaKey) {
          return;
        }
        const arrow = arrows[event.key];
        if (event.key === ' ' && this._pauseButton) {
          event.preventDefault();
          this._togglePause().catch(() => {});
        } else if (arrow) {
          event.preventDefault();
          const [dx, dy] = arrow.map(a => a * KEY_STEP);
          this._post(event.shiftKey ? {type: 'pan', dx, dy} : {type: 'orbit', dx, dy, zoom: 1});
          this._cameraMoved();
        } else if (event.key === 'Home') {
          event.preventDefault();
          this._resetView().catch(() => {});
        } else if (event.key === 'r' || event.key === 'R') {
          // A replay starts playback over; another scene restarts.
          (this._isReplay(this.src) ? this.seek(0) : this.reset()).catch(() => {});
        }
      });
    }

    // Mouse and pen: drag a body to pull it, drag elsewhere to orbit; right-, middle- or Shift-drag
    // pans; double-click resets the view; the wheel zooms once the scene has focus (or with Ctrl),
    // otherwise it scrolls the page. Touch: one finger on a body grabs it, elsewhere it scrolls the
    // page; two fingers turn and zoom the camera; a double tap and a long press do what the browser
    // does. The canvas is new for each runtime.
    _bindCanvas() {
      const canvas = this._canvas;
      const point = event => {
        const rect = canvas.getBoundingClientRect();
        return {x: event.clientX - rect.left, y: event.clientY - rect.top};
      };
      let dragging = false;
      let panning = null; // where a pan drag was last
      let pointerType = 'mouse'; // the last pointer down's
      canvas.addEventListener('contextmenu', event => {
        if (pointerType !== 'touch') {
          event.preventDefault();
        }
      });
      canvas.addEventListener('dblclick', () => {
        if (pointerType !== 'touch') {
          this._resetView().catch(() => {});
        }
      });
      canvas.addEventListener('pointerdown', event => {
        pointerType = event.pointerType;
        if (event.pointerType === 'touch') {
          return;
        }
        this._lastActive = ++activityClock;
        this._frame.focus({preventScroll: true});
        canvas.setPointerCapture(event.pointerId);
        if (event.button === 1 || event.button === 2 || (event.button === 0 && event.shiftKey)) {
          event.preventDefault(); // no autoscroll on the middle button
          panning = point(event);
          return;
        }
        dragging = true;
        this._post(Object.assign({type: 'pointer', kind: 0}, point(event)));
      });
      canvas.addEventListener('pointermove', event => {
        if (panning) {
          const at = point(event);
          this._post({type: 'pan', dx: at.x - panning.x, dy: at.y - panning.y});
          panning = at;
          this._cameraMoved();
        } else if (dragging) {
          this._post(Object.assign({type: 'pointer', kind: 1}, point(event)));
          this._cameraMoved();
        }
      });
      const up = event => {
        panning = null;
        if (dragging) {
          dragging = false;
          this._post(Object.assign({type: 'pointer', kind: 2}, point(event)));
        }
      };
      canvas.addEventListener('pointerup', up);
      canvas.addEventListener('pointercancel', up);
      canvas.addEventListener(
        'wheel',
        event => {
          if (this._root.activeElement === this._frame || event.ctrlKey) {
            event.preventDefault();
            this._post({type: 'wheel', deltaY: event.deltaY});
            this._cameraMoved();
          }
        },
        {passive: false},
      );

      // The page decides whether a finger grabs before the runtime sees it, from where the bodies
      // were on screen a moment ago: preventing the default stops the page from scrolling.
      let mode = null; // 'grab', 'camera' or null (the page scrolls)
      let grabbed = null;
      let last = null;
      const twoFingers = touches => {
        const a = point(touches[0]);
        const b = point(touches[1]);
        return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, spread: Math.hypot(a.x - b.x, a.y - b.y)};
      };
      const release = () => {
        if (mode === 'grab') {
          this._post({type: 'touch', kind: 2, x: 0, y: 0, radius: 0});
        }
        mode = null;
        grabbed = null;
      };
      canvas.addEventListener(
        'touchstart',
        event => {
          this._lastActive = ++activityClock;
          this._hint.classList.remove('shown');
          if (event.touches.length >= 2) {
            event.preventDefault();
            release();
            mode = 'camera';
            last = twoFingers(event.touches);
            return;
          }
          const touch = event.changedTouches[0];
          const at = point(touch);
          if (this._isGrabTarget(at)) {
            event.preventDefault();
            mode = 'grab';
            grabbed = touch.identifier;
            this._post(Object.assign({type: 'touch', kind: 0, radius: TOUCH_RADIUS}, at));
          }
        },
        {passive: false},
      );
      canvas.addEventListener(
        'touchmove',
        event => {
          if (mode === 'grab') {
            event.preventDefault();
            const touch = [...event.touches].find(t => t.identifier === grabbed);
            if (touch) {
              this._post(Object.assign({type: 'touch', kind: 1, radius: 0}, point(touch)));
            }
          } else if (mode === 'camera') {
            event.preventDefault();
            if (event.touches.length >= 2) {
              const now = twoFingers(event.touches);
              const zoom = last.spread > 0 ? now.spread / last.spread : 1;
              this._post({type: 'orbit', dx: now.x - last.x, dy: now.y - last.y, zoom});
              last = now;
              this._cameraMoved();
            }
          }
        },
        {passive: false},
      );
      const end = event => {
        if (mode === 'grab' && ![...event.touches].some(t => t.identifier === grabbed)) {
          release();
        } else if (mode === 'camera' && event.touches.length === 0) {
          mode = null;
        }
      };
      canvas.addEventListener('touchend', end);
      canvas.addEventListener('touchcancel', end);
    }

    _isGrabTarget(at) {
      return this._targets.some(
        ([x0, y0, x1, y1]) =>
          at.x >= x0 - TOUCH_RADIUS && at.x <= x1 + TOUCH_RADIUS &&
          at.y >= y0 - TOUCH_RADIUS && at.y <= y1 + TOUCH_RADIUS,
      );
    }

    // On touch devices, where the grabbable bodies are on screen, refreshed while the scene runs.
    _trackTargets() {
      if (!TOUCH || this._targetsTimer) {
        return;
      }
      let pending = false;
      this._targetsTimer = setInterval(() => {
        if (pending || !this._started || !this._visible) {
          return;
        }
        pending = true;
        this._send({type: 'command', command: {op: 'targets'}})
          .then(result => (this._targets = result.regions || []))
          .catch(() => {})
          .finally(() => (pending = false));
      }, TARGETS_PERIOD);
    }

    // -- Running -------------------------------------------------------------------------------

    _stopGuard() {
      const generation = this._generation;
      return () => {
        if (generation !== this._generation) {
          throw new Error('the scene stopped');
        }
      };
    }

    async _start() {
      const check = this._stopGuard();
      this._setLoading('Loading web runtime…');
      this._setMessage('');
      await this._ready;
      check();
      if (!this._bundle) {
        // It failed to load: try again.
        this._bundle = await getBundle(this.options.bundle);
        this._showSceneInfo();
      }
      check();
      makeSlot(this);
      live.add(this);
      this._lastActive = ++activityClock;
      this._startButton.disabled = true;
      const runtime = await this._bundle.runtime();
      check();
      await this._startRuntime(runtime, check);
      this._resize();
      // load() can change the scene while this one loads.
      let src;
      let result;
      do {
        src = this.src;
        result = await this._load(src, check, text => this._setLoading(text));
        check();
        if (!result.ok) {
          throw new Error(result.error);
        }
      } while (this.src !== src);
      this._startedSrc = src;
      await this._applySceneOptions(result);
      check();
      this.info = result;
      if (this.options.paused) {
        await this._send({type: 'command', command: {op: 'pause'}});
        check();
      }
      this._started = true;
      if (!this._frame.classList.contains('revealed')) this._setLoading('Reticulating splines…');
      this._buildBar();
      this._updateRunning();
      this._trackTargets();
      this._emit('loaded', result);
      return result;
    }

    async _startRuntime(runtime, check) {
      const fresh = this._canvas.cloneNode();
      this._canvas.replaceWith(fresh);
      this._canvas = fresh;
      this._bindCanvas();
      const size = this._canvasSize();
      fresh.width = size.width;
      fresh.height = size.height;
      let canvas = fresh;
      let transfer = [];
      let port;
      if (workersCanDraw() && this.options.worker !== false) {
        port = createWorker();
        canvas = fresh.transferControlToOffscreen();
        transfer = [canvas];
      } else {
        await loadGlueOnPage(runtime.glueURL);
        check();
        port = createPageHost();
      }
      this._runtime = port;
      this._runtimeCode = runtime;
      this._sentPacks = new Map();
      // A stopped runtime's last messages go nowhere.
      port.onmessage = event => this._runtime === port && this._onMessage(event.data);
      port.onerror = event =>
        this._runtime === port && this._runtimeFailed(new Error(event.message || 'the runtime failed'));
      await this._send(
        {type: 'init', canvas, module: runtime.module, glueURL: runtime.glueURL},
        transfer,
      );
      this._emit('ready', {worker: transfer.length > 0});
    }

    _stopRuntime() {
      ++this._generation;
      clearInterval(this._targetsTimer);
      this._targetsTimer = 0;
      this._targets = [];
      if (this._runtime) {
        this._runtime.terminate();
        this._runtime = null;
      }
      this._stopSimulation();
      for (const {reject} of this._pending.values()) {
        reject(new Error('the scene stopped'));
      }
      this._pending.clear();
      live.delete(this);
      this._starting = null;
      this._started = false;
      this._frame.classList.remove('revealed');
      this._setLoading('');
    }

    // A page can hide the packed backdrop, but cannot fetch a different room from the assets tree.
    _usesBackdrop(scene) {
      return !!scene.background && this.options.scene !== 'none';
    }

    _sceneSpec(src) {
      if (this._isBuiltIn(src)) {
        return src;
      }
      // The page's options win over the scene's settings in the bundle.
      const scene = (this._bundle && this._bundle.index.scenes[src]) || {};
      if (scene.replay) {
        const spec = {replay: scene.replay};
        const loop = this.options.loop !== undefined ? this.options.loop : (scene.view || {}).loop;
        if (loop === false) {
          spec.loop = false;
        }
        // The render-only room the replay was exported in: "auto" (the default) or "none".
        const room = this.options.scene ?? (scene.view || {}).scene;
        if (room && room !== 'auto') {
          spec.scene = room;
        }
        return spec;
      }
      const spec = scene.lab
        ? {lab: '/assets/' + src, policy: scene.lab.policy, variant: scene.lab.variant}
        : {file: '/assets/' + src};
      if (scene.lab) spec.scene = 'none';
      if (this._usesBackdrop(scene)) {
        spec.backdrop = scene.backdrop;
        spec.backdropAnchor = scene.backdropAnchor;
      }
      const camera = this.options.camera || scene.camera;
      if (camera) {
        spec.camera = camera;
      }
      if (scene.lab) {
        if (scene.lab.recordContacts) spec.recordContacts = true;
        if (scene.lab.selfContacts) spec.selfContacts = true;
        if (scene.lab.failureHoldS) spec.failureHoldS = scene.lab.failureHoldS;
        if (scene.lab.physicsRates) {
          spec.physicsHz = this._physicsRates.get(src) || scene.lab.physicsRates[0];
        }
        return spec;
      }
      const rate = this.options.rate || (scene.view || {}).rate;
      if (rate) {
        spec.rate = Number(rate);
      }
      const loop = this.options.loop !== undefined ? this.options.loop : (scene.view || {}).loop;
      if (loop !== undefined) {
        spec.loop = loop;
      }
      if (this.options.unstable_overrides) {
        spec.overrides = this.options.unstable_overrides;
      }
      return spec;
    }

    _isBuiltIn(src) {
      const scene = this._bundle && this._bundle.index.scenes[src];
      return !!(scene && scene.builtIn);
    }

    _isReplay(src) {
      const scene = this._bundle && this._bundle.index.scenes[src];
      return !!(scene && scene.replay);
    }

    // Loads `src` into the runtime: its packs first, and for a scene that streams, its simulation in
    // the simulation's worker, whose description the runtime then draws it with. Resolves with the
    // runtime's result.
    async _load(src, check, loading = () => {}) {
      const spec = this._sceneSpec(src);
      loading('Loading scene assets…');
      if (this._streams(src)) {
        try {
          await this._startSimulation(check);
        } catch (error) {
          check();
          // Where a second worker cannot run (a Content-Security-Policy, memory), the scene
          // simulates where it is drawn.
          console.warn('superdex-scene: simulating where the scene is drawn: ' + error.message);
          this._stopSimulation();
          this._simulationFailed = true;
        }
      }
      if (!this._streams(src)) {
        // Keep the live scene running if the replacement's assets fail to load.
        await this._sendPacks(src, check);
        check();
        this._stopSimulation();
        loading(this._isReplay(src) ? 'Preparing replay…' : 'Preparing scene…');
        return this._send({type: 'command', command: {op: 'load', scene: spec}});
      }
      await Promise.all([this._sendPacks(src, check), this._sendPacks(src, check, this._simulation)]);
      check();
      loading('Preparing simulation…');
      const generation = ++this._streamGeneration;
      const simulated = await this._send({type: 'simulate', scene: spec, generation}, [], this._simulation);
      check();
      if (!simulated.result.ok) {
        return simulated.result;
      }
      loading('Reticulating splines…');
      return this._send({
        type: 'streamLoad',
        generation,
        description: simulated.description,
        frames: simulated.frames,
        command: {op: 'load', scene: Object.assign({stream: true}, spec)},
      });
    }

    // Whether `src` simulates in a worker of its own: a tuner file, prefab or lab, unless the scene
    // says `sim-worker="off"`, the page steps it, or a worker of its own failed to start.
    _streams(src) {
      return this.options.simWorker !== false && !this._pageSteps && !this._simulationFailed &&
        !this._isBuiltIn(src) && !this._isReplay(src);
    }

    // The simulation's worker, once a scene streams, with a port to the runtime's.
    async _startSimulation(check) {
      if (this._simulation) {
        return;
      }
      const worker = createWorker();
      this._simulation = worker;
      this._simulationPacks = new Map();
      worker.onmessage = event => {
        if (this._simulation !== worker) {
          return;
        }
        const message = event.data;
        if (message.type === 'log') {
          message.text = '[sim] ' + message.text;
        }
        this._onMessage(message);
      };
      // A worker that fails to start fails the start; once it runs, its failure is the scene's.
      const failed = new Promise((resolve, reject) => {
        worker.onerror = event => reject(new Error(event.message || 'the simulation failed'));
      });
      await Promise.race([
        this._send(
          {type: 'init', simulation: true, module: this._runtimeCode.module, glueURL: this._runtimeCode.glueURL},
          [],
          worker,
        ),
        failed,
      ]);
      check();
      worker.onerror = event =>
        this._simulation === worker && this._runtimeFailed(new Error(event.message || 'the simulation failed'));
      const channel = new MessageChannel();
      await this._send({type: 'stream', port: channel.port1}, [channel.port1], worker);
      await this._send({type: 'stream', port: channel.port2}, [channel.port2]);
    }

    _stopSimulation() {
      if (this._simulation) {
        this._simulation.terminate();
        this._simulation = null;
      }
    }

    // `check` throws if the scene stopped while its packs were fetched.
    async _sendPacks(src, check, port = this._runtime) {
      check();
      const simulation = port === this._simulation;
      const scene = this._bundle.scene(src);
      // Only bundles with disjoint inputs opt in. A replay or a single worker needs
      // whole packs, even if a previous streamed scene mounted just the visuals.
      const extensions = this._bundle.index.streamedRenderExtensions || [];
      const split = extensions.length > 0 && this._streams(src);
      const sent = simulation ? this._simulationPacks : this._sentPacks;
      const keys = this._bundle.packKeys(src, !simulation && this._usesBackdrop(scene))
        .filter(key => split ? !sent.has(key) : sent.get(key) !== 'full');
      if (!keys.length) return;
      const packs = await Promise.all(keys.map(key => this._bundle.pack(key)));
      check();
      const files = [];
      const partial = new Set();
      for (const [i, pack] of packs.entries()) {
        const key = keys[i];
        const upgrade = sent.get(key) === 'partial';
        for (const [path, bytes] of pack) {
          if (split || upgrade) {
            const lower = path.toLowerCase();
            const visual = extensions.some(ext => lower.endsWith(ext.toLowerCase()));
            const forWorker = simulation ? !visual : visual;
            if (split && !forWorker) {
              partial.add(key);
              continue;
            }
            if (upgrade && forWorker) continue; // Already mounted during streaming.
          }
          // Transfer only this file's copy, never the pack shared with other players.
          files.push([path, bytes.slice()]);
        }
      }
      if (files.length) {
        await this._send({type: 'files', files}, files.map(([, bytes]) => bytes.buffer), port);
      }
      for (const key of keys) {
        if (sent.get(key) !== 'full') sent.set(key, partial.has(key) ? 'partial' : 'full');
      }
    }

    _send(message, transfer, port = this._runtime) {
      if (!port) {
        return Promise.reject(new Error('the scene is not running'));
      }
      const id = this._nextId++;
      return new Promise((resolve, reject) => {
        this._pending.set(id, {resolve, reject});
        port.postMessage(Object.assign({id}, message), transfer || []);
      });
    }

    _post(message) {
      if (this._runtime) {
        this._runtime.postMessage(message);
      }
    }

    _onMessage(message) {
      switch (message.type) {
        case 'result': {
          const pending = this._pending.get(message.id);
          this._pending.delete(message.id);
          if (pending) {
            pending.resolve(message.result);
          }
          break;
        }
        case 'error': {
          const pending = this._pending.get(message.id);
          this._pending.delete(message.id);
          if (pending) {
            pending.reject(new Error(message.message));
          } else {
            this._runtimeFailed(new Error(message.message));
          }
          break;
        }
        case 'event':
          if (message.event.type === 'ended' && this._isReplay(this.src)) {
            // The play button now starts it over (a tuner scene's script ending is not its end).
            this._ended = true;
            this._setPaused(true).catch(() => {});
          }
          if (message.event.type === 'revealed') {
            this._frame.classList.add('revealed');
            this._setLoading('');
            if (TOUCH && !this._hinted) {
              this._hinted = true;
              this._hint.classList.add('shown');
              setTimeout(() => this._hint.classList.remove('shown'), 4000);
            }
          }
          this._emit(message.event.type, message.event);
          break;
        case 'frame':
          if (this._replay && performance.now() - this._scrubbedAt > SCRUB_PERIOD) {
            this._scrubbedAt = performance.now();
            this._syncReplayBar(message.simTime);
          }
          this._emit('frame', {simTime: message.simTime});
          break;
        case 'status':
          this._status.textContent =
            'sim ' + message.status.simTime.toFixed(1) + ' s \u00B7 ' + Math.round(message.status.rate) +
            ' Hz \u00B7 ' + message.status.realTime.toFixed(2) + '\u00D7 real time';
          this._emit('status', message.status);
          break;
        case 'log':
          this.logs.push(message.text);
          if (this.logs.length > 200) {
            this.logs.shift();
          }
          this._emit('log', message);
          break;
        case 'cubePlanProgress': {
          if (this._loading.hidden) break;
          const label = ['Cube solver: turn distances', 'Cube solver: move distances',
            'Cube solver: hand positions'][message.table];
          if (label) this._setLoading(label, message.visited, message.total);
          break;
        }
        case 'contextlost':
          this.suspend('The browser took back this scene\u2019s graphics. Resume to run it again.');
          this._emit('contextlost', {});
          break;
      }
    }

    _canvasSize() {
      const rect = this._frame.getBoundingClientRect();
      const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
      return {
        width: Math.max(1, Math.round(rect.width * ratio)),
        height: Math.max(1, Math.round(rect.height * ratio)),
        cssWidth: Math.max(1, rect.width),
        cssHeight: Math.max(1, rect.height),
      };
    }

    _resize() {
      if (this._runtime) {
        this._post(Object.assign({type: 'resize'}, this._canvasSize()));
      }
    }

    _updateRunning() {
      this._post({
        type: 'running',
        value: this._started && this._visible && document.visibilityState !== 'hidden',
      });
    }

    _setLoading(text, visited, total) {
      this._loading.hidden = !text;
      if (this._loadingStatus.textContent !== text) this._loadingStatus.textContent = text;
      if (total > 0) {
        this._loadingBar.max = total;
        this._loadingBar.value = visited;
      } else {
        this._loadingBar.removeAttribute('value');
      }
      this._startButton.hidden = !!text || this._frame.classList.contains('revealed');
    }

    _setMessage(text) {
      this._message.textContent = text;
    }

    // The runtime failed on its own, as in an abort: stopped, so that Retry starts a new one.
    _runtimeFailed(error) {
      this._stopRuntime();
      this._fail(error);
    }

    _fail(error) {
      const reason = String((error && error.message) || error);
      const text = window.WebAssembly && error instanceof WebAssembly.CompileError
        ? 'WebAssembly failed. Try an up-to-date browser.'
        : reason;
      this._setMessage('Could not run this scene: ' + text);
      this._startButton.disabled = false;
      this._startButton.textContent = 'Retry';
      this._emit('error', {message: reason});
    }

    _emit(type, detail) {
      for (const listener of this._listeners[type] || []) {
        try {
          listener(detail);
        } catch (error) {
          console.error(error);
        }
      }
      this.host.dispatchEvent(new CustomEvent('superdex-' + type, {detail, bubbles: true}));
    }

    _buildMaximize() {
      // Keep the canvas and gallery mounted. In an iframe that disallows fullscreen,
      // a top-layer popover can still fill the iframe without clipping to the article.
      const stage = this._stage;
      if (!document.fullscreenEnabled && !stage.showPopover) return;
      const button = this._maximizeButton = element('button', 'corner maximize', this._frame);
      button.type = 'button';
      const update = this._updateMaximize = () => {
        const large = this._root.fullscreenElement === stage || stage.classList.contains('expanded');
        button.title = large ? 'Restore' : 'Maximize';
        button.setAttribute('aria-label', button.title);
        const corners = large
          ? 'M3 8h5V3 M16 3v5h5 M21 16h-5v5 M8 21v-5H3'
          : 'M3 8V3h5 M16 3h5v5 M21 16v5h-5 M8 21H3v-5';
        button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${corners}"/></svg>`;
      };
      update();
      stage.addEventListener('fullscreenchange', update);
      this._onExpandedKey = event => {
        if (event.key !== 'Escape') return;
        // Outer handlers, such as a dialog the page shows the player in, don't also close.
        event.stopPropagation();
        this._escape(event);
      };
      button.addEventListener('click', async () => {
        if (this._root.fullscreenElement === stage) {
          await document.exitFullscreen();
          return;
        }
        if (stage.classList.contains('expanded')) {
          this._setExpanded(false);
        } else {
          if (document.fullscreenEnabled) {
            try {
              await stage.requestFullscreen();
              return;
            } catch {
              // The embedding browser can decline a fullscreen request.
            }
          }
          if (!stage.isConnected || !stage.showPopover) return;
          if (this._root.fullscreenElement === stage) return;
          this._setExpanded(true);
        }
        button.focus({preventScroll: true});
      });
    }

    // Unlike fullscreen, the popover leaves the page behind it focusable, so it's made inert the
    // way a modal dialog's is, and Escape restores the player wherever focus is.
    _setExpanded(on) {
      const stage = this._stage;
      if (on === stage.classList.contains('expanded')) return;
      if (on) {
        stage.popover = 'manual';
        try {
          stage.showPopover();
        } catch {
          stage.removeAttribute('popover');
          return;
        }
        if (!stage.matches(':popover-open')) {
          stage.removeAttribute('popover');
          return;
        }
        stage.classList.add('expanded');
        this._inert = [];
        // A page can remove or move the player without destroy(), which hides the popover silently.
        this._removal = new MutationObserver(
          () => (stage.isConnected && stage.matches(':popover-open')) || this._setExpanded(false));
        // Up the flat tree: a slotted player's siblings are its slot's other elements. A closed
        // shadow root hides its slots, so that component's own controls stay reachable.
        for (let node = this.host; ; ) {
          const slot = node.assignedSlot;
          const parent = slot || node.parentNode;
          if (!parent) break;
          const siblings = slot ? slot.assignedElements() : parent.children;
          for (const sibling of siblings) {
            if (sibling !== node && !sibling.inert) {
              sibling.inert = true;
              this._inert.push(sibling);
            }
          }
          if (parent instanceof ShadowRoot || parent instanceof Document) {
            this._removal.observe(parent, {childList: true, subtree: true});
          }
          node = parent instanceof ShadowRoot ? parent.host : parent;
        }
        window.addEventListener('keydown', this._onExpandedKey, true);
      } else {
        // Release the page first, so it can't stay inert if hiding the popover throws.
        for (const node of this._inert) node.inert = false;
        this._inert = [];
        this._removal.disconnect();
        window.removeEventListener('keydown', this._onExpandedKey, true);
        stage.classList.remove('expanded');
        if (stage.isConnected && stage.matches(':popover-open')) stage.hidePopover();
        stage.removeAttribute('popover');
      }
      this._updateMaximize();
    }

    // Escape closes the credits, then restores the expanded player.
    _escape(event) {
      if (!this._credits.hidden) {
        this._dismissCredits();
        this._creditsButton.focus({preventScroll: true});
      } else if (this._stage.classList.contains('expanded')) {
        this._maximizeButton.click();
      } else {
        return;
      }
      event.preventDefault();
    }

    _setCreditsOpen(open) {
      const button = this._creditsButton;
      button.textContent = open ? '\u00d7' : 'i';
      button.title = open ? 'Close credits' : 'Credits and licenses';
      button.setAttribute('aria-label', button.title);
      button.setAttribute('aria-expanded', String(open));
      this._credits.hidden = !open;
    }

    _dismissCredits() {
      if (this._credits.hidden) return;
      document.removeEventListener('pointerdown', this._outsideCredits, true);
      this._setCreditsOpen(false);
    }

    async _toggleCredits() {
      if (!this._credits.hidden) {
        this._dismissCredits();
        return;
      }
      if (!this._bundle) return;
      const index = this._bundle.index;
      this._credits.innerHTML = '';
      element('h3', null, this._credits).textContent = 'Credits';
      const list = element('div', null, this._credits);
      list.tabIndex = 0;
      this._setCreditsOpen(true);
      document.addEventListener('pointerdown', this._outsideCredits, true);
      const scene = this._bundle.scene(this.src);
      for (const key of this._bundle.packKeys(this.src, this._usesBackdrop(scene))) {
        const credits = (index.packs[key] && index.packs[key].credits) || {};
        const item = element('div', null, list);
        element('b', null, item).textContent = credits.title || key;
        item.appendChild(document.createTextNode(' \u2014 ' + (credits.license || 'see source') + '. '));
        if (credits.source) {
          const link = element('a', null, item);
          link.href = credits.source;
          link.target = '_blank';
          link.rel = 'noopener';
          link.textContent = 'Source';
        }
        for (const notice of credits.notices || []) {
          const details = element('details', null, item);
          element('summary', null, details).textContent = notice.name;
          element('pre', null, details).textContent = notice.text;
        }
      }
      // The assets' credits show even if a hosted runtime's index cannot be fetched.
      const runtime = await this._bundle.runtimeBundle().catch(() => null);
      if (runtime && runtime.index.runtime.notices) {
        const item = element('p', null, list);
        item.appendChild(document.createTextNode('Simulated with SuperDex and Mochi; '));
        const link = element('a', null, item);
        link.href = await runtime.fileURL(runtime.index.runtime.notices);
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = 'third-party notices';
        item.appendChild(document.createTextNode('.'));
      }
    }
  }

  // ---------------------------------------------------------------------------------------------
  // <superdex-scene src=... [bundle] [rate] [loop] [script=off] [show] [camera='{...}'] [autoplay] [paused]
  //                 [controls=none|minimal|full] [status] [label] [poster] [start-label] [worker=off]
  //                 [sim-worker=off]>

  function optionsFromAttributes(node) {
    const has = name => node.hasAttribute(name);
    const get = name => node.getAttribute(name);
    const options = {
      src: get('src'),
      gallery: get('gallery')?.trim().split(/\s+/).filter(Boolean),
      bundle: get('bundle') || undefined,
      controls: get('controls') || 'minimal',
      autoplay: has('autoplay'),
      paused: has('paused'),
      status: has('status'),
      label: has('label') ? get('label') : undefined,
      poster: get('poster') || undefined,
      startLabel: get('start-label') || undefined,
      worker: get('worker') === 'off' ? false : undefined,
      simWorker: get('sim-worker') === 'off' ? false : undefined,
      scene: get('scene') || undefined,
    };
    if (has('rate')) {
      options.rate = Number(get('rate'));
    }
    if (has('loop')) {
      options.loop = get('loop') !== 'false';
    }
    if (has('script')) {
      options.script = get('script') !== 'off';
    }
    if (has('show')) {
      options.show = get('show');
    }
    if (has('camera')) {
      try {
        options.camera = JSON.parse(get('camera'));
      } catch (error) {
        console.error('superdex-scene: the camera attribute is not JSON: ' + error.message);
      }
    }
    return options;
  }

  class SuperDexSceneElement extends HTMLElement {
    static get observedAttributes() {
      return ['src'];
    }

    connectedCallback() {
      if (!this.scene) {
        this.scene = new Scene(this, optionsFromAttributes(this));
      }
    }

    disconnectedCallback() {
      if (this.scene) {
        this.scene.destroy();
        this.scene = null;
      }
    }

    attributeChangedCallback(name, previous, value) {
      if (name === 'src' && this.scene && value !== null && value !== previous) {
        this.scene.load(value).catch(() => {});
      }
    }
  }

  for (const method of ['start', 'play', 'pause', 'step', 'reset', 'load', 'setVariant', 'setRate',
    'setSpeed', 'setCamera', 'getCamera', 'drive', 'release', 'setScript', 'setShow', 'poses', 'project',
    'seek', 'setEpisode', 'setShot', 'setLayers', 'command', 'variants', 'on', 'off']) {
    SuperDexSceneElement.prototype[method] = function (...args) {
      return this.scene[method](...args);
    };
  }

  window.SuperDex = {
    version: FORMAT,
    // A scene in `element` (which gets a shadow root). Resolves once the poster and controls show;
    // the scene starts when clicked, when visible with `autoplay`, or with start() or any command.
    async create(element, options) {
      const scene = new Scene(element, options);
      await scene._ready;
      return scene;
    },
    // Starts downloading and compiling the runtime before any scene starts.
    preload(bundle) {
      return getBundle(bundle).then(b => b.runtime());
    },
    // The bundle's scenes: {src: {title, ...}}, e.g. to list its replays.
    scenes(bundle) {
      return getBundle(bundle).then(b => b.index.scenes);
    },
  };
  if (!customElements.get('superdex-scene')) {
    customElements.define('superdex-scene', SuperDexSceneElement);
  }
})();
