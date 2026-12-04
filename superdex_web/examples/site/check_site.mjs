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

// Checks the test site's pages in its bundle (pack_embeds.py bundle --site examples/site) in headless
// Chromium, through the public API: node check_site.mjs <bundle dir> [screenshot dir]
//
// The bundle is served on localhost. Each check prints ok or FAIL; the exit code is the number of
// failures.

import {createServer} from 'node:http';
import {mkdirSync, readFileSync} from 'node:fs';
import {extname, join, normalize} from 'node:path';
import {openPage, sleep} from '../../tools/cdp.mjs';

const [root, shots = '/tmp/superdex_embed_shots'] = process.argv.slice(2);
if (!root) {
  console.error('usage: node check_site.mjs <bundle dir> [screenshot dir]');
  process.exit(2);
}
mkdirSync(shots, {recursive: true});
const TYPES = {'.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.webp': 'image/webp'};
const server = createServer((request, response) => {
  const path = normalize(join(root, decodeURIComponent(new URL(request.url, 'http://x').pathname)));
  try {
    const body = readFileSync(path);
    response.writeHead(200, {'Content-Type': TYPES[extname(path)] || 'application/octet-stream'});
    response.end(body);
  } catch {
    response.writeHead(404);
    response.end();
  }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const base = `http://127.0.0.1:${server.address().port}/`;

let failures = 0;
function check(name, ok, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ': ' + detail : ''}`);
  failures += ok ? 0 : 1;
}

// Page helpers: wait(el, type, ms) resolves with the next superdex-<type> event's detail.
const HELPERS = `
  window.wait = (el, type, ms = 90000) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('no ' + type + ' within ' + ms + ' ms')), ms);
    el.addEventListener('superdex-' + type, e => { clearTimeout(timer); resolve(e.detail); }, {once: true});
  });
  window.simTime = el => el.command({op: 'camera'}).then(r => r.simTime);
  window.revealed = el => el.shadowRoot.querySelector('.frame').classList.contains('revealed')
    ? Promise.resolve() : wait(el, 'revealed');
  window.maxMove = (before, after) => Math.max(...after.map((b, i) =>
    Math.hypot(...b.position.map((v, k) => v - before[i].position[k]))));
`;

// The pages a check opened: attempt closes them, so that a failed check leaves none running.
const openPages = [];

async function open(name, {touch = false} = {}) {
  const page = await openPage(base + name, {width: 1100, height: 900});
  openPages.push(page);
  if (touch) {
    await page.send('Emulation.setTouchEmulationEnabled', {enabled: true, maxTouchPoints: 5});
    await page.send('Page.reload');
    await sleep(500);
  }
  for (let i = 0; i < 100 && !(await page.evaluate(`!!window.SuperDex && document.readyState === 'complete'`)); ++i) {
    await sleep(100);
  }
  await page.evaluate(HELPERS);
  page.run = async expression => {
    const reply = await page.send('Runtime.evaluate', {
      expression: `(async () => { ${expression} })()`, awaitPromise: true, returnByValue: true, userGesture: true,
    });
    if (reply.result.exceptionDetails) {
      throw new Error(reply.result.exceptionDetails.exception?.description || 'exception');
    }
    return reply.result.result.value;
  };
  page.drag = async (x0, y0, x1, y1) => {
    await page.mouse('mousePressed', x0, y0);
    for (let i = 1; i <= 20; ++i) {
      await page.mouse('mouseMoved', x0 + ((x1 - x0) * i) / 20, y0 + ((y1 - y0) * i) / 20);
      await sleep(50);
    }
    await sleep(500);
    await page.mouse('mouseReleased', x1, y1);
  };
  // Fingers: lists of [x, y] in page pixels, the same fingers at each step.
  page.touch = async steps => {
    const points = step => step.map(([x, y], id) => ({x, y, id}));
    await page.send('Input.dispatchTouchEvent', {type: 'touchStart', touchPoints: points(steps[0])});
    for (const step of steps.slice(1)) {
      await sleep(40);
      await page.send('Input.dispatchTouchEvent', {type: 'touchMove', touchPoints: points(step)});
    }
    await sleep(400);
    await page.send('Input.dispatchTouchEvent', {type: 'touchEnd', touchPoints: []});
  };
  page.mainThreadBusy = async seconds => {
    await page.send('Performance.enable');
    const metric = async () => (await page.send('Performance.getMetrics')).result.metrics
      .find(m => m.name === 'TaskDuration').value;
    const start = await metric();
    await sleep(seconds * 1000);
    return ((await metric()) - start) / seconds;
  };
  return page;
}

async function attempt(name, body) {
  try {
    await body();
  } catch (error) {
    check(name, false, error.message);
  } finally {
    openPages.splice(0).forEach(page => page.close());
  }
}

// index.html: start, reveal, drag a card, variants, credits.
await attempt('index', async () => {
  const page = await open('index.html');
  const t0 = Date.now();
  const info = await page.run(`const el = document.querySelector('superdex-scene');
    const revealed = wait(el, 'revealed'); const ready = wait(el, 'ready');
    const info = await el.start(); const r = await ready; await revealed;
    return {loads: info.loads.length, bodies: info.bodies.length, worker: r.worker};`);
  check('index: starts in a worker and reveals the scene', info.worker && info.bodies === 26,
    `${(Date.now() - t0) / 1000} s, ${info.bodies} bodies, worker ${info.worker}`);
  const problems = await page.run(`return document.querySelector('superdex-scene').scene.logs
    .filter(line => /could not|FAILED/.test(line));`);
  check('index: the runtime loads everything it needs', problems.length === 0, problems.join('; '));
  await page.run(`const el = document.querySelector('superdex-scene'); await el.setVariant('standing');`);
  await sleep(1500);
  const box = await page.run(`const r = document.querySelector('superdex-scene').getBoundingClientRect();
    return {x: r.x + r.width / 2, y: r.y + r.height / 2};`);
  await page.run(`window.before = await document.querySelector('superdex-scene').poses();`);
  await page.drag(box.x, box.y - 20, box.x + 120, box.y - 120);
  const moved = await page.run(`return maxMove(before, await document.querySelector('superdex-scene').poses());`);
  check('index: dragging pulls a card', moved > 0.02, `largest move ${(moved * 100).toFixed(1)} cm`);
  const variants = await page.run(`return document.querySelector('superdex-scene').variants().map(v => v.label);`);
  check('index: the scene settings offer the variants', variants.length === 2, variants.join(', '));
  const credits = await page.run(`const root = document.querySelector('superdex-scene').shadowRoot;
    root.querySelector('.credits-link').click(); await new Promise(r => setTimeout(r, 300));
    return root.querySelector('.credits').textContent;`);
  check('index: credits name the license', /CC BY 4\.0/.test(credits),
    credits.slice(0, 120).replace(/\s+/g, ' '));
  await page.screenshot(join(shots, 'index.png'));
  // The page's own thread, without a worker.
  const pageThread = await page.run(`const el = document.createElement('superdex-scene');
    el.setAttribute('src', 'prefabs/house_of_cards/tuning/pull.superdex_tuner'); el.setAttribute('worker', 'off');
    document.querySelector('main').appendChild(el); el.scrollIntoView();
    const ready = wait(el, 'ready'); const revealed = wait(el, 'revealed');
    await el.start(); const r = await ready; await revealed;
    await new Promise(res => setTimeout(res, 2000)); return {worker: r.worker, t: await simTime(el)};`);
  check('index: runs on the page thread too', !pageThread.worker && pageThread.t > 0.2,
    `sim time ${pageThread.t.toFixed(2)} s`);
  page.close();
});

// index.html on a touch screen: one finger away from the bodies leaves the scene alone, two fingers
// zoom, and one finger on a card pulls it.
await attempt('touch', async () => {
  const page = await open('index.html', {touch: true});
  const box = await page.run(`const el = document.querySelector('superdex-scene');
    await el.load('prefabs/house_of_cards/tuning/stand.superdex_tuner', {rate: 240}); await revealed(el);
    await new Promise(r => setTimeout(r, 1500));
    const r = el.getBoundingClientRect(); return {x: r.x, y: r.y, w: r.width, h: r.height};`);
  const regions = await page.run(`return (await document.querySelector('superdex-scene').command({op: 'targets'})).regions;`);
  check('touch: the runtime reports where the cards are', regions.length === 26, `${regions.length} regions`);
  const state = () => page.run(`const el = document.querySelector('superdex-scene');
    return {poses: await el.poses(), camera: await el.getCamera()};`);
  const steps = (from, to) =>
    Array.from({length: 16}, (_, i) => from.map(([x, y], f) => [x + ((to[f][0] - x) * i) / 15, y + ((to[f][1] - y) * i) / 15]));

  // Empty space: the top left corner, away from every card.
  const empty = [box.x + 12, box.y + 12];
  const far = regions.every(([x0, y0, x1, y1]) => 12 < x0 - 16 || 12 > x1 + 16 || 12 < y0 - 16 || 12 > y1 + 16);
  let before = await state();
  await page.touch(steps([empty], [[empty[0] + 150, empty[1] + 40]]));
  let after = await state();
  const moved = await page.run(`return maxMove(${JSON.stringify(before.poses)}, ${JSON.stringify(after.poses)});`);
  check('touch: one finger away from the cards moves nothing', far && moved < 0.001 &&
    after.camera.yaw === before.camera.yaw, `largest move ${(moved * 1000).toFixed(2)} mm, yaw ${before.camera.yaw.toFixed(1)} -> ${after.camera.yaw.toFixed(1)}`);

  const cx = box.x + box.w / 2;
  const cy = box.y + box.h / 2;
  before = after;
  await page.touch(steps([[cx - 60, cy], [cx + 60, cy]], [[cx - 120, cy - 20], [cx + 120, cy - 20]]));
  after = await state();
  check('touch: two fingers zoom and turn', after.camera.distance < before.camera.distance * 0.7,
    `distance ${before.camera.distance.toFixed(3)} -> ${after.camera.distance.toFixed(3)} m`);

  const targets = (await page.run(`return (await document.querySelector('superdex-scene').command({op: 'targets'})).regions;`))
    .map(([x0, y0, x1, y1]) => [(x0 + x1) / 2, (y0 + y1) / 2]);
  const [tx, ty] = targets.sort((a, b) => Math.hypot(a[0] - box.w / 2, a[1] - box.h / 2) - Math.hypot(b[0] - box.w / 2, b[1] - box.h / 2))[0];
  before = await state();
  await page.touch(steps([[box.x + tx, box.y + ty]], [[box.x + tx + 120, box.y + ty - 100]]));
  after = await state();
  const pulled = await page.run(`return maxMove(${JSON.stringify(before.poses)}, ${JSON.stringify(after.poses)});`);
  check('touch: one finger on a card pulls it', pulled > 0.02, `largest move ${(pulled * 100).toFixed(1)} cm`);
  await page.screenshot(join(shots, 'touch.png'));
  page.close();
});

// compare.html: two workers in lockstep, and the page thread stays free.
await attempt('compare', async () => {
  const page = await open('compare.html');
  await page.run(`const l = document.getElementById('left'), r = document.getElementById('right');
    const a = wait(l, 'revealed'), b = wait(r, 'revealed'); await l.start(); await Promise.all([a, b]);`);
  await sleep(1000);
  const busy = await page.mainThreadBusy(5);
  const times = await page.run(`document.getElementById('toggle').click(); await new Promise(r => setTimeout(r, 500));
    const l = document.getElementById('left'), r = document.getElementById('right');
    return [await simTime(l), await simTime(r)];`);
  check('compare: both scenes step together', times[0] > 0.3 && Math.abs(times[0] - times[1]) < 1e-9,
    `left ${times[0].toFixed(4)} s, right ${times[1].toFixed(4)} s`);
  check('compare: the page thread stays mostly idle', busy < 0.35, `busy ${(busy * 100).toFixed(0)}% of the time`);
  await page.screenshot(join(shots, 'compare.png'));
  page.close();
});

// play.html: holding a button drives a load.
await attempt('play', async () => {
  const page = await open('play.html');
  const loop = await page.run(`const el = document.getElementById('scene'); const info = await el.start();
    await revealed(el); await new Promise(r => setTimeout(r, 1500)); return info.loop;`);
  check('play: the page\'s loop="false" wins over the scene settings', loop === false, `loop ${loop}`);
  const result = await page.run(`const el = document.getElementById('scene');
    const button = [...document.querySelectorAll('#loads button')].find(b => b.textContent.startsWith('white key'));
    const before = await el.poses();
    button.dispatchEvent(new PointerEvent('pointerdown', {pointerId: 1}));
    // Hold for 0.5 s of simulation (software rendering is slow).
    const start = await simTime(el);
    for (let i = 0; i < 80 && (await simTime(el)) < start + 0.5; ++i) {
      await new Promise(r => setTimeout(r, 250));
    }
    const pressed = await el.poses();
    button.dispatchEvent(new PointerEvent('pointerup', {pointerId: 1}));
    const key = before.findIndex(b => b.name.endsWith('key_c4'));
    return {buttons: document.querySelectorAll('#loads button').length,
            drop: before[key].position[2] - pressed[key].position[2]};`);
  check('play: a button per load, and holding one presses its key', result.buttons === 8 && result.drop > 0.001,
    `${result.buttons} buttons, key down ${(result.drop * 1000).toFixed(1)} mm`);
  page.close();
});

// The site's settings reach the runtime: the MIDI keyboard's camera and looping, and the sponge's
// pinch variant's own camera.
await attempt('settings', async () => {
  const settings = JSON.parse(readFileSync(new URL('./scenes.json', import.meta.url)));
  const page = await open('gallery.html');
  const result = await page.run(`const el = document.querySelector('superdex-scene');
    await el.start(); await revealed(el);
    let loaded = wait(el, 'loaded'); location.hash = 'midi_keyboard'; const midi = await loaded;
    const midiCamera = await el.getCamera();
    loaded = wait(el, 'loaded'); location.hash = 'sponge'; await loaded;
    loaded = wait(el, 'loaded'); el.setVariant('pinch'); await loaded;
    return {midiLoop: midi.loop, midiCamera, pinchCamera: await el.getCamera()};`);
  const same = (camera, src) => {
    const want = settings[src].camera;
    return ['yaw', 'pitch', 'distance'].every(k => Math.abs(camera[k] - want[k]) < 1e-3) &&
      camera.target.every((v, i) => Math.abs(v - want.target[i]) < 1e-3);
  };
  check('settings: the MIDI keyboard loops and looks where its settings say',
    result.midiLoop === true && same(result.midiCamera, 'prefabs/midi/tuning/feel.superdex_tuner'),
    JSON.stringify(result.midiCamera));
  check('settings: the sponge\'s pinch variant takes its own camera',
    same(result.pinchCamera, 'prefabs/kitchen/sponge/tuning/pinch.superdex_tuner'),
    JSON.stringify(result.pinchCamera));
  page.close();
});

// The script switch: with the sponge's script off, the sponge stays put and "press" pushes it down.
await attempt('script', async () => {
  const page = await open('gallery.html');
  const result = await page.run(`const el = document.querySelector('superdex-scene');
    await el.start(); await revealed(el);
    const loaded = wait(el, 'loaded'); location.hash = 'sponge'; await loaded;
    const buttons = () => [...el.shadowRoot.querySelectorAll('.bar button')];
    const switchedOn = buttons().find(b => b.textContent === 'Script on').getAttribute('aria-pressed');
    await el.setScript(false);
    const press = buttons().find(b => b.textContent === 'press');
    const grip = async () => (await el.poses()).find(b => b.name === 'sponge_grip').position[2];
    const run = async seconds => {
      const start = await simTime(el);
      for (let i = 0; i < 160 && (await simTime(el)) < start + seconds; ++i) {
        await new Promise(r => setTimeout(r, 250));
      }
    };
    const rest = await grip();
    // The script would lift it 10 cm in this time.
    await run(1.0);
    const settled = await grip();
    const pointer = type => new PointerEvent(type, {pointerId: 1, bubbles: true, composed: true});
    press.dispatchEvent(pointer('pointerdown'));
    await run(0.5);
    const pressed = await grip();
    press.dispatchEvent(pointer('pointerup'));
    return {switchedOn, press: !!press, lift: settled - rest, squash: settled - pressed};`);
  check('script: switched off, the sponge stays put and holding "press" pushes it down',
    result.switchedOn === 'true' && result.press && Math.abs(result.lift) < 0.01 && result.squash > 0.002,
    `lift ${(result.lift * 1000).toFixed(1)} mm, press squashes ${(result.squash * 1000).toFixed(1)} mm`);
  page.close();
});

// Dragging the sponge's soft pad, with its script off, moves the sponge.
await attempt('soft drag', async () => {
  const page = await open('gallery.html');
  const pad = await page.run(`const el = document.querySelector('superdex-scene');
    await el.start(); await revealed(el);
    const loaded = wait(el, 'loaded'); location.hash = 'sponge'; await loaded;
    await el.setScript(false);
    await new Promise(r => setTimeout(r, 1000));
    // The deformables' regions come after the bodies'.
    const regions = (await el.command({op: 'targets'})).regions;
    const r = el.getBoundingClientRect();
    const [x0, y0, x1, y1] = regions[regions.length - 1];
    return {x: r.x + (x0 + x1) / 2, y: r.y + y1 - 0.15 * (y1 - y0)};`);
  const before = await page.run(`return document.querySelector('superdex-scene').poses();`);
  await page.drag(pad.x, pad.y, pad.x + 60, pad.y - 120);
  const after = await page.run(`return document.querySelector('superdex-scene').poses();`);
  const move = await page.run(`return maxMove(${JSON.stringify(before)}, ${JSON.stringify(after)});`);
  check('soft drag: pulling the sponge by its pad moves it', move > 0.01, `grip moved ${(move * 100).toFixed(1)} cm`);
  page.close();
});

// The puzzle cube shows what it collides with, alone and under see-through render models, and
// the next scene keeps it.
await attempt('show', async () => {
  const page = await open('gallery.html');
  const result = await page.run(`const el = document.querySelector('superdex-scene');
    await el.start(); await revealed(el);
    const loaded = wait(el, 'loaded'); location.hash = 'puzzle_cube'; await loaded;
    const select = () => el.shadowRoot.querySelector('.bar select[title="Show"]');
    const before = select() && select().value;
    const collision = await el.setShow('collision');
    await new Promise(r => setTimeout(r, 1500));
    const both = await el.setShow('both');
    await new Promise(r => setTimeout(r, 1500));
    const next = wait(el, 'loaded'); location.hash = 'house_of_cards'; const info = await next;
    return {before, collision, both, after: select() && select().value, kept: info.show};`);
  check('show: the cube switches to collision and both, and the next scene keeps it',
    result.before === 'render' && result.collision === 'collision' && result.both === 'both' &&
      result.after === 'both' && result.kept === 'both',
    JSON.stringify(result));
  await page.run(`const el = document.querySelector('superdex-scene');
    const loaded = wait(el, 'loaded'); location.hash = 'puzzle_cube'; await loaded;
    await new Promise(r => setTimeout(r, 2000));`);
  await page.screenshot(join(shots, 'show_both.png'));
  page.close();
});

// proxy_hands.html: every scene loads with its hands, and the proxy hand pinches its block.
await attempt('proxy hands', async () => {
  const page = await open('proxy_hands.html');
  const result = await page.run(`const scenes = [...document.querySelectorAll('superdex-scene')];
    const infos = [];
    for (const el of scenes) {
      el.scrollIntoView();
      infos.push(await el.start());
    }
    // Scenes out of view pause.
    const pinch = scenes.find(el => el.getAttribute('src') === 'hands_pinch');
    pinch.scrollIntoView();
    await pinch.reset();
    const block = async () => (await pinch.poses()).find(b => b.name === 'block/Block_red').position[2];
    const rest = await block();
    // Software rendering is slow: wait up to 90 s for the pinch to lift the block, at 5.5 s.
    const startedAt = performance.now();
    while ((await simTime(pinch)) < 5.5 && performance.now() - startedAt < 90000) {
      await new Promise(r => setTimeout(r, 250));
    }
    return {hands: infos.map(info => info.hands), t: await simTime(pinch), lift: (await block()) - rest};`);
  check('proxy hands: five scenes with hands, and the pinch lifts its block',
    result.hands.length === 5 && result.hands.every(Boolean) && result.lift > 0.08,
    `lift ${(result.lift * 100).toFixed(1)} cm at ${result.t.toFixed(1)} s`);
  await page.screenshot(join(shots, 'proxy_hands.png'));
  page.close();
});

// gallery.html: every tab loads.
await attempt('gallery', async () => {
  const page = await open('gallery.html');
  await page.run(`const el = document.querySelector('superdex-scene'); await el.start(); await revealed(el);`);
  const ids = await page.run(`return [...document.querySelectorAll('#tabs a')].map(a => a.hash.slice(1));`);
  for (const id of ids.slice(1)) {
    const t0 = Date.now();
    // Software rendering is slow: wait up to 20 s for the scene to run 0.1 s.
    const result = await page.run(`const el = document.querySelector('superdex-scene');
      const loaded = wait(el, 'loaded'); location.hash = '${id}'; await loaded;
      const loadedAt = performance.now(); let t = 0;
      while (t < 0.1 && performance.now() - loadedAt < 20000) {
        await new Promise(r => setTimeout(r, 250)); t = await simTime(el);
      }
      return {t, running: (performance.now() - loadedAt) / 1000};`);
    const problems = await page.run(`return document.querySelector('superdex-scene').scene.logs
      .filter(line => /could not|FAILED|draws its simulated surface/.test(line));`);
    check(`gallery: ${id} loads and runs`, result.t >= 0.1 && problems.length === 0,
      `${((Date.now() - t0) / 1000 - result.running).toFixed(1)} s to load, then ${result.running.toFixed(1)} s to run 0.1 s` +
      (problems.length ? `; ${problems.join('; ')}` : ''));
    await page.screenshot(join(shots, `gallery_${id}.png`));
  }
  page.close();
});

server.close();
console.log(failures ? `${failures} FAILED` : 'all passed');
process.exit(failures);
