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
// Chromium, through the public API: node check_site.mjs <bundle dir> [screenshot dir] [check ...]
//
// The bundle is served on localhost. Each check prints ok or FAIL; the exit code is the number of
// failures. Naming checks (index, touch, ..., replay) runs only those. The replay checks need a
// bundle with replays: pack it with --replay NAME=FOLDER (two to check two at once).

import {createServer} from 'node:http';
import {mkdirSync, readFileSync} from 'node:fs';
import {extname, join, normalize} from 'node:path';
import {openPage, sleep} from '../../tools/cdp.mjs';

const [root, shots = '/tmp/superdex_embed_shots', ...only] = process.argv.slice(2);
if (!root) {
  console.error('usage: node check_site.mjs <bundle dir> [screenshot dir] [check ...]');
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

// Page helpers: wait(el, type, ms) resolves with the next superdex-<type> event's detail, and
// until(test, what, ms) once test() holds. Their limits only stop a broken page from hanging the
// run: software rendering can be slow.
const HELPERS = `
  window.wait = (el, type, ms = 300000) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('no ' + type + ' within ' + ms + ' ms')), ms);
    el.addEventListener('superdex-' + type, e => { clearTimeout(timer); resolve(e.detail); }, {once: true});
  });
  window.until = async (test, what, ms = 300000) => {
    const startedAt = performance.now();
    while (!(await test())) {
      if (performance.now() - startedAt > ms) {
        throw new Error('no ' + what + ' within ' + ms + ' ms');
      }
      await new Promise(r => setTimeout(r, 100));
    }
  };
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
  if (only.length > 0 && !only.includes(name)) {
    return;
  }
  try {
    await body();
  } catch (error) {
    check(name, false, error.message);
  } finally {
    openPages.splice(0).forEach(page => page.close());
  }
}

await attempt('previews', async () => {
  const page = await open('index.html');
  const result = await page.run(`
    const el = document.createElement('superdex-scene');
    const next = 'prefabs/house_of_cards/tuning/stand.superdex_tuner';
    el.setAttribute('src', 'prefabs/house_of_cards/tuning/pull.superdex_tuner');
    el.setAttribute('gallery', 'missing ' + next);
    el.setAttribute('label', 'Only the first scene');
    el.setAttribute('controls', 'full');
    document.body.replaceChildren(el);
    await SuperDex.scenes();
    const buttons = el.shadowRoot.querySelectorAll('.gallery button');
    const before = !!el.scene.info;
    const loaded = wait(el, 'loaded');
    buttons[1].click();
    await loaded;
    const frame = el.shadowRoot.querySelector('canvas').getBoundingClientRect();
    const bar = el.shadowRoot.querySelector('.bar').getBoundingClientRect();
    return {before, selected: el.scene.src === next && buttons[1].getAttribute('aria-pressed') === 'true',
      inside: bar.top >= frame.top && bar.bottom <= frame.bottom && bar.right <= frame.right,
      label: el.shadowRoot.querySelector('.label').textContent,
      speed: el.shadowRoot.querySelector('[aria-label="Playback speed"]').value};`);
  check('previews: click to load a different scene at normal speed',
    !result.before && result.selected && result.speed === '1' && result.inside &&
    result.label && result.label !== 'Only the first scene', JSON.stringify(result));
  const single = await page.run(`
    const el = document.createElement('superdex-scene');
    el.setAttribute('src', 'prefabs/house_of_cards/tuning/pull.superdex_tuner');
    document.body.replaceChildren(el);
    const revealed = wait(el, 'revealed');
    await el.start();
    await revealed;
    await new Promise(resolve => setTimeout(resolve, 500));
    const frame = el.shadowRoot.querySelector('canvas').getBoundingClientRect();
    const bar = el.shadowRoot.querySelector('.bar');
    const box = bar.getBoundingClientRect();
    return {rail: !!el.shadowRoot.querySelector('.gallery'), width: frame.width,
      hostWidth: el.getBoundingClientRect().width, shown: getComputedStyle(bar).opacity === '1',
      inside: box.top >= frame.top && box.bottom <= frame.bottom && box.right <= frame.right};`);
  check('previews: a single scene has no rail and keeps its controls on the canvas',
    !single.rail && single.width === single.hostWidth && single.shown && single.inside,
    JSON.stringify(single));
});

await attempt('compatibility', async () => {
  const page = await open('index.html');
  const result = await page.run(`
    const el = document.createElement('superdex-scene');
    el.setAttribute('src', 'prefabs/house_of_cards/tuning/pull.superdex_tuner');
    el.setAttribute('gallery', 'prefabs/house_of_cards/tuning/stand.superdex_tuner');
    el.style.width = '320px';
    document.body.replaceChildren(el);
    await SuperDex.scenes();
    const root = el.shadowRoot;
    const compile = WebAssembly.compile;
    WebAssembly.compile = async () => { throw new WebAssembly.CompileError('invalid local type'); };
    const failed = wait(el, 'error');
    root.querySelectorAll('.gallery button')[1].click();
    const original = (await failed).message;
    await until(() => root.querySelector('.deck').getAttribute('aria-busy') === 'false', 'gallery');
    const message = root.querySelector('.message');
    const retry = root.querySelector('.start');
    const hint = message.textContent.includes('up-to-date browser');
    const clear = retry.getBoundingClientRect().bottom <= message.getBoundingClientRect().top;
    // In landscape the error can cover Retry. Hit-test the tap instead of bypassing the overlay.
    el.style.minHeight = el.style.height = '200px';
    el.scrollIntoView();
    const rect = retry.getBoundingClientRect();
    const target = root.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
    if (target !== retry) throw new Error('Retry tap intercepted by ' + target?.className);
    WebAssembly.compile = compile;
    target.click();
    await revealed(el);
    return {original, hint, clear};`);
  check('compatibility: gallery preserves the diagnostic and shows a usable Retry',
    result.original === 'invalid local type' && result.hint && result.clear, JSON.stringify(result));
});

await attempt('loading', async () => {
  const page = await open('index.html');
  const result = await page.run(`const el = document.querySelector('superdex-scene');
    const root = el.shadowRoot;
    const progress = root.querySelector('progress[aria-label="Scene loading"]');
    const panel = progress.parentElement;
    const start = root.querySelector('.start');
    const before = panel.hidden && !start.hidden;
    const phases = [];
    const observer = new MutationObserver(() => phases.push(panel.textContent));
    observer.observe(panel, {childList: true, subtree: true});
    const painting = revealed(el);
    const loading = el.start();
    const during = !panel.hidden && start.hidden && !progress.hasAttribute('value');
    await loading;
    await painting;
    observer.disconnect();
    const after = panel.hidden && start.hidden;
    el.scene.suspend();
    const suspended = panel.hidden && !start.hidden && !start.disabled;
    return {before, during, after, suspended, phases};`);
  check('loading: reports startup phases and clears on reveal or suspend',
    result.before && result.during && result.after && result.suspended &&
    result.phases.includes('Loading web runtime…') && result.phases.includes('Loading scene assets…') &&
    result.phases.includes('Preparing simulation…') && result.phases.includes('Reticulating splines…'),
    JSON.stringify(result));
});

// The house of cards uses no render files for physics. Both roles share one
// download, but a combined player must still be able to load the whole pack.
await attempt('packs', async () => {
  const page = await open('index.html');
  const result = await page.run(`
    const el = document.querySelector('superdex-scene');
    const scene = el.scene;
    await scene._ready;
    const bundle = scene._bundle;
    bundle.index.streamedRenderExtensions = ['.GLB', '.hdr'];
    const mounted = {draw: [], sim: []};
    const send = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function(message, transfer) {
      if (message.type === 'files') {
        const role = this === scene._simulation ? 'sim' : 'draw';
        for (const [path] of message.files) mounted[role].push(path);
      }
      return send.call(this, message, transfer);
    };
    await el.start();
    await revealed(el);
    const visuals = path => /\\.(glb|hdr)$/.test(path);
    const split = mounted.draw.some(visuals) && mounted.draw.every(visuals) &&
      mounted.sim.includes('/assets/' + el.getAttribute('src')) && !mounted.sim.some(visuals);
    const released = bundle._packs.size === 0;
    const runtime = scene._runtime;
    mounted.draw.length = 0;
    const simulation = scene._simulation;
    scene.options.simWorker = false;
    const bytes = bundle.bytes.bind(bundle);
    bundle.bytes = async () => { throw new Error('download failed'); };
    const failed = await el.load(scene.src).then(() => false, e => e.message === 'download failed');
    bundle.bytes = bytes;
    const survived = failed && scene._simulation === simulation;
    await el.load(scene.src);
    const combined = !scene._simulation && !mounted.draw.some(visuals) &&
      mounted.sim.every(path => mounted.draw.includes(path));
    mounted.draw.length = 0;
    scene.options.simWorker = true;
    await el.load(scene.src);
    const reused = scene._runtime === runtime && !!scene._simulation && mounted.draw.length === 0;
    scene.options.simWorker = false;
    await el.load(scene.src);
    scene.options.simWorker = true;
    const pending = el.load(scene.src);
    await Promise.resolve(); // load() has posted init, but the new worker hasn't replied.
    const starting = !!scene._simulation;
    scene.suspend();
    const stopped = await pending.then(() => false, error => error.message === 'the scene stopped');
    bundle.index.streamedRenderExtensions = [];
    mounted.draw.length = mounted.sim.length = 0;
    await el.start();
    const whole = mounted.sim.some(visuals) && mounted.draw.includes('/assets/' + scene.src);
    return {split, released, survived, combined, reused, whole, resumed: starting && stopped && !!scene._simulation};`);
  check('packs: a failed download preserves the live worker; retry mounts only missing files',
    result.survived && result.combined, JSON.stringify(result));
  check('packs: split by role, reuse complete packs and resume with an empty opt-in',
    result.split && result.released && result.reused && result.resumed && result.whole,
    JSON.stringify(result));
});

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
  const controls = await page.run(`
    const root = document.querySelector('superdex-scene').shadowRoot;
    const panel = root.querySelector('.credits');
    const toggle = root.querySelector('.credits-link');
    const list = panel.querySelector('div');
    list.querySelector('details').open = true;
    list.scrollTop = list.scrollHeight;
    const rect = toggle.getBoundingClientRect();
    const reachable = root.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2) === toggle;
    toggle.click();
    const closed = panel.hidden;
    toggle.click();
    toggle.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
    return [reachable, closed, panel.hidden, toggle.getAttribute('aria-expanded') === 'false'];`);
  check('index: credits stay dismissible after scrolling', controls.every(Boolean));
  const expanded = await page.run(`
    const el = document.querySelector('superdex-scene');
    const root = el.shadowRoot;
    const button = root.querySelector('.maximize');
    const stage = root.querySelector('.stage');
    const canvas = root.querySelector('canvas');
    const scene = el.scene;
    const width = stage.clientWidth;
    button.click();
    await until(() => button.title === 'Restore', 'maximize', 5000);
    const fills = stage.clientWidth === innerWidth && stage.clientHeight === innerHeight;
    button.click();
    await until(() => button.title === 'Maximize', 'restore', 5000);
    return fills && stage.clientWidth === width && canvas === root.querySelector('canvas') && el.scene === scene;`);
  check('index: expanding and restoring preserve the scene', expanded);
  // Where fullscreen is declined, maximize falls back to a popover: the page behind it is inert,
  // and Escape restores the player even with focus on the page, without reaching the page's own
  // key handlers. A double click, or moving or removing the player without destroy(), doesn't
  // leave the page inert.
  const fallback = await page.run(`
    const root = document.querySelector('superdex-scene').shadowRoot;
    const button = root.querySelector('.maximize');
    const stage = root.querySelector('.stage');
    const link = document.querySelector('main a');
    const requestFullscreen = Element.prototype.requestFullscreen;
    Element.prototype.requestFullscreen = () => Promise.reject(new Error('declined'));
    let leaked = 0;
    const count = () => ++leaked;
    document.addEventListener('keydown', count);
    try {
      button.click();
      button.click();
      await until(() => stage.classList.contains('expanded'), 'popover fallback', 5000);
      const inert = link.closest('[inert]') !== null;
      root.activeElement?.blur();
      document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
      const restored = !stage.classList.contains('expanded');
      const released = !link.closest('[inert]');
      const host = document.querySelector('main').appendChild(document.createElement('div'));
      const other = await SuperDex.create(host, {src: 'prefabs/house_of_cards/tuning/pull.superdex_tuner'});
      const maximize = host.shadowRoot.querySelector('.maximize');
      maximize.click();
      await until(() => host.shadowRoot.querySelector('.stage.expanded'), 'second popover', 5000);
      const inertAgain = link.closest('[inert]') !== null;
      host.parentNode.prepend(host);
      await new Promise(r => setTimeout(r));
      const moved = !link.closest('[inert]') && maximize.title === 'Maximize';
      maximize.click();
      await until(() => host.shadowRoot.querySelector('.stage.expanded'), 'third popover', 5000);
      const inertThird = link.closest('[inert]') !== null;
      host.remove();
      await new Promise(r => setTimeout(r));
      const removed = !link.closest('[inert]');
      other.destroy();
      return {inert, restored, released, inertAgain, moved, inertThird, removed, leaked};
    } finally {
      Element.prototype.requestFullscreen = requestFullscreen;
      document.removeEventListener('keydown', count);
    }`);
  check('index: the popover fallback makes the page inert until Escape, a move or a removal releases it',
    fallback.inert && fallback.restored && fallback.released && fallback.inertAgain && fallback.moved &&
      fallback.inertThird && fallback.removed && fallback.leaked === 0,
    JSON.stringify(fallback));
  // Failed or cancelled showPopover() must roll back the popover attribute so the player stays visible.
  const popoverRollback = await page.run(`
    const root = document.querySelector('superdex-scene').shadowRoot;
    const button = root.querySelector('.maximize');
    const stage = root.querySelector('.stage');
    const link = document.querySelector('main a');
    const requestFullscreen = Element.prototype.requestFullscreen;
    const showPopover = HTMLElement.prototype.showPopover;
    Element.prototype.requestFullscreen = () => Promise.reject(new Error('declined'));
    try {
      HTMLElement.prototype.showPopover = () => {
        throw new DOMException('already fullscreen', 'InvalidStateError');
      };
      button.click();
      await new Promise(r => setTimeout(r));
      const afterThrow = !stage.hasAttribute('popover') && !stage.classList.contains('expanded') &&
        stage.clientWidth > 0 && !link.closest('[inert]');
      HTMLElement.prototype.showPopover = () => {};
      button.click();
      await new Promise(r => setTimeout(r));
      const afterNoOpen = !stage.hasAttribute('popover') && !stage.classList.contains('expanded') &&
        stage.clientWidth > 0 && !link.closest('[inert]');
      return {afterThrow, afterNoOpen};
    } finally {
      Element.prototype.requestFullscreen = requestFullscreen;
      HTMLElement.prototype.showPopover = showPopover;
    }`);
  check('index: failed or unopen showPopover rolls back popover attribute',
    popoverRollback.afterThrow && popoverRollback.afterNoOpen,
    JSON.stringify(popoverRollback));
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

// index.html with a mouse and keys: the plain wheel scrolls the page until the scene is clicked,
// Ctrl+wheel zooms anyway, right-, middle- and Shift-drag pan, double-click resets the view, and
// keys turn, pan and reset the view only while the scene has focus.
await attempt('camera', async () => {
  const page = await open('index.html');
  await page.run(`document.body.style.minHeight = '3000px'; const el = document.querySelector('superdex-scene');
    const revealed = wait(el, 'revealed'); await el.start(); await revealed;`);
  const camera = () => page.run(`return await document.querySelector('superdex-scene').getCamera();`);
  const center = () => page.run(`const r = document.querySelector('superdex-scene').getBoundingClientRect();
    return {x: r.x + r.width / 2, y: r.y + r.height / 2};`);
  const mouse = (type, x, y, extra) => page.send('Input.dispatchMouseEvent', Object.assign({type, x, y}, extra));
  const wheel = async (deltaY, modifiers = 0) => {
    const at = await center();
    // A pointer over the scene first, as a real wheel has.
    await mouse('mouseMoved', at.x, at.y);
    await mouse('mouseWheel', at.x, at.y, {deltaX: 0, deltaY, modifiers});
    await sleep(400);
  };
  const key = async (key, modifiers = 0) => {
    const codes = {ArrowLeft: 37, ArrowUp: 38, Home: 36};
    const event = {key, code: key, windowsVirtualKeyCode: codes[key], modifiers};
    await page.send('Input.dispatchKeyEvent', Object.assign({type: 'keyDown'}, event));
    await page.send('Input.dispatchKeyEvent', Object.assign({type: 'keyUp'}, event));
    await sleep(300);
  };
  const moved = (a, b) => Math.hypot(...a.target.map((v, i) => v - b.target[i]));
  const same = (a, b) => moved(a, b) < 1e-6 && a.yaw === b.yaw && a.distance === b.distance;
  const home = await camera();

  await wheel(300);
  const scrolled = await page.run(`const y = window.scrollY; window.scrollTo(0, 0); return y;`);
  let now = await camera();
  check('camera: before a click, the wheel scrolls the page', scrolled > 0 && now.distance === home.distance,
    `page scrolled ${scrolled} px, distance ${home.distance.toFixed(3)} -> ${now.distance.toFixed(3)} m`);
  await sleep(300);
  await wheel(-300, 2);
  now = await camera();
  check('camera: Ctrl+wheel zooms', now.distance < home.distance * 0.9,
    `distance ${home.distance.toFixed(3)} -> ${now.distance.toFixed(3)} m`);

  let before = now;
  const at = await center();
  const drags = [
    ['right', {button: 'right', buttons: 2}],
    ['middle', {button: 'middle', buttons: 4}],
    ['Shift', {button: 'left', buttons: 1, modifiers: 8}],
  ];
  for (const [name, held] of drags) {
    await mouse('mousePressed', at.x, at.y, Object.assign({clickCount: 1}, held));
    for (let i = 1; i <= 10; ++i) {
      await mouse('mouseMoved', at.x + 10 * i, at.y, held);
      await sleep(30);
    }
    await mouse('mouseReleased', at.x + 100, at.y, Object.assign({}, held, {buttons: 0, clickCount: 1}));
    await sleep(300);
    now = await camera();
    check(`camera: ${name}-drag pans`, moved(now, before) > 0.02 && now.yaw === before.yaw,
      `target moved ${(moved(now, before) * 100).toFixed(1)} cm, yaw ${before.yaw.toFixed(1)} -> ${now.yaw.toFixed(1)}`);
    before = now;
  }
  await wheel(300);
  now = await camera();
  check('camera: once clicked, the plain wheel zooms', now.distance > before.distance * 1.1,
    `distance ${before.distance.toFixed(3)} -> ${now.distance.toFixed(3)} m`);

  before = now;
  await key('ArrowLeft');
  const turned = await camera();
  await key('ArrowUp', 8);
  const panned = await camera();
  await key('Home');
  const reset = await camera();
  check('camera: with focus, arrows turn, Shift+arrows pan and Home resets the view',
    turned.yaw !== before.yaw && moved(panned, turned) > 0.005 && same(reset, home),
    `yaw ${before.yaw.toFixed(1)} -> ${turned.yaw.toFixed(1)}, pan ${(moved(panned, turned) * 100).toFixed(1)} cm, ` +
      `reset to the start: ${same(reset, home)}`);
  await key('ArrowLeft');
  for (const type of ['mousePressed', 'mouseReleased', 'mousePressed', 'mouseReleased']) {
    await mouse(type, at.x, at.y, {button: 'left', buttons: type === 'mousePressed' ? 1 : 0, clickCount: 2});
  }
  await sleep(300);
  now = await camera();
  check('camera: double-click resets the view', same(now, home), `yaw ${now.yaw.toFixed(1)}, home ${home.yaw.toFixed(1)}`);
  await page.run(`document.querySelector('superdex-scene').shadowRoot.activeElement.blur();`);
  await key('ArrowLeft');
  const unfocused = await camera();
  check('camera: without focus, keys leave the camera alone', unfocused.yaw === now.yaw,
    `yaw ${now.yaw.toFixed(1)} -> ${unfocused.yaw.toFixed(1)}`);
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
    const grip = async () => (await el.poses()).find(b => b.name === 'sponge/grip').position[2];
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

// The Show menu switches between the two geometries, and the next scene keeps the selection.
await attempt('show', async () => {
  const page = await open('gallery.html');
  const result = await page.run(`const el = document.querySelector('superdex-scene');
    await el.start(); await revealed(el);
    const loaded = wait(el, 'loaded'); location.hash = 'puzzle_cube'; await loaded;
    const select = () => el.shadowRoot.querySelector('.bar select[title="Show"]');
    const menu = select();
    if (!menu) throw new Error('missing Show menu');
    const options = [...menu.options].map(o => o.value);
    menu.value = 'collision'; menu.dispatchEvent(new Event('change'));
    await until(() => el.scene.info.show === 'collision', 'collision mode');
    const rejectsBoth = await el.setShow('both').then(() => false, () => true);
    const next = wait(el, 'loaded'); location.hash = 'house_of_cards'; const info = await next;
    return {options, rejectsBoth, after: select()?.value, kept: info.show};`);
  check('show: only Render and Collision are offered, and scene changes keep Collision',
    result.options.join() === 'render,collision' && result.rejectsBoth &&
      result.after === 'collision' && result.kept === 'collision',
    JSON.stringify(result));
  await page.run(`const el = document.querySelector('superdex-scene');
    const loaded = wait(el, 'loaded'); location.hash = 'puzzle_cube'; await loaded;`);
  await page.screenshot(join(shots, 'show_collision.png'));
  // A page from before `both` was removed gets the render models and a console warning.
  const legacy = await page.run(`const warnings = [];
    const warn = console.warn;
    console.warn = (...args) => warnings.push(args.join(' '));
    try {
      const el = document.createElement('superdex-scene');
      el.setAttribute('src', 'prefabs/house_of_cards/tuning/pull.superdex_tuner');
      el.setAttribute('show', 'both');
      document.body.appendChild(el);
      const loaded = wait(el, 'loaded'); await el.start(); const info = await loaded;
      el.remove();
      return {show: info.show, warned: warnings.some(w => w.includes('show="both" was removed'))};
    } finally {
      console.warn = warn;
    }`);
  check('show: a page that still sets show="both" gets render and a warning',
    legacy.show === 'render' && legacy.warned, JSON.stringify(legacy));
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

// replays.html: a replay loads, reveals and plays, every overlay layer shown; seek, episode, shot,
// layers and Show do what they say; playback loops, or stops at the end and one click plays it again;
// two replays run at once; R starts a replay over. A bundle without replays skips these checks
// unless they were named.
await attempt('replay', async () => {
  const index = JSON.parse(readFileSync(join(root, 'index.json')));
  const replays = Object.keys(index.scenes).filter(src => index.scenes[src].replay);
  if (replays.length === 0) {
    if (only.includes('replay')) {
      check('replay: the bundle has replays', false, 'pack it with --replay NAME=FOLDER');
    } else {
      console.log('skip replay: the bundle has no replays (pack them with --replay NAME=FOLDER)');
    }
    return;
  }
  const page = await open('replays.html');
  const t0 = Date.now();
  const info = await page.run(`let scenes = [];
    for (let i = 0; i < 100 && scenes.length === 0; ++i) {
      await new Promise(r => setTimeout(r, 100)); scenes = document.querySelectorAll('superdex-scene');
    }
    const el = scenes[0]; const revealed = wait(el, 'revealed');
    const info = await el.start(); await revealed;
    return {duration: info.duration, episodes: info.episodes, shots: info.shots, shot: info.shot,
            layers: info.layers, loop: info.loop, scenes: scenes.length,
            problems: el.scene.logs.filter(line => /could not|FAILED/.test(line))};`);
  check('replay: a replay loads and reveals, following its first shot, every overlay layer shown',
    info.scenes === replays.length && info.duration > 0 && info.episodes.length > 0 && info.loop === true &&
      info.shot === info.shots[0] && info.problems.length === 0 && Object.values(info.layers).every(Boolean),
    `${(Date.now() - t0) / 1000} s, ${info.duration.toFixed(1)} s long, ${info.episodes.length} episodes, ` +
      `shots ${info.shots.join('/')}, layers ${JSON.stringify(info.layers)}` +
      (info.problems.length ? `; ${info.problems.join('; ')}` : ''));
  const played = await page.run(`const el = document.querySelector('superdex-scene');
    const start = await simTime(el); let t = start;
    await until(async () => (t = await simTime(el)) >= start + 0.2, '0.2 s of playback').catch(() => {});
    return {start, t};`);
  check('replay: playback advances', played.t >= played.start + 0.2,
    `${played.start.toFixed(2)} -> ${played.t.toFixed(2)} s`);

  const target = Math.min(info.duration * 0.6, info.episodes[0].duration * 0.5);
  const seek = await page.run(`const el = document.querySelector('superdex-scene');
    await el.pause(); const result = await el.seek(${target});
    const scrub = el.shadowRoot.querySelector('.bar input[type=range]');
    await until(() => Math.abs(Number(scrub.value) - ${target}) < 0.02, 'the scrub bar there').catch(() => {});
    return {time: result.time, now: await simTime(el), scrub: Number(scrub.value),
            readout: el.shadowRoot.querySelector('.bar .time').textContent};`);
  check('replay: seek lands at the time asked, and the scrub bar follows',
    Math.abs(seek.time - target) < 1e-6 && Math.abs(seek.now - target) < 1e-6 && Math.abs(seek.scrub - target) < 0.02,
    `asked ${target.toFixed(3)} s, at ${seek.now.toFixed(3)} s, bar ${seek.scrub.toFixed(2)} (${seek.readout})`);

  if (info.episodes.length > 1) {
    const episode = await page.run(`const el = document.querySelector('superdex-scene');
      const result = await el.setEpisode(1); await new Promise(r => setTimeout(r, 600));
      return {time: result.time, picker: el.shadowRoot.querySelector('.bar select[title="Episode"]').value};`);
    check('replay: an episode starts where the playlist says, and the picker shows it',
      Math.abs(episode.time - info.episodes[1].start) < 1e-6 && episode.picker === '1',
      `episode 2 at ${episode.time.toFixed(3)} s (playlist ${info.episodes[1].start}), picker ${episode.picker}`);
  }

  const cameras = await page.run(`const el = document.querySelector('superdex-scene');
    const cameras = [];
    for (const name of ${JSON.stringify(info.shots.slice(0, 2))}) {
      const shot = await el.setShot(name); await new Promise(r => setTimeout(r, 500));
      cameras.push({shot, camera: await el.getCamera()});
    }
    return cameras;`);
  const moved = (a, b) => Math.abs(a.distance - b.distance) > 1e-3 || Math.abs(a.yaw - b.yaw) > 0.1 ||
    a.target.some((v, i) => Math.abs(v - b.target[i]) > 1e-3);
  check('replay: each shot moves the camera to it',
    cameras.length === Math.min(2, info.shots.length) && cameras.every((c, i) => c.shot === info.shots[i]) &&
      (cameras.length < 2 || moved(cameras[0].camera, cameras[1].camera)),
    cameras.map(c => `${c.shot}: ${c.camera.distance.toFixed(2)} m, yaw ${c.camera.yaw.toFixed(1)}, ` +
      `pitch ${c.camera.pitch.toFixed(1)}`).join('; '));
  const box = await page.run(`const r = document.querySelector('superdex-scene').getBoundingClientRect();
    return {x: r.x + r.width / 2, y: r.y + r.height / 3};`);
  const shot = await page.run(`return document.querySelector('superdex-scene').getCamera();`);
  await page.drag(box.x, box.y, box.x + 120, box.y + 30);
  const orbit = await page.run(`const el = document.querySelector('superdex-scene');
    const dragged = await el.getCamera(); await new Promise(r => setTimeout(r, 800));
    return {dragged, after: await el.getCamera(),
            picker: el.shadowRoot.querySelector('.bar select[title="Camera shot"]').value};`);
  // A runtime still following the shot would put the camera back on it.
  check('replay: dragging orbits the camera off the shot, and it stays there',
    orbit.picker === '' && moved(shot, orbit.dragged) && !moved(orbit.dragged, orbit.after),
    `picker '${orbit.picker}', yaw ${shot.yaw.toFixed(1)} -> ${orbit.dragged.yaw.toFixed(1)} -> ${orbit.after.yaw.toFixed(1)}`);
  const picked = await page.run(`const el = document.querySelector('superdex-scene');
    await el.setShot(${JSON.stringify(info.shots[0] || '')});
    const picker = () => el.shadowRoot.querySelector('.bar select[title="Camera shot"]').value;
    const before = picker(); await el.setCamera({yaw: 12}); return {before, after: picker()};`);
  check('replay: setCamera() lets go of the shot, and the picker says so',
    picked.before === info.shots[0] && picked.after === '', JSON.stringify(picked));

  const layers = await page.run(`const el = document.querySelector('superdex-scene');
    const results = {};
    for (const [name, shown] of Object.entries(${JSON.stringify(info.layers)})) {
      const flipped = await el.setLayers({[name]: !shown});
      const buttons = [...el.shadowRoot.querySelectorAll('.bar button[aria-pressed]')].length;
      const back = await el.setLayers({[name]: shown});
      results[name] = {flipped: flipped[name], back: back[name], buttons};
    }
    return results;`);
  const names = Object.keys(info.layers);
  check('replay: each layer turns off and on, with a toggle each',
    names.every(n => layers[n].flipped === !info.layers[n] && layers[n].back === info.layers[n] &&
      layers[n].buttons === names.length),
    names.length ? JSON.stringify(layers) : 'no layers in this replay');

  const shows = await page.run(`const el = document.querySelector('superdex-scene');
    const select = el.shadowRoot.querySelector('.bar select[aria-label="Show"]');
    const modes = [];
    for (const mode of select ? ['collision', 'render'] : []) {
      select.value = mode; select.dispatchEvent(new Event('change'));
      await until(() => el.scene.info.show === mode, mode + ' mode');
      modes.push(el.scene.info.show);
    }
    return {options: select ? [...select.options].map(o => o.value) : [], modes};`);
  check('replay: Show switches between render and collision meshes',
    shows.options.join() === 'render,collision' && shows.modes.join() === 'collision,render',
    JSON.stringify(shows));
  await page.run(`await document.querySelector('superdex-scene').setShow('collision');
    await new Promise(r => setTimeout(r, 1500));`);
  await page.screenshot(join(shots, 'replay_collision.png'));
  await page.run(`await document.querySelector('superdex-scene').setShow('render');`);
  await page.run(`const el = document.querySelector('superdex-scene');
    await el.setShot(${JSON.stringify(info.shots[0] || '')}).catch(() => {});
    await el.seek(${target}); await new Promise(r => setTimeout(r, 1500));`);
  await page.screenshot(join(shots, 'replay.png'));

  const looped = await page.run(`const el = document.querySelector('superdex-scene');
    await el.seek(${info.duration} - 0.15); const looped = wait(el, 'looped', 60000); await el.play();
    await looped; return simTime(el);`).catch(error => -1);
  check('replay: playback loops at the end', looped >= 0 && looped < 1, `at ${looped.toFixed(2)} s after the loop`);

  const ended = await page.run(`const el = document.querySelector('superdex-scene');
    await el.load(el.getAttribute('src'), {loop: false}); await el.seek(${info.duration} - 0.15);
    const ended = wait(el, 'ended', 60000); await el.play(); await ended;
    await new Promise(r => setTimeout(r, 300));
    const button = el.shadowRoot.querySelector('.bar button.icon');
    const label = button.getAttribute('aria-label'); button.click();
    await new Promise(r => setTimeout(r, 1500));
    const t = await simTime(el); await el.load(el.getAttribute('src'), {loop: true});
    return {label, t};`).catch(error => ({label: String(error), t: -1}));
  check('replay: without looping, a replay stops at its end and one click plays it again',
    ended.label === 'Play' && ended.t >= 0 && ended.t < Math.min(1, info.duration - 0.2), JSON.stringify(ended));

  if (replays.length < 2) {
    console.log('skip replay: two replays at once (the bundle has one)');
  } else {
    const both = await page.run(`const scenes = [...document.querySelectorAll('superdex-scene')].slice(0, 2);
    const revealed = wait(scenes[1], 'revealed'); await scenes[1].start(); await revealed;
    await Promise.all(scenes.map(el => el.play()));
    const start = await Promise.all(scenes.map(simTime)); let now = start;
    await until(async () => (now = await Promise.all(scenes.map(simTime)))
      .every((t, i) => t >= start[i] + 0.2 || t < start[i]),
      '0.2 s of playback in both').catch(() => {});
    return {start, now};`);
    check('replay: two replays run on one page at once',
      both.now.every((t, i) => t >= both.start[i] + 0.2 || t < both.start[i]),
      both.now.map((t, i) => `${both.start[i].toFixed(2)} -> ${t.toFixed(2)} s`).join(', '));
    await page.screenshot(join(shots, 'replays.png'));
  }
  const restarted = await page.run(`const el = document.querySelector('superdex-scene');
    await el.seek(2); const frame = el.shadowRoot.querySelector('.frame'); frame.focus();
    frame.dispatchEvent(new KeyboardEvent('keydown', {key: 'r', bubbles: true}));
    await new Promise(r => setTimeout(r, 300)); return simTime(el);`);
  check('replay: R starts a replay over', restarted < 1, `at ${restarted.toFixed(2)} s`);
  page.close();
});

server.close();
console.log(failures ? `${failures} FAILED` : 'all passed');
process.exit(failures);
