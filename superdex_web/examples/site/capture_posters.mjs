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

// Captures the posters the test site's scenes.json names: each scene, from the site's bundle,
// stepped to its "posterTime" (0.5 s by default) and seen as its settings say, as a 960x600 WebP
// image at its "poster" path.
// Usage: node capture_posters.mjs <bundle dir> [scene ...]

import {createServer} from 'node:http';
import {readFileSync, writeFileSync} from 'node:fs';
import {extname, join, normalize} from 'node:path';
import {fileURLToPath} from 'node:url';
import {openPage, sleep} from '../../tools/cdp.mjs';

const [root, ...only] = process.argv.slice(2);
if (!root) {
  console.error('usage: node capture_posters.mjs <bundle dir> [scene ...]');
  process.exit(2);
}
const site = fileURLToPath(new URL('.', import.meta.url));
const settings = JSON.parse(readFileSync(join(site, 'scenes.json')));
const PAGE = `<!doctype html><html><body style="margin:0;background:#16171a">
<superdex-scene id="scene" controls="none" label="" paused style="width:960px;height:600px;max-height:none;aspect-ratio:auto;border-radius:0"></superdex-scene>
<script src="superdex-embed.js"></script></body></html>`;
const server = createServer((request, response) => {
  const path = new URL(request.url, 'http://x').pathname;
  if (path === '/poster.html') {
    response.writeHead(200, {'Content-Type': 'text/html'});
    response.end(PAGE);
    return;
  }
  try {
    const body = readFileSync(normalize(join(root, decodeURIComponent(path))));
    response.writeHead(200, {'Content-Type': extname(path) === '.js' ? 'text/javascript' : 'application/octet-stream'});
    response.end(body);
  } catch {
    response.writeHead(404);
    response.end();
  }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));

const scenes = Object.keys(settings).filter(
  src => settings[src].poster && (only.length === 0 || only.includes(src)));
const page = await openPage(`http://127.0.0.1:${server.address().port}/poster.html`, {width: 960, height: 600});
await sleep(2000);
let failures = 0;
for (const src of scenes) {
  const reply = await page.send('Runtime.evaluate', {
    expression: `(async () => {
      const el = document.getElementById('scene');
      const info = await el.load(${JSON.stringify(src)});
      await el.step(Math.round(${settings[src].posterTime ?? 0.5} / info.timeStep));
      el.shadowRoot.querySelector('.credits-link').hidden = true;
      await new Promise(r => setTimeout(r, 1500));
      return info.timeStep;
    })()`,
    awaitPromise: true, returnByValue: true, userGesture: true,
  });
  if (reply.result.exceptionDetails) {
    console.log(`FAIL ${src}: ${reply.result.exceptionDetails.exception?.description}`);
    ++failures;
    continue;
  }
  const shot = await page.send('Page.captureScreenshot', {
    format: 'webp', quality: 80, clip: {x: 0, y: 0, width: 960, height: 600, scale: 1},
  });
  const file = join(site, settings[src].poster);
  writeFileSync(file, Buffer.from(shot.result.data, 'base64'));
  console.log(`${file}: ${Math.round(shot.result.data.length * 0.75 / 1024)} KB`);
}
page.close();
server.close();
process.exit(failures ? 1 : 0);
