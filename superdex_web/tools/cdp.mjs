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

// A headless Chromium page driven over the DevTools protocol, with no dependencies beyond Node 22.
// Chromium renders WebGL2 in software (SwiftShader), so frame rates are far below a real GPU's. The
// CHROMIUM environment variable names the browser to run (default: chromium-browser), such as Chrome
// on macOS or Windows.

import {spawn} from 'node:child_process';
import {writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// With log, every console message is printed; otherwise only errors and milestones. onConsole, if
// given, receives each console message's text.
export async function openPage(url, {
  width = 1000, height = 820, chromium = process.env.CHROMIUM || 'chromium-browser', log = false,
  onConsole = null,
} = {}) {
  const port = 9300 + Math.floor(Math.random() * 600);
  const browser = spawn(chromium, [
    '--headless=new', '--no-sandbox', `--remote-debugging-port=${port}`,
    '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
    '--ignore-gpu-blocklist', `--window-size=${width + 100},${height + 80}`,
    `--user-data-dir=${join(tmpdir(), `superdex-web-cdp-${port}`)}`, 'about:blank',
  ], {stdio: ['ignore', 'ignore', 'ignore']});

  let target = null;
  for (let i = 0; i < 100 && !target; ++i) {
    await sleep(200);
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
      target = list.find(t => t.type === 'page');
    } catch {}
  }
  if (!target) {
    browser.kill('SIGKILL');
    throw new Error(`could not start ${chromium}`);
  }
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise(resolve => ws.addEventListener('open', resolve, {once: true}));
  let nextId = 1;
  const pending = new Map();
  ws.addEventListener('message', event => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      pending.get(message.id)(message);
      pending.delete(message.id);
    } else if (message.method === 'Runtime.exceptionThrown') {
      console.log('exception:', JSON.stringify(message.params.exceptionDetails).slice(0, 800));
    } else if (message.method === 'Runtime.consoleAPICalled') {
      const text = message.params.args.map(a => a.value ?? a.description).join(' ');
      onConsole?.(text);
      if (log || /FAILED|ERROR|ready|revealed|started/.test(text)) console.log('console:', text.trim());
    }
  });
  const send = (method, params = {}) => new Promise(resolve => {
    const id = nextId++;
    pending.set(id, resolve);
    ws.send(JSON.stringify({id, method, params}));
  });
  const evaluate = async (expression, userGesture = false) =>
    (await send('Runtime.evaluate', {expression, userGesture, returnByValue: true})).result?.result?.value;

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: false});
  await send('Page.navigate', {url});

  return {
    send,
    evaluate,
    status: () => evaluate(`document.getElementById('status').textContent`),
    // Clicks the start button, if the page has one.
    start: () => evaluate(`(() => { const b = document.getElementById('start'); if (b && !b.hidden) b.click(); })()`, true),
    async screenshot(file) {
      const png = await send('Page.captureScreenshot', {format: 'png'});
      writeFileSync(file, Buffer.from(png.result.data, 'base64'));
    },
    mouse: (type, x, y) => send('Input.dispatchMouseEvent',
      {type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: 1}),
    close() {
      ws.close();
      browser.kill('SIGKILL');
    },
  };
}
