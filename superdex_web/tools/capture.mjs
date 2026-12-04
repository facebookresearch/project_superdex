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

// Screenshots of a page at a fixed interval, with the status line at each.
// Usage: node capture.mjs <url> <out prefix> [seconds between shots] [shots]

import {openPage, sleep} from './cdp.mjs';

const [url, prefix, intervalArg, shotsArg] = process.argv.slice(2);
const interval = Number(intervalArg ?? 2);
const shots = Number(shotsArg ?? 3);
const page = await openPage(url);
await sleep(3000);
await page.start();
for (let i = 0; i < shots; ++i) {
  await sleep(interval * 1000);
  const file = `${prefix}_${String(i).padStart(2, '0')}.png`;
  await page.screenshot(file);
  console.log(`${file}: ${await page.status()}`);
}
page.close();
process.exit(0);
