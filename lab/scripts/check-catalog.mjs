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

import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';

const read = file => readFileSync(new URL(file, import.meta.url), 'utf8');
// The site documents the labs superdex_lab/release_labs.txt ships.
const release = read('../../release_labs.txt')
  .split(/\r?\n/)
  .map(line => line.split('#')[0].trim())
  .filter(Boolean)
  .map(line => line.split(/\s+/).map(file => 'assets/' + file).join(' '));

const catalog = JSON.parse(read('../src/data/labCatalog.json'));
const entries = Object.values(catalog).flat().map(row => [row.lab, row.learn].join(' '));
assert.deepEqual(entries.sort(), release.sort(), 'Catalog and release labs differ');

const explorers = JSON.parse(read('../src/data/labMdpData.json'));
for (const [family, {labs}] of Object.entries(explorers)) {
  // Every catalog row has an explorer entry, in catalog order (scripts/gen-mdp-data.mjs).
  assert.deepEqual(labs.map(lab => lab.file), catalog[family].map(row => row.lab), family);
  for (const {file, id} of labs) {
    assert.equal(file.split('/').pop(), id + '.superdex_lab');
  }
  const panels = catalog[family].filter(row => row.panel).map(row => row.panel.position);
  assert(panels.length > 0, family);
  assert.deepEqual(panels.sort(), panels.map((_, i) => i + 1), family);
}

// The explorer data is generated from the resolved labs; it must be current.
execFileSync(process.execPath, [new URL('gen-mdp-data.mjs', import.meta.url).pathname, '--check'], {
  stdio: ['ignore', 'ignore', 'inherit'],
});
