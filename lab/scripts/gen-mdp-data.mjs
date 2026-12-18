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

// Generates src/data/labMdpData.json, the MDP explorer's data, for every lab in
// src/data/labCatalog.json, from each lab file resolved the way the runtime
// resolves it: authoring sections flattened (superdex/lab/lab_schema.py), the
// "base" lab under the lab's own keys (MergeBase in task_env_config.cpp), and
// the task file's physicsHz and timeLimitS where the lab leaves them at 0
// (TaskEnv::Create in task_env.cpp). Only the families' titles and intros
// (`title`, `swapStory`) are written by hand; they are kept from the file.
//
//   node scripts/gen-mdp-data.mjs           rewrite src/data/labMdpData.json
//   node scripts/gen-mdp-data.mjs --check   exit 1 if it is out of date
//   node scripts/gen-mdp-data.mjs --out F   write to F instead
import {readFileSync, writeFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual} from 'node:util';

const site = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const project = path.resolve(site, '../..');
const dataFile = path.join(site, 'src/data/labMdpData.json');
const catalogFile = path.join(site, 'src/data/labCatalog.json');

// superdex/lab/lab_schema.py LAB_SECTIONS: authoring sections and the keys each owns.
const SECTIONS = {
  embodiment: ['slots', 'robots', 'heldBots'],
  control: ['controlHz', 'actions', 'clipActions', 'actionHoldProbability', 'legacyParity',
    'actionFilters', 'sharedIk', 'faultPolicy'],
  integration: ['physicsHz', 'integrationMethod', 'newtonRelStepTol', 'newtonMaxIter',
    'lineSearchType', 'lineSearchMaxIter', 'contactPairs', 'elastoPlasticFriction',
    'physicsProfile', 'implicitNormalForceForDissipation', 'fittedContactFrictionHessian',
    'contactDamping', 'deskLoad'],
  reset: ['episodeS', 'maxSteps', 'randomInitialStep', 'settleSteps', 'resetSettleSteps', 'dr',
    'dropStartupDr', 'resetValidity', 'resetDepenetration', 'station', 'basePose',
    'poseClasses', 'seed'],
  outputs: ['observations', 'critic', 'measurements', 'jointGroups', 'images', 'records',
    'events', 'commands', 'terminations', 'taskCriteriaAt', 'stateBounds', 'appliedDefaults',
    'senseTiming', 'globals', 'rewards', 'metrics', 'curricula', 'successMetric',
    'objectFrames', 'entities'],
};
// Runtime defaults the explorer shows (LabConfig in task_env_config.h).
const DEFAULT_CONTROL_HZ = 20;
const DEFAULT_INTEGRATOR = 'backward_euler';
// The Swap Robot JSON excerpt: these top-level keys of the lab file as written.
const SNIPPET_FIELDS = ['base', 'scene', 'task', 'robots', 'slots', 'actionFilters', 'actions'];

const readJson = file => JSON.parse(readFileSync(file, 'utf8'));

/** A lab file's keys with its authoring sections flattened (flatten_lab, without variants). */
function readLab(file) {
  const values = {...readJson(file)};
  for (const [section, keys] of Object.entries(SECTIONS)) {
    if (!(section in values)) continue;
    const entries = values[section];
    delete values[section];
    for (const [key, value] of Object.entries(entries)) {
      if (!keys.includes(key)) throw new Error(`${file}: unknown key ${section}.${key}`);
      if (key in values) throw new Error(`${file}: ${key} is set both flat and in ${section}`);
      values[key] = value;
    }
  }
  return values;
}

/** The lab, its base (or null), the merged config and the task file it runs. */
function resolveLab(file) {
  const lab = readLab(file);
  const dir = lab.directory ? path.resolve(path.dirname(file), lab.directory) : path.dirname(file);
  const baseFile = lab.base ? path.resolve(dir, lab.base) : null;
  const base = baseFile ? readLab(baseFile) : null;
  const merged = {...(base ?? {})};
  for (const [key, value] of Object.entries(lab)) {
    if (key !== 'base') merged[key] = value;
  }
  // A base's relative task path is relative to the base (MergeBase rebases it).
  const taskFile = 'task' in lab
    ? path.resolve(dir, lab.task)
    : base?.task ? path.resolve(path.dirname(baseFile), base.task) : null;
  const task = taskFile ? readJson(taskFile) : {};
  return {lab, base, merged, task};
}

/** A number as shown: integers as they are, others to 6 significant digits. */
function num(value) {
  if (typeof value !== 'number') return String(value);
  return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(6)));
}

function range(values) {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  return lo === hi ? num(lo) : `[${num(lo)} .. ${num(hi)}]`;
}

function rates({merged, task}) {
  const controlHz = merged.controlHz ?? DEFAULT_CONTROL_HZ;
  const physicsHz = merged.physicsHz > 0 ? merged.physicsHz : (task.physicsHz ?? null);
  let episodeS = merged.episodeS > 0 ? merged.episodeS : (task.timeLimitS ?? null);
  const maxSteps = merged.maxSteps > 0
    ? merged.maxSteps
    : episodeS ? Math.round(episodeS * controlHz) : null;
  if (merged.maxSteps > 0) episodeS = merged.maxSteps / controlHz;
  const lengthFromLab = merged.maxSteps > 0 || merged.episodeS > 0;
  return {
    controlHz,
    physicsHz,
    substeps: physicsHz ? physicsHz / controlHz : null,
    episodeS,
    maxSteps,
    integrator: merged.integrationMethod || DEFAULT_INTEGRATOR,
    successMetric: merged.successMetric ?? null,
    sources: {
      controlHz: merged.controlHz ? 'lab' : 'runtime default',
      physicsHz: merged.physicsHz > 0 ? 'lab' : physicsHz ? 'task' : null,
      episodeS: lengthFromLab ? 'lab' : episodeS ? 'task' : null,
      integrator: merged.integrationMethod ? 'lab' : 'runtime default',
    },
  };
}

function scale(value) {
  if (!Array.isArray(value)) return num(value ?? 1);
  return `${range(value)} (×${value.length})`;
}

function noise(entry) {
  switch (entry.noise) {
    case 'Uniform':
      return entry.noiseLow === -entry.noiseHigh
        ? `±${num(entry.noiseHigh)}`
        : `U(${num(entry.noiseLow)}, ${num(entry.noiseHigh)})`;
    case 'Gaussian':
      return `N(0, ${num(entry.noiseStd)})`;
    default:
      return null;
  }
}

function distribution(value) {
  if (!Array.isArray(value)) return JSON.stringify(value);
  const [kind, ...args] = value;
  switch (kind) {
    case 'uniform':
    case 'uniform_vec':
      return `U(${num(args[0])}, ${num(args[1])})`;
    case 'log_uniform':
    case 'log_uniform_vec':
      return `logU(${num(args[0])}, ${num(args[1])})`;
    case 'constant':
      return num(args[0]);
    case 'uniform_box': {
      // One U(low, high) per axis: each distinct pair once, with how many axes use it.
      const pairs = new Map();
      args[0].forEach((low, i) => {
        const key = `${num(low)}, ${num(args[1][i])}`;
        pairs.set(key, (pairs.get(key) ?? 0) + 1);
      });
      return pairs.size === 1
        ? `U(${[...pairs.keys()][0]}) (×${args[0].length})`
        : `U per axis: ${[...pairs].map(([pair, count]) => `(${pair}) ×${count}`).join(', ')}`;
    }
    default:
      return JSON.stringify(value);
  }
}

/** The observation's group in the explorer, from its feature path. */
function group(feature, merged) {
  const [head, second = ''] = feature.split('.');
  const slots = Object.values(merged.slots ?? {});
  const robot = new Set([
    'body', 'end_effector', 'dr', 'cage_escape', 'palm', 'palm_tilt', 'pelvis', 'walk_base', 'tcp_from_start',
    'wrist_from_start',
    ...Object.keys(merged.slots ?? {}),
    ...slots.flatMap(slot => Object.keys(slot.controllers ?? {})),
    ...slots.map(slot => slot.bot),
  ]);
  const commands = new Set((merged.commands ?? []).map(command => command.name));
  if (head === 'action') return 'action';
  if (head === 'gravity_from_base' || head === 'push') return 'context';
  // The robot's own feet state, before the foot-contact command of the same name.
  if (head === 'feet' && /^(air_time|height)$/.test(second)) return 'robot';
  if (head === 'feet' && /^(found|force)/.test(second)) return 'object';
  if (commands.has(head) || ['episode', 'progress', 'command_from_start'].includes(head) ||
      /(_to_goal|target_error|tcp_target|target_offset)/.test(second)) {
    return 'goal';
  }
  if (/\.contact\b|other_than/.test(feature)) return 'object';
  if (robot.has(head) || head.startsWith('links:') || head.startsWith('link_') || /_sim$/.test(head)) {
    return 'robot';
  }
  return 'object';
}

function observations({merged}) {
  const actor = merged.observations ?? [];
  const critic = merged.critic ?? [];
  const names = new Set(actor.map(entry => entry.name));
  const row = (entry, criticOnly) => ({
    name: entry.name,
    feature: entry.feature,
    group: group(entry.feature, merged),
    noise: noise(entry),
    history: entry.history ?? null,
    criticOnly,
  });
  return [
    ...actor.map(entry => row(entry, false)),
    ...critic.filter(entry => !names.has(entry.name)).map(entry => row(entry, true)),
  ];
}

function rewards({merged}) {
  const globals = new Map((merged.globals ?? []).map(entry => [entry.name, entry]));
  const curricula = merged.curricula ?? [];
  return (merged.rewards ?? []).map(reward => {
    const global = reward.weightGlobal ? globals.get(reward.weightGlobal) : null;
    return {
      name: reward.name,
      kind: reward.kind,
      // A weight read from a global is that global's eval value (what a trained policy scores).
      weight: global ? (global.eval ?? global.default) : (reward.weight ?? 1),
      weightGlobal: reward.weightGlobal || null,
      curriculum: reward.weightGlobal
        ? (curricula.find(curriculum => curriculum.global === reward.weightGlobal)?.name ?? null)
        : null,
    };
  });
}

function terminations({merged}) {
  return (merged.terminations ?? []).map(entry => ({
    name: entry.name,
    feature: entry.feature,
    condition: entry.thresholds?.length
      ? `${entry.compare} [${entry.thresholds.map(num).join(', ')}]`
      : `${entry.compare} ${num(entry.threshold)}`,
    kind: entry.timeOut ? 'timeout' : 'failure',
    substeps: Boolean(entry.substeps),
  }));
}

function entry(row, file) {
  const resolved = resolveLab(file);
  const {lab, base, merged} = resolved;
  const filters = merged.actionFilters ?? [];
  const excerpt = readJson(file);
  return {
    id: path.basename(file, '.superdex_lab'),
    label: row.name,
    robotTag: row.robot,
    file: row.lab,
    base: lab.base ?? null,
    inheritedKeys: base
      ? Object.keys(base).filter(key => !(key in lab) && key !== 'base').sort()
      : [],
    overrideKeys: Object.keys(lab).filter(key => key !== 'base').sort(),
    rates: rates(resolved),
    slots: Object.entries(merged.slots ?? {}).map(([slot, value]) => ({
      slot,
      bot: value.bot,
      controllers: Object.keys(value.controllers ?? {}).length
        ? Object.entries(value.controllers).map(([name, kind]) => `${name}: ${kind}`).join(', ')
        : 'bot actuators',
      pinnedRoot: Boolean(value.pinnedRoot),
      skinContactBones: Boolean(value.skinContactBones),
    })),
    actionFilters: filters.map(filter => ({
      controller: filter.controller,
      kind: filter.kind,
      collisionGeometry: Boolean(filter.collisionGeometry),
    })),
    actions: (merged.actions ?? []).map(action => ({
      controller: action.controller,
      deltaFrom: action.deltaFrom || 'absolute',
      offset: action.offset || 'initial',
      scale: scale(action.scale),
      clip: action.clip ?? merged.clipActions ?? null,
      clamp: action.jointTargetClamp ?? null,
      ema: action.ema ?? null,
      filter: filters.find(filter => filter.controller === action.controller)?.kind ?? null,
    })),
    observations: observations(resolved),
    actorObsCount: (merged.observations ?? []).length,
    criticObsCount: (merged.critic ?? []).length,
    commands: (merged.commands ?? []).map(({name, kind}) => ({name, kind})),
    rewards: rewards(resolved),
    curricula: (merged.curricula ?? []).map(({name, kind, global}) => ({
      name,
      kind,
      global: global || null,
    })),
    terminations: terminations(resolved),
    // Domain randomization: the lab's dr entries, then its randomize_field events.
    dr: [
      ...(merged.dr ?? []).map(value => ({
        name: value.key,
        target: value.target,
        distribution: distribution(value.distribution),
        temporal: value.temporal,
        operation: value.operation || 'abs',
      })),
      ...(merged.events ?? [])
        .filter(event => event.kind === 'randomize_field' && event.enabled !== false)
        .map(event => ({
          name: event.name,
          target: event.params?.target ?? null,
          distribution: distribution(event.params?.distribution),
          temporal: event.params?.temporal ?? null,
          operation: event.params?.operation || 'abs',
        })),
    ],
    metrics: (merged.metrics ?? []).map(metric => (typeof metric === 'string' ? metric : metric.name)),
    variants: Object.keys(merged.variants ?? {}).sort(),
    swapSnippet: JSON.stringify(
      Object.fromEntries(SNIPPET_FIELDS.filter(key => key in excerpt).map(key => [key, excerpt[key]])),
      null,
      2,
    ),
  };
}

const current = readJson(dataFile);
const catalog = readJson(catalogFile);
const generated = Object.fromEntries(
  Object.entries(catalog).map(([family, rows]) => [
    family,
    {
      title: current[family]?.title ?? family,
      swapStory: current[family]?.swapStory ?? '',
      labs: rows.map(row => entry(row, path.join(project, row.lab))),
    },
  ]),
);

if (process.argv.includes('--check')) {
  const stale = Object.entries(generated).flatMap(([family, {labs}]) =>
    labs
      .filter((lab, i) => !isDeepStrictEqual(lab, current[family]?.labs?.[i]))
      .map(lab => `${family}/${lab.id}`),
  );
  if (stale.length || !isDeepStrictEqual(Object.keys(generated), Object.keys(current))) {
    console.error(`labMdpData.json is out of date (run node scripts/gen-mdp-data.mjs): ${stale.join(', ')}`);
    process.exit(1);
  }
  console.log(`labMdpData.json is up to date (${Object.values(generated).flatMap(f => f.labs).length} labs)`);
} else {
  const out = process.argv.includes('--out')
    ? path.resolve(process.argv[process.argv.indexOf('--out') + 1])
    : dataFile;
  writeFileSync(out, JSON.stringify(generated, null, 2) + '\n');
  console.log(`wrote ${out}`);
}
