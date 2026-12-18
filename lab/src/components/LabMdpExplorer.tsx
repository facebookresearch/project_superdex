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

import useBrokenLinks from '@docusaurus/useBrokenLinks';
import React, {useEffect, useState} from 'react';
import {useLocation} from '@docusaurus/router';
import mdpData from '@site/src/data/labMdpData.json';
import styles from './LabMdpExplorer.module.css';
import LabScoring from './LabScoring';

type FamilyId = keyof typeof mdpData;
type TabId = 'summary' | 'obs' | 'actions' | 'rewards' | 'terms' | 'score' | 'json';

type ObsGroup = 'robot' | 'goal' | 'object' | 'action' | 'context';

const OBS_GROUP_META: Record<ObsGroup, {label: string; colorVar: string}> = {
  robot: {label: 'Robot & Joints', colorVar: 'var(--mdp-g-robot)'},
  goal: {label: 'Goal, Command & Progress', colorVar: 'var(--mdp-g-goal)'},
  object: {label: 'Object & Contact', colorVar: 'var(--mdp-g-object)'},
  action: {label: 'Action History', colorVar: 'var(--mdp-g-action)'},
  context: {label: 'World & Randomization', colorVar: 'var(--mdp-g-context)'},
};

const OBS_ORDER: ObsGroup[] = ['robot', 'goal', 'object', 'action', 'context'];

function formatWeight(w: number | null, weightGlobal: string | null): string {
  if (w === null || w === undefined) {
    return weightGlobal ? `global` : '0';
  }
  const abs = Math.abs(w);
  const str = abs >= 100 || abs === 0 ? `${w}` : Number(w.toPrecision(3)).toString();
  return w > 0 ? `+${str}` : str;
}

function barPercent(w: number | null, maxLog: number): number {
  if (!w || w === 0) return 0;
  const val = Math.log10(1 + Math.abs(w));
  return Math.max(4, Math.min(48, (val / Math.max(maxLog, 0.2)) * 48));
}

function RewardChart({
  rewards,
  limit,
}: {
  rewards: Array<{
    name: string;
    kind: string;
    weight: number | null;
    weightGlobal: string | null;
    curriculum: string | null;
  }>;
  limit?: number;
}) {
  const shown = limit ? rewards.slice(0, limit) : rewards;
  const maxLog = Math.max(
    0.5,
    ...shown.map((r) => (r.weight ? Math.log10(1 + Math.abs(r.weight)) : 0)),
  );
  return (
    <div className={styles.rewardChart}>
      {shown.map((r) => {
        const w = r.weight;
        const pct = barPercent(w, maxLog);
        const weightClass =
          w && w > 0
            ? styles.rewardWeightPos
            : w && w < 0
              ? styles.rewardWeightNeg
              : styles.rewardWeightNeutral;
        return (
          <div key={r.name} className={styles.rewardRow}>
            <div className={styles.rewardName}>
              <span className={styles.rewardLabel}>
                {r.name}
                {r.curriculum ? (
                  <>
                    {' '}
                    <span className={styles.badge}>curriculum</span>
                  </>
                ) : null}
              </span>
              <span className={styles.rewardKind}>{r.kind}</span>
            </div>
            <div className={styles.barTrack} aria-hidden="true">
              <div className={styles.barCenter} />
              {w && w > 0 ? (
                <div className={styles.barPos} style={{width: `${pct}%`}} />
              ) : null}
              {w && w < 0 ? (
                <div className={styles.barNeg} style={{width: `${pct}%`}} />
              ) : null}
            </div>
            <span className={weightClass}>
              {formatWeight(w, r.weightGlobal)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export default function TaskFamilyMdpExplorer({
  familyId,
}: {
  familyId: FamilyId;
}) {
  const family = mdpData[familyId];
  const links = useBrokenLinks();
  family.labs.forEach(item => links.collectAnchor(`mdp-${item.id}`));
  // A link to #mdp-<id> (from a family film or the catalog) selects that
  // configuration. The key changes on every navigation, so following the same
  // link again after picking another button still selects it.
  const {hash, key} = useLocation();
  const [labIdx, setLabIdx] = useState(0);
  useEffect(() => {
    const index = family.labs.findIndex(item => hash === `#mdp-${item.id}`);
    if (index !== -1) setLabIdx(index);
  }, [family, hash, key]);
  const [tab, setTab] = useState<TabId>('summary');

  const lab = family.labs[labIdx] ?? family.labs[0];

  const groupedObs = OBS_ORDER.map((g) => ({
    group: g,
    meta: OBS_GROUP_META[g],
    items: lab.observations.filter((o) => o.group === g),
  })).filter((g) => g.items.length > 0);

  return (
    <section
      className={styles.explorer}
      aria-label={`${family.title} resolved MDP explorer`}>
      <div className={styles.topBar}>
        <div className={styles.headerRow}>
          <span className={styles.eyebrow}>
            Explore the MDP
          </span>
        </div>
        <p className={styles.story}>{family.swapStory}</p>
        <div className={styles.switcher}>
          {/* Targets for #mdp-<id> links from the catalog and the family films. */}
          {family.labs.map(item => (
            <span key={item.id} id={`mdp-${item.id}`} className={styles.anchor} />
          ))}
          <label className={styles.pickerLabel} htmlFor={`mdp-picker-${familyId}`}>
            Lab ({family.labs.length})
          </label>
          <select
            id={`mdp-picker-${familyId}`}
            className={styles.picker}
            value={lab.id}
            onChange={event => {
              const idx = family.labs.findIndex(item => item.id === event.target.value);
              if (idx === -1) return;
              setLabIdx(idx);
              // Keep the choice in the address bar for sharing without a
              // router navigation, which would scroll the page to the anchor.
              const {pathname, search} = window.location;
              window.history.replaceState(
                window.history.state,
                '',
                `${pathname}${search}#mdp-${event.target.value}`,
              );
            }}>
            {family.labs.map(item => (
              <option key={item.id} value={item.id}>
                {item.label} · {item.robotTag}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className={styles.body}>
        <div className={styles.metaRow}>
          <h3 className={styles.labTitle} aria-live="polite">{lab.label}</h3>
          <span className={styles.labRobot}>{lab.robotTag}</span>
          <span className={styles.labFile}>{lab.file}</span>
        </div>

        <div className={styles.rates}>
          <div className={styles.rate}>
            <span className={styles.rateKey}>Control</span>
            <span className={styles.rateVal}>
              {lab.rates.controlHz ? `${lab.rates.controlHz} Hz` : '—'}
            </span>
            <span className={styles.rateSub}>
              {lab.rates.substeps ? `${lab.rates.substeps} substeps` : 'policy rate'}
            </span>
          </div>
          <div className={styles.rate}>
            <span className={styles.rateKey}>Physics</span>
            <span className={styles.rateVal}>
              {lab.rates.physicsHz ? `${lab.rates.physicsHz} Hz` : '—'}
            </span>
            <span className={styles.rateSub}>
              {lab.rates.integrator === 'backward_euler'
                ? 'Backward Euler'
                : lab.rates.integrator.toUpperCase()}
              {lab.rates.sources.integrator === 'runtime default' ? ' (runtime default)' : ''}
              {lab.rates.sources.physicsHz === 'task' ? ' · rate set by the task' : ''}
            </span>
          </div>
          <div className={styles.rate}>
            <span className={styles.rateKey}>Episode</span>
            <span className={styles.rateVal}>
              {lab.rates.episodeS ? `${lab.rates.episodeS} s` : '—'}
            </span>
            <span className={styles.rateSub}>
              {lab.rates.maxSteps ? `${lab.rates.maxSteps} steps` : 'horizon'}
              {lab.rates.sources.episodeS === 'task' ? ' · set by the task' : ''}
            </span>
          </div>
          <div className={styles.rate}>
            <span className={styles.rateKey}>Obs. Terms</span>
            <span className={styles.rateVal}>
              {lab.actorObsCount} / {lab.criticObsCount}
            </span>
            <span className={styles.rateSub}>actor / critic</span>
          </div>
          <div className={styles.rate}>
            <span className={styles.rateKey}>Action Slices</span>
            <span className={styles.rateVal}>{lab.actions.length}</span>
            <span className={styles.rateSub}>
              {lab.actionFilters.length > 0
                ? lab.actionFilters.map((f) => f.kind).join(', ')
                : 'direct'}
            </span>
          </div>
          <div className={styles.rate}>
            <span className={styles.rateKey}>Rewards</span>
            <span className={styles.rateVal}>{lab.rewards.length}</span>
            <span className={styles.rateSub}>
              {lab.curricula.length > 0
                ? `${lab.curricula.length} curricula`
                : 'fixed weights'}
            </span>
          </div>
        </div>

        {lab.base ? (
          <div className={styles.inheritStrip}>
            <div>
              <div className={styles.inheritColTitle}>
                Inherited from <code>{lab.base}</code>
              </div>
              <div className={styles.pillRow}>
                {lab.inheritedKeys.map((k) => (
                  <span key={k} className={styles.pill}>
                    {k}
                  </span>
                ))}
              </div>
            </div>
            <div>
              <div className={styles.inheritColTitle}>
                Set in this lab
              </div>
              <div className={styles.pillRow}>
                {lab.overrideKeys.map((k) => (
                  <span key={k} className={styles.pillSwap}>
                    {k}
                  </span>
                ))}
              </div>
            </div>
          </div>
        ) : null}

        <div className={styles.tabs} role="group" aria-label="MDP detail sections">
          {(
            [
              ['summary', 'Overview'],
              ['obs', `Observations (${lab.observations.length})`],
              ['actions', `Actions & Control (${lab.actions.length})`],
              ['rewards', `Rewards (${lab.rewards.length})`],
              ['terms', `Endings & DR (${lab.terminations.length + lab.dr.length})`],
              ['score', 'Scoring'],
              ['json', 'Swap Robot JSON'],
            ] as [TabId, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-pressed={tab === id}
              className={tab === id ? styles.tabActive : styles.tab}
              onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </div>

        {tab === 'summary' && (
          <div className={styles.cardStack}>
            <div className={styles.grid2}>
              <div className={styles.panel}>
                <h4 className={styles.panelTitle}>Embodiment Slot &amp; Action Path</h4>
                <div className={styles.cardStack}>
                  {lab.slots.map((s) => (
                    <div key={s.slot} className={styles.itemCard}>
                      <div className={styles.itemHead}>
                        <span>
                          slot <code>{s.slot}</code> → <code>{s.bot}</code>
                        </span>
                        {s.skinContactBones ? (
                          <span className={styles.badge}>skinContactBones</span>
                        ) : null}
                      </div>
                      <div className={styles.itemMeta}>
                        <span>controllers: {s.controllers}</span>
                      </div>
                    </div>
                  ))}
                  {lab.actions.map((a, idx) => (
                    <div key={`${a.controller}-${idx}`} className={styles.itemCard}>
                      <div className={styles.itemHead}>
                        <span>action → <code>{a.controller}</code></span>
                        {a.filter ? (
                          <span className={styles.badge}>filter: {a.filter}</span>
                        ) : null}
                      </div>
                      <div className={styles.itemMeta}>
                        <span>mode: {a.deltaFrom}</span>
                        <span>scale: {a.scale}</span>
                        {a.clip !== null ? <span>clip: ±{a.clip}</span> : null}
                        {a.clamp ? <span>clamp: {a.clamp}</span> : null}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className={styles.panel}>
                <h4 className={styles.panelTitle}>Commands &amp; Episode Endings</h4>
                <div className={styles.cardStack}>
                  {lab.commands.map((c) => (
                    <div key={c.name} className={styles.itemCard}>
                      <div className={styles.itemHead}>
                        <span>command: <code>{c.name}</code></span>
                        <span className={styles.badge}>{c.kind}</span>
                      </div>
                    </div>
                  ))}
                  {lab.terminations.slice(0, 4).map((t) => (
                    <div key={t.name} className={styles.itemCard}>
                      <div className={styles.itemHead}>
                        <span>{t.name}</span>
                        <span
                          className={
                            t.kind === 'success'
                              ? styles.termTagSuccess
                              : t.kind === 'timeout'
                                ? styles.badge
                                : styles.termTagFail
                          }>
                          {t.kind}
                        </span>
                      </div>
                      <div className={styles.itemMeta}>
                        <code>{t.feature}</code>
                        <span>{t.condition}</span>
                      </div>
                    </div>
                  ))}
                  {lab.terminations.length > 4 ? (
                    <span className={styles.rateSub}>
                      + {lab.terminations.length - 4} more rules in Endings &amp; DR
                    </span>
                  ) : null}
                </div>
              </div>
            </div>

            <div className={styles.panel}>
              <h4 className={styles.panelTitle}>
                Reward Weights (Log Scale)
              </h4>
              <RewardChart rewards={lab.rewards} limit={8} />
              {lab.rewards.length > 8 ? (
                <div className={styles.rateSub} style={{marginTop: '0.45rem'}}>
                  Showing 8 of {lab.rewards.length} terms. Select Rewards for the full list.
                </div>
              ) : null}
            </div>
          </div>
        )}

        {tab === 'obs' && (
          <div>
            <div className={styles.legend}>
              <span className={styles.legendItem}>
                Solid borders mark inputs to both networks.
              </span>
              <span className={styles.legendItem}>
                Dashed borders mark critic-only inputs.
              </span>
              <span className={styles.legendItem}>
                Noise values apply to the actor.
              </span>
            </div>
            <div className={styles.obsGroups}>
              {groupedObs.map(({group, meta, items}) => (
                <div key={group}>
                  <div className={styles.obsGroupHeader}>
                    <span className={styles.dot} style={{background: meta.colorVar}} />
                    <span>{meta.label}</span>
                    <span className={styles.badge}>{items.length}</span>
                  </div>
                  <div className={styles.chipWrap}>
                    {items.map((o) => (
                      <div
                        key={`${o.name}-${o.criticOnly}`}
                        className={o.criticOnly ? styles.obsChipPriv : styles.obsChip}
                        style={{borderLeftColor: meta.colorVar}}
                        title={o.feature}>
                        <span>{o.name}</span>
                        {o.feature && o.feature !== o.name ? (
                          <span className={styles.obsFeat}>{o.feature}</span>
                        ) : null}
                        {o.noise ? (
                          <span className={styles.badgeNoise}>{o.noise}</span>
                        ) : null}
                        {o.history ? (
                          <span className={styles.badge}>×{o.history}</span>
                        ) : null}
                        {o.criticOnly ? (
                          <span className={styles.badgePriv}>critic only</span>
                        ) : null}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {tab === 'actions' && (
          <div className={styles.grid2}>
            <div className={styles.panel}>
              <h4 className={styles.panelTitle}>Action Slices</h4>
              <div className={styles.cardStack}>
                {lab.actions.map((a, idx) => (
                  <div key={`${a.controller}-${idx}`} className={styles.itemCard}>
                    <div className={styles.itemHead}>
                      <span><code>{a.controller}</code></span>
                      {a.filter ? (
                        <span className={styles.badge}>filter: {a.filter}</span>
                      ) : null}
                    </div>
                    <div className={styles.itemMeta}>
                      <span>mode: <strong>{a.deltaFrom}</strong></span>
                      <span>offset: {a.offset}</span>
                      <span>scale: {a.scale}</span>
                      {a.clip !== null ? <span>clip: ±{a.clip}</span> : null}
                      {a.clamp ? <span>clamp: {a.clamp}</span> : null}
                      {a.ema ? <span>ema: {a.ema}</span> : null}
                    </div>
                  </div>
                ))}
              </div>
            </div>
            <div className={styles.panel}>
              <h4 className={styles.panelTitle}>Slots &amp; Action Filters</h4>
              <div className={styles.cardStack}>
                {lab.slots.map((s) => (
                  <div key={s.slot} className={styles.itemCard}>
                    <div className={styles.itemHead}>
                      <span>slot <code>{s.slot}</code></span>
                      <span className={styles.badge}>{s.bot}</span>
                    </div>
                    <div className={styles.itemMeta}>
                      <span>controllers: {s.controllers}</span>
                      {s.pinnedRoot ? <span>pinnedRoot</span> : null}
                      {s.skinContactBones ? <span>skinContactBones</span> : null}
                    </div>
                  </div>
                ))}
                {lab.actionFilters.map((af, idx) => (
                  <div key={`${af.controller}-${idx}`} className={styles.itemCard}>
                    <div className={styles.itemHead}>
                      <span>filter on <code>{af.controller}</code></span>
                      <span className={styles.badge}>{af.kind}</span>
                    </div>
                    <div className={styles.itemMeta}>
                      <span>
                        {af.collisionGeometry
                          ? 'collision geometry enabled'
                          : 'kinematic / trajectory filter'}
                      </span>
                    </div>
                  </div>
                ))}
                {lab.variants.length > 0 ? (
                  <div className={styles.itemCard}>
                    <div className={styles.itemHead}>
                      <span>Named Variants</span>
                    </div>
                    <div className={styles.pillRow} style={{marginTop: '0.3rem'}}>
                      {lab.variants.map((v) => (
                        <span key={v} className={styles.pill}>{v}</span>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            </div>
          </div>
        )}

        {tab === 'rewards' && (
          <div className={styles.cardStack}>
            <div className={styles.panel}>
              <h4 className={styles.panelTitle}>
                Reward Weights (Log Scale) · {lab.rewards.length} Terms
              </h4>
              <RewardChart rewards={lab.rewards} />
            </div>
            {lab.curricula.length > 0 ? (
              <div className={styles.panel}>
                <h4 className={styles.panelTitle}>
                  Curricula ({lab.curricula.length})
                </h4>
                <div className={styles.chipWrap}>
                  {lab.curricula.map((c) => (
                    <div key={c.name} className={styles.obsChip}>
                      <strong>{c.name}</strong>
                      <span className={styles.obsFeat}>{c.kind}</span>
                      {c.global ? <span className={styles.badge}>{c.global}</span> : null}
                    </div>
                  ))}
                </div>
              </div>
            ) : null}
          </div>
        )}

        {tab === 'terms' && (
          <div className={styles.grid2}>
            <div className={styles.panel}>
              <h4 className={styles.panelTitle}>
                Terminations ({lab.terminations.length})
              </h4>
              <div className={styles.cardStack}>
                {lab.terminations.map((t) => (
                  <div key={t.name} className={styles.itemCard}>
                    <div className={styles.itemHead}>
                      <span>{t.name}</span>
                      <span
                        className={
                          t.kind === 'success'
                            ? styles.termTagSuccess
                            : t.kind === 'timeout'
                              ? styles.badge
                              : styles.termTagFail
                        }>
                        {t.kind}
                        {t.substeps ? ' · substeps' : ''}
                      </span>
                    </div>
                    <div className={styles.itemMeta}>
                      <code>{t.feature}</code>
                      <span>{t.condition}</span>
                    </div>
                  </div>
                ))}
                {lab.rates.successMetric ? (
                  <div className={styles.itemCard}>
                    <div className={styles.itemHead}>
                      <span>successMetric</span>
                      <span className={styles.termTagSuccess}>
                        {lab.rates.successMetric}
                      </span>
                    </div>
                  </div>
                ) : null}
              </div>
            </div>

            <div className={styles.panel}>
              <h4 className={styles.panelTitle}>
                Domain Randomization ({lab.dr.length})
              </h4>
              {lab.dr.length === 0 ? (
                <p className={styles.story} style={{marginBottom: 0}}>
                  No physics domain randomization entries in this lab file.
                </p>
              ) : (
                <div className={styles.cardStack}>
                  {lab.dr.map((d, idx) => (
                    <div key={`${d.name}-${idx}`} className={styles.itemCard}>
                      <div className={styles.itemHead}>
                        <span><code>{d.name}</code></span>
                        <span
                          className={
                            d.temporal === 'startup'
                              ? styles.drTagStartup
                              : d.temporal === 'interval'
                                ? styles.drTagInterval
                                : styles.drTagReset
                          }>
                          {d.temporal}
                        </span>
                      </div>
                      <div className={styles.itemMeta}>
                        <span>{d.distribution} ({d.operation})</span>
                        {d.target ? <code>{d.target}</code> : null}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {tab === 'score' && <LabScoring lab={lab} />}

        {tab === 'json' && (
          <div>
            <p className={styles.story}>
              These fields come directly from <code>{lab.file}</code>. They
              describe this robot and its control path. The excerpt omits other
              task settings. Inspect the full resolved configuration with{' '}
              <code>superdex_lab_cli dump --lab {lab.file}</code>.
            </p>
            <pre className={styles.jsonPre} tabIndex={0} aria-label="Robot configuration">
              {lab.swapSnippet}
            </pre>
          </div>
        )}
      </div>
    </section>
  );
}
