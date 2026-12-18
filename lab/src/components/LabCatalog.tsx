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
import React, {createContext, useContext, useEffect, useState} from 'react';
import Link from '@docusaurus/Link';
import {useLocation} from '@docusaurus/router';
import useBaseUrl from '@docusaurus/useBaseUrl';
import {useLayoutDoc} from '@docusaurus/plugin-content-docs/client';
import {FigureVideo} from './Figure';
import {useVideoSrc} from '../videoHost';
import labs from '@site/src/data/labCatalog.json';
import styles from './LabCatalog.module.css';

type Family = keyof typeof labs;
type Lab = (typeof labs)[Family][number] & {
  image?: string;
  panel?: {
    position: number;
    label: string;
    selection?: string;
    result?: string;
  };
};

function labId(row: Lab) {
  return row.lab.split('/').pop()!.replace('.superdex_lab', '');
}

const allLabs = Object.values(labs).flat();
const Matches = createContext<Set<string> | null>(null);

export function Catalog({children}: {children: React.ReactNode}) {
  const [query, setQuery] = useState('');
  const {hash} = useLocation();

  // Show all labs when a reader jumps to a heading.
  useEffect(() => setQuery(''), [hash]);

  const terms = query.toLowerCase().trim().split(/\s+/);
  const matches = new Set(
    allLabs
      .filter(row => {
        const text = [row.name, row.robot, row.task, row.origin, row.lab, row.learn]
          .join(' ')
          .toLowerCase();
        return terms.every(term => text.includes(term));
      })
      .map(row => row.lab),
  );

  return (
    <Matches.Provider value={matches}>
      <div className={styles.search} role="search" aria-label="Release labs">
        <label htmlFor="lab-filter">Find a Lab</label>
        <span role="status" aria-atomic="true">
          {query.trim() ? `${matches.size} matching` : ''}
        </span>
        <input
          type="search"
          id="lab-filter"
          value={query}
          onChange={event => setQuery(event.currentTarget.value)}
          placeholder="Task, robot, or file name"
        />
        <button type="button" disabled={!query} onClick={() => setQuery('')}>
          Clear
        </button>
      </div>
      {matches.size === 0 && (
        <p>No matching labs. Try a task like “walking” or a file suffix like “industrial”.</p>
      )}
      {children}
    </Matches.Provider>
  );
}

function LabEntry({row, family}: {row: Lab; family: Family}) {
  const id = `lab-${labId(row)}`;
  useBrokenLinks().collectAnchor(id);
  const {hash} = useLocation();
  const posters = useBaseUrl('/img/gallery/');
  return (
    <li className={styles.entry} id={id}>
      <div>
        <Link className={styles.title} to={row.href}>{row.name}</Link>
        <div className={styles.robot}>{row.robot}</div>
        <div>{row.task}</div>
        <Link className={styles.inspect} to={`./${family}/#mdp-${labId(row)}`}>
          Inspect MDP →
        </Link>
        <details className={styles.files} open={hash === `#${id}`}>
          <summary>Files and origin</summary>
          <code>{row.lab}</code>
          <code>{row.learn}</code>
          <span>Based on {row.origin}</span>
        </details>
      </div>
      {row.image && (
        <img
          className={styles.still}
          src={`${posters}${row.image}.webp`}
          alt={`${row.name} with ${row.robot}`}
          width={180}
          height={101}
          loading="lazy"
        />
      )}
    </li>
  );
}

export function FamilyLabs({
  family,
  children,
}: {
  family: Family;
  children: React.ReactNode;
}) {
  const matches = useContext(Matches);
  const results = labs[family].filter(row => !matches || matches.has(row.lab));
  if (!results.length) return null;

  return (
    <section className={styles.family}>
      {children}
      <ul className={styles.list}>
        {results.map(row => <LabEntry key={row.lab} row={row} family={family} />)}
      </ul>
    </section>
  );
}

export function FamilyFilm({
  family,
  alt,
  caption,
}: {
  family: Family;
  alt: string;
  caption: string;
}) {
  const guide = useLayoutDoc(`lab/environments/${family}`);
  const catalog = useLayoutDoc('lab/environments');
  const panels = (labs[family] as Lab[])
    .flatMap(row => row.panel ? [{...row.panel, row}] : [])
    .sort((a, b) => a.position - b.position);
  const file = family === 'inhand_rotation_baoding' ? 'baoding' : family;
  const src = useVideoSrc(useBaseUrl('/img/lab/'), file);
  const poster = useBaseUrl(`/img/lab/${file}.webp`);
  if (!guide || !catalog) return null;
  return (
    <FigureVideo
      src={src}
      poster={poster}
      alt={alt}
      maxWidth={800}
      caption={
        <>
          <span className={styles.panels}>
            {panels.map(({row, label, selection, result}) => (
              <span key={row.lab} className={styles.panel}>
                <Link to={`${guide.path}#mdp-${labId(row)}`}>
                  <strong>{label}</strong>
                  <span>View MDP →</span>
                </Link>
                <span>{selection ?? 'A successful episode'}</span>
                {result && <span className={styles.result}>{result}</span>}
              </span>
            ))}
          </span>
          {caption}
        </>
      }
    />
  );
}
