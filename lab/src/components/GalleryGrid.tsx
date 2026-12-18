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

import React, {useEffect, useRef, useState} from 'react';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import {useVersions} from '@docusaurus/plugin-content-docs/client';
import catalog from '@site/src/data/labCatalog.json';
import gallery from '@site/src/data/galleryTiles.json';
import {useInteractivePrefix, useVideoPrefix, videoSrc} from '../videoHost';
import styles from './GalleryGrid.module.css';

type Family = keyof typeof catalog;
type Row = (typeof catalog)[Family][number] & {image?: string};
type TileData = {id: string; labs: string[]; clip?: string};

const FAMILIES: [Family, string][] = [
  ['reorientation', 'Reorientation'],
  ['walking', 'Walking'],
  ['inhand_rotation_baoding', 'Rotation & Baoding'],
  ['grasping', 'Grasping'],
  ['throwing', 'Throwing'],
  ['reaching', 'Reaching'],
];

const byLab = new Map<string, {row: Row; family: Family; index: number}>();
for (const [family, rows] of Object.entries(catalog) as [Family, Row[]][]) {
  rows.forEach((row, index) => byLab.set(row.lab, {row, family, index}));
}

function labId(lab: string) {
  return lab.split('/').pop()!.replace('.superdex_lab', '');
}

// One tile per released policy. The first lab is the one the clip shows and
// names the tile; the others are variant labs that the policy also covers.
// Every lab must be in the catalog, and no lab may lead two tiles. Tiles are
// shown in the filter order of their family, then in the catalog order of
// their lead lab, so the catalog is the only ordering source.
const familyOrder = new Map(FAMILIES.map(([family], index) => [family, index]));
const leads = new Set<string>();
export const tiles = (gallery.tiles as TileData[]).map(tile => {
  const [first, ...rest] = tile.labs.map(lab => {
    const hit = byLab.get(lab);
    if (!hit) throw new Error(`Gallery tile ${tile.id}: ${lab} is not in the lab catalog`);
    return hit;
  });
  if (leads.has(first.row.lab)) throw new Error(`Gallery tile ${tile.id}: ${first.row.lab} leads two tiles`);
  leads.add(first.row.lab);
  return {
    ...tile,
    family: first.family,
    row: first.row,
    order: [familyOrder.get(first.family) ?? FAMILIES.length, first.index],
    also: rest.map(hit => hit.row),
  };
}).sort((a, b) => a.order[0] - b.order[0] || a.order[1] - b.order[1]);

type Tile = (typeof tiles)[number];

function useCurrentDocPath(id: string) {
  const current = useVersions().find(version => version.name === 'current');
  const doc = current?.docs.find(item => item.id === id);
  if (!doc) throw new Error(`Missing current Lab guide: ${id}`);
  return doc.path;
}

function TileVideo({tile, onOpen}: {tile: Tile; onOpen: () => void}) {
  const root = useBaseUrl('/img/gallery/');
  const prefix = useVideoPrefix();
  const src = tile.clip ? videoSrc(root, tile.clip, prefix) : null;
  const ref = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const video = ref.current;
    if (!video || typeof IntersectionObserver === 'undefined') return;
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let visible = false;
    const sync = () => {
      if (visible && !motion.matches) {
        void video.play().catch(() => {});
      } else {
        video.pause();
      }
    };
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    });
    observer.observe(video);
    motion.addEventListener('change', sync);
    return () => {
      observer.disconnect();
      motion.removeEventListener('change', sync);
    };
  }, [src]);

  if (!tile.clip) {
    return tile.row.image ? (
      <img
        className={styles.media}
        src={root + tile.row.image + '.webp'}
        alt={`${tile.row.name} with ${tile.row.robot}`}
        loading="lazy"
      />
    ) : (
      <div className={styles.media} aria-hidden="true" />
    );
  }
  return (
    <button
      type="button"
      className={styles.play}
      onClick={onOpen}
      aria-label={`Play ${tile.row.name} larger`}>
      <video
        ref={ref}
        className={styles.media}
        src={src ?? undefined}
        poster={root + tile.clip + '.webp'}
        width={480}
        height={270}
        loop
        muted
        playsInline
        preload="none"
        aria-hidden="true"
      />
    </button>
  );
}

export default function GalleryGrid() {
  const [family, setFamily] = useState<Family | null>(null);
  const [open, setOpen] = useState<Tile | null>(null);
  // On internal hosts the dialog can load the clip's interactive replay (the
  // scene the clip was rendered from) when the reader asks; the video stays
  // the default because a replay's first load is large.
  const interactive = useInteractivePrefix();
  const [showReplay, setShowReplay] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const catalogPath = useCurrentDocPath('lab/environments');
  const trainingPath = useCurrentDocPath('lab/training');
  const root = useBaseUrl('/img/gallery/');
  const prefix = useVideoPrefix();
  const shown = tiles.filter(tile => !family || tile.family === family);

  useEffect(() => {
    if (open) dialog.current?.showModal();
    else dialog.current?.close();
  }, [open]);

  return (
    <>
      <div className={styles.filters} role="group" aria-label="Filter by task family">
        <button type="button" aria-pressed={family === null} onClick={() => setFamily(null)}>
          All
        </button>
        {FAMILIES.map(([key, label]) => (
          <button
            type="button"
            key={key}
            aria-pressed={family === key}
            onClick={() => setFamily(key)}>
            {label}
          </button>
        ))}
      </div>
      <ul className={styles.grid}>
        {shown.map(tile => (
          <li key={tile.id} className={styles.tile}>
            <TileVideo
              tile={tile}
              onOpen={() => {
                setShowReplay(false);
                setOpen(tile);
              }}
            />
            <Link className={styles.name} to={`${catalogPath}#lab-${labId(tile.row.lab)}`}>
              {tile.row.name}
            </Link>
            <div className={styles.robot}>{tile.row.robot}</div>
            {tile.also.length > 0 && (
              <div className={styles.also}>
                Also: {tile.also.map(row => row.name).join('; ')}
              </div>
            )}
          </li>
        ))}
      </ul>
      <p className={styles.footnote}>
        Policies were trained on internal compute; results with the listed settings may
        vary. See{' '}
        <Link to={`${trainingPath}#about-reproducing-our-results`}>
          About reproducing our results
        </Link>
        .
      </p>
      <dialog
        ref={dialog}
        className={styles.dialog}
        onClose={() => setOpen(null)}
        onClick={event => {
          if (event.target === dialog.current) setOpen(null);
        }}
        aria-label={open ? open.row.name : undefined}>
        {open?.clip && (
          <figure>
            {interactive && showReplay ? (
              <iframe
                className={styles.replay}
                src={`${interactive}${open.clip.toLowerCase()}.html`}
                title={`${open.row.name}, interactive replay`}
                allow="fullscreen"
              />
            ) : (
              <video
                src={videoSrc(root, open.clip, prefix)}
                poster={root + open.clip + '.webp'}
                width={960}
                height={540}
                autoPlay
                loop
                muted
                controls
                playsInline
              />
            )}
            <figcaption>
              <strong>{open.row.name}</strong> · {open.row.robot}
              {interactive && (
                <button
                  type="button"
                  className={styles.mode}
                  onClick={() => setShowReplay(!showReplay)}>
                  {showReplay ? 'Show video' : 'Interactive 3D (first load ~15–75 MB)'}
                </button>
              )}
            </figcaption>
          </figure>
        )}
        <button type="button" className={styles.close} onClick={() => setOpen(null)}>
          Close
        </button>
      </dialog>
    </>
  );
}
