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

import React, {useState, type ReactNode} from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';
import ViewportVideo from './ViewportVideo';
import {useVideoSrc} from '../videoHost';
import styles from './LabMedia.module.css';

const reels = {
  landing: [
    ['speed-cube', 'Speed Cube', 'A 2×2 solve expands into a grid of simulated tasks. A successful episode.'],
    ['robots', 'Robots', 'Compare walking on feet and fingertips, then watch three ways to turn a cube. The episodes were chosen so that the cuts between them line up.'],
  ],
  reorientation: [
    ['reorientation', 'Side mount', 'Close-up of the side-mounted hand turning the cube in its palm. A successful episode.'],
    ['turn-01', 'Palm up', 'The fingers turn the cube above a fixed palm. A successful episode.'],
    ['turn-02', 'Palm down', 'The hand holds the cube below the palm. The policy averaged 29.7 goals per episode in evaluation.'],
    ['turn-04', '7-DOF arm', 'The wrist and fingers move together. The policy averaged 30.4 goals per episode in evaluation.'],
    ['turn-07', 'Arm, palm down', 'The arm tilts as the hand turns the cube below the palm in a successful episode.'],
  ],
  rotation: [
    ['wuji-rotation', 'Wuji rotation', 'Wuji Hand 2.2 turns the cylinder to a new target orientation in each of five episodes, shown back to back at real speed.'],
    ['baoding', 'Wuji Baoding', 'Watch the fingertips guide one ball past the other. The clip plays recorded 50 Hz samples at half speed with no interpolated frames.'],
    ['sharpa-rotation', 'Sharpa rotation', 'Sharpa Wave turns the cylinder to match the reference beside the hand in each of five episodes, shown back to back at real speed.'],
    ['sharpa-balls', 'Sharpa Baoding', 'The two balls circle each other in the tilted palm in the first six seconds of a successful episode at real speed.'],
  ],
  throwing: [
    ['throw-raised', 'Garbage height', 'A floating hand picks up the cube and throws it into a raised bin beyond the table.'],
    ['throw-floor', 'Free floating', 'A floating hand throws the cube into a bin on the floor.'],
    ['throw-arm', 'Attached to arm', 'The hand on a shoulder-mounted arm throws the cube into a bin on the floor.'],
  ],
} as const;

export default function LabMedia({
  group,
  links = {},
}: {
  group: keyof typeof reels;
  links?: Partial<Record<string, ReactNode>>;
}) {
  const [selected, setSelected] = useState(0);
  const entries = reels[group];
  const [file, title, caption] = entries[selected];
  const root = useBaseUrl('/img/lab/');
  const src = useVideoSrc(root, file);
  return (
    <>
      <figure className={styles.gallery}>
        <ViewportVideo
          key={file}
          className={styles.video}
          src={src}
          poster={root + file + '.webp'}
          ariaLabel={title + '. ' + caption}
        />
        <div
          role="group"
          aria-label="Choose a film"
          data-no-lightbox
          className={group === 'landing' ? styles.films : styles.choices}>
          {entries.map(([slug, label], i) => (
            <button
              type="button"
              key={slug}
              aria-label={`Play ${label}`}
              aria-pressed={selected === i}
              onClick={() => setSelected(i)}>
              {group !== 'landing' && (
                <img src={root + slug + '.webp'} loading="lazy" alt="" />
              )}
              {label}
            </button>
          ))}
        </div>
        <figcaption aria-live="polite">{caption}</figcaption>
      </figure>
      {links[file]}
    </>
  );
}
