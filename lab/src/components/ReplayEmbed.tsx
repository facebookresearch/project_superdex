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

import React, {useState} from 'react';
import styles from './ReplayEmbed.module.css';

type ReplayEmbedProps = {
  /** URL to a self-contained replay HTML (pass through `useBaseUrl('/replays/...')`). */
  src: string;
  /** Accessible iframe title describing the rollout. */
  title: string;
  /** Optional poster image URL (`useBaseUrl(...)` or `require(...).default`). When set, shows click-to-load so multiple WebGL2 replays on one page do not contend for contexts. */
  poster?: string;
  /** Optional caption shown beneath the interactive frame. */
  caption?: React.ReactNode;
  /** CSS aspect ratio override (default `'16 / 9'`). */
  aspectRatio?: string;
};

export default function ReplayEmbed({
  src,
  title,
  poster,
  caption,
  aspectRatio = '16 / 9',
}: ReplayEmbedProps) {
  const [loaded, setLoaded] = useState(!poster);

  return (
    <figure className={styles.figure}>
      <div className={styles.frame} style={{aspectRatio}}>
        {loaded ? (
          <iframe
            className={styles.iframe}
            src={src}
            title={title}
            loading="lazy"
            allowFullScreen
          />
        ) : (
          <button
            type="button"
            className={styles.posterWrap}
            onClick={() => setLoaded(true)}
            aria-label={`Launch interactive 3D replay: ${title}`}>
            {poster ? (
              <img className={styles.posterImg} src={poster} alt={title} loading="lazy" />
            ) : null}
            <span className={styles.posterScrim} aria-hidden="true" />
            <span className={styles.launchBtn}>
              <span aria-hidden="true">▶</span> Launch Interactive 3D Rollout
            </span>
          </button>
        )}
      </div>
      <div className={styles.toolbar}>
        {caption ? <figcaption className={styles.caption}>{caption}</figcaption> : <span />}
        <a
          className={styles.openLink}
          href={src}
          target="_blank"
          rel="noopener noreferrer">
          Open full-screen ↗
        </a>
      </div>
    </figure>
  );
}
