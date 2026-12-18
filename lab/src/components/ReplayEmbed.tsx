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
import useBaseUrl from '@docusaurus/useBaseUrl';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import styles from './ReplayEmbed.module.css';

type Replay = {
  folder: string;
  poster: string;
  duration: number;
  megabytes: number;
  notice: string;
};

type SceneProps = {
  scene: string;
  title: string;
  folder: string;
};

function ReplayScene({scene, title, folder}: SceneProps) {
  const host = useRef<HTMLDivElement>(null);
  const [error, setError] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const container = host.current;
    if (!container || error) return;

    const player = document.createElement('superdex-scene');
    player.setAttribute('bundle', folder + '/index.json');
    player.setAttribute('src', scene);
    player.setAttribute('scene', 'none');
    player.setAttribute('autoplay', '');
    player.setAttribute('timeline-below', '');
    player.setAttribute('label', '');
    player.setAttribute('aria-label', title);
    const fail = () => setError(true);
    const reveal = () => setReady(true);
    player.addEventListener('superdex-revealed', reveal);
    player.addEventListener('superdex-error', fail);
    container.append(player);

    let script: HTMLScriptElement | undefined;
    if (!customElements.get('superdex-scene')) {
      script = document.createElement('script');
      script.src = folder + '/superdex-embed.js';
      script.onerror = fail;
      document.head.append(script);
    }

    return () => {
      player.removeEventListener('superdex-error', fail);
      player.removeEventListener('superdex-revealed', reveal);
      if (script) script.onerror = null;
      player.remove();
      script?.remove();
    };
  }, [folder, scene, title, error]);

  if (error) {
    return (
      <p role="alert" className={styles.error}>
        The 3D replay could not load. Check your connection and WebGL 2
        support, then close the replay and try again.
      </p>
    );
  }
  return (
    <>
      <div className={styles.scene} ref={host} />
      {!ready && (
        <span className={styles.progress} role="status">
          Loading 3D replay…
        </span>
      )}
    </>
  );
}

export function TaskReplay({scene, title}: {scene: string; title: string}) {
  const {siteConfig} = useDocusaurusContext();
  const catalog = siteConfig.customFields?.labReplays as Record<string, Replay>;
  const replay = catalog?.[scene];
  const folder = useBaseUrl('/' + (replay?.folder ?? ''));
  const [active, setActive] = useState(false);
  if (!replay) return null;

  return (
    <figure className={styles.figure}>
      <div className={active ? styles.activeFrame : styles.frame}>
        {active && <ReplayScene scene={scene} title={title} folder={folder} />}
        <button
          type="button"
          className={active ? styles.close : styles.posterWrap}
          aria-label={
            active
              ? `Close 3D replay of ${title}`
              : `Load 3D replay of ${title}, up to ${replay.megabytes} MB`
          }
          aria-expanded={active}
          onClick={() => setActive(!active)}>
          {active ? 'Close 3D' : (
            <>
              <img
                className={styles.posterImg}
                src={folder + '/' + replay.poster}
                alt=""
                loading="lazy"
              />
              <span className={styles.posterScrim} />
              <span className={styles.launchBtn}>
                Load 3D replay · {replay.megabytes} MB
              </span>
            </>
          )}
        </button>
      </div>
      <figcaption className={styles.toolbar}>
        <span>{title} · {replay.duration} s</span>
        {replay.notice && <strong>{replay.notice}</strong>}
        {active && <span>Drag to orbit, or use two fingers on a touchscreen. Use the timeline to scrub.</span>}
      </figcaption>
    </figure>
  );
}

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
