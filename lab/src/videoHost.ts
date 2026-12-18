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

import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import useIsBrowser from '@docusaurus/useIsBrowser';

/**
 * Where the site's videos are served from: a public CDN folder that holds
 * every mp4 the site plays, under its lowercase name. Every video goes
 * through videoSrc(), so moving them changes only this line.
 */
export const VIDEO_PREFIX =
  'https://scontent.xx.fbcdn.net/mci_ab/uap/superdex/?ab_b=m&ab_page=superdex&ab_entry=superdex-lab-web/v1/';

/** URL of the video `<name>.mp4`. */
export function videoSrc(name: string): string {
  return `${VIDEO_PREFIX}${name.toLowerCase()}.mp4`;
}

/** Hosts that can reach the internal-only interactive replays. */
const INTERNAL_HOST = /(^|\.)(internalfb|facebook)\.com$/;

/**
 * Where the Gallery's interactive replays (`<clip>.html`) are, or null where
 * they can't be reached and the Gallery shows only videos. Only internal
 * builds set the prefix, and it applies on internal hosts only. It is null
 * during the server render and the first client render, so the HTML and
 * hydration agree.
 */
export function useInteractivePrefix(): string | null {
  const isBrowser = useIsBrowser();
  const configured = useDocusaurusContext().siteConfig.customFields?.interactivePrefix;
  return isBrowser &&
    typeof configured === 'string' &&
    INTERNAL_HOST.test(window.location.hostname)
    ? configured
    : null;
}
