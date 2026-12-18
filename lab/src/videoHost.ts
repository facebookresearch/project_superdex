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

/** Hosts that may use the internal video copy. Everywhere else uses the repo files. */
const INTERNAL_HOST = /(^|\.)(internalfb|facebook)\.com$/;

/**
 * The site config's internal-only `key` (a URL prefix that only internal
 * builds set) on internal hosts, else null. It is null during the server
 * render and the first client render, so the HTML and hydration agree.
 */
function useInternalPrefix(key: 'videoPrefix' | 'interactivePrefix'): string | null {
  const isBrowser = useIsBrowser();
  const configured = useDocusaurusContext().siteConfig.customFields?.[key];
  return isBrowser &&
    typeof configured === 'string' &&
    INTERNAL_HOST.test(window.location.hostname)
    ? configured
    : null;
}

/** The video prefix to use on this page, or null for this repo's static/img files. */
export function useVideoPrefix(): string | null {
  return useInternalPrefix('videoPrefix');
}

/**
 * Where the Gallery's interactive replays (`<clip>.html`) are, or null where
 * they can't be reached and the Gallery shows only videos.
 */
export function useInteractivePrefix(): string | null {
  return useInternalPrefix('interactivePrefix');
}

/**
 * URL of `<name>.mp4`. `localRoot` is the useBaseUrl() of the file's
 * static/img folder; `prefix` comes from useVideoPrefix().
 */
export function videoSrc(
  localRoot: string,
  name: string,
  prefix: string | null,
): string {
  return prefix === null
    ? `${localRoot}${name}.mp4`
    : `${prefix}${name.toLowerCase()}.mp4`;
}

/** videoSrc() with this page's prefix, for one video. */
export function useVideoSrc(localRoot: string, name: string): string {
  return videoSrc(localRoot, name, useVideoPrefix());
}
