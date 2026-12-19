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

/*
 * Captioned media for blog post bodies. `src`, `fullSize` and `poster` are paths
 * under the public folder, or an absolute HTTPS URL for a video. `width` and
 * `height` are the media's pixel size,
 * which keeps the frame's shape while it loads.
 */
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import type { ReactNode } from "react";

const publicUrl = (path: string) => `${import.meta.env.BASE_URL}${path}`;

const VISIBLE_RATIO = 0.5;

const reducedMotionQuery = () =>
  window.matchMedia("(prefers-reduced-motion: reduce)");

function subscribeToReducedMotion(onChange: () => void) {
  const query = reducedMotionQuery();
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
}

// Unlike framer-motion's `useReducedMotion`, which reads the setting only on
// mount, this follows changes the reader makes while the page is open.
export function usePrefersReducedMotion() {
  return useSyncExternalStore(
    subscribeToReducedMotion,
    () => reducedMotionQuery().matches,
  );
}

type MediaProps = {
  src: string;
  width: number;
  height: number;
  caption?: ReactNode;
};

function Figure({
  caption,
  children,
}: {
  caption?: ReactNode;
  children: ReactNode;
}) {
  return (
    <figure className="blog-figure">
      <div className="blog-media">{children}</div>
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  );
}

/**
 * An image that opens at full size in a new tab when clicked or tapped, so
 * screenshots stay legible on phones. `fullSize` is the file the tab opens; make
 * it a PNG or JPEG, since internal Static Docs serves WebP as text/plain, which
 * a tab shows as raw bytes.
 */
export function BlogImage({
  src,
  fullSize,
  width,
  height,
  alt,
  caption,
}: MediaProps & { fullSize: string; alt: string }) {
  return (
    <Figure caption={caption}>
      <a
        href={publicUrl(fullSize)}
        target="_blank"
        rel="noopener noreferrer"
        title="Open full size"
      >
        <img
          src={publicUrl(src)}
          width={width}
          height={height}
          alt={alt}
          loading="lazy"
        />
      </a>
    </Figure>
  );
}

/**
 * By default videos play while half visible. With playOnFirstView they preload,
 * start on first contact with the viewport, and keep looping until paused.
 * Both modes respect reduced motion and a reader's explicit pause.
 */
export function BlogVideo({
  src,
  width,
  height,
  poster,
  label,
  caption,
  playOnFirstView = false,
}: MediaProps & {
  poster: string;
  label: string;
  playOnFirstView?: boolean;
}) {
  const [showControls, setShowControls] = useState(false);
  const ref = useRef<HTMLVideoElement>(null);
  const reducedMotion = usePrefersReducedMotion();
  const readerPaused = useRef(false);
  // Set while this component pauses the video, so its pause event isn't taken
  // for the reader's.
  const autoPausing = useRef(false);

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    const onPause = () => {
      if (autoPausing.current) autoPausing.current = false;
      else readerPaused.current = true;
    };
    const onPlay = () => {
      readerPaused.current = false;
    };
    video.addEventListener("pause", onPause);
    video.addEventListener("play", onPlay);
    return () => {
      video.removeEventListener("pause", onPause);
      video.removeEventListener("play", onPlay);
    };
  }, []);

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    const autoPause = () => {
      if (video.paused || document.pictureInPictureElement === video) return;
      autoPausing.current = true;
      video.pause();
    };
    if (reducedMotion) {
      autoPause();
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        if (playOnFirstView) {
          if (!entry.isIntersecting) return;
          observer.disconnect();
        } else if (entry.intersectionRatio < VISIBLE_RATIO) {
          autoPause();
          return;
        }
        if (!readerPaused.current) {
          // Keep a play button available if the browser blocks muted autoplay.
          video.play().catch(() => setShowControls(true));
        }
      },
      { threshold: playOnFirstView ? 0 : VISIBLE_RATIO },
    );
    observer.observe(video);
    return () => observer.disconnect();
  }, [playOnFirstView, reducedMotion]);

  return (
    <Figure caption={caption}>
      <video
        ref={ref}
        src={src.startsWith("https://") ? src : publicUrl(src)}
        width={width}
        height={height}
        poster={publicUrl(poster)}
        aria-label={label}
        controls={!playOnFirstView || showControls || reducedMotion}
        tabIndex={playOnFirstView ? 0 : undefined}
        onPointerEnter={() => setShowControls(true)}
        onPointerLeave={(event) => {
          if (event.pointerType === "mouse" && !event.currentTarget.matches(":focus-visible")) {
            setShowControls(false);
          }
        }}
        onFocus={() => setShowControls(true)}
        onBlur={(event) => {
          if (!event.currentTarget.matches(":hover")) setShowControls(false);
        }}
        loop
        muted
        playsInline
        preload={playOnFirstView ? "auto" : "none"}
      />
    </Figure>
  );
}
