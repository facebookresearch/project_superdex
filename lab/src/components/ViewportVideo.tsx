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

import React, {useEffect, useRef} from 'react';

type ViewportVideoProps = {
  src: string;
  poster: string;
  ariaLabel: string;
  className?: string;
};

export default function ViewportVideo({
  src,
  poster,
  ariaLabel,
  className,
}: ViewportVideoProps) {
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || typeof IntersectionObserver === 'undefined') return;

    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let visible = false;
    let pausedByUser = false;
    const sync = () => {
      if (!visible || motion.matches) {
        video.pause();
      } else if (!pausedByUser) {
        // Readers can press Play if the browser blocks autoplay.
        void video.play().catch(() => {});
      }
    };
    const rememberPause = () => {
      if (visible && !motion.matches) pausedByUser = true;
    };
    const rememberPlay = () => {
      pausedByUser = false;
    };
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    });
    observer.observe(video);
    motion.addEventListener('change', sync);
    video.addEventListener('pause', rememberPause);
    video.addEventListener('play', rememberPlay);
    return () => {
      observer.disconnect();
      motion.removeEventListener('change', sync);
      video.removeEventListener('pause', rememberPause);
      video.removeEventListener('play', rememberPlay);
    };
  }, [src]);

  return (
    <video
      ref={videoRef}
      src={src}
      poster={poster}
      width={960}
      height={540}
      loop
      muted
      controls
      playsInline
      preload="none"
      aria-label={ariaLabel}
      className={className}
    />
  );
}
