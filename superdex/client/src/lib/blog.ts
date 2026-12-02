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
 * Blog posts. A post is an entry in blog/posts.json, its metadata, and a
 * component in blog/<slug>.tsx that renders its body. The build also reads
 * posts.json to write each post's index.html (see vite.config.ts).
 */
import { lazy, useLayoutEffect } from "react";
import type { ComponentType, LazyExoticComponent } from "react";
import postsJson from "@/blog/posts.json";

export type BlogPostMeta = {
  slug: string;
  title: string;
  /** ISO date, YYYY-MM-DD. */
  date: string;
  author: string;
  summary: string;
  tags: readonly string[];
  /** Path under the public folder, without a leading slash. */
  cover: string;
};

export type BlogPost = BlogPostMeta & {
  Body: LazyExoticComponent<ComponentType>;
};

const bodies = import.meta.glob<{ default: ComponentType }>("../blog/*.tsx");

/** Newest first. */
export const BLOG_POSTS: readonly BlogPost[] = (postsJson as BlogPostMeta[])
  .map((meta) => {
    const load = bodies[`../blog/${meta.slug}.tsx`];
    if (!load) {
      throw new Error(`Blog post ${meta.slug} has no blog/${meta.slug}.tsx`);
    }
    return { ...meta, Body: lazy(load) };
  })
  .sort((a, b) => b.date.localeCompare(a.date));

export function findPost(slug: string): BlogPost | undefined {
  return BLOG_POSTS.find((post) => post.slug === slug);
}

export function formatPostDate(date: string): string {
  return new Date(`${date}T00:00:00Z`).toLocaleDateString("en-US", {
    year: "numeric",
    month: "long",
    day: "numeric",
    timeZone: "UTC",
  });
}

/** The site title, as in index.html. */
const SITE_TITLE = "Project SuperDex";

/**
 * Titles the tab "<title> | Project SuperDex" while the page is shown, then
 * restores the site title rather than the previous one: the prerendered blog
 * pages ship their own <title>, which would otherwise carry over to the next
 * page. A layout effect, so App's page_view effect reads the new title.
 */
export function useDocumentTitle(title: string | undefined): void {
  useLayoutEffect(() => {
    if (!title) return;
    document.title = `${title} | ${SITE_TITLE}`;
    return () => {
      document.title = SITE_TITLE;
    };
  }, [title]);
}
