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
 * BLOG PAGE — standalone tab listing the posts in lib/blog.ts, newest first.
 * Mirrors the standalone-tab pattern: public Navbar + fixed-nav spacer + Footer.
 */
import { useEffect } from "react";
import { ArrowRight } from "lucide-react";
import { Link } from "wouter";
import Navbar from "@/components/Navbar";
import FooterSection from "@/components/FooterSection";
import { BLOG_POSTS, formatPostDate, useDocumentTitle } from "@/lib/blog";

const NAV_HEIGHT = 64;

export default function BlogPage() {
  useDocumentTitle("News");

  useEffect(() => {
    window.scrollTo(0, 0);
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-background">
      <Navbar />
      <div style={{ height: NAV_HEIGHT }} />
      <main className="flex-1 py-12 lg:py-16">
        <div className="container">
          <p className="section-eyebrow mb-4">News</p>
          <h1
            className="display-heading mb-14"
            style={{ fontSize: "clamp(2rem, 3.5vw, 3rem)" }}
          >
            Releases, research and deep dives into SuperDex.
          </h1>

          {BLOG_POSTS.length === 0 ? (
            <p className="body-text" style={{ fontSize: "1rem" }}>
              No posts yet. Check back soon.
            </p>
          ) : (
            <ul className="grid grid-cols-1 gap-6">
              {BLOG_POSTS.map((post) => (
                <li
                  key={post.slug}
                  className="editorial-card blog-card relative grid grid-cols-1 md:grid-cols-[minmax(0,5fr)_minmax(0,6fr)] overflow-hidden"
                >
                  <img
                    src={`${import.meta.env.BASE_URL}${post.cover}`}
                    alt=""
                    className="w-full h-56 md:h-full object-cover bg-muted"
                  />
                  <div className="flex flex-col p-6 lg:p-8">
                    <p className="text-xs mb-3 text-muted-foreground">
                      <time dateTime={post.date}>
                        {formatPostDate(post.date)}
                      </time>
                      {" · "}
                      {post.author}
                    </p>
                    <h2
                      className="display-heading mb-3"
                      style={{ fontSize: "clamp(1.6rem, 2.4vw, 2.2rem)" }}
                    >
                      {/* The link's ::after covers the card, so the whole card is clickable. */}
                      <Link
                        href={`/news/${post.slug}`}
                        className="no-underline after:absolute after:inset-0 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-4"
                      >
                        {post.title}
                      </Link>
                    </h2>
                    <p
                      className="body-text mb-5 flex-1"
                      style={{ fontSize: "0.92rem" }}
                    >
                      {post.summary}
                    </p>
                    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-6">
                      <div className="flex flex-wrap gap-2">
                        {post.tags.map((tag) => (
                          <span key={tag} className="tag">
                            {tag}
                          </span>
                        ))}
                      </div>
                      <span className="link-arrow" aria-hidden="true">
                        Read post <ArrowRight size={12} />
                      </span>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </main>
      <FooterSection />
    </div>
  );
}
