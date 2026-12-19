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
 * BLOG POST PAGE — /news/<slug>, one post from lib/blog.ts.
 */
import { Suspense, useEffect } from "react";
import { ArrowLeft } from "lucide-react";
import { Link } from "wouter";
import Navbar from "@/components/Navbar";
import FooterSection from "@/components/FooterSection";
import NotFound from "@/pages/NotFound";
import { findPost, formatPostDate, useDocumentTitle } from "@/lib/blog";

const NAV_HEIGHT = 64;

export default function BlogPostPage({ params }: { params: { slug: string } }) {
  const post = findPost(params.slug);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [post]);

  useDocumentTitle(post?.title);

  if (!post) return <NotFound />;

  return (
    <div className="min-h-screen flex flex-col bg-background">
      <Navbar />
      <div style={{ height: NAV_HEIGHT }} />
      <main className="blog-post-layout flex-1 py-12 lg:py-16">
        <div className="container max-w-[52rem]">
          <Link
            href="/news"
            className="inline-flex items-center gap-2 mb-12 text-sm font-medium underline underline-offset-4 text-primary transition-colors hover:text-muted-foreground focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-4"
          >
            <ArrowLeft size={14} aria-hidden="true" />
            All posts
          </Link>

          <article>
            <p className="section-eyebrow mb-4">
              <time dateTime={post.date}>{formatPostDate(post.date)}</time>
            </p>
            <h1
              className="display-heading mb-5"
              style={{ fontSize: "clamp(2.4rem, 5vw, 4rem)" }}
            >
              {post.title}
            </h1>
            <p
              className="body-text max-w-2xl mb-6"
              style={{ fontSize: "1.05rem" }}
            >
              {post.summary}
            </p>
            <div className="flex flex-wrap items-center gap-2 mb-10">
              <span className="text-sm mr-2 text-muted-foreground">
                {post.author}
              </span>
              {post.tags.map((tag) => (
                <span key={tag} className="tag">
                  {tag}
                </span>
              ))}
            </div>
            <hr className="divider mb-10" />

            <div className="blog-prose">
              <Suspense fallback={null}>
                <post.Body />
              </Suspense>
            </div>
          </article>
        </div>
      </main>
      <FooterSection />
    </div>
  );
}
