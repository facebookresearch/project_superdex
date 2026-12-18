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

import React from 'react';
import Layout from '@theme/Layout';
import GalleryGrid from '@site/src/components/GalleryGrid';

export default function Gallery() {
  return (
    <Layout title="Gallery" description="One looping clip per released SuperDex Lab policy.">
      <main className="container margin-vert--lg">
        <h1>Gallery</h1>
        <p>
          Each clip shows a trained policy in simulation. Filter by task family, or
          select a clip to play it larger.
        </p>
        <GalleryGrid />
      </main>
    </Layout>
  );
}
