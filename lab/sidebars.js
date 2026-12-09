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

/* eslint-disable */

const fs = require('fs');
const path = require('path');

/**
 * The generated env pages live under `dirName` alongside an `overview.mdx` gallery page
 * and an `_env_sidebar.json` list of env doc ids, both written by apps/docs/gen_mds.py.
 * This builds a category that links to `overview` and lists those env pages, from which
 * Docusaurus derives previous/next pagination. Only reference it when the list exists, so
 * a checkout that has not run gen_mds still builds (naming a doc id with no backing file
 * fails checkSidebarsDocIds).
 */
function generatedEnvsCategory(dirName) {
  const listPath = path.join(__dirname, 'docs', dirName, '_env_sidebar.json');
  if (!fs.existsSync(listPath)) {
    return [];
  }
  return [
    {
      type: 'category',
      label: 'Gallery of Environments',
      link: {type: 'doc', id: `${dirName}/overview`},
      items: JSON.parse(fs.readFileSync(listPath, 'utf8')),
    },
  ];
}

/**
 * Only add this category when its directory exists: naming a doc id with no
 * backing file fails checkSidebarsDocIds. Guarding on the directory rather than
 * on the page keeps a renamed or retitled page failing loudly. A doc id defaults
 * to its path-relative filename, and is overridden by an `id:` frontmatter field
 * — which is why `AGENTS.md` is referenced as `internal/agents`.
 */
function internalCategoryItems() {
  if (!fs.existsSync(path.join(__dirname, 'docs', 'internal'))) {
    return [];
  }
  return [
    {
      type: 'category',
      label: 'Internal',
      link: {
        type: 'generated-index',
        description: 'Internal documentation for SuperDex Lab developers.',
      },
      items: [
        'internal/agents',
        {
          type: 'category',
          label: 'SuperDex Gym (internal)',
          items: [
            'internal/superdex_gym/internal_environments',
            ...generatedEnvsCategory('internal/superdex_gym/envs'),
            'internal/superdex_gym/interactive_viewer',
            'internal/superdex_gym/setup_meta',
            'internal/superdex_gym/benchmarking_meta',
          ],
        },
      ],
    },
  ];
}

/**
 * Sidebars are defined explicitly (rather than filesystem-generated) so the
 * page order is obvious and stable. A single sidebar backs the Docs tab.
 *
 * SuperDex Lab is the umbrella for SuperDex's research & experimentation
 * tooling. The Lab Preview category documents the C++ task runtime, its task
 * files, the superdex-train trainer, the eval tool and the example tasks. The
 * SuperDex Gym category documents the earlier Gymnasium
 * environments, the RLlib training scripts and the benchmarking tools.
 */
module.exports = {
  docsSidebar: [
    'overview',
    {
      type: 'category',
      label: 'Lab Preview',
      collapsed: false,
      link: {type: 'doc', id: 'lab_preview/overview'},
      items: [
        'lab_preview/getting_started',
        'lab_preview/task_files',
        'lab_preview/training',
        'lab_preview/evaluation',
        'lab_preview/environments',
        {
          type: 'category',
          label: 'Example tasks',
          collapsed: false,
          items: [
            'lab_preview/tasks/reach',
            'lab_preview/tasks/lift',
            'lab_preview/tasks/wuji_reorient',
            'lab_preview/tasks/tianji',
            'lab_preview/tasks/walk',
          ],
        },
        'lab_preview/acknowledgements',
      ],
    },
    {
      type: 'category',
      label: 'SuperDex Gym (1.x)',
      collapsed: false,
      link: {
        type: 'generated-index',
        description:
          'SuperDex Physics implementation of the Gymnasium interface — a reinforcement-learning framework for training agent controllers.',
      },
      items: [
        'superdex_gym/intro',
        'superdex_gym/setup',
        'superdex_gym/running_examples',
        ...generatedEnvsCategory('superdex_gym/envs'),
        'superdex_gym/env_reference',
        'superdex_gym/benchmarking',
        'superdex_gym/environments',
        'superdex_gym/batching',
        'superdex_gym/rllib',
        'superdex_gym/render',
        'superdex_gym/visualize_training_history',
      ],
    },
    ...internalCategoryItems(),
  ],
};
