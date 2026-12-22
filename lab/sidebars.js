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
        'internal/media_plan',
        {
          type: 'category',
          label: 'SuperDex Gym (Internal)',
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
 * SuperDex Lab is the policy-learning toolkit of Project SuperDex. The
 * SuperDex Lab category documents the C++ task runtime, its task
 * files, the superdex-train trainer, the eval tool and the example tasks. The
 * SuperDex Gym category documents the earlier Gymnasium
 * environments, the RLlib training scripts and the benchmarking tools.
 * Model Predictive Control has its own category.
 */
module.exports = {
  docsSidebar: [
    'overview',
    {
      type: 'category',
      label: 'SuperDex Lab',
      collapsed: false,
      link: {
        type: 'generated-index',
        slug: '/category/superdex-lab',
        description:
          'Train and evaluate RL policies on SuperDex Physics with declarative task files, a C++ runtime and the superdex-train trainer.',
      },
      items: [
        'lab/overview',
        'lab/getting_started',
        'lab/task_files',
        'lab/training',
        'lab/evaluation',
        'lab/extending',
        {
          type: 'category',
          label: 'Environments',
          collapsed: false,
          link: {type: 'doc', id: 'lab/environments'},
          items: [
            'lab/environments/reorientation',
            'lab/environments/walking',
            'lab/environments/inhand_rotation_baoding',
            'lab/environments/grasping',
            'lab/environments/throwing',
            'lab/environments/reaching',
          ],
        },
        'lab/acknowledgements',
      ],
    },
    {
      type: 'category',
      label: 'SuperDex Gym (Legacy)',
      collapsed: true,
      link: {
        type: 'generated-index',
        slug: '/category/superdex-gym',
        description:
          'Earlier Gymnasium Python interface on SuperDex Physics (planned to be deprecated in a future release in favor of SuperDex Lab).',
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
    {
      type: 'category',
      label: 'Model Predictive Control',
      collapsed: false,
      items: ['mpc/intro'],
    },
    ...internalCategoryItems(),
  ],
};
