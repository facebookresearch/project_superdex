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
 * Only add this category when its directory exists: naming a doc id with no
 * backing file fails checkSidebarsDocIds. Guarding on the directory rather than
 * on the page keeps a renamed or retitled page failing loudly. Doc ids come from
 * the `id:` frontmatter field, not the filename.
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
        description: 'Internal documentation for SuperDex Robotics developers.',
      },
      items: [
        'internal/agents',
        'internal/scenes_and_tasks',
        'internal/robot_urdf_export',
        'internal/asset_versioning',
        'internal/asset_catalog_namespaces',
        {
          type: 'category',
          label: 'SuperDex Teleop (Internal)',
          items: ['internal/superdex_teleop/pick_place_loop'],
        },
      ],
    },
  ];
}

/**
 * Sidebars are defined explicitly (rather than filesystem-generated) so the
 * page order is obvious and stable. Two independent sidebars back the two
 * navbar tabs: Docs and Examples.
 */
module.exports = {
  docsSidebar: [
    'overview',
    'getting_started',
    'bots',
    'modifying_bots',
    'bot_skinning',
    'bot_nested_soft_actors',
    'bot_context_lifetime',
    'bot_components',
    {
      type: 'category',
      label: 'Assets',
      link: {type: 'doc', id: 'assets/overview'},
      items: [
        'assets/bot_assets',
        'assets/prefab_assets',
        'assets/scene_assets',
      ],
    },
    'domain_randomization',
    'inverse_kinematics',
    {
      type: 'category',
      label: 'Sensors',
      link: {type: 'doc', id: 'sensors'},
      items: [
        'sensor_graphs',
        'tactile_observations',
        'joint_pose_and_wrench',
        'making_a_sensor',
      ],
    },
    'superdex_scenes',
    'bot_tasks',
    {
      type: 'category',
      label: 'Recorder',
      link: {type: 'doc', id: 'recorder/overview'},
      items: [
        'recorder/reading',
        'recorder/restoring',
        'recorder/shadows',
        'recorder/frame_banks_and_videos',
        'recorder/cpp',
      ],
    },
    {
      type: 'category',
      label: 'SuperDex Teleop',
      link: {type: 'doc', id: 'unreal/overview'},
      items: [
        'unreal/getting_started',
        'unreal/physics',
        'unreal/teleoperation',
        'unreal/recording',
        'unreal/runtime_loading',
        {
          type: 'category',
          label: 'Tutorials',
          items: [
            'unreal/tutorials/editor_scene',
            'unreal/tutorials/roboperator',
            'unreal/tutorials/runtime_scene',
            'unreal/tutorials/quest',
          ],
        },
      ],
    },
    ...internalCategoryItems(),
  ],
  examplesSidebar: [
    'examples/overview',
    {
      type: 'category',
      label: 'Basic',
      items: [
        'examples/basic/loading_a_bot',
        'examples/basic/loading_a_scene',
        'examples/basic/loading_from_urdf',
        'examples/basic/loading_from_mjcf',
      ],
    },
    {
      type: 'category',
      label: 'Control',
      items: [
        'examples/control/jsc_control',
        'examples/control/osc_control',
        'examples/control/ik_pose_control',
        'examples/control/osc_jsc_control',
        'examples/control/bimanual_control',
        'examples/control/recording',
      ],
    },
    {
      type: 'category',
      label: 'Advanced',
      items: ['examples/advanced/custom_components'],
    },
  ],
  apiSidebar: [
    'api_reference/cpp',
    // 'api_reference/c',
    'api_reference/python',
  ],
};
