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
import {useDoc} from '@docusaurus/plugin-content-docs/client';
import {CurrentDocLink} from '@site/src/components/VersionedDocLink';
import Admonition from '@theme/Admonition';
import DocItemContent from '@theme-original/DocItem/Content';

function LegacyGymNotice() {
  return (
    <Admonition type="caution" title="Legacy SuperDex Gym">
      SuperDex Gym is planned to be deprecated in a future release in favor
      of <CurrentDocLink docId="lab/overview">SuperDex Lab</CurrentDocLink>.
      Use Lab for new projects.
    </Admonition>
  );
}

export default function Content(props) {
  const {metadata} = useDoc();
  const generatedGymPage =
    metadata.version === 'current' && metadata.id.startsWith('superdex_gym/envs/');
  return (
    <>
      {generatedGymPage && <LegacyGymNotice />}
      <DocItemContent {...props} />
    </>
  );
}
