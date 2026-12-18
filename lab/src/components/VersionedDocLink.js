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
import Link from '@docusaurus/Link';
import {useLayoutDoc, useVersions} from '@docusaurus/plugin-content-docs/client';

export default function VersionedDocLink({docId, ...props}) {
  const doc = useLayoutDoc(docId);
  return doc ? <Link {...props} to={doc.path} /> : null;
}

// The home page shows labs that may not exist in the last stable release.
export function CurrentDocLink({docId, ...props}) {
  const current = useVersions().find(version => version.name === 'current');
  const doc = current?.docs.find(item => item.id === docId);
  if (!doc) throw new Error(`Missing current Lab guide: ${docId}`);
  return <Link {...props} to={doc.path} />;
}
