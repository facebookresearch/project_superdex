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
import useBaseUrl from '@docusaurus/useBaseUrl';
import Link from '@docusaurus/Link';
import styles from './TaskFamilyGallery.module.css';

const families = [
  {
    id: 'reorientation',
    title: 'Reorientation and Speed Cube',
    poster: '/img/lab/reorientation.webp',
  },
  {id: 'walking', title: 'Walking', poster: '/img/lab/walking.webp'},
  {
    id: 'inhand_rotation_baoding',
    title: 'Rotation and Baoding Balls',
    poster: '/img/lab/baoding.webp',
  },
  {id: 'grasping', title: 'Grasping and Lifting', poster: '/img/lab/grasping.webp'},
  {id: 'throwing', title: 'Throwing', poster: '/img/lab/throwing.webp'},
  {id: 'reaching', title: 'Reaching and Obstacles', poster: '/img/lab/reaching.webp'},
];

function FamilyLink({id, title, poster}: (typeof families)[number]) {
  return (
    <Link className={styles.link} to={`./${id}/`}>
      <img src={useBaseUrl(poster)} alt="" width={960} height={540} />
      <span>{title}&nbsp;<span aria-hidden="true">→</span></span>
    </Link>
  );
}

export default function TaskFamilyGallery() {
  return (
    <nav className={styles.gallery} aria-label="Task families">
      {families.map(family => <FamilyLink key={family.id} {...family} />)}
    </nav>
  );
}
