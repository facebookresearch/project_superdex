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
import CodeBlock from '@theme/CodeBlock';
import styles from './LabMdpExplorer.module.css';

type Lab = {
  file: string;
  metrics: string[];
  rates: {successMetric: string | null};
  variants: string[];
};

export default function LabScoring({lab}: {lab: Lab}) {
  const {successMetric} = lab.rates;
  const hasEval = lab.variants.includes('eval');
  return (
    <div className={styles.cardStack}>
      <div className={styles.panel}>
        <h4 className={styles.panelTitle}>Reading the Score</h4>
        {successMetric ? (
          <p className={styles.story}>
            The evaluator counts an episode as successful when{' '}
            <code>{successMetric}</code> exceeds 0.5. The fraction of episodes
            that pass is <code>successRate</code>.
          </p>
        ) : (
          <p className={styles.story}>
            This lab has no <code>successMetric</code>. The evaluator only
            counts explicit success endings, so <code>successRate</code> can
            stay at zero even when the policy performs the task.
          </p>
        )}
        {lab.metrics.length > 0 ? (
          <>
            <h4 className={styles.panelTitle}>Episode Metrics ({lab.metrics.length})</h4>
            <div className={styles.pillRow}>
              {lab.metrics.map(name => (
                <span
                  key={name}
                  className={name === successMetric ? styles.pillSwap : styles.pill}>
                  {name}
                </span>
              ))}
            </div>
          </>
        ) : (
          <p className={styles.story}>
            This training file lists no episode metrics. Use the walking
            evaluation files to measure tracking error and gait.
          </p>
        )}
      </div>
      <div className={styles.panel}>
        <h4 className={styles.panelTitle}>Inspect the Policy Interface</h4>
        <p className={styles.story}>
          Check the observation and action sizes from the repository root
          before loading a policy.
        </p>
        <CodeBlock language="bash" className={styles.command}>
          {`build/bin/superdex_eval --describe --lab ${lab.file}`}
        </CodeBlock>
        <p className={styles.story}>
          {hasEval ? (
            <>This file defines an <code>eval</code> variant for scoring.</>
          ) : (
            <>This file has no <code>eval</code> variant. Omit <code>--variant</code> to use the training settings.</>
          )}{' '}
          <Link to="../../evaluation/#which-number-to-read">
            How to interpret evaluation results →
          </Link>
        </p>
      </div>
    </div>
  );
}
