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
import styles from './LabDiagrams.module.css';

function DownArrow() {
  return (
    <svg
      className={styles.arrowSvg}
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true">
      <path
        d="M8 2.5v10m0 0-3.5-3.5M8 12.5l3.5-3.5"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function RightArrow() {
  return (
    <svg
      className={styles.arrowSvg}
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true">
      <path
        d="M2.5 8h10m0 0L9 4.5M12.5 8 9 11.5"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function LeftArrow() {
  return (
    <svg
      className={styles.arrowSvg}
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true">
      <path
        d="M13.5 8h-10m0 0L7 4.5M3.5 8 7 11.5"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function LabVsGymDiagram() {
  return (
    <figure className={styles.diagram} aria-label="SuperDex Lab vs. SuperDex Gym architecture comparison">
      <div className={styles.diagramHeader}>
        <span className={styles.diagramEyebrow}>Choose Your Interface</span>
        <span className={styles.pillPrimary}>Use SuperDex Lab for new projects</span>
      </div>
      <div className={styles.grid2}>
        <div className={styles.boxAccent}>
          <div className={styles.boxTitle}>
            <span>SuperDex Lab</span>
            <span className={styles.pillPrimary}>Recommended</span>
          </div>
          <p className={styles.boxSub}>
            Declarative JSON tasks + headless C++ runtime shared with real-robot controllers.
          </p>
          <ul className={styles.vsList}>
            <li><strong>mjlab / Isaac Lab MDP as data:</strong> schema-checked <code>.superdex_lab</code> JSON (obs, actions, rewards, events, curricula), <code>base</code> inheritance, and variants</li>
            <li><strong>C++ hot loop:</strong> thread-pooled <code>Collector</code> steps physics, DR, resets, and inline MLP inference</li>
            <li><strong>61 release environments:</strong> arms, grippers, dexterous hands, and humanoids across 15 tasks</li>
            <li><strong>Controllers:</strong> drives <code>superdex_control</code> (JSC, OSC, diff-IK, <code>JointQp</code>) + <code>SensorGraph</code></li>
            <li><strong>Training frameworks:</strong> <code>superdex-train</code> built on <strong>RSL-RL</strong> (PPO, DAgger→PPO), plus CleanRL &amp; Ray/RLlib adapters</li>
          </ul>
        </div>
        <div className={styles.boxMuted}>
          <div className={styles.boxTitle}>
            <span>SuperDex Gym</span>
            <span className={styles.pillWarn}>Planned Deprecation</span>
          </div>
          <p className={styles.boxSub}>
            Earlier Python Gymnasium interface, planned for deprecation in a future release.
          </p>
          <ul className={styles.vsList}>
            <li><strong>Python subclasses:</strong> <code>MochiEnv</code> classes registered as Gymnasium <code>EnvSpec</code> entries</li>
            <li><strong>Python step loop:</strong> steps <code>superdex-robotics</code> via Gymnasium / <code>HybridVectorEnv</code></li>
            <li><strong>3 classic benchmarks:</strong> <code>Ant</code>, <code>CartPole</code>, and <code>HalfCheetah</code></li>
            <li><strong>Controllers:</strong> direct joint actuation through Python wrappers</li>
            <li><strong>Training:</strong> source-only Ray/RLlib scripts in <code>apps/rllib/</code></li>
          </ul>
        </div>
      </div>
      <p className={styles.diagramCaption}>
        Already using Ray/RLlib or CleanRL? SuperDex Lab includes native C++ <code>Collector</code> adapters for both in{' '}
        <code>superdex_lab/examples/integrations/</code>.
      </p>
    </figure>
  );
}

export function LabArchitectureDiagram() {
  return (
    <figure className={styles.diagram} aria-label="SuperDex Lab layered architecture diagram">
      <div className={styles.diagramHeader}>
        <span className={styles.diagramEyebrow}>System Architecture</span>
        <span className={styles.pill}>One Task File · One C++ Runtime · RSL-RL, CleanRL &amp; RLlib</span>
      </div>

      <div className={styles.grid2}>
        <div className={styles.box}>
          <div className={styles.boxTitle}>
            <span>Shared World Assets</span>
            <span className={styles.pill}>Studio &amp; Robotics</span>
          </div>
          <p className={styles.boxSub}>Robots, scenes, sensors, controllers, and task objects authored once.</p>
          <div className={styles.pillRow}>
            <span className={styles.pillMono}>.superdex_scene</span>
            <span className={styles.pillMono}>.superdex_bot</span>
            <span className={styles.pillMono}>.superdex_controller</span>
            <span className={styles.pillMono}>.superdex_task</span>
          </div>
        </div>
        <div className={styles.box}>
          <div className={styles.boxTitle}>
            <span>Declarative Task Config</span>
            <span className={styles.pill}>Schema-Checked JSON</span>
          </div>
          <p className={styles.boxSub}>Slots, observations, actions, rewards, curricula, DR, and variants.</p>
          <div className={styles.pillRow}>
            <span className={styles.pillMono}>.superdex_lab</span>
            <span className={styles.pillMono}>.superdex_learn</span>
            <span className={styles.pillMono}>.superdex_robots</span>
          </div>
        </div>
      </div>

      <div className={styles.vConnector}>
        <DownArrow />
        <span>Loaded once with fail-fast schema validation &amp; base inheritance</span>
      </div>

      <div className={styles.boxAccent}>
        <div className={styles.boxTitle}>
          <span>SuperDex Lab C++ Runtime (<code>superdex-lab</code>)</span>
          <span className={styles.pillPrimary}>Single Headless Process</span>
        </div>
        <div className={styles.grid3}>
          <div className={styles.box}>
            <div className={styles.boxTitle}><span>Collector</span></div>
            <p className={styles.boxSub}>Thread pool stepping N envs in parallel with inline C++ <code>MlpPolicy</code> inference.</p>
          </div>
          <div className={styles.box}>
            <div className={styles.boxTitle}><span>TaskEnv &amp; MDP</span></div>
            <p className={styles.boxSub}>Features, rewards, curricula, <code>randomize_field</code> DR, resets, and NaN / bounds guards.</p>
          </div>
          <div className={styles.box}>
            <div className={styles.boxTitle}><span>Robotics &amp; Physics</span></div>
            <p className={styles.boxSub}><code>superdex_control</code> (JSC, OSC, diff-IK, <code>JointQp</code>), <code>SensorGraph</code>, and SuperDex Physics.</p>
          </div>
        </div>
      </div>

      <div className={styles.vConnectorSplit}>
        <div className={styles.vConnectorItem}>
          <DownArrow />
          <span>Finished rollout windows</span>
        </div>
        <div className={styles.vConnectorItem}>
          <DownArrow />
          <span><code>.superdex_policy</code> + resolved config</span>
        </div>
      </div>

      <div className={styles.grid2}>
        <div className={styles.box}>
          <div className={styles.boxTitle}>
            <span>Python Learners</span>
            <span className={styles.pill}>CPU or CUDA GPU</span>
          </div>
          <p className={styles.boxSub}>Python runs only gradient updates, never per-step environment loops.</p>
          <div className={styles.pillRow}>
            <span className={styles.pillMono}>superdex-train</span>
            <span className={styles.pill}>RSL-RL (PPO &amp; DAgger→PPO)</span>
            <span className={styles.pill}>CleanRL</span>
            <span className={styles.pill}>Ray/RLlib</span>
          </div>
        </div>
        <div className={styles.box}>
          <div className={styles.boxTitle}>
            <span>Standalone C++ Tools</span>
            <span className={styles.pill}>Deterministic &amp; Diffable</span>
          </div>
          <p className={styles.boxSub}>Score policies, test hardware-matched actuators, inspect defaults, and record replays.</p>
          <div className={styles.pillRow}>
            <span className={styles.pillMono}>superdex_eval</span>
            <span className={styles.pillMono}>superdex_lab_cli</span>
            <span className={styles.pillMono}>superdex_record_episodes</span>
          </div>
        </div>
      </div>
    </figure>
  );
}

export function AnyRobotAnyTaskDiagram() {
  return (
    <figure className={styles.diagram} aria-label="Reusing one task definition across different robots and hands">
      <div className={styles.diagramHeader}>
        <span className={styles.diagramEyebrow}>Same Task, Different Embodiments</span>
        <span className={styles.pillPrimary}>Swap Slots in JSON</span>
      </div>

      <div className={styles.matrixStack}>
        <div className={styles.matrixBanner}>
          <div>
            <div className={styles.matrixFamilyName}>Shared Task Definition (<code>*.base.superdex_lab</code>)</div>
            <p className={styles.boxSub}>
              Observations, goals, rewards, terminations, and metrics stay in the base file. Swap <code>slots</code> and <code>scene</code> to run the same task on a different hand, arm, or body.
            </p>
          </div>
          <div className={styles.pillRow} style={{marginTop: 0}}>
            <span className={styles.pillMono}>base</span>
            <span className={styles.pillMono}>slots</span>
            <span className={styles.pillMono}>scene</span>
          </div>
        </div>

        <div className={styles.matrixRow}>
          <div className={styles.matrixFamily}>
            <span className={styles.matrixFamilyName}>In-Hand Reorientation</span>
            <span className={styles.matrixFamilyBase}>wuji_reorient.base.superdex_lab</span>
          </div>
          <div className={styles.chain}>
            <div className={styles.robotChip}>
              Fixed 20-DOF Hand
              <span className={styles.robotChipSub}>Palm-up &amp; palm-down</span>
            </div>
            <span className={styles.chainArrow}>
              <RightArrow /> + Arm
            </span>
            <div className={styles.robotChip}>
              7-DOF Arm + Hand
              <span className={styles.robotChipSub}>Right &amp; mirrored left</span>
            </div>
            <span className={styles.chainArrow}>
              <RightArrow /> Swap Arm
            </span>
            <div className={styles.robotChip}>
              Side-Mount 6-DOF Arm + Hand
              <span className={styles.robotChipSub}>Stand &amp; palm-down</span>
            </div>
          </div>
        </div>

        <div className={styles.matrixRow}>
          <div className={styles.matrixFamily}>
            <span className={styles.matrixFamilyName}>Walking &amp; Locomotion</span>
            <span className={styles.matrixFamilyBase}>Velocity-tracking MDP</span>
          </div>
          <div className={styles.chain}>
            <div className={styles.robotChip}>
              Bipedal Humanoid
              <span className={styles.robotChipSub}>Full-body collision</span>
            </div>
            <span className={styles.chainArrow}>
              <RightArrow /> Remap to 2 fingers
            </span>
            <div className={styles.robotChip}>
              20-DOF Walking Hand
              <span className={styles.robotChipSub}>Skinless &amp; skinned tips</span>
            </div>
            <span className={styles.chainArrow}>
              <RightArrow /> Swap Hand
            </span>
            <div className={styles.robotChip}>
              22-DOF Walking Hand
              <span className={styles.robotChipSub}>Elastomer fingertip pads</span>
            </div>
          </div>
        </div>

        <div className={styles.matrixRow}>
          <div className={styles.matrixFamily}>
            <span className={styles.matrixFamilyName}>Rotation &amp; Baoding Balls</span>
            <span className={styles.matrixFamilyBase}>baoding.base / inhand_rotation.base</span>
          </div>
          <div className={styles.chain}>
            <div className={styles.robotChip}>
              20-DOF Hand
              <span className={styles.robotChipSub}>Fixed palm-up</span>
            </div>
            <span className={styles.chainArrow}>
              <RightArrow /> Swap Hand
            </span>
            <div className={styles.robotChip}>
              22-DOF Tilted Hand
              <span className={styles.robotChipSub}>With ball spin guard</span>
            </div>
            <span className={styles.chainArrow}>
              <RightArrow /> + Arm
            </span>
            <div className={styles.robotChip}>
              Arm + Dexterous Hand
              <span className={styles.robotChipSub}>Coordinated arm &amp; fingers</span>
            </div>
          </div>
        </div>

        <div className={styles.matrixRow}>
          <div className={styles.matrixFamily}>
            <span className={styles.matrixFamilyName}>Grasp, Lift &amp; Throw</span>
            <span className={styles.matrixFamilyBase}>grasp.base / throw.base / lift</span>
          </div>
          <div className={styles.chain}>
            <div className={styles.robotChip}>
              Arms + Parallel Grippers
              <span className={styles.robotChipSub}>6-DOF &amp; 7-DOF lift</span>
            </div>
            <span className={styles.chainArrow}>
              <RightArrow /> Dexterous
            </span>
            <div className={styles.robotChip}>
              Floating 20-DOF Hand
              <span className={styles.robotChipSub}>Grasp, regrasp &amp; throw</span>
            </div>
            <span className={styles.chainArrow}>
              <RightArrow /> + Arm
            </span>
            <div className={styles.robotChip}>
              Shoulder-Mount Arm + Hand
              <span className={styles.robotChipSub}>Full-arm manipulation</span>
            </div>
          </div>
        </div>
      </div>

      <p className={styles.diagramCaption}>
        Assemble a new robot combination in SuperDex Studio and point a lab file&apos;s <code>slots</code> at it—no Python environment subclass needed.
      </p>
    </figure>
  );
}

export function DecisionStepDiagram() {
  return (
    <figure className={styles.diagram} aria-label="Task file composition and C++ decision-step data flow">
      <div className={styles.diagramHeader}>
        <span className={styles.diagramEyebrow}>Inside One C++ Decision Step</span>
        <span className={styles.pill}><code>controlHz</code> × substeps = <code>physicsHz</code></span>
      </div>

      <div className={styles.pipeline}>
        <div className={styles.stepCard}>
          <span className={styles.stepNum}>01</span>
          <span className={styles.stepLabel}>Actions</span>
          <span className={styles.stepDetail}>Slice, clip, scale, offset</span>
        </div>
        <div className={styles.pipeArrow} aria-hidden="true">→</div>
        <div className={styles.stepCard}>
          <span className={styles.stepNum}>02</span>
          <span className={styles.stepLabel}>Action Filters</span>
          <span className={styles.stepDetail}><code>ruckig</code>, <code>diff_ik</code>, <code>joint_qp</code></span>
        </div>
        <div className={styles.pipeArrow} aria-hidden="true">→</div>
        <div className={styles.stepCard}>
          <span className={styles.stepNum}>03</span>
          <span className={styles.stepLabel}>Controllers</span>
          <span className={styles.stepDetail}><code>superdex_control</code> JSC / OSC</span>
        </div>
        <div className={styles.pipeArrow} aria-hidden="true">→</div>
        <div className={styles.stepCard}>
          <span className={styles.stepNum}>04</span>
          <span className={styles.stepLabel}>Physics &amp; Sensors</span>
          <span className={styles.stepDetail}>Substeps + <code>SensorGraph</code></span>
        </div>
        <div className={styles.pipeArrow} aria-hidden="true">→</div>
        <div className={styles.stepCard}>
          <span className={styles.stepNum}>05</span>
          <span className={styles.stepLabel}>MDP Terms</span>
          <span className={styles.stepDetail}>Features, rewards, terminations, NaN guard</span>
        </div>
      </div>

      <p className={styles.diagramCaption}>
        Every block is configured declaratively in <code>.superdex_lab</code> under five typed sections:{' '}
        <code>embodiment</code>, <code>control</code>, <code>integration</code>, <code>reset</code>, and <code>outputs</code>.
      </p>
    </figure>
  );
}

export function TrainingLoopDiagram() {
  return (
    <figure className={styles.diagram} aria-label="SuperDex Lab training loop between C++ Collector and Python Learner">
      <div className={styles.diagramHeader}>
        <span className={styles.diagramEyebrow}>Training Data Flow</span>
        <span className={styles.pill}>Zero Per-Step Python Overhead</span>
      </div>

      <div className={styles.loopGrid}>
        <div className={styles.boxAccent}>
          <div className={styles.boxTitle}>
            <span>C++ Collector (CPU Thread Pool)</span>
          </div>
          <p className={styles.boxSub}>
            Steps <code>--num_envs</code> robots across <code>--threads</code> workers, running physics, controllers, DR, resets, and inline C++ <code>MlpPolicy</code> inference.
          </p>
          <div className={styles.pillRow}>
            <span className={styles.pillMono}>superdex.lab.Collector</span>
            <span className={styles.pillMono}>MlpPolicy</span>
          </div>
        </div>

        <div className={styles.loopArrows}>
          <div className={styles.loopArrowTrack}>
            <RightArrow />
            <span>Rollout window</span>
            <span><code>[T × N]</code> decisions</span>
          </div>
          <div className={styles.loopArrowTrack}>
            <LeftArrow />
            <span>Updated weights</span>
            <span><code>.superdex_policy</code></span>
          </div>
        </div>

        <div className={styles.box}>
          <div className={styles.boxTitle}>
            <span>Python Learner (CPU / CUDA)</span>
          </div>
          <p className={styles.boxSub}>
            Computes advantages and gradient updates across ranks (<code>torchrun</code>), updates curricula, and exports deterministic checkpoints.
          </p>
          <div className={styles.pillRow}>
            <span className={styles.pill}>PPO</span>
            <span className={styles.pill}>DAgger→PPO</span>
            <span className={styles.pill}>CleanRL</span>
            <span className={styles.pill}>RLlib</span>
          </div>
        </div>
      </div>

      <p className={styles.diagramCaption}>
        Optional async workers run alongside training without blocking rollouts: deterministic <code>eval_every</code> scoring and background{' '}
        <code>record_every</code> episode exports to Rerun (<code>.rrd</code>).
      </p>
    </figure>
  );
}

export function TransferPipelineDiagram() {
  return (
    <figure className={styles.diagram} aria-label="superdex_eval actuator transfer sweep pipeline">
      <div className={styles.diagramHeader}>
        <span className={styles.diagramEyebrow}>Actuator &amp; Controller Transfer Testing</span>
        <span className={styles.pillMono}>superdex_eval --transfer</span>
      </div>

      <div className={styles.grid4}>
        <div className={styles.box}>
          <div className={styles.boxTitle}><span>1. <code>lab</code></span></div>
          <p className={styles.boxSub}>Implicit training actuators as written in the lab file.</p>
        </div>
        <div className={styles.box}>
          <div className={styles.boxTitle}><span>2. <code>explicit</code></span></div>
          <p className={styles.boxSub}>Explicit force integration with the same gains and no QP.</p>
        </div>
        <div className={styles.box}>
          <div className={styles.boxTitle}><span>3. <code>explicit@1000</code></span></div>
          <p className={styles.boxSub}>Explicit actuators stepped at 1 kHz hardware control rate.</p>
        </div>
        <div className={styles.boxAccent}>
          <div className={styles.boxTitle}><span>4. <code>robot</code></span></div>
          <p className={styles.boxSub}>Full <code>JSC_V3</code> QP with hardware effort, velocity, and position bounds.</p>
        </div>
      </div>

      <p className={styles.diagramCaption}>
        Replays the exact same seeded episodes and <code>.superdex_policy</code> across all modes, outputting per-mode JSONL plus a comparison table (<code>rows.md</code>) of task success, tracking RMS, saturation, and peak joint speeds.
      </p>
    </figure>
  );
}

export function ExtensionLadderDiagram() {
  return (
    <figure className={styles.diagram} aria-label="Four-level extension ladder in SuperDex Lab">
      <div className={styles.diagramHeader}>
        <span className={styles.diagramEyebrow}>Extension Ladder</span>
        <span className={styles.pill}>Start at Level 1 · Drop Lower Only When Needed</span>
      </div>

      <div className={styles.ladder}>
        <div className={styles.rungFirst}>
          <span className={styles.rungLevel}>Level 1 · Data</span>
          <div>
            <div className={styles.matrixFamilyName}>Edit <code>.superdex_lab</code> &amp; <code>.superdex_learn</code> JSON</div>
            <p className={styles.boxSub}>Swap robot slots, add <code>feature_tanh</code>/<code>weighted_sum</code> rewards, add <code>randomize_field</code> DR, or override <code>variants</code>.</p>
          </div>
          <span className={styles.pillPrimary}>No Code</span>
        </div>

        <div className={styles.rung}>
          <span className={styles.rungLevel}>Level 2 · Assets</span>
          <div>
            <div className={styles.matrixFamilyName}>Compose Robots &amp; Scenes in SuperDex Studio</div>
            <p className={styles.boxSub}>Attach hands to arms, tune collision meshes and sensors, and bind into <code>.superdex_robots</code>.</p>
          </div>
          <span className={styles.pill}>Visual GUI</span>
        </div>

        <div className={styles.rung}>
          <span className={styles.rungLevel}>Level 3 · Python</span>
          <div>
            <div className={styles.matrixFamilyName}>Customize <code>Training</code> or Bring Your Own RL Loop</div>
            <p className={styles.boxSub}>Subclass <code>superdex.learning.trainer.Training</code> or drive <code>Collector</code> via CleanRL / Ray RLlib adapters.</p>
          </div>
          <span className={styles.pill}>Python Only</span>
        </div>

        <div className={styles.rung}>
          <span className={styles.rungLevel}>Level 4 · C++</span>
          <div>
            <div className={styles.matrixFamilyName}>Register New <code>LabKinds</code></div>
            <p className={styles.boxSub}>Add a <code>ComponentKind</code>, <code>TermKind</code>, or <code>CurriculumKind</code> with reflected params — works across every CLI tool.</p>
          </div>
          <span className={styles.pillMono}>LabKinds</span>
        </div>
      </div>
    </figure>
  );
}
