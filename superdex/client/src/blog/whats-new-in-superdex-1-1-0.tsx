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

import type { ReactNode } from "react";
import { Link } from "wouter";
import { BlogImage, BlogVideo } from "@/components/BlogFigure";
import { docPageHref } from "@/lib/docs";

const MEDIA = "img/blog/whats-new-in-superdex-1-1-0";

const REPO_URL = "https://github.com/facebookresearch/project_superdex";

function ExternalLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  );
}

export default function WhatsNewInSuperdex110() {
  return (
    <>
      <h2>Teleoperate Virtual Robots in VR</h2>
      <p>
        <strong>
          Collect dexterous demonstrations in simulation with a Meta Quest
          headset. Your hand drives the virtual robot's hand in real time,
          with no physical robot required.
        </strong>
      </p>
      <BlogVideo
        src={`${MEDIA}/teleop_supercut.mp4`}
        width={1280}
        height={720}
        poster={`${MEDIA}/teleop_supercut.webp`}
        label="SuperDex Teleop in action: tracked hands and robot hands turn a puzzle cube, hold a canister, put a plate away, work at a sink, hang headphones, sort blocks and stack paper cups."
        caption="SuperDex Teleop"
      />
      <p>
        <strong>SuperDex Teleop</strong> lets you drive virtual robots,
        simulated with SuperDex Physics and SuperDex Robotics, using XR hand
        tracking, to collect synthetic data.
      </p>
      <p>
        Your hand pose teleoperates the robot through a retargeter framework,
        starting from a SuperDex Studio authored inverse kinematics
        configuration that maps an OpenXR hand pose onto the robot's joints.
        IK configurations can be imported into Unreal and chained together
        with additional input-routing logic, such as clutching gates that let
        you reposition your hand without moving the robot, the way you lift a
        mouse off the desk.
      </p>
      <p>
        The system is designed to be synonymous with teleoperating a real
        robot; the operator and the robot exchange commands and state
        through abstracted TeleopNodes. For virtual teleoperation these nodes
        are implemented in-process, but the optional TeleopNodeZenoh plugin
        can carry data between processes or machines instead, so the interface
        you build for a simulated robot can also drive a real one. Enable
        recording to capture retargeting, control, and simulation state to a
        Rerun episode, alongside channels of your own.
      </p>
      <p>
        Virtual teleoperation runs in real time on Windows over Meta Quest
        Link. SuperDex Teleop has experimental support for native Android
        builds for Meta Quest that run entirely on-device. See{" "}
        <ExternalLink href={docPageHref("robotics", "unreal/overview/")}>
          SuperDex Teleop
        </ExternalLink>{" "}
        to get set up and{" "}
        <ExternalLink href={docPageHref("robotics", "unreal/teleoperation/")}>
          Robotics and Teleoperation
        </ExternalLink>{" "}
        for how the pieces fit together.
      </p>

      <h3>Pose bots with inverse kinematics</h3>
      <p>
        SuperDex 1.1.0 adds inverse kinematics (IK) to SuperDex Robotics, and
        an editor for it within SuperDex Studio. An IK configuration, saved as
        a <code>.superdex_ik</code> file, connects frames on a robot's links to
        goals.
      </p>
      <p>
        In Studio's new IK editor, you can define IK goals for links on your
        robot. In a live preview, you can drag goals or replay recordings in
        the viewport and watch the robot follow as it solves, with plots for
        each solve's time and iterations. In a deployed simulation, the BotIK
        class can load a predefined IK configuration and have SuperDex solve
        the inverse kinematics on runtime-updated goals within a time budget.
        For more details, see{" "}
        <ExternalLink href={docPageHref("robotics", "inverse_kinematics/")}>
          Inverse Kinematics
        </ExternalLink>{" "}
        and the{" "}
        <ExternalLink href={docPageHref("studio", "ik_editor/")}>
          IK Editor
        </ExternalLink>
        .
      </p>
      <BlogVideo
        src={`${MEDIA}/ik_editor.mp4`}
        width={1600}
        height={856}
        poster={`${MEDIA}/ik_editor.webp`}
        label="Studio's IK editor: a robot hand follows a recorded human hand while plots below show each solve's time and iterations."
        caption="IK configurations for the Tesollo DG-5F and Wuji Hand 2 tracking the same hand recording in Studio."
      />

      <h2>Turn Demonstrations into Training Data</h2>
      <p>
        <strong>
          Every teleop session becomes reusable training data. Record it, start
          training from any moment in it, and give policies sensor readings
          with realistic noise and delay.
        </strong>
      </p>

      <h3>Record episodes and start from the middle of one</h3>
      <p>
        We're launching SuperDex Recorder, which records rigid, articulated,
        soft-body and rod state,
        robot controllers and, if you want them, contact forces to Rerun{" "}
        <code>.rrd</code> files.
      </p>
      <p>
        Recordings also work as starting points. <code>FrameBank</code> and{" "}
        <code>EpisodeRestorer</code> bring a scene back to a recorded
        mid-episode state, so a learning curriculum can start rollouts partway
        through a demonstration instead of from the beginning. And{" "}
        <code>rrd_video</code> renders a clip straight from a recording,
        framing the camera for you, without simulating it again.
      </p>

      <h3>Sensing and randomizing</h3>
      <p>
        Two additions to SuperDex Robotics support policy training.{" "}
        <strong>SensorGraph</strong> assembles observations from contact
        forces, joint states and tactile readings, with transforms for
        history, delay and noise. It evaluates only the nodes needed for
        requested outputs, in dependency order each simulation step.
      </p>
      <BlogVideo
        src={`${MEDIA}/tactile_sensors.mp4`}
        width={1280}
        height={688}
        poster={`${MEDIA}/tactile_sensors.webp`}
        label="A robot hand grasping a block, next to per-finger tactile heat maps and plots of each finger's total contact force over time."
        caption="For tactile signals, there is a sensor that exposes the per-vertex forces on an actor's link, and a sensor that exposes the total contact force on that link."
      />
      <p>
        Sensors can be added to the graph that transform the upstream readings
        in many ways, such as adding noise and latency. To support these and
        other stochastic variations in the scene properties,{" "}
        <strong>domain randomization</strong> provides deterministic seeds for
        named quantities and an episode format for recording seeds and sampled
        parameter values, so experiments can track what each episode drew.
      </p>

      <h2>Behaves Like the Real Thing</h2>
      <p>
        <strong>
          Objects held by friction have better grip. Validate your assets
          against the real world and tune them to match.
        </strong>
      </p>

      <h3>No slips: better grips and stable stacks</h3>
      <p>
        Like many simulators, SuperDex used to let a contact resist a sideways
        push only while it slid a little, so objects held by friction never
        stayed perfectly still. Grasps crept out of the hand, and stacked
        objects gradually collapsed.
      </p>
      <p>
        In 1.1.0, SuperDex is launching <strong>elasto-plastic friction</strong>
        , which is enabled by default. Each contact remembers the point where
        it last stuck. A sideways push only flexes it slightly, like a stiff
        spring, and it slides only once the push exceeds the friction limit.
        Below the limit, it holds.
      </p>
      <p>
        The difference shows up wherever friction is necessary for stable
        holds: a masonry arch remains stable, a house of cards stands, and a
        pen held in a grip no longer rotates, while things that should slide
        still slide.
      </p>
      <BlogVideo
        src={`${MEDIA}/friction_masonry_arch.mp4`}
        width={1600}
        height={800}
        poster={`${MEDIA}/friction_masonry_arch.webp`}
        label="Two identical masonry arches side by side. Left, before: the blocks slip and the arch collapses after about four seconds. Right, SuperDex 1.1.0: the arch stands."
        caption="Two identical arches. With the previous default, the blocks slowly slip and the arch collapses. With elasto-plastic friction, the arch stays standing and stable."
      />
      <BlogVideo
        src={`${MEDIA}/friction_house_of_cards.mp4`}
        width={1600}
        height={800}
        poster={`${MEDIA}/friction_house_of_cards.webp`}
        label="Two identical houses of cards side by side. Left, before: the cards slide apart and the house collapses. Right, SuperDex 1.1.0: the house stands."
        caption="Two identical houses of cards. With the previous default, the cards slowly slide apart and collapse. With elasto-plastic friction, the house stands."
      />

      <h3>Tune assets against reality</h3>
      <p>
        <strong>Asset Tuner</strong> is a new workbench for making simulated
        assets behave like real ones. Set up an experiment on a prefab or a
        scene, run it repeatedly with different parameters or solver settings,
        and iterate until you achieve the fidelity you desire. It's available
        in SuperDex Studio and as a command-line tool for agents.
      </p>
      <BlogVideo
        src={`${MEDIA}/tuner_rj45_loads.mp4`}
        width={1280}
        height={720}
        poster={`${MEDIA}/tuner_rj45_loads.webp`}
        label="An RJ45 plug in Asset Tuner: pushed into its socket, pulled while latched, then released by pressing the latch while pulling."
        caption="Asset Tuner applying loads on an RJ45 connector: a 7 N push seats the plug, a 50 N pull checks that the latch holds, and pressing the latch while pulling releases it."
      />
      <BlogVideo
        src={`${MEDIA}/tuner_rj45_real_vs_sim.mp4`}
        width={1600}
        height={900}
        poster={`${MEDIA}/tuner_rj45_real_vs_sim.webp`}
        label="A real RJ45 connector being plugged in and released, next to its simulation in Asset Tuner."
        caption="The real connector and its simulation, side by side."
      />
      <p>
        An experiment applies loads over time, such as pushes, pulls, joint
        efforts and paths, and records what happens at every step, from poses
        and joint angles to contact forces. Each run can change parameters
        without touching the asset itself, and Studio plots the runs side by
        side.
      </p>
      <BlogVideo
        src={`${MEDIA}/scene_tuner.mp4`}
        width={1600}
        height={870}
        poster={`${MEDIA}/scene_tuner.webp`}
        label="A scene tuner in Studio: an FR3 arm picks a block and places it in a two-compartment box, with the arm and gripper keys on a timeline and the runs plotted below."
        caption="A scene tuner showing a repeated run of a pick and place task."
      />
      <p>
        Scene tuners (experimental feature) go a bit further: they can script robots
        with waypoints and judge each run against a task's success and failure
        criteria. Runs can be recorded to Rerun or CSV, and a command-line tool
        runs the same experiments, so scripts and AI agents can sweep
        parameters too. Check out the{" "}
        <ExternalLink href={docPageHref("studio", "asset_tuner/")}>
          Asset Tuner guide
        </ExternalLink>{" "}
        for more.
      </p>

      <h2>Bring Your Robot, Build its World</h2>
      <p>
        <strong>
          Go from a CAD model, URDF, or MJCF file to a teleop-ready asset in
          one toolchain, with agents able to do much of the authoring.
        </strong>
      </p>

      <h3>Export robots from SolidWorks or Siemens NX</h3>
      <p>
        SuperDex CAD Exporter exports SuperDex Bots and SuperDex Prefabs (as
        well as URDF and MJCF files) directly from SolidWorks or Siemens NX,
        using the same meshing tools as SuperDex Studio. This release overhauls its UI so it
        scales properly on low- and high-DPI displays, adds exporting from
        SolidWorks Part documents (in addition to Assemblies), and gives both
        SolidWorks and NX modern installers.
      </p>
      <BlogImage
        src={`${MEDIA}/cad_exporter.webp`}
        fullSize={`${MEDIA}/cad_exporter.png`}
        width={1600}
        height={584}
        alt="A robot arm in SolidWorks next to SuperDex CAD Exporter's link properties and kinematics summary windows."
        caption="Revamped user interface for the Preview and Export windows for SuperDex CAD Exporter."
      />
      <p>
        Do you have a MuJoCo model already? Studio now imports MJCF as a{" "}
        <code>.superdex_bot</code>, and can optionally union links made of
        convex hulls into a single, non-convex geometry with SDFs optimized for
        SuperDex.
      </p>

      <h3>Bots, now with skin in the game</h3>
      <p>
        Bots can now have skins: a single deformable outer mesh spanning
        multiple rigid links. <em>Collision</em> skins give the robot one
        continuous contact surface instead of disjointed pieces, and{" "}
        <em>render</em> skins give it a seamless look as it moves. Updated Wuji
        Hand 2 configurations use detailed collision and render meshes
        generated from 3D scans of the physical hand.
      </p>
      <BlogVideo
        src={`${MEDIA}/wuji_skin.mp4`}
        width={1600}
        height={1042}
        poster={`${MEDIA}/wuji_skin.webp`}
        label="A Wuji Hand 2 with a single skin mesh over its links, flexing its fingers in Studio."
        caption="A skinned Wuji Hand 2 in Studio."
      />

      <h3>Stage the scene in Studio</h3>
      <p>
        SuperDex Studio's Prefab editor supports more SuperDex Physics features, from
        defining and visualizing constraints to adding soft and rod actors with
        visual assets. The Model editor adds polylines and tetrahedral meshing
        for authoring rod and soft-actor geometry. Many of these features are
        agent-friendly through Studio and its supporting CLIs: the examples
        below were created entirely by agents, with Studio and Asset Tuner in
        the loop.
      </p>
      <BlogVideo
        src={`${MEDIA}/studio_prefab_features.mp4`}
        width={1600}
        height={856}
        poster={`${MEDIA}/studio_prefab_features.webp`}
        label="A virtual headphones prefab in Studio's Prefab editor: soft ear cushions and a cable on a stand, with Asset Tuner's loads and plots."
        caption="Virtual headphones prefab demonstrating skinned and constrained soft actors with visual assets."
      />
      <p>
        Then bring your bots and task prefabs together in the new{" "}
        <code>.superdex_scene</code> format in the Scene editor. Author
        permutations of bots, controllers, and tasks, and preview their spawn
        and reset states before you deploy them to teleop data collection or
        training environments.
      </p>
      <BlogImage
        src={`${MEDIA}/kitchen_scene.webp`}
        fullSize={`${MEDIA}/kitchen_scene.png`}
        width={1600}
        height={870}
        alt="Studio's Scene editor showing two robot arms with hands at a kitchen sink under a navy cabinet, with the scene's bots, prefabs and tasks listed in the side panels."
        caption={
          <>
            Two Tianji M6 arms with skinned Wuji hands in a kitchen sink{" "}
            <code>.superdex_scene</code>.
          </>
        }
      />

      <h2>Faster, and Easier to See Why</h2>
      <p>
        <strong>
          Spend less time waiting on simulations and more time understanding
          them.
        </strong>
      </p>
      <p>
        Deformable scenes step noticeably faster in 1.1.0: up to 2.5x for
        shell and cloth scenes, 2.4x for rod scenes, 2.2x for soft scenes, and
        16x for soft actors with contact skins, depending on the specific scene
        settings. SuperDex Physics Debugger's new profiler graphs step times so
        spikes stand out and in single-threaded mode, steps are broken down by
        cost. A new terminal lets you inspect live simulation state and tune
        parameters while the scene runs. Type “help” at the command prompt to
        get started.
      </p>
      <BlogImage
        src={`${MEDIA}/physics_debugger.webp`}
        fullSize={`${MEDIA}/physics_debugger.png`}
        width={1368}
        height={412}
        alt="SuperDex Physics Debugger's profiler: a stacked graph of step times by contact, assembly, linear solve, queries and other, next to the step's timing breakdown and active actor, contact and island counts."
        caption="The new profiler in SuperDex Physics Debugger, breaking each single-threaded step down by cost."
      />

      <h2>The Road Ahead</h2>
      <p>
        <strong>SuperDex 1.1.0</strong> is packed full of new features. More
        capabilities are in development and coming soon.
      </p>
      <p>
        <strong>SuperDex 1.2.0</strong> will bring an upgrade to{" "}
        <strong>SuperDex Lab</strong>, featuring a new framework inspired by
        Isaac Lab and MJLab for training RL policies in SuperDex.
      </p>
      <p>
        <strong>SuperDex 1.3.0</strong> will introduce{" "}
        <strong>SuperDex Renderer</strong>. It's a new, custom raytracer built
        to enable high-throughput vision for sim2real RL training with great
        performance on datacenter class GPUs such as H100 and B300.
      </p>
      <p>Stay tuned for more details.</p>

      <h2>Get SuperDex 1.1.0</h2>
      <p>
        SuperDex 1.1.0 is available now on{" "}
        <ExternalLink href={REPO_URL}>GitHub</ExternalLink>. New to SuperDex?
        Start with <Link href="/get-started">Get Started</Link>.
      </p>
    </>
  );
}
