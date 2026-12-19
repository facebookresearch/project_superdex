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

import { createElement, useEffect, useId } from "react";
import type { ReactNode } from "react";
import { Link } from "wouter";
import { BlogImage, BlogVideo, usePrefersReducedMotion } from "@/components/BlogFigure";
import { docPageHref } from "@/lib/docs";

const MEDIA = "img/blog/whats-new-in-superdex-1-2-0";
const EMBED = `${import.meta.env.BASE_URL}news/whats-new-in-superdex-1-2-0/embed`;
const VIDEOS = import.meta.env.VITE_SUPERDEX_120_MEDIA ??
  "https://scontent.xx.fbcdn.net/mci_ab/uap/superdex/?ab_b=m&ab_page=superdex&ab_entry=news_superdex-1-2-0/v1/videos/";
const REPO_URL = "https://github.com/facebookresearch/project_superdex";
const BOARD_DEMO = import.meta.env.VITE_SUPERDEX_NIST_DEMO ??
  `${import.meta.env.BASE_URL}demos/omega-nist-1/`;
const BOARD_DEMO_LABEL = import.meta.env.VITE_SUPERDEX_NIST_DEMO_LABEL ??
  "https://projectsuperdex.com/demos/omega-nist-1/";

function ExternalLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  );
}

function LiveGallery({
  scenes,
  caption,
  autoplay = false,
}: {
  scenes: string[];
  autoplay?: boolean;
  caption?: string;
}) {
  const reducedMotion = usePrefersReducedMotion();
  const hintId = useId();
  const hasReplay = scenes.some((scene) => scene.startsWith("replay/"));
  return (
    <figure className="blog-figure blog-figure-wide">
      <div className="blog-media">
        {createElement("superdex-scene", {
          bundle: `${EMBED}/index.json`,
          autoplay: autoplay && !reducedMotion ? "" : undefined,
          src: scenes[0],
          gallery: scenes.slice(1).join(" "),
          controls: "full",
          "aria-describedby": hintId,
        })}
      </div>
      <div id={hintId} className="blog-embed-hint">
        {hasReplay && "In live scenes, "}
        <span className="blog-embed-hint-mouse">
          {hasReplay ? "drag" : "Drag"} an object to pull it. Drag empty space to orbit.
        </span>{" "}
        <span className="blog-embed-hint-touch">
          {hasReplay ? "drag" : "Drag"} an object with one finger. Use two fingers to orbit or zoom.
        </span>
        {hasReplay && " In NIST Knob Replay, use the timeline to scrub the recording."}
      </div>
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  );
}

export default function WhatsNewInSuperdex120() {
  useEffect(() => {
    if (customElements.get("superdex-scene")) return;
    const script = document.createElement("script");
    script.src = `${EMBED}/superdex-embed.js`;
    document.head.append(script);
    return () => script.remove();
  }, []);

  return (
    <>
      <h2>Train RL Policies with SuperDex Lab</h2>
      <p>
        <strong>Describe a task in a lab file, train a policy, and evaluate
        it.</strong>
      </p>
      <LiveGallery
        autoplay
        scenes={[
          "tasks/cube2x2/wuji_speed_cube_chain_all_be100_wuji22_skinned_rigidtips_train.superdex_lab",
          "tasks/baoding/baoding_wuji_fixed_h2_wmap_bbdamp_wuji22_skinned_settled_rigidtips.superdex_lab",
          "tasks/wuji_reorient/wuji_arm_reorient_fr3_wuji22_skinned_rigidtips.superdex_lab",
          "tasks/g1_velocity_flat/g1_velocity_flat_mjlab_full_collision.superdex_lab",
        ]}
        caption="Policies trained with SuperDex Lab."
      />
      <p>
        <strong>SuperDex</strong> is a research platform and custom physics
        engine for simulating complex, contact-rich interactions involving
        non-convex and soft meshes. These interactions are critical for correctly
        simulating dexterous manipulation for hands like the Wuji Hand, which has
        non-convex geometry all covered by a soft glove. The SuperDex 1.0
        launch featured our SuperDex Physics, SuperDex Robotics, and SuperDex
        Studio core modules, as well as an early alpha of SuperDex Lab.{" "}
        <Link href="/news/whats-new-in-superdex-1-1-0">SuperDex 1.1</Link>{" "}
        added VR teleoperation, improved friction, and new content authoring
        tools. With SuperDex 1.2, we are releasing a major update to SuperDex
        Lab to provide an easy-to-use training pipeline.
      </p>
      <p>
        <strong>SuperDex Lab</strong> is a framework for training and evaluating
        RL policies in SuperDex. Environments are defined in{" "}
        <code>.superdex_lab</code> JSON files and follow conventions similar to
        mjlab and Isaac Lab. It follows mjlab and Isaac Lab’s approach to
        structuring the environment loop, with a runtime optimized for SuperDex.
      </p>
      <BlogVideo
        playOnFirstView
        src={`${VIDEOS}lab-step.819485dcf904.mp4`}
        width={1124}
        height={560}
        poster={`${MEDIA}/lab-step.webp`}
        label="A SuperDex Lab policy step with a Wuji Hand 2.2 rotating Baoding balls."
      />
      <p>
        SuperDex Lab builds on how mjlab and Isaac Lab structure RL tasks,
        letting you define observations, actions, rewards, terminations,
        commands, events, and curricula in validated{" "}
        <code>.superdex_lab</code> JSON files backed by C++. Because lab files
        can inherit from one another and work with SuperDex’s authoring tools,
        trying a new robot combination or task variant is usually just a quick
        file edit. When you need a new building block, you only have to add a
        small C++ component.
      </p>
      <p>SuperDex Lab examples use the following robots:</p>
      <ul>
        <li><strong>Arms:</strong> Franka FR3 v2 | Tianji M6 | i2rt YAM</li>
        <li><strong>Grippers:</strong> Robotiq 2F-85</li>
        <li><strong>Hands:</strong> Wuji 2.2 | Sharpa Wave 01</li>
        <li><strong>Humanoid:</strong> Unitree G1</li>
      </ul>
      <p>
        We’re sharing 12 distinct example tasks with 50+ environment variations.
      </p>
      <BlogVideo
        playOnFirstView
        src={`${VIDEOS}speed-cube-film.5f865ece9b73.mp4`}
        width={1920}
        height={1080}
        poster={`${MEDIA}/speed-cube-film.webp`}
        label="A robot hand solves a 2×2 cube in the Research Pavilion."
      />
      <h3>Easy to Get Started and Use</h3>
      <p>
        We have designed SuperDex Lab to be the best and fastest way to train
        policies using SuperDex simulations, thereby simplifying the adoption of
        SuperDex by the robotics community.
      </p>
      <p>
        Learning code sits on top of SuperDex Lab, decoupled from the
        environments. Train with <code>superdex-train</code>, which uses RSL-RL
        for PPO or DAgger followed by PPO. To use another RL framework, drive
        SuperDex Lab directly; we ship adapters for CleanRL and Ray RLlib.
      </p>
      <h3>Efficient C++ Runtime</h3>
      <p>
        Reinforcement learning requires performance and runtime efficiency.
        SuperDex Physics simulation is C++ code that runs on the CPU. Running
        lockstep batches can result in ~40% performance loss, as fast
        environments sit idle waiting on slow environments to finish.
        Additionally, Python-based runtimes suffer from slow Python code and GIL
        bottlenecks. Avoiding the GIL often requires multi-process which adds
        significant complexity and highly inefficient overhead.
      </p>
      <p>
        SuperDex Lab runs on an efficient C++ runtime that steps an arbitrary
        number of environments across a thread pool in a single process per
        node. Physics simulation is embarrassingly parallel and scales linearly
        on modern datacenter CPUs with 256-cores and across dozens of CPU
        compute nodes. The Lab MDP loop runs in pure C++ to generate batches of
        state transitions without having to step into Python when applying
        actions, resets, and events, or pulling observations from the environment.
        Once a minibatch is collected, it can be handed off to traditional Python
        learning code. Thus, this split keeps the inner-loop fast C++ while
        leveraging the Python ecosystem for learning.
      </p>
      <h3>How Fast is SuperDex Lab?</h3>
      <p>The short answer: plenty fast enough to train RL policies!</p>
      <p>
        The long answer: The robotics community is inconsistent in how it
        reports performance. Some projects report control steps (i.e. 20 Hz
        control) but others report physics steps (i.e. 240 Hz physics). GPU
        physics sim emphasize batch size, but this isn’t a useful metric for CPU
        thread pool systems. Additionally, SuperDex is fully implicit and runs
        many interactions, such as grasps, stably at 60 Hz while other engines
        need to step at 240 Hz or even 500 Hz to avoid slips or drops.
      </p>
      <p>
        Concretely, the SuperDex Lab environments above take about 0.5 to 1.5
        milliseconds per physics step (single-threaded) on a Zen4 CPU from 2022.
        On a 96-core Zen4 server CPU this is on the order of 150,000
        physics steps per second. The full MDP loop, including control, rewards,
        observations, etc., runs at ~40,000 control steps per second on a single
        96-core node. Trivial environments run faster (~100,000 control steps
        per second) and more complex ones run slower (~10,000 control steps).
      </p>
      <p>
        Cloud providers will soon offer 256-core Zen6 CPUs, which should run 4 to
        6 times faster and cost about $10/hr to rent. CPU simulation on modern
        datacenter CPUs can be cost effective and frees the GPU for learning or
        visual rendering.
      </p>
      <h3>SuperDex Lab is in Beta</h3>
      <p>
        SuperDex Lab is a beta release. The architecture is stable; however,
        some details may evolve. We anticipate any migration will be trivial for
        agents to perform. The released environments have not been sim2real
        validated. We’re choosing to release training tools sooner rather than
        later. Stay tuned in 2027 for additional improvements and results.
      </p>
      <h2>Put Live Demos on a Web Page</h2>
      <p>
        SuperDex Web is a new module that enables running SuperDex in the
        browser. It supports:
      </p>
      <ul>
        <li><strong>Replays</strong> recorded with SuperDex Recorder</li>
        <li><strong>Scenes</strong> authored in SuperDex Studio</li>
        <li><strong>Tuners</strong> built by SuperDex Asset Tuner</li>
        <li><strong>Policies</strong> running in full SuperDex Lab</li>
        <li>
          <strong>Custom embeds</strong> designed to meet your unique UX needs
        </li>
      </ul>
      <LiveGallery
        scenes={[
          "prefabs/house_of_cards/tuning/stand.superdex_tuner",
          "prefabs/puzzle_cube/tuning/solve.superdex_tuner",
          "replay/nist-knob",
        ]}
      />
      <p>
        SuperDex Web compiles the full SuperDex stack into WebAssembly,
        including SuperDex Lab. It’s running the exact same C++ code that is
        used by RL training pipelines, Studio authoring tools, and virtual
        teleoperation. Performance in the browser is sufficient for real-time
        demos for most scenes, but is not reflective of standalone native
        performance. SuperDex Web enables easy sharing of results: send a link
        instead of a video, and anyone can interact with the live scene.
      </p>
      <h2>Faster Simulation with Sleeping Islands and More</h2>
      <p>
        Objects that come to rest now go to sleep and have almost zero run-time
        cost. This improves performance by 40% in several real training
        pipelines. This new feature is enabled by default and tuned
        conservatively to ensure correctness.
      </p>
      <p>
        In addition to sleeping islands, SuperDex 1.2 ships a number of other
        performance improvements for rigid, articulated, soft, shell, and rod
        actors. Skinned articulations, soft actors with contact skins, and rods
        in contact are up to 2x faster.
      </p>
      <BlogVideo
        playOnFirstView
        src={`${VIDEOS}sleep.8208ee4fa7ec.mp4`}
        width={1920}
        height={1352}
        poster={`${MEDIA}/sleep.webp`}
        label="Colorful blocks fall onto a tray and settle. The Physics Debugger plots the time per simulation step below the tray."
        caption="Bounding boxes turn from magenta to gray as islands fall asleep. Watch the profiler’s step time follow."
      />
      <h2>Advanced Controllers for Collision Avoidance</h2>
      <p>
        Successful policy deployment depends on the full robotics stack. We’re
        adding <code>superdex_control</code> as a new library within SuperDex
        Robotics. It’s a lightweight C++ control package that runs the exact
        same control logic on virtual and real robots.
      </p>
      <ul>
        <li>
          <strong>Constrained differential inverse kinematics</strong> for
          collision-aware pose tracking.
        </li>
        <li>
          <strong>Actuator-constrained inverse dynamics</strong> for tracking
          generalized acceleration commands.
        </li>
        <li>
          <strong>Domain randomization</strong> of controller parameters and model
          mismatch, such as joint offsets and imperfect gravity or inertial
          compensation.
        </li>
      </ul>
      <p>
        Running the same controller on real and virtual robots is one of the
        keys to narrowing the sim2real gap. GPU simulators typically substitute
        simplified GPU-friendly controllers, which do not behave the same as
        real robot controllers. Because SuperDex runs on the CPU, it can run the
        same C++ controllers as the real robot, including ones that solve
        constrained optimization problems every control step.
      </p>
      <BlogVideo
        playOnFirstView
        src={`${VIDEOS}controllers.058359af94dd.mp4`}
        width={1920}
        height={1080}
        poster={`${MEDIA}/controllers.webp`}
        label="Two robot arms tracking targets with collision avoidance on and off."
      />
      <h2>Attach Soft Bodies to Robots</h2>
      <p>
        In SuperDex Studio, you can now attach passive soft bodies to rigid
        robot links. The soft bodies deform during grasping and can optionally
        be skinned.
      </p>
      <BlogVideo
        playOnFirstView
        src={`${VIDEOS}soft.db5477931044.mp4`}
        width={1920}
        height={1080}
        poster={`${MEDIA}/soft.webp`}
        label="Soft fingertips squeeze an object, gripper jaws bend around a part, and a gloved robot hand closes around a ball."
      />
      <p>
        We’re shipping soft attachments for three robot models: compliant
        fingertips for Allegro V5, soft jaws that approximate a finray effect
        for DexGripper S, and two new configurations for Wuji Hand 2.2—soft
        pads alone or soft pads under a skinned glove. That brings the total
        to six Wuji Hand 2.2 variants:
      </p>
      <ol>
        <li>Rigid Links</li>
        <li>Rigid Links with Rigid Pads</li>
        <li>Skinned Glove over Rigid Links</li>
        <li>Skinned Glove with Rigid Fingertips</li>
        <li>Rigid Links with Soft Pads</li>
        <li>Skinned Glove over Soft Pads</li>
      </ol>
      <BlogImage
        src={`${MEDIA}/wuji.webp`}
        fullSize={`${MEDIA}/wuji.png`}
        width={1856}
        height={1492}
        alt="Six Wuji Hand 2.2 models in two rows, showing the links, pads, and glove for each variant in the order listed above."
      />
      <p>
        Soft pads are an <em>experimental</em> feature and are not
        yet supported in SuperDex Teleop or Unreal. These assets have not gone
        through any formal system identification or characterization. The feature runs in
        roughly real time but is not heavily optimized. We’re releasing this
        early because it’s an example of a capability that SuperDex can uniquely
        offer, and we’d love to see what the community can do with it.
      </p>
      <h2>Truly Sim-Ready NIST Task Board 1</h2>
      <p>
        We are excited to share our implementation of the{" "}
        <ExternalLink href={`${REPO_URL}/tree/main/assets/prefabs/omega_nist`}>NIST Task Board 1 in SuperDex</ExternalLink>.{" "}
        Every individual asset that makes up the task board was meticulously
        hand-crafted in CAD software and exported using{" "}
        <ExternalLink href={docPageHref("studio", "cad_exporter/")}>SuperDex CAD Exporter</ExternalLink>.{" "}
        Assets were built from accurate measurements from real-world objects,
        with emphasis on achieving reasonably accurate interactions between
        parts that interface with each other. The interactions themselves, such
        as the force needed to insert a BNC connector and the torque needed to
        lock it, were calibrated using{" "}
        <ExternalLink href={docPageHref("studio", "asset_tuner/")}>SuperDex Asset Tuner</ExternalLink>.
      </p>
      <p className="[overflow-wrap:anywhere]">
        You can also try solving the NIST Task Board 1 right in your browser here:{" "}
        <ExternalLink href={BOARD_DEMO}>{BOARD_DEMO_LABEL}</ExternalLink>
      </p>
      <BlogVideo
        playOnFirstView
        src={`${VIDEOS}nist.mp4`}
        width={1920}
        height={1080}
        poster={`${MEDIA}/nist.webp`}
        label="A robot arm picks up parts from the kit tray and assembles the board, with close-ups of the contacts between parts."
      />
      <h2>The Road Ahead</h2>
      <p>
        <strong>SuperDex 1.3</strong> will introduce <strong>SuperDex
        Renderer</strong>. It’s a new, custom raytracer built to enable
        high-throughput vision for sim2real RL training with great performance
        on datacenter-class GPUs such as H100 and B300. Stay tuned for more
        details.
      </p>
      <h2>Get SuperDex 1.2</h2>
      <p>
        SuperDex 1.2 is available now on{" "}
        <ExternalLink href={REPO_URL}>GitHub</ExternalLink>.{" "}
        New to SuperDex? Start with{" "}
        <Link href="/get-started">Get Started</Link>.{" "}
        The{" "}
        <ExternalLink href={`${REPO_URL}/blob/stable/CHANGELOG.md`}>changelog</ExternalLink>{" "}
        lists everything else in this release, including API changes.
      </p>
    </>
  );
}
