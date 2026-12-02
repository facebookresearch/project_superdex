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

/*
 * LAYERS — content for the layer entry points on Get Started and in the footer.
 */
import { docHref, TELEOP_DOCS_HREF } from "@/lib/docs";

const ICON_BASE = `${import.meta.env.BASE_URL}img/icons/`;

export type Layer = {
  /** Docs entry point, resolved with docHref() so internal builds link correctly. */
  href: string;
  title: string;
  icon: string;
  blurb: string;
};

export const LAYERS: readonly Layer[] = [
  {
    href: docHref("physics"),
    title: "SuperDex Physics",
    icon: `${ICON_BASE}physics.png`,
    blurb:
      "A contact-first physics engine purpose-built for tactile manipulation, and applicable wherever stable contact and accurate sensing matter. This is the simulation backbone of Project SuperDex.",
  },
  {
    href: docHref("robotics"),
    title: "SuperDex Robotics",
    icon: `${ICON_BASE}robotics.png`,
    blurb:
      "A robotics SDK that provides robot definitions and composition, controllers, sensors, actuators, and the framework that aggregates them into complete simulation configs.",
  },
  {
    href: docHref("studio"),
    title: "SuperDex Studio",
    icon: `${ICON_BASE}studio.png`,
    blurb:
      "A lightweight desktop GUI authoring and visualization application for creating, editing, and validating the simulation assets — robots, meshes, task prefabs, and scenes.",
  },
  {
    href: docHref("lab"),
    title: "SuperDex Lab",
    icon: `${ICON_BASE}lab.png`,
    blurb:
      "The simulation harness that abstracts the Markov decision process and dynamics-constrained optimization underpinning RL, MPC, and system-ID.",
  },
  {
    href: TELEOP_DOCS_HREF,
    title: "SuperDex Teleop",
    icon: `${ICON_BASE}teleoperation.png`,
    blurb:
      "A VR teleoperation toolkit for collecting dexterous demonstrations in simulation with a Meta Quest headset, where the operator's tracked hand drives the robot's hand in real time, with no physical robot required.",
  },
] as const;
