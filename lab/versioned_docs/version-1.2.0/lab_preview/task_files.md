---
title: Task Files
sidebar_label: Task Files
---

# Task Files

A Lab Preview task is data, not code. Six kinds of file describe it:

| File | Describes |
| :---- | :---- |
| `.superdex_scene` | The scene: the base physics scene, the robots each slot may hold, their start poses and controllers |
| `.superdex_bot` | One robot's links, joints and sensors |
| `.superdex_controller` | A controller a robot part can run |
| `.superdex_task` | The task objects and where they start, the physics rate and the time limit |
| `.superdex_lab` | The learning problem: observations, actions, commands, rewards, terminations, metrics, randomization and named variants |
| `.superdex_learn` | The training settings for one algorithm (for PPO, RSL-RL's runner settings) |

The first four describe the world and are shared with SuperDex Robotics and SuperDex Studio. The
last two describe the learning problem. They sit beside the task's assets, in
`assets/tasks/<task>/`. A robots registry, `assets/tasks/robots/lab_robots.superdex_robots`,
names each robot's arm and end effector, the roles of its links (tool, collision links, fingers)
and the controllers each part can run.

All of them are JSON. The loader refuses a key it does not know, a value of the wrong type or an
out-of-range value, and its error message names the key or value. A key you leave out keeps
its default.

## Anatomy of a Lab File: Reach

`assets/tasks/reach/reach_fr3_2f85.superdex_lab` trains an FR3 arm with a 2F-85 gripper to bring
its gripper to a goal above a table. Its parts, in the order the file lists them:

| Key | In Reach |
| :---- | :---- |
| `scene`, `task`, `robots` | The FR3 tabletop scene, `reach.superdex_task` (500 Hz physics, 1 s episodes) and the robots registry |
| `slots` | Which robot fills the scene's `right` slot (`fr3_2f85`), and which controller its arm runs (`jsc_v3`) |
| `controlHz` | 50 decisions a second, so 10 physics steps per decision |
| `actions` | One action slice for the arm: each value moves one joint's target by up to 0.05 rad per unit from the measured joint, clamped to the joint's range |
| `commands` | `goal`: one goal position per episode, drawn in a box above the table |
| `observations` | What the policy sees: arm joints and their speeds, the last action, the gripper and goal positions. Some carry uniform noise |
| `critic` | What the value network sees during training: the same values without noise |
| `terminations` | End the episode if the arm controller faults, or if an arm link presses on the table with more than 10 N |
| `rewards` | Two terms that grow as the gripper nears the goal, one broad and one sharp |
| `metrics` | Numbers logged per episode, such as `reach/episode_success` |
| `variants` | `eval` and `play`: changes to the lab used for scoring and for watching a policy |

Other keys add more: `dr` and `randomize_field` events randomize physical values (friction,
masses, controller gains, delays), `curricula` change a reward's weight during training, and
`events` place objects or push them during an episode. The
[Lift task](./tasks/lift.md) uses some of these.

## Variants

A lab file can name variants, each a small change to the lab as written:

- `train` is the lab as written. Training always uses it.
- `eval` usually turns off the random first step, so every episode starts at the beginning.
- `play` also drops observation noise and the randomization drawn once at startup. Use it to
  watch a policy.

Pass `--variant` to every tool. The tools do not all pick the same variant when you leave it out:
`superdex_eval` and `superdex_lab_cli` run `train`. The one exception is `superdex_eval --describe`,
which takes only the lab file and reads the lab as written.

## Reusing a Lab

A lab can name a `base` lab and change only some keys: each key it sets replaces the base's key
whole. The Wuji reorientation labs do this: each names `wuji_reorient.base.superdex_lab`, the
task they share, and sets its own scene, robots and the keys where it differs.

## How an Episode Ends

Each decision, the first of these that holds ends the episode:

1. A value that is not a finite number (an action, a controller target or the physics state). The
   episode ends as `non_finite`, and training leaves its data out.
2. One of the lab's `terminations` (a failure, under its name).
3. The task file's own failure, then success, rules.
4. A termination marked `timeOut` (a truncation, like the time limit).
5. The time limit.

A controller fault ends the episode by default: with `faultPolicy` `end_episode` (the default),
the episode fails at the end of that decision, named `arm_fault`. With `hold_position` it runs on
unless a termination reads `arm.fault`. Either way the arm holds its position until the next reset.

## Physics Settings

Lab files can set the physics solver for their scene. The settings that matter most:

| Key | Default | What it does |
| :---- | :---- | :---- |
| `integrationMethod` | `backward_euler` | The time integrator, `backward_euler` or `bdf2` |
| `newtonMaxIter` | 4 | The most Newton iterations per physics step |
| `contactDamping` | none | Normal contact damping for every actor that has none |
| `elastoPlasticFriction` | each actor's own (on) | Whether contacts use elasto-plastic friction |

Contact is undamped by default, and many contact-rich steps stop at the 4-iteration cap. A policy
trained with one set of solver settings can score differently under another, so treat these
settings as part of the task. The [SuperDex Physics contact
guide](https://projectsuperdex.com/physics/docs/concepts/contact) explains each one.

## Checking a Lab

Three commands show exactly what a lab will run:

```bash
# Every setting, defaults included
superdex_lab_cli dump --lab LAB.superdex_lab --variant eval
# The physics values it builds, and where each one comes from
superdex_lab_cli engine-defaults --lab LAB.superdex_lab --variant eval
# The policy's observation and action sizes
superdex_eval --describe --lab LAB.superdex_lab
```

Every run also writes the settings it ran beside its output, so you can compare two runs with
`diff`.

## Full Reference

The [Lab runtime reference](https://github.com/facebookresearch/project_superdex/blob/v1.2.0-rc7/superdex_lab/runtime/README.md) lists every lab file key,
every randomizable field, and how to add your own C++ reward, command or event kind. Each example
task's README gives where its constants come from.
