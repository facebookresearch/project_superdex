# SuperDex Lab runtime: tasks as data

A researcher sees five file kinds in Lab: **scene**, **bot**, **controller**, **lab** and **learn**.
The first three describe the world (`.superdex_scene`, `.superdex_bot`, `.superdex_controller`;
`.superdex_task` remains for standalone SuperDex Robotics / Unreal teleop scenes and is retired from
lab configs). Two describe the learning problem, one per task and one per task and algorithm, beside
the task's assets (`assets/tasks/<task>/`):

| File | Read by | Holds |
|---|---|---|
| `<task>.superdex_lab` | the C++ runtime (`LoadLabFile`, `runtime/include/superdex_lab/task_env_config.h`) | episode `objects`, `criteria`, `physicsHz`, `episodeS`, observations, actions, events and commands, rewards, terminations, curricula, metrics, DR, variants, and leaf `labOverrides` |
| `<task>.<algorithm>.superdex_learn` | the trainer | the algorithm's settings in its own config schema, plus run options |

| Task | Lab | Learn files |
|---|---|---|
| `yam_lift_cube` | `yam_lift_cube/yam_lift_cube.superdex_lab` | `.ppo` (mjlab's) |
| `wuji_reorient` | `wuji_reorient/wuji_reorient.superdex_lab` | `.ppo` |

Each asset directory's README gives where every constant comes from.

An env caches the controller models it exports from bots in `$SUPERDEX_LAB_CACHE`, else
`%LOCALAPPDATA%\superdex_lab` on Windows, `~/Library/Caches/superdex_lab` on macOS, and
`$XDG_CACHE_HOME/superdex_lab` or `~/.cache/superdex_lab` on Linux.

## Registered kinds

`superdex_lab_cli`, `superdex_eval`, `superdex_clip` and `superdex_record_episodes` accept
`--list-kinds` without a lab. `superdex_lab_py.list_kinds()` returns the same JSON for the same
build: component, term, curriculum and scripted-policy names in registration order, plus the
controller-registrar count. The catalog reflects `RegisterStandardKinds`, including additional
registrars in internal builds, and does not create a scene or engine or change which policy-file
formats each command accepts.

## Generic feature reward shapes

The core provides `feature_tanh`, `feature_gaussian`, `feature_exp` and `weighted_sum`, so common
shaping needs no new C++ term. For example, put this entry in `rewards`:

```json
{"name": "distance", "kind": "feature_tanh", "weight": 5,
 "params": {"feature": "goal.error", "std": 0.1, "reduce": "norm"}}
```

Each kernel requires `std` and `reduce`. Choose a finite, positive `std` in the feature's units.
Optional `first` and `count` select a non-empty slice. The kernel reduces that slice, then uses
`x = reduced / std`:

| Kind | Result | Allowed `reduce` |
|---|---|---|
| `feature_tanh` | `1 - tanh(x)` | Euclidean `norm` |
| `feature_gaussian` | `exp(-x*x)` | `norm`, signed `sum`, signed `mean` |
| `feature_exp` | `exp(-x)` | `norm` |

Finite source samples yield a kernel value in [0, 1]. Non-finite source samples remain non-finite
term results rather than being hidden by saturation. A reward remains `weight * value * control_dt`;
a metric reads the value without timestep scaling.

`weighted_sum` requires `features` and `reduce` (`norm`, signed `sum`, or signed `mean`). It
reduces each feature independently, then sums the weighted values. By default the weight is 1;
provide one finite weight to broadcast or one per feature. Negative weights and unequal feature
widths are supported. Use separate weighted reward entries to combine several shaped kernels.

`feature_l1` and `squared_norm` are implemented in the core with their existing slice params
and arithmetic. Family-only registration retains compatibility forwarding. No authored labs
are automatically switched to new reward shapes.

## `.superdex_lab`

`superdex_lab_cli step --lab LAB --actions -` reads action rows from stdin, one JSON array of
finite numbers per line in the lab's action order, and prints each step's line as soon as it is
taken, so a driver can choose each row from the previous step's observations and records
(closed-loop control outside the lab); it stops at the end of the input, and an empty or malformed line ends it with an error. In this
mode observations and records are printed with float32 precision (`%.9g`); other `step` runs keep
six significant digits.

### Typed authoring sections

Labs can group keys without changing what the runtime sees. For example, this file inherits a
base lab and replaces its control rate and episode duration, leaving all other keys alone:

```json
{
  "base": "yam_lift_cube.superdex_lab",
  "control": {"controlHz": 50},
  "reset": {"episodeS": 20.0}
}
```

| Section / type | Exact owned keys |
|---|---|
| `embodiment` / `LabEmbodimentSection` | `slots`, `robots`, `heldBots` |
| `control` / `LabControlSection` | `controlHz`, `actions`, `clipActions`, `actionHoldProbability`, `legacyParity`, `actionFilters`, `sharedIk`, `faultPolicy` |
| `integration` / `LabIntegrationSection` | `physicsHz`, `integrationMethod`, `newtonRelStepTol`, `newtonMaxIter`, `lineSearchType`, `lineSearchMaxIter`, `contactPairs`, `elastoPlasticFriction`, `basePhysicsProfile`, `penaltySmoothingHalfDistance`, `penaltyThresholdDefault`, `physicsProfile`, `implicitNormalForceForDissipation`, `fittedContactFrictionHessian`, `contactDamping`, `deskLoad` |
| `reset` / `LabResetSection` | `episodeS`, `maxSteps`, `randomInitialStep`, `settleSteps`, `resetSettleSteps`, `dr`, `dropStartupDr`, `resetValidity`, `resetDepenetration`, `station`, `basePose`, `poseClasses`, `seed` |
| `outputs` / `LabOutputsSection` | `observations`, `critic`, `measurements`, `jointGroups`, `images`, `records`, `events`, `commands`, `terminations`, `taskCriteriaAt`, `stateBounds`, `appliedDefaults`, `senseTiming`, `globals`, `rewards`, `metrics`, `curricula`, `successMetric`, `objectFrames`, `entities` |

`metadata`, `scene`, `task`, `directory`, `base` and `variants` stay at the root. `embodiment.slots`
keeps the existing typed `SlotBot` entries unchanged: per-robot controllers, actuators and reset
input choices remain on that robot, not in the lab-wide sections. Events/commands stay together
under `outputs` because they can run both at reset and during a decision; `reset.dr` includes
startup, reset and interval entries without changing their scheduling.

Sections must be objects and refuse unknown or wrong-section keys. Legacy flat input is still
accepted; a file may mix placements for different keys, but setting one key both flat and in a
section is an error even when the values are equal. Each file is flattened **before** merging its
base: a child's `control.clipActions` does not discard the base's `control.actions`, while a
child's `outputs.observations` replaces that whole list (including with `[]`). Objects such as
`slots`, `measurements`, `poseClasses` and `variants` also replace whole, never recursively merge.
The existing path-origin rules below are unchanged.

Variants use the same sections for their supported keys only: `reset` owns `randomInitialStep`,
`episodeS`, `dropStartupDr`, `dr`; `integration` owns `physicsHz`, `integrationMethod`,
`newtonRelStepTol`; `outputs` owns `dropNoise`, `dropEvents`; `embodiment` owns `actuatorMode`.
No `control` key is supported by a variant. Flat variants still load. Neither a lab nor a variant
acquires defaults while flattening.

Native `LabConfig`, resolved dumps, and checkpoint copies stay flat. The standard-library-only
`superdex.lab.lab_schema` Python module provides `author_lab` to group a flat dictionary,
`flatten_lab` to reverse that grouping, and `read_lab_file` to read a single file without
resolving paths or merging its base. `superdex.learning.lab_files.read_lab` also merges a lab with
its task base and makes the paths absolute, but it leaves out `labOverrides`: to it, a success
termination that one removes still counts. For the finished lab, use `superdex_lab_cli dump`.

### Composed (multi-axis) labs, `labOverrides`, and offline bundles

A lab is **composed** (`IsComposedLab`) when it uses multi-axis composition (`multiAxis`, i.e.,
names `embodimentBase` or `controlBase`) or when any slot sets `controllerModelSource` to
`"golden_ir"` or `"golden_bundle"`.

- **Three bases and `slotMap`:** A multi-axis leaf composes up to three single-depth bases —
  `embodimentBase` (scene, `physicsHz`, slot bots/gravity), `controlBase` (`controlHz`, actions,
  filters, per-slot controllers/limits), and `base` (task `objects`, `criteria`, rewards,
  terminations, `episodeS`). These files name no base themselves, except that the task's may name
  the part it shares with other tasks (next point). When a leaf provides `slotMap`
  (`{"<logical>": "<physical>"}`), logical slot keys and `<logical>.<part>` controller/filter
  prefixes in `controlBase` and `base` are renamed to physical slots. If the **merged** active slot
  set (`mappedPhysicalSlots ∪ leaf.slots`)
  has size 1, `<logical>.<part>` strips to bare `<part>` to match single-slot controller naming;
  otherwise it rewrites to `<physical>.<part>`. Feature names are never rewritten.
- **A part that several tasks share:** the task `base` may name one `base` of its own, relative to
  itself. Its keys replace that file's, each whole, and in its lists a name stands for that file's
  entry of the name (in `dr`, for the entry's `key`):
  `"observations": ["joint_pos_norm", {"name": "cube_rotation", ...}, "last_action_t1"]`. The task
  has each of that file's lists itself, `[]` for none, so a new entry there never changes a task
  that doesn't name it. So its file shows all its entries in their order, which its policies depend
  on, and spells out only its own. A name that the shared file doesn't have, or has twice, is
  refused. The shared file names no base.
- **One robot, named by its slot:** without a `slotMap`, a composed lab of one slot may keep the
  slot in front of its robot's parts, as a lab of several must. Its action slices decide it: with
  `right.end_effector` there, all names of the robot's parts start with `right.`, and a bare one is
  refused. So a task written for two robots also runs on a station with one. A dot in a slice's
  controller always separates the slot there, so another slot is refused, and so is a controller
  whose own name reads like one.
- **Multi-axis `variants` merging:** Unlike single-base inheritance above (where `variants` replace
  whole), multi-axis `variants` merge **field by field** across parents. A `dr` array inside a
  variant merges by `(key, target)` identity (`MergeDrArraysKeyed`). Any field set by two parents
  in the same variant is a collision and fails loading unless explicitly resolved in the leaf
  variant.
- **Composed-only fields refused on legacy labs:** Non-composed labs (`!IsComposedLab`) fail
  validation in `CheckSettings` if they set `sceneOverrides`, `taskSpawnablePrefabs`,
  `sensorConfig`, `collisionPolicy`, `dynamicObstacles`, or per-slot `botOverrides`,
  `controllerCalibration`, or `controllerLimits`.
- **Shared-model ownership on composed slots:** On `golden_ir` / `golden_bundle` slots, the shared
  `RobotModel` (lowered from the golden bot description plus vetted `controllerCalibration`) owns
  `armature`, `effort_limits`, `velocity_limits`, and position limits. During controller spec sync
  (`SyncSpecPatchWithSharedModel`), explicit user `specOverrides` keys are kept, keys already
  authored by the base controller spec are erased from the registry patch, and remaining model
  keys are synced from the shared model (replacing stale registry patch values). Malformed JSON in
  any patch or base spec fails loudly.
- **Fail-closed `labOverrides`:** Leaf labs edit inherited `objects`, `criteria`, `interimCriteria`,
  and other reflected fields through `labOverrides` (`ApplyOverrides`). Entries of the lab's named
  lists (`observations`, `critic`, `rewards`, `events`, ...; `actions` by controller) and of its
  maps (`measurements`, `jointGroups`, `entities`) can be set, inserted and removed one at a time:
  `{"at": "rewards/torque/weight", "value": -12}`,
  `{"op": "Insert", "at": "observations/gravity", "value": {"feature": "gravity_from_base"}}`,
  `{"op": "Remove", "at": "critic/tcp_*"}`. An entry is found by the name its file gives it: one
  without a name, or two of the same, take the whole list. `LoadLabFile` treats **any**
  override issue — warnings included (for example, a non-glob `Remove` naming an absent key) — as a
  load error.
- **Offline bundles (`CompileLabBundle`):** Compiles a self-contained bundle with resolved assets
  and `golden_bundle` controller data. `CompileLabBundle` refuses unparseable JSON assets
  (`.mochi_scene`, `.mochi_prefab`, `.superdex_task`, `.superdex_robots`) loudly instead of copying
  unbundled raw bytes.

### Generic object spawning (`PrefabSelection`)

Entries in `objects` support `PrefabSelection` randomization (`prefabNames`, keyed `candidates`,
or a named scene `candidateSet`, optional `mode`: `PerEnv` or `PerEpisode`) drawn deterministically
from the episode seed under `dr/spawn/<name>/prefab` (and replayable via `drValues`):
- `PerEnv` (default) draws once at `TaskEnv::Create` from `EpisodeSeed(seed, startupEpisode)` with
  zero extra actors and zero reset overhead (`Spec().carriesEpisodeState = true` when `> 1`
  candidates).
- `PerEpisode` pools all `K` candidates at startup, registers `contactPairs` and startup DR edits
  per candidate, activates the drawn candidate on every `Reset`, and parks the `K - 1` inactive
  candidates out of bounds (`z = -100 - 2 * i`) with zero velocity, pinned boundary conditions,
  disabled contacts, and hidden from `BotScene` rendering/criteria and `PhysicsRecorder`
  (`InactiveTaskObjectActors()`, `ActiveObjectPrefabs()`, `scene.prefab.<name>`).
- **Cross-family reusable candidate sets (zero new asset types):** scenes declare named sets in
  `BotScenePrefab::prefabCandidateSets` (composed across scenes via `base` + `overrides`), and labs
  across any task family reference `"candidateSet": "<name>"` without duplicating candidate lists.
- **Derived descriptors & relative thresholds/terms (zero hand-copied JSON):** every task object
  exposes Mochi-derived `<object>.bbox_extents` (3, from `Actor::GetAabbLocal`),
  `<object>.bbox_{x,y,z,max}` (1 each), `<object>.mass` (1, from `Actor::GetMass`),
  `<object>.prefab_one_hot` (`K`), and `<object>.descriptor` (`K + 4`: `[one_hot, bbox_xyz, mass]`).
  `TerminationSpec::thresholdScaleFeature` and lift term scale parameters (`object_height`
  `offsetScaleFeature`, `object_is_lifted` `graspScaleFeature` & `minHeightScaleFeature`,
  `object_goal_distance` `graspScaleFeature` & `minHeightScaleFeature` & `stdScaleFeature`,
  `object_ee_distance` `stdScaleFeature`, `at_goal`/`object_at_target` `thresholdScaleFeature`) multiply thresholds/offsets by any scalar
  feature (e.g. `"item.bbox_z"`, `"item.bbox_max"`).
- **Type-name keyed `randomization` & keyed `candidates` (`ApplyOverrides`):** `SpawnRandomization`
  alternatives are keyed by type name (`ArrayKey("$type")`), and `PrefabCandidate` is keyed by
  `prefabName` (`ArrayKey("prefabName")`, `OverrideInsertable`), so `labOverrides` edits, inserts,
  or removes candidates by stable path
  (`objects/item/randomization/PrefabSelection/candidates/mug/parentFromSpawn/translation`) and
  scene `overrides` edit `prefabCandidateSets/<set>/candidates/<prefab>/...` through the single
  `ApplyOverrides` engine.

### Flat reference and example

JSON whose keys are `LabConfig`'s reflected fields (`mochi::simple_reflection`): the loader refuses
an unknown key or enum value (the error names the key or value with its path) or a value of the
wrong type, then checks what types cannot (ranges, each kind's own settings, names); component and
term kinds and their params are checked when the env is built, in errors that also name the file.
Missing keys keep their defaults. Notes go in `metadata.description`. The bot scene declares which
bots may fill each slot (a role, such as the policy's arm); the lab picks one per slot, as Unreal's
`ControlledBots` does. A short but complete example (YAM lift cube, trimmed):

```json
{
  "metadata": {"name": "YAM lift cube", "description": "mjlab's Mjlab-Lift-Cube-Yam, trimmed."},
  "scene": "yam_lift_cube.superdex_scene",
  "objects": [{"name": "cube", "prefabName": "cube", "parentFromSpawn": {"translation": [0.3, 0.0, 0.035]}, "randomization": [{"PoseRandomization": {"domainRandomizationClass": "cube_spawn"}}]}],
  "slots": {"arm": {"bot": "yam", "gravityCompensated": false, "baseLink": "arm", "softLimitFactor": 0.9}},
  "controlHz": 50,
  "physicsHz": 200,
  "episodeS": 20.0,
  "randomInitialStep": true,
  "settleSteps": 0,
  "actions": [{"controller": "arm", "scale": [0.36, 0.16, 0.19, 0.53, 1.73, 5.52, 0.087]}],
  "observations": [
    {"name": "joint_pos", "feature": "yam.joints.from_initial", "noise": "Uniform", "noiseLow": -0.01, "noiseHigh": 0.01},
    {"name": "cube_to_goal", "feature": "lift_height.target.translation_from_cube"},
    {"name": "actions", "feature": "action"}
  ],
  "critic": [{"name": "joint_pos", "feature": "yam.joints.from_initial"}],
  "commands": [
    {
      "name": "lift_height",
      "kind": "position_command",
      "params": {"object": "cube", "targetBox": [[0.3, 0.5], [-0.2, 0.2], [0.19, 0.39]], "periodS": [8.0, 12.0]}
    }
  ],
  "terminations": [
    {"name": "ee_ground_collision", "feature": "links:{link_6}.contact_force.StaticPlane", "compare": "Above", "threshold": 10.0, "substeps": true}
  ],
  "rewards": [
    {"name": "lift_precise", "kind": "bring_object_reward", "weight": 1.0, "params": {"command": "lift_height", "object": "cube", "std": 0.05}},
    {"name": "joint_vel_hinge", "kind": "joint_velocity_hinge_penalty", "weightGlobal": "joint_vel_hinge_weight", "params": {"joints": "yam", "maxVel": 0.5}}
  ],
  "metrics": [{"name": "lift_height/episode_success", "kind": "feature", "reduce": "Last", "params": {"feature": "lift_height.success"}}],
  "curricula": [
    {"name": "joint_vel_hinge_weight", "kind": "reward_curriculum", "global": "joint_vel_hinge_weight", "params": {"stages": [{"step": 0, "weight": -0.01}, {"step": 24000, "weight": -1.0}]}}
  ],
  "globals": [{"name": "joint_vel_hinge_weight", "default": -0.01, "eval": -0.01}],
  "poseClasses": {"cube_spawn": {"posX": [-0.1, 0.1], "posY": [-0.2, 0.2], "yaw": [-3.14, 3.14]}},
  "dr": [{"key": "dr/robot/fingertip_friction", "distribution": ["uniform_vec", 0.3, 1.5, 2], "temporal": "startup", "target": "bot/yam/links/link_{left,right}_finger"}],
  "variants": {
    "eval": {"randomInitialStep": false},
    "play": {"randomInitialStep": false, "dropNoise": true, "dropStartupDr": true}
  }
}
```

| Key | What |
|---|---|
| `scene` | The bot scene (`.superdex_scene`), relative to the lab's `directory` |
| `objects`, `criteria` | First-class task-base episode spawns (`robotics::SpawnEntry`, keyed by `name`) and termination criteria (`robotics::TerminationCriteria`); mutually exclusive with deprecated legacy `task`. Leaf labs inherit these from their base and edit deltas through `labOverrides`. An object's `parent` is another object, or a robot's link in its start pose, `<slot>/links/<link>` (a `slotMap` renames the slot; no object may have such a name). An episode is refused if settling, a reset event, DR or a frame bank has moved that link by more than 0.1 mm or 0.0001 rad, because the object wouldn't follow |
| `labOverrides` | Leaf-only typed reflection overrides (`robotics::BotOverrideEntry`, evaluated by `ApplyOverrides`) targeting inherited `LabConfig` fields such as `objects/...`, `criteria/...`, `physicsHz`, `episodeS`, and `taskCriteriaAt` |
| `directory` | The folder the lab's relative paths resolve against (relative to the lab or absolute): `base`, `scene`, `robots`, the slots' `controllerModel`, the shared IK's `spec`, the filters' `collisionGeometry`, and component params' files (pose pools, goal banks, samples, segments). Default the lab's own folder; a copy of a lab made elsewhere (superdex_learning's `params/`) names the original's. A base may not set it |
| `dropStartupDr`, events' and commands' `enabled` | What a variant's `dropStartupDr` and `dropEvents` set, as a resolved config's dump writes them: `dropStartupDr` true drops the startup `dr` entries and `randomize_field` events; `enabled` false binds an event or command but never runs it. Default false and true |
| `base` | A base lab (relative to the lab's `directory` or absolute) whose keys the lab's replace, each whole; the base's `scene`, `task` and `robots`, and its slots' `linkGroupsFrom` registries, stay relative to the base, and a base names no base (but see "A part that several tasks share" above). Neither a lab nor its base may set a key twice in one object, whose later value would replace the earlier |
| `slots` | The bot chosen for each slot of the bot scene, by slot name: `bot` (one the slot offers), `gravityCompensated`, `endEffectorGravity` (with `gravityCompensated` and a registry, the end effector's links, those below the arm's tool link, keep their gravity while the arm's stay weightless: a firmware that carries the end effector as its load, see `deskLoad`), `pinnedRoot` (pin a free root where the scene places it: a hand on its mount), `taskFrame` (the link the task's `*_from_base` features, component poses, pushes and gravity are in, e.g. a hand's wrist; default the base link), `taskFrameRotation` `[x, y, z, w]` (the task frame turned from its link's, e.g. a left wrist turned so its axes are the right's), `tcpFrame` (with a registry, `flange` makes a pose input and the `arm.tcp` features the arm's flange instead of the registry's TCP), `baseLink`, `armature` (one of a registry arm's named rotor inertia sets, which its plant and every controller model take: e.g. the FR3's `sysid`, an identified set; default the arm's own set, the FR3's `stock`; see `PinArmature`), `friction` (the same for the arm joints' dry friction and viscous damping, the FR3's `stock` or `sysid`; see `PinFriction`), `controllerModel` (a URDF or bot file, relative to the lab, that every model-based controller and the driver's gravity load in place of the registry robot's controller model), `softLimitFactor` (in (0, 1]; soft-limit features and `jointTargetClamp` `soft_limits` read it); with a `robots` registry (`.superdex_robots`, relative to the lab) also `robot` (the registry entry; default: inferred from the bot), `controllers` (per part, e.g. `{"arm": "jsc_v3", "end_effector": "width"}`; `actuator` for a part its joints' actuators drive directly; `scene:<controller>` for the arm: the scene entry's controller of that name, renamed `arm`, in place of all the entry's, beside the registry's end-effector controller, the bot keeping its own joint parameters, e.g. a station arm's own controller), `requires` (capabilities the task needs), `armFilter` (`spec` or `none`: `none` holds each joint goal as the JSC_V3's reference, a position step with zero reference velocity and acceleration) and `armSpecOverrides` (a patch on the arm's JSC_V3 spec), `armFeedForward` (`spec`, the default, or `off`: the arm's JSC_V3, or its idc_jsc actuators, leave the reference velocity and acceleration out of the law, the jsc spec's `velocity_feed_forward` and `acceleration_feed_forward` false; for unfiltered RL position commands; not with an idc_jsc actuator that sets its own feed-forward), `armEffortLimitScale` (the fraction s in (0, 1] of the arm's effort limits its JSC spec lets commands use, as the spec's `effort_limit_scale`, 0.9 in the FR3's: a `jsc_v3` or explicit-mode arm's JSC_V3 clamps its efforts at s L, the joint_qp filter's effort rows are at s L, and an actuator entry on the arm's joints with `effortScale` `"spec"`, or that names its `law` and gives no `effortScale`, takes s; unset: the arm spec's own, the robot controller's value; a builtin idc_jsc arm takes none: its actuators clip at their own `effortScale`, the full limits unless they give one, and where nothing on the arm takes the key in the lab's actuator mode the env warns (once per process for each lab and slot) and changes nothing, while in explicit mode (`actuatorMode`, or a tool's `--actuators robot`) the arm runs as the robot runs it, at the spec's scale; a shared IK's arm takes the shared IK spec's scale instead; not with the arm's motors' `effortScale` or an `effort_limit_scale` in `armSpecOverrides`. The engine settings (`superdex.slots.<slot>.armEffortLimitScale`, `TaskEnv::ArmEffortScales`) list the scale each slot's arm runs at, read from the controllers the env built, and its source: `lab` (`armEffortLimitScale`), `lab: armSpecOverrides`, `lab: the actuators' effortScale` (a JSC_V3's motors'), `spec` (the arm spec's own), `spec (explicit mode)` (the arm spec's own on an arm that runs on its JSC_V3 only in explicit mode), `spec (shared IK)` (the shared IK spec's own) or `lab: sharedIk.specOverrides`, followed by `; joint_qp effort rows only` on an arm without a JSC_V3 whose joint_qp filter alone takes it, where `superdex.slots.<slot>.armServoEffortLimit` lists the effort each arm joint's actuator clips at (N m); settable as `slots.<slot>.armEffortLimitScale` only where the lab may set it), `jointInputsAtReset` (where a joint-position input, a `LAB_JOINT_PD`'s say, and with it its action slice's `ema` memory start each episode: `initial`, the controller's initial input, the default; `measured`, the joints the reset leaves, before and after the reset's settle (`resetSettleSteps`); a pose input starts at the live tool pose either way); `driver` (what the robot's firmware adds after the arm's drive, `RobotDriverConfig`: `gravity` `robot` adds the nominal model's gravity torque, the registry's controller model or the bot as built without startup DR, to every arm joint each physics step, the total clamped to `totalLimit` (N.m per arm joint, optional); the drive then commands no gravity (a JSC_V3 none; idc_jsc and pd_gravity_comp drop their gravity term); features `arm.driver_gravity`, `arm.driver_load` and `arm.driver_fault`; needs `gravityCompensated` false; a registry arm or, without a registry, a pose-input arm); and `actuators` (mjlab-style joint actuators, `robot_setup.h`'s `ParseActuators`: each `joints` (regular expressions), `type` (`motor`, `position`, `pd`, `ideal_pd`, `idc_jsc`, `pd_gravity_comp`) or `law` (`motor`, `position`, `pd`, `inverse_dynamics`, `gravity_pd`: those types, with `effortScale` and `constraints` from a registry arm's jsc spec on its arm joints), `stiffness`, `damping`, `effortLimit`, `effortScale` (the fraction in (0, 1] of `effortLimit` it may use, or `"spec"`, the arm spec's `effort_limit_scale`; a JSC_V3 arm takes its motors'), `constraints` (`"spec"` or `{"position": {"margin", "preview"}, "velocity": {"limit", "margin"}}`, one value or one per joint, unset values from the arm's jsc QP: the bounds the `<actuator>.constraint_violation` and `.constraint_margins` features measure, which nothing enforces), `gear`, `armature`, `frictionloss`, `viscousDamping`; `idc_jsc` (JSC's inverse-dynamics law) takes `kp`, `kd`, `velocityFeedForward`, `accelerationFeedForward` and `explicit` instead of `stiffness`, `damping` and `gear`; `pd_gravity_comp` is a `position` actuator plus idc_jsc's gravity effort g(q) from the arm's model, its `stiffness` and `damping` required, and takes `explicit` (an `ideal_pd` actuator in place of the `pd`); position, pd, ideal_pd, idc_jsc and pd_gravity_comp take an `actuator` part's targets (its `LAB_JOINT_ACTUATORS`); motors set up a `jsc_v3` arm's effort limits and armature, with a gear of 1), `explicitActuators` (every actuator with an explicit law; see the transfer test below), `actuatorMode` (`builtin`, or `explicit`: an inverse_dynamics arm runs on the robot's JSC_V3 with its QP, on motors, holding position on a fault; needs `physicsHz`; a tool's `--actuators robot` sets it), `endEffectorJoints` (`bot`: a registry robot's end-effector joints keep the bot file's rotor inertia and friction, its actuators' `armature`, `frictionloss` and `viscousDamping` dropped; default `actuators`); without a registry, `linkGroups` (the robot's named link sets, `{"<group>": [link, ...], "fingers": {"<finger>": {"<group>": [link, ...]}}}`; a registry gives its robot's), or `linkGroupsFrom` (`{"robots": "<a .superdex_robots, relative to the lab, or to the base that names it>", "endEffector": "<name>"}`: that end effector's groups and its fingers', each finger's tip link as its group `tipLink`, without the registry's robot, the bot and its physics staying the scene's; `linkGroups` beside it adds groups and may not redefine one; the loader expands it, so the resolved lab lists the groups). Link features read a set as `end_effector.groups.<group>.<rest>` or `end_effector.fingers.<finger or *>.groups.<group>.<rest>` (a registry finger's tip link is its group `tipLink`), and DR targets name the robot by role: `robot/links/...`, `robot/joints/...`, `robot/groups/<group>`, `robot/fingers/<finger>/groups/<group>`, `robot/end_effector/joints`, `actuator/robot/<part>`. The env builds the chosen bots and the bots in no slot; a slot the lab leaves out builds none of its bots. The env drives the robot of each chosen slot. A lab may choose several slots when each action slice drives `<slot>.<controller>`. With several slots, each robot's names (its controllers, joint groups, links, tool poses, `action`, `collision_links`) start with `<slot>.`, the robots' slices in the bot scene's slot order, each robot's `_from_base` features are in its own base frame, and a registry robot's `<slot>.collision_links.contact_force.<other slot>.collision_links` record feature reads the contact force between the two arms; skin features read one skin only, that of the first robot in that order whose skin has a collision shape; such a lab takes no action filters, DR, `resetValidity`, task frames or frame banks yet |
| `controlHz`, `physicsHz`, `episodeS`, `maxSteps`, `randomInitialStep`, `settleSteps`, `seed` | Rates and lengths; `physicsHz` and `episodeS` 0 keep the task's; `settleSteps`, the control steps the scene settles for at construction before the reset baseline is captured, default 0 |
| `resetSettleSteps` | Control steps of zero action the scene settles for after each reset that restores no bank frame, before the episode starts (`settleSteps` settles once, when the env is built): after the reset events, the DR and the reset rule, each through the whole action path (the slices' shaping and noise, held decisions, the action filters) and the control step's physics, with nothing observed, rewarded or judged. The noise and the holds draw from streams of their own, apart from the decisions'. The episode then starts from the settled scene: the controllers restart, their inputs and the action filters start again as after any reset, and the task's criteria, the time limit and the start poses (`displacement`) start there; `ResetPoseFromBase` keeps the pose the reset placed an object at. Default 0 |
| `integrationMethod`, `newtonRelStepTol` | Mochi's time integrator for the scene, `backward_euler` or `bdf2`; empty is `backward_euler`. The relative step tolerance of its Newton solve (each step's solve stops once \|Δx\| ≤ `newtonRelStepTol` \|x\|; 0 never stops on it); unset takes `physicsProfile`'s, then a tolerance the base scene sets, then `basePhysicsProfile`'s (`1.1920929e-6`). `physicsProfile` `mochi_recommended_2026_11` is an opt-in alternative that selects BDF2 |
| `newtonMaxIter` | The most Newton iterations of each step's solve (Mochi's `maxIter`, at least 1); unset keeps the scene's, Mochi's default 4 unless the scene sets another. Opt-in, e.g. a cap of 16 against the default 4 |
| `lineSearchType`, `lineSearchMaxIter` | Mochi's Newton line search for the scene (`None`, `Simple`, `Armijo`, `WolfeWeak`, `WolfeStrong`, `ResidualNorm`) and its most trials per Newton iteration (at least 1); unset keeps Mochi's default, `WolfeStrong` with 8 (`ResidualNorm` with 4 before). Opt-in: under `ResidualNorm`/4 low-gain arms no longer freeze |
| `elastoPlasticFriction` | Whether contacts prefer Mochi's elasto-plastic friction over velocity-regularized friction (`ContactParams::preferElastoPlasticFriction`), written to every actor with contact parameters, the task objects' included, once they spawn; unset keeps each actor's own, Mochi's default `true` unless its asset sets another. A contact pair override of the field still decides its pair. Mochi uses elasto-plastic friction where it supports it (rigid colliders, static or dynamic, articulated links included, under backward Euler, BDF2 and the other integrators whose step ends at its last stage); other contacts use velocity-regularized friction |
| `basePhysicsProfile` | Version of the contact and Newton step tolerance defaults. Defaults to `superdex_2026_12`. See [Base physics profile](#base-physics-profile) for replay. |
| `penaltySmoothingHalfDistance`, `penaltyThresholdDefault` | Override either base value in meters. Width must be positive and finite; threshold must be finite. A zero threshold disables pre-contact force. |
| `physicsProfile` | A named set of physics settings the lab opts into, each overridden by the lab's own key; empty (the default) for none. `mochi_recommended_2026_11`: the Mochi team's recommended settings, `integrationMethod` `bdf2`, `contactDamping` 1, `implicitNormalForceForDissipation` true, `fittedContactFrictionHessian` false and `newtonRelStepTol` Mochi's default (1.1920929e-06 in float32, `kDefaultRelStepTol`). It overrides the scene file's `experimentalEval` flags as the two keys do. A variant cannot clear the profile or set its keys, and a variant `integrationMethod` or `newtonRelStepTol` (or a tool's `--integrator`) under a profile refuses the lab, since it would keep the profile's other settings with another integrator or tolerance. The settings dump names the profile as the source of each value it gives |
| `implicitNormalForceForDissipation` | Whether the scene's friction reads the contact's current normal force rather than the step start's (Mochi's `ExperimentalEvalParams::implicitNormalForceForDissipation`), over the scene file's; unset keeps the scene's, Mochi's default `false` unless the scene file sets another |
| `fittedContactFrictionHessian` | Whether the scene's Coulomb friction uses a fitted quadratic Hessian (`true`) or the exact one (`false`) (Mochi's `ExperimentalEvalParams::fittedSaturationHessian.contactFriction`), over the scene file's; unset keeps the scene's, Mochi's default `true` unless the scene file sets another |
| `contactDamping` | Normal contact damping, s/m (`ContactParams::normalViscousDampingCoefficient`), of every actor with contact parameters whose own is 0 (Mochi's default), the task objects and a skinned bot's skin included, written once the task objects spawn; an actor whose asset sets a damping keeps it (a skin also keeps one a startup `skin_contact` entry gives), and a contact pair override still decides its pair. The settings dump marks the actors it damped. Unset writes none |
| `actions` | Action slices in policy order, one per driven controller, in its float input's kind (`JointPositions`, `Pose` or `Closure`): `controller`, `deltaFrom` (none, `target` or `measured`; for joint inputs with a ruckig filter also `filter`, the target as the filter's reference now, or `stop`, the target as the filter's stop point, where its reference would come to rest braking now, both computed at the decision), `scale`, `clip` or `clipEach` (one positive bound per action value, each value clipped to its own before its scale; not with `clip`); joint and closure inputs `offset` (`initial`, the controller's initial input, the default; `zero`; for joint inputs, `mid_range`: each joint's mid-range, the midpoint of its finite limits, whatever the start pose, as mjlab_hand's absolute map, for slices without `deltaFrom`; the slice's `scale` stays its own, so mjlab_hand's scale of half each joint's range takes a per-joint `scale` in the lab, and `ema` and `warmupS` start from the reset pose, not the mid-range; or a component output `<instance>.<output>`, for absolute slices without `closureMode`: as wide as the input and not a pose, read at each decision, so the slice's input is what the previous decision's `Update` wrote (after a reset, the reset's `Update` with dt 0) plus scale · clip(a), a residual over a reference a command computes; the `action` feature stays the policy's action; a target pose delta with `frame`, `workspace` or `maxTilt` takes one as well, 6 values wide, a step added to the policy's at each decision, so that a script can move an arm while a policy corrects it (without such an `offset`, nothing changes). A reference computed as clip(scale · a, c) clips the same as `clipEach` c / scale for a positive scale, up to the rounding of the division); absolute closures `closureMode` (`binary`: closed above 0, else open; `signed`: [-1, 1] to [0, 1]) and a signed closure's `closureCenter` (the closure of a zero value, in (0, 1), default 0.5: [-1, 0] maps to [0, closureCenter] and [0, 1] to [closureCenter, 1]); joint inputs `jointTargetClamp` (what each new target is clamped to: `none`, the default, as Isaac Lab's and mjlab's joint actions, whose held targets can leave the range; `limits`, each joint's range, so a held target cannot wind past it; `soft_limits`, the robot's slot `softLimitFactor` of each range about its middle; it replaces the deprecated `clampToSoftLimits`, which is `soft_limits`, and `clampToLimits`, which is `limits` on a delta and does nothing on any other slice, as resolved dumps from before its default changed set it on every slice, and a slice may not set it beside either; on an absolute joint slice the deprecated `clampToLimits` makes the env warn once per process for each lab and key, and the engine settings list `superdex.actions[<i>].clampToLimits` as `inactive`, from one table of inert keys, `TaskEnv::InertKeys`), `ema`, `warmupS`; pose deltas `maxStep` or `maxLead` `[m, rad]`, and `translationOnly` (3 values, the rotation held); target pose deltas `frame` (`base` or `world`: the axes the step and turn are along), `workspace` (half extents `[m]` or `[x, y, z]` of a box around the pose at reset) and `maxTilt` (rad from the rotation at reset), anchored when the action manager resets; measured joint deltas `substeps` (re-applied from the measured joints each physics step). Target joint deltas `gainCommand`, `gainMin`, `gainPositionRamp` and `gainRotationRampDeg` (a gain on the values that a `pose_command`'s position and rotation errors schedule, shrinking near the goal; see `ActionSpec`), and `maxLead` (rad, one value or one per joint: each input stays within it of its current joint, an anti-windup bound); the feature `<controller>.bound_targets` counts the inputs the decision's slices moved onto such a bound or a joint limit (`jointTargetClamp`), 0 after a held decision, and is refused for a controller with a slice on the legacy action path (see `legacyParity`), which also takes no joint `maxLead` or `actionMap` `square`; `<group>.target_limit_excess` is how far each joint target lies past its joint's limits. Joint inputs and pose deltas from `measured` (not `translationOnly`) also take `ema` (a pose's position along the line, its rotation along the shortest arc) and `noiseStd` (Gaussian noise on each new target before its bounds and `ema`: joint values, or a pose's position `[m]` and rotation vector `[rad]` as R ← exp(log R + n); not with `substeps`): a low-pass and action noise, for `legacyParity` labs only (joint `ema` is for any lab). The joint slice of a registry hand also takes `targetConstraints`: the hand's joint target couplings (the registry's `targetConstraints`, e.g. the DG5F's `dg5f_joint_3_1` ≥ 0.88 `dg5f_joint_2_1` − 0.028856 rad), applied in order after the clamp and before `ema`, `legacyParity` labs only. Deltas from the target (`target`, `filter`, `stop`) take `actionMap` `square` (each value a becomes sign(a) a² before its clip and scale). A slice with `command` (`velocity` or `effort`) gives an `actuator` part's joint velocity or effort targets instead (its actuators `pd` or `ideal_pd`; `scale` and `clip` or `clipEach` only). On a diff_ik arm (the spec solver's), two trajectory-tracking slices: `stream` (a `pose_trajectory` command's name; no action values: the command's `stream` output becomes the arm's TCP pose input before every physics step, each pose held until the next) and `posture` `delta` or `absolute` (`scale`, and `stream`: the IK's posture target is that command's `posture_stream`, interpolated each physics step, plus Δ, Δ += scale a (`delta`) or Δ = scale a (`absolute`) each decision from 0 at each reset, unclipped; action feature `<controller>.posture_delta`). The slices are the env's action manager (`src/action_manager.h`) |
| `slotRobots` | One robot per slot in place of `robot`, for tasks of several robots (two arms, say): a list of `robot` objects, each naming its `slot` of `sceneSlots`, the first the env's robot. Each robot's features, controllers and actions start with its slot: `left.tcp.translation_from_base` (in that robot's base frame), `left.arm.joints.from_initial`, `left.collision_links.contact_force.<actor>`, `left.arm.fault`, actions on controller `left.arm`, and `left.action`, the slice of the action its terms take. Each robot's actions follow one another, in the list's order. `<slot>.collision_links.contact_force.<other slot>.collision_links` is the force between two robots' collision links. Task objects, gravity and component placements are in the first robot's base frame. No action filters, DR, reset rule, task frame, start or demo banks |
| `actionHoldProbability` | The probability that a decision keeps every held input and joint target instead of taking the action (a latency skip): one draw per decision from the episode's stream, the same for every robot, never at an episode's first decision; 0 for none; `legacyParity` labs only |
| `legacyParity` | Whether the lab may take the legacy action path (`noiseStd`, a pose delta's `ema`, `targetConstraints`, `actionHoldProbability`), which new labs never use; and the arm's Desk load (`deskLoad`) |
| `deskLoad` | Franka Desk's end-effector load, which the arm's firmware carries: `mass` `[kg]` and `center` `[m]`, in the frame of the arm's tool link. A constant force of `mass` times the lab's gravity, against it, at `center`, added before every physics step as its joint torques on top of the controllers' efforts; fixed when the env is created (a gravity event leaves it). For a lab of one slot with `endEffectorGravity`; mass 0 for none; `legacyParity` labs only |
| `clipActions` | The policy's actions clamped to [-c, c] before the actions, the terms and the `action` / `action.previous` features see them; unset for none |
| `stateBounds` | Bounds past which a finite state is physically impossible for the task, the remains of a simulation blow-up the finite check lets through: `maxDisplacement` (m: how far any task object, a free-root articulated object's root link, may move from where it started the episode) and `maxSpeed` (a rigid actor's linear, m/s, and angular, rad/s, speed and each joint speed of an articulated actor, the robots' included). An episode past one ends as NonFinite with failure `bounds`, so learning leaves its decisions out (superdex_learning: out of the normalizers and the update) as it does a non-finite state's. 0 (the default) is off |
| `actionFilters` | Trajectory generators between the action slices and a controller, one per controller, each physics step a joint reference (positions as the input; velocities as `pd` / `ideal_pd` velocity targets; a registry JSC_V3 arm streams the whole reference in setpoint mode): `kind` (`ruckig`: jerk-limited trajectories toward each new joint position input, for a LAB_JOINT_PD, an `actuator` part or a registry JSC_V3 arm; `diff_ik`: the arm's `ik_jsc` IK on a registry arm that is an `actuator` part or a JSC_V3, whose input then is the TCP pose that pose action slices drive; `joint_qp`: `control::JointQp` on a registry robot's arm, a jerk-level QP solved every physics step on the arm's nominal model that tracks Ruckig's plan to the targets under the joints' position (with margin), velocity, acceleration, jerk and effort limits and collision rows, its anchors and state a Ruckig filter's), `controller`, `maxVelocity`, `maxAcceleration`, `maxJerk` (`ruckig` and `joint_qp`; lists of one value or one per joint; none on a registry arm for its spec's filter), `positionMargin` (`joint_qp`; omitted for the arm's JSC_V3 QP margin), `collisionGeometry` (`joint_qp`: a collision geometry document, relative to the lab file, whose `world` is the arm's base, each pair kept 5 mm apart, a pair whose braking certificate no command meets braking as hard as the joints allow along its normal; omitted for no collision rows), `collisionRelaxation` (`joint_qp`: how collision rows that admit no command together give way, `brake_every_joint`, the default, to braking every joint (`brake`, its old spelling, is still accepted, with a warning, and stays as written), or `minimum_violation`, by the least squared shortfall within the joints' boxes, the rows that do not conflict keeping their bounds; none with `obstacleInfeasible` `fault`), `collisionObjects` (`joint_qp` with a `collisionGeometry`: bodies of the geometry on `world`, each placed by a task object, `{"<body>": "<object>"}`: at each reset the body takes the object's pose, the body as the geometry declares it in the object's frame, and keeps it through the episode, for static obstacles; omitted for none), `faultOnPredictedOverlap` (`joint_qp` with a `collisionGeometry`: `true` makes a solve that predicts an overlap a fault, one whose collision rows relaxed or whose pair braked as hard as the joints allow and after which `filter.predicted_min_distance`'s raw distance is below 0, two of the geometry's capsules overlapping (no 5 mm safety distance added): the arm then holds at the joints measured at that step, at rest, until the reset; `false`, the default: such solves only count), `obstacleInfeasible` (`joint_qp` with a `collisionGeometry`: what a solve does when a pair's braking certificate goes unmet or the collision rows admit no command together; `relax`, the default: the pair brakes as hard as the joints allow along its normal and the rows relax (`collisionRelaxation`); `fault`: no row relaxes or weakens and no tail plays, such a solve is infeasible and faults the filter, and `solveFailure` decides the reference (`collisionRelaxation` is refused); `brake`, which needs `obstacleMaxBrakes` and `obstacleFloorSlackM`: no row relaxes, each solve that takes a command certifies its braking tail (its step, then every joint braking at its full limits until it lands exactly at rest) on the raw capsule distances, each pair at or above its floor less `obstacleFloorSlackM`, but not below 0, at every solve period (the floor is the 5 mm safety distance, or the pair's smaller gap at the reset) and at or above 0 between them whatever the slack (a pair overlapping at the reset is held to that gap instead of 0), and stores it, and such a solve, or one whose tail fails the check, is a brake step that plays the stored tail's next period back (`control::JointQpCollisionInfeasible::Brake`); the `obstacleMaxBrakes`-th brake step in a row, a brake step with no tail stored, and a brake step after which `filter.predicted_min_distance` is below 0 fault the filter, and the arm holds at the joints measured at that step, at rest, until the reset, which drops the rest of the tail (in sim the episode ends there; on hardware the tail should first play to rest, a follow-up); a pair overlapping at the reset makes the first brake step fault that way whatever `obstacleMaxBrakes` is), `obstacleMaxBrakes` (`joint_qp` with `obstacleInfeasible` `brake`, and required there: the brake steps in a row that fault, positive), `obstacleFloorSlackM` (`joint_qp` with `obstacleInfeasible` `brake`, and required there: how far below its floor a pair may be at a solve period of a checked tail, in metres, for the collision rows' first-order prediction error; finite, at least 0 and below the 0.005 m safety distance, so the effective floor at the solve periods is the safety distance less it, 4.5 mm at 0.0005, never below 0), `solveFailure` (`joint_qp`: what a solve that fails does, one whose QP finds no command or fails for any other reason (`control::JointQpSolveFailure`); `brake_and_fault`, also when omitted: the reference brakes each joint on its own as hard as its limits allow (with `obstacleInfeasible` `brake`, the solve is a brake step instead) and the filter faults; `fault`: the filter faults and holds at once, without braking, the arm at the joints measured at that step, at rest, until the reset (with `obstacleInfeasible` `brake`, after the brake step's period, dropping the rest of the tail); omitted, the resolved lab leaves it out; a lab with `solveFailure`, `obstacleInfeasible`, `effortInfeasible` or `startInsideSafety` `fault` must end the episode on `<controller>.filter.fault` with a termination that is neither a time-out nor a success and that fires when it reads 1 (`Above` a threshold in [0, 1) or `AtLeast` one in (0, 1]), or the env refuses it, since `faultPolicy` covers only controller faults), `effortInfeasible` (`joint_qp`: what a solve does when its effort rows, at the arm spec's effort limits times its `effort_limit_scale`, leave it no command (`control::JointQpEffortInfeasible`); `drop`, also when omitted: the rows are dropped and the QP solved again without them; `fault`: the rows stay, and a solve that has a command only without them is infeasible, so the filter faults and `solveFailure` decides the reference; a filter without effort rows refuses it; omitted, the resolved lab leaves it out), `startInsideSafety` (`joint_qp` with a `collisionGeometry`: what the first solve after a reset does with a pair already inside the 5 mm safety distance (`control::JointQpStartInsideSafety`); `hold_gap`, also when omitted: the pair's floor becomes its gap then, so that it may not close further; `fault`: nothing holds the gap, and that solve is infeasible, so the filter faults and `solveFailure` decides the reference; omitted, the resolved lab leaves it out), `specOverrides` (`diff_ik`; a merge patch on the spec; `jsc.ik.solve_rate` `"sim"` is the physics rate); `solver` `mjlab` (`diff_ik`: mjlab's position-only DifferentialIKAction, one damped least-squares step per physics step from the live Jacobian, with `damping`, `maxDq` and `jointLimitWeight`, for any arm part, e.g. `idc_jsc`); `seedCommand` (`diff_ik`, spec solver: a `pose_trajectory` whose segments carry a mid-motion start; each reset restarts the IK and its target filter there, moving); `targetFilter` (`diff_ik`, spec solver: `spec`, the default, the IK spec's target filter `jsc.ik.target_filter` shaping each new pose input, or `none`, for unfiltered RL commands: no target filter, each pose input the IK's goal as a step, its target held with no twist or acceleration of its own; not with `seedCommand` or a `target_filter` in `specOverrides`; with `slots.<slot>.armFeedForward` `off` the arm's law also drops the IK's reference velocity and acceleration). A joint filter's state is a feature: `<controller>.filter.position` (and `.from_initial`), `.velocity` and `.acceleration`, and a ruckig filter's `.filter.stop` (and `.from_initial`); `<controller>.filter.fault`, 1 once a filter found no admissible reference since the reset (a `joint_qp` filter's failed solve, after which it brakes, or with `solveFailure` `fault` holds at once, a `collisionObjects` pose at the reset that is not finite, which leaves its body where it was, with `faultOnPredictedOverlap` a solve that predicts an overlap, or with `obstacleInfeasible` `brake` a brake step that faulted, after either of which the arm holds), for a termination; `<controller>.filter.unsafe_pairs` and `<controller>.filter.relaxed`, a `joint_qp` filter's solves since the reset in which a pair's row braked as hard as the joints allow, and in which its collision rows relaxed to braking every joint; `<controller>.filter.relaxation_fallbacks`, its `minimum_violation` relaxations since the reset that fell back to braking every joint; `<controller>.filter.brakes`, `<controller>.filter.consecutive_brakes` and `<controller>.filter.brake_overlaps`, an `obstacleInfeasible` `brake` filter's brake steps since the reset (the solves `relax` would have relaxed or braked a pair in, and those whose tail failed its check; `unsafe_pairs` and `relaxed` stay 0), its brake steps in a row up to its last solve, and its brake steps after which its reference one solve period later overlapped (0 unless the geometry changed); `<controller>.filter.unsafe_pair_faults` and `<controller>.filter.conflict_faults`, an `obstacleInfeasible` `fault` filter's infeasible solves since the reset in which a pair's certificate went unmet, and in which its collision rows admitted no command together (`unsafe_pairs` and `relaxed` stay 0); `<controller>.filter.effort_dropped` and `<controller>.filter.effort_faults`, a `joint_qp` filter's solves since the reset whose effort rows were dropped, and with `effortInfeasible` `fault` that were infeasible because of them; `<controller>.filter.start_inside_safety`, its solves since the reset that found a pair inside the safety distance at the reset (at most 1), whatever its `startInsideSafety`; `<controller>.filter.failed_solves_<status>`, a `joint_qp` filter's failed solves since the reset with that status (its QP's updates that returned it, a refusal before any solve included), the snake_case of a `control::Status` other than `Ok` (`invalid_config`, `invalid_state`, `invalid_goal`, `model_failure`, `planning_failed`, `infeasible`, `solver_failed`, `limit_violation`, `fault_latched`), whatever its `solveFailure`; `<controller>.filter.unsafe_pair_share`, `<controller>.filter.relaxed_share` and `<controller>.filter.brake_share`, the share of the decision's `joint_qp` solves in which a pair's row braked as hard as the joints allow, in which its collision rows relaxed, and that were brake steps (`obstacleInfeasible` `brake`) (0 to 1, the same at any physics rate; for a fallback rate metric or a penalty); `<controller>.filter.jerk`, the filtered reference's largest jerk per joint over the decision's physics steps; `<controller>.filter.limit_excess`, how far each of the filtered controller's joints went past its position limit over the decision's physics steps (0 inside); `<controller>.filter.min_distance`, a `joint_qp` filter with a `collisionGeometry`: its smallest collision-pair distance (m) at the measured joints over the decision's physics steps, read at each step's start (at a reset, the reset's joints), measured only in a lab that reads it (with a `Min` metric, the episode's clearance at the start of each of its physics steps: the joints its last step ends at are in no decision's value); `<controller>.filter.predicted_min_distance`, the same filter's smallest raw collision-pair distance (m), as `filter.min_distance` measures it, at its reference one solve period after each of the decision's solves, where that solve's jerk takes it (at a reset, the reset's joints moving on at their velocities; while the filter holds after a `faultOnPredictedOverlap` fault, the hold point), measured only in a lab that reads it; below 0 after a solve that relaxed or braked a pair, it is the overlap `faultOnPredictedOverlap` faults on; the spec diff_ik arm's conditioning at the measured joints, `<controller>.ik.sigma`, `.null_speed`, `.self_motion`, `.velocity`, `.posture_offset` and `.limit_margin` (see `IkConditioning`). A spec `diff_ik` filter's joint reference (its IK's, the one the controller tracks) is `<controller>.filter.position` (and `.from_initial`), `.velocity` (`.ik.velocity`'s values, but at a moving reset the seed's) and `.acceleration`, and its TCP reference `<controller>.filter.tcp_pose` (x, y, z, qx, qy, qz, qw, w >= 0), `.tcp_twist` and `.tcp_acceleration` ([linear, angular] of the TCP's origin, the acceleration classical), in the frame and axes of `<controller>.tcp`. With a target filter in the spec's `jsc.ik` (the FR3 and Tianji `ik_jsc` specs have one) they are the filtered command, the target filter's sample that the IK followed. Without one they are a different quantity, the IK model's TCP at the joint reference (its twist J q̇_ref with the reference's velocity, low-passed under the spec's `reference_velocity_cutoff`); the `mjlab` solver has neither, so no `tcp_*` features. Until the first physics step after a reset, the model's TCP at the reset's joint reference (the measured joints, at rest or with the seed's velocity). Measure-only: reading them changes nothing. A registry arm's measured TCP velocity is `arm.tcp.linear_velocity_from_base` and `.angular_velocity_from_base` (the registry TCP point on the simulated links, in base axes). A filtered controller takes no `velocity` command. The `ik_jsc` IK's arm has the feature `<arm>.ik_infeasible_solves`: its solves since the episode's start that its limits left no admissible jerk (jerk formulation), each one a stop and not a fault; a `feature` metric with `reduce` `Last` logs an episode's count |
| `sharedIk` | One IK-JSC controller over the arms of every slot, each slot's arm `shared_ik` (`SharedIk`): `spec` (a superdex::control spec with a jsc section in setpoint mode and an ik section, relative to the lab), `specOverrides` (a merge patch on it), `gravityCompensation` (`full` or `none`), and `targetFilter` (`spec`, the default, the spec's target filter shaping each arm's pose input, or `none`: no target filter, each pose input its arm's IK goal as a step; not with a `target_filter` in `specOverrides`). A shared IK arm takes no action filter |
| `observations`, `critic`, `records` | Features (`task_features.h` grammar, `task.*`, or `<component>.<output>`): `name` (default: the feature), `noise` (`None`, `Uniform` in [`noiseLow`, `noiseHigh`], `Gaussian` with `noiseStd`), `noiseInjectProb` with `noiseInjectUniform` or `noiseInjectSo3`, `history`, `scale`, `clip`, `tanh` (soft-saturates the scaled values), `keys` (the `dr` feature), and for `<group>.joints.normalized` and `<group>.target_error.normalized` `normalizedClip` (clamp each mapped joint and target to [-1, 1]; default true) and `normalizedLimits` (the range mapped to [-1, 1]: `soft`, the slot's `softLimitFactor` of each joint's range, the default, or `hard`, the full range), also through `peak:`; terms, terminations and feature metrics that read these features get the default map; an observation entry's options are part of its policy input signature (a policy file's input `signature`, which the env and DAgger's experts must match); an input may also say what it read in training (`reading`), and the env then refuses the policy where the name reads something else; soft-limit features read the robot's slot `softLimitFactor`; `<object>.translation_in_<frame>` and `.rotation_in_<frame>.<quat|rot6d>` are an object's pose in a link's frame (`task_root` included). With several robots, such a feature reads both poses in one frame. A component's pose output (a goal, say) is in the frame of the pose it is made from: a `pose_command`'s `target` in that of its `frame`, for example. Distances `[m]`: `<object>.distance_from_<frame>`, `<object>.horizontal_distance_from_<frame>` (over the two world axes most perpendicular to gravity), `<object>.horizontal_offset_from_<frame>` (the absolute offset along each of those two axes, the lower axis first), `<object>.displacement` (from where the object was at the end of the episode's reset), and of a link set's centers of mass `links:<glob>.center_of_mass.mean_distance_from_<frame>` (the mean of each link's) and `.centroid_distance_from_<frame>` (their centroid's): the manipulation tasks' `fingertips_beyond`, `fingertip_centroid_beyond`, `displaced`, `outside_box` (with `thresholds`) and the insertion's horizontal error. Surface distances `[m]`: `links:<glob>.surface_distance_to_<entity>`, per link the least signed distance from the entity's surface (negative inside it) of every n/128-th of the link's n surface vertices, placed by the link's root frame: the manipulation tasks' `fingertips_penetrate`, a `Below` termination per entity. `<actuator>.constraint_violation` (one kind alone: `.position`, `.velocity`, `.effort`, `.fault`) is an actuator's worst violation over the control step's physics steps, from the start of each: its previewed positions q + T q̇ past the DOF limits less the margin (rad), speeds past the velocity limit less the margin (rad/s), 1 if a net effort reached its limit, 1 if the JSC_V3 whose efforts it takes failed an update; `<actuator>.constraint_margins` is its worst raw values per joint, positions' signed distances past those bounds, then speeds and net efforts over their limits; `<controller>.qp_limits` is a JSC_V3's: 1 for each of its QP's position, velocity and effort limits that was active, 1 if an update failed (`robot_control.h`'s `Violation` and `Margins`). `peak:<feature>` is a feature's largest value, each value on its own, over the control step's physics steps, each read right after its step (a contact force's peak, which the step's last physics step alone can miss); before an episode's first step, the feature now. `substeps_above:<threshold>:<feature>` counts the control step's physics steps at which any of the feature's values exceeded the threshold, each read right after its step (mjlab's `self_collision_cost` on `links:*.contact_force_other_than.<ground>`); before an episode's first step, whether one does now. `substeps:<feature>` is a feature read right after each of the control step's physics substeps, the substeps' values in order (a wrist wrench at the physics rate); before an episode's first step, the feature now for every substep. `<link>.joint_wrench` is the force and torque (world axes, N and N.m) of robot link `<link>`'s joint on the link, as the last physics solve found them (a flange F/T sensor before taring), 0 before the first solve; record phase only. On a skinned robot, a link's `contact.any.<object>` also counts the skin's contact points nearest its bone along the fingers (from their common base link to their tip links, `fingers.*.groups.tipLink`). `<link>.contact_force_from_base.<actor>` (also of a link set, 3 values per link, and of a task object) is the contact force `<link>.contact_force.<actor>` takes the norm of, as a vector `[N]` in base axes (the task frame's), 0 before the first solve; a record feature like it, which a component reads through `BindContext::SenseFeature` |
| `events` | `name`, `kind` (`palm_tilt`, `interval_push`, `object_support_fadeout`, `pose_from_start` (an object's pose relative to its pose at reset: `translation`, `rotation`); `superdex_lab/tasks/reorient/`; `joint_pool_reset` (a joint controller's start drawn from a `.pose_pool`), `pose_pool_objects` (task objects placed at a `.pose_pool` row's points, or parked; with a `rowKey`, both and a `pose_command` read one row; with an `activeLimitGlobal`, only the row's first k active objects, k a lab global's value), `superdex_lab/tasks/pose/`; or `randomize_field`, below), `params`; the kind decides whether it acts at resets or at intervals (`randomize_field`: its `temporal` param). Reset events are custom resets: they may place objects, set joints or restore a recorded frame (`StepContext::Restore`) |
| `commands` | `name`, `kind` (`position_command`, `orientation_goal`, `pose_command`, `pose_trajectory`, `pose_pool_path` (a joint controller's progress along a row's joint-space path from a paths file; with a `rowKey`, the row the others read); `superdex_lab/tasks/{lift,reorient,pose}/`), `params`. Each list runs in order, events before commands, as mjlab: interval events fire before the commands update, reset events before the commands resample. A reset writes the DR after the reset events and before the commands, but the reset `encoder.offset` entries first, before the reset events (a restore or a pool reset takes the controllers' inputs from their readings) |
| `terminations` | `name`, `feature`, `compare` (`Above`, `Below`, `AtLeast`; a NaN value ends the episode as `non_finite`), `threshold`, or `thresholds` (one per value of the feature, e.g. a box's half extent per axis), `substeps`, `timeOut` (off by default: when on, the termination ends the episode as a truncation, outcome `time_limit` with its name, which PPO bootstraps, as mjlab's `time_out=True`; e.g. a reference that ran out), `success` (off by default: when on, the termination ends the episode as a success, outcome `success` with its name, terminal as the task's success is, so every success count sees it: the trainer's `eval/success_reset`, `superdex_eval`'s success rate without a `successMetric`, the `task_success` term kind and the records; e.g. a scripted plan that ended with its goal met; not with `timeOut`; see Episode endings for the order) |
| `taskCriteriaAt` | When the task's criteria (its file's `terminationCriteria`) are checked: `decision` (empty, the default) once per decision, after its physics substeps, so that what holds only between two decisions' ends does not count, as mjlab checks its terminations; `substep` after every physics step, in the bot scene (the labs that check so wrote it when the default changed) |
| `faultPolicy` | What a failed update of a slot's arm does to the episode, for an arm that can fail one: a JSC_V3 or OSC_V3, the registry's or the bot scene's, or a shared IK arm. Either way the arm handles the failure as its controller does (a JSC_V3 or the shared IK holds where it failed, with its spec's hold gains), and `arm.fault` (`<slot>.arm.fault`) reads 1 until reset. A JSC_V3's or OSC_V3's first failed update since the reset is `arm.fault_status` and its IK's status `arm.fault_ik_status` (`superdex::control::Status` integers, 0 before a failure and for a shared IK arm), for records. `end_episode` (the default): the episode fails at the end of that decision, as a termination on the feature would end it, named `arm_fault` (`<slot>_arm_fault`); a lab termination on the feature keeps its own name, and may not be a time-out (`timeOut`) or a success (`success`), which would make the fault a truncation or a success. `hold_position`: the episode runs on unless a termination reads that feature |
| `senseTiming` | When records and terminations read what the components' `Sense` derives from a decision's physics: `live` (the default) after `Sense`, so they see this decision's `Sense` outputs; `previous` before it, so they see the previous decision's (the order before). The terms read them after `Sense` either way, and termination samples at the physics substeps see the previous decision's in both. Outputs a component computes in `Update` (e.g. `orientation_goal`'s, see `updateInSense`) are read one decision late by records, terminations and terms either way. The record row a reset writes shows no `Sense` of its own in either mode: a reset runs no `Sense`, and the outputs hold their declared values again (or what the component's `Reset` and the reset's `Update` wrote) |
| `rewards`, `metrics`, `curricula` | C++ terms named as mjlab's functions (`task_success` and `feature` in `lab_kinds.h`, the rest in `superdex_lab/tasks/{lift,reorient}/src/*_terms.h`): `name`, `kind`, `params`, and a reward's `weight` (a reward is weight x value x dt) or `weightGlobal` (a declared global it reads its weight from, which a curriculum may set), a metric's `reduce` (`Mean`, the default, `Last`, `Max`, `Min` or `Sum`, over the episode's decisions), a curriculum's `global`. `actuator_limits` (`lab_kinds.h`'s `RegisterCoreKinds`) is the limits reward on an actuator's `constraint_margins`, off unless listed |
| `globals` | `name`, `default` (where training starts), `eval` (the value evaluations use; required: the loader refuses a global without it); each must be read as `global.<name>` (by a feature, an input or a `weightGlobal`) |
| `poseClasses` | Per name, `[low, high]` ranges `posX`, `posY`, `posZ`, `yaw`, `roll`, `pitch`, or `uniformRotation` |
| `objectFrames` | Per task object, `translation` `[m]`: the object's frame on its first actor, for an object whose prefab's origin is not the point the task places and measures (a cube's corner, not its center); every pose feature and placement of the object is of this frame. A task object may be an articulated prefab: its frame is on its root link, its velocity features are the root link's, its `contact_force` and `contact.*` features cover all its links, a contact feature that names it counts contacts from any of its links, resets and `Place` set its free root at rest, `Push` adds to its free root's velocity, `resetValidity` boxes its links as they lie when the env is built, and `entities` name its links by role (`<object>/<prefab>/<link>`) |
| `measurements` | The measurement sensor each joint group's joint position features read, by group, e.g. `{"end_effector": "joint_encoder"}`: the sensor of that name among the group's robot's bot's sensors (declared in its bot file), whose axis labels name joints (a `SENSOR_JOINT_ENCODER`, or a delay line over one). The group's joint position features, observations, critic and records alike, read the positions of its latest sample in the bot scene's sensor graph, which steps after every physics step: its samples are joint states ({2, joints}: positions, then velocities). An unmapped group's features, joint velocities, poses, terms, terminations and components read the simulation |
| `jointGroups` | Further joint groups, each a copy of a controller's or robot's group under another name, e.g. `{"end_effector_sim": "end_effector"}`: the same joints, targets, initial pose, efforts and action filter, named apart so that `measurements` can map one and not the other (a critic reading the simulation while the policy reads the encoder). The name may be no other group's or pose's |
| `entities` | Scene actors the features name by role, e.g. `{"table": "table", "floor": "floor"}` (the Lift lab's fixtures): rigid actors also support record contact features such as `table.contact_force.<actor>`, and dynamic rigid actors the velocity features of their root frame (`<role>.linear_velocity_from_base`, `<role>.angular_velocity_from_base`); each role is a pose, the actor's root frame, whatever the actor is (a scene bot's link or articulated actor, a base scene's fixture, a task object's actor), so `table.translation_from_base` or `links:<glob>.center_of_mass.mean_distance_from_table` read it, and `links:<glob>.surface_distance_to_floor` reads its actor's surface. An actor is named as a contact feature's: its name, or its name's part after a `/`. A role may not already name a pose or a joint group |
| `resetValidity` | `object`, `links` (a link glob or a link set, e.g. `end_effector.groups.collision`), `depth` (0.002 m), `retries` (10): a reset redraws the pose classes while a vertex of a link's surface lies deeper than `depth` inside the object's bounding box |
| `dr` | DR entries by registered key (`key`, `distribution`, `temporal`, `target`); each key is an alias of a field and operation below (`dr::BuiltinKeys`, e.g. `dr/robot/hand_link_friction_scale` is `contact.coulombFrictionCoefficient` with `scale`), drawn under the key's name |
| `variants` | Named variants of the lab, each changing `randomInitialStep`, `episodeS`, `dropNoise` (observation and critic noise), `dropStartupDr` (startup `dr` entries and `randomize_field` events), `dropEvents` (the lab's events it removes, by name; a removed `randomize_field` event draws nothing), `physicsHz`, `integrationMethod`, `newtonRelStepTol`, or appending `dr` entries (e.g. an evaluation profile's contact damping; not startup entries in a variant that drops them); `train` is the lab as written |

A lab's resolved config, `DumpLabConfig` (`task_env_config.h`), is a lab file of every field, defaults included, with its variant applied, `variants` empty and its paths absolute: loaded as `train` from any folder, it gives the same config, and its own dump is the same text. Keys are sorted, so two dumps compare with `diff -u`.

Every run writes the config it ran beside its outputs (`WriteRunConfig`, `run_config.h`), from the exact `LabConfig` it hands to `Collector::Create` or `TaskEnv::Create`: `superdex_eval` as `<out stem>.resolved.superdex_lab` and `<out stem>.run.json`, `superdex_record_episodes` and `superdex_clip` as `resolved.superdex_lab` and `run.json` in their output folder, and superdex_learning's trainer (rank 0, `Collector.write_run_config`) in `params/`. `run.json` holds the program, its command line, the variant, the policy, the episodes, the revision its caller gives (`--revision`, else null), the seed, each global's value at the start (training: its default; otherwise its eval value), `globalsFrom` (the tool's `--globals`: `eval`, every tool's default, or `default`, which starts the globals of `superdex_eval`, `superdex_clip`, `superdex_lab_cli` and `superdex_record_episodes` where training starts), a `--dr-values` file with its hash, and the scene's and task's XXH3 hashes; `superdex_eval --actuators robot`'s also holds `armEffortLimitScale`, the effort scale each slot's arm runs at with its source, as `engine-defaults` lists it. `superdex_lab_cli dump --lab LAB [--variant V]` prints a lab's resolved config. `superdex_lab_cli files --lab LAB [--variant V]` prints the files one env of it reads (`TaskEnv::InputFiles`): its lab files, scene and loaded bots, task, robots registry and specs, the files its components name and the root markers its bot paths resolve through, which a copy of the lab elsewhere needs at the same relative paths. `superdex_lab_cli engine-defaults --lab LAB [--variant V] [--out FILE]` builds one env of it with its DR at nominal (`NominalConfig`: the startup DR dropped, before any reset) and writes its engine values as a flat JSON table sorted by key (`EngineSettings`, `engine_settings.h`): the scene's solver settings and gravity, each actor's contact parameters and mass, the contact pair overrides, the env's rates, settle steps and `taskCriteriaAt`, each slot's arm effort scale, and each slot's built controllers (`superdex.slots.<slot>.controllers.<name>`: the type, and a `LAB_JOINT_PD`'s stiffness, damping and effort limit per joint or a `LAB_JOINT_ACTUATORS`' actuators, with the source `registry default: <type>, spec <file>`, `lab: <type>` or `scene`; e.g. a registry gripper's default `width` controller, whose registry end-effector actuator rows apply only with `"end_effector": "actuator"`; the setup log lists them too, once per process), each with its value, its source (`lab`, `lab default`, `asset` or `Mochi default`; an arm's effort scale has those of `armEffortLimitScale` in `slots`) and the lab field or `randomize_field` family that sets it. Run it on a run's `resolved.superdex_lab`; superdex_learning's trainer writes `params/engine_defaults.json` on rank 0 (`superdex.lab.engine_defaults`) before its `Collector` starts.

### One name, one meaning

An observation's `name` says what the policy reads, and says it for every lab: the same quantity,
in the same frame, from the same zero, at the same scale and time, and either exact or as a sensor
or an estimate shows it. Joint angles in rad and the same angles mapped to -1..1 have the same
width. If one name stands for both, the policy reads the wrong numbers, and nothing fails unless its
file says what its inputs read (`reading`):

- A policy file is matched to a lab by its inputs' names, widths and order.
- Weights carried into another training are matched by position and width only.

- **What may differ under one name:** the object (`object_pos` of a cube or a cylinder), the
  robot's side (its slot), the noise and the number of past values.
- **What needs another name:** everything else. The tool's position in the base frame is one name,
  ten times its way from the start another; so are `action` and `action.previous`.
- **The critic** may read the exact value of what the policy reads as seen, under the same name.
- **Outputs that other components read** follow the same rule. What a component offers both exactly
  and as a source shows it has two names, and the seen one says so: `goal.twist` is the true cube's,
  `goal.seen_twist` what the source shows. An output without such a twin that follows the source
  says so in its kind's header. No test sees a mix-up here.

### Official names

[`assets/observation_names.json`](../../assets/observation_names.json) lists the names that our labs
use for what a policy or a critic reads. Each has a sentence that says what it is, its unit, and
the features that count as it. Look a name up there before you use it: some older ones still mean
two things, `joint_pos` and `last_action` among them.

- **Loading a lab warns about two things,** once each: an official name for something else, and a
  name that is a letter or two off the official one for what it reads. The lab still loads. Any
  other new name is fine and says nothing. Only what the policy reads is checked, not the critic.
- **Labs elsewhere are checked, too,** if they build on a station, control or task file from
  `assets`. A lab looks for lists in its own folder, in those of the files it builds on, and in all
  folders above them. So a project can keep a list of its own names next to its labs.
- **A new name in `assets/tasks` needs an entry,** and a test over all labs says which one is
  missing. One entry in `reads` is one meaning, and ` | ` joins features that mean the same. A new
  meaning gets a new name. `"older": true` marks a use that new labs shouldn't take over.

## Base physics profile

Training and evaluation automatically use `superdex_2026_12`: 0.1 mm smoothing half-distance, a matching 0.1 mm threshold for zero linear offset, and a Newton `relStepTol` of `1.1920929e-6`. A published version never changes its values. It does not set the integrator, damping or iteration cap. The optional `physicsProfile` controls those, and its own tolerance wins over the base's. To pin the version and override just the threshold, for example:

```json
{"integration": {"basePhysicsProfile": "superdex_2026_12", "penaltyThresholdDefault": 0}}
```

The collider supplies the smoothing, so Lab applies these defaults to fixtures, spawned objects, robot links and skins. An explicit 5 mm width in an asset is indistinguishable from the inherited value. Only that width receives the lab fallback, and only on those actors does the 1 mm threshold receive its fallback. Other widths keep both calibrated values; a custom threshold, including zero, also survives. Domain randomization runs last. Use `skin_contact` for the skin itself.

The tolerance works the same way: `newtonRelStepTol` in the lab wins, and a scene keeps its own value unless that value equals Mochi's default.

`resolved.superdex_lab` pins the base version and any explicit keys. `run.json` records the resolved values and their sources under `physicsDefaults`; it does not read the scene, so a tolerance the scene sets shows only in the trainer's `engine_defaults.json`, which lists the effective solver and per-actor values and sources.

To replay a run saved before the profiles, set `basePhysicsProfile` to `superdex_pre_2026_12` and omit the overrides. It restores the 5 mm / 1 mm contact fallback and, under backward Euler, `relStepTol` 1e-12 even over the scene's. A run whose build already used Mochi's default tolerance (from 23 Dec 2026) also needs `newtonRelStepTol` `1.1920929e-06`. A `resolved.superdex_lab` without the key loads with a warning that says so. It does not restore historical asset revisions or random draws.

## Randomizing any field

A `randomize_field` event randomizes a field of the world by path, as mjlab's `randomize_field` event term: its params say what to draw, how, and when (`temporal`).

```json
{"name": "finger_stiffness", "kind": "randomize_field",
 "params": {"field": "contact.penaltyCoefficient", "target": "robot/groups/collision",
            "distribution": ["log_uniform", 0.5, 2.0], "operation": "scale", "temporal": "reset"}}
```

- `field`: `<family>.<path>`, below. A path no family has fails the lab file, listing the families or the family's fields.
- `target`: a DR selector (`bot/<bot>/links|joints/<glob>`, `bot/<bot>` (the bot's articulation, for `bot.*` fields), `spawn/<glob>`, `spawn/<object>/links|joints/<glob>` (an articulated task object's links or joints, as a bot's), `scene`, `scene/<glob>` for fixtures by their names in the base scene, `pair/<selector>|<selector>` for actor pairs, a role target such as `robot/groups/<group>`, `robot` for `action.delay`, or `sensor/<glob>` for the bot scene's measurement sensors by node name, `<bot>/<link>/<sensor>` or a scene sensor's name).
- `distribution`: a DR spec tuple, including `["gaussian", mean, std]`, `["gaussian_vec", means, stds]` (one normal per component), `["uniform_direction", lo, hi]` (a 3-vector: a direction uniform on the sphere times a length uniform in [lo, hi]) and `["uniform_int", lo, hi]` (integers, both ends included). Its width is 1 (every target and component), the components drawn (each target alike), or targets times components. A gaussian may end with `{"clipSigma": k}` (k > 0, off by default): each normal draw is clamped to [-k, k], so every value lies within mean ± k std, e.g. `["gaussian_vec", [1, 1, 1], [0.002, 0.002, 0.002], {"clipSigma": 3}]`.
- `operation`: `abs` (default), `scale` or `add`, always from the field's value when the env was built, so draws never accumulate.
- `axes`: the components of a vector field to draw (e.g. `[2]`, gravity's z); the others keep their values.
- `temporal`: `startup`, `reset` (default), or `interval` every `intervalS` [lo, hi] seconds, as a DR entry's.
- `stream`: the random stream it draws from in place of its own (its name's). Events and `dr` entries (which take `stream` too) that draw from one stream draw one value, so that, say, one stiffness scale moves every controller's gains: they need the same distribution and `temporal`, and no interval event shares a stream.

A lab of several slots takes no `randomize_field` events yet.

The draws are DR values under the event's name: `TaskEnv::DrValues` records them, the `dr` feature's `keys` read them as critic or record inputs (the draw itself: a `scale` event's ratio, an `abs` event's value, an `add` event's offset; components average, and `<name>[i]` takes one; the feature `dr.<name>` is all of one entry's values as drawn, as wide as its distribution, NaN for an entry that does not run, which a component can read: a startup entry's from the first reset on, a reset entry's from the reset's DR on, so a reset event's `Reset` still sees the previous episode's), and episodes replay from their seeds. Startup and reset events draw with the `dr` entries, before the other events; interval events draw before the other interval events, and a reset restores their fields' values first. Two entries may not write one field.

| Field | Targets | What |
|---|---|---|
| `contact.<field>` | links, spawn, fixtures | Any number of Mochi's `ContactParams` by name: `penaltyCoefficient` (stiffness), `penaltySmoothingHalfDistance`, `coulombFrictionCoefficient`, `normalViscousDampingCoefficient`, ...; a startup `normalViscousDampingCoefficient` on a skinned bot's links also damps its skin (one value), since an undamped skin leaves its contacts undamped; no other contact field reaches the skin |
| `joint_friction.<field>` | joints | Any number of Mochi's `ArticulatedJointFrictionParams`: `coulomb`, `stictionExtra`, `viscous`, `falloffVel`, `stribeckVel` |
| `joint.armature` | joints | Each joint's armature |
| `joint.position` | joints | Each DOF's position, set (`abs`) or offset (`add`) from the pose the reset restored, clamped to its limits (Reset only); the joints keep the restored velocities, at rest with no construction settle. `add` with `["gaussian_vec", means, stds]`, draws one std per DOF |
| `bot.root_position` | bot | The bot's root position [m], world axes, set (`abs`) or offset (`add`) from its position when the env was built on the entry's `axes` (all three without), its other axes and its rotation kept, so that entries on different axes of one root compose (Reset only) |
| `bot.root_rotation` | bot | The bot's root turned by a rotation vector [rad] in world axes from its rotation when the env was built, its position kept (`add`, all components; Reset only). With `bot.root_position`, each drawing `["uniform_direction", 0, max]`, perturb a robot's mount |
| `body.density`, `body.mass` | links, spawn, fixtures | A body's density, or its mass [kg] through it: mass and inertia scale about the body's own values (explicit or from its shape), center of mass kept |
| `body.mass_com` | spawn | [mass ratio, center of mass offset (3)] of free rigid actors as one pseudo-inertia perturbation (nominal [1, 0, 0, 0]) |
| `body.position` | fixtures | A fixture's position [m], world axes (a table's height: `axes` [2], `add`); task objects still spawn where the task places them |
| `body.com_offset` | bot links | An offset [m] of each link's center of mass in its own axes, one (3) for all links or one per link, mass and inertia about the center of mass kept, written into the bot's prefab (Startup, `add`): mjlab's `body_com_offset`. With `body.pseudo_inertia` on the same links, the two edit the prefab in the order the lab lists them; `body.mass_com` acts on free actors, not bot links. Only the simulation moves: a controller's own model of the robot (a JSC arm's dynamics model) keeps the nominal centers of mass |
| `body.pseudo_inertia` | bot links | [alpha, d (3)] per link, a pseudo-inertia perturbation written into the bot's prefab; links need explicit mass properties (Startup, `abs`) |
| `body.shape_scale` | bot links, spawn | A link's shape scaled about its center, or a task object's prefab of rigid actors about its origin by one scale or by three, one per prefab axis (each actor in the prefab's axes, without `rotation`, `shapeRotation`, `renderModelRotation` or an explicit `momentOfInertia`), masses kept, written into the prefab (Startup, `abs`) |
| `pair_contact.<field>` | pairs | Mochi's contact override of each actor pair: `penaltyCoefficient`, `frictionFalloffVel`, `viscousFrictionCoefficient`, `coulombFrictionCoefficient`, `normalViscousDampingCoefficient`; a pair without an override of the field takes `abs` only |
| `scene.gravity` | `scene` | The gravity vector [m/s²], world axes; a reset event that sets gravity (`palm_tilt`) replaces the draw for its episode |
| `actuator.<field>` | `actuator/<bot>/<part>`, `slot/actuator/<slot>/<part>`, `actuator/robot/<part>` | A robot actuator's per-joint `stiffness`, `damping`, `effortLimit` (an unbounded limit stays unbounded unless set with `abs`) or `naturalDamping`; an idc_jsc actuator's law Kp, Kd and effort limit (a pd_gravity_comp actuator's stiffness and damping) |
| `controller.params.<field>` | `controller/<bot>/<name>`, `slot/controller/<slot>/<name>`, `controller/robot/<name>` | A real or array field of a BASIC_JSC_PD's or BASIC_OSC_PD's params (e.g. `Kp`, one component per DOF) |
| `controller.spec.<json path>` | `controller/...` of an OSC_V3 or JSC_V3 (a registry arm's is `controller/robot/arm`) | A number or array of its spec, e.g. `controller.spec.jsc.kp`, as a merge patch on its specOverrides; the controller is rebuilt with it (Startup or Reset; about 1.6 ms per rebuild of FR3's JSC_V3) |
| `filter.spec.<json path>` | `filter/<controller>` | The same of a diff_ik filter's ik_jsc spec, e.g. `filter.spec.jsc.ik.gain`, written before the filter is built (Startup only) |
| `action.delay`, `action.delay_decisions` | `robot` | Physics steps (or decisions) every robot's controller inputs reach its controllers late, as Isaac Lab's delayed actuators; early in an episode they hold the episode-start inputs. Velocity and effort targets are not delayed |
| `sensor.delayMs`, `sensor.jitterMs` | `sensor/<glob>` (the bot scene's measurement delay lines, `SENSOR_DELAY_LINE`) | A measurement's latency and its jitter [ms]: each delay line's `delayMs` or `jitterMs`, one value or one per line (Startup or Reset). Every selected delay line must run for a mapped measurement (`measurements`), else the entry is refused naming it; so is an entry whose largest `delayMs` + `jitterMs` exceeds a line's `bufferMs`, naming the line and its `bufferMs`. The lab delays no observations: latency is a measurement sensor's |
| `encoder.offset` | joints | The joints' encoder offsets, as `dr/robot/joint_encoder_offset`: the bot's joint encoders, the controllers that drive the joints, the shared IK and the robot driver's gravity read them with it; controllers with no model of the arm (such as the mjlab diff_ik filter) refuse it, naming the replacement in the log (one value or one per target joint, `abs`); no physics |

## Transfer test: explicit actuators

Our builtin actuators already write an explicit force each physics step. Only two parts are implicit:
- `position` and `pd` write their damping kd into the joints' viscous friction, which the integrator treats implicitly;
- `idc_jsc` splits M(q) into a diagonal pd part and an explicit rest.

Two settings run a lab's actuators explicitly. Neither changes the lab file or the registry.
- A slot's `actuatorMode: "explicit"` (or a variant's `actuatorMode`) runs the robot as the robot runs it.
  - An `idc_jsc` (inverse_dynamics) arm becomes the arm's JSC_V3 with its QP, in setpoint mode, on motors. It takes the law's gains, feed-forward flags and constraints, and holds position on a fault.
  - Unset values are the spec's. An `idc_jsc` entry without an `effortScale` runs at the spec's `effort_limit_scale` here, while builtin it clips at its full limits.
  - The other actuators take their explicit forms below.
  - It needs the lab's `physicsHz`, the rate the robot's controller runs at.
- A slot's `explicitActuators` swaps each actuator, `idc_jsc` included, for its explicit form, with the same gains, limits, armature and friction, and no QP. It separates implicit vs explicit integration from QP enforcement.

| Builtin | Explicit form |
|---|---|
| `position`, `pd` | `ideal_pd`: clip(kp e − kd q̇) |
| `idc_jsc` | `idc_jsc` with `explicit`: clip(M(q)(Kp e + Kd ė) + b(q, q̇)), as a `motor`; velocity feed-forward as the lab sets it |
| `pd_gravity_comp` | `pd_gravity_comp` with `explicit`: clip(kp e − kd q̇ + g(q)), as an `ideal_pd` |
| `motor`, `ideal_pd` | unchanged |

A joint controller that is not an actuator part, such as a gripper's BASIC_JSC_PD, keeps its native damping. The env logs a warning naming it.

`superdex_eval` runs a trained policy this way:

```
superdex_eval --lab lift_fr3_2f85.superdex_lab --variant eval --policy model_1499.superdex_policy \
    --episodes 256 --seed 0 --out transfer/rows.jsonl --transfer lab,explicit,explicit@1000,robot \
    --velocity-limits 2.62,2.62,2.62,2.62,5.26,4.18,5.26
```

- `--transfer` runs the same episodes once per row. A row is `lab`, `explicit` (`explicitActuators`) or `robot` (`actuatorMode` explicit), at the lab's physics rate or at `@<Hz>`.
- It writes each row's episodes to `transfer/rows.<row>.jsonl` (`@` written `_`) and the table to `transfer/rows.md`.
- Each row adds the drive metrics of `--drive-group` (default `arm`):
  - `drive/tracking_rms` and `drive/tracking_max`: the arm's |q* − q|;
  - `drive/effort_ratio_max`: the peak |τ| / limit;
  - `drive/saturated_share`: the share of decisions with a joint at or above 0.98 of its limit;
  - `drive/joint_speed_max`: the fastest joint;
  - with `--velocity-limits` (one per joint of the group, e.g. the arm spec's `velocity_limits`), `drive/over_velocity_share`: the share of decisions with a joint at or above its limit.
- The effort metrics read each decision's last physics substep.
- `--actuators lab|explicit|robot`, `--physics-hz` and `--integrator` set one run the same way.

The metrics come from the features `<group>.target_offset`, `<group>.effort_ratio` and `<group>.joint_velocities`, through the term kinds `feature_rms`, `feature_abs_max` and `feature_any_above`. A lab can name them too.

These five need the group to have joint targets and actuator effort limits, which an arm behind an action filter (diff_ik, joint_qp: e.g. an idc_jsc lift arm or a joint_qp reaching arm), a pose-input arm (OSC) or a JSC_V3 arm (which clips in the controller, so `effort_ratio` reads 0) lacks. `--drive-metrics extended` (default `basic`, the five above) adds each of these whose feature the group has and leaves out the others (the log names them):

- `drive/reference_tracking_rms` and `drive/reference_tracking_max`, from `<group>.reference_offset`: the joint reference the arm's filter last wrote, which its controller tracks, minus the measured joints (reference − measured, as `target_offset`);
- `drive/clip_ratio_max` and `drive/clip_saturated_share` (at 0.98), from `<group>.clip_ratio`: |τ| over the effort the controller clips at, an actuator's limit as it stands or a JSC_V3's or OSC_V3's spec effort limit times its `effort_limit_scale` (saturation);
- `drive/effort_vs_rating_max`, from `<group>.effort_vs_rating`: |τ| over the rated limit, an actuator's `effortLimit` before its `effortScale` or the spec's effort limit (hardware);
- `drive/pose_position_error_max` and `drive/pose_rotation_error_max`, from `<group>.pose_tracking_error.position` (m) and `.rotation` (rad): a pose controller's tool pose against its pose input (`<group>.pose_tracking_error` is the pair); an OSC's, not a joint arm's behind `diff_ik`, whose controller reads joints, so diff_ik arms have neither.

The basic metrics, and `effort_ratio`, are unchanged.

## Actuator constraints: signal, reward, termination

An actuator's `constraints` (see `slots`) are the bounds the robot's controller keeps. Builtin, nothing enforces them; with `actuatorMode: "explicit"` an inverse_dynamics arm's JSC_V3 QP does. Three opt-in tools measure them. They work in both modes, and each takes the worst value over the decision's physics steps.

1. Signal: the record feature `<actuator>.constraint_violation`, and one kind alone as `<actuator>.constraint_violation.position` (`.velocity`, `.effort`, `.fault`). A lab logs it as a metric:

```
"metrics": [{"name": "arm/constraint_violation", "kind": "feature_max", "reduce": "max",
             "params": {"feature": "fr3.constraint_violation.position"}}]
```

2. Reward: `actuator_limits`, off unless listed. It charges how far each joint's worst value went into a band before its bound (`lab_kinds.h`'s `RegisterCoreKinds`):

```
"rewards": [{"name": "limits", "kind": "actuator_limits", "weight": -1.0,
             "params": {"actuator": "fr3", "position": {"band": 0.1},
                        "velocity": {"ratio": 0.9}, "effort": {"ratio": 0.9}}}]
```

3. Termination, off unless listed. It ends the episode when a kind passes a threshold; with `substeps` it checks every physics step. Terminations fire on any value of a feature, so name one kind; the effort and fault entries are 0 or 1:

```
"terminations": [{"name": "joint_limit", "feature": "fr3.constraint_violation.position",
                  "compare": "Above", "threshold": 0.05, "substeps": true}]
```

A JSC_V3's own QP flags are `<controller>.qp_limits`: its position, velocity and effort limits active, and a failed update.

## Unfiltered step commands

An RL setup that commands position steps, with no trajectory shaping and no feed-forward, needs these settings per controller path. Each is opt-in, and the controllers' QP velocity and effort caps, JointQp's collision rows and the fault policy stay as they are.

| Arm path | Step command |
|---|---|
| Joint slice with no action filter (`LAB_JOINT_PD`, `actuator` parts: `position`, `pd`, `idc_jsc`) | Already a step: leave the controller out of `actionFilters`. The input carries no reference velocity, so idc_jsc's feed-forward terms are zero |
| Registry JSC_V3 arm | `slots.<slot>.armFilter` `none`: each joint goal is the reference, with zero velocity and acceleration (setpoint mode). With the spec's filter kept, `armFeedForward` `off` drops its reference velocity and acceleration from the law |
| idc_jsc arm behind `joint_qp` or `ruckig` | `slots.<slot>.armFeedForward` `off`. The filter still plans the reference, but the law takes no feed-forward from it |
| diff_ik arm (spec solver) | `actionFilters[].targetFilter` `none`: each pose input is the IK's goal as a step. Add `armFeedForward` `off` to drop the IK's reference velocity from the arm's law |
| Shared IK arms | `sharedIk.targetFilter` `none` |
| mjlab diff_ik (`solver` `mjlab`) | Already a step: it writes joint positions alone |
| Scene OSC_V3 or JSC_V3 | No lab key yet: no lab drives one, and an OSC_V3 spec requires its `osc_qp.task.filter` |

## A controller failure is a signal

Only the lab's terminations end an episode on what the robot does. When a JSC_V3 arm fails an update (its QP finds no admissible command), the arm holds position with its spec's hold gains until the next reset, and the failure is a feature: `arm.fault` (`<slot>.arm.fault` per slot) is 1 from the failed update until the reset, and `<actuator>.constraint_violation.fault` and `<controller>.qp_limits` report it per decision. A lab that should end the episode then lists the termination, as the Reach and Lift labs do:

```
"terminations": [{"name": "fault", "feature": "arm.fault", "compare": "Above", "threshold": 0.5}]
```

Without it the episode runs on with the arm held. The runtime ends an episode itself only on a non-finite value (next section), and steps that set an error need a reset.

## Episode endings

An episode ends at the first of these, in this order each decision:

- a non-finite value, the runtime's own guard and the one ending that is not a lab term: an action value, a controller target after the action, or a bound actor's physics state, checked before every physics substep so that neither a controller nor Mochi's step (which asserts on a non-finite body) reads it. A component effect given a non-finite value (`Place`, `Push`, `SetGravity`, `SetJoints`, `Support`) does not apply, and the next decision ends the episode;
- a lab termination that holds (`terminations`, neither `timeOut` nor `success`), as Failure with its name;
- the task's own failure criteria;
- a lab termination with `success` that holds, as Success with its name;
- the task's own success criteria;
- a lab termination with `timeOut` that holds, as TimeLimit with its name (a truncation, bootstrapped as the time limit is);
- the time limit.

So at one decision every failure beats every success, and a success beats a truncation. Within each kind the lab's terminations count in their listed order, and the first that holds names the ending.

A non-finite value ends the episode as outcome `non_finite`, without an error: the step's terms are zero, the transition is invalid for learning, and the next reset starts a new episode as after any other ending, so training and evals go on. The episode's result says which value it was (`TaskEpisodeResult::nonFinite`), e.g. `action[3]`, `targets: arm[3] (fr3_joint4)`, `state: fr3_v2_dg5f_right joint fr3_joint4 velocity` or `effect: lifter push`. It is logged like a termination:

- `superdex_eval` rows: `"outcome": "non_finite"` and `"nonFinite": "<value>"`;
- the collector's episode records and the Python records: `non_finite`;
- training logs: `Episode_Termination/nan_guard` (the training-log name of the `non_finite` outcome), and `Episode_NonFinite/action`, `/targets`, `/state` or `/effect` for what it was, next to the lab terms' `Episode_Termination/<term>`.

## Tools

Each tool does one job, and any policy file drives any of them.

| Tool | Job |
|---|---|
| `superdex_eval` | Scores a policy on a lab's episodes: a row per episode and the success rate with its 95% Wilson interval. `--describe` prints the lab's policy interface |
| `superdex_record_episodes` | Records a policy's episodes as `.rrd`, one file per episode, to view (`--series` adds every feature and component output) or to pack into a frame bank (`.superdex_framebank`, superdex_recorder) |
| `superdex_lab_cli` | `collect` measures collection speed (`--consecutive-decisions` sets the most decisions a worker takes in a row on one env), `step` prints the features after each decision (`--bank` resumes a frame bank's frame first), `frames` writes a frame bank episode's observations |

`--policy` takes a `.superdex_policy` file (an MLP, acting deterministically) or a scripted
policy's JSON file (the reach family's `reachDls`, say).
`superdex_lab_cli` also takes `random` and `zero`.

Every lab C++ app links `superdex_lab_allocator`: mimalloc's operator new and delete (malloc stays
the C library's). The trainer, a Python binary, uses jemalloc.

## How to show your plan

Recordings draw a robot's end effector two more times, see-through: **green** (`lab/commanded`)
where its controllers are told to hold it, and, if there is a plan, **blue** (`lab/plan`) where that
plan has it. The gap between them is what comes on top of the plan: the policy's correction, its
noise, and any limit that a controller applies. `superdex_record_episodes --ghosts off` leaves both
out.

- **Green needs nothing** from a lab. Only a robot without a position target (effort commands) or
  with a scaled bot has none.
- **Blue needs nothing where an action corrects a plan:** its `offset` is a command's output
  (`<instance>.<output>`), or it takes a `stream` (`actions`, in the reference above). The plan is
  what the same decision makes of a zero action, without noise. The robot's other controllers have
  no plan, and are drawn where they are commanded.
- **A C++ controller that adds its own path to its input** says itself where it holds the robot, and
  where its path alone would: it implements `TargetSource` (`controllers/target_source.h`).

Both show targets before an action filter smooths them.

## Batched policies: parked envs

A `BatchedPolicy` (`batched_policy.h`, no CUDA) acts on batches of envs from its own threads, as a
GPU image policy does, batched per GPU. `CollectorPolicy::batched` is the third acting kind beside
`mlp` and `scripted`. Teacher labels, mixing (`expertFraction`), `actionStd` noise, records, terms,
curricula, globals and DR behave as with an inline MLP: the same deterministic policy gives the
same records, byte for byte, inline or batched, whatever the batching, threads or scheduling.

**A stream's states.** A stream of a batched policy is ready (queued), leased (a worker holds it)
or parked (the policy holds its decision). A lease takes one decision:

1. finish decision t: apply `Action(slot)` (the policy mean, then mixing and noise as inline),
   `Env::Step`, the terms and the next state row;
2. prepare decision t+1, unless the episode, the stream's quota or the window ends: the reset when
   due, the teacher's label (taken before parking; a parked env does not change), `Capture`;
3. release: the stream is parked, and its slot submitted once the lock is released; the policy's
   `ready(slot)` queues it again.

A reset or a new piece only prepares. An operation completes when no stream is ready, leased or
parked.

**Slots.** Training stream s is slot s; evaluation env i is slot S + i, where S is the most streams
opened so far (an evaluation uses at most `threads` envs). Worker0 calls `Bind(S + threads, ...)`
from `SetPolicy` (its error is SetPolicy's), and again from `OpenStream` when S grows. A slot keeps
its env unless the env is rebuilt for an episode (`EnvSpec::carriesEpisodeState`).

**Stop, close, failure.** `StopWindow` still ends each stream after the decision it is taking. A
parked decision's returned action is dropped; its piece already ends with its T+1 states, and the
teacher's label stays with the stream, so that the teacher acts once per decision and the next
window takes the decision again with the same records. A parked decision that began an episode
finishes instead: its reset sampled the stopped window's globals and cannot be undone. `Close`
drops every decision; worker0 drains every bound policy before destroying the envs, then completes
the operation as Cancelled. After a worker failure, parked decisions are dropped as they return.
An action of another size fails the operation.

**Scheduling.** Workers take ready streams from one FIFO queue. A worker takes up to
`CollectorScheduling::consecutiveDecisions` (8) decisions in a row on an inline policy's stream
(`--consecutive-decisions` in `superdex_lab_cli collect`), and one on a batched policy's. A worker
ends its lease and takes the next under one lock. Idle workers wait on their own condition
variables: the policy's thread wakes at most one worker per returned batch, and each worker that
takes a stream wakes up to two more while streams are ready, so that returning a batch costs the
policy's thread little.

## Cameras: capture clocks

A bot scene camera whose sensor entry has `inputs` sits behind a capture clock (robotics'
`SensorSceneState` -> `SensorDelayLine` -> `SensorCamera`, see robotics' sensors README). With
`LabConfig::cameras` (not in the file; a renderer sets it), the env makes those cameras outputs of
the bot scene's own sensor graph (its measurement graph), which steps after every physics step.
Each reset starts that graph: its nodes take the episode seed (the scene states' trigger phases),
and it resets and steps at time zero, so a camera's first sample is the scene at the reset. `TaskEnv::Camera(name)` gives the
camera; its latest sample is the scene capture to render at the current decision, and a camera
without a clock (or with cameras off) renders the scene at the decision. The graph is the lab's
only per-physics-step work for cameras: a trigger check per scene state, a due check per delay
line and a step check per camera, with a copy of the poses (about 2 KB) only
when a capture is taken or delivered.

A component can read such a camera, too, without a renderer: bind it with `BindContext::Camera`,
then read its latest sample from `Started` (after a reset) and `Sense` on, which holds the scene's
poses at the capture (robotics' `PoseList`). An estimator can so work with what a camera would have
seen, as late as it would have arrived.

## Adding kinds

A component, term or curriculum kind is a C++ class with a reflected params struct, registered by
name in a `LabKinds` (`lab_kinds.h`), as robotics registers controller types on its context. Its
`make` reads the lab file's `params` with `Params<T>()`: keys are the struct's fields, a key the
struct lacks refuses the lab file, and absent keys keep the struct's defaults.

```cpp
namespace superdex::lab::my_task {
namespace {

constexpr std::string_view kMyCommand = "my_command";

struct MyCommandParams {
  std::string object;
  double periodS = 1.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::my_task::MyCommandParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(periodS)
  MOCHI_STRUCT_END()
};

std::unique_ptr<Component> MyCommand::Make(BindContext& ctx) {
  auto const p = ctx.Params<MyCommandParams>();
  ...
}

} // namespace

void RegisterMyKinds(LabKinds& kinds) {
  kinds.Register(ComponentKind{kMyCommand, &MyCommand::Make});
}

} // namespace superdex::lab::my_task
```

Besides features, outputs and the effects on task objects, a component may drive the robot's
controllers and the contacts, all off unless it asks:

- `BindContext::Controller(name)` and `StepContext::Controller(id)`: a robot controller by its scene
  entry name (`<slot>.<name>` in a lab of several slots), whatever its type, for a kind that
  registers its own controller type and casts to it. A reset resets the controllers when it
  restores the scene, before any component's `Reset`; `SetJoints`, `Restore` and the end of a
  reset's settle reset them again. The order of a reset: the controllers' `Reset`, the contact
  pairs back to the env's build, the events' `Reset`, the DR, the commands' `Reset`, then every
  component's `Update` with `Dt()` 0.
- `BindContext::ContactBody(name)`, `StepContext::SetContactPair(a, b, params)` and
  `ClearContactPair(a, b)`: Mochi's contact override of every actor pair of two bodies (a task
  object's colliding actors, or a robot link, `link:<link>`), `SetContactPair` setting the fields
  `params` sets over the pair's others, `ClearContactPair` returning the pairs to how the env was
  built. At the start of the next reset, every pair a component changed returns to how the env was
  built (the lab's `contactPairs`, or no override), before the reset's DR. A change applies from the
  next physics step, also to bodies at rest. "How the env was built" is read at the first change of
  the pair: on a pair a reset or interval `pair_contact` DR entry draws, it is that episode's draw.
  Mochi checks the values as it checks a `pair_contact` entry's (positive penalty and presliding
  displacement, the rest not negative).
- `StepContext::Place(object, pose, PlaceOptions{.staticAtRest = true})`: a static task object
  arrives at the pose at rest, as a reset places it. By default (`Place(object, pose)`, unchanged)
  a static object sweeps to the new pose during the next physics step at the velocity that implies,
  dragging what rests on it; dynamic objects arrive at rest either way.

Feature, output, key and kind names are `constexpr std::string_view`s at the top of the file;
feature names follow `superdex_lab/names.h` (`names::FeatureOf(object, names::kTranslationFromBase)`).

Nothing registers itself: a binary registers what it links (`RegisterStandardKinds` in
`standard_kinds.h`: `RegisterCoreKinds`, the task families' `RegisterLiftKinds`, `RegisterLocomotionKinds`,
`RegisterPoseKinds`, `RegisterReachKinds` and `RegisterReorientKinds` from `superdex_lab/tasks/`, and
`RegisterLabControllers` from `superdex_lab/controllers`, the lab's controllers that bot scenes
name) and passes the registry to `TaskEnv::Create`, `Collector::Create` or `RunEval`; `TaskEnv`
registers the controllers on its env's robotics context before it loads the bot scene.

## Station value verification (`verification`)

Both `.superdex_scene` and `.superdex_lab` accept an optional root `verification` array of
`{at, status, hash, data, report, note}` entries tagging station mounts, cameras, collision hulls,
fitted dynamics, and controller settings as `placeholder`, `measured`, or `golden`:

- Untagged values default to `placeholder` (wildcards allowed; no `hash` needed). `measured`
  requires an exact `at` path, matching value `hash`, and non-empty `data`; `golden` requires
  exact `at`, matching `hash`, `data`, and `report` (otherwise downgraded automatically).
- `hash` (`xxh3_64:...`) fingerprints the finished resolved value and referenced file bytes, so
  in-place edits, child scene `overrides[]`, `sceneOverrides`, `slots.<slot>.botOverrides`,
  `labOverrides`, variants, `--actuators`, and dump/reload drop stale tags back to `placeholder`
  automatically. Open `abstract` paths always report `placeholder`. This status covers the values
  that this lab uses, not whether the lab still equals the station.
- Inspect every value and its `hash` with `superdex_lab_cli status --lab <file> [--format table|json]`
  (always shows every value, including untagged labs). Once a lab or its scene carries at least one
  `verification` tag, lab loads log once per resolved status and `superdex_eval --describe`,
  `run.json`, and `.rrd` metadata (`lab.value_status`) carry the same `valueStatus` summary; labs
  with zero tags stay silent on load. When adding tags to checked-in station scenes, refresh any
  derived real-robot URDF (`export_*_real_robot_urdf`) and `fleet_dr` provenance hashes
  (`superdex_generate_fleet_dr --check`).
