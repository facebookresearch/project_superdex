# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import re
from numbers import Real
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import superdex.physics as sdp
import superdex.robotics as sdr
from superdex.lab.gym.envs import (
    ActionSpace,
    Info,
    MochiEnv,
    MochiEnvCfg,
    ObservationSpace,
    RewardTerms,
    StructuredAction,
    StructuredObservation,
)
from superdex.lab.gym.envs.scene_manager import (
    destroy_scene_with_cleanup,
    SceneCleanupError,
)
from superdex.lab.gym.utils import mochi_helpers
from superdex.physics.paths import get_assets_root
from superdex.physics.utils.configclasses import configclass
from superdex.physics.utils.decorators import override_from
from superdex.physics.utils.scene_helpers import find_actor
from superdex.physics.utils.transformations import apply_linear_map, rotvec_to_mat

#######################################################################################


@configclass
class AllegroCubeRotateEnvCfg(MochiEnvCfg):
    """Options for the AllegroCubeRotateEnv."""

    # Default environment options
    control_frequency: int = 20
    simulation_frequency: int = 100
    steps_per_episode: int = 1000

    # Environment specific options
    has_gravity: bool = True
    """If False, gravity is disabled to simplify the environment."""
    fix_root: tuple[bool, bool, bool] = (False, False, False)
    """For each world translation axis set to True, the cube's translation dof is pinned
    at its initial value to simplify the environment."""
    two_way_collision: bool = True
    """If True, two way collision between the object and the hand links is enabled."""
    add_finger_contact: bool = False
    """If True, add an ``agent_finger_contact`` observation: for each of the 4 fingers,
    the world-frame contact force that finger exerts on the object, summed over all links
    of that finger. Fingers are ordered by joint-index group ``N // 4``, so the
    observation width is ``4 * 3``. Mutually exclusive with ``add_link_contact``, which
    reports the same contact per link instead of per finger."""
    add_link_contact: bool = True
    """If True, add an ``agent_link_contact`` observation: for each finger link, the
    world-frame contact force that link exerts on the object, flattened. Links are
    ordered deterministically by ``(link_index, link_name)`` (the same ordering as the
    per-link relative-position feature), so the observation width is
    ``3 * num_finger_links``. Mutually exclusive with ``add_finger_contact``, which
    aggregates the contact per finger instead of per link."""
    add_finger_object_relative_positions: bool = True
    """If True, add an ``agent_finger_object_relative_positions`` observation: for each
    finger link, the 3-D world-frame vector from the cube's center of mass to that
    link's center of mass (``link_com - object_com``), flattened. Links are ordered
    deterministically by ``(link_index, link_name)``; the palm base and any non-indexed
    actors (per ``_LINK_IDX_RE``) are excluded. The observation width is
    ``3 * num_finger_links``."""
    rotation_advance_threshold: float = -1.0
    """Remaining-angle threshold (radians) controlling target advancement. When ``>= 0``
    the target advances by one ``AllegroCubeRotateEnv.ROTATION_STEP`` as soon as the
    remaining geodesic angle falls to or below this value, so one episode can chain
    arbitrarily many quarter turns (``0.1`` rad ~= 5.7 deg is a reasonable setting).
    When ``< 0`` (default) the target never advances and the episode describes a single
    quarter turn. Must stay below ``ROTATION_STEP / 2``: at or above half a step the
    target can be reached while the cube is still nearer the pose it started from, so
    re-anchoring picks that pose, reinstalls the same target, and the advance retriggers
    on every step."""
    num_rotation_cases: int = 1
    """Number of distinct start poses sampled uniformly at reset, each an integer multiple
    of ``AllegroCubeRotateEnv.ROTATION_STEP`` about the rotation axis. Must be between 1
    and ``AllegroCubeRotateEnv.NUM_LATTICE_POSES``; beyond that the poses repeat, since
    one full turn only holds that many.

    Defaults to 1: a single fixed task, where the cube always starts unrotated and targets
    one quarter turn. Raising it makes the policy advance the cube from any of that many
    quarter poses. The cube's four-fold symmetry about the axis makes those poses
    physically identical, so this adds no physical diversity -- what it does add is
    decorrelating the cube's absolute orientation from the rest of the episode state. With
    a single case the absolute orientation is a perfect proxy for how far into the episode
    the policy is (and hence for the hand's configuration), which it can then key on
    instead of the remaining-rotation observation."""
    reward_rotation: float = -1.0
    """Weight on the telescoping increment of the geodesic angle (radians) to the target
    orientation. Negative because that angle shrinks as the cube nears the target, so the
    episode sum is the net reduction in orientation error -- at most ``ROTATION_STEP`` per
    completed quarter turn. This is the task reward; flipping its sign would reward
    rotating away from the target.

    Each ``reward_*`` option is the weight of the identically named reward term, so it
    lines up with the per-term breakdown the base env reports as ``info["reward_<term>"]``
    (logged as ``info_reward_<term>_mean``). By default, every term except
    ``reward_drop`` is telescoping: the term is
    ``weight * (potential_now - potential_prev)``, so its episode sum is
    ``weight * (potential_T - potential_0)``, closed finger-gaiting cycles net zero, and a
    negative weight penalizes growth of that potential. @ref grasp_reg_mode and
    @ref position_mode can instead charge the grasp and position costs on every step."""
    reward_grasp_reg: float = -0.1
    """Weight on grasp deviation, whose cost is
    ``sum((q_joints - grasp_pose) ** 2)``. Keeps the hand near the nominal grasp; opposes
    the finger gaiting that rotation requires, so there is a real optimum rather than a
    free win."""
    reward_position: float = -1.0
    """Weight on position drift. By default the term is the telescoping increment of the
    cube's full 3-D displacement from its reset position, in metres; @ref position_mode,
    @ref position_axes and @ref position_squared change that cost.

    Note the unit mismatch against @ref reward_rotation, whose potential is an angle in
    radians: at ``-1.0`` the two are roughly 30x apart in scale, so drift is nearly free.
    On this scene the finger-link cloud spans ~14 cm laterally and the cube sits 3.8-10.3
    cm from the links, so a 5-7 cm drift already takes the cube out of reach while costing
    only ~1.5% of a multi-turn episode's return. A weight near ``-30`` makes a 5 cm drift
    cost one quarter turn, comparable to the rotation the drift buys, and is what the
    training recipe uses.

    That matters because drift is a failure mode in its own right, distinct from dropping.
    The policy learns to push the cube to the edge of the palm -- which does help it rotate,
    by giving leverage against the palm -- until the cube is out of finger reach, after
    which it can no longer be turned. Termination does not catch this: ``is_healthy`` only
    tests height, and @ref HEALTHY_HEIGHT sits ~26 cm below the cube's resting height while
    a stable grasp moves it ~0.1 cm, so a cube parked at the palm edge stays "healthy" and
    the episode coasts to truncation earning nothing.

    Prefer a strong weight here over @ref reward_drop: a dense per-step term that keeps
    the cube centred shapes the behaviour that avoids drops, whereas a sparse terminal
    penalty only re-prices the outcome.

    For *dropping* specifically this term is only a lagging indicator -- the displacement
    accrues during the fall itself, over the last handful of steps -- so it re-prices an
    already terminal event rather than warning of one. It is the drift mode, where the cube
    never falls, that this term is the direct and leading signal for."""
    reward_axis_deviation: float = -0.0
    """Weight on the telescoping increment of ``||R * axis - axis||``, keeping the cube's
    own rotation axis aligned with the world rotation axis. Disabled (``-0.0``) by default:
    the term is still computed and reported in the info dict but contributes nothing.

    Left off deliberately: axis deviation correlates only weakly with dropping (r ~ 0.2),
    so tilt is a symptom of a poor grasp rather than a cause of one."""
    reward_drop: float = 0.0
    """Reward added once, on the terminal step, when the episode ends because the cube was
    dropped (``is_healthy`` false). Must be ``<= 0`` (as must every ``reward_*`` weight).
    Defaults to 0.0, so dropping costs
    nothing explicitly.

    Dropping is already implicitly penalized -- termination forfeits the rest of the
    episode, and the base env bootstraps ``V = 0`` there -- but that is not always enough:
    over a long episode, rotating aggressively and losing the cube part of the time can
    still out-score rotating conservatively. A terminal penalty prices the failure
    explicitly; at ``-3.0`` a drop erases a little under two quarter turns of progress.

    It is nonetheless off by default. A terminal penalty says an outcome was bad without
    supplying any per-step gradient toward avoiding it, so the policy oscillates rather
    than converging. Penalizing the *cause* works better: @ref reward_position keeps the
    cube off the palm edge, which is where drops originate. Prefer that; if this term is
    used, treat it as something to add on top of a working position weight, not as a
    substitute for one.

    That reasoning did not survive contact with a run. Tested on its own at ``-3.0``, this
    term reached 0.3% dropped episodes by iteration 40-60 and then regressed to 33.5% with
    net rotation near zero -- worse than leaving it at 0.0. A terminal penalty says an
    outcome was bad without supplying any per-step gradient toward avoiding it, so the
    policy oscillates rather than converging. Penalizing the *cause* instead worked:
    @ref reward_position at ``-30`` keeps the cube off the palm edge and drove drops to
    0.1-1.0% with no drop penalty at all. Prefer that; if this term is used, treat it as
    something to add on top of a working position weight, not as a substitute for one.

    This is the one deliberate exception to the telescoping form described above. It is
    sound here because it is paid only on entering a terminal absorbing state, so unlike a
    per-step term it creates no cycle the policy can farm."""
    clamp_joint_targets: bool = True
    """If True (default), the commanded joint target is clamped to the articulation's
    DOF limits. In incremental mode this prevents the running target from drifting past
    the limits; absolute-mode actions are already bounded by those limits."""
    control_mode: Literal["incremental", "absolute"] = "incremental"
    """``"incremental"`` (default) adds each action to the running joint target;
    ``"absolute"`` uses each action directly as the joint target [rad], within the
    action space bounded by the joint DOF limits."""
    joint_target_stiffness: float = 3.0
    """Stiffness [N·m/rad] of the articulated pose controller tracking each joint
    target. Part of the scene identity."""
    grasp_reg_mode: Literal["potential", "per_step"] = "potential"
    """``"potential"`` (default) charges the telescoping increment of the grasp cost;
    ``"per_step"`` charges ``reward_grasp_reg * cost`` every step. Per-step costs make
    ending an episode early pay off, so pair them with a negative @ref reward_drop.
    These control and reward options are general env options, but only the MPC env
    ``superdex_mpc/AllegroCubeRotateLongEpisode-v0`` uses non-default values; no RL
    recipe is tuned or tested with them."""
    position_mode: Literal["potential", "per_step"] = "potential"
    """Like @ref grasp_reg_mode, for the position cost."""
    position_axes: Literal["xyz", "xz"] = "xyz"
    """Axes of the cube displacement measured by the position cost: ``"xyz"`` or
    ``"xz"``."""
    position_squared: bool = False
    """If True, the position cost is the squared displacement [m^2] instead of [m]."""


def _validate_control_and_reward_options(cfg: AllegroCubeRotateEnvCfg) -> None:
    """Raises if a control or reward-mode option of ``cfg`` is invalid."""
    for option, mode in (
        ("grasp_reg_mode", cfg.grasp_reg_mode),
        ("position_mode", cfg.position_mode),
    ):
        if mode not in {"potential", "per_step"}:
            raise ValueError(
                f"{option} must be 'potential' or 'per_step', got {mode!r}."
            )
    if cfg.position_axes not in {"xyz", "xz"}:
        raise ValueError(
            f"position_axes must be 'xyz' or 'xz', got {cfg.position_axes!r}."
        )
    if not isinstance(cfg.position_squared, bool):
        raise ValueError("position_squared must be a bool.")
    if cfg.control_mode not in {"incremental", "absolute"}:
        raise ValueError(
            f"control_mode must be 'incremental' or 'absolute', got {cfg.control_mode!r}."
        )
    stiffness = cfg.joint_target_stiffness
    if not isinstance(stiffness, Real) or isinstance(stiffness, bool):
        raise ValueError(
            f"joint_target_stiffness must be a number, got {type(stiffness).__name__}."
        )
    if not math.isfinite(stiffness) or stiffness < 0.0:
        raise ValueError("joint_target_stiffness must be finite and non-negative.")


#######################################################################################


class AllegroCubeRotateEnv(MochiEnv):
    """
    ## Description

    Allegro cube-rotation environment.

    This environment sets up an Allegro hand that rotates a rigid cube one quarter turn
    about the world +Y axis, as fixed by the ``ROTATION_AXIS`` class constant. The axis
    is deliberately not exposed through the config: the task is defined about +Y only.

    By default, four of the five reward terms are telescoping (potential-based) -- each
    is the per-step increment of a potential, so its episode sum equals that potential's
    net change, closed finger-gaiting cycles net zero, and the terms are
    timestep-invariant. The fifth, ``drop``, is a one-off amount paid on the terminal
    step (see ``AllegroCubeRotateEnvCfg.reward_drop``). `grasp_reg_mode` and
    `position_mode` can instead charge the grasp and position costs on every step. The
    rotation term uses the geodesic angle
    to the target,
    ``d = ||to_rotation_vector(R * q_target^-1)||`` in ``[0, pi]``, and pays
    ``-(d_t - d_{t-1})``, so the episode return is the net reduction in orientation
    error and is robust to path/reward hacking. Grasp-pose regularization, position
    drift and rotation-axis conformity follow the same telescoping form; the last keeps
    the cube's own +Y axis aligned with world +Y so the cube spins about the intended
    axis rather than tumbling.

    Because that geodesic angle is bounded by ``pi`` and periodic, one target only ever
    describes a single quarter turn -- ``ROTATION_STEP``, fixed at ``pi / 2``. Multi-turn
    behaviour is recovered two ways. Each reset draws one of ``cfg.num_rotation_cases``
    start cases, placing the cube at ``axis * i * ROTATION_STEP`` and targeting
    ``axis * (i + 1) * ROTATION_STEP``, so the policy must advance the cube one quarter
    turn from any of the sampled quarter poses rather than only from the canonical one.
    ``num_rotation_cases`` is therefore the single-task / multi-task switch, and defaults
    to ``1``: the cube always starts unrotated and the env solves one fixed quarter turn.
    Note the cube's four-fold symmetry about +Y makes those start poses physically
    identical --
    they differ only in the cube's absolute orientation and in the target -- so this adds
    no physical diversity; its purpose is to force the policy to act on the remaining
    angle rather than on the absolute orientation. Then, if
    ``rotation_advance_threshold >= 0``, reaching the target within that threshold
    re-anchors to the nearest quarter pose and aims at the next one, chaining quarter
    turns within a single episode. That re-anchoring scans the full turn
    (``NUM_LATTICE_POSES``) and so keeps working for any ``num_rotation_cases``. Both
    potentials are re-seeded from the cube's current orientation at the switch, so
    advancing itself pays nothing and the episode return stays equal to the net rotation
    achieved.

    The full error rotation vector ``e = to_rotation_vector(R * q_target^-1)`` is exposed
    via the ``agent_rotation_remaining`` observation, which is what keeps the MDP Markov
    as the target moves. The vector rather than its norm ``d = ||e||`` is reported
    because the norm is sign-blind: undershooting and overshooting the target by the same
    angle give the same ``d`` but need opposite actions. ``e`` also resolves *which way*
    the cube is tilted off the rotation axis, which ``d`` discards. ``d`` remains
    recoverable as ``||e||`` and is still what the reward is computed from.

    The Allegro hand is loaded from its ``allegro_v5_rigid_tips_right.superdex_bot`` asset via
    ``superdex.robotics``.

    An episode terminates when the cube falls below ``HEALTHY_HEIGHT``.

    ## Action Space

    With the default `control_mode="incremental"`, the action `control` is an incremental
    joint-target command for the hand's 16 joints. Each element is bounded to
    `±(5°/s) / simulation_frequency` (`±8.7e-4` rad at 100 Hz), accumulated onto the
    running target pose and, when `clamp_joint_targets=True`, clipped to the joint limits.
    With `control_mode="absolute"`, each element is instead the joint target itself and is
    bounded by that joint's physical limits.

    ## Observation Space

    Flattened in alphabetical key order (211 elements with the default configuration and
    the `allegro_v5_rigid_tips_right` asset: 22 DOFs, 20 finger links):

    | Key | Shape | Meaning |
    | --- | --- | --- |
    | `agent_delta_pose` | 16 | Accumulated joint-target displacement from the initial grasp |
    | `agent_finger_object_relative_positions` | 60 | `link_com - object_com` per finger link (3 x 20). Omitted when `add_finger_object_relative_positions=False` |
    | `agent_link_contact` | 60 | World-frame force each finger link exerts on the cube (3 x 20). Present only when `add_link_contact=True` |
    | `agent_pose` | 22 | 6 root DOFs plus 16 joints |
    | `agent_rotation_remaining` | 3 | Error rotation vector to the target orientation |
    | `agent_torque` | 16 | Controller force on the controlled joints |
    | `agent_velocity` | 22 | One per DOF |
    | `object_pose` | 6 | Cube translation and rotation |
    | `object_velocity` | 6 | Cube linear and angular velocity |

    Swapping `add_link_contact` for `add_finger_contact` replaces the 60-element per-link
    block with a 12-element per-finger block (`agent_finger_contact`).

    ## Rewards

    By default four terms are telescoping (potential-based) increments; `drop` is a one-off
    amount paid on the terminal step. With `grasp_reg_mode` or `position_mode` set to
    `"per_step"`, that term is instead `weight * cost` on every step. Every weight comes
    from the identically named `reward_*` config field and must be `<= 0`.

    | Term | Weight | Meaning |
    | --- | --- | --- |
    | `rotation` | `-1.0` | Increment of the geodesic angle to the target orientation |
    | `position` | `-1.0` | Increment (or per-step value) of the cube's displacement from its reset position (see `position_*`) |
    | `grasp_reg` | `-0.1` | Increment (or per-step value) of the squared joint distance from the initial grasp (see `grasp_reg_mode`) |
    | `axis_deviation` | `-0.0` | Increment of the cube's rotation-axis tilt (disabled by default) |
    | `drop` | `0.0` | Paid once on terminating because the cube was dropped |

    ## Starting State

    Each reset draws one of `num_rotation_cases` start poses (a multiple of
    `ROTATION_STEP` about the rotation axis) and restores the scene to it. This env
    inherits `reset_noise_scale=0.0`, so the only reset randomness is that start-pose draw.

    ## Episode End

    The episode terminates (`terminated_reason = "Unhealthy"`) when the cube's world height
    falls below `HEALTHY_HEIGHT` (`0.075` m), i.e. it is dropped. It truncates at
    `steps_per_episode`.

    ## Arguments

    In addition to the shared `MochiEnvCfg` fields (see the Authoring guide's base
    configuration section), `AllegroCubeRotateEnvCfg` accepts:

    | Field | Default | Meaning |
    | --- | --- | --- |
    | `control_frequency` | `20` | Control frequency [Hz] |
    | `simulation_frequency` | `100` | Simulation frequency [Hz]; 5 substeps per control step |
    | `steps_per_episode` | `1000` | Truncation limit |
    | `has_gravity` | `True` | Enable gravity |
    | `fix_root` | `(False, False, False)` | Pin the cube's translation DOF per world axis |
    | `two_way_collision` | `True` | Let the cube push back on the hand links |
    | `add_finger_contact` | `False` | Add the per-finger contact observation |
    | `add_link_contact` | `True` | Add the per-link contact observation |
    | `add_finger_object_relative_positions` | `True` | Add the per-link relative-position observation |
    | `rotation_advance_threshold` | `-1.0` | `< 0` keeps one fixed quarter turn; `>= 0` chains quarter turns |
    | `num_rotation_cases` | `1` | Number of quarter-turn start poses a reset draws from |
    | `reward_rotation` | `-1.0` | Weight of the rotation term |
    | `reward_grasp_reg` | `-0.1` | Weight of the grasp-regularization term |
    | `reward_position` | `-1.0` | Weight of the position-drift term |
    | `reward_axis_deviation` | `-0.0` | Weight of the axis-deviation term |
    | `reward_drop` | `0.0` | One-off reward paid on dropping the cube |
    | `clamp_joint_targets` | `True` | Clamp the joint target to the DOF limits |
    | `control_mode` | `"incremental"` | `"incremental"` or `"absolute"` joint-target actions |
    | `joint_target_stiffness` | `3.0` | Pose-controller stiffness [N·m/rad] |
    | `grasp_reg_mode` | `"potential"` | `"potential"` or `"per_step"` grasp cost; pair `"per_step"` with a negative `reward_drop` |
    | `position_mode` | `"potential"` | `"potential"` or `"per_step"` position cost; pair `"per_step"` with a negative `reward_drop` |
    | `position_axes` | `"xyz"` | Position cost over `"xyz"` or `"xz"` |
    | `position_squared` | `False` | Use the squared displacement |

    ## Scene Identity

    `uid_fields = (has_gravity, tuple(fix_root), two_way_collision, joint_target_stiffness)`.
    """

    ####################################################################################
    # Constants
    ####################################################################################

    AGENT_HEIGHT = 0.3
    """Height of the agent."""
    HEALTHY_HEIGHT = 0.075
    """Height at which the object is considered healthy."""
    OBJECT_SCALE = 0.045
    """Uniform scale applied to the cube shape."""
    OBJECT_POSITION = (-0.028, 0.314, -0.028)
    """Initial position of the cube."""
    ROTATION_AXIS = (0.0, 1.0, 0.0)
    """Unit world axis the cube is rotated about. Fixed to +Y: the task is defined about
    that axis only, so it is not exposed through the config."""
    ROTATION_STEP = np.pi / 2
    """Angle (radians) the cube must rotate to reach the target: one quarter turn.
    Independent of ``cfg.num_rotation_cases`` -- the size of the goal, not how many start
    poses exist."""
    NUM_LATTICE_POSES = 4
    """Number of distinct quarter poses in one full turn (``2 * pi / ROTATION_STEP``).
    Used when re-anchoring the target in multi-turn mode, so that path is unaffected by
    ``cfg.num_rotation_cases``, and as the upper bound on that option."""
    _SNAPSHOT_ATTRS = (
        "_previous_target_pose",
        "_rotation_case",
        "_target_rotation",
        "_target_quaternion",
        "_initial_object_rotation",
        "_initial_object_translation",
        "_prev_grasp_distance",
        "_position_distance",
        "_prev_position_distance",
        "_axis_deviation",
        "_prev_axis_deviation",
        "_rotation_error",
        "_rotation_distance",
        "_prev_rotation_distance",
    )

    _LINK_IDX_RE = re.compile(r"allegro_link_(\d+)")
    """Regex matching the joint-index component of a bot link actor name, e.g.
    ``allegro_link_5`` or ``allegro_link_5_tip``. The palm base name
    ``allegro_palm_link`` has no such index and is intentionally excluded. Links are
    grouped into the 4 fingers via ``N // 4``."""

    ####################################################################################
    # Member variables
    ####################################################################################

    # Private members.
    _rewards_weights: dict[str, float]
    _grasp_pose: npt.NDArray[float]
    _target_rotation: npt.NDArray[float] | None
    _initial_object_rotation: sdp.Quaternion
    _previous_target_pose: npt.NDArray[float]
    _rotation_axis: npt.NDArray[float]
    _target_quaternion: sdp.Quaternion | None
    _rotation_case: int
    _prev_grasp_distance: float
    _position_distance: float
    _prev_position_distance: float
    _axis_deviation: float
    _prev_axis_deviation: float
    _rotation_error: npt.NDArray[float]
    _rotation_distance: float
    _prev_rotation_distance: float
    _advance_threshold: float
    _num_rotation_cases: int
    _control_mode: Literal["incremental", "absolute"]
    _clamp_joint_targets: bool
    _dof_limits: npt.NDArray[float]
    _add_finger_contact: bool
    _add_link_contact: bool
    _add_link_object_relative_positions: bool
    _finger_links: list[list[Any]]
    _finger_link_actors: list[Any]
    _grasp_reg_mode: Literal["potential", "per_step"]
    _position_mode: Literal["potential", "per_step"]
    _position_axes: Literal["xyz", "xz"]
    _position_squared: bool

    ####################################################################################
    # Constructor
    ####################################################################################

    def __init__(
        self,
        cfg: AllegroCubeRotateEnvCfg | dict[str, Any],
    ):
        """Constructor for the environment."""
        if not isinstance(cfg, AllegroCubeRotateEnvCfg):
            cfg = AllegroCubeRotateEnvCfg(**cfg)

        # Initialize the base environment. Done before validating cfg so that a
        # rejected config still leaves a fully constructed object: `__del__` calls
        # `close()`, which dereferences fields owned by the base constructor.
        super().__init__(cfg)

        if cfg.add_finger_contact and cfg.add_link_contact:
            raise ValueError(
                "add_finger_contact and add_link_contact are "
                "mutually exclusive; enable at most one."
            )
        _validate_control_and_reward_options(cfg)

        # Initialize the environment.
        self._previous_target_pose = None
        self._initial_object_rotation = None
        self._rotation_axis = np.array(self.ROTATION_AXIS, dtype=np.float32)
        if cfg.rotation_advance_threshold >= 0.5 * self.ROTATION_STEP:
            raise ValueError(
                "rotation_advance_threshold must stay below ROTATION_STEP / 2 "
                f"({0.5 * self.ROTATION_STEP:.4f}); at or above it the target can be "
                "reached while the cube is still nearer the pose it started from, so "
                "re-anchoring reinstalls the same target and the advance retriggers "
                "every step."
            )
        self._advance_threshold = cfg.rotation_advance_threshold
        if not 1 <= cfg.num_rotation_cases <= self.NUM_LATTICE_POSES:
            raise ValueError(
                "num_rotation_cases must be between 1 and NUM_LATTICE_POSES "
                f"({self.NUM_LATTICE_POSES}); one full turn holds only that many quarter "
                f"poses, so {cfg.num_rotation_cases} would repeat them."
            )
        self._num_rotation_cases = cfg.num_rotation_cases
        # The cube's start orientation and the target orientation are drawn together per
        # episode in _reset_scene, so both are undefined until the first reset.
        self._rotation_case = 0
        self._target_rotation = None
        self._target_quaternion = None
        # Reward weights, one per term, all set from the config so an experiment only ever
        # edits the train recipe. Keys match the ``reward_*`` config options and the
        # per-term breakdown reported as ``info["reward_<term>"]``; see
        # AllegroCubeRotateEnvCfg for what each term measures and why its default is what
        # it is.
        self._grasp_reg_mode = cfg.grasp_reg_mode
        self._position_mode = cfg.position_mode
        self._position_axes = cfg.position_axes
        self._position_squared = cfg.position_squared
        self._rewards_weights = {
            "grasp_reg": cfg.reward_grasp_reg,
            "rotation": cfg.reward_rotation,
            "position": cfg.reward_position,
            "axis_deviation": cfg.reward_axis_deviation,
            "drop": cfg.reward_drop,
        }
        # Every term measures something the task wants to *reduce* -- remaining angle,
        # drift, grasp deviation, axis tilt, dropping -- so a positive weight rewards the
        # failure the term was written to penalize. That is silent: training simply
        # converges on the wrong behaviour.
        positive = {
            name: weight
            for name, weight in self._rewards_weights.items()
            if weight > 0.0
        }
        if positive:
            raise ValueError(
                f"reward weights must be <= 0, got {positive}; each term measures an "
                "error the task should reduce, so a positive weight rewards that error."
            )

        # Initialize the Mochi scene.
        self._init_scene(cfg)

        # Stash the contact flags (the base MochiEnv does not retain cfg).
        self._add_finger_contact: bool = cfg.add_finger_contact
        self._add_link_contact: bool = cfg.add_link_contact

        # Stash the per-finger-link relative-position flag.
        self._add_link_object_relative_positions: bool = (
            cfg.add_finger_object_relative_positions
        )

        # Stash the control options and cache the DOF limits used to clamp.
        # get_articulated_dof_limits returns a (num_dofs, 2) [lower, upper] array; the 6
        # root DOFs are unbounded (+-inf) so clamping the full vector leaves them
        # untouched, while the 16 finger DOFs have finite prefab limits.
        self._control_mode = cfg.control_mode
        self._clamp_joint_targets: bool = cfg.clamp_joint_targets
        self._dof_limits = mochi_helpers.get_articulated_dof_limits(self._agent).astype(
            np.float32
        )

        # Get the number of degrees of freedom.
        # These consist of the 6 dofs of the root (3 translation and 3 rotation)
        # plus the joint angles.
        num_dofs = self._agent.get_num_dofs()

        # The number of controlled degrees of freedom is the number of joints.
        num_controlled_dofs = num_dofs - 6

        # Setup action space. Preserve the RL incremental action exactly by default;
        # MPC can instead command absolute targets over the physical joint limits.
        if self._control_mode == "incremental":
            delta_time = 1.0 / cfg.simulation_frequency
            max_joints_angular_velocity = 5 * np.pi / 180  # 5 deg/s
            control_limit = (
                np.ones(num_controlled_dofs, dtype=np.float32)
                * max_joints_angular_velocity
                * delta_time
            )
            control_low, control_high = -control_limit, control_limit
        else:
            control_low = self._dof_limits[6:, 0]
            control_high = self._dof_limits[6:, 1]
        self._setup_action_space(
            control=ActionSpace(
                control_low,
                control_high,
                (num_controlled_dofs,),
                dtype=np.float32,
            )
        )

        # Setup observation space. For observation we have the pose and velocity of
        # the agent. We also expose how far the controlled joints have been driven
        # from the initial grasp pose (delta pose) as well as the position of the
        # object interacted with.
        observation_space = {
            "agent_pose": ObservationSpace(
                -np.inf, np.inf, (num_dofs,), dtype=np.float32
            ),
            "agent_velocity": ObservationSpace(
                -np.inf, np.inf, (num_dofs,), dtype=np.float32
            ),
            "agent_torque": ObservationSpace(
                -np.inf, np.inf, (num_controlled_dofs,), dtype=np.float32
            ),
            "agent_delta_pose": ObservationSpace(
                -np.inf, np.inf, (num_controlled_dofs,), dtype=np.float32
            ),
            "object_pose": ObservationSpace(-np.inf, np.inf, (6,), dtype=np.float32),
            "object_velocity": ObservationSpace(
                -np.inf, np.inf, (6,), dtype=np.float32
            ),
            "agent_rotation_remaining": ObservationSpace(
                -np.inf, np.inf, (3,), dtype=np.float32
            ),
        }

        # Optionally expose the per-finger contact force on the object (4 fingers x 3-D).
        if self._add_finger_contact:
            observation_space["agent_finger_contact"] = ObservationSpace(
                -np.inf, np.inf, (4 * 3,), dtype=np.float32
            )

        # Optionally expose the per-link contact force on the object (num_finger_links x
        # 3-D).
        if self._add_link_contact:
            num_finger_links = len(self._finger_link_actors)
            observation_space["agent_link_contact"] = ObservationSpace(
                -np.inf,
                np.inf,
                (3 * num_finger_links,),
                dtype=np.float32,
            )

        # Optionally expose each finger link's center-of-mass position relative to the
        # cube's center of mass (num_finger_links x 3-D).
        if self._add_link_object_relative_positions:
            num_finger_links = len(self._finger_link_actors)
            observation_space["agent_finger_object_relative_positions"] = (
                ObservationSpace(
                    -np.inf, np.inf, (3 * num_finger_links,), dtype=np.float32
                )
            )

        self._setup_observation_space(**observation_space)

        # Setup preferred renderer settings.
        if self._renderer:
            self._renderer.set_camera_view(
                look_from=[2, 2, -2], look_at=[0, 1, 0], up_dir=[0, 1, 0]
            )
            self._renderer.set_enable_follow_camera(True)
            self._renderer.set_follow_camera_smoothness(0.8)
            self._renderer.frame_scene()
            self._renderer.add_grid("Floor")

    ####################################################################################
    # Functions handling Mochi scene loading and resetting.
    ####################################################################################

    def _agent_load_transform(self) -> tuple[sdp.Real3, sdp.Real3]:
        """Return the ``(translation, rotation_vector)`` at which the hand agent is
        loaded.

        The bot asset's palm (base link) sits offset from the origin, and the asset is
        already oriented like a prefab hand rotated by a +Z quarter-turn (so no extra
        rotation is applied). Shift the whole hand so its palm sits at the intended grasp
        location; the translation offset is measured from the palm AABB center.
        """
        return (
            sdp.Real3(0, self.AGENT_HEIGHT - 0.0069, -0.0967),
            sdp.Real3([0, 0, 0]),
        )

    def _load_agent(
        self,
        scene: sdp.Scene,
        cfg: AllegroCubeRotateEnvCfg,
        translation: sdp.Real3,
        rotation: sdp.Real3,
    ) -> tuple[sdp.Actor, sdr.Bot]:
        """Load the rigid Allegro hand from its ``.superdex_bot`` asset and return its
        articulated actor together with the owning bot.

        The bot owns the actor and must be destroyed before the scene, so it is handed
        back to ``_init_scene``, which registers the teardown as a scene cleanup
        callback rather than keeping it on the environment.
        """
        rotation_quat = sdp.Quaternion.from_rotation_vector(rotation)

        bot_path = mochi_helpers.resolve_bot_asset(
            "bots/hands/allegro_v5/right/allegro_v5_rigid_tips_right.superdex_bot"
        )
        # `load_bot_prefab_from_file` returns a freshly constructed prefab on every call
        # (it is a by-value C++ return, and nothing caches the object), so the overrides
        # below are local to this bot and cannot bleed into other bots from this asset.
        bot_prefab = sdr.load_bot_prefab_from_file(str(bot_path))
        bot_prefab.world_from_root = sdp.TransformRT(rotation_quat, translation)

        # The .superdex_bot leaves joint limit stiffness at the default (100), equal to
        # the pose-controller stiffness, so an out-of-limit target (e.g. thumb base pi
        # vs its 1.65 limit) drags the joint past its limit at reset -- a visible jump.
        # The prefab holds firm via stiff limits (limitStiffness 10000); match that.
        #
        # The .superdex_bot also bakes in joint friction (coulomb 5-12 N*m, viscous
        # 3-10 N*m*s/rad). The coulomb (dry) friction dwarfs the tiny per-step controller
        # torque, so the fingers stay frozen (no response to small action increments).
        # Zero it so the fingers respond to small control targets.
        for joint in bot_prefab.joints:
            if joint.type == sdp.ArticulatedJointType.REVOLUTE:
                joint.limit_stiffness = 1e4
                joint.friction.coulomb = 0.0
                joint.friction.viscous = 0.0

        bot = mochi_helpers.create_bot(scene, bot_prefab)
        try:
            agent = bot.get_articulated_actor()

            # The superdex_bot does not tag its links with a contact layer, so assign
            # the "Links" layer expected by the contact-filter setup in _init_scene.
            for link_handle in agent.get_nested_link_actors():
                scene.get_actor(link_handle).set_contact_layer("Links")
        except Exception:
            # The process-global RoboticsContext owns the bot, so it outlives this scope and
            # would keep referencing the scene's actors after the caller destroys it.
            # Destroying it must therefore succeed before the caller may destroy the
            # scene; if it does not, report SceneCleanupError so the caller leaks the
            # scene instead of freeing it under a still-live owner.
            try:
                mochi_helpers.destroy_bot(scene, bot)
            except Exception as cleanup_error:
                raise SceneCleanupError(
                    "Failed to destroy the Allegro bot while unwinding a partially "
                    "loaded agent; the scene must be left alive because the "
                    "process-global RoboticsContext still references its actors."
                ) from cleanup_error
            raise

        return agent, bot

    def _init_scene(self, cfg: AllegroCubeRotateEnvCfg) -> None:
        # Create the scene parameterized with the configuration parameters.
        # If other environments in the same process already initialized the scene with
        # equivalent parameters, and scene sharing is enabled, then the same scene will
        # be reused.
        def scene_builder():
            agent_translation, agent_rotation = self._agent_load_transform()
            assets_root = get_assets_root()
            object_file_path = (
                assets_root
                / "prefabs/simple_shapes/cube/collision/cube_fine_mesh.mochi.h5"
            )
            if not object_file_path.is_file():
                # The standalone Mochi asset tree still uses the legacy path.
                object_file_path = assets_root / "cube/cube_fine_mesh.mochi.h5"
            object_translation = sdp.Real3(*self.OBJECT_POSITION)
            object_scale = sdp.Real3(
                self.OBJECT_SCALE, self.OBJECT_SCALE, self.OBJECT_SCALE
            )

            # Create the scene.
            scene = sdp.create_scene("allegro_cube_rotate")

            # Load the agent and add it to the scene.
            try:
                agent, bot = self._load_agent(
                    scene, cfg, agent_translation, agent_rotation
                )
            except SceneCleanupError:
                # The bot survived a failed cleanup and its owner still references this
                # scene's actors: leak the scene rather than free it under a live owner.
                raise
            except Exception:
                sdp.destroy_scene(scene)
                raise

            try:
                agent.add_boundary_condition_dofs_world(
                    np.arange(6, dtype=np.int32), np.zeros(6, dtype=np.float32)
                )

                # Setup PD controller.
                tracking = sdp.PoseTrackingParams()
                tracking.stiffness = float(cfg.joint_target_stiffness)
                controller_params = sdp.PoseControllerParams()
                controller_params.joint_tracking = [tracking]
                agent.add_articulated_pose_controller(controller_params)

                # Create the cube object.
                params = sdp.RigidActorParams()
                params.layer = "Object"
                params.name = "Object"
                params.shape = sdp.load_shape_from_file(
                    str(object_file_path), object_scale
                )
                params.world_from_local = sdp.TransformRT(object_translation)
                params.boundary_element_type = sdp.ActorBoundaryElementType.P1Q1
                object_actor = scene.create_rigid_actor(params)

                # Setup layer-vs-layer contact filtering.
                scene.enable_layer_contact_symmetric("Links", "Links", True)
                scene.enable_layer_contact_asymmetric("Links", "Object", True)
                scene.enable_layer_contact_asymmetric(
                    "Object",
                    "Links",
                    True if cfg.two_way_collision else False,
                )

                # Simplify environment by optionally disabling gravity.
                if not cfg.has_gravity:
                    scene.set_gravity(sdp.Real3(0.0, 0.0, 0.0))

                # Simplify by optionally pinning the cube's world translation.
                if any(cfg.fix_root):
                    translation = (
                        object_actor.get_center_of_mass_transform().translation
                    )
                    dofs = [i for i in range(3) if cfg.fix_root[i]]
                    vals = [translation[i] for i in dofs]
                    object_actor.add_boundary_condition_dofs_world(
                        np.array(dofs, dtype=np.int32),
                        np.array(vals, dtype=np.float32),
                    )

                # The bot owns the actor and must be destroyed before the scene.
                cleanup_callbacks = [lambda: mochi_helpers.destroy_bot(scene, bot)]
                return scene, agent, cleanup_callbacks
            except Exception:
                # Same ordering contract as the scene teardown path: the bot must be
                # destroyed before the scene, and a failed bot destruction must leave
                # the scene alive (destroy_scene_with_cleanup raises SceneCleanupError).
                destroy_scene_with_cleanup(
                    scene, None, [lambda: mochi_helpers.destroy_bot(scene, bot)]
                )
                raise

        uid_fields = (
            cfg.has_gravity,
            tuple(cfg.fix_root),
            cfg.two_way_collision,
            cfg.joint_target_stiffness,
        )
        self._load_scene(f"scene_{hash(uid_fields)}", scene_builder)

        # Define the initial pose and velocity of the agent. This is both the initial
        # pose of the agent and the grasp reference used in the reward.
        # ``_grasp_pose`` is the controlled-joint slice of the initial pose (DOF
        # order), so the inherited grasp-regularization reward compares like-ordered
        # vectors.
        self._initial_pose = self._build_grasp_pose()
        self._grasp_pose = self._initial_pose[6:].copy()
        self._initial_velocity = mochi_helpers.get_articulated_joint_velocities(
            self._agent
        )

        # Enable controller force queries
        self._agent.register_query(sdp.QueryType.ARTICULATED_CONTROLLER_FORCE)

        # Get the object actor.
        self._object_actor = find_actor(self._scene, "Object")

        self._setup_contact_features(cfg)

    def _setup_contact_features(self, cfg: AllegroCubeRotateEnvCfg) -> None:
        """Discover the finger link actors backing the optional contact and
        relative-position observations, and register the ``TOTAL_CONTACT_FORCE`` query
        that backs the object-filtered per-pair force.
        """
        # Optionally register per-finger contact queries.
        if cfg.add_finger_contact:
            self._finger_links: list[list[Any]] = self._discover_finger_links()

        # Optionally collect the finger link actors for the per-link features
        # (relative position and/or per-link contact).
        if cfg.add_finger_object_relative_positions or cfg.add_link_contact:
            self._finger_link_actors: list[Any] = self._discover_finger_link_actors()
            if cfg.add_link_contact:
                for link_actor in self._finger_link_actors:
                    link_actor.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)

    def _build_grasp_pose(self) -> npt.NDArray[np.float32]:
        """Build the initial/grasp pose, mapping each Allegro finger joint to its DOF
        index by joint name.

        The ``.superdex_bot`` enumerates joints finger-major (``allegro_joint_0..15``),
        so DOF indices are resolved from the actor's own joint names rather than assumed
        positionally. This keeps both the initial pose and the inherited
        grasp-regularization reward correct.

        Joint id ``N = finger * 4 + level`` (finger: index 0, middle 1, ring 2,
        thumb 3; level: 0 twist, 1 base, 2 middle, 3 tip).
        """
        # Desired angle [rad] per Allegro joint id (N = finger * 4 + level).
        pose_by_joint = {
            0: 0.0,  # index twist
            1: 0.205,  # index base
            2: 0.544,  # index middle
            3: 0.515,  # index tip
            4: 0.0,  # middle twist
            5: -0.012,  # middle base
            6: 0.359,  # middle middle
            7: 0.515,  # middle tip
            8: 0.0,  # ring twist
            9: 0.205,  # ring base
            10: 0.5,  # ring middle
            11: 0.448,  # ring tip
            12: 0.136,  # thumb twist
            13: 0.37,  # thumb base
            14: 0.365,  # thumb middle
            15: 0.547,  # thumb tip
        }
        pose_by_joint = {joint: np.pi * value for joint, value in pose_by_joint.items()}

        dofs_per_joint_type = {
            sdp.ArticulatedJointType.FREE: 6,
            sdp.ArticulatedJointType.PRISMATIC: 1,
            sdp.ArticulatedJointType.REVOLUTE: 1,
            sdp.ArticulatedJointType.SPHERICAL: 3,
        }

        info = self._agent.get_articulated_shape_info()
        pose = np.zeros(self._agent.get_num_dofs(), dtype=np.float32)
        prefix = "allegro_joint_"
        num_set = 0
        dof = 0
        for name, joint_type in zip(info.joint_names, info.joint_types):
            suffix = name[len(prefix) :]
            if name.startswith(prefix) and suffix.isdigit():
                pose[dof] = pose_by_joint[int(suffix)]
                num_set += 1
            dof += dofs_per_joint_type.get(joint_type, 0)

        if num_set != len(pose_by_joint):
            raise RuntimeError(
                f"Expected to set {len(pose_by_joint)} Allegro joints but matched "
                f"{num_set}; the bot asset's joint names may have changed."
            )
        return pose

    def _discover_finger_links(self) -> list[list[Any]]:
        """Group the hand's link actors by finger and register a total-contact-force
        query on each, for the per-finger contact observation.

        We register on the link side (which always has "Links"->"Object" contact
        enabled) so this works even when ``cfg.two_way_collision`` is False; filtering
        by the object actor later excludes link-vs-link intra-hand contact. Links are
        grouped into 4 fingers via ``link_index // 4``; the palm base and any
        non-indexed actors (per ``_LINK_IDX_RE``) are excluded.
        """
        finger_links: dict[int, list[Any]] = {}
        for link_handle in self._agent.get_nested_link_actors():
            link_actor = self._scene.get_actor(link_handle)
            match = self._LINK_IDX_RE.search(link_actor.get_name())
            if match is None:
                continue
            finger_idx = int(match.group(1)) // 4
            link_actor.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
            finger_links.setdefault(finger_idx, []).append(link_actor)

        discovered = sorted(finger_links.keys())
        assert discovered == [0, 1, 2, 3] and all(
            finger_links[i] for i in discovered
        ), f"Expected exactly 4 non-empty fingers, found indices {discovered}"
        return [finger_links[i] for i in range(4)]

    def _discover_finger_link_actors(self) -> list[Any]:
        """Collect the hand's finger link actors in a deterministic
        ``(link_index, link_name)`` order, for the per-link relative-position and
        contact observations. The palm base and any non-indexed actors (per
        ``_LINK_IDX_RE``) are excluded. Contact queries, if needed, are registered by
        the caller.
        """
        links: list[tuple[int, str, Any]] = []
        for link_handle in self._agent.get_nested_link_actors():
            link_actor = self._scene.get_actor(link_handle)
            match = self._LINK_IDX_RE.search(link_actor.get_name())
            if match is None:
                continue
            links.append((int(match.group(1)), link_actor.get_name(), link_actor))

        links.sort(key=lambda entry: (entry[0], entry[1]))
        return [link_actor for _, _, link_actor in links]

    def _contact_force_on_object(self, link_actor: Any) -> npt.NDArray[np.float32]:
        """World-frame force ``link_actor`` exerts on the cube.

        The query reports the force on the link from the object, so it is negated to
        report the force on the object from the link.
        """
        return -np.asarray(
            link_actor.get_contact_force_from_actor_world(self._object_actor),
            dtype=np.float32,
        )

    def _compute_axis_deviation(self, rotation: sdp.Quaternion) -> float:
        """Return ``||R * axis - axis||``: how far the cube's own rotation axis has
        tilted away from the world rotation axis under the cube's world orientation
        ``R``. Zero when the cube's local axis still points along the world axis."""
        rotation_matrix = rotvec_to_mat(np.asarray(rotation.to_rotation_vector()))
        rotated_axis = apply_linear_map(rotation_matrix, self._rotation_axis)
        return float(np.linalg.norm(rotated_axis - self._rotation_axis))

    def _compute_rotation_error(
        self, rotation: sdp.Quaternion
    ) -> tuple[npt.NDArray[float], float]:
        """Return the error rotation ``e = to_rotation_vector(R * q_target^-1)`` between
        the cube's world orientation ``rotation`` and the target orientation, together
        with its norm ``d = ||e||`` -- the geodesic angle (radians) still owed.

        ``e`` is the observation-facing quantity: its component along the rotation axis
        is signed, so it separates undershoot from overshoot (which share a ``d``), and
        its off-axis components say which way the cube is tilted. ``d`` is the
        reward-facing quantity, and is returned alongside so callers that need both do
        not recompute it.

        ``Quaternion.to_rotation_vector`` canonicalizes the quaternion double cover (it
        negates the quaternion when ``w < 0``), so ``d`` is always in ``[0, pi]`` and
        needs no manual sign handling.
        """
        error_rotation = rotation * self._target_quaternion.get_conjugate()
        error_vector = np.asarray(error_rotation.to_rotation_vector())
        return error_vector, float(np.linalg.norm(error_vector))

    def _case_quaternion(self, case: int) -> sdp.Quaternion:
        """Orientation of the ``case``-th quarter-turn pose about the rotation axis."""
        return sdp.Quaternion.from_rotation_vector(
            self._rotation_axis * case * self.ROTATION_STEP
        )

    def _nearest_case(self, rotation: sdp.Quaternion) -> int:
        """Index of the quarter-turn pose closest to ``rotation``.

        Re-anchoring to the quarter-turn lattice, rather than incrementing the previous
        target, keeps the target exactly on that lattice however the cube got here.

        Searches the full turn (@ref NUM_LATTICE_POSES), not ``cfg.num_rotation_cases``:
        the lattice is a property of @ref ROTATION_STEP, while num_rotation_cases only
        controls how many start poses reset draws. Restricting this to the sampled cases
        would stall multi-turn mode whenever fewer than a full turn is sampled.
        """

        def error(case: int) -> float:
            delta = rotation * self._case_quaternion(case).get_conjugate()
            return float(np.linalg.norm(np.asarray(delta.to_rotation_vector())))

        return min(range(self.NUM_LATTICE_POSES), key=error)

    def _aim_at_next_case(self, case: int) -> None:
        """Take quarter-turn pose ``case`` as the start and target the next one."""
        self._rotation_case = case
        self._target_rotation = self._rotation_axis * (case + 1) * self.ROTATION_STEP
        self._target_quaternion = sdp.Quaternion.from_rotation_vector(
            self._target_rotation
        )

    def _reset_scene(self):
        super()._reset_scene()

        self._previous_target_pose = self._initial_pose.copy()

        # Draw this episode's quarter-turn case: the cube starts at
        # ``axis * i * ROTATION_STEP`` and must reach ``axis * (i + 1) * ROTATION_STEP``.
        # A single target only ever describes one quarter turn, so randomizing the start
        # pose is what makes the policy advance the cube from any quarter pose rather
        # than only the canonical one. Uses self.np_random, which the base reset() seeds
        # before calling us.
        case = int(self.np_random.integers(self._num_rotation_cases))
        self._aim_at_next_case(case)
        initial_rotation = self._rotation_axis * case * self.ROTATION_STEP

        # Spin the cube in place to that start orientation. set_center_of_mass_transform
        # (rather than set_root_transform) rotates about the center of mass and leaves
        # its translation untouched, so the optional fix_root boundary conditions --
        # which pin absolute world translations captured at scene build time -- are not
        # contradicted. Mochi's pose setters do not touch velocity, but the state
        # super() just restored is the scene's creation state, whose velocity is zero.
        object_transform = self._object_actor.get_center_of_mass_transform()
        self._object_actor.set_center_of_mass_transform(
            sdp.TransformRT(
                rotation=sdp.Quaternion.from_rotation_vector(initial_rotation),
                translation=object_transform.translation,
            )
        )

        # Seed the reward potentials from the actual reset state.
        joint_pose = mochi_helpers.get_articulated_pose(self._agent)[6:]
        self._prev_grasp_distance = float(np.sum((joint_pose - self._grasp_pose) ** 2))

        # Capture the object pose at reset, used as the reference in the reward. Read it
        # back after the rotation above rather than reusing the pre-rotation transform.
        object_transform = self._object_actor.get_center_of_mass_transform()
        self._initial_object_rotation = object_transform.rotation
        self._initial_object_translation = object_transform.translation

        # Initialize the position distance accounting. `_position_distance` is
        # recomputed by `_make_observation`, but seed it here too so the reward path is
        # never reached with the attribute unset.
        self._position_distance = 0.0
        self._prev_position_distance = 0.0

        # Seed the axis-conformity potential from the actual reset orientation. The start
        # orientation is a pure spin about the rotation axis, so this is zero in practice,
        # but it is measured rather than assumed.
        self._axis_deviation = self._compute_axis_deviation(
            self._initial_object_rotation
        )
        self._prev_axis_deviation = self._axis_deviation

        # Seed the rotation potential from the reset orientation, so the first step's
        # reward measures progress from where the cube actually started.
        self._rotation_error, self._rotation_distance = self._compute_rotation_error(
            self._initial_object_rotation
        )
        self._prev_rotation_distance = self._rotation_distance

    ####################################################################################
    # Functions handling environment initialization and resetting.
    ####################################################################################

    @override_from(MochiEnv)
    def _apply_action(self, action: StructuredAction):
        target_pose = self._previous_target_pose.copy()

        # Keep the root target fixed and update only the 16 controlled joints.
        if self._control_mode == "incremental":
            target_pose[6:] += action["control"]
        else:
            target_pose[6:] = action["control"]

        # Optionally clamp the commanded target to the joint DOF limits so the running
        # target does not drift past what the joints can physically reach. Root DOFs
        # have +-inf limits, so they are unaffected.
        if self._clamp_joint_targets:
            np.clip(
                target_pose,
                self._dof_limits[:, 0],
                self._dof_limits[:, 1],
                out=target_pose,
            )

        # Set the target pose to the new target pose
        self._agent.set_articulated_target_pose(target_pose)

        # Update the previous target pose
        self._previous_target_pose = target_pose

    @override_from(MochiEnv)
    def _make_observation(self) -> tuple[StructuredObservation, Info]:
        # Construct the pose observation.
        agent_pose = mochi_helpers.get_articulated_pose(self._agent)

        # Get controller torque on the agent (exclude the root)
        agent_torque = np.array(self._agent.get_articulated_controller_force())[6:]

        # Construct the velocity observation.
        velocity = mochi_helpers.get_articulated_joint_velocities(self._agent)

        # Get the com position and velocity of the (rigid) cube.
        object_transform = self._object_actor.get_center_of_mass_transform()
        object_pose = mochi_helpers.TransformRT_to_numpy(object_transform)
        object_velocity = np.stack(
            (
                self._object_actor.get_linear_velocity(),
                self._object_actor.get_angular_velocity(),
            )
        )

        # Telescoping position drift
        self._position_distance = np.linalg.norm(
            object_pose[0] - self._initial_object_translation
        )

        # Telescoping rotation potentials, both read off the cube's world orientation.
        current_object_rotation = object_transform.rotation
        # Error rotation vector still owed to the target orientation, and its norm.
        self._rotation_error, self._rotation_distance = self._compute_rotation_error(
            current_object_rotation
        )
        # Axis conformity: how far the cube's own rotation axis has tilted away from the
        # world rotation axis under that same orientation.
        self._axis_deviation = self._compute_axis_deviation(current_object_rotation)

        # Fill in the observation and info.
        obs = {
            "agent_pose": agent_pose,
            "agent_velocity": velocity,
            "agent_torque": agent_torque,
            "agent_delta_pose": (self._previous_target_pose - self._initial_pose)[6:],
            "object_pose": object_pose,
            "object_velocity": object_velocity,
            "agent_rotation_remaining": self._rotation_error.astype(np.float32),
        }

        # The cube's center-of-mass translation, shared by the per-link
        # relative-position feature below.
        object_com = np.asarray(object_pose[0], dtype=np.float32)

        # Optionally add the per-finger contact force on the object, summed over the
        # links of each finger.
        if self._add_finger_contact:
            finger_contact = np.zeros((4, 3), dtype=np.float32)
            for finger_idx, links in enumerate(self._finger_links):
                for link_actor in links:
                    finger_contact[finger_idx] += self._contact_force_on_object(
                        link_actor
                    )
            obs["agent_finger_contact"] = finger_contact.reshape(-1)

        # Optionally add the per-link contact force on the object.
        if self._add_link_contact:
            link_contact = np.zeros(
                (len(self._finger_link_actors), 3), dtype=np.float32
            )
            for i, link_actor in enumerate(self._finger_link_actors):
                link_contact[i] = self._contact_force_on_object(link_actor)
            obs["agent_link_contact"] = link_contact.reshape(-1)

        # Optionally add each finger link's center-of-mass position relative to the
        # cube's center of mass (link_com - object_com), in world frame.
        if self._add_link_object_relative_positions:
            rel_positions = np.zeros(
                (len(self._finger_link_actors), 3), dtype=np.float32
            )
            for i, link_actor in enumerate(self._finger_link_actors):
                link_com = np.asarray(
                    link_actor.get_center_of_mass_transform().translation,
                    dtype=np.float32,
                )
                rel_positions[i] = link_com - object_com
            obs["agent_finger_object_relative_positions"] = rel_positions.reshape(-1)

        # If the object falls we are toast
        is_healthy = object_pose[0][1] > self.HEALTHY_HEIGHT

        info = {
            "is_healthy": is_healthy,
            "agent_root_com_x": agent_pose[0],
            "agent_root_com_y": agent_pose[1],
            "agent_root_com_z": agent_pose[2],
            "object_pos_x": object_pose[0][0],
            "object_pos_y": object_pose[0][1],
            "object_pos_z": object_pose[0][2],
            "object_rot_x": object_pose[1][0],
            "object_rot_y": object_pose[1][1],
            "object_rot_z": object_pose[1][2],
            "object_pos_vel_x": object_velocity[0][0],
            "object_pos_vel_y": object_velocity[0][1],
            "object_pos_vel_z": object_velocity[0][2],
            "object_rot_vel_x": object_velocity[1][0],
            "object_rot_vel_y": object_velocity[1][1],
            "object_rot_vel_z": object_velocity[1][2],
            "rotation_remaining": self._rotation_distance,
            "axis_deviation": self._axis_deviation,
            "rotation_case": self._rotation_case,
            # Physical 3-D displacement in metres, independent of configured reward axes
            # or squaring. Reported because the reward terms cannot be read back from the
            # training logs: RLlib's info aggregation makes
            # ``info["reward_position"]`` unusable for recovering an episode total (it
            # disagrees with the true episode return by ~70x), whereas this is a bounded
            # state variable and averages meaningfully. It is the direct measure of the
            # drift failure mode -- the cube pushed to the edge of the palm, out of reach
            # but never dropped -- which no other logged metric exposes.
            "position_distance": self._position_distance,
        }
        return obs, info

    @override_from(MochiEnv)
    def _compute_reward_terms(
        self, action: StructuredAction, observation: StructuredObservation, info: Info
    ) -> RewardTerms:
        joint_pose = observation["agent_pose"][6:]
        grasp_distance = float(np.sum((joint_pose - self._grasp_pose) ** 2))
        if self._grasp_reg_mode == "potential":
            # Preserve the original arithmetic path exactly for RL.
            grasp_reg = self._rewards_weights["grasp_reg"] * (
                grasp_distance - self._prev_grasp_distance
            )
        else:
            grasp_reg = self._rewards_weights["grasp_reg"] * grasp_distance
        self._prev_grasp_distance = grasp_distance

        if self._position_axes == "xyz" and not self._position_squared:
            # Same xyz displacement as below, already computed in _make_observation;
            # reused to preserve the original arithmetic path exactly for RL.
            position_cost = self._position_distance
        else:
            position_delta = (
                observation["object_pose"][0] - self._initial_object_translation
            )
            if self._position_axes == "xz":
                position_delta = position_delta[[0, 2]]
            if self._position_squared:
                position_cost = float(np.sum(position_delta**2))
            else:
                position_cost = float(np.linalg.norm(position_delta))
        if self._position_mode == "potential":
            position_reward = self._rewards_weights["position"] * (
                position_cost - self._prev_position_distance
            )
        else:
            position_reward = self._rewards_weights["position"] * position_cost
        self._prev_position_distance = position_cost

        # Telescoping axis conformity: penalize only the per-step increase in the tilt
        # of the cube's own rotation axis away from the world rotation axis.
        axis_deviation_reward = self._rewards_weights["axis_deviation"] * (
            self._axis_deviation - self._prev_axis_deviation
        )
        self._prev_axis_deviation = self._axis_deviation

        # Telescoping rotation reward: penalize the per-step increase in the geodesic
        # angle to the target, so the episode sum is the net reduction in orientation
        # error -- one ROTATION_STEP per completed quarter turn.
        rotation_reward = self._rewards_weights["rotation"] * (
            self._rotation_distance - self._prev_rotation_distance
        )
        self._prev_rotation_distance = self._rotation_distance

        # Once this quarter turn is essentially done, re-anchor to the nearest quarter
        # pose and aim at the next one. Advancing here, after the reward above, keeps
        # that reward measured against the target the agent was actually chasing. Both
        # potentials are then re-seeded from the cube's current orientation so the switch
        # itself pays nothing -- seeding from anything else leaves the next step seeing a
        # large drop in distance and hands out a whole quarter turn for free.
        if (
            self._advance_threshold >= 0.0
            and self._rotation_distance <= self._advance_threshold
        ):
            rotation = self._object_actor.get_center_of_mass_transform().rotation
            self._aim_at_next_case(self._nearest_case(rotation))
            self._rotation_error, self._rotation_distance = (
                self._compute_rotation_error(rotation)
            )
            self._prev_rotation_distance = self._rotation_distance
            # _make_observation ran before the advance, so the dicts it filled -- which
            # are the ones step() returns -- still describe the target just completed.
            # Restate them against the new target, otherwise the agent acts once on a
            # goal the env has already moved past and the observation stops being Markov.
            observation["agent_rotation_remaining"] = self._rotation_error.astype(
                np.float32
            )
            info["rotation_remaining"] = self._rotation_distance
            info["rotation_case"] = self._rotation_case

        # Fill in the reward terms. ``drop`` is always present so the info schema is
        # stable across steps; it is only made nonzero by _check_stop_criteria, which runs
        # after this and receives this same dict, before the base env sums it.
        return {
            "grasp_reg": grasp_reg,
            "rotation": rotation_reward,
            "position": position_reward,
            "axis_deviation": axis_deviation_reward,
            "drop": 0.0,
        }

    @override_from(MochiEnv)
    def _check_stop_criteria(
        self,
        observation: StructuredObservation,
        action: StructuredAction,
        reward: RewardTerms,
        info: Info,
    ):
        # Check episode truncation if the step count has been reached.
        super()._check_stop_criteria(
            action=action,
            observation=observation,
            reward=reward,
            info=info,
        )

        # Terminate episode if unhealthy, and charge the one-off drop penalty.
        # env sums these terms into the returned scalar reward after this call, so
        # mutating the dict here is what applies the penalty; it also surfaces as
        # ``info["reward_drop"]``. Termination ends the episode, so this is paid once.
        if not info["is_healthy"]:
            info["terminated_reason"] = "Unhealthy"
            self._terminated = True
            reward["drop"] = self._rewards_weights["drop"]
