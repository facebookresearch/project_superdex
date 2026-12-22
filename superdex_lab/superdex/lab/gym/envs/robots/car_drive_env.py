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
from typing import Any

import numpy as np
import numpy.typing as npt
import superdex.physics as sdp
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
from superdex.lab.gym.utils import mochi_helpers
from superdex.physics.paths import get_assets_root
from superdex.physics.utils.configclasses import configclass
from superdex.physics.utils.decorators import override_from
from superdex.physics.utils.scene_helpers import find_actor

#######################################################################################


def sample_annulus_target(
    rng: np.random.Generator,
    center_xz: npt.NDArray[np.float64],
    inner_radius: float,
    radius: float,
    car_xz: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Sample an XZ point uniformly (by area) in the annulus
    ``[inner_radius, inner_radius + 2 * radius]`` around ``center_xz``, rejecting points
    closer than ``radius`` to ``car_xz``.

    With ``inner_radius >= radius``, the rejected disk covers at most 1/8 of the annulus,
    so rejection sampling terminates quickly.
    """
    outer_radius = inner_radius + 2.0 * radius
    while True:
        r = math.sqrt(rng.uniform(inner_radius**2, outer_radius**2))
        theta = rng.uniform(-math.pi, math.pi)
        target = center_xz + r * np.array([math.cos(theta), math.sin(theta)])
        if np.linalg.norm(target - car_xz) >= radius:
            return target


#######################################################################################


@configclass
class CarDriveEnvCfg(MochiEnvCfg):
    """Options for the CarDrive environment."""

    # Default environment options
    control_frequency: int = 20
    simulation_frequency: int = 100
    steps_per_episode: int = 1000

    # Reward weights
    reward_progress: float = 1.0
    """Weight on the telescoping XZ-distance reduction toward the target. The episode sum
    is the net distance closed, as in the MPC objective."""
    reward_control: float = -0.01
    """Weight on ``control_dt * sum(u ** 2)`` over the four commanded DOFs (each of the two
    controls drives two mimicked DOFs), as in the MPC control regularization."""
    reward_collision: float = -1.0
    """Reward paid at every collision check (once every
    ``CarDriveEnv.COLLISION_CHECK_INTERVAL_SEC``) while the car is within the collision
    radius of the obstacle center in the XZ plane."""


#######################################################################################


class CarDriveEnv(MochiEnv):
    """
    ## Description

    A four-wheeled car drives to targets placed around a static sphere obstacle.
    CarDrive is a Gymnasium version of an internal car-driving model-predictive-control
    task: same car, obstacle, controls, reward terms and target schedule.

    Targets are sampled uniformly (by area) in the XZ annulus `[R0, R0 + 2R]` around the
    sphere center, where `R` is the sphere radius and `R0` the collision radius (see
    Rewards), rejecting points closer than `R` to the car, so every target lies outside
    the collision zone. A new target is drawn at reset, after more than
    `TARGET_RESAMPLE_INTERVAL_SEC` (5 s), or as soon as the car center is within half
    its AABB diagonal of the target; either event restarts the 5 s clock.

    The car loads from `car/car.mochi_prefab` and the obstacle from
    `sphere/icosphere_3subdiv.1.mochi.json` in the assets root.

    ## Action Space

    The action is a `(2,)` `Box`, `control = [steering, thrust]`:

    | Index | Bounds | Applied as |
    | --- | --- | --- |
    | 0 | `±0.4` [rad] | Pose-controller target of both steering DOFs (6, 7) |
    | 1 | `±0.5` [N·m] | External torque on each rear-wheel joint DOF (10, 11) |

    The steering bound equals the steering joints' limits, so every steering command is
    reachable; the internal task's wider `±40°` bound is clamped by the same joints to
    the same range. Both controls are reapplied at every simulation substep.

    ## Observation Space

    The observation is a `(30,)` `Box`, flattened in alphabetical key order:

    | Key | Shape | Meaning |
    | --- | --- | --- |
    | `agent_pose` | 12 | 6 root DOFs plus 6 joints |
    | `agent_velocity` | 12 | One per DOF |
    | `obstacle_relative_position` | 3 | Obstacle center minus car center, XZ only (`y = 0`) |
    | `target_relative_position` | 3 | Target minus car center, XZ only (`y = 0`) |

    ## Rewards

    The scalar reward is the sum of three terms. Distances are measured in the XZ plane
    from the center of mass of the car's root link.

    | Term | Weight | Value |
    | --- | --- | --- |
    | `progress` | `1.0` | Increment of the reduction in distance to the target; re-seeded when the target changes, so resampling pays nothing |
    | `control` | `-0.01` | `control_dt * sum(u ** 2)` over the four commanded DOFs |
    | `collision` | `-1.0` | Paid once every 0.1 s while the distance to the obstacle center is below `R0` |

    `R0` is the sphere radius plus half the diagonal of the car's AABB, measured in the
    spawn pose.

    ## Starting State

    The scene is restored to its captured initial state (the car at rest at the XZ
    origin) and a target is sampled from `self.np_random`. The env inherits
    `reset_noise_scale=0.0`, so the target draw is the only reset randomness.

    ## Episode End

    CarDrive never terminates. It truncates at `steps_per_episode`.

    ## Arguments

    In addition to the shared `MochiEnvCfg` fields (see the Authoring guide's base
    configuration section), `CarDriveEnvCfg` accepts:

    | Field | Default | Meaning |
    | --- | --- | --- |
    | `control_frequency` | `20` | Control frequency [Hz]; `0.1 s` must be a whole number of control periods |
    | `simulation_frequency` | `100` | Simulation frequency [Hz]; 5 substeps per control step |
    | `steps_per_episode` | `1000` | Truncation limit (50 s) |
    | `reward_progress` | `1.0` | Weight of the progress term |
    | `reward_control` | `-0.01` | Weight of the control term |
    | `reward_collision` | `-1.0` | Reward per collision check inside `R0` |

    ## Scene identity

    `uid_fields = ()`: no config field changes scene construction.
    """

    ####################################################################################
    # Constants
    ####################################################################################

    CAR_PREFAB_PATH = "car/car.mochi_prefab"
    OBSTACLE_SHAPE_PATH = "sphere/icosphere_3subdiv.1.mochi.json"
    OBSTACLE_NAME = "Obstacle"
    OBSTACLE_SCALE = 0.5
    FLOOR_HEIGHT = -1.0
    OBSTACLE_CENTER = (2.5, FLOOR_HEIGHT, 0.0)
    CAR_TRANSLATION = (0.0, -0.8, 0.0)
    # Steering joint limit in car/car.mochi_prefab [rad].
    MAX_STEERING = 0.4
    MAX_THRUST = 0.5
    STEERING_DOFS = (6, 7)
    THRUST_DOFS = (10, 11)
    COLLISION_CHECK_INTERVAL_SEC = 0.1
    TARGET_RESAMPLE_INTERVAL_SEC = 5.0
    _SNAPSHOT_ATTRS = (
        "_target_xz",
        "_target_step",
        "_targets_reached",
        "_car_xz",
        "_distance_to_target",
        "_prev_distance_to_target",
        "_distance_to_obstacle",
    )

    ####################################################################################
    # Member variables
    ####################################################################################

    _reward_weights: dict[str, float]
    _control_dt: float
    _collision_check_stride: int
    _resample_interval_steps: int
    _root_link: sdp.Actor
    _obstacle_center_xz: npt.NDArray[np.float64]
    _obstacle_radius: float
    _car_half_diagonal: float
    _collision_radius: float
    _target_xz: npt.NDArray[np.float64]
    _target_step: int
    _targets_reached: int
    _car_xz: npt.NDArray[np.float64]
    _distance_to_target: float
    _prev_distance_to_target: float
    _distance_to_obstacle: float

    ####################################################################################
    # Constructor
    ####################################################################################

    def __init__(self, cfg: CarDriveEnvCfg | dict[str, Any]):
        """Constructor for the CarDrive environment."""
        if not isinstance(cfg, CarDriveEnvCfg):
            cfg = CarDriveEnvCfg(**cfg)

        # Initialize the base environment before validating cfg, so a rejected config
        # still leaves an object that `close()` can tear down.
        super().__init__(cfg)

        self._control_dt = 1.0 / cfg.control_frequency
        self._collision_check_stride = self._whole_control_steps(
            self.COLLISION_CHECK_INTERVAL_SEC, cfg.control_frequency
        )
        self._resample_interval_steps = self._whole_control_steps(
            self.TARGET_RESAMPLE_INTERVAL_SEC, cfg.control_frequency
        )
        self._reward_weights = {
            "progress": cfg.reward_progress,
            "control": cfg.reward_control,
            "collision": cfg.reward_collision,
        }
        self._obstacle_center_xz = np.array(
            [self.OBSTACLE_CENTER[0], self.OBSTACLE_CENTER[2]]
        )

        # Initialize the Mochi scene.
        self._init_scene(cfg)

        num_dofs = self._agent.get_num_dofs()
        self._setup_observation_space(
            agent_pose=ObservationSpace(-np.inf, np.inf, (num_dofs,), dtype=np.float32),
            agent_velocity=ObservationSpace(
                -np.inf, np.inf, (num_dofs,), dtype=np.float32
            ),
            obstacle_relative_position=ObservationSpace(
                -np.inf, np.inf, (3,), dtype=np.float32
            ),
            target_relative_position=ObservationSpace(
                -np.inf, np.inf, (3,), dtype=np.float32
            ),
        )
        control_limit = np.array([self.MAX_STEERING, self.MAX_THRUST], dtype=np.float32)
        self._setup_action_space(
            control=ActionSpace(-control_limit, control_limit, (2,), dtype=np.float32),
        )

        # Setup preferred renderer settings.
        if self._renderer:
            self._renderer.set_camera_view(look_from=[1, 3, 5], look_at=[1, -1, 0])
            self._renderer.set_enable_follow_camera(True)
            self._renderer.set_follow_camera_smoothness(0.8)
            self._renderer.frame_scene()

    @staticmethod
    def _whole_control_steps(interval_sec: float, control_frequency: int) -> int:
        """Number of control steps in ``interval_sec``; must be a positive integer."""
        steps = round(interval_sec * control_frequency)
        if steps < 1 or not math.isclose(steps, interval_sec * control_frequency):
            raise ValueError(
                f"{interval_sec} s must be a whole number of control periods, but "
                f"control_frequency is {control_frequency} Hz."
            )
        return steps

    ####################################################################################
    # Functions handling Mochi scene loading and resetting.
    ####################################################################################

    def _init_scene(self, cfg: CarDriveEnvCfg):
        def scene_builder():
            prefab_params = mochi_helpers.PrefabParams()
            prefab_params.agent_actor_name = "car"
            prefab_params.rotation = sdp.Quaternion.rotation_x(-math.pi / 2)
            prefab_params.translation = sdp.Real3(*self.CAR_TRANSLATION)
            prefab_params.ground_offset = self.FLOOR_HEIGHT
            scene, agent = mochi_helpers.init_prefab_scene(
                str(get_assets_root() / self.CAR_PREFAB_PATH), prefab_params
            )
            try:
                self._create_obstacle(scene)
                scene.enable_layer_contact_symmetric("Object", "Object", False)
                # As in the MPC sample, explosion control is disabled.
                solver_params = scene.get_solver_params()
                solver_params.non_linear_solver.explosion_control = False
                scene.set_solver_params(solver_params)
            except Exception:
                sdp.destroy_scene(scene)
                raise
            return scene, agent

        self._load_scene("scene_car_drive", scene_builder)

        self._initial_pose = mochi_helpers.get_articulated_pose(self._agent)
        self._initial_velocity = mochi_helpers.get_articulated_joint_velocities(
            self._agent
        )
        self._root_link = self._scene.get_actor(self._agent.get_nested_link_actors()[0])
        self._measure_collision_geometry()

    def _create_obstacle(self, scene: sdp.Scene) -> None:
        params = sdp.RigidActorParams()
        params.name = self.OBSTACLE_NAME
        params.layer = "Obstacle"
        params.shape = sdp.load_shape_from_file(
            str(get_assets_root() / self.OBSTACLE_SHAPE_PATH),
            sdp.Real3(self.OBSTACLE_SCALE, self.OBSTACLE_SCALE, self.OBSTACLE_SCALE),
        )
        params.world_from_local = sdp.TransformRT(sdp.Real3(*self.OBSTACLE_CENTER))
        params.contact = sdp.ContactParams(
            penalty_coefficient=1e8,
            penalty_threshold_default=0.005,
            viscous_friction_coefficient=2.0,
        )
        params.density = 1000.0
        params.is_static = True
        params.collider_type = sdp.ColliderType.SPHERE
        scene.create_rigid_actor(params)

    def _measure_collision_geometry(self) -> None:
        """Measure the obstacle radius, the car's AABB half-diagonal and the collision
        radius ``R0`` (their sum) in the spawn pose."""
        obstacle = find_actor(self._scene, self.OBSTACLE_NAME)
        self._obstacle_radius = 0.5 * obstacle.get_aabb_world().get_size()[0]
        link_aabbs = [
            self._scene.get_actor(handle).get_aabb_world()
            for handle in self._agent.get_nested_link_actors()
        ]
        car_min = [min(aabb.min[i] for aabb in link_aabbs) for i in range(3)]
        car_max = [max(aabb.max[i] for aabb in link_aabbs) for i in range(3)]
        self._car_half_diagonal = 0.5 * math.dist(car_min, car_max)
        self._collision_radius = self._obstacle_radius + self._car_half_diagonal

    def _read_car_xz(self) -> npt.NDArray[np.float64]:
        translation = self._root_link.get_center_of_mass_transform().translation
        return np.array([translation[0], translation[2]])

    def _sample_target(self, car_xz: npt.NDArray[np.float64]) -> None:
        self._target_xz = sample_annulus_target(
            self.np_random,
            self._obstacle_center_xz,
            self._collision_radius,
            self._obstacle_radius,
            car_xz,
        )
        self._target_step = self._step_count
        self._distance_to_target = float(np.linalg.norm(self._target_xz - car_xz))
        # Re-seed the progress potential so a target change pays nothing.
        self._prev_distance_to_target = self._distance_to_target

    def _reset_scene(self):
        super()._reset_scene()
        # Avoid a velocity kick from the pose controller inferring target velocity.
        self._agent.reset_articulated_target_pose(self._initial_pose)
        self._targets_reached = 0
        self._car_xz = self._read_car_xz()
        self._sample_target(self._car_xz)

    ####################################################################################
    # Functions handling environment initialization and resetting.
    ####################################################################################

    @override_from(MochiEnv)
    def _apply_action(self, action: StructuredAction):
        steering, thrust = action["control"]
        target_pose = self._initial_pose.copy()
        target_pose[list(self.STEERING_DOFS)] = steering
        self._agent.set_articulated_target_pose(target_pose)
        self._agent.set_external_forces_on_dofs(
            list(self.THRUST_DOFS), [thrust, thrust]
        )

    @override_from(MochiEnv)
    def _make_observation(self) -> tuple[StructuredObservation, Info]:
        self._car_xz = self._read_car_xz()
        self._distance_to_target = float(np.linalg.norm(self._target_xz - self._car_xz))
        self._distance_to_obstacle = float(
            np.linalg.norm(self._obstacle_center_xz - self._car_xz)
        )
        obs = {
            "agent_pose": mochi_helpers.get_articulated_pose(self._agent),
            "agent_velocity": mochi_helpers.get_articulated_joint_velocities(
                self._agent
            ),
            "obstacle_relative_position": self._to_xyz(
                self._obstacle_center_xz - self._car_xz
            ),
            "target_relative_position": self._to_xyz(self._target_xz - self._car_xz),
        }
        return obs, self._make_info()

    def _make_info(self) -> Info:
        return {
            "car_x": self._car_xz[0],
            "car_z": self._car_xz[1],
            "target_x": self._target_xz[0],
            "target_z": self._target_xz[1],
            "distance_to_target": self._distance_to_target,
            "distance_to_obstacle": self._distance_to_obstacle,
            "in_collision_zone": self._distance_to_obstacle < self._collision_radius,
            "targets_reached": self._targets_reached,
        }

    @staticmethod
    def _to_xyz(vector_xz: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
        return np.array([vector_xz[0], 0.0, vector_xz[1]], dtype=np.float32)

    @override_from(MochiEnv)
    def _compute_reward_terms(
        self, action: StructuredAction, observation: StructuredObservation, info: Info
    ) -> RewardTerms:
        progress = self._reward_weights["progress"] * (
            self._prev_distance_to_target - self._distance_to_target
        )
        self._prev_distance_to_target = self._distance_to_target

        # Each of the two controls drives two mimicked DOFs.
        control_sq = 2.0 * float(np.dot(action["control"], action["control"]))
        control = self._reward_weights["control"] * self._control_dt * control_sq

        is_check_step = self._step_count % self._collision_check_stride == 0
        collision = (
            self._reward_weights["collision"]
            if is_check_step and info["in_collision_zone"]
            else 0.0
        )

        # Resample after the rewards above, so they are measured against the target the
        # agent was chasing. The returned observation and info are then restated against
        # the new target, otherwise the agent would act once on a stale goal.
        reached = self._distance_to_target < self._car_half_diagonal
        expired = self._step_count - self._target_step > self._resample_interval_steps
        if reached or expired:
            self._targets_reached += int(reached)
            self._sample_target(self._car_xz)
            observation["target_relative_position"] = self._to_xyz(
                self._target_xz - self._car_xz
            )
            info.update(self._make_info())

        return {"progress": progress, "control": control, "collision": collision}


#######################################################################################
