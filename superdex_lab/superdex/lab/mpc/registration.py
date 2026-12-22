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

"""Explicit Gymnasium registration for model-predictive-control environments."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium.envs.registration import EnvSpec
from superdex.lab.gym.registration import get_namespace_env_specs, register_env_spec

_NAMESPACE = "superdex_mpc"

_MPC_ENV_SPECS: tuple[EnvSpec, ...] = (
    EnvSpec(
        id=f"{_NAMESPACE}/AntGait-v0",
        entry_point="superdex.lab.gym.registration:make_superdex_env",
        kwargs={
            "env_cls": "superdex.lab.gym.envs.benchmarks.ant_env:AntEnv",
            "cfg": {
                # Per-step shaping tuned for this env. The C++ ant_control.cpp sample
                # scores whole trajectories instead (deviation from the initial pose,
                # target centering, limit violations and the final forward distance);
                # only the PD setup below and the joint-target mapping mirror it.
                "forward_reward_weight": 5.0,
                "healthy_reward": 1.0,
                "control_cost_weight": 0.0,
                "contact_cost_weight": 0.0,
                "upright_weight": 5.0,
                "heading_weight": 2.0,
                "lateral_weight": 0.5,
                "flip_up_y": 0.5,
                "fall_penalty": 1000.0,
                "terminate_when_unhealthy": True,
                # One more than the recipes' 1000 run steps: MochiEnv truncates when the
                # step count reaches this value, so a full run stays one episode.
                "steps_per_episode": 1001,
                "joint_target_stiffness": 1000.0,
                "joint_target_damping": 100.0,
                # At the default 0.55 m start, the 0.1 reset noise on every DOF can push
                # the body into the ground and eject the torso on reset.
                "init_dist_from_ground": 0.7,
            },
        },
    ),
    EnvSpec(
        id=f"{_NAMESPACE}/AllegroCubeRotateLongEpisode-v0",
        entry_point="superdex.lab.gym.registration:make_superdex_env",
        kwargs={
            "env_cls": (
                "superdex.lab.gym.envs.robots.allegro_cube_rotate_env"
                ":AllegroCubeRotateEnv"
            ),
            # superdex_gym/AllegroCubeRotateLongEpisode-v0 with absolute joint targets,
            # a stiffer controller and per-step costs. A rollout's telescoping costs
            # only score its endpoint, so the hand and cube could wander in between.
            "cfg": {
                "steps_per_episode": 5120,
                "rotation_advance_threshold": 0.1,
                "num_rotation_cases": 4,
                "reward_rotation": -1.0,
                "reward_grasp_reg": -0.005,
                "reward_position": -10.0,
                "reward_axis_deviation": -0.0,
                "reward_drop": -3.0,
                "control_mode": "absolute",
                "joint_target_stiffness": 10.0,
                "grasp_reg_mode": "per_step",
                "position_mode": "per_step",
                "position_axes": "xz",
                "position_squared": True,
            },
        },
    ),
)


def register_mpc_envs() -> None:
    """Register MPC environments with strict idempotency."""
    for spec in _MPC_ENV_SPECS:
        register_env_spec(spec)


def get_mpc_env_specs() -> tuple[EnvSpec, ...]:
    """Return registered MPC specs in deterministic (name, numeric version) order."""
    return get_namespace_env_specs(_NAMESPACE)


def make_mpc_env(env_id: str, **overrides: Any) -> gym.Env:
    """Picklable factory that registers MPC environments in the calling process."""
    register_mpc_envs()
    return gym.make(env_id, **overrides)
