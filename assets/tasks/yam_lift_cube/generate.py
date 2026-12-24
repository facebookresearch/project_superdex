# Portions Copyright (c) Meta Platforms, Inc. and affiliates.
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

# The YAM actuator constants and gain formulas are mjlab 1.6.0's
# (https://github.com/mujocolab/mjlab, src/mjlab/asset_zoo/robots/i2rt_yam/yam_constants.py),
# licensed under the Apache License, Version 2.0 (LICENSE in this directory).
# Copyright 2025, The mjlab Developers.
# Modified by Meta Platforms, Inc. and affiliates. See NOTICE in this directory.

"""Writes the YAM lift-cube bot and its joint controller from mjlab 1.6.0's YAM constants
(``mjlab/asset_zoo/robots/i2rt_yam/yam_constants.py`` and ``xmls/yam.xml``).

Run from this directory with ``python3 generate.py``; it reads the YAM bot and
rewrites ``bots/`` and ``controllers/``.
"""

from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BASE_BOT = _HERE.parents[1] / "bots/arms/yam/yam_v0.superdex_bot"
_BOT_TAG = "@bots/arms/yam/"

# yam_constants.py: HOME_KEYFRAME, EFFECTIVE_INERTIAS, DM_4340 / DM_4310, NATURAL_FREQ(_GRIPPER),
# DAMPING_RATIO, the crank gripper's transmission and its 10% effort limit.
_HOME_POSE = [0.0, 1.047, 1.05, -0.9, 0.0, 0.0, 0.0375 / 2.0, -0.0375 / 2.0]
_ACTUATED_JOINTS = (1, 2, 3, 4, 5, 6, 11, 12)
"""Bot joint indices of joint1..joint6, left_finger, right_finger."""
_INERTIAS = [0.123153, 0.277411, 0.232763, 0.030154, 0.009126, 0.002868, 2.781624]
_ARM_OMEGA = 2 * 2.0 * 3.1415926535
_GRIPPER_OMEGA = 1.0 * 2.0 * 3.1415926535
_DAMPING_RATIO = 2.0
_GRIPPER_RATIO = 0.071 / 2.7
_ARM_ARMATURE = [0.032] * 3 + [0.0018] * 3
_ARM_EFFORT = [28.0] * 3 + [10.0] * 3
_GRIPPER_ARMATURE = 0.0018 / _GRIPPER_RATIO**2
_GRIPPER_EFFORT = 10.0 / _GRIPPER_RATIO * 0.1
_COLLIDING_LINKS = {"link_6", "link_left_finger", "link_right_finger"}
"""GRIPPER_ONLY_COLLISION: only link 6 and the fingers collide, the fingers with each other too
(MuJoCo filters only parent-child contacts)."""
_MIRROR_STIFFNESS = 1.0e4
_MIRROR_DAMPING = 70.0
"""yam.xml's equality right_finger = -left_finger, as a stiff, critically damped transmission
(N/m, N s/m): within 4 mm at the gripper's 38 N."""


def gains() -> tuple[list[float], list[float], list[float]]:
    """The 7 actuators' stiffness, damping and effort limit: joint1..joint6, left_finger."""
    omegas = [_ARM_OMEGA] * 6 + [_GRIPPER_OMEGA]
    stiffness = [i * w**2 for i, w in zip(_INERTIAS, omegas, strict=True)]
    damping = [
        2.0 * _DAMPING_RATIO * i * w for i, w in zip(_INERTIAS, omegas, strict=True)
    ]
    return stiffness, damping, _ARM_EFFORT + [_GRIPPER_EFFORT]


def _bot() -> dict[str, object]:
    """The mjlab_v0 bot at mjlab's home pose, with its actuators' armatures (the right finger, which
    no actuator drives, has none), the fingers' equality and only the gripper colliding."""
    bot = json.loads(_BASE_BOT.read_text())
    bot["name"] = "yam_v0_lift_cube"
    bot["defaultPose"] = _HOME_POSE
    armatures = _ARM_ARMATURE + [_GRIPPER_ARMATURE, 0.0]
    for joint, armature in zip(_ACTUATED_JOINTS, armatures, strict=True):
        bot["joints"][joint]["inertia"] = armature
    for link in bot["links"]:
        if link["name"] not in _COLLIDING_LINKS:
            link.pop("shape", None)
        elif link["name"] in {"link_left_finger", "link_right_finger"}:
            # The sibling finger meshes bind during travel at 0.1 mm smoothing.
            link["contact"] = {
                "penaltySmoothingHalfDistance": 0.0002,
                "penaltyThresholdDefault": 0.0,
            }
        for key in ("shape", "renderModel"):
            if key in link:
                link[key] = _BOT_TAG + link[key]
    bot["contactOverrides"] = []
    bot["linearTransmissions"] = [
        {
            "name": "finger_equality",
            "jointIndices": list(_ACTUATED_JOINTS[6:]),
            "jointCoefficients": [1.0, 1.0],
            "jointAxisDisps": [0.0, 0.0],
            "targetDisplacement": 0.0,
            "stiffness": _MIRROR_STIFFNESS,
            "damping": _MIRROR_DAMPING,
            "allowCompressiveForce": True,
        }
    ]
    return bot


def _controller() -> dict[str, object]:
    """mjlab's BuiltinPositionActuators as LAB_JOINT_PD: Kp = stiffness, Kd = damping,
    saturation = effort limit, over every DOF of the bot; the right finger's are 0."""
    stiffness, damping, effort = gains()
    return {
        "Kp": stiffness + [0.0],
        "Kd": damping + [0.0],
        "saturation": effort + [0.0],
        "deadband": [0.0] * 8,
    }


def action_scale() -> list[float]:
    """YAM_ACTION_SCALE: 0.25 effort limit / stiffness per actuator."""
    stiffness, _, effort = gains()
    return [0.25 * e / s for e, s in zip(effort, stiffness, strict=True)]


def _write(path: Path, content: dict[str, object], sort_keys: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, sort_keys=sort_keys) + "\n")


def main() -> None:
    _write(_HERE / "bots/yam_v0_lift_cube.superdex_bot", _bot(), sort_keys=True)
    _write(
        _HERE / "controllers/yam_arm_jsc.superdex_controller",
        _controller(),
        sort_keys=False,
    )
    print("action scale:", json.dumps(action_scale()))


if __name__ == "__main__":
    main()
