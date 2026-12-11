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

# The Wuji Hand 2 joint gains and effort limits are wuji-mjlab's
# (https://github.com/wuji-technology/wuji-mjlab, release v2026.9.27,
# src/wuji_mjlab/tasks/reorient/config/wuji_hand2/hand2_constants.py), as are the task's other
# constants (src/wuji_mjlab/tasks/reorient/), licensed under the Apache License, Version 2.0
# (LICENSE-APACHE in this directory).
# Copyright 2026 Wuji Technology Co., Ltd.
# Modified by Meta Platforms, Inc. and affiliates. wuji-mjlab's NOTICE is reproduced in NOTICE in
# this directory.

"""Writes the Wuji palm-up reorientation variant bot, hand controller and task from the
constants of wuji-mjlab's ``WujiHand2_Reorient`` task.

Run from this directory with ``python generate.py``; it reads the Wuji Hand 2 beta1 right
bot and rewrites ``bots/``, ``controllers/`` and the task file.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BOT_DIR = "bots/hands/wuji_hand2_beta1/right/"
_BASE_BOT = _HERE.parents[1] / _BOT_DIR / "wuji_hand2_beta1_right.superdex_bot"

# WujiHand2_Reorient's root rotation, default pose, actuators and cube spawn.
_ROOT_ROTATION_XYZW = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)
_FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
_DEFAULT_JOINT_POS = [
    *(0.8, -0.3, 0.5, 0.4),
    *(0.45, -0.15, 0.8, 0.5),
    *(0.45, 0.0, 0.9, 0.3),
    *(0.6, 0.15, 1.1, 0.2),
    *(1.2, 0.2, 0.8, 0.4),
]
_STIFFNESS = [
    *(1.354985, 2.198821, 0.886467, 0.654026),
    *(1.345207, 0.88946, 0.779361, 0.656424),
    *(1.299313, 0.942641, 0.73725, 0.710314),
    *(1.276892, 1.013334, 0.859159, 0.648064),
    *(1.102915, 0.910201, 0.861968, 0.656704),
]
_DAMPING = [
    *(0.04769, 0.062838, 0.027982, 0.020457),
    *(0.047402, 0.027239, 0.024489, 0.020508),
    *(0.045699, 0.027846, 0.023408, 0.022366),
    *(0.046209, 0.028704, 0.027436, 0.020448),
    *(0.043816, 0.026593, 0.027476, 0.020611),
]
_EFFORT_LIMITS = [
    *(1.02, 0.83, 0.35, 0.21),
    *(1.05, 0.38, 0.31, 0.30),
    *(1.06, 0.39, 0.32, 0.29),
    *(1.02, 0.41, 0.28, 0.30),
    *(0.87, 0.36, 0.28, 0.30),
]
_ARMATURE = [0.0005 if j in (0, 1, 4, 8, 12, 16) else 0.0002 for j in range(20)]
_CONTACT_PENALTY_SCALE = 4.0
_CONTACT_SMOOTHING_HALF_DISTANCE = 0.001
_MOCHI_DEFAULT_PENALTY = 1e9
_HAND_FRICTION = 0.7
_MJLAB_FINGER_BODIES = ("proximal", "proximal_abd", "middle", "distal")
_MJLAB_PALM_EXCLUDED = ("proximal", "proximal_abd")
_MJLAB_NON_COLLIDING_ROLE = "proximal"
_CUBE_SPAWN_POSITION = (0.0042, 0.06135, -0.0795)

# The layer of each finger's link1, which the scene keeps from touching the cube's.
_NON_COLLIDING_LAYER = "WujiLink1"


def _link_role(name: str) -> str:
    """`name`'s role: "wrist", the part after its finger's name, or "" for neither."""
    if name.endswith("_wrist"):
        return "wrist"
    for finger in _FINGERS:
        marker = f"_{finger}_"
        if marker in name:
            return name.split(marker, 1)[1]
    return ""


def _mjlab_body(name: str) -> tuple[str, int] | None:
    """The mjlab body `name` belongs to (palm or finger) and its depth, or None."""
    role = _link_role(name)
    if role == "wrist":
        return "palm", 0
    if not role:
        return None
    finger = next(f for f in _FINGERS if f"_{f}_" in name)
    if role in _MJLAB_FINGER_BODIES:
        return finger, _MJLAB_FINGER_BODIES.index(role) + 1
    return finger, len(_MJLAB_FINGER_BODIES)


def _mjlab_reorient_contact_enabled(
    body_a: tuple[str, int], body_b: tuple[str, int]
) -> bool:
    """Whether mjlab's reorient task keeps contact between the two bodies."""
    (finger_a, depth_a), (finger_b, depth_b) = sorted(
        (body_a, body_b), key=lambda body: body[1]
    )
    if 1 in (depth_a, depth_b):
        return False
    if finger_a == "palm":
        return depth_b > len(_MJLAB_PALM_EXCLUDED)
    return finger_a != finger_b or depth_b - depth_a > 1


def _contact_overrides(bot: dict) -> list[dict[str, object]]:
    """The bot's overrides that involve a link outside the mjlab bodies, then one override
    per pair of collision links."""
    bodies = {
        link["name"]: body
        for link in bot["links"]
        if link.get("shape") and (body := _mjlab_body(link["name"])) is not None
    }
    overrides = [
        o
        for o in bot["contactOverrides"]
        if o["linkA"] not in bodies or o["linkB"] not in bodies
    ]
    for a, b in itertools.combinations(sorted(bodies), 2):
        enable = _mjlab_reorient_contact_enabled(bodies[a], bodies[b])
        overrides.append({"enable": enable, "linkA": a, "linkB": b})
    return overrides


def _bot() -> dict[str, object]:
    """The bot with a fixed root, the reference default pose, armature, effort limits,
    damping-only joint friction whose damping the hand controller owns, hand contact and
    mjlab's reorient self-collision."""
    bot = json.loads(_BASE_BOT.read_text())
    bot["name"] = "wuji_hand2_beta1_right_reorient"
    bot["defaultPose"] = _DEFAULT_JOINT_POS
    bot["joints"][0]["type"] = "Hard"
    revolute = [j for j in bot["joints"] if j["type"] == "Revolute"]
    for joint, armature, effort in zip(
        revolute, _ARMATURE, _EFFORT_LIMITS, strict=True
    ):
        joint.pop("friction", None)
        joint["inertia"] = armature
        joint["effortLimit"] = effort
    for link in bot["links"]:
        for key in ("shape", "renderModel"):
            if key in link:
                link[key] = "@" + _BOT_DIR + link[key]
        if not link.get("shape"):
            continue
        penalty = link.get("contact", {}).get(
            "penaltyCoefficient", _MOCHI_DEFAULT_PENALTY
        )
        link["contact"] = {
            "coulombFrictionCoefficient": _HAND_FRICTION,
            "penaltyCoefficient": penalty * _CONTACT_PENALTY_SCALE,
            "penaltySmoothingHalfDistance": _CONTACT_SMOOTHING_HALF_DISTANCE,
        }
        if _link_role(link["name"]) == _MJLAB_NON_COLLIDING_ROLE:
            link["layer"] = _NON_COLLIDING_LAYER
    bot["contactOverrides"] = _contact_overrides(bot)
    return bot


def _hand_controller() -> dict[str, object]:
    """The hand's joint PD gains and effort limits as LAB_JOINT_PD."""
    return {
        "Kp": _STIFFNESS,
        "Kd": _DAMPING,
        "saturation": _EFFORT_LIMITS,
        "deadband": [0.0] * len(_STIFFNESS),
    }


def _rotate(q: tuple[float, ...], v: tuple[float, ...]) -> list[float]:
    """Rotates `v` by the unit quaternion `q` (x, y, z, w)."""
    x, y, z, w = q
    tx, ty, tz = (
        2.0 * (y * v[2] - z * v[1]),
        2.0 * (z * v[0] - x * v[2]),
        2.0 * (x * v[1] - y * v[0]),
    )
    return [
        v[0] + w * tx + y * tz - z * ty,
        v[1] + w * ty + z * tx - x * tz,
        v[2] + w * tz + x * ty - y * tx,
    ]


def _task(bot: dict[str, object]) -> dict[str, object]:
    """The cube's nominal spawn: the wrist frame (the mounted root's wrist joint, which
    root rotation aligns with the world) plus ``cube_spawn_position`` (with no noise and no
    pitch)."""
    wrist = next(j for j in bot["joints"] if j["name"] == "joint_01_wrist")
    hand = _rotate(_ROOT_ROTATION_XYZW, wrist["parentLinkFromJoint"]["translation"])
    center = [round(h + s, 9) for h, s in zip(hand, _CUBE_SPAWN_POSITION, strict=True)]
    return {
        "metadata": {
            "name": "Wuji palm-up reorientation",
            "description": "A 5.4 cm cube resting in a palm-up Wuji Hand 2 (right), after "
            "wuji-mjlab's reorientation task; goals, pushes, the cage and palm tilt live in "
            "the lab file",
        },
        "physicsHz": 100,
        "timeLimitS": 50.0,
        "resetState": [
            {
                "name": "cube",
                "prefabName": "cube",
                "parentFromSpawn": {"translation": center},
                "randomization": [
                    {"PoseRandomization": {"domainRandomizationClass": "cube_spawn"}}
                ],
            }
        ],
    }


def _write(path: Path, content: dict[str, object], sort_keys: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, sort_keys=sort_keys) + "\n")


def main() -> None:
    bot = _bot()
    _write(
        _HERE / "bots/wuji_hand2_beta1_right_reorient.superdex_bot", bot, sort_keys=True
    )
    _write(
        _HERE / "controllers/wuji_hand_jsc.superdex_controller",
        _hand_controller(),
        sort_keys=False,
    )
    _write(_HERE / "wuji_reorient.superdex_task", _task(bot), sort_keys=False)


if __name__ == "__main__":
    main()
