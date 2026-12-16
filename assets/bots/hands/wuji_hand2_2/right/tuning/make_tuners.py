#!/usr/bin/env python3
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

"""Writes the right Wuji 2.2 grasp tuners: each scenario for the soft-pads hand, the skinned hand with rigid fingertips and the gloved hand.

Run from anywhere: `python3 make_tuners.py`. Each tuner is `<scenario>_<soft|skinned|glove>.superdex_tuner`.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
ACTORS = {
    "soft": "wuji_hand2_2_soft_pads_right",
    "skinned": "wuji_hand2_2_right_skinned_3k_rigid_tips_14k",
    "glove": "wuji_hand2_2_soft_glove_right",
}
HANDS = {
    "soft": "soft pads",
    "skinned": "skin over rigid links and rigid fingertips",
    "glove": "glove over soft pads",
}
# The scene's bot rotations, as rotation vectors: thumb up with the palm facing +x, palm down, or
# palm up; and the suffix of the scene's bots held that way
SIDE = [-1.2091996] * 3
TOP = [-1.2091996, -1.2091996, 1.2091996]
UP = [0.0, 2.2214415, 2.2214415]
BOT_SUFFIX = {tuple(SIDE): "", tuple(TOP): "_top", tuple(UP): "_up"}
FINGERS = ["index_finger", "middle_finger", "ring_finger", "pinky"]
JOINTS = [
    "joint_02_thumb_cmc_flex",
    "joint_03_thumb_cmc_abd",
    "joint_04_thumb_mcp",
    "joint_05_thumb_ip",
] + [
    f"joint_{10 * (i + 1) + k}_{f}_{j}"
    for i, f in enumerate(FINGERS)
    for k, j in enumerate(["mcp_flex", "mcp_abd", "pip", "dip"], start=1)
]
OPEN = [0.19, -0.37, 0.21, 0.24] + [0.25, 0.0, 0.12, 0.12] * 4
# Mochi solver settings for the soft and gloved pads (see README.md)
SOFT_SOLVER = {"nonLinearSolver.maxIter": "2"}


def hand_pose(thumb, mcp, pip, dip):
    return list(thumb) + [mcp, 0.0, pip, dip] * 4


def offset(p, d):
    return [a + b for a, b in zip(p, d)]


def wrist_load(actor, waypoints):
    return {
        "name": "wrist",
        "type": "PosePath",
        "target": f"{actor}/link_00_mount",
        "waypoints": [
            {"time": t, "position": p, "rotation": r, "interpolation": i}
            for t, p, r, i in waypoints
        ],
        "drive": {
            "responseHz": 20,
            "maxAcceleration": 200,
            "rotResponseHz": 15,
            "maxAngularAcceleration": 400,
        },
    }


def finger_load(bot, keys):
    return {
        "name": "fingers",
        "type": "ControllerInput",
        "target": f"{bot}/fingers",
        "joints": JOINTS,
        "inputKeys": [
            {"time": t, "values": v, "interpolation": "Ease"} for t, v in keys
        ],
    }


def fixture_load(obj, pose, release):
    """Holds the object in place until the fingers close, then lets it go."""
    return {
        "name": "fixture",
        "type": "PosePath",
        "target": obj,
        "waypoints": [
            {
                "time": 0,
                "position": pose[0],
                "rotation": pose[1],
                "interpolation": "Step",
            },
            {
                "time": release,
                "position": pose[0],
                "rotation": pose[1],
                "interpolation": "Step",
                "drive": "Off",
            },
        ],
        "drive": {
            "responseHz": 10,
            "maxAcceleration": 50,
        },
    }


def scenario(
    name,
    comment,
    task,
    obj,
    rotation,
    grasp,
    approach,
    closed,
    close_at=1.2,
    extra_wrist=(),
    duration=3.5,
    fixture=None,
    open_pose=None,
):
    """A grasp: approach along `approach`, close the fingers, lift 10 cm and hold, then `extra_wrist`."""
    up = offset(grasp, [0, 0, 0.10])
    wrist = [
        (0, offset(grasp, approach), rotation, "Ease"),
        (0.5, grasp, rotation, "Ease"),
        (close_at + 0.2, grasp, rotation, "Ease"),
        (close_at + 1.0, up, rotation, "Ease"),
    ]
    wrist += [(t, offset(up, d), rotation, i) for t, d, i in extra_wrist]
    return {
        "name": name,
        "comment": comment,
        "task": task,
        "obj": obj,
        "wrist": wrist,
        "fingers": [(0.5, OPEN), (close_at, closed)]
        if open_pose is None
        else [(0, open_pose), (0.5, open_pose), (close_at, closed)],
        "duration": duration,
        "fixture": fixture,
        "suffix": BOT_SUFFIX[tuple(rotation)],
        "ground": True,
    }


POWER = hand_pose([1.0, -0.6, 0.6, 0.6], 1.2, 1.4, 1.0)
# The cylinder seats against the palm: the hand approaches with flat fingers and the thumb swung
# clear, then the fingers wrap around it and the thumb closes on it from the other side
CYLINDER_OPEN = [0.0, -1.2, 0.0, 0.0] + [0.0] * 16
CYLINDER_POWER = hand_pose([0.6, -1.2, 1.4, 0.8], 1.5, 1.6, 1.2)
CYLINDER_GRASP = [-0.045, 0.08, 0.065]
SIDE_GRASP = [-0.062, 0.10, 0.085]
SIDE_BACK = [-0.04, 0, 0]
TOP_GRASP = [-0.09, 0.015, 0.075]
TOP_UP = [0, 0, 0.04]


def catch(name, comment, task, obj, pose, duration):
    """The palm-up hand holds still with its fingers open while `obj` falls into it."""
    return {
        "name": name,
        "comment": comment,
        "task": task,
        "obj": obj,
        "wrist": [(0, pose, UP, "Step"), (duration, pose, UP, "Step")],
        "fingers": [(0, OPEN)],
        "duration": duration,
        "fixture": None,
        "suffix": BOT_SUFFIX[tuple(UP)],
        "ground": False,
    }


def shake():
    # After the hold, shake the wrist +-3 cm along x and y at 4 Hz for 1.5 s
    keys, t = [], 3.0
    for k in range(13):
        a = 0.03 if k % 2 else -0.03
        keys.append((t + 0.125 * (k + 1), [a, a * 0.5, 0], "Smooth"))
    keys.append((t + 0.125 * 14 + 0.2, [0, 0, 0], "Ease"))
    return keys


SCENARIOS = [
    scenario(
        "cylinder_power",
        "Power grasp of the 50 mm cylinder, lift 10 cm and hold. The performance benchmark.",
        "cylinder",
        "cylinder/cylinder",
        SIDE,
        CYLINDER_GRASP,
        SIDE_BACK,
        CYLINDER_POWER,
        open_pose=CYLINDER_OPEN,
    ),
    scenario(
        "cylinder_shake",
        "Power grasp of the cylinder, lift, then shake the wrist +-3 cm at 4 Hz.",
        "cylinder",
        "cylinder/cylinder",
        SIDE,
        CYLINDER_GRASP,
        SIDE_BACK,
        CYLINDER_POWER,
        extra_wrist=shake(),
        duration=5.5,
        open_pose=CYLINDER_OPEN,
    ),
    scenario(
        "cube_power",
        "Power grasp of a 40 mm cube from above, lift 10 cm and hold.",
        "cube",
        "cube/cube",
        TOP,
        TOP_GRASP,
        TOP_UP,
        POWER,
    ),
    scenario(
        "rod_wrap",
        "Wrap the fingers around an upright 12 mm rod, lift it 10 cm and shake it.",
        "rod",
        "rod/rod",
        SIDE,
        SIDE_GRASP,
        SIDE_BACK,
        hand_pose([1.0, -0.6, 0.7, 0.7], 1.4, 1.6, 1.2),
        extra_wrist=shake(),
        duration=5.5,
        fixture=([0.0, 0.015, 0.07], [0, -1.5707963, 0], 1.3),
    ),
    catch(
        "palm_catch",
        "Drop the 30 mm sphere 30 cm onto the middle of the open palm, between the thenar and "
        "hypothenar pads.",
        "palm_catch",
        "sphere/Sphere",
        [0.0, 0.07, 0.10],
        2.0,
    ),
]


def tuner(s, hand):
    actor = ACTORS[hand]
    bot = hand + s["suffix"]
    obj = s["obj"]
    loads = [wrist_load(actor, s["wrist"]), finger_load(bot, s["fingers"])]
    if s["fixture"]:
        loads.append(fixture_load(obj, s["fixture"][:2], s["fixture"][2]))
    spec = {
        "comment": f"{s['comment']} With the {HANDS[hand]}.",
        "scene": "./wuji_grasp.superdex_scene",
        "bots": [bot],
        "task": f"./{s['task']}.superdex_task",
        "loads": loads,
        "probes": [
            {"kind": "BodyPose", "target": obj},
            {"kind": "RelativePose", "target": obj, "frame": f"{actor}/link_01_wrist"},
            {"kind": "ContactForce", "target": obj},
            {"kind": "Penetration", "target": obj, "ignoreGround": True},
            {"kind": "SolverStats"},
            {"kind": "Performance"},
        ],
        "run": {"dt": 0.005, "duration": s["duration"], "singleThreaded": False},
    }
    if not s["ground"]:
        spec["run"]["groundPlane"] = False
        spec["stopConditions"] = [
            {
                "name": "dropped",
                "kind": "ChannelThreshold",
                "channel": f"{obj}.pos.z",
                "comparison": "Below",
                "threshold": -0.02,
            },
        ]
    if hand != "skinned":
        spec["solverOverrides"] = [
            {"path": k, "value": v} for k, v in SOFT_SOLVER.items()
        ]
    return spec


def main():
    for s in SCENARIOS:
        for hand in ACTORS:
            (HERE / f"{s['name']}_{hand}.superdex_tuner").write_text(
                json.dumps(tuner(s, hand), indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
