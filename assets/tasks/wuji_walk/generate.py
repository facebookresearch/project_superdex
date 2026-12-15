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
# src/wuji_mjlab/tasks/reorient/config/wuji_hand2/hand2_constants.py), licensed under the
# Apache License, Version 2.0 (../wuji_reorient/LICENSE-APACHE).
# Copyright 2026 Wuji Technology Co., Ltd.
# Modified by Meta Platforms, Inc. and affiliates. wuji-mjlab's NOTICE is reproduced in
# ../wuji_reorient/NOTICE.

"""Writes the Wuji walk labs: a free Wuji Hand 2 (right) upside down on two fingertips, walking under
the G1 velocity task's MDP (``g1_velocity_flat_mjlab_full_collision.superdex_lab``) remapped to the
hand. Variant ``im`` walks on the index and middle fingers, ``mr`` on the middle and ring fingers;
the other fingers are arms. See README.md.

Run from this directory: ``fbpython generate.py``. The G1 files are read, never written.

- ``wuji_walk_<v>.superdex_scene``: the hand on the Wuji joint PD actuator (wuji_reorient/controllers/wuji_hand_jsc.superdex_controller's gains), in its start pose.
- ``wuji_walk_<v>_abd02.superdex_scene``: the same with the finger abduction effort at the bot's
  own 0.2 N m.
- ``wuji_walk_<v>.superdex_lab``: the train lab.
- ``wuji_walk_<v>_eval.superdex_lab``: the train lab plus the per-episode pass metrics.
- ``wuji_walk_<v>_eval_abd02.superdex_lab``: the eval lab on the abd02 scene.
- ``wuji_walk_<v>_eval_full_range.superdex_lab``: the eval lab at the curriculum's last command
  range, without curricula.
- Byte copies of the G1 task, plane scene and learn file (labs cannot name files outside their
  directory tree).
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_G1 = _HERE.parents[0] / "g1_velocity_flat"
_BOT = "@bots/hands/wuji_hand2_beta1/right/wuji_hand2_beta1_right.superdex_bot"

JOINTS = [
    "joint_02_thumb_cmc_flex", "joint_03_thumb_cmc_abd", "joint_04_thumb_mcp", "joint_05_thumb_ip",
    "joint_09_index_finger_mcp_flex", "joint_10_index_finger_mcp_abd", "joint_11_index_finger_pip", "joint_12_index_finger_dip",
    "joint_16_middle_finger_mcp_flex", "joint_17_middle_finger_mcp_abd", "joint_18_middle_finger_pip", "joint_19_middle_finger_dip",
    "joint_23_ring_finger_mcp_flex", "joint_24_ring_finger_mcp_abd", "joint_25_ring_finger_pip", "joint_26_ring_finger_dip",
    "joint_30_pinky_mcp_flex", "joint_31_pinky_mcp_abd", "joint_32_pinky_pip", "joint_33_pinky_dip",
]  # fmt: skip
# The Wuji joint PD actuator (the gains of wuji_reorient/controllers/wuji_hand_jsc.superdex_controller),
# in JOINTS order.
KP = [1.354985, 2.198821, 0.886467, 0.654026, 1.345207, 0.88946, 0.779361, 0.656424, 1.299313, 0.942641,
      0.73725, 0.710314, 1.276892, 1.013334, 0.859159, 0.648064, 1.102915, 0.910201, 0.861968, 0.656704]  # fmt: skip
KD = [0.04769, 0.062838, 0.027982, 0.020457, 0.047402, 0.027239, 0.024489, 0.020508, 0.045699, 0.027846,
      0.023408, 0.022366, 0.046209, 0.028704, 0.027436, 0.020448, 0.043816, 0.026593, 0.027476, 0.020611]  # fmt: skip
EL = [1.02, 0.83, 0.35, 0.21, 1.05, 0.38, 0.31, 0.3, 1.06, 0.39, 0.32, 0.29, 1.02, 0.41, 0.28, 0.3,
      0.87, 0.36, 0.28, 0.3]  # fmt: skip
FINGER_ABD = [5, 9, 13, 17]  # the four fingers' mcp_abd in JOINTS
FIRST = {"thumb": 0, "index": 4, "middle": 8, "ring": 12, "pinky": 16}
PAD = {
    f: f"link_{n}_{f}_finger_pad"
    for f, n in (("index", 14), ("middle", 21), ("ring", 28))
}
TIP = {
    f: f"link_{n}_{f}_finger_tip"
    for f, n in (("index", 15), ("middle", 22), ("ring", 29))
}
COLLIDING = [
    "link_01_wrist", "link_02_thumb_proximal", "link_03_thumb_proximal_abd", "link_04_thumb_middle",
    "link_05_thumb_distal", "link_06_thumb_nail", "link_07_thumb_pad",
    *(f"link_{a:02d}_{f}_finger_{p}" for f, a0 in (("index", 9), ("middle", 16), ("ring", 23))
      for a, p in zip(range(a0, a0 + 6), ("proximal", "proximal_abd", "middle", "distal", "nail", "pad"))),
    "link_30_pinky_proximal", "link_31_pinky_proximal_abd", "link_32_pinky_middle", "link_33_pinky_distal",
    "link_34_pinky_nail", "link_35_pinky_pad",
]  # fmt: skip

# Start poses (per finger: mcp_flex, mcp_abd, pip, dip). Arms curled; the pinky (and in mr the
# index) abducted 0.3 rad, which clears the ring-pinky (index-thumb) contact of the plain curl.
# The longer leg is pre-flexed (mcp back, pip and dip forward) so that, dropped alone, it first
# touches the floor at the same palm height as the other leg. The palm height puts the shorter
# leg's tip 1.5 mm above the floor (contact begins at about 1 mm).
CURL = [1.2, 0.0, 1.2, 0.8]
VARIANTS = {
    "im": {
        "legs": ("index", "middle"),
        "z": 0.2052,
        "pose": {"thumb": [0.6, 0.0, 0.6, 0.6], "index": [0.0] * 4, "middle": [-0.27, 0.0, 0.6, 0.24],
                 "ring": CURL, "pinky": [1.2, 0.3, 1.2, 0.8]},
    },
    "mr": {
        "legs": ("middle", "ring"),
        "z": 0.2007,
        "pose": {"thumb": [0.6, 0.0, 0.6, 0.6], "index": [1.2, 0.3, 1.2, 0.8], "middle": [-0.36, 0.0, 0.8, 0.32],
                 "ring": [0.0] * 4, "pinky": [1.2, 0.3, 1.2, 0.8]},
    },
}  # fmt: skip

S = 0.15  # leg length ratio: Wuji finger (0.106 m MCP to tip) / G1 leg (about 0.7 m)
SV = S**0.5  # Froude speed and time scale
GAIT_PERIOD = round(0.6 * SV, 3)
WALK_THRESHOLD = 0.03
VY_STAGES = {
    "twist_vy_lo": {-0.5: -0.1, -1.0: -0.15},
    "twist_vy_hi": {0.5: 0.15, 1.0: 0.3},
}


def scene(v: str, abduction_limit: float | None = None) -> dict:
    var = VARIANTS[v]
    pose = sum((var["pose"][f] for f in FIRST), [])
    effort = list(EL)
    if abduction_limit is not None:
        for i in FINGER_ABD:
            effort[i] = min(effort[i], abduction_limit)
    legs = " and ".join(var["legs"])
    return {
        "metadata": {
            "name": f"Wuji walk {v}"
            + (" (abduction 0.2 N m)" if abduction_limit else ""),
            "description": f"Free Wuji Hand 2 (right) upside down on its {legs} fingertips, Wuji joint PD actuator"
            + (
                ", finger abduction effort at the bot's 0.2 N m"
                if abduction_limit
                else ""
            )
            + "; written by generate.py",
        },
        "scene": {
            "baseScene": "./scene/g1_flat_full_collision.mochi_scene",
            "spawnablePrefabs": [],
        },
        "bots": [
            {
                "name": "wuji",
                "path": _BOT,
                "parentFromBot": {
                    "translation": [0, 0, var["z"]],
                    "rotation": [1, 0, 0, 0],
                },
                "initialPose": pose,
                "controllers": [
                    {
                        "type": "LAB_JOINT_ACTUATORS",
                        "name": "body",
                        "initArgs": {
                            "joints": JOINTS,
                            "actuators": [
                                {
                                    "name": "wuji_parity",
                                    "type": "position",
                                    "joints": [f"^{j}$" for j in JOINTS],
                                    "stiffness": KP,
                                    "damping": KD,
                                    "effortLimit": effort,
                                }
                            ],
                        },
                    }
                ],
            }
        ],
        "slots": [{"name": "robot", "controlledBots": ["wuji"]}],
    }


def _relink(x):
    if isinstance(x, str):
        return x.replace("pelvis", "link_01_wrist").replace(
            "torso_link", "link_01_wrist"
        )
    if isinstance(x, list):
        return [_relink(i) for i in x]
    if isinstance(x, dict):
        return {k: _relink(i) for k, i in x.items()}
    return x


def nonfoot_feature(legs: tuple[str, ...]) -> str:
    feet = [
        n
        for n in COLLIDING
        if any(
            f"{f}_finger_" in n and n.endswith(("distal", "pad", "nail")) for f in legs
        )
    ]
    return (
        "links:{"
        + ",".join(n for n in COLLIDING if n not in feet)
        + "}.contact_force_sum.StaticPlane"
    )


def foot_contact(legs) -> dict:
    return {
        "links": [f"links:{PAD[f]}" for f in legs],
        "sites": [TIP[f] for f in legs],
        "ground": "StaticPlane",
        "base": "link_01_wrist",
        "forceThreshold": 0.1,
    }


def train_lab(v: str, g1: dict) -> dict:  # noqa: C901
    legs = VARIANTS[v]["legs"]
    lab = _relink(copy.deepcopy(g1))
    lab["metadata"] = {
        "name": f"Wuji walk {v}: {' + '.join(legs)} legs",
        "description": "g1_velocity_flat_mjlab_full_collision's MDP remapped to a free Wuji Hand 2 on two "
        "fingertips; written by generate.py",
    }
    lab["scene"] = f"wuji_walk_{v}.superdex_scene"
    lab["task"] = "wuji_walk.superdex_task"
    lab["slots"] = {
        "robot": {
            "bot": "wuji",
            "gravityCompensated": False,
            "baseLink": "link_01_wrist",
            "softLimitFactor": 0.9,
        }
    }
    lab["actions"] = [
        {
            "controller": "body",
            "scale": [round(0.25 * e / k, 6) for e, k in zip(EL, KP)],
        }
    ]
    for c in lab["commands"]:
        p = c["params"]
        if c["kind"] == "twist_command":
            # The legs sit side by side along the wrist's x, so the hand walks along its y.
            p["linVelX"] = [-0.05, 0.05]
            p["linVelY"] = [-0.15, 0.3]
            p["angVelZ"] = [-0.5, 0.5]
            p["minNorm"] = WALK_THRESHOLD
            p["phasePeriodS"] = GAIT_PERIOD
            p.pop("linVelXGlobals", None)
            p["linVelYGlobals"] = ["twist_vy_lo", "twist_vy_hi"]
        if c["kind"] == "foot_contact":
            c["params"] = foot_contact(legs)
    for e in lab["events"]:
        p = e["params"]
        if "target" in p:
            p["target"] = p["target"].replace("bot/g1", "bot/wuji")
        if e["name"] == "reset_base_position":
            p["distribution"] = ["uniform_box", [-0.05, -0.05], [0.05, 0.05]]
        if e["name"] == "push_robot":
            p["linear"] = [[-0.5 * SV * S, 0.5 * SV * S]] * 2 + [
                [-0.4 * SV * S, 0.4 * SV * S]
            ]
        if e["name"] == "foot_friction":
            p["target"] = "bot/wuji/links/{" + ",".join(PAD[f] for f in legs) + "}"
        if e["name"] == "encoder_bias":
            p["target"] = "bot/wuji/joints/{" + ",".join(JOINTS) + "}"
            p["distribution"][3] = len(JOINTS)
        if e["name"] == "base_com":
            p["distribution"] = ["uniform_box", [-0.005] * 3, [0.005] * 3]
    lab["terminations"].append(
        {
            "name": "nonfoot_contact",
            "feature": nonfoot_feature(legs),
            "compare": "Above",
            "thresholds": [1.0],
        }
    )
    for r in lab["rewards"]:
        p = r.get("params", {})
        if r["kind"] == "track_linear_velocity":
            p["std"] = round(0.5 * S * 1.5, 3)
        if r["kind"] == "variable_posture":

            def per_finger(leg, arm):
                return sum((list(leg) if f in legs else list(arm) for f in FIRST), [])

            p["stdStanding"] = [0.05] * len(JOINTS)
            p["stdWalking"] = per_finger([0.5, 0.15, 0.25, 0.25], [0.1] * 4)
            p["stdRunning"] = per_finger([0.5, 0.25, 0.4, 0.4], [0.15] * 4)
            p["walkingThreshold"] = WALK_THRESHOLD
            p["runningThreshold"] = 0.25
        if r["kind"] == "feet_gait":
            p["period"] = GAIT_PERIOD
        if r["kind"] == "feet_clearance":
            p["targetHeight"] = round(0.1 * S, 4)
        if "commandThreshold" in p:
            p["commandThreshold"] = WALK_THRESHOLD
        if r["name"] == "self_collisions":
            p["feature"] = (
                "substeps_above:0.2:links:*.contact_force_other_than.StaticPlane"
            )
    lab["curricula"] = [c for c in lab["curricula"] if c["global"] in VY_STAGES]
    for c in lab["curricula"]:
        for st in c["params"]["stages"]:
            st["weight"] = VY_STAGES[c["global"]][st["weight"]]
    lab["globals"] = [
        {"name": "twist_vy_lo", "default": -0.1, "eval": -0.1},
        {"name": "twist_vy_hi", "default": 0.15, "eval": 0.15},
    ]
    return lab


def eval_lab(v: str, train: dict, kind: str = "") -> dict:
    """``base`` on the train lab, plus one-foot contact commands and the per-episode pass metrics
    (superdex_eval rows carry metrics reduced per episode, not per-decision records)."""
    legs = VARIANTS[v]["legs"]
    gait = next(r["params"] for r in train["rewards"] if r["kind"] == "feet_gait")
    lab = {
        "base": f"wuji_walk_{v}.superdex_lab",
        "metadata": {
            "name": f"Wuji walk {v}, eval"
            + {
                "": "",
                "abd02": ", abduction 0.2 N m",
                "full_range": ", full command range",
            }[kind],
            "description": f"wuji_walk_{v} with the per-episode pass metrics"
            + {
                "": "",
                "abd02": ", on the abd02 scene",
                "full_range": ", the twist globals at the curriculum's last stage and no curricula",
            }[kind]
            + "; written by generate.py",
        },
        "commands": train["commands"]
        + [
            {"name": n, "kind": "foot_contact", "params": foot_contact([f])}
            for n, f in zip(("foot_a", "foot_b"), legs)
        ],
        "metrics": [
            {
                "name": "walk/track_kernel_005",
                "kind": "track_linear_velocity",
                "reduce": "Mean",
                "params": {
                    "command": "twist",
                    "velocity": "link_01_wrist.linear_velocity_from_base",
                    "std": 0.05,
                },
            },
            *(
                {
                    "name": f"walk/gait_{n}_sum",
                    "kind": "feet_gait",
                    "reduce": "Sum",
                    "params": {**gait, "threshold": t},
                }
                for n, t in (
                    ("match", gait["threshold"]),
                    ("stance_all", 1.01),
                    ("swing_all", 0.0),
                )
            ),
            *(
                {
                    "name": f"walk/touchdowns_{x}",
                    "kind": "feature",
                    "reduce": "Sum",
                    "params": {"feature": f"foot_{x}.first_contact"},
                }
                for x in ("a", "b")
            ),
        ],
    }
    if kind == "abd02":
        lab["scene"] = f"wuji_walk_{v}_abd02.superdex_scene"
    if kind == "full_range":
        lab["curricula"] = []
        lab["globals"] = [
            {"name": "twist_vy_lo", "default": -0.15, "eval": -0.15},
            {"name": "twist_vy_hi", "default": 0.3, "eval": 0.3},
        ]
    return lab


def _write(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")


def main() -> None:
    g1 = json.loads(
        (_G1 / "g1_velocity_flat_mjlab_full_collision.superdex_lab").read_text()
    )
    (_HERE / "scene").mkdir(exist_ok=True)
    # The scene names the ground plane by its path from a tasks/<task>/scene/ folder
    # (assets/prefabs/simple_shapes/plane), so the copy needs no ground plane beside it.
    shutil.copyfile(
        _G1 / "scene" / "g1_flat_full_collision.mochi_scene",
        _HERE / "scene" / "g1_flat_full_collision.mochi_scene",
    )
    shutil.copyfile(
        _G1 / "g1_velocity.superdex_task", _HERE / "wuji_walk.superdex_task"
    )
    shutil.copyfile(
        _G1 / "g1_velocity_flat.ppo.superdex_learn",
        _HERE / "wuji_walk.ppo.superdex_learn",
    )
    for v in VARIANTS:
        _write(_HERE / f"wuji_walk_{v}.superdex_scene", scene(v))
        _write(
            _HERE / f"wuji_walk_{v}_abd02.superdex_scene", scene(v, abduction_limit=0.2)
        )
        train = train_lab(v, g1)
        _write(_HERE / f"wuji_walk_{v}.superdex_lab", train)
        for kind in ("", "abd02", "full_range"):
            _write(
                _HERE / f"wuji_walk_{v}_eval{'_' + kind if kind else ''}.superdex_lab",
                eval_lab(v, train, kind),
            )


if __name__ == "__main__":
    main()
