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

"""Writes the Sharpa walk labs: a free Sharpa Wave (right) upside down on two fingertips, walking
under the G1 velocity task's MDP (``g1_velocity_flat_mjlab_full_collision.superdex_lab``) remapped to
the hand, as ``wuji_walk`` does for Wuji Hand 2. Variant ``im`` walks on the index and
middle fingers, ``mr`` on the middle and ring fingers; the other fingers are arms. The release line is variant ``mr``.

Run from this directory: ``python3 generate.py``. The G1 files and the Sharpa bot are read, never
written.

- ``bots/hands/sharpa_wave_01/right/sharpa_wave_01_right_walk.superdex_bot`` (it names the hand bot's
  meshes as ``//hands/sharpa_wave_01/right/...``): the bot under a massless root link ``walk_base`` (z up, with Wuji's joint encoder
  sensor), the palm hung from it upside down by a Hard joint. The palm's own frame points z down
  when the hand stands on its fingers, which would flip gravity_from_base and the heading command's
  yaw sign; ``walk_base`` is the z-up base frame the G1 MDP expects (Wuji's wrist frame is one).
- ``sharpa_walk_<v>.superdex_scene`` / ``_abd02``: the hand on the MJCF joint PD with assumed effort
  limits (see EFFORT), in its start pose; abd02 halves the finger abduction limit.
- ``sharpa_walk_<v>.superdex_lab`` and its ``_eval``, ``_eval_abd02``, ``_eval_full_range`` labs.
- Byte copies of the G1 task, plane scene and learn file.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ASSETS = _HERE.parents[1]
_G1 = _ASSETS / "tasks/g1_velocity_flat"
_BOT_DIR = _ASSETS / "bots/hands/sharpa_wave_01/right"
_WALK_DIR = _ASSETS / "bots/hands/sharpa_wave_01/right"
_BOT_REF = "@bots/hands/sharpa_wave_01/right/sharpa_wave_01_right_walk.superdex_bot"
_MESH_ROOT = "//hands/sharpa_wave_01/right/"  # // = the nearest .superdex_root (bots/)

FINGERS = {  # bot DOF order: index, middle, pinky, ring, thumb
    "index": ["MCP_FE", "MCP_AA", "PIP", "DIP"],
    "middle": ["MCP_FE", "MCP_AA", "PIP", "DIP"],
    "pinky": ["CMC", "MCP_FE", "MCP_AA", "PIP", "DIP"],
    "ring": ["MCP_FE", "MCP_AA", "PIP", "DIP"],
    "thumb": ["CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP"],
}
JOINTS = [f"right_{f}_{j}" for f, js in FINGERS.items() for j in js]
# The MJCF joint PD (inhand_rotation_sharpa_wmap's actuator: Kp, Kd from dampratio 0.9), JOINTS order.
KP = [4.76, 6.62, 0.9, 0.9, 4.76, 6.62, 0.9, 0.9, 1.38, 4.76, 6.62, 0.9, 0.9, 4.76, 6.62, 0.9, 0.9,
      6.95, 13.2, 4.76, 6.62, 0.9]  # fmt: skip
KD = [0.207842, 0.24507, 0.042315, 0.035041, 0.207842, 0.24507, 0.042315, 0.035041, 0.02726,
      0.207842, 0.24507, 0.042315, 0.035041, 0.207842, 0.24507, 0.042315, 0.035041, 0.284031,
      0.402616, 0.203649, 0.240144, 0.041885]  # fmt: skip
# Assumed effort limits (N m): the upstream MJCF has none (README D5). Wuji Hand 2's bot limits per
# joint class (MCP flex 2, abduction 0.2, PIP/DIP 0.3; thumb CMC 0.6, MCP/IP 0.3) times 2, the
# Sharpa/Wuji mass ratio (1.246 / 0.620 kg), legs being the same length (MCP to tip 0.107 vs 0.106 m).
EFFORT_CLASS = {"MCP_FE": 4.0, "MCP_AA": 0.4, "PIP": 0.6, "DIP": 0.6, "CMC": 0.6, "CMC_FE": 1.2,
                "CMC_AA": 1.2, "IP": 0.6}  # fmt: skip
EFFORT = [EFFORT_CLASS[j] if not (f == "thumb" and j in ("MCP_FE", "MCP_AA")) else {"MCP_FE": 0.6, "MCP_AA": 0.4}[j]
          for f, js in FINGERS.items() for j in js]  # fmt: skip
FINGER_ABD = [
    i for i, n in enumerate(JOINTS) if n.endswith("MCP_AA") and "thumb" not in n
]

CURL4 = [1.2, 0.0, 1.2, 0.8]
PINKY_CURL = [0.0, 1.2, 0.0, 1.2, 0.8]
THUMB = [0.6, 0.0, 0.6, 0.0, 0.6]
# Start poses. The longer middle leg is pre-flexed (MCP back, PIP and DIP forward) so that, dropped
# alone at 200 Hz decisions, it first touches the floor in the same 5 ms step as the other leg; the
# walk_base height puts the shorter leg's tip about 1 mm above the floor.
VARIANTS = {
    "im": {"legs": ("index", "middle"), "z": 0.2030,
           "pose": {"index": [0.0] * 4, "middle": [-0.203, 0.0, 0.45, 0.18], "pinky": PINKY_CURL, "ring": CURL4, "thumb": THUMB}},
    "mr": {"legs": ("middle", "ring"), "z": 0.2000,
           "pose": {"index": CURL4, "middle": [-0.27, 0.0, 0.6, 0.24], "pinky": PINKY_CURL, "ring": [0.0] * 4, "thumb": THUMB}},
}  # fmt: skip

S = 0.15  # leg length ratio to G1 (MCP to tip 0.107 m / about 0.7 m): Wuji's, the legs being equal
SV = S**0.5
MASS_RATIO = (
    2.0  # force thresholds scale with the hand's weight (12.2 N vs Wuji's 6.1 N)
)
GAIT_PERIOD = round(0.6 * SV, 3)
WALK_THRESHOLD = 0.03
DIP_STANCE_HEIGHT = 0.027  # the foot site (the pad link's origin, at the DIP joint) above a standing tip
VX_STAGES = {
    "twist_vx_lo": {-0.5: -0.1, -1.0: -0.15},
    "twist_vx_hi": {1.0: 0.15, 2.0: 0.3},
}


def _mesh_paths(node):
    """The bot's own-directory mesh paths (``collision/...``, ``render/...``) as ``//`` paths to the public bot."""
    if isinstance(node, dict):
        return {k: _mesh_paths(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_mesh_paths(v) for v in node]
    if isinstance(node, str) and node.startswith(("collision/", "render/")):
        return _MESH_ROOT + node
    return node


def walk_bot() -> dict:
    bot = json.loads((_BOT_DIR / "sharpa_wave_01_right.superdex_bot").read_text())
    assert (
        bot["joints"][0]["type"] == "Free"
        and bot["links"][0]["name"] == "right_hand_C_MC"
    )
    links = [
        {
            "name": "walk_base",
            "sensors": [{"name": "joint_encoder", "type": "SENSOR_JOINT_ENCODER"}],
        }
    ]
    for link in bot["links"]:
        link = _mesh_paths(link)
        link["parentLink"] = link["parentLink"] + 1 if "parentLink" in link else 0
        links.append(link)
    joints = [
        {"name": "world_joint", "type": "Free"},
        {
            "name": "walk_base_palm",
            "type": "Hard",
            "parentLinkFromJoint": {"rotation": [1, 0, 0, 0]},
        },
    ]
    joints += bot["joints"][1:]
    return {
        **bot,
        "name": "sharpa_wave_01_right_walk",
        "links": links,
        "joints": joints,
    }


def scene(v: str, abduction_limit: float | None = None) -> dict:
    var = VARIANTS[v]
    effort = list(EFFORT)
    if abduction_limit is not None:
        for i in FINGER_ABD:
            effort[i] = abduction_limit
    return {
        "metadata": {
            "name": f"Sharpa walk {v}" + (" (finger abduction 0.2 N m)" if abduction_limit else ""),
            "description": f"Free Sharpa Wave (right) upside down on its {' and '.join(var['legs'])} fingertips, MJCF joint PD "
            "with assumed effort limits" + (", finger abduction at 0.2 N m" if abduction_limit else "") + "; written by generate.py",
        },
        "scene": {"baseScene": "./scene/g1_flat_full_collision.mochi_scene", "spawnablePrefabs": []},
        "bots": [{
            "name": "sharpa", "path": _BOT_REF,
            "parentFromBot": {"translation": [0, 0, var["z"]], "rotation": [0, 0, 0, 1]},
            "initialPose": sum((var["pose"][f] for f in FINGERS), []),
            "controllers": [{"type": "LAB_JOINT_ACTUATORS", "name": "body", "initArgs": {"joints": JOINTS, "actuators": [{
                "name": "sharpa_pd", "type": "position", "joints": [f"^{j}$" for j in JOINTS],
                "stiffness": KP, "damping": KD, "effortLimit": effort}]}}],
        }],
        "slots": [{"name": "robot", "controlledBots": ["sharpa"]}],
    }  # fmt: skip


def _relink(x):
    if isinstance(x, str):
        if x == "bot/g1/links/torso_link":
            return (
                "bot/sharpa/links/right_hand_C_MC"  # the COM DR needs a link with mass
            )
        return x.replace("pelvis", "walk_base").replace("torso_link", "walk_base")
    if isinstance(x, list):
        return [_relink(i) for i in x]
    if isinstance(x, dict):
        return {k: _relink(i) for k, i in x.items()}
    return x


def colliding() -> list[str]:
    bot = json.loads((_BOT_DIR / "sharpa_wave_01_right.superdex_bot").read_text())
    return [link["name"] for link in bot["links"] if "shape" in link]


def foot_links(f: str) -> list[str]:
    return [f"right_{f}_DP", f"right_{f}_elastomer"]


def nonfoot_feature(legs) -> str:
    feet = {n for f in legs for n in foot_links(f)}
    return (
        "links:{"
        + ",".join(n for n in colliding() if n not in feet)
        + "}.contact_force_sum.StaticPlane"
    )


def foot_contact(legs) -> dict:
    return {
        "links": ["links:{" + ",".join(foot_links(f)) + "}" for f in legs],
        "sites": [f"right_{f}_elastomer" for f in legs],
        "ground": "StaticPlane",
        "base": "walk_base",
        "forceThreshold": round(0.1 * MASS_RATIO, 3),
    }


def per_joint(legs, leg: dict, arm: float) -> list[float]:
    return [leg[j] if f in legs else arm for f, js in FINGERS.items() for j in js]


def train_lab(v: str, g1: dict) -> dict:  # noqa: C901
    legs = VARIANTS[v]["legs"]
    lab = _relink(copy.deepcopy(g1))
    lab["metadata"] = {
        "name": f"Sharpa walk {v}: {' + '.join(legs)} legs",
        "description": "g1_velocity_flat_mjlab_full_collision's MDP remapped to a free Sharpa Wave on two "
        "fingertips; written by generate.py",
    }
    lab["scene"] = f"sharpa_walk_{v}.superdex_scene"
    lab["task"] = "sharpa_walk.superdex_task"
    lab["slots"] = {
        "robot": {
            "bot": "sharpa",
            "gravityCompensated": False,
            "baseLink": "walk_base",
            "softLimitFactor": 0.9,
        }
    }
    lab["actions"] = [
        {
            "controller": "body",
            "scale": [round(0.25 * e / k, 6) for e, k in zip(EFFORT, KP)],
        }
    ]
    for c in lab["commands"]:
        p = c["params"]
        if c["kind"] == "twist_command":
            # walk_base's x is the fingers' flexion direction, so the hand walks along x as G1 does.
            p["linVelX"] = [-0.15, 0.3]
            p["linVelY"] = [-0.05, 0.05]
            p["angVelZ"] = [-0.5, 0.5]
            p["minNorm"] = WALK_THRESHOLD
            p["phasePeriodS"] = GAIT_PERIOD
            p.pop("linVelYGlobals", None)
            p["linVelXGlobals"] = ["twist_vx_lo", "twist_vx_hi"]
        if c["kind"] == "foot_contact":
            c["params"] = foot_contact(legs)
    for e in lab["events"]:
        p = e["params"]
        if "target" in p:
            p["target"] = p["target"].replace("bot/g1", "bot/sharpa")
        if e["name"] == "reset_base_position":
            p["distribution"] = ["uniform_box", [-0.05, -0.05], [0.05, 0.05]]
        if e["name"] == "push_robot":
            p["linear"] = [[-0.5 * SV * S, 0.5 * SV * S]] * 2 + [
                [-0.4 * SV * S, 0.4 * SV * S]
            ]
        if e["name"] == "foot_friction":
            p["target"] = (
                "bot/sharpa/links/{"
                + ",".join(n for f in legs for n in foot_links(f))
                + "}"
            )
        if e["name"] == "encoder_bias":
            p["target"] = "bot/sharpa/joints/{" + ",".join(JOINTS) + "}"
            p["distribution"][3] = len(JOINTS)
        if e["name"] == "base_com":
            p["distribution"] = ["uniform_box", [-0.005] * 3, [0.005] * 3]
    lab["terminations"].append(
        {
            "name": "nonfoot_contact",
            "feature": nonfoot_feature(legs),
            "compare": "Above",
            "thresholds": [round(1.0 * MASS_RATIO, 3)],
        }
    )
    for r in lab["rewards"]:
        p = r.get("params", {})
        if r["kind"] == "track_linear_velocity":
            p["std"] = round(0.5 * S * 1.5, 4)
        if r["kind"] == "variable_posture":
            p["stdStanding"] = [0.05] * len(JOINTS)
            p["stdWalking"] = per_joint(
                legs, {"MCP_FE": 0.5, "MCP_AA": 0.15, "PIP": 0.25, "DIP": 0.25}, 0.1
            )
            p["stdRunning"] = per_joint(
                legs, {"MCP_FE": 0.5, "MCP_AA": 0.25, "PIP": 0.4, "DIP": 0.4}, 0.15
            )
            p["walkingThreshold"] = WALK_THRESHOLD
            p["runningThreshold"] = 0.25
        if r["kind"] == "feet_gait":
            p["period"] = GAIT_PERIOD
        if r["kind"] == "feet_clearance":
            p["targetHeight"] = round(DIP_STANCE_HEIGHT + 0.1 * S, 4)
        if "commandThreshold" in p:
            p["commandThreshold"] = WALK_THRESHOLD
        if r["name"] == "self_collisions":
            p["feature"] = (
                f"substeps_above:{round(0.2 * MASS_RATIO, 3)}:links:*.contact_force_other_than.StaticPlane"
            )
    lab["curricula"] = [c for c in lab["curricula"] if c["global"] in VX_STAGES]
    for c in lab["curricula"]:
        for st in c["params"]["stages"]:
            st["weight"] = VX_STAGES[c["global"]][st["weight"]]
    lab["globals"] = [
        {"name": "twist_vx_lo", "default": -0.1, "eval": -0.1},
        {"name": "twist_vx_hi", "default": 0.15, "eval": 0.15},
    ]
    return lab


def eval_lab(v: str, train: dict, kind: str = "") -> dict:
    """``base`` on the train lab, plus one-foot contact commands and the Wuji walk's
    per-episode pass metrics."""
    legs = VARIANTS[v]["legs"]
    gait = next(r["params"] for r in train["rewards"] if r["kind"] == "feet_gait")
    suffix = {
        "": "",
        "abd02": ", finger abduction 0.2 N m",
        "full_range": ", full command range",
    }[kind]
    lab = {
        "base": f"sharpa_walk_{v}.superdex_lab",
        "metadata": {"name": f"Sharpa walk {v}, eval{suffix}",
                     "description": f"sharpa_walk_{v} with the per-episode pass metrics{suffix}; written by generate.py"},
        "commands": train["commands"]
        + [{"name": n, "kind": "foot_contact", "params": foot_contact([f])} for n, f in zip(("foot_a", "foot_b"), legs)],
        "metrics": [
            {"name": "walk/track_kernel_005", "kind": "track_linear_velocity", "reduce": "Mean",
             "params": {"command": "twist", "velocity": "walk_base.linear_velocity_from_base", "std": 0.05}},
            *({"name": f"walk/gait_{n}_sum", "kind": "feet_gait", "reduce": "Sum", "params": {**gait, "threshold": t}}
              for n, t in (("match", gait["threshold"]), ("stance_all", 1.01), ("swing_all", 0.0))),
            *({"name": f"walk/touchdowns_{x}", "kind": "feature", "reduce": "Sum", "params": {"feature": f"foot_{x}.first_contact"}}
              for x in ("a", "b")),
        ],
    }  # fmt: skip
    if kind == "abd02":
        lab["scene"] = f"sharpa_walk_{v}_abd02.superdex_scene"
    if kind == "full_range":
        lab["curricula"] = []
        lab["globals"] = [
            {"name": "twist_vx_lo", "default": -0.15, "eval": -0.15},
            {"name": "twist_vx_hi", "default": 0.3, "eval": 0.3},
        ]
    return lab


def _write(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")


def main() -> None:
    g1 = json.loads(
        (_G1 / "g1_velocity_flat_mjlab_full_collision.superdex_lab").read_text()
    )
    _WALK_DIR.mkdir(parents=True, exist_ok=True)
    _write(_WALK_DIR / "sharpa_wave_01_right_walk.superdex_bot", walk_bot())
    (_HERE / "scene").mkdir(exist_ok=True)
    # The scene names the ground plane by its path from a tasks/<task>/scene/ folder
    # (assets/prefabs/simple_shapes/plane), so the copy needs no ground plane beside it.
    shutil.copyfile(
        _G1 / "scene" / "g1_flat_full_collision.mochi_scene",
        _HERE / "scene" / "g1_flat_full_collision.mochi_scene",
    )
    shutil.copyfile(
        _G1 / "g1_velocity.superdex_task", _HERE / "sharpa_walk.superdex_task"
    )
    shutil.copyfile(
        _G1 / "g1_velocity_flat.ppo.superdex_learn",
        _HERE / "sharpa_walk.ppo.superdex_learn",
    )
    for v in VARIANTS:
        _write(_HERE / f"sharpa_walk_{v}.superdex_scene", scene(v))
        _write(
            _HERE / f"sharpa_walk_{v}_abd02.superdex_scene",
            scene(v, abduction_limit=0.2),
        )
        train = train_lab(v, g1)
        _write(_HERE / f"sharpa_walk_{v}.superdex_lab", train)
        for kind in ("", "abd02", "full_range"):
            _write(
                _HERE
                / f"sharpa_walk_{v}_eval{'_' + kind if kind else ''}.superdex_lab",
                eval_lab(v, train, kind),
            )


if __name__ == "__main__":
    main()
