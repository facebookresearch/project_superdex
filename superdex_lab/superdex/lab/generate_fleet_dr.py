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

"""Deterministic offline fleet DR generator for unified .superdex_scene / .superdex_bot families.

Replaces online runtime population reduction with an auditable, checked-in `.superdex_lab` DR
fragment (`events` using `randomize_field` + `dr` using `dr/robot/joint_encoder_offset`), paired
with a sidecar `.provenance.json` and `--check` CI drift verification.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import logging
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from superdex_robotics import bots

logger: logging.Logger = logging.getLogger(__name__)

GENERATOR_VERSION = "superdex_generate_fleet_dr/1.2"
_ROUND_DECIMALS = 6
_ABSTRACT_JOINT_SUBPATH_TO_DR: dict[
    str, tuple[str, Callable[[bots.BotJointPrefab], float | None]]
] = {
    "friction/viscous": ("joint_friction.viscous", lambda j: float(j.friction.viscous)),
    "friction/coulomb": ("joint_friction.coulomb", lambda j: float(j.friction.coulomb)),
    "friction/stictionExtra": (
        "joint_friction.stictionExtra",
        lambda j: float(j.friction.stiction_extra),
    ),
    "friction/stribeckVel": (
        "joint_friction.stribeckVel",
        lambda j: float(j.friction.stribeck_vel),
    ),
    "inertia": (
        "joint.armature",
        lambda j: None if j.inertia is None else float(j.inertia),
    ),
}
_NON_DR_ABSTRACT_JOINT_SUBPATHS: frozenset[str] = frozenset({"limitStiffness"})
_ABSTRACT_LINK_SUBPATH_TO_DR: dict[
    str, tuple[str, Callable[[bots.BotLinkPrefab], float | None]]
] = {
    "contact/coulombFrictionCoefficient": (
        "contact.coulombFrictionCoefficient",
        lambda link: float(link.contact.coulomb_friction_coefficient),
    ),
    "contact/penaltySmoothingHalfDistance": (
        "contact.penaltySmoothingHalfDistance",
        lambda link: float(link.contact.penalty_smoothing_half_distance),
    ),
    "contact/penaltyThresholdDefault": (
        "contact.penaltyThresholdDefault",
        lambda link: float(link.contact.penalty_threshold_default),
    ),
}


def _find_superdex_root(anchor: Path) -> Path | None:
    cur = anchor.resolve().parent
    while True:
        if (cur / ".superdex_root").exists():
            return cur
        if cur.parent == cur:
            return None
        cur = cur.parent


def _resolve_ref(ref: str, anchor_file: Path) -> Path:
    if ref.startswith("//"):
        root = _find_superdex_root(anchor_file)
        if root is None:
            raise ValueError(
                f"Cannot resolve '//' path '{ref}' from '{anchor_file}': no .superdex_root"
            )
        return (root / ref[2:]).resolve()
    p = Path(ref)
    if p.is_absolute():
        return p.resolve()
    return (anchor_file.resolve().parent / p).resolve()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_scene_chain_hashes(
    scene_path: Path,
    input_hashes: dict[Path, str],
    seen: set[Path] | None = None,
) -> None:
    """Record SHA-256 provenance hashes for a .superdex_scene file and its base chain."""
    resolved = scene_path.resolve()
    visited = set() if seen is None else seen
    if resolved in visited:
        return
    visited.add(resolved)
    input_hashes[resolved] = _sha256_file(resolved)
    raw = json.loads(resolved.read_text())
    base_ref = raw.get("base")
    if isinstance(base_ref, str) and base_ref:
        _collect_scene_chain_hashes(
            _resolve_ref(base_ref, resolved), input_hashes, visited
        )


def _extract_single_abstract_plant_param(
    path_str: str,
    bot_name: str,
    joints_by_name: dict[str, Any],
    links_by_name: dict[str, Any],
    joint_params: dict[str, dict[str, float]],
    link_params: dict[str, dict[str, float]],
) -> None:
    parts = [seg for seg in path_str.split("/") if seg]
    if len(parts) < 3:
        raise ValueError(
            f"Unsupported declared abstract path '{path_str}' on bot '{bot_name}'"
        )
    root_kind, elem_name = parts[0], parts[1]
    subpath = "/".join(parts[2:])
    if root_kind == "joints":
        table, table_name, elems, kind_label, out = (
            _ABSTRACT_JOINT_SUBPATH_TO_DR,
            "_ABSTRACT_JOINT_SUBPATH_TO_DR",
            joints_by_name,
            "joint",
            joint_params,
        )
    elif root_kind == "links":
        table, table_name, elems, kind_label, out = (
            _ABSTRACT_LINK_SUBPATH_TO_DR,
            "_ABSTRACT_LINK_SUBPATH_TO_DR",
            links_by_name,
            "link",
            link_params,
        )
    else:
        raise ValueError(
            f"Unsupported declared abstract root '{root_kind}' in '{path_str}' "
            f"on bot '{bot_name}'"
        )
    if root_kind == "joints" and subpath in _NON_DR_ABSTRACT_JOINT_SUBPATHS:
        elem = elems.get(elem_name)
        if elem is None:
            raise ValueError(
                f"Declared abstract path '{path_str}' names missing {kind_label} '{elem_name}' "
                f"on composed bot '{bot_name}'"
            )
        val = getattr(elem, "limit_stiffness", None)
        if val is None or not math.isfinite(float(val)):
            raise ValueError(
                f"Declared abstract path '{path_str}' resolved to missing/non-finite value "
                f"on composed bot '{bot_name}'"
            )
        out.setdefault(elem_name, {})[subpath] = float(val)
        return
    if subpath not in table:
        raise ValueError(
            f"Unmapped declared abstract {kind_label} subpath '{path_str}' on bot '{bot_name}'; "
            f"add it to {table_name}"
        )
    elem = elems.get(elem_name)
    if elem is None:
        raise ValueError(
            f"Declared abstract path '{path_str}' names missing {kind_label} '{elem_name}' "
            f"on composed bot '{bot_name}'"
        )
    _dr_field, getter = table[subpath]
    val = getter(elem)
    if val is None or not math.isfinite(float(val)):
        raise ValueError(
            f"Declared abstract path '{path_str}' resolved to missing/non-finite value "
            f"on composed bot '{bot_name}'"
        )
    out.setdefault(elem_name, {})[subpath] = float(val)


def _extract_declared_abstract_plant_params(
    entry: bots.BotEntry,
    scene_path: Path,
    input_hashes: dict[Path, str],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Compose a BotEntry via C++ ComposeBotEntry and read values at declared_abstract_paths."""
    scene_str = str(scene_path.resolve())
    for dep_file in bots.collect_bot_entry_files(entry, scene_str):
        dep_path = Path(dep_file).resolve()
        if dep_path.is_file():
            input_hashes[dep_path] = _sha256_file(dep_path)

    prefab, results = bots.compose_bot_entry(entry, scene_str)
    unresolved = getattr(results, "unresolved_abstract_paths", ())
    if unresolved:
        raise ValueError(
            f"bot '{entry.name}' in '{scene_path}' has unresolved abstract paths: "
            f"{list(unresolved)}"
        )
    joints_by_name = {
        str(prefab.joints[i].name): prefab.joints[i] for i in range(len(prefab.joints))
    }
    links_by_name = {
        str(prefab.links[i].name): prefab.links[i] for i in range(len(prefab.links))
    }
    joint_params: dict[str, dict[str, float]] = {}
    link_params: dict[str, dict[str, float]] = {}
    for abstract_path in results.declared_abstract_paths:
        _extract_single_abstract_plant_param(
            str(abstract_path),
            str(entry.name),
            joints_by_name,
            links_by_name,
            joint_params,
            link_params,
        )
    return joint_params, link_params


def _round_float(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError(f"Non-finite value in fleet DR reduction: {x!r}")
    r = round(xf, _ROUND_DECIMALS)
    return 0.0 if r == 0.0 else r


def _reduce_se3_poses(
    translations: list[np.ndarray], quats_xyzw: list[np.ndarray]
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Compute fleet per-axis [lo, hi] world-frame position & rotvec spread around fleet mean."""
    t_arr = np.stack(translations, axis=0)
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("Non-finite bot translation in fleet DR reduction")
    t_mean = t_arr.mean(axis=0)
    t_delta = t_arr - t_mean
    pos_lo = [_round_float(v) for v in t_delta.min(axis=0)]
    pos_hi = [_round_float(v) for v in t_delta.max(axis=0)]

    aligned = []
    ref: np.ndarray | None = None
    for q in quats_xyzw:
        norm = float(np.linalg.norm(q))
        if not np.all(np.isfinite(q)) or norm <= 1e-12:
            raise ValueError(
                "Non-finite or zero bot rotation quaternion in fleet DR reduction"
            )
        qn = q / norm
        if ref is None:
            ref = qn
        aligned.append(-qn if float(np.dot(qn, ref)) < 0.0 else qn)
    q_mean = np.mean(aligned, axis=0)
    q_mean = q_mean / np.linalg.norm(q_mean)
    r_mean = Rotation.from_quat(q_mean)
    # Match runtime DR (dr/fields.cpp: left-multiplied world-frame turn: R_sample = R_delta * R_mean).
    rotvecs = np.stack(
        [(Rotation.from_quat(q) * r_mean.inv()).as_rotvec() for q in aligned], axis=0
    )
    rot_lo = [_round_float(v) for v in rotvecs.min(axis=0)]
    rot_hi = [_round_float(v) for v in rotvecs.max(axis=0)]
    return pos_lo, pos_hi, rot_lo, rot_hi


def _rel_posix(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(path, base)).as_posix()
        except ValueError:
            return path.as_posix()


def generate_fleet_dr(  # noqa: C901
    serial_scenes: list[tuple[str, Path]],
    anchor_dir: Path | None = None,
    *,
    allow_single_serial: bool = False,
    out_resolved_inputs: list[Path] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate (lab_fragment_doc, provenance_doc) across a station family."""
    min_serials = 1 if allow_single_serial else 2
    if len(serial_scenes) < min_serials:
        raise ValueError(
            "generate_fleet_dr requires at least 2 serial scenes "
            "(pass --allow-single-serial only for an unreferenced single-serial placeholder; "
            "regenerate with N >= 2 serials before referencing from any lab)"
            if not allow_single_serial
            else "generate_fleet_dr requires at least 1 serial scene"
        )

    seen_serials: set[str] = set()
    seen_paths: set[Path] = set()
    for serial, sp in serial_scenes:
        if not serial or serial in seen_serials:
            raise ValueError(
                f"Duplicate or empty serial ID in fleet DR inputs: {serial!r}"
            )
        seen_serials.add(serial)
        resolved = sp.resolve()
        if resolved in seen_paths:
            raise ValueError(
                f"Duplicate resolved scene path across serials in fleet DR inputs: {resolved}"
            )
        seen_paths.add(resolved)

    ordered = sorted(serial_scenes, key=lambda kv: kv[0])
    input_hashes: dict[Path, str] = {}

    bot_poses: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    bot_encoders: dict[str, dict[str, list[float]]] = {}
    bot_joints: dict[str, dict[str, dict[str, list[float]]]] = {}
    bot_links: dict[str, dict[str, dict[str, list[float]]]] = {}
    bot_non_dr_joints: dict[str, dict[str, dict[str, list[float]]]] = {}

    for serial, scene_path in ordered:
        _collect_scene_chain_hashes(scene_path, input_hashes)
        scene, scene_unresolved = bots.compose_bot_scene_prefab(
            str(scene_path.resolve())
        )
        if scene_unresolved:
            raise ValueError(
                f"scene '{scene_path}' has unresolved abstract paths: {list(scene_unresolved)}"
            )
        seen_bots_in_serial: set[str] = set()
        for i in range(len(scene.bots)):
            entry = scene.bots[i]
            bname = str(entry.name)
            if not bname:
                continue
            if bname in seen_bots_in_serial:
                raise ValueError(
                    f"duplicate bot '{bname}' inside serial '{serial}' ({scene_path})"
                )
            seen_bots_in_serial.add(bname)
            pfb = entry.parent_from_bot
            t = np.asarray(pfb.translation, dtype=np.float64)
            q = np.asarray(pfb.rotation, dtype=np.float64)
            if (
                t.shape != (3,)
                or q.shape != (4,)
                or not np.all(np.isfinite(t))
                or not np.all(np.isfinite(q))
                or float(np.linalg.norm(q)) <= 1e-6
            ):
                raise ValueError(
                    f"non-finite or degenerate pose on bot '{bname}' in serial '{serial}'"
                )
            ts, qs = bot_poses.setdefault(bname, ([], []))
            ts.append(t)
            qs.append(q)

            enc = entry.encoder_zero_offsets
            seen_enc_joints: set[str] = set()
            for ei in range(len(enc)):
                item = enc[ei]
                jn = str(item.joint).strip() if item.joint else ""
                if not jn:
                    raise ValueError(
                        f"empty joint name in encoderZeroOffsets for bot '{bname}' in serial '{serial}'"
                    )
                if jn in seen_enc_joints:
                    raise ValueError(
                        f"duplicate encoderZeroOffsets entry for bot '{bname}' joint '{jn}' "
                        f"in serial '{serial}'"
                    )
                seen_enc_joints.add(jn)
                ev = float(item.value)
                if not math.isfinite(ev):
                    raise ValueError(
                        f"non-finite encoderZeroOffsets value {item.value!r} for bot '{bname}' "
                        f"joint '{jn}' in serial '{serial}'"
                    )
                bot_encoders.setdefault(bname, {}).setdefault(jn, []).append(ev)

            if entry.path:
                jmap, lmap = _extract_declared_abstract_plant_params(
                    entry, scene_path, input_hashes
                )
                for jn, kv in jmap.items():
                    for k, v in kv.items():
                        fv = float(v)
                        if not math.isfinite(fv):
                            raise ValueError(
                                f"non-finite abstract joint param '{k}'={v!r} on bot '{bname}' "
                                f"joint '{jn}' in serial '{serial}'"
                            )
                        if k in _NON_DR_ABSTRACT_JOINT_SUBPATHS:
                            bot_non_dr_joints.setdefault(bname, {}).setdefault(
                                jn, {}
                            ).setdefault(k, []).append(fv)
                        else:
                            bot_joints.setdefault(bname, {}).setdefault(
                                jn, {}
                            ).setdefault(k, []).append(fv)
                for ln, kv in lmap.items():
                    for k, v in kv.items():
                        fv = float(v)
                        if not math.isfinite(fv):
                            raise ValueError(
                                f"non-finite abstract link param '{k}'={v!r} on bot '{bname}' "
                                f"link '{ln}' in serial '{serial}'"
                            )
                        bot_links.setdefault(bname, {}).setdefault(ln, {}).setdefault(
                            k, []
                        ).append(fv)

    total_serials = len(ordered)
    for bname, jdict in bot_non_dr_joints.items():
        for jn, kdict in jdict.items():
            for k, vals in kdict.items():
                if len(vals) != total_serials:
                    raise ValueError(
                        f"non-DR abstract joint param '{k}' on bot '{bname}' joint '{jn}' "
                        f"present on {len(vals)}/{total_serials} serials"
                    )
                if len(vals) >= 2 and abs(max(vals) - min(vals)) > 1e-9:
                    raise ValueError(
                        f"non-DR abstract joint param '{k}' on bot '{bname}' joint '{jn}' varies "
                        f"across serials ({min(vals)}..{max(vals)}); add a DR mapping or keep constant"
                    )

    events: list[dict[str, Any]] = []
    dr_entries: list[dict[str, Any]] = []
    for bname in sorted(bot_poses):
        ts, qs = bot_poses[bname]
        if len(ts) != total_serials:
            raise ValueError(
                f"bot {bname!r} present on {len(ts)}/{total_serials} serials; "
                "every serial scene must declare the same fleet bots"
            )
        if len(ts) >= 2:
            pos_lo, pos_hi, rot_lo, rot_hi = _reduce_se3_poses(ts, qs)
            for suffix, field, lo, hi in (
                ("root_position", "bot.root_position", pos_lo, pos_hi),
                ("root_rotation", "bot.root_rotation", rot_lo, rot_hi),
            ):
                if any(abs(high - low) > 1e-9 for low, high in zip(lo, hi)):
                    events.append(
                        {
                            "name": f"dr/fleet/{bname}/{suffix}",
                            "kind": "randomize_field",
                            "params": {
                                "temporal": "reset",
                                "field": field,
                                "target": f"bot/{bname}",
                                "operation": "add",
                                "distribution": ["uniform_box", lo, hi],
                            },
                        }
                    )

    for bname in sorted(bot_encoders):
        n_serials = len(bot_poses[bname][0]) if bname in bot_poses else 0
        for jn in sorted(bot_encoders[bname]):
            vals = list(bot_encoders[bname][jn])
            # Omitted encoderZeroOffsets entries mean 0.0 on those serials.
            if n_serials > len(vals):
                vals.extend([0.0] * (n_serials - len(vals)))
            if len(vals) < 2:
                continue
            lo, hi = _round_float(min(vals)), _round_float(max(vals))
            if abs(hi - lo) > 1e-9:
                dr_entries.append(
                    {
                        "key": "dr/robot/joint_encoder_offset",
                        "temporal": "reset",
                        "target": f"bot/{bname}/joints/{jn}",
                        "distribution": ["uniform", lo, hi],
                    }
                )

    for bucket, subpath_map, singular, plural in (
        (bot_joints, _ABSTRACT_JOINT_SUBPATH_TO_DR, "joint", "joints"),
        (bot_links, _ABSTRACT_LINK_SUBPATH_TO_DR, "link", "links"),
    ):
        for bname in sorted(bucket):
            n_serials = len(bot_poses[bname][0]) if bname in bot_poses else 0
            for entity_name in sorted(bucket[bname]):
                for subkey in sorted(bucket[bname][entity_name]):
                    dr_field, _getter = subpath_map[subkey]
                    vals = bucket[bname][entity_name][subkey]
                    if n_serials >= 2 and 0 < len(vals) < n_serials:
                        raise ValueError(
                            f"bot '{bname}' {singular} '{entity_name}' abstract param '{subkey}' "
                            f"present on {len(vals)}/{n_serials} serials"
                        )
                    if len(vals) < 2:
                        continue
                    lo, hi = _round_float(min(vals)), _round_float(max(vals))
                    if abs(hi - lo) > 1e-9:
                        events.append(
                            {
                                "name": f"dr/fleet/{bname}/{singular}/{entity_name}/{subkey.replace('/', '_')}",
                                "kind": "randomize_field",
                                "params": {
                                    "temporal": "startup",
                                    "field": dr_field,
                                    "target": f"bot/{bname}/{plural}/{entity_name}",
                                    "operation": "abs",
                                    "distribution": ["uniform", lo, hi],
                                },
                            }
                        )

    base = (
        anchor_dir.resolve()
        if anchor_dir is not None
        else ordered[0][1].resolve().parent
    )
    if out_resolved_inputs is not None:
        out_resolved_inputs.extend(sorted(input_hashes.keys()))
    rel_hashes: dict[str, str] = {
        _rel_posix(p, base): f"sha256:{input_hashes[p]}" for p in sorted(input_hashes)
    }

    lab_fragment: dict[str, Any] = {}
    if dr_entries:
        lab_fragment["dr"] = dr_entries
    if events:
        lab_fragment["events"] = events
    provenance: dict[str, Any] = {
        "generatorVersion": GENERATOR_VERSION,
        "serials": [s for s, _ in ordered],
        "serialScenes": {s: _rel_posix(p.resolve(), base) for s, p in ordered},
        "inputHashes": rel_hashes,
    }
    if len(ordered) == 1:
        provenance["singleSerialPlaceholder"] = True
        provenance["note"] = (
            "Single-serial placeholder; regenerate with N >= 2 calibrated serials "
            "before referencing from any lab."
        )
    return lab_fragment, provenance


def serialize_json(doc: dict[str, Any]) -> str:
    return json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n"


def provenance_path_for(out_path: Path) -> Path:
    return out_path.with_name(out_path.name + ".provenance.json")


def _load_serial_scenes(
    manifest_path: Path | None, scenes: list[Path]
) -> list[tuple[str, Path]]:
    if manifest_path is not None and scenes:
        raise ValueError("pass either --manifest or --scenes, not both")
    if manifest_path is not None:
        m = json.loads(manifest_path.read_text())
        entries = m.get("stations") or m.get("serials") or {}
        if isinstance(entries, dict):
            return [
                (str(serial), _resolve_ref(str(rel), manifest_path))
                for serial, rel in sorted(entries.items())
            ]
        raise ValueError(
            "manifest must contain a 'stations' or 'serials' object mapping serial -> scene path"
        )
    stems = [p.stem for p in scenes]
    if len(set(stems)) == len(stems):
        return [(p.stem, p) for p in scenes]
    # Disambiguate colliding basenames from distinct directories while still rejecting duplicate
    # resolved paths inside generate_fleet_dr.
    return [(f"{p.resolve().parent.name}/{p.stem}", p) for p in scenes]


def _check_file(path: Path, expected: str) -> bool:
    if not path.is_file():
        logger.error("Fleet DR output not found for --check: %s", path)
        return False
    actual_bytes = path.read_bytes()
    expected_bytes = expected.encode("utf-8")
    if actual_bytes != expected_bytes:
        actual = actual_bytes.decode("utf-8", errors="replace")
        diff = "".join(
            difflib.unified_diff(
                actual.splitlines(keepends=True),
                expected.splitlines(keepends=True),
                fromfile=str(path),
                tofile=f"{path} (expected)",
            )
        )
        logger.error("Fleet DR output is out of date:\n%s", diff)
        return False
    return True


def run_cli(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Deterministically generate an offline fleet DR .superdex_lab fragment."
    )
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Station family manifest.json."
    )
    parser.add_argument(
        "--scenes",
        type=Path,
        nargs="*",
        default=[],
        help="Explicit .superdex_scene paths.",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Output fleet DR .superdex_lab path."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify --out and its sidecar .provenance.json match regeneration byte-for-byte.",
    )
    parser.add_argument(
        "--allow-single-serial",
        action="store_true",
        help=(
            "Allow a single serial scene to emit an unreferenced placeholder fragment "
            "(labs must not consume fleet DR until regenerated with N >= 2 serials)."
        ),
    )
    args = parser.parse_args(argv)

    serial_scenes = _load_serial_scenes(args.manifest, list(args.scenes))
    anchor = args.manifest.parent if args.manifest is not None else None
    resolved_inputs: list[Path] = [inp.resolve() for _, inp in serial_scenes]
    if args.manifest is not None:
        resolved_inputs.append(args.manifest.resolve())
    lab_doc, prov_doc = generate_fleet_dr(
        serial_scenes,
        anchor_dir=anchor,
        allow_single_serial=args.allow_single_serial,
        out_resolved_inputs=resolved_inputs,
    )
    expected_lab = serialize_json(lab_doc)
    expected_prov = serialize_json(prov_doc)
    prov_path = provenance_path_for(args.out)

    def _same_path(a: Path, b: Path) -> bool:
        if a.resolve() == b.resolve():
            return True
        if a.exists() and b.exists():
            try:
                return a.samefile(b)
            except OSError:
                return False
        return False

    if _same_path(args.out, prov_path):
        raise ValueError(
            f"Output path ({args.out}) must not alias provenance path ({prov_path})"
        )
    for inp in resolved_inputs:
        if _same_path(args.out, inp) or _same_path(prov_path, inp):
            raise ValueError(
                f"Output path ({args.out} / {prov_path}) must not alias resolved input '{inp}'"
            )

    if args.check:
        ok = _check_file(args.out, expected_lab) and _check_file(
            prov_path, expected_prov
        )
        return 0 if ok else 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(expected_lab)
    prov_path.write_text(expected_prov)
    logger.info(
        "Wrote %s (%d events, %d dr entries across %d serials)",
        args.out,
        len(lab_doc.get("events", [])),
        len(lab_doc.get("dr", [])),
        len(serial_scenes),
    )
    return 0


def main(argv: list[str] | None = None) -> None:
    raise SystemExit(run_cli(argv))
