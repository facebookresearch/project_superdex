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

"""Bundle SuperDex scenes for superdex-embed.js: a folder to host, or one self-contained page.

A scene is a `.superdex_tuner` file or prefab path under the assets folder, which brings the files
it references, a scene built into the runtime from the examples (examples/built_in_scenes.json),
a replay bundle (replay/README.md) given with --replay NAME=FOLDER, as the scene replay/NAME, or a
SuperDex Lab file played live by its policy, given with --lab SPEC, as the scene of the lab file. SPEC
is a JSON file {"lab": <the lab file, under the assets>, "variant": <its variant, such as play>,
"policy": <a .superdex_policy file>, "files": <a file of the paths `superdex_lab_cli files
--lab LAB --variant VARIANT` prints>, "source": <where the policy comes from, e.g. its training run
and checkpoint, for the credits>, optionally "scene": <override --scene for this lab>}, its paths
relative to it. File scenes and live labs default to the Research Pavilion when available. Use
--scene none for a bare render or pass an asset-relative GLB path. A page can hide
the packed room with scene="none". Playing labs needs a runtime built with SuperDex Lab (the Buck viewer).

  bundle: index.json, superdex-embed.js, the runtime, the asset packs and posters, to host anywhere:
    pack_embeds.py bundle --runtime <viewer output dir> --out <dir> [--site <dir>] [--public] [SCENE ...]
  page: an HTML page with superdex-embed.js and its bundle inlined, for hosts that serve a
  single file:
    pack_embeds.py page --runtime <viewer output dir> <page.html> <out.html> [SCENE ...]

Pages name their scenes in <meta name="superdex-scenes" content="SCENE ...">. A site is a folder of
pages with an optional scenes.json: settings for its file scenes (label, alt text, poster, camera,
looping, variants), which `bundle --site` reads, and `page` reads beside its page. A pack holds the
files one asset folder (the nearest folder with a LICENSE) contributes, with its credits; scenes
share packs. A replay's render models and skins go as the asset files they were exported from, in
those folders' packs, so that replays of one robot share its pack; its manifest, samples and any
other files go in a pack of its own. A lab's files go in their folders' packs too, and its policy in
a pack of its own. With --public, files under internal/ or experimental/ folders are refused, and
so are replays. A lab spec's policy file may come from outside the assets folder.
--runtime-url points the bundle at a hosted runtime instead of copying one, e.g.
https://projectsuperdex.com/embed/v1/ for scenes of your own assets. --bin-url names the .bin files
(the runtime's WebAssembly and the packs, the bundle's large files) by their URL on a host of their
own, such as a CDN, so a site can serve index.json, the scripts and the posters itself.
"""

import argparse
import base64
import filecmp
import gzip
import hashlib
import json
import os
import posixpath
import re
import shutil
import struct

_HERE = os.path.dirname(os.path.abspath(__file__))
_SUPERDEX_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))
_BUILT_IN_SCENES = os.path.join(_HERE, "..", "examples", "built_in_scenes.json")
_SETTINGS = "scenes.json"
_SETTINGS_KEYS = (
    "label",
    "alt",
    "poster",
    "posterTime",
    "camera",
    "loop",
    "variants",
    "scene",
    "rate",
)
_SCRIPT = os.path.join(_HERE, "superdex-embed.js")
_SOURCE_URL = "https://github.com/facebookresearch/project_superdex/tree/main/"
# Studio's environment light, in every bundle's base pack.
_IBL_FOLDER = os.path.join(_SUPERDEX_ROOT, "superdex_studio", "assets", "ibl")
_IBL = ("studio_small_08_1k.hdr", "/assets/ibl/studio_small_08_1k.hdr")
_TUNER_EXTENSION = ".superdex_tuner"
# Files that reference other files by "./" paths, or from their assets root (see _referenced_files).
_JSON_EXTENSIONS = (
    _TUNER_EXTENSION,
    ".superdex_prefab",
    ".mochi_prefab",
    ".mochi_scene",
)
# Files that reference other files as superdex_robotics resolves them: "//..." from the folder of
# the nearest .superdex_root, "@tag/..." through that marker's tags, anything else from their own
# folder.
_BOT_EXTENSIONS = (
    ".superdex_scene",
    ".superdex_bot",
    ".superdex_ik",
    ".superdex_controller",
    ".superdex_sensor",
)
_PREFAB_EXTENSIONS = (".superdex_prefab", ".mochi_prefab")
# The files the runtime loads as scenes (TunerScene::Load).
_SCENE_EXTENSIONS = (
    ".superdex_tuner",
    ".superdex_scene",
    ".mochi_scene",
) + _PREFAB_EXTENSIONS
_PRIVATE_FOLDERS = ("internal", "experimental")
_REPLAY_FORMAT = "superdex.replay.bundle/0"
_REPLAY_SCENE = "replay/"
# Where replays go in the runtime's file system: a folder per replay.
_REPLAY_ROOT = "/assets/replay/"
# A replay bundle's sample files (bundle.h kTimesFile, kPosesFile), beside its manifest and assets.
_REPLAY_SAMPLES = ("times.f64", "poses.f32")
# A lab's policy pack: its key's prefix before the lab's scene, and where its policy goes in the
# runtime's file system.
_POLICY_PACK = "policy/"
# Named backgrounds: GLB and anchor ("scene" centers it under the scene, "origin" does not move it).
_DEFAULT_BACKDROP = "research_pavilion"
_BACKDROPS = {
    _DEFAULT_BACKDROP: (
        "backgrounds/research_pavilion/render/research_pavilion.glb",
        "scene",
    ),
    "research_pavilion_large": (
        "backgrounds/research_pavilion/render/research_pavilion_large.glb",
        "origin",
    ),
}
_POLICY_ROOT = "/assets/policies/"
_LICENSE_NAMES = (
    ("Attribution 4.0 International", "CC BY 4.0"),
    ("CC0 1.0 Universal", "CC0 1.0"),
    ("Apache License", "Apache 2.0"),
    ("MIT License", "MIT"),
)


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def _gzip(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=9, mtime=0)


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    if isinstance(value, dict):
        return [s for item in value.values() for s in _strings(item)]
    return []


def _lab_playback(scene: str, spec: dict[str, object]) -> dict[str, object]:
    """The live-playback options of a lab spec, checked: none change the lab or its policy."""
    playback: dict[str, object] = {}
    for flag in ("recordContacts", "selfContacts"):
        if flag in spec:
            if not isinstance(spec[flag], bool):
                raise SystemExit(f"{scene}: {flag} must be a boolean")
            playback[flag] = spec[flag]
    if "physicsRates" in spec:
        rates = spec["physicsRates"]
        if (
            not isinstance(rates, list)
            or not rates
            or not all(type(hz) is int and 1 <= hz <= 10_000 for hz in rates)
        ):
            raise SystemExit(
                f"{scene}: physicsRates needs integer rates in 1..10000 Hz"
            )
        playback["physicsRates"] = rates
    if "failureHoldS" in spec:
        holds = spec["failureHoldS"]
        if not isinstance(holds, dict) or not all(
            name and type(seconds) in (int, float) and 0 < seconds <= 60
            for name, seconds in holds.items()
        ):
            raise SystemExit(
                f"{scene}: failureHoldS maps failure names to seconds in (0, 60]"
            )
        playback["failureHoldS"] = holds
    return playback


class Packer:
    def __init__(
        self,
        assets: str,
        public: bool,
        ibl_folder: str = _IBL_FOLDER,
        built_in: dict[str, dict[str, object]] | None = None,
        site: str | None = None,
        replays: dict[str, str] | None = None,
        labs: list[str] | None = None,
        scene: str = "auto",
    ) -> None:
        self.default_scene = scene
        self.assets = os.path.abspath(assets)
        self.public = public
        self.ibl_folder = ibl_folder
        # Built-in scene name -> {"title": ..., "files": [asset folders and files it reads]}.
        self.built_in = built_in or {}
        # The site folder, and its settings for file scenes: scene id -> settings.
        self.site = os.path.abspath(site) if site else None
        # Replay name -> bundle folder.
        self.replays = replays or {}
        # Lab scene id -> its --lab spec; each lab policy pack's source and policy, for its credits.
        self.labs = self._lab_specs(labs or [])
        self.policies: dict[str, tuple[str, str]] = {}
        self.settings = self._load_settings()
        # Scene id -> index entry; pack key -> {destination: source file or its bytes}.
        self.scenes: dict[str, dict[str, object]] = {}
        self.pack_files: dict[str, dict[str, str | bytes]] = {"base": {}}
        self.backgrounds: dict[str, str] = {}
        self.posters: dict[str, str] = {}
        self.pack_files["base"][_IBL[1]] = os.path.join(ibl_folder, _IBL[0])

    # -- Scenes -----------------------------------------------------------------------------

    def add(self, scene: str) -> None:
        """Adds a built-in scene, or a tuner file or prefab by its path under the assets."""
        if scene in self.built_in:
            self._add_built_in(scene)
            return
        if (
            scene.startswith(_REPLAY_SCENE)
            and scene[len(_REPLAY_SCENE) :] in self.replays
        ):
            self._add_replay(scene)
            return
        if scene in self.labs:
            self._add_lab(scene)
            return
        path = os.path.normpath(os.path.join(self.assets, scene))
        if os.path.commonpath([path, self.assets]) != self.assets or not os.path.isfile(
            path
        ):
            raise SystemExit(
                f"{scene}: not a built-in scene or a file under {self.assets}"
            )
        self._add_file(path)

    def _load_settings(self) -> dict[str, dict[str, object]]:
        if not self.site or not os.path.isfile(os.path.join(self.site, _SETTINGS)):
            return {}
        path = os.path.join(self.site, _SETTINGS)
        settings = self._json(path)
        for scene, entry in settings.items():
            if scene in self.built_in:
                raise SystemExit(f"{path}: {scene} is built in; settings are for files")
            unknown = sorted(set(entry) - set(_SETTINGS_KEYS))
            if unknown:
                raise SystemExit(f"{path}: {scene}: unknown settings {unknown}")
        return settings

    def _add_built_in(self, scene: str) -> None:
        title, sources = self.built_in[scene]["title"], self.built_in[scene]["files"]
        found: set[str] = set()
        for source in (os.path.join(self.assets, s) for s in sources):
            if os.path.isfile(source):
                found.add(self._superdex_root(source))
                self._referenced_files(source, found)
            else:
                found.update(self._walk(source))
        keys = {self._add_asset(file) for file in sorted(found)}
        self.scenes[scene] = {"title": title, "builtIn": True, "packs": sorted(keys)}

    def _add_file(self, path: str) -> None:
        scene = self._id(path)
        if scene in self.scenes:
            return
        if not path.endswith(_SCENE_EXTENSIONS):
            raise SystemExit(
                f"{scene}: not a tuner file, prefab or SuperDex scene"
                f" ({', '.join(_SCENE_EXTENSIONS)})"
            )
        found = {self._superdex_root(path)}
        self._referenced_files(path, found)
        keys = {self._add_asset(file) for file in found}
        entry: dict[str, object] = {"title": self._title(path)}
        self._add_room(scene, entry, keys)
        entry["packs"] = sorted(keys)
        self.scenes[scene] = entry
        if scene in self.settings:
            self._apply_settings(scene, entry)

    def _apply_settings(self, scene: str, entry: dict[str, object]) -> None:
        """Puts the site's settings for `scene` in its index entry, and adds its variants."""
        settings = self.settings[scene]
        variants = []
        for variant in settings.get("variants", []):
            label = self.settings.get(variant, {}).get("label")
            if not label:
                raise SystemExit(
                    f"{_SETTINGS}: {scene}: its variant {variant} needs settings with a label"
                )
            variants.append({"label": label, "src": variant})
            self.add(variant)
        entry["view"] = {
            "label": settings.get("label", ""),
            "alt": settings.get("alt", ""),
            "loop": settings.get("loop", False),
            "variants": variants,
        }
        if "replay" in entry and "scene" in settings:
            if settings["scene"] not in ("auto", "none"):
                raise SystemExit(f"{scene}: a replay only supports scene auto or none")
            entry["view"]["scene"] = settings["scene"]
        if "rate" in settings:
            rate = settings["rate"]
            if (
                "lab" in entry
                or "replay" in entry
                or type(rate) not in (int, float)
                or rate < 60
            ):
                raise SystemExit(
                    f"{scene}: rate is a file scene's physics rate, at least 60 Hz"
                )
            entry["view"]["rate"] = rate
        if "camera" in settings:
            entry["camera"] = settings["camera"]
        if settings.get("poster"):
            poster = os.path.normpath(os.path.join(self.site, settings["poster"]))
            if os.path.commonpath(
                [poster, self.site]
            ) != self.site or not os.path.isfile(poster):
                raise SystemExit(
                    f"{_SETTINGS}: {scene}: its poster {settings['poster']} is not a file in {self.site}"
                )
            with open(poster, "rb") as f:
                data = f.read()
            name = f"posters/{_hash(data)}{os.path.splitext(poster)[1]}"
            self.posters[name] = poster
            entry["poster"] = name

    # -- Replays -----------------------------------------------------------------------------

    def _add_replay(self, scene: str) -> None:
        """Adds a replay bundle: its render models and skins as the asset files they are, in their
        asset folders' packs, and its manifest, samples and other files in a pack of its own.
        """
        if scene in self.scenes:
            return
        name = scene[len(_REPLAY_SCENE) :]
        folder = os.path.abspath(self.replays[name])
        manifest = self._json(os.path.join(folder, "manifest.json"))
        if manifest.get("format") != _REPLAY_FORMAT:
            raise SystemExit(f"{folder}: not a {_REPLAY_FORMAT} bundle")
        # A replay's own files (its samples, collision meshes, a model changed since its export) come
        # from a recording, not the assets folder, so the public checks (licenses, no internal or
        # experimental files) cannot vouch for them.
        if self.public:
            raise SystemExit(f"{scene}: replays cannot go in a public bundle")
        destination = _REPLAY_ROOT + name + "/"
        files: dict[str, str | bytes] = {}
        keys = {scene, "base"}
        for body in manifest["bodies"]:
            visual = body.get("visual", {})
            if visual.get("asset"):
                key, packed = self._replay_asset(folder, destination, visual, files)
                if key:
                    keys.add(key)
                visual["asset"] = posixpath.relpath(packed, destination)
            skin = body.get("collisionSkin", {})
            for collision in (body.get("collision"), skin.get("asset")):
                if collision:
                    self._replay_asset(folder, destination, {"asset": collision}, files)
        for file in _REPLAY_SAMPLES:
            files[file] = os.path.join(folder, file)
        files["manifest.json"] = json.dumps(manifest, indent=1, sort_keys=True).encode()
        self.pack_files.setdefault(scene, {}).update(
            {destination + file: data for file, data in files.items()}
        )
        entry: dict[str, object] = {
            "title": name,
            "replay": destination + "manifest.json",
            "packs": sorted(keys),
            "duration": manifest["duration"],
        }
        self.scenes[scene] = entry
        if scene in self.settings:
            self._apply_settings(scene, entry)

    # -- Labs -----------------------------------------------------------------------------

    def _lab_specs(self, paths: list[str]) -> dict[str, dict[str, str]]:
        """Each --lab spec by its lab's scene id, its policy and file list as absolute paths."""
        specs: dict[str, dict[str, str]] = {}
        for path in paths:
            spec = self._json(path)
            missing = [
                k
                for k in ("lab", "variant", "policy", "files", "source")
                if not isinstance(spec.get(k), str) or not spec[k].strip()
            ]
            if missing:
                raise SystemExit(f"{path}: needs {', '.join(missing)}")
            lab = self._asset_file(
                os.path.normpath(os.path.join(self.assets, spec["lab"]))
            )
            if not lab:
                raise SystemExit(
                    f"{path}: {spec['lab']} is not a file under {self.assets}"
                )
            if self._id(lab) in specs:
                raise SystemExit(f"{path}: another --lab spec has {spec['lab']}")
            folder = os.path.dirname(os.path.abspath(path))
            spec["policy"] = os.path.normpath(os.path.join(folder, spec["policy"]))
            spec["files"] = os.path.normpath(os.path.join(folder, spec["files"]))
            for key in ("policy", "files"):
                if not os.path.isfile(spec[key]):
                    raise SystemExit(f"{path}: no {key} {spec[key]}")
            specs[self._id(lab)] = spec
        return specs

    def _add_lab(self, scene: str) -> None:
        """Adds a lab played by its policy: the files its env reads, in their asset folders' packs,
        and its policy in a pack of its own, whose credits name the policy's source."""
        if scene in self.scenes:
            return
        spec = self.labs[scene]
        folder = os.path.dirname(spec["files"])
        with open(spec["files"], encoding="utf-8") as f:
            files = [
                os.path.normpath(os.path.join(folder, line.strip()))
                for line in f
                if line.strip()
            ]
        if os.path.normpath(os.path.join(self.assets, scene)) not in files:
            raise SystemExit(
                f"{spec['files']}: no {scene}: not superdex_lab_cli files' list for it"
            )
        keys = {"base"}
        for file in files:
            if not self._asset_file(file):
                raise SystemExit(
                    f"{spec['files']}: {file} is not a file under {self.assets}"
                )
            keys.add(self._add_asset(file))
        policy = spec["policy"]
        # Released checkpoints stay outside the repo, but never come from a private folder,
        # also through a symlink: check the path given and the file it resolves to, and pack that.
        if self.public:
            target = os.path.realpath(policy)
            for path in (policy, target):
                if self._under_assets(path):
                    self._check_public(path)
                elif set(os.path.normpath(path).split(os.sep)) & set(_PRIVATE_FOLDERS):
                    raise SystemExit(f"{scene}: {policy} cannot go in a public bundle")
            policy = target
        key = _POLICY_PACK + scene
        destination = _POLICY_ROOT + posixpath.splitext(scene)[0] + ".superdex_policy"
        self.pack_files[key] = {destination: policy}
        self.policies[key] = (spec["source"], policy)
        keys.add(key)
        entry: dict[str, object] = {
            "title": self._title(os.path.join(self.assets, scene)),
            "lab": {"policy": destination, "variant": spec["variant"]},
        }
        entry["lab"].update(_lab_playback(scene, spec))
        self._add_room(scene, entry, keys)
        entry["packs"] = sorted(keys)
        self.scenes[scene] = entry
        if scene in self.settings:
            self._apply_settings(scene, entry)

    def _add_room(self, scene: str, entry: dict[str, object], keys: set[str]) -> None:
        spec = self.labs.get(scene, {})
        room = self.settings.get(scene, {}).get(
            "scene", spec.get("scene", self.default_scene)
        )
        if room == "none":
            return
        if not isinstance(room, str) or not room:
            raise SystemExit(f"{scene}: expected a background name or GLB path")
        name = _DEFAULT_BACKDROP if room == "auto" else room
        relative, anchor = _BACKDROPS.get(name, (name, "origin"))
        if (
            not relative.endswith(".glb")
            or os.path.isabs(relative)
            or ".." in relative.split("/")
        ):
            raise SystemExit(f"{scene}: invalid background {room}")
        path = os.path.realpath(os.path.join(self.assets, relative))
        if not self._asset_file(path):
            if room == "auto":
                return
            raise SystemExit(f"{scene}: missing background {relative}")
        self._check_public(path)
        relative = self._id(path)
        key = "backgrounds/" + (
            name if name in _BACKDROPS else _hash(relative.encode())
        )
        destination = "/assets/" + relative
        self.pack_files[key] = {destination: path}
        self.backgrounds[key] = self._pack_key(path)
        keys.add(key)
        entry["background"] = key
        entry["backdrop"] = destination
        entry["backdropAnchor"] = anchor

    def _replay_asset(
        self,
        folder: str,
        destination: str,
        visual: dict[str, object],
        files: dict[str, str | bytes],
    ) -> tuple[str | None, str]:
        """Where a body's file goes, and its pack (None: the replay's own): the asset file it was
        exported from, if it is unchanged, else the bundle's copy beside the manifest.
        """
        asset = visual["asset"]
        path = os.path.normpath(os.path.join(folder, asset))
        if os.path.commonpath([path, folder]) != folder or not os.path.isfile(path):
            raise SystemExit(f"{folder}: its asset {asset} is not a file in it")
        source = self._source_file(visual.get("source"))
        if source and filecmp.cmp(source, path, shallow=False):
            return self._add_asset(source), "/assets/" + self._id(source)
        files[asset] = path
        return None, destination + asset

    def _source_file(self, source: object) -> str | None:
        """The assets' file a replay's asset was exported from, if it is one. Its path is relative
        to the SuperDex folder, the assets folder's parent ("assets/...")."""
        if not isinstance(source, str) or not source:
            return None
        file = os.path.normpath(os.path.join(os.path.dirname(self.assets), source))
        inside = os.path.commonpath([file, self.assets]) == self.assets
        return file if inside and os.path.isfile(file) else None

    def _title(self, path: str) -> str:
        """The heading of the asset folder's README without "Prefab" or "Asset", else its name."""
        folder = os.path.join(self.assets, self._pack_key(path))
        heading = _readme_heading(folder)
        if heading:
            return re.sub(r"\s+(Prefab|Asset|Description)$", "", heading)
        relative = os.path.relpath(path, self.assets).split(os.sep)
        name = relative[1] if len(relative) > 2 else os.path.splitext(relative[-1])[0]
        return name.replace("_", " ").capitalize()

    # -- Files ------------------------------------------------------------------------------

    def _id(self, path: str) -> str:
        return os.path.relpath(path, self.assets).replace(os.sep, "/")

    def _json(self, path: str) -> dict[str, object]:
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _resolve(self, referrer: str, reference: str) -> str:
        if not reference.startswith("./"):
            raise SystemExit(f"{referrer}: {reference} is not a ./ path")
        file = os.path.normpath(os.path.join(os.path.dirname(referrer), reference))
        if os.path.commonpath([file, self.assets]) != self.assets or not os.path.isfile(
            file
        ):
            raise SystemExit(
                f"{referrer}: {reference} is not a file under {self.assets}"
            )
        return file

    def _referenced_files(
        self, path: str, found: set[str], root: str | None = None
    ) -> None:
        """Adds `path` and every file it references, recursively, to `found`: by "./" paths, by other
        relative paths from the assets root as the tuner and Mochi resolve them (`root`, if the file
        that references `path` decides it), or from a file of _BOT_EXTENSIONS as superdex_robotics
        resolves its paths. A file reached twice is walked once, from the first root."""
        if path in found:
            return
        found.add(path)
        if path.endswith(_BOT_EXTENSIONS):
            self._bot_files(path, found)
            return
        if not path.endswith(_JSON_EXTENSIONS):
            return
        document = self._json(path)
        # As ResolveAssetsRoot in tuner_spec.cpp: from a tuner file's assetsRoot; without one, a tuner
        # file's own paths from the folder of its nearest .superdex_root and its prefab's from the
        # prefab's. A nested prefab's paths are from the root of the prefab that nests it.
        is_tuner = path.endswith(_TUNER_EXTENSION)
        if is_tuner:
            root = self._tuner_assets_root(path, document)
        own_root = root or self._assets_root(path, found)
        child_root = root if is_tuner else own_root
        for reference in _strings(document):
            if reference.startswith("./"):
                self._referenced_files(
                    self._resolve(path, reference), found, child_root
                )
            elif not os.path.isabs(reference):
                # Names and types are strings too: follow only the files.
                file = self._asset_file(
                    os.path.normpath(os.path.join(own_root, reference))
                )
                if file:
                    self._referenced_files(file, found, child_root)

    def _bot_files(self, path: str, found: set[str]) -> None:
        """Adds the files that `path`, a file of _BOT_EXTENSIONS, references. A SuperDex scene's base
        scene is loaded from the folder of the scene's nearest .superdex_root, else from its own
        (GetBotSceneBaseRoot), and its spawnable prefabs from their own folders."""
        document = self._json(path)
        scene = document.get("scene") if isinstance(document, dict) else None
        base = scene.get("baseScene") if isinstance(scene, dict) else None
        for reference in _strings(document):
            file = self._resolve_bot_path(path, reference, found)
            if not file:
                continue
            root = os.path.dirname(file)
            marker = self._nearest_superdex_root(path) if reference == base else None
            if marker:
                found.add(marker)
                root = os.path.dirname(marker)
            self._referenced_files(file, found, root)

    def _tuner_assets_root(self, path: str, document: dict[str, object]) -> str | None:
        """The tuner file `path`'s assetsRoot, relative to it, else None."""
        assets_root = document.get("assetsRoot")
        if not assets_root:
            return None
        if not isinstance(assets_root, str):
            raise SystemExit(f"{path}: its assetsRoot is not a string")
        root = os.path.normpath(os.path.join(os.path.dirname(path), assets_root))
        if not self._under_assets(root):
            raise SystemExit(
                f"{path}: its assetsRoot {assets_root} is outside {self.assets}, which the"
                " viewer cannot read"
            )
        return root

    def _assets_root(self, path: str, found: set[str]) -> str:
        """The assets root that Mochi resolves the paths in `path` from, as the viewer finds it: the
        folder of the nearest .superdex_root, which joins `found`, else the folder of `path` (the
        viewer has no $SUPERDEX_ASSETS_PATH)."""
        marker = self._nearest_superdex_root(path)
        if not marker:
            return os.path.dirname(path)
        found.add(marker)
        return os.path.dirname(marker)

    def _resolve_bot_path(
        self, referrer: str, reference: str, found: set[str]
    ) -> str | None:
        """The file under the assets that `reference`, a string of the bot scene, bot or controller
        file `referrer`, names, else None (a name, a type): "//..." from the folder of the nearest
        .superdex_root, "@tag/..." through that marker's tags, anything else from the referrer's
        folder. The markers a path resolves through join `found`."""
        if reference.startswith(("//", "@")):
            marker = self._superdex_root(referrer)
            folder = os.path.dirname(marker)
            rest = reference[2:]
            if reference.startswith("@"):
                tag, _, rest = reference.partition("/")
                with open(marker, encoding="utf-8") as f:
                    text = f.read()
                tags = json.loads(text) if text.strip() else {}
                if tag not in tags:
                    return None
                folder = os.path.normpath(os.path.join(folder, tags[tag]))
                if os.path.isfile(os.path.join(folder, ".superdex_root")):
                    found.add(os.path.join(folder, ".superdex_root"))
            found.add(marker)
            file = os.path.normpath(os.path.join(folder, rest))
        else:
            file = os.path.normpath(os.path.join(os.path.dirname(referrer), reference))
        return self._asset_file(file)

    def _asset_file(self, file: str) -> str | None:
        """`file` if it is a file under the assets, else None."""
        return file if self._under_assets(file) and os.path.isfile(file) else None

    def _under_assets(self, path: str) -> bool:
        try:
            return os.path.commonpath([path, self.assets]) == self.assets
        except ValueError:  # on another drive
            return False

    def _superdex_root(self, path: str) -> str:
        """The .superdex_root marker of the folder that non-"./" paths in `path` are relative to."""
        marker = self._nearest_superdex_root(path)
        if not marker:
            raise SystemExit(f"{path} is in no folder with a .superdex_root")
        return marker

    def _nearest_superdex_root(self, path: str) -> str | None:
        folder = os.path.dirname(path)
        while not os.path.isfile(os.path.join(folder, ".superdex_root")):
            if folder == self.assets or os.path.dirname(folder) == folder:
                return None
            folder = os.path.dirname(folder)
        return os.path.join(folder, ".superdex_root")

    def _walk(self, folder: str) -> list[str]:
        files = []
        for directory, folders, names in os.walk(folder):
            folders.sort()
            files.extend(os.path.join(directory, name) for name in sorted(names))
        if not files:
            raise SystemExit(f"no files at {folder}")
        return files

    def _pack_key(self, file: str) -> str:
        """The nearest folder of `file` with a LICENSE, else with a README (an assembly of other
        assets), else its own folder, under the assets. Files of the assets' top folders, and every
        .superdex_root marker, go in the base pack."""
        if os.path.basename(file) == ".superdex_root":
            return "base"
        for marker in ("LICENSE", "README.md"):
            folder = os.path.dirname(file)
            while (
                folder != self.assets
                and os.path.commonpath([folder, self.assets]) == self.assets
            ):
                if any(name.startswith(marker) for name in os.listdir(folder)):
                    return self._id(folder)
                folder = os.path.dirname(folder)
        key = self._id(os.path.dirname(file))
        return "base" if "/" not in key else key

    def _check_public(self, file: str) -> None:
        relative = self._id(file)
        if self.public and any(
            part in _PRIVATE_FOLDERS for part in relative.split("/")
        ):
            raise SystemExit(f"{relative} cannot go in a public bundle")

    def _add_asset(self, file: str) -> str:
        self._check_public(file)
        relative = self._id(file)
        key = self._pack_key(file)
        self.pack_files.setdefault(key, {})["/assets/" + relative] = file
        return key

    # -- Output -----------------------------------------------------------------------------

    def _credits(self, key: str) -> dict[str, object]:
        if key in self.policies:
            # A policy from the assets has its folder's license and notices.
            source, policy = self.policies[key]
            folder = self._pack_key(policy) if self._under_assets(policy) else "base"
            credits = self._credits(folder) if folder != "base" else {"notices": []}
            return {**credits, "title": f"Policy: {source}"}
        if key.startswith(_REPLAY_SCENE):
            return {
                "title": f"{key[len(_REPLAY_SCENE) :]}: recorded episodes",
                "notices": [],
            }
        if key == "base":
            folder, title, source = (
                self.ibl_folder,
                "Studio Small 08 environment light (Poly Haven)",
                ("https://polyhaven.com/a/studio_small_08"),
            )
        else:
            folder = os.path.join(self.assets, self.backgrounds.get(key, key))
            title = key.split("/")[-1].replace("_", " ").capitalize()
            source = _SOURCE_URL + os.path.relpath(folder, _SUPERDEX_ROOT).replace(
                os.sep, "/"
            )
        names = sorted(
            n for n in os.listdir(folder) if n.startswith(("LICENSE", "NOTICE"))
        )
        licenses = []
        notices = []
        for name in names:
            with open(
                os.path.join(folder, name), encoding="utf-8", errors="replace"
            ) as f:
                text = f.read()
            notices.append({"name": name, "text": text})
            if name.startswith("LICENSE"):
                known = [
                    label for marker, label in _LICENSE_NAMES if marker in text[:400]
                ]
                first_line = next(
                    (line.strip() for line in text.splitlines() if line.strip()), ""
                )
                licenses.extend(known or ([first_line] if first_line else []))
        if key != "base":
            title = _readme_heading(folder) or title
        return {
            "title": title,
            "license": " and ".join(dict.fromkeys(licenses)) or "see source",
            "source": source,
            "notices": notices,
        }

    def files(
        self,
        runtime: str | None,
        runtime_url: str | None,
        notices: str | None,
        bin_url: str | None = None,
    ) -> tuple[dict[str, object], dict[str, bytes]]:
        """The index and the bundle's files, by name relative to the index. With `bin_url`, the
        index names the runtime's WebAssembly and the packs by that prefix and their name."""
        # The runtime and packs are gzipped, but named .bin: some hosts serve .gz files with
        # Content-Encoding: gzip, which the browser would undo first.
        out: dict[str, bytes] = {}
        prefix = bin_url or ""
        index: dict[str, object] = {
            "format": 1,
            "base": ["base"],
            "packs": {},
            "scenes": self.scenes,
        }
        if runtime_url:
            # superdex-embed.js reads the runtime's files from that bundle's index.
            index["runtime"] = {"from": runtime_url + "index.json"}
        else:
            with open(os.path.join(runtime, "superdex_viewer.js"), "rb") as f:
                glue = f.read()
            with open(os.path.join(runtime, "superdex_viewer.wasm"), "rb") as f:
                wasm = _gzip(f.read())
            js_name = f"runtime/superdex_viewer.{_hash(glue)}.js"
            wasm_name = f"runtime/superdex_viewer.{_hash(wasm)}.wasm.bin"
            out[js_name] = glue
            out[wasm_name] = wasm
            index["runtime"] = {"js": js_name, "wasm": prefix + wasm_name}
            if notices:
                with open(notices, "rb") as f:
                    text = f.read()
                name = f"licenses/third_party.{_hash(text)}.txt"
                out[name] = text
                index["runtime"]["notices"] = name
        for key in sorted(self.pack_files):
            data = self._pack(self.pack_files[key])
            name = f"packs/{key.replace('/', '.')}.{_hash(data)}.pack.bin"
            out[name] = data
            index["packs"][key] = {
                "file": prefix + name,
                "bytes": len(data),
                "credits": self._credits(key),
            }
        for name, file in self.posters.items():
            with open(file, "rb") as f:
                out[name] = f.read()
        return index, out

    @staticmethod
    def _pack(files: dict[str, str | bytes]) -> bytes:
        """gzip(u32 header size, header JSON {"files": [[path, offset, size]]}, file data)."""
        blob = bytearray()
        manifest = []
        for destination in sorted(files):
            source = files[destination]
            if isinstance(source, bytes):
                data = source
            else:
                with open(source, "rb") as f:
                    data = f.read()
            manifest.append([destination, len(blob), len(data)])
            blob.extend(data)
        header = json.dumps({"files": manifest}, separators=(",", ":")).encode()
        return _gzip(struct.pack("<I", len(header)) + header + bytes(blob))


def _readme_heading(folder: str) -> str:
    readme = os.path.join(folder, "README.md")
    if not os.path.isfile(readme):
        return ""
    with open(readme, encoding="utf-8") as f:
        return next((line[2:].strip() for line in f if line.startswith("# ")), "")


def _load_built_in() -> dict[str, dict[str, object]]:
    with open(_BUILT_IN_SCENES, encoding="utf-8") as f:
        return json.load(f)


def _page_scenes(page: str) -> list[str]:
    with open(page, encoding="utf-8") as f:
        match = re.search(r'<meta name="superdex-scenes" content="([^"]*)"', f.read())
    return match.group(1).split() if match else []


def _write_bundle(args: argparse.Namespace, packer: Packer) -> None:
    index, files = packer.files(
        args.runtime, args.runtime_url, args.notices, args.bin_url
    )
    out = os.path.abspath(args.out)
    for folder in (packer.assets, packer.site, _HERE):
        if folder and os.path.commonpath([out, folder]) in (out, folder):
            raise SystemExit(
                f"--out {args.out} overlaps {folder}: writing the bundle would delete files there"
            )
    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    for name, data in files.items():
        path = os.path.join(args.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
    with open(os.path.join(args.out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1, sort_keys=True)
    shutil.copy(_SCRIPT, os.path.join(args.out, "superdex-embed.js"))
    for page in args.page_files:
        shutil.copy(page, os.path.join(args.out, os.path.basename(page)))
    total = sum(len(data) for data in files.values())
    print(
        f"{args.out}: {len(packer.scenes)} scenes, {len(index['packs'])} packs, {total / 1e6:.1f} MB"
    )


def _write_page(args: argparse.Namespace, packer: Packer) -> None:
    index, files = packer.files(args.runtime, None, args.notices)
    bundle = {
        "index": index,
        "files": {
            name: base64.b64encode(data).decode("ascii") for name, data in files.items()
        },
    }
    with open(_SCRIPT, encoding="utf-8") as f:
        script = f.read()
    with open(args.page, encoding="utf-8") as f:
        page = f.read()
    tag = re.search(r'<script src="[^"]*superdex-embed\.js"></script>', page)
    if not tag:
        raise SystemExit(
            f'{args.page} has no <script src="superdex-embed.js"></script>'
        )
    inline = (
        "<script>window.SUPERDEX_BUNDLE = "
        + json.dumps(bundle, separators=(",", ":")).replace("<", "\\u003c")
        + ";</script>\n<script>"
        + script.replace("</script", "<\\/script")
        + "</script>"
    )
    page = page[: tag.start()] + inline + page[tag.end() :]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"{args.out}: {len(page) / 1e6:.1f} MB, {len(packer.scenes)} scenes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    bundle = commands.add_parser("bundle", help="a folder to host")
    bundle.add_argument("--out", required=True, help="the folder to write (replaced)")
    bundle.add_argument(
        "--site", help="a site folder: its pages, their scenes and its scenes.json"
    )
    bundle.add_argument(
        "--runtime-url", help="use the runtime hosted at this URL instead of --runtime"
    )
    bundle.add_argument(
        "--bin-url",
        help="the URL prefix the .bin files (the runtime's WebAssembly and the packs) are"
        " served from, e.g. a CDN's; the index names each as this prefix, as given (end it"
        " with / for a folder), followed by its path in --out",
    )
    page = commands.add_parser("page", help="one self-contained HTML page")
    page.add_argument("page", help="an HTML page that loads superdex-embed.js")
    page.add_argument("out", help="the page to write")
    for command in (bundle, page):
        command.add_argument(
            "--runtime", help="the folder with superdex_viewer.js and .wasm"
        )
        command.add_argument("--assets", default=os.path.join(_SUPERDEX_ROOT, "assets"))
        command.add_argument(
            "--public", action="store_true", help="refuse private assets"
        )
        command.add_argument(
            "--notices", help="the runtime's third-party notices, a text file"
        )
        command.add_argument(
            "--replay",
            action="append",
            default=[],
            metavar="NAME=FOLDER",
            help="a replay bundle, as the scene replay/NAME (added to the scenes)",
        )
        command.add_argument(
            "--scene",
            default="auto",
            help="background for files and live labs: preset, asset-relative GLB or none",
        )
        command.add_argument(
            "--lab",
            action="append",
            default=[],
            metavar="SPEC",
            help="a lab played by its policy, as the scene of its lab file (added to the scenes)",
        )
        command.add_argument(
            "scenes", nargs="*", help="scenes to add to the pages' own"
        )
    args = parser.parse_args()
    if not args.runtime and not getattr(args, "runtime_url", None):
        parser.error("--runtime is required")
    if (
        args.command == "bundle"
        and args.runtime_url
        and not args.runtime_url.endswith("/")
    ):
        args.runtime_url += "/"

    site = (
        os.path.dirname(os.path.abspath(args.page))
        if args.command == "page"
        else args.site
    )
    replays: dict[str, str] = {}
    for replay in args.replay:
        name, _, folder = replay.partition("=")
        if not re.fullmatch(r"\w[\w.-]*", name) or not os.path.isfile(
            os.path.join(folder, "manifest.json")
        ):
            parser.error(
                f"--replay {replay}: give NAME=FOLDER, a name of letters, digits, '.', '-' and"
                " '_', and a folder with a manifest.json"
            )
        replays[name] = folder
    packer = Packer(
        args.assets,
        args.public,
        built_in=_load_built_in(),
        site=site,
        replays=replays,
        labs=args.lab,
        scene=args.scene,
    )
    if args.command == "page":
        scenes = _page_scenes(args.page) + args.scenes
    else:
        args.page_files = (
            sorted(
                os.path.join(site, n) for n in os.listdir(site) if n.endswith(".html")
            )
            if site
            else []
        )
        scenes = [
            s for page_file in args.page_files for s in _page_scenes(page_file)
        ] + args.scenes
    scenes += [_REPLAY_SCENE + name for name in replays] + list(packer.labs)
    if not scenes:
        parser.error("no scenes: name some, or use pages that do")
    for scene in dict.fromkeys(scenes):
        packer.add(scene)
    if args.command == "page":
        _write_page(args, packer)
    else:
        _write_bundle(args, packer)


if __name__ == "__main__":
    main()
