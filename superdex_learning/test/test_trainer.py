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

"""The public trainer end to end on a public lab, CPU only: a few small windows each."""

import json
import math
import os
import pickle
import socket
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, cast, Optional
from unittest import mock

import numpy as np
import superdex.lab as sdl
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from superdex.learning import trainer
from superdex.learning.common import run as run_module
from superdex.learning.common.checkpoints import Mirror, REPLAY
from superdex.learning.common.records import Window
from superdex.learning.common.run import (
    _episode_offset_from_words,
    _episode_offset_words,
    CheckpointIoHook,
    CollectiveCheckpointing,
    EnvSpec,
    ExplorationSpec,
    lower_policy_spec,
    parameters_sha256,
    Policy,
    PolicySpec,
    RunConfig,
    Runner,
    TeacherSpec,
    write_zero_policy,
)
from superdex.learning.dagger.dagger_ppo import DaggerPpo, DaggerPpoConfig
from superdex.learning.lab_files import (
    copy_lab,
    find_up,
    read_lab,
    write_lab_file,
    write_run_lab,
)
from superdex.learning.ppo.ppo import default_config, Ppo
from torch.distributed.tensor import DTensor, init_device_mesh, Replicate, Shard

from .test_checkpoints import FakeMirror

LAB = "tasks/wuji_reorient/wuji_reorient.superdex_lab"
"""The public lab the tests run, the Wuji hand turning a cube to goal orientations (a public bot,
Lab's joint actuators), by its path under the assets folder."""
REACH = "tasks/reach/reach_fr3_2f85.superdex_lab"
"""The public lab of DAgger into PPO's test: the FR3 arm reaching goals, whose scripted reach
expert the runtime ships."""
REACH_TEACHER = {
    "type": "reachDls",
    "params": {
        "command": "goal",
        "controller": "arm",
        "actionScale": 0.75,
        "gain": 5.0,
        "damping": 0.05,
        "maxStep": 2.25,
    },
}
KL_PENALTY = (
    "algorithm.class_name=superdex.learning.ppo.kl_penalty.KLPenaltyPPO",
    "algorithm.schedule=fixed",
    "algorithm.kl_coeff=0.2",
    "algorithm.kl_early_stop_threshold=0.03",
)


def asset(path: str) -> str:
    """`path` under the assets folder: ``SUPERDEX_ASSETS_PATH`` when it is set (e.g. by a test
    runner), else an ``assets`` folder found up from the working directory (the repository's)."""
    root = os.environ.get("SUPERDEX_ASSETS_PATH") or find_up("assets")
    return os.path.join(os.path.abspath(root), path)


SMALL = (
    "num_steps_per_env=8",
    "save_interval=1",
    "actor.hidden_dims=[32,32]",
    "critic.hidden_dims=[32,32]",
    "algorithm.num_mini_batches=2",
)


def flags(log_dir: str, iterations: int, *more: str, lab: str = LAB) -> list[str]:
    return [
        "--lab",
        asset(lab),
        "--log_dir",
        log_dir,
        "--iterations",
        str(iterations),
        "--num_envs",
        "4",
        "--threads",
        "2",
        "--set",
        *SMALL,
        *more,
    ]


def rows(log_dir: str) -> list[dict[str, Any]]:
    with open(os.path.join(log_dir, "log.jsonl")) as f:
        return [json.loads(line) for line in f]


class CountingPpo(Ppo):
    """A trainer's own PPO: counts its updates and logs whether each took warm start's steps."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.updates = 0

    def learn(self, w: Window, warm: bool = True) -> dict[str, float]:
        self.updates += 1
        return {
            **super().learn(w, warm=warm),
            "Counting/updates": float(self.updates),
            "Counting/warm": float(warm),
        }


class Payload:
    """An object only full unpickling can build."""


class ProvenanceTraining(trainer.Training):
    """Adds `keys` to the run file."""

    def __init__(self, keys: dict[str, Any]) -> None:
        self.keys = keys

    def provenance(self, run_cfg: Any) -> dict[str, Any]:
        return self.keys


class CountingTraining(trainer.Training):
    ppo: type[Ppo] = CountingPpo


@dataclass
class _OptLeaf:
    x: int = 1
    seed: int = 7

    def __post_init__(self) -> None:
        if self.x < 0:
            raise ValueError("x must be non-negative")


@dataclass(kw_only=True)
class _OptKwOnly:
    scale: float = 1.0


@dataclass
class _OptNested:
    tag: str = "a"
    leaf: _OptLeaf | None = None


@dataclass
class _OptSection:
    opt: _OptNested | None = None
    legacy: Optional[_OptLeaf] = None
    kw_opt: _OptKwOnly | None = None
    items: list[_OptLeaf] = field(default_factory=list)
    opt_items: list[_OptLeaf] | None = None
    opt_map: dict[str, _OptLeaf] | None = None
    ambiguous: _OptLeaf | str | None = None
    hidden: _OptLeaf | None = field(default=None, init=False)


@dataclass
class _OptRunConfig(RunConfig):
    top: _OptLeaf | None = None
    section: _OptSection = field(default_factory=_OptSection)


class _OptTraining(trainer.Training):
    config: type[RunConfig] = _OptRunConfig


class TrainerArgsTest(unittest.TestCase):
    def test_ppo_or_dagger_ppo_and_a_lab_are_required(self) -> None:
        with self.assertRaises(SystemExit):
            trainer.parse_args(["--log_dir=/tmp/unused"])
        with self.assertRaises(SystemExit):
            trainer.parse_args(["sac", "--lab=x.superdex_lab", "--log_dir=/tmp/unused"])

    def test_several_ranks_stop_by_a_global_budget_by_default(self) -> None:
        for world_size, stop in ((1, "quota"), (2, "global_budget")):
            args = trainer.parse_args(["--lab=x.superdex_lab", "--log_dir=/tmp/unused"])
            trainer.check_args(args, default_config(), world_size)
            self.assertEqual(args.stop, stop)

    def test_no_overlap_update_turns_off_an_earlier_overlap_update(self) -> None:
        run = ["--lab=x.superdex_lab", "--log_dir=/tmp/unused"]
        self.assertFalse(trainer.parse_args(run).overlap_update)
        self.assertTrue(trainer.parse_args([*run, "--overlap_update"]).overlap_update)
        off = [*run, "--overlap_update", "--no-overlap_update"]
        self.assertFalse(trainer.parse_args(off).overlap_update)

    def test_the_collector_event_timeout_must_be_positive(self) -> None:
        for timeout in ("0", "nan"):
            args = trainer.parse_args(
                [
                    "--lab=x.superdex_lab",
                    "--log_dir=/tmp/unused",
                    f"--collector_event_timeout_s={timeout}",
                ]
            )
            with self.assertRaises(ValueError):
                trainer.check_args(args, default_config(), 1)

    def test_the_run_takes_the_learn_files_max_iterations_unless_told(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            learn = os.path.join(d, "run.superdex_learn")
            with open(learn, "w") as f:
                json.dump({"max_iterations": 1500}, f)
            from_file = trainer.settings(learn, [])
            self.assertEqual(
                trainer.run_iterations(None, from_file, []), (1500, "learn_file")
            )
            self.assertEqual(trainer.run_iterations(3, from_file, []), (3, "cli"))
            assigned = ["max_iterations=7"]
            self.assertEqual(
                trainer.run_iterations(
                    None, trainer.settings(learn, assigned), assigned
                ),
                (7, "cli"),
            )
        with self.assertRaisesRegex(ValueError, "pass --iterations"):
            trainer.run_iterations(None, trainer.settings(None, []), [])

    def test_warm_start_is_ppos_section_and_dagger_dagger_ppos(self) -> None:
        values = {
            "warm_start.reset_adam": True,
            "dagger.teacher_policy": "teacher.json",
            "algorithm.gamma": 0.9,
        }
        with self.assertRaisesRegex(ValueError, "no 'dagger.teacher_policy'"):
            trainer.Training().split_settings(dict(values), "ppo")
        _, cfg, dagger = trainer.Training().split_settings(dict(values), "dagger_ppo")
        self.assertEqual(cfg["warm_start"], {"reset_adam": True})
        self.assertEqual(cfg["algorithm"]["gamma"], 0.9)
        self.assertEqual(dagger, {"teacher_policy": "teacher.json"})

    def test_bc_and_the_kl_limit_refuse_an_algorithm_with_its_own_update(self) -> None:
        spec = EnvSpec([("x", 3)], [("a", 2)], [])
        own_update = trainer.settings(None, list(KL_PENALTY))
        for warm in ("warm_start.bc_iterations=2", "warm_start.kl_limit=0.1"):
            cfg = trainer.ppo_config({**own_update, **trainer.settings(None, [warm])})
            with self.assertRaisesRegex(ValueError, "KLPenaltyPPO has its own"):
                Ppo(spec, cfg, np.ones(2), 4)
        ramp = trainer.settings(None, ["warm_start.lr_warmup_iterations=2"])
        Ppo(spec, trainer.ppo_config({**own_update, **ramp}), np.ones(2), 4)

    def test_optional_configs_filter_to_single_dataclass_unions(self) -> None:
        self.assertEqual(
            trainer._optional_configs(_OptSection),
            {"opt": _OptNested, "legacy": _OptLeaf, "kw_opt": _OptKwOnly},
        )
        self.assertEqual(trainer._optional_configs(_OptRunConfig), {"top": _OptLeaf})

    def test_split_settings_builds_optional_dataclass_sub_configs(self) -> None:
        training = _OptTraining()

        untouched, cfg_default, _ = training.split_settings(
            trainer.settings(None, ["eval_every=4"]), "ppo"
        )
        self.assertEqual(untouched, {"eval_every": 4})
        self.assertEqual(cfg_default, default_config())
        default_run = trainer.build(_OptRunConfig, untouched, 1, "cpu")
        self.assertIsNone(default_run.top)
        self.assertIsNone(default_run.section.opt)
        self.assertIsNone(default_run.section.legacy)
        self.assertIsNone(default_run.section.kw_opt)
        self.assertEqual(default_run.eval_every, 4)

        values = trainer.settings(
            None,
            [
                "top.x=9",
                "section.opt.tag=b",
                "section.opt.leaf.x=4",
                "section.legacy={}",
                "section.kw_opt.scale=2.5",
            ],
        )
        run, _, _ = training.split_settings(values, "ppo")
        self.assertEqual(run["top"], _OptLeaf(x=9, seed=7))
        self.assertEqual(
            run["section.opt"], _OptNested(tag="b", leaf=_OptLeaf(x=4, seed=7))
        )
        self.assertEqual(run["section.legacy"], _OptLeaf(x=1, seed=7))
        self.assertEqual(run["section.kw_opt"], _OptKwOnly(scale=2.5))
        cfg = trainer.build(_OptRunConfig, run, 1, "cpu")
        self.assertEqual(cfg.top, _OptLeaf(x=9, seed=7))
        self.assertEqual(
            cfg.section.opt, _OptNested(tag="b", leaf=_OptLeaf(x=4, seed=7))
        )
        self.assertEqual(cfg.section.legacy, _OptLeaf(x=1, seed=7))
        self.assertEqual(cfg.section.kw_opt, _OptKwOnly(scale=2.5))

        for assignments in (
            ['section.opt={"tag": "b"}', "section.opt.leaf.x=5"],
            ["section.opt.leaf.x=5", 'section.opt={"tag": "b"}'],
        ):
            with self.subTest(assignments=assignments):
                merged, _, _ = training.split_settings(
                    trainer.settings(None, assignments), "ppo"
                )
                self.assertEqual(
                    trainer.build(_OptRunConfig, merged, 1, "cpu").section.opt,
                    _OptNested(tag="b", leaf=_OptLeaf(x=5, seed=7)),
                )

    def test_optional_sub_config_conflicts_and_bad_types_fail_closed(self) -> None:
        training = _OptTraining()
        cleared, _, _ = training.split_settings(
            trainer.settings(None, ["section.opt=null"]), "ppo"
        )
        self.assertIsNone(trainer.build(_OptRunConfig, cleared, 1, "cpu").section.opt)

        for assignments in (
            ["section.opt=null", "section.opt.tag=b"],
            ["section.opt.tag=b", "section.opt=null"],
        ):
            with self.subTest(null_conflict=assignments):
                with self.assertRaisesRegex(ValueError, "section.opt is set to None"):
                    training.split_settings(trainer.settings(None, assignments), "ppo")

        with self.assertRaisesRegex(ValueError, "section.opt.leaf is set to None"):
            training.split_settings(
                trainer.settings(
                    None, ['section.opt={"leaf": null}', "section.opt.leaf.x=2"]
                ),
                "ppo",
            )

        for assignments in (
            ['section.opt={"tag": "b"}', "section.opt.tag=c"],
            ["section.opt.tag=c", 'section.opt={"tag": "b"}'],
        ):
            with self.subTest(overlap=assignments):
                with self.assertRaisesRegex(ValueError, "section.opt.tag set in both"):
                    training.split_settings(trainer.settings(None, assignments), "ppo")

        for bad in ("section.opt=3", "section.opt=true", "section.opt=text"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(
                    ValueError, "section.opt must be an object"
                ):
                    training.split_settings(trainer.settings(None, [bad]), "ppo")

        with self.assertRaisesRegex(ValueError, "_OptLeaf has no field 'bogus'"):
            training.split_settings(trainer.settings(None, ["top.bogus=1"]), "ppo")

        with self.assertRaisesRegex(ValueError, "x must be non-negative"):
            training.split_settings(trainer.settings(None, ["top.x=-1"]), "ppo")

        built_only, _, _ = training.split_settings(
            {"section.opt": _OptNested(tag="z")}, "ppo"
        )
        self.assertEqual(
            trainer.build(_OptRunConfig, built_only, 1, "cpu").section.opt,
            _OptNested(tag="z"),
        )
        with self.assertRaisesRegex(ValueError, "section.opt is set to"):
            training.split_settings(
                {"section.opt": _OptNested(tag="z"), "section.opt.tag": "b"}, "ppo"
            )
        with self.assertRaisesRegex(
            ValueError, "_OptRunConfig.section is set directly and by dotted keys"
        ):
            trainer.build(
                _OptRunConfig,
                {"section": _OptSection(), "section.opt": _OptNested()},
                1,
                "cpu",
            )

    def test_section_mapping_and_duplicate_leaf_detection(self) -> None:
        training = _OptTraining()

        run, _, _ = training.split_settings(
            trainer.settings(None, ['section={"opt": {"tag": "m", "leaf": {"x": 3}}}']),
            "ppo",
        )
        built = trainer.build(_OptRunConfig, run, 1, "cpu")
        self.assertEqual(
            built.section.opt, _OptNested(tag="m", leaf=_OptLeaf(x=3, seed=7))
        )

        empty_run, _, _ = training.split_settings(
            trainer.settings(None, ["section={}"]), "ppo"
        )
        self.assertEqual(
            trainer.build(_OptRunConfig, empty_run, 1, "cpu").section, _OptSection()
        )

        direct_built = trainer.build(
            _OptRunConfig,
            {"section": {"opt": {"tag": "d", "leaf": {"x": 6}}}},
            1,
            "cpu",
        )
        self.assertEqual(
            direct_built.section.opt, _OptNested(tag="d", leaf=_OptLeaf(x=6, seed=7))
        )

        prebuilt = _OptSection(opt=_OptNested(tag="kept"))
        kept_run, _, _ = training.split_settings({"section": prebuilt}, "ppo")
        self.assertIs(
            trainer.build(_OptRunConfig, kept_run, 1, "cpu").section, prebuilt
        )
        with self.assertRaisesRegex(ValueError, "section is set to"):
            training.split_settings(
                {"section": prebuilt, "section.opt.tag": "x"}, "ppo"
            )
        for bad in ("section=3", "section=null"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "section must be an object"):
                    training.split_settings(trainer.settings(None, [bad]), "ppo")
        with self.assertRaisesRegex(
            ValueError, "_OptRunConfig.section must be an object"
        ):
            trainer.build(_OptRunConfig, {"section": 3}, 1, "cpu")

        for dup in (
            {"section": {"opt": {"tag": "a"}}, "section.opt.tag": "b"},
            {"section.opt.tag": "b", "section": {"opt": {"tag": "a"}}},
        ):
            with self.subTest(dup=dup):
                with self.assertRaisesRegex(
                    ValueError, "duplicate setting 'section.opt.tag'"
                ):
                    trainer.flatten(dup)

    def test_build_dict_field_re_nesting(self) -> None:
        @dataclass
        class _Inner:
            tag: str = "x"
            opts: dict[str, Any] = field(default_factory=dict)

        @dataclass
        class _Outer:
            meta: dict[str, Any] = field(default_factory=dict)
            section: _Inner = field(default_factory=_Inner)

        built = trainer.build(
            _Outer,
            {"meta.a": 1, "section.opts.width": 16, "section.opts.depth": 5},
        )
        self.assertEqual(built.meta, {"a": 1})
        self.assertEqual(built.section.opts, {"width": 16, "depth": 5})

        base_opts = {"width": 16, "keep": True}
        merged = trainer.build(
            _Outer,
            {
                "section.opts": base_opts,
                "section.opts.width": 32,
                "section.opts.depth": 5,
            },
        )
        self.assertEqual(merged.section.opts, {"width": 32, "depth": 5, "keep": True})
        self.assertEqual(base_opts, {"width": 16, "keep": True})

        src = _Outer(
            meta={"k": {"nested": [1, 2]}},
            section=_Inner(opts={"inner": {"a": 1, "b": 2}, "empty": {}}),
        )
        self.assertEqual(trainer.build(_Outer, trainer.flatten(asdict(src))), src)

        from_section = trainer.build(_Outer, {"section": {"opts": {"width": 24}}})
        self.assertEqual(from_section.section.opts, {"width": 24})

        with self.assertRaisesRegex(ValueError, "_Inner.opts must be an object"):
            trainer.build(_Outer, {"section.opts": 3, "section.opts.width": 16})
        with self.assertRaisesRegex(ValueError, "_Inner.opts.inner must be an object"):
            trainer.build(
                _Outer,
                {"section.opts": {"inner": 3}, "section.opts.inner.k": 1},
            )
        with self.assertRaisesRegex(
            ValueError, r"Cfg\.trunk_cfg\.enc\.layer must be an object"
        ):
            trainer.merge_dotted(
                {"enc": {"layer": 5}}, {"enc.layer.width": 8}, "Cfg.trunk_cfg"
            )
        with self.assertRaisesRegex(ValueError, "has no field 'tag.bad'"):
            trainer.build(_Outer, {"section.tag.bad": 1})
        for bad in (
            {"meta.a": 2, "meta.a.b": 1},
            {"meta.a.b": 1, "meta.a": 2},
            {"meta.a": None, "meta.a.b": 1},
            {"meta.a.b": 1, "meta.a": None},
            {"meta": None, "meta.a": 1},
            {"meta": {"a": None}, "meta.a.b": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trainer.build(_Outer, bad)

        over = trainer.build(_Outer, {"meta": {"a": 1, "b": 2}, "meta.a": 9})
        self.assertEqual(over.meta, {"a": 9, "b": 2})

        @dataclass
        class _Nullable:
            opt: _Inner | None = field(default_factory=_Inner)

        self.assertIsNone(trainer.build(_Nullable, {"opt": None}).opt)
        with self.assertRaisesRegex(ValueError, "_Outer.section must be an object"):
            trainer.build(_Outer, {"section": None})

        @dataclass
        class _NullableParent:
            child: _Nullable = field(default_factory=_Nullable)

        self.assertIsNone(
            trainer.build(_NullableParent, {"child": {"opt": None}}).child.opt
        )
        with self.assertRaisesRegex(ValueError, "keep one of them"):
            trainer.build(
                _NullableParent,
                {"child": {"opt": None}, "child.opt.tag": "y"},
            )
        with self.assertRaisesRegex(ValueError, "keep one of them"):
            trainer._build_optional_configs(
                {"child.opt": None, "child.opt.tag": "y"},
                _NullableParent,
            )


class TrainerRunTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        torch.manual_seed(0)

    def test_a_run_learns_checkpoints_evaluates_and_resumes(self) -> None:
        log_dir = os.path.join(self.dir, "run")
        trainer.main(flags(log_dir, 2, "eval_every=2", "eval_episodes=4"))
        first = rows(log_dir)
        self.assertEqual([r["iteration"] for r in first], [0, 1])
        self.assertFalse([r for r in first if "link" in r or "event" in r])
        for row in first:
            losses = {k: v for k, v in row.items() if k.startswith("Loss/")}
            self.assertIn("Loss/surrogate", losses)
            self.assertTrue(all(math.isfinite(v) for v in losses.values()), losses)
            self.assertEqual(row["env_steps"], 4 * 8)
        self.assertIn("eval/success_reset", first[-1])
        for name in ("model_1.pt", "model_1.json", "model_1.superdex_policy"):
            self.assertTrue(os.path.isfile(os.path.join(log_dir, name)), name)
        with open(os.path.join(log_dir, "params", "run.json")) as f:
            run = json.load(f)
        self.assertEqual(run["program"], "superdex.learning.trainer")
        self.assertEqual((run["iterations"], run["iterations_source"]), (2, "cli"))

        trainer.main(flags(log_dir, 3))
        resumed = rows(log_dir)
        self.assertEqual(resumed[:2], first)
        self.assertEqual(
            resumed[2],
            {"iteration": 1, "event": "resume", "link": 1, "source": log_dir},
        )
        self.assertEqual(
            [(r["iteration"], r["link"], r["total_env_steps"]) for r in resumed[3:]],
            [(2, 1, 4 * 8)],
        )

    def test_a_checkpoint_that_carries_code_is_refused(self) -> None:
        source = os.path.join(self.dir, "pickled")
        os.makedirs(source)
        torch.save(
            {"actor_state_dict": {}, "critic_state_dict": {}, "payload": Payload()},
            os.path.join(source, "model_1.pt"),
        )
        log_dir = os.path.join(self.dir, "init")
        with self.assertRaisesRegex(pickle.UnpicklingError, "Weights only load failed"):
            trainer.main(flags(log_dir, 1, f"--init_weights={source}"))

    def test_provenance_keys_reach_the_run_file_and_may_not_replace_its_own(
        self,
    ) -> None:
        log_dir = os.path.join(self.dir, "provenance")
        trainer.main(flags(log_dir, 1), ProvenanceTraining({"site": "lab-3"}))
        with open(os.path.join(log_dir, "params", "run.json")) as f:
            self.assertEqual(json.load(f)["site"], "lab-3")
        with self.assertRaisesRegex(ValueError, "run file's own keys: seed"):
            trainer.main(
                flags(os.path.join(self.dir, "clash"), 1),
                ProvenanceTraining({"seed": 7}),
            )

    def test_logical_streams_resume_after_the_allocated_episodes(self) -> None:
        log_dir = os.path.join(self.dir, "logical_streams")
        settings = "logical_training_streams=4"
        trainer.main(flags(log_dir, 1, settings))
        first = torch.load(
            os.path.join(log_dir, "model_0.pt"), weights_only=False, map_location="cpu"
        )["infos"]
        self.assertEqual(first["logical_training_streams"], 4)
        self.assertGreaterEqual(first["episode_offset"], 4)

        trainer.main([*flags(log_dir, 2, settings), "--num_envs", "2"])
        resumed = torch.load(
            os.path.join(log_dir, "model_1.pt"), weights_only=False, map_location="cpu"
        )["infos"]
        self.assertGreaterEqual(resumed["episode_offset"], first["episode_offset"] + 2)
        with self.assertRaisesRegex(
            ValueError, "Cannot change logical_training_streams"
        ):
            trainer.main(flags(log_dir, 3, "logical_training_streams=8"))

    def test_multi_collector_remote_sac_rejects_logical_episode_ids_early(self) -> None:
        with (
            mock.patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "1"}),
            mock.patch.object(
                trainer.Training, "setup", return_value=trainer.RunSetup(learner=True)
            ),
            self.assertRaisesRegex(ValueError, "multiple remote SAC collectors"),
        ):
            trainer.main(flags(self.dir, 1, "logical_training_streams=4"))

    def test_logical_training_rejects_repeated_lab_arguments_before_writing(
        self,
    ) -> None:
        lab = asset(LAB)
        with mock.patch.object(trainer, "write_run_lab") as write_lab:
            with self.assertRaisesRegex(ValueError, "requires one --lab entry"):
                trainer.main(
                    [
                        *flags(self.dir, 1, "logical_training_streams=4"),
                        "--lab",
                        f"{lab},{lab}",
                    ]
                )
            write_lab.assert_not_called()

    def test_checkpoint_episode_offset_survives_float64_gather(self) -> None:
        offsets = [(1 << 53) + 1, (1 << 53) + 2, (1 << 60) - 1]
        rows = torch.tensor(
            [_episode_offset_words(x) for x in offsets], dtype=torch.float64
        )
        unpacked = [_episode_offset_from_words(*row) for row in rows.tolist()]
        self.assertEqual(unpacked, offsets)

    def test_distinct_lab_entries_with_the_same_basename_stage_separately(self) -> None:
        params = os.path.join(self.dir, "params")
        staged = []
        for index, seed in enumerate((11, 29)):
            directory = os.path.join(self.dir, str(index))
            os.mkdir(directory)
            source = os.path.join(directory, "reach.superdex_lab")
            with open(source, "w") as f:
                json.dump({"seed": seed}, f)
            staged.append(
                write_run_lab(
                    source, copy_lab, trainer._lab_params_dir(params, 2, index)
                )
            )
        self.assertEqual([read_lab(path)["seed"] for path in staged], [11, 29])
        self.assertEqual(trainer._lab_labels(staged), ["reach@0", "reach@1"])

    def test_a_copied_multi_file_lab_loads_as_the_original(self) -> None:
        task = read_lab(asset(LAB))
        slot = task.pop("slots")["hand"]
        control = {key: task.pop(key) for key in ("controlHz", "actions")}
        control["slots"] = {
            "hand": {
                "controllers": slot.pop("controllers"),
                "actuators": slot.pop("actuators"),
                "controllerModelSource": "golden_ir",
                "controllerCalibration": {"mode": "zero"},
                "controllerLimits": {},
            }
        }
        embodiment = {
            key: task.pop(key) for key in ("scene", "physicsHz", "integrationMethod")
        }
        embodiment["slots"] = {"hand": {**slot, "endEffectorGravity": False}}
        for key in ("directory", "metadata"):
            del task[key]
        spawn = [0.0, 0.06, -0.1]
        leaf: dict[str, Any] = {
            "directory": "parents",
            "labOverrides": [
                {"at": "objects/cube/parentFromSpawn/translation", "value": spawn}
            ],
        }
        parents = {"base": task, "controlBase": control, "embodimentBase": embodiment}
        for key, values in parents.items():
            leaf[key] = f"{key}.superdex_lab"
            write_lab_file(values, os.path.join(self.dir, "parents"), leaf[key])
        source = write_lab_file(leaf, self.dir, "multi.superdex_lab")
        copied = copy_lab(source, os.path.join(self.dir, "run", "params"))
        labs = []
        for path in (source, copied):
            with sdl.Collector(path, 1) as collector:
                labs.append(json.loads(collector.resolved_lab))
        self.assertEqual(labs[1], labs[0])
        placed = labs[1]["objects"][0]["parentFromSpawn"]["translation"]
        np.testing.assert_allclose(placed, spawn, atol=1e-6)

    def test_checkpoint_eval_does_not_require_training_stream_layout(self) -> None:
        log_dir = os.path.join(self.dir, "logical_eval")
        trainer.main(flags(log_dir, 1, "logical_training_streams=4"))
        trainer.main(
            [
                *flags(log_dir, 1, "eval_episodes=3"),
                "--eval_only",
                "--resume_from",
                os.path.join(log_dir, "model_0.pt"),
            ]
        )
        with open(os.path.join(log_dir, "eval.json")) as f:
            scores = json.load(f)
        self.assertEqual(scores["iteration"], 0)
        self.assertEqual(scores["summary"]["episodes"], 3)
        self.assertEqual([row["iteration"] for row in rows(log_dir)], [0])

    def test_an_evaluation_leaves_the_mirrors_replay_to_a_later_training_run(
        self,
    ) -> None:
        root = self.dir

        class MirroredTraining(trainer.Training):
            def mirrors(self) -> dict[str, Mirror]:
                return {"fake://": FakeMirror(root)}

        mirror = os.path.join(root, "mirror")
        trainer.main([*flags(os.path.join(root, "source"), 1), "--sync_dir", mirror])
        with open(os.path.join(mirror, REPLAY), "w") as f:
            f.write("rows")
        scratch = os.path.join(root, "scratch")
        os.mkdir(scratch)
        for name, sync_dir in (("local", mirror), ("remote", "fake://mirror")):
            with (
                self.subTest(name),
                mock.patch.object(tempfile, "tempdir", scratch),
            ):
                log_dir = os.path.join(root, name)
                sync = ("--sync_dir", sync_dir)
                evaluation = flags(log_dir, 1, "eval_episodes=3")
                trainer.main([*evaluation, "--eval_only", *sync], MirroredTraining())
                files = os.listdir(log_dir)
                self.assertIn("eval.json", files)
                self.assertFalse({"model_0.pt", REPLAY, "log.jsonl"} & {*files})
                self.assertEqual(os.listdir(scratch), [])

                trainer.main([*flags(log_dir, 1), *sync], MirroredTraining())
                self.assertIn("model_0.pt", os.listdir(log_dir))
                with open(os.path.join(log_dir, REPLAY)) as f:
                    self.assertEqual(f.read(), "rows")
                self.assertEqual([row["iteration"] for row in rows(log_dir)], [0])

    def test_eval_only_remote_resume_from_cleans_up_scratch(self) -> None:
        root = self.dir

        class TempFetchingMirror(FakeMirror):
            def fetch(
                self,
                url: str,
                *,
                fetch_replay: bool = False,
                dest: str | None = None,
            ) -> str:
                target = tempfile.mkdtemp(prefix="resume_") if dest is None else dest
                return super().fetch(url, fetch_replay=fetch_replay, dest=target)

        class MirroredTraining(trainer.Training):
            def mirrors(self) -> dict[str, Mirror]:
                return {"fake://": TempFetchingMirror(root)}

        mirror = os.path.join(root, "mirror")
        trainer.main([*flags(os.path.join(root, "source"), 1), "--sync_dir", mirror])
        scratch = os.path.join(root, "scratch")
        os.mkdir(scratch)
        for name, target in (
            ("file", "fake://mirror/model_0.pt"),
            ("dir", "fake://mirror"),
        ):
            with (
                self.subTest(name),
                mock.patch.object(tempfile, "tempdir", scratch),
            ):
                log_dir = os.path.join(root, f"eval_{name}")
                evaluation = flags(log_dir, 1, "eval_episodes=3")
                trainer.main(
                    [*evaluation, "--eval_only", "--resume_from", target],
                    MirroredTraining(),
                )
                self.assertIn("eval.json", os.listdir(log_dir))
                self.assertEqual(os.listdir(scratch), [])

    def test_training_remote_resume_from_cleans_up_scratch(self) -> None:
        root = self.dir

        class TempFetchingMirror(FakeMirror):
            def fetch(
                self,
                url: str,
                *,
                fetch_replay: bool = False,
                dest: str | None = None,
            ) -> str:
                target = tempfile.mkdtemp(prefix="resume_") if dest is None else dest
                return super().fetch(url, fetch_replay=fetch_replay, dest=target)

        class MirroredTraining(trainer.Training):
            def mirrors(self) -> dict[str, Mirror]:
                return {"fake://": TempFetchingMirror(root)}

        mirror = os.path.join(root, "mirror")
        trainer.main([*flags(os.path.join(root, "source"), 1), "--sync_dir", mirror])
        with open(os.path.join(mirror, REPLAY), "w") as f:
            f.write("rows")
        scratch = os.path.join(root, "scratch")
        os.mkdir(scratch)

        with (
            self.subTest("success"),
            mock.patch.object(tempfile, "tempdir", scratch),
        ):
            log_dir = os.path.join(root, "train_ok")
            trainer.main(
                [*flags(log_dir, 2), "--resume_from", "fake://mirror/model_0.pt"],
                MirroredTraining(),
            )
            self.assertIn("model_1.pt", os.listdir(log_dir))
            self.assertEqual(os.listdir(scratch), [])

        with (
            self.subTest("failure"),
            mock.patch.object(tempfile, "tempdir", scratch),
            mock.patch.object(Runner, "run", side_effect=RuntimeError("boom")),
        ):
            log_dir = os.path.join(root, "train_fail")
            with self.assertRaisesRegex(RuntimeError, "boom"):
                trainer.main(
                    [*flags(log_dir, 2), "--resume_from", "fake://mirror"],
                    MirroredTraining(),
                )
            self.assertEqual(os.listdir(scratch), [])

        with (
            self.subTest("cleanup_oserror_keeps_teardown"),
            mock.patch.object(tempfile, "tempdir", scratch),
            mock.patch.object(
                tempfile.TemporaryDirectory,
                "cleanup",
                side_effect=OSError("busy"),
            ),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "destroy_process_group") as destroy,
        ):
            log_dir = os.path.join(root, "train_cleanup_err")
            trainer.main(
                [*flags(log_dir, 2), "--resume_from", "fake://mirror/model_0.pt"],
                MirroredTraining(),
            )
            destroy.assert_called_once_with()

    def test_a_trainers_ppo_class_runs_the_updates(self) -> None:
        log_dir = os.path.join(self.dir, "counted")
        trainer.main(flags(log_dir, 2), CountingTraining())
        self.assertEqual([r["Counting/updates"] for r in rows(log_dir)], [1.0, 2.0])

    def test_a_checkpoint_hook_brackets_saves_and_resumes(self) -> None:
        hook = RecordingCheckpointHook()

        class HookedTraining(trainer.Training):
            def checkpoint_hook(self) -> CheckpointIoHook:
                return hook

        log_dir = os.path.join(self.dir, "hooked")
        trainer.main(flags(log_dir, 1), HookedTraining())
        self.assertEqual(hook.events, [("save", "model_0.pt", 0, False, True)])

        hook.events.clear()
        trainer.main(flags(log_dir, 2), HookedTraining())
        weights = os.path.join(log_dir, "model_0.pt")
        warm = os.path.join(self.dir, "hooked_warm")
        trainer.main([*flags(warm, 1), "--init_weights", weights], HookedTraining())
        self.assertEqual(
            hook.events,
            [
                ("load", "model_0.pt", [0]),
                ("save", "model_1.pt", 1, False, True),
                ("save", "model_0.pt", 0, False, True),
            ],
        )

        hook.events.clear()
        with (
            mock.patch.object(Runner, "load_saved", side_effect=ValueError("restore")),
            self.assertRaisesRegex(ValueError, "restore"),
        ):
            trainer.main(flags(log_dir, 3), HookedTraining())
        self.assertEqual(hook.events, [("load", "model_1.pt", [])])

    def test_a_warm_start_takes_its_steps_once_and_a_resume_goes_on(self) -> None:
        log_dir = os.path.join(self.dir, "warm")
        warm = (
            "warm_start.reset_adam=true",
            "warm_start.learning_rate=3e-4",
            "warm_start.lr_warmup_iterations=4",
        )
        trainer.main(flags(log_dir, 2, *warm))
        first = rows(log_dir)
        self.assertEqual(first[0]["WarmStart/started"], 1.0)
        self.assertNotIn("WarmStart/started", first[1])
        saved = trainer.load_checkpoint(os.path.join(log_dir, "model_1.pt"))
        self.assertEqual(saved["warm_start"]["started_at"], 0)
        self.assertEqual(saved["warm_start"]["lr_target"], 3e-4)

        trainer.main(flags(log_dir, 3, *warm))
        resumed = rows(log_dir)[-1]
        self.assertNotIn("WarmStart/started", resumed)
        self.assertLess(resumed["Loss/learning_rate"], 3e-4)

    def test_dagger_ppo_hands_a_scripted_teachers_actor_to_the_trainers_ppo(
        self,
    ) -> None:
        log_dir = os.path.join(self.dir, "dagger_ppo")
        teacher = os.path.join(self.dir, "reach_teacher.json")
        with open(teacher, "w") as f:
            json.dump(REACH_TEACHER, f)
        dagger = (
            f"dagger.teacher_policy={teacher}",
            "dagger.dagger_iterations=1",
            "dagger.critic_warmup=1",
            "dagger.bc_mini_batches=2",
            "warm_start.reset_adam=true",
        )
        trainer.main(
            ["dagger_ppo", *flags(log_dir, 3, *dagger, lab=REACH)], CountingTraining()
        )
        logged = rows(log_dir)
        self.assertEqual([r["DaggerPpo/phase"] for r in logged], [0.0, 1.0, 2.0])
        self.assertGreater(logged[0]["DaggerPpo/labeled"], 0.0)
        self.assertTrue(math.isfinite(logged[0]["Loss/bc_mean"]))
        self.assertNotIn("Counting/updates", logged[0])
        self.assertEqual(
            [(r["Counting/updates"], r["Counting/warm"]) for r in logged[1:]],
            [(1.0, 0.0), (2.0, 1.0)],
        )
        self.assertNotIn("WarmStart/started", logged[1])
        self.assertEqual(logged[2]["WarmStart/started"], 1.0)

    def test_a_learn_file_may_name_the_kl_penalty_ppo(self) -> None:
        log_dir = os.path.join(self.dir, "kl")
        trainer.main(flags(log_dir, 1, *KL_PENALTY))
        row = rows(log_dir)[-1]
        self.assertTrue(0.0 < row["Loss/update_fraction"] <= 1.0)
        self.assertTrue(math.isfinite(row["Loss/kl"]))


class RecordingCheckpointHook:
    """Records each save, with whether its ``.pt`` was there before and after it, and each load,
    with the iteration it restored."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    @contextmanager
    def track_checkpoint_save(self, path: str, iteration: int) -> Iterator[None]:
        before = os.path.exists(path)
        yield
        name = os.path.basename(path)
        self.events.append(("save", name, iteration, before, os.path.exists(path)))

    @contextmanager
    def track_checkpoint_load(self, path: str) -> Iterator[list[int]]:
        loaded: list[int] = []
        self.events.append(("load", os.path.basename(path), loaded))
        yield loaded


class BasicCollector:
    """A `Collector.set_policy` stub receiving lowered `CollectorPolicy` values."""

    def __init__(self) -> None:
        self.paths: list[str | None] = []
        self.versions: list[int] = []

    def set_policy(
        self,
        policy: sdl.CollectorPolicy,
        *,
        version: int = 0,
    ) -> None:
        self.paths.append(policy.policy_path)
        self.versions.append(version)


class SetPolicyTest(unittest.TestCase):
    def test_a_collector_without_batched_argument_takes_a_policy(self) -> None:
        basic = SimpleNamespace(collector=BasicCollector())
        Runner._set_policy(cast(Runner, basic), Policy("a.superdex_policy"), -1)
        self.assertEqual(basic.collector.paths, ["a.superdex_policy"])
        self.assertEqual(basic.collector.versions, [-1])

    def test_a_batched_policy_reaches_a_collector_that_takes_it(self) -> None:
        seen: list[tuple[Any, int]] = []

        class _BatchedCollector:
            def set_policy(self, policy: Any, *, version: int = 0) -> None:
                seen.append((policy, version))

        batched_runner = SimpleNamespace(collector=_BatchedCollector())
        batched = object()
        with mock.patch.object(
            sdl, "CollectorPolicy", side_effect=lambda *a, **kw: (a, kw)
        ):
            Runner._set_policy(
                cast(Runner, batched_runner), Policy("", batched=batched), 3
            )
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][1], 3)
        self.assertIs(seen[0][0][1]["batched"], batched)


class RecordingCollector:
    """Collector stub recording all legacy `set_policy` arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple[str | None, dict[str, Any]]] = []

    def set_policy(self, policy_path: str | None = None, **kwargs: Any) -> None:
        self.calls.append((policy_path, kwargs))


class PolicyBindTest(unittest.TestCase):
    def test_bind_receives_exact_collector_and_version_and_skips_legacy_path(
        self,
    ) -> None:
        collector = RecordingCollector()
        fake_runner = SimpleNamespace(collector=collector)
        seen: list[tuple[sdl.Collector, int]] = []

        def bind_policy(c: sdl.Collector, version: int) -> None:
            seen.append((c, version))

        for policy, version in (
            (Policy(bind=bind_policy), 7),
            (Policy(path="", bind=bind_policy), 11),
        ):
            Runner._set_policy(cast(Runner, fake_runner), policy, version)

        self.assertEqual(len(seen), 2)
        self.assertIs(seen[0][0], collector)
        self.assertEqual(seen[0][1], 7)
        self.assertIs(seen[1][0], collector)
        self.assertEqual(seen[1][1], 11)
        self.assertEqual(collector.calls, [])

    def test_bind_coexists_with_prepare_in_start_window(self) -> None:
        events: list[tuple[Any, ...]] = []
        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)
            zero_policy = write_zero_policy(
                os.path.join(d, "zero.superdex_policy"), spec
            )

            class BindAlgorithm(StubAlgorithm):
                def policy(self, path: str, explore: bool) -> Policy:
                    def bind(c: sdl.Collector, version: int) -> None:
                        events.append(
                            ("bind", c is collector, version, runner.stream_open)
                        )
                        c.set_policy(zero_policy, version=version)

                    def prepare(frame_slots: int) -> None:
                        events.append(("prepare", frame_slots))

                    return Policy(bind=bind, prepare=prepare)

            runner = Runner(
                "wuji_reorient",
                RunConfig(),
                collector,
                BindAlgorithm(spec),
                num_envs=2,
                steps_per_env=2,
                out_dir=d,
            )
            runner.collect(3)

        self.assertEqual(events, [("bind", True, 3, True), ("prepare", 2)])

    def test_bind_rejects_every_non_default_legacy_flat_field(self) -> None:
        calls: list[tuple[sdl.Collector, int]] = []

        def bind_policy(c: sdl.Collector, version: int) -> None:
            calls.append((c, version))

        fake_runner = SimpleNamespace(collector=RecordingCollector())
        legacy_cases: list[tuple[str, Any]] = [
            ("path", "a.superdex_policy"),
            ("action_std", [0.1]),
            ("sample", True),
            ("teacher_policy", "teacher.json"),
            ("expert_fraction", 0.25),
            ("mlp", cast(sdl.MlpPolicy, object())),
            ("batched", object()),
            ("teacher_episode_fraction", 0.5),
            ("tanh_scale", [1.0]),
            ("spec", PolicySpec(path="b.superdex_policy")),
        ]
        self.assertEqual(
            {name for name, _ in legacy_cases},
            {f.name for f in fields(Policy) if f.name not in ("bind", "prepare")},
        )
        for field_name, value in legacy_cases:
            with self.subTest(field=field_name):
                with self.assertRaisesRegex(ValueError, field_name):
                    Policy(bind=bind_policy, **{field_name: value})

                mutated = Policy(bind=bind_policy)
                setattr(mutated, field_name, value)
                with self.assertRaisesRegex(ValueError, field_name):
                    Runner._set_policy(cast(Runner, fake_runner), mutated, 0)

        for field_name in ("action_std", "tanh_scale"):
            for empty in ((), np.array([], dtype=np.float32)):
                with self.subTest(field=field_name, empty=type(empty).__name__):
                    policy = Policy(bind=bind_policy, **{field_name: cast(Any, empty)})
                    policy._validate_bind()
            for nonempty in ((0.1,), np.array([0.1, 0.2], dtype=np.float32)):
                with self.subTest(field=field_name, nonempty=type(nonempty).__name__):
                    with self.assertRaisesRegex(ValueError, field_name):
                        Policy(bind=bind_policy, **{field_name: cast(Any, nonempty)})

        self.assertEqual(calls, [])

    def test_bind_mutation_fails_before_opening_stream_in_start_window(self) -> None:
        calls: list[tuple[sdl.Collector, int]] = []
        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)

            class MutatingBindAlgorithm(StubAlgorithm):
                def policy(self, path: str, explore: bool) -> Policy:
                    def bind(c: sdl.Collector, version: int) -> None:
                        calls.append((c, version))

                    policy = Policy(bind=bind)
                    policy.path = "late_mutation.superdex_policy"
                    return policy

            runner = Runner(
                "wuji_reorient",
                RunConfig(),
                collector,
                MutatingBindAlgorithm(spec),
                num_envs=2,
                steps_per_env=2,
                out_dir=d,
            )
            with self.assertRaisesRegex(ValueError, "path"):
                runner.collect(0)
            self.assertFalse(runner.stream_open)
            self.assertEqual(calls, [])

    def test_bind_works_in_evaluation_without_opening_training_stream(self) -> None:
        events: list[tuple[Any, ...]] = []
        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)
            zero_policy = write_zero_policy(
                os.path.join(d, "zero.superdex_policy"), spec
            )

            class EvalBindAlgorithm(StubAlgorithm):
                def policy(self, path: str, explore: bool) -> Policy:
                    def bind(c: sdl.Collector, version: int) -> None:
                        events.append(
                            ("bind", c is collector, version, runner.stream_open)
                        )
                        c.set_policy(zero_policy, version=version)

                    def prepare(frame_slots: int) -> None:
                        events.append(("prepare", frame_slots))

                    return Policy(bind=bind, prepare=prepare)

            runner = Runner(
                "wuji_reorient",
                RunConfig(eval_episodes=1),
                collector,
                EvalBindAlgorithm(spec),
                num_envs=2,
                steps_per_env=2,
                out_dir=d,
            )
            runner.evaluate()
            runner.evaluate_policy(runner.algorithm.policy("", False))
            self.assertFalse(runner.stream_open)

        self.assertEqual(
            events,
            [
                ("bind", True, -1, False),
                ("prepare", 0),
                ("bind", True, -1, False),
                ("prepare", 0),
            ],
        )

    def test_ppo_validate_training_policy_rejects_bind(self) -> None:
        def bind_policy(c: sdl.Collector, version: int) -> None:
            pass

        with self.assertRaisesRegex(ValueError, r"Policy\.bind"):
            Ppo.validate_training_policy(Policy(bind=bind_policy))

    def test_dagger_ppo_rejects_bound_student_policy_in_dagger_phase(self) -> None:
        def bind_policy(c: sdl.Collector, version: int) -> None:
            pass

        bound = Policy(bind=bind_policy)
        alg = object.__new__(DaggerPpo)
        alg.cfg = DaggerPpoConfig(
            teacher_policy="teacher.json",
            dagger_iterations=2,
            critic_warmup=0,
            beta=0.5,
        )
        alg.teacher = "teacher.json"
        alg.iteration = 0
        alg.ppo = cast(Ppo, SimpleNamespace(policy=lambda path, explore: bound))

        with self.assertRaisesRegex(ValueError, "bind"):
            alg.policy("student.superdex_policy", True)

        self.assertIs(alg.policy("student.superdex_policy", False), bound)
        alg.iteration = 2
        self.assertIs(alg.policy("student.superdex_policy", True), bound)

    def test_default_flat_field_path_unchanged_when_bind_is_none(self) -> None:
        collector = RecordingCollector()
        fake_runner = SimpleNamespace(collector=collector)
        mlp = cast(sdl.MlpPolicy, object())
        batched = object()
        policy = Policy(
            "a.superdex_policy",
            action_std=[0.2],
            sample=True,
            expert_fraction=0.3,
            mlp=mlp,
            batched=batched,
            teacher_episode_fraction=0.4,
            tanh_scale=[1.5],
        )
        self.assertIsNone(policy.bind)
        with mock.patch.object(
            sdl, "CollectorPolicy", side_effect=lambda *a, **kw: (a, kw)
        ):
            Runner._set_policy(cast(Runner, fake_runner), policy, 5)
        self.assertEqual(len(collector.calls), 1)
        lowered, call_kwargs = collector.calls[0]
        self.assertEqual(call_kwargs, {"version": 5})
        args, kw = cast(tuple[tuple[Any, ...], dict[str, Any]], lowered)
        self.assertEqual(args, ("a.superdex_policy",))
        self.assertIs(kw["mlp"], mlp)
        self.assertIs(kw["batched"], batched)
        self.assertTrue(kw["exploration"].sample)
        self.assertEqual(kw["exploration"].action_std, (0.20000000298023224,))
        self.assertEqual(kw["exploration"].tanh_scale, (1.5,))
        self.assertIsNone(kw["teacher"].policy_path)
        self.assertAlmostEqual(kw["teacher"].expert_fraction, 0.3)
        self.assertAlmostEqual(kw["teacher"].episode_fraction, 0.4)

    def test_policy_spec_validation_and_lowering_through_runner(self) -> None:
        with self.assertRaisesRegex(ValueError, r"Policy\.spec"):
            Policy("a.superdex_policy", spec=PolicySpec(path="b.superdex_policy"))
        with self.assertRaisesRegex(ValueError, r"Policy\.bind"):
            Policy(
                bind=lambda c, v: None,
                spec=PolicySpec(path="b.superdex_policy"),
            )
        with self.assertRaisesRegex(ValueError, r"Policy\.bind"):
            Policy(bind=lambda c, v: None).to_spec()

        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)
            zero_policy = write_zero_policy(
                os.path.join(d, "zero.superdex_policy"), spec
            )

            class SpecAlgorithm(StubAlgorithm):
                def policy(self, path: str, explore: bool) -> Policy:
                    exploration = (
                        ExplorationSpec(
                            action_std=tuple([0.05] * spec.action_dim),
                            noise_hold_max=4,
                            noise_hold_zeta=2.0,
                        )
                        if explore
                        else ExplorationSpec()
                    )
                    return Policy(
                        spec=PolicySpec(path=zero_policy, exploration=exploration)
                    )

            runner = Runner(
                "wuji_reorient",
                RunConfig(eval_episodes=1),
                collector,
                SpecAlgorithm(spec),
                num_envs=2,
                steps_per_env=3,
                out_dir=d,
            )
            # Eval uses version -1 and leaves training streams closed.
            runner.evaluate()
            self.assertFalse(runner.stream_open)
            # Train runs with the iteration version and noise hold.
            w = runner.collect(7)
            self.assertTrue(runner.stream_open)
            self.assertEqual(int(w["episode.policy_version"][0]), 7)
            # Direct lowering matches the spec fields.
            cp = lower_policy_spec(
                PolicySpec(
                    path=zero_policy,
                    exploration=ExplorationSpec(
                        action_std=tuple([0.05] * spec.action_dim),
                        noise_hold_max=4,
                        noise_hold_zeta=1.5,
                    ),
                )
            )
            self.assertEqual(cp.exploration.noise_hold_max, 4)
            self.assertAlmostEqual(cp.exploration.noise_hold_zeta, 1.5, places=6)

    def test_ppo_and_dagger_compose_with_inspectable_policy_spec(self) -> None:
        valid_spec = Policy(
            spec=PolicySpec(
                path="student.superdex_policy",
                exploration=ExplorationSpec(
                    action_std=(0.1,),
                    noise_hold_max=6,
                    noise_hold_zeta=2.0,
                ),
            )
        )
        # PPO accepts a valid spec and still checks its fields.
        Ppo.validate_training_policy(valid_spec)

        with self.assertRaisesRegex(ValueError, "teacher_episode_fraction"):
            Ppo.validate_training_policy(
                Policy(
                    spec=PolicySpec(
                        path="student.superdex_policy",
                        teacher=TeacherSpec(
                            policy_path="teacher.json", episode_fraction=0.25
                        ),
                    )
                )
            )
        with self.assertRaisesRegex(ValueError, "tanh_scale"):
            Ppo.validate_training_policy(
                Policy(
                    spec=PolicySpec(
                        path="student.superdex_policy",
                        exploration=ExplorationSpec(tanh_scale=(0.5,)),
                    )
                )
            )
        with self.assertRaisesRegex(ValueError, "expert_fraction"):
            Ppo.validate_training_policy(
                Policy(
                    spec=PolicySpec(
                        path="student.superdex_policy",
                        teacher=TeacherSpec(
                            policy_path="teacher.json", expert_fraction=0.25
                        ),
                    )
                )
            )
        with self.assertRaisesRegex(ValueError, "tanh_offset"):
            Ppo.validate_training_policy(
                Policy(
                    spec=PolicySpec(
                        path="student.superdex_policy",
                        exploration=ExplorationSpec(tanh_offset=(0.1,)),
                    )
                )
            )

        # Dagger adds the teacher and keeps noise hold and prepare.
        prep_calls: list[int] = []
        student_with_prepare = Policy(
            spec=valid_spec.to_spec(),
            prepare=prep_calls.append,
        )
        alg = object.__new__(DaggerPpo)
        alg.cfg = DaggerPpoConfig(
            teacher_policy="teacher.json",
            dagger_iterations=1,
            critic_warmup=1,
            beta=0.4,
        )
        alg.teacher = "teacher.json"
        alg.iteration = 0
        alg.ppo = cast(
            Ppo,
            SimpleNamespace(
                policy=lambda path, explore: student_with_prepare,
                validate_training_policy=Ppo.validate_training_policy,
            ),
        )

        composed = alg.policy("student.superdex_policy", True)
        self.assertIsNotNone(composed.spec)
        composed_spec = composed.to_spec()
        self.assertEqual(composed_spec.path, "student.superdex_policy")
        self.assertEqual(composed_spec.exploration.noise_hold_max, 6)
        self.assertEqual(composed_spec.teacher.policy_path, "teacher.json")
        self.assertAlmostEqual(composed_spec.teacher.expert_fraction, 0.4)
        self.assertIs(composed.prepare, student_with_prepare.prepare)
        alg.validate_training_policy(composed)
        with self.assertRaisesRegex(ValueError, "expert_fraction"):
            Ppo.validate_training_policy(composed)

        # Conflicting teacher episode_fraction fails closed in DAgger phase.
        conflicting = Policy(
            spec=PolicySpec(
                path="student.superdex_policy",
                teacher=TeacherSpec(policy_path="other.json", episode_fraction=0.2),
            )
        )
        alg.ppo = cast(
            Ppo,
            SimpleNamespace(
                policy=lambda path, explore: conflicting,
                validate_training_policy=Ppo.validate_training_policy,
            ),
        )
        with self.assertRaisesRegex(ValueError, "already sets teacher mixing"):
            alg.policy("student.superdex_policy", True)

    def test_dagger_preserves_in_memory_mlp_and_batched_students_at_beta_zero(
        self,
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)
            zero_policy = write_zero_policy(
                os.path.join(d, "zero.superdex_policy"), spec
            )
            mlp = sdl.MlpPolicy(
                list(zip(collector.observation_names, collector.observation_widths)),
                list(zip(collector.action_names, collector.action_widths)),
                [
                    (
                        np.zeros((spec.action_dim, spec.observation_dim), np.float32),
                        [0.0] * spec.action_dim,
                        "identity",
                    )
                ],
            )
            std = np.full(spec.action_dim, 0.05, np.float32)

            # In-memory flat mlp student stays attached at beta=0 through real Runner.
            validate_calls: list[Policy] = []

            def counting_validate(p: Policy) -> None:
                validate_calls.append(p)
                Ppo.validate_training_policy(p)

            mlp_student = Policy(mlp=mlp, action_std=std, sample=False)
            alg = object.__new__(DaggerPpo)
            alg.cfg = DaggerPpoConfig(
                teacher_policy=zero_policy,
                dagger_iterations=2,
                critic_warmup=0,
                beta=0.0,
            )
            alg.teacher = zero_policy
            alg.iteration = 0
            alg.ppo = cast(
                Ppo,
                SimpleNamespace(
                    begin_iteration=lambda it: None,
                    policy=lambda path, explore: (
                        mlp_student if explore else Policy(mlp=mlp)
                    ),
                    validate_training_policy=counting_validate,
                ),
            )
            composed_mlp = alg.policy("ignored.superdex_policy", True)
            self.assertIs(composed_mlp.to_spec().mlp, mlp)
            self.assertEqual(composed_mlp.to_spec().teacher.expert_fraction, 0.0)

            runner = Runner(
                "wuji_reorient",
                RunConfig(),
                collector,
                alg,
                num_envs=1,
                steps_per_env=2,
                out_dir=d,
            )
            w = runner.collect(0)
            self.assertGreater(w.num_steps, 0)
            self.assertEqual(len(validate_calls), 1)
            self.assertTrue((w["driver"] == sdl.DRIVER_POLICY).all())

            # Flat batched student stays attached at beta=0 through Runner._start_window.
            fake_batched = object()
            prep_calls: list[int] = []
            batched_student = Policy(
                batched=cast(Any, fake_batched),
                action_std=std,
                sample=False,
                prepare=prep_calls.append,
            )
            alg.ppo = cast(
                Ppo,
                SimpleNamespace(
                    begin_iteration=lambda it: None,
                    policy=lambda path, explore: batched_student,
                    validate_training_policy=counting_validate,
                ),
            )
            events: list[tuple[Any, ...]] = []

            class BatchedRecordingCollector(RecordingCollector):
                def __getattr__(self, name: str) -> Any:
                    return getattr(collector, name)

                def open_stream(self, first: int, count: int) -> None:
                    events.append(("open_stream", first, count))

                def set_policy(self, policy_path: Any = None, **kwargs: Any) -> None:
                    super().set_policy(policy_path, **kwargs)
                    events.append(("set_policy", policy_path, kwargs))

                def start_window(self, steps: int, *, balance_from: int = 0) -> int:
                    events.append(("start_window", steps, balance_from))
                    return 1

            rec = BatchedRecordingCollector()
            batched_runner = Runner(
                "wuji_reorient",
                RunConfig(),
                cast(sdl.Collector, rec),
                alg,
                num_envs=1,
                steps_per_env=2,
                out_dir=d,
            )
            with mock.patch.object(
                sdl,
                "CollectorPolicy",
                side_effect=lambda *args, **kwargs: SimpleNamespace(
                    args=args, kwargs=kwargs
                ),
            ):
                batched_runner._start_window(0)
            self.assertEqual(len(validate_calls), 2)
            self.assertEqual(prep_calls, [1])
            self.assertEqual(
                [e[0] for e in events], ["open_stream", "set_policy", "start_window"]
            )
            lowered = cast(Any, rec.calls[0][0])
            self.assertIs(lowered.kwargs["batched"], fake_batched)
            self.assertEqual(lowered.kwargs["teacher"].policy_path, zero_policy)
            self.assertEqual(lowered.kwargs["teacher"].expert_fraction, 0.0)
            self.assertEqual(rec.calls[0][1]["version"], 0)

            # Without a custom validate_training_policy attribute, fallback still enforces PPO rules.
            alg.ppo = cast(
                Ppo, SimpleNamespace(policy=lambda path, explore: mlp_student)
            )
            with self.assertRaisesRegex(ValueError, "tanh_offset"):
                alg.validate_training_policy(
                    Policy(
                        spec=PolicySpec(
                            path=zero_policy,
                            exploration=ExplorationSpec(tanh_offset=(0.1,)),
                            teacher=TeacherSpec(
                                policy_path=zero_policy, expert_fraction=0.0
                            ),
                        )
                    )
                )

    def test_dagger_teacher_share_counts_only_driver_expert(self) -> None:
        w = Window(
            {
                "driver": np.array(
                    [
                        sdl.DRIVER_EXPERT,
                        sdl.DRIVER_REPLAY,
                        sdl.DRIVER_POLICY,
                        sdl.DRIVER_POLICY,
                    ],
                    dtype=np.uint8,
                ),
                "episode.steps": np.array([4], dtype=np.int64),
                "episode.t0": np.array([0], dtype=np.int64),
                "episode.outcome": np.array([0], dtype=np.int64),
                "valid.transition": np.ones(4, dtype=bool),
                "reward": np.zeros(4, dtype=np.float32),
            }
        )
        self.assertAlmostEqual(DaggerPpo._teacher_share(w), 0.25)

    def test_runner_dagger_phase_transitions_enforce_ppo_policy_validation(
        self,
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)
            zero_policy = write_zero_policy(
                os.path.join(d, "zero.superdex_policy"), spec
            )
            bad_policy: list[Policy] = [
                Policy(
                    spec=PolicySpec(
                        path=zero_policy,
                        exploration=ExplorationSpec(
                            action_std=tuple([0.05] * spec.action_dim),
                            tanh_scale=tuple([0.5] * spec.action_dim),
                            tanh_offset=tuple([0.1] * spec.action_dim),
                        ),
                    )
                )
            ]

            alg = object.__new__(DaggerPpo)
            alg.cfg = DaggerPpoConfig(
                teacher_policy=zero_policy,
                dagger_iterations=1,
                critic_warmup=1,
                beta=0.5,
            )
            alg.teacher = zero_policy
            alg.iteration = 0
            alg.ppo = cast(
                Ppo,
                SimpleNamespace(
                    begin_iteration=lambda it: None,
                    policy=lambda path, explore: (
                        bad_policy[0] if explore else Policy(zero_policy)
                    ),
                    validate_training_policy=Ppo.validate_training_policy,
                ),
            )

            runner = Runner(
                "wuji_reorient",
                RunConfig(eval_episodes=1),
                collector,
                alg,
                num_envs=1,
                steps_per_env=2,
                out_dir=d,
            )
            # Eval stays valid even when the training policy is invalid.
            runner.evaluate()
            # Reject affine exploration in dagger, critic_warmup, and ppo phases.
            for it in (0, 1, 2):
                with self.assertRaisesRegex(ValueError, "tanh_offset"):
                    runner.collect(it)
            # Reject opaque bind in critic_warmup and ppo phases.
            bad_policy[0] = Policy(bind=lambda c, v: None)
            for it in (1, 2):
                with self.assertRaisesRegex(ValueError, "bind"):
                    runner.collect(it)
            # Reject expert_fraction in critic_warmup and ppo phases.
            bad_policy[0] = Policy(
                spec=PolicySpec(
                    path=zero_policy,
                    teacher=TeacherSpec(policy_path=zero_policy, expert_fraction=0.5),
                )
            )
            for it in (1, 2):
                with self.assertRaisesRegex(ValueError, "expert_fraction"):
                    runner.collect(it)


class StubAlgorithm:
    """Minimal algorithm that records each ``state_dict()`` call's iteration."""

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec
        self.iteration = -1
        self.state_dict_calls: list[int] = []

    def begin_iteration(self, iteration: int) -> None:
        self.iteration = iteration

    def policy(self, path: str, explore: bool) -> Policy:
        return Policy(write_zero_policy(path, self.spec))

    def learn(self, w: Window) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        self.state_dict_calls.append(self.iteration)
        return {"step": self.iteration}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass


class CollectiveStubAlgorithm(StubAlgorithm):
    """Stub algorithm implementing ``CollectiveCheckpointing``."""

    def __init__(self, spec: EnvSpec, collective: bool) -> None:
        super().__init__(spec)
        self._collective = collective

    def uses_collective_checkpoint(self) -> bool:
        return self._collective


class StopOnIteration:
    """Stop flag that fires once the algorithm reaches `target`."""

    def __init__(self, alg: StubAlgorithm, target: int) -> None:
        self._alg = alg
        self._target = target

    @property
    def requested(self) -> bool:
        return self._alg.iteration >= self._target


class CollectiveCheckpointingTest(unittest.TestCase):
    def _run_rank(
        self,
        make_alg: Any,
        *,
        rank: int,
        world_size: int,
        iterations: range,
        save_interval: int,
        stop_on: int | None = None,
        peer_stop_on: int | None = None,
    ) -> tuple[bool, list[int], list[str], dict[str, int]]:
        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            alg = make_alg(EnvSpec.of(collector))

            def fake_gather(values: list[float], ws: int) -> list[list[float]]:
                rows = [list(values) for _ in range(ws)]
                if (
                    peer_stop_on is not None
                    and len(values) > 5
                    and alg.iteration >= peer_stop_on
                ):
                    rows[1 - rank][5] = 1.0
                return rows

            stop = StopOnIteration(alg, stop_on) if stop_on is not None else None
            with (
                mock.patch.object(run_module, "gather", side_effect=fake_gather),
                mock.patch.object(dist, "barrier"),
                mock.patch.object(dist, "all_reduce"),
            ):
                runner = Runner(
                    "wuji_reorient",
                    RunConfig(),
                    collector,
                    alg,
                    num_envs=2,
                    steps_per_env=2,
                    out_dir=d,
                    rank=rank,
                    world_size=world_size,
                )
                early = runner.run(iterations, save_interval=save_interval, stop=stop)
            model_files = sorted(f for f in os.listdir(d) if f.startswith("model_"))
            saved_steps = {
                f: int(torch.load(os.path.join(d, f), weights_only=True)["step"])
                for f in model_files
                if f.endswith(".pt")
            }
            return early, list(alg.state_dict_calls), model_files, saved_steps

    def test_collective_algorithm_gathers_on_all_ranks_and_writes_on_rank_0_only(
        self,
    ) -> None:
        early0, calls0, files0, saved0 = self._run_rank(
            lambda spec: CollectiveStubAlgorithm(spec, collective=True),
            rank=0,
            world_size=2,
            iterations=range(5),
            save_interval=2,
        )
        early1, calls1, files1, saved1 = self._run_rank(
            lambda spec: CollectiveStubAlgorithm(spec, collective=True),
            rank=1,
            world_size=2,
            iterations=range(5),
            save_interval=2,
        )
        self.assertFalse(early0)
        self.assertFalse(early1)
        self.assertEqual(calls0, [0, 2, 4])
        self.assertEqual(calls1, [0, 2, 4])
        self.assertEqual(saved0, {"model_0.pt": 0, "model_2.pt": 2, "model_4.pt": 4})
        self.assertEqual(files1, [])
        self.assertEqual(saved1, {})
        self.assertNotIn("model_1.pt", files0)
        self.assertNotIn("model_3.pt", files0)

    def test_non_collective_and_opt_out_algorithms_skip_state_dict_on_non_rank_0(
        self,
    ) -> None:
        spec = EnvSpec([("x", 3)], [("a", 2)], [])
        self.assertNotIsInstance(StubAlgorithm(spec), CollectiveCheckpointing)
        self.assertIsInstance(
            CollectiveStubAlgorithm(spec, collective=False), CollectiveCheckpointing
        )
        for make_alg in (
            StubAlgorithm,
            lambda s: CollectiveStubAlgorithm(s, collective=False),
        ):
            _, calls0, _, saved0 = self._run_rank(
                make_alg,
                rank=0,
                world_size=2,
                iterations=range(5),
                save_interval=2,
            )
            _, calls1, files1, _ = self._run_rank(
                make_alg,
                rank=1,
                world_size=2,
                iterations=range(5),
                save_interval=2,
            )
            self.assertEqual(calls0, [0, 2, 4])
            self.assertEqual(
                saved0, {"model_0.pt": 0, "model_2.pt": 2, "model_4.pt": 4}
            )
            self.assertEqual(calls1, [])
            self.assertEqual(files1, [])

    def test_collective_checkpoint_matches_cadence_on_early_stop(self) -> None:
        early0, calls0, _, saved0 = self._run_rank(
            lambda spec: CollectiveStubAlgorithm(spec, collective=True),
            rank=0,
            world_size=2,
            iterations=range(5),
            save_interval=10,
            peer_stop_on=1,
        )
        early1, calls1, files1, _ = self._run_rank(
            lambda spec: CollectiveStubAlgorithm(spec, collective=True),
            rank=1,
            world_size=2,
            iterations=range(5),
            save_interval=10,
            stop_on=1,
        )
        self.assertTrue(early0)
        self.assertTrue(early1)
        self.assertEqual(calls0, [0, 1])
        self.assertEqual(calls1, [0, 1])
        self.assertEqual(saved0, {"model_0.pt": 0, "model_1.pt": 1})
        self.assertEqual(files1, [])


class ParametersSha256Test(unittest.TestCase):
    def test_regular_tensors_and_optional_dtensor_fallback(self) -> None:
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
        other = torch.nn.Linear(4, 2)
        other.load_state_dict(model.state_dict())
        digest = parameters_sha256((model,))
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, parameters_sha256((other,)))
        with mock.patch.object(run_module, "_DTensor", None):
            self.assertEqual(digest, parameters_sha256((model,)))
        with torch.no_grad():
            other.weight[0, 0] += 1.0
        self.assertNotEqual(digest, parameters_sha256((other,)))

    def test_dtensor_parameters_and_buffers_hash_local_shards(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
        )
        try:
            mesh = init_device_mesh("cpu", (1,))
            torch.manual_seed(0)
            local_weight = torch.randn(4, 2)
            local_scale = torch.randn(2)

            plain = torch.nn.Module()
            plain.weight = torch.nn.Parameter(local_weight.clone())
            plain.register_buffer("scale", local_scale.clone())

            sharded = torch.nn.Module()
            sharded.weight = torch.nn.Parameter(
                DTensor.from_local(local_weight.clone(), mesh, [Shard(0)])
            )
            sharded.register_buffer(
                "scale", DTensor.from_local(local_scale.clone(), mesh, [Replicate()])
            )
            self.assertIsInstance(sharded.state_dict()["weight"], DTensor)
            self.assertIsInstance(sharded.state_dict()["scale"], DTensor)

            digest = parameters_sha256((sharded,))
            self.assertEqual(len(digest), 64)
            self.assertEqual(digest, parameters_sha256((plain,)))

            with torch.no_grad():
                sharded.weight.to_local()[0, 0] += 1.0
            self.assertNotEqual(digest, parameters_sha256((sharded,)))

            other_shard = torch.nn.Module()
            other_shard.weight = torch.nn.Parameter(
                DTensor.from_local(local_weight.clone() + 2.0, mesh, [Shard(0)])
            )
            other_shard.register_buffer(
                "scale", DTensor.from_local(local_scale.clone(), mesh, [Replicate()])
            )
            self.assertIsInstance(other_shard.state_dict()["weight"], DTensor)
            self.assertNotEqual(digest, parameters_sha256((other_shard,)))
        finally:
            dist.destroy_process_group()


def _init_weights_error_worker(
    rank: int,
    store_path: str,
    source: str,
    results: Any,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=3),
    )
    try:
        runner = Runner.__new__(Runner)
        runner.rank = rank
        runner.world_size = 2
        runner.algorithm = cast(Any, mock.Mock())
        with mock.patch.object(
            dist, "broadcast_object_list", wraps=dist.broadcast_object_list
        ) as broadcast:
            try:
                trainer._init_weights(runner, source, {})
                results[rank] = ("ok", "", broadcast.call_count)
            except Exception as exc:
                results[rank] = (type(exc).__name__, str(exc), broadcast.call_count)
    finally:
        dist.destroy_process_group()


class MultiRankInitWeightsErrorPropagationTest(unittest.TestCase):
    def test_init_weights_propagates_rank_zero_error_across_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing_init_weights.pt")
            store_path = os.path.join(tmp, "gloo_store")
            mgr = mp.get_context("spawn").Manager()
            results = mgr.dict()
            mp.spawn(
                _init_weights_error_worker,
                args=(store_path, missing, results),
                nprocs=2,
                join=True,
            )
            out = dict(results)
        self.assertEqual(out[0][0], "FileNotFoundError")
        self.assertEqual(out[0][2], 0)
        self.assertEqual(out[1][0], "RuntimeError")
        self.assertIn("loading initial weights failed on rank(s) [0]", out[1][1])
        self.assertEqual(out[1][2], 0)
