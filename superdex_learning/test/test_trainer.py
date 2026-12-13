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
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np
import torch
from superdex.learning import trainer
from superdex.learning.common.records import Window
from superdex.learning.common.run import (
    _episode_offset_from_words,
    _episode_offset_words,
    EnvSpec,
    Policy,
    Runner,
)
from superdex.learning.lab_files import copy_lab, find_up, read_lab, write_run_lab
from superdex.learning.ppo.ppo import default_config, Ppo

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

    def test_a_trainers_ppo_class_runs_the_updates(self) -> None:
        log_dir = os.path.join(self.dir, "counted")
        trainer.main(flags(log_dir, 2), CountingTraining())
        self.assertEqual([r["Counting/updates"] for r in rows(log_dir)], [1.0, 2.0])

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


class BasicCollector:
    """A `Collector.set_policy` without a `batched` argument."""

    def __init__(self) -> None:
        self.paths: list[str | None] = []

    def set_policy(
        self,
        policy_path: str | None = None,
        *,
        action_std: Any = (),
        sample: bool = False,
        version: int = 0,
        teacher_policy: str | None = None,
        expert_fraction: float = 0.0,
        mlp: Any = None,
        teacher_episode_fraction: float = 0.0,
        tanh_scale: Any = (),
    ) -> None:
        self.paths.append(policy_path)


class BatchedCollector(BasicCollector):
    """A `Collector.set_policy` that also takes a `batched` policy."""

    batched: Any = None

    def set_policy(self, *args: Any, batched: Any = None, **kwargs: Any) -> None:
        super().set_policy(*args, **kwargs)
        self.batched = batched


class SetPolicyTest(unittest.TestCase):
    def test_a_collector_without_batched_argument_takes_a_policy(self) -> None:
        basic = SimpleNamespace(collector=BasicCollector())
        Runner._set_policy(cast(Runner, basic), Policy("a.superdex_policy"), 0)
        self.assertEqual(basic.collector.paths, ["a.superdex_policy"])

    def test_a_batched_policy_reaches_a_collector_that_takes_it(self) -> None:
        batched_runner = SimpleNamespace(collector=BatchedCollector())
        batched = object()
        Runner._set_policy(cast(Runner, batched_runner), Policy("", batched=batched), 0)
        self.assertIs(batched_runner.collector.batched, batched)
