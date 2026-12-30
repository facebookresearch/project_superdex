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

"""The trainer loop every algorithm shares.

Per iteration: the algorithm hands its policy to the C++ Collector (PPO's MLP actor in memory,
other policies as a `.superdex_policy` file); the Collector runs a window of ``steps_per_env``
decisions per env (actions, observations, terminations, resets and randomization never run in
Python); the window comes back as episode pieces, with the algorithm's primary view and lazy
secondary channels (``Window`` or RSL-RL's [T, N] ``Grid``). Scalar telemetry carries the env's
C++ rewards, metrics and curriculum contributions without secondary wide buffers; the
algorithm learns; curricula push new globals for the next window (pooling every rank's
contributions, step by step, as mjlab updates them at each step's resets).

Curricula read one common decision clock, the decisions per env over all ranks; checkpoints carry
it and the curriculum's globals as mjlab's RSL-RL runner does
(``env_state.common_step_counter``, ``env_state.curriculum``).

``overlap_update`` (PPO; it changes learning) runs each window's update on a thread of its own
while the Collector collects the next window with the policy before that update: every window but
the run's first is learned by the policy one update newer than the one that collected it, and PPO
re-scores the window's log-probs, distribution parameters and values with the current actor and
critic (``ppo.fill_storage``). One thread at a time issues collectives, in the same order on every
rank (the logging thread, which adds each window to the episode log and writes the rank logs and
log rows, never does): the main thread pools a window (its decisions, the recipe's and the
curricula's collectives) before it starts the next window and the update, and then only drains the
Collector until the update's thread (normalizers, returns, gradients) has ended. The next window
starts after the one before it is pooled, so curricula and the recipe's globals do not lag. A
checkpoint is the state after its iteration's update, as without overlap: the window collected
meanwhile is left out, and a run resumed from the checkpoint collects it again with the
checkpoint's policy, opening its episodes past the IDs that window used.

``background_logging`` adds each window to the episode log and writes the rank logs and rank 0's
log rows on a thread of their own, off the iteration's critical path (`Runner._background`);
without it the main thread does, where it always did. Either way each is a phase of the thread
that runs it: ``episodes``, ``rank_log`` and ``log_row``.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import json
import logging
import math
import os
import socket
import statistics
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence, Sized
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, fields, MISSING
from enum import Enum
from typing import Any, Protocol, runtime_checkable

import numpy as np
import superdex.lab as sdl
import torch
import torch.distributed as dist
from superdex.lab.rollout.curriculum import CurriculumTracker
from superdex.lab.rollout.grid import Grid
from superdex.learning.common.budget import GlobalBudget
from superdex.learning.common.checkpoints import REPLAY
from superdex.learning.common.distributed import gather
from superdex.learning.common.episodes import EpisodeLog
from superdex.learning.common.evaluation import (
    check_evaluation_count,
    EVAL_FIRST,
    EVAL_SETUP_TIMEOUT_S,
    EvalContext,
    EvalCounts,
    evaluation_shard,
    EvaluationRound,
    periodic_metrics,
    success_rate,
)
from superdex.learning.common.hang import call_bounded, dump_stacks, HangWatchdog
from superdex.learning.common.log import RunLog, Sink
from superdex.learning.common.policy_contract import (
    PolicyContract,
    ProvidesPolicyContract,
)
from superdex.learning.common.profiler_scope import superdex_profiler_scope
from superdex.learning.common.records import Window, WindowBuilder
from superdex.learning.common.timings import close_left_open, shared, Span, trace_stem
from superdex.learning.lab_files import find_up

if sys.platform != "win32":
    import resource

_DTensor: type[Any] | None
try:
    from torch.distributed.tensor import DTensor as _DTensor
except ImportError:
    _DTensor = None

logger: logging.Logger = logging.getLogger(__name__)

EPISODE_STRIDE: int = 1 << 40
"""Each rank's training episode IDs start at rank * EPISODE_STRIDE."""

TRACE_FILE_BYTES: int = 4 << 20
"""A rank's trace goes on in a new file past this size (uncompressed), which keeps each file quick
to open in Perfetto and bounds what a hard kill keeps from ``--sync_dir``: it copies closed files
only (common/timings.py)."""

EVENT_TIMEOUT_S: float = 600.0
# A rank whose collect takes this many times the median rank's is logged as a straggler.
STRAGGLER_X: float = 2.0
"""Default for how long a window waits for its next Collector event before the run fails (superdex-train's
``--collector_event_timeout_s``). The clock is the wall's: a paused process (SIGSTOP) counts too."""

NONFINITE_CAUSES: tuple[str, ...] = (
    "action",
    "targets",
    "state",
    "termination",
    "bounds",
)
"""What was not finite when an episode ended as NonFinite (the record's ``failure``): the action,
the controllers' targets, the robot's or objects' state, or a termination's feature; or the state
left the lab's ``stateBounds`` (finite, but physically impossible)."""


def write_zero_policy(path: str, spec: EnvSpec) -> str:
    """Writes a policy file whose actions are zeros for `spec`'s observation to `path`; returns
    `path`."""
    inputs, outputs = spec.policy_features()
    action_dim = spec.action_dim
    data = {
        "inputs": inputs,
        "outputs": outputs,
        "layers": [
            {
                "weight": [[0.0] * spec.observation_dim for _ in range(action_dim)],
                "bias": [0.0] * action_dim,
                "activation": "identity",
            }
        ],
        "action": {"squash": "none", "scale": [1.0] * action_dim},
    }
    with open(path, "w") as f:
        json.dump(data, f)
    return path


@dataclass
class RunConfig:
    """Run options (a ``.superdex_learn``'s or ``--set``'s): extra record features, the action
    scale ((width, scale) per action feature, from the actor's outputs to the env's units, for
    tasks whose actions take physical units), evaluation every `eval_every` iterations (0:
    never) on `eval_episodes` fixed episodes, and recordings of every `record_every`-th checkpoint
    (0: never; common/record_worker.py): `record_episodes` play-variant episodes of at most
    `record_seconds` (0: the lab's), as a replay bundle too with `record_bundle` and an mp4 with
    `record_video`. `eval_envs` sets evaluation parallelism independently of training streams."""

    record: list[str] = field(default_factory=list)
    action_scale: list[tuple[int, float]] = field(default_factory=list)
    eval_every: int = 0
    eval_episodes: int = 500
    initial_eval: bool = False
    record_every: int = 0
    record_episodes: int = 1
    record_seconds: float = 0.0
    record_bundle: bool = False
    record_video: bool = False
    logical_training_streams: int = 0
    """Fixed number of startup DR streams; 0 keeps legacy slot/rank seeding."""
    eval_shard: bool = False
    eval_envs: int = 0
    """Simultaneous evaluation envs per rank; 0 uses the Collector worker count."""

    def __post_init__(self) -> None:
        if self.eval_every < 0 or self.eval_episodes < 1 or self.eval_envs < 0:
            raise ValueError("invalid evaluation cadence or environment count")
        if self.record_every < 0 or self.record_episodes < 1 or self.record_seconds < 0:
            raise ValueError("invalid recording cadence")
        if not 0 <= self.logical_training_streams < (1 << 31):
            raise ValueError("logical_training_streams must be a nonnegative int32")

    def evaluation_due(self, iteration: int, *, last: bool) -> bool:
        """Whether to score the policy after this update.

        Overrides must make the same choice on all ranks. Keep `eval_every` in
        sync with whether post-update evaluation can run: the trainer uses it
        and `initial_eval` to plan resources before the run.
        """
        return self.eval_every > 0 and (last or (iteration + 1) % self.eval_every == 0)


def evaluation_plan(
    collector: sdl.Collector,
    lab_index: int,
    rank: int,
    world_size: int,
    cfg: RunConfig,
    *,
    progress: EvaluationRound | None = None,
    setup_timeout_s: float = EVAL_SETUP_TIMEOUT_S,
) -> tuple[list[EvalContext], int, int]:
    """Find the local (first episode, count) and the resolved contexts for pooling results."""
    if world_size == 1:
        if cfg.eval_episodes < 1:
            raise ValueError("eval_episodes must be positive")
        return [(lab_index, "")], EVAL_FIRST, cfg.eval_episodes

    with (
        contextlib.nullcontext(progress)
        if progress is not None
        else EvaluationRound(
            rank,
            world_size,
            setup_timeout_s=setup_timeout_s,
            event_timeout_s=EVENT_TIMEOUT_S,
            scope="slots",
        )
    ) as round_:
        digest = hashlib.sha256(
            json.dumps(collector.evaluation_context).encode()
        ).hexdigest()
        contexts = round_.plan((lab_index, digest), cfg.eval_episodes, cfg.eval_shard)
        first, count = evaluation_shard(
            contexts, rank, cfg.eval_episodes, split=cfg.eval_shard
        )
        if progress is None:
            round_.commit()
        return contexts, first, count


class EvalSummaryCollector(Protocol):
    def eval_summary(self) -> tuple[str, list[str]]: ...


def eval_scores(collector: EvalSummaryCollector) -> dict[str, float]:
    """The evaluation episodes scored as superdex_eval scores them (`Collector.eval_summary`):
    ``eval/<metric>``, each metric's mean over the episodes, reduced per episode as the lab
    says, and ``eval/success_metric_rate``, the share of episodes whose lab ``successMetric``
    is above 0.5, for labs that set one (none for the others). A metric whose mean is not
    finite is left out, so the log gains no NaN or inf; the native scorer refuses to write a
    non-finite mean at all (OverflowError), and then this evaluation logs none of these keys
    rather than stopping the run. Used when one rank evaluates the whole manifest."""
    try:
        summary = json.loads(collector.eval_summary()[0])
    except (OverflowError, sdl.Error) as e:
        logger.warning("evaluation scores not logged: %s", e)
        return {}
    out = {
        f"eval/{name}": float(mean)
        for name, mean in summary.get("metrics", {}).items()
        if isinstance(mean, (int, float)) and math.isfinite(mean)
    }
    if str(summary.get("successSource", "")).startswith("metric:"):
        out["eval/success_metric_rate"] = float(summary["successRate"])
    return out


@dataclass(frozen=True)
class ExplorationSpec:
    """Inspectable action-exploration parameters lowered to ``sdl.ExplorationConfig``."""

    sample: bool = False
    action_std: tuple[float, ...] = ()
    tanh_scale: tuple[float, ...] = ()
    tanh_offset: tuple[float, ...] = ()
    noise_hold_max: int = 1
    noise_hold_zeta: float = 2.0


@dataclass(frozen=True)
class TeacherSpec:
    """Inspectable teacher labeling and mixing parameters lowered to ``sdl.TeacherConfig``."""

    policy_path: str = ""
    expert_fraction: float = 0.0
    episode_fraction: float = 0.0


@dataclass(frozen=True)
class PolicySpec:
    """Inspectable policy specification lowered through one native path to ``sdl.CollectorPolicy``."""

    path: str = ""
    mlp: sdl.MlpPolicy | None = None
    batched: Any = None
    exploration: ExplorationSpec = field(default_factory=ExplorationSpec)
    teacher: TeacherSpec = field(default_factory=TeacherSpec)


def lower_policy_spec(spec: PolicySpec) -> sdl.CollectorPolicy:
    """Lower an inspectable ``PolicySpec`` to a native ``sdl.CollectorPolicy``."""
    teacher_path = (
        find_up(spec.teacher.policy_path) if spec.teacher.policy_path else None
    )
    exploration = sdl.ExplorationConfig(
        sample=spec.exploration.sample,
        action_std=spec.exploration.action_std,
        tanh_scale=spec.exploration.tanh_scale,
        tanh_offset=spec.exploration.tanh_offset,
        noise_hold_max=spec.exploration.noise_hold_max,
        noise_hold_zeta=spec.exploration.noise_hold_zeta,
    )
    teacher = sdl.TeacherConfig(
        teacher_path,
        expert_fraction=spec.teacher.expert_fraction,
        episode_fraction=spec.teacher.episode_fraction,
    )
    batched: dict[str, Any] = (
        {"batched": spec.batched} if spec.batched is not None else {}
    )
    return sdl.CollectorPolicy(
        spec.path or None,
        mlp=spec.mlp,
        exploration=exploration,
        teacher=teacher,
        **batched,
    )


@dataclass
class Policy:
    """The policy the Collector acts with: a policy file (`path`), an in-memory `mlp`, an
    optional `batched` policy, an inspectable `spec`, or a custom `bind` hook.

    `prepare`, if set, is called once the policy is bound, before each window or evaluation, with
    the number of training streams whose frames to keep (0 for an evaluation)."""

    path: str = ""
    action_std: list[float] = field(default_factory=list)
    sample: bool = False
    teacher_policy: str = ""
    expert_fraction: float = 0.0
    mlp: sdl.MlpPolicy | None = None
    """The policy itself, made in memory, instead of the file at `path` (then empty)."""
    batched: Any = None
    prepare: Callable[[int], None] | None = None
    teacher_episode_fraction: float = 0.0
    """Share of training episodes driven by the teacher instead of the policy."""
    tanh_scale: list[float] = field(default_factory=list)
    """With bounds set, action_std is in pre-tanh units on policy-driven rows only."""
    bind: Callable[[sdl.Collector, int], None] | None = None
    """Low-level binding hook ``(collector, version) -> None`` (``version == -1`` for evaluation).

    Cannot be mixed with legacy flat fields or ``spec``. Callbacks must resolve relative policy or
    teacher paths themselves (e.g. via ``find_up``). Because ``bind`` is opaque to ``Runner`` and
    policy wrappers, ``Runner._start_window()`` reserves training streams before invoking it, and
    inspecting or wrapping callers such as ``Ppo.validate_training_policy()`` and
    ``DaggerPpo.policy()`` reject it."""
    spec: PolicySpec | None = None
    """Inspectable typed specification lowered via ``lower_policy_spec()``; cannot be mixed with
    legacy flat fields or ``bind``."""

    def __post_init__(self) -> None:
        self._validate_bind()

    def _non_default_flat_fields(self) -> list[str]:
        conflicts: list[str] = []
        for f in fields(self):
            if f.name in ("bind", "spec", "prepare"):
                continue
            value = getattr(self, f.name)
            if f.default is not MISSING:
                default = f.default
            elif f.default_factory is not MISSING:
                default = f.default_factory()
            else:
                default = MISSING
            if isinstance(default, (list, dict, set)) and len(default) == 0:
                is_set = (
                    len(value) > 0 if isinstance(value, Sized) else value != default
                )
            elif default is False:
                is_set = value is not False
            elif default is None:
                is_set = value is not None
            else:
                is_set = value != default
            if is_set:
                conflicts.append(f.name)
        return conflicts

    def _validate_bind(self) -> None:
        if self.bind is not None and self.spec is not None:
            raise ValueError("Policy.bind cannot be combined with Policy.spec")
        if self.bind is not None:
            conflicts = self._non_default_flat_fields()
            if conflicts:
                raise ValueError(
                    "Policy.bind cannot be combined with legacy flat fields: "
                    + ", ".join(conflicts)
                )
        if self.spec is not None:
            conflicts = self._non_default_flat_fields()
            if conflicts:
                raise ValueError(
                    "Policy.spec cannot be combined with legacy flat fields: "
                    + ", ".join(conflicts)
                )

    def to_spec(self) -> PolicySpec:
        """Return an inspectable ``PolicySpec`` for this policy, rejecting opaque ``bind``."""
        self._validate_bind()
        if self.bind is not None:
            raise ValueError("Opaque Policy.bind hook has no inspectable PolicySpec")
        if self.spec is not None:
            return self.spec
        return PolicySpec(
            path=self.path,
            mlp=self.mlp,
            batched=self.batched,
            exploration=ExplorationSpec(
                sample=self.sample,
                action_std=tuple(self.action_std),
                tanh_scale=tuple(self.tanh_scale),
            ),
            teacher=TeacherSpec(
                policy_path=self.teacher_policy,
                expert_fraction=self.expert_fraction,
                episode_fraction=self.teacher_episode_fraction,
            ),
        )


class Algorithm(Protocol):
    """Optional ``rollout_view`` selects ``grid`` (the default) or ``segmented`` storage."""

    def policy(self, path: str, explore: bool) -> Policy: ...
    def learn(self, w: Window) -> dict[str, float]: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...


class Recipe(Protocol):
    """A recipe's part in the run (e.g. a curriculum of start states a trainer adds): globals to
    push before each window, each window's metrics, and its state in checkpoints."""

    def globals(self) -> dict[str, float]: ...

    def observe(
        self, w: Window, steps: int, clock: int, world_size: int
    ) -> dict[str, float]:
        """`steps`: the window's decisions and `clock` the decisions so far, the window's
        included, both of every rank."""
        ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict, clock: int) -> None: ...


@runtime_checkable
class HandsOverPolicy(Protocol):
    """An algorithm that hands the Collector its training windows' policy in memory
    (``Policy.mlp``) instead of writing a file each window; checkpoints and evaluations still
    write ``policy``'s files."""

    def acting_policy(self) -> Policy | None:
        """`policy(path, True)`'s policy without its file, or None when the algorithm cannot make
        it: the runner then calls `policy`."""
        ...


@runtime_checkable
class KeepsReplay(Protocol):
    """An algorithm whose checkpoints leave its replay out: the runner writes the replay to one
    rolling file beside the latest checkpoint (``checkpoints.REPLAY``), tagged with its
    iteration."""

    def save_replay(self, path: str, iteration: int) -> None: ...
    def load_replay(self, path: str, iteration: int) -> bool: ...


@runtime_checkable
class SupportsActorOnlyInit(Protocol):
    def load_actor_weights(self, state: dict[str, Any]) -> None: ...


@runtime_checkable
class ChecksObsNormalization(Protocol):
    def check_obs_normalization(
        self, state: Mapping[str, Any], source: str, *, actor_only: bool = False
    ) -> None: ...


@runtime_checkable
class TransactionalReplay(KeepsReplay, Protocol):
    """A `KeepsReplay` that can write its replay to files of its own. Each checkpoint then holds
    a locator of its rows, and a resume reads them before the weights load. With no locator
    (None), the rolling file is used.

    `Runner` calls `abort_replay_restore(staged)` if staging or weight loading fails before
    `commit_replay_restore(staged)` starts. Once `commit_replay_restore(staged)` is entered, it
    owns cleanup of `staged` on failure."""

    def prepare_replay_commit(
        self, directory: str, iteration: int
    ) -> dict[str, Any] | None: ...
    def stage_replay_restore(
        self, locator: Mapping[str, Any], directory: str, iteration: int
    ) -> Any: ...
    def commit_replay_restore(self, staged: Any) -> None: ...
    def abort_replay_restore(self, staged: Any) -> None: ...


@runtime_checkable
class CollectiveCheckpointing(Protocol):
    """An algorithm whose ``state_dict()`` runs collectives across all ranks."""

    def uses_collective_checkpoint(self) -> bool:
        """Whether ``state_dict()`` requires every rank to participate."""
        ...


class StopReason(Enum):
    """Why a run ended: normally (or still running), a preemption, or a failure."""

    NONE = 0
    PREEMPTED = 1
    FAILED = 2


@runtime_checkable
class CloseableAlgorithm(Protocol):
    """An algorithm holding resources past its run (threads, sockets, a remote learner): the
    runner calls ``close_training`` once when its run ends, on every exit, with why it ended and
    a ``time.monotonic()`` deadline to finish by."""

    def close_training(self, *, reason: StopReason, deadline: float) -> None: ...


def close_algorithm(
    algorithm: Algorithm,
    reason: StopReason = StopReason.NONE,
    timeout_s: float = 30.0,
) -> None:
    """Closes a `CloseableAlgorithm` within `timeout_s`; raises TimeoutError if it hangs."""
    if not isinstance(algorithm, CloseableAlgorithm):
        return
    deadline = time.monotonic() + timeout_s
    device = torch.cuda.current_device() if torch.cuda.is_initialized() else None

    def close() -> None:
        if device is not None:
            torch.cuda.set_device(device)
        algorithm.close_training(reason=reason, deadline=deadline)

    done, _ = call_bounded(close, timeout_s, name="close_training")
    if not done:
        raise TimeoutError(f"close_training did not finish in {timeout_s:.1f}s")


@runtime_checkable
class PendingUpdates(Protocol):
    """Apply pending updates before evaluation, checkpoint or policy export."""

    def prepare_snapshot(
        self, iteration: int, *, timeout_s: float | None = None
    ) -> None:
        """Raises OSError if they do not arrive (TimeoutError after `timeout_s`), with the updates
        applied before intact: a run stopping early checkpoints those. Any other error may leave
        them half applied, so no run checkpoints after it."""
        ...


@runtime_checkable
class SupportsOverlapUpdate(Protocol):
    """An algorithm that can run ``learn`` while the Collector gathers the next window
    (``--overlap_update``)."""

    def check_overlap_update(self) -> None:
        """Raises ``ValueError`` when this algorithm cannot overlap updates with collection."""
        ...


@runtime_checkable
class PreparesWindow(Protocol):
    """Prepare this iteration before the collector receives its policy."""

    def prepare_window(self, iteration: int) -> None: ...


def input_features(
    observation: Sequence[tuple[str, int]], signatures: Sequence[str] = ()
) -> list[dict]:
    """A policy file's inputs: each observation feature's name and width, and its signature (the
    entry options that change what it reads under its name, e.g. ``normalizedLimits=hard``) when it
    has one, which the C++ policy check and DAgger's experts match."""
    inputs = []
    for i, (name, width) in enumerate(observation):
        feature: dict[str, Any] = {"name": name, "width": width}
        if i < len(signatures) and signatures[i]:
            feature["signature"] = signatures[i]
        inputs.append(feature)
    return inputs


@dataclass(frozen=True)
class ImageSpec:
    """A camera image of the lab (``superdex.lab``'s ``Collector.images``): its name, which a learn
    file's ``obs_groups`` read it by, its camera, its size after the lab's transform, and its frame
    history (the lab's ``history``: how many images, newest last, its group stacks along
    channels)."""

    name: str
    camera: str
    width: int
    height: int
    history: int = 1


@dataclass
class EnvSpec:
    observation: list[tuple[str, int]]
    action: list[tuple[str, int]]
    record: list[tuple[str, int]]
    critic: list[tuple[str, int]] = field(default_factory=list)
    """The env's critic channel; empty without one."""
    observation_signatures: list[str] = field(default_factory=list)
    """Each observation feature's signature (``Collector.observation_signatures``); empty for
    none, as past the list's end."""
    images: list[ImageSpec] = field(default_factory=list)
    """The lab's camera images in its order (``Collector.images``); empty for none."""

    @classmethod
    def of(cls, c: sdl.Collector) -> EnvSpec:
        return cls(
            list(zip(c.observation_names, c.observation_widths)),
            list(zip(c.action_names, c.action_widths)),
            list(zip(c.record_names, c.record_widths)),
            list(zip(c.critic_names, c.critic_widths)),
            list(c.observation_signatures),
            [ImageSpec(**image) for image in c.images],
        )

    @property
    def observation_dim(self) -> int:
        return sum(w for _, w in self.observation)

    @property
    def action_dim(self) -> int:
        return sum(w for _, w in self.action)

    def policy_features(self) -> tuple[list[dict], list[dict]]:
        return (
            input_features(self.observation, self.observation_signatures),
            [{"name": n, "width": w} for n, w in self.action],
        )

    def critic_inputs(self, w: Window) -> np.ndarray:
        return np.concatenate(
            [w["obs.actor"], *(w[f"rec.{n}"] for n, _ in self.record)], axis=1
        )

    @property
    def critic_dim(self) -> int:
        return self.observation_dim + sum(w for _, w in self.record)


@dataclass
class Collected:
    """A window collected while the previous update ran (``overlap_update``), with its collection
    seconds."""

    w: Window
    collect_s: float


class _LoggingStopped(RuntimeError):
    """A task the runner's logging thread did not run, because one before it failed."""


class Update:
    """`learn(w)` on a thread of its own (phase ``learn``), on the CUDA device current where it
    starts."""

    def __init__(self, learn: Callable[[Window], dict[str, float]], w: Window) -> None:
        self._learn = learn
        self._device = (
            torch.cuda.current_device() if torch.cuda.is_initialized() else None
        )
        self._metrics: dict[str, float] = {}
        self._error: BaseException | None = None
        self.learn_s = 0.0
        self._thread = threading.Thread(
            target=self._run, args=(w,), name="update", daemon=True
        )
        self._thread.start()

    def _run(self, w: Window) -> None:
        try:
            if self._device is not None:
                torch.cuda.set_device(self._device)
            with shared().phase("learn") as learning, superdex_profiler_scope("learn"):
                self._metrics = self._learn(w)
            self.learn_s = learning.seconds
        except BaseException as error:  # noqa: B036 -- join raises it on the caller's thread
            self._error = error

    def wait(self) -> None:
        """Waits for the update to end; logs what it raised."""
        self._thread.join()
        if self._error is not None:
            logger.error("the update failed too", exc_info=self._error)

    def join(self) -> dict[str, float]:
        """The update's metrics, once it has ended; raises what it raised."""
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._metrics


class CheckpointIoHook(Protocol):
    """Observes a run's checkpoint saves and resumes."""

    def track_checkpoint_save(
        self, path: str, iteration: int
    ) -> AbstractContextManager[None]: ...

    def track_checkpoint_load(self, path: str) -> AbstractContextManager[list[int]]:
        """Its value is a list that gets the checkpoint's iteration once the run is restored."""
        ...


class PolicyCaptureHook(Protocol):
    """Captures a detached policy at scheduled evaluation boundaries.

    Every rank enters ``capture_policy`` together inside ``Runner.agree``,
    including ranks with zero local evaluation slots, after pending updates
    drain and before ``Runner.evaluate``. Return ``True`` when capture handles
    the evaluation boundary alone (skipping local ``Runner.evaluate``), or
    ``False`` / ``None`` to run local ``Runner.evaluate`` afterward.
    """

    def capture_policy(
        self, algorithm: Algorithm, iteration: int, out_dir: str, rank: int
    ) -> bool | None: ...


@runtime_checkable
class SavesPolicy(Protocol):
    """Algorithm that writes its own deterministic policy artifact at ``stem``."""

    def save_policy(self, stem: str) -> str: ...


@runtime_checkable
class PreparesPolicyExport(Protocol):
    """Algorithm whose policy export requires an all-rank collective refresh first."""

    def prepare_policy_export(self) -> None: ...


def save_policy_file(algorithm: Algorithm, stem: str) -> str:
    """Export the deterministic policy at ``stem`` and return its written path."""
    if isinstance(algorithm, SavesPolicy):
        return algorithm.save_policy(stem)
    tmp = f"{stem}.superdex_policy.tmp"
    path = f"{stem}.superdex_policy"
    algorithm.policy(tmp, False)
    os.replace(tmp, path)
    return path


def _check_overlap_update(algorithm: Algorithm) -> None:
    if not isinstance(algorithm, SupportsOverlapUpdate):
        raise ValueError(f"{type(algorithm).__name__} does not support overlap_update")
    algorithm.check_overlap_update()


class Runner:
    checkpoint_hook: CheckpointIoHook | None = None
    """Brackets the run's checkpoint saves and its resume (the trainer sets it)."""
    capture_hook: PolicyCaptureHook | None = None
    """Captures a detached policy at scheduled evaluation boundaries on all ranks."""
    event_timeout_s: float = EVENT_TIMEOUT_S
    stop_drain_timeout_s: float = 10.0
    """How long a run stopping early waits for updates in flight, out of its scheduler's grace."""
    background_logging: bool = False
    """Whether the episode log's windows, the rank logs and rank 0's log rows run on a thread of
    their own (`_background`) instead of on the main thread (the trainer's
    ``--background_logging``)."""
    _before_next_window: tuple[dict, dict] | None = None
    """Under overlap, copies of the recipe's and curriculum's state from before the next window was
    prepared, for this iteration's checkpoint: a resume prepares that window itself."""
    _background_pool: ThreadPoolExecutor | None = None
    _logging_failure: BaseException | None = None
    """The first failure of the logging thread's work in this `run()`, after which it runs no
    more of it."""
    _defer_logging_failure: bool = False
    """Leave that failure to the next drain the ranks agree on, which only `run()` has."""
    success_sources: list[str] | None = None
    """Each evaluation lab's `lab_files.success_source`, by lab index (the trainer sets them):
    evaluations count a "metric" lab's successes by its successMetric, as superdex_eval does, and
    report no success rate for labs whose episodes cannot succeed. None: every lab's successes are
    its Success outcomes."""
    link: int = 0
    """Which link of its run this process is: 0 for the run's first, n after its n-th resume (the
    trainer sets it). A link n > 0 starts with a marker row in ``log.jsonl``, ``{"iteration": k,
    "event": "resume", "link": n, "source": resume_source}`` for a resume from iteration k's
    checkpoint, before its first row (iteration k + 1), and each of its rows carries ``link``;
    ``total_env_steps`` counts from 0 in every link."""
    resume_source: str = ""
    """Where a resumed link's checkpoint came from: the run directory, sync directory or
    --resume_from it was found in (the trainer sets it)."""
    stop_reason: StopReason = StopReason.NONE
    """Why the most recent `run()` ended."""
    close_timeout_s: float = 30.0
    _closed: bool = False
    close_timed_out: bool = False

    def __init__(
        self,
        task: str,
        cfg: RunConfig,
        collector: sdl.Collector,
        algorithm: Algorithm,
        num_envs: int,
        steps_per_env: int,
        out_dir: str,
        rank: int = 0,
        world_size: int = 1,
        budget: GlobalBudget | None = None,
        recipe: Recipe | None = None,
        overlap_update: bool = False,
        event_timeout_s: float = EVENT_TIMEOUT_S,
        hang_dump_s: float = 0.0,
        *,
        eval_envs: int | None = None,
        close_timeout_s: float = 30.0,
    ) -> None:
        """Trains `algorithm` on `num_envs` streams of `collector`'s env, of lab `task` (its name). Every window gives each
        env `steps_per_env` decisions; with a `budget`, windows instead stop once the ranks
        together took the budget's decisions, each env where it is. `overlap_update`: each update
        runs while the next window is collected (see the module's docstring). `event_timeout_s`: a
        window that waits that long for its next Collector event fails the run, after dumping every
        thread's stack. `hang_dump_s`: a phase of an iteration (collect, learn, the ranks' gather,
        evaluate, save) without progress that long dumps the stacks, once, and the run goes on
        (see common/hang.py); 0 for never. `close_timeout_s`: how long a `CloseableAlgorithm`
        gets to close when a run ends (see `close`)."""
        if overlap_update:
            _check_overlap_update(algorithm)
        self.task, self.cfg, self.collector = task, cfg, collector
        if eval_envs is None:
            eval_envs = min(cfg.eval_envs, cfg.eval_episodes)
        if eval_envs:
            collector.set_eval_envs(eval_envs)
        # The lab this rank runs among the run's labs, and the labs' names (evaluate).
        self.lab_index = 0
        self.lab_names = [task]
        view = getattr(algorithm, "rollout_view", "grid")
        if view not in ("grid", "segmented"):
            raise ValueError(f"unknown rollout_view {view!r}")
        self.rollout_view = view
        self.algorithm, self.num_envs, self.out = algorithm, num_envs, out_dir
        self.rank, self.world_size, self.budget = rank, world_size, budget
        self._overlap_update = overlap_update
        self.event_timeout_s = event_timeout_s
        self.hang_dump_s = hang_dump_s
        # Under a budget a fast rank may take up to twice its share, and streams advance level
        # past their share, so a stop there leaves them within about one decision of each other.
        self.window_steps = 2 * steps_per_env if budget is not None else steps_per_env
        self.balance_from = steps_per_env if budget is not None else 0
        self.policy_path = os.path.join(out_dir, f"policy_rank{rank}.superdex_policy")
        self.episode_stride = world_size if cfg.logical_training_streams else 1
        self.first_episode = self._first_training_episode(0)
        self.spec = EnvSpec.of(collector)
        self.steps_per_env = steps_per_env
        self.terms = tuple(
            len(names)
            for names in (
                collector.reward_names,
                collector.metric_names,
                collector.curriculum_names,
            )
        )
        """The envs' reward terms, metrics and curricula."""
        self.episodes = EpisodeLog(num_envs, collector.max_steps / collector.control_hz)
        self.envs_all = int(sum(row[0] for row in gather([num_envs], world_size)))
        self.env_steps = 0
        """Decisions this rank took."""
        self._curriculum_tracker = CurriculumTracker(
            collector, total_envs=self.envs_all, log=logger
        )
        self.recipe = recipe
        self.stream_open = False
        """Whether the Collector has reserved its training streams."""
        self.allocated_episodes = 0
        """Training episode IDs this rank allocated, from its first: a resume opens past them."""
        self.preempted: bool = False
        """Whether any rank requested preemption during the most recent `run()`."""
        self.stop_requested: bool = False
        """`preempted`, but still set once the run fails: its scheduler's grace runs out anyway."""
        self.close_timeout_s = close_timeout_s
        self._closed = False
        self.close_timed_out = False
        self.timings = shared()
        """The trainer's phases: the log row's seconds and its ``time/<phase>_s``."""
        self._logged: list[Future[None]] = []
        """The logging thread's work not yet waited for, in the order it runs."""

    @property
    def overlap_update(self) -> bool:
        """Whether each update runs while the next window is collected."""
        return self._overlap_update

    @overlap_update.setter
    def overlap_update(self, enabled: bool) -> None:
        if enabled:
            _check_overlap_update(self.algorithm)
        self._overlap_update = enabled

    @property
    def _background(self) -> ThreadPoolExecutor:
        """With `background_logging`, work no collective, window or update waits for, in order on
        a thread of its own: the episode log's windows, the rank logs and rank 0's log rows, each
        a phase of that thread (``episodes``, ``rank_log``, ``log_row``) and so on its own track
        of the trace. It reads only what it is handed and nothing else changes: copies of the
        window's pieces, term rewards, metrics and reward, a copy of the parameters, and rows
        built for it."""
        if self._background_pool is None:
            self._background_pool = ThreadPoolExecutor(
                1, thread_name_prefix="runner_logs"
            )
        return self._background_pool

    def _log_task(self, work: Callable[..., None], *args: Any) -> None:
        """Runs `work(*args)`: now, on this thread, without `background_logging`; with it, on the
        logging thread after the work submitted before it, unless any of that failed. The logging
        thread stops at its first failure, so it writes nothing after it, such as a log row after
        its rank log; `_drain_logs` raises the failure, and so does the next window's `_prepare`
        if it is known by then, before the next update starts."""
        if not self.background_logging:
            work(*args)
            return
        self._logged.append(self._background.submit(self._run_log_task, work, args))

    def _run_log_task(self, work: Callable[..., None], args: tuple[Any, ...]) -> None:
        if self._logging_failure is not None:
            raise _LoggingStopped("an earlier task failed") from self._logging_failure
        try:
            work(*args)
        except BaseException as error:  # noqa: B036 -- kept, then raised to the waiting thread
            self._logging_failure = error
            raise

    @property
    def decisions_all(self) -> int:
        """Decisions all ranks took; over envs_all, the common decision clock."""
        return self._curriculum_tracker.decisions_all

    @decisions_all.setter
    def decisions_all(self, value: int) -> None:
        self._curriculum_tracker.decisions_all = value

    @property
    def curriculum(self) -> dict[str, float]:
        """The globals' values, from the lab's defaults: what curricula set and checkpoints keep."""
        return self._curriculum_tracker.curriculum

    @property
    def warned_undeclared(self) -> bool:
        return self._curriculum_tracker.warned_undeclared

    @warned_undeclared.setter
    def warned_undeclared(self, value: bool) -> None:
        self._curriculum_tracker.warned_undeclared = value

    def _first_training_episode(self, offset: int) -> int:
        return offset + (
            self.rank
            if self.cfg.logical_training_streams
            else self.rank * EPISODE_STRIDE
        )

    @property
    def common_step_counter(self) -> int:
        """Decisions per env so far, over all ranks: the clock of curricula."""
        return self._curriculum_tracker.common_step_counter

    @superdex_profiler_scope("policy_handoff")
    def _set_policy(self, policy: Policy, version: int) -> None:
        """Hands `policy` to the Collector."""
        policy._validate_bind()
        if policy.bind is not None:
            policy.bind(self.collector, version)
            return
        self.collector.set_policy(
            lower_policy_spec(policy.to_spec()),
            version=version,
        )

    def _leave_policy(self) -> None:
        """Refresh the file for in-memory policies and learners drained after collection."""
        if isinstance(self.algorithm, (HandsOverPolicy, PendingUpdates)):
            self.algorithm.policy(self.policy_path, True)

    @superdex_profiler_scope("collect")
    def collect(self, iteration: int) -> Window:
        """Hands the Collector the current policy (in memory for a `HandsOverPolicy` algorithm,
        otherwise as its policy file) and collects one window with it, after pushing the recipe's
        globals; the window's ``grid`` is the same decisions by time and stream."""
        self._begin_iteration(iteration)
        return self._finish_window(iteration, self._start_window(iteration))

    def _begin_iteration(self, iteration: int) -> None:
        """The algorithm's ``begin_iteration`` (e.g. PPO's std schedule), if it has one, before the
        iteration's window and update; under ``overlap_update``, before the iteration's update and
        the next window, which the same policy collects meanwhile."""
        begin = getattr(self.algorithm, "begin_iteration", None)
        if begin is not None:
            begin(iteration)

    def _open_stream(self) -> None:
        if self.stream_open:
            return
        if self.cfg.logical_training_streams:
            self.collector.open_stream(
                self.first_episode,
                self.num_envs,
                episode_stride=self.episode_stride,
                logical_streams=self.cfg.logical_training_streams,
            )
        else:
            self.collector.open_stream(self.first_episode, self.num_envs)
        self.stream_open = True

    def _start_window(self, version: int, *, iteration: int | None = None) -> Grid:
        """Start the window. Under overlap its policy is one iteration behind."""
        step = version if iteration is None else iteration
        with self.agree(f"iteration {step}'s prepare_window"):
            if isinstance(self.recipe, PreparesWindow):
                if iteration is not None:
                    self._before_next_window = copy.deepcopy(
                        (
                            self.recipe.state_dict(),
                            self._curriculum_tracker.state_dict(),
                        )
                    )
                self.recipe.prepare_window(step)
        with self.timings.phase("policy_handoff"):
            policy = None
            if isinstance(self.algorithm, HandsOverPolicy):
                policy = self.algorithm.acting_policy()
            if policy is None:
                policy = self.algorithm.policy(self.policy_path, True)
            validate = getattr(self.algorithm, "validate_training_policy", None)
            if validate is not None:
                validate(policy)
            policy._validate_bind()
            # Reserve training slots before binding a batched or custom policy.
            needs_stream = (
                policy.batched is not None
                or policy.bind is not None
                or (policy.spec is not None and policy.spec.batched is not None)
            )
            if needs_stream:
                self._open_stream()
            self._set_policy(policy, version)
        values = self.recipe.globals() if self.recipe is not None else {}
        if values:
            self.collector.set_globals(values)
            self.curriculum.update(values)
        self._open_stream()
        if policy.prepare is not None:
            policy.prepare(self.num_envs)
        self.collector.start_window(self.window_steps, balance_from=self.balance_from)
        return Grid(
            self.window_steps,
            self.first_episode,
            self.spec.observation,
            self.num_envs,
            self.spec.action_dim,
            sum(w for _, w in self.spec.critic),
            self.terms,
            self.collector.max_steps,
            wide=getattr(self, "rollout_view", "grid") == "grid",
            store_policy_mean=bool(
                getattr(self.algorithm, "needs_grid_policy_mean", False)
            ),
            store_driver=bool(getattr(self.algorithm, "needs_grid_driver", False)),
            episode_stride=self.episode_stride,
        )

    def _finish_window(self, window: int, grid: Grid) -> Window:
        """Drains the started window, the run's `window`-th, into `grid`."""
        builder = WindowBuilder(
            grid, self.collector.record_names, self.collector.record_widths
        )
        filling = 0.0

        def add(event: Mapping[str, Any]) -> None:
            nonlocal filling
            start = time.perf_counter()
            builder.add(event)
            filling += time.perf_counter() - start

        try:
            with self.timings.phase("window"):
                if self.budget is None:
                    event = self._drain(add)
                else:
                    event = self.budget.drain(
                        self.collector, window, add, self.event_timeout_s
                    )
                self.timings.record("fill_grid", filling)
        except TimeoutError as stalled:
            dump_stacks(f"rank {self.rank}: {stalled}")
            raise
        if event["status"] != "complete":
            raise RuntimeError(
                f"Collector window {event['status']}: {event['failure']}"
            )
        highwater = int(event["allocated_training_episode_highwater"])
        self.allocated_episodes = (
            highwater
            + 1
            - (0 if self.cfg.logical_training_streams else self.rank * EPISODE_STRIDE)
        )
        with self.timings.phase("assemble"):
            if self.budget is None:
                grid.finish(int(event["decisions"]) // self.num_envs)
            else:
                grid.finish_ragged(int(event["decisions"]))
            return builder.finish()

    def _drain(self, add: Callable[[Mapping[str, Any]], None]) -> Mapping[str, Any]:
        while True:
            event = self.collector.pop_event(self.event_timeout_s)
            if event is None:
                raise TimeoutError(f"no Collector event in {self.event_timeout_s} s")
            if event["kind"] != "record":
                return event
            add(event)

    @superdex_profiler_scope("learn")
    def learn(self, w: Window) -> dict[str, float]:
        """The window's rewards, the algorithm's update, then curricula."""
        self._prepare(w)
        metrics = self.algorithm.learn(w)
        return self._metrics(w, metrics, self._pool(w))

    @superdex_profiler_scope("prepare")
    def _prepare(self, w: Window) -> None:
        """Before the window's update: its rewards, zero for invalid decisions, into the episode
        log (on the logging thread with `background_logging`; first, a failure of that thread's
        work already known)."""
        if self._logging_failure is not None and not self._defer_logging_failure:
            self._drain_logs()
        grid = w.telemetry
        assert grid is not None
        reward = grid.reward.copy()
        reward[grid.invalid] = 0.0
        grid.reward = reward
        window = grid
        if self.background_logging:
            # The update may change the window; the logging thread adds a copy of what it reads.
            window = copy.copy(grid)
            window.pieces = list(grid.pieces)
            window.term_rewards = grid.term_rewards.copy()
            window.metrics = grid.metrics.copy()
            reward = reward.copy()
        self._log_task(self._add_episodes, window, *self._window_terms(window), reward)

    def _add_episodes(
        self,
        grid: Grid,
        terms: Mapping[str, np.ndarray],
        metrics: Mapping[str, tuple[np.ndarray, str]],
        reward: np.ndarray,
    ) -> None:
        """The episode log's addition of a window, as phase ``episodes``."""
        with self.timings.phase("episodes"):
            self.episodes.add(grid, terms, metrics, reward)

    @superdex_profiler_scope("pool")
    def _pool(self, w: Window) -> dict[str, float]:
        """After the window's update (``overlap_update``: before it): every rank's decisions in it
        advance the common clock, the recipe observes it, and the curricula pool it and push their
        globals; returns the recipe's and the curricula's metrics."""
        grid = w.telemetry
        assert grid is not None
        decisions = int(grid.lengths.sum())
        window_all = int(sum(row[0] for row in gather([decisions], self.world_size)))
        self._before_next_window = None
        self._curriculum_tracker.advance(window_all)
        self.env_steps += decisions
        later = (
            self.recipe.observe(w, window_all, self.decisions_all, self.world_size)
            if self.recipe is not None
            else {}
        )
        return {**later, **self._update_curriculum(grid)}

    def _metrics(
        self, w: Window, update: dict[str, float], later: dict[str, float]
    ) -> dict[str, float]:
        """The iteration's metrics: the update's, the window's episode logs, then `later` (the
        recipe's and the curricula's)."""
        grid = w.telemetry
        assert grid is not None
        decisions = int(grid.lengths.sum())
        self._drain_logs(raise_failure=not self._defer_logging_failure)
        return {
            **update,
            # Rows past a stream's end (a ragged window) are invalid too.
            "Train/invalid_decisions": float(
                grid.invalid.sum() - (grid.steps * grid.envs - decisions)
            ),
            **self.episodes.summary(),
            **finished_episodes(w),
            **nonfinite_causes(grid),
            **later,
        }

    def _overlapped(
        self, it: int, collected: Collected | None, more: bool, *, step: int = 1
    ) -> tuple[Collected, dict[str, float], float, Collected | None]:
        """Iteration `it` under ``overlap_update``: window `it` (`collected` while the previous
        update ran, else collected now) is pooled; then, if `more`, the next window starts with the
        current policy, and the update learns window `it` on its own thread while this one drains
        the next window. Returns window `it`, the iteration's metrics, the update's seconds and the
        next window. Phases: ``collect``, ``learn`` (on the update's thread) and ``update_wait``."""
        timings = self.timings
        if collected is None:
            with timings.phase("collect") as collecting:
                w = self.collect(it)
            collected = Collected(w, collecting.seconds)
        w = collected.w
        self._prepare(w)
        later = self._pool(w)
        self._begin_iteration(it)
        nxt: Window | None = None
        next_it = it + step
        following = timings.phase("collect") if more else contextlib.nullcontext(Span())
        scope = superdex_profiler_scope("collect") if more else contextlib.nullcontext()
        with following as collecting, scope:
            grid = self._start_window(it, iteration=next_it) if more else None
            update = Update(self.algorithm.learn, w)
            try:
                if grid is not None:
                    nxt = self._finish_window(next_it, grid)
            except BaseException:
                # The update ends with the other ranks' before this rank stops.
                update.wait()
                raise
        upcoming = None if nxt is None else Collected(nxt, collecting.seconds)
        with timings.phase("update_wait") as waiting:
            metrics = update.join()
        versions = w["episode.policy_version"]
        policy_lag = float(it - int(versions.max())) if versions.size else 0.0
        later = {
            **later,
            "Overlap/policy_lag": policy_lag,
            "Overlap/update_wait_s": waiting.seconds,
        }
        return (
            collected,
            self._metrics(w, metrics, later),
            update.learn_s,
            upcoming,
        )

    def _window_terms(
        self, grid: Grid
    ) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, str]]]:
        """The window's terms as the episode log reads them: each reward term's [T, N] rewards
        (weight * value * dt), and each metric's [T, N] values and reduction by its log key, as
        mjlab names them: a metric term ``Episode_Metrics/<term>``, a command's metric (named
        ``<command>/<metric>``) ``Metrics/<command>/<metric>``."""
        c = self.collector
        rewards = {n: grid.term_rewards[..., k] for k, n in enumerate(c.reward_names)}
        metrics = {
            f"{'Metrics' if '/' in n else 'Episode_Metrics'}/{n}": (
                grid.metrics[..., m],
                reduce,
            )
            for m, (n, reduce) in enumerate(zip(c.metric_names, c.metric_reduce))
        }
        return rewards, metrics

    def _pool_curricula(self, grid: Grid) -> None:
        """Every rank's curriculum contributions summed per step of the window, then pooled in C++
        into the globals they set (or, setting none, values of their own name)."""
        sums = grid.curriculum.sum(axis=1, dtype=np.float64)

        def _reduce_sums(arr: np.ndarray) -> np.ndarray:
            rows = int(max(row[0] for row in gather([arr.shape[0]], self.world_size)))
            padded = torch.zeros((rows, arr.shape[1]), dtype=torch.float64)
            padded[: arr.shape[0]] = torch.from_numpy(arr)
            dist.all_reduce(padded)
            return padded.numpy()

        self._curriculum_tracker.pool(
            sums,
            reduce_sums=_reduce_sums if self.world_size > 1 else None,
        )

    def _update_curriculum(self, grid: Grid) -> dict[str, float]:
        """Pools the window's curriculum contributions of every rank and pushes the new globals to
        the Collector."""
        if self.terms[2] > 0:
            self._pool_curricula(grid)
            self._push_globals()
        return self._curriculum_tracker.metrics()

    def _push_globals(self) -> None:
        """Pushes the curriculum's values of the globals the envs declare. The values of logged-only
        curricula (no global) are logged and checkpointed, never pushed; other values the envs do
        not declare (e.g. from a checkpoint of another task) stay in the curriculum and its
        checkpoints, unpushed, with a warning."""
        self._curriculum_tracker.push_globals()

    eval_setup_timeout_s: float = EVAL_SETUP_TIMEOUT_S

    @superdex_profiler_scope("evaluate")
    def evaluate(self) -> dict[str, float]:
        """Evaluates each resolved lab's fixed reset IDs once, pooling episode counts across ranks."""
        if self.world_size == 1:
            contexts, first, count = evaluation_plan(
                self.collector, self.lab_index, self.rank, self.world_size, self.cfg
            )
            local = self._evaluate_shard(first, count)
            check_evaluation_count(self.rank, local, count)
            return {
                **periodic_metrics(
                    contexts, [local], self.lab_names, self.success_sources
                ),
                **self._eval_scores(),
            }

        with EvaluationRound(
            self.rank,
            self.world_size,
            setup_timeout_s=self.eval_setup_timeout_s,
            event_timeout_s=self.event_timeout_s,
        ) as progress:
            contexts, first, count = evaluation_plan(
                self.collector,
                self.lab_index,
                self.rank,
                self.world_size,
                self.cfg,
                progress=progress,
            )
            for lab, _ in contexts:
                if not 0 <= lab < len(self.lab_names):
                    raise ValueError(f"unknown evaluation lab index: {lab}")
            expected = [
                evaluation_shard(
                    contexts, r, self.cfg.eval_episodes, split=self.cfg.eval_shard
                )[1]
                for r in range(self.world_size)
            ]
            local = (
                self._evaluate_shard(first, count, progress)
                if count
                else EvalCounts(0, 0)
            )
            # Preserve the detailed scores for the legacy single-lab evaluation. In split mode
            # each rank has only a shard, not the complete score summary.
            scores = (
                self._eval_scores()
                if count and not self.cfg.eval_shard and len(set(contexts)) == 1
                else {}
            )
            metrics = periodic_metrics(
                contexts,
                progress.results(local, expected, scores=scores),
                self.lab_names,
                self.success_sources,
            )
            for scores in progress.result_scores:
                metrics.update(scores)
            progress.commit()
            return metrics

    def _evaluate_shard(
        self, first: int, count: int, progress: EvaluationRound | None = None
    ) -> EvalCounts:
        if progress is not None:
            progress.check_setup()
        policy = self.algorithm.policy(
            os.path.join(self.out, f"eval_rank{self.rank}.superdex_policy"), False
        )
        self._set_policy(policy, -1)
        if policy.prepare is not None:
            policy.prepare(0)
        if progress is not None:
            progress.check_setup()
        self.collector.start(first_episode=first, count=count)
        if progress is not None:
            progress.check_setup()
            progress.beat()

        def on_record(_: Mapping[str, Any]) -> None:
            if progress is not None:
                progress.beat()

        try:
            event = self._drain(on_record)
        except TimeoutError as stalled:
            dump_stacks(f"rank {self.rank}: {stalled}")
            raise
        if event["status"] != "complete":
            raise RuntimeError(f"evaluation {event['status']}: {event['failure']}")
        if event["episodes"] != count:
            raise RuntimeError(
                f"evaluation completed {event['episodes']} of {count} episodes"
            )
        outcomes = int(event["outcome_counts"][sdl.SUCCESS])
        metric = (
            self._metric_successes(count)
            if self.success_sources and self.success_sources[self.lab_index] == "metric"
            else None
        )
        return EvalCounts(outcomes, count, metric)

    def _metric_successes(self, count: int) -> int | None:
        """Successes by the lab's successMetric over `count` episodes, or None when the scorer
        gives no rate."""
        try:
            summary = json.loads(self.collector.eval_summary()[0])
        except (OverflowError, sdl.Error) as e:
            logger.warning(
                "rank %d: evaluation successMetric unavailable, returning None "
                "for per-lab outcome fallback: %s",
                self.rank,
                e,
            )
            return None
        source = str(summary.get("successSource", ""))
        if summary.get("episodes") != count or not source.startswith("metric:"):
            return None
        return round(float(summary["successRate"]) * count)

    def _eval_scores(self) -> dict[str, float]:
        return eval_scores(self.collector)

    @superdex_profiler_scope("evaluate")
    def evaluate_episodes(self, zero: bool = False) -> dict[str, Any]:
        """Runs the fixed evaluation episodes with the deterministic policy (with `zero`, zero
        actions) and scores them with superdex_eval's rules (`Collector.eval_summary`); fixed
        episode IDs give every policy the same resets.

        Returns `summary` (superdex_eval's: episodes, successRate with successWilson95, each
        metric's mean and median), `rows` (superdex_eval's, one per episode: outcome, failure,
        decisions, solver stats and each metric reduced as the lab says, plus `return`, the sum
        of its rewards) and `policy`. Raises RuntimeError if collection does not complete."""
        self.collector.validate_eval_scoring(EVAL_FIRST, self.cfg.eval_episodes)
        path = os.path.join(self.out, f"eval_rank{self.rank}.superdex_policy")
        policy = (
            Policy(write_zero_policy(path, self.spec))
            if zero
            else self.algorithm.policy(path, False)
        )
        self._set_policy(policy, -1)
        if policy.prepare is not None:
            policy.prepare(0)
        self.collector.start(first_episode=EVAL_FIRST, count=self.cfg.eval_episodes)
        returns: dict[int, float] = {}

        def add(record: Mapping[str, Any]) -> None:
            # An evaluation episode is one record (Collector::Start).
            returns[int(record["episode"])] = float(
                np.sum(record["reward"], dtype=np.float64)
            )

        event = self._drain(add)
        if event["status"] != "complete":
            raise RuntimeError(f"evaluation {event['status']}: {event['failure']}")
        summary, rows = self.collector.eval_summary()
        scored = [json.loads(row) for row in rows]
        for row in scored:
            row["return"] = returns[int(row["episode"])]
        return {
            "policy": "zero" if zero else "policy",
            "summary": json.loads(summary),
            "rows": scored,
        }

    def evaluate_policy(self, policy: Policy) -> tuple[float, float, float]:
        self._set_policy(policy, -1)
        if policy.prepare is not None:
            policy.prepare(0)
        self.collector.start(first_episode=EVAL_FIRST, count=self.cfg.eval_episodes)
        pieces = []
        event = self._drain(pieces.append)
        if event["status"] != "complete":
            raise RuntimeError(f"evaluation {event['status']}: {event['failure']}")
        return success_rate(pieces)

    def _uses_collective_checkpoint(self) -> bool:
        alg = getattr(self, "algorithm", None)
        return (
            self.world_size > 1
            and isinstance(alg, CollectiveCheckpointing)
            and alg.uses_collective_checkpoint()
        )

    @contextlib.contextmanager
    def agree(self, label: str, *, stop: Any = None) -> Iterator[None]:
        """All ranks enter, even those with no work. Share failures and stop requests
        before a peer can enter the next collective.
        """
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        votes = [float(error is not None), float(stop is not None and stop.requested)]
        try:
            ranks = gather(votes, self.world_size)
        except BaseException as cause:
            if error is not None:
                raise error from cause
            raise
        if any(vote[1] for vote in ranks):  # Even if a rank failed too.
            self.preempted = self.stop_requested = True
        if error is not None:
            raise error
        if failed := [rank for rank, vote in enumerate(ranks) if vote[0]]:
            raise RuntimeError(f"{label} failed on rank(s) {failed}")

    def _snapshot(self, iteration: int, *, stopping: bool = False) -> int:
        """Has a `PendingUpdates` algorithm apply its updates in flight; returns `iteration`. A
        failure raises, so nothing saves old weights as this iteration's. Only a run `stopping`
        early goes on without updates that do not arrive: its learner may be gone first, and its
        resume needs some checkpoint."""
        limit = self.stop_drain_timeout_s if stopping else None
        with self.agree(f"iteration {iteration}'s updates in flight"):
            if isinstance(self.algorithm, PendingUpdates):
                try:
                    self.algorithm.prepare_snapshot(iteration, timeout_s=limit)
                except OSError:
                    if not stopping:
                        raise
                    logger.exception("stopping without the updates in flight")
                finally:
                    if limit is not None and self.world_size > 1:
                        self._await_drains(limit)
        return iteration

    def _await_drains(self, timeout_s: float) -> None:
        """Waits up to `timeout_s` for the other ranks' drains, on the group's store: in the vote
        after it, a drain longer than ``--dist_timeout_s`` would fail the ranks already done."""
        store = dist.distributed_c10d._get_default_store()
        stops = store.add(f"runner_drains/stops/{self.rank}", 1)
        done = [f"runner_drains/{stops}/{rank}" for rank in range(self.world_size)]
        store.set(done[self.rank], "1")
        deadline = time.monotonic() + timeout_s
        while not store.check(done) and time.monotonic() < deadline:
            time.sleep(0.1)

    def close(self, reason: StopReason | None = None) -> None:
        """Closes a `CloseableAlgorithm` once (`reason`: why, by default the last run's), giving
        it `close_timeout_s`; raises TimeoutError if it is still closing then. The runner cannot
        run after."""
        if self._closed:
            return
        self._closed = True
        why = self.stop_reason if reason is None else reason
        try:
            close_algorithm(self.algorithm, reason=why, timeout_s=self.close_timeout_s)
        except TimeoutError:
            self.close_timed_out = True
            raise

    def _capture_policy(self, iteration: int, watchdog: HangWatchdog) -> bool:
        hook = self.capture_hook
        if hook is None:
            return False
        label = f"iteration {iteration}'s policy capture"
        watchdog.beat(label)
        handled = False
        with self.timings.phase("policy_capture"), self.agree(label):
            handled = bool(
                hook.capture_policy(self.algorithm, iteration, self.out, self.rank)
            )
        return handled

    def _checkpoint(
        self,
        it: int,
        ranks: list[list[float]],
        log: RunLog | None,
        watchdog: HangWatchdog,
    ) -> None:
        label = f"iteration {it}'s checkpoint"
        watchdog.beat(label)
        with self.agree(f"iteration {it}'s log drain"):
            self._drain_logs()
        with self.timings.phase("checkpoint"), self.agree(label):
            if isinstance(self.algorithm, PreparesPolicyExport):
                self.algorithm.prepare_policy_export()
            state = (
                self.algorithm.state_dict()
                if self._uses_collective_checkpoint()
                else None
            )
            if log is not None:
                offset = max(_episode_offset_from_words(*r[-2:]) for r in ranks)
                path = os.path.join(self.out, f"model_{it}.pt")
                self.save(path, it, offset, algorithm_state=state)

    @superdex_profiler_scope("checkpoint")
    def save(
        self,
        path: str,
        iteration: int,
        episode_offset: int | None = None,
        *,
        algorithm_state: Mapping[str, Any] | None = None,
    ) -> None:
        """A checkpoint: the algorithm's state (RSL-RL's layout for PPO) with ``iter`` and
        ``infos``, whose env state carries the common step counter and the curriculum as
        mjlab's RSL-RL runner does, plus the training episode IDs used so far per rank
        (`episode_offset`: global high-water in stable mode), the recipe's state and, for a
        `ProvidesPolicyContract` algorithm, its ``policy_contract``. Beside it go its env state
        as JSON (``.json``), the deterministic policy (``.superdex_policy``) and, for an algorithm
        that keeps its replay apart, the replay (``checkpoints.REPLAY``). Each file is replaced
        atomically and the ``.pt`` goes last, so a ``.pt`` is a whole checkpoint. Pass a
        pre-gathered `algorithm_state` when ``algorithm.state_dict()`` was already collected
        collectively across ranks."""
        hook = self.checkpoint_hook
        with (
            contextlib.nullcontext()
            if hook is None
            else hook.track_checkpoint_save(path, iteration)
        ):
            self._write_checkpoint(path, iteration, episode_offset, algorithm_state)

    def _write_checkpoint(
        self,
        path: str,
        iteration: int,
        episode_offset: int | None,
        algorithm_state: Mapping[str, Any] | None,
    ) -> None:
        recipe_state, env_state = self._before_next_window or (
            self.recipe.state_dict() if self.recipe is not None else None,
            self._curriculum_tracker.state_dict(),
        )
        offset = self.allocated_episodes if episode_offset is None else episode_offset
        infos: dict[str, Any] = {
            "env_state": env_state,
            "episode_offset": offset,
            "logical_training_streams": self.cfg.logical_training_streams,
            "env_steps": self.env_steps,
            "recipe": recipe_state,
        }
        if isinstance(self.algorithm, ProvidesPolicyContract):
            infos["policy_contract"] = self.algorithm.policy_contract().to_dict()
        stem = os.path.splitext(path)[0]
        directory = os.path.dirname(os.path.abspath(path))
        locator = None
        if isinstance(self.algorithm, TransactionalReplay):
            locator = self.algorithm.prepare_replay_commit(directory, iteration)
        if locator is not None:
            infos["replay_locator"] = locator
        elif isinstance(self.algorithm, KeepsReplay):
            self.algorithm.save_replay(os.path.join(directory, REPLAY), iteration)
        save_policy_file(self.algorithm, stem)
        with open(f"{stem}.json.tmp", "w", encoding="utf-8") as f:
            json.dump(
                {"iteration": iteration, "env_state": env_state}, f, sort_keys=True
            )
        os.replace(f"{stem}.json.tmp", f"{stem}.json")
        alg_state = (
            self.algorithm.state_dict() if algorithm_state is None else algorithm_state
        )
        state = {**alg_state, "iter": iteration, "infos": infos}
        torch.save(state, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)

    def _validate_policy_contract(
        self, saved: Mapping[str, Any], infos: Mapping[str, Any]
    ) -> None:
        if "policy_contract" not in infos:
            return
        if (raw := infos["policy_contract"]) is None:
            raise ValueError("checkpoint policy_contract is explicitly null")
        saved_contract = PolicyContract.from_dict(raw)
        if not isinstance(self.algorithm, ProvidesPolicyContract):
            return
        current = self.algorithm.policy_contract()
        try:
            saved_contract.validate_compatible(current)
        except ValueError:
            if (
                isinstance(self.algorithm, ChecksObsNormalization)
                and saved_contract.obs_normalization != current.obs_normalization
            ):
                self.algorithm.check_obs_normalization(saved, "the resumed checkpoint")
            raise

    def load_saved(
        self,
        saved: Mapping[str, Any],
        directory: str | None = None,
        *,
        eval_only: bool = False,
    ) -> int:
        """Restore the checkpoint and return its iteration. Evaluation restores the algorithm
        and environment state, but does not restore training streams, replay or recipe state."""
        infos = saved.get("infos") or {}
        self._validate_policy_contract(saved, infos)
        if not eval_only and (
            int(infos.get("logical_training_streams", 0))
            != self.cfg.logical_training_streams
        ):
            raise ValueError(
                "Cannot change logical_training_streams when resuming a checkpoint"
            )
        alg, locator = self.algorithm, infos.get("replay_locator")
        if eval_only or locator is None or not isinstance(alg, TransactionalReplay):
            alg.load_state_dict(dict(saved))
        else:
            self._load_with_replay(alg, saved, locator, directory)
            directory = None  # The rolling replay is not this checkpoint's.
        env_state = infos.get("env_state", {})
        self._curriculum_tracker.load_state_dict(env_state, push=False)
        if not eval_only:
            self._restore_training_state(infos, directory, int(saved["iter"]))
        if self.curriculum:
            self._push_globals()
        return int(saved["iter"])

    def _load_with_replay(
        self,
        alg: TransactionalReplay,
        saved: Mapping[str, Any],
        locator: Mapping[str, Any],
        directory: str | None,
    ) -> None:
        """Loads the weights on every rank, and the replay on the rank that has `directory`: rank
        0, which saved it. All ranks learn of a failure before the next step, as weights may load
        in a collective."""
        staged: Any | None = None
        try:
            with self.agree("reading the checkpoint's replay"):
                if directory is not None:
                    iteration = int(saved["iter"])
                    staged = alg.stage_replay_restore(locator, directory, iteration)
            with self.agree("loading the checkpoint's weights"):
                self.algorithm.load_state_dict(dict(saved))
        except BaseException:
            if staged is not None:
                alg.abort_replay_restore(staged)
            raise
        with self.agree("restoring the checkpoint's replay"):
            if staged is not None:
                alg.commit_replay_restore(staged)

    def _restore_training_state(
        self, infos: Mapping[str, Any], directory: str | None, iteration: int
    ) -> None:
        if directory is not None and isinstance(self.algorithm, KeepsReplay):
            replay = os.path.join(directory, REPLAY)
            if self.algorithm.load_replay(replay, iteration):
                logger.info("resumed the replay from %s", replay)
            else:
                logger.warning(
                    "no replay of checkpoint %d in %s: starting a new replay",
                    iteration,
                    directory,
                )
        self.allocated_episodes = int(infos.get("episode_offset", 0))
        self.first_episode = self._first_training_episode(self.allocated_episodes)
        self.env_steps = int(infos.get("env_steps", 0))
        if self.recipe is not None and infos.get("recipe"):
            self.recipe.load_state_dict(infos["recipe"], self.decisions_all)

    def _trace_from(self, it: int) -> None:
        """This rank's phases from iteration `it` on go to a new trace file,
        ``trace/rank<k>-it<it>-<unix time>.json.gz`` once closed (common/timings.py)."""
        self.timings.trace_to(
            trace_stem(os.path.join(self.out, "trace"), self.rank, it),
            self.rank,
            f"rank {self.rank} {socket.gethostname()}",
        )

    def _next_trace_file(self, it: int) -> None:
        """Iteration `it` starts a new trace file once the open one has passed TRACE_FILE_BYTES."""
        if self.timings.trace_bytes >= TRACE_FILE_BYTES:
            self._trace_from(it)

    def run(  # noqa: C901
        self,
        iterations: range,
        save_interval: int,
        stop: Any = None,
        sink: Sink | None = None,
        *,
        save_final: bool = True,
    ) -> bool:
        """Run `iterations` and return whether a stop cut the run short. A stop always
        checkpoints; `save_final` also saves the last iteration outside the interval.
        Drain pending updates before evaluation, checkpoint and policy export.
        Ranks share failures at common boundaries and check for a stop after evaluation.
        Rank 0 writes the run log and checkpoints. Each rank leaves its policy file.
        With overlap, `collect_s` covers this window (collected during the previous
        iteration after the first) and `learn_s` covers this window's update.
        """
        if self._closed:
            raise RuntimeError(
                "the runner has closed its algorithm: it cannot run again"
            )
        if self.overlap_update:
            _check_overlap_update(self.algorithm)
        early = False
        self.preempted, self.stop_reason = False, StopReason.NONE
        self.stop_requested = False
        self._logged = []
        self._logging_failure = None
        log: RunLog | None = None
        failing = False
        with HangWatchdog(self.hang_dump_s, self.rank) as watchdog:
            try:
                self._defer_logging_failure = self.world_size > 1
                with self.agree("the run log"):
                    log = RunLog(self.out, sink) if self.rank == 0 else None
                    if log is not None and self.link and iterations:
                        log.mark(
                            {
                                "iteration": iterations.start - 1,
                                "event": "resume",
                                "link": self.link,
                                "source": self.resume_source,
                            }
                        )

                it, snapshot_at = iterations.start - 1, None
                if self.cfg.initial_eval and iterations.start == 0:
                    watchdog.beat("the initial evaluation")
                    # The camera policy cannot grow after evaluation loads its parameters.
                    if iterations:
                        self._open_stream()
                    snapshot_at = self._snapshot(it)
                    initial = (
                        {} if self._capture_policy(it, watchdog) else self.evaluate()
                    )
                    with self.agree("the initial log"):
                        if log is not None:
                            log.write({"iteration": -1, **initial}, -1)
                total_steps = 0
                upcoming: Collected | None = None
                timings = self.timings
                close_left_open(os.path.join(self.out, "trace"), self.rank)
                self._trace_from(iterations.start)
                timings.lap("iteration")
                timings.take()
                cpu_s = time.process_time()
                for it in iterations:
                    self._next_trace_file(it)
                    if self.overlap_update:
                        watchdog.beat(f"iteration {it}'s collect and update")
                        current, metrics, learn_s, upcoming = self._overlapped(
                            it, upcoming, it != iterations[-1], step=iterations.step
                        )
                        w, collect_s = current.w, current.collect_s
                        del current
                        wait_s = 0.0
                    else:
                        watchdog.beat(f"iteration {it}'s collect")
                        cpu = time.process_time()
                        with timings.phase("collect") as collecting:
                            w = self.collect(it)
                        metrics_cpu = time.process_time() - cpu
                        watchdog.beat(f"iteration {it}'s update")
                        waiting = Span()
                        with timings.phase("learn") as learning:
                            if self.world_size > 1:
                                # The update's first all-reduce would wait here anyway.
                                with timings.phase("rank_wait") as waiting:
                                    dist.barrier()
                            metrics = self.learn(w)
                        metrics["Perf/collect_cpu_s"] = metrics_cpu
                        collect_s, learn_s = collecting.seconds, learning.seconds
                        wait_s = waiting.seconds
                    iteration_s = timings.lap("iteration")
                    phases = timings.take()
                    busy_cpus = (time.process_time() - cpu_s) / iteration_s
                    cpu_s = time.process_time()
                    grid = w.telemetry
                    assert grid is not None
                    decisions, sim_s = int(grid.lengths.sum()), grid.sim_s
                    del w, grid
                    local = [
                        collect_s,
                        learn_s,
                        iteration_s,
                        decisions,
                        sim_s,
                        float(stop is not None and stop.requested),
                        float(self.lab_index),
                        float(_log_suppressed(it)),
                        wait_s,
                        busy_cpus,
                        peak_rss_gb(),
                        *_episode_offset_words(self.allocated_episodes),
                    ]
                    watchdog.beat(f"iteration {it}'s gather across ranks")
                    ranks = gather(local, self.world_size)
                    stopped = any(r[5] for r in ranks)
                    self.stop_requested = self.stop_requested or stopped
                    row = _row(it, [r[:5] for r in ranks], total_steps, metrics)
                    row["suppressed_logs"] = int(sum(r[7] for r in ranks))
                    row["rank_busy_cpus"] = [r[9] for r in ranks]
                    row["max_rss_gb"] = max(r[10] for r in ranks)
                    if self.link:
                        row["link"] = self.link
                    row.update({f"time/{p}_s": s for p, s in phases.items()})
                    if len(self.lab_names) > 1:
                        row.update(
                            lab_shares(
                                [r[3] for r in ranks],
                                [int(r[6]) for r in ranks],
                                self.lab_names,
                            )
                        )
                    row["rank_wait_s"] = [r[8] for r in ranks]
                    total_steps = row["total_env_steps"]
                    last = it == iterations[-1]
                    eval_due = not stopped and self.cfg.evaluation_due(it, last=last)
                    save_due = (
                        stopped or it % save_interval == 0 or (last and save_final)
                    )
                    if eval_due or save_due:
                        watchdog.beat(f"iteration {it}'s updates in flight")
                        snapshot_at = self._snapshot(it, stopping=stopped and not last)
                    if eval_due:
                        if not self._capture_policy(it, watchdog):
                            # Every rank evaluates its own lab (see evaluate).
                            watchdog.beat(f"iteration {it}'s evaluation")
                            with timings.phase("evaluate"):
                                row.update(self.evaluate())
                    with self.agree(f"iteration {it}'s logs", stop=stop):
                        self._drain_logs()
                        if self.world_size > 1:
                            self._rank_log(it, local, metrics)
                        if log is not None:
                            self._log_task(
                                self._write_row, log, {**row, "task": self.task}, it
                            )
                    if self.preempted:
                        stopped = save_due = True
                    if log is not None:
                        logger.info(
                            "it %d collect %.2fs learn %.2fs %.0fx real time reward %.3f",
                            it,
                            row["collect_s"],
                            row["learn_s"],
                            row["realtime_x"],
                            metrics.get("Train/mean_reward", float("nan")),
                        )
                        if row["straggler_x"] >= STRAGGLER_X:
                            logger.warning(
                                "it %d: straggler: rank %d collected in %.2fs, %.1fx the median rank's",
                                it,
                                row["straggler_rank"],
                                row["collect_s"],
                                row["straggler_x"],
                            )
                    if save_due:
                        if snapshot_at != it:
                            snapshot_at = self._snapshot(
                                it, stopping=stopped and not last
                            )
                        self._checkpoint(it, ranks, log, watchdog)
                    if stopped:
                        self.preempted = True
                        self.stop_reason = StopReason.PREEMPTED
                        early = it != iterations[-1]
                        break
                with self.agree("the run's logs"):
                    self._drain_logs()
                if snapshot_at != it:
                    self._snapshot(it)
                self._leave_policy()
            except BaseException as raised:
                failing = True
                self.stop_reason, self.preempted = StopReason.FAILED, False
                self._end_logging(raised)
                raise
            else:
                self._end_logging(None)
            finally:
                self._defer_logging_failure = False
                watchdog.beat("closing the algorithm")
                self._close_run(log, failing)
        return early

    def _close_run(self, log: RunLog | None, failing: bool) -> None:
        """Closes the run's log and trace, then the algorithm, each even if one before failed. The
        first failure fails the run, unless the run is already raising (`failing`): every failure
        is then logged."""
        error: BaseException | None = None
        for close in (log.close if log else None, self.timings.close_trace, self.close):
            try:
                if close is not None:
                    close()
            except BaseException as exc:  # noqa: B036 -- re-raise the first error after cleanup
                if failing or error is not None:
                    logger.exception("closing the run failed too")
                    continue
                error = exc
                self.stop_reason, self.preempted = StopReason.FAILED, False
        if error is not None:
            raise error

    def _drain_logs(self, *, raise_failure: bool = True) -> None:
        """Waits for the logging thread's work submitted so far; raises its first failure, or with
        `raise_failure` false leaves it to the next drain the ranks agree on."""
        for done in self._logged:
            failure = done.exception()
            if failure is not None and self._logging_failure is None:
                self._logging_failure = failure
        self._logged.clear()
        if raise_failure and self._logging_failure is not None:
            raise self._logging_failure

    def _end_logging(self, raised: BaseException | None) -> None:
        """Ends the logging thread once its work has run. A run that is raising (`raised`)
        keeps its error, and every failure of that work it does not raise is logged, with its
        traceback, and noted on the error."""
        pool, self._background_pool = self._background_pool, None
        if pool is None:
            return
        pool.shutdown(wait=True)
        self._drain_logs(raise_failure=raised is None)
        failure = self._logging_failure
        if raised is not None and failure is not None and failure is not raised:
            logger.error("the logging thread failed too", exc_info=failure)
            raised.add_note(f"The runner's logging thread failed too: {failure!r}")

    def _rank_log(self, it: int, local: list[float], metrics: dict[str, float]) -> None:
        """This rank's own times and Perf/ metrics of the iteration, a JSON line in
        ``ranks/rank<r>.jsonl`` (rank 0's log row has every rank's times but its own metrics).
        `wait_s` is the time from this rank's end of collection to the slowest rank's."""
        row = {
            "iteration": it,
            "time": time.time(),
            "collect_s": local[0],
            "wait_s": local[8],
            "learn_s": local[1],
            "iteration_s": local[2],
            "env_steps": int(local[3]),
            **{
                k: v
                for k, v in metrics.items()
                if k.startswith(("Perf/", "Policy/cpp_mean_error"))
            },
        }
        alg = getattr(self.algorithm, "alg", None)
        digest: Callable[[], str] | None = None
        if alg is not None:
            row["parameters_sha256"] = ""
            models = (alg.actor, alg.critic)
            if self.background_logging:
                # The next update changes the parameters in place: the logging thread hashes a
                # copy.
                digest = functools.partial(state_sha256, model_state(models))
            else:
                digest = functools.partial(parameters_sha256, models)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            row["gpu_max_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        self._log_task(self._write_rank_log, row, digest)

    def _write_rank_log(
        self, row: dict[str, Any], digest: Callable[[], str] | None
    ) -> None:
        """Phase ``rank_log``."""
        with self.timings.phase("rank_log"):
            if digest is not None:
                row["parameters_sha256"] = digest()
            rank_log(self.out, self.rank, row)

    def _write_row(self, log: RunLog, row: dict[str, Any], it: int) -> None:
        """Rank 0's log row, as phase ``log_row``."""
        with self.timings.phase("log_row"):
            log.write(row, it)


def parameters_sha256(models: tuple[torch.nn.Module, ...]) -> str:
    """The SHA-256 of each model's local parameters and buffers, in ``state_dict()`` order.

    For replicated regular tensors (DDP) or ``Replicate`` ``DTensor``s, every rank produces the
    same digest when ranks hold the same policy. For sharded ``DTensor`` entries (e.g. FSDP2
    ``Shard`` placements), this hashes each rank's local shard via ``DTensor.to_local()`` without
    a cross-rank collective gather, so digests are per-rank local shard hashes and are expected to
    differ across ranks holding distinct shards."""
    digest = hashlib.sha256()
    for array in _arrays(models):
        digest.update(array.tobytes())
    return digest.hexdigest()


def model_state(models: tuple[torch.nn.Module, ...]) -> list[np.ndarray]:
    """CPU arrays of what `parameters_sha256` hashes, safe to hash on another thread.

    Copies CPU tensors via numpy (not torch's thread pool). Non-CPU tensors already copy to a fresh
    host buffer in ``.cpu()``."""
    return list(_arrays(models, copy=True))


def state_sha256(state: Sequence[np.ndarray]) -> str:
    """The SHA-256 of `model_state`'s arrays: its models' `parameters_sha256` when it was taken."""
    digest = hashlib.sha256()
    for array in state:
        digest.update(array.tobytes())
    return digest.hexdigest()


def _arrays(
    models: tuple[torch.nn.Module, ...], *, copy: bool = False
) -> Iterator[np.ndarray]:
    """The models' local parameters and buffers in ``state_dict()`` order, as CPU numpy arrays
    (the tensors' own memory for CPU tensors unless `copy` is true); of a ``DTensor``, its local
    shard."""
    for model in models:
        for tensor in model.state_dict().values():
            if _DTensor is not None and isinstance(tensor, _DTensor):
                tensor = tensor.to_local()
            array = tensor.detach().cpu().contiguous().numpy()
            if copy and tensor.device.type == "cpu":
                array = array.copy()
            yield array


def rank_log(out_dir: str, rank: int, row: Mapping[str, Any]) -> None:
    """Appends `row` to ``<out_dir>/ranks/rank<rank>.jsonl``."""
    directory = os.path.join(out_dir, "ranks")
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"rank{rank}.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def peak_rss_gb() -> float:
    """This process's peak resident memory in GB; NaN on Windows, which has no getrusage."""
    if sys.platform == "win32":
        return math.nan
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux counts it in KiB, macOS in bytes.
    return peak * (1 if sys.platform == "darwin" else 1024) / 1e9


def _episode_offset_words(offset: int) -> tuple[float, float]:
    """Pack two exact words for the rank metrics' float64 gather."""
    high, low = divmod(offset, 1 << 32)
    return float(high), float(low)


def _episode_offset_from_words(high: float, low: float) -> int:
    return (int(high) << 32) | int(low)


def _log_suppressed(it: int) -> int:
    """Logs the C++ runtime warnings counted, not printed, since the last call (see
    superdex.lab.limit_log_repeats), one line per site; returns their count."""
    total = 0
    for file, line, count, message in sdl.take_suppressed_logs():
        logger.warning(
            "it %d: %s(%d) logged %d more warnings, not printed; the last: %s",
            it,
            file,
            line,
            count,
            " ".join(message.split()),
        )
        total += count
    return total


def _row(
    it: int, ranks: list[list[float]], total_steps: int, metrics: dict[str, float]
) -> dict[str, Any]:
    """The iteration's log row from every rank's [collect_s, learn_s, iteration_s, env_steps,
    sim_s]: the slowest rank's times and all ranks' counts, with the slowest collect's rank
    (``straggler_rank``) and its time over the median rank's (``straggler_x``)."""
    collect, learn, iteration, steps, sim = (list(column) for column in zip(*ranks))
    median = statistics.median(collect)
    return {
        "iteration": it,
        "world_size": len(ranks),
        "collect_s": max(collect),
        "learn_s": max(learn),
        "iteration_s": max(iteration),
        "env_steps": int(sum(steps)),
        "total_env_steps": total_steps + int(sum(steps)),
        "sim_s": sum(sim),
        "realtime_x": sum(sim) / max(collect),
        "rank_collect_s": collect,
        "straggler_rank": collect.index(max(collect)),
        "straggler_x": max(collect) / median if median > 0 else 1.0,
        "rank_learn_s": learn,
        "rank_env_steps": [int(s) for s in steps],
        **metrics,
    }


def lab_shares(
    steps: Sequence[float], labs: Sequence[int], names: Sequence[str]
) -> dict[str, float]:
    """Each lab's share of the iteration's decisions, from every rank's decisions and lab (an index
    into `names`): ``lab_share/<lab>``. Under a global budget it follows how fast each lab's ranks
    simulate; under quota, their envs."""
    totals = dict.fromkeys(names, 0.0)
    for n, lab in zip(steps, labs):
        totals[names[lab]] += n
    total = sum(totals.values())
    return {f"lab_share/{name}": t / total for name, t in totals.items()}


def finished_episodes(w: Window) -> dict[str, float]:
    """Counts and success of the window's ended episodes."""
    outcome = w["episode.outcome"]
    ended = outcome != sdl.RUNNING
    if not ended.any():
        return {}
    success = outcome == sdl.SUCCESS
    return {
        "train/episodes": float(ended.sum()),
        "train/nonfinite": float((outcome == sdl.NONFINITE).sum()),
        "train/success_length_biased_diagnostic": float(success[ended].mean()),
        "train/length": float((w.t0 + w.lengths)[ended].mean()),
    }


def nonfinite_causes(grid: Grid) -> dict[str, float]:
    """The window's NonFinite episodes by cause, ``train/nonfinite/<cause>``."""
    causes = [p.failure for p in grid.pieces if p.outcome == sdl.NONFINITE]
    return {f"train/nonfinite/{c}": float(causes.count(c)) for c in NONFINITE_CAUSES}
