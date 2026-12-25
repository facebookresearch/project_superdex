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

from collections.abc import Sequence
from types import TracebackType
from typing import ClassVar, Literal, NotRequired, overload, TypedDict

import numpy as np
from numpy.typing import NDArray

class ImageInfo(TypedDict):
    """A lab camera image (EnvSpec::images): its name, camera, size after its transform and frame
    history."""

    name: str
    camera: str
    width: int
    height: int
    history: int

RUNNING: int
SUCCESS: int
TIME_LIMIT: int
NONFINITE: int
FAILURE: int
DRIVER_POLICY: int
DRIVER_EXPERT: int
DRIVER_SCRIPTED: int
DRIVER_REPLAY: int
CAPPED_RESIDUAL_EDGES: tuple[float, ...]

class Error(RuntimeError): ...

def list_kinds() -> str:
    """The canonical component, term, curriculum and scripted-policy registry as JSON.

    Includes the controller-registrar count; loads no lab, scene or engine.
    """
    ...

def limit_log_repeats(repeats: int) -> None:
    """From now on each Mochi warning site (source file and line) prints its first `repeats`
    warnings and counts the rest, for take_suppressed_logs; 0 prints every warning again. Other
    log channels always print."""
    ...

def take_suppressed_logs() -> list[tuple[str, int, int, str]]:
    """(file, line, count, last message) of each site whose warnings limit_log_repeats counted,
    not printed, since the last call, by file and line; their counts then start again from 0."""
    ...

def pose_pools(argv: Sequence[str] | None = None) -> int:
    """superdex_pose_pools: builds a lab's pose pools, argv being its command line (sys.argv when
    None), and returns its exit code: 0, 1 on failure, 2 for bad flags. The superdex-lab wheel's
    superdex_pose_pools command."""
    ...

class RecordEvent(TypedDict):
    """Read-only, independently owned buffers. T decisions surround T+1 genuine state rows.

    Buffers outlive close and the last engine reference. Expert actions, including optional
    Gaussian noise, are not samples around policy_mean. PPO must refuse non-policy drivers.
    """

    kind: Literal["record"]
    episode: int
    operation: int
    policy_version: int
    outcome: int
    failure: str
    non_finite: str
    solver: dict[str, int | float | list[int]]
    """The physics solver over the episode: its steps, the steps that hit an iteration cap, the
    largest capped residual and its Newton and line-search iterations."""
    window: int
    slot: NotRequired[int]
    t0: int
    steps: int
    observation: NDArray[np.float32]
    record: NDArray[np.float32]
    critic: NDArray[np.float32]
    action: NDArray[np.float32]
    policy_mean: NDArray[np.float32] | None
    expert: NDArray[np.float32] | None
    driver: NDArray[np.uint8]
    action_valid: NDArray[np.uint8]
    state_valid: NDArray[np.uint8]
    transition_valid: NDArray[np.uint8]
    advance_seconds: NDArray[np.float64]
    advanced_seconds: float
    reward: NDArray[np.float32]
    """[T] each decision's reward: the sum of its reward terms (empty widths without terms)."""
    reward_terms: NDArray[np.float32]
    """[T, K] each reward term's weight * value * dt (Collector.reward_names)."""
    metrics: NDArray[np.float32]
    """[T, M] each metric term's value (Collector.metric_names)."""
    curriculum: NDArray[np.float32]
    """[C] each curriculum's contribution when the episode ended, else zeros."""
    memory_prev: NotRequired[NDArray[np.float32] | None]
    """Optional [T, M] pre-decision policy memory when a stateful BatchedPolicy emits it."""
    memory_next: NotRequired[NDArray[np.float32] | None]
    """Optional [T, M] post-decision policy memory when a stateful BatchedPolicy emits it."""
    parameter_generation: NotRequired[NDArray[np.int64] | None]
    """Optional [T] per-decision parameter generation stamped by a BatchedPolicy."""

class CompleteEvent(TypedDict):
    """Receive-verified exact delivered counts, after all operation leases are quiescent.

    Only status='complete' is a learnable finite window. Cancelled/failed operations must be
    discarded. Highwater includes allocated live training IDs, never evaluation IDs.
    """

    kind: Literal["complete"]
    operation: int
    window: int
    policy_version: int
    status: Literal["complete", "cancelled", "failed"]
    admitted_decisions: int
    admitted_episodes: int
    segments: int
    decisions: int
    episodes: int
    outcome_counts: list[int]
    advanced_seconds: float
    allocated_training_episode_highwater: int
    failure: str

def engine_defaults(lab_path: str, variant: str = "train") -> str:
    """The lab's engine values as superdex_lab_cli engine-defaults writes them: a flat JSON object
    {key: {"settable", "source", "value"}}, sorted by key, from one env built with its DR at
    nominal and destroyed before returning. Call it with no Collector alive: a process runs one
    engine at a time."""
    ...

class MlpPolicy:
    """An MLP policy from its arrays, as a `.superdex_policy` of the same contents loads (see
    `mlp_policy.h`), to hand to `Collector.set_policy` without writing the file.
    `input_signatures`: each input's signature (`Collector.observation_signatures`; none past the
    list's end), which the policy check matches as a file input's."""
    def __init__(
        self,
        inputs: Sequence[tuple[str, int]],
        outputs: Sequence[tuple[str, int]],
        layers: Sequence[tuple[NDArray[np.float32], Sequence[float], str]],
        obs_mean: Sequence[float] = (),
        obs_std: Sequence[float] = (),
        scale: Sequence[float] = (),
        offset: Sequence[float] = (),
        squash: str = "none",
        std: tuple[str, float, float] | None = None,
        input_signatures: Sequence[str] = (),
        obs_clip: float = 0.0,
    ) -> None: ...

class ExplorationConfig:
    """Action exploration and sampling settings for a Collector policy."""

    MAX_NOISE_HOLD: ClassVar[int]

    @property
    def sample(self) -> bool: ...
    @property
    def action_std(self) -> tuple[float, ...]: ...
    @property
    def tanh_scale(self) -> tuple[float, ...]: ...
    @property
    def noise_hold_max(self) -> int: ...
    @property
    def noise_hold_zeta(self) -> float: ...
    @property
    def tanh_offset(self) -> tuple[float, ...]: ...
    def __init__(
        self,
        *,
        sample: bool = False,
        action_std: Sequence[float] = (),
        tanh_scale: Sequence[float] = (),
        tanh_offset: Sequence[float] = (),
        noise_hold_max: int = 1,
        noise_hold_zeta: float = 2.0,
    ) -> None: ...

class TeacherConfig:
    """Teacher labeling and mixing settings for a Collector policy."""

    @property
    def policy_path(self) -> str | None: ...
    @property
    def expert_fraction(self) -> float: ...
    @property
    def episode_fraction(self) -> float: ...
    def __init__(
        self,
        policy_path: str | None = None,
        *,
        expert_fraction: float = 0.0,
        episode_fraction: float = 0.0,
    ) -> None: ...

class CollectorPolicy:
    """Typed policy specification for `Collector.set_policy(policy, *, version=0)`."""

    policy_path: str | None
    mlp: MlpPolicy | None
    exploration: ExplorationConfig
    teacher: TeacherConfig

    def __init__(
        self,
        policy_path: str | None = None,
        *,
        mlp: MlpPolicy | None = None,
        exploration: ExplorationConfig | None = None,
        teacher: TeacherConfig | None = None,
    ) -> None: ...

class Collector:
    """One live engine/context per process, with CPU control decisions on C++ worker threads.

    Methods reject mutation while Busy, including after all records arrive until Complete
    is received. Cached properties remain available after close. No live physics is read
    by Python. The Driver array distinguishes teacher fallback from separate actor/teacher
    roles. Use a context manager/finally; a signal or event-conversion failure closes
    the engine and an incomplete operation must not be learned.
    """
    def __init__(
        self,
        lab_path: str,
        threads: int,
        seed: int = 0,
        record: Sequence[str] | None = None,
        *,
        variant: str = "train",
        cameras: bool = False,
        dr_values: str = "",
        dr_values_cycle: bool = False,
    ) -> None: ...
    @overload
    def set_policy(
        self,
        policy: CollectorPolicy,
        *,
        version: int = 0,
    ) -> None: ...
    @overload
    def set_policy(
        self,
        policy_path: str | None = None,
        action_std: Sequence[float] = (),
        expert_fraction: float = 0.0,
        version: int = 0,
        sample: bool = False,
        teacher_policy: str | None = None,
        mlp: MlpPolicy | None = None,
        teacher_episode_fraction: float = 0.0,
        tanh_scale: Sequence[float] = (),
    ) -> None: ...
    def set_globals(self, values: dict[str, float]) -> None: ...
    def global_names(self) -> list[str]: ...
    def pool_curricula(
        self,
        values: Sequence[float],
        step_sums: Sequence[float],
        common_step: int,
        envs: int,
        previous_common_step: int,
    ) -> list[float]: ...
    def open_stream(
        self,
        first_episode: int,
        envs: int,
        *,
        episode_stride: int = 1,
        logical_streams: int = 0,
    ) -> None: ...
    def start_window(self, steps_per_env: int, balance_from: int = 0) -> int: ...
    def stop_window(self) -> bool: ...
    def window_decisions(self) -> int: ...
    def set_eval_envs(self, envs: int) -> None:
        """Set the eval env cap before batched binding (0 uses workers, -1 disables eval)."""
        ...
    def start(self, first_episode: int, count: int) -> None: ...
    def validate_eval_scoring(self, first_episode: int, count: int) -> None:
        """Check detailed scoring compatibility for these IDs before starting."""
        ...
    def eval_summary(self) -> tuple[str, list[str]]:
        """superdex_eval's (summary, rows) JSON for popped episodes of the last `start`.

        Raises if the scored pool members have incompatible scoring rules.
        """
        ...
    def pop_event(
        self, timeout: float = 600.0
    ) -> RecordEvent | CompleteEvent | None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Collector: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
    @property
    def closed(self) -> bool: ...
    @property
    def env_reset_seed(self) -> int:
        """The lab file's seed; training envs derive theirs with the run's."""
        ...
    @property
    def physics_hz(self) -> int: ...
    @property
    def control_hz(self) -> int: ...
    @property
    def max_steps(self) -> int: ...
    @property
    def bot(self) -> str: ...
    @property
    def evaluation_context(self) -> list[str]:
        """Effective native eval identity, as JSON strings in pool order.

        Each contains the resolved eval lab and the non-file `cameras` flag; training-only
        random initial steps are disabled. Use `resolved_lab` for the original lab config.
        """
        ...
    @property
    def resolved_lab(self) -> str:
        """The config the collector was built from, as a lab file (DumpLabConfig): every field,
        its variant applied, its paths absolute; it loads back as `train`."""
        ...
    def write_run_config(self, stem: str, provenance: str = "{}") -> None:
        """Writes `resolved_lab` and the run file `provenance` (a JSON object; the runtime adds
        "format", "lab" and the scene's and task's hashes) under `stem` (see WriteRunConfig):
        `<stem>.resolved.superdex_lab` and `<stem>.run.json`, or in a directory for a stem ending
        in "/"."""
        ...
    @property
    def observation_names(self) -> list[str]: ...
    @property
    def observation_widths(self) -> list[int]: ...
    @property
    def observation_signatures(self) -> list[str]: ...
    @property
    def record_names(self) -> list[str]: ...
    @property
    def record_widths(self) -> list[int]: ...
    @property
    def critic_names(self) -> list[str]: ...
    @property
    def critic_widths(self) -> list[int]: ...
    @property
    def action_names(self) -> list[str]: ...
    @property
    def action_widths(self) -> list[int]: ...
    @property
    def reward_names(self) -> list[str]: ...
    @property
    def metric_names(self) -> list[str]: ...
    @property
    def images(self) -> list[ImageInfo]:
        """The lab's camera images in its order (EnvSpec::images); empty for none."""
        ...
    @property
    def curriculum_names(self) -> list[str]: ...
    @property
    def metric_reduce(self) -> list[str]: ...
    @property
    def curriculum_globals(self) -> list[str]: ...
    @property
    def global_defaults(self) -> list[float]: ...
