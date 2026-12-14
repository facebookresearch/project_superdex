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

"""RLlib 2.55 native ``EnvRunner`` shim over ``RolloutSampler``.

Replaces Gymnasium vector stepping with ``RolloutSampler`` (one C++ ``Collector`` per
runner process) and constructs ``SingleAgentEpisode`` chunks in bulk directly from
``RolloutBatch.pieces``:
- Version-pinned Ray 2.55 ``DefaultPPOTorchRLModule`` (``free_log_std=True``) export shim
  with identity env==learner action coordinates and exact closed-form ``ACTION_LOGP``.
- Fail-fast config validation for features bypassed by native C++ stepping: custom
  ``env_to_module`` / ``module_to_env`` connectors, ``normalize_actions=True`` on bounded
  action spaces, ``episode_lookback_horizon != 0``, and a second live ``Collector`` in
  the same process (e.g. ``evaluation_num_env_runners=0`` alongside a local runner).
- Disjoint episode ID namespaces for training streams (``0..``), deterministic eval
  episodes (``EVAL_FIRST = 1 << 60``), and exploratory complete episodes
  (``EVAL_FIRST + (1 << 58)``).
- Fails fast on all-invalid/zero-progress windows (preventing infinite RLlib
  ``synchronous_parallel_sample`` loops and empty eval NaNs) while allowing partial
  windows and accounting only returned valid steps in sampled-step metrics.
- Opt-in curriculum tracking (``env_config={'track_curricula': True}``) and RLlib-standard
  checkpoint + ``.superdex_policy`` export helpers (matching
  ``superdex_lab/apps/rllib/checkpoint_policy.py``'s ``learner_group/learner/rl_module/``
  layout).

When to choose this runner vs. ``SingleAgentHybridVectorEnvRunner``
(``superdex_lab/apps/rllib/vector/single_agent_hybrid_env_runner.py``):
- Use ``NativeSingleAgentEnvRunner`` for ``.superdex_lab`` C++ tasks on ``Collector``.
- Use ``SingleAgentHybridVectorEnvRunner`` (or stock RLlib runners via
  ``superdex_lab/apps/rllib/train_samples.py``) for Python-stepped Gymnasium
  tasks, custom RLlib connectors, custom/stateful RLModules, or
  video callbacks.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import ray
import torch
from examples.integrations.export import export_torch_mlp, extract_mlp_layers
from examples.integrations.obs_norm import (
    filter_outlier_slices,
    merge_welford,
    slices_moments,
)
from examples.integrations.sampler import (
    EpisodePiece,
    EVAL_FIRST,
    NativePolicy,
    RolloutSampler,
    SamplerSpec,
)
from numpy.typing import NDArray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.connectors.env_to_module import EnvToModulePipeline, MeanStdFilter
from ray.rllib.connectors.learner.general_advantage_estimation import (
    GeneralAdvantageEstimation,
)
from ray.rllib.connectors.module_to_env import ModuleToEnvPipeline
from ray.rllib.core import (
    COMPONENT_ENV_TO_MODULE_CONNECTOR,
    COMPONENT_MODULE_TO_ENV_CONNECTOR,
    DEFAULT_MODULE_ID,
)
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.torch import torch_learner as _rllib_torch_learner
from ray.rllib.core.models.torch.encoder import TorchMLPEncoder
from ray.rllib.core.models.torch.heads import TorchFreeLogStdMLPHead
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.env.single_agent_env_runner import (
    INPUT_ENV_SINGLE_SPACES,
    INPUT_ENV_SPACES,
    SingleAgentEnvRunner,
)
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from ray.rllib.utils.annotations import override
from ray.rllib.utils.metrics import WEIGHTS_SEQ_NO
from ray.rllib.utils.numpy import SMALL_NUMBER
from ray.rllib.utils.serialization import _deserialize_ndarray, _serialize_ndarray
from ray.rllib.utils.typing import StateDict
from superdex.lab.artifacts.export_mlp import dense, validate_obs_clip, write_policy
from torch import nn

logger: logging.Logger = logging.getLogger(__name__)

SUPPORTED_RAY_MINOR: tuple[int, int] = (2, 55)
DEFAULT_EPISODE_STRIDE: int = 1 << 20
_EVAL_EPISODE_BASE: int = EVAL_FIRST
_COMPLETE_EPISODE_BASE: int = EVAL_FIRST + (1 << 58)
_LOG_SQRT_2PI: float = 0.5 * math.log(2.0 * math.pi)

# Match superdex_lab/apps/rllib/checkpoint_policy.py layout.
RLLIB_RL_MODULE_SUBPATH: tuple[str, ...] = ("learner_group", "learner", "rl_module")
NATIVE_CHECKPOINT_METADATA: str = "superdex_checkpoint.json"
NATIVE_POLICY_FILENAME: str = "policy.superdex_policy"

# C++ Collector permits only one live engine per process.
_ACTIVE_RUNNER_LOCK: threading.Lock = threading.Lock()
_ACTIVE_RUNNER_COUNT: int = 0
_CUDA_LEARNER_BUILD_LOCK: threading.Lock = threading.Lock()


def _check_ray_version(*, strict: bool = False) -> None:
    parts = str(getattr(ray, "__version__", "")).split(".")
    try:
        minor = (int(parts[0]), int(parts[1]))
    except (IndexError, ValueError):
        minor = (-1, -1)
    if minor != SUPPORTED_RAY_MINOR:
        detected = getattr(ray, "__version__", "unknown")
        msg = (
            f"NativeSingleAgentEnvRunner is pinned to Ray "
            f"{SUPPORTED_RAY_MINOR[0]}.{SUPPORTED_RAY_MINOR[1]}.x (detected {detected}); "
            "verify RLlib EnvRunner/RLModule internals before using."
        )
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)


class FixBootstrapTerminateds(ConnectorV2):
    """Restore bootstrap values ``V(s_T)`` on non-terminal chunks in Ray 2.55 PPO.

    Ray 2.55's ``AddOneTsToEpisodesAndTruncate`` sets ``terminateds[extra_ts] = True``
    unconditionally on the artificial bootstrap timestep, causing
    ``compute_value_targets`` (``values * (1.0 - terminateds)``) to zero ``V(s_T)``
    even on running/truncated chunks. Copying ``terminateds[extra_ts - 1]`` into
    ``terminateds[extra_ts]`` preserves bootstrapping on non-terminal chunks while
    still zeroing true terminals.
    """

    @override(ConnectorV2)
    def __call__(
        self,
        *,
        rl_module: RLModule,
        batch: dict[str, Any],
        episodes: list[Any],
        explore: bool | None = None,
        shared_data: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        for mb in batch.values():
            if not isinstance(mb, Mapping):
                continue
            if Columns.TERMINATEDS not in mb or Columns.LOSS_MASK not in mb:
                continue
            terms = mb[Columns.TERMINATEDS]
            mask = mb[Columns.LOSS_MASK]
            if torch.is_tensor(terms):
                mask_t = (
                    mask.bool()
                    if torch.is_tensor(mask)
                    else torch.as_tensor(mask, dtype=torch.bool, device=terms.device)
                )
                if terms.ndim == 1 and terms.numel() > 1:
                    fixed = terms.clone()
                    is_extra = (~mask_t[1:]) & mask_t[:-1]
                    fixed[1:] = torch.where(is_extra, fixed[:-1], fixed[1:])
                    mb[Columns.TERMINATEDS] = fixed
                elif terms.ndim == 2 and terms.numel() > 1:
                    fixed = terms.clone()
                    if terms.shape[1] > 1:
                        is_extra_mid = (~mask_t[:, 1:]) & mask_t[:, :-1]
                        fixed[:, 1:] = torch.where(
                            is_extra_mid, fixed[:, :-1], fixed[:, 1:]
                        )
                    if terms.shape[0] > 1:
                        is_extra_col0 = (~mask_t[1:, 0]) & mask_t[:-1, -1]
                        fixed[1:, 0] = torch.where(
                            is_extra_col0, fixed[:-1, -1], fixed[1:, 0]
                        )
                    mb[Columns.TERMINATEDS] = fixed
            elif isinstance(terms, np.ndarray):
                mask_arr = np.asarray(mask, dtype=bool)
                fixed_np = np.array(terms, copy=True)
                if fixed_np.ndim == 1 and fixed_np.size > 1:
                    is_extra = (~mask_arr[1:]) & mask_arr[:-1]
                    fixed_np[1:] = np.where(is_extra, fixed_np[:-1], fixed_np[1:])
                    mb[Columns.TERMINATEDS] = fixed_np
                elif fixed_np.ndim == 2 and fixed_np.size > 1:
                    if fixed_np.shape[1] > 1:
                        is_extra_mid = (~mask_arr[:, 1:]) & mask_arr[:, :-1]
                        fixed_np[:, 1:] = np.where(
                            is_extra_mid, fixed_np[:, :-1], fixed_np[:, 1:]
                        )
                    if fixed_np.shape[0] > 1:
                        is_extra_col0 = (~mask_arr[1:, 0]) & mask_arr[:-1, -1]
                        fixed_np[1:, 0] = np.where(
                            is_extra_col0, fixed_np[:-1, -1], fixed_np[1:, 0]
                        )
                    mb[Columns.TERMINATEDS] = fixed_np
        return batch


class NativePPOTorchLearner(PPOTorchLearner):
    """``PPOTorchLearner`` with ``FixBootstrapTerminateds`` inserted before GAE."""

    @override(PPOTorchLearner)
    def build(self) -> None:
        super().build()
        if self._learner_connector is None:
            return
        conns = self._learner_connector.connectors
        if any(isinstance(c, FixBootstrapTerminateds) for c in conns):
            return
        for idx, conn in enumerate(conns):
            if isinstance(conn, GeneralAdvantageEstimation):
                conns.insert(idx, FixBootstrapTerminateds(None, None))
                break


@functools.lru_cache(maxsize=16)
def local_cuda_ppo_learner_cls(device: str) -> type[PPOTorchLearner]:
    """Ray 2.55 shim: build a local CUDA ``NativePPOTorchLearner`` bound to ``device`` without Ray GCS."""
    _check_ray_version(strict=True)
    target_device = torch.device(device)

    class _LocalCudaPPOTorchLearner(NativePPOTorchLearner):
        _target_device: torch.device = target_device

        def build(self) -> None:
            with _CUDA_LEARNER_BUILD_LOCK:
                orig_get_device = _rllib_torch_learner.get_device
                _rllib_torch_learner.get_device = (
                    lambda _cfg, _num_gpus: self._target_device
                )
                try:
                    super().build()
                finally:
                    _rllib_torch_learner.get_device = orig_get_device

    _LocalCudaPPOTorchLearner.__name__ = (
        f"_LocalCudaPPOTorchLearner_{device.replace(':', '_')}"
    )
    return _LocalCudaPPOTorchLearner


def native_spaces_for_spec(
    spec: SamplerSpec,
) -> tuple[gym.spaces.Box, gym.spaces.Box]:
    """Single-env Gymnasium observation and action spaces matching ``spec``."""
    obs_space = gym.spaces.Box(
        low=-np.inf,
        high=np.inf,
        shape=(spec.observation_dim,),
        dtype=np.float32,
    )
    if spec.clip_actions is not None:
        bound = float(spec.clip_actions)
        act_low, act_high = -bound, bound
    else:
        act_low, act_high = -np.inf, np.inf
    act_space = gym.spaces.Box(
        low=act_low,
        high=act_high,
        shape=(spec.action_dim,),
        dtype=np.float32,
    )
    return obs_space, act_space


@functools.lru_cache(maxsize=16)
def spec_for_lab(lab_path: str) -> SamplerSpec:
    """Inspect a ``.superdex_lab`` file once per process and cache its ``SamplerSpec``."""
    with _ACTIVE_RUNNER_LOCK:
        if _ACTIVE_RUNNER_COUNT > 0:
            raise RuntimeError(
                "Cannot inspect lab with a temporary Collector while a "
                "NativeSingleAgentEnvRunner is already active in this process."
            )
        with RolloutSampler(lab_path, num_streams=1, workers=1, seed=0) as sampler:
            return sampler.spec


def native_spaces_for_lab(lab_path: str) -> tuple[gym.spaces.Box, gym.spaces.Box]:
    """Return cached Gymnasium spaces for ``lab_path`` without rebuilding a Collector."""
    return native_spaces_for_spec(spec_for_lab(lab_path))


def assert_single_policy_version(
    episodes: list[SingleAgentEpisode],
    expected_version: int | None = None,
) -> int:
    """Verify every step across ``episodes`` carries one consistent ``WEIGHTS_SEQ_NO``."""
    versions: set[int] = set()
    for ep in episodes:
        if len(ep) == 0:
            continue
        seq = np.asarray(ep.get_extra_model_outputs(WEIGHTS_SEQ_NO), dtype=np.int64)
        versions.update(int(v) for v in np.unique(seq))
    if not versions:
        raise ValueError("No transitions found when checking episode policy versions.")
    if len(versions) > 1:
        raise ValueError(
            f"Synchronous PPO batch mixes policy versions: {sorted(versions)}."
        )
    only = next(iter(versions))
    if expected_version is not None and only != expected_version:
        raise ValueError(
            f"Episode batch has policy version {only}, expected {expected_version}."
        )
    return only


class _NativeSpaceEnv:
    """Metadata-only stand-in for ``SingleAgentEnvRunner.env`` (no Python physics)."""

    def __init__(
        self,
        spec: SamplerSpec,
        num_envs: int,
        close_fn: Any,
    ) -> None:
        self.num_envs: int = num_envs
        self.single_observation_space, self.single_action_space = (
            native_spaces_for_spec(spec)
        )
        self.observation_space: gym.spaces.Box = gym.vector.utils.batch_space(
            self.single_observation_space, n=num_envs
        )
        self.action_space: gym.spaces.Box = gym.vector.utils.batch_space(
            self.single_action_space, n=num_envs
        )
        self.unwrapped: _NativeSpaceEnv = self
        self._close_fn: Any = close_fn

    def close(self) -> None:
        self._close_fn()


# ---------------------------------------------------------------------------
# Version-pinned Ray 2.55 DefaultPPOTorchRLModule export shim
# ---------------------------------------------------------------------------


def _clamped_log_std(pi: TorchFreeLogStdMLPHead) -> NDArray[np.float32]:
    log_std = pi.log_std.detach().to(device="cpu", dtype=torch.float32)
    if getattr(pi, "clip_log_std", False):
        clip_param = float(pi.log_std_clip_param_const.detach().cpu().item())
        log_std = torch.clamp(log_std, -clip_param, clip_param)
    return log_std.numpy()


def _extract_rllib_actor_modules(
    module: Any,
) -> tuple[list[nn.Module], NDArray[np.float64]]:
    """Extract feed-forward actor MLP modules and clamped std from a Ray 2.55 PPO RLModule."""
    if getattr(module, "is_stateful", lambda: False)():
        raise TypeError("Stateful/recurrent RLModules are not supported.")

    encoder = getattr(module, "encoder", None)
    if encoder is None:
        raise TypeError(
            f"RLModule {type(module).__name__} has no `encoder`; expected "
            "DefaultPPOTorchRLModule."
        )
    actor_encoder = getattr(encoder, "actor_encoder", None) or getattr(
        encoder, "encoder", None
    )
    if not isinstance(actor_encoder, TorchMLPEncoder):
        raise TypeError(
            f"Unsupported RLlib actor encoder {type(actor_encoder).__name__}; "
            "expected TorchMLPEncoder."
        )

    pi = getattr(module, "pi", None)
    if not isinstance(pi, TorchFreeLogStdMLPHead):
        raise TypeError(
            f"Unsupported RLlib policy head {type(pi).__name__}; set "
            "`model_config={'free_log_std': True}` so TorchFreeLogStdMLPHead is used."
        )

    log_std = _clamped_log_std(pi).astype(np.float64)
    return [actor_encoder.net.mlp, pi.net.mlp], np.exp(log_std)


@dataclass(frozen=True)
class _ObsNormSnapshot:
    """Frozen per-window observation normalization matching C++ ``MlpPolicy`` ``obsNorm``."""

    mean: NDArray[np.float64] | None
    std: NDArray[np.float64] | None
    mean_f32: NDArray[np.float32] | None
    std_f32: NDArray[np.float32] | None
    clip: float
    obs_space: gym.spaces.Box


def _flatten_connectors(pipeline: Any) -> list[Any]:
    out: list[Any] = []
    for conn in getattr(pipeline, "connectors", ()):
        if isinstance(conn, EnvToModulePipeline):
            out.extend(_flatten_connectors(conn))
        else:
            out.append(conn)
    return out


def _validate_mean_std_filter(conn: MeanStdFilter) -> None:
    if getattr(conn, "_multi_agent", False):
        raise ValueError(
            "NativeSingleAgentEnvRunner only supports single-agent "
            "MeanStdFilter(multi_agent=False)."
        )
    clip_val = getattr(conn, "clip_by_value", None)
    if clip_val is not None:
        clip_f = float(clip_val)
        if not np.isfinite(clip_f) or clip_f <= 0.0:
            raise ValueError(
                f"MeanStdFilter clip_by_value must be positive finite or None, got {clip_val!r}."
            )


def _extract_user_obs_filter(
    config: Any,
    pipeline: Any,
    *,
    env: Any,
    spaces: Any,
    device: Any,
) -> MeanStdFilter | None:
    """Validate only user-configured ``env_to_module`` connectors; ignore Ray defaults."""
    factory = getattr(config, "_env_to_module_connector", None)
    if factory is None:
        return None
    try:
        produced = factory(env, spaces, device)
    except TypeError as exc:
        if "positional argument" not in str(exc):
            raise
        produced = factory(env)
    user_items = (
        list(produced)
        if isinstance(produced, (list, tuple))
        else ([] if produced is None else [produced])
    )
    user_conns: list[Any] = []
    for item in user_items:
        if isinstance(item, EnvToModulePipeline):
            user_conns.extend(_flatten_connectors(item))
        else:
            user_conns.append(item)
    found_user = 0
    for conn in user_conns:
        if isinstance(conn, MeanStdFilter):
            found_user += 1
            if found_user > 1:
                raise ValueError(
                    "NativeSingleAgentEnvRunner supports at most one MeanStdFilter "
                    "in env_to_module."
                )
            _validate_mean_std_filter(conn)
        else:
            raise ValueError(
                f"NativeSingleAgentEnvRunner runs inference in C++ and only supports "
                f"MeanStdFilter as a custom env_to_module connector (got {type(conn).__name__}); "
                "use SingleAgentHybridVectorEnvRunner / a Gymnasium EnvRunner for other "
                "custom connectors."
            )
    if found_user == 0:
        return None
    _check_ray_version(strict=True)
    filters = [c for c in _flatten_connectors(pipeline) if isinstance(c, MeanStdFilter)]
    if len(filters) != 1:
        raise ValueError(
            f"Expected exactly one MeanStdFilter in env_to_module pipeline, found {len(filters)}."
        )
    _validate_mean_std_filter(filters[0])
    # Ensure state dict is initialized via public get_state().
    filters[0].get_state()
    return filters[0]


def _extract_filter_moments(
    flt: MeanStdFilter,
) -> tuple[
    dict[Any, Any],
    dict[str, Any],
    int,
    NDArray[np.float64],
    NDArray[np.float64],
    int,
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Read cumulative and delta Chan/Welford moments via public ``MeanStdFilter.get_state()``."""
    _check_ray_version(strict=True)
    state = flt.get_state()
    agent_state = state[None]
    rs_state = agent_state["running_stats"][0]
    n = int(rs_state["num_pushes"])
    mean = np.asarray(_deserialize_ndarray(rs_state["mean_array"]), dtype=np.float64)
    m2 = np.asarray(
        _deserialize_ndarray(rs_state["sum_sq_diff_array"]), dtype=np.float64
    )
    dn = int(rs_state["num_pushes_delta"])
    dmean = np.asarray(
        _deserialize_ndarray(rs_state["mean_delta_array"]), dtype=np.float64
    )
    dm2 = np.asarray(
        _deserialize_ndarray(rs_state["sum_sq_diff_delta_array"]), dtype=np.float64
    )
    return state, agent_state, n, mean, m2, dn, dmean, dm2


def _write_filter_moments(
    flt: MeanStdFilter,
    state: dict[Any, Any],
    agent_state: dict[str, Any],
    *,
    n: int,
    mean: NDArray[np.float64],
    m2: NDArray[np.float64],
    dn: int,
    dmean: NDArray[np.float64],
    dm2: NDArray[np.float64],
) -> None:
    """Write Chan/Welford moments back via public ``MeanStdFilter.set_state()``."""
    updated_rs = {
        "num_pushes": int(n),
        "num_pushes_delta": int(dn),
        "mean_array": _serialize_ndarray(np.asarray(mean, dtype=np.float64)),
        "mean_delta_array": _serialize_ndarray(np.asarray(dmean, dtype=np.float64)),
        "sum_sq_diff_array": _serialize_ndarray(np.asarray(m2, dtype=np.float64)),
        "sum_sq_diff_delta_array": _serialize_ndarray(
            np.asarray(dm2, dtype=np.float64)
        ),
    }
    updated_agent = dict(agent_state)
    updated_agent["running_stats"] = [updated_rs]
    new_state = dict(state)
    new_state[None] = updated_agent
    flt.set_state(new_state)


def _obs_norm_from_filter(
    flt: MeanStdFilter,
    *,
    obs_dim_hint: int | None = None,
    space_hint: Any = None,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float]:
    """Extract frozen ``(obs_mean, obs_std, obs_clip)`` directly from a ``MeanStdFilter``."""
    _, _, _, mean_arr, _, _, _, _ = _extract_filter_moments(flt)
    obs_space = space_hint
    if not isinstance(obs_space, gym.spaces.Box):
        for candidate in (
            getattr(flt, "observation_space", None),
            getattr(flt, "input_observation_space", None),
        ):
            if isinstance(candidate, gym.spaces.Box):
                obs_space = candidate
                break
    obs_dim = obs_dim_hint
    if obs_dim is None:
        if isinstance(obs_space, gym.spaces.Box):
            obs_dim = int(np.prod(obs_space.shape))
        else:
            obs_dim = int(mean_arr.size)
    if not isinstance(obs_space, gym.spaces.Box):
        obs_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
    snap = _snapshot_mean_std_filter(flt, obs_dim, obs_space)
    return snap.mean, snap.std, snap.clip


def _snapshot_mean_std_filter(
    flt: MeanStdFilter, obs_dim: int, fallback_space: gym.spaces.Box
) -> _ObsNormSnapshot:
    """Snapshot frozen ``(mean, std, clip)`` from ``MeanStdFilter`` for one Collector window."""
    _, agent_state, n, mean_arr, m2_arr, _, _, _ = _extract_filter_moments(flt)
    de_mean = bool(agent_state.get("de_mean_to_zero", flt.de_mean_to_zero))
    de_std = bool(agent_state.get("de_std_to_one", flt.de_std_to_one))
    raw_clip = agent_state.get("clip_by_value", flt.clip_by_value)
    clip_val = 0.0 if raw_clip is None else float(raw_clip)

    if not de_mean and not de_std:
        mean_vec: NDArray[np.float64] | None = None
        std_vec: NDArray[np.float64] | None = None
        mean_f32: NDArray[np.float32] | None = None
        std_f32: NDArray[np.float32] | None = None
    else:
        if de_mean and n >= 1:
            mean_vec = mean_arr.reshape(-1).copy()
        else:
            mean_vec = np.zeros(obs_dim, dtype=np.float64)
        # Use unit scale until 2 samples set a real std.
        if de_std and n >= 2:
            var = np.maximum(0.0, m2_arr.reshape(-1) / float(n - 1))
            std_vec = np.sqrt(var) + float(SMALL_NUMBER)
        else:
            std_vec = np.ones(obs_dim, dtype=np.float64)
        if mean_vec.shape[0] != obs_dim or std_vec.shape[0] != obs_dim:
            raise ValueError(
                f"MeanStdFilter stats dim ({mean_vec.shape[0]}, {std_vec.shape[0]}) "
                f"does not match observation_dim {obs_dim}."
            )
        mean_f32 = mean_vec.astype(np.float32)
        std_f32 = std_vec.astype(np.float32)

    out_space = flt.observation_space
    if clip_val > 0.0:
        obs_space = gym.spaces.Box(
            low=-clip_val,
            high=clip_val,
            shape=fallback_space.shape,
            dtype=fallback_space.dtype,
        )
    else:
        obs_space = (
            out_space if isinstance(out_space, gym.spaces.Box) else fallback_space
        )
    return _ObsNormSnapshot(
        mean=mean_vec,
        std=std_vec,
        mean_f32=mean_f32,
        std_f32=std_f32,
        clip=clip_val,
        obs_space=obs_space,
    )


def _update_mean_std_filter_slices(
    flt: MeanStdFilter,
    obs_slices: Sequence[NDArray[np.floating]],
    *,
    outlier_sigma: float = 0.0,
) -> None:
    """Bulk-update a single-agent ``MeanStdFilter`` across contiguous ``[k, D]`` slices."""
    non_empty = [s for s in obs_slices if s.ndim == 2 and s.shape[0] > 0]
    if not non_empty:
        return
    state, agent_state, n, mean, m2, dn, dmean, dm2 = _extract_filter_moments(flt)
    if outlier_sigma > 0.0 and n >= 2:
        var = m2 / float(n - 1)
        non_empty = filter_outlier_slices(
            non_empty,
            mean,
            var,
            count=n,
            eps=float(SMALL_NUMBER),
            outlier_sigma=outlier_sigma,
        )
        if not non_empty:
            return
    bn, bm, bs = slices_moments(non_empty)
    if bn == 0:
        return
    n_cum, m_cum, s_cum = merge_welford(n, mean, m2, bn, bm, bs)
    n_d, m_d, s_d = merge_welford(dn, dmean, dm2, bn, bm, bs)
    _write_filter_moments(
        flt,
        state,
        agent_state,
        n=n_cum,
        mean=m_cum,
        m2=s_cum,
        dn=n_d,
        dmean=m_d,
        dm2=s_d,
    )


def _update_mean_std_filter_batch(
    flt: MeanStdFilter,
    obs_batch: NDArray[np.floating],
    *,
    outlier_sigma: float = 0.0,
) -> None:
    """Bulk-update a single-agent ``MeanStdFilter`` via public ``get_state`` / ``set_state``."""
    arr = np.asarray(obs_batch)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return
    _update_mean_std_filter_slices(flt, (arr,), outlier_sigma=outlier_sigma)


def _reset_mean_std_filter_deltas(flt: MeanStdFilter) -> None:
    """Zero delta accumulators via public ``get_state`` / ``set_state``."""
    state, agent_state, n, mean, m2, _, _, _ = _extract_filter_moments(flt)
    zeros = np.zeros_like(mean, dtype=np.float64)
    _write_filter_moments(
        flt,
        state,
        agent_state,
        n=n,
        mean=mean,
        m2=m2,
        dn=0,
        dmean=zeros,
        dm2=zeros,
    )


def _normalize_obs_inplace(
    obs: NDArray[np.float32], snap: _ObsNormSnapshot
) -> NDArray[np.float32]:
    """Normalize and optionally clamp float32 observations in place, matching C++ ``MlpPolicy``."""
    if snap.mean_f32 is not None and snap.std_f32 is not None:
        obs -= snap.mean_f32
        obs /= snap.std_f32
    if snap.clip > 0.0:
        clip32 = np.float32(snap.clip)
        np.clip(obs, -clip32, clip32, out=obs)
    return obs


def _normalize_obs_array(
    obs: NDArray[np.float32], snap: _ObsNormSnapshot
) -> NDArray[np.float32]:
    """Copy, normalize, and optionally clamp float32 observations."""
    return _normalize_obs_inplace(np.array(obs, dtype=np.float32, copy=True), snap)


def build_driver_connectors(
    config: PPOConfig,
    obs_space: gym.Space,
    act_space: gym.Space,
) -> tuple[EnvToModulePipeline, ModuleToEnvPipeline]:
    """Build full RLlib default + configured connector pipelines for a driver without an env."""
    spaces = {
        INPUT_ENV_SPACES: (obs_space, act_space),
        INPUT_ENV_SINGLE_SPACES: (obs_space, act_space),
        DEFAULT_MODULE_ID: (obs_space, act_space),
    }
    e2m = config.build_env_to_module_connector(env=None, spaces=spaces, device="cpu")
    m2e = config.build_module_to_env_connector(env=None, spaces=spaces)
    return e2m, m2e


def merge_obs_norm_deltas(
    pipeline: EnvToModulePipeline,
    deltas: Sequence[tuple[int, NDArray[np.float64], NDArray[np.float64]]],
) -> StateDict:
    """Merge raw ``(delta_count, delta_mean, delta_m2)`` worker tuples into ``pipeline``."""
    if not deltas:
        return pipeline.get_state()
    filters = [c for c in _flatten_connectors(pipeline) if isinstance(c, MeanStdFilter)]
    if not filters:
        return pipeline.get_state()
    flt = filters[0]
    state, agent_state, n, mean, m2, _, _, _ = _extract_filter_moments(flt)
    for dn, dmean, dm2 in deltas:
        if dn > 0:
            n, mean, m2 = merge_welford(
                n,
                mean,
                m2,
                int(dn),
                np.asarray(dmean, dtype=np.float64),
                np.asarray(dm2, dtype=np.float64),
            )
    zeros = np.zeros_like(mean, dtype=np.float64)
    _write_filter_moments(
        flt,
        state,
        agent_state,
        n=n,
        mean=mean,
        m2=m2,
        dn=0,
        dmean=zeros,
        dm2=zeros,
    )
    return pipeline.get_state()


def merge_env_to_module_states(
    pipeline: EnvToModulePipeline, states: Sequence[StateDict]
) -> StateDict:
    """Merge ``MeanStdFilter`` worker connector states by delegating to ``merge_obs_norm_deltas``."""
    if not states:
        return pipeline.get_state()
    filters = [c for c in _flatten_connectors(pipeline) if isinstance(c, MeanStdFilter)]
    if not filters:
        return pipeline.get_state()
    comp_name = type(filters[0]).__name__
    deltas: list[tuple[int, NDArray[np.float64], NDArray[np.float64]]] = []
    for idx, worker_pipe_state in enumerate(states):
        flt_state = worker_pipe_state.get(comp_name)
        if not isinstance(flt_state, Mapping) or None not in flt_state:
            raise ValueError(
                f"Worker {idx} env_to_module state is missing {comp_name!r} single-agent entry."
            )
        rs_list = flt_state[None].get("running_stats")
        if not rs_list:
            raise ValueError(
                f"Worker {idx} {comp_name!r} state has empty running_stats."
            )
        rs_state = rs_list[0]
        dn = int(rs_state["num_pushes_delta"])
        if dn > 0:
            deltas.append(
                (
                    dn,
                    np.asarray(
                        _deserialize_ndarray(rs_state["mean_delta_array"]),
                        dtype=np.float64,
                    ),
                    np.asarray(
                        _deserialize_ndarray(rs_state["sum_sq_diff_delta_array"]),
                        dtype=np.float64,
                    ),
                )
            )
    return merge_obs_norm_deltas(pipeline, deltas)


def extract_obs_norm_delta(
    runner: NativeSingleAgentEnvRunner,
) -> tuple[int, NDArray[np.float64], NDArray[np.float64]] | None:
    """Return raw ``(delta_count, delta_mean, delta_m2)`` from a worker runner without base64."""
    flt = getattr(runner, "_obs_filter", None)
    if flt is None:
        return None
    _, _, _, _, _, dn, dmean, dm2 = _extract_filter_moments(flt)
    return int(dn), dmean, dm2


def pack_episodes_flat(episodes: Sequence[SingleAgentEpisode]) -> dict[str, Any]:
    """Pack ``SingleAgentEpisode`` objects into flat contiguous NumPy arrays for fast IPC."""
    n_eps = len(episodes)
    if n_eps == 0:
        return {"count": 0}

    lengths = np.fromiter((len(ep) for ep in episodes), dtype=np.int32, count=n_eps)
    total_steps = int(lengths.sum())
    total_obs = total_steps + n_eps

    first_obs = np.asarray(episodes[0].get_observations(), dtype=np.float32)
    first_nonempty = next((ep for ep in episodes if len(ep) > 0), None)
    act_tail = (
        np.asarray(first_nonempty.get_actions(), dtype=np.float32).shape[1:]
        if first_nonempty is not None
        else ()
    )
    obs_buf = np.empty((total_obs, *first_obs.shape[1:]), dtype=np.float32)
    act_buf = np.empty((total_steps, *act_tail), dtype=np.float32)
    rew_buf = np.empty((total_steps,), dtype=np.float32)
    wseq_buf = np.empty((total_steps,), dtype=np.int64)

    has_dist = first_nonempty is not None and all(
        Columns.ACTION_DIST_INPUTS in ep.extra_model_outputs
        and Columns.ACTION_LOGP in ep.extra_model_outputs
        for ep in episodes
        if len(ep) > 0
    )
    dist_buf: NDArray[np.float32] | None = None
    logp_buf: NDArray[np.float32] | None = None
    if has_dist:
        assert first_nonempty is not None
        first_di = np.asarray(
            first_nonempty.get_extra_model_outputs(Columns.ACTION_DIST_INPUTS),
            dtype=np.float32,
        )
        dist_buf = np.empty((total_steps, *first_di.shape[1:]), dtype=np.float32)
        logp_buf = np.empty((total_steps,), dtype=np.float32)

    t_started = np.empty(n_eps, dtype=np.int32)
    terminated = np.empty(n_eps, dtype=np.bool_)
    truncated = np.empty(n_eps, dtype=np.bool_)
    ep_ids: list[str] = []
    last_infos: list[dict[str, Any]] = []
    has_nonempty_info = False

    obs_off = 0
    step_off = 0
    for idx, ep in enumerate(episodes):
        k = int(lengths[idx])
        obs_buf[obs_off : obs_off + k + 1] = np.asarray(
            ep.get_observations(), dtype=np.float32
        )
        if k > 0:
            act_buf[step_off : step_off + k] = np.asarray(
                ep.get_actions(), dtype=np.float32
            )
            rew_buf[step_off : step_off + k] = np.asarray(
                ep.get_rewards(), dtype=np.float32
            )
            if WEIGHTS_SEQ_NO in ep.extra_model_outputs:
                wseq_buf[step_off : step_off + k] = np.asarray(
                    ep.get_extra_model_outputs(WEIGHTS_SEQ_NO), dtype=np.int64
                )
            else:
                wseq_buf[step_off : step_off + k] = 0
            if dist_buf is not None and logp_buf is not None:
                dist_buf[step_off : step_off + k] = np.asarray(
                    ep.get_extra_model_outputs(Columns.ACTION_DIST_INPUTS),
                    dtype=np.float32,
                )
                logp_buf[step_off : step_off + k] = np.asarray(
                    ep.get_extra_model_outputs(Columns.ACTION_LOGP),
                    dtype=np.float32,
                )
        t_started[idx] = -1 if ep.t_started is None else int(ep.t_started)
        terminated[idx] = bool(ep.is_terminated)
        truncated[idx] = bool(ep.is_truncated)
        ep_ids.append(str(ep.id_))
        info = ep.get_infos(-1) if k > 0 else {}
        if isinstance(info, dict) and info:
            has_nonempty_info = True
            last_infos.append(info)
        else:
            last_infos.append({})
        obs_off += k + 1
        step_off += k

    return {
        "count": n_eps,
        "lengths": lengths,
        "obs": obs_buf,
        "actions": act_buf,
        "rewards": rew_buf,
        "weights_seq_no": wseq_buf,
        "action_dist_inputs": dist_buf,
        "action_logp": logp_buf,
        "t_started": t_started,
        "terminated": terminated,
        "truncated": truncated,
        "ep_ids": ep_ids,
        "last_infos": last_infos if has_nonempty_info else None,
    }


def unpack_episodes_flat(
    packed: Mapping[str, Any],
    *,
    obs_space: gym.Space,
    act_space: gym.Space,
    to_numpy: bool = True,
) -> list[SingleAgentEpisode]:
    """Reconstruct ``SingleAgentEpisode`` objects as zero-copy views over flat IPC arrays."""
    n_eps = int(packed.get("count", 0))
    if n_eps == 0:
        return []

    lengths = packed["lengths"]
    obs_buf = packed["obs"]
    act_buf = packed["actions"]
    rew_buf = packed["rewards"]
    wseq_buf = packed["weights_seq_no"]
    dist_buf = packed["action_dist_inputs"]
    logp_buf = packed["action_logp"]
    t_started = packed["t_started"]
    terminated = packed["terminated"]
    truncated = packed["truncated"]
    ep_ids = packed["ep_ids"]
    last_infos = packed["last_infos"]

    out: list[SingleAgentEpisode] = []
    obs_off = 0
    step_off = 0
    for idx in range(n_eps):
        k = int(lengths[idx])
        extra: dict[str, Any] = {
            WEIGHTS_SEQ_NO: wseq_buf[step_off : step_off + k],
        }
        if dist_buf is not None and logp_buf is not None:
            extra[Columns.ACTION_DIST_INPUTS] = dist_buf[step_off : step_off + k]
            extra[Columns.ACTION_LOGP] = logp_buf[step_off : step_off + k]
        infos: list[dict[str, Any]] = [{} for _ in range(k + 1)]
        if last_infos is not None and last_infos[idx]:
            infos[-1] = last_infos[idx]
        ep = SingleAgentEpisode(
            id_=ep_ids[idx],
            observations=obs_buf[obs_off : obs_off + k + 1],
            observation_space=obs_space,
            infos=infos,
            actions=act_buf[step_off : step_off + k],
            action_space=act_space,
            rewards=rew_buf[step_off : step_off + k],
            terminated=bool(terminated[idx]),
            truncated=bool(truncated[idx]),
            extra_model_outputs=extra,
            t_started=None if int(t_started[idx]) < 0 else int(t_started[idx]),
            len_lookback_buffer=0,
        )
        if to_numpy:
            ep = ep.to_numpy()
        out.append(ep)
        obs_off += k + 1
        step_off += k
    return out


def export_rllib_ppo_module(
    module: Any,
    spec: SamplerSpec,
    *,
    explore: bool = True,
    obs_mean: Sequence[float] | NDArray[np.floating] | None = None,
    obs_std: Sequence[float] | NDArray[np.floating] | None = None,
    obs_clip: float | None = None,
    version: int | None = None,
) -> NativePolicy:
    """Export an RLlib ``DefaultPPOTorchRLModule`` (``free_log_std=True``) to ``NativePolicy``."""
    modules, std = _extract_rllib_actor_modules(module)
    action_std = tuple(float(v) for v in std) if explore else ()
    return export_torch_mlp(
        modules,
        spec,
        obs_mean=obs_mean,
        obs_std=obs_std,
        obs_clip=obs_clip,
        action_std=action_std,
        version=version,
    )


def _policy_input_features(spec: SamplerSpec) -> list[dict[str, Any]]:
    inputs: list[dict[str, Any]] = []
    for idx, (name, width) in enumerate(spec.observation):
        feature: dict[str, Any] = {"name": name, "width": width}
        if idx < len(spec.observation_signatures) and spec.observation_signatures[idx]:
            feature["signature"] = spec.observation_signatures[idx]
        inputs.append(feature)
    return inputs


def write_rllib_ppo_policy(
    module: Any,
    spec: SamplerSpec,
    path: str | Path,
    *,
    obs_mean: Sequence[float] | NDArray[np.floating] | None = None,
    obs_std: Sequence[float] | NDArray[np.floating] | None = None,
    obs_clip: float | None = None,
) -> Path:
    """Write a deterministic ``.superdex_policy`` file for ``superdex_eval`` from an RLlib PPO module."""
    modules, _ = _extract_rllib_actor_modules(module)
    extracted = extract_mlp_layers(modules)
    in_dim = int(extracted[0][0].shape[1])
    out_dim = int(extracted[-1][0].shape[0])
    if in_dim != spec.observation_dim:
        raise ValueError(
            f"MLP input dim {in_dim} does not match observation dim {spec.observation_dim}."
        )
    if out_dim != spec.action_dim:
        raise ValueError(
            f"MLP output dim {out_dim} does not match action dim {spec.action_dim}."
        )
    if (obs_mean is None) != (obs_std is None):
        raise ValueError("`obs_mean` and `obs_std` must be provided together.")
    clip_val = validate_obs_clip(obs_clip)
    mean_arr: NDArray[np.float64] | None = None
    std_arr: NDArray[np.float64] | None = None
    if obs_mean is not None and obs_std is not None:
        mean_arr = np.asarray(obs_mean, dtype=np.float64).reshape(-1)
        std_arr = np.asarray(obs_std, dtype=np.float64).reshape(-1)
        if mean_arr.shape[0] != spec.observation_dim or not np.isfinite(mean_arr).all():
            raise ValueError(
                f"obs_mean must be finite with length {spec.observation_dim}."
            )
        if (
            std_arr.shape[0] != spec.observation_dim
            or not np.isfinite(std_arr).all()
            or bool((std_arr <= 0.0).any())
        ):
            raise ValueError(
                f"obs_std must be positive finite with length {spec.observation_dim}."
            )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layers = [
        dense(w.astype(np.float64), np.asarray(b, dtype=np.float64), act)
        for w, b, act in extracted
    ]
    write_policy(
        str(out_path),
        _policy_input_features(spec),
        [{"name": name, "width": width} for name, width in spec.action],
        layers,
        obs_mean=mean_arr,
        obs_std=std_arr,
        obs_clip=clip_val,
    )
    return out_path


def _save_connector_pipeline(pipeline: Any, path: Path) -> None:
    """Save a Ray 2.55 connector pipeline, working around empty-state KeyError in ``save_to_path``."""
    # Pass all component states so save_to_path avoids empty-state KeyError.
    full_state = {
        comp_name: comp.get_state()
        for comp_name, comp in pipeline.get_checkpointable_components()
    }
    pipeline.save_to_path(path, state=full_state)


def save_rllib_checkpoint(  # noqa: C901
    learner: Any,
    checkpoint_dir: str | Path,
    *,
    lab_path: str | None = None,
    spec: SamplerSpec | None = None,
    module_id: str = DEFAULT_MODULE_ID,
    export_superdex_policy: bool = True,
    env_runner: Any = None,
    env_to_module: Any = None,
    module_to_env: Any = None,
    obs_mean: Sequence[float] | NDArray[np.floating] | None = None,
    obs_std: Sequence[float] | NDArray[np.floating] | None = None,
    obs_clip: float | None = None,
    curriculum_state: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save an RLlib-standard checkpoint directory plus optional ``policy.superdex_policy``.

    Writes the ``RLModule`` at ``<checkpoint_dir>/learner_group/learner/rl_module/<module_id>/``,
    matching ``superdex_lab/apps/rllib/checkpoint_policy.py``'s ``restore_policy()`` layout.
    When ``env_runner`` carries an active ``MeanStdFilter`` or an explicit ``env_to_module``
    pipeline is supplied (e.g. a multi-runner driver's merged ``MeanStdFilter``), also persists
    connector pipelines under ``<checkpoint_dir>/env_runner/`` and bakes the frozen
    normalization into ``policy.superdex_policy``.
    """
    root = Path(checkpoint_dir)
    module_dir = root.joinpath(*RLLIB_RL_MODULE_SUBPATH, module_id)
    module_dir.parent.mkdir(parents=True, exist_ok=True)

    module = learner.module[module_id]
    module.save_to_path(module_dir)

    saved_connectors = False
    e2m = env_to_module
    m2e = module_to_env
    if env_runner is not None:
        has_filter = getattr(env_runner, "_obs_filter", None) is not None
        snap = (
            env_runner.obs_norm_snapshot()
            if hasattr(env_runner, "obs_norm_snapshot")
            else None
        )
        if has_filter and snap is None:
            raise RuntimeError(
                "env_runner has an active MeanStdFilter, but obs_norm_snapshot() returned None."
            )
        if snap is not None and obs_mean is None and obs_std is None:
            obs_mean, obs_std, obs_clip = snap
        if snap is not None or has_filter:
            if e2m is None:
                e2m = getattr(env_runner, "_env_to_module", None)
            if m2e is None:
                m2e = getattr(env_runner, "_module_to_env", None)

    resolved_spec = spec
    if resolved_spec is None and env_runner is not None:
        runner_sampler = getattr(env_runner, "_sampler", None)
        if runner_sampler is not None:
            resolved_spec = getattr(runner_sampler, "spec", None)

    if e2m is not None and obs_mean is None and obs_std is None:
        filters = [c for c in _flatten_connectors(e2m) if isinstance(c, MeanStdFilter)]
        if len(filters) == 1 and not getattr(filters[0], "_multi_agent", False):
            obs_mean, obs_std, obs_clip = _obs_norm_from_filter(
                filters[0],
                obs_dim_hint=(
                    None if resolved_spec is None else resolved_spec.observation_dim
                ),
            )

    if e2m is not None:
        env_runner_dir = root / "env_runner"
        _save_connector_pipeline(
            e2m, env_runner_dir / COMPONENT_ENV_TO_MODULE_CONNECTOR
        )
        if m2e is None:
            in_obs = getattr(e2m, "input_observation_space", None)
            in_act = getattr(e2m, "input_action_space", None)
            spaces_dict = {
                INPUT_ENV_SPACES: (in_obs, in_act),
                INPUT_ENV_SINGLE_SPACES: (in_obs, in_act),
                DEFAULT_MODULE_ID: (in_obs, in_act),
            }
            m2e = (
                PPOConfig()
                .environment(normalize_actions=False)
                .build_module_to_env_connector(env=None, spaces=spaces_dict)
            )
        _save_connector_pipeline(
            m2e, env_runner_dir / COMPONENT_MODULE_TO_ENV_CONNECTOR
        )
        saved_connectors = True

    policy_file: str | None = None
    if export_superdex_policy:
        if resolved_spec is None and lab_path is not None:
            resolved_spec = spec_for_lab(lab_path)
        if resolved_spec is not None:
            policy_path = write_rllib_ppo_policy(
                module,
                resolved_spec,
                root / NATIVE_POLICY_FILENAME,
                obs_mean=obs_mean,
                obs_std=obs_std,
                obs_clip=obs_clip,
            )
            policy_file = policy_path.name

    payload: dict[str, Any] = {
        "runner_kind": "native_collector",
        "module_id": module_id,
        "ray_version": str(getattr(ray, "__version__", "unknown")),
        "rl_module_subpath": "/".join((*RLLIB_RL_MODULE_SUBPATH, module_id)),
        "obs_norm": obs_mean is not None or (validate_obs_clip(obs_clip) is not None),
        "connectors_saved": saved_connectors,
    }
    if lab_path is not None:
        payload["lab_path"] = str(lab_path)
    if policy_file is not None:
        payload["superdex_policy"] = policy_file
    if curriculum_state is not None:
        payload["curriculum_state"] = dict(curriculum_state)
    if metadata is not None:
        payload["metadata"] = dict(metadata)

    (root / NATIVE_CHECKPOINT_METADATA).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return root


def load_rllib_rl_module(
    checkpoint_dir: str | Path,
    *,
    module_id: str = DEFAULT_MODULE_ID,
) -> Any:
    """Restore an ``RLModule`` from a standard RLlib checkpoint saved by ``save_rllib_checkpoint``."""
    module_dir = Path(checkpoint_dir).joinpath(*RLLIB_RL_MODULE_SUBPATH, module_id)
    if not module_dir.is_dir():
        raise FileNotFoundError(
            f"RLModule checkpoint directory not found at {module_dir}."
        )
    return RLModule.from_checkpoint(module_dir)


def load_rllib_env_to_module(
    checkpoint_dir: str | Path,
) -> EnvToModulePipeline | None:
    """Restore the saved ``env_to_module`` connector pipeline (e.g. ``MeanStdFilter``), or ``None``."""
    e2m_dir = Path(checkpoint_dir) / "env_runner" / COMPONENT_ENV_TO_MODULE_CONNECTOR
    if not e2m_dir.is_dir():
        return None
    pipeline = EnvToModulePipeline.from_checkpoint(e2m_dir)
    for conn in _flatten_connectors(pipeline):
        if isinstance(conn, MeanStdFilter):
            _reset_mean_std_filter_deltas(conn)
    return pipeline


def build_native_ppo_config(
    lab_path: str,
    *,
    num_envs_per_runner: int = 16,
    rollout_fragment_length: int = 24,
    workers_per_runner: int = 4,
    num_env_runners: int = 0,
    num_runners: int | None = None,
    hidden_dims: Sequence[int] = (64, 64),
    activation: str = "tanh",
    vf_share_layers: bool | None = None,
    lr: float = 3e-4,
    num_epochs: int = 4,
    minibatch_size: int | None = None,
    gae_lambda: float = 0.95,
    use_kl_loss: bool = False,
    grad_clip: float | None = 1.0,
    vf_clip_param: float = float("inf"),
    seed: int = 0,
    variant: str = "train",
    episode_stride: int = DEFAULT_EPISODE_STRIDE,
    reject_nonfinite: bool = False,
    track_curricula: bool = False,
    auto_step_curricula: bool = False,
    obs_norm: bool = False,
    obs_clip: float = 10.0,
    spaces: tuple[gym.spaces.Box, gym.spaces.Box] | None = None,
    evaluation_num_env_runners: int | None = None,
    evaluation_interval: int | None = None,
    evaluation_duration: int = 1,
) -> PPOConfig:
    """Build a Ray 2.55 ``PPOConfig`` pre-wired to ``NativeSingleAgentEnvRunner`` invariants."""
    if num_envs_per_runner < 1:
        raise ValueError("`num_envs_per_runner` must be at least 1.")
    if rollout_fragment_length < 1:
        raise ValueError("`rollout_fragment_length` must be at least 1.")
    if workers_per_runner < 1:
        raise ValueError("`workers_per_runner` must be at least 1.")
    if num_env_runners < 0:
        raise ValueError("`num_env_runners` must be non-negative.")
    if obs_norm and (not np.isfinite(obs_clip) or float(obs_clip) <= 0.0):
        raise ValueError(
            f"`obs_clip` must be finite and positive when `obs_norm=True`, got {obs_clip!r}."
        )

    obs_space, act_space = (
        spaces if spaces is not None else native_spaces_for_lab(lab_path)
    )
    effective_runners = max(
        1, num_runners if num_runners is not None else num_env_runners
    )
    if auto_step_curricula and (effective_runners > 1 or num_env_runners > 0):
        raise ValueError(
            "`auto_step_curricula=True` is supported only for a single runner "
            "(`num_runners <= 1` and `num_env_runners == 0`); pool sums across "
            "runners and call `step_curricula(...)` manually."
        )
    train_batch = effective_runners * num_envs_per_runner * rollout_fragment_length
    mb_size = (
        minibatch_size
        if minibatch_size is not None
        else min(train_batch, max(32, train_batch // 4))
    )

    env_cfg: dict[str, Any] = {
        "lab_path": lab_path,
        "workers": workers_per_runner,
        "seed": seed,
        "variant": variant,
        "episode_stride": episode_stride,
        "reject_nonfinite": reject_nonfinite,
        "track_curricula": track_curricula,
        "auto_step_curricula": auto_step_curricula,
    }
    model_cfg: dict[str, Any] = {
        "fcnet_hiddens": [int(d) for d in hidden_dims],
        "fcnet_activation": activation,
        "free_log_std": True,
    }
    if vf_share_layers is not None:
        model_cfg["vf_share_layers"] = vf_share_layers
    cfg = (
        PPOConfig()
        .environment(
            env=None,
            observation_space=obs_space,
            action_space=act_space,
            normalize_actions=False,
            env_config=env_cfg,
        )
        .env_runners(
            env_runner_cls=NativeSingleAgentEnvRunner,
            num_env_runners=num_env_runners,
            num_envs_per_env_runner=num_envs_per_runner,
            num_cpus_per_env_runner=workers_per_runner,
            rollout_fragment_length=rollout_fragment_length,
            episode_lookback_horizon=0,
            env_to_module_connector=(
                (
                    lambda env, spaces, device, _clip=float(obs_clip): MeanStdFilter(
                        clip_by_value=_clip
                    )
                )
                if obs_norm
                else None
            ),
        )
        .rl_module(model_config=model_cfg)
        .learners(learner_class=NativePPOTorchLearner)
        .training(
            train_batch_size_per_learner=train_batch,
            minibatch_size=mb_size,
            num_epochs=num_epochs,
            lr=lr,
            lambda_=gae_lambda,
            use_kl_loss=use_kl_loss,
            grad_clip=grad_clip,
            grad_clip_by="global_norm",
            vf_clip_param=vf_clip_param,
        )
    )
    if evaluation_interval is not None:
        eval_runners = (
            1 if evaluation_num_env_runners is None else evaluation_num_env_runners
        )
        if num_env_runners == 0 and eval_runners < 1:
            raise ValueError(
                "Periodic RLlib evaluation alongside a local NativeSingleAgentEnvRunner "
                "requires `evaluation_num_env_runners >= 1` (one C++ Collector per process)."
            )
        eval_env_cfg = {
            **env_cfg,
            "track_curricula": False,
            "auto_step_curricula": False,
        }
        cfg = cfg.evaluation(
            evaluation_interval=evaluation_interval,
            evaluation_duration=evaluation_duration,
            evaluation_duration_unit="episodes",
            evaluation_num_env_runners=eval_runners,
            evaluation_config={
                "explore": False,
                "env_config": eval_env_cfg,
            },
        )
    return cfg


def _zero_random_policy(spec: SamplerSpec, *, version: int) -> NativePolicy:
    """Zero-mean unit-Gaussian native policy for ``random_actions=True`` warmup."""
    net = nn.Sequential(nn.Linear(spec.observation_dim, spec.action_dim))
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].bias.zero_()
    return export_torch_mlp(
        net,
        spec,
        action_std=(1.0,) * spec.action_dim,
        version=version,
    )


def _score_pieces_closed_form(
    pieces: Sequence[EpisodePiece],
    log_std: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute diagonal-Gaussian ``ACTION_DIST_INPUTS`` and ``ACTION_LOGP`` in one float32 pass."""
    total = sum(p.steps for p in pieces)
    act_dim = int(log_std.shape[0])
    if total == 0:
        return (
            np.zeros((0, 2 * act_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    dist_inputs = np.empty((total, 2 * act_dim), dtype=np.float32)
    act_all = np.empty((total, act_dim), dtype=np.float32)
    offset = 0
    for p in pieces:
        k = p.steps
        assert p.policy_mean is not None
        dist_inputs[offset : offset + k, :act_dim] = p.policy_mean
        act_all[offset : offset + k] = p.action
        offset += k
    dist_inputs[:, act_dim:] = log_std

    mean_all = dist_inputs[:, :act_dim]
    scale = np.exp(log_std)
    inv_std = np.float32(1.0) / scale
    const = np.float32(-np.sum(log_std, dtype=np.float64) - act_dim * _LOG_SQRT_2PI)
    z = (act_all - mean_all) * inv_std
    np.square(z, out=z)
    logp = (np.float32(-0.5) * np.sum(z, axis=-1) + const).astype(
        np.float32, copy=False
    )
    return dist_inputs, logp


def _score_pieces_with_module(
    module: Any,
    pieces: Sequence[EpisodePiece],
    *,
    device: torch.device,
    obs_snap: _ObsNormSnapshot | None = None,
    normalized_step_obs: NDArray[np.float32] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Fallback batched Torch scoring when closed-form scoring does not apply."""
    total = sum(p.steps for p in pieces)
    if total == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    if normalized_step_obs is not None:
        all_obs = normalized_step_obs
    else:
        all_obs = np.concatenate([p.observation[:-1] for p in pieces], axis=0)
        if obs_snap is not None:
            all_obs = _normalize_obs_array(all_obs, obs_snap)
    all_act = np.concatenate([p.action for p in pieces], axis=0)
    obs_t = torch.as_tensor(all_obs, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(all_act, dtype=torch.float32, device=device)

    with torch.no_grad():
        out = module.forward_exploration({Columns.OBS: obs_t})
        dist_inputs_t = out[Columns.ACTION_DIST_INPUTS]
        dist_cls = module.get_exploration_action_dist_cls()
        dist = dist_cls.from_logits(dist_inputs_t)
        logp_t = dist.logp(act_t)

    return (
        dist_inputs_t.detach().cpu().numpy().astype(np.float32, copy=False),
        logp_t.detach().cpu().numpy().astype(np.float32, copy=False),
    )


@dataclass(frozen=True)
class _EpisodeMetricsStub:
    """Lightweight metrics record so Ray's ongoing/done episode caches never pin window buffers."""

    id_: str
    is_done: bool
    _length: int
    _return: float
    _duration_s: float = 0.0

    def __len__(self) -> int:
        return self._length

    def get_return(self) -> float:
        return self._return

    def get_duration_s(self) -> float:
        return self._duration_s


class NativeSingleAgentEnvRunner(SingleAgentEnvRunner):
    """RLlib 2.55 ``SingleAgentEnvRunner`` backed by one C++ ``RolloutSampler`` per process.

    Notes:
    - C++ ``Collector`` allows one live engine per process. Always run evaluation on a
      separate remote actor (``evaluation_num_env_runners >= 1``) rather than creating a
      second local runner in the same process.
    - Supports Ray 2.55 ``DefaultPPOTorchRLModule`` (``free_log_std=True``) in raw
      env==learner action coordinates. For Python-stepped Gymnasium tasks,
      custom connectors, action normalization, or custom/stateful
      RLModules, use ``SingleAgentHybridVectorEnvRunner``
      (``superdex_lab/apps/rllib/vector/single_agent_hybrid_env_runner.py``) or
      RLlib's stock Gymnasium ``SingleAgentEnvRunner``.
    - Opt-in curriculum tracking: set ``env_config={'track_curricula': True}`` (and
      optionally ``'auto_step_curricula': True`` for single-runner setups) to advance lab
      curricula through ``CurriculumTracker``; multi-runner setups pool
      ``last_curriculum_sums`` and call ``step_curricula(...)`` with ``reduce_sums``.
    - Callers driving the runner directly outside ``Algorithm.train()`` should call
      ``runner.get_metrics()`` periodically so inherited episode metrics buffers drain.
    """

    def __init__(self, *, config: Any, **kwargs: Any) -> None:
        _check_ray_version()
        self._sampler: RolloutSampler | None = None
        self._lab_path: str | None = None
        self._owns_collector_slot: bool = False
        self._active_t0: dict[int, int] = {}
        self._dropped_episodes: set[int] = set()
        self._cached_policy: NativePolicy | None = None
        self._cached_policy_key: tuple[int, bool, int] | None = None
        self._cached_obs_snap: _ObsNormSnapshot | None = None
        self._obs_filter: MeanStdFilter | None = None
        self._obs_filter_rev: int = 0
        self._local_complete_episode: int = _COMPLETE_EPISODE_BASE
        self._local_eval_episode: int = _EVAL_EPISODE_BASE
        self._reject_nonfinite: bool = False
        self._track_curricula: bool = False
        self._auto_step_curricula: bool = False
        self._last_curriculum_sums: NDArray[np.float64] | None = None
        self._last_window_decisions: int = 0
        self._last_curriculum_metrics: dict[str, float] = {}
        self._last_curriculum_consumed: bool = True
        self._attempted_steps: int = 0
        self._nonfinite_episodes_skipped: int = 0
        self._nonfinite_eval_episodes_skipped: int = 0
        self._reset_epoch: int = 0
        self._next_first_episode: int | None = None

        self._validate_config(config)
        try:
            super().__init__(config=config, **kwargs)
            self._obs_filter = _extract_user_obs_filter(
                config,
                self._env_to_module,
                env=self.env,
                spaces=self.get_spaces(),
                device=self._device,
            )
        except BaseException:
            self._close_sampler()
            raise

    @staticmethod
    def _validate_config(config: Any) -> None:
        if getattr(config, "_module_to_env_connector", None) is not None:
            raise ValueError(
                "NativeSingleAgentEnvRunner runs inference in C++ and bypasses custom "
                "module_to_env connectors; configure action scaling/squashing via "
                "export_torch_mlp or use SingleAgentHybridVectorEnvRunner / a "
                "Gymnasium EnvRunner."
            )
        lookback = int(getattr(config, "episode_lookback_horizon", 0) or 0)
        if lookback != 0:
            raise ValueError(
                f"NativeSingleAgentEnvRunner packs episodes with len_lookback_buffer=0 "
                f"and requires `episode_lookback_horizon=0` explicitly (got {lookback})."
            )
        env_cfg = dict(getattr(config, "env_config", None) or {})
        track_curricula = bool(env_cfg.get("track_curricula", False))
        auto_step = bool(env_cfg.get("auto_step_curricula", False))
        if auto_step and not track_curricula:
            raise ValueError(
                "`env_config['auto_step_curricula']=True` requires "
                "`env_config['track_curricula']=True`."
            )
        if auto_step and int(getattr(config, "num_env_runners", 0) or 0) > 0:
            raise ValueError(
                "`env_config['auto_step_curricula']=True` is supported only for a single "
                "runner (`num_env_runners=0`); for multi-runner setups, pool "
                "`last_curriculum_sums` across runners and call `step_curricula(...)` "
                "with explicit `reduce_sums`, `total_envs`, and `decisions`."
            )

    def _validate_action_semantics(self, spec: SamplerSpec) -> None:
        act_space = getattr(self.config, "action_space", None)
        has_bounded_box = isinstance(act_space, gym.spaces.Box) and bool(
            np.isfinite(act_space.low).any() or np.isfinite(act_space.high).any()
        )
        if getattr(self.config, "normalize_actions", False) and (
            spec.clip_actions is not None or has_bounded_box
        ):
            raise ValueError(
                "Bounded action space paired with `config.normalize_actions=True` expects "
                "ModuleToEnv action rescaling that native C++ MlpPolicy does not run, "
                "causing learner vs. env action-coordinate mismatch. Set "
                "`normalize_actions=False` or use SingleAgentHybridVectorEnvRunner / a "
                "Gymnasium EnvRunner."
            )

    def _acquire_collector_slot(self) -> None:
        global _ACTIVE_RUNNER_COUNT
        if self._owns_collector_slot:
            return
        with _ACTIVE_RUNNER_LOCK:
            if _ACTIVE_RUNNER_COUNT > 0:
                raise RuntimeError(
                    "Only one live NativeSingleAgentEnvRunner (C++ Collector) may exist "
                    "per process. When enabling RLlib periodic evaluation alongside a "
                    "local runner, set `evaluation_num_env_runners >= 1` so evaluation "
                    "runs in a separate worker process."
                )
            _ACTIVE_RUNNER_COUNT += 1
            self._owns_collector_slot = True

    def _release_collector_slot(self) -> None:
        global _ACTIVE_RUNNER_COUNT
        if not self._owns_collector_slot:
            return
        with _ACTIVE_RUNNER_LOCK:
            _ACTIVE_RUNNER_COUNT = max(0, _ACTIVE_RUNNER_COUNT - 1)
            self._owns_collector_slot = False

    @override(SingleAgentEnvRunner)
    def make_env(self) -> None:
        prev_curriculum_state: dict[str, Any] | None = None
        prev_lab_path = self._lab_path
        if self._sampler is not None:
            if not self._sampler.closed and self._track_curricula:
                prev_curriculum_state = self._sampler.curriculum_state()
            self._sampler.close()
            self._sampler = None
        self._active_t0.clear()
        self._dropped_episodes.clear()
        if hasattr(self, "_ongoing_episodes_for_metrics"):
            self._ongoing_episodes_for_metrics.clear()

        env_cfg = dict(self.config.env_config or {})
        lab_path = env_cfg.get("lab_path")
        if not lab_path:
            raise ValueError(
                "NativeSingleAgentEnvRunner requires `env_config={'lab_path': ...}`."
            )
        if "policy_exporter" in env_cfg:
            raise ValueError(
                "Custom `policy_exporter` hooks are not supported in NativeSingleAgentEnvRunner "
                "because behavior log-probs require verified env==learner action coordinates; "
                "use DefaultPPOTorchRLModule(free_log_std=True) or a standard Gymnasium EnvRunner."
            )

        worker_idx = int(self.worker_index or 0)
        num_streams = int(self.config.num_envs_per_env_runner)
        workers = int(
            env_cfg.get(
                "workers",
                max(1, int(self.config.num_cpus_per_env_runner or 1)),
            )
        )
        base_seed = int(env_cfg.get("seed", 0))
        episode_stride = int(env_cfg.get("episode_stride", DEFAULT_EPISODE_STRIDE))
        variant = str(env_cfg.get("variant", "train"))
        self._reject_nonfinite = bool(env_cfg.get("reject_nonfinite", False))
        self._track_curricula = bool(env_cfg.get("track_curricula", False))
        self._auto_step_curricula = bool(env_cfg.get("auto_step_curricula", False))
        self._last_curriculum_sums = None
        self._last_window_decisions = 0
        self._last_curriculum_metrics = {}
        self._last_curriculum_consumed = True

        if self._next_first_episode is None:
            first_episode = worker_idx * episode_stride
            self._local_complete_episode = (
                _COMPLETE_EPISODE_BASE + worker_idx * episode_stride
            )
            self._local_eval_episode = _EVAL_EPISODE_BASE + worker_idx * episode_stride
        else:
            first_episode = self._next_first_episode
        self._next_first_episode = first_episode + num_streams
        seed = base_seed + worker_idx * 1000 + self._reset_epoch
        self._reset_epoch += 1

        self._acquire_collector_slot()
        try:
            sampler = RolloutSampler(
                str(lab_path),
                num_streams=num_streams,
                workers=workers,
                seed=seed,
                first_episode=first_episode,
                variant=variant,
                track_curricula=self._track_curricula,
            )
            self._validate_action_semantics(sampler.spec)
            if (
                prev_curriculum_state is not None
                and self._track_curricula
                and prev_lab_path == str(lab_path)
            ):
                sampler.load_curriculum_state(prev_curriculum_state)
        except BaseException:
            if "sampler" in locals():
                sampler.close()
            self._release_collector_slot()
            raise

        self._sampler = sampler
        self._lab_path = str(lab_path)
        self.num_envs = self._sampler.num_streams
        self.env = _NativeSpaceEnv(
            self._sampler.spec,
            self.num_envs,
            self._close_sampler,
        )
        self._needs_initial_reset = False

    def _close_sampler(self) -> None:
        if self._sampler is not None:
            try:
                self._sampler.close()
            finally:
                self._sampler = None
        self._release_collector_slot()
        self._active_t0.clear()
        self._dropped_episodes.clear()
        if hasattr(self, "_ongoing_episodes_for_metrics"):
            self._ongoing_episodes_for_metrics.clear()
        self._cached_policy = None
        self._cached_policy_key = None
        self._cached_obs_snap = None
        self._last_curriculum_sums = None
        self._last_window_decisions = 0
        self._last_curriculum_metrics = {}
        self._last_curriculum_consumed = True

    @property
    def last_curriculum_sums(self) -> NDArray[np.float64] | None:
        """Per-step curriculum sums ``[T, C]`` from the most recent training window."""
        return self._last_curriculum_sums

    @property
    def last_window_decisions(self) -> int:
        """Total decisions reported in the most recent training window."""
        return self._last_window_decisions

    @property
    def last_curriculum_metrics(self) -> dict[str, float]:
        """Most recent ``Curriculum/<name>`` metrics returned by ``step_curricula()``."""
        return dict(self._last_curriculum_metrics)

    def _require_sampler(self) -> RolloutSampler:
        if self._sampler is None:
            raise RuntimeError(
                "NativeSingleAgentEnvRunner has no active RolloutSampler."
            )
        return self._sampler

    def set_globals(self, values: Mapping[str, float]) -> None:
        """Push global parameter values to the underlying ``RolloutSampler``."""
        self._require_sampler().set_globals(values)

    def curriculum_state(self) -> dict[str, Any]:
        """Return checkpointable curriculum state matching ``superdex-train``."""
        return self._require_sampler().curriculum_state()

    def load_curriculum_state(
        self, state: Mapping[str, Any], *, total_envs: int | None = None
    ) -> None:
        """Restore curriculum state and push declared globals to the Collector."""
        self._require_sampler().load_curriculum_state(state, total_envs=total_envs)

    def step_curricula(
        self,
        *,
        reduce_sums: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
        total_envs: int | None = None,
        decisions: int | None = None,
    ) -> dict[str, float]:
        """Pool the most recent training window's curriculum sums once and push updated globals."""
        sampler = self._require_sampler()
        if self._last_window_decisions <= 0 and decisions is None:
            raise RuntimeError(
                "No training window has been sampled yet; call sample() before step_curricula()."
            )
        if self._last_curriculum_consumed:
            raise RuntimeError(
                "The most recent training window's curriculum sums were already stepped; "
                "call sample() before calling step_curricula() again."
            )
        if reduce_sums is not None and (decisions is None or total_envs is None):
            raise ValueError(
                "Passing `reduce_sums` requires explicit global `decisions` and "
                "`total_envs` so all ranks share one decision clock."
            )
        n_dec = self._last_window_decisions if decisions is None else decisions
        metrics = sampler.step_curricula_sums(
            self._last_curriculum_sums,
            decisions=n_dec,
            total_envs=total_envs,
            reduce_sums=reduce_sums,
        )
        self._last_curriculum_consumed = True
        self._last_curriculum_metrics = dict(metrics)
        return metrics

    def obs_norm_snapshot(
        self,
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float] | None:
        """Return frozen ``(obs_mean, obs_std, obs_clip)`` if a ``MeanStdFilter`` is active."""
        if self._obs_filter is None:
            return None
        space_hint = (
            self.env.single_observation_space
            if self.env is not None
            else getattr(self.config, "observation_space", None)
        )
        obs_dim_hint = (
            self._sampler.spec.observation_dim if self._sampler is not None else None
        )
        return _obs_norm_from_filter(
            self._obs_filter,
            obs_dim_hint=obs_dim_hint,
            space_hint=space_hint,
        )

    @override(SingleAgentEnvRunner)
    def set_state(self, state: StateDict) -> None:
        super().set_state(state)
        if COMPONENT_ENV_TO_MODULE_CONNECTOR in state and self._obs_filter is not None:
            _reset_mean_std_filter_deltas(self._obs_filter)
            self._obs_filter_rev += 1
        self._cached_policy = None
        self._cached_policy_key = None
        self._cached_obs_snap = None

    @override(SingleAgentEnvRunner)
    def stop(self) -> None:
        self._close_sampler()

    def _policy_for_window(
        self, *, explore: bool, random_actions: bool
    ) -> tuple[NativePolicy, _ObsNormSnapshot | None]:
        assert self._sampler is not None
        assert self.env is not None
        version = int(self._weights_seq_no)
        key = (version, explore, self._obs_filter_rev)
        if (
            not random_actions
            and self.module is not None
            and self._cached_policy is not None
            and self._cached_policy_key == key
        ):
            return self._cached_policy, self._cached_obs_snap

        obs_snap = (
            _snapshot_mean_std_filter(
                self._obs_filter,
                self._sampler.spec.observation_dim,
                self.env.single_observation_space,
            )
            if self._obs_filter is not None
            else None
        )
        if random_actions or self.module is None:
            return _zero_random_policy(self._sampler.spec, version=version), obs_snap

        policy = export_rllib_ppo_module(
            self.module,
            self._sampler.spec,
            explore=explore,
            obs_mean=None if obs_snap is None else obs_snap.mean,
            obs_std=None if obs_snap is None else obs_snap.std,
            obs_clip=0.0 if obs_snap is None else obs_snap.clip,
            version=version,
        )
        self._cached_policy = policy
        self._cached_policy_key = key
        self._cached_obs_snap = obs_snap
        return policy, obs_snap

    def sample_flat(
        self,
        *,
        num_timesteps: int | None = None,
        num_episodes: int | None = None,
        explore: bool = True,
        random_actions: bool = False,
        force_reset: bool = False,
    ) -> dict[str, Any]:
        """Collect one window directly into flat NumPy IPC arrays without building ``SingleAgentEpisode``s."""
        flat, _, _ = self._sample_flat_impl(
            num_timesteps=num_timesteps,
            num_episodes=num_episodes,
            explore=explore,
            random_actions=random_actions,
            force_reset=force_reset,
        )
        return flat

    @override(SingleAgentEnvRunner)
    def _sample(
        self,
        *,
        num_timesteps: int | None = None,
        num_episodes: int | None = None,
        explore: bool = True,
        random_actions: bool = False,
        force_reset: bool = False,
    ) -> list[SingleAgentEpisode]:
        flat, obs_space, act_space = self._sample_flat_impl(
            num_timesteps=num_timesteps,
            num_episodes=num_episodes,
            explore=explore,
            random_actions=random_actions,
            force_reset=force_reset,
        )
        return unpack_episodes_flat(
            flat,
            obs_space=obs_space,
            act_space=act_space,
            to_numpy=bool(self.episodes_to_numpy),
        )

    def _sample_flat_impl(  # noqa: C901
        self,
        *,
        num_timesteps: int | None = None,
        num_episodes: int | None = None,
        explore: bool = True,
        random_actions: bool = False,
        force_reset: bool = False,
    ) -> tuple[dict[str, Any], gym.Space, gym.Space]:
        if self._sampler is None or self.env is None:
            raise RuntimeError(
                "NativeSingleAgentEnvRunner has no active RolloutSampler."
            )

        if force_reset and num_episodes is None:
            self.make_env()
            assert self._sampler is not None

        policy, obs_snap = self._policy_for_window(
            explore=explore, random_actions=random_actions
        )
        obs_space = (
            obs_snap.obs_space
            if obs_snap is not None
            else self.env.single_observation_space
        )
        act_space = self.env.single_action_space

        if num_episodes is not None:
            is_eval = not explore
            if is_eval:
                first_ep = self._local_eval_episode
                self._local_eval_episode += num_episodes
            else:
                # Disjoint namespace from parked training streams prevents ID reuse when
                # mixing num_episodes and num_timesteps calls.
                first_ep = self._local_complete_episode
                self._local_complete_episode += num_episodes
            pieces = self._sampler.evaluate(
                policy, first_episode=first_ep, count=num_episodes
            )
            if (
                not is_eval
                and self._reject_nonfinite
                and any(p.is_nonfinite or not bool(p.valid.all()) for p in pieces)
            ):
                raise ValueError(
                    "Refusing complete-episodes rollout containing non-finite transitions "
                    "(reject_nonfinite=True)."
                )
            flat = self._pieces_to_flat(
                pieces,
                is_eval=is_eval,
                track_training_ids=False,
                score_module=(
                    explore and not random_actions and self.module is not None
                ),
                total_steps=sum(p.steps for p in pieces),
                sampling_policy=policy,
                obs_snap=obs_snap,
            )
            return flat, obs_space, act_space

        target_steps = int(num_timesteps or self.num_envs)
        steps_per_stream = max(1, math.ceil(target_steps / self.num_envs))
        if steps_per_stream * self.num_envs != target_steps:
            logger.warning(
                "num_timesteps=%d is not divisible by num_envs=%d; collecting %d decisions.",
                target_steps,
                self.num_envs,
                steps_per_stream * self.num_envs,
            )
        batch = self._sampler.sample(policy, steps_per_stream=steps_per_stream)
        if self._reject_nonfinite and batch.has_nonfinite:
            for piece in batch.pieces:
                if self._next_first_episode is not None:
                    self._next_first_episode = max(
                        self._next_first_episode, piece.episode + 1
                    )
                self._active_t0.pop(piece.episode, None)
                self._ongoing_episodes_for_metrics.pop(
                    f"native-ep-{piece.episode}", None
                )
                if piece.is_done:
                    self._dropped_episodes.discard(piece.episode)
                else:
                    self._dropped_episodes.add(piece.episode)
            raise ValueError(
                "Refusing rollout window containing non-finite transitions (reject_nonfinite=True)."
            )
        flat = self._pieces_to_flat(
            batch.pieces,
            is_eval=False,
            track_training_ids=True,
            score_module=(explore and not random_actions and self.module is not None),
            total_steps=batch.decisions,
            sampling_policy=policy,
            obs_snap=obs_snap,
            update_obs_stats=explore,
        )
        if explore:
            self._last_curriculum_sums = batch.curriculum_sums
            self._last_window_decisions = batch.decisions
            self._last_curriculum_consumed = False
            if self._auto_step_curricula:
                self.step_curricula()
        return flat, obs_space, act_space

    def _pieces_to_flat(  # noqa: C901
        self,
        pieces: tuple[EpisodePiece, ...],
        *,
        is_eval: bool,
        track_training_ids: bool,
        score_module: bool,
        total_steps: int,
        sampling_policy: NativePolicy | None = None,
        obs_snap: _ObsNormSnapshot | None = None,
        update_obs_stats: bool | None = None,
    ) -> dict[str, Any]:
        assert self.env is not None

        valid_pieces: list[EpisodePiece] = []
        invalid_steps = 0
        for piece in pieces:
            if track_training_ids and self._next_first_episode is not None:
                self._next_first_episode = max(
                    self._next_first_episode, piece.episode + 1
                )
            if piece.steps == 0:
                continue
            if track_training_ids and piece.episode in self._dropped_episodes:
                if piece.is_done:
                    self._dropped_episodes.discard(piece.episode)
                continue
            if piece.is_nonfinite or not bool(piece.valid.all()):
                invalid_steps += piece.steps
                if is_eval:
                    self._nonfinite_eval_episodes_skipped += 1
                else:
                    self._nonfinite_episodes_skipped += 1
                if track_training_ids:
                    self._active_t0.pop(piece.episode, None)
                    self._ongoing_episodes_for_metrics.pop(
                        f"native-ep-{piece.episode}", None
                    )
                    if not piece.is_done:
                        self._dropped_episodes.add(piece.episode)
                logger.warning(
                    "Skipping non-finite %s piece episode=%d (outcome=%d).",
                    "eval" if is_eval else "train",
                    piece.episode,
                    piece.outcome,
                )
                continue
            valid_pieces.append(piece)

        self._attempted_steps += total_steps
        returned_steps = sum(p.steps for p in valid_pieces)
        if total_steps > 0 and returned_steps == 0:
            if invalid_steps == 0:
                # All pieces were valid parts of episodes dropped earlier; return empty to advance.
                return {"count": 0}
            if is_eval:
                raise RuntimeError(
                    f"All {len(pieces)} evaluation episodes ({total_steps} steps) were "
                    "invalid/NONFINITE (0 valid episodes returned)."
                )
            raise RuntimeError(
                f"All {total_steps} sampled training decisions were invalid/NONFINITE "
                "(0 valid steps returned); aborting to prevent an infinite RLlib sampling loop."
            )
        if not valid_pieces:
            return {"count": 0}

        # Put done pieces before ongoing ones, as RLlib does.
        ordered = [p for p in valid_pieces if p.is_done] + [
            p for p in valid_pieces if not p.is_done
        ]
        n_eps = len(ordered)
        obs_dim = int(ordered[0].observation.shape[1])
        act_shape = ordered[0].action.shape[1:]
        total_obs_rows = returned_steps + n_eps

        obs_buf = np.empty((total_obs_rows, obs_dim), dtype=np.float32)
        act_buf = np.empty((returned_steps, *act_shape), dtype=np.float32)
        rew_buf = np.empty((returned_steps,), dtype=np.float32)
        wseq_buf = np.empty((returned_steps,), dtype=np.int64)
        piece_obs_offsets: list[int] = []
        lengths = np.empty(n_eps, dtype=np.int32)
        t_started = np.empty(n_eps, dtype=np.int32)
        terminated = np.empty(n_eps, dtype=np.bool_)
        truncated = np.empty(n_eps, dtype=np.bool_)
        ep_ids: list[str] = []
        last_infos: list[dict[str, Any]] | None = [] if is_eval else None
        done_count = 0

        row_off = 0
        step_off = 0
        metric_names = (
            self._sampler.spec.metric_names
            if is_eval and self._sampler is not None
            else ()
        )
        for idx, piece in enumerate(ordered):
            k = piece.steps
            ep_id = f"native-ep-{piece.episode}"
            if track_training_ids:
                assert self._sampler is not None
                expected_t0 = self._active_t0.pop(piece.episode, None)
                if expected_t0 is not None:
                    if expected_t0 != piece.t0:
                        raise RuntimeError(
                            f"Continuation mismatch for episode {piece.episode}: "
                            f"expected t0={expected_t0}, got t0={piece.t0}."
                        )
                elif piece.t0 != 0:
                    if not self._sampler.is_initial_stream_episode(
                        piece.episode, piece.t0
                    ):
                        raise RuntimeError(
                            f"Continuation mismatch for episode {piece.episode}: "
                            f"expected t0=None, got t0={piece.t0}."
                        )

            piece_obs_offsets.append(row_off)
            obs_buf[row_off : row_off + k + 1] = piece.observation[: k + 1]
            act_buf[step_off : step_off + k] = piece.action
            rew_slice = rew_buf[step_off : step_off + k]
            rew_slice[...] = piece.reward
            wseq_buf[step_off : step_off + k] = piece.policy_version
            lengths[idx] = k
            t_started[idx] = -1 if piece.t0 is None else int(piece.t0)
            terminated[idx] = bool(piece.is_terminated)
            truncated[idx] = bool(piece.is_truncated)
            ep_ids.append(ep_id)

            if last_infos is not None:
                ep_metrics: dict[str, float] = {}
                if metric_names and piece.metrics.size > 0:
                    for col, name in enumerate(metric_names):
                        ep_metrics[f"{name}_max"] = float(piece.metrics[:, col].max())
                        ep_metrics[f"{name}_last"] = float(piece.metrics[-1, col])
                last_infos.append(
                    {
                        "outcome": int(piece.outcome),
                        "metrics": ep_metrics,
                    }
                )

            stub = _EpisodeMetricsStub(
                id_=ep_id,
                is_done=bool(piece.is_done),
                _length=k,
                _return=float(rew_slice.sum()),
            )
            if piece.is_done:
                done_count += 1
                self._done_episodes_for_metrics.append(
                    stub
                )  # pyrefly: ignore[bad-argument-type]
            else:
                if track_training_ids:
                    self._active_t0[piece.episode] = piece.t0 + k
                self._ongoing_episodes_for_metrics[ep_id].append(
                    stub
                )  # pyrefly: ignore[bad-argument-type]

            row_off += k + 1
            step_off += k

        # Update running stats on raw valid [:k] decision slices BEFORE normalizing in place.
        should_update_stats = (
            (not is_eval) if update_obs_stats is None else update_obs_stats
        )
        if (
            should_update_stats
            and self._obs_filter is not None
            and self._obs_filter._update_stats
        ):
            step_slices = [
                obs_buf[off : off + p.steps]
                for p, off in zip(ordered, piece_obs_offsets)
            ]
            _update_mean_std_filter_slices(self._obs_filter, step_slices)
            self._obs_filter_rev += 1
            self._cached_policy = None
            self._cached_policy_key = None
            self._cached_obs_snap = None

        # Normalize the whole buffer with the pre-update stats.
        if obs_snap is not None:
            _normalize_obs_inplace(obs_buf, obs_snap)

        pi_head = getattr(self.module, "pi", None) if self.module is not None else None
        use_closed_form = (
            score_module
            and isinstance(pi_head, TorchFreeLogStdMLPHead)
            and sampling_policy is not None
            and bool(sampling_policy.action_std)
            and all(p.policy_mean is not None for p in ordered)
        )
        log_std_np = (
            np.log(np.asarray(sampling_policy.action_std, dtype=np.float64)).astype(
                np.float32
            )
            if use_closed_form and sampling_policy is not None
            else None
        )

        dist_inputs_all: NDArray[np.float32] | None = None
        logp_all: NDArray[np.float32] | None = None
        if use_closed_form and log_std_np is not None:
            dist_inputs_all, logp_all = _score_pieces_closed_form(ordered, log_std_np)
        elif score_module:
            fallback_obs = np.concatenate(
                [
                    obs_buf[off : off + p.steps]
                    for p, off in zip(ordered, piece_obs_offsets)
                ],
                axis=0,
            )
            dist_inputs_all, logp_all = _score_pieces_with_module(
                self.module,
                ordered,
                device=self._device,
                obs_snap=obs_snap,
                normalized_step_obs=fallback_obs,
            )

        self._log_env_steps(
            metric=self._metrics_num_env_steps_sampled, num_steps=returned_steps
        )
        self._increase_sampled_metrics(returned_steps, done_count)
        return {
            "count": n_eps,
            "lengths": lengths,
            "obs": obs_buf,
            "actions": act_buf,
            "rewards": rew_buf,
            "weights_seq_no": wseq_buf,
            "action_dist_inputs": dist_inputs_all,
            "action_logp": logp_all,
            "t_started": t_started,
            "terminated": terminated,
            "truncated": truncated,
            "ep_ids": ep_ids,
            "last_infos": last_infos,
        }
