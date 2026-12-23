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

"""Canonical ``PolicyContract`` validated on checkpoint save and restore."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Protocol, runtime_checkable, TYPE_CHECKING

if TYPE_CHECKING:
    from superdex.learning.common.run import EnvSpec


def _strict_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"PolicyContract.{name} must be int, got {type(value).__name__}"
        )
    return value


def _strict_str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(
            f"PolicyContract.{name} must be str, got {type(value).__name__}"
        )
    return value


def _str_tuple(name: str, values: Any) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(
            f"PolicyContract.{name} must be a sequence of str, got {type(values).__name__}"
        )
    out: list[str] = []
    for item in values:
        if not isinstance(item, str):
            raise TypeError(
                f"PolicyContract.{name} elements must be str, got {type(item).__name__}"
            )
        out.append(item)
    return tuple(out)


def _int_tuple(name: str, values: Any, *, min_value: int = 0) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(
            f"PolicyContract.{name} must be a sequence of int, got {type(values).__name__}"
        )
    out: list[int] = []
    for item in values:
        val = _strict_int(name, item)
        if val < min_value:
            raise ValueError(f"PolicyContract.{name} entries must be >= {min_value}")
        out.append(val)
    return tuple(out)


def _validate_structure(contract: PolicyContract) -> None:
    if contract.window_size < 1 or (
        contract.temporal_horizon is not None and contract.temporal_horizon < 1
    ):
        raise ValueError(
            "PolicyContract requires window_size and temporal_horizon >= 1"
        )
    for keys_name, widths_name in (
        ("obs_keys", "obs_widths"),
        ("critic_keys", "critic_widths"),
        ("record_keys", "record_widths"),
        ("action_names", "action_widths"),
    ):
        if len(getattr(contract, keys_name)) != len(getattr(contract, widths_name)):
            raise ValueError(
                f"PolicyContract length mismatch between {keys_name} and {widths_name}"
            )
    if sum(contract.action_widths) != contract.action_dim:
        raise ValueError(
            f"PolicyContract action_widths sum {sum(contract.action_widths)} != action_dim {contract.action_dim}"
        )


_LIST_FIELDS: tuple[str, ...] = (
    "obs_keys",
    "critic_keys",
    "camera_names",
    "obs_widths",
    "critic_widths",
    "record_keys",
    "record_widths",
    "action_names",
    "action_widths",
    "action_transforms",
    "token_indices",
    "pose_indices",
)
_REQUIRED_FIELDS: tuple[str, ...] = (
    "obs_keys",
    "critic_keys",
    "action_dim",
    "state_dim",
    "camera_names",
    "window_size",
    "obs_normalization",
    "action_squash",
    "obs_widths",
    "critic_widths",
    "record_keys",
    "record_widths",
    "action_names",
    "action_widths",
    "action_transforms",
    "token_indices",
    "pose_indices",
    "temporal_horizon",
)


@dataclass(frozen=True)
class PolicyContract:
    """Observation, action, and architecture contract validated at save and restore."""

    obs_keys: tuple[str, ...] = ()
    critic_keys: tuple[str, ...] = ()
    action_dim: int = 0
    state_dim: int = 0
    camera_names: tuple[str, ...] = ()
    window_size: int = 1
    obs_normalization: str = "none"
    action_squash: str = "none"
    obs_widths: tuple[int, ...] = field(default=(), kw_only=True)
    critic_widths: tuple[int, ...] = field(default=(), kw_only=True)
    record_keys: tuple[str, ...] = field(default=(), kw_only=True)
    record_widths: tuple[int, ...] = field(default=(), kw_only=True)
    action_names: tuple[str, ...] = field(default=(), kw_only=True)
    action_widths: tuple[int, ...] = field(default=(), kw_only=True)
    action_transforms: tuple[str, ...] = field(default=(), kw_only=True)
    token_indices: tuple[int, ...] = field(default=(), kw_only=True)
    pose_indices: tuple[int, ...] = field(default=(), kw_only=True)
    temporal_horizon: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for name in (
            "obs_keys",
            "critic_keys",
            "camera_names",
            "record_keys",
            "action_names",
            "action_transforms",
        ):
            object.__setattr__(self, name, _str_tuple(name, getattr(self, name)))
        for name in (
            "obs_widths",
            "critic_widths",
            "record_widths",
            "action_widths",
            "token_indices",
            "pose_indices",
        ):
            object.__setattr__(
                self, name, _int_tuple(name, getattr(self, name), min_value=0)
            )
        _strict_int("window_size", self.window_size)
        if self.temporal_horizon is None:
            object.__setattr__(self, "temporal_horizon", self.window_size)
        for name in ("action_dim", "state_dim", "window_size", "temporal_horizon"):
            val = _strict_int(name, getattr(self, name))
            if name in ("action_dim", "state_dim") and val < 0:
                raise ValueError(f"PolicyContract.{name} must be >= 0, got {val}")
        for name in ("obs_normalization", "action_squash"):
            _strict_str(name, getattr(self, name))
        _validate_structure(self)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key in _LIST_FIELDS:
            out[key] = list(out[key])
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PolicyContract:
        if not isinstance(data, Mapping):
            raise TypeError(
                f"PolicyContract data must be a mapping, got {type(data).__name__}"
            )
        known = {f.name for f in fields(cls)}
        unknown = [k for k in data if k not in known]
        if unknown:
            raise ValueError(
                f"unknown PolicyContract keys: {sorted(unknown, key=repr)}"
            )
        missing = [k for k in _REQUIRED_FIELDS if k not in data]
        if missing:
            raise ValueError(f"PolicyContract missing required keys: {missing}")
        window_size = _strict_int("window_size", data["window_size"])
        horizon = _strict_int("temporal_horizon", data["temporal_horizon"])
        return cls(
            obs_keys=_str_tuple("obs_keys", data["obs_keys"]),
            critic_keys=_str_tuple("critic_keys", data["critic_keys"]),
            action_dim=_strict_int("action_dim", data["action_dim"]),
            state_dim=_strict_int("state_dim", data["state_dim"]),
            camera_names=_str_tuple("camera_names", data["camera_names"]),
            window_size=window_size,
            obs_normalization=_strict_str(
                "obs_normalization", data["obs_normalization"]
            ),
            action_squash=_strict_str("action_squash", data["action_squash"]),
            obs_widths=_int_tuple("obs_widths", data["obs_widths"], min_value=0),
            critic_widths=_int_tuple(
                "critic_widths", data["critic_widths"], min_value=0
            ),
            record_keys=_str_tuple("record_keys", data["record_keys"]),
            record_widths=_int_tuple(
                "record_widths", data["record_widths"], min_value=0
            ),
            action_names=_str_tuple("action_names", data["action_names"]),
            action_widths=_int_tuple(
                "action_widths", data["action_widths"], min_value=0
            ),
            action_transforms=_str_tuple(
                "action_transforms", data["action_transforms"]
            ),
            token_indices=_int_tuple(
                "token_indices", data["token_indices"], min_value=0
            ),
            pose_indices=_int_tuple("pose_indices", data["pose_indices"], min_value=0),
            temporal_horizon=horizon,
        )

    def validate_compatible(self, expected: PolicyContract) -> None:
        """Raise ValueError listing every field mismatch between `self` and `expected`."""
        mismatches = [
            f"{f.name}: checkpoint={getattr(self, f.name)!r} != run={getattr(expected, f.name)!r}"
            for f in fields(self)
            if getattr(self, f.name) != getattr(expected, f.name)
        ]
        if mismatches:
            raise ValueError("PolicyContract mismatch: " + "; ".join(mismatches))


def policy_contract_from_env_spec(
    spec: EnvSpec,
    *,
    window_size: int = 1,
    obs_normalization: str = "none",
    action_squash: str = "none",
    action_transforms: Sequence[str] = (),
    token_indices: Sequence[int] = (),
    pose_indices: Sequence[int] = (),
    temporal_horizon: int | None = None,
    include_record_in_critic: bool = False,
) -> PolicyContract:
    """Build a ``PolicyContract`` directly from a runner ``EnvSpec``."""
    obs_keys = tuple(name for name, _ in spec.observation)
    obs_widths = tuple(int(width) for _, width in spec.observation)
    critic_fields = list(spec.critic) + (
        list(spec.record) if include_record_in_critic else []
    )
    critic_keys = tuple(name for name, _ in critic_fields)
    critic_widths = tuple(int(width) for _, width in critic_fields)
    record_keys = tuple(name for name, _ in spec.record)
    record_widths = tuple(int(width) for _, width in spec.record)
    action_names = tuple(name for name, _ in spec.action)
    action_widths = tuple(int(width) for _, width in spec.action)
    camera_names = tuple(img.name for img in spec.images)
    return PolicyContract(
        obs_keys=obs_keys,
        critic_keys=critic_keys,
        action_dim=sum(action_widths),
        state_dim=sum(obs_widths),
        camera_names=camera_names,
        window_size=window_size,
        obs_normalization=obs_normalization,
        action_squash=action_squash,
        obs_widths=obs_widths,
        critic_widths=critic_widths,
        record_keys=record_keys,
        record_widths=record_widths,
        action_names=action_names,
        action_widths=action_widths,
        action_transforms=tuple(action_transforms),
        token_indices=tuple(token_indices),
        pose_indices=tuple(pose_indices),
        temporal_horizon=window_size if temporal_horizon is None else temporal_horizon,
    )


@runtime_checkable
class ProvidesPolicyContract(Protocol):
    """An algorithm that exports a ``PolicyContract`` for checkpoint validation."""

    def policy_contract(self) -> PolicyContract: ...
