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

from __future__ import annotations

import unittest
from typing import Any, cast

from superdex.learning.common.policy_contract import (
    policy_contract_from_env_spec,
    PolicyContract,
    ProvidesPolicyContract,
)
from superdex.learning.common.run import EnvSpec, ImageSpec


class PolicyContractTest(unittest.TestCase):
    def test_from_env_spec_round_trip_and_strict_field_checks(self) -> None:
        spec = EnvSpec(
            observation=[("qpos", 2), ("qvel", 3)],
            action=[("arm", 2), ("hand", 3)],
            record=[("obj_pos", 3)],
            critic=[("qpos", 2), ("qvel", 3), ("priv", 4)],
            images=[ImageSpec("wrist", "wrist", 64, 64, 3)],
        )
        contract = policy_contract_from_env_spec(
            spec,
            window_size=4,
            obs_normalization="running",
            action_squash="tanh",
            action_transforms=("affine:1:0",),
            token_indices=(0, 1),
            pose_indices=(2, 3),
            temporal_horizon=4,
        )
        self.assertEqual(contract.obs_keys, ("qpos", "qvel"))
        self.assertEqual(contract.obs_widths, (2, 3))
        self.assertEqual(contract.critic_keys, ("qpos", "qvel", "priv"))
        self.assertEqual(contract.critic_widths, (2, 3, 4))
        self.assertEqual(contract.record_keys, ("obj_pos",))
        self.assertEqual(contract.record_widths, (3,))
        self.assertEqual(contract.action_names, ("arm", "hand"))
        self.assertEqual(contract.action_widths, (2, 3))
        self.assertEqual(contract.action_dim, 5)
        self.assertEqual(contract.state_dim, 5)
        self.assertEqual(contract.camera_names, ("wrist",))

        decoded = PolicyContract.from_dict(contract.to_dict())
        self.assertEqual(decoded, contract)
        decoded.validate_compatible(contract)

        for field_name, bad_val in (
            ("obs_keys", ("qvel", "qpos")),
            ("obs_widths", (3, 2)),
            ("critic_widths", (2, 3, 5)),
            ("record_keys", ("other",)),
            ("action_names", ("hand", "arm")),
            ("action_widths", (3, 2)),
            ("action_transforms", ("affine:2:0",)),
            ("token_indices", (0, 2)),
            ("pose_indices", (2, 4)),
            ("temporal_horizon", 2),
        ):
            altered = PolicyContract.from_dict(
                {**contract.to_dict(), field_name: bad_val}
            )
            with self.assertRaisesRegex(ValueError, field_name):
                altered.validate_compatible(contract)

        with_record = policy_contract_from_env_spec(spec, include_record_in_critic=True)
        self.assertEqual(with_record.critic_keys, ("qpos", "qvel", "priv", "obj_pos"))
        self.assertEqual(with_record.critic_widths, (2, 3, 4, 3))

        class _Provider:
            def policy_contract(self) -> PolicyContract:
                return contract

        self.assertIsInstance(_Provider(), ProvidesPolicyContract)

    def test_required_fields_type_checks_and_structural_validation(self) -> None:
        valid = policy_contract_from_env_spec(
            EnvSpec(
                observation=[("qpos", 4), ("qvel", 4)],
                action=[("a0", 1), ("a1", 1)],
                record=[],
                critic=[("qpos", 4), ("priv", 3)],
            ),
            window_size=3,
            obs_normalization="rms",
            action_squash="tanh",
        ).to_dict()
        for req in ("obs_widths", "action_widths", "temporal_horizon"):
            incomplete = dict(valid)
            del incomplete[req]
            with self.assertRaisesRegex(ValueError, f"missing required keys.*{req}"):
                PolicyContract.from_dict(incomplete)

        with self.assertRaisesRegex(ValueError, "length mismatch"):
            PolicyContract.from_dict({**valid, "obs_widths": [4]})
        with self.assertRaisesRegex(ValueError, "action_widths sum"):
            PolicyContract.from_dict({**valid, "action_widths": [1, 2]})
        with self.assertRaises(TypeError):
            PolicyContract((), (), 0, 0, (), 1, "none", "none", (1,))  # type: ignore[misc]
        with self.assertRaises(TypeError):
            PolicyContract.from_dict(cast(Any, None))
        with self.assertRaisesRegex(ValueError, "unknown PolicyContract keys"):
            PolicyContract.from_dict({**valid, "extra": 1})
        with self.assertRaisesRegex(ValueError, "unknown PolicyContract keys"):
            PolicyContract.from_dict({**valid, "schema_version": 1})
        for name, value in (
            ("window_size", True),
            ("obs_normalization", 1),
            ("obs_keys", "qpos"),
            ("obs_widths", "4"),
        ):
            with self.assertRaises(TypeError):
                PolicyContract.from_dict({**valid, name: value})
        with self.assertRaisesRegex(ValueError, "action_widths sum"):
            PolicyContract(action_dim=22)
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            PolicyContract(obs_keys=("qpos",))
        with self.assertRaisesRegex(ValueError, "record_widths"):
            PolicyContract(record_keys=("r",), record_widths=(-1,))
        with self.assertRaisesRegex(ValueError, "action_widths"):
            PolicyContract(action_names=("a", "b"), action_widths=(-1, 2), action_dim=1)
        with self.assertRaisesRegex(ValueError, "action_dim"):
            PolicyContract(action_dim=-1)
        with self.assertRaises(TypeError):
            PolicyContract(obs_keys=("ok",), obs_widths=(True,))
        self.assertEqual(PolicyContract(window_size=4).temporal_horizon, 4)
