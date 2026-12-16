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


"""Tests for superdex.physics.utils.tensors."""

from __future__ import annotations

import unittest

import numpy as np
import superdex.physics as sdp

# torch is an optional dependency of SuperDex Physics.
try:
    import torch
    from superdex.physics.utils.tensors import as_tensor
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires torch")
class TestAsTensor(unittest.TestCase):
    def setUp(self) -> None:
        self.dtype = torch.float64 if sdp.uses_double_precision() else torch.float32

    def assert_tensor(
        self, expected: list[float] | float, actual: torch.Tensor
    ) -> None:
        torch.testing.assert_close(
            actual, torch.tensor(expected, dtype=self.dtype), rtol=0, atol=0
        )

    def test_values(self) -> None:
        q, t = [0.0, 0.6, 0.0, 0.8], [1.0, 2.0, 3.0]
        for expected, value in [
            ([1.0, 2.0], sdp.Real2(1, 2)),
            (t, sdp.Real3(t)),
            ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], sdp.Real6(1, 2, 3, 4, 5, 6)),
            (q, sdp.Quaternion(q)),
            (t + q, sdp.TransformRT(q, t)),
            (t, sdp.DynamicArrayReal(t)),
            (t, np.array(t, dtype=np.float32)),
            (t, [1, 2.0, np.float64(3)]),
            (2.0, 2),
        ]:
            with self.subTest(value=value):
                self.assert_tensor(expected, as_tensor(value))

    def test_graphs_are_kept(self) -> None:
        x = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
        self.assertIs(as_tensor(x), x)
        stacked = as_tensor([x[0], 3.0, x[1]])
        self.assertEqual(stacked.dtype, self.dtype)
        stacked.sum().backward()
        self.assertEqual(x.grad.tolist(), [1.0, 1.0])

    def test_lists_follow_the_device_of_tensor_elements(self) -> None:
        x = torch.zeros(2, device="meta")
        for value in [[x[0], 3.0], (sdp.Real3(1, 2, 3), x[:3].new_zeros(3))]:
            with self.subTest(value=value):
                self.assertEqual(as_tensor(value).device.type, "meta")

    def test_lists_of_numbers(self) -> None:
        self.assert_tensor([1.0, 2.0, 3.5], as_tensor([True, 2, np.float32(3.5)]))
        self.assert_tensor([], as_tensor(()))

    @unittest.skipIf(
        torch is None or torch.cuda.device_count() < 2, "Requires two CUDA devices"
    )
    def test_lists_on_two_devices(self) -> None:
        value = [torch.zeros((), device="cuda:0"), torch.zeros((), device="cuda:1")]
        with self.assertRaisesRegex(ValueError, "cuda:0"):
            as_tensor(value)

    def test_values_are_copies(self) -> None:
        array = np.array([1.0, 2.0])
        tensor = as_tensor(array)
        array[0] = 5.0
        self.assertEqual(tensor.tolist(), [1.0, 2.0])

    def test_new_tensors_are_on_the_cpu(self) -> None:
        torch.set_default_device("meta")
        self.addCleanup(torch.set_default_device, None)
        for value in [sdp.Real3(1, 2, 3), sdp.TransformRT(), [1.0, 2.0], [], 2.0]:
            with self.subTest(value=value):
                self.assertEqual(as_tensor(value).device.type, "cpu")

    def test_errors(self) -> None:
        objects = np.empty(2, dtype=object)
        objects[0], objects[1] = torch.tensor(1.0, requires_grad=True), 2.0
        for value in [
            objects,
            "abc",
            np.array([1j]),
            object(),
            [torch.tensor(1j), 2.0],
            [1j, 2.0],
        ]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                as_tensor(value)
