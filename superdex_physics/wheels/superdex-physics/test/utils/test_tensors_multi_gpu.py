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

import os
import unittest

import superdex.physics as sdp

try:
    import torch
    from superdex.physics.utils.tensors import as_tensor
except ImportError:
    torch = None


class TestAsTensorMultiGpu(unittest.TestCase):
    def test_lists_on_two_devices(self) -> None:
        expected_precision = os.getenv("SUPERDEX_TENSOR_TEST_EXPECTED_PRECISION")
        if torch is None:
            if expected_precision is not None:
                self.fail("The two-GPU test lane requires PyTorch")
            self.skipTest("Requires torch")

        count = torch.cuda.device_count()
        if expected_precision is None and count < 2:
            self.skipTest("Requires two CUDA devices")
        self.assertGreaterEqual(count, 2, "The test lane must provide two CUDA GPUs")

        first, second = (torch.cuda.get_device_properties(i) for i in (0, 1))
        self.assertNotEqual(first.uuid, second.uuid)
        precision = "double" if sdp.uses_double_precision() else "single"
        if expected_precision is not None:
            self.assertEqual(precision, expected_precision)
            expected_dtype = (
                torch.float64 if expected_precision == "double" else torch.float32
            )
            self.assertEqual(as_tensor(0.0).dtype, expected_dtype)
        print(
            f"{precision}: {count} CUDA devices; cuda:0={first.name}, cuda:1={second.name}"
        )

        value = [torch.zeros((), device="cuda:0"), torch.zeros((), device="cuda:1")]
        with self.assertRaisesRegex(ValueError, "cuda:0"):
            as_tensor(value)
