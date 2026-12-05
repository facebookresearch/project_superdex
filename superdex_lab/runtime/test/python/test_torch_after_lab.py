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

"""torch must work when superdex_lab_py is imported first: the binding once loaded a library whose
exported libstdc++ call_once internals made torch's first std::call_once jump to null."""

import unittest

import superdex_lab_py  # noqa: F401  imported before torch on purpose
import torch


class TorchAfterMdpTest(unittest.TestCase):
    def test_torch_computes_gradients_after_the_binding_loads(self) -> None:
        x = torch.tensor([1.0, 2.0], requires_grad=True, device=torch.device("cpu"))

        (x * x).sum().backward()

        self.assertEqual(x.grad.tolist(), [2.0, 4.0])
