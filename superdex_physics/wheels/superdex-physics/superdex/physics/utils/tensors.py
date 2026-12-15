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

"""
Conversion of SuperDex Physics values to torch tensors.

Torch code does its math on tensors and converts at the boundary with `as_tensor`. The
same line works with Mochi values and with values that carry a gradient, such as the
values of a differentiable simulation, so the code runs unchanged on both. This module
imports torch, which SuperDex Physics does not otherwise need.
"""

import numpy as np
import superdex.physics as sdp
import torch

_VECTORS = (sdp.Real2, sdp.Real3, sdp.Real6, sdp.Quaternion)
_REAL_NUMBERS = (int, float, np.integer, np.floating, np.bool_)


def as_tensor(value: object) -> torch.Tensor:
    """
    Convert a value to a tensor. A tensor is returned unchanged, keeping its graph, as
    `torch.as_tensor` does. Other values give new tensors of the dtype of the build:
    - `Real2`, `Real3`, `Real6` and `Quaternion` (xyzw) their components,
    - `TransformRT` its flat layout `[translation, quaternion_xyzw]`,
    - numbers, numpy arrays and real arrays such as `DynamicArrayReal` their values,
    - lists and tuples their converted elements, stacked, which keeps the graph of tensor
      elements.

    Tensors made from Mochi and numpy values are on the CPU, whatever torch's default
    device. A list or tuple with a tensor element on another device is stacked on that
    device, so `as_tensor([x[0], 3.0])` works for a CUDA tensor `x`. Raises `TypeError`
    for other values, and for arrays and tensor elements that are not real, and
    `ValueError` for tensor elements on different non-CPU devices.
    """
    if isinstance(value, torch.Tensor):
        return value
    double = sdp.uses_double_precision()
    dtype = torch.float64 if double else torch.float32
    if isinstance(value, _VECTORS):
        return torch.tensor(value.tolist(), dtype=dtype, device="cpu")
    if isinstance(value, sdp.TransformRT):
        flat = value.translation.tolist() + value.rotation.tolist()
        return torch.tensor(flat, dtype=dtype, device="cpu")
    if isinstance(value, (list, tuple)):
        if all(isinstance(element, _REAL_NUMBERS) for element in value):
            return torch.tensor(value, dtype=dtype, device="cpu")
        elements = [_real(as_tensor(element)).to(dtype) for element in value]
        devices = {e.device for e in elements if e.device.type != "cpu"}
        if len(devices) > 1:
            raise ValueError(
                f"as_tensor cannot stack tensors on {sorted(map(str, devices))}"
            )
        device = devices.pop() if devices else elements[0].device
        return torch.stack([e.to(device) for e in elements])
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise TypeError(
            f"as_tensor cannot convert {type(value).__name__} to a real tensor"
        )
    return torch.from_numpy(np.array(array, dtype=np.float64 if double else np.float32))


def _real(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_complex():
        raise TypeError(f"as_tensor cannot stack a {tensor.dtype} tensor as real")
    return tensor
