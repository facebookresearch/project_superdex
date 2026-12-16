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

"""Type-check-only guard: the stubs accept torch tensors where the bindings do."""

import mochi
import torch


def check_torch_args(
    scene: mochi.Scene, actor: mochi.Actor, transform: mochi.TransformRT
) -> None:
    mochi.Real3(torch.zeros(3))
    scene.set_gravity(torch.zeros(3))
    mochi.Quaternion(torch.zeros(4))
    mochi.TransformRT(torch.zeros(4), torch.zeros(3))
    transform.transform_point(torch.zeros(3))
    mochi.DynamicArrayReal3([torch.zeros(3)])
    actor.set_center_of_mass_transform((torch.zeros(4), torch.zeros(3)))
    mochi.TransformRT((torch.zeros(4), torch.zeros(3)))
    actor.set_articulated_target_pose(torch.zeros(3))
    actor.get_articulated_pose(out_pose=torch.zeros(3))
    actor.set_external_forces_on_dofs([0], torch.zeros(1))
    actor.get_points_distance_to_surface(torch.zeros(2, 3), torch.zeros(2))
    actor.get_articulated_joint_wrenches(torch.zeros(2, 3), torch.zeros(2, 3))
    actor.get_articulated_dof_limits(torch.zeros(2, 2))
