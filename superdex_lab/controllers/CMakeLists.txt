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

# The controllers the lab adds to robotics (LAB_JOINT_PD, LAB_JOINT_ACTUATORS, LAB_SHARED_IK_ARM)
# and the joint actuators LAB_JOINT_ACTUATORS drives.
superdex_lab_add_library(superdex_lab_controllers
    src/inverse_dynamics_joint_actuator.cpp
    src/joint_actuator.cpp
    src/lab_joint_actuators.cpp
    src/lab_joint_pd.cpp
    src/lab_shared_ik_arm.cpp
)
target_include_directories(superdex_lab_controllers PUBLIC include)
target_link_libraries(superdex_lab_controllers
    PUBLIC mochi_core mochi_physics superdex_robotics
    PRIVATE superdex_control
)
