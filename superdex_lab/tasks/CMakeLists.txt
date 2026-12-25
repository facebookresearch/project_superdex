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

# The task families' kinds. A binary registers them through RegisterStandardKinds.

# mjlab_hand's dexterous-hand tasks: Baoding balls, in-hand rotation, grasp, throw and the DexPBT
# tabletop tracker.
superdex_lab_add_library(superdex_lab_dexhand
    dexhand/src/dexhand.cpp
    dexhand/src/dexhand_components.cpp
    dexhand/src/dexhand_dexpbt.cpp
    dexhand/src/dexhand_grasp.cpp
    dexhand/src/dexhand_joint_terms.cpp
    dexhand/src/dexhand_rotation.cpp
    dexhand/src/dexhand_throw.cpp
)
target_include_directories(superdex_lab_dexhand PUBLIC dexhand/include PRIVATE dexhand/src)
target_link_libraries(superdex_lab_dexhand PUBLIC superdex_lab_runtime)

# mjlab's lift command and terms (YAM lift cube, FR3 lift).
superdex_lab_add_library(superdex_lab_lift
    lift/src/lift.cpp
    lift/src/lift_components.cpp
    lift/src/lift_terms.cpp
)
target_include_directories(superdex_lab_lift PUBLIC lift/include PRIVATE lift/src)
target_link_libraries(superdex_lab_lift PUBLIC superdex_lab_runtime)

# unitree_rl_mjlab's G1 velocity tracking on flat ground: the twist command, foot contact, the push
# and the velocity, foot, posture and body terms.
superdex_lab_add_library(superdex_lab_locomotion
    locomotion/src/locomotion.cpp
    locomotion/src/locomotion_components.cpp
    locomotion/src/locomotion_terms.cpp
)
target_include_directories(superdex_lab_locomotion PUBLIC locomotion/include PRIVATE locomotion/src)
target_link_libraries(superdex_lab_locomotion PUBLIC superdex_lab_runtime)

# PolicyIK's pose-reaching task and its goal pools.
superdex_lab_add_library(superdex_lab_pose
    pose/src/pose.cpp
    pose/src/pose_components.cpp
    pose/src/pose_pool.cpp
    pose/src/pose_pool_builder.cpp
    pose/src/pose_terms.cpp
)
target_include_directories(superdex_lab_pose PUBLIC pose/include PRIVATE pose/src)
target_link_libraries(superdex_lab_pose PUBLIC superdex_lab_runtime)

# The scripted Reach expert and the pose-reaching DLS expert.
superdex_lab_add_library(superdex_lab_reach
    reach/src/reach.cpp
    reach/src/reach_expert.cpp
    reach/src/reach_tcp_expert.cpp
)
target_include_directories(superdex_lab_reach PUBLIC reach/include PRIVATE reach/src)
target_link_libraries(superdex_lab_reach PUBLIC superdex_lab_runtime superdex_lab_pose)

# wuji-mjlab's in-hand reorientation goal, push and tilt components and terms.
superdex_lab_add_library(superdex_lab_reorient
    reorient/src/reorient.cpp
    reorient/src/reorient_components.cpp
    reorient/src/reorient_math.cpp
    reorient/src/reorient_terms.cpp
)
target_include_directories(superdex_lab_reorient PUBLIC reorient/include PRIVATE reorient/src)
target_link_libraries(superdex_lab_reorient PUBLIC superdex_lab_runtime)

# Plans how to solve a puzzle cube in a hand; links nothing.
superdex_lab_add_library(superdex_lab_cube_planner
    cube_planner/src/cube_math.cpp
    cube_planner/src/cube_plan.cpp
    cube_planner/src/cube_planner.cpp
    cube_planner/src/hand_moves.cpp
)
target_include_directories(superdex_lab_cube_planner PUBLIC cube_planner/include)
set_source_files_properties(
    cube_planner/src/cube_math.cpp cube_planner/src/cube_plan.cpp PROPERTIES
    COMPILE_OPTIONS "$<$<AND:$<CONFIG:Debug>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O2>")

# The 2x2 puzzle cube's skill goal, solve loop and chain kinds.
superdex_lab_add_library(superdex_lab_cube2x2
    reorient/src/cube_chain_kinds.cpp
    reorient/src/cube_skill_goal.cpp
    reorient/src/cube_solve_plan.cpp
    reorient/src/cube_state.cpp
)
target_include_directories(superdex_lab_cube2x2 PUBLIC reorient/include PRIVATE reorient/src)
target_link_libraries(superdex_lab_cube2x2 PUBLIC
    superdex_lab_runtime superdex_lab_cube_planner superdex_lab_reorient
)

# superdex_pose_pools' command line, for the executable and superdex_lab_py (the superdex-lab
# wheel's superdex_pose_pools command).
superdex_lab_add_library(superdex_lab_pose_pools_cli pose/src/pose_pools_cli.cpp)
target_include_directories(superdex_lab_pose_pools_cli PUBLIC pose/include PRIVATE pose/src)
target_link_libraries(superdex_lab_pose_pools_cli PRIVATE
    superdex_lab_lift superdex_lab_pose superdex_lab_reach superdex_lab_reorient superdex_control
)

# Builds a robot's start and goal pools for pose-reaching tasks from a lab file's scene and arm.
add_executable(superdex_pose_pools pose/apps/superdex_pose_pools.cpp)
superdex_lab_set_options(superdex_pose_pools)
mochi_set_long_path_aware(superdex_pose_pools)
target_link_libraries(superdex_pose_pools PRIVATE superdex_lab_pose_pools_cli)
if (TARGET superdex_lab_allocator)
    target_link_libraries(superdex_pose_pools PRIVATE superdex_lab_allocator)
endif ()
