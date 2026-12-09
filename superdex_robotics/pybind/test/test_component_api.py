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

"""Tests for the component API shared by controllers, sensors and actuators.

These cover the ComponentBase surface every component inherits (is_valid, get_actor,
get_owning_bot, get_name, get_type_name) plus the per-kind additions -- SensorBase's pose
accessors and ControllerBase's configure_from_scene_entry.
"""

from __future__ import annotations

from test.conftest import MochiTestBase, sdp, sdr


class ComponentIdentityTest(MochiTestBase):
    """The identity every component reports, on a component that needs no scene."""

    def test_actor_less_sensor_reports_its_identity(self) -> None:
        bots_ctx = sdr.create_context()
        handle = bots_ctx.create_sensor(
            sdr.SensorCamera.type_name(), None, "fixed_cam", ""
        )
        try:
            sensor = bots_ctx.get_sensor(handle)
            assert sensor is not None
            self.assertTrue(sensor.is_valid())
            self.assertEqual(sensor.get_name(), "fixed_cam")
            self.assertEqual(sensor.get_type_name(), sdr.SensorCamera.type_name())
            # Created with no link actor, so it is bound to nothing and owned by no bot.
            self.assertIsNone(sensor.get_actor())
            self.assertIsNone(sensor.get_owning_bot())
        finally:
            bots_ctx.destroy_sensor(handle)

    def test_sensor_created_without_a_name_reports_an_empty_one(self) -> None:
        bots_ctx = sdr.create_context()
        handle = bots_ctx.create_sensor(sdr.SensorCamera.type_name(), None, "", "")
        try:
            sensor = bots_ctx.get_sensor(handle)
            assert sensor is not None
            self.assertEqual(sensor.get_name(), "")
        finally:
            bots_ctx.destroy_sensor(handle)


class SensorPoseTest(MochiTestBase):
    def test_parent_pose_round_trips_and_resolves_to_world(self) -> None:
        bots_ctx = sdr.create_context()
        handle = bots_ctx.create_sensor(sdr.SensorCamera.type_name(), None, "cam", "")
        try:
            sensor = bots_ctx.get_sensor(handle)
            assert sensor is not None
            pose = sdp.TransformRT([1.0, 2.0, 3.0])
            sensor.set_parent_from_sensor(pose)
            self.assertEqual(sensor.get_parent_from_sensor(), pose)
            # With no actor the scene root is the parent, so world == parent_from_sensor.
            self.assertEqual(sensor.get_world_transform(), pose)
        finally:
            bots_ctx.destroy_sensor(handle)
