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

import sys

from test.conftest import MochiTestBase, sdp, sdr


class PublicApiTest(MochiTestBase):
    def test_public_controller_params(self) -> None:
        params = sdr.ControllerBasicJscPdParams(kp=[1.0], kd=[0.5])
        self.assertEqual(params.kp[0], 1.0)
        self.assertEqual(params.kd[0], 0.5)

    def test_default_handle_is_invalid(self) -> None:
        self.assertFalse(sdr.RoboticsHandle().is_valid())

    def test_sensor_graph_node_views_cannot_be_copied_out_of_spans(self) -> None:
        # Each view borrows its name from the sensor graph, so a node read from a span keeps
        # the span alive, and there's no list or copy that wouldn't.
        span = sdr.SpanConstSensorGraphNodeView(sdr.DynamicArraySensorGraphNodeView(1))
        # Iterating registers a nested Iterator class, which isn't a method.
        self.assertFalse(
            {
                name
                for name in dir(span)
                if not name.startswith("_")
                and not isinstance(getattr(span, name), type)
            }
        )
        for name in ("__setitem__", "__copy__", "__deepcopy__"):
            self.assertFalse(hasattr(span, name))
        references = sys.getrefcount(span)
        node = span[0]
        self.assertEqual(references + 1, sys.getrefcount(span))
        node = next(iter(span))
        self.assertEqual(references + 1, sys.getrefcount(span))
        del node
        self.assertEqual(references, sys.getrefcount(span))

    def test_bot_prefab_component_surface(self) -> None:
        joint = sdr.BotJointPrefab()
        self.assertEqual(sdr.EFFORT_UNBOUNDED, -1.0)
        self.assertEqual(joint.effort_limit, sdr.EFFORT_UNBOUNDED)

        sensor = sdr.BotSensorPrefab(
            type=sdr.SensorCamera.type_name(),
            name="camera",
            parent_from_sensor=sdp.TransformRT([1.0, 2.0, 3.0]),
            params="camera.json",
        )
        actuator = sdr.BotActuatorPrefab(
            type="TEST_ACTUATOR",
            name="motor",
            params="actuator.json",
        )
        link = sdr.BotLinkPrefab(sensors=[sensor], actuators=[actuator])

        self.assertEqual(str(link.sensors[0].name), "camera")
        self.assertEqual(str(link.actuators[0].name), "motor")
        self.assertFalse(hasattr(sensor, "_legacy_type_name"))
        self.assertFalse(hasattr(sensor, "_legacy_params_file"))

    def test_create_sensor_uses_empty_default_params(self) -> None:
        context = sdr.create_context()
        scene = sdp.create_scene("Default sensor params")
        actor = scene.create_rigid_actor(
            shape=sdp.create_plane_shape(normal=[0, 1, 0], distance=0),
            is_static=True,
        )
        handle = sdr.SensorHandle()
        try:
            handle = context.create_sensor(sdr.SensorCamera.type_name(), actor)
            self.assertTrue(context.is_valid_sensor(handle))
        finally:
            if context.is_valid_sensor(handle):
                context.destroy_sensor(handle)
            sdp.destroy_scene(scene)
