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

"""torch tensors as Real2, Real3, Real6, Quaternion and TransformRT arguments."""

import os
import tempfile
import unittest
from unittest.mock import patch

from test.conftest import (
    mochi,
    MochiTestBase,
    np,
    np_real,
    small_cube_tet_mesh_connectivity,
    small_cube_tet_mesh_coordinates,
)

try:
    import torch
except ImportError:
    torch = None

REAL3_VALUES = [1.5, -2.0, 3.25]
REAL3_INTS = [1, 0, 3]
QUAT_VALUES = [0.0, 0.6, 0.0, 0.8]
QUAT_INTS = [0, 1, 0, 0]
TETRAHEDRON_OBJ = (
    b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
)


def sources(values, ints):
    """Accepted 1-D tensors holding values (floats) or ints (integer and bool dtypes)."""
    interleaved = [x for value in values for x in (value, -9.0)]
    return {
        "float64": torch.tensor(values, dtype=torch.float64),
        "float32": torch.tensor(values, dtype=torch.float32),
        "int64": torch.tensor(ints),
        "uint8": torch.tensor(ints, dtype=torch.uint8),
        "bool": torch.tensor(ints).bool(),
        "non_contiguous": torch.tensor(interleaved)[::2],
        "offset": torch.tensor([-9.0, *values])[1:],
        "stride_0": torch.tensor([0.5]).expand(len(values)),
        "detached": torch.tensor(values, requires_grad=True).detach(),
    }


def rejected(values):
    """Tensors of the right length that torch refuses to convert to numpy."""
    complex_values = torch.tensor([complex(1.0, v) for v in values])
    return {
        "grad": torch.tensor(values, requires_grad=True),
        "grad_non_leaf": torch.tensor(values, requires_grad=True) * 2.0,
        "lazy_negated": complex_values.conj().imag,
        "lazy_conjugated": complex_values.conj(),
        "bfloat16": torch.tensor(values, dtype=torch.bfloat16),
        "meta": torch.zeros(len(values), device="meta"),
    }


def as_real(array) -> np.ndarray:
    values = array.tolist() if hasattr(array, "tolist") else list(array)
    return np.array(values, dtype=np_real)


def rotate(q, v) -> np.ndarray:
    # Same formula as Quaternion::operator*, valid for non-unit quaternions too.
    u, w = np.array(q[:3], dtype=np.float64), q[3]
    t = 2.0 * np.cross(u, v)
    return np.array(v) + w * t + np.cross(u, t)


@unittest.skipIf(torch is None, "Requires torch")
class TestTorchArgs(MochiTestBase):
    def setUp(self) -> None:
        super().setUp()
        self.scene = mochi.create_scene("TorchArgs")
        self.actor = self._create_rigid_box_actor(self.scene)

    def tearDown(self) -> None:
        mochi.destroy_scene(self.scene)
        super().tearDown()

    def assert_values(self, expected, actual) -> None:
        np.testing.assert_array_equal(as_real(expected), as_real(actual))

    def assert_close(self, expected, actual) -> None:
        np.testing.assert_allclose(
            as_real(expected), as_real(actual), rtol=1e-5, atol=1e-6
        )

    def test_real_arrays(self) -> None:
        cases = [
            (mochi.Real2, [1.5, -2.0], [1, 0]),
            (mochi.Real6, [1.5, -2.0, 3.25, 0.5, 4.0, -1.0], [1, 0, 3, 2, 5, 4]),
        ]
        for cls, values, ints in cases:
            for name, t in sources(values, ints).items():
                with self.subTest(cls=cls.__name__, source=name):
                    self.assert_values(t, cls(t))

    def test_real3_arguments(self) -> None:
        for name, t in sources(REAL3_VALUES, REAL3_INTS).items():
            with self.subTest(source=name):
                self.assert_values(t, mochi.Real3(t))
                self.scene.set_gravity(t)
                self.assert_values(t, self.scene.get_gravity())
                self.actor.set_velocity(t, t)
                self.assert_close(t, self.actor.get_angular_velocity())
                self.assertEqual(mochi.normalize(t.tolist()), mochi.normalize(t))
                transform = mochi.TransformRT()
                transform.translation = t
                self.assert_values(t, transform.translation)
                array = mochi.DynamicArrayReal3([t])
                array.append(t)
                self.assert_values(t, array[1])

    def test_quaternion_arguments(self) -> None:
        for name, tq in sources(QUAT_VALUES, QUAT_INTS).items():
            with self.subTest(source=name):
                self.assert_values(tq, mochi.Quaternion(tq))
                self.assertEqual(mochi.normalize(tq.tolist()), mochi.normalize(tq))
                transform = mochi.TransformRT()
                transform.rotation = tq
                self.assert_values(tq, transform.rotation)
                t = torch.tensor(REAL3_VALUES)
                transform = mochi.TransformRT(tq, t)
                self.assert_values(tq, transform.rotation)
                self.assert_values(t, transform.translation)

    def test_rejected_tensors(self) -> None:
        transform = mochi.TransformRT()
        gravity = self.scene.get_gravity()
        for (name, t), tq in zip(
            rejected(REAL3_VALUES).items(), rejected(QUAT_VALUES).values()
        ):
            with self.subTest(source=name):
                with self.assertRaises(TypeError):
                    mochi.Real3(t)
                with self.assertRaises(TypeError):
                    mochi.Quaternion(tq)
                with self.assertRaises(TypeError):
                    self.scene.set_gravity(t)
                with self.assertRaises(TypeError):
                    self.actor.set_velocity(t, t)
                with self.assertRaises(TypeError):
                    transform.translation = t
                with self.assertRaises(TypeError):
                    mochi.TransformRT(tq, t)
        for t in (torch.zeros(4), torch.zeros(1, 3), torch.zeros(3, 2)):
            with self.subTest(shape=t.shape), self.assertRaises(TypeError):
                self.scene.set_gravity(t)
        with self.assertRaises(TypeError):
            mochi.Int3(torch.tensor([1, 2, 3], dtype=torch.int32))
        self.assertEqual(gravity, self.scene.get_gravity())
        self.assertEqual(mochi.TransformRT(), transform)

    def test_inputs_keep_their_meaning(self) -> None:
        # Sequences and numpy arrays convert element-wise.
        for value in (
            REAL3_VALUES,
            tuple(REAL3_VALUES),
            np.array(REAL3_VALUES),
            np.array([x for v in REAL3_VALUES for x in (v, 0.0)])[::2],
            [torch.tensor(v) for v in REAL3_VALUES],
        ):
            with self.subTest(value=value):
                self.scene.set_gravity(value)
                self.assert_values(REAL3_VALUES, self.scene.get_gravity())

        # Numbers, such as one-element and zero-dimensional tensors, stay numbers.
        for one in (torch.tensor([2.0]), torch.tensor(2.0), np.float32(2.0)):
            with self.subTest(number=one):
                self.assertEqual(mochi.Real3(2, 0, 0), mochi.Real3(one))
                self.assertEqual(mochi.Quaternion(2, 0, 0, 0), mochi.Quaternion(one))
                self.assertEqual(mochi.Real3(2, 4, 6), mochi.Real3(1, 2, 3) * one)
                with self.assertRaises(TypeError):
                    self.scene.set_gravity(one)
        obj = mochi.MeshFileType.OBJ.value
        for file_type in (torch.tensor(obj), torch.tensor([obj])):
            shape = mochi.load_shape_from_bytes(TETRAHEDRON_OBJ, file_type)
            self.assertTrue(shape.is_valid())
            mochi.release_shape(shape)

        # Operators do not take tensors, in either order.
        for r, t in (
            (
                mochi.Real3(REAL3_VALUES),
                torch.tensor(REAL3_VALUES, dtype=torch.float64),
            ),
            (
                mochi.Quaternion(QUAT_VALUES),
                torch.tensor(QUAT_VALUES, dtype=torch.float64),
            ),
        ):
            with self.subTest(cls=type(r).__name__):
                with self.assertRaises(TypeError):
                    r + t
                with self.assertRaises(TypeError):
                    t + r
                with self.assertRaises(TypeError):
                    r * t
                self.assertFalse(r == t)
                self.assertTrue(r != t)
                self.assertFalse(t == r)
                self.assertTrue(r == t.tolist())
        r = mochi.Real3()
        with self.assertRaises(TypeError):
            r += torch.tensor(REAL3_VALUES)

    def test_elements_that_require_grad(self) -> None:
        """Elements and scalar arguments that require grad raise, as whole tensors do."""
        x = torch.tensor(REAL3_VALUES, requires_grad=True)
        xq = torch.tensor(QUAT_VALUES, requires_grad=True)
        array = mochi.DynamicArrayReal([1.0, 2.0])
        gravity = self.scene.get_gravity()
        for label, convert in [
            ("Real3(*x)", lambda: mochi.Real3(*x)),
            ("Real3(list(x))", lambda: mochi.Real3(list(x))),
            ("Real3 element", lambda: mochi.Real3(1.0, x[1], 2.0)),
            ("Real2(*x)", lambda: mochi.Real2(*x[:2])),
            ("Real6", lambda: mochi.Real6(*x, *x)),
            ("Quaternion(*xq)", lambda: mochi.Quaternion(*xq)),
            ("Quaternion(list(xq))", lambda: mochi.Quaternion(list(xq))),
            ("DynamicArrayReal(3, x[0])", lambda: mochi.DynamicArrayReal(3, x[0])),
            ("DynamicArrayReal __setitem__", lambda: array.__setitem__(0, x[0])),
            ("DynamicArrayReal.append", lambda: array.append(x[0])),
            ("DynamicArrayReal.resize", lambda: array.resize(5, x[0])),
        ]:
            with self.subTest(label), self.assertRaisesRegex(TypeError, "detached"):
                convert()
        self.assertEqual(array.tolist(), [1.0, 2.0])
        # Also under torch.no_grad(), as elements and scalars.
        with torch.no_grad(), self.assertRaisesRegex(TypeError, "detached"):
            mochi.Real3(x)
        # Implicit conversions report a mismatch of the arguments instead.
        for label, convert in [
            ("set_gravity(list(x))", lambda: self.scene.set_gravity(list(x))),
            ("DynamicArrayReal3", lambda: mochi.DynamicArrayReal3([list(x)])),
            ("DynamicArrayReal(x)", lambda: mochi.DynamicArrayReal(x)),
            ("DynamicArrayReal(list(x))", lambda: mochi.DynamicArrayReal(list(x))),
            (
                "Span parameter",
                lambda: self.actor.set_external_forces_on_dofs([0, 1, 2], x),
            ),
            (
                "Span parameter, nn.Parameter",
                lambda: self.actor.set_external_forces_on_dofs(
                    [0, 1, 2], torch.nn.Parameter(x.detach())
                ),
            ),
            (
                "Span parameter elements",
                lambda: self.actor.set_external_forces_on_dofs([0], [x[0]]),
            ),
            ("TransformRT pair", lambda: mochi.TransformRT((list(xq), [0, 0, 0]))),
            (
                "empty Span of Real3",
                lambda: mochi.DynamicArrayReal3(torch.zeros(0, 3, requires_grad=True)),
            ),
        ]:
            with self.subTest(label), self.assertRaises(TypeError):
                convert()
        self.assertEqual(gravity, self.scene.get_gravity())
        self.assertEqual(mochi.Real3(REAL3_VALUES), mochi.Real3(*x.detach()))

    def test_scalar_values(self) -> None:
        """DynamicArray scalars take tensors and numbers, and other values raise."""
        array = mochi.DynamicArrayReal(2, torch.tensor(1.5))
        array[1] = np.float32(2.5)
        array.append(torch.tensor(3.5, dtype=torch.float64))
        array.resize(4, 4.5)
        self.assertEqual(array.tolist(), [1.5, 2.5, 3.5, 4.5])
        with self.assertRaises(TypeError):
            array.append("1")

    def test_incompatible_elements(self) -> None:
        """Elements that do not convert raise TypeError, also from a tensor."""
        for value in (torch.zeros(3, 2), [[0.0, 1.0], 2.0, 3.0]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                mochi.Real3(value)

    def test_lazy_views(self) -> None:
        """Lazily negated views keep their values, through a copy."""
        forces = torch._neg_view(torch.from_numpy(np.array([1.0, 2.0, 3.0], np_real)))
        self.actor.set_external_forces_on_dofs([0, 1, 2], forces)
        out = mochi.DynamicArrayReal(6)
        self.actor.get_external_forces(out)
        self.assertEqual(out.tolist()[:3], [-1.0, -2.0, -3.0])

    def test_transform_pairs(self) -> None:
        """TransformRT arguments take a (rotation, translation) pair."""
        q, t = QUAT_VALUES, REAL3_VALUES
        expected = mochi.TransformRT(q, t)
        for label, pair in [
            ("tensors", (torch.tensor(q, dtype=torch.float64), torch.tensor(t))),
            ("lists", (q, t)),
            ("numpy", (np.array(q), np.array(t))),
            ("list of mochi values", [mochi.Quaternion(q), mochi.Real3(t)]),
        ]:
            with self.subTest(label):
                self.assertEqual(expected, mochi.TransformRT(pair))
                self.actor.set_center_of_mass_transform(pair)
                self.assert_close(
                    t, self.actor.get_center_of_mass_transform().translation
                )
                self.assertEqual(expected, mochi.DynamicArrayTransformRT([pair])[0])
        # Each element of an implicit pair converts once.
        conversions = []

        class Counted:
            def __init__(self, values: list[float]) -> None:
                self.values = values

            def __len__(self) -> int:
                return len(self.values)

            def __array__(self, dtype=None, copy=None) -> np.ndarray:
                conversions.append(len(self.values))
                return np.array(self.values, dtype=dtype)

        self.actor.set_center_of_mass_transform((Counted(q), Counted(t)))
        self.assertEqual(sorted(conversions), [3, 4])
        for label, value in [
            ("grad", (torch.tensor(q, requires_grad=True), torch.tensor(t))),
            ("three elements", (q, t, t)),
            ("flat", [*t, *q]),
            ("swapped", (t, q)),
        ]:
            with self.subTest(label), self.assertRaises(TypeError):
                self.actor.set_center_of_mass_transform(value)

    def test_transform_comparisons_with_pairs(self) -> None:
        """Comparing with a pair tries no conversion, which would warn on stderr."""
        with tempfile.TemporaryFile() as captured:
            saved = os.dup(2)
            os.dup2(captured.fileno(), 2)
            try:
                equal = mochi.TransformRT() == (1, 2)
                different = mochi.TransformRT() != ["a", "b"]
            finally:
                os.dup2(saved, 2)
                os.close(saved)
            captured.seek(0)
            self.assertEqual(captured.read(), b"")
        self.assertFalse(equal)
        self.assertTrue(different)

    def test_transform_point_and_direction(self) -> None:
        t = np.array([0.5, -1.0, 2.0])
        p = np.array([1.0, 2.0, -3.0])
        for q in (np.array(QUAT_VALUES), np.array([0.2, -0.4, 0.6, 1.5])):
            with self.subTest(rotation=q):
                transform = mochi.TransformRT(q, t)
                conj = np.array([-q[0], -q[1], -q[2], q[3]])
                tp = torch.tensor(p)
                self.assert_close(rotate(q, p) + t, transform.transform_point(tp))
                self.assert_close(rotate(q, p), transform.transform_direction(tp))
                self.assert_close(
                    rotate(conj, p), transform.transform_direction_inverse(tp)
                )
        unit = mochi.TransformRT(QUAT_VALUES, t)
        self.assert_close(p, unit.transform_point_inverse(unit.transform_point(p)))
        self.assert_close(
            p, unit.transform_direction_inverse(unit.transform_direction(p))
        )


@unittest.skipIf(torch is None, "Requires torch")
class TestTorchNdArraySpans(MochiTestBase):
    """With storage, matching CPU tensors are viewed. Only const spans can copy values."""

    def setUp(self) -> None:
        super().setUp()
        self.scene = mochi.create_scene("TorchNdArraySpans")
        self.real = torch.float64 if np_real is np.float64 else torch.float32
        self.other_real = torch.float32 if np_real is np.float64 else torch.float64

    def tearDown(self) -> None:
        mochi.destroy_scene(self.scene)
        super().tearDown()

    def test_const_spans_view_compatible_arrays(self) -> None:
        box = self._create_rigid_box_actor(self.scene)
        export = torch.Tensor.__dlpack__
        out = torch.empty(2, dtype=self.real)

        # Change the first argument during conversion of the second. A row-by-row copy
        # would still contain the original points, outside the box.
        def move_points(tensor, *args, **kwargs):
            if tensor is out:
                points[...] = 0
            return export(tensor, *args, **kwargs)

        with tempfile.TemporaryFile() as file:
            mapped = np.memmap(file, mode="w+", dtype=np_real, shape=(3, 3))
            for points in (
                np.ones((3, 3), dtype=np_real)[1:],
                torch.ones(3, 3, dtype=self.real)[1:],
                mapped[1:],
                np.ones((2, 3), dtype=np_real).view(np.recarray),
            ):
                points[...] = 1
                out.fill_(911)
                with (
                    self.subTest(source=type(points)),
                    patch.object(torch.Tensor, "__dlpack__", move_points),
                ):
                    box.get_points_distance_to_surface(points, out)
                    self.assertTrue(bool((out < 0).all()))

    def test_empty_spans(self) -> None:
        box = self._create_rigid_box_actor(self.scene)
        out = torch.empty(0, dtype=self.real)
        box.get_points_distance_to_surface(torch.empty(0, 3, dtype=self.real), out)
        box.get_points_distance_to_surface(np.empty((0, 3), dtype=np_real), out)
        self.assertEqual(0, out._version)

    def test_reject_tensors_without_storage(self) -> None:
        from torch._subclasses.fake_tensor import FakeTensorMode

        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        box = self._create_rigid_box_actor(self.scene)
        distances = np.full(3, 911, dtype=np_real)

        def check(limits, points, pose):
            with self.assertRaises(TypeError):
                actor.get_articulated_dof_limits(limits)
            with self.assertRaises(TypeError):
                box.get_points_distance_to_surface(points, distances)
            with self.assertRaises(TypeError):
                actor.get_articulated_pose(pose)
            with self.assertRaises(TypeError):
                actor.set_articulated_target_pose(pose)

        # A slice may have a non-null address even though the storage starts at zero.
        with FakeTensorMode():
            limits = torch.empty(4, 2, dtype=self.real)
            points = torch.empty(4, 3, dtype=self.real)
            pose = torch.empty(4, dtype=self.real)
        check(limits[:3], points[:3], pose[:3])
        check(limits[1:], points[1:], pose[1:])
        args = [torch.zeros(shape, dtype=self.real) for shape in ((3, 2), (3, 3), (3,))]
        torch.func.functionalize(check)(*args)
        check(*(x.to("meta") for x in args))
        check(*(torch.nn.Parameter(x, requires_grad=False) for x in args))
        # The view still has its original shape after the underlying storage shrinks.
        short = torch.empty(4, 2, dtype=self.real)
        tail = short[1:]
        short.untyped_storage().resize_(short.element_size() * 6)
        with self.assertRaises(TypeError):
            actor.get_articulated_dof_limits(tail)
        strided = torch.zeros(6, dtype=self.real)[::2]
        lazy = torch._neg_view(strided)
        strided.untyped_storage().resize_(strided.element_size() * 3)
        for pose in (strided, lazy):
            with self.assertRaises(TypeError):
                actor.set_articulated_target_pose(pose)
        np.testing.assert_array_equal(distances, 911)

    def test_tensor_row_storage(self) -> None:
        """A row inside an iterable must be readable before converting it via NumPy."""
        box = self._create_rigid_box_actor(self.scene)
        out = np.empty(1, dtype=np_real)
        box.get_points_distance_to_surface([torch.ones(3, dtype=self.real)], out)
        self.assertGreater(out[0], 0)
        out.fill(911)
        for remaining in (0, 5):
            points = torch.ones(2, 3, dtype=self.real)
            row = points[1]
            points.untyped_storage().resize_(remaining * points.element_size())
            with self.subTest(remaining=remaining):
                with self.assertRaises(TypeError):
                    mochi.Real3(row)
                with self.assertRaises(TypeError):
                    box.get_points_distance_to_surface([row], out)
                np.testing.assert_array_equal(out, 911)

    def test_tensor_row_dispatch(self) -> None:
        """A real row can become fake during validation or NumPy export."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        box = self._create_rigid_box_actor(self.scene)
        out = np.full(1, 911, dtype=np_real)
        for offset in (0, 1):
            row = torch.ones(2, 3, dtype=self.real)[offset]
            with (
                self.subTest(offset=offset),
                FakeTensorMode(allow_non_fake_inputs=True),
            ):
                with self.assertRaises(TypeError):
                    mochi.Real3(row)
                with self.assertRaises(TypeError):
                    box.get_points_distance_to_surface([row], out)
            np.testing.assert_array_equal(out, 911)

    def test_sequence_tensor_grad(self) -> None:
        """Check the row itself, even when indexing it drops requires_grad."""

        class Row(torch.Tensor):
            def __getitem__(self, index):
                return super().__getitem__(index)

        box = self._create_rigid_box_actor(self.scene)
        row = torch.ones(3, dtype=self.real).as_subclass(Row).requires_grad_()
        quat = torch.ones(4, dtype=self.real).as_subclass(Row).requires_grad_()
        out = torch.full((1,), 911.0, dtype=self.real)
        for enabled in (True, False):
            with self.subTest(grad=enabled), torch.set_grad_enabled(enabled):
                with self.assertRaises(TypeError):
                    mochi.Real3(row)
                with self.assertRaises(TypeError):
                    mochi.Quaternion(quat)
                with self.assertRaises(TypeError):
                    box.get_points_distance_to_surface([row], out)
                self.assertEqual([911.0], out.tolist())
                self.assertEqual(0, out._version)
        box.get_points_distance_to_surface([row.detach()], out)
        self.assertGreater(out.item(), 0)

    def test_tensor_scalar_storage(self) -> None:
        """Scalar views can point past a nonempty storage after a resize."""
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        values = torch.ones(6, dtype=self.real)
        scalars = list(values[3:])
        values.untyped_storage().resize_(values.element_size())
        with self.assertRaises(TypeError):
            actor.set_articulated_pose_from_joints(scalars)
        with self.assertRaises(TypeError):
            mochi.Real3(scalars)
        with self.assertRaises(TypeError):
            mochi.Real3(*scalars)
        with self.assertRaises(TypeError):
            mochi.DynamicArrayReal(scalars)

    def test_failed_tensor_flags_reject_span(self) -> None:
        class FailFlag(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is flag or getattr(func, "__self__", None) is flag:
                    raise NotImplementedError("Unsupported tensor flag")
                return func(*args, **(kwargs or {}))

        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        values = torch.full((3,), 911.0, dtype=self.real)
        for flag, tensor in (
            (torch.Tensor.is_neg, torch._neg_view(values)),
            (torch.Tensor.is_conj, values),
            (torch.Tensor.requires_grad, values.detach().requires_grad_()),
        ):
            with self.subTest(flag=flag), torch.no_grad(), FailFlag():
                with self.assertRaises(TypeError):
                    actor.get_articulated_pose(tensor)
                with self.assertRaises(TypeError):
                    actor.set_articulated_pose_from_joints(tensor)
            self.assertEqual(0, values._version)
            self.assertTrue(bool((values == 911).all()))

    def test_spans_reject_tensor_subclasses_with_a_buffer(self) -> None:
        """Reject Tensor subclasses before Python 3.12+ can export them as buffers."""

        class BufferTensor(torch.Tensor):
            buffer_requested = False

            def __buffer__(self, flags):
                self.buffer_requested = True
                return memoryview(self.detach().as_subclass(torch.Tensor).numpy())

        actor = self._create_rigid_box_actor(self.scene)
        for requires_grad in (False, True):
            forces = torch.full((6,), 911.0, dtype=self.real).as_subclass(BufferTensor)
            forces.requires_grad_(requires_grad)
            with self.subTest(direction="input", requires_grad=requires_grad):
                with self.assertRaises(TypeError):
                    actor.set_external_forces_on_dofs(list(range(6)), forces)
                self.assertFalse(forces.buffer_requested)
            with self.subTest(direction="output", requires_grad=requires_grad):
                with self.assertRaises(TypeError):
                    actor.get_external_forces(forces)
                self.assertFalse(forces.buffer_requested)
                self.assertEqual(0, forces._version)
                self.assertTrue(bool((forces == 911).all()))

    def test_reject_dlpack_exporters(self) -> None:
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        limits = torch.full((3, 2), 911.0, dtype=self.real)
        points = torch.ones((3, 3), dtype=self.real)
        distances = np.full(3, 911, dtype=np_real)

        class CopyingExporter:
            def __dlpack__(self, **kwargs):
                return torch.utils.dlpack.to_dlpack(limits.clone())

        for out in (CopyingExporter(), torch.utils.dlpack.to_dlpack(limits)):
            with self.subTest(out=type(out)), self.assertRaises(TypeError):
                actor.get_articulated_dof_limits(out)
        with self.assertRaises(TypeError):
            actor.get_points_distance_to_surface(
                torch.utils.dlpack.to_dlpack(torch._neg_view(points)), distances
            )
        with self.assertRaises(TypeError):
            actor.get_articulated_pose(torch.utils.dlpack.to_dlpack(points[0]))
        self.assertTrue(bool((limits == 911).all()))
        np.testing.assert_array_equal(distances, 911)

    def test_aliased_export_required(self) -> None:
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        limits = torch.full((3, 2), 911.0, dtype=self.real)
        export = torch.Tensor.__dlpack__

        def copy(tensor, *args, **kwargs):
            return export(tensor.clone(), *args, **kwargs)

        with (
            patch.object(torch.Tensor, "__dlpack__", copy),
            self.assertRaises(TypeError),
        ):
            actor.get_articulated_dof_limits(limits)
        self.assertEqual(0, limits._version)
        self.assertTrue(bool((limits == 911).all()))

    def test_reject_replaced_output_storage(self) -> None:
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        forces = torch.full((3, 3), 911.0, dtype=self.real)
        torques = torch.empty_like(forces)
        original = forces.detach()
        export = torch.Tensor.__dlpack__

        def replace_storage(tensor, *args, **kwargs):
            if tensor is torques:
                forces.set_(torch.zeros_like(forces))
            return export(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "__dlpack__", replace_storage),
            self.assertRaises(TypeError),
        ):
            actor.get_articulated_joint_wrenches(forces, torques)
        self.assertTrue(bool((original == 911).all()))

    def test_save_during_span_extraction(self) -> None:
        """A check on either output can save the other output for backward.

        C++ can extract the arguments in either order. Both checks must finish
        before the binding tells Torch that it will write to the two tensors.
        """
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        actor.register_query(type=mochi.QueryType.ARTICULATED_JOINT_WRENCHES)
        self.scene.step(0.01)
        forces = torch.full((3, 3), 911.0, dtype=self.real)
        torques = torch.full_like(forces, 911.0)
        weights = torch.ones_like(forces, requires_grad=True)
        saved = []

        class SaveOtherOutput(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                """Save the other output without changing either tensor."""
                if func is torch.Tensor.data_ptr:
                    other = torques if args[0] is forces else forces
                    saved.append((other * weights).sum())
                return func(*args, **(kwargs or {}))

        with SaveOtherOutput():
            actor.get_articulated_joint_wrenches(forces, torques)
        self.assertGreaterEqual(len(saved), 2)
        self.assertEqual(1, forces._version)
        self.assertEqual(1, torques._version)
        for loss in saved:
            with self.assertRaisesRegex(RuntimeError, "modified by an inplace"):
                loss.backward()

    def test_notify_after_const_span_check(self) -> None:
        """Even a read-only span can run Python while checking its address."""
        box = self._create_rigid_box_actor(self.scene)
        points = torch.ones(3, 3, dtype=self.real)
        distances = torch.full((3,), 911.0, dtype=self.real)
        versions = []

        class ObserveInputCheck(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.data_ptr and args[0] is points:
                    versions.append(distances._version)
                return func(*args, **(kwargs or {}))

        with ObserveInputCheck():
            box.get_points_distance_to_surface(points, distances)
        self.assertTrue(versions)
        self.assertEqual({0}, set(versions))
        self.assertEqual(0, points._version)
        self.assertEqual(1, distances._version)

    def test_failed_span_check_keeps_output_versions(self) -> None:
        """An invalid export must not change the version of the other output."""
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        export = torch.Tensor.__dlpack__

        def copy_one_output(tensor, *args, **kwargs):
            """Return a copy for one output so its storage check fails."""
            return export(
                tensor.clone() if tensor is outputs[index] else tensor, *args, **kwargs
            )

        for index in (0, 1):
            outputs = [torch.full((3, 3), 911.0, dtype=self.real) for _ in range(2)]
            with (
                self.subTest(copied_output=index),
                patch.object(torch.Tensor, "__dlpack__", copy_one_output),
            ):
                with self.assertRaises(TypeError):
                    actor.get_articulated_joint_wrenches(*outputs)
                for output in outputs:
                    self.assertEqual(0, output._version)
                    self.assertTrue(bool((output == 911).all()))

    def test_version_after_argument_conversion(self) -> None:
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        actor.register_query(type=mochi.QueryType.ARTICULATED_JOINT_WRENCHES)
        self.scene.step(0.01)
        forces = torch.full((3, 3), 911.0, dtype=self.real)
        torques = torch.empty_like(forces)
        weights = torch.ones_like(forces, requires_grad=True)
        with self.assertRaises(TypeError):
            actor.get_articulated_joint_wrenches(forces, [])
        self.assertEqual(0, forces._version)
        # Once the native call starts, an error can no longer rule out a partial write.
        with self.assertRaises(mochi.Error):
            actor.get_articulated_joint_wrenches(forces, torques[:2])
        self.assertGreater(forces._version, 0)

        # The second conversion can save the first output for backward before the write.
        export = torch.Tensor.__dlpack__
        saved = []

        def save_forces(tensor, *args, **kwargs):
            if tensor is torques:
                saved.append((forces * weights).sum())
            return export(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "__dlpack__", save_forces):
            actor.get_articulated_joint_wrenches(forces, torques)
        self.assertTrue(saved)
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace"):
            saved[-1].backward()

    def test_out_spans_write_into_tensor(self) -> None:
        num_links = 3
        actor = self._create_revolute_chain_articulated_actor(
            self.scene, num_joints=num_links, limit=0.5
        )
        actor.register_query(type=mochi.QueryType.ARTICULATED_JOINT_WRENCHES)
        self.scene.step(0.01)
        expected_forces = mochi.DynamicArrayReal3(num_links)
        expected_torques = mochi.DynamicArrayReal3(num_links)
        actor.get_articulated_joint_wrenches(expected_forces, expected_torques)

        forces = torch.full((num_links, 3), 911.0, dtype=self.real)
        torques = torch.full((num_links, 3), 911.0, dtype=self.real)
        actor.get_articulated_joint_wrenches(out_forces=forces, out_torques=torques)
        limits = torch.full((num_links, 2), 911.0, dtype=self.real)
        actor.get_articulated_dof_limits(out_dof_limits=limits)
        # An inference tensor has no version, and the write does not try to change it.
        with torch.inference_mode():
            inference_limits = torch.full((num_links, 2), 911.0, dtype=self.real)
        actor.get_articulated_dof_limits(out_dof_limits=inference_limits)

        self.assertTrue(bool((forces != 0).any()))
        np.testing.assert_array_equal(forces, [list(f) for f in expected_forces])
        np.testing.assert_array_equal(torques, [list(t) for t in expected_torques])
        np.testing.assert_allclose(limits, [[-0.5, 0.5]] * num_links)
        np.testing.assert_allclose(inference_limits, [[-0.5, 0.5]] * num_links)

    def test_out_spans_bump_tensor_version(self) -> None:
        """Autograd sees the write: a backward pass that saved the old values raises."""
        articulated = self._create_revolute_chain_articulated_actor(
            self.scene, num_joints=3
        )
        rigid = self._create_rigid_box_actor(self.scene)
        limits = torch.zeros((articulated.get_num_dofs(), 2), dtype=self.real)
        forces = torch.zeros(6, dtype=self.real)
        for label, out, write in [
            (
                "Span<Real2>",
                limits,
                lambda: articulated.get_articulated_dof_limits(out_dof_limits=limits),
            ),
            ("Span<real>", forces, lambda: rigid.get_external_forces(forces)),
        ]:
            with self.subTest(label):
                weights = torch.ones_like(out, requires_grad=True)
                loss = (weights * out).sum()
                write()
                with self.assertRaisesRegex(RuntimeError, "modified by an inplace"):
                    loss.backward()

    def test_out_spans_reject_tensor_without_view(self) -> None:
        """A tensor that the Span cannot view raises TypeError. The tensor does not change."""
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        num_dofs = actor.get_num_dofs()
        lazy_base = torch.full((num_dofs, 2), 911.0, dtype=self.real)
        non_contiguous_base = torch.full((num_dofs, 4), 911.0, dtype=self.real)
        grad = torch.full((num_dofs, 2), 911.0, dtype=self.real, requires_grad=True)
        other_dtype = torch.full((num_dofs, 2), 911.0, dtype=self.other_real)
        wrong_trailing_dim = torch.full((num_dofs, 3), 911.0, dtype=self.real)
        flat = torch.full((num_dofs * 2,), 911.0, dtype=self.real)
        # (tensor, the tensor that holds its memory)
        bad_tensors = {
            "grad": (grad, grad.detach()),
            "lazy_negated": (torch._neg_view(lazy_base), lazy_base),
            "other dtype": (other_dtype, other_dtype),
            "non_contiguous": (non_contiguous_base[:, ::2], non_contiguous_base),
            "wrong trailing dim": (wrong_trailing_dim, wrong_trailing_dim),
            "flat": (flat, flat),
        }

        for name, (t, base) in bad_tensors.items():
            with self.subTest(name):
                with self.assertRaises(TypeError):
                    actor.get_articulated_dof_limits(out_dof_limits=t)
                np.testing.assert_array_equal(base, 911.0)
        with torch.no_grad(), self.assertRaises(TypeError):
            actor.get_articulated_dof_limits(out_dof_limits=grad)

    def test_const_spans_copy_float_tensors_in_bulk(self) -> None:
        """A strided or wrong-precision input should not iterate in Python."""
        box = self._create_rigid_box_actor(self.scene)
        actor = self._create_revolute_chain_articulated_actor(self.scene, num_joints=3)
        points = torch.tensor([[0, 0, 0], [1, 2, 3]], dtype=self.real)
        expected = np.empty(2, dtype=np_real)
        box.get_points_distance_to_surface(points, expected)
        distances = np.empty_like(expected)
        velocities = np.empty(3, dtype=np_real)
        for values in (
            points.to(self.other_real),
            points.repeat_interleave(2, dim=1)[:, ::2],
            points.to(self.other_real).repeat_interleave(2, dim=1)[:, ::2],
        ):
            version = values._version
            distances.fill(911)
            with (
                self.subTest(dtype=values.dtype, stride=values.stride()),
                patch.object(torch.Tensor, "__iter__", side_effect=AssertionError),
            ):
                box.get_points_distance_to_surface(values, distances)
                actor.set_articulated_joint_velocities(values[1])
                actor.get_articulated_joint_velocities(velocities)
                np.testing.assert_array_equal(distances, expected)
                np.testing.assert_array_equal(velocities, [1, 2, 3])
                self.assertEqual(version, values._version)

    def test_tensor_copy_rejects_invalid_storage_and_conversion(self) -> None:
        box = self._create_rigid_box_actor(self.scene)
        out = torch.full((1,), 911.0, dtype=self.real)
        points = torch.ones(2, 3, dtype=self.other_real)
        tail = points[1:]
        points.untyped_storage().resize_(points.element_size() * 5)
        for invalid in (tail, torch.ones(1, 3, dtype=torch.bfloat16)):
            with self.assertRaises(TypeError):
                box.get_points_distance_to_surface(invalid, out)
        src = torch.ones(1, 3, dtype=self.other_real)
        for bad_copy in (
            torch.ones(2, 3, dtype=self.real),
            torch.ones(1, 3, dtype=self.real, requires_grad=True),
            torch.ones(1, 3, device="meta", dtype=self.real),
            torch._neg_view(torch.ones(1, 3, dtype=self.real)),
            src,
        ):
            with (
                patch.object(torch.Tensor, "to", return_value=bad_copy),
                self.assertRaises(TypeError),
            ):
                box.get_points_distance_to_surface(src, out)
        # A shorter export can share the copy's starting address and still be wrong.
        src = torch.ones(2, 3, dtype=self.other_real)
        export = torch.Tensor.__dlpack__

        def truncate_copy(tensor, *args, **kwargs):
            if tensor is not src and tensor.ndim == 2:
                tensor = tensor[:1]
            return export(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "__dlpack__", truncate_copy),
            self.assertRaises(TypeError),
        ):
            box.get_points_distance_to_surface(src, out)
        self.assertEqual([911.0], out.tolist())
        self.assertEqual(0, out._version)

    def test_const_span_reads_tensor(self) -> None:
        """A const Span reads the values of the tensor, with a view or with a copy."""
        params = mochi.RigidActorParams()
        params.shape = mochi.create_tet_mesh_shape(
            small_cube_tet_mesh_coordinates, small_cube_tet_mesh_connectivity
        )
        params.collider_type = mochi.ColliderType.BOX
        params.is_static = True
        # Off the origin, so that negated points have other distances.
        params.world_from_local = mochi.TransformRT(translation=[0.5, 0.0, 0.0])
        actor = self.scene.create_rigid_actor(params)
        # Both precisions represent these coordinates exactly.
        points = np.array(
            [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [-0.25, 0.125, 0.125]], dtype=np_real
        )

        def distances(points_world) -> np.ndarray:
            out = np.zeros(len(points), dtype=np_real)
            actor.get_points_distance_to_surface(
                points_world=points_world, out_distances=out
            )
            return out

        expected = distances(points)
        expected_negated = distances(-points)
        self.assertFalse(np.array_equal(expected, expected_negated))
        cases = {
            "contiguous": (torch.tensor(points), expected),
            "offset": (
                torch.tensor(np.vstack((points, points)))[len(points) :],
                expected,
            ),
            "other dtype": (torch.tensor(points, dtype=self.other_real), expected),
            "non_contiguous": (
                torch.tensor(np.repeat(points, 2, axis=1))[:, ::2],
                expected,
            ),
            "lazy_negated": (torch._neg_view(torch.tensor(points)), expected_negated),
            "lazy_negated other dtype": (
                torch._neg_view(torch.tensor(points, dtype=self.other_real)),
                expected_negated,
            ),
        }

        for name, (t, expected_distances) in cases.items():
            with self.subTest(name):
                np.testing.assert_array_equal(distances(t), expected_distances)
        # A const Span does not write, so it does not change the version of the tensor.
        saved = torch.tensor(points)
        loss = (torch.ones_like(saved, requires_grad=True) * saved).sum()
        distances(saved)
        self.assertEqual(saved._version, 0)
        loss.backward()
        grad = torch.tensor(points, requires_grad=True)
        with self.assertRaises(TypeError):
            distances(grad)
        with torch.no_grad(), self.assertRaises(TypeError):
            distances(grad)
