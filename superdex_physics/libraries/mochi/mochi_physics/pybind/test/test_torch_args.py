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

from test.conftest import mochi, MochiTestBase, np, np_real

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
