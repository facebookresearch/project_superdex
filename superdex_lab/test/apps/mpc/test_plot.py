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

"""Tests of the viewer plots of the MPC optimizer history."""

import unittest

import numpy as np
from apps.mpc import plot
from apps.mpc.controller import OptimizationHistory, Optimizer
from superdex.physics.viewer import PlotState

########################################################################################


class _FakeViewer:
    """Plot bookkeeping of the interactive window (`plot.PlotViewer`), without
    rendering."""

    def __init__(self) -> None:
        self.plots: list[PlotState] = []

    def add_plot(self, plot_state: PlotState) -> None:
        self.plots.append(plot_state)

    def remove_plot(self, name: str, legend: str | None = None) -> None:
        self.plots = [
            p
            for p in self.plots
            if not (p.name == name and (legend is None or p.legend == legend))
        ]

    def get_plot(self, name: str, legend: str | None = None) -> list[PlotState]:
        return [
            p
            for p in self.plots
            if p.name == name and (legend is None or p.legend == legend)
        ]


def _history(
    reward_max: tuple[float, ...] = (1.0, 2.0, 4.0),
    reward_min: tuple[float, ...] = (0.0, 1.0, 1.0),
    seconds: tuple[float, ...] = (0.5, 0.25, 0.25),
    last_run: tuple[tuple[float, float, float], ...] = (),
    first_iteration: int = 0,
    window_size: int = Optimizer.HISTORY_WINDOW,
    elapsed: float = 0.0,
) -> OptimizationHistory:
    stats = np.array(last_run, dtype=float).reshape(-1, 3)
    return OptimizationHistory(
        iterations=np.arange(first_iteration, first_iteration + len(reward_max)),
        seconds=np.array(seconds),
        total_seconds=elapsed + np.cumsum(seconds),
        reward_max=np.array(reward_max),
        reward_min=np.array(reward_min),
        last_run_max=stats[:, 0],
        last_run_mean=stats[:, 1],
        last_run_min=stats[:, 2],
        window_size=window_size,
    )


_EMPTY = _history(reward_max=(), reward_min=(), seconds=())
_TWO_ITERATIONS = ((2.0, 1.0, 0.0), (5.0, 3.0, 1.0))


class PlotTest(unittest.TestCase):
    def test_reward_distribution_shades_the_min_max_range(self) -> None:
        viewer = _FakeViewer()
        plot.plot_reward_distribution(viewer, _history())
        (state,) = viewer.get_plot(plot.REWARD_DISTRIBUTION)
        np.testing.assert_array_equal(state.y, [1.0, 2.0, 4.0])
        np.testing.assert_array_equal(state.lower, [0.0, 1.0, 1.0])
        np.testing.assert_array_equal(state.upper, state.y)
        self.assertEqual((0.0, Optimizer.HISTORY_WINDOW / 2), state.x_axis_info.limit)
        low, high = state.y_axis_info.limit
        self.assertLess(low, 0.0)
        self.assertGreater(high, 4.0)

    def test_simulation_cost_and_total_have_their_own_axes(self) -> None:
        viewer = _FakeViewer()
        plot.plot_simulation_cost(viewer, _history())
        (cost,) = viewer.get_plot(plot.SIMULATION_COST)
        (total,) = viewer.get_plot(plot.TOTAL_SIMULATION_COST)
        np.testing.assert_array_equal(cost.y, [0.5, 0.25, 0.25])
        np.testing.assert_array_equal(total.y, [0.5, 0.75, 1.0])
        self.assertLess(cost.y_axis_info.limit[1], 1.0)
        self.assertGreater(total.y_axis_info.limit[1], 1.0)

    def test_time_axes_fit_a_single_sample_at_its_scale(self) -> None:
        for seconds in (0.1, 0.0):
            with self.subTest(seconds=seconds):
                viewer = _FakeViewer()
                plot.plot_simulation_cost(viewer, _history((1.0,), (0.0,), (seconds,)))
                for name in (plot.SIMULATION_COST, plot.TOTAL_SIMULATION_COST):
                    (state,) = viewer.get_plot(name)
                    low, high = state.y_axis_info.limit
                    self.assertLessEqual(0.0, low)
                    self.assertLessEqual(low, seconds)
                    self.assertGreater(high, seconds)
                    self.assertLess(high - low, 0.03 if seconds else 1e-5)

    def test_total_time_axis_fits_the_rolling_data_without_compounding_padding(
        self,
    ) -> None:
        viewer = _FakeViewer()
        window_size = 16
        for first in range(100):
            plot.plot_simulation_cost(
                viewer,
                _history(
                    (1.0,) * window_size,
                    (0.0,) * window_size,
                    (0.1,) * window_size,
                    first_iteration=first,
                    window_size=window_size,
                    elapsed=first * 0.1,
                ),
            )
            (state,) = viewer.get_plot(plot.TOTAL_SIMULATION_COST)
            low, high = state.y_axis_info.limit
            self.assertGreaterEqual(low, 0.0)
            self.assertLessEqual(low, state.y[0])
            self.assertGreaterEqual(high, state.y[-1])
            self.assertLessEqual(high - low, 1.81)

    def test_time_axis_stays_put_until_the_window_needs_a_refit(self) -> None:
        viewer = _FakeViewer()
        plot.plot_simulation_cost(viewer, _history(seconds=(0.07, 0.2, 2.0)))
        (first,) = viewer.get_plot(plot.SIMULATION_COST)
        plot.plot_simulation_cost(viewer, _history(seconds=(0.08, 0.2, 1.9)))
        (inside,) = viewer.get_plot(plot.SIMULATION_COST)
        self.assertEqual(first.y_axis_info.limit, inside.y_axis_info.limit)

        plot.plot_simulation_cost(
            viewer, _history(seconds=(0.07, 0.2, 0.1), first_iteration=3)
        )
        (after_outlier,) = viewer.get_plot(plot.SIMULATION_COST)
        low, high = after_outlier.y_axis_info.limit
        self.assertAlmostEqual(low, 0.057)
        self.assertAlmostEqual(high, 0.213)

    def test_iteration_axis_reanchors_in_batches_as_old_samples_leave(self) -> None:
        viewer = _FakeViewer()
        window_size = 16
        for first, expected in ((0, (0, 17)), (1, (0, 17)), (2, (2, 19))):
            plot.plot_reward_distribution(
                viewer,
                _history(
                    (1.0,) * window_size,
                    (0.0,) * window_size,
                    (0.1,) * window_size,
                    first_iteration=first,
                    window_size=window_size,
                ),
            )
            (state,) = viewer.get_plot(plot.REWARD_DISTRIBUTION)
            self.assertEqual(expected, state.x_axis_info.limit)

    def test_last_optimization_plots_max_and_mean_over_the_range(self) -> None:
        viewer = _FakeViewer()
        plot.plot_last_optimization(viewer, _history(last_run=_TWO_ITERATIONS))
        maximum, mean = viewer.get_plot(plot.LAST_OPTIMIZATION)
        self.assertEqual(("Max", "Mean"), (maximum.legend, mean.legend))
        np.testing.assert_array_equal(maximum.x, [0, 1])
        np.testing.assert_array_equal(maximum.y, [2.0, 5.0])
        np.testing.assert_array_equal(maximum.lower, [0.0, 1.0])
        np.testing.assert_array_equal(maximum.upper, maximum.y)
        np.testing.assert_array_equal(mean.y, [1.0, 3.0])
        self.assertIsNone(mean.lower)
        self.assertIsNone(mean.y_axis_info)

    def test_last_optimization_is_hidden_below_two_iterations(self) -> None:
        viewer = _FakeViewer()
        plot.plot_last_optimization(viewer, _history(last_run=_TWO_ITERATIONS))
        plot.plot_last_optimization(viewer, _history(last_run=((1.0, 1.0, 1.0),)))
        self.assertEqual([], viewer.get_plot(plot.LAST_OPTIMIZATION))

    def test_plot_history_updates_every_plot(self) -> None:
        viewer = _FakeViewer()
        plot.plot_history(viewer, _history(last_run=_TWO_ITERATIONS))
        self.assertEqual(
            {
                plot.REWARD_DISTRIBUTION,
                plot.SIMULATION_COST,
                plot.TOTAL_SIMULATION_COST,
                plot.LAST_OPTIMIZATION,
            },
            {p.name for p in viewer.plots},
        )

    def test_plots_are_replaced_not_accumulated(self) -> None:
        viewer = _FakeViewer()
        plot.plot_simulation_cost(viewer, _history((1.0, 2.0), (0.0, 0.0), (1.0, 1.0)))
        plot.plot_simulation_cost(viewer, _history())
        (state,) = viewer.get_plot(plot.SIMULATION_COST)
        self.assertEqual(3, len(state.x))

    def test_empty_history_keeps_the_previous_plots(self) -> None:
        viewer = _FakeViewer()
        plot.plot_history(viewer, _EMPTY)
        self.assertEqual([], viewer.plots)
        plot.plot_history(viewer, _history(last_run=_TWO_ITERATIONS))
        plot.plot_history(viewer, _EMPTY)
        self.assertEqual(1, len(viewer.get_plot(plot.REWARD_DISTRIBUTION)))
        self.assertEqual(1, len(viewer.get_plot(plot.SIMULATION_COST)))

    def test_constant_values_get_a_value_axis_around_them(self) -> None:
        viewer = _FakeViewer()
        plot.plot_reward_distribution(
            viewer, _history((1.0, 1.0), (1.0, 1.0), (1.0, 1.0))
        )
        (state,) = viewer.get_plot(plot.REWARD_DISTRIBUTION)
        self.assertEqual((0.0, 2.0), state.y_axis_info.limit)
        self.assertEqual("Reward", state.y_axis_info.name)

    def test_limits_only_change_when_data_leaves_them(self) -> None:
        viewer = _FakeViewer()
        plot.plot_reward_distribution(viewer, _history((1.0, 4.0), (0.0, 1.0)))
        (first,) = viewer.get_plot(plot.REWARD_DISTRIBUTION)
        # New data inside the limits keeps them, so the user's pan and zoom survive.
        plot.plot_reward_distribution(viewer, _history((1.0, 2.0, 3.0), (0.5,) * 3))
        (inside,) = viewer.get_plot(plot.REWARD_DISTRIBUTION)
        self.assertEqual(first.x_axis_info.limit, inside.x_axis_info.limit)
        self.assertEqual(first.y_axis_info.limit, inside.y_axis_info.limit)
        # Data leaving them grows the value range and moves the iteration window.
        late = Optimizer.HISTORY_WINDOW
        plot.plot_reward_distribution(
            viewer, _history((10.0, 20.0), (0.0, 0.0), first_iteration=late)
        )
        (outside,) = viewer.get_plot(plot.REWARD_DISTRIBUTION)
        self.assertGreater(outside.y_axis_info.limit[1], 20.0)
        self.assertLessEqual(outside.y_axis_info.limit[0], first.y_axis_info.limit[0])
        self.assertEqual(float(late), outside.x_axis_info.limit[0])
