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

"""Live plots of MPC optimizer history. The MPC runner only shows them in the
internal interactive window (``--render-mode human``)."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from superdex.physics.viewer import PlotAxisInfo, PlotState

from .controller import OptimizationHistory

REWARD_DISTRIBUTION = "Reward Distribution"
SIMULATION_COST = "Simulation Cost"
TOTAL_SIMULATION_COST = "Total Simulation Cost"
LAST_OPTIMIZATION = "Last Optimization"


class PlotViewer(Protocol):
    """The plot API of the internal interactive window."""

    def add_plot(self, plot: PlotState) -> None: ...

    def remove_plot(self, name: str, legend: str | None = None) -> None: ...

    def get_plot(self, name: str, legend: str | None = None) -> list[PlotState]: ...


def plot_history(viewer: PlotViewer, history: OptimizationHistory) -> None:
    """Updates every optimizer plot from one history snapshot."""
    plot_reward_distribution(viewer, history)
    plot_simulation_cost(viewer, history)
    plot_last_optimization(viewer, history)


def plot_reward_distribution(viewer: PlotViewer, history: OptimizationHistory) -> None:
    """Plots the best candidate reward per iteration over the min-max range. An empty
    history keeps the previous plot."""
    if len(history.iterations) == 0:
        return
    state = PlotState(
        name=REWARD_DISTRIBUTION,
        legend="Max Reward",
        x=history.iterations,
        y=history.reward_max,
        lower=history.reward_min,
        upper=history.reward_max,
        shaded_legend_name="Min-Max Range",
        x_axis_info=_iteration_axis(viewer, REWARD_DISTRIBUTION, history),
        y_axis_info=_value_axis(
            viewer,
            REWARD_DISTRIBUTION,
            "Reward",
            history.reward_max,
            history.reward_min,
        ),
    )
    viewer.remove_plot(REWARD_DISTRIBUTION)
    viewer.add_plot(state)


def plot_simulation_cost(viewer: PlotViewer, history: OptimizationHistory) -> None:
    """Plots the evaluation time per iteration and, separately, its running total: the
    wall-clock time of the rollouts over all workers, which overlaps the live
    simulation in online mode. An empty history keeps the previous plots."""
    if len(history.iterations) == 0:
        return
    for name, values, axis_name in (
        (SIMULATION_COST, history.seconds, "Per Iteration [s]"),
        (TOTAL_SIMULATION_COST, history.total_seconds, "Total [s]"),
    ):
        state = PlotState(
            name=name,
            legend=axis_name,
            x=history.iterations,
            y=values,
            x_axis_info=_iteration_axis(viewer, name, history),
            y_axis_info=_value_axis(viewer, name, axis_name, values, is_time=True),
        )
        viewer.remove_plot(name)
        viewer.add_plot(state)


def plot_last_optimization(viewer: PlotViewer, history: OptimizationHistory) -> None:
    """Plots the max and mean candidate reward per iteration of the last completed
    optimization, the max over the min-max range. Hidden for optimizations of a single
    iteration (e.g. online MPPI with ``num_iteration`` 1), which have no curve."""
    iterations = np.arange(len(history.last_run_max))
    if len(iterations) < 2:
        viewer.remove_plot(LAST_OPTIMIZATION)
        return
    y_axis_info = _value_axis(
        viewer,
        LAST_OPTIMIZATION,
        "Reward",
        history.last_run_max,
        history.last_run_min,
    )
    viewer.remove_plot(LAST_OPTIMIZATION)
    viewer.add_plot(
        PlotState(
            name=LAST_OPTIMIZATION,
            legend="Max",
            x=iterations,
            y=history.last_run_max,
            lower=history.last_run_min,
            upper=history.last_run_max,
            shaded_legend_name="Min-Max Range",
            x_axis_info=PlotAxisInfo(
                limit=(0.0, float(iterations[-1])), name="Iteration"
            ),
            y_axis_info=y_axis_info,
        )
    )
    viewer.add_plot(
        PlotState(
            name=LAST_OPTIMIZATION,
            legend="Mean",
            x=iterations,
            y=history.last_run_mean,
        )
    )


def _previous_limit(
    viewer: PlotViewer, name: str, axis: str
) -> tuple[float, float] | None:
    for state in viewer.get_plot(name):
        info = getattr(state, axis)
        if info is not None and info.limit is not None:
            return info.limit
    return None


def _iteration_axis(
    viewer: PlotViewer, name: str, history: OptimizationHistory
) -> PlotAxisInfo:
    # Limit changes reset pan/zoom. Advance in batches, including when only the
    # left edge of the retained history has moved.
    first, last = float(history.iterations[0]), float(history.iterations[-1])
    stride = max(1, history.window_size // 8)
    previous = _previous_limit(viewer, name, "x_axis_info")
    if (
        previous is not None
        and previous[0] <= first < previous[0] + stride
        and last <= previous[1]
    ):
        return PlotAxisInfo(limit=previous, name="Iteration")
    right = max(first + history.window_size / 2, last + stride)
    return PlotAxisInfo(limit=(first, right), name="Iteration")


def _value_axis(
    viewer: PlotViewer,
    name: str,
    axis_name: str,
    *values: np.ndarray,
    is_time: bool = False,
) -> PlotAxisInfo:
    finite = np.concatenate([np.ravel(v) for v in values])
    finite = finite[np.isfinite(finite)]
    previous = _previous_limit(viewer, name, "y_axis_info")
    if finite.size == 0:
        return PlotAxisInfo(limit=previous, name=axis_name)
    low, high = float(finite.min()), float(finite.max())
    if is_time:
        low, high = max(0.0, low), max(0.0, high)
    if high > low:
        margin = 0.1 * (high - low)
    elif is_time:
        margin = max(0.1 * high, 1e-6)
    else:
        margin = max(abs(high), 1.0)
    fitted = (max(0.0, low - margin) if is_time else low - margin, high + margin)

    if previous is not None:
        contains_data = previous[0] <= low and high <= previous[1]
        # Refit a time axis after an outlier rolls out of the history, but only
        # when the new range is substantially tighter, to avoid resetting zoom.
        needs_shrink = is_time and fitted[1] - fitted[0] < 0.25 * (
            previous[1] - previous[0]
        )
        if contains_data and not needs_shrink:
            return PlotAxisInfo(limit=previous, name=axis_name)
    return PlotAxisInfo(limit=fitted, name=axis_name)
