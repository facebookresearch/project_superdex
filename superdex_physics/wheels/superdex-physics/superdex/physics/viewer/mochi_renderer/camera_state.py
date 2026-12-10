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
Camera bookkeeping for the MochiRenderer viewer.

The renderer server offers no camera readback, so the viewer owns the authoritative
pose and derives the look direction from it. This is a private copy of the Polyscope
``CameraState``; the two viewers share no state and Polyscope is on its way out.
"""

from __future__ import annotations

import dataclasses

import numpy.typing as npt

########################################################################################


@dataclasses.dataclass(frozen=True)
class CameraFlight:
    """An animated move of the camera toward a framed pose (``fly_to``)."""

    start: tuple[npt.NDArray, npt.NDArray]
    """``(look_from, look_at)`` pose the flight starts from."""
    end: tuple[npt.NDArray, npt.NDArray]
    """``(look_from, look_at)`` pose the flight lands on."""
    start_time: float
    """:func:`time.monotonic` time at which the flight started [s]."""


@dataclasses.dataclass
class CameraState:
    """Camera pose, framing request, and follow-camera settings."""

    look_from: npt.NDArray | None = None
    """Cached eye position. None until a pose has been set."""
    look_at: npt.NDArray | None = None
    """Cached target position. None until a pose has been set."""
    up: npt.NDArray | None = None
    """Up direction fixing the camera's roll. None: the coordinate system's up, or its
    right when looking along it."""
    configured_transform_up: npt.NDArray | None = None
    """Visible up from the configured quaternion until a new pose is set or a look-at
    is sent. It is not a fixed up for orbit or follow."""
    dirty: bool = False
    """Whether the cached pose still has to be sent to the server."""

    use_follow_camera: bool = False
    """If True, the camera follows the scene actors."""
    follow_paused: bool = False
    """If True, the follow camera leaves the pose alone (e.g. after the user pans the
    pivot off the scene)."""
    automatic_distance: bool = False
    """If True, the follow distance is recomputed to frame the scene each frame."""
    smoothing: float = 0.4
    """Follow camera smoothing factor, in [0, 1]."""

    frame_camera_on_next_update: bool = False
    """If True, framing was requested before a scene existed and is still pending."""
    frame_camera_direction: npt.NDArray | None = None
    """Look direction to use when the pending framing resolves."""
    frame_camera_attempts_left: int = 0
    """Renders left before a pending framing request is abandoned."""

    smoothed_target_position: npt.NDArray | None = None
    """Smoothed follow-camera target."""
    distance: float = 0.0
    """Last view distance to the actors."""
    smoothed_distance: float = 0.0
    """Smoothed view distance to the actors."""
    flight: CameraFlight | None = None
    """Animated framing in progress, advanced on each render, or None."""
