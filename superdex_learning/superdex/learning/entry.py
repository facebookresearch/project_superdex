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

"""``superdex-train``'s entry point: sets the environment that torch's libraries read once, when
they load, then runs the trainer (trainer.py). trainer.py imports torch at module load, so this
module imports neither torch nor the trainer until the environment is set; it uses the standard
library only.

A GPU run (``--device cuda``, or ``cuda:N``) gets ``OMP_WAIT_POLICY=PASSIVE`` unless the
environment already sets ``OMP_WAIT_POLICY``: OpenMP threads that wait then sleep instead of
spinning on CPUs the Collector's physics threads need, while the update runs on the GPU. A CPU run
keeps OpenMP's default. The policy changes when waiting threads yield their CPUs, not what any
thread computes. The trainer logs the value it ran with (``trainer.log_omp_wait_policy``)."""

from __future__ import annotations

import os
import sys
from collections.abc import MutableMapping, Sequence

OMP_WAIT_POLICY = "OMP_WAIT_POLICY"


def device_flag(argv: Sequence[str]) -> str | None:
    """The value of the last ``--device`` in `argv` before any ``--`` (argparse's last wins), or
    None."""
    device = None
    for i, arg in enumerate(argv):
        if arg == "--":
            break
        if arg == "--device" and i + 1 < len(argv):
            device = argv[i + 1]
        elif arg.startswith("--device="):
            device = arg.split("=", 1)[1]
    return device


def set_omp_wait_policy(
    device: str | None, environ: MutableMapping[str, str] = os.environ
) -> None:
    """``OMP_WAIT_POLICY=PASSIVE`` in `environ` for a CUDA `device`, unless it is set already."""
    if (
        device is not None
        and device.startswith("cuda")
        and OMP_WAIT_POLICY not in environ
    ):
        environ[OMP_WAIT_POLICY] = "PASSIVE"


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    set_omp_wait_policy(device_flag(argv))
    # Imported here, not at the top: the trainer imports torch, which reads the environment above.
    from superdex.learning import trainer

    trainer.main(argv)


if __name__ == "__main__":
    main()
