# SuperDex Physics

[SuperDex Physics](https://facebookresearch.github.io/project_superdex/physics/) is a
contact-first physics engine purpose-built for tactile manipulation, and applicable wherever
stable contact and accurate sensing matter. This is the simulation backbone of Project
SuperDex.

Provides the `superdex.physics` package: the physics simulation runtime, the viewer, and
the scene/asset utilities.

The wheel includes the `superdex.physics.debugger` and `superdex.physics.mesh`
Python modules, but not their optional native executables. Install
`superdex-physics-debugger` for the debugger GUI and `superdex-mesh-cli` for mesh
operations that need the helper, or build those executables from source.
`DebugServer` is part of the core runtime and can run without the GUI installed.

```bash
pip install superdex-physics
```

This wheel carries the FP32 native extension. For FP64, install the `fp64` extra -- which
pulls in `superdex-physics-fp64` -- and select it at import time:

```bash
pip install 'superdex-physics[fp64]'
export SUPERDEX_PRECISION=fp64
```

See the [repository README](https://github.com/facebookresearch/project_superdex#readme)
for the full list of SuperDex distributions.

## License

First-party code in this distribution is Apache-2.0 licensed; see
[LICENSE](https://github.com/facebookresearch/project_superdex/blob/main/LICENSE).
Third-party code and dependencies retain their own terms.
