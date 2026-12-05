# Third-party sources

`superdex_control` compiles these libraries into itself, with hidden symbols. Each directory holds
the part of an upstream release that the build compiles, and its license.

| Directory | Library | Version | License | Upstream |
| --- | --- | --- | --- | --- |
| `osqp/` | OSQP | 0.6.2 | Apache-2.0 | https://github.com/osqp/osqp |
| `osqp/lin_sys/direct/qdldl/amd/` | SuiteSparse AMD (bundled with OSQP) | | BSD-3-Clause | https://github.com/DrTimothyAldenDavis/SuiteSparse |
| `osqp/lin_sys/direct/qdldl/qdldl_sources/` | QDLDL | 0.1.5 | Apache-2.0 | https://github.com/osqp/qdldl |
| `ruckig/` | Ruckig, Community Version | 0.19.4 | MIT | https://github.com/pantor/ruckig |
| `nlohmann_json/` | JSON for Modern C++, single header | 3.12.0 | MIT | https://github.com/nlohmann/json |

What each holds:

- OSQP: `include/`, `src/` and `lin_sys/`, without the build files, documentation and tests. The
  configuration headers OSQP's and QDLDL's CMake would generate are included
  (`include/osqp_configure.h`, `include/version.h`, `qdldl_sources/include/qdldl_types.h`; 64-bit
  indices, doubles). Changed from the 0.6.2 release:
  - `include/error.h` is named `osqp_error.h` (with `#pragma once`), and `src/error.c`,
    `src/osqp.c` and `src/polish.c` include it under that name; `src/error.c` also includes
    `glob_opts.h` and `constants.h`.
  - The MKL Pardiso loader's `mkl_get_max_threads` is named `pardiso_mkl_get_max_threads`
    (`lin_sys/direct/pardiso/pardiso_loader.c` and its call in `pardiso_interface.c`), so the
    library can be linked next to another OSQP. `pardiso_interface.c` still declares the old name,
    so that call is implicitly declared; the build allows it
    (`-Wno-implicit-function-declaration`), and never reaches it.
  - `src/osqp.c` undefines `PRINTING` before `osqp_solve`, and `src/util.c` includes
    `../include/util.h`.
  - `include/constants.h`, `src/auxil.c`, `src/osqp.c` and `src/util.c` also differ from the
    release in a `version.h` include, an `UNKNOWN_SOLVER` value, the adaptive-rho interval in
    builds without profiling, and debug printing.
- Ruckig: `include/` and `src/ruckig/`, without the cloud client, examples, tests and bindings.
- JSON for Modern C++: `include/nlohmann/json.hpp`.

Pinocchio, urdfdom, urdfdom_headers, console_bridge and the Boost headers are not embedded: CMake
downloads them at pinned releases (`../cmake/third_party.cmake`).
