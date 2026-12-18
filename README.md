# Project SuperDex

> A unified platform for dexterous manipulation research

**Welcome to Project SuperDex.**

SuperDex brings together a purpose-built physics engine, robotics authoring
tools, a scalable reinforcement learning interface, and VR-based teleoperation
in a unified simulation platform, with additional capabilities planned for
future releases.

Visit the [Project SuperDex website](https://projectsuperdex.com/) for more.

| Threaded Screw | Manipulation |
| :-: | :-: |
| ![Threaded Screw](https://github.com/user-attachments/assets/ddac8a5f-2f72-4ca0-b555-a090513f224a) | ![Manipulation](https://github.com/user-attachments/assets/406ea05e-6117-4b81-8d0a-0d6ae1cbaebd)|

## Building blocks

- **SuperDex Physics** — A contact-first physics engine purpose-built for tactile
  manipulation, and applicable wherever stable contact and accurate sensing
  matter. This is the simulation backbone of Project SuperDex.
- **SuperDex Robotics** — A robotics SDK that provides robot definitions and
  composition, controllers, sensors, actuators, and the framework that
  aggregates them into complete simulation configs.
- **SuperDex Recorder** — Records simulations, robots, and their controllers as
  [Rerun](https://rerun.io/) episodes that you can view, read back, and restore.
- **SuperDex Studio** — A lightweight desktop GUI authoring and visualization
  application for creating, editing, and validating the simulation assets —
  robots, meshes, task prefabs, and scenes.
- **SuperDex Lab** — A framework for training and evaluating RL policies in
  SuperDex. This is the policy-learning toolkit of Project SuperDex.
- **SuperDex Teleop** — Unreal Engine 5 plugins and a ready-to-open project for
  real-time virtual/physical teleoperation and data collection.

---

## Gallery

The following videos were recorded in real-time using SuperDex Teleop.

| Soft Sponge | Fruit Bag |
| :-: | :-: |
| ![Soft Sponge](https://github.com/user-attachments/assets/b19c8848-0e06-42c9-80b2-9c58d81774f7) | ![Fruit Bag](https://github.com/user-attachments/assets/09aabf80-9e43-4855-99a6-c7bcac0c974b) |
| Cereal Box | Rope Braid |
| ![Cereal Box](https://github.com/user-attachments/assets/8827c424-0062-4c93-8a73-1586854674c2) | ![Rope Braid](https://github.com/user-attachments/assets/50531ef6-1db7-48a8-aa27-f935665ed723) |
| Contact Viz | Puzzle Cube |
| ![Contact Viz](https://github.com/user-attachments/assets/03601744-fb9d-4c2e-aa1c-a25294df3274) | ![Puzzle Cube](https://github.com/user-attachments/assets/6afa67b6-787d-401e-803b-a7a713c76220) |
| Compose Bots  | Soft Fingertips |
| ![Compose Bots](https://github.com/user-attachments/assets/bca2d36d-5ddd-4aa3-9863-e4903521b6b0) | ![Soft Fingertips](https://github.com/user-attachments/assets/ed08d3ab-af15-47a2-b7e2-d9b125e61b78) |

---

## SuperDex Studio

SuperDex Studio is the desktop application where you turn raw CAD and robot descriptions into native SuperDex Assets - bots, prefabs, and scenes. This is the GUI toolkit of Project SuperDex.

Click to learn more about [SuperDex Studio](https://projectsuperdex.com/studio/).

| SuperDex Studio | Apply Forces |
| :-: | :-: |
| ![SuperDex Studio](https://github.com/user-attachments/assets/4f3ef7df-9c22-4692-bd0b-71f23b4ff3a8) | ![Apply Forces](https://github.com/user-attachments/assets/d746b626-4aab-4a0e-8bc7-98c65c29af68) |

---

## SuperDex Lab (beta)

SuperDex Lab is a framework for training and evaluating RL policies in SuperDex. Describe a task in data, train a policy, and measure its success, all on the same C++ simulation and controllers used by the rest of SuperDex. This is the policy-learning toolkit of Project SuperDex.

SuperDex Lab is in beta. We believe the architecture is stable, but details may evolve. The example environments have not been sim2real validated.

Click to learn more about [SuperDex Lab](https://projectsuperdex.com/lab/).

![Reinforcement Learning](https://github.com/user-attachments/assets/87baf336-9d57-4528-a1cf-a5382fa7a0d3)

---

## SuperDex Teleop

SuperDex Teleop brings SuperDex Physics and SuperDex Robotics into Unreal Engine for interactive robotics, virtual/physical teleoperation, and data collection. It ships as the SuperDexUnreal project and its plugins. Import assets and build levels in the Unreal editor, or load Studio-authored robotics scenes into a reusable host application at runtime.

Click to learn more about [SuperDex Teleop](https://projectsuperdex.com/robotics/docs/latest/unreal/overview/).

![Ben Virtual Teleop](https://github.com/user-attachments/assets/08a742a1-b7e5-4f77-a69a-8e24a761048e)

SuperDex Teleop can run natively on-device on Quest 3 (experimental). No remote PC, no streaming. Runs in pure C++ for low-latency, real-time, scalable virtual teleop.

![Android Teleop](https://github.com/user-attachments/assets/53639e05-5f6c-4cc6-b693-b3ae6e87ff2f)

---

## Requirements
* **OS:** Linux (x86_64), Windows (x86_64), macOS (ARM)
* **Python:** Standard (GIL-enabled) CPython 3.12 or newer
   - Native binding wheels use the stable `abi3` ABI from Python 3.12 onward.
* **Unreal Engine (SuperDex Teleop):** Unreal Engine 5.5 on Windows (x86_64). Experimental Meta Quest standalone builds use Unreal Engine 5.8.

## Get the Source Code and Examples

* Clone: `git clone --branch stable https://github.com/facebookresearch/project_superdex.git`
    * Note: `stable` branch always matches latest published release

## Quick Start (Python)

Project SuperDex has first-class support for Python across the board. The quickest way to get started is with `uv` and `pypi` wheels.

1. Install pre-requisites
    * [uv](https://docs.astral.sh/uv/getting-started/installation/)
    * Linux Only: `SuperDex Studio` and `SuperDex Physics Debugger` require an available X11 display (native X11 or XWayland), a graphics driver supporting OpenGL 4.1, and the following runtime components:
       * Ubuntu/Debian: `sudo apt install libgl1 libx11-6 libx11-xcb1 libxcb1 libxext6 libxrandr2 libxinerama1 libxcursor1 libxi6 zenity`
       * Fedora/RHEL: `sudo dnf install libglvnd-glx libX11 libX11-xcb libxcb libXext libXrandr libXinerama libXcursor libXi zenity`
       * **WSL2 / WSLg Users**: If Filament encounters a `D3D12: Removing Device` crash with the virtualization driver, force software rasterization:
         `export LIBGL_ALWAYS_SOFTWARE=1`
2. `cd` into the `project_superdex` source directory
3. Create venv `uv venv`
4. Pip Install: `uv pip install superdex`
5. Run
    * Optional: To run Python examples in FP64, set the environment variable `SUPERDEX_PRECISION=fp64`; otherwise, FP32 is used.
    * Physics example: `uv run superdex_physics/examples/example_tendon_comparison.py`.
      If `SUPERDEX_ASSETS_PATH` or the deprecated `MOCHI_ASSETS_PATH` is set,
      unset both to use the default search. Or, from the repository root, set the
      Physics asset path for just this command in Bash:

      ```bash
      SUPERDEX_ASSETS_PATH="$PWD/superdex_physics/assets" uv run superdex_physics/examples/example_tendon_comparison.py
      ```
    * Robotics example: `uv run superdex_robotics/examples/control/example_osc_jsc_control.py`
    * Recording example: `uv run superdex_robotics/examples/control/example_osc_jsc_recording.py`
    * SuperDex Studio: `uv run superdex-studio`

The recording example requires the separate `superdex-recorder` package; a
Physics/Robotics/Lab-only install is not sufficient. Use the Recorder wheel
matching your release, or follow the [Recorder source-build instructions](superdex_recorder/README.md#building)
if that release does not provide one. `--help` remains available without Recorder.

## Quick Start (Unreal)

SuperDex Teleop ships as the ready-to-open SuperDexUnreal project. Windows is the supported platform.

1. Install pre-requisites
    * [Unreal Engine 5.5](https://www.unrealengine.com/download)
    * Python 3.10 or newer
    * The Windows C++ build pre-requisites from [Install Pre-requisites](#install-pre-requisites): CMake, Ninja, and the MSVC Build Tools with the ClangCL component
2. `cd` into the `project_superdex/unreal/SuperDexUnreal` directory
3. Build the native SuperDex libraries and stage them into the plugins: `py -3 hydrate_plugins.py`
4. Open `SuperDexUnreal.uproject` in Unreal Engine 5.5, which compiles the plugin modules the first time the project opens

See the [SuperDex Teleop README](/unreal/SuperDexUnreal/README.md) for packaging for Meta Quest and for using the plugins in another project.

## Building from Source

### Install Pre-requisites

* For Python build:
    * [uv](https://docs.astral.sh/uv/getting-started/installation/)
* For C++ build:
    * [CMake](https://cmake.org/download/) (v3.26 or newer)
    * [Ninja](https://github.com/ninja-build/ninja/releases)
* Linux:
    * [Clang](https://clang.llvm.org/get_started.html) (v17 or newer):
        * Check your installed version: `clang --version`. The executable may be versioned instead (for example, `clang-22 --version`).
        * If needed, install Clang:
            * Ubuntu/Debian: Install Clang 22 from the [official LLVM repository](https://apt.llvm.org/):
                ```bash
                wget https://apt.llvm.org/llvm.sh
                chmod +x llvm.sh
                sudo ./llvm.sh 22
                ```
            * Fedora/RHEL: `sudo dnf install clang`
    * Before building, set `CC` and `CXX` to the Clang executables you verified above so CMake uses them.
        Choose one:

        ```bash
        # Unversioned executables
        export CC=clang
        export CXX=clang++
        ```

        ```bash
        # Versioned executables: set this to your installed major version (17 or newer)
        CLANG_VERSION=22
        export CC="clang-${CLANG_VERSION}"
        export CXX="clang++-${CLANG_VERSION}"
        ```
        NOTE: If CMake already configured the build directory with different compilers, delete the build directory before trying again because CMake caches its compiler selection.
    * **SuperDex Studio** and **SuperDex Physics Debugger** source builds (`uv sync --extra gui`) additionally require:
        * Ubuntu/Debian: `sudo apt install libx11-dev libxext-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libxcb1-dev libgl1-mesa-dev`
        * Fedora/RHEL: `sudo dnf install libX11-devel libXext-devel libXrandr-devel libXinerama-devel libXcursor-devel libXi-devel libxcb-devel mesa-libGL-devel`
* macOS:
    * Install **Xcode Command Line Tools** for Xcode 26 or newer: `xcode-select --install`
    * Check "Software Update" for the latest version if already installed.
* Windows:
    * [MSVC Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) for VS2022 or newer (Visual Studio IDE is not necessary)
        * Select the **Desktop development with C++** workload and include the **C++ Clang tools for Windows** (ClangCL) component.
    * Or install from terminal:
        * `winget install --exact --id Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --add Microsoft.VisualStudio.Component.VC.Llvm.Clang --add Microsoft.VisualStudio.Component.VC.Llvm.ClangToolset --add Microsoft.VisualStudio.Component.Windows11SDK.26100"`
* Ensure `uv` and the platform-specific Clang compiler are on PATH for Python builds: `clang` and `clang++` on Linux/macOS (versioned names such as `clang-17` and `clang++-17` are also supported), or `clang-cl` on Windows. For C++ builds, also ensure `cmake` and `ninja` are on PATH.
* Put `git` on PATH when building SuperDex Recorder from source. The Rerun SDK uses it to patch Apache Arrow.
* Other compilers such as GCC and MSVC are not officially supported or covered by CI, but can be used "at your own risk".

### Building from Source (Python)

1. Get the source code and install pre-requisites (see above)
2. Windows only: From the Start menu, launch the `x64 Native Tools Command Prompt` matching your installed Visual Studio version (e.g. `x64 Native Tools Command Prompt for VS 2022`).
3. `cd` into the `project_superdex` source directory; `uv sync` must be run from this repository root
4. Build: `uv sync --extra gui -v`
5. Run:
    * Physics example: `uv run superdex_physics/examples/example_tendon_comparison.py`
    * Robotics example: `uv run superdex_robotics/examples/control/example_osc_jsc_control.py`
    * SuperDex Studio: `uv run superdex-studio`

Flags for `uv sync` are:

| uv sync flags (additive) | Build targets |
| :-- | :-- |
| `--extra build` | build tools only |
| `--extra core` | physics, robotics, recorder, lab |
| `--extra gui` | core + physics-debugger, studio, mesh-cli |
| `--extra fp64` | core + physics-fp64, robotics-fp64, recorder-fp64 |
| `--all-extras` | everything |

NOTE: Running the examples above requires `--extra gui`.

NOTE: `--extra fp64` builds the FP64 bindings, but FP32 is still the default at runtime. To run Python examples in FP64, set the environment variable `SUPERDEX_PRECISION=fp64`.

### Building from Source (C++)

Core modules such as SuperDex Physics and SuperDex Robotics are written in C++ and exposed to Python. Full C++ examples will be shared in the future. Users who are interested in calling C++ directly can get started via `CMake`.

1. Get the source code and install pre-requisites (see above)
2. Windows only: From the Start menu, launch the `x64 Native Tools Command Prompt` matching your installed Visual Studio version (e.g. `x64 Native Tools Command Prompt for VS 2022`).
3. `cd` into the `project_superdex` source directory
4. Configure lean Release build: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DMOCHI_BUILD_DEBUGGER=OFF -DMOCHI_USE_PYBIND=OFF -G Ninja`
5. Build: `cmake --build build --parallel`

NOTE: To build the C++ libraries in FP64, add `-DMOCHI_USE_DOUBLE_PRECISION=ON` when configuring CMake. Otherwise, FP32 will be used by default.

NOTE: The build includes SuperDex Recorder, which downloads the Rerun C++ SDK and Apache Arrow from GitHub. To leave it out, add `-DSUPERDEX_BUILD_RECORDER=OFF` when configuring CMake.

NOTE: SuperDex Robotics downloads the sources of its robot-model dependencies when configuring CMake: Boost (headers), Pinocchio, urdfdom, urdfdom_headers and console_bridge, about 140 MB, most of it Boost. Its solvers (OSQP, QDLDL, Ruckig) and nlohmann-json are embedded in `superdex_robotics/control/third_party/`. To leave that library out (and with it the V3 controllers, which SuperDex Lab and the Python bindings need), add `-DSUPERDEX_BUILD_CONTROL=OFF` with `-DMOCHI_USE_PYBIND=OFF`, in a build without Lab.

NOTE: SuperDex in the browser (`superdex_web`) builds with the Emscripten SDK: see [superdex_web/README.md](superdex_web/README.md#building).

---
## Documentation

Documentation, getting started guides, and examples are available for all modules.

* [SuperDex Physics](https://projectsuperdex.com/physics/docs/overview/)
* [SuperDex Robotics](https://projectsuperdex.com/robotics/docs/overview/)
* [SuperDex Studio](https://projectsuperdex.com/studio/docs/overview/)
* [SuperDex Lab](https://projectsuperdex.com/lab/docs/overview/)
* [SuperDex Teleop](https://projectsuperdex.com/robotics/docs/latest/unreal/overview/)

---

## How to Contribute
We welcome contributions! Go to [CONTRIBUTING](/CONTRIBUTING.md) and our [CODE OF CONDUCT](/CODE_OF_CONDUCT.md) for how to get started.

## Reporting Issues
Please report issues via [GitHub Issues](https://github.com/facebookresearch/project_superdex/issues).

## License
First-party SuperDex source code is licensed under [Apache 2.0](/LICENSE). Assets and documentation are licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) except where otherwise noted. Third-party and derived code and assets retain their own terms, recorded in their accompanying `LICENSE` and `NOTICE` files. `superdex_mesh_cli` is an optional, standalone mesh processing CLI tool released under GPLv3 due to use of OCCT and CGAL.

Third-party license families represented in this repository include Apache-2.0, BSD-2-Clause, BSD-3-Clause, BSL-1.0, CC-BY-4.0, CC0-1.0, GPL-3.0-or-later, LGPL-2.1 with the OCCT exception, LGPL-3.0-or-later, MIT, MPL-2.0, SIL OFL-1.1, HDF5, libpng, public-domain, zlib, Zstandard, and component-specific commercial or asset terms. The accompanying license and notice files are authoritative for each component or asset.

Certain third party dependencies and third party assets in this repo are licensed for non-commercial/academic uses only. You must ensure that you, as the user, access and use such third party dependencies and assets in compliance with their respective licenses.

---

## Acknowledgments
Project SuperDex benefited from ideas and research findings shared by the open-source community. We are especially grateful to the authors and contributors of the following projects:

* [senua-superdex-accuracy](https://github.com/senuamedia/senua-superdex-accuracy) by Senua Media: inspiration for the elasto-plastic friction model.
* [differentiable-superdex](https://github.com/Frank-ZY-Dou/differentiable-superdex) by Frank-ZY-Dou: findings that motivated fixes to differentiable simulation.

---

## Citation

If you use Project SuperDex in your work, please cite it as:

```bibtex
@software{project_superdex,
  title  = {Project SuperDex: A Unified Platform for Dexterous Manipulation Research},
  author = {{The Project SuperDex Team}},
  year   = {2026},
  url    = {https://github.com/facebookresearch/project_superdex}
}
```
