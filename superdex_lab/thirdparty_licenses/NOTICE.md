# Third-party software

This wheel incorporates the components listed below. Their license texts are in the adjacent
directories.

| Component | License | Source |
| --- | --- | --- |
| AMD (bundled with OSQP) | BSD-3-Clause | https://github.com/DrTimothyAldenDavis/SuiteSparse |
| Apache Arrow C++ | Apache-2.0 and bundled third-party terms | https://github.com/apache/arrow |
| Boost | BSL-1.0 | https://www.boost.org/ |
| console_bridge | BSD-3-Clause | https://github.com/ros/console_bridge |
| Eigen | MPL-2.0 and bundled third-party terms | https://gitlab.com/libeigen/eigen |
| JSON for Modern C++ | MIT | https://github.com/nlohmann/json |
| LZ4 | BSD-2-Clause | https://github.com/lz4/lz4 |
| nanobind | BSD-3-Clause | https://github.com/wjakob/nanobind |
| OSQP | Apache-2.0 | https://github.com/osqp/osqp |
| picojson derivative (Steven Lovegrove modifications) | BSD-2-Clause | https://github.com/kazuho/picojson |
| Pinocchio | BSD-2-Clause | https://github.com/stack-of-tasks/pinocchio |
| QDLDL | Apache-2.0 | https://github.com/osqp/qdldl |
| robin-map | MIT | https://github.com/Tessil/robin-map |
| Ruckig | MIT | https://github.com/pantor/ruckig |
| TinyXML-2 | zlib | https://github.com/leethomason/tinyxml2 |
| urdfdom | BSD-3-Clause | https://github.com/ros/urdfdom |
| urdfdom_headers | BSD-3-Clause | https://github.com/ros/urdfdom_headers |
| xsimd | BSD-3-Clause | https://github.com/xtensor-stack/xsimd |

The native module links SuperDex Lab, superdex_control, the SuperDex recorder's episode reader with
Apache Arrow and LZ4's decoder, and a few of Mochi's core sources statically, so it carries their
third-party components. It carries no Mochi physics: it uses the physics and robotics shared
libraries that the superdex-physics and superdex-robotics distributions ship, under their own
notices. The Apache Arrow build bundles xsimd. The vendored picojson header identifies Kazuho Oku's
repository as its original upstream and retains a 2014 modification notice for Steven Lovegrove.
