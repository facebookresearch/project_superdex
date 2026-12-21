/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Test-only Python bindings: one term on one env and one curriculum's pooling, for parity tests
// against other implementations of the same terms.

#include "terms.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env_config.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace superdex::lab;

namespace {

class LabError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/* The term and curriculum kinds the parity tests name (RegisterStandardKinds). */
LabKinds const& Kinds() {
  static LabKinds const kinds = [] {
    LabKinds made;
    RegisterStandardKinds(made);
    return made;
  }();
  return kinds;
}

} // namespace

NB_MODULE(superdex_lab_test_py, m) {
  nb::exception<LabError> const labError(m, "Error", PyExc_RuntimeError);

  nb::class_<TermHarness>(m, "TermHarness")
      .def(
          "__init__",
          [](TermHarness* self,
             std::string const& kind,
             std::string const& params,
             std::vector<std::pair<std::string, int>> const& features,
             double controlDt,
             bool curriculum) {
            TermSpec const spec{.name = kind, .kind = kind, .params = params};
            std::string error;
            std::unique_ptr<TermHarness> made =
                TermHarness::Create(spec, curriculum, Kinds(), features, controlDt, error);
            if (!made) {
              throw LabError(error);
            }
            new (self) TermHarness(std::move(*made));
          },
          nb::arg("kind"),
          nb::arg("params"),
          nb::arg("features"),
          nb::arg("control_dt") = 0.05,
          nb::arg("curriculum") = false)
      .def(
          "evaluate",
          [](TermHarness& h,
             std::vector<std::vector<float>> const& features,
             int steps,
             int outcome) {
            return h.Evaluate(features, steps, static_cast<TaskOutcome>(outcome));
          },
          nb::arg("features"),
          nb::arg("steps") = 1,
          nb::arg("outcome") = static_cast<int>(TaskOutcome::Running),
          "The term's value (a reward's before weight and dt) or a curriculum's contribution.")
      .def("reset", &TermHarness::Reset)
      .def_prop_rw("state", &TermHarness::State, &TermHarness::SetState);

  m.def(
      "pool_curricula",
      [](std::string const& kind,
         std::string const& params,
         double value,
         std::vector<double> const& stepSums,
         int64_t commonStep,
         int64_t envs,
         int64_t previousCommonStep) {
        TermSpec const spec{.name = kind, .kind = kind, .params = params};
        std::vector<double> values{value};
        std::string error;
        if (!PoolCurricula(
                {&spec, 1},
                Kinds(),
                values,
                stepSums,
                {previousCommonStep, commonStep, envs},
                error)) {
          throw LabError(error);
        }
        return values[0];
      },
      nb::arg("kind"),
      nb::arg("params"),
      nb::arg("value"),
      nb::arg("step_sums"),
      nb::arg("common_step"),
      nb::arg("envs"),
      nb::arg("previous_common_step"),
      "One curriculum's pooled value after a window's per-step contribution sums.");
}
