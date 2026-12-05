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

/* Replays captured OSC QP solves and checks that each reproduces its recorded outcome.
 *
 *   superdex_qp_replay [--active-set] <file>...   (use - for stdin)
 *
 * Each input may hold any number of records anywhere in its text, e.g. a log, or the output of
 * `ros2 topic echo --field data <controller>/qp_captures`. Exit status: 0 when every record
 * reproduces exactly, 2 when any differs, 1 when an input cannot be read or parsed.
 *
 * With --active-set, each record is solved again with the active-set solver instead, timed over
 * repeated Steps, and compared with the recorded solution where that was accepted. Exit status 2
 * then means some record did not solve. */

#include <superdex/control/qp_capture.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace superdex::control;

std::vector<std::string_view> FindRecords(std::string_view text) {
  constexpr std::string_view kTerminator = " end";
  std::vector<std::string_view> records;
  size_t begin = text.find(kQpCaptureMagic);
  while (begin != std::string_view::npos) {
    size_t end = text.find(kTerminator, begin);
    while (end != std::string_view::npos && end + kTerminator.size() < text.size() &&
           std::isalnum(static_cast<unsigned char>(text[end + kTerminator.size()])) != 0) {
      end = text.find(kTerminator, end + 1);
    }
    if (end == std::string_view::npos) {
      records.push_back(text.substr(begin));
      break;
    }
    end += kTerminator.size();
    records.push_back(text.substr(begin, end - begin));
    begin = text.find(kQpCaptureMagic, end);
  }
  return records;
}

/* Solves capture with the active-set solver; returns the status and the median Step time [s]. */
std::pair<Status, double> SolveWithActiveSet(QpCapture const& capture, QpOutput& output) {
  constexpr int kRepeats = 101;
  QpConfig config = capture.config;
  config.activeSetSolver = true;
  AccelerationQp qp;
  if (Status const status = qp.Configure(config); status != Status::Ok) {
    return {status, 0.0};
  }
  std::vector<double> seconds(kRepeats);
  Status status = Status::Ok;
  for (double& elapsed : seconds) {
    auto const start = std::chrono::steady_clock::now();
    status = qp.Step(capture.input, output);
    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }
  std::nth_element(seconds.begin(), seconds.begin() + kRepeats / 2, seconds.end());
  return {status, seconds[kRepeats / 2]};
}

/* The recorded OSQP Step's time [s], from the captured warm start (setup not timed). */
double TimeRecordedSolve(QpCapture const& capture) {
  AccelerationQp qp;
  if (qp.Configure(capture.config) != Status::Ok ||
      qp.SetWarmStart(capture.warmStart) != Status::Ok) {
    return 0.0;
  }
  QpOutput output{capture.config.dimensions};
  auto const start = std::chrono::steady_clock::now();
  (void)qp.Step(capture.input, output);
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double Percentile(std::vector<double> values, double fraction) {
  if (values.empty()) {
    return 0.0;
  }
  auto const index =
      static_cast<size_t>(std::lround(fraction * static_cast<double>(values.size() - 1)));
  std::nth_element(
      values.begin(), values.begin() + static_cast<std::ptrdiff_t>(index), values.end());
  return values[index];
}

} // namespace

int main(int argc, char** argv) {
  int first = 1;
  bool const activeSet = argc > 1 && std::string_view(argv[1]) == "--active-set";
  first += activeSet ? 1 : 0;
  if (argc <= first) {
    std::cerr << "usage: superdex_qp_replay [--active-set] <file>... (- for stdin)\n";
    return 1;
  }
  int replayed = 0;
  int differing = 0;
  bool inputError = false;
  std::vector<double> stepSeconds;
  std::vector<double> recordedSeconds;
  double worstAcceptedChange = 0.0;
  for (int argument = first; argument < argc; ++argument) {
    std::string const path = argv[argument];
    std::string text;
    if (path == "-") {
      text.assign(std::istreambuf_iterator<char>{std::cin}, std::istreambuf_iterator<char>{});
    } else {
      std::ifstream file(path, std::ios::binary);
      if (!file) {
        std::cerr << path << ": cannot open\n";
        inputError = true;
        continue;
      }
      text.assign(std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{});
    }
    std::vector<std::string_view> const records = FindRecords(text);
    for (size_t index = 0; index < records.size(); ++index) {
      std::string error;
      std::optional<QpCapture> const capture = DeserializeQpCapture(records[index], error);
      if (!capture) {
        std::cerr << path << " record " << index << ": " << error << '\n';
        inputError = true;
        continue;
      }
      QpOutput output{capture->config.dimensions};
      if (activeSet) {
        auto const [status, seconds] = SolveWithActiveSet(*capture, output);
        ++replayed;
        differing += status == Status::Ok ? 0 : 1;
        stepSeconds.push_back(seconds);
        recordedSeconds.push_back(TimeRecordedSolve(*capture));
        double change = -1.0;
        if (capture->status == Status::Ok && status == Status::Ok) {
          change = (output.acceleration - capture->output.acceleration).lpNorm<Eigen::Infinity>();
          worstAcceptedChange = std::max(worstAcceptedChange, change);
        }
        std::printf(
            "%s record %zu t=%.6f recorded %.*s | active set %.*s iterations=%d "
            "violation=%.3g dual_residual=%.3g step_us=%.2f recorded_us=%.1f "
            "accepted_change=%.3g\n",
            path.c_str(),
            index,
            capture->time,
            static_cast<int>(ToString(capture->status).size()),
            ToString(capture->status).data(),
            static_cast<int>(ToString(status).size()),
            ToString(status).data(),
            output.diagnostics.iterations,
            output.diagnostics.maxConstraintViolation,
            output.diagnostics.dualResidual,
            seconds * 1e6,
            recordedSeconds.back() * 1e6,
            change);
        continue;
      }
      Status const status = ReplayQpCapture(*capture, output);
      bool const exact = ReproducesQpCapture(*capture, status, output);
      ++replayed;
      differing += exact ? 0 : 1;
      QpDiagnostics const& recorded = capture->output.diagnostics;
      std::printf(
          "%s record %zu t=%.6f recorded %.*s quality=%d iterations=%d | replayed %.*s "
          "quality=%d iterations=%d primal_residual=%.3g dual_residual=%.3g | %s\n",
          path.c_str(),
          index,
          capture->time,
          static_cast<int>(ToString(capture->status).size()),
          ToString(capture->status).data(),
          static_cast<int>(recorded.quality),
          recorded.iterations,
          static_cast<int>(ToString(status).size()),
          ToString(status).data(),
          static_cast<int>(output.diagnostics.quality),
          output.diagnostics.iterations,
          output.diagnostics.primalResidual,
          output.diagnostics.dualResidual,
          exact ? "exact" : "DIFFERS");
    }
  }
  if (activeSet) {
    std::printf(
        "%d solved with the active set, %d failed; step p50 %.2f us, p99 %.2f us, max %.2f us "
        "(recorded OSQP p50 %.1f us, p99 %.1f us); largest change from an accepted solve %.3g\n",
        replayed - differing,
        differing,
        Percentile(stepSeconds, 0.5) * 1e6,
        Percentile(stepSeconds, 0.99) * 1e6,
        Percentile(stepSeconds, 1.0) * 1e6,
        Percentile(recordedSeconds, 0.5) * 1e6,
        Percentile(recordedSeconds, 0.99) * 1e6,
        worstAcceptedChange);
  } else {
    std::printf("%d replayed, %d differ\n", replayed, differing);
  }
  if (inputError) {
    return 1;
  }
  return differing == 0 ? 0 : 2;
}
