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

#include <superdex/control/qp_capture.h>

#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

namespace superdex::control {
namespace {

/* Version 2 added velocity_horizon; version 1 records read it as 0, the one-step row they ran.
 * Version 3 added the input's velocity bounds; older records read them as unbounded. Version 4
 * added active_set_solver; older records read it as false, the OSQP solve they ran. */
constexpr int32_t kFormatVersion = 4;
constexpr int32_t kMaxDimension = 4096;

/* Tokens are written with printf and read with strtod, so doubles (including inf and nan)
 * round-trip exactly in the C locale. */
class Writer {
 public:
  explicit Writer(std::string& out) : _out(out) {}

  void Token(std::string_view token) {
    _out += ' ';
    _out += token;
  }
  void Number(double value) {
    std::array<char, 32> buffer{};
    int const length = std::snprintf(buffer.data(), buffer.size(), "%.17g", value);
    Token(std::string_view(buffer.data(), static_cast<size_t>(length)));
  }
  void Integer(int64_t value) {
    Token(std::to_string(value));
  }

  void Scalar(std::string_view name, double const& value) {
    Token(name);
    Number(value);
  }
  void Scalar(std::string_view name, int32_t const& value) {
    Token(name);
    Integer(value);
  }
  void Scalar(std::string_view name, bool const& value) {
    Token(name);
    Integer(value ? 1 : 0);
  }
  void Scalar(std::string_view name, Status const& value) {
    Token(name);
    Token(ToString(value));
  }
  void Scalar(std::string_view name, QpSolveQuality const& value) {
    Token(name);
    Integer(static_cast<int64_t>(value));
  }
  void Vector(std::string_view name, Eigen::VectorXd const& value) {
    Token(name);
    Integer(value.size());
    for (double const element : value) {
      Number(element);
    }
  }
  void Matrix(std::string_view name, Eigen::MatrixXd const& value) {
    Token(name);
    Integer(value.rows());
    Integer(value.cols());
    for (Eigen::Index row = 0; row < value.rows(); ++row) {
      for (Eigen::Index column = 0; column < value.cols(); ++column) {
        Number(value(row, column));
      }
    }
  }

 private:
  std::string& _out;
};

class Reader {
 public:
  Reader(std::string_view record, std::string& error) : _rest(record), _error(error) {}

  [[nodiscard]] bool Ok() const {
    return _error.empty();
  }

  std::string_view Next() {
    size_t begin = 0;
    while (begin < _rest.size() && std::isspace(static_cast<unsigned char>(_rest[begin])) != 0) {
      ++begin;
    }
    size_t end = begin;
    while (end < _rest.size() && std::isspace(static_cast<unsigned char>(_rest[end])) == 0) {
      ++end;
    }
    std::string_view const token = _rest.substr(begin, end - begin);
    _rest.remove_prefix(end);
    return token;
  }

  void Expect(std::string_view expected) {
    if (!Ok()) {
      return;
    }
    if (std::string_view const token = Next(); token != expected) {
      Fail("expected '" + std::string(expected) + "' but found '" + std::string(token) + "'");
    }
  }
  double Number(std::string_view what) {
    if (!Ok()) {
      return 0.0;
    }
    std::string const token(Next());
    char* end = nullptr;
    double const value = std::strtod(token.c_str(), &end);
    if (token.empty() || end != token.c_str() + token.size()) {
      Fail("could not parse " + std::string(what) + " from '" + token + "'");
    }
    return value;
  }
  int64_t Integer(std::string_view what) {
    if (!Ok()) {
      return 0;
    }
    std::string_view const token = Next();
    int64_t value = 0;
    auto const [end, code] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (code != std::errc{} || end != token.data() + token.size()) {
      Fail("could not parse " + std::string(what) + " from '" + std::string(token) + "'");
    }
    return value;
  }

  void Scalar(std::string_view name, double& value) {
    Expect(name);
    value = Number(name);
  }
  void Scalar(std::string_view name, int32_t& value) {
    Expect(name);
    int64_t const parsed = Integer(name);
    if (parsed < std::numeric_limits<int32_t>::min() ||
        parsed > std::numeric_limits<int32_t>::max()) {
      Fail(std::string(name) + " is out of range");
    }
    value = static_cast<int32_t>(parsed);
  }
  void Scalar(std::string_view name, bool& value) {
    Expect(name);
    int64_t const parsed = Integer(name);
    if (parsed != 0 && parsed != 1) {
      Fail(std::string(name) + " must be 0 or 1");
    }
    value = parsed == 1;
  }
  void Scalar(std::string_view name, Status& value) {
    Expect(name);
    if (!Ok()) {
      return;
    }
    std::string_view const token = Next();
    for (int code = 0; code <= static_cast<int>(Status::FaultLatched); ++code) {
      if (ToString(static_cast<Status>(code)) == token) {
        value = static_cast<Status>(code);
        return;
      }
    }
    Fail("unknown status '" + std::string(token) + "'");
  }
  void Scalar(std::string_view name, QpSolveQuality& value) {
    Expect(name);
    int64_t const parsed = Integer(name);
    if (parsed < 0 || parsed > static_cast<int64_t>(QpSolveQuality::Failed)) {
      Fail(std::string(name) + " is out of range");
    }
    value = static_cast<QpSolveQuality>(parsed);
  }
  void Vector(std::string_view name, Eigen::VectorXd& value) {
    Expect(name);
    if (Integer(name) != value.size() && Ok()) {
      Fail(std::string(name) + " has the wrong size");
    }
    for (Eigen::Index index = 0; index < value.size() && Ok(); ++index) {
      value[index] = Number(name);
    }
  }
  void Matrix(std::string_view name, Eigen::MatrixXd& value) {
    Expect(name);
    int64_t const rows = Integer(name);
    int64_t const columns = Integer(name);
    if (Ok() && (rows != value.rows() || columns != value.cols())) {
      Fail(std::string(name) + " has the wrong shape");
    }
    for (Eigen::Index row = 0; row < value.rows() && Ok(); ++row) {
      for (Eigen::Index column = 0; column < value.cols() && Ok(); ++column) {
        value(row, column) = Number(name);
      }
    }
  }

  void Fail(std::string message) {
    if (Ok()) {
      _error = std::move(message);
    }
  }

 private:
  std::string_view _rest;
  std::string& _error;
};

/* The single field list shared by the writer (Capture = QpCapture const) and the reader. */
template <typename Archive, typename Capture>
void VisitFields(Archive& archive, Capture& capture, int64_t version) {
  archive.Scalar("time", capture.time);
  archive.Scalar("status", capture.status);

  auto& config = capture.config;
  archive.Vector("task_weights", config.taskWeights);
  archive.Vector("secondary_weights", config.secondaryWeights);
  archive.Vector("acceleration_weights", config.accelerationWeights);
  archive.Vector("effort_weights", config.effortWeights);
  archive.Vector("effort_smoothing_weights", config.effortSmoothingWeights);
  archive.Vector("effort_lower", config.effortLower);
  archive.Vector("effort_upper", config.effortUpper);
  archive.Vector("velocity_lower", config.velocityLower);
  archive.Vector("velocity_upper", config.velocityUpper);
  archive.Vector("position_margin", config.positionMargin);
  archive.Vector("velocity_margin", config.velocityMargin);
  archive.Scalar("position_preview", config.positionPreview);
  if (version >= 2) {
    archive.Scalar("velocity_horizon", config.velocityHorizon);
  }
  if (version >= 4) {
    archive.Scalar("active_set_solver", config.activeSetSolver);
  }
  archive.Scalar("eps_abs", config.solver.epsAbs);
  archive.Scalar("eps_rel", config.solver.epsRel);
  archive.Scalar("rho", config.solver.rho);
  archive.Scalar("max_iterations", config.solver.maxIterations);
  archive.Scalar("adaptive_rho", config.solver.adaptiveRho);
  archive.Scalar("inaccurate_residual_tolerance", config.solver.inaccurateResidualTolerance);
  archive.Scalar("constraint_violation_tolerance", config.solver.constraintViolationTolerance);

  auto& input = capture.input;
  archive.Vector("q", input.q);
  archive.Vector("dq", input.dq);
  archive.Vector("position_lower", input.positionLower);
  archive.Vector("position_upper", input.positionUpper);
  if (version >= 3) {
    archive.Vector("input_velocity_lower", input.velocityLower);
    archive.Vector("input_velocity_upper", input.velocityUpper);
  }
  archive.Matrix("mass_matrix", input.massMatrix);
  archive.Matrix("jacobian", input.jacobian);
  archive.Vector("desired_task_acceleration", input.desiredTaskAcceleration);
  archive.Vector("jacobian_bias", input.jacobianBias);
  archive.Matrix("secondary_matrix", input.secondaryMatrix);
  archive.Vector("secondary_target", input.secondaryTarget);
  archive.Vector("bias_effort", input.biasEffort);
  archive.Vector("actuator_effort", input.actuatorEffort);
  archive.Scalar("dt", input.dt);
  archive.Scalar("has_previous_effort", input.hasPreviousEffort);
  archive.Vector("previous_effort", input.previousEffort);
  archive.Scalar("limit_effort_change", input.limitEffortChange);
  archive.Vector("max_effort_change", input.maxEffortChange);

  archive.Vector("warm_primal", capture.warmStart.primal);
  archive.Vector("warm_dual", capture.warmStart.dual);
  archive.Scalar("warm_rho", capture.warmStart.rho);
  archive.Vector("warm_primal_scaling", capture.warmStart.primalScaling);
  archive.Scalar("warm_cost_scaling", capture.warmStart.costScaling);

  auto& output = capture.output;
  archive.Vector("output_acceleration", output.acceleration);
  archive.Vector("output_effort", output.effort);
  archive.Scalar("quality", output.diagnostics.quality);
  archive.Scalar("iterations", output.diagnostics.iterations);
  archive.Scalar("primal_residual", output.diagnostics.primalResidual);
  archive.Scalar("dual_residual", output.diagnostics.dualResidual);
}

} // namespace

QpCapture::QpCapture(QpDimensions dimensions)
    : config(dimensions), input(dimensions), warmStart(dimensions), output(dimensions) {}

std::string SerializeQpCapture(QpCapture const& capture) {
  std::string record(kQpCaptureMagic);
  Writer writer{record};
  writer.Integer(kFormatVersion);
  writer.Integer(capture.config.dimensions.jointCount);
  writer.Integer(capture.config.dimensions.taskDimension);
  VisitFields(writer, capture, kFormatVersion);
  writer.Token("end");
  return record;
}

std::optional<QpCapture> DeserializeQpCapture(std::string_view record, std::string& error) {
  error.clear();
  Reader reader{record, error};
  reader.Expect(kQpCaptureMagic);
  int64_t const version = reader.Integer("version");
  if (reader.Ok() && (version < 1 || version > kFormatVersion)) {
    reader.Fail("unsupported capture version " + std::to_string(version));
  }
  int64_t const joints = reader.Integer("joint count");
  int64_t const task = reader.Integer("task dimension");
  if (reader.Ok() && (joints <= 0 || joints > kMaxDimension || task <= 0 || task > kMaxDimension)) {
    reader.Fail("dimensions are out of range");
  }
  if (!reader.Ok()) {
    return std::nullopt;
  }
  QpDimensions const dimensions{
      .jointCount = static_cast<int32_t>(joints), .taskDimension = static_cast<int32_t>(task)};
  QpCapture capture{dimensions};
  capture.config.activeSetSolver = version >= 4;
  VisitFields(reader, capture, version);
  reader.Expect("end");
  if (!reader.Ok()) {
    return std::nullopt;
  }
  return capture;
}

bool ReproducesQpCapture(QpCapture const& capture, Status status, QpOutput const& output) {
  // A non-finite residual is itself a recorded outcome, so NaN matches NaN.
  auto same = [](double left, double right) {
    return left == right || (std::isnan(left) && std::isnan(right));
  };
  QpDiagnostics const& recorded = capture.output.diagnostics;
  QpDiagnostics const& replayed = output.diagnostics;
  bool const sameSolve = status == capture.status && replayed.quality == recorded.quality &&
      replayed.iterations == recorded.iterations &&
      same(replayed.primalResidual, recorded.primalResidual) &&
      same(replayed.dualResidual, recorded.dualResidual);
  return sameSolve &&
      (status != Status::Ok ||
       (output.acceleration == capture.output.acceleration &&
        output.effort == capture.output.effort));
}

Status ReplayQpCapture(QpCapture const& capture, QpOutput& output) {
  AccelerationQp qp;
  if (Status const status = qp.Configure(capture.config); status != Status::Ok) {
    return status;
  }
  if (Status const status = qp.SetWarmStart(capture.warmStart); status != Status::Ok) {
    return status;
  }
  output = QpOutput{capture.config.dimensions};
  return qp.Step(capture.input, output);
}

} // namespace superdex::control
