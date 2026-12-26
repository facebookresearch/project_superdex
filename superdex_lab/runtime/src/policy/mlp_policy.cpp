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

#include <superdex_lab/policy/mlp_policy.h>

#include <mochi_core/ai/mlp.h>
#include <mochi_core/utils/reflection.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>

MOCHI_STRUCT_BEGIN_EX(superdex::lab::FeatureReading)
MOCHI_FIELD(feature)
MOCHI_FIELD(source)
MOCHI_FIELD(history)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::PolicyFeature)
MOCHI_FIELD(name)
MOCHI_FIELD(width)
MOCHI_FIELD(signature)
MOCHI_FIELD(reading)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::LayerNormSpec)
MOCHI_FIELD(weight)
MOCHI_FIELD(bias)
MOCHI_FIELD(eps)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::SimpleLayer)
MOCHI_FIELD(weight)
MOCHI_FIELD(bias)
MOCHI_FIELD(activation)
MOCHI_FIELD(layerNorm)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::Layer)
MOCHI_BASE_CLASS(superdex::lab::SimpleLayer)
MOCHI_FIELD(residual)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::ObsNorm)
MOCHI_FIELD(mean)
MOCHI_FIELD_NAME(deviation, "std")
MOCHI_FIELD(clip)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::InputGroup)
MOCHI_FIELD(width)
MOCHI_FIELD(obsNorm)
MOCHI_FIELD(scale)
MOCHI_FIELD(layers)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::ActionMap)
MOCHI_FIELD(scale)
MOCHI_FIELD(offset)
MOCHI_FIELD(squash)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::StdSpec)
MOCHI_FIELD(kind)
MOCHI_FIELD(min)
MOCHI_FIELD(max)
MOCHI_STRUCT_END_EX()

MOCHI_STRUCT_BEGIN_EX(superdex::lab::PolicyFile)
MOCHI_FIELD(inputs)
MOCHI_FIELD(outputs)
MOCHI_FIELD(obsNorm)
MOCHI_FIELD(groups)
MOCHI_FIELD(layers)
MOCHI_FIELD(action)
MOCHI_FIELD_NAME(deviation, "std")
MOCHI_STRUCT_END_EX()

namespace superdex::lab {

namespace {

enum class StdKind { None, Clamped, TanhLog };

enum class OpKind { Dense, LayerNorm, Residual };

/* A layer as the network runs it: dense, a LayerNorm with its weight (`gain`) and bias (`shift`),
   or x plus its `inner` layers of x. */
struct Op {
  OpKind kind = OpKind::Dense;
  int outputDim = 0;
  mochi::ai::MlpLayer<float> dense{};
  std::vector<float> gain{};
  std::vector<float> shift{};
  double eps = 0.0;
  std::vector<Op> inner{};
};

/* An input group as the network runs it; without `mean` it is not normalized. */
struct Group {
  int width = 0;
  std::vector<float> mean{};
  std::vector<float> deviation{};
  float clip = 0.0f;
  float scale = 1.0f;
  std::vector<Op> layers{};
  int outputDim = 0;
};

/* The work buffers of a forward pass: layers alternate between `a` and `b`, and a residual
   block keeps its input in `skip`. */
struct Buffers {
  float* a = nullptr;
  float* b = nullptr;
  float* skip = nullptr;
};

bool AllFinite(std::vector<float> const& values) {
  return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

int Width(std::vector<PolicyFeature> const& features) {
  int64_t total = 0;
  for (PolicyFeature const& feature : features) {
    total += feature.width;
  }
  return total > std::numeric_limits<int>::max() ? -1 : static_cast<int>(total);
}

/* Whether `norm` holds a finite mean, a positive, finite std for each of `width` inputs, and a
   finite non-negative clip (0 disables clamping). */
bool ValidNorm(ObsNorm const& norm, int width) {
  return static_cast<int>(norm.mean.size()) == width &&
      static_cast<int>(norm.deviation.size()) == width && AllFinite(norm.mean) &&
      AllFinite(norm.deviation) &&
      std::all_of(norm.deviation.begin(), norm.deviation.end(), [](float s) { return s > 0.0f; }) &&
      std::isfinite(norm.clip) && norm.clip >= 0.0f;
}

std::optional<mochi::ai::details::AnyActivation<float>> Activation(std::string const& name) {
  if (name == "identity") {
    return mochi::ai::IdentityActivation<float>{};
  }
  if (name == "relu") {
    return mochi::ai::ReLUActivation<float>{};
  }
  if (name == "elu") {
    return mochi::ai::ELUActivation<float>{};
  }
  if (name == "silu") {
    return mochi::ai::SiLUActivation<float>{};
  }
  if (name == "tanh") {
    return mochi::ai::TanhActivation<float>{};
  }
  return std::nullopt;
}

/* The number of values `layer` reads. */
int InputWidth(Layer const& layer) {
  SimpleLayer const& first = layer.residual.empty() ? layer : layer.residual.front();
  if (first.layerNorm) {
    return static_cast<int>(first.layerNorm->weight.size());
  }
  return first.weight.empty() ? 0 : static_cast<int>(first.weight.front().size());
}

/* The op of a dense or LayerNorm `layer` reading `dim` values; nullopt after setting `error`,
   which starts with `at`. */
std::optional<Op>
MakeSimpleOp(SimpleLayer const& layer, int dim, std::string const& at, std::string& error) {
  if (layer.layerNorm) {
    LayerNormSpec const& norm = *layer.layerNorm;
    if (!layer.weight.empty() || !layer.bias.empty() || layer.activation != "identity" ||
        static_cast<int>(norm.weight.size()) != dim || static_cast<int>(norm.bias.size()) != dim ||
        !AllFinite(norm.weight) || !AllFinite(norm.bias) || !std::isfinite(norm.eps) ||
        !(norm.eps > 0.0f)) {
      error = at +
          "a layerNorm needs a finite weight and bias per value of the previous layer's outputs, "
          "eps > 0, and no dense weight, bias or activation";
      return std::nullopt;
    }
    return Op{
        .kind = OpKind::LayerNorm,
        .outputDim = dim,
        .gain = norm.weight,
        .shift = norm.bias,
        .eps = norm.eps};
  }
  auto const rows = static_cast<int>(layer.weight.size());
  auto const cols = rows == 0 ? 0 : static_cast<int>(layer.weight[0].size());
  bool const rectangular =
      std::all_of(layer.weight.begin(), layer.weight.end(), [cols](auto const& row) {
        return static_cast<int>(row.size()) == cols && AllFinite(row);
      });
  if (cols == 0 || !rectangular || static_cast<int>(layer.bias.size()) != rows || cols != dim ||
      !AllFinite(layer.bias)) {
    error = at +
        "the weight must be finite rows of the previous layer's outputs, with a finite bias per row";
    return std::nullopt;
  }
  std::optional<mochi::ai::details::AnyActivation<float>> const activation =
      Activation(layer.activation);
  if (!activation) {
    error = at + "unknown activation '" + layer.activation + "'";
    return std::nullopt;
  }
  std::vector<float> flat;
  flat.reserve(static_cast<std::size_t>(rows) * cols);
  for (std::vector<float> const& row : layer.weight) {
    flat.insert(flat.end(), row.begin(), row.end());
  }
  mochi::Matrix<float> weight(mochi::RowMatrixView<float const>(flat.data(), rows, cols));
  mochi::ColumnVector<float> bias(mochi::ColumnVectorView<float const>(layer.bias.data(), rows));
  return Op{
      .kind = OpKind::Dense,
      .outputDim = rows,
      .dense = mochi::ai::MlpLayer<float>(std::move(weight), std::move(bias), *activation)};
}

/* Appends `layers`, named `at`, to `ops` as ops reading `dim` values, and sets `dim` to their
   outputs; false after setting `error`. */
bool MakeOps(
    std::vector<Layer> const& layers,
    std::string const& at,
    int& dim,
    std::vector<Op>& ops,
    std::string& error) {
  for (std::size_t i = 0; i < layers.size(); ++i) {
    Layer const& layer = layers[i];
    std::string const name = at + "[" + std::to_string(i) + "]";
    if (layer.residual.empty()) {
      std::optional<Op> op = MakeSimpleOp(layer, dim, name + ": ", error);
      if (!op) {
        return false;
      }
      dim = op->outputDim;
      ops.push_back(std::move(*op));
      continue;
    }
    if (!layer.weight.empty() || !layer.bias.empty() || layer.layerNorm ||
        layer.activation != "identity") {
      error = name + ": a residual block has no weight, bias, activation or layerNorm of its own";
      return false;
    }
    Op block{.kind = OpKind::Residual, .outputDim = dim};
    int width = dim;
    for (std::size_t j = 0; j < layer.residual.size(); ++j) {
      std::optional<Op> op = MakeSimpleOp(
          layer.residual[j], width, name + ".residual[" + std::to_string(j) + "]: ", error);
      if (!op) {
        return false;
      }
      width = op->outputDim;
      block.inner.push_back(std::move(*op));
    }
    if (width != dim) {
      error = name + ": a residual block's layers must end at its input's width";
      return false;
    }
    ops.push_back(std::move(block));
  }
  return true;
}

/* Appends the file's groups to `groups` as the network runs them; false after setting `error`. */
bool MakeGroups(
    std::vector<InputGroup> const& file,
    std::vector<Group>& groups,
    std::string& error) {
  for (std::size_t i = 0; i < file.size(); ++i) {
    InputGroup const& spec = file[i];
    std::string const at = "groups[" + std::to_string(i) + "]";
    bool const normalized = !spec.obsNorm.mean.empty() || !spec.obsNorm.deviation.empty();
    if (spec.width <= 0 || !std::isfinite(spec.scale) || !std::isfinite(spec.obsNorm.clip) ||
        spec.obsNorm.clip < 0.0f || (normalized && !ValidNorm(spec.obsNorm, spec.width))) {
      error = at +
          ": a group needs a positive width, a finite scale, and an obsNorm (if any) of a finite "
          "mean, a positive, finite std per input, and a finite non-negative clip";
      return false;
    }
    Group group{
        .width = spec.width,
        .mean = spec.obsNorm.mean,
        .deviation = spec.obsNorm.deviation,
        .clip = spec.obsNorm.clip,
        .scale = spec.scale};
    int dim = spec.width;
    if (!MakeOps(spec.layers, at + ".layers", dim, group.layers, error)) {
      return false;
    }
    group.outputDim = dim;
    groups.push_back(std::move(group));
  }
  return true;
}

/* The widest output of `ops` and their inner layers. */
int MaxWidth(std::vector<Op> const& ops) {
  int width = 0;
  for (Op const& op : ops) {
    width = std::max({width, op.outputDim, MaxWidth(op.inner)});
  }
  return width;
}

float const* Run(std::vector<Op> const& ops, float const* x, int dim, Buffers const& buffers);

void LayerNorm(Op const& op, float const* x, int dim, float* out) {
  double sum = 0.0;
  for (int i = 0; i < dim; ++i) {
    sum += x[i];
  }
  double const mean = sum / dim;
  double squares = 0.0;
  for (int i = 0; i < dim; ++i) {
    double const d = x[i] - mean;
    squares += d * d;
  }
  double const inverse = 1.0 / std::sqrt(squares / dim + op.eps);
  for (int i = 0; i < dim; ++i) {
    out[i] = static_cast<float>((x[i] - mean) * inverse * op.gain[i] + op.shift[i]);
  }
}

/* Writes `op` of `x` (`dim` values) to `out`, which is not `x`. */
void Apply(Op const& op, float const* x, int dim, float* out, Buffers const& buffers) {
  switch (op.kind) {
    case OpKind::Dense:
      op.dense.Forward(
          mochi::MatrixView<float const>(x, dim, 1),
          mochi::MatrixView<float>(out, op.outputDim, 1));
      return;
    case OpKind::LayerNorm:
      LayerNorm(op, x, dim, out);
      return;
    case OpKind::Residual: {
      std::copy_n(x, dim, buffers.skip);
      float const* const inner = Run(op.inner, buffers.skip, dim, buffers);
      for (int i = 0; i < dim; ++i) {
        out[i] = buffers.skip[i] + inner[i];
      }
      return;
    }
  }
}

/* `ops` of `x` (`dim` values): `x` itself without ops, else their output in `buffers.a` or
   `buffers.b`. */
float const* Run(std::vector<Op> const& ops, float const* x, int dim, Buffers const& buffers) {
  for (Op const& op : ops) {
    float* const out = x == buffers.a ? buffers.b : buffers.a;
    Apply(op, x, dim, out, buffers);
    x = out;
    dim = op.outputDim;
  }
  return x;
}

} // namespace

struct MlpPolicy::Network {
  std::vector<Group> groups;
  std::vector<Op> layers;
  int inputDim = 0;
  int outputs = 0;
  int concatDim = 0;
  int groupWidth = 0;
  int width = 0;
  std::vector<float> obsMean{};
  std::vector<float> obsStd{};
  float obsClip = 0.0f;
  std::vector<float> scale{};
  std::vector<float> offset{};
  bool tanh = false;
  StdKind stdKind = StdKind::None;
  float stdMin = 0.0f;
  float stdMax = 0.0f;
};

std::unique_ptr<MlpPolicy> MlpPolicy::Load(std::string const& path, std::string& error) {
  std::ifstream file{path, std::ios::binary};
  if (!file) {
    error = "cannot read '" + path + "'";
    return nullptr;
  }
  std::string const text{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
  std::unique_ptr<MlpPolicy> policy = Parse(text, error);
  if (!policy) {
    error = "'" + path + "': " + error;
  }
  return policy;
}

std::unique_ptr<MlpPolicy> MlpPolicy::Parse(std::string const& json, std::string& error) {
  picojson::value root;
  std::string parseError;
  picojson::parse(root, json.begin(), json.end(), &parseError);
  if (!parseError.empty() || !root.is<picojson::object>()) {
    error = "not a JSON object: " + parseError;
    return nullptr;
  }
  // Simple Reflection counts an unknown key or a value of the wrong type as an issue.
  PolicyFile loaded;
  SReflect::IssueList issues;
  try {
    SReflect::FromJsonString(loaded, json, SReflect::DeserializeFlags::Default, &issues);
  } catch (std::exception const& e) {
    error = std::string{"a value does not fit the policy's fields: "} + e.what();
    return nullptr;
  }
  if (!issues.empty()) {
    error = std::to_string(issues.size()) + " values do not fit the policy's fields";
    return nullptr;
  }
  return Make(std::move(loaded), error);
}

std::unique_ptr<MlpPolicy> MlpPolicy::Make(PolicyFile loaded, std::string& error) {
  auto network = std::make_unique<Network>();
  if (!MakeGroups(loaded.groups, network->groups, error)) {
    return nullptr;
  }
  if (loaded.layers.empty()) {
    error = "the network has no layers";
    return nullptr;
  }
  if (network->groups.empty()) {
    int const width = InputWidth(loaded.layers.front());
    network->groups.push_back(Group{.width = width, .outputDim = width});
  }
  for (Group const& group : network->groups) {
    network->inputDim += group.width;
    network->concatDim += group.outputDim;
    network->groupWidth = std::max(network->groupWidth, group.width);
    network->width = std::max(network->width, MaxWidth(group.layers));
  }
  network->outputs = network->concatDim;
  if (!MakeOps(loaded.layers, "layers", network->outputs, network->layers, error)) {
    return nullptr;
  }
  network->width = std::max(network->width, MaxWidth(network->layers));
  int const inputDim = network->inputDim;
  int const outputs = network->outputs;
  bool const stochastic = loaded.deviation.has_value();
  int const actionDim = stochastic ? outputs / 2 : outputs;
  bool const positive = [&] {
    for (auto const* features : {&loaded.inputs, &loaded.outputs}) {
      for (PolicyFeature const& feature : *features) {
        if (feature.width <= 0) {
          return false;
        }
      }
    }
    return true;
  }();
  if (loaded.inputs.empty() || loaded.outputs.empty() || !positive ||
      Width(loaded.inputs) != inputDim || Width(loaded.outputs) != actionDim ||
      (stochastic && outputs != 2 * actionDim)) {
    error =
        "the inputs' and outputs' positive widths must add up to the network's inputs and "
        "actions (half its outputs with a std)";
    return nullptr;
  }

  ObsNorm const& norm = loaded.obsNorm;
  if (!std::isfinite(norm.clip) || norm.clip < 0.0f) {
    error = "obsNorm clip must be finite and non-negative";
    return nullptr;
  }
  if (!norm.mean.empty() || !norm.deviation.empty()) {
    if (!ValidNorm(norm, inputDim)) {
      error = "obsNorm needs a finite mean and a positive, finite std per input";
      return nullptr;
    }
    network->obsMean = norm.mean;
    network->obsStd = norm.deviation;
  } else {
    network->obsMean.assign(inputDim, 0.0f);
    network->obsStd.assign(inputDim, 1.0f);
  }
  network->obsClip = norm.clip;

  ActionMap const& action = loaded.action;
  network->scale = action.scale.empty() ? std::vector<float>(actionDim, 1.0f) : action.scale;
  network->offset = action.offset.empty() ? std::vector<float>(actionDim, 0.0f) : action.offset;
  if (static_cast<int>(network->scale.size()) != actionDim ||
      static_cast<int>(network->offset.size()) != actionDim || !AllFinite(network->scale) ||
      !AllFinite(network->offset) || (action.squash != "none" && action.squash != "tanh")) {
    error = "action needs a finite scale and offset per action, and a squash of none or tanh";
    return nullptr;
  }
  network->tanh = action.squash == "tanh";

  if (stochastic) {
    StdSpec const& spec = *loaded.deviation;
    network->stdKind = spec.kind == "clampedStd" ? StdKind::Clamped
        : spec.kind == "tanhLogStd"              ? StdKind::TanhLog
                                                 : StdKind::None;
    if (network->stdKind == StdKind::None || !std::isfinite(spec.min) || !std::isfinite(spec.max) ||
        spec.min > spec.max || (network->stdKind == StdKind::Clamped && !(spec.min > 0.0f))) {
      error =
          "std needs a kind of clampedStd or tanhLogStd and finite min <= max (min > 0 for "
          "clampedStd)";
      return nullptr;
    }
    network->stdMin = spec.min;
    network->stdMax = spec.max;
  }
  return std::unique_ptr<MlpPolicy>(
      new MlpPolicy(std::move(network), std::move(loaded.inputs), std::move(loaded.outputs)));
}

MlpPolicy::~MlpPolicy() = default;

MlpPolicy::MlpPolicy(
    std::unique_ptr<Network const> network,
    std::vector<PolicyFeature> inputs,
    std::vector<PolicyFeature> outputs)
    : _network(std::move(network)), _inputs(std::move(inputs)), _outputs(std::move(outputs)) {}

int MlpPolicy::InputDim() const {
  return _network->inputDim;
}

int MlpPolicy::OutputDim() const {
  return static_cast<int>(_network->scale.size());
}

bool MlpPolicy::IsStochastic() const {
  return _network->stdKind != StdKind::None;
}

std::vector<PolicyFeature> const& MlpPolicy::InputFeatures() const {
  return _inputs;
}

std::vector<PolicyFeature> const& MlpPolicy::OutputFeatures() const {
  return _outputs;
}

void MlpPolicy::Infer(
    mochi::Span<float const> obs,
    mochi::Span<float> action,
    std::vector<float>& scratch,
    mochi::Error& error) const {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      obs.size() != static_cast<std::size_t>(InputDim()) ||
          action.size() != static_cast<std::size_t>(OutputDim()),
      error,
      "the observation or action is not the policy's width");
  MOCHI_ERROR_RETURN(error);
  Act(obs.data(), nullptr, action.data(), nullptr, scratch);
}

void MlpPolicy::Sample(
    mochi::Span<float const> obs,
    mochi::Span<float const> noise,
    mochi::Span<float> mode,
    mochi::Span<float> sample,
    std::vector<float>& scratch,
    mochi::Error& error) const {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!IsStochastic(), error, "the policy has no std to sample with");
  auto const out = static_cast<std::size_t>(OutputDim());
  MOCHI_ERROR_IF(
      obs.size() != static_cast<std::size_t>(InputDim()) || noise.size() != out ||
          mode.size() != out || sample.size() != out,
      error,
      "the observation, noise or actions are not the policy's widths");
  MOCHI_ERROR_RETURN(error);
  Act(obs.data(), noise.data(), mode.data(), sample.data(), scratch);
}

void MlpPolicy::Act(
    float const* obs,
    float const* noise,
    float* mode,
    float* sample,
    std::vector<float>& scratch) const {
  Network const& n = *_network;
  scratch.resize(
      static_cast<std::size_t>(n.groupWidth) + static_cast<std::size_t>(n.concatDim) +
      3 * static_cast<std::size_t>(n.width));
  float* const input = scratch.data();
  float* const concat = input + n.groupWidth;
  float* const work = concat + n.concatDim;
  Buffers const buffers{.a = work, .b = work + n.width, .skip = work + 2 * n.width};
  int offset = 0;
  int at = 0;
  for (Group const& group : n.groups) {
    for (int i = 0; i < group.width; ++i) {
      int const k = offset + i;
      float value = (obs[k] - n.obsMean[k]) / n.obsStd[k];
      if (n.obsClip > 0.0f) {
        value = std::clamp(value, -n.obsClip, n.obsClip);
      }
      if (!group.mean.empty()) {
        value = (value - group.mean[i]) / group.deviation[i];
      }
      if (group.clip > 0.0f) {
        value = std::clamp(value, -group.clip, group.clip);
      }
      input[i] = value * group.scale;
    }
    float const* const out = Run(group.layers, input, group.width, buffers);
    std::copy_n(out, group.outputDim, concat + at);
    offset += group.width;
    at += group.outputDim;
  }
  float const* const raw = Run(n.layers, concat, n.concatDim, buffers);
  auto const act = [&n](float u, int i) {
    return n.offset[i] + n.scale[i] * (n.tanh ? std::tanh(u) : u);
  };
  int const dim = OutputDim();
  for (int i = 0; i < dim; ++i) {
    mode[i] = act(raw[i], i);
  }
  if (noise == nullptr) {
    return;
  }
  for (int i = 0; i < dim; ++i) {
    float const value = raw[dim + i];
    float const sigma = n.stdKind == StdKind::Clamped
        ? std::clamp(value, n.stdMin, n.stdMax)
        : std::exp(n.stdMin + 0.5f * (n.stdMax - n.stdMin) * (std::tanh(value) + 1.0f));
    sample[i] = act(raw[i] + sigma * noise[i], i);
  }
}

} // namespace superdex::lab
