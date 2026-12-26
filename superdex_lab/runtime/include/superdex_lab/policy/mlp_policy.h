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

#pragma once

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace superdex::lab {

/// What an observation feature reads in its lab.
struct FeatureReading {
  /// The feature, without the robot's slot and with a task object as "object", then the options
  /// that change its values: "goal.seen_twist", "object.linear_velocity_from_base scale=0.2".
  std::string feature;
  /// Where it comes from: the kind of the command or event that writes it, e.g. "true_cube_state",
  /// or the share of the joints' range that the soft limits keep, "soft limits 0.9"; else empty.
  std::string source;
  /// The past values it holds, the newest included.
  int history = 1;
};

/// A feature in a policy's input or output vector.
struct PolicyFeature {
  std::string name;
  int width = 0;
  /// The options its env's feature took that change what it reads under its name
  /// (Features::signatures); absent or empty for none.
  std::string signature;
  /// What it read in training; unset in a file that does not say, which no check then compares.
  std::optional<FeatureReading> reading{};
};

/// A policy file's `layerNorm`.
struct LayerNormSpec {
  std::vector<float> weight;
  std::vector<float> bias;
  float eps = 1e-5f;
};

/// A policy file's dense layer (`weight` has one row per output), or a LayerNorm when `layerNorm`
/// is set.
struct SimpleLayer {
  std::vector<std::vector<float>> weight;
  std::vector<float> bias;
  std::string activation = "identity";
  std::optional<LayerNormSpec> layerNorm;
};

/// A policy file's layer: a simple layer, or a residual block when `residual` is not empty.
struct Layer : SimpleLayer {
  std::vector<SimpleLayer> residual;
};

/// Input normalization (`mean`, `std`, and optional `clip > 0` bound).
struct ObsNorm {
  std::vector<float> mean;
  std::vector<float> deviation;
  float clip = 0.0f;
};

/// A policy file's input group.
struct InputGroup {
  int width = 0;
  ObsNorm obsNorm;
  float scale = 1.0f;
  std::vector<Layer> layers;
};

/// A policy file's `action`.
struct ActionMap {
  std::vector<float> scale;
  std::vector<float> offset;
  std::string squash = "none";
};

/// A policy file's `std`.
struct StdSpec {
  std::string kind;
  float min = 0.0f;
  float max = 0.0f;
};

/// A policy file's contents, by its keys (see MlpPolicy); `deviation` is its `std`.
struct PolicyFile {
  std::vector<PolicyFeature> inputs;
  std::vector<PolicyFeature> outputs;
  ObsNorm obsNorm;
  std::vector<InputGroup> groups;
  std::vector<Layer> layers;
  ActionMap action;
  std::optional<StdSpec> deviation;
};

/// An MLP policy loaded from a `.superdex_policy` file, a JSON object with these keys:
/// - `inputs`, `outputs`: the observation's and the action's features, each {"name", "width"},
///   an input with its feature's `signature` when it has one (Features::signatures) and, optional,
///   its `reading`, {"feature", "source", "history"} (FeatureReading).
/// - `obsNorm` (optional): `mean`, `std`, and optional `clip > 0` bound for `(obs - mean) / std`.
/// - `groups` (optional): consecutive slices of that input, in order, each a `width`, an `obsNorm`
///   (optional, over the slice), a `scale` (default 1) and `layers` (optional): a slice is
///   normalized, multiplied by its scale and passed through its layers, and the groups' outputs,
///   concatenated in order, are the input of `layers`. Without groups, the whole input is.
/// - `layers`: each a dense layer, a `weight` (one row per output), a `bias` and an `activation`:
///   identity (the default), relu, elu, silu or tanh; or {"layerNorm": {"weight", "bias", "eps"}},
///   a LayerNorm (biased variance, eps default 1e-5) and then a weight and bias per value; or
///   {"residual": [layers]}, x plus its dense and LayerNorm layers of x, which end at x's width.
/// - `action` (optional): per-dimension `scale` and `offset` (default 1 and 0), and `squash`, none
///   (the default) or tanh.
/// - `std` (optional, a sampling policy): the last layer outputs a mean and then a raw value per
///   action dimension, which `kind` turns into a standard deviation: clampedStd takes
///   clamp(raw, min, max); tanhLogStd takes exp(min + (max - min) (tanh(raw) + 1) / 2).
///
/// The action is offset + scale * squash(u), with u the mean, or the mean + std * noise for a
/// sample. Unknown keys are refused. Everything is computed in float32.
///
/// `Infer` and `Sample` are const and reentrant; one instance can be shared by every worker.
class MlpPolicy {
 public:
  /// Loads the policy file at `path`. Returns nullptr and sets `error`, naming the path, on
  /// failure.
  static std::unique_ptr<MlpPolicy> Load(std::string const& path, std::string& error);
  /// Loads a policy from the text of a policy file. Returns nullptr and sets `error` on failure.
  static std::unique_ptr<MlpPolicy> Parse(std::string const& json, std::string& error);
  /// Makes the policy of a policy file's contents, as Parse of that file would. Returns nullptr
  /// and sets `error` on failure.
  static std::unique_ptr<MlpPolicy> Make(PolicyFile loaded, std::string& error);
  ~MlpPolicy();
  MlpPolicy(MlpPolicy const&) = delete;
  MlpPolicy& operator=(MlpPolicy const&) = delete;
  MlpPolicy(MlpPolicy&&) = delete;
  MlpPolicy& operator=(MlpPolicy&&) = delete;

  [[nodiscard]] int InputDim() const;
  [[nodiscard]] int OutputDim() const;
  [[nodiscard]] std::vector<PolicyFeature> const& InputFeatures() const;
  [[nodiscard]] std::vector<PolicyFeature> const& OutputFeatures() const;

  /// Whether the policy has a `std` and can Sample.
  [[nodiscard]] bool IsStochastic() const;

  /// Writes the deterministic action for one observation (InputDim() values) to `action`
  /// (OutputDim() values). `scratch` is resized as needed and can be reused across calls. Sets
  /// `error`, writing nothing, when a buffer has another size.
  void Infer(
      mochi::Span<float const> obs,
      mochi::Span<float> action,
      std::vector<float>& scratch,
      mochi::Error& error) const;

  /// For one observation, writes the deterministic action to `mode` and the action for standard
  /// normal `noise` to `sample` (OutputDim() values each). Sets `error`, writing nothing, when the
  /// policy is not IsStochastic() or a buffer has another size.
  void Sample(
      mochi::Span<float const> obs,
      mochi::Span<float const> noise,
      mochi::Span<float> mode,
      mochi::Span<float> sample,
      std::vector<float>& scratch,
      mochi::Error& error) const;

 private:
  /* The network and the action rule, kept out of this header: Mochi's MLP is C++20 and this
     header is C++17. */
  struct Network;

  MlpPolicy(
      std::unique_ptr<Network const> network,
      std::vector<PolicyFeature> inputs,
      std::vector<PolicyFeature> outputs);

  /* The mode for `obs`, and with `noise` the sample, on buffers the public forms checked. */
  void Act(
      float const* obs,
      float const* noise,
      float* mode,
      float* sample,
      std::vector<float>& scratch) const;

  std::unique_ptr<Network const> _network;
  std::vector<PolicyFeature> _inputs;
  std::vector<PolicyFeature> _outputs;
};

} // namespace superdex::lab
