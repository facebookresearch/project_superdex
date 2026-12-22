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

#include "policy_files.h"

#include <superdex_lab/policy/mlp_policy.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace superdex::lab;
using superdex::lab::test::Dense;
using superdex::lab::test::Features;
using superdex::lab::test::Floats;
using superdex::lab::test::WritePolicy;
using superdex::lab::test::WriteTempFile;

namespace {

double Activate(std::string const& name, double x) {
  if (name == "relu") {
    return std::max(0.0, x);
  }
  if (name == "elu") {
    return x > 0.0 ? x : std::exp(x) - 1.0;
  }
  if (name == "silu") {
    return x / (1.0 + std::exp(-x));
  }
  if (name == "tanh") {
    return std::tanh(x);
  }
  return x;
}

/* A random policy and its double-precision reference: inputs, then layers of `dims` with
   `activation` between them, normalization, scale and offset. */
struct TestPolicy {
  struct Layer {
    std::vector<float> weight;
    std::vector<float> bias;
    std::string activation;
  };
  std::vector<Layer> layers;
  std::vector<float> mean;
  std::vector<float> deviation;
  std::vector<float> scale;
  std::vector<float> offset;
  std::string squash = "none";
  std::string stdKind;
  float stdMin = 0.0f;
  float stdMax = 0.0f;

  TestPolicy(std::vector<int> const& dims, std::string const& activation) {
    std::mt19937 rng{7};
    std::uniform_real_distribution<float> uniform{-0.8f, 0.8f};
    auto const draw = [&](std::size_t n, float low, float high) {
      std::vector<float> values(n);
      for (float& v : values) {
        v = low + (high - low) * (uniform(rng) + 0.8f) / 1.6f;
      }
      return values;
    };
    for (std::size_t l = 0; l + 1 < dims.size(); ++l) {
      layers.push_back(
          {draw(static_cast<std::size_t>(dims[l]) * dims[l + 1], -0.8f, 0.8f),
           draw(dims[l + 1], -0.3f, 0.3f),
           l + 2 < dims.size() ? activation : "identity"});
    }
    mean = draw(dims.front(), -1.0f, 1.0f);
    deviation = draw(dims.front(), 0.2f, 1.5f);
    // As many as the outputs, of which a stochastic policy uses half.
    scale = draw(dims.back(), 0.5f, 2.0f);
    offset = draw(dims.back(), -0.5f, 0.5f);
  }

  [[nodiscard]] int Actions() const {
    return static_cast<int>(layers.back().bias.size()) / (stdKind.empty() ? 1 : 2);
  }

  [[nodiscard]] picojson::object File() const {
    picojson::array dense;
    for (Layer const& layer : layers) {
      dense.push_back(Dense(layer.weight, layer.bias, layer.activation));
    }
    int const inputs = static_cast<int>(mean.size());
    picojson::object file{
        {"inputs", Features({"a", "b"}, {inputs - 2, 2})},
        {"outputs", Features({"act"}, {Actions()})},
        {"obsNorm",
         picojson::value{picojson::object{{"mean", Floats(mean)}, {"std", Floats(deviation)}}}},
        {"layers", picojson::value{dense}},
        {"action",
         picojson::value{picojson::object{
             {"scale", Floats({scale.begin(), scale.begin() + Actions()})},
             {"offset", Floats({offset.begin(), offset.begin() + Actions()})},
             {"squash", picojson::value{squash}}}}}};
    if (!stdKind.empty()) {
      file["std"] = picojson::value{picojson::object{
          {"kind", picojson::value{stdKind}},
          {"min", picojson::value{static_cast<double>(stdMin)}},
          {"max", picojson::value{static_cast<double>(stdMax)}}}};
    }
    return file;
  }

  /* File()'s contents, as MlpPolicy::Make takes them. */
  [[nodiscard]] PolicyFile Contents() const {
    int const inputs = static_cast<int>(mean.size());
    PolicyFile file{
        .inputs = {{.name = "a", .width = inputs - 2}, {.name = "b", .width = 2}},
        .outputs = {{.name = "act", .width = Actions()}},
        .obsNorm = {.mean = mean, .deviation = deviation},
        .action = {
            .scale = {scale.begin(), scale.begin() + Actions()},
            .offset = {offset.begin(), offset.begin() + Actions()},
            .squash = squash}};
    for (Layer const& layer : layers) {
      std::size_t const cols = layer.weight.size() / layer.bias.size();
      superdex::lab::Layer& dense = file.layers.emplace_back();
      for (std::size_t r = 0; r < layer.bias.size(); ++r) {
        dense.weight.emplace_back(
            layer.weight.begin() + r * cols, layer.weight.begin() + (r + 1) * cols);
      }
      dense.bias = layer.bias;
      dense.activation = layer.activation;
    }
    if (!stdKind.empty()) {
      file.deviation = StdSpec{.kind = stdKind, .min = stdMin, .max = stdMax};
    }
    return file;
  }

  [[nodiscard]] std::unique_ptr<MlpPolicy> Load(std::string const& name) const {
    std::string error;
    std::unique_ptr<MlpPolicy> policy = MlpPolicy::Load(WritePolicy(name, File()), error);
    EXPECT_NE(policy, nullptr) << error;
    return policy;
  }

  /* The reference's mode, or with `noise` its sample. */
  [[nodiscard]] std::vector<double> Act(
      std::vector<float> const& obs,
      std::vector<float> const& noise = {}) const {
    std::vector<double> h(obs.size());
    for (std::size_t i = 0; i < obs.size(); ++i) {
      h[i] = (static_cast<double>(obs[i]) - mean[i]) / deviation[i];
    }
    for (Layer const& layer : layers) {
      std::vector<double> next(layer.bias.size());
      for (std::size_t r = 0; r < next.size(); ++r) {
        double sum = layer.bias[r];
        for (std::size_t c = 0; c < h.size(); ++c) {
          sum += static_cast<double>(layer.weight[r * h.size() + c]) * h[c];
        }
        next[r] = Activate(layer.activation, sum);
      }
      h = std::move(next);
    }
    int const actions = Actions();
    std::vector<double> action(actions);
    for (int i = 0; i < actions; ++i) {
      double u = h[i];
      if (!noise.empty()) {
        double const raw = h[actions + i];
        double const sigma = stdKind == "clampedStd"
            ? std::clamp<double>(raw, stdMin, stdMax)
            : std::exp(stdMin + 0.5 * (stdMax - stdMin) * (std::tanh(raw) + 1.0));
        u += sigma * noise[i];
      }
      action[i] = offset[i] + scale[i] * (squash == "tanh" ? std::tanh(u) : u);
    }
    return action;
  }
};

std::vector<float> Observation(int size, unsigned seed) {
  std::mt19937 rng{seed};
  std::normal_distribution<float> normal{0.0f, 1.5f};
  std::vector<float> obs(size);
  for (float& v : obs) {
    v = normal(rng);
  }
  return obs;
}

void ExpectNear(std::vector<float> const& actual, std::vector<double> const& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-5 * (1.0 + std::abs(expected[i]))) << "action " << i;
  }
}

std::vector<float> Infer(MlpPolicy const& policy, std::vector<float> const& obs) {
  std::vector<float> action(policy.OutputDim());
  std::vector<float> scratch;
  policy.Infer(
      {obs.data(), obs.size()}, {action.data(), action.size()}, scratch, mochi::ErrorAssert{});
  return action;
}

/* The policy's mode and sample for `obs` and `noise`. */
std::pair<std::vector<float>, std::vector<float>>
Sample(MlpPolicy const& policy, std::vector<float> const& obs, std::vector<float> const& noise) {
  std::vector<float> mode(policy.OutputDim());
  std::vector<float> sample(policy.OutputDim());
  std::vector<float> scratch;
  policy.Sample(
      {obs.data(), obs.size()},
      {noise.data(), noise.size()},
      {mode.data(), mode.size()},
      {sample.data(), sample.size()},
      scratch,
      mochi::ErrorAssert{});
  return {mode, sample};
}

} // namespace

TEST(MlpPolicyTest, MatchesADoublePrecisionReference) {
  for (std::string const activation : {"identity", "relu", "elu", "silu", "tanh"}) {
    SCOPED_TRACE(activation);
    TestPolicy const reference{{6, 8, 5, 3}, activation};
    std::unique_ptr<MlpPolicy> const policy = reference.Load("mlp_" + activation);
    ASSERT_NE(policy, nullptr);
    EXPECT_FALSE(policy->IsStochastic());

    for (unsigned seed : {1u, 2u, 3u}) {
      std::vector<float> const obs = Observation(6, seed);
      ExpectNear(Infer(*policy, obs), reference.Act(obs));
    }
  }
}

// A policy made from a file's contents acts as that file's, bit for bit.
TEST(MlpPolicyTest, MakeActsAsTheFileOfTheSameContents) {
  TestPolicy reference{{6, 8, 5, 6}, "elu"};
  reference.stdKind = "clampedStd";
  reference.stdMin = 0.2f;
  reference.stdMax = 0.9f;
  std::string error;
  std::unique_ptr<MlpPolicy> const parsed =
      MlpPolicy::Parse(picojson::value{reference.File()}.serialize(), error);
  ASSERT_NE(parsed, nullptr) << error;
  std::unique_ptr<MlpPolicy> const made = MlpPolicy::Make(reference.Contents(), error);
  ASSERT_NE(made, nullptr) << error;
  for (unsigned seed = 0; seed < 8; ++seed) {
    std::vector<float> const obs = Observation(6, seed);
    std::vector<float> const noise = Observation(3, seed + 100);
    EXPECT_EQ(Sample(*made, obs, noise), Sample(*parsed, obs, noise));
  }
}

TEST(MlpPolicyTest, MakeRefusesContentsTheFileWouldNotLoad) {
  TestPolicy const reference{{4, 3, 2}, "relu"};
  PolicyFile file = reference.Contents();
  file.layers[1].weight[0].pop_back();
  std::string error;
  EXPECT_EQ(MlpPolicy::Make(std::move(file), error), nullptr);
  EXPECT_NE(error.find("layers[1]"), std::string::npos) << error;
}

TEST(MlpPolicyTest, ReadsTheFeatures) {
  std::unique_ptr<MlpPolicy> const policy = TestPolicy{{6, 3}, "identity"}.Load("mlp_features");
  ASSERT_NE(policy, nullptr);

  EXPECT_EQ(policy->InputDim(), 6);
  EXPECT_EQ(policy->OutputDim(), 3);
  ASSERT_EQ(policy->InputFeatures().size(), 2u);
  EXPECT_EQ(policy->InputFeatures()[1].name, "b");
  EXPECT_EQ(policy->InputFeatures()[1].width, 2);
  ASSERT_EQ(policy->OutputFeatures().size(), 1u);
  EXPECT_EQ(policy->OutputFeatures()[0].name, "act");
  EXPECT_EQ(policy->OutputFeatures()[0].width, 3);
}

// The action is offset + scale * tanh(mean).
TEST(MlpPolicyTest, TanhSquashesTheMeanBeforeTheScaleAndOffset) {
  TestPolicy reference{{6, 8, 3}, "silu"};
  reference.squash = "tanh";
  std::unique_ptr<MlpPolicy> const policy = reference.Load("mlp_tanh");
  ASSERT_NE(policy, nullptr);

  std::vector<float> const obs = Observation(6, 4);

  ExpectNear(Infer(*policy, obs), reference.Act(obs));
}

// Without action or obsNorm keys the action is the network's output.
TEST(MlpPolicyTest, ActionAndNormalizationDefaultToTheIdentity) {
  std::string error;
  std::unique_ptr<MlpPolicy> const policy = MlpPolicy::Parse(
      picojson::value{
          picojson::object{
              {"inputs", Features({"x"}, {2})},
              {"outputs", Features({"y"}, {2})},
              {"layers", picojson::value{picojson::array{Dense({0, 2, 3, 0}, {1, 0})}}}}}
          .serialize(),
      error);
  ASSERT_NE(policy, nullptr) << error;

  EXPECT_EQ(Infer(*policy, {5.0f, 7.0f}), (std::vector<float>{15.0f, 15.0f}));
}

// RSL-RL's state-dependent Gaussian (Wuji PPO): the last layer's second half is the std, clamped
// to [min, max]; the mode is the mean.
TEST(MlpPolicyTest, ClampedStdSamplesAroundTheMean) {
  TestPolicy reference{{6, 8, 6}, "elu"};
  reference.stdKind = "clampedStd";
  reference.stdMin = 0.2f;
  reference.stdMax = 0.6f;
  // Raw stds below, inside and above the range.
  reference.layers.back().bias = {0.1f, -0.2f, 0.3f, -20.0f, 0.4f, 20.0f};
  std::unique_ptr<MlpPolicy> const policy = reference.Load("mlp_clamped_std");
  ASSERT_NE(policy, nullptr);
  EXPECT_TRUE(policy->IsStochastic());
  EXPECT_EQ(policy->OutputDim(), 3);
  std::vector<float> const obs = Observation(6, 5);
  std::vector<float> const noise{0.7f, -1.3f, 2.0f};

  auto const [mode, sample] = Sample(*policy, obs, noise);

  ExpectNear(mode, reference.Act(obs));
  ExpectNear(sample, reference.Act(obs, noise));
  EXPECT_EQ(Infer(*policy, obs), mode);
}

// SAC's actor: log std = min + (max - min) (tanh(raw) + 1) / 2, and the noise goes inside the tanh.
TEST(MlpPolicyTest, TanhLogStdSamplesInsideTheSquash) {
  TestPolicy reference{{6, 8, 6}, "silu"};
  reference.squash = "tanh";
  reference.stdKind = "tanhLogStd";
  reference.stdMin = -5.0f;
  reference.stdMax = 1.0f;
  std::unique_ptr<MlpPolicy> const policy = reference.Load("mlp_tanh_log_std");
  ASSERT_NE(policy, nullptr);
  std::vector<float> const obs = Observation(6, 6);
  std::vector<float> const noise{-0.4f, 1.1f, 0.3f};

  auto const [mode, sample] = Sample(*policy, obs, noise);

  ExpectNear(mode, reference.Act(obs));
  ExpectNear(sample, reference.Act(obs, noise));
  EXPECT_EQ(Infer(*policy, obs), mode);
}

// Buffers of another width are refused before anything is written, as is sampling a
// deterministic policy, and a call after an earlier error does nothing.
TEST(MlpPolicyTest, RefusesBuffersOfOtherWidthsAndSamplingWithoutAStd) {
  std::unique_ptr<MlpPolicy> const policy = TestPolicy{{6, 3}, "identity"}.Load("mlp_buffers");
  ASSERT_NE(policy, nullptr);
  std::vector<float> obs(6, 1.0f);
  std::vector<float> scratch;
  std::vector<float> narrow(2, 7.0f);
  std::vector<float> action(3, 7.0f);

  mochi::Error wrongWidth;
  policy->Infer({obs.data(), obs.size()}, {narrow.data(), narrow.size()}, scratch, wrongWidth);
  mochi::Error deterministic;
  policy->Sample(
      {obs.data(), obs.size()},
      {action.data(), action.size()},
      {action.data(), action.size()},
      {action.data(), action.size()},
      scratch,
      deterministic);
  mochi::Error earlier;
  MOCHI_ERROR_SET(earlier, "earlier");
  policy->Infer({obs.data(), obs.size()}, {action.data(), action.size()}, scratch, earlier);

  EXPECT_FALSE(wrongWidth.IsOK());
  EXPECT_FALSE(deterministic.IsOK());
  EXPECT_EQ(narrow, std::vector<float>(2, 7.0f));
  EXPECT_EQ(action, std::vector<float>(3, 7.0f));
}

// Each malformed file is refused with an error that names what is wrong.
TEST(MlpPolicyTest, RefusesMalformedFiles) {
  struct Case {
    std::string name;
    std::function<void(picojson::object&)> edit;
    std::string error;
  };
  auto const layer = [](picojson::object& file) -> picojson::object& {
    return file["layers"].get<picojson::array>()[0].get<picojson::object>();
  };
  std::vector<Case> const cases = {
      {.name = "unknown key",
       .edit = [](picojson::object& f) { f["format"] = picojson::value{"sdx_mlp/1"}; },
       .error = "values do not fit the policy's fields"},
      {.name = "unknown layer key",
       .edit = [&](picojson::object& f) { layer(f)["weights"] = picojson::value{0.0}; },
       .error = "values do not fit the policy's fields"},
      {.name = "wrong type",
       .edit = [&](picojson::object& f) { layer(f)["activation"] = picojson::value{1.0}; },
       .error = "values do not fit the policy's fields"},
      {.name = "no inputs",
       .edit = [](picojson::object& f) { f.erase("inputs"); },
       .error = "inputs"},
      {.name = "widths",
       .edit = [](picojson::object& f) { f["outputs"] = Features({"act"}, {2}); },
       .error = "widths"},
      {.name = "zero width",
       .edit = [](picojson::object& f) { f["inputs"] = Features({"a", "b"}, {6, 0}); },
       .error = "widths"},
      {.name = "ragged weight",
       .edit =
           [&](picojson::object& f) {
             layer(f)["weight"].get<picojson::array>()[1] = Floats({1.0f});
           },
       .error = "layers[0]"},
      {.name = "out of float range",
       .edit =
           [&](picojson::object& f) {
             layer(f)["bias"].get<picojson::array>()[0] = picojson::value{1e39};
           },
       .error = "values do not fit the policy's fields"},
      {.name = "activation",
       .edit = [&](picojson::object& f) { layer(f)["activation"] = picojson::value{"gelu"}; },
       .error = "activation 'gelu'"},
      {.name = "no layers",
       .edit = [](picojson::object& f) { f["layers"] = picojson::value{picojson::array{}}; },
       .error = "no layers"},
      {.name = "norm",
       .edit =
           [](picojson::object& f) {
             f["obsNorm"].get<picojson::object>()["std"] = Floats({1, 1, 1, 1, 1, 0});
           },
       .error = "obsNorm"},
      {.name = "scale",
       .edit =
           [](picojson::object& f) { f["action"].get<picojson::object>()["scale"] = Floats({1}); },
       .error = "scale"},
      {.name = "squash",
       .edit =
           [](picojson::object& f) {
             f["action"].get<picojson::object>()["squash"] = picojson::value{"clip"};
           },
       .error = "squash"},
      {.name = "std outputs",
       .edit =
           [](picojson::object& f) {
             f["std"] = picojson::value{picojson::object{
                 {"kind", picojson::value{"clampedStd"}},
                 {"min", picojson::value{0.1}},
                 {"max", picojson::value{1.0}}}};
           },
       .error = "widths"},
  };
  for (Case const& c : cases) {
    SCOPED_TRACE(c.name);
    picojson::object file = TestPolicy{{6, 3}, "identity"}.File();
    c.edit(file);
    std::string error;

    std::unique_ptr<MlpPolicy> const policy =
        MlpPolicy::Parse(picojson::value{file}.serialize(), error);

    EXPECT_EQ(policy, nullptr);
    EXPECT_NE(error.find(c.error), std::string::npos) << error;
  }
}

TEST(MlpPolicyTest, RefusesABadStd) {
  std::vector<std::pair<std::string, std::pair<float, float>>> const cases = {
      {"logStd", {0.1f, 1.0f}}, {"clampedStd", {0.0f, 1.0f}}, {"tanhLogStd", {1.0f, -1.0f}}};
  for (auto const& [kind, range] : cases) {
    SCOPED_TRACE(kind);
    TestPolicy reference{{6, 6}, "identity"};
    reference.stdKind = kind;
    reference.stdMin = range.first;
    reference.stdMax = range.second;
    std::string error;

    std::unique_ptr<MlpPolicy> const policy =
        MlpPolicy::Parse(picojson::value{reference.File()}.serialize(), error);

    EXPECT_EQ(policy, nullptr);
    EXPECT_NE(error.find("std needs"), std::string::npos) << error;
  }
}

TEST(MlpPolicyTest, ErrorsNameTheFile) {
  std::string const path = WriteTempFile("mlp_not_json.superdex_policy", "{\"layers\": [");
  std::string missing;
  std::string malformed;

  EXPECT_EQ(MlpPolicy::Load("/nonexistent/policy.superdex_policy", missing), nullptr);
  EXPECT_EQ(MlpPolicy::Load(path, malformed), nullptr);

  EXPECT_NE(missing.find("/nonexistent/policy.superdex_policy"), std::string::npos) << missing;
  EXPECT_NE(malformed.find(path), std::string::npos) << malformed;
}

namespace {

/* A layer of a graph policy, as a policy file holds it and in double precision. */
struct GraphLayer {
  std::string kind; // dense, layerNorm or residual
  std::vector<float> weight;
  std::vector<float> bias;
  std::string activation = "identity";
  float eps = 1e-5f;
  std::vector<GraphLayer> inner;

  [[nodiscard]] picojson::value File() const {
    if (kind == "dense") {
      return Dense(weight, bias, activation);
    }
    if (kind == "layerNorm") {
      return picojson::value{picojson::object{
          {"layerNorm",
           picojson::value{picojson::object{
               {"weight", Floats(weight)},
               {"bias", Floats(bias)},
               {"eps", picojson::value{static_cast<double>(eps)}}}}}}};
    }
    picojson::array layers;
    for (GraphLayer const& layer : inner) {
      layers.push_back(layer.File());
    }
    return picojson::value{picojson::object{{"residual", picojson::value{layers}}}};
  }

  [[nodiscard]] std::vector<double> Forward(std::vector<double> const& x) const {
    if (kind == "dense") {
      std::vector<double> y(bias.size());
      for (std::size_t r = 0; r < y.size(); ++r) {
        double sum = bias[r];
        for (std::size_t c = 0; c < x.size(); ++c) {
          sum += static_cast<double>(weight[r * x.size() + c]) * x[c];
        }
        y[r] = Activate(activation, sum);
      }
      return y;
    }
    if (kind == "layerNorm") {
      double mean = 0.0;
      for (double v : x) {
        mean += v / static_cast<double>(x.size());
      }
      double var = 0.0;
      for (double v : x) {
        var += (v - mean) * (v - mean) / static_cast<double>(x.size());
      }
      std::vector<double> y(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] = (x[i] - mean) / std::sqrt(var + eps) * weight[i] + bias[i];
      }
      return y;
    }
    std::vector<double> h = x;
    for (GraphLayer const& layer : inner) {
      h = layer.Forward(h);
    }
    for (std::size_t i = 0; i < h.size(); ++i) {
      h[i] += x[i];
    }
    return h;
  }
};

/* Values drawn uniformly from [low, high). */
std::vector<float> Draw(std::mt19937& rng, std::size_t n, float low, float high) {
  std::uniform_real_distribution<float> uniform{low, high};
  std::vector<float> values(n);
  for (float& v : values) {
    v = uniform(rng);
  }
  return values;
}

GraphLayer RandomDense(std::mt19937& rng, int in, int out, std::string const& activation) {
  float const bound = 1.0f / std::sqrt(static_cast<float>(in));
  return {
      .kind = "dense",
      .weight = Draw(rng, static_cast<std::size_t>(in) * out, -bound, bound),
      .bias = Draw(rng, out, -0.3f, 0.3f),
      .activation = activation};
}

GraphLayer RandomLayerNorm(std::mt19937& rng, int width) {
  return {
      .kind = "layerNorm",
      .weight = Draw(rng, width, 0.5f, 1.5f),
      .bias = Draw(rng, width, -0.3f, 0.3f),
      .eps = 1e-3f};
}

/* A PPO teacher in small: a normalized group with a linear layer and a scaled group with an ELU
   MLP, concatenated into a dense layer, a SimBa block
   (x + dense(silu(dense(LayerNorm(x))))), a LayerNorm and the head, with a scale and offset per
   action. */
struct GraphPolicy {
  std::vector<float> mean;
  std::vector<float> deviation;
  float scale = 10.0f;
  std::vector<GraphLayer> normalized;
  std::vector<GraphLayer> scaled;
  std::vector<GraphLayer> trunk;
  std::vector<float> actionScale;
  std::vector<float> actionOffset;

  static constexpr int kNormalized = 4;
  static constexpr int kScaled = 6;
  static constexpr int kActions = 3;

  GraphPolicy() {
    std::mt19937 rng{11};
    mean = Draw(rng, kNormalized, -1.0f, 1.0f);
    deviation = Draw(rng, kNormalized, 0.2f, 1.5f);
    normalized = {RandomDense(rng, kNormalized, 3, "identity")};
    scaled = {RandomDense(rng, kScaled, 5, "elu"), RandomDense(rng, 5, 4, "elu")};
    trunk = {
        RandomDense(rng, 7, 8, "identity"),
        {.kind = "residual",
         .inner =
             {RandomLayerNorm(rng, 8),
              RandomDense(rng, 8, 16, "silu"),
              RandomDense(rng, 16, 8, "identity")}},
        RandomLayerNorm(rng, 8),
        RandomDense(rng, 8, kActions, "identity")};
    actionScale = Draw(rng, kActions, 0.5f, 2.0f);
    actionOffset = Draw(rng, kActions, -0.5f, 0.5f);
  }

  [[nodiscard]] picojson::object File() const {
    auto const array = [](std::vector<GraphLayer> const& layers) {
      picojson::array out;
      for (GraphLayer const& layer : layers) {
        out.push_back(layer.File());
      }
      return picojson::value{out};
    };
    picojson::array groups{
        picojson::value{picojson::object{
            {"width", picojson::value{static_cast<double>(kNormalized)}},
            {"obsNorm",
             picojson::value{picojson::object{{"mean", Floats(mean)}, {"std", Floats(deviation)}}}},
            {"layers", array(normalized)}}},
        picojson::value{picojson::object{
            {"width", picojson::value{static_cast<double>(kScaled)}},
            {"scale", picojson::value{static_cast<double>(scale)}},
            {"layers", array(scaled)}}}};
    return {
        {"inputs", Features({"state", "points"}, {kNormalized, kScaled})},
        {"outputs", Features({"act"}, {kActions})},
        {"groups", picojson::value{groups}},
        {"layers", array(trunk)},
        {"action",
         picojson::value{
             picojson::object{{"scale", Floats(actionScale)}, {"offset", Floats(actionOffset)}}}}};
  }

  [[nodiscard]] std::vector<double> Act(std::vector<float> const& obs) const {
    std::vector<double> state(kNormalized);
    for (int i = 0; i < kNormalized; ++i) {
      state[i] = (static_cast<double>(obs[i]) - mean[i]) / deviation[i];
    }
    std::vector<double> points(kScaled);
    for (int i = 0; i < kScaled; ++i) {
      points[i] = static_cast<double>(obs[kNormalized + i]) * scale;
    }
    for (GraphLayer const& layer : normalized) {
      state = layer.Forward(state);
    }
    for (GraphLayer const& layer : scaled) {
      points = layer.Forward(points);
    }
    std::vector<double> h = state;
    h.insert(h.end(), points.begin(), points.end());
    for (GraphLayer const& layer : trunk) {
      h = layer.Forward(h);
    }
    std::vector<double> action(kActions);
    for (int i = 0; i < kActions; ++i) {
      action[i] = actionOffset[i] + actionScale[i] * h[i];
    }
    return action;
  }
};

} // namespace

TEST(MlpPolicyTest, GroupsLayerNormsAndResidualBlocksMatchADoublePrecisionReference) {
  GraphPolicy const reference;
  std::string error;
  std::unique_ptr<MlpPolicy> const policy =
      MlpPolicy::Load(WritePolicy("mlp_graph", reference.File()), error);
  ASSERT_NE(policy, nullptr) << error;
  EXPECT_EQ(policy->InputDim(), GraphPolicy::kNormalized + GraphPolicy::kScaled);
  EXPECT_EQ(policy->OutputDim(), GraphPolicy::kActions);

  for (unsigned seed : {1u, 2u, 3u}) {
    std::vector<float> const obs = Observation(policy->InputDim(), seed);
    ExpectNear(Infer(*policy, obs), reference.Act(obs));
  }
}

// Groups without layers, normalization or scale pass their inputs on unchanged.
TEST(MlpPolicyTest, PassThroughGroupsLeaveTheNetworkUnchanged) {
  TestPolicy const reference{{6, 8, 3}, "elu"};
  picojson::object file = reference.File();
  file["groups"] = picojson::value{picojson::array{
      picojson::value{picojson::object{{"width", picojson::value{2.0}}}},
      picojson::value{picojson::object{{"width", picojson::value{4.0}}}}}};
  std::string error;
  std::unique_ptr<MlpPolicy> const policy =
      MlpPolicy::Load(WritePolicy("mlp_pass_through", file), error);
  ASSERT_NE(policy, nullptr) << error;
  std::vector<float> const obs = Observation(6, 8);

  ExpectNear(Infer(*policy, obs), reference.Act(obs));
}

// Each malformed group, LayerNorm or residual block is refused with an error that names it.
TEST(MlpPolicyTest, RefusesMalformedGraphs) {
  struct Case {
    std::string name;
    std::function<void(picojson::object&)> edit;
    std::string error;
  };
  auto const layers = [](picojson::object& file) -> picojson::array& {
    return file["layers"].get<picojson::array>();
  };
  auto const group = [](picojson::object& file, int i) -> picojson::object& {
    return file["groups"].get<picojson::array>()[i].get<picojson::object>();
  };
  auto const norm = [](int width) {
    return picojson::value{picojson::object{
        {"layerNorm",
         picojson::value{picojson::object{
             {"weight", Floats(std::vector<float>(width, 1.0f))},
             {"bias", Floats(std::vector<float>(width, 0.0f))}}}}}};
  };
  std::vector<Case> const cases = {
      {.name = "input widths",
       .edit = [](picojson::object& f) { f["inputs"] = Features({"state", "points"}, {4, 5}); },
       .error = "widths"},
      {.name = "zero width",
       .edit = [&](picojson::object& f) { group(f, 1)["width"] = picojson::value{0.0}; },
       .error = "groups[1]: a group needs"},
      {.name = "group norm",
       .edit =
           [&](picojson::object& f) {
             group(f, 0)["obsNorm"].get<picojson::object>()["std"] = Floats({1, 1, 1, 0});
           },
       .error = "groups[0]: a group needs"},
      {.name = "group layer",
       .edit =
           [&](picojson::object& f) {
             group(f, 1)["layers"].get<picojson::array>()[1] = Dense({1, 2, 3}, {0}, "elu");
           },
       .error = "groups[1].layers[1]: the weight"},
      {.name = "unknown group key",
       .edit = [&](picojson::object& f) { group(f, 0)["normalize"] = picojson::value{true}; },
       .error = "values do not fit the policy's fields"},
      {.name = "layerNorm width",
       .edit = [&](picojson::object& f) { layers(f)[2] = norm(7); },
       .error = "layers[2]: a layerNorm"},
      {.name = "layerNorm and weight",
       .edit =
           [&](picojson::object& f) {
             layers(f)[0].get<picojson::object>()["layerNorm"] =
                 norm(7).get<picojson::object>().at("layerNorm");
           },
       .error = "layers[0]: a layerNorm"},
      {.name = "residual width",
       .edit =
           [&](picojson::object& f) {
             layers(f)[1].get<picojson::object>()["residual"].get<picojson::array>().pop_back();
           },
       .error = "layers[1]: a residual block's layers must end"},
      {.name = "residual activation",
       .edit =
           [&](picojson::object& f) {
             layers(f)[1].get<picojson::object>()["activation"] = picojson::value{"silu"};
           },
       .error = "layers[1]: a residual block has no"},
      {.name = "nested residual",
       .edit =
           [&](picojson::object& f) {
             picojson::array& inner =
                 layers(f)[1].get<picojson::object>()["residual"].get<picojson::array>();
             inner.emplace_back(picojson::object{{"residual", picojson::value{inner}}});
           },
       .error = "values do not fit the policy's fields"},
  };
  for (Case const& c : cases) {
    SCOPED_TRACE(c.name);
    picojson::object file = GraphPolicy{}.File();
    c.edit(file);
    std::string error;

    std::unique_ptr<MlpPolicy> const policy =
        MlpPolicy::Parse(picojson::value{file}.serialize(), error);

    EXPECT_EQ(policy, nullptr);
    EXPECT_NE(error.find(c.error), std::string::npos) << error;
  }
}

TEST(MlpPolicyTest, ObsNormClipClampsNormalizedInputsAndRejectsNegativeClip) {
  auto makeJson = [](double clip, bool withMeanStd) {
    picojson::object obsNorm;
    if (withMeanStd) {
      obsNorm["mean"] = Floats({1.0f, -2.0f});
      obsNorm["std"] = Floats({0.5f, 2.0f});
    }
    obsNorm["clip"] = picojson::value{clip};
    return picojson::value{
        picojson::object{
            {"inputs", Features({"x"}, {2})},
            {"outputs", Features({"y"}, {2})},
            {"obsNorm", picojson::value{obsNorm}},
            {"layers",
             picojson::value{picojson::array{Dense({1.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f})}}}}}
        .serialize();
  };

  std::string error;
  // (10 - 1) / 0.5 = 18 -> clamped to 3.0; (-20 - (-2)) / 2 = -9 -> clamped to -3.0.
  std::unique_ptr<MlpPolicy> const clipped = MlpPolicy::Parse(makeJson(3.0, true), error);
  ASSERT_NE(clipped, nullptr) << error;
  ExpectNear(Infer(*clipped, {10.0f, -20.0f}), {3.0f, -3.0f});
  // Inside [-3, 3]: (2 - 1) / 0.5 = 2.0; (0 - (-2)) / 2 = 1.0.
  ExpectNear(Infer(*clipped, {2.0f, 0.0f}), {2.0f, 1.0f});

  // Clip-only clamps raw inputs to [-clip, +clip].
  std::unique_ptr<MlpPolicy> const clipOnly = MlpPolicy::Parse(makeJson(2.5, false), error);
  ASSERT_NE(clipOnly, nullptr) << error;
  ExpectNear(Infer(*clipOnly, {5.0f, -1.0f}), {2.5f, -1.0f});

  // Negative clip is refused.
  std::unique_ptr<MlpPolicy> const bad = MlpPolicy::Parse(makeJson(-1.0, true), error);
  EXPECT_EQ(bad, nullptr);
  EXPECT_NE(error.find("clip"), std::string::npos) << error;
}
