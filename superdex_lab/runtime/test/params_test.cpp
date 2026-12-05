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

#include <superdex_lab/params.h>

#include <gtest/gtest.h>

#include <optional>
#include <string>

namespace superdex::lab::test {
namespace {

/* A kind's params with one constant that has a default and two that do not. */
struct GainParams {
  double stiffness = 0.0;
  double damping = 0.0;
  int window = 4;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::GainParams)
  MOCHI_FIELD(stiffness)
  MOCHI_FIELD(damping)
  MOCHI_FIELD(window)
  MOCHI_STRUCT_END()
};

/* A kind's params whose one constant is optional in the struct but required of the lab. */
struct OptionalGainParams {
  std::optional<double> gain;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::OptionalGainParams)
  MOCHI_FIELD(gain)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace superdex::lab::test

namespace {

using superdex::lab::KindBind;
using superdex::lab::test::GainParams;
using superdex::lab::test::OptionalGainParams;

TEST(KindBindTest, RequiredKeysThatAreGivenBind) {
  KindBind bind{R"({"stiffness": 40, "damping": 2})"};
  auto const params = bind.Params<GainParams>({"stiffness", "damping"});
  EXPECT_FALSE(bind.Failed()) << bind.Error();
  EXPECT_EQ(params.stiffness, 40.0);
  EXPECT_EQ(params.damping, 2.0);
  EXPECT_EQ(params.window, 4);
}

TEST(KindBindTest, AMissingRequiredKeyFailsTheBindNamingIt) {
  KindBind bind{R"({"stiffness": 40})"};
  (void)bind.Params<GainParams>({"stiffness", "damping"});
  EXPECT_EQ(bind.Error(), "params: missing key 'damping'");
}

TEST(KindBindTest, EmptyParamsMissEveryRequiredKey) {
  KindBind bind{""};
  (void)bind.Params<GainParams>({"stiffness"});
  EXPECT_EQ(bind.Error(), "params: missing key 'stiffness'");
}

TEST(KindBindTest, ARequiredNameThatIsNoFieldFailsTheBind) {
  KindBind bind{R"({"stiffness": 40})"};
  (void)bind.Params<GainParams>({"stifness"});
  EXPECT_EQ(bind.Error(), "params: required key 'stifness' is no field of the params");
}

TEST(KindBindTest, AnUnknownKeyIsStillTheFirstProblem) {
  KindBind bind{R"({"stiffness": 40, "dampng": 2})"};
  (void)bind.Params<GainParams>({"stiffness", "damping"});
  EXPECT_EQ(bind.Error(), "params: unknown key 'dampng'");
}

TEST(KindBindTest, ANullRequiredKeyFailsTheBind) {
  KindBind bind{R"({"gain": null})"};
  auto const params = bind.Params<OptionalGainParams>({"gain"});
  EXPECT_EQ(bind.Error(), "params: required key 'gain' is null");
  EXPECT_FALSE(params.gain.has_value());
}

TEST(KindBindTest, AnOptionalFieldThatIsRequiredMustBeGiven) {
  KindBind missing{"{}"};
  KindBind given{R"({"gain": 3})"};
  (void)missing.Params<OptionalGainParams>({"gain"});
  auto const params = given.Params<OptionalGainParams>({"gain"});
  EXPECT_EQ(missing.Error(), "params: missing key 'gain'");
  EXPECT_FALSE(given.Failed()) << given.Error();
  EXPECT_EQ(params.gain, std::optional<double>{3.0});
}

TEST(KindBindTest, AWrongTypeOnARequiredKeyFailsTheBind) {
  KindBind bind{R"({"stiffness": "stiff", "damping": 2})"};
  (void)bind.Params<GainParams>({"stiffness", "damping"});
  EXPECT_TRUE(bind.Failed());
  EXPECT_EQ(bind.Error().rfind("params: ", 0), 0u) << bind.Error();
}

TEST(KindBindTest, ParamsThatAreNoObjectFailTheBind) {
  KindBind bind{"[1, 2]"};
  (void)bind.Params<GainParams>({"stiffness"});
  EXPECT_TRUE(bind.Failed());
  EXPECT_EQ(bind.Error().rfind("params: ", 0), 0u) << bind.Error();
}

} // namespace
