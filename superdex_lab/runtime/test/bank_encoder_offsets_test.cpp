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

#include "frame_banks.h"
#include "test_helpers.h"
#include "test_kinds.h"

#include <superdex_lab/names.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_recorder/frame_bank.h>

#include <mochi_core/utils/error.h>
#include <mochi_physics/mochi_physics.h>

#include <picojson/picojson.h>

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

using namespace superdex::lab;

namespace {

/* Wuji reorient, whose hand reads encoder offsets drawn each episode (±0.01 rad), after a reset. */
class BankEncoderOffsetsTest : public testing::Test {
 protected:
  void SetUp() override {
    std::string error;
    ASSERT_TRUE(LoadLabFile(
        test::Assets("tasks/wuji_reorient/wuji_reorient.superdex_lab").string(), _config, error))
        << error;
    _env = TaskEnv::Create(_context.get(), _config, test::AllKinds(), mochi::ErrorAssert{});
    _env->Reset(0, mochi::ErrorAssert{});
  }

  picojson::object Offsets() const {
    picojson::value json;
    std::string const text = _env->EncoderOffsetsJson();
    std::string problem;
    picojson::parse(json, text.begin(), text.end(), &problem);
    EXPECT_EQ(problem, "") << text;
    return json.get<picojson::object>();
  }

  /* The env's encoder offsets less `shift` on every DOF, as the property holds them. */
  std::string Less(double shift) const {
    picojson::object joints = Offsets();
    for (auto& [name, values] : joints) {
      for (picojson::value& value : values.get<picojson::array>()) {
        value = picojson::value{value.get<double>() - shift};
      }
    }
    return picojson::value{joints}.serialize();
  }

  std::unique_ptr<mochi::Context, void (*)(mochi::Context*)> _context{
      mochi::CreateContext(0),
      mochi::DestroyContext};
  LabConfig _config;
  std::unique_ptr<TaskEnv> _env;
};

// Every robot joint with DOFs is listed by name with its DOFs' offsets, the hand's drawn ones
// nonzero.
TEST_F(BankEncoderOffsetsTest, ListsEveryJointsOffsets) {
  picojson::object const joints = Offsets();

  ASSERT_FALSE(joints.empty());
  int nonzero = 0;
  for (auto const& [name, values] : joints) {
    EXPECT_FALSE(values.get<picojson::array>().empty()) << name;
    for (picojson::value const& value : values.get<picojson::array>()) {
      nonzero += value.get<double>() != 0.0 ? 1 : 0;
    }
  }
  EXPECT_GT(nonzero, 0);
}

// A restore shifts each recorded joint target by this episode's encoder offsets less the
// recording's; a bank episode without them restores its targets as recorded. The episode's offsets
// are drawn from its seed, so the property is written 0.005 below the seed's draw.
TEST_F(BankEncoderOffsetsTest, ARestoreShiftsJointTargetsByTheChangeInOffsets) {
  superdex::recorder::FrameBank const bank = test::RecordFrames(*_env, 1);
  std::vector<mochi::real> const recorded = _env->Input("end_effector", mochi::ErrorAssert{});

  _env->Reset(2, bank, 0, 0, mochi::ErrorAssert{});
  std::vector<mochi::real> const plain = _env->Input("end_effector", mochi::ErrorAssert{});
  superdex::recorder::FrameBank shifted = bank;
  shifted.episodes[0].properties.push_back(
      {.key = mochi::DynamicString{std::string{names::kEncoderOffsetsProperty}.c_str()},
       .value = mochi::DynamicString{Less(0.005).c_str()}});
  _env->Reset(2, shifted, 0, 0, mochi::ErrorAssert{});
  std::vector<mochi::real> const moved = _env->Input("end_effector", mochi::ErrorAssert{});

  EXPECT_EQ(plain, recorded);
  ASSERT_EQ(moved.size(), recorded.size());
  for (std::size_t i = 0; i < moved.size(); ++i) {
    EXPECT_NEAR(moved[i], recorded[i] + 0.005, 1e-6) << i;
  }
}

} // namespace
