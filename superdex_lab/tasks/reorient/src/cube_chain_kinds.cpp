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

#include <superdex_lab/tasks/cube_chain_kinds.h>
#include <superdex_lab/tasks/cube_state.h>
#include "cube_skill_teacher.h"
#include "reorient_math.h"
#include "reorient_names.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/policy_check.h>
#include <superdex_lab/scripted_policy.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/term.h>

#include <mochi_core/utils/log.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

namespace {

using namespace reorient;

constexpr std::string_view kSeatedOrientationGoal = "seated_orientation_goal";
constexpr std::string_view kLayerSettle = "layer_settle";
constexpr std::string_view kPlanProgress = "plan_progress";
constexpr std::string_view kScrambleDepthCurriculum = "scramble_depth_curriculum";
constexpr std::string_view kCubeSkillTeacher = "cube_skill_teacher";
/* The global's fraction: (solve rate in permille + 1) / kRateScale, 0 before the first window at
   a depth; below 0.25, so the integer part stays the depth. */
constexpr double kRateScale = 4096.0;
/* orientation_goal's random stream key: the same goals for the same instance name. */
constexpr std::string_view kGoalKey = "goal";

struct SeatedOrientationGoalParams {
  std::string object;
  double threshold = 0.2;
  int holdSteps = 5;
  int switchDelay = 20;
  std::string seatedBy;
  double seatedTol = 0.2;

  MOCHI_STRUCT_BEGIN(superdex::lab::SeatedOrientationGoalParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(threshold)
  MOCHI_FIELD(holdSteps)
  MOCHI_FIELD(switchDelay)
  MOCHI_FIELD(seatedBy)
  MOCHI_FIELD(seatedTol)
  MOCHI_STRUCT_END()
};

struct LayerSettleParams {
  std::string twist;
  std::optional<std::string> turnAxis;

  MOCHI_STRUCT_BEGIN(superdex::lab::LayerSettleParams)
  MOCHI_FIELD(twist)
  MOCHI_FIELD(turnAxis)
  MOCHI_STRUCT_END()
};

/* orientation_goal (reorient_components.cpp) with the hold gated on the cube being seated. */
class SeatedOrientationGoal final : public Component {
 public:
  explicit SeatedOrientationGoal(GoalTracker tracker) : _tracker{tracker} {}

  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<SeatedOrientationGoalParams>();
    if (!ctx.Failed() &&
        (p.object.empty() || p.seatedBy.empty() || p.holdSteps < 1 || p.switchDelay < 1 ||
         !(p.seatedTol > 0.0))) {
      ctx.Fail(
          "needs an object, a seatedBy feature, a positive seatedTol, and holdSteps and "
          "switchDelay of at least 1");
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto goal = std::make_unique<SeatedOrientationGoal>(
        GoalTracker{p.threshold, p.holdSteps, p.switchDelay});
    goal->_holdSteps = p.holdSteps;
    goal->_switchDelay = p.switchDelay;
    goal->_seatedTol = p.seatedTol;
    goal->_translation = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
    goal->_rotation = ctx.Feature(names::FeatureOf(p.object, names::kRotationFromBaseQuat));
    goal->_seatedBy = ctx.Feature(p.seatedBy);
    goal->_step = ctx.Feature(names::kEpisodeStep);
    goal->_random = ctx.Random(kGoalKey);
    goal->_pose = ctx.Output(kPoseOutput, 7, /*isPose*/ true, p.object);
    goal->_error = ctx.Output(kErrorOutput, 1);
    goal->_holdProgress = ctx.Output(kHoldProgressOutput, 1);
    goal->_windowProgress = ctx.Output(kWindowProgressOutput, 1);
    goal->_reachCount = ctx.Output(kReachCountOutput, 1);
    goal->_inWindow = ctx.Output(kInSuccessWindowOutput, 1);
    goal->_within = ctx.Output(kWithinThresholdOutput, 1);
    goal->_holdCounter = ctx.Output(kRewardHoldCounterOutput, 1);
    goal->_goalTimer = ctx.Output(kGoalTimerOutput, 1);
    return ctx.Failed() ? nullptr : std::move(goal);
  }

  void Reset(StepContext& ctx) override {
    _tracker.Reset();
    NewGoal(ctx, 0);
    mochi::TransformRT const object = ReadPose(ctx);
    WriteGoal(ctx, object);
    ctx.Output(_error)[0] = static_cast<float>(RotationAngle(object.GetRotation(), _goal));
    WriteTracker(ctx);
  }

  void Update(StepContext& ctx) override {
    mochi::TransformRT const object = ReadPose(ctx);
    double const error = RotationAngle(object.GetRotation(), _goal);
    ctx.Output(_error)[0] = static_cast<float>(error);
    // Unseated, the goal is not within its threshold: no hold accrues.
    bool const seated = ctx.Feature(_seatedBy)[0] < _seatedTol;
    if (_tracker.Update(seated ? error : std::numbers::pi)) {
      NewGoal(ctx, static_cast<int64_t>(ctx.Feature(_step)[0]));
    }
    WriteGoal(ctx, object);
    WriteTracker(ctx);
  }

 private:
  mochi::TransformRT ReadPose(StepContext& ctx) const {
    mochi::Span<float const> const q = ctx.Feature(_rotation);
    mochi::Span<float const> const t = ctx.Feature(_translation);
    return mochi::TransformRT{
        mochi::Quaternion(q[0], q[1], q[2], q[3]), mochi::Real3{t[0], t[1], t[2]}};
  }

  void NewGoal(StepContext& ctx, int64_t index) {
    uint64_t state = ctx.Random(_random, index);
    _goal = UniformRotation(state);
  }

  void WriteGoal(StepContext& ctx, mochi::TransformRT const& object) const {
    mochi::Span<float> const pose = ctx.Output(_pose);
    mochi::Real3 const t = object.GetTranslation();
    for (int i = 0; i < 3; ++i) {
      pose[i] = static_cast<float>(t[i]);
    }
    for (int i = 0; i < 4; ++i) {
      pose[3 + i] = static_cast<float>(_goal.data[i]);
    }
  }

  void WriteTracker(StepContext& ctx) {
    ctx.Output(_holdProgress)[0] = static_cast<float>(_tracker.HoldCounter()) / _holdSteps;
    ctx.Output(_windowProgress)[0] = static_cast<float>(_tracker.WindowTimer()) / _switchDelay;
    ctx.Output(_reachCount)[0] = static_cast<float>(_tracker.ReachCount());
    ctx.Output(_inWindow)[0] = _tracker.InSuccessWindow() ? 1.0f : 0.0f;
    ctx.Output(_within)[0] = _tracker.WithinThreshold() ? 1.0f : 0.0f;
    ctx.Output(_holdCounter)[0] = static_cast<float>(_tracker.RewardHoldCounter());
    ctx.Output(_goalTimer)[0] = static_cast<float>(_tracker.GoalTimer());
  }

  GoalTracker _tracker;
  int _holdSteps = 1;
  int _switchDelay = 1;
  double _seatedTol = 0.2;
  int _translation = -1;
  int _rotation = -1;
  int _seatedBy = -1;
  int _step = -1;
  int _random = -1;
  int _pose = -1;
  int _error = -1;
  int _holdProgress = -1;
  int _windowProgress = -1;
  int _reachCount = -1;
  int _inWindow = -1;
  int _within = -1;
  int _holdCounter = -1;
  int _goalTimer = -1;
  mochi::Quaternion _goal{};
};

struct PlanProgressParams {
  std::string left;

  MOCHI_STRUCT_BEGIN(superdex::lab::PlanProgressParams)
  MOCHI_FIELD(left)
  MOCHI_STRUCT_END()
};

/* 1 at each step the planner's primitives to solved reach a new low for the episode. */
class PlanProgress final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<PlanProgressParams>();
    if (!bind.Failed() && p.left.empty()) {
      bind.Fail("needs a left feature");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<PlanProgress>();
    term->_left = bind.Feature(p.left, 1);
    bind.State(1);
    return term;
  }

  /* The state: the episode's lowest count so far, negative before the first step. */
  void Reset(mochi::Span<float> state) const override {
    state[0] = -1.0f;
  }

  [[nodiscard]] double Value(TermView const& view, mochi::Span<float> state) const override {
    float const left = view.Feature(_left)[0];
    bool const lower = state[0] >= 0.0f && left < state[0];
    if (state[0] < 0.0f || lower) {
      state[0] = left;
    }
    return lower ? 1.0 : 0.0;
  }

 private:
  int _left = -1;
};

struct ScrambleDepthCurriculumParams {
  std::vector<int> depths{1, 2, 3, 5, 8};
  std::vector<double> bars;
  std::vector<double> deadlineSteps;
  double window = 1000.0;
  std::string drawn{"goal.curriculum_draw"};
  std::string solved{"goal.solved"};

  MOCHI_STRUCT_BEGIN(superdex::lab::ScrambleDepthCurriculumParams)
  MOCHI_FIELD(depths)
  MOCHI_FIELD(bars)
  MOCHI_FIELD(deadlineSteps)
  MOCHI_FIELD(window)
  MOCHI_FIELD(drawn)
  MOCHI_FIELD(solved)
  MOCHI_STRUCT_END()
};

/* The scramble depth through `depths`, then uniform (-1): see cube_chain_kinds.h. */
class ScrambleDepthCurriculum final : public Curriculum {
 public:
  static std::unique_ptr<Curriculum> Make(TermBind& bind) {
    auto const p = bind.Params<ScrambleDepthCurriculumParams>();
    if (!bind.Failed() &&
        (p.depths.empty() || p.bars.size() != p.depths.size() ||
         p.deadlineSteps.size() != p.depths.size() || !(p.window >= 1.0))) {
      bind.Fail("needs depths, and one bar and one deadline per depth, and a window of at least 1");
    }
    for (int const depth : p.depths) {
      if (depth < 1 || depth > 14) {
        bind.Fail("depths are half turns from 1 to 14");
      }
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<ScrambleDepthCurriculum>();
    term->_p = p;
    term->_drawn = bind.Feature(p.drawn, 1);
    term->_solved = bind.Feature(p.solved, 1);
    return term;
  }

  /* An episode drawn at the curriculum's depth counts 1, plus 1e-6 when solved. */
  [[nodiscard]] double Contribution(TermView const& ended, mochi::Span<float> /*state*/)
      const override {
    if (ended.Feature(_drawn)[0] < 0.5f) {
      return 0.0;
    }
    return 1.0 + (ended.Feature(_solved)[0] > 0.5f ? 1e-6 : 0.0);
  }

  [[nodiscard]] double Pool(
      double value,
      mochi::Span<double const> stepSums,
      WindowProgress const& progress) const override {
    if (value < 0.0) {
      return value;
    }
    int const depth = static_cast<int>(std::floor(value));
    auto const found = std::find(_p.depths.begin(), _p.depths.end(), depth);
    if (found == _p.depths.end()) {
      return value;
    }
    std::size_t const stage = static_cast<std::size_t>(found - _p.depths.begin());
    double const code = std::round((value - depth) * kRateScale);
    std::optional<double> rate;
    if (code > 0.0) {
      rate = (code - 1.0) / 1000.0;
    }
    double total = 0.0;
    for (double const sum : stepSums) {
      total += sum;
    }
    double const episodes = std::round(total);
    if (episodes > 0.0) {
      double const solved = std::round((total - episodes) * 1e6);
      double const now = solved / episodes;
      double const keep = std::pow(1.0 - 1.0 / _p.window, episodes);
      rate = rate ? *rate * keep + now * (1.0 - keep) : now;
    }
    bool const advance = (rate && *rate >= _p.bars[stage]) ||
        static_cast<double>(progress.commonStep) >= _p.deadlineSteps[stage];
    if (advance) {
      return stage + 1 < _p.depths.size() ? static_cast<double>(_p.depths[stage + 1]) : -1.0;
    }
    if (!rate) {
      return depth;
    }
    return depth + (std::round(std::clamp(*rate, 0.0, 1.0) * 1000.0) + 1.0) / kRateScale;
  }

 private:
  ScrambleDepthCurriculumParams _p;
  int _drawn = -1;
  int _solved = -1;
};

class LayerSettle final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<LayerSettleParams>();
    if (!bind.Failed() && p.twist.empty()) {
      bind.Fail("needs a twist feature");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<LayerSettle>();
    term->_twist = bind.Feature(p.twist, 3);
    if (p.turnAxis) {
      term->_turnAxis = bind.Feature(*p.turnAxis, 1);
    }
    return term;
  }

  [[nodiscard]] double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    int const turning =
        _turnAxis >= 0 ? static_cast<int>(std::lround(view.Feature(_turnAxis)[0])) : -1;
    mochi::Span<float const> const twist = view.Feature(_twist);
    double sum = 0.0;
    for (int a = 0; a < 3; ++a) {
      sum += a == turning ? 0.0 : std::abs(static_cast<double>(twist[a]));
    }
    return sum;
  }

 private:
  int _twist = -1;
  int _turnAxis = -1;
};

struct CubeSkillTeacherParams {
  std::string reorient;
  std::string turn;
  std::string skill{"goal.skill"};
  /* Opt-in: one expert per skill value (index = the skill output; "" for a skill no primitive
     uses), e.g. cube_solve_plan_arms' [reorient, y+90, y-90, x+90, x-90, z+90, z-90]. Replaces
     reorient and turn, which then stay empty. */
  std::vector<std::string> experts;

  MOCHI_STRUCT_BEGIN(superdex::lab::CubeSkillTeacherParams)
  MOCHI_FIELD(reorient)
  MOCHI_FIELD(turn)
  MOCHI_FIELD(skill)
  MOCHI_FIELD(experts)
  MOCHI_STRUCT_END()
};

/* An expert, and where its inputs lie in the env's observation, followed by its critic's. */
struct CubeExpert {
  std::shared_ptr<MlpPolicy const> policy;
  std::vector<std::pair<int, int>> slices;
  bool readsCritic = false;

  /* An input that the policy has, too, comes from there, with its noise; one that only the critic
     has comes from the critic. */
  [[nodiscard]] bool Bind(EnvSpec const& spec) {
    bool readsAsTrained = true;
    for (PolicyFeature const& input : policy->InputFeatures()) {
      int offset = 0;
      auto const isIn = [&](Features const& channel) {
        for (std::size_t i = 0; i < channel.names.size(); ++i) {
          if (channel.names[i] == input.name && channel.widths[i] == input.width) {
            readsAsTrained = readsAsTrained && ReadsAsTrained(input, channel, i);
            slices.emplace_back(offset, input.width);
            return true;
          }
          offset += channel.widths[i];
        }
        return false;
      };
      if (!isIn(spec.observation)) {
        readsCritic = true;
        if (!isIn(spec.critic)) {
          MOCHI_LOG_ERROR(
              "cube_skill_teacher: the lab lacks input %s (width %d)",
              input.name.c_str(),
              input.width);
          return false;
        }
      }
    }
    auto const& outputs = policy->OutputFeatures();
    if (outputs.size() != spec.action.names.size() || outputs.size() != spec.action.widths.size()) {
      return false;
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      if (outputs[i].name != spec.action.names[i] || outputs[i].width != spec.action.widths[i] ||
          outputs[i].signature != spec.action.Signature(i) ||
          !ReadsAsTrained(outputs[i], spec.action, i)) {
        MOCHI_LOG_ERROR("cube_skill_teacher: expert action feature %zu does not fit the lab", i);
        return false;
      }
    }
    return readsAsTrained;
  }
};

/* With two experts (reorient, turn), skill 0 picks the first and any other the second; with
   `experts`, the skill indexes them. */
class CubeSkillTeacher final : public ScriptedPolicy {
 public:
  CubeSkillTeacher(std::vector<CubeExpert> experts, int skill, bool indexed)
      : _experts{std::move(experts)}, _skill{skill}, _indexed{indexed} {}

  void Reset(TaskEnv const& /*env*/, mochi::Error& /*error*/) override {}

  void Act(TaskEnv const& env, mochi::Span<float> action, mochi::Error& error) override {
    long const value = std::lround(env.ComponentOutputs().Read(_skill)[0]);
    long const skill = _indexed ? value : (value == 0 ? 0 : 1);
    MOCHI_ERROR_IF(
        skill < 0 || static_cast<std::size_t>(skill) >= _experts.size() || !_experts[skill].policy,
        error,
        "cube_skill_teacher: no expert for the skill the planner chose");
    MOCHI_ERROR_RETURN(error);
    CubeExpert const& expert = _experts[skill];
    std::size_t const actor = env.Spec().observation.Dim();
    std::size_t const critic = expert.readsCritic ? env.Spec().critic.Dim() : 0;
    _row.resize(actor + critic);
    env.WriteObservation({_row.data(), actor}, error);
    MOCHI_ERROR_RETURN(error);
    if (critic > 0) {
      env.WriteCritic({_row.data() + actor, critic}, error);
      MOCHI_ERROR_RETURN(error);
    }
    _input.clear();
    for (auto const& [offset, width] : expert.slices) {
      _input.insert(_input.end(), _row.begin() + offset, _row.begin() + offset + width);
    }
    expert.policy->Infer({_input.data(), _input.size()}, action, _scratch, error);
  }

 private:
  std::vector<CubeExpert> _experts;
  int _skill = -1;
  bool _indexed = false;
  std::vector<float> _row;
  std::vector<float> _input;
  std::vector<float> _scratch;
};

class CubeSkillTeacherFactory final : public ScriptedPolicyFactory {
 public:
  CubeSkillTeacherFactory(std::vector<CubeExpert> experts, std::string skill, bool indexed)
      : _experts{std::move(experts)}, _skill{std::move(skill)}, _indexed{indexed} {}

  [[nodiscard]] std::unique_ptr<ScriptedPolicy> Bind(TaskEnv const& env, mochi::Error& error)
      const override {
    int const skill = env.ComponentOutputs().Find(_skill);
    MOCHI_ERROR_IF(skill < 0, error, "cube_skill_teacher: the lab has no skill output");
    MOCHI_ERROR_RETURN(error, nullptr);
    std::vector<CubeExpert> experts = _experts;
    for (CubeExpert& expert : experts) {
      MOCHI_ERROR_IF(
          expert.policy && !expert.Bind(env.Spec()),
          error,
          "cube_skill_teacher: an expert does not fit the lab");
      MOCHI_ERROR_RETURN(error, nullptr);
    }
    return std::make_unique<CubeSkillTeacher>(std::move(experts), skill, _indexed);
  }

 private:
  std::vector<CubeExpert> _experts;
  std::string _skill;
  bool _indexed = false;
};

} // namespace

std::shared_ptr<ScriptedPolicyFactory const>
LoadCubeSkillTeacher(std::string const& params, std::string const& directory, mochi::Error& error) {
  CubeSkillTeacherParams p;
  if (std::string const problem = ReadParams(params, p); !problem.empty()) {
    MOCHI_LOG_ERROR("cube_skill_teacher: params: %s", problem.c_str());
    MOCHI_ERROR_SET(error, "cube_skill_teacher: params do not parse");
    return nullptr;
  }
  bool const indexed = !p.experts.empty();
  if (indexed && (!p.reorient.empty() || !p.turn.empty())) {
    MOCHI_ERROR_SET(error, "cube_skill_teacher: experts replaces reorient and turn");
    return nullptr;
  }
  if (indexed && p.experts[0].empty()) {
    MOCHI_ERROR_SET(error, "cube_skill_teacher: needs an expert for skill 0, the reorientation");
    return nullptr;
  }
  std::vector<std::string> const paths =
      indexed ? p.experts : std::vector<std::string>{p.reorient, p.turn};
  std::vector<CubeExpert> experts(paths.size());
  for (std::size_t e = 0; e < paths.size(); ++e) {
    if (indexed && paths[e].empty()) {
      continue;
    }
    std::filesystem::path path{paths[e]};
    if (path.is_relative()) {
      path = std::filesystem::path{directory} / path;
    }
    std::string problem;
    experts[e].policy = MlpPolicy::Load(path.string(), problem);
    if (!experts[e].policy) {
      MOCHI_LOG_ERROR("cube_skill_teacher: %s", problem.c_str());
      MOCHI_ERROR_SET(error, "cube_skill_teacher: an expert does not load");
      return nullptr;
    }
  }
  return std::make_shared<CubeSkillTeacherFactory>(std::move(experts), p.skill, indexed);
}

void RegisterCubeChainKinds(LabKinds& kinds) {
  RegisterCubeStateKinds(kinds);
  kinds.Register(ScriptedPolicyKind{.name = kCubeSkillTeacher, .load = &LoadCubeSkillTeacher});
  kinds.Register(
      ComponentKind{.name = kSeatedOrientationGoal, .make = &SeatedOrientationGoal::Make});
  kinds.Register(TermKind{.name = kLayerSettle, .make = &LayerSettle::Make});
  kinds.Register(TermKind{.name = kPlanProgress, .make = &PlanProgress::Make});
  kinds.Register(
      CurriculumKind{.name = kScrambleDepthCurriculum, .make = &ScrambleDepthCurriculum::Make});
}

} // namespace superdex::lab
