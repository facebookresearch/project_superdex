# Third-Party RL Integrations (`superdex_lab/examples/integrations`)

Thin, bring-your-own-loop integrations that connect external RL libraries (CleanRL,
Ray RLlib 2.55, or custom loops) directly to SuperDex's C++ `superdex_lab_py.Collector`
and `superdex.lab.MlpPolicy` runtime, with **zero dependency on `superdex_learning`**.

## Architecture

Core `superdex-lab` stays free of PyTorch and third-party RL libraries (`ray`, `cleanrl`).
These integrations live under `superdex_lab/examples/integrations/` (outside the
`superdex-lab` wheel) and build directly on `superdex.lab.rollout`:

```
 superdex.lab.rollout (public)                  superdex_lab/examples/integrations (OSS)
 ─────────────────────────────                  ────────────────────────────────────────
 • grid.py (Grid, EVAL_FIRST)         ◀──────── • sampler.py (RolloutSampler, NativePolicy)
 • curriculum.py (CurriculumTracker)  ◀──────── • export.py (export_torch_mlp)
 • torch_export.py (policy_export)    ◀──────── • obs_norm.py (Chan/Welford moments)
                                                • cleanrl.py (CleanRlPpoAdapter, CleanRlSacAdapter)
                                                • rllib.py (NativeSingleAgentEnvRunner, NativePPOTorchLearner)
                                                • labs.py (public .superdex_lab path resolver)
                                                • examples/ (cleanrl_{ppo,sac}.py, rllib_ppo.py)
```

## Choosing between the two SuperDex RLlib runners

SuperDex ships two complementary RLlib 2.55 runners:

| Dimension | `SingleAgentHybridVectorEnvRunner` (`superdex_lab/apps/rllib`) | `NativeSingleAgentEnvRunner` (`superdex_lab/examples/integrations`) |
|---|---|---|
| **Source** | `superdex_lab/apps/rllib/vector/single_agent_hybrid_env_runner.py` | `superdex_lab/examples/integrations/rllib.py` |
| **Environment backend** | Python Gymnasium envs (`superdex_gym/*`) via `HybridVectorEnv` | C++ `.superdex_lab` tasks via `superdex_lab_py.Collector` |
| **Inference location** | Python `RLModule.forward_exploration` on CPU/GPU | C++ `MlpPolicy` inside `Collector` worker threads |
| **Supported RLModules** | Any RLlib `RLModule` (custom, recurrent, stateful, multi-modal) | Ray 2.55 `DefaultPPOTorchRLModule(free_log_std=True)` (feed-forward MLP) |
| **Connectors & callbacks** | Full RLlib `EnvToModule` / `ModuleToEnv` + custom callbacks | Built-in `MeanStdFilter` obs-norm fused into C++ `MlpPolicy` + `FixBootstrapTerminateds` |
| **Entrypoints** | `superdex_lab/apps/rllib/train_samples.py` + `superdex/lab/rllib/recipes/manifest.json` | `superdex_lab/examples/integrations/examples/rllib_ppo.py` + `build_native_ppo_config()` |
| **Buck targets** | `//arvr/projects/superdex/superdex_lab:superdex_lab_rllib_hybrid_runner_lib`, `:test_rllib_hybrid_runner` | `//arvr/projects/superdex/superdex_lab/examples/integrations:rllib`, `:test_rllib`, `.../examples:rllib_ppo`, `.../examples:test_rllib_examples` |

- Training a **Python Gymnasium env**, using **custom connectors**, **custom/stateful RLModules**, or **interactive video callbacks** → use `superdex_lab/apps/rllib/` (`SingleAgentHybridVectorEnvRunner`).
- Training a **`.superdex_lab` C++ task** at C++ `Collector` throughput → use `NativeSingleAgentEnvRunner` (`build_native_ppo_config()` in `superdex_lab/examples/integrations/rllib.py`).

## Running tests & examples

```bash
buck2 test @fbcode//mode/opt \
  //arvr/projects/superdex/superdex_lab/examples/integrations:integrations_boundary_test \
  //arvr/projects/superdex/superdex_lab/examples/integrations:test_sampler \
  //arvr/projects/superdex/superdex_lab/examples/integrations:test_cleanrl \
  //arvr/projects/superdex/superdex_lab/examples/integrations:test_rllib \
  //arvr/projects/superdex/superdex_lab/examples/integrations/examples:test_common \
  //arvr/projects/superdex/superdex_lab/examples/integrations/examples:test_cleanrl_examples \
  //arvr/projects/superdex/superdex_lab/examples/integrations/examples:test_rllib_examples \
  //arvr/projects/superdex/superdex_lab:test_rllib_hybrid_runner
```

Run an example binary:

```bash
buck2 run @fbcode//mode/opt \
  //arvr/projects/superdex/superdex_lab/examples/integrations/examples:cleanrl_ppo -- \
  --lab reach_fr3_2f85 --iterations 50 --num-envs 128 --workers 16 --obs-norm --use-critic-obs --device cuda

buck2 run @fbcode//mode/opt \
  //arvr/projects/superdex/superdex_lab/examples/integrations/examples:cleanrl_sac -- \
  --lab reach_fr3_2f85 --iterations 50 --num-envs 128 --steps-per-env 24 --workers 16 --obs-norm --device cuda

buck2 run @fbcode//mode/opt \
  //arvr/projects/superdex/superdex_lab/examples/integrations/examples:rllib_ppo -- \
  --lab reach_fr3_2f85 --iterations 50 --num-envs-per-runner 128 --workers-per-runner 16 --obs-norm --device cuda
```
