# CASA-v1 E000_R002 vs E002_R002

Date: 2026-06-09

## Bottom Line

E000_R002 establishes a usable tau=16 stale baseline anchor. E002_R002 proves that the CASA-minimal projection code can enforce the `drift_pred_after <= b_B` invariant, but the current always-on zero-budget projection fails as a training method: MATH-500 accuracy collapses to near zero, response length clipping becomes extreme, and update cost roughly doubles.

Decision:

- `CASA-v1_E000_R002`: `accepted` as limited baseline anchor.
- `CASA-v1_E002_R002`: `rejected` for current zero-budget CASA-minimal configuration.
- `CASA-v1_E002`: move to `needs_ablation`.
- `CASA-v1_E003`: keep blocked / do not start until E002 has a non-collapsing projection variant.

## Comparability

Both runs share:

- model: Qwen2.5-Math-7B
- train data: GSM8K
- eval data: MATH-500
- RL algorithm: GRPO
- stale iteration / tau: 16
- seed and data loader seed in config: 42
- rollout behavior log-prob enabled in config and present in CSV
- eval cadence: every 5 steps

Main differences:

- E000_R002 commit: `c17b8b0a093f8cc2a3db9c5642a5ef70cf4e5660`
- E002_R002 commit: `35386644a34fc87fa8dc16d2afb939f8ba9d6a33`
- E000_R002: `use_casa=false`, `casa_apply_projection=false`
- E002_R002: `use_casa=true`, `casa_apply_projection=true`, `casa_budget=0.0`
- E000_R002 reached step 264; E002_R002 reached step 163

Because both runs are single-seed and interrupted, this is not final paper evidence. It is strong enough for engineering and experiment triage.

## Eval Curve

| step | E000_R002 | E002_R002 | E002 delta |
|---:|---:|---:|---:|
| 0 | 0.630 | 0.634 | +0.004 |
| 40 | 0.722 | 0.704 | -0.018 |
| 85 | 0.754 | 0.718 | -0.036 |
| 90 | 0.754 | 0.724 | -0.030 |
| 95 | 0.754 | 0.432 | -0.322 |
| 120 | 0.758 | 0.670 | -0.088 |
| 140 | 0.748 | 0.370 | -0.378 |
| 145 | 0.742 | 0.068 | -0.674 |
| 150 | 0.750 | 0.000 | -0.750 |
| 155 | 0.762 | 0.000 | -0.762 |
| 160 | 0.768 | 0.008 | -0.760 |

E002 has a temporary best of 0.724 at step 90, but it never beats the baseline at matched eval steps. The collapse after step 140 is decisive.

## Shared-Prefix Metric Comparison

All values below use steps <= 163.

| metric | E000_R002 | E002_R002 | reading |
|---|---:|---:|---|
| eval best | 0.770 | 0.724 | E002 worse |
| eval at step 160 | 0.768 | 0.008 | E002 collapse |
| `critic/score/mean` mean | 0.478 | 0.448 | E002 lower |
| `rollout_corr/kl` mean | 4.505 | 2.136 | E002 lower stale KL |
| `rollout_corr/kl` max | 26.687 | 19.943 | E002 lower peak stale KL |
| `actor/ppo_kl` mean | 0.129 | 0.070 | E002 lower actor KL |
| `actor/pg_clipfrac` mean | 0.0326 | 0.0539 | E002 worse PPO clipping |
| `response_length/clip_ratio` mean | 0.208 | 0.211 | similar overall |
| `response_length/clip_ratio` steps 151-163 | 0.892 | 0.512 | baseline worse in that exact transient, but recovers later |
| `perf/throughput` mean | 1090.1 | 721.1 | E002 -33.8% |
| `timing_s/update_actor` mean | 330.1 s | 672.4 s | E002 2.04x |
| `timing_s/step` mean | 710.1 s | 1040.0 s | E002 1.46x |

The subtle point is that E002 does improve some drift/KL measurements. But the improvement is not useful because it is accompanied by task collapse and high compute cost.

## E002 Projection Sanity

E002 projection diagnostics:

- `drift_pred_before > 0`: 162 / 163
- `drift_pred_after > 1e-6`: 0 / 163
- max `drift_pred_after`: 5.96e-08
- `denominator_skip_rate > 0`: 0 / 163
- `drift_grads_all_none > 0`: 0 / 163
- `projection_rate` mean: 0.867
- `projection_rate=1.0`: 106 / 163
- `projection_strength` median: 0.074
- `projection_strength` p95: 0.184
- `projection_strength` max: 0.398

This is a clean sign split:

- implementation-level strict branch: passes;
- training-method-level success: fails.

## Mechanism Hypothesis

The current E002 setting uses `casa_budget=0.0`, so any positive fixed-batch stale-drift amplification is projected away. Because `drift_pred_before` is positive on almost every step, CASA intervenes almost continuously.

This likely over-constrains actor learning. The run shows the following failure chain:

1. projection is frequent and sometimes strong;
2. stale KL and `drift_pred_after` are suppressed;
3. response length grows toward max length;
4. online reward approaches zero;
5. eval accuracy collapses to 0.0 to 0.008.

So the projection is not numerically wrong, but the budget/controller is too blunt. It is removing update components that are task-useful, or it is reshaping the update so that GRPO falls into a long-response degenerate regime.

## Regression Checklist

- Data/eval: comparable between E000_R002 and E002_R002.
- Behavior/current log-prob: CSV confirms both are available.
- Drift proxy: E002 logs canonical Huberized K3 fields.
- Optimizer/projection: `drift_pred_after` and denominator logs are self-consistent.
- Strict branch: no denominator skip; after-projection constraint holds to numerical tolerance.
- Enhanced/system boundary: E002 remains minimal; no Fisher-derived metric, layer budget, CASA-k, or multi-version.
- Cost: fails acceptable regression.
- Reproducibility: single seed only; notes still need human completion.

## Recommendation

Do not run E003 next.

Next high-value runs:

1. E001 diagnostic-only run at tau=16 on the current codebase, projection disabled, to isolate whether the E002 commit itself changes behavior.
2. E002_R003 with nonzero budget or lower projection frequency.
3. E002_R004 with a projection_strength cap and explicit abort threshold on response_length clip ratio.

The family should remain active because the core projection invariant works. But current E002 zero-budget minimal is a negative result, not a candidate to build default CASA-layer on top of.
