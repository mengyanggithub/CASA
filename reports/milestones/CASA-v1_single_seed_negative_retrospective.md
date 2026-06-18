# CASA-v1 Single-Seed Negative Retrospective (E000 → E003)

Date: 2026-06-18
Author: casa-result-analysis + casa-report-writer + casa-iteration-manager
Active source: `references/CASA_New_Idea_decoupled_revised_final.md`
Decomposition guide: `references/CASA_complexity_decomposition_checked.md`

---

## 0. Executive Summary

CASA-v1 was taken through the planned ladder E000 (baseline) → E002 (CASA-minimal projection). E001 (alignment diagnostic) and E003 (default layer) **were never run**. On the single seed available (`data_loader_seed=42`, tau=16, Qwen2.5-Math-7B, GSM8K→MATH-500, GRPO), enabling the CASA-minimal half-space projection is **clearly negative** versus the stale baseline: the projection mechanism is mathematically self-consistent, but it degrades or collapses task performance and **worsens** the very stability metric it was meant to improve.

The four-layer verdict:

| Layer | Value |
|---|---|
| **A. Empirical observation** | `clearly_negative` |
| **B. Evidence confidence** | `medium` (single seed; capped at medium per `evals/regression_checklist.md` §11) |
| **C. Scientific conclusion** | `contradicted_on_this_run` (the CASA-minimal stability-benefit claim); the E001 alignment-instability premise is `inconclusive` (never tested) |
| **D. Practical decision** | `freeze_due_to_negative_result_and_resource_limit` |

This freezes CASA-v1 as a research line under current resources. It does **not** claim multi-seed statistical refutation, and it does **not** open CASA-v2.

---

## 1. The single-seed limitation (read this first)

- Every E002 run and the baseline is **one seed** (`data_loader_seed=42`). There is no seed-variance estimate for any reported number.
- The baseline E000_R002 itself exhibits a transient collapse-and-recover around step 151–190 (critic score dips to ~0.003, then recovers to ~0.897 by step 201–264). This is direct evidence that single-seed trajectories at tau=16 are noisy enough that a single collapse is not automatically a method verdict.
- Therefore: the negative result is a **strong directional signal on this seed**, not a statistically general refutation. Per `evals/success_criteria.md`, single seed alone never reaches `accepted`; symmetrically we do not let it reach `universally_contradicted`.
- We are **not** requesting additional seeds (explicit resource constraint). The freeze decision below is made *with* this limitation acknowledged, not by ignoring it.

---

## 2. Magnitude of the negative effect (this seed)

Stale baseline (E000_R002, projection off) vs CASA-minimal projection on:

| quantity | E000_R002 baseline | E002_R002 budget=0 | E002_R004 budget=0.05 |
|---|---|---|---|
| MATH-500 eval **best** | **0.770** @100 | 0.724 @90 | 0.744 @45 |
| MATH-500 eval **last** | **0.762** @260 | 0.008 @160 (collapsed) | 0.588 @260 |
| eval @ step 160 | 0.768 | **0.008** | 0.464 |
| critic/score mean (full) | 0.552 | 0.448 (≤163) | 0.503 |
| throughput tok/s (full) | **1163** | 721 | 727 |
| update_actor time (full) | 350.8 s | 672 s (~1.9×) | 758 s (~2.2×) |
| max mem allocated | 115.4 GB | 122.8 GB | 122.8 GB |

Projection-off control on the *same fixed code* (E002_R003) tracks the baseline: best 0.758, last 0.730, throughput 1168, memory 115.4 — i.e. the regression appears **only** when projection is enabled.

Net magnitude: budget=0 drives eval to near-zero (full task collapse); budget=0.05 keeps the model alive but stays net-negative all run and never matches baseline at any matched step, at ~−34% throughput and ~2× update cost.

---

## 3. Which mechanism metrics are normal, which are abnormal

**Normal / self-consistent (the projection arithmetic works):**

- `drift_pred_after ≤ drift_pred_before` on projected steps: R002 reduced on 163/163 pairs, `drift_pred_after > 1e-6` on 0/163; R004 reduced on 175 firing steps, after capped at the 0.05 budget.
- `denominator_skip_rate = 0` on all rows (R002 and R004) — strict branch never degenerated.
- `drift_grads_all_none = 0` on all rows — drift gradients were correctly populated (this is the post-fix self-check; its presence is also the provenance proof, see §4).
- `projection_rate` explainable: R002 mean 0.867 (budget=0 ⇒ almost always violating), R004 mean 0.487 (fires when `drift_pred_before > 0.05`).
- `omega ≈ 1`, `denominator_skip_rate = 0`, ratio fields populated.

**Abnormal / negative (the training outcome):**

- Eval collapse (R002) / sustained underperformance (R004).
- Stability got **worse, not better**: shared-prefix `rollout_corr/kl` mean — R003 (proj off) 1.69 < baseline 4.51 < R004 (proj on) 5.67. R004 `actor/grad_norm` p95 233 / max 516 and `actor/ppo_kl` max 10.28 are the highest of any run. The lower KL in R002 (2.14) is an artifact of the policy having already collapsed, not a stability gain.
- `actor/entropy` in R002: mean 0.69 / max 5.35 vs 0.13–0.27 elsewhere — entropy blow-up consistent with degeneration into a long-response/max-length regime (`response_length/clip_ratio` end-phase 0.81).

Summary: **mechanism = green, outcome = red.** The projection does exactly what its math says and the training still gets worse.

---

## 4. Is there evidence of an implementation bug invalidating the result?

**No.** The result is valid (`analyzed`, not `invalid_result`). Provenance was specifically scrutinized:

- A prior reading suspected E002_R002 ran on pre-fix code (its recorded commit `35386644` predates the FSDP drift-gradient fix `4f3131f`). **This was disproved.** The user clarified — and the artifacts confirm — that the FSDP fix was applied in the working tree at runtime and only committed *after* the run. Proof, from the artifacts:
  - `casa/drift_grads_all_none` is a column that only the fixed code emits. It is **present and populated (0 on all 163 rows) in R002's CSV**.
  - R002's `casa/*` column set is byte-identical to the post-fix R004's.
  - Columns are run-specific, not a fixed schema fill: E000_R002 (no CASA) and R003 (projection off) have 105 columns and no such column; R002/R004 have 123.
  - Timeline fits: R002 packaged 08:14, fix committed 09:19 the same day.
- Consequence: the registry `commit` field for R002 records HEAD, not the runtime working-tree state. There is **no pre-fix-implementation confounder.** All three E002 runs ran the same fixed CASA code.
- Controls rule out non-method causes: R003 (same code, projection off) is healthy ⇒ collapse is not from the CASA code path, commit, environment, or eval pipeline. Config diffs across the four runs touch only the intended knobs (`use_casa`, `casa_apply_projection`, `casa_budget`); seed=42, tau=16, batch sizes, KL coef, temperature identical. Behavior/current log-prob available on every row of every run.

Per `evals/regression_checklist.md`, no item in §1 (data/eval), §2 (log-prob), §4 (optimizer/projection), §5 (strict denominator) is violated, so the result clears the bar to be analyzed rather than invalidated.

---

## 5. Why freeze now, even though evidence is single-seed

The freeze is `freeze_due_to_negative_result_and_resource_limit`, justified by the conjunction required in the task spec and `evals/success_criteria.md` "family freeze" conditions:

1. **The run is valid** (§4) — not a bug, not an eval-pipeline artifact.
2. **The negative magnitude is large** (§2) — not a marginal regression; budget=0 is full collapse, budget=0.05 is net-negative all run.
3. **The mechanism diagnostics show no signal worth continued investment on this setting** (§3) — projection arithmetic is correct, but where CASA was supposed to help (stability/KL) it is the *worst* arm; the projection-off control is the healthiest. There is no "the mechanism is starting to work, just needs tuning" indicator in the diagnostics.
4. **No resources to run more seeds** (explicit constraint).

Given all four, the expected value of continued tuning (budget sweeps, strength caps, frequency gating) under one-seed evaluation is low: each such run would still be single-seed and still be judged against a baseline that is itself stable at tau=16. Freezing conserves resources without overclaiming.

What freeze means here: **stop investing in CASA-v1 under the current setting and seed budget.** It is explicitly *not* "CASA is statistically refuted."

---

## 6. Conclusions that can be retained

- The CASA-minimal **mechanism is implementable and numerically correct** under FSDP1 + bf16: post-optimizer displacement `u_0`, Euclidean strict-branch half-space projection, `drift_pred_after ≤ b_B`, strict denominator with `denominator_skip_rate=0`. (E002 mechanism smoke, the narrow thing E002 was chartered to test, passes.)
- The FSDP drift-gradient capture via a dedicated `drift_objective.backward()` pass (commit `4f3131f`) is verified to populate sharded `param.grad`, with `drift_grads_all_none` and the no-op RuntimeError self-checks guarding against silent severing.
- On this seed/setting, **budget behaves as a monotone harm-dial**: budget=0 (always-on) → collapse; budget=0.05 → net-negative-but-alive. This is a clean single-variable observation (R002 vs R004, same code).
- The collapse is attributable to the **projection intervention itself**, not environment/commit — established cleanly by the R002-vs-R003 control.

---

## 7. Conclusions that must NOT be extrapolated

- **Not** "CASA is statistically refuted." One seed. No seed-variance. The baseline's own step-151–190 transient shows single-seed noise is non-trivial.
- **Not** a verdict on the **E001 alignment-instability premise** — E001 was never run. Whether `m_B(u_0)`/alignment actually predicts KL spikes / ratio tail / validation dips is **untested**, hence `inconclusive`, not contradicted.
- **Not** a verdict on **CASA-default (E003)** — never run. sqrt-Fisher-derived metric, risk-adaptive budget, layer budget are untested.
- **Not** a verdict on **higher staleness**. All runs are tau=16, where the baseline is already stable — arguably a setting with little headroom for a stability method to demonstrate value. CASA's design target (high-staleness instability) is untested.
- **Not** a verdict on larger budgets (only {0, 0.05} tested) or on intervention-shaping variants (strength cap, high-risk-only, clip-abort) — untested.

---

## 8. Code and diagnostics that are reusable

These are validated assets, safe to carry into any future work (including a hypothetical revalidation):

- **Stale rollout FIFO queue + checkpoint save/load** (CCL-000) — the tau infrastructure; independent of CASA outcome.
- **Huberized K3 diagnostic logging** (CCL-001) — drift / ratio / alignment instrumentation, diagnostic-only, does not change training. Reusable as-is for any future alignment study (and is exactly what an E001 run would need).
- **FSDP drift-gradient capture + self-checks** (commit `4f3131f`) — the `_compute_casa_drift_grads_fsdp` dedicated-backward pattern and `drift_grads_all_none` / no-op RuntimeError guards. This is the non-obvious, hard-won engineering result of this family.
- **CASA canonical diagnostic schema** (`evals/metrics_schema.md`) and the manual-run packager (CCL-004) + launch-script provenance map.
- **The four packaged runs + analyses** — a clean, same-code, single-variable ablation set (proj on/off, budget 0/0.05) that future work can cite without rerunning.

---

## 9. CASA-v1 code that should NOT enter a successor family unchanged

- **Always-on / zero-budget projection as a training rule** — confirmed harmful on this seed (FM013). Any successor must not default to budget=0 always-on.
- **The CASA-minimal Euclidean half-space projection as a standalone update rule at low staleness** — on this evidence it is net-negative; do not promote it to a default layer without first establishing the E001 premise and testing at the staleness regime it targets.
- More generally, no E002 training-path code should be merged into a stable/successor branch as a default-on component on the strength of this result. The *diagnostics* (§8) are reusable; the *projection-as-default* is not.

---

## Appendix: validity check table (Part 1)

| run | exp | traceable (id/commit/config) | baseline comparable | completed | metrics + CASA diag present | patch reviewed | invalidating issue | verdict |
|---|---|---|---|---|---|---|---|---|
| CASA-v1_E000_R002 | E000 | yes (seed in config=42) | is the baseline | step 264/280, SIGTERM, >200-step threshold met | main+stability present; no CASA cols (proj off, expected) | CCL-000 / CCL-004 pass | none | **valid (accepted baseline)** |
| CASA-v1_E002_R002 | E002 | yes (commit=HEAD, runtime=fixed code per §4) | yes (vs E000_R002) | step 163/280, SIGTERM mid-collapse | full CASA diag present + self-consistent | CCL-002 pass; fix 4f3131f | none (provenance resolved) | **valid (rejected config)** |
| CASA-v1_E002_R003 | E002 | yes | yes (same code, proj off) | step 264/280 | no CASA cols (proj off, expected) | CCL-005 pass | none | **valid (clean control)** |
| CASA-v1_E002_R004 | E002 | yes | yes (vs R002, same code) | step 264/280 | full CASA diag present + self-consistent | CCL-005 pass | none | **valid (budget ablation)** |
| CASA-v1_E000_R001 | E000 | — | — | — | — | — | user-confirmed mis-run (D008) | **invalid_result (pre-existing)** |
| CASA-v1_E001_* | E001 | n/a | n/a | **never run** | n/a | CCL-001 pass (code only) | n/a | **not executed** |
| CASA-v1_E003_* | E003 | n/a | n/a | **never run** | n/a | CCL-003 planned | n/a | **not executed** |

metrics.json packaging caveat: the `casa/*` aggregate block and the `casa_projection_enabled` / `behavior_logprob_available` scalar flags in several `metrics.json` files are extraction artifacts (e.g. `ratio_max=148.413=exp(5)` is the clip ceiling, not a measured value; R002/R004 flags falsely read false). The authoritative evidence throughout is `config.yaml` + the per-step `training_metrics.csv`, which is what this retrospective uses.
