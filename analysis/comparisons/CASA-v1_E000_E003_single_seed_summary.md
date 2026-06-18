# CASA-v1 E000 → E003 Single-Seed Summary

Date: 2026-06-18
Scope: E000 baseline + E002 CASA-minimal (3 runs). **E001 and E003 were never run** — included below only as untested gaps.
Seed: all runs `data_loader_seed=42` (single seed). tau=16, Qwen2.5-Math-7B, GSM8K train, MATH-500 eval, GRPO.

---

## 1. Experiment status at a glance

| exp | what it is | run(s) | executed? | this-seed verdict |
|---|---|---|---|---|
| E000 | stale baseline anchor | E000_R002 | yes | baseline (accepted anchor) |
| E001 | alignment diagnostic, no projection | — | **never run** | inconclusive (untested) |
| E002 | CASA-minimal half-space projection | R002 (b=0), R003 (proj off), R004 (b=0.05) | yes | clearly negative when projection on |
| E003 | CASA-default layer (Fisher metric, risk-adaptive budget) | — | **never run** | inconclusive (untested) |

All four executed runs ran the **same fixed CASA code** (FSDP drift-gradient fix applied in working tree; committed afterward as `4f3131f` — see retrospective §4 for the artifact proof). No pre-fix confounder.

---

## 2. Comparison table (single seed; shared prefix ≤ step 163 unless noted)

Legend: **fact** = directly observed; *interp* = mechanistic interpretation; ⚠ = cannot be confirmed on one seed.

| metric | E000_R002 (baseline) | E002_R003 (proj OFF) | E002_R002 (proj ON, b=0) | E002_R004 (proj ON, b=0.05) | reading |
|---|---|---|---|---|---|
| **main perf vs baseline** | — | ≈ flat | **collapse** | **net-negative** | clearly_negative when proj on |
| eval best | 0.770 @100 | 0.758 @165 | 0.724 @90 | 0.744 @45 | fact |
| eval last | 0.762 @260 | 0.730 @260 | 0.008 @160 | 0.588 @260 | fact |
| eval @160 (matched) | 0.768 | 0.746 | 0.008 | 0.464 | fact |
| critic/score mean | 0.478 | 0.568 | 0.448 | 0.449 | fact |
| **KL spike** (rollout_corr/kl mean) | 4.51 | **1.69** | 2.14 (post-collapse) | **5.67** | proj ON = worst; proj OFF = best |
| rollout_corr/kl max | 26.7 | 28.3 | 19.9 | 33.7 | fact |
| actor/ppo_kl max | 2.05 | 1.32 | 2.30 | **10.28** | R004 destabilized |
| actor/grad_norm p95 / max | 40 / 128 | 51 / 95 | 80 / 281 | **233 / 517** | R004 highest |
| **throughput** tok/s (full) | **1163** | 1168 | 721 | 727 | proj path ≈ −34% |
| update_actor s (full) | 350.8 | 345.9 | 672 (~1.9×) | 758 (~2.2×) | extra drift backward |
| max mem GB | 115.4 | 115.4 | 122.8 | 122.8 | +7 GB proj path |
| **huber_k3_drift** mean / max | n/a | n/a | 2.01 / 19.3 | 5.50 / 33.3 | fact (proj runs only) |
| **alignment** mean / max | n/a | n/a | 0.078 / 0.398 | 0.057 / 0.258 | fact |
| **drift_pred_before** mean / max | n/a | n/a | 0.750 / 15.2 | 1.91 / 26.5 | fact |
| **drift_pred_after** (>1e-6 rows) | n/a | n/a | **0 / 163** | 227 / 264 (capped @0.05) | mechanism OK |
| before→after | n/a | n/a | reduced 163/163 | reduced 175, ≈equal 89 | *projection enforces budget* |
| **projection_rate** mean | n/a | n/a (off) | 0.867 | 0.487 | *b=0 ⇒ almost always fires* |
| **projection_strength** med / max | n/a | n/a | 0.074 / 0.398 | 0.023 / 0.252 | fact |
| **denominator_H** mean | n/a | n/a | 6.6e4 | 1.5e6 | fact (trajectory-dependent) |
| **denominator_skip_rate** | n/a | n/a | **0** | **0** | strict branch never degenerated |
| drift_grads_all_none | n/a | n/a | **0/163** | **0/264** | grads correctly populated |
| ratio_max (p95/max) | n/a | n/a | 148.4 (=exp 5 clip) | 148.4 | clip ceiling reached |
| drift_clip_neg_rate p95 | n/a | n/a | 0.505 | 0.840 | fact |
| response_length/clip_ratio mean | 0.208 | 0.115 | 0.211 (end 0.81) | 0.250 (max →1.0) | proj ON pushes max-length regime |
| actor/entropy mean / max | 0.20 / 0.60 | 0.21 / 0.59 | **0.69 / 5.35** | 0.27 / 0.61 | R002 entropy blow-up |

---

## 3. Mechanism judgment (Part 3)

1. **Does E001 show alignment ↔ instability?** — **Cannot answer. E001 never ran.** The CASA core premise (that `m_B(u_0)`/alignment predicts KL spikes / ratio tail / validation dips) is **untested**. `inconclusive`.
2. **Is E002 projection mathematically effective?** — **Yes (fact).** `drift_pred_after ≤ b_B`, `denominator_skip_rate=0`, `drift_grads_all_none=0`, projection_rate explainable. The E002 mechanism smoke (its chartered scope) passes.
3. **Is `drift_pred_after < drift_pred_before`?** — **Yes (fact).** R002: 163/163 projected pairs reduced, after > 1e-6 on 0/163. R004: capped at the 0.05 budget on firing steps.
4. **Even with projection effective, are performance and stability still clearly worse?** — **Yes (fact).** Eval collapses (R002) or stays net-negative (R004); KL/grad_norm/ppo_kl are *worst* on the projection-on arms while the projection-off control is healthiest. Mechanism green, outcome red.
5. **Does E003 default layer improve on E002?** — **Cannot answer. E003 never ran.** `inconclusive`.
6. **Most likely source of the negative effect** (ranked, this seed):
   - **Ruled out:** implementation error / eval-pipeline error / commit-confounder — R003 control on the same code is healthy; provenance resolved; logs self-consistent.
   - **Most likely (cannot fully separate on one seed):** (a) **projection too strong at low budget** (budget is a monotone harm-dial: 0 → collapse, 0.05 → net-negative) compounded with (b) **core-mechanism / task mismatch at tau=16** — the baseline is already stable at tau=16, so there is little instability for a stability method to remove, leaving mostly its cost and its disruption of task-useful update components.
   - **Real but not the eval-collapse driver:** extra compute (−34% throughput, ~2× update). It fails the cost criterion but does not explain the accuracy collapse.
   - **Untested as a cause:** risk/budget *controller* design (E003-level), higher staleness.

---

## 4. Four-layer verdict (Part 4)

- **A. Empirical observation:** `clearly_negative` (for CASA-minimal projection enabled, this seed/setting).
- **B. Evidence confidence:** `medium` — single seed; capped at medium by `evals/regression_checklist.md` §11 and `code_invariants.md` §11. (The *mechanism-correctness* sub-claim is independently high-confidence, but the *performance/stability* verdict is medium.)
- **C. Scientific conclusion:** `contradicted_on_this_run` for the CASA-minimal stability-benefit claim; `inconclusive` for the E001 alignment premise and the E003 default-layer claim (never run). Explicitly **not** `universally_contradicted`.
- **D. Practical decision:** `freeze_due_to_negative_result_and_resource_limit`.

---

## 5. Boundaries (what this summary does and does not establish)

Establishes (this seed): projection mechanism is correct; enabling it is clearly negative at tau=16; budget is a harm-dial; collapse is from the projection intervention, not environment/bug.

Does **not** establish: multi-seed generality; the E001 alignment premise; CASA-default (E003); behavior at higher staleness; behavior at larger budgets or with intervention-shaping. These remain open, not refuted.

Cross-references: `reports/milestones/CASA-v1_single_seed_negative_retrospective.md`, `analysis/run_summaries/CASA-v1_E002_R002.md`, `analysis/comparisons/CASA-v1_E000_R002_vs_CASA-v1_E002_R002.md`.
