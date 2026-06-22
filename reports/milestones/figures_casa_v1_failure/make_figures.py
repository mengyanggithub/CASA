#!/usr/bin/env python3
"""Generate CASA-v1 failure-analysis figures from packaged manual-run CSVs.

All four runs share: Qwen2.5-Math-7B / GSM8K train / MATH-500 eval / GRPO /
tau=16 / data_loader_seed=42 / same fixed CASA code. The only differences are
the CASA knobs (use_casa, casa_apply_projection, casa_budget).

Output: PNG figures into this directory.
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS_DIR = os.path.join(ROOT, "results", "manual_runs")
OUT = os.path.dirname(os.path.abspath(__file__))

RUNS = {
    "E000_R002 baseline (proj off)":      ("CASA-v1_E000_R002", "#1f77b4", "-"),
    "E002_R003 control (proj off)":       ("CASA-v1_E002_R003", "#2ca02c", "-"),
    "E002_R002 proj ON, budget=0":        ("CASA-v1_E002_R002", "#d62728", "-"),
    "E002_R004 proj ON, budget=0.05":     ("CASA-v1_E002_R004", "#ff7f0e", "-"),
}

EVAL = "val-core/HuggingFaceH4/MATH-500/acc/mean@1"

def load(run_id):
    return pd.read_csv(os.path.join(RUNS_DIR, run_id, "training_metrics.csv"))

dfs = {label: load(rid) for label, (rid, _, _) in RUNS.items()}


def series(df, col):
    s = df[["step", col]].dropna()
    return s["step"].values, s[col].values


# ---------------------------------------------------------------------------
# Figure 1: MATH-500 eval accuracy — the headline failure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.2))
for label, (rid, color, ls) in RUNS.items():
    x, y = series(dfs[label], EVAL)
    ax.plot(x, y, color=color, ls=ls, marker="o", ms=3, lw=1.8, label=label)
ax.axhline(0.63, color="gray", ls=":", lw=1, alpha=0.7)
ax.annotate("start ~0.63", (2, 0.63), color="gray", fontsize=8, va="bottom")
ax.axvspan(140, 165, color="red", alpha=0.06)
ax.annotate("proj-ON collapse\nzone (step 140-160)", (152, 0.35), color="#d62728",
            fontsize=9, ha="center")
ax.set_xlabel("training step")
ax.set_ylabel("MATH-500 accuracy (mean@1)")
ax.set_title("CASA-v1: MATH-500 eval accuracy\nProjection-on arms collapse (b=0) or stay net-negative (b=0.05)")
ax.set_ylim(-0.02, 0.82)
ax.grid(alpha=0.3)
ax.legend(loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_eval_accuracy.png"), dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 2x2 stability panel — the metric CASA was meant to improve got worse
# ---------------------------------------------------------------------------
panels = [
    ("rollout_corr/kl", "stale rollout-vs-current KL", "log"),
    ("actor/grad_norm", "actor grad_norm", "log"),
    ("actor/ppo_kl", "actor PPO KL", "log"),
    ("response_length/clip_ratio", "response-length clip ratio", "linear"),
]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, (col, title, yscale) in zip(axes.ravel(), panels):
    for label, (rid, color, ls) in RUNS.items():
        if col not in dfs[label].columns:
            continue
        x, y = series(dfs[label], col)
        ax.plot(x, y, color=color, ls=ls, lw=1.4, label=label, alpha=0.9)
    ax.set_title(title)
    ax.set_xlabel("training step")
    if yscale == "log":
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=8, loc="upper left")
fig.suptitle("CASA-v1 stability metrics: projection-ON arms are the WORST, projection-OFF control the BEST",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(OUT, "fig2_stability_panel.png"), dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: cost — throughput regression on the projection path
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
for label, (rid, color, ls) in RUNS.items():
    if "perf/throughput" not in dfs[label].columns:
        continue
    x, y = series(dfs[label], "perf/throughput")
    ax.plot(x, y, color=color, ls=ls, lw=1.4, label=label, alpha=0.9)
ax.set_xlabel("training step")
ax.set_ylabel("throughput (tok/s)")
ax.set_title("CASA-v1: training throughput\nProjection path pays ~-34% (extra drift backward + temp optimizer step)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_throughput.png"), dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: mechanism IS correct — drift_pred before vs after (proj-ON runs)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
proj_runs = [
    ("E002_R002 budget=0", "CASA-v1_E002_R002"),
    ("E002_R004 budget=0.05", "CASA-v1_E002_R004"),
]
for ax, (label, rid) in zip(axes, proj_runs):
    df = load(rid)
    xb, yb = series(df, "casa/drift_pred_before")
    xa, ya = series(df, "casa/drift_pred_after")
    ax.plot(xb, yb, color="#d62728", lw=1.3, label="drift_pred_before  (d^T u0)")
    ax.plot(xa, ya, color="#1f77b4", lw=1.3, label="drift_pred_after   (d^T u*)")
    budget = 0.0 if "R002" in rid else 0.05
    ax.axhline(budget, color="black", ls="--", lw=1, label=f"budget b_B = {budget}")
    ax.set_title(f"{label}\nprojection enforces drift_after <= b_B")
    ax.set_xlabel("training step")
    ax.set_ylabel("predicted stale-drift increment")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("CASA-v1 mechanism check: the projection arithmetic is CORRECT (constraint enforced every step)",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUT, "fig4_mechanism_drift.png"), dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: budget = monotone harm-dial (projection_rate / strength + eval)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
# left: projection rate for the two budgets
ax = axes[0]
for label, rid, color in [("budget=0 (R002)", "CASA-v1_E002_R002", "#d62728"),
                          ("budget=0.05 (R004)", "CASA-v1_E002_R004", "#ff7f0e")]:
    df = load(rid)
    x, y = series(df, "casa/projection_rate")
    ax.plot(x, y, color=color, lw=1.3, label=label)
ax.set_title("projection_rate: fraction of steps the constraint fires\nb=0 fires almost always (0.87); b=0.05 (0.49)")
ax.set_xlabel("training step")
ax.set_ylabel("projection_rate")
ax.set_ylim(-0.05, 1.05)
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
# right: eval for the two budgets to show harm-dial direction
ax = axes[1]
for label, rid, color in [("baseline (R002 off)", "CASA-v1_E000_R002", "#1f77b4"),
                          ("budget=0 (R002)", "CASA-v1_E002_R002", "#d62728"),
                          ("budget=0.05 (R004)", "CASA-v1_E002_R004", "#ff7f0e")]:
    df = load(rid)
    x, y = series(df, EVAL)
    ax.plot(x, y, color=color, lw=1.6, marker="o", ms=3, label=label)
ax.set_title("eval vs budget: 0 -> full collapse, 0.05 -> net-negative-but-alive\nbudget is a monotone harm-dial")
ax.set_xlabel("training step")
ax.set_ylabel("MATH-500 accuracy")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_budget_harmdial.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 6: staleness degradation — tau16 vs tau64 baseline (NEW E000_R003)
# ---------------------------------------------------------------------------
STALE = {
    "baseline tau=16 (E000_R002)":      ("CASA-v1_E000_R002", "#1f77b4"),
    "baseline tau=64 (E000_R003)":      ("CASA-v1_E000_R003", "#9467bd"),
    "diag tau=16 (E001_R003)":          ("CASA-v1_E001_R003", "#17becf"),
    "diag tau=64 (E001_R001)":          ("CASA-v1_E001_R001", "#e377c2"),
}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
for label, (rid, color) in STALE.items():
    x, y = series(load(rid), EVAL)
    ax.plot(x, y, color=color, marker="o", ms=3, lw=1.6, label=label)
ax.set_title("MATH-500 eval: staleness headroom\ntau=64 degrades modestly vs tau=16 (projection OFF everywhere)")
ax.set_xlabel("training step"); ax.set_ylabel("MATH-500 accuracy")
ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
for label, (rid, color) in STALE.items():
    df = load(rid)
    if "rollout_corr/kl" in df.columns:
        x, y = series(df, "rollout_corr/kl")
        ax.plot(x, y, color=color, lw=1.3, label=label, alpha=0.85)
ax.set_yscale("log")
ax.set_title("stale rollout-vs-current KL\nhigher at tau=64 = more instability headroom for a stability method")
ax.set_xlabel("training step"); ax.set_ylabel("rollout_corr/kl (log)")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig6_staleness_headroom.png"), dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7: the alignment-premise observability gap (corrected)
#   The core CASA premise needs the *natural* (un-projected) alignment m_B(u0).
#   No run provides it: diagnostic-only never builds u0 (alignment=0); the only
#   runs that DO log alignment are projection-ON runs, where the update is
#   altered and the run collapses -> cannot observe natural alignment->instability.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# left: matrix of which key fields are observable, per run type
ax = axes[0]
run_types = [
    ("E000 baseline\n(proj off, diag off)", "CASA-v1_E000_R002"),
    ("E001 diagnostic\n(proj off, diag on)", "CASA-v1_E001_R001"),
    ("E002 proj ON b=0", "CASA-v1_E002_R002"),
    ("E002 proj ON b=0.05", "CASA-v1_E002_R004"),
]
fields = ["huber_k3_drift", "drift_pred_before\n(= m_B(u0))",
          "alignment\n(= A_B(u0))", "update built (u0)?", "update unaltered?"]
cell = np.zeros((len(run_types), len(fields)))  # 0 missing, 1 present, 2 present-but-confounded
txt = [["" for _ in fields] for _ in run_types]
for i, (lab, rid) in enumerate(run_types):
    df = load(rid)
    has = lambda c: (c in df.columns) and bool((df[c].dropna() != 0).any())
    # huber drift
    cell[i, 0] = 1 if has("casa/huber_k3_drift") else 0
    txt[i][0] = "yes" if cell[i, 0] else "—"
    # drift_pred_before (needs u0)
    cell[i, 1] = 1 if has("casa/drift_pred_before") else 0
    txt[i][1] = "yes" if cell[i, 1] else "0"
    # alignment (needs u0)
    al = has("casa/alignment")
    proj_on = "E002" in rid
    cell[i, 2] = (2 if proj_on else 1) if al else 0
    txt[i][2] = ("yes*" if proj_on else "yes") if al else "0"
    # u0 built?
    u0 = al
    cell[i, 3] = (2 if proj_on else 1) if u0 else 0
    txt[i][3] = "yes" if u0 else "no"
    # update unaltered (natural)? projection-on alters it
    cell[i, 4] = 0 if proj_on else 1
    txt[i][4] = "no (altered)" if proj_on else "yes"
cmap = mcolors.ListedColormap(["#d62728", "#2ca02c", "#ff7f0e"])
ax.imshow(cell, cmap=cmap, vmin=0, vmax=2, aspect="auto")
ax.set_xticks(range(len(fields)))
ax.set_xticklabels(fields, fontsize=8)
ax.set_yticks(range(len(run_types)))
ax.set_yticklabels([r[0] for r in run_types], fontsize=8)
for i in range(len(run_types)):
    for j in range(len(fields)):
        ax.text(j, i, txt[i][j], ha="center", va="center", color="white", fontsize=8, fontweight="bold")
ax.set_title("Observability of the alignment premise\n"
             "green=clean  orange=present-but-confounded(*proj alters update)  red=missing")

# right: alignment IS logged on proj-ON runs, but small & the run collapses
ax = axes[1]
for lab, rid, color in [("E002 b=0 (R002)", "CASA-v1_E002_R002", "#d62728"),
                        ("E002 b=0.05 (R004)", "CASA-v1_E002_R004", "#ff7f0e")]:
    df = load(rid)
    x, y = series(df, "casa/alignment")
    ax.plot(x, y, color=color, lw=1.3, label=f"{lab}  alignment A_B(u0)")
ax.axhline(0, color="gray", lw=0.8, ls=":")
ax.set_title("alignment A_B(u0) is only logged when projection is ON\n"
             "small positive (0.05-0.08 mean); but these are the COLLAPSING arms\n"
             "-> natural (un-projected) alignment->instability link stays unobserved")
ax.set_xlabel("training step")
ax.set_ylabel("casa/alignment (M-cosine, range [-1,1])")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig7_alignment_premise_gap.png"), dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8: drift IS learning — the natural update almost always increases drift
#   drift_pred_before = d_B^T u0 > 0 on ~99% of steps. Projecting drift away at
#   low staleness therefore removes the learning signal itself.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
for lab, rid, color in [("E002 b=0 (R002)", "CASA-v1_E002_R002", "#d62728"),
                        ("E002 b=0.05 (R004)", "CASA-v1_E002_R004", "#ff7f0e")]:
    df = load(rid)
    x, y = series(df, "casa/drift_pred_before")
    ax.plot(x, y, color=color, lw=1.2, label=lab, alpha=0.9)
    rate = (df["casa/drift_pred_before"].dropna() > 0).mean()
    ax.plot([], [], " ", label=f"   {lab}: >0 on {rate*100:.1f}% of steps")
ax.axhline(0, color="black", lw=1, ls="--")
ax.set_yscale("symlog")
ax.set_title("drift_pred_before = d_B^T u0  (natural optimizer update)\n"
             "positive on ~99% of steps -> the update almost ALWAYS increases\n"
             "behavior-current drift. At low staleness, drift = learning.")
ax.set_xlabel("training step")
ax.set_ylabel("drift_pred_before (symlog)")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="upper right")

# right: the two distinct collapse modes
ax = axes[1]
modes = {
    "baseline (R002)": ("CASA-v1_E000_R002", "#1f77b4"),
    "proj off (R003)": ("CASA-v1_E002_R003", "#2ca02c"),
    "proj b=0 (R002)": ("CASA-v1_E002_R002", "#d62728"),
    "proj b=0.05 (R004)": ("CASA-v1_E002_R004", "#ff7f0e"),
}
labels_m = list(modes.keys())
ent_max = []
gn_max = []
pk_max = []
for lab in labels_m:
    rid, _ = modes[lab]
    df = load(rid)
    ent_max.append(df["actor/entropy"].dropna().max() if "actor/entropy" in df else 0)
    gn_max.append(df["actor/grad_norm"].dropna().max() if "actor/grad_norm" in df else 0)
    pk_max.append(df["actor/ppo_kl"].dropna().max() if "actor/ppo_kl" in df else 0)
xpos = np.arange(len(labels_m))
w = 0.26
# normalize each metric to its own max for visual comparison, annotate raw values
def norm(v):
    m = max(v)
    return [x / m for x in v]
ax.bar(xpos - w, norm(ent_max), w, label="entropy max", color="#9467bd")
ax.bar(xpos, norm(gn_max), w, label="grad_norm max", color="#8c564b")
ax.bar(xpos + w, norm(pk_max), w, label="ppo_kl max", color="#e377c2")
for k, v in enumerate(ent_max):
    ax.text(xpos[k] - w, norm(ent_max)[k] + 0.02, f"{v:.1f}", ha="center", fontsize=7)
for k, v in enumerate(gn_max):
    ax.text(xpos[k], norm(gn_max)[k] + 0.02, f"{v:.0f}", ha="center", fontsize=7)
for k, v in enumerate(pk_max):
    ax.text(xpos[k] + w, norm(pk_max)[k] + 0.02, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(xpos)
ax.set_xticklabels(labels_m, fontsize=8, rotation=10)
ax.set_ylabel("normalized to per-metric max")
ax.set_ylim(0, 1.18)
ax.set_title("Two DISTINCT failure modes (raw max annotated)\n"
             "b=0: entropy blow-up (starvation -> long-response degenerate)\n"
             "b=0.05: grad_norm / ppo_kl blow-up (optimization destabilized)")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig8_drift_is_learning.png"), dpi=130)
plt.close(fig)

print("Wrote figures to", OUT)
for f in sorted(os.listdir(OUT)):
    if f.endswith(".png"):
        print("  ", f)
