"""Bootstrap 95% CIs for Lane B (XGBoost) benchmark metrics.

Usage:
    python bootstrap.py

Reads saved predictions from experiments/lane_b/results/ and outputs
point estimates + 95% bootstrap CIs for AUROC, AUPRC, and Brier score.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

N_BOOTSTRAP = 2000
SEED = 42
rng = np.random.default_rng(SEED)


def bootstrap_ci(y_true, y_prob, metric_fn, n=N_BOOTSTRAP, ci=0.95):
    """Return (point_estimate, lower, upper) via percentile bootstrap."""
    point = metric_fn(y_true, y_prob)
    scores = []
    idx = np.arange(len(y_true))
    for _ in range(n):
        sample = rng.choice(idx, size=len(idx), replace=True)
        yt, yp = y_true[sample], y_prob[sample]
        if len(np.unique(yt)) < 2:
            continue  # skip degenerate resamples (no positives or no negatives)
        scores.append(metric_fn(yt, yp))
    alpha = (1 - ci) / 2
    lo = np.percentile(scores, 100 * alpha)
    hi = np.percentile(scores, 100 * (1 - alpha))
    return point, lo, hi


def paired_bootstrap_delta(y_true, prob_a, prob_b, metric_fn, n=N_BOOTSTRAP, ci=0.95):
    """Bootstrap CI for metric(a) - metric(b), resampling patients jointly
    (same resample index applied to both models) so the paired structure
    of evaluating on the same held-out cohort is preserved."""
    point = metric_fn(y_true, prob_a) - metric_fn(y_true, prob_b)
    deltas = []
    idx = np.arange(len(y_true))
    for _ in range(n):
        sample = rng.choice(idx, size=len(idx), replace=True)
        yt = y_true[sample]
        if len(np.unique(yt)) < 2:
            continue  # skip degenerate resamples (no positives or no negatives)
        deltas.append(metric_fn(yt, prob_a[sample]) - metric_fn(yt, prob_b[sample]))
    alpha = (1 - ci) / 2
    lo = np.percentile(deltas, 100 * alpha)
    hi = np.percentile(deltas, 100 * (1 - alpha))
    return point, lo, hi


def fmt(point, lo, hi):
    return f"{point:.3f} [{lo:.3f}-{hi:.3f}]"


models = {
    "XGBoost (K-MIMIC within)":         "experiments/lane_b/results/predictions_kmimic_within.parquet",
    "XGBoost (K-MIMIC within, 73-ft)":  "experiments/lane_b/results/predictions_kmimic_within_shared73.parquet",
    "XGBoost (MIMIC-IV->K-MIMIC)":       "experiments/lane_b/results/predictions_mimic_to_kmimic.parquet",
}

print(f"Bootstrap 95% CIs  (n_bootstrap={N_BOOTSTRAP}, seed={SEED})\n")
print(f"{'Model':<30}  {'AUROC':^22}  {'AUPRC':^22}  {'Brier':^22}")
print("-" * 95)

results = {}
for name, path in models.items():
    df = pd.read_parquet(path)
    y_true = df["label"].values.astype(int)
    y_prob = df["prob"].values.astype(float)

    auroc  = bootstrap_ci(y_true, y_prob, roc_auc_score)
    auprc  = bootstrap_ci(y_true, y_prob, average_precision_score)
    brier  = bootstrap_ci(y_true, y_prob,
                          lambda yt, yp: brier_score_loss(yt, yp))

    results[name] = dict(auroc=auroc, auprc=auprc, brier=brier)
    print(f"{name:<30}  {fmt(*auroc):^22}  {fmt(*auprc):^22}  {fmt(*brier):^22}")

print()
print("Notes:")
print(f"  n_patients = {len(df)}, n_positives = {y_true.sum()}")
print("  Degenerate bootstrap resamples (no positives) are skipped.")
print("  meds-torch CIs not computed (no saved per-patient predictions).")

# Save for paper
import json
out = {}
for name, v in results.items():
    out[name] = {
        metric: {"point": round(vals[0], 4), "ci_lo": round(vals[1], 4), "ci_hi": round(vals[2], 4)}
        for metric, vals in v.items()
    }
with open("experiments/lane_b/results/bootstrap_ci.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved to experiments/lane_b/results/bootstrap_ci.json")

# ---------------------------------------------------------------------------
# Paired bootstrap for within-dataset vs. cross-cohort transfer delta.
# Both models are evaluated on the same 102 held-out patients, so resampling
# patients once per iteration and taking the difference (rather than
# comparing two independent marginal CIs) correctly propagates the shared
# evaluation set through to the delta's uncertainty.
#
# The raw within(77ft)-vs-transfer(73ft) delta confounds two effects: the
# within-dataset model sees 4 more features than the transfer model ever
# could (K-MIMIC-only features have no MIMIC-IV counterpart), so some of
# the gap could be "fewer features" rather than "cross-cohort shift". We
# decompose it via a third model — within-dataset K-MIMIC trained on only
# the 73 shared features — into:
#   delta_feature_loss  = within(77ft)      - within(73ft)   [feature parity]
#   delta_transfer      = within(73ft)      - transfer(73ft) [genuine transfer]
# which sum exactly to the original delta_auroc/delta_auprc below.
# ---------------------------------------------------------------------------
within_df   = pd.read_parquet(models["XGBoost (K-MIMIC within)"])
within73_df = pd.read_parquet(models["XGBoost (K-MIMIC within, 73-ft)"])
transfer_df = pd.read_parquet(models["XGBoost (MIMIC-IV->K-MIMIC)"])
merged = within_df[["subject_id", "label", "prob"]].merge(
    within73_df[["subject_id", "prob"]], on="subject_id", suffixes=("", "_within73"),
).merge(
    transfer_df[["subject_id", "prob"]], on="subject_id", suffixes=("_within", "_transfer"),
)
assert len(merged) == len(within_df) == len(within73_df) == len(transfer_df), \
    "predictions did not align 1:1 on subject_id"

y_true    = merged["label"].values.astype(int)
prob_w    = merged["prob_within"].values.astype(float)
prob_w73  = merged["prob_within73"].values.astype(float)
prob_t    = merged["prob_transfer"].values.astype(float)

delta_auroc = paired_bootstrap_delta(y_true, prob_w, prob_t, roc_auc_score)
delta_auprc = paired_bootstrap_delta(y_true, prob_w, prob_t, average_precision_score)

delta_feature_auroc = paired_bootstrap_delta(y_true, prob_w, prob_w73, roc_auc_score)
delta_feature_auprc = paired_bootstrap_delta(y_true, prob_w, prob_w73, average_precision_score)

delta_transfer_auroc = paired_bootstrap_delta(y_true, prob_w73, prob_t, roc_auc_score)
delta_transfer_auprc = paired_bootstrap_delta(y_true, prob_w73, prob_t, average_precision_score)

print("\nPaired bootstrap: within-dataset minus cross-cohort transfer (same 102 patients)")
print(f"  Delta AUROC = {fmt(*delta_auroc)}")
print(f"  Delta AUPRC = {fmt(*delta_auprc)}")
print("\nDecomposition: within(77ft) - within(73ft) [feature loss]")
print(f"  Delta AUROC = {fmt(*delta_feature_auroc)}")
print(f"  Delta AUPRC = {fmt(*delta_feature_auprc)}")
print("\nDecomposition: within(73ft) - transfer(73ft) [genuine cross-cohort transfer]")
print(f"  Delta AUROC = {fmt(*delta_transfer_auroc)}")
print(f"  Delta AUPRC = {fmt(*delta_transfer_auprc)}")

def _delta_dict(d):
    return {"point": round(d[0], 4), "ci_lo": round(d[1], 4), "ci_hi": round(d[2], 4)}

paired_out = {
    "delta_auroc": _delta_dict(delta_auroc),
    "delta_auprc": _delta_dict(delta_auprc),
    "delta_feature_loss_auroc": _delta_dict(delta_feature_auroc),
    "delta_feature_loss_auprc": _delta_dict(delta_feature_auprc),
    "delta_transfer_auroc": _delta_dict(delta_transfer_auroc),
    "delta_transfer_auprc": _delta_dict(delta_transfer_auprc),
    "n_bootstrap": N_BOOTSTRAP,
    "seed": SEED,
    "n_patients": int(len(merged)),
    "n_positives": int(y_true.sum()),
    "note": "Paired percentile bootstrap: same patient resample applied to both models' predictions each "
            "iteration. delta_feature_loss = within(77ft) - within(73ft); delta_transfer = within(73ft) - "
            "transfer(73ft); the two sum to delta_auroc/delta_auprc.",
}
with open("experiments/lane_b/results/paired_bootstrap_delta.json", "w") as f:
    json.dump(paired_out, f, indent=2)
print("Saved to experiments/lane_b/results/paired_bootstrap_delta.json")
