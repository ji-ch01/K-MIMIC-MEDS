"""
Lane B — Calibration analysis.

Loads all predictions_*.parquet files from the results directory and produces:
  - Reliability diagrams (calibration curves) for each model × scenario
  - Expected Calibration Error (ECE) with n_bins=10
  - Maximum Calibration Error (MCE)
  - A combined summary PNG and a per-model metrics JSON

Usage:
    python experiments/lane_b/calibration_plots.py \\
        --results_dir experiments/lane_b/results \\
        --output_dir  experiments/lane_b/results
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------

def ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error — weighted mean |acc - conf| per bin."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece_val = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        bin_acc  = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        ece_val += mask.sum() / len(y_true) * abs(bin_acc - bin_conf)
    return float(ece_val)


def mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Maximum Calibration Error — worst-bin |acc - conf|."""
    bins = np.linspace(0, 1, n_bins + 1)
    worst = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        gap = abs(y_true[mask].mean() - y_prob[mask].mean())
        worst = max(worst, gap)
    return float(worst)


def calibration_curve_data(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (bin_centers, fraction_positives, bin_counts)."""
    bins = np.linspace(0, 1, n_bins + 1)
    centers, frac_pos, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        counts.append(int(mask.sum()))
        if mask.sum() == 0:
            centers.append((lo + hi) / 2)
            frac_pos.append(np.nan)
        else:
            centers.append(y_prob[mask].mean())
            frac_pos.append(y_true[mask].mean())
    return np.array(centers), np.array(frac_pos), np.array(counts)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

LABELS = {
    "predictions_kmimic_within":    "XGBoost (within)",
    "predictions_mimic_to_kmimic":  "XGBoost (MIMIC→K-MIMIC)",
    "predictions_lr_kmimic_within": "LR (within)",
    "predictions_lr_mimic_to_kmimic": "LR (MIMIC→K-MIMIC)",
}

COLORS = {
    "predictions_kmimic_within":    "#2196F3",
    "predictions_mimic_to_kmimic":  "#F44336",
    "predictions_lr_kmimic_within": "#4CAF50",
    "predictions_lr_mimic_to_kmimic": "#FF9800",
}


def plot_all(pred_files: list[Path], output_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("matplotlib not installed — skipping plots. Run: pip install matplotlib")
        return

    n = len(pred_files)
    fig = plt.figure(figsize=(6 * n, 9))
    gs = gridspec.GridSpec(2, n, height_ratios=[3, 1], hspace=0.35, wspace=0.3)

    summary = []

    for col, path in enumerate(sorted(pred_files, key=lambda p: p.stem)):
        df = pd.read_parquet(path)
        y_true = df["label"].values.astype(int)
        y_prob = df["prob"].values.astype(float)

        stem  = path.stem
        label = LABELS.get(stem, stem)
        color = COLORS.get(stem, "#9C27B0")

        ece_val = ece(y_true, y_prob)
        mce_val = mce(y_true, y_prob)
        centers, frac, counts = calibration_curve_data(y_true, y_prob)

        summary.append({
            "file": stem,
            "n": int(len(y_true)),
            "n_pos": int(y_true.sum()),
            "ece": round(ece_val, 4),
            "mce": round(mce_val, 4),
        })

        # -- Reliability diagram --
        ax_cal = fig.add_subplot(gs[0, col])
        ax_cal.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        valid = ~np.isnan(frac)
        ax_cal.plot(centers[valid], frac[valid], "o-", color=color, lw=2,
                    markersize=7, label=label)
        ax_cal.fill_between(
            centers[valid], frac[valid], centers[valid],
            alpha=0.12, color=color
        )
        ax_cal.set_xlim(0, 1)
        ax_cal.set_ylim(0, 1)
        ax_cal.set_xlabel("Mean predicted probability", fontsize=10)
        ax_cal.set_ylabel("Fraction of positives", fontsize=10)
        ax_cal.set_title(f"{label}\nECE={ece_val:.3f}  MCE={mce_val:.3f}", fontsize=10)
        ax_cal.legend(fontsize=8, loc="upper left")
        ax_cal.grid(alpha=0.3)

        # -- Prediction histogram --
        ax_hist = fig.add_subplot(gs[1, col])
        ax_hist.hist(y_prob[y_true == 0], bins=20, alpha=0.6, color="#90CAF9",
                     label="Negative", density=True)
        ax_hist.hist(y_prob[y_true == 1], bins=20, alpha=0.7, color=color,
                     label="Positive", density=True)
        ax_hist.set_xlabel("Predicted probability", fontsize=9)
        ax_hist.set_ylabel("Density", fontsize=9)
        ax_hist.set_title(f"Score distribution\n(n={len(y_true)}, pos={y_true.sum()})", fontsize=9)
        ax_hist.legend(fontsize=8)
        ax_hist.grid(alpha=0.3)

    fig.suptitle("K-MIMIC Mortality — Calibration Analysis", fontsize=13, fontweight="bold", y=1.01)
    out_path = output_dir / "calibration_plots.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="experiments/lane_b/results")
    parser.add_argument("--output_dir",  default="experiments/lane_b/results")
    parser.add_argument("--n_bins", type=int, default=10)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(results_dir.glob("predictions_*.parquet"))
    if not pred_files:
        print(f"No predictions_*.parquet files found in {results_dir}")
        return

    print(f"Found {len(pred_files)} prediction file(s):")
    for p in pred_files:
        print(f"  {p.name}")

    # Text summary even without matplotlib
    print("\n--- Calibration metrics ---")
    summary_rows = []
    for path in pred_files:
        df    = pd.read_parquet(path)
        y_true = df["label"].values.astype(int)
        y_prob = df["prob"].values.astype(float)
        row = {
            "file":  path.stem,
            "n":     int(len(y_true)),
            "n_pos": int(y_true.sum()),
            "ece":   round(ece(y_true, y_prob, args.n_bins), 4),
            "mce":   round(mce(y_true, y_prob, args.n_bins), 4),
        }
        summary_rows.append(row)
        print(f"  {path.stem:<42}  ECE={row['ece']:.4f}  MCE={row['mce']:.4f}")

    out_json = output_dir / "calibration_metrics.json"
    with open(out_json, "w") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"\nCalibration metrics saved to {out_json}")

    plot_all(pred_files, output_dir)


if __name__ == "__main__":
    main()
