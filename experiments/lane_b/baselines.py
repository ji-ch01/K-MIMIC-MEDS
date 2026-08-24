"""
Lane B — Logistic Regression baseline.

Runs the same two evaluation scenarios as train_xgb.py (within-dataset and
cross-cohort) using a regularised Logistic Regression with StandardScaler.
This acts as a sanity-check: if XGBoost only matches LR, the gain from
gradient boosting is negligible on this dataset.

Outputs (appended / merged with results/metrics.json):
  metrics_lr.json                  LR metric table
  predictions_lr_kmimic_within.parquet
  predictions_lr_mimic_to_kmimic.parquet   (if MIMIC features are present)

Usage:
    python experiments/lane_b/baselines.py \\
        --kmimic_features experiments/lane_b/features/kmimic \\
        --mimic_features  experiments/lane_b/features/mimic \\
        --output_dir      experiments/lane_b/results
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data helpers  (same logic as train_xgb.py)
# ---------------------------------------------------------------------------

def load_split(features_dir: Path, split: str) -> pd.DataFrame | None:
    path = features_dir / f"features_{split}.parquet"
    if not path.exists():
        log.warning(f"Missing: {path}")
        return None
    return pd.read_parquet(path)


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = {"subject_id", "prediction_time", "label", "split", "age", "sex_male"}
    return [c for c in df.columns if c not in exclude]


def prepare_xy(df: pd.DataFrame):
    feature_cols = get_feature_cols(df)
    extra = [c for c in ["age", "sex_male"] if c in df.columns]
    all_cols = extra + feature_cols
    X = df[all_cols].fillna(0).values.astype(np.float32)
    y = df["label"].values.astype(np.int32)
    return X, y, all_cols


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_prob, label: str = "") -> dict:
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        log.warning(f"{label}: no label variation.")
        return {"auroc": None, "auprc": None, "brier": None, "calib_slope": None,
                "n": int(len(y_true)), "n_pos": int(y_true.sum())}

    metrics = {
        "auroc":      float(roc_auc_score(y_true, y_prob)),
        "auprc":      float(average_precision_score(y_true, y_prob)),
        "brier":      float(brier_score_loss(y_true, y_prob)),
        "n":          int(len(y_true)),
        "n_pos":      int(y_true.sum()),
        "prevalence": float(y_true.mean()),
    }

    try:
        eps = 1e-6
        logit = np.log(np.clip(y_prob, eps, 1 - eps) / (1 - np.clip(y_prob, eps, 1 - eps)))
        lr_cal = LogisticRegression(fit_intercept=True, max_iter=1000)
        lr_cal.fit(logit.reshape(-1, 1), y_true)
        metrics["calib_slope"] = float(lr_cal.coef_[0][0])
    except Exception:
        metrics["calib_slope"] = None

    return metrics


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        # class_weight='balanced' mirrors XGBoost's scale_pos_weight logic.
        # C=0.1 adds regularisation appropriate for ~75 features on ~800 samples.
        ("lr", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        )),
    ])


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> dict:
    log.info(f"\n{'='*60}")
    log.info(f"LR Experiment: {name}")
    log.info(f"{'='*60}")

    X_train, y_train, cols = prepare_xy(train_df)
    X_test,  y_test,  _    = prepare_xy(test_df)

    pos = y_train.sum()
    log.info(f"  Train: {len(y_train):,} samples, {int(pos)} positives")

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    overall = compute_metrics(y_test, y_prob, label=name)

    log.info(f"  AUROC={overall.get('auroc', 'N/A'):.4f}  "
             f"AUPRC={overall.get('auprc', 'N/A'):.4f}  "
             f"Brier={overall.get('brier', 'N/A'):.4f}")

    preds_df = test_df[["subject_id", "prediction_time", "label"]].copy()
    preds_df["prob"] = y_prob.astype(np.float32)
    preds_df.to_parquet(output_dir / f"predictions_lr_{name}.parquet", index=False)

    # Coefficient magnitudes as a rough feature importance proxy
    lr_step = model.named_steps["lr"]
    importance = dict(zip(cols, np.abs(lr_step.coef_[0])))
    top10 = dict(sorted(importance.items(), key=lambda x: -x[1])[:10])
    log.info(f"  Top |coef|: {list(top10.keys())[:10]}")

    return {
        "name": f"lr_{name}",
        "overall": overall,
        "coef_top10": {k: float(v) for k, v in top10.items()},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kmimic_features", required=True)
    parser.add_argument("--mimic_features",  default=None)
    parser.add_argument("--output_dir", default="experiments/lane_b/results")
    parser.add_argument("--skip_cross_cohort", action="store_true")
    args = parser.parse_args()

    kmimic_dir = Path(args.kmimic_features)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    km_train  = load_split(kmimic_dir, "train")
    km_tuning = load_split(kmimic_dir, "tuning")
    km_test   = load_split(kmimic_dir, "held_out")
    if km_train is None or km_test is None:
        raise FileNotFoundError("K-MIMIC train or held_out features not found.")

    # Use train+tuning together for LR (no early stopping needed)
    if km_tuning is not None:
        km_train_full = pd.concat([km_train, km_tuning], ignore_index=True)
    else:
        km_train_full = km_train

    log.info(f"K-MIMIC: {len(km_train_full):,} train, {len(km_test):,} test")

    all_results = []

    result_km = run_experiment("kmimic_within", km_train_full, km_test, output_dir)
    all_results.append(result_km)

    if not args.skip_cross_cohort and args.mimic_features:
        mimic_dir = Path(args.mimic_features)
        m_train  = load_split(mimic_dir, "train")
        m_tuning = load_split(mimic_dir, "tuning")

        if m_train is not None:
            if m_tuning is not None:
                m_train_full = pd.concat([m_train, m_tuning], ignore_index=True)
            else:
                m_train_full = m_train

            # Align to shared features
            km_feat = set(get_feature_cols(km_test)) | {"age", "sex_male"}
            m_feat  = set(get_feature_cols(m_train_full)) | {"age", "sex_male"}
            shared  = sorted(km_feat & m_feat)
            log.info(f"  Shared columns: {len(shared)}")

            def align(df):
                for c in shared:
                    if c not in df.columns:
                        df[c] = np.nan
                meta = [c for c in ["subject_id", "prediction_time", "label", "split"]
                        if c in df.columns]
                return df[meta + [c for c in shared if c in df.columns or c in meta]]

            result_cross = run_experiment(
                "mimic_to_kmimic", align(m_train_full), align(km_test), output_dir
            )
            all_results.append(result_cross)

    out_path = output_dir / "metrics_lr.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"\nLR metrics saved to {out_path}")

    print("\n" + "=" * 60)
    print(f"  {'Experiment':<28} {'AUROC':>8} {'AUPRC':>8} {'Brier':>8}")
    print("  " + "-" * 56)
    for r in all_results:
        m = r["overall"]
        auroc = f"{m['auroc']:.4f}" if m.get("auroc") is not None else "  N/A "
        auprc = f"{m['auprc']:.4f}" if m.get("auprc") is not None else "  N/A "
        brier = f"{m['brier']:.4f}" if m.get("brier") is not None else "  N/A "
        print(f"  {r['name']:<28} {auroc:>8} {auprc:>8} {brier:>8}")
    print("=" * 60)


if __name__ == "__main__":
    main()
