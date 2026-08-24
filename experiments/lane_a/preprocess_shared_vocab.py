#!/usr/bin/env python
"""Shared-vocabulary preprocessing for Lane A cross-cohort transfer.

Generalizes preprocess_kmimic.py to run on either cohort (K-MIMIC or
MIMIC-IV) and restrict + remap events onto the 9 clinical concepts shared
between them (experiments/concepts.yaml — the same crosswalk already used
by the Lane B benchmark and quantified in
experiments/lane_b/vocab_mapping_ablation.py).

Why this exists: meds-torch tokenizes each MEDS code as an index into a
learned embedding table. K-MIMIC's and MIMIC-IV's native code vocabularies
are almost entirely disjoint (0% exact-match, 5.4% via expert crosswalk),
so a transformer trained on one cohort's native vocab has no meaningful
embeddings for the other cohort's codes. Cross-cohort transfer therefore
requires both cohorts to be retensorized onto one FIXED, shared vocabulary
(the 9 concept names, same index order on both sides) before training —
this script does that. Unlike preprocess_kmimic.py's fit_vocabulary(),
which fits per-cohort from the data, the vocab here is hardcoded from
concepts.yaml so index i means the same concept in both cohorts' tensors.

Usage:
    python experiments/lane_a/preprocess_shared_vocab.py --cohort kmimic
    python experiments/lane_a/preprocess_shared_vocab.py --cohort mimic \\
        --max_train_subjects 35000
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from nested_ragged_tensors.ragged_numpy import JointNestedRaggedTensorDict

SPLITS = ["train", "tuning", "held_out"]

MIN_EVENTS_PER_SUBJECT = 10
OUTLIER_STD_CUTOFF = 4.5
SECONDS_PER_DAY = 86_400.0

COHORT_DEFAULTS = {
    "kmimic": {
        "meds_dir": "data/output",
        "out_dir": "data/kmimic_shared_tensors",
        "labels_path": "data/labels/inhospital_mortality_24h.parquet",
    },
    "mimic": {
        "meds_dir": "data/MEDS_cohort",
        "out_dir": "data/mimic_shared_tensors",
        "labels_path": "data/MEDS_cohort/tasks/mortality/in_hospital/first_24h.parquet",
    },
}


# ---------------------------------------------------------------------------
# Fixed shared vocabulary
# ---------------------------------------------------------------------------

STATIC_CONCEPTS = ["sex_male", "birth"]  # mirrors Lane B's static features (feature_extract.py)


def fixed_vocab(concepts_cfg: dict) -> dict[str, int]:
    """Same concept-name -> index mapping regardless of cohort, so index i
    means the same clinical concept in both cohorts' tensors. Includes the
    9 shared numeric concepts plus sex/birth (static) — meds-torch requires
    every subject to have a non-empty static schema entry, so these can't
    just be dropped the way the other ~190+ non-shared codes are."""
    km_concepts = set(concepts_cfg["kmimic"]["numeric_concepts"].keys())
    mm_concepts = set(concepts_cfg["mimic"]["numeric_concepts"].keys())
    if km_concepts != mm_concepts:
        raise ValueError(
            f"kmimic/mimic concept sets differ in concepts.yaml: "
            f"only-kmimic={km_concepts - mm_concepts}, only-mimic={mm_concepts - km_concepts}"
        )
    names = sorted(km_concepts | set(STATIC_CONCEPTS))
    return {name: i for i, name in enumerate(names)}


# ---------------------------------------------------------------------------
# Step 1+2 - load raw MEDS data AND restrict/remap onto the shared concept
# vocabulary in one lazy pass.
#
# MIMIC-IV's raw train split alone is ~580M events. Loading it eagerly
# (pl.read_parquet + concat) before filtering — the original approach —
# materializes the entire unfiltered cohort in RAM and OOM-killed a 60Gi
# pod. Only ~7% of events survive the concept filter, so scanning +
# filtering lazily (predicate pushed down, nothing unfiltered ever fully
# materialized) keeps peak memory proportional to the OUTPUT, not the input.
# ---------------------------------------------------------------------------

def build_remap_exprs(cohort_concepts: dict, vocab: dict[str, int]):
    """(match_mask, code_expr, value_expr) lazy expressions that together
    filter + remap events onto the fixed shared vocabulary in a single pass."""
    match_mask = pl.lit(False)
    code_expr = pl.lit(None, dtype=pl.Utf8)
    value_expr = pl.col("numeric_value")

    for concept, spec in cohort_concepts["numeric_concepts"].items():
        concept_mask = pl.lit(False)
        for p in spec["codes"]:
            concept_mask = concept_mask | (pl.col("code") == p) | pl.col("code").str.starts_with(p + "//")
        match_mask = match_mask | concept_mask
        code_expr = pl.when(concept_mask).then(pl.lit(str(vocab[concept]))).otherwise(code_expr)

        temp_f_codes = spec.get("temp_f_codes", [])
        if temp_f_codes:
            f_mask = concept_mask & pl.col("code").is_in(temp_f_codes) & pl.col("numeric_value").is_not_null()
            value_expr = pl.when(f_mask).then((pl.col("numeric_value") - 32) * 5.0 / 9.0).otherwise(value_expr)

    # Static events (sex, birth) — dropped by the concept filter above like
    # every other non-shared code, but meds-torch requires a non-empty
    # static schema entry per subject, so keep these two explicitly.
    sex_prefix = cohort_concepts["sex_code_prefix"]
    sex_mask = (pl.col("code") == sex_prefix) | pl.col("code").str.starts_with(sex_prefix + "//")
    match_mask = match_mask | sex_mask
    code_expr = pl.when(sex_mask).then(pl.lit(str(vocab["sex_male"]))).otherwise(code_expr)
    value_expr = (
        pl.when(sex_mask & pl.col("code").str.ends_with("//M")).then(1.0)
        .when(sex_mask & pl.col("code").str.ends_with("//F")).then(0.0)
        .otherwise(value_expr)
    )

    birth_code = cohort_concepts["birth_code"]
    birth_mask = pl.col("code") == birth_code
    match_mask = match_mask | birth_mask
    code_expr = pl.when(birth_mask).then(pl.lit(str(vocab["birth"]))).otherwise(code_expr)

    return match_mask, code_expr.alias("code"), value_expr.cast(pl.Float32).alias("numeric_value")


def load_and_remap_split(meds_dir: Path, split: str, cohort_concepts: dict, vocab: dict[str, int]) -> pl.DataFrame:
    split_dir = meds_dir / "data" / split
    if not any(split_dir.glob("*.parquet")):
        raise FileNotFoundError(f"No parquet files in {split_dir}/")
    match_mask, code_expr, value_expr = build_remap_exprs(cohort_concepts, vocab)
    lf = pl.scan_parquet(str(split_dir / "*.parquet")).filter(match_mask).with_columns([code_expr, value_expr])
    try:
        return lf.collect(engine="streaming")
    except TypeError:
        return lf.collect()


def load_and_remap_all(meds_dir: Path, cohort_concepts: dict, vocab: dict[str, int]) -> dict[str, pl.DataFrame]:
    return {s: load_and_remap_split(meds_dir, s, cohort_concepts, vocab) for s in SPLITS}


# ---------------------------------------------------------------------------
# Step 2b - drop subjects with zero dynamic events before prediction_time
# ---------------------------------------------------------------------------

def filter_empty_prediction_window(dfs: dict, labels_path: Path) -> dict:
    """meds-torch windows each labeled subject's sequence to events with
    time <= prediction_time (pytorch_dataset.get_task_indices_and_labels)
    and crashes with an IndexError deep in JointNestedRaggedTensorDict if
    that window is empty. With the full ~200-code vocab this never happens
    (something is always charted before the 24h cutoff); restricted to 9
    concepts it can, even for subjects with plenty of events overall if
    none of the kept concepts happen to be charted before prediction_time.
    Applied to every split, not just train, since tuning/held_out subjects
    hit the same code path."""
    labels = pl.read_parquet(labels_path).select(["subject_id", "prediction_time"]).unique(subset=["subject_id"])
    labeled_set = set(labels["subject_id"].to_list())

    out = {}
    for split, df in dfs.items():
        dynamic = df.filter(pl.col("time").is_not_null())
        has_valid_event = (
            dynamic.join(labels, on="subject_id", how="inner")
            .filter(pl.col("time") <= pl.col("prediction_time"))
            .select("subject_id").unique()
        )
        has_valid_set = set(has_valid_event["subject_id"].to_list())
        drop_set = labeled_set & set(df["subject_id"].unique().to_list()) - has_valid_set
        if drop_set:
            print(f"  {split}: dropping {len(drop_set)} labeled subjects with no dynamic "
                  f"event before prediction_time")
        out[split] = df.filter(~pl.col("subject_id").is_in(drop_set))
    return out


# ---------------------------------------------------------------------------
# Step 3 - optional subsampling of the train split (time-box large cohorts)
# ---------------------------------------------------------------------------

def subsample_train(dfs: dict, max_subjects: int, seed: int) -> dict:
    train = dfs["train"]
    subjects = train.select("subject_id").unique().sort("subject_id")
    if subjects.height <= max_subjects:
        return dfs
    sampled = subjects.sample(n=max_subjects, seed=seed)["subject_id"]
    out = dict(dfs)
    out["train"] = train.filter(pl.col("subject_id").is_in(sampled))
    return out


# ---------------------------------------------------------------------------
# Step 4 - compute train-set concept statistics
# ---------------------------------------------------------------------------

def compute_code_stats(train: pl.DataFrame) -> pl.DataFrame:
    numeric = train.filter(pl.col("numeric_value").is_not_null())
    stats = (
        train.group_by("code")
        .agg(
            pl.n_unique("subject_id").alias("n_subjects"),
            pl.len().alias("n_occurrences"),
        )
        .join(
            numeric.group_by("code").agg(
                pl.col("numeric_value").sum().alias("values_sum"),
                (pl.col("numeric_value") ** 2).sum().alias("values_sum_sqd"),
                pl.col("numeric_value").len().alias("values_n"),
            ),
            on="code",
            how="left",
        )
    )
    stats = stats.with_columns(
        (pl.col("values_sum") / pl.col("values_n")).alias("values_mean"),
    ).with_columns(
        (
            (pl.col("values_sum_sqd") / pl.col("values_n") - pl.col("values_mean") ** 2).clip(lower_bound=0)
            .sqrt()
        ).alias("values_std"),
    )
    return stats


# ---------------------------------------------------------------------------
# Step 5 - filter subjects with too few kept events (train split only)
# ---------------------------------------------------------------------------

def filter_subjects(dfs: dict) -> dict:
    out = {}
    train_valid = (
        dfs["train"]
        .group_by("subject_id")
        .agg(pl.len().alias("n_events"))
        .filter(pl.col("n_events") >= MIN_EVENTS_PER_SUBJECT)["subject_id"]
        .to_list()
    )
    train_valid_set = set(train_valid)
    for split, df in dfs.items():
        if split == "train":
            out[split] = df.filter(pl.col("subject_id").is_in(train_valid_set))
        else:
            out[split] = df
    return out


# ---------------------------------------------------------------------------
# Step 6 - occlude outliers (set to null)
# ---------------------------------------------------------------------------

def occlude_outliers(dfs: dict, stats: pl.DataFrame) -> dict:
    stats_with_bounds = stats.with_columns(
        (pl.col("values_mean") - OUTLIER_STD_CUTOFF * pl.col("values_std")).alias("lower"),
        (pl.col("values_mean") + OUTLIER_STD_CUTOFF * pl.col("values_std")).alias("upper"),
    ).select(["code", "lower", "upper"])

    out = {}
    for split, df in dfs.items():
        merged = df.join(stats_with_bounds, on="code", how="left")
        merged = merged.with_columns(
            pl.when(
                pl.col("numeric_value").is_not_null()
                & (
                    (pl.col("numeric_value") < pl.col("lower"))
                    | (pl.col("numeric_value") > pl.col("upper"))
                )
            )
            .then(None)
            .otherwise(pl.col("numeric_value"))
            .alias("numeric_value")
        ).drop(["lower", "upper"])
        out[split] = merged
    return out


# ---------------------------------------------------------------------------
# Step 7 - normalize numeric values (z-score from train stats)
# ---------------------------------------------------------------------------

def normalize(dfs: dict, stats: pl.DataFrame, vocab: dict[str, int]) -> dict:
    code_to_idx = pl.DataFrame(
        {"code": [str(i) for i in vocab.values()], "code_idx": list(vocab.values())}
    ).with_columns(pl.col("code_idx").cast(pl.Int64))

    norm_params = stats.select(["code", "values_mean", "values_std"])

    out = {}
    for split, df in dfs.items():
        d = (
            df.join(code_to_idx, on="code", how="left")
            .join(norm_params, on="code", how="left")
        )
        d = d.with_columns(
            pl.when(
                pl.col("numeric_value").is_not_null()
                & pl.col("values_std").is_not_null()
                & (pl.col("values_std") > 0)
            )
            .then(
                (pl.col("numeric_value") - pl.col("values_mean")) / pl.col("values_std")
            )
            .otherwise(pl.col("numeric_value"))
            .cast(pl.Float32)
            .alias("numeric_value")
        ).drop(["values_mean", "values_std"])
        out[split] = d
    return out


# ---------------------------------------------------------------------------
# Step 8 - tokenize: build schema files and event-sequence parquets
# ---------------------------------------------------------------------------

def tokenize(dfs: dict, out_dir: Path):
    schema_root = out_dir / "tokenization" / "schemas"
    event_root = out_dir / "tokenization" / "event_seqs"

    for split, df in dfs.items():
        schema_dir = schema_root / split
        event_dir = event_root / split
        schema_dir.mkdir(parents=True, exist_ok=True)
        event_dir.mkdir(parents=True, exist_ok=True)

        static = df.filter(pl.col("time").is_null())
        dynamic = df.filter(pl.col("time").is_not_null()).sort(["subject_id", "time"])

        static_by_subj = (
            static
            .group_by("subject_id", maintain_order=True)
            .agg(
                pl.col("code_idx").alias("code"),
                pl.col("numeric_value").alias("numeric_value"),
            )
        )
        schema_by_subj = (
            dynamic
            .group_by("subject_id", maintain_order=True)
            .agg(
                pl.col("time").min().alias("start_time"),
                pl.col("time").unique(maintain_order=True).alias("time"),
            )
        )
        all_subjects = df.select("subject_id").unique()
        schema = (
            all_subjects
            .join(static_by_subj, on="subject_id", how="left")
            .join(schema_by_subj, on="subject_id", how="left")
        )
        schema.write_parquet(schema_dir / "0.parquet", use_pyarrow=True)

        time_delta = (
            dynamic
            .with_columns(
                (
                    pl.col("time").diff().dt.total_seconds() / SECONDS_PER_DAY
                ).over("subject_id").cast(pl.Float32).alias("time_delta_days")
            )
        )

        event_seqs = (
            time_delta
            .group_by(["subject_id", "time"], maintain_order=True)
            .agg(
                pl.col("code_idx").alias("code"),
                pl.col("numeric_value").alias("numeric_value"),
                pl.col("time_delta_days").first().alias("time_delta_days"),
            )
            .group_by("subject_id", maintain_order=True)
            .agg(
                pl.col("time_delta_days"),
                pl.col("code"),
                pl.col("numeric_value"),
            )
        )
        event_seqs.write_parquet(event_dir / "0.parquet", use_pyarrow=True)


# ---------------------------------------------------------------------------
# Step 9 - tensorize: parquet event_seqs -> .nrt files
# ---------------------------------------------------------------------------

def _to_float32_list(series: pl.Series) -> list[float]:
    return [float(x) if x is not None else float("nan") for x in series.to_list()]


def _to_nested_int(series: pl.Series) -> list[list[int]]:
    return [list(row) for row in series.to_list()]


def _to_nested_float(series: pl.Series) -> list[list[float]]:
    result = []
    for row in series.to_list():
        result.append([float(x) if x is not None else float("nan") for x in row])
    return result


def tensorize(out_dir: Path):
    event_root = out_dir / "tokenization" / "event_seqs"
    data_root = out_dir / "data"

    for split in SPLITS:
        event_dir = event_root / split
        data_dir = data_root / split
        data_dir.mkdir(parents=True, exist_ok=True)

        for fp in sorted(event_dir.glob("*.parquet")):
            shard_name = fp.stem
            df = pl.read_parquet(fp)

            all_subjects = []
            for row in df.iter_rows(named=True):
                t = _to_float32_list(pl.Series(row["time_delta_days"]))
                if t and not np.isnan(t[0]):
                    t[0] = float("nan")

                codes = _to_nested_int(pl.Series(row["code"]))
                values = _to_nested_float(pl.Series(row["numeric_value"]))

                subj = JointNestedRaggedTensorDict(
                    raw_tensors={
                        "time_delta_days": t,
                        "code": codes,
                        "numeric_value": values,
                    }
                )
                all_subjects.append(subj)

            if not all_subjects:
                continue

            combined = JointNestedRaggedTensorDict.vstack(all_subjects)
            nrt_fp = data_dir / f"{shard_name}.nrt"
            if not nrt_fp.exists():
                combined.save(nrt_fp)
            print(f"  Saved {nrt_fp} ({len(all_subjects)} subjects)")


# ---------------------------------------------------------------------------
# Step 10 - write codes.parquet metadata
# ---------------------------------------------------------------------------

def write_metadata(vocab: dict[str, int], stats: pl.DataFrame, out_dir: Path):
    meta_dir = out_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    codes_df = (
        pl.DataFrame(
            {
                "code": list(vocab.keys()),
                "code/vocab_index": list(vocab.values()),
            }
        )
        .with_columns(pl.col("code/vocab_index").cast(pl.Int64))
        .join(
            stats.with_columns(pl.col("code").cast(pl.Int64))
            .select(["code", "n_subjects", "n_occurrences", "values_mean", "values_std"])
            .rename({"code": "code/vocab_index"}),
            on="code/vocab_index",
            how="left",
        )
    )
    codes_df.write_parquet(meta_dir / "codes.parquet", use_pyarrow=True)
    print(f"  Vocabulary ({len(vocab)} shared concepts): {vocab}")


def write_task_info(labels_path: Path, info_path: Path):
    df = pl.read_parquet(labels_path)
    n_pos = int(df["boolean_value"].sum())
    n_total = len(df)
    info = {
        "n_subjects": n_total,
        "n_positive": n_pos,
        "n_negative": n_total - n_pos,
        "positive_prevalence": n_pos / n_total if n_total > 0 else 0.0,
    }
    info_path.write_text(json.dumps(info, indent=2))
    print(f"  Task info: {n_pos}/{n_total} positive ({info['positive_prevalence']:.1%})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Shared-vocab preprocessing for Lane A cross-cohort transfer.")
    parser.add_argument("--cohort", required=True, choices=["kmimic", "mimic"])
    parser.add_argument("--meds_dir", default=None, help="Override default MEDS source dir for the cohort.")
    parser.add_argument("--out_dir", default=None, help="Override default output dir for the cohort.")
    parser.add_argument("--concepts", default="experiments/concepts.yaml")
    parser.add_argument("--max_train_subjects", type=int, default=None,
                         help="Randomly subsample the train split to this many subjects (time-box large cohorts).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    defaults = COHORT_DEFAULTS[args.cohort]
    meds_dir = Path(args.meds_dir or defaults["meds_dir"])
    out_dir = Path(args.out_dir or defaults["out_dir"])

    with open(args.concepts) as f:
        concepts_cfg = yaml.safe_load(f)
    vocab = fixed_vocab(concepts_cfg)
    cohort_concepts = concepts_cfg[args.cohort]

    print(f"=== Shared-vocab preprocessing: {args.cohort} ===")
    print(f"  meds_dir={meds_dir}  out_dir={out_dir}")
    print(f"  Fixed shared vocab ({len(vocab)} concepts): {vocab}\n")

    print("Step 1+2: Loading + restricting to shared concepts (lazy scan, filter pushed down "
          "so the unfiltered cohort is never fully materialized)...")
    dfs = load_and_remap_all(meds_dir, cohort_concepts, vocab)
    for s, df in dfs.items():
        print(f"  {s}: {len(df):,} events (post-filter), {df['subject_id'].n_unique():,} subjects")

    labels_path = defaults["labels_path"]
    if labels_path is not None and Path(labels_path).exists():
        print("\nStep 2b: Dropping subjects with an empty pre-prediction-time window...")
        dfs = filter_empty_prediction_window(dfs, Path(labels_path))
        for s, df in dfs.items():
            print(f"  {s}: {len(df):,} events, {df['subject_id'].n_unique():,} subjects")

    if args.max_train_subjects is not None:
        print(f"\nStep 3: Subsampling train to <= {args.max_train_subjects:,} subjects (seed={args.seed})...")
        dfs = subsample_train(dfs, args.max_train_subjects, args.seed)
        print(f"  train: {len(dfs['train']):,} events, {dfs['train']['subject_id'].n_unique():,} subjects")

    print("\nStep 4: Computing train concept statistics...")
    stats = compute_code_stats(dfs["train"])
    idx_to_name = {i: name for name, i in vocab.items()}
    for row in stats.iter_rows(named=True):
        name = idx_to_name.get(int(row["code"]), row["code"])
        mean_s = f"{row['values_mean']:.2f}" if row["values_mean"] is not None else "n/a"
        std_s = f"{row['values_std']:.2f}" if row["values_std"] is not None else "n/a"
        print(f"  {name:<20} n_subjects={row['n_subjects']:>6} n_occ={row['n_occurrences']:>8} "
              f"mean={mean_s} std={std_s}")

    print("\nStep 5: Filtering subjects with < {} kept events (train only)...".format(MIN_EVENTS_PER_SUBJECT))
    dfs = filter_subjects(dfs)
    stats = compute_code_stats(dfs["train"])
    for s, df in dfs.items():
        print(f"  {s}: {len(df):,} events, {df['subject_id'].n_unique():,} subjects")

    print("\nStep 6: Occluding outliers...")
    dfs = occlude_outliers(dfs, stats)

    print("\nStep 7: Normalizing...")
    dfs = normalize(dfs, stats, vocab)

    print("\nStep 8: Tokenizing...")
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenize(dfs, out_dir)
    print(f"  Written to {out_dir}/tokenization/")

    print("\nStep 9: Tensorizing...")
    tensorize(out_dir)

    print("\nStep 10: Writing metadata...")
    write_metadata(vocab, stats, out_dir)

    if labels_path is not None and Path(labels_path).exists():
        info_path = out_dir / "task_info.json"
        write_task_info(Path(labels_path), info_path)

    print(f"\nDone. Output in {out_dir}/")


if __name__ == "__main__":
    main()
