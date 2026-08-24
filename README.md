# K-MIMIC-MEDS

ETL pipeline to convert the **Synthetic K-MIMIC (SYN-ICU)** Korean ICU dataset into the **MEDS** (Medical Event Data Standard) format, with a transportable in-hospital mortality benchmark.

> **Paper:** *Synthetic K-MIMIC in MEDS: Validation and a Transportable Mortality Benchmark* — submitted to the SD4H Workshop @ ICML 2026.
> **Correspondence:** Hyeonhoon Lee — hhoon@snu.ac.kr

This project was developed as part of an internship at **[VitalLab](https://sites.google.com/vitaldb.net/vitallab-snucmsnuh/home)** — Department of Anesthesiology and Pain Medicine, Seoul National University College of Medicine / Seoul National University Hospital (SNUCM/SNUH) — under the supervision of Professor Hyung-Chul Lee, Professor Hyeonhoon Lee and Professor Jaegyun Jung.

This project is part of a research initiative to extend the MEDS ecosystem to non-English clinical datasets, starting with the Korean ICU synthetic dataset published by KHDP.

---

## Overview

[MEDS](https://medical-event-data-standard.github.io/) is a minimal, interoperable data standard for longitudinal medical event data, designed for reproducible machine learning research in healthcare.

This repository provides a **standalone ETL pipeline** (no MEDS-Extract CLI required) that:

1. Cleans and transforms raw K-MIMIC `.xlsx` tables into intermediate Parquet files (`pre_meds.py`)
2. Converts those Parquet files into a fully MEDS-compliant dataset (`meds_convert.py`)
3. Validates the output with a Jupyter notebook (`validation.ipynb`), a CLI script (`validate.py`), and the official MEDS community tool (`meds_summary_stats`)
4. Extracts binary task labels in MEDS-DEV format (`extract_labels.py`)

The ETL code is packaged as a Python package (`kmimic_meds`) intended for publication on PyPI.

> **Note:** MEDS-Extract CLI was evaluated but not used due to Windows/Hydra compatibility issues. The standalone approach produces identical output and works cross-platform.

---

## Data Sources

| Source                                                                              | Description                                           |
| ----------------------------------------------------------------------------------- | ----------------------------------------------------- |
| [Synthetic K-MIMIC (SYN-ICU)](https://khdp.net/database/data-search-detail/SYN-ICU) | Synthetic Korean ICU dataset published by KHDP        |
| [MIMIC-IV-MEDS](https://github.com/Medical-Event-Data-Standard/MIMIC_IV_MEDS)       | Reference MEDS conversion of MIMIC-IV (used as model) |

> Raw K-MIMIC data is **not included** in this repository. Download it from the KHDP portal and place the `.xlsx` files under `data/raw/`.

---

## Project Structure

```text
K-MIMIC-MEDS/
├── .github/
│   └── workflows/
│       └── test.yml                      # GitHub Actions — runs pytest on push
├── data/
│   ├── raw/                              # Raw K-MIMIC .xlsx files (not versioned)
│   ├── intermediate/                     # Pre-MEDS Parquet files (not versioned)
│   ├── output/                           # Final MEDS-compliant dataset (not versioned)
│   ├── labels/                           # Extracted task labels in MEDS-DEV format (not versioned)
│   ├── kmimic_triplet_tensors/           # meds-torch NRT tensors — K-MIMIC (not versioned)
│   └── triplet_tensors/                  # meds-torch NRT tensors — MIMIC-IV (not versioned)
├── experiments/
│   ├── lane_a/
│   │   ├── preprocess_kmimic.py          # Standalone preprocessing pipeline → NRT tensors
│   │   ├── preprocess_shared_vocab.py    # Same, onto the fixed 11-token cross-cohort vocabulary
│   │   ├── run_zeroshot_eval.py          # meds-torch-eval driver — zero-shot cross-cohort test
│   │   ├── configs/
│   │   │   ├── kmimic_train.yaml         # meds-torch training config (K-MIMIC, full vocab)
│   │   │   ├── mimic_train.yaml          # meds-torch training config (MIMIC-IV, full vocab)
│   │   │   ├── kmimic_shared_train.yaml  # meds-torch training config (K-MIMIC, shared vocab)
│   │   │   ├── mimic_shared_train.yaml   # meds-torch training config (MIMIC-IV, shared vocab)
│   │   │   └── mimic_to_kmimic_zeroshot.yaml  # Zero-shot eval config (MIMIC-shared ckpt → K-MIMIC)
│   │   ├── run_lane_a.sh                 # End-to-end Lane A script (full-vocab runs only)
│   │   └── results/                      # Training results (not versioned)
│   │       └── mimic/                    # MIMIC-IV run — checkpoints, hydra config, logs
│   ├── lane_b/
│   │   ├── feature_extract.py            # 24h feature extraction (77 K-MIMIC / 76 MIMIC-IV features)
│   │   ├── train_xgb.py                  # XGBoost training — within and cross-cohort
│   │   ├── baselines.py                  # Logistic regression baseline (linearity sanity check)
│   │   ├── calibration_plots.py          # ECE/MCE calibration diagnostics + reliability plots
│   │   ├── vocab_mapping_ablation.py     # Vocabulary-mapping coverage ablation (3 strategies)
│   │   ├── features/
│   │   │   ├── kmimic/                   # K-MIMIC feature matrices (versioned)
│   │   │   └── mimic/                    # MIMIC-IV feature matrices (not versioned — DUA)
│   │   ├── results/
│   │   │   ├── metrics.json              # AUROC / AUPRC / Brier point estimates (XGBoost)
│   │   │   ├── bootstrap_ci.json         # 95% bootstrap CIs (n=2000)
│   │   │   ├── metrics_lr.json           # AUROC / AUPRC / Brier (logistic regression baseline)
│   │   │   ├── calibration_metrics.json  # ECE / MCE per model
│   │   │   ├── calibration_plots.png     # Reliability diagrams
│   │   │   ├── vocab_mapping_ablation.json
│   │   │   ├── predictions_kmimic_within.parquet
│   │   │   ├── predictions_mimic_to_kmimic.parquet
│   │   │   └── predictions_lr_kmimic_within.parquet
│   │   └── run_lane_b.sh                 # End-to-end Lane B script
│   └── concepts.yaml                     # Shared feature concept definitions
├── src/
│   └── kmimic_meds/
│       ├── etl/
│       │   ├── pre_meds.py               # Step 1 — clean raw .xlsx → intermediate .parquet
│       │   └── meds_convert.py           # Step 2 — intermediate .parquet → MEDS dataset
│       └── utils/
│           └── io.py
├── tests/
│   ├── test_extract_labels.py            # Mortality label extraction tests
│   ├── test_pre_meds.py                  # Pre-MEDS unit and smoke tests
│   └── test_meds_convert.py              # MEDS conversion unit tests
├── bootstrap.py                          # Bootstrap CI computation for benchmark metrics
├── validation.ipynb                      # Validation notebook (24/24 checks + 3 extended sections)
├── validate.py                           # CLI validation script (46/46 checks)
├── meds_summary_stats.json               # Official MEDS fingerprint (extract_MEDS_summary_stats)
├── extract_labels.py                     # Label extraction — in-hospital mortality 24h (MEDS-DEV format)
├── LICENSE                                # MIT License
├── pyproject.toml
└── README.md
```

---

## Installation

```bash
git clone https://github.com/ji-ch01/K-MIMIC-MEDS.git
cd K-MIMIC-MEDS
pip install -e ".[dev,experiments]"
```

`pandas`, `pyarrow`, `openpyxl`, and `pyyaml` (ETL core), `pytest`/`ruff` (`dev`), and `xgboost`/`scikit-learn`/`matplotlib` (`experiments`, needed for Lane B) are all installed by the command above. Lane A additionally requires `meds-torch` and `MEDS-transforms`, installed separately (see [Lane A](#lane-a--meds-native-meds-torch)) since they are not published as installable extras of this package.

---

## Reproduce All Results

Assumes raw `.xlsx` files are already placed under `data/raw/` (see [Step 1](#step-1--place-raw-data)). Runs the full pipeline end-to-end, in order:

```bash
# ETL: raw .xlsx -> intermediate .parquet -> MEDS-compliant dataset
python src/kmimic_meds/etl/pre_meds.py --input_dir data/raw --output_dir data/intermediate
python src/kmimic_meds/etl/meds_convert.py --intermediate_dir data/intermediate --output_dir data/output

# Validation: 46/46 checks (CLI) + 78/78 tests (unit) + official MEDS fingerprint
python validate.py --output_dir data/output
pytest tests/ -v
extract_MEDS_summary_stats data/output -o meds_summary_stats.json  # separate venv — see Step 4

# Label extraction: in-hospital mortality at 24h
python extract_labels.py

# Lane B — XGBoost within-dataset + cross-cohort transfer (CPU, ~1 min)
python experiments/lane_b/feature_extract.py
python experiments/lane_b/train_xgb.py
python bootstrap.py
python experiments/lane_b/baselines.py          # logistic regression sanity-check baseline
python experiments/lane_b/calibration_plots.py  # ECE/MCE + reliability plots

# Lane A — MEDS-native Transformer (meds-torch, requires: pip install meds-torch MEDS-transforms)
# Full-vocabulary within-dataset runs (K-MIMIC on CPU, MIMIC-IV needs a GPU — see Lane A below)
python experiments/lane_a/preprocess_kmimic.py
meds-torch-train \
  --config-dir experiments/lane_a/configs \
  --config-name kmimic_train \
  'hydra.searchpath=[pkg://meds_torch.configs]'

# Shared-vocabulary cross-cohort transfer (transformer analogue of the XGBoost transfer row)
python experiments/lane_a/preprocess_shared_vocab.py --cohort kmimic
python experiments/lane_a/preprocess_shared_vocab.py --cohort mimic --max_train_subjects 35000
meds-torch-train \
  --config-dir experiments/lane_a/configs \
  --config-name mimic_shared_train \
  'hydra.searchpath=[pkg://meds_torch.configs]'
python experiments/lane_a/run_zeroshot_eval.py \
  --config-dir experiments/lane_a/configs \
  --config-name mimic_to_kmimic_zeroshot \
  'hydra.searchpath=[pkg://meds_torch.configs]' \
  ckpt_path=<path to the mimic_shared_train checkpoint>
```

Expected outputs: `data/output/` (MEDS dataset), `data/labels/inhospital_mortality_24h/` (labels), `experiments/lane_b/results/metrics.json`, `bootstrap_ci.json`, `metrics_lr.json`, and `calibration_metrics.json` (benchmark numbers reported in the [Results](#results) table below).

---

## Usage

### Step 1 — Place raw data

Download the Synthetic K-MIMIC dataset from [KHDP](https://khdp.net/database/data-search-detail/SYN-ICU) and place all `.xlsx` files under `data/raw/`.

Expected files:

```text
data/raw/
├── syn_admissions.xlsx
├── syn_chartevents.xlsx
├── syn_d_items.xlsx
├── syn_d_labitems.xlsx
├── syn_diagnoses_icd.xlsx
├── syn_emar.xlsx
├── syn_emar_detail.xlsx
├── syn_icustays.xlsx
├── syn_inputevents.xlsx
├── syn_labevents.xlsx
├── syn_outputevents.xlsx
├── syn_patients.xlsx
├── syn_procedureevents.xlsx
├── syn_procedures_icd.xlsx
└── syn_transfers.xlsx
```

### Step 2 — Run Pre-MEDS

Transforms raw `.xlsx` files into cleaned `.parquet` files.

```bash
python src/kmimic_meds/etl/pre_meds.py \
    --input_dir data/raw \
    --output_dir data/intermediate
```

What it does:

- Reads all 15 `.xlsx` source tables
- Converts UUID string IDs to stable `int64` via SHA-256 hashing (collision-free verified)
- Parses and normalizes timestamps (including mixed date/datetime formats)
- Computes `year_of_birth = anchor_year - anchor_age`
- Resolves date-only columns (adds `23:59:59` to `chartdate` in `procedures_icd`)
- Renames `icustay_id` → `stay_id` in `inputevents`/`outputevents`
- Casts free-text `value` columns to string

### Step 3 — Run MEDS Conversion

Converts intermediate Parquet files into the final MEDS-compliant dataset.

```bash
python src/kmimic_meds/etl/meds_convert.py \
    --intermediate_dir data/intermediate \
    --output_dir data/output
```

What it does:

- Extracts MEDS events from each source table (vectorized, ~7s total)
- Normalizes Korean and non-standard units to international equivalents
- Links diagnoses to admission timestamps via `hadm_id` join
- Assigns patients to `train` (80%), `tuning` (10%), `held_out` (10%) splits with fixed seed
- Writes Parquet files with the strict MEDS PyArrow schema
- Enriches `codes.parquet` with descriptions and EDI parent codes

### Step 4 — Validate

**Option A — Jupyter notebook** (visual, for presentations):

```bash
pip install notebook
jupyter notebook validation.ipynb
```

Expected result: **24/24 checks passed** (core summary), plus three extended validation sections:

- §20 Source-to-MEDS coverage table (15 source tables audited)
- §21 Code overlap analysis (204 exact codes, 20 families, 32 EDI parent codes; set `MIMIC_MEDS_DIR` to run cross-cohort comparison)
- §22 Tensorisation timestamp smoke test (datetime64[us] round-trip verified, 74% of events have year > 2262)

**Option B — CLI script** (fast, for CI):

```bash
python validate.py --output_dir data/output
```

Expected result: **46/46 checks passed**.

**Option C — Unit tests** (for code correctness):

```bash
pytest tests/ -v
```

Expected result: **78/78 tests passed**.

**Option D — Official MEDS tool** (community-standard fingerprint, for cross-ETL regression testing):

```bash
pip install meds_summary_stats
extract_MEDS_summary_stats data/output -o meds_summary_stats.json
```

[`meds_summary_stats`](https://github.com/Medical-Event-Data-Standard/meds_summary_stats) is the
MEDS community's own tool for turning a dataset into a small, privacy-safe, committable JSON
fingerprint (counts, per-code moments, split sizes, a sha256 digest of the dataset bytes) that a
CI job can diff across ETL versions with `compare_MEDS_summary_stats`. We run it here to produce
that fingerprint for the released dataset — committed at [`meds_summary_stats.json`](meds_summary_stats.json)
— and its headline counts (1,381,580 measurements, 1,328 subjects, 204 codes, 1,062/132/134 split
sizes) match the ones reported by `validate.py` and in the [Results](#results) table above,
cross-validating both.

It does not replace `validate.py`: `meds_summary_stats` fingerprints schema/counts/digests for
regression detection, it has no notion of K-MIMIC's clinical semantics, so the temporal-ordering
checks (§8) and clinical-range checks (§9) in `validate.py` are still needed and are not something
the official tool does. We didn't know this tool existed when the validation approach was first
designed; the two are complementary and both are run.

> **Note:** `meds_summary_stats` pins `meds~=0.4.0`, which conflicts with the `meds==0.3.3` pulled
> in by `MEDS_transforms` (used by Lane A). Install it in a separate virtual environment rather
> than the one used for Lane A/experiments.

### Step 5 — Extract task labels

Extracts binary mortality labels in [MEDS-DEV](https://github.com/Medical-Event-Data-Standard/meds_evaluation) compatible format.

```bash
python extract_labels.py
```

Two candidate tasks are evaluated; **in-hospital mortality** is selected as the primary task:

| Task                        | Cohort | Positives | Prevalence | Selected         |
| --------------------------- | ------ | --------- | ---------- | ---------------- |
| `icu_mortality_24h`         | 522    | 2         | 0.4%       | No — too sparse  |
| `inhospital_mortality_24h`  | 957    | 81        | 8.5%       | **Yes**          |

**Definition:** prediction at hospital admission + 24h; label = `MEDS_DEATH` before `HOSPITAL_DISCHARGE`. Patients discharged or deceased within 24h of admission are excluded.

Output:

```text
data/labels/
└── inhospital_mortality_24h/
    ├── train/0.parquet     ← 767 patients, 67 positives (8.7%)
    ├── tuning/0.parquet    ← 88 patients,   6 positives (6.8%)
    └── held_out/0.parquet  ← 102 patients,  8 positives (7.8%)
```

Each file contains: `subject_id (int64)` | `prediction_time (timestamp[us])` | `boolean_value (bool)`.

---

## Mortality Prediction Benchmark

The `experiments/` directory contains two benchmark lanes for in-hospital mortality prediction (24h observation window, 81 positives / 957 patients, 8.5% prevalence).

### Lane A — MEDS-native (meds-torch)

Trains a Transformer (token_dim=64, 2 layers, 4 heads, 214K parameters) using [meds-torch 0.0.8](https://github.com/Oufattole/meds-torch).

```bash
# Preprocess K-MIMIC into NRT tensor format
python experiments/lane_a/preprocess_kmimic.py

# Train
meds-torch-train \
  --config-dir experiments/lane_a/configs \
  --config-name kmimic_train \
  'hydra.searchpath=[pkg://meds_torch.configs]'
```

**Result:** The transformer, trained and evaluated within K-MIMIC, reaches **AUROC 0.568 / AUPRC 0.140** — below the XGBoost within-dataset result on the same held-out split, consistent with a small transformer learning a weaker signal from only 767 training patients. Checkpoint selection uses a tuning split with only 6 positive cases; across 5 seeds (identical data/code) held-out AUROC ranged **0.552–0.606**, ruling out a polarity/ordering bug but underlining that any single point estimate here is fragile (see [Known Limitations](#known-limitations)).

A separate run trained and evaluated within MIMIC-IV (291k patients, GPU pod) reaches AUROC 0.725 / AUPRC 0.089 on its own held-out set — confirming the pipeline runs end-to-end at MIMIC-IV's scale — but this uses a different cohort/held-out set, so it is **not** directly comparable to the K-MIMIC number above and is not in the table below.

**Cross-cohort transfer (shared vocabulary):** K-MIMIC's and MIMIC-IV's native code vocabularies are almost entirely disjoint (0% exact match, 5.4% via the expert crosswalk — see the vocabulary-mapping ablation below), so a transformer trained on one cohort's native codes has no meaningful embeddings for the other's. `experiments/lane_a/preprocess_shared_vocab.py` retensorizes both cohorts onto a fixed 11-token shared vocabulary (9 clinical concepts from `experiments/concepts.yaml` + sex/birth, same index order on both sides):

```bash
# Preprocess both cohorts onto the shared vocabulary
python experiments/lane_a/preprocess_shared_vocab.py --cohort kmimic
python experiments/lane_a/preprocess_shared_vocab.py --cohort mimic --max_train_subjects 35000

# Train on MIMIC-IV-shared (GPU pod)
meds-torch-train \
  --config-dir experiments/lane_a/configs \
  --config-name mimic_shared_train \
  'hydra.searchpath=[pkg://meds_torch.configs]'

# Zero-shot: evaluate that checkpoint on K-MIMIC-shared held-out, no further training
python experiments/lane_a/run_zeroshot_eval.py \
  --config-dir experiments/lane_a/configs \
  --config-name mimic_to_kmimic_zeroshot \
  'hydra.searchpath=[pkg://meds_torch.configs]' \
  ckpt_path=<path to the mimic_shared_train checkpoint>
```

The MIMIC-IV-shared checkpoint (35k-patient train subsample) reaches mean AUROC 0.526 on MIMIC-IV's own held-out (3 seeds). Evaluated zero-shot on K-MIMIC-shared held-out with no further training, it does **not** transfer usefully: mean AUROC 0.318, **below chance**, and consistently so across all 3 seeds (0.242–0.376 — see table and [Known Limitations](#known-limitations)). This is markedly worse than XGBoost's cross-cohort transfer (AUROC 0.674) on the same task, indicating that harmonizing the vocabulary alone is not sufficient for this transformer setup to transfer across cohorts.

### Lane B — Cross-cohort transfer (XGBoost)

Builds a shared 24h feature representation (73 features shared across K-MIMIC and MIMIC-IV) and trains XGBoost within-dataset and cross-cohort.

```bash
python experiments/lane_b/feature_extract.py   # extract features
python experiments/lane_b/train_xgb.py         # train and evaluate
python bootstrap.py                            # compute 95% CIs
```

**Baselines and calibration:** a regularised logistic regression on the same within-dataset features acts as a linearity sanity-check against XGBoost, and binned ECE/MCE quantify calibration alongside Brier score.

```bash
python experiments/lane_b/baselines.py          # logistic regression, within-dataset
python experiments/lane_b/calibration_plots.py  # ECE/MCE + reliability diagrams
```

The LR baseline reaches AUROC 0.871 / AUPRC 0.455 (Brier 0.147) — nominally above XGBoost on AUROC but within XGBoost's own bootstrap interval, and behind it on AUPRC, so read as competitive rather than better. ECE ranges 0.26–0.34 and MCE 0.53–0.82 across the within-dataset, transfer, and LR models; with only 102 held-out patients and 8 deaths, a binned calibration estimate is dominated by sampling noise, so these are reported without a good/poor verdict (see [Known Limitations](#known-limitations)).

### Results

| Model                      | Train            | AUROC     | 95% CI          | AUPRC     | 95% CI        |
| -------------------------- | ---------------- | --------- | --------------- | --------- | ------------- |
| XGBoost                    | K-MIMIC          | **0.810** | [0.631–0.960]   | **0.505** | [0.116–0.826] |
| XGBoost                    | MIMIC-IV→K-MIMIC | 0.674     | [0.418–0.900]   | 0.287     | [0.066–0.617] |
| Logistic regression        | K-MIMIC          | 0.871     | —               | 0.455     | —             |
| meds-torch                 | K-MIMIC          | 0.568     | —               | 0.140     | —             |
| meds-torch (shared vocab)  | K-MIMIC          | 0.737     | —               | 0.166     | —             |
| meds-torch (shared vocab)  | MIMIC-IV→K-MIMIC | 0.318     | [0.242–0.376]\* | 0.082     | —             |

Bootstrap CIs (n=2000) on held-out set (102 patients, 8 positives). The 0.136 AUROC gap between within-dataset and transfer quantifies the vocabulary mismatch cost between MIMIC-IV item IDs and K-MIMIC EDI codes.

\* Range across 3 training seeds (42, 1, 7), not a bootstrap CI — the other rows' CI columns are bootstrap intervals (n=2000); this one is seed variance on a 133-patient held-out set, shown because the point estimate lands below chance on every seed.

**Vocabulary-mapping ablation:** quantifies how much of the 204-code K-MIMIC vocabulary the cross-cohort transfer benchmark actually covers.

```bash
python experiments/lane_b/vocab_mapping_ablation.py
```

| Strategy                       | Codes matched | Coverage |
| ----------------------------- | ------------- | -------- |
| Naive item-ID match           | 0             | 0.0%     |
| Naive English-label match     | 3             | 1.5%     |
| Concept crosswalk (used here) | 11            | 5.4%     |

CPU-only, runs against ETL metadata already produced above (no MIMIC-IV features needed). Of the 11 codes used by the crosswalk, only 3 (WBC, haemoglobin, glucose) are anchored by a coded standard on both sides (EDI ↔ LOINC); the other 8 are vital signs aligned by clinical judgement alone. Details in `experiments/lane_b/results/vocab_mapping_ablation.json`.

---

## MEDS Output Format

```text
data/output/
├── data/
│   ├── train/0.parquet       ← 80% of patients
│   ├── tuning/0.parquet      ← 10% of patients
│   └── held_out/0.parquet    ← 10% of patients
└── metadata/
    ├── codes.parquet         ← unique codes with descriptions and EDI parent codes
    ├── dataset.json          ← dataset metadata
    └── subject_splits.parquet
```

Each row in the data files follows the MEDS schema:

| Column          | Type            | Description                                                  |
| --------------- | --------------- | ------------------------------------------------------------ |
| `subject_id`    | `int64`         | Unique patient identifier                                    |
| `time`          | `timestamp[us]` | Timestamp of the event (`null` for static events)            |
| `code`          | `string`        | Event code (e.g. `CHARTEVENT//001C_102//mmHg`, `MEDS_BIRTH`) |
| `numeric_value` | `float32`       | Numeric value if applicable, otherwise `null`                |

### Event types and codes

| Prefix               | Source table            | Example code                               |
| -------------------- | ----------------------- | ------------------------------------------ |
| `MEDS_BIRTH`         | `syn_patients`          | `MEDS_BIRTH`                               |
| `MEDS_DEATH`         | `syn_patients`          | `MEDS_DEATH`                               |
| `GENDER`             | `syn_patients` (static) | `GENDER//M`                                |
| `HOSPITAL_ADMISSION` | `syn_admissions`        | `HOSPITAL_ADMISSION//Emergency department` |
| `HOSPITAL_DISCHARGE` | `syn_admissions`        | `HOSPITAL_DISCHARGE//Home`                 |
| `ICU_ADMISSION`      | `syn_icustays`          | `ICU_ADMISSION//RICU`                      |
| `ICU_DISCHARGE`      | `syn_icustays`          | `ICU_DISCHARGE//RICU`                      |
| `CHARTEVENT`         | `syn_chartevents`       | `CHARTEVENT//001C_1021_25105///min`        |
| `LAB`                | `syn_labevents`         | `LAB//001L3005//mg/dL`                     |
| `DIAGNOSIS`          | `syn_diagnoses_icd`     | `DIAGNOSIS//KCD8//I251`                    |
| `PROCEDURE_ICD`      | `syn_procedures_icd`    | `PROCEDURE_ICD//KCD8//54.11`               |
| `PROCEDURE_START`    | `syn_procedureevents`   | `PROCEDURE_START//001P_OPFG130303`         |
| `PROCEDURE_END`      | `syn_procedureevents`   | `PROCEDURE_END//001P_OPFG130303`           |
| `INPUT_START`        | `syn_inputevents`       | `INPUT_START//001I_1315//cc`               |
| `OUTPUT`             | `syn_outputevents`      | `OUTPUT//001O_148//cc`                     |
| `MEDICATION`         | `syn_emar`              | `MEDICATION//12005122`                     |

### Dataset statistics (SYN-ICU)

| Metric                      | Value       |
| --------------------------- | ----------- |
| Total events                | 1,381,580   |
| Total patients              | 1,328       |
| Static events (time = null) | 1,328       |
| Dynamic events              | 1,380,252   |
| Events with numeric value   | 605,941     |
| Unique codes                | 204         |
| Codes with description      | 113         |
| Codes with EDI parent codes | 32          |
| Train patients              | 1,062 (80%) |
| Tuning patients             | 132 (10%)   |
| Held-out patients           | 134 (10%)   |
| Pipeline runtime            | ~7s         |

---

## Key Design Decisions

**Alignment with MEDS KDD 2025 tutorial:** The pipeline follows the conceptual framework from the official [MEDS "Converting to MEDS" tutorial (KDD 2025)](https://medical-event-data-standard.github.io/docs/tutorials/kdd2025/converting_to_MEDS) — two-step Pre-MEDS + conversion approach, `//` code separator, date-only timestamp resolution, and `deathtime` priority over `dod` are all directly aligned with the tutorial's recommendations.

**UUID → int64 conversion:** K-MIMIC uses UUID strings for all identifiers. MEDS requires `int64`. We use SHA-256 hashing to produce stable, positive int64 values. Uniqueness is verified after conversion with an assertion — for 1,328 patients the birthday bound is ~2³¹, making collisions negligible. The stateless approach requires no central mapping table and works identically across all 15 source tables.

**Standalone pipeline:** MEDS-Extract CLI was evaluated but bypassed due to Windows/Hydra compatibility issues. The standalone `meds_convert.py` produces identical output with no external CLI dependency.

**Vectorized extractors:** All event extraction functions use pandas vectorized operations instead of `iterrows()`, reducing runtime from ~40s to ~7s (10-50x faster).

**Diagnosis timestamps:** Diagnoses ICD are joined with the admissions table on `hadm_id` to recover their admission timestamp, making them dynamic events rather than static ones. All 3,091 diagnoses have real timestamps.

**Date-only timestamps:** `procedures_icd.chartdate` is a date without time. We add `23:59:59` to avoid temporal leakage in prediction tasks — placing the procedure at the end of the recorded day.

**Korean unit normalization:** K-MIMIC uses Korean and non-standard units (`회/min`, `℃`, `×10³/㎕`, etc.). All units are mapped to international equivalents via a `UNIT_MAP` dictionary. Result: 0 non-standard units remaining.

**Korean medical codes:** K-MIMIC uses the Korean Classification of Disease (KCD8) standard for diagnoses. These codes are preserved as-is and linked to EDI parent codes for lab items.

**Microsecond timestamps:** K-MIMIC uses de-identified future years (2795+) that exceed the pandas nanosecond limit (year 2262). All timestamps use `datetime64[us]` precision instead, extending the range to year 294,000.

---

## Known Limitations

**Synthetic dataset:** SYN-ICU is a synthetically generated dataset. Its distributions do not reflect real Korean ICU patient populations. Models trained on this dataset should not be expected to generalize directly to real clinical settings without further validation on real data.

**`MEDS_DEATH` temporal precision:** The `dod` field in K-MIMIC is stored as a date only (midnight, `00:00:00`). When `admissions.deathtime` is available (88 out of 88 deceased patients), the pipeline uses that field instead, providing hour-level precision. For patients where `deathtime` is absent, `dod` midnight is used as a fallback. The temporal consistency check applies a 48-hour tolerance window and excludes `PROCEDURE_START`/`PROCEDURE_END` events, which are a known artifact of the synthetic data generation process.

**Missing `MEDS_BIRTH` events:** 79 out of 1,328 patients have no `MEDS_BIRTH` event because `anchor_age` is `NaN` in the source `syn_patients` table — making it impossible to compute `year_of_birth`. These patients are fully retained in the dataset with all their other events (79,165 total).

**Transformer checkpoint selection on a tiny validation split:** The K-MIMIC tuning split used for early stopping and checkpoint selection has only 6 positive cases (of 88 patients). Across five training seeds with identical data and code, held-out AUROC ranged 0.552–0.606. This is treated as expected variance from the small positive count rather than a training bug, but the single point estimate in the [Results](#results) table should not be read as a stable number.

**Label sparsity in smaller splits:** The in-hospital mortality task has 6 positives in the tuning split and 8 in held_out. This is expected for a 1,328-patient synthetic cohort and should be considered when interpreting AUROC/AUPRC estimates on those splits. ICU mortality (2 positives total) was evaluated and rejected as too sparse for reliable benchmarking.

**`chartdate` precision:** Procedure ICD timestamps are resolved to `23:59:59` on the recorded date. This is a convention to avoid temporal leakage — the exact time of the procedure within the day is not available in the source data.

**Calibration is not reliably estimable at this sample size:** Beyond Brier score, `calibration_plots.py` also computes binned expected and maximum calibration error (ECE/MCE) for the within-dataset, transfer, and LR models: ECE ranges 0.26–0.34 and MCE 0.53–0.82 on the 102-patient, 8-death held-out set. With this few positives, a binned calibration estimate is dominated by sampling noise — the same small-*n* caveat that applies to Brier and to the withheld subgroup AUROC values — so these numbers are reported without a good/poor verdict; a reliable calibration assessment would need a substantially larger held-out cohort.

**Transformer cross-cohort transfer is below chance:** Even after retensorizing both cohorts onto the same fixed 11-concept vocabulary (`preprocess_shared_vocab.py`), zero-shot evaluation of a MIMIC-IV-shared checkpoint on K-MIMIC-shared held-out (133 patients) gives AUROC well below 0.5 (0.242–0.376 across 3 seeds, mean 0.318) — consistently below chance, not noise scattered around it, and well below the 0.674 XGBoost cross-cohort result on the same task. Candidate explanations not yet investigated: z-score normalization is fit independently per cohort on its own training split, so the same shared-vocabulary index carries a different literal normalized value across cohorts; MIMIC-IV-shared's train prevalence (2.8%) differs substantially from K-MIMIC's (8.5%); or the small transformer may be overfitting to cohort-specific artifacts despite the shared vocabulary.

---

## References

- [MEDS Documentation](https://medical-event-data-standard.github.io/)
- [MEDS GitHub](https://github.com/Medical-Event-Data-Standard/meds)
- [MEDS-Transforms](https://github.com/mmcdermott/MEDS_transforms)
- [meds_summary_stats](https://github.com/Medical-Event-Data-Standard/meds_summary_stats)
- [MIMIC-IV-MEDS reference ETL](https://github.com/Medical-Event-Data-Standard/MIMIC_IV_MEDS)
- [KHDP SYN-ICU Dataset](https://khdp.net/database/data-search-detail/SYN-ICU)
- [K-MIMIC Documentation](https://sites.google.com/view/k-mimic/modules)

---

## License

The ETL pipeline code in this repository is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

The Synthetic K-MIMIC (SYN-ICU) dataset is provided by the **NSTRI Data Innovation Center** via the KHDP (Korean Health Data Platform) portal. Please refer to the [KHDP data usage terms](https://khdp.net/database/data-search-detail/SYN-ICU) before using this dataset. The pipeline code is independently developed and not affiliated with KHDP or NSTRI.
