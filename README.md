# Leakage-Free Intrusion Detection on CIC-IDS2017

Binary BENIGN vs. attack classification on CIC-IDS2017 with a pipeline that keeps duplicates and test statistics out of training, plus an experiment showing what a leaky pipeline hides.

## TL;DR

- **Best model: HistGradientBoosting.** Test PR-AUC 0.99993, F1 0.99717, only 109 false alarms and 176 missed attacks on 329,874 deduplicated flows.
- **MLP is close but not better.** PR-AUC 0.99967 ± 1.9e-05 (seeds 42/43/44), F1 0.99401, FPR 0.00080. Its one win: ~10x faster inference (3.1 vs 30.1 ms per 10k flows).
- **Logistic regression lags behind.** PR-AUC 0.97612, F1 0.93432, FPR 0.01236.
- **Leakage does not just inflate the score.** A naive pipeline (no dedup, scaler fitted before a random split, Destination Port kept) raises recall from 0.99651 to 0.99903 by answering copied test rows from memory, but doubles false alarms (109 → 225) because of conflicting labels.

The test set is touched only once, in notebook 05, with thresholds picked on validation. Numbers come from `results/tables/test_metrics.csv` and `results/tables/leakage_comparison.csv`.

## Project map

| Part | Notebook | Steps | Output files |
|---|---|---|---|
| 1. Data audit | `01_audit.ipynb` | 1.2–1.10, final table in 1.11 | `audit_table.csv`, `audit_per_day.csv`, `audit_per_label.csv`, `label_distribution.csv`, `identical_columns.csv`; `t1_label_dist_per_label.png`, `t1_label_dist_per_day.png` |
| 2. Cleaning and splits | `02_clean_split.ipynb` | 2.1–2.5b cleaning, 2.6 split, 2.7 train-only Pipeline, 2.8 overlap proof, 2.9 manifest | `cleaning_log.csv`, `split_sizes.csv`, `split_label_counts.csv`, `overlap_check.csv`; `split_manifest.csv.gz` |
| 3. Baselines | `03_baselines.ipynb` | 3.2–3.3 grid search on validation, 3.4 final fit on full train | `baseline_search.csv`, `baseline_final.csv` |
| 4. MLP | `04_mlp.ipynb` | 4.1 architecture, 4.2 loss, 4.3–4.4 training on 3 seeds, 4.5 mean ± std and cost | `mlp_runs.csv`, `mlp_history_seed*.csv`; `t4_mlp_curves_seed*.png` |
| 5. Evaluation | `05_evaluation.ipynb` | 5.1 thresholds, 5.2 single test run, 5.3 confusion matrix, 5.4 per-label recall, 5.5–5.5b errors, 5.6 quality vs cost, 5.7 vs trivial detector, 5.8 false alarms per 1M flows | `thresholds.csv`, `test_metrics.csv`, `recall_per_label.csv`, `misclassified_examples.csv`, `error_profile_medians.csv`, `cost_vs_quality.csv`, `false_alarms.csv`; `t5_confusion_matrix.png` |
| 6. Leakage experiment | `06_leakage.ipynb` | 6.1–6.3 naive pipeline and copies, 6.4–6.5 side by side, 6.6 error sources, 6.7 with vs without a copy, 6.8 biggest change | `leakage_comparison.csv`, `leakage_copies.csv`, `leakage_error_groups.csv`, `leakage_by_copy.csv`, `leakage_relative_change.csv` |

Notebooks live in `notebooks/`, tables in `results/tables/`, figures in `results/figures/`. Each notebook ends with a `## Summary` cell that prints its key numbers.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m ipykernel install --user --name dlc-a1 --display-name "Python (dlc-a1)"
```

## Data

1. Get `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the [official CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) and put them in the repository root.
2. Check the hash: `python scripts/check_md5.py` (expected `4f83860afbf29cac8163854095bf6cf7`; the `.md5` file calls the archive `MachineLearningCVE.zip`, but only the hash is compared).
3. Unzip into `data/raw/`. The 8 CSVs are found by recursive glob, so the inner folder name does not matter. Paths are in `config.yaml`.

Data, processed parquet files and model weights are not committed (`.gitignore`). All rows are used; the only subsample is a stratified 300k-row slice of **train** for the baseline grid search.

## Run

Run the notebooks in order, interactively or from the command line:

```bash
cd notebooks
for nb in 01_audit 02_clean_split 03_baselines 04_mlp 05_evaluation 06_leakage; do
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=dlc-a1 $nb.ipynb
done
```

A full run takes about 16.5 minutes on a CPU-only laptop (Intel Core i5-12450H).