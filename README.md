# Leakage-Free Data Preparation and MLP-Based Intrusion Detection (CIC-IDS2017)

Assignment 1, Deep Learning in Cybersecurity. Solo work. Generative AI (Claude Code) was used for coding assistance and is disclosed in the report.

## Summary

On the held-out test set (329,874 deduplicated flows, evaluated only in notebook 05, with the threshold chosen on validation), HistGradientBoosting is the best model: PR-AUC 0.99993, F1 0.99717, FPR 0.00039 (109 false alarms and 176 missed attacks). The MLP (mean of seeds 42/43/44) reaches PR-AUC 0.99967 ± 1.9e-05, F1 0.99401 and FPR 0.00080, with about 10x faster inference than HGB (3.1 vs 30.1 ms per 10k flows); logistic regression is clearly weaker (PR-AUC 0.97612, F1 0.93432, FPR 0.01236). A naive pipeline (no deduplication, scaler fitted before a random split, Destination Port kept) does not simply score higher: with the same HGB model its recall rises from 0.99651 to 0.99903 because copied test rows are answered from memory, while its false alarms grow from 109 to 225 (PR-AUC 0.99989 vs 0.99993), mostly from conflicting-label rows it keeps (notebook 06).

*Numbers above were filled in by a script from* `results/tables/test_metrics.csv` and `results/tables/leakage_comparison.csv`.

## Where to find each graded item

| Rubric criterion | Notebook | Section | Output file |
|---|---|---|---|
| 1. Data audit | `notebooks/01_audit.ipynb` | Steps 1.2-1.10, final table in Step 1.11 | `results/tables/audit_table.csv`, `audit_per_day.csv`, `audit_per_label.csv`, `label_distribution.csv`, `identical_columns.csv`; `results/figures/t1_label_dist_per_label.png`, `t1_label_dist_per_day.png` |
| 2. Cleaning and leakage-free splits | `notebooks/02_clean_split.ipynb` | Steps 2.1-2.5b (cleaning), 2.6 (split), 2.7 (train-only Pipeline), 2.8 (overlap proof), 2.9 (manifest) | `results/tables/cleaning_log.csv`, `split_sizes.csv`, `split_label_counts.csv`, `overlap_check.csv`; `results/split_manifest.csv.gz` |
| 3. Baselines | `notebooks/03_baselines.ipynb` | Steps 3.2-3.3 (grid search on validation), 3.4 (final fit on full train) | `results/tables/baseline_search.csv`, `baseline_final.csv` |
| 4. MLP | `notebooks/04_mlp.ipynb` | Steps 4.1 (architecture), 4.2 (loss), 4.3-4.4 (training, 3 seeds), 4.5 (mean ± std, cost) | `results/tables/mlp_runs.csv`, `mlp_history_seed*.csv`; `results/figures/t4_mlp_curves_seed*.png` |
| 5. Evaluation | `notebooks/05_evaluation.ipynb` | Steps 5.1 (thresholds on validation), 5.2 (single test evaluation), 5.3 (confusion matrix), 5.4 (per-label recall with counts), 5.5-5.5b (misclassified flows and what they share), 5.6 (quality vs cost), 5.7 (accuracy vs trivial detector), 5.8 (false alarms per 1M flows) | `results/tables/thresholds.csv`, `test_metrics.csv`, `recall_per_label.csv`, `misclassified_examples.csv`, `error_profile_medians.csv`, `cost_vs_quality.csv`, `false_alarms.csv`; `results/figures/t5_confusion_matrix.png` |
| 6. Leakage experiment | `notebooks/06_leakage.ipynb` | Steps 6.1-6.3 (naive pipeline, copies), 6.4-6.5 (side-by-side), 6.6 (where naive errors come from), 6.7 (recall/FPR with vs without a copy), 6.8 (which metric changed most) | `results/tables/leakage_comparison.csv`, `leakage_copies.csv`, `leakage_error_groups.csv`, `leakage_by_copy.csv`, `leakage_relative_change.csv` |

Cells needed for the report screenshots (Appendix A) are marked in the notebooks with a line `📸 Screenshot for report: Fig. A…`. Every notebook ends with a `## Summary` cell (numbers printed from variables) and answer drafts for the task's questions.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m ipykernel install --user --name dlc-a1 --display-name "Python (dlc-a1)"
```

## Data

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page (University of New Brunswick, https://www.unb.ca/cic/datasets/ids-2017.html) into the repository root.
2. Verify the checksum: `python scripts/check_md5.py` (expected MD5 `4f83860afbf29cac8163854095bf6cf7`; the `.md5` file names the archive `MachineLearningCVE.zip`, only the hash is compared).
3. Unzip into `data/raw/`. The 8 CSVs are found by recursive glob, so the folder name inside the zip does not matter. Paths are set in `config.yaml`.

The dataset, the zip, processed parquet files and model weights are **not** committed (`.gitignore`). All rows are used: no subsampling except the stratified 300,000-row **train** subsample used only for the baseline grid search (final baselines are refitted on the full training set).

## Run order

From the repository root (each notebook can also be run interactively in order):

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=dlc-a1 01_audit.ipynb
# then 02_clean_split, 03_baselines, 04_mlp, 05_evaluation, 06_leakage in this order
cd ..
python -m pytest -v tests
```

Notebook 02 writes the cleaned splits and the fitted pipeline to `artifacts/`; notebooks 03-06 load them. Notebook 06 needs `results/tables/baseline_search.csv` (03) and `test_metrics.csv` (05).

## Measured run times

Wall time of `jupyter nbconvert --execute` for each notebook, one full run 01 -> 06 in order on the laptop below, plugged in to AC power. Times on battery power were noticeably slower and vary between runs, so treat them as approximate:

| Notebook | Seconds | Minutes |
|---|---:|---:|
| `01_audit.ipynb` | 35 | 0.6 |
| `02_clean_split.ipynb` | 83 | 1.4 |
| `03_baselines.ipynb` | 197 | 3.3 |
| `04_mlp.ipynb` | 536 | 8.9 |
| `05_evaluation.ipynb` | 18 | 0.3 |
| `06_leakage.ipynb` | 120 | 2.0 |
| **Total** | **989** | **16.5** |

Hardware: Intel Core i5-12450H, 15.7 GB RAM, Windows 11, CPU only (no GPU), Python 3.11.9. This timing run re-executed notebook 05 (the test evaluation) only to measure time, with no decision taken from it; every quality metric in `results/tables/` was compared with the previous run and is identical, only time columns changed. Training and inference times inside the notebooks (`train_time_s`, `infer_ms_per_10k`) come from the same run.

## Seeds and reproducibility

- Base seed 42 for Python `random`, NumPy, PyTorch and every scikit-learn `random_state` (`config.yaml`), set by `src/utils.set_seed` at the top of each notebook.
- MLP final configuration repeated with seeds 42, 43, 44.
- `torch.use_deterministic_algorithms(True, warn_only=True)`; `torch.set_num_threads` from `config.yaml`.
- Each notebook prints Python, NumPy, pandas, scikit-learn and torch versions, CPU, RAM and OS in its first cell.

## Repository layout

```
config.yaml                 paths, seeds, split ratios, hyperparameter grids, MLP config
requirements.txt            pinned library versions
pyproject.toml              black settings (line length 110)
MachineLearningCSV.md5      official checksum of the dataset zip
scripts/check_md5.py        verifies the dataset zip against the official MD5
src/data.py                 load and concatenate the 8 CSVs, float32, strip names, `day`, binary target
src/audit.py                Task 1 audit functions (return DataFrames, change nothing)
src/clean.py                column removal, label fix, dedup, conflict removal, clip+flag negatives, Inf->NaN
src/split.py                stratified 70/15/15 split, hash overlap check, manifest, copy counting
src/preprocess.py           train-only sklearn Pipeline (imputer, log1p, VarianceThreshold, scaler) + naive variant
src/baselines.py            LogReg / HistGradientBoosting factories and the validation grid search
src/models_mlp.py           MLP class, weighted loss, own training loop with early stopping
src/metrics.py              PR-AUC, ROC-AUC, F1, precision, recall, FPR, max-F1 threshold, inference timing
src/utils.py                config, seeds, timer, environment logging, table saving
src/plotting.py             shared figure style and save helper
notebooks/01_audit.ipynb    Task 1: data audit
notebooks/02_clean_split.ipynb  Task 2: cleaning, split, train-only preprocessing, overlap proof
notebooks/03_baselines.ipynb    Task 3: Logistic Regression and HistGradientBoosting
notebooks/04_mlp.ipynb      Task 4: MLP training, 3 seeds, cost
notebooks/05_evaluation.ipynb   Task 5: thresholds on validation, single test evaluation, error analysis
notebooks/06_leakage.ipynb  Task 6: naive vs clean pipeline
results/tables/             small CSV result tables (committed)
results/figures/            PNG figures, prefixed by task (t1_, t4_, t5_)
results/split_manifest.csv.gz   original row index, row hash and split of every kept flow
artifacts/                  parquet splits, fitted pipeline, models (gitignored)
tests/test_pipeline.py      pytest unit tests on synthetic data
```
