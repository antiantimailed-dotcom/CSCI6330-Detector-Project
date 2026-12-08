# CSCI 6330 Final Project: Benign-Only Autoencoder vs. Random Forest IDS on CICIDS2017

Group 4 (Sebastian Kishore, Yusuf Oraby, Jesus Gutierrez), UTRGV, CSCI 6330
Foundations of Intelligent Security Systems.

We compare a benign-only autoencoder (AE) with a supervised Random Forest
(RF-IDS) at a matched false-positive rate. Thresholds are the 99th percentile
(1%, headline) and 99.9th percentile (0.1%, sensitivity check) of benign
validation scores, frozen before the test sets were scored. Monday to Wednesday
are split 70/15/15 by position; Thursday and Friday are held out whole, so
their attack families are unseen by both detectors. The test sets were scored
once, with frozen seed-42 models. The final report has the full method and
results.

Headline numbers at the frozen 1% thresholds (reproduced by the commands below):

| Test split | Detector | Recall | FPR |
|---|---|---|---|
| Seen days (held-out slice) | AE | 0.518 | 0.0103 |
| Seen days (held-out slice) | RF-IDS | 0.999 | 0.0085 |
| Unseen days (Thu/Fri) | AE | 0.425 | 0.0453 |
| Unseen days (Thu/Fri) | RF-IDS | 0.388 | 0.0368 |

## 1. Setup

Tested with Python 3.14 on macOS (Apple M1 Pro). Other recent Python 3 versions
should work but were not tested.

```
git clone https://github.com/antiantimailed-dotcom/CSCI6330-Detector-Project.git
cd CSCI6330-Detector-Project
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from the repository root, with the virtual
environment active.

## 2. Reproduce the reported test results (no dataset needed, about a minute)

The per-flow test scores and the frozen thresholds are in `models_m2/`. These
two commands rebuild every test table and figure from them. Neither command
loads a model or scores anything.

```
python -m src.final_figures
python -c "from src import m2_experiments as m2; m2.reanalyze_saved()"
```

- `src.final_figures` prints the confusion matrices (TP/FN/FP/TN, recall, FPR,
  precision, F1, accuracy) for both detectors and both splits, and writes the
  figures to `figures/dark/` (slides) and `figures/light/` (report) and
  `figures/confusion_matrices.csv`.
- `m2.reanalyze_saved()` prints the full results tables for the seen and unseen
  splits: per-family recall at both thresholds, benign FPR, and the matched-FPR
  diagnostic.

## 3. Reproduce the data splits, validation and post-hoc analyses (needs the dataset)

1. Download `MachineLearningCSV.zip` from the CIC-IDS2017 page
   (https://www.unb.ca/cic/datasets/ids-2017.html, download link
   http://cicresearch.ca/CICDataset/CIC-IDS-2017/). Unzip it and copy all eight
   day CSV files (Monday to Friday) into `data/raw/`. `data/` is gitignored.
2. Open `Milestone2.ipynb` (select the `.venv` kernel) and run the cells top
   to bottom. The first-line comment of each cell says what it does:
   - Cells 1 to 3: setup, check that all eight files are found, and build the
     deterministic splits into `data/processed_m2/`. The splits are also
     available from the command line with `python -m src.data_prep_m2`.
   - Cell 4: multi-seed validation (train/validation only; nothing is saved).
   - Cells 5 and 6 are commented out on purpose (see section 4).
   - Cells 7 to 14 are the post-hoc, exploratory analyses described in
     Appendix D of the report: Hulk recall by capture position, the DDoS-day
     false positives, overlap with training rows, matched-FPR pooled recall,
     within-day separability, per-family feature gaps, and the
     accuracy/precision/F1/FNR table. They use the saved scores in
     `models_m2/` and the frozen models, and they never score the test set again.
     Cell 10 must be run right after Cell 7, and Cell 13 right after Cell 12,
     in the same session.
3. Efficiency numbers (training time, inference time, peak memory, model size):
   `python -m src.efficiency_m2` re-measures them and rewrites
   `results_m2/efficiency_m2.json`. The values in the report are from one
   Apple M1 Pro machine, so timings will differ on other hardware.

## 4. Important: the test set was scored once

`models_m2/test_evaluated.json` is the lock that records this. Please do **not**
run `m2.score_test()` or `m2.save_official()`. `save_official()` retrains the
models and clears the lock, and re-scoring the test set after seeing its results
would defeat the held-out protocol. The frozen models are included so that
nothing needs to be retrained. All analyses after the test use
`m2.reanalyze_saved()` or the saved scores.

Retraining the autoencoder will not reproduce the frozen model exactly,
because PyTorch training is not bit-for-bit deterministic (validation recall
across seeds 42, 7 and 123 is 0.8937 +/- 0.0035). The Random Forest is
deterministic for a given seed. To check that the files in `models_m2/` are the
frozen ones, compare them with the hashes recorded before the test:

```
shasum -a 256 -c models_m2_hashes.txt      # Linux: sha256sum -c models_m2_hashes.txt
```

## 5. Repository layout

```
Milestone2.ipynb          main notebook: splits, validation, post-hoc analyses
EXPECTATIONS_M2.md        predictions written on 2026-11-14, before the test was scored
src/data_prep_m2.py       cross-day split (seen Mon-Wed, unseen Thu/Fri)
src/m2_experiments.py     training, threshold freezing, scoring, reanalysis from saved scores
src/autoencoder.py        benign-only autoencoder
src/rf_ids.py             Random Forest IDS
src/evaluate.py           recall / FPR / AUROC helpers
src/final_figures.py      confusion matrices and figures from saved scores
src/efficiency_m2.py      timing, memory and model-size measurements
models_m2/                frozen models, thresholds, per-flow test scores, test results, test lock
models_m2_hashes.txt      SHA-256 hashes of the frozen files, recorded before the test
results_m2/               efficiency results
figures/                  dark (slides) and light (report) figures
```

Milestone 1 material is kept for reference: `notebooks/`, `Diagnostics.ipynb`,
`src/data_prep.py`, `src/diagnostics.py`, `src/reliability_efficiency.py` and
`src/row_order_check.py`.

The code and models were frozen at commit `4c0d99f` (tag `m2-pre-test`)
before the test sets were scored.
