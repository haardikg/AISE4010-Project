# AISE 4010 — Deep Learning for Time Series: Course Project

**Problem:** one-step-ahead (1 hour) forecasting of hourly bike rental demand in Seoul.

**Dataset:** [Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) (UCI ML Repository, ID 560)
- Target: `Rented Bike Count` (bikes per hour)
- Frequency: hourly, no resampling needed
- Coverage: 2017-12-01 to 2018-11-30 (8,760 rows), no gaps, duplicates or missing values
- Inputs: 24-hour lookback of lagged demand, lagged weather, and calendar features

## Project status

| Stage | Lab | Content | Status |
|---|---|---|---|
| 1 | Lab 6 | Data audit/EDA, chronological split, baselines, MLP, CNN, grid search | Done |
| 2 | Lab 9 | RNN, LSTM, GRU, TCN, HPO, finalist selection and checkpoint | Done |
| 3 | Lab 11 | Transformer, locked final test, failure analysis, uncertainty and robustness | Done |

## Setup

Requires Python 3.11+ (last run with Python 3.14). `requirements.txt` pins the exact versions used.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or open the notebook in Google Colab, where all dependencies are preinstalled.

## Data

The first data cell downloads and extracts the dataset from UCI into `data/` automatically if
`data/SeoulBikeData.csv` is not present. See [data/README.md](data/README.md) for manual download.

## Run order

Run `AISE4010_Project_GroupNN.ipynb` top to bottom (Kernel → Restart & Run All).
All work lives in this single notebook.

| Sections | Content |
|---|---|
| 0–11 | Stage 1: data audit, EDA, split, baselines, MLP, CNN, MLP/CNN grid search |
| 12–20 | Stage 2: RNN, LSTM, GRU, TCN, controlled comparison, HPO, finalist selection, checkpoint |
| 22–31 | Stage 3: Transformer (+ tuning), locked finalist, final test comparison, failure regimes, residual diagnostics, prediction intervals, robustness, final checkpoint, conclusion |
| 32 | Smoke test |

Expected runtime: about 25 minutes on a laptop CPU, longer on Colab's free CPU runtime. In Colab, a GPU runtime
(Runtime → Change runtime type → T4 GPU) is faster.

Section 30 saves the locked final model to `artifacts/` (committed to the repository):

| File | Content |
|---|---|
| `final_lock.json` | Locked finalist, its configuration, training settings and a SHA-256 fingerprint of its weights (written before the test evaluation) |
| `finalist_state.pt` | Weights (`state_dict`) |
| `finalist_scripted.pt` | TorchScript copy (loads without the class code) |
| `finalist_meta.json` | Configuration, window settings, target scaling, validation/test MAE, 90% interval widths by hour |
| `preprocessing.pkl` | Fitted scalers and column order |
| `smoke_sample.npz` | 5 test windows for the smoke test |

The smoke test (Section 32) loads these files and predicts a few test windows, so from a fresh clone
you only need to run the imports cell (Section 0) and the smoke test cell, with no data download or retraining.

## Reproducibility

- Random seed: 42 (NumPy and PyTorch)
- Split: chronological 60% train / 20% validation / 20% test
- Scaler fitted on the training split only
- All model and hyperparameter choices use validation MAE; the test set is only used for reporting
- The final model is locked (with a weights fingerprint) before the final test evaluation
- Results may differ slightly between machines because PyTorch training is not bit-identical across hardware and library versions.
