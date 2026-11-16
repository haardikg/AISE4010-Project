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
| 3 | Lab 11 | Transformer, final test, failure analysis | — |

## Setup

Requires Python 3.10+.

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
| 21 | Smoke test |

Expected runtime: about 15 minutes on a laptop CPU, longer on Colab's free CPU runtime. In Colab, a GPU runtime
(Runtime → Change runtime type → T4 GPU) is faster.

Section 19 saves the Stage 2 finalist (weights, a TorchScript copy, its configuration and the
fitted scalers) to `artifacts/` (not committed). The smoke test (Section 21) loads those files
and predicts a few test windows, so after a restart you only need to run the imports cell and
the smoke test cell, with no retraining.

## Reproducibility

- Random seed: 42 (NumPy and PyTorch)
- Split: chronological 60% train / 20% validation / 20% test
- Scaler fitted on the training split only
- All model and hyperparameter choices use validation MAE; the test set is only used for reporting
- Results may differ slightly between machines because PyTorch training is not bit-identical across hardware and library versions.
