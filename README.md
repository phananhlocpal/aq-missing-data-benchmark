# AQGap: Missing-Data Strategies for Air Quality Forecasting under Monitoring Station Outages

Code and results for *A Systematic Evaluation of Missing-Data Strategies for Air Quality Forecasting under Monitoring
Station Outages*.

Loc Phan¹, Tham Vo¹ · ¹Faculty of Information Technology, Nguyen Tat Thanh University, Ho Chi Minh City, Vietnam

AQGap compares how to forecast hourly air quality when monitoring stations stop reporting: fill the gap before
forecasting, impute it with a learned model, or let the forecaster handle the mask. All methods are evaluated under one
protocol ([docs/PROTOCOL.md](docs/PROTOCOL.md)).

* **Task.** Forecast the next 24 hours of every pollutant target from a 96-hour window with real and simulated gaps.
* **Data.** Beijing (12 stations), Shanghai (3) and London (24), all public.
* **Strategies (11).** Window filling (mean, LOCF, linear, Multivariate Ridge); frozen learned imputers (SAITS, BRITS,
  temporal-only SAITS); mask-aware inputs (mask layer, input decay, mask variates, GRU-D).
* **Forecasters.** DLinear, PatchTST, iTransformer, SOFTS, and BiTGraph as a dedicated incomplete-input model.
* **Outages.** Random removal, end-of-window and interior gaps, loss of several targets or whole stations, and real
  outages. All models see identical removed entries.
* **Scale.** 416 trained runs with three seeds (389 base runs, 9 BiTGraph, 9 Multivariate Ridge + PatchTST, 9
  Multivariate Ridge + iTransformer), plus 36 reference runs on RTX A4000 for matched paired comparisons (18 iTransformer
  and 18 PatchTST runs with LOCF and SAITS).

## Main results

sMAE (lower is better; MAE divided by the training standard deviation of each target), iTransformer trained with
outage simulation, mean of three seeds. The full grid is in `results/table_scenarios.csv`.

| Network | Scenario | LOCF | SAITS | Ridge | Mask layer | BiTGraph |
|---|---|---|---|---|---|---|
| Beijing | natural | 0.454 | 0.452 | 0.452 | 0.487 | **0.429** |
| Beijing | last 24 h of one target missing | 0.593 | **0.462** | 0.464 | 0.634 | 0.491 |
| Beijing | last 96 h of 50% of stations missing | 0.750 | 0.503 | **0.470** | 0.721 | 0.539 |
| Shanghai | natural | 0.404 | 0.403 | 0.405 | 0.398 | **0.393** |
| Shanghai | last 24 h of one target missing | 0.577 | 0.408 | **0.404** | 0.563 | 0.456 |
| London | natural | 0.599 | 0.598 | 0.597 | n/a | **0.583** |
| London | last 24 h of one target missing | 0.747 | **0.619** | 0.624 | n/a | 0.666 |
| London | last 96 h of 50% of stations missing | 0.735 | **0.630** | 0.635 | n/a | 0.680 |

## Installation

Python 3.10. A CUDA GPU is needed for training only; analysis and tests run on a CPU.

```bash
pip install -r requirements.txt
python scripts/setup_third_party.py   # Time-Series-Library, SOFTS, BiTGraph at pinned commits
python scripts/prepare_data.py        # downloads and processes the three datasets (needs bsdtar or unar)
pytest -q
```

## Reproduction

```bash
python scripts/run_benchmark.py status          # progress per stage
python scripts/run_benchmark.py run --workers 4 # all stages, resumable
python scripts/measure_latency.py               # latency, parameters, peak memory
python scripts/analyze.py                       # tables in results/
python scripts/make_figures.py                  # figures/
```

Hyper-parameters are fixed in `configs/hyperparameters.json`; `run --stage tune` followed by `select` re-derives them.
`make smoke` runs one pipeline on a CPU as a sanity check. The 389 main runs take about 180 GPU hours; BiTGraph, Ridge,
reference runs and cost measurements used one NVIDIA RTX A4000. Seeds and outage draws are fixed, but results are not
bit-identical across GPUs and library versions.

## Repository structure

```
aqgap/            package: data, fill, ridge, imputers, models, outage simulation, training, grid, analysis
scripts/          command-line entry points
configs/          benchmark.json (frozen settings), hyperparameters.json (selected values)
docs/PROTOCOL.md  protocol, metrics, decision rule
results/          result tables (below)
tests/
```

| Table | Content |
|---|---|
| `runs_long.csv` | per run and scenario: sMAE, PM2.5 MAE/RMSE, bias, imputation error, degradation |
| `table_scenarios.csv` | seed means per network, scenario, forecaster and configuration |
| `table_real.csv` | real outages, split by gap length at the forecast origin |
| `table_rq3.csv` | Spearman correlation between imputation and forecast error |
| `table_horizon.csv`, `table_imputer_seed.csv` | H = 12, 24, 48; imputer-seed spread |
| `table_bootstrap_sensitivity.csv` | BiTGraph vs. iTransformer + SAITS/LOCF; PatchTST + Ridge and iTransformer + Ridge vs. LOCF/SAITS (and BiTGraph); paired block bootstrap |
| `table_latency.csv` | inference latency, peak memory, parameters |
| `table_comissing_real.csv`, `tuning_report.csv` | co-missingness in real outages; hyper-parameter search |

Per-origin error files (`runs/*/eval/*.npz`, about 10 GB) are not included; `scripts/analyze.py` regenerates every
table from them.

## Third-party code and data

* [Time-Series-Library](https://github.com/thuml/Time-Series-Library) (`4e938a1`),
  [SOFTS](https://github.com/Secilia-Cxy/SOFTS) (`f5d35fd`), [BiTGraph](https://github.com/chenxiaodanhit/BiTGraph)
  (`4f1d05b`): cloned by `setup_third_party.py`, used unchanged except one out-of-place rewrite in the first two
  (see `aqgap/models.py`).
* [PyPOTS](https://github.com/WenjieDu/PyPOTS) 2.0 for SAITS, BRITS and the GRU-D backbone.
* Data, downloaded from the original sources and not redistributed: Beijing Multi-Site Air Quality (UCI,
  DOI 10.24432/C5RK5G), PM2.5 Data of Five Chinese Cities (UCI, DOI 10.24432/C52K58), KDD Cup 2018 with missing
  values (Monash archive, DOI 10.5281/zenodo.4656719).
