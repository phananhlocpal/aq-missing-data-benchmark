# Protocol

The study that the code implements.

## 1. Questions

1. **Gap position and length.** How does error grow when the last 6-96 hours of a target are missing, and does an
   interior gap behave differently?
2. **Imputation quality.** Does a more accurate imputation give a more accurate forecast?
3. **Breadth.** Do the conclusions hold under random missingness, loss of many targets, loss of whole stations and
   real outages?
4. **Training-time outages.** What does outage simulation in training add, separately from the strategy?

## 2. Data

| Network | Hours | Stations | Channels | Targets | Missing | Period |
|---|---|---|---|---|---|---|
| Beijing Multi-Site | 35,064 | 12 | 156 | 72 | 1.4% | 2013-2017 |
| Shanghai (UCI PM2.5) | 52,584 | 3 | 15 | 3 | 10.4% | 2010-2015 |
| London (KDD Cup 2018) | 10,920 | 24 | 59 | 59 | 15.7% | 2017-2018 |

* Beijing: pollutants and meteorology per station (targets: the 72 pollutant series). Shanghai: PM2.5 at three sites
  plus shared meteorology. London: pollutants only; seven targets without validation or test observations are not
  scored.
* Missing values stay NaN. Per-channel mean and standard deviation come from observed training values.
* Chronological split 70% / 10% / 20%. Input window 96 h, horizon H = 24 h (12 and 48 in one stage). Labels are scored
  only where observed.

## 3. Strategies

All strategies use only the 96-hour input window.

| Id | Group | Description |
|---|---|---|
| `mean`, `locf`, `linear` | fill | training mean; last observation carried forward; linear interpolation inside the window |
| `ridge` | impute | closed-form Multivariate Ridge regression from training observed covariance ($\lambda$ tuned on validation) |
| `saits`, `brits` | impute | PyPOTS 2.0 imputer, trained once per network and frozen |
| `saitsuni` | impute | SAITS applied to one channel at a time (temporal-only control) |
| `mask` | mask | LOCF plus a learned per-entry layer on [value, mask, log age] |
| `decay` | mask | GRU-D style decay between LOCF and the mean |
| `indicator` | mask | [LOCF value, mask] as 2C variates (iTransformer and SOFTS only) |
| `grud` | mask | GRU-D (PyPOTS backbone) with a linear H-step head |

References without training: persistence and seasonal naive (24 h earlier).

**Forecasters.** DLinear, PatchTST, iTransformer (Time-Series-Library, `4e938a1`) and SOFTS (`f5d35fd`), unchanged
except that `x_enc /= stdev` is made out of place so gradients reach a trainable input layer. **BiTGraph** (Chen et
al., ICLR 2024; commit `4f1d05b`) is a direct forecaster that takes the mask as input; its network class is
unmodified, and `aqgap/bitgraph.py` zeroes every unobserved cell, so there is no imputation step and no window
normalization.

## 4. Training

* MAE loss on observed target labels (standardized); 10 epochs, Adam, cosine schedule, batch 32, gradient clip 1.0.
  The checkpoint with the lowest validation sMAE is kept. BiTGraph: 15 epochs.
* **Training-time outages (`aug = 1`).** Each window is left unchanged (p = 0.25), hit by random point removal
  (p = 0.25, rate ~ U(0.1, 0.3)) or by block removal (p = 0.5; each channel with probability 0.25 loses a block of
  1-96 h, at the window end with probability 0.5). `aug = 0` trains on natural histories. BiTGraph always uses
  `aug = 1`.
* **Hyper-parameters.** A small grid per forecaster, searched with `locf`, `aug = 0`, seed 2021 on the mean
  validation sMAE of Beijing and Shanghai, then fixed for all strategies (`configs/hyperparameters.json`,
  `results/tuning_report.csv`). SOFTS reuses iTransformer's values; London reuses all values. The BiTGraph learning
  rate (0.001 vs. 0.0003) was chosen the same way and kept for London.
* **Imputers.** SAITS: 2 layers, d_model 256, 4 heads, d_ffn 128; BRITS: hidden 128; up to 100 epochs, early stopping
  (patience 10) with 20% of observed values additionally hidden. Not tuned. Multivariate Ridge (`aqgap/ridge.py`) estimates
  a PSD pairwise observed covariance matrix on the training split and selects $\lambda \in \{0.001, 0.01, 0.05, 0.1, 0.5, 1.0\}$
  on the validation split with 20% random masking (`selected_lambda`: 0.01 Beijing, 0.1 Shanghai and London).
* Training outages are drawn on the CPU in `core` (`--aug-sampler cpu`) and on the GPU in all other stages (`device`): same distribution, different random streams.
* A run with non-finite loss is recorded as `diverged` and is neither repeated nor re-tuned.
* Seeds 2021-2023. The core SAITS imputer uses seed 2021; `saits-matched` and the horizon runs use the forecaster seed.

## 5. Evaluation scenarios

Outages are applied to test inputs on top of real missingness, drawn from a SHA-256 seeded generator per (network,
origin, family) so every model sees the same removed entries.

| Scenario | Removed | Scored |
|---|---|---|
| `natural` | nothing | all targets |
| `random10`, `random30` | each entry with probability 0.10 / 0.30 | all targets |
| `tail{6,24,48,96}` | last g hours of one target | that target |
| `mid{6,24,48}` | g hours of one target, ending 24 h before the origin | that target |
| `multi{25,50}_g{24,96}` | last g hours of 25% / 50% of targets | those targets |
| `station{25,50}_g{24,96}` | last g hours of all channels of 25% / 50% of stations (Beijing, London) | their targets |

**Real outages.** Under `natural` histories, origins are stratified by how long the target had really been unobserved:
observed, 6-23 h, or 24 h and more (1-5 h gaps are not stratified).

## 6. Metrics and inference

* **sMAE:** MAE divided by the training standard deviation of the target, equally weighted over targets. Also PM2.5
  MAE / RMSE (ug/m3), standardized bias, degradation (scenario sMAE / natural sMAE) and imputation MAE on removed,
  really observed entries.
* **Intervals:** paired moving-block bootstrap (168 h blocks, 2,000 resamples) over per-origin errors pooled across
  seeds; each comparison has its own generator seed, so results do not depend on computation order.
* **Decision rule.** A is better (worse) than B in a scenario only if the 95% interval of e_A - e_B lies below
  (above) zero on every applicable network for at least two of the three forecasters (the single forecaster when the
  comparison is defined for one). Otherwise: no consistent difference.
* **Block-length sensitivity** (`aqgap.analysis.sensitivity_table`): BiTGraph, iTransformer + SAITS and iTransformer +
  LOCF compared pairwise at 72, 168 and 336 h blocks, in `natural`, the 17 outage scenarios and the real-outage strata
  (6-23 h and 24 h+; Shanghai has five 24 h+ episodes and is descriptive only). Outside the decision rule.
* **RQ2:** Spearman correlation of imputation error and forecast error over the six window strategies per
  (network, forecaster, scenario).
* **Inference cost** (`scripts/measure_latency.py`): one RTX A4000, FP32, median of 50 forward passes after 10
  warm-ups at batch 1 and 64, peak CUDA memory, trainable and frozen parameters.

## 7. Stages and run counts

| Stage | Content | Runs |
|---|---|---|
| `core` | Beijing, Shanghai: `mean`, `locf`, `linear`, `saits`, `mask` on DLinear, PatchTST, iTransformer, and GRU-D; `aug` {0, 1}; 3 seeds | 192 |
| `controls` | `decay`, `indicator`, `saitsuni`, `brits`, `saits-matched`, re-tuned GRU-D (`aug = 1`), plus five runs of the original wider design | 65 |
| `horizons` | H = 12, 48: `locf`, `saits`, `decay` on DLinear and iTransformer | 72 |
| `london` | London: five strategies on three forecasters, plus `indicator`, `brits`, `saitsuni`, GRU-D | 60 |
| | | **389** |
| `bitgraph` | BiTGraph on three networks, 3 seeds | 9 |
| `ridge` | Multivariate Ridge + PatchTST and + iTransformer on three networks, 3 seeds | 18 |
| | | **416** |
| `reference` | iTransformer (18) and PatchTST (18) with `locf` and `saits`, retrained on RTX A4000 | 36 (not counted) |

Persistence and seasonal naive add 6 jobs without training; 13 learned imputers (plus closed-form Ridge) precede the
forecasters. `reference` runs appear only in `table_bootstrap_sensitivity.csv`; the main tables use the 389 earlier runs,
with `bitgraph` and `ridge` added for their respective comparisons.
