#!/usr/bin/env python3
"""Compute every table of the study from finished runs.

    python scripts/analyze.py [--runs runs] [--out results] [--reps 2000]

Writes to ``results/``:

    runs_long.csv             one row per run and scenario (sMAE, PM2.5 MAE/RMSE, bias, imputation sMAE, degradation)
    table_scenarios.csv       seed means per network, scenario, forecaster and configuration (H = 24)
    table_real.csv            real outages: natural histories split by the real gap at the forecast origin
    table_rq3.csv             Spearman correlation between imputation error and forecast error
    table_bootstrap.csv       paired 168-hour block bootstrap of the pre-specified comparisons
    table_verdicts.csv        decision rule applied to the bootstrap table
    table_imputer_seed.csv    SAITS spread over imputer seeds
    table_horizon.csv         sMAE at H = 12, 24 and 48
    table_comissing_real.csv  share of other channels missing during real outages
    table_bootstrap_sensitivity.csv  BiTGraph, Multivariate Ridge and LOCF / SAITS pipelines at block lengths 72,
                              168 and 336 hours
    table_latency.csv         inference latency, parameters and peak memory (when ``runs/latency.json`` exists)
    diverged_runs.csv         runs whose loss became non-finite (only when there are any)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqgap import analysis
from aqgap.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/processed")
    p.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.json")
    p.add_argument("--reps", type=int, help="bootstrap resamples (default: configs/benchmark.json)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(a.config)

    runs_long, real, diverged, index = analysis.load_runs(a.runs, a.data_root)
    if runs_long.empty:
        raise SystemExit(f"no finished runs under {a.runs}")
    runs_long.to_csv(a.out / "runs_long.csv", index=False)
    real.to_csv(a.out / "table_real.csv", index=False)
    if len(diverged):
        diverged.to_csv(a.out / "diverged_runs.csv", index=False)
    analysis.scenario_table(runs_long).to_csv(a.out / "table_scenarios.csv", index=False)
    analysis.rq3_table(runs_long).to_csv(a.out / "table_rq3.csv", index=False)
    analysis.imputer_seed_table(runs_long).to_csv(a.out / "table_imputer_seed.csv", index=False)
    analysis.horizon_table(runs_long).to_csv(a.out / "table_horizon.csv", index=False)

    h24 = runs_long[runs_long.horizon == 24]
    scenarios = {d: sorted(g.scenario.unique()) for d, g in h24.groupby("dataset")}
    bt = analysis.bootstrap_table(index, scenarios, cfg["bootstrap"], a.reps)
    bt.to_csv(a.out / "table_bootstrap.csv", index=False)
    analysis.verdicts(bt).to_csv(a.out / "table_verdicts.csv", index=False)

    ref = analysis.reference_index(a.runs)
    if ref and any(k[1] == "BiTGraph" for k in index):
        analysis.sensitivity_table(index, ref, cfg["bootstrap"], a.reps).to_csv(
            a.out / "table_bootstrap_sensitivity.csv", index=False)

    analysis.comissing_real(a.data_root, sorted(runs_long.dataset.unique())).to_csv(
        a.out / "table_comissing_real.csv", index=False)
    latency = a.runs / "latency.json"
    if latency.exists():
        analysis.latency_table(latency).to_csv(a.out / "table_latency.csv", index=False)
    n = runs_long.groupby(analysis.KEY).ngroups
    print(f"wrote {a.out}: {n} runs ({n - runs_long[runs_long.model.isin(analysis.NAIVE)].groupby(analysis.KEY).ngroups} "
          f"trained), {len(diverged)} diverged")


if __name__ == "__main__":
    main()
