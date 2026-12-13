#!/usr/bin/env python3
"""Train one pipeline (strategy + forecaster) and evaluate it on every outage scenario.

Examples::

    python scripts/train_forecaster.py --model PatchTST --strategy linear --aug 1 \\
        --dataset beijing_multisite --seed 2021 --out runs/demo
    python scripts/train_forecaster.py --model persistence --dataset shanghai_confirmation --out runs/naive

``--model GRUD`` fixes the strategy to ``grud`` and ``--model BiTGraph`` to ``bitgraph`` (the official network, 15 epochs); ``persistence`` and ``seasonal`` need no training. The result is
written to ``--out``: ``run.json`` (settings), ``result.json`` (summary), ``eval/*.npz`` (per-origin errors) and
``checkpoints/best.pth``. Hyper-parameters come from ``configs/hyperparameters.json`` (key ``--hp-key``, default the
model name); ``--hp key=value`` overrides them for the tuning stage.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from aqgap.bitgraph import BiTGraphForecaster
from aqgap.data import Series
from aqgap.engine import evaluate, fit, set_seed, summarize
from aqgap.imputer import FrozenImputer, imputer_dir
from aqgap.io import read_json, write_json
from aqgap.models import CHANNEL_MIXING, FORECASTERS, IMPUTED, NAIVE, STRATEGIES, GRUDForecaster, Naive, Pipeline
from aqgap.ridge import RidgeImputer, fit_training_covariance, tune_ridge_lambda
from aqgap.scenarios import names as scenario_names


def parse_value(v):
    try:
        return int(v)
    except ValueError:
        return float(v)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=FORECASTERS + ("GRUD", "BiTGraph") + NAIVE)
    p.add_argument("--strategy", default="locf", choices=STRATEGIES + ("grud", "bitgraph"))
    p.add_argument("--config-id", help="label stored with the run (default: the strategy)")
    p.add_argument("--stage", default="", help="label stored with the run")
    p.add_argument("--aug", type=int, default=0, choices=(0, 1), help="1: train with simulated outages")
    p.add_argument("--horizon", type=int, default=24, choices=(12, 24, 48))
    p.add_argument("--imputer-seed", type=int, default=2021)
    p.add_argument("--aug-sampler", default="cpu", choices=("cpu", "device"))
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--hyperparameters", type=Path, default=ROOT / "configs/hyperparameters.json")
    p.add_argument("--hp-key", help="entry of the hyper-parameter file (default: the model name)")
    p.add_argument("--hp", nargs="*", default=None, help="key=value overrides (tuning stage)")
    p.add_argument("--natural-only", action="store_true", help="evaluate natural histories only (tuning stage)")
    p.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.json")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/processed")
    p.add_argument("--runs", type=Path, default=ROOT / "runs", help="root that holds runs/imputers")
    p.add_argument("--out", type=Path, required=True, help="run directory")
    p.add_argument("--cpu", action="store_true", help="smoke tests only")
    p.add_argument("--max-batches", type=int, help="smoke tests only")
    p.add_argument("--max-origins", type=int, help="smoke tests only")
    p.add_argument("--epochs", type=int, help="smoke tests only")
    a = p.parse_args()
    if not a.cpu and not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (use --cpu for smoke tests).")
    cfg = read_json(a.config)
    strategy = {"GRUD": "grud", "BiTGraph": "bitgraph"}.get(a.model) or ("locf" if a.model in NAIVE else a.strategy)
    if a.model in FORECASTERS and strategy in ("grud", "bitgraph"):
        raise SystemExit(f"strategy {strategy} is only for its own model")
    if strategy == "indicator" and a.model not in CHANNEL_MIXING:
        raise SystemExit("indicator (extra mask variates) is only defined for channel-mixing forecasters: DLinear and "
                         "PatchTST share weights over variates, so their output would equal LOCF")
    config_id = a.config_id or strategy
    aug = 0 if a.model in NAIVE else a.aug
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if a.cpu else "cuda:0")
    set_seed(a.seed)
    if not a.cpu:
        torch.cuda.reset_peak_memory_stats()
    series = Series((a.data_root / a.dataset).resolve(), a.horizon)
    channels, horizon = len(series.columns), a.horizon

    hp = {}
    if a.model not in NAIVE:
        if a.hp is not None:
            hp = dict(cfg["defaults"][a.model])
            for item in a.hp:
                k, v = item.split("=")
                hp[k] = parse_value(v)
        else:
            hp = dict(read_json(a.hyperparameters)[a.hp_key or a.model])
        if a.model in CHANNEL_MIXING:
            hp["d_ff"] = 2 * hp["d_model"]
    train_cfg = dict(cfg["train"], learning_rate=hp.get("learning_rate"))
    if a.model == "BiTGraph":
        train_cfg["epochs"] = cfg["bitgraph"]["epochs"]
    if a.epochs:
        train_cfg["epochs"] = a.epochs

    if a.model in NAIVE:
        model = Naive(a.model, horizon)
    elif a.model == "GRUD":
        model = GRUDForecaster(channels, horizon, hidden=int(hp["hidden"]))
    elif a.model == "BiTGraph":
        model = BiTGraphForecaster(channels, horizon, ROOT / "external/BiTGraph", device, cfg["bitgraph"]["arch"])
    else:
        imputer = None
        if strategy == "ridge":
            r_cfg = cfg["ridge"]
            cov, lam, _, _ = tune_ridge_lambda(
                series, device, grid=tuple(r_cfg["lambda_grid"]),
                val_hide=float(r_cfg["val_hide"]), seed=int(r_cfg["seed"]),
            )
            imputer = RidgeImputer(cov, lam, device)
        elif strategy in IMPUTED:
            path = imputer_dir(a.runs.resolve(), strategy, a.imputer_seed, a.dataset)
            if not (path / "result.json").exists():
                raise SystemExit(f"{strategy} imputer missing ({path}): run scripts/train_imputer.py first")
            imputer = FrozenImputer(strategy, path / "imputer.pt", channels, read_json(path / "result.json")["hp"],
                                    device)
        model = Pipeline(a.model, strategy, hp, channels, horizon, ROOT / "external/TSLib", imputer)
    model = model.to(device)
    n_params = sum(q.numel() for q in model.parameters() if q.requires_grad)
    smoke = bool(a.cpu or a.max_batches or a.max_origins or a.epochs)
    identity = {"model": a.model, "strategy": strategy, "config_id": config_id, "stage": a.stage, "aug": aug,
                "horizon": horizon, "dataset": a.dataset, "seed": a.seed,
                "imputer_seed": a.imputer_seed if strategy in IMPUTED else None, "aug_sampler": a.aug_sampler}
    write_json(out / "run.json", {
        **identity, "hp": hp, "train": train_cfg, "augmentation": cfg["augmentation"] if aug else None,
        "parameters": n_params, "gpu": torch.cuda.get_device_name(0) if not a.cpu else "cpu",
        "torch": torch.__version__})

    eval_batch = 512 if strategy in IMPUTED else 256
    if a.model == "BiTGraph":
        eval_batch = cfg["bitgraph"]["eval_batch_large" if channels > 100 else "eval_batch_small"]
    fitted = None
    if a.model not in NAIVE:
        fitted = fit(model, series, train_cfg, cfg["augmentation"] if aug else None, device, out, a.seed,
                     max_batches=a.max_batches, aug_sampler=a.aug_sampler, eval_batch=eval_batch)
        if fitted.get("diverged"):
            write_json(out / "result.json", {
                "status": "diverged", "diverged_epoch": fitted.get("diverged_epoch"), **identity, "hp": hp,
                "parameters": n_params, "best_epoch": fitted["best_epoch"],
                "training_seconds": fitted["training_seconds"], "history": fitted["history"], "smoke": smoke})
            print("diverged", out, "at epoch", fitted.get("diverged_epoch"))
            return
        model.load_state_dict(torch.load(out / "checkpoints" / "best.pth", map_location=device, weights_only=True))

    has_stations = any(s is not None for s in series.stations())
    test_names = ["natural"] if a.natural_only else scenario_names(has_stations)
    (out / "eval").mkdir(exist_ok=True)
    summary = {}
    for split, names in (("val", ["natural"]), ("test", test_names)):
        res = evaluate(model, series, split, names, device, batch=eval_batch, max_origins=a.max_origins)
        for name, arrays in res.items():
            np.savez_compressed(out / "eval" / f"{split}_{name}.npz", **arrays)
            summary[f"{split}/{name}"] = summarize(arrays, series)
    write_json(out / "result.json", {
        "status": "complete", **identity, "hp": hp, "parameters": n_params,
        "best_epoch": fitted["best_epoch"] if fitted else None,
        "training_seconds": fitted["training_seconds"] if fitted else 0.0,
        "history": fitted["history"] if fitted else None,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated() if not a.cpu else None,
        "smoke": smoke, "summary": summary})
    print("done", out, "val sMAE", summary["val/natural"]["smae"], "test sMAE", summary["test/natural"]["smae"])


if __name__ == "__main__":
    main()
