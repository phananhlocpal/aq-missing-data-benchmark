#!/usr/bin/env python3
"""Inference latency, parameters and peak memory of the pipelines on a dedicated GPU (no other job running).

    python scripts/measure_latency.py [--runs runs]

Times one forward pass with CUDA synchronization (10 warm-up and 50 timed repetitions) for a single window (B = 1,
the hourly alert of one network) and a batch (B = 64) on the three networks (Beijing 156 channels, Shanghai 15,
London 59). The peak memory is ``torch.cuda.max_memory_allocated`` after the warm-up (weights of the forecaster and of
the frozen imputer, inputs and activations; not the reserved memory). Parameters are split into trainable (forecaster)
and frozen (imputer). Weights are random: cost does not depend on training. Learned imputers are loaded from
``runs/imputers``. Writes
``runs/latency.json``; ``scripts/analyze.py`` turns it into ``results/table_latency.csv``.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from aqgap.data import Series
from aqgap.imputer import FrozenImputer, imputer_dir
from aqgap.bitgraph import BiTGraphForecaster
from aqgap.io import read_json, write_json
from aqgap.models import GRUDForecaster, Pipeline
from aqgap.ridge import RidgeImputer, fit_training_covariance

NETWORKS = ("beijing_multisite", "shanghai_confirmation", "kdd2018_london")


@torch.no_grad()
def time_forward(model, x, m, cal, warmup=10, reps=50):
    model.eval()
    for _ in range(warmup):
        model(x, m, cal)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        model(x, m, cal)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    peak_mib = torch.cuda.max_memory_allocated() / 1024.0 ** 2
    times.sort()
    return {"peak_infer_mib": peak_mib, "median_ms": statistics.median(times), "p25_ms": times[len(times) // 4],
            "p75_ms": times[(3 * len(times)) // 4], "mean_ms": statistics.mean(times)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/processed")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the latency benchmark")
    device = torch.device("cuda:0")
    table = read_json(ROOT / "configs/hyperparameters.json")
    arch = read_json(ROOT / "configs/benchmark.json")["bitgraph"]["arch"]
    tslib = ROOT / "external/TSLib"
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "results": []}
    for dataset in NETWORKS:
        series = Series(a.data_root / dataset, 24)
        channels = len(series.columns)
        it_hp = dict(table["iTransformer"], d_ff=2 * table["iTransformer"]["d_model"])
        pt_hp = dict(table["PatchTST"])

        def imputer(kind):
            path = imputer_dir(a.runs, kind, 2021, dataset)
            return FrozenImputer(kind, path / "imputer.pt", channels, read_json(path / "result.json")["hp"], device)

        def frozen(model):
            imp = getattr(model, "imputer", None)
            return sum(q.numel() for q in imp.core.parameters()) if imp is not None else 0

        table_cfg = read_json(ROOT / "configs/benchmark.json")
        def ridge_imp():
            lam = float(table_cfg["ridge"]["selected_lambda"][dataset])
            return RidgeImputer(fit_training_covariance(series), lam, device)

        pipelines = [
            ("iTransformer", "locf", lambda: Pipeline("iTransformer", "locf", it_hp, channels, 24, tslib)),
            ("iTransformer", "decay", lambda: Pipeline("iTransformer", "decay", it_hp, channels, 24, tslib)),
            ("iTransformer", "indicator", lambda: Pipeline("iTransformer", "indicator", it_hp, channels, 24, tslib)),
            ("iTransformer", "saits",
             lambda: Pipeline("iTransformer", "saits", it_hp, channels, 24, tslib, imputer("saits"))),
            ("PatchTST", "ridge", lambda: Pipeline("PatchTST", "ridge", pt_hp, channels, 24, tslib, ridge_imp())),
            ("PatchTST", "saits", lambda: Pipeline("PatchTST", "saits", pt_hp, channels, 24, tslib, imputer("saits"))),
            ("PatchTST", "brits", lambda: Pipeline("PatchTST", "brits", pt_hp, channels, 24, tslib, imputer("brits"))),
            ("GRUD", "grud", lambda: GRUDForecaster(channels, 24, hidden=int(table["GRUD"]["hidden"]))),
            ("BiTGraph", "bitgraph",
             lambda: BiTGraphForecaster(channels, 24, ROOT / "external/BiTGraph", device, arch)),
        ]
        for name, strategy, build in pipelines:
            model = build().to(device).eval()
            trainable, frozen_params = sum(q.numel() for q in model.parameters()), frozen(model)
            for batch in (1, 64):
                x = torch.randn(batch, 96, channels, device=device)
                m = torch.ones(batch, 96, channels, dtype=torch.bool, device=device)
                m[:, -24:, 0] = False
                stats = time_forward(model, x, m, torch.zeros(batch, 96, 4, device=device))
                out["results"].append({"dataset": dataset, "channels": channels, "model": name, "strategy": strategy,
                                       "batch_size": batch, "total_parameters": trainable + frozen_params,
                                       "trainable_parameters": trainable, "frozen_parameters": frozen_params,
                                       "ms_per_window": stats["median_ms"] / batch, **stats})
                print(f"{dataset:18s} {name:12s} {strategy:10s} B={batch:2d} median {stats['median_ms']:7.2f} ms "
                      f"peak {stats['peak_infer_mib']:6.1f} MiB",
                      flush=True)
            del model
            torch.cuda.empty_cache()
    write_json(a.runs / "latency.json", out)
    print("saved", a.runs / "latency.json")


if __name__ == "__main__":
    main()
