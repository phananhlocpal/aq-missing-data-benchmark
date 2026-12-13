#!/usr/bin/env python3
"""Train one imputer. It is frozen afterwards and shared by every forecaster that uses it.

    python scripts/train_imputer.py --kind saits|saitsuni|brits --dataset beijing_multisite [--seed 2021]

Writes ``runs/imputers/<kind>-s<seed>/<dataset>/{imputer.pt, result.json}``.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from aqgap.data import Series
from aqgap.engine import Tensors, set_seed
from aqgap.fill import fill
from aqgap.imputer import KINDS, FrozenImputer, imputer_dir, train
from aqgap.io import read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", default="saits", choices=KINDS)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.json")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/processed")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--cpu", action="store_true", help="smoke tests only")
    p.add_argument("--epochs", type=int, help="override (smoke tests only)")
    a = p.parse_args()
    if not a.cpu and not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (use --cpu for smoke tests).")
    cfg = read_json(a.config)
    hp = dict(cfg[a.kind])
    if a.epochs:
        hp["epochs"], hp["patience"] = a.epochs, min(hp["patience"], a.epochs)
    device = "cpu" if a.cpu else "cuda:0"
    out = imputer_dir(a.runs.resolve(), a.kind, a.seed, a.dataset)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    series = Series((a.data_root / a.dataset).resolve(), cfg["horizon"])
    start = time.time()
    model, info = train(series, a.kind, hp, device, a.seed)
    path = out / "imputer.pt"
    torch.save(model.model.state_dict(), path)
    seconds = time.time() - start
    # sanity check on validation windows: hide 20% of the observed entries (fixed seed), compare with LOCF and linear
    frozen = FrozenImputer(a.kind, path, len(series.columns), hp, device)
    tens = Tensors(series, device)
    origins = series.origins("val")[:: hp["stride"]]
    rng = np.random.default_rng(99)
    errs = {a.kind: [0.0, 0], "locf": [0.0, 0], "linear": [0.0, 0]}
    for i in range(0, len(origins), 128):
        x, m, _, _, _ = tens.batch(origins[i:i + 128])
        hide = torch.from_numpy(rng.random(tuple(x.shape)) < 0.2).to(m.device) & m
        m2 = m & ~hide
        filled = {a.kind: frozen(torch.where(m2, x, torch.zeros_like(x)), m2),
                  "locf": fill(x, m2, "locf"), "linear": fill(x, m2, "linear")}
        for k, v in filled.items():
            errs[k][0] += float(torch.where(hide, (v - torch.nan_to_num(x)).abs(), 0.0).sum())
            errs[k][1] += int(hide.sum())
    check = {k: s / max(n, 1) for k, (s, n) in errs.items()}
    write_json(out / "result.json", {
        "status": "complete", "smoke": bool(a.cpu or a.epochs), "kind": a.kind, "seed": a.seed, "dataset": a.dataset,
        "hp": hp, "training_seconds": seconds, **info, "val_random20_imputation_smae": check, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if not a.cpu else "cpu"})
    print("done", out, check)


if __name__ == "__main__":
    main()
