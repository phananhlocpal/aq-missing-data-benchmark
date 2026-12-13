#!/usr/bin/env python3
"""Run the whole benchmark. Finished jobs are skipped, so the same command resumes after an interruption.

    python scripts/run_benchmark.py status                      # finished / total jobs per stage
    python scripts/run_benchmark.py list --stage core           # every job and whether it is done
    python scripts/run_benchmark.py run --workers 4             # imputers, core, controls, horizons, london
    python scripts/run_benchmark.py run --stage tune --workers 4   # optional: re-derive the hyper-parameters
    python scripts/run_benchmark.py select                      # tuning results -> configs/hyperparameters.json

``run`` without ``--stage`` executes ``imputers,core,controls,horizons,london`` in this order with the hyper-parameters
in ``configs/hyperparameters.json``. Each job is one call of ``scripts/train_imputer.py`` or
``scripts/train_forecaster.py``; see ``aqgap/experiments.py`` for the grid.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqgap import experiments


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("status", "list", "run", "select"))
    p.add_argument("--stage", help="comma-separated stages (default: all but tune)")
    p.add_argument("--workers", type=int, default=4, help="concurrent jobs on the GPU")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    a = p.parse_args()
    stages = a.stage or ",".join(experiments.DEFAULT_STAGES)
    if a.action == "select":
        table, _ = experiments.select_hyperparameters(a.runs)
        print("wrote configs/hyperparameters.json:", ", ".join(table))
        return 0
    if a.action == "status":
        for stage in experiments.STAGES:
            js = experiments.jobs(stage, a.runs)
            print(f"{stage:9} {sum(experiments.is_done(j) for j in js):4d} / {len(js)} done")
        return 0
    if a.action == "list":
        for j in experiments.jobs(stages, a.runs):
            print("done" if experiments.is_done(j) else "todo", j["name"])
        return 0
    return experiments.run(stages, a.workers, a.runs)


if __name__ == "__main__":
    sys.exit(main())
