"""The complete experiment grid and a resumable, dependency-aware scheduler.

Stages, in dependency order::

    imputers   13 imputers (SAITS, SAITS temporal-only, BRITS) that the forecasting pipelines need
    tune       hyper-parameter search (optional: the selected values ship in configs/hyperparameters.json)
    core       192 trained runs (+ 4 untrained references): Beijing and Shanghai, H = 24, five strategies x
               {without, with} training-time outages, three seeds, plus GRU-D
    controls   65 runs: input decay, mask indicator variates, temporal-only SAITS, BRITS, SAITS with matched imputer
               seeds, re-tuned GRU-D (H = 24, with training-time outages). Five of them (decay and temporal-only
               SAITS without outages) were finished before the reduced design was adopted and are kept.
    horizons   72 runs: H = 12 and 48 with LOCF, SAITS and decay on DLinear and iTransformer
    london     60 runs (+ 2 references): the London network, H = 24, no re-tuning
    bitgraph   9 runs: the official BiTGraph network on the three networks, three seeds, H = 24, 15 epochs
    ridge      18 runs: Multivariate Ridge imputation + PatchTST and + iTransformer on the three networks, three
               seeds, H = 24
    reference  36 runs: iTransformer paired comparisons for BiTGraph (18 runs) and PatchTST paired comparisons
               for Multivariate Ridge (18 runs: LOCF and SAITS on three networks, three seeds)

The ``core``, ``controls``, ``horizons`` and ``london`` stages contain 389 trained runs; adding ``bitgraph`` and
``ridge`` yields 416. The ``reference`` runs are not counted among them. A job is finished when
its ``result.json`` exists with status ``complete`` (or ``diverged``) and ``smoke`` false, so the same command resumes
after an interruption.
"""

import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

from .imputer import imputer_dir
from .io import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
CFG = read_json(ROOT / "configs/benchmark.json")
STAGES = ("imputers", "tune", "core", "controls", "horizons", "london", "bitgraph", "ridge", "reference")
DEFAULT_STAGES = ("imputers", "core", "controls", "horizons", "london", "bitgraph", "ridge", "reference")
CORE_DATASETS = CFG["datasets"]["core"]
LONDON = CFG["datasets"]["london"]
ALL_DATASETS = CFG["datasets"]["bitgraph"]
SEEDS = CFG["seeds"]
FORECASTERS = CFG["forecasters"]
# larger networks first, then more expensive models first, so that the long jobs start early
DATASET_COST = {"beijing_multisite": 0, "shanghai_confirmation": 1, "kdd2018_london": 2}
MODEL_COST = {"BiTGraph": 0, "PatchTST": 0, "iTransformer": 1, "SOFTS": 1, "GRUD": 2, "DLinear": 3, "persistence": 9, "seasonal": 9}
RETUNE_GRID = {"learning_rate": [1e-4, 3e-4], "hidden": [64, 128]}
BITGRAPH_GRID = CFG["grid"]["BiTGraph"]


def run_dir(runs, stage, model, config_id, aug, horizon, dataset, seed, tag=""):
    return runs / stage / f"{model}__{config_id}__aug{aug}__h{horizon}{tag}" / dataset / f"s{seed}"


def grid(table):
    keys = sorted(table)
    for values in itertools.product(*(table[k] for k in keys)):
        hp = dict(zip(keys, values))
        yield hp, "-" + "-".join(f"{k[:3]}{v:g}" for k, v in sorted(hp.items()))


def _imputer_job(runs, kind, seed, dataset):
    cmd = [sys.executable, "scripts/train_imputer.py", "--kind", kind, "--dataset", dataset, "--seed", str(seed),
           "--runs", str(runs)]
    return {"stage": "imputers", "dir": imputer_dir(runs, kind, seed, dataset), "cmd": cmd, "needs": [],
            "name": f"imputers/{kind}-s{seed}/{dataset}", "key": (DATASET_COST[dataset], 0)}


def _forecaster_job(runs, stage, model, dataset, seed, *, strategy="locf", config_id=None, aug=1, horizon=24,
                    imputer_seed=2021, sampler="device", hp_key=None, hp=None, tag="", natural_only=False):
    config_id = config_id or strategy
    folder = run_dir(runs, stage, model, config_id, aug, horizon, dataset, seed, tag)
    cmd = [sys.executable, "scripts/train_forecaster.py", "--model", model, "--strategy", strategy,
           "--config-id", config_id, "--aug", str(aug), "--horizon", str(horizon), "--dataset", dataset,
           "--seed", str(seed), "--aug-sampler", sampler, "--stage", stage, "--out", str(folder)]
    needs = []
    if strategy in ("saits", "brits", "saitsuni"):
        cmd += ["--imputer-seed", str(imputer_seed), "--runs", str(runs)]
        needs.append(imputer_dir(runs, strategy, imputer_seed, dataset) / "result.json")
    if hp_key:
        cmd += ["--hp-key", hp_key]
    if natural_only:
        cmd += ["--natural-only"]
    if hp:
        cmd += ["--hp"] + [f"{k}={v}" for k, v in hp.items()]
    name = f"{stage}/{model}/{config_id}/aug{aug}/h{horizon}{tag}/{dataset}/s{seed}"
    return {"stage": stage, "dir": folder, "cmd": cmd, "needs": needs, "name": name,
            "key": (DATASET_COST[dataset], MODEL_COST[model], seed)}


def jobs(stage=None, runs=None):
    runs = Path(runs) if runs else ROOT / "runs"
    out = []
    # imputers: SAITS (three seeds), temporal-only SAITS and BRITS on the two core networks; all three kinds on London
    for dataset in CORE_DATASETS:
        for kind, seed in [("saits", s) for s in SEEDS] + [("saitsuni", 2021), ("brits", 2021)]:
            out.append(_imputer_job(runs, kind, seed, dataset))
    out += [_imputer_job(runs, kind, 2021, LONDON) for kind in ("saits", "saitsuni", "brits")]

    # tuning: forecaster grid with LOCF inputs and no training-time outages; GRU-D is searched again with outages
    for model in FORECASTERS[:3] + ["GRUD"]:
        strategy = "grud" if model == "GRUD" else CFG["tune_strategy"]
        for hp, tag in grid(CFG["grid"][model]):
            for dataset in CORE_DATASETS:
                out.append(_forecaster_job(runs, "tune", model, dataset, CFG["tune_seed"], strategy=strategy, aug=0,
                                           sampler="cpu", hp=hp, tag=tag, natural_only=True))
    for hp, tag in grid(RETUNE_GRID):
        for dataset in CORE_DATASETS:
            out.append(_forecaster_job(runs, "tune", "GRUD", dataset, CFG["tune_seed"], strategy="grud",
                                       config_id="grud-retuned", aug=1, hp=hp, tag=tag, natural_only=True))

    # BiTGraph learning rate: natural-history validation sMAE on the two core networks, trained with outages
    for hp, tag in grid(BITGRAPH_GRID):
        for dataset in CORE_DATASETS:
            out.append(_forecaster_job(runs, "tune", "BiTGraph", dataset, CFG["tune_seed"], strategy="bitgraph",
                                       aug=1, hp=hp, tag=tag, natural_only=True))

    # core
    combos = [(m, s, a) for m in FORECASTERS[:3] for s in CFG["strategies"] for a in (0, 1)]
    combos += [("GRUD", "grud", a) for a in (0, 1)]
    for (model, strategy, aug), dataset, seed in itertools.product(combos, CORE_DATASETS, SEEDS):
        out.append(_forecaster_job(runs, "core", model, dataset, seed, strategy=strategy, aug=aug, sampler="cpu"))
    for kind, dataset in itertools.product(("persistence", "seasonal"), CORE_DATASETS):
        out.append(_forecaster_job(runs, "core", kind, dataset, 2021, aug=0, sampler="cpu"))

    # controls
    for dataset, seed in itertools.product(CORE_DATASETS, SEEDS):
        for model in FORECASTERS[:3]:
            out.append(_forecaster_job(runs, "controls", model, dataset, seed, strategy="decay"))
        for model in ("iTransformer", "SOFTS"):
            out.append(_forecaster_job(runs, "controls", model, dataset, seed, strategy="indicator"))
        out.append(_forecaster_job(runs, "controls", "PatchTST", dataset, seed, strategy="saitsuni"))
        out.append(_forecaster_job(runs, "controls", "PatchTST", dataset, seed, strategy="brits"))
        out.append(_forecaster_job(runs, "controls", "GRUD", dataset, seed, strategy="grud",
                                   config_id="grud-retuned", hp_key="GRUD-retuned"))
    for dataset, seed, model in itertools.product(CORE_DATASETS, SEEDS[1:], FORECASTERS[:3]):
        out.append(_forecaster_job(runs, "controls", model, dataset, seed, strategy="saits",
                                   config_id="saits-matched", imputer_seed=seed))
    for seed in SEEDS:  # finished before the reduced design was adopted, kept for completeness
        out.append(_forecaster_job(runs, "controls", "PatchTST", "beijing_multisite", seed, strategy="decay", aug=0))
    for seed in SEEDS[:2]:
        out.append(_forecaster_job(runs, "controls", "PatchTST", "beijing_multisite", seed, strategy="saitsuni", aug=0))

    # horizons: the SAITS imputer seed follows the forecaster seed
    for horizon, dataset, seed, model, strategy in itertools.product(
            (12, 48), CORE_DATASETS, SEEDS, ("DLinear", "iTransformer"), ("locf", "saits", "decay")):
        out.append(_forecaster_job(runs, "horizons", model, dataset, seed, strategy=strategy, horizon=horizon,
                                   imputer_seed=seed))

    # london
    for kind in ("persistence", "seasonal"):
        out.append(_forecaster_job(runs, "london", kind, LONDON, 2021, aug=0))
    for seed in SEEDS:
        for model, strategy in itertools.product(FORECASTERS[:3], ("mean", "locf", "linear", "saits", "decay")):
            out.append(_forecaster_job(runs, "london", model, LONDON, seed, strategy=strategy))
        for model, strategy in (("iTransformer", "indicator"), ("SOFTS", "indicator"), ("PatchTST", "brits"),
                                ("PatchTST", "saitsuni"), ("GRUD", "grud")):
            out.append(_forecaster_job(runs, "london", model, LONDON, seed, strategy=strategy))

    # bitgraph & ridge; reference: matched iTransformer / PatchTST pairs for paired comparisons
    for dataset, seed in itertools.product(ALL_DATASETS, SEEDS):
        out.append(_forecaster_job(runs, "bitgraph", "BiTGraph", dataset, seed, strategy="bitgraph"))
        for model in ("PatchTST", "iTransformer"):
            out.append(_forecaster_job(runs, "ridge", model, dataset, seed, strategy="ridge"))
        for strategy in ("locf", "saits"):
            out.append(_forecaster_job(runs, "reference", "iTransformer", dataset, seed, strategy=strategy))
            out.append(_forecaster_job(runs, "reference", "PatchTST", dataset, seed, strategy=strategy))

    if stage:
        wanted = set(stage.split(",")) if isinstance(stage, str) else set(stage)
        out = [j for j in out if j["stage"] in wanted]
    order = {s: i for i, s in enumerate(STAGES)}
    return sorted(out, key=lambda j: (order[j["stage"]],) + j["key"])


def is_done(job):
    result = job["dir"] / "result.json"
    if not result.exists():
        return False
    r = read_json(result)
    return r.get("status") in ("complete", "diverged") and not r.get("smoke", False)


def is_ready(job):
    return all(Path(n).exists() and not read_json(n).get("smoke", False) for n in job["needs"])


def run(stage, workers, runs=None, log_dir=None):
    """Run every unfinished job of ``stage`` with at most ``workers`` concurrent processes. Returns 0 on success."""
    runs = Path(runs) if runs else ROOT / "runs"
    log_dir = Path(log_dir) if log_dir else ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs(stage, runs) if not is_done(j)]
    print(f"{len(pending)} jobs to run with {workers} workers", flush=True)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    running, failed = [], set()
    while pending or running:
        while pending and len(running) < workers:
            pick = next((j for j in pending if is_ready(j)), None)
            if pick is None:
                break
            pending.remove(pick)
            log = open(log_dir / (pick["name"].replace("/", "_") + ".log"), "w")
            proc = subprocess.Popen(pick["cmd"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
            running.append((pick, proc, time.time(), log))
            print(time.strftime("%H:%M:%S"), "start", pick["name"], flush=True)
        time.sleep(5)
        still = []
        for job, proc, started, log in running:
            if proc.poll() is None:
                still.append((job, proc, started, log))
                continue
            log.close()
            ok = proc.returncode == 0 and is_done(job)
            print(time.strftime("%H:%M:%S"), "done" if ok else "FAIL", job["name"],
                  f"{(time.time() - started) / 60:.1f} min", flush=True)
            if not ok:
                failed.add(job["name"])
        running = still
        if not running and pending and not any(is_ready(j) for j in pending):
            print("blocked: unfinished jobs wait for stages that have not run:", len(pending), flush=True)
            break
    print("failed:", sorted(failed) or "none", flush=True)
    return 1 if failed or pending else 0


def select_hyperparameters(runs=None):
    """Write the hyper-parameters with the lowest mean validation sMAE over the core networks.

    A configuration whose best epoch is below 3 on any network is chosen only if no other configuration qualifies.
    Returns the selection and the full report.
    """
    runs = Path(runs) if runs else ROOT / "runs"
    table, report = {}, []
    searches = [(m, "grud" if m == "GRUD" else CFG["tune_strategy"], m, 0, CFG["grid"][m])
                for m in FORECASTERS[:3] + ["GRUD"]]
    searches.append(("GRUD", "grud-retuned", "GRUD-retuned", 1, RETUNE_GRID))
    searches.append(("BiTGraph", "bitgraph", "BiTGraph", 1, BITGRAPH_GRID))
    for model, config_id, key, aug, space in searches:
        best = None
        for hp, tag in grid(space):
            rows = []
            for dataset in CORE_DATASETS:
                f = run_dir(runs, "tune", model, config_id, aug, 24, dataset, CFG["tune_seed"], tag) / "result.json"
                if not f.exists():
                    raise SystemExit(f"tuning incomplete: {f}")
                r = read_json(f)
                rows.append((r["summary"]["val/natural"]["smae"], r["best_epoch"]))
            mean = sum(x for x, _ in rows) / len(rows)
            ok = min(e for _, e in rows) >= 3
            report.append({"search": key, **{f"hp_{k}": v for k, v in hp.items()},
                           **{f"val_smae_{d}": x for d, (x, _) in zip(CORE_DATASETS, rows)},
                           **{f"best_epoch_{d}": e for d, (_, e) in zip(CORE_DATASETS, rows)},
                           "mean_val_smae": mean, "qualifies": ok})
            if best is None or (not ok, mean) < best[0]:
                best = ((not ok, mean), dict(CFG["defaults"][model], **hp))
        table[key] = best[1]
    table["SOFTS"] = dict(table["iTransformer"])  # SOFTS reuses the iTransformer values; not searched separately
    write_json(ROOT / "configs/hyperparameters.json", table)
    return table, report
