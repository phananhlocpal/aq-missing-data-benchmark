"""Tables from finished runs. Only the test split is used; validation serves checkpoint and hyper-parameter selection.

Every trained run stores, per scenario and forecast origin, the summed absolute error, the number of scored labels
and related quantities (``eval/test_<scenario>.npz``). All tables here are computed from those files and from the
``result.json`` of each run.

Configuration ids (``config_id``) combine strategy and variant: ``mean``, ``locf``, ``linear``, ``saits``, ``mask``,
``decay``, ``indicator``, ``brits``, ``saitsuni``, ``grud`` (GRU-D), ``grud-retuned`` and ``saits-matched`` (SAITS whose
imputer seed equals the forecaster seed). A run trained with simulated outages has ``aug = 1`` and the label
``<config_id>+aug``. The official BiTGraph network has ``config_id`` ``bitgraph``; the ``reference`` stage (iTransformer
with LOCF and SAITS retrained next to BiTGraph) is kept out of every table except the paired block-length sensitivity
analysis, see ``sensitivity_table``.
"""

import hashlib
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import Series
from .engine import summarize
from .io import read_json

NAIVE = ("persistence", "seasonal")
FC3 = ["DLinear", "PatchTST", "iTransformer"]
KEY = ["horizon", "model", "config_id", "aug", "dataset", "seed"]
AUG_SCENARIOS = ["natural", "random30", "tail6", "tail24", "tail48", "tail96", "mid24", "multi50_g96", "station50_g96"]


def read_npz(path, keys=None):
    with np.load(path) as z:
        return {k: z[k] for k in (keys or z.files)}


def real_subsets(nat, series):
    """Natural histories split by how long the target had really been unobserved at the forecast origin."""
    out = []
    scale = series.scale[series.target_ids]
    for name, lo, hi in (("observed", 0, 1), ("real6-23h", 6, 24), ("real24h+", 24, 10**9)):
        keep = (nat["age0"] >= lo) & (nat["age0"] < hi)
        a = np.where(keep, nat["abs"], 0.0).sum(0)
        n = np.where(keep, nat["count"], 0).sum(0).astype(np.float64)
        use = n > 0
        pm = np.array([v == "PM2.5" for v in series.target_variables()]) & use
        out.append(dict(subset=name, smae=float((a[use] / n[use]).mean()) if use.any() else np.nan,
                        pm25_mae=float((a[pm] / n[pm] * scale[pm]).mean()) if pm.any() else np.nan,
                        labels=int(n.sum()), targets=int(use.sum())))
    return out


def load_runs(runs, data_root):
    """Summaries per run and scenario. The error arrays stay on disk; ``index`` maps a run to its npz path."""
    runs, data_root = Path(runs), Path(data_root)
    series, rows, real_rows, diverged, index = {}, [], [], [], {}
    for f in sorted(runs.glob("*/*/*/s*/result.json")):
        r = read_json(f)
        if r.get("stage") in ("tune", "reference") or r.get("smoke"):
            continue
        base = dict(stage=r["stage"], horizon=int(r["horizon"]), model=r["model"], strategy=r["strategy"],
                    config_id=r["config_id"], aug=int(r["aug"]), dataset=r["dataset"], seed=int(r["seed"]))
        if r["status"] != "complete":
            diverged.append(dict(**base, status=r["status"], diverged_epoch=r.get("diverged_epoch")))
            continue
        d = r["dataset"]
        if d not in series:
            series[d] = Series(data_root / d, 24)
        nat = read_npz(f.parent / "eval" / "test_natural.npz")
        if base["horizon"] == 24:
            for sub in real_subsets(nat, series[d]):
                real_rows.append(dict(**base, **sub))
        for npz in sorted((f.parent / "eval").glob("test_*.npz")):
            scen = npz.stem[5:]
            arr = nat if scen == "natural" else read_npz(npz)
            sel = arr["score"]
            na, nc = np.where(sel, nat["abs"], 0).sum(0), np.where(sel, nat["count"], 0).sum(0).astype(float)
            sa, sc = arr["abs"].sum(0), arr["count"].sum(0).astype(float)
            use = (nc > 0) & (sc > 0)
            degradation = (float((sa[use] / sc[use]).mean() / (na[use] / nc[use]).mean()) if use.any() else np.nan)
            rows.append(dict(**base, config=base["config_id"] + ("+aug" if base["aug"] else ""), scenario=scen,
                             degradation=degradation, training_seconds=float(r.get("training_seconds") or 0.0),
                             parameters=int(r.get("parameters") or 0), **summarize(arr, series[d])))
            index[(base["horizon"], base["model"], base["config_id"], base["aug"], d, base["seed"], scen)] = npz
    # SAITS with the imputer seed equal to the forecaster seed: seed 2021 is the core SAITS run itself
    for (h, m, c, g, d, s, scen), path in list(index.items()):
        if h == 24 and c == "saits" and s == 2021 and m in FC3:
            index[(h, m, "saits-matched", g, d, s, scen)] = path
    return pd.DataFrame(rows), pd.DataFrame(real_rows), pd.DataFrame(diverged), index


def reference_index(runs):
    """Per-origin error files of the ``reference`` stage: (model, config_id, dataset, seed, scenario) -> npz."""
    out = {}
    for f in sorted(Path(runs).glob("reference/*/*/s*/result.json")):
        r = read_json(f)
        if r["status"] != "complete" or r.get("smoke"):
            continue
        for npz in (f.parent / "eval").glob("test_*.npz"):
            out[(r["model"], r["config_id"], r["dataset"], int(r["seed"]), npz.stem[5:])] = npz
    return out


def pooled(index, horizon, model, config_id, aug, dataset, scenario, seeds):
    """Per-origin absolute errors and label counts summed over the seeds: arrays [origins, targets]."""
    a = c = None
    for s in seeds:
        path = index.get((horizon, model, config_id, aug, dataset, s, scenario))
        if path is None:
            continue
        z = read_npz(path, ["abs", "count"])
        a = z["abs"].astype(np.float64) if a is None else a + z["abs"]
        c = z["count"].astype(np.float64) if c is None else c + z["count"]
    return a, c


def block_bootstrap(a_abs, a_cnt, b_abs, b_cnt, block, reps, rng):
    """95% interval of macro-sMAE(A) - macro-sMAE(B) with paired moving blocks over consecutive origins.

    The per-origin sums of every block start are precomputed with prefix sums; a resample is a draw of block starts.
    """
    n, k = a_abs.shape
    block = min(block, n)
    nb = (n + block - 1) // block
    rem = n - (nb - 1) * block
    m = n - block + 1

    def block_sums(arr, length):
        cs = np.zeros((n + 1, k), dtype=np.float64)
        np.cumsum(arr, axis=0, out=cs[1:])
        return cs[length: m + length] - cs[:m]

    aa_full, ac_full = block_sums(a_abs, block), block_sums(a_cnt, block)
    ba_full, bc_full = block_sums(b_abs, block), block_sums(b_cnt, block)
    if rem == block:
        aa_last, ac_last, ba_last, bc_last = aa_full, ac_full, ba_full, bc_full
    else:
        aa_last, ac_last = block_sums(a_abs, rem), block_sums(a_cnt, rem)
        ba_last, bc_last = block_sums(b_abs, rem), block_sums(b_cnt, rem)
    starts = rng.integers(0, m, size=(reps, nb))
    if nb > 1:
        s_main, s_last = starts[:, :-1], starts[:, -1]
        sa_a = aa_full[s_main].sum(axis=1) + aa_last[s_last]
        sa_c = ac_full[s_main].sum(axis=1) + ac_last[s_last]
        sb_a = ba_full[s_main].sum(axis=1) + ba_last[s_last]
        sb_c = bc_full[s_main].sum(axis=1) + bc_last[s_last]
    else:
        s_last = starts[:, 0]
        sa_a, sa_c, sb_a, sb_c = aa_last[s_last], ac_last[s_last], ba_last[s_last], bc_last[s_last]
    use = (sa_c > 0) & (sb_c > 0)
    ok = use.any(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ma = np.where(use, sa_a / sa_c, 0.0).sum(axis=1) / np.maximum(use.sum(axis=1), 1)
        mb = np.where(use, sb_a / sb_c, 0.0).sum(axis=1) / np.maximum(use.sum(axis=1), 1)
    vals = (ma - mb)[ok]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def contrasts(datasets_all, datasets_core):
    """The pre-specified comparisons of H = 24 pipelines.

    Each entry names A and B as (label, config_id, aug), the forecaster of each side, the networks and, when the
    comparison is restricted, the scenarios.
    """
    out = []

    def add(a, b, model_a, model_b, datasets, scenarios=None):
        out.append(dict(a=a[0], b=b[0], model_a=model_a, model_b=model_b, config_a=a[1], config_b=b[1], aug_a=a[2],
                        aug_b=b[2], datasets=datasets, scenarios=scenarios))

    for model in FC3:
        for config in ("saits", "decay", "linear"):
            add((f"{config}+aug", config, 1), ("locf+aug", "locf", 1), model, model, datasets_all)
        add(("decay+aug", "decay", 1), ("saits+aug", "saits", 1), model, model, datasets_all)
        add(("saits-matched+aug", "saits-matched", 1), ("saits+aug", "saits", 1), model, model, datasets_core)
    for config in ("brits", "saitsuni"):
        add((f"{config}+aug", config, 1), ("locf+aug", "locf", 1), "PatchTST", "PatchTST", datasets_all)
        add((f"{config}+aug", config, 1), ("saits+aug", "saits", 1), "PatchTST", "PatchTST", datasets_all)
    for config in ("locf", "saits"):
        add(("indicator+aug", "indicator", 1), (f"{config}+aug", config, 1), "iTransformer", "iTransformer",
            datasets_all)
    add(("grud+aug", "grud", 1), ("locf+aug", "locf", 1), "GRUD", "iTransformer", datasets_all)
    for model in FC3:  # effect of training-time outages
        for config in ("mean", "locf", "linear", "saits", "mask"):
            add((f"{config}+aug", config, 1), (config, config, 0), model, model, datasets_core, AUG_SCENARIOS)
    add(("grud+aug", "grud", 1), ("grud", "grud", 0), "GRUD", "GRUD", datasets_core, AUG_SCENARIOS)
    return out


def bootstrap_table(index, scenarios_by_dataset, bs, reps=None, seeds=(2021, 2022, 2023)):
    """Paired block bootstrap of every contrast. The generator of a contrast depends only on its identity."""
    rows = []
    reps = reps or bs["reps"]
    for c in contrasts(list(scenarios_by_dataset), [d for d in scenarios_by_dataset if d != "kdd2018_london"]):
        for d in c["datasets"]:
            for scen in c["scenarios"] or scenarios_by_dataset[d]:
                A, Ac = pooled(index, 24, c["model_a"], c["config_a"], c["aug_a"], d, scen, seeds)
                B, Bc = pooled(index, 24, c["model_b"], c["config_b"], c["aug_b"], d, scen, seeds)
                if A is None or B is None:
                    continue
                use = (Ac.sum(0) > 0) & (Bc.sum(0) > 0)
                if not use.any():
                    continue
                diff = (A.sum(0)[use] / Ac.sum(0)[use]).mean() - (B.sum(0)[use] / Bc.sum(0)[use]).mean()
                ident = "|".join([str(bs["seed"]), c["a"], c["model_a"], c["b"], c["model_b"], d, scen])
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(ident.encode()).digest()[:8], "big"))
                lo, hi = block_bootstrap(A, Ac, B, Bc, bs["block_hours"], reps, rng)
                rows.append(dict(a=c["a"], b=c["b"], model_a=c["model_a"], model_b=c["model_b"], dataset=d,
                                 scenario=scen, diff=diff, ci_low=lo, ci_high=hi, significant=(lo > 0) or (hi < 0)))
    return pd.DataFrame(rows)


def verdicts(bt):
    """Decision rule: A is better (worse) than B in a scenario only if the 95% interval excludes zero with the same
    sign on every network where the scenario applies, for at least two of the three forecasters (the single
    forecaster when the contrast is defined for one)."""
    if bt.empty:
        return pd.DataFrame(columns=["a", "b", "scenario", "verdict"])

    def rule(x):
        need = 1 if x.model_a.nunique() == 1 else 2
        for sign, label in ((-1, "A better"), (1, "A worse")):
            s = x[x.significant & (x["diff"] * sign > 0)]
            by = s.groupby("dataset").model_a.nunique()
            if len(by) == x.dataset.nunique() and (by >= need).all():
                return label
        return "no consistent difference"

    return (bt.groupby(["a", "b", "scenario"]).apply(rule, include_groups=False).rename("verdict").reset_index())


def scenario_table(runs_long):
    h24 = runs_long[runs_long.horizon == 24]
    return h24.groupby(["dataset", "scenario", "model", "config_id", "aug"]).agg(
        n_seeds=("seed", "nunique"), smae=("smae", "mean"), smae_sd=("smae", "std"), pm25_mae=("pm25_mae", "mean"),
        pm25_rmse=("pm25_rmse", "mean"), degradation=("degradation", "mean"),
        imputation_smae=("imputation_smae", "mean"),
        training_hours=("training_seconds", lambda s: s.mean() / 3600.0)).reset_index()


def rq3_table(runs_long):
    """Spearman correlation between imputation error and forecast error across strategies, per cell."""
    sub = runs_long[(runs_long.horizon == 24) & (runs_long.aug == 1) & runs_long.model.isin(FC3)
                    & runs_long.config_id.isin(["mean", "locf", "linear", "saits", "decay", "mask"])]
    agg = (sub.groupby(["dataset", "model", "scenario", "config_id"])
              .agg(smae=("smae", "mean"), imp=("imputation_smae", "mean")).dropna().reset_index())
    rows = []
    for (d, m, scen), g in agg.groupby(["dataset", "model", "scenario"]):
        if len(g) >= 4:
            rho, p = spearmanr(g["imp"], g["smae"])
            rows.append(dict(dataset=d, model=m, scenario=scen, n=len(g), spearman=rho, p=p,
                             best_imputer=g.loc[g["imp"].idxmin(), "config_id"],
                             best_forecast=g.loc[g["smae"].idxmin(), "config_id"]))
    return pd.DataFrame(rows)


def imputer_seed_table(runs_long):
    """Spread of the SAITS pipeline over imputer seeds (matched to the forecaster seed) versus a fixed imputer."""
    rows = []
    base = runs_long[(runs_long.horizon == 24) & runs_long.model.isin(FC3)]
    matched = pd.concat([base[base.config_id == "saits-matched"],
                         base[(base.config_id == "saits") & (base.seed == 2021)].assign(config_id="saits-matched")])
    for d, m, scen, g in itertools.product(base.dataset.unique(), FC3,
                                           ("natural", "tail96", "multi50_g96", "station50_g96"), (0, 1)):
        for label, frame in (("matched imputer seed", matched), ("fixed imputer seed 2021",
                                                                  base[base.config_id == "saits"])):
            v = frame[(frame.dataset == d) & (frame.model == m) & (frame.aug == g)
                      & (frame.scenario == scen)].sort_values("seed").smae.values
            if len(v) >= 2:
                rows.append(dict(dataset=d, model=m, scenario=scen, aug=g, imputer=label, n=len(v), mean=v.mean(),
                                 sd=v.std(ddof=1)))
    return pd.DataFrame(rows)


def horizon_table(runs_long):
    sub = runs_long[(runs_long.aug == 1) & runs_long.config_id.isin(["locf", "saits", "decay", "indicator",
                                                                      "grud-retuned"])]
    return (sub.groupby(["dataset", "horizon", "scenario", "model", "config_id"])
               .agg(n_seeds=("seed", "nunique"), smae=("smae", "mean")).reset_index())


def latency_table(path):
    data = read_json(path)
    return pd.DataFrame(data["results"])


def comissing_real(data_root, datasets):
    """Mean fraction of the other channels that are missing at real-outage origins (natural histories, test split)."""
    rows = []
    for name in datasets:
        s = Series(Path(data_root) / name, 24)
        origins, tid = s.origins("test"), s.target_ids
        age0 = s.age[origins - 1][:, tid]
        labelled = s.observed[s.label_index(origins)][:, :, tid].any(1)
        strata = {"all": labelled, "observed": (age0 == 0) & labelled,
                  "real6-23h": (age0 >= 6) & (age0 < 24) & labelled, "real24h+": (age0 >= 24) & labelled}
        for window in (24, 96):
            missing = (~s.observed[origins[:, None] - window + np.arange(window)[None, :]]).mean(1)
            for label, mask in strata.items():
                oi, ti = np.nonzero(mask)
                x = missing[oi].copy()
                x[np.arange(len(oi)), tid[ti]] = np.nan
                rows.append(dict(dataset=name, window_hours=window, stratum=label, n_origin_target_pairs=len(oi),
                                 mean_fraction_other_channels_missing=float(np.nanmean(x))))
    return pd.DataFrame(rows)


SENSITIVITY_SCENARIOS = ["natural", "random10", "random30", "mid6", "mid24", "mid48", "tail6", "tail24", "tail48",
                         "tail96", "multi25_g24", "multi25_g96", "multi50_g24", "multi50_g96", "station25_g24",
                         "station25_g96", "station50_g24", "station50_g96"]
REAL_STRATA = (("real6_23", (6, 24)), ("real24h+", (24, 10**9)))


def _pool_side(paths, seeds, stratum=None):
    """Per-origin sums over the seeds from {seed: npz}; ``stratum`` keeps the origins whose real gap age is in it."""
    a = c = None
    for s in seeds:
        if s not in paths:
            return None, None
        z = read_npz(paths[s])
        ab, ct = z["abs"].astype(np.float64), z["count"].astype(np.float64)
        if stratum is not None:
            keep = (z["age0"] >= stratum[0]) & (z["age0"] < stratum[1])
            ab, ct = np.where(keep, ab, 0.0), np.where(keep, ct, 0.0)
        a = ab if a is None else a + ab
        c = ct if c is None else c + ct
    return a, c


def sensitivity_table(index, ref, bs, reps=None, seeds=(2021, 2022, 2023)):
    """Paired block bootstrap of the RTX A4000 comparisons at several block lengths.

    The sides are BiTGraph (``bitgraph`` stage), Multivariate Ridge + PatchTST / iTransformer (``ridge`` stage) and the
    PatchTST / iTransformer LOCF and SAITS runs of the ``reference`` stage, all trained with outage simulation on the
    same GPU. For every block length one generator (seed ``bootstrap.seed``) is
    consumed in the order contrast, network, scenario; the real-outage strata (real gap of 6-23 h and of 24 h or more)
    follow the scenarios of Beijing and London.
    """
    reps = reps or bs["reps"]
    nets = ["beijing_multisite", "shanghai_confirmation", "kdd2018_london"]

    def side(kind, d, scen):
        model, config = kind
        if config in ("bitgraph", "ridge"):  # trained stages
            return {s: index[k] for s in seeds if (k := (24, model, config, 1, d, s, scen)) in index}
        return {s: ref[k] for s in seeds if (k := (model, config, d, s, scen)) in ref}

    bg, it, pt = ("BiTGraph", "bitgraph"), "iTransformer", "PatchTST"
    pairs = [("iT_SAITS - iT_LOCF", (it, "saits"), (it, "locf")), ("BiTGraph - iT_LOCF", bg, (it, "locf")),
             ("BiTGraph - iT_SAITS", bg, (it, "saits")),
             ("PT_Ridge - PT_LOCF", (pt, "ridge"), (pt, "locf")), ("PT_Ridge - PT_SAITS", (pt, "ridge"), (pt, "saits")),
             ("iT_Ridge - iT_LOCF", (it, "ridge"), (it, "locf")), ("iT_Ridge - iT_SAITS", (it, "ridge"), (it, "saits")),
             ("iT_Ridge - BiTGraph", (it, "ridge"), bg)]
    rows = []
    for block in bs["sensitivity_blocks"]:
        rng = np.random.default_rng(bs["seed"])
        for name, ka, kb in pairs:
            for d in nets:
                cells = [(scen, None) for scen in SENSITIVITY_SCENARIOS]
                cells_real = [(st, rg) for st, rg in REAL_STRATA] if d != "shanghai_confirmation" else []

                def one(label, scen, stratum):
                    A, Ac = _pool_side(side(ka, d, scen), seeds, stratum)
                    B, Bc = _pool_side(side(kb, d, scen), seeds, stratum)
                    if A is None or B is None:
                        return
                    use = (Ac.sum(0) > 0) & (Bc.sum(0) > 0)
                    if not use.any():
                        return
                    diff = float((A.sum(0)[use] / Ac.sum(0)[use]).mean() - (B.sum(0)[use] / Bc.sum(0)[use]).mean())
                    lo, hi = block_bootstrap(A, Ac, B, Bc, block, reps, rng)
                    rows.append(dict(block_hours=block, contrast=name, dataset=d, scenario=label, diff=diff,
                                     ci_low=lo, ci_high=hi, sig_a_better=hi < 0, sig_b_better=lo > 0,
                                     significant=(hi < 0) or (lo > 0)))

                for scen, _ in cells:
                    one(scen, scen, None)
                for label, rg in cells_real:
                    one(label, "natural", rg)
    return pd.DataFrame(rows)
