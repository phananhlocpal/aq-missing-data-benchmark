import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqgap import analysis, experiments
from aqgap.augment import sample_removal
from aqgap.data import Series, content_hash
from aqgap.fill import age, fill
from aqgap.scenarios import names, removal

NaN = float("nan")
DATA = ROOT / "data/processed"


def _one(values):
    x = torch.tensor(values, dtype=torch.float32).view(1, -1, 1)
    return x, ~torch.isnan(x)


def needs_data(name):
    if not (DATA / name / "metadata.json").exists():
        pytest.skip("run scripts/prepare_data.py first")
    return Series(DATA / name, 24)


def test_fill_methods():
    x, m = _one([NaN, 1.0, NaN, NaN, 4.0, NaN])
    assert fill(x, m, "mean").view(-1).tolist() == [0, 1, 0, 0, 4, 0]
    assert fill(x, m, "locf").view(-1).tolist() == [0, 1, 1, 1, 4, 4]
    assert fill(x, m, "linear").view(-1).tolist() == pytest.approx([1, 1, 2, 3, 4, 4])
    assert age(m).view(-1).tolist() == [1, 0, 1, 2, 0, 1]
    x, m = _one([NaN, NaN])
    for k in ("mean", "locf", "linear"):
        assert fill(x, m, k).abs().sum() == 0


def test_fill_uses_only_the_window():
    x, m = _one([1.0, NaN, NaN])
    assert fill(x, m, "linear").view(-1).tolist() == [1, 1, 1]  # no right end point: carried forward


def test_series_standardization_and_origins():
    s = needs_data("shanghai_confirmation")
    assert np.isnan(s.z[~s.observed]).all()
    assert abs(float(np.nanmean(s.z[: s.train_end], axis=0).mean())) < 1e-4
    o = s.origins("test")
    assert o[0] == s.test_start and o[-1] + 24 == s.rows
    assert s.target_variables() == ["PM2.5"] * 3


def test_scenarios_are_deterministic_and_nested():
    s = needs_data("beijing_multisite")
    o = s.origins("test")[:50]
    for n in names(True):
        rem, score = removal(s, n, o)
        rem2, score2 = removal(s, n, o)
        assert (rem == rem2).all() and (score == score2).all()
        assert rem.shape == (50, 96, len(s.columns)) and score.shape == (50, len(s.targets))
        assert score.any(1).all()
    r10, _ = removal(s, "random10", o)
    r30, _ = removal(s, "random30", o)
    assert (r10 <= r30).all() and 0.08 < r10.mean() < 0.12
    t24, sc24 = removal(s, "tail24", o)
    m24, scm = removal(s, "mid24", o)
    assert (sc24 == scm).all() and t24[:, 72:].any() and not t24[:, :72].any()
    assert m24[:, 48:72].any() and not m24[:, 72:].any() and not m24[:, :48].any()
    _, station = removal(s, "station25_g24", o)
    assert station.sum(1).min() == 18  # 3 of 12 stations x 6 pollutants


def test_training_outages():
    g = torch.Generator().manual_seed(0)
    cfg = {"p_none": 0.25, "p_points": 0.25, "p_block": 0.5, "p_low": 0.1, "p_high": 0.3,
           "channel_fraction": 0.25, "tail_probability": 0.5}
    rem = sample_removal(512, 20, cfg, g, "cpu")
    assert rem.shape == (512, 96, 20) and rem.dtype == torch.bool
    assert 0.15 < (~rem.view(512, -1).any(1)).float().mean() < 0.40


def test_content_hash_ignores_storage_details():
    raw, mask, dates = np.arange(6, dtype=np.float32).reshape(3, 2), np.ones((3, 2), bool), np.arange(3)
    assert content_hash(raw, mask, dates) == content_hash(raw.astype(np.float64), mask, dates.astype(np.int32))
    assert content_hash(raw + 1, mask, dates) != content_hash(raw, mask, dates)


def test_experiment_grid_matches_the_study():
    jobs = experiments.jobs()
    trained = [j for j in jobs if j["stage"] not in ("imputers", "tune") and "persistence" not in j["name"]
               and "seasonal" not in j["name"]]
    counts = {s: sum(j["stage"] == s for j in trained) for s in ("core", "controls", "horizons", "london")}
    assert counts == {"core": 192, "controls": 65, "horizons": 72, "london": 60}
    assert sum(j["stage"] == "bitgraph" for j in trained) == 9
    assert sum(j["stage"] == "ridge" for j in trained) == 18
    assert sum(j["stage"] == "reference" for j in trained) == 36
    assert sum(j["stage"] not in ("reference", "imputers", "tune") for j in trained) == 416
    assert sum(j["stage"] == "tune" and "BiTGraph" in j["name"] for j in jobs) == 4
    assert sum(j["stage"] == "imputers" for j in jobs) == 13
    assert len({str(j["dir"]) for j in jobs}) == len(jobs)


def test_ridge_imputer_is_strictly_invariant_to_unobserved_values():
    from types import SimpleNamespace
    from aqgap.ridge import RidgeImputer, fit_training_covariance

    rng = np.random.default_rng(12)
    z = rng.normal(size=(120, 4)).astype(np.float32)
    z[:, 1] = 0.8 * z[:, 0] + 0.1 * rng.normal(size=120).astype(np.float32)
    obs = rng.random((120, 4)) > 0.15
    z[~obs] = np.nan
    s = SimpleNamespace(z=z, observed=obs, train_end=80)
    cov = fit_training_covariance(s)
    imp = RidgeImputer(cov, 0.05, torch.device("cpu"))
    x = torch.randn(2, 16, 4)
    m = torch.ones(2, 16, 4, dtype=torch.bool)
    m[:, :, 1] = False
    m[:, -6:, 0] = False
    xa, xb = x.clone(), x.clone()
    xa[~m], xb[~m] = float("nan"), 1e6
    ya, yb = imp(xa, m), imp(xb, m)
    assert torch.isfinite(ya).all()
    assert float((ya - yb).abs().max()) == 0.0


def test_block_bootstrap_detects_a_shift():
    rng = np.random.default_rng(0)
    n = 2000
    a_abs, b_abs = rng.random((n, 3)) * 0.5, rng.random((n, 3)) * 0.5 + 0.2
    count = np.ones((n, 3))
    lo, hi = analysis.block_bootstrap(a_abs, count, b_abs, count, 168, 500, np.random.default_rng(1))
    assert hi < 0  # A is better than B
    lo, hi = analysis.block_bootstrap(a_abs, count, a_abs, count, 168, 500, np.random.default_rng(1))
    assert lo == hi == 0


def test_decision_rule_requires_every_network_and_two_forecasters():
    def row(dataset, model, diff, sig=True):
        return dict(a="saits+aug", b="locf+aug", model_a=model, model_b=model, dataset=dataset, scenario="tail96",
                    diff=diff, ci_low=diff - 0.01, ci_high=diff + 0.01, significant=sig)

    both = [row(d, m, -0.1) for d in ("x", "y") for m in ("DLinear", "PatchTST", "iTransformer")]
    assert analysis.verdicts(pd.DataFrame(both)).verdict.iloc[0] == "A better"
    one_network_short = [r for r in both if not (r["dataset"] == "y" and r["model_a"] != "DLinear")]
    assert analysis.verdicts(pd.DataFrame(one_network_short)).verdict.iloc[0] == "no consistent difference"


def test_sensitivity_table_orders_and_signs(tmp_path):
    rng = np.random.default_rng(3)
    n, k = 600, 4
    cfg = {"seed": 7, "reps": 100, "block_hours": 168, "sensitivity_blocks": [72, 168]}
    index, ref = {}, {}
    for seed in (2021, 2022, 2023):
        for kind, level in (("BiTGraph", 0.30), ("saits", 0.20), ("locf", 0.45), ("ridge", 0.21),
                            ("pt_saits", 0.25), ("pt_locf", 0.50)):
            f = tmp_path / f"{kind}_{seed}.npz"
            np.savez(f, abs=(rng.random((n, k)) * 0.1 + level).astype(np.float32),
                     count=np.ones((n, k), np.int16), age0=np.zeros((n, k), np.int32))
            if kind == "BiTGraph":
                index[(24, "BiTGraph", "bitgraph", 1, "beijing_multisite", seed, "tail96")] = f
            elif kind == "ridge":
                for model in ("iTransformer", "PatchTST"):
                    index[(24, model, "ridge", 1, "beijing_multisite", seed, "tail96")] = f
            elif kind.startswith("pt_"):
                ref[("PatchTST", kind[3:], "beijing_multisite", seed, "tail96")] = f
            else:
                ref[("iTransformer", kind, "beijing_multisite", seed, "tail96")] = f
    t = analysis.sensitivity_table(index, ref, cfg)
    assert set(t.block_hours) == {72, 168} and set(t.scenario) == {"tail96"}
    by = t[t.block_hours == 168].set_index("contrast")
    assert len(by) == 8
    assert by.loc["iT_SAITS - iT_LOCF", "sig_a_better"] and by.loc["BiTGraph - iT_LOCF", "sig_a_better"]
    assert by.loc["BiTGraph - iT_SAITS", "sig_b_better"]  # SAITS pair is better than BiTGraph in this toy case
    assert by.loc["PT_Ridge - PT_SAITS", "sig_a_better"] and by.loc["iT_Ridge - BiTGraph", "sig_a_better"]
    # the PatchTST reference runs must not replace the iTransformer ones (same config_id)
    assert by.loc["iT_Ridge - iT_LOCF", "diff"] > by.loc["PT_Ridge - PT_LOCF", "diff"]


def test_bitgraph_ignores_unobserved_values():
    repo = ROOT / "external/BiTGraph"
    if not repo.exists():
        pytest.skip("run scripts/setup_third_party.py first")
    from aqgap.bitgraph import BiTGraphForecaster
    from aqgap.io import read_json

    arch = read_json(ROOT / "configs/benchmark.json")["bitgraph"]["arch"]
    model = BiTGraphForecaster(8, 24, repo, "cpu", arch).eval()
    x = torch.randn(2, 96, 8)
    m = torch.ones(2, 96, 8, dtype=torch.bool)
    m[:, -24:, 0] = False
    x_a, x_b = x.clone(), x.clone()
    x_a[~m], x_b[~m] = float("nan"), 999.0
    with torch.no_grad():
        ya, _ = model(x_a, m, None)
        yb, _ = model(x_b, m, None)
    assert ya.shape == (2, 24, 8) and torch.isfinite(ya).all()
    assert (ya - yb).abs().max() == 0
