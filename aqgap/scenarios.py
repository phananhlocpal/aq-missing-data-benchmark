"""Evaluation outage scenarios. Each returns, for a batch of origins, which input entries are removed on top of the
real missingness ([B, 96, C] bool) and which targets are scored ([B, n_targets] bool).

  natural                 no removal; every target scored
  random{10,30}           every input entry removed independently with probability 0.10 / 0.30 (nested: the 10 %
                          set is a subset of the 30 % set); every target scored
  tail{6,24,48,96}        one target per origin loses its last g hours (gap ends at the origin)
  mid{6,24,48}            the same target loses g hours ending 24 h before the origin (24 h observed after the gap)
  multi{25,50}_g{24,96}   25 / 50 % of the targets lose their last g hours
  station{25,50}_g{24,96} every channel (pollutants and weather) of 25 / 50 % of the stations loses its last g hours
                          (only datasets with station-prefixed channels, i.e. Beijing)
Selections are drawn from a SHA-256 seeded generator per (dataset, origin, family), so every model and strategy sees
exactly the same removed entries, and tail/mid scenarios of different lengths share the selected target.
Scored labels: observed future values of the scored targets only.
"""

import hashlib

import numpy as np

from . import CONTEXT

SALT = "aqgap-bench-v1"  # part of the random-draw definition: changing it changes every removed entry
TAIL = (6, 24, 48, 96)
MID = (6, 24, 48)
MID_OFFSET = 24


def names(dataset_has_stations):
    out = ["natural", "random10", "random30"]
    out += [f"tail{g}" for g in TAIL] + [f"mid{g}" for g in MID]
    out += [f"multi{p}_g{g}" for p in (25, 50) for g in (24, 96)]
    if dataset_has_stations:
        out += [f"station{p}_g{g}" for p in (25, 50) for g in (24, 96)]
    return out


def _rng(dataset, origin, family):
    seed = hashlib.sha256(f"{SALT}|{dataset}|{int(origin)}|{family}".encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(seed, "big"))


def _parse(name):
    if name.startswith("random"):
        return "random", int(name[6:]), None
    if name.startswith("tail"):
        return "tail", None, int(name[4:])
    if name.startswith("mid"):
        return "mid", None, int(name[3:])
    if name.startswith(("multi", "station")):
        kind = "multi" if name.startswith("multi") else "station"
        pct, gap = name[len(kind):].split("_g")
        return kind, int(pct), int(gap)
    if name == "natural":
        return "natural", None, None
    raise ValueError("Unknown scenario " + name)


def removal(series, name, origins):
    c, nt = len(series.columns), len(series.targets)
    b = len(origins)
    rem = np.zeros((b, CONTEXT, c), dtype=bool)
    score = np.zeros((b, nt), dtype=bool)
    kind, pct, gap = _parse(name)
    if kind == "natural":
        score[:] = True
        return rem, score
    if kind == "random":
        for i, t in enumerate(origins):
            rem[i] = _rng(series.name, t, "random").random((CONTEXT, c)) < pct / 100
        score[:] = True
        return rem, score
    if kind in ("tail", "mid"):
        if kind == "tail":
            lo, hi = CONTEXT - gap, CONTEXT
        else:
            lo, hi = CONTEXT - MID_OFFSET - gap, CONTEXT - MID_OFFSET
            if lo < 0:
                raise ValueError("mid gap does not fit in the window")
        for i, t in enumerate(origins):
            j = int(_rng(series.name, t, "single").integers(nt))
            rem[i, lo:hi, series.target_ids[j]] = True
            score[i, j] = True
        return rem, score
    if kind == "multi":
        k = max(1, int(round(nt * pct / 100)))
        for i, t in enumerate(origins):
            chosen = _rng(series.name, t, f"multi{pct}").permutation(nt)[:k]
            rem[i, CONTEXT - gap:, series.target_ids[chosen]] = True
            score[i, chosen] = True
        return rem, score
    stations = series.stations()
    unique = sorted({s for s in stations if s is not None})
    if not unique:
        raise ValueError("station scenarios need station-prefixed channels")
    k = max(1, int(round(len(unique) * pct / 100)))
    chan_station = np.array([unique.index(s) if s is not None else -1 for s in stations])
    targ_station = chan_station[series.target_ids]
    for i, t in enumerate(origins):
        chosen = _rng(series.name, t, f"station{pct}").permutation(len(unique))[:k]
        rem[i, CONTEXT - gap:, np.isin(chan_station, chosen)] = True
        score[i] = np.isin(targ_station, chosen)
    return rem, score
