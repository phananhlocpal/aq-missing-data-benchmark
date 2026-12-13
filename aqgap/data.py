"""Hourly multivariate series with the real observation mask kept separate from the values.

Every missing value stays NaN: each strategy fills the 96-hour input window itself, using only that window, so no
information from after the forecast origin is used. Standardization uses the per-channel mean and standard
deviation of the observed training values.
"""

import hashlib

import numpy as np

from . import CONTEXT
from .io import read_json


def content_hash(raw, observed, dates):
    """SHA-256 of the three arrays of ``observations.npz`` (independent of the archive's compression and timestamps)."""
    digest = hashlib.sha256()
    for array in (np.ascontiguousarray(raw, dtype=np.float32), np.ascontiguousarray(observed, dtype=bool),
                  np.ascontiguousarray(dates, dtype=np.int64)):
        digest.update(array.tobytes())
    return digest.hexdigest()


class Series:
    """One network: values, observation mask, standardization, calendar features and forecast origins."""

    def __init__(self, directory, horizon=24):
        self.directory = directory
        self.name = directory.name
        self.horizon = horizon
        meta = read_json(directory / "metadata.json")
        with np.load(directory / "observations.npz") as f:
            raw32, observed, stamps = f["raw"], f["observed"].astype(bool), f["dates"]
        if content_hash(raw32, observed, stamps) != meta["content_sha256"]:
            raise ValueError("observations.npz does not match metadata.json")
        raw = raw32.astype(np.float64)
        dates = stamps.astype("datetime64[ns]")
        if not (np.isnan(raw[~observed]).all() and np.isfinite(raw[observed]).all()):
            raise ValueError("raw/observed disagree")
        self.meta = meta
        self.columns = list(meta["columns"])
        self.targets = list(meta["targets"])
        self.target_ids = np.array([self.columns.index(t) for t in self.targets], dtype=np.int64)
        self.train_end, self.test_start, self.rows = meta["train_end"], meta["test_start"], meta["rows"]
        train = np.where(observed[: self.train_end], raw[: self.train_end], np.nan)
        self.mean = np.nanmean(train, axis=0)
        self.scale = np.nanstd(train, axis=0)
        if not (np.isfinite(self.mean).all() and (self.scale > 0).all()):
            raise ValueError("Channel without observed training variance")
        self.raw = raw
        self.observed = observed
        self.z = ((raw - self.mean) / self.scale).astype(np.float32)  # NaN where missing
        # hours since the last real observation, evaluated at each time step (0 = observed now)
        age = np.empty(observed.shape, dtype=np.int32)
        last = np.full(observed.shape[1], -10**6, dtype=np.int64)
        for t in range(len(age)):
            last = np.where(observed[t], t, last)
            age[t] = np.minimum(t - last, 10**6)
        self.age = age
        hours = dates.astype("datetime64[h]").astype(np.int64)
        days = dates.astype("datetime64[D]")
        hour = hours % 24
        dow = (days.astype(np.int64) + 3) % 7  # 1970-01-01 was a Thursday -> Monday = 0
        month_start = days.astype("datetime64[M]")
        dom = (days - month_start.astype("datetime64[D]")).astype(np.int64)
        doy = (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64)
        self.calendar = np.stack(
            [hour / 23 - 0.5, dow / 6 - 0.5, dom / 30 - 0.5, doy / 365 - 0.5], axis=1
        ).astype(np.float32)

    def origins(self, split):
        """Forecast origins t: inputs are rows [t-96, t), labels rows [t, t+H) inside the split."""
        h = self.horizon
        start, end = {
            "train": (CONTEXT, self.train_end),
            "val": (self.train_end, self.test_start),
            "test": (self.test_start, self.rows),
        }[split]
        return np.arange(start, end - h + 1, dtype=np.int64)

    def window_index(self, origins):
        return origins[:, None] - CONTEXT + np.arange(CONTEXT)[None, :]

    def label_index(self, origins):
        return origins[:, None] + np.arange(self.horizon)[None, :]

    def target_variables(self):
        """Variable name of each target (e.g. 'PM2.5'), independent of station."""
        out = []
        for name in self.targets:
            if "__" in name:
                out.append(name.split("__", 1)[1])
            elif name.startswith("PM_"):
                out.append("PM2.5")
            else:
                out.append(name)
        return out

    def stations(self):
        """channel -> station (None for network-wide channels). Only Beijing has station-prefixed channels."""
        return [c.split("__", 1)[0] if "__" in c else None for c in self.columns]
