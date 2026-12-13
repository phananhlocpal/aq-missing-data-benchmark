#!/usr/bin/env python3
"""Download the three public archives and build ``data/processed/<network>/{observations.npz, metadata.json}``.

    python scripts/prepare_data.py [--networks beijing_multisite shanghai_confirmation kdd2018_london]

Archives are stored in ``data/raw`` and verified against their SHA-256. The Shanghai file is inside a RAR archive,
so ``bsdtar`` (libarchive) or ``unar`` must be installed.

Every missing value stays NaN: ``observations.npz`` holds the raw values and the observation mask, and the benchmark
fills each 96-hour window itself. Channels are kept when at least 20% of their training hours are observed and their
training standard deviation is positive (selection uses the training split only). The first target is moved to the
last column. Splits are chronological: 70% training, 10% validation, 20% test.
"""
import argparse
import io
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqgap.data import content_hash
from aqgap.io import sha256, write_json

POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
SHANGHAI_TARGETS = ["PM_Jingan", "PM_US Post", "PM_Xuhui"]
SHANGHAI_NUMERIC = ["DEWP", "HUMI", "PRES", "TEMP", "Iws", "precipitation", "Iprec"]
SHANGHAI_WIND = ["NE", "NW", "SE", "SW", "cv"]
SOURCES = {
    "beijing_multisite": {
        "archive": "beijing_multisite.zip",
        "url": "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
        "sha256": "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4",
        "doi": "10.24432/C5RK5G", "license": "CC BY 4.0"},
    "shanghai_confirmation": {
        "archive": "five_chinese_cities.zip",
        "url": "https://archive.ics.uci.edu/static/public/394/pm2+5+data+of+five+chinese+cities.zip",
        "sha256": "3d1e830a3950fe8c92bd8d034644f91b6185280fe315ee4bc8814b88ef7c303b",
        "doi": "10.24432/C52K58", "license": "CC BY 4.0"},
    "kdd2018_london": {
        "archive": "kdd2018.zip",
        "url": "https://zenodo.org/records/4656719/files/kdd_cup_2018_dataset_with_missing_values.zip?download=1",
        "sha256": "3d0d2dbec3621b20c7a8ae6e6f00a63bfaebb962dca34d9f60f0ddbbde03e9bd",
        "doi": "10.5281/zenodo.4656719", "license": "see the Zenodo record and the KDD Cup 2018 terms"},
}


def fetch(name, raw_dir):
    src = SOURCES[name]
    path = raw_dir / src["archive"]
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        print("downloading", src["url"], flush=True)
        request = urllib.request.Request(src["url"], headers={"User-Agent": "aqgap-prepare-data/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, open(path, "wb") as handle:
            shutil.copyfileobj(response, handle)
    if sha256(path) != src["sha256"]:
        raise SystemExit(f"{path}: SHA-256 mismatch; delete the file and retry")
    return path


def hourly(frame):
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("duplicate hours")
    return frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq="h"))


def beijing(archive):
    with zipfile.ZipFile(archive) as outer:
        inner = zipfile.ZipFile(io.BytesIO(outer.read("PRSA2017_Data_20130301-20170228.zip")))
    compass = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    angles = {name: i * np.pi / 8 for i, name in enumerate(compass)}
    frames, targets, groups, stations = [], [], {}, []
    for name in sorted(inner.namelist()):
        if not name.endswith(".csv"):
            continue
        raw = pd.read_csv(inner.open(name))
        station = str(raw.station.iloc[0])
        stations.append(station)
        frame = raw[POLLUTANTS + ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]].copy()
        angle = raw.wd.map(angles)
        frame["wind_sin"], frame["wind_cos"] = np.sin(angle), np.cos(angle)
        frame.index = pd.to_datetime(raw[["year", "month", "day", "hour"]])
        frame.columns = [station + "__" + c for c in frame]
        targets += [station + "__" + c for c in POLLUTANTS]
        groups.update({station + "__" + c: c for c in POLLUTANTS})
        frames.append(hourly(frame))
    if len(frames) != 12:
        raise ValueError(f"expected 12 stations, found {len(frames)}")
    return pd.concat(frames, axis=1), targets, {"station_count": 12, "stations": stations}


def shanghai(archive):
    n_rows = 52584
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        rar = next(Path(tmp).glob("*.rar"))
        tool = shutil.which("bsdtar") or shutil.which("tar")
        if shutil.which("unar"):
            subprocess.run(["unar", "-q", "-o", tmp, str(rar)], check=True)
        else:
            subprocess.run([tool, "-xf", str(rar), "-C", tmp], check=True)
        raw = pd.read_csv(next(Path(tmp).rglob("ShanghaiPM20100101_20151231.csv")))
    dates = pd.to_datetime(raw[["year", "month", "day", "hour"]], errors="raise")
    if len(raw) != n_rows or not dates.equals(pd.Series(pd.date_range("2010-01-01", periods=n_rows, freq="h"))):
        raise ValueError("timestamps differ from the fixed hourly grid")
    if set(raw.cbwd.dropna().unique()) - set(SHANGHAI_WIND):
        raise ValueError("unknown wind category")
    frame = raw[SHANGHAI_TARGETS + SHANGHAI_NUMERIC].apply(pd.to_numeric, errors="raise").copy()
    for target in SHANGHAI_TARGETS:
        frame.loc[frame[target] < 0, target] = np.nan
    for category in SHANGHAI_WIND:
        frame["wind_" + category] = np.where(raw.cbwd.notna(), (raw.cbwd == category).astype(float), np.nan)
    frame.index = pd.DatetimeIndex(dates)
    return frame, list(SHANGHAI_TARGETS), {"station_count": 3}


def london(archive):
    """Parse the Monash TSF attributes of the KDD Cup 2018 deposit; London only, all stations and pollutants."""
    attributes, series = [], []
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith(".tsf")]
        if len(names) != 1:
            raise ValueError("expected one TSF file")
        for line in z.read(names[0]).decode("cp1252").splitlines():
            line = line.strip()
            if line.startswith("@attribute"):
                attributes.append(line.split()[1])
            elif line and not line.startswith(("@", "#")):
                fields = line.split(":")
                record = dict(zip(attributes, fields[:-1]))
                if record.get("city", record.get("city_name", "")).lower() not in ("london", "ld"):
                    continue
                values = np.array([float(x) if x != "?" else np.nan for x in fields[-1].split(",")])
                start = pd.to_datetime(record["start_timestamp"], format="%Y-%m-%d %H-%M-%S")
                pollutant = record.get("air_quality_measurement", record.get("air_quality", record.get("measurement")))
                station = record.get("station", record.get("station_name", record.get("series_name")))
                series.append((station + "__" + pollutant,
                               pd.Series(values, index=pd.date_range(start, periods=len(values), freq="h"))))
    frame = hourly(pd.concat([s.rename(n) for n, s in series], axis=1))
    return frame, list(frame.columns), {"station_count": len({n.split("__")[0] for n, _ in series})}


BUILDERS = {"beijing_multisite": beijing, "shanghai_confirmation": shanghai, "kdd2018_london": london}


def build(name, raw_dir, out_root):
    frame, targets, extra = BUILDERS[name](fetch(name, raw_dir))
    n = len(frame)
    train_end, test_start = int(n * 0.7), n - int(n * 0.2)
    observed = frame.notna()
    coverage = observed.iloc[:train_end].mean()
    spread = frame.iloc[:train_end].std()
    keep = list(frame.columns[(coverage >= 0.2) & (spread > 1e-8)])
    dropped = [str(c) for c in frame if c not in keep]
    targets = [c for c in targets if c in keep]
    final_target = targets[0]
    columns = [c for c in keep if c != final_target] + [final_target]
    frame, observed = frame[columns], observed[columns]
    counts = {split: {c: int(observed[c].iloc[a:b].sum()) for c in targets}
              for split, a, b in (("train", 0, train_end), ("val", train_end, test_start), ("test", test_start, n))}
    raw_values = frame.to_numpy(np.float32)
    mask = observed.to_numpy(bool)
    dates = frame.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "observations.npz", raw=raw_values, observed=mask, dates=dates)
    source = {k: v for k, v in SOURCES[name].items() if k != "archive"}
    write_json(out / "metadata.json", {
        "name": name, "rows": n, "channels": len(columns), "columns": columns, "targets": targets,
        "train_end": train_end, "test_start": test_start, "first_hour": str(frame.index[0]),
        "last_hour": str(frame.index[-1]), "missing_fraction": float(1 - mask.mean()),
        "dropped_training_only": dropped, "observed_target_counts": counts,
        "targets_without_observations": {s: [c for c in targets if counts[s][c] == 0] for s in ("val", "test")},
        "source": source, "content_sha256": content_hash(raw_values, mask, dates), **extra})
    print(f"{name}: {n} hours x {len(columns)} channels, {len(targets)} targets, missing {1 - mask.mean():.2%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    p.add_argument("--out", type=Path, default=ROOT / "data/processed")
    a = p.parse_args()
    for name in a.networks:
        build(name, a.raw_dir, a.out)


if __name__ == "__main__":
    main()
