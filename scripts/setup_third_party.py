#!/usr/bin/env python3
"""Clone the official forecasting code at the commits used in the study into ``external/``.

Time-Series-Library provides DLinear, PatchTST and iTransformer; SOFTS and BiTGraph have their own repositories.
All are used unchanged apart from one out-of-place rewrite of an in-place division in the first two, see
``aqgap.models.load_tslib``.
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORIES = {
    "TSLib": ("https://github.com/thuml/Time-Series-Library.git", "4e938a1767106324dd753b2a44832bf870a0252e"),
    "SOFTS": ("https://github.com/Secilia-Cxy/SOFTS.git", "f5d35fd7c3e716b6383ce6d3cc42c131e32c3c44"),
    "BiTGraph": ("https://github.com/chenxiaodanhit/BiTGraph.git", "4f1d05bcc20bb3f5084bd1facc995478f84a40ed"),
}


def git(*args, cwd=None):
    subprocess.run(["git", *args], check=True, cwd=cwd)


def main():
    (ROOT / "external").mkdir(exist_ok=True)
    for name, (url, commit) in REPOSITORIES.items():
        path = ROOT / "external" / name
        if not (path / ".git").exists():
            git("clone", "-q", url, str(path))
        git("checkout", "-q", commit, cwd=path)
        print(f"{name} at {commit}")


if __name__ == "__main__":
    main()
