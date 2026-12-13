"""Learned imputers (PyPOTS 2.0, unchanged).

Each imputer is trained once per (kind, seed, dataset) on 96-hour training windows with PyPOTS' own masked-imputation
objective and early-stopped on validation windows in which an extra 20% of the observed values are hidden. At
forecasting time it is frozen and applied to every input window, using only that window.

* ``saits``:    SAITS over all channels (attention across time and across channels).
* ``saitsuni``: the same SAITS architecture applied to one channel at a time (``n_features = 1``, weights shared
                across channels). A temporal-only control that cannot use any other channel or station.
* ``brits``:    BRITS (bidirectional recurrent imputation) over all channels.
"""

import numpy as np
import torch

from . import CONTEXT

KINDS = ("saits", "saitsuni", "brits")


def imputer_dir(runs, kind, seed, dataset):
    return runs / "imputers" / f"{kind}-s{seed}" / dataset


def _wrapper(kind, channels, hp, device):
    from pypots.optim import Adam

    common = dict(batch_size=hp["batch_size"], epochs=hp["epochs"], patience=hp["patience"],
                  optimizer=Adam(lr=hp["learning_rate"]), device=device, saving_path=None,
                  model_saving_strategy=None, verbose=True)
    if kind in ("saits", "saitsuni"):
        from pypots.imputation import SAITS

        return SAITS(n_steps=CONTEXT, n_features=1 if kind == "saitsuni" else channels, n_layers=hp["n_layers"],
                     d_model=hp["d_model"], n_heads=hp["n_heads"], d_k=hp["d_model"] // hp["n_heads"],
                     d_v=hp["d_model"] // hp["n_heads"], d_ffn=hp["d_ffn"], dropout=hp["dropout"],
                     attn_dropout=hp["dropout"], **common)
    if kind == "brits":
        from pypots.imputation import BRITS

        return BRITS(n_steps=CONTEXT, n_features=channels, rnn_hidden_size=hp["rnn_hidden_size"], **common)
    raise ValueError("Unknown imputer " + kind)


def windows(series, split, stride):
    """Standardized input windows [N, 96, C] of a split, NaN where missing."""
    origins = series.origins(split)[::stride]
    return series.z[series.window_index(origins)]


def _per_channel(x):
    """[N, 96, C] -> [N*C, 96, 1]."""
    n, t, c = x.shape
    return np.ascontiguousarray(x.transpose(0, 2, 1).reshape(n * c, t, 1))


def train(series, kind, hp, device, seed):
    rng = np.random.default_rng(seed)
    train_x = windows(series, "train", hp["stride"])
    val_ori = windows(series, "val", hp["stride"])
    val_x = val_ori.copy()
    hide = (rng.random(val_x.shape) < hp["val_hide"]) & ~np.isnan(val_x)
    val_x[hide] = np.nan
    if kind == "saitsuni":
        train_x, val_x, val_ori = _per_channel(train_x), _per_channel(val_x), _per_channel(val_ori)
    model = _wrapper(kind, len(series.columns), hp, device)
    model.fit({"X": train_x}, {"X": val_x, "X_ori": val_ori})
    return model, {"train_windows": int(len(train_x)), "val_windows": int(len(val_x)), "val_hidden": int(hide.sum())}


class FrozenImputer:
    """Callable ``(x0, m) -> window`` with the missing entries filled; ``x0`` is zero where ``m`` is False."""

    def __init__(self, kind, path, channels, hp, device, chunk=2048):
        self.kind, self.chunk = kind, chunk
        core = _wrapper(kind, channels, hp, device).model
        core.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        self.core = core.eval()
        for p in self.core.parameters():
            p.requires_grad_(False)

    def _saits(self, x0, m):
        return self.core({"X": x0, "missing_mask": m})["imputation"]

    def _brits(self, x0, m):
        from pypots.data.utils import _parse_delta_torch

        bx, bm = torch.flip(x0, [1]), torch.flip(m, [1])
        inputs = {"forward": {"X": x0, "missing_mask": m, "deltas": _parse_delta_torch(m)},
                  "backward": {"X": bx, "missing_mask": bm, "deltas": _parse_delta_torch(bm)}}
        return self.core(inputs)["imputation"]

    @torch.no_grad()
    def __call__(self, x0, m):
        mf = m.float()
        if self.kind == "saits":
            out = self._saits(x0, mf)
        elif self.kind == "brits":
            out = self._brits(x0, mf)
        else:
            b, t, c = x0.shape
            flat_x = x0.permute(0, 2, 1).reshape(b * c, t, 1)
            flat_m = mf.permute(0, 2, 1).reshape(b * c, t, 1)
            parts = [self._saits(flat_x[i:i + self.chunk], flat_m[i:i + self.chunk])
                     for i in range(0, b * c, self.chunk)]
            out = torch.cat(parts).reshape(b, c, t).permute(0, 2, 1)
        return torch.where(m, x0, out)
