"""Forecasting pipelines: an input strategy followed by a forecaster.

Every pipeline maps a raw window (NaN allowed) to predictions [B, H, C] in training-standardized units.

Strategies
  impute-then-forecast  mean | locf | linear | ridge | saits | brits | saitsuni: the forecaster sees the filled window.
  mask-aware            mask:      LOCF window plus a per-entry input layer on [value, mask, log age], shared by all
                                   channels and zero-initialized so that it starts as LOCF.
                        decay:     GRU-D style input decay, a missing entry becomes gamma * LOCF + (1 - gamma) * mean.
                        indicator: [LOCF value, observation mask] fed as 2C variates (channel-mixing forecasters only).
                        grud:      GRU-D (PyPOTS backbone) with a linear multi-step head.

Forecasters: DLinear, PatchTST and iTransformer from Time-Series-Library, SOFTS from its official repository
(pinned commits, see ``scripts/setup_third_party.py``). Reference forecasts: persistence and seasonal naive (24 h).
"""

import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from . import CONTEXT
from .fill import age as window_age
from .fill import fill

FORECASTERS = ("DLinear", "PatchTST", "iTransformer", "SOFTS")
CHANNEL_MIXING = ("iTransformer", "SOFTS")  # can read extra mask variates
OFFICIAL_REPOS = {"SOFTS": "SOFTS"}  # model -> folder under external/; all others come from external/TSLib
IMPUTED = ("ridge", "saits", "brits", "saitsuni")
FILLS = ("mean", "locf", "linear") + IMPUTED
STRATEGIES = FILLS + ("mask", "decay", "indicator")
NAIVE = ("persistence", "seasonal")


class DecayInput(nn.Module):
    """GRU-D input decay (Che et al., 2018) as a forecaster-agnostic input layer.

    A missing entry becomes ``gamma * LOCF + (1 - gamma) * mean`` (the training mean is 0 after standardization),
    with ``gamma = exp(-softplus(w_c * age / 96 + b_c))`` and a learned pair (w_c, b_c) per channel. The result lies
    between the mean and LOCF, so it cannot diverge, and it starts close to LOCF.
    """

    def __init__(self, channels):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(channels))
        self.b = nn.Parameter(torch.full((channels,), -4.6))

    def forward(self, x0, locf, m, a):
        gamma = torch.exp(-torch.nn.functional.softplus(self.w * (a / CONTEXT) + self.b))
        return torch.where(m, x0, gamma * locf)


class MaskInput(nn.Module):
    """Two-layer MLP on [value, mask, log age] added to the LOCF value (zero-initialized, shared across channels)."""

    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, m, a):
        feats = torch.stack([x, m.float(), torch.log1p(a) / math.log1p(CONTEXT)], dim=-1)
        return x + self.net(feats).squeeze(-1)


INPLACE = "x_enc /= stdev"
OUTOFPLACE = "x_enc = x_enc / stdev"


def load_tslib(repo, name):
    """Load ``models/<name>.py`` from a pinned checkout of Time-Series-Library or SOFTS.

    The only change to the official source is that the in-place division of the window normalization
    (``x_enc /= stdev``) is executed out of place. The forward pass is numerically identical. The in-place form
    breaks back-propagation into a trainable input layer, because ``torch.var`` saved the tensor that is then
    overwritten. The change is applied to every strategy for uniformity.
    """
    key = f"aqgap_tslib_{name}"
    if key in sys.modules:
        return sys.modules[key]
    path = repo / "models" / f"{name}.py"
    source = path.read_text()
    module = types.ModuleType(key)
    module.__file__ = str(path)
    own_layers = name in OFFICIAL_REPOS  # use the model's own ``layers`` package, not the one of TSLib
    saved = {k: v for k, v in sys.modules.items() if k == "layers" or k.startswith("layers.")} if own_layers else {}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(repo))
    try:
        exec(compile(source.replace(INPLACE, OUTOFPLACE), str(path), "exec"), module.__dict__)
    finally:
        sys.path.pop(0)
        if own_layers:
            for k in [k for k in sys.modules if k == "layers" or k.startswith("layers.")]:
                del sys.modules[k]
            sys.modules.update(saved)
    sys.modules[key] = module
    return module


def tslib_model(name, repo, hp, channels, horizon):
    cfg = SimpleNamespace(
        task_name="long_term_forecast", seq_len=CONTEXT, label_len=48, pred_len=horizon,
        enc_in=channels, dec_in=channels, c_out=channels, d_model=128, n_heads=4, e_layers=2, d_layers=1,
        d_ff=256, dropout=0.2, activation="gelu", factor=1, embed="timeF", freq="h", moving_avg=25, use_norm=1,
        output_attention=False, class_strategy="projection", top_k=5, num_kernels=6,
        d_core=64, patch_len=16, alpha=0.1, top_p=0.5, pos=1, num_class=0,
    )
    for k, v in hp.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    module = load_tslib(Path(repo).parent / OFFICIAL_REPOS[name] if name in OFFICIAL_REPOS else Path(repo), name)
    if name == "SOFTS":
        cfg.d_core = int(hp.get("d_core", cfg.d_model))
    if name == "PatchTST":
        return module.Model(cfg, patch_len=int(hp.get("patch_len", 16)), stride=int(hp.get("stride", 8)))
    if name == "DLinear":
        return module.Model(cfg, individual=bool(hp.get("individual", False)))
    return module.Model(cfg)


class Pipeline(nn.Module):
    """Strategy plus Time-Series-Library forecaster.

    ``imputer`` is a callable ``(x0, m) -> filled`` and is required for the learned-imputer strategies.
    """

    def __init__(self, name, strategy, hp, channels, horizon, repo, imputer=None):
        super().__init__()
        if strategy not in STRATEGIES or name not in FORECASTERS:
            raise ValueError(f"bad pipeline {name}/{strategy}")
        if strategy in IMPUTED and imputer is None:
            raise ValueError(f"{strategy} strategy needs a trained imputer")
        self.name, self.strategy, self.h, self.c = name, strategy, horizon, channels
        # 'indicator' feeds [LOCF value, observation mask] as 2C variates; every other strategy feeds C variates
        self.inner = tslib_model(name, repo, hp, 2 * channels if strategy == "indicator" else channels, horizon)
        self.mask_input = MaskInput() if strategy == "mask" else None
        self.decay_input = DecayInput(channels) if strategy == "decay" else None
        self.imputer = imputer  # not a registered module: never trained, never saved with the forecaster

    def param_groups(self, lr):
        decay = list(self.decay_input.parameters()) if self.decay_input is not None else []
        ids = {id(p) for p in decay}
        groups = [{"params": [p for p in self.parameters() if p.requires_grad and id(p) not in ids], "lr": lr}]
        if decay:  # two scalars per channel: a 100x larger step is needed for them to move within 10 epochs
            groups.append({"params": decay, "lr": 100 * lr})
        return groups

    def shown(self, x, m):
        """The window the forecaster actually receives (also used for the imputation-error analysis)."""
        if self.strategy in IMPUTED:
            with torch.no_grad():
                return self.imputer(torch.where(m, x, torch.zeros_like(x)), m)
        if self.strategy == "mask":
            return self.mask_input(fill(x, m, "locf"), m, window_age(m))
        if self.strategy == "decay":
            return self.decay_input(torch.where(m, x, torch.zeros_like(x)), fill(x, m, "locf"), m, window_age(m))
        if self.strategy == "indicator":
            return fill(x, m, "locf")
        return fill(x, m, self.strategy)

    def forward(self, x, m, cal):
        xin = self.shown(x, m)
        # TSLib models normalize their input in place: pass a copy so that the autograd graph of the mask input
        # layer and the returned window (imputation-error analysis) stay intact
        inp = torch.cat([xin, m.to(xin.dtype)], dim=-1) if self.strategy == "indicator" else xin.clone()
        out = self.inner(inp, cal if self.name in CHANNEL_MIXING else None, None, None)
        return out[:, -self.h:, : self.c], xin


class GRUDForecaster(nn.Module):
    """GRU-D (Che et al., 2018; PyPOTS ``BackboneGRUD``, unchanged) over the window.

    A linear head adds the H-step change to the decayed last value. Inputs: values, mask, deltas (time since the
    previous observation), LOCF values and the empirical mean (0 after standardization).
    """

    def __init__(self, channels, horizon, hidden=64):
        super().__init__()
        from pypots.nn.modules.grud import BackboneGRUD

        self.name, self.strategy, self.h, self.c = "GRUD", "grud", horizon, channels
        self.backbone = BackboneGRUD(CONTEXT, channels, hidden)
        self.head = nn.Linear(hidden, horizon * channels)
        self.register_buffer("empirical_mean", torch.zeros(channels))

    def forward(self, x, m, cal):
        mf = m.float()
        x0 = torch.where(m, x, torch.zeros_like(x))
        locf = fill(x, m, "locf")
        a = window_age(m)
        deltas = torch.cat([torch.zeros_like(a[:, :1]), a[:, :-1] + 1], dim=1)
        _, hidden = self.backbone(x0, mf, deltas, self.empirical_mean, locf)
        gamma = self.backbone.temp_decay_x(deltas[:, -1])
        decayed = gamma * locf[:, -1] + (1 - gamma) * self.empirical_mean
        base = mf[:, -1] * x0[:, -1] + (1 - mf[:, -1]) * decayed
        return base[:, None, :] + self.head(hidden).view(-1, self.h, self.c), None


class Naive(nn.Module):
    """Persistence (last LOCF value) or seasonal naive (the same hour of the previous day)."""

    def __init__(self, kind, horizon):
        super().__init__()
        self.name, self.strategy, self.h = kind, "locf", horizon
        self.index = (
            [CONTEXT - 1] * horizon if kind == "persistence"
            else [CONTEXT - 24 + (k % 24) for k in range(horizon)]
        )

    def forward(self, x, m, cal):
        xin = fill(x, m, "locf")
        return xin[:, self.index, :], xin
