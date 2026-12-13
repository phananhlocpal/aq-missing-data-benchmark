"""Zero-leakage, window-only Multivariate Ridge Regression imputer.

Estimates the regularized C x C cross-channel covariance matrix strictly from observed
entries of the training split [0, train_end), projected to positive semidefinite form.
At each hour s inside the lookback window [t-96, t), unobserved entries are reconstructed
by the exact closed-form Ridge regression predictor from the channels observed at hour s:

    x_hat_{s, U} = Sigma_{U, O} (Sigma_{O, O} + lam * I)^{-1} x_{s, O}

When no channel is observed at hour s, returns 0 (training mean). Strictly invariant to
values stored in unobserved cells (max_diff == 0.0) and uses zero future information.
"""
from __future__ import annotations

import numpy as np
import torch


def fit_training_covariance(series) -> np.ndarray:
    """Pairwise observed covariance on the standardized training split, projected to PSD."""
    z = series.z[: series.train_end]
    m = series.observed[: series.train_end]
    z0 = np.where(m, z, 0.0).astype(np.float64)
    mf = m.astype(np.float64)
    counts = mf.T @ mf
    cov = np.where(counts > 0, (z0.T @ z0) / np.maximum(counts, 1.0), 0.0)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    cov_psd = (eigvecs * eigvals) @ eigvecs.T
    cov_psd = 0.5 * (cov_psd + cov_psd.T)
    return cov_psd.astype(np.float32)


class RidgeImputer:
    """Vectorized closed-form Multivariate Ridge imputer callable(x0, m) -> filled."""

    def __init__(self, cov: np.ndarray, lam: float, device, chunk: int = 512):
        self.lam = float(lam)
        self.chunk = int(chunk)
        self.cov = torch.as_tensor(cov, dtype=torch.float32, device=device)
        self.c = int(self.cov.shape[0])
        self._diag_idx = torch.arange(self.c, device=device)

    @property
    def n_stored_entries(self) -> int:
        # Upper triangle of symmetric C x C covariance + 1 scalar lambda
        return self.c * (self.c + 1) // 2 + 1

    @torch.no_grad()
    def __call__(self, x0: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        # Enforce exact unobserved-value invariance even if caller passes unmasked x
        x_clean = torch.where(m, x0, torch.zeros_like(x0))
        b, t, c = x_clean.shape
        x_flat = x_clean.reshape(b * t, c)
        m_flat = m.reshape(b * t, c)
        need = (~m_flat).any(dim=1)
        if not bool(need.any()):
            return x_clean

        out_flat = x_flat.clone()
        need_idx = need.nonzero(as_tuple=False).squeeze(1)
        cov = self.cov
        idx = self._diag_idx
        lam = self.lam
        for i in range(0, need_idx.numel(), self.chunk):
            sel = need_idx[i : i + self.chunk]
            xf = x_flat[sel]
            mf = m_flat[sel].to(xf.dtype)
            # A = D * cov * D + lam * D + (1 - D)
            A = cov.unsqueeze(0) * mf.unsqueeze(2) * mf.unsqueeze(1)
            A[:, idx, idx] += mf * lam + (1.0 - mf)
            sol = torch.linalg.solve(A, xf.unsqueeze(-1)).squeeze(-1)
            pred = sol @ cov.T
            out_flat[sel] = torch.where(m_flat[sel], xf, pred)
        return out_flat.reshape(b, t, c)


def tune_ridge_lambda(series, device, grid=(0.001, 0.01, 0.05, 0.1, 0.5, 1.0), val_hide=0.2, seed=2021):
    """Select Ridge L2 penalty lambda strictly on validation split with 20% random masking."""
    cov = fit_training_covariance(series)
    z_va = series.z[series.train_end : series.test_start]
    m_va = series.observed[series.train_end : series.test_start]
    rng = np.random.default_rng(seed)
    hide = (rng.random(m_va.shape) < val_hide) & m_va
    m_in = m_va & (~hide)
    x_t = torch.tensor(np.where(m_va, z_va, 0.0), dtype=torch.float32, device=device).unsqueeze(0)
    m_t = torch.tensor(m_in, dtype=torch.bool, device=device).unsqueeze(0)
    tgt_idx = np.array([series.columns.index(col) for col in series.targets])
    h_tgt = hide[:, tgt_idx]
    z_tgt = z_va[:, tgt_idx]

    report = {}
    best_lam, best_mae = None, float("inf")
    for lam in grid:
        imp = RidgeImputer(cov, lam, device)
        filled = imp(x_t, m_t)[0].detach().cpu().numpy()
        mae = float(np.abs(filled[:, tgt_idx][h_tgt] - z_tgt[h_tgt]).mean())
        report[str(lam)] = mae
        if mae < best_mae:
            best_mae, best_lam = mae, float(lam)
    return cov, best_lam, best_mae, report
