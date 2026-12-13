"""Causal, window-only filling of the 96-hour input (torch, batched, GPU-friendly).

x: [B, T, C] standardized values (anything where m is False is ignored), m: [B, T, C] bool observation mask.
  mean    train mean (0 in standardized units)
  locf    last observation carried forward inside the window; before the first observation: train mean
  linear  linear interpolation between observations inside the window; after the last observation: carried
          forward (the right end point does not exist); before the first: carried backward; no observation: mean
All information comes from the window itself, so nothing after the forecast origin is ever used.
"""

import torch


def _positions(m):
    t = m.shape[1]
    return torch.arange(t, device=m.device).view(1, t, 1).expand_as(m)


def previous_index(m):
    pos = _positions(m)
    return torch.cummax(torch.where(m, pos, torch.full_like(pos, -1)), dim=1).values


def next_index(m):
    t = m.shape[1]
    pos = _positions(m)
    rev = torch.where(m, pos, torch.full_like(pos, t)).flip(1)
    return torch.cummin(rev, dim=1).values.flip(1)


def age(m):
    """Hours since the last observation inside the window (0 if observed; t+1 if none yet)."""
    pos = _positions(m)
    prev = previous_index(m)
    return torch.where(prev >= 0, pos - prev, pos + 1).to(torch.float32)


def fill(x, m, method):
    t = m.shape[1]
    x0 = torch.where(m, x, torch.zeros_like(x))
    if method == "mean":
        return x0
    prev = previous_index(m)
    has_prev = prev >= 0
    v_prev = x0.gather(1, prev.clamp(0, t - 1))
    if method == "locf":
        return torch.where(has_prev, v_prev, torch.zeros_like(x))
    if method == "linear":
        nxt = next_index(m)
        has_next = nxt < t
        v_next = x0.gather(1, nxt.clamp(0, t - 1))
        pos = _positions(m)
        span = (nxt - prev).clamp_min(1).to(x.dtype)
        w = (pos - prev).to(x.dtype) / span
        inner = v_prev + w * (v_next - v_prev)
        out = torch.where(has_prev & has_next, inner, torch.where(has_prev, v_prev, torch.where(has_next, v_next, 0.0 * x0)))
        return torch.where(m, x0, out)
    raise ValueError("Unknown fill " + method)
