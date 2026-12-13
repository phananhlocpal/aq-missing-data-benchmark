"""Training-time outage simulation (the ``aug`` factor).

For every training window one of three cases is drawn with the probabilities in the configuration:

* none:   nothing is removed;
* points: every entry is removed with probability p ~ U(p_low, p_high);
* block:  each channel is selected with probability ``channel_fraction`` and loses one contiguous block of
          L ~ U{1..96} hours, placed at the end of the window with probability ``tail_probability`` and
          uniformly otherwise.

Removal is applied on top of the real missingness. The loss is unchanged (observed labels only).
The distributions are generic and do not copy the evaluation scenarios in :mod:`aqgap.scenarios`.
"""

import torch

from . import CONTEXT


def sample_removal(b, c, cfg, generator, device):
    """Boolean tensor [b, CONTEXT, c], True where an entry is removed.

    Everything is drawn on the generator's own device. A CPU generator and a CUDA generator draw from the same
    distributions but produce different random streams.
    """
    g = generator
    dv = g.device
    kind = torch.multinomial(
        torch.tensor([cfg["p_none"], cfg["p_points"], cfg["p_block"]], device=dv), b, replacement=True, generator=g
    )
    t = torch.arange(CONTEXT, device=dv).view(1, CONTEXT, 1)
    p = cfg["p_low"] + (cfg["p_high"] - cfg["p_low"]) * torch.rand(b, 1, 1, generator=g, device=dv)
    points = torch.rand(b, CONTEXT, c, generator=g, device=dv) < p
    sel = torch.rand(b, 1, c, generator=g, device=dv) < cfg["channel_fraction"]
    length = torch.randint(1, CONTEXT + 1, (b, 1, 1), generator=g, device=dv)
    tail = torch.rand(b, 1, 1, generator=g, device=dv) < cfg["tail_probability"]
    start_free = (torch.rand(b, 1, 1, generator=g, device=dv) * (CONTEXT - length + 1).float()).floor().long()
    start = torch.where(tail, CONTEXT - length, start_free)
    block = sel & (t >= start) & (t < start + length)
    k = kind.view(b, 1, 1)
    rem = torch.where(k == 1, points, torch.where(k == 2, block, torch.zeros_like(points)))
    return rem.to(device)
