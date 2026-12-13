"""BiTGraph (BiaTCGNet; Chen et al., ICLR 2024), the official network under the benchmark protocol.

The network class is the authors' ``models/BiaTCGNet/BiaTCGNet.py`` from ``external/BiTGraph`` (commit pinned in
``scripts/setup_third_party.py``), used unchanged with the architecture settings of the authors' ``main.py``
(``configs/benchmark.json``, key ``bitgraph``). Only the adapter below is ours: it receives the globally standardized
window and the observation mask of the benchmark, zeroes every unobserved cell before the network (so that the
output cannot depend on the value stored there) and returns the H-step forecast of all channels.
"""

import sys
from pathlib import Path

import torch
from torch import nn

from . import CONTEXT


class BiTGraphForecaster(nn.Module):
    def __init__(self, channels, horizon, repo, device, arch):
        super().__init__()
        repo = Path(repo)
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from models.BiaTCGNet.BiaTCGNet import Model as BiaTCGNet

        self.name, self.strategy, self.h, self.c = "BiTGraph", "bitgraph", horizon, channels
        self.net = BiaTCGNet(
            gcn_true=True, buildA_true=True, gcn_depth=arch["gcn_depth"], num_nodes=channels,
            kernel_set=list(arch["kernel_set"]), device=str(device), predefined_A=None, dropout=arch["dropout"],
            subgraph_size=min(arch["subgraph_size"], channels), node_dim=arch["node_dim"], dilation_exponential=1,
            conv_channels=arch["conv_channels"], residual_channels=arch["residual_channels"],
            skip_channels=arch["skip_channels"], end_channels=arch["end_channels"], seq_length=CONTEXT, in_dim=1,
            out_len=horizon, out_dim=1, layers=arch["layers"], propalpha=0.05, tanhalpha=3, layer_norm_affline=True)

    def forward(self, x, m, cal):
        x0 = torch.where(m, x, torch.zeros_like(x))
        out = self.net(x0.unsqueeze(-1), m.to(x0.dtype).unsqueeze(-1), k=0)  # [B, H, C, 1]
        return out.squeeze(-1), None
