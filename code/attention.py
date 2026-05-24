"""
Spatiotemporal attention block (Section 3.3, Eq. 16).

Learns separate spatial (channel) and temporal (timestep) importance weights
and applies them multiplicatively to the input representation.
"""

import torch
import torch.nn as nn


class SpatiotemporalAttention(nn.Module):
    """
    Joint spatial-temporal attention: alpha_{s,t} = sigma(W_s GAP(H_t) + W_t AvgPool(H_s))
    """

    def __init__(self, d_model):
        super().__init__()
        self.spatial = nn.Linear(d_model, d_model)
        self.temporal = nn.Linear(d_model, 1)
        self.activation = nn.Sigmoid()

    def forward(self, h):
        # h: (B, T, D)
        # Spatial pooling: average over time -> per-channel descriptor
        gap_t = h.mean(dim=1, keepdim=True)         # (B, 1, D)
        spatial_w = self.activation(self.spatial(gap_t))  # (B, 1, D)

        # Temporal pooling: average over channels -> per-timestep descriptor
        gap_s = h.mean(dim=-1, keepdim=True)         # (B, T, 1)
        temporal_logit = self.temporal(h)            # (B, T, 1)
        temporal_w = self.activation(gap_s + temporal_logit)  # (B, T, 1)

        return h * spatial_w * temporal_w
