"""
Modality-specific encoders for MDT-Net (Section 3.2, Table 2).

Each encoder maps its modality input to a shared d_model embedding so that
the cross-modal fusion module can operate on a common representation space.
"""

import torch
import torch.nn as nn


class SpeechCNNEncoder(nn.Module):
    """4-layer 1D CNN with residual connections and batch norm."""

    def __init__(self, in_dim, channels, kernels, out_dim, dropout):
        super().__init__()
        layers = []
        prev = in_dim
        for c, k in zip(channels, kernels):
            layers += [
                nn.Conv1d(prev, c, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(c),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            prev = c
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(prev, out_dim)

    def forward(self, x):
        # x: (B, T, F) -> permute for Conv1d
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.proj(h)


class TextTransformerEncoder(nn.Module):
    """Light transformer encoder for linguistic features."""

    def __init__(self, in_dim, n_layers, n_heads, d_model, dropout):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        h = self.input_proj(x)
        h = self.transformer(h)
        return self.out_norm(h)


class BehaviorMLPEncoder(nn.Module):
    """Per-timepoint MLP for behavioural feature vectors."""

    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Dropout(dropout),
            ]
            prev = h
        self.mlp = nn.Sequential(*layers)
        self.proj = nn.Linear(prev, out_dim)

    def forward(self, x):
        # x: (B, T, F). BatchNorm1d expects (B, F) so we fold T into batch.
        B, T, F = x.shape
        h = self.mlp(x.reshape(B * T, F))
        h = self.proj(h).reshape(B, T, -1)
        return h
