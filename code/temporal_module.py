"""
Temporal modelling backbone (Section 3.2 + 3.3).

Combines a bidirectional LSTM with a multi-scale temporal convolution
(parallel kernels k in {3, 7, 15}) so that short-range and long-range
developmental patterns are captured simultaneously.
"""

import torch
import torch.nn as nn


class MultiScaleTemporalConv(nn.Module):
    """Parallel 1D convolutions with different kernel sizes (Eq. 18)."""

    def __init__(self, d_model, kernels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=k, padding=k // 2)
            for k in kernels
        ])
        self.proj = nn.Linear(d_model * len(kernels), d_model)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: (B, T, D) -> Conv1d expects (B, D, T)
        x_t = x.transpose(1, 2)
        outs = [self.act(branch(x_t)) for branch in self.branches]
        cat = torch.cat(outs, dim=1).transpose(1, 2)   # (B, T, D*len)
        return self.norm(self.proj(cat))


class TemporalBackbone(nn.Module):
    """BiLSTM followed by multi-scale temporal convolution."""

    def __init__(self, d_model, hidden, n_layers, dropout, ms_kernels):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.lstm_proj = nn.Linear(hidden * 2, d_model)
        self.ms_conv = MultiScaleTemporalConv(d_model, ms_kernels)
        self.residual_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        h_lstm, _ = self.bilstm(x)
        h_lstm = self.lstm_proj(h_lstm)
        h_ms = self.ms_conv(h_lstm)
        return self.residual_norm(h_lstm + h_ms)
