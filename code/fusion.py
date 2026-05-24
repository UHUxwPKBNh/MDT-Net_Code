"""
Cross-modal attention fusion module (Section 3.2, Eqs. 13-14).

Implements bidirectional cross-attention between every modality pair and
combines self-attended and cross-attended representations through a learned
gate vector.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    """Multi-head attention from query modality `a` to key/value modality `b`."""

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, qa, kb, vb):
        attended, _ = self.attn(qa, kb, vb)
        return self.norm(qa + attended)


class GatedFusion(nn.Module):
    """Gated combination of self- and cross-attended representations."""

    def __init__(self, d_model, gate_init):
        super().__init__()
        # Gate produced from concatenation; sigmoid gives values in (0, 1)
        self.gate = nn.Linear(d_model * 2, d_model)
        nn.init.constant_(self.gate.bias, gate_init)

    def forward(self, h_self, h_cross):
        g = torch.sigmoid(self.gate(torch.cat([h_self, h_cross], dim=-1)))
        return g * h_self + (1.0 - g) * h_cross


class MultimodalFusion(nn.Module):
    """Fuses speech, text, and behaviour streams into a single trajectory."""

    def __init__(self, d_model, n_heads, dropout, gate_init):
        super().__init__()
        # Self-attention per modality
        self.self_speech = CrossModalAttention(d_model, n_heads, dropout)
        self.self_text   = CrossModalAttention(d_model, n_heads, dropout)
        self.self_behav  = CrossModalAttention(d_model, n_heads, dropout)

        # Pairwise cross-attention (each modality queries the others)
        self.s_from_t = CrossModalAttention(d_model, n_heads, dropout)
        self.s_from_b = CrossModalAttention(d_model, n_heads, dropout)
        self.t_from_s = CrossModalAttention(d_model, n_heads, dropout)
        self.t_from_b = CrossModalAttention(d_model, n_heads, dropout)
        self.b_from_s = CrossModalAttention(d_model, n_heads, dropout)
        self.b_from_t = CrossModalAttention(d_model, n_heads, dropout)

        self.gate_speech = GatedFusion(d_model, gate_init)
        self.gate_text   = GatedFusion(d_model, gate_init)
        self.gate_behav  = GatedFusion(d_model, gate_init)

        # Final aggregation across modalities
        self.aggregate = nn.Linear(d_model * 3, d_model)

    def forward(self, hs, ht, hb):
        # Self-attention
        hs_self = self.self_speech(hs, hs, hs)
        ht_self = self.self_text(ht, ht, ht)
        hb_self = self.self_behav(hb, hb, hb)

        # Cross-attention: each modality attends to the average of the others
        hs_cross = 0.5 * (self.s_from_t(hs_self, ht_self, ht_self)
                          + self.s_from_b(hs_self, hb_self, hb_self))
        ht_cross = 0.5 * (self.t_from_s(ht_self, hs_self, hs_self)
                          + self.t_from_b(ht_self, hb_self, hb_self))
        hb_cross = 0.5 * (self.b_from_s(hb_self, hs_self, hs_self)
                          + self.b_from_t(hb_self, ht_self, ht_self))

        # Gated fusion (Eq. 14)
        hs_fused = self.gate_speech(hs_self, hs_cross)
        ht_fused = self.gate_text(ht_self, ht_cross)
        hb_fused = self.gate_behav(hb_self, hb_cross)

        # Concatenate and project
        combined = torch.cat([hs_fused, ht_fused, hb_fused], dim=-1)
        return self.aggregate(combined)
