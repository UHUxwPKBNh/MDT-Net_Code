"""
Full MDT-Net model assembly.

Combines modality-specific encoders, cross-modal fusion, spatiotemporal
attention, the temporal backbone, and a multi-task prediction head.
"""

import torch
import torch.nn as nn

from encoders import SpeechCNNEncoder, TextTransformerEncoder, BehaviorMLPEncoder
from fusion import MultimodalFusion
from attention import SpatiotemporalAttention
from temporal_module import TemporalBackbone


class MDTNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ec = cfg.encoder
        fc = cfg.fusion
        tc = cfg.temporal

        self.speech_enc = SpeechCNNEncoder(
            in_dim=ec.speech_in_dim,
            channels=ec.speech_channels,
            kernels=ec.speech_kernels,
            out_dim=ec.speech_out_dim,
            dropout=ec.speech_dropout,
        )
        self.text_enc = TextTransformerEncoder(
            in_dim=ec.text_in_dim,
            n_layers=ec.text_n_layers,
            n_heads=ec.text_n_heads,
            d_model=ec.text_d_model,
            dropout=ec.text_dropout,
        )
        self.behav_enc = BehaviorMLPEncoder(
            in_dim=ec.behav_in_dim,
            hidden=ec.behav_hidden,
            out_dim=ec.behav_out_dim,
            dropout=ec.behav_dropout,
        )

        # Linguistic features in our simulated dataset are 33-dim,
        # so adapt the text encoder input projection accordingly.
        self.text_input_adapter = nn.Linear(33, ec.text_in_dim)

        self.fusion = MultimodalFusion(
            d_model=ec.d_model,
            n_heads=fc.n_heads,
            dropout=fc.dropout,
            gate_init=fc.gate_init,
        )

        self.spatiotemporal_attn = SpatiotemporalAttention(ec.d_model)

        self.temporal = TemporalBackbone(
            d_model=ec.d_model,
            hidden=tc.bilstm_hidden,
            n_layers=tc.bilstm_layers,
            dropout=tc.bilstm_dropout,
            ms_kernels=tc.multi_scale_kernels,
        )

        # Multi-task heads
        self.traj_head = nn.Sequential(
            nn.Linear(ec.d_model, ec.d_model // 2),
            nn.ReLU(inplace=True),
            nn.Linear(ec.d_model // 2, 1),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(ec.d_model, ec.d_model // 2),
            nn.ReLU(inplace=True),
            nn.Linear(ec.d_model // 2, cfg.data.n_risk_classes),
        )

    def forward(self, speech, text, behav):
        hs = self.speech_enc(speech)
        ht = self.text_enc(self.text_input_adapter(text))
        hb = self.behav_enc(behav)

        h_fused = self.fusion(hs, ht, hb)             # (B, T, D)
        h_attended = self.spatiotemporal_attn(h_fused)
        h_temp = self.temporal(h_attended)            # (B, T, D)

        # Trajectory prediction at every timepoint
        traj = self.traj_head(h_temp).squeeze(-1)     # (B, T)

        # Risk classification from the final timepoint representation
        risk_logits = self.risk_head(h_temp[:, -1, :])  # (B, n_risk_classes)

        return {"traj": traj, "risk_logits": risk_logits, "hidden": h_temp}
