"""
Configuration for MDT-Net training and evaluation.

All hyperparameters reported in the manuscript (Section 3.3) are centralised
here so reviewers can verify the configuration without searching the codebase.
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DataConfig:
    data_dir: str = os.path.join(os.path.dirname(__file__), "..", "data")
    acoustic_csv: str = "acoustic_features.csv"
    linguistic_csv: str = "linguistic_features.csv"
    behavioral_csv: str = "behavioral_features.csv"
    assessment_csv: str = "assessment_scores.csv"
    labels_csv: str = "labels.csv"

    # Subject-wise split (Section 3.1)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    # Sequence configuration
    n_timepoints: int = 6        # 6 longitudinal observation points
    n_risk_classes: int = 4      # Typical / Mild / Moderate / Severe


@dataclass
class EncoderConfig:
    # Speech CNN encoder (Table 2)
    speech_in_dim: int = 51
    speech_channels: Tuple[int, ...] = (64, 128, 256, 256)
    speech_kernels: Tuple[int, ...] = (3, 5, 5, 3)
    speech_out_dim: int = 256
    speech_dropout: float = 0.3

    # Text transformer encoder (Table 2)
    text_in_dim: int = 768
    text_n_layers: int = 6
    text_n_heads: int = 8
    text_d_model: int = 256
    text_dropout: float = 0.1

    # Behavior MLP encoder (Table 2)
    behav_in_dim: int = 10
    behav_hidden: Tuple[int, ...] = (128, 256, 256)
    behav_out_dim: int = 256
    behav_dropout: float = 0.2

    d_model: int = 256


@dataclass
class FusionConfig:
    n_heads: int = 8
    dropout: float = 0.1
    gate_init: float = 0.5


@dataclass
class TemporalConfig:
    bilstm_hidden: int = 256
    bilstm_layers: int = 2
    bilstm_dropout: float = 0.2
    multi_scale_kernels: Tuple[int, ...] = (3, 7, 15)


@dataclass
class TrainConfig:
    batch_size: int = 32
    epochs: int = 80
    optimizer: str = "AdamW"
    lr_initial: float = 1e-5
    lr_peak: float = 1e-3
    warmup_steps: int = 1000
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    early_stopping_patience: int = 15

    # Loss weights from Bayesian search (Section 3.3, Table 3)
    lambda_mse: float = 0.55
    lambda_ce: float = 0.30
    lambda_consist: float = 0.15
    consistency_margin: float = 0.05

    # Output
    checkpoint_dir: str = "runs"
    log_every: int = 50


@dataclass
class FullConfig:
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def get_config() -> FullConfig:
    return FullConfig()
