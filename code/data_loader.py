"""
Data loading and preprocessing for the simulated MDT-Net dataset.

Implements the subject-wise split, z-score normalisation, and stratified
class balancing described in Section 3.1 of the manuscript.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


class MDTDataset(Dataset):
    """Per-child longitudinal multimodal dataset.

    Each sample is a dict with keys:
        speech    -> (T, F_a)      acoustic features over T timepoints
        text      -> (T, F_t)      linguistic features
        behav     -> (T, F_b)      behavioural features
        assess    -> (T, F_s)      standardised assessment scores
        traj      -> (T,)          continuous developmental index
        risk      -> int in {0..3} risk category at the final timepoint
    """

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "speech": torch.from_numpy(s["speech"]).float(),
            "text":   torch.from_numpy(s["text"]).float(),
            "behav":  torch.from_numpy(s["behav"]).float(),
            "assess": torch.from_numpy(s["assess"]).float(),
            "traj":   torch.from_numpy(s["traj"]).float(),
            "risk":   torch.tensor(s["risk"], dtype=torch.long),
        }


def _zscore(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (arr - mean) / (std + 1e-8)


def load_split(cfg):
    """Load CSVs, split subject-wise (70/15/15), z-score using train stats."""
    data_dir = cfg.data.data_dir
    acoustic = pd.read_csv(os.path.join(data_dir, cfg.data.acoustic_csv))
    linguistic = pd.read_csv(os.path.join(data_dir, cfg.data.linguistic_csv))
    behavioral = pd.read_csv(os.path.join(data_dir, cfg.data.behavioral_csv))
    assessment = pd.read_csv(os.path.join(data_dir, cfg.data.assessment_csv))
    labels = pd.read_csv(os.path.join(data_dir, cfg.data.labels_csv))

    subjects = sorted(labels["child_id"].unique().tolist())
    train_ids, temp_ids = train_test_split(
        subjects,
        test_size=(1 - cfg.data.train_ratio),
        random_state=cfg.data.random_seed,
        stratify=[
            labels[labels.child_id == s]["risk_category"].iloc[-1]
            for s in subjects
        ],
    )
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=cfg.data.test_ratio / (cfg.data.val_ratio + cfg.data.test_ratio),
        random_state=cfg.data.random_seed,
    )

    def _build_samples(ids, mean=None, std=None):
        samples = []
        for cid in ids:
            sp = acoustic[acoustic.child_id == cid].drop(columns="child_id").values
            tx = linguistic[linguistic.child_id == cid].drop(columns="child_id").values
            bh = behavioral[behavioral.child_id == cid].drop(columns="child_id").values
            asx = assessment[assessment.child_id == cid].drop(columns="child_id").values
            lab = labels[labels.child_id == cid]
            samples.append({
                "speech": sp,
                "text":   tx,
                "behav":  bh,
                "assess": asx,
                "traj":   lab["trajectory_index"].values,
                "risk":   int(lab["risk_category"].iloc[-1]),
            })
        return samples

    train_samples = _build_samples(train_ids)

    # Compute z-score statistics from training set only
    stats = {}
    for key in ["speech", "text", "behav", "assess"]:
        stack = np.concatenate([s[key] for s in train_samples], axis=0)
        stats[key] = (stack.mean(0, keepdims=True), stack.std(0, keepdims=True))

    def _normalise(samples):
        for s in samples:
            for key in ["speech", "text", "behav", "assess"]:
                s[key] = _zscore(s[key], *stats[key])
        return samples

    train_samples = _normalise(train_samples)
    val_samples   = _normalise(_build_samples(val_ids))
    test_samples  = _normalise(_build_samples(test_ids))

    return (
        MDTDataset(train_samples),
        MDTDataset(val_samples),
        MDTDataset(test_samples),
        stats,
    )


def make_loaders(cfg):
    train_ds, val_ds, test_ds, stats = load_split(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.train.batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.train.batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, stats
