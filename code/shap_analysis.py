"""
SHAP-based feature importance analysis (Section 4.2).

Uses the GradientExplainer to attribute predictions to multimodal features.
Outputs a CSV of mean absolute SHAP values per feature category.
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch

from config import get_config
from data_loader import make_loaders
from model import MDTNet


class WrappedModel(torch.nn.Module):
    """Wraps MDT-Net so SHAP sees a single tensor input/output pair."""

    def __init__(self, model, splits):
        super().__init__()
        self.model = model
        self.splits = splits  # tuple of (n_speech, n_text, n_behav)

    def forward(self, x):
        # x: (B, T, F_total). Split back into modality streams.
        n_s, n_t, n_b = self.splits
        speech = x[..., :n_s]
        text = x[..., n_s:n_s + n_t]
        behav = x[..., n_s + n_t:n_s + n_t + n_b]
        out = self.model(speech, text, behav)
        # Use the predicted trajectory at the final timepoint as scalar output
        return out["traj"][:, -1].unsqueeze(-1)


def main(checkpoint):
    try:
        import shap
    except ImportError:
        raise SystemExit("Please `pip install shap` to run this analysis.")

    cfg = get_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, _, test_loader, _ = make_loaders(cfg)
    model = MDTNet(cfg).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    # Build merged tensors so SHAP sees a single input
    def _stack(loader, n_samples):
        speeches, texts, behavs = [], [], []
        for batch in loader:
            speeches.append(batch["speech"])
            texts.append(batch["text"])
            behavs.append(batch["behav"])
            if sum(s.size(0) for s in speeches) >= n_samples:
                break
        sp = torch.cat(speeches)[:n_samples]
        tx = torch.cat(texts)[:n_samples]
        bh = torch.cat(behavs)[:n_samples]
        return torch.cat([sp, tx, bh], dim=-1).to(device)

    background = _stack(train_loader, n_samples=64)
    test_inputs = _stack(test_loader, n_samples=32)

    splits = (cfg.encoder.speech_in_dim, 33, cfg.encoder.behav_in_dim)
    wrapped = WrappedModel(model, splits).to(device)

    explainer = shap.GradientExplainer(wrapped, background)
    shap_values = explainer.shap_values(test_inputs)

    # shap_values: array (B, T, F_total) (or list of one array)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    abs_mean = np.abs(shap_values).mean(axis=(0, 1))

    n_s, n_t, n_b = splits
    rows = []
    for i in range(n_s):
        rows.append({"category": "acoustic", "feature_index": i,
                     "abs_shap_mean": float(abs_mean[i])})
    for j in range(n_t):
        rows.append({"category": "linguistic", "feature_index": j,
                     "abs_shap_mean": float(abs_mean[n_s + j])})
    for k in range(n_b):
        rows.append({"category": "behavioural", "feature_index": k,
                     "abs_shap_mean": float(abs_mean[n_s + n_t + k])})

    df = pd.DataFrame(rows).sort_values("abs_shap_mean", ascending=False)
    out_path = "runs/shap_feature_importance.csv"
    os.makedirs("runs", exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"SHAP feature importance written to {out_path}")
    print(df.head(15).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    main(args.checkpoint)
