"""
Evaluation script: computes R^2, RMSE, F1, accuracy, and per-class AUC.
"""

import argparse
import numpy as np
import torch
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    f1_score, accuracy_score, roc_auc_score, confusion_matrix,
)

from config import get_config
from data_loader import make_loaders
from model import MDTNet


def main(checkpoint):
    cfg = get_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader, _ = make_loaders(cfg)
    model = MDTNet(cfg).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    traj_preds, traj_targets = [], []
    risk_preds, risk_probs, risk_targets = [], [], []

    with torch.no_grad():
        for batch in test_loader:
            speech = batch["speech"].to(device)
            text   = batch["text"].to(device)
            behav  = batch["behav"].to(device)
            traj_t = batch["traj"].cpu().numpy()
            risk_t = batch["risk"].cpu().numpy()

            out = model(speech, text, behav)
            traj_pred = out["traj"].cpu().numpy()
            risk_logits = out["risk_logits"]
            probs = torch.softmax(risk_logits, dim=-1).cpu().numpy()
            preds = probs.argmax(axis=-1)

            traj_preds.append(traj_pred)
            traj_targets.append(traj_t)
            risk_preds.append(preds)
            risk_probs.append(probs)
            risk_targets.append(risk_t)

    traj_preds = np.concatenate(traj_preds, axis=0).reshape(-1)
    traj_targets = np.concatenate(traj_targets, axis=0).reshape(-1)
    risk_preds = np.concatenate(risk_preds, axis=0)
    risk_probs = np.concatenate(risk_probs, axis=0)
    risk_targets = np.concatenate(risk_targets, axis=0)

    print("Trajectory regression metrics")
    print(f"  R^2:  {r2_score(traj_targets, traj_preds):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(traj_targets, traj_preds)):.4f}")
    print(f"  MAE:  {mean_absolute_error(traj_targets, traj_preds):.4f}")

    print("Risk classification metrics")
    print(f"  Accuracy: {accuracy_score(risk_targets, risk_preds):.4f}")
    print(f"  F1 (macro): {f1_score(risk_targets, risk_preds, average='macro'):.4f}")
    try:
        auc_per_class = roc_auc_score(
            risk_targets, risk_probs, multi_class="ovr", average=None
        )
        for i, a in enumerate(auc_per_class):
            print(f"  AUC class {i}: {a:.4f}")
    except ValueError as exc:
        print(f"  AUC could not be computed: {exc}")

    print("Confusion matrix:")
    print(confusion_matrix(risk_targets, risk_preds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    main(args.checkpoint)
