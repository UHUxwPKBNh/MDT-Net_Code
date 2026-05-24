"""
Training script for MDT-Net.

Implements the warmup-then-cosine learning-rate schedule, gradient clipping,
and early stopping described in Section 3.3 of the manuscript.
"""

import os
import math
import argparse
import torch
import torch.optim as optim
from tqdm import tqdm

from config import get_config
from data_loader import make_loaders
from model import MDTNet
from losses import MultiTaskLoss


def lr_schedule(step, warmup, total, lr_init, lr_peak):
    """Linear warmup then cosine decay back toward lr_init."""
    if step < warmup:
        return lr_init + (lr_peak - lr_init) * (step / max(1, warmup))
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_init + (lr_peak - lr_init) * cosine


def evaluate_loss(model, loader, loss_fn, device):
    model.eval()
    totals = {"loss": 0.0, "n": 0}
    with torch.no_grad():
        for batch in loader:
            speech = batch["speech"].to(device)
            text   = batch["text"].to(device)
            behav  = batch["behav"].to(device)
            traj_t = batch["traj"].to(device)
            risk_t = batch["risk"].to(device)
            out = model(speech, text, behav)
            loss, _ = loss_fn(out["traj"], traj_t, out["risk_logits"], risk_t)
            totals["loss"] += loss.item() * speech.size(0)
            totals["n"] += speech.size(0)
    return totals["loss"] / max(1, totals["n"])


def main(epochs):
    cfg = get_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, _, _ = make_loaders(cfg)

    model = MDTNet(cfg).to(device)
    loss_fn = MultiTaskLoss(
        cfg.train.lambda_mse,
        cfg.train.lambda_ce,
        cfg.train.lambda_consist,
        cfg.train.consistency_margin,
    )
    optimiser = optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr_initial,
        weight_decay=cfg.train.weight_decay,
    )

    os.makedirs(cfg.train.checkpoint_dir, exist_ok=True)
    total_steps = epochs * len(train_loader)
    best_val = float("inf")
    epochs_without_improvement = 0
    step = 0

    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch in pbar:
            speech = batch["speech"].to(device)
            text   = batch["text"].to(device)
            behav  = batch["behav"].to(device)
            traj_t = batch["traj"].to(device)
            risk_t = batch["risk"].to(device)

            lr = lr_schedule(step, cfg.train.warmup_steps, total_steps,
                             cfg.train.lr_initial, cfg.train.lr_peak)
            for g in optimiser.param_groups:
                g["lr"] = lr

            out = model(speech, text, behav)
            loss, components = loss_fn(out["traj"], traj_t,
                                       out["risk_logits"], risk_t)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           cfg.train.grad_clip)
            optimiser.step()
            step += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

        val_loss = evaluate_loss(model, val_loader, loss_fn, device)
        print(f"  Validation loss: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            epochs_without_improvement = 0
            torch.save(
                {"model": model.state_dict(), "config": cfg, "epoch": epoch},
                os.path.join(cfg.train.checkpoint_dir, "best_model.pt"),
            )
            print("  -> saved new best checkpoint")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.train.early_stopping_patience:
                print("Early stopping triggered.")
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--config", type=str, default=None,
                        help="Reserved for future use; defaults to config.py")
    args = parser.parse_args()
    main(args.epochs)
