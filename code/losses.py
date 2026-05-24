"""
Loss functions for MDT-Net (Section 3.3, Eqs. 19-20).

Combines trajectory regression (MSE), risk classification (cross-entropy),
and a temporal consistency penalty discouraging implausible reversals in the
predicted developmental trajectory.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConsistencyLoss(nn.Module):
    """Penalises decreasing trajectory predictions beyond a small margin."""

    def __init__(self, margin):
        super().__init__()
        self.margin = margin

    def forward(self, y_hat):
        # y_hat: (B, T)
        diffs = y_hat[:, 1:] - y_hat[:, :-1]
        violation = F.relu(-diffs + self.margin)
        return violation.mean()


class MultiTaskLoss(nn.Module):
    def __init__(self, lambda_mse, lambda_ce, lambda_consist, margin):
        super().__init__()
        self.lambda_mse = lambda_mse
        self.lambda_ce = lambda_ce
        self.lambda_consist = lambda_consist
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()
        self.consist = TemporalConsistencyLoss(margin)

    def forward(self, traj_pred, traj_target, risk_logits, risk_target):
        l_mse = self.mse(traj_pred, traj_target)
        l_ce  = self.ce(risk_logits, risk_target)
        l_con = self.consist(traj_pred)
        total = (self.lambda_mse * l_mse
                 + self.lambda_ce * l_ce
                 + self.lambda_consist * l_con)
        return total, {"mse": l_mse.item(), "ce": l_ce.item(), "consist": l_con.item()}
