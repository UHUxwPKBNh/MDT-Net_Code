"""
Generate the simulated dataset used in the Code Availability supplementary
archive. The data are NOT taken from real children; they are statistically
plausible synthetic samples produced solely so that the reproducibility
pipeline runs end-to-end.
"""

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(20260508)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

N_CHILDREN = 1247
N_TIMEPOINTS = 6

# Risk category distribution roughly matching Table 5 in the manuscript:
# Typical 345 / Mild 221 / Moderate 188 / Severe 111  -> normalize to 1247
risk_probs = np.array([0.487, 0.236, 0.180, 0.097])
risk_categories = RNG.choice(4, size=N_CHILDREN, p=risk_probs)

# Feature dimensionalities
F_ACOUSTIC = 51   # 39 MFCC/pitch + 12 prosodic
F_LINGUISTIC = 33  # 18 lexical + 15 syntactic
F_BEHAVIORAL = 10
F_ASSESSMENT = 8

child_ids = [f"S{idx:04d}" for idx in range(N_CHILDREN)]

# --- Trajectories: monotonic-ish growth with risk-dependent slope ---
slopes = np.where(risk_categories == 0, RNG.normal(2.4, 0.3, N_CHILDREN),
          np.where(risk_categories == 1, RNG.normal(1.8, 0.3, N_CHILDREN),
          np.where(risk_categories == 2, RNG.normal(1.2, 0.3, N_CHILDREN),
                   RNG.normal(0.6, 0.3, N_CHILDREN))))
intercepts = RNG.normal(8.0, 1.5, N_CHILDREN)

trajectory = (
    intercepts[:, None]
    + slopes[:, None] * np.arange(N_TIMEPOINTS)
    + RNG.normal(0, 0.4, (N_CHILDREN, N_TIMEPOINTS))
)

# Build per-modality feature matrices conditioned on the trajectory
def _make_features(n_features, signal_strength):
    """Each feature is a noisy linear function of the trajectory."""
    weights = RNG.normal(0, signal_strength, n_features)
    biases = RNG.normal(0, 1.0, n_features)
    # Shape: (N_CHILDREN, N_TIMEPOINTS, n_features)
    feats = (
        trajectory[..., None] * weights[None, None, :]
        + biases[None, None, :]
        + RNG.normal(0, 1.0, (N_CHILDREN, N_TIMEPOINTS, n_features))
    )
    return feats

acoustic = _make_features(F_ACOUSTIC, signal_strength=0.18)
linguistic = _make_features(F_LINGUISTIC, signal_strength=0.30)
behavioral = _make_features(F_BEHAVIORAL, signal_strength=0.25)
assessment = _make_features(F_ASSESSMENT, signal_strength=0.40)


def _to_long_df(arr, prefix):
    n_children, n_t, n_f = arr.shape
    rows = []
    for ci in range(n_children):
        for ti in range(n_t):
            row = {"child_id": child_ids[ci]}
            for fi in range(n_f):
                row[f"{prefix}_{fi:02d}"] = float(arr[ci, ti, fi])
            rows.append(row)
    return pd.DataFrame(rows)


_to_long_df(acoustic, "ac").to_csv(
    os.path.join(DATA_DIR, "acoustic_features.csv"), index=False)
_to_long_df(linguistic, "ln").to_csv(
    os.path.join(DATA_DIR, "linguistic_features.csv"), index=False)
_to_long_df(behavioral, "bh").to_csv(
    os.path.join(DATA_DIR, "behavioral_features.csv"), index=False)
_to_long_df(assessment, "as").to_csv(
    os.path.join(DATA_DIR, "assessment_scores.csv"), index=False)

# Labels: trajectory + final-timepoint risk category
label_rows = []
for ci in range(N_CHILDREN):
    for ti in range(N_TIMEPOINTS):
        label_rows.append({
            "child_id": child_ids[ci],
            "timepoint": ti,
            "trajectory_index": float(trajectory[ci, ti]),
            "risk_category": int(risk_categories[ci]),
        })
labels_df = pd.DataFrame(label_rows)
labels_df.to_csv(os.path.join(DATA_DIR, "labels.csv"), index=False)

print(f"Wrote {N_CHILDREN} children x {N_TIMEPOINTS} timepoints to {DATA_DIR}")
print("Risk distribution:", np.bincount(risk_categories).tolist())
