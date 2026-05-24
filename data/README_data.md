# Simulated MDT-Net Dataset

This folder contains an **anonymised simulated dataset** that mirrors the
statistical structure of the real longitudinal cohort (n = 1,247 children,
6 timepoints) reported in the manuscript. **No real child data are present.**

## Files

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `acoustic_features.csv` | 1247 × 6 | child_id + 51 acoustic features | MFCCs, pitch, formants, prosody |
| `linguistic_features.csv` | 1247 × 6 | child_id + 33 linguistic features | Lexical + syntactic indicators |
| `behavioral_features.csv` | 1247 × 6 | child_id + 10 behavioural features | Pragmatic / interaction features |
| `assessment_scores.csv` | 1247 × 6 | child_id + 8 standardised scores | Domain scores, percentile ranks |
| `labels.csv` | 1247 × 6 | trajectory_index + risk_category | Continuous trajectory + 4-class risk |

## Risk categories

| Code | Category |
|------|----------|
| 0 | Typical development |
| 1 | Mild delay |
| 2 | Moderate delay |
| 3 | Severe delay |

## Generation procedure

The simulation is fully deterministic given the random seed
`20260508`. Each modality's features are generated as a noisy linear
function of an underlying latent trajectory whose slope depends on the
child's risk category. See `code/_generate_data.py` for the exact
procedure.

## Intended use

These files exist solely to make the published code runnable end-to-end on
any machine; they are **not** to be interpreted as the empirical results of
the study. The performance metrics reported in the manuscript come from the
real cohort, which is held under restricted access for ethical reasons.
