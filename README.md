# MDT-Net: Multimodal Developmental Trajectory Network

**Companion code and simulated dataset** for the manuscript:
*"Deep Learning-Based Prediction of Early Childhood Language Development Trajectories and Personalized Intervention Strategy Design"*

Authors: Jiaying Li, Xuemei Li

---

## 1. Contents

```
MDT-Net_Code_and_Data/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── code/
│   ├── config.py                # Hyperparameters and paths
│   ├── data_loader.py           # Dataset class and preprocessing
│   ├── encoders.py              # Speech CNN, Text Transformer, Behavior MLP
│   ├── fusion.py                # Cross-modal attention + gated fusion
│   ├── temporal_module.py       # BiLSTM + multi-scale temporal conv
│   ├── attention.py             # Spatiotemporal attention block
│   ├── model.py                 # Full MDT-Net assembly
│   ├── losses.py                # MSE + CE + temporal consistency
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation: R^2, RMSE, F1, AUC
│   ├── shap_analysis.py         # SHAP feature importance
│   └── intervention.py          # Rule-based intervention recommendation
├── data/
│   ├── acoustic_features.csv    # 51-dim per-timepoint acoustic feats
│   ├── linguistic_features.csv  # 33-dim lexical + syntactic feats
│   ├── behavioral_features.csv  # 10-dim pragmatic feats
│   ├── assessment_scores.csv    # standardized developmental scores
│   ├── labels.csv               # trajectory + risk labels
│   └── README_data.md           # Schema and generation procedure
└── docs/
    └── architecture_summary.md  # Component-by-component description
```

## 2. System Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0
- CUDA 11.8 (optional but recommended; CPU is supported but slower)
- 8 GB RAM minimum, 16 GB recommended
- Tested on Ubuntu 22.04 and macOS 13

## 3. Installation

```bash
pip install -r requirements.txt
```

## 4. Reproducing the Reported Experiments

```bash
# Step 1: Train MDT-Net on the simulated dataset
python code/train.py --config code/config.py --epochs 80

# Step 2: Evaluate on the held-out test split
python code/evaluate.py --checkpoint runs/best_model.pt

# Step 3: Generate SHAP feature-importance figures
python code/shap_analysis.py --checkpoint runs/best_model.pt

# Step 4: Generate intervention recommendations for a sample child
python code/intervention.py --child-id S0007
```

## 5. Note on the Dataset

The CSV files under `data/` are **anonymized simulated data** that mirror the
statistical structure, feature dimensionality, and class distribution of the
real longitudinal cohort (n = 1,247 children) reported in the manuscript.
They are intended to make the code runnable end-to-end without exposing
identifiable child information. They should **not** be interpreted as the
empirical results of the study; the reported metrics in the manuscript come
from the original cohort, which is held under restricted access for ethical
reasons.

## 6. License

MIT License. The code may be reused for academic and non-commercial purposes
provided the manuscript is cited appropriately.

## 7. Contact

Corresponding author: Jiaying Li — 1810170@xdsisu.edu.cn
