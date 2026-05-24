# MDT-Net Architecture Summary

This document maps each manuscript section to its corresponding source file
in this archive, so a reviewer can verify every claim against the code.

## 1. Modality-specific encoders (Section 3.2, Table 2)

| Encoder | File | Class |
|---------|------|-------|
| Speech CNN (4 conv blocks, 1.2M params) | `code/encoders.py` | `SpeechCNNEncoder` |
| Text Transformer (6 layers, 8 heads) | `code/encoders.py` | `TextTransformerEncoder` |
| Behaviour MLP (3 FC layers) | `code/encoders.py` | `BehaviorMLPEncoder` |

## 2. Cross-modal fusion (Section 3.2, Eqs. 13-14)

`code/fusion.py`
- `CrossModalAttention` — multi-head attention from one modality to another
- `GatedFusion` — learnable gate combining self- and cross-attended streams (Eq. 14)
- `MultimodalFusion` — coordinates pairwise attention and final aggregation

## 3. Spatiotemporal attention (Section 3.3, Eq. 16)

`code/attention.py`
- `SpatiotemporalAttention` — joint spatial (channel) and temporal weights

## 4. Temporal modelling backbone (Section 3.2 + 3.3)

`code/temporal_module.py`
- `TemporalBackbone` — BiLSTM followed by multi-scale temporal convolution (kernels 3/7/15, Eq. 18)

## 5. Multi-task heads (Section 3.2, Eq. 15)

`code/model.py` — class `MDTNet`
- `traj_head` — continuous trajectory prediction
- `risk_head` — softmax over 4 risk categories

## 6. Loss functions (Section 3.3, Eqs. 19-20)

`code/losses.py`
- `TemporalConsistencyLoss` — penalises implausible reversals (Eq. 19)
- `MultiTaskLoss` — weighted sum of MSE + CE + consistency (Eq. 20)

## 7. Training (Section 3.3, Table 3)

`code/train.py`
- AdamW optimiser, weight decay 1e-4
- Linear warmup (1000 steps) + cosine decay
- Batch size 32, gradient clipping at 1.0
- Early stopping on validation loss (patience 15)

## 8. Evaluation (Section 4.1)

`code/evaluate.py` — R^2, RMSE, MAE, accuracy, macro-F1, per-class AUC

## 9. SHAP analysis (Section 4.2)

`code/shap_analysis.py` — gradient-based SHAP attribution to multimodal inputs

## 10. Personalised intervention (Section 4.3, Table 7)

`code/intervention.py` — rule-based matcher between risk + deficit profile and the strategy knowledge base
