# Part B Stage 3 — Neural challenger

Same Part A split and fitted Stage 2 preprocessing (no refit). Preprocessing was fitted on all Stage 2 training rows, including this stage's validation rows; no test rows were used. This is the assignment's required reuse, but validation is not fully independent of preprocessing. Weighted logits are not calibrated probabilities.

Input width 36; Linear 64, BatchNorm, ReLU, Linear 32, BatchNorm, ReLU, Linear 1. He initialization for all linear layers. Formula: (36 × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1) + 2 × 64 + 2 × 32 = 4673; PyTorch count 4673; assertion passed.

Training rows 7654, validation rows 1914, test rows 2392. Positive weight 14.277445; Adam, batch 256, seed 42. ReduceLROnPlateau patience 2, factor 0.5; early stopping patience 8, cap 60. Best epoch 6, stopped at 14 (early stopping). Best validation average precision 0.270263.

## Epoch history

|       epoch |       loss |   val_PR_AUC |         lr |    next_lr |
|------------:|-----------:|-------------:|-----------:|-----------:|
|  1.00000000 | 1.30414452 |   0.16458532 | 0.00100000 | 0.00100000 |
|  2.00000000 | 1.15575667 |   0.22431868 | 0.00100000 | 0.00100000 |
|  3.00000000 | 1.09202091 |   0.24506027 | 0.00100000 | 0.00100000 |
|  4.00000000 | 1.05474188 |   0.25869128 | 0.00100000 | 0.00100000 |
|  5.00000000 | 1.02520740 |   0.26278069 | 0.00100000 | 0.00100000 |
|  6.00000000 | 1.00221929 |   0.27026252 | 0.00100000 | 0.00100000 |
|  7.00000000 | 0.97859150 |   0.26716641 | 0.00100000 | 0.00100000 |
|  8.00000000 | 0.95685933 |   0.26407540 | 0.00100000 | 0.00100000 |
|  9.00000000 | 0.94250138 |   0.26402351 | 0.00100000 | 0.00050000 |
| 10.00000000 | 0.92802730 |   0.26293212 | 0.00050000 | 0.00050000 |
| 11.00000000 | 0.92635067 |   0.26416308 | 0.00050000 | 0.00050000 |
| 12.00000000 | 0.91305087 |   0.26085266 | 0.00050000 | 0.00025000 |
| 13.00000000 | 0.90060390 |   0.26523283 | 0.00025000 | 0.00025000 |
| 14.00000000 | 0.89910263 |   0.26243397 | 0.00025000 | 0.00025000 |

## Checkpoint

Reload max absolute logit difference 0; assertion passed. Size 25269 bytes. Only load trusted weights.

## Threshold and test comparison

MLP threshold 0.69 chosen on validation predictions using 0.05–0.95 grid, minimum 120 FN + 15 FP, lowest threshold on ties. Stage 2 threshold 0.59 retained from OOF selection. PR-AUC is average precision. Test used only for final reporting.

| model   |   threshold |   PR_AUC |   recall |   precision |   cost_INR_per_1000 |   FP |   FN |
|:--------|------------:|---------:|---------:|------------:|--------------------:|-----:|-----:|
| XGBoost |    0.590000 | 0.341070 | 0.605096 |    0.230024 |         5104.515050 |  318 |   62 |
| MLP     |    0.690000 | 0.252158 | 0.394904 |    0.231343 |         6057.692308 |  206 |   95 |

## Recommendation

Prefer XGBoost under the specified operating-cost objective. The MLP test average precision is 0.2522 versus 0.3411 for XGBoost; costs are INR 6057.69 and 5104.52 per 1,000 orders respectively. The tree has existing SHAP explanations, whereas the MLP lacks equivalent explanations. A neural release would require explainability and prospective validation before replacing the existing service. This is a retrospective recommendation, not test-driven threshold tuning.
